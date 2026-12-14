//! Lints for code that is suspicious or never used.
//!
//! On by default:
//!
//! * a local variable or parameter that is never read (names starting with `_` are exempt);
//! * a private function (a name starting with `_`) that nothing calls (`main` and endpoints are
//!   exempt, and so is every public function);
//! * a `case` of a `match` that no value can reach, because the cases above it take them all.
//!
//! Opt-in (set them to `warn` or `deny` in `[lint]`): shadowed names, unused imports, discarded
//! `Result`s, comparisons that are always true, and `var`s that are never reassigned. They are off
//! by default so that adding a rule cannot make an existing project start failing.
//!
//! Each check is a `Rule` with a name; a `Config` sets its `Level` (`allow`, `warn` or `deny`).

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use telvax_diagnostics::{Diagnostic, Severity};
use telvax_hir::hir::{self, Expr, ExprKind, ForIter, Local, LocalId, Pat, Proj, Stmt};
use telvax_hir::ty::{Prim, Ty};

/// A check the linter makes. Its name is what `telvax.toml` and `--allow`/`--warn`/`--deny` use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Rule {
    UnusedVariable,
    UnusedFunction,
    UnreachableCase,
    ShadowedName,
    UnusedImport,
    UnusedResult,
    AlwaysTrueComparison,
    UnnecessaryVar,
}

impl Rule {
    pub const ALL: [Rule; 8] = [
        Rule::UnusedVariable,
        Rule::UnusedFunction,
        Rule::UnreachableCase,
        Rule::ShadowedName,
        Rule::UnusedImport,
        Rule::UnusedResult,
        Rule::AlwaysTrueComparison,
        Rule::UnnecessaryVar,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Rule::UnusedVariable => "unused-variable",
            Rule::UnusedFunction => "unused-function",
            Rule::UnreachableCase => "unreachable-case",
            Rule::ShadowedName => "shadowed-name",
            Rule::UnusedImport => "unused-import",
            Rule::UnusedResult => "unused-result",
            Rule::AlwaysTrueComparison => "always-true-comparison",
            Rule::UnnecessaryVar => "unnecessary-var",
        }
    }

    pub fn describe(self) -> &'static str {
        match self {
            Rule::UnusedVariable => "a variable or parameter that is never read",
            Rule::UnusedFunction => "a private function that nothing calls",
            Rule::UnreachableCase => "a `case` that the cases above it already cover",
            Rule::ShadowedName => "a name that hides a name from an outer scope (opt-in)",
            Rule::UnusedImport => "an import that nothing uses (opt-in)",
            Rule::UnusedResult => "a `Result` that is discarded without being checked (opt-in)",
            Rule::AlwaysTrueComparison => "a comparison that is always true or false (opt-in)",
            Rule::UnnecessaryVar => "a `var` that is never reassigned (opt-in)",
        }
    }

    /// The three original rules warn out of the box; the newer ones are opt-in so that a lint
    /// upgrade never breaks a project that did not ask for them.
    pub fn default_level(self) -> Level {
        match self {
            Rule::UnusedVariable | Rule::UnusedFunction | Rule::UnreachableCase => Level::Warn,
            Rule::ShadowedName
            | Rule::UnusedImport
            | Rule::UnusedResult
            | Rule::AlwaysTrueComparison
            | Rule::UnnecessaryVar => Level::Allow,
        }
    }

    pub fn parse(name: &str) -> Result<Rule, String> {
        Rule::ALL
            .into_iter()
            .find(|r| r.name() == name)
            .ok_or_else(|| {
                let names: Vec<_> = Rule::ALL.iter().map(|r| r.name()).collect();
                format!("no lint rule `{name}`; the rules are {}", names.join(", "))
            })
    }
}

/// What a rule does when it finds something.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    /// Say nothing.
    Allow,
    /// Print a warning.
    Warn,
    /// Report an error.
    Deny,
}

impl Level {
    pub fn parse(word: &str) -> Result<Level, String> {
        match word {
            "allow" => Ok(Level::Allow),
            "warn" => Ok(Level::Warn),
            "deny" => Ok(Level::Deny),
            _ => Err(format!(
                "`{word}` is not a lint level; write allow, warn or deny"
            )),
        }
    }
}

/// The level of each rule. A rule not set uses [`Rule::default_level`].
#[derive(Debug, Clone, Default)]
pub struct Config {
    levels: HashMap<Rule, Level>,
}

impl Config {
    pub fn set(&mut self, rule: Rule, level: Level) {
        self.levels.insert(rule, level);
    }

    pub fn level(&self, rule: Rule) -> Level {
        self.levels
            .get(&rule)
            .copied()
            .unwrap_or_else(|| rule.default_level())
    }
}

pub fn lint(program: &hir::Program) -> Vec<Diagnostic> {
    lint_with(program, &Config::default())
}

/// The findings of the rules that are not `allow`ed; a `deny`ed rule reports errors.
pub fn lint_with(program: &hir::Program, config: &Config) -> Vec<Diagnostic> {
    let mut l = Linter::default();
    for g in &program.globals {
        l.expr(&g.init);
    }
    for f in &program.fns {
        l.fn_names.insert(f.name.clone(), f.name_span.clone());
        for p in &f.params {
            l.declare(p);
        }
        l.block(&f.body);
    }

    let mut found: Vec<(Rule, Diagnostic)> = Vec::new();
    for (id, local) in &l.locals {
        if local.name.starts_with('_') {
            continue;
        }
        if !l.read.contains(id) {
            found.push((
                Rule::UnusedVariable,
                Diagnostic::warning(
                    local.span.clone(),
                    format!("unused variable `{}`", local.name),
                )
                .with_note("prefix it with `_` if that is intentional"),
            ));
        }
    }
    for f in &program.fns {
        let exempt = f.is_pub
            || f.name == "main"
            || f.endpoint.is_some()
            || ["test_", "fixture_", "teardown_", "cases_"]
                .iter()
                .any(|p| f.name.starts_with(p));
        if !exempt && !l.called.contains(&f.name) {
            found.push((
                Rule::UnusedFunction,
                Diagnostic::warning(
                    f.name_span.clone(),
                    format!("function `{}` is never used", f.name.replace("::", ".")),
                ),
            ));
        }
    }
    for span in &l.unreachable {
        found.push((
            Rule::UnreachableCase,
            Diagnostic::warning(span.clone(), "this `case` is never reached")
                .with_note("the cases above it already take every value it could take"),
        ));
    }

    let walk = Walk::program(program);
    for (span, outer) in shadowed_names(program) {
        found.push((
            Rule::ShadowedName,
            Diagnostic::warning(span, "this name shadows a name from an outer scope")
                .with_label(outer, "declared here"),
        ));
    }
    for (path, span) in unused_imports(program, &walk) {
        found.push((
            Rule::UnusedImport,
            Diagnostic::warning(span.clone(), format!("unused import `{}`", path.join(".")))
                .with_note("remove it, or use `_` as the local name if it is intentional"),
        ));
    }
    for e in &walk.stmt_exprs {
        if matches!(e.ty, Ty::Result(_, _)) {
            found.push((
                Rule::UnusedResult,
                Diagnostic::warning(
                    e.span.clone(),
                    "the `Result` returned here is never checked",
                )
                .with_note("handle it with `?`, `match`, or `let _ = ...` if that is intentional"),
            ));
        }
    }
    for (span, always_true) in constant_comparisons(&walk) {
        found.push((
            Rule::AlwaysTrueComparison,
            Diagnostic::warning(
                span,
                if always_true {
                    "this comparison is always true"
                } else {
                    "this comparison is always false"
                },
            )
            .with_note("both sides are the same value"),
        ));
    }
    for local in unnecessary_vars(program, &walk) {
        found.push((
            Rule::UnnecessaryVar,
            Diagnostic::warning(
                local.span.clone(),
                format!("`{}` is a `var` but is never reassigned", local.name),
            )
            .with_note("write `let` instead, or prefix the name with `_`"),
        ));
    }

    let mut out: Vec<Diagnostic> = found
        .into_iter()
        .filter_map(|(rule, mut d)| match config.level(rule) {
            Level::Allow => None,
            Level::Warn => Some(d),
            Level::Deny => {
                d.severity = Severity::Error;
                Some(d)
            }
        })
        .collect();
    out.sort_by_key(|d| d.span.start);
    out
}

#[derive(Default)]
struct Linter {
    locals: HashMap<LocalId, Local>,
    read: HashSet<LocalId>,
    called: HashSet<String>,
    fn_names: HashMap<String, std::ops::Range<usize>>,
    /// The `case`s that cannot be reached.
    unreachable: Vec<std::ops::Range<usize>>,
}

impl Linter {
    fn declare(&mut self, l: &Local) {
        self.locals.insert(l.id, l.clone());
    }

    fn block(&mut self, b: &hir::Block) {
        for s in &b.stmts {
            match s {
                Stmt::Let { local, init } => {
                    self.expr(init);
                    self.declare(local);
                }
                Stmt::Expr(e) => self.expr(e),
            }
        }
        if let Some(t) = &b.tail {
            self.expr(t);
        }
    }

    fn pattern(&mut self, p: &Pat) {
        match p {
            Pat::Bind(l) => self.declare(l),
            Pat::Variant { args, .. } | Pat::Tuple(args) | Pat::Or(args) => {
                args.iter().for_each(|a| self.pattern(a))
            }
            Pat::List {
                before,
                rest,
                after,
            } => {
                before
                    .iter()
                    .chain(rest.as_deref())
                    .chain(after)
                    .for_each(|a| self.pattern(a));
            }
            Pat::Struct { fields, .. } => fields.iter().for_each(|(_, a)| self.pattern(a)),
            Pat::Wild | Pat::Lit(_) | Pat::NegInt(_) => {}
        }
    }

    fn expr(&mut self, e: &Expr) {
        match &e.kind {
            ExprKind::Local(id) => {
                self.read.insert(*id);
            }
            ExprKind::Fn(name) => {
                self.called.insert(name.clone());
            }
            ExprKind::Lit(_)
            | ExprKind::Global(_)
            | ExprKind::Extern(_)
            | ExprKind::Error
            | ExprKind::Break
            | ExprKind::Continue => {}
            ExprKind::Call { callee, args } => {
                self.expr(callee);
                args.iter().for_each(|a| self.expr(a));
            }
            ExprKind::Field { base, .. } => self.expr(base),
            ExprKind::Unary { expr, .. } | ExprKind::Try(expr) | ExprKind::Await(expr) => {
                self.expr(expr)
            }
            ExprKind::Binary { lhs, rhs, .. } => {
                self.expr(lhs);
                self.expr(rhs);
            }
            ExprKind::Closure { params, body } => {
                params.iter().for_each(|p| self.declare(p));
                self.expr(body);
            }
            ExprKind::StructLit { fields, .. } => fields.iter().for_each(|(_, v)| self.expr(v)),
            ExprKind::EnumCtor { args, .. }
            | ExprKind::Tuple(args)
            | ExprKind::DynCall { args, .. } => {
                args.iter().for_each(|a| self.expr(a));
            }
            ExprKind::If {
                cond,
                then,
                otherwise,
            } => {
                self.expr(cond);
                self.block(then);
                if let Some(o) = otherwise {
                    self.expr(o);
                }
            }
            ExprKind::Block(b) => self.block(b),
            ExprKind::Return(v) => {
                if let Some(v) = v {
                    self.expr(v);
                }
            }
            ExprKind::FString(parts) => {
                for p in parts {
                    for x in p.exprs() {
                        self.expr(x);
                    }
                }
            }
            ExprKind::Assign { place, value } => {
                // `v[i] = x` and `p.f = x` read the root (it must already hold a value); a plain
                // `x = value` does not.
                if !place.projs.is_empty() {
                    self.read.insert(place.local);
                }
                for pr in &place.projs {
                    if let Proj::Index(i) = pr {
                        self.expr(i);
                    }
                }
                self.expr(value);
            }
            ExprKind::While { cond, body } => {
                self.expr(cond);
                self.block(body);
            }
            ExprKind::For { var, iter, body } => {
                self.declare(var);
                match iter {
                    ForIter::Range { start, end, .. } => {
                        self.expr(start);
                        self.expr(end);
                    }
                    ForIter::Vec(v) => self.expr(v),
                }
                self.block(body);
            }
            ExprKind::Index { base, index } => {
                self.expr(base);
                self.expr(index);
            }
            ExprKind::Array(items) => items.iter().for_each(|i| self.expr(i)),
            ExprKind::Match { scrutinee, arms } => {
                self.expr(scrutinee);
                for arm in arms {
                    self.pattern(&arm.pat);
                    if let Some(g) = &arm.guard {
                        self.expr(g);
                    }
                    if arm.unreachable {
                        self.unreachable.push(arm.body.span.clone());
                    }
                    self.expr(&arm.body);
                }
            }
        }
    }
}

/// A flat view of every expression in a program, plus those written as statements (whose value is
/// thrown away). Shared by the rules that do not need scope information.
#[derive(Default)]
struct Walk<'a> {
    exprs: Vec<&'a Expr>,
    stmt_exprs: Vec<&'a Expr>,
}

impl<'a> Walk<'a> {
    fn program(program: &'a hir::Program) -> Self {
        let mut w = Self::default();
        for g in &program.globals {
            w.expr(&g.init);
        }
        for f in &program.fns {
            w.block(&f.body);
        }
        w
    }

    fn block(&mut self, b: &'a hir::Block) {
        for s in &b.stmts {
            match s {
                Stmt::Let { init, .. } => self.expr(init),
                Stmt::Expr(e) => {
                    self.stmt_exprs.push(e);
                    self.expr(e);
                }
            }
        }
        if let Some(t) = &b.tail {
            self.expr(t);
        }
    }

    fn expr(&mut self, e: &'a Expr) {
        self.exprs.push(e);
        match &e.kind {
            ExprKind::Lit(_)
            | ExprKind::Local(_)
            | ExprKind::Global(_)
            | ExprKind::Fn(_)
            | ExprKind::Extern(_)
            | ExprKind::Error
            | ExprKind::Break
            | ExprKind::Continue => {}
            ExprKind::Call { callee, args } => {
                self.expr(callee);
                args.iter().for_each(|a| self.expr(a));
            }
            ExprKind::Field { base, .. } | ExprKind::Unary { expr: base, .. } => self.expr(base),
            ExprKind::Try(e) | ExprKind::Await(e) => self.expr(e),
            ExprKind::Binary { lhs, rhs, .. } => {
                self.expr(lhs);
                self.expr(rhs);
            }
            ExprKind::Closure { body, .. } => self.expr(body),
            ExprKind::StructLit { fields, .. } => fields.iter().for_each(|(_, v)| self.expr(v)),
            ExprKind::EnumCtor { args, .. }
            | ExprKind::Tuple(args)
            | ExprKind::DynCall { args, .. }
            | ExprKind::Array(args) => args.iter().for_each(|a| self.expr(a)),
            ExprKind::If {
                cond,
                then,
                otherwise,
            } => {
                self.expr(cond);
                self.block(then);
                if let Some(o) = otherwise {
                    self.expr(o);
                }
            }
            ExprKind::Block(b) => self.block(b),
            ExprKind::Return(v) => {
                if let Some(v) = v {
                    self.expr(v);
                }
            }
            ExprKind::FString(parts) => {
                for p in parts {
                    for x in p.exprs() {
                        self.expr(x);
                    }
                }
            }
            ExprKind::Assign { place, value } => {
                for pr in &place.projs {
                    if let Proj::Index(i) = pr {
                        self.expr(i);
                    }
                }
                self.expr(value);
            }
            ExprKind::While { cond, body } => {
                self.expr(cond);
                self.block(body);
            }
            ExprKind::For { iter, body, .. } => {
                match iter {
                    ForIter::Range { start, end, .. } => {
                        self.expr(start);
                        self.expr(end);
                    }
                    ForIter::Vec(v) => self.expr(v),
                }
                self.block(body);
            }
            ExprKind::Index { base, index } => {
                self.expr(base);
                self.expr(index);
            }
            ExprKind::Match { scrutinee, arms } => {
                self.expr(scrutinee);
                for arm in arms {
                    if let Some(g) = &arm.guard {
                        self.expr(g);
                    }
                    self.expr(&arm.body);
                }
            }
        }
    }
}

fn use_ty(ty: &Ty, names: &mut HashSet<String>) {
    match ty {
        Ty::Named(n) | Ty::Struct(n) | Ty::Enum(n) | Ty::Trait(n) | Ty::Table(n) => {
            names.insert(n.clone());
        }
        Ty::Vec(t) | Ty::Option(t) | Ty::Task(t) | Ty::Cache(t) | Ty::Set(t) => use_ty(t, names),
        Ty::Result(a, b) | Ty::Map(a, b) => {
            use_ty(a, names);
            use_ty(b, names);
        }
        Ty::Tuple(parts) => parts.iter().for_each(|t| use_ty(t, names)),
        Ty::Tensor { elem, .. } => use_ty(elem, names),
        Ty::Fn(args, ret) => {
            args.iter().for_each(|t| use_ty(t, names));
            use_ty(ret, names);
        }
        _ => {}
    }
}

/// An import counts as used when its local name appears as a type or a function, or when a
/// qualified path starts with it (`Status.BadRequest` uses `import std.http.Status`).
fn unused_imports(program: &hir::Program, walk: &Walk) -> Vec<(Vec<String>, Range<usize>)> {
    let mut names = HashSet::new();
    let mut paths: Vec<&[String]> = Vec::new();
    for e in &walk.exprs {
        if let ExprKind::Extern(p) = &e.kind {
            paths.push(p.as_ref());
        }
        if let ExprKind::Fn(n) | ExprKind::Global(n) = &e.kind {
            names.insert(n.clone());
        }
        use_ty(&e.ty, &mut names);
    }
    for g in &program.globals {
        use_ty(&g.ty, &mut names);
    }
    for f in &program.fns {
        use_ty(&f.ret, &mut names);
        for p in &f.params {
            use_ty(&p.ty, &mut names);
        }
    }
    for s in &program.structs {
        for (_, t) in &s.fields {
            use_ty(t, &mut names);
        }
    }
    for e in &program.enums {
        for (_, ts) in &e.variants {
            for t in ts {
                use_ty(t, &mut names);
            }
        }
    }
    program
        .imports
        .iter()
        .enumerate()
        .filter_map(|(i, path)| {
            let local = path.last().map(String::as_str).unwrap_or("");
            let used =
                names.contains(local) || paths.iter().any(|p| p.starts_with(path.as_slice()));
            (!used).then(|| {
                let span = program.import_spans.get(i).cloned().unwrap_or(0..0);
                (path.clone(), span)
            })
        })
        .collect()
}

fn same_value(a: &Expr, b: &Expr) -> bool {
    match (&a.kind, &b.kind) {
        (ExprKind::Local(x), ExprKind::Local(y)) => x == y,
        (ExprKind::Global(x), ExprKind::Global(y)) | (ExprKind::Fn(x), ExprKind::Fn(y)) => x == y,
        (ExprKind::Lit(x), ExprKind::Lit(y)) => x == y,
        _ => false,
    }
}

/// (span, always true). Floats are left out: `nan == nan` is false.
fn constant_comparisons(walk: &Walk) -> Vec<(Range<usize>, bool)> {
    use hir::BinOp;
    walk.exprs
        .iter()
        .filter_map(|e| {
            let ExprKind::Binary { op, lhs, rhs } = &e.kind else {
                return None;
            };
            let always = match op {
                BinOp::Eq | BinOp::LtEq | BinOp::GtEq => true,
                BinOp::NotEq | BinOp::Lt | BinOp::Gt => false,
                _ => return None,
            };
            if matches!(lhs.ty, Ty::Prim(Prim::F32 | Prim::F64))
                || matches!(rhs.ty, Ty::Prim(Prim::F32 | Prim::F64))
            {
                return None;
            }
            same_value(lhs, rhs).then(|| (e.span.clone(), always))
        })
        .collect()
}

fn pattern_locals<'a>(p: &'a Pat, out: &mut Vec<&'a Local>) {
    match p {
        Pat::Bind(l) => out.push(l),
        Pat::Variant { args, .. } | Pat::Tuple(args) | Pat::Or(args) => {
            args.iter().for_each(|a| pattern_locals(a, out))
        }
        Pat::List {
            before,
            rest,
            after,
        } => before
            .iter()
            .chain(rest.as_deref())
            .chain(after)
            .for_each(|a| pattern_locals(a, out)),
        Pat::Struct { fields, .. } => fields.iter().for_each(|(_, a)| pattern_locals(a, out)),
        Pat::Wild | Pat::Lit(_) | Pat::NegInt(_) => {}
    }
}

fn block_locals<'a>(b: &'a hir::Block, out: &mut Vec<&'a Local>) {
    for s in &b.stmts {
        match s {
            Stmt::Let { local, .. } => out.push(local),
            Stmt::Expr(e) => expr_locals(e, out),
        }
    }
    if let Some(t) = &b.tail {
        expr_locals(t, out);
    }
}

fn expr_locals<'a>(e: &'a Expr, out: &mut Vec<&'a Local>) {
    match &e.kind {
        ExprKind::Closure { params, body } => {
            out.extend(params);
            expr_locals(body, out);
        }
        ExprKind::If {
            then, otherwise, ..
        } => {
            block_locals(then, out);
            if let Some(o) = otherwise {
                expr_locals(o, out);
            }
        }
        ExprKind::Block(b) => block_locals(b, out),
        ExprKind::While { body, .. } => block_locals(body, out),
        ExprKind::For { var, body, .. } => {
            out.push(var);
            block_locals(body, out);
        }
        ExprKind::Match { arms, .. } => {
            for arm in arms {
                pattern_locals(&arm.pat, out);
                expr_locals(&arm.body, out);
            }
        }
        _ => {}
    }
}

fn unnecessary_vars<'a>(program: &'a hir::Program, walk: &Walk<'a>) -> Vec<&'a Local> {
    let mut assigned = HashSet::new();
    for e in &walk.exprs {
        if let ExprKind::Assign { place, .. } = &e.kind {
            assigned.insert(place.local);
        }
    }
    let mut locals = Vec::new();
    let mut seen = HashSet::new();
    let mut add = |l: &'a Local| {
        if seen.insert(l.id) {
            locals.push(l);
        }
    };
    for f in &program.fns {
        f.params.iter().for_each(&mut add);
        let mut found = Vec::new();
        block_locals(&f.body, &mut found);
        found.into_iter().for_each(&mut add);
    }
    // Walk every expression too: a closure parameter can sit inside a call, where a block-only
    // walk would miss it. Deduplicate because a block may have been seen already.
    for e in &walk.exprs {
        let mut found = Vec::new();
        expr_locals(e, &mut found);
        found.into_iter().for_each(&mut add);
    }
    locals
        .into_iter()
        .filter(|l| l.mutable && !assigned.contains(&l.id) && !l.name.starts_with('_'))
        .collect()
}

type Scope = HashMap<String, Range<usize>>;

fn shadow_declare(l: &Local, scopes: &mut [Scope], found: &mut Vec<(Range<usize>, Range<usize>)>) {
    for scope in scopes.iter().rev() {
        if let Some(previous) = scope.get(&l.name) {
            found.push((l.span.clone(), previous.clone()));
            break;
        }
    }
    if let Some(scope) = scopes.last_mut() {
        scope.insert(l.name.clone(), l.span.clone());
    }
}

fn shadow_block(
    b: &hir::Block,
    scopes: &mut Vec<Scope>,
    found: &mut Vec<(Range<usize>, Range<usize>)>,
) {
    scopes.push(Scope::new());
    for s in &b.stmts {
        match s {
            Stmt::Let { local, init } => {
                shadow_expr(init, scopes, found);
                shadow_declare(local, scopes, found);
            }
            Stmt::Expr(e) => shadow_expr(e, scopes, found),
        }
    }
    if let Some(t) = &b.tail {
        shadow_expr(t, scopes, found);
    }
    scopes.pop();
}

fn shadow_expr(e: &Expr, scopes: &mut Vec<Scope>, found: &mut Vec<(Range<usize>, Range<usize>)>) {
    match &e.kind {
        ExprKind::Closure { params, body } => {
            scopes.push(Scope::new());
            for p in params {
                shadow_declare(p, scopes, found);
            }
            shadow_expr(body, scopes, found);
            scopes.pop();
        }
        ExprKind::If {
            cond,
            then,
            otherwise,
        } => {
            shadow_expr(cond, scopes, found);
            shadow_block(then, scopes, found);
            if let Some(o) = otherwise {
                shadow_expr(o, scopes, found);
            }
        }
        ExprKind::Block(b) => shadow_block(b, scopes, found),
        ExprKind::While { cond, body } => {
            shadow_expr(cond, scopes, found);
            shadow_block(body, scopes, found);
        }
        ExprKind::For { var, iter, body } => {
            match iter {
                ForIter::Range { start, end, .. } => {
                    shadow_expr(start, scopes, found);
                    shadow_expr(end, scopes, found);
                }
                ForIter::Vec(v) => shadow_expr(v, scopes, found),
            }
            scopes.push(Scope::new());
            shadow_declare(var, scopes, found);
            for s in &body.stmts {
                match s {
                    Stmt::Let { local, init } => {
                        shadow_expr(init, scopes, found);
                        shadow_declare(local, scopes, found);
                    }
                    Stmt::Expr(x) => shadow_expr(x, scopes, found),
                }
            }
            if let Some(t) = &body.tail {
                shadow_expr(t, scopes, found);
            }
            scopes.pop();
        }
        ExprKind::Match { scrutinee, arms } => {
            shadow_expr(scrutinee, scopes, found);
            for arm in arms {
                if let Some(g) = &arm.guard {
                    shadow_expr(g, scopes, found);
                }
                scopes.push(Scope::new());
                fn bind(
                    p: &Pat,
                    scopes: &mut Vec<Scope>,
                    found: &mut Vec<(Range<usize>, Range<usize>)>,
                ) {
                    match p {
                        Pat::Bind(l) => shadow_declare(l, scopes, found),
                        Pat::Variant { args, .. } | Pat::Tuple(args) | Pat::Or(args) => {
                            args.iter().for_each(|a| bind(a, scopes, found))
                        }
                        Pat::List {
                            before,
                            rest,
                            after,
                        } => before
                            .iter()
                            .chain(rest.as_deref())
                            .chain(after)
                            .for_each(|a| bind(a, scopes, found)),
                        Pat::Struct { fields, .. } => {
                            fields.iter().for_each(|(_, a)| bind(a, scopes, found))
                        }
                        Pat::Wild | Pat::Lit(_) | Pat::NegInt(_) => {}
                    }
                }
                bind(&arm.pat, scopes, found);
                shadow_expr(&arm.body, scopes, found);
                scopes.pop();
            }
        }
        _ => {}
    }
}

fn shadowed_names(program: &hir::Program) -> Vec<(Range<usize>, Range<usize>)> {
    let mut top = Scope::new();
    for g in &program.globals {
        top.insert(g.name.clone(), g.span.clone());
    }
    for f in &program.fns {
        top.insert(f.name.clone(), f.name_span.clone());
    }
    for s in &program.structs {
        top.insert(s.name.clone(), s.name_span.clone());
    }
    for e in &program.enums {
        top.insert(e.name.clone(), e.name_span.clone());
    }
    for (path, span) in program.imports.iter().zip(program.import_spans.iter()) {
        if let Some(last) = path.last() {
            top.insert(last.clone(), span.clone());
        }
    }
    let mut found = Vec::new();
    for g in &program.globals {
        let mut scopes = vec![top.clone()];
        shadow_expr(&g.init, &mut scopes, &mut found);
    }
    for f in &program.fns {
        let mut scopes = vec![top.clone(), Scope::new()];
        for p in &f.params {
            shadow_declare(p, &mut scopes, &mut found);
        }
        shadow_block(&f.body, &mut scopes, &mut found);
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    fn messages(src: &str) -> Vec<String> {
        let (ast, errs) = telvax_parser::parse(src);
        assert!(errs.is_empty(), "{errs:?}");
        let (hir, diags) = telvax_hir::lower(&ast.unwrap());
        assert!(
            diags.is_empty(),
            "{:?}",
            diags.iter().map(|d| &d.message).collect::<Vec<_>>()
        );
        lint(&hir).into_iter().map(|d| d.message).collect()
    }

    #[test]
    fn reports_unused_variables_and_functions() {
        let m = messages(
            r#"
fn _helper() -> i32:
    1

fn used() -> i32:
    2

fn api(unused_param: i32) -> i32:
    let a = 1
    let b = 2
    let _quiet = 3
    var c = 0
    c = c + used()
    b

fn main() -> i32:
    api(1)
"#,
        );
        assert_eq!(
            m,
            [
                "function `_helper` is never used",
                "unused variable `unused_param`",
                "unused variable `a`",
            ]
        );
    }

    #[test]
    fn counts_uses_in_loops_matches_and_closures() {
        let m = messages(
            r#"
enum E:
    A(i32)
    B

fn main() -> i32:
    var total = 0
    let v = [1, 2, 3]
    for x in v:
        if x == 2:
            continue
        total += x
    let e = E.A(total)
    match e:
        case E.A(n):
            n
        case E.B:
            0
"#,
        );
        assert!(m.is_empty(), "{m:?}");
    }

    #[test]
    fn examples_are_clean() {
        for src in [
            include_str!("../../../examples/basics/primes.tvx"),
            include_str!("../../../examples/basics/sieve.tvx"),
        ] {
            let m = messages(src);
            assert!(m.is_empty(), "{m:?}");
        }
    }

    #[test]
    fn reports_cases_that_cannot_be_reached() {
        let m = messages(
            r#"
enum S:
    A
    B

fn f(s: S, n: Int) -> Int:
    let x = match s:
        case S.A:
            1
        case S.B:
            2
        case _:
            3
    let y = match n:
        case 1:
            1
        case n2 if n2 > 5:
            2
        case _:
            3
        case 2:
            4
    let z = match [n]:
        case [_, *_]:
            1
        case [1]:
            2
        case _:
            3
    x + y + z

fn main() -> i32:
    f(S.A, 1)
    0
"#,
        );
        assert_eq!(m, ["this `case` is never reached"; 3]);
        // The arm that `if x is P:` adds, and cases a guard may skip, are not reported.
        assert!(
            messages(
                r#"
fn f() -> Int:
    let o: Int? = Some(1)
    if o is Some(v) and v > 0:
        return v
    match o:
        case Some(v) if v > 1:
            return v
        case Some(_):
            return 0
        case None:
            return 1
    0
"#
            )
            .is_empty()
        );
    }

    fn only(src: &str, rules: &[Rule]) -> Vec<String> {
        let (ast, errs) = telvax_parser::parse(src);
        assert!(errs.is_empty(), "parse: {errs:?}");
        let (hir, diags) = telvax_hir::lower(&ast.unwrap());
        assert!(
            diags.is_empty(),
            "{:?}",
            diags.iter().map(|d| &d.message).collect::<Vec<_>>()
        );
        let mut config = Config::default();
        for r in Rule::ALL {
            config.set(r, Level::Allow);
        }
        for r in rules {
            config.set(*r, Level::Warn);
        }
        lint_with(&hir, &config)
            .into_iter()
            .map(|d| d.message)
            .collect()
    }

    #[test]
    fn new_rules_are_opt_in() {
        let src = "fn main() -> Int:\n    var x = 1\n    x\n";
        assert!(messages(src).is_empty());
        for r in [
            Rule::ShadowedName,
            Rule::UnusedImport,
            Rule::UnusedResult,
            Rule::AlwaysTrueComparison,
            Rule::UnnecessaryVar,
        ] {
            assert_eq!(r.default_level(), Level::Allow);
        }
    }

    #[test]
    fn reports_a_name_that_hides_an_outer_name() {
        let m = only(
            "fn main() -> Int:\n    let x = 1\n    if True:\n        let x = 2\n        x\n    x\n",
            &[Rule::ShadowedName],
        );
        assert_eq!(m, ["this name shadows a name from an outer scope"]);
        assert!(
            only(
                "fn main() -> Int:\n    let x = 1\n    let y = x\n    y\n",
                &[Rule::ShadowedName],
            )
            .is_empty()
        );
    }

    #[test]
    fn reports_unused_imports_and_keeps_used_ones() {
        let src = "from std.text import trim, repeat\n\nfn main() -> Text:\n    trim(\" a \")\n";
        assert_eq!(
            only(src, &[Rule::UnusedImport]),
            ["unused import `std.text.repeat`"]
        );
        let src = "import std.http.Status\n\nfn f() -> Result[Int, Status]:\n    Ok(1)\n\nfn main() -> Int:\n    1\n";
        assert!(only(src, &[Rule::UnusedImport]).is_empty(), "{src}");
    }

    #[test]
    fn reports_a_result_that_is_thrown_away() {
        let src = "fn maybe() -> Result[Int, Text]:\n    Ok(1)\n\nfn main() -> Int:\n    maybe()\n    0\n";
        assert_eq!(
            only(src, &[Rule::UnusedResult]),
            ["the `Result` returned here is never checked"]
        );
        let src = "fn maybe() -> Result[Int, Text]:\n    Ok(1)\n\nfn main() -> Result[Int, Text]:\n    maybe()\n";
        assert!(only(src, &[Rule::UnusedResult]).is_empty());
        let src = "fn maybe() -> Result[Int, Text]:\n    Ok(1)\n\nfn main() -> Result[Int, Text]:\n    let n = maybe()?\n    Ok(n)\n";
        assert!(only(src, &[Rule::UnusedResult]).is_empty());
    }

    #[test]
    fn reports_comparisons_that_cannot_change() {
        let src = "fn f(x: Int) -> Bool:\n    x == x\n\nfn g(x: Int) -> Bool:\n    x != x\n";
        assert_eq!(
            only(src, &[Rule::AlwaysTrueComparison]),
            [
                "this comparison is always true",
                "this comparison is always false"
            ]
        );
        let src = "fn f(x: Int, y: Int) -> Bool:\n    x == y\n";
        assert!(only(src, &[Rule::AlwaysTrueComparison]).is_empty());
        // NaN makes `x == x` false, so floats are not reported.
        let src = "fn f(x: f64) -> Bool:\n    x == x\n";
        assert!(only(src, &[Rule::AlwaysTrueComparison]).is_empty());
    }

    #[test]
    fn reports_a_var_that_is_never_reassigned() {
        assert_eq!(
            only(
                "fn main() -> Int:\n    var x = 1\n    x\n",
                &[Rule::UnnecessaryVar],
            ),
            ["`x` is a `var` but is never reassigned"]
        );
        assert!(
            only(
                "fn main() -> Int:\n    var x = 1\n    x += 1\n    x\n",
                &[Rule::UnnecessaryVar],
            )
            .is_empty()
        );
        assert!(
            only(
                "fn main() -> Int:\n    var xs = [1, 2]\n    xs[0] = 3\n    xs[0]\n",
                &[Rule::UnnecessaryVar],
            )
            .is_empty()
        );
    }
}
