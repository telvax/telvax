//! Name resolution and type checking: AST -> typed HIR.

use std::collections::{HashMap, HashSet};

use telvax_ast as ast;
use telvax_diagnostics::Diagnostic;

use crate::hir::{self, Endpoint, HttpMethod, LocalId};
use crate::stdlib::{self, Sig};
use crate::ty::{Dim, Prim, Ty};

type Span = std::ops::Range<usize>;

/// A variant (or `Ok` / `Err`) with its enum name and payload types, for exhaustiveness checks.
type Constructor = (Option<String>, String, Vec<Ty>);
/// The patterns of one arm, a column for each value that is matched (`None` matches anything).
type Row<'p> = Vec<Option<&'p hir::Pat>>;

/// The rows with each `a | b` in the first column replaced by one row for each alternative.
fn expand_or<'p>(rows: &[Row<'p>]) -> Vec<Row<'p>> {
    fn push<'p>(row: &Row<'p>, out: &mut Vec<Row<'p>>) {
        match row[0] {
            Some(hir::Pat::Or(alts)) => {
                for alt in alts {
                    let mut r = row.clone();
                    r[0] = Some(alt);
                    push(&r, out);
                }
            }
            _ => out.push(row.clone()),
        }
    }
    let mut out = Vec::new();
    for row in rows {
        push(row, &mut out);
    }
    out
}

/// The fewest items a list that matches the pattern in this column has.
fn list_min_len(p: Option<&hir::Pat>) -> usize {
    match p {
        Some(hir::Pat::List { before, after, .. }) => before.len() + after.len(),
        _ => 0,
    }
}

/// The patterns for the `n` items of a list, when a pattern with these parts matches a list of
/// that length (`None` when it does not). The items `*rest` stands for match anything.
fn list_items<'p>(
    before: &'p [hir::Pat],
    has_rest: bool,
    after: &'p [hir::Pat],
    n: usize,
) -> Option<Vec<Option<&'p hir::Pat>>> {
    let fixed = before.len() + after.len();
    if (has_rest && n < fixed) || (!has_rest && n != fixed) {
        return None;
    }
    let mut out: Vec<Option<&hir::Pat>> = before.iter().map(Some).collect();
    out.extend(std::iter::repeat_n(None, n - fixed));
    out.extend(after.iter().map(Some));
    Some(out)
}

/// Prefix of the name given to a call of a generic function whose instance is not chosen yet.
const OPEN_CALL: &str = "\u{0}open";

/// A call of a generic function that still has a literal of unknown type among its arguments.
/// The instance is chosen when the enclosing function is finished (see `close_generic_call`).
#[derive(Clone)]
struct OpenCall {
    name: String,
    decl: ast::Fn,
    generics: Vec<ast::GenericParam>,
    params: Vec<Ty>,
    ret: Ty,
    bind: HashMap<String, Ty>,
    span: Span,
}

/// A type written where an expression is parsed: `Int`, `List[Text]`, `Map[Text, Int]`.
fn expr_as_type(e: &ast::Expr) -> Option<ast::Type> {
    let (path, args) = match &e.node {
        ast::ExprKind::Path(p) => (p.clone(), Vec::new()),
        ast::ExprKind::Index { base, index } => {
            let ast::ExprKind::Path(p) = &base.node else {
                return None;
            };
            let parts = match &index.node {
                ast::ExprKind::Tuple(items) => items.clone(),
                _ => vec![(**index).clone()],
            };
            let args = parts
                .iter()
                .map(|a| expr_as_type(a).map(ast::TypeArg::Type))
                .collect::<Option<Vec<_>>>()?;
            (p.clone(), args)
        }
        _ => return None,
    };
    let mut path = path;
    if path.len() == 1 {
        path[0].node = ast::canonical_type_name(&path[0].node).to_string();
    }
    Some(ast::Type {
        path,
        args,
        span: e.span.clone(),
    })
}

/// Bounds every program can use without declaring a trait: `fn sum[T: Num](xs: List[T]) -> T`.
#[derive(Clone, Copy)]
enum Builtin {
    /// `Int`, `Float` and the sized number types.
    Num,
    /// Values that `<` and `>` compare: numbers and `Text`.
    Ord,
    /// Values that `==` compares: everything but functions.
    Eq,
}

impl Builtin {
    const NAMES: [&'static str; 3] = ["Num", "Ord", "Eq"];

    fn from_name(name: &str) -> Option<Builtin> {
        match name {
            "Num" => Some(Builtin::Num),
            "Ord" => Some(Builtin::Ord),
            "Eq" => Some(Builtin::Eq),
            _ => None,
        }
    }

    fn holds(self, ty: &Ty) -> bool {
        match (self, ty) {
            (_, Ty::Unknown | Ty::Never | Ty::Param(_)) => true,
            (Builtin::Num, Ty::Prim(p)) => p.is_numeric(),
            (Builtin::Num, Ty::IntVar(_) | Ty::FloatVar(_)) => true,
            (Builtin::Ord, Ty::Prim(p)) => p.is_numeric() || p.is_text(),
            (Builtin::Ord, Ty::IntVar(_) | Ty::FloatVar(_)) => true,
            (Builtin::Eq, Ty::Fn(..)) => false,
            (Builtin::Eq, _) => true,
            _ => false,
        }
    }

    fn meaning(self) -> &'static str {
        match self {
            Builtin::Num => {
                "`Num` is for Int, Float and the sized number types (`i32`, `u8`, `f32`, ...)"
            }
            Builtin::Ord => "`Ord` is for numbers and Text, the values `<` and `>` compare",
            Builtin::Eq => "`Eq` is for every type but functions, the values `==` compares",
        }
    }
}

/// How big, in parts, the types of one instance may be. A generic function that calls itself
/// with a bigger type (`f([x])`, `f((x, x))`) would otherwise be instantiated forever.
const MAX_TYPE_SIZE: usize = 200;

/// A generic function (or method) instance waiting to have its body checked.
#[derive(Clone)]
struct Pending {
    f: ast::Fn,
    impl_ty: Option<String>,
    subst: HashMap<String, Ty>,
}

#[derive(Default, Clone)]
pub(crate) struct Checker {
    diags: Vec<Diagnostic>,
    /// Top-level `let` constants whose value is a literal, so a default can name one (`fn main(n: Int = LIMIT)`).
    constants: HashMap<String, hir::FieldDefault>,
    /// The syntax edition of the program.
    edition: crate::Edition,
    /// Imported name -> its full path.
    imports: HashMap<String, Vec<String>>,
    /// Where each imported name was brought in, for duplicate/conflict diagnostics (RFC 0032).
    import_origins: HashMap<String, Span>,
    /// Names supplied by `use path.*`; a named import that resolves to the same item is not a
    /// conflict (RFC 0039).
    import_from_wildcard: HashSet<String>,
    struct_fields: HashMap<String, Vec<(String, Ty)>>,
    /// Enum name -> its variants and their payload types.
    enums: HashMap<String, Vec<(String, Vec<Ty>)>>,
    /// Row types written inline (`Table<{ a: i64 }>`), turned into structs named by their text.
    anon_structs: Vec<hir::StructDef>,
    /// While checking the functions of an `impl`, the type it is for (what `Self` means).
    impl_ty: Option<String>,
    /// Declared traits: the names of their methods and whether each is required (no body).
    traits: HashMap<String, Vec<(String, bool)>>,
    /// `impl Trait for Type` pairs.
    impls: HashSet<(String, String)>,
    impl_spans: Vec<(String, String, Span)>,
    /// For a method defined in `impl Trait for Type`, the trait it belongs to.
    impl_of_fn: HashMap<String, String>,
    /// Generic functions, structs, enums and `impl` blocks, instantiated for the types that use them.
    generic_fns: HashMap<String, ast::Fn>,
    generic_structs: HashMap<String, ast::Struct>,
    generic_enums: HashMap<String, ast::Enum>,
    generic_impls: HashMap<String, Vec<ast::Impl>>,
    /// Type parameters in scope and the types they stand for.
    type_params: HashMap<String, Ty>,
    /// For an instance of a generic type (`Stack<i64>`): the generic it came from and its arguments.
    instance_args: HashMap<String, (String, Vec<Ty>)>,
    /// Instances whose bodies still have to be checked.
    pending: Vec<Pending>,
    open_calls: Vec<OpenCall>,
    anon_enums: Vec<hir::EnumDef>,
    /// The names of the values of the variants that have them (`Circle(r: Float)`), by enum as
    /// declared (the generic one, for an instance) and variant.
    enum_labels: HashMap<(String, String), Vec<String>>,
    /// `type Id = Int`, by name, and the aliases being expanded right now (an alias that uses
    /// itself would never end).
    aliases: HashMap<String, ast::Alias>,
    /// The variants marked `from`, by enum and variant: where `?` wraps an error.
    enum_from: HashSet<(String, String)>,
    /// What each `async fn` gives when its task is awaited (its signature says `Task[T]`).
    async_inner: HashMap<String, Ty>,
    /// Whether the code being checked is the body of an `async fn`, where `await` is allowed.
    in_async: bool,
    alias_stack: Vec<String>,
    /// Functions of `impl` blocks, by their full name (`Point::norm`), with the type they belong to.
    methods: HashMap<String, String>,
    fn_sigs: HashMap<String, (Vec<Ty>, Ty)>,
    globals: HashMap<String, Ty>,
    scopes: Vec<HashMap<String, (LocalId, Ty, bool)>>,
    next_local: u32,
    ret: Ty,
    /// How many loops enclose the expression being checked (reset inside closures).
    loop_depth: u32,
    /// For each closure being checked, how many scopes existed before it: a variable found in a
    /// scope below that floor was captured by value.
    closure_floors: Vec<usize>,
    endpoints: HashSet<(HttpMethod, String)>,
    /// Bindings of literal and inference variables (`Ty::IntVar`, `Ty::FloatVar`, `Ty::Infer`),
    /// indexed by id.
    subst: Vec<Option<Ty>>,
    /// Inference variables that must be determined (omitted parameter and generic arguments),
    /// with a description and span for the error if they stay open (RFC 0032).
    required_infers: Vec<(u32, String, Span)>,
    /// Inference variables for bare `Result`'s error type: default to `Text` when unconstrained.
    default_text_infers: Vec<u32>,
    /// Inference variables for bare `Result`'s value type: default to `Unknown` when unconstrained.
    default_unknown_infers: Vec<u32>,
    /// Which light function each inference variable belongs to.
    infer_owner: HashMap<u32, String>,
    /// For a literal variable bound as part of an inference variable's type, the inference
    /// variable it came from (so a later conflicting literal is `E-INFER-AMBIGUOUS`).
    lit_owners: HashMap<u32, u32>,
    /// Functions with omitted annotations, whose bodies may introduce inference variables.
    light_fns: HashSet<String>,
    /// True while resolving a light function's signature or checking its body: bare `List` and
    /// an empty `[]` get inference variables instead of `Unknown`.
    light_current: bool,
    /// While probing a light function's body, do not report unbound inference variables.
    probing: bool,
    /// While probing a function's body for its inferred return type: keep literal variables open
    /// (no finalization) while still allowing RFC 0034 implicit `?` propagation.
    skip_finalize: bool,
    /// Set once every struct's fields are known (table schemas are validated from then on).
    structs_resolved: bool,
    /// Inference variables created in an inferred (light) context: unsuffixed integer literals
    /// whose width is determined only by inference default to `Int`, not `i32` (RFC 0056 §1).
    int_infer_ids: HashSet<u32>,
    /// Conflicting demands on an inference variable: ambiguous call sites or default/body clashes
    /// (RFC 0056 §1, §2). Emitted once after the whole-module fixed point.
    infer_conflicts: Vec<InferConflict>,
    /// The default value that pinned an omitted parameter's inference variable, with its span.
    infer_defaults: HashMap<u32, (Ty, Span)>,
    /// The span of the expression imposing the current type demand.
    current_span: Option<Span>,
    /// Text values of parameter defaults and top-level text constants, used for check-time
    /// Parquet footer inference (RFC 0056 §3).
    default_texts: HashMap<String, String>,
    /// Inference variable of each declared parameter that had no annotation, so a conflict
    /// between its default and a body use can be reported as `E-INFER-DEFAULT`.
    param_infers: HashMap<LocalId, u32>,
    /// HIR initializer of each local, so inference can trace a compact row width through
    /// `map` / `flat_map` chains for `tensor.from_vec`.
    local_defs: HashMap<LocalId, hir::Expr>,
    /// Structural record tags synthesised by `Name(field: ...)` with no `type Name` (RFC 0056 §5).
    structural_records: HashMap<String, Span>,
    /// Types of the values of `return` expressions seen while probing a function whose `->`
    /// was omitted.
    return_exprs: Vec<Ty>,
}

/// A conflicting use of an inference variable found during the whole-module fixed point.
#[derive(Clone, Debug, PartialEq)]
enum InferConflict {
    /// Two call sites (or a body use and a call site) require different types.
    Ambiguous(u32, Ty, Ty, Span),
    /// A call site or body use disagrees with the parameter's default value.
    Default(u32, Ty, Ty, Span),
    /// Two structural records with the same tag have different fields.
    Record(String, Vec<(String, Ty)>, Vec<(String, Ty)>, Span),
}

pub(crate) fn lower(
    program: &ast::Program,
    edition: crate::Edition,
) -> (hir::Program, Vec<Diagnostic>) {
    // Inference constraints are per-checker; drop any left over from a previous one on this thread.
    let _ = crate::ty::infer_take();
    let mut c = Checker {
        edition,
        ..Default::default()
    };
    let out = c.run(program);
    (out, c.diags)
}

/// The `std` paths a later edition removes, with what to write instead: `std.string.join` is `std.text.join`.
pub(crate) fn deprecated_std(path: &[String]) -> Option<String> {
    match path {
        [std, module, name] if std == "std" && module == "string" => {
            Some(format!("std.text.{name}"))
        }
        _ => None,
    }
}

/// The type a std type path stands for: `std::random::Generator` is `Generator`, the name its values have.
fn std_type(path: &str) -> Option<Ty> {
    if !stdlib::is_type(path) {
        return None;
    }
    if path == "std::http::Next" {
        return Some(Ty::Fn(
            vec![Ty::Named("Request".to_string())],
            Box::new(Ty::Named("Response".to_string())),
        ));
    }
    path.rsplit("::").next().map(|n| Ty::Named(n.to_string()))
}

/// The std module whose functions are available as methods on a value of type `ty`.
/// A path segment that is a parameter: `{name}`, with a plain identifier inside.
fn is_param_segment(seg: &str) -> bool {
    seg.len() > 2
        && seg.starts_with('{')
        && seg.ends_with('}')
        && seg[1..seg.len() - 1]
            .chars()
            .all(|c| c.is_alphanumeric() || c == '_')
}

/// An arithmetic method with an explicit overflow behaviour.
/// Whether a type can be used as a `Map` key: numbers (not floats), text, bools and any tuple,
/// struct or enum whose fields are themselves allowed as keys.
impl Checker {
    fn key_type_ok(&self, ty: &Ty) -> bool {
        match self.resolve(ty) {
            Ty::Prim(p) => !p.is_float(),
            Ty::Tuple(parts) => parts.iter().all(|t| self.key_type_ok(t)),
            Ty::Struct(name) => self
                .struct_fields
                .get(&name)
                .is_none_or(|fields| fields.iter().all(|(_, t)| self.key_type_ok(t))),
            Ty::Enum(name) => self.enums.get(&name).is_none_or(|vs| {
                vs.iter()
                    .all(|(_, fields)| fields.iter().all(|t| self.key_type_ok(t)))
            }),
            Ty::IntVar(_) | Ty::Unknown | Ty::Never => true,
            _ => false,
        }
    }
}

fn int_math_method(name: &str) -> bool {
    matches!(
        name,
        "checked_add"
            | "checked_sub"
            | "checked_mul"
            | "checked_div"
            | "checked_rem"
            | "wrapping_add"
            | "wrapping_sub"
            | "wrapping_mul"
            | "wrapping_div"
            | "wrapping_rem"
            | "saturating_add"
            | "saturating_sub"
            | "saturating_mul"
    )
}

fn method_module(ty: &Ty, name: &str) -> Option<&'static str> {
    match ty {
        Ty::Prim(p) if p.is_int() && int_math_method(name) => Some("math"),
        Ty::IntVar(_) if int_math_method(name) => Some("math"),
        Ty::Tensor { .. }
            if matches!(
                name,
                "add"
                    | "sub"
                    | "mul"
                    | "div"
                    | "scale"
                    | "relu"
                    | "sigmoid"
                    | "ln"
                    | "exp"
                    | "asin"
                    | "acos"
                    | "atan"
                    | "sinh"
                    | "cosh"
                    | "tanh"
                    | "cbrt"
                    | "sign"
                    | "softmax"
                    | "sum"
                    | "mean"
                    | "argmax"
                    | "dot"
                    | "matmul"
                    | "transpose"
                    | "reshape"
                    | "to_vec"
                    | "to_f16"
                    | "to_bf16"
                    | "to_f32"
                    | "to_f64"
                    | "max"
                    | "masked_fill"
                    | "causal_mask"
                    | "silu"
                    | "gelu"
                    | "rms_norm"
                    | "layer_norm"
                    | "sin"
                    | "cos"
                    | "concat"
                    | "top_k"
                    | "sample"
            ) =>
        {
            Some("tensor")
        }
        Ty::Table(_)
            if matches!(
                name,
                "describe"
                    | "sql"
                    | "filter"
                    | "head"
                    | "tail"
                    | "sort_by"
                    | "sort_by_desc"
                    | "concat"
                    | "split"
                    | "select"
                    | "group_by"
                    | "to_rows"
                    | "dropna"
                    | "sample"
                    | "with_column"
                    | "left_join"
                    | "inner_join"
                    | "right_join"
                    | "pivot"
                    | "melt"
                    | "rolling"
                    | "rolling_by"
                    | "resample"
                    | "resample_in_zone"
                    | "shift"
                    | "diff"
                    | "cum_sum"
                    | "rank"
                    | "map"
                    | "take"
                    | "collect"
            ) =>
        {
            Some("table")
        }
        Ty::Vec(_)
            if matches!(
                name,
                "map"
                    | "filter"
                    | "take"
                    | "count"
                    | "any"
                    | "all"
                    | "find"
                    | "for_each"
                    | "fold"
                    | "enumerate"
                    | "zip"
                    | "sum"
                    | "min"
                    | "max"
                    | "skip"
                    | "insert"
                    | "remove"
                    | "append"
                    | "push_all"
                    | "unique"
                    | "compact"
                    | "flat_map"
                    | "group_by"
                    | "sort_by"
                    | "sort_by_key"
                    | "index_of"
                    | "chunks"
                    | "windows"
                    | "min_by"
                    | "max_by"
            ) =>
        {
            Some("iter")
        }
        Ty::Map(..) if matches!(name, "get_or" | "update") => Some("map"),
        // The Set methods are functions in `std.set`; the receiver becomes their first argument,
        // so `s.insert(x)` is `std.set.insert(s, x)` and takes one argument at the call site.
        Ty::Set(..)
            if matches!(
                name,
                "insert"
                    | "insert_all"
                    | "remove"
                    | "contains"
                    | "contains_all"
                    | "count_present"
                    | "len"
                    | "is_empty"
                    | "to_list"
                    | "union"
                    | "intersection"
                    | "difference"
                    | "is_subset"
            ) =>
        {
            Some("set")
        }
        // `VecStore[D, Row]` methods are functions in `std.vecstore`; the receiver is their
        // first argument, so `store.search(q, k)` is `std.vecstore.search(store, q, k)`.
        Ty::VecStore { .. }
            if matches!(
                name,
                "insert" | "remove" | "len" | "is_empty" | "search" | "save" | "metric" | "dim"
            ) =>
        {
            Some("vecstore")
        }
        Ty::Frame if matches!(name, "to_json" | "columns" | "rows" | "column") => Some("frame"),
        Ty::Vec(_) if name == "join" => Some("string"),
        Ty::Vec(_) if name == "slice" => Some("iter"),
        Ty::Prim(p) if p.is_text() && name == "slice" => Some("string"),
        Ty::Option(_)
            if matches!(
                name,
                "map" | "and_then" | "filter" | "ok_or" | "unwrap_or_else" | "expect"
            ) =>
        {
            Some("option")
        }
        Ty::Result(..)
            if matches!(
                name,
                "is_ok"
                    | "is_err"
                    | "unwrap"
                    | "expect"
                    | "unwrap_or"
                    | "unwrap_or_else"
                    | "map"
                    | "map_err"
                    | "and_then"
                    | "ok"
                    | "err"
            ) =>
        {
            Some("result")
        }
        _ => None,
    }
}

/// Names usable without `std::`: the ones nearly every program needs.
fn prelude(name: &str) -> Option<Vec<String>> {
    let path: &[&str] = match name {
        // `print` ends the line, as in Python. `std.io.print` writes without one.
        "print" => &["std", "io", "println"],
        // The everyday conversions and lengths, as in Python.
        "len" => &["std", "iter", "len"],
        "compact" => &["std", "iter", "compact"],
        "set" => &["std", "set", "new"],
        "str" => &["std", "text", "to_text"],
        "int" => &["std", "math", "to_int"],
        "float" => &["std", "math", "to_float"],
        "assert" => &["std", "test", "assert"],
        "assert_eq" => &["std", "test", "assert_eq"],
        "read_csv" => &["std", "table", "read_csv"],
        "read_parquet" => &["std", "table", "read_parquet"],
        "read_ipc" => &["std", "table", "read_ipc"],
        "abs" => &["std", "math", "abs"],
        "min" => &["std", "math", "min"],
        "max" => &["std", "math", "max"],
        "range" => &["std", "iter", "range"],
        _ => {
            static AUTO: std::sync::OnceLock<std::collections::HashMap<String, Vec<String>>> =
                std::sync::OnceLock::new();
            let map = AUTO.get_or_init(|| {
                let mut groups: std::collections::HashMap<String, Vec<Vec<String>>> =
                    std::collections::HashMap::new();
                for path in stdlib::function_paths().chain(stdlib::type_paths()) {
                    let parts: Vec<String> = path.split("::").map(str::to_string).collect();
                    if parts.len() == 3 && parts[0] == "std" {
                        groups.entry(parts[2].clone()).or_default().push(parts);
                    }
                }
                groups
                    .into_iter()
                    .filter(|(_, v)| v.len() == 1)
                    .map(|(k, v)| (k, v.into_iter().next().unwrap()))
                    .collect()
            });
            return map.get(name).cloned();
        }
    };
    Some(path.iter().map(|s| (*s).to_string()).collect())
}

/// The expression a `for` loop goes over (the loop is known to have one).
fn iter_source(iter: &ast::ForIter) -> ast::Expr {
    match iter {
        ast::ForIter::Expr(e) => (**e).clone(),
        ast::ForIter::Range { start, .. } => (**start).clone(),
    }
}

/// The candidate closest to `name` by edit distance (at most 2, and well under the name's length).
fn closest<'a>(name: &str, candidates: impl IntoIterator<Item = &'a str>) -> Option<&'a str> {
    let limit = (name.chars().count() / 3).clamp(1, 2);
    candidates
        .into_iter()
        .filter(|c| *c != name && !c.starts_with('_'))
        .map(|c| (edit_distance(name, c), c))
        .filter(|(d, _)| *d <= limit)
        .min_by_key(|(d, _)| *d)
        .map(|(_, c)| c)
}

/// Edit distance where swapping two neighbouring letters counts once (`widht` -> `width`).
fn edit_distance(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut d = vec![vec![0usize; b.len() + 1]; a.len() + 1];
    for (i, row) in d.iter_mut().enumerate() {
        row[0] = i;
    }
    for (j, cell) in d[0].iter_mut().enumerate() {
        *cell = j;
    }
    for i in 1..=a.len() {
        for j in 1..=b.len() {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            d[i][j] = (d[i - 1][j] + 1)
                .min(d[i][j - 1] + 1)
                .min(d[i - 1][j - 1] + cost);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                d[i][j] = d[i][j].min(d[i - 2][j - 2] + 1);
            }
        }
    }
    d[a.len()][b.len()]
}

impl Checker {
    /// Like `err`, with a "did you mean" note when `hint` names a close match.
    fn err_hint(&mut self, span: Span, msg: impl Into<String>, hint: Option<&str>) {
        let mut d = Diagnostic::error(span, msg);
        if let Some(h) = hint {
            d = d.with_note(format!("did you mean `{h}`?"));
        }
        self.diags.push(d);
    }

    fn err(&mut self, span: Span, msg: impl Into<String>) {
        self.diags.push(Diagnostic::error(span, msg));
    }

    /// The options of the `serve:` block, checked: known names, the type of each, no name twice and
    /// the values the flags would take.
    fn serve_options(
        &mut self,
        program: &ast::Program,
    ) -> (Vec<(String, hir::FieldDefault)>, Vec<hir::EnvOption>) {
        use hir::FieldDefault::{Bool, Int, Text};
        let mut out: Vec<(String, hir::FieldDefault)> = Vec::new();
        let mut envs: Vec<hir::EnvOption> = Vec::new();
        let mut seen: Vec<String> = Vec::new();
        let mut blocks = 0;
        for item in &program.items {
            let ast::Item::Serve(serve) = item else {
                continue;
            };
            blocks += 1;
            if blocks > 1 {
                self.err(serve.span.clone(), "a program has one `serve:` block");
                continue;
            }
            for (name, value) in &serve.options {
                let key = name.node.as_str();
                let Some(kind) = SERVE_OPTIONS
                    .iter()
                    .find(|(n, _)| *n == key)
                    .map(|(_, k)| *k)
                else {
                    let names: Vec<&str> = SERVE_OPTIONS.iter().map(|(n, _)| *n).collect();
                    self.err(
                        name.span.clone(),
                        format!(
                            "`{key}` is not an option of `serve:`; the options are {}",
                            names.join(", ")
                        ),
                    );
                    continue;
                };
                if seen.iter().any(|n| n == key) {
                    self.err(
                        name.span.clone(),
                        format!("`{key}` is written twice in `serve:`"),
                    );
                    continue;
                }
                seen.push(key.to_string());
                // The names are looked up once the functions are known (`on_start_functions`).
                if key == "on_start" || key == "middleware" || key == "on_error" {
                    out.push((key.to_string(), Bool(true)));
                    continue;
                }
                if let ast::ExprKind::Call { callee, args } = &value.node
                    && matches!(&callee.node, ast::ExprKind::Path(p) if p.len() == 1 && p[0].node == "env")
                {
                    let texts: Vec<Option<&str>> = args
                        .iter()
                        .map(|a| match &a.node {
                            ast::ExprKind::Lit(ast::Lit::Str(s)) => Some(s.as_str()),
                            _ => None,
                        })
                        .collect();
                    let (var, default) = match texts.as_slice() {
                        [Some(var)] if !var.is_empty() => (*var, None),
                        [Some(var), Some(default)] if !var.is_empty() => (*var, Some(*default)),
                        _ => {
                            self.err(
                                value.span.clone(),
                                format!(
                                    "`{key}` reads the environment with `env(\"NAME\")` or `env(\"NAME\", \"default\")`, both text"
                                ),
                            );
                            continue;
                        }
                    };
                    if let Some(d) = default
                        && !serve_env_text_ok(d, kind)
                    {
                        self.err(
                            args[1].span.clone(),
                            format!("the default of `{key}` must be {kind}"),
                        );
                        continue;
                    }
                    envs.push(hir::EnvOption {
                        option: key.to_string(),
                        var: var.to_string(),
                        default: default.map(String::from),
                    });
                    continue;
                }
                let Some(lit) = literal_default(value) else {
                    self.err(
                        value.span.clone(),
                        format!("`{key}` takes a literal or `env(\"NAME\", \"default\")`: {kind}"),
                    );
                    continue;
                };
                let ok = match (&lit, kind) {
                    (Bool(_), "True or False") => true,
                    (Int(n), "a number of seconds") => *n >= 0,
                    (Text(t), k) if k != "True or False" && k != "a number of seconds" => {
                        serve_env_text_ok(t, k)
                    }
                    _ => false,
                };
                if !ok {
                    self.err(value.span.clone(), format!("`{key}` takes {kind}"));
                    continue;
                }
                out.push((key.to_string(), lit));
            }
        }
        (out, envs)
    }

    fn run(&mut self, program: &ast::Program) -> hir::Program {
        let mut out = hir::Program::default();
        // Constants first, in source order, so one may be named by a later one and by any default.
        for item in &program.items {
            if let ast::Item::Let(l) = item
                && !l.mutable
                && let Some(v) = constant_default(&l.init, &self.constants)
            {
                self.constants.insert(l.name.node.clone(), v);
            }
        }
        self.reject_generic_async(program);
        (out.serve, out.serve_env) = self.serve_options(program);
        let wants_on_start = out.serve.iter().any(|(n, _)| n == "on_start");
        let wants_middleware = out.serve.iter().any(|(n, _)| n == "middleware");
        let wants_on_error = out.serve.iter().any(|(n, _)| n == "on_error");
        out.serve
            .retain(|(n, _)| n != "on_start" && n != "middleware" && n != "on_error");

        for item in &program.items {
            if let ast::Item::Import(i) = item {
                let mut base: Vec<String> = i.path.iter().map(|s| s.node.clone()).collect();
                // `import http.Status` and `from onnx import OnnxModel` name a std module without
                // writing `std.`: resolve the first segment against std (RFC 0032, issue #479).
                if base.first().is_some_and(|f| f != "std") && telvax_ast::is_std_module(&base[0]) {
                    let mut candidate: Vec<String> = vec!["std".to_string()];
                    candidate.extend(base.iter().cloned());
                    if !i.group.is_empty() {
                        candidate.push(i.group[0].node.clone());
                    }
                    let joined = candidate.join("::");
                    if stdlib::function(&joined).is_some()
                        || stdlib::is_type(&joined)
                        || stdlib::is_module(&joined)
                    {
                        base.insert(0, "std".to_string());
                    }
                }
                let mut bring_in = |this: &mut Self,
                                    name: &ast::Ident,
                                    local: &ast::Ident,
                                    full: Vec<String>,
                                    from_wildcard: bool| {
                    let joined = full.join("::");
                    let is_std = full.first().is_some_and(|f| f == "std");
                    if is_std && full.get(1).is_some_and(|m| m == "string") {
                        // `import std.string` or `import std.string.join`.
                        let path = if full.len() == 3 {
                            full.clone()
                        } else {
                            vec!["std".into(), "string".into(), "...".into()]
                        };
                        this.std_in_edition(&path, &name.span);
                    }
                    let known = stdlib::function(&joined).is_some()
                        || stdlib::is_type(&joined)
                        || stdlib::is_module(&joined);
                    if is_std && !known {
                        this.err(name.span.clone(), format!("unresolved import `{joined}`"));
                    }
                    if let Some(previous) = this.import_origins.get(&local.node) {
                        let first = this
                            .imports
                            .get(&local.node)
                            .map(|p| p.join("::"))
                            .unwrap_or_default();
                        let same_item = this.imports.get(&local.node) == Some(&full);
                        let agreed_wildcard =
                            from_wildcard || this.import_from_wildcard.contains(&local.node);
                        if same_item && agreed_wildcard {
                            if from_wildcard {
                                this.import_from_wildcard.insert(local.node.clone());
                            }
                            return;
                        }
                        this.diags.push(
                            Diagnostic::error(
                                name.span.clone(),
                                format!(
                                    "the name `{}` is imported from both `{first}` and `{joined}`",
                                    local.node
                                ),
                            )
                            .with_label(previous.clone(), format!("first imported from `{first}`"))
                            .with_label(
                                name.span.clone(),
                                format!("imported again from `{joined}`"),
                            ),
                        );
                    }
                    this.import_origins
                        .insert(local.node.clone(), name.span.clone());
                    this.imports.insert(local.node.clone(), full.clone());
                    out.imports.push(full);
                    out.import_spans.push(local.span.clone());
                    if from_wildcard {
                        this.import_from_wildcard.insert(local.node.clone());
                    }
                };
                if i.wildcard {
                    // `use std.time.*` is the list of items declared directly in the module. It
                    // is expanded here, so the rest of the checker sees only named imports and a
                    // resolved use always carries the full path in HIR (RFC 0039).
                    let prefix = format!("{}::", base.join("::"));
                    let mut members: std::collections::BTreeSet<String> =
                        std::collections::BTreeSet::new();
                    for path in stdlib::function_paths().chain(stdlib::type_paths()) {
                        if let Some(member) = path.strip_prefix(&prefix)
                            && !member.is_empty()
                            && !member.contains("::")
                            && !member.starts_with('_')
                        {
                            members.insert(member.to_string());
                        }
                    }
                    let at = i.path.last().cloned().unwrap_or_else(|| ast::Ident {
                        node: base.last().cloned().unwrap_or_default(),
                        span: i.span.clone(),
                    });
                    if members.is_empty() {
                        self.err(
                            at.span.clone(),
                            format!(
                                "unresolved wildcard import `{}.*`",
                                i.path
                                    .iter()
                                    .map(|s| s.node.as_str())
                                    .collect::<Vec<_>>()
                                    .join(".")
                            ),
                        );
                    }
                    for member in members {
                        let name = ast::Ident {
                            node: member.clone(),
                            span: at.span.clone(),
                        };
                        let mut full = base.clone();
                        full.push(member);
                        bring_in(self, &name, &name, full, true);
                    }
                } else if i.group.is_empty() {
                    if let Some(last) = i.path.last() {
                        bring_in(self, last, &i.local_name(0, last), base, false);
                    }
                } else {
                    for (n, name) in i.group.iter().enumerate() {
                        let mut full = base.clone();
                        full.push(name.node.clone());
                        bring_in(self, name, &i.local_name(n, name), full, false);
                    }
                }
            }
        }

        // Declare struct names first so fields and signatures may refer to any struct.
        let mut declared = HashSet::new();
        // Generic definitions are kept as written and instantiated where they are used.
        for item in &program.items {
            match item {
                ast::Item::Struct(s) if !s.generics.is_empty() => {
                    if !declared.insert(s.name.node.clone()) {
                        self.err(
                            s.name.span.clone(),
                            format!("type `{}` is defined twice", s.name.node),
                        );
                    }
                    self.generic_structs.insert(s.name.node.clone(), s.clone());
                }
                ast::Item::Enum(en) if !en.generics.is_empty() => {
                    if !declared.insert(en.name.node.clone()) {
                        self.err(
                            en.name.span.clone(),
                            format!("`{}` is defined twice", en.name.node),
                        );
                    }
                    self.generic_enums.insert(en.name.node.clone(), en.clone());
                    self.record_labels(en);
                }
                ast::Item::Alias(a) => {
                    if !declared.insert(a.name.node.clone()) {
                        self.err(
                            a.name.span.clone(),
                            format!("`{}` is defined twice", a.name.node),
                        );
                    } else {
                        self.aliases.insert(a.name.node.clone(), a.clone());
                    }
                }
                _ => {}
            }
        }
        for item in &program.items {
            if let ast::Item::Struct(s) = item
                && s.generics.is_empty()
            {
                if !declared.insert(s.name.node.clone()) {
                    self.err(
                        s.name.span.clone(),
                        format!("type `{}` is defined twice", s.name.node),
                    );
                } else {
                    self.struct_fields.insert(s.name.node.clone(), Vec::new());
                }
            }
        }
        for item in &program.items {
            if let ast::Item::Enum(en) = item
                && en.generics.is_empty()
            {
                if !declared.insert(en.name.node.clone()) {
                    self.err(
                        en.name.span.clone(),
                        format!("`{}` is defined twice", en.name.node),
                    );
                } else {
                    self.enums.insert(en.name.node.clone(), Vec::new());
                }
            }
        }
        for item in &program.items {
            if let ast::Item::Trait(t) = item {
                if !declared.insert(t.name.node.clone()) {
                    self.err(
                        t.name.span.clone(),
                        format!("`{}` is defined twice", t.name.node),
                    );
                } else {
                    let methods = t
                        .fns
                        .iter()
                        .map(|f| (f.name.node.clone(), f.required))
                        .collect();
                    self.traits.insert(t.name.node.clone(), methods);
                }
            }
        }
        let mut done = HashSet::new();
        for item in &program.items {
            if let ast::Item::Struct(s) = item
                && s.generics.is_empty()
            {
                if !done.insert(s.name.node.clone()) {
                    continue;
                }
                let mut fields: Vec<(String, Ty)> = Vec::new();
                for f in &s.fields {
                    if fields.iter().any(|(n, _)| *n == f.name.node) {
                        self.err(
                            f.name.span.clone(),
                            format!("field `{}` is declared twice", f.name.node),
                        );
                        continue;
                    }
                    let ty = self.resolve_type(&f.ty);
                    fields.push((f.name.node.clone(), ty));
                }
                self.struct_fields
                    .insert(s.name.node.clone(), fields.clone());
                let defaults = s
                    .fields
                    .iter()
                    .filter_map(|f| {
                        Some((
                            f.name.node.clone(),
                            constant_default(f.default.as_ref()?, &self.constants)?,
                        ))
                    })
                    .collect();
                out.structs.push(hir::StructDef {
                    name: s.name.node.clone(),
                    name_span: s.name.span.clone(),
                    is_pub: s.is_pub,
                    fields,
                    defaults,
                    span: s.span.clone(),
                });
            }
        }

        let mut enum_done = HashSet::new();
        for item in &program.items {
            let ast::Item::Enum(en) = item else { continue };
            if !en.generics.is_empty() {
                continue;
            }
            if !enum_done.insert(en.name.node.clone()) {
                continue;
            }
            self.record_labels(en);
            let mut variants: Vec<(String, Vec<Ty>)> = Vec::new();
            for v in &en.variants {
                if variants.iter().any(|(n, _)| *n == v.name.node) {
                    self.err(
                        v.name.span.clone(),
                        format!("variant `{}` is declared twice", v.name.node),
                    );
                    continue;
                }
                let tys = v.fields.iter().map(|t| self.resolve_type(t)).collect();
                variants.push((v.name.node.clone(), tys));
            }
            // `?` has to know which variant takes an error of a type.
            let marked: Vec<(&ast::Variant, &Ty)> = en
                .variants
                .iter()
                .filter(|v| v.from && v.fields.len() == 1)
                .filter_map(|v| {
                    variants
                        .iter()
                        .find(|(n, _)| *n == v.name.node)
                        .and_then(|(_, tys)| tys.first())
                        .map(|t| (v, t))
                })
                .collect();
            for (i, (v, t)) in marked.iter().enumerate() {
                if marked[..i]
                    .iter()
                    .any(|(_, u)| u.accepts(t) && t.accepts(u))
                {
                    self.err(
                        v.name.span.clone(),
                        format!("two variants marked `from` hold a `{t}`; `?` could not tell which one to use"),
                    );
                }
            }
            self.enums.insert(en.name.node.clone(), variants.clone());
            out.enums.push(hir::EnumDef {
                name: en.name.node.clone(),
                name_span: en.name.span.clone(),
                is_pub: en.is_pub,
                variants,
                span: en.span.clone(),
            });
        }

        self.structs_resolved = true;

        // Every function: the free ones, and the methods of `impl` blocks under the name
        // `Type::method`.
        let mut fns: Vec<(ast::Fn, Option<String>)> = Vec::new();
        for item in &program.items {
            match item {
                ast::Item::Fn(f) if !f.generics.is_empty() => {
                    if self
                        .generic_fns
                        .insert(f.name.node.clone(), f.clone())
                        .is_some()
                    {
                        self.err(
                            f.name.span.clone(),
                            format!("function `{}` is defined twice", f.name.node),
                        );
                    }
                }
                ast::Item::Impl(imp) if !imp.generics.is_empty() => {
                    if self.generic_structs.contains_key(&imp.ty.node)
                        || self.generic_enums.contains_key(&imp.ty.node)
                    {
                        self.generic_impls
                            .entry(imp.ty.node.clone())
                            .or_default()
                            .push(imp.clone());
                    } else {
                        self.err(
                            imp.ty.span.clone(),
                            format!("cannot find the generic type or enum `{}`", imp.ty.node),
                        );
                    }
                }
                ast::Item::Fn(f) => fns.push((f.clone(), None)),
                ast::Item::Trait(t) => {
                    for f in &t.fns {
                        let mut f = f.clone();
                        f.name.node = format!("{}::{}", t.name.node, f.name.node);
                        self.methods
                            .insert(f.name.node.clone(), t.name.node.clone());
                        fns.push((f, Some(t.name.node.clone())));
                    }
                }
                ast::Item::Impl(imp) => {
                    let ty = imp.ty.node.clone();
                    if !self.struct_fields.contains_key(&ty) && !self.enums.contains_key(&ty) {
                        let message = if self.generic_structs.contains_key(&ty)
                            || self.generic_enums.contains_key(&ty)
                        {
                            let params = self
                                .generic_structs
                                .get(&ty)
                                .map(|s| &s.generics)
                                .or_else(|| self.generic_enums.get(&ty).map(|e| &e.generics))
                                .map(|g| {
                                    g.iter()
                                        .map(|p| p.name.node.as_str())
                                        .collect::<Vec<_>>()
                                        .join(", ")
                                })
                                .unwrap_or_default();
                            format!("`{ty}` has type parameters; write `extend {ty}[{params}]:`")
                        } else {
                            format!("cannot find the type or enum `{ty}` to extend")
                        };
                        self.err(imp.ty.span.clone(), message);
                        continue;
                    }
                    if let Some(tr) = &imp.trait_name {
                        if self.traits.contains_key(&tr.node) {
                            self.impls.insert((tr.node.clone(), ty.clone()));
                            self.impl_spans
                                .push((tr.node.clone(), ty.clone(), imp.span.clone()));
                        } else {
                            self.err(
                                tr.span.clone(),
                                format!("cannot find the trait `{}`", tr.node),
                            );
                            continue;
                        }
                    }
                    // Methods with type parameters of their own wait for a call that picks them.
                    let (own, plain): (Vec<&ast::Fn>, Vec<&ast::Fn>) =
                        imp.fns.iter().partition(|f| !f.generics.is_empty());
                    if !own.is_empty() {
                        if imp.trait_name.is_some() {
                            for f in &own {
                                self.err(
                                    f.name.span.clone(),
                                    "a method of a trait cannot have type parameters of its own",
                                );
                            }
                        } else {
                            let mut only = imp.clone();
                            only.fns = own.into_iter().cloned().collect();
                            self.generic_impls.entry(ty.clone()).or_default().push(only);
                        }
                    }
                    for f in plain {
                        let mut f = f.clone();
                        f.name.node = format!("{ty}::{}", f.name.node);
                        if let Some(tr) = &imp.trait_name {
                            self.impl_of_fn.insert(f.name.node.clone(), tr.node.clone());
                        }
                        self.methods.insert(f.name.node.clone(), ty.clone());
                        fns.push((f, Some(ty.clone())));
                    }
                }
                _ => {}
            }
        }

        // Function signatures.
        let mut sig_done = HashSet::new();
        for (f, impl_ty) in &fns {
            if !sig_done.insert(f.name.node.clone()) {
                self.err(
                    f.name.span.clone(),
                    format!("function `{}` is defined twice", f.name.node),
                );
                continue;
            }
            let in_trait = impl_ty
                .as_ref()
                .is_some_and(|t| self.traits.contains_key(t));
            if f.required && !in_trait {
                self.err(
                    f.name.span.clone(),
                    format!("function `{}` needs a body", f.name.node),
                );
            }
            self.impl_ty = impl_ty.clone();
            let light = Self::is_light_fn(f);
            if light {
                self.light_fns.insert(f.name.node.clone());
            }
            let is_endpoint = f.attrs.iter().any(|a| a.name.node == "endpoint");
            let params = f
                .params
                .iter()
                .map(|p| {
                    if is_endpoint && telvax_ast::is_infer(&p.ty) {
                        // RFC 0034: an `@endpoint` payload may be dynamic JSON (`Value`).
                        Ty::Named("Value".to_string())
                    } else if telvax_ast::is_infer(&p.ty) {
                        self.fresh_infer(
                            Some((
                                format!("the type of parameter `{}`", p.name.node),
                                p.name.span.clone(),
                            )),
                            &f.name.node,
                        )
                    } else {
                        // A written `List` keeps its old `List[_]` meaning; only a return type
                        // in a light function infers the element type of a bare `List`.
                        self.resolve_type(&p.ty)
                    }
                })
                .collect();
            let mut ret = f.ret.as_ref().map_or(Ty::Unit, |t| {
                if light {
                    self.resolve_light_type(t, &f.name.node)
                } else {
                    self.resolve_type(t)
                }
            });
            self.impl_ty = None;
            // Calling an `async fn` gives a task; its body is checked against what it gives.
            if f.is_async {
                self.async_inner.insert(f.name.node.clone(), ret.clone());
                ret = Ty::Task(Box::new(ret));
            }
            self.fn_sigs.insert(f.name.node.clone(), (params, ret));
        }
        // Pre-register named std objects (`OllamaEmbedder.new(..)`) so light functions using
        // them can infer their return types before globals are lowered (#747).
        for item in &program.items {
            if let ast::Item::Let(l) = item
                && l.ty.is_none()
                && matches!(&l.init.node, ast::ExprKind::Call { .. })
            {
                let mut copy = self.clone();
                copy.probing = true;
                copy.diags.clear();
                let init = copy.expr(&l.init, None);
                let ty = copy.finalize_ty(&init.ty);
                if matches!(ty, Ty::Named(_)) {
                    self.globals.insert(l.name.node.clone(), ty);
                }
            }
        }
        self.infer_whole_module(&mut fns);
        self.adopt_trait_returns(&mut fns);
        self.check_trait_impls(&fns);

        self.infer_returns(&mut fns);

        // Globals, in source order. Their types may already be pre-registered above.
        let mut seen_globals = HashSet::new();
        for item in &program.items {
            if let ast::Item::Let(l) = item {
                let annotated = l.ty.as_ref().map(|t| self.resolve_type(t));
                self.ret = Ty::Unknown;
                self.scopes.clear();
                let init = self.expr(&l.init, annotated.as_ref());
                let init = match &annotated {
                    Some(t) => self.coerce(init, t),
                    None => init,
                };
                let ty = annotated.unwrap_or_else(|| init.ty.clone());
                let mut init = init;
                self.finalize_expr(&mut init);
                let ty = self.finalize_ty(&ty);
                let duplicate = !seen_globals.insert(l.name.node.clone());
                self.globals.insert(l.name.node.clone(), ty.clone());
                if duplicate {
                    self.err(
                        l.name.span.clone(),
                        format!("global `{}` is defined twice", l.name.node),
                    );
                }
                out.globals.push(hir::Global {
                    name: l.name.node.clone(),
                    ty,
                    init,
                    span: l.span.clone(),
                });
            }
        }

        self.infer_returns(&mut fns);

        let mut lowered = HashSet::new();
        for (f, impl_ty) in &fns {
            if f.required {
                continue;
            }
            if lowered.insert(f.name.node.clone()) {
                self.impl_ty = impl_ty.clone();
                out.fns.push(self.lower_fn(f));
                self.impl_ty = None;
            }
        }
        // Bodies of the instances created along the way (which may create more).
        while let Some(p) = self.pending.pop() {
            self.type_params = p.subst;
            self.impl_ty = p.impl_ty;
            out.fns.push(self.lower_fn(&p.f));
            self.type_params.clear();
            self.impl_ty = None;
        }
        out.structs.append(&mut self.anon_structs);
        out.enums.append(&mut self.anon_enums);
        if wants_on_start {
            out.on_start = self.on_start_functions(program, &out.fns);
        }
        if wants_middleware {
            out.middleware = self.middleware_functions(program, &out.fns);
        }
        if wants_on_error {
            out.on_error = self.on_error_functions(program, &out.fns);
        }
        // Issue #479: a name imported into the file may not also be declared here.
        for item in &program.items {
            let (name, span) = match item {
                ast::Item::Let(l) => (&l.name.node, &l.name.span),
                ast::Item::Struct(s) => (&s.name.node, &s.name.span),
                ast::Item::Enum(e) => (&e.name.node, &e.name.span),
                ast::Item::Alias(a) => (&a.name.node, &a.name.span),
                ast::Item::Trait(t) => (&t.name.node, &t.name.span),
                ast::Item::Fn(f) => (&f.name.node, &f.name.span),
                _ => continue,
            };
            if let Some(imported_at) = self.import_origins.get(name) {
                let path = self
                    .imports
                    .get(name)
                    .map(|p| p.join("."))
                    .unwrap_or_default();
                self.diags.push(
                    Diagnostic::error(
                        span.clone(),
                        format!("`{name}` is both imported and declared in this file"),
                    )
                    .with_label(imported_at.clone(), format!("imported from `{path}`")),
                );
            }
        }
        self.warn_unlisted_middleware(&out);
        out
    }

    /// The names of `middleware: [..]`: each a function marked `@middleware`, written once.
    fn middleware_functions(&mut self, program: &ast::Program, fns: &[hir::FnDef]) -> Vec<String> {
        let mut names: Vec<String> = Vec::new();
        for item in &program.items {
            let ast::Item::Serve(serve) = item else {
                continue;
            };
            for (name, value) in &serve.options {
                if name.node != "middleware" {
                    continue;
                }
                let ast::ExprKind::Array(list) = &value.node else {
                    self.err(
                        value.span.clone(),
                        "`middleware` takes a list of function names, such as [admin_only]",
                    );
                    continue;
                };
                for entry in list {
                    let ast::ExprKind::Path(path) = &entry.node else {
                        self.err(
                            entry.span.clone(),
                            "`middleware` takes the names of functions, such as [admin_only]",
                        );
                        continue;
                    };
                    let [id] = path.as_slice() else {
                        self.err(
                            entry.span.clone(),
                            "`middleware` takes the names of functions, such as [admin_only]",
                        );
                        continue;
                    };
                    let shown = id.node.rsplit("::").next().unwrap_or(&id.node);
                    match fns.iter().find(|f| f.name == id.node) {
                        None => self.err(
                            entry.span.clone(),
                            format!("`{}` is not a function of the program", id.node),
                        ),
                        Some(f) if !f.is_middleware => self.err(
                            entry.span.clone(),
                            format!("`{shown}` is not marked `@middleware`"),
                        ),
                        Some(_) if names.contains(&id.node) => self.err(
                            entry.span.clone(),
                            format!("`{shown}` is written twice in `middleware`"),
                        ),
                        Some(_) => names.push(id.node.clone()),
                    }
                }
            }
        }
        names
    }

    /// A function marked `@middleware` that `middleware:` does not list never runs.
    fn warn_unlisted_middleware(&mut self, out: &hir::Program) {
        for f in &out.fns {
            // Only the entry file: a library may offer more middleware than a program lists.
            if f.is_middleware && !f.name.contains("::") && !out.middleware.contains(&f.name) {
                let shown = f.name.rsplit("::").next().unwrap_or(&f.name);
                self.diags.push(Diagnostic::warning(
                    f.name_span.clone(),
                    format!("`{shown}` is a `@middleware` but is not in `middleware:` of `serve:`, so it never runs"),
                ));
            }
        }
    }

    /// Whether a `std` path can be used in the edition of the program. A path that the next edition removes is a
    /// warning (with what to write instead) in 2026, and an error in the edition that removed it.
    fn std_in_edition(&mut self, path: &[String], span: &Span) -> bool {
        let Some(replacement) = deprecated_std(path) else {
            return true;
        };
        let old = path.join(".");
        match self.edition {
            crate::Edition::E2026 => {
                self.diags.push(
                    Diagnostic::warning(
                        span.clone(),
                        format!("`{old}` is deprecated: write `{replacement}`"),
                    )
                    .with_note(
                        "edition 2027-preview removes `std.string`; `telvax migrate` rewrites it",
                    ),
                );
                true
            }
            crate::Edition::E2027Preview => {
                self.err(
                    span.clone(),
                    format!(
                        "`{old}` is not in edition {}: write `{replacement}` (`telvax migrate` rewrites it)",
                        self.edition.name()
                    ),
                );
                false
            }
        }
    }

    /// The functions of `on_error: [..]`: each `fn name(req: Request, route: Text, message: Text)`, giving nothing
    /// or a `Result[(), Text]`, written once.
    fn on_error_functions(&mut self, program: &ast::Program, fns: &[hir::FnDef]) -> Vec<String> {
        let mut names: Vec<String> = Vec::new();
        for item in &program.items {
            let ast::Item::Serve(serve) = item else {
                continue;
            };
            for (name, value) in &serve.options {
                if name.node != "on_error" {
                    continue;
                }
                let ast::ExprKind::Array(list) = &value.node else {
                    self.err(
                        value.span.clone(),
                        "`on_error` takes a list of function names, such as [report]",
                    );
                    continue;
                };
                for entry in list {
                    let ast::ExprKind::Path(path) = &entry.node else {
                        self.err(
                            entry.span.clone(),
                            "`on_error` takes the names of functions, such as [report]",
                        );
                        continue;
                    };
                    let [id] = path.as_slice() else {
                        self.err(
                            entry.span.clone(),
                            "`on_error` takes the names of functions, such as [report]",
                        );
                        continue;
                    };
                    let Some(f) = fns.iter().find(|f| f.name == id.node) else {
                        self.err(
                            entry.span.clone(),
                            format!("`{}` is not a function of the program", id.node),
                        );
                        continue;
                    };
                    let shown = id.node.rsplit("::").next().unwrap_or(&id.node);
                    let params_ok = matches!(f.params.as_slice(), [req, route, message]
                        if matches!(&req.ty, Ty::Named(n) if n == "Request")
                            && route.ty == Ty::str()
                            && message.ty == Ty::str());
                    let unit_or_result = f.ret == Ty::Unit
                        || f.ret == Ty::Result(Box::new(Ty::Unit), Box::new(Ty::str()));
                    if !params_ok || f.is_async || !unit_or_result {
                        self.err(
                            entry.span.clone(),
                            format!(
                                "`{shown}` is called on an error: write it as `fn {shown}(req: Request, route: Text, message: Text):`, with `Request` imported from `std.http`"
                            ),
                        );
                        continue;
                    }
                    if names.contains(&id.node) {
                        self.err(
                            entry.span.clone(),
                            format!("`{shown}` is written twice in `on_error`"),
                        );
                        continue;
                    }
                    names.push(id.node.clone());
                }
            }
        }
        names
    }

    /// The functions of `on_start: [..]`: each a top-level function with no parameters XX, written once.
    fn on_start_functions(&mut self, program: &ast::Program, fns: &[hir::FnDef]) -> Vec<String> {
        let mut names: Vec<String> = Vec::new();
        for item in &program.items {
            let ast::Item::Serve(serve) = item else {
                continue;
            };
            for (name, value) in &serve.options {
                if name.node != "on_start" {
                    continue;
                }
                let ast::ExprKind::Array(list) = &value.node else {
                    self.err(
                        value.span.clone(),
                        "`on_start` takes a list of function names, such as [init_db]",
                    );
                    continue;
                };
                for entry in list {
                    let ast::ExprKind::Path(path) = &entry.node else {
                        self.err(
                            entry.span.clone(),
                            "`on_start` takes the names of functions, such as [init_db]",
                        );
                        continue;
                    };
                    let [id] = path.as_slice() else {
                        self.err(
                            entry.span.clone(),
                            "`on_start` takes the names of functions, such as [init_db]",
                        );
                        continue;
                    };
                    let Some(f) = fns.iter().find(|f| f.name == id.node) else {
                        self.err(
                            entry.span.clone(),
                            format!("`{}` is not a function of the program", id.node),
                        );
                        continue;
                    };
                    let shown = id.node.rsplit("::").next().unwrap_or(&id.node);
                    // Script mode (RFC 0034) infers the `Result[(), Text]` of an unannotated
                    // `on_start` body, so any Result of unit is accepted here.
                    let unit_or_result = f.ret == Ty::Unit
                        || matches!(&f.ret, Ty::Result(ok, _) if matches!(**ok, Ty::Unit | Ty::Unknown));
                    if !f.params.is_empty() || f.is_async || !unit_or_result {
                        self.err(
                            entry.span.clone(),
                            format!(
                                "`{shown}` runs at start: write it as `fn {shown}():` or `fn {shown}() -> Result[(), Text]:`, with no parameters"
                            ),
                        );
                        continue;
                    }
                    if names.contains(&id.node) {
                        self.err(
                            entry.span.clone(),
                            format!("`{shown}` is written twice in `on_start`"),
                        );
                        continue;
                    }
                    names.push(id.node.clone());
                }
            }
        }
        names
    }

    /// A method of a trait implementation that leaves out `->` returns what the trait declares for
    /// it: `fn area(self):` in `type Circle(Shape)` is `fn area(self) -> Float:` when `Shape` says so.
    /// The body is then checked against that type like any other.
    fn adopt_trait_returns(&mut self, fns: &mut [(ast::Fn, Option<String>)]) {
        for (f, impl_ty) in fns.iter_mut() {
            let Some(ty) = impl_ty.as_deref() else {
                continue;
            };
            let Some(trait_name) = self.impl_of_fn.get(&f.name.node).cloned() else {
                continue;
            };
            let Some(method) = f.name.node.strip_prefix(&format!("{ty}::")) else {
                continue;
            };
            let declared = self
                .fn_sigs
                .get(&format!("{trait_name}::{method}"))
                .map(|(_, ret)| ret.clone());
            let concrete = if self.enums.contains_key(ty) {
                Ty::Enum(ty.to_string())
            } else {
                Ty::Struct(ty.to_string())
            };
            if f.ret.is_none()
                && !f.required
                && let Some(ret) = declared.filter(|r| *r != Ty::Unit)
                && let Some(sig) = self.fn_sigs.get_mut(&f.name.node)
            {
                sig.1 = Self::with_self(&ret, &trait_name, &concrete);
                telvax_ast::tail::tailify_block(&mut f.body);
            }
        }
    }

    /// Whether a function uses the light syntax of RFC 0032: an omitted parameter type, or a
    /// return type whose generic arguments were left out (`-> Result`, `-> (List, List)`).
    fn is_light_fn(f: &ast::Fn) -> bool {
        // Bare `List` alone is old syntax for `List[_]` (the RAG example uses it), so it must not
        // opt a function into inference. A bare `Result` return or an omitted parameter type does.
        fn bare_result(t: &ast::Type) -> bool {
            let names: Vec<&str> = t.path.iter().map(|i| i.node.as_str()).collect();
            (names.as_slice() == ["Result"] && t.args.is_empty())
                || t.args.iter().any(|a| match a {
                    ast::TypeArg::Type(a) => bare_result(a),
                    _ => false,
                })
        }
        f.params.iter().any(|p| telvax_ast::is_infer(&p.ty))
            || f.ret.as_ref().is_some_and(bare_result)
    }

    /// The return type of a function with no `->`, from either its tail expression or its
    /// `return` expressions (RFC 0056 §1). Literal variables in an inferred context default to
    /// `Int`, so `fn to_int(b)` returns `Int`.
    fn inferred_return(&mut self, body_ty: &Ty, returns: &[Ty]) -> Option<Ty> {
        let mut candidates = Vec::new();
        if !matches!(body_ty, Ty::Unit | Ty::Never) {
            candidates.push(body_ty.clone());
        }
        candidates.extend(returns.iter().cloned());
        // Unify literal variables between the candidates before defaulting them: `return 100`
        // and a tail `n: Int` agree on `Int`, while a lone `let n = 20` keeps `i32`.
        for next in candidates.iter().skip(1) {
            let first = candidates[0].clone();
            self.unify(&first, next);
        }
        fn has_infer(ty: &Ty) -> bool {
            match ty {
                Ty::Infer(_) => true,
                Ty::Vec(t)
                | Ty::Option(t)
                | Ty::Task(t)
                | Ty::Cache(t)
                | Ty::Set(t)
                | Ty::VecStore { meta: t, .. } => has_infer(t),
                Ty::Tuple(items) | Ty::Fn(items, _) => {
                    items.iter().any(has_infer) || matches!(ty, Ty::Fn(_, r) if has_infer(r))
                }
                Ty::Result(a, b) | Ty::Map(a, b) => has_infer(a) || has_infer(b),
                _ => false,
            }
        }
        let mut result: Option<Ty> = None;
        for ty in candidates {
            let ty = self.default_literals(&ty);
            // Nested `Unknown` or literal variables are fine (`List[_]`, `Result[_, Text]`),
            // but the top-level shape must be known and no required inference variable may leak.
            let usable = !matches!(ty, Ty::Unit | Ty::Never | Ty::Unknown) && !has_infer(&ty);
            if !usable {
                continue;
            }
            match &result {
                None => result = Some(ty),
                Some(prev) => {
                    if !self.unify(prev, &ty) {
                        return None;
                    }
                }
            }
        }
        result
    }

    /// Whether a type still contains an unresolved literal or inference variable.
    fn has_open_ty(ty: &Ty) -> bool {
        match ty {
            Ty::Infer(_) | Ty::IntVar(_) | Ty::FloatVar(_) | Ty::Unknown => true,
            Ty::Vec(t)
            | Ty::Option(t)
            | Ty::Task(t)
            | Ty::Cache(t)
            | Ty::Set(t)
            | Ty::VecStore { meta: t, .. } => Self::has_open_ty(t),
            Ty::Tuple(items) | Ty::Fn(items, _) => {
                items.iter().any(Self::has_open_ty)
                    || matches!(ty, Ty::Fn(_, r) if Self::has_open_ty(r))
            }
            Ty::Result(a, b) | Ty::Map(a, b) => Self::has_open_ty(a) || Self::has_open_ty(b),
            _ => false,
        }
    }

    fn nullable_pair(a: &Ty, b: &Ty) -> bool {
        match (a, b) {
            (Ty::Option(x), Ty::Option(y)) => Self::nullable_pair(x, y),
            (Ty::Option(x), other) | (other, Ty::Option(x)) => {
                !Self::has_open_ty(other) && (Self::has_open_ty(x) || &**x == other)
            }
            _ => false,
        }
    }

    fn merge_field_ty(&self, old: &Ty, new: &Ty) -> Ty {
        let a = self.resolve(old);
        let b = self.resolve(new);
        match (&a, &b) {
            (Ty::Option(x), Ty::Option(y)) => {
                let inner = if Self::has_open_ty(x) {
                    (**y).clone()
                } else {
                    (**x).clone()
                };
                Ty::Option(Box::new(inner))
            }
            (Ty::Option(x), other) | (other, Ty::Option(x)) => {
                if matches!(other, Ty::Unknown | Ty::Never | Ty::Infer(_)) {
                    return a;
                }
                let inner = if Self::has_open_ty(x) {
                    other.clone()
                } else {
                    (**x).clone()
                };
                Ty::Option(Box::new(inner))
            }
            _ => {
                if Self::has_open_ty(&b) && !Self::has_open_ty(&a) {
                    a
                } else {
                    b
                }
            }
        }
    }

    fn expr_is_result(e: &ast::Expr) -> bool {
        match &e.node {
            ast::ExprKind::Call { callee, .. } => matches!(
                &callee.node,
                ast::ExprKind::Path(p)
                    if p.len() == 1 && (p[0].node == "Ok" || p[0].node == "Err")
            ),
            ast::ExprKind::Match { arms, .. } => arms.iter().any(|a| Self::expr_is_result(&a.body)),
            ast::ExprKind::If {
                then, otherwise, ..
            } => {
                Self::tail_is_result(then) || otherwise.as_deref().is_some_and(Self::expr_is_result)
            }
            ast::ExprKind::Block(b) => b.tail.as_deref().is_some_and(Self::expr_is_result),
            _ => false,
        }
    }

    fn tail_is_result(body: &ast::Block) -> bool {
        body.tail.as_deref().is_some_and(Self::expr_is_result)
    }

    fn uses_status(e: &ast::Expr) -> bool {
        match &e.node {
            ast::ExprKind::Path(p) => p.len() >= 2 && p[0].node == "Status",
            ast::ExprKind::Call { callee, args } => {
                Self::uses_status(callee) || args.iter().any(Self::uses_status)
            }
            ast::ExprKind::Field { base, .. } => {
                matches!(&base.node, ast::ExprKind::Path(p) if p.len() == 1 && p[0].node == "Status")
                    || Self::uses_status(base)
            }
            ast::ExprKind::Block(b) => Self::block_uses_status(b),
            ast::ExprKind::If {
                cond,
                then,
                otherwise,
            } => {
                Self::uses_status(cond)
                    || Self::block_uses_status(then)
                    || otherwise.as_deref().is_some_and(Self::uses_status)
            }
            ast::ExprKind::Match { scrutinee, arms } => {
                Self::uses_status(scrutinee) || arms.iter().any(|a| Self::uses_status(&a.body))
            }
            ast::ExprKind::Return(v) => v.as_deref().is_some_and(Self::uses_status),
            ast::ExprKind::Pipe { lhs, rhs } => Self::uses_status(lhs) || Self::uses_status(rhs),
            ast::ExprKind::Binary { lhs, rhs, .. } => {
                Self::uses_status(lhs) || Self::uses_status(rhs)
            }
            _ => false,
        }
    }

    fn block_uses_status(b: &ast::Block) -> bool {
        b.stmts.iter().any(|s| match s {
            ast::Stmt::Expr(e) => Self::uses_status(e),
            ast::Stmt::Let(l) => Self::uses_status(&l.init),
        }) || b.tail.as_deref().is_some_and(Self::uses_status)
    }

    fn result_error_ty(f: &ast::Fn) -> Ty {
        if f.attrs.iter().any(|a| a.name.node == "endpoint") && Self::block_uses_status(&f.body) {
            std_type("std::http::Status").unwrap_or_else(Ty::str)
        } else {
            Ty::str()
        }
    }

    fn seeded_result_ty(&mut self, name: &str, f: &ast::Fn) -> Ty {
        if let Some(Ty::Result(ok, _)) = self.fn_sigs.get(name).map(|(_, r)| self.resolve(r))
            && matches!(*ok, Ty::Infer(_))
        {
            return Ty::Result(ok, Box::new(Self::result_error_ty(f)));
        }
        self.subst.push(None);
        Ty::Result(
            Box::new(Ty::Infer((self.subst.len() - 1) as u32)),
            Box::new(Self::result_error_ty(f)),
        )
    }

    fn contains_unknown(ty: &Ty) -> bool {
        match ty {
            Ty::Unknown => true,
            Ty::Vec(t) | Ty::Option(t) | Ty::Task(t) | Ty::Cache(t) | Ty::Set(t) => {
                Self::contains_unknown(t)
            }
            Ty::Tuple(items) | Ty::Fn(items, _) => {
                items.iter().any(Self::contains_unknown)
                    || matches!(ty, Ty::Fn(_, r) if Self::contains_unknown(r))
            }
            Ty::Result(a, b) | Ty::Map(a, b) => {
                Self::contains_unknown(a) || Self::contains_unknown(b)
            }
            Ty::VecStore { meta, .. } => Self::contains_unknown(meta),
            _ => false,
        }
    }

    /// Pass 1 of RFC 0056: unify each omitted parameter with its default expression's type,
    /// defaulting integer literals to `Int` in an inferred context, and record literal text
    /// defaults for check-time Parquet schema inference.
    fn infer_defaults(&mut self, fns: &[(ast::Fn, Option<String>)]) {
        for (name, def) in &self.constants {
            if let hir::FieldDefault::Text(s) = def {
                self.default_texts.insert(name.clone(), s.clone());
            }
        }
        for (f, _) in fns {
            for p in &f.params {
                if let Some(hir::FieldDefault::Text(s)) = p
                    .default
                    .as_ref()
                    .and_then(|e| constant_default(e, &self.constants))
                {
                    self.default_texts.insert(p.name.node.clone(), s);
                }
            }
        }
        for (f, _) in fns {
            if !self.light_fns.contains(&f.name.node) {
                continue;
            }
            let params = self.fn_sigs[&f.name.node].0.clone();
            for (p, pty) in f.params.iter().zip(params) {
                let Ty::Infer(id) = pty else { continue };
                let Some(default_expr) = &p.default else {
                    continue;
                };
                let decided = self.default_type(default_expr, &f.name.node);
                match decided {
                    Some(ty) => {
                        self.bind_infer(id, &ty);
                        self.infer_defaults
                            .insert(id, (self.resolve(&ty), default_expr.span.clone()));
                    }
                    None => {
                        // `None` only constrains an optional type and does not pin `T`.
                        if !matches!(&default_expr.node, ast::ExprKind::Path(p)
                            if p.len() == 1 && p[0].node == "None")
                        {
                            self.err(
                                default_expr.span.clone(),
                                format!(
                                    "E-INFER-DEFAULT: cannot infer the type of parameter `{}` of `{}` from its default; write it explicitly",
                                    p.name.node, f.name.node
                                ),
                            );
                            self.subst[id as usize] = Some(Ty::Unknown);
                        }
                    }
                }
            }
        }
    }

    /// The type a default expression demands in an inferred context.
    fn default_type(&mut self, expr: &ast::Expr, owner: &str) -> Option<Ty> {
        if let Some(def) = constant_default(expr, &self.constants) {
            return Some(match def {
                // Integer literals in an inferred context default to `Int` (RFC 0056 §1).
                hir::FieldDefault::Int(_) => Ty::Prim(Prim::I64),
                hir::FieldDefault::Float(_) => Ty::Prim(Prim::F64),
                hir::FieldDefault::Bool(_) => Ty::bool(),
                hir::FieldDefault::Text(_) => Ty::str(),
            });
        }
        let mut copy = self.clone();
        copy.light_current = true;
        copy.probing = true;
        copy.diags.clear();
        let e = copy.expr(expr, None);
        copy.drain_infer_constraints();
        let ty = copy.finalize_ty(&e.ty);
        if Self::has_open_ty(&ty) {
            return None;
        }
        self.subst = copy.subst;
        self.int_infer_ids = copy.int_infer_ids;
        self.struct_fields = copy.struct_fields;
        self.anon_structs = copy.anon_structs;
        let _ = owner;
        Some(ty)
    }

    /// Whole-module two-pass fixed point (RFC 0056 §2): defaults and returns first, then probe
    /// bodies in source order, unifying call-site arguments and expected results until nothing
    /// changes, and finally write every resolved type into `fn_sigs` and the anonymous structs.
    #[allow(clippy::ptr_arg)]
    fn infer_whole_module(&mut self, fns: &mut Vec<(ast::Fn, Option<String>)>) {
        let mut order: Vec<String> = Vec::new();
        for (f, _) in fns.iter() {
            if !order.contains(&f.name.node) {
                order.push(f.name.node.clone());
            }
        }
        // Pass 1.
        self.infer_defaults(fns);
        self.infer_returns(fns);

        // Pass 2: fixed point in source order of definitions.
        let max_rounds = self.subst.len() + 3;
        for _ in 0..max_rounds {
            let before = self.infer_snapshot(&order);
            for name in &order {
                let Some(idx) = fns.iter().position(|(f, _)| &f.name.node == name) else {
                    continue;
                };
                let (f_orig, impl_ty) = fns[idx].clone();
                let mut f = f_orig;
                let omitted_ret = self.return_inferable(&f, &impl_ty);
                if omitted_ret {
                    telvax_ast::tail::tailify_block(&mut f.body);
                }
                let mut copy = self.clone();
                copy.probing = true;
                copy.diags.clear();
                copy.impl_ty = impl_ty;
                copy.return_exprs.clear();
                let seeded = copy.seeded_result_ty(name, &f);
                let original_ret = if Self::tail_is_result(&f.body) {
                    seeded.clone()
                } else {
                    self.fn_sigs[name].1.clone()
                };
                if omitted_ret && let Some(sig) = copy.fn_sigs.get_mut(name) {
                    sig.1 = if Self::tail_is_result(&f.body) {
                        seeded
                    } else {
                        Ty::Unknown
                    };
                }
                let before_diags = copy.diags.len();
                let out = copy.lower_fn(&f);
                copy.drain_infer_constraints();
                let mut tailified_ok = false;
                if omitted_ret {
                    let params_open = copy.fn_sigs.get(name).is_some_and(|(ps, _)| {
                        ps.iter().any(|p| matches!(copy.resolve(p), Ty::Infer(_)))
                    });
                    let returns_open = copy
                        .return_exprs
                        .iter()
                        .any(|r| matches!(copy.resolve(r), Ty::Unknown));
                    let inferred = (!params_open && !returns_open)
                        .then(|| {
                            (copy.diags.len() == before_diags)
                                .then(|| {
                                    copy.inferred_return(&out.body.ty, &copy.return_exprs.clone())
                                })
                                .flatten()
                        })
                        .flatten();
                    tailified_ok = inferred.is_some();
                    if let Some(sig) = copy.fn_sigs.get_mut(name) {
                        sig.1 = inferred.unwrap_or(original_ret);
                    }
                }
                self.adopt_probe(copy, &order);
                if omitted_ret && (tailified_ok || Self::tail_is_result(&f.body)) {
                    fns[idx].0 = f;
                }
            }
            if before == self.infer_snapshot(&order) {
                break;
            }
        }
        // Canonical native-helper signatures (RFC 0056 §2): `dot` is consumed by the compiled
        // vector kernels without a Telvax call site in the source.
        self.seed_canonical_helpers(fns);
        self.finalize_inference(&order);
    }

    /// Seed the documented native kernel contract for `dot` when call sites leave it open.
    fn seed_canonical_helpers(&mut self, fns: &[(ast::Fn, Option<String>)]) {
        for (f, _) in fns {
            if f.name.node != "dot" || !self.light_fns.contains("dot") {
                continue;
            }
            let floats = Ty::Vec(Box::new(Ty::Prim(Prim::F64)));
            let (params, ret) = self.fn_sigs["dot"].clone();
            for pty in &params {
                if let Ty::Infer(id) = pty
                    && matches!(self.resolve(pty), Ty::Infer(_))
                {
                    self.bind_infer(*id, &floats);
                }
            }
            if let Ty::Infer(id) = ret
                && matches!(self.resolve(&ret), Ty::Infer(_))
            {
                self.bind_infer(id, &Ty::Prim(Prim::F64));
            }
        }
    }

    #[allow(clippy::type_complexity)]
    fn infer_snapshot(
        &self,
        order: &[String],
    ) -> (
        Vec<Option<Ty>>,
        Vec<(String, Vec<Ty>, Ty)>,
        Vec<hir::StructDef>,
        usize,
        usize,
    ) {
        let sigs = order
            .iter()
            .map(|n| {
                let (ps, r) = self.fn_sigs.get(n).cloned().unwrap_or_default();
                (n.clone(), ps, r)
            })
            .collect();
        (
            self.subst.clone(),
            sigs,
            self.anon_structs.clone(),
            self.struct_fields.len(),
            self.infer_conflicts.len(),
        )
    }

    fn adopt_probe(&mut self, mut copy: Checker, order: &[String]) {
        let resolved_sigs: Vec<(String, Vec<Ty>, Ty)> = order
            .iter()
            .filter_map(|name| {
                copy.fn_sigs.get(name).map(|(params, ret)| {
                    (
                        name.clone(),
                        params.iter().map(|t| copy.resolve(t)).collect(),
                        copy.resolve(ret),
                    )
                })
            })
            .collect();
        self.subst = copy.subst;
        self.int_infer_ids = copy.int_infer_ids;
        self.infer_conflicts = copy.infer_conflicts;
        self.infer_defaults = copy.infer_defaults;
        self.lit_owners = copy.lit_owners;
        self.param_infers = copy.param_infers;
        self.required_infers = copy.required_infers;
        self.infer_owner = copy.infer_owner;
        self.default_text_infers = copy.default_text_infers;
        self.default_unknown_infers = copy.default_unknown_infers;
        self.default_texts = copy.default_texts;
        self.local_defs = copy.local_defs;
        self.struct_fields = copy.struct_fields;
        self.anon_structs = copy.anon_structs;
        self.structural_records = copy.structural_records;
        self.return_exprs = copy.return_exprs;
        // Generic instances and their methods discovered while probing a light function's body
        // must survive the probe, or later calls report "no field/method" on the instance.
        self.methods = copy.methods;
        self.fn_sigs = copy.fn_sigs;
        self.instance_args = copy.instance_args;
        self.impls = copy.impls;
        self.impl_of_fn = copy.impl_of_fn;
        self.enums = copy.enums;
        self.anon_enums = copy.anon_enums;
        self.pending = copy.pending;
        for (name, ps, r) in resolved_sigs {
            self.fn_sigs.insert(name, (ps, r));
        }
        copy.diags.clear();
    }

    /// Pin remaining literal/inference variables, emit named diagnostics for conflicts and
    /// unresolved required variables, and finalize every type written into HIR.
    fn finalize_inference(&mut self, order: &[String]) {
        // The `E` of a bare `Result` defaults to `Text` only when no use constrained it.
        for id in self.default_text_infers.clone() {
            if self.subst[id as usize].is_none() {
                self.subst[id as usize] = Some(Ty::str());
            }
        }
        for id in self.default_unknown_infers.clone() {
            if self.subst[id as usize].is_none() {
                self.subst[id as usize] = Some(Ty::Unknown);
            }
        }
        // Integer literals in inferred contexts default to `Int`; annotated literals keep `i32`.
        for id in 0..self.subst.len() {
            if self.int_infer_ids.contains(&(id as u32)) {
                self.finalize_ty(&Ty::IntVar(id as u32));
            }
        }
        let mut failed: HashSet<u32> = HashSet::new();
        let mut shown: HashSet<(u32, String, String)> = HashSet::new();
        let conflicts = self.infer_conflicts.clone();
        for conflict in conflicts {
            match conflict {
                InferConflict::Ambiguous(id, a, b, span) => {
                    let owner = self.infer_owner.get(&id).cloned().unwrap_or_default();
                    let what = self
                        .required_infers
                        .iter()
                        .find(|(i, _, _)| *i == id)
                        .map(|(_, w, _)| w.clone())
                        .unwrap_or_else(|| format!("the type in `{owner}`"));
                    if shown.insert((id, a.to_string(), b.to_string())) {
                        self.err(
                            span,
                            format!(
                                "E-INFER-AMBIGUOUS: ambiguous type for {what}: call sites require `{a}` here and `{b}` elsewhere; write it explicitly"
                            ),
                        );
                    }
                    failed.insert(id);
                }
                InferConflict::Default(id, default, found, span) => {
                    let owner = self.infer_owner.get(&id).cloned().unwrap_or_default();
                    let what = self
                        .required_infers
                        .iter()
                        .find(|(i, _, _)| *i == id)
                        .map(|(_, w, _)| w.clone())
                        .unwrap_or_else(|| format!("parameter in `{owner}`"));
                    if shown.insert((id, default.to_string(), found.to_string())) {
                        let mut d = Diagnostic::error(
                            span,
                            format!(
                                "E-INFER-DEFAULT: {what} has type `{default}` from its default, but is used here as `{found}`"
                            ),
                        );
                        if let Some((_, def_span)) = self.infer_defaults.get(&id) {
                            d = d.with_label(def_span.clone(), "the default is here");
                        }
                        self.diags.push(d);
                    }
                    failed.insert(id);
                }
                InferConflict::Record(tag, a, b, span) => {
                    let show = |fields: &[(String, Ty)]| {
                        format!(
                            "{}({})",
                            tag,
                            fields
                                .iter()
                                .map(|(n, t)| format!("{n}: {t}"))
                                .collect::<Vec<_>>()
                                .join(", ")
                        )
                    };
                    self.err(
                        span,
                        format!(
                            "E-RECORD-CONFLICT: structural record `{}` conflicts: `{}` here and `{}` elsewhere; write a `type {}` declaration",
                            tag,
                            show(&a),
                            show(&b),
                            tag
                        ),
                    );
                }
            }
        }
        let open: Vec<(u32, String, Span)> = self
            .required_infers
            .iter()
            .filter(|(id, _, _)| matches!(self.resolve(&Ty::Infer(*id)), Ty::Infer(_)))
            .cloned()
            .collect();
        for (id, what, span) in open {
            // Leave the variable in `Unknown` so the rest of checking stays quiet.
            self.subst[id as usize] = Some(Ty::Unknown);
            let code = if what.contains("parameter") {
                "E-INFER-PARAM"
            } else {
                "E-INFER-RETURN"
            };
            self.err(
                span,
                format!("{code}: cannot infer {what}, write it explicitly (RFC 0032)"),
            );
        }
        for id in failed {
            if matches!(self.subst.get(id as usize), Some(Some(_))) {
                self.subst[id as usize] = Some(Ty::Unknown);
            }
        }
        let names: Vec<String> = order.to_vec();
        for name in names {
            let (params, ret) = self.fn_sigs[&name].clone();
            let ps = params.iter().map(|t| self.finalize_ty(t)).collect();
            let r = self.finalize_ty(&ret);
            self.fn_sigs.insert(name, (ps, r));
        }
        let field_names: Vec<String> = self.struct_fields.keys().cloned().collect();
        for name in field_names {
            let fields = self.struct_fields[&name].clone();
            let fields: Vec<(String, Ty)> = fields
                .into_iter()
                .map(|(n, t)| (n, self.finalize_ty(&t)))
                .collect();
            self.struct_fields.insert(name, fields);
        }
        let anon = std::mem::take(&mut self.anon_structs);
        for mut s in anon {
            let fields = std::mem::take(&mut s.fields);
            s.fields = fields
                .into_iter()
                .map(|(n, t)| (n, self.finalize_ty(&t)))
                .collect();
            self.anon_structs.push(s);
        }
    }

    /// Whether a function with no `->` may have its return type inferred by the fixed point.
    fn return_inferable(&self, f: &ast::Fn, impl_ty: &Option<String>) -> bool {
        let own_method = impl_ty.as_ref().is_none_or(|t| {
            !self.traits.contains_key(t) && !self.impl_of_fn.contains_key(&f.name.node)
        });
        own_method
            && f.ret.is_none()
            && !f.required
            && f.generics.is_empty()
            && f.attrs.is_empty()
            && (f.name.node != "main" || Self::is_light_fn(f))
            && !f.name.node.starts_with("test_")
            && self
                .fn_sigs
                .get(&f.name.node)
                .is_some_and(|(_, ret)| *ret == Ty::Unit)
    }

    /// Gives a function that has no `->` the type of its final expression, so `fn double(x: Int):
    /// x * 2` returns an `Int`. Each body is checked in a copy of the checker; a function that
    /// calls another one without `->` waits for it, so this repeats until nothing changes.
    /// Functions whose signature is fixed elsewhere or must be written (`main`, tests, endpoints,
    /// generics, and methods that implement a trait) and bodies with errors keep returning
    /// nothing. It runs before the globals, which may call these functions, and again after them,
    /// for the functions that read a global.
    fn infer_returns(&mut self, fns: &mut [(ast::Fn, Option<String>)]) {
        /// A body that ends in `Ok(..)`/`Err(..)` returns a `Result`; seed that shape while probing
        /// so RFC 0034 implicit propagation applies before the exact type is known.
        fn tail_is_result(body: &ast::Block) -> bool {
            body.tail.as_ref().is_some_and(|e| match &e.node {
                ast::ExprKind::Call { callee, .. } => matches!(
                    &callee.node,
                    ast::ExprKind::Path(p)
                        if p.len() == 1 && (p[0].node == "Ok" || p[0].node == "Err")
                ),
                _ => false,
            })
        }
        let mut open: Vec<usize> = (0..fns.len())
            .filter(|&i| {
                let (f, impl_ty) = &fns[i];
                let own_method = impl_ty.as_ref().is_none_or(|t| {
                    !self.traits.contains_key(t) && !self.impl_of_fn.contains_key(&f.name.node)
                });
                let result_tail = {
                    let mut body = f.body.clone();
                    telvax_ast::tail::tailify_block(&mut body);
                    tail_is_result(&body)
                };
                let attrs_ok = f.attrs.is_empty()
                    || (result_tail && f.attrs.iter().all(|a| a.name.node == "endpoint"));
                own_method
                    && f.ret.is_none()
                    && !f.required
                    && f.generics.is_empty()
                    && attrs_ok
                    && (f.name.node != "main" || Self::is_light_fn(f) || result_tail)
                    && !f.name.node.starts_with("test_")
                    && self
                        .fn_sigs
                        .get(&f.name.node)
                        .is_some_and(|(_, ret)| *ret == Ty::Unit)
            })
            .collect();
        loop {
            let before = open.len();
            open.retain(|&i| {
                let mut f = fns[i].0.clone();
                telvax_ast::tail::tailify_block(&mut f.body);
                let result_tail = tail_is_result(&f.body);
                let mut copy = self.clone();
                let known = copy.diags.len();
                copy.skip_finalize = true;
                copy.return_exprs.clear();
                if let Some(sig) = copy.fn_sigs.get_mut(&f.name.node) {
                    sig.1 = if result_tail {
                        Ty::Result(Box::new(Ty::Unknown), Box::new(Self::result_error_ty(&f)))
                    } else {
                        Ty::Unknown
                    };
                }
                copy.impl_ty = fns[i].1.clone();
                let body = copy.lower_fn(&f);
                let returns = copy.return_exprs.clone();
                let ty = match copy.inferred_return(&body.body.ty, &returns) {
                    Some(t) => t,
                    None if result_tail => {
                        Ty::Result(Box::new(Ty::Unknown), Box::new(Self::result_error_ty(&f)))
                    }
                    None => return true,
                };
                if copy.diags.len() > known && !result_tail {
                    return true;
                }
                if copy
                    .return_exprs
                    .iter()
                    .any(|r| matches!(copy.resolve(r), Ty::Unknown))
                {
                    return true;
                }
                self.subst = copy.subst;
                self.int_infer_ids = copy.int_infer_ids;
                self.struct_fields = copy.struct_fields;
                self.anon_structs = copy.anon_structs;
                self.structural_records = copy.structural_records;
                self.return_exprs = copy.return_exprs;
                self.infer_owner = copy.infer_owner;
                self.lit_owners = copy.lit_owners;
                self.param_infers = copy.param_infers;
                self.required_infers = copy.required_infers;
                self.default_text_infers = copy.default_text_infers;
                self.default_unknown_infers = copy.default_unknown_infers;
                self.default_texts = copy.default_texts;
                self.local_defs = copy.local_defs;
                if let Some(sig) = self.fn_sigs.get_mut(&f.name.node) {
                    sig.1 = ty;
                }
                fns[i].0 = f;
                false
            });
            if open.len() == before {
                break;
            }
        }
    }

    // ---- types -------------------------------------------------------------------------

    /// A signature type in a light function: bare `Result` and bare `List` get inference
    /// variables instead of `Unknown`, recursing into tuple arguments (RFC 0032).
    fn resolve_light_type(&mut self, t: &ast::Type, owner: &str) -> Ty {
        let names: Vec<&str> = t.path.iter().map(|i| i.node.as_str()).collect();
        match names.as_slice() {
            ["Result"] if t.args.is_empty() => {
                let ok = self.fresh_infer_id(
                    Some(("the value type of `Result`".to_string(), t.span.clone())),
                    owner,
                );
                let err = self.fresh_infer_id(None, owner);
                self.default_unknown_infers.push(ok);
                self.default_text_infers.push(err);
                Ty::Result(Box::new(Ty::Infer(ok)), Box::new(Ty::Infer(err)))
            }
            ["List" | "Vec" | "Vector"] if t.args.is_empty() => {
                let elem = self.fresh_infer_id(
                    Some((
                        format!("the element type of `{}`", names[0]),
                        t.span.clone(),
                    )),
                    owner,
                );
                Ty::Vec(Box::new(Ty::Infer(elem)))
            }
            ["(tuple)"] => {
                let parts = t
                    .args
                    .iter()
                    .filter_map(|a| match a {
                        ast::TypeArg::Type(t) => Some(t),
                        _ => None,
                    })
                    .map(|a| self.resolve_light_type(a, owner))
                    .collect();
                Ty::Tuple(parts)
            }
            _ if telvax_ast::is_infer(t) => self.fresh_infer(None, owner),
            _ => self.resolve_type(t),
        }
    }

    fn resolve_type(&mut self, t: &ast::Type) -> Ty {
        let names: Vec<&str> = t.path.iter().map(|i| i.node.as_str()).collect();
        if names.len() > 1 {
            // A std type by its path is the same type as by its imported name: `std.random.Generator` is `Generator`.
            if names[0] == "std"
                && let Some(ty) = std_type(&names.join("::"))
            {
                return ty;
            }
            if names[0] == "std" || self.imports.contains_key(names[0]) {
                return Ty::Named(names.join("::"));
            }
            let short = format!("std::{}", names.join("::"));
            let shadowed = self.lookup_local(names[0]).is_some()
                || self.globals.contains_key(names[0])
                || self.fn_sigs.contains_key(names[0])
                || self.struct_fields.contains_key(names[0])
                || self.enums.contains_key(names[0])
                || self.traits.contains_key(names[0])
                || self.aliases.contains_key(names[0]);
            if !shadowed && stdlib::is_type(&short) {
                return std_type(&short).unwrap_or(Ty::Named(short));
            }
            self.err(
                t.span.clone(),
                format!("cannot find type `{}`", names.join(".")),
            );
            return Ty::Unknown;
        }
        let name = names[0];
        if telvax_ast::is_infer(t) {
            return Ty::Infer(self.fresh_infer_id(None, ""));
        }
        if let Some(t) = self.type_params.get(name) {
            return t.clone();
        }
        let type_args: Vec<&ast::Type> = t
            .args
            .iter()
            .filter_map(|a| match a {
                ast::TypeArg::Type(t) => Some(t),
                ast::TypeArg::Shape(_) | ast::TypeArg::Row(_) => None,
            })
            .collect();
        let no_args = |this: &mut Self| {
            if !t.args.is_empty() {
                this.err(
                    t.span.clone(),
                    format!("type `{name}` takes no type arguments"),
                );
            }
        };

        if let Some(alias) = self.aliases.get(name).cloned() {
            if self.alias_stack.iter().any(|a| a == name) {
                self.err(
                    t.span.clone(),
                    format!("`type {name}` is defined in terms of itself"),
                );
                return Ty::Unknown;
            }
            let args: Vec<Ty> = type_args.iter().map(|a| self.resolve_type(a)).collect();
            if args.len() != alias.generics.len() {
                self.err(
                    t.span.clone(),
                    format!(
                        "`{name}` takes {} type argument(s), found {}",
                        alias.generics.len(),
                        args.len()
                    ),
                );
                return Ty::Unknown;
            }
            let bind = alias
                .generics
                .iter()
                .map(|g| g.name.node.clone())
                .zip(args)
                .collect();
            let saved = std::mem::replace(&mut self.type_params, bind);
            self.alias_stack.push(name.to_string());
            let out = self.resolve_type(&alias.ty);
            self.alias_stack.pop();
            self.type_params = saved;
            return out;
        }
        if let Some(p) = Prim::from_name(name) {
            no_args(self);
            return Ty::Prim(p);
        }
        match name {
            "Frame" => {
                no_args(self);
                Ty::Frame
            }
            "Tensor" => self.resolve_tensor(t),
            "Table" if matches!(t.args.as_slice(), [ast::TypeArg::Row(_)]) => {
                let ast::TypeArg::Row(fields) = &t.args[0] else {
                    unreachable!("matched above")
                };
                self.row_type(fields, &t.span)
            }
            "Table" => match type_args.as_slice() {
                [inner] if t.args.len() == 1 => match self.resolve_type(inner) {
                    Ty::Struct(sname) => {
                        self.check_table_schema(&sname, &t.span);
                        Ty::Table(sname)
                    }
                    Ty::Unknown => Ty::Unknown,
                    other => {
                        self.err(
                            inner.span.clone(),
                            format!("a table's schema must be a type, found `{other}`"),
                        );
                        Ty::Unknown
                    }
                },
                _ => {
                    self.err(
                        t.span.clone(),
                        "`Table` takes one type argument: `Table<Row>`",
                    );
                    Ty::Unknown
                }
            },
            // `VecStore[D, Row]`: a local store of f32 vectors of dimension D with metadata rows.
            // The dimension comes first, written like a tensor shape; `VecStore[D]` leaves the row
            // type open (it is then checked when values are inserted).
            "VecStore" => {
                let dim = match t.args.first() {
                    Some(ast::TypeArg::Shape(shape)) if shape.len() == 1 => match &shape[0] {
                        ast::Dim::Lit(0) => {
                            self.err(
                                t.span.clone(),
                                "vector dimensions must be greater than zero",
                            );
                            Dim::Lit(0)
                        }
                        ast::Dim::Lit(n) => Dim::Lit(*n),
                        ast::Dim::Named(n) => Dim::Named(n.node.clone()),
                    },
                    _ => {
                        self.err(
                            t.span.clone(),
                            "`VecStore` needs a dimension: `VecStore[D, Row]`",
                        );
                        Dim::Lit(1)
                    }
                };
                let meta = match t.args.get(1) {
                    Some(ast::TypeArg::Type(row)) => self.resolve_type(row),
                    None if t.args.len() == 1 => Ty::Unknown,
                    _ => {
                        self.err(
                            t.span.clone(),
                            "`VecStore` takes a dimension and a row type: `VecStore[D, Row]`",
                        );
                        Ty::Unknown
                    }
                };
                if meta != Ty::Unknown && !matches!(meta, Ty::Struct(_) | Ty::Unknown) {
                    self.err(
                        t.span.clone(),
                        format!(
                            "a vector store's metadata must be a type with fields, found `{meta}`"
                        ),
                    );
                }
                Ty::VecStore {
                    dim,
                    meta: Box::new(meta),
                }
            }
            "Vec" | "Vector" => match type_args.as_slice() {
                [] if t.args.is_empty() => Ty::Vec(Box::new(Ty::Unknown)),
                [inner] if t.args.len() == 1 => Ty::Vec(Box::new(self.resolve_type(inner))),
                _ => {
                    self.err(
                        t.span.clone(),
                        format!("`{name}` takes at most one type argument"),
                    );
                    Ty::Vec(Box::new(Ty::Unknown))
                }
            },
            "Self" => match self.impl_ty.clone() {
                Some(t) if self.traits.contains_key(&t) => Ty::Trait(t),
                Some(t) if self.enums.contains_key(&t) => Ty::Enum(t),
                Some(t)
                    if self
                        .instance_args
                        .get(&t)
                        .is_some_and(|(base, _)| self.generic_enums.contains_key(base)) =>
                {
                    Ty::Enum(t)
                }
                Some(t) => Ty::Struct(t),
                None => {
                    self.err(t.span.clone(), "`Self` can only be used inside a `type`");
                    Ty::Unknown
                }
            },
            "(unit)" => Ty::Unit,
            "(fn)" => {
                let mut tys: Vec<Ty> = type_args.iter().map(|a| self.resolve_type(a)).collect();
                let ret = tys.pop().unwrap_or(Ty::Unit);
                Ty::Fn(tys, Box::new(ret))
            }
            "(tuple)" => Ty::Tuple(type_args.iter().map(|a| self.resolve_type(a)).collect()),
            // `Cache[V]` or `Cache[Text, V]`: a typed `std.cache`. With no arguments it is the untyped one.
            "Cache" if !t.args.is_empty() => match type_args.as_slice() {
                [value] if t.args.len() == 1 => Ty::Cache(Box::new(self.resolve_type(value))),
                [key, value] if t.args.len() == 2 => {
                    let key = self.resolve_type(key);
                    if !Ty::str().accepts(&key) {
                        self.err(
                            t.span.clone(),
                            format!("the keys of a `Cache` are `Text`, not `{key}`: write `Cache[Text, V]`"),
                        );
                    }
                    Ty::Cache(Box::new(self.resolve_type(value)))
                }
                _ => {
                    self.err(
                        t.span.clone(),
                        "`Cache` takes the type of its values: `Cache[Text, Session]`",
                    );
                    Ty::Unknown
                }
            },
            "Task" => match type_args.as_slice() {
                [inner] if t.args.len() == 1 => Ty::Task(Box::new(self.resolve_type(inner))),
                _ => {
                    self.err(
                        t.span.clone(),
                        "`Task` takes one type argument: `Task[Int]`",
                    );
                    Ty::Unknown
                }
            },
            "Option" => match type_args.as_slice() {
                [inner] if t.args.len() == 1 => Ty::Option(Box::new(self.resolve_type(inner))),
                _ => {
                    self.err(t.span.clone(), "`Option` takes one type argument: `T?`");
                    Ty::Unknown
                }
            },
            "Map" => match type_args.as_slice() {
                [k, v] if t.args.len() == 2 => {
                    let key = self.resolve_type(k);
                    if !self.key_type_ok(&key) {
                        self.err(
                            k.span.clone(),
                            format!(
                                "`Map` keys must be a Text, an Int, a Bool, an enum, a tuple or a struct, found `{key}`"
                            ),
                        );
                    }
                    Ty::Map(Box::new(key), Box::new(self.resolve_type(v)))
                }
                _ => {
                    self.err(
                        t.span.clone(),
                        "`Map` takes two type arguments: `Map[K, V]`",
                    );
                    Ty::Unknown
                }
            },
            // A Set has the element types of a Map key and keeps the same deterministic order.
            "Set" => match type_args.as_slice() {
                [item] if t.args.len() == 1 => {
                    let element = self.resolve_type(item);
                    if !self.key_type_ok(&element) {
                        self.err(
                            item.span.clone(),
                            format!(
                                "`Set` elements must be a Text, an Int, a Bool, an enum, a tuple or a struct, found `{element}`"
                            ),
                        );
                    }
                    Ty::Set(Box::new(element))
                }
                _ => {
                    self.err(t.span.clone(), "`Set` takes one type argument: `Set[T]`");
                    Ty::Unknown
                }
            },
            "Result" => match type_args.as_slice() {
                [ok, er] if t.args.len() == 2 => Ty::Result(
                    Box::new(self.resolve_type(ok)),
                    Box::new(self.resolve_type(er)),
                ),
                _ => {
                    self.err(
                        t.span.clone(),
                        "`Result` takes two type arguments: `Result<T, E>`",
                    );
                    Ty::Unknown
                }
            },
            _ if self.generic_structs.contains_key(name)
                || self.generic_enums.contains_key(name) =>
            {
                let args: Vec<Ty> = type_args.iter().map(|a| self.resolve_type(a)).collect();
                self.instantiate_adt(name, args, &t.span)
            }
            _ if self.struct_fields.contains_key(name) => {
                no_args(self);
                Ty::Struct(name.to_string())
            }
            _ if self.enums.contains_key(name) => {
                no_args(self);
                Ty::Enum(name.to_string())
            }
            _ if self.traits.contains_key(name) => {
                no_args(self);
                Ty::Trait(name.to_string())
            }
            // `Next` is the rest of the chain of a middleware: a call that takes the request.
            _ if self
                .imports
                .get(name)
                .is_some_and(|p| p.join("::") == "std::http::Next") =>
            {
                no_args(self);
                Ty::Fn(
                    vec![Ty::Named("Request".to_string())],
                    Box::new(Ty::Named("Response".to_string())),
                )
            }
            // An import of a std type, renamed or not, is that type.
            _ if self
                .imports
                .get(name)
                .is_some_and(|p| std_type(&p.join("::")).is_some()) =>
            {
                no_args(self);
                std_type(&self.imports[name].join("::")).expect("checked")
            }
            _ if self.imports.contains_key(name) => Ty::Named(name.to_string()),
            _ => {
                let mut known: Vec<&str> = vec![
                    "Int", "Float", "Text", "Bool", "i8", "i16", "i32", "i64", "u8", "u16", "u32",
                    "u64", "f32", "f64", "List", "Map", "Set", "Tensor", "Table", "Result",
                ];
                known.extend(self.struct_fields.keys().map(String::as_str));
                known.extend(self.enums.keys().map(String::as_str));
                known.extend(self.imports.keys().map(String::as_str));
                // The spellings other languages use for the types Telvax capitalizes.
                let hint = match name {
                    "int" | "integer" => Some("Int".to_string()),
                    "float" | "double" => Some("Float".to_string()),
                    "str" | "string" | "String" => Some("Text".to_string()),
                    "bool" | "boolean" => Some("Bool".to_string()),
                    "list" | "array" => Some("List".to_string()),
                    "dict" | "map" | "hashmap" => Some("Map".to_string()),
                    "set" | "hashset" => Some("Set".to_string()),
                    _ => closest(name, known).map(str::to_string),
                };
                self.err_hint(
                    t.span.clone(),
                    format!("cannot find type `{name}` in this scope"),
                    hint.as_deref(),
                );
                Ty::Unknown
            }
        }
    }

    /// `Table<{ region: String, revenue: f64 }>`: the row is a struct named by its own text, so
    /// two tables written with the same columns share one type.
    fn row_type(&mut self, fields: &[ast::Field], span: &Span) -> Ty {
        if fields.is_empty() {
            self.err(span.clone(), "a row type needs at least one column");
            return Ty::Unknown;
        }
        let mut columns: Vec<(String, Ty)> = Vec::new();
        for f in fields {
            if columns.iter().any(|(n, _)| *n == f.name.node) {
                self.err(
                    f.name.span.clone(),
                    format!("column `{}` is declared twice", f.name.node),
                );
                continue;
            }
            let ty = self.resolve_type(&f.ty);
            columns.push((f.name.node.clone(), ty));
        }
        self.anon_table(columns, span)
    }

    /// The columns of a SQL query over the tables of a `sql` call (`tys` are the receiver, the
    /// query and the tables after it).
    fn sql_columns(&self, query: &str, tys: &[Ty]) -> Result<Vec<(String, Ty)>, String> {
        let mut tables: Vec<(&'static str, &[(String, Ty)])> = Vec::new();
        for (name, ty) in ["t", "", "u", "v", "w"].into_iter().zip(tys) {
            if name.is_empty() {
                continue;
            }
            let Ty::Table(row) = self.resolve(ty) else {
                return Err(format!("the table `{name}` has no known rows"));
            };
            let fields = self
                .struct_fields
                .get(&row)
                .ok_or_else(|| format!("the table `{name}` has no known rows"))?;
            tables.push((name, fields.as_slice()));
        }
        if let Some(canonical) = crate::sql_infer::canonical_pipeline_columns(query, &tables) {
            return canonical;
        }
        crate::sql_infer::infer_columns(query, &tables)
    }

    /// The literal text an argument stands for: a string literal, a local bound to one, a
    /// top-level text constant, or a `main` default string literal (RFC 0056 §3, §4).
    #[allow(clippy::collapsible_if)]
    fn literal_text_value(&self, e: &hir::Expr, depth: usize) -> Result<String, String> {
        if depth > 8 {
            return Err("write the row type".into());
        }
        match &e.kind {
            hir::ExprKind::Lit(hir::Lit::Str(s)) => Ok(s.clone()),
            hir::ExprKind::Local(id) => {
                if let Some(init) = self.local_defs.get(id) {
                    if let Ok(s) = self.literal_text_value(init, depth + 1) {
                        return Ok(s);
                    }
                }
                let name = self.scopes.iter().rev().find_map(|s| {
                    s.iter()
                        .find(|(_, (i, _, _))| *i == *id)
                        .map(|(n, _)| n.clone())
                });
                name.and_then(|n| self.default_texts.get(&n).cloned())
                    .ok_or_else(|| "write the row type".into())
            }
            hir::ExprKind::Global(name) => self
                .default_texts
                .get(name)
                .cloned()
                .ok_or_else(|| "write the row type".into()),
            _ => Err("write the row type".into()),
        }
    }

    /// The type of a table reader: `Table[Row]` or `List[Table[Row]]` for batches (#748).
    fn reader_ty(&mut self, is_batches: bool, span: &Span, columns: Vec<(String, Ty)>) -> Ty {
        let table = self.anon_table(columns, span);
        if is_batches {
            Ty::Vec(Box::new(table))
        } else {
            table
        }
    }

    /// The literal file path of a `read_parquet` call (RFC 0056 §3).
    fn literal_table_path(&self, e: &hir::Expr) -> Result<String, String> {
        self.literal_text_value(e, 0)
            .map_err(|_| "path is not a literal; write the row type".into())
    }

    /// The tensor type of an unannotated `tensor.from_vec(xs)`, inferred from the element type
    /// and, for a compact row matrix, the static feature width of `xs`.
    fn infer_tensor_from_vec(&self, tys: &[Ty], checked: &[hir::Expr]) -> Option<Ty> {
        let elem = match tys.first()? {
            Ty::Vec(t) => match &**t {
                Ty::Prim(p) if p.is_numeric() => Ty::Prim(*p),
                Ty::IntVar(_) | Ty::FloatVar(_) | Ty::Unknown | Ty::Never => Ty::Prim(Prim::F64),
                _ => return None,
            },
            _ => return None,
        };
        let elem = if matches!(&elem, Ty::Prim(p) if p.is_float()) {
            elem
        } else {
            Ty::Prim(Prim::F64)
        };
        let width = checked.first().and_then(|e| self.static_flat_width(e));
        let shape = match width {
            Some(w) => vec![Dim::Named("N".into()), Dim::Lit(w)],
            None => vec![Dim::Named("N".into())],
        };
        Some(Ty::Tensor {
            elem: Box::new(elem),
            shape,
        })
    }

    /// The static row width of `flat_map(rows, row => row)`.
    fn static_flat_width(&self, e: &hir::Expr) -> Option<u64> {
        if let hir::ExprKind::Local(id) = &e.kind {
            return self
                .local_defs
                .get(id)
                .and_then(|init| self.static_flat_width(init));
        }
        let hir::ExprKind::Call { callee, args } = &e.kind else {
            return None;
        };
        let hir::ExprKind::Extern(p) = &callee.kind else {
            return None;
        };
        if p.joined() != "std::iter::flat_map" || args.len() != 2 {
            return None;
        }
        let hir::ExprKind::Closure { params, body } = &args[1].kind else {
            return None;
        };
        if params.len() != 1
            || !matches!(&body.kind, hir::ExprKind::Local(id) if *id == params[0].id)
        {
            return None;
        }
        self.static_vec_width(&args[0])
    }

    /// The static length of each inner row of a list-of-lists expression.
    fn static_vec_width(&self, e: &hir::Expr) -> Option<u64> {
        match &e.kind {
            hir::ExprKind::Local(id) => self
                .local_defs
                .get(id)
                .and_then(|init| self.static_vec_width(init)),
            hir::ExprKind::Call { callee, args } => {
                let hir::ExprKind::Extern(p) = &callee.kind else {
                    return None;
                };
                if p.joined() != "std::iter::map" || args.len() != 2 {
                    return None;
                }
                let hir::ExprKind::Closure { body, .. } = &args[1].kind else {
                    return None;
                };
                match &body.kind {
                    hir::ExprKind::Array(items) => Some(items.len() as u64),
                    hir::ExprKind::Call { callee: inner, .. } if matches!(&inner.kind, hir::ExprKind::Extern(p) if p.joined() == "std::iter::map") => {
                        self.static_vec_width(&args[0])
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// The table type whose row has exactly these columns, registering the row on first use.
    fn anon_table(&mut self, columns: Vec<(String, Ty)>, span: &Span) -> Ty {
        let name = format!(
            "{{ {} }}",
            columns
                .iter()
                .map(|(n, t)| format!("{n}: {t}"))
                .collect::<Vec<_>>()
                .join(", ")
        );
        if !self.struct_fields.contains_key(&name) {
            self.struct_fields.insert(name.clone(), columns.clone());
            self.anon_structs.push(hir::StructDef {
                name: name.clone(),
                name_span: span.clone(),
                is_pub: false,
                fields: columns,
                defaults: Vec::new(),
                span: span.clone(),
            });
        }
        self.check_table_schema(&name, span);
        Ty::Table(name)
    }

    /// The names of a list of text written in place (`["a", "b"]`), or an error on `what`.
    fn literal_names(
        &mut self,
        e: &hir::Expr,
        what: &str,
        example: &str,
    ) -> Option<Vec<(String, Span)>> {
        let hir::ExprKind::Array(items) = &e.kind else {
            self.err(
                e.span.clone(),
                format!("write {what} as a list in place, e.g. `{example}`"),
            );
            return None;
        };
        let mut out = Vec::with_capacity(items.len());
        for a in items {
            let hir::ExprKind::Lit(hir::Lit::Str(name)) = &a.kind else {
                self.err(
                    a.span.clone(),
                    format!("write {what} as text in place, e.g. `{example}`"),
                );
                return None;
            };
            out.push((name.clone(), a.span.clone()));
        }
        Some(out)
    }

    /// A single text written in place (`with_column("name", ..)`, `pivot("quarter", ..)`).
    fn literal_text(&mut self, e: &hir::Expr, what: &str, example: &str) -> Option<String> {
        if let hir::ExprKind::Lit(hir::Lit::Str(text)) = &e.kind {
            Some(text.clone())
        } else {
            self.err(
                e.span.clone(),
                format!("write {what} as text in place, e.g. `{example}`"),
            );
            None
        }
    }

    /// The row type of a join, pivot or melt, worked out from the names written in the call and
    /// the schemas of the tables. The runtime builds the columns from those same rules.
    fn reshape_type(&mut self, path: &str, args: &[hir::Expr], span: &Span) -> Ty {
        let Some(first) = args.first() else {
            return Ty::Unknown;
        };
        let Ty::Table(schema) = &first.ty else {
            return Ty::Unknown;
        };
        let Some(fields) = self.struct_fields.get(schema).cloned() else {
            return Ty::Unknown;
        };
        let op = path.rsplit("::").next().unwrap_or(path);
        let columns = match op {
            "left_join" | "inner_join" | "right_join" => {
                let (Some(Ty::Table(other_schema)), Some(keys_expr)) =
                    (args.get(1).map(|a| &a.ty), args.get(2))
                else {
                    return Ty::Unknown;
                };
                let Some(other) = self.struct_fields.get(other_schema).cloned() else {
                    return Ty::Unknown;
                };
                let example = format!("t.{op}(u, on: [\"id\"])");
                let Some(keys) = self.literal_names(keys_expr, "the join keys", &example) else {
                    return Ty::Unknown;
                };
                let names: Vec<String> = keys.into_iter().map(|(name, _)| name).collect();
                let suffix = match args.get(3) {
                    Some(e) => match self.literal_text(
                        e,
                        "the suffix",
                        "t.left_join(u, on: [\"id\"], \"_u\")",
                    ) {
                        Some(s) => Some(s),
                        None => return Ty::Unknown,
                    },
                    None => None,
                };
                let kind = match op {
                    "left_join" => crate::table_ops::JoinKind::Left,
                    "right_join" => crate::table_ops::JoinKind::Right,
                    _ => crate::table_ops::JoinKind::Inner,
                };
                crate::table_ops::join(kind, &fields, &other, &names, suffix.as_deref())
                    .map(|plan| plan.fields)
            }
            "pivot" => {
                let (Some(index_expr), Some(category_expr), Some(values_expr), Some(cats_expr)) =
                    (args.get(1), args.get(2), args.get(3), args.get(4))
                else {
                    return Ty::Unknown;
                };
                let Some(index) =
                    self.literal_text(index_expr, "the index column", "t.pivot(\"quarter\", ..)")
                else {
                    return Ty::Unknown;
                };
                let Some(category) = self.literal_text(
                    category_expr,
                    "the category column",
                    "t.pivot(\"quarter\", \"region\", ..)",
                ) else {
                    return Ty::Unknown;
                };
                let example = "t.pivot(\"quarter\", \"region\", [\"units\"], [\"north\"])";
                let Some(values) = self.literal_names(values_expr, "the value columns", example)
                else {
                    return Ty::Unknown;
                };
                let Some(categories) = self.literal_names(cats_expr, "the categories", example)
                else {
                    return Ty::Unknown;
                };
                let values: Vec<String> = values.into_iter().map(|(name, _)| name).collect();
                let categories: Vec<String> =
                    categories.into_iter().map(|(name, _)| name).collect();
                crate::table_ops::pivot(&fields, &index, &category, &values, &categories)
            }
            "melt" => {
                let (Some(id_expr), Some(value_expr), Some(variable_expr), Some(name_expr)) =
                    (args.get(1), args.get(2), args.get(3), args.get(4))
                else {
                    return Ty::Unknown;
                };
                let example = "t.melt([\"id\"], [\"north\", \"south\"], \"region\", \"units\")";
                let Some(ids) = self.literal_names(id_expr, "the id columns", example) else {
                    return Ty::Unknown;
                };
                let Some(values) = self.literal_names(value_expr, "the value columns", example)
                else {
                    return Ty::Unknown;
                };
                let Some(variable) =
                    self.literal_text(variable_expr, "the variable column", example)
                else {
                    return Ty::Unknown;
                };
                let Some(value_name) = self.literal_text(name_expr, "the value column", example)
                else {
                    return Ty::Unknown;
                };
                let ids: Vec<String> = ids.into_iter().map(|(name, _)| name).collect();
                let values: Vec<String> = values.into_iter().map(|(name, _)| name).collect();
                crate::table_ops::melt(&fields, &ids, &values, &variable, &value_name)
            }
            _ => return Ty::Unknown,
        };
        match columns {
            Ok(columns) => self.anon_table(columns, span),
            Err(msg) => {
                self.err(span.clone(), msg);
                Ty::Unknown
            }
        }
    }

    /// `t.group_by(["region"], ["units:sum", "price:mean"])`: one row per distinct value of the
    /// key columns, then one column `<column>_<function>` for each aggregation. `sum` of an
    /// integer column is an `Int`, of a decimal one a `Float`; `mean` is a `Float`; `min` and
    /// `max` keep the column type; `count` is an `Int` and takes any column.
    fn group_by_type(&mut self, args: &[hir::Expr], span: &Span) -> Ty {
        let [table, keys, aggs] = args else {
            return Ty::Unknown;
        };
        let Ty::Table(schema) = &table.ty else {
            return Ty::Unknown;
        };
        let Some(fields) = self.struct_fields.get(schema).cloned() else {
            return Ty::Unknown;
        };
        let example = "t.group_by([\"region\"], [\"units:sum\"])";
        let Some(keys) = self.literal_names(keys, "the key columns", example) else {
            return Ty::Unknown;
        };
        let Some(aggs) = self.literal_names(aggs, "the aggregations", example) else {
            return Ty::Unknown;
        };
        if keys.is_empty() || aggs.is_empty() {
            self.err(
                span.clone(),
                "`group_by` needs at least one key column and one aggregation",
            );
            return Ty::Unknown;
        }
        let known: Vec<&str> = fields.iter().map(|(n, _)| n.as_str()).collect();
        let find = |this: &mut Self, column: &str, at: &Span| -> Option<Prim> {
            let Some((_, ty)) = fields.iter().find(|(n, _)| n == column) else {
                let hint = closest(column, known.iter().copied())
                    .map(|c| format!("did you mean `{c}`?"))
                    .unwrap_or_else(|| format!("the columns are {}", known.join(", ")));
                this.err(
                    at.clone(),
                    format!("`Table[{schema}]` has no column `{column}`; {hint}"),
                );
                return None;
            };
            match ty {
                Ty::Prim(p) => Some(*p),
                other => {
                    this.err(
                        at.clone(),
                        format!(
                            "column `{column}` is `{other}`; `group_by` needs a column without `?`"
                        ),
                    );
                    None
                }
            }
        };
        let mut columns: Vec<(String, Ty)> = Vec::new();
        let mut push = |this: &mut Self, name: String, ty: Ty, at: &Span| -> bool {
            if columns.iter().any(|(n, _)| *n == name) {
                this.err(
                    at.clone(),
                    format!("the result would have column `{name}` twice"),
                );
                return false;
            }
            columns.push((name, ty));
            true
        };
        for (key, at) in &keys {
            let Some(p) = find(self, key, at) else {
                return Ty::Unknown;
            };
            if !push(self, key.clone(), Ty::Prim(p), at) {
                return Ty::Unknown;
            }
        }
        for (spec, at) in &aggs {
            let Some((column, func)) = spec.split_once(':') else {
                self.err(
                    at.clone(),
                    format!("write the aggregation as `column:function`, e.g. `units:sum`, found `{spec}`"),
                );
                return Ty::Unknown;
            };
            let Some(p) = find(self, column, at) else {
                return Ty::Unknown;
            };
            let numeric = p.is_numeric();
            let out = match func {
                "count" => Prim::I64,
                "sum" | "mean" | "min" | "max" if !numeric => {
                    self.err(
                        at.clone(),
                        format!(
                            "`{func}` needs a number column, and `{column}` is `{}`",
                            p.name()
                        ),
                    );
                    return Ty::Unknown;
                }
                "sum" if p.is_int() => Prim::I64,
                "sum" | "mean" => Prim::F64,
                "min" | "max" => p,
                other => {
                    let hint = closest(other, ["sum", "mean", "min", "max", "count"])
                        .map_or("use sum, mean, min, max or count".to_string(), |c| {
                            format!("did you mean `{c}`?")
                        });
                    self.err(at.clone(), format!("unknown aggregation `{other}`; {hint}"));
                    return Ty::Unknown;
                }
            };
            if !push(self, format!("{column}_{func}"), Ty::Prim(out), at) {
                return Ty::Unknown;
            }
        }
        self.anon_table(columns, span)
    }

    /// `t.select(["a", "b"])`: the table with only those columns, in that order. The names must
    /// be text written in place so the row type of the result is known before the program runs.
    fn select_type(&mut self, args: &[hir::Expr], span: &Span) -> Ty {
        let [table, columns] = args else {
            return Ty::Unknown;
        };
        let Ty::Table(schema) = &table.ty else {
            return Ty::Unknown;
        };
        let Some(fields) = self.struct_fields.get(schema).cloned() else {
            return Ty::Unknown;
        };
        let hir::ExprKind::Array(names) = &columns.kind else {
            self.err(
                columns.span.clone(),
                "write the column names as a list in place in `select`, e.g. `t.select([\"id\", \"name\"])`",
            );
            return Ty::Unknown;
        };
        let mut picked: Vec<(String, Ty)> = Vec::new();
        for a in names {
            let hir::ExprKind::Lit(hir::Lit::Str(column)) = &a.kind else {
                self.err(
                    a.span.clone(),
                    "write the column name as text in `select`, e.g. `t.select([\"id\", \"name\"])`",
                );
                return Ty::Unknown;
            };
            let Some((_, ty)) = fields.iter().find(|(n, _)| n == column) else {
                let known: Vec<&str> = fields.iter().map(|(n, _)| n.as_str()).collect();
                let hint = closest(column, known.iter().copied())
                    .map(|c| format!("did you mean `{c}`?"))
                    .unwrap_or_else(|| format!("the columns are {}", known.join(", ")));
                self.err(
                    a.span.clone(),
                    format!("`Table[{schema}]` has no column `{column}`; {hint}"),
                );
                return Ty::Unknown;
            };
            if picked.iter().any(|(n, _)| n == column) {
                self.err(
                    a.span.clone(),
                    format!("column `{column}` is selected twice"),
                );
                return Ty::Unknown;
            }
            picked.push((column.clone(), ty.clone()));
        }
        if picked.is_empty() {
            self.err(columns.span.clone(), "`select` needs at least one column");
            return Ty::Unknown;
        }
        self.anon_table(picked, span)
    }

    /// The row of `t.with_column("name", f)`: the columns of `t` and one more, named by the text written in place
    /// and typed by what `f` gives back, which has to be a number, a `Bool` or a `Text`, or an `Option` of one.
    fn with_column_type(&mut self, args: &[hir::Expr], span: &Span) -> Ty {
        let [table, name, f] = args else {
            return Ty::Unknown;
        };
        let Ty::Table(schema) = &table.ty else {
            return Ty::Unknown;
        };
        let Some(mut fields) = self.struct_fields.get(schema).cloned() else {
            return Ty::Unknown;
        };
        let hir::ExprKind::Lit(hir::Lit::Str(column)) = &name.kind else {
            self.err(
                name.span.clone(),
                "write the column name as text in `with_column`, e.g. `t.with_column(\"polarity\", r => score(r.text))`",
            );
            return Ty::Unknown;
        };
        if fields.iter().any(|(n, _)| n == column) {
            self.err(
                name.span.clone(),
                format!("`Table[{schema}]` already has a column `{column}`; pick another name"),
            );
            return Ty::Unknown;
        }
        let Ty::Fn(_, ret) = self.resolve(&f.ty) else {
            return Ty::Unknown;
        };
        let ret = self.resolve(&ret);
        let column_ok = |t: &Ty| matches!(t, Ty::Prim(_));
        let ok = match &ret {
            Ty::Option(inner) => column_ok(inner),
            t => column_ok(t),
        };
        if !ok {
            if !matches!(ret, Ty::Unknown) {
                self.err(
                    f.span.clone(),
                    format!(
                        "the function of `with_column` gives `{ret}`, and a column holds a number, a `Bool` or a `Text` (or an `Option` of one)"
                    ),
                );
            }
            return Ty::Unknown;
        }
        fields.push((column.clone(), ret));
        self.anon_table(fields, span)
    }

    /// A column name written as text in place, or `None` with a diagnostic.
    fn literal_column(&mut self, e: &hir::Expr, what: &str) -> Option<String> {
        let hir::ExprKind::Lit(hir::Lit::Str(name)) = &e.kind else {
            self.err(
                e.span.clone(),
                format!("write the column name as text in place in `{what}`"),
            );
            return None;
        };
        Some(name.clone())
    }

    /// The type a window reducer gives back, resolved before it is put in a result row.
    fn reducer_type(&mut self, e: &hir::Expr) -> Ty {
        let Ty::Fn(_, ret) = self.resolve(&e.ty) else {
            return Ty::Unknown;
        };
        self.resolve(ret.as_ref())
    }

    /// `t.rolling("name", n, f)`: the same table, with `name` holding the value `f` gives for
    /// each window. The first `n - 1` rows have no full window, so the column is `V?` unless `f`
    /// already gives an `Option`.
    fn rolling_type(&mut self, args: &[hir::Expr], span: &Span) -> Ty {
        let (table, name, f) = match args.len() {
            4 => (&args[0], &args[1], &args[3]),
            5 => (&args[0], &args[1], &args[4]),
            _ => return Ty::Unknown,
        };
        let Ty::Table(schema) = &table.ty else {
            return Ty::Unknown;
        };
        let Some(mut fields) = self.struct_fields.get(schema).cloned() else {
            return Ty::Unknown;
        };
        let Some(column) = self.literal_column(name, "rolling") else {
            return Ty::Unknown;
        };
        let ret = self.reducer_type(f);
        let ty = match ret {
            Ty::Option(_) | Ty::Unknown => ret,
            other => Ty::Option(Box::new(other)),
        };
        if let Some((_, t)) = fields.iter_mut().find(|(n, _)| n == &column) {
            *t = ty;
        } else {
            fields.push((column, ty));
        }
        self.anon_table(fields, span)
    }

    /// `t.resample("time", "1d", "name", f[, zone])`: one row per bucket, with the bucket start
    /// in a column of the same type as `time` and the reduced value in a column named by `name`.
    fn resample_type(&mut self, args: &[hir::Expr], span: &Span) -> Ty {
        let (table, time, name, f) = match args.len() {
            5 => (&args[0], &args[1], &args[3], &args[4]),
            6 => (&args[0], &args[1], &args[3], &args[5]),
            _ => return Ty::Unknown,
        };
        let Ty::Table(schema) = &table.ty else {
            return Ty::Unknown;
        };
        let Some(fields) = self.struct_fields.get(schema).cloned() else {
            return Ty::Unknown;
        };
        let Some(time_column) = self.literal_column(time, "resample") else {
            return Ty::Unknown;
        };
        let Some(value_column) = self.literal_column(name, "resample") else {
            return Ty::Unknown;
        };
        let Some((_, time_ty)) = fields.iter().find(|(n, _)| n == &time_column) else {
            self.err(
                time.span.clone(),
                format!("`Table[{schema}]` has no column `{time_column}`"),
            );
            return Ty::Unknown;
        };
        let value_ty = self.reducer_type(f);
        self.anon_table(
            vec![(time_column, time_ty.clone()), (value_column, value_ty)],
            span,
        )
    }

    /// Every column of a table must be a primitive (number, bool or string).
    fn check_table_schema(&mut self, sname: &str, span: &Span) {
        let Some(fields) = self.struct_fields.get(sname).cloned() else {
            return;
        };
        if self.structs_resolved && fields.is_empty() {
            self.err(
                span.clone(),
                format!("`{sname}` has no fields, so it cannot be a table schema"),
            );
        }
        let scalar_ok = |ty: &Ty| {
            let base = match ty {
                Ty::Option(inner) => &**inner,
                other => other,
            };
            matches!(base, Ty::Prim(_) | Ty::Unknown)
        };
        for (name, ty) in fields {
            let base = match &ty {
                Ty::Option(inner) => &**inner,
                other => other,
            };
            let ok = match base {
                Ty::Vec(inner) => scalar_ok(inner),
                Ty::Prim(_) | Ty::Unknown => true,
                _ => false,
            };
            if !ok {
                self.err(
                    span.clone(),
                    format!("column `{name}` of `{sname}` has type `{ty}`; table columns must be numbers, bools, strings or List[T] of them, optionally followed by `?`"),
                );
            }
        }
    }

    fn resolve_tensor(&mut self, t: &ast::Type) -> Ty {
        // A bare `Tensor` stands for a tensor of any dtype and rank, for maps of heterogeneous
        // weights such as `Map[Text, Tensor]` from `std.model.load_safetensors`.
        if t.args.is_empty() {
            return Ty::Unknown;
        }
        let (elem, shape) = match t.args.as_slice() {
            [ast::TypeArg::Type(e), ast::TypeArg::Shape(s)] => (e, s),
            _ => {
                self.err(
                    t.span.clone(),
                    "`Tensor` expects an element type and a shape: `Tensor[f32, N, M]`",
                );
                return Ty::Unknown;
            }
        };
        let elem_ty = self.resolve_type(elem);
        if !matches!(&elem_ty, Ty::Prim(p) if p.is_numeric() || *p == Prim::Bool)
            && elem_ty != Ty::Unknown
        {
            self.err(
                elem.span.clone(),
                format!("tensor element type must be a numeric primitive, found `{elem_ty}`"),
            );
        }
        let mut dims = Vec::new();
        for d in shape {
            match d {
                ast::Dim::Lit(0) => {
                    self.err(
                        t.span.clone(),
                        "tensor dimensions must be greater than zero",
                    );
                    dims.push(Dim::Lit(0));
                }
                ast::Dim::Lit(n) => dims.push(Dim::Lit(*n)),
                ast::Dim::Named(n) => dims.push(Dim::Named(n.node.clone())),
            }
        }
        if dims.is_empty() {
            self.err(
                t.span.clone(),
                "tensor shape must have at least one dimension",
            );
        }
        Ty::Tensor {
            elem: Box::new(elem_ty),
            shape: dims,
        }
    }

    // ---- literal type variables ----------------------------------------------------------

    fn fresh(&mut self, float: bool) -> Ty {
        self.subst.push(None);
        let id = (self.subst.len() - 1) as u32;
        // An integer literal created while checking a light (unannotated) function has no
        // explicit integer width demanded by an annotation: it defaults to `Int` (RFC 0056 §1).
        if !float && self.light_current {
            self.int_infer_ids.insert(id);
        }
        if float {
            Ty::FloatVar(id)
        } else {
            Ty::IntVar(id)
        }
    }

    /// A new general inference variable for an omitted annotation (RFC 0032).
    fn fresh_infer_id(&mut self, what: Option<(String, Span)>, owner: &str) -> u32 {
        self.subst.push(None);
        let id = (self.subst.len() - 1) as u32;
        self.infer_owner.insert(id, owner.to_string());
        if let Some((what, span)) = what {
            self.required_infers.push((id, what, span));
        }
        id
    }

    fn fresh_infer(&mut self, what: Option<(String, Span)>, owner: &str) -> Ty {
        Ty::Infer(self.fresh_infer_id(what, owner))
    }

    /// Bind an inference variable, keeping the first demand when several uses disagree only in
    /// how specific they are.
    fn bind_infer(&mut self, id: u32, ty: &Ty) {
        if self.subst[id as usize].is_some() {
            return;
        }
        let ty = self.resolve(ty);
        if matches!(ty, Ty::Infer(x) if x == id) {
            return;
        }
        fn lit_ids(ty: &Ty, out: &mut Vec<u32>) {
            match ty {
                Ty::IntVar(v) | Ty::FloatVar(v) => out.push(*v),
                Ty::Vec(t)
                | Ty::Option(t)
                | Ty::Task(t)
                | Ty::Cache(t)
                | Ty::Set(t)
                | Ty::VecStore { meta: t, .. } => lit_ids(t, out),
                Ty::Tuple(items) | Ty::Fn(items, _) => {
                    for t in items {
                        lit_ids(t, out);
                    }
                }
                Ty::Result(a, b) | Ty::Map(a, b) => {
                    lit_ids(a, out);
                    lit_ids(b, out);
                }
                _ => {}
            }
        }
        let mut lits = Vec::new();
        lit_ids(&ty, &mut lits);
        for lit in lits {
            self.lit_owners.insert(lit, id);
        }
        self.subst[id as usize] = Some(ty);
    }

    /// Apply the constraints a std signature recorded while checking its arguments.
    fn drain_infer_constraints(&mut self) {
        for (id, ty) in crate::ty::infer_take() {
            self.bind_infer(id, &ty);
        }
    }

    /// The ids of every `Infer` variable inside `ty`.
    fn infer_ids(ty: &Ty, out: &mut Vec<u32>) {
        match ty {
            Ty::Infer(id) => out.push(*id),
            Ty::Vec(t)
            | Ty::Option(t)
            | Ty::Task(t)
            | Ty::Cache(t)
            | Ty::Set(t)
            | Ty::VecStore { meta: t, .. } => Self::infer_ids(t, out),
            Ty::Tuple(items) | Ty::Fn(items, _) => {
                for t in items {
                    Self::infer_ids(t, out);
                }
                if let Ty::Fn(_, r) = ty {
                    Self::infer_ids(r, out);
                }
            }
            Ty::Result(a, b) | Ty::Map(a, b) => {
                Self::infer_ids(a, out);
                Self::infer_ids(b, out);
            }
            _ => {}
        }
    }

    /// The ids of every literal variable inside `ty`.
    fn literal_ids(ty: &Ty, out: &mut Vec<u32>) {
        match ty {
            Ty::IntVar(id) | Ty::FloatVar(id) => out.push(*id),
            Ty::Vec(t)
            | Ty::Option(t)
            | Ty::Task(t)
            | Ty::Cache(t)
            | Ty::Set(t)
            | Ty::VecStore { meta: t, .. } => Self::literal_ids(t, out),
            Ty::Tuple(items) | Ty::Fn(items, _) => {
                for t in items {
                    Self::literal_ids(t, out);
                }
                if let Ty::Fn(_, r) = ty {
                    Self::literal_ids(r, out);
                }
            }
            Ty::Result(a, b) | Ty::Map(a, b) => {
                Self::literal_ids(a, out);
                Self::literal_ids(b, out);
            }
            _ => {}
        }
    }

    /// Remember a conflict between a type already demanded of an inference variable and a new
    /// demand, so it can be reported with a stable code (RFC 0056 §1, §2).
    fn record_infer_conflict(&mut self, expected: &Ty, actual: &Ty, span: &Span) -> bool {
        let mut ids = Vec::new();
        Self::infer_ids(expected, &mut ids);
        Self::infer_ids(actual, &mut ids);
        let mut lits = Vec::new();
        Self::literal_ids(expected, &mut lits);
        Self::literal_ids(actual, &mut lits);
        for lit in lits {
            if let Some(owner) = self.lit_owners.get(&lit) {
                ids.push(*owner);
            }
        }
        ids.sort_unstable();
        ids.dedup();
        let mut recorded = false;
        for id in ids {
            if !self
                .light_fns
                .contains(self.infer_owner.get(&id).map(String::as_str).unwrap_or(""))
                && !self.infer_defaults.contains_key(&id)
            {
                continue;
            }
            let Some(bound) = self.subst.get(id as usize).and_then(|s| s.clone()) else {
                continue;
            };
            let bound = self.resolve(&bound);
            let found = self.resolve(actual);
            if matches!(bound, Ty::Unknown | Ty::Never)
                || matches!(found, Ty::Unknown | Ty::Never)
                || bound == found
            {
                continue;
            }
            let conflict = match self.infer_defaults.get(&id) {
                Some((default, _)) => {
                    InferConflict::Default(id, default.clone(), found, span.clone())
                }
                None => InferConflict::Ambiguous(id, bound, found, span.clone()),
            };
            if !self.infer_conflicts.contains(&conflict) {
                self.infer_conflicts.push(conflict);
            }
            recorded = true;
        }
        recorded
    }

    /// A body use that disagrees with an omitted parameter's default (or first call-site
    /// demand), reported with the default's span after the fixed point (RFC 0056 §1).
    fn record_param_conflict(&mut self, expected: &Ty, e: &hir::Expr) -> bool {
        let hir::ExprKind::Local(id) = &e.kind else {
            return false;
        };
        let Some(&inf_id) = self.param_infers.get(id) else {
            return false;
        };
        let want = self.resolve(expected);
        if matches!(want, Ty::Unknown | Ty::Never) {
            return false;
        }
        let conflict = match self.infer_defaults.get(&inf_id) {
            Some((default, _)) => {
                InferConflict::Default(inf_id, default.clone(), want, e.span.clone())
            }
            None => {
                let Some(bound) = self.subst.get(inf_id as usize).and_then(|s| s.clone()) else {
                    return false;
                };
                InferConflict::Ambiguous(inf_id, self.resolve(&bound), want, e.span.clone())
            }
        };
        if !self.infer_conflicts.contains(&conflict) {
            self.infer_conflicts.push(conflict);
        }
        true
    }

    /// Replaces bound variables (recursively) by what they stand for.
    fn resolve(&self, ty: &Ty) -> Ty {
        match ty {
            Ty::IntVar(v) | Ty::FloatVar(v) | Ty::Infer(v) => match &self.subst[*v as usize] {
                Some(t) => self.resolve(t),
                None => ty.clone(),
            },
            Ty::Vec(t) => Ty::Vec(Box::new(self.resolve(t))),
            Ty::Result(a, b) => Ty::Result(Box::new(self.resolve(a)), Box::new(self.resolve(b))),
            Ty::Option(t) => Ty::Option(Box::new(self.resolve(t))),
            Ty::Task(t) => Ty::Task(Box::new(self.resolve(t))),
            Ty::Cache(t) => Ty::Cache(Box::new(self.resolve(t))),
            Ty::Tuple(items) => Ty::Tuple(items.iter().map(|t| self.resolve(t)).collect()),
            Ty::Map(k, v) => Ty::Map(Box::new(self.resolve(k)), Box::new(self.resolve(v))),
            Ty::Set(t) => Ty::Set(Box::new(self.resolve(t))),
            Ty::VecStore { dim, meta } => Ty::VecStore {
                dim: dim.clone(),
                meta: Box::new(self.resolve(meta)),
            },
            Ty::Fn(ps, r) => Ty::Fn(
                ps.iter().map(|p| self.resolve(p)).collect(),
                Box::new(self.resolve(r)),
            ),
            other => other.clone(),
        }
    }

    fn finalize_pat(&mut self, p: &mut hir::Pat) {
        match p {
            hir::Pat::Bind(l) => l.ty = self.finalize_ty(&l.ty),
            hir::Pat::Variant { args, .. } => {
                for a in args {
                    self.finalize_pat(a);
                }
            }
            hir::Pat::Tuple(items) | hir::Pat::Or(items) => {
                items.iter_mut().for_each(|a| self.finalize_pat(a))
            }
            hir::Pat::List {
                before,
                rest,
                after,
            } => {
                before
                    .iter_mut()
                    .chain(rest.as_deref_mut())
                    .chain(after.iter_mut())
                    .for_each(|a| self.finalize_pat(a));
            }
            hir::Pat::Struct { fields, .. } => {
                fields.iter_mut().for_each(|(_, a)| self.finalize_pat(a))
            }
            hir::Pat::Wild | hir::Pat::Lit(_) | hir::Pat::NegInt(_) => {}
        }
    }

    /// Like `resolve`, but also pins still-free literal variables to their defaults.
    fn finalize_ty(&mut self, ty: &Ty) -> Ty {
        match self.resolve(ty) {
            Ty::IntVar(v) => {
                let p = if self.int_infer_ids.contains(&v) {
                    Prim::I64
                } else {
                    Prim::I32
                };
                self.subst[v as usize] = Some(Ty::Prim(p));
                Ty::Prim(p)
            }
            Ty::FloatVar(v) => {
                self.subst[v as usize] = Some(Ty::Prim(Prim::F64));
                Ty::Prim(Prim::F64)
            }
            // Any inference variable still open here is either optional (an untyped `[]`) or
            // already reported by `infer_light`; leave no `Infer` in the HIR.
            Ty::Infer(_) => Ty::Unknown,
            Ty::Vec(t) => Ty::Vec(Box::new(self.finalize_ty(&t))),
            Ty::Option(t) => Ty::Option(Box::new(self.finalize_ty(&t))),
            Ty::Task(t) => Ty::Task(Box::new(self.finalize_ty(&t))),
            Ty::Cache(t) => Ty::Cache(Box::new(self.finalize_ty(&t))),
            Ty::Tuple(items) => Ty::Tuple(items.iter().map(|t| self.finalize_ty(t)).collect()),
            Ty::Map(k, v) => Ty::Map(
                Box::new(self.finalize_ty(&k)),
                Box::new(self.finalize_ty(&v)),
            ),
            Ty::Set(t) => Ty::Set(Box::new(self.finalize_ty(&t))),
            Ty::VecStore { dim, meta } => Ty::VecStore {
                dim: dim.clone(),
                meta: Box::new(self.finalize_ty(&meta)),
            },
            Ty::Result(a, b) => Ty::Result(
                Box::new(self.finalize_ty(&a)),
                Box::new(self.finalize_ty(&b)),
            ),
            Ty::Fn(ps, r) => {
                let ps = ps.iter().map(|p| self.finalize_ty(p)).collect();
                Ty::Fn(ps, Box::new(self.finalize_ty(&r)))
            }
            other => other,
        }
    }

    /// Whether `actual` can be used where `expected` is required, binding literal variables.
    fn unify(&mut self, expected: &Ty, actual: &Ty) -> bool {
        let (a, b) = (self.resolve(expected), self.resolve(actual));
        // `Unknown` and `Never` carry no type demand: binding an inference variable to them
        // would silently hide an unresolvable parameter (RFC 0056 §2).
        if matches!(a, Ty::Unknown | Ty::Never) || matches!(b, Ty::Unknown | Ty::Never) {
            return true;
        }
        match (&a, &b) {
            (Ty::IntVar(x), Ty::IntVar(y)) | (Ty::FloatVar(x), Ty::FloatVar(y)) => {
                if x != y {
                    self.subst[*x as usize] = Some(b.clone());
                }
                true
            }
            (Ty::IntVar(x), Ty::Prim(p)) | (Ty::Prim(p), Ty::IntVar(x)) if p.is_int() => {
                self.subst[*x as usize] = Some(Ty::Prim(*p));
                true
            }
            (Ty::FloatVar(x), Ty::Prim(p)) | (Ty::Prim(p), Ty::FloatVar(x)) if p.is_float() => {
                self.subst[*x as usize] = Some(Ty::Prim(*p));
                true
            }
            (Ty::Infer(x), Ty::Infer(y)) => {
                if x != y {
                    self.subst[*x as usize] = Some(b.clone());
                }
                true
            }
            (Ty::Infer(x), other) | (other, Ty::Infer(x)) => {
                // Remember which inference variable owns the literal variables of its first
                // demand so a later conflicting literal can be reported as `E-INFER-AMBIGUOUS`.
                let mut lits = Vec::new();
                Self::literal_ids(other, &mut lits);
                for lit in lits {
                    self.lit_owners.entry(lit).or_insert(*x);
                }
                self.subst[*x as usize] = Some(other.clone());
                true
            }
            (Ty::Vec(x), Ty::Vec(y)) => self.unify(x, y),
            (Ty::Option(x), Ty::Option(y))
            | (Ty::Task(x), Ty::Task(y))
            | (Ty::Cache(x), Ty::Cache(y)) => self.unify(x, y),
            // A value of a type that implements the trait can be used where the trait is expected.
            (Ty::Trait(t), Ty::Struct(s) | Ty::Enum(s)) => {
                self.impls.contains(&(t.clone(), s.clone()))
            }
            (Ty::Tuple(xs), Ty::Tuple(ys)) if xs.len() == ys.len() => {
                let mut ok = true;
                for (x, y) in xs.iter().zip(ys) {
                    ok &= self.unify(x, y);
                }
                ok
            }
            (Ty::Map(k1, v1), Ty::Map(k2, v2)) => {
                let ok = self.unify(k1, k2);
                self.unify(v1, v2) && ok
            }
            (Ty::Set(a), Ty::Set(b)) => self.unify(a, b),
            (Ty::VecStore { meta: m1, .. }, Ty::VecStore { meta: m2, .. }) => self.unify(m1, m2),
            (Ty::Result(a1, b1), Ty::Result(a2, b2)) => {
                let ok = self.unify(a1, a2);
                self.unify(b1, b2) && ok
            }
            (Ty::Fn(p1, r1), Ty::Fn(p2, r2)) if p1.len() == p2.len() => {
                let mut ok = true;
                for (x, y) in p1.iter().zip(p2) {
                    ok &= self.unify(x, y);
                }
                self.unify(r1, r2) && ok
            }
            _ => a.accepts(&b),
        }
    }

    /// Rewrites every type in `e` to its final form, defaulting unconstrained literals.
    fn finalize_expr(&mut self, e: &mut hir::Expr) {
        e.ty = self.finalize_ty(&e.ty);
        use hir::ExprKind as K;
        match &mut e.kind {
            K::Fn(name) if name.starts_with(OPEN_CALL) => *name = self.close_generic_call(name),
            K::Lit(_) | K::Local(_) | K::Global(_) | K::Fn(_) | K::Extern(_) | K::Error => {}
            K::Call { callee, args } => {
                self.finalize_expr(callee);
                args.iter_mut().for_each(|a| self.finalize_expr(a));
            }
            K::Field { base, .. } => self.finalize_expr(base),
            K::Unary { expr, .. } => self.finalize_expr(expr),
            K::Binary { lhs, rhs, .. } => {
                self.finalize_expr(lhs);
                self.finalize_expr(rhs);
            }
            K::Closure { params, body } => {
                for p in params {
                    p.ty = self.finalize_ty(&p.ty);
                }
                self.finalize_expr(body);
            }
            K::StructLit { fields, .. } => {
                fields.iter_mut().for_each(|(_, v)| self.finalize_expr(v))
            }
            K::If {
                cond,
                then,
                otherwise,
            } => {
                self.finalize_expr(cond);
                self.finalize_block(then);
                if let Some(o) = otherwise {
                    self.finalize_expr(o);
                }
            }
            K::Block(b) => self.finalize_block(b),
            K::Return(v) => {
                if let Some(v) = v {
                    self.finalize_expr(v);
                }
            }
            K::Break | K::Continue => {}
            K::Try(inner) | K::Await(inner) => self.finalize_expr(inner),
            K::Tuple(items) => items.iter_mut().for_each(|i| self.finalize_expr(i)),
            K::DynCall { args, .. } => args.iter_mut().for_each(|a| self.finalize_expr(a)),
            K::EnumCtor { args, .. } => {
                for a in args {
                    self.finalize_expr(a);
                }
            }
            K::Match { scrutinee, arms } => {
                self.finalize_expr(scrutinee);
                for arm in arms {
                    self.finalize_pat(&mut arm.pat);
                    if let Some(g) = &mut arm.guard {
                        self.finalize_expr(g);
                    }
                    self.finalize_expr(&mut arm.body);
                }
            }
            K::FString(parts) => {
                for p in parts {
                    for x in p.exprs_mut() {
                        self.finalize_expr(x);
                    }
                }
            }
            K::Assign { place, value } => {
                place.ty = self.finalize_ty(&place.ty);
                place.root_ty = self.finalize_ty(&place.root_ty);
                for pr in &mut place.projs {
                    if let hir::Proj::Index(i) = pr {
                        self.finalize_expr(i);
                    }
                }
                self.finalize_expr(value);
            }
            K::While { cond, body } => {
                self.finalize_expr(cond);
                self.finalize_block(body);
            }
            K::For { var, iter, body } => {
                var.ty = self.finalize_ty(&var.ty);
                match iter {
                    hir::ForIter::Range { start, end, .. } => {
                        self.finalize_expr(start);
                        self.finalize_expr(end);
                    }
                    hir::ForIter::Vec(v) => self.finalize_expr(v),
                }
                self.finalize_block(body);
            }
            K::Index { base, index } => {
                self.finalize_expr(base);
                self.finalize_expr(index);
            }
            K::Array(items) => items.iter_mut().for_each(|i| self.finalize_expr(i)),
        }
    }

    fn finalize_block(&mut self, b: &mut hir::Block) {
        b.ty = self.finalize_ty(&b.ty);
        for s in &mut b.stmts {
            match s {
                hir::Stmt::Let { local, init } => {
                    local.ty = self.finalize_ty(&local.ty);
                    self.finalize_expr(init);
                }
                hir::Stmt::Expr(e) => self.finalize_expr(e),
            }
        }
        if let Some(t) = &mut b.tail {
            self.finalize_expr(t);
        }
    }

    // ---- scopes ------------------------------------------------------------------------

    fn declare(&mut self, name: &ast::Ident, ty: Ty) -> hir::Local {
        self.declare_mut(name, ty, false)
    }

    fn declare_mut(&mut self, name: &ast::Ident, ty: Ty, mutable: bool) -> hir::Local {
        // Issue #479 / RFC 0039: an import owns its short name for the whole file. A local that
        // takes the same name is an error that says where the name came from.
        if let Some(full) = self.imports.get(&name.node).cloned() {
            let path = full.join("::");
            let imported_at = self
                .import_origins
                .get(&name.node)
                .cloned()
                .unwrap_or_else(|| name.span.clone());
            self.diags.push(
                Diagnostic::error(
                    name.span.clone(),
                    format!(
                        "`{}` is imported from `{path}` and bound here as a local",
                        name.node
                    ),
                )
                .with_label(imported_at, format!("imported from `{path}`")),
            );
        }
        let id = LocalId(self.next_local);
        self.next_local += 1;
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name.node.clone(), (id, ty.clone(), mutable));
        }
        hir::Local {
            id,
            name: name.node.clone(),
            ty,
            mutable,
            span: name.span.clone(),
        }
    }

    fn lookup_local(&self, name: &str) -> Option<(LocalId, Ty)> {
        self.lookup_local_full(name).map(|(id, ty, _)| (id, ty))
    }

    fn lookup_local_full(&self, name: &str) -> Option<(LocalId, Ty, bool)> {
        self.scopes.iter().rev().find_map(|s| s.get(name).cloned())
    }

    // ---- functions ---------------------------------------------------------------------

    fn lower_fn(&mut self, f: &ast::Fn) -> hir::FnDef {
        let (param_tys, signature_ret) = self.fn_sigs[&f.name.node].clone();
        let ret = self
            .async_inner
            .get(&f.name.node)
            .cloned()
            .unwrap_or(signature_ret);
        let saved_light = self.light_current;
        self.light_current = self.light_fns.contains(&f.name.node);
        self.in_async = f.is_async;
        self.scopes = vec![HashMap::new()];
        self.ret = ret.clone();
        let mut params = Vec::new();
        for (p, ty) in f.params.iter().zip(param_tys) {
            if params.iter().any(|q: &hir::Local| q.name == p.name.node) {
                self.err(
                    p.name.span.clone(),
                    format!("parameter `{}` is declared twice", p.name.node),
                );
            }
            let local = self.declare_mut(&p.name, ty.clone(), p.mutable);
            if let Ty::Infer(id) = ty {
                self.param_infers.insert(local.id, id);
            }
            params.push(local);
        }

        let (mut body, body_ty) = self.block(&f.body, Some(&ret));
        if !self.unify(&ret, &body_ty) {
            let span = body
                .tail
                .as_ref()
                .map_or(f.body.span.clone(), |t| t.span.clone());
            let mut d = Diagnostic::error(
                span,
                format!("mismatched types: expected `{ret}`, found `{body_ty}`"),
            );
            if body.tail.is_none() {
                d = d.with_note(
                    "the function body has no final expression and does not end in `return`",
                );
            }
            self.diags.push(d);
        }

        // Literal variables pinned by finalization must stay open while probing an inferred
        // function's body: their width comes from the surrounding inference context (RFC 0056 §1).
        if !self.probing && !self.skip_finalize {
            self.finalize_block(&mut body);
        }
        let endpoint = self.endpoint(f, &params, &ret);
        let is_middleware = self.middleware_marker(f, &params, &ret);
        self.scopes.clear();
        self.in_async = false;
        self.light_current = saved_light;
        let defaults = f
            .params
            .iter()
            .filter_map(|p| {
                Some((
                    p.name.node.clone(),
                    constant_default(p.default.as_ref()?, &self.constants)?,
                ))
            })
            .collect();
        hir::FnDef {
            name: f.name.node.clone(),
            name_span: f.name.span.clone(),
            is_pub: f.is_pub,
            is_async: f.is_async,
            params,
            defaults,
            ret,
            body,
            endpoint,
            is_middleware,
            span: f.span.clone(),
        }
    }

    /// Whether `f` is marked `@middleware`; the signature must be `fn(Request, Next) -> Response`.
    fn middleware_marker(&mut self, f: &ast::Fn, params: &[hir::Local], ret: &Ty) -> bool {
        let Some(attr) = f.attrs.iter().find(|a| a.name.node == "middleware") else {
            return false;
        };
        if let Some((key, _)) = attr.args.first() {
            self.err(
                key.span.clone(),
                "`@middleware` takes no arguments; list it in `middleware:` of `serve:`",
            );
        }
        let request = |t: &Ty| matches!(t, Ty::Named(n) if n == "Request");
        let response = |t: &Ty| matches!(t, Ty::Named(n) if n == "Response");
        let next =
            |t: &Ty| matches!(t, Ty::Fn(a, r) if a.len() == 1 && request(&a[0]) && response(r));
        let fits = !f.is_async
            && f.generics.is_empty()
            && matches!(params, [a, b] if request(&a.ty) && next(&b.ty))
            && response(ret);
        if !fits {
            self.err(
                f.name.span.clone(),
                format!(
                    "a `@middleware` is written `fn {}(req: Request, next: Next) -> Response:`, with `Request`, `Response` and `Next` imported from `std.http`",
                    f.name.node
                ),
            );
        }
        true
    }

    /// The `{name}` segments of an endpoint path. Each must name a parameter of the function with a
    /// `Text`, number or `Bool` type.
    fn path_params(&mut self, path: &str, span: &Span, params: &[hir::Local]) -> Vec<String> {
        let mut names: Vec<String> = Vec::new();
        for seg in path.split('/') {
            if !seg.contains(['{', '}']) {
                continue;
            }
            if !is_param_segment(seg) {
                self.err(
                    span.clone(),
                    format!(
                        "write a path parameter as a whole segment, like `{{id}}`, not `{seg}`"
                    ),
                );
                continue;
            }
            let name = &seg[1..seg.len() - 1];
            if names.iter().any(|n| n == name) {
                self.err(span.clone(), format!("the path names `{name}` twice"));
                continue;
            }
            match params.iter().find(|p| p.name == name) {
                None => self.err(
                    span.clone(),
                    format!("the path has `{{{name}}}` but the function has no parameter named `{name}`"),
                ),
                Some(p) if !matches!(p.ty, Ty::Prim(_) | Ty::Unknown) => self.err(
                    p.span.clone(),
                    format!(
                        "the parameter `{name}` is in the path, so its type must be Text, Int, Float or Bool"
                    ),
                ),
                Some(_) => {}
            }
            names.push(name.to_string());
        }
        names
    }

    fn endpoint(&mut self, f: &ast::Fn, params: &[hir::Local], ret: &Ty) -> Option<Endpoint> {
        let mut found = None;
        for attr in &f.attrs {
            if attr.name.node == "middleware" {
                continue;
            }
            if attr.name.node != "endpoint" {
                self.err(
                    attr.name.span.clone(),
                    format!("unknown attribute `@{}`", attr.name.node),
                );
                continue;
            }
            if found.is_some() {
                self.err(
                    attr.span.clone(),
                    "a function can have only one `@endpoint`",
                );
                continue;
            }
            let mut path = None;
            let mut method = None;
            for (key, value) in &attr.args {
                let text = match &value.node {
                    ast::ExprKind::Lit(ast::Lit::Str(s)) => s.clone(),
                    _ => {
                        self.err(
                            value.span.clone(),
                            format!("`{}` must be a string literal", key.node),
                        );
                        continue;
                    }
                };
                match key.node.as_str() {
                    "path" if path.is_none() => path = Some((text, value.span.clone())),
                    "method" if method.is_none() => method = Some((text, value.span.clone())),
                    "path" | "method" => {
                        self.err(key.span.clone(), format!("`{}` given twice", key.node))
                    }
                    other => self.err(
                        key.span.clone(),
                        format!("unknown `@endpoint` argument `{other}`"),
                    ),
                }
            }
            let Some((path, path_span)) = path else {
                self.err(attr.span.clone(), "`@endpoint` requires a `path` argument");
                continue;
            };
            if !path.starts_with('/') {
                self.err(path_span.clone(), "endpoint path must start with `/`");
            }
            let method = match method {
                None => HttpMethod::Get,
                Some((m, span)) => match m.to_ascii_uppercase().as_str() {
                    "GET" => HttpMethod::Get,
                    "POST" => HttpMethod::Post,
                    "PUT" => HttpMethod::Put,
                    "PATCH" => HttpMethod::Patch,
                    "DELETE" => HttpMethod::Delete,
                    _ => {
                        self.err(span, format!("unsupported HTTP method `{m}`"));
                        HttpMethod::Get
                    }
                },
            };
            let path_params = self.path_params(&path, &path_span, params);
            // `/a/{x}` and `/a/{y}` are the same route.
            let shape: String = path
                .split('/')
                .map(|seg| if is_param_segment(seg) { "{}" } else { seg })
                .collect::<Vec<_>>()
                .join("/");
            if !self.endpoints.insert((method, shape)) {
                self.err(
                    attr.span.clone(),
                    format!("duplicate endpoint {method:?} `{path}`"),
                );
            }

            let wants_body = matches!(
                method,
                HttpMethod::Post | HttpMethod::Put | HttpMethod::Patch
            );
            let is_request = |p: &hir::Local| matches!(&p.ty, Ty::Named(n) if n == "Request");
            if params.iter().filter(|p| is_request(p)).count() > 1 {
                self.err(
                    f.name.span.clone(),
                    "an endpoint takes at most one parameter of type `Request`",
                );
            }
            let rest: Vec<&hir::Local> = params
                .iter()
                .filter(|p| !path_params.contains(&p.name) && !is_request(p))
                .collect();
            match rest.as_slice() {
                [] => {}
                [p] if matches!(p.ty, Ty::Struct(_) | Ty::Unknown)
                    || matches!(&p.ty, Ty::Named(n) if n == "Value" || n == "std::json::Value") => {}
                _ => self.err(
                    f.name.span.clone(),
                    "an endpoint takes at most one parameter that is not in the path and not a `Request`, which must be a `type` (the request payload)",
                ),
            }
            if wants_body && params.is_empty() {
                self.err(
                    f.name.span.clone(),
                    format!("{method:?} endpoints need a payload parameter"),
                );
            }
            if !matches!(ret, Ty::Result(..) | Ty::Unknown) {
                self.err(
                    f.ret
                        .as_ref()
                        .map_or(f.name.span.clone(), |t| t.span.clone()),
                    "an endpoint must return `Result<T, E>`",
                );
            }
            found = Some(Endpoint {
                path,
                method,
                path_params,
            });
        }
        found
    }

    // ---- blocks and statements --------------------------------------------------------

    fn block(&mut self, b: &ast::Block, expected: Option<&Ty>) -> (hir::Block, Ty) {
        self.scopes.push(HashMap::new());
        let mut stmts = Vec::new();
        let mut diverges = false;
        for s in &b.stmts {
            match s {
                ast::Stmt::Let(l) => {
                    let annotated = l.ty.as_ref().map(|t| self.resolve_type(t));
                    let init = self.expr(&l.init, annotated.as_ref());
                    let init = match &annotated {
                        Some(t) => self.coerce(init, t),
                        None => self.maybe_auto_try(init, None),
                    };
                    let ty = annotated.unwrap_or_else(|| init.ty.clone());
                    // The binding is only visible after its initializer.
                    let local = self.declare_mut(&l.name, ty, l.mutable);
                    self.local_defs.insert(local.id, init.clone());
                    stmts.push(hir::Stmt::Let { local, init });
                }
                ast::Stmt::Expr(e) => {
                    let e = self.expr(e, None);
                    let e = self.maybe_auto_try(e, None);
                    diverges |= e.ty == Ty::Never;
                    stmts.push(hir::Stmt::Expr(e));
                }
            }
        }
        let tail = b.tail.as_ref().map(|e| Box::new(self.expr(e, expected)));
        self.scopes.pop();
        let ty = match &tail {
            Some(t) => t.ty.clone(),
            None if diverges => Ty::Never,
            None => Ty::Unit,
        };
        (
            hir::Block {
                stmts,
                tail,
                ty: ty.clone(),
            },
            ty,
        )
    }

    // ---- expressions -------------------------------------------------------------------

    /// Reports a mismatch if `e` cannot be used as `expected`.
    fn coerce(&mut self, e: hir::Expr, expected: &Ty) -> hir::Expr {
        // RFC 0034: inside a function returning `Result`, a `Result` value used where its `Ok`
        // type is wanted propagates the error automatically, just as an explicit `?` would.
        let e = self.maybe_auto_try(e, Some(expected));
        self.coerce_plain(e, expected)
    }

    /// `coerce` without implicit propagation. The `Ok`/`Err` constructors use this: their
    /// argument is a payload, not a use of the `Ok` value.
    fn coerce_plain(&mut self, e: hir::Expr, expected: &Ty) -> hir::Expr {
        if !self.unify(expected, &e.ty) {
            // A clash with a type already demanded of an omitted parameter's inference variable
            // is reported as a named ambiguity/default error after the fixed point, not as an
            // anonymous "mismatched types" at whichever call happened to be checked last.
            if std::env::var_os("TELVAX_DEBUG_FIN").is_some() {
                eprintln!(
                    "COERCE-FAIL probing={} expected={expected:?} actual={:?}",
                    self.probing, e.ty
                );
            }
            if self.record_infer_conflict(expected, &e.ty, &e.span)
                || self.record_param_conflict(expected, &e)
            {
                return e;
            }
            let (want, found) = (self.resolve(expected), self.resolve(&e.ty));
            let mut diag = Diagnostic::error(
                e.span.clone(),
                format!("mismatched types: expected `{want}`, found `{found}`"),
            );
            // A call of an `async fn` where its value is wanted: the `await` was left out.
            if let Ty::Task(inner) = &found
                && want.accepts(inner)
            {
                diag =
                    diag.with_note("a call of an `async fn` gives a task; write `await` to run it");
            }
            self.diags.push(diag);
        }
        e
    }

    /// The `Ok` type of `value` when it should propagate implicitly where `expected` is wanted.
    /// Only inside a function that returns `Result`, and only when the error fits that function's
    /// error type. `expected = None` is a bare binding, which propagates any `Result`.
    fn implicit_try_ty(&mut self, value: &Ty, expected: Option<&Ty>) -> Option<Ty> {
        let ret = self.resolve(&self.ret.clone());
        let Ty::Result(_, ret_err) = ret else {
            return None;
        };
        let operand = self.resolve(value);
        let Ty::Result(ok, err) = operand else {
            return None;
        };
        if let Some(want) = expected {
            let want = self.resolve(want);
            if matches!(want, Ty::Result(..)) || !want.accepts(&ok) {
                return None;
            }
        }
        if !ret_err.accepts(&err) && self.error_conversion(&ret_err, &err).is_none() {
            return None;
        }
        Some((*ok).clone())
    }

    /// Wrap `e` in an implicit `?` when [`Self::implicit_try_ty`] applies. The new node keeps the
    /// span of `e`, so a propagated error is reported at the call that produced it.
    fn maybe_auto_try(&mut self, e: hir::Expr, expected: Option<&Ty>) -> hir::Expr {
        if self.probing {
            return e;
        }
        let Some(ok) = self.implicit_try_ty(&e.ty, expected) else {
            return e;
        };
        let ret = self.resolve(&self.ret.clone());
        let operand = self.resolve(&e.ty);
        if let (Ty::Result(_, ret_err), Ty::Result(_, err)) = (&ret, &operand)
            && !ret_err.accepts(err)
        {
            // Error-enum conversion is only supported by an explicit `?`.
            self.err(
                e.span.clone(),
                format!(
                    "cannot propagate the error `{err}` as `{ret_err}` implicitly; write `?` to convert it"
                ),
            );
            return e;
        }
        let span = e.span.clone();
        Self::mk(hir::ExprKind::Try(Box::new(e)), ok, &span)
    }

    fn mk(kind: hir::ExprKind, ty: Ty, span: &Span) -> hir::Expr {
        hir::Expr {
            kind,
            ty,
            span: span.clone(),
        }
    }

    fn expr(&mut self, e: &ast::Expr, expected: Option<&Ty>) -> hir::Expr {
        use ast::ExprKind as K;
        let span = &e.span;
        match &e.node {
            K::Error => Self::mk(hir::ExprKind::Error, Ty::Unknown, span),
            K::Named { name, .. } => {
                self.err(
                    span.clone(),
                    format!(
                        "`{}: ...` can only be written in the arguments of a call",
                        name.node
                    ),
                );
                Self::mk(hir::ExprKind::Error, Ty::Unknown, span)
            }
            K::Assign { target, value } => self.assign(target, value, span),
            K::While { cond, body } => {
                let cond = self.expr(cond, Some(&Ty::bool()));
                let cond = self.coerce(cond, &Ty::bool());
                self.loop_depth += 1;
                let (body, _) = self.block(body, None);
                self.loop_depth -= 1;
                Self::mk(
                    hir::ExprKind::While {
                        cond: Box::new(cond),
                        body,
                    },
                    Ty::Unit,
                    span,
                )
            }
            K::For { var, iter, body } => self.for_loop(var, iter, body, span),
            K::Index { base, index } => {
                let base = self.expr(base, None);
                // A `Map` is indexed by its key type; everything else by an integer.
                let key_ty = match self.resolve(&base.ty) {
                    Ty::Map(k, _) => Some(*k),
                    _ => None,
                };
                let index = self.expr(index, key_ty.as_ref());
                match &key_ty {
                    Some(k) => {
                        if !self.unify(k, &index.ty) {
                            let found = self.resolve(&index.ty);
                            self.err(
                                index.span.clone(),
                                format!("this `Map` has `{k}` keys, found `{found}`"),
                            );
                        }
                    }
                    None => {
                        let index_ok = matches!(self.resolve(&index.ty), Ty::Prim(p) if p.is_int())
                            || matches!(
                                self.resolve(&index.ty),
                                Ty::IntVar(_) | Ty::Unknown | Ty::Never
                            );
                        if !index_ok {
                            self.err(
                                index.span.clone(),
                                format!("indices must be integers, found `{}`", index.ty),
                            );
                        }
                    }
                }
                let resolved = self.resolve(&base.ty);
                let ty = match &resolved {
                    Ty::Vec(t) => (**t).clone(),
                    Ty::Map(_, v) => (**v).clone(),
                    Ty::Prim(p) if p.is_text() => Ty::str(),
                    Ty::Table(s) => Ty::Struct(s.clone()),
                    // Indexing peels the leading dimension: a row of a matrix is a vector.
                    Ty::Tensor { elem, shape } if shape.len() == 1 => (**elem).clone(),
                    Ty::Tensor { elem, shape } => Ty::Tensor {
                        elem: elem.clone(),
                        shape: shape[1..].to_vec(),
                    },
                    Ty::Unknown | Ty::Never => Ty::Unknown,
                    other => {
                        let other = other.clone();
                        self.err(
                            base.span.clone(),
                            format!("cannot index into a value of type `{other}`"),
                        );
                        Ty::Unknown
                    }
                };
                Self::mk(
                    hir::ExprKind::Index {
                        base: Box::new(base),
                        index: Box::new(index),
                    },
                    ty,
                    span,
                )
            }
            K::Array(items) => {
                let want = match expected {
                    Some(Ty::Vec(t)) => Some((**t).clone()),
                    _ => None,
                };
                let mut out: Vec<hir::Expr> = Vec::with_capacity(items.len());
                for it in items {
                    let hint = want.clone().or_else(|| out.first().map(|f| f.ty.clone()));
                    let it = self.expr(it, hint.as_ref());
                    let it = match &hint {
                        Some(h) => self.coerce(it, h),
                        None => it,
                    };
                    out.push(it);
                }
                let elem = want
                    .or_else(|| out.first().map(|f| f.ty.clone()))
                    .unwrap_or_else(|| {
                        if self.light_current {
                            Ty::Infer(self.fresh_infer_id(None, ""))
                        } else {
                            Ty::Unknown
                        }
                    });
                Self::mk(hir::ExprKind::Array(out), Ty::Vec(Box::new(elem)), span)
            }
            K::Lit(l) => {
                let want = expected.map(|t| self.resolve(t));
                let ty = match l {
                    ast::Lit::Int(_) => match want {
                        Some(Ty::Prim(p)) if p.is_numeric() => Ty::Prim(p),
                        Some(v @ (Ty::IntVar(_) | Ty::FloatVar(_))) => v,
                        _ => self.fresh(false),
                    },
                    ast::Lit::Float(_) => match want {
                        Some(Ty::Prim(p)) if p.is_float() => Ty::Prim(p),
                        Some(v @ Ty::FloatVar(_)) => v,
                        _ => self.fresh(true),
                    },
                    ast::Lit::Str(_) => Ty::str(),
                    ast::Lit::Bool(_) => Ty::bool(),
                };
                Self::mk(hir::ExprKind::Lit(l.clone()), ty, span)
            }
            K::Path(p) if self.is_option_ctor(p, "None") => {
                let inner = match expected {
                    Some(Ty::Option(t)) => (**t).clone(),
                    _ => Ty::Unknown,
                };
                Self::mk(
                    hir::ExprKind::EnumCtor {
                        enum_name: "Option".into(),
                        variant: "None".into(),
                        args: vec![],
                    },
                    Ty::Option(Box::new(inner)),
                    span,
                )
            }
            K::Path(p) => match self
                .variant_then_fields(p, span)
                .or_else(|| self.value_then_fields(p, span))
            {
                Some(chain) => self.expr(&chain, expected),
                None => self.path(p, expected, span),
            },
            K::FString(parts) => {
                let parts = parts
                    .iter()
                    .map(|p| match p {
                        ast::FPart::Text(t) => hir::FPart::Text(t.clone()),
                        ast::FPart::Expr(e) => hir::FPart::Expr(self.expr(e, None)),
                        ast::FPart::Fmt { expr, repr, spec } => {
                            let expr = self.expr(expr, None);
                            let spec = spec.as_ref().map(|s| {
                                let s = self.expr(s, Some(&Ty::str()));
                                self.coerce(s, &Ty::str())
                            });
                            hir::FPart::Fmt {
                                expr,
                                repr: *repr,
                                spec,
                            }
                        }
                    })
                    .collect();
                Self::mk(hir::ExprKind::FString(parts), Ty::str(), span)
            }
            K::Field { base, name } => {
                if let Some(path) = self.short_module_chain(&e.node) {
                    return self.path(&path, expected, span);
                }
                if let Some(path) = self.short_module_field(base, name) {
                    return self.path(&path, expected, span);
                }
                let base = self.expr(base, None);
                let ty = self.field_ty(&base, name);
                Self::mk(
                    hir::ExprKind::Field {
                        base: Box::new(base),
                        name: name.node.clone(),
                    },
                    ty,
                    span,
                )
            }
            K::Call { callee, args } => self.call(callee, args, expected, span),
            K::Pipe { lhs, rhs } => self.pipe(lhs, rhs, span),
            K::Unary { op, expr } => {
                let inner = self.expr(expr, expected);
                let shown = self.resolve(&inner.ty);
                let ok = match (op, &shown) {
                    (_, Ty::Unknown) => true,
                    (ast::UnOp::Neg, Ty::IntVar(_) | Ty::FloatVar(_)) => true,
                    (ast::UnOp::Neg, Ty::Prim(p)) => p.is_numeric(),
                    (ast::UnOp::BitNot, Ty::IntVar(_)) => true,
                    (ast::UnOp::BitNot, Ty::Prim(p)) => p.is_int(),
                    (ast::UnOp::Not, Ty::Prim(Prim::Bool)) => true,
                    _ => false,
                };
                if !ok {
                    self.err(span.clone(), format!("cannot apply `{op:?}` to `{shown}`"));
                }
                let ty = inner.ty.clone();
                Self::mk(
                    hir::ExprKind::Unary {
                        op: *op,
                        expr: Box::new(inner),
                    },
                    ty,
                    span,
                )
            }
            K::Binary { op, lhs, rhs } => self.binary(*op, lhs, rhs, span),
            K::Closure {
                params,
                types,
                body,
            } => {
                let want: Option<(&Vec<Ty>, &Ty)> = match expected {
                    Some(Ty::Fn(p, r)) if p.len() == params.len() => Some((p, r)),
                    _ => None,
                };
                self.closure_floors.push(self.scopes.len());
                self.scopes.push(HashMap::new());
                let saved = std::mem::take(&mut self.ret);
                let saved_depth = std::mem::take(&mut self.loop_depth);
                // A closure is not an `async fn`: `await` is not allowed in it.
                let saved_async = std::mem::take(&mut self.in_async);
                let locals: Vec<_> = params
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        let ty = match &types[i] {
                            Some(annotation) => self.resolve_type(annotation),
                            None => want.map_or(Ty::Unknown, |(ps, _)| ps[i].clone()),
                        };
                        self.declare(p, ty)
                    })
                    .collect();
                let body = self.expr(body, want.map(|(_, r)| r));
                self.ret = saved;
                self.loop_depth = saved_depth;
                self.in_async = saved_async;
                self.scopes.pop();
                self.closure_floors.pop();
                let ty = Ty::Fn(
                    locals.iter().map(|l| l.ty.clone()).collect(),
                    Box::new(body.ty.clone()),
                );
                Self::mk(
                    hir::ExprKind::Closure {
                        params: locals,
                        body: Box::new(body),
                    },
                    ty,
                    span,
                )
            }
            K::StructLit { path, fields } => self.struct_lit(path, fields, expected, span),
            K::If {
                cond,
                then,
                otherwise,
            } => {
                let cond = self.expr(cond, Some(&Ty::bool()));
                let cond = self.coerce(cond, &Ty::bool());
                let (then, then_ty) = self.block(then, expected);
                let (otherwise, ty) = match otherwise {
                    None => (None, Ty::Unit),
                    Some(o) => {
                        let o = self.expr(o, expected);
                        let ty = if self.unify(&then_ty, &o.ty) {
                            if then_ty == Ty::Never {
                                o.ty.clone()
                            } else {
                                then_ty.clone()
                            }
                        } else {
                            self.diags.push(Diagnostic::error(
                                o.span.clone(),
                                format!(
                                    "`if` and `else` have incompatible types: `{then_ty}` and `{}`",
                                    o.ty
                                ),
                            ));
                            Ty::Unknown
                        };
                        (Some(Box::new(o)), ty)
                    }
                };
                Self::mk(
                    hir::ExprKind::If {
                        cond: Box::new(cond),
                        then,
                        otherwise,
                    },
                    ty,
                    span,
                )
            }
            K::Block(b) => {
                let (block, ty) = self.block(b, expected);
                Self::mk(hir::ExprKind::Block(block), ty, span)
            }
            K::Match { scrutinee, arms } => self.match_expr(scrutinee, arms, expected, span),
            // `()`: the unit value, an empty block.
            K::Tuple(items) if items.is_empty() => Self::mk(
                hir::ExprKind::Block(hir::Block {
                    stmts: Vec::new(),
                    tail: None,
                    ty: Ty::Unit,
                }),
                Ty::Unit,
                span,
            ),
            K::Tuple(items) => {
                let hints: Vec<Option<Ty>> = match expected.map(|e| self.resolve(e)) {
                    Some(Ty::Tuple(ts)) if ts.len() == items.len() => {
                        ts.into_iter().map(Some).collect()
                    }
                    _ => vec![None; items.len()],
                };
                let parts: Vec<hir::Expr> = items
                    .iter()
                    .zip(&hints)
                    .map(|(item, hint)| self.expr(item, hint.as_ref()))
                    .collect();
                let ty = Ty::Tuple(parts.iter().map(|p| p.ty.clone()).collect());
                Self::mk(hir::ExprKind::Tuple(parts), ty, span)
            }
            K::Await(inner) => {
                if !self.in_async {
                    self.err(
                        span.clone(),
                        "`await` can only be used inside an `async fn`",
                    );
                }
                let task = self.expr(inner, None);
                let ty = match self.resolve(&task.ty) {
                    Ty::Task(t) => *t,
                    Ty::Unknown | Ty::Never => Ty::Unknown,
                    other => {
                        self.err(
                            task.span.clone(),
                            format!(
                                "`await` needs a task, found `{other}`; a task is what a call of an `async fn` gives"
                            ),
                        );
                        Ty::Unknown
                    }
                };
                Self::mk(hir::ExprKind::Await(Box::new(task)), ty, span)
            }
            K::Try(inner) => {
                // `let rows: List[Job] = db.query(...)?`: the operand is a `Result` of the expected type.
                let inner_expected = expected
                    .filter(|t| !matches!(t, Ty::Unknown | Ty::Never))
                    .map(|t| Ty::Result(Box::new(t.clone()), Box::new(Ty::Unknown)));
                let value = self.expr(inner, inner_expected.as_ref());
                let operand = self.resolve(&value.ty);
                let ret = self.resolve(&self.ret.clone());
                let out = match &operand {
                    Ty::Result(ok, err) => {
                        match &ret {
                            Ty::Result(_, ret_err) => {
                                if !ret_err.accepts(err)
                                    && let Some(variant) = self.error_conversion(ret_err, err)
                                {
                                    let converted =
                                        Self::convert_error(inner, ret_err, &variant, span);
                                    return self.expr(&converted, expected);
                                }
                                if !ret_err.accepts(err) {
                                    let how = if matches!(**ret_err, Ty::Enum(_)) {
                                        format!(
                                            "; mark a variant of `{ret_err}` that holds a `{err}` with `from` (`from Name({err})`), or write `match` and `Err(...)`"
                                        )
                                    } else {
                                        String::new()
                                    };
                                    self.err(
                                        span.clone(),
                                        format!(
                                            "`?` cannot turn the error `{err}` into `{ret_err}`, the error type of this function{how}"
                                        ),
                                    );
                                }
                            }
                            Ty::Unknown | Ty::Never => {}
                            other => self.err(
                                span.clone(),
                                format!(
                                    "`?` can only be used in a function that returns `Result`, this one returns `{other}`"
                                ),
                            ),
                        }
                        (**ok).clone()
                    }
                    Ty::Option(inner_ty) => {
                        if !matches!(ret, Ty::Option(_) | Ty::Unknown | Ty::Never) {
                            self.err(
                                span.clone(),
                                format!(
                                    "`?` on an `Option` can only be used in a function that returns `Option`, this one returns `{ret}`"
                                ),
                            );
                        }
                        (**inner_ty).clone()
                    }
                    Ty::Unknown | Ty::Never => Ty::Unknown,
                    other => {
                        self.err(
                            value.span.clone(),
                            format!("`?` needs a `Result` or an `Option`, found `{other}`"),
                        );
                        Ty::Unknown
                    }
                };
                Self::mk(hir::ExprKind::Try(Box::new(value)), out, span)
            }
            K::Break | K::Continue => {
                let (word, kind) = if matches!(e.node, K::Break) {
                    ("break", hir::ExprKind::Break)
                } else {
                    ("continue", hir::ExprKind::Continue)
                };
                if self.loop_depth == 0 {
                    self.err(span.clone(), format!("`{word}` outside of a loop"));
                }
                Self::mk(kind, Ty::Never, span)
            }
            K::Return(value) => {
                let ret = self.ret.clone();
                let value = match value {
                    Some(v) => {
                        let expected = (!matches!(ret, Ty::Unknown)).then_some(&ret);
                        let v = self.expr(v, expected);
                        self.return_exprs.push(v.ty.clone());
                        Some(Box::new(self.coerce(v, &ret)))
                    }
                    None => {
                        if !ret.accepts(&Ty::Unit) {
                            self.err(
                                span.clone(),
                                format!("`return` needs a value of type `{ret}`"),
                            );
                        }
                        None
                    }
                };
                Self::mk(hir::ExprKind::Return(value), Ty::Never, span)
            }
        }
    }

    /// Resolves an assignment target (`x`, `x.f`, `x[i]`, and combinations) to a [`hir::Place`].
    fn place(&mut self, target: &ast::Expr) -> Option<hir::Place> {
        match &target.node {
            ast::ExprKind::Path(p) if p.len() == 1 => {
                let name = p[0].node.clone();
                let Some((id, ty, mutable)) = self.lookup_local_full(&name) else {
                    if self.globals.contains_key(&name) {
                        self.err(
                            target.span.clone(),
                            format!("cannot assign to the global `{name}`"),
                        );
                    } else {
                        self.diags.push(
                            Diagnostic::error(
                                target.span.clone(),
                                format!("cannot find `{name}` in this scope"),
                            )
                            .with_note(format!(
                                "declare it first with `let {name} = ...`, or `var {name} = ...` if it changes"
                            )),
                        );
                    }
                    return None;
                };
                let captured = self.closure_floors.last().is_some_and(|floor| {
                    self.scopes
                        .iter()
                        .rposition(|s| s.contains_key(&name))
                        .is_some_and(|i| i < *floor)
                });
                // `Vec` and `Map` are shared, so changing their elements from a closure is seen
                // outside; any other captured value is a copy.
                if captured
                    && !matches!(
                        self.resolve(&ty),
                        Ty::Vec(_) | Ty::Map(..) | Ty::Set(..) | Ty::Unknown
                    )
                {
                    self.diags.push(
                        Diagnostic::error(
                            target.span.clone(),
                            format!("cannot assign to `{name}` from inside a closure"),
                        )
                        .with_note(
                            "closures capture variables by value, so the change would be lost; \
                             return the new value from the closure instead",
                        ),
                    );
                }
                if !mutable {
                    self.diags.push(
                        Diagnostic::error(
                            target.span.clone(),
                            format!("cannot assign to the immutable variable `{name}`"),
                        )
                        .with_note(format!(
                            "declare it with `var {name}` instead of `let {name}` (loop variables \
                             and pattern names cannot change: copy them into a `var`)"
                        )),
                    );
                }
                Some(hir::Place {
                    local: id,
                    name,
                    projs: vec![],
                    ty: ty.clone(),
                    root_ty: ty,
                    span: target.span.clone(),
                })
            }
            ast::ExprKind::Field { base, name } => {
                let mut place = self.place(base)?;
                match self.resolve(&place.ty) {
                    Ty::Struct(sname) => {
                        let found = self
                            .struct_fields
                            .get(&sname)
                            .and_then(|f| f.iter().find(|(n, _)| *n == name.node))
                            .map(|(_, t)| t.clone());
                        match found {
                            Some(t) => {
                                place.projs.push(hir::Proj::Field {
                                    name: name.node.clone(),
                                    struct_name: sname,
                                });
                                place.ty = t;
                                place.span = target.span.clone();
                                Some(place)
                            }
                            None => {
                                self.err(
                                    name.span.clone(),
                                    format!("no field `{}` on type `{sname}`", name.node),
                                );
                                None
                            }
                        }
                    }
                    other => {
                        self.err(
                            target.span.clone(),
                            format!("cannot assign to a field of `{other}`"),
                        );
                        None
                    }
                }
            }
            ast::ExprKind::Index { base, index } => {
                let mut place = self.place(base)?;
                let key_ty = match self.resolve(&place.ty) {
                    Ty::Map(k, _) => Some(*k),
                    _ => None,
                };
                let index = self.expr(index, key_ty.as_ref());
                let shown = self.resolve(&index.ty);
                match &key_ty {
                    Some(k) => {
                        if !self.unify(k, &index.ty) {
                            self.err(
                                index.span.clone(),
                                format!("this `Map` has `{k}` keys, found `{shown}`"),
                            );
                        }
                    }
                    None => {
                        if !(matches!(shown, Ty::Prim(p) if p.is_int())
                            || matches!(shown, Ty::IntVar(_) | Ty::Unknown | Ty::Never))
                        {
                            self.err(
                                index.span.clone(),
                                format!("indices must be integers, found `{shown}`"),
                            );
                        }
                    }
                }
                match self.resolve(&place.ty) {
                    Ty::Vec(elem) | Ty::Map(_, elem) => {
                        place.projs.push(hir::Proj::Index(Box::new(index)));
                        place.ty = *elem;
                        place.span = target.span.clone();
                        Some(place)
                    }
                    other => {
                        self.err(
                            target.span.clone(),
                            format!("cannot index into a value of type `{other}`"),
                        );
                        None
                    }
                }
            }
            _ => {
                self.err(
                    target.span.clone(),
                    "the left side of `=` must be a variable, a field or an index",
                );
                None
            }
        }
    }

    fn assign(&mut self, target: &ast::Expr, value: &ast::Expr, span: &Span) -> hir::Expr {
        // `x = value` declares a new binding when nothing called `x` is in scope. `let` and
        // `var` keep working, and assigning to an existing `let` is still an error.
        if let ast::ExprKind::Path(p) = &target.node
            && p.len() == 1
            && self.lookup_local(&p[0].node).is_none()
            && !self.globals.contains_key(&p[0].node)
            && !self.fn_sigs.contains_key(&p[0].node)
            && !self.imports.contains_key(&p[0].node)
        {
            let value = self.expr(value, None);
            let value = self.maybe_auto_try(value, None);
            let local = self.declare(&p[0], value.ty.clone());
            let block = hir::Block {
                stmts: vec![hir::Stmt::Let { local, init: value }],
                tail: None,
                ty: Ty::Unit,
            };
            return Self::mk(hir::ExprKind::Block(block), Ty::Unit, span);
        }
        let Some(place) = self.place(target) else {
            let _ = self.expr(value, None);
            return Self::mk(hir::ExprKind::Error, Ty::Unit, span);
        };
        let ty = place.ty.clone();
        let v = self.expr(value, Some(&ty));
        let v = self.coerce(v, &ty);
        Self::mk(
            hir::ExprKind::Assign {
                place,
                value: Box::new(v),
            },
            Ty::Unit,
            span,
        )
    }

    fn for_loop(
        &mut self,
        var: &ast::Ident,
        iter: &ast::ForIter,
        body: &ast::Block,
        span: &Span,
    ) -> hir::Expr {
        let is_int = |t: &Ty| {
            matches!(t, Ty::Prim(p) if p.is_int())
                || matches!(t, Ty::IntVar(_) | Ty::Unknown | Ty::Never)
        };
        let (iter, var_ty) = match iter {
            ast::ForIter::Range {
                start,
                end,
                inclusive,
            } => {
                let mut s = self.expr(start, None);
                let e = self.expr(end, Some(&s.ty));
                // An untyped literal start adopts the type of the end bound.
                if matches!(start.node, ast::ExprKind::Lit(_))
                    && s.ty != e.ty
                    && e.ty != Ty::Unknown
                {
                    s = self.expr(start, Some(&e.ty));
                }
                for b in [&s, &e] {
                    if !is_int(&self.resolve(&b.ty)) {
                        self.err(
                            b.span.clone(),
                            format!("range bounds must be integers, found `{}`", b.ty),
                        );
                    }
                }
                if !self.unify(&s.ty, &e.ty) {
                    self.err(
                        e.span.clone(),
                        format!(
                            "range bounds have different types: `{}` and `{}`",
                            s.ty, e.ty
                        ),
                    );
                }
                let ty = if s.ty == Ty::Unknown {
                    e.ty.clone()
                } else {
                    s.ty.clone()
                };
                (
                    hir::ForIter::Range {
                        start: Box::new(s),
                        end: Box::new(e),
                        inclusive: *inclusive,
                    },
                    ty,
                )
            }
            ast::ForIter::Expr(v) => {
                let diags_before = self.diags.len();
                let mut v = self.expr(v, None);
                // `for key in m` goes over the keys, `for x in s` over the items, as in Python.
                let iteration = match self.resolve(&v.ty) {
                    Ty::Map(..) => Some("keys"),
                    Ty::Set(..) => Some("to_list"),
                    _ => None,
                };
                if let Some(method) = iteration.filter(|_| self.diags.len() == diags_before) {
                    let keys = ast::Expr {
                        node: ast::ExprKind::Call {
                            callee: Box::new(ast::Expr {
                                node: ast::ExprKind::Field {
                                    base: Box::new(iter_source(iter)),
                                    name: ast::Ident {
                                        node: method.into(),
                                        span: v.span.clone(),
                                    },
                                },
                                span: v.span.clone(),
                            }),
                            args: Vec::new(),
                        },
                        span: v.span.clone(),
                    };
                    v = self.expr(&keys, None);
                }
                let iter_ty = self.resolve(&v.ty);
                let ty = match &iter_ty {
                    Ty::Vec(t) => (**t).clone(),
                    Ty::Table(s) => Ty::Struct(s.clone()),
                    Ty::Unknown | Ty::Never => Ty::Unknown,
                    // A parameter of a light function may be used as a list before its element
                    // type is known: make it a list of inference variables (RFC 0032).
                    Ty::Infer(id) if self.light_current => {
                        let elem = self.fresh_infer_id(None, "");
                        self.bind_infer(*id, &Ty::Vec(Box::new(Ty::Infer(elem))));
                        Ty::Infer(elem)
                    }
                    other => {
                        let other = other.clone();
                        self.err(
                            v.span.clone(),
                            format!("cannot iterate over a value of type `{other}`"),
                        );
                        Ty::Unknown
                    }
                };
                (hir::ForIter::Vec(Box::new(v)), ty)
            }
        };
        self.scopes.push(HashMap::new());
        let var = self.declare(var, var_ty);
        self.loop_depth += 1;
        let (body, _) = self.block(body, None);
        self.loop_depth -= 1;
        self.scopes.pop();
        Self::mk(hir::ExprKind::For { var, iter, body }, Ty::Unit, span)
    }

    // ---- generics: functions, structs, enums and impls instantiated per use ------------------

    /// Whether `ty` mentions a type parameter (also through the arguments of a generic type).
    fn has_param(&self, ty: &Ty) -> bool {
        match ty {
            Ty::Param(_) => true,
            Ty::Vec(t) | Ty::Option(t) | Ty::Task(t) | Ty::Cache(t) | Ty::Set(t) => {
                self.has_param(t)
            }
            Ty::VecStore { meta, .. } => self.has_param(meta),
            Ty::Result(a, b) | Ty::Map(a, b) => self.has_param(a) || self.has_param(b),
            Ty::Tuple(items) => items.iter().any(|t| self.has_param(t)),
            Ty::Fn(ps, r) => ps.iter().any(|p| self.has_param(p)) || self.has_param(r),
            Ty::Tensor { elem, .. } => self.has_param(elem),
            Ty::Struct(k) | Ty::Enum(k) => self
                .instance_args
                .get(k)
                .is_some_and(|(_, args)| args.iter().any(|a| self.has_param(a))),
            _ => false,
        }
    }

    /// Replaces the type parameters in `ty` by what `bind` says (`Unknown` when unbound).
    fn subst_params(&mut self, ty: &Ty, bind: &HashMap<String, Ty>) -> Ty {
        match ty {
            Ty::Param(p) => bind.get(p).cloned().unwrap_or(Ty::Unknown),
            Ty::Vec(t) => Ty::Vec(Box::new(self.subst_params(t, bind))),
            Ty::Option(t) => Ty::Option(Box::new(self.subst_params(t, bind))),
            Ty::Task(t) => Ty::Task(Box::new(self.subst_params(t, bind))),
            Ty::Cache(t) => Ty::Cache(Box::new(self.subst_params(t, bind))),
            Ty::Set(t) => Ty::Set(Box::new(self.subst_params(t, bind))),
            Ty::VecStore { dim, meta } => Ty::VecStore {
                dim: dim.clone(),
                meta: Box::new(self.subst_params(meta, bind)),
            },
            Ty::Result(a, b) => Ty::Result(
                Box::new(self.subst_params(a, bind)),
                Box::new(self.subst_params(b, bind)),
            ),
            Ty::Map(a, b) => Ty::Map(
                Box::new(self.subst_params(a, bind)),
                Box::new(self.subst_params(b, bind)),
            ),
            Ty::Tuple(items) => {
                Ty::Tuple(items.iter().map(|t| self.subst_params(t, bind)).collect())
            }
            Ty::Fn(ps, r) => Ty::Fn(
                ps.iter().map(|p| self.subst_params(p, bind)).collect(),
                Box::new(self.subst_params(r, bind)),
            ),
            Ty::Tensor { elem, shape } => Ty::Tensor {
                elem: Box::new(self.subst_params(elem, bind)),
                shape: shape.clone(),
            },
            Ty::Struct(k) | Ty::Enum(k) if self.has_param(ty) => {
                let (base, args) = self.instance_args[k].clone();
                let args: Vec<Ty> = args.iter().map(|a| self.subst_params(a, bind)).collect();
                self.instantiate_adt(&base, args, &(0..0))
            }
            other => other.clone(),
        }
    }

    /// Binds the type parameters in `declared` by matching it against `actual`.
    fn infer_params(&self, declared: &Ty, actual: &Ty, bind: &mut HashMap<String, Ty>) {
        let actual = self.resolve(actual);
        match (declared, &actual) {
            (Ty::Param(p), a) => {
                if !matches!(a, Ty::Unknown | Ty::Never) {
                    bind.entry(p.clone()).or_insert_with(|| a.clone());
                }
            }
            (Ty::Vec(d), Ty::Vec(a))
            | (Ty::Option(d), Ty::Option(a))
            | (Ty::Task(d), Ty::Task(a))
            | (Ty::Cache(d), Ty::Cache(a))
            | (Ty::Set(d), Ty::Set(a)) => {
                self.infer_params(d, a, bind);
            }
            (Ty::Result(d1, d2), Ty::Result(a1, a2)) | (Ty::Map(d1, d2), Ty::Map(a1, a2)) => {
                self.infer_params(d1, a1, bind);
                self.infer_params(d2, a2, bind);
            }
            (Ty::Tuple(ds), Ty::Tuple(a)) if ds.len() == a.len() => {
                for (d, a) in ds.iter().zip(a) {
                    self.infer_params(d, a, bind);
                }
            }
            (Ty::Fn(dp, dr), Ty::Fn(ap, ar)) if dp.len() == ap.len() => {
                for (d, a) in dp.iter().zip(ap) {
                    self.infer_params(d, a, bind);
                }
                self.infer_params(dr, ar, bind);
            }
            (Ty::Tensor { elem: d, .. }, Ty::Tensor { elem: a, .. }) => {
                self.infer_params(d, a, bind)
            }
            (Ty::Struct(dk) | Ty::Enum(dk), Ty::Struct(ak) | Ty::Enum(ak)) => {
                if let (Some((db, dargs)), Some((ab, aargs))) =
                    (self.instance_args.get(dk), self.instance_args.get(ak))
                    && db == ab
                    && dargs.len() == aargs.len()
                {
                    for (d, a) in dargs.iter().zip(aargs) {
                        self.infer_params(d, a, bind);
                    }
                }
            }
            _ => {}
        }
    }

    /// Reports a type argument that does not implement a trait its parameter is bounded by.
    /// Reports each bound `ty` does not meet; whether it met them all.
    fn check_bounds(&mut self, param: &ast::GenericParam, ty: &Ty, span: &Span) -> bool {
        let mut all = true;
        for bound in &param.bounds {
            let ty = self.resolve(ty);
            // A trait of the program wins over a built-in bound of the same name.
            if !self.traits.contains_key(&bound.node) {
                let Some(builtin) = Builtin::from_name(&bound.node) else {
                    let known: Vec<&str> = self
                        .traits
                        .keys()
                        .map(String::as_str)
                        .chain(Builtin::NAMES)
                        .collect();
                    self.err_hint(
                        bound.span.clone(),
                        format!("cannot find the trait `{}`", bound.node),
                        closest(&bound.node, known)
                            .map(|c| format!("did you mean `{c}`?"))
                            .as_deref(),
                    );
                    all = false;
                    continue;
                };
                if !builtin.holds(&ty) {
                    all = false;
                    self.diags.push(
                        Diagnostic::error(
                            span.clone(),
                            format!(
                                "`{ty}` does not implement `{}`, which `{}` requires",
                                bound.node, param.name.node
                            ),
                        )
                        .with_note(builtin.meaning()),
                    );
                }
                continue;
            }
            let ok = match ty.clone() {
                Ty::Struct(n) | Ty::Enum(n) => self.impls.contains(&(bound.node.clone(), n)),
                Ty::Trait(t) => t == bound.node,
                Ty::Unknown | Ty::Never | Ty::Param(_) => true,
                _ => false,
            };
            if !ok {
                all = false;
                self.err(
                    span.clone(),
                    format!(
                        "`{ty}` does not implement `{}`, which `{}` requires",
                        bound.node, param.name.node
                    ),
                );
            }
        }
        all
    }

    /// `Stack<i64>`: the generic struct or enum `name` for these arguments, created the first time.
    /// With a type parameter among the arguments it only names the type (used to infer them).
    fn instantiate_adt(&mut self, name: &str, args: Vec<Ty>, span: &Span) -> Ty {
        let is_struct = self.generic_structs.contains_key(name);
        let generics = if is_struct {
            self.generic_structs[name].generics.clone()
        } else {
            self.generic_enums[name].generics.clone()
        };
        if args.len() != generics.len() {
            self.err(
                span.clone(),
                format!(
                    "`{name}` takes {} type argument(s), found {}",
                    generics.len(),
                    args.len()
                ),
            );
            return Ty::Unknown;
        }
        let args: Vec<Ty> = args.iter().map(|a| self.finalize_ty(a)).collect();
        if self.endless_instance(name, &args.iter().collect::<Vec<_>>(), span) {
            return Ty::Unknown;
        }
        let key = format!(
            "{name}<{}>",
            args.iter()
                .map(Ty::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        );
        self.instance_args
            .entry(key.clone())
            .or_insert((name.to_string(), args.clone()));
        let ty = if is_struct {
            Ty::Struct(key.clone())
        } else {
            Ty::Enum(key.clone())
        };
        if args.iter().any(|a| self.has_param(a))
            || self.struct_fields.contains_key(&key)
            || self.enums.contains_key(&key)
        {
            return ty;
        }
        for (g, a) in generics.iter().zip(&args) {
            self.check_bounds(g, a, span);
        }
        let bind: HashMap<String, Ty> = generics
            .iter()
            .map(|g| g.name.node.clone())
            .zip(args.iter().cloned())
            .collect();
        let saved_subst = std::mem::replace(&mut self.type_params, bind);
        let saved_impl = self.impl_ty.take();
        if is_struct {
            self.struct_fields.insert(key.clone(), Vec::new());
            let decl = self.generic_structs[name].clone();
            let mut fields = Vec::new();
            for f in &decl.fields {
                let t = self.resolve_type(&f.ty);
                fields.push((f.name.node.clone(), t));
            }
            self.struct_fields.insert(key.clone(), fields.clone());
            self.anon_structs.push(hir::StructDef {
                name: key.clone(),
                name_span: decl.name.span.clone(),
                is_pub: decl.is_pub,
                fields,
                defaults: Vec::new(),
                span: decl.span.clone(),
            });
        } else {
            self.enums.insert(key.clone(), Vec::new());
            let decl = self.generic_enums[name].clone();
            let mut variants = Vec::new();
            for v in &decl.variants {
                let tys: Vec<Ty> = v.fields.iter().map(|t| self.resolve_type(t)).collect();
                variants.push((v.name.node.clone(), tys));
            }
            self.enums.insert(key.clone(), variants.clone());
            self.anon_enums.push(hir::EnumDef {
                name: key.clone(),
                name_span: decl.name.span.clone(),
                is_pub: decl.is_pub,
                variants,
                span: decl.span.clone(),
            });
        }
        self.type_params = saved_subst;
        self.impl_ty = saved_impl;
        self.materialize_impls(name, &key, &args);
        ty
    }

    /// The methods of every `impl<T> Name<T>` for one instance: their signatures now, their bodies
    /// when the pending instances are checked.
    fn materialize_impls(&mut self, name: &str, key: &str, args: &[Ty]) {
        let impls = self.generic_impls.get(name).cloned().unwrap_or_default();
        for imp in impls {
            let mut bind: HashMap<String, Ty> = HashMap::new();
            for (written, actual) in imp.ty_args.iter().zip(args) {
                if written.path.len() == 1
                    && imp
                        .generics
                        .iter()
                        .any(|g| g.name.node == written.path[0].node)
                {
                    bind.insert(written.path[0].node.clone(), actual.clone());
                }
            }
            if let Some(tr) = &imp.trait_name
                && self.traits.contains_key(&tr.node)
            {
                self.impls.insert((tr.node.clone(), key.to_string()));
            }
            for f in &imp.fns {
                // A method with type parameters of its own is instantiated at each call that uses
                // it (see `generic_method_call`).
                if !f.generics.is_empty() {
                    if imp.trait_name.is_some() {
                        self.err(
                            f.name.span.clone(),
                            "a method of a trait cannot have type parameters of its own",
                        );
                    }
                    continue;
                }
                let full = format!("{key}::{}", f.name.node);
                self.methods.insert(full.clone(), key.to_string());
                if let Some(tr) = &imp.trait_name {
                    self.impl_of_fn.insert(full.clone(), tr.node.clone());
                }
                let saved_subst = std::mem::replace(&mut self.type_params, bind.clone());
                let saved_impl = self.impl_ty.replace(key.to_string());
                let params: Vec<Ty> = f.params.iter().map(|p| self.resolve_type(&p.ty)).collect();
                let ret = f.ret.as_ref().map_or(Ty::Unit, |t| self.resolve_type(t));
                self.type_params = saved_subst;
                self.impl_ty = saved_impl;
                self.fn_sigs.insert(full.clone(), (params, ret));
                let mut renamed = f.clone();
                renamed.name.node = full;
                self.pending.push(Pending {
                    f: renamed,
                    impl_ty: Some(key.to_string()),
                    subst: bind.clone(),
                });
            }
        }
    }

    /// The type (`Box`, `Plain`) whose `impl` has a method `name` with type parameters of its own,
    /// when `ty` is one of its values.
    fn generic_method_owner(&self, ty: &Ty, name: &str) -> Option<String> {
        let key = match self.resolve(ty) {
            Ty::Struct(k) | Ty::Enum(k) => k,
            _ => return None,
        };
        let base = self
            .instance_args
            .get(&key)
            .map_or(key, |(base, _)| base.clone());
        self.generic_impls
            .get(&base)?
            .iter()
            .any(|i| {
                i.fns
                    .iter()
                    .any(|f| f.name.node == name && !f.generics.is_empty())
            })
            .then_some(base)
    }

    /// `recv.m(args)` where `m` has type parameters of its own (`fn map[U](self, f: (T) -> U)`):
    /// infer them from the arguments, create the instance for them, call it.
    fn generic_method_call(
        &mut self,
        receiver: hir::Expr,
        owner: &str,
        name: &str,
        args: &[ast::Expr],
        expected: Option<&Ty>,
        span: &Span,
    ) -> hir::Expr {
        let bad = |this: &mut Self, msg: String| {
            this.err(span.clone(), msg);
            Self::mk(hir::ExprKind::Error, Ty::Unknown, span)
        };
        let Some((decl, imp)) = self.generic_impls.get(owner).and_then(|imps| {
            imps.iter().find_map(|imp| {
                imp.fns
                    .iter()
                    .find(|f| f.name.node == name && !f.generics.is_empty())
                    .map(|f| (f.clone(), imp.clone()))
            })
        }) else {
            return bad(self, format!("`{owner}` has no method `{name}`"));
        };
        let (Ty::Struct(key) | Ty::Enum(key)) = self.resolve(&receiver.ty) else {
            return bad(self, format!("no method `{name}` on `{}`", receiver.ty));
        };
        // What the type's own parameters stand for in this receiver (`T` is `Int` in `Box<Int>`).
        let mut impl_bind: HashMap<String, Ty> = HashMap::new();
        if let Some((_, type_args)) = self.instance_args.get(&key).cloned() {
            for (written, actual) in imp.ty_args.iter().zip(&type_args) {
                if written.path.len() == 1
                    && imp
                        .generics
                        .iter()
                        .any(|g| g.name.node == written.path[0].node)
                {
                    impl_bind.insert(written.path[0].node.clone(), actual.clone());
                }
            }
        }
        // The signature, with the method's own parameters left as `Ty::Param`.
        let mut sig_params = impl_bind.clone();
        for g in &decl.generics {
            sig_params.insert(g.name.node.clone(), Ty::Param(g.name.node.clone()));
        }
        let saved_subst = std::mem::replace(&mut self.type_params, sig_params);
        let saved_impl = self.impl_ty.replace(key.clone());
        let decl_params: Vec<Ty> = decl
            .params
            .iter()
            .map(|p| self.resolve_type(&p.ty))
            .collect();
        let decl_ret = decl.ret.as_ref().map_or(Ty::Unit, |t| self.resolve_type(t));
        self.type_params = saved_subst;
        self.impl_ty = saved_impl;
        if decl_params.len() != args.len() + 1 {
            return bad(
                self,
                format!(
                    "expected {} argument(s), found {}",
                    decl_params.len().saturating_sub(1),
                    args.len()
                ),
            );
        }
        let mut bind: HashMap<String, Ty> = HashMap::new();
        let mut checked: Vec<Option<hir::Expr>> = Vec::new();
        for (a, declared) in args.iter().zip(&decl_params[1..]) {
            if matches!(a.node, ast::ExprKind::Closure { .. }) {
                checked.push(None);
            } else {
                let e = self.expr(a, None);
                self.infer_params(declared, &e.ty, &mut bind);
                checked.push(Some(e));
            }
        }
        if let Some(want) = expected {
            let want = self.resolve(want);
            self.infer_params(&decl_ret, &want, &mut bind);
        }
        for (i, a) in args.iter().enumerate() {
            if checked[i].is_none() {
                let hint = self.subst_params(&decl_params[i + 1], &bind);
                let e = self.expr(a, Some(&hint));
                self.infer_params(&decl_params[i + 1], &e.ty, &mut bind);
                checked[i] = Some(e);
            }
        }
        // An argument that is not a function where one is declared is the mistake to report,
        // not the type parameters it leaves open.
        for (declared, arg) in decl_params[1..].iter().zip(&checked) {
            if let (Ty::Fn(..), Some(arg)) = (declared, arg) {
                let shown = self.resolve(&arg.ty);
                if !matches!(shown, Ty::Fn(..) | Ty::Unknown | Ty::Never) {
                    return bad(
                        self,
                        format!("mismatched types: expected `{declared}`, found `{shown}`"),
                    );
                }
            }
        }
        for g in &decl.generics {
            if !bind.contains_key(&g.name.node) {
                return bad(
                    self,
                    format!(
                        "cannot infer the type parameter `{}` of `{name}`: add a type annotation",
                        g.name.node
                    ),
                );
            }
        }
        // A literal argument takes the type the call is used as (`let n: Int = s.fold(0, f)`)
        // before it is pinned to its default.
        if let Some(want) = expected {
            let ret = self.subst_params(&decl_ret, &bind);
            self.unify(want, &ret);
        }
        let bind: HashMap<String, Ty> = bind
            .into_iter()
            .map(|(k, v)| {
                let v = self.finalize_ty(&v);
                (k, v)
            })
            .collect();
        let mut bounds_ok = true;
        for g in &decl.generics {
            let ty = bind[&g.name.node].clone();
            bounds_ok &= self.check_bounds(g, &ty, span);
        }
        let params: Vec<Ty> = decl_params
            .iter()
            .map(|p| self.subst_params(p, &bind))
            .collect();
        let ret = self.subst_params(&decl_ret, &bind);
        let shown: Vec<String> = decl
            .generics
            .iter()
            .map(|g| bind[&g.name.node].to_string())
            .collect();
        let full = format!("{key}::{name}<{}>", shown.join(", "));
        let growing = {
            let tys: Vec<&Ty> = bind.values().collect();
            self.endless_instance(name, &tys, span)
        };
        if bounds_ok && !growing && !self.fn_sigs.contains_key(&full) {
            self.fn_sigs
                .insert(full.clone(), (params.clone(), ret.clone()));
            self.methods.insert(full.clone(), key.clone());
            let mut renamed = decl.clone();
            renamed.name.node = full.clone();
            renamed.generics = Vec::new();
            let mut subst = impl_bind;
            subst.extend(bind.clone());
            self.pending.push(Pending {
                f: renamed,
                impl_ty: Some(key.clone()),
                subst,
            });
        }
        let mut all = vec![receiver];
        for (e, p) in checked.into_iter().zip(&params[1..]) {
            let e = e.expect("every argument was checked");
            all.push(self.coerce(e, p));
        }
        let callee = Self::mk(
            hir::ExprKind::Fn(full),
            Ty::Fn(params, Box::new(ret.clone())),
            span,
        );
        Self::mk(
            hir::ExprKind::Call {
                callee: Box::new(callee),
                args: all,
            },
            ret,
            span,
        )
    }

    /// A call of a generic function, or of an associated function of a generic type
    /// (`Stack::new()`): infer the type arguments, create the instance, call it.
    fn generic_call(
        &mut self,
        name: &str,
        type_name: Option<&str>,
        explicit: &[ast::Type],
        args: &[ast::Expr],
        expected: Option<&Ty>,
        span: &Span,
    ) -> hir::Expr {
        let bad = |this: &mut Self, msg: String| {
            this.err(span.clone(), msg);
            Self::mk(hir::ExprKind::Error, Ty::Unknown, span)
        };
        // The declaration and the type parameters in play.
        let (decl, generics, owner) = match type_name {
            Some(t) => {
                let found = self.generic_impls.get(t).and_then(|imps| {
                    imps.iter().find_map(|imp| {
                        imp.fns
                            .iter()
                            .find(|f| f.name.node == name)
                            .map(|f| (f.clone(), imp.clone()))
                    })
                });
                let Some((f, imp)) = found else {
                    return bad(self, format!("`{t}` has no associated function `{name}`"));
                };
                if !f.generics.is_empty() {
                    return bad(
                        self,
                        "methods with their own type parameters are not supported yet".into(),
                    );
                }
                (f, imp.generics.clone(), Some(imp))
            }
            None => {
                let f = self.generic_fns[name].clone();
                let g = f.generics.clone();
                (f, g, None)
            }
        };
        // The signature with type parameters left as `Ty::Param`.
        let param_types: HashMap<String, Ty> = generics
            .iter()
            .map(|g| (g.name.node.clone(), Ty::Param(g.name.node.clone())))
            .collect();
        let saved_subst = std::mem::replace(&mut self.type_params, param_types);
        let saved_impl = self.impl_ty.take();
        let owner_patterns = if let (Some(imp), Some(t)) = (&owner, type_name) {
            let pattern: Vec<Ty> = imp.ty_args.iter().map(|a| self.resolve_type(a)).collect();
            let instantiated = self.instantiate_adt(t, pattern, span);
            if let Ty::Struct(k) | Ty::Enum(k) = &instantiated {
                self.impl_ty = Some(k.clone());
            }
            Some((t.to_string(), instantiated))
        } else {
            None
        };
        let decl_params: Vec<Ty> = decl
            .params
            .iter()
            .map(|p| self.resolve_type(&p.ty))
            .collect();
        let decl_ret = decl.ret.as_ref().map_or(Ty::Unit, |t| self.resolve_type(t));
        self.type_params = saved_subst;
        self.impl_ty = saved_impl;
        if decl_params.len() != args.len() {
            return bad(
                self,
                format!(
                    "expected {} argument(s), found {}",
                    decl_params.len(),
                    args.len()
                ),
            );
        }
        // Arguments first (closures wait until the types they need are known).
        let mut bind: HashMap<String, Ty> = HashMap::new();
        if !explicit.is_empty() {
            if explicit.len() != generics.len() {
                return bad(
                    self,
                    format!(
                        "`{name}` takes {} type argument(s), found {}",
                        generics.len(),
                        explicit.len()
                    ),
                );
            }
            for (g, t) in generics.iter().zip(explicit) {
                let ty = self.resolve_type(t);
                bind.insert(g.name.node.clone(), ty);
            }
        }
        let mut checked: Vec<Option<hir::Expr>> = Vec::new();
        for (a, declared) in args.iter().zip(&decl_params) {
            if matches!(a.node, ast::ExprKind::Closure { .. }) {
                checked.push(None);
            } else {
                let e = self.expr(a, None);
                self.infer_params(declared, &e.ty, &mut bind);
                checked.push(Some(e));
            }
        }
        if let Some(want) = expected {
            let want = self.resolve(want);
            self.infer_params(&decl_ret, &want, &mut bind);
        }
        for (i, a) in args.iter().enumerate() {
            if checked[i].is_none() {
                let hint = self.subst_params(&decl_params[i], &bind);
                let e = self.expr(a, Some(&hint));
                self.infer_params(&decl_params[i], &e.ty, &mut bind);
                checked[i] = Some(e);
            }
        }
        for g in &generics {
            if !bind.contains_key(&g.name.node) {
                return bad(
                    self,
                    format!(
                        "cannot infer the type parameter `{}` of `{name}`: add a type annotation, or write the type in the call: `{name}[Type](..)`",
                        g.name.node
                    ),
                );
            }
        }
        // Now that the impl's type parameters are bound from the arguments, materialise the
        // associated functions and methods for this concrete instance (the earlier
        // `instantiate_adt` used `Param`s only to resolve the declaration's signature).
        if let Some((t, instantiated)) = owner_patterns {
            let pattern: Vec<Ty> = match instantiated {
                Ty::Struct(k) | Ty::Enum(k) => self
                    .instance_args
                    .get(&k)
                    .map(|(_, args)| args.clone())
                    .map(|args| args.iter().map(|a| self.subst_params(a, &bind)).collect())
                    .unwrap_or_default(),
                _ => Vec::new(),
            };
            if !pattern.is_empty() {
                self.instantiate_adt(&t, pattern, span);
            }
        }
        // A literal argument must take the type the call is used as (`let n: Int = id(7)`)
        // before it is pinned to its default.
        if let Some(want) = expected {
            let ret = self.subst_params(&decl_ret, &bind);
            self.unify(want, &ret);
        }
        // A literal that nothing has pinned yet keeps a free function's call open: the instance
        // is chosen when the enclosing function is finished, so `let a = id(3)` can still be
        // used as an `Int`.
        let open = owner.is_none() && bind.values().any(|t| self.has_literal_var(t));
        let bind: HashMap<String, Ty> = bind
            .into_iter()
            .map(|(k, v)| {
                let v = if open {
                    self.resolve(&v)
                } else {
                    self.finalize_ty(&v)
                };
                (k, v)
            })
            .collect();
        let mut bounds_ok = true;
        if !open {
            for g in &generics {
                let ty = bind[&g.name.node].clone();
                bounds_ok &= self.check_bounds(g, &ty, span);
            }
        }
        let params: Vec<Ty> = decl_params
            .iter()
            .map(|p| self.subst_params(p, &bind))
            .collect();
        let ret = self.subst_params(&decl_ret, &bind);
        // The instance to call.
        let full = match (&owner, type_name) {
            (Some(imp), Some(t)) => {
                let type_args: Vec<Ty> = imp
                    .ty_args
                    .iter()
                    .map(|a| {
                        if a.path.len() == 1 {
                            bind.get(&a.path[0].node).cloned().unwrap_or(Ty::Unknown)
                        } else {
                            Ty::Unknown
                        }
                    })
                    .collect();
                match self.instantiate_adt(t, type_args, span) {
                    Ty::Struct(k) | Ty::Enum(k) => format!("{k}::{name}"),
                    _ => return Self::mk(hir::ExprKind::Error, Ty::Unknown, span),
                }
            }
            _ if open => {
                self.open_calls.push(OpenCall {
                    name: name.to_string(),
                    decl: decl.clone(),
                    generics: generics.clone(),
                    params: decl_params.clone(),
                    ret: decl_ret.clone(),
                    bind: bind.clone(),
                    span: span.clone(),
                });
                format!("{OPEN_CALL}{}", self.open_calls.len() - 1)
            }
            // The body is not checked for types that do not meet the bounds: it would only
            // repeat the mistake.
            _ if !bounds_ok => format!("{name}<invalid>"),
            _ => self.fn_instance(name, &decl, &bind, &params, &ret, span),
        };
        let args: Vec<hir::Expr> = checked
            .into_iter()
            .zip(&params)
            .map(|(e, p)| {
                let e = e.expect("every argument was checked");
                self.coerce(e, p)
            })
            .collect();
        let callee = Self::mk(
            hir::ExprKind::Fn(full),
            Ty::Fn(params, Box::new(ret.clone())),
            span,
        );
        Self::mk(
            hir::ExprKind::Call {
                callee: Box::new(callee),
                args,
            },
            ret,
            span,
        )
    }

    /// Whether a literal variable (`{integer}`, `{float}`) is still free somewhere in `ty`.
    fn has_literal_var(&self, ty: &Ty) -> bool {
        match self.resolve(ty) {
            Ty::IntVar(_) | Ty::FloatVar(_) => true,
            Ty::Vec(t) | Ty::Option(t) | Ty::Task(t) | Ty::Cache(t) | Ty::Set(t) => {
                self.has_literal_var(&t)
            }
            Ty::VecStore { meta, .. } => self.has_literal_var(&meta),
            Ty::Result(a, b) | Ty::Map(a, b) => {
                self.has_literal_var(&a) || self.has_literal_var(&b)
            }
            Ty::Tuple(items) => items.iter().any(|t| self.has_literal_var(t)),
            Ty::Fn(ps, r) => ps.iter().any(|p| self.has_literal_var(p)) || self.has_literal_var(&r),
            _ => false,
        }
    }

    /// How many parts make up `ty`: `List[(Int, Text)]` has four. It stays small for every type a
    /// person writes, and grows without bound for one that keeps being wrapped or doubled.
    fn type_size(&self, ty: &Ty) -> usize {
        let sum = |tys: &[&Ty]| tys.iter().map(|t| self.type_size(t)).sum::<usize>();
        1 + match ty {
            Ty::Vec(t) | Ty::Option(t) | Ty::Task(t) | Ty::Cache(t) | Ty::Set(t) => {
                self.type_size(t)
            }
            Ty::Tensor { elem, .. } => self.type_size(elem),
            Ty::VecStore { meta, .. } => self.type_size(meta),
            Ty::Result(a, b) | Ty::Map(a, b) => sum(&[a, b]),
            Ty::Tuple(items) => items.iter().map(|t| self.type_size(t)).sum(),
            Ty::Fn(params, ret) => {
                params.iter().map(|t| self.type_size(t)).sum::<usize>() + self.type_size(ret)
            }
            Ty::Struct(key) | Ty::Enum(key) => self
                .instance_args
                .get(key)
                .map_or(0, |(_, args)| args.iter().map(|t| self.type_size(t)).sum()),
            _ => 0,
        }
    }

    /// Reports (and says so) when the types an instance of `name` is made for are too big:
    /// that is a generic function or type that keeps asking for a bigger version of itself.
    fn endless_instance(&mut self, name: &str, tys: &[&Ty], span: &Span) -> bool {
        let Some(deep) = tys.iter().find(|t| self.type_size(t) > MAX_TYPE_SIZE) else {
            return false;
        };
        let mut shown = deep.to_string();
        if shown.len() > 60 {
            shown.truncate(57);
            shown.push_str("...");
        }
        self.err_hint(
            span.clone(),
            format!("`{name}` is instantiated with types that keep growing: `{shown}`"),
            Some("a generic function that calls itself with a bigger type never ends"),
        );
        true
    }

    /// The instance of the generic function `name` for `bind`, queued for checking the first time.
    fn fn_instance(
        &mut self,
        name: &str,
        decl: &ast::Fn,
        bind: &HashMap<String, Ty>,
        params: &[Ty],
        ret: &Ty,
        span: &Span,
    ) -> String {
        let generics = &decl.generics;
        let tys: Vec<&Ty> = bind.values().collect();
        if self.endless_instance(name, &tys, span) {
            return format!("{name}<too deep>");
        }
        let shown: Vec<String> = generics
            .iter()
            .map(|g| bind[&g.name.node].to_string())
            .collect();
        let key = format!("{name}<{}>", shown.join(", "));
        if !self.fn_sigs.contains_key(&key) {
            self.fn_sigs
                .insert(key.clone(), (params.to_vec(), ret.clone()));
            let mut renamed = decl.clone();
            renamed.name.node = key.clone();
            renamed.generics = Vec::new();
            self.pending.push(Pending {
                f: renamed,
                impl_ty: None,
                subst: bind.clone(),
            });
        }
        key
    }

    /// Picks the instance of a call left open by `generic_call`, now that its literals are
    /// pinned to what the function used them as (or to their defaults).
    fn close_generic_call(&mut self, placeholder: &str) -> String {
        let index: usize = placeholder[OPEN_CALL.len()..].parse().unwrap_or(0);
        let call = self.open_calls[index].clone();
        let bind: HashMap<String, Ty> = call
            .bind
            .iter()
            .map(|(k, v)| (k.clone(), self.finalize_ty(v)))
            .collect();
        let mut bounds_ok = true;
        for g in &call.generics {
            let ty = bind[&g.name.node].clone();
            bounds_ok &= self.check_bounds(g, &ty, &call.span);
        }
        if !bounds_ok {
            return format!("{}<invalid>", call.name);
        }
        let params: Vec<Ty> = call
            .params
            .iter()
            .map(|p| self.subst_params(p, &bind))
            .collect();
        let ret = self.subst_params(&call.ret, &bind);
        self.fn_instance(&call.name, &call.decl, &bind, &params, &ret, &call.span)
    }

    /// The full name (`Point::norm`) of the method `name` of a struct or enum type, if there is one.
    fn method_of(&self, ty: &Ty, name: &str) -> Option<String> {
        let type_name = match self.resolve(ty) {
            Ty::Struct(n) | Ty::Enum(n) => n,
            Ty::Named(n) if self.instance_args.contains_key(&n) => n,
            _ => return None,
        };
        let full = format!("{type_name}::{name}");
        if self.methods.contains_key(&full) {
            return Some(full);
        }
        // A default method of a trait the type implements.
        let mut candidates: Vec<&String> = self
            .impls
            .iter()
            .filter(|(_, t)| *t == type_name)
            .map(|(tr, _)| tr)
            .collect();
        candidates.sort();
        candidates.into_iter().find_map(|tr| {
            let declares = self.traits[tr]
                .iter()
                .any(|(m, required)| m == name && !required);
            declares.then(|| format!("{tr}::{name}"))
        })
    }

    /// For a value whose type is a trait: the trait, when it declares a method called `name`.
    fn trait_method(&self, ty: &Ty, name: &str) -> Option<String> {
        match self.resolve(ty) {
            Ty::Trait(t)
                if self
                    .traits
                    .get(&t)
                    .is_some_and(|ms| ms.iter().any(|(m, _)| m == name)) =>
            {
                Some(t)
            }
            _ => None,
        }
    }

    /// `receiver.method(args)` where the receiver's type is a trait: chosen when the program runs.
    fn dyn_call(
        &mut self,
        trait_name: &str,
        method: &str,
        receiver: hir::Expr,
        args: &[ast::Expr],
        span: &Span,
    ) -> hir::Expr {
        let full = format!("{trait_name}::{method}");
        let (params, ret) = self.fn_sigs[&full].clone();
        if params.len() != args.len() + 1 {
            self.err(
                span.clone(),
                format!(
                    "expected {} argument(s), found {}",
                    params.len().saturating_sub(1),
                    args.len()
                ),
            );
        }
        let mut checked = vec![receiver];
        for (i, a) in args.iter().enumerate() {
            let want = params.get(i + 1);
            let a = self.expr(a, want);
            checked.push(match want {
                Some(w) => self.coerce(a, w),
                None => a,
            });
        }
        Self::mk(
            hir::ExprKind::DynCall {
                trait_name: trait_name.to_string(),
                method: method.to_string(),
                args: checked,
            },
            ret,
            span,
        )
    }

    /// `ty` with the trait's `Self` replaced by the implementing type.
    fn with_self(ty: &Ty, trait_name: &str, concrete: &Ty) -> Ty {
        let go = |t: &Ty| Self::with_self(t, trait_name, concrete);
        match ty {
            Ty::Trait(n) if n == trait_name => concrete.clone(),
            Ty::Vec(t) => Ty::Vec(Box::new(go(t))),
            Ty::Option(t) => Ty::Option(Box::new(go(t))),
            Ty::Task(t) => Ty::Task(Box::new(go(t))),
            Ty::Cache(t) => Ty::Cache(Box::new(go(t))),
            Ty::Set(t) => Ty::Set(Box::new(go(t))),
            Ty::Result(a, b) => Ty::Result(Box::new(go(a)), Box::new(go(b))),
            Ty::Map(k, v) => Ty::Map(Box::new(go(k)), Box::new(go(v))),
            Ty::Tuple(items) => Ty::Tuple(items.iter().map(go).collect()),
            Ty::Fn(p, r) => Ty::Fn(p.iter().map(go).collect(), Box::new(go(r))),
            other => other.clone(),
        }
    }

    /// Every `impl Trait for Type` must define the required methods with the trait's signatures
    /// and may only add methods that the trait declares.
    fn check_trait_impls(&mut self, fns: &[(ast::Fn, Option<String>)]) {
        let impls = self.impl_spans.clone();
        for (trait_name, ty, span) in impls {
            let declared = self.traits[&trait_name].clone();
            let concrete = if self.enums.contains_key(&ty) {
                Ty::Enum(ty.clone())
            } else {
                Ty::Struct(ty.clone())
            };
            for (method, required) in &declared {
                let (trait_key, impl_key) =
                    (format!("{trait_name}::{method}"), format!("{ty}::{method}"));
                match (
                    self.fn_sigs.get(&impl_key).cloned(),
                    self.fn_sigs.get(&trait_key).cloned(),
                ) {
                    (None, _) if *required => self.err(
                        span.clone(),
                        format!("`type {ty}({trait_name})` is missing the method `{method}`"),
                    ),
                    (Some((got_params, got_ret)), Some((want_params, want_ret))) => {
                        let want_params: Vec<Ty> = want_params
                            .iter()
                            .map(|p| Self::with_self(p, &trait_name, &concrete))
                            .collect();
                        let want_ret = Self::with_self(&want_ret, &trait_name, &concrete);
                        let same = got_params.len() == want_params.len()
                            && got_params
                                .iter()
                                .zip(&want_params)
                                .all(|(g, w)| g.accepts(w) && w.accepts(g))
                            && got_ret.accepts(&want_ret)
                            && want_ret.accepts(&got_ret);
                        if !same {
                            let shown = |ps: &[Ty], r: &Ty| {
                                let ps: Vec<String> = ps.iter().map(Ty::to_string).collect();
                                format!("({}) -> {r}", ps.join(", "))
                            };
                            let at = fns
                                .iter()
                                .find(|(f, _)| f.name.node == impl_key)
                                .map_or(span.clone(), |(f, _)| f.name.span.clone());
                            self.err(
                                at,
                                format!(
                                    "`{ty}.{method}` has the signature {} but `{trait_name}` declares {}",
                                    shown(&got_params, &got_ret),
                                    shown(&want_params, &want_ret)
                                ),
                            );
                        }
                    }
                    _ => {}
                }
            }
            for (f, impl_ty) in fns {
                if impl_ty.as_deref() == Some(ty.as_str())
                    && let Some(m) = f.name.node.strip_prefix(&format!("{ty}::"))
                    && !declared.iter().any(|(d, _)| d == m)
                    && self.impls.contains(&(trait_name.clone(), ty.clone()))
                    && self
                        .impl_of_fn
                        .get(&f.name.node)
                        .is_some_and(|t| *t == trait_name)
                {
                    self.err(
                        f.name.span.clone(),
                        format!("`{m}` is not a method of the trait `{trait_name}`"),
                    );
                }
            }
        }
    }

    /// Checks `receiver.method(args)` against the signature of `full` (receiver first).
    fn method_call(
        &mut self,
        full: &str,
        receiver: hir::Expr,
        args: &[ast::Expr],
        span: &Span,
    ) -> hir::Expr {
        let (params, ret) = self.fn_sigs[full].clone();
        let takes_self = params.first().is_some_and(|p| {
            matches!(
                (p, self.methods.get(full)),
                (Ty::Struct(n) | Ty::Enum(n) | Ty::Trait(n), Some(t)) if n == t
            )
        });
        let name = full.rsplit("::").next().unwrap_or(full).to_string();
        if !takes_self {
            self.err(
                span.clone(),
                format!("`{name}` has no `self` parameter, call it as `{full}(..)`"),
            );
            return Self::mk(hir::ExprKind::Error, Ty::Unknown, span);
        }
        if params.len() != args.len() + 1 {
            self.err(
                span.clone(),
                format!(
                    "expected {} argument(s), found {}",
                    params.len() - 1,
                    args.len()
                ),
            );
        }
        let mut checked = vec![receiver];
        for (i, a) in args.iter().enumerate() {
            let want = params.get(i + 1);
            let a = self.expr(a, want);
            checked.push(match want {
                Some(w) => self.coerce(a, w),
                None => a,
            });
        }
        let callee = Self::mk(
            hir::ExprKind::Fn(full.to_string()),
            Ty::Fn(params, Box::new(ret.clone())),
            span,
        );
        Self::mk(
            hir::ExprKind::Call {
                callee: Box::new(callee),
                args: checked,
            },
            ret,
            span,
        )
    }

    /// An `async fn` with type parameters, or in a type that has them, is not supported yet.
    fn reject_generic_async(&mut self, program: &ast::Program) {
        let mut bad: Vec<Span> = Vec::new();
        for item in &program.items {
            match item {
                ast::Item::Fn(f) if f.is_async && !f.generics.is_empty() => {
                    bad.push(f.name.span.clone());
                }
                ast::Item::Impl(imp) => {
                    for f in imp.fns.iter().filter(|f| f.is_async) {
                        if !imp.generics.is_empty() || !f.generics.is_empty() {
                            bad.push(f.name.span.clone());
                        }
                    }
                }
                _ => {}
            }
        }
        for span in bad {
            self.err(
                span,
                "an `async fn` cannot have type parameters yet, nor belong to a generic type",
            );
        }
    }

    fn record_labels(&mut self, en: &ast::Enum) {
        for v in &en.variants {
            if v.from {
                if !en.generics.is_empty() {
                    self.err(
                        v.name.span.clone(),
                        "a generic enum cannot mark a variant `from`",
                    );
                } else if v.fields.len() != 1 {
                    self.err(
                        v.name.span.clone(),
                        format!(
                            "a variant marked `from` holds one value: `from {}(Type)`",
                            v.name.node
                        ),
                    );
                } else {
                    self.enum_from
                        .insert((en.name.node.clone(), v.name.node.clone()));
                }
            }
            if !v.names.is_empty() {
                let names = v.names.iter().map(|n| n.node.clone()).collect();
                self.enum_labels
                    .insert((en.name.node.clone(), v.name.node.clone()), names);
            }
        }
    }

    /// The names of the values of `Enum.Variant`, for the enum as declared or one of its
    /// instances (`Maybe<i64>`); empty when the values have no names.
    fn labels_of(&self, enum_name: &str, variant: &str) -> Vec<String> {
        let base = self
            .instance_args
            .get(enum_name)
            .map_or(enum_name, |(b, _)| b.as_str());
        self.enum_labels
            .get(&(base.to_string(), variant.to_string()))
            .cloned()
            .unwrap_or_default()
    }

    /// `Shape.Rect(w: 1.0, h: 2.0)`: the values in the order the variant declares them.
    fn order_variant_args(
        &mut self,
        enum_name: &str,
        variant: &ast::Ident,
        given: &[(ast::Ident, ast::Expr)],
        span: &Span,
    ) -> Option<Vec<ast::Expr>> {
        let labels = self.labels_of(enum_name, &variant.node);
        if labels.is_empty() {
            self.err(
                span.clone(),
                format!(
                    "the values of `{enum_name}.{}` have no names; write them in order, `{enum_name}.{}(a, b)`",
                    variant.node, variant.node
                ),
            );
            return None;
        }
        let mut slots: Vec<Option<ast::Expr>> = vec![None; labels.len()];
        let mut ok = true;
        for (name, value) in given {
            match labels.iter().position(|l| *l == name.node) {
                Some(i) if slots[i].is_none() => slots[i] = Some(value.clone()),
                Some(_) => {
                    self.err(name.span.clone(), format!("`{}` is given twice", name.node));
                    ok = false;
                }
                None => {
                    let hint =
                        closest(&name.node, labels.iter().map(String::as_str)).map(str::to_string);
                    self.err_hint(
                        name.span.clone(),
                        format!(
                            "`{enum_name}.{}` has no value named `{}`",
                            variant.node, name.node
                        ),
                        hint.as_deref(),
                    );
                    ok = false;
                }
            }
        }
        if let Some(i) = slots.iter().position(Option::is_none)
            && ok
        {
            self.err(
                span.clone(),
                format!("`{enum_name}.{}` is missing `{}`", variant.node, labels[i]),
            );
            ok = false;
        }
        ok.then(|| slots.into_iter().flatten().collect())
    }

    /// `Enum::Variant` or `Enum::Variant(args..)`.
    fn enum_ctor(
        &mut self,
        enum_name: &str,
        variant: &ast::Ident,
        args: &[ast::Expr],
        span: &Span,
    ) -> hir::Expr {
        let ty = Ty::Enum(enum_name.to_string());
        if !self.enums.contains_key(enum_name) {
            // The type arguments could not be inferred (already reported).
            for a in args {
                let _ = self.expr(a, None);
            }
            return Self::mk(hir::ExprKind::Error, Ty::Unknown, span);
        }
        let Some(fields) = self.enums[enum_name]
            .iter()
            .find(|(n, _)| *n == variant.node)
            .map(|(_, f)| f.clone())
        else {
            self.err(
                variant.span.clone(),
                format!("enum `{enum_name}` has no variant `{}`", variant.node),
            );
            return Self::mk(hir::ExprKind::Error, ty, span);
        };
        if fields.len() != args.len() {
            self.err(
                span.clone(),
                format!(
                    "`{enum_name}.{}` takes {} value(s), found {}",
                    variant.node,
                    fields.len(),
                    args.len()
                ),
            );
        }
        let args = args
            .iter()
            .enumerate()
            .map(|(i, a)| {
                let want = fields.get(i);
                let a = self.expr(a, want);
                match want {
                    Some(w) => self.coerce(a, w),
                    None => a,
                }
            })
            .collect();
        Self::mk(
            hir::ExprKind::EnumCtor {
                enum_name: enum_name.to_string(),
                variant: variant.node.clone(),
                args,
            },
            ty,
            span,
        )
    }

    fn match_expr(
        &mut self,
        scrutinee: &ast::Expr,
        arms: &[ast::Arm],
        expected: Option<&Ty>,
        span: &Span,
    ) -> hir::Expr {
        let diags_before = self.diags.len();
        let scrut = self.expr(scrutinee, None);
        let sty = self.resolve(&scrut.ty);
        if arms.is_empty() {
            self.err(span.clone(), "a `match` needs at least one arm");
        }
        let expected = expected.cloned();
        let mut ty = Ty::Never;
        let mut out = Vec::new();
        for arm in arms {
            self.scopes.push(HashMap::new());
            let pat = self.pattern(&arm.pat, &sty);
            let guard = arm.guard.as_ref().map(|g| {
                let g = self.expr(g, Some(&Ty::bool()));
                self.coerce(g, &Ty::bool())
            });
            let want = expected
                .clone()
                .or_else(|| (ty != Ty::Never).then(|| ty.clone()));
            let body = self.expr(&arm.body, want.as_ref());
            self.scopes.pop();
            if self.unify(&ty, &body.ty) {
                if ty == Ty::Never {
                    ty = body.ty.clone();
                }
            } else {
                self.err(
                    body.span.clone(),
                    format!(
                        "`match` arms have incompatible types: `{}` and `{}`",
                        self.resolve(&ty),
                        self.resolve(&body.ty)
                    ),
                );
                ty = Ty::Unknown;
            }
            out.push(hir::Arm {
                pat,
                guard,
                body,
                unreachable: false,
            });
        }
        self.check_exhaustive(&sty, &out, span);
        if self.diags.len() == diags_before {
            // The arm the parser adds for `if x is Pattern:` has no pattern of its own.
            let written: Vec<bool> = arms.iter().map(|a| a.pat.span != *span).collect();
            for (i, dead) in self.unreachable_arms(&sty, &out).into_iter().enumerate() {
                out[i].unreachable = dead && written[i];
            }
        }
        Self::mk(
            hir::ExprKind::Match {
                scrutinee: Box::new(scrut),
                arms: out,
            },
            ty,
            span,
        )
    }

    fn pattern(&mut self, p: &ast::Pattern, ty: &Ty) -> hir::Pat {
        use ast::PatKind as P;
        let ty = self.resolve(ty);
        match &p.node {
            P::Wild => hir::Pat::Wild,
            P::Tuple(items) => {
                let parts: Vec<Ty> = match &ty {
                    Ty::Tuple(ts) if ts.len() == items.len() => ts.clone(),
                    Ty::Unknown => vec![Ty::Unknown; items.len()],
                    other => {
                        self.err(
                            p.span.clone(),
                            format!(
                                "a pattern with {} parts cannot match `{other}`",
                                items.len()
                            ),
                        );
                        vec![Ty::Unknown; items.len()]
                    }
                };
                hir::Pat::Tuple(
                    items
                        .iter()
                        .zip(&parts)
                        .map(|(item, t)| self.pattern(item, t))
                        .collect(),
                )
            }
            P::Bind(name) if name == "None" => {
                if !matches!(ty, Ty::Option(_) | Ty::Unknown) {
                    self.err(
                        p.span.clone(),
                        format!("`None` patterns need an `Option`, found `{ty}`"),
                    );
                }
                hir::Pat::Variant {
                    enum_name: Some("Option".into()),
                    variant: "None".into(),
                    args: vec![],
                }
            }
            P::Bind(name) => {
                let id = ast::Ident {
                    node: name.clone(),
                    span: p.span.clone(),
                };
                hir::Pat::Bind(self.declare(&id, ty))
            }
            P::Lit(l) => {
                let lit_ty = match l {
                    ast::Lit::Int(_) => self.fresh(false),
                    ast::Lit::Float(_) => self.fresh(true),
                    ast::Lit::Str(_) => Ty::str(),
                    ast::Lit::Bool(_) => Ty::bool(),
                };
                if !self.unify(&ty, &lit_ty) {
                    self.err(
                        p.span.clone(),
                        format!("this pattern does not match a value of type `{ty}`"),
                    );
                }
                hir::Pat::Lit(l.clone())
            }
            P::Variant { path, args } => self.variant_pattern(p, path, args, &ty),
            P::NegLit(l) => {
                let lit_ty = match l {
                    ast::Lit::Float(_) => self.fresh(true),
                    _ => self.fresh(false),
                };
                if !self.unify(&ty, &lit_ty) {
                    self.err(
                        p.span.clone(),
                        format!("this pattern does not match a value of type `{ty}`"),
                    );
                }
                match l {
                    ast::Lit::Int(n) => hir::Pat::NegInt(*n),
                    ast::Lit::Float(x) => hir::Pat::Lit(ast::Lit::Float(-x)),
                    other => hir::Pat::Lit(other.clone()),
                }
            }
            P::Or(alts) => {
                let alts: Vec<hir::Pat> = alts.iter().map(|a| self.pattern(a, &ty)).collect();
                if alts.iter().any(Self::binds) {
                    self.err(
                        p.span.clone(),
                        "the alternatives of `|` cannot bind names; write a `case` for each one, or test the value with `if`",
                    );
                }
                hir::Pat::Or(alts)
            }
            P::List {
                before,
                rest,
                after,
            } => {
                let elem = match &ty {
                    Ty::Vec(t) => (**t).clone(),
                    Ty::Unknown => Ty::Unknown,
                    other => {
                        self.err(
                            p.span.clone(),
                            format!("a list pattern cannot match `{other}`"),
                        );
                        Ty::Unknown
                    }
                };
                let before = before.iter().map(|a| self.pattern(a, &elem)).collect();
                let rest_ty = Ty::Vec(Box::new(elem.clone()));
                let rest = rest.as_ref().map(|r| Box::new(self.pattern(r, &rest_ty)));
                let after = after.iter().map(|a| self.pattern(a, &elem)).collect();
                hir::Pat::List {
                    before,
                    rest,
                    after,
                }
            }
            P::Struct { path, fields } => self.struct_pattern(p, path, fields, &ty),
        }
    }

    /// Whether a pattern binds a name.
    fn binds(p: &hir::Pat) -> bool {
        match p {
            hir::Pat::Bind(_) => true,
            hir::Pat::Wild | hir::Pat::Lit(_) | hir::Pat::NegInt(_) => false,
            hir::Pat::Tuple(items) | hir::Pat::Or(items) => items.iter().any(Self::binds),
            hir::Pat::Variant { args, .. } => args.iter().any(Self::binds),
            hir::Pat::List {
                before,
                rest,
                after,
            } => {
                before.iter().any(Self::binds)
                    || rest.as_deref().is_some_and(Self::binds)
                    || after.iter().any(Self::binds)
            }
            hir::Pat::Struct { fields, .. } => fields.iter().any(|(_, f)| Self::binds(f)),
        }
    }

    /// `Point(x: a, y: 0)`: some of the fields of a `type`, each with its own pattern.
    fn struct_pattern(
        &mut self,
        p: &ast::Pattern,
        path: &[ast::Ident],
        fields: &[(ast::Ident, ast::Pattern)],
        ty: &Ty,
    ) -> hir::Pat {
        // `Shape.Rect(w: a)`: a variant, by the names of its values.
        if path.len() == 2 {
            let enum_name = match ty {
                Ty::Enum(k) => Some(k.clone()),
                _ => None,
            };
            let labels = enum_name
                .as_deref()
                .map(|k| self.labels_of(k, &path[1].node))
                .unwrap_or_default();
            if !labels.is_empty() {
                let mut args: Vec<ast::Pattern> = labels
                    .iter()
                    .map(|_| ast::Pattern {
                        node: ast::PatKind::Wild,
                        span: p.span.clone(),
                    })
                    .collect();
                for (field, sub) in fields {
                    match labels.iter().position(|l| *l == field.node) {
                        Some(i) => args[i] = sub.clone(),
                        None => {
                            let hint = closest(&field.node, labels.iter().map(String::as_str))
                                .map(str::to_string);
                            self.err_hint(
                                field.span.clone(),
                                format!(
                                    "`{}.{}` has no value named `{}`",
                                    path[0].node, path[1].node, field.node
                                ),
                                hint.as_deref(),
                            );
                        }
                    }
                }
                return self.variant_pattern(p, path, &args, ty);
            }
        }
        let name = path
            .iter()
            .map(|i| i.node.as_str())
            .collect::<Vec<_>>()
            .join(".");
        // A value of a generic `type` is an instance (`Box<Int>`); the pattern names the base.
        let key = match ty {
            Ty::Struct(k)
                if *k == name || self.instance_args.get(k).is_some_and(|(b, _)| *b == name) =>
            {
                Some(k.clone())
            }
            Ty::Unknown if self.struct_fields.contains_key(&name) => Some(name.clone()),
            _ => None,
        };
        let Some(key) = key else {
            let message = if self.struct_fields.contains_key(&name)
                || self.generic_structs.contains_key(&name)
            {
                format!("this pattern is a `{name}` but the value is `{ty}`")
            } else {
                format!("`{name}` is not a type; a pattern with `field: pattern` names a `type`")
            };
            self.err(p.span.clone(), message);
            return hir::Pat::Wild;
        };
        let declared = self.struct_fields.get(&key).cloned().unwrap_or_default();
        let mut out: Vec<(String, hir::Pat)> = Vec::new();
        for (field, sub) in fields {
            let Some((_, field_ty)) = declared.iter().find(|(n, _)| *n == field.node) else {
                let hint = closest(&field.node, declared.iter().map(|(n, _)| n.as_str()))
                    .map(str::to_string);
                self.err_hint(
                    field.span.clone(),
                    format!("no field `{}` on type `{name}`", field.node),
                    hint.as_deref(),
                );
                continue;
            };
            if out.iter().any(|(n, _)| *n == field.node) {
                self.err(
                    field.span.clone(),
                    format!("the field `{}` is in this pattern twice", field.node),
                );
                continue;
            }
            let field_ty = field_ty.clone();
            out.push((field.node.clone(), self.pattern(sub, &field_ty)));
        }
        hir::Pat::Struct {
            name: key,
            fields: out,
        }
    }

    fn variant_pattern(
        &mut self,
        p: &ast::Pattern,
        path: &[ast::Ident],
        args: &[ast::Pattern],
        ty: &Ty,
    ) -> hir::Pat {
        let bad = |this: &mut Self, msg: String| {
            this.err(p.span.clone(), msg);
            hir::Pat::Wild
        };
        let (enum_name, variant, field_tys) = match path {
            [one] if one.node == "Some" => {
                let payload = match ty {
                    Ty::Option(t) => Some((**t).clone()),
                    Ty::Unknown => Some(Ty::Unknown),
                    _ => None,
                };
                let Some(payload) = payload else {
                    return bad(
                        self,
                        format!("`Some` patterns need an `Option`, found `{ty}`"),
                    );
                };
                (
                    Some("Option".to_string()),
                    "Some".to_string(),
                    vec![payload],
                )
            }
            [one] if matches!(one.node.as_str(), "Ok" | "Err") => {
                let payload = match ty {
                    Ty::Result(o, e) => Some(if one.node == "Ok" {
                        (**o).clone()
                    } else {
                        (**e).clone()
                    }),
                    Ty::Unknown => Some(Ty::Unknown),
                    _ => None,
                };
                let Some(payload) = payload else {
                    return bad(
                        self,
                        format!("`{}` patterns need a `Result`, found `{ty}`", one.node),
                    );
                };
                (None, one.node.clone(), vec![payload])
            }
            [en, v] if self.generic_enums.contains_key(&en.node) => {
                let key = match &ty {
                    Ty::Enum(k)
                        if self
                            .instance_args
                            .get(k)
                            .is_some_and(|(b, _)| *b == en.node) =>
                    {
                        k.clone()
                    }
                    _ => {
                        return bad(
                            self,
                            format!(
                                "pattern of type `{}` cannot match a value of type `{ty}`",
                                en.node
                            ),
                        );
                    }
                };
                let Some(fields) = self.enums[&key]
                    .iter()
                    .find(|(n, _)| *n == v.node)
                    .map(|(_, f)| f.clone())
                else {
                    return bad(
                        self,
                        format!("enum `{}` has no variant `{}`", en.node, v.node),
                    );
                };
                (Some(key), v.node.clone(), fields)
            }
            [en, v] if self.enums.contains_key(&en.node) => {
                let enum_ty = Ty::Enum(en.node.clone());
                if !ty.accepts(&enum_ty) {
                    return bad(
                        self,
                        format!(
                            "pattern of type `{}` cannot match a value of type `{ty}`",
                            en.node
                        ),
                    );
                }
                let Some(fields) = self.enums[&en.node]
                    .iter()
                    .find(|(n, _)| *n == v.node)
                    .map(|(_, f)| f.clone())
                else {
                    return bad(
                        self,
                        format!("enum `{}` has no variant `{}`", en.node, v.node),
                    );
                };
                (Some(en.node.clone()), v.node.clone(), fields)
            }
            _ => {
                let name = path
                    .iter()
                    .map(|i| i.node.as_str())
                    .collect::<Vec<_>>()
                    .join(".");
                return bad(self, format!("`{name}` is not a variant of a known enum"));
            }
        };
        if field_tys.len() != args.len() {
            self.err(
                p.span.clone(),
                format!(
                    "`{variant}` has {} value(s), the pattern has {}",
                    field_tys.len(),
                    args.len()
                ),
            );
        }
        let args = args
            .iter()
            .enumerate()
            .map(|(i, a)| self.pattern(a, field_tys.get(i).unwrap_or(&Ty::Unknown)))
            .collect();
        hir::Pat::Variant {
            enum_name,
            variant,
            args,
        }
    }

    /// Reports a `match` that can fall through. An arm with a guard may not be taken, so it does
    /// not count.
    fn check_exhaustive(&mut self, sty: &Ty, arms: &[hir::Arm], span: &Span) {
        let rows: Vec<Row> = arms
            .iter()
            .filter(|a| a.guard.is_none())
            .map(|a| vec![Some(&a.pat)])
            .collect();
        if self.exhaustive(&rows, std::slice::from_ref(sty)) {
            return;
        }
        let missing = match self.constructors_of(sty) {
            Some(ctors)
                if ctors
                    .iter()
                    .all(|(en, _, _)| !matches!(en.as_deref(), Some("(tuple)" | "(struct)"))) =>
            {
                let names: Vec<String> = ctors
                    .iter()
                    .filter(|(en, v, fields)| {
                        let sub = self.specialize(&rows, en.as_deref(), v, fields.len());
                        !self.exhaustive(&sub, fields)
                    })
                    .map(|(en, v, _)| match en.as_deref() {
                        Some("Option") | None => format!("`{v}`"),
                        Some(name) => format!("`{name}.{v}`"),
                    })
                    .collect();
                format!(": missing {}", names.join(", "))
            }
            _ if arms.iter().any(|a| a.guard.is_some()) => {
                ": an arm with `if` may not be taken, so add a `_` arm".to_string()
            }
            _ => ": add a `_` arm".to_string(),
        };
        if !matches!(sty, Ty::Unknown) {
            self.err(span.clone(), format!("non-exhaustive `match`{missing}"));
        }
    }

    /// For each arm, whether the arms before it (leaving out the ones with a guard) already take
    /// every value it could take.
    fn unreachable_arms(&self, sty: &Ty, arms: &[hir::Arm]) -> Vec<bool> {
        let mut rows: Vec<Row> = Vec::new();
        let mut out = Vec::new();
        for arm in arms {
            let row = [Some(&arm.pat)];
            out.push(!rows.is_empty() && !self.useful(&rows, &row, std::slice::from_ref(sty)));
            if arm.guard.is_none() {
                rows.push(vec![Some(&arm.pat)]);
            }
        }
        out
    }

    /// The constructors a value of `ty` can have, when `match` has to cover each of them.
    fn constructors_of(&self, ty: &Ty) -> Option<Vec<Constructor>> {
        match self.resolve(ty) {
            Ty::Enum(name) => self.enums.get(&name).map(|vs| {
                vs.iter()
                    .map(|(v, f)| (Some(name.clone()), v.clone(), f.clone()))
                    .collect()
            }),
            Ty::Result(o, e) => Some(vec![
                (None, "Ok".to_string(), vec![*o]),
                (None, "Err".to_string(), vec![*e]),
            ]),
            Ty::Tuple(parts) => Some(vec![(
                Some("(tuple)".to_string()),
                "(tuple)".to_string(),
                parts,
            )]),
            Ty::Struct(name) => self.struct_fields.get(&name).map(|fields| {
                vec![(
                    Some("(struct)".to_string()),
                    name.clone(),
                    fields.iter().map(|(_, t)| t.clone()).collect(),
                )]
            }),
            Ty::Option(t) => Some(vec![
                (Some("Option".to_string()), "Some".to_string(), vec![*t]),
                (Some("Option".to_string()), "None".to_string(), vec![]),
            ]),
            _ => None,
        }
    }

    /// The constructor a pattern stands for: its enum (or the marker of a tuple or a `type`) and
    /// its variant.
    fn ctor_of_pat(p: &hir::Pat) -> Option<(Option<String>, String)> {
        match p {
            hir::Pat::Variant {
                enum_name, variant, ..
            } => Some((enum_name.clone(), variant.clone())),
            hir::Pat::Tuple(_) => Some((Some("(tuple)".into()), "(tuple)".into())),
            hir::Pat::Struct { name, .. } => Some((Some("(struct)".into()), name.clone())),
            _ => None,
        }
    }

    /// The patterns of the parts of a constructor pattern, in order (a `type`'s fields in the
    /// order they were declared; the ones the pattern leaves out match anything).
    fn parts_of_pat<'p>(&self, p: &'p hir::Pat) -> Vec<Option<&'p hir::Pat>> {
        match p {
            hir::Pat::Variant { args, .. } | hir::Pat::Tuple(args) => {
                args.iter().map(Some).collect()
            }
            hir::Pat::Struct { name, fields } => self
                .struct_fields
                .get(name)
                .map(|declared| {
                    declared
                        .iter()
                        .map(|(n, _)| fields.iter().find(|(f, _)| f == n).map(|(_, p)| p))
                        .collect()
                })
                .unwrap_or_default(),
            _ => Vec::new(),
        }
    }

    /// Rows whose first column can match `variant`, with that column replaced by its parts.
    fn specialize<'p>(
        &self,
        rows: &[Row<'p>],
        enum_name: Option<&str>,
        variant: &str,
        arity: usize,
    ) -> Vec<Row<'p>> {
        let mut out = Vec::new();
        for row in expand_or(rows) {
            let rest = &row[1..];
            match row[0] {
                None | Some(hir::Pat::Wild | hir::Pat::Bind(_)) => {
                    let mut r = vec![None; arity];
                    r.extend_from_slice(rest);
                    out.push(r);
                }
                Some(p) => {
                    let Some((en, v)) = Self::ctor_of_pat(p) else {
                        continue;
                    };
                    if v == variant && en.as_deref() == enum_name {
                        let mut r = self.parts_of_pat(p);
                        r.resize(arity, None);
                        r.extend_from_slice(rest);
                        out.push(r);
                    }
                }
            }
        }
        out
    }

    /// Rows whose first column can match a list of exactly `n` items, with that column replaced by
    /// the `n` items.
    fn list_rows<'p>(rows: &[Row<'p>], n: usize) -> Vec<Row<'p>> {
        let mut out = Vec::new();
        for row in expand_or(rows) {
            let rest = &row[1..];
            match row[0] {
                None | Some(hir::Pat::Wild | hir::Pat::Bind(_)) => {
                    let mut r = vec![None; n];
                    r.extend_from_slice(rest);
                    out.push(r);
                }
                Some(hir::Pat::List {
                    before,
                    rest: gap,
                    after,
                }) => {
                    if let Some(mut r) = list_items(before, gap.is_some(), after, n) {
                        r.extend_from_slice(rest);
                        out.push(r);
                    }
                }
                Some(_) => {}
            }
        }
        out
    }

    /// Whether every value of `tys` matches some row.
    fn exhaustive(&self, rows: &[Row], tys: &[Ty]) -> bool {
        !self.useful(rows, &vec![None; tys.len()], tys)
    }

    /// Whether some value matches `q` and none of `rows`. With `q` made of wildcards, that is the
    /// question "is something left over?"; with the pattern of an arm, "can this arm ever be taken?".
    fn useful<'p>(&self, rows: &[Row<'p>], q: &[Option<&'p hir::Pat>], tys: &[Ty]) -> bool {
        let Some((first_ty, rest_tys)) = tys.split_first() else {
            return rows.is_empty();
        };
        // Nothing left to rule a value out. Without this, the constructors of a type that holds
        // itself (`Add(Expr, Expr)`) would be opened one level after another, without end.
        if rows.is_empty() {
            return true;
        }
        let rows = expand_or(rows);
        let (q0, q_rest) = (q[0], &q[1..]);
        if let Some(hir::Pat::Or(alts)) = q0 {
            return alts.iter().any(|alt| {
                let mut row = vec![Some(alt)];
                row.extend_from_slice(q_rest);
                self.useful(&rows, &row, tys)
            });
        }
        let first_ty = self.resolve(first_ty);
        let with_rest = |mut parts: Vec<Option<&'p hir::Pat>>| {
            parts.extend_from_slice(q_rest);
            parts
        };
        let types_then_rest = |mut parts: Vec<Ty>| {
            parts.extend_from_slice(rest_tys);
            parts
        };
        match q0 {
            None | Some(hir::Pat::Wild | hir::Pat::Bind(_)) => {
                // No row looks at the first value (all of them take anything): the rest decides.
                if rows
                    .iter()
                    .all(|r| matches!(r[0], None | Some(hir::Pat::Wild | hir::Pat::Bind(_))))
                {
                    let sub: Vec<Row> = rows.iter().map(|r| r[1..].to_vec()).collect();
                    return self.useful(&sub, q_rest, rest_tys);
                }
                if let Some(ctors) = self.constructors_of(&first_ty) {
                    return ctors.iter().any(|(en, v, fields)| {
                        let sub = self.specialize(&rows, en.as_deref(), v, fields.len());
                        self.useful(
                            &sub,
                            &with_rest(vec![None; fields.len()]),
                            &types_then_rest(fields.clone()),
                        )
                    });
                }
                if matches!(first_ty, Ty::Prim(Prim::Bool)) {
                    return [true, false].iter().any(|b| {
                        let sub = Self::literal_rows(&rows, &hir::Pat::Lit(ast::Lit::Bool(*b)));
                        self.useful(&sub, q_rest, rest_tys)
                    });
                }
                if let Ty::Vec(item) = &first_ty {
                    let longest = rows.iter().map(|r| list_min_len(r[0])).max().unwrap_or(0);
                    return (0..=longest + 1).any(|n| {
                        let sub = Self::list_rows(&rows, n);
                        self.useful(
                            &sub,
                            &with_rest(vec![None; n]),
                            &types_then_rest(vec![(**item).clone(); n]),
                        )
                    });
                }
                // Numbers, texts and unknown types: only a catch-all covers every value.
                let sub: Vec<Row> = rows
                    .iter()
                    .filter(|r| matches!(r[0], None | Some(hir::Pat::Wild | hir::Pat::Bind(_))))
                    .map(|r| r[1..].to_vec())
                    .collect();
                self.useful(&sub, q_rest, rest_tys)
            }
            Some(lit @ (hir::Pat::Lit(_) | hir::Pat::NegInt(_))) => {
                let sub = Self::literal_rows(&rows, lit);
                self.useful(&sub, q_rest, rest_tys)
            }
            Some(hir::Pat::List {
                before,
                rest,
                after,
            }) => {
                let min = before.len() + after.len();
                let longest = rows
                    .iter()
                    .map(|r| list_min_len(r[0]))
                    .max()
                    .unwrap_or(0)
                    .max(min);
                let lengths: Vec<usize> = if rest.is_some() {
                    (min..=longest + 1).collect()
                } else {
                    vec![min]
                };
                let item = match &first_ty {
                    Ty::Vec(t) => (**t).clone(),
                    _ => Ty::Unknown,
                };
                lengths.into_iter().any(|n| {
                    let sub = Self::list_rows(&rows, n);
                    let items = list_items(before, rest.is_some(), after, n).unwrap_or_default();
                    self.useful(
                        &sub,
                        &with_rest(items),
                        &types_then_rest(vec![item.clone(); n]),
                    )
                })
            }
            Some(p) => {
                let Some((en, v)) = Self::ctor_of_pat(p) else {
                    return true;
                };
                let Some((_, _, fields)) = self
                    .constructors_of(&first_ty)
                    .and_then(|cs| cs.into_iter().find(|(e, n, _)| *e == en && *n == v))
                else {
                    // A pattern of another type: that is reported where it is checked.
                    return true;
                };
                let sub = self.specialize(&rows, en.as_deref(), &v, fields.len());
                let mut parts = self.parts_of_pat(p);
                parts.resize(fields.len(), None);
                self.useful(&sub, &with_rest(parts), &types_then_rest(fields))
            }
        }
    }

    /// Rows whose first column matches the literal `lit` (or anything), without that column.
    fn literal_rows<'p>(rows: &[Row<'p>], lit: &hir::Pat) -> Vec<Row<'p>> {
        rows.iter()
            .filter(|r| match r[0] {
                None | Some(hir::Pat::Wild | hir::Pat::Bind(_)) => true,
                Some(p) => p == lit,
            })
            .map(|r| r[1..].to_vec())
            .collect()
    }

    /// `image.load` is sugar for `std.image.load` when no local binding shadows `image`
    /// (RFC 0032). The parser reads such a name as a field access on a one-segment path; this
    /// turns it back into a path the importer can resolve, keeping the full path in HIR.
    fn short_module_field(&self, base: &ast::Expr, name: &ast::Ident) -> Option<Vec<ast::Ident>> {
        let ast::ExprKind::Path(p) = &base.node else {
            return None;
        };
        if p.len() != 1 {
            return None;
        }
        let first = &p[0].node;
        if self.lookup_local(first).is_some()
            || self.globals.contains_key(first)
            || self.fn_sigs.contains_key(first)
            || self.generic_fns.contains_key(first)
            || self.imports.contains_key(first)
            || self.struct_fields.contains_key(first)
            || self.enums.contains_key(first)
            || self.traits.contains_key(first)
            || self.aliases.contains_key(first)
        {
            return None;
        }
        if !stdlib::is_module(&format!("std::{first}")) {
            return None;
        }
        Some(vec![p[0].clone(), name.clone()])
    }

    /// `random.Generator.new` is sugar for `std.random.Generator.new` when no local binding
    /// shadows `random` and the full path names a stdlib function (#752).
    fn short_module_chain(&self, e: &ast::ExprKind) -> Option<Vec<ast::Ident>> {
        let mut rev: Vec<ast::Ident> = Vec::new();
        let mut cur = e;
        loop {
            match cur {
                ast::ExprKind::Field { base, name } => {
                    rev.push(name.clone());
                    cur = &base.node;
                }
                ast::ExprKind::Path(p) if p.len() == 1 => {
                    rev.push(p[0].clone());
                    break;
                }
                _ => return None,
            }
        }
        if rev.len() < 3 || rev.len() > 5 {
            return None;
        }
        rev.reverse();
        let first = &rev[0].node;
        if self.lookup_local(first).is_some()
            || self.globals.contains_key(first)
            || self.fn_sigs.contains_key(first)
            || self.generic_fns.contains_key(first)
            || self.imports.contains_key(first)
            || self.struct_fields.contains_key(first)
            || self.enums.contains_key(first)
            || self.traits.contains_key(first)
            || self.aliases.contains_key(first)
        {
            return None;
        }
        if !telvax_ast::is_std_module(first) {
            return None;
        }
        let joined = format!(
            "std::{}",
            rev.iter()
                .map(|i| i.node.as_str())
                .collect::<Vec<_>>()
                .join("::")
        );
        stdlib::function(&joined).is_some().then_some(rev)
    }

    fn path(&mut self, p: &[ast::Ident], expected: Option<&Ty>, span: &Span) -> hir::Expr {
        let mut names: Vec<String> = p.iter().map(|i| i.node.clone()).collect();
        // `Self::new` inside an `impl` is `Type::new`.
        if names.len() == 2
            && names[0] == "Self"
            && let Some(t) = &self.impl_ty
        {
            names[0] = t.clone();
        }
        let first = names[0].as_str();
        if names.len() == 1 {
            if let Some((id, ty)) = self.lookup_local(first) {
                return Self::mk(hir::ExprKind::Local(id), ty, span);
            }
            if let Some(ty) = self.globals.get(first) {
                return Self::mk(hir::ExprKind::Global(first.to_string()), ty.clone(), span);
            }
            if let Some((params, ret)) = self.fn_sigs.get(first) {
                let ty = Ty::Fn(params.clone(), Box::new(ret.clone()));
                if let Some(Ty::Fn(want_p, want_r)) = expected {
                    self.current_span = Some(span.clone());
                    self.unify(&Ty::Fn(want_p.clone(), want_r.clone()), &ty);
                }
                return Self::mk(hir::ExprKind::Fn(first.to_string()), ty, span);
            }
            if self.generic_fns.contains_key(first) {
                self.err(
                    span.clone(),
                    format!("the generic function `{first}` has to be called, it cannot be used as a value"),
                );
                return Self::mk(hir::ExprKind::Error, Ty::Unknown, span);
            }
            if self.struct_fields.contains_key(first) {
                self.err(
                    span.clone(),
                    format!("`{first}` is a type, not a value; construct it with `{first}(field: value)`"),
                );
                return Self::mk(hir::ExprKind::Error, Ty::Unknown, span);
            }
        }
        if matches!(first, "Ok" | "Err") && names.len() == 1 {
            return Self::mk(hir::ExprKind::Extern(names.into()), Ty::Unknown, span);
        }
        if names.len() == 2 {
            let is_variant = self
                .enums
                .get(first)
                .is_some_and(|vs| vs.iter().any(|(v, _)| *v == names[1]));
            let full = format!("{first}::{}", names[1]);
            if !is_variant && let Some((params, ret)) = self.fn_sigs.get(&full) {
                let ty = Ty::Fn(params.clone(), Box::new(ret.clone()));
                return Self::mk(hir::ExprKind::Fn(full), ty, span);
            }
            if self.enums.contains_key(first) {
                return self.enum_ctor(first, &p[1], &[], span);
            }
            if self.generic_enums.contains_key(first) {
                let key = self.generic_enum_instance(first, &p[1], &[], expected, span);
                return self.enum_ctor(&key, &p[1], &[], span);
            }
        }
        let resolved = if first == "std" {
            Some(names.clone())
        } else if let Some(base) = self.imports.get(first) {
            // Explicit imports win over the automatic short-name prelude (RFC 0039).
            let mut full = base.clone();
            full.extend(names[1..].iter().cloned());
            Some(full)
        } else if names.len() == 1
            && let Some(full) = prelude(first)
        {
            Some(full)
        } else if names.len() >= 2 && telvax_ast::is_std_module(first) {
            // `image.load` is sugar for `std.image.load` (RFC 0032). A local binding with the
            // module's name wins; that case is turned into a field access before we get here.
            let mut full = vec!["std".to_string(), first.to_string()];
            full.extend(names[1..].iter().cloned());
            Some(full)
        } else {
            None
        };
        if let Some(full) = resolved {
            if full[0] == "std" && !self.std_in_edition(&full, span) {
                return Self::mk(hir::ExprKind::Error, Ty::Unknown, span);
            }
            if full[0] == "std" {
                let joined = full.join("::");
                if stdlib::function(&joined).is_none() {
                    let what = if stdlib::is_type(&joined) || stdlib::is_module(&joined) {
                        format!("`{}` is not a value", names.join("."))
                    } else {
                        format!(
                            "cannot find `{}` in the standard library",
                            joined.replace("::", ".")
                        )
                    };
                    self.err(span.clone(), what);
                    return Self::mk(hir::ExprKind::Error, Ty::Unknown, span);
                }
            }
            return Self::mk(hir::ExprKind::Extern(full.into()), Ty::Unknown, span);
        }
        let hint = if names.len() == 1 {
            let mut known: Vec<&str> = self
                .scopes
                .iter()
                .flat_map(|s| s.keys().map(String::as_str))
                .collect();
            known.extend(self.globals.keys().map(String::as_str));
            known.extend(self.fn_sigs.keys().map(String::as_str));
            // Spellings from other languages for the constants Telvax writes with a capital.
            let constant = match first {
                "true" => Some("True"),
                "false" => Some("False"),
                "none" | "null" | "nil" | "nothing" => Some("None"),
                _ => None,
            };
            constant
                .map(str::to_string)
                .or_else(|| closest(first, known).map(str::to_string))
        } else {
            None
        };
        self.err_hint(
            span.clone(),
            format!("cannot find `{}` in this scope", names.join(".")),
            hint.as_deref(),
        );
        Self::mk(hir::ExprKind::Error, Ty::Unknown, span)
    }

    /// Reports a method that the runtime does not have on a built-in type.
    fn no_method(&mut self, name: &ast::Ident, ty: &str, methods: &[&str]) -> Ty {
        let hint = closest(&name.node, methods.iter().copied()).map(str::to_string);
        self.err_hint(
            name.span.clone(),
            format!("no method `{}` on type `{ty}`", name.node),
            hint.as_deref(),
        );
        Ty::Unknown
    }

    fn field_ty(&mut self, base: &hir::Expr, name: &ast::Ident) -> Ty {
        let n = name.node.as_str();
        // Methods declared by a trait are called, not read.
        if self.trait_method(&base.ty, n).is_some() {
            return Ty::Unknown;
        }
        if let Ty::Trait(t) = self.resolve(&base.ty) {
            self.err(
                name.span.clone(),
                format!("the trait `{t}` has no method `{n}`"),
            );
            return Ty::Unknown;
        }
        // Methods of the user's own types are called, not read.
        if self.method_of(&base.ty, n).is_some() {
            return Ty::Unknown;
        }
        if self.generic_method_owner(&base.ty, n).is_some() {
            return Ty::Unknown;
        }
        // Methods that `call` turns into std functions are not looked up here.
        if method_module(&self.resolve(&base.ty), n).is_some() {
            return Ty::Unknown;
        }
        // `pair.0`, `pair.1`: the parts of a tuple.
        if let Ty::Tuple(parts) = self.resolve(&base.ty) {
            return match n.parse::<usize>().ok().and_then(|i| parts.get(i)) {
                Some(t) => t.clone(),
                None => {
                    let ty = base.ty.clone();
                    self.err(
                        name.span.clone(),
                        format!("`{ty}` has no part `{n}` (parts are numbered from 0)"),
                    );
                    Ty::Unknown
                }
            };
        }
        let resolved = self.resolve(&base.ty);
        match &resolved {
            Ty::Struct(s) => {
                let found = self
                    .struct_fields
                    .get(s)
                    .and_then(|f| f.iter().find(|(fname, _)| fname == n));
                match found {
                    Some((_, ty)) => ty.clone(),
                    None => {
                        let ty = base.ty.clone();
                        let hint = self.struct_fields.get(s).and_then(|f| {
                            closest(n, f.iter().map(|(name, _)| name.as_str())).map(str::to_string)
                        });
                        if self.structural_records.contains_key(s.as_str()) {
                            let fields = self
                                .struct_fields
                                .get(s.as_str())
                                .map(|f| {
                                    f.iter()
                                        .map(|(n, t)| format!("{n}: {t}"))
                                        .collect::<Vec<_>>()
                                        .join(", ")
                                })
                                .unwrap_or_default();
                            self.err_hint(
                                name.span.clone(),
                                format!(
                                    "E-RECORD-FIELD: field `{n}` not found on structural record `{s}({fields})`"
                                ),
                                hint.as_deref(),
                            );
                        } else {
                            self.err_hint(
                                name.span.clone(),
                                format!("no field `{n}` on type `{ty}`"),
                                hint.as_deref(),
                            );
                        }
                        Ty::Unknown
                    }
                }
            }
            Ty::Prim(p) if p.is_text() => match n {
                "is_empty" => Ty::Fn(vec![], Box::new(Ty::bool())),
                "len" => Ty::Fn(vec![], Box::new(Ty::Prim(Prim::U64))),
                "trim" | "trim_start" | "trim_end" | "to_lowercase" | "to_uppercase"
                | "to_title" => Ty::Fn(vec![], Box::new(Ty::str())),
                "is_digit" | "is_alpha" | "is_upper" => Ty::Fn(vec![], Box::new(Ty::bool())),
                "strip_prefix" | "strip_suffix" => {
                    Ty::Fn(vec![Ty::str()], Box::new(Ty::Option(Box::new(Ty::str()))))
                }
                "split_once" => Ty::Fn(
                    vec![Ty::str()],
                    Box::new(Ty::Option(Box::new(Ty::Tuple(vec![Ty::str(), Ty::str()])))),
                ),
                "rsplit" => Ty::Fn(vec![Ty::str()], Box::new(Ty::Vec(Box::new(Ty::str())))),
                "pad_left" | "pad_right" => {
                    let n = self.fresh(false);
                    Ty::Fn(vec![n, Ty::str()], Box::new(Ty::str()))
                }
                "count" => Ty::Fn(vec![Ty::str()], Box::new(Ty::Prim(Prim::U64))),
                "contains" | "starts_with" | "ends_with" => {
                    Ty::Fn(vec![Ty::str()], Box::new(Ty::bool()))
                }
                "replace" => Ty::Fn(vec![Ty::str(), Ty::str()], Box::new(Ty::str())),
                "split" => Ty::Fn(vec![Ty::str()], Box::new(Ty::Vec(Box::new(Ty::str())))),
                "find" => Ty::Fn(
                    vec![Ty::str()],
                    Box::new(Ty::Option(Box::new(Ty::Prim(Prim::U64)))),
                ),
                "to_int" => Ty::Fn(vec![], Box::new(Ty::Option(Box::new(Ty::Prim(Prim::I64))))),
                "to_float" => Ty::Fn(vec![], Box::new(Ty::Option(Box::new(Ty::Prim(Prim::F64))))),
                "chars" | "lines" => Ty::Fn(vec![], Box::new(Ty::Vec(Box::new(Ty::str())))),
                _ => {
                    let all = stdlib::builtin_method_names(&Ty::str());
                    self.no_method(name, "Text", &all)
                }
            },
            Ty::Vec(elem) => match n {
                "is_empty" => Ty::Fn(vec![], Box::new(Ty::bool())),
                "len" => Ty::Fn(vec![], Box::new(Ty::Prim(Prim::U64))),
                "push" => Ty::Fn(vec![(**elem).clone()], Box::new(Ty::Unit)),
                "contains" => Ty::Fn(vec![(**elem).clone()], Box::new(Ty::bool())),
                "first" | "last" | "pop" => Ty::Fn(vec![], Box::new(Ty::Option(elem.clone()))),
                "get" => {
                    let index = self.fresh(false);
                    Ty::Fn(vec![index], Box::new(Ty::Option(elem.clone())))
                }
                "sort" | "reverse" => Ty::Fn(vec![], Box::new(Ty::Unit)),
                _ => {
                    let shown = base.ty.to_string();
                    let all = stdlib::builtin_method_names(&base.ty);
                    self.no_method(name, &shown, &all)
                }
            },
            Ty::Option(inner) => match n {
                "is_some" | "is_none" => Ty::Fn(vec![], Box::new(Ty::bool())),
                "unwrap" => Ty::Fn(vec![], inner.clone()),
                "unwrap_or" => Ty::Fn(vec![(**inner).clone()], inner.clone()),
                _ => {
                    let shown = base.ty.to_string();
                    let all = stdlib::builtin_method_names(&base.ty);
                    self.no_method(name, &shown, &all)
                }
            },
            Ty::Result(..) => {
                let shown = base.ty.to_string();
                let all = stdlib::builtin_method_names(&base.ty);
                self.no_method(name, &shown, &all)
            }
            Ty::Set(_) => {
                let shown = base.ty.to_string();
                let all = stdlib::builtin_method_names(&base.ty);
                self.no_method(name, &shown, &all)
            }
            Ty::Map(k, v) => match n {
                "insert" => Ty::Fn(vec![(**k).clone(), (**v).clone()], Box::new(Ty::Unit)),
                "get" | "remove" => Ty::Fn(vec![(**k).clone()], Box::new(Ty::Option(v.clone()))),
                "contains_key" => Ty::Fn(vec![(**k).clone()], Box::new(Ty::bool())),
                "len" => Ty::Fn(vec![], Box::new(Ty::Prim(Prim::U64))),
                "is_empty" => Ty::Fn(vec![], Box::new(Ty::bool())),
                "keys" => Ty::Fn(vec![], Box::new(Ty::Vec(k.clone()))),
                "entries" => Ty::Fn(
                    vec![],
                    Box::new(Ty::Vec(Box::new(Ty::Tuple(vec![
                        (**k).clone(),
                        (**v).clone(),
                    ])))),
                ),
                "values" => Ty::Fn(vec![], Box::new(Ty::Vec(v.clone()))),
                _ => {
                    let shown = base.ty.to_string();
                    let all = stdlib::builtin_method_names(&base.ty);
                    self.no_method(name, &shown, &all)
                }
            },
            Ty::Table(s) => match n {
                // A method call: `call` turns it into `std::table::sql(table, ..)`.
                "sql" | "filter" | "head" | "tail" | "sort_by" | "sort_by_desc" | "concat"
                | "split" | "select" | "group_by" | "to_rows" | "dropna" | "sample"
                | "with_column" | "left_join" | "inner_join" | "right_join" | "pivot" | "melt"
                | "rolling" | "rolling_by" | "resample" | "resample_in_zone" | "shift" | "diff"
                | "cum_sum" | "rank" | "map" | "take" | "collect" => Ty::Unknown,
                "is_empty" => Ty::Fn(vec![], Box::new(Ty::bool())),
                "len" => Ty::Fn(vec![], Box::new(Ty::Prim(Prim::U64))),
                _ => {
                    let column = self
                        .struct_fields
                        .get(s)
                        .and_then(|f| f.iter().find(|(fname, _)| fname == n))
                        .map(|(_, t)| t.clone());
                    match column {
                        // Numeric columns are tensors that share the table's Arrow buffer.
                        Some(Ty::Prim(p)) if p.is_numeric() => Ty::Tensor {
                            elem: Box::new(Ty::Prim(p)),
                            shape: vec![Dim::Named("N".into())],
                        },
                        Some(Ty::Prim(p)) => Ty::Vec(Box::new(Ty::Prim(p))),
                        // A column with empty values is a list of `T?`.
                        Some(opt @ Ty::Option(_)) => Ty::Vec(Box::new(opt)),
                        Some(other) => other,
                        None => {
                            let ty = base.ty.clone();
                            self.err(name.span.clone(), format!("no column `{n}` on type `{ty}`"));
                            Ty::Unknown
                        }
                    }
                }
            },
            // An enum has the methods it declares (found above), and no others.
            Ty::Enum(owner_name) => {
                let own: Vec<String> = self
                    .methods
                    .iter()
                    .filter(|(_, owner)| *owner == owner_name)
                    .filter_map(|(full, _)| full.rsplit("::").next().map(str::to_string))
                    .collect();
                let own: Vec<&str> = own.iter().map(String::as_str).collect();
                let shown = owner_name.clone();
                self.no_method(name, &shown, &own)
            }
            // Numbers and booleans have no methods of their own.
            Ty::Prim(_) | Ty::IntVar(_) | Ty::FloatVar(_) => {
                let shown = self.resolve(&base.ty).to_string();
                self.no_method(name, &shown, &[])
            }
            _ => Ty::Unknown,
        }
    }

    /// The variant that `?` wraps an error of type `from` in, so a function that returns an
    /// error enum can use `?` on the errors of what it calls: the variant of `to` marked `from`
    /// that holds a value of that type.
    fn error_conversion(&self, to: &Ty, from: &Ty) -> Option<String> {
        let Ty::Enum(name) = self.resolve(to) else {
            return None;
        };
        if self.instance_args.contains_key(&name) {
            return None;
        }
        let from = self.resolve(from);
        let (variant, _) = self.enums.get(&name)?.iter().find(|(variant, fields)| {
            self.enum_from.contains(&(name.clone(), variant.clone()))
                && fields.len() == 1
                && fields[0].accepts(&from)
                && from.accepts(&fields[0])
        })?;
        Some(variant.clone())
    }

    /// `x?` where the error is wrapped: `match x: case Ok(v): v; case Err(e): return Err(Enum.Variant(e))`.
    fn convert_error(inner: &ast::Expr, to: &Ty, variant: &str, span: &Span) -> ast::Expr {
        let Ty::Enum(enum_name) = to else {
            unreachable!("a conversion target is an enum")
        };
        let ident = |name: &str| ast::Ident {
            node: name.to_string(),
            span: span.clone(),
        };
        let expr = |node: ast::ExprKind| ast::Expr {
            node,
            span: span.clone(),
        };
        let path = |names: &[&str]| {
            expr(ast::ExprKind::Path(
                names.iter().map(|n| ident(n)).collect(),
            ))
        };
        let (value, error) = (
            format!("__try_value{}", span.start),
            format!("__try_error{}", span.start),
        );
        let wrapped = expr(ast::ExprKind::Call {
            callee: Box::new(path(&["Err"])),
            args: vec![expr(ast::ExprKind::Call {
                callee: Box::new(path(&[enum_name.as_str(), variant])),
                args: vec![path(&[error.as_str()])],
            })],
        });
        let arm = |name: &str, bound: &str, body: ast::Expr| ast::Arm {
            pat: ast::Pattern {
                node: ast::PatKind::Variant {
                    path: vec![ident(name)],
                    args: vec![ast::Pattern {
                        node: ast::PatKind::Bind(bound.to_string()),
                        span: span.clone(),
                    }],
                },
                span: span.clone(),
            },
            guard: None,
            body,
        };
        expr(ast::ExprKind::Match {
            scrutinee: Box::new(inner.clone()),
            arms: vec![
                arm("Ok", &value, path(&[value.as_str()])),
                arm(
                    "Err",
                    &error,
                    expr(ast::ExprKind::Return(Some(Box::new(wrapped)))),
                ),
            ],
        })
    }

    /// A path such as `Shape.Empty.area` or `Shape.Empty.size`: the variant `Shape.Empty`, then
    /// field reads and method calls on it. The parser cannot tell, because it reads any path that
    /// starts with a capital as one name.
    /// `LIMITS.get(key)`, `CONFIG.name`: the parser reads a name that starts with a capital as the head of a
    /// path, but when it is a variable or a top-level `let`, what follows are its fields and methods.
    fn value_then_fields(&self, p: &[ast::Ident], span: &Span) -> Option<ast::Expr> {
        let first = p[0].node.as_str();
        let is_value = self.lookup_local(first).is_some() || self.globals.contains_key(first);
        if p.len() < 2
            || !is_value
            || self.enums.contains_key(first)
            || self.struct_fields.contains_key(first)
        {
            return None;
        }
        let mut chain = ast::Expr {
            node: ast::ExprKind::Path(p[..1].to_vec()),
            span: span.clone(),
        };
        for name in &p[1..] {
            chain = ast::Expr {
                node: ast::ExprKind::Field {
                    base: Box::new(chain),
                    name: name.clone(),
                },
                span: span.clone(),
            };
        }
        Some(chain)
    }

    fn variant_then_fields(&self, p: &[ast::Ident], span: &Span) -> Option<ast::Expr> {
        if p.len() < 3 || self.lookup_local(&p[0].node).is_some() {
            return None;
        }
        let first = p[0].node.as_str();
        let has_variant = self
            .enums
            .get(first)
            .is_some_and(|vs| vs.iter().any(|(v, _)| *v == p[1].node))
            || self
                .generic_enums
                .get(first)
                .is_some_and(|en| en.variants.iter().any(|v| v.name.node == p[1].node));
        if !has_variant {
            return None;
        }
        let mut chain = ast::Expr {
            node: ast::ExprKind::Path(p[..2].to_vec()),
            span: span.clone(),
        };
        for name in &p[2..] {
            chain = ast::Expr {
                node: ast::ExprKind::Field {
                    base: Box::new(chain),
                    name: name.clone(),
                },
                span: span.clone(),
            };
        }
        Some(chain)
    }

    fn call(
        &mut self,
        callee: &ast::Expr,
        args: &[ast::Expr],
        expected: Option<&Ty>,
        span: &Span,
    ) -> hir::Expr {
        // `Shape.Empty.area()`: a method of a variant that has no values.
        if let ast::ExprKind::Path(p) = &callee.node
            && let Some(chain) = self
                .variant_then_fields(p, &callee.span)
                .or_else(|| self.value_then_fields(p, &callee.span))
        {
            return self.call(&chain, args, expected, span);
        }
        // `first[Int](xs)`: the types a generic function is called with, written down.
        if let ast::ExprKind::Index { base, index } = &callee.node
            && let ast::ExprKind::Path(p) = &base.node
            && p.len() == 1
            && self.lookup_local(&p[0].node).is_none()
            && !self.fn_sigs.contains_key(&p[0].node)
            && self.generic_fns.contains_key(&p[0].node)
        {
            let parts = match &index.node {
                ast::ExprKind::Tuple(items) => items.clone(),
                _ => vec![(**index).clone()],
            };
            let mut types = Vec::new();
            for part in &parts {
                match expr_as_type(part) {
                    Some(t) => types.push(t),
                    None => {
                        self.err(
                            part.span.clone(),
                            "a type argument is a type name, for example `first[Int](xs)`",
                        );
                        return Self::mk(hir::ExprKind::Error, Ty::Unknown, span);
                    }
                }
            }
            return self.generic_call(&p[0].node.clone(), None, &types, args, expected, span);
        }
        if let ast::ExprKind::Path(p) = &callee.node {
            if p.len() == 1
                && self.lookup_local(&p[0].node).is_none()
                && !self.fn_sigs.contains_key(&p[0].node)
                && self.generic_fns.contains_key(&p[0].node)
            {
                return self.generic_call(&p[0].node.clone(), None, &[], args, expected, span);
            }
            if p.len() == 2
                && (self.generic_structs.contains_key(&p[0].node)
                    || self.generic_enums.contains_key(&p[0].node))
                && self.generic_impls.get(&p[0].node).is_some_and(|imps| {
                    imps.iter()
                        .any(|i| i.fns.iter().any(|f| f.name.node == p[1].node))
                })
            {
                return self.generic_call(
                    &p[1].node.clone(),
                    Some(&p[0].node.clone()),
                    &[],
                    args,
                    expected,
                    span,
                );
            }
        }
        if let ast::ExprKind::Path(p) = &callee.node
            && p.len() == 2
        {
            let first = if p[0].node == "Self" {
                self.impl_ty.clone().unwrap_or_default()
            } else {
                p[0].node.clone()
            };
            let is_variant = self
                .enums
                .get(&first)
                .is_some_and(|vs| vs.iter().any(|(v, _)| *v == p[1].node));
            if is_variant {
                return self.enum_ctor(&first, &p[1], args, span);
            }
            if self.generic_enums.contains_key(&first)
                && self.generic_enums[&first]
                    .variants
                    .iter()
                    .any(|v| v.name.node == p[1].node)
            {
                let key = self.generic_enum_instance(&first, &p[1], args, expected, span);
                return self.enum_ctor(&key, &p[1], args, span);
            }
        }
        if let ast::ExprKind::Path(p) = &callee.node
            && self.is_option_ctor(p, "Some")
        {
            if args.len() != 1 {
                self.err(span.clone(), "`Some` takes exactly one argument");
            }
            if let Some(arg) = args.first() {
                return self.some_ctor(arg, expected, span);
            }
        }
        // `Ok(x)` / `Err(x)` build a `Result`, typed from context when available.
        if let ast::ExprKind::Path(p) = &callee.node
            && p.len() == 1
            && self.lookup_local(&p[0].node).is_none()
            && !self.fn_sigs.contains_key(&p[0].node)
        {
            let ctor = p[0].node.as_str();
            if (ctor == "Ok" || ctor == "Err") && args.len() == 1 {
                return self.result_ctor(ctor == "Ok", callee, &args[0], expected, span);
            }
            if ctor == "Ok" || ctor == "Err" {
                self.err(span.clone(), format!("`{ctor}` takes exactly one argument"));
            }
        }

        let callee = self.expr(callee, None);
        // A method called on a trait-typed value is dispatched on the actual type at run time.
        if let hir::ExprKind::Field { base, name } = &callee.kind
            && let Some(trait_name) = self.trait_method(&base.ty, name)
        {
            let receiver = (**base).clone();
            return self.dyn_call(&trait_name, name, receiver, args, span);
        }
        // `b.map(f)` where `map` has type parameters of its own.
        if let hir::ExprKind::Field { base, name } = &callee.kind
            && let Some(owner) = self.generic_method_owner(&base.ty, name)
        {
            let receiver = (**base).clone();
            return self.generic_method_call(receiver, &owner, name, args, expected, span);
        }
        // `p.norm()` where `norm` is a method of `p`'s type: `Point::norm(p)`.
        if let hir::ExprKind::Field { base, name } = &callee.kind
            && let Some(full) = self.method_of(&base.ty, name)
        {
            let receiver = (**base).clone();
            return self.method_call(&full, receiver, args, span);
        }
        // `t.relu()`, `x.matmul(w)`, `sales.sql("..")`: a method on a tensor or table is the std
        // function of the same name with the receiver as its first argument.
        if let hir::ExprKind::Field { base, name } = &callee.kind
            && let Some(module) = method_module(&self.resolve(&base.ty), name)
        {
            let path = ["std", module, name.as_str()].map(String::from).to_vec();
            if let Some(sig) = stdlib::function(&path.join("::")) {
                let receiver = (**base).clone();
                let func = Self::mk(
                    hir::ExprKind::Extern(path.into()),
                    Ty::Unknown,
                    &callee.span,
                );
                return self.std_call_with(func, sig, Some(receiver), args, expected, span);
            }
        }
        // A typed cache: its methods are those of `Cache`, with the value type of the annotation.
        if let hir::ExprKind::Field { base, name } = &callee.kind
            && let Ty::Cache(value) = &base.ty
            && let Some(sig) = stdlib::method("Cache", name)
        {
            let (value, name) = ((**value).clone(), name.clone());
            let mut call = self.std_call(callee, sig, args, expected, span);
            match name.as_str() {
                "get" | "remove" => call.ty = Ty::Option(Box::new(value)),
                "set" => {
                    if let hir::ExprKind::Call { args: checked, .. } = &call.kind
                        && let Some(v) = checked.get(1)
                        && !value.accepts(&v.ty)
                    {
                        self.err(
                            v.span.clone(),
                            format!("this cache holds `{value}`, not `{}`", v.ty),
                        );
                    }
                }
                _ => {}
            }
            return call;
        }
        if let Some(sig) = self.std_sig(&callee) {
            return self.std_call(callee, sig, args, expected, span);
        }
        match callee.ty.clone() {
            Ty::Fn(params, ret) => {
                if params.len() != args.len() {
                    self.err(
                        span.clone(),
                        format!(
                            "expected {} argument(s), found {}",
                            params.len(),
                            args.len()
                        ),
                    );
                }
                let args = args
                    .iter()
                    .enumerate()
                    .map(|(i, a)| {
                        let want = params.get(i);
                        let a = self.expr(a, want);
                        match want {
                            Some(w) => self.coerce(a, w),
                            None => a,
                        }
                    })
                    .collect();
                // The expected type at the call site constrains an omitted return type, so a
                // light function can be defined before its callers (RFC 0056 §2).
                if let Some(e) = expected {
                    self.current_span = Some(span.clone());
                    if !self.unify(e, &ret) {
                        self.record_infer_conflict(e, &ret, span);
                    }
                }
                Self::mk(
                    hir::ExprKind::Call {
                        callee: Box::new(callee),
                        args,
                    },
                    *ret,
                    span,
                )
            }
            other => {
                if other != Ty::Unknown {
                    self.err(
                        callee.span.clone(),
                        format!("expected a function, found `{other}`"),
                    );
                }
                let args = args.iter().map(|a| self.expr(a, None)).collect();
                Self::mk(
                    hir::ExprKind::Call {
                        callee: Box::new(callee),
                        args,
                    },
                    Ty::Unknown,
                    span,
                )
            }
        }
    }

    /// Typing rule for `callee` when it names a std function or a method of a std type.
    fn std_sig(&mut self, callee: &hir::Expr) -> Option<Sig> {
        match &callee.kind {
            hir::ExprKind::Extern(path) if path.first().is_some_and(|p| p == "std") => {
                stdlib::function(&path.join("::"))
            }
            hir::ExprKind::Field { base, name } => {
                let Ty::Named(ty) = &base.ty else { return None };
                match stdlib::method(ty, name) {
                    Some(sig) => Some(sig),
                    None => {
                        if stdlib::is_std_type(ty) {
                            self.err(
                                callee.span.clone(),
                                format!("no method `{name}` on type `{ty}`"),
                            );
                        }
                        None
                    }
                }
            }
            _ => None,
        }
    }

    fn std_call(
        &mut self,
        callee: hir::Expr,
        sig: Sig,
        args: &[ast::Expr],
        expected: Option<&Ty>,
        span: &Span,
    ) -> hir::Expr {
        self.std_call_with(callee, sig, None, args, expected, span)
    }

    /// Like `std_call`; `receiver` is an already checked first argument (`x.f(a)` is `f(x, a)`).
    fn std_call_with(
        &mut self,
        callee: hir::Expr,
        sig: Sig,
        receiver: Option<hir::Expr>,
        args: &[ast::Expr],
        expected: Option<&Ty>,
        span: &Span,
    ) -> hir::Expr {
        let mut checked: Vec<hir::Expr> = Vec::with_capacity(args.len() + 1);
        let mut tys: Vec<Ty> = Vec::with_capacity(args.len() + 1);
        if let Some(r) = receiver {
            tys.push(r.ty.clone());
            checked.push(r);
        }
        for a in args {
            let hint = (sig.hint)(checked.len(), &tys);
            let a = self.expr(a, hint.as_ref());
            tys.push(a.ty.clone());
            checked.push(a);
        }
        // Distributed calls ship the function by name, so only top-level functions qualify.
        if let hir::ExprKind::Extern(path) = &callee.kind
            && path.join("::") == "std::dist::map"
            && let Some(f) = checked.get(1)
            && !matches!(f.kind, hir::ExprKind::Fn(_))
        {
            self.diags.push(
                Diagnostic::error(
                    f.span.clone(),
                    "`std.dist.map` needs the name of a top-level function",
                )
                .with_note("closures capture local variables and cannot be sent to other machines"),
            );
        }
        let tys: Vec<Ty> = tys.iter().map(|t| self.resolve(t)).collect();
        let mut ty = match (sig.check)(&tys) {
            Ok(t) => t,
            Err(msg) => {
                self.err(span.clone(), msg);
                Ty::Unknown
            }
        };
        if let hir::ExprKind::Extern(path) = &callee.kind
            && path.len() == 3
            && path[0] == "std"
            && path[1] == "tensor"
        {
            if let Some(msg) = stdlib::tensor_static_axis_error(&path[2], &tys, &checked) {
                self.err(span.clone(), msg);
            }
            if let Some(precise) = stdlib::tensor_precise_result(&path[2], &tys, &checked) {
                ty = precise;
            }
        }
        // Typing rules that check an argument against a known type record the demand made on an
        // inference variable (RFC 0032). Bind it now so later uses see the concrete type.
        self.drain_infer_constraints();
        // `std.image.resize` knows its output shape when both dimensions are literals. Keeping
        // that precision in the HIR lets the native backend lower the result as a static tensor;
        // with runtime dimensions the shape stays symbolic and the call is interpreter-only.
        if let hir::ExprKind::Extern(path) = &callee.kind
            && path.joined() == "std::image::resize"
            && let [_, w, h] = &checked[..]
            && let hir::ExprKind::Lit(ast::Lit::Int(wv)) = w.kind
            && let hir::ExprKind::Lit(ast::Lit::Int(hv)) = h.kind
            && matches!(ty, Ty::Tensor { .. })
        {
            ty = Ty::Tensor {
                elem: Box::new(Ty::Prim(Prim::F32)),
                shape: vec![Dim::Lit(hv), Dim::Lit(wv), Dim::Lit(3)],
            };
        }
        // `tensor.from_vec(xs)` with no annotation: infer the tensor type from the argument,
        // including the static feature width when `xs` comes from a compact row matrix.
        let inferred_tensor = if let hir::ExprKind::Extern(path) = &callee.kind
            && path.joined() == "std::tensor::from_vec"
            && expected.is_none()
        {
            self.infer_tensor_from_vec(&tys, &checked)
        } else {
            None
        };
        if let Some(from_expected) = sig.from_expected {
            let want = expected
                .or(inferred_tensor.as_ref())
                .map(|e| self.resolve(e));
            let reader_name = match &callee.kind {
                hir::ExprKind::Extern(path) => Some(path.join("::")),
                _ => None,
            };
            let is_batches = matches!(
                reader_name.as_deref(),
                Some(
                    "std::table::read_csv_batches"
                        | "std::table::read_parquet_batches"
                        | "std::table::read_ipc_batches"
                )
            );
            let csv_columns = match (&callee.kind, checked.first().map(|a| &a.kind)) {
                (hir::ExprKind::Extern(path), Some(hir::ExprKind::Lit(hir::Lit::Str(file))))
                    if want.is_none()
                        && matches!(
                            path.join("::").as_str(),
                            "std::table::read_csv"
                                | "std::table::lazy_csv"
                                | "std::table::read_csv_batches"
                        ) =>
                {
                    crate::csv_infer::infer_columns(file)
                }
                _ => None,
            };
            let parquet_columns = match (&callee.kind, checked.first()) {
                (hir::ExprKind::Extern(path), Some(first))
                    if want.is_none()
                        && matches!(
                            path.join("::").as_str(),
                            "std::table::read_parquet"
                                | "std::table::lazy_parquet"
                                | "std::table::read_parquet_batches"
                        ) =>
                {
                    let fn_name = match path.join("::").as_str() {
                        "std::table::lazy_parquet" => "lazy_parquet",
                        "std::table::read_parquet_batches" => "read_parquet_batches",
                        _ => "read_parquet",
                    };
                    Some(match self.literal_table_path(first) {
                        Ok(file) => crate::parquet_infer::infer_columns(&file).map_err(|e| {
                            let (code, msg) = match e {
                                crate::parquet_infer::Error::Path(m) => ("E-PARQUET-PATH", m),
                                crate::parquet_infer::Error::Type(m) => ("E-PARQUET-TYPE", m),
                            };
                            format!(
                                "{code}: cannot infer the row type of `{fn_name}`: {msg}; write the row type, e.g. `let t: Table[Row] = table.{fn_name}(...)`"
                            )
                        }),
                        Err(msg) => Err(format!(
                            "E-PARQUET-PATH: cannot infer the row type of `{fn_name}`: {msg}; write the row type, e.g. `let t: Table[Row] = table.{fn_name}(...)`"
                        )),
                    })
                }
                _ => None,
            };
            if let Some(Err(msg)) = &parquet_columns {
                self.err(span.clone(), msg);
            }
            let ipc_columns = match (&callee.kind, checked.first()) {
                (hir::ExprKind::Extern(path), Some(first))
                    if want.is_none() && path.join("::") == "std::table::read_ipc_batches" =>
                {
                    Some(match self.literal_table_path(first) {
                        Ok(file) => crate::ipc_infer::infer_columns(&file).map_err(|msg| {
                            format!(
                                "E-IPC-SCHEMA: cannot infer the row type of `read_ipc_batches`: {msg}; write the row type, e.g. `let parts: List[Table[Row]] = table.read_ipc_batches(...)`"
                            )
                        }),
                        Err(msg) => Err(format!(
                            "E-IPC-PATH: cannot infer the row type of `read_ipc_batches`: {msg}; write the row type, e.g. `let parts: List[Table[Row]] = table.read_ipc_batches(...)`"
                        )),
                    })
                }
                _ => None,
            };
            if let Some(Err(msg)) = &ipc_columns {
                self.err(span.clone(), msg);
            }
            // `t.sql(query)` with no row type asked for: canonical RFC 0047 feature
            // pipeline or plain `SELECT` (RFC 0056 §4). `query` may be a literal, a local
            // bound to a literal, or a top-level text constant.
            let sql_columns = match (&callee.kind, checked.get(1)) {
                (hir::ExprKind::Extern(path), Some(q))
                    if want.is_none() && path.join("::") == "std::table::sql" =>
                {
                    Some(match self.literal_text_value(q, 0) {
                        Ok(query) => self.sql_columns(&query, &tys),
                        Err(_) => Err("query is not a literal".into()),
                    })
                }
                _ => None,
            };
            if let Some(Err(msg)) = &sql_columns {
                self.err(
                    span.clone(),
                    format!(
                        "E-SQL-SCHEMA: cannot work out the columns of this query: {msg}; write the row type, e.g. `let r: Table[{{n: Int}}] = ...`"
                    ),
                );
            }
            ty = match want {
                _ if matches!(sql_columns, Some(Err(_)))
                    || matches!(parquet_columns, Some(Err(_)))
                    || matches!(ipc_columns, Some(Err(_))) =>
                {
                    Ty::Unknown
                }
                _ if matches!(sql_columns, Some(Ok(_))) => {
                    let Some(Ok(columns)) = sql_columns else {
                        unreachable!()
                    };
                    self.reader_ty(is_batches, span, columns)
                }
                _ if csv_columns.is_some() => {
                    self.reader_ty(is_batches, span, csv_columns.unwrap_or_default())
                }
                _ if matches!(parquet_columns, Some(Ok(_))) => {
                    self.reader_ty(is_batches, span, parquet_columns.unwrap().unwrap())
                }
                _ if matches!(ipc_columns, Some(Ok(_))) => {
                    self.reader_ty(is_batches, span, ipc_columns.unwrap().unwrap())
                }
                // The context knows nothing about the type; the runtime checks the real shape.
                Some(Ty::Unknown | Ty::Never) => Ty::Unknown,
                other => match from_expected(&tys, &other.unwrap_or(Ty::Unknown)) {
                    Ok(t) => t,
                    Err(msg) => {
                        self.err(span.clone(), msg);
                        Ty::Unknown
                    }
                },
            };
        }
        if let hir::ExprKind::Extern(path) = &callee.kind
            && path.join("::") == "std::table::select"
            && matches!(ty, Ty::Table(_))
        {
            ty = self.select_type(&checked, span);
        }
        if let hir::ExprKind::Extern(path) = &callee.kind
            && path.join("::") == "std::table::group_by"
            && matches!(ty, Ty::Table(_))
        {
            ty = self.group_by_type(&checked, span);
        }
        if let hir::ExprKind::Extern(path) = &callee.kind
            && path.join("::") == "std::table::with_column"
            && matches!(ty, Ty::Table(_))
        {
            ty = self.with_column_type(&checked, span);
        }
        if let hir::ExprKind::Extern(path) = &callee.kind
            && matches!(
                path.join("::").as_str(),
                "std::table::left_join"
                    | "std::table::inner_join"
                    | "std::table::right_join"
                    | "std::table::pivot"
                    | "std::table::melt"
            )
            && matches!(ty, Ty::Table(_))
        {
            ty = self.reshape_type(&path.join("::"), &checked, span);
        }
        if let hir::ExprKind::Extern(path) = &callee.kind
            && matches!(
                path.join("::").as_str(),
                "std::table::rolling" | "std::table::rolling_by"
            )
            && matches!(ty, Ty::Table(_))
        {
            ty = self.rolling_type(&checked, span);
        }
        if let hir::ExprKind::Extern(path) = &callee.kind
            && matches!(
                path.join("::").as_str(),
                "std::table::resample" | "std::table::resample_in_zone"
            )
            && matches!(ty, Ty::Table(_))
        {
            ty = self.resample_type(&checked, span);
        }
        // `str(x)` is `f"{x}"`, so a value is written the same way in both.
        if let hir::ExprKind::Extern(path) = &callee.kind
            && path.join("::") == "std::text::to_text"
            && checked.len() == 1
        {
            let value = checked.remove(0);
            return Self::mk(
                hir::ExprKind::FString(vec![hir::FPart::Expr(value)]),
                Ty::str(),
                span,
            );
        }
        Self::mk(
            hir::ExprKind::Call {
                callee: Box::new(callee),
                args: checked,
            },
            ty,
            span,
        )
    }

    /// Whether `p` is the bare name `ctor` (`Some` / `None`) and nothing in scope shadows it.
    fn is_option_ctor(&self, p: &[ast::Ident], ctor: &str) -> bool {
        p.len() == 1
            && p[0].node == ctor
            && self.lookup_local(ctor).is_none()
            && !self.fn_sigs.contains_key(ctor)
            && !self.globals.contains_key(ctor)
    }

    /// `Some(value)`, typed from the expected `Option<T>` when there is one.
    fn some_ctor(&mut self, arg: &ast::Expr, expected: Option<&Ty>, span: &Span) -> hir::Expr {
        let want = match expected {
            Some(Ty::Option(t)) => (**t).clone(),
            _ => Ty::Unknown,
        };
        let arg = self.expr(arg, Some(&want));
        let arg = self.coerce(arg, &want);
        let ty = match expected {
            Some(e @ Ty::Option(_)) if e.accepts(&Ty::Option(Box::new(arg.ty.clone()))) => {
                e.clone()
            }
            _ => Ty::Option(Box::new(arg.ty.clone())),
        };
        Self::mk(
            hir::ExprKind::EnumCtor {
                enum_name: "Option".into(),
                variant: "Some".into(),
                args: vec![arg],
            },
            ty,
            span,
        )
    }

    fn result_ctor(
        &mut self,
        is_ok: bool,
        callee: &ast::Expr,
        arg: &ast::Expr,
        expected: Option<&Ty>,
        span: &Span,
    ) -> hir::Expr {
        // A light function returning an omitted `Ok`/`Err` returns a `Result`; seed that shape
        // into its open return inference variable so `?` and implicit propagation work.
        let expected = expected.map(|e| match self.resolve(e) {
            Ty::Infer(id) => {
                let ok = self.fresh_infer_id(None, "");
                self.subst[id as usize] =
                    Some(Ty::Result(Box::new(Ty::Infer(ok)), Box::new(Ty::str())));
                self.resolve(&Ty::Infer(id))
            }
            other => other,
        });
        let (want_ok, want_err) = match expected.as_ref() {
            Some(Ty::Result(o, e)) => ((**o).clone(), (**e).clone()),
            _ => (Ty::Unknown, Ty::Unknown),
        };
        let want = if is_ok { &want_ok } else { &want_err };
        let arg = if matches!(want, Ty::Unknown | Ty::Infer(_)) {
            self.expr(arg, None)
        } else {
            self.expr(arg, Some(want))
        };
        let errors = self.diags.len();
        let arg = if let Ty::Infer(id) = want
            && Self::contains_unknown(&arg.ty)
        {
            if !self.default_unknown_infers.contains(id) {
                self.default_unknown_infers.push(*id);
            }
            arg
        } else {
            self.coerce_plain(arg, want)
        };
        let ty = if is_ok {
            Ty::Result(Box::new(arg.ty.clone()), Box::new(want_err))
        } else {
            Ty::Result(Box::new(want_ok), Box::new(arg.ty.clone()))
        };
        if !Self::contains_unknown(&ty)
            && let Some(e @ Ty::Result(..)) = expected.as_ref()
        {
            self.unify(e, &ty);
        }
        // Keep the declared type when the argument is less specific.
        let ty = match expected.as_ref() {
            Some(e @ Ty::Result(..)) if e.accepts(&ty) || self.diags.len() > errors => e.clone(),
            _ => ty,
        };
        let callee_name = match &callee.node {
            ast::ExprKind::Path(p) => p.iter().map(|i| i.node.clone()).collect(),
            _ => vec![],
        };
        let callee = Self::mk(
            hir::ExprKind::Extern(callee_name.into()),
            Ty::Unknown,
            &callee.span,
        );
        Self::mk(
            hir::ExprKind::Call {
                callee: Box::new(callee),
                args: vec![arg],
            },
            ty,
            span,
        )
    }

    /// `lhs |> f(a, b)` is checked as `f(lhs, a, b)`; `lhs |> f` as `f(lhs)`.
    fn pipe(&mut self, lhs: &ast::Expr, rhs: &ast::Expr, span: &Span) -> hir::Expr {
        // `named` turns every pipe with a function or a call on the right into a call, so what
        // arrives here is a right side that is neither.
        let mut d = Diagnostic::error(
            rhs.span.clone(),
            "the right side of `|>` must be a function or a call",
        )
        .with_note("write `x |> f()` or `x |> f`");
        if matches!(rhs.node, ast::ExprKind::Binary { .. }) {
            d = d.with_note(
                "`|>` binds looser than every operator, so `x |> f == 1` pipes into `f == 1`: write `(x |> f()) == 1`",
            );
        }
        self.diags.push(d);
        let _ = self.expr(lhs, None);
        Self::mk(hir::ExprKind::Error, Ty::Unknown, span)
    }

    /// `a + b` and friends when at least one side is a tensor.
    /// A call of the std function `std.<module>.<name>` with arguments that are already checked.
    fn std_call_expr(
        &mut self,
        module: &str,
        name: &str,
        args: Vec<hir::Expr>,
        span: &Span,
    ) -> hir::Expr {
        let path: Vec<String> = ["std", module, name].map(String::from).to_vec();
        let sig = stdlib::function(&path.join("::")).expect("std function exists");
        let tys: Vec<Ty> = args.iter().map(|a| self.resolve(&a.ty)).collect();
        let ty = match (sig.check)(&tys) {
            Ok(t) => t,
            Err(msg) => {
                self.err(span.clone(), msg);
                Ty::Unknown
            }
        };
        let callee = Self::mk(hir::ExprKind::Extern(path.into()), Ty::Unknown, span);
        Self::mk(
            hir::ExprKind::Call {
                callee: Box::new(callee),
                args,
            },
            ty,
            span,
        )
    }

    fn tensor_operator(
        &mut self,
        op: ast::BinOp,
        l: hir::Expr,
        r: hir::Expr,
        span: &Span,
    ) -> hir::Expr {
        use ast::BinOp::{Add, Div, Mul, Sub};
        let is_tensor = |t: &Ty| matches!(t, Ty::Tensor { .. });
        let (lt, rt) = (self.resolve(&l.ty), self.resolve(&r.ty));
        let is_number = |t: &Ty| {
            matches!(t, Ty::Prim(p) if p.is_numeric())
                || matches!(t, Ty::IntVar(_) | Ty::FloatVar(_))
        };
        let (name, args) = match (op, is_tensor(&lt), is_tensor(&rt)) {
            (Add, true, true) => ("add", vec![l, r]),
            (Sub, true, true) => ("sub", vec![l, r]),
            (Mul, true, true) => ("mul", vec![l, r]),
            (Div, true, true) => ("div", vec![l, r]),
            (Mul, true, false) if is_number(&rt) => ("scale", vec![l, r]),
            (Mul, false, true) if is_number(&lt) => ("scale", vec![r, l]),
            _ => {
                let hint = match op {
                    Div => {
                        "to divide a tensor by a number, multiply by its reciprocal: `t * (1.0 / k)`"
                    }
                    _ => {
                        "operators on tensors need two tensors of the same shape, or `*` with a number"
                    }
                };
                self.diags.push(
                    Diagnostic::error(
                        span.clone(),
                        format!("cannot apply this operator to `{lt}` and `{rt}`"),
                    )
                    .with_note(hint),
                );
                return Self::mk(hir::ExprKind::Error, Ty::Unknown, span);
            }
        };
        let path: Vec<String> = ["std", "tensor", name].map(String::from).to_vec();
        let sig = stdlib::function(&path.join("::")).expect("tensor function exists");
        let tys: Vec<Ty> = args.iter().map(|a| self.resolve(&a.ty)).collect();
        let ty = match (sig.check)(&tys) {
            Ok(t) => t,
            Err(msg) => {
                self.err(span.clone(), msg);
                Ty::Unknown
            }
        };
        let callee = Self::mk(hir::ExprKind::Extern(path.into()), Ty::Unknown, span);
        Self::mk(
            hir::ExprKind::Call {
                callee: Box::new(callee),
                args,
            },
            ty,
            span,
        )
    }

    /// The diagnostic for an operator that is not defined for a pair of time types. The message
    /// names both operands so the fix is clear.
    fn time_operator_error(
        &mut self,
        span: &Span,
        symbol: &str,
        lt: &Ty,
        rt: &Ty,
        note: &str,
    ) -> hir::Expr {
        self.diags.push(
            Diagnostic::error(
                span.clone(),
                format!("cannot apply `{symbol}` to `{lt}` and `{rt}`"),
            )
            .with_note(note),
        );
        Self::mk(hir::ExprKind::Error, Ty::Unknown, span)
    }

    /// Operators on `Date`, `Timestamp` and `Duration` (RFC 0040), lowered to std calls like
    /// tensor operators. `None` leaves an expression with no time type to the ordinary rules.
    fn time_operator(
        &mut self,
        op: ast::BinOp,
        l: hir::Expr,
        r: hir::Expr,
        span: &Span,
    ) -> Option<hir::Expr> {
        use ast::BinOp::*;
        let (lt, rt) = (self.resolve(&l.ty), self.resolve(&r.ty));
        let is_date = |t: &Ty| *t == Ty::Prim(Prim::Date);
        let is_stamp = |t: &Ty| *t == Ty::Prim(Prim::Timestamp);
        let is_duration = |t: &Ty| matches!(t, Ty::Named(n) if n == "Duration");
        let is_int = |t: &Ty| {
            matches!(t, Ty::Prim(p) if p.is_int())
                || matches!(t, Ty::IntVar(_) | Ty::Unknown | Ty::Never)
        };
        if !(is_date(&lt)
            || is_stamp(&lt)
            || is_duration(&lt)
            || is_date(&rt)
            || is_stamp(&rt)
            || is_duration(&rt))
        {
            return None;
        }
        let symbol = match op {
            Add => "+",
            Sub => "-",
            Mul => "*",
            Div => "/",
            Rem => "%",
            Lt => "<",
            LtEq => "<=",
            Gt => ">",
            GtEq => ">=",
            Eq => "==",
            NotEq => "!=",
            And => "&&",
            Or => "||",
            BitAnd => "&",
            BitOr => "|",
            BitXor => "^",
            Shl => "<<",
            Shr => ">>",
        };
        // ISO 8601 text of the same shape sorts chronologically; a `Duration` sorts by its
        // seconds. The interpreter already compares both as values.
        if matches!(op, Lt | LtEq | Gt | GtEq | Eq | NotEq) {
            let same = (is_date(&lt) && is_date(&rt))
                || (is_stamp(&lt) && is_stamp(&rt))
                || (is_duration(&lt) && is_duration(&rt));
            if same {
                return Some(Self::mk(
                    hir::ExprKind::Binary {
                        op,
                        lhs: Box::new(l),
                        rhs: Box::new(r),
                    },
                    Ty::bool(),
                    span,
                ));
            }
            return Some(self.time_operator_error(
                span,
                symbol,
                &lt,
                &rt,
                "compare values of the same time type",
            ));
        }
        match op {
            Add | Sub => {
                // `date + n` and `date - n` take a whole number of days.
                if (is_date(&lt) && is_int(&rt)) || (is_date(&rt) && is_int(&lt)) {
                    let (date, days) = if is_date(&lt) { (l, r) } else { (r, l) };
                    let days = if op == Sub {
                        let ty = days.ty.clone();
                        Self::mk(
                            hir::ExprKind::Unary {
                                op: ast::UnOp::Neg,
                                expr: Box::new(days),
                            },
                            ty,
                            span,
                        )
                    } else {
                        days
                    };
                    return Some(self.std_call_expr("time", "add_days", vec![date, days], span));
                }
                if is_stamp(&lt) && is_duration(&rt) {
                    let name = if op == Add { "add" } else { "sub" };
                    return Some(self.std_call_expr("time", name, vec![l, r], span));
                }
                if is_duration(&lt) && is_stamp(&rt) && op == Add {
                    return Some(self.std_call_expr("time", "add", vec![r, l], span));
                }
                if is_duration(&lt) && is_duration(&rt) {
                    let name = if op == Add {
                        "duration_add"
                    } else {
                        "duration_sub"
                    };
                    return Some(self.std_call_expr("time", name, vec![l, r], span));
                }
                Some(self.time_operator_error(
                    span,
                    symbol,
                    &lt,
                    &rt,
                    "add whole days to a `Date` with `date + 1`; add a `Duration` to a `Timestamp`; \
                     two `Duration`s add or subtract",
                ))
            }
            _ => Some(self.time_operator_error(
                span,
                symbol,
                &lt,
                &rt,
                "only `+`, `-`, comparisons and equality are defined for time values",
            )),
        }
    }

    fn binary(
        &mut self,
        op: ast::BinOp,
        lhs: &ast::Expr,
        rhs: &ast::Expr,
        span: &Span,
    ) -> hir::Expr {
        use ast::BinOp::*;
        let l = self.expr(lhs, None);
        let r = self.expr(rhs, Some(&l.ty));
        // Literals adopt the other side's numeric type: `x + 1` with `x: f32`.
        let l = if matches!(lhs.node, ast::ExprKind::Lit(_)) && l.ty != r.ty && r.ty != Ty::Unknown
        {
            self.expr(lhs, Some(&r.ty))
        } else {
            l
        };
        // Operators on tensors are the elementwise std functions: `a + b`, `a - b`, `a * b`,
        // `a / b` for tensors of the same shape, and `a * k` / `k * a` to scale by a number.
        if matches!(op, Add | Sub | Mul | Div) {
            let (lt, rt) = (self.resolve(&l.ty), self.resolve(&r.ty));
            let is_tensor = |t: &Ty| matches!(t, Ty::Tensor { .. });
            if is_tensor(&lt) || is_tensor(&rt) {
                return self.tensor_operator(op, l, r, span);
            }
        }
        // Operators on `Date`, `Timestamp` and `Duration` are overloads lowered to std calls.
        if let Some(out) = self.time_operator(op, l.clone(), r.clone(), span) {
            return out;
        }
        // `"ab" * 3` repeats a text and `xs + ys` joins two lists.
        {
            let (lt, rt) = (self.resolve(&l.ty), self.resolve(&r.ty));
            let is_int =
                |t: &Ty| matches!(t, Ty::Prim(p) if p.is_int()) || matches!(t, Ty::IntVar(_));
            let call = match op {
                Mul if lt == Ty::str() && is_int(&rt) => Some(("string", "repeat")),
                Add if matches!((&lt, &rt), (Ty::Vec(_), Ty::Vec(_))) => Some(("iter", "concat")),
                _ => None,
            };
            if let Some((module, name)) = call {
                return self.std_call_expr(module, name, vec![l, r], span);
            }
        }
        // `xs.len()` is a `u64` and most whole numbers are signed (`Int`, or the `i32` a literal gets):
        // next to each other the two are read as `Int`, so `xs.len() > limit` and `xs.len() - 1`
        // need no conversion.
        let (l, r) = {
            let (lt, rt) = (self.resolve(&l.ty), self.resolve(&r.ty));
            let unsigned = |t: &Ty| matches!(t, Ty::Prim(Prim::U64));
            let signed = |t: &Ty| matches!(t, Ty::Prim(p) if p.is_int() && *p != Prim::U64 && !p.name().starts_with('u'));
            if (unsigned(&lt) && signed(&rt)) || (signed(&lt) && unsigned(&rt)) {
                let widen = |this: &mut Self, e: hir::Expr| {
                    if matches!(this.resolve(&e.ty), Ty::Prim(Prim::I64)) {
                        e
                    } else {
                        this.std_call_expr("math", "to_int", vec![e], span)
                    }
                };
                (widen(self, l), widen(self, r))
            } else {
                (l, r)
            }
        };
        let compatible = self.unify(&l.ty, &r.ty);
        let mut reported = !compatible;
        if !compatible {
            let (lt, rt) = (self.resolve(&l.ty), self.resolve(&r.ty));
            let mut diag = Diagnostic::error(
                span.clone(),
                format!("mismatched operand types: `{lt}` and `{rt}`"),
            )
            .with_label(l.span.clone(), format!("this is `{lt}`"))
            .with_label(r.span.clone(), format!("this is `{rt}`"));
            // A text and something else: what was meant is most often a value in a text.
            if (lt == Ty::str()) != (rt == Ty::str()) {
                diag = diag.with_note(if op == Rem && lt == Ty::str() {
                    "`%` does not format a text; write an f-string: `f\"{n} items\"`"
                } else {
                    "to put a value in a text, write an f-string, `f\"n={x}\"`, or turn it into text with `str(x)`"
                });
            }
            self.diags.push(diag);
        }
        let is_num = |t: &Ty| {
            matches!(t, Ty::Prim(p) if p.is_numeric())
                || matches!(t, Ty::IntVar(_) | Ty::FloatVar(_) | Ty::Unknown)
        };
        let ty = match op {
            Add | Sub | Mul | Div | Rem => {
                let string_concat = op == Add && l.ty == Ty::str();
                if compatible && !is_num(&l.ty) && !string_concat {
                    self.err(
                        span.clone(),
                        format!("cannot apply arithmetic to `{}`", l.ty),
                    );
                    reported = true;
                }
                // After an error the result is unknown, so it is not reported a second time.
                if reported {
                    Ty::Unknown
                } else if l.ty == Ty::Unknown {
                    r.ty.clone()
                } else {
                    l.ty.clone()
                }
            }
            BitAnd | BitOr | BitXor | Shl | Shr => {
                let is_int = |t: &Ty| {
                    matches!(t, Ty::Prim(p) if p.is_int())
                        || matches!(t, Ty::IntVar(_) | Ty::Unknown)
                };
                if compatible && !is_int(&l.ty) {
                    self.err(
                        span.clone(),
                        format!("bit operations need integers, found `{}`", l.ty),
                    );
                    reported = true;
                }
                if reported { Ty::Unknown } else { l.ty.clone() }
            }
            Lt | LtEq | Gt | GtEq => {
                let unit_enum = matches!(&l.ty, Ty::Enum(name)
                    if self.enums.get(name).is_some_and(|vs| vs.iter().all(|(_, f)| f.is_empty())));
                if compatible && !is_num(&l.ty) && l.ty != Ty::str() && !unit_enum {
                    self.err(
                        span.clone(),
                        format!("cannot order values of type `{}`", l.ty),
                    );
                }
                Ty::bool()
            }
            Eq | NotEq => Ty::bool(),
            And | Or => {
                for side in [&l, &r] {
                    if !Ty::bool().accepts(&side.ty) {
                        self.err(
                            side.span.clone(),
                            format!("expected `Bool`, found `{}`", side.ty),
                        );
                    }
                }
                Ty::bool()
            }
        };
        Self::mk(
            hir::ExprKind::Binary {
                op,
                lhs: Box::new(l),
                rhs: Box::new(r),
            },
            ty,
            span,
        )
    }

    /// Which instance of the generic struct `base` a literal builds: the expected type, the
    /// enclosing `impl`, or what its field values say.
    fn generic_struct_instance(
        &mut self,
        base: &str,
        fields: &[(ast::Ident, ast::Expr)],
        expected: Option<&Ty>,
        span: &Span,
    ) -> String {
        let of_base =
            |this: &Self, k: &str| this.instance_args.get(k).is_some_and(|(b, _)| b == base);
        if let Some(Ty::Struct(k)) = expected.map(|t| self.resolve(t))
            && of_base(self, &k)
        {
            return k;
        }
        if let Some(k) = self.impl_ty.clone()
            && of_base(self, &k)
        {
            return k;
        }
        let decl = self.generic_structs[base].clone();
        let param_types: HashMap<String, Ty> = decl
            .generics
            .iter()
            .map(|g| (g.name.node.clone(), Ty::Param(g.name.node.clone())))
            .collect();
        let saved = std::mem::replace(&mut self.type_params, param_types);
        let declared: Vec<(String, Ty)> = decl
            .fields
            .iter()
            .map(|f| (f.name.node.clone(), self.resolve_type(&f.ty)))
            .collect();
        self.type_params = saved;
        let mut bind = HashMap::new();
        let keep = self.diags.len();
        for (fname, value) in fields {
            if let Some((_, d)) = declared.iter().find(|(n, _)| *n == fname.node) {
                let e = self.expr(value, None);
                self.infer_params(d, &e.ty, &mut bind);
            }
        }
        self.diags.truncate(keep);
        let mut args = Vec::new();
        for g in &decl.generics {
            match bind.get(&g.name.node) {
                Some(t) => args.push(t.clone()),
                None => {
                    self.err(
                        span.clone(),
                        format!(
                            "cannot infer the type parameter `{}` of `{base}`: add a type annotation",
                            g.name.node
                        ),
                    );
                    return base.to_string();
                }
            }
        }
        match self.instantiate_adt(base, args, span) {
            Ty::Struct(k) => k,
            _ => base.to_string(),
        }
    }

    /// Which instance of the generic enum `base` a variant builds: the expected type, the
    /// enclosing `impl`, or what the variant's values say.
    fn generic_enum_instance(
        &mut self,
        base: &str,
        variant: &ast::Ident,
        args: &[ast::Expr],
        expected: Option<&Ty>,
        span: &Span,
    ) -> String {
        let of_base =
            |this: &Self, k: &str| this.instance_args.get(k).is_some_and(|(b, _)| b == base);
        if let Some(Ty::Enum(k)) = expected.map(|t| self.resolve(t))
            && of_base(self, &k)
        {
            return k;
        }
        if let Some(k) = self.impl_ty.clone()
            && of_base(self, &k)
        {
            return k;
        }
        let decl = self.generic_enums[base].clone();
        let param_types: HashMap<String, Ty> = decl
            .generics
            .iter()
            .map(|g| (g.name.node.clone(), Ty::Param(g.name.node.clone())))
            .collect();
        let saved = std::mem::replace(&mut self.type_params, param_types);
        let declared: Vec<Ty> = decl
            .variants
            .iter()
            .find(|v| v.name.node == variant.node)
            .map(|v| v.fields.iter().map(|t| self.resolve_type(t)).collect())
            .unwrap_or_default();
        self.type_params = saved;
        let mut bind = HashMap::new();
        let keep = self.diags.len();
        for (a, d) in args.iter().zip(&declared) {
            let e = self.expr(a, None);
            self.infer_params(d, &e.ty, &mut bind);
        }
        self.diags.truncate(keep);
        let mut targs = Vec::new();
        for g in &decl.generics {
            match bind.get(&g.name.node) {
                Some(t) => targs.push(t.clone()),
                None => {
                    self.err(
                        span.clone(),
                        format!(
                            "cannot infer the type parameter `{}` of `{base}`: add a type annotation",
                            g.name.node
                        ),
                    );
                    return base.to_string();
                }
            }
        }
        match self.instantiate_adt(base, targs, span) {
            Ty::Enum(k) => k,
            _ => base.to_string(),
        }
    }

    /// Pin still-free literal variables without turning open `Infer` variables into `Unknown`.
    fn default_literals(&mut self, ty: &Ty) -> Ty {
        match self.resolve(ty) {
            Ty::IntVar(v) => self.finalize_ty(&Ty::IntVar(v)),
            Ty::FloatVar(v) => self.finalize_ty(&Ty::FloatVar(v)),
            Ty::Vec(t) => Ty::Vec(Box::new(self.default_literals(&t))),
            Ty::Option(t) => Ty::Option(Box::new(self.default_literals(&t))),
            Ty::Task(t) => Ty::Task(Box::new(self.default_literals(&t))),
            Ty::Cache(t) => Ty::Cache(Box::new(self.default_literals(&t))),
            Ty::Set(t) => Ty::Set(Box::new(self.default_literals(&t))),
            Ty::Tuple(items) => Ty::Tuple(items.iter().map(|t| self.default_literals(t)).collect()),
            Ty::Map(k, v) => Ty::Map(
                Box::new(self.default_literals(&k)),
                Box::new(self.default_literals(&v)),
            ),
            Ty::Result(a, b) => Ty::Result(
                Box::new(self.default_literals(&a)),
                Box::new(self.default_literals(&b)),
            ),
            Ty::Fn(ps, r) => Ty::Fn(
                ps.iter().map(|t| self.default_literals(t)).collect(),
                Box::new(self.default_literals(&r)),
            ),
            other => other,
        }
    }

    /// `Pair(p: e.1, y: labels[e.0])` with no `type Pair`: synthesise a structural record named
    /// by the constructor tag, with its field list registered in `struct_fields` and `anon_structs`
    /// so `.p` / `.y` and native lowering see the exact same HIR as a declared `type` (RFC 0056 §5).
    fn structural_record(
        &mut self,
        name: &str,
        fields: &[(ast::Ident, ast::Expr)],
        span: &Span,
    ) -> hir::Expr {
        let mut seen = HashSet::new();
        let mut decl: Vec<(String, Ty)> = Vec::new();
        let mut out: Vec<(String, hir::Expr)> = Vec::new();
        for (fname, value) in fields {
            if !seen.insert(fname.node.clone()) {
                self.err(
                    fname.span.clone(),
                    format!(
                        "E-RECORD-FIELDS: duplicate field `{}` in structural record `{name}`",
                        fname.node
                    ),
                );
                continue;
            }
            let v = self.expr(value, None);
            let ty = self.default_literals(&v.ty);
            decl.push((fname.node.clone(), ty));
            out.push((fname.node.clone(), v));
        }
        let decl_resolved: Vec<(String, Ty)> = decl
            .iter()
            .map(|(n, t)| (n.clone(), self.resolve(t)))
            .collect();
        if let Some(first_span) = self.structural_records.get(name).cloned() {
            let prev: Vec<(String, Ty)> = self
                .struct_fields
                .get(name)
                .cloned()
                .unwrap_or_default()
                .iter()
                .map(|(n, t)| (n.clone(), self.resolve(t)))
                .collect();
            let both_known = prev.iter().all(|(_, t)| !Self::has_open_ty(t))
                && decl_resolved.iter().all(|(_, t)| !Self::has_open_ty(t));
            let nullability_only = prev != decl_resolved
                && prev.len() == decl_resolved.len()
                && prev
                    .iter()
                    .zip(&decl_resolved)
                    .all(|((_, a), (_, b))| a == b || Self::nullable_pair(a, b));
            if prev != decl_resolved && both_known && !nullability_only {
                let conflict = InferConflict::Record(
                    name.to_string(),
                    prev.clone(),
                    decl_resolved,
                    span.clone(),
                );
                if !self.infer_conflicts.contains(&conflict) {
                    self.infer_conflicts.push(conflict);
                }
                let _ = first_span;
            } else {
                // A later probe must never replace a known field type with `Unknown` or an open
                // inference variable.
                let merged: Vec<(String, Ty)> = prev
                    .iter()
                    .map(|(n, old)| {
                        let new = decl_resolved
                            .iter()
                            .find(|(n2, _)| n2 == n)
                            .map(|(_, t)| t.clone())
                            .unwrap_or(Ty::Unknown);
                        let ty = self.merge_field_ty(old, &new);
                        (n.clone(), ty)
                    })
                    .collect();
                self.struct_fields.insert(name.to_string(), merged.clone());
                if let Some(def) = self.anon_structs.iter_mut().find(|s| s.name == name) {
                    def.fields = merged;
                }
            }
        } else {
            self.structural_records
                .insert(name.to_string(), span.clone());
            self.struct_fields.insert(name.to_string(), decl.clone());
            self.anon_structs.push(hir::StructDef {
                name: name.to_string(),
                name_span: span.start..span.start + name.len(),
                is_pub: false,
                fields: decl,
                defaults: Vec::new(),
                span: span.clone(),
            });
        }
        let final_fields = self.struct_fields.get(name).cloned().unwrap_or_default();
        for (fname, value) in &mut out {
            let field_ty = final_fields
                .iter()
                .find(|(n, _)| n == fname)
                .map(|(_, ty)| self.resolve(ty));
            if let Some(Ty::Option(_)) = field_ty
                && !matches!(value.ty, Ty::Option(_) | Ty::Unknown | Ty::Never)
            {
                let ty = Ty::Option(Box::new(value.ty.clone()));
                let span = value.span.clone();
                let inner =
                    std::mem::replace(value, Self::mk(hir::ExprKind::Error, Ty::Unknown, &span));
                *value = Self::mk(
                    hir::ExprKind::EnumCtor {
                        enum_name: "Option".into(),
                        variant: "Some".into(),
                        args: vec![inner],
                    },
                    ty,
                    &span,
                );
            }
        }
        Self::mk(
            hir::ExprKind::StructLit {
                name: name.to_string(),
                fields: out,
            },
            Ty::Struct(name.to_string()),
            span,
        )
    }

    fn struct_lit(
        &mut self,
        path: &[ast::Ident],
        fields: &[(ast::Ident, ast::Expr)],
        expected: Option<&Ty>,
        span: &Span,
    ) -> hir::Expr {
        // `Shape.Rect(w: 1.0, h: 2.0)`: a variant with named values.
        if path.len() == 2 {
            let first = if path[0].node == "Self" {
                self.impl_ty.clone().unwrap_or_default()
            } else {
                path[0].node.clone()
            };
            let is_variant = self
                .enums
                .get(&first)
                .is_some_and(|vs| vs.iter().any(|(v, _)| *v == path[1].node))
                || self
                    .generic_enums
                    .get(&first)
                    .is_some_and(|en| en.variants.iter().any(|v| v.name.node == path[1].node));
            if is_variant {
                let Some(args) = self.order_variant_args(&first, &path[1], fields, span) else {
                    for (_, e) in fields {
                        let _ = self.expr(e, None);
                    }
                    return Self::mk(hir::ExprKind::Error, Ty::Unknown, span);
                };
                let callee = ast::Expr {
                    node: ast::ExprKind::Path(path.to_vec()),
                    span: span.clone(),
                };
                return self.call(&callee, &args, expected, span);
            }
        }
        let mut name = path
            .iter()
            .map(|i| i.node.as_str())
            .collect::<Vec<_>>()
            .join("::");
        if name == "Self"
            && let Some(t) = &self.impl_ty
        {
            name = t.clone();
        }
        if self.generic_structs.contains_key(&name) {
            name = self.generic_struct_instance(&name, fields, expected, span);
        }
        // RFC 0056 §5: a constructor with no declared `type Name` builds a structural record.
        if path.len() == 1
            && self.lookup_local(&name).is_none()
            && !self.enums.contains_key(&name)
            && !self.generic_structs.contains_key(&name)
            && !self.generic_enums.contains_key(&name)
            && !self.aliases.contains_key(&name)
            && !self.traits.contains_key(&name)
            && !telvax_ast::is_std_module(&name)
            && (self.structural_records.contains_key(&name)
                || (!self.struct_fields.contains_key(&name)
                    && expected.is_none_or(|e| matches!(e, Ty::Unknown | Ty::Never))))
        {
            return self.structural_record(&name, fields, span);
        }
        let Some(decl) = self.struct_fields.get(&name).cloned() else {
            if !self.generic_structs.contains_key(&name) {
                self.err(span.clone(), format!("cannot find type `{name}`"));
            }
            for (_, e) in fields {
                let _ = self.expr(e, None);
            }
            return Self::mk(hir::ExprKind::Error, Ty::Unknown, span);
        };
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for (fname, value) in fields {
            let want = decl
                .iter()
                .find(|(n, _)| *n == fname.node)
                .map(|(_, t)| t.clone());
            if want.is_none() {
                self.err(
                    fname.span.clone(),
                    format!("type `{name}` has no field `{}`", fname.node),
                );
            }
            if !seen.insert(fname.node.clone()) {
                self.err(
                    fname.span.clone(),
                    format!("field `{}` given twice", fname.node),
                );
            }
            let v = self.expr(value, want.as_ref());
            let v = match &want {
                Some(w) => self.coerce(v, w),
                None => v,
            };
            out.push((fname.node.clone(), v));
        }
        let missing: Vec<_> = decl
            .iter()
            .filter(|(n, _)| !seen.contains(n))
            .map(|(n, _)| format!("`{n}`"))
            .collect();
        if !missing.is_empty() {
            self.err(
                span.clone(),
                format!("missing field(s) in `{name}`: {}", missing.join(", ")),
            );
        }
        Self::mk(
            hir::ExprKind::StructLit {
                name: name.clone(),
                fields: out,
            },
            Ty::Struct(name),
            span,
        )
    }
}

/// The options of a `serve:` block and what each takes.
const SERVE_OPTIONS: [(&str, &str); 14] = [
    ("metrics", "True or False"),
    ("log_format", "\"json\" or \"text\""),
    ("log_level", "\"debug\", \"info\", \"warn\" or \"error\""),
    ("cors", "origins separated by commas, or \"*\""),
    ("rate_limit", "a count and a unit, such as \"100/min\""),
    ("security_headers", "True or False"),
    ("process_time_header", "True or False"),
    ("trust_proxy", "True or False"),
    ("shutdown_wait", "a number of seconds"),
    ("error_format", "\"telvax\" or \"detail\""),
    ("on_start", "a list of function names, such as [init_db]"),
    ("on_error", "a list of function names, such as [report]"),
    ("static", "a folder of files, such as \"public\""),
    (
        "middleware",
        "a list of `@middleware` function names, such as [admin_only]",
    ),
];

/// Whether a text is what an option of `serve:` takes, as the flag would read it. A `True or False`
/// option takes `1`, `true`, `0` or `false`, and a number of seconds a whole number: the form of an
/// environment variable.
fn serve_env_text_ok(text: &str, kind: &str) -> bool {
    match kind {
        "True or False" => matches!(text, "1" | "true" | "0" | "false"),
        "a number of seconds" => text.trim().parse::<u64>().is_ok(),
        "\"json\" or \"text\"" => text == "json" || text == "text",
        "\"debug\", \"info\", \"warn\" or \"error\"" => {
            matches!(text, "debug" | "info" | "warn" | "error")
        }
        "\"telvax\" or \"detail\"" => text == "telvax" || text == "detail",
        "a count and a unit, such as \"100/min\"" => valid_rate_limit(text),
        "origins separated by commas, or \"*\"" => true,
        "a folder of files, such as \"public\"" => !text.trim().is_empty(),
        _ => false,
    }
}

/// `100/min`: a count above zero, then `s`, `sec`, `second`, `m`, `min`, `minute`, `h` or `hour`.
fn valid_rate_limit(spec: &str) -> bool {
    let Some((count, unit)) = spec.split_once('/') else {
        return false;
    };
    matches!(
        unit,
        "s" | "sec" | "second" | "m" | "min" | "minute" | "h" | "hour"
    ) && count.trim().parse::<u32>().is_ok_and(|n| n > 0)
}

/// The value of a default written as a literal, or as the name of a top-level constant whose value is one
/// (`fn main(n: Int = LIMIT)` with `let LIMIT = 10`). Other defaults are not known before the program runs.
fn constant_default(
    e: &ast::Expr,
    constants: &HashMap<String, hir::FieldDefault>,
) -> Option<hir::FieldDefault> {
    match &e.node {
        ast::ExprKind::Path(names) if names.len() == 1 => constants.get(&names[0].node).cloned(),
        _ => literal_default(e),
    }
}

/// The value of a default written as a literal (`5`, `-1`, `"en"`, `True`); other defaults are
/// not known before the program runs.
fn literal_default(e: &ast::Expr) -> Option<hir::FieldDefault> {
    match &e.node {
        ast::ExprKind::Lit(ast::Lit::Int(n)) => i64::try_from(*n).ok().map(hir::FieldDefault::Int),
        ast::ExprKind::Lit(ast::Lit::Float(x)) => Some(hir::FieldDefault::Float(*x)),
        ast::ExprKind::Lit(ast::Lit::Bool(b)) => Some(hir::FieldDefault::Bool(*b)),
        ast::ExprKind::Lit(ast::Lit::Str(s)) => Some(hir::FieldDefault::Text(s.clone())),
        ast::ExprKind::Unary {
            op: ast::UnOp::Neg,
            expr,
        } => match literal_default(expr)? {
            hir::FieldDefault::Int(n) => Some(hir::FieldDefault::Int(-n)),
            hir::FieldDefault::Float(x) => Some(hir::FieldDefault::Float(-x)),
            _ => None,
        },
        _ => None,
    }
}
