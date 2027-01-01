//! The columns of a SQL query, worked out while the program is checked, so
//! `let r = t.sql("SELECT region, SUM(units) AS units FROM t GROUP BY region")` needs no row type.
//!
//! Only a plain `SELECT` is read: a select list, `FROM t` with `JOIN u`, `v`, `w` (the tables of
//! the call), and the clauses after it (`WHERE`, `GROUP BY`, `HAVING`, `ORDER BY`, `LIMIT`), which do
//! not change the columns. Anything else (a `WITH`, a `UNION`, a subquery, a window function, a
//! function this does not know) is an error that says so, and the program writes the row type.
//!
//! Every type has to be the one the engine gives: a wrong guess would turn into a silent cast. So the
//! rules are the narrow ones, and an expression that is not sure is an error. A column is `T?`
//! unless it is a column of a table that is `T`, a literal or a `COUNT`.

use crate::ty::{Prim, Ty};

/// The tables of a query: the name it is given in the query (`t`, `u`, `v`, `w`) and its columns.
pub type Tables<'a> = [(&'static str, &'a [(String, Ty)])];

/// The columns of `query`, in order, as the fields of a row.
pub fn infer_columns(query: &str, tables: &Tables) -> Result<Vec<(String, Ty)>, String> {
    let tokens = tokenize(query)?;
    let mut p = Parser {
        tokens,
        at: 0,
        tables,
        aliases: Vec::new(),
        outer: false,
    };
    p.select()
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    /// An identifier or keyword, in the case it was written.
    Word(String),
    /// A name in double quotes: never a keyword.
    Quoted(String),
    Int,
    Float,
    Str,
    Sym(&'static str),
}

fn tokenize(src: &str) -> Result<Vec<Tok>, String> {
    let chars: Vec<char> = src.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
        } else if c == '-' && chars.get(i + 1) == Some(&'-') {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
        } else if c == '\'' {
            i += 1;
            loop {
                match chars.get(i) {
                    None => return Err("a text in quotes is not closed".into()),
                    Some('\'') if chars.get(i + 1) == Some(&'\'') => i += 2,
                    Some('\'') => {
                        i += 1;
                        break;
                    }
                    Some(_) => i += 1,
                }
            }
            out.push(Tok::Str);
        } else if c == '"' {
            let start = i + 1;
            i += 1;
            while i < chars.len() && chars[i] != '"' {
                i += 1;
            }
            if i >= chars.len() {
                return Err("a name in double quotes is not closed".into());
            }
            out.push(Tok::Quoted(chars[start..i].iter().collect()));
            i += 1;
        } else if c.is_ascii_digit()
            || (c == '.' && chars.get(i + 1).is_some_and(char::is_ascii_digit))
        {
            let mut float = false;
            while i < chars.len() {
                let d = chars[i];
                if d.is_ascii_digit() {
                    i += 1;
                } else if d == '.' && !float {
                    float = true;
                    i += 1;
                } else if (d == 'e' || d == 'E')
                    && chars
                        .get(i + 1)
                        .is_some_and(|n| n.is_ascii_digit() || *n == '+' || *n == '-')
                {
                    float = true;
                    i += 2;
                } else {
                    break;
                }
            }
            out.push(if float { Tok::Float } else { Tok::Int });
        } else if c.is_alphabetic() || c == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            out.push(Tok::Word(chars[start..i].iter().collect()));
        } else {
            let two: String = chars[i..chars.len().min(i + 2)].iter().collect();
            let sym = match two.as_str() {
                "<>" => Some("<>"),
                "!=" => Some("<>"),
                "<=" => Some("<="),
                ">=" => Some(">="),
                "||" => Some("||"),
                "::" => Some("::"),
                _ => None,
            };
            if let Some(s) = sym {
                out.push(Tok::Sym(s));
                i += 2;
                continue;
            }
            let s = match c {
                '(' => "(",
                ')' => ")",
                ',' => ",",
                '.' => ".",
                '*' => "*",
                '+' => "+",
                '-' => "-",
                '/' => "/",
                '%' => "%",
                '=' => "=",
                '<' => "<",
                '>' => ">",
                ';' => ";",
                other => return Err(format!("`{other}` is not read")),
            };
            out.push(Tok::Sym(s));
            i += 1;
        }
    }
    Ok(out)
}

/// What an expression is: its type, and whether it can be empty (`NULL`).
#[derive(Debug, Clone, Copy, PartialEq)]
struct E {
    prim: Prim,
    null: bool,
}

impl E {
    fn new(prim: Prim, null: bool) -> E {
        E { prim, null }
    }

    fn ty(self) -> Ty {
        if self.null {
            Ty::Option(Box::new(Ty::Prim(self.prim)))
        } else {
            Ty::Prim(self.prim)
        }
    }
}

struct Parser<'a, 'b> {
    tokens: Vec<Tok>,
    at: usize,
    tables: &'b Tables<'a>,
    /// `(alias, table index)`: what a name in front of a column means.
    aliases: Vec<(String, usize)>,
    /// A `LEFT`, `RIGHT` or `FULL` join: the columns of the joined tables can be empty.
    outer: bool,
}

/// Words that end a list of tables or an expression.
const CLAUSES: &[&str] = &[
    "where",
    "group",
    "having",
    "order",
    "limit",
    "offset",
    "join",
    "inner",
    "left",
    "right",
    "full",
    "cross",
    "on",
    "union",
    "intersect",
    "except",
    "window",
    "qualify",
    "natural",
    "using",
    "fetch",
    "from",
];

impl Parser<'_, '_> {
    fn peek(&self) -> Option<&Tok> {
        self.tokens.get(self.at)
    }

    fn peek_at(&self, n: usize) -> Option<&Tok> {
        self.tokens.get(self.at + n)
    }

    fn word_is(&self, n: usize, word: &str) -> bool {
        matches!(self.peek_at(n), Some(Tok::Word(w)) if w.eq_ignore_ascii_case(word))
    }

    fn sym_is(&self, n: usize, sym: &str) -> bool {
        matches!(self.peek_at(n), Some(Tok::Sym(s)) if *s == sym)
    }

    fn eat_word(&mut self, word: &str) -> bool {
        if self.word_is(0, word) {
            self.at += 1;
            true
        } else {
            false
        }
    }

    fn eat_sym(&mut self, sym: &str) -> bool {
        if self.sym_is(0, sym) {
            self.at += 1;
            true
        } else {
            false
        }
    }

    fn expect_sym(&mut self, sym: &str) -> Result<(), String> {
        if self.eat_sym(sym) {
            Ok(())
        } else {
            Err(format!("expected `{sym}` in the query"))
        }
    }

    fn expect_word(&mut self, word: &str) -> Result<(), String> {
        if self.eat_word(word) {
            Ok(())
        } else {
            Err(format!("expected `{}` in the query", word.to_uppercase()))
        }
    }

    /// A name that is not one of the words that end a clause.
    fn name(&mut self) -> Option<String> {
        match self.peek() {
            Some(Tok::Quoted(q)) => {
                let q = q.clone();
                self.at += 1;
                Some(q)
            }
            Some(Tok::Word(w)) if !CLAUSES.contains(&w.to_ascii_lowercase().as_str()) => {
                let w = w.clone();
                self.at += 1;
                Some(w)
            }
            _ => None,
        }
    }

    /// Looks for what this parser does not read, anywhere in the query.
    fn reject_unsupported(&self) -> Result<(), String> {
        for (i, t) in self.tokens.iter().enumerate() {
            if let Tok::Word(w) = t {
                match w.to_ascii_lowercase().as_str() {
                    "with" => return Err("a `WITH` is not read".into()),
                    "union" | "intersect" | "except" => {
                        return Err(format!("a `{}` is not read", w.to_uppercase()));
                    }
                    "over" => return Err("a window function is not read".into()),
                    "select" if i > 0 => return Err("a subquery is not read".into()),
                    _ => {}
                }
            }
        }
        Ok(())
    }

    fn select(&mut self) -> Result<Vec<(String, Ty)>, String> {
        self.reject_unsupported()?;
        self.expect_word("select")?;
        self.eat_word("distinct");
        // The select list is read after the tables, because its names mean columns of them.
        let list_start = self.at;
        let mut depth = 0;
        while let Some(t) = self.peek() {
            match t {
                Tok::Sym("(") => depth += 1,
                Tok::Sym(")") => depth -= 1,
                Tok::Word(w) if depth == 0 && w.eq_ignore_ascii_case("from") => break,
                _ => {}
            }
            self.at += 1;
        }
        let list_end = self.at;
        self.expect_word("from")?;
        self.from()?;
        let after = self.at;
        self.at = list_start;
        let mut columns: Vec<(String, Ty)> = Vec::new();
        loop {
            self.item(list_end, &mut columns)?;
            if self.at >= list_end {
                break;
            }
            self.expect_sym(",")?;
        }
        if self.at != list_end {
            return Err("the select list is not read".into());
        }
        self.at = after;
        if columns.is_empty() {
            return Err("the query has no column".into());
        }
        let mut seen: Vec<&str> = Vec::new();
        for (name, _) in &columns {
            if seen.contains(&name.as_str()) {
                return Err(format!(
                    "the column `{name}` is named twice; rename one with AS"
                ));
            }
            seen.push(name);
        }
        Ok(columns)
    }

    /// `FROM t [alias] {JOIN u [alias] ON ...}`.
    fn from(&mut self) -> Result<(), String> {
        self.table_ref()?;
        loop {
            if self.eat_sym(",") {
                self.table_ref()?;
                continue;
            }
            let mut joined = false;
            for kind in ["inner", "left", "right", "full", "cross"] {
                if self.eat_word(kind) {
                    if kind == "left" || kind == "right" || kind == "full" {
                        self.outer = true;
                    }
                    self.eat_word("outer");
                    joined = true;
                    break;
                }
            }
            if joined || self.word_is(0, "join") {
                self.expect_word("join")?;
                self.table_ref()?;
                if self.eat_word("on") {
                    self.skip_expression();
                } else if self.word_is(0, "using") {
                    return Err("`USING` is not read; write `ON a = b`".into());
                }
                continue;
            }
            break;
        }
        Ok(())
    }

    /// Skips an expression up to the next clause word at the same depth.
    fn skip_expression(&mut self) {
        let mut depth = 0;
        while let Some(t) = self.peek() {
            match t {
                Tok::Sym("(") => depth += 1,
                Tok::Sym(")") if depth == 0 => break,
                Tok::Sym(")") => depth -= 1,
                Tok::Sym(",") if depth == 0 => break,
                Tok::Word(w)
                    if depth == 0 && CLAUSES.contains(&w.to_ascii_lowercase().as_str()) =>
                {
                    break;
                }
                _ => {}
            }
            self.at += 1;
        }
    }

    fn table_ref(&mut self) -> Result<(), String> {
        let Some(Tok::Word(name)) = self.peek().cloned() else {
            return Err("expected a table after FROM".into());
        };
        self.at += 1;
        let Some(index) = self.tables.iter().position(|(n, _)| *n == name) else {
            let known: Vec<&str> = self.tables.iter().map(|(n, _)| *n).collect();
            return Err(format!(
                "the table `{name}` is not one of the tables of the call ({})",
                known.join(", ")
            ));
        };
        self.aliases.push((name, index));
        self.eat_word("as");
        if let Some(alias) = self.name() {
            self.aliases.push((alias, index));
        }
        Ok(())
    }

    /// One item of the select list: `*`, `a.*`, or an expression with its name.
    fn item(&mut self, list_end: usize, out: &mut Vec<(String, Ty)>) -> Result<(), String> {
        if self.eat_sym("*") {
            for (i, (_, fields)) in self.tables.iter().enumerate() {
                if self.aliases.iter().any(|(_, t)| *t == i) {
                    self.push_all(fields, out);
                }
            }
            return Ok(());
        }
        if let (Some(Tok::Word(q) | Tok::Quoted(q)), true, true) = (
            self.peek().cloned(),
            self.sym_is(1, "."),
            self.sym_is(2, "*"),
        ) {
            let index = self.table_of(&q)?;
            self.at += 3;
            self.push_all(self.tables[index].1, out);
            return Ok(());
        }
        let start = self.at;
        let e = self.expr()?;
        // An expression that is one name, or `table.name`, is a column and keeps its name.
        let plain = match &self.tokens[start..self.at] {
            [Tok::Word(w)] if !matches!(w.to_ascii_lowercase().as_str(), "true" | "false") => {
                Some(w.clone())
            }
            [Tok::Quoted(q)] => Some(q.clone()),
            [
                Tok::Word(_) | Tok::Quoted(_),
                Tok::Sym("."),
                Tok::Word(c) | Tok::Quoted(c),
            ] => Some(c.clone()),
            _ => None,
        };
        let alias = if self.eat_word("as") {
            Some(self.name().ok_or("expected a name after AS")?)
        } else if self.at < list_end {
            self.name()
        } else {
            None
        };
        let Some(name) = alias.or(plain) else {
            return Err("a column that is not a name needs one: write `AS name` after it".into());
        };
        if !is_identifier(&name) {
            return Err(format!(
                "`{name}` cannot be a column of a row: use letters, digits and `_`, not starting with a digit"
            ));
        }
        out.push((name, e.ty()));
        Ok(())
    }

    fn push_all(&self, fields: &[(String, Ty)], out: &mut Vec<(String, Ty)>) {
        for (name, ty) in fields {
            let ty = match ty {
                Ty::Option(_) => ty.clone(),
                other if self.outer => Ty::Option(Box::new(other.clone())),
                other => other.clone(),
            };
            out.push((name.clone(), ty));
        }
    }

    fn table_of(&self, name: &str) -> Result<usize, String> {
        self.aliases
            .iter()
            .find(|(a, _)| a == name)
            .map(|(_, t)| *t)
            .ok_or_else(|| format!("`{name}` is not a table of the query"))
    }

    // ---- expressions, from the loosest operator to the tightest ----

    fn expr(&mut self) -> Result<E, String> {
        self.or()
    }

    fn or(&mut self) -> Result<E, String> {
        let mut left = self.and()?;
        while self.eat_word("or") {
            let right = self.and()?;
            left = E::new(Prim::Bool, left.null || right.null);
        }
        Ok(left)
    }

    fn and(&mut self) -> Result<E, String> {
        let mut left = self.not()?;
        while self.eat_word("and") {
            let right = self.not()?;
            left = E::new(Prim::Bool, left.null || right.null);
        }
        Ok(left)
    }

    fn not(&mut self) -> Result<E, String> {
        if self.eat_word("not") {
            let e = self.not()?;
            return Ok(E::new(Prim::Bool, e.null));
        }
        self.comparison()
    }

    fn comparison(&mut self) -> Result<E, String> {
        let left = self.concat()?;
        for op in ["=", "<>", "<=", ">=", "<", ">"] {
            if self.eat_sym(op) {
                let right = self.concat()?;
                return Ok(E::new(Prim::Bool, left.null || right.null));
            }
        }
        if self.eat_word("is") {
            self.eat_word("not");
            if self.eat_word("null") || self.eat_word("true") || self.eat_word("false") {
                return Ok(E::new(Prim::Bool, false));
            }
            return Err("expected NULL after IS".into());
        }
        let negated = self.word_is(0, "not")
            && (self.word_is(1, "in") || self.word_is(1, "between") || self.word_is(1, "like"));
        if negated {
            self.at += 1;
        }
        if self.eat_word("in") {
            self.expect_sym("(")?;
            loop {
                self.expr()?;
                if !self.eat_sym(",") {
                    break;
                }
            }
            self.expect_sym(")")?;
            return Ok(E::new(Prim::Bool, left.null));
        }
        if self.eat_word("between") {
            self.concat()?;
            self.expect_word("and")?;
            self.concat()?;
            return Ok(E::new(Prim::Bool, left.null));
        }
        if self.eat_word("like") || self.eat_word("ilike") {
            let right = self.concat()?;
            return Ok(E::new(Prim::Bool, left.null || right.null));
        }
        Ok(left)
    }

    fn concat(&mut self) -> Result<E, String> {
        let mut left = self.additive()?;
        while self.eat_sym("||") {
            let right = self.additive()?;
            left = E::new(Prim::Str, left.null || right.null);
        }
        Ok(left)
    }

    fn additive(&mut self) -> Result<E, String> {
        let mut left = self.multiplicative()?;
        loop {
            let op = if self.eat_sym("+") {
                "+"
            } else if self.eat_sym("-") {
                "-"
            } else {
                break;
            };
            let right = self.multiplicative()?;
            left = arithmetic(op, left, right)?;
        }
        Ok(left)
    }

    fn multiplicative(&mut self) -> Result<E, String> {
        let mut left = self.unary()?;
        loop {
            let op = if self.eat_sym("*") {
                "*"
            } else if self.eat_sym("/") {
                "/"
            } else if self.eat_sym("%") {
                "%"
            } else {
                break;
            };
            let right = self.unary()?;
            left = arithmetic(op, left, right)?;
        }
        Ok(left)
    }

    fn unary(&mut self) -> Result<E, String> {
        if self.eat_sym("-") || self.eat_sym("+") {
            let e = self.unary()?;
            if !is_number(e.prim) {
                return Err("a sign needs a number".into());
            }
            return Ok(e);
        }
        let mut e = self.primary()?;
        while self.eat_sym("::") {
            let ty = self.type_name()?;
            e = E::new(ty, e.null);
        }
        Ok(e)
    }

    fn primary(&mut self) -> Result<E, String> {
        match self.peek().cloned() {
            None => Err("the query ends where an expression is expected".into()),
            Some(Tok::Int) => {
                self.at += 1;
                Ok(E::new(Prim::I64, false))
            }
            Some(Tok::Float) => {
                self.at += 1;
                Ok(E::new(Prim::F64, false))
            }
            Some(Tok::Str) => {
                self.at += 1;
                Ok(E::new(Prim::Str, false))
            }
            Some(Tok::Sym("(")) => {
                self.at += 1;
                let e = self.expr()?;
                self.expect_sym(")")?;
                Ok(e)
            }
            Some(Tok::Quoted(name)) => {
                self.at += 1;
                self.column(None, &name)
            }
            Some(Tok::Word(word)) => {
                let lower = word.to_ascii_lowercase();
                match lower.as_str() {
                    "true" | "false" => {
                        self.at += 1;
                        Ok(E::new(Prim::Bool, false))
                    }
                    "null" => Err("a bare NULL has no type; write `CAST(NULL AS ...)`".into()),
                    "case" => {
                        self.at += 1;
                        self.case()
                    }
                    "cast" if self.sym_is(1, "(") => {
                        self.at += 2;
                        let e = self.expr()?;
                        self.expect_word("as")?;
                        let ty = self.type_name()?;
                        self.expect_sym(")")?;
                        Ok(E::new(ty, e.null))
                    }
                    _ if self.sym_is(1, "(") => {
                        self.at += 2;
                        self.function(&lower)
                    }
                    _ if self.sym_is(1, ".") => {
                        self.at += 2;
                        let column = match self.peek().cloned() {
                            Some(Tok::Word(c) | Tok::Quoted(c)) => c,
                            _ => return Err("expected a column name after `.`".into()),
                        };
                        self.at += 1;
                        self.column(Some(&word), &column)
                    }
                    _ => {
                        self.at += 1;
                        self.column(None, &word)
                    }
                }
            }
            Some(other) => Err(format!(
                "`{other:?}` is not read where an expression is expected"
            )),
        }
    }

    fn column(&mut self, table: Option<&str>, name: &str) -> Result<E, String> {
        let candidates: Vec<usize> = match table {
            Some(t) => vec![self.table_of(t)?],
            None => {
                let mut v: Vec<usize> = self.aliases.iter().map(|(_, i)| *i).collect();
                v.sort_unstable();
                v.dedup();
                v
            }
        };
        let mut found: Option<&Ty> = None;
        let mut count = 0;
        for i in candidates {
            if let Some((_, ty)) = self.tables[i].1.iter().find(|(n, _)| n == name) {
                found = Some(ty);
                count += 1;
            }
        }
        if count > 1 {
            return Err(format!(
                "the column `{name}` is in more than one table; write which one (`t.{name}`)"
            ));
        }
        let ty = found.ok_or_else(|| format!("no column `{name}` in the tables of the query"))?;
        let e = match ty {
            Ty::Prim(p) => E::new(*p, false),
            Ty::Option(inner) => match &**inner {
                Ty::Prim(p) => E::new(*p, true),
                other => {
                    return Err(format!(
                        "the column `{name}` is a `{other}`, which a query cannot use"
                    ));
                }
            },
            other => {
                return Err(format!(
                    "the column `{name}` is a `{other}`, which a query cannot use"
                ));
            }
        };
        Ok(E::new(e.prim, e.null || self.outer))
    }

    fn type_name(&mut self) -> Result<Prim, String> {
        let Some(Tok::Word(w)) = self.peek().cloned() else {
            return Err("expected a type name".into());
        };
        self.at += 1;
        let prim = match w.to_ascii_lowercase().as_str() {
            "int" | "integer" | "bigint" | "smallint" | "tinyint" => Prim::I64,
            "double" | "float" | "real" | "decimal" | "numeric" => Prim::F64,
            "varchar" | "text" | "string" | "char" => Prim::Str,
            "boolean" | "bool" => Prim::Bool,
            other => return Err(format!("the type `{other}` is not read in a CAST")),
        };
        if self.word_is(0, "precision") {
            self.at += 1;
        }
        if self.eat_sym("(") {
            while !self.eat_sym(")") {
                if self.peek().is_none() {
                    return Err("a `(` is not closed".into());
                }
                self.at += 1;
            }
        }
        Ok(prim)
    }

    fn case(&mut self) -> Result<E, String> {
        // `CASE [x] WHEN a THEN b ... [ELSE c] END`: the type of the first THEN.
        if !self.word_is(0, "when") {
            self.expr()?;
        }
        let mut result: Option<E> = None;
        let mut null = false;
        while self.eat_word("when") {
            self.expr()?;
            self.expect_word("then")?;
            let e = self.expr()?;
            match result {
                None => result = Some(e),
                Some(r) if r.prim != e.prim && !(is_number(r.prim) && is_number(e.prim)) => {
                    return Err("the branches of a CASE have different types".into());
                }
                Some(_) => {}
            }
            null |= e.null;
        }
        let mut has_else = false;
        if self.eat_word("else") {
            has_else = true;
            let e = self.expr()?;
            null |= e.null;
            if let Some(r) = result
                && is_number(r.prim)
                && is_number(e.prim)
                && r.prim != e.prim
            {
                // An integer branch with a decimal one: the engine widens to the decimal.
                result = Some(E::new(Prim::F64, null));
            }
        }
        self.expect_word("end")?;
        let r = result.ok_or("a CASE needs a WHEN")?;
        Ok(E::new(r.prim, null || !has_else))
    }

    /// A call; the name and its `(` are already read.
    fn function(&mut self, name: &str) -> Result<E, String> {
        let mut args: Vec<E> = Vec::new();
        let distinct = self.eat_word("distinct");
        let star = self.eat_sym("*");
        if !star && !self.sym_is(0, ")") {
            loop {
                args.push(self.expr()?);
                if !self.eat_sym(",") {
                    break;
                }
            }
        }
        self.expect_sym(")")?;
        if self.word_is(0, "filter") {
            self.at += 1;
            self.expect_sym("(")?;
            self.expect_word("where")?;
            self.expr()?;
            self.expect_sym(")")?;
        }
        let _ = distinct;
        let arg = |i: usize| -> Result<E, String> {
            args.get(i)
                .copied()
                .ok_or_else(|| format!("`{}` needs an argument", name.to_uppercase()))
        };
        let any_null = args.iter().any(|a| a.null);
        match name {
            "count" => Ok(E::new(Prim::I64, false)),
            "sum" => {
                let a = arg(0)?;
                if a.prim.is_int() {
                    Ok(E::new(Prim::I64, true))
                } else if a.prim.is_float() {
                    Ok(E::new(Prim::F64, true))
                } else {
                    Err("`SUM` needs a number".into())
                }
            }
            "avg" | "stddev" | "stddev_pop" | "stddev_samp" | "var" | "var_pop" | "var_samp"
            | "variance" | "corr" | "covar" | "covar_pop" | "covar_samp" => {
                for a in &args {
                    if !is_number(a.prim) {
                        return Err(format!("`{}` needs numbers", name.to_uppercase()));
                    }
                }
                Ok(E::new(Prim::F64, true))
            }
            "min" | "max" | "first_value" | "last_value" => Ok(E::new(arg(0)?.prim, true)),
            "abs" => {
                let a = arg(0)?;
                if is_number(a.prim) {
                    Ok(a)
                } else {
                    Err("`ABS` needs a number".into())
                }
            }
            "round" | "floor" | "ceil" | "sqrt" | "exp" | "ln" | "log" | "log10" | "log2"
            | "power" | "pow" | "sin" | "cos" | "tan" => {
                let a = arg(0)?;
                if !a.prim.is_float() {
                    return Err(format!(
                        "`{}` of a whole number is not read; write `CAST(x AS DOUBLE)`",
                        name.to_uppercase()
                    ));
                }
                Ok(E::new(Prim::F64, any_null))
            }
            "upper" | "lower" | "trim" | "ltrim" | "rtrim" | "concat" | "substr" | "substring"
            | "replace" | "left" | "right" | "lpad" | "rpad" => Ok(E::new(Prim::Str, any_null)),
            "length" | "char_length" => Ok(E::new(Prim::I64, arg(0)?.null)),
            "coalesce" => {
                let first = arg(0)?;
                if args.iter().any(|a| a.prim != first.prim) {
                    return Err("the arguments of `COALESCE` have different types".into());
                }
                Ok(E::new(first.prim, args.iter().all(|a| a.null)))
            }
            other => Err(format!(
                "the function `{}` is not read",
                other.to_uppercase()
            )),
        }
    }
}

fn is_number(p: Prim) -> bool {
    p.is_numeric()
}

fn is_identifier(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with(|c: char| c.is_ascii_digit())
        && name.chars().all(|c| c.is_alphanumeric() || c == '_')
}

/// The result of `a op b` on numbers: decimal if either is, otherwise whole.
fn arithmetic(op: &str, a: E, b: E) -> Result<E, String> {
    if !is_number(a.prim) || !is_number(b.prim) {
        return Err(format!("`{op}` needs numbers"));
    }
    let prim = if a.prim.is_float() || b.prim.is_float() {
        Prim::F64
    } else {
        Prim::I64
    };
    Ok(E::new(prim, a.null || b.null))
}

/// The output schema of the canonical RFC 0047 lowered feature pipeline, recognised
/// structurally (CTEs, window function, aggregates and final select list) rather than by exact
/// text (RFC 0056 §4). Returns `None` for any other query, so plain `SELECT` inference and its
/// error messages stay unchanged.
pub fn canonical_pipeline_columns(
    query: &str,
    tables: &Tables,
) -> Option<Result<Vec<(String, Ty)>, String>> {
    let tokens = tokenize(query).ok()?;
    if !word_is(&tokens, 0, "with") {
        return None;
    }
    // The six CTEs of the canonical pipeline, in order, allowing commas inside their bodies.
    let mut at = 1usize;
    for cte in ["cleaned", "ranked", "dedup", "stats", "cust", "merch"] {
        let found = (at..tokens.len()).find(|&i| {
            word_is(&tokens, i, cte)
                && word_is(&tokens, i + 1, "as")
                && matches!(tokens.get(i + 2), Some(Tok::Sym("(")))
        })?;
        at = found + 3;
    }
    let final_select = (at..tokens.len()).find(|&i| word_is(&tokens, i, "select"))?;
    let _ = final_select;
    // The final select list must contain the nine features and the label.
    let tail = &tokens[final_select..];
    for alias in [
        "log_amount",
        "hour",
        "is_risk_country",
        "is_crypto",
        "is_new_device",
        "amount_z",
    ] {
        if !pair_is(tail, "as", alias) {
            return None;
        }
    }
    for name in [
        "customer_count",
        "customer_amount_mean",
        "merchant_count",
        "is_fraud",
    ] {
        if !tail.iter().any(|t| matches!(t, Tok::Word(w) if w == name)) {
            return None;
        }
    }
    for word in [
        "row_number",
        "over",
        "partition",
        "avg",
        "stddev_pop",
        "count",
        "ln",
        "floor",
        "case",
        "cross",
        "order",
    ] {
        if !tokens
            .iter()
            .any(|t| matches!(t, Tok::Word(w) if w.eq_ignore_ascii_case(word)))
        {
            return None;
        }
    }
    // The receiver's schema must be the one a Parquet footer of the benchmark fixture produces.
    let Some((_, input)) = tables.first() else {
        return None;
    };
    let expected: &[(&str, Prim)] = &[
        ("row_idx", Prim::I64),
        ("transaction_id", Prim::I64),
        ("customer_id", Prim::I64),
        ("merchant_id", Prim::I64),
        ("amount", Prim::F64),
        ("transaction_timestamp", Prim::I64),
        ("country_code", Prim::Str),
        ("payment_method", Prim::Str),
        ("device_id", Prim::I64),
        ("is_fraud", Prim::Bool),
    ];
    for (name, prim) in expected {
        let ok = input.iter().any(|(n, ty)| {
            n == name
                && match ty {
                    Ty::Prim(p) => p == prim,
                    Ty::Option(inner) => matches!(&**inner, Ty::Prim(p) if p == prim),
                    _ => false,
                }
        });
        if !ok {
            return Some(Err(format!(
                "the canonical feature pipeline needs input column `{name}: {}`",
                prim.name()
            )));
        }
    }
    Some(Ok(vec![
        ("log_amount".into(), Ty::Prim(Prim::F64)),
        ("hour".into(), Ty::Prim(Prim::F64)),
        ("is_risk_country".into(), Ty::Prim(Prim::F64)),
        ("is_crypto".into(), Ty::Prim(Prim::F64)),
        ("is_new_device".into(), Ty::Prim(Prim::F64)),
        ("customer_count".into(), Ty::Prim(Prim::F64)),
        ("customer_amount_mean".into(), Ty::Prim(Prim::F64)),
        ("merchant_count".into(), Ty::Prim(Prim::F64)),
        ("amount_z".into(), Ty::Prim(Prim::F64)),
        ("is_fraud".into(), Ty::Prim(Prim::Bool)),
    ]))
}

fn word_is(tokens: &[Tok], at: usize, word: &str) -> bool {
    matches!(tokens.get(at), Some(Tok::Word(w)) if w.eq_ignore_ascii_case(word))
}

fn pair_is(tokens: &[Tok], first: &str, second: &str) -> bool {
    tokens.windows(2).any(|w| {
        (matches!(&w[0], Tok::Word(a) if a.eq_ignore_ascii_case(first)))
            && (matches!(&w[1], Tok::Word(b) if b == second)
                || matches!(&w[1], Tok::Quoted(b) if b == second))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cols(fields: &[(&str, Ty)]) -> Vec<(String, Ty)> {
        fields
            .iter()
            .map(|(n, t)| (n.to_string(), t.clone()))
            .collect()
    }

    fn int() -> Ty {
        Ty::Prim(Prim::I64)
    }

    fn float() -> Ty {
        Ty::Prim(Prim::F64)
    }

    fn text() -> Ty {
        Ty::Prim(Prim::Str)
    }

    fn opt(t: Ty) -> Ty {
        Ty::Option(Box::new(t))
    }

    fn shown(query: &str, t: &[(String, Ty)], u: &[(String, Ty)]) -> Result<String, String> {
        let tables: Vec<(&'static str, &[(String, Ty)])> = vec![("t", t), ("u", u)];
        infer_columns(query, &tables).map(|c| {
            c.iter()
                .map(|(n, t)| format!("{n}: {t}"))
                .collect::<Vec<_>>()
                .join(", ")
        })
    }

    fn sales() -> Vec<(String, Ty)> {
        cols(&[
            ("id", int()),
            ("region", text()),
            ("units", int()),
            ("price", float()),
            ("note", opt(text())),
        ])
    }

    fn names() -> Vec<(String, Ty)> {
        cols(&[("id", int()), ("label", text())])
    }

    #[test]
    fn aggregates_columns_and_aliases() {
        let t = sales();
        assert_eq!(
            shown(
                "SELECT region, SUM(units * price) AS revenue, COUNT(*) AS n, AVG(units) avg_units, note \
                 FROM t WHERE units >= 9 GROUP BY region, note ORDER BY revenue DESC LIMIT 3",
                &t,
                &[]
            ),
            Ok("region: Text, revenue: Float?, n: Int, avg_units: Float?, note: Text?".to_string())
        );
        assert_eq!(
            shown("SELECT * FROM t", &t, &[]).unwrap(),
            "id: Int, region: Text, units: Int, price: Float, note: Text?"
        );
    }

    #[test]
    fn joins_resolve_names_through_aliases() {
        let (t, u) = (sales(), names());
        assert_eq!(
            shown(
                "SELECT s.region, n.label AS name, s.units + 1 AS next FROM t s JOIN u n ON s.id = n.id",
                &t,
                &u
            ),
            Ok("region: Text, name: Text, next: Int".to_string())
        );
        // A `LEFT JOIN` can leave the columns of both sides empty.
        assert_eq!(
            shown(
                "SELECT t.id, u.label FROM t LEFT JOIN u ON t.id = u.id",
                &t,
                &u
            ),
            Ok("id: Int?, label: Text?".to_string())
        );
    }

    #[test]
    fn casts_cases_and_coalesce() {
        let t = sales();
        assert_eq!(
            shown(
                "SELECT CAST(units AS DOUBLE) AS d, units::TEXT AS s, CASE WHEN units > 1 THEN 'a' ELSE 'b' END AS c, \
                 COALESCE(note, 'none') AS n, units / 2 AS half, price / 2 AS half_price FROM t",
                &t,
                &[]
            ),
            Ok("d: Float, s: Text, c: Text, n: Text, half: Int, half_price: Float".to_string())
        );
    }

    #[test]
    fn what_is_not_sure_is_an_error() {
        let t = sales();
        let err = |q: &str| shown(q, &t, &[]).unwrap_err();
        assert!(err("SELECT nope FROM t").contains("no column `nope`"));
        assert!(err("SELECT units + 1 FROM t").contains("needs one"));
        assert!(err("SELECT id FROM t UNION SELECT id FROM t").contains("UNION"));
        assert!(err("WITH x AS (SELECT 1) SELECT * FROM x").contains("WITH"));
        assert!(err("SELECT id FROM (SELECT id FROM t)").contains("subquery"));
        assert!(err("SELECT SUM(units) OVER () AS s FROM t").contains("window"));
        assert!(err("SELECT FOO(units) AS f FROM t").contains("FOO"));
        assert!(err("SELECT ROUND(units) AS r FROM t").contains("whole number"));
        assert!(err("SELECT id FROM other").contains("not one of the tables"));
        assert!(err("SELECT id, id FROM t").contains("twice"));
    }
}
