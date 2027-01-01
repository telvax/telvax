//! Typing rules for the Telvax standard library.
//!
//! Std functions are polymorphic (`map`, `filter`, ...) and the checker has no generics yet, so
//! each item carries a small typing rule instead of a fixed signature. The interpreter in
//! `telvax_runtime` implements the same set of items; keep the two in sync.

use crate::ty::{Dim, Prim, Ty};

type Check = fn(&[Ty]) -> Result<Ty, String>;
type Hint = fn(usize, &[Ty]) -> Option<Ty>;

/// Typing rule of one std function or method. For methods, `args` excludes the receiver.
#[derive(Clone, Copy)]
pub struct Sig {
    /// Validates the argument types and returns the result type.
    pub check: Check,
    /// Expected type for argument `i` given the types of the previous ones (guides closures).
    pub hint: Hint,
    /// For functions whose result type cannot be derived from the arguments (`zeros`,
    /// `read_csv`, ...): maps the argument types and the type the context expects to the result.
    pub from_expected: Option<FromExpected>,
}

type FromExpected = fn(&[Ty], &Ty) -> Result<Ty, String>;

fn no_hint(_: usize, _: &[Ty]) -> Option<Ty> {
    None
}

impl std::fmt::Debug for Sig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Sig")
    }
}

const fn sig(check: Check) -> Sig {
    Sig {
        check,
        hint: no_hint,
        from_expected: None,
    }
}

const fn sig_expected(check: Check, from_expected: FromExpected) -> Sig {
    Sig {
        check,
        hint: no_hint,
        from_expected: Some(from_expected),
    }
}

fn arity(args: &[Ty], n: usize) -> Result<(), String> {
    if args.len() == n {
        Ok(())
    } else {
        Err(format!("expected {n} argument(s), found {}", args.len()))
    }
}

fn want(args: &[Ty], i: usize, expected: &Ty) -> Result<(), String> {
    if expected.accepts(&args[i]) {
        Ok(())
    } else {
        Err(format!(
            "argument {} must be `{expected}`, found `{}`",
            i + 1,
            args[i]
        ))
    }
}

fn want_int(args: &[Ty], i: usize) -> Result<(), String> {
    match &args[i] {
        Ty::Prim(p) if p.is_int() => Ok(()),
        Ty::IntVar(_) | Ty::Unknown | Ty::Never => Ok(()),
        other => Err(format!(
            "argument {} must be an integer, found `{other}`",
            i + 1
        )),
    }
}

fn s() -> Ty {
    Ty::str()
}

fn vec_of(t: Ty) -> Ty {
    Ty::Vec(Box::new(t))
}

fn named(n: &str) -> Ty {
    Ty::Named(n.to_string())
}

/// Element type of a `Vec` argument; `Unknown` when the argument is not statically known.
fn elem(args: &[Ty], i: usize) -> Result<Ty, String> {
    match &args[i] {
        Ty::Vec(t) => Ok((**t).clone()),
        Ty::Unknown | Ty::Never => Ok(Ty::Unknown),
        other => Err(format!(
            "argument {} must be a `List`, found `{other}`",
            i + 1
        )),
    }
}

fn str_to_str(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(s())
}

fn truncate(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &s())?;
    want_int(args, 1)?;
    Ok(s())
}

fn text_pattern_to_bool(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &s())?;
    want(args, 1, &s())?;
    Ok(Ty::Prim(Prim::Bool))
}

fn text_pattern_to_option(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &s())?;
    want(args, 1, &s())?;
    Ok(Ty::Option(Box::new(s())))
}

fn text_pattern_to_list(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &s())?;
    want(args, 1, &s())?;
    Ok(vec_of(s()))
}

fn text_replace_all(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    for i in 0..3 {
        want(args, i, &s())?;
    }
    Ok(s())
}

fn strip_accents(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(s())
}

fn text_text_to_text(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &s())?;
    want(args, 1, &s())?;
    Ok(s())
}

fn split(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &s())?;
    want(args, 1, &s())?;
    Ok(vec_of(s()))
}

fn join(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    elem(args, 0)?;
    want(args, 1, &s())?;
    Ok(s())
}

fn map_hint(i: usize, prev: &[Ty]) -> Option<Ty> {
    if i == 1 {
        let t = elem(prev, 0).ok()?;
        Some(Ty::Fn(vec![t], Box::new(Ty::Unknown)))
    } else {
        None
    }
}

fn map(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let item = elem(args, 0)?;
    match &args[1] {
        Ty::Fn(p, _) if p.len() == 1 && !p[0].accepts(&item) => Err(format!(
            "the function takes `{}` but the vector holds `{item}`: mismatched element type",
            p[0]
        )),
        Ty::Fn(p, r) if p.len() == 1 => Ok(vec_of((**r).clone())),
        Ty::Unknown => Ok(vec_of(Ty::Unknown)),
        other => Err(format!(
            "argument 2 must be a one-argument function, found `{other}`"
        )),
    }
}

fn filter_hint(i: usize, prev: &[Ty]) -> Option<Ty> {
    if i == 1 {
        let t = elem(prev, 0).ok()?;
        Some(Ty::Fn(vec![t], Box::new(Ty::bool())))
    } else {
        None
    }
}

fn filter(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let t = elem(args, 0)?;
    match &args[1] {
        Ty::Fn(p, _) if p.len() == 1 && !p[0].accepts(&t) => Err(format!(
            "the predicate takes `{}` but the vector holds `{t}`: mismatched element type",
            p[0]
        )),
        Ty::Fn(p, r) if p.len() == 1 && Ty::bool().accepts(r) => Ok(vec_of(t)),
        Ty::Unknown => Ok(vec_of(t)),
        other => Err(format!("argument 2 must be `(_) -> Bool`, found `{other}`")),
    }
}

fn take(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let t = elem(args, 0)?;
    want_int(args, 1)?;
    Ok(vec_of(t))
}

fn same_elem(t: &Ty, got: &Ty, arg: usize) -> Result<(), String> {
    if t.accepts(got) {
        Ok(())
    } else {
        Err(format!("argument {arg} must be `{t}`, found `{got}`"))
    }
}

fn iter_insert(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    let t = elem(args, 0)?;
    want_int(args, 1)?;
    same_elem(&t, &args[2], 3)?;
    Ok(Ty::Unit)
}

fn iter_remove(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let t = elem(args, 0)?;
    want_int(args, 1)?;
    Ok(Ty::Option(Box::new(t)))
}

fn iter_append(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let t = elem(args, 0)?;
    same_elem(&t, &elem(args, 1)?, 2)?;
    Ok(Ty::Unit)
}

fn iter_unique(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    Ok(vec_of(elem(args, 0)?))
}

/// `compact(xs: List[T?]) -> List[T]`: keep the `Some` values in order (#749).
fn iter_compact(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    match elem(args, 0)? {
        Ty::Option(inner) => Ok(vec_of((*inner).clone())),
        other => Err(format!(
            "compact needs a list of optional values, found `{}`",
            other
        )),
    }
}

fn iter_index_of(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let t = elem(args, 0)?;
    same_elem(&t, &args[1], 2)?;
    Ok(Ty::Option(Box::new(Ty::Prim(Prim::U64))))
}

fn iter_chunks(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let t = elem(args, 0)?;
    want_int(args, 1)?;
    Ok(vec_of(vec_of(t)))
}

fn one_arg_hint(i: usize, prev: &[Ty]) -> Option<Ty> {
    if i == 1 {
        Some(Ty::Fn(vec![elem(prev, 0).ok()?], Box::new(Ty::Unknown)))
    } else {
        None
    }
}

fn iter_flat_map(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let item = elem(args, 0)?;
    match &args[1] {
        Ty::Fn(p, r) if p.len() == 1 => {
            if !p[0].accepts(&item) {
                return Err(format!(
                    "the function takes `{}` but the vector holds `{item}`: mismatched element type",
                    p[0]
                ));
            }
            Ok(match &**r {
                Ty::Vec(inner) => vec_of((**inner).clone()),
                _ => vec_of(Ty::Unknown),
            })
        }
        Ty::Unknown => Ok(vec_of(Ty::Unknown)),
        other => Err(format!(
            "argument 2 must be a one-argument function, found `{other}`"
        )),
    }
}

/// The key of a `group_by` or `min_by`/`max_by` result must be one a `Map` can hold.
fn map_key_type(t: &Ty, what: &str) -> Result<(), String> {
    if map_key_ok(t) || matches!(t, Ty::Named(_)) {
        Ok(())
    } else {
        Err(format!(
            "the key of `{what}` must be a Text, an Int, a Bool, an enum, a tuple or a struct, found `{t}`"
        ))
    }
}

fn key_fn_hint(i: usize, prev: &[Ty]) -> Option<Ty> {
    one_arg_hint(i, prev)
}

fn iter_group_by(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let item = elem(args, 0)?;
    match &args[1] {
        Ty::Fn(p, r) if p.len() == 1 => {
            if !p[0].accepts(&item) {
                return Err(format!(
                    "the function takes `{}` but the vector holds `{item}`: mismatched element type",
                    p[0]
                ));
            }
            map_key_type(r, "group_by")?;
            Ok(Ty::Map(Box::new((**r).clone()), Box::new(vec_of(item))))
        }
        Ty::Unknown => Ok(Ty::Map(Box::new(Ty::Unknown), Box::new(vec_of(item)))),
        other => Err(format!(
            "argument 2 must be a one-argument function, found `{other}`"
        )),
    }
}

fn sort_by_hint(i: usize, prev: &[Ty]) -> Option<Ty> {
    if i == 1 {
        let item = elem(prev, 0).ok()?;
        Some(Ty::Fn(vec![item.clone(), item], Box::new(Ty::bool())))
    } else {
        None
    }
}

fn iter_sort_by(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let item = elem(args, 0)?;
    match &args[1] {
        Ty::Fn(p, r) if p.len() == 2 => {
            if !p.iter().all(|t| t.accepts(&item)) {
                return Err(format!(
                    "the comparison takes `{}` but the vector holds `{item}`",
                    p[0]
                ));
            }
            if !Ty::bool().accepts(r) {
                return Err(format!("the comparison must give a Bool, found `{r}`"));
            }
            Ok(Ty::Unit)
        }
        Ty::Unknown => Ok(Ty::Unit),
        other => Err(format!(
            "argument 2 must be a two-argument function, found `{other}`"
        )),
    }
}

/// Keys of `sort_by_key` are ordered by `value_cmp` and may include `Float`, `Option` and
/// structured values, unlike `Map` keys which must be hashable.
fn sort_key_type(t: &Ty, what: &str) -> Result<(), String> {
    fn sortable(t: &Ty) -> bool {
        match t {
            Ty::Prim(_) | Ty::Enum(_) | Ty::IntVar(_) | Ty::Unknown | Ty::Never => true,
            Ty::Option(inner) => sortable(inner),
            Ty::Tuple(parts) => parts.iter().all(sortable),
            Ty::Struct(_) | Ty::Named(_) => true,
            _ => false,
        }
    }
    if sortable(t) {
        Ok(())
    } else {
        Err(format!(
            "the key of `{what}` must be a comparable value, found `{t}`"
        ))
    }
}

fn iter_sort_by_key(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let item = elem(args, 0)?;
    match &args[1] {
        Ty::Fn(p, r) if p.len() == 1 => {
            if !p[0].accepts(&item) {
                return Err(format!(
                    "the function takes `{}` but the vector holds `{item}`: mismatched element type",
                    p[0]
                ));
            }
            sort_key_type(r, "sort_by_key")?;
            Ok(Ty::Unit)
        }
        Ty::Unknown => Ok(Ty::Unit),
        other => Err(format!(
            "argument 2 must be a one-argument function, found `{other}`"
        )),
    }
}

fn iter_min_max_by(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let item = elem(args, 0)?;
    match &args[1] {
        Ty::Fn(p, r) if p.len() == 1 => {
            if !p[0].accepts(&item) {
                return Err(format!(
                    "the function takes `{}` but the vector holds `{item}`: mismatched element type",
                    p[0]
                ));
            }
            // min_by/max_by compare keys, which need an order; all the scalar keys have one.
            map_key_type(r, "min_by / max_by")?;
            Ok(Ty::Option(Box::new(item)))
        }
        Ty::Unknown => Ok(Ty::Option(Box::new(item))),
        other => Err(format!(
            "argument 2 must be a one-argument function, found `{other}`"
        )),
    }
}

fn map_get_or(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    match &args[0] {
        Ty::Map(k, v) => {
            same_elem(k, &args[1], 2)?;
            same_elem(v, &args[2], 3)?;
            Ok((**v).clone())
        }
        other => Err(format!("argument 1 must be a `Map`, found `{other}`")),
    }
}

fn map_update_hint(i: usize, prev: &[Ty]) -> Option<Ty> {
    if i == 2 {
        let Ty::Map(_, v) = &prev[0] else { return None };
        Some(Ty::Fn(
            vec![Ty::Option(Box::new((**v).clone()))],
            Box::new(Ty::Option(Box::new((**v).clone()))),
        ))
    } else {
        None
    }
}

fn map_update(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    let Ty::Map(k, v) = &args[0] else {
        return Err(format!("argument 1 must be a `Map`, found `{}`", args[0]));
    };
    same_elem(k, &args[1], 2)?;
    match &args[2] {
        Ty::Fn(p, r) if p.len() == 1 => {
            if !Ty::Option(Box::new((**v).clone())).accepts(&p[0]) {
                return Err(format!("the function must take `{}?`, found `{}`", v, p[0]));
            }
            if !Ty::Option(Box::new((**v).clone())).accepts(r) {
                return Err(format!("the function must give `{}?`, found `{r}`", v));
            }
            Ok(Ty::Unit)
        }
        Ty::Unknown => Ok(Ty::Unit),
        other => Err(format!(
            "argument 3 must be a one-argument function, found `{other}`"
        )),
    }
}

fn bool_fn_over_vec(args: &[Ty], what: &str) -> Result<Ty, String> {
    arity(args, 2)?;
    let t = elem(args, 0)?;
    match &args[1] {
        Ty::Fn(p, _) if p.len() == 1 && !p[0].accepts(&t) => Err(format!(
            "the predicate takes `{}` but the vector holds `{t}`: mismatched element type",
            p[0]
        )),
        Ty::Fn(p, r) if p.len() == 1 && Ty::bool().accepts(r) => Ok(t),
        Ty::Unknown => Ok(t),
        other => Err(format!(
            "argument 2 of `{what}` must be `(_) -> Bool`, found `{other}`"
        )),
    }
}

fn any_all(args: &[Ty]) -> Result<Ty, String> {
    bool_fn_over_vec(args, "any / all")?;
    Ok(Ty::bool())
}

fn find(args: &[Ty]) -> Result<Ty, String> {
    let t = bool_fn_over_vec(args, "find")?;
    Ok(Ty::Option(Box::new(t)))
}

fn for_each_hint(i: usize, prev: &[Ty]) -> Option<Ty> {
    if i == 1 {
        let t = elem(prev, 0).ok()?;
        Some(Ty::Fn(vec![t], Box::new(Ty::Unknown)))
    } else {
        None
    }
}

fn for_each(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    elem(args, 0)?;
    Ok(Ty::Unit)
}

fn enumerate(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    let t = elem(args, 0)?;
    Ok(vec_of(Ty::Tuple(vec![Ty::Prim(Prim::I64), t])))
}

fn zip(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let (a, b) = (elem(args, 0)?, elem(args, 1)?);
    Ok(vec_of(Ty::Tuple(vec![a, b])))
}

fn numeric_elem(args: &[Ty], what: &str) -> Result<Ty, String> {
    arity(args, 1)?;
    let t = elem(args, 0)?;
    match &t {
        Ty::Prim(p) if p.is_numeric() => Ok(t),
        Ty::IntVar(_) | Ty::FloatVar(_) | Ty::Unknown => Ok(t),
        other => Err(format!(
            "`{what}` needs a vector of numbers, found a vector of `{other}`"
        )),
    }
}

fn sum(args: &[Ty]) -> Result<Ty, String> {
    numeric_elem(args, "sum")
}

fn min_max(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    let t = elem(args, 0)?;
    match &t {
        Ty::Prim(p) if p.is_numeric() || p.is_text() => Ok(Ty::Option(Box::new(t))),
        Ty::IntVar(_) | Ty::FloatVar(_) | Ty::Unknown => Ok(Ty::Option(Box::new(t))),
        other => Err(format!(
            "`min` and `max` need numbers or strings, found `{other}`"
        )),
    }
}

fn fold_hint(i: usize, prev: &[Ty]) -> Option<Ty> {
    if i == 2 {
        let t = elem(prev, 0).ok()?;
        let acc = prev.get(1)?.clone();
        Some(Ty::Fn(vec![acc.clone(), t], Box::new(acc)))
    } else {
        None
    }
}

fn fold(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    let t = elem(args, 0)?;
    let acc = args[1].clone();
    match &args[2] {
        Ty::Fn(p, r) if p.len() == 2 => {
            if !p[0].accepts(&acc) || !p[1].accepts(&t) {
                return Err(format!(
                    "the function takes (`{}`, `{}`) but fold passes (`{acc}`, `{t}`)",
                    p[0], p[1]
                ));
            }
            if !acc.accepts(r) {
                return Err(format!(
                    "the function returns `{r}` but the accumulator is `{acc}`"
                ));
            }
            Ok(acc)
        }
        Ty::Unknown => Ok(acc),
        other => Err(format!(
            "argument 3 must be a function of two arguments, found `{other}`"
        )),
    }
}

fn skip(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_int(args, 1)?;
    Ok(vec_of(elem(args, 0)?))
}

/// `count(items)` is the number of items; `count(items, f)` how many make `f` true (the method `xs.count(f)`).
fn count(args: &[Ty]) -> Result<Ty, String> {
    if args.len() == 2 {
        bool_fn_over_vec(args, "count")?;
    } else {
        arity(args, 1)?;
        elem(args, 0)?;
    }
    Ok(Ty::Prim(Prim::U64))
}

fn collect(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    Ok(vec_of(elem(args, 0)?))
}

fn print(_args: &[Ty]) -> Result<Ty, String> {
    // As in Python, `print` shows any number of values, separated by spaces.
    Ok(Ty::Unit)
}

fn status(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(named("Status"))
}

fn new_embedder(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(named("OllamaEmbedder"))
}

fn new_llm(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(named("OpenAIClient"))
}

fn response_new(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    Ok(named("Response"))
}

/// `Response.text(body)` and `Response.html(body)`: the body is a `Text`.
fn response_text(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(named("Response"))
}

/// `Response.bytes(body, content_type)`.
fn response_bytes(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &named("Bytes"))?;
    want(args, 1, &s())?;
    Ok(named("Response"))
}

fn response_events(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    Ok(named("Response"))
}

fn response_events_hint(i: usize, _: &[Ty]) -> Option<Ty> {
    (i == 0).then(|| Ty::Fn(vec![named("Sink")], Box::new(Ty::Unit)))
}

/// `std.rate.new(max: Int, window_seconds: Int | Float) -> RateLimiter`: a shared
/// sliding-window limiter for parallel HTTP calls and concurrent `@endpoint` requests.
fn rate_new(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_int(args, 0)?;
    match &args[1] {
        Ty::Prim(p) if p.is_numeric() => {}
        Ty::IntVar(_) | Ty::FloatVar(_) => {}
        t if is_dynamic(t) => {}
        other => {
            return Err(format!(
                "argument 2 must be the window in seconds, found `{other}`"
            ));
        }
    }
    Ok(named("RateLimiter"))
}

fn rate_limiter(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &named("RateLimiter"))?;
    Ok(Ty::Unit)
}

fn rate_limiter_available(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &named("RateLimiter"))?;
    Ok(Ty::Prim(Prim::I64))
}

fn rate_method(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(Ty::Unit)
}

fn cache_new(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_int(args, 0)?;
    // The ttl in seconds: a whole number or a decimal.
    match &args[1] {
        Ty::Prim(p) if p.is_numeric() => {}
        Ty::IntVar(_) | Ty::FloatVar(_) => {}
        t if is_dynamic(t) => {}
        other => {
            return Err(format!(
                "argument 2 must be the seconds an entry lives, found `{other}`"
            ));
        }
    }
    Ok(named("Cache"))
}

/// `std.cache.new` gives the typed cache of the annotation (`Cache[Text, V]`), or the untyped one.
fn cache_new_result(_: &[Ty], expected: &Ty) -> Result<Ty, String> {
    Ok(match expected {
        Ty::Cache(_) => expected.clone(),
        _ => named("Cache"),
    })
}

fn cache_get(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(Ty::Option(Box::new(Ty::Unknown)))
}

fn cache_set(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &s())?;
    Ok(Ty::Unit)
}

fn cache_clear(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(Ty::Prim(Prim::I64))
}

fn sink_send(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    Ok(Ty::Unit)
}

fn sink_event(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &s())?;
    Ok(Ty::Unit)
}

fn sink_comment(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(Ty::Unit)
}

fn response_status(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_int(args, 0)?;
    Ok(named("Response"))
}

fn response_header(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &s())?;
    want(args, 1, &s())?;
    Ok(named("Response"))
}

fn response_set_cookie(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &s())?;
    want(args, 1, &s())?;
    Ok(named("Response"))
}

/// `set_cookie_with(name, value, max_age, path, http_only, secure, same_site)`.
fn response_set_cookie_with(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 7)?;
    want(args, 0, &s())?;
    want(args, 1, &s())?;
    want_int(args, 2)?;
    want(args, 3, &s())?;
    want(args, 4, &Ty::bool())?;
    want(args, 5, &Ty::bool())?;
    want(args, 6, &s())?;
    Ok(named("Response"))
}

fn request_header(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(Ty::Option(Box::new(s())))
}

fn request_text(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(s())
}

fn request_texts(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(vec_of(s()))
}

fn connect(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(named("PgVectorClient"))
}

// ---- VecStore: a typed, local vector store ------------------------------------------------

fn vecstore_of(t: &Ty) -> Option<(Dim, Ty)> {
    match t {
        Ty::VecStore { dim, meta } => Some((dim.clone(), (**meta).clone())),
        _ => None,
    }
}

/// The receiver of a `VecStore` method, or the open type when the checker cannot know it yet.
fn want_vecstore(args: &[Ty], i: usize) -> Result<(Dim, Ty), String> {
    if is_dynamic(&args[i]) {
        return Ok((Dim::Named("D".into()), Ty::Unknown));
    }
    vecstore_of(&args[i]).ok_or_else(|| {
        format!(
            "argument {} must be a `VecStore[D, Row]`, found `{}`",
            i + 1,
            args[i]
        )
    })
}

/// `Tensor[f32, D]` for a vector of the store's dimension. One of the two may be symbolic.
fn want_vector(args: &[Ty], i: usize, dim: &Dim) -> Result<(), String> {
    match want_tensor(args, i)? {
        None => Ok(()),
        Some((elem, shape)) => {
            if !Ty::Prim(Prim::F32).accepts(&elem) {
                return Err(format!(
                    "argument {} must be a `Tensor[f32, D]`, found `Tensor[{elem}, ..]`",
                    i + 1
                ));
            }
            if shape.len() != 1 || !dims_match(dim, &shape[0]) {
                return Err(format!(
                    "argument {} must have dimension `{dim}`, found `Tensor[f32, {}]`",
                    i + 1,
                    shape
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            }
            Ok(())
        }
    }
}

fn vecstore_new(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_int(args, 0)?;
    want(args, 1, &s())?;
    Ok(Ty::VecStore {
        dim: Dim::Named("D".into()),
        meta: Box::new(Ty::Unknown),
    })
}

/// `new(dim, metric)` is typed by the annotation: `let s: VecStore[768, Doc] = std.vecstore.new(768, "cosine")`.
fn vecstore_new_result(_: &[Ty], expected: &Ty) -> Result<Ty, String> {
    match expected {
        Ty::VecStore { .. } => Ok(expected.clone()),
        Ty::Unknown => Ok(Ty::Unknown),
        _ => Err(
            "cannot infer the type of `std.vecstore.new`; annotate it, e.g.              `let s: VecStore[768, Doc] = std.vecstore.new(768, \'cosine\')`"
                .to_string(),
        ),
    }
}

fn vecstore_insert(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    let (dim, meta) = want_vecstore(args, 0)?;
    want_vector(args, 1, &dim)?;
    if !is_dynamic(&args[2]) && !meta.accepts(&args[2]) {
        return Err(format!(
            "argument 3 must be metadata of type `{meta}`, found `{}`",
            args[2]
        ));
    }
    Ok(Ty::Prim(Prim::U64))
}

fn vecstore_remove(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_vecstore(args, 0)?;
    want_int(args, 1)?;
    Ok(Ty::bool())
}

fn vecstore_len(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_vecstore(args, 0)?;
    Ok(Ty::Prim(Prim::U64))
}

fn vecstore_metric(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_vecstore(args, 0)?;
    Ok(s())
}

fn vecstore_dimension(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_vecstore(args, 0)?;
    Ok(Ty::Prim(Prim::U64))
}

fn vecstore_search_hint(i: usize, prev: &[Ty]) -> Option<Ty> {
    match (i, prev.first()) {
        (3, Some(Ty::VecStore { meta, .. })) => {
            Some(Ty::Fn(vec![(**meta).clone()], Box::new(Ty::bool())))
        }
        _ => None,
    }
}

fn vecstore_search(args: &[Ty]) -> Result<Ty, String> {
    if args.len() != 3 && args.len() != 4 {
        return Err(format!("expected 3 or 4 argument(s), found {}", args.len()));
    }
    let (dim, meta) = want_vecstore(args, 0)?;
    want_vector(args, 1, &dim)?;
    want_int(args, 2)?;
    if args.len() == 4 {
        match &args[3] {
            Ty::Fn(ps, r)
                if ps.len() == 1
                    && Ty::bool().accepts(r)
                    && (is_dynamic(&ps[0]) || meta.accepts(&ps[0])) => {}
            Ty::Unknown => {}
            other => {
                return Err(format!(
                    "argument 4 must be a filter `(metadata) -> Bool`, found `{other}`"
                ));
            }
        }
    }
    Ok(vec_of(Ty::Tuple(vec![Ty::Prim(Prim::F32), meta])))
}

fn vecstore_save(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_vecstore(args, 0)?;
    want(args, 1, &s())?;
    Ok(Ty::Result(Box::new(Ty::Unit), Box::new(s())))
}

fn vecstore_load(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(Ty::Unknown)
}

/// `std.vecstore.load(path)` gives the `Result[VecStore[D, Row], Text]` the context asks for.
fn vecstore_load_result(args: &[Ty], expected: &Ty) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    match expected {
        Ty::Result(inner, e) if matches!(&**inner, Ty::VecStore { .. }) && e.accepts(&s()) => {
            Ok(expected.clone())
        }
        Ty::Unknown => Ok(Ty::Unknown),
        _ => Err(
            "cannot infer what the vector store file holds; annotate the result, e.g.              `let s: Result[VecStore[768, Doc], Text] = std.vecstore.load(path)`"
                .to_string(),
        ),
    }
}

fn vecstore_similarity(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let (a, sa) = want_tensor(args, 0)?.unwrap_or((Ty::Unknown, Vec::new()));
    let (b, sb) = want_tensor(args, 1)?.unwrap_or((Ty::Unknown, Vec::new()));
    for elem in [&a, &b] {
        if !is_dynamic(elem) && !Ty::Prim(Prim::F32).accepts(elem) {
            return Err(format!(
                "a similarity needs `Tensor[f32, D]`, found `Tensor[{elem}, ..]`"
            ));
        }
    }
    if (!sa.is_empty() && !sb.is_empty() && sa.len() != sb.len())
        || sa.iter().zip(&sb).any(|(x, y)| !dims_match(x, y))
    {
        return Err("a similarity needs two vectors of the same dimension".into());
    }
    Ok(Ty::Prim(Prim::F32))
}

/// The deterministic stand-in embedder, the same hashed bag of words the RAG tests use. No capability.
fn vecstore_embed(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(embedding())
}

/// Dimension produced by the embedding models supported in the alpha (`nomic-embed-text`).
pub const EMBEDDING_DIM: u64 = 768;

fn embedding() -> Ty {
    Ty::Tensor {
        elem: Box::new(Ty::Prim(Prim::F32)),
        shape: vec![Dim::Lit(EMBEDDING_DIM)],
    }
}

fn embed(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(embedding())
}

/// The messages of a chat: `List[(Text, Text)]`, a role and a text each.
fn want_messages(args: &[Ty], i: usize) -> Result<(), String> {
    let pair = Ty::Tuple(vec![s(), s()]);
    match &args[i] {
        Ty::Vec(t) if pair.accepts(t) || is_dynamic(t) => Ok(()),
        t if is_dynamic(t) => Ok(()),
        other => Err(format!(
            "argument {} must be the messages, a `List[(Text, Text)]` of a role and a text, found `{other}`",
            i + 1
        )),
    }
}

fn llm_result() -> Ty {
    Ty::Result(Box::new(named("LlmReply")), Box::new(named("LlmError")))
}

/// `client.chat(messages)`.
fn llm_chat(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_messages(args, 0)?;
    Ok(llm_result())
}

/// `client.stream(messages, on_delta)`.
fn llm_stream(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_messages(args, 0)?;
    fn_returning(args, 1, &[s()], "stream")?;
    Ok(llm_result())
}

fn llm_with_text(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(named("OpenAIClient"))
}

fn llm_temperature(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_number(args, 0)?;
    Ok(named("OpenAIClient"))
}

fn llm_max_tokens(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_int(args, 0)?;
    Ok(named("OpenAIClient"))
}

fn llm_stop(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &vec_of(s()))?;
    Ok(named("OpenAIClient"))
}

fn llm_with_tools(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &vec_of(s()))?;
    Ok(named("OpenAIClient"))
}

fn llm_retry_after(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(Ty::Option(Box::new(Ty::Prim(Prim::F64))))
}

fn complete(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(s())
}

fn search_collection(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(named("VectorQuery"))
}

fn with_vector(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &named("VectorQuery"))?;
    want(args, 1, &embedding())?;
    Ok(named("VectorQuery"))
}

fn limit(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &named("VectorQuery"))?;
    want_int(args, 1)?;
    Ok(named("VectorQuery"))
}

fn execute(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &named("VectorQuery"))?;
    // Rows are objects with `id`, `text` and `score` fields.
    Ok(vec_of(Ty::Unknown))
}

fn insert(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 4)?;
    want(args, 0, &s())?;
    want(args, 1, &s())?;
    want(args, 2, &s())?;
    want(args, 3, &embedding())?;
    Ok(Ty::Unit)
}

// ---- numbers, slices and conversions -----------------------------------------------------

fn is_float_ty(t: &Ty) -> bool {
    matches!(t, Ty::Prim(p) if p.is_float()) || matches!(t, Ty::FloatVar(_))
}

fn want_number(args: &[Ty], i: usize) -> Result<(), String> {
    match &args[i] {
        Ty::Prim(p) if p.is_numeric() => Ok(()),
        Ty::IntVar(_) | Ty::FloatVar(_) | Ty::Unknown | Ty::Never => Ok(()),
        other => Err(format!(
            "argument {} must be a number, found `{other}`",
            i + 1
        )),
    }
}

/// The type of an operation on two numbers: a float if either is one, else the first.
fn number_result(args: &[Ty]) -> Ty {
    if is_float_ty(&args[0]) || args[1] == Ty::Unknown {
        args[0].clone()
    } else if is_float_ty(&args[1]) || args[0] == Ty::Unknown {
        args[1].clone()
    } else {
        args[0].clone()
    }
}

fn same_as_first_hint(i: usize, prev: &[Ty]) -> Option<Ty> {
    match (i, prev.first()) {
        (1, Some(t)) if !matches!(t, Ty::Unknown | Ty::Never) => Some(t.clone()),
        _ => None,
    }
}

fn math_pow(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_number(args, 0)?;
    want_number(args, 1)?;
    Ok(number_result(args))
}

fn math_binary(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_number(args, 0)?;
    want_number(args, 1)?;
    Ok(number_result(args))
}

fn math_min_max(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    if args[0] == s() && args[1] == s() {
        return Ok(s());
    }
    math_binary(args)
}

fn math_abs(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_number(args, 0)?;
    Ok(args[0].clone())
}

/// `sqrt`, `floor`, `ceil` and `round` give a float; an integer argument gives an `f64`.
/// `atan2(y, x)`: the angle of the point `(x, y)`.
fn math_atan2(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_number(args, 0)?;
    want_number(args, 1)?;
    Ok(Ty::Prim(Prim::F64))
}

fn math_pi(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(Ty::Prim(Prim::F64))
}

fn math_float_fn(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_number(args, 0)?;
    Ok(if is_float_ty(&args[0]) || args[0] == Ty::Unknown {
        args[0].clone()
    } else {
        Ty::Prim(Prim::F64)
    })
}

fn math_to_float(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_number(args, 0)?;
    Ok(Ty::Prim(Prim::F64))
}

fn math_to_int(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_number(args, 0)?;
    Ok(Ty::Prim(Prim::I64))
}

fn math_hypot(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_number(args, 0)?;
    want_number(args, 1)?;
    Ok(Ty::Prim(Prim::F64))
}

/// A Float anywhere among the three bounds gives a Float; three Ints give an Int.
fn math_clamp(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    for i in 0..3 {
        want_number(args, i)?;
    }
    Ok(if (0..3).any(|i| is_float_ty(&args[i])) {
        Ty::Prim(Prim::F64)
    } else {
        args[0].clone()
    })
}

fn math_int_unary(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_int(args, 0)?;
    Ok(Ty::Prim(Prim::I64))
}

fn math_int_binary(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_int(args, 0)?;
    want_int(args, 1)?;
    Ok(Ty::Prim(Prim::I64))
}

fn math_predicate(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_number(args, 0)?;
    Ok(Ty::Prim(Prim::Bool))
}

/// `checked_*` gives an option: `None` when the result does not fit the integer's size.
fn math_checked_binary(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_int(args, 0)?;
    want_int(args, 1)?;
    Ok(Ty::Option(Box::new(args[0].clone())))
}

fn math_wrapping_binary(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_int(args, 0)?;
    want_int(args, 1)?;
    Ok(args[0].clone())
}

fn text_to_text(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    Ok(s())
}

fn text_format(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 1, &s())?;
    Ok(s())
}

fn string_slice(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    want(args, 0, &s())?;
    want_int(args, 1)?;
    want_int(args, 2)?;
    Ok(s())
}

fn string_repeat(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &s())?;
    want_int(args, 1)?;
    Ok(s())
}

fn iter_slice(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    want_int(args, 1)?;
    want_int(args, 2)?;
    Ok(vec_of(elem(args, 0)?))
}

fn iter_concat(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let (a, b) = (elem(args, 0)?, elem(args, 1)?);
    if a == Ty::Unknown {
        return Ok(vec_of(b));
    }
    if !a.accepts(&b) {
        return Err(format!("cannot join a `List[{a}]` and a `List[{b}]`"));
    }
    Ok(vec_of(a))
}

fn iter_range(args: &[Ty]) -> Result<Ty, String> {
    if !(1..=2).contains(&args.len()) {
        return Err(format!("expected 1 or 2 arguments, found {}", args.len()));
    }
    for i in 0..args.len() {
        want_int(args, i)?;
    }
    let ty = args
        .iter()
        .find(|t| !matches!(t, Ty::IntVar(_)))
        .unwrap_or(&args[0]);
    Ok(vec_of(ty.clone()))
}

/// `len(x)`: the number of items of a list, map, set, tuple, text or table, whatever the type.
fn iter_len(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    Ok(Ty::Prim(Prim::U64))
}

fn task_gather(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    match elem(args, 0)? {
        Ty::Task(t) => Ok(Ty::Task(Box::new(vec_of(*t)))),
        Ty::Unknown => Ok(Ty::Task(Box::new(vec_of(Ty::Unknown)))),
        other => Err(format!(
            "`gather` needs a list of tasks, the values of calls of `async fn`s, found a list of `{other}`"
        )),
    }
}

fn task_run(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    match &args[0] {
        Ty::Task(t) => Ok((**t).clone()),
        t if is_dynamic(t) => Ok(Ty::Unknown),
        other => Err(format!("argument 1 must be a task, found `{other}`")),
    }
}

fn task_spawn(args: &[Ty]) -> Result<Ty, String> {
    if args.is_empty() || args.len() > 2 {
        return Err(format!("expected 1 or 2 arguments, found {}", args.len()));
    }
    // The second one, if given, is the function that hears of an error: `(Text) -> ()`.
    if let Some(on_error) = args.get(1)
        && !matches!(on_error, Ty::Fn(params, _) if params.len() == 1)
        && !is_dynamic(on_error)
    {
        return Err(format!(
            "argument 2 must be a function that takes the error message, found `{on_error}`"
        ));
    }
    match &args[0] {
        Ty::Task(_) => Ok(named("TaskHandle")),
        t if is_dynamic(t) => Ok(named("TaskHandle")),
        other => Err(format!("argument 1 must be a task, found `{other}`")),
    }
}

fn task_handle_bool(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(Ty::bool())
}

fn task_handle_wait(args: &[Ty]) -> Result<Ty, String> {
    if args.len() > 1 {
        return Err(format!("expected 0 to 1 argument(s), found {}", args.len()));
    }
    if let Some(a) = args.first() {
        match a {
            Ty::Prim(p) if p.is_numeric() => {}
            Ty::IntVar(_) | Ty::FloatVar(_) | Ty::Unknown | Ty::Never => {}
            other => return Err(format!("timeout must be a number, found `{other}`")),
        }
    }
    Ok(result_of(Ty::Unit, s()))
}

fn task_sleep(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_int(args, 0)?;
    Ok(Ty::Task(Box::new(Ty::Unit)))
}

fn time_sleep(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_int(args, 0)?;
    Ok(Ty::Unit)
}

fn random_uuid(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(s())
}

/// The optional `headers` of a request, a `Map[Text, Text]`.
fn client_headers(args: &[Ty], i: usize) -> Result<(), String> {
    match args.get(i) {
        None => Ok(()),
        Some(Ty::Map(k, v)) if **k == s() && **v == s() => Ok(()),
        Some(t) if is_dynamic(t) => Ok(()),
        Some(other) => Err(format!(
            "argument {} must be the headers, a `Map[Text, Text]`, found `{other}`",
            i + 1
        )),
    }
}

/// `get(url, headers)`, `head` and `delete`: `Result[HttpResponse, Text]`.
fn client_get_batch(args: &[Ty]) -> Result<Ty, String> {
    if !(1..=2).contains(&args.len()) {
        return Err(format!("expected 1 to 2 argument(s), found {}", args.len()));
    }
    want(args, 0, &vec_of(s()))?;
    client_headers(args, 1)?;
    Ok(result_of(
        vec_of(result_of(named("HttpResponse"), s())),
        s(),
    ))
}

fn rate_limit_global(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    want(args, 0, &s())?;
    want_int(args, 1)?;
    match &args[2] {
        Ty::Prim(p) if p.is_numeric() => {}
        Ty::IntVar(_) | Ty::FloatVar(_) => {}
        t if is_dynamic(t) => {}
        other => {
            return Err(format!(
                "argument 3 must be the window in seconds, found `{other}`"
            ));
        }
    }
    Ok(named("RateLimiter"))
}

fn time_sleep_until(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    match &args[0] {
        Ty::Prim(p) if p.is_numeric() => {}
        Ty::IntVar(_) | Ty::FloatVar(_) => {}
        t if is_dynamic(t) => {}
        other => return Err(format!("argument 1 must be epoch seconds, found `{other}`")),
    }
    Ok(Ty::Unit)
}

fn client_no_body(args: &[Ty]) -> Result<Ty, String> {
    if !(1..=2).contains(&args.len()) {
        return Err(format!("expected 1 or 2 arguments, found {}", args.len()));
    }
    want(args, 0, &s())?;
    client_headers(args, 1)?;
    Ok(Ty::Result(Box::new(named("HttpResponse")), Box::new(s())))
}

/// `post(url, body, headers)` and `put`: the body is a `Text` or `Bytes`.
fn client_with_body(args: &[Ty]) -> Result<Ty, String> {
    if !(2..=3).contains(&args.len()) {
        return Err(format!("expected 2 or 3 arguments, found {}", args.len()));
    }
    want(args, 0, &s())?;
    if !s().accepts(&args[1]) && !bytes().accepts(&args[1]) && !is_dynamic(&args[1]) {
        return Err(format!(
            "argument 2 must be the body, a `Text` or `Bytes`, found `{}`",
            args[1]
        ));
    }
    client_headers(args, 2)?;
    Ok(Ty::Result(Box::new(named("HttpResponse")), Box::new(s())))
}

fn response_status_code(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(Ty::Prim(Prim::I64))
}

fn http_header(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(Ty::Option(Box::new(s())))
}

fn http_headers(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(Ty::Map(Box::new(s()), Box::new(s())))
}

fn request_uploads(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(vec_of(named("Upload")))
}

fn upload_optional_text(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(Ty::Option(Box::new(s())))
}

fn http_bytes(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(bytes())
}

fn bytes() -> Ty {
    named("Bytes")
}

/// `std.fs.read_bytes(path)`: `Result[Bytes, Text]`.
fn fs_read_bytes(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(Ty::Result(Box::new(bytes()), Box::new(s())))
}

/// `std.fs.write_bytes(path, bytes)`: `Result[(), Text]`.
fn fs_write_bytes(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &s())?;
    want(args, 1, &bytes())?;
    Ok(Ty::Result(Box::new(Ty::Unit), Box::new(s())))
}

/// `std.bytes.from_text(text)`: `Bytes`.
fn bytes_from_text(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(bytes())
}

/// A `Float`, `List[Float]` (possibly nested) or `Tensor` of `f64`/`f32`.
fn float_buffer(t: &Ty) -> bool {
    match t {
        Ty::Prim(p) => p.is_float(),
        Ty::Vec(inner) => float_buffer(inner),
        Ty::Tensor { elem, .. } => matches!(**elem, Ty::Prim(p) if p.is_float()),
        Ty::Unknown | Ty::Never | Ty::IntVar(_) => true,
        _ => false,
    }
}

/// `bytes_from_floats(values)`: `Bytes` (little-endian f64, row-major).
fn bytes_from_floats(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    if !float_buffer(&args[0]) {
        return Err(format!(
            "argument 1 must be a Float, a List of Floats or a Tensor of f64/f32, found `{}`",
            args[0]
        ));
    }
    Ok(bytes())
}

/// `round_to(x, decimals)`: `Float`/`F32`, tied to NumPy's `np.round`.
fn math_round_to(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_number(args, 0)?;
    want_int(args, 1)?;
    Ok(if is_float_ty(&args[0]) || args[0] == Ty::Unknown {
        args[0].clone()
    } else {
        Ty::Prim(Prim::F64)
    })
}

/// `hex(bytes)` and `base64(bytes)`: `Text`.
fn bytes_to_text(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &bytes())?;
    Ok(s())
}

/// `from_hex(text)` and `from_base64(text)`: `Result[Bytes, Text]`.
fn text_to_bytes_result(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(Ty::Result(Box::new(bytes()), Box::new(s())))
}

/// `sha256(bytes)`: `Bytes`.
fn bytes_to_bytes(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &bytes())?;
    Ok(bytes())
}

/// `hmac_sha256(key, data)`: `Bytes`.
fn bytes_two_to_bytes(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &bytes())?;
    want(args, 1, &bytes())?;
    Ok(bytes())
}

fn bytes_len(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(Ty::Prim(Prim::U64))
}

fn bytes_is_empty(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(Ty::bool())
}

fn bytes_get(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_int(args, 0)?;
    Ok(Ty::Option(Box::new(Ty::Prim(Prim::I64))))
}

fn bytes_slice(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_int(args, 0)?;
    want_int(args, 1)?;
    Ok(bytes())
}

fn bytes_concat(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &bytes())?;
    Ok(bytes())
}

fn bytes_to_text_result(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(Ty::Result(Box::new(s()), Box::new(s())))
}

fn bytes_to_list(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(vec_of(Ty::Prim(Prim::I64)))
}

fn sparse() -> Ty {
    named("Sparse")
}

// ---- std.onnx and std.tokenize (#398) ----

/// `std.io.read_stdin()`.
fn read_stdin(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(result_of(s(), s()))
}

fn onnx_value() -> Ty {
    named("OnnxValue")
}

fn ints_ty() -> Ty {
    vec_of(Ty::Prim(Prim::I64))
}

/// `std.onnx.from_tensor(t, shape?)`: an f32 Tensor becomes an OnnxValue without copying its buffer.
fn onnx_from_tensor(args: &[Ty]) -> Result<Ty, String> {
    if !(1..=2).contains(&args.len()) {
        return Err(format!("expected 1 or 2 argument(s), found {}", args.len()));
    }
    match want_tensor(args, 0)? {
        Some((elem, _)) if !matches!(elem, Ty::Prim(Prim::F32)) => {
            return Err(format!(
                "std.onnx.from_tensor: argument 1 must be a `Tensor[f32, ..]`, found `Tensor[{elem}, ..]`"
            ));
        }
        None => return Ok(Ty::Unknown),
        _ => {}
    }
    if args.len() == 2 {
        want(args, 1, &ints_ty())?;
    }
    Ok(onnx_value())
}

/// `std.onnx.ints(values, shape)` / `floats(values, shape)`.
fn onnx_make_ints(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &ints_ty())?;
    want(args, 1, &ints_ty())?;
    Ok(onnx_value())
}

fn onnx_make_floats(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_number_list(args, 0)?;
    want(args, 1, &ints_ty())?;
    Ok(onnx_value())
}

// ---- std.image (#532) ---------------------------------------------------------------

/// The symbolic shape of a decoded image: `Tensor[f32, H, W, 3]`.
fn image_tensor_ty() -> Ty {
    f32_tensor(vec![
        Dim::Named("H".into()),
        Dim::Named("W".into()),
        Dim::Lit(3),
    ])
}

/// Argument 1 of `resize` and `normalize`: a rank-3 `Tensor[f32, H, W, 3]`.
fn want_image_tensor(args: &[Ty], i: usize, name: &str) -> Result<(), String> {
    let Some((elem, shape)) = want_tensor(args, i)? else {
        return Ok(());
    };
    if !matches!(elem, Ty::Prim(Prim::F32)) {
        return Err(format!(
            "std.image.{name}: argument {} must be a `Tensor[f32, H, W, 3]`, found `Tensor[{elem}, ..]`",
            i + 1
        ));
    }
    if shape.len() != 3 || !matches!(shape[2], Dim::Lit(3)) {
        let dims = shape
            .iter()
            .map(Dim::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        return Err(format!(
            "std.image.{name}: argument {} must have shape [H, W, 3], found [{dims}]",
            i + 1
        ));
    }
    Ok(())
}

/// `std.image.load(path: Text)` / `std.image.decode(bytes: Bytes)`.
fn image_load(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(result_of(image_tensor_ty(), s()))
}

fn image_decode(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &bytes())?;
    Ok(result_of(image_tensor_ty(), s()))
}

/// `std.image.resize(t, width, height)`: the new dimensions are known when the program runs.
fn image_resize(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    want_image_tensor(args, 0, "resize")?;
    want_int(args, 1)?;
    want_int(args, 2)?;
    Ok(f32_tensor(vec![
        Dim::Named("height".into()),
        Dim::Named("width".into()),
        Dim::Lit(3),
    ]))
}

/// `std.image.normalize(t, mean, std)`: three finite means and positive standard deviations are
/// checked when the program runs. The shape is the input's, so a statically known one stays known
/// to the native backend.
fn image_normalize(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    want_image_tensor(args, 0, "normalize")?;
    want(args, 1, &vec_of(float()))?;
    want(args, 2, &vec_of(float()))?;
    Ok(match &args[0] {
        Ty::Tensor { elem, shape } if matches!(&**elem, Ty::Prim(Prim::F32)) => {
            f32_tensor(shape.clone())
        }
        _ => image_tensor_ty(),
    })
}

/// `std.onnx.load(path, provider?)` (RFC 0038).
fn onnx_load(args: &[Ty]) -> Result<Ty, String> {
    if !(1..=2).contains(&args.len()) {
        return Err(format!(
            "expected 1 or 2 argument(s) for std.onnx.load, found {}",
            args.len()
        ));
    }
    want(args, 0, &s())?;
    if args.len() == 2 {
        want(args, 1, &s())?;
    }
    Ok(result_of(named("OnnxModel"), s()))
}

/// `std.onnx.providers()` (RFC 0038).
fn onnx_providers(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(vec_of(s()))
}

/// `std.tokenize.load(path)`.
fn sqlite_open(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(result_of(named("SqliteDb"), s()))
}

fn sqlite_method(args: &[Ty]) -> Result<Ty, String> {
    if !(1..=2).contains(&args.len()) {
        return Err(format!("expected 1 to 2 argument(s), found {}", args.len()));
    }
    want(args, 0, &s())?;
    if args.get(1).is_some() {
        sqlite_params_ty(args, 1)?;
    }
    Ok(result_of(s(), s()))
}

fn sqlite_params_ty(args: &[Ty], i: usize) -> Result<(), String> {
    if matches!(args[i], Ty::Prim(Prim::Str) | Ty::Unknown | Ty::Never) {
        return Ok(());
    }
    elem(args, i).map(|_| ())
}

fn sqlite_call(args: &[Ty]) -> Result<Ty, String> {
    if !(2..=3).contains(&args.len()) {
        return Err(format!("expected 2 to 3 argument(s), found {}", args.len()));
    }
    want(args, 0, &s())?;
    want(args, 1, &s())?;
    if args.get(2).is_some() {
        sqlite_params_ty(args, 2)?;
    }
    Ok(Ty::Unknown)
}

#[allow(dead_code)]
fn sqlite_query(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &s())?;
    want(args, 1, &s())?;
    Ok(result_of(s(), s()))
}

#[allow(dead_code)]
fn sqlite_execute(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &s())?;
    want(args, 1, &s())?;
    Ok(result_of(Ty::Prim(Prim::I64), s()))
}

fn infra_plan(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(result_of(s(), s()))
}

fn oidc_verify(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 4)?;
    for i in 0..4 {
        want(args, i, &s())?;
    }
    Ok(result_of(s(), s()))
}

fn infra_one_text(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(result_of(s(), s()))
}

fn infra_create(args: &[Ty]) -> Result<Ty, String> {
    if !(2..=3).contains(&args.len()) {
        return Err(format!("expected 2 to 3 argument(s), found {}", args.len()));
    }
    want(args, 0, &s())?;
    elem(args, 1)?;
    if args.len() == 3 {
        elem(args, 2)?;
    }
    Ok(result_of(s(), s()))
}

#[allow(dead_code)]
fn infra_text_arity_check(args: &[Ty]) -> Result<Ty, String> {
    if !(1..=3).contains(&args.len()) {
        return Err(format!("expected 1 to 3 argument(s), found {}", args.len()));
    }
    want(args, 0, &s())?;
    Ok(result_of(s(), s()))
}

fn infra_text_arity2(args: &[Ty]) -> Result<Ty, String> {
    infra_text_arity(args, 1, 2)
}

fn infra_zero(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(result_of(s(), s()))
}

fn infra_none_or_bool(args: &[Ty]) -> Result<Ty, String> {
    if args.len() > 1 {
        return Err("expected 0 to 1 argument(s)".into());
    }
    if !args.is_empty() && !matches!(args[0], Ty::Prim(Prim::Bool) | Ty::Unknown | Ty::Never) {
        return Err("expected Bool".into());
    }
    Ok(result_of(s(), s()))
}

fn infra_text_arity(args: &[Ty], min: usize, max: usize) -> Result<Ty, String> {
    if !(min..=max).contains(&args.len()) {
        return Err(format!(
            "expected {min} to {max} argument(s), found {}",
            args.len()
        ));
    }
    want(args, 0, &s())?;
    if args.len() > 1 && !matches!(args[1], Ty::Prim(Prim::Str) | Ty::Unknown | Ty::Never) {
        return Err("expected Text".into());
    }
    Ok(result_of(s(), s()))
}

fn gcp_access_token(args: &[Ty]) -> Result<Ty, String> {
    if !(1..=2).contains(&args.len()) {
        return Err(format!("expected 1 to 2 argument(s), found {}", args.len()));
    }
    want(args, 0, &vec_of(s()))?;
    if args.len() == 2 {
        want(args, 1, &s())?;
    }
    Ok(result_of(s(), s()))
}

fn gcp_gcs_read(args: &[Ty]) -> Result<Ty, String> {
    if !(2..=3).contains(&args.len()) {
        return Err(format!("expected 2 to 3 argument(s), found {}", args.len()));
    }
    want(args, 0, &s())?;
    want(args, 1, &s())?;
    if args.len() == 3 {
        want(args, 2, &s())?;
    }
    Ok(result_of(named("Bytes"), s()))
}

fn gcp_gcs_write(args: &[Ty]) -> Result<Ty, String> {
    if !(3..=4).contains(&args.len()) {
        return Err(format!("expected 3 to 4 argument(s), found {}", args.len()));
    }
    want(args, 0, &s())?;
    want(args, 1, &s())?;
    let data_ok = s().accepts(&args[2])
        || matches!(&args[2], Ty::Named(n) if n == "Bytes")
        || matches!(args[2], Ty::Unknown | Ty::Never);
    if !data_ok {
        return Err("std.gcp.gcs_write: argument 3 must be Text or Bytes".into());
    }
    if args.len() == 4 {
        want(args, 3, &s())?;
    }
    Ok(result_of(Ty::Unit, s()))
}

fn gcp_args_text(args: &[Ty], min: usize, max: usize, _name: &str) -> Result<Ty, String> {
    if !(min..=max).contains(&args.len()) {
        return Err(format!(
            "expected {min} to {max} argument(s), found {}",
            args.len()
        ));
    }
    for i in 0..args.len() {
        want(args, i, &s())?;
    }
    Ok(result_of(s(), s()))
}

fn gcp_bigquery_load(args: &[Ty]) -> Result<Ty, String> {
    gcp_args_text(args, 4, 5, "std.gcp.bigquery_load")
}
fn gcp_gcs_list(args: &[Ty]) -> Result<Ty, String> {
    gcp_args_text(args, 1, 3, "std.gcp.gcs_list")
}
fn gcp_pubsub_publish(args: &[Ty]) -> Result<Ty, String> {
    gcp_args_text(args, 3, 4, "std.gcp.pubsub_publish")
}
#[allow(clippy::collapsible_if)]
fn gcp_vertex_generate(args: &[Ty]) -> Result<Ty, String> {
    if !(4..=5).contains(&args.len()) {
        return Err(format!("expected 4 to 5 argument(s), found {}", args.len()));
    }
    for i in 0..4 {
        want(args, i, &s())?;
    }
    if let Some(t) = args.get(4) {
        if !(s().accepts(t) || matches!(t, Ty::Option(_) | Ty::Unknown | Ty::Never)) {
            return Err("expected Text or None".into());
        }
    }
    Ok(result_of(s(), s()))
}

fn gcp_pubsub_pull(args: &[Ty]) -> Result<Ty, String> {
    if !(3..=4).contains(&args.len()) {
        return Err(format!("expected 3 to 4 argument(s), found {}", args.len()));
    }
    want(args, 0, &s())?;
    want(args, 1, &s())?;
    want_int(args, 2)?;
    if args.len() == 4 {
        want_int(args, 3)?;
    }
    Ok(result_of(vec_of(json_value_ty()), s()))
}

fn gcp_pubsub_ack(args: &[Ty]) -> Result<Ty, String> {
    if args.len() != 3 {
        return Err(format!("expected 3 argument(s), found {}", args.len()));
    }
    want(args, 0, &s())?;
    want(args, 1, &s())?;
    want(args, 2, &vec_of(s()))?;
    Ok(result_of(Ty::Unit, s()))
}

fn gcp_bigquery_insert_rows(args: &[Ty]) -> Result<Ty, String> {
    if args.len() != 4 {
        return Err(format!("expected 4 argument(s), found {}", args.len()));
    }
    want(args, 0, &s())?;
    want(args, 1, &s())?;
    want(args, 2, &s())?;
    want(args, 3, &vec_of(json_value_ty()))?;
    Ok(result_of(Ty::Unit, s()))
}

fn gcp_bigquery_query_rows(args: &[Ty]) -> Result<Ty, String> {
    if !(2..=3).contains(&args.len()) {
        return Err(format!("expected 2 to 3 argument(s), found {}", args.len()));
    }
    want(args, 0, &s())?;
    want(args, 1, &s())?;
    if args.len() == 3 {
        want(args, 2, &s())?;
    }
    Ok(result_of(vec_of(json_value_ty()), s()))
}

fn gcp_gcs_write_batch(args: &[Ty]) -> Result<Ty, String> {
    if !(2..=3).contains(&args.len()) {
        return Err(format!("expected 2 to 3 argument(s), found {}", args.len()));
    }
    want(args, 0, &s())?;
    want(args, 1, &vec_of(json_value_ty()))?;
    if args.len() == 3 {
        want(args, 2, &s())?;
    }
    Ok(result_of(vec_of(s()), s()))
}

fn gcp_secret_access(args: &[Ty]) -> Result<Ty, String> {
    if !(2..=4).contains(&args.len()) {
        return Err(format!("expected 2 to 4 argument(s), found {}", args.len()));
    }
    want(args, 0, &s())?;
    want(args, 1, &s())?;
    if let Some(a) = args.get(2)
        && !matches!(
            a,
            Ty::Prim(Prim::Str) | Ty::Prim(Prim::I64) | Ty::IntVar(_) | Ty::Unknown | Ty::Never
        )
    {
        return Err(format!(
            "std.gcp.secret_access: version must be Text or Int, found `{a}`"
        ));
    }
    if args.get(3).is_some() {
        want(args, 3, &s())?;
    }
    Ok(result_of(s(), s()))
}
fn gcp_gcs_copy(args: &[Ty]) -> Result<Ty, String> {
    gcp_args_text(args, 4, 5, "std.gcp.gcs_copy").map(|_| result_of(Ty::Unit, s()))
}
fn gcp_gcs_delete(args: &[Ty]) -> Result<Ty, String> {
    gcp_args_text(args, 2, 3, "std.gcp.gcs_delete").map(|_| result_of(Ty::Unit, s()))
}

fn gcp_bigquery_query(args: &[Ty]) -> Result<Ty, String> {
    if !(2..=3).contains(&args.len()) {
        return Err(format!("expected 2 to 3 argument(s), found {}", args.len()));
    }
    want(args, 0, &s())?;
    want(args, 1, &s())?;
    if args.len() == 3 {
        want(args, 2, &s())?;
    }
    Ok(result_of(s(), s()))
}

fn tokenize_encode_batch(args: &[Ty]) -> Result<Ty, String> {
    if !(3..=4).contains(&args.len()) {
        return Err(format!("expected 3 to 4 argument(s), found {}", args.len()));
    }
    want(args, 0, &named("Tokenizer"))?;
    elem(args, 1)?;
    want_int(args, 2)?;
    if args.len() == 4 && !matches!(args[3], Ty::Prim(Prim::Bool) | Ty::Unknown | Ty::Never) {
        return Err("std.tokenize.encode_batch: argument 4 must be a Bool".into());
    }
    Ok(Ty::Tuple(vec![Ty::Unknown, Ty::Unknown]))
}

fn tokenize_load(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(result_of(named("Tokenizer"), s()))
}

/// `std.tokenize.sentencepiece(model, vocab)`.
fn tokenize_spm(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &s())?;
    want(args, 1, &s())?;
    Ok(result_of(named("Tokenizer"), s()))
}

fn onnx_io(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(vec_of(Ty::Tuple(vec![s(), s(), ints_ty()])))
}

fn onnx_run(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    let inputs = Ty::Map(Box::new(s()), Box::new(onnx_value()));
    want(args, 0, &inputs)?;
    Ok(result_of(inputs, s()))
}

/// `OnnxModel.run_batch(t, chunk?)`: one Runtime call per chunk of rows, with a hint or an
/// automatically picked chunk size (#581).
fn onnx_run_batch(args: &[Ty]) -> Result<Ty, String> {
    if !(1..=2).contains(&args.len()) {
        return Err(format!("expected 1 or 2 argument(s), found {}", args.len()));
    }
    match want_tensor(args, 0)? {
        Some((elem, _)) if !matches!(elem, Ty::Prim(Prim::F32)) => {
            return Err(format!(
                "OnnxModel.run_batch: argument 1 must be a `Tensor[f32, ..]`, found `Tensor[{elem}, ..]`"
            ));
        }
        None => return Ok(result_of(Ty::Unknown, s())),
        _ => {}
    }
    if args.len() == 2 {
        want_int(args, 1)?;
    }
    Ok(result_of(onnx_value(), s()))
}

fn onnx_shape(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(ints_ty())
}

fn onnx_kind(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(s())
}

fn onnx_floats(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(vec_of(Ty::Prim(Prim::F64)))
}

/// `OnnxValue.rows(width)`: split the contiguous f32 buffer into rows of `width` values, without
/// an interpreter loop over `floats()` and `slice` (#580).
fn onnx_rows(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_int(args, 0)?;
    Ok(vec_of(vec_of(Ty::Prim(Prim::F64))))
}

fn onnx_top_k(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_int(args, 0)?;
    want(args, 1, &s())?;
    Ok(vec_of(vec_of(Ty::Tuple(vec![
        Ty::Prim(Prim::I64),
        Ty::Prim(Prim::F64),
    ]))))
}

fn onnx_take_rows(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &ints_ty())?;
    Ok(onnx_value())
}

fn tokenizer_encode(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(result_of(named("Encoding"), s()))
}

fn tokenizer_decode(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &ints_ty())?;
    want(args, 1, &Ty::Prim(Prim::Bool))?;
    Ok(result_of(s(), s()))
}

fn tokenizer_id_of(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(option_of(Ty::Prim(Prim::I64)))
}

fn encoding_ids(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(ints_ty())
}

fn encoding_tokens(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(vec_of(s()))
}

fn encoding_offsets(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(vec_of(Ty::Tuple(vec![
        Ty::Prim(Prim::I64),
        Ty::Prim(Prim::I64),
    ])))
}

fn encoding_words(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(vec_of(option_of(Ty::Prim(Prim::I64))))
}

fn f32_tensor(dims: Vec<Dim>) -> Ty {
    Ty::Tensor {
        elem: Box::new(Ty::Prim(Prim::F32)),
        shape: dims,
    }
}

fn want_tensor_rank(args: &[Ty], i: usize, rank: usize) -> Result<Option<Vec<Dim>>, String> {
    match want_tensor(args, i)? {
        Some((_, dims)) if dims.len() != rank => Err(format!(
            "argument {} must be a tensor of {rank} dimension(s), found `{}`",
            i + 1,
            args[i]
        )),
        Some((_, dims)) => Ok(Some(dims)),
        None => Ok(None),
    }
}

/// `std.sparse.from_rows(rows: List[List[(Int, Float)]], cols: Int)`.
fn sparse_from_rows(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let pair = Ty::Tuple(vec![Ty::Prim(Prim::I64), Ty::Prim(Prim::F64)]);
    want(args, 0, &vec_of(vec_of(pair)))?;
    want_int(args, 1)?;
    Ok(sparse())
}

/// `std.sparse.from_triplets(rows: Int, cols: Int, triplets: List[(Int, Int, Float)])`.
fn sparse_from_triplets(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    want_int(args, 0)?;
    want_int(args, 1)?;
    let t = Ty::Tuple(vec![
        Ty::Prim(Prim::I64),
        Ty::Prim(Prim::I64),
        Ty::Prim(Prim::F64),
    ]);
    want(args, 2, &vec_of(t))?;
    Ok(sparse())
}

fn sparse_from_dense(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_tensor_rank(args, 0, 2)?;
    Ok(sparse())
}

fn sparse_int(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(Ty::Prim(Prim::I64))
}

fn sparse_same(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(sparse())
}

fn sparse_get(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_int(args, 0)?;
    want_int(args, 1)?;
    Ok(Ty::Prim(Prim::F64))
}

fn sparse_row(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_int(args, 0)?;
    Ok(vec_of(Ty::Tuple(vec![
        Ty::Prim(Prim::I64),
        Ty::Prim(Prim::F64),
    ])))
}

fn sparse_select(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &vec_of(Ty::Prim(Prim::I64)))?;
    Ok(sparse())
}

fn sparse_sums(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(vec_of(Ty::Prim(Prim::F64)))
}

fn sparse_counts(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(vec_of(Ty::Prim(Prim::I64)))
}

fn sparse_scale(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_number(args, 0)?;
    Ok(sparse())
}

fn sparse_scale_by(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &vec_of(Ty::Prim(Prim::F64)))?;
    Ok(sparse())
}

/// `m.matvec(x: Tensor[f32, C]) -> Tensor[f32, R]`: the sizes are checked when it runs.
fn sparse_matvec(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_tensor_rank(args, 0, 1)?;
    Ok(f32_tensor(vec![Dim::Named("R".into())]))
}

fn sparse_matmul(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    let k = want_tensor_rank(args, 0, 2)?.map_or(Dim::Named("K".into()), |d| d[1].clone());
    Ok(f32_tensor(vec![Dim::Named("R".into()), k]))
}

fn sparse_to_dense(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(f32_tensor(vec![
        Dim::Named("R".into()),
        Dim::Named("C".into()),
    ]))
}

fn float() -> Ty {
    Ty::Prim(Prim::F64)
}

fn int() -> Ty {
    Ty::Prim(Prim::I64)
}

fn table_pair(schema: Option<String>) -> Ty {
    let t = schema.map_or(Ty::Unknown, Ty::Table);
    Ty::Tuple(vec![t.clone(), t])
}

/// `std.ml.split(t, test_size, seed)`: the training and the test rows.
fn ml_split(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    let schema = want_table(args, 0)?;
    want_number(args, 1)?;
    want_int(args, 2)?;
    Ok(table_pair(schema))
}

fn ml_split_stratified(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 4)?;
    let schema = want_table(args, 0)?;
    want(args, 1, &s())?;
    want_number(args, 2)?;
    want_int(args, 3)?;
    Ok(table_pair(schema))
}

fn ml_split_by_time(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let schema = want_table(args, 0)?;
    want_number(args, 1)?;
    Ok(table_pair(schema))
}

fn ml_k_fold(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    for i in 0..3 {
        want_int(args, i)?;
    }
    Ok(vec_of(Ty::Tuple(vec![vec_of(int()), vec_of(int())])))
}

/// Numbers for a metric: a `List` of numbers, or a tensor of one dimension (a numeric column, the output of a model).
fn want_values(args: &[Ty], i: usize) -> Result<Ty, String> {
    match &args[i] {
        Ty::Tensor { elem, shape } if shape.len() == 1 => Ok((**elem).clone()),
        Ty::Tensor { .. } => Err(format!(
            "argument {} must be a list or a tensor of one dimension, found `{}`",
            i + 1,
            args[i]
        )),
        _ => elem(args, i),
    }
}

fn want_numbers(args: &[Ty], i: usize) -> Result<(), String> {
    match want_values(args, i)? {
        Ty::Prim(p) if p.is_numeric() => Ok(()),
        t if is_dynamic(&t) || matches!(t, Ty::IntVar(_) | Ty::FloatVar(_)) => Ok(()),
        other => Err(format!(
            "argument {} must hold numbers, found `{other}`",
            i + 1
        )),
    }
}

fn ml_regression(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_numbers(args, 0)?;
    want_numbers(args, 1)?;
    Ok(float())
}

/// The true labels and the predicted ones: lists (or tensors of one dimension) of the same element type.
fn want_labels(args: &[Ty]) -> Result<(), String> {
    let (a, b) = (want_values(args, 0)?, want_values(args, 1)?);
    if !a.accepts(&b) && !b.accepts(&a) {
        return Err(format!(
            "the true labels are `{}` and the predictions `{}`; they must be lists of the same type",
            args[0], args[1]
        ));
    }
    Ok(())
}

fn ml_accuracy(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_labels(args)?;
    Ok(float())
}

fn ml_averaged(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    want_labels(args)?;
    want(args, 2, &s())?;
    Ok(float())
}

fn ml_confusion(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_labels(args)?;
    Ok(Ty::Tuple(vec![vec_of(s()), vec_of(vec_of(int()))]))
}

fn ml_report(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_labels(args)?;
    Ok(s())
}

fn ml_roc_auc(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    match want_values(args, 0)? {
        t if t == Ty::bool() || is_dynamic(&t) => {}
        other => {
            return Err(format!(
                "argument 1 must hold `Bool` (is each row positive), found `{other}`"
            ));
        }
    }
    want_numbers(args, 1)?;
    Ok(float())
}

fn ml_scaler_fit(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &vec_of(float()))?;
    Ok(named("Scaler"))
}

fn ml_encoder_fit(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &vec_of(s()))?;
    Ok(named("LabelEncoder"))
}

/// `Features.fit(train, target, numeric, categorical)`.
fn ml_features_fit(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 4)?;
    want_table(args, 0)?;
    want(args, 1, &s())?;
    want(args, 2, &vec_of(s()))?;
    want(args, 3, &vec_of(s()))?;
    Ok(named("Features"))
}

// ---- std.ml.GBDT (#499) --------------------------------------------------------------------------

fn want_f32_matrix(args: &[Ty], i: usize, what: &str) -> Result<Dim, String> {
    match want_tensor(args, i)? {
        Some((elem, shape)) if shape.len() == 2 && Ty::Prim(Prim::F32).accepts(&elem) => {
            Ok(shape[0].clone())
        }
        Some((_, shape)) => Err(format!(
            "`{what}` needs a Tensor[f32, N, D], found shape {}",
            shape_str(&shape)
        )),
        None => Ok(Dim::Named("N".into())),
    }
}

fn want_f32_vector(args: &[Ty], i: usize, what: &str) -> Result<(), String> {
    match want_tensor(args, i)? {
        Some((elem, shape)) if shape.len() == 1 && Ty::Prim(Prim::F32).accepts(&elem) => Ok(()),
        Some((_, shape)) => Err(format!(
            "`{what}` needs a Tensor[f32, N], found shape {}",
            shape_str(&shape)
        )),
        None => Ok(()),
    }
}

fn gbdt_params(args: &[Ty], i: usize) -> Result<(), String> {
    match &args[i] {
        Ty::Map(k, v)
            if **k == s() && (Ty::Prim(Prim::F64).accepts(v) || Ty::Prim(Prim::F32).accepts(v)) =>
        {
            Ok(())
        }
        Ty::Unknown | Ty::Never => Ok(()),
        other => Err(format!(
            "argument {} must be a `Map[Text, Float]`, found `{other}`",
            i + 1
        )),
    }
}

fn gbdt_fit(args: &[Ty], valid: bool) -> Result<Ty, String> {
    arity(args, if valid { 7 } else { 5 })?;
    want_f32_matrix(args, 0, "std.ml.GBDT.fit")?;
    want_f32_vector(args, 1, "std.ml.GBDT.fit")?;
    if valid {
        want_f32_matrix(args, 2, "std.ml.GBDT.fit_valid")?;
        want_f32_vector(args, 3, "std.ml.GBDT.fit_valid")?;
        want(args, 4, &s())?;
        gbdt_params(args, 5)?;
        want_int(args, 6)?;
    } else {
        want(args, 2, &s())?;
        gbdt_params(args, 3)?;
        want_int(args, 4)?;
    }
    Ok(named("GBDT"))
}

fn gbdt_fit_plain(args: &[Ty]) -> Result<Ty, String> {
    gbdt_fit(args, false)
}

fn gbdt_fit_valid(args: &[Ty]) -> Result<Ty, String> {
    gbdt_fit(args, true)
}

fn gbdt_predict(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    let n = want_f32_matrix(args, 0, "std.ml.GBDT.predict")?;
    Ok(f32_tensor(vec![n]))
}

fn gbdt_predict_fn(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    match &args[0] {
        Ty::Named(n) if n == "GBDT" => {}
        Ty::Unknown | Ty::Never => {}
        other => return Err(format!("argument 1 must be a `GBDT`, found `{other}`")),
    }
    let n = want_f32_matrix(args, 1, "std.ml.GBDT.predict")?;
    Ok(f32_tensor(vec![n]))
}

fn gbdt_proba_fn(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let n = want_f32_matrix(args, 1, "std.ml.GBDT.predict_proba")?;
    let _ = n;
    Ok(Ty::Unknown)
}

fn gbdt_proba_result(_: &[Ty], expected: &Ty) -> Result<Ty, String> {
    expect_tensor(expected, "std.ml::GBDT::predict_proba")?;
    Ok(expected.clone())
}

fn gbdt_int(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(Ty::Prim(Prim::I64))
}

fn gbdt_texts(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(vec_of(s()))
}

fn gbdt_importances(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(Ty::Map(Box::new(s()), Box::new(float())))
}

fn ml_log_loss(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_numbers(args, 0)?;
    want_numbers(args, 1)?;
    Ok(float())
}

/// Evaluation metrics over compact numeric columns (RFC 0055 §2, #665).
fn metrics_metric(args: &[Ty], max: usize) -> Result<Ty, String> {
    if !(2..=max).contains(&args.len()) {
        return Err(format!(
            "expected 2 to {max} argument(s), found {}",
            args.len()
        ));
    }
    want_numbers(args, 0)?;
    want_numbers(args, 1)?;
    if args.len() == 3 {
        want(args, 2, &float())?;
    }
    Ok(float())
}

fn metrics_auc(args: &[Ty]) -> Result<Ty, String> {
    metrics_metric(args, 2)
}
fn metrics_rank_sum(args: &[Ty]) -> Result<Ty, String> {
    metrics_metric(args, 2)
}
fn metrics_f1(args: &[Ty]) -> Result<Ty, String> {
    metrics_metric(args, 3)
}
fn metrics_log_loss(args: &[Ty]) -> Result<Ty, String> {
    metrics_metric(args, 2)
}

fn floats_to_floats(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &vec_of(float()))?;
    Ok(vec_of(float()))
}

fn no_args_float(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(float())
}

fn encoder_encode(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &vec_of(s()))?;
    Ok(vec_of(int()))
}

fn encoder_decode(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &vec_of(int()))?;
    Ok(vec_of(s()))
}

fn no_args_texts(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(vec_of(s()))
}

fn no_args_text(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(s())
}

fn features_transform(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_table(args, 0)?;
    Ok(Ty::Tensor {
        elem: Box::new(Ty::Prim(Prim::F32)),
        shape: vec![Dim::Named("N".into()), Dim::Named("D".into())],
    })
}

fn sparse_ty() -> Ty {
    named("Sparse")
}

fn floats_ty() -> Ty {
    vec_of(Ty::Prim(Prim::F64))
}

fn objective_ty() -> Ty {
    Ty::Tuple(vec![Ty::Prim(Prim::F64), floats_ty()])
}

/// `logistic_objective(x, y, theta, classes, c)`.
fn ml_logistic_objective(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 5)?;
    want(args, 0, &sparse_ty())?;
    want(args, 1, &vec_of(Ty::Prim(Prim::I64)))?;
    want(args, 2, &floats_ty())?;
    want_int(args, 3)?;
    want_number(args, 4)?;
    Ok(objective_ty())
}

fn f64_tensor(dims: Vec<Dim>) -> Ty {
    Ty::Tensor {
        elem: Box::new(Ty::Prim(Prim::F64)),
        shape: dims,
    }
}

fn want_f64_matrix(args: &[Ty], i: usize, what: &str) -> Result<Dim, String> {
    match want_tensor(args, i)? {
        Some((elem, shape)) if shape.len() == 2 && Ty::Prim(Prim::F64).accepts(&elem) => {
            Ok(shape[0].clone())
        }
        Some((_, shape)) => Err(format!(
            "`{what}` needs a Tensor[f64, N, D], found shape {}",
            shape_str(&shape)
        )),
        None => Ok(Dim::Named("N".into())),
    }
}

fn want_f64_vector(args: &[Ty], i: usize, what: &str) -> Result<Dim, String> {
    match want_tensor(args, i)? {
        Some((elem, shape)) if shape.len() == 1 && Ty::Prim(Prim::F64).accepts(&elem) => {
            Ok(shape[0].clone())
        }
        Some((_, shape)) => Err(format!(
            "`{what}` needs a Tensor[f64, N], found shape {}",
            shape_str(&shape)
        )),
        None => Ok(Dim::Named("N".into())),
    }
}

/// `fit_logistic_sgd(x, y, epochs, learning_rate, batch_size, l2)`.
fn ml_fit_logistic_sgd(args: &[Ty]) -> Result<Ty, String> {
    const WHAT: &str = "std.ml.fit_logistic_sgd";
    arity(args, 6)?;
    let n = want_f64_matrix(args, 0, WHAT)?;
    let ny = want_f64_vector(args, 1, WHAT)?;
    if !dims_match(&n, &ny) {
        return Err(format!("`{WHAT}`: x and y have different row counts"));
    }
    want_int(args, 2)?;
    want_number(args, 3)?;
    want_int(args, 4)?;
    want_number(args, 5)?;
    Ok(named("LogisticSGDModel"))
}

/// `fit_logistic_sgd_batches(batches, y_column, epochs, learning_rate, batch_size, l2)`.
fn ml_fit_logistic_sgd_batches(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 6)?;
    want_table(args, 0)?;
    want(args, 1, &s())?;
    want_int(args, 2)?;
    want_number(args, 3)?;
    want_int(args, 4)?;
    want_number(args, 5)?;
    Ok(named("LogisticSGDModel"))
}

/// `predict_logistic_sgd(model, x)`.
fn ml_predict_logistic_sgd(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    match &args[0] {
        Ty::Named(n) if n == "LogisticSGDModel" => {}
        Ty::Unknown | Ty::Never => {}
        other => {
            return Err(format!(
                "argument 1 must be a `LogisticSGDModel`, found `{other}`"
            ));
        }
    }
    let n = want_f64_matrix(args, 1, "std.ml.predict_logistic_sgd")?;
    Ok(f64_tensor(vec![n]))
}

fn ml_sgd_model_weights(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(floats_ty())
}

fn ml_sgd_model_bias(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(Ty::Prim(Prim::F64))
}

/// `fit_logistic(x, y, classes, c, iterations)`.
fn ml_fit_logistic(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 5)?;
    want(args, 0, &sparse_ty())?;
    want(args, 1, &vec_of(Ty::Prim(Prim::I64)))?;
    want_int(args, 2)?;
    want_number(args, 3)?;
    want_int(args, 4)?;
    Ok(floats_ty())
}

/// `squared_hinge_objective(x, y, w, c)`.
fn ml_hinge_objective(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 4)?;
    want(args, 0, &sparse_ty())?;
    want(args, 1, &floats_ty())?;
    want(args, 2, &floats_ty())?;
    want_number(args, 3)?;
    Ok(objective_ty())
}

/// `lbfgs_direction(g, steps, changes)`.
fn ml_lbfgs_direction(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    want(args, 0, &floats_ty())?;
    want(args, 1, &vec_of(floats_ty()))?;
    want(args, 2, &vec_of(floats_ty()))?;
    Ok(floats_ty())
}

/// `grow_forest(columns, y, classes, trees, max_features, max_depth, seed)`: one tuple of flat lists per tree.
fn ml_grow_forest(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 7)?;
    want(args, 0, &vec_of(floats_ty()))?;
    want(args, 1, &floats_ty())?;
    for i in 2..7 {
        want_int(args, i)?;
    }
    let ints = vec_of(Ty::Prim(Prim::I64));
    Ok(vec_of(Ty::Tuple(vec![
        ints.clone(),
        floats_ty(),
        ints.clone(),
        ints,
        vec_of(floats_ty()),
    ])))
}

/// `lda_e_step(x, exp_topic_word, topics, prior, start)`.
fn ml_lda_e_step(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 5)?;
    want(args, 0, &sparse_ty())?;
    want(args, 1, &floats_ty())?;
    want_int(args, 2)?;
    want_number(args, 3)?;
    want(args, 4, &floats_ty())?;
    Ok(Ty::Tuple(vec![floats_ty(), floats_ty()]))
}

/// `std.table.take(t, rows)` for a list of row numbers, or `t.take(n)` for the first `n` rows
/// of a lazy stream.
fn table_take(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let schema = want_table(args, 0)?;
    match &args[1] {
        Ty::Vec(items)
            if **items == int() || matches!(&**items, Ty::IntVar(_)) || is_dynamic(items) => {}
        t if *t == int() || is_dynamic(t) || matches!(t, Ty::IntVar(_)) => {}
        other => {
            return Err(format!(
                "`take` needs a row count or a list of row numbers, found `{other}`"
            ));
        }
    }
    Ok(schema.map_or(Ty::Unknown, Ty::Table))
}

/// `std.table.collect(t)`: force a lazy table into one eager batch.
fn table_collect(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    Ok(want_table(args, 0)?.map_or(Ty::Unknown, Ty::Table))
}

/// A lazy reader: the row type comes from the annotation, as for `read_csv`.
fn lazy_read_check(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &s())?;
    want_int(args, 1)?;
    Ok(Ty::Unknown)
}

/// `std.table.map(t, f)`: apply `f` to each row, keeping the declared row type.
fn table_map(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let schema = want_table(args, 0)?;
    match &args[1] {
        Ty::Fn(p, _) if p.len() == 1 => {}
        Ty::Unknown => {}
        other => return Err(format!("argument 2 must be a function, found `{other}`")),
    }
    Ok(schema.map_or(Ty::Unknown, Ty::Table))
}

/// Whether a type can be a time: seconds since 1970 (a number), an ISO `Date` or a `Timestamp`.
fn time_arg_ok(ty: &Ty) -> bool {
    match ty {
        Ty::Prim(p) if p.is_numeric() || matches!(p, Prim::Date | Prim::Timestamp) => true,
        t if is_dynamic(t) => true,
        Ty::IntVar(_) | Ty::FloatVar(_) | Ty::Unknown | Ty::Never => true,
        _ => false,
    }
}

fn time_check_first(args: &[Ty]) -> Result<(), String> {
    if time_arg_ok(&args[0]) {
        Ok(())
    } else {
        Err(format!(
            "argument 1 must be a `Timestamp`, a `Date` or seconds since 1970, found `{}`",
            args[0]
        ))
    }
}

/// `weekday(t)`, `hour(t)` and `epoch(t)`: a time as seconds since 1970 (a number) or a `Date` or `Timestamp`.
fn time_part(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    time_check_first(args)?;
    Ok(int())
}

fn time_epoch(args: &[Ty]) -> Result<Ty, String> {
    time_part(args)?;
    Ok(float())
}

/// `Generator.new(seed)`.
/// `HttpResponse.new(status, body, headers)`: the body is a `Text` or `Bytes`.
fn http_response_new(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    want_int(args, 0)?;
    if !s().accepts(&args[1]) && !bytes().accepts(&args[1]) {
        return Err(format!(
            "argument 2 must be `Text` or `Bytes`, found `{}`",
            args[1]
        ));
    }
    want(args, 2, &Ty::Map(Box::new(s()), Box::new(s())))?;
    Ok(named("HttpResponse"))
}

fn generator_new(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_int(args, 0)?;
    Ok(named("Generator"))
}

fn generator_int(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_int(args, 0)?;
    want_int(args, 1)?;
    Ok(Ty::Prim(Prim::I64))
}

fn generator_float(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(Ty::Prim(Prim::F64))
}

fn generator_choice(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    elem(args, 0)
}

fn generator_shuffle(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    Ok(vec_of(elem(args, 0)?))
}

fn generator_sample(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let t = elem(args, 0)?;
    want_int(args, 1)?;
    Ok(vec_of(t))
}

fn random_int(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_int(args, 0)?;
    want_int(args, 1)?;
    Ok(Ty::Prim(Prim::I64))
}

/// `format(t, pattern)`: `Text`.
fn time_format(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_number(args, 0)?;
    want(args, 1, &s())?;
    Ok(s())
}

/// `parse(text, pattern)`: `Result[Float, Text]`.
fn time_parse(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &s())?;
    want(args, 1, &s())?;
    Ok(Ty::Result(Box::new(Ty::Prim(Prim::F64)), Box::new(s())))
}

fn time_now(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(Ty::Prim(Prim::F64))
}

/// The parts of a time: the same time as `weekday`, `hour` and `epoch` take, a number of seconds since
/// 1970 or an ISO `Date`/`Timestamp` text (what a `Table` column holds).
fn time_year_month_day(args: &[Ty]) -> Result<Ty, String> {
    time_part(args)?;
    Ok(int())
}

/// `date(year, month, day)` and `datetime(year, month, day, hour, minute, second)`: ISO text, the same
/// representation as the `Date` and `Timestamp` columns of a `Table`.
fn time_date(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    for i in 0..3 {
        want_int(args, i)?;
    }
    Ok(Ty::Prim(Prim::Date))
}

fn time_datetime(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 6)?;
    for i in 0..6 {
        want_int(args, i)?;
    }
    Ok(Ty::Prim(Prim::Timestamp))
}

/// `add_days(t, days)`: a day count on a `Date`, seconds on a number or a `Timestamp`.
fn time_add_days(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let ty = match &args[0] {
        Ty::Prim(Prim::Date) => Ty::Prim(Prim::Date),
        Ty::Prim(Prim::Timestamp) => Ty::Prim(Prim::Timestamp),
        Ty::Prim(p) if p.is_numeric() => float(),
        Ty::Unknown | Ty::Never => Ty::Unknown,
        other => {
            return Err(format!(
                "argument 1 must be a `Date`, a `Timestamp` or seconds since 1970, found `{other}`"
            ));
        }
    };
    want_int(args, 1)?;
    Ok(ty)
}

/// `duration(seconds)`: a length of time. Its methods read the parts and do the arithmetic.
fn time_duration(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_number(args, 0)?;
    Ok(named("Duration"))
}

fn want_duration_ty(args: &[Ty], i: usize) -> Result<(), String> {
    match &args[i] {
        Ty::Named(n) if n == "Duration" => Ok(()),
        Ty::Unknown | Ty::Never => Ok(()),
        other => Err(format!(
            "argument {} must be a `Duration`, found `{other}`",
            i + 1
        )),
    }
}

/// The result type of time arithmetic: a `Date` or `Timestamp` keeps its type, seconds since
/// 1970 stay a `Float`. Operators desugar to these functions, so the result is type-preserving.
fn time_result_ty(t: &Ty) -> Ty {
    match t {
        Ty::Prim(Prim::Date) => Ty::Prim(Prim::Date),
        Ty::Prim(Prim::Timestamp) => Ty::Prim(Prim::Timestamp),
        Ty::Unknown | Ty::Never => Ty::Unknown,
        _ => float(),
    }
}

/// `add(t, d)` and `sub(t, d)`: a time plus or minus a `Duration`.
fn time_add_duration(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    time_check_first(args)?;
    want_duration_ty(args, 1)?;
    Ok(time_result_ty(&args[0]))
}

fn time_sub_duration(args: &[Ty]) -> Result<Ty, String> {
    time_add_duration(args)
}

/// `duration_add(a, b)` and `duration_sub(a, b)`: combine two lengths of time.
fn time_duration_arithmetic(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_duration_ty(args, 0)?;
    want_duration_ty(args, 1)?;
    Ok(named("Duration"))
}

/// `zone_offset(t, zone)` and `from_zone(text, zone)`: `Result[Float, Text]`.
fn time_zone_offset(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    time_check_first(args)?;
    want(args, 1, &s())?;
    Ok(Ty::Result(Box::new(Ty::Prim(Prim::F64)), Box::new(s())))
}

/// `from_zone(text, zone)`: an RFC 3339 wall-clock time and an IANA zone.
fn time_from_zone(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &s())?;
    want(args, 1, &s())?;
    Ok(Ty::Result(Box::new(Ty::Prim(Prim::F64)), Box::new(s())))
}

/// `in_zone(t, zone)` and `add_days_in_zone(t, days, zone)`: `Result[Text, Text]`.
fn time_in_zone(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    time_check_first(args)?;
    want(args, 1, &s())?;
    Ok(Ty::Result(Box::new(s()), Box::new(s())))
}

fn time_add_days_in_zone(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    time_check_first(args)?;
    want_int(args, 1)?;
    want(args, 2, &s())?;
    Ok(Ty::Result(Box::new(Ty::Prim(Prim::F64)), Box::new(s())))
}

/// `Duration.seconds()`, `.minutes()`, `.hours()` and `.days()`: the length as a `Float`.
fn duration_part(_args: &[Ty]) -> Result<Ty, String> {
    Ok(float())
}

fn duration_arithmetic(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_duration_ty(args, 0)?;
    Ok(named("Duration"))
}

fn duration_compare(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_duration_ty(args, 0)?;
    Ok(int())
}

fn map_key_ok(t: &Ty) -> bool {
    match t {
        Ty::Prim(p) => !p.is_float(),
        Ty::Tuple(parts) => parts.iter().all(map_key_ok),
        Ty::Struct(_) => true,
        // The fields of a struct or an enum are checked where their declarations are known.
        Ty::Enum(_) | Ty::IntVar(_) | Ty::Unknown | Ty::Never => true,
        _ => false,
    }
}

fn map_from_entries(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    match elem(args, 0)? {
        Ty::Tuple(parts) if parts.len() == 2 && !map_key_ok(&parts[0]) => Err(format!(
            "a `Map` key must be a `Text`, an integer, a `Bool`, an enum, a tuple or a struct, found `{}`",
            parts[0]
        )),
        Ty::Tuple(parts) if parts.len() == 2 => Ok(Ty::Map(
            Box::new(parts[0].clone()),
            Box::new(parts[1].clone()),
        )),
        Ty::Unknown => Ok(Ty::Unknown),
        other => Err(format!(
            "a `Map` is built from `(key, value)` pairs, found `{other}`"
        )),
    }
}

// ---- tensors -----------------------------------------------------------------------------

fn tensor_of(t: &Ty) -> Option<(Ty, Vec<Dim>)> {
    match t {
        Ty::Tensor { elem, shape } => Some(((**elem).clone(), shape.clone())),
        _ => None,
    }
}

fn is_dynamic(t: &Ty) -> bool {
    matches!(t, Ty::Unknown | Ty::Never)
}

fn want_tensor(args: &[Ty], i: usize) -> Result<Option<(Ty, Vec<Dim>)>, String> {
    if is_dynamic(&args[i]) {
        return Ok(None);
    }
    tensor_of(&args[i])
        .map(Some)
        .ok_or_else(|| format!("argument {} must be a `Tensor`, found `{}`", i + 1, args[i]))
}

fn dims_match(a: &Dim, b: &Dim) -> bool {
    match (a, b) {
        (Dim::Lit(x), Dim::Lit(y)) => x == y,
        _ => true,
    }
}

fn shape_str(shape: &[Dim]) -> String {
    format!(
        "[{}]",
        shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// Element type of a float tensor, if known statically.
fn tensor_elem_prim(e: &Ty) -> Option<Prim> {
    match e {
        Ty::Prim(p) if p.is_float() => Some(*p),
        Ty::FloatVar(_) => Some(Prim::F64),
        _ => None,
    }
}

/// Dtype promotion of RFC 0048 section 2 for a pair of tensor element types.
fn tensor_promote(path: &str, e1: &Ty, e2: &Ty) -> Result<Ty, String> {
    if is_dynamic(e1) || is_dynamic(e2) {
        return Ok(Ty::Unknown);
    }
    let bad = || {
        format!(
            "{path}: cannot combine Tensor[{e1}, ..] and Tensor[{e2}, ..]; convert both to f32 first"
        )
    };
    let (Some(p1), Some(p2)) = (tensor_elem_prim(e1), tensor_elem_prim(e2)) else {
        return Err(bad());
    };
    let out = match (p1, p2) {
        (Prim::F16, Prim::F16) => Prim::F16,
        (Prim::BF16, Prim::BF16) => Prim::BF16,
        (Prim::F16, Prim::BF16) | (Prim::BF16, Prim::F16) => Prim::F32,
        (Prim::F32, Prim::F16 | Prim::BF16 | Prim::F32) | (Prim::F16 | Prim::BF16, Prim::F32) => {
            Prim::F32
        }
        (Prim::F64, p) | (p, Prim::F64) if p.is_float() => Prim::F64,
        _ => return Err(bad()),
    };
    Ok(Ty::Prim(out))
}

/// Result of an element-wise operation on two tensors of compatible shape.
fn elementwise(args: &[Ty]) -> Result<Ty, String> {
    elementwise_path("std.tensor.add", args)
}

fn tensor_sub(args: &[Ty]) -> Result<Ty, String> {
    elementwise_path("std.tensor.sub", args)
}
fn tensor_mul(args: &[Ty]) -> Result<Ty, String> {
    elementwise_path("std.tensor.mul", args)
}
fn tensor_div(args: &[Ty]) -> Result<Ty, String> {
    elementwise_path("std.tensor.div", args)
}

fn elementwise_path(path: &str, args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let (Some((e1, s1)), Some((e2, s2))) = (want_tensor(args, 0)?, want_tensor(args, 1)?) else {
        return Ok(if is_dynamic(&args[0]) {
            args[1].clone()
        } else {
            args[0].clone()
        });
    };
    let elem = tensor_promote(path, &e1, &e2)?;
    let shape = broadcast_dims(path, &s1, &s2)?;
    Ok(Ty::Tensor {
        elem: Box::new(elem),
        shape,
    })
}

/// NumPy-style right-aligned broadcasting of static dimensions.
fn broadcast_dims(path: &str, a: &[Dim], b: &[Dim]) -> Result<Vec<Dim>, String> {
    let rank = a.len().max(b.len());
    let pad_a = rank - a.len();
    let pad_b = rank - b.len();
    let mut out = Vec::with_capacity(rank);
    for axis in 0..rank {
        let da = if axis < pad_a {
            &Dim::Lit(1)
        } else {
            &a[axis - pad_a]
        };
        let db = if axis < pad_b {
            &Dim::Lit(1)
        } else {
            &b[axis - pad_b]
        };
        let dim = match (da, db) {
            (Dim::Lit(1), other) | (other, Dim::Lit(1)) => other.clone(),
            (Dim::Lit(x), Dim::Lit(y)) if x == y => Dim::Lit(*x),
            (Dim::Named(_), other) | (other, Dim::Named(_)) => other.clone(),
            _ => {
                return Err(format!(
                    "{path}: cannot broadcast shapes {} and {} at axis {axis}",
                    shape_str(a),
                    shape_str(b)
                ));
            }
        };
        out.push(dim);
    }
    Ok(out)
}

/// Right-aligned batch broadcast for `matmul`, with the RFC 0048 error message.
fn matmul_batch_dims(a: &[Dim], b: &[Dim]) -> Result<Vec<Dim>, String> {
    let rank = a.len().max(b.len());
    let (pa, pb) = (rank - a.len(), rank - b.len());
    let mut out = Vec::with_capacity(rank);
    for axis in 0..rank {
        let da = if axis < pa {
            &Dim::Lit(1)
        } else {
            &a[axis - pa]
        };
        let db = if axis < pb {
            &Dim::Lit(1)
        } else {
            &b[axis - pb]
        };
        let dim = match (da, db) {
            (Dim::Lit(1), other) | (other, Dim::Lit(1)) => other.clone(),
            (Dim::Lit(x), Dim::Lit(y)) if x == y => Dim::Lit(*x),
            (Dim::Named(_), other) | (other, Dim::Named(_)) => other.clone(),
            _ => {
                return Err(format!(
                    "std.tensor.matmul: cannot broadcast batch dims {} and {}",
                    shape_str(a),
                    shape_str(b)
                ));
            }
        };
        out.push(dim);
    }
    Ok(out)
}

fn want_float_elem(args: &[Ty], i: usize, path: &str) -> Result<(Ty, Vec<Dim>), String> {
    let Some((elem, shape)) = want_tensor(args, i)? else {
        return Ok((Ty::Unknown, Vec::new()));
    };
    if tensor_elem_prim(&elem).is_none() && !is_dynamic(&elem) {
        return Err(format!(
            "{path}: argument {} must be a float tensor, found Tensor[{elem}, ...]",
            i + 1
        ));
    }
    Ok((elem, shape))
}

fn want_axis(args: &[Ty], i: usize, path: &str) -> Result<(), String> {
    match &args[i] {
        Ty::Prim(p) if p.is_int() => Ok(()),
        Ty::Option(inner) if matches!(&**inner, Ty::Prim(p) if p.is_int()) => Ok(()),
        Ty::IntVar(_) | Ty::Unknown | Ty::Never => Ok(()),
        other => Err(format!(
            "{path}: argument {} must be an Int or None, found `{other}`",
            i + 1
        )),
    }
}

fn want_positive_float(args: &[Ty], i: usize, path: &str, what: &str) -> Result<(), String> {
    match &args[i] {
        Ty::Prim(p) if p.is_float() => Ok(()),
        Ty::FloatVar(_) | Ty::IntVar(_) | Ty::Unknown | Ty::Never => Ok(()),
        other => Err(format!("{path}: {what} must be a Float, found `{other}`")),
    }
}

fn tensor_axis_reduce(args: &[Ty], path: &str) -> Result<Ty, String> {
    if !(1..=3).contains(&args.len()) {
        return Err(format!("expected 1 to 3 argument(s), found {}", args.len()));
    }
    want_tensor(args, 0)?;
    if args.len() >= 2 {
        want_axis(args, 1, path)?;
    }
    if args.len() == 3 && !matches!(args[2], Ty::Prim(Prim::Bool) | Ty::Unknown | Ty::Never) {
        return Err(format!(
            "{path}: argument 3 must be a Bool, found `{}`",
            args[2]
        ));
    }
    Ok(Ty::Unknown)
}

fn tensor_sum(args: &[Ty]) -> Result<Ty, String> {
    tensor_axis_reduce(args, "std.tensor.sum")
}
fn tensor_mean(args: &[Ty]) -> Result<Ty, String> {
    tensor_axis_reduce(args, "std.tensor.mean")
}
fn tensor_max(args: &[Ty]) -> Result<Ty, String> {
    tensor_axis_reduce(args, "std.tensor.max")
}
fn tensor_argmax_axis(args: &[Ty]) -> Result<Ty, String> {
    tensor_axis_reduce(args, "std.tensor.argmax")
}
fn tensor_rms_norm(args: &[Ty]) -> Result<Ty, String> {
    tensor_norm(args, "std.tensor.rms_norm", 4)
}
fn tensor_layer_norm(args: &[Ty]) -> Result<Ty, String> {
    tensor_norm(args, "std.tensor.layer_norm", 5)
}

/// `std.tensor.standardize(x, mu?, sd?) -> (x', mu, sd)` (RFC 0055 §1).
fn tensor_standardize(args: &[Ty]) -> Result<Ty, String> {
    if !(1..=3).contains(&args.len()) {
        return Err(format!("expected 1 to 3 argument(s), found {}", args.len()));
    }
    let shape = match want_tensor_rank(args, 0, 2)? {
        Some(t) => t,
        None => return Ok(Ty::Unknown),
    };
    let elem = match &args[0] {
        Ty::Tensor { elem, .. } => (**elem).clone(),
        _ => Ty::Unknown,
    };
    if !(matches!(&elem, Ty::Prim(Prim::F64))
        || matches!(&elem, Ty::FloatVar(_) | Ty::Unknown | Ty::Never))
    {
        return Err(format!(
            "std.tensor.standardize: argument 1 must be a Float tensor, found `{elem}`"
        ));
    }
    let cols = shape.get(1).cloned().unwrap_or(Dim::Named("D".into()));
    let mut stats = Vec::new();
    for i in 1..args.len() {
        let ss = match want_tensor_rank(args, i, 1)? {
            Some(t) => t,
            None => {
                stats.push(Ty::Tensor {
                    elem: Box::new(Ty::Prim(Prim::F64)),
                    shape: vec![cols.clone()],
                });
                continue;
            }
        };
        let se = match &args[i] {
            Ty::Tensor { elem, .. } => (**elem).clone(),
            _ => Ty::Unknown,
        };
        if !(matches!(&se, Ty::Prim(Prim::F64))
            || matches!(&se, Ty::FloatVar(_) | Ty::Unknown | Ty::Never))
        {
            return Err(format!(
                "std.tensor.standardize: argument {} must be a Float tensor, found `{se}`",
                i + 1
            ));
        }
        if let (Dim::Lit(a), Dim::Lit(b)) = (&cols, ss.first().unwrap_or(&cols))
            && a != b
        {
            return Err(format!(
                "std.tensor.standardize: argument {} has {} column(s), expected {}",
                i + 1,
                b,
                a
            ));
        }
        stats.push(args[i].clone());
    }
    while stats.len() < 2 {
        stats.push(Ty::Tensor {
            elem: Box::new(Ty::Prim(Prim::F64)),
            shape: vec![cols.clone()],
        });
    }
    Ok(Ty::Tuple(vec![
        args[0].clone(),
        stats[0].clone(),
        stats[1].clone(),
    ]))
}

fn tensor_softmax(args: &[Ty]) -> Result<Ty, String> {
    if !(1..=3).contains(&args.len()) {
        return Err(format!("expected 1 to 3 argument(s), found {}", args.len()));
    }
    want_float_elem(args, 0, "std.tensor.softmax")?;
    if args.len() >= 2
        && !matches!(args[1], Ty::Prim(p) if p.is_int())
        && !matches!(args[1], Ty::IntVar(_) | Ty::Unknown | Ty::Never)
    {
        return Err(format!(
            "std.tensor.softmax: argument 2 must be an Int, found `{}`",
            args[1]
        ));
    }
    if args.len() == 3 {
        match &args[2] {
            Ty::Tensor { elem, .. } if matches!(&**elem, Ty::Prim(Prim::Bool)) => {}
            Ty::Option(inner) if matches!(&**inner, Ty::Tensor { elem, .. } if matches!(&**elem, Ty::Prim(Prim::Bool))) =>
                {}
            Ty::Unknown | Ty::Never => {}
            other => {
                return Err(format!(
                    "std.tensor.softmax: argument 3 must be a Bool tensor or None, found `{other}`"
                ));
            }
        }
    }
    Ok(Ty::Unknown)
}

fn tensor_masked_fill(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    let (elem, xshape) = want_float_elem(args, 0, "std.tensor.masked_fill")?;
    let mask = match want_tensor(args, 1)? {
        Some((Ty::Prim(Prim::Bool), s)) => s,
        Some((other, _)) => {
            return Err(format!(
                "std.tensor.masked_fill: argument 2 must be a Bool tensor, found Tensor[{other}, ...]"
            ));
        }
        None => Vec::new(),
    };
    if !matches!(args[2], Ty::Prim(p) if p.is_float() || p.is_int())
        && !matches!(
            args[2],
            Ty::FloatVar(_) | Ty::IntVar(_) | Ty::Unknown | Ty::Never
        )
    {
        return Err(format!(
            "std.tensor.masked_fill: argument 3 must be a Float, found `{}`",
            args[2]
        ));
    }
    let shape = broadcast_dims("std.tensor.masked_fill", &xshape, &mask)?;
    Ok(Ty::Tensor {
        elem: Box::new(elem),
        shape,
    })
}

fn tensor_causal_mask(args: &[Ty]) -> Result<Ty, String> {
    if !(2..=3).contains(&args.len()) {
        return Err(format!("expected 2 to 3 argument(s), found {}", args.len()));
    }
    for i in 0..args.len() {
        want_int(args, i)?;
    }
    Ok(Ty::Tensor {
        elem: Box::new(Ty::Prim(Prim::Bool)),
        shape: vec![Dim::Named("R".into()), Dim::Named("C".into())],
    })
}

fn tensor_silu(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_float_elem(args, 0, "std.tensor.silu")?;
    Ok(args[0].clone())
}

fn tensor_sin_cos(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_float_elem(args, 0, "std.tensor.sin")?;
    Ok(args[0].clone())
}

fn tensor_gelu(args: &[Ty]) -> Result<Ty, String> {
    if !(1..=2).contains(&args.len()) {
        return Err(format!("expected 1 to 2 argument(s), found {}", args.len()));
    }
    want_float_elem(args, 0, "std.tensor.gelu")?;
    if args.len() == 2 && !matches!(args[1], Ty::Prim(Prim::Bool) | Ty::Unknown | Ty::Never) {
        return Err(format!(
            "std.tensor.gelu: argument 2 must be a Bool, found `{}`",
            args[1]
        ));
    }
    Ok(args[0].clone())
}

fn tensor_norm(args: &[Ty], path: &str, max: usize) -> Result<Ty, String> {
    if !(2..=max).contains(&args.len()) {
        return Err(format!(
            "expected 2 to {max} argument(s), found {}",
            args.len()
        ));
    }
    want_float_elem(args, 0, path)?;
    want_positive_float(args, 1, path, "eps")?;
    if args.len() >= 3
        && !matches!(args[2], Ty::Prim(p) if p.is_int())
        && !matches!(args[2], Ty::IntVar(_) | Ty::Unknown | Ty::Never)
    {
        return Err(format!(
            "{path}: argument 3 must be an Int, found `{}`",
            args[2]
        ));
    }
    for i in 3..args.len() {
        match &args[i] {
            Ty::Tensor { elem, .. } if tensor_elem_prim(elem).is_some() => {}
            Ty::Option(inner) if matches!(&**inner, Ty::Tensor { elem, .. } if tensor_elem_prim(elem).is_some()) =>
                {}
            Ty::Unknown | Ty::Never => {}
            other => {
                return Err(format!(
                    "{path}: argument {} must be a float tensor or None, found `{other}`",
                    i + 1
                ));
            }
        }
    }
    Ok(Ty::Unknown)
}

fn tensor_concat(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_int(args, 1)?;
    let Ty::Vec(item) = &args[0] else {
        if is_dynamic(&args[0]) {
            return Ok(Ty::Unknown);
        }
        return Err(format!(
            "std.tensor.concat: argument 1 must be a list of tensors, found `{}`",
            args[0]
        ));
    };
    let Some((elem, dims)) = tensor_of(item) else {
        if is_dynamic(item) {
            return Ok(Ty::Unknown);
        }
        return Err(format!(
            "std.tensor.concat: the items must be tensors, found `{item}`"
        ));
    };
    if tensor_elem_prim(&elem).is_none() && !is_dynamic(&elem) {
        return Err(format!(
            "std.tensor.concat: the items must be float tensors, found Tensor[{elem}, ...]"
        ));
    }
    Ok(Ty::Tensor {
        elem: Box::new(elem),
        shape: dims,
    })
}

fn tensor_transpose(args: &[Ty]) -> Result<Ty, String> {
    if !(1..=3).contains(&args.len()) {
        return Err(format!("expected 1 to 3 argument(s), found {}", args.len()));
    }
    want_float_elem(args, 0, "std.tensor.transpose")?;
    for i in 1..args.len() {
        want_int(args, i)?;
    }
    Ok(Ty::Unknown)
}

fn tensor_top_k(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let (elem, shape) = want_float_elem(args, 0, "std.tensor.top_k")?;
    if shape.len() != 1 {
        return Err(format!(
            "std.tensor.top_k: needs a rank-1 tensor, found {}",
            shape_str(&shape)
        ));
    }
    want_int(args, 1)?;
    Ok(Ty::Tuple(vec![
        Ty::Tensor {
            elem: Box::new(Ty::Prim(Prim::I64)),
            shape: vec![Dim::Named("K".into())],
        },
        Ty::Tensor {
            elem: Box::new(elem),
            shape: vec![Dim::Named("K".into())],
        },
    ]))
}

fn ml_cfa_loadings(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    want_tensor(args, 0)?;
    want(args, 1, &vec_of(s()))?;
    want(args, 2, &s())?;
    Ok(Ty::Tuple(vec![Ty::Unknown, vec_of(s())]))
}

fn ml_kmeans(args: &[Ty]) -> Result<Ty, String> {
    if !(2..=4).contains(&args.len()) {
        return Err(format!("expected 2 to 4 argument(s), found {}", args.len()));
    }
    want_tensor(args, 0)?;
    for i in 1..args.len() {
        want_int(args, i)?;
    }
    Ok(Ty::Tuple(vec![
        Ty::Tensor {
            elem: Box::new(Ty::Prim(Prim::I64)),
            shape: vec![Dim::Named("N".into())],
        },
        Ty::Unknown,
        Ty::Prim(Prim::F64),
    ]))
}

fn ml_silhouette(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_tensor(args, 0)?;
    want_tensor(args, 1)?;
    Ok(Ty::Prim(Prim::F64))
}

fn ml_kmeans_probs(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    for i in 0..3 {
        want_tensor(args, i)?;
    }
    Ok(vec_of(Ty::Prim(Prim::F64)))
}

fn ml_medoid(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_tensor(args, 0)?;
    want_tensor(args, 1)?;
    Ok(vec_of(Ty::Prim(Prim::F64)))
}

fn ml_mmr(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 4)?;
    want_tensor(args, 0)?;
    want_tensor(args, 1)?;
    want(args, 2, &Ty::Prim(Prim::F64))?;
    want_int(args, 3)?;
    Ok(vec_of(Ty::Prim(Prim::I64)))
}

fn ml_hdbscan(args: &[Ty]) -> Result<Ty, String> {
    if !(2..=3).contains(&args.len()) {
        return Err(format!("expected 2 to 3 argument(s), found {}", args.len()));
    }
    want_tensor(args, 0)?;
    want_int(args, 1)?;
    if args.get(2).is_some() {
        want(args, 2, &s())?;
    }
    Ok(Ty::Tensor {
        elem: Box::new(Ty::Prim(Prim::I64)),
        shape: vec![Dim::Named("N".into())],
    })
}

fn ml_umap(args: &[Ty]) -> Result<Ty, String> {
    if !(2..=4).contains(&args.len()) {
        return Err(format!("expected 2 to 4 argument(s), found {}", args.len()));
    }
    want_tensor(args, 0)?;
    for i in 1..args.len() {
        want_int(args, i)?;
    }
    Ok(Ty::Tensor {
        elem: Box::new(Ty::Prim(Prim::F64)),
        shape: vec![Dim::Named("N".into()), Dim::Named("C".into())],
    })
}

fn ml_ttest_ind(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_tensor(args, 0)?;
    want_tensor(args, 1)?;
    Ok(Ty::Tuple(vec![Ty::Prim(Prim::F64), Ty::Prim(Prim::F64)]))
}

fn tensor_clip(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    want_tensor(args, 0)?;
    for i in 1..=2 {
        match &args[i] {
            Ty::Prim(p) if p.is_float() || p.is_int() => {}
            Ty::Option(_) | Ty::FloatVar(_) | Ty::IntVar(_) | Ty::Unknown | Ty::Never => {}
            other => {
                return Err(format!(
                    "std.tensor.clip: argument {} must be a number or None, found `{other}`",
                    i + 1
                ));
            }
        }
    }
    Ok(args[0].clone())
}

fn tensor_quantile(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_tensor(args, 0)?;
    want_positive_float(args, 1, "std.tensor.quantile", "q")?;
    Ok(Ty::Prim(Prim::F64))
}

fn tensor_searchsorted(args: &[Ty]) -> Result<Ty, String> {
    if !(2..=3).contains(&args.len()) {
        return Err(format!("expected 2 to 3 argument(s), found {}", args.len()));
    }
    want_tensor(args, 0)?;
    want_tensor(args, 1)?;
    if args.len() == 3 {
        want(args, 2, &s())?;
    }
    Ok(Ty::Unknown)
}

fn tensor_bincount(args: &[Ty]) -> Result<Ty, String> {
    if !(1..=2).contains(&args.len()) {
        return Err(format!("expected 1 to 2 argument(s), found {}", args.len()));
    }
    want_tensor(args, 0)?;
    if args.len() == 2 {
        want_int(args, 1)?;
    }
    Ok(Ty::Unknown)
}

fn tensor_unique_counts(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_tensor(args, 0)?;
    Ok(Ty::Tuple(vec![Ty::Unknown, Ty::Unknown]))
}

fn tensor_pairwise(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_tensor(args, 0)?;
    Ok(Ty::Unknown)
}

fn any_to_unknown(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    Ok(Ty::Unknown)
}

fn text_to_int(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(Ty::Option(Box::new(Ty::Prim(Prim::I64))))
}

fn text_to_float(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(Ty::Option(Box::new(Ty::Prim(Prim::F64))))
}

fn crypto_rsa_sign_jwt(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    for i in 0..3 {
        want(args, i, &s())?;
    }
    Ok(result_of(s(), s()))
}

fn text_to_unknown(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(Ty::Unknown)
}

fn tensor_from_table(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_table(args, 0)?;
    Ok(Ty::Unknown)
}

fn tensor_reshape_as(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_tensor(args, 0)?;
    elem(args, 1)?;
    Ok(Ty::Unknown)
}

fn unit2(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &s())?;
    want_tensor(args, 1)?;
    Ok(Ty::Unit)
}

fn tensor_sample(args: &[Ty]) -> Result<Ty, String> {
    if !(2..=5).contains(&args.len()) {
        return Err(format!("expected 2 to 5 argument(s), found {}", args.len()));
    }
    let (_, shape) = want_float_elem(args, 0, "std.tensor.sample")?;
    if shape.len() != 1 {
        return Err(format!(
            "std.tensor.sample: logits must be rank 1, found {}",
            shape_str(&shape)
        ));
    }
    want(args, 1, &named("Generator"))?;
    if args.len() >= 3 {
        want_positive_float(args, 2, "std.tensor.sample", "temperature")?;
    }
    if args.len() >= 4 {
        want_positive_float(args, 3, "std.tensor.sample", "top_p")?;
    }
    if args.len() >= 5 {
        want_int(args, 4)?;
    }
    Ok(Ty::Prim(Prim::I64))
}

fn tensor_convert(args: &[Ty], dst: Prim) -> Result<Ty, String> {
    arity(args, 1)?;
    let path = format!("std.tensor.{}", dst.name());
    let Some((elem, shape)) = want_tensor(args, 0)? else {
        return Ok(Ty::Unknown);
    };
    if tensor_elem_prim(&elem).is_none() && !is_dynamic(&elem) {
        return Err(format!(
            "{path}: argument 1 must be a float tensor, found Tensor[{elem}, ...]"
        ));
    }
    Ok(Ty::Tensor {
        elem: Box::new(Ty::Prim(dst)),
        shape,
    })
}

fn tensor_unary(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_tensor(args, 0)?;
    Ok(args[0].clone())
}

fn tensor_to_f16(args: &[Ty]) -> Result<Ty, String> {
    tensor_convert(args, Prim::F16)
}
fn tensor_to_bf16(args: &[Ty]) -> Result<Ty, String> {
    tensor_convert(args, Prim::BF16)
}
fn tensor_to_f32(args: &[Ty]) -> Result<Ty, String> {
    tensor_convert(args, Prim::F32)
}
fn tensor_to_f64(args: &[Ty]) -> Result<Ty, String> {
    tensor_convert(args, Prim::F64)
}

fn tensor_scale(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_tensor(args, 0)?;
    match &args[1] {
        Ty::Prim(p) if p.is_float() => {}
        Ty::FloatVar(_) | Ty::IntVar(_) | Ty::Unknown | Ty::Never => {}
        other => return Err(format!("argument 2 must be a float, found `{other}`")),
    }
    Ok(args[0].clone())
}

#[allow(clippy::needless_question_mark)]
fn tensor_dot(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let (Some((e1, s1)), Some((e2, s2))) = (want_tensor(args, 0)?, want_tensor(args, 1)?) else {
        return Ok(Ty::Unknown);
    };
    if s1.len() != 1 || s2.len() != 1 {
        return Err("`dot` needs two rank-1 tensors; use `matmul` for matrices".into());
    }
    if !dims_match(&s1[0], &s2[0]) {
        return Err(format!(
            "`dot` operands differ in length: {} and {}",
            s1[0], s2[0]
        ));
    }
    Ok(tensor_promote("std.tensor.dot", &e1, &e2)?)
}

fn tensor_matmul(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let (Some((e1, s1)), Some((e2, s2))) = (want_tensor(args, 0)?, want_tensor(args, 1)?) else {
        return Ok(Ty::Unknown);
    };
    let elem = tensor_promote("std.tensor.matmul", &e1, &e2)?;
    if s1.len() < 2 || s2.is_empty() {
        return Err(format!(
            "std.tensor.matmul: needs rank >= 2 left and rank >= 1 right operand, found {} and {}",
            shape_str(&s1),
            shape_str(&s2)
        ));
    }
    let (m, k1) = (&s1[s1.len() - 2], &s1[s1.len() - 1]);
    let (k2, n) = if s2.len() >= 2 {
        (&s2[s2.len() - 2], &s2[s2.len() - 1])
    } else {
        (&Dim::Lit(0), &s2[0])
    };
    if s2.len() >= 2 && !dims_match(k1, k2) {
        return Err(format!(
            "std.tensor.matmul: inner dimensions {k1} and {k2} do not match"
        ));
    }
    let batch = matmul_batch_dims(&s1[..s1.len() - 2], &s2[..s2.len().saturating_sub(2)])?;
    let mut shape = batch;
    shape.push(m.clone());
    if s2.len() >= 2 {
        shape.push(n.clone());
    }
    Ok(Ty::Tensor {
        elem: Box::new(elem),
        shape,
    })
}

/// Static diagnostic for literal axes that are out of range for a tensor's rank.
pub(crate) fn tensor_static_axis_error(
    name: &str,
    tys: &[Ty],
    checked: &[crate::hir::Expr],
) -> Option<String> {
    use crate::hir::{ExprKind, Lit};
    let lit_int = |e: &crate::hir::Expr| match &e.kind {
        ExprKind::Lit(Lit::Int(n)) => Some(*n as i64),
        _ => None,
    };
    let rank = match tys.first() {
        Some(Ty::Tensor { shape, .. }) => shape.len() as i64,
        Some(Ty::Vec(item)) => match &**item {
            Ty::Tensor { shape, .. } => shape.len() as i64,
            _ => return None,
        },
        _ => return None,
    };
    let bad = |axis: i64, what: &str| {
        let norm = if axis < 0 { axis + rank } else { axis };
        if norm < 0 || norm >= rank {
            Some(format!(
                "std.tensor.{name}: {what} {axis} is out of range for rank {rank}"
            ))
        } else {
            None
        }
    };
    match name {
        "sum" | "mean" | "max" | "argmax" | "softmax" | "rms_norm" | "layer_norm" => checked
            .get(1)
            .and_then(lit_int)
            .and_then(|a| bad(a, "axis")),
        "transpose" => {
            let a0 = checked.get(1).and_then(lit_int).unwrap_or(-2);
            let a1 = checked.get(2).and_then(lit_int).unwrap_or(-1);
            bad(a0, "axis").or_else(|| bad(a1, "axis"))
        }
        "concat" => checked
            .get(2)
            .and_then(lit_int)
            .and_then(|a| bad(a, "axis")),
        _ => None,
    }
}

/// Refines the result type of `std.tensor` calls whose shape depends on *literal* axis,
/// `keepdims`, `k` or list-length arguments. Called by the checker with the checked HIR
/// arguments; returns `None` when the static shape is not known and `Ty::Unknown` is fine.
pub(crate) fn tensor_precise_result(
    name: &str,
    tys: &[Ty],
    checked: &[crate::hir::Expr],
) -> Option<Ty> {
    use crate::hir::{ExprKind, Lit};
    let lit_int = |e: &crate::hir::Expr| match &e.kind {
        ExprKind::Lit(Lit::Int(n)) => Some(*n as i64),
        _ => None,
    };
    let lit_bool = |e: &crate::hir::Expr| match &e.kind {
        ExprKind::Lit(Lit::Bool(b)) => Some(*b),
        _ => None,
    };
    let is_none = |e: &crate::hir::Expr| {
        matches!(
            &e.kind,
            ExprKind::EnumCtor { enum_name, variant, .. } if enum_name == "Option" && variant == "None"
        )
    };
    match name {
        "sum" | "mean" | "max" | "argmax" => {
            let Ty::Tensor { elem, shape } = tys.first()? else {
                return None;
            };
            let rank = shape.len() as i64;
            let axis = match checked.get(1) {
                None => None,
                Some(e) if is_none(e) => None,
                Some(e) => Some(lit_int(e)?),
            };
            let keepdims = match checked.get(2) {
                None => false,
                Some(e) => lit_bool(e)?,
            };
            let is_argmax = name == "argmax";
            let scalar = || {
                if is_argmax {
                    Ty::Prim(Prim::U64)
                } else {
                    (**elem).clone()
                }
            };
            let mut dims = shape.clone();
            match axis {
                None => {
                    if !keepdims {
                        return Some(scalar());
                    }
                    dims = vec![Dim::Lit(1); dims.len()];
                }
                Some(a) => {
                    let norm = if a < 0 { a + rank } else { a };
                    if norm < 0 || norm >= rank {
                        return Some(Ty::Unknown);
                    }
                    let idx = norm as usize;
                    if keepdims {
                        dims[idx] = Dim::Lit(1);
                    } else {
                        dims.remove(idx);
                    }
                    if dims.is_empty() {
                        return Some(scalar());
                    }
                }
            }
            let out_elem = if is_argmax {
                Ty::Prim(Prim::I64)
            } else {
                (**elem).clone()
            };
            Some(Ty::Tensor {
                elem: Box::new(out_elem),
                shape: dims,
            })
        }
        "concat" => {
            let ExprKind::Array(items) = &checked.first()?.kind else {
                return None;
            };
            let axis = lit_int(checked.get(1)?)?;
            let Ty::Vec(item) = &tys[0] else { return None };
            let Ty::Tensor { elem, shape } = &**item else {
                return None;
            };
            let shapes: Vec<Vec<Dim>> = items
                .iter()
                .map(|e| match &e.ty {
                    Ty::Tensor { shape, .. } => Some(shape.clone()),
                    Ty::Unknown => None,
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()?;
            let rank = shape.len() as i64;
            let a = if axis < 0 { axis + rank } else { axis };
            if a < 0 || a >= rank {
                return None;
            }
            let mut out = shapes[0].clone();
            for s in &shapes[1..] {
                if let (Dim::Lit(x), Dim::Lit(y)) = (&out[a as usize], &s[a as usize]) {
                    out[a as usize] = Dim::Lit(x + y);
                } else {
                    out[a as usize] = Dim::Named("N".into());
                }
            }
            Some(Ty::Tensor {
                elem: elem.clone(),
                shape: out,
            })
        }
        "transpose" => {
            let Ty::Tensor { elem, shape } = tys.first()? else {
                return None;
            };
            let rank = shape.len() as i64;
            let a0 = checked.get(1).and_then(lit_int).unwrap_or(-2);
            let a1 = checked.get(2).and_then(lit_int).unwrap_or(-1);
            let norm = |a: i64| if a < 0 { a + rank } else { a };
            let (i, j) = (norm(a0), norm(a1));
            if i < 0 || i >= rank || j < 0 || j >= rank {
                return Some(Ty::Unknown);
            }
            let mut dims = shape.clone();
            dims.swap(i as usize, j as usize);
            Some(Ty::Tensor {
                elem: elem.clone(),
                shape: dims,
            })
        }
        "causal_mask" => {
            let r = lit_int(checked.get(1)?)?;
            let c = lit_int(checked.get(2)?)?;
            Some(Ty::Tensor {
                elem: Box::new(Ty::Prim(Prim::Bool)),
                shape: vec![Dim::Lit(r as u64), Dim::Lit(c as u64)],
            })
        }
        "top_k" => {
            let k = lit_int(checked.get(2)?)?;
            let Ty::Tensor { elem, .. } = tys.first()? else {
                return None;
            };
            Some(Ty::Tuple(vec![
                Ty::Tensor {
                    elem: Box::new(Ty::Prim(Prim::I64)),
                    shape: vec![Dim::Lit(k as u64)],
                },
                Ty::Tensor {
                    elem: elem.clone(),
                    shape: vec![Dim::Lit(k as u64)],
                },
            ]))
        }
        "softmax" | "silu" | "gelu" | "sin" | "cos" | "rms_norm" | "layer_norm" => {
            Some(tys.first()?.clone())
        }
        _ => None,
    }
}

fn static_count(shape: &[Dim]) -> Option<u64> {
    shape.iter().try_fold(1u64, |acc, d| match d {
        Dim::Lit(n) => acc.checked_mul(*n),
        Dim::Named(_) => None,
    })
}

fn expect_tensor(expected: &Ty, what: &str) -> Result<(Ty, Vec<Dim>), String> {
    tensor_of(expected).ok_or_else(|| {
        format!("cannot infer the tensor type of `{what}`; annotate it, e.g. `let t: Tensor[f32, 3] = ...`")
    })
}

fn zeros_check(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(Ty::Unknown)
}

fn zeros_result(_: &[Ty], expected: &Ty) -> Result<Ty, String> {
    expect_tensor(expected, "std::tensor::zeros")?;
    Ok(expected.clone())
}

fn map_new_result(_: &[Ty], expected: &Ty) -> Result<Ty, String> {
    match expected {
        Ty::Map(..) | Ty::Set(..) | Ty::Unknown => Ok(expected.clone()),
        other => Err(format!(
            "`std.map.new()` and `{{}}` make a `Map[K, V]` or a `Set[T]` but the context expects `{other}`; \
             write `let m: Map[Text, Int] = {{}}`"
        )),
    }
}

fn set_elem(t: &Ty) -> Option<Ty> {
    match t {
        Ty::Set(k) => Some((**k).clone()),
        Ty::Unknown | Ty::Never => Some(Ty::Unknown),
        _ => None,
    }
}

fn set_of(args: &[Ty], i: usize) -> Result<Ty, String> {
    set_elem(&args[i])
        .ok_or_else(|| format!("argument {} must be a `Set`, found `{}`", i + 1, args[i]))
}

fn set_new_result(_: &[Ty], expected: &Ty) -> Result<Ty, String> {
    match expected {
        Ty::Set(..) | Ty::Unknown => Ok(expected.clone()),
        other => Err(format!(
            "`std.set.new()` makes a `Set[T]` but the context expects `{other}`; \
             write `let s: Set[Text] = std.set.new()`"
        )),
    }
}

fn set_from_items(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    match elem(args, 0)? {
        Ty::Unknown | Ty::Never => Ok(Ty::Unknown),
        t if !map_key_ok(&t) => Err(format!(
            "a `Set` element must be a `Text`, an integer, a `Bool`, an enum, a tuple or a struct, found `{t}`"
        )),
        t => Ok(Ty::Set(Box::new(t))),
    }
}

fn set_two(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let (a, b) = (set_of(args, 0)?, set_of(args, 1)?);
    if a.accepts(&b) || b.accepts(&a) {
        Ok(Ty::Set(Box::new(a)))
    } else {
        Err(format!(
            "the two sets hold different element types: `{}` and `{}`",
            a, b
        ))
    }
}

fn set_insert(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let s = set_of(args, 0)?;
    match s {
        Ty::Unknown | Ty::Never => Ok(Ty::Unknown),
        t => {
            if !t.accepts(&args[1]) {
                return Err(format!("argument 2 must be a `{}`, found `{}`", t, args[1]));
            }
            Ok(Ty::Set(Box::new(t)))
        }
    }
}

fn set_contains(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let s = set_of(args, 0)?;
    if !matches!(s, Ty::Unknown | Ty::Never) && !s.accepts(&args[1]) {
        return Err(format!(
            "argument 2 must be an element of the Set (`{}`), found `{}`",
            s, args[1]
        ));
    }
    Ok(Ty::bool())
}

/// The bulk operations take a `List[T]` in one call: the loop runs in the runtime, not in the
/// interpreter, which is the way to use a Set over a large amount of data.
fn set_bulk(args: &[Ty], result: Ty) -> Result<Ty, String> {
    arity(args, 2)?;
    let element = set_of(args, 0)?;
    let items = elem(args, 1)?;
    match element {
        Ty::Unknown | Ty::Never => Ok(Ty::Unknown),
        t if !t.accepts(&items) => Err(format!(
            "argument 2 must be a `List[{t}]`, found `{}`",
            args[1]
        )),
        _ => Ok(result),
    }
}

fn set_insert_all(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let element = set_of(args, 0)?;
    let result = Ty::Set(Box::new(element));
    set_bulk(args, result)
}

fn set_contains_all(args: &[Ty]) -> Result<Ty, String> {
    set_bulk(args, vec_of(Ty::bool()))
}

fn set_count_present(args: &[Ty]) -> Result<Ty, String> {
    set_bulk(args, Ty::Prim(Prim::U64))
}

fn set_len(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    set_of(args, 0)?;
    Ok(Ty::Prim(Prim::U64))
}

fn set_is_empty(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    set_of(args, 0)?;
    Ok(Ty::bool())
}

fn set_to_list(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    Ok(vec_of(set_of(args, 0)?))
}

fn set_is_subset(args: &[Ty]) -> Result<Ty, String> {
    set_two(args)?;
    Ok(Ty::bool())
}

fn from_vec_check(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    elem(args, 0)?;
    Ok(Ty::Unknown)
}

fn from_vec_result(_: &[Ty], expected: &Ty) -> Result<Ty, String> {
    expect_tensor(expected, "std::tensor::from_vec")?;
    Ok(expected.clone())
}

fn from_rows_check(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    from_rows_type(args).map(|_| Ty::Unknown)
}

/// `std.tensor.from_rows(rows: List[List[T]])`: a matrix of numbers whose size is that of the rows, known when it runs.
fn from_rows_type(args: &[Ty]) -> Result<Ty, String> {
    let item = match &args[0] {
        Ty::Vec(row) => match &**row {
            Ty::Vec(item) => (**item).clone(),
            Ty::Unknown | Ty::Never => Ty::Unknown,
            other => {
                return Err(format!(
                    "argument 1 must be a list of rows (`List[List[Float]]`), found a list of `{other}`"
                ));
            }
        },
        t if is_dynamic(t) => Ty::Unknown,
        other => {
            return Err(format!(
                "argument 1 must be a list of rows (`List[List[Float]]`), found `{other}`"
            ));
        }
    };
    let elem = match item {
        Ty::Prim(p @ (Prim::F32 | Prim::F64 | Prim::I32 | Prim::I64)) => Ty::Prim(p),
        Ty::IntVar(_) => Ty::Prim(Prim::I64),
        Ty::FloatVar(_) | Ty::Unknown | Ty::Never => Ty::Prim(Prim::F64),
        other => {
            return Err(format!(
                "the rows must hold `Float`, `f32`, `Int` or `i32`, found `{other}`"
            ));
        }
    };
    Ok(Ty::Tensor {
        elem: Box::new(elem),
        shape: vec![Dim::Named("R".into()), Dim::Named("C".into())],
    })
}

/// The annotation wins when it is a matrix whose elements the rows fit (`Tensor[f32, N, D]` for float literals).
fn from_rows_result(args: &[Ty], expected: &Ty) -> Result<Ty, String> {
    let made = from_rows_type(args)?;
    match (expected, &made) {
        (Ty::Tensor { elem, shape }, Ty::Tensor { elem: got, .. })
            if shape.len() == 2
                && (elem == got
                    || (tensor_elem_prim(elem).is_some()
                        && matches!(**got, Ty::Prim(Prim::F64)))) =>
        {
            Ok(expected.clone())
        }
        _ => Ok(made),
    }
}

/// `std.tensor.stack(ts: List[Tensor[f32, ..]])`: a batch with one more leading dimension.
fn tensor_stack(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    let Ty::Vec(item) = &args[0] else {
        if is_dynamic(&args[0]) {
            return Ok(Ty::Unknown);
        }
        return Err(format!(
            "std.tensor.stack: argument 1 must be a list of tensors, found {}",
            args[0]
        ));
    };
    let Some((elem, dims)) = tensor_of(item) else {
        if is_dynamic(item) {
            return Ok(Ty::Unknown);
        }
        return Err(format!(
            "std.tensor.stack: the items must be tensors, found {item}"
        ));
    };
    if !matches!(elem, Ty::Prim(Prim::F32)) {
        return Err(format!(
            "std.tensor.stack: the tensors must be Tensor[f32, ..], found Tensor[{elem}, ..]"
        ));
    }
    let mut shape = vec![Dim::Named("N".into())];
    shape.extend(dims);
    Ok(Ty::Tensor {
        elem: Box::new(elem),
        shape,
    })
}

fn reshape_check(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_tensor(args, 0)?;
    Ok(Ty::Unknown)
}

fn reshape_result(args: &[Ty], expected: &Ty) -> Result<Ty, String> {
    let (_, to) = expect_tensor(expected, "std::tensor::reshape")?;
    if let Some((_, from)) = tensor_of(&args[0])
        && let (Some(a), Some(b)) = (static_count(&from), static_count(&to))
        && a != b
    {
        return Err(format!(
            "cannot reshape {} ({a} elements) into {} ({b} elements)",
            shape_str(&from),
            shape_str(&to)
        ));
    }
    Ok(expected.clone())
}

fn to_vec(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    Ok(match want_tensor(args, 0)? {
        Some((elem, _)) => vec_of(elem),
        None => vec_of(Ty::Unknown),
    })
}

// ---- std.nn: differentiable tensors ----------------------------------------------------------

/// The tape receiver of an operation, or of `var` / `backward`.
fn want_tape(args: &[Ty], i: usize) -> Result<(), String> {
    match &args[i] {
        Ty::Named(n) if n == "Tape" => Ok(()),
        Ty::Unknown | Ty::Never => Ok(()),
        other => Err(format!(
            "argument {} must be a `std.nn.Tape`, found `{other}`",
            i + 1
        )),
    }
}

fn nn_tape_new(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(named("Tape"))
}

fn nn_f32_tensor(args: &[Ty], i: usize) -> Result<(Ty, Vec<Dim>), String> {
    let (elem, shape) = want_tensor(args, i)?.ok_or_else(|| {
        format!(
            "argument {} must be a statically shaped `Tensor[f32, ..]`, found `{}`",
            i + 1,
            args[i]
        )
    })?;
    if !Ty::Prim(Prim::F32).accepts(&elem) {
        return Err(format!(
            "argument {} must have `f32` elements, found `{elem}`",
            i + 1
        ));
    }
    Ok((elem, shape))
}

fn nn_init(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_int(args, 0)?;
    want_int(args, 1)?;
    Ok(Ty::Unknown)
}

fn nn_bind(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    want_tape(args, 0)?;
    want(args, 1, &s())?;
    nn_f32_tensor(args, 2)?;
    Ok(args[2].clone())
}

/// Elementwise operation on two same-shaped tensors, with the tape as the first argument.
fn nn_elementwise(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    want_tape(args, 0)?;
    nn_f32_tensor(args, 1)?;
    nn_f32_tensor(args, 2)?;
    elementwise(&args[1..])
}

fn nn_matmul(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    want_tape(args, 0)?;
    nn_f32_tensor(args, 1)?;
    nn_f32_tensor(args, 2)?;
    tensor_matmul(&args[1..])
}

fn nn_unary(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_tape(args, 0)?;
    nn_f32_tensor(args, 1)?;
    Ok(args[1].clone())
}

fn nn_scale(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    want_tape(args, 0)?;
    nn_f32_tensor(args, 1)?;
    match &args[2] {
        Ty::Prim(p) if p.is_float() => {}
        Ty::FloatVar(_) | Ty::IntVar(_) | Ty::Unknown | Ty::Never => {}
        other => return Err(format!("argument 3 must be a float, found `{other}`")),
    }
    Ok(args[1].clone())
}

fn nn_reduce(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_tape(args, 0)?;
    nn_f32_tensor(args, 1)?;
    Ok(f32_tensor(vec![Dim::Lit(1)]))
}

fn nn_linear(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 4)?;
    want_tape(args, 0)?;
    nn_f32_tensor(args, 1)?;
    let (_, w) = nn_f32_tensor(args, 2)?;
    let (_, b) = nn_f32_tensor(args, 3)?;
    if w.len() != 2 {
        return Err(format!(
            "`std.nn.linear`: weight must be rank 2, found {}",
            shape_str(&w)
        ));
    }
    if b.is_empty()
        || b.len() > 2
        || b.last()
            .is_none_or(|d| !matches!(d, Dim::Lit(1) | Dim::Named(_)))
    {
        return Err(format!(
            "`std.nn.linear`: bias must have one output value per row, found {}",
            shape_str(&b)
        ));
    }
    let z = tensor_matmul(&args[1..3])?;
    if let Ty::Tensor { shape, .. } = &z {
        let trail = &shape[shape.len().saturating_sub(b.len())..];
        if trail.len() != b.len() || !trail.iter().zip(&b).all(|(a, d)| dims_match(a, d)) {
            return Err(format!(
                "`std.nn.linear`: bias shape {} does not match the product {}",
                shape_str(&b),
                shape_str(shape)
            ));
        }
    }
    Ok(z)
}

fn nn_loss(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    want_tape(args, 0)?;
    nn_f32_tensor(args, 1)?;
    nn_f32_tensor(args, 2)?;
    elementwise(&args[1..])?;
    Ok(f32_tensor(vec![Dim::Lit(1)]))
}

fn nn_cross_entropy(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    want_tape(args, 0)?;
    let (_, logits) = nn_f32_tensor(args, 1)?;
    let (_, labels) = nn_f32_tensor(args, 2)?;
    if logits.len() != 2 || labels.len() != 1 || !dims_match(&logits[0], &labels[0]) {
        return Err(format!(
            "`std.nn.cross_entropy`: logits must be [N, C] and labels [N], found {} and {}",
            shape_str(&logits),
            shape_str(&labels)
        ));
    }
    Ok(f32_tensor(vec![Dim::Lit(1)]))
}

fn nn_backward(args: &[Ty]) -> Result<Ty, String> {
    au_args_range(args, 2, 5)?;
    au_backward_common(args, 0)
}

fn nn_grad(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    match &args[0] {
        Ty::Named(n) if n == "Grads" => {}
        Ty::Unknown | Ty::Never => {}
        other => return Err(format!("argument 1 must be `Grads`, found `{other}`")),
    }
    want(args, 1, &s())?;
    // The shape comes from the annotated result, like `std.tensor.from_vec`.
    Ok(Ty::Unknown)
}

fn nn_grad_result(_: &[Ty], expected: &Ty) -> Result<Ty, String> {
    expect_tensor(expected, "std.nn::grad")?;
    Ok(expected.clone())
}

fn nn_param_result(_: &[Ty], expected: &Ty) -> Result<Ty, String> {
    expect_tensor(expected, "std.nn::param")?;
    Ok(expected.clone())
}

fn nn_param(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_tape(args, 0)?;
    want(args, 1, &s())?;
    Ok(Ty::Unknown)
}

fn nn_opt(args: &[Ty], n: usize) -> Result<Ty, String> {
    arity(args, n)?;
    for (i, a) in args.iter().enumerate() {
        match a {
            Ty::Prim(p) if p.is_float() || p.is_int() => {}
            Ty::IntVar(_) | Ty::FloatVar(_) | Ty::Unknown | Ty::Never => {}
            other => {
                return Err(format!(
                    "argument {} must be a number, found `{other}`",
                    i + 1
                ));
            }
        }
    }
    Ok(named("Optimizer"))
}

fn nn_sgd_new(args: &[Ty]) -> Result<Ty, String> {
    nn_opt(args, 1)
}

fn nn_adam_new(args: &[Ty]) -> Result<Ty, String> {
    nn_opt(args, 4)
}

fn nn_method_bind(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &s())?;
    nn_f32_tensor(args, 1)?;
    Ok(args[1].clone())
}

fn nn_method_param(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(Ty::Unknown)
}

fn nn_grad_get(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(Ty::Unknown)
}

fn nn_step(args: &[Ty]) -> Result<Ty, String> {
    au_args_range(args, 2, 4)?;
    au_opt(args, 0)?;
    au_tape(args, 1)?;
    for a in args.iter().skip(2) {
        match a {
            Ty::Prim(p) if p.is_numeric() => {}
            Ty::Named(n) if n == "Accumulator" => {}
            Ty::Option(_) | Ty::Unknown | Ty::Never => {}
            other => {
                return Err(format!(
                    "optional argument must be a step index or Accumulator, found `{other}`"
                ));
            }
        }
    }
    Ok(named("StepReport"))
}

// ---- std.autograd / std.optim (RFC 0051) ----------------------------------------------------------

fn au_tape(args: &[Ty], i: usize) -> Result<(), String> {
    match &args[i] {
        Ty::Named(n) if n == "Tape" => Ok(()),
        Ty::Unknown | Ty::Never => Ok(()),
        other => Err(format!(
            "argument {} must be a `Tape`, found `{other}`",
            i + 1
        )),
    }
}

fn au_var(args: &[Ty], i: usize) -> Result<(), String> {
    match &args[i] {
        Ty::Named(n) if n == "Var" => Ok(()),
        Ty::Unknown | Ty::Never => Ok(()),
        other => Err(format!(
            "argument {} must be a `Var`, found `{other}`",
            i + 1
        )),
    }
}

fn au_grads(args: &[Ty], i: usize) -> Result<(), String> {
    match &args[i] {
        Ty::Named(n) if n == "Grads" => Ok(()),
        Ty::Unknown | Ty::Never => Ok(()),
        other => Err(format!(
            "argument {} must be `Grads`, found `{other}`",
            i + 1
        )),
    }
}

fn au_opt(args: &[Ty], i: usize) -> Result<(), String> {
    match &args[i] {
        Ty::Named(n) if n == "Optimizer" || n == "AdamW" || n == "SGD" || n == "Adam" => Ok(()),
        Ty::Unknown | Ty::Never => Ok(()),
        other => Err(format!(
            "argument {} must be an optimizer, found `{other}`",
            i + 1
        )),
    }
}

fn au_float_tensor(args: &[Ty], i: usize) -> Result<(), String> {
    match want_tensor(args, i)? {
        Some((Ty::Prim(p), _)) if p.is_float() => Ok(()),
        Some((other, _)) => Err(format!(
            "argument {} must be a floating tensor, found `{other}`",
            i + 1
        )),
        None => Ok(()),
    }
}

fn au_opt_bool(args: &[Ty], i: usize) -> Result<(), String> {
    match &args[i] {
        Ty::Prim(Prim::Bool) | Ty::Unknown | Ty::Never => Ok(()),
        other => Err(format!("argument {} must be Bool, found `{other}`", i + 1)),
    }
}

fn au_opt_number(args: &[Ty], i: usize) -> Result<(), String> {
    match &args[i] {
        Ty::Prim(p) if p.is_numeric() => Ok(()),
        Ty::IntVar(_) | Ty::FloatVar(_) | Ty::Unknown | Ty::Never => Ok(()),
        other => Err(format!(
            "argument {} must be a number, found `{other}`",
            i + 1
        )),
    }
}

fn au_args_range(args: &[Ty], low: usize, high: usize) -> Result<(), String> {
    if args.len() < low || args.len() > high {
        Err(format!(
            "expected {low}..={high} argument(s), found {}",
            args.len()
        ))
    } else {
        Ok(())
    }
}

fn au_tape_new(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(named("Tape"))
}

fn au_watch(args: &[Ty]) -> Result<Ty, String> {
    au_args_range(args, 2, 4)?;
    want(args, 0, &s())?;
    au_float_tensor(args, 1)?;
    for i in 2..args.len() {
        au_opt_bool(args, i)?;
    }
    Ok(named("Var"))
}

fn au_freeze(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    au_var(args, 0)?;
    Ok(Ty::Unit)
}

fn au_no_grad(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    au_tape(args, 0)?;
    match &args[1] {
        Ty::Fn(ps, r) if ps.is_empty() => Ok((**r).clone()),
        Ty::Fn(..) => Err("argument 2 must be a function with no parameters".into()),
        Ty::Unknown | Ty::Never => Ok(Ty::Unknown),
        other => Err(format!("argument 2 must be a function, found `{other}`")),
    }
}

fn au_tape_unit(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    au_tape(args, 0)?;
    Ok(Ty::Unit)
}

fn au_loss_value(args: &[Ty], i: usize) -> Result<(), String> {
    match &args[i] {
        Ty::Prim(p) if p.is_float() => Ok(()),
        Ty::FloatVar(_) | Ty::Unknown | Ty::Never => Ok(()),
        _ => au_float_tensor(args, i),
    }
}

fn au_backward_common(args: &[Ty], offset: usize) -> Result<Ty, String> {
    au_tape(args, offset)?;
    au_loss_value(args, offset + 1)?;
    if let Some(a) = args.get(offset + 2) {
        au_opt_bool(std::slice::from_ref(a), 0)?;
    }
    if let Some(a) = args.get(offset + 3) {
        au_opt_bool(std::slice::from_ref(a), 0)?;
    }
    if let Some(a) = args.get(offset + 4) {
        au_opt_number(std::slice::from_ref(a), 0)?;
    }
    Ok(named("Grads"))
}

fn au_backward(args: &[Ty]) -> Result<Ty, String> {
    au_args_range(args, 2, 5)?;
    au_backward_common(args, 0)
}

fn au_method_backward(args: &[Ty]) -> Result<Ty, String> {
    au_args_range(args, 1, 4)?;
    au_loss_value(args, 0)?;
    for (i, a) in args.iter().enumerate().skip(1) {
        if i <= 2 {
            match a {
                Ty::Prim(Prim::Bool) | Ty::Unknown | Ty::Never => {}
                other => return Err(format!("argument {} must be Bool, found `{other}`", i + 1)),
            }
        } else {
            au_opt_number(std::slice::from_ref(a), 0)
                .map_err(|e| e.replace("argument 1", &format!("argument {}", i + 1)))?;
        }
    }
    Ok(named("Grads"))
}

fn au_grad(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    au_grads(args, 0)?;
    au_var(args, 1)?;
    Ok(Ty::Unknown)
}

fn au_checkpoint(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    au_tape(args, 0)?;
    match &args[1] {
        Ty::Fn(ps, r) if ps.len() == 1 && named("Tape").accepts(&ps[0]) => Ok((**r).clone()),
        Ty::Fn(..) => Err("argument 2 must be a function taking a `Tape`".into()),
        Ty::Unknown | Ty::Never => Ok(Ty::Unknown),
        other => Err(format!("argument 2 must be a function, found `{other}`")),
    }
}

fn au_method_checkpoint(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    match &args[0] {
        Ty::Fn(ps, r) if ps.len() == 1 && named("Tape").accepts(&ps[0]) => Ok((**r).clone()),
        Ty::Fn(..) => Err("argument 1 must be a function taking a `Tape`".into()),
        Ty::Unknown | Ty::Never => Ok(Ty::Unknown),
        other => Err(format!("argument 1 must be a function, found `{other}`")),
    }
}

fn au_var_value(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(Ty::Unknown)
}

fn au_no_args_bool(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(Ty::bool())
}

fn au_no_args_text(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(s())
}

fn au_no_args_int(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(Ty::Prim(Prim::I64))
}

fn au_no_args_float(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(Ty::Prim(Prim::F64))
}

fn au_opt_args(args: &[Ty], low: usize, high: usize, numbers: bool) -> Result<Ty, String> {
    au_args_range(args, low, high)?;
    if numbers {
        for a in args {
            au_opt_number(std::slice::from_ref(a), 0)?;
        }
    }
    Ok(named("Optimizer"))
}

fn au_adamw(args: &[Ty]) -> Result<Ty, String> {
    au_args_range(args, 1, 7)?;
    for (i, a) in args.iter().enumerate() {
        if i == 6 {
            au_opt_bool(std::slice::from_ref(a), 0)?;
        } else {
            au_opt_number(std::slice::from_ref(a), 0)?;
        }
    }
    Ok(named("AdamW"))
}

fn au_schedule_args(args: &[Ty], low: usize, high: usize) -> Result<Ty, String> {
    au_args_range(args, low, high)?;
    for a in args {
        match a {
            Ty::Prim(p) if p.is_numeric() => {}
            Ty::IntVar(_) | Ty::FloatVar(_) | Ty::Unknown | Ty::Never => {}
            other => return Err(format!("argument must be a number, found `{other}`")),
        }
    }
    Ok(named("Schedule"))
}

fn au_step(args: &[Ty]) -> Result<Ty, String> {
    au_args_range(args, 2, 4)?;
    au_opt(args, 0)?;
    au_tape(args, 1)?;
    for (i, a) in args.iter().enumerate().skip(2) {
        match a {
            Ty::Option(inner) => match &**inner {
                Ty::Prim(p) if p.is_int() => {}
                Ty::Named(n) if n == "Accumulator" => {}
                Ty::Unknown | Ty::Never => {}
                other => return Err(format!("argument {} has unsupported type `{other}`", i + 1)),
            },
            Ty::Prim(p) if p.is_int() => {}
            Ty::IntVar(_) => {}
            Ty::Named(n) if n == "Accumulator" => {}
            Ty::Unknown | Ty::Never => {}
            other => {
                return Err(format!(
                    "argument {} must be an Int or Accumulator, found `{other}`",
                    i + 1
                ));
            }
        }
    }
    Ok(named("StepReport"))
}

fn au_clip_norm(args: &[Ty]) -> Result<Ty, String> {
    au_args_range(args, 2, 3)?;
    au_tape(args, 0)?;
    au_opt_number(args, 1)?;
    if let Some(a) = args.get(2) {
        au_opt_number(std::slice::from_ref(a), 0)?;
    }
    Ok(Ty::Prim(Prim::F64))
}

fn au_clip_value(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    au_tape(args, 0)?;
    au_opt_number(args, 1)?;
    Ok(Ty::Unit)
}

fn au_accumulate(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    match &args[0] {
        Ty::Prim(p) if p.is_int() => {}
        Ty::IntVar(_) | Ty::Unknown | Ty::Never => {}
        other => return Err(format!("argument 1 must be Int, found `{other}`")),
    }
    Ok(named("Accumulator"))
}

fn au_schedule_step(args: &[Ty]) -> Result<Ty, String> {
    au_args_range(args, 0, 1)?;
    if args.is_empty() {
        return Ok(Ty::Prim(Prim::F64));
    }
    match &args[0] {
        Ty::Prim(p) if p.is_int() => {}
        Ty::IntVar(_) | Ty::Unknown | Ty::Never => {}
        other => return Err(format!("argument 1 must be Int, found `{other}`")),
    }
    Ok(Ty::Prim(Prim::F64))
}

fn au_schedule_lr(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(Ty::Prim(Prim::F64))
}

fn au_set_schedule(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    au_named_type(args, 0, "Schedule")?;
    Ok(Ty::Unit)
}

fn au_named_type(args: &[Ty], i: usize, name: &str) -> Result<(), String> {
    match &args[i] {
        Ty::Named(n) if n == name => Ok(()),
        Ty::Unknown | Ty::Never => Ok(()),
        other => Err(format!(
            "argument {} must be `{name}`, found `{other}`",
            i + 1
        )),
    }
}

fn au_opt_method_step(args: &[Ty]) -> Result<Ty, String> {
    au_args_range(args, 0, 3)?;
    if args.is_empty() {
        return Ok(Ty::Prim(Prim::I64));
    }
    au_tape(args, 0)?;
    for (i, a) in args.iter().enumerate().skip(1) {
        match a {
            Ty::Option(inner) => match &**inner {
                Ty::Prim(p) if p.is_int() => {}
                Ty::Named(n) if n == "Accumulator" => {}
                Ty::Unknown | Ty::Never => {}
                other => return Err(format!("argument {} has unsupported type `{other}`", i + 2)),
            },
            Ty::Prim(p) if p.is_int() => {}
            Ty::IntVar(_) => {}
            Ty::Named(n) if n == "Accumulator" => {}
            Ty::Unknown | Ty::Never => {}
            other => {
                return Err(format!(
                    "argument {} must be an Int or Accumulator, found `{other}`",
                    i + 2
                ));
            }
        }
    }
    Ok(named("StepReport"))
}

fn au_opt_state(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(Ty::Map(Box::new(s()), Box::new(Ty::Unknown)))
}

fn au_load_state(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    match &args[0] {
        Ty::Map(k, _) if s().accepts(k) => {}
        Ty::Unknown | Ty::Never => {}
        other => {
            return Err(format!(
                "argument 1 must be a Map[Text, Tensor], found `{other}`"
            ));
        }
    }
    Ok(Ty::Result(Box::new(Ty::Unit), Box::new(s())))
}

fn au_acc_backward(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    au_tape(args, 0)?;
    au_float_tensor(args, 1)?;
    Ok(Ty::Unit)
}

fn au_expected_tensor(_: &[Ty], expected: &Ty) -> Result<Ty, String> {
    if matches!(expected, Ty::Unknown | Ty::Never) {
        return Ok(Ty::Unknown);
    }
    expect_tensor(expected, "std.autograd")?;
    Ok(expected.clone())
}

fn au_loss(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    au_float_tensor(args, 0)?;
    au_float_tensor(args, 1)?;
    Ok(f32_tensor(vec![Dim::Lit(1)]))
}

fn au_cross_entropy(args: &[Ty]) -> Result<Ty, String> {
    au_args_range(args, 2, 3)?;
    au_float_tensor(args, 0)?;
    au_float_tensor(args, 1)?;
    if let Some(a) = args.get(2) {
        au_opt_number(std::slice::from_ref(a), 0)?;
    }
    Ok(f32_tensor(vec![Dim::Lit(1)]))
}

// ---- RFC 0053 / RFC 0054: LoRA, NF4, SFT data, checkpoints, eval ----

fn generic_check(args: &[Ty], min: usize, max: usize) -> Result<Ty, String> {
    if args.len() < min || args.len() > max {
        return Err(format!(
            "expected {min} to {max} argument(s), found {}",
            args.len()
        ));
    }
    Ok(Ty::Unknown)
}

fn is_named_arg(args: &[Ty], i: usize, name: &str, what: &str) -> Result<(), String> {
    match &args[i] {
        Ty::Named(n) if n == name => Ok(()),
        Ty::Unknown | Ty::Never => Ok(()),
        other => Err(format!(
            "argument {} must be `{what}`, found `{other}`",
            i + 1
        )),
    }
}

fn optional_named(args: &[Ty], i: usize, name: &str) -> Result<(), String> {
    match args.get(i) {
        None => Ok(()),
        Some(Ty::Enum(e)) if e == "None" => Ok(()),
        Some(Ty::Unknown) | Some(Ty::Never) => Ok(()),
        Some(Ty::Named(n)) if n == name => Ok(()),
        Some(Ty::Option(inner)) if matches!(**inner, Ty::Named(ref n) if n == name) => Ok(()),
        Some(other) => Err(format!(
            "argument {} must be `{name}?`, found `{other}`",
            i + 1
        )),
    }
}

fn optional_arg(args: &[Ty], i: usize) -> Result<(), String> {
    match args.get(i) {
        None | Some(Ty::Unknown) | Some(Ty::Never) => Ok(()),
        Some(Ty::Enum(e)) if e == "None" => Ok(()),
        Some(Ty::Option(_)) => Ok(()),
        Some(Ty::Prim(_)) => Ok(()),
        Some(Ty::IntVar(_)) | Some(Ty::FloatVar(_)) => Ok(()),
        Some(other) => Err(format!("argument {} has unexpected type `{other}`", i + 1)),
    }
}

fn r53_quantize_nf4(args: &[Ty]) -> Result<Ty, String> {
    generic_check(args, 1, 4)?;
    let _ = want_tensor(args, 0)?;
    optional_arg(args, 1)?;
    if let Some(Ty::Prim(_) | Ty::IntVar(_) | Ty::Unknown | Ty::Never) = args.get(2) {
    } else {
        return Err("argument 3 must be an Int".into());
    }
    optional_arg(args, 3)?;
    Ok(result_of(named("QuantizedTensor"), s()))
}

fn r53_dequantize_nf4(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    is_named_arg(args, 0, "QuantizedTensor", "QuantizedTensor")?;
    Ok(Ty::Unknown)
}

fn r53_quantized_matmul(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    is_named_arg(args, 0, "QuantizedTensor", "QuantizedTensor")?;
    Ok(Ty::Unknown)
}

fn r53_quantize_model_nf4(args: &[Ty]) -> Result<Ty, String> {
    generic_check(args, 1, 4)?;
    is_named_arg(args, 0, "CausalLM", "CausalLM")?;
    optional_arg(args, 1)?;
    Ok(result_of(named("CausalLM"), s()))
}

fn r53_options_new(args: &[Ty]) -> Result<Ty, String> {
    generic_check(args, 1, 5)?;
    want_int(args, 0)?;
    Ok(named("Options"))
}

fn r53_wrap(args: &[Ty]) -> Result<Ty, String> {
    generic_check(args, 2, 3)?;
    is_named_arg(args, 0, "CausalLM", "CausalLM")?;
    is_named_arg(args, 1, "Options", "Options")?;
    Ok(result_of(named("LoRAModel"), s()))
}

fn r53_lora_params(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    is_named_arg(args, 0, "LoRAModel", "LoRAModel")?;
    Ok(Ty::Map(Box::new(s()), Box::new(Ty::Unknown)))
}

fn r53_lora_set_eval(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    is_named_arg(args, 0, "LoRAModel", "LoRAModel")?;
    Ok(Ty::Unit)
}

fn r53_lora_unit_result(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    is_named_arg(args, 0, "LoRAModel", "LoRAModel")?;
    Ok(result_of(Ty::Unit, s()))
}

fn r53_lora_dir_result(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    is_named_arg(args, 0, "LoRAModel", "LoRAModel")?;
    want(args, 1, &s())?;
    Ok(result_of(Ty::Unit, s()))
}

fn r53_merged_model(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    is_named_arg(args, 0, "LoRAModel", "LoRAModel")?;
    Ok(result_of(named("CausalLM"), s()))
}

fn r53_sft_loss(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    is_named_arg(args, 0, "LoRAModel", "LoRAModel")?;
    is_named_arg(args, 1, "Batch", "Batch")?;
    Ok(f32_tensor(vec![Dim::Lit(1)]))
}

fn r53_trainer_new(args: &[Ty]) -> Result<Ty, String> {
    generic_check(args, 2, 5)?;
    is_named_arg(args, 0, "LoRAModel", "LoRAModel")?;
    is_named_arg(args, 1, "AdamW", "AdamW")?;
    optional_named(args, 2, "Schedule")?;
    Ok(named("LoraTrainer"))
}

fn r53_train_step(args: &[Ty]) -> Result<Ty, String> {
    generic_check(args, 3, 4)?;
    is_named_arg(args, 0, "LoraTrainer", "LoraTrainer")?;
    is_named_arg(args, 1, "LoRAModel", "LoRAModel")?;
    is_named_arg(args, 2, "Batch", "Batch")?;
    Ok(result_of(option_of(Ty::Prim(Prim::F64)), s()))
}

fn r53_load_jsonl(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(result_of(named("Dataset"), s()))
}

fn r53_load_parquet(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    for i in 0..3 {
        want(args, i, &s())?;
    }
    Ok(result_of(named("Dataset"), s()))
}

fn r53_encode_sft(args: &[Ty]) -> Result<Ty, String> {
    generic_check(args, 3, 4)?;
    is_named_arg(args, 0, "Dataset", "Dataset")?;
    is_named_arg(args, 1, "Tokenizer", "Tokenizer")?;
    want_int(args, 2)?;
    Ok(result_of(named("EncodedDataset"), s()))
}

fn r53_batches(args: &[Ty]) -> Result<Ty, String> {
    generic_check(args, 3, 5)?;
    is_named_arg(args, 0, "EncodedDataset", "EncodedDataset")?;
    want_int(args, 1)?;
    want_int(args, 2)?;
    Ok(result_of(vec_of(named("Batch")), s()))
}

fn r54_state_new(args: &[Ty]) -> Result<Ty, String> {
    generic_check(args, 1, 8)?;
    optional_named(args, 1, "AdamW")?;
    optional_named(args, 2, "Schedule")?;
    optional_named(args, 3, "Generator")?;
    Ok(named("State"))
}

fn r54_save(args: &[Ty]) -> Result<Ty, String> {
    generic_check(args, 2, 3)?;
    want(args, 0, &s())?;
    is_named_arg(args, 1, "State", "State")?;
    Ok(result_of(Ty::Unit, s()))
}

fn r54_load(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(result_of(named("State"), s()))
}

fn r54_perplexity(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    is_named_arg(args, 0, "CausalLM", "CausalLM")?;
    is_named_arg(args, 1, "EncodedDataset", "EncodedDataset")?;
    want_int(args, 2)?;
    Ok(result_of(Ty::Prim(Prim::F64), s()))
}

fn r54_exact_match(args: &[Ty]) -> Result<Ty, String> {
    generic_check(args, 4, 6)?;
    is_named_arg(args, 0, "CausalLM", "CausalLM")?;
    is_named_arg(args, 1, "Tokenizer", "Tokenizer")?;
    Ok(result_of(Ty::Prim(Prim::F64), s()))
}

fn r54_latency(args: &[Ty]) -> Result<Ty, String> {
    generic_check(args, 4, 6)?;
    is_named_arg(args, 0, "CausalLM", "CausalLM")?;
    is_named_arg(args, 1, "Tokenizer", "Tokenizer")?;
    Ok(result_of(named("LatencyReport"), s()))
}

/// Const-generic zero-argument/check-arity method signature for the native opaque types.
fn fixed<const N: usize, const R: u8>(args: &[Ty]) -> Result<Ty, String> {
    arity(args, N)?;
    Ok(match R {
        0 => Ty::Unit,
        1 => Ty::Prim(Prim::I64),
        2 => Ty::Prim(Prim::F64),
        3 => Ty::bool(),
        4 => Ty::Unknown,
        5 => vec_of(Ty::Prim(Prim::I64)),
        6 => s(),
        7 => result_of(Ty::Unit, s()),
        8 => Ty::Map(Box::new(s()), Box::new(Ty::Unknown)),
        9 => result_of(named("CausalLM"), s()),
        10 => result_of(named("AdamW"), s()),
        11 => result_of(named("Schedule"), s()),
        12 => result_of(named("Generator"), s()),
        13 => Ty::Map(Box::new(s()), Box::new(s())),
        15 => vec_of(Ty::Unknown),
        16 => f32_tensor(vec![Dim::Lit(1)]),
        17 => named("Value"),
        18 => result_of(option_of(Ty::Prim(Prim::F64)), s()),
        19 => named("Generator"),
        _ => Ty::Unknown,
    })
}

// ---- tables ------------------------------------------------------------------------------

fn want_table(args: &[Ty], i: usize) -> Result<Option<String>, String> {
    match &args[i] {
        Ty::Table(s) => Ok(Some(s.clone())),
        t if is_dynamic(t) => Ok(None),
        other => Err(format!(
            "argument {} must be a `Table`, found `{other}`",
            i + 1
        )),
    }
}

fn json_value_ty() -> Ty {
    named("Value")
}

fn table_from_json(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &vec_of(json_value_ty()))?;
    Ok(Ty::Unknown)
}

fn table_from_json_result(_: &[Ty], expected: &Ty) -> Result<Ty, String> {
    expect_table(expected, "std.table.from_json")
}

fn value_key(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(Ty::Option(Box::new(json_value_ty())))
}

fn value_index(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_int(args, 0)?;
    Ok(Ty::Option(Box::new(json_value_ty())))
}

fn value_as(t: Ty) -> impl Fn(&[Ty]) -> Result<Ty, String> {
    move |args| {
        arity(args, 0)?;
        Ok(Ty::Option(Box::new(t.clone())))
    }
}

fn value_as_text(args: &[Ty]) -> Result<Ty, String> {
    value_as(s())(args)
}

fn value_as_float(args: &[Ty]) -> Result<Ty, String> {
    value_as(Ty::Prim(Prim::F64))(args)
}

fn value_as_int(args: &[Ty]) -> Result<Ty, String> {
    value_as(Ty::Prim(Prim::I64))(args)
}

fn value_as_bool(args: &[Ty]) -> Result<Ty, String> {
    value_as(Ty::bool())(args)
}

fn value_is_null(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(Ty::bool())
}

fn value_kind(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(s())
}

fn value_keys(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(vec_of(s()))
}

fn value_values(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(vec_of(json_value_ty()))
}

fn value_len(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(Ty::Prim(Prim::I64))
}

fn expect_table(expected: &Ty, what: &str) -> Result<Ty, String> {
    match expected {
        Ty::Table(_) => Ok(expected.clone()),
        _ => Err(format!(
            "cannot infer the schema of `{what}`; annotate the result, e.g. `let t: Table[Row] = ...`"
        )),
    }
}

/// `describe()` on a table gives a dynamic `Frame` backed by the same Arrow batch.
fn describe_check(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_table(args, 0)?;
    Ok(Ty::Frame)
}

fn want_frame(args: &[Ty], i: usize) -> Result<(), String> {
    match &args[i] {
        Ty::Frame => Ok(()),
        t if is_dynamic(t) => Ok(()),
        other => Err(format!(
            "argument {} must be a `Frame`, found `{other}`",
            i + 1
        )),
    }
}

fn frame_to_json_check(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_frame(args, 0)?;
    want(args, 1, &s())?;
    Ok(Ty::Unit)
}

fn frame_columns_check(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_frame(args, 0)?;
    Ok(vec_of(s()))
}

/// `std.frame.read_csv(path, columns?) -> Result[Frame, Text]` (RFC 0034): a CSV whose schema is
/// read at run time instead of a declared row type. The optional `columns` names the header the
/// file must have, so a missing header is reported at read time. `frame.column` returns dynamic
/// JSON values rather than a static `List[T?]` because the frame's schema is not known while the
/// program is checked.
fn frame_read_csv_check(args: &[Ty]) -> Result<Ty, String> {
    if !(1..=2).contains(&args.len()) {
        return Err(format!(
            "expected 1 or 2 argument(s) for std.frame.read_csv, found {}",
            args.len()
        ));
    }
    want(args, 0, &s())?;
    if args.len() == 2 {
        let expected = vec_of(s());
        if !expected.accepts(&args[1]) {
            return Err(format!(
                "argument 2 must be `{expected}`, found `{}`",
                args[1]
            ));
        }
    }
    Ok(result_of(Ty::Frame, s()))
}

fn frame_rows_check(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_frame(args, 0)?;
    Ok(vec_of(json_value_ty()))
}

/// `std.frame.from_image_dir(path, classes?, limit?)`. Labels come from the immediate folder name
/// of `path/<class>/*.jpg` (RFC 0045, #588).
fn frame_from_image_dir_check(args: &[Ty]) -> Result<Ty, String> {
    if !(1..=3).contains(&args.len()) {
        return Err(format!("expected 1 to 3 argument(s), found {}", args.len()));
    }
    want(args, 0, &s())?;
    if args.len() >= 2 {
        want(args, 1, &vec_of(s()))?;
    }
    if args.len() >= 3 {
        want_int(args, 2)?;
    }
    Ok(result_of(Ty::Frame, s()))
}

fn frame_column_check(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_frame(args, 0)?;
    want(args, 1, &s())?;
    Ok(vec_of(json_value_ty()))
}

fn read_json_check(args: &[Ty]) -> Result<Ty, String> {
    if !(1..=2).contains(&args.len()) {
        return Err(format!("expected 1 to 2 argument(s), found {}", args.len()));
    }
    want(args, 0, &s())?;
    if args.len() == 2 && !matches!(args[1], Ty::Prim(Prim::Bool) | Ty::Unknown | Ty::Never) {
        return Err("std.table.read_json: argument 2 must be a Bool".into());
    }
    Ok(Ty::Unknown)
}

fn read_check(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(Ty::Unknown)
}

fn read_result(_: &[Ty], expected: &Ty) -> Result<Ty, String> {
    expect_table(expected, "a table reader")
}

fn flight_read_check(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &s())?;
    want(args, 1, &s())?;
    Ok(Ty::Unknown)
}

fn flight_write_check(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    want_table(args, 0)?;
    want(args, 1, &s())?;
    want(args, 2, &s())?;
    Ok(Ty::Unit)
}

fn batches_check(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &s())?;
    want_int(args, 1)?;
    Ok(Ty::Unknown)
}

fn batches_result(_: &[Ty], expected: &Ty) -> Result<Ty, String> {
    match expected {
        Ty::Vec(row) if matches!(**row, Ty::Table(_)) => Ok(expected.clone()),
        _ => Err(
            "cannot infer the schema of a batch reader; annotate the result, e.g. `let parts: List[Table[Row]] = ...`"
                .to_string(),
        ),
    }
}

fn table_split(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let schema = want_table(args, 0)?;
    want_int(args, 1)?;
    Ok(Ty::Vec(Box::new(schema.map_or(Ty::Unknown, Ty::Table))))
}

fn test_assert(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &Ty::bool())?;
    Ok(Ty::Unit)
}

fn test_assert_msg(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &Ty::bool())?;
    want(args, 1, &s())?;
    Ok(Ty::Unit)
}

/// What a test names a function by: a std path as text, or the function itself.
fn mock_target(args: &[Ty]) -> Result<(), String> {
    match &args[0] {
        Ty::Fn(..) => Ok(()),
        t if s().accepts(t) => Ok(()),
        t => Err(format!(
            "argument 1 must be a function or the path of a std function as `Text`, found `{t}`"
        )),
    }
}

fn test_mock(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    mock_target(args)?;
    let Ty::Fn(..) = &args[1] else {
        return Err(format!(
            "argument 2 must be the function that takes its place, found `{}`",
            args[1]
        ));
    };
    if let Ty::Fn(..) = &args[0]
        && !args[0].accepts(&args[1])
    {
        return Err(format!(
            "the replacement must have the type of the function it replaces: `{}`, found `{}`",
            args[0], args[1]
        ));
    }
    Ok(Ty::Unit)
}

fn test_calls(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    mock_target(args)?;
    Ok(Ty::Prim(Prim::I64))
}

fn test_reset_mocks(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(Ty::Unit)
}

fn test_fail(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(Ty::Never)
}

fn debug_dbg(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    Ok(args[0].clone())
}

fn test_assert_eq(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    if args[0].accepts(&args[1]) || args[1].accepts(&args[0]) {
        Ok(Ty::Unit)
    } else {
        Err(format!(
            "cannot compare `{}` with `{}`: they are different types",
            args[0], args[1]
        ))
    }
}

/// A `List` of numbers, `Int` or `Float`, at argument `i`.
fn want_number_list(args: &[Ty], i: usize) -> Result<(), String> {
    match &args[i] {
        Ty::Vec(t) => match **t {
            Ty::Prim(p) if p.is_numeric() => Ok(()),
            Ty::IntVar(_) | Ty::FloatVar(_) | Ty::Unknown | Ty::Never => Ok(()),
            ref other => Err(format!(
                "argument {} must be a List of numbers, found `List[{other}]`",
                i + 1
            )),
        },
        Ty::Unknown | Ty::Never => Ok(()),
        other => Err(format!(
            "argument {} must be a List of numbers, found `{other}`",
            i + 1
        )),
    }
}

/// `std.plot.bar(labels, values, title)`: the SVG as `Text`.
fn plot_bar(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    want(args, 0, &vec_of(s()))?;
    want_number_list(args, 1)?;
    want(args, 2, &s())?;
    Ok(s())
}

/// `std.plot.line(xs, ys, title)`.
fn plot_line(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    want_number_list(args, 0)?;
    want_number_list(args, 1)?;
    want(args, 2, &s())?;
    Ok(s())
}

/// A `Map[Text, List[number]]`: named series or groups.
fn want_series(args: &[Ty], i: usize) -> Result<(), String> {
    match &args[i] {
        Ty::Map(k, v) if **k == s() => {
            want_number_list(std::slice::from_ref(&**v), 0).map_err(|_| {
                format!(
                    "argument {} must be a `Map[Text, List[Float]]`, found `{}`",
                    i + 1,
                    args[i]
                )
            })
        }
        t if is_dynamic(t) => Ok(()),
        other => Err(format!(
            "argument {} must be a `Map[Text, List[Float]]`, found `{other}`",
            i + 1
        )),
    }
}

/// `std.plot.lines(xs, series, title)`.
fn plot_lines(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    want_number_list(args, 0)?;
    want_series(args, 1)?;
    want(args, 2, &s())?;
    Ok(s())
}

/// `std.plot.scatter(xs, ys, groups, title)`.
fn plot_scatter(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 4)?;
    want_number_list(args, 0)?;
    want_number_list(args, 1)?;
    want(args, 2, &vec_of(s()))?;
    want(args, 3, &s())?;
    Ok(s())
}

/// `std.plot.box(groups, title)`.
fn plot_box(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_series(args, 0)?;
    want(args, 1, &s())?;
    Ok(s())
}

/// `std.plot.axis_titles(svg, x, y)`.
fn plot_axis_titles(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    for i in 0..3 {
        want(args, i, &s())?;
    }
    Ok(s())
}

/// `std.plot.histogram(values, bins, title)`.
fn plot_histogram(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    want_number_list(args, 0)?;
    want_int(args, 1)?;
    want(args, 2, &s())?;
    Ok(s())
}

/// `std.env.args()`: `List[Text]`.
fn env_args(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(vec_of(s()))
}

/// `std.process.exit(code)`: never comes back.
fn process_exit(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_int(args, 0)?;
    Ok(Ty::Never)
}

fn zero_to_bool(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(Ty::bool())
}

fn env_live(args: &[Ty]) -> Result<Ty, String> {
    zero_to_bool(args)
}

fn env_get(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(Ty::Option(Box::new(s())))
}

fn env_set(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &s())?;
    want(args, 1, &s())?;
    Ok(Ty::Unit)
}

/// `(status, stdout, stderr)` as a tuple, or the reason the program could not be run.
fn process_result() -> Ty {
    Ty::Result(
        Box::new(Ty::Tuple(vec![Ty::Prim(Prim::I64), s(), s()])),
        Box::new(s()),
    )
}

fn process_run(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &s())?;
    match &args[1] {
        Ty::Vec(item) if **item == s() => {}
        Ty::Unknown => {}
        other => {
            return Err(format!(
                "argument 2 must be a `List[Text]` of arguments, found `{other}`"
            ));
        }
    }
    Ok(process_result())
}

fn process_run_with(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 4)?;
    process_run(&args[..2])?;
    want(args, 2, &s())?;
    want_number(args, 3)?;
    Ok(process_result())
}

fn zero_to_text(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(s())
}

fn fs_read(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(Ty::Result(Box::new(s()), Box::new(s())))
}

fn pg_connect(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(named("PostgresClient"))
}

/// The values for the `$1`, `$2` places: a list of one type, or a tuple.
fn pg_params(args: &[Ty], i: usize) -> Result<(), String> {
    match &args[i] {
        Ty::Vec(_) | Ty::Tuple(_) | Ty::Unknown => Ok(()),
        other => Err(format!(
            "argument {} must be the values for `$1`, `$2`, ... as a list or a tuple, found `{other}`",
            i + 1
        )),
    }
}

fn pg_execute(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &s())?;
    pg_params(args, 1)?;
    Ok(Ty::Result(Box::new(Ty::Prim(Prim::I64)), Box::new(s())))
}

fn pg_query(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &s())?;
    pg_params(args, 1)?;
    Ok(Ty::Unknown)
}

/// `db.query(sql, params)` gives a `Result[List[Row], Text]`; `Row` is the type the context asks for.
fn pg_query_result(_: &[Ty], expected: &Ty) -> Result<Ty, String> {
    let rows = |t: &Ty| matches!(t, Ty::Vec(row) if matches!(**row, Ty::Struct(_) | Ty::Unknown));
    match expected {
        Ty::Result(ok, e) if rows(ok) && e.accepts(&s()) => {
            Ok(Ty::Result(ok.clone(), Box::new(s())))
        }
        Ty::Unknown => Ok(Ty::Unknown),
        _ => Err(
            "cannot infer the rows of `query`; write the type of the row, e.g. \
             `let rows: List[Job] = db.query(sql, params)?`"
                .to_string(),
        ),
    }
}

fn fs_embed(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(s())
}

fn metrics_count(args: &[Ty]) -> Result<Ty, String> {
    if args.is_empty() || args.len() > 3 {
        return Err(format!("expected 1 to 3 arguments, found {}", args.len()));
    }
    want(args, 0, &s())?;
    // `count(name)`, `count(name, by)`, `count(name, labels)` and `count(name, labels, by)`.
    let labels = args.len() == 3 || matches!(args.get(1), Some(Ty::Map(..)));
    if labels {
        match &args[1] {
            Ty::Map(k, v) if **k == s() && **v == s() => {}
            t if is_dynamic(t) => {}
            other => {
                return Err(format!(
                    "argument 2 must be the labels, a `Map[Text, Text]`, found `{other}`"
                ));
            }
        }
        if args.len() == 3 {
            want_int(args, 2)?;
        }
    } else if args.len() == 2 {
        want_int(args, 1)?;
    }
    Ok(Ty::Unit)
}

fn metrics_set(args: &[Ty]) -> Result<Ty, String> {
    if args.len() < 2 || args.len() > 3 {
        return Err(format!("expected 2 or 3 arguments, found {}", args.len()));
    }
    want(args, 0, &s())?;
    want_number(args, 1)?;
    if args.len() == 3 {
        match &args[2] {
            Ty::Map(k, v) if **k == s() && **v == s() => {}
            t if is_dynamic(t) => {}
            other => {
                return Err(format!(
                    "argument 3 must be the labels, a `Map[Text, Text]`, found `{other}`"
                ));
            }
        }
    }
    Ok(Ty::Unit)
}

fn log_write(args: &[Ty]) -> Result<Ty, String> {
    if args.is_empty() || args.len() > 2 {
        return Err(format!("expected 1 or 2 arguments, found {}", args.len()));
    }
    want(args, 0, &s())?;
    if let Some(fields) = args.get(1) {
        match fields {
            Ty::Map(k, v) if **k == s() && **v == s() => {}
            t if is_dynamic(t) => {}
            other => {
                return Err(format!(
                    "argument 2 must be the fields, a `Map[Text, Text]`, found `{other}`"
                ));
            }
        }
    }
    Ok(Ty::Unit)
}

fn fs_write(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &s())?;
    want(args, 1, &s())?;
    Ok(Ty::Result(Box::new(Ty::Unit), Box::new(s())))
}

/// `create_dir(path)` and `remove(path)`: `Result[(), Text]`.
fn fs_unit_result_1(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(Ty::Result(Box::new(Ty::Unit), Box::new(s())))
}

/// `copy(from, to)`: `Result[(), Text]`.
fn fs_unit_result_2(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &s())?;
    want(args, 1, &s())?;
    Ok(Ty::Result(Box::new(Ty::Unit), Box::new(s())))
}

/// `list_dir(path)` and `walk(path)`: `Result[List[Text], Text]`.
fn fs_list(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(Ty::Result(Box::new(vec_of(s())), Box::new(s())))
}

/// `std.path.join(a, b)`: `Text`.
fn path_two_to_text(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &s())?;
    want(args, 1, &s())?;
    Ok(s())
}

/// `parent(path)`, `file_name(path)` and `extension(path)`: `Text?`.
fn path_one_to_option(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(Ty::Option(Box::new(s())))
}

/// `relative(path, base)`: `Text?`.
fn path_two_to_option(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 0, &s())?;
    want(args, 1, &s())?;
    Ok(Ty::Option(Box::new(s())))
}

fn fs_exists(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(Ty::bool())
}

/// `size(path) -> Result[u64, Text]`.
fn fs_size(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(Ty::Result(Box::new(Ty::Prim(Prim::U64)), Box::new(s())))
}

/// `modified(path) -> Result[Float, Text]` and `permissions(path) -> Result[Text, Text]`.
fn fs_info(args: &[Ty], ok: Ty) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(Ty::Result(Box::new(ok), Box::new(s())))
}

fn fs_modified(args: &[Ty]) -> Result<Ty, String> {
    fs_info(args, Ty::Prim(Prim::F64))
}

fn fs_permissions(args: &[Ty]) -> Result<Ty, String> {
    fs_info(args, s())
}

/// `temp_dir()` and `temp_file()`: a path in `Result[Text, Text]`.
fn fs_temp(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 0)?;
    Ok(Ty::Result(Box::new(s()), Box::new(s())))
}

fn fs_read_lines(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(Ty::Result(Box::new(vec_of(s())), Box::new(s())))
}

fn fs_glob(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(Ty::Result(Box::new(vec_of(s())), Box::new(s())))
}

/// `absolute(path)` and `normalize(path)`: `Text`.
fn path_one_to_text(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(s())
}

fn path_bool(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(Ty::bool())
}

fn json_stringify(args: &[Ty]) -> Result<Ty, String> {
    if !(1..=2).contains(&args.len()) {
        return Err(format!("expected 1 or 2 arguments, found {}", args.len()));
    }
    if args.len() == 2 {
        want_int(args, 1)?;
    }
    Ok(s())
}

fn json_parse(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(Ty::Unknown)
}

/// `std.model.save(value, path)`.
fn model_save(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 1, &s())?;
    Ok(Ty::Result(Box::new(Ty::Unit), Box::new(s())))
}

/// `model.save(value, path)` on an `OnnxModel` (RFC 0034). The receiver is a convenience handle;
/// the call means exactly `std.model.save(value, path)`.
fn onnx_model_save(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 1, &s())?;
    Ok(Ty::Result(Box::new(Ty::Unit), Box::new(s())))
}

fn model_to_bytes(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    Ok(Ty::Result(Box::new(bytes()), Box::new(s())))
}

fn model_from_bytes(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &bytes())?;
    Ok(Ty::Unknown)
}

/// `std.model.load_safetensors` / `load_sharded` return a `Result[Map[Text, Tensor], Text]`.
fn model_tensor_map(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(result_of(
        Ty::Map(Box::new(s()), Box::new(Ty::Unknown)),
        s(),
    ))
}

fn named_accepts(args: &[Ty], i: usize, name: &str) -> Result<(), String> {
    match &args[i] {
        Ty::Unknown | Ty::Never => Ok(()),
        t if *t == named(name) => Ok(()),
        Ty::Option(inner) if **inner == named(name) || **inner == Ty::Unknown => Ok(()),
        other => Err(format!(
            "argument {} must be `{name}`, found `{other}`",
            i + 1
        )),
    }
}

fn transformer_load(args: &[Ty]) -> Result<Ty, String> {
    if !(1..=2).contains(&args.len()) {
        return Err(format!("expected 1 to 2 argument(s), found {}", args.len()));
    }
    want(args, 0, &s())?;
    if args.len() == 2 {
        want(args, 1, &Ty::Prim(Prim::Bool))?;
    }
    Ok(result_of(named("CausalLM"), s()))
}

fn kv_cache_new(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 4)?;
    want(args, 0, &named("Config"))?;
    want_int(args, 1)?;
    want_int(args, 2)?;
    want(args, 3, &s())?;
    Ok(named("KVCache"))
}

fn transformer_forward(args: &[Ty]) -> Result<Ty, String> {
    if !(2..=4).contains(&args.len()) {
        return Err(format!("expected 2 to 4 argument(s), found {}", args.len()));
    }
    want(args, 0, &named("CausalLM"))?;
    want(
        args,
        1,
        &Ty::Tensor {
            elem: Box::new(Ty::Prim(Prim::I64)),
            shape: vec![Dim::Named("B".into()), Dim::Named("T".into())],
        },
    )?;
    if args.len() >= 3 {
        named_accepts(args, 2, "KVCache")?;
    }
    if args.len() >= 4 {
        match &args[3] {
            Ty::Unknown | Ty::Never => {}
            Ty::Option(inner) => match &**inner {
                Ty::Unknown => {}
                Ty::Tensor { elem, .. } if matches!(&**elem, Ty::Prim(Prim::Bool)) => {}
                other => return Err(format!("argument 4 must be a Bool Tensor, found `{other}`")),
            },
            other => {
                return Err(format!(
                    "argument 4 must be a Bool Tensor or None, found `{other}`"
                ));
            }
        }
    }
    Ok(Ty::Tuple(vec![
        Ty::Unknown,
        Ty::Option(Box::new(named("KVCache"))),
    ]))
}

fn transformer_generate(args: &[Ty]) -> Result<Ty, String> {
    if !(4..=9).contains(&args.len()) {
        return Err(format!("expected 4 to 9 argument(s), found {}", args.len()));
    }
    want(args, 0, &named("CausalLM"))?;
    want(args, 1, &named("Tokenizer"))?;
    want(args, 2, &s())?;
    want_int(args, 3)?;
    for i in 4..=5 {
        if let Some(a) = args.get(i)
            && !matches!(a, Ty::Unknown | Ty::Never | Ty::Option(_))
        {
            want_positive_float(
                args,
                i,
                "std.transformer.generate",
                if i == 4 { "temperature" } else { "top_p" },
            )?;
        }
    }
    for i in 6..=7 {
        if let Some(a) = args.get(i) {
            want_int(args, i)?;
            let _ = a;
        }
    }
    if let Some(a) = args.get(8) {
        named_accepts(args, 8, "KVCache")?;
        let _ = a;
    }
    Ok(s())
}

fn config_get(_: &[Ty]) -> Result<Ty, String> {
    Ok(named("Config"))
}

fn model_params(_: &[Ty]) -> Result<Ty, String> {
    Ok(Ty::Map(Box::new(s()), Box::new(Ty::Unknown)))
}

fn tf_cache_append(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    want_int(args, 0)?;
    Ok(Ty::Unit)
}

fn tf_cache_slice(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    want_int(args, 0)?;
    want_int(args, 1)?;
    want_int(args, 2)?;
    Ok(Ty::Tuple(vec![Ty::Unknown, Ty::Unknown]))
}

fn tf_cache_len(_: &[Ty]) -> Result<Ty, String> {
    Ok(Ty::Prim(Prim::I64))
}

fn tf_cache_clear(_: &[Ty]) -> Result<Ty, String> {
    Ok(Ty::Unit)
}

/// `std.transformer.Config::from_file(path)`.
fn config_from_file(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(result_of(named("Config"), s()))
}

fn config_int(_: &[Ty]) -> Result<Ty, String> {
    Ok(Ty::Prim(Prim::I64))
}

fn config_float(_: &[Ty]) -> Result<Ty, String> {
    Ok(Ty::Prim(Prim::F64))
}

fn config_bool(_: &[Ty]) -> Result<Ty, String> {
    Ok(Ty::Prim(Prim::Bool))
}

fn config_int_opt(_: &[Ty]) -> Result<Ty, String> {
    Ok(Ty::Option(Box::new(Ty::Prim(Prim::I64))))
}

fn config_texts(_: &[Ty]) -> Result<Ty, String> {
    Ok(vec_of(s()))
}

fn config_value(_: &[Ty]) -> Result<Ty, String> {
    Ok(named("Value"))
}

fn model_describe(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want(args, 0, &s())?;
    Ok(Ty::Result(Box::new(s()), Box::new(s())))
}

/// `std.model.load(path)` and `from_bytes(b)` give a `Result[T, Text]`; `T` is the type the context asks for.
fn model_load_result(_: &[Ty], expected: &Ty) -> Result<Ty, String> {
    match expected {
        Ty::Result(_, e) if e.accepts(&s()) => Ok(expected.clone()),
        // No annotation (a bare binding): still a Result, so RFC 0034 propagation can unwrap it.
        Ty::Unknown => Ok(result_of(Ty::Unknown, s())),
        _ => Err(
            "cannot infer what the model file holds; annotate the result, e.g. \
                  `let m: Result[Model, Text] = std.model.load(path)`"
                .to_string(),
        ),
    }
}

/// `std.json.parse(text)` gives a `Result[T, Text]`; `T` is the type the context asks for.
fn json_parse_result(_: &[Ty], expected: &Ty) -> Result<Ty, String> {
    match expected {
        Ty::Result(_, e) if e.accepts(&s()) => Ok(expected.clone()),
        Ty::Unknown => Ok(Ty::Unknown),
        _ => Err(
            "cannot infer the type of `std.json.parse`; annotate the result, e.g. \
                  `let q: Result[Query, Text] = std.json.parse(body)`"
                .to_string(),
        ),
    }
}

fn sql_check(args: &[Ty]) -> Result<Ty, String> {
    if !(2..=5).contains(&args.len()) {
        return Err(format!(
            "expected 2 to 5 arguments (the table, the query and up to 3 more tables), found {}",
            args.len()
        ));
    }
    want_table(args, 0)?;
    want(args, 1, &s())?;
    for i in 2..args.len() {
        want_table(args, i)?;
    }
    Ok(Ty::Unknown)
}

fn explode_check(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_table(args, 0)?;
    want(args, 1, &s())?;
    Ok(Ty::Unknown)
}

fn explode_result(_: &[Ty], expected: &Ty) -> Result<Ty, String> {
    expect_table(expected, "std.table.explode")
}

fn sql_result(_: &[Ty], expected: &Ty) -> Result<Ty, String> {
    expect_table(expected, "std::table::sql")
}

fn from_rows(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    match &args[0] {
        Ty::Vec(t) => match &**t {
            Ty::Struct(s) => Ok(Ty::Table(s.clone())),
            Ty::Unknown => Ok(Ty::Unknown),
            other => Err(format!(
                "`from_rows` needs a `List` of types, found `List[{other}]`"
            )),
        },
        t if is_dynamic(t) => Ok(Ty::Unknown),
        other => Err(format!(
            "argument 1 must be a `List` of types, found `{other}`"
        )),
    }
}

fn to_rows(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    Ok(match want_table(args, 0)? {
        Some(s) => vec_of(Ty::Struct(s)),
        None => vec_of(Ty::Unknown),
    })
}

/// `std.table.sum(t, column)` and `std.table.mean(t, column)`: the result type comes from the
/// annotation, and defaults to `Int` for `sum` and `Float` for `mean`.
fn table_reduce_check(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_table(args, 0)?;
    want(args, 1, &s())?;
    Ok(Ty::Unknown)
}

fn numeric_expected(name: &str, fallback: Ty, expected: &Ty) -> Result<Ty, String> {
    match expected {
        Ty::Unknown => Ok(fallback),
        Ty::Option(inner) if matches!(&**inner, Ty::Prim(p) if p.is_numeric()) => {
            Ok(expected.clone())
        }
        Ty::Prim(p) if p.is_numeric() => Ok(expected.clone()),
        other => Err(format!("`{name}` needs a numeric result, found `{other}`")),
    }
}

fn sum_expected(_: &[Ty], expected: &Ty) -> Result<Ty, String> {
    numeric_expected("sum", int(), expected)
}

fn mean_expected(_: &[Ty], expected: &Ty) -> Result<Ty, String> {
    numeric_expected("mean", Ty::Prim(Prim::F64), expected)
}

fn table_len(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    want_table(args, 0)?;
    Ok(Ty::Prim(Prim::U64))
}

fn write_table(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want_table(args, 0)?;
    want(args, 1, &s())?;
    Ok(Ty::Unit)
}

fn write_parquet_check(args: &[Ty]) -> Result<Ty, String> {
    if !(2..=3).contains(&args.len()) {
        return Err(format!("expected 2 to 3 argument(s), found {}", args.len()));
    }
    want_table(args, 0)?;
    want(args, 1, &s())?;
    if let Some(part) = args.get(2) {
        match part {
            Ty::Vec(inner) if s().accepts(inner) || matches!(**inner, Ty::Unknown | Ty::Never) => {}
            Ty::Unknown | Ty::Never => {}
            other => return Err(format!("partition_by must be List[Text], found `{other}`")),
        }
    }
    Ok(Ty::Unit)
}

fn table_head(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let schema = want_table(args, 0)?;
    want(args, 1, &Ty::Prim(Prim::I64))?;
    Ok(schema.map_or(Ty::Unknown, Ty::Table))
}

fn table_sort(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let schema = want_table(args, 0)?;
    want(args, 1, &s())?;
    Ok(schema.map_or(Ty::Unknown, Ty::Table))
}

/// `select(t, ["a", "b"])`: the checker works out the result row from the column names.
fn table_select(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let schema = want_table(args, 0)?;
    want(args, 1, &vec_of(s()))?;
    Ok(schema.map_or(Ty::Unknown, Ty::Table))
}
/// `group_by(t, keys, aggregations)`: the checker works out the result row from the names.
fn table_group_by(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    let schema = want_table(args, 0)?;
    want(args, 1, &vec_of(s()))?;
    want(args, 2, &vec_of(s()))?;
    Ok(schema.map_or(Ty::Unknown, Ty::Table))
}

/// `t.left_join(u, on: [...])`: the checker works out the result row from the names of the keys
/// and the two schemas; the optional fourth argument is a suffix for duplicate names.
fn table_join_check(args: &[Ty]) -> Result<Ty, String> {
    if !(3..=4).contains(&args.len()) {
        return Err(format!(
            "expected 3 or 4 arguments (two tables, the keys and an optional suffix), found {}",
            args.len()
        ));
    }
    let schema = want_table(args, 0)?;
    want_table(args, 1)?;
    want(args, 2, &vec_of(s()))?;
    if args.len() == 4 {
        want(args, 3, &s())?;
    }
    Ok(schema.map_or(Ty::Unknown, Ty::Table))
}

/// `t.pivot(index, column, values, categories)`: all four names are written in place, so the
/// checker can write down the `<category>_<value>` columns of the result.
fn table_pivot_check(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 5)?;
    let schema = want_table(args, 0)?;
    want(args, 1, &s())?;
    want(args, 2, &s())?;
    want(args, 3, &vec_of(s()))?;
    want(args, 4, &vec_of(s()))?;
    Ok(schema.map_or(Ty::Unknown, Ty::Table))
}

/// `t.melt(ids, values, variable, value)`: the row of the result comes from the named columns.
fn table_melt_check(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 5)?;
    let schema = want_table(args, 0)?;
    want(args, 1, &vec_of(s()))?;
    want(args, 2, &vec_of(s()))?;
    want(args, 3, &s())?;
    want(args, 4, &s())?;
    Ok(schema.map_or(Ty::Unknown, Ty::Table))
}

/// `a.concat(read_csv(..))`: the second table has the rows of the first, so a reader needs no
/// annotation there.
fn concat_hint(i: usize, previous: &[Ty]) -> Option<Ty> {
    match (i, previous.first()) {
        (1, Some(Ty::Table(rows))) => Some(Ty::Table(rows.clone())),
        _ => None,
    }
}

fn table_concat(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let a = want_table(args, 0)?;
    let b = want_table(args, 1)?;
    match (a, b) {
        (Some(a), Some(b)) if a != b => Err(format!(
            "`concat` needs two tables with the same rows, found `Table[{a}]` and `Table[{b}]`"
        )),
        (Some(a), _) => Ok(Ty::Table(a)),
        (None, b) => Ok(b.map_or(Ty::Unknown, Ty::Table)),
    }
}

/// `sample(t, n, seed)`: the same table type.
fn table_sample(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    let schema = want_table(args, 0)?;
    want_int(args, 1)?;
    want_int(args, 2)?;
    Ok(schema.map_or(Ty::Unknown, Ty::Table))
}

/// `with_column(t, name, f)`: the checker works out the row of the result (see `with_column_type`).
fn with_column_check(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 3)?;
    let schema = want_table(args, 0)?;
    want(args, 1, &s())?;
    match &args[2] {
        Ty::Fn(p, _) if p.len() == 1 => {}
        t if is_dynamic(t) => {}
        other => {
            return Err(format!(
                "argument 3 must be `(row) -> value`, found `{other}`"
            ));
        }
    }
    Ok(schema.map_or(Ty::Unknown, Ty::Table))
}

fn with_column_hint(i: usize, prev: &[Ty]) -> Option<Ty> {
    match (i, prev.first()) {
        (2, Some(Ty::Table(s))) => Some(Ty::Fn(vec![Ty::Struct(s.clone())], Box::new(Ty::Unknown))),
        _ => None,
    }
}

fn filter_rows_hint(i: usize, prev: &[Ty]) -> Option<Ty> {
    match (i, prev.first()) {
        (1, Some(Ty::Table(s))) => Some(Ty::Fn(vec![Ty::Struct(s.clone())], Box::new(Ty::bool()))),
        _ => None,
    }
}

fn filter_rows(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let schema = want_table(args, 0)?;
    match &args[1] {
        Ty::Fn(p, r) if p.len() == 1 && Ty::bool().accepts(r) => {}
        Ty::Unknown => {}
        other => {
            return Err(format!(
                "argument 2 must be `(row) -> Bool`, found `{other}`"
            ));
        }
    }
    Ok(schema.map_or(Ty::Unknown, Ty::Table))
}

// ---- Time-series operations on tables ----------------------------------------------------

/// The reducer of a window method takes the rows of the window as a `List[Row]`.
fn want_window_fn(args: &[Ty], i: usize) -> Result<(), String> {
    match &args[i] {
        Ty::Fn(p, _) if p.len() == 1 => Ok(()),
        t if is_dynamic(t) => Ok(()),
        other => Err(format!(
            "argument {} must be `(window: List[Row]) -> value`, found `{other}`",
            i + 1
        )),
    }
}

fn window_hint_at(i: usize, prev: &[Ty], at: usize) -> Option<Ty> {
    if i != at {
        return None;
    }
    match prev.first() {
        Some(Ty::Table(s)) => Some(Ty::Fn(
            vec![Ty::Vec(Box::new(Ty::Struct(s.clone())))],
            Box::new(Ty::Unknown),
        )),
        _ => None,
    }
}

fn rolling_hint(i: usize, prev: &[Ty]) -> Option<Ty> {
    window_hint_at(i, prev, 3)
}

fn rolling_by_hint(i: usize, prev: &[Ty]) -> Option<Ty> {
    window_hint_at(i, prev, 4)
}

fn resample_hint(i: usize, prev: &[Ty]) -> Option<Ty> {
    window_hint_at(i, prev, 4)
}

fn resample_in_zone_hint(i: usize, prev: &[Ty]) -> Option<Ty> {
    window_hint_at(i, prev, 5)
}

/// `t.rolling("name", n, f)`: the rows of a table keep their schema, and the named column is
/// replaced by the value `f` gives for each window (see `rolling_type`).
fn table_rolling(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 4)?;
    let schema = want_table(args, 0)?;
    want(args, 1, &s())?;
    want_int(args, 2)?;
    want_window_fn(args, 3)?;
    Ok(schema.map_or(Ty::Unknown, Ty::Table))
}

/// `t.rolling_by("name", "time", duration, f)`: a window of the rows of the last `duration`.
fn table_rolling_by(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 5)?;
    let schema = want_table(args, 0)?;
    want(args, 1, &s())?;
    want(args, 2, &s())?;
    want_duration_ty(args, 3)?;
    want_window_fn(args, 4)?;
    Ok(schema.map_or(Ty::Unknown, Ty::Table))
}

/// `t.resample("time", "1d", "name", f)` buckets by UTC time and reduces each bucket.
fn table_resample(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 5)?;
    let schema = want_table(args, 0)?;
    want(args, 1, &s())?;
    want(args, 2, &s())?;
    want(args, 3, &s())?;
    want_window_fn(args, 4)?;
    Ok(schema.map_or(Ty::Unknown, Ty::Table))
}

/// With a zone, buckets follow the wall clock there, so a day across a DST change is 23 or 25
/// hours, the same rules as `std.time`.
fn table_resample_in_zone(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 6)?;
    let schema = want_table(args, 0)?;
    want(args, 1, &s())?;
    want(args, 2, &s())?;
    want(args, 3, &s())?;
    want(args, 4, &s())?;
    want_window_fn(args, 5)?;
    Ok(schema.map_or(Ty::Unknown, Ty::Table))
}

/// `shift`, `diff`, `cum_sum` and `rank` keep the schema; only the named column changes.
fn table_one_column(args: &[Ty], n: usize) -> Result<Ty, String> {
    arity(args, n)?;
    let schema = want_table(args, 0)?;
    want(args, 1, &s())?;
    if n == 3 {
        want_int(args, 2)?;
    }
    Ok(schema.map_or(Ty::Unknown, Ty::Table))
}

fn table_shift(args: &[Ty]) -> Result<Ty, String> {
    table_one_column(args, 3)
}

fn table_diff(args: &[Ty]) -> Result<Ty, String> {
    table_one_column(args, 3)
}

fn table_cum_sum(args: &[Ty]) -> Result<Ty, String> {
    table_one_column(args, 2)
}

fn table_rank(args: &[Ty]) -> Result<Ty, String> {
    table_one_column(args, 2)
}

// ---- Option and Result -------------------------------------------------------------------

fn opt_inner(args: &[Ty]) -> Result<Ty, String> {
    match &args[0] {
        Ty::Option(t) => Ok((**t).clone()),
        t if is_dynamic(t) => Ok(Ty::Unknown),
        other => Err(format!("the receiver must be an `Option`, found `{other}`")),
    }
}

fn res_parts(args: &[Ty]) -> Result<(Ty, Ty), String> {
    match &args[0] {
        Ty::Result(t, e) => Ok(((**t).clone(), (**e).clone())),
        t if is_dynamic(t) => Ok((Ty::Unknown, Ty::Unknown)),
        other => Err(format!("the receiver must be a `Result`, found `{other}`")),
    }
}

fn option_of(t: Ty) -> Ty {
    Ty::Option(Box::new(t))
}

fn result_of(t: Ty, e: Ty) -> Ty {
    Ty::Result(Box::new(t), Box::new(e))
}

/// The return type of a function argument that takes `params`; `Unknown` when not yet known.
fn fn_returning(args: &[Ty], i: usize, params: &[Ty], what: &str) -> Result<Ty, String> {
    match &args[i] {
        Ty::Fn(p, r) if p.len() == params.len() => {
            for (given, want) in p.iter().zip(params) {
                if !given.accepts(want) {
                    return Err(format!(
                        "the function takes `{given}` but `{what}` passes `{want}`"
                    ));
                }
            }
            Ok((**r).clone())
        }
        t if is_dynamic(t) => Ok(Ty::Unknown),
        other => Err(format!(
            "argument {} must be a function of {} argument(s), found `{other}`",
            i + 1,
            params.len()
        )),
    }
}

fn option_map_hint(i: usize, prev: &[Ty]) -> Option<Ty> {
    match (i, prev.first()) {
        (1, Some(Ty::Option(t))) => Some(Ty::Fn(vec![(**t).clone()], Box::new(Ty::Unknown))),
        _ => None,
    }
}

fn option_filter_hint(i: usize, prev: &[Ty]) -> Option<Ty> {
    match (i, prev.first()) {
        (1, Some(Ty::Option(t))) => Some(Ty::Fn(vec![(**t).clone()], Box::new(Ty::bool()))),
        _ => None,
    }
}

fn option_else_hint(i: usize, prev: &[Ty]) -> Option<Ty> {
    match (i, prev.first()) {
        (1, Some(Ty::Option(t))) => Some(Ty::Fn(vec![], t.clone())),
        _ => None,
    }
}

fn option_map(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let t = opt_inner(args)?;
    Ok(option_of(fn_returning(args, 1, &[t], "map")?))
}

fn option_and_then(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let t = opt_inner(args)?;
    match fn_returning(args, 1, &[t], "and_then")? {
        r @ Ty::Option(_) => Ok(r),
        r if is_dynamic(&r) => Ok(option_of(Ty::Unknown)),
        other => Err(format!(
            "the function must return an `Option`, found `{other}`; use `map` to wrap a plain value"
        )),
    }
}

fn option_filter(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let t = opt_inner(args)?;
    let r = fn_returning(args, 1, std::slice::from_ref(&t), "filter")?;
    if !Ty::bool().accepts(&r) {
        return Err(format!("the predicate must return `Bool`, found `{r}`"));
    }
    Ok(option_of(t))
}

fn option_ok_or(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    Ok(result_of(opt_inner(args)?, args[1].clone()))
}

fn option_unwrap_or_else(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let t = opt_inner(args)?;
    let r = fn_returning(args, 1, &[], "unwrap_or_else")?;
    if !t.accepts(&r) {
        return Err(format!(
            "the function returns `{r}` but the option holds `{t}`"
        ));
    }
    Ok(t)
}

fn option_expect(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 1, &s())?;
    opt_inner(args)
}

fn result_is(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    res_parts(args)?;
    Ok(Ty::bool())
}

fn result_unwrap(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    Ok(res_parts(args)?.0)
}

fn result_expect(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    want(args, 1, &s())?;
    Ok(res_parts(args)?.0)
}

fn result_unwrap_or(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let (t, _) = res_parts(args)?;
    want(args, 1, &t)?;
    Ok(t)
}

fn result_ok(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    Ok(option_of(res_parts(args)?.0))
}

fn result_err(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 1)?;
    Ok(option_of(res_parts(args)?.1))
}

fn result_ok_hint(i: usize, prev: &[Ty]) -> Option<Ty> {
    match (i, prev.first()) {
        (1, Some(Ty::Result(t, _))) => Some(Ty::Fn(vec![(**t).clone()], Box::new(Ty::Unknown))),
        _ => None,
    }
}

fn result_err_hint(i: usize, prev: &[Ty]) -> Option<Ty> {
    match (i, prev.first()) {
        (1, Some(Ty::Result(_, e))) => Some(Ty::Fn(vec![(**e).clone()], Box::new(Ty::Unknown))),
        _ => None,
    }
}

fn result_else_hint(i: usize, prev: &[Ty]) -> Option<Ty> {
    match (i, prev.first()) {
        (1, Some(Ty::Result(t, e))) => Some(Ty::Fn(vec![(**e).clone()], t.clone())),
        _ => None,
    }
}

fn result_map(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let (t, e) = res_parts(args)?;
    Ok(result_of(fn_returning(args, 1, &[t], "map")?, e))
}

fn result_map_err(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let (t, e) = res_parts(args)?;
    Ok(result_of(t, fn_returning(args, 1, &[e], "map_err")?))
}

fn result_and_then(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let (t, e) = res_parts(args)?;
    match fn_returning(args, 1, &[t], "and_then")? {
        Ty::Result(u, e2) => {
            if !e.accepts(&e2) {
                return Err(format!(
                    "the function fails with `{e2}` but this `Result` fails with `{e}`; use `map_err` to convert one"
                ));
            }
            Ok(result_of(*u, e))
        }
        r if is_dynamic(&r) => Ok(result_of(Ty::Unknown, e)),
        other => Err(format!(
            "the function must return a `Result`, found `{other}`; use `map` to wrap a plain value"
        )),
    }
}

fn result_unwrap_or_else(args: &[Ty]) -> Result<Ty, String> {
    arity(args, 2)?;
    let (t, e) = res_parts(args)?;
    let r = fn_returning(args, 1, &[e], "unwrap_or_else")?;
    if !t.accepts(&r) {
        return Err(format!("the function returns `{r}` but the value is `{t}`"));
    }
    Ok(t)
}

const fn hinted(check: Check, hint: Hint) -> Sig {
    Sig {
        check,
        hint,
        from_expected: None,
    }
}

const FUNCTIONS: &[(&str, Sig)] = &[
    ("std::text::clean_whitespace", sig(str_to_str)),
    ("std::text::trim", sig(str_to_str)),
    ("std::text::lowercase", sig(str_to_str)),
    ("std::text::uppercase", sig(str_to_str)),
    ("std::text::truncate", sig(truncate)),
    ("std::text::normalize", sig(text_text_to_text)),
    ("std::text::remove_chars", sig(text_text_to_text)),
    ("std::text::to_int", sig(text_to_int)),
    ("std::text::to_float", sig(text_to_float)),
    ("std::text::matches", sig(text_pattern_to_bool)),
    ("std::text::find", sig(text_pattern_to_option)),
    ("std::text::find_all", sig(text_pattern_to_list)),
    ("std::text::replace_all", sig(text_replace_all)),
    ("std::text::strip_accents", sig(strip_accents)),
    ("std::text::unescape_html", sig(str_to_str)),
    ("std::text::remove_emoji", sig(str_to_str)),
    ("std::text::split", sig(split)),
    ("std::string::join", sig(join)),
    ("std::text::join", sig(join)),
    (
        "std::iter::map",
        Sig {
            check: map,
            hint: map_hint,
            from_expected: None,
        },
    ),
    (
        "std::iter::filter",
        Sig {
            check: filter,
            hint: filter_hint,
            from_expected: None,
        },
    ),
    (
        "std::dist::map",
        Sig {
            check: map,
            hint: map_hint,
            from_expected: None,
        },
    ),
    (
        "std::iter::any",
        Sig {
            check: any_all,
            hint: filter_hint,
            from_expected: None,
        },
    ),
    (
        "std::iter::all",
        Sig {
            check: any_all,
            hint: filter_hint,
            from_expected: None,
        },
    ),
    (
        "std::iter::find",
        Sig {
            check: find,
            hint: filter_hint,
            from_expected: None,
        },
    ),
    (
        "std::iter::for_each",
        Sig {
            check: for_each,
            hint: for_each_hint,
            from_expected: None,
        },
    ),
    (
        "std::iter::fold",
        Sig {
            check: fold,
            hint: fold_hint,
            from_expected: None,
        },
    ),
    ("std::option::map", hinted(option_map, option_map_hint)),
    (
        "std::option::and_then",
        hinted(option_and_then, option_map_hint),
    ),
    (
        "std::option::filter",
        hinted(option_filter, option_filter_hint),
    ),
    ("std::option::ok_or", sig(option_ok_or)),
    (
        "std::option::unwrap_or_else",
        hinted(option_unwrap_or_else, option_else_hint),
    ),
    ("std::option::expect", sig(option_expect)),
    ("std::result::is_ok", sig(result_is)),
    ("std::result::is_err", sig(result_is)),
    ("std::result::unwrap", sig(result_unwrap)),
    ("std::result::expect", sig(result_expect)),
    ("std::result::unwrap_or", sig(result_unwrap_or)),
    (
        "std::result::unwrap_or_else",
        hinted(result_unwrap_or_else, result_else_hint),
    ),
    ("std::result::map", hinted(result_map, result_ok_hint)),
    (
        "std::result::map_err",
        hinted(result_map_err, result_err_hint),
    ),
    (
        "std::result::and_then",
        hinted(result_and_then, result_ok_hint),
    ),
    ("std::result::ok", sig(result_ok)),
    ("std::result::err", sig(result_err)),
    ("std::iter::enumerate", sig(enumerate)),
    ("std::iter::zip", sig(zip)),
    ("std::iter::sum", sig(sum)),
    ("std::iter::min", sig(min_max)),
    ("std::iter::max", sig(min_max)),
    ("std::iter::skip", sig(skip)),
    ("std::iter::take", sig(take)),
    (
        "std::iter::count",
        Sig {
            check: count,
            hint: filter_hint,
            from_expected: None,
        },
    ),
    ("std::iter::insert", sig(iter_insert)),
    ("std::iter::remove", sig(iter_remove)),
    ("std::iter::append", sig(iter_append)),
    ("std::iter::push_all", sig(iter_append)),
    ("std::iter::unique", sig(iter_unique)),
    ("std::iter::compact", sig(iter_compact)),
    ("std::iter::flat_map", hinted(iter_flat_map, one_arg_hint)),
    ("std::iter::group_by", hinted(iter_group_by, key_fn_hint)),
    ("std::iter::sort_by", hinted(iter_sort_by, sort_by_hint)),
    (
        "std::iter::sort_by_key",
        hinted(iter_sort_by_key, one_arg_hint),
    ),
    ("std::iter::index_of", sig(iter_index_of)),
    ("std::iter::chunks", sig(iter_chunks)),
    ("std::iter::windows", sig(iter_chunks)),
    ("std::iter::min_by", hinted(iter_min_max_by, key_fn_hint)),
    ("std::iter::max_by", hinted(iter_min_max_by, key_fn_hint)),
    ("std::task::gather", sig(task_gather)),
    ("std::task::run", sig(task_run)),
    ("std::task::spawn", sig(task_spawn)),
    ("std::task::sleep", sig(task_sleep)),
    ("std::rate::new", sig(rate_new)),
    ("std::rate::limit_global", sig(rate_limit_global)),
    ("std::rate::acquire", sig(rate_limiter)),
    ("std::rate::available", sig(rate_limiter_available)),
    ("std::cache::new", sig_expected(cache_new, cache_new_result)),
    ("std::time::sleep", sig(time_sleep)),
    ("std::time::sleep_until", sig(time_sleep_until)),
    ("std::time::now", sig(time_now)),
    ("std::time::date", sig(time_date)),
    ("std::time::datetime", sig(time_datetime)),
    ("std::time::add_days", sig(time_add_days)),
    ("std::time::duration", sig(time_duration)),
    ("std::time::add", sig(time_add_duration)),
    ("std::time::sub", sig(time_sub_duration)),
    ("std::time::duration_add", sig(time_duration_arithmetic)),
    ("std::time::duration_sub", sig(time_duration_arithmetic)),
    ("std::time::zone_offset", sig(time_zone_offset)),
    ("std::time::in_zone", sig(time_in_zone)),
    ("std::time::from_zone", sig(time_from_zone)),
    ("std::time::add_days_in_zone", sig(time_add_days_in_zone)),
    ("std::time::format", sig(time_format)),
    ("std::time::parse", sig(time_parse)),
    ("std::random::uuid", sig(random_uuid)),
    ("std::random::Generator::new", sig(generator_new)),
    (
        "std::http::client::HttpResponse::new",
        sig(http_response_new),
    ),
    ("std::ml::split", sig(ml_split)),
    ("std::ml::split_stratified", sig(ml_split_stratified)),
    ("std::ml::split_by_time", sig(ml_split_by_time)),
    ("std::ml::k_fold", sig(ml_k_fold)),
    ("std::ml::logistic_objective", sig(ml_logistic_objective)),
    ("std::ml::fit_logistic", sig(ml_fit_logistic)),
    ("std::ml::fit_logistic_sgd", sig(ml_fit_logistic_sgd)),
    (
        "std::ml::fit_logistic_sgd_batches",
        sig(ml_fit_logistic_sgd_batches),
    ),
    (
        "std::ml::predict_logistic_sgd",
        sig(ml_predict_logistic_sgd),
    ),
    ("std::ml::squared_hinge_objective", sig(ml_hinge_objective)),
    ("std::ml::lda_e_step", sig(ml_lda_e_step)),
    ("std::ml::medoid", sig(ml_medoid)),
    ("std::ml::kmeans", sig(ml_kmeans)),
    ("std::ml::cfa_loadings", sig(ml_cfa_loadings)),
    ("std::ml::silhouette_score", sig(ml_silhouette)),
    ("std::ml::silhouette_precomputed", sig(ml_silhouette)),
    ("std::ml::kmeans_probabilities", sig(ml_kmeans_probs)),
    ("std::ml::mmr", sig(ml_mmr)),
    ("std::ml::hdbscan", sig(ml_hdbscan)),
    ("std::ml::umap", sig(ml_umap)),
    ("std::ml::ttest_ind", sig(ml_ttest_ind)),
    ("std::ml::grow_forest", sig(ml_grow_forest)),
    ("std::image::load", sig(image_load)),
    ("std::image::decode", sig(image_decode)),
    ("std::image::resize", sig(image_resize)),
    ("std::image::normalize", sig(image_normalize)),
    ("std::onnx::load", sig(onnx_load)),
    ("std::onnx::providers", sig(onnx_providers)),
    ("std::onnx::ints", sig(onnx_make_ints)),
    ("std::onnx::floats", sig(onnx_make_floats)),
    ("std::onnx::from_tensor", sig(onnx_from_tensor)),
    ("std::tokenize::load", sig(tokenize_load)),
    ("std::tokenize::encode_batch", sig(tokenize_encode_batch)),
    ("std::db::sqlite::open", sig(sqlite_open)),
    ("std::db::sqlite::query", sig(sqlite_call)),
    ("std::db::sqlite::execute", sig(sqlite_call)),
    ("std::db::sqlite::exec_raw", sig(sqlite_call)),
    ("std::db::sqlite::query_raw", sig(sqlite_call)),
    ("std::infra::plan", sig(infra_plan)),
    ("std::infra::apply", sig(infra_plan)),
    ("std::infra::destroy", sig(infra_plan)),
    ("std::infra::state", sig(infra_plan)),
    ("std::oidc::verify", sig(oidc_verify)),
    ("std::docker::ping", sig(infra_zero)),
    ("std::docker::version", sig(infra_zero)),
    ("std::docker::images_list", sig(infra_zero)),
    ("std::docker::containers_list", sig(infra_none_or_bool)),
    ("std::docker::container_create", sig(infra_create)),
    ("std::docker::container_start", sig(infra_one_text)),
    ("std::docker::container_wait", sig(infra_one_text)),
    ("std::docker::container_remove", sig(infra_one_text)),
    ("std::docker::container_logs", sig(infra_one_text)),
    ("std::terraform::version", sig(infra_zero)),
    ("std::terraform::init", sig(infra_one_text)),
    ("std::terraform::plan", sig(infra_text_arity2)),
    ("std::terraform::apply", sig(infra_text_arity2)),
    ("std::terraform::destroy", sig(infra_text_arity2)),
    ("std::terraform::output", sig(infra_one_text)),
    ("std::terraform::state", sig(infra_one_text)),
    ("std::terraform::plan_summary", sig(infra_one_text)),
    ("std::gcp::access_token", sig(gcp_access_token)),
    ("std::gcp::gcs_read", sig(gcp_gcs_read)),
    ("std::gcp::gcs_write", sig(gcp_gcs_write)),
    ("std::gcp::bigquery_query", sig(gcp_bigquery_query)),
    ("std::gcp::bigquery_load", sig(gcp_bigquery_load)),
    ("std::gcp::gcs_list", sig(gcp_gcs_list)),
    ("std::gcp::gcs_copy", sig(gcp_gcs_copy)),
    ("std::gcp::gcs_delete", sig(gcp_gcs_delete)),
    ("std::gcp::secret_access", sig(gcp_secret_access)),
    ("std::gcp::pubsub_publish", sig(gcp_pubsub_publish)),
    ("std::gcp::vertex_generate", sig(gcp_vertex_generate)),
    ("std::gcp::pubsub_pull", sig(gcp_pubsub_pull)),
    ("std::gcp::pubsub_ack", sig(gcp_pubsub_ack)),
    (
        "std::gcp::bigquery_insert_rows",
        sig(gcp_bigquery_insert_rows),
    ),
    (
        "std::gcp::bigquery_query_rows",
        sig(gcp_bigquery_query_rows),
    ),
    ("std::gcp::gcs_write_batch", sig(gcp_gcs_write_batch)),
    ("std::tokenize::sentencepiece", sig(tokenize_spm)),
    ("std::ml::lbfgs_direction", sig(ml_lbfgs_direction)),
    ("std::ml::mae", sig(ml_regression)),
    ("std::ml::mse", sig(ml_regression)),
    ("std::ml::rmse", sig(ml_regression)),
    ("std::ml::r2", sig(ml_regression)),
    ("std::ml::accuracy", sig(ml_accuracy)),
    ("std::ml::precision", sig(ml_averaged)),
    ("std::ml::recall", sig(ml_averaged)),
    ("std::ml::f1", sig(ml_averaged)),
    ("std::ml::confusion_matrix", sig(ml_confusion)),
    ("std::ml::classification_report", sig(ml_report)),
    ("std::ml::roc_auc", sig(ml_roc_auc)),
    ("std::ml::Scaler::fit", sig(ml_scaler_fit)),
    ("std::ml::LabelEncoder::fit", sig(ml_encoder_fit)),
    ("std::ml::Features::fit", sig(ml_features_fit)),
    // ---- std.optim (RFC 0051, #624)
    ("std::optim::SGD::new", sig(|a| au_opt_args(a, 1, 2, true))),
    ("std::optim::Adam::new", sig(|a| au_opt_args(a, 1, 4, true))),
    ("std::optim::AdamW::new", sig(au_adamw)),
    (
        "std::optim::LinearWarmup::new",
        sig(|a| au_schedule_args(a, 1, 2)),
    ),
    (
        "std::optim::CosineSchedule::new",
        sig(|a| au_schedule_args(a, 1, 4)),
    ),
    ("std::optim::step", sig(au_step)),
    ("std::optim::clip_grad_norm", sig(au_clip_norm)),
    ("std::optim::clip_grad_value", sig(au_clip_value)),
    ("std::optim::accumulate", sig(au_accumulate)),
    // ---- std.autograd (RFC 0051, #623)
    ("std::autograd::Tape::new", sig(au_tape_new)),
    ("std::autograd::watch", sig(au_watch)),
    ("std::autograd::freeze", sig(au_freeze)),
    ("std::autograd::detach", sig(tensor_unary)),
    ("std::autograd::no_grad", sig(au_no_grad)),
    ("std::autograd::retain_graph", sig(au_tape_unit)),
    ("std::autograd::clear", sig(au_tape_unit)),
    ("std::autograd::backward", sig(au_backward)),
    (
        "std::autograd::grad",
        sig_expected(au_grad, au_expected_tensor),
    ),
    ("std::autograd::checkpoint", sig(au_checkpoint)),
    ("std::autograd::mse", sig(au_loss)),
    ("std::autograd::bce", sig(au_loss)),
    ("std::autograd::cross_entropy", sig(au_cross_entropy)),
    // ---- std.nn
    ("std::nn::Tape::new", sig(nn_tape_new)),
    ("std::nn::bind", sig(nn_bind)),
    ("std::nn::init", sig_expected(nn_init, nn_param_result)),
    ("std::nn::linear", sig(nn_linear)),
    ("std::nn::add", sig(nn_elementwise)),
    ("std::nn::sub", sig(nn_elementwise)),
    ("std::nn::mul", sig(nn_elementwise)),
    ("std::nn::matmul", sig(nn_matmul)),
    ("std::nn::scale", sig(nn_scale)),
    ("std::nn::relu", sig(nn_unary)),
    ("std::nn::sigmoid", sig(nn_unary)),
    ("std::nn::tanh", sig(nn_unary)),
    ("std::nn::softmax", sig(nn_unary)),
    ("std::nn::sum", sig(nn_reduce)),
    ("std::nn::mean", sig(nn_reduce)),
    ("std::nn::mse", sig(nn_loss)),
    ("std::nn::bce", sig(nn_loss)),
    ("std::nn::cross_entropy", sig(nn_cross_entropy)),
    ("std::nn::backward", sig(nn_backward)),
    ("std::nn::grad", sig_expected(nn_grad, nn_grad_result)),
    ("std::nn::param", sig_expected(nn_param, nn_param_result)),
    ("std::nn::SGD::new", sig(nn_sgd_new)),
    ("std::nn::Adam::new", sig(nn_adam_new)),
    ("std::nn::step", sig(nn_step)),
    ("std::ml::log_loss", sig(ml_log_loss)),
    ("std::ml::GBDT::fit", sig(gbdt_fit_plain)),
    ("std::ml::GBDT::fit_valid", sig(gbdt_fit_valid)),
    ("std::ml::GBDT::predict", sig(gbdt_predict_fn)),
    (
        "std::ml::GBDT::predict_proba",
        sig_expected(gbdt_proba_fn, gbdt_proba_result),
    ),
    ("std::table::take", sig(table_take)),
    ("std::time::weekday", sig(time_part)),
    ("std::time::hour", sig(time_part)),
    ("std::time::epoch", sig(time_epoch)),
    ("std::time::year", sig(time_year_month_day)),
    ("std::time::month", sig(time_year_month_day)),
    ("std::time::day", sig(time_year_month_day)),
    ("std::time::minute", sig(time_year_month_day)),
    ("std::time::second", sig(time_year_month_day)),
    ("std::sparse::from_rows", sig(sparse_from_rows)),
    ("std::sparse::from_triplets", sig(sparse_from_triplets)),
    ("std::sparse::from_dense", sig(sparse_from_dense)),
    ("std::random::int", sig(random_int)),
    ("std::iter::slice", sig(iter_slice)),
    ("std::iter::concat", sig(iter_concat)),
    ("std::iter::range", sig(iter_range)),
    ("std::iter::len", sig(iter_len)),
    ("std::string::slice", sig(string_slice)),
    ("std::string::repeat", sig(string_repeat)),
    ("std::text::slice", sig(string_slice)),
    ("std::text::repeat", sig(string_repeat)),
    ("std::text::to_text", sig(text_to_text)),
    ("std::text::format", sig(text_format)),
    ("std::math::pow", sig(math_pow)),
    (
        "std::math::floor_div",
        hinted(math_binary, same_as_first_hint),
    ),
    ("std::math::min", hinted(math_min_max, same_as_first_hint)),
    ("std::math::max", hinted(math_min_max, same_as_first_hint)),
    ("std::math::abs", sig(math_abs)),
    ("std::math::sqrt", sig(math_float_fn)),
    ("std::math::ln", sig(math_float_fn)),
    ("std::math::log2", sig(math_float_fn)),
    ("std::math::log10", sig(math_float_fn)),
    ("std::math::exp", sig(math_float_fn)),
    ("std::math::sin", sig(math_float_fn)),
    ("std::math::cos", sig(math_float_fn)),
    ("std::math::tan", sig(math_float_fn)),
    ("std::math::atan2", sig(math_atan2)),
    ("std::math::asin", sig(math_float_fn)),
    ("std::math::acos", sig(math_float_fn)),
    ("std::math::atan", sig(math_float_fn)),
    ("std::math::sinh", sig(math_float_fn)),
    ("std::math::cosh", sig(math_float_fn)),
    ("std::math::tanh", sig(math_float_fn)),
    ("std::math::cbrt", sig(math_float_fn)),
    ("std::math::hypot", sig(math_hypot)),
    ("std::math::clamp", sig(math_clamp)),
    ("std::math::sign", sig(math_abs)),
    ("std::math::gcd", sig(math_int_binary)),
    ("std::math::lcm", sig(math_int_binary)),
    ("std::math::factorial", sig(math_int_unary)),
    ("std::math::binom", sig(math_int_binary)),
    ("std::math::is_nan", sig(math_predicate)),
    ("std::math::is_inf", sig(math_predicate)),
    ("std::math::pi", sig(math_pi)),
    ("std::math::e", sig(math_pi)),
    ("std::math::tau", sig(math_pi)),
    ("std::math::inf", sig(math_pi)),
    ("std::math::nan", sig(math_pi)),
    ("std::math::ln_gamma", sig(math_float_fn)),
    ("std::math::digamma", sig(math_float_fn)),
    ("std::math::floor", sig(math_float_fn)),
    ("std::math::ceil", sig(math_float_fn)),
    ("std::math::round", sig(math_float_fn)),
    ("std::math::round_to", sig(math_round_to)),
    ("std::math::to_float", sig(math_to_float)),
    ("std::math::to_int", sig(math_to_int)),
    ("std::math::checked_add", sig(math_checked_binary)),
    ("std::math::checked_sub", sig(math_checked_binary)),
    ("std::math::checked_mul", sig(math_checked_binary)),
    ("std::math::checked_div", sig(math_checked_binary)),
    ("std::math::checked_rem", sig(math_checked_binary)),
    ("std::math::wrapping_add", sig(math_wrapping_binary)),
    ("std::math::wrapping_sub", sig(math_wrapping_binary)),
    ("std::math::wrapping_mul", sig(math_wrapping_binary)),
    ("std::math::wrapping_div", sig(math_wrapping_binary)),
    ("std::math::wrapping_rem", sig(math_wrapping_binary)),
    ("std::math::saturating_add", sig(math_wrapping_binary)),
    ("std::math::saturating_sub", sig(math_wrapping_binary)),
    ("std::math::saturating_mul", sig(math_wrapping_binary)),
    ("std::map::from_entries", sig(map_from_entries)),
    ("std::map::get_or", sig(map_get_or)),
    ("std::map::update", hinted(map_update, map_update_hint)),
    ("std::collect", sig(collect)),
    ("std::map::new", sig_expected(zeros_check, map_new_result)),
    ("std::set::new", sig_expected(zeros_check, set_new_result)),
    ("std::set::from_items", sig(set_from_items)),
    ("std::set::insert", sig(set_insert)),
    ("std::set::insert_all", sig(set_insert_all)),
    ("std::set::remove", sig(set_insert)),
    ("std::set::contains", sig(set_contains)),
    ("std::set::contains_all", sig(set_contains_all)),
    ("std::set::count_present", sig(set_count_present)),
    ("std::set::len", sig(set_len)),
    ("std::set::is_empty", sig(set_is_empty)),
    ("std::set::to_list", sig(set_to_list)),
    ("std::set::union", sig(set_two)),
    ("std::set::intersection", sig(set_two)),
    ("std::set::difference", sig(set_two)),
    ("std::set::is_subset", sig(set_is_subset)),
    (
        "std::tensor::zeros",
        sig_expected(zeros_check, zeros_result),
    ),
    (
        "std::tensor::from_vec",
        sig_expected(from_vec_check, from_vec_result),
    ),
    (
        "std::tensor::from_rows",
        sig_expected(from_rows_check, from_rows_result),
    ),
    ("std::tensor::stack", sig(tensor_stack)),
    (
        "std::tensor::reshape",
        sig_expected(reshape_check, reshape_result),
    ),
    ("std::tensor::to_vec", sig(to_vec)),
    ("std::tensor::to_f16", sig(tensor_to_f16)),
    ("std::tensor::to_bf16", sig(tensor_to_bf16)),
    ("std::tensor::to_f32", sig(tensor_to_f32)),
    ("std::tensor::to_f64", sig(tensor_to_f64)),
    // Device-resident tensors (RFC 0038, #592). The type is unchanged: residency is a runtime
    // property, not a new language type. Both transfers are explicit; no implicit copy is made.
    ("std::tensor::to_device", sig(tensor_unary)),
    ("std::tensor::to_host", sig(tensor_unary)),
    ("std::tensor::add", sig(elementwise)),
    ("std::tensor::sub", sig(tensor_sub)),
    ("std::tensor::mul", sig(tensor_mul)),
    ("std::tensor::div", sig(tensor_div)),
    ("std::tensor::scale", sig(tensor_scale)),
    ("std::tensor::relu", sig(tensor_unary)),
    ("std::tensor::sigmoid", sig(tensor_unary)),
    ("std::tensor::ln", sig(tensor_unary)),
    ("std::tensor::exp", sig(tensor_unary)),
    ("std::tensor::asin", sig(tensor_unary)),
    ("std::tensor::acos", sig(tensor_unary)),
    ("std::tensor::atan", sig(tensor_unary)),
    ("std::tensor::sinh", sig(tensor_unary)),
    ("std::tensor::cosh", sig(tensor_unary)),
    ("std::tensor::tanh", sig(tensor_unary)),
    ("std::tensor::cbrt", sig(tensor_unary)),
    ("std::tensor::sign", sig(tensor_unary)),
    ("std::tensor::softmax", sig(tensor_softmax)),
    ("std::tensor::sum", sig(tensor_sum)),
    ("std::tensor::mean", sig(tensor_mean)),
    ("std::tensor::max", sig(tensor_max)),
    ("std::tensor::argmax", sig(tensor_argmax_axis)),
    ("std::tensor::masked_fill", sig(tensor_masked_fill)),
    ("std::tensor::causal_mask", sig(tensor_causal_mask)),
    ("std::tensor::silu", sig(tensor_silu)),
    ("std::tensor::gelu", sig(tensor_gelu)),
    ("std::tensor::rms_norm", sig(tensor_rms_norm)),
    ("std::tensor::layer_norm", sig(tensor_layer_norm)),
    ("std::tensor::standardize", sig(tensor_standardize)),
    ("std::tensor::sin", sig(tensor_sin_cos)),
    ("std::tensor::cos", sig(tensor_sin_cos)),
    ("std::tensor::concat", sig(tensor_concat)),
    ("std::tensor::dot", sig(tensor_dot)),
    ("std::tensor::matmul", sig(tensor_matmul)),
    ("std::tensor::transpose", sig(tensor_transpose)),
    ("std::tensor::top_k", sig(tensor_top_k)),
    ("std::tensor::sample", sig(tensor_sample)),
    ("std::tensor::sqrt", sig(tensor_unary)),
    ("std::tensor::cumsum", sig(tensor_unary)),
    ("std::tensor::clip", sig(tensor_clip)),
    ("std::tensor::argsort", sig(tensor_pairwise)),
    ("std::tensor::argmin", sig(tensor_sum)),
    ("std::tensor::searchsorted", sig(tensor_searchsorted)),
    ("std::tensor::bincount", sig(tensor_bincount)),
    ("std::tensor::quantile", sig(tensor_quantile)),
    ("std::tensor::unique_counts", sig(tensor_unique_counts)),
    ("std::tensor::pairwise_distances", sig(tensor_pairwise)),
    ("std::tensor::from_vec_dyn", sig(any_to_unknown)),
    ("std::tensor::from_table", sig(tensor_from_table)),
    ("std::tensor::reshape_as", sig(tensor_reshape_as)),
    ("std::tensor::load_npy", sig(text_to_unknown)),
    ("std::tensor::save_npy", sig(unit2)),
    (
        "std::table::read_csv",
        sig_expected(read_check, read_result),
    ),
    (
        "std::table::read_json",
        sig_expected(read_json_check, read_result),
    ),
    (
        "std::table::lazy_csv",
        sig_expected(lazy_read_check, read_result),
    ),
    (
        "std::table::lazy_parquet",
        sig_expected(lazy_read_check, read_result),
    ),
    ("std::table::describe", sig(describe_check)),
    ("std::frame::to_json", sig(frame_to_json_check)),
    ("std::frame::columns", sig(frame_columns_check)),
    ("std::frame::read_csv", sig(frame_read_csv_check)),
    (
        "std::frame::from_image_dir",
        sig(frame_from_image_dir_check),
    ),
    ("std::frame::rows", sig(frame_rows_check)),
    ("std::frame::column", sig(frame_column_check)),
    (
        "std::table::read_parquet",
        sig_expected(read_check, read_result),
    ),
    (
        "std::table::read_ipc",
        sig_expected(read_check, read_result),
    ),
    (
        "std::table::read_flight",
        sig_expected(flight_read_check, read_result),
    ),
    (
        "std::table::read_csv_batches",
        sig_expected(batches_check, batches_result),
    ),
    (
        "std::table::read_parquet_batches",
        sig_expected(batches_check, batches_result),
    ),
    (
        "std::table::read_ipc_batches",
        sig_expected(batches_check, batches_result),
    ),
    ("std::table::sql", sig_expected(sql_check, sql_result)),
    (
        "std::table::explode",
        sig_expected(explode_check, explode_result),
    ),
    (
        "std::table::explode_outer",
        sig_expected(explode_check, explode_result),
    ),
    ("std::test::assert", sig(test_assert)),
    ("std::test::assert_eq", sig(test_assert_eq)),
    ("std::test::assert_msg", sig(test_assert_msg)),
    ("std::test::fail", sig(test_fail)),
    ("std::test::mock", sig(test_mock)),
    ("std::test::calls", sig(test_calls)),
    ("std::test::reset_mocks", sig(test_reset_mocks)),
    ("std::debug::dbg", sig(debug_dbg)),
    ("std::env::get", sig(env_get)),
    ("std::env::set", sig(env_set)),
    ("std::env::live", sig(env_live)),
    ("std::plot::bar", sig(plot_bar)),
    ("std::plot::line", sig(plot_line)),
    ("std::plot::histogram", sig(plot_histogram)),
    ("std::plot::density", sig(plot_histogram)),
    ("std::plot::lines", sig(plot_lines)),
    ("std::plot::box", sig(plot_box)),
    ("std::plot::scatter", sig(plot_scatter)),
    ("std::plot::axis_titles", sig(plot_axis_titles)),
    ("std::env::args", sig(env_args)),
    ("std::process::exit", sig(process_exit)),
    ("std::process::run", sig(process_run)),
    ("std::process::run_with", sig(process_run_with)),
    ("std::process::cwd", sig(zero_to_text)),
    ("std::fs::read", sig(fs_read)),
    ("std::fs::embed", sig(fs_embed)),
    ("std::fs::write", sig(fs_write)),
    (
        "std::db::postgres::PostgresClient::connect",
        sig(pg_connect),
    ),
    ("std::metrics::count", sig(metrics_count)),
    ("std::metrics::set", sig(metrics_set)),
    ("std::metrics::auc", sig(metrics_auc)),
    ("std::metrics::rank_sum", sig(metrics_rank_sum)),
    ("std::metrics::f1", sig(metrics_f1)),
    ("std::metrics::log_loss", sig(metrics_log_loss)),
    ("std::log::debug", sig(log_write)),
    ("std::log::info", sig(log_write)),
    ("std::log::warn", sig(log_write)),
    ("std::log::error", sig(log_write)),
    ("std::fs::exists", sig(fs_exists)),
    ("std::fs::read_bytes", sig(fs_read_bytes)),
    ("std::fs::write_bytes", sig(fs_write_bytes)),
    ("std::bytes::from_text", sig(bytes_from_text)),
    ("std::bytes::from_floats", sig(bytes_from_floats)),
    ("std::http::client::get", sig(client_no_body)),
    ("std::http::client::get_batch", sig(client_get_batch)),
    ("std::http::get", sig(client_no_body)),
    ("std::http::get_batch", sig(client_get_batch)),
    ("std::http::post", sig(client_with_body)),
    ("std::http::client::head", sig(client_no_body)),
    ("std::http::client::delete", sig(client_no_body)),
    ("std::http::client::post", sig(client_with_body)),
    ("std::http::client::put", sig(client_with_body)),
    ("std::encoding::hex", sig(bytes_to_text)),
    ("std::encoding::from_hex", sig(text_to_bytes_result)),
    ("std::encoding::base64", sig(bytes_to_text)),
    ("std::encoding::from_base64", sig(text_to_bytes_result)),
    ("std::crypto::sha256", sig(bytes_to_bytes)),
    ("std::crypto::hmac_sha256", sig(bytes_two_to_bytes)),
    ("std::crypto::rsa_sign_jwt", sig(crypto_rsa_sign_jwt)),
    ("std::path::join", sig(path_two_to_text)),
    ("std::path::parent", sig(path_one_to_option)),
    ("std::path::file_name", sig(path_one_to_option)),
    ("std::path::extension", sig(path_one_to_option)),
    ("std::path::relative", sig(path_two_to_option)),
    ("std::path::absolute", sig(path_one_to_text)),
    ("std::path::normalize", sig(path_one_to_text)),
    ("std::path::is_absolute", sig(path_bool)),
    ("std::path::stem", sig(path_one_to_option)),
    ("std::path::with_extension", sig(path_two_to_text)),
    ("std::fs::create_dir", sig(fs_unit_result_1)),
    ("std::fs::remove", sig(fs_unit_result_1)),
    ("std::fs::copy", sig(fs_unit_result_2)),
    ("std::fs::list_dir", sig(fs_list)),
    ("std::fs::walk", sig(fs_list)),
    ("std::fs::rename", sig(fs_unit_result_2)),
    ("std::fs::size", sig(fs_size)),
    ("std::fs::modified", sig(fs_modified)),
    ("std::fs::is_dir", sig(path_bool)),
    ("std::fs::permissions", sig(fs_permissions)),
    ("std::fs::temp_dir", sig(fs_temp)),
    ("std::fs::temp_file", sig(fs_temp)),
    ("std::fs::read_lines", sig(fs_read_lines)),
    ("std::fs::append", sig(fs_write)),
    ("std::fs::glob", sig(fs_glob)),
    ("std::json::stringify", sig(json_stringify)),
    (
        "std::json::parse",
        sig_expected(json_parse, json_parse_result),
    ),
    ("std::model::save", sig(model_save)),
    ("std::model::to_bytes", sig(model_to_bytes)),
    (
        "std::model::load",
        sig_expected(json_parse, model_load_result),
    ),
    (
        "std::model::from_bytes",
        sig_expected(model_from_bytes, model_load_result),
    ),
    ("std::model::load_safetensors", sig(model_tensor_map)),
    ("std::model::load_sharded", sig(model_tensor_map)),
    ("std::transformer::load", sig(transformer_load)),
    ("std::transformer::KVCache::new", sig(kv_cache_new)),
    ("std::transformer::forward", sig(transformer_forward)),
    ("std::transformer::generate", sig(transformer_generate)),
    ("std::transformer::Config::from_file", sig(config_from_file)),
    ("std::model::describe", sig(model_describe)),
    ("std::quantization::quantize_nf4", sig(r53_quantize_nf4)),
    ("std::quantization::dequantize_nf4", sig(r53_dequantize_nf4)),
    (
        "std::quantization::quantized_matmul",
        sig(r53_quantized_matmul),
    ),
    (
        "std::quantization::quantize_model_nf4",
        sig(r53_quantize_model_nf4),
    ),
    ("std::lora::Options::new", sig(r53_options_new)),
    ("std::lora::wrap", sig(r53_wrap)),
    ("std::lora::params", sig(r53_lora_params)),
    ("std::lora::set_eval", sig(r53_lora_set_eval)),
    ("std::lora::merge", sig(r53_lora_unit_result)),
    ("std::lora::unmerge", sig(r53_lora_unit_result)),
    ("std::lora::merged_model", sig(r53_merged_model)),
    ("std::lora::save_adapter", sig(r53_lora_dir_result)),
    ("std::lora::load_adapter", sig(r53_lora_dir_result)),
    ("std::lora::save_merged", sig(r53_lora_dir_result)),
    ("std::lora::sft_loss", sig(r53_sft_loss)),
    ("std::lora::Trainer::new", sig(r53_trainer_new)),
    ("std::lora::train_step", sig(r53_train_step)),
    ("std::data::load_jsonl", sig(r53_load_jsonl)),
    ("std::data::load_parquet", sig(r53_load_parquet)),
    ("std::data::encode_sft", sig(r53_encode_sft)),
    ("std::data::batches", sig(r53_batches)),
    ("std::checkpoint::State::new", sig(r54_state_new)),
    ("std::checkpoint::save", sig(r54_save)),
    ("std::checkpoint::load", sig(r54_load)),
    ("std::eval::perplexity", sig(r54_perplexity)),
    ("std::eval::exact_match", sig(r54_exact_match)),
    ("std::eval::latency", sig(r54_latency)),
    ("std::table::from_rows", sig(from_rows)),
    (
        "std::table::from_json",
        sig_expected(table_from_json, table_from_json_result),
    ),
    ("std::table::to_rows", sig(to_rows)),
    ("std::table::collect", sig(table_collect)),
    ("std::table::len", sig(table_len)),
    (
        "std::table::sum",
        sig_expected(table_reduce_check, sum_expected),
    ),
    (
        "std::table::mean",
        sig_expected(table_reduce_check, mean_expected),
    ),
    ("std::table::write_csv", sig(write_table)),
    ("std::table::write_parquet", sig(write_parquet_check)),
    ("std::table::write_ipc", sig(write_table)),
    ("std::table::write_flight", sig(flight_write_check)),
    ("std::table::head", sig(table_head)),
    ("std::table::tail", sig(table_head)),
    ("std::table::sort_by", sig(table_sort)),
    ("std::table::sort_by_desc", sig(table_sort)),
    ("std::table::concat", hinted(table_concat, concat_hint)),
    ("std::table::select", sig(table_select)),
    ("std::table::dropna", sig(table_select)),
    ("std::table::sample", sig(table_sample)),
    (
        "std::table::with_column",
        Sig {
            check: with_column_check,
            hint: with_column_hint,
            from_expected: None,
        },
    ),
    ("std::table::group_by", sig(table_group_by)),
    ("std::table::left_join", sig(table_join_check)),
    ("std::table::inner_join", sig(table_join_check)),
    ("std::table::right_join", sig(table_join_check)),
    ("std::table::pivot", sig(table_pivot_check)),
    ("std::table::melt", sig(table_melt_check)),
    ("std::table::rolling", hinted(table_rolling, rolling_hint)),
    (
        "std::table::rolling_by",
        hinted(table_rolling_by, rolling_by_hint),
    ),
    (
        "std::table::resample",
        hinted(table_resample, resample_hint),
    ),
    (
        "std::table::resample_in_zone",
        hinted(table_resample_in_zone, resample_in_zone_hint),
    ),
    ("std::table::shift", sig(table_shift)),
    ("std::table::diff", sig(table_diff)),
    ("std::table::cum_sum", sig(table_cum_sum)),
    ("std::table::rank", sig(table_rank)),
    ("std::table::split", sig(table_split)),
    (
        "std::table::filter",
        Sig {
            check: filter_rows,
            hint: filter_rows_hint,
            from_expected: None,
        },
    ),
    ("std::table::map", sig(table_map)),
    ("std::io::print", sig(print)),
    ("std::io::println", sig(print)),
    ("std::io::read_stdin", sig(read_stdin)),
    ("std::io::read_line", sig(zero_to_text)),
    ("std::io::eprint", sig(print)),
    ("std::io::eprintln", sig(print)),
    ("std::io::is_terminal", sig(zero_to_bool)),
    ("std::http::Response::new", sig(response_new)),
    ("std::http::Response::text", sig(response_text)),
    ("std::http::Response::html", sig(response_text)),
    ("std::http::Response::bytes", sig(response_bytes)),
    (
        "std::http::Response::events",
        Sig {
            check: response_events,
            hint: response_events_hint,
            from_expected: None,
        },
    ),
    ("std::http::Status::BadRequest", sig(status)),
    ("std::http::Status::Unauthorized", sig(status)),
    ("std::http::Status::Forbidden", sig(status)),
    ("std::http::Status::NotFound", sig(status)),
    ("std::http::Status::Unprocessable", sig(status)),
    ("std::http::Status::Internal", sig(status)),
    (
        "std::vecstore::new",
        sig_expected(vecstore_new, vecstore_new_result),
    ),
    ("std::vecstore::insert", sig(vecstore_insert)),
    ("std::vecstore::remove", sig(vecstore_remove)),
    ("std::vecstore::len", sig(vecstore_len)),
    ("std::vecstore::metric", sig(vecstore_metric)),
    ("std::vecstore::dim", sig(vecstore_dimension)),
    (
        "std::vecstore::search",
        Sig {
            check: vecstore_search,
            hint: vecstore_search_hint,
            from_expected: None,
        },
    ),
    ("std::vecstore::save", sig(vecstore_save)),
    (
        "std::vecstore::load",
        sig_expected(vecstore_load, vecstore_load_result),
    ),
    ("std::vecstore::cosine", sig(vecstore_similarity)),
    ("std::vecstore::dot", sig(vecstore_similarity)),
    ("std::vecstore::l2", sig(vecstore_similarity)),
    ("std::vecstore::embed", sig(vecstore_embed)),
    (
        "std::ai::embeddings::OllamaEmbedder::new",
        sig(new_embedder),
    ),
    ("std::ai::llm::OpenAIClient::new", sig(new_llm)),
    ("std::db::pgvector::PgVectorClient::connect", sig(connect)),
];

const METHODS: &[(&str, &str, Sig)] = &[
    ("Options", "scale", sig(fixed::<0, 2>)),
    ("Options", "r", sig(fixed::<0, 1>)),
    ("Options", "alpha", sig(fixed::<0, 2>)),
    ("Options", "dropout", sig(fixed::<0, 2>)),
    ("LoRAModel", "set_eval", sig(fixed::<1, 0>)),
    ("LoRAModel", "merge", sig(fixed::<0, 7>)),
    ("LoRAModel", "unmerge", sig(fixed::<0, 7>)),
    ("LoRAModel", "merged_model", sig(fixed::<0, 9>)),
    ("LoRAModel", "save_adapter", sig(fixed::<1, 7>)),
    ("LoRAModel", "load_adapter", sig(fixed::<1, 7>)),
    ("LoRAModel", "save_merged", sig(fixed::<1, 7>)),
    ("LoRAModel", "forward", sig(fixed::<1, 4>)),
    ("LoRAModel", "logits", sig(fixed::<1, 4>)),
    ("LoRAModel", "sft_loss", sig(fixed::<1, 16>)),
    ("LoraTrainer", "step", sig(fixed::<0, 1>)),
    ("LoraTrainer", "lr", sig(fixed::<0, 2>)),
    ("LoraTrainer", "optimizer", sig(fixed::<0, 10>)),
    ("LoraTrainer", "rng", sig(fixed::<0, 19>)),
    ("LoraTrainer", "rng_state", sig(fixed::<0, 5>)),
    ("AdamW", "step", sig(au_opt_method_step)),
    ("AdamW", "set_schedule", sig(au_set_schedule)),
    ("AdamW", "state", sig(au_opt_state)),
    ("AdamW", "load_state", sig(au_load_state)),
    ("QuantizedTensor", "dequantize", sig(fixed::<0, 4>)),
    ("QuantizedTensor", "shape", sig(fixed::<0, 5>)),
    ("QuantizedTensor", "compute_dtype", sig(fixed::<0, 6>)),
    ("QuantizedTensor", "block_size", sig(fixed::<0, 1>)),
    ("QuantizedTensor", "double_quant", sig(fixed::<0, 3>)),
    ("Dataset", "len", sig(fixed::<0, 1>)),
    ("Dataset", "records", sig(fixed::<0, 15>)),
    ("EncodedDataset", "len", sig(fixed::<0, 1>)),
    ("EncodedDataset", "samples", sig(fixed::<0, 15>)),
    ("EncodedDataset", "eos_token_id", sig(fixed::<0, 1>)),
    ("EncodedDataset", "pad_token_id", sig(fixed::<0, 1>)),
    ("Batch", "input_ids", sig(fixed::<0, 4>)),
    ("Batch", "labels", sig(fixed::<0, 4>)),
    ("Batch", "attention_mask", sig(fixed::<0, 4>)),
    ("State", "step", sig(fixed::<0, 1>)),
    ("State", "epoch", sig(fixed::<0, 1>)),
    ("State", "seed", sig(fixed::<0, 1>)),
    ("State", "params", sig(fixed::<0, 8>)),
    ("State", "meta", sig(fixed::<0, 13>)),
    ("State", "optimizer", sig(fixed::<0, 10>)),
    ("State", "schedule", sig(fixed::<0, 11>)),
    ("State", "rng", sig(fixed::<0, 12>)),
    ("LatencyReport", "p50_ms", sig(fixed::<0, 2>)),
    ("LatencyReport", "p95_ms", sig(fixed::<0, 2>)),
    ("LatencyReport", "ttft_ms", sig(fixed::<0, 2>)),
    ("LatencyReport", "tokens_per_s", sig(fixed::<0, 2>)),
    ("LatencyReport", "warmup", sig(fixed::<0, 1>)),
    ("LatencyReport", "runs", sig(fixed::<0, 1>)),
    ("LatencyReport", "to_json", sig(fixed::<0, 17>)),
    ("CausalLM", "config", sig(config_get)),
    ("CausalLM", "params", sig(model_params)),
    ("KVCache", "append", sig(tf_cache_append)),
    ("KVCache", "slice", sig(tf_cache_slice)),
    ("KVCache", "len", sig(tf_cache_len)),
    ("KVCache", "clear", sig(tf_cache_clear)),
    ("Config", "architectures", sig(config_texts)),
    ("Config", "hidden_size", sig(config_int)),
    ("Config", "num_hidden_layers", sig(config_int)),
    ("Config", "num_attention_heads", sig(config_int)),
    ("Config", "num_key_value_heads", sig(config_int)),
    ("Config", "intermediate_size", sig(config_int)),
    ("Config", "head_dim", sig(config_int)),
    ("Config", "rope_theta", sig(config_float)),
    ("Config", "rope_scaling", sig(config_value)),
    ("Config", "vocab_size", sig(config_int)),
    ("Config", "max_position_embeddings", sig(config_int_opt)),
    ("Config", "rms_norm_eps", sig(config_float)),
    ("Config", "tie_word_embeddings", sig(config_bool)),
    ("Config", "eos_token_id", sig(config_int_opt)),
    ("Response", "status", sig(response_status)),
    ("Response", "header", sig(response_header)),
    ("Response", "set_cookie", sig(response_set_cookie)),
    ("Response", "set_cookie_with", sig(response_set_cookie_with)),
    ("HttpResponse", "status", sig(response_status_code)),
    ("HttpResponse", "ok", sig(bytes_is_empty)),
    ("HttpResponse", "header", sig(http_header)),
    ("HttpResponse", "headers", sig(http_headers)),
    ("HttpResponse", "text", sig(bytes_to_text_result)),
    ("HttpResponse", "bytes", sig(http_bytes)),
    ("Bytes", "len", sig(bytes_len)),
    ("Bytes", "is_empty", sig(bytes_is_empty)),
    ("Bytes", "get", sig(bytes_get)),
    ("Bytes", "slice", sig(bytes_slice)),
    ("Bytes", "concat", sig(bytes_concat)),
    ("Bytes", "to_text", sig(bytes_to_text_result)),
    ("Bytes", "to_list", sig(bytes_to_list)),
    ("Scaler", "apply", sig(floats_to_floats)),
    ("Scaler", "inverse", sig(floats_to_floats)),
    ("Scaler", "mean", sig(no_args_float)),
    ("Scaler", "std", sig(no_args_float)),
    ("LabelEncoder", "encode", sig(encoder_encode)),
    ("LabelEncoder", "decode", sig(encoder_decode)),
    ("LabelEncoder", "classes", sig(no_args_texts)),
    ("Features", "transform", sig(features_transform)),
    ("Features", "names", sig(no_args_texts)),
    ("Features", "width", sig(sparse_int)),
    ("Features", "target", sig(no_args_text)),
    ("Tape", "bind", sig(nn_method_bind)),
    ("Tape", "backward", sig(au_method_backward)),
    (
        "Tape",
        "param",
        sig_expected(nn_method_param, nn_param_result),
    ),
    ("Tape", "retain_graph", sig(au_tape_unit)),
    ("Tape", "clear", sig(au_tape_unit)),
    ("Tape", "checkpoint", sig(au_method_checkpoint)),
    (
        "Var",
        "value",
        sig_expected(au_var_value, au_expected_tensor),
    ),
    ("Var", "requires_grad", sig(au_no_args_bool)),
    ("Var", "freeze", sig(au_freeze)),
    ("Var", "name", sig(au_no_args_text)),
    ("Grads", "get", sig_expected(nn_grad_get, nn_grad_result)),
    ("Optimizer", "step", sig(au_opt_method_step)),
    ("Optimizer", "set_schedule", sig(au_set_schedule)),
    ("Optimizer", "state", sig(au_opt_state)),
    ("Optimizer", "load_state", sig(au_load_state)),
    ("Schedule", "step", sig(au_schedule_step)),
    ("Schedule", "lr", sig(au_schedule_lr)),
    ("Accumulator", "backward", sig(au_acc_backward)),
    ("Accumulator", "ready", sig(au_no_args_bool)),
    ("StepReport", "step", sig(au_no_args_int)),
    ("StepReport", "lr", sig(au_no_args_float)),
    ("StepReport", "grad_norm", sig(au_no_args_float)),
    ("StepReport", "overflow", sig(au_no_args_bool)),
    ("GBDT", "predict", sig(gbdt_predict)),
    (
        "GBDT",
        "predict_proba",
        sig_expected(gbdt_predict, gbdt_proba_result),
    ),
    ("GBDT", "importances", sig(gbdt_importances)),
    ("GBDT", "best_iteration", sig(gbdt_int)),
    ("GBDT", "n_trees", sig(gbdt_int)),
    ("GBDT", "classes", sig(gbdt_texts)),
    ("LogisticSGDModel", "weights", sig(ml_sgd_model_weights)),
    ("LogisticSGDModel", "bias", sig(ml_sgd_model_bias)),
    ("OnnxModel", "inputs", sig(onnx_io)),
    ("OnnxModel", "outputs", sig(onnx_io)),
    ("OnnxModel", "run", sig(onnx_run)),
    ("OnnxModel", "save", sig(onnx_model_save)),
    ("OnnxModel", "run_batch", sig(onnx_run_batch)),
    ("OnnxValue", "shape", sig(onnx_shape)),
    ("OnnxValue", "kind", sig(onnx_kind)),
    ("OnnxValue", "floats", sig(onnx_floats)),
    ("OnnxValue", "rows", sig(onnx_rows)),
    ("OnnxValue", "ints", sig(encoding_ids)),
    ("OnnxValue", "top_k", sig(onnx_top_k)),
    ("OnnxValue", "take_rows", sig(onnx_take_rows)),
    ("Tokenizer", "encode", sig(tokenizer_encode)),
    ("Tokenizer", "decode", sig(tokenizer_decode)),
    ("Tokenizer", "id_of", sig(tokenizer_id_of)),
    ("Encoding", "ids", sig(encoding_ids)),
    ("Encoding", "tokens", sig(encoding_tokens)),
    ("Encoding", "offsets", sig(encoding_offsets)),
    ("Encoding", "words", sig(encoding_words)),
    ("Sparse", "rows", sig(sparse_int)),
    ("Sparse", "cols", sig(sparse_int)),
    ("Sparse", "nnz", sig(sparse_int)),
    ("Sparse", "get", sig(sparse_get)),
    ("Sparse", "row", sig(sparse_row)),
    ("Sparse", "select_rows", sig(sparse_select)),
    ("Sparse", "select_cols", sig(sparse_select)),
    ("Sparse", "row_sums", sig(sparse_sums)),
    ("Sparse", "col_sums", sig(sparse_sums)),
    ("Sparse", "row_counts", sig(sparse_counts)),
    ("Sparse", "col_counts", sig(sparse_counts)),
    ("Sparse", "normalize_rows", sig(sparse_same)),
    ("Sparse", "transpose", sig(sparse_same)),
    ("Sparse", "scale", sig(sparse_scale)),
    ("Sparse", "scale_rows", sig(sparse_scale_by)),
    ("Sparse", "scale_cols", sig(sparse_scale_by)),
    ("Sparse", "matvec", sig(sparse_matvec)),
    ("Sparse", "matmul", sig(sparse_matmul)),
    ("Sparse", "to_dense", sig(sparse_to_dense)),
    ("Generator", "int", sig(generator_int)),
    ("Generator", "float", sig(generator_float)),
    ("Generator", "choice", sig(generator_choice)),
    ("Generator", "shuffle", sig(generator_shuffle)),
    ("Generator", "sample", sig(generator_sample)),
    ("Duration", "seconds", sig(duration_part)),
    ("Duration", "minutes", sig(duration_part)),
    ("Duration", "hours", sig(duration_part)),
    ("Duration", "days", sig(duration_part)),
    ("Duration", "add", sig(duration_arithmetic)),
    ("Duration", "sub", sig(duration_arithmetic)),
    ("Duration", "compare", sig(duration_compare)),
    ("Value", "get", sig(value_key)),
    ("Value", "at", sig(value_index)),
    ("Value", "as_text", sig(value_as_text)),
    ("Value", "as_float", sig(value_as_float)),
    ("Value", "as_int", sig(value_as_int)),
    ("Value", "as_bool", sig(value_as_bool)),
    ("Value", "is_null", sig(value_is_null)),
    ("Value", "kind", sig(value_kind)),
    ("Value", "keys", sig(value_keys)),
    ("Value", "values", sig(value_values)),
    ("Value", "len", sig(value_len)),
    ("TaskHandle", "is_done", sig(task_handle_bool)),
    ("TaskHandle", "cancel", sig(task_handle_bool)),
    ("TaskHandle", "wait", sig(task_handle_wait)),
    ("RateLimiter", "acquire", sig(rate_method)),
    ("RateLimiter", "available", sig(rate_method)),
    ("Cache", "get", sig(cache_get)),
    ("Cache", "set", sig(cache_set)),
    ("Cache", "remove", sig(cache_get)),
    ("Cache", "clear", sig(cache_clear)),
    ("Cache", "len", sig(cache_clear)),
    ("Sink", "send", sig(sink_send)),
    ("Sink", "event", sig(sink_event)),
    ("Sink", "comment", sig(sink_comment)),
    ("SqliteDb", "execute", sig(sqlite_method)),
    ("SqliteDb", "query", sig(sqlite_method)),
    ("PostgresClient", "execute", sig(pg_execute)),
    (
        "PostgresClient",
        "query",
        sig_expected(pg_query, pg_query_result),
    ),
    ("Request", "header", sig(request_header)),
    ("Request", "cookie", sig(request_header)),
    ("Request", "method", sig(request_text)),
    ("Request", "path", sig(request_text)),
    ("Request", "body", sig(http_bytes)),
    ("Request", "text", sig(bytes_to_text_result)),
    ("Request", "form", sig(http_headers)),
    ("Request", "uploads", sig(request_uploads)),
    ("Upload", "name", sig(request_text)),
    ("Upload", "filename", sig(upload_optional_text)),
    ("Upload", "content_type", sig(upload_optional_text)),
    ("Upload", "bytes", sig(http_bytes)),
    ("Upload", "text", sig(bytes_to_text_result)),
    ("Upload", "len", sig(response_status_code)),
    ("OllamaEmbedder", "embed", sig(embed)),
    ("OpenAIClient", "complete", sig(complete)),
    ("OpenAIClient", "chat", sig(llm_chat)),
    ("OpenAIClient", "stream", sig(llm_stream)),
    ("OpenAIClient", "with_system", sig(llm_with_text)),
    ("OpenAIClient", "with_key", sig(llm_with_text)),
    ("OpenAIClient", "with_base_url", sig(llm_with_text)),
    ("OpenAIClient", "temperature", sig(llm_temperature)),
    ("OpenAIClient", "max_tokens", sig(llm_max_tokens)),
    ("OpenAIClient", "stop", sig(llm_stop)),
    ("OpenAIClient", "with_tools", sig(llm_with_tools)),
    ("OpenAIClient", "tool_choice", sig(llm_with_text)),
    ("OpenAIClient", "response_format", sig(llm_with_text)),
    ("LlmReply", "text", sig(request_text)),
    ("LlmReply", "stop_reason", sig(request_text)),
    ("LlmReply", "input_tokens", sig(response_status_code)),
    ("LlmReply", "output_tokens", sig(response_status_code)),
    ("LlmReply", "tool_calls", sig(request_texts)),
    ("LlmError", "kind", sig(request_text)),
    ("LlmError", "message", sig(request_text)),
    ("LlmError", "retry_after", sig(llm_retry_after)),
    (
        "PgVectorClient",
        "search_collection",
        sig(search_collection),
    ),
    ("PgVectorClient", "with_vector", sig(with_vector)),
    ("PgVectorClient", "limit", sig(limit)),
    ("PgVectorClient", "execute", sig(execute)),
    ("PgVectorClient", "insert", sig(insert)),
];

/// Importable std types: full path -> short name.
const TYPES: &[&str] = &[
    "std::http::Request",
    "std::http::Upload",
    "std::http::Response",
    "std::http::Sink",
    "std::http::Next",
    "std::http::Status",
    "std::task::TaskHandle",
    "std::rate::RateLimiter",
    "std::cache::Cache",
    "std::random::Generator",
    "std::time::Duration",
    "std::sparse::Sparse",
    "std::lora::Options",
    "std::lora::LoRAModel",
    "std::lora::LoraTrainer",
    "std::quantization::QuantizedTensor",
    "std::data::Dataset",
    "std::data::EncodedDataset",
    "std::data::Batch",
    "std::checkpoint::State",
    "std::eval::LatencyReport",
    "std::transformer::CausalLM",
    "std::transformer::KVCache",
    "std::transformer::Config",
    "std::onnx::OnnxModel",
    "std::onnx::OnnxValue",
    "std::tokenize::Tokenizer",
    "std::tokenize::Encoding",
    "std::ml::Scaler",
    "std::ml::LabelEncoder",
    "std::ml::Features",
    "std::optim::Optimizer",
    "std::optim::AdamW",
    "std::optim::Schedule",
    "std::optim::Accumulator",
    "std::optim::StepReport",
    "std::autograd::Tape",
    "std::autograd::Var",
    "std::autograd::Grads",
    "std::nn::Tape",
    "std::nn::Grads",
    "std::nn::SGD",
    "std::nn::Adam",
    "std::nn::Optimizer",
    "std::ml::GBDT",
    "std::ml::LogisticSGDModel",
    "std::bytes::Bytes",
    "std::json::Value",
    "std::http::client::HttpResponse",
    "std::ai::embeddings::OllamaEmbedder",
    "std::ai::llm::OpenAIClient",
    "std::ai::llm::LlmReply",
    "std::ai::llm::LlmError",
    "std::db::sqlite::SqliteDb",
    "std::db::postgres::PostgresClient",
    "std::db::pgvector::PgVectorClient",
    "std::db::pgvector::VectorQuery",
    "std::vecstore::VecStore",
];

pub fn function(path: &str) -> Option<Sig> {
    FUNCTIONS.iter().find(|(p, _)| *p == path).map(|(_, s)| *s)
}

pub fn method(ty: &str, name: &str) -> Option<Sig> {
    METHODS
        .iter()
        .find(|(t, n, _)| *t == ty && *n == name)
        .map(|(_, _, s)| *s)
}

/// Whether `short_name` is a std type that has methods (so unknown methods are errors).
pub fn is_std_type(short_name: &str) -> bool {
    TYPES
        .iter()
        .any(|p| p.rsplit("::").next() == Some(short_name))
}

pub fn is_type(path: &str) -> bool {
    TYPES.contains(&path)
}

/// Whether `path` names a std module (a proper prefix of some item).
pub fn is_module(path: &str) -> bool {
    let prefix = format!("{path}::");
    path == "std"
        || FUNCTIONS.iter().any(|(p, _)| p.starts_with(&prefix))
        || TYPES.iter().any(|p| p.starts_with(&prefix))
}

/// Every std function path, for runtimes that must implement them all.
pub fn function_paths() -> impl Iterator<Item = &'static str> {
    FUNCTIONS.iter().map(|(p, _)| *p)
}

pub fn method_names() -> impl Iterator<Item = (&'static str, &'static str)> {
    METHODS.iter().map(|(t, n, _)| (*t, *n))
}

pub fn type_paths() -> impl Iterator<Item = &'static str> {
    TYPES.iter().copied()
}

/// What a name inside a std module refers to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ItemKind {
    Module,
    Function,
    Type,
}

/// The direct children of the std path `prefix` (e.g. `std.text`), sorted, without duplicates.
pub fn children(prefix: &str) -> Vec<(String, ItemKind)> {
    let start = format!("{prefix}::");
    let mut out: Vec<(String, ItemKind)> = Vec::new();
    let mut add = |path: &str, leaf: ItemKind| {
        let Some(rest) = path.strip_prefix(&start) else {
            return;
        };
        let (name, kind) = match rest.split_once("::") {
            Some((head, _)) => (head, ItemKind::Module),
            None => (rest, leaf),
        };
        if !out.iter().any(|(n, _)| n == name) {
            out.push((name.to_string(), kind));
        }
    };
    for p in function_paths() {
        add(p, ItemKind::Function);
    }
    for p in type_paths() {
        add(p, ItemKind::Type);
    }
    out.sort();
    out
}

/// Methods available on the std type `ty`, with their names.
pub fn methods_of(ty: &str) -> Vec<&'static str> {
    METHODS
        .iter()
        .filter(|(t, _, _)| *t == ty)
        .map(|(_, n, _)| *n)
        .collect()
}

/// A method built into the language: its name and how it reads.
pub type BuiltinMethod = (&'static str, &'static str);

const TEXT_METHODS: &[BuiltinMethod] = &[
    ("is_empty", "() -> Bool"),
    ("len", "() -> u64"),
    ("trim", "() -> Text"),
    ("trim_start", "() -> Text"),
    ("trim_end", "() -> Text"),
    ("strip_prefix", "(prefix: Text) -> Text?"),
    ("strip_suffix", "(suffix: Text) -> Text?"),
    ("split_once", "(sep: Text) -> (Text, Text)?"),
    ("rsplit", "(sep: Text) -> List[Text]"),
    ("pad_left", "(n, fill: Text) -> Text"),
    ("pad_right", "(n, fill: Text) -> Text"),
    ("count", "(part: Text) -> u64"),
    ("is_digit", "() -> Bool"),
    ("is_alpha", "() -> Bool"),
    ("is_upper", "() -> Bool"),
    ("to_title", "() -> Text"),
    ("to_lowercase", "() -> Text"),
    ("to_uppercase", "() -> Text"),
    ("contains", "(part: Text) -> Bool"),
    ("starts_with", "(prefix: Text) -> Bool"),
    ("ends_with", "(suffix: Text) -> Bool"),
    ("replace", "(from: Text, to: Text) -> Text"),
    ("split", "(sep: Text) -> List[Text]"),
    ("find", "(part: Text) -> u64?"),
    ("to_int", "() -> i64?"),
    ("to_float", "() -> f64?"),
    ("chars", "() -> List[Text]"),
    ("lines", "() -> List[Text]"),
    ("slice", "(start, end) -> Text"),
];

const LIST_METHODS: &[BuiltinMethod] = &[
    ("is_empty", "() -> Bool"),
    ("len", "() -> u64"),
    ("push", "(x: T)"),
    ("insert", "(i, x: T)"),
    ("remove", "(i) -> T?"),
    ("append", "(other: List[T])"),
    ("push_all", "(other: List[T])"),
    ("unique", "() -> List[T]"),
    ("flat_map", "(f: (T) -> List[U]) -> List[U]"),
    ("group_by", "(f: (T) -> K) -> Map[K, List[T]]"),
    ("sort_by", "(before: (T, T) -> Bool)"),
    ("sort_by_key", "(f: (T) -> K)"),
    ("index_of", "(x: T) -> u64?"),
    ("chunks", "(n) -> List[List[T]]"),
    ("windows", "(n) -> List[List[T]]"),
    ("min_by", "(f: (T) -> K) -> T?"),
    ("max_by", "(f: (T) -> K) -> T?"),
    ("contains", "(x: T) -> Bool"),
    ("first", "() -> T?"),
    ("last", "() -> T?"),
    ("pop", "() -> T?"),
    ("get", "(i) -> T?"),
    ("sort", "()"),
    ("reverse", "()"),
    ("map", "(f: (T) -> U) -> List[U]"),
    ("filter", "(f: (T) -> Bool) -> List[T]"),
    ("take", "(n) -> List[T]"),
    ("skip", "(n) -> List[T]"),
    ("count", "(f: (T) -> Bool) -> u64"),
    ("any", "(f: (T) -> Bool) -> Bool"),
    ("all", "(f: (T) -> Bool) -> Bool"),
    ("find", "(f: (T) -> Bool) -> T?"),
    ("for_each", "(f: (T) -> ())"),
    ("fold", "(init: A, f: (A, T) -> A) -> A"),
    ("enumerate", "() -> List[(u64, T)]"),
    ("zip", "(other: List[U]) -> List[(T, U)]"),
    ("sum", "() -> T"),
    ("min", "() -> T?"),
    ("max", "() -> T?"),
    ("join", "(sep: Text) -> Text"),
    ("slice", "(start, end) -> List[T]"),
];

const OPTION_METHODS: &[BuiltinMethod] = &[
    ("is_some", "() -> Bool"),
    ("is_none", "() -> Bool"),
    ("unwrap", "() -> T"),
    ("unwrap_or", "(default: T) -> T"),
    ("unwrap_or_else", "(f: () -> T) -> T"),
    ("expect", "(message: Text) -> T"),
    ("map", "(f: (T) -> U) -> U?"),
    ("and_then", "(f: (T) -> U?) -> U?"),
    ("filter", "(f: (T) -> Bool) -> T?"),
    ("ok_or", "(error: E) -> Result[T, E]"),
];

const RESULT_METHODS: &[BuiltinMethod] = &[
    ("is_ok", "() -> Bool"),
    ("is_err", "() -> Bool"),
    ("unwrap", "() -> T"),
    ("expect", "(message: Text) -> T"),
    ("unwrap_or", "(default: T) -> T"),
    ("unwrap_or_else", "(f: (E) -> T) -> T"),
    ("map", "(f: (T) -> U) -> Result[U, E]"),
    ("map_err", "(f: (E) -> F) -> Result[T, F]"),
    ("and_then", "(f: (T) -> Result[U, E]) -> Result[U, E]"),
    ("ok", "() -> T?"),
    ("err", "() -> E?"),
];

const MAP_METHODS: &[BuiltinMethod] = &[
    ("insert", "(key: K, value: V)"),
    ("get", "(key: K) -> V?"),
    ("get_or", "(key: K, default: V) -> V"),
    ("update", "(key: K, f: (V?) -> V?)"),
    ("remove", "(key: K) -> V?"),
    ("contains_key", "(key: K) -> Bool"),
    ("len", "() -> u64"),
    ("is_empty", "() -> Bool"),
    ("keys", "() -> List[K]"),
    ("values", "() -> List[V]"),
    ("entries", "() -> List[(K, V)]"),
];

const SET_METHODS: &[BuiltinMethod] = &[
    ("insert", "(item: T)"),
    ("insert_all", "(items: List[T])"),
    ("remove", "(item: T)"),
    ("contains", "(item: T) -> Bool"),
    ("contains_all", "(items: List[T]) -> List[Bool]"),
    ("count_present", "(items: List[T]) -> u64"),
    ("len", "() -> u64"),
    ("is_empty", "() -> Bool"),
    ("to_list", "() -> List[T]"),
    ("union", "(other: Set[T]) -> Set[T]"),
    ("intersection", "(other: Set[T]) -> Set[T]"),
    ("difference", "(other: Set[T]) -> Set[T]"),
    ("is_subset", "(other: Set[T]) -> Bool"),
];

const TABLE_METHODS: &[BuiltinMethod] = &[
    ("len", "() -> u64"),
    ("is_empty", "() -> Bool"),
    ("to_rows", "() -> List[row]"),
    (
        "sql",
        "(query: Text, u: Table, v: Table, w: Table) -> Table",
    ),
    ("filter", "(keep: (row) -> Bool) -> Table"),
    ("map", "(f: (row) -> row) -> Table"),
    ("take", "(n: Int) -> Table"),
    ("collect", "() -> Table"),
    ("head", "(n: Int) -> Table"),
    ("tail", "(n: Int) -> Table"),
    ("sort_by", "(column: Text) -> Table"),
    ("sort_by_desc", "(column: Text) -> Table"),
    ("concat", "(other: Table) -> Table"),
    ("split", "(rows: Int) -> List[Table]"),
    ("select", "(columns: List[Text]) -> Table"),
    ("dropna", "(columns: List[Text]) -> Table"),
    ("sample", "(n: Int, seed: Int) -> Table"),
    ("with_column", "(name: Text, f: (row) -> T) -> Table"),
    (
        "group_by",
        "(keys: List[Text], aggregations: List[Text]) -> Table",
    ),
    (
        "left_join",
        "(u: Table, on: List[Text], suffix: Text) -> Table",
    ),
    (
        "inner_join",
        "(u: Table, on: List[Text], suffix: Text) -> Table",
    ),
    (
        "right_join",
        "(u: Table, on: List[Text], suffix: Text) -> Table",
    ),
    (
        "pivot",
        "(index: Text, column: Text, values: List[Text], categories: List[Text]) -> Table",
    ),
    (
        "melt",
        "(id: List[Text], value: List[Text], variable: Text, value_name: Text) -> Table",
    ),
    (
        "rolling",
        "(name: Text, n: Int, f: (window: List[row]) -> V) -> Table",
    ),
    (
        "rolling_by",
        "(name: Text, time: Text, duration: Duration, f: (window: List[row]) -> V) -> Table",
    ),
    (
        "resample",
        "(time: Text, interval: Text, name: Text, f: (window: List[row]) -> V) -> Table",
    ),
    (
        "resample_in_zone",
        "(time: Text, interval: Text, name: Text, zone: Text, f: (window: List[row]) -> V) -> Table",
    ),
    ("shift", "(name: Text, n: Int) -> Table"),
    ("diff", "(name: Text, n: Int) -> Table"),
    ("cum_sum", "(name: Text) -> Table"),
    ("rank", "(name: Text) -> Table"),
];

const TENSOR_METHODS: &[BuiltinMethod] = &[
    ("add", "(other) -> Tensor"),
    ("sub", "(other) -> Tensor"),
    ("mul", "(other) -> Tensor"),
    ("div", "(other) -> Tensor"),
    ("scale", "(k) -> Tensor"),
    ("relu", "() -> Tensor"),
    ("sigmoid", "() -> Tensor"),
    ("ln", "() -> Tensor"),
    ("exp", "() -> Tensor"),
    ("asin", "() -> Tensor"),
    ("acos", "() -> Tensor"),
    ("atan", "() -> Tensor"),
    ("sinh", "() -> Tensor"),
    ("cosh", "() -> Tensor"),
    ("tanh", "() -> Tensor"),
    ("cbrt", "() -> Tensor"),
    ("sign", "() -> Tensor"),
    ("softmax", "() -> Tensor"),
    ("sum", "() -> number"),
    ("mean", "() -> number"),
    ("argmax", "() -> u64"),
    ("dot", "(other) -> number"),
    ("matmul", "(other) -> Tensor"),
    ("transpose", "() -> Tensor"),
    ("reshape", "(shape) -> Tensor"),
    ("to_vec", "() -> List"),
];

/// The methods the language gives every value of `ty` (not those the user declares), in the order
/// the type checker lists them when a name is misspelled.
pub fn builtin_methods(ty: &Ty) -> &'static [BuiltinMethod] {
    match ty {
        Ty::Prim(p) if p.is_text() => TEXT_METHODS,
        Ty::Vec(_) => LIST_METHODS,
        Ty::Option(_) => OPTION_METHODS,
        Ty::Result(..) => RESULT_METHODS,
        Ty::Map(..) => MAP_METHODS,
        Ty::Set(..) => SET_METHODS,
        Ty::Table(_) => TABLE_METHODS,
        Ty::Tensor { .. } => TENSOR_METHODS,
        _ => &[],
    }
}

/// Just the names of [`builtin_methods`].
pub fn builtin_method_names(ty: &Ty) -> Vec<&'static str> {
    builtin_methods(ty).iter().map(|(n, _)| *n).collect()
}
