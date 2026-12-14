//! Result schemas of the typed table reshaping methods: `join`, `pivot` and `melt`.
//!
//! Every name that shapes the result is a text written in place in the program, so the checker
//! can write down the row type before the program runs. The runtime calls the same functions to
//! learn the result's column names and where each of them comes from: there is one set of rules
//! for the type and for the data.

use crate::ty::{Prim, Ty};

/// The join that is written: which side keeps its rows even when there is no match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinKind {
    Inner,
    Left,
    Right,
}

impl JoinKind {
    /// The name of the std function, for diagnostics.
    pub fn name(self) -> &'static str {
        match self {
            JoinKind::Inner => "inner_join",
            JoinKind::Left => "left_join",
            JoinKind::Right => "right_join",
        }
    }
}

/// Which input of a join an output column is taken from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
}

/// The columns of a join result and, one for one, the input column each of them is taken from.
#[derive(Debug, Clone)]
pub struct JoinPlan {
    pub fields: Vec<(String, Ty)>,
    pub sources: Vec<(Side, String)>,
}

/// A column of `fields`, or a diagnostic that names the operation and lists the columns.
fn field<'a>(fields: &'a [(String, Ty)], name: &str, op: &str) -> Result<&'a Ty, String> {
    fields
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, ty)| ty)
        .ok_or_else(|| {
            let names: Vec<&str> = fields.iter().map(|(n, _)| n.as_str()).collect();
            format!(
                "`{op}` has no column `{name}`; the columns are {}",
                names.join(", ")
            )
        })
}

/// The type under any `?`, so a nullable column can be matched with a required one.
fn inner(ty: &Ty) -> &Ty {
    match ty {
        Ty::Option(inner) => inner,
        other => other,
    }
}

fn prim(ty: &Ty) -> Option<Prim> {
    match inner(ty) {
        Ty::Prim(p) => Some(*p),
        _ => None,
    }
}

fn optional(ty: &Ty) -> Ty {
    match ty {
        Ty::Option(_) => ty.clone(),
        other => Ty::Option(Box::new(other.clone())),
    }
}

/// Field names of an inline row type are identifiers; a generated name has to be one too.
fn check_name(name: &str, op: &str) -> Result<(), String> {
    let ident = !name.is_empty()
        && name.chars().all(|c| c.is_alphanumeric() || c == '_')
        && !name.starts_with(|c: char| c.is_ascii_digit());
    if ident {
        Ok(())
    } else {
        Err(format!(
            "`{op}` would make a column named `{name}`; write a name of letters, digits and `_`, not starting with a digit"
        ))
    }
}

fn push(fields: &mut Vec<(String, Ty)>, name: String, ty: Ty, op: &str) -> Result<(), String> {
    check_name(&name, op)?;
    if fields.iter().any(|(n, _)| n == &name) {
        return Err(format!(
            "the result of `{op}` would have column `{name}` twice; rename it or pass a different suffix"
        ));
    }
    fields.push((name, ty));
    Ok(())
}

/// The result of `t.left_join(u, on: [...])` and its two forms with a suffix.
///
/// `keys` names a column of each table; the values have to be of the same primitive type. The
/// key is written once, from the side whose rows are kept (`t` for a left or inner join, `u` for
/// a right join); duplicate names on the other side need a suffix. Columns of the side that can
/// be unmatched become `T?`, including columns that were already optional.
pub fn join(
    kind: JoinKind,
    left: &[(String, Ty)],
    right: &[(String, Ty)],
    keys: &[String],
    suffix: Option<&str>,
) -> Result<JoinPlan, String> {
    let op = kind.name();
    if keys.is_empty() {
        return Err(format!(
            "`{op}` needs at least one key column written in a list"
        ));
    }
    let mut seen: Vec<&str> = Vec::new();
    for key in keys {
        if seen.contains(&key.as_str()) {
            return Err(format!("key column `{key}` is named twice in `{op}`"));
        }
        let a = field(left, key, op)?;
        let b = field(right, key, op)?;
        let (Some(a), Some(b)) = (prim(a), prim(b)) else {
            return Err(format!(
                "`{op}` needs primitive columns as keys, and `{key}` is not one in both tables"
            ));
        };
        if a != b {
            return Err(format!(
                "key column `{key}` is `{}` in the left table and `{}` in the right one",
                a.name(),
                b.name()
            ));
        }
        seen.push(key);
    }
    if let Some(s) = suffix
        && s.is_empty()
    {
        return Err(format!("the suffix of `{op}` cannot be empty"));
    }

    // The side that is kept first: `u` only for a right join.
    let (kept, kept_side, other, other_side) = match kind {
        JoinKind::Inner | JoinKind::Left => (left, Side::Left, right, Side::Right),
        JoinKind::Right => (right, Side::Right, left, Side::Left),
    };
    let mut fields = Vec::new();
    let mut sources = Vec::new();
    macro_rules! push_from {
        ($name:expr, $ty:expr, $side:expr) => {{
            let name = $name;
            push(&mut fields, name.to_string(), $ty, op)?;
            sources.push(($side, name.to_string()));
        }};
    }
    for (name, ty) in kept {
        push_from!(name, ty.clone(), kept_side);
    }
    for (name, ty) in other {
        if seen.contains(&name.as_str()) {
            continue;
        }
        let out = if fields.iter().any(|(n, _)| n == name) {
            let Some(s) = suffix else {
                return Err(format!(
                    "column `{name}` is in both tables; rename it first or pass a suffix, e.g. `{op}(u, on: [...], \"_right\")`"
                ));
            };
            format!("{name}{s}")
        } else {
            name.clone()
        };
        // An outer join can leave a row of the other side without a match.
        let ty = if kind == JoinKind::Inner {
            ty.clone()
        } else {
            optional(ty)
        };
        push_from!(&out, ty, other_side);
    }
    Ok(JoinPlan { fields, sources })
}

/// The result of `t.pivot(index, column, values, categories)`: one row per index value and one
/// `<category>_<value>` column per pair. Every such column is optional: an index value need not
/// have a row for every category.
pub fn pivot(
    fields: &[(String, Ty)],
    index: &str,
    category: &str,
    values: &[String],
    categories: &[String],
) -> Result<Vec<(String, Ty)>, String> {
    if values.is_empty() || categories.is_empty() {
        return Err("`pivot` needs at least one value column and one category".into());
    }
    let index_ty = field(fields, index, "pivot")?;
    if prim(index_ty).is_none() {
        return Err(format!(
            "`pivot` needs a primitive index column, and `{index}` is not one"
        ));
    }
    let cat_ty = field(fields, category, "pivot")?;
    if prim(cat_ty) != Some(Prim::Str) {
        return Err(format!(
            "`pivot` needs a `Text` column of categories, and `{category}` is `{cat_ty}`"
        ));
    }
    let mut seen: Vec<&str> = Vec::new();
    for c in categories {
        if seen.contains(&c.as_str()) {
            return Err(format!("category `{c}` is named twice in `pivot`"));
        }
        seen.push(c);
    }
    let mut seen: Vec<&str> = Vec::new();
    for v in values {
        if seen.contains(&v.as_str()) {
            return Err(format!("value column `{v}` is named twice in `pivot`"));
        }
        seen.push(v);
    }
    let mut out = Vec::new();
    push(&mut out, index.to_string(), index_ty.clone(), "pivot")?;
    for c in categories {
        for v in values {
            let ty = field(fields, v, "pivot")?;
            let Some(p) = prim(ty) else {
                return Err(format!(
                    "`pivot` needs primitive value columns, and `{v}` is not one"
                ));
            };
            push(
                &mut out,
                format!("{c}_{v}"),
                Ty::Option(Box::new(Ty::Prim(p))),
                "pivot",
            )?;
        }
    }
    Ok(out)
}

/// The result of `t.melt(ids, values, variable, value_name)`: one row per input row and value
/// column. The value columns must hold the same primitive type; the result is `T?` when any of
/// them can be empty.
pub fn melt(
    fields: &[(String, Ty)],
    ids: &[String],
    values: &[String],
    variable: &str,
    value_name: &str,
) -> Result<Vec<(String, Ty)>, String> {
    if values.is_empty() {
        return Err("`melt` needs at least one value column".into());
    }
    let mut out = Vec::new();
    let mut seen_ids: Vec<&str> = Vec::new();
    for id in ids {
        if seen_ids.contains(&id.as_str()) {
            return Err(format!("id column `{id}` is named twice in `melt`"));
        }
        seen_ids.push(id);
        let ty = field(fields, id, "melt")?;
        push(&mut out, id.clone(), ty.clone(), "melt")?;
    }
    push(&mut out, variable.to_string(), Ty::str(), "melt")?;

    let mut seen_values: Vec<&str> = Vec::new();
    let mut element: Option<Prim> = None;
    let mut nullable = false;
    for v in values {
        if seen_values.contains(&v.as_str()) {
            return Err(format!("value column `{v}` is named twice in `melt`"));
        }
        seen_values.push(v);
        let ty = field(fields, v, "melt")?;
        let Some(p) = prim(ty) else {
            return Err(format!(
                "`melt` needs primitive value columns, and `{v}` is not one"
            ));
        };
        match element {
            None => element = Some(p),
            Some(q) if q == p => {}
            Some(q) => {
                return Err(format!(
                    "`melt` needs one type in all value columns, found `{}` and `{}`",
                    q.name(),
                    p.name()
                ));
            }
        }
        nullable |= matches!(ty, Ty::Option(_));
    }
    let ty = Ty::Prim(element.expect("at least one value column"));
    let ty = if nullable {
        Ty::Option(Box::new(ty))
    } else {
        ty
    };
    push(&mut out, value_name.to_string(), ty, "melt")?;
    Ok(out)
}
