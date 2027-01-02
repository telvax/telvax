//! Compiled vectorized kernels for numeric list combinators (RFC 0047 §4).
//!
//! The interpreter represents values as boxed `Value`s. Bulk numeric work (`std.iter.map`,
//! `flat_map`, `sum`) over compact `f64` buffers or Arrow-backed row views would otherwise pay
//! one closure call and several heap allocations per element. This module compiles a closure's HIR
//! body once into a Rust function that reads the compact buffers directly, producing new compact
//! `f64` vectors or `f64` row matrices with no per-element `Value` boxing. Anything outside the
//! compiled expression subset declines, so the ordinary interpreter path handles it unchanged.

use std::sync::Arc;

use arrow::array::{Array, ArrayRef};
use telvax_hir::hir::{self, BinOp, ExprKind, Lit, LocalId, Stmt, UnOp};
use telvax_hir::{Prim, Ty};

use crate::accum::pairwise_sum;
use crate::bytes::round_decimals;
use crate::value::{Value, VecStorage, VecStorageRef, VecVal};
use crate::{Interp, RuntimeError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum InputKind {
    Range,
    F64,
    F64Rows,
    I64,
    RowView,
    Boxed,
}

#[derive(Clone)]
#[allow(dead_code)]
pub(super) enum EnvVal {
    F(f64),
    I(i64),
    B(bool),
    F64(Vec<f64>),
    F64Rows { data: Vec<f64>, width: usize },
    I64(Vec<i64>),
    RowView(Arc<crate::value::TableVal>),
    Range { start: i64, end: i64 },
    Other(Value),
}

#[derive(Clone, Copy)]
pub(super) enum InputRef<'a> {
    Range { start: i64, end: i64 },
    F64(&'a [f64]),
    F64Rows { data: &'a [f64], width: usize },
    I64(&'a [i64]),
    RowView(&'a crate::value::TableVal),
    Boxed(&'a [Value]),
}

impl InputRef<'_> {
    fn kind(&self) -> InputKind {
        match self {
            Self::Range { .. } => InputKind::Range,
            Self::F64(_) => InputKind::F64,
            Self::F64Rows { .. } => InputKind::F64Rows,
            Self::I64(_) => InputKind::I64,
            Self::RowView(_) => InputKind::RowView,
            Self::Boxed(_) => InputKind::Boxed,
        }
    }

    #[allow(clippy::manual_checked_ops)]
    fn len(&self) -> usize {
        match self {
            Self::Range { start, end } => (*end - *start).max(0) as usize,
            Self::F64(xs) => xs.len(),
            Self::I64(xs) => xs.len(),
            Self::F64Rows { data, width } => {
                if *width == 0 {
                    0
                } else {
                    data.len() / *width
                }
            }
            Self::RowView(t) => t.rows(),
            Self::Boxed(xs) => xs.len(),
        }
    }
}

#[derive(Clone, Debug)]
pub(super) enum Scalar {
    F(f64),
    I(i64),
    B(bool),
    V(Value),
}

impl Scalar {
    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::F(x) => Some(*x),
            Self::I(i) => Some(*i as f64),
            _ => None,
        }
    }
    fn as_i64(&self) -> Option<i64> {
        match self {
            Self::I(i) => Some(*i),
            _ => None,
        }
    }
    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::B(b) => Some(*b),
            _ => None,
        }
    }
}

#[allow(dead_code)]
pub(super) struct Frame<'a> {
    input: InputRef<'a>,
    env: &'a [EnvVal],
    i: usize,
    j: usize,
}

pub(super) type ScalarCode = Box<dyn Fn(&Frame<'_>) -> Result<Scalar, String> + Send + Sync>;

#[derive(Clone)]
pub(super) enum Bind {
    Param,
    Env(usize),
    /// A captured expression (used when inlining small pure user functions).
    Code(Arc<ScalarCode>),
    /// The index of the current element of `std.iter.enumerate(row)`.
    #[allow(dead_code)]
    J,
    /// The `(index, value)` tuple from `std.iter.enumerate(row)`.
    Enumerated,
}

/// Arrow column downcast once when a compiled closure is built, so each row read is a direct
/// typed array access with no dynamic type check per element.
#[derive(Clone)]
enum CompiledCol {
    F64(Arc<arrow::array::Float64Array>),
    I64(Arc<arrow::array::Int64Array>),
    Bool(Arc<arrow::array::BooleanArray>),
}

fn compile_col(array: &ArrayRef) -> Option<CompiledCol> {
    use arrow::array::{BooleanArray, Float64Array, Int64Array};
    use arrow::datatypes::DataType;
    match array.data_type() {
        DataType::Float64 => Some(CompiledCol::F64(Arc::new(
            array.as_any().downcast_ref::<Float64Array>()?.clone(),
        ))),
        DataType::Int64 => Some(CompiledCol::I64(Arc::new(
            array.as_any().downcast_ref::<Int64Array>()?.clone(),
        ))),
        DataType::Boolean => Some(CompiledCol::Bool(Arc::new(
            array.as_any().downcast_ref::<BooleanArray>()?.clone(),
        ))),
        _ => None,
    }
}

/// Reads an Arrow cell without constructing a `StructVal` or a `Value` for the whole row.
fn read_col(array: &CompiledCol, row: usize) -> Result<Scalar, String> {
    use CompiledCol::{Bool, F64, I64};
    let len = match array {
        F64(a) => a.len(),
        I64(a) => a.len(),
        Bool(a) => a.len(),
    };
    if row >= len {
        return Err(format!(
            "index out of bounds: the length is {} but the index is {row}",
            len
        ));
    }
    match array {
        F64(a) => {
            if a.is_null(row) {
                return Err("null in a non-nullable Float column".to_string());
            }
            Ok(Scalar::F(a.value(row)))
        }
        I64(a) => {
            if a.is_null(row) {
                return Err("null in a non-nullable Int column".to_string());
            }
            Ok(Scalar::I(a.value(row)))
        }
        Bool(a) => {
            if a.is_null(row) {
                return Err("null in a non-nullable Bool column".to_string());
            }
            Ok(Scalar::B(a.value(row)))
        }
    }
}

struct Compiler<'a, 'b> {
    interp: &'b Interp,
    env: &'a [EnvVal],
    input_kind: InputKind,
    bindings: Vec<(LocalId, Bind)>,
}

impl Compiler<'_, '_> {
    fn binding(&self, id: LocalId) -> Option<Bind> {
        self.bindings
            .iter()
            .rev()
            .find(|(k, _)| *k == id)
            .map(|(_, b)| b.clone())
    }

    /// Compiles `e` when it is a numeric/bool expression over the captured environment and the
    /// current loop inputs. Returns `None` for anything outside that subset.
    fn compile(&self, e: &hir::Expr) -> Option<ScalarCode> {
        match &e.kind {
            ExprKind::Lit(lit) => {
                let s = match lit {
                    Lit::Int(n) => {
                        if matches!(&e.ty, Ty::Prim(p) if p.is_float()) {
                            Scalar::F(*n as f64)
                        } else {
                            Scalar::I(i64::try_from(*n).ok()?)
                        }
                    }
                    Lit::Float(x) => Scalar::F(*x),
                    Lit::Bool(b) => Scalar::B(*b),
                    Lit::Str(_) => return None,
                };
                Some(Box::new(move |_| Ok(s.clone())))
            }
            ExprKind::Local(id) => match self.binding(*id)? {
                Bind::J => Some(Box::new(|f| Ok(Scalar::I(f.j as i64)))),
                Bind::Enumerated => None,
                Bind::Code(code) => {
                    let code = code.clone();
                    Some(Box::new(move |f| code(f)))
                }
                Bind::Env(idx) => {
                    let v = &self.env[idx];
                    match v {
                        EnvVal::F(x) => {
                            let x = *x;
                            Some(Box::new(move |_| Ok(Scalar::F(x))))
                        }
                        EnvVal::I(i) => {
                            let i = *i;
                            Some(Box::new(move |_| Ok(Scalar::I(i))))
                        }
                        EnvVal::B(b) => {
                            let b = *b;
                            Some(Box::new(move |_| Ok(Scalar::B(b))))
                        }
                        _ => None,
                    }
                }
                Bind::Param => Some(Box::new(|f| match f.input {
                    InputRef::Range { start, .. } => Ok(Scalar::I(start + f.i as i64)),
                    InputRef::F64(xs) => Ok(Scalar::F(xs[f.i])),
                    InputRef::I64(xs) => Ok(Scalar::I(xs[f.i])),
                    InputRef::F64Rows { .. } | InputRef::RowView(_) => Ok(Scalar::I(f.i as i64)),
                    InputRef::Boxed(_) => Err("unsupported input for vectorized map".to_string()),
                })),
            },
            ExprKind::Unary { op, expr } => {
                let inner = self.compile(expr)?;
                Some(match op {
                    UnOp::Neg => Box::new(move |f| match inner(f)? {
                        Scalar::F(x) => Ok(Scalar::F(-x)),
                        Scalar::I(i) => i
                            .checked_neg()
                            .map(Scalar::I)
                            .ok_or_else(|| "integer overflow".to_string()),
                        _ => Err("cannot negate a non-number".to_string()),
                    }),
                    UnOp::Not => Box::new(move |f| match inner(f)? {
                        Scalar::B(b) => Ok(Scalar::B(!b)),
                        _ => Err("cannot negate a non-bool".to_string()),
                    }),
                    UnOp::BitNot => Box::new(move |f| match inner(f)? {
                        Scalar::I(i) => Ok(Scalar::I(!i)),
                        _ => Err("cannot complement a non-integer".to_string()),
                    }),
                })
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let left = self.compile(lhs)?;
                let right = self.compile(rhs)?;
                let float_result = matches!(&e.ty, Ty::Prim(p) if p.is_float());
                let op = *op;
                Some(Box::new(move |f| {
                    let a = left(f)?;
                    let b = right(f)?;
                    binop(op, a, b, float_result).map_err(str::to_string)
                }))
            }
            ExprKind::If {
                cond,
                then,
                otherwise,
            } => {
                let cond = self.compile(cond)?;
                let then = self.compile_block(then)?;
                let otherwise = match otherwise {
                    Some(o) => Some(self.compile(o)?),
                    None => None,
                };
                Some(Box::new(move |f| match cond(f)?.as_bool() {
                    Some(true) => then(f),
                    Some(false) => match &otherwise {
                        Some(o) => o(f),
                        None => Ok(Scalar::V(Value::Unit)),
                    },
                    None => Err("`if` condition is not bool".to_string()),
                }))
            }
            ExprKind::Block(b) => self.compile_block(b),
            ExprKind::Index { base, index } => {
                // `rows[i]` where `rows` is an Arrow-backed row view: do not materialise a
                // `StructVal`; `Field` below reads the column directly.
                if let ExprKind::Local(id) = &base.kind
                    && let Some(Bind::Env(idx)) = self.binding(*id)
                    && matches!(&self.env[idx], EnvVal::RowView(_))
                {
                    let idx_code = self.compile(index)?;
                    return Some(Box::new(move |f| {
                        let row = idx_code(f)?.as_i64().ok_or("row index must be an Int")?;
                        Ok(Scalar::I(row))
                    }));
                }
                // `env_vec[k]`: direct read from a captured numeric vector.
                if let ExprKind::Local(id) = &base.kind
                    && let Some(Bind::Env(idx)) = self.binding(*id)
                {
                    let idx_code = self.compile(index)?;
                    match &self.env[idx] {
                        EnvVal::F64(xs) => {
                            let xs = xs.clone();
                            return Some(Box::new(move |f| {
                                let k = idx_code(f)?.as_i64().ok_or("index must be an Int")?;
                                let k = usize::try_from(k).map_err(|_| "negative index")?;
                                xs.get(k)
                                    .map(|x| Scalar::F(*x))
                                    .ok_or_else(|| format!("index out of bounds: {k}"))
                            }));
                        }
                        EnvVal::I64(xs) => {
                            let xs = xs.clone();
                            return Some(Box::new(move |f| {
                                let k = idx_code(f)?.as_i64().ok_or("index must be an Int")?;
                                let k = usize::try_from(k).map_err(|_| "negative index")?;
                                xs.get(k)
                                    .map(|x| Scalar::I(*x))
                                    .ok_or_else(|| format!("index out of bounds: {k}"))
                            }));
                        }
                        EnvVal::Range { start, end } => {
                            let (start, end) = (*start, *end);
                            return Some(Box::new(move |f| {
                                let k = idx_code(f)?.as_i64().ok_or("index must be an Int")?;
                                let i = start.checked_add(k).ok_or("integer overflow")?;
                                if i < start || i >= end {
                                    return Err("index out of bounds".to_string());
                                }
                                Ok(Scalar::I(i))
                            }));
                        }
                        _ => {}
                    }
                }
                // `row[j]` for a `F64Rows` map input.
                if let ExprKind::Local(id) = &base.kind
                    && matches!(self.binding(*id), Some(Bind::Param))
                    && matches!(self.input_kind, InputKind::F64Rows)
                {
                    let idx_code = self.compile(index)?;
                    return Some(Box::new(move |f| {
                        let j = idx_code(f)?.as_i64().ok_or("index must be an Int")?;
                        let j = usize::try_from(j).map_err(|_| "negative index")?;
                        match f.input {
                            InputRef::F64Rows { data, width } => {
                                if j >= width {
                                    return Err(format!("index out of bounds: {j}"));
                                }
                                Ok(Scalar::F(data[f.i * width + j]))
                            }
                            _ => Err("expected a row matrix".to_string()),
                        }
                    }));
                }
                None
            }
            ExprKind::Field { base, name } => {
                // `e.0` / `e.1` on the `(index, value)` tuple from `std.iter.enumerate(row)`.
                if let ExprKind::Local(id) = &base.kind
                    && matches!(self.binding(*id), Some(Bind::Enumerated))
                    && matches!(self.input_kind, InputKind::F64Rows)
                {
                    return match name.as_str() {
                        "0" => Some(Box::new(|f| Ok(Scalar::I(f.j as i64)))),
                        "1" => Some(Box::new(|f| match f.input {
                            InputRef::F64Rows { data, width } => {
                                Ok(Scalar::F(data[f.i * width + f.j]))
                            }
                            _ => Err("expected a row matrix".to_string()),
                        })),
                        _ => None,
                    };
                }
                // `rows[i].field`: `rows` is an Arrow-backed row view (`List[Row]`).
                if let ExprKind::Index { base, index } = &base.kind
                    && let ExprKind::Local(id) = &base.kind
                    && let Some(Bind::Env(env_idx)) = self.binding(*id)
                {
                    let idx_code = self.compile(index)?;
                    let array = match &self.env[env_idx] {
                        EnvVal::RowView(t) => {
                            let idx = t.batch().ok()?.schema().index_of(name).ok()?;
                            compile_col(t.batch().ok()?.column(idx))?
                        }
                        _ => return None,
                    };
                    return Some(Box::new(move |f| {
                        let row = idx_code(f)?.as_i64().ok_or("row index must be an Int")?;
                        let row = usize::try_from(row).map_err(|_| "negative row index")?;
                        read_col(&array, row)
                    }));
                }
                // `e.field` on a struct literal in the body.
                if let ExprKind::StructLit { fields, .. } = &base.kind
                    && let Some((_, value)) = fields.iter().find(|(n, _)| n == name)
                {
                    return self.compile(value);
                }
                None
            }
            ExprKind::Call { callee, args } => {
                if let ExprKind::Fn(name) = &callee.kind {
                    let def = self.interp.fns.get(name)?;
                    if def.is_async || def.params.len() != args.len() {
                        return None;
                    }
                    // Inline a small pure function whose body is a single expression.
                    if def.body.stmts.is_empty()
                        && let Some(tail) = &def.body.tail
                    {
                        let codes = args
                            .iter()
                            .map(|a| self.compile(a).map(Arc::new))
                            .collect::<Option<Vec<_>>>()?;
                        let bindings = def
                            .params
                            .iter()
                            .zip(codes)
                            .map(|(p, code)| (p.id, Bind::Code(code)))
                            .collect();
                        let sub = Compiler {
                            interp: self.interp,
                            env: &[],
                            input_kind: self.input_kind,
                            bindings,
                        };
                        return sub.compile(tail);
                    }
                    // Inline an indicator `fn f(p): if p: return A; return B`.
                    if let Some((param_idx, yes, no)) = indicator_fn(def) {
                        let arg = self.compile(args.get(param_idx)?)?;
                        return Some(Box::new(move |f| match arg(f)?.as_bool() {
                            Some(true) => Ok(yes.clone()),
                            Some(false) => Ok(no.clone()),
                            None => Err("indicator needs a Bool".to_string()),
                        }));
                    }
                    return None;
                }
                let ExprKind::Extern(path) = &callee.kind else {
                    return None;
                };
                let path = path.joined();
                match path {
                    "std::math::to_float" | "std::math::to_int" => {
                        let [a] = args.as_slice() else { return None };
                        let a = self.compile(a)?;
                        let to_int = path.ends_with("to_int");
                        Some(Box::new(move |f| {
                            let v = a(f)?;
                            if to_int {
                                let i = match v {
                                    Scalar::I(i) => i,
                                    Scalar::F(x) if x.is_finite() => x as i64,
                                    _ => return Err("cannot turn value into an Int".to_string()),
                                };
                                Ok(Scalar::I(i))
                            } else {
                                Ok(Scalar::F(
                                    v.as_f64().ok_or("cannot turn value into a Float")?,
                                ))
                            }
                        }))
                    }
                    "std::math::round_to" => {
                        let [a, d] = args.as_slice() else { return None };
                        let a = self.compile(a)?;
                        let d = self.compile(d)?;
                        Some(Box::new(move |f| {
                            let x = a(f)?.as_f64().ok_or("round_to needs a Float")?;
                            let n = d(f)?.as_i64().ok_or("round_to needs an Int")?;
                            Ok(Scalar::F(round_decimals(x, n)))
                        }))
                    }
                    "std::math::exp" | "std::math::ln" | "std::math::sqrt" | "std::math::abs"
                    | "std::math::floor" | "std::math::ceil" => {
                        let [a] = args.as_slice() else { return None };
                        let a = self.compile(a)?;
                        let op = path.rsplit("::").next().unwrap().to_string();
                        Some(Box::new(move |f| {
                            let x = a(f)?.as_f64().ok_or("math function needs a Float")?;
                            let y = match op.as_str() {
                                "exp" => x.exp(),
                                "ln" => x.ln(),
                                "sqrt" => x.sqrt(),
                                "abs" => x.abs(),
                                "floor" => x.floor(),
                                "ceil" => x.ceil(),
                                _ => unreachable!(),
                            };
                            Ok(Scalar::F(y))
                        }))
                    }
                    "std::math::min" | "std::math::max" => {
                        let [a, b] = args.as_slice() else { return None };
                        let a = self.compile(a)?;
                        let b = self.compile(b)?;
                        let is_min = path.ends_with("min");
                        Some(Box::new(move |f| {
                            let x = a(f)?.as_f64().ok_or("min/max needs Floats")?;
                            let y = b(f)?.as_f64().ok_or("min/max needs Floats")?;
                            Ok(Scalar::F(if is_min { x.min(y) } else { x.max(y) }))
                        }))
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn compile_block(&self, b: &hir::Block) -> Option<ScalarCode> {
        if !b.stmts.is_empty() {
            return None;
        }
        match &b.tail {
            Some(t) => self.compile(t),
            None => Some(Box::new(|_| Ok(Scalar::V(Value::Unit)))),
        }
    }
}

/// Recognises `fn f(p): if p: return A; return B` where A and B are numeric or bool literals.
fn indicator_fn(def: &hir::FnDef) -> Option<(usize, Scalar, Scalar)> {
    let [
        Stmt::Expr(hir::Expr {
            kind:
                ExprKind::If {
                    cond,
                    then,
                    otherwise: None,
                },
            ..
        }),
    ] = def.body.stmts.as_slice()
    else {
        return None;
    };
    let ExprKind::Local(id) = &cond.kind else {
        return None;
    };
    let param_idx = def.params.iter().position(|p| p.id == *id)?;
    let yes = match then.stmts.as_slice() {
        [
            Stmt::Expr(hir::Expr {
                kind: ExprKind::Return(Some(v)),
                ..
            }),
        ] => literal_scalar(v)?,
        [] => literal_scalar(then.tail.as_ref()?)?,
        _ => return None,
    };
    let no = match def.body.tail.as_deref() {
        Some(hir::Expr {
            kind: ExprKind::Return(Some(v)),
            ..
        }) => literal_scalar(v)?,
        Some(v) => literal_scalar(v)?,
        None => match def.body.stmts.last() {
            Some(Stmt::Expr(hir::Expr {
                kind: ExprKind::Return(Some(v)),
                ..
            })) => literal_scalar(v)?,
            _ => return None,
        },
    };
    Some((param_idx, yes, no))
}

fn literal_scalar(e: &hir::Expr) -> Option<Scalar> {
    match &e.kind {
        ExprKind::Lit(Lit::Int(n)) => {
            if matches!(&e.ty, Ty::Prim(p) if p.is_float()) {
                Some(Scalar::F(*n as f64))
            } else {
                Some(Scalar::I(i64::try_from(*n).ok()?))
            }
        }
        ExprKind::Lit(Lit::Float(x)) => Some(Scalar::F(*x)),
        ExprKind::Lit(Lit::Bool(b)) => Some(Scalar::B(*b)),
        _ => None,
    }
}

fn float_binop(op: BinOp, x: f64, y: f64) -> Result<Scalar, &'static str> {
    Ok(match op {
        BinOp::Add => Scalar::F(x + y),
        BinOp::Sub => Scalar::F(x - y),
        BinOp::Mul => Scalar::F(x * y),
        BinOp::Div => Scalar::F(x / y),
        BinOp::Rem => Scalar::F(x % y),
        BinOp::Lt => Scalar::B(x < y),
        BinOp::LtEq => Scalar::B(x <= y),
        BinOp::Gt => Scalar::B(x > y),
        BinOp::GtEq => Scalar::B(x >= y),
        _ => return Err("invalid float operation"),
    })
}

fn binop(op: BinOp, a: Scalar, b: Scalar, float_result: bool) -> Result<Scalar, &'static str> {
    use BinOp::*;
    if matches!(op, And | Or) {
        let x = a.as_bool().ok_or("`and`/`or` needs Bool")?;
        let y = b.as_bool().ok_or("`and`/`or` needs Bool")?;
        return Ok(Scalar::B(if op == And { x && y } else { x || y }));
    }
    if matches!(op, Eq | NotEq) {
        let eq = match (&a, &b) {
            (Scalar::B(x), Scalar::B(y)) => x == y,
            (Scalar::I(x), Scalar::I(y)) => x == y,
            (Scalar::F(x), Scalar::F(y)) => x == y,
            (Scalar::I(x), Scalar::F(y)) => *x as f64 == *y,
            (Scalar::F(x), Scalar::I(y)) => *x == *y as f64,
            (Scalar::V(x), Scalar::V(y)) => x.equals(y),
            _ => return Err("cannot compare different types"),
        };
        return Ok(Scalar::B(if op == Eq { eq } else { !eq }));
    }
    match (&a, &b) {
        (Scalar::F(x), Scalar::F(y)) => float_binop(op, *x, *y),
        (Scalar::F(x), Scalar::I(y)) => float_binop(op, *x, *y as f64),
        (Scalar::I(x), Scalar::F(y)) => float_binop(op, *x as f64, *y),
        (Scalar::I(x), Scalar::I(y)) => {
            let (x, y) = (*x, *y);
            if float_result && matches!(op, Add | Sub | Mul | Div) {
                return float_binop(op, x as f64, y as f64);
            }
            Ok(match op {
                Add => Scalar::I(x.checked_add(y).ok_or("integer overflow")?),
                Sub => Scalar::I(x.checked_sub(y).ok_or("integer overflow")?),
                Mul => Scalar::I(x.checked_mul(y).ok_or("integer overflow")?),
                Div | Rem if y == 0 => return Err("division by zero"),
                Div => Scalar::I(x.checked_div(y).ok_or("integer overflow")?),
                Rem => Scalar::I(x.checked_rem(y).ok_or("integer overflow")?),
                BitAnd => Scalar::I(x & y),
                BitOr => Scalar::I(x | y),
                BitXor => Scalar::I(x ^ y),
                Shl | Shr => {
                    if !(0..64).contains(&y) {
                        return Err("a shift must be from 0 to 63 bits");
                    }
                    if op == Shl {
                        Scalar::I(x.checked_shl(y as u32).ok_or("integer overflow")?)
                    } else {
                        Scalar::I(x.checked_shr(y as u32).ok_or("integer overflow")?)
                    }
                }
                Lt => Scalar::B(x < y),
                LtEq => Scalar::B(x <= y),
                Gt => Scalar::B(x > y),
                GtEq => Scalar::B(x >= y),
                _ => return Err("invalid integer operation"),
            })
        }
        _ => Err("cannot apply operator to these types"),
    }
}

fn env_vals(closure: &crate::value::Closure) -> Vec<EnvVal> {
    closure
        .env
        .iter()
        .map(|(_, v)| match v {
            Value::Float(x) => EnvVal::F(*x),
            Value::Int(i) => EnvVal::I(*i),
            Value::Bool(b) => EnvVal::B(*b),
            Value::Vec(v) => v.with_storage(|s| match s {
                VecStorageRef::F64(xs) => EnvVal::F64(xs.to_vec()),
                VecStorageRef::F64Rows { data, width } => EnvVal::F64Rows {
                    data: data.to_vec(),
                    width,
                },
                VecStorageRef::I64(xs) => EnvVal::I64(xs.to_vec()),
                VecStorageRef::RowView(t) => EnvVal::RowView(t.clone()),
                VecStorageRef::I64Range { start, end } => EnvVal::Range { start, end },
                VecStorageRef::Boxed(xs) => {
                    // Small captured boxed numeric lists (`mu`, `sd`, ...) become compact
                    // environment buffers so indexed reads compile to direct slice accesses.
                    if xs.len() <= 4096 && xs.iter().all(|x| matches!(x, Value::Float(_))) {
                        EnvVal::F64(
                            xs.iter()
                                .map(|x| match x {
                                    Value::Float(f) => *f,
                                    _ => unreachable!(),
                                })
                                .collect(),
                        )
                    } else if xs.len() <= 4096 && xs.iter().all(|x| matches!(x, Value::Int(_))) {
                        EnvVal::I64(
                            xs.iter()
                                .map(|x| match x {
                                    Value::Int(i) => *i,
                                    _ => unreachable!(),
                                })
                                .collect(),
                        )
                    } else {
                        EnvVal::Other(Value::Vec(v.clone()))
                    }
                }
            }),
            other => EnvVal::Other(other.clone()),
        })
        .collect()
}

fn outer_bindings(closure: &crate::value::Closure) -> Vec<(LocalId, Bind)> {
    closure
        .env
        .iter()
        .enumerate()
        .map(|(i, (id, _))| (*id, Bind::Env(i)))
        .collect()
}

fn input_from_storage<'a>(s: VecStorageRef<'a>) -> InputRef<'a> {
    match s {
        VecStorageRef::Boxed(xs) => InputRef::Boxed(xs),
        VecStorageRef::F64(xs) => InputRef::F64(xs),
        VecStorageRef::F64Rows { data, width } => InputRef::F64Rows { data, width },
        VecStorageRef::I64(xs) => InputRef::I64(xs),
        VecStorageRef::RowView(t) => InputRef::RowView(t),
        VecStorageRef::I64Range { start, end } => InputRef::Range { start, end },
    }
}

fn to_err(e: String) -> RuntimeError {
    RuntimeError::new(format!("vectorized std.iter: {e}"))
}

fn scalar_f64(s: Scalar) -> Result<f64, String> {
    s.as_f64()
        .ok_or_else(|| "numeric vector kernel needs Float".to_string())
}

#[allow(clippy::collapsible_if)]
fn execute_map(
    interp: &Interp,
    c: &crate::value::Closure,
    env: &[EnvVal],
    input_ref: InputRef<'_>,
) -> Option<Result<Value, RuntimeError>> {
    // Boxed lists are handled by the ordinary interpreter path.
    if matches!(input_ref, InputRef::Boxed(_)) {
        return None;
    }
    let param = c.params[0];
    let n = input_ref.len();
    let kind = input_ref.kind();

    // `std.iter.map(xtr, row => std.iter.map(std.iter.enumerate(row), e => expr))`: a row-wise
    // transform over a compact f64 row matrix, e.g. standardization of a train/test split.
    if let ExprKind::Call {
        callee,
        args: outer_args,
    } = &c.body.kind
        && let ExprKind::Extern(path) = &callee.kind
        && path.joined() == "std::iter::map"
        && let [inner_iter, inner_fn] = outer_args.as_slice()
        && let ExprKind::Call {
            callee: enum_callee,
            args: enum_args,
        } = &inner_iter.kind
        && let ExprKind::Extern(ep) = &enum_callee.kind
        && ep.joined() == "std::iter::enumerate"
        && let [
            hir::Expr {
                kind: ExprKind::Local(id),
                ..
            },
        ] = enum_args.as_slice()
        && *id == param
        && let ExprKind::Closure {
            params: inner_params,
            body: inner_body,
        } = &inner_fn.kind
        && inner_params.len() == 1
        && matches!(kind, InputKind::F64Rows)
    {
        let mut f64_bindings = outer_bindings(c);
        f64_bindings.push((inner_params[0].id, Bind::Enumerated));
        // Canonical `(e.1 - mu[e.0]) / sd[e.0]` standardization: direct slice loop over the
        // compact row matrix, with no bytecode dispatch per element.
        if let InputRef::F64Rows { data, width } = input_ref
            && width != 0
            && data.len() == n * width
            && let Some((mu, sd)) = row_standardize_stats(inner_body, env, &f64_bindings)
            && mu.len() >= width
            && sd.len() >= width
        {
            let mut out = Vec::with_capacity(n * width);
            for row in data.chunks_exact(width) {
                for j in 0..width {
                    out.push((row[j] - mu[j]) / sd[j]);
                }
            }
            return Some(Ok(Value::f64_rows(out, width)));
        }
        // Bytecode-compiled f64 expression: one tight Rust loop over the row matrix.
        if let Some(prog) = super::f64_expr::compile_f64(inner_body, env, f64_bindings) {
            let InputRef::F64Rows { data, width } = input_ref else {
                unreachable!()
            };
            let mut out = Vec::with_capacity(n * width);
            for i in 0..n {
                let base = i * width;
                for j in 0..width {
                    match prog.eval(data[base + j], j) {
                        Ok(y) => out.push(y),
                        Err(e) => return Some(Err(to_err(e.to_string()))),
                    }
                }
            }
            return Some(Ok(Value::f64_rows(out, width)));
        }
        let mut bindings = outer_bindings(c);
        bindings.push((inner_params[0].id, Bind::Enumerated));
        let compiler = Compiler {
            interp,
            env,
            input_kind: kind,
            bindings,
        };
        if let Some(code) = compiler.compile(inner_body) {
            let InputRef::F64Rows { width, .. } = input_ref else {
                unreachable!()
            };
            let mut out = Vec::with_capacity(n * width);
            let mut frame = Frame {
                input: input_ref,
                env,
                i: 0,
                j: 0,
            };
            for i in 0..n {
                frame.i = i;
                for j in 0..width {
                    frame.j = j;
                    match code(&frame).and_then(scalar_f64) {
                        Ok(x) => out.push(x),
                        Err(e) => return Some(Err(to_err(e))),
                    }
                }
            }
            return Some(Ok(Value::f64_rows(out, width)));
        }
    }

    let mut bindings = outer_bindings(c);
    bindings.push((param, Bind::Param));
    let compiler = Compiler {
        interp,
        env,
        input_kind: kind,
        bindings,
    };

    // `i => [rows[i].a, rows[i].b, ...]` over `range(0, n)` and an Arrow-backed row view:
    // read the typed column buffers directly into a compact row matrix.
    if let InputRef::Range { start, .. } = input_ref
        && let ExprKind::Array(items) = &c.body.kind
        && !items.is_empty()
        && let Some(cols) = items
            .iter()
            .map(|e| row_view_field_buf(e, param, env, &outer_bindings(c)))
            .collect::<Option<Vec<_>>>()
    {
        // Downcast each null-free Arrow column to a slice once, before the row loop.
        #[allow(clippy::collapsible_if)]
        enum ColData<'a> {
            F64(&'a [f64]),
            I64(&'a [i64]),
            Nullable(&'a FastCol),
            Bool,
        }
        let col_data: Vec<ColData<'_>> = cols
            .iter()
            .map(|c| match &c.compiled {
                CompiledCol::F64(a) if !c.nulls => ColData::F64(a.values()),
                CompiledCol::I64(a) if !c.nulls => ColData::I64(a.values()),
                CompiledCol::Bool(_) if !c.nulls => ColData::Bool,
                _ => ColData::Nullable(c),
            })
            .collect();
        let width = cols.len();
        let len = cols[0].len;
        let mut out = Vec::with_capacity(n * width);
        for i in 0..n {
            let Some(row_i) = start.checked_add(i as i64) else {
                return Some(Err(to_err("integer overflow".to_string())));
            };
            let Ok(row) = usize::try_from(row_i) else {
                return Some(Err(to_err("negative row index".to_string())));
            };
            if row >= len {
                return Some(Err(to_err(format!(
                    "index out of bounds: the length is {len} but the index is {row}"
                ))));
            }
            for col in &col_data {
                match col {
                    ColData::F64(a) => out.push(a[row]),
                    ColData::I64(a) => out.push(a[row] as f64),
                    ColData::Bool => {
                        return Some(Err(to_err("numeric vector kernel needs Float".to_string())));
                    }
                    ColData::Nullable(c) => match read_col(&c.compiled, row).and_then(scalar_f64) {
                        Ok(value) => out.push(value),
                        Err(e) => return Some(Err(to_err(e))),
                    },
                }
            }
        }
        return Some(Ok(Value::f64_rows(out, width)));
    }

    // `row => [expr_1, ..., expr_k]` over any input: build a compact f64 row matrix.
    if let ExprKind::Array(items) = &c.body.kind
        && !items.is_empty()
    {
        let codes = items
            .iter()
            .map(|e| compiler.compile(e))
            .collect::<Option<Vec<_>>>()?;
        let width = codes.len();
        let mut out = Vec::with_capacity(n * width);
        let mut frame = Frame {
            input: input_ref,
            env,
            i: 0,
            j: 0,
        };
        for i in 0..n {
            frame.i = i;
            for code in &codes {
                match code(&frame).and_then(scalar_f64) {
                    Ok(x) => out.push(x),
                    Err(e) => return Some(Err(to_err(e))),
                }
            }
        }
        return Some(Ok(Value::f64_rows(out, width)));
    }

    // `row => row[j]` over a compact row matrix: column extraction.
    if let ExprKind::Index { base, index } = &c.body.kind
        && let ExprKind::Local(id) = &base.kind
        && *id == param
        && matches!(kind, InputKind::F64Rows)
    {
        if let (Some(j_code), InputRef::F64Rows { data, width }) =
            (compiler.compile(index), input_ref)
        {
            let frame = Frame {
                input: input_ref,
                env,
                i: 0,
                j: 0,
            };
            match j_code(&frame).and_then(|s| {
                s.as_i64()
                    .ok_or_else(|| "column index must be an Int".to_string())
            }) {
                Ok(j) if j >= 0 && (j as usize) < width => {
                    let j = j as usize;
                    let mut col = Vec::with_capacity(n);
                    for i in 0..n {
                        col.push(data[i * width + j]);
                    }
                    return Some(Ok(Value::f64_vec(col)));
                }
                Ok(j) => return Some(Err(to_err(format!("index out of bounds: {j}")))),
                Err(e) => return Some(Err(to_err(e))),
            }
        }
    }

    // Bytecode-compiled f64 expression over a compact numeric vector.
    if matches!(&c.body.ty, Ty::Prim(Prim::F64))
        && matches!(
            input_ref,
            InputRef::F64(_) | InputRef::I64(_) | InputRef::Range { .. }
        )
        && let Some(prog) = super::f64_expr::compile_f64(&c.body, env, {
            let mut b = outer_bindings(c);
            b.push((param, Bind::Param));
            b
        })
    {
        if let InputRef::F64(xs) = input_ref
            && let Some(res) = prog.eval_round_to(xs)
        {
            return Some(res.map(Value::f64_vec).map_err(|e| to_err(e.to_string())));
        }
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let x = match input_ref {
                InputRef::F64(xs) => xs[i],
                InputRef::I64(xs) => xs[i] as f64,
                InputRef::Range { start, .. } => (start + i as i64) as f64,
                _ => unreachable!(),
            };
            match prog.eval(x, 0) {
                Ok(y) => out.push(y),
                Err(e) => return Some(Err(to_err(e.to_string()))),
            }
        }
        return Some(Ok(Value::f64_vec(out)));
    }

    // A scalar numeric expression over the map input.
    if let Some(code) = compiler.compile(&c.body) {
        let mut frame = Frame {
            input: input_ref,
            env,
            i: 0,
            j: 0,
        };
        if matches!(&c.body.ty, Ty::Prim(p) if p.is_int()) {
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                frame.i = i;
                let v = match code(&frame) {
                    Ok(Scalar::I(i)) => i,
                    Ok(Scalar::B(b)) => i64::from(b),
                    Ok(_) => return Some(Err(to_err("expected an Int result".to_string()))),
                    Err(e) => return Some(Err(to_err(e))),
                };
                out.push(v);
            }
            return Some(Ok(Value::i64_vec(out)));
        }
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            frame.i = i;
            match code(&frame).and_then(scalar_f64) {
                Ok(x) => out.push(x),
                Err(e) => return Some(Err(to_err(e))),
            }
        }
        return Some(Ok(Value::f64_vec(out)));
    }

    None
}

/// Recognises `rows[i].field` where `rows` is a captured Arrow row view and `i` is the map
/// parameter, returning the typed column reader resolved once for the whole loop.
fn row_view_field_col(
    e: &hir::Expr,
    param: LocalId,
    env: &[EnvVal],
    bindings: &[(LocalId, Bind)],
) -> Option<CompiledCol> {
    let ExprKind::Field { base, name } = &e.kind else {
        return None;
    };
    let ExprKind::Index { base: rows, index } = &base.kind else {
        return None;
    };
    let ExprKind::Local(rows_id) = &rows.kind else {
        return None;
    };
    if local_id(index) != Some(param) {
        return None;
    }
    let Bind::Env(idx) = bindings.iter().rev().find(|(k, _)| *k == *rows_id)?.1 else {
        return None;
    };
    let EnvVal::RowView(t) = &env[idx] else {
        return None;
    };
    let col = t.batch().ok()?.schema().index_of(name).ok()?;
    compile_col(t.batch().ok()?.column(col))
}

fn local_id(e: &hir::Expr) -> Option<LocalId> {
    match &e.kind {
        ExprKind::Local(id) => Some(*id),
        _ => None,
    }
}

/// Recognises `(e.1 - mu[e.0]) / sd[e.0]` over `std.iter.enumerate(row)` and returns the
/// captured `mu` and `sd` numeric buffers.
fn row_standardize_stats<'a>(
    e: &hir::Expr,
    env: &'a [EnvVal],
    bindings: &[(LocalId, Bind)],
) -> Option<(&'a [f64], &'a [f64])> {
    let ExprKind::Binary {
        op: BinOp::Div,
        lhs,
        rhs,
    } = &e.kind
    else {
        return None;
    };
    let sd_id = stats_index_id(rhs)?;
    let ExprKind::Binary {
        op: BinOp::Sub,
        lhs: elem,
        rhs: mu_index,
    } = &lhs.kind
    else {
        return None;
    };
    let ExprKind::Field { name, .. } = &elem.kind else {
        return None;
    };
    if name != "1" {
        return None;
    }
    let mu_id = stats_index_id(mu_index)?;
    let buf = |id: LocalId| -> Option<&'a [f64]> {
        let Bind::Env(idx) = bindings.iter().rev().find(|(k, _)| *k == id)?.1 else {
            return None;
        };
        match &env[idx] {
            EnvVal::F64(xs) => Some(xs),
            EnvVal::F64Rows { data, .. } => Some(data),
            _ => None,
        }
    };
    Some((buf(mu_id)?, buf(sd_id)?))
}

/// `stats[e.0]`, returning the captured `stats` local id.
fn stats_index_id(e: &hir::Expr) -> Option<LocalId> {
    let ExprKind::Index { base, index } = &e.kind else {
        return None;
    };
    let ExprKind::Field { name, .. } = &index.kind else {
        return None;
    };
    if name != "0" {
        return None;
    }
    local_id(base)
}

/// A captured Arrow column plus its length and whether it has any nulls, so the common
/// null-free case needs no per-element null check or dynamic downcast.
struct FastCol {
    compiled: CompiledCol,
    len: usize,
    nulls: bool,
}

fn row_view_field_buf(
    e: &hir::Expr,
    param: LocalId,
    env: &[EnvVal],
    bindings: &[(LocalId, Bind)],
) -> Option<FastCol> {
    let compiled = row_view_field_col(e, param, env, bindings)?;
    let len = match &compiled {
        CompiledCol::F64(a) => a.len(),
        CompiledCol::I64(a) => a.len(),
        CompiledCol::Bool(a) => a.len(),
    };
    let nulls = match &compiled {
        CompiledCol::F64(a) => a.null_count() > 0,
        CompiledCol::I64(a) => a.null_count() > 0,
        CompiledCol::Bool(a) => a.null_count() > 0,
    };
    Some(FastCol {
        compiled,
        len,
        nulls,
    })
}

/// Compiles a closure body that maps each element of `items` to a compact numeric result.
///
/// Returns `None` when the closure is outside the vectorized subset.
#[allow(clippy::collapsible_if)]
pub fn try_map(
    interp: &Interp,
    items: &mut Value,
    f: &Value,
) -> Option<Result<Value, RuntimeError>> {
    let Value::Vec(v) = items else { return None };
    let Value::Closure(c) = f else { return None };
    if c.params.len() != 1 {
        return None;
    }
    // `x => std.math.round_to(x, k)` over a uniquely owned compact F64 vector: round in place
    // with no new 7 MB buffer, no page faults and no extra pass over the data.
    if VecVal::is_unique(v)
        && let Some(prog) =
            super::f64_expr::compile_f64(&c.body, &[], vec![(c.params[0], Bind::Param)])
        && let Some(scale) = prog.round_scale()
        && let mut guard = v.write()
    {
        if let VecStorage::F64(xs) = &mut *guard {
            for x in xs.iter_mut() {
                *x = crate::bytes::round_with_scale(*x, scale);
            }
            drop(guard);
            return Some(Ok(items.clone()));
        }
    }
    let env = env_vals(c);
    v.with_storage(|s| execute_map(interp, c, &env, input_from_storage(s)))
}

pub fn try_flat_map(
    interp: &Interp,
    items: &mut Value,
    f: &Value,
) -> Option<Result<Value, RuntimeError>> {
    let Value::Closure(c) = f else { return None };
    if c.params.len() != 1 {
        return None;
    }
    let param = c.params[0];
    // `flat_map(xs, r => r)` over a uniquely owned compact float vector is the identity:
    // move its buffer instead of cloning the whole column-major matrix.
    if let ExprKind::Local(id) = &c.body.kind
        && *id == param
    {
        match VecVal::take_f64_vec(std::mem::replace(items, Value::Unit)) {
            Ok(data) => return Some(Ok(Value::f64_vec(data))),
            Err(original) => *items = original,
        }
    }
    let Value::Vec(v) = items else { return None };
    let env = env_vals(c);
    v.with_storage(|s| {
        let input_ref = input_from_storage(s);
        if let InputRef::F64Rows { data, .. } = input_ref
            && let ExprKind::Local(id) = &c.body.kind
            && *id == param
        {
            return Some(Ok(Value::f64_vec(data.to_vec())));
        }
        if let ExprKind::Array(exprs) = &c.body.kind
            && !exprs.is_empty()
            && matches!(
                input_ref,
                InputRef::Range { .. } | InputRef::RowView(_) | InputRef::F64Rows { .. }
            )
        {
            let mut bindings = outer_bindings(c);
            bindings.push((param, Bind::Param));
            let compiler = Compiler {
                interp,
                env: &env,
                input_kind: input_ref.kind(),
                bindings,
            };
            let codes = exprs
                .iter()
                .map(|e| compiler.compile(e))
                .collect::<Option<Vec<_>>>()?;
            let n = input_ref.len();
            let mut out = Vec::with_capacity(n * codes.len());
            let mut frame = Frame {
                input: input_ref,
                env: &env,
                i: 0,
                j: 0,
            };
            for i in 0..n {
                frame.i = i;
                for code in &codes {
                    match code(&frame).and_then(scalar_f64) {
                        Ok(x) => out.push(x),
                        Err(e) => return Some(Err(to_err(e))),
                    }
                }
            }
            return Some(Ok(Value::f64_vec(out)));
        }
        None
    })
}

/// Direct pairwise-sum over a compact f64 list, matching the RFC 0047 §2 accumulation contract.
pub fn try_sum(items: &Value) -> Option<Result<Value, RuntimeError>> {
    let Value::Vec(v) = items else { return None };
    v.with_storage(|s| match s {
        VecStorageRef::F64(xs) => Some(Ok(Value::Float(pairwise_sum(xs)))),
        VecStorageRef::I64(xs) => {
            let mut total: i64 = 0;
            for x in xs {
                match total.checked_add(*x) {
                    Some(v) => total = v,
                    None => return Some(Err(RuntimeError::new("integer overflow in `sum`"))),
                }
            }
            Some(Ok(Value::Int(total)))
        }
        _ => None,
    })
}

pub fn try_from_floats(v: &Value) -> Option<Result<Vec<u8>, String>> {
    let Value::Vec(vec) = v else { return None };
    vec.with_storage(|s| match s {
        VecStorageRef::F64(xs) | VecStorageRef::F64Rows { data: xs, .. } => {
            let n = xs.len() * 8;
            let mut out: Vec<u8> = Vec::with_capacity(n);
            // On little-endian targets the in-memory IEEE-754 f64 layout is already the
            // required little-endian byte view, including -0.0, infinities and NaN bit patterns.
            // One bulk copy replaces a per-element `extend_from_slice` loop.
            if cfg!(target_endian = "little") {
                // SAFETY: `xs` is `&[f64]`, which has no padding bytes; all bit patterns are
                // initialised f64 values, so reinterpreting it as `&[u8]` is sound. `out` was
                // just allocated with capacity `n`, so writing `n` bytes is in bounds.
                unsafe {
                    let bytes = std::slice::from_raw_parts(xs.as_ptr().cast::<u8>(), n);
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr(), n);
                    out.set_len(n);
                }
            } else {
                for x in xs {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
            Some(Ok(out))
        }
        _ => None,
    })
}

pub fn try_to_f64_vec(v: &Value) -> Option<Vec<f64>> {
    let Value::Vec(vec) = v else { return None };
    vec.with_storage(|s| match s {
        VecStorageRef::F64(xs) | VecStorageRef::F64Rows { data: xs, .. } => Some(xs.to_vec()),
        VecStorageRef::I64(xs) => Some(xs.iter().map(|x| *x as f64).collect()),
        VecStorageRef::I64Range { start, end } => Some((start..end).map(|i| i as f64).collect()),
        _ => None,
    })
}

/// Native standardization over a compact `F64Rows` matrix, returning `(x', mu, sd)` as compact
/// `VecVal`s (RFC 0055 §1 and §3). Returns `None` when the input is not a compact row matrix,
/// so the tensor or interpreted path handles it unchanged.
pub fn try_standardize_rows(
    rows: &Value,
    mu: Option<&Value>,
    sd: Option<&Value>,
) -> Option<Result<Value, RuntimeError>> {
    #[allow(clippy::manual_checked_ops)]
    fn compact_f64(v: &Value) -> Option<Vec<f64>> {
        let Value::Vec(vec) = v else { return None };
        vec.with_storage(|s| match s {
            VecStorageRef::F64(xs) => Some(xs.to_vec()),
            VecStorageRef::Boxed(xs) if xs.iter().all(|x| matches!(x, Value::Float(_))) => Some(
                xs.iter()
                    .map(|x| match x {
                        Value::Float(f) => *f,
                        _ => unreachable!(),
                    })
                    .collect(),
            ),
            _ => None,
        })
    }
    let Value::Vec(v) = rows else { return None };
    v.with_storage(|s| {
        let VecStorageRef::F64Rows { data, width } = s else {
            return None;
        };
        let n = data.len().checked_div(width).unwrap_or(0);
        let (mu, sd) = match (mu, sd) {
            (Some(m), Some(d)) => {
                let (Some(m), Some(d)) = (compact_f64(m), compact_f64(d)) else {
                    return None;
                };
                (m, d)
            }
            (m, d) => {
                let computed = match crate::native_stats::column_stats(data, n, width) {
                    Ok(v) => v,
                    Err(e) => return Some(Err(RuntimeError::new(e))),
                };
                let mu = match m {
                    Some(m) => match compact_f64(m) {
                        Some(xs) => xs,
                        None => return None,
                    },
                    None => computed.0,
                };
                let sd = match d {
                    Some(d) => match compact_f64(d) {
                        Some(xs) => xs,
                        None => return None,
                    },
                    None => computed.1,
                };
                (mu, sd)
            }
        };
        let out = match crate::native_stats::apply_stats(data, n, width, &mu, &sd) {
            Ok(v) => v,
            Err(e) => return Some(Err(RuntimeError::new(e))),
        };
        Some(Ok(Value::Tuple(Arc::new(vec![
            Value::f64_rows(out, width),
            Value::f64_vec(mu),
            Value::f64_vec(sd),
        ]))))
    })
}
