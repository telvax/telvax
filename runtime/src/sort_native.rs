//! Native comparator fast paths for `std.iter.sort_by` and `std.iter.sort_by_key`.
//!
//! A simple closure body is compiled once into a `KeyExpr` that reads fields and does scalar
//! arithmetic directly on `Value`s. Sorting then evaluates each key once per item in native Rust
//! and compares with `value_cmp`, with no interpreter callback per comparison. Anything outside
//! the grammar returns `None` and the caller uses the ordinary interpreted path.

use telvax_hir::hir::{BinOp, ExprKind, Lit, LocalId, UnOp};

use crate::interp::RuntimeError;
use crate::value::Value;

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum KeyLit {
    Int(i64),
    Float(f64),
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum KeyExpr {
    Item,
    Field(Box<KeyExpr>, String),
    Neg(Box<KeyExpr>),
    Bin(BinOp, Box<KeyExpr>, Box<KeyExpr>),
    Lit(KeyLit),
    Cast(Box<KeyExpr>, bool), // (expr, to_int)
}

pub(crate) struct KeyPlan {
    pub expr: KeyExpr,
}

pub(crate) struct ComparatorPlan {
    pub key: KeyExpr,
    pub ascending: bool,
}

fn compile(e: &telvax_hir::hir::Expr, param: LocalId) -> Option<KeyExpr> {
    match &e.kind {
        ExprKind::Local(id) if *id == param => Some(KeyExpr::Item),
        ExprKind::Field { base, name } => Some(KeyExpr::Field(
            Box::new(compile(base, param)?),
            name.clone(),
        )),
        ExprKind::Unary {
            op: UnOp::Neg,
            expr,
        } => Some(KeyExpr::Neg(Box::new(compile(expr, param)?))),
        ExprKind::Lit(Lit::Int(n)) => i64::try_from(*n).ok().map(KeyLit::Int).map(KeyExpr::Lit),
        ExprKind::Lit(Lit::Float(x)) => Some(KeyExpr::Lit(KeyLit::Float(*x))),
        ExprKind::Binary { op, lhs, rhs }
            if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div) =>
        {
            Some(KeyExpr::Bin(
                *op,
                Box::new(compile(lhs, param)?),
                Box::new(compile(rhs, param)?),
            ))
        }
        ExprKind::Call { callee, args }
            if args.len() == 1
                && let ExprKind::Extern(path) = &callee.kind =>
        {
            let joined = path.joined();
            match joined {
                "std::math::to_int" => {
                    Some(KeyExpr::Cast(Box::new(compile(&args[0], param)?), true))
                }
                "std::math::to_float" => {
                    Some(KeyExpr::Cast(Box::new(compile(&args[0], param)?), false))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn params_of(f: &Value, count: usize) -> Option<Vec<LocalId>> {
    let Value::Closure(c) = f else {
        return None;
    };
    if c.params.len() != count {
        return None;
    }
    Some(c.params.iter().copied().collect())
}

/// Compile a one-argument key closure.
pub(crate) fn key_plan(f: &Value) -> Option<KeyPlan> {
    let Value::Closure(c) = f else {
        return None;
    };
    let param = *params_of(f, 1)?.first()?;
    let expr = compile(&c.body, param)?;
    Some(KeyPlan { expr })
}

/// Compile a two-argument boolean comparator such as `(a, b) => a.p < b.p`.
pub(crate) fn comparator_plan(f: &Value) -> Option<ComparatorPlan> {
    let Value::Closure(c) = f else {
        return None;
    };
    let params = params_of(f, 2)?;
    let (left, right) = (params[0], params[1]);
    let ExprKind::Binary { op, lhs, rhs } = &c.body.kind else {
        return None;
    };
    let (ascending, l, r) = match op {
        BinOp::Lt | BinOp::LtEq => (true, lhs.as_ref(), rhs.as_ref()),
        BinOp::Gt | BinOp::GtEq => (false, lhs.as_ref(), rhs.as_ref()),
        _ => return None,
    };
    // `(a, b) => a.p < b.p` or `(a, b) => b.p < a.p` (descending with flipped operands).
    // Both sides must extract the same key expression from their respective parameter.
    if let (Some(lhs_expr), Some(rhs_expr)) = (compile(l, left), compile(r, right))
        && lhs_expr == rhs_expr
    {
        return Some(ComparatorPlan {
            key: lhs_expr,
            ascending,
        });
    }
    if let (Some(lhs_expr), Some(rhs_expr)) = (compile(l, right), compile(r, left))
        && lhs_expr == rhs_expr
    {
        return Some(ComparatorPlan {
            key: lhs_expr,
            ascending: !ascending,
        });
    }
    None
}

pub(crate) fn eval_key(expr: &KeyExpr, item: &Value) -> Result<Value, RuntimeError> {
    fn field(base: &Value, name: &str) -> Result<Value, RuntimeError> {
        match base {
            Value::Struct(s) => s
                .fields
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, v)| v.clone())
                .ok_or_else(|| RuntimeError::new(format!("struct has no field `{name}`"))),
            Value::Tuple(items) => name
                .parse::<usize>()
                .ok()
                .and_then(|i| items.get(i).cloned())
                .ok_or_else(|| RuntimeError::new(format!("tuple has no part `{name}`"))),
            other => Err(RuntimeError::new(format!(
                "{} has no field `{name}`",
                other.type_name()
            ))),
        }
    }
    fn num(v: &Value) -> Result<f64, RuntimeError> {
        match v {
            Value::Int(i) => Ok(*i as f64),
            Value::Float(x) => Ok(*x),
            other => Err(RuntimeError::new(format!(
                "expected a number, found {}",
                other.type_name()
            ))),
        }
    }
    Ok(match expr {
        KeyExpr::Item => item.clone(),
        KeyExpr::Field(base, name) => field(&eval_key(base, item)?, name)?,
        KeyExpr::Neg(inner) => match eval_key(inner, item)? {
            Value::Int(i) => Value::Int(
                i.checked_neg()
                    .ok_or_else(|| RuntimeError::new("integer overflow"))?,
            ),
            Value::Float(x) => Value::Float(-x),
            other => {
                return Err(RuntimeError::new(format!(
                    "cannot negate {}",
                    other.type_name()
                )));
            }
        },
        KeyExpr::Bin(op, l, r) => {
            let (a, b) = (eval_key(l, item)?, eval_key(r, item)?);
            match (&a, &b) {
                (Value::Int(x), Value::Int(y)) => {
                    let v = match op {
                        BinOp::Add => x.checked_add(*y),
                        BinOp::Sub => x.checked_sub(*y),
                        BinOp::Mul => x.checked_mul(*y),
                        BinOp::Div => x.checked_div(*y),
                        _ => None,
                    }
                    .ok_or_else(|| RuntimeError::new("integer arithmetic error"))?;
                    Value::Int(v)
                }
                _ => {
                    let (x, y) = (num(&a)?, num(&b)?);
                    if *op == BinOp::Div && y == 0.0 {
                        return Err(RuntimeError::new("division by zero"));
                    }
                    Value::Float(match op {
                        BinOp::Add => x + y,
                        BinOp::Sub => x - y,
                        BinOp::Mul => x * y,
                        _ => x / y,
                    })
                }
            }
        }
        KeyExpr::Lit(v) => match v {
            KeyLit::Int(i) => Value::Int(*i),
            KeyLit::Float(x) => Value::Float(*x),
        },
        KeyExpr::Cast(inner, to_int) => {
            let v = eval_key(inner, item)?;
            if *to_int {
                Value::Int(match v {
                    Value::Int(i) => i,
                    Value::Float(x) if x.is_finite() => x as i64,
                    other => {
                        return Err(RuntimeError::new(format!(
                            "cannot turn {other} into an Int"
                        )));
                    }
                })
            } else {
                Value::Float(match v {
                    Value::Int(i) => i as f64,
                    Value::Float(x) => x,
                    other => {
                        return Err(RuntimeError::new(format!(
                            "cannot turn {other} into a Float"
                        )));
                    }
                })
            }
        }
    })
}
