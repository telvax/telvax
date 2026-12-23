//! Bytecode-compiled `f64` scalar expressions for vectorized numeric kernels (RFC 0047 §4).
//!
//! A closure body such as `e => (e.1 - mu[e.0]) / sd[e.0]` or `x => std.math.round_to(x, 9)` is
//! compiled once into a short instruction sequence executed by a native Rust loop over compact
//! `f64` buffers, with no per-element `Value` boxing, no closure-tree dispatch and no `Result`
//! plumbing. Constant arguments (like the number of decimals in `round_to`) are folded once.

use std::sync::Arc;

use telvax_hir::Ty;
use telvax_hir::hir::{self, ExprKind, Lit, LocalId, UnOp};

use crate::value::{Value, VecStorageRef};

use super::vec_kernel::{Bind, EnvVal};

#[derive(Clone, Debug)]
enum Inst {
    Const(f64),
    /// The element at `(row i, column j)` of a compact row matrix (`e.1`).
    Elem,
    /// The column index `j` of a row-wise `enumerate` (`e.0`), as `f64`.
    J,
    /// Pop an index and push `env[idx][index]` from a captured numeric vector.
    IndexEnv(usize),
    /// Pop an index and push `env[idx].start + index` as `f64`.
    IndexRange(usize),
    /// Pop a value and push it rounded to a compile-time-constant decimal count.
    RoundTo(Option<f64>),
    Neg,
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Exp,
    Ln,
    Sqrt,
    Abs,
    Floor,
    Ceil,
    Min,
    Max,
}

#[derive(Clone, Debug)]
pub(crate) struct F64Program {
    insts: Vec<Inst>,
    env: Vec<F64Env>,
}

#[derive(Clone, Debug)]
enum F64Env {
    Vec(Vec<f64>),
    Range { start: i64, end: i64 },
}

impl F64Program {
    /// The constant scale for the common `x => std.math.round_to(x, k)` expression (k in 0..=15).
    pub(crate) fn round_scale(&self) -> Option<f64> {
        match self.insts.as_slice() {
            [Inst::Elem, Inst::RoundTo(Some(scale))] => Some(*scale),
            _ => None,
        }
    }

    /// A direct Rust loop for the common `x => std.math.round_to(x, k)` expression, avoiding
    /// per-element bytecode dispatch over ~900k values.
    pub(crate) fn eval_round_to(&self, xs: &[f64]) -> Option<Result<Vec<f64>, &'static str>> {
        let scale = self.round_scale()?;
        let mut out = Vec::with_capacity(xs.len());
        for &x in xs {
            let scaled = x * scale;
            let y = if !x.is_finite() || !scaled.is_finite() {
                x
            } else {
                let rounded = scaled.round_ties_even() / scale;
                if rounded == 0.0 && x.is_sign_negative() {
                    -0.0
                } else {
                    rounded
                }
            };
            out.push(y);
        }
        Some(Ok(out))
    }

    /// Evaluates the compiled expression for one element, using a fixed stack (no heap allocation).
    #[inline]
    pub(crate) fn eval(&self, elem: f64, j: usize) -> Result<f64, &'static str> {
        let mut st = [0.0f64; 16];
        let mut sp = 0usize;
        for inst in &self.insts {
            match inst {
                Inst::Const(x) => {
                    st[sp] = *x;
                    sp += 1;
                }
                Inst::Elem => {
                    st[sp] = elem;
                    sp += 1;
                }
                Inst::J => {
                    st[sp] = j as f64;
                    sp += 1;
                }
                Inst::IndexEnv(idx) => {
                    let k = st[sp - 1] as usize;
                    let F64Env::Vec(xs) = &self.env[*idx] else {
                        unreachable!()
                    };
                    st[sp - 1] = *xs.get(k).ok_or("index out of bounds")?;
                }
                Inst::IndexRange(idx) => {
                    let k = st[sp - 1] as usize;
                    let F64Env::Range { start, end } = &self.env[*idx] else {
                        unreachable!()
                    };
                    let v = start.checked_add(k as i64).ok_or("integer overflow")?;
                    if v < *start || v >= *end {
                        return Err("index out of bounds");
                    }
                    st[sp - 1] = v as f64;
                }
                Inst::RoundTo(scale) => {
                    let x = st[sp - 1];
                    st[sp - 1] = match scale {
                        Some(scale) => {
                            let scaled = x * *scale;
                            if !x.is_finite() || !scaled.is_finite() {
                                x
                            } else {
                                let rounded = scaled.round_ties_even() / *scale;
                                if rounded == 0.0 && x.is_sign_negative() {
                                    -0.0
                                } else {
                                    rounded
                                }
                            }
                        }
                        None => x, // decimals outside 0..=15: `round_decimals` returns x verbatim
                    };
                }
                Inst::Neg => st[sp - 1] = -st[sp - 1],
                Inst::Add
                | Inst::Sub
                | Inst::Mul
                | Inst::Div
                | Inst::Rem
                | Inst::Min
                | Inst::Max => {
                    let b = st[sp - 1];
                    let a = st[sp - 2];
                    st[sp - 2] = match inst {
                        Inst::Add => a + b,
                        Inst::Sub => a - b,
                        Inst::Mul => a * b,
                        Inst::Div => a / b,
                        Inst::Rem => a % b,
                        Inst::Min => a.min(b),
                        Inst::Max => a.max(b),
                        _ => unreachable!(),
                    };
                    sp -= 1;
                }
                Inst::Exp => st[sp - 1] = st[sp - 1].exp(),
                Inst::Ln => st[sp - 1] = st[sp - 1].ln(),
                Inst::Sqrt => st[sp - 1] = st[sp - 1].sqrt(),
                Inst::Abs => st[sp - 1] = st[sp - 1].abs(),
                Inst::Floor => st[sp - 1] = st[sp - 1].floor(),
                Inst::Ceil => st[sp - 1] = st[sp - 1].ceil(),
            }
        }
        Ok(st[0])
    }
}

struct Compiler<'a> {
    env: &'a [EnvVal],
    bindings: Vec<(LocalId, Bind)>,
    insts: Vec<Inst>,
    f64_env: Vec<F64Env>,
    env_map: Vec<Option<usize>>,
    max_sp: usize,
    sp: isize,
}

impl Compiler<'_> {
    fn binding(&self, id: LocalId) -> Option<&Bind> {
        self.bindings
            .iter()
            .rev()
            .find(|(k, _)| *k == id)
            .map(|(_, b)| b)
    }

    fn env_slot(&mut self, idx: usize) -> Option<usize> {
        if let Some(slot) = self.env_map[idx] {
            return Some(slot);
        }
        let slot = match &self.env[idx] {
            EnvVal::F64(xs) => F64Env::Vec(xs.clone()),
            EnvVal::I64(xs) => F64Env::Vec(xs.iter().map(|i| *i as f64).collect()),
            EnvVal::Range { start, end } => F64Env::Range {
                start: *start,
                end: *end,
            },
            EnvVal::F64Rows { data, .. } => F64Env::Vec(data.clone()),
            _ => return None,
        };
        let at = self.f64_env.len();
        self.f64_env.push(slot);
        self.env_map[idx] = Some(at);
        Some(at)
    }

    fn push(&mut self, inst: Inst, delta: isize) {
        self.insts.push(inst);
        self.max_sp = self.max_sp.max((self.max_sp as isize + delta) as usize);
    }

    fn emit(&mut self, e: &hir::Expr) -> bool {
        match &e.kind {
            ExprKind::Lit(Lit::Float(x)) => {
                self.push(Inst::Const(*x), 1);
                true
            }
            ExprKind::Lit(Lit::Int(n)) => {
                let Some(x) = i64::try_from(*n).ok().map(|i| i as f64) else {
                    return false;
                };
                self.push(Inst::Const(x), 1);
                true
            }
            ExprKind::Local(id) => match self.binding(*id).cloned() {
                Some(Bind::J) => {
                    self.push(Inst::J, 1);
                    true
                }
                Some(Bind::Param) => {
                    // `x => expr` over a compact F64 input: the parameter is the element itself.
                    self.push(Inst::Elem, 1);
                    true
                }
                Some(Bind::Env(idx)) => match &self.env[idx] {
                    EnvVal::F(x) => {
                        let x = *x;
                        self.push(Inst::Const(x), 1);
                        true
                    }
                    EnvVal::I(i) => {
                        let x = *i as f64;
                        self.push(Inst::Const(x), 1);
                        true
                    }
                    _ => false,
                },
                Some(Bind::Enumerated) | Some(Bind::Code(_)) | None => false,
            },
            ExprKind::Field { base, name } => {
                if let ExprKind::Local(id) = &base.kind
                    && matches!(self.binding(*id), Some(Bind::Enumerated))
                {
                    match name.as_str() {
                        "0" => {
                            self.push(Inst::J, 1);
                            return true;
                        }
                        "1" => {
                            self.push(Inst::Elem, 1);
                            return true;
                        }
                        _ => return false,
                    }
                }
                false
            }
            ExprKind::Index { base, index } => {
                let ExprKind::Local(id) = &base.kind else {
                    return false;
                };
                let Some(Bind::Env(idx)) = self.binding(*id).cloned() else {
                    return false;
                };
                let Some(slot) = self.env_slot(idx) else {
                    return false;
                };
                if !self.emit(index) {
                    return false;
                }
                match &self.env[idx] {
                    EnvVal::Range { .. } => self.push(Inst::IndexRange(slot), 0),
                    _ => self.push(Inst::IndexEnv(slot), 0),
                }
                true
            }
            ExprKind::Unary { op, expr } => {
                if !self.emit(expr) {
                    return false;
                }
                match op {
                    UnOp::Neg => self.push(Inst::Neg, 0),
                    _ => return false,
                }
                true
            }
            ExprKind::Binary { op, lhs, rhs } => {
                use telvax_hir::hir::BinOp;
                let inst = match op {
                    BinOp::Add => Inst::Add,
                    BinOp::Sub => Inst::Sub,
                    BinOp::Mul => Inst::Mul,
                    BinOp::Div => Inst::Div,
                    BinOp::Rem => Inst::Rem,
                    _ => return false,
                };
                self.emit(lhs) && self.emit(rhs) && {
                    self.push(inst, -1);
                    true
                }
            }
            ExprKind::Block(b) if b.stmts.is_empty() => match &b.tail {
                Some(t) => self.emit(t),
                None => false,
            },
            ExprKind::Call { callee, args } => {
                let ExprKind::Extern(path) = &callee.kind else {
                    return false;
                };
                match path.joined() {
                    "std::math::round_to" => {
                        let [a, d] = args.as_slice() else {
                            return false;
                        };
                        let scale = match &d.kind {
                            ExprKind::Lit(Lit::Int(n)) if (0..=15).contains(n) => {
                                Some(10f64.powi(*n as i32))
                            }
                            ExprKind::Lit(Lit::Int(_)) => None,
                            _ => return false,
                        };
                        self.emit(a) && {
                            self.push(Inst::RoundTo(scale), 0);
                            true
                        }
                    }
                    "std::math::to_float" => {
                        let [a] = args.as_slice() else { return false };
                        self.emit(a)
                    }
                    name @ ("std::math::exp" | "std::math::ln" | "std::math::sqrt"
                    | "std::math::abs" | "std::math::floor" | "std::math::ceil") => {
                        let [a] = args.as_slice() else { return false };
                        let inst = match name {
                            "std::math::exp" => Inst::Exp,
                            "std::math::ln" => Inst::Ln,
                            "std::math::sqrt" => Inst::Sqrt,
                            "std::math::abs" => Inst::Abs,
                            "std::math::floor" => Inst::Floor,
                            _ => Inst::Ceil,
                        };
                        self.emit(a) && {
                            self.push(inst, -1);
                            true
                        }
                    }
                    name @ ("std::math::min" | "std::math::max") => {
                        let [a, b] = args.as_slice() else {
                            return false;
                        };
                        let inst = if name == "std::math::min" {
                            Inst::Min
                        } else {
                            Inst::Max
                        };
                        self.emit(a) && self.emit(b) && {
                            self.push(inst, -1);
                            true
                        }
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }
}

/// Compiles `e` into a stack bytecode program over `f64` values. Returns `None` when the
/// expression uses anything outside this numeric subset, so callers can fall back safely.
pub(crate) fn compile_f64(
    e: &hir::Expr,
    env: &[EnvVal],
    bindings: Vec<(LocalId, Bind)>,
) -> Option<Arc<F64Program>> {
    let mut c = Compiler {
        env,
        bindings,
        insts: Vec::new(),
        f64_env: Vec::new(),
        env_map: vec![None; env.len()],
        max_sp: 0,
        sp: 0,
    };
    if !c.emit(e) || c.insts.len() > 64 || c.max_sp > 16 {
        return None;
    }
    Some(Arc::new(F64Program {
        insts: c.insts,
        env: c.f64_env,
    }))
}

/// Whether `e` has a static `Float` type.
pub(crate) fn is_f64(e: &hir::Expr) -> bool {
    matches!(&e.ty, Ty::Prim(p) if p.is_float())
}

/// Direct `VecVal` F64 check used by the bytecode compiler's env setup.
pub(crate) fn boxed_f64(v: &Value) -> Option<Vec<f64>> {
    match v {
        Value::Vec(items) => items.with_storage(|s| match s {
            VecStorageRef::F64(xs) | VecStorageRef::F64Rows { data: xs, .. } => Some(xs.to_vec()),
            VecStorageRef::Boxed(xs) if xs.iter().all(|x| matches!(x, Value::Float(_))) => Some(
                xs.iter()
                    .map(|x| match x {
                        Value::Float(f) => *f,
                        _ => unreachable!(),
                    })
                    .collect(),
            ),
            _ => None,
        }),
        Value::Float(x) => Some(vec![*x]),
        _ => None,
    }
}
