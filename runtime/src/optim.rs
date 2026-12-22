//! `std.optim`: optimizers, schedules and training controls (RFC 0051, #624).
//! Implemented in the companion change; this placeholder keeps the runtime dispatch complete.

use telvax_hir::Ty;

use crate::interp::{Interp, RuntimeError};
use crate::value::Value;

#[derive(Debug)]
pub struct Optimizer;
#[derive(Debug)]
pub struct Schedule;
#[derive(Debug)]
pub struct Accumulator;
#[derive(Debug)]
pub struct StepReport;

pub(crate) fn call(
    _interp: &Interp,
    path: &str,
    _args: &[Value],
    _result: &Ty,
) -> Result<Value, RuntimeError> {
    Err(RuntimeError::new(format!(
        "std.optim has no function `{path}`"
    )))
}

pub(crate) fn method(
    _receiver: &Value,
    name: &str,
    _args: &[Value],
) -> Result<Value, RuntimeError> {
    Err(RuntimeError::new(format!(
        "std.optim has no method `{name}`"
    )))
}
