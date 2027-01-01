//! `std.onnx.from_tensor` and batch handoff: the Arrow buffer is shared, not copied, and the
//! rows of a stacked batch keep the order of the images that made them.

use std::sync::Arc;

use telvax_runtime::{Caps, Interp, Native, TensorVal, Value};

const PROGRAM: &str = r#"
from std.onnx import OnnxValue

fn to_value(t: Tensor[f32, H, W, 3]) -> OnnxValue:
    return std.onnx.from_tensor(t)

fn to_value_shape(t: Tensor[f32, H, W, 3], shape: List[Int]) -> OnnxValue:
    return std.onnx.from_tensor(t, shape)

fn batch(ts: List[Tensor[f32, H, W, 3]]) -> OnnxValue:
    return std.onnx.from_tensor(std.tensor.stack(ts))

fn rows(ts: List[Tensor[f32, H, W, 3]], take: List[Int]) -> List[Float]:
    let v = std.onnx.from_tensor(std.tensor.stack(ts))
    return v.take_rows(take).floats()

fn split(ts: List[Tensor[f32, H, W, 3]], width: Int) -> List[List[Float]]:
    return std.onnx.from_tensor(std.tensor.stack(ts)).rows(width)

fn split_wrong_kind(width: Int) -> List[List[Float]]:
    return std.onnx.ints([1, 2, 3, 4], [2, 2]).rows(width)
"#;

fn interp() -> Interp {
    let (ast, perrs) = telvax_parser::parse(PROGRAM);
    assert!(perrs.is_empty(), "parse: {perrs:?}");
    let (hir, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(
        diags.is_empty(),
        "check: {:?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    Interp::with_caps(hir, false, Caps::ALL).expect("globals should initialise")
}

fn tensor(shape: Vec<usize>, data: Vec<f32>) -> Value {
    Value::Tensor(Arc::new(TensorVal::from_f32(shape, data)))
}

fn floats(v: Value) -> Vec<f64> {
    match v {
        Value::Vec(xs) => xs
            .snapshot()
            .into_iter()
            .map(|x| match x {
                Value::Float(f) => f,
                other => panic!("expected a Float, found {other:?}"),
            })
            .collect(),
        other => panic!("expected a list, found {other:?}"),
    }
}

fn rows_of(v: Value) -> Vec<Vec<f64>> {
    match v {
        Value::Vec(xs) => xs.snapshot().into_iter().map(floats).collect(),
        other => panic!("expected a list of rows, found {other:?}"),
    }
}

#[test]
fn from_tensor_shares_the_arrow_buffer() {
    let i = interp();
    let t = TensorVal::from_f32(vec![2, 2, 1], vec![1.0, 2.0, 3.0, 4.0]);
    let ptr = t.f32_slice().unwrap().as_ptr();

    let got = i
        .call("to_value", vec![Value::Tensor(Arc::new(t))])
        .expect("from_tensor should work");
    let v = match got {
        Value::Native(Native::OnnxValue(v)) => v,
        other => panic!("expected an OnnxValue, found {other:?}"),
    };
    assert_eq!(
        v.f32_slice().unwrap().as_ptr(),
        ptr,
        "the f32 buffer was copied"
    );
    assert_eq!(v.shape, vec![2, 2, 1]);
    assert_eq!(v.f32_slice().unwrap(), &[1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn from_tensor_can_reinterpret_the_shape_without_copying() {
    let i = interp();
    let t = TensorVal::from_f32(vec![4], vec![1.0, 2.0, 3.0, 4.0]);
    let ptr = t.f32_slice().unwrap().as_ptr();
    let shape = Value::vec(vec![Value::Int(2), Value::Int(2)]);
    let got = i
        .call("to_value_shape", vec![Value::Tensor(Arc::new(t)), shape])
        .expect("from_tensor with a shape should work");
    let v = match got {
        Value::Native(Native::OnnxValue(v)) => v,
        other => panic!("expected an OnnxValue, found {other:?}"),
    };
    assert_eq!(v.f32_slice().unwrap().as_ptr(), ptr);
    assert_eq!(v.shape, vec![2, 2]);
}

#[test]
fn a_stacked_batch_keeps_image_order() {
    let i = interp();
    let ts = Value::vec(vec![
        tensor(vec![2], vec![10.0, 11.0]),
        tensor(vec![2], vec![20.0, 21.0]),
        tensor(vec![2], vec![30.0, 31.0]),
    ]);

    let got = i
        .call("batch", vec![ts.clone()])
        .expect("stack + from_tensor should work");
    let v = match got {
        Value::Native(Native::OnnxValue(v)) => v,
        other => panic!("expected an OnnxValue, found {other:?}"),
    };
    assert_eq!(v.shape, vec![3, 2]);
    assert_eq!(
        v.f32_slice().unwrap(),
        &[10.0, 11.0, 20.0, 21.0, 30.0, 31.0]
    );

    // A reordered read of the rows picks exactly those images, whole and in the given order.
    let take = Value::vec(vec![Value::Int(2), Value::Int(0), Value::Int(1)]);
    let reordered = i
        .call("rows", vec![ts, take])
        .expect("take_rows should work");
    assert_eq!(floats(reordered), vec![30.0, 31.0, 10.0, 11.0, 20.0, 21.0]);
}

#[test]
fn rows_splits_the_contiguous_buffer_without_a_slice_loop() {
    let i = interp();
    let ts = Value::vec(vec![
        tensor(vec![2], vec![10.0, 11.0]),
        tensor(vec![2], vec![20.0, 21.0]),
        tensor(vec![2], vec![30.0, 31.0]),
    ]);
    let got = i
        .call("split", vec![ts, Value::Int(2)])
        .expect("rows should work");
    assert_eq!(
        rows_of(got),
        vec![vec![10.0, 11.0], vec![20.0, 21.0], vec![30.0, 31.0]]
    );
}

#[test]
fn rows_reports_a_bad_width_or_kind() {
    let i = interp();
    let ts = Value::vec(vec![
        tensor(vec![2], vec![10.0, 11.0]),
        tensor(vec![2], vec![20.0, 21.0]),
    ]);
    let e = i
        .call("split", vec![ts, Value::Int(0)])
        .expect_err("width 0 is invalid");
    assert!(e.to_string().contains("1 or more"), "{e}");

    let ts = Value::vec(vec![tensor(vec![3], vec![1.0, 2.0, 3.0])]);
    let e = i
        .call("split", vec![ts, Value::Int(2)])
        .expect_err("width 2 does not divide 3 values");
    assert!(e.to_string().contains("does not divide"), "{e}");

    let e = i
        .call("split_wrong_kind", vec![Value::Int(2)])
        .expect_err("an int64 tensor has no f32 buffer");
    assert!(e.to_string().contains("float32"), "{e}");
}
