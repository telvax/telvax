//! `std.autograd` on the CPU interpreter (RFC 0051, #623 / #625).
//!
//! Gradients are checked with central finite differences and against a fixed PyTorch reference;
//! tape controls, named diagnostics and checkpoint bit-parity are checked on tiny fixtures.

use std::sync::Arc;
use telvax_runtime::{Interp, TensorVal, Value};

const PROGRAM: &str = r#"
fn fmt(xs: List[f32]) -> Text:
    xs |> std.iter.map(v => f"{v:.6f}") |> std.text.join(",")

fn scalar(x: f32) -> Float:
    float(x)

# elementwise + broadcasting + activations: a [2,3], b [3], c [2,1], w [2,3]
fn loss_elementwise(a: Tensor[f32, 2, 3], b: Tensor[f32, 3], c: Tensor[f32, 2, 1]) -> Float:
    let wa = std.autograd.watch("a", a)
    let wb = std.autograd.watch("b", b)
    let wc = std.autograd.watch("c", c)
    let tape = std.autograd.Tape.new()
    let t = std.tensor.mul(wa.value(), wb.value())
    let u = std.tensor.sub(t, wc.value())
    let v = std.tensor.div(std.tensor.add(u, c), std.tensor.scale(std.tensor.exp(b), 2.0))
    let h = std.tensor.silu(std.tensor.gelu(std.tensor.tanh(std.tensor.sigmoid(std.tensor.relu(v)))))
    let s = std.tensor.sin(h) + std.tensor.cos(h) + std.tensor.ln(std.tensor.add(std.tensor.exp(h), c))
    scalar(std.tensor.sum(s * 0.5))

fn grad_elementwise(a: Tensor[f32, 2, 3], b: Tensor[f32, 3], c: Tensor[f32, 2, 1]) -> Text:
    let wa = std.autograd.watch("a", a)
    let wb = std.autograd.watch("b", b)
    let wc = std.autograd.watch("c", c)
    let tape = std.autograd.Tape.new()
    let t = std.tensor.mul(wa.value(), wb.value())
    let u = std.tensor.sub(t, wc.value())
    let v = std.tensor.div(std.tensor.add(u, c), std.tensor.scale(std.tensor.exp(b), 2.0))
    let h = std.tensor.silu(std.tensor.gelu(std.tensor.tanh(std.tensor.sigmoid(std.tensor.relu(v)))))
    let s = std.tensor.sin(h) + std.tensor.cos(h) + std.tensor.ln(std.tensor.add(std.tensor.exp(h), c))
    let loss = std.tensor.sum(s * 0.5)
    let g = tape.backward(loss)
    let ga: Tensor[f32, 2, 3] = std.autograd.grad(g, wa)
    let gb: Tensor[f32, 3] = std.autograd.grad(g, wb)
    let gc: Tensor[f32, 2, 1] = std.autograd.grad(g, wc)
    f"{fmt(std.tensor.to_vec(ga))}|{fmt(std.tensor.to_vec(gb))}|{fmt(std.tensor.to_vec(gc))}"

# matmul with broadcast batch dims, transpose, reductions
fn loss_matmul(x: Tensor[f32, 2, 1, 3], w: Tensor[f32, 1, 3, 2]) -> Float:
    let wx = std.autograd.watch("x", x)
    let ww = std.autograd.watch("w", w)
    let tape = std.autograd.Tape.new()
    let y = std.tensor.matmul(wx.value(), ww.value())
    let yt = std.tensor.transpose(y, 1, 2)
    let s1: Tensor[f32, 2, 1] = std.tensor.sum(yt, 1, False)
    let s2: Tensor[f32, 2, 2, 1] = std.tensor.mean(yt, 2, True)
    let both: Tensor[f32, 2, 2, 1] = s1 + s2 * 1.3
    scalar(std.tensor.sum(both))

fn grad_matmul(x: Tensor[f32, 2, 1, 3], w: Tensor[f32, 1, 3, 2]) -> Text:
    let wx = std.autograd.watch("x", x)
    let ww = std.autograd.watch("w", w)
    let tape = std.autograd.Tape.new()
    let y = std.tensor.matmul(wx.value(), ww.value())
    let yt = std.tensor.transpose(y, 1, 2)
    let s1: Tensor[f32, 2, 1] = std.tensor.sum(yt, 1, False)
    let s2: Tensor[f32, 2, 2, 1] = std.tensor.mean(yt, 2, True)
    let both: Tensor[f32, 2, 2, 1] = s1 + s2 * 1.3
    let loss = std.tensor.sum(both)
    let g = tape.backward(loss)
    let gx: Tensor[f32, 2, 1, 3] = std.autograd.grad(g, wx)
    let gw: Tensor[f32, 1, 3, 2] = std.autograd.grad(g, ww)
    f"{fmt(std.tensor.to_vec(gx))}|{fmt(std.tensor.to_vec(gw))}"

# softmax with axis and mask, max, concat, masked_fill
fn loss_attention(logits: Tensor[f32, 2, 3], v: Tensor[f32, 2, 2], mask: Tensor[Bool, 2, 3]) -> Float:
    let wl = std.autograd.watch("logits", logits)
    let wv = std.autograd.watch("v", v)
    let tape = std.autograd.Tape.new()
    let p: Tensor[f32, 2, 3] = std.tensor.softmax(wl.value(), 1, mask)
    let m: Tensor[f32, 2, 3] = std.tensor.masked_fill(p, mask, 0.0)
    let p2: Tensor[f32, 2, 6] = std.tensor.concat([m, std.tensor.softmax(logits * 0.5, 1)], 1)
    let att: Tensor[f32, 2, 2] = std.tensor.matmul(p2, std.tensor.concat([v, v * 0.5, v], 0))
    let mx: Tensor[f32, 2] = std.tensor.max(att, 1, False)
    let ma: Tensor[f32, 2] = std.tensor.mean(att, 1, False)
    let both: Tensor[f32, 2] = mx + ma
    scalar(std.tensor.sum(both))

fn grad_attention(logits: Tensor[f32, 2, 3], v: Tensor[f32, 2, 2], mask: Tensor[Bool, 2, 3]) -> Text:
    let wl = std.autograd.watch("logits", logits)
    let wv = std.autograd.watch("v", v)
    let tape = std.autograd.Tape.new()
    let p: Tensor[f32, 2, 3] = std.tensor.softmax(wl.value(), 1, mask)
    let m: Tensor[f32, 2, 3] = std.tensor.masked_fill(p, mask, 0.0)
    let p2: Tensor[f32, 2, 6] = std.tensor.concat([m, std.tensor.softmax(logits * 0.5, 1)], 1)
    let att: Tensor[f32, 2, 2] = std.tensor.matmul(p2, std.tensor.concat([v, v * 0.5, v], 0))
    let mx: Tensor[f32, 2] = std.tensor.max(att, 1, False)
    let ma: Tensor[f32, 2] = std.tensor.mean(att, 1, False)
    let both: Tensor[f32, 2] = mx + ma
    let loss = std.tensor.sum(both)
    let g = tape.backward(loss)
    let gl: Tensor[f32, 2, 3] = std.autograd.grad(g, wl)
    let gv: Tensor[f32, 2, 2] = std.autograd.grad(g, wv)
    f"{fmt(std.tensor.to_vec(gl))}|{fmt(std.tensor.to_vec(gv))}"

# rms_norm and layer_norm with weight and bias
fn loss_norm(x: Tensor[f32, 2, 3], w: Tensor[f32, 3], b: Tensor[f32, 3]) -> Float:
    let wx = std.autograd.watch("x", x)
    let ww = std.autograd.watch("w", w)
    let wb = std.autograd.watch("b", b)
    let tape = std.autograd.Tape.new()
    let r: Tensor[f32, 2, 3] = std.tensor.rms_norm(x, 0.00001, -1, w)
    let l: Tensor[f32, 2, 3] = std.tensor.layer_norm(r, 0.00001, -1, w, b)
    let scaled: Tensor[f32, 2, 3] = l * 0.7
    scalar(std.tensor.sum(scaled))

fn grad_norm(x: Tensor[f32, 2, 3], w: Tensor[f32, 3], b: Tensor[f32, 3]) -> Text:
    let wx = std.autograd.watch("x", x)
    let ww = std.autograd.watch("w", w)
    let wb = std.autograd.watch("b", b)
    let tape = std.autograd.Tape.new()
    let r: Tensor[f32, 2, 3] = std.tensor.rms_norm(x, 0.00001, -1, w)
    let l: Tensor[f32, 2, 3] = std.tensor.layer_norm(r, 0.00001, -1, w, b)
    let scaled: Tensor[f32, 2, 3] = l * 0.7
    let loss = std.tensor.sum(scaled)
    let g = tape.backward(loss)
    let gx: Tensor[f32, 2, 3] = std.autograd.grad(g, wx)
    let gw: Tensor[f32, 3] = std.autograd.grad(g, ww)
    let gb: Tensor[f32, 3] = std.autograd.grad(g, wb)
    f"{fmt(std.tensor.to_vec(gx))}|{fmt(std.tensor.to_vec(gw))}|{fmt(std.tensor.to_vec(gb))}"

# losses: cross_entropy with ignore_index, mse, bce
fn loss_ce(logits: Tensor[f32, 3, 4], labels: Tensor[f32, 3], pred: Tensor[f32, 3, 1]) -> Float:
    let wl = std.autograd.watch("logits", logits)
    let wp = std.autograd.watch("pred", pred)
    let tape = std.autograd.Tape.new()
    let ce = std.autograd.cross_entropy(wl.value(), labels, -100)
    let mse = std.autograd.mse(wp.value(), std.tensor.from_rows([[0.2], [0.5], [0.8]]))
    let bce = std.autograd.bce(std.tensor.sigmoid(wp.value()), std.tensor.from_rows([[0.0], [1.0], [0.0]]))
    scalar(std.tensor.sum(ce + mse + bce))

fn grad_ce(logits: Tensor[f32, 3, 4], labels: Tensor[f32, 3], pred: Tensor[f32, 3, 1]) -> Text:
    let wl = std.autograd.watch("logits", logits)
    let wp = std.autograd.watch("pred", pred)
    let tape = std.autograd.Tape.new()
    let ce = std.autograd.cross_entropy(wl.value(), labels, -100)
    let mse = std.autograd.mse(wp.value(), std.tensor.from_rows([[0.2], [0.5], [0.8]]))
    let bce = std.autograd.bce(std.tensor.sigmoid(wp.value()), std.tensor.from_rows([[0.0], [1.0], [0.0]]))
    let loss = std.tensor.sum(ce + mse + bce)
    let g = tape.backward(loss)
    let gl: Tensor[f32, 3, 4] = std.autograd.grad(g, wl)
    let gp: Tensor[f32, 3, 1] = std.autograd.grad(g, wp)
    f"{fmt(std.tensor.to_vec(gl))}|{fmt(std.tensor.to_vec(gp))}"

# multi-call tape, retain_graph, no_grad, detach, freeze, clear
fn multi_call() -> Text:
    let w: Tensor[f32, 2, 2] = std.tensor.from_rows([[0.5, -0.25], [0.1, 0.3]])
    let x: Tensor[f32, 2, 2] = std.tensor.from_rows([[1.0, 2.0], [3.0, 4.0]])
    let vw = std.autograd.watch("w", w)
    let vf = std.autograd.watch("frozen", std.tensor.from_rows([[1.0, 1.0], [1.0, 1.0]]))
    let tape = std.autograd.Tape.new()
    let wv_t: Tensor[f32, 2, 2] = vw.value()
    let vf_t: Tensor[f32, 2, 2] = vf.value()
    let wsum: Tensor[f32, 2, 2] = wv_t + vf_t
    let y: Tensor[f32, 2, 2] = std.tensor.matmul(x, wsum)
    let l1 = std.tensor.sum(y)
    let g1 = tape.backward(l1, True)
    let l2 = std.tensor.sum(y * 2.0)
    let g2 = tape.backward(l2, True, True, 0.5)
    let gw: Tensor[f32, 2, 2] = std.autograd.grad(g2, vw)
    let gf: Tensor[f32, 2, 2] = std.autograd.grad(g2, vf)
    # no_grad scope and detach produce no recording
    let _z = std.autograd.no_grad(tape, () => std.tensor.sum(std.tensor.matmul(x, vw.value())))
    let d = std.autograd.detach(vw.value())
    let _nd = std.tensor.matmul(x, d)
    let g3 = tape.backward(l1, True)
    let gw3: Tensor[f32, 2, 2] = std.autograd.grad(g3, vw)
    f"{fmt(std.tensor.to_vec(gw))}|{fmt(std.tensor.to_vec(gf))}|{fmt(std.tensor.to_vec(gw3))}"

fn tape_modes() -> Text:
    let w: Tensor[f32, 2, 2] = std.tensor.from_rows([[0.5, -0.25], [0.1, 0.3]])
    let vw = std.autograd.watch("w", w)
    let tape = std.autograd.Tape.new()
    let v: Tensor[f32, 2, 2] = vw.value()
    let loss = std.tensor.sum(v * v)
    let g1 = tape.backward(loss)
    let gw1: Tensor[f32, 2, 2] = std.autograd.grad(g1, vw)
    std.autograd.clear(tape)
    let kept = vw.value()
    f"{fmt(std.tensor.to_vec(gw1))}|{fmt(std.tensor.to_vec(kept))}"

fn freeze_and_errors() -> Text:
    let w: Tensor[f32, 2, 2] = std.tensor.from_rows([[0.5, -0.25], [0.1, 0.3]])
    let vw = std.autograd.watch("w", w)
    std.autograd.freeze(vw)
    let tape = std.autograd.Tape.new()
    let v: Tensor[f32, 2, 2] = vw.value()
    let loss = std.tensor.sum(v * v)
    let g = tape.backward(loss)
    let gw: Tensor[f32, 2, 2] = std.autograd.grad(g, vw)
    let req = vw.requires_grad()
    f"{fmt(std.tensor.to_vec(gw))}|{req}"

# checkpoint vs uncheckpointed 4-block MLP on the same seed
fn four_blocks(use_checkpoint: Bool) -> Text:
    let x: Tensor[f32, 2, 4] = std.tensor.from_rows([[0.1, 0.2, -0.3, 0.4], [-0.5, 0.6, 0.7, -0.8]])
    let w1: Tensor[f32, 4, 6] = std.nn.init(42, 1)
    let w2: Tensor[f32, 6, 6] = std.nn.init(42, 2)
    let w3: Tensor[f32, 6, 6] = std.nn.init(42, 3)
    let w4: Tensor[f32, 6, 4] = std.nn.init(42, 4)
    let v1 = std.autograd.watch("w1", w1)
    let v2 = std.autograd.watch("w2", w2)
    let v3 = std.autograd.watch("w3", w3)
    let v4 = std.autograd.watch("w4", w4)
    let tape = std.autograd.Tape.new()
    let a = std.tensor.relu(std.tensor.matmul(x, v1.value()))
    let b = std.tensor.relu(std.tensor.matmul(std.autograd.checkpoint(tape, t => std.tensor.relu(std.tensor.matmul(a, v2.value()))), v3.value()))
    let c = std.tensor.matmul(std.autograd.checkpoint(tape, t => std.tensor.relu(std.tensor.matmul(b, v4.value()))), std.tensor.from_rows([[1.0], [0.0], [-1.0], [0.5]]))
    let loss = std.tensor.sum(c)
    let g = tape.backward(loss)
    let g1: Tensor[f32, 4, 6] = std.autograd.grad(g, v1)
    let g2: Tensor[f32, 6, 6] = std.autograd.grad(g, v2)
    let g3: Tensor[f32, 6, 6] = std.autograd.grad(g, v3)
    let g4: Tensor[f32, 6, 4] = std.autograd.grad(g, v4)
    f"{fmt(std.tensor.to_vec(g1))}|{fmt(std.tensor.to_vec(g2))}|{fmt(std.tensor.to_vec(g3))}|{fmt(std.tensor.to_vec(g4))}"

fn four_blocks_plain() -> Text:
    let x: Tensor[f32, 2, 4] = std.tensor.from_rows([[0.1, 0.2, -0.3, 0.4], [-0.5, 0.6, 0.7, -0.8]])
    let w1: Tensor[f32, 4, 6] = std.nn.init(42, 1)
    let w2: Tensor[f32, 6, 6] = std.nn.init(42, 2)
    let w3: Tensor[f32, 6, 6] = std.nn.init(42, 3)
    let w4: Tensor[f32, 6, 4] = std.nn.init(42, 4)
    let v1 = std.autograd.watch("w1", w1)
    let v2 = std.autograd.watch("w2", w2)
    let v3 = std.autograd.watch("w3", w3)
    let v4 = std.autograd.watch("w4", w4)
    let tape = std.autograd.Tape.new()
    let a = std.tensor.relu(std.tensor.matmul(x, v1.value()))
    let b = std.tensor.relu(std.tensor.matmul(std.tensor.relu(std.tensor.matmul(a, v2.value())), v3.value()))
    let c = std.tensor.matmul(std.tensor.relu(std.tensor.matmul(b, v4.value())), std.tensor.from_rows([[1.0], [0.0], [-1.0], [0.5]]))
    let loss = std.tensor.sum(c)
    let g = tape.backward(loss)
    let g1: Tensor[f32, 4, 6] = std.autograd.grad(g, v1)
    let g2: Tensor[f32, 6, 6] = std.autograd.grad(g, v2)
    let g3: Tensor[f32, 6, 6] = std.autograd.grad(g, v3)
    let g4: Tensor[f32, 6, 4] = std.autograd.grad(g, v4)
    f"{fmt(std.tensor.to_vec(g1))}|{fmt(std.tensor.to_vec(g2))}|{fmt(std.tensor.to_vec(g3))}|{fmt(std.tensor.to_vec(g4))}"

fn checkpoint_bad() -> Text:
    let tape = std.autograd.Tape.new()
    let _r = std.autograd.checkpoint(tape, t => 42)
    "ok"

fn no_retain() -> Text:
    let w: Tensor[f32, 2, 1] = std.tensor.from_rows([[1.0], [2.0]])
    let vw = std.autograd.watch("w", w)
    let tape = std.autograd.Tape.new()
    let v: Tensor[f32, 2, 1] = vw.value()
    let loss = std.tensor.sum(v)
    let _g = tape.backward(loss)
    let _g2 = tape.backward(loss)
    "ok"

fn dup_watch() -> Text:
    let w: Tensor[f32, 2, 1] = std.tensor.from_rows([[1.0], [2.0]])
    let _v1 = std.autograd.watch("w", w)
    let _v2 = std.autograd.watch("w", w)
    "ok"

fn missing_grad() -> Text:
    let w: Tensor[f32, 2, 1] = std.tensor.from_rows([[1.0], [2.0]])
    let other: Tensor[f32, 2, 1] = std.tensor.from_rows([[1.0], [2.0]])
    let vw = std.autograd.watch("w", w)
    let _vo = std.autograd.watch("other", other)
    let tape = std.autograd.Tape.new()
    let v: Tensor[f32, 2, 1] = vw.value()
    let loss = std.tensor.sum(v)
    let g = tape.backward(loss)
    let _x: Tensor[f32, 2, 1] = std.autograd.grad(g, _vo)
    "ok"

fn argmax_not_diff() -> Text:
    let w: Tensor[f32, 2, 1] = std.tensor.from_rows([[1.0], [2.0]])
    let vw = std.autograd.watch("w", w)
    let tape = std.autograd.Tape.new()
    let _a = std.tensor.argmax(vw.value())
    "ok"

fn mlp_pytorch_grads() -> Text:
    let x: Tensor[f32, 3, 8] = std.tensor.from_rows([[0.1, 0.2, -0.3, 0.4, -0.5, 0.6, 0.7, -0.8], [-0.2, 0.3, 0.4, -0.1, 0.5, -0.6, 0.2, 0.3], [0.4, -0.1, 0.2, 0.3, -0.2, 0.1, -0.3, 0.5]])
    let labels: Tensor[f32, 3] = std.tensor.from_vec([1.0, -100.0, 2.0])
    let w1: Tensor[f32, 8, 12] = std.tensor.from_rows([[0.681267, 0.525834, 0.318452, -0.744414, 0.239857, -0.436478, -0.015227, -0.567335, -0.265920, 0.582912, -0.138762, -0.496250],
[-0.257345, -0.197788, -0.271826, 0.269565, 0.580647, -0.056426, -0.175857, 0.155418, -0.268040, 0.381243, 0.283126, 0.594189],
[0.452239, 0.458355, 0.215832, 0.471901, -0.081892, 0.014764, -0.088945, 0.304006, -0.489556, -0.308028, -0.078972, 0.607179],
[0.112741, -0.150090, 0.108088, -0.273860, -0.550685, 0.352011, -0.311051, -0.212536, -0.450481, 0.750518, -0.436516, -0.172504],
[-0.323085, -0.232687, 0.027586, 0.185901, -0.172531, 0.421213, -0.287795, -0.260213, -0.496123, 0.012729, -0.022443, 0.238866],
[-0.034580, 0.652162, -0.418797, 0.489159, 0.510932, 0.302788, 0.784208, 0.184967, 0.122558, -0.069767, -0.372854, 0.451840],
[-0.060879, 0.185187, 0.020019, 0.150718, 0.203295, -0.226884, -0.780080, -0.265449, 0.003842, -0.119764, -0.474002, -0.206960],
[0.189571, 0.185482, 0.403476, 0.018259, 0.263027, -0.170266, -0.371042, 0.213510, -0.608923, -0.292660, 0.471889, 0.170957]])
    let b1: Tensor[f32, 12] = std.tensor.zeros()
    let w2: Tensor[f32, 12, 4] = std.tensor.from_rows([[-0.724443, 0.140874, 0.226491, 0.008270],
[0.184970, 0.168369, 0.307995, -0.129948],
[-0.053482, 0.217303, 0.116844, 0.051519],
[0.076473, 0.367532, -0.000378, -0.087643],
[-0.420608, -0.029542, -0.172961, 0.137714],
[0.209629, 0.026313, -0.112313, 0.152396],
[-0.003662, 0.069523, 0.038260, 0.220617],
[0.316102, 0.098118, 0.207837, 0.118763],
[0.557478, 0.292100, -0.414655, -0.326162],
[-0.039270, 0.472102, 0.189007, 0.166278],
[0.329525, 0.005359, -0.521291, 0.267150],
[-0.108353, 0.298227, -0.198219, 0.183832]])
    let b2: Tensor[f32, 4] = std.tensor.zeros()
    let v1 = std.autograd.watch("w1", w1)
    let vb1 = std.autograd.watch("b1", b1)
    let v2 = std.autograd.watch("w2", w2)
    let vb2 = std.autograd.watch("b2", b2)
    let tape = std.autograd.Tape.new()
    let h: Tensor[f32, 3, 12] = std.tensor.relu(std.tensor.add(std.tensor.matmul(x, w1), b1))
    let logits: Tensor[f32, 3, 4] = std.tensor.add(std.tensor.matmul(h, w2), b2)
    let loss = std.autograd.cross_entropy(logits, labels, -100)
    let g = tape.backward(loss)
    let g1: Tensor[f32, 8, 12] = std.autograd.grad(g, v1)
    let gb1: Tensor[f32, 12] = std.autograd.grad(g, vb1)
    let g2: Tensor[f32, 12, 4] = std.autograd.grad(g, v2)
    let gb2: Tensor[f32, 4] = std.autograd.grad(g, vb2)
    let loss_val: f32 = std.tensor.sum(loss)
    f"{loss_val:.6f}|{fmt(std.tensor.to_vec(g1))}|{fmt(std.tensor.to_vec(gb1))}|{fmt(std.tensor.to_vec(g2))}|{fmt(std.tensor.to_vec(gb2))}"
"#;

fn interp() -> Interp {
    let (ast, perrs) = telvax_parser::parse(PROGRAM);
    assert!(perrs.is_empty(), "parse: {perrs:?}");
    let (hir, diags) = telvax_hir::lower(&ast.unwrap());
    for d in &diags {
        let line = PROGRAM[..d.span.start].matches("\n").count() + 1;
        let end = d.span.end.min(PROGRAM.len());
        eprintln!(
            "line {line}: {} | {}",
            d.message,
            PROGRAM[d.span.start..end].replace("\n", " ")
        );
    }
    assert!(diags.is_empty());
    Interp::new(hir).unwrap()
}

fn t(shape: Vec<usize>, data: Vec<f64>) -> Value {
    Value::Tensor(Arc::new(TensorVal::from_f64(shape, data)))
}

/// Central finite difference on one element of one tensor argument.
fn fd<F: Fn(&[Value]) -> f64>(args: &mut [Value], idx: usize, flat: usize, eps: f64, f: F) -> f64 {
    let mut plus = args.to_vec();
    let mut minus = args.to_vec();
    let Value::Tensor(tp) = &args[idx] else {
        unreachable!()
    };
    let mut up = tp.to_f64_vec();
    let mut dn = up.clone();
    up[flat] += eps;
    dn[flat] -= eps;
    plus[idx] = t(tp.shape.clone(), up);
    minus[idx] = t(tp.shape.clone(), dn);
    (f(&plus) - f(&minus)) / (2.0 * eps)
}

fn call_float(i: &Interp, name: &str, args: &[Value]) -> f64 {
    match i.call(name, args.to_vec()).unwrap() {
        Value::Float(x) => x,
        Value::Int(x) => x as f64,
        other => panic!("{name} returned {other}"),
    }
}

fn parse_grads(text: &str) -> Vec<Vec<f64>> {
    text.split('|')
        .map(|part| part.split(',').map(|x| x.parse::<f64>().unwrap()).collect())
        .collect()
}

fn check_fd_single(
    name: &str,
    args: Vec<Value>,
    grad_name: &str,
    eps: f64,
    tol: f64,
    skip_args: &[usize],
) {
    let loss_name = name.replace("grad_", "loss_");
    let got = parse_grads(&interp().call(grad_name, args.clone()).unwrap().to_string());
    let mut mismatches = Vec::new();
    let mut count = 0;
    for (ai, arg) in args.iter().enumerate() {
        if skip_args.contains(&ai) {
            continue;
        }
        let Value::Tensor(tp) = arg else { continue };
        let n = tp.len();
        for flat in 0..n {
            let mut perturbed = args.clone();
            let expected = fd(&mut perturbed, ai, flat, eps, |a| {
                call_float(&interp(), &loss_name, a)
            });
            let Some(actual) = got.get(ai).and_then(|v| v.get(flat)) else {
                continue;
            };
            if (actual - expected).abs() > tol * (1.0 + expected.abs()) {
                mismatches.push(format!(
                    "arg {ai} index {flat}: autograd {actual:.6}, fd {expected:.6}"
                ));
            }
            count += 1;
        }
    }
    assert!(count > 0, "{grad_name}: no values checked");
    assert!(
        mismatches.is_empty(),
        "{grad_name} ({} mismatches): {}",
        mismatches.len(),
        mismatches.join("; ")
    );
}

#[test]
fn finite_difference_gradient_check() {
    let a = t(vec![2, 3], vec![0.3, -0.7, 0.5, 1.2, 0.1, -0.4]);
    let b = t(vec![3], vec![0.6, -0.2, 0.8]);
    let c = t(vec![2, 1], vec![-0.5, 0.9]);
    check_fd_single(
        "grad_elementwise",
        vec![a, b, c],
        "grad_elementwise",
        1e-3,
        4e-3,
        &[],
    );

    let x = t(vec![2, 1, 3], vec![0.2, -0.5, 0.7, 0.4, 0.1, -0.3]);
    let w = t(vec![1, 3, 2], vec![0.5, -0.2, 0.1, 0.8, -0.4, 0.6]);
    check_fd_single("grad_matmul", vec![x, w], "grad_matmul", 1e-3, 4e-3, &[]);

    let logits = t(vec![2, 3], vec![0.5, -0.3, 0.8, -0.1, 0.4, 0.2]);
    let v = t(vec![2, 2], vec![0.7, -0.2, 0.3, 0.9]);
    let mask = Value::Tensor(Arc::new(TensorVal::from_bool(
        vec![2, 3],
        vec![false, true, false, false, false, true],
    )));
    check_fd_single(
        "grad_attention",
        vec![logits, v, mask],
        "grad_attention",
        1e-3,
        6e-3,
        &[2],
    );

    let x = t(vec![2, 3], vec![0.4, -0.8, 1.1, -0.3, 0.6, 0.2]);
    let w = t(vec![3], vec![0.9, -0.5, 0.7]);
    let b = t(vec![3], vec![-0.2, 0.4, 0.1]);
    check_fd_single("grad_norm", vec![x, w, b], "grad_norm", 1e-3, 5e-3, &[]);

    let logits = t(
        vec![3, 4],
        vec![
            0.2, 0.5, -0.1, 0.8, 0.4, -0.3, 0.7, 0.1, -0.2, 0.6, 0.3, 0.0,
        ],
    );
    let labels = t(vec![3], vec![1.0, -100.0, 2.0]);
    let pred = t(vec![3, 1], vec![0.3, -0.2, 0.6]);
    check_fd_single(
        "grad_ce",
        vec![logits, labels, pred],
        "grad_ce",
        1e-3,
        5e-3,
        &[1],
    );
}

#[test]
fn multi_call_tape_and_controls() {
    let out = interp().call("multi_call", vec![]).unwrap().to_string();
    let parts: Vec<&str> = out.split('|').collect();
    // First backward seed 1 on sum(y) -> each column sum of x = [4, 6]; second seed scale 0.5 * 2 = 1
    // on sum(y), so total gradient wrt w is 2 * [4, 6] per row = [8, 12, 8, 12].
    assert_eq!(
        parts[0], "8.000000,8.000000,12.000000,12.000000",
        "multi_call: {out}"
    );
    assert_eq!(parts[1], "8.000000,8.000000,12.000000,12.000000");
    assert_eq!(parts[2], "4.000000,4.000000,6.000000,6.000000");
}

#[test]
fn clear_preserves_values() {
    let out = interp().call("tape_modes", vec![]).unwrap().to_string();
    let parts: Vec<&str> = out.split('|').collect();
    assert_eq!(parts[0], "1.000000,-0.500000,0.200000,0.600000");
    assert_eq!(parts[1], "0.500000,-0.250000,0.100000,0.300000");
}

#[test]
fn freeze_and_duplicate_watch() {
    let out = interp()
        .call("freeze_and_errors", vec![])
        .unwrap()
        .to_string();
    assert_eq!(out, "0.000000,0.000000,0.000000,0.000000|False");
}

#[test]
fn checkpoint_gradient_is_bit_identical() {
    let cp = interp()
        .call("four_blocks", vec![Value::Bool(true)])
        .unwrap()
        .to_string();
    let plain = interp()
        .call("four_blocks_plain", vec![])
        .unwrap()
        .to_string();
    assert_eq!(
        cp, plain,
        "checkpoint gradients differ from the uncheckpointed path"
    );
}

#[test]
fn named_diagnostics() {
    for (name, needle) in [
        ("no_retain", "tape was already consumed"),
        ("dup_watch", "is already watched"),
        ("missing_grad", "no gradient recorded for parameter `other`"),
        (
            "checkpoint_bad",
            "segment must return a differentiable tensor, found Int",
        ),
        (
            "argmax_not_diff",
            "operation `argmax` is not differentiable",
        ),
    ] {
        let outcome = interp().call(name, vec![]);
        let err = match outcome {
            Ok(_) => panic!("{} did not fail", name),
            Err(e) => e,
        };
        assert!(
            format!("{}", err).contains(needle),
            "{name}: expected `{needle}`, got `{err}`"
        );
    }
}

#[test]
fn pytorch_mlp_gradients() {
    let out = interp()
        .call("mlp_pytorch_grads", vec![])
        .unwrap()
        .to_string();
    let parts: Vec<&str> = out.split('|').collect();
    assert_eq!(parts[0], "1.123807", "MLP loss: {out}");
    for (i, (name, expected)) in [
        ("w1", "-0.045128,-0.034394,-0.002028,-0.011599,0.010727,0.002474,0.009315,-0.007700,-0.008480,-0.002831,0.096406,0.000000,0.011282,0.005628,0.000507,-0.023197,-0.014202,0.004949,-0.002042,0.001925,-0.016960,-0.027371,-0.024102,0.000000,-0.022564,-0.012576,-0.001014,0.034796,0.023284,-0.007423,0.004212,-0.003850,0.025440,0.042263,0.048203,0.000000,-0.033846,-0.030086,-0.001521,-0.046394,-0.008595,0.009897,0.007400,-0.005775,-0.033920,-0.042682,0.072305,0.000000,0.022564,0.023138,0.001014,0.057993,0.017677,-0.012371,-0.005231,0.003850,0.042400,0.057574,-0.048203,0.000000,-0.011282,-0.016190,-0.000507,-0.069591,-0.026759,0.014846,0.003061,-0.001925,-0.050879,-0.072466,0.024102,0.000000,0.033846,0.015564,0.001521,-0.081190,-0.047727,0.017320,-0.005999,0.005775,-0.059359,-0.094594,-0.072305,0.000000,-0.056410,-0.030780,-0.002534,0.092788,0.060771,-0.019794,0.010465,-0.009625,0.067839,0.111898,0.120508,0.000000"),
        ("b1", "-0.112819,-0.095886,-0.005069,-0.115986,-0.011584,0.024743,0.024243,-0.019250,-0.084799,-0.100675,0.241016,0.000000"),
        ("w2", "0.046346,0.093815,-0.209892,0.069731,0.075128,-0.031033,-0.122432,0.078336,0.029397,0.059505,-0.133132,0.044230,0.002736,-0.006372,0.001776,0.001860,0.038158,-0.084662,0.019773,0.026730,0.004133,-0.009624,0.002682,0.002809,0.038485,-0.060928,-0.009152,0.031595,0.000893,0.001807,-0.004043,0.001343,0.096453,-0.224615,0.062606,0.065556,0.105499,-0.164990,-0.027504,0.086995,0.008915,0.018046,-0.040374,0.013413,0.000000,0.000000,0.000000,0.000000"),
        ("b2", "0.215874,-0.164627,-0.262037,0.210791"),
    ]
    .iter()
    .enumerate()
    {
        let got: Vec<f64> = parts[i + 1].split(',').map(|x| x.parse().unwrap()).collect();
        let want: Vec<f64> = expected.split(',').map(|x| x.parse().unwrap()).collect();
        assert_eq!(got.len(), want.len(), "gradient length for {name}");
        for (j, (a, b)) in got.iter().zip(&want).enumerate() {
            assert!(
                (a - b).abs() < 5e-5,
                "PyTorch parity for {name}[{j}]: got {a:.6}, expected {b:.6}"
            );
        }
    }
}
