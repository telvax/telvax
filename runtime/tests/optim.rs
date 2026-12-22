//! `std.optim` on CPU tiny-model fixtures (RFC 0051, #624).

use telvax_runtime::{Interp, Value};

const W1_ROWS: &str = "[0.681267, 0.525834, 0.318452, -0.744414, 0.239857, -0.436478, -0.015227, -0.567335, -0.265920, 0.582912, -0.138762, -0.496250],[-0.257345, -0.197788, -0.271826, 0.269565, 0.580647, -0.056426, -0.175857, 0.155418, -0.268040, 0.381243, 0.283126, 0.594189],[0.452239, 0.458355, 0.215832, 0.471901, -0.081892, 0.014764, -0.088945, 0.304006, -0.489556, -0.308028, -0.078972, 0.607179],[0.112741, -0.150090, 0.108088, -0.273860, -0.550685, 0.352011, -0.311051, -0.212536, -0.450481, 0.750518, -0.436516, -0.172504],[-0.323085, -0.232687, 0.027586, 0.185901, -0.172531, 0.421213, -0.287795, -0.260213, -0.496123, 0.012729, -0.022443, 0.238866],[-0.034580, 0.652162, -0.418797, 0.489159, 0.510932, 0.302788, 0.784208, 0.184967, 0.122558, -0.069767, -0.372854, 0.451840],[-0.060879, 0.185187, 0.020019, 0.150718, 0.203295, -0.226884, -0.780080, -0.265449, 0.003842, -0.119764, -0.474002, -0.206960],[0.189571, 0.185482, 0.403476, 0.018259, 0.263027, -0.170266, -0.371042, 0.213510, -0.608923, -0.292660, 0.471889, 0.170957]";

const W2_ROWS: &str = "[-0.724443, 0.140874, 0.226491, 0.008270],[0.184970, 0.168369, 0.307995, -0.129948],[-0.053482, 0.217303, 0.116844, 0.051519],[0.076473, 0.367532, -0.000378, -0.087643],[-0.420608, -0.029542, -0.172961, 0.137714],[0.209629, 0.026313, -0.112313, 0.152396],[-0.003662, 0.069523, 0.038260, 0.220617],[0.316102, 0.098118, 0.207837, 0.118763],[0.557478, 0.292100, -0.414655, -0.326162],[-0.039270, 0.472102, 0.189007, 0.166278],[0.329525, 0.005359, -0.521291, 0.267150],[-0.108353, 0.298227, -0.198219, 0.183832]";

const PROGRAM: &str = r#"
fn fmt(xs: List[f32]) -> Text:
    xs |> std.iter.map(v => f"{v:.6f}") |> std.text.join(",")

fn fmt16(xs: List[f16]) -> Text:
    xs |> std.iter.map(v => f"{v:.6f}") |> std.text.join(",")

fn fmtbf(xs: List[bf16]) -> Text:
    xs |> std.iter.map(v => f"{v:.6f}") |> std.text.join(",")

fn scalar(x: f32) -> Float:
    float(x)

fn mlp(w1: Tensor[f32, 8, 12], b1: Tensor[f32, 12], w2: Tensor[f32, 12, 4], b2: Tensor[f32, 4]) -> Tensor[f32, 1]:
    let x: Tensor[f32, 3, 8] = std.tensor.from_rows([[0.1, 0.2, -0.3, 0.4, -0.5, 0.6, 0.7, -0.8], [-0.2, 0.3, 0.4, -0.1, 0.5, -0.6, 0.2, 0.3], [0.4, -0.1, 0.2, 0.3, -0.2, 0.1, -0.3, 0.5]])
    let labels: Tensor[f32, 3] = std.tensor.from_vec([1.0, -100.0, 2.0])
    let h: Tensor[f32, 3, 12] = std.tensor.relu(std.tensor.add(std.tensor.matmul(x, w1), b1))
    let logits: Tensor[f32, 3, 4] = std.tensor.add(std.tensor.matmul(h, w2), b2)
    std.autograd.cross_entropy(logits, labels, -100)

fn adamw_pytorch(steps: Int, with_state: Bool) -> Text:
    let x: Tensor[f32, 3, 8] = std.tensor.from_rows([[0.1, 0.2, -0.3, 0.4, -0.5, 0.6, 0.7, -0.8], [-0.2, 0.3, 0.4, -0.1, 0.5, -0.6, 0.2, 0.3], [0.4, -0.1, 0.2, 0.3, -0.2, 0.1, -0.3, 0.5]])
    let labels: Tensor[f32, 3] = std.tensor.from_vec([1.0, -100.0, 2.0])
    var w1: Tensor[f32, 8, 12] = std.tensor.from_rows([W1_ROWS])
    var b1: Tensor[f32, 12] = std.tensor.zeros()
    var w2: Tensor[f32, 12, 4] = std.tensor.from_rows([W2_ROWS])
    var b2: Tensor[f32, 4] = std.tensor.zeros()
    let v1 = std.autograd.watch("w1", w1)
    let vb1 = std.autograd.watch("b1", b1, True, True)
    let v2 = std.autograd.watch("w2", w2)
    let vb2 = std.autograd.watch("b2", b2, True, True)
    let opt = std.optim.AdamW.new(0.05, 0.9, 0.95, 0.00000001, 0.01)
    for step in range(0, steps):
        let tape = std.autograd.Tape.new()
        let a1: Tensor[f32, 8, 12] = v1.value()
        let ab1: Tensor[f32, 12] = vb1.value()
        let a2: Tensor[f32, 12, 4] = v2.value()
        let ab2: Tensor[f32, 4] = vb2.value()
        let h: Tensor[f32, 3, 12] = std.tensor.relu(std.tensor.add(std.tensor.matmul(x, a1), ab1))
        let logits: Tensor[f32, 3, 4] = std.tensor.add(std.tensor.matmul(h, a2), ab2)
        let loss = std.autograd.cross_entropy(logits, labels, -100)
        let g = tape.backward(loss)
        let report = opt.step(tape)
        w1 = v1.value()
        b1 = vb1.value()
        w2 = v2.value()
        b2 = vb2.value()
    let saved = opt.state()
    let h: Tensor[f32, 3, 12] = std.tensor.relu(std.tensor.add(std.tensor.matmul(x, w1), b1))
    let logits: Tensor[f32, 3, 4] = std.tensor.add(std.tensor.matmul(h, w2), b2)
    let loss = std.autograd.cross_entropy(logits, labels, -100)
    let loss_val: f32 = std.tensor.sum(loss)
    let state_size = saved.len()
    let step_slot: Tensor[f32, 1] = saved.get("step").unwrap()
    f"{loss_val:.6f}|{fmt(std.tensor.to_vec(w1))}|{fmt(std.tensor.to_vec(w2))}|{fmt(std.tensor.to_vec(b2))}|{state_size}|{fmt(std.tensor.to_vec(step_slot))}"

fn schedule_lrs(kind: Int) -> Text:
    let opt = std.optim.AdamW.new(0.1)
    var sched = std.optim.LinearWarmup.new(4, 0.0)
    if kind == 1:
        sched = std.optim.CosineSchedule.new(10, 0.0, 2)
    opt.set_schedule(sched)
    var xs: List[Float] = []
    let w_init: Tensor[f32, 1] = std.tensor.from_vec([1.0])
    let w = std.autograd.watch("w", w_init)
    for t in range(0, 11):
        let tape = std.autograd.Tape.new()
        let wv: Tensor[f32, 1] = w.value()
        let _g = tape.backward(std.tensor.sum(wv))
        let report = opt.step(tape, t)
        xs = xs + [report.lr()]
    xs |> std.iter.map(v => f"{v:.6f}") |> std.text.join(",")

fn schedule_requires_t() -> Text:
    let opt = std.optim.AdamW.new(0.1)
    opt.set_schedule(std.optim.LinearWarmup.new(4, 0.0))
    let tape = std.autograd.Tape.new()
    let w_init: Tensor[f32, 1] = std.tensor.from_vec([1.0])
    let w = std.autograd.watch("w", w_init)
    let wv: Tensor[f32, 1] = w.value()
    let _g = tape.backward(std.tensor.sum(wv))
    let _r = opt.step(tape)
    "ok"

fn clipping() -> Text:
    let w = std.autograd.watch("w", std.tensor.from_rows([[1.0, -2.0], [3.0, -4.0]]))
    let tape = std.autograd.Tape.new()
    let wv: Tensor[f32, 2, 2] = w.value()
    let loss = std.tensor.sum(wv * wv)
    let _g = tape.backward(loss)
    let norm = std.optim.clip_grad_norm(tape, 2.0, 0.0)
    let opt = std.optim.SGD.new(1.0)
    let _r = opt.step(tape)
    let p1: Tensor[f32, 2, 2] = w.value()

    let w2 = std.autograd.watch("w2", std.tensor.from_rows([[1.0, -2.0], [3.0, -4.0]]))
    let tape2 = std.autograd.Tape.new()
    let a2: Tensor[f32, 2, 2] = w2.value()
    let _g2 = tape2.backward(std.tensor.sum(a2 * a2))
    std.optim.clip_grad_value(tape2, 4.0)
    let opt2 = std.optim.SGD.new(1.0)
    let _r2 = opt2.step(tape2)
    let p2: Tensor[f32, 2, 2] = w2.value()
    f"{norm:.6f}|{fmt(std.tensor.to_vec(p1))}|{fmt(std.tensor.to_vec(p2))}"

fn clip_bad_norm() -> Text:
    let tape = std.autograd.Tape.new()
    let _n = std.optim.clip_grad_norm(tape, 0.0)
    "ok"

fn accumulate_vs_batch() -> Text:
    let x: Tensor[f32, 4, 2] = std.tensor.from_rows([[0.2, -0.1], [0.3, 0.4], [-0.5, 0.1], [0.6, -0.2]])
    let y: Tensor[f32, 4, 1] = std.tensor.from_rows([[0.5], [-0.3], [0.2], [0.8]])
    var wm: Tensor[f32, 2, 1] = std.tensor.from_rows([[0.1], [-0.2]])
    let wv = std.autograd.watch("w", wm)
    let opt = std.optim.SGD.new(0.5)
    let acc = std.optim.accumulate(4)
    var tape = std.autograd.Tape.new()
    let rows: List[List[Float]] = [[0.2, -0.1], [0.3, 0.4], [-0.5, 0.1], [0.6, -0.2]]
    let targets: List[List[Float]] = [[0.5], [-0.3], [0.2], [0.8]]
    for i in range(0, 4):
        let w_t: Tensor[f32, 2, 1] = wv.value()
        let xi: Tensor[f32, 1, 2] = std.tensor.from_rows([rows[i]])
        let yi: Tensor[f32, 1, 1] = std.tensor.from_rows([targets[i]])
        acc.backward(tape, std.autograd.mse(std.tensor.matmul(xi, w_t), yi))
    let ready = acc.ready()
    let report = opt.step(tape, None, acc)
    let w_after_acc: Tensor[f32, 2, 1] = wv.value()

    var wb: Tensor[f32, 2, 1] = std.tensor.from_rows([[0.1], [-0.2]])
    let wvb = std.autograd.watch("wb", wb)
    let optb = std.optim.SGD.new(0.5)
    let tape_b = std.autograd.Tape.new()
    let w_b: Tensor[f32, 2, 1] = wvb.value()
    let loss_b = std.autograd.mse(std.tensor.matmul(x, w_b), y)
    let gb = tape_b.backward(loss_b)
    let _rb = optb.step(tape_b)
    let w_after_batch: Tensor[f32, 2, 1] = wvb.value()
    let loss_val: f32 = std.tensor.sum(loss_b)
    f"{ready}|{report.step()}|{loss_val:.6f}|{fmt(std.tensor.to_vec(w_after_acc))}|{fmt(std.tensor.to_vec(w_after_batch))}"

fn accumulate_too_early() -> Text:
    let x: Tensor[f32, 1, 2] = std.tensor.from_rows([[1.0, 2.0]])
    let w = std.autograd.watch("w", std.tensor.from_rows([[0.5], [0.2]]))
    let opt = std.optim.SGD.new(0.1)
    let acc = std.optim.accumulate(4)
    var tape = std.autograd.Tape.new()
    for i in range(0, 3):
        tape = std.autograd.Tape.new()
        let wv: Tensor[f32, 2, 1] = w.value()
        acc.backward(tape, std.autograd.mse(std.tensor.matmul(x, wv), std.tensor.from_rows([[0.0]])))
    let _r = opt.step(tape, None, acc)
    "ok"

fn train_part1(n: Int) -> (Tensor[f32, 2, 1], Map[Text, Tensor[f32, 1]]):
    let x: Tensor[f32, 2, 2] = std.tensor.from_rows([[1.0, 0.5], [-0.5, 1.0]])
    let y: Tensor[f32, 2, 1] = std.tensor.from_rows([[0.3], [-0.1]])
    var w: Tensor[f32, 2, 1] = std.tensor.from_rows([[0.5], [-0.25]])
    let vw = std.autograd.watch("w", w)
    let opt = std.optim.AdamW.new(0.1, 0.9, 0.95, 0.00000001, 0.01)
    for t in range(0, n):
        let tape = std.autograd.Tape.new()
        let wt: Tensor[f32, 2, 1] = vw.value()
        let loss = std.autograd.mse(std.tensor.matmul(x, wt), y)
        let _g = tape.backward(loss)
        let _r = opt.step(tape, t)
        w = vw.value()
    (w, opt.state())

fn train_part2(w0: Tensor[f32, 2, 1], state: Map[Text, Tensor[f32, 1]], load: Bool, n: Int) -> Tensor[f32, 2, 1]:
    let x: Tensor[f32, 2, 2] = std.tensor.from_rows([[1.0, 0.5], [-0.5, 1.0]])
    let y: Tensor[f32, 2, 1] = std.tensor.from_rows([[0.3], [-0.1]])
    var w: Tensor[f32, 2, 1] = w0
    let vw = std.autograd.watch("w", w)
    let opt = std.optim.AdamW.new(0.1, 0.9, 0.95, 0.00000001, 0.01)
    if load:
        let _r = opt.load_state(state)
    for t in range(0, n):
        let tape = std.autograd.Tape.new()
        let wt: Tensor[f32, 2, 1] = vw.value()
        let loss = std.autograd.mse(std.tensor.matmul(x, wt), y)
        let _g = tape.backward(loss)
        let _r = opt.step(tape, t + 3)
        w = vw.value()
    w

fn bad_state() -> Text:
    let w = std.autograd.watch("wq", std.tensor.from_rows([[0.5, -0.25], [0.1, 0.3]]))
    let opt = std.optim.AdamW.new(0.1)
    let bad = std.optim.SGD.new(0.1)
    let m: Tensor[f32, 4, 8] = std.tensor.zeros()
    let _r = opt.load_state({"m:wq": m}).unwrap()
    "ok"

fn mixed_step(precision: Int, loss_scale: Float, big: Bool) -> Text:
    let x: Tensor[f32, 2, 2] = std.tensor.from_rows([[1.0, 0.5], [-0.5, 1.0]])
    let y: Tensor[f32, 2, 1] = std.tensor.from_rows([[0.3], [-0.1]])
    var wf: Tensor[f32, 2, 1] = std.tensor.from_rows([[0.5], [-0.25]])
    var w16f: Tensor[f16, 2, 1] = std.tensor.to_f16(wf)
    var wbf: Tensor[bf16, 2, 1] = std.tensor.to_bf16(wf)
    let vf = std.autograd.watch("wf", wf)
    let v16 = std.autograd.watch("w16", w16f)
    let vb = std.autograd.watch("wb", wbf)
    let optf = std.optim.AdamW.new(0.1, 0.9, 0.95, 0.00000001, 0.0, 1.0, True)
    let opt16 = std.optim.AdamW.new(0.1, 0.9, 0.95, 0.00000001, 0.0, loss_scale, True)
    let optb = std.optim.AdamW.new(0.1, 0.9, 0.95, 0.00000001, 0.0, 1.0, True)
    var scale: Float = 1.0
    if big:
        scale = 10000000000000000000000000000000000000000.0
    else:
        scale = loss_scale
    for t in range(0, 5):
        let tf = std.autograd.Tape.new()
        let a: Tensor[f32, 2, 1] = vf.value()
        let lf = std.autograd.mse(std.tensor.matmul(x, a), y) * scale
        let _gf = tf.backward(lf)
        if precision == 0:
            let _rf = optf.step(tf)
        else:
            wf = vf.value()

        let t16 = std.autograd.Tape.new()
        let a16: Tensor[f16, 2, 1] = v16.value()
        let l16 = std.autograd.mse(std.tensor.matmul(x, a16), y) * scale
        let _g16 = t16.backward(l16)
        if precision == 1:
            let _r16 = opt16.step(t16)
        else:
            w16f = v16.value()

        let tb = std.autograd.Tape.new()
        let ab: Tensor[bf16, 2, 1] = vb.value()
        let lb = std.autograd.mse(std.tensor.matmul(x, ab), y) * scale
        let _gb = tb.backward(lb)
        if precision == 2:
            let _rb = optb.step(tb)
        else:
            wbf = vb.value()
    let loss_f: f32 = std.tensor.sum(std.autograd.mse(std.tensor.matmul(x, wf), y))
    let loss_16: f32 = std.tensor.sum(std.autograd.mse(std.tensor.matmul(x, w16f), y))
    let loss_b: f32 = std.tensor.sum(std.autograd.mse(std.tensor.matmul(x, wbf), y))
    f"{loss_f:.6f}|{loss_16:.6f}|{loss_b:.6f}|{fmt(std.tensor.to_vec(wf))}|{fmt16(std.tensor.to_vec(w16f))}|{fmtbf(std.tensor.to_vec(wbf))}"
"#;

fn load(program: &str) -> Interp {
    let program = program
        .replace("W1_ROWS", W1_ROWS)
        .replace("W2_ROWS", W2_ROWS);
    let (ast, perrs) = telvax_parser::parse(&program);
    assert!(perrs.is_empty(), "parse: {perrs:?}");
    let (hir, diags) = telvax_hir::lower(&ast.unwrap());
    for d in &diags {
        let line = program[..d.span.start].matches("\n").count() + 1;
        eprintln!("line {line}: {}", d.message);
    }
    assert!(diags.is_empty());
    Interp::new(hir).unwrap()
}

fn interp() -> Interp {
    load(PROGRAM)
}

#[test]
fn adamw_matches_pytorch_after_five_steps() {
    let out = interp()
        .call("adamw_pytorch", vec![Value::Int(5), Value::Bool(true)])
        .unwrap()
        .to_string();
    let parts: Vec<&str> = out.split('|').collect();
    assert_eq!(parts[0], "0.085259", "AdamW loss: {out}");
    let ref_w1 = "0.927869,0.772500,0.545763,-0.503379,0.001002,-0.586628,-0.107772,-0.326423,-0.022481,0.780762,-0.289656,-0.495011,-0.505006,-0.442295,-0.499253,0.508068,0.823276,-0.207525,0.067546,-0.084465,-0.024595,0.617382,0.433660,0.592705,0.699413,0.704810,0.443399,0.231546,-0.325708,0.165968,-0.334911,0.542742,-0.731109,-0.544550,-0.230015,0.605662,0.360763,0.096867,0.335925,-0.034000,-0.342461,0.199891,-0.274974,0.027490,-0.206580,0.983597,-0.586666,-0.172073,-0.570582,-0.477138,-0.200589,-0.053740,-0.411030,0.571402,-0.357457,-0.499058,-0.737659,-0.222998,0.128854,0.238269,0.213810,0.891953,-0.189645,0.727114,0.752330,0.150791,0.877742,0.424000,0.365027,0.166525,-0.523163,0.450711,-0.309031,-0.056817,-0.208138,0.389518,0.446876,-0.377558,-0.537489,-0.504281,0.246608,0.117536,-0.321577,-0.206443,0.437401,0.432271,0.630575,-0.220963,0.018331,-0.018600,-0.615753,0.452472,-0.850178,-0.529171,0.319470,0.170530";
    let ref_w2 = "-0.964645,-0.108162,0.474646,-0.236012,-0.054736,0.144647,0.556241,-0.372274,-0.297498,-0.030852,0.365420,-0.194530,-0.146762,0.590416,-0.224386,-0.310306,-0.661680,0.214217,-0.417994,-0.103488,0.057865,0.177488,-0.263272,0.000775,-0.236323,0.313530,-0.031055,-0.000419,0.090060,-0.122680,0.430473,-0.106480,0.316831,0.532316,-0.658652,-0.561983,-0.279117,0.706184,0.436698,-0.073300,0.177461,-0.145895,-0.368748,0.115242,-0.108082,0.297482,-0.197724,0.183373";
    let ref_b2 = "-0.229923,0.164161,0.244990,-0.231038";
    for (i, expected) in [ref_w1, ref_w2, ref_b2].iter().enumerate() {
        let got: Vec<f64> = parts[i + 1]
            .split(',')
            .map(|x| x.parse().unwrap())
            .collect();
        let want: Vec<f64> = expected.split(',').map(|x| x.parse().unwrap()).collect();
        assert_eq!(got.len(), want.len());
        for (j, (a, b)) in got.iter().zip(&want).enumerate() {
            assert!(
                (a - b).abs() < 3e-4,
                "AdamW parity at part {i} index {j}: got {a:.6}, expected {b:.6}"
            );
        }
    }
    assert_eq!(parts[4], "9", "optimizer state slots: {out}");
    assert_eq!(parts[5], "5.000000");
}

#[test]
fn schedules_and_step_report() {
    let warmup = interp()
        .call("schedule_lrs", vec![Value::Int(0)])
        .unwrap()
        .to_string();
    assert_eq!(
        warmup,
        "0.000000,0.025000,0.050000,0.075000,0.100000,0.100000,0.100000,0.100000,0.100000,0.100000,0.100000",
        "warmup: {warmup}"
    );
    let cosine = interp()
        .call("schedule_lrs", vec![Value::Int(1)])
        .unwrap()
        .to_string();
    assert_eq!(
        cosine,
        "0.000000,0.050000,0.100000,0.096194,0.085355,0.069134,0.050000,0.030866,0.014645,0.003806,0.000000",
        "cosine: {cosine}"
    );
    let err = interp().call("schedule_requires_t", vec![]).unwrap_err();
    assert!(
        format!("{err}").contains("has a schedule attached; pass the step index"),
        "{err}"
    );
}

#[test]
fn clipping_exact_factor_and_clamp() {
    let out = interp().call("clipping", vec![]).unwrap().to_string();
    // grad = 2*[1,-2,3,-4] => norm = 2*sqrt(30) = 10.954451
    let parts: Vec<&str> = out.split('|').collect();
    assert_eq!(parts[0], "10.954451");
    let factor = 2.0 / 10.954451150103322;
    // SGD(lr=1) subtracts the clipped gradient: p = w - g * factor.
    let want: Vec<f64> = [1.0, -2.0, 3.0, -4.0]
        .iter()
        .map(|p| p - 2.0 * p * factor)
        .collect();
    let got: Vec<f64> = parts[1].split(',').map(|x| x.parse().unwrap()).collect();
    for (a, b) in got.iter().zip(&want) {
        assert!((a - b).abs() < 1e-5, "clip factor: {got:?} vs {want:?}");
    }
    assert_eq!(parts[2], "-1.000000,2.000000,-1.000000,0.000000");
    let err = interp().call("clip_bad_norm", vec![]).unwrap_err();
    assert!(
        format!("{err}").contains("max_norm must be positive, found 0"),
        "{err}"
    );
}

#[test]
fn accumulate_matches_full_batch() {
    let out = interp()
        .call("accumulate_vs_batch", vec![])
        .unwrap()
        .to_string();
    let parts: Vec<&str> = out.split('|').collect();
    assert_eq!(parts[0], "True");
    assert_eq!(parts[1], "1");
    assert_eq!(
        parts[3], parts[4],
        "accumulate(4) differs from one 4x batch: {out}"
    );
    let err = interp().call("accumulate_too_early", vec![]).unwrap_err();
    assert!(
        format!("{err}").contains("expected 4 backward calls before step, got 3"),
        "{err}"
    );
}

#[test]
fn state_round_trip_is_bit_identical() {
    let full = interp().call("train_part1", vec![Value::Int(5)]).unwrap();
    let Value::Tuple(full_items) = full else {
        panic!("expected tuple")
    };
    let Value::Tensor(ref full_w) = full_items[0] else {
        panic!("expected tensor")
    };
    let expected = full_w.to_f64_vec();

    let part = interp().call("train_part1", vec![Value::Int(3)]).unwrap();
    let Value::Tuple(part_items) = part else {
        panic!("expected tuple")
    };
    let (w3, state) = (part_items[0].clone(), part_items[1].clone());
    let resumed = interp()
        .call(
            "train_part2",
            vec![w3, state, Value::Bool(true), Value::Int(2)],
        )
        .unwrap();
    let Value::Tensor(ref rw) = resumed else {
        panic!("expected tensor")
    };
    for (j, (a, b)) in rw.to_f64_vec().iter().zip(&expected).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "resumed step {j} differs: {a} vs {b}"
        );
    }
    let err = interp().call("bad_state", vec![]).unwrap_err();
    assert!(
        format!("{err}")
            .contains("slot `m:wq` shape [4, 8] does not match parameter `wq` shape [2, 2]"),
        "{err}"
    );
}

#[test]
fn mixed_precision_master_weights_and_overflow() {
    let fp32 = interp()
        .call(
            "mixed_step",
            vec![Value::Int(0), Value::Float(1.0), Value::Bool(false)],
        )
        .unwrap()
        .to_string();
    let f16 = interp()
        .call(
            "mixed_step",
            vec![Value::Int(1), Value::Float(256.0), Value::Bool(false)],
        )
        .unwrap()
        .to_string();
    let bf16 = interp()
        .call(
            "mixed_step",
            vec![Value::Int(2), Value::Float(1.0), Value::Bool(false)],
        )
        .unwrap()
        .to_string();
    let p: Vec<&str> = fp32.split('|').collect();
    let a: Vec<&str> = f16.split('|').collect();
    let b: Vec<&str> = bf16.split('|').collect();
    for (name, other) in [("f16", a), ("bf16", b)] {
        let l0: f64 = p[0].parse().unwrap();
        let l: f64 = other[0].parse().unwrap();
        assert!((l - l0).abs() < 8e-3, "{name} loss {l} vs fp32 {l0}");
        let w0: Vec<f64> = p[3].split(',').map(|x| x.parse().unwrap()).collect();
        let w: Vec<f64> = other[if name == "f16" { 4 } else { 5 }]
            .split(',')
            .map(|x| x.parse().unwrap())
            .collect();
        for (j, (x, y)) in w.iter().zip(&w0).enumerate() {
            assert!((x - y).abs() < 2e-3, "{name} param[{j}] {x} vs fp32 {y}");
        }
    }
    let err = interp()
        .call(
            "mixed_step",
            vec![Value::Int(1), Value::Float(256.0), Value::Bool(true)],
        )
        .unwrap_err();
    assert!(
        format!("{err}")
            .contains("loss scale overflow in parameter `w16` (inf/nan); reduce loss_scale"),
        "{err}"
    );
}
