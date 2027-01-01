use serde_json::json;
use std::sync::Arc;
use telvax_runtime::{Interp, Value, embed_text};

fn load(src: &str) -> Interp {
    let (ast, perrs) = telvax_parser::parse(src);
    assert!(perrs.is_empty(), "parse: {perrs:?}");
    let (hir, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(
        diags.is_empty(),
        "check: {:?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    Interp::new(hir).expect("globals should initialise")
}

fn run(src: &str, f: &str, args: Vec<Value>) -> Value {
    load(src)
        .call(f, args)
        .unwrap_or_else(|e| panic!("runtime error: {e}"))
}

fn int(v: Value) -> i64 {
    match v {
        Value::Int(i) => i,
        other => panic!("expected int, got {other:?}"),
    }
}

fn float(v: Value) -> f64 {
    match v {
        Value::Float(x) => x,
        other => panic!("expected float, got {other:?}"),
    }
}

fn text(v: Value) -> String {
    match v {
        Value::Str(s) => s.to_string(),
        other => panic!("expected string, got {other:?}"),
    }
}

#[test]
fn rfc0039_imported_std_names_run() {
    let src = r#"
from std.time import duration
use std.math.*

fn f() -> Int:
    let d = duration(5.0)
    gcd(12, 8) + int(d.seconds()) - 5
"#;
    assert_eq!(int(run(src, "f", vec![])), 4);
}

#[test]
fn rfc0040_time_operators() {
    let src = r#"
fn next_day(d: Date) -> Date:
    d + 2

fn prev_day(d: Date) -> Date:
    d - 1

fn shifted(t: Timestamp, seconds: Float) -> Timestamp:
    t + std.time.duration(seconds)

fn earlier(t: Timestamp, seconds: Float) -> Timestamp:
    t - std.time.duration(seconds)

fn longer(a: Float, b: Float) -> Float:
    let x = std.time.duration(a)
    let y = std.time.duration(b)
    (x + y).seconds()

fn shorter(a: Float, b: Float) -> Float:
    let x = std.time.duration(a)
    let y = std.time.duration(b)
    (x - y).seconds()

fn ordered(a: Float, b: Float) -> Bool:
    std.time.duration(a) < std.time.duration(b)

fn equal(a: Float, b: Float) -> Bool:
    std.time.duration(a) == std.time.duration(b)

fn dates_ordered(a: Date, b: Date) -> Bool:
    a < b

fn stamps_equal(a: Timestamp, b: Timestamp) -> Bool:
    a == b

fn shifted_float(t: Float, seconds: Float) -> Float:
    std.time.add(t, std.time.duration(seconds))

fn subtract_float(t: Float, seconds: Float) -> Float:
    std.time.sub(t, std.time.duration(seconds))
"#;
    let i = load(src);
    let call = |f: &str, args| i.call(f, args).unwrap();
    let boolean = |v: Value| match v {
        Value::Bool(b) => b,
        other => panic!("expected a bool, got {other:?}"),
    };
    assert_eq!(
        text(call("next_day", vec![Value::str("2026-12-03")])),
        "2026-12-05"
    );
    assert_eq!(
        text(call("prev_day", vec![Value::str("2026-12-03")])),
        "2026-12-02"
    );
    assert_eq!(
        text(call(
            "shifted",
            vec![Value::str("2026-12-03T12:00:00Z"), Value::Float(3600.0)]
        )),
        "2026-12-03T13:00:00Z"
    );
    assert_eq!(
        text(call(
            "earlier",
            vec![Value::str("2026-12-03T12:00:00Z"), Value::Float(3600.0)]
        )),
        "2026-12-03T11:00:00Z"
    );
    assert_eq!(
        float(call("longer", vec![Value::Float(5.0), Value::Float(2.0)])),
        7.0
    );
    assert_eq!(
        float(call("shorter", vec![Value::Float(5.0), Value::Float(2.0)])),
        3.0
    );
    assert!(boolean(call(
        "ordered",
        vec![Value::Float(1.0), Value::Float(2.0)]
    )));
    assert!(boolean(call(
        "equal",
        vec![Value::Float(2.0), Value::Float(2.0)]
    )));
    assert!(!boolean(call(
        "equal",
        vec![Value::Float(2.0), Value::Float(3.0)]
    )));
    assert!(boolean(call(
        "dates_ordered",
        vec![Value::str("2026-01-01"), Value::str("2026-02-01")]
    )));
    assert!(boolean(call(
        "stamps_equal",
        vec![
            Value::str("2026-01-01T00:00:00Z"),
            Value::str("2026-01-01T00:00:00Z")
        ]
    )));
    assert_eq!(
        float(call(
            "shifted_float",
            vec![Value::Float(100.0), Value::Float(5.0)]
        )),
        105.0
    );
    assert_eq!(
        float(call(
            "subtract_float",
            vec![Value::Float(100.0), Value::Float(5.0)]
        )),
        95.0
    );
    // The ISO text, and therefore the JSON form of a date or a timestamp, is unchanged.
    assert_eq!(
        Value::str("2026-12-05").to_json(),
        serde_json::Value::String("2026-12-05".to_string())
    );
}

#[test]
fn arithmetic_and_recursion() {
    let src = r#"
fn fib(n: i32) -> i32:
    if n < 2:
        return n
    fib(n - 1) + fib(n - 2)
"#;
    assert_eq!(int(run(src, "fib", vec![Value::Int(15)])), 610);
    assert_eq!(
        int(run(
            r#"
fn f() -> i32:
    2 + 3 * 4 - 10 / 5 % 3
"#,
            "f",
            vec![]
        )),
        12
    );
    assert_eq!(
        int(run(
            r#"
fn f() -> i32:
    -3
"#,
            "f",
            vec![]
        )),
        -3
    );
}

#[test]
fn floats_and_literal_adaptation() {
    let v = run(
        r#"
fn f(a: f32) -> f32:
    a * 2 + 0.5
"#,
        "f",
        vec![Value::Float(1.25)],
    );
    assert!(
        matches!(v, Value::Float(x) if (x - 3.0).abs() < 1e-9),
        "{v:?}"
    );
}

#[test]
fn let_blocks_and_early_return() {
    let src = r#"
fn f(x: i32) -> i32:
    let y = x + 1
    if y > 5:
        return 100
    let w = y * 2
    w + 1
"#;
    assert_eq!(int(run(src, "f", vec![Value::Int(1)])), 5);
    assert_eq!(int(run(src, "f", vec![Value::Int(9)])), 100);
}

#[test]
fn pipes_and_strings() {
    let src = r#"
fn shout(s: Text) -> Text:
    s + "!"

fn f(s: Text) -> Text:
    s |> std.text.clean_whitespace() |> std.text.truncate(11) |> shout() |> std.text.uppercase()
"#;
    assert_eq!(
        text(run(src, "f", vec![Value::str("  hello    big   world  ")])),
        "HELLO BIG W!"
    );
}

#[test]
fn fstrings() {
    let src = r#"
fn f(n: i32, s: Text) -> Text:
    f"{s}: {n + 1} \"ok\""
"#;
    assert_eq!(
        text(run(src, "f", vec![Value::Int(1), Value::str("n")])),
        "n: 2 \"ok\""
    );
}

#[test]
fn iterators_and_closures() {
    let src = r#"
fn f(v: List[i32], k: i32) -> Text:
    v |> std.iter.filter(x => x > 1) |> std.iter.map(x => f"{x * k}") |> std.text.join("-")
"#;
    let v = Value::vec(vec![Value::Int(1), Value::Int(2), Value::Int(3)]);
    assert_eq!(text(run(src, "f", vec![v, Value::Int(10)])), "20-30");
}

// #583: `List.slice` is a method the checker knows and the runtime must dispatch.
#[test]
fn list_slice_method_runs_like_std_iter_slice() {
    let src = r#"
fn f(xs: List[Float]) -> List[Float]:
    xs.slice(1, 3)
"#;
    let xs = Value::vec(vec![
        Value::Float(1.0),
        Value::Float(2.0),
        Value::Float(3.0),
        Value::Float(4.0),
    ]);
    assert_eq!(run(src, "f", vec![xs]).to_json(), json!([2.0, 3.0]));
}

#[test]
fn slice_on_floats_from_a_model_output_runs() {
    let src = r#"
fn f() -> List[Float]:
    let v = std.onnx.floats([1.0, 2.0, 3.0, 4.0], [4])
    let flat = v.floats()
    flat.slice(0, 2)
"#;
    assert_eq!(run(src, "f", vec![]).to_json(), json!([1.0, 2.0]));
}

#[test]
fn structs_and_fields() {
    let src = r#"
type P:
    x: i32
    name: Text

fn f() -> Text:
    let p = P(name: "a", x: 4)
    f"{p.name}{p.x}"
"#;
    assert_eq!(text(run(src, "f", vec![])), "a4");
}

#[test]
fn short_circuit_avoids_errors() {
    let src = r#"
fn f(d: i32) -> Bool:
    d != 0 and 10 / d > 1
"#;
    assert!(matches!(
        run(src, "f", vec![Value::Int(0)]),
        Value::Bool(false)
    ));
    assert!(matches!(
        run(src, "f", vec![Value::Int(2)]),
        Value::Bool(true)
    ));
}

#[test]
fn runtime_errors_are_reported_not_panics() {
    let div = load(
        r#"
fn f(d: i32) -> i32:
    1 / d
"#,
    );
    assert!(
        div.call("f", vec![Value::Int(0)])
            .unwrap_err()
            .message
            .contains("division by zero")
    );
    let ovf = load(
        r#"
fn f(a: Int) -> Int:
    a * a
"#,
    );
    assert!(
        ovf.call("f", vec![Value::Int(i64::MAX)])
            .unwrap_err()
            .message
            .contains("overflow")
    );
    let rec = load(
        r#"
fn f(n: i32) -> i32:
    f(n + 1)
"#,
    );
    assert!(
        rec.call("f", vec![Value::Int(0)])
            .unwrap_err()
            .message
            .contains("stack overflow")
    );
    assert!(div.call("nope", vec![]).is_err());
}

#[test]
fn globals_are_evaluated_once_in_order() {
    let src = r#"
let a = 2
let b = a * 21

fn f() -> i32:
    b
"#;
    assert_eq!(int(run(src, "f", vec![])), 42);
}

#[test]
fn endpoint_results_and_errors() {
    let src = r#"
import std.http.Status

type In:
    n: i32

type Out:
    double: i32

@endpoint(POST, "/d")
fn d(p: In) -> Result[Out, Status]:
    if p.n < 0:
        return Err(Status.BadRequest("negative"))
    Ok(Out(double: p.n * 2))
"#;
    let i = load(src);
    assert_eq!(i.endpoint_names(), ["d"]);
    assert_eq!(
        i.call_endpoint("d", &json!({"n": 4})).unwrap(),
        json!({"double": 8})
    );
    let e = i.call_endpoint("d", &json!({"n": -1})).unwrap_err();
    assert_eq!((e.status, e.message.as_str()), (400, "negative"));
    assert_eq!(
        i.call_endpoint("d", &json!({"n": "x"})).unwrap_err().status,
        400
    );
    assert_eq!(i.call_endpoint("nope", &json!({})).unwrap_err().status, 500);
}

#[test]
fn a_runtime_error_in_an_endpoint_is_for_the_log_not_for_the_client() {
    let src = r#"
import std.http.Status

@endpoint(GET, "/boom")
fn boom() -> Result[Int, Status]:
    let xs: List[Int] = []
    Ok(xs[3])

@endpoint(GET, "/chosen")
fn chosen() -> Result[Int, Status]:
    Err(Status.Internal("the cache is down"))
"#;
    let i = load(src);
    let none = Default::default();
    let req = telvax_runtime::RequestInfo::default();
    let e = i
        .call_endpoint_reply("boom", &none, &json!(null), &req)
        .unwrap_err();
    assert_eq!(
        (e.status, e.message.as_str()),
        (500, "Internal server error")
    );
    assert!(
        e.log.unwrap().contains("index out of bounds"),
        "the reason goes to the log"
    );
    let e = i
        .call_endpoint_reply("chosen", &none, &json!(null), &req)
        .unwrap_err();
    assert_eq!((e.status, e.message.as_str()), (500, "the cache is down"));
    assert!(e.log.is_none());
}

#[test]
fn endpoint_path_parameters_reach_their_arguments() {
    let src = r#"
import std.http.Status

type Note:
    text: Text

type Out:
    line: Text

@endpoint(POST, "/jobs/{id}/notes/{n}")
fn add(id: Text, n: i32, p: Note) -> Result[Out, Status]:
    if n < 0:
        return Err(Status.BadRequest("negative"))
    Ok(Out(line: id + ":" + std.text.to_text(n) + ":" + p.text))
"#;
    let i = load(src);
    let params = std::collections::BTreeMap::from([
        ("id".to_string(), json!("j7")),
        ("n".to_string(), json!(3)),
    ]);
    assert_eq!(
        i.call_endpoint_with("add", &params, &json!({"text": "hi"}))
            .unwrap(),
        json!({"line": "j7:3:hi"})
    );
    let mut bad = params.clone();
    bad.insert("n".to_string(), json!(-1));
    let e = i
        .call_endpoint_with("add", &bad, &json!({"text": "hi"}))
        .unwrap_err();
    assert_eq!((e.status, e.message.as_str()), (400, "negative"));
    // A missing path value is a server error, not a bad request.
    let e = i
        .call_endpoint_with("add", &Default::default(), &json!({"text": "hi"}))
        .unwrap_err();
    assert_eq!(e.status, 500);
}

#[test]
fn an_endpoint_can_read_the_request() {
    let src = r#"
import std.http.Request
import std.http.Status

type Out:
    who: Text

@endpoint(DELETE, "/v1/cache")
fn clear(req: Request) -> Result[Out, Status]:
    match req.header("X-Admin-Token"):
        case Some(t):
            Ok(Out(who: req.method() + " " + req.path() + " " + t))
        case None:
            Err(Status.Unauthorized("invalid token"))
"#;
    let i = load(src);
    let none = std::collections::BTreeMap::new();
    let req = telvax_runtime::RequestInfo {
        method: "DELETE".into(),
        path: "/v1/cache".into(),
        headers: vec![("x-admin-token".into(), "s3".into())],
        ..Default::default()
    };
    assert_eq!(
        i.call_endpoint_as("clear", &none, &json!(null), &req)
            .unwrap(),
        json!({"who": "DELETE /v1/cache s3"})
    );
    let e = i
        .call_endpoint_as(
            "clear",
            &none,
            &json!(null),
            &telvax_runtime::RequestInfo::default(),
        )
        .unwrap_err();
    assert_eq!((e.status, e.message.as_str()), (401, "invalid token"));
}

#[test]
fn an_endpoint_can_choose_the_status_and_headers() {
    let src = r#"
import std.http.Request
import std.http.Response
import std.http.Status

type Accepted:
    job_id: Text

type Code:
    n: i32

@endpoint(POST, "/jobs")
fn submit(c: Code) -> Result[Response, Status]:
    Ok(Response.new(Accepted(job_id: "1"))
        .status(c.n)
        .header("Location", "/v1/results/1")
        .header("location", "/v2/results/1"))

@endpoint(GET, "/plain")
fn plain() -> Result[Accepted, Status]:
    Ok(Accepted(job_id: "2"))

@endpoint(GET, "/bare")
fn bare() -> Result[Response, Status]:
    Ok(Response.new(Accepted(job_id: "3")))
"#;
    let i = load(src);
    let none = std::collections::BTreeMap::new();
    let req = telvax_runtime::RequestInfo::default();
    let r = i
        .call_endpoint_reply("submit", &none, &json!({"n": 202}), &req)
        .unwrap();
    assert_eq!(r.status, 202);
    assert_eq!(r.headers, [("location".into(), "/v2/results/1".into())]);
    assert_eq!(r.body, json!({"job_id": "1"}));

    let r = i
        .call_endpoint_reply("plain", &none, &json!(null), &req)
        .unwrap();
    assert_eq!((r.status, r.headers.len()), (200, 0));
    let r = i
        .call_endpoint_reply("bare", &none, &json!(null), &req)
        .unwrap();
    assert_eq!((r.status, r.body), (200, json!({"job_id": "3"})));

    // The old entry points keep giving only the body.
    assert_eq!(
        i.call_endpoint("submit", &json!({"n": 201})).unwrap(),
        json!({"job_id": "1"})
    );
    for bad in [99, 600, -1] {
        let e = i.call_endpoint("submit", &json!({ "n": bad })).unwrap_err();
        assert_eq!(e.status, 500, "{bad}");
        assert!(e.message.contains("from 100 to 599"), "{}", e.message);
    }
}

#[test]
fn a_top_level_list_and_map_are_shared_by_concurrent_requests() {
    let src = r#"
let hits: List[Text] = []
let last_seen: Map[Text, f64] = {}

type Who:
    name: Text

type Count:
    n: u64

@endpoint(POST, "/hit")
fn hit(w: Who) -> Result[Count, Text]:
    hits.push(w.name)
    last_seen.insert(w.name, std.time.now())
    Ok(Count(n: last_seen.len()))

@endpoint(GET, "/total")
fn total() -> Result[Count, Text]:
    Ok(Count(n: hits.len()))
"#;
    let i = Arc::new(load(src));
    let threads: Vec<_> = (0..8)
        .map(|t| {
            let i = i.clone();
            std::thread::spawn(move || {
                for k in 0..50 {
                    let name = format!("u{}", (t * 50 + k) % 100);
                    i.call_endpoint("hit", &json!({ "name": name })).unwrap();
                }
            })
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
    // Every push and every insert landed: 400 calls over 100 distinct names.
    let n = i.call_endpoint("hit", &json!({"name": "u0"})).unwrap();
    assert_eq!(n, json!({"n": 100}));
    let total = i.call_endpoint("total", &json!(null)).unwrap();
    assert_eq!(total, json!({"n": 401}));
}

#[test]
fn text_is_normalized_and_cleaned() {
    let src = r##"
fn nfd_len(s: Text) -> u64:
    std.text.normalize(s, "NFD").chars().len()

fn nfc_len(s: Text) -> u64:
    std.text.normalize(s, "NFC").chars().len()

fn compat(s: Text) -> Text:
    std.text.normalize(s, "NFKC")

fn plain(s: Text) -> Text:
    std.text.strip_accents(s)

fn punctuation_free(s: Text) -> Text:
    std.text.remove_chars(s, "!\"#$%&'()*+,-./:;<=>?@[]^_`{|}~")

fn bad_form(s: Text) -> Text:
    std.text.normalize(s, "NFX")
"##;
    let i = load(src);
    let call = |f: &str, s: &str| i.call(f, vec![Value::str(s)]).unwrap();
    assert_eq!(call("nfd_len", "ação").to_string(), "6");
    assert_eq!(call("nfc_len", "a\u{0303}").to_string(), "1");
    assert_eq!(call("compat", "ﬁ ①").to_string(), "fi 1");
    assert_eq!(call("plain", "ação, é à").to_string(), "acao, e a");
    assert_eq!(
        call("punctuation_free", "Good, really-good! (yes)").to_string(),
        "Good reallygood yes"
    );
    let e = i.call("bad_form", vec![Value::str("x")]).unwrap_err();
    assert!(
        e.to_string().contains("unknown normalization form `NFX`"),
        "{e}"
    );
}

#[test]
fn tensors_round_trip_through_json() {
    let src = r#"
type T:
    v: Tensor[f32, 2, 2]

@endpoint(POST, "/t")
fn t(p: T) -> Result[T, Text]:
    Ok(p)
"#;
    let i = load(src);
    let body = json!({"v": [[1.0, 2.0], [3.0, 4.0]]});
    assert_eq!(i.call_endpoint("t", &body).unwrap(), body);
    assert_eq!(
        i.call_endpoint("t", &json!({"v": [[1.0], [3.0, 4.0]]}))
            .unwrap_err()
            .status,
        400
    );
}

#[test]
fn embeddings_are_deterministic_and_similarity_aware() {
    let a = embed_text("tensors have a static shape");
    let b = embed_text("a tensor has static shapes and tensors");
    let c = embed_text("completely unrelated banana bread");
    assert_eq!(a.len(), 768);
    assert_eq!(a, embed_text("tensors have a static shape"));
    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(p, q)| p * q).sum::<f32>();
    assert!((dot(&a, &a) - 1.0).abs() < 1e-4);
    assert!(dot(&a, &b) > dot(&a, &c));
}

#[test]
fn rag_example_end_to_end() {
    let src = include_str!("../../examples/rag-service.tvx");
    let i = load(src);
    let db = i.db_for("postgresql://localhost:5432/vectors").unwrap();
    for (id, text) in [
        (
            "t1",
            "Tensors in Telvax carry a static shape checked at compile time",
        ),
        (
            "p1",
            "The pipeline operator composes functions left to right",
        ),
        ("b1", "Banana bread needs ripe bananas"),
    ] {
        db.insert("knowledge_base", id, text, embed_text(text))
            .unwrap();
    }

    let out = i
        .call_endpoint(
            "handle_rag",
            &json!({"query": "how are tensor shapes checked", "top_k": 2}),
        )
        .unwrap();
    let ctx = out["retrieved_context"].as_array().unwrap();
    assert_eq!(ctx.len(), 2);
    assert!(
        ctx[0].as_str().unwrap().starts_with("Tensors in Telvax"),
        "{ctx:?}"
    );
    assert_eq!(out["query"], "how are tensor shapes checked");
    assert!(
        out["answer"]
            .as_str()
            .unwrap()
            .contains("how are tensor shapes checked"),
        "{out}"
    );

    let e = i
        .call_endpoint("handle_rag", &json!({"query": "", "top_k": 1}))
        .unwrap_err();
    assert_eq!(
        (e.status, e.message.as_str()),
        (400, "Query string cannot be empty.")
    );
}

#[test]
fn print_goes_to_the_configured_output() {
    use std::sync::{Arc, Mutex};
    struct Sink(Arc<Mutex<Vec<u8>>>);
    impl std::io::Write for Sink {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let buf = Arc::new(Mutex::new(Vec::new()));
    let i = load(
        r#"
fn main() -> i32:
    std.io.print("a")
    print("b")
    print(2 in {1, 2, 3})
    print({1, 2}.len())
    print("x", 1, True)
    0
"#,
    );
    i.set_output(Sink(buf.clone()));
    i.call("main", vec![]).unwrap();
    assert_eq!(
        String::from_utf8(buf.lock().unwrap().clone()).unwrap(),
        "ab\nTrue\n2\nx 1 True\n"
    );
}

#[test]
fn a_bare_assignment_runs_as_a_declaration() {
    let src = r#"
fn f(n: Int) -> Int:
    var total = 0
    xs = std.iter.range(n)
    for i in xs:
        total += i
    total
"#;
    assert_eq!(int(run(src, "f", vec![Value::Int(10)])), 45);
}

#[test]
fn sets_from_comprehensions_and_empty_shortcut() {
    let src = r#"
fn work(n: Int) -> Text:
    let xs = std.iter.range(n)
    let s: Set[Int] = set()
    for x in xs:
        s.insert(x)
    let even = {x * 2 for x in xs if x % 2 == 0}
    f"{len(s)} {len(even)} {evens_are_even(even)}"

fn evens_are_even(s: Set[Int]) -> Bool:
    for x in s:
        if x % 2 != 0:
            return False
    True
"#;
    let got = text(run(src, "work", vec![Value::Int(10)]));
    assert!(got.starts_with("10 5 "), "{got}");
    assert!(got.ends_with("True"), "{got}");
}

#[test]
fn the_common_helpers_need_no_prefix() {
    let src = r#"
fn lengths() -> Text:
    let s: Set[Int] = {1, 2}
    let m: Map[Text, Int] = {"a": 1, "b": 2}
    f"{len([1, 2, 3])} {len(s)} {len("abc")} {len(m)} {str(True)} {int(12.7)} {float(2)}"
"#;
    assert_eq!(text(run(src, "lengths", vec![])), "3 2 3 2 True 12 2.0");
}

#[test]
fn mutation_and_while() {
    let src = r#"
fn sum(n: i32) -> i32:
    var i = 0
    var s = 0
    while i < n:
        s += i
        i += 1
    s
"#;
    assert_eq!(int(run(src, "sum", vec![Value::Int(10)])), 45);
    assert_eq!(int(run(src, "sum", vec![Value::Int(0)])), 0);
    let early = r#"
fn f() -> i32:
    var i = 0
    while True:
        if i == 7:
            return i * 2
        i += 1
    0
"#;
    assert_eq!(int(run(early, "f", vec![])), 14);
    let strs = r#"
fn f() -> Text:
    var s = ""
    var i = 0
    while i < 3:
        s = s + f"{i},"
        i += 1
    s
"#;
    assert_eq!(text(run(strs, "f", vec![])), "0,1,2,");
}

#[test]
fn for_loops_over_ranges_and_vectors() {
    let src = r#"
fn tri(n: i32) -> i32:
    var s = 0

    for i in range(n):
        s += i

    s

fn incl(n: i32) -> i32:
    var s = 0
    for i in range(1, n + 1):
        s += i
    s

fn dot(a: List[i32], b: List[i32]) -> i32:
    var s = 0
    for i in range(std.iter.count(a)):
        s += a[i] * b[i]
    s

fn total(v: List[Float]) -> Float:
    var s = 0.0
    for x in v:
        s += x
    s

fn find(v: List[i32], t: i32) -> i32:
    var idx = 0
    for x in v:
        if x == t:
            return idx
        idx += 1
    0 - 1

fn nested(n: i32) -> i32:
    var c = 0
    for i in range(n):
        for j in range(i):
            c += j
    c

fn empty(n: i32) -> i32:
    var c = 0
    for i in range(5, n):
        c += 1
    c
"#;
    let ints = |v: &[i64]| Value::vec(v.iter().map(|&i| Value::Int(i)).collect());
    assert_eq!(int(run(src, "tri", vec![Value::Int(5)])), 10);
    assert_eq!(int(run(src, "incl", vec![Value::Int(5)])), 15);
    assert_eq!(
        int(run(src, "dot", vec![ints(&[1, 2, 3]), ints(&[4, 5, 6])])),
        32
    );
    assert_eq!(
        int(run(src, "find", vec![ints(&[5, 6, 7]), Value::Int(7)])),
        2
    );
    assert_eq!(
        int(run(src, "find", vec![ints(&[5, 6, 7]), Value::Int(9)])),
        -1
    );
    assert_eq!(int(run(src, "nested", vec![Value::Int(4)])), 4);
    assert_eq!(int(run(src, "empty", vec![Value::Int(3)])), 0);
    let floats = Value::vec(vec![Value::Float(1.5), Value::Float(2.0)]);
    assert!(matches!(run(src, "total", vec![floats]), Value::Float(x) if x == 3.5));
}

#[test]
fn arrays_indexing_and_bounds_errors() {
    let src = r#"
fn f(i: i32) -> i32:
    let v = [10, 20, 30]
    v[i]

fn g() -> i32:
    [[1, 2], [3, 4]][1][0]
"#;
    assert_eq!(int(run(src, "f", vec![Value::Int(2)])), 30);
    assert_eq!(int(run(src, "g", vec![])), 3);
    let i = load(src);
    let e = i.call("f", vec![Value::Int(3)]).unwrap_err();
    assert!(
        e.message
            .contains("index out of bounds: the length is 3 but the index is 3"),
        "{e}"
    );
    assert!(
        i.call("f", vec![Value::Int(-4)])
            .unwrap_err()
            .message
            .contains("out of bounds")
    );
    // A negative index counts from the end.
    assert_eq!(int(i.call("f", vec![Value::Int(-1)]).unwrap()), 30);
}

#[test]
fn a_range_ending_at_the_integer_limit_does_not_overflow() {
    let src = r#"
fn f() -> Int:
    let hi: Int = 9223372036854775807
    var c: Int = 0
    for i in range(hi - 2, hi):
        c += 1
    c
"#;
    assert_eq!(int(run(src, "f", vec![])), 2);
}

#[test]
fn assignment_to_vector_elements_and_struct_fields() {
    let src = r#"
type P:
    x: i32
    name: Text
    tags: List[i32]

type W:
    p: P
    n: i32

fn elems() -> i32:
    var v = [1, 2, 3]
    v[0] = 10
    v[2] += v[0]
    v[1] *= 5
    v[0] + v[1] + v[2]

fn fields() -> Text:
    var p = P(x: 1, name: "a", tags: [7, 8])
    p.x = 5
    p.x += 1
    p.name = p.name + "!"
    p.tags[1] = p.x
    f"{p.name}{p.x}{p.tags[0]}{p.tags[1]}"

fn nested() -> i32:
    var w = W(p: P(x: 1, name: "n", tags: [0, 0]), n: 2)
    w.p.x = 40
    w.p.tags[0] = 2
    w.n = 7
    w.p.x + w.p.tags[0] + w.n

fn grid() -> i32:
    var g = [[1, 2], [3, 4]]
    g[1][0] = 9
    g[0][1] += g[1][0]
    g[1][0] * 100 + g[0][1]

fn fill(v: List[i32], x: i32):
    v[0] = x
    v[1] = x * 2

fn via_param() -> i32:
    let v = [0, 0]
    fill(v, 4)
    v[0] + v[1]

fn value_semantics() -> i32:
    var a = P(x: 1, name: "a", tags: [])
    let b = a
    a.x = 99
    b.x

fn reference_semantics() -> i32:
    var a = [1, 2]
    let b = a
    a[0] = 50
    b[0]

fn loop_writes() -> i32:
    var v = [0, 0, 0, 0]
    for i in range(4):
        v[i] = i * i
    var s = 0
    for x in v:
        s += x
    s

fn mut_param_scalar(n: i32) -> i32:
    n += 1
    n * 2
"#;
    assert_eq!(int(run(src, "elems", vec![])), 10 + 10 + 13);
    assert_eq!(
        text(run(src, "fields", vec![])),
        "a!6".to_string() + "7" + "6"
    );
    assert_eq!(int(run(src, "nested", vec![])), 49);
    assert_eq!(int(run(src, "grid", vec![])), 900 + 11);
    assert_eq!(
        int(run(src, "via_param", vec![])),
        12,
        "Vec is passed by reference"
    );
    assert_eq!(
        int(run(src, "value_semantics", vec![])),
        1,
        "structs are copied"
    );
    assert_eq!(
        int(run(src, "reference_semantics", vec![])),
        50,
        "Vec copies share elements"
    );
    assert_eq!(int(run(src, "loop_writes", vec![])), 14);
    assert_eq!(int(run(src, "mut_param_scalar", vec![Value::Int(3)])), 8);
}

#[test]
fn assignment_bounds_errors() {
    let i = load(
        r#"
fn f(k: i32):
    var v = [1, 2]
    v[k] = 5

fn g():
    var v = [[1], [2]]
    v[1][3] = 0
"#,
    );
    assert!(
        i.call("f", vec![Value::Int(2)])
            .unwrap_err()
            .message
            .contains("out of bounds: the length is 2 but the index is 2")
    );
    assert!(i.call("f", vec![Value::Int(-3)]).is_err());
    assert!(
        i.call("g", vec![])
            .unwrap_err()
            .message
            .contains("out of bounds")
    );
    assert!(i.call("f", vec![Value::Int(1)]).is_ok());
}

#[test]
fn a_step_limit_stops_runaway_programs() {
    let i = load(
        r#"
fn spin() -> i32:
    var n = 0
    while True:
        n += 1
    n

fn quick() -> i32:
    1 + 1
"#,
    );
    i.set_step_limit(10_000);
    let e = i.call("spin", vec![]).unwrap_err();
    assert!(e.message.contains("step limit"), "{e}");
    i.set_step_limit(10_000);
    assert_eq!(
        int(i.call("quick", vec![]).unwrap()),
        2,
        "a fresh budget runs normal code"
    );
}

#[test]
fn deep_recursion_works_on_a_small_thread_stack_and_runaway_recursion_is_an_error() {
    let src = r#"
fn sum(n: Int) -> Int:
    if n == 0:
        0
    else:
        n + sum(n - 1)

fn forever(n: Int) -> Int:
    forever(n + 1)
"#;
    let i = std::sync::Arc::new(load(src));
    let worker = i.clone();
    // A 256 KiB thread would overflow after a few hundred native frames without stack growth.
    let handle = std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(move || {
            let deep = worker.call("sum", vec![Value::Int(1500)]).unwrap();
            let runaway = worker.call("forever", vec![Value::Int(0)]).unwrap_err();
            (int(deep), runaway.message)
        })
        .unwrap();
    let (deep, runaway) = handle.join().expect("no native stack overflow");
    assert_eq!(deep, 1500 * 1501 / 2);
    assert!(runaway.contains("stack overflow"), "{runaway}");
}

#[test]
fn top_level_functions_are_values() {
    let src = r#"
fn double(x: Int) -> Int:
    x * 2

fn apply_all(v: List[Int]) -> List[Int]:
    std.iter.map(v, double)

fn total(v: List[Int]) -> Int:
    var s = 0
    for x in apply_all(v):
        s += x
    s
"#;
    let v = Value::vec((1..=4).map(Value::Int).collect());
    assert_eq!(int(run(src, "total", vec![v])), 20);
}

#[test]
fn dist_map_spreads_work_over_threads_and_keeps_order() {
    let src = r#"
fn square(x: Int) -> Int:
    x * x

fn all(v: List[Int]) -> List[Int]:
    std.dist.map(v, square)

fn fails(x: Int) -> Int:
    10 / x

fn bad(v: List[Int]) -> List[Int]:
    std.dist.map(v, fails)
"#;
    let i = load(src);
    let input = Value::vec((0..200).map(Value::Int).collect());
    let Value::Vec(out) = i.call("all", vec![input]).unwrap() else {
        panic!()
    };
    let squares: Vec<i64> = out.snapshot().iter().map(|v| int(v.clone())).collect();
    assert_eq!(squares, (0..200).map(|x| x * x).collect::<Vec<_>>());
    // An error in any call fails the whole map.
    let e = i
        .call("bad", vec![Value::vec(vec![Value::Int(5), Value::Int(0)])])
        .unwrap_err();
    assert!(e.message.contains("division by zero"), "{e}");
}

#[test]
fn dist_map_can_use_a_custom_executor() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct Counting(AtomicUsize);
    impl telvax_runtime::Executor for Counting {
        fn map(
            &self,
            function: &str,
            items: Vec<serde_json::Value>,
        ) -> Result<Vec<serde_json::Value>, String> {
            self.0.fetch_add(items.len(), Ordering::SeqCst);
            Ok(items
                .iter()
                .map(|j| serde_json::json!(j.as_i64().unwrap() + 1000 + function.len() as i64))
                .collect())
        }
    }
    let i = load(
        r#"
fn work(x: Int) -> Int:
    x

fn all(v: List[Int]) -> List[Int]:
    std.dist.map(v, work)
"#,
    );
    let exec = std::sync::Arc::new(Counting(AtomicUsize::new(0)));
    i.set_executor(exec.clone());
    let Value::Vec(out) = i
        .call("all", vec![Value::vec(vec![Value::Int(1), Value::Int(2)])])
        .unwrap()
    else {
        panic!()
    };
    let got: Vec<i64> = out.snapshot().into_iter().map(int).collect();
    assert_eq!(got, [1005, 1006], "the executor decided the results");
    assert_eq!(exec.0.load(Ordering::SeqCst), 2);
}

#[test]
fn call_json_converts_by_the_parameter_types() {
    let i = load(
        r#"
type P:
    x: Int
    y: Int

fn add(p: P, k: Int) -> Int:
    p.x + p.y + k

fn boom() -> Result[Int, Text]:
    Err("no")
"#,
    );
    assert_eq!(
        i.call_json("add", &[json!({"x": 1, "y": 2}), json!(10)])
            .unwrap(),
        json!(13)
    );
    assert!(
        i.call_json("add", &[json!({"x": 1}), json!(1)])
            .unwrap_err()
            .contains("argument `p`")
    );
    assert!(
        i.call_json("add", &[json!(1)])
            .unwrap_err()
            .contains("takes 2")
    );
    assert!(i.call_json("boom", &[]).unwrap_err().contains("Err(no)"));
}

#[test]
fn break_and_continue_in_every_kind_of_loop() {
    let src = r#"
fn range_break(n: Int) -> Int:
    var s = 0

    for i in range(n):
        if i == 5:
            break

        s += i

    s

fn range_continue(n: Int) -> Int:
    var s = 0
    for i in range(n):
        if i % 2 == 0:
            continue
        s += i
    s

fn while_loop() -> Int:
    var i = 0
    var s = 0
    while True:
        i += 1
        if i > 10:
            break
        if i % 3 == 0:
            continue
        s += i
    s

fn nested() -> Int:
    var c = 0
    for a in range(5):
        for b in range(5):
            if b > a:
                break
            c += 1
    c

fn return_inside(n: Int) -> Int:
    for i in range(n):
        if i == 3:
            return i * 100
    0 - 1
"#;
    assert_eq!(int(run(src, "range_break", vec![Value::Int(100)])), 10);
    assert_eq!(int(run(src, "range_continue", vec![Value::Int(10)])), 25);
    assert_eq!(int(run(src, "while_loop", vec![])), 37);
    assert_eq!(int(run(src, "nested", vec![])), 15);
    assert_eq!(int(run(src, "return_inside", vec![Value::Int(10)])), 300);
}

#[test]
fn enums_and_match() {
    let src = r#"
enum Shape:
    Circle(Float)
    Rect(Float, Float)
    Empty

fn area(s: Shape) -> Float:
    match s:
        case Shape.Circle(r):
            r * r * 3.0
        case Shape.Rect(w, h):
            w * h
        case Shape.Empty:
            0.0

fn total() -> Float:
    area(Shape.Circle(2.0)) + area(Shape.Rect(2.0, 3.5)) + area(Shape.Empty)

fn describe(n: Int) -> Text:
    match n:
        case 0:
            "zero"
        case 1:
            "one"
        case _:
            "many"

fn safe_div(a: Int, b: Int) -> Result[Int, Text]:
    if b == 0:
        return Err("divide by zero")
    Ok(a / b)

fn show(a: Int, b: Int) -> Text:
    match safe_div(a, b):
        case Ok(v):
            f"ok {v}"
        case Err(e):
            f"error: {e}"

fn same(a: Shape, b: Shape) -> Bool:
    a == b

fn pick(flag: Bool) -> Shape:
    if flag:
        Shape.Rect(1.0, 2.0)
    else:
        Shape.Empty

enum Op:
    Add(Int)
    Neg
    Twice(Shape)

fn nested(o: Op) -> Float:
    match o:
        case Op.Add(n):
            1.0
        case Op.Neg:
            2.0
        case Op.Twice(Shape.Circle(r)):
            r
        case Op.Twice(_):
            9.0
"#;
    assert_eq!(float(run(src, "total", vec![])), 12.0 + 7.0);
    assert_eq!(text(run(src, "describe", vec![Value::Int(1)])), "one");
    assert_eq!(text(run(src, "describe", vec![Value::Int(42)])), "many");
    assert_eq!(
        text(run(src, "show", vec![Value::Int(9), Value::Int(3)])),
        "ok 3"
    );
    assert_eq!(
        text(run(src, "show", vec![Value::Int(9), Value::Int(0)])),
        "error: divide by zero"
    );
    let interp = load(src);
    let a = interp.call("pick", vec![Value::Bool(true)]).unwrap();
    let b = interp.call("pick", vec![Value::Bool(true)]).unwrap();
    let c = interp.call("pick", vec![Value::Bool(false)]).unwrap();
    assert!(matches!(
        interp.call("same", vec![a.clone(), b]),
        Ok(Value::Bool(true))
    ));
    assert!(matches!(
        interp.call("same", vec![a.clone(), c]),
        Ok(Value::Bool(false))
    ));
    assert_eq!(a.to_json(), json!({ "Rect": [1.0, 2.0] }));
    assert_eq!(a.to_string(), "Shape.Rect(1.0, 2.0)");
    // JSON in, JSON out (this is how endpoints and workers talk).
    let area = interp
        .call_json("area", &[json!({ "Circle": 3.0 })])
        .unwrap();
    assert_eq!(area, json!(27.0));
    assert_eq!(
        interp.call_json("area", &[json!("Empty")]).unwrap(),
        json!(0.0)
    );
    assert!(interp.call_json("area", &[json!("Triangle")]).is_err());
    assert_eq!(
        interp
            .call_json("nested", &[json!({ "Twice": { "Circle": 4.0 } })])
            .unwrap(),
        json!(4.0)
    );
}

#[test]
fn string_and_vec_methods() {
    let src = r#"
fn has(s: Text, t: Text) -> Bool:
    s.contains(t)

fn edges(s: Text) -> Bool:
    s.starts_with("ab") and s.ends_with("yz")

fn fix(s: Text) -> Text:
    s.replace("cat", "dog")

fn words(s: Text) -> u64:
    s.split(" ").len()

fn second(s: Text) -> Text:
    let parts = s.split(",")
    parts[1]

fn collect(n: Int) -> u64:
    let v = [0]
    for i in range(1, n):
        v.push(i * i)
    v.len()

fn shares(n: Int) -> Bool:
    let v = [1, 2]
    v.push(n)
    v.contains(n)
"#;
    assert!(matches!(
        run(
            src,
            "has",
            vec![Value::str("hello world"), Value::str("o w")]
        ),
        Value::Bool(true)
    ));
    assert!(matches!(
        run(src, "has", vec![Value::str("hello"), Value::str("xyz")]),
        Value::Bool(false)
    ));
    assert!(matches!(
        run(src, "edges", vec![Value::str("ab...yz")]),
        Value::Bool(true)
    ));
    assert!(matches!(
        run(src, "edges", vec![Value::str("ab...")]),
        Value::Bool(false)
    ));
    assert_eq!(
        text(run(src, "fix", vec![Value::str("a cat and a cat")])),
        "a dog and a dog"
    );
    assert_eq!(int(run(src, "words", vec![Value::str("one two three")])), 3);
    assert_eq!(text(run(src, "second", vec![Value::str("a,b,c")])), "b");
    assert_eq!(int(run(src, "collect", vec![Value::Int(5)])), 5);
    assert!(matches!(
        run(src, "shares", vec![Value::Int(9)]),
        Value::Bool(true)
    ));
}

#[test]
fn option_values_and_matching() {
    let src = r#"
fn parse(s: Text) -> Int?:
    s.to_int()

fn describe(s: Text) -> Text:
    match parse(s):
        case Some(n):
            f"number {n}"
        case None:
            "not a number"

fn pick(flag: Bool) -> Text?:
    if flag:
        Some("yes")
    else:
        None

fn first_or(v: List[Int], d: Int) -> Int:
    v.first().unwrap_or(d)

fn last_plus(v: List[Int]) -> Int:
    match v.last():
        case Some(x):
            x + 1
        case None:
            0

fn counts(v: List[Int]) -> Bool:
    v.get(1).is_some() and v.get(9).is_none()

fn drain() -> Int:
    let v = [1, 2, 3]
    var total = 0
    while v.len() > 0:
        match v.pop():
            case Some(x):
                total += x
            case None:
                break
    total

fn where_is(s: Text) -> u64?:
    s.find("lo")

fn sorted() -> List[Int]:
    let v = [3, 1, 2]
    v.sort()
    v

fn reversed() -> List[Text]:
    let v = "c b a".split(" ")
    v.sort()
    v.reverse()
    v
"#;
    assert_eq!(
        text(run(src, "describe", vec![Value::str("42")])),
        "number 42"
    );
    assert_eq!(
        text(run(src, "describe", vec![Value::str("x1")])),
        "not a number"
    );
    assert_eq!(
        run(src, "pick", vec![Value::Bool(true)]).to_json(),
        json!("yes")
    );
    assert_eq!(
        run(src, "pick", vec![Value::Bool(false)]).to_json(),
        json!(null)
    );
    assert_eq!(
        run(src, "pick", vec![Value::Bool(true)]).to_string(),
        "Some(\"yes\")"
    );
    let ints = |xs: &[i64]| Value::vec(xs.iter().map(|x| Value::Int(*x)).collect());
    assert_eq!(int(run(src, "first_or", vec![ints(&[]), Value::Int(7)])), 7);
    assert_eq!(
        int(run(src, "first_or", vec![ints(&[5, 6]), Value::Int(7)])),
        5
    );
    assert_eq!(int(run(src, "last_plus", vec![ints(&[5, 6])])), 7);
    assert!(matches!(
        run(src, "counts", vec![ints(&[1, 2])]),
        Value::Bool(true)
    ));
    assert_eq!(int(run(src, "drain", vec![])), 6);
    assert_eq!(
        run(src, "where_is", vec![Value::str("hello")]).to_json(),
        json!(3)
    );
    assert_eq!(run(src, "sorted", vec![]).to_json(), json!([1, 2, 3]));
    assert_eq!(
        run(src, "reversed", vec![]).to_json(),
        json!(["c", "b", "a"])
    );
    let interp = load(src);
    assert_eq!(
        interp.call_json("pick", &[json!(true)]).unwrap(),
        json!("yes")
    );
    assert_eq!(interp.call_json("parse", &[json!("9")]).unwrap(), json!(9));
}

#[test]
fn maps() {
    let src = r#"
fn word_counts(text: Text) -> Map[Text, Int]:
    let counts: Map[Text, Int] = std.map.new()
    for w in text.split(" "):
        let n = counts.get(w).unwrap_or(0)
        counts.insert(w, n + 1)
    counts

fn lookup(text: Text, w: Text) -> Int:
    match word_counts(text).get(w):
        case Some(n):
            n
        case None:
            0 - 1

fn size(text: Text) -> u64:
    word_counts(text).len()

fn keys_of(text: Text) -> List[Text]:
    word_counts(text).keys()

fn ids() -> Map[Int, Text]:
    let m: Map[Int, Text] = std.map.new()
    m.insert(2, "two")
    m.insert(1, "one")
    m.remove(2)
    m

fn has(k: Int, m: Map[Int, Text]) -> Bool:
    m.contains_key(k)
"#;
    let t = Value::str("a b a c a b");
    assert_eq!(int(run(src, "lookup", vec![t.clone(), Value::str("a")])), 3);
    assert_eq!(
        int(run(src, "lookup", vec![t.clone(), Value::str("z")])),
        -1
    );
    assert_eq!(int(run(src, "size", vec![t.clone()])), 3);
    assert_eq!(
        run(src, "keys_of", vec![t.clone()]).to_json(),
        json!(["a", "b", "c"])
    );
    assert_eq!(
        run(src, "word_counts", vec![t]).to_json(),
        json!({"a": 3, "b": 2, "c": 1})
    );
    assert_eq!(run(src, "ids", vec![]).to_json(), json!({"1": "one"}));
    let interp = load(src);
    assert_eq!(
        interp
            .call_json("has", &[json!(5), json!({"5": "five"})])
            .unwrap(),
        json!(true)
    );
    assert_eq!(
        interp
            .call_json("has", &[json!(6), json!({"5": "five"})])
            .unwrap(),
        json!(false)
    );
}

#[test]
fn closures_capture_variables() {
    let src = r#"
fn shifted(v: List[Int], k: Int) -> List[Int]:
    v |> std.iter.map(x => x + k) |> std.collect()

fn named(k: Int) -> Int:
    let add = a => a + k
    add(2) + add(3)

fn counter() -> Int:
    var n = 0
    let bump = d => d + 1
    n = bump(n)
    n = bump(n)
    n

fn nested(k: Int) -> Int:
    fn outer(a: Int):
        let inner = b => a + b + k
        inner(1)
    outer(10)

fn filtered(v: List[Int], min: Int) -> List[Int]:
    v |> std.iter.filter(x => x >= min) |> std.collect()
"#;
    let ints = |xs: &[i64]| Value::vec(xs.iter().map(|x| Value::Int(*x)).collect());
    assert_eq!(
        run(src, "shifted", vec![ints(&[1, 2]), Value::Int(10)]).to_json(),
        json!([11, 12])
    );
    assert_eq!(int(run(src, "named", vec![Value::Int(5)])), 7 + 8);
    assert_eq!(int(run(src, "counter", vec![])), 2);
    assert_eq!(int(run(src, "nested", vec![Value::Int(100)])), 111);
    assert_eq!(
        run(src, "filtered", vec![ints(&[1, 5, 9]), Value::Int(5)]).to_json(),
        json!([5, 9])
    );
}

#[test]
fn question_mark_propagates_errors_and_none() {
    let src = r#"
fn parse(s: Text) -> Result[Int, Text]:
    match s.to_int():
        case Some(n):
            Ok(n)
        case None:
            Err(f"not a number: {s}")

fn double(s: Text) -> Result[Int, Text]:
    let n = parse(s)?
    Ok(n * 2)

fn sum(a: Text, b: Text) -> Result[Int, Text]:
    Ok(parse(a)? + parse(b)?)

fn first_even(v: List[Int]) -> Int?:
    let first = v.first()?
    if first % 2 == 0:
        Some(first)
    else:
        None

fn describe(s: Text) -> Text:
    match double(s):
        case Ok(n):
            f"ok {n}"
        case Err(e):
            f"error: {e}"
"#;
    assert_eq!(text(run(src, "describe", vec![Value::str("21")])), "ok 42");
    assert_eq!(
        text(run(src, "describe", vec![Value::str("x")])),
        "error: not a number: x"
    );
    let both = run(src, "sum", vec![Value::str("2"), Value::str("3")]);
    assert_eq!(both.to_json(), json!(5));
    let bad = run(src, "sum", vec![Value::str("2"), Value::str("z")]);
    assert!(matches!(bad, Value::Err(_)), "{bad:?}");
    let ints = |xs: &[i64]| Value::vec(xs.iter().map(|x| Value::Int(*x)).collect());
    assert_eq!(
        run(src, "first_even", vec![ints(&[4, 1])]).to_json(),
        json!(4)
    );
    assert_eq!(
        run(src, "first_even", vec![ints(&[3])]).to_json(),
        json!(null)
    );
    assert_eq!(
        run(src, "first_even", vec![ints(&[])]).to_json(),
        json!(null)
    );
}

#[test]
fn if_let_and_while_let() {
    let src = r#"
fn describe(v: List[Int]) -> Text:
    if v.first() is Some(x):
        f"first {x}"
    else:
        "empty"

fn chained(a: Int?, b: Int?) -> Int:
    if a is Some(x):
        x
    else:
        if b is Some(y):
            y * 10
        else:
            0

fn drain(v: List[Int]) -> Int:
    var total = 0
    while v.pop() is Some(x):
        total += x
    total

fn until_big(v: List[Int]) -> Int:
    var total = 0
    while v.pop() is Some(x):
        if x > 100:
            break
        if x % 2 == 1:
            continue
        total += x
    total

fn set_only(r: Result[Int, Text]) -> Int:
    var out = 0
    if r is Ok(n):
        out = n
    out
"#;
    let ints = |xs: &[i64]| Value::vec(xs.iter().map(|x| Value::Int(*x)).collect());
    assert_eq!(text(run(src, "describe", vec![ints(&[7, 8])])), "first 7");
    assert_eq!(text(run(src, "describe", vec![ints(&[])])), "empty");
    let some = |n| Value::some(Value::Int(n));
    assert_eq!(int(run(src, "chained", vec![some(4), Value::none()])), 4);
    assert_eq!(int(run(src, "chained", vec![Value::none(), some(4)])), 40);
    assert_eq!(
        int(run(src, "chained", vec![Value::none(), Value::none()])),
        0
    );
    assert_eq!(int(run(src, "drain", vec![ints(&[1, 2, 3, 4])])), 10);
    assert_eq!(
        int(run(src, "until_big", vec![ints(&[2, 500, 4, 5, 6])])),
        6 + 4
    );
    assert_eq!(
        int(run(
            src,
            "set_only",
            vec![Value::Ok(Box::new(Value::Int(9)))]
        )),
        9
    );
    assert_eq!(
        int(run(
            src,
            "set_only",
            vec![Value::Err(Box::new(Value::str("x")))]
        )),
        0
    );
}

#[test]
fn tuples_and_iterator_methods() {
    let src = r#"
fn swap(p: (Int, Text)) -> (Text, Int):
    (p.1, p.0)

fn destructure(a: Int) -> Int:
    let x, y = (a, a * 2)
    let _, z, w = (1, 2, 3)
    x + y + z + w

fn labelled(v: List[Text]) -> List[Text]:
    v.enumerate().map(((i, s)) => f"{i}:{s}")

fn pairs() -> List[(Int, Text)]:
    [1, 2].zip(["a", "b"])

fn total_len(v: List[Text]) -> u64:
    v.map(s => s.len()).fold(0, (acc, n) => acc + n)

fn evens(v: List[Int]) -> List[Int]:
    v.filter(x => x % 2 == 0)

fn stats(v: List[Int]) -> (Int, Int?, Int?):
    (v.sum(), v.min(), v.max())

fn has_big(v: List[Int]) -> Bool:
    v.any(x => x > 10) and not v.all(x => x > 10)

fn first_big(v: List[Int]) -> Int?:
    v.find(x => x > 10)

fn counts(text: Text) -> List[Text]:
    let m: Map[Text, Int] = std.map.new()
    for w in text.split(" "):
        m.insert(w, m.get(w).unwrap_or(0) + 1)
    let out = [""]
    out.pop()
    for word, n in m.entries():
        out.push(f"{word}={n}")
    out

fn joined(v: List[Text]) -> Text:
    v.join("+")

fn skipped(v: List[Int]) -> List[Int]:
    v.skip(2)

fn tuple_match(p: (Bool, Int)) -> Text:
    match p:
        case (True, n):
            f"yes {n}"
        case (False, 0):
            "zero"
        case (False, n):
            f"no {n}"
"#;
    let ints = |xs: &[i64]| Value::vec(xs.iter().map(|x| Value::Int(*x)).collect());
    let strs = |xs: &[&str]| Value::vec(xs.iter().map(|x| Value::str(*x)).collect());
    let pair = Value::Tuple(Arc::new(vec![Value::Int(7), Value::str("seven")]));
    assert_eq!(run(src, "swap", vec![pair]).to_json(), json!(["seven", 7]));
    assert_eq!(
        int(run(src, "destructure", vec![Value::Int(5)])),
        5 + 10 + 2 + 3
    );
    assert_eq!(
        run(src, "labelled", vec![strs(&["a", "b"])]).to_json(),
        json!(["0:a", "1:b"])
    );
    assert_eq!(
        run(src, "pairs", vec![]).to_json(),
        json!([[1, "a"], [2, "b"]])
    );
    assert_eq!(int(run(src, "total_len", vec![strs(&["ab", "cde"])])), 5);
    assert_eq!(
        run(src, "evens", vec![ints(&[1, 2, 3, 4])]).to_json(),
        json!([2, 4])
    );
    assert_eq!(
        run(src, "stats", vec![ints(&[3, 9, 1])]).to_json(),
        json!([13, 1, 9])
    );
    assert_eq!(
        run(src, "stats", vec![ints(&[])]).to_json(),
        json!([0, null, null])
    );
    assert!(matches!(
        run(src, "has_big", vec![ints(&[1, 20])]),
        Value::Bool(true)
    ));
    assert_eq!(
        run(src, "first_big", vec![ints(&[1, 20, 30])]).to_json(),
        json!(20)
    );
    assert_eq!(
        run(src, "counts", vec![Value::str("b a b")]).to_json(),
        json!(["a=1", "b=2"])
    );
    assert_eq!(
        text(run(src, "joined", vec![strs(&["x", "y", "z"])])),
        "x+y+z"
    );
    assert_eq!(
        run(src, "skipped", vec![ints(&[1, 2, 3, 4])]).to_json(),
        json!([3, 4])
    );
    let tup = |b, n| Value::Tuple(Arc::new(vec![Value::Bool(b), Value::Int(n)]));
    assert_eq!(text(run(src, "tuple_match", vec![tup(true, 4)])), "yes 4");
    assert_eq!(text(run(src, "tuple_match", vec![tup(false, 0)])), "zero");
    assert_eq!(text(run(src, "tuple_match", vec![tup(false, 5)])), "no 5");
    // Tuples are JSON arrays on the way in and out.
    let interp = load(src);
    assert_eq!(
        interp.call_json("swap", &[json!([3, "x"])]).unwrap(),
        json!(["x", 3])
    );
}

#[test]
fn impl_methods_and_associated_functions() {
    let src = r#"
type Point:
    x: Float
    y: Float

    fn new(x: Float, y: Float) -> Point:
        Point(x: x, y: y)

    fn origin() -> Self:
        Self(x: 0.0, y: 0.0)

    fn norm2(self) -> Float:
        self.x * self.x + self.y * self.y

    fn plus(self, other: Point) -> Point:
        Point.new(self.x + other.x, self.y + other.y)

    fn scaled(self, k: Float) -> Self:
        Self.new(self.x * k, self.y * k)

enum Shape:
    Circle(Float)
    Square(Float)

extend Shape:
    fn area(self) -> Float:
        match self:
            case Shape.Circle(r):
                r * r * 3.0
            case Shape.Square(s):
                s * s

    fn unit_square() -> Shape:
        Self.Square(1.0)

    fn describe(self) -> Text:
        f"area {self.area()}"

fn run() -> Float:
    let p = Point.new(3.0, 4.0)
    let q = p.plus(Point.origin()).scaled(2.0)
    q.norm2() + Shape.unit_square().area() + Shape.Circle(1.0).area()

fn text() -> Text:
    Shape.Square(2.0).describe()

fn chain() -> Float:
    Point.new(1.0, 1.0).plus(Point.new(2.0, 3.0)).norm2()
"#;
    assert_eq!(float(run(src, "run", vec![])), 100.0 + 1.0 + 3.0);
    assert_eq!(text(run(src, "text", vec![])), "area 4.0");
    assert_eq!(float(run(src, "chain", vec![])), 9.0 + 16.0);
}

#[test]
fn traits_with_dynamic_dispatch_and_dependency_injection() {
    let src = r#"
trait Shape:
    fn area(self) -> Float: ...

    fn name(self) -> Text: ...

    fn describe(self) -> Text:
        f"{self.name()} with area {self.area()}"

type Circle:
    r: Float

type Square:
    s: Float

extend Circle(Shape):
    fn area(self) -> Float:
        self.r * self.r * 3.0

    fn name(self) -> Text:
        "circle"

extend Square(Shape):
    fn area(self) -> Float:
        self.s * self.s

    fn name(self) -> Text:
        "square"

    fn describe(self) -> Text:
        "a square!"

fn total(shapes: List[Shape]) -> Float:
    shapes.map(s => s.area()).sum()

fn labels(shapes: List[Shape]) -> List[Text]:
    shapes.map(s => s.describe())

fn mixed() -> List[Shape]:
    [Circle(r: 1.0), Square(s: 2.0)]

fn direct() -> Text:
    Circle(r: 2.0).describe()

# An injected dependency: the service does not know which store it talks to.
trait Store:
    fn load(self, key: Text) -> Text?: ...

    fn save(self, key: Text, value: Text): ...

type MemoryStore(Store):
    data: Map[Text, Text]

    fn load(self, key: Text) -> Text?:
        self.data.get(key)

    fn save(self, key: Text, value: Text):
        self.data.insert(key, value)

type Greeter:
    store: Store

    fn new(store: Store) -> Greeter:
        Greeter(store: store)

    fn greet(self, name: Text) -> Text:
        match self.store.load(name):
            case Some(g):
                g
            case None:
                self.store.save(name, f"hello, {name}")
                f"first time, {name}"

fn visits() -> List[Text]:
    let g = Greeter.new(MemoryStore(data: std.map.new()))
    [g.greet("ana"), g.greet("ana"), g.greet("bo")]
"#;
    assert_eq!(
        float(run(src, "total", vec![run(src, "mixed", vec![])])),
        3.0 + 4.0
    );
    assert_eq!(
        run(src, "labels", vec![run(src, "mixed", vec![])]).to_json(),
        json!(["circle with area 3.0", "a square!"])
    );
    assert_eq!(text(run(src, "direct", vec![])), "circle with area 12.0");
    assert_eq!(
        run(src, "visits", vec![]).to_json(),
        json!(["first time, ana", "hello, ana", "first time, bo"])
    );
}

#[test]
fn generic_functions_structs_and_impls_are_monomorphized() {
    let src = r#"
trait Named:
    fn name(self) -> Text: ...

type Dog(Named):
    n: Text

    fn name(self) -> Text:
        self.n

fn first[T](xs: List[T]) -> T:
    xs[0]

fn id[T](x: T) -> T:
    x

fn greet[T: Named](x: T) -> Text:
    f"hi {x.name()}"

type Pair[A, B]:
    a: A
    b: B

    fn new(a: A, b: B) -> Pair[A, B]:
        Pair(a: a, b: b)

    fn first(self) -> A:
        self.a

    fn second(self) -> B:
        self.b

fn ints() -> Int:
    let xs: List[Int] = [4, 5, 6]
    let one: Int = 1
    first(xs) + id(one)

fn texts() -> Text:
    first(["x", "y"])

fn named() -> Text:
    greet(Dog(n: "rex"))

fn pairs() -> Text:
    let p = Pair.new(7, "seven")
    f"{p.first()} {p.second()}"
"#;
    assert_eq!(run(src, "ints", vec![]).to_json(), json!(5));
    assert_eq!(text(run(src, "texts", vec![])), "x");
    assert_eq!(text(run(src, "named", vec![])), "hi rex");
    assert_eq!(text(run(src, "pairs", vec![])), "7 seven");
}

#[test]
fn generic_enums_and_methods_are_monomorphized() {
    let src = r#"
enum Tree[T]:
    Leaf
    Node(T, List[T])

extend Tree[T]:
    fn size(self) -> u64:
        match self:
            case Tree.Leaf:
                0
            case Tree.Node(_, rest):
                1 + rest.len()

type Stack[T]:
    items: List[T]

    fn new() -> Stack[T]:
        Stack(items: [])

    fn count(self) -> u64:
        self.items.len()

fn sizes() -> u64:
    let t: Tree[Int] = Tree.Node(1, [2, 3])
    let e: Tree[Text] = Tree.Leaf
    t.size() * 10 + e.size()

fn empty() -> u64:
    let s: Stack[Int] = Stack.new()
    s.count()
"#;
    assert_eq!(run(src, "sizes", vec![]).to_json(), json!(30));
    assert_eq!(run(src, "empty", vec![]).to_json(), json!(0));
}

#[test]
fn json_parses_into_a_type_and_writes_back() {
    let src = r#"
type User:
    name: Text
    age: Int

fn age_of(body: Text) -> Text:
    let r: Result[User, Text] = std.json.parse(body)
    match r:
        case Ok(u):
            f"{u.name}:{u.age}"
        case Err(e):
            e

fn dump(n: Text, a: Int) -> Text:
    std.json.stringify(User(name: n, age: a))
"#;
    let i = load(src);
    let ask = |b: &str| text(i.call("age_of", vec![Value::str(b)]).unwrap());
    assert_eq!(ask(r#"{"name":"Ana","age":30}"#), "Ana:30");
    assert!(ask(r#"{"name":"Ana"}"#).contains("missing field `age`"));
    assert!(ask("nope").contains("not valid JSON"));
    assert_eq!(
        text(
            i.call("dump", vec![Value::str("Bo"), Value::Int(5)])
                .unwrap()
        ),
        r#"{"name":"Bo","age":5}"#
    );
}

#[test]
fn files_and_environment_variables() {
    let dir = std::env::temp_dir().join(format!("telvax-fs-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("note.txt");
    let src = r#"
fn roundtrip(path: Text, body: Text) -> Text:
    match std.fs.write(path, body):
        case Err(e):
            e
        case Ok(_):
            match std.fs.read(path):
                case Ok(t):
                    t
                case Err(e):
                    e

fn missing(path: Text) -> Text:
    match std.fs.read(path):
        case Ok(t):
            t
        case Err(e):
            e

fn has(path: Text) -> Bool:
    std.fs.exists(path)

fn var_or(name: Text) -> Text:
    std.env.get(name).unwrap_or("unset")
"#;
    let i = load(src);
    let path = file.to_str().unwrap();
    assert_eq!(
        text(
            i.call("roundtrip", vec![Value::str(path), Value::str("hello")])
                .unwrap()
        ),
        "hello"
    );
    assert!(matches!(
        i.call("has", vec![Value::str(path)]).unwrap(),
        Value::Bool(true)
    ));
    let gone = dir.join("nope.txt");
    assert!(
        text(
            i.call("missing", vec![Value::str(gone.to_str().unwrap())])
                .unwrap()
        )
        .contains("cannot read")
    );
    unsafe { std::env::set_var("TELVAX_TEST_ENV_VAR", "set") };
    assert_eq!(
        text(
            i.call("var_or", vec![Value::str("TELVAX_TEST_ENV_VAR")])
                .unwrap()
        ),
        "set"
    );
    assert_eq!(
        text(
            i.call("var_or", vec![Value::str("TELVAX_NOT_SET_ANYWHERE")])
                .unwrap()
        ),
        "unset"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

const ERRORS: &str = r#"
fn parse(s: Text) -> Result[Int, Text]:
    match s.to_int():
        case Some(n):
            Ok(n)
        case None:
            Err(f"bad: {s}")

fn chain() -> Int:
    parse("20").map(n => n + 1).and_then(n => parse("2")).unwrap_or(0)

fn recover() -> Int:
    parse("x").unwrap_or_else(e => 6)

fn flags() -> Bool:
    parse("x").map_err(e => 0).is_err() and parse("1").is_ok()

fn kept() -> Int:
    let o = Some(4)
    o.map(n => n * 2).filter(n => n > 5).unwrap_or_else(() => 0)

fn dropped() -> Int:
    let o = Some(4)
    o.filter(n => n > 5).unwrap_or_else(() => -1)

fn to_result() -> Int:
    let o = Some(4)
    o.ok_or("nothing").and_then(n => parse("3")).unwrap()

fn boom() -> Int:
    parse("x").unwrap()

fn expected() -> Int:
    parse("x").expect("port")
"#;

#[test]
fn option_and_result_methods() {
    assert_eq!(int(run(ERRORS, "chain", vec![])), 2);
    assert_eq!(int(run(ERRORS, "recover", vec![])), 6);
    assert!(matches!(run(ERRORS, "flags", vec![]), Value::Bool(true)));
    assert_eq!(int(run(ERRORS, "kept", vec![])), 8);
    assert_eq!(int(run(ERRORS, "dropped", vec![])), -1);
    assert_eq!(int(run(ERRORS, "to_result", vec![])), 3);
    let e = load(ERRORS).call("boom", vec![]).unwrap_err().to_string();
    assert!(e.contains("called `unwrap` on `Err`: bad: x"), "{e}");
    let e = load(ERRORS)
        .call("expected", vec![])
        .unwrap_err()
        .to_string();
    assert!(e.contains("port: bad: x"), "{e}");
}

#[test]
fn functions_are_values() {
    let src = r#"
type Handler:
    run: (Int) -> Int

fn twice(x: Int) -> Int:
    x * 2

fn apply(f: (Int) -> Int, x: Int) -> Int:
    f(x)

fn adder(n: Int) -> (Int) -> Int:
    x => x + n

fn compose(f: (Int) -> Int, g: (Int) -> Int) -> (Int) -> Int:
    x => g(f(x))

fn pick(flag: Bool) -> (Int) -> Int:
    if flag:
        twice
    else:
        adder(100)

fn field() -> Int:
    let h = Handler(run: x => x + 7)
    h.run(1)

fn sum() -> Int:
    apply(twice, 3) + adder(5)(1) + compose(twice, adder(1))(4) + pick(True)(2) + pick(False)(2) + field()
"#;
    // 6 + 6 + 9 + 4 + 102 + 8
    assert_eq!(int(run(src, "sum", vec![])), 135);
}

#[test]
fn methods_with_type_parameters_of_their_own() {
    let src = r#"
type Stack[T]:
    items: List[T]

    fn map[U](self, f: (T) -> U) -> Stack[U]:
        let out: List[U] = []
        for x in self.items:
            out.push(f(x))
        Stack(items: out)

    fn fold[A](self, init: A, f: (A, T) -> A) -> A:
        var acc = init
        for x in self.items:
            acc = f(acc, x)
        acc

type Plain:
    n: Int

    fn apply[U](self, f: (Int) -> U) -> U:
        f(self.n)

fn run() -> Int:
    let s: Stack[Int] = Stack(items: [1, 2, 3])
    let doubled = s.map(x => x * 2)
    let labels = s.map(x => f"<{x}>")
    let total: Int = doubled.fold(0, (a, x) => a + x)
    let width: Int = labels.fold(0, (a, x) => a + 1)
    total * 10 + width + Plain(n: 4).apply(x => x + 100)
"#;
    // total 12, width 3, apply 104
    assert_eq!(int(run(src, "run", vec![])), 12 * 10 + 3 + 104);
}

#[test]
fn methods_without_an_arrow_return_their_last_expression() {
    let src = r#"
trait Shape:
    fn area(self) -> Int: ...

type Sq(Shape):
    s: Int

    fn area(self):
        self.s * self.s

type P:
    n: Int

    fn double(self):
        self.n * 2

    fn make(k: Int):
        P(n: k)

extend P:
    fn triple(self):
        self.n * 3

let base = twice(5)

fn twice(x: Int):
    x * 2

fn run() -> Int:
    let p = P.make(4)
    Sq(s: 3).area() + p.double() + p.triple() + base
"#;
    // 9 + 8 + 12 + 10
    assert_eq!(int(run(src, "run", vec![])), 39);
}

fn shown(src: &str) -> String {
    text(run(src, "f", vec![]))
}

#[test]
fn slices_and_negative_indices() {
    let src = r#"
fn f() -> Text:
    let xs = [1, 2, 3, 4, 5]
    let s = "hello"
    f"{xs[1:3]} {xs[:2]} {xs[3:]} {xs[-2:]} {xs[-1]} {xs[:]} {xs[4:2]} {xs[9:]} {xs[-9:2]}|{s[1:3]} {s[0]} {s[-1]} {s[:2]} {s[2:]}"
"#;
    assert_eq!(
        shown(src),
        "[2, 3] [1, 2] [4, 5] [4, 5] 5 [1, 2, 3, 4, 5] [] [] [1, 2]|el h o he llo"
    );
    // Slices count characters, not bytes.
    let src = "fn f() -> Text:\n    let s = \"añb\"\n    f\"{s[1:2]}{s[-1]}\"\n";
    assert_eq!(shown(src), "ñb");
    let src = "fn f() -> Text:\n    let s = \"ab\"\n    s[2]\n";
    let e = load(src).call("f", vec![]).unwrap_err();
    assert!(e.message.contains("index out of bounds"), "{e}");
}

#[test]
fn maps_are_indexed_assigned_and_iterated() {
    let src = r#"
fn f() -> Text:
    var m = {"a": 1, "b": 2}
    m["c"] = 3
    m["a"] = m["a"] + 10
    var keys = ""
    for k in m:
        keys = keys + k
    let n: Map[Int, Text] = {}
    var names = {1: "one"}
    names[2] = "two"
    f"{keys} {m["a"]} {m.len()} {n.len()} {names[2]}"
"#;
    assert_eq!(shown(src), "abc 11 3 0 two");
    let src = r#"
fn f() -> Int:
    let m = {"a": 1}
    m["zzz"]
"#;
    let e = load(src).call("f", vec![]).unwrap_err();
    assert!(e.message.contains("key not found: zzz"), "{e}");
    // An entry that holds a list is updated through the map.
    let src = r#"
fn f() -> Int:
    var m = {"a": [1, 2]}
    m["a"][0] = 9
    m["a"][0] + m["a"][1]
"#;
    assert_eq!(int(run(src, "f", vec![])), 11);
}

#[test]
fn comprehensions() {
    let src = r#"
fn f() -> Text:
    let xs = [1, 2, 3, 4, 5]
    let a = [x * 2 for x in xs if x > 2]
    let b = [i * i for i in range(4)]
    let c = [f"{i}:{x}" for i, x in xs.enumerate() if i < 2]
    let d = [x for x in xs if x % 2 == 0]
    let e = [1 for _ in xs]
    f"{a} {b} {c} {d} {e.len()}"
"#;
    assert_eq!(
        shown(src),
        "[6, 8, 10] [0, 1, 4, 9] [\"0:1\", \"1:2\"] [2, 4] 5"
    );
}

#[test]
fn power_floor_division_and_chained_comparisons() {
    let src = r#"
fn f() -> Text:
    let z = 0
    f"{2 ** 10} {2 ** 3 ** 2} {-2 ** 2} {2.0 ** -1} {7 // 2} {-7 // 2} {7 // -2} {7.5 // 2} {1 < 2 < 3} {3 < 2 < 5} {1 < 2 <= 2} {z < 1 < 2}"
"#;
    assert_eq!(
        shown(src),
        "1024 512 -4 0.5 3 -4 -4 3.0 True False True True"
    );
    for (body, message) in [
        ("2 ** -1", "negative exponent"),
        ("1 // z", "division by zero"),
        ("9223372036854775807 ** 2", "overflow"),
    ] {
        let src = format!("fn f() -> Int:\n    let z = 0\n    {body}\n");
        let e = load(&src).call("f", vec![]).unwrap_err();
        assert!(e.message.contains(message), "{body}: {e}");
    }
    // The middle operand of a chain is computed once.
    let src = r#"
fn bump(c: List[Int]) -> u64:
    c.push(1)
    c.len()

fn f() -> u64:
    let c: List[Int] = []
    let ok = 0 < bump(c) < 5
    c.len()
"#;
    assert_eq!(int(run(src, "f", vec![])), 1);
}

#[test]
fn a_missing_value_gets_a_default() {
    let src = r#"
fn boom() -> Int:
    assert(False)
    0

fn f() -> Text:
    let o: Int? = None
    let p: Int? = Some(3)
    let m = {"a": 1}
    f"{o ?? 7} {p ?? boom()} {m.get("a") ?? 0} {m.get("b") ?? -1}"
"#;
    assert_eq!(shown(src), "7 3 1 -1");
}

#[test]
fn texts_and_lists_with_operators() {
    let src = r#"
fn f() -> Text:
    let t = """line one
line two"""
    f"{"ab" * 3}|{"x" * 0}|{[1, 2] + [3]}|{t.lines().len()}"
"#;
    assert_eq!(shown(src), "ababab||[1, 2, 3]|2");
    let src = "fn f() -> Text:\n    \"ab\" * -1\n";
    let e = load(src).call("f", vec![]).unwrap_err();
    assert!(e.message.contains("not negative"), "{e}");
}

#[test]
fn f_string_formats() {
    let src = r#"
fn f() -> Text:
    let pi = 3.14159
    let n = 42
    let name = "bo"
    f"{pi:.2f}|{pi=}|{n:05d}|{n:>6}|{n:<6}|{name:^6}|{name:*>5}|{1234567:,}|{0.256:.1%}|{255:x}|{255:X}|{5:b}|{-7:04d}|{name:.1}|{n=}|{n == 42}|{pi:8.3f}"
"#;
    assert_eq!(
        shown(src),
        "3.14|pi=3.14159|00042|    42|42    |  bo  |***bo|1,234,567|25.6%|ff|FF|101|-007|b|n=42|True|   3.142"
    );
    for spec in ["q", ".f", "d"] {
        let src = format!("fn f() -> Text:\n    let s = \"a\"\n    f\"{{s:{spec}}}\"\n");
        assert!(load(&src).call("f", vec![]).is_err(), "{spec}");
    }
}

#[test]
fn numbers_and_conversions() {
    let src = r#"
fn f() -> Text:
    let x = -3
    f"{abs(x)} {abs(-2.5)} {max(2, 9)} {min(2, 9)} {max(1.5, 2)} {min("b", "a")} {int(3.9)} {int(-3.9)} {int(4)} {float(3) + 0.5} {str(12) + "!"} {std.math.sqrt(16.0)} {std.math.floor(2.7)} {std.math.ceil(2.1)} {std.math.round(2.5)} {range(3)} {range(2, 5)}"
"#;
    assert_eq!(
        shown(src),
        "3 2.5 9 2 2.0 a 3 -3 4 3.5 12! 4.0 2.0 3.0 3.0 [0, 1, 2] [2, 3, 4]"
    );
    // A name of the program wins over the short names.
    let src = r#"
fn max(a: Int, b: Int) -> Int:
    a - b

fn f() -> Int:
    max(5, 2)
"#;
    assert_eq!(int(run(src, "f", vec![])), 3);
}

const PATTERNS: &str = r#"
type P:
    x: Int
    y: Int

enum S:
    C(Int)
    R(Int, Int)
    E

fn sign(n: Int) -> Text:
    match n:
        case 0:
            "zero"
        case -1 | -2:
            "small negative"
        case x if x < 0:
            "negative"
        case 1 | 2 | 3:
            "small"
        case _:
            "big"

fn kind(s: S) -> Int:
    match s:
        case S.C(_) | S.R(_, _):
            0
        case S.E:
            1

fn describe(xs: List[Int]) -> Text:
    match xs:
        case []:
            "empty"
        case [one]:
            f"one {one}"
        case [first, *rest]:
            f"{first} then {rest.len()}"

fn ends(xs: List[Int]) -> Text:
    match xs:
        case [a, *_, z]:
            f"{a}..{z}"
        case _:
            "short"

fn where_is(p: P) -> Text:
    match p:
        case P(x: 0, y: 0):
            "origin"
        case P(x: 0):
            "on y"
        case P(y: yy, x: xx):
            f"{xx},{yy}"

fn nested(v: (S, List[P])) -> Text:
    match v:
        case (S.R(a, 2), [P(x: 1, y: b), *_]):
            f"{a}{b}"
        case (S.C(c), [_, P(y: d)]):
            f"{c}{d}"
        case _:
            "none"
"#;

fn patterns(body: &str) -> String {
    shown(&format!("{PATTERNS}\n{body}"))
}

#[test]
fn match_with_guards_alternatives_and_signs() {
    let all = patterns(
        r#"
fn f() -> Text:
    f"{sign(0)}|{sign(-2)}|{sign(-9)}|{sign(2)}|{sign(50)}|{kind(S.R(1, 2))}{kind(S.E)}"
"#,
    );
    assert_eq!(all, "zero|small negative|negative|small|big|01");
    // A negative float, and a guard that sees the names of its pattern.
    let src = r#"
fn f() -> Text:
    let a = match -2.5:
        case -2.5:
            "match"
        case _:
            "no"
    let b = match (3, 4):
        case (x, y) if x > y:
            "first"
        case (x, y) if x + y == 7:
            "sum"
        case _:
            "none"
    f"{a} {b}"
"#;
    assert_eq!(shown(src), "match sum");
}

#[test]
fn match_with_lists_and_types() {
    let out = patterns(
        r#"
fn f() -> Text:
    f"{describe([])}|{describe([4])}|{describe([1, 2, 3])}|{ends([1, 2, 3])}|{ends([1])}|{ends([5, 6])}"
"#,
    );
    assert_eq!(out, "empty|one 4|1 then 2|1..3|short|5..6");
    let out = patterns(
        r#"
fn f() -> Text:
    f"{where_is(P(x: 0, y: 0))}|{where_is(P(x: 0, y: 5))}|{where_is(P(x: 3, y: 4))}"
"#,
    );
    assert_eq!(out, "origin|on y|3,4");
    let out = patterns(
        r#"
fn f() -> Text:
    let a = nested((S.R(7, 2), [P(x: 1, y: 8), P(x: 0, y: 0)]))
    let b = nested((S.C(3), [P(x: 0, y: 0), P(x: 1, y: 9)]))
    let c = nested((S.E, []))
    f"{a} {b} {c}"
"#,
    );
    assert_eq!(out, "78 39 none");
    // `*rest` is a list that can be used, and a list of texts matches its literals.
    let src = r#"
fn total(xs: List[Int]) -> Int:
    match xs:
        case []:
            0
        case [head, *tail]:
            head + total(tail)

fn f() -> Text:
    let words = match ["a", "b"]:
        case ["a", second]:
            second
        case _:
            "?"
    f"{total([1, 2, 3, 4])} {words}"
"#;
    assert_eq!(shown(src), "10 b");
}

#[test]
fn match_is_a_value_and_if_is_has_a_condition() {
    let src = r#"
fn pick(n: Int) -> Int:
    let a = match n:
        case 1:
            10
        case _:
            let k = n * 2
            k + 1
    var b = 0
    b = match a:
        case 10:
            1
        case _:
            2
    return match b:
        case 1:
            100
        case _:
            200

fn f() -> Text:
    let o: Int? = Some(5)
    var hits = ""
    if o is Some(n) and n > 9:
        hits = hits + "big"
    elif o is Some(n) and n > 3:
        hits = hits + f"mid{n}"
    else:
        hits = hits + "none"
    let stack = [1, 2, 3, 4]
    var seen = 0
    while stack.pop() is Some(v) and v > 1:
        seen = seen + v
    f"{pick(1)} {pick(7)} {hits} {seen}"
"#;
    assert_eq!(shown(src), "100 200 mid5 9");
}

#[test]
fn tuples_are_taken_apart_and_swapped() {
    let src = r#"
fn add((a, b): (Int, Int), k: Int) -> Int:
    a + b + k

fn deep(t: ((Int, Int), (Int, (Int, Int)))) -> Int:
    let (a, b), (c, (d, e)) = t
    a * 10000 + b * 1000 + c * 100 + d * 10 + e

fn f() -> Text:
    var x = 1
    var y = 2
    x, y = y, x
    let q, r = 7 // 2, 7 % 2
    var out = ""
    for i, (a, b) in [(1, 2), (3, 4)].enumerate():
        out = out + f"{i}{a}{b},"
    let sum = [(1, (2, 3)), (4, (5, 6))].map(((a, (b, c))) => a + b + c)
    f"{add((1, 2), 3)} {deep(((1, 2), (3, (4, 5))))} {x}{y} {q}{r} {out} {sum}"
"#;
    assert_eq!(shown(src), "6 12345 21 31 012,134, [6, 15]");
}

#[test]
fn recursive_enums_and_methods() {
    let src = r#"
enum Expr:
    Num(Int)
    Add(Expr, Expr)
    Mul(Expr, Expr)
    Neg(Expr)

    fn eval(self) -> Int:
        match self:
            case Expr.Num(n):
                n
            case Expr.Add(a, b):
                a.eval() + b.eval()
            case Expr.Mul(a, b):
                a.eval() * b.eval()
            case Expr.Neg(a):
                0 - a.eval()

fn simplify(e: Expr) -> Expr:
    match e:
        case Expr.Add(Expr.Num(0), x):
            simplify(x)
        case Expr.Mul(Expr.Num(1), x):
            simplify(x)
        case Expr.Neg(Expr.Neg(x)):
            simplify(x)
        case _:
            e

fn f() -> Text:
    let e = Expr.Add(Expr.Num(2), Expr.Mul(Expr.Num(3), Expr.Neg(Expr.Num(4))))
    let s = simplify(Expr.Neg(Expr.Neg(Expr.Add(Expr.Num(0), Expr.Num(7)))))
    f"{e.eval()} {s.eval()}"
"#;
    assert_eq!(shown(src), "-10 7");
}

#[test]
fn enums_with_traits_and_named_values() {
    let src = r#"
trait Describe:
    fn describe(self) -> Text: ...

enum Shape(Describe):
    Circle(r: Float)
    Rect(w: Float, h: Float)
    Empty

    fn describe(self) -> Text:
        match self:
            case Shape.Circle(r: r):
                f"circle {r}"
            case Shape.Rect(h: h, w: w):
                f"rect {w}x{h}"
            case Shape.Empty:
                "empty"

extend Shape:
    fn unit() -> Shape:
        Shape.Rect(w: 1.0, h: 1.0)

enum Maybe[T]:
    Just(value: T)
    Nothing

    fn or_else(self, d: T) -> T:
        match self:
            case Maybe.Just(value: v):
                v
            case Maybe.Nothing:
                d

fn f() -> Text:
    let m: Maybe[Int] = Maybe.Just(value: 4)
    let n: Maybe[Int] = Maybe.Nothing
    f"{Shape.Rect(h: 2.0, w: 3.0).describe()}|{Shape.Circle(r: 1.5).describe()}|{Shape.Empty.describe()}|{Shape.unit().describe()}|{m.or_else(0)}{n.or_else(9)}|{Shape.Rect(1.0, 2.0)}"
"#;
    assert_eq!(
        shown(src),
        "rect 3.0x2.0|circle 1.5|empty|rect 1.0x1.0|49|Shape.Rect(1.0, 2.0)"
    );
}

#[test]
fn aliases_and_converted_errors() {
    let src = r#"
type Id = Int
type Pair[T] = (T, T)
type Names = Map[Id, Text]

enum AppError:
    from Parse(Text)
    from Range(Int)

fn parse(s: Text) -> Result[Id, Text]:
    match s.to_int():
        case Some(n):
            Ok(n)
        case None:
            Err(f"not a number: {s}")

fn check(n: Id) -> Result[Id, Int]:
    if n > 10:
        return Err(n)
    Ok(n)

fn run(s: Text) -> Result[Id, AppError]:
    let n = parse(s)?
    let m = check(n)?
    Ok(m * 2)

fn swap(p: Pair[Id]) -> Pair[Id]:
    (p.1, p.0)

fn show(r: Result[Id, AppError]) -> Text:
    match r:
        case Ok(v):
            f"ok {v}"
        case Err(AppError.Parse(t)):
            f"parse: {t}"
        case Err(AppError.Range(n)):
            f"range {n}"

fn f() -> Text:
    let names: Names = {1: "one"}
    f"{show(run("4"))}|{show(run("x"))}|{show(run("40"))}|{swap((1, 2))}|{names[1]}"
"#;
    assert_eq!(
        shown(src),
        "ok 8|parse: not a number: x|range 40|(2, 1)|one"
    );
}

#[test]
fn enums_as_map_keys_and_in_comparisons() {
    let src = r#"
enum Level:
    Low
    Mid
    High

fn f() -> Text:
    var counts = {Level.High: 1, Level.Low: 2}
    counts[Level.Mid] = 5
    counts[Level.High] = counts[Level.High] + 10
    var out = ""
    for k in counts:
        out = out + f"{k}={counts[k]},"
    f"{out} {Level.Low < Level.High} {Level.High <= Level.Mid} {Level.Mid > Level.Low} {Level.Low >= Level.Low} {counts.get(Level.Low) ?? 0} {counts.contains_key(Level.Mid)}"
"#;
    assert_eq!(
        shown(src),
        "Level.Low=2,Level.Mid=5,Level.High=11, True False True True 2 True"
    );
    let src = r#"
enum Shape:
    Circle(Int)
    Empty

fn f() -> u64:
    let m = {Shape.Circle(1): 1, Shape.Circle(1): 2, Shape.Empty: 3}
    m.len()
"#;
    // A variant that holds a value is now a key (#447); two equal ones are one entry.
    assert_eq!(int(run(src, "f", vec![])), 2);
}

#[test]
fn values_are_shown_the_same_way_everywhere() {
    let src = r#"
type Reading:
    name: Text
    value: f32

enum Mark:
    Level(f32)
    Label(Text)

fn f() -> Text:
    let a: f32 = 0.1
    let b: f64 = 2.0
    let xs: List[f32] = [0.1, 0.25]
    let o: Option[f32] = Some(0.3)
    let r = Reading(name: "t", value: 0.1)
    let m = {"k": a}
    let marks = [Mark.Level(0.1), Mark.Label("x")]
    f"{a} {b} {xs} {o} {r} {m} {marks}|{str(a)} {str(xs)}|{[1.0, 2.5]} {("a", 1.0)} {["a, b", "c"]}|{1.0e16} {1.0e-5} {2.0 / 3.0}"
"#;
    assert_eq!(
        shown(src),
        "0.1 2.0 [0.1, 0.25] Some(0.3) Reading(name=\"t\", value=0.1) {\"k\": 0.1} [Mark.Level(0.1), Mark.Label(\"x\")]\
         |0.1 [0.1, 0.25]|[1.0, 2.5] (\"a\", 1.0) [\"a, b\", \"c\"]|1e+16 1e-05 0.6666666666666666"
    );
}

#[test]
fn f_string_formats_in_full() {
    let src = r#"
fn f() -> Text:
    let w = 6
    let n = 42
    let s = "hi"
    let x = 3.14159
    let a = f"{n:>{w}}|{n:<{w}}|{n:^{w}}|{s:>{w}}|{x:{w}.2f}|"
    let b = f"{n:+d} {-n:+d} {n: d} {n:#x} {n:#b} {n:#o} {255:08b} {n:+08d} {-n:=8d}|"
    let c = f"{12345.678:e} {12345.678:.2e} {0.00012:g} {1234567.0:g} {0.1:.3} {3.0:.3} {100000000.0:g}"
    let d = f"{1234567.891:,.2f} {1234567:_} {255:#_x} {255:_b} {65:c} {1.5:%} {0.256:.1%}"
    let e = f"{s!r} {s!s} {x!r} {s!r:>6}|{s=} {n=} {x = } {s=!s} {n=:>5} {n:5} {s:5}|{x:10}|"
    f"{a}\n{b}\n{c}\n{d}\n{e}"
"#;
    assert_eq!(
        shown(src),
        "    42|42    |  42  |    hi|  3.14|\n\
         +42 -42  42 0x2a 0b101010 0o52 11111111 +0000042 -     42|\n\
         1.234568e+04 1.23e+04 0.00012 1.23457e+06 0.1 3.0 1e+08\n\
         1,234,567.89 1_234_567 0xff 1111_1111 A 150.000000% 25.6%\n\
         \"hi\" hi 3.14159   \"hi\"|s=\"hi\" n=42 x = 3.14159 s=hi n=   42    42 hi   |   3.14159|"
    );
    for spec in ["q", ".f", "d", "x"] {
        let src = format!("fn f() -> Text:\n    let s = \"a\"\n    f\"{{s:{spec}}}\"\n");
        assert!(load(&src).call("f", vec![]).is_err(), "{spec}");
    }
}

#[test]
fn braces_raw_text_and_lines_in_f_strings() {
    let src = r#"
fn f() -> Text:
    let n = 3
    let name = "bo"
    let s = f"""Dear {name},
  you have {n:>3} items {{kept}}
  total: {n * 2:05d}"""
    let pattern = r"^\d{3}-\d{4}$"
    f"{{x}} {{{n}}} }}|{s}|{r"a\nb"}|{pattern} {pattern.len()}"
"#;
    assert_eq!(
        shown(src),
        "{x} {3} }|Dear bo,\n  you have   3 items {kept}\n  total: 00006|a\\nb|^\\d{3}-\\d{4}$ 13"
    );
}

#[test]
fn async_functions_run_when_awaited() {
    let src = r#"
async fn fetch(id: Int) -> Result[Text, Text]:
    await std.task.sleep(1)
    if id < 0:
        return Err(f"bad id {id}")
    Ok(f"item {id}")

async fn twice(id: Int) -> Result[Text, Text]:
    let a = await fetch(id)?
    let b = await fetch(id + 1)?
    Ok(f"{a}+{b}")

async fn fact(n: Int) -> Int:
    if n <= 1:
        return 1
    n * await fact(n - 1)

async fn run() -> Text:
    let one = await fetch(1)
    let both = await twice(5)
    let bad = await twice(-1)
    f"{one} {both} {bad} {await fact(10)}"

fn sync_run() -> Int:
    std.task.run(fact(5))
"#;
    assert_eq!(
        shown(&src.replace("async fn run()", "async fn f()")),
        "Ok(\"item 1\") Ok(\"item 5+item 6\") Err(\"bad id -1\") 3628800"
    );
    assert_eq!(int(run(src, "sync_run", vec![])), 120);
    // A call that is not awaited does not run.
    let src = r#"
async fn boom() -> Int:
    assert(False)
    1

fn f() -> Int:
    let t = boom()
    7
"#;
    assert_eq!(int(run(src, "f", vec![])), 7);
}

#[test]
fn gather_runs_tasks_at_the_same_time() {
    // The task that sleeps longest is first in the list and last to finish: they overlap.
    let src = r#"
async fn work(name: Text, ms: Int, log: List[Text]) -> Text:
    await std.task.sleep(ms)
    log.push(name)
    name

async fn f() -> Text:
    let log: List[Text] = []
    let out = await std.task.gather([work("slow", 400, log), work("mid", 200, log), work("fast", 10, log)])
    f"{out} {log}"
"#;
    assert_eq!(
        shown(src),
        "[\"slow\", \"mid\", \"fast\"] [\"fast\", \"mid\", \"slow\"]"
    );
    // The first failure, by position, is the result; an empty list is fine.
    let src = r#"
async fn ok(n: Int) -> Int:
    n

async fn bad(n: Int) -> Int:
    assert_eq(n, 0)
    n

async fn f() -> Text:
    let none: List[Int] = await std.task.gather([])
    let some = await std.task.gather([ok(1), ok(2), ok(3)])
    f"{none} {some}"

async fn g() -> List[Int]:
    await std.task.gather([ok(1), bad(5), ok(3)])
"#;
    assert_eq!(shown(src), "[] [1, 2, 3]");
    let e = load(src).call("g", vec![]).unwrap_err();
    assert!(e.message.contains("assert"), "{e}");
}

#[test]
fn async_endpoints_and_methods() {
    let src = r#"
from std.http import Status

type In:
    a: Int

type Out:
    b: Int

trait Source:
    async fn load(self) -> Int: ...

type Slow(Source):
    n: Int

    async fn load(self) -> Int:
        await std.task.sleep(1)
        self.n * 10

async fn total(sources: List[Source]) -> Int:
    var sum = 0
    for s in sources:
        sum = sum + await s.load()
    sum

@endpoint(POST, "/double")
async fn double(i: In) -> Result[Out, Status]:
    let t = await total([Slow(n: i.a), Slow(n: 1)])
    if t < 0:
        return Err(Status.BadRequest("negative"))
    Ok(Out(b: t))
"#;
    let i = load(src);
    let out = i.call_endpoint("double", &json!({"a": 4})).unwrap();
    assert_eq!(out, json!({"b": 50}));
    // `call` runs an `async fn` to the end.
    assert_eq!(int(run(src, "total", vec![Value::vec(vec![])])), 0);
    // The time functions.
    let src = r#"
fn f() -> Bool:
    let t0 = std.time.now()
    std.time.sleep(20)
    std.time.now() - t0 >= 0.015
"#;
    assert_eq!(run(src, "f", vec![]).to_string(), "True");
}

#[test]
fn a_spawned_task_goes_on_after_the_call_returns() {
    let src = r#"
let jobs: Map[Text, Text] = {}

async fn work(id: Text):
    await std.task.sleep(200)
    jobs.insert(id, "done")

async fn failing():
    await std.task.sleep(1)
    std.test.fail("boom")

fn start(id: Text) -> Text:
    jobs.insert(id, "queued")
    std.task.spawn(work(id))
    "accepted"

fn start_failing():
    std.task.spawn(failing())

fn status(id: Text) -> Text:
    jobs.get(id).unwrap_or("unknown")
"#;
    let wait = |i: &Interp, id: &str, want: &str| {
        for _ in 0..100 {
            if i.call("status", vec![Value::str(id)]).unwrap().to_string() == want {
                return true;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        false
    };

    // Shared (as `telvax serve` has it): the call returns first and the task finishes later.
    let shared = load(src).into_shared();
    let started = std::time::Instant::now();
    assert_eq!(
        shared
            .call("start", vec![Value::str("a")])
            .unwrap()
            .to_string(),
        "accepted"
    );
    assert!(started.elapsed() < std::time::Duration::from_millis(150));
    assert_eq!(
        shared
            .call("status", vec![Value::str("a")])
            .unwrap()
            .to_string(),
        "queued"
    );
    assert!(wait(&shared, "a", "done"));
    // A failing task does not reach the caller.
    assert!(shared.call("start_failing", vec![]).is_ok());

    // Not shared (`telvax run`): there is nothing to outlive the call, so it waits.
    let alone = load(src);
    alone.call("start", vec![Value::str("b")]).unwrap();
    assert_eq!(
        alone
            .call("status", vec![Value::str("b")])
            .unwrap()
            .to_string(),
        "done"
    );
}

#[test]
fn text_is_searched_with_patterns() {
    let src = r##"
fn has_digits(s: Text) -> Bool:
    std.text.matches(s, "[0-9]+")

fn first_word(s: Text) -> Text?:
    std.text.find(s, "[a-z]+")

fn words(s: Text) -> List[Text]:
    std.text.find_all(s, "[a-z]+")

fn mask(s: Text) -> Text:
    std.text.replace_all(s, "([0-9]{3})-([0-9]+)", "$1-xxxx")

fn broken(s: Text) -> Bool:
    std.text.matches(s, "(")
"##;
    let i = load(src);
    let call = |f: &str, s: &str| i.call(f, vec![Value::str(s)]).unwrap().to_string();
    assert_eq!(call("has_digits", "room 12"), "True");
    assert_eq!(call("has_digits", "no digits"), "False");
    assert_eq!(call("first_word", "42 abc def"), "Some(\"abc\")");
    assert_eq!(call("first_word", "42"), "None");
    assert_eq!(call("words", "ab 12 cd"), "[\"ab\", \"cd\"]");
    assert_eq!(call("mask", "call 555-1234 now"), "call 555-xxxx now");
    let e = i.call("broken", vec![Value::str("x")]).unwrap_err();
    assert!(e.to_string().contains("invalid pattern `(`"), "{e}");
}

#[test]
fn sql_needs_live_and_a_row_type() {
    let src = r#"
import std.db.postgres.PostgresClient

type Job:
    id: Text

let db = PostgresClient.connect("postgresql://localhost/none")

fn run() -> Result[Int, Text]:
    db.execute("DELETE FROM jobs WHERE id = $1", ["a"])
"#;
    let e = load(src).call("run", vec![]).unwrap_err();
    assert!(e.to_string().contains("needs `--live`"), "{e}");

    // The rows are a list of a type of the program.
    let (ast, _) = telvax_parser::parse(
        r#"
import std.db.postgres.PostgresClient

let db = PostgresClient.connect("postgresql://localhost/none")

fn rows() -> Result[Int, Text]:
    let rows: Int = db.query("SELECT 1", [])?
    Ok(rows)
"#,
    );
    let (_, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(
        diags
            .iter()
            .any(|d| d.message.contains("cannot infer the rows")),
        "{:?}",
        diags.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
}

#[test]
fn std_random_makes_ids_and_whole_numbers() {
    let src = r#"
fn id() -> Text:
    std.random.uuid()

fn same() -> Bool:
    std.random.uuid() == std.random.uuid()

fn roll() -> Int:
    var low = 0
    var high = 0
    for i in range(500):
        let n = std.random.int(1, 6)
        if n < 1 or n > 6:
            return -1
        if n == 1:
            low += 1
        if n == 6:
            high += 1
    low * 1000 + high

fn one() -> Int:
    std.random.int(-3, -3)

fn backwards() -> Int:
    std.random.int(2, 1)
"#;
    let id = text(run(src, "id", vec![]));
    assert_eq!(id.len(), 32, "{id}");
    assert!(
        id.chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
        "{id}"
    );
    // Version 4, variant 10xx.
    assert_eq!(&id[12..13], "4", "{id}");
    assert!("89ab".contains(&id[16..17]), "{id}");
    assert!(matches!(run(src, "same", vec![]), Value::Bool(false)));
    let counts = int(run(src, "roll", vec![]));
    assert!(
        counts > 0 && counts / 1000 > 0 && counts % 1000 > 0,
        "the ends were never drawn: {counts}"
    );
    assert_eq!(int(run(src, "one", vec![])), -3);
    let e = load(src).call("backwards", vec![]).unwrap_err();
    assert!(e.to_string().contains("low (2) is above high (1)"), "{e}");
}

#[test]
fn a_let_in_capitals_has_methods_and_fields() {
    let src = r#"
type Config:
    name: Text
    size: Int

let LIMITS: Map[Text, Int] = {"a": 1}
let NAMES: List[Text] = ["x"]
let TITLE = "Sentiment"
let CONFIG = Config(name: "api", size: 3)

fn run() -> Int:
    LIMITS.insert("b", 2)
    NAMES.push("y")
    var n = std.math.to_int(LIMITS.len()) + std.math.to_int(NAMES.len())
    if LIMITS.contains_key("b") and TITLE.starts_with("Sent") and not TITLE.is_empty():
        n += 10
    n + CONFIG.size + std.math.to_int(CONFIG.name.len())
"#;
    // 2 entries + 2 names + 10 + 3 + 3
    assert_eq!(int(run(src, "run", vec![])), 20);
}

#[test]
fn a_length_and_a_signed_number_can_be_compared_and_subtracted() {
    let src = r#"
let LIMIT = 3

fn over(xs: List[Int]) -> Bool:
    xs.len() > LIMIT

fn before_last(xs: List[Int], i: Int) -> Bool:
    xs.len() - 1 > i

fn spare(xs: List[Int]) -> Int:
    let n: Int = 2
    xs.len() - n

fn run() -> Int:
    var score = 0
    if over([1, 2, 3, 4]):
        score += 1
    if not over([1, 2]):
        score += 10
    if before_last([1, 2, 3], 1):
        score += 100
    score + spare([1, 2, 3, 4, 5])
"#;
    assert_eq!(int(run(src, "run", vec![])), 114);
}

#[test]
fn spawn_tells_on_error_when_the_task_fails() {
    let src = r#"
let seen: Map[Text, Text] = {}

async fn boom(id: Text):
    let nothing: Int? = None
    nothing.unwrap()

async fn fine(id: Text):
    seen.insert(id, "done")

fn note(message: Text):
    seen.insert("error", message)

fn run() -> Text:
    std.task.spawn(fine("a"), note)
    std.task.spawn(boom("b"), note)
    seen.get("a").unwrap_or("-") + "|" + seen.get("error").unwrap_or("none")
"#;
    let out = text(run(src, "run", vec![]));
    assert!(out.starts_with("done|"), "{out}");
    assert!(!out.ends_with("|none"), "{out}");
}

#[test]
fn a_cache_drops_the_least_recently_used_and_forgets_after_its_ttl() {
    let src = r#"
let cache = std.cache.new(2, 0.2)
let big = std.cache.new(1000, 60.0)

fn lru() -> Text:
    cache.clear()
    cache.set("a", 1)
    cache.set("b", 2)
    cache.get("a")
    cache.set("c", 3)
    let a = cache.get("a").unwrap_or(0)
    let b = cache.get("b").unwrap_or(0)
    let c = cache.get("c").unwrap_or(0)
    f"{a}{b}{c}|{cache.len()}"

fn ttl() -> Text:
    cache.clear()
    cache.set("k", 7)
    let fresh = cache.get("k").unwrap_or(0)
    std.time.sleep(300)
    f"{fresh}{cache.get("k").unwrap_or(0)}"

fn many() -> Int:
    for i in range(3000):
        big.set(f"key{i}", i)
    std.math.to_int(big.len())

fn removed() -> Text:
    big.clear()
    big.set("x", "v")
    let gone = big.remove("x").unwrap_or("none")
    let again = big.remove("x").unwrap_or("none")
    f"{gone}{again}{big.clear()}"

fn bad() -> Int:
    let c = std.cache.new(0, 5.0)
    0
"#;
    assert_eq!(text(run(src, "lru", vec![])), "103|2");
    assert_eq!(text(run(src, "ttl", vec![])), "70");
    // The shards each keep their share of the limit, so the whole stays at or under it.
    let n = int(run(src, "many", vec![]));
    assert!(n <= 1000 && n > 800, "{n}");
    assert_eq!(text(run(src, "removed", vec![])), "vnone0");
    let e = load(src).call("bad", vec![]).unwrap_err();
    assert!(e.to_string().contains("must be above 0"), "{e}");
}

#[test]
fn names_are_read_in_place_before_and_after_the_globals_are_ready() {
    let src = r#"
type Table:
    names: List[Text]
    scores: Map[Text, Int]

let NAMES: List[Text] = ["a", "b", "c"]
let TABLE = Table(names: ["x", "y"], scores: {"k": 7})
# Read while the globals are still being made.
let FIRST = NAMES[0]
let COUNT = std.math.to_int(NAMES.len()) + std.math.to_int(TABLE.names.len())
let SEVEN = TABLE.scores["k"]

fn run() -> Int:
    let local = TABLE
    var n = COUNT + SEVEN
    if FIRST == "a" and TABLE.names.contains("y") and local.scores.contains_key("k"):
        n += 100
    n + local.scores["k"] + std.math.to_int(local.names[1].len())
"#;
    // COUNT 5 + SEVEN 7 + 100 + 7 + 1
    assert_eq!(int(run(src, "run", vec![])), 120);
}

#[test]
fn a_pattern_is_compiled_once_and_used_many_times() {
    let src = r#"
fn run() -> Int:
    var hits = 0
    for i in range(2000):
        if std.text.matches("abc123", "^[a-z]+[0-9]+$"):
            hits += 1
        hits += std.math.to_int(std.text.find_all("a1 b2 c3", "[a-z][0-9]").len()) - 3
    hits
"#;
    assert_eq!(int(run(src, "run", vec![])), 2000);
}

#[test]
fn counters_can_have_labels() {
    let src = r#"
fn run() -> Int:
    std.metrics.count("lbl_requests_total", {"language": "en", "sentiment": "positive"})
    std.metrics.count("lbl_requests_total", {"sentiment": "positive", "language": "en"}, 4)
    std.metrics.count("lbl_requests_total", {"language": "pt", "sentiment": "a\"b"})
    std.metrics.count("lbl_plain")
    std.metrics.count("lbl_plain", 2)
    0

fn bad_name() -> Int:
    std.metrics.count("has space", {"a": "b"})
    0

fn bad_label() -> Int:
    std.metrics.count("lbl_x", {"1a": "b"})
    0

fn bad_plain_name() -> Int:
    std.metrics.count("cache hit")
    0
"#;
    run(src, "run", vec![]);
    let all = telvax_runtime::counters();
    let get = |k: &str| all.iter().find(|(n, _)| n == k).map(|(_, v)| *v);
    // Same labels in another order are the same counter.
    assert_eq!(
        get(r#"lbl_requests_total{language="en",sentiment="positive"}"#),
        Some(5)
    );
    assert_eq!(
        get(r#"lbl_requests_total{language="pt",sentiment="a\"b"}"#),
        Some(1)
    );
    assert_eq!(get("lbl_plain"), Some(3));
    let e = load(src).call("bad_name", vec![]).unwrap_err();
    assert!(e.to_string().contains("not a counter name"), "{e}");
    // A counter without labels is listed under its own name, so it needs a name Prometheus reads.
    let e = load(src).call("bad_plain_name", vec![]).unwrap_err();
    assert!(
        e.to_string().contains("`cache hit` is not a counter name"),
        "{e}"
    );
    let e = load(src).call("bad_label", vec![]).unwrap_err();
    assert!(e.to_string().contains("not a label name"), "{e}");
}

#[test]
fn a_gauge_holds_the_last_value() {
    let src = r#"
fn run() -> Int:
    std.metrics.set("gauge_cache_size", 10)
    std.metrics.set("gauge_cache_size", 7.5)
    std.metrics.set("gauge_jobs", 3, {"queue": "high"})
    std.metrics.set("gauge_jobs", 1, {"queue": "high"})
    std.metrics.set("gauge_jobs", 2, {"queue": "low"})
    0

fn bad_name() -> Int:
    std.metrics.set("has space", 1)
    0

fn bad_label() -> Int:
    std.metrics.set("gauge_x", 1, {"1a": "b"})
    0

fn set_a_counter() -> Int:
    std.metrics.count("gauge_is_a_counter")
    std.metrics.set("gauge_is_a_counter", 1)
    0

fn count_a_gauge() -> Int:
    std.metrics.set("gauge_is_a_gauge", 1)
    std.metrics.count("gauge_is_a_gauge")
    0

fn count_a_labelled_gauge() -> Int:
    std.metrics.set("gauge_is_a_labelled_gauge", 1, {"a": "b"})
    std.metrics.count("gauge_is_a_labelled_gauge", {"a": "c"})
    0
"#;
    run(src, "run", vec![]);
    let all = telvax_runtime::gauges();
    let get = |k: &str| all.iter().find(|(n, _)| n == k).map(|(_, v)| *v);
    // The last call wins, and an `Int` is read as a `Float`.
    assert_eq!(get("gauge_cache_size"), Some(7.5));
    assert_eq!(get(r#"gauge_jobs{queue="high"}"#), Some(1.0));
    assert_eq!(get(r#"gauge_jobs{queue="low"}"#), Some(2.0));

    let message = |f: &str| load(src).call(f, vec![]).unwrap_err().to_string();
    assert!(message("bad_name").contains("`has space` is not a gauge name"));
    assert!(message("bad_label").contains("not a label name"));
    // A name is a counter or a gauge, not both.
    assert!(
        message("set_a_counter")
            .contains("`gauge_is_a_counter` is a counter: use `std.metrics.count`")
    );
    assert!(
        message("count_a_gauge").contains("`gauge_is_a_gauge` is a gauge: use `std.metrics.set`")
    );
    assert!(message("count_a_labelled_gauge").contains("is a gauge"));
    // A refused call changes nothing.
    assert_eq!(get("gauge_is_a_counter"), None);
}

#[test]
fn a_gauge_name_has_a_limit_of_label_sets() {
    let src = r#"
fn run() -> Text:
    for i in range(1100):
        std.metrics.set("gauge_many", i, {"id": f"{i}"})
    "unreachable"
"#;
    let e = load(src).call("run", vec![]).unwrap_err();
    assert!(
        e.to_string()
            .contains("std.metrics.set: `gauge_many` has 1000 label sets"),
        "{e}"
    );
}

#[test]
fn a_counter_name_has_a_limit_of_label_sets() {
    let src = r#"
fn run() -> Text:
    for i in range(1100):
        std.metrics.count("lbl_many_total", {"id": f"{i}"})
    "unreachable"
"#;
    let e = load(src).call("run", vec![]).unwrap_err();
    assert!(e.to_string().contains("1000 label sets"), "{e}");
}

#[test]
fn case_conversion_keeps_ascii_and_unicode_right() {
    let src = r#"
fn run() -> Text:
    let words = ["abc", "ABC", "aBc", "ÀÉ", "àé", "ǅ", "straße"]
    var out = ""
    for w in words:
        out = out + w.to_lowercase() + "/" + w.to_uppercase() + " "
    out
"#;
    assert_eq!(
        text(run(src, "run", vec![])),
        "abc/ABC abc/ABC abc/ABC àé/ÀÉ àé/ÀÉ ǆ/Ǆ straße/STRASSE "
    );
}

#[test]
fn joined_text_is_the_same_short_or_long() {
    let src = r#"
fn run() -> Int:
    var long = ""
    for i in range(300):
        long = long + "é"
    let short = "ab" + "cd"
    let both = long + short
    std.math.to_int(both.len()) * 100 + std.math.to_int(short.len())
"#;
    // 300 characters of 2 bytes, then 4 bytes: 604 bytes; the short text has 4.
    assert_eq!(int(run(src, "run", vec![])), 604 * 100 + 4);
}

#[test]
fn contains_looks_at_the_list_in_place() {
    let src = r#"
fn run() -> Int:
    let xs = ["a", "b"]
    var n = 0
    if xs.contains("b"):
        n += 1
    xs.push("c")
    if xs.contains("c"):
        n += 10
    if not xs.contains("z"):
        n += 100
    n
"#;
    assert_eq!(int(run(src, "run", vec![])), 111);
}

#[test]
fn a_call_counts_once_for_a_mock_and_uses_its_arguments() {
    let src = r#"
fn double(x: Int) -> Int:
    x * 2

fn run() -> Int:
    double(double(3)) + double(1)

fn test_calls_are_counted_once():
    std.test.mock(double, x => 100 + x)
    assert_eq(run(), 203 + 101)
    assert_eq(std.test.calls(double), 3)
"#;
    let interp = load(src);
    assert_eq!(
        int(interp.call("run", vec![]).unwrap()),
        2 * (2 * 3) + 2,
        "without a mock"
    );
    interp
        .call("test_calls_are_counted_once", vec![])
        .unwrap_or_else(|e| panic!("runtime error: {e}"));
}

#[test]
fn comparing_and_joining_with_a_text_literal() {
    let src = r#"
type Box:
    label: Text

fn run() -> Int:
    let a = "never"
    let b = Box(label: "so")
    var n = 0
    if a == "never":
        n += 1
    if a != "never":
        n += 10
    if b.label == "so":
        n += 100
    if 5 == 5:
        n += 1000
    let joined = a + " " + b.label
    if joined == "never so":
        n += 10000
    n
"#;
    assert_eq!(int(run(src, "run", vec![])), 11101);
}

#[test]
fn a_value_stays_small() {
    // A `Value` is moved and copied at every step of the interpreter; keep it to a tag and two words.
    assert!(
        std::mem::size_of::<Value>() <= 24,
        "Value grew to {} bytes",
        std::mem::size_of::<Value>()
    );
}

/// Runs `run()` of `src` with compiled code and with the tree walker (a step limit turns compiled
/// code off) and gives both results.
fn both_ways(src: &str) -> (String, String) {
    let shown = |interp: &Interp| match interp.call("run", vec![]) {
        Ok(v) => format!("{v}"),
        Err(e) => format!("error: {e}"),
    };
    let compiled = load(src);
    let walked = load(src);
    walked.set_step_limit(u64::MAX - 1);
    (shown(&compiled), shown(&walked))
}

#[test]
fn compiled_code_and_the_tree_walker_agree() {
    let programs = [
        // Numbers, loops, early return and recursion.
        r#"
fn fib(n: Int) -> Int:
    if n < 2:
        return n
    fib(n - 1) + fib(n - 2)

fn first_over(limit: Int) -> Int:
    for i in range(1000):
        if i * i > limit:
            return i
    -1

fn run() -> Int:
    var total = 0
    var k = 0
    while k < 10:
        total += fib(k)
        k += 1
    total + first_over(500) * 1000
"#,
        // Structs, assignment through fields and indexes, methods on lists and maps.
        r#"
type Item:
    name: Text
    qty: Int
    price: Float

fn run() -> Text:
    var items = [Item(name: "a", qty: 1, price: 2.5), Item(name: "b", qty: 3, price: 1.25)]
    items[1].qty = items[1].qty + 4
    var stock: Map[Text, Int] = {"x": 1}
    stock["y"] = 5
    stock["x"] += 2
    var total = 0.0
    for it in items:
        total += it.price * 2.0 + 0.5
    f"{items[1].qty} {total} {stock.len()} {stock.get("x")} {stock.contains_key("z")}"
"#,
        // Option, Result, `?`, match with guards, enums and closures.
        r#"
enum Shape:
    Circle(Float)
    Square(Float)
    Empty

fn area(s: Shape) -> Float:
    match s:
        case Shape.Circle(r) if r > 10.0:
            -1.0
        case Shape.Circle(r):
            3.0 * r * r
        case Shape.Square(a):
            a * a
        case Shape.Empty:
            0.0

fn parse(s: Text) -> Result[Int, Text]:
    match s.to_int():
        case Some(n):
            Ok(n)
        case None:
            Err("bad " + s)

fn sum_two(a: Text, b: Text) -> Result[Int, Text]:
    let x = parse(a)?
    let y = parse(b)?
    Ok(x + y)

fn run() -> Text:
    let shapes = [Shape.Circle(2.0), Shape.Square(3.0), Shape.Empty, Shape.Circle(11.0)]
    let areas = shapes.map(s => area(s))
    let ok = sum_two("4", "5")
    let bad = sum_two("4", "x")
    f"{areas} {ok} {bad}"
"#,
        // Text: literals, joining, case, comparisons, f-string formats, indexing.
        r#"
fn run() -> Text:
    let words = ["Hello", "WORLD", "ünï", "abc"]
    var out = ""
    for w in words:
        if w == "abc":
            out = out + "!"
        elif w != "Hello":
            out = out + w.to_lowercase() + w.to_uppercase()
        else:
            out = out + w + " "
    f"{out} {words[0]} {words[-1]} {3.5:.2f} {out.len()}"
"#,
        // A failure: the same message either way.
        r#"
fn run() -> Int:
    let xs = [1, 2, 3]
    xs[5]
"#,
        r#"
fn run() -> Int:
    var n = 9223372036854775807
    n + 1
"#,
    ];
    for (i, src) in programs.iter().enumerate() {
        let (compiled, walked) = both_ways(src);
        assert_eq!(compiled, walked, "program {i}");
    }
}

#[test]
fn logarithm_and_exponential() {
    let src = r#"
fn f() -> Text:
    f"{std.math.ln(1.0)} {std.math.exp(0.0)} {std.math.log2(8.0)} {std.math.log10(1000.0)} {std.math.ln(std.math.exp(2.0))} {std.math.round(std.math.exp(std.math.ln(5)))} {std.math.log2(8)}"
"#;
    assert_eq!(shown(src), "0.0 1.0 3.0 3.0 2.0 5.0 3.0");
    // IEEE 754: the edges are values, not errors.
    let src = r#"
fn f() -> Text:
    f"{std.math.ln(0.0)} {std.math.ln(-1.0)} {std.math.log2(0.0)} {std.math.log10(-2.0)} {std.math.exp(1000.0)} {std.math.exp(-1000.0)}"
"#;
    assert_eq!(shown(src), "-inf nan -inf nan inf 0.0");
}

#[test]
fn directories_listing_copy_and_remove() {
    let dir = std::env::temp_dir().join(format!("telvax-dirs-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let root = dir.to_str().unwrap().to_string();
    let src = r#"
fn status(r: Result[(), Text]) -> Text:
    match r:
        case Ok(_):
            "ok"
        case Err(e):
            e

fn names(r: Result[List[Text], Text]) -> Text:
    match r:
        case Ok(items):
            std.text.join(items, ",")
        case Err(e):
            e

fn make(path: Text) -> Text:
    status(std.fs.create_dir(path))

fn put(path: Text, body: Text) -> Text:
    status(std.fs.write(path, body))

fn list(path: Text) -> Text:
    names(std.fs.list_dir(path))

fn walk(path: Text) -> Text:
    names(std.fs.walk(path))

fn copy(a: Text, b: Text) -> Text:
    status(std.fs.copy(a, b))

fn remove(path: Text) -> Text:
    status(std.fs.remove(path))
"#;
    let i = load(src);
    let call = |f: &str, args: &[&str]| -> String {
        text(
            i.call(f, args.iter().map(|a| Value::str(*a)).collect())
                .unwrap(),
        )
    };
    let p = |name: &str| format!("{root}/{name}");
    // The parents come with it, and a second call is not an error.
    assert_eq!(call("make", &[&p("a/b")]), "ok");
    assert_eq!(call("make", &[&p("a/b")]), "ok");
    assert_eq!(call("put", &[&p("a/z.txt"), "z"]), "ok");
    assert_eq!(call("put", &[&p("a/b/y.txt"), "y"]), "ok");
    assert_eq!(call("put", &[&p("top.txt"), "t"]), "ok");
    // Names, in order, for one level; files at any depth, as paths that start with the argument.
    assert_eq!(call("list", &[&p("a")]), "b,z.txt");
    assert_eq!(
        call("walk", &[&root]),
        format!("{},{},{}", p("a/b/y.txt"), p("a/z.txt"), p("top.txt"))
    );
    assert!(call("list", &[&p("nope")]).starts_with("cannot read"));
    // copy replaces the target; a missing target directory is an error that names both paths.
    assert_eq!(call("copy", &[&p("top.txt"), &p("a/copy.txt")]), "ok");
    assert_eq!(std::fs::read_to_string(p("a/copy.txt")).unwrap(), "t");
    assert!(call("copy", &[&p("top.txt"), &p("no/dir/x.txt")]).starts_with("cannot copy"));
    // remove takes a file or an empty directory and never a tree.
    assert_eq!(call("remove", &[&p("a/copy.txt")]), "ok");
    assert!(call("remove", &[&p("a")]).starts_with("cannot remove"));
    assert!(std::path::Path::new(&p("a/z.txt")).exists());
    assert_eq!(call("remove", &[&p("a/b/y.txt")]), "ok");
    assert_eq!(call("remove", &[&p("a/b")]), "ok");
    assert!(call("remove", &[&p("a/b")]).starts_with("cannot remove"));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn json_with_an_indent_and_table_to_rows_as_a_method() {
    let src = r#"
type Pair:
    a: Int
    b: Text

fn compact() -> Text:
    std.json.stringify(Pair(a: 1, b: "x"))

fn indented(n: Int) -> Text:
    std.json.stringify([Pair(a: 1, b: "x\ny")], n)

fn empty() -> Text:
    std.json.stringify([], 2)

fn rows() -> u64:
    let t: Table[Pair] = std.table.from_rows([Pair(a: 1, b: "x"), Pair(a: 2, b: "y")])
    let r: List[Pair] = t.to_rows()
    r.len() + std.table.to_rows(t).len()
"#;
    let i = load(src);
    assert_eq!(
        text(i.call("compact", vec![]).unwrap()),
        r#"{"a":1,"b":"x"}"#
    );
    assert_eq!(
        text(i.call("indented", vec![Value::Int(2)]).unwrap()),
        "[\n  {\n    \"a\": 1,\n    \"b\": \"x\\ny\"\n  }\n]"
    );
    // A level is as wide as asked, and an indent of 0 or less is the compact text.
    assert_eq!(
        text(i.call("indented", vec![Value::Int(4)]).unwrap()),
        "[\n    {\n        \"a\": 1,\n        \"b\": \"x\\ny\"\n    }\n]"
    );
    assert_eq!(
        text(i.call("indented", vec![Value::Int(0)]).unwrap()),
        r#"[{"a":1,"b":"x\ny"}]"#
    );
    assert_eq!(text(i.call("empty", vec![]).unwrap()), "[]");
    // The method and the function are the same call.
    assert_eq!(format!("{}", i.call("rows", vec![]).unwrap()), "4");
}

#[test]
fn gamma_functions_are_reachable_from_a_program() {
    let src = r#"
fn near(a: Float, b: Float) -> Bool:
    std.math.abs(a - b) < 0.000001

fn f() -> Text:
    f"{near(std.math.ln_gamma(5.0), std.math.ln(24.0))} {near(std.math.digamma(1.0), -0.5772156649015329)} {near(std.math.ln_gamma(3), std.math.ln(2.0))} {std.math.ln_gamma(0.0)} {std.math.digamma(-1.0)}"
"#;
    assert_eq!(shown(src), "True True True inf nan");
}

#[test]
fn paths_are_joined_and_taken_apart_without_the_disk() {
    let src = r#"
fn opt(o: Text?) -> Text:
    o.unwrap_or("<none>")

fn join(a: Text, b: Text) -> Text:
    std.path.join(a, b)

fn parent(p: Text) -> Text:
    opt(std.path.parent(p))

fn name(p: Text) -> Text:
    opt(std.path.file_name(p))

fn ext(p: Text) -> Text:
    opt(std.path.extension(p))

fn rel(p: Text, base: Text) -> Text:
    opt(std.path.relative(p, base))
"#;
    let i = load(src);
    let call = |f: &str, args: &[&str]| -> String {
        text(
            i.call(f, args.iter().map(|a| Value::str(*a)).collect())
                .unwrap(),
        )
    };
    assert_eq!(call("join", &["reports", "a.json"]), "reports/a.json");
    assert_eq!(call("join", &["reports/", "a.json"]), "reports/a.json");
    assert_eq!(call("join", &["", "a.json"]), "a.json");
    // An absolute part replaces what came before.
    assert_eq!(call("join", &["reports", "/tmp/a.json"]), "/tmp/a.json");
    assert_eq!(call("parent", &["a/b.txt"]), "a");
    assert_eq!(call("parent", &["b.txt"]), "");
    assert_eq!(call("parent", &["/"]), "<none>");
    assert_eq!(call("parent", &[""]), "<none>");
    assert_eq!(call("name", &["a/b.txt"]), "b.txt");
    assert_eq!(call("name", &["a/b/"]), "b");
    assert_eq!(call("name", &["a/.."]), "<none>");
    assert_eq!(call("ext", &["a/b.tar.gz"]), "gz");
    assert_eq!(call("ext", &["a/b"]), "<none>");
    assert_eq!(call("ext", &["a/.hidden"]), "<none>");
    assert_eq!(call("rel", &["a/b/c.txt", "a"]), "b/c.txt");
    assert_eq!(call("rel", &["a/b", "a/b"]), "");
    // Parts are compared, not characters.
    assert_eq!(call("rel", &["ab/c", "a"]), "<none>");
    assert_eq!(call("rel", &["x/c", "a"]), "<none>");
}

#[test]
fn dropna_drops_the_rows_with_no_value_in_the_named_columns() {
    let src = r#"
type Row:
    id: Int
    score: Float?
    w: Float

fn make() -> Table[Row]:
    std.table.from_rows([Row(id: 1, score: Some(1.0), w: 1.0), Row(id: 2, score: None, w: 2.0), Row(id: 3, score: Some(3.0), w: std.math.sqrt(-1.0)), Row(id: 4, score: Some(4.0), w: 4.0)])

fn f() -> Text:
    let t = make()
    let ids = t.dropna(["score", "w"]).to_rows().map(r => r.id)
    f"{t.dropna(["score"]).len()} {t.dropna(["w"]).len()} {t.dropna(["score", "w"]).len()} {t.dropna([]).len()} {std.table.dropna(t, ["id"]).len()} {ids}"

fn missing() -> u64:
    make().dropna(["nope"]).len()
"#;
    assert_eq!(shown(src), "3 3 2 4 4 [1, 4]");
    let e = load(src).call("missing", vec![]).unwrap_err().to_string();
    assert!(e.contains("nope") && e.contains("score"), "{e}");
}

#[test]
fn time_is_written_and_read_in_utc() {
    let src = r#"
fn fmt(t: Float, p: Text) -> Text:
    std.time.format(t, p)

fn read(s: Text, p: Text) -> Text:
    match std.time.parse(s, p):
        case Ok(t):
            f"{t}"
        case Err(e):
            e
"#;
    let i = load(src);
    let fmt = |t: f64, p: &str| text(i.call("fmt", vec![Value::Float(t), Value::str(p)]).unwrap());
    let read = |s: &str, p: &str| text(i.call("read", vec![Value::str(s), Value::str(p)]).unwrap());
    assert_eq!(fmt(0.0, "%Y%m%d-%H%M%S"), "19700101-000000");
    assert_eq!(
        fmt(1_700_000_000.0, "%Y-%m-%d %H:%M:%S"),
        "2023-11-14 22:13:20"
    );
    // A fraction of a second is kept, and a time before 1970 is fine.
    assert_eq!(fmt(1.5, "%S%.3f"), "01.500");
    assert_eq!(fmt(-86_400.0, "%Y-%m-%d"), "1969-12-31");
    // The inverse, with a date and time, a date alone (midnight) and an offset.
    assert_eq!(
        read("2023-11-14 22:13:20", "%Y-%m-%d %H:%M:%S"),
        "1700000000.0"
    );
    assert_eq!(read("2023-11-14", "%Y-%m-%d"), "1699920000.0");
    assert_eq!(
        read("2023-11-14T23:13:20+01:00", "%Y-%m-%dT%H:%M:%S%:z"),
        "1700000000.0"
    );
    assert!(read("nope", "%Y-%m-%d").starts_with("cannot read `nope`"));
    // A pattern that is not one is an error, not a panic.
    let e = i
        .call("fmt", vec![Value::Float(0.0), Value::str("%Q")])
        .unwrap_err()
        .to_string();
    assert!(e.contains("not a valid pattern"), "{e}");
}

#[test]
fn dates_durations_and_time_zones() {
    let src = r#"
fn year(t: Float) -> Int:
    std.time.year(t)

fn month(t: Float) -> Int:
    std.time.month(t)

fn day(t: Float) -> Int:
    std.time.day(t)

fn minute(t: Float) -> Int:
    std.time.minute(t)

fn second(t: Float) -> Int:
    std.time.second(t)

fn make_date(y: Int, m: Int, d: Int) -> Date:
    std.time.date(y, m, d)

fn make_stamp(y: Int, mo: Int, d: Int, h: Int, mi: Int, s: Int) -> Timestamp:
    std.time.datetime(y, mo, d, h, mi, s)

fn add_day(d: Date) -> Date:
    std.time.add_days(d, 1)

fn add_day_to_stamp(t: Timestamp) -> Timestamp:
    std.time.add_days(t, 1)

fn duration_seconds(s: Float) -> Float:
    let d = std.time.duration(s)
    d.seconds()

fn duration_hours(s: Float) -> Float:
    let d = std.time.duration(s)
    d.hours()

fn duration_compare(a: Float, b: Float) -> Int:
    let x = std.time.duration(a)
    let y = std.time.duration(b)
    x.compare(y)

fn epoch(t: Timestamp) -> Float:
    std.time.epoch(t)

fn offset(t: Float) -> Float:
    match std.time.zone_offset(t, "America/Sao_Paulo"):
        case Ok(o):
            o
        case Err(_):
            -9999.0

fn written(t: Float) -> Text:
    match std.time.in_zone(t, "America/Sao_Paulo"):
        case Ok(s):
            s
        case Err(e):
            e

fn read(s: Text) -> Float:
    match std.time.from_zone(s, "America/Sao_Paulo"):
        case Ok(t):
            t
        case Err(_):
            -9999.0

fn next_day(t: Float) -> Float:
    match std.time.add_days_in_zone(t, 1, "America/New_York"):
        case Ok(x):
            x
        case Err(_):
            -9999.0
"#;
    let i = load(src);
    let call = |f: &str, args| i.call(f, args).unwrap();
    assert_eq!(int(call("year", vec![Value::Float(1_700_000_000.0)])), 2023);
    assert_eq!(int(call("month", vec![Value::Float(1_700_000_000.0)])), 11);
    assert_eq!(int(call("day", vec![Value::Float(1_700_000_000.0)])), 14);
    assert_eq!(int(call("minute", vec![Value::Float(1_700_000_000.0)])), 13);
    assert_eq!(int(call("second", vec![Value::Float(1_700_000_000.0)])), 20);
    assert_eq!(
        text(call(
            "make_date",
            vec![Value::Int(2026), Value::Int(12), Value::Int(3)]
        )),
        "2026-12-03"
    );
    let stamp = text(call(
        "make_stamp",
        vec![
            Value::Int(2023),
            Value::Int(11),
            Value::Int(14),
            Value::Int(22),
            Value::Int(13),
            Value::Int(20),
        ],
    ));
    assert_eq!(stamp, "2023-11-14T22:13:20Z");
    assert_eq!(
        text(call("add_day", vec![Value::str("2026-12-03")])),
        "2026-12-04"
    );
    assert_eq!(
        text(call("add_day_to_stamp", vec![Value::str(stamp.as_str())])),
        "2023-11-15T22:13:20Z"
    );
    assert_eq!(
        float(call("duration_seconds", vec![Value::Float(3600.0)])),
        3600.0
    );
    assert_eq!(
        float(call("duration_hours", vec![Value::Float(7200.0)])),
        2.0
    );
    assert_eq!(
        int(call(
            "duration_compare",
            vec![Value::Float(60.0), Value::Float(120.0)]
        )),
        -1
    );
    // Sao Paulo is UTC-3 in January, with no daylight saving since 2019.
    let january = text(call(
        "make_stamp",
        vec![
            Value::Int(2026),
            Value::Int(1),
            Value::Int(15),
            Value::Int(12),
            Value::Int(0),
            Value::Int(0),
        ],
    ));
    let t = float(call("epoch", vec![Value::str(january.as_str())]));
    assert_eq!(float(call("offset", vec![Value::Float(t)])), -10800.0);
    assert_eq!(
        text(call("written", vec![Value::Float(t)])),
        "2026-01-15T09:00:00-03:00"
    );
    assert_eq!(
        float(call("read", vec![Value::str("2026-01-15T09:00:00-03:00")])),
        t
    );
    // New York goes from -05:00 to -04:00 on 2026-03-08: the wall-clock day is 23 hours.
    let march = text(call(
        "make_stamp",
        vec![
            Value::Int(2026),
            Value::Int(3),
            Value::Int(7),
            Value::Int(12),
            Value::Int(0),
            Value::Int(0),
        ],
    ));
    let before = float(call("epoch", vec![Value::str(march.as_str())]));
    assert_eq!(
        float(call("next_day", vec![Value::Float(before)])) - before,
        82_800.0
    );
}

#[test]
fn charts_are_svg_text_a_program_can_write() {
    let src = r#"
fn f() -> Text:
    let bars = std.plot.bar(["north", "south"], [3.0, 5.5], "Sales & costs")
    let hist = std.plot.histogram([1, 2, 2, 3, 3, 3, 4, 4, 4, 4], 4, "Spread")
    let lines = std.plot.line([1, 2, 3], [2.5, 1.0, 4.0], "Trend")
    f"{bars.starts_with("<svg")} {bars.contains("Sales &amp; costs")} {bars == std.plot.bar(["north", "south"], [3.0, 5.5], "Sales & costs")} {hist.contains("</svg>")} {lines.contains("<polyline")}"

fn mismatch() -> Text:
    std.plot.bar(["a"], [1.0, 2.0], "t")
"#;
    assert_eq!(shown(src), "True True True True True");
    let e = load(src).call("mismatch", vec![]).unwrap_err().to_string();
    assert!(e.contains("1 label(s) for 2 value(s)"), "{e}");
}

#[test]
fn an_endpoint_can_answer_with_text_or_a_page() {
    let src = r#"
import std.http.Response
import std.http.Status

@endpoint(GET, "/page")
fn page() -> Result[Response, Status]:
    Ok(Response.html("<h1>hi \"there\"</h1>"))

@endpoint(GET, "/note")
fn note() -> Result[Response, Status]:
    Ok(Response.text("plain\nnote").status(201).header("X-Id", "7"))

@endpoint(GET, "/csv")
fn csv() -> Result[Response, Status]:
    Ok(Response.text("a,b\n1,2\n").header("Content-Type", "text/csv"))
"#;
    let i = load(src);
    let none = std::collections::BTreeMap::new();
    let req = telvax_runtime::RequestInfo::default();
    let call = |name: &str| {
        i.call_endpoint_reply(name, &none, &json!(null), &req)
            .unwrap()
    };
    // The body is the text as it is, with no quotes and no escapes, and the null JSON body is not used.
    let r = call("page");
    assert_eq!(r.raw.as_deref(), Some(&b"<h1>hi \"there\"</h1>"[..]));
    assert_eq!(
        r.headers,
        [("content-type".into(), "text/html; charset=utf-8".into())]
    );
    assert_eq!((r.status, r.body), (200, json!(null)));
    let r = call("note");
    assert_eq!(
        (r.status, r.raw.as_deref()),
        (201, Some(&b"plain\nnote"[..]))
    );
    assert!(
        r.headers
            .contains(&("content-type".into(), "text/plain; charset=utf-8".into()))
    );
    assert!(r.headers.contains(&("x-id".into(), "7".into())));
    // A header of the program replaces the default content type.
    let r = call("csv");
    assert_eq!(r.headers, [("content-type".into(), "text/csv".into())]);
}

#[test]
fn a_generator_with_a_seed_repeats_and_draws_without_bias() {
    let src = r#"
fn rolls(seed: Int) -> List[Int]:
    let g = std.random.Generator.new(seed)
    [g.int(1, 6), g.int(1, 6), g.int(1, 6), g.int(1, 6), g.int(1, 6), g.int(1, 6), g.int(1, 6), g.int(1, 6), g.int(1, 6), g.int(1, 6)]

fn floats() -> Text:
    let g = std.random.Generator.new(42)
    f"{g.float()} {g.float()}"

fn shuffled(seed: Int) -> List[Int]:
    std.random.Generator.new(seed).shuffle(std.iter.range(1, 11))

fn sampled(seed: Int, n: Int) -> List[Int]:
    std.random.Generator.new(seed).sample(std.iter.range(1, 11), n)

fn picked() -> List[Text]:
    let g = std.random.Generator.new(7)
    let xs = ["a", "b", "c", "d"]
    [g.choice(xs), g.choice(xs), g.choice(xs), g.choice(xs), g.choice(xs)]

fn shared() -> Text:
    let g = std.random.Generator.new(42)
    let first = g.int(1, 6)
    let h = g
    let second = h.int(1, 6)
    f"{first} {second}"

fn widest() -> Int:
    std.random.Generator.new(5).int(-9223372036854775807 - 1, 9223372036854775807)

fn backwards() -> Int:
    std.random.Generator.new(1).int(5, 1)

fn too_many() -> List[Int]:
    std.random.Generator.new(1).sample([1, 2], 3)

fn nothing() -> Int:
    std.random.Generator.new(1).choice([])

fn untouched() -> Text:
    let xs = [3, 1, 2]
    let g = std.random.Generator.new(3)
    let ys = g.shuffle(xs)
    f"{xs} {ys.len()}"
"#;
    let i = load(src);
    let ints = |f: &str, args: Vec<Value>| -> String { format!("{}", i.call(f, args).unwrap()) };
    // The numbers of a seed are fixed (checked against another implementation of the algorithm).
    assert_eq!(
        ints("rolls", vec![Value::Int(42)]),
        "[1, 3, 5, 6, 6, 5, 5, 6, 5, 4]"
    );
    assert_eq!(
        ints("rolls", vec![Value::Int(42)]),
        ints("rolls", vec![Value::Int(42)])
    );
    assert_ne!(
        ints("rolls", vec![Value::Int(42)]),
        ints("rolls", vec![Value::Int(43)])
    );
    assert_eq!(
        ints("floats", vec![]),
        "0.08386297105988216 0.3789802506626686"
    );
    assert_eq!(
        ints("shuffled", vec![Value::Int(42)]),
        "[1, 5, 8, 10, 4, 9, 6, 2, 3, 7]"
    );
    assert_eq!(
        ints("sampled", vec![Value::Int(42), Value::Int(4)]),
        "[1, 5, 8, 10]"
    );
    assert_eq!(ints("sampled", vec![Value::Int(42), Value::Int(0)]), "[]");
    assert_eq!(ints("picked", vec![]), r#"["c", "b", "d", "d", "d"]"#);
    // A sample of all of them is a shuffle, with no repeats.
    assert_eq!(
        ints("sampled", vec![Value::Int(42), Value::Int(10)]),
        ints("shuffled", vec![Value::Int(42)])
    );
    // The generator is a handle: another name for it continues the same sequence.
    assert_eq!(ints("shared", vec![]), "1 3");
    assert_eq!(ints("widest", vec![]), "-3903123922814185623");
    assert_eq!(ints("untouched", vec![]), "[3, 1, 2] 3");
    for (f, needle) in [
        ("backwards", "low (5) is above high (1)"),
        ("too_many", "3 items asked for a list of 2"),
        ("nothing", "the list is empty"),
    ] {
        let e = i.call(f, vec![]).unwrap_err().to_string();
        assert!(e.contains(needle), "{f}: {e}");
    }
}

#[test]
fn bytes_files_encoding_and_hashes_work_from_a_program() {
    let dir = std::env::temp_dir().join(format!("telvax-bytes-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("data.bin");
    let src = r#"
import std.bytes.Bytes

fn digest(t: Text) -> Text:
    std.encoding.hex(std.crypto.sha256(std.bytes.from_text(t)))

fn hmac(key: Bytes, data: Text) -> Bytes:
    std.crypto.hmac_sha256(key, std.bytes.from_text(data))

fn signing_key() -> Text:
    let k = hmac(std.bytes.from_text("AWS4wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY"), "20120215")
    let k = hmac(k, "us-east-1")
    let k = hmac(k, "iam")
    std.encoding.hex(hmac(k, "aws4_request"))

fn unwrap_bytes(r: Result[Bytes, Text]) -> Bytes:
    match r:
        case Ok(b):
            b
        case Err(e):
            std.bytes.from_text(e)

fn roundtrip(path: Text, hex: Text) -> Text:
    match std.fs.write_bytes(path, unwrap_bytes(std.encoding.from_hex(hex))):
        case Err(e):
            e
        case Ok(_):
            match std.fs.read_bytes(path):
                case Ok(b):
                    f"{std.encoding.hex(b)} {b.len()} {b}"
                case Err(e):
                    e

fn pieces() -> Text:
    let b = unwrap_bytes(std.encoding.from_hex("00ff10ab"))
    let tail = b.slice(2, 4)
    let neg = b.slice(-2, 4)
    let both = tail.concat(std.bytes.from_text("!"))
    f"{b.get(1)} {b.get(9)} {b.get(-1)} {std.encoding.hex(tail)} {std.encoding.hex(neg)} {std.encoding.hex(both)} {b.is_empty()} {b.to_list()}"

fn text_back(hex: Text) -> Text:
    match unwrap_bytes(std.encoding.from_hex(hex)).to_text():
        case Ok(t):
            t
        case Err(e):
            e

fn b64(hex: Text) -> Text:
    let encoded = std.encoding.base64(unwrap_bytes(std.encoding.from_hex(hex)))
    f"{encoded} {std.encoding.hex(unwrap_bytes(std.encoding.from_base64(encoded)))}"

fn bad_hex(text: Text) -> Text:
    match std.encoding.from_hex(text):
        case Ok(_):
            "ok"
        case Err(e):
            e

fn bad_base64(text: Text) -> Text:
    match std.encoding.from_base64(text):
        case Ok(_):
            "ok"
        case Err(e):
            e
"#;
    let i = load(src);
    let call = |f: &str, args: &[&str]| -> String {
        text(
            i.call(f, args.iter().map(|a| Value::str(*a)).collect())
                .unwrap(),
        )
    };
    assert_eq!(
        call("digest", &["abc"]),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    // The chain of HMACs of an AWS signature: each result is the key of the next one.
    assert_eq!(
        call("signing_key", &[]),
        "f4780e2d9f65fa895f9c67b32ce1baf0b0d8a43505a000a1a9e090d414db404d"
    );
    let path = file.to_str().unwrap();
    assert_eq!(call("roundtrip", &[path, "00ff80"]), "00ff80 3 Bytes(3)");
    assert_eq!(std::fs::read(&file).unwrap(), [0, 255, 128]);
    assert_eq!(
        call("pieces", &[]),
        "Some(255) None None 10ab 10ab 10ab21 False [0, 255, 16, 171]"
    );
    assert_eq!(call("text_back", &["68c3a9"]), "hé");
    assert!(call("text_back", &["68ff"]).contains("invalid byte at position 1"));
    assert_eq!(call("b64", &["fbff00"]), "+/8A fbff00");
    assert!(call("bad_hex", &["abc"]).contains("even number"));
    assert!(call("bad_base64", &["Zg"]).contains("multiple of 4"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// `sort_by` and `sort_by_key` use a native comparator fast path for simple closures and accept
/// `Float` keys with stable ties, `-0.0 == 0.0` and nulls last; complex comparators use the
/// interpreted path with the same result.
#[test]
fn native_sort_fast_path_matches_interpreted_sort() {
    let src = r#"
type Item:
    p: Float
    name: Text
    k: Text?

fn sort_float_key(xs: List[Item]) -> Text:
    xs.sort_by_key(x => x.p)
    f"{std.iter.map(xs, x => x.name)}"

fn sort_int_scaled(xs: List[Item]) -> Text:
    xs.sort_by_key(x => int(x.p * 1000000000.0))
    f"{std.iter.map(xs, x => x.name)}"

fn sort_float_by(xs: List[Item]) -> Text:
    xs.sort_by((a, b) => a.p < b.p)
    f"{std.iter.map(xs, x => x.name)}"

fn sort_float_by_desc(xs: List[Item]) -> Text:
    xs.sort_by((a, b) => b.p < a.p)
    f"{std.iter.map(xs, x => x.name)}"

fn sort_interpreted(xs: List[Item]) -> Text:
    xs.sort_by((a, b) => std.math.floor(a.p * 10.0) < std.math.floor(b.p * 10.0))
    f"{std.iter.map(xs, x => x.name)}"

fn sort_nullable_key(xs: List[Item]) -> Text:
    xs.sort_by_key(x => x.k)
    f"{std.iter.map(xs, x => x.name)}"

fn sort_signed_zeros(xs: List[Float]) -> Text:
    xs.sort_by_key(x => x)
    f"{xs}"
"#;
    let i = load(src);
    let items = |rows: Vec<(&str, f64, Option<&str>)>| -> Value {
        Value::vec(
            rows.into_iter()
                .map(|(name, p, k)| {
                    Value::Struct(Arc::new(telvax_runtime::StructVal {
                        name: "Item".into(),
                        fields: vec![
                            ("p".into(), Value::Float(p)),
                            ("name".into(), Value::str(name)),
                            (
                                "k".into(),
                                match k {
                                    Some(s) => Value::some(Value::str(s)),
                                    None => Value::none(),
                                },
                            ),
                        ],
                    }))
                })
                .collect(),
        )
    };
    let sample = items(vec![
        ("c", 0.3, Some("x")),
        ("a", 0.1, None),
        ("d", 0.3, Some("a")),
        ("b", 0.2, Some("b")),
        ("e", 0.4, None),
    ]);
    let call = |f: &str, arg: Value| -> String { text(i.call(f, vec![arg]).unwrap()) };
    let expected = "[\"a\", \"b\", \"c\", \"d\", \"e\"]";
    assert_eq!(
        call(
            "sort_float_key",
            items(vec![
                ("c", 0.3, Some("x")),
                ("a", 0.1, None),
                ("d", 0.3, Some("a")),
                ("b", 0.2, Some("b")),
                ("e", 0.4, None),
            ])
        ),
        expected
    );
    assert_eq!(
        call(
            "sort_int_scaled",
            items(vec![
                ("c", 0.3, Some("x")),
                ("a", 0.1, None),
                ("d", 0.3, Some("a")),
                ("b", 0.2, Some("b")),
                ("e", 0.4, None),
            ])
        ),
        expected
    );
    assert_eq!(
        call(
            "sort_float_by",
            items(vec![
                ("c", 0.3, Some("x")),
                ("a", 0.1, None),
                ("d", 0.3, Some("a")),
                ("b", 0.2, Some("b")),
                ("e", 0.4, None),
            ])
        ),
        expected
    );
    assert_eq!(
        call(
            "sort_interpreted",
            items(vec![
                ("c", 0.3, Some("x")),
                ("a", 0.1, None),
                ("d", 0.3, Some("a")),
                ("b", 0.2, Some("b")),
                ("e", 0.4, None),
            ])
        ),
        expected
    );
    assert_eq!(
        call(
            "sort_float_by_desc",
            items(vec![
                ("c", 0.3, Some("x")),
                ("a", 0.1, None),
                ("d", 0.3, Some("a")),
                ("b", 0.2, Some("b")),
                ("e", 0.4, None),
            ])
        ),
        "[\"e\", \"c\", \"d\", \"b\", \"a\"]"
    );
    assert_eq!(
        call(
            "sort_nullable_key",
            items(vec![
                ("c", 0.3, Some("x")),
                ("a", 0.1, None),
                ("d", 0.3, Some("a")),
                ("b", 0.2, Some("b")),
                ("e", 0.4, None),
            ])
        ),
        "[\"d\", \"b\", \"c\", \"a\", \"e\"]"
    );
    assert_eq!(
        call(
            "sort_signed_zeros",
            Value::vec(vec![
                Value::Float(0.0),
                Value::Float(-0.0),
                Value::Float(-1.0),
                Value::Float(1.0),
            ])
        ),
        "[-1.0, 0.0, -0.0, 1.0]"
    );
    let _ = sample;
}

/// A large `Float` sort through the native fast path must stay linearithmic.
#[test]
fn sort_by_key_floats_handles_19827_rows_quickly() {
    let src = r#"
type Pair:
    p: Float
    y: Int

fn run(n: Int) -> Text:
    var xs: List[Pair] = []
    for i in range(0, n):
        let p = float((i * 7919) % n) / float(n)
        xs.push(Pair(p: p, y: i % 2))
    xs.sort_by_key(x => x.p)
    f"{xs.len()} {xs[0].p}"
"#;
    let i = load(src);
    let t = std::time::Instant::now();
    let out = text(i.call("run", vec![Value::Int(19827)]).unwrap());
    assert_eq!(out, "19827 0.0");
    assert!(
        t.elapsed() < std::time::Duration::from_secs(5),
        "sort took {:?}",
        t.elapsed()
    );
}

/// `xs = xs + [x]` in a loop uses an amortized O(1) in-place append when the list is uniquely
/// owned, while aliases still get value semantics (the old list is unchanged).
#[test]
fn list_append_in_a_loop_is_linear_and_preserves_aliasing() {
    let src = r#"
fn accumulate(n: Int) -> Text:
    var xs: List[Float] = []
    for i in range(0, n):
        xs = xs + [float(i)]
    f"{xs.len()} {xs[0]} {xs[n - 1]}"

fn aliasing() -> Text:
    var a: List[Int] = [1]
    let b = a
    a = a + [2]
    a = a + [3]
    f"{a} {b}"

fn shared_concat() -> Text:
    let a = [1, 2]
    let b = a
    let c = a + b
    f"{a} {b} {c}"
"#;
    let i = load(src);
    let call = |f: &str, args: Vec<Value>| -> String { text(i.call(f, args).unwrap()) };
    assert_eq!(
        call("accumulate", vec![Value::Int(100_000)]),
        "100000 0.0 99999.0"
    );
    assert_eq!(call("aliasing", vec![]), "[1, 2, 3] [1]");
    assert_eq!(call("shared_concat", vec![]), "[1, 2] [1, 2] [1, 2, 1, 2]");
}

/// `std.bytes.from_floats` exposes little-endian f64 bytes to `std.crypto.sha256` with no
/// intermediate `Value` boxing, matching NumPy's `<f8` buffer bytes and 1e-9 rounding.
#[test]
fn from_floats_hashes_match_numpy_bytes() {
    let src = r#"
fn hash_list(xs: List[Float]) -> Text:
    std.encoding.hex(std.crypto.sha256(std.bytes.from_floats(xs)))

fn hash_rounded(xs: List[Float]) -> Text:
    let rounded = std.iter.map(xs, x => std.math.round_to(x, 9))
    std.encoding.hex(std.crypto.sha256(std.bytes.from_floats(rounded)))

fn hash_matrix(xs: List[List[Float]]) -> Text:
    std.encoding.hex(std.crypto.sha256(std.bytes.from_floats(xs)))

fn hash_tensor(xs: List[Float]) -> Text:
    let t: Tensor[f64, 3] = std.tensor.from_vec(xs)
    std.encoding.hex(std.crypto.sha256(std.bytes.from_floats(t)))

fn empty() -> Text:
    std.encoding.hex(std.crypto.sha256(std.bytes.from_floats([])))
"#;
    let i = load(src);
    let call = |f: &str, args: Vec<Value>| -> String { text(i.call(f, args).unwrap()) };
    let xs = vec![Value::Float(1.0), Value::Float(-0.0), Value::Float(2.5)];
    // struct.pack("<3d", 1.0, -0.0, 2.5) -> f272788da905eed6...
    let expected = "f272788da905eed6a89bb470f4ec7b2056a1270db92d7a2c2c41152dbfe9555c";
    assert_eq!(call("hash_list", vec![Value::vec(xs.clone())]), expected);
    assert_eq!(call("hash_tensor", vec![Value::vec(xs.clone())]), expected);
    let flat = vec![
        Value::vec(vec![Value::Float(1.0), Value::Float(-0.0)]),
        Value::vec(vec![Value::Float(2.5)]),
    ];
    assert_eq!(call("hash_matrix", vec![Value::vec(flat)]), expected);
    // np.round(0.1234567895, 9) = 0.12345679 (ties to even); 0.12345678949999 stays 0.123456789.
    assert_eq!(
        call(
            "hash_rounded",
            vec![Value::vec(vec![
                Value::Float(0.1234567895),
                Value::Float(-0.0),
                Value::Float(2.5)
            ])]
        ),
        "dbb9e923486440569723b1898c4404ed32f373ddf9731221d60454d9c35a74f4"
    );
    assert_eq!(
        call(
            "hash_rounded",
            vec![Value::vec(vec![
                Value::Float(0.12345678949999),
                Value::Float(-0.0),
                Value::Float(2.5)
            ])]
        ),
        "43bc95d6105f8f4760de61681eeb4a9ed7bd45233f29a81fcfaf547f4d70660a"
    );
    assert_eq!(
        call("empty", vec![]),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
}

/// A small HTTP server for one test: it answers by the path, and keeps what it was sent as
/// `METHOD path | headers | body`, one entry for each request.
fn http_test_server() -> (String, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let log = seen.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { break };
            let mut data = Vec::new();
            let mut chunk = [0u8; 4096];
            let head_end = loop {
                let n = stream.read(&mut chunk).unwrap_or(0);
                if n == 0 {
                    break None;
                }
                data.extend_from_slice(&chunk[..n]);
                if let Some(p) = data.windows(4).position(|w| w == b"\r\n\r\n") {
                    break Some(p + 4);
                }
            };
            let Some(head_end) = head_end else { continue };
            let head = String::from_utf8_lossy(&data[..head_end]).to_string();
            let length: usize = head
                .lines()
                .find_map(|l| {
                    l.to_ascii_lowercase()
                        .strip_prefix("content-length:")
                        .map(|v| v.trim().parse().unwrap_or(0))
                })
                .unwrap_or(0);
            while data.len() < head_end + length {
                let n = stream.read(&mut chunk).unwrap_or(0);
                if n == 0 {
                    break;
                }
                data.extend_from_slice(&chunk[..n]);
            }
            let body = String::from_utf8_lossy(&data[head_end..]).to_string();
            let mut lines = head.lines();
            let first = lines.next().unwrap_or("").to_string();
            let headers: Vec<String> = lines
                .filter(|l| !l.is_empty())
                .map(|l| l.to_ascii_lowercase())
                .collect();
            let (method, path) = {
                let mut parts = first.split(' ');
                (
                    parts.next().unwrap_or("").to_string(),
                    parts.next().unwrap_or("").to_string(),
                )
            };
            log.lock()
                .unwrap()
                .push(format!("{method} {path} | {} | {body}", headers.join(";")));
            let (status, extra, reply): (&str, &str, String) = match path.as_str() {
                "/hello" => (
                    "200 OK",
                    "x-reply: a\r\nX-Reply: b\r\ncontent-type: text/plain\r\n",
                    "hello".into(),
                ),
                "/echo" => ("201 Created", "", body.clone()),
                "/redirect" => ("302 Found", "location: /hello\r\n", String::new()),
                "/binary" => ("200 OK", "", "\u{0}".into()),
                _ => ("404 Not Found", "", "nope".into()),
            };
            let reply = if path == "/binary" {
                vec![0xff, 0xfe, 0x00]
            } else {
                reply.into_bytes()
            };
            let _ = write!(
                stream,
                "HTTP/1.1 {status}\r\n{extra}content-length: {}\r\nconnection: close\r\n\r\n",
                if method == "HEAD" { 3 } else { reply.len() }
            );
            if method != "HEAD" {
                let _ = stream.write_all(&reply);
            }
        }
    });
    (base, seen)
}

#[test]
fn the_http_client_sends_requests_and_reads_any_answer() {
    let (base, seen) = http_test_server();
    let src = r#"
import std.bytes.Bytes
import std.http.client.HttpResponse

fn show(r: Result[HttpResponse, Text]) -> Text:
    match r:
        case Ok(a):
            f"{a.status()} {a.ok()} {a.text()}"
        case Err(e):
            f"error {e}"

fn get(url: Text) -> Text:
    show(std.http.client.get(url, {"X-Test": "1", "Accept": "text/plain"}))

fn get_plain(url: Text) -> Text:
    show(std.http.client.get(url))

fn headers_of(url: Text) -> Text:
    match std.http.client.get(url):
        case Ok(a):
            f"{a.header("X-REPLY")} {a.header("content-type")} {a.header("missing")} {a.headers().len()}"
        case Err(e):
            e

fn post_text(url: Text) -> Text:
    show(std.http.client.post(url, "a body", {"Content-Type": "text/plain"}))

fn put_bytes(url: Text) -> Text:
    show(std.http.client.put(url, std.bytes.from_text("raw")))

fn head_and_delete(url: Text) -> Text:
    let h = match std.http.client.head(url):
        case Ok(a):
            f"{a.status()} {a.bytes().len()}"
        case Err(e):
            e
    f"{h} {show(std.http.client.delete(url))}"

fn binary(url: Text) -> Text:
    match std.http.client.get(url):
        case Ok(a):
            f"{std.encoding.hex(a.bytes())} {a.text()}"
        case Err(e):
            e
"#;
    let i = load(src);
    let call = |f: &str, path: &str| -> String {
        text(
            i.call(f, vec![Value::str(format!("{base}{path}"))])
                .unwrap(),
        )
    };
    assert_eq!(call("get", "/hello"), r#"200 True Ok("hello")"#);
    // A status of 400 or more is an answer, not an error.
    assert_eq!(call("get_plain", "/missing"), r#"404 False Ok("nope")"#);
    // The names are in lower case, a header that came twice is joined, and a lookup ignores the case.
    assert_eq!(
        call("headers_of", "/hello"),
        "Some(\"a, b\") Some(\"text/plain\") None 4"
    );
    assert_eq!(call("post_text", "/echo"), r#"201 True Ok("a body")"#);
    assert_eq!(call("put_bytes", "/echo"), r#"201 True Ok("raw")"#);
    // A redirect is not followed: the answer is the 302.
    assert_eq!(call("get_plain", "/redirect"), r#"302 False Ok("")"#);
    assert_eq!(
        call("head_and_delete", "/hello"),
        r#"200 0 200 True Ok("hello")"#
    );
    // A body that is not UTF-8 is still readable as bytes.
    let r = call("binary", "/binary");
    assert!(
        r.starts_with("fffe00 Err(") && r.contains("invalid byte at position 0"),
        "{r}"
    );
    // What the server was sent.
    let seen = seen.lock().unwrap().clone();
    let find = |needle: &str| {
        seen.iter()
            .find(|s| s.contains(needle))
            .cloned()
            .unwrap_or_default()
    };
    assert!(
        find("GET /hello").contains("x-test: 1")
            && find("GET /hello").contains("accept: text/plain"),
        "{seen:?}"
    );
    assert!(
        find("POST /echo").contains("content-type: text/plain")
            && find("POST /echo").ends_with("| a body"),
        "{seen:?}"
    );
    assert!(
        find("PUT /echo").ends_with("| raw") && find("HEAD /hello").starts_with("HEAD"),
        "{seen:?}"
    );
    assert!(find("DELETE /hello").starts_with("DELETE"), "{seen:?}");
    assert!(
        !seen
            .iter()
            .any(|s| s.starts_with("GET /hello") && s.contains("redirect")),
        "the redirect was followed: {seen:?}"
    );
}

#[test]
fn a_request_that_gets_no_answer_is_an_error_with_the_reason() {
    // A port that nothing listens on: bind to find a free one, then close it.
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let src = r#"
fn go(url: Text) -> Text:
    match std.http.client.get(url):
        case Ok(a):
            f"{a.status()}"
        case Err(e):
            e
"#;
    let i = load(src);
    let r = text(
        i.call("go", vec![Value::str(format!("http://127.0.0.1:{port}/"))])
            .unwrap(),
    );
    assert!(
        r.starts_with("GET http://127.0.0.1:") && r.contains("failed"),
        "{r}"
    );
    let r = text(i.call("go", vec![Value::str("not a url")]).unwrap());
    assert!(r.contains("failed"), "{r}");
}

#[test]
fn table_sample_is_repeatable_and_with_column_adds_a_column() {
    let src = r#"
type Row:
    id: Int
    score: Float
    name: Text

fn make() -> Table[Row]:
    std.table.from_rows([Row(id: 1, score: 1.5, name: "a"), Row(id: 2, score: 2.5, name: "b"), Row(id: 3, score: 3.5, name: "c"), Row(id: 4, score: 4.5, name: "d"), Row(id: 5, score: 5.5, name: "e"), Row(id: 6, score: 6.5, name: "f"), Row(id: 7, score: 7.5, name: "g"), Row(id: 8, score: 8.5, name: "h"), Row(id: 9, score: 9.5, name: "i"), Row(id: 10, score: 10.5, name: "j")])

fn ids(seed: Int, n: Int) -> List[Int]:
    make().sample(n, seed).to_rows().map(r => r.id)

fn added() -> Text:
    let u = make().head(3).with_column("double", r => r.score * 2.0).with_column("tag", r => f"{r.id}-{r.name}")
    let total = u.double.sum()
    f"{u.len()} {total} {u.to_rows().map(r => r.tag)} {u.select(["id", "double"]).to_rows().map(r => r.double)}"

fn optional() -> Text:
    let u = make().head(3).with_column("big", r => if_big(r.score))
    f"{u.to_rows().map(r => r.big)}"

fn if_big(x: Float) -> Float?:
    if x > 2.0:
        Some(x)
    else:
        None

fn too_many() -> u64:
    make().sample(11, 1).len()
"#;
    let i = load(src);
    let ints = |f: &str, args: Vec<Value>| format!("{}", i.call(f, args).unwrap());
    // The numbers of a seed are fixed (see `std.random.Generator`), so are the rows it picks.
    assert_eq!(
        ints("ids", vec![Value::Int(42), Value::Int(4)]),
        "[1, 5, 8, 10]"
    );
    assert_eq!(
        ints("ids", vec![Value::Int(42), Value::Int(4)]),
        ints("ids", vec![Value::Int(42), Value::Int(4)])
    );
    assert_eq!(ints("ids", vec![Value::Int(42), Value::Int(0)]), "[]");
    assert_ne!(
        ints("ids", vec![Value::Int(42), Value::Int(4)]),
        ints("ids", vec![Value::Int(43), Value::Int(4)])
    );
    // All the rows, once each.
    let all = ints("ids", vec![Value::Int(7), Value::Int(10)]);
    assert_eq!(all, "[8, 4, 9, 10, 2, 5, 7, 1, 3, 6]");
    assert_eq!(
        ints("added", vec![]),
        r#"3 15.0 ["1-a", "2-b", "3-c"] [3.0, 5.0, 7.0]"#
    );
    assert_eq!(ints("optional", vec![]), "[None, Some(2.5), Some(3.5)]");
    let e = i.call("too_many", vec![]).unwrap_err().to_string();
    assert!(e.contains("asked for 11 row(s) of a table of 10"), "{e}");
}

#[test]
fn an_endpoint_can_answer_with_bytes() {
    let src = r#"
import std.http.Response
import std.http.Status

@endpoint(GET, "/pixel")
fn pixel() -> Result[Response, Status]:
    match std.encoding.from_hex("89504e47ff00"):
        case Ok(b):
            Ok(Response.bytes(b, "image/png").header("content-disposition", "attachment; filename=p.png"))
        case Err(e):
            Err(Status.Internal(e))

@endpoint(GET, "/bad")
fn bad() -> Result[Response, Status]:
    Ok(Response.bytes(std.bytes.from_text("x"), ""))
"#;
    let i = load(src);
    let none = std::collections::BTreeMap::new();
    let req = telvax_runtime::RequestInfo::default();
    let r = i
        .call_endpoint_reply("pixel", &none, &json!(null), &req)
        .unwrap();
    assert_eq!(
        r.raw.as_deref(),
        Some(&[0x89, 0x50, 0x4e, 0x47, 0xff, 0x00][..])
    );
    assert!(
        r.headers
            .contains(&("content-type".into(), "image/png".into()))
    );
    assert!(r.headers.contains(&(
        "content-disposition".into(),
        "attachment; filename=p.png".into()
    )));
    let e = i
        .call_endpoint_reply("bad", &none, &json!(null), &req)
        .unwrap_err();
    assert_eq!(e.status, 500);
}

#[test]
fn a_request_sends_the_trace_it_is_part_of() {
    let (base, seen) = http_test_server();
    let src = r#"
fn go(url: Text) -> Text:
    match std.http.client.get(url):
        case Ok(a):
            f"{a.status()}"
        case Err(e):
            e

fn own(url: Text) -> Text:
    match std.http.client.get(url, {"traceparent": "00-11111111111111111111111111111111-2222222222222222-00"}):
        case Ok(a):
            f"{a.status()}"
        case Err(e):
            e
"#;
    let i = load(src);
    let url = |p: &str| Value::str(format!("{base}{p}"));
    // Outside a request: no header.
    text(i.call("go", vec![url("/hello?outside")]).unwrap());
    let ctx = telvax_runtime::trace::TraceContext::from_headers(&[(
        "traceparent".into(),
        "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01".into(),
    )]);
    let span = ctx.span_id.clone();
    telvax_runtime::trace::with_context(ctx.clone(), || {
        text(i.call("go", vec![url("/hello?inside")]).unwrap());
        text(i.call("own", vec![url("/hello?own")]).unwrap());
    });
    let seen = seen.lock().unwrap().clone();
    let line = |q: &str| {
        seen.iter()
            .find(|s| s.contains(q))
            .cloned()
            .unwrap_or_default()
    };
    assert!(!line("?outside").contains("traceparent"), "{seen:?}");
    let inside = line("?inside");
    let header = inside
        .split(';')
        .find_map(|h| h.trim().strip_prefix("traceparent: "))
        .unwrap_or("")
        .split(" |")
        .next()
        .unwrap_or("")
        .trim()
        .to_string();
    let (trace, parent, flags) = telvax_runtime::trace::parse_traceparent(&header).expect(&inside);
    // The same trace, a new span for the call, and the flags of the request.
    assert_eq!(
        (trace.as_str(), flags.as_str()),
        ("4bf92f3577b34da6a3ce929d0e0e4736", "01")
    );
    assert!(parent != span && parent != "00f067aa0ba902b7");
    // A header the program wrote is not replaced.
    assert!(
        line("?own")
            .contains("traceparent: 00-11111111111111111111111111111111-2222222222222222-00"),
        "{seen:?}"
    );
}

const CHAT_PROGRAM: &str = r#"
import std.ai.llm.OpenAIClient
import std.ai.llm.LlmReply
import std.ai.llm.LlmError

fn show(r: Result[LlmReply, LlmError]) -> Text:
    match r:
        case Ok(a):
            f"ok|{a.text()}|{a.stop_reason()}|{a.input_tokens()}|{a.output_tokens()}"
        case Err(e):
            f"err|{e.kind()}|{e.message()}|{e.retry_after()}"

fn client(base: Text) -> OpenAIClient:
    OpenAIClient.new("gpt-test").with_base_url(base).with_key("sk-test").with_system("Be brief.").temperature(0.2).max_tokens(50).stop(["END"])

fn ask(base: Text) -> Text:
    show(client(base).chat([("user", "Hi"), ("assistant", "Hello!"), ("user", "How are you?")]))

fn pieces(base: Text) -> Text:
    var got: List[Text] = []
    let r = client(base).stream([("user", "Count")], p => got.push(p))
    f"{std.text.join(got, "+")} {show(r)}"

fn bare(base: Text) -> Text:
    show(OpenAIClient.new("m").with_base_url(base).chat([("user", "x")]))

fn empty() -> Text:
    show(OpenAIClient.new("m").chat([]))

fn odd_role() -> Text:
    show(OpenAIClient.new("m").chat([("robot", "x")]))
"#;

#[test]
fn chat_and_stream_work_offline() {
    let i = load(CHAT_PROGRAM);
    let call = |f: &str| text(i.call(f, vec![Value::str("http://unused")]).unwrap());
    assert_eq!(
        call("ask"),
        r#"ok|[gpt-test offline stand-in] answer to "How are you?" after 3 message(s)|stop|5|11"#
    );
    // `stream` gets the same text, word by word.
    let p = call("pieces");
    assert!(
        p.starts_with(
            r#"[gpt-test+ offline+ stand-in]+ answer+ to+ "Count"+ after+ 1+ message(s) ok|"#
        ),
        "{p}"
    );
    let e = i.call("empty", vec![]).unwrap_err().to_string();
    assert!(e.contains("there are no messages"), "{e}");
    let e = i.call("odd_role", vec![]).unwrap_err().to_string();
    assert!(e.contains("`robot` is not a role"), "{e}");
}

/// A server that answers `/chat/completions` as OpenAI does, and keeps the bodies and keys it got. The first part of
/// the path chooses the answer: `/ok`, `/e401`, `/e404`, `/e429`, `/e400filter`, `/e500`, `/filtered`.
fn fake_openai() -> (String, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let log = seen.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut s) = stream else { break };
            let mut data = Vec::new();
            let mut buf = [0u8; 8192];
            let (head, body) = loop {
                let n = s.read(&mut buf).unwrap_or(0);
                if n == 0 {
                    break (String::new(), String::new());
                }
                data.extend_from_slice(&buf[..n]);
                let text = String::from_utf8_lossy(&data).to_string();
                if let Some((h, b)) = text.split_once("\r\n\r\n") {
                    let len: usize = h
                        .lines()
                        .find_map(|l| {
                            l.to_ascii_lowercase()
                                .strip_prefix("content-length:")
                                .map(|v| v.trim().parse().unwrap_or(0))
                        })
                        .unwrap_or(0);
                    if b.len() >= len {
                        break (h.to_string(), b.to_string());
                    }
                }
            };
            let path = head.split_whitespace().nth(1).unwrap_or("").to_string();
            let auth = head
                .lines()
                .find(|l| l.to_ascii_lowercase().starts_with("authorization:"))
                .unwrap_or("")
                .to_string();
            log.lock().unwrap().push(format!("{path}\n{auth}\n{body}"));
            let streaming =
                serde_json::from_str::<serde_json::Value>(&body).is_ok_and(|b| b["stream"] == true);
            let ok_json = r#"{"choices":[{"message":{"role":"assistant","content":"Fine, thanks."},"finish_reason":"stop"}],"usage":{"prompt_tokens":21,"completion_tokens":4}}"#;
            let (status, extra, reply): (&str, &str, String) = match path.split('/').nth(1).unwrap_or("") {
                "ok" if streaming => (
                    "200 OK",
                    "content-type: text/event-stream\r\n",
                    [
                        r#"data: {"choices":[{"delta":{"role":"assistant"}}]}"#,
                        r#"data: {"choices":[{"delta":{"content":"One"}}]}"#,
                        r#"data: {"choices":[{"delta":{"content":", two"}}]}"#,
                        r#"data: {"choices":[{"delta":{},"finish_reason":"length"}]}"#,
                        r#"data: {"choices":[],"usage":{"prompt_tokens":9,"completion_tokens":3}}"#,
                        "data: [DONE]",
                    ]
                    .map(|l| format!("{l}\n\n"))
                    .concat(),
                ),
                "ok" => ("200 OK", "", ok_json.to_string()),
                "e401" => ("401 Unauthorized", "", r#"{"error":{"message":"Incorrect API key provided","code":"invalid_api_key"}}"#.into()),
                "e404" => ("404 Not Found", "", r#"{"error":{"message":"The model does not exist","code":"model_not_found"}}"#.into()),
                "e429" => ("429 Too Many Requests", "retry-after: 2\r\n", r#"{"error":{"message":"Rate limit reached"}}"#.into()),
                "e400filter" => ("400 Bad Request", "", r#"{"error":{"message":"flagged","code":"content_filter"}}"#.into()),
                "filtered" => ("200 OK", "", r#"{"choices":[{"message":{"content":""},"finish_reason":"content_filter"}]}"#.into()),
                _ => ("500 Internal Server Error", "", r#"{"error":{"message":"boom"}}"#.into()),
            };
            let _ = write!(
                s,
                "HTTP/1.1 {status}\r\n{extra}content-length: {}\r\nconnection: close\r\n\r\n{reply}",
                reply.len()
            );
        }
    });
    (base, seen)
}

#[test]
fn chat_and_stream_talk_to_an_openai_compatible_server() {
    let (base, seen) = fake_openai();
    let (ast, _) = telvax_parser::parse(CHAT_PROGRAM);
    let (hir, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(diags.is_empty(), "{diags:?}");
    let i = Interp::with_caps(hir, true, telvax_runtime::Caps::ALL).unwrap();
    let call = |f: &str, path: &str| {
        text(
            i.call(f, vec![Value::str(format!("{base}/{path}"))])
                .unwrap(),
        )
    };
    assert_eq!(call("ask", "ok"), "ok|Fine, thanks.|stop|21|4");
    // The request: the key, the system prompt first, the turns in order, and the options.
    let first = seen.lock().unwrap()[0].clone();
    let (path, rest) = first.split_once('\n').unwrap();
    let (auth, body) = rest.split_once('\n').unwrap();
    assert_eq!(path, "/ok/chat/completions");
    assert!(auth.ends_with("Bearer sk-test"), "{auth}");
    let body: serde_json::Value = serde_json::from_str(body).unwrap();
    assert_eq!(body["model"], "gpt-test");
    assert_eq!(
        body["messages"][0],
        json!({"role": "system", "content": "Be brief."})
    );
    assert_eq!(
        body["messages"][3],
        json!({"role": "user", "content": "How are you?"})
    );
    assert_eq!(
        (body["temperature"].as_f64(), body["max_tokens"].as_i64()),
        (Some(0.2), Some(50))
    );
    assert_eq!(body["stop"], json!(["END"]));
    // Streaming: each piece to the function, then the whole answer, why it stopped and the tokens.
    let streamed = call("pieces", "ok");
    assert_eq!(
        streamed,
        "One+, two ok|One, two|length|9|3",
        "{:?}",
        seen.lock().unwrap().get(1)
    );
    // Each failure is a kind the program can test.
    assert_eq!(
        call("ask", "e401"),
        "err|invalid_key|HTTP 401: Incorrect API key provided|None"
    );
    assert!(call("ask", "e404").starts_with("err|model_not_found|"));
    assert_eq!(
        call("ask", "e429"),
        "err|rate_limit|HTTP 429: Rate limit reached|Some(2.0)"
    );
    assert!(call("ask", "e400filter").starts_with("err|refused|"));
    assert!(call("ask", "filtered").starts_with("err|refused|"));
    assert!(call("ask", "e500").starts_with("err|server|HTTP 500: boom"));
    // No key at all is said before anything is sent, and a server that is not there is `network`.
    assert!(call("bare", "ok").starts_with("err|invalid_key|no API key"));
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let r = text(
        i.call("ask", vec![Value::str(format!("http://127.0.0.1:{port}"))])
            .unwrap(),
    );
    assert!(r.starts_with("err|network|"), "{r}");
}

const SPARSE_PROGRAM: &str = r#"# TF-IDF with sklearn's smooth idf, on a small corpus, with std.sparse.
fn six(xs: List[Float]) -> Text:
    xs |> std.iter.map(v => f"{v:.6f}") |> std.text.join(",")

fn six32(xs: List[f32]) -> Text:
    xs |> std.iter.map(v => f"{v:.6f}") |> std.text.join(",")

fn tfidf() -> Text:
    let docs = [["good", "movie", "good"], ["bad", "movie"], ["good", "plot"], ["bad", "bad", "plot", "ending"]]
    let vocab: Map[Text, Int] = std.map.new()
    let rows: List[List[(Int, Float)]] = []
    var next = 0
    for doc in docs:
        let row: List[(Int, Float)] = []
        for w in doc:
            if not vocab.contains_key(w):
                vocab.insert(w, next)
                next = next + 1
            row.push((vocab.get(w).unwrap(), 1.0))
        rows.push(row)
    let counts = std.sparse.from_rows(rows, next)
    let n = std.math.to_float(counts.rows())
    let idf = counts.col_counts() |> std.iter.map(df => std.math.ln((1.0 + n) / (1.0 + std.math.to_float(df))) + 1.0)
    let x = counts.scale_cols(idf).normalize_rows()
    let train = x.select_rows([0, 2, 3])
    let w: Tensor[f32, 5] = std.tensor.from_vec([1.0, 0.5, -1.0, 0.25, -2.0])
    let scores = train.matvec(w)
    let wm: Tensor[f32, 5, 1] = std.tensor.reshape(w)
    let back = std.sparse.from_dense(x.to_dense())
    let t = x.transpose()
    f"{counts.nnz()} {counts.get(0, 0)} {counts.row(3)} | {six(x.row_sums())} | {six32(std.tensor.to_vec(scores))} | {six32(std.tensor.to_vec(x.matmul(wm)))} | {back.nnz()} {t.rows()}x{t.cols()} | {six(x.col_sums())} | {back} | {six(x.select_cols([4, 0]).col_sums())}"

fn wrong_width() -> Tensor[f32, R]:
    let m = std.sparse.from_triplets(2, 3, [(0, 1, 1.0)])
    let x: Tensor[f32, 2] = std.tensor.from_vec([1.0, 2.0])
    m.matvec(x)


fn outside() -> Int:
    std.sparse.from_rows([[(3, 1.0)]], 3).nnz()


fn weights() -> Int:
    std.sparse.from_triplets(2, 3, []).scale_cols([1.0]).nnz()
"#;

/// TF-IDF of a small corpus built on , against the same numbers computed independently in Python
/// (sklearn's smooth idf, rows of length 1): sums, a train split times a weight vector, the product with a matrix,
/// the transpose, a dense round trip and a column selection.
#[test]
fn sparse_matrices_compute_tfidf_like_a_dense_reference() {
    assert_eq!(
        text(run(SPARSE_PROGRAM, "tfidf", vec![])),
        "9 2.0 [(2, 2.0), (3, 1.0), (4, 1.0)] | 1.341641,1.414214,1.414214,1.660359 | 1.118034,0.883883,-1.667506 | 1.118034,-0.353553,0.883883,-1.667506 | 9 5x4 | 1.601534,1.154320,1.485089,1.096098,0.493386 | Sparse(4 x 5, 9 non-zero) | 0.493386,1.601534"
    );
    let interp = load(SPARSE_PROGRAM);
    let e = interp.call("wrong_width", vec![]).unwrap_err().to_string();
    assert!(
        e.contains("the matrix has 3 column(s), and the vector has the shape [2]"),
        "{e}"
    );
    let e = interp.call("outside", vec![]).unwrap_err().to_string();
    assert!(
        e.contains("the place (0, 3) is outside a matrix of 1 row(s) and 3 column(s)"),
        "{e}"
    );
    let e = interp.call("weights", vec![]).unwrap_err().to_string();
    assert!(
        e.contains("the list of weights has 1 value(s), and the matrix needs 3"),
        "{e}"
    );
}

const GAPS_PROGRAM: &str = r#"
fn save(ok: Bool) -> Result[(), Text]:
    if not ok:
        return Err("no")
    Ok(())

fn units() -> Text:
    let g = () => 3
    f"{save(True).is_ok()} {save(False)} {g()}"

fn matrix(n: Int) -> Text:
    var rows: List[List[Float]] = []
    for i in range(n):
        rows.push([std.math.to_float(i), std.math.to_float(i * 10)])
    let m = std.tensor.from_rows(rows)
    let w: Tensor[f32, R, C] = std.tensor.from_rows([[1.0, 0.5], [2.0, 0.25]])
    f"{std.tensor.to_vec(m)} {std.tensor.to_vec(std.tensor.matmul(w, w))}"

fn ragged() -> Text:
    let m = std.tensor.from_rows([[1.0, 2.0], [3.0]])
    "built"

fn trig() -> Text:
    let p = std.math.pi()
    f"{std.math.sin(p / 2.0)} {std.math.cos(0)} {std.math.tan(p / 4.0):.12f} {std.math.atan2(1.0, -1.0) / p} {std.math.atan2(0.0, 0.0)} {p}"

fn dice(g: std.random.Generator) -> Int:
    g.int(1, 6)

fn by_path() -> Int:
    dice(std.random.Generator.new(7))
"#;

/// `()`, `std.tensor.from_rows` with a size known only when it runs, a std type written by its path, and trigonometry
/// (#355, #356, #357, #359).
#[test]
fn the_unit_value_matrices_from_rows_and_std_types_by_path() {
    assert_eq!(
        text(run(GAPS_PROGRAM, "units", vec![])),
        "True Err(\"no\") 3"
    );
    assert_eq!(
        text(run(GAPS_PROGRAM, "matrix", vec![Value::Int(3)])),
        "[0.0, 0.0, 1.0, 10.0, 2.0, 20.0] [2.0, 0.625, 2.5, 1.0625]"
    );
    let e = load(GAPS_PROGRAM)
        .call("ragged", vec![])
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("row 1 has 1 value(s) and row 0 has 2; every row needs the same length"),
        "{e}"
    );
    assert_eq!(
        text(run(GAPS_PROGRAM, "trig", vec![])),
        "1.0 1.0 1.000000000000 0.75 0.0 3.141592653589793"
    );
    let n = int(run(GAPS_PROGRAM, "by_path", vec![]));
    assert!((1..=6).contains(&n));
}

const MATH_FUNCTIONS: &str = r#"
fn inverse_trig() -> Text:
    let p = std.math.pi()
    f"{std.math.asin(0.5) / p:.6f} {std.math.acos(0.5) / p:.6f} {std.math.atan(1.0) / p:.6f}"

fn hyperbolic() -> Text:
    f"{std.math.sinh(1.0):.6f} {std.math.cosh(1.0):.6f} {std.math.tanh(1.0):.6f} {std.math.cbrt(-27.0):.1f} {std.math.hypot(3, 4):.1f}"

fn everyday() -> Text:
    f"{std.math.clamp(5, 0, 3)} {std.math.clamp(-1.0, 0.0, 2.0)} {std.math.sign(-3)} {std.math.sign(0.0)} {std.math.gcd(12, 18)} {std.math.lcm(4, 6)} {std.math.factorial(6)} {std.math.binom(10, 3)}"

fn special() -> Text:
    f"{std.math.is_nan(std.math.nan())} {std.math.is_inf(std.math.inf())} {std.math.is_nan(std.math.e())} {std.math.tau() / std.math.pi():.1f}"

fn tensor_math() -> Text:
    let roots = std.tensor.from_rows([[8.0, 27.0]])
    let signs = std.tensor.from_rows([[-2.0, 0.0, 3.0]])
    f"{std.tensor.to_vec(roots.cbrt())} {std.tensor.to_vec(signs.sign())}"

fn bad_clamp() -> Int:
    std.math.clamp(3, 4, 1)
"#;

/// The everyday math functions of #453, with checked integer arithmetic and the Tensor methods.
#[test]
fn the_added_math_functions_and_tensor_methods() {
    assert_eq!(
        text(run(MATH_FUNCTIONS, "inverse_trig", vec![])),
        "0.166667 0.333333 0.250000"
    );
    assert_eq!(
        text(run(MATH_FUNCTIONS, "hyperbolic", vec![])),
        "1.175201 1.543081 0.761594 -3.0 5.0"
    );
    assert_eq!(
        text(run(MATH_FUNCTIONS, "everyday", vec![])),
        "3 0.0 -1 0.0 6 12 720 120"
    );
    assert_eq!(
        text(run(MATH_FUNCTIONS, "special", vec![])),
        "True True False 2.0"
    );
    assert_eq!(
        text(run(MATH_FUNCTIONS, "tensor_math", vec![])),
        "[2.0, 3.0] [-1.0, 0.0, 1.0]"
    );
    let e = load(MATH_FUNCTIONS)
        .call("bad_clamp", vec![])
        .unwrap_err()
        .to_string();
    assert!(e.contains("lower bound is above the upper bound"), "{e}");
}

const COMPOSITE_KEYS: &str = r#"
type Key:
    x: Int
    y: Text

enum Tag:
    A(Int)
    B

fn keys() -> Text:
    let grid: Map[(Int, Int), Int] = std.map.new()
    grid.insert((1, 2), 3)
    let by_user: Map[(Text, Int), Int] = std.map.new()
    by_user.insert(("ana", 3), 2)
    let named: Map[Key, Int] = std.map.new()
    named.insert(Key(x: 1, y: "a"), 7)
    let tagged: Map[Tag, Int] = std.map.new()
    tagged.insert(Tag.A(5), 9)
    let a = grid.get((1, 2)).unwrap_or(0)
    let b = grid.get((2, 1)).unwrap_or(0)
    let c = by_user.get(("ana", 3)).unwrap_or(0)
    let d = named.get(Key(x: 1, y: "a")).unwrap_or(0)
    let e = tagged.get(Tag.A(5)).unwrap_or(0)
    let f = tagged.get(Tag.B).unwrap_or(0)
    f"{a} {b} {c} {d} {e} {f}"
"#;

/// Tuple, struct and enum keys of #447 compare by value.
#[test]
fn composite_map_keys_compare_by_value() {
    assert_eq!(text(run(COMPOSITE_KEYS, "keys", vec![])), "3 0 2 7 9 0");
}

const INT_METHODS: &str = r#"
fn ints() -> Text:
    let max: Int = 9223372036854775807
    let a = max.checked_add(1)
    let b = max.wrapping_add(1)
    let c = 0.saturating_sub(1)
    let small: u8 = 200
    let d = small.wrapping_add(100)
    f"{a}|{b}|{c}|{d}|{-5 % 3}|{-7 / 2}|{7 // 2}"
"#;

/// Checked, wrapping and saturating integer arithmetic, and the documented remainder rules.
#[test]
fn checked_wrapping_and_saturating_integer_methods() {
    assert_eq!(
        text(run(INT_METHODS, "ints", vec![])),
        "None|-9223372036854775808|-1|44|-2|-3|3"
    );
}

const RECURSION_PROGRAM: &str = "
fn down(n: Int) -> Int:
    if n == 0:
        return 0
    down(n - 1)
";

/// The call depth limit of #454, and raising it on an existing interpreter.
#[test]
fn the_call_depth_limit_is_adjustable() {
    let interp = load(RECURSION_PROGRAM);
    assert_eq!(interp.max_depth(), telvax_runtime::DEFAULT_MAX_DEPTH);
    assert_eq!(int(interp.call("down", vec![Value::Int(1999)]).unwrap()), 0);
    let e = interp
        .call("down", vec![Value::Int(2000)])
        .unwrap_err()
        .to_string();
    assert!(e.contains("call depth limit reached in `down`"), "{e}");
    interp.set_max_depth(5000);
    assert_eq!(int(interp.call("down", vec![Value::Int(3000)]).unwrap()), 0);
}

const BITWISE_PROGRAM: &str = r#"
fn bits() -> Text:
    let a = 5 & 3
    let o = 5 | 2
    let x = 5 ^ 3
    let l = 1 << 4
    let r = -16 >> 2
    let n = ~5
    f"{a} {o} {x} {l} {r} {n}"

fn too_far() -> Int:
    1 << 64
"#;

/// The bitwise operators of #444, with a checked shift amount.
#[test]
fn bitwise_operators() {
    assert_eq!(text(run(BITWISE_PROGRAM, "bits", vec![])), "1 7 6 16 -4 -6");
    let e = load(BITWISE_PROGRAM).call("too_far", vec![]).unwrap_err();
    assert!(e.to_string().contains("shift must be from 0 to 63"), "{e}");
}

const PROCESS_ENV_IO: &str = r#"
fn env() -> Text:
    std.env.set("TELVAX_TEST", "ok")
    let got = std.env.get("TELVAX_TEST").unwrap_or("missing")
    let dir = std.process.cwd()
    let portable = dir.contains("/")
    f"{got}|{portable}|{std.io.is_terminal()}"

fn commands(cmd: Text) -> Text:
    let done = std.process.run(cmd, ["--version"])
    let with = std.process.run_with(cmd, ["--version"], "", 5.0)
    let parts = done.unwrap()
    let status = parts.0
    let out = parts.1
    let has = out.contains("rustc")
    f"{status}|{has}|{with.unwrap().0}"
"#;

/// `std.process`, `std.env.set` and the standard-error functions of #452, and the sandbox refusal.
#[test]
fn the_process_env_and_io_functions() {
    assert_eq!(text(run(PROCESS_ENV_IO, "env", vec![])), "ok|True|False");
    let result = run(PROCESS_ENV_IO, "commands", vec![Value::str("rustc")]);
    assert_eq!(text(result), "0|True|0");

    let (ast, _) = telvax_parser::parse(PROCESS_ENV_IO);
    let (hir, diags) = telvax_hir::lower(&ast.unwrap());
    assert!(diags.is_empty(), "{diags:?}");
    let sandbox = Interp::with_caps(hir, false, telvax_runtime::Caps::NONE).unwrap();
    let e = sandbox.call("env", vec![]).unwrap_err().to_string();
    assert!(e.contains("`env` capability"), "{e}");
    let e = sandbox
        .call("commands", vec![Value::str("rustc")])
        .unwrap_err()
        .to_string();
    assert!(e.contains("`process` capability"), "{e}");
}

const FS_PATH_FUNCTIONS: &str = r#"
fn files() -> Text:
    let dir = std.fs.temp_dir().unwrap()
    let file = std.path.join(dir, "a.txt")
    let to = std.path.join(dir, "b.txt")
    let written = std.fs.write(file, "one\ntwo\n")
    let appended = std.fs.append(file, "\nthree")
    let lines = std.fs.read_lines(file).unwrap()
    let size = std.fs.size(file).unwrap()
    let kinds = std.fs.is_dir(dir) and not std.fs.is_dir(file)
    let moved = std.fs.rename(file, to)
    let old = std.fs.exists(file)
    let new = std.fs.exists(to)
    let matches = std.fs.glob(std.path.join(dir, "*.txt")).unwrap().len()
    let tmp = std.fs.temp_file().unwrap()
    let tmp_exists = std.fs.exists(tmp)
    f"{written}|{appended}|{lines}|{size}|{kinds}|{moved}|{old}|{new}|{matches}|{tmp_exists}"

fn paths() -> Text:
    let normalized = std.path.normalize("a/b/../c/./d.txt")
    let stem = std.path.stem("a/b.tar.gz").unwrap_or("")
    let ext = std.path.with_extension("a/b.txt", "csv")
    let absolute = std.path.absolute("a/../b.txt")
    let ends = absolute.ends_with("b.txt")
    let isabs = std.path.is_absolute(absolute) and not std.path.is_absolute("a/b")
    f"{normalized}|{stem}|{ext}|{isabs}|{ends}"
"#;

/// The file information, temporary files, line streaming, glob and path functions of #451.
#[test]
fn the_new_fs_and_path_functions() {
    assert_eq!(
        text(run(FS_PATH_FUNCTIONS, "files", vec![])),
        "Ok(None)|Ok(None)|[\"one\", \"two\", \"\", \"three\"]|14|True|Ok(None)|False|True|1|True"
    );
    assert_eq!(
        text(run(FS_PATH_FUNCTIONS, "paths", vec![])),
        "a/c/d.txt|b.tar|a/b.csv|True|True"
    );
}

const LIST_MAP_METHODS: &str = r#"
fn lists() -> Text:
    var xs: List[Int] = [3, 1, 2, 1]
    xs.insert(0, 4)
    let removed = xs.remove(2)
    let ys = [9]
    xs.append(ys)
    xs.push_all([8])
    let u = xs.unique()
    let flat = xs.flat_map(x => [x, x])
    let groups = xs.group_by(x => x % 2)
    let odd = groups.get(1).unwrap_or([])
    let even = groups.get(0).unwrap_or([])
    let a = xs.slice(0, xs.len())
    a.sort_by((x, y) => x < y)
    let b = xs.slice(0, xs.len())
    b.sort_by_key(x => -x)
    f"{xs}|{removed}|{u}|{flat}|{odd}|{even}|{a}|{b}"

fn more() -> Text:
    let xs = [3, 1, 4, 1, 5]
    let ch = xs.chunks(2)
    let win = xs.windows(2)
    let lo = xs.min_by(x => x)
    let hi = xs.max_by(x => x)
    let i = xs.index_of(4)
    let missing = xs.index_of(9)
    f"{ch}|{win}|{lo}|{hi}|{i}|{missing}"

fn maps() -> Text:
    var m: Map[Text, Int] = std.map.new()
    let words = ["a", "b", "a", "c"]
    for w in words:
        m.update(w, o => Some(o.unwrap_or(0) + 1))
    let a = m.get_or("a", 0)
    let z = m.get_or("z", 0)
    let b = m.get("b").unwrap_or(0)
    f"{a}|{z}|{b}"
"#;

/// The everyday List and Map methods of #448.
#[test]
fn the_everyday_list_and_map_methods() {
    assert_eq!(
        text(run(LIST_MAP_METHODS, "lists", vec![])),
        "[4, 3, 2, 1, 9, 8]|Some(1)|[4, 3, 2, 1, 9, 8]|[4, 4, 3, 3, 2, 2, 1, 1, 9, 9, 8, 8]|[3, 1, 9]|[4, 2, 8]|[1, 2, 3, 4, 8, 9]|[9, 8, 4, 3, 2, 1]"
    );
    assert_eq!(
        text(run(LIST_MAP_METHODS, "more", vec![])),
        "[[3, 1], [4, 1], [5]]|[[3, 1], [1, 4], [4, 1], [1, 5]]|Some(1)|Some(5)|Some(2)|None"
    );
    assert_eq!(text(run(LIST_MAP_METHODS, "maps", vec![])), "2|0|1");
}

const TEXT_METHODS_PROGRAM: &str = r#"
fn everyday(s: Text) -> Text:
    let t = s.trim()
    let a = s.trim_start()
    let b = s.trim_end()
    let c = t.strip_prefix("he").unwrap_or("no")
    let d = t.strip_suffix("lo").unwrap_or("no")
    f"{a}|{b}|{c}|{d}"

fn splits() -> Text:
    let once = "a:b:c".split_once(":").unwrap_or(("", ""))
    let back = "a:b:c".rsplit(":")
    let padded = "é".pad_left(3, "*")
    f"{once.0}/{once.1}|{back[0]}/{back[1]}/{back[2]}|{padded}|{padded.len()}"

fn characters() -> Text:
    let title = "hello, WORLD! éLAN".to_title()
    let counted = "banana".count("ana")
    let seven = "7"
    let superscript = "²"
    let accented = "é"
    let capital = "É"
    let word = "hello"
    f"{title}|{counted}|{seven.is_digit()}|{superscript.is_digit()}|{accented.is_alpha()}|{capital.is_upper()}|{word.is_upper()}"
"#;

/// The everyday Text methods of #449, including the byte-versus-character rule for padding.
#[test]
fn the_everyday_text_methods() {
    assert_eq!(
        text(run(
            TEXT_METHODS_PROGRAM,
            "everyday",
            vec![Value::str("  hello  ")]
        )),
        "hello  |  hello|llo|hel"
    );
    assert_eq!(
        text(run(TEXT_METHODS_PROGRAM, "splits", vec![])),
        "a/b:c|c/b/a|**é|4"
    );
    assert_eq!(
        text(run(TEXT_METHODS_PROGRAM, "characters", vec![])),
        "Hello, World! Élan|1|True|True|True|True|False"
    );
}

const TWEET_GAPS: &str = r#"
type Report:
    zeta: Int
    alpha: Text
    middle: List[Float]

fn counted() -> Text:
    let xs = [1, 5, 8, 2, 9]
    f"{xs.count(x => x > 4)} {std.iter.count(xs, x => x % 2 == 0)} {std.iter.count(xs)}"

fn report() -> Text:
    std.json.stringify(Report(zeta: 1, alpha: "a", middle: [0.5]))

fn backslash() -> Text:
    "\u{5c}" + "\\"
"#;

/// `xs.count(f)` as the reference documents it, `std.json.stringify` in the order of the declaration, and `\u{...}`.
#[test]
fn count_with_a_predicate_json_in_declaration_order_and_unicode_escapes() {
    assert_eq!(text(run(TWEET_GAPS, "counted", vec![])), "3 2 5");
    assert_eq!(
        text(run(TWEET_GAPS, "report", vec![])),
        r#"{"zeta":1,"alpha":"a","middle":[0.5]}"#
    );
    assert_eq!(text(run(TWEET_GAPS, "backslash", vec![])), "\\\\");
}

#[test]
fn a_program_knows_whether_it_runs_live() {
    let src = "fn mode() -> Bool:\n    std.env.live()\n";
    let (ast, _) = telvax_parser::parse(src);
    let (hir, _) = telvax_hir::lower(&ast.unwrap());
    let offline = Interp::new(hir.clone()).unwrap();
    assert!(matches!(
        offline.call("mode", vec![]).unwrap(),
        Value::Bool(false)
    ));
    let live = Interp::with_live(hir, true).unwrap();
    assert!(matches!(
        live.call("mode", vec![]).unwrap(),
        Value::Bool(true)
    ));
}

#[test]
fn cookie_values_that_would_break_the_header_are_refused() {
    let src = "from std.http import Response\n\nfn bad(v: Text) -> Int:\n    let r = Response.new(1).set_cookie(\"s\", v)\n    1\n\nfn site() -> Int:\n    let r = Response.new(1).set_cookie_with(\"s\", \"v\", -1, \"/\", True, False, \"None\")\n    1\n";
    let i = load(src);
    let e = i
        .call("bad", vec![Value::str("a b")])
        .unwrap_err()
        .to_string();
    assert!(e.contains("encode it"), "{e}");
    let e = i
        .call("bad", vec![Value::str("a;b")])
        .unwrap_err()
        .to_string();
    assert!(e.contains("encode it"), "{e}");
    let e = i.call("site", vec![]).unwrap_err().to_string();
    assert!(
        e.contains("SameSite=None, which browsers accept only with `secure`"),
        "{e}"
    );
}

#[test]
fn a_test_builds_an_http_response_for_a_mock() {
    let src = "from std.http.client import HttpResponse\n\nfn fetch() -> Text:\n    match std.http.client.get(\"http://nowhere.invalid/x\"):\n        case Ok(r):\n            f\"{r.status()} {r.header(\"Content-Type\").unwrap_or(\"\")} {r.text().unwrap()}\"\n        case Err(e):\n            e\n\nfn test_fetch() -> Text:\n    std.test.mock(\"std.http.client.get\", (url: Text) => Ok(HttpResponse.new(201, \"{\\\"a\\\": 1}\", {\"Content-Type\": \"application/json\"})))\n    fetch()\n";
    let got = text(run(src, "test_fetch", vec![]));
    assert_eq!(got, "201 application/json {\"a\": 1}");
}

/// A cache of structs, typed by its annotation, as the chat sessions of the gemini-chatbot-app port need.
#[test]
fn a_typed_cache_keeps_structs() {
    let src = r#"
type Session:
    user: Text
    turns: List[Text]

let sessions: Cache[Text, Session] = std.cache.new(100, 60.0)

fn talk(id: Text, said: Text) -> Text:
    let before = sessions.get(id).unwrap_or(Session(user: id, turns: []))
    var turns = before.turns
    turns.push(said)
    sessions.set(id, Session(user: before.user, turns: turns))
    f"{sessions.get(id).unwrap().turns.len()} {sessions.len()}"
"#;
    let i = load(src);
    let talk = |id: &str, said: &str| {
        text(
            i.call("talk", vec![Value::str(id), Value::str(said)])
                .unwrap(),
        )
    };
    assert_eq!(talk("a", "hi"), "1 1");
    assert_eq!(talk("a", "again"), "2 1");
    assert_eq!(talk("b", "hello"), "1 2");
}

#[test]
fn sets_have_unique_items_and_set_algebra() {
    let src = r#"
fn words() -> Text:
    let s: Set[Text] = {}
    s.insert("a")
    s.insert("b")
    s.insert("a")
    f"{s.len()} {s.contains("a")} {s.contains("z")}"

fn algebra() -> Text:
    let a = {1, 2, 3}
    let b = {2, 3, 4}
    let u = a.union(b)
    let i = a.intersection(b)
    let d = a.difference(b)
    f"{u.to_list()} {i.to_list()} {d.to_list()} {i.is_subset(a)}"

fn removed() -> Text:
    let s = {1, 2, 3}
    s.remove(2)
    let xs = s.to_list()
    f"{xs} {s.is_empty()} {s.len()}"

fn iterated() -> Text:
    let s = {"b", "a", "b"}
    var out = ""
    for x in s:
        out = out + x
    out
"#;
    let i = load(src);
    let call = |f: &str| text(i.call(f, vec![]).unwrap());
    assert_eq!(call("words"), "2 True False");
    assert_eq!(call("algebra"), "[1, 2, 3, 4] [2, 3] [1] True");
    assert_eq!(call("removed"), "[1, 3] False 2");
    assert_eq!(call("iterated"), "ab");
}
