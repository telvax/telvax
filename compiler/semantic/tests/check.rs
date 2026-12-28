use telvax_hir::{Ty, hir, lower};

fn check(src: &str) -> (hir::Program, Vec<String>) {
    let (ast, parse_errs) = telvax_parser::parse(src);
    assert!(parse_errs.is_empty(), "parse errors: {parse_errs:?}");
    let (hir, diags) = lower(&ast.unwrap());
    (hir, diags.into_iter().map(|d| d.message).collect())
}

fn errors(src: &str) -> Vec<String> {
    check(src).1
}

fn assert_clean(src: &str) {
    let errs = errors(src);
    assert!(errs.is_empty(), "unexpected errors: {errs:#?}");
}

fn assert_err(src: &str, needle: &str) {
    let errs = errors(src);
    assert!(
        errs.iter().any(|e| e.contains(needle)),
        "expected `{needle}` in {errs:#?}"
    );
}

#[test]
fn rag_example_is_clean() {
    let src = include_str!("../../../examples/rag-service.tvx");
    let (hir, errs) = check(src);
    assert!(errs.is_empty(), "{errs:#?}");

    let handler = hir.fns.iter().find(|f| f.name == "handle_rag").unwrap();
    let ep = handler.endpoint.as_ref().unwrap();
    assert_eq!(ep.path, "/v1/rag/query");
    assert_eq!(ep.method, hir::HttpMethod::Post);
    assert!(matches!(handler.params[0].ty, Ty::Struct(ref s) if s == "QueryPayload"));
    assert_eq!(hir.structs.len(), 3);
    assert_eq!(hir.globals.len(), 3);
}

#[test]
fn pipe_is_desugared_into_a_call() {
    let (hir, errs) = check(
        r#"
fn inc(x: i32) -> i32:
    x

fn f(a: i32) -> i32:
    a |> inc()
"#,
    );
    assert!(errs.is_empty(), "{errs:?}");
    let f = hir.fns.iter().find(|f| f.name == "f").unwrap();
    let tail = f.body.tail.as_ref().unwrap();
    let hir::ExprKind::Call { callee, args } = &tail.kind else {
        panic!("{:?}", tail.kind)
    };
    assert!(matches!(&callee.kind, hir::ExprKind::Fn(n) if n == "inc"));
    assert_eq!(args.len(), 1);
}

#[test]
fn pipe_type_errors_are_checked_through_the_call() {
    assert_err(
        r#"
fn inc(x: i32) -> i32:
    x

fn f(s: Text) -> i32:
    s |> inc()
"#,
        "expected `i32`, found `Text`",
    );
    assert_err(
        r#"
fn f(a: i32) -> i32:
    a |> 3
"#,
        "right side of `|>`",
    );
}

#[test]
fn tensor_shapes_are_enforced() {
    let ok = r#"
fn take(x: Tensor[f32, 4]):
    pass

fn f(y: Tensor[f32, 4]):
    take(y)
"#;
    assert_clean(ok);
    assert_err(
        r#"
fn take(x: Tensor[f32, 4]):
    pass

fn f(y: Tensor[f32, 8]):
    take(y)
"#,
        "expected `Tensor[f32, 4]`, found `Tensor[f32, 8]`",
    );
    assert_err(
        r#"
fn take(x: Tensor[f32, 4]):
    pass

fn f(y: Tensor[f32, 4, 4]):
    take(y)
"#,
        "mismatched types",
    );
    assert_err(
        r#"
fn take(x: Tensor[f32, 4]):
    pass

fn f(y: Tensor[i32, 4]):
    take(y)
"#,
        "mismatched types",
    );
    // Symbolic dimensions match any size.
    assert_clean(
        r#"
fn take(x: Tensor[f32, 4]):
    pass

fn f(y: Tensor[f32, N]):
    take(y)
"#,
    );
}

#[test]
fn invalid_tensor_types() {
    assert_err(
        r#"
fn f(x: Tensor[Text, 4]):
    pass
"#,
        "numeric primitive",
    );
    assert_err(
        r#"
fn f(x: Tensor[f32]):
    pass
"#,
        "`Tensor` expects",
    );
    assert_err(
        r#"
fn f(x: Tensor[f32, 0]):
    pass
"#,
        "greater than zero",
    );
}

#[test]
fn name_resolution() {
    assert_err(
        r#"
fn f() -> i32:
    missing
"#,
        "cannot find `missing`",
    );
    assert_err(
        r#"
fn f(x: Nope):
    pass
"#,
        "cannot find type `Nope`",
    );
    assert_err(
        r#"
type A:
    pass

fn f():
    A
"#,
        "is a type, not a value",
    );
    assert_err(
        r#"
fn f():
    pass

fn f():
    pass
"#,
        "defined twice",
    );
    assert_err(
        r#"
fn f(a: i32, a: i32):
    pass
"#,
        "declared twice",
    );
    assert_clean(
        r#"
import std.ai.llm.OpenAIClient

let c = OpenAIClient.new("m")

fn f():
    let x = c
"#,
    );
    // A binding is not visible inside its own initializer.
    assert_err(
        r#"
fn f():
    let x = x
"#,
        "cannot find `x`",
    );
}

#[test]
fn literals_adapt_to_context() {
    assert_clean(
        r#"
fn f(a: f32) -> f32:
    a + 1
"#,
    );
    assert_clean(
        r#"
fn f():
    let x: f32 = 1.5
    let y: u8 = 3
    let z: Float = 2
"#,
    );
    assert_err(
        r#"
fn f():
    let x: i32 = 1.5
"#,
        "expected `i32`, found `{float}`",
    );
    assert_err(
        r#"
fn f():
    let x: i32 = "a"
"#,
        "expected `i32`, found `Text`",
    );
}

#[test]
fn calls() {
    assert_err(
        r#"
fn g(a: i32):
    pass

fn f():
    g(1, 2)
"#,
        "expected 1 argument(s), found 2",
    );
    assert_err(
        r#"
fn g(a: i32):
    pass

fn f():
    g(True)
"#,
        "expected `i32`, found `Bool`",
    );
    assert_err(
        r#"
fn f(a: i32):
    a()
"#,
        "expected a function",
    );
}

#[test]
fn structs() {
    let decl = r#"
type P:
    x: i32
    name: Text
"#;
    assert_clean(&format!(
        r#"
{decl}
fn f() -> P:
    P(x: 1, name: "a")
"#
    ));
    assert_err(
        &format!(
            r#"
{decl}
fn f():
    P(x: 1)
"#
        ),
        "missing field(s) in `P`: `name`",
    );
    assert_err(
        &format!(
            r#"
{decl}
fn f():
    P(x: 1, name: "a", y: 2)
"#
        ),
        "no field `y`",
    );
    assert_err(
        &format!(
            r#"
{decl}
fn f(p: P) -> i32:
    p.nope
"#
        ),
        "no field `nope`",
    );
    assert_err(
        &format!(
            r#"
{decl}
fn f():
    P(x: "s", name: "a")
"#
        ),
        "expected `i32`",
    );
    assert_err(
        r#"
type A:
    x: i32
    x: i32
"#,
        "declared twice",
    );
    // RFC 0056 §5: an undeclared constructor tag synthesizes a structural record.
    let (hir, errs) = check(
        "fn f():
    Q(a: 1)
",
    );
    assert!(errs.is_empty(), "{errs:#?}");
    assert!(hir.structs.iter().any(|s| s.name == "Q"));
    assert_err(
        "fn f():
    Q(a: 1, a: 2)
",
        "E-RECORD-FIELDS: duplicate field `a` in structural record `Q`",
    );
    assert_err(
        "fn f():
    Q(a: 1).b
",
        "E-RECORD-FIELD: field `b` not found on structural record",
    );
    assert_err(
        r#"fn f():
    Q(a: 1)
    Q(a: "x")
"#,
        "E-RECORD-CONFLICT: structural record `Q` conflicts",
    );
}

#[test]
fn returns_and_blocks() {
    assert_clean(
        r#"
fn f() -> i32:
    1
"#,
    );
    assert_clean(
        r#"
fn f(c: Bool) -> i32:
    if c:
        return 1
    2
"#,
    );
    assert_err(
        r#"
fn f() -> i32:
    let x = 1
"#,
        "expected `i32`, found `None`",
    );
    assert_err(
        r#"
fn f() -> i32:
    return
"#,
        "needs a value",
    );
    assert_err(
        r#"
fn f() -> i32:
    "s"
"#,
        "expected `i32`, found `Text`",
    );
    assert_clean(
        r#"
fn f():
    return
"#,
    );
}

#[test]
fn conditions_and_operators() {
    assert_err(
        r#"
fn f():
    if 1:
        pass
"#,
        "expected `Bool`, found `{integer}`",
    );
    assert_err(
        r#"
fn f(c: Bool) -> i32:
    if c:
        1
    else:
        "s"
"#,
        "incompatible types",
    );
    assert_clean(
        r#"
fn f(c: Bool) -> i32:
    if c:
        1
    else:
        2
"#,
    );
    assert_err(
        r#"
fn f() -> i32:
    1 + "a"
"#,
        "mismatched operand types",
    );
    assert_err(
        r#"
fn f() -> Bool:
    True and 1
"#,
        "expected `Bool`",
    );
    assert_err(
        r#"
fn f() -> Bool:
    True < False
"#,
        "cannot order",
    );
    assert_clean(
        r#"
fn f(a: Text) -> Text:
    a + "x"
"#,
    );
    assert_err(
        r#"
fn f():
    let x = -"a"
"#,
        "cannot apply",
    );
}

#[test]
fn result_constructors_follow_the_declared_type() {
    assert_clean(
        r#"
fn f() -> Result[i32, Text]:
    Ok(1)
"#,
    );
    assert_clean(
        r#"
fn f() -> Result[i32, Text]:
    Err("bad")
"#,
    );
    assert_err(
        r#"
fn f() -> Result[i32, Text]:
    Ok("x")
"#,
        "expected `i32`, found `Text`",
    );
    assert_err(
        r#"
fn f() -> Result[i32, Text]:
    Err(1)
"#,
        "expected `Text`, found `{integer}`",
    );
    assert_err(
        r#"
fn f() -> Result[i32, Text]:
    Ok(1, 2)
"#,
        "exactly one argument",
    );
}

#[test]
fn string_and_vec_methods() {
    assert_clean(
        r#"
fn f(s: Text) -> Bool:
    s.is_empty()
"#,
    );
    assert_err(
        r#"
fn f(s: Text) -> i32:
    s.is_empty()
"#,
        "expected `i32`, found `Bool`",
    );
    assert_clean(
        r#"
fn f(v: List[i32]) -> u64:
    v.len()
"#,
    );
}

#[test]
fn endpoints() {
    let ok = r#"
type Q:
    a: i32

@endpoint(POST, "/x")
fn h(q: Q) -> Result[Q, Text]:
    Ok(q)
"#;
    assert_clean(ok);
    let get = r#"
@endpoint(path: "/ping")
fn h() -> Result[Text, Text]:
    Ok("pong")
"#;
    let (hir, errs) = check(get);
    assert!(errs.is_empty(), "{errs:?}");
    assert_eq!(
        hir.fns[0].endpoint.as_ref().unwrap().method,
        hir::HttpMethod::Get
    );

    assert_err(
        r#"
@endpoint(method: "GET")
fn h() -> Result[i32, i32]:
    Ok(1)
"#,
        "requires a `path`",
    );
    assert_err(
        r#"
@endpoint(path: "x")
fn h() -> Result[i32, i32]:
    Ok(1)
"#,
        "must start with `/`",
    );
    assert_err(
        r#"
@endpoint(FETCH, "/x")
fn h() -> Result[i32, i32]:
    Ok(1)
"#,
        "unsupported HTTP method",
    );
    assert_err(
        r#"
@endpoint(POST, "/x")
fn h() -> Result[i32, i32]:
    Ok(1)
"#,
        "payload parameter",
    );
    assert_err(
        r#"
@endpoint(path: "/x")
fn h(a: i32) -> Result[i32, i32]:
    Ok(1)
"#,
        "must be a `type`",
    );
    assert_err(
        r#"
@endpoint(path: "/x")
fn h() -> i32:
    1
"#,
        "must return `Result",
    );
    assert_err(
        r#"
@endpoint(path: "/x", color: "r")
fn h() -> Result[i32, i32]:
    Ok(1)
"#,
        "unknown `@endpoint` argument",
    );
    assert_err(
        r#"
@route
fn h():
    pass
"#,
        "unknown attribute",
    );
    assert_err(
        r#"
@endpoint(path: "/x")
fn a() -> Result[i32, i32]:
    Ok(1)

@endpoint(path: "/x")
fn b() -> Result[i32, i32]:
    Ok(1)
"#,
        "duplicate endpoint",
    );
}

#[test]
fn path_parameters_name_function_parameters() {
    let (hir, errs) = check(
        r#"
type Patch:
    note: Text

@endpoint(PATCH, "/v1/jobs/{job_id}/steps/{step}")
fn h(job_id: Text, step: i32, p: Patch) -> Result[Patch, Text]:
    Ok(p)

@endpoint(GET, "/v1/results/{id}")
fn r(id: Text) -> Result[Text, Text]:
    Ok(id)
"#,
    );
    assert!(errs.is_empty(), "{errs:#?}");
    let ep = hir.fns[0].endpoint.as_ref().unwrap();
    assert_eq!(ep.path_params, ["job_id", "step"]);
    assert!(hir.fns[1].endpoint.as_ref().unwrap().path_params == ["id"]);
    // A POST with only path parameters needs no payload.
    assert_clean(
        r#"
@endpoint(POST, "/v1/jobs/{id}/cancel")
fn c(id: Text) -> Result[Text, Text]:
    Ok(id)
"#,
    );
}

#[test]
fn path_parameter_mistakes_are_reported() {
    assert_err(
        r#"
@endpoint(GET, "/v1/results/{job_id}")
fn r(id: Text) -> Result[Text, Text]:
    Ok(id)
"#,
        "the path has `{job_id}` but the function has no parameter named `job_id`",
    );
    assert_err(
        r#"
type Q:
    a: Text

@endpoint(GET, "/v1/results/{q}")
fn r(q: Q) -> Result[Text, Text]:
    Ok("x")
"#,
        "the parameter `q` is in the path, so its type must be Text, Int, Float or Bool",
    );
    assert_err(
        r#"
@endpoint(GET, "/v1/{id}/x/{id}")
fn r(id: Text) -> Result[Text, Text]:
    Ok(id)
"#,
        "the path names `id` twice",
    );
    assert_err(
        r#"
@endpoint(GET, "/v1/job-{id}")
fn r(id: Text) -> Result[Text, Text]:
    Ok(id)
"#,
        "write a path parameter as a whole segment",
    );
    assert_err(
        r#"
@endpoint(GET, "/a/{x}")
fn a(x: Text) -> Result[Text, Text]:
    Ok(x)

@endpoint(GET, "/a/{y}")
fn b(y: Text) -> Result[Text, Text]:
    Ok(y)
"#,
        "duplicate endpoint",
    );
    assert_err(
        r#"
type A:
    a: Text

type B:
    b: Text

@endpoint(POST, "/v1/{id}")
fn r(id: Text, a: A, b: B) -> Result[Text, Text]:
    Ok(id)
"#,
        "at most one parameter that is not in the path",
    );
}

#[test]
fn a_request_parameter_is_not_the_payload() {
    assert_clean(
        r#"
import std.http.Request
import std.http.Status

type Cleared:
    cleared: i32

@endpoint(DELETE, "/v1/cache")
fn clear(req: Request) -> Result[Cleared, Status]:
    if req.header("x-admin-token") != Some("t"):
        return Err(Status.Unauthorized("invalid token"))
    Ok(Cleared(cleared: 1))

type Patch:
    note: Text

@endpoint(PUT, "/v1/jobs/{id}")
fn put(id: Text, req: Request, p: Patch) -> Result[Text, Text]:
    Ok(req.method() + req.path() + id + p.note)
"#,
    );
    assert_err(
        r#"
import std.http.Request

@endpoint(GET, "/x")
fn h(a: Request, b: Request) -> Result[Text, Text]:
    Ok("x")
"#,
        "at most one parameter of type `Request`",
    );
    assert_err(
        r#"
import std.http.Request

@endpoint(GET, "/x")
fn h(req: Request) -> Result[Text, Text]:
    Ok(req.session_of("a"))
"#,
        "no method `session_of` on type `Request`",
    );
}

#[test]
fn a_response_sets_the_status_and_headers() {
    assert_clean(
        r#"
import std.http.Response
import std.http.Status

type Accepted:
    job_id: Text

@endpoint(POST, "/jobs")
fn submit(a: Accepted) -> Result[Response, Status]:
    Ok(Response.new(a).status(202).header("location", "/jobs/1"))
"#,
    );
    assert_err(
        r#"
import std.http.Response

fn f() -> Response:
    Response.new(1).status("accepted")
"#,
        "must be an integer",
    );
    assert_err(
        r#"
import std.http.Response

fn f() -> Response:
    Response.new(1).header("a")
"#,
        "argument",
    );
    assert_err(
        r#"
import std.http.Response

fn f() -> Response:
    Response.new(1).cookie("a")
"#,
        "no method `cookie` on type `Response`",
    );
}

#[test]
fn closures_and_extern_calls_stay_lenient() {
    assert_clean(
        r#"
import std.iter.map

fn f(v: List):
    let r = v |> std.iter.map(d => d.text) |> std.collect()
"#,
    );
    assert_clean(
        r#"
fn f():
    let g = (a, b) => a + b
"#,
    );
}

#[test]
fn diagnostics_render_with_source_context() {
    let src = r#"
fn f() -> i32:
    "oops"
"#;
    let (ast, _) = telvax_parser::parse(src);
    let (_, diags) = lower(&ast.unwrap());
    let out = telvax_diagnostics::render("main.tvx", src, &diags, false);
    assert!(out.contains("main.tvx:3:5"), "{out}");
    assert!(out.contains("expected `i32`, found `Text`"), "{out}");
}

// ---- standard library ----------------------------------------------------------------------

#[test]
fn std_functions_are_typed() {
    assert_clean(
        r#"
fn f(s: Text) -> Text:
    s |> std.text.clean_whitespace() |> std.text.truncate(10)
"#,
    );
    assert_err(
        r#"
fn f(n: i32) -> Text:
    std.text.trim(n)
"#,
        "argument 1 must be `Text`, found `i32`",
    );
    assert_err(
        r#"
fn f(s: Text) -> Text:
    std.text.truncate(s)
"#,
        "expected 2 argument(s), found 1",
    );
    assert_err(
        r#"
fn f(s: Text) -> Text:
    std.text.truncate(s, "x")
"#,
        "must be an integer",
    );
    assert_err(
        r#"
fn f(s: Text) -> i32:
    std.text.trim(s)
"#,
        "expected `i32`, found `Text`",
    );
}

#[test]
fn std_unknown_items_are_errors() {
    assert_err(
        r#"
fn f():
    std.text.nope()
"#,
        "cannot find `std.text.nope`",
    );
    assert_err(
        r#"
import std.nope.Thing

fn f():
    pass
"#,
        "unresolved import",
    );
    assert_err(
        r#"
import std.text

fn f():
    text.nope()
"#,
        "cannot find `std.text.nope`",
    );
    assert_err(
        r#"
fn f():
    let x = std.text
"#,
        "is not a value",
    );
}

#[test]
fn iterators_propagate_element_types() {
    assert_clean(
        r#"
type D:
    text: Text

fn f(v: List[D]) -> Text:
    v |> std.iter.map(d => d.text) |> std.text.join(", ")
"#,
    );
    // The closure parameter is `D`, so a missing field is caught inside it.
    assert_err(
        r#"
type D:
    text: Text

fn f(v: List[D]):
    v |> std.iter.map(d => d.nope)
"#,
        "no field `nope`",
    );
    assert_err(
        r#"
fn f(v: List[Text]) -> List[i32]:
    v |> std.iter.map(s => s)
"#,
        "expected `List[i32]`, found `List[Text]`",
    );
    assert_err(
        r#"
fn f(n: i32):
    std.iter.map(n, x => x)
"#,
        "must be a `List`",
    );
    assert_err(
        r#"
fn f(v: List[i32]):
    v |> std.iter.filter(x => 1)
"#,
        "must be `(_) -> Bool`",
    );
    assert_clean(
        r#"
fn f(v: List[i32]) -> u64:
    v |> std.iter.take(3) |> std.iter.count()
"#,
    );
}

#[test]
fn std_types_have_typed_methods() {
    let head = r#"
import std.ai.embeddings.OllamaEmbedder
import std.ai.llm.OpenAIClient

let e = OllamaEmbedder.new("nomic-embed-text")
let l = OpenAIClient.new("m")
"#;
    assert_clean(&format!(
        r#"
{head}
fn f(t: Text) -> Tensor[f32, 768]:
    t |> e.embed()
"#
    ));
    assert_err(
        &format!(
            r#"
{head}
fn f(t: Text) -> Tensor[f32, 512]:
    t |> e.embed()
"#
        ),
        "expected `Tensor[f32, 512]`, found `Tensor[f32, 768]`",
    );
    assert_err(
        &format!(
            r#"
{head}
fn f(t: Text) -> Text:
    l.nope(t)
"#
        ),
        "no method `nope` on type `OpenAIClient`",
    );
    assert_err(
        &format!(
            r#"
{head}
fn f() -> Text:
    l.complete(1)
"#
        ),
        "must be `Text`",
    );
}

#[test]
fn vector_query_pipeline() {
    let head = r#"
import std.db.pgvector.PgVectorClient

let db = PgVectorClient.connect("postgresql://x")
"#;
    assert_clean(&format!(
        r#"
{head}
fn f(v: Tensor[f32, 768]) -> List[Text]:
    db.search_collection("kb") |> db.with_vector(v) |> db.limit(3) |> db.execute()
"#
    ));
    assert_err(
        &format!(
            r#"
{head}
fn f(v: Tensor[f32, 8]):
    db.search_collection("kb") |> db.with_vector(v)
"#
        ),
        "must be `Tensor[f32, 768]`",
    );
    assert_err(
        &format!(
            r#"
{head}
fn f():
    db.execute("kb")
"#
        ),
        "must be `VectorQuery`",
    );
}

#[test]
fn status_constructors_flow_into_endpoint_results() {
    let src = r#"
import std.http.Status

fn f(ok: Bool) -> Result[Text, Status]:
    if ok:
        return Ok("y")
    Err(Status.NotFound("nope"))
"#;
    assert_clean(src);
    assert_err(
        r#"
import std.http.Status

fn f() -> Result[Text, Status]:
    Err(Status.Teapot("x"))
"#,
        "cannot find `std.http.Status.Teapot`",
    );
}

// ---- mutation, loops, arrays ---------------------------------------------------------------

#[test]
fn mutable_locals() {
    assert_clean(
        r#"
fn f() -> i32:
    var x = 1
    x = x + 1
    x += 3
    x
"#,
    );
    assert_err(
        r#"
fn f():
    var x = 1
    x = "s"
"#,
        "expected `{integer}`, found `Text`",
    );
    assert_err(
        r#"
let g = 1

fn f():
    g = 2
"#,
        "cannot assign to the global `g`",
    );
    assert_err(
        r#"
fn f(p: i32):
    let x = 1
    1 + 2 = 3
"#,
        "must be a variable",
    );
}

#[test]
fn while_loops() {
    assert_clean(
        r#"
fn f(n: i32) -> i32:
    var i = 0
    var s = 0
    while i < n:
        s += i
        i += 1
    s
"#,
    );
    assert_err(
        r#"
fn f():
    while 1:
        pass
"#,
        "expected `Bool`, found `{integer}`",
    );
    assert_clean(
        r#"
fn f(n: i32) -> i32:
    var i = 0
    while True:
        if i > n:
            return i
        i += 1
    0
"#,
    );
}

#[test]
fn for_loops() {
    assert_clean(
        r#"
fn f(n: i32) -> i32:
    var s = 0
    for i in range(n):
        s += i
    s
"#,
    );
    assert_clean(
        r#"
fn f(n: u8) -> u8:
    var s: u8 = 0
    for i in range(1, n + 1):
        s += i
    s
"#,
    );
    assert_clean(
        r#"
fn f(v: List[Float]) -> Float:
    var s = 0.0
    for x in v:
        s += x
    s
"#,
    );
    assert_err(
        r#"
fn f():
    for i in range(1.5):
        pass
"#,
        "range bounds",
    );
    assert_err(
        r#"
fn f(a: i32, b: Int):
    for i in range(a, b):
        pass
"#,
        "different types",
    );
    assert_err(
        r#"
fn f(s: Text):
    for c in s:
        pass
"#,
        "cannot iterate over",
    );
    assert_err(
        r#"
fn f():
    for i in range(3):
        i = 1
"#,
        "immutable variable `i`",
    );
    assert_err(
        r#"
fn f():
    for i in range(3):
        pass
    let y = i
"#,
        "cannot find `i`",
    );
}

#[test]
fn arrays_and_indexing() {
    assert_clean(
        r#"
fn f() -> List[i32]:
    [1, 2, 3]
"#,
    );
    assert_clean(
        r#"
fn f() -> List[f32]:
    [1, 2.5]
"#,
    );
    assert_clean(
        r#"
fn f() -> List[Text]:
    []
"#,
    );
    assert_err(
        r#"
fn f():
    let v = [1, "a"]
"#,
        "expected `{integer}`, found `Text`",
    );
    assert_err(
        r#"
fn f() -> List[Text]:
    [1]
"#,
        "expected `Text`, found `{integer}`",
    );
    assert_clean(
        r#"
fn f(v: List[i32], i: u8) -> i32:
    v[i] + [4, 5][1]
"#,
    );
    assert_err(
        r#"
fn f(v: List[i32]) -> i32:
    v["a"]
"#,
        "indices must be integers",
    );
    assert_err(
        r#"
fn f(n: i32) -> i32:
    n[0]
"#,
        "cannot index into",
    );
    assert_err(
        r#"
fn f(v: List[i32]) -> Text:
    v[0]
"#,
        "expected `Text`, found `i32`",
    );
    assert_clean(
        r#"
fn f(v: List[List[i32]]) -> i32:
    v[0][1]
"#,
    );
}

// ---- literal type inference ----------------------------------------------------------------

#[test]
fn literals_are_pinned_by_their_uses() {
    // `s` starts as a bare literal and becomes u8 through its uses.
    assert_clean(
        r#"
fn f(n: u8) -> u8:
    var s = 0
    for i in range(1, n + 1):
        s += i
    s
"#,
    );
    assert_clean(
        r#"
fn f(n: Int) -> Int:
    var i = 0
    var s = 0
    while i < n:
        s += i
        i += 1
    s
"#,
    );
    assert_clean(
        r#"
fn f(x: f32) -> f32:
    var a = 0.5
    a = a * x
    a
"#,
    );
    assert_clean(
        r#"
fn take(a: Int):
    pass

fn f():
    let x = 5
    take(x)
"#,
    );
    assert_clean(
        r#"
fn f() -> List[u8]:
    let v = [1, 2, 3]
    v
"#,
    );
    assert_clean(
        r#"
fn f(c: Bool) -> Int:
    let a = 1
    let b = 2
    if c:
        a
    else:
        b + 1000000000000
"#,
    );
    assert_clean(
        r#"
fn f() -> i32:
    let a = 1
    let b = a
    let c = b
    c
"#,
    );
}

#[test]
fn conflicting_literal_uses_are_still_errors() {
    assert_err(
        r#"
fn f(a: u8, b: Int):
    let x = 1
    let y = a + x
    let z = b + x
"#,
        "mismatched operand types",
    );
    assert_err(
        r#"
fn f():
    let x = 1
    let s: Text = x
"#,
        "expected `Text`, found `{integer}`",
    );
    assert_err(
        r#"
fn f():
    let x = 1.5
    let y: i32 = x
"#,
        "expected `i32`, found `{float}`",
    );
    assert_err(
        r#"
fn f(a: Float):
    let x = 1
    let y = a + x
"#,
        "mismatched operand types",
    );
    assert_err(
        r#"
fn f() -> Bool:
    let x = 1
    x
"#,
        "expected `Bool`",
    );
}

#[test]
fn unconstrained_literals_default_and_leave_no_variables_behind() {
    let (hir, errs) = check(
        r#"
fn f() -> i32:
    let a = 1
    let b = 2.5
    let v = [3, 4]
    a + v[0]
"#,
    );
    assert!(errs.is_empty(), "{errs:?}");
    let dump = format!("{hir:?}");
    assert!(
        !dump.contains("IntVar") && !dump.contains("FloatVar"),
        "{dump}"
    );

    let (hir, errs) = check(
        r#"
fn f():
    let a = 1
    let b = a + 2
    let c = 1.5 * 2
    for i in range(10):
        let d = i
"#,
    );
    assert!(errs.is_empty(), "{errs:?}");
    let dump = format!("{hir:?}");
    assert!(
        !dump.contains("IntVar") && !dump.contains("FloatVar"),
        "{dump}"
    );
}

#[test]
fn assignment_to_fields_and_elements() {
    let decl = r#"
type P:
    x: i32
    name: Text
    tags: List[i32]

type W:
    p: P
    n: u8
"#;
    assert_clean(&format!(
        r#"
{decl}
fn f() -> i32:
    var p = P(x: 1, name: "a", tags: [1, 2])
    p.x = 5
    p.x += 1
    p.tags[1] = p.x
    p.name = p.name + "!"
    p.x
"#
    ));
    assert_clean(&format!(
        r#"
{decl}
fn f(w: W) -> u8:
    w.n = 3
    w.p.x = 1
    w.p.tags[0] += 2
    w.n
"#
    ));
    assert_clean(
        r#"
fn fill(v: List[i32], x: i32):
    v[0] = x
    v[1] = x * 2
"#,
    );
    assert_clean(
        r#"
fn f():
    var grid = [[1, 2], [3, 4]]
    grid[1][0] = 9
"#,
    );
    assert_err(
        &format!(
            r#"
{decl}
fn f():
    var p = P(x: 1, name: "a", tags: [])
    p.x = "s"
"#
        ),
        "expected `i32`, found `Text`",
    );
    assert_err(
        &format!(
            r#"
{decl}
fn f():
    var p = P(x: 1, name: "a", tags: [])
    p.nope = 1
"#
        ),
        "no field `nope`",
    );
    assert_err(
        r#"
fn f():
    var x = 1
    x.y = 2
"#,
        "cannot assign to a field of",
    );
    assert_err(
        r#"
fn f():
    var x = 1
    x[0] = 2
"#,
        "cannot index into",
    );
    assert_err(
        r#"
fn f():
    var v = [1, 2]
    v["a"] = 1
"#,
        "indices must be integers",
    );
    assert_err(
        r#"
fn f():
    var v = [1, 2]
    v[0] = "s"
"#,
        "expected `{integer}`, found `Text`",
    );
    assert_err(
        r#"
fn f():
    let v = [1, 2]
    f()[0] = 1
"#,
        "must be a variable, a field or an index",
    );
}

// ---- tensor operations ---------------------------------------------------------------------

#[test]
fn tensor_shapes_flow_through_operations() {
    let ok = r#"
fn f(a: Tensor[f32, 2, 3], b: Tensor[f32, 3, 4], v: Tensor[f32, 3]) -> Tensor[f32, 2, 4]:
    a |> std.tensor.matmul(b)

fn g(a: Tensor[f32, 2, 3], v: Tensor[f32, 3]) -> Tensor[f32, 2]:
    a |> std.tensor.matmul(v)

fn h(a: Tensor[f32, 4], b: Tensor[f32, 4]) -> f32:
    std.tensor.dot(a, b)

fn i(a: Tensor[f32, 4], b: Tensor[f32, 4]) -> Tensor[f32, 4]:
    std.tensor.add(a, b) |> std.tensor.relu() |> std.tensor.scale(0.5) |> std.tensor.softmax()

fn t(a: Tensor[f32, 2, 3]) -> Tensor[f32, 3, 2]:
    std.tensor.transpose(a)

fn s(a: Tensor[f32, 2, 3]) -> f32:
    std.tensor.sum(a) + std.tensor.mean(a)

fn am(a: Tensor[f32, 5]) -> u64:
    std.tensor.argmax(a)

fn sym(a: Tensor[f32, N], b: Tensor[f32, 8]) -> Tensor[f32, 8]:
    std.tensor.mul(a, b)
"#;
    assert_clean(ok);
}

#[test]
fn tensor_shape_mismatches_are_compile_errors() {
    assert_err(
        r#"
fn f(a: Tensor[f32, 2, 3], b: Tensor[f32, 4, 5]):
    std.tensor.matmul(a, b)
"#,
        "std.tensor.matmul: inner dimensions 3 and 4 do not match",
    );
    assert_err(
        r#"
fn f(a: Tensor[f32, 4], b: Tensor[f32, 5]):
    std.tensor.add(a, b)
"#,
        "std.tensor.add: cannot broadcast shapes [4] and [5] at axis 0",
    );
    assert_err(
        r#"
fn f(a: Tensor[f16, 4], b: Tensor[i32, 4]):
    std.tensor.add(a, b)
"#,
        "cannot combine Tensor[f16, ..] and Tensor[i32, ..]; convert both to f32 first",
    );
    assert_err(
        r#"
fn f(a: Tensor[f32, 4]) -> Tensor[f32, 2]:
    std.tensor.softmax(a)
"#,
        "expected `Tensor[f32, 2]`",
    );
    assert_err(
        r#"
fn f(a: Tensor[f32, 2, 2], b: Tensor[f32, 2, 2]):
    std.tensor.dot(a, b)
"#,
        "rank-1",
    );
    assert_err(
        r#"
fn f(a: Tensor[f32, 4]):
    std.tensor.transpose(a)
"#,
        "std.tensor.transpose: axis -2 is out of range for rank 1",
    );
    assert_err(
        r#"
fn f(a: i32):
    std.tensor.relu(a)
"#,
        "must be a `Tensor`",
    );
    assert_err(
        r#"
fn f(a: Tensor[f32, 2]):
    std.tensor.scale(a, "x")
"#,
        "must be a float",
    );
}

#[test]
fn tensor_constructors_need_a_known_result_type() {
    assert_clean(
        r#"
fn f() -> Tensor[f32, 2, 3]:
    std.tensor.zeros()
"#,
    );
    assert_clean(
        r#"
fn f(v: List[f32]) -> Tensor[f32, 3]:
    std.tensor.from_vec(v)
"#,
    );
    assert_clean(
        r#"
fn f(a: Tensor[f32, 2, 3]) -> Tensor[f32, 6]:
    std.tensor.reshape(a)
"#,
    );
    assert_err(
        r#"
fn f():
    let t = std.tensor.zeros()
"#,
        "annotate it",
    );
    assert_err(
        r#"
fn f(a: Tensor[f32, 2, 3]) -> Tensor[f32, 5]:
    std.tensor.reshape(a)
"#,
        "cannot reshape [2, 3] (6 elements) into [5] (5 elements)",
    );
    assert_clean(
        r#"
fn f(a: Tensor[f32, 4]) -> List[f32]:
    std.tensor.to_vec(a)
"#,
    );
}

// ---- tables --------------------------------------------------------------------------------

const ROW: &str = r#"
type Row:
    id: Int
    score: f32
    name: Text
    ok: Bool
"#;

#[test]
fn tables_have_typed_columns() {
    assert_clean(&format!(
        r#"
{ROW}
fn f(t: Table[Row]) -> Tensor[f32, N]:
    t.score

fn g(t: Table[Row]) -> List[Text]:
    t.name

fn h(t: Table[Row]) -> u64:
    t.len()

fn i(t: Table[Row]) -> Row:
    t[0]

fn j(t: Table[Row]) -> f32:
    var s = 0.0
    for r in t:
        s += r.score
    s

fn k(t: Table[Row]) -> Tensor[Int, N]:
    t.id
"#
    ));
    assert_err(
        &format!(
            r#"
{ROW}
fn f(t: Table[Row]):
    t.nope
"#
        ),
        "no column `nope`",
    );
    assert_err(
        &format!(
            r#"
{ROW}
fn f(t: Table[Row]) -> List[Text]:
    t.score
"#
        ),
        "expected `List[Text]`",
    );
}

#[test]
fn table_batches_need_a_declared_result() {
    assert_clean(
        r#"
type R:
    id: Int

fn parts(path: Text) -> List[Table[R]]:
    std.table.read_csv_batches(path, 1000)

fn halves(t: Table[R]) -> List[Table[R]]:
    t.split(2)
"#,
    );
    assert_err(
        r#"
fn f(path: Text):
    let parts = std.table.read_csv_batches(path, 10)
"#,
        "annotate the result",
    );
}

#[test]
fn dates_and_timestamps_are_text_columns() {
    assert_clean(
        r#"
type E:
    day: Date
    at: Timestamp?

fn f(t: Table[E]) -> List[Date]:
    t.day

fn g(d: Date) -> Text:
    d.slice(0, 4)

fn h() -> Date:
    "2026-10-17"
"#,
    );
    assert_err(
        r#"
fn f(d: Date) -> Timestamp:
    d
"#,
        "mismatched types",
    );
}

#[test]
fn table_columns_can_be_optional() {
    assert_clean(
        r#"
type R:
    id: Int
    temp: f64?

fn f(t: Table[R]) -> List[f64?]:
    t.temp
"#,
    );
    assert_err(
        r#"
type R:
    xs: List[i32]?

fn f(t: Table[R]):
    pass
"#,
        "table columns must be",
    );
}

#[test]
fn table_schemas_must_be_flat_structs() {
    assert_err(
        r#"
type R:
    xs: List[i32]

fn f(t: Table[R]):
    pass
"#,
        "table columns must be",
    );
    assert_err(
        r#"
fn f(t: Table[i32]):
    pass
"#,
        "must be a type",
    );
    assert_err(
        r#"
fn f(t: Table):
    pass
"#,
        "takes one type argument",
    );
    assert_err(
        r#"
type E:
    pass

fn f(t: Table[E]):
    pass
"#,
        "no fields",
    );
}

#[test]
fn table_functions() {
    assert_clean(&format!(
        r#"
{ROW}
fn a() -> Table[Row]:
    std.table.read_csv("x.csv")

fn b() -> Table[Row]:
    std.table.read_parquet("x.parquet")

fn c(t: Table[Row]) -> Table[Row]:
    t |> std.table.sql("SELECT * FROM t WHERE score > 1")

fn d(rows: List[Row]) -> Table[Row]:
    std.table.from_rows(rows)

fn e(t: Table[Row]) -> List[Row]:
    std.table.to_rows(t)

fn f(t: Table[Row]) -> Table[Row]:
    t |> std.table.filter(r => r.score > 0.5)

fn g(t: Table[Row]):
    std.table.write_csv(t, "o.csv")
    std.table.write_parquet(t, "o.parquet")

fn h(t: Table[Row]) -> u64:
    std.table.len(t)
"#
    ));
    assert_err(
        &format!(
            r#"
{ROW}
fn f():
    let t = std.table.read_csv("x")
"#
        ),
        "annotate the result",
    );
    assert_err(
        &format!(
            r#"
{ROW}
fn f(t: Table[Row]) -> Table[Row]:
    std.table.filter(t, r => r.nope)
"#
        ),
        "no field `nope`",
    );
    assert_err(
        &format!(
            r#"
{ROW}
fn f(t: Table[Row]):
    std.table.sql(t, 1)
"#
        ),
        "must be `Text`",
    );
}

#[test]
fn tensors_can_be_indexed() {
    assert_clean(
        r#"
fn f(t: Tensor[f32, 4]) -> f32:
    t[0]
"#,
    );
    assert_clean(
        r#"
fn f(t: Tensor[f32, 2, 3]) -> Tensor[f32, 3]:
    t[1]
"#,
    );
    assert_clean(
        r#"
fn f(t: Tensor[f32, 2, 3]) -> f32:
    t[1][2]
"#,
    );
    assert_err(
        r#"
fn f(t: Tensor[f32, 4]) -> i32:
    t[0]
"#,
        "expected `i32`, found `f32`",
    );
}

#[test]
fn std_registry_can_be_browsed() {
    use telvax_hir::stdlib::{ItemKind, children, methods_of};
    let top = children("std");
    assert!(top.contains(&("text".to_string(), ItemKind::Module)));
    assert!(top.contains(&("collect".to_string(), ItemKind::Function)));
    let text = children("std::text");
    assert!(
        text.iter()
            .any(|(n, k)| n == "trim" && *k == ItemKind::Function)
    );
    let http = children("std::http");
    assert!(
        http.contains(&("Status".to_string(), ItemKind::Type))
            || http.contains(&("Status".to_string(), ItemKind::Module))
    );
    assert!(methods_of("PgVectorClient").contains(&"with_vector"));
}

#[test]
fn distributed_map_needs_a_named_function() {
    assert_clean(
        r#"
fn sq(x: Int) -> Int:
    x * x

fn f(v: List[Int]) -> List[Int]:
    std.dist.map(v, sq)
"#,
    );
    assert_clean(
        r#"
fn sq(x: Int) -> Int:
    x * x

fn f(v: List[Int]) -> List[Int]:
    v |> std.dist.map(sq)
"#,
    );
    assert_err(
        r#"
fn f(v: List[Int]) -> List[Int]:
    std.dist.map(v, x => x * 2)
"#,
        "needs the name of a top-level function",
    );
    assert_err(
        r#"
fn sq(x: Int) -> Int:
    x

fn f(v: List[Text]):
    std.dist.map(v, sq)
"#,
        "mismatched",
    );
    assert_clean(
        r#"
fn d(x: i32) -> i32:
    x

fn f(v: List[i32]) -> List[i32]:
    std.iter.map(v, d)
"#,
    );
}

// ---- enums and match -------------------------------------------------------------------------

const SHAPES: &str = r#"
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

fn make() -> Shape:
    Shape.Rect(2.0, 3.0)

fn nothing() -> Shape:
    Shape.Empty
"#;

#[test]
fn enums_and_exhaustive_match_are_clean() {
    assert_clean(SHAPES);
    let (hir, _) = check(SHAPES);
    assert_eq!(hir.enums.len(), 1);
    assert_eq!(hir.enums[0].variants[1].1.len(), 2);
}

#[test]
fn match_must_be_exhaustive() {
    assert_err(
        r#"
enum E:
    A
    B
    C

fn f(e: E) -> i32:
    match e:
        case E.A:
            1
        case E.B:
            2
"#,
        "missing `E.C`",
    );
    assert_err(
        r#"
fn f(n: i32) -> i32:
    match n:
        case 0:
            1
        case 1:
            2
"#,
        "add a `_` arm",
    );
    assert_err(
        r#"
fn f(b: Bool) -> i32:
    match b:
        case True:
            1
"#,
        "non-exhaustive",
    );
    assert_clean(
        r#"
fn f(b: Bool) -> i32:
    match b:
        case True:
            1
        case False:
            0
"#,
    );
    assert_clean(
        r#"
fn f(n: i32) -> i32:
    match n:
        case 0:
            1
        case other:
            other
"#,
    );
    assert_clean(
        r#"
enum E:
    A(Bool)
    B

fn f(e: E) -> i32:
    match e:
        case E.A(True):
            1
        case E.A(False):
            2
        case E.B:
            3
"#,
    );
    assert_err(
        r#"
enum E:
    A(Bool)
    B

fn f(e: E) -> i32:
    match e:
        case E.A(True):
            1
        case E.B:
            3
"#,
        "non-exhaustive",
    );
}

#[test]
fn match_on_results() {
    assert_clean(
        r#"
fn f(r: Result[i32, Text]) -> i32:
    match r:
        case Ok(v):
            v
        case Err(_):
            0
"#,
    );
    assert_err(
        r#"
fn f(r: Result[i32, Text]) -> i32:
    match r:
        case Ok(v):
            v
"#,
        "non-exhaustive",
    );
}

#[test]
fn enum_type_errors() {
    assert_err(
        r#"
enum E:
    A(i32)

fn f() -> E:
    E.A
"#,
        "takes 1 value",
    );
    assert_err(
        r#"
enum E:
    A

fn f() -> E:
    E.B
"#,
        "no variant `B`",
    );
    assert_err(
        r#"
enum E:
    A(i32)

fn f() -> E:
    E.A(True)
"#,
        "mismatched types",
    );
    assert_err(
        r#"
enum E:
    A

enum F:
    B

fn f(e: E) -> i32:
    match e:
        case F.B:
            1
        case E.A:
            2
"#,
        "cannot match",
    );
    assert_err(
        r#"
fn f(n: i32) -> i32:
    match n:
        case 0:
            1
        case _:
            "x"
"#,
        "incompatible types",
    );
    assert_err(
        r#"
fn f(n: i32) -> i32:
    match n:
        case "a":
            1
        case _:
            2
"#,
        "does not match",
    );
}

// ---- friendlier errors -----------------------------------------------------------------------

fn full(src: &str) -> Vec<(String, Vec<String>)> {
    let (ast, perrs) = telvax_parser::parse(src);
    assert!(perrs.is_empty(), "parse errors: {perrs:?}");
    lower(&ast.unwrap())
        .1
        .into_iter()
        .map(|d| (d.message, d.notes))
        .collect()
}

#[test]
fn misspelled_names_get_a_suggestion() {
    let e = full(
        r#"
fn main() -> i32:
    let total = 5
    totl + 1
"#,
    );
    assert!(
        e[0].1.iter().any(|n| n.contains("did you mean `total`")),
        "{e:?}"
    );
    let e = full(
        r#"
fn helper() -> i32:
    1

fn main() -> i32:
    helpr()
"#,
    );
    assert!(
        e[0].1.iter().any(|n| n.contains("did you mean `helper`")),
        "{e:?}"
    );
    let e = full(
        r#"
fn main() -> i32:
    let s: Flot = 1.0
    1
"#,
    );
    assert!(
        e[0].1.iter().any(|n| n.contains("did you mean `Float`")),
        "{e:?}"
    );
    let e = full(
        r#"
type P:
    width: i32

fn f(p: P) -> i32:
    p.widht
"#,
    );
    assert!(
        e[0].1.iter().any(|n| n.contains("did you mean `width`")),
        "{e:?}"
    );
    // Nothing close: no suggestion.
    let e = full(
        r#"
fn main() -> i32:
    zzzzzz
"#,
    );
    assert!(e[0].1.is_empty(), "{e:?}");
}

#[test]
fn unknown_methods_on_builtin_types_are_compile_errors() {
    let e = full(
        r#"
fn f(v: List[i32]) -> u64:
    v.lenn()
"#,
    );
    assert!(
        e[0].0.contains("no method `lenn` on type `List[i32]`"),
        "{e:?}"
    );
    assert!(
        e[0].1.iter().any(|n| n.contains("did you mean `len`")),
        "{e:?}"
    );
    assert_err(
        r#"
fn f(s: Text) -> Text:
    s.shout()
"#,
        "no method `shout` on type `Text`",
    );
    assert_clean(
        r#"
fn f(v: List[i32], s: Text) -> u64:
    if s.is_empty():
        v.len()
    else:
        0
"#,
    );
}

#[test]
fn a_missing_colon_is_reported_where_it_belongs() {
    let src = "fn main() -> i32\n    1\n";
    let (_, errs) = telvax_parser::parse(src);
    let first = &errs[0];
    assert!(first.message.contains("expected `:`"), "{}", first.message);
    // The error points at the end of the line, where the colon is missing.
    assert_eq!(&src[first.span.start..first.span.start], "");
    assert_eq!(first.span.start, "fn main() -> i32".len());
}

#[test]
fn a_bare_assignment_declares_a_new_binding() {
    assert_clean(
        r#"
fn f() -> Int:
    x = 1
    y = x + 2
    y
"#,
    );
    assert_err(
        r#"
fn f() -> Int:
    let x = 1
    x = 2
    x
"#,
        "cannot assign to the immutable variable",
    );
}

// ---- Option and Map ----------------------------------------------------------------------------

#[test]
fn sets_are_typed_with_methods() {
    assert_clean(
        r#"
fn f(xs: List[Text]) -> u64:
    let s: Set[Text] = {}
    for x in xs:
        s.insert(x)
    s.len()
"#,
    );
    assert_clean(
        r#"
fn f() -> u64:
    let s = {1, 2, 3}
    s.insert(4)
    s.len()
"#,
    );
    assert_err(
        r#"
fn f(s: Set[Float]) -> Bool:
    s.contains(1.5)
"#,
        "must be a Text, an Int, a Bool",
    );
    assert_err(
        r#"
fn f(s: Set[Int]) -> Bool:
    s.contains("one")
"#,
        "must be an element of the Set",
    );
}

#[test]
fn option_and_map_are_typed() {
    assert_clean(
        r#"
fn f(o: i32?) -> i32:
    match o:
        case Some(n):
            n
        case None:
            0
"#,
    );
    assert_clean(
        r#"
fn f() -> i32?:
    Some(3)

fn g() -> Text?:
    None
"#,
    );
    assert_clean(
        r#"
fn f(v: List[Int]) -> Int:
    v.first().unwrap_or(0)
"#,
    );
    assert_clean(
        r#"
fn f() -> Map[Text, Int]:
    let m: Map[Text, Int] = std.map.new()
    m.insert("a", 1)
    m
"#,
    );
    assert_clean(
        r#"
fn f(m: Map[Int, Text], k: Int) -> Text:
    match m.get(k):
        case Some(s):
            s
        case None:
            ""
"#,
    );
}

#[test]
fn option_and_map_mistakes_are_reported() {
    assert_err(
        r#"
fn f(o: i32?) -> i32:
    match o:
        case Some(n):
            n
"#,
        "missing `None`",
    );
    assert_err(
        r#"
fn f(o: i32?) -> i32:
    match o:
        case None:
            0
"#,
        "missing `Some`",
    );
    assert_err(
        r#"
fn f() -> i32?:
    Some("x")
"#,
        "mismatched types",
    );
    assert_err(
        r#"
fn f(m: Map[Float, Int]) -> u64:
    m.len()
"#,
        "keys must be",
    );
    assert_err(
        r#"
fn f(m: Map[Text, Int]) -> Int:
    m.insert(1, 2)
    0
"#,
        "mismatched types",
    );
    assert_err(
        r#"
fn f(o: i32?) -> i32:
    o.unwarp()
"#,
        "no method `unwarp`",
    );
    assert_err(
        r#"
fn f() -> Map[Text, Int]:
    std.map.new(1)
"#,
        "expected 0 argument",
    );
    assert_err(
        r#"
fn f(n: i32) -> i32:
    match n:
        case Some(x):
            x
        case _:
            0
"#,
        "need an `Option`",
    );
}

#[test]
fn closures_cannot_assign_to_captured_variables() {
    assert_err(
        r#"
fn f() -> Int:
    var n = 0
    fn inc(d: Int):
        n += d
    inc(1)
    n
"#,
        "cannot assign to `n` from inside a closure",
    );
    // A closure's own variables and shared containers are fine.
    assert_clean(
        r#"
fn f() -> Int:
    fn inc(d: Int):
        var t = 0
        t += d
        t
    inc(1)
"#,
    );
    assert_clean(
        r#"
fn f(v: List[Int]) -> Int:
    fn set(x: Int):
        v[0] = x
    set(3)
    v[0]
"#,
    );
}

// ---- friendlier syntax -------------------------------------------------------------------------

#[test]
fn prelude_names_work_without_std() {
    assert_clean(
        r#"
fn main():
    print("hi")
    std.io.print("a")
"#,
    );
    // A function or variable of the same name wins over the prelude.
    assert_clean(
        r#"
fn print(s: Text) -> i32:
    1

fn main() -> i32:
    print("x")
"#,
    );
    assert_clean(
        r#"
type R:
    a: Int

fn f() -> Table[R]:
    let t: Table[R] = read_csv("x.csv")
    t
"#,
    );
}

#[test]
fn tensor_methods_and_operators_are_checked() {
    assert_clean(
        r#"
fn f(x: Tensor[f32, 2, 3], w: Tensor[f32, 3, 4]) -> Tensor[f32, 2, 4]:
    x.matmul(w).relu().softmax()
"#,
    );
    assert_clean(
        r#"
fn f(a: Tensor[f32, 4], b: Tensor[f32, 4]) -> Tensor[f32, 4]:
    a * 2.0 + b - a / b
"#,
    );
    assert_clean(
        r#"
fn f(a: Tensor[f32, 4]) -> f32:
    a.sum()
"#,
    );
    // The shape rules are the ones of the function forms.
    assert_err(
        r#"
fn f(a: Tensor[f32, 4], b: Tensor[f32, 5]) -> Tensor[f32, 4]:
    a + b
"#,
        "shape",
    );
    assert_err(
        r#"
fn f(x: Tensor[f32, 2, 3], w: Tensor[f32, 4, 2]) -> Tensor[f32, 2, 2]:
    x.matmul(w)
"#,
        "inner dimensions",
    );
    let e = full(
        r#"
fn f(a: Tensor[f32, 4]) -> Tensor[f32, 4]:
    a + 1.0
"#,
    );
    assert!(e[0].0.contains("cannot apply this operator"), "{e:?}");
    assert!(e[0].1.iter().any(|n| n.contains("two tensors")), "{e:?}");
    let e = full(
        r#"
fn f(a: Tensor[f32, 4]) -> Tensor[f32, 4]:
    a / 2.0
"#,
    );
    assert!(e[0].1.iter().any(|n| n.contains("reciprocal")), "{e:?}");
}

#[test]
fn inline_row_types_replace_throwaway_structs() {
    let src = r#"
type Sale:
    id: Int
    units: Int

fn f(t: Table[Sale]) -> Table[{units: Int}]:
    t.sql("SELECT units FROM t")

fn g(t: Table[{units: Int}]) -> u64:
    t.len()

fn h(t: Table[Sale]) -> u64:
    g(f(t))
"#;
    assert_clean(src);
    let (hir, _) = check(src);
    // Both mentions of the same columns are one struct.
    assert_eq!(
        hir.structs
            .iter()
            .filter(|s| s.name.starts_with('{'))
            .count(),
        1
    );
    assert_err(
        r#"
fn f(t: Table[{a: Int, a: Int}]):
    pass
"#,
        "declared twice",
    );
    assert_err(
        r#"
fn f(t: Table[{a: List[Int]}]):
    pass
"#,
        "column",
    );
    assert_err(
        r#"
fn f(t: Table[{}]):
    pass
"#,
        "at least one column",
    );
    assert_err(
        r#"
type Sale:
    id: Int

fn f(t: Table[Sale]) -> Table[{id: Text}]:
    t.sql("SELECT id FROM t")

fn g(t: Table[Sale]) -> Table[Sale]:
    f(t)
"#,
        "mismatched types",
    );
}

#[test]
fn question_mark_is_checked_against_the_function_result() {
    assert_clean(
        r#"
fn f(r: Result[i32, Text]) -> Result[i32, Text]:
    let x = r?
    Ok(x + 1)
"#,
    );
    assert_clean(
        r#"
fn f(o: i32?) -> i32?:
    let x = o?
    Some(x + 1)
"#,
    );
    assert_err(
        r#"
fn f(r: Result[i32, Text]) -> i32:
    r?
"#,
        "can only be used in a function that returns `Result`",
    );
    assert_err(
        r#"
fn f(r: Result[i32, Int]) -> Result[i32, Text]:
    let x = r?
    Ok(x)
"#,
        "cannot turn the error",
    );
    assert_err(
        r#"
fn f(o: i32?) -> Result[i32, Text]:
    let x = o?
    Ok(x)
"#,
        "returns `Option`",
    );
    assert_err(
        r#"
fn f(n: i32) -> Result[i32, Text]:
    let x = n?
    Ok(x)
"#,
        "needs a `Result` or an `Option`",
    );
}

#[test]
fn tuples_are_typed() {
    assert_clean(
        r#"
fn f() -> (Int, Text):
    (1, "a")

fn g() -> Int:
    let n, _ = f()
    n + f().0
"#,
    );
    assert_clean(
        r#"
fn f(p: (Bool, Int)) -> Int:
    match p:
        case (True, n):
            n
        case (False, _):
            0
"#,
    );
    assert_clean(
        r#"
fn f(v: List[(Int, Int)]) -> Int:
    var t = 0
    for a, b in v:
        t += a * b
    t
"#,
    );
    assert_err(
        r#"
fn f(p: (Int, Text)) -> Int:
    p.2
"#,
        "has no part `2`",
    );
    assert_err(
        r#"
fn f() -> (Int, Text):
    (1, 2)
"#,
        "mismatched types",
    );
    assert_err(
        r#"
fn f(p: (Bool, Int)) -> Int:
    match p:
        case (True, n):
            n
"#,
        "non-exhaustive",
    );
    assert_err(
        r#"
fn f(p: (Int, Int)) -> Int:
    let a, b = p
    a + c
"#,
        "cannot find `c`",
    );
}

#[test]
fn iterator_methods_are_typed() {
    assert_clean(
        r#"
fn f(v: List[Int]) -> List[Text]:
    v.map(x => f"{x}").filter(s => s.len() > 0)
"#,
    );
    assert_clean(
        r#"
fn f(v: List[Int]) -> Int:
    v.fold(0, (acc, x) => acc + x)
"#,
    );
    assert_clean(
        r#"
fn f(v: List[Int]) -> List[(Int, Int)]:
    v.enumerate()
"#,
    );
    assert_clean(
        r#"
fn f(v: List[Int]) -> Int?:
    v.max()
"#,
    );
    assert_err(
        r#"
fn f(v: List[Text]) -> Int:
    v.sum()
"#,
        "needs a vector of numbers",
    );
    assert_err(
        r#"
fn f(v: List[Int]) -> Bool:
    v.any(x => x + 1)
"#,
        "Bool",
    );
}

#[test]
fn impl_blocks_are_checked() {
    let src = r#"
type P:
    x: Int

    fn get(self) -> Int:
        self.x

    fn make(x: Int) -> P:
        P(x: x)

    fn add(self, n: Int) -> P:
        Self(x: self.x + n)

fn f() -> Int:
    P.make(1).add(2).get()
"#;
    assert_clean(src);
    let (hir, _) = check(src);
    assert!(
        hir.fns.iter().any(|f| f.name == "P::get"),
        "methods are functions named Type::name"
    );
    assert_err(
        r#"
type P:
    x: Int

    fn get(self) -> Int:
        self.y
"#,
        "no field `y`",
    );
    assert_err(
        r#"
extend Nothing:
    fn f():
        pass
"#,
        "cannot find the type or enum `Nothing`",
    );
    assert_err(
        r#"
type P:
    x: Int

    fn make() -> P:
        P(x: 1)

fn f(p: P) -> P:
    p.make()
"#,
        "has no `self` parameter",
    );
    assert_err(
        r#"
type P:
    x: Int

    fn get(self) -> Int:
        self.x

fn f(p: P) -> Int:
    p.get(1)
"#,
        "expected 0 argument",
    );
    assert_err(
        r#"
fn f() -> Self:
    1
"#,
        "only be used inside a `type`",
    );
    assert_err(
        r#"
type P:
    x: Int

    fn a(self):
        pass

    fn a(self):
        pass
"#,
        "defined twice",
    );
}

#[test]
fn traits_are_checked() {
    let base = r#"
trait Shape:
    fn area(self) -> Float: ...

    fn name(self) -> Text:
        "shape"

type Sq:
    s: Float
"#;
    assert_clean(&format!(
        r#"
{base}
extend Sq(Shape):
    fn area(self) -> Float:
        self.s

fn total(v: List[Shape]) -> Float:
    v.map(x => x.area()).sum()

fn make() -> List[Shape]:
    [Sq(s: 1.0)]
"#
    ));
    assert_err(
        &format!(
            r#"
{base}
extend Sq(Shape):
    fn name(self) -> Text:
        "sq"
"#
        ),
        "is missing the method `area`",
    );
    assert_err(
        &format!(
            r#"
{base}
extend Sq(Shape):
    fn area(self) -> Int:
        1
"#
        ),
        "has the signature",
    );
    assert_err(
        &format!(
            r#"
{base}
extend Sq(Shape):
    fn area(self) -> Float:
        1.0

    fn extra(self):
        pass
"#
        ),
        "is not a method of the trait `Shape`",
    );
    assert_err(
        r#"
type S(Missing):
    fn f(self):
        pass
"#,
        "cannot find the trait `Missing`",
    );
    assert_err(
        &format!(
            r#"
{base}
type Other:
    x: Int

fn f() -> Shape:
    Other(x: 1)
"#
        ),
        "mismatched types",
    );
    assert_err(
        &format!(
            r#"
{base}
extend Sq(Shape):
    fn area(self) -> Float:
        1.0

fn f(s: Shape) -> Float:
    s.volume()
"#
        ),
        "has no method `volume`",
    );
    assert_err("fn f() -> i32: ...\n", "needs a body");
}

#[test]
fn generics_are_checked_and_instantiated() {
    let base = r#"
trait Named:
    fn name(self) -> Text: ...

type Dog(Named):
    n: Text

    fn name(self) -> Text:
        self.n

fn id[T](x: T) -> T:
    x

fn greet[T: Named](x: T) -> Text:
    x.name()

type Boxed[T]:
    v: T

enum Maybe[T]:
    Nothing
    Just(T)
"#;
    assert_clean(&format!(
        r#"
{base}
fn a() -> Text:
    greet(Dog(n: "r"))

fn b() -> Text:
    let m: Maybe[Text] = Maybe.Just(id("x"))
    match m:
        case Maybe.Just(s):
            s
        case Maybe.Nothing:
            ""

fn c() -> Boxed[Text]:
    Boxed(v: "s")
"#
    ));
    assert_err(
        &format!(
            r#"
{base}
fn a() -> i32:
    greet(3)
"#
        ),
        "does not implement `Named`",
    );
    assert_err(
        &format!(
            r#"
{base}
fn a() -> i32:
    let f = id
    0
"#
        ),
        "has to be called",
    );
    assert_err(
        &format!(
            r#"
{base}
fn a() -> i32:
    let m = Maybe.Nothing
    0
"#
        ),
        "cannot infer the type parameter `T`",
    );
    assert_err(
        &format!(
            r#"
{base}
fn a(b: Boxed[i32, i32]) -> i32:
    0
"#
        ),
        "takes 1 type argument",
    );
}

#[test]
fn lowercase_constants_get_a_hint() {
    let e = {
        let (ast, _) = telvax_parser::parse(
            r#"
fn f() -> Bool:
    true
"#,
        );
        let (_, diags) = lower(&ast.unwrap());
        diags
    };
    assert!(
        e.iter()
            .any(|d| d.notes.iter().any(|n| n.contains("did you mean `True`"))),
        "{e:?}"
    );
}

#[test]
fn let_is_fixed_and_var_can_change() {
    assert_clean(
        r#"
fn f() -> i32:
    var x = 1
    x = x + 1
    x += 2
    x
"#,
    );
    assert_err(
        r#"
fn f():
    let x = 1
    x = 2
"#,
        "cannot assign to the immutable variable `x`",
    );
    // A plain assignment declares a new binding; `let` still fixes it.
    assert_clean(
        r#"
fn f():
    y = 2
"#,
    );
}

#[test]
fn named_arguments_and_defaults_are_checked() {
    let decls = r#"
type Query:
    text: Text
    top_k: i32 = 5

fn search(q: Query, limit: i32 = 10, rerank: Bool = False) -> i32:
    limit

type Box:
    n: i32

    fn scaled(self, by: i32 = 2, add: i32 = 0) -> i32:
        self.n * by + add
"#;
    assert_clean(&format!(
        "{decls}\nfn main() -> i32:\n    let q = Query(text: \"x\")\n    let b = Box(n: 1)\n    \
         search(q) + search(q, rerank: True) + search(rerank: True, q: q, limit: 3) + b.scaled() \
         + b.scaled(add: 1) + b.scaled(3)\n"
    ));
    for (call, needle) in [
        ("search(q, speed: 1)", "no parameter `speed`"),
        ("search(q, limit: 1, limit: 2)", "`limit` is given twice"),
        ("search(limit: 1)", "missing the argument `q`"),
        ("search(q, limit: \"3\")", "expected `i32`"),
    ] {
        assert_err(
            &format!("{decls}\nfn main() -> i32:\n    let q = Query(text: \"x\")\n    {call}\n"),
            needle,
        );
    }
    // A missing field without a default is still an error.
    assert_err(
        &format!("{decls}\nfn main():\n    let q = Query(top_k: 1)\n"),
        "text",
    );
}

#[test]
fn names_on_calls_the_program_does_not_define_are_labels() {
    assert_clean(
        r#"
fn main() -> Text:
    std.text.truncate("hello", n: 2)
"#,
    );
}

#[test]
fn optional_types_and_inline_tensor_shapes() {
    assert_clean(
        r#"
fn f(o: i32?) -> i32:
    match o:
        case Some(n):
            n
        case None:
            0

fn g(x: Tensor[f32, 2, 3], w: Tensor[f32, 3, 4]) -> Tensor[f32, 2, 4]:
    x.matmul(w)
"#,
    );
    assert_err(
        r#"
fn g(x: Tensor[f32, 2, 3], w: Tensor[f32, 4, 4]) -> Tensor[f32, 2, 4]:
    x.matmul(w)
"#,
        "inner dimensions 3 and 4 do not match",
    );
    // The spellings other languages use are corrected.
    let e = errors("fn f(x: int):\n    pass\n");
    assert!(
        e.iter().any(|m| m.contains("cannot find type `int`")),
        "{e:?}"
    );
}

#[test]
fn generic_call_takes_the_expected_type_for_literals() {
    assert_clean(
        r#"
fn id[T](x: T) -> T:
    x

fn first[T](xs: List[T]) -> T?:
    xs.first()

fn f() -> Int:
    let a: Int = id(7)
    let b: Int? = first([1, 2])
    let c: Float = id(2.5)
    a
"#,
    );
    assert_err(
        r#"
fn id[T](x: T) -> T:
    x

fn f():
    let a: Text = id(7)
"#,
        "mismatched types",
    );
}

#[test]
fn one_mistake_is_reported_once() {
    let count = |src: &str| errors(src).len();
    assert_eq!(
        count("fn f(x: Int?) -> Int:\n    x + 1\n"),
        1,
        "operand mismatch returned"
    );
    assert_eq!(
        count("fn k(a: i32, b: i64) -> i64:\n    a + b\n"),
        1,
        "operand sizes"
    );
    assert_eq!(
        count("fn h() -> Result[Int, Text]:\n    Err(3)\n"),
        1,
        "wrong error type in Err"
    );
    assert_eq!(
        count("fn h() -> Result[Int, Text]:\n    Ok(\"a\")\n"),
        1,
        "wrong value type in Ok"
    );
}

#[test]
fn a_function_without_arrow_returns_its_final_expression() {
    assert_clean(
        r#"
fn dbl(x: Int):
    x * 2

fn quad(x: Int):
    dbl(dbl(x))

fn name(n: Int):
    if n > 0:
        "pos"
    else:
        "neg"

fn early(n: Int):
    if n > 100:
        return 100
    n

fn fact(n: Int):
    if n <= 1:
        1
    else:
        n * fact(n - 1)

fn pair(a: Int):
    (a, "x")

fn show(x: Int):
    print(f"{x}")

fn main() -> i32:
    let a: Int = quad(2)
    let s: Text = name(3)
    let e: Int = early(5)
    let f: Int = fact(4)
    let q: Int = pair(1).0
    show(a)
    0
"#,
    );
    let (hir, _) = check("fn dbl(x: Int):\n    x * 2\n");
    assert_eq!(hir.fns[0].ret, Ty::Prim(telvax_hir::Prim::I64));
    assert_err(
        "fn dbl(x: Int):\n    x * 2\n\nfn f():\n    let t: Text = dbl(1)\n",
        "expected `Text`, found `Int`",
    );
}

#[test]
fn main_and_tests_keep_returning_nothing() {
    let (hir, errs) = check(
        r#"
fn main():
    1 + 1

fn test_it():
    1 + 1

type P:
    x: Int

    fn get(self):
        self.x
"#,
    );
    assert!(errs.is_empty(), "{errs:?}");
    let ret = |name: &str| hir.fns.iter().find(|f| f.name == name).unwrap().ret.clone();
    assert_eq!(ret("main"), Ty::Unit);
    assert_eq!(ret("test_it"), Ty::Unit);
    // A method has its type inferred like any other function.
    assert_eq!(ret("P::get"), Ty::Prim(telvax_hir::Prim::I64));
}

#[test]
fn a_generic_call_waits_for_the_use_of_its_literals() {
    assert_clean(
        r#"
fn id[T](x: T) -> T:
    x

fn twice[T](x: T) -> (T, T):
    (x, x)

fn main() -> i32:
    let a = id(3)
    let n: Int = a
    let b = id(2.5)
    let f: f32 = b
    let t = twice(1)
    let u: (i64, i64) = t
    let free = id(7)
    let s = id("x")
    0
"#,
    );
    // Without a use, the literal still gets its default.
    let (hir, errs) = check("fn id[T](x: T) -> T:\n    x\n\nfn f():\n    let a = id(3)\n");
    assert!(errs.is_empty(), "{errs:?}");
    assert!(hir.fns.iter().any(|f| f.name == "id<i32>"));
    assert!(!hir.fns.iter().any(|f| f.name == "id<Int>"));
    // Different uses make different instances.
    let (hir, errs) = check(
        "fn id[T](x: T) -> T:\n    x\n\nfn f():\n    let a: Int = id(3)\n    let b: u8 = id(3)\n",
    );
    assert!(errs.is_empty(), "{errs:?}");
    assert!(hir.fns.iter().any(|f| f.name == "id<Int>"));
    assert!(hir.fns.iter().any(|f| f.name == "id<u8>"));
    // The trait bound is still checked once the type is known.
    assert_err(
        r#"
trait Shape:
    fn area(self) -> Float: ...

fn big[T: Shape](a: T) -> T:
    a

fn f():
    let a = big(3)
"#,
        "Shape",
    );
}

#[test]
fn option_and_result_methods_are_checked() {
    assert_clean(
        r#"
fn parse(s: Text) -> Result[Int, Text]:
    Ok(1)

fn f() -> Int:
    let a: Result[Int, Int] = parse("1").map_err(e => 0)
    let b: Int? = parse("1").ok()
    let c: Text? = parse("1").err()
    let d: Result[Int, Text] = parse("1").map(n => n + 1).and_then(n => parse("2"))
    let e: Int? = Some(1).map(n => n + 1).filter(n => n > 1)
    let g: Result[Int, Text] = Some(1).ok_or("none")
    let h: Int = Some(1).unwrap_or_else(() => 0)
    parse("1").unwrap_or_else(e => 0)
"#,
    );
    assert_err(
        "fn p() -> Result[Int, Text]:\n    Ok(1)\n\nfn f():\n    p().nothing()\n",
        "no method `nothing` on type `Result[Int, Text]`",
    );
    assert_err(
        "fn p() -> Result[Int, Text]:\n    Ok(1)\n\nfn f():\n    let x: Text = p().unwrap()\n",
        "expected `Text`, found `Int`",
    );
    assert_err(
        "fn p() -> Result[Int, Text]:\n    Ok(1)\n\nfn f():\n    p().and_then(n => Some(n))\n",
        "must return a `Result`",
    );
    assert_err(
        "fn p() -> Result[Int, Text]:\n    Ok(1)\n\nfn f():\n    p().and_then(n => Err(3))\n",
        "map_err",
    );
    assert_err(
        "fn f():\n    let o = Some(1)\n    o.and_then(n => n + 1)\n",
        "must return an `Option`",
    );
}

#[test]
fn built_in_bounds_limit_what_a_type_parameter_accepts() {
    assert_clean(
        r#"
fn add[T: Num](a: T, b: T) -> T:
    a + b

fn largest[T: Ord](xs: List[T]) -> T:
    var best = xs[0]
    for x in xs:
        if x > best:
            best = x
    best

fn same[T: Eq](a: T, b: T) -> Bool:
    a == b

fn clamp[T: (Num, Ord)](x: T, lo: T) -> T:
    if x > lo:
        x + lo
    else:
        lo

type P:
    x: Int

fn main() -> i32:
    let a = add(1, 2)
    let b = add(1.5, 2.0)
    let c = largest(["a", "b"])
    let d = same(P(x: 1), P(x: 1))
    let e: f32 = clamp(1.0, 2.0)
    0
"#,
    );
    let one = |call: &str| {
        errors(&format!(
            "fn add[T: Num](a: T) -> T:\n    a\n\nfn big[T: Ord](a: T) -> T:\n    a\n\ntype P:\n    x: Int\n\nfn f():\n    {call}\n"
        ))
    };
    let e = one("add(\"a\")");
    assert_eq!(e.len(), 1, "{e:?}");
    assert!(e[0].contains("`Text` does not implement `Num`"), "{e:?}");
    // The body is not checked for a type that fails the bound, so the mistake shows once.
    let e = one("big(P(x: 1))");
    assert_eq!(e.len(), 1, "{e:?}");
    assert!(e[0].contains("`P` does not implement `Ord`"), "{e:?}");
    let e = errors("fn f[T: Nom](a: T) -> T:\n    a\n\nfn g():\n    f(1)\n");
    assert!(
        e.iter().any(|m| m.contains("cannot find the trait `Nom`")),
        "{e:?}"
    );
    // A trait of the program with the same name as a built-in bound wins.
    assert_clean(
        r#"
trait Num:
    fn value(self) -> Int: ...

type A(Num):
    v: Int

    fn value(self) -> Int:
        self.v

fn get[T: Num](x: T) -> Int:
    x.value()

fn f() -> Int:
    get(A(v: 1))
"#,
    );
}

#[test]
fn functions_are_values_with_a_written_type() {
    assert_clean(
        r#"
type Handler:
    run: (Int) -> Int

fn apply(f: (Int) -> Int, x: Int) -> Int:
    f(x)

fn each(xs: List[Int], f: (Int) -> ()):
    for x in xs:
        f(x)

fn twice(x: Int) -> Int:
    x * 2

fn adder(n: Int) -> (Int) -> Int:
    x => x + n

fn thunk(n: Int) -> () -> Int:
    () => n

fn show(x: Int):
    print(f"{x}")

fn map2[T, U](xs: List[T], f: (T) -> U) -> List[U]:
    xs.map(f)

fn main() -> i32:
    let a = apply(twice, 1) + apply(x => x + 1, 1) + adder(2)(3) + thunk(4)()
    let h = Handler(run: twice)
    let b: Int = h.run(5)
    let g: (Int, Int) -> Int = (x: Int, y) => x + y
    each([1], show)
    let c: List[Text] = map2([1], x => f"{x}")
    0
"#,
    );
    for (src, needle) in [
        (
            "fn a(f: (Int) -> Int):\n    pass\n\nfn two(x: Int, y: Int) -> Int:\n    x\n\nfn b():\n    a(two)\n",
            "expected `(Int) -> Int`, found `(Int, Int) -> Int`",
        ),
        (
            "fn a(f: (Int) -> Int):\n    pass\n\nfn b():\n    a(x => \"s\")\n",
            "expected `(Int) -> Int`, found `(Int) -> Text`",
        ),
        (
            "fn a(f: (Int) -> Int):\n    pass\n\nfn b():\n    a(5)\n",
            "expected `(Int) -> Int`",
        ),
        (
            "fn b():\n    let f = (x: Int) => x\n    f(\"s\")\n",
            "expected `Int`, found `Text`",
        ),
    ] {
        assert_err(src, needle);
    }
}

#[test]
fn a_generic_function_can_be_called_with_its_types_written() {
    assert_clean(
        r#"
fn id[T](x: T) -> T:
    x

fn empty[T]() -> List[T]:
    let xs: List[T] = []
    xs

fn pair[A, B](a: A, b: B) -> (A, B):
    (a, b)

fn largest[T: Ord](xs: List[T]) -> T:
    xs[0]

fn f() -> Int:
    let a: Int = id[Int](3)
    let b: f32 = id[f32](2.5)
    let c: List[Text] = empty[Text]()
    let d: (Int, Text) = pair[Int, Text](1, "a")
    let e: Float = largest[Float]([1.5])
    let g: List[Int] = id[List[Int]]([1])
    let xs = [1, 2]
    let k = 0
    xs[k]
"#,
    );
    let base = "fn id[T](x: T) -> T:\n    x\n\nfn pair[A, B](a: A, b: B) -> (A, B):\n    (a, b)\n\nfn f():\n";
    assert_err(
        &format!("{base}    id[Int](\"x\")\n"),
        "expected `Int`, found `Text`",
    );
    assert_err(
        &format!("{base}    pair[Int](1, 2)\n"),
        "`pair` takes 2 type argument(s), found 1",
    );
    assert_err(
        &format!("{base}    id[Nope](1)\n"),
        "cannot find type `Nope`",
    );
    assert_err(
        "fn empty[T]() -> List[T]:\n    let xs: List[T] = []\n    xs\n\nfn f():\n    empty()\n",
        "`empty[Type](..)`",
    );
}

#[test]
fn methods_can_have_type_parameters_of_their_own() {
    assert_clean(
        r#"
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

    fn twice[N: Num](self, k: N) -> N:
        k + k

type Plain:
    n: Int

    fn pair[U](self, other: U) -> (Int, U):
        (self.n, other)

enum Maybe[T]:
    Just(T)
    Nothing

extend Maybe[T]:
    fn or_default[D](self, d: D, f: (T) -> D) -> D:
        match self:
            case Maybe.Just(v):
                f(v)
            case Maybe.Nothing:
                d

fn main() -> i32:
    let s: Stack[Int] = Stack(items: [1, 2, 3])
    let t: Stack[Text] = s.map(x => x * 2).map(x => f"<{x}>")
    let total: Int = s.fold(0, (a, x) => a + x)
    let words: Text = s.fold("", (a, x) => a + f"{x}")
    let f: Float = s.twice(2.5)
    let p: (Int, Text) = Plain(n: 1).pair("a")
    let m: Maybe[Int] = Maybe.Just(4)
    let r: Text = m.or_default("none", x => f"v{x}")
    0
"#,
    );
    let base = "type Stack[T]:\n    items: List[T]\n\n    fn map[U](self, f: (T) -> U) -> Stack[U]:\n        Stack(items: [])\n\n    fn twice[N: Num](self, k: N) -> N:\n        k\n\nfn f():\n    let s = Stack(items: [1])\n";
    assert_err(&format!("{base}    s.map(1)\n"), "expected `(i32) -> U`");
    assert_err(
        &format!("{base}    s.map()\n"),
        "expected 1 argument(s), found 0",
    );
    assert_err(
        &format!("{base}    s.twice(\"x\")\n"),
        "`Text` does not implement `Num`",
    );
    assert_err(
        "trait T:\n    fn go(self) -> Int: ...\n\ntype A(T):\n    x: Int\n\n    fn go[U](self) -> Int:\n        1\n",
        "cannot have type parameters of its own",
    );
}

#[test]
fn methods_and_trait_implementations_can_leave_out_the_arrow() {
    assert_clean(
        r#"
trait Shape:
    fn area(self) -> Float: ...
    fn name(self) -> Text: ...

type Sq(Shape):
    s: Float

    fn area(self):
        self.s * self.s

    fn name(self):
        "sq"

type P:
    n: Int

    fn double(self):
        self.n * 2

    fn quad(self):
        self.double() * 2

    fn make(k: Int):
        P(n: k)

extend P:
    fn triple(self):
        self.n * 3

let g = twice(2)

fn twice(x: Int):
    x * 2

fn main() -> i32:
    let a: Float = Sq(s: 2.0).area()
    let b: Text = Sq(s: 1.0).name()
    let c: Int = P(n: 1).quad() + P(n: 1).triple()
    let d: P = P.make(3)
    let e: Int = g
    0
"#,
    );
    // The body is held to what the trait declares.
    assert_err(
        "trait Shape:\n    fn area(self) -> Float: ...\n\ntype Q(Shape):\n    r: Float\n\n    fn area(self):\n        \"text\"\n",
        "expected `Float`, found `Text`",
    );
    // A method that leaves its type undecided stays without one.
    let (hir, errs) = check("type P:\n    n: Int\n\n    fn show(self):\n        print(\"x\")\n");
    assert!(errs.is_empty(), "{errs:?}");
    assert!(hir.fns.iter().all(|f| f.ret == Ty::Unit));
}

#[test]
fn short_forms_are_checked() {
    // Slices, indexing a text, and the maps' index and literal.
    assert_clean(
        r#"
fn f(xs: List[Int], s: Text) -> Text:
    let a: List[Int] = xs[1:]
    let b: Text = s[:2]
    let c: Text = s[0]
    c + b
"#,
    );
    assert_clean(
        r#"
fn f() -> Int:
    var m = {"a": 1}
    m["b"] = 2
    for k in m:
        let s: Text = k
        m[s] = 0
    m["a"]
"#,
    );
    assert_err(
        "fn f():\n    let m = {\"a\": 1}\n    let v = m[1]\n",
        "this `Map` has `Text` keys",
    );
    assert_err(
        "fn f():\n    var m = {\"a\": 1}\n    m[\"a\"] = \"x\"\n",
        "mismatched types",
    );
    assert_err(
        "fn f():\n    let v = {\"a\": 1, \"b\": \"x\"}\n",
        "mismatched types",
    );
    assert_err(
        "fn f():\n    let v = {[1]: 2}\n",
        "a `Map` key must be a `Text`, an integer, a `Bool`, an enum, a tuple or a struct",
    );
    assert_err(
        "fn f():\n    let v = {1.5: 2}\n",
        "a `Map` key must be a `Text`, an integer, a `Bool`, an enum, a tuple or a struct",
    );
    // Slices, comprehensions and `??` need a value that has them.
    assert_err(
        "fn f(n: i32):\n    let v = n[1:2]\n",
        "no method `slice` on type `i32`",
    );
    assert_err("fn f():\n    let v = [x for x in 5]\n", "no method `map`");
    assert_err(
        "fn f():\n    let v = 5 ?? 3\n",
        "no method `unwrap_or_else`",
    );
}

#[test]
fn operators_on_texts_lists_and_numbers() {
    assert_clean(
        r#"
fn f(s: Text, xs: List[Int], x: f32) -> f32:
    let a: Text = s * 3
    let b: List[Int] = xs + [1]
    let c: Int = 7 // 2
    let d: f32 = x ** 2
    let e: f32 = max(x, 1)
    let g: Int = int(x) + abs(-2)
    let h: Float = float(g)
    d + e
"#,
    );
    assert_err(
        "fn f(s: Text):\n    let v = s * s\n",
        "cannot apply arithmetic to `Text`",
    );
    assert_err(
        "fn f(xs: List[Int]):\n    let v = xs + [\"a\"]\n",
        "mismatched types",
    );
    assert_err(
        "fn f():\n    let v = 2 ** \"a\"\n",
        "argument 2 must be a number",
    );
    assert_err(
        "fn f():\n    let v = abs(\"a\")\n",
        "argument 1 must be a number",
    );
    assert_err(
        "fn f():\n    let v = 1 < 2 < \"a\"\n",
        "mismatched operand types",
    );
    assert_err(
        "fn f():\n    let o: Int? = None\n    let v: Text = o ?? 7\n",
        "mismatched types",
    );
    // `"a" in "abc"` and chains over texts keep working.
    assert_clean("fn f(s: Text) -> Bool:\n    \"a\" < s < \"c\" and \"b\" in s\n");
}

const PATTERN_TYPES: &str = "type P:\n    x: Int\n    y: Int\n\nenum S:\n    A\n    B(Int)\n\n";

fn with_types(body: &str) -> String {
    format!("{PATTERN_TYPES}{body}")
}

#[test]
fn guards_and_alternatives_in_cases() {
    assert_clean(&with_types(
        "fn f(n: Int, s: S) -> Int:\n    match n:\n        case 0 | 1:\n            0\n        \
         case -5:\n            1\n        case m if m > 9:\n            2\n        case _:\n            3\n",
    ));
    assert_clean(&with_types(
        "fn f(s: S) -> Int:\n    match s:\n        case S.A | S.B(_):\n            0\n",
    ));
    assert_clean(&with_types(
        "fn f(s: S) -> Int:\n    match s:\n        case S.B(1 | 2):\n            0\n        \
         case S.B(_) | S.A:\n            1\n",
    ));
    // An arm with a guard may not be taken, so the others have to cover everything.
    assert_err(
        &with_types(
            "fn f(n: Int) -> Int:\n    match n:\n        case m if m > 1:\n            0\n",
        ),
        "an arm with `if` may not be taken, so add a `_` arm",
    );
    assert_err(
        &with_types(
            "fn f(s: S) -> Int:\n    match s:\n        case S.A:\n            0\n        \
             case S.B(n) if n > 0:\n            1\n",
        ),
        "non-exhaustive `match`",
    );
    assert_err(
        &with_types(
            "fn f(n: Int) -> Int:\n    match n:\n        case m if m:\n            0\n        case _:\n            1\n",
        ),
        "mismatched types: expected `Bool`",
    );
    assert_err(
        &with_types(
            "fn f(s: S) -> Int:\n    match s:\n        case S.B(a) | S.A:\n            0\n",
        ),
        "the alternatives of `|` cannot bind names",
    );
    assert_err(
        &with_types(
            "fn f(s: Text) -> Int:\n    match s:\n        case -1:\n            0\n        case _:\n            1\n",
        ),
        "this pattern does not match a value of type `Text`",
    );
}

#[test]
fn list_patterns() {
    assert_clean(&with_types(
        "fn f(xs: List[Int]) -> Int:\n    match xs:\n        case []:\n            0\n        \
         case [a, *rest]:\n            a + rest[0]\n",
    ));
    assert_clean(&with_types(
        "fn f(xs: List[Int]) -> Int:\n    match xs:\n        case [*_, last]:\n            last\n        \
         case []:\n            0\n",
    ));
    assert_clean(&with_types(
        "fn f(xs: List[Int]) -> Int:\n    match xs:\n        case [1, 2]:\n            0\n        \
         case [_, *_]:\n            1\n        case []:\n            2\n",
    ));
    // `*rest` is a list of the items in between.
    assert_clean(&with_types(
        "fn f(xs: List[Int]) -> List[Int]:\n    match xs:\n        case [_, *rest]:\n            rest\n        \
         case _:\n            xs\n",
    ));
    assert_err(
        &with_types(
            "fn f(xs: List[Int]) -> Int:\n    match xs:\n        case []:\n            0\n        \
             case [a]:\n            a\n        case [a, b]:\n            b\n",
        ),
        "non-exhaustive `match`: add a `_` arm",
    );
    assert_err(
        &with_types(
            "fn f(xs: List[Int]) -> Int:\n    match xs:\n        case [a, *_]:\n            a\n",
        ),
        "non-exhaustive `match`",
    );
    assert_err(
        &with_types(
            "fn f(n: Int) -> Int:\n    match n:\n        case [a]:\n            a\n        case _:\n            0\n",
        ),
        "a list pattern cannot match `Int`",
    );
    assert_err(
        &with_types(
            "fn f(xs: List[Text]) -> Int:\n    match xs:\n        case [1, *_]:\n            1\n        case _:\n            0\n",
        ),
        "this pattern does not match a value of type `Text`",
    );
}

#[test]
fn type_patterns() {
    assert_clean(&with_types(
        "fn f(p: P) -> Int:\n    match p:\n        case P(x: 0, y: b):\n            b\n        \
         case P(x: a):\n            a\n",
    ));
    assert_clean(&with_types(
        "fn f(p: P, s: S) -> Int:\n    match (p, s):\n        case (P(y: 0), S.A):\n            0\n        \
         case (_, S.B(n)):\n            n\n        case (P(x: a), _):\n            a\n",
    ));
    assert_err(
        &with_types("fn f(p: P) -> Int:\n    match p:\n        case P(x: 0):\n            0\n"),
        "non-exhaustive `match`: add a `_` arm",
    );
    assert_err(
        &with_types(
            "fn f(p: P) -> Int:\n    match p:\n        case P(z: a):\n            0\n        case _:\n            1\n",
        ),
        "no field `z` on type `P`",
    );
    assert_err(
        &with_types(
            "fn f(p: P) -> Int:\n    match p:\n        case P(x: a, x: b):\n            0\n        case _:\n            1\n",
        ),
        "the field `x` is in this pattern twice",
    );
    assert_err(
        &with_types(
            "fn f(s: S) -> Int:\n    match s:\n        case P(x: a):\n            0\n        case _:\n            1\n",
        ),
        "this pattern is a `P` but the value is `S`",
    );
    assert_err(
        &with_types(
            "fn f(p: P) -> Int:\n    match p:\n        case Q(x: a):\n            0\n        case _:\n            1\n",
        ),
        "`Q` is not a type",
    );
    assert_err(
        &with_types(
            "fn f(p: P) -> Int:\n    match p:\n        case P(x: \"a\"):\n            0\n        case _:\n            1\n",
        ),
        "this pattern does not match a value of type `Int`",
    );
}

#[test]
fn match_as_a_value_and_nested_tuples() {
    assert_clean(&with_types(
        "fn f(n: Int) -> Text:\n    let v = match n:\n        case 1:\n            \"one\"\n        case _:\n            \"many\"\n    \
         var w = \"\"\n    w = match n:\n        case 1:\n            \"a\"\n        case _:\n            v\n    w\n",
    ));
    assert_err(
        &with_types(
            "fn f(n: Int):\n    let v: Int = match n:\n        case 1:\n            \"one\"\n        case _:\n            2\n",
        ),
        "`match` arms have incompatible types",
    );
    assert_clean(&with_types(
        "fn f(t: ((Int, Int), Text)) -> Int:\n    let (a, b), s = t\n    for i, (x, y) in [(1, 2)].enumerate():\n        let z = i + x + y\n    \
         var p = 1\n    var q = 2\n    p, q = q, p\n    let m, n = 1, 2\n    a + b + p + q + m + n\n",
    ));
    assert_clean(&with_types(
        "fn f((a, (b, c)): (Int, (Int, Int))) -> Int:\n    a + b + c\n\nfn g() -> Int:\n    let h = ((a, b), c) => a + b + c\n    f((1, (2, 3)))\n",
    ));
    // `if x is Pattern and condition` can use the names of the pattern.
    assert_clean(&with_types(
        "fn f(o: Int?) -> Int:\n    if o is Some(n) and n > 3:\n        return n\n    0\n",
    ));
}

const EXPR: &str = "enum Expr:\n    Num(Int)\n    Add(Expr, Expr)\n    Neg(Expr)\n\n";

#[test]
fn matches_on_types_that_hold_themselves() {
    // Used to run out of stack: the variants of `Expr` were opened again and again.
    assert_clean(&format!(
        "{EXPR}fn eval(e: Expr) -> Int:\n    match e:\n        case Expr.Num(n):\n            n\n        case Expr.Add(a, b):\n            eval(a) + eval(b)\n        case Expr.Neg(a):\n            0 - eval(a)\n"
    ));
    assert_clean(&format!(
        "{EXPR}fn f(e: Expr) -> Int:\n    match e:\n        case Expr.Add(Expr.Num(_), _):\n            1\n        case _:\n            2\n"
    ));
    assert_clean(&format!(
        "{EXPR}fn f(e: Expr) -> Int:\n    match e:\n        case _:\n            1\n"
    ));
    assert_err(
        &format!(
            "{EXPR}fn f(e: Expr) -> Int:\n    match e:\n        case Expr.Num(n):\n            n\n        case Expr.Add(a, b):\n            1\n"
        ),
        "non-exhaustive `match`: missing `Expr.Neg`",
    );
    assert_err(
        &format!(
            "{EXPR}fn f(e: Expr) -> Int:\n    match e:\n        case Expr.Add(Expr.Num(_), _):\n            1\n        case Expr.Num(_) | Expr.Neg(_):\n            2\n"
        ),
        "non-exhaustive `match`: missing `Expr.Add`",
    );
}

#[test]
fn enums_have_methods_traits_and_named_values() {
    assert_clean(
        "trait Named:\n    fn name(self) -> Text: ...\n\nenum S(Named):\n    A\n    B(Int)\n\n    fn name(self) -> Text:\n        \"s\"\n\nextend S:\n    fn make(n: Int) -> S:\n        S.B(n)\n\nfn f() -> Text:\n    let a = S.A.name()\n    S.make(1).name() + a\n",
    );
    assert_clean(
        "trait Named:\n    fn name(self) -> Text: ...\n\nenum S:\n    A\n\nextend S(Named):\n    fn name(self) -> Text:\n        \"s\"\n\nfn f() -> Text:\n    S.A.name()\n",
    );
    assert_err(
        "enum S:\n    A\n\n    fn size(self) -> Int:\n        1\n\nfn f() -> Int:\n    S.A.weight()\n",
        "no method `weight`",
    );
    let shape = "enum Shape:\n    Circle(r: Float)\n    Rect(w: Float, h: Float)\n    Empty\n\n";
    assert_clean(&format!(
        "{shape}fn f(s: Shape) -> Float:\n    let a = Shape.Rect(h: 2.0, w: 3.0)\n    match s:\n        case Shape.Circle(r: r):\n            r\n        case Shape.Rect(h: h):\n            h\n        case Shape.Empty:\n            0.0\n"
    ));
    assert_clean(
        "enum M[T]:\n    J(value: T)\n    N\n\nfn f() -> Int:\n    let m: M[Int] = M.J(value: 3)\n    match m:\n        case M.J(value: v):\n            v\n        case M.N:\n            0\n",
    );
    for (call, message) in [
        ("Shape.Rect(w: 1.0)", "`Shape.Rect` is missing `h`"),
        ("Shape.Rect(w: 1.0, z: 2.0)", "has no value named `z`"),
        ("Shape.Rect(w: 1.0, w: 2.0, h: 1.0)", "`w` is given twice"),
        ("Shape.Rect(w: 1, h: \"a\")", "mismatched types"),
    ] {
        assert_err(&format!("{shape}fn f():\n    let s = {call}\n"), message);
    }
    assert_err(
        "enum S:\n    P(Int)\n\nfn f():\n    let s = S.P(x: 1)\n",
        "the values of `S.P` have no names",
    );
    assert_err(
        &format!(
            "{shape}fn f(s: Shape) -> Float:\n    match s:\n        case Shape.Rect(q: 1.0):\n            1.0\n        case _:\n            2.0\n"
        ),
        "`Shape.Rect` has no value named `q`",
    );
}

#[test]
fn type_aliases() {
    assert_clean(
        "type Id = Int\ntype Pair[T] = (T, T)\ntype Scores = Map[Text, List[Float]]\ntype Handler = (Int) -> Int\n\ntype Row:\n    id: Id\n\nfn f(p: Pair[Id], h: Handler, s: Scores, r: Row) -> Id:\n    h(p.0 + r.id)\n",
    );
    assert_err(
        "type A = B\ntype B = A\n\nfn f(x: A):\n    pass\n",
        "`type A` is defined in terms of itself",
    );
    assert_err(
        "type P[T] = (T, T)\n\nfn f(x: P):\n    pass\n",
        "`P` takes 1 type argument(s), found 0",
    );
    assert_err("type Id = Int\ntype Id = Text\n", "`Id` is defined twice");
    assert_err(
        "enum Opt[T]:\n    S(T)\n    N\n\nextend Opt:\n    fn f(self) -> Int:\n        1\n",
        "`Opt` has type parameters; write `extend Opt[T]:`",
    );
}

#[test]
fn question_mark_wraps_the_error_in_a_marked_variant() {
    let src = "enum AppError:\n    from Parse(Text)\n    from Range(Int)\n    Other(Text)\n\nfn parse() -> Result[Int, Text]:\n    Ok(1)\n\nfn check() -> Result[Int, Int]:\n    Ok(1)\n\n";
    assert_clean(&format!(
        "{src}fn f() -> Result[Int, AppError]:\n    let a = parse()?\n    let b = check()?\n    Ok(a + b)\n"
    ));
    // A variant that is not marked is not used, even when it is the only one that fits.
    assert_err(
        "enum E:\n    A(Text)\n\nfn parse() -> Result[Int, Text]:\n    Ok(1)\n\nfn f() -> Result[Int, E]:\n    let a = parse()?\n    Ok(a)\n",
        "mark a variant of `E` that holds a `Text` with `from` (`from Name(Text)`)",
    );
    assert_err(
        "fn parse() -> Result[Int, Text]:\n    Ok(1)\n\nfn f() -> Result[Int, Int]:\n    let a = parse()?\n    Ok(a)\n",
        "`?` cannot turn the error `Text` into `Int`",
    );
    assert_err(
        "enum E:\n    from A(Text)\n    from B(Text)\n",
        "two variants marked `from` hold a `Text`",
    );
    assert_err(
        "enum E:\n    from A(Text, Int)\n    from B\n",
        "a variant marked `from` holds one value",
    );
    assert_err(
        "enum E[T]:\n    from A(T)\n    B\n",
        "a generic enum cannot mark a variant `from`",
    );
}

#[test]
fn enums_as_keys_and_in_comparisons() {
    assert_clean(
        "enum Level:\n    Low\n    High\n\nfn f() -> Bool:\n    var m = {Level.Low: 1}\n    m[Level.High] = 2\n    Level.Low < Level.High and m[Level.Low] == 1\n",
    );
    assert_err(
        "enum S:\n    A(Int)\n    B\n\nfn f() -> Bool:\n    S.B < S.B\n",
        "cannot order values of type `S`",
    );
    assert_err(
        "fn f():\n    let m = {[1]: 2}\n",
        "a `Map` key must be a `Text`, an integer, a `Bool`, an enum, a tuple or a struct",
    );
}

#[test]
fn a_text_and_a_number_point_to_the_f_string() {
    let notes = |src: &str| -> Vec<String> {
        let (ast, errs) = telvax_parser::parse(src);
        assert!(errs.is_empty(), "{errs:?}");
        lower(&ast.unwrap())
            .1
            .into_iter()
            .flat_map(|d| d.notes)
            .collect()
    };
    let plus = notes("fn f(n: Int) -> Text:\n    \"n=\" + n\n");
    assert!(
        plus.iter().any(|n| n.contains("write an f-string")),
        "{plus:?}"
    );
    assert!(plus.iter().any(|n| n.contains("`str(x)`")), "{plus:?}");
    let percent = notes("fn f(n: Int) -> Text:\n    \"%d items\" % n\n");
    assert!(
        percent
            .iter()
            .any(|n| n.contains("`%` does not format a text")),
        "{percent:?}"
    );
    // Two numbers get no such note.
    assert!(notes("fn f(a: Int, b: Float) -> Int:\n    a + b\n").is_empty());
}

#[test]
fn async_functions_give_tasks_and_await_runs_them() {
    assert_clean(
        "async fn fetch(id: Int) -> Result[Text, Text]:\n    await std.task.sleep(1)\n    Ok(f\"item {id}\")\n\n\
         async fn both(a: Int, b: Int) -> Result[List[Text], Text]:\n    let x = await fetch(a)?\n    let y = await fetch(b)?\n    let rest = await std.task.gather([fetch(1), fetch(2)])\n    Ok([x, y])\n\n\
         async fn main():\n    let t: Task[Result[Text, Text]] = fetch(1)\n    let v = await t\n    let n: Int = std.task.run(count())\n\n\
         async fn count() -> Int:\n    1\n\n\
         fn sync_code() -> Int:\n    std.task.run(count())\n",
    );
    // A task from `gather` holds the list of values.
    assert_clean(
        "async fn f() -> Int:\n    1\n\nasync fn g() -> List[Int]:\n    await std.task.gather([f(), f()])\n",
    );
    assert_err(
        "async fn f() -> Int:\n    1\n\nfn g():\n    let x = await f()\n",
        "`await` can only be used inside an `async fn`",
    );
    assert_err(
        "async fn f() -> Int:\n    let x = await 5\n    x\n",
        "`await` needs a task, found `{integer}`",
    );
    assert_err(
        "async fn f() -> Int:\n    1\n\nasync fn g() -> Int:\n    let h = () => await f()\n    1\n",
        "`await` can only be used inside an `async fn`",
    );
    assert_err(
        "async fn f[T](x: T) -> T:\n    x\n",
        "an `async fn` cannot have type parameters yet",
    );
    assert_err(
        "fn main():\n    let t = std.task.gather([1, 2])\n",
        "`gather` needs a list of tasks",
    );
    assert_err(
        "async fn f() -> Int:\n    1\n\nasync fn g() -> Int:\n    f() + 1\n",
        "mismatched operand types: `Task[Int]` and `{integer}`",
    );
    // Leaving the `await` out of a value that is wanted says what to write.
    let (ast, _) = telvax_parser::parse(
        "async fn f() -> Int:\n    1\n\nasync fn g() -> Int:\n    let x: Int = f()\n    x\n",
    );
    let (_, diags) = lower(&ast.unwrap());
    assert!(
        diags
            .iter()
            .any(|d| d.message.contains("expected `Int`, found `Task[Int]`")
                && d.notes.iter().any(|n| n.contains("write `await`")))
    );
}

#[test]
fn async_methods_work_in_types_traits_and_enums() {
    assert_clean(
        "trait Source:\n    async fn load(self) -> Int: ...\n\ntype A(Source):\n    n: Int\n\n    async fn load(self) -> Int:\n        self.n\n\n\
         enum E:\n    X\n\n    async fn size(self) -> Int:\n        1\n\n\
         async fn total(s: Source, e: E) -> Int:\n    let a = await s.load()\n    let b = await e.size()\n    let c = await E.X.size()\n    a + b + c\n",
    );
    // A trait's method and its implementation both say `async`, or neither.
    assert_err(
        "trait Source:\n    async fn load(self) -> Int: ...\n\ntype A(Source):\n    n: Int\n\n    fn load(self) -> Int:\n        self.n\n",
        "load",
    );
}

const SELECT_ROW: &str = r#"
type Row:
    id: Int
    score: f32
    name: Text
"#;

#[test]
fn table_select_infers_the_row_from_the_columns() {
    assert_clean(&format!(
        r#"{SELECT_ROW}
fn names(t: Table[Row]) -> List[Text]:
    let small = t.select(["name", "id"])
    var out: List[Text] = []
    for r in small:
        out.push(r.name)
    out

fn same_row(t: Table[Row]) -> Table[{{name: Text, id: Int}}]:
    t.select(["name", "id"])
"#
    ));
}

#[test]
fn table_select_rejects_a_column_that_is_not_there() {
    assert_err(
        &format!(
            r#"{SELECT_ROW}
fn f(t: Table[Row]):
    let small = t.select(["id", "nme"])
"#
        ),
        "has no column `nme`; did you mean `name`?",
    );
    assert_err(
        &format!(
            r#"{SELECT_ROW}
fn f(t: Table[Row]):
    let small = t.select(["id", "id"])
"#
        ),
        "column `id` is selected twice",
    );
    assert_err(
        &format!(
            r#"{SELECT_ROW}
fn f(t: Table[Row], c: Text):
    let small = t.select([c])
"#
        ),
        "write the column name as text",
    );
    assert_err(
        &format!(
            r#"{SELECT_ROW}
fn f(t: Table[Row]):
    let small = t.select(["id"])
    let bad = small.name
"#
        ),
        "name",
    );
}

const GROUP_ROW: &str = r#"
type Sale:
    region: Text
    units: Int
    price: f32
    note: Text?
"#;

#[test]
fn table_group_by_infers_the_row_from_the_names() {
    assert_clean(&format!(
        r#"{GROUP_ROW}
fn totals(t: Table[Sale]) -> Table[{{region: Text, units_sum: Int, price_mean: f64, price_max: f32, region_count: Int}}]:
    t.group_by(["region"], ["units:sum", "price:mean", "price:max", "region:count"])

fn first(t: Table[Sale]) -> Int:
    var n = 0
    for r in t.group_by(["region"], ["units:sum"]):
        n = r.units_sum
    n
"#
    ));
}

#[test]
fn table_group_by_rejects_what_it_cannot_type() {
    let run = |body: &str, needle: &str| {
        assert_err(
            &format!("{GROUP_ROW}\nfn f(t: Table[Sale]):\n    {body}\n"),
            needle,
        )
    };
    run(
        "let g = t.group_by([\"regio\"], [\"units:sum\"])",
        "has no column `regio`; did you mean `region`?",
    );
    run(
        "let g = t.group_by([\"region\"], [\"unts:sum\"])",
        "has no column `unts`",
    );
    run(
        "let g = t.group_by([\"region\"], [\"units:total\"])",
        "unknown aggregation `total`",
    );
    run(
        "let g = t.group_by([\"region\"], [\"units\"])",
        "write the aggregation as `column:function`",
    );
    run(
        "let g = t.group_by([\"region\"], [\"region:sum\"])",
        "`sum` needs a number column, and `region` is `Text`",
    );
    run(
        "let g = t.group_by([\"note\"], [\"units:sum\"])",
        "needs a column without `?`",
    );
    run(
        "let g = t.group_by([], [\"units:sum\"])",
        "at least one key column and one aggregation",
    );
    run(
        "let g = t.group_by([\"region\", \"region\"], [\"units:sum\"])",
        "the result would have column `region` twice",
    );
    run(
        "let g = t.group_by([\"region\"], [\"units:sum\", \"units:sum\"])",
        "the result would have column `units_sum` twice",
    );
    run(
        "let k = [\"region\"]\n    let g = t.group_by(k, [\"units:sum\"])",
        "as a list in place",
    );
    run(
        "let g = t.group_by([\"region\"], [\"units:sum\"])\n    let bad = g.units",
        "units",
    );
}

#[test]
fn a_gauge_takes_a_name_a_number_and_labels() {
    assert_clean(
        r#"
fn f(n: Int):
    std.metrics.set("cache_size", n)
    std.metrics.set("ratio", 0.5)
    std.metrics.set("jobs", 3, {"queue": "high"})
"#,
    );
    assert_err(
        "fn f():\n    std.metrics.set(\"x\")\n",
        "expected 2 or 3 arguments, found 1",
    );
    assert_err(
        "fn f():\n    std.metrics.set(\"x\", \"1\")\n",
        "argument 2 must be a number",
    );
    assert_err("fn f():\n    std.metrics.set(1, 2)\n", "argument 1 must be");
    assert_err(
        "fn f():\n    std.metrics.set(\"x\", 1, {\"a\": 2})\n",
        "argument 3 must be the labels, a `Map[Text, Text]`",
    );
}

#[test]
fn table_with_column_adds_a_column_to_the_row_type() {
    assert_clean(&format!(
        r#"{SELECT_ROW}
fn doubled(t: Table[Row]) -> List[f32]:
    let u = t.with_column("double", r => r.score * 2.0)
    var out: List[f32] = []
    for r in u:
        out.push(r.double)
    out

fn chained(t: Table[Row]) -> List[Text]:
    let u = t.with_column("tag", r => f"{{r.id}}-{{r.name}}").with_column("big", r => r.score > 1.0)
    var out: List[Text] = []
    for r in u:
        out.push(r.tag)
    out

fn some(t: Table[Row]) -> Table[{{id: Int, score: f32, name: Text, label: Text?}}]:
    t.with_column("label", r => Some(r.name))
"#
    ));
}

#[test]
fn table_with_column_rejects_a_name_that_is_taken_or_not_written_in_place() {
    assert_err(
        &format!(
            r#"{SELECT_ROW}
fn f(t: Table[Row]):
    let u = t.with_column("score", r => r.score * 2.0)
"#
        ),
        "already has a column `score`",
    );
    assert_err(
        &format!(
            r#"{SELECT_ROW}
fn f(t: Table[Row], c: Text):
    let u = t.with_column(c, r => r.score)
"#
        ),
        "write the column name as text in `with_column`",
    );
    assert_err(
        &format!(
            r#"{SELECT_ROW}
fn f(t: Table[Row]):
    let u = t.with_column("both", r => [r.score])
"#
        ),
        "a column holds a number",
    );
    // The column is only on the table that `with_column` gave.
    assert_err(
        &format!(
            r#"{SELECT_ROW}
fn f(t: Table[Row]):
    let u = t.with_column("extra", r => r.id)
    let v = t.extra
"#
        ),
        "no column `extra`",
    );
}

#[test]
fn serve_takes_a_static_folder_as_text() {
    assert_clean("serve:\n    static: \"public\"\n\nfn main() -> Int:\n    1\n");
    assert_clean(
        "serve:\n    static: env(\"STATIC_DIR\", \"public\")\n\nfn main() -> Int:\n    1\n",
    );
    assert_err(
        "serve:\n    static: 5\n\nfn main() -> Int:\n    1\n",
        "`static` takes a folder of files",
    );
    assert_err(
        "serve:\n    static: \"\"\n\nfn main() -> Int:\n    1\n",
        "`static` takes a folder of files",
    );
}

#[test]
fn on_error_takes_functions_of_the_request_the_route_and_the_message() {
    let ok = "import std.http.Request\nimport std.http.Status\n\nserve:\n    on_error: [report]\n\nfn report(req: Request, route: Text, message: Text):\n    pass\n\n@endpoint(GET, \"/a\")\nfn a() -> Result[Int, Status]:\n    Ok(1)\n";
    assert_clean(ok);
    let (hir, _) = check(ok);
    assert_eq!(hir.on_error, ["report"]);
    assert_err(
        "import std.http.Status\n\nserve:\n    on_error: [report]\n\nfn report(x: Int):\n    pass\n\n@endpoint(GET, \"/a\")\nfn a() -> Result[Int, Status]:\n    Ok(1)\n",
        "is called on an error: write it as",
    );
    assert_err(
        "import std.http.Status\n\nserve:\n    on_error: [nowhere]\n\n@endpoint(GET, \"/a\")\nfn a() -> Result[Int, Status]:\n    Ok(1)\n",
        "`nowhere` is not a function of the program",
    );
    assert_err(
        "import std.http.Request\nimport std.http.Status\n\nserve:\n    on_error: [r, r]\n\nfn r(req: Request, route: Text, message: Text):\n    pass\n\n@endpoint(GET, \"/a\")\nfn a() -> Result[Int, Status]:\n    Ok(1)\n",
        "written twice in `on_error`",
    );
}

#[test]
fn std_string_is_deprecated_in_2026_and_gone_in_2027_preview() {
    let src = "import std.string\n\nfn f(xs: List[Int]) -> Text:\n    std.string.join(xs, \",\") + std.text.repeat(\"a\", 2)\n";
    let (ast, _) = telvax_parser::parse(src);
    let ast = ast.unwrap();
    let (_, d) = telvax_hir::lower_in(&ast, telvax_hir::Edition::E2026);
    assert!(d.iter().all(|d| !d.is_error()), "{d:#?}");
    assert!(
        d.iter()
            .any(|d| d.message == "`std.string.join` is deprecated: write `std.text.join`")
    );
    let (_, d) = telvax_hir::lower_in(&ast, telvax_hir::Edition::E2027Preview);
    assert!(
        d.iter().any(|d| d.is_error()
            && d.message
                .contains("is not in edition 2027-preview: write `std.text.join`")),
        "{d:#?}"
    );
    assert_clean(
        "fn f(xs: List[Int]) -> Text:\n    std.text.join(xs, \",\") + std.text.slice(\"abc\", 0, 2)\n",
    );
}

#[test]
fn sparse_methods_are_typed() {
    assert_err(
        "fn f(t: Tensor[f32, 2, 2]) -> Int:\n    std.sparse.from_dense(t).matvec(t).nnz()\n",
        "argument 1 must be a tensor of 1 dimension(s)",
    );
    assert_err(
        "fn f() -> Int:\n    std.sparse.from_rows([[(0, \"a\")]], 2).nnz()\n",
        "argument 1 must be `List[List[(Int, Float)]]`",
    );
    assert_clean(
        "fn f(t: Tensor[f32, 4, 3], v: Tensor[f32, 3]) -> Tensor[f32, 4]:\n    let m = std.sparse.from_dense(t).normalize_rows().scale(2.0)\n    m.matvec(v)\n",
    );
}

#[test]
fn ml_functions_are_typed() {
    assert_err(
        "fn f(a: List[Text], b: List[Int]) -> Float:\n    std.ml.accuracy(a, b)\n",
        "the true labels are `List[Text]` and the predictions `List[Int]`",
    );
    assert_err(
        "fn f(a: List[Text]) -> Float:\n    std.ml.mae(a, a)\n",
        "argument 1 must hold numbers, found `Text`",
    );
    assert_err(
        "fn f(a: List[Float]) -> Float:\n    std.ml.roc_auc(a, a)\n",
        "argument 1 must hold `Bool`",
    );
    assert_clean(
        "type Row:\n    x: Float\n    y: Text\n\nfn f(t: Table[Row]) -> Tensor[f32, N, D]:\n    let (train, test) = std.ml.split(t, 0.2, 42)\n    let feats = std.ml.Features.fit(train, \"y\", [\"x\"], [])\n    feats.transform(test)\n\nfn g(t: Table[Row], p: Tensor[f32, N]) -> Float:\n    std.ml.rmse(t.x, p) + std.ml.f1(t.y, t.y, \"macro\")\n",
    );
}

#[test]
fn a_loaded_model_needs_its_type() {
    assert_err(
        "type M:\n    w: Tensor[f32, 3]\n\nfn f() -> M:\n    let m: M = std.model.load(\"m.safetensors\")\n    m\n",
        "cannot infer what the model file holds; annotate the result",
    );
    assert_clean(
        "type M:\n    w: Tensor[f32, 3]\n\nfn f(m: M) -> Result[M, Text]:\n    std.model.save(m, \"m.safetensors\")?\n    std.model.load(\"m.safetensors\")\n",
    );
}

#[test]
fn the_unit_value_is_written_with_parentheses() {
    assert_clean(
        "fn save(ok: Bool) -> Result[(), Text]:\n    if not ok:\n        return Err(\"no\")\n    Ok(())\n",
    );
    assert_clean("fn f():\n    let u = ()\n    let g = () => 1\n    g()\n");
    assert_err("fn f() -> Int:\n    ()\n", "mismatched types");
}

#[test]
fn a_std_type_by_its_path_or_a_new_name_is_the_type_of_its_values() {
    assert_clean(
        "fn draw(g: std.random.Generator) -> Int:\n    g.int(1, 6)\n\nfn main() -> Int:\n    draw(std.random.Generator.new(1))\n",
    );
    assert_clean(
        "import std.random.Generator as Rng\n\nfn draw(g: Rng) -> Int:\n    g.int(1, 6)\n\nfn main() -> Int:\n    draw(std.random.Generator.new(1))\n",
    );
}

#[test]
fn a_matrix_from_rows_has_the_size_of_its_rows() {
    assert_clean(
        "fn f(rows: List[List[Float]]) -> Tensor[Float, R, C]:\n    std.tensor.from_rows(rows)\n\nfn g() -> Tensor[f32, R, C]:\n    std.tensor.from_rows([[1.0, 2.0], [3.0, 4.0]])\n",
    );
    assert_err(
        "fn f(rows: List[Text]) -> Int:\n    let t = std.tensor.from_rows(rows)\n    1\n",
        "argument 1 must be a list of rows",
    );
    assert_err(
        "fn f(rows: List[List[Text]]) -> Int:\n    let t = std.tensor.from_rows(rows)\n    1\n",
        "the rows must hold `Float`, `f32`, `Int` or `i32`",
    );
}

#[test]
fn trigonometry_gives_floats() {
    assert_clean(
        "fn f(x: Float, n: Int) -> Float:\n    std.math.sin(x) + std.math.cos(n) + std.math.tan(x) + std.math.atan2(n, 1.0) * std.math.pi()\n",
    );
    assert_err(
        "fn f() -> Float:\n    std.math.atan2(1.0)\n",
        "expected 2 argument(s)",
    );
    assert_err(
        "fn f() -> Float:\n    std.math.pi(1.0)\n",
        "expected 0 argument(s)",
    );
}

#[test]
fn the_added_math_functions_are_typed() {
    assert_clean(
        "fn f(x: Float, n: Int, t: Tensor[f64, R]) -> Bool:\n    let a = std.math.asin(x) + std.math.acos(x) + std.math.atan(n) + std.math.sinh(x) + std.math.cosh(x) + std.math.tanh(x) + std.math.cbrt(x) + std.math.hypot(x, n)\n    let b = std.math.clamp(n, 0, 10) + std.math.sign(n) + std.math.gcd(n, 2) + std.math.lcm(n, 3) + std.math.factorial(n) + std.math.binom(n, 2)\n    let s = std.math.sign(x)\n    let c = t.asin().acos().atan().sinh().cosh().tanh().cbrt().sign()\n    std.math.is_nan(a + s) and std.math.is_inf(std.math.e() + std.math.tau() + std.math.inf() + std.math.nan())\n",
    );
    assert_err(
        "fn f() -> Int:\n    std.math.factorial(1.5)\n",
        "must be an integer",
    );
    assert_err(
        "fn f() -> Int:\n    std.math.gcd(1)\n",
        "expected 2 argument(s)",
    );
    assert_err(
        "fn f() -> Int:\n    std.math.pi(1)\n",
        "expected 0 argument(s)",
    );
}

#[test]
fn the_everyday_text_methods_are_typed() {
    assert_clean(
        "fn f(s: Text) -> Text:\n    let a = s.trim_start().trim_end().to_title().pad_left(6, \" \").pad_right(6, \" \")\n    let b = s.strip_prefix(\"a\").unwrap_or(s)\n    let c = s.split_once(\":\").unwrap_or((\"\", \"\")).0\n    let d = s.rsplit(\":\")\n    let e = s.count(\"a\")\n    let ok = s.is_digit() or s.is_alpha() or s.is_upper()\n    f\"{a} {b} {c} {d[0]} {e} {ok}\"\n",
    );
    assert_err(
        "fn f(s: Text) -> Text:\n    s.strip_prefix()\n",
        "expected 1 argument(s)",
    );
}

#[test]
fn the_everyday_list_and_map_methods_are_typed() {
    assert_clean(
        "fn f(xs: List[Int], m: Map[Text, Int]) -> Text:\n    xs.insert(0, 1)\n    let gone = xs.remove(2)\n    xs.append(xs)\n    xs.push_all(xs)\n    let u = xs.unique()\n    let flat = xs.flat_map(x => [x, x])\n    let groups = xs.group_by(x => x % 2)\n    xs.sort_by((a, b) => a < b)\n    xs.sort_by_key(x => x)\n    let i = xs.index_of(1)\n    let ch = xs.chunks(2)\n    let win = xs.windows(2)\n    let lo = xs.min_by(x => x)\n    let hi = xs.max_by(x => x)\n    let v = m.get_or(\"a\", 0)\n    m.update(\"a\", o => Some(o.unwrap_or(0) + v))\n    f\"{gone} {u} {flat} {groups} {i} {ch} {win} {lo} {hi}\"\n",
    );
    assert_err(
        "fn f(xs: List[Text]) -> Int:\n    xs.insert(0, 1)\n",
        "argument 3 must be `Text`",
    );
    assert_err(
        "fn f(m: Map[Text, Int]) -> Int:\n    m.get_or(\"a\", \"b\")\n",
        "argument 3 must be `Int`",
    );
}

#[test]
fn the_new_fs_and_path_functions_are_typed() {
    assert_clean(
        "fn f(dir: Text) -> Text:\n    let file = std.path.join(dir, \"a.txt\")\n    let to = std.path.with_extension(file, \"csv\")\n    let w: Result[(), Text] = std.fs.write(file, \"a\\nb\")\n    let a: Result[(), Text] = std.fs.append(file, \"c\")\n    let lines: Result[List[Text], Text] = std.fs.read_lines(file)\n    let size: Result[u64, Text] = std.fs.size(file)\n    let modified: Result[Float, Text] = std.fs.modified(file)\n    let mode: Result[Text, Text] = std.fs.permissions(file)\n    let moved: Result[(), Text] = std.fs.rename(file, to)\n    let globbed: Result[List[Text], Text] = std.fs.glob(std.path.join(dir, \"*.txt\"))\n    let temp: Result[Text, Text] = std.fs.temp_dir()\n    let tmpfile: Result[Text, Text] = std.fs.temp_file()\n    let isdir = std.fs.is_dir(dir)\n    let abs = std.path.absolute(file)\n    let norm = std.path.normalize(file)\n    let isabs = std.path.is_absolute(file)\n    let stem = std.path.stem(file).unwrap_or(\"\")\n    f\"{w} {a} {lines} {size} {modified} {mode} {moved} {globbed} {temp} {tmpfile} {isdir} {abs} {norm} {isabs} {stem}\"\n",
    );
    assert_err(
        "fn f() -> Int:\n    std.fs.size(1)\n",
        "argument 1 must be `Text`",
    );
    assert_err(
        "fn f() -> Int:\n    std.fs.temp_dir(\"a\")\n",
        "expected 0 argument(s)",
    );
}

#[test]
fn composite_map_keys_are_typed() {
    assert_clean(
        "type Key:\n    x: Int\n    y: Text\n\nenum Tag:\n    A(Int)\n    B\n\nfn f() -> Int:\n    let grid: Map[(Int, Int), Int] = std.map.new()\n    let named: Map[Key, Int] = std.map.new()\n    let tagged: Map[Tag, Int] = std.map.new()\n    grid.insert((1, 2), 3)\n    named.insert(Key(x: 1, y: \"a\"), 4)\n    tagged.insert(Tag.A(5), 6)\n    grid.get((1, 2)).unwrap_or(0) + named.get(Key(x: 1, y: \"a\")).unwrap_or(0) + tagged.get(Tag.B).unwrap_or(0)\n",
    );
    assert_err(
        "fn f() -> Int:\n    let m: Map[Float, Int] = std.map.new()\n    1\n",
        "`Map` keys must be",
    );
}

#[test]
fn checked_wrapping_and_saturating_methods_are_typed() {
    assert_clean(
        "fn f(a: Int, b: Int, c: u8) -> Text:\n    let x: Int? = a.checked_mul(b)\n    let y = a.wrapping_add(b)\n    let z = a.saturating_sub(b)\n    let w: u8 = c.wrapping_add(100)\n    f\"{x} {y} {z} {w}\"\n",
    );
    assert_err(
        "fn f(a: Int) -> Int?:\n    a.checked_mul(1.5)\n",
        "must be an integer",
    );
}

#[test]
fn bitwise_operators_are_checked() {
    assert_clean("fn f(a: Int, b: Int) -> Int:\n    (a & b) | (a ^ b) << 2 >> 1 | ~a\n");
    assert_err(
        "fn f(x: Float) -> Float:\n    x & 1.0\n",
        "bit operations need integers",
    );
}

#[test]
fn the_process_env_and_io_functions_are_typed() {
    assert_clean(
        "fn f(command: Text, args: List[Text], input: Text) -> Text:\n    std.env.set(\"KEY\", \"value\")\n    let key = std.env.get(\"KEY\").unwrap_or(\"\")\n    let dir = std.process.cwd()\n    let one: Result[(Int, Text, Text), Text] = std.process.run(command, args)\n    let two: Result[(Int, Text, Text), Text] = std.process.run_with(command, args, input, 1.0)\n    std.io.eprint(key)\n    std.io.eprintln(dir)\n    let line = std.io.read_line()\n    let terminal = std.io.is_terminal()\n    f\"{key} {dir} {one} {two} {line} {terminal}\"\n",
    );
    assert_err(
        "fn f() -> Int:\n    std.process.run(\"echo\")\n",
        "expected 2 argument(s)",
    );
    assert_err(
        "fn f() -> Int:\n    std.env.set(\"a\")\n",
        "expected 2 argument(s)",
    );
}

#[test]
fn json_values_and_from_json_are_typed() {
    assert_clean(
        "from std.json import Value\n\ntype R:\n    a: Int\n\nfn f(text: Text) -> Float:\n    let v: Result[Value, Text] = std.json.parse(text)\n    let x = v.unwrap()\n    let t: Table[R] = std.table.from_json(x.values())\n    x.get(\"a\").unwrap().as_float().unwrap_or(0.0) + std.math.to_float(t.len())\n",
    );
    assert_err(
        "from std.json import Value\n\nfn f(v: Value) -> Int:\n    v.get(1)\n",
        "argument 1 must be `Text`",
    );
    assert_err(
        "from std.json import Value\n\nfn f(v: Value) -> u64:\n    let t = std.table.from_json(v.values())\n    t.len()\n",
        "cannot infer the schema of `std.table.from_json`",
    );
}

#[test]
fn a_typed_cache_checks_its_values() {
    let session = "type Session:\n    user: Text\n    turns: Int\n\nlet sessions: Cache[Text, Session] = std.cache.new(100, 60.0)\n\n";
    assert_clean(&format!(
        "{session}fn turns(id: Text) -> Int:\n    sessions.set(id, Session(user: \"ana\", turns: 1))\n    match sessions.get(id):\n        case Some(s):\n            s.turns\n        case None:\n            0\n"
    ));
    assert_err(
        &format!("{session}fn f(id: Text):\n    sessions.set(id, 3)\n"),
        "this cache holds `Session`, not",
    );
    assert_err(
        &format!("{session}fn f(id: Text) -> Text:\n    sessions.get(id).unwrap().missing\n"),
        "missing",
    );
    assert_err(
        "let c: Cache[Int, Text] = std.cache.new(10, 1.0)\n",
        "the keys of a `Cache` are `Text`",
    );
    // The untyped cache works as before.
    assert_clean(
        "let c = std.cache.new(10, 1.0)\n\nfn f() -> Int:\n    c.set(\"a\", 1)\n    c.len()\n",
    );
}

const JOIN_ROWS: &str = r#"
type Order:
    id: Int
    region: Text
    units: Int

type Region:
    region: Text
    manager: Text

type RegionUnits:
    region: Text
    units: Int
    manager: Text
"#;

#[test]
fn typed_joins_infer_the_result_row_from_both_schemas() {
    assert_clean(&format!(
        r#"{JOIN_ROWS}
fn left(t: Table[Order], u: Table[Region]) -> Table[{{id: Int, region: Text, units: Int, manager: Text?}}]:
    t.left_join(u, on: ["region"])

fn inner(t: Table[Order], u: Table[Region]) -> Table[{{id: Int, region: Text, units: Int, manager: Text}}]:
    t.inner_join(u, on: ["region"])

fn right(t: Table[Order], u: Table[Region]) -> Table[{{region: Text, manager: Text, id: Int?, units: Int?}}]:
    t.right_join(u, on: ["region"])

fn suffixed(t: Table[Order], u: Table[RegionUnits]) -> Table[{{id: Int, region: Text, units: Int, units_right: Int?, manager: Text?}}]:
    t.left_join(u, on: ["region"], "_right")

fn composes(t: Table[Order], u: Table[Region]) -> u64:
    t.left_join(u, on: ["region"]).select(["id", "manager"]).filter(r => r.manager.is_some()).len()

fn function_form(t: Table[Order], u: Table[Region]) -> u64:
    std.table.left_join(t, u, ["region"]).len()
"#
    ));
}

#[test]
fn typed_joins_diagnose_keys_duplicates_and_names_that_are_not_written_in_place() {
    let run = |body: &str, needle: &str| {
        assert_err(
            &format!("{JOIN_ROWS}\nfn f(t: Table[Order], u: Table[RegionUnits]):\n    {body}\n"),
            needle,
        )
    };
    run(
        "let j = t.left_join(u, on: [\"regio\"])",
        "has no column `regio`",
    );
    run("let j = t.left_join(u, on: [])", "at least one key column");
    run(
        "let j = t.left_join(u, on: [\"region\", \"region\"])",
        "key column `region` is named twice",
    );
    run(
        "let keys = [\"region\"]\n    let j = t.left_join(u, on: keys)",
        "as a list in place",
    );
    run(
        "let j = t.left_join(u, on: [\"region\"], suffix)",
        "write the suffix as text in place",
    );
    run(
        "let j = t.left_join(u, on: [\"region\"], \"\")",
        "suffix of `left_join` cannot be empty",
    );
    run(
        "let j = t.left_join(u, on: [\"region\"])",
        "column `units` is in both tables",
    );

    // A key whose type differs on the two sides is an error, not a silent cast.
    assert_err(
        r#"
type L:
    id: Int

type R:
    id: Text

fn f(a: Table[L], b: Table[R]):
    a.inner_join(b, on: ["id"])
"#,
        "key column `id` is `Int` in the left table and `Text` in the right one",
    );
}

const RESHAPE_ROWS: &str = r#"
type Sale:
    quarter: Text
    region: Text
    units: Int

type Optional:
    quarter: Text
    north: Int?
    south: Int?
"#;

#[test]
fn pivot_and_melt_infer_their_result_rows() {
    assert_clean(&format!(
        r#"{RESHAPE_ROWS}
fn wide(t: Table[Sale]) -> Table[{{quarter: Text, north_units: Int?, south_units: Int?}}]:
    t.pivot("quarter", "region", ["units"], ["north", "south"])

fn long(t: Table[Optional]) -> Table[{{quarter: Text, region: Text, units: Int?}}]:
    t.melt(["quarter"], ["north", "south"], "region", "units")

fn chained(t: Table[Sale]) -> u64:
    t.pivot("quarter", "region", ["units"], ["north", "south"]).melt([], ["north_units"], "region", "units").len()
"#
    ));
}

#[test]
fn pivot_and_melt_diagnose_names_and_types_that_cannot_be_typed() {
    let run = |body: &str, needle: &str| {
        assert_err(
            &format!("{RESHAPE_ROWS}\nfn f(t: Table[Sale]):\n    {body}\n"),
            needle,
        )
    };
    run(
        "let w = t.pivot(\"quarter\", \"region\", [\"units\"], [])",
        "at least one value column and one category",
    );
    run(
        "let w = t.pivot(\"quarter\", \"units\", [\"units\"], [\"north\"])",
        "needs a `Text` column of categories",
    );
    run(
        "let w = t.pivot(\"quarter\", \"region\", [\"unit\"], [\"north\"])",
        "has no column `unit`",
    );
    run(
        "let w = t.pivot(\"quarter\", \"region\", [\"units\"], [\"north\", \"north\"])",
        "category `north` is named twice",
    );
    run(
        "let w = t.pivot(\"quarter\", \"region\", [\"units\"], [\"north west\"])",
        "would make a column named `north west_units`",
    );
    run(
        "let l = t.melt([\"quarter\"], [\"units\"], \"quarter\", \"value\")",
        "would have column `quarter` twice",
    );
    run(
        "let l = t.melt([\"quarter\"], [\"units\", \"quarter\"], \"src\", \"value\")",
        "found `Int` and `Text`",
    );
    run(
        "let l = t.melt([\"quarte\"], [\"units\"], \"src\", \"value\")",
        "has no column `quarte`",
    );
    run(
        "let cols = [\"units\"]\n    let l = t.melt([], cols, \"src\", \"value\")",
        "as a list in place",
    );
    run(
        "let src = \"region\"\n    let l = t.melt([], [\"units\"], src, \"value\")",
        "write the variable column as text in place",
    );
}

#[test]
fn dynamic_frame_methods_are_checked() {
    assert_clean(
        r#"
type Row:
    id: Int
    name: Text

fn profile(t: Table[Row]):
    let df = t.describe()
    df.to_json("profile.json")
    let cols: List[Text] = df.columns()
    let again = df.describe()
    again.to_json("again.json")
"#,
    );
    assert_err(
        r#"
type Row:
    id: Int

fn bad(t: Table[Row]):
    t.describe().to_json(1)
"#,
        "argument 2 must be `Text`",
    );
    assert_err(
        r#"
type Row:
    id: Int

fn bad(t: Table[Row]):
    let n: Int = t.describe().columns()
"#,
        "`Int`",
    );
}

#[test]
fn batch_chunk_benchmark_is_clean() {
    let src = include_str!("../../../benchmarks/fruit-classification/bench_batch.tvx");
    let (_, errs) = check(src);
    assert!(errs.is_empty(), "{errs:#?}");
}

#[test]
fn onnx_tensor_handoff_is_checked() {
    assert_clean(
        r#"
from std.onnx import OnnxModel, OnnxValue

fn wrap(t: Tensor[f32, 2, 3]) -> OnnxValue:
    return std.onnx.from_tensor(t)

fn reshaped(t: Tensor[f32, 6]) -> OnnxValue:
    return std.onnx.from_tensor(t, [2, 3])

fn stacked(ts: List[Tensor[f32, 2, 3]]) -> OnnxValue:
    return std.onnx.from_tensor(std.tensor.stack(ts))

fn infer(m: OnnxModel, ts: List[Tensor[f32, 2, 3]]) -> List[Float]:
    let batch = std.tensor.stack(ts)
    return m.run_batch(batch).unwrap().floats()
"#,
    );
}

#[test]
fn onnx_rows_is_checked() {
    assert_clean(
        r#"
from std.onnx import OnnxModel

fn features(m: OnnxModel, ts: List[Tensor[f32, 2, 3]]) -> List[List[Float]]:
    let batch = std.tensor.stack(ts)
    return m.run_batch(batch).unwrap().rows(32)
"#,
    );
}

#[test]
fn onnx_rows_rejects_wrong_arguments() {
    assert_err(
        r#"
from std.onnx import OnnxValue

fn bad(v: OnnxValue) -> List[List[Float]]:
    return v.rows("32")
"#,
        "integer",
    );
    assert_err(
        r#"
from std.onnx import OnnxValue

fn bad(v: OnnxValue) -> List[List[Float]]:
    return v.rows()
"#,
        "expected 1 argument(s), found 0",
    );
}

#[test]
fn onnx_tensor_handoff_rejects_wrong_types() {
    assert_err(
        r#"
from std.onnx import OnnxValue

fn wrap(t: Tensor[i64, 2, 3]) -> OnnxValue:
    return std.onnx.from_tensor(t)
"#,
        "Tensor[f32, ..]",
    );
    assert_err(
        r#"
from std.onnx import OnnxModel, OnnxValue

fn infer(m: OnnxModel, t: List[Float]) -> OnnxValue:
    return m.run_batch(t).unwrap()
"#,
        "must be a `Tensor`",
    );
    assert_err(
        r#"
from std.onnx import OnnxValue

fn wrap(t: Tensor[f32, 2, 3]) -> OnnxValue:
    return std.onnx.from_tensor(t, [2.0, 3.0])
"#,
        "Int",
    );
}

#[test]
fn onnx_run_batch_chunk_argument_is_checked() {
    assert_clean(
        r#"
from std.onnx import OnnxModel, OnnxValue

fn auto(m: OnnxModel, ts: List[Tensor[f32, 2, 3]]) -> OnnxValue:
    return m.run_batch(std.tensor.stack(ts)).unwrap()

fn hinted(m: OnnxModel, ts: List[Tensor[f32, 2, 3]]) -> OnnxValue:
    return m.run_batch(std.tensor.stack(ts), 64).unwrap()
"#,
    );
    assert_err(
        r#"
from std.onnx import OnnxModel, OnnxValue

fn bad(m: OnnxModel, ts: List[Tensor[f32, 2, 3]]) -> OnnxValue:
    return m.run_batch(std.tensor.stack(ts), "64").unwrap()
"#,
        "integer",
    );
    assert_err(
        r#"
from std.onnx import OnnxModel, OnnxValue

fn bad(m: OnnxModel, ts: List[Tensor[f32, 2, 3]]) -> OnnxValue:
    return m.run_batch(std.tensor.stack(ts), 64, 128).unwrap()
"#,
        "expected 1 or 2 argument(s), found 3",
    );
}

#[test]
fn onnx_provider_argument_is_checked() {
    assert_clean(
        r#"
from std.onnx import OnnxModel

fn load(p: Text) -> Result[OnnxModel, Text]:
    return std.onnx.load(p, "cuda")

fn available() -> List[Text]:
    return std.onnx.providers()
"#,
    );
    assert_err(
        r#"
from std.onnx import OnnxModel

fn load(p: Text) -> Result[OnnxModel, Text]:
    return std.onnx.load(p, 1)
"#,
        "Text",
    );
    assert_err(
        r#"
from std.onnx import OnnxModel

fn load(p: Text) -> Result[OnnxModel, Text]:
    return std.onnx.load(p, "cpu", "cuda")
"#,
        "expected 1 or 2 argument(s) for std.onnx.load",
    );
}

// ---- RFC 0032: light std imports and inferred types -----------------------------------------

fn extern_paths(e: &hir::Expr, out: &mut Vec<String>) {
    match &e.kind {
        hir::ExprKind::Extern(p) => out.push(p.joined().to_string()),
        hir::ExprKind::Call { callee, args } => {
            extern_paths(callee, out);
            for a in args {
                extern_paths(a, out);
            }
        }
        hir::ExprKind::Field { base, .. }
        | hir::ExprKind::Unary { expr: base, .. }
        | hir::ExprKind::Try(base)
        | hir::ExprKind::Await(base) => extern_paths(base, out),
        hir::ExprKind::Binary { lhs, rhs, .. } => {
            extern_paths(lhs, out);
            extern_paths(rhs, out);
        }
        hir::ExprKind::Block(b) | hir::ExprKind::If { then: b, .. } => block_paths(b, out),
        _ => {}
    }
}

fn block_paths(b: &hir::Block, out: &mut Vec<String>) {
    for s in &b.stmts {
        match s {
            hir::Stmt::Let { init, .. } => extern_paths(init, out),
            hir::Stmt::Expr(e) => extern_paths(e, out),
        }
    }
    if let Some(t) = &b.tail {
        extern_paths(t, out);
    }
}

#[test]
fn light_imports_resolve_std_modules_and_types() {
    let (hir, errs) = check(
        r#"
import http.Status
from onnx import OnnxModel

fn load(p: Text) -> Result[OnnxModel, Text]:
    onnx.load(p)

fn fail() -> Result[Text, Status]:
    Err(Status.Internal("nope"))
"#,
    );
    assert!(errs.is_empty(), "{errs:#?}");
    assert!(
        hir.imports
            .contains(&vec!["std".into(), "http".into(), "Status".into()])
    );
    assert!(
        hir.imports
            .contains(&vec!["std".into(), "onnx".into(), "OnnxModel".into()])
    );
    let load = hir.fns.iter().find(|f| f.name == "load").unwrap();
    let mut paths = Vec::new();
    block_paths(&load.body, &mut paths);
    assert!(paths.iter().any(|p| p == "std::onnx::load"), "{paths:?}");
}

#[test]
fn duplicate_import_names_are_reported() {
    assert_err(
        "import http.Status\nimport std.text.Status\n",
        "imported from both",
    );
}

#[test]
fn short_std_modules_resolve_to_full_paths_in_hir() {
    let (hir, errs) = check(
        r#"
fn f(p) -> Text:
    fs.write(p, json.stringify(p))
    time.now()
    p
"#,
    );
    assert!(errs.is_empty(), "{errs:#?}");
    let mut paths = Vec::new();
    block_paths(&hir.fns[0].body, &mut paths);
    assert!(paths.iter().any(|p| p == "std::fs::write"), "{paths:?}");
    assert!(
        paths.iter().any(|p| p == "std::json::stringify"),
        "{paths:?}"
    );
    assert!(paths.iter().any(|p| p == "std::time::now"), "{paths:?}");
}

// ---- RFC 0039: importing names from std modules -------------------------------------------

#[test]
fn rfc0039_named_imports_bring_std_functions_under_their_short_names() {
    let (hir, errs) = check(
        r#"
from std.time import now, duration

fn f() -> Float:
    let d = duration(5.0)
    now() + d.seconds()
"#,
    );
    assert!(errs.is_empty(), "{errs:#?}");
    assert!(
        hir.imports
            .contains(&vec!["std".into(), "time".into(), "now".into()])
    );
    assert!(
        hir.imports
            .contains(&vec!["std".into(), "time".into(), "duration".into()])
    );
    let mut paths = Vec::new();
    block_paths(&hir.fns[0].body, &mut paths);
    assert!(paths.iter().any(|p| p == "std::time::now"), "{paths:?}");
    assert!(
        paths.iter().any(|p| p == "std::time::duration"),
        "{paths:?}"
    );
}

#[test]
fn rfc0039_wildcard_imports_resolve_every_item_to_a_full_path() {
    let (hir, errs) = check(
        r#"
use std.time.*

fn f() -> Float:
    let d = duration(5.0)
    let t = now()
    t + d.seconds()
"#,
    );
    assert!(errs.is_empty(), "{errs:#?}");
    for item in ["now", "duration", "date", "datetime", "Duration"] {
        let mut full = vec!["std".to_string(), "time".to_string()];
        full.push(item.to_string());
        assert!(
            hir.imports.contains(&full),
            "{item} missing from {:?}",
            hir.imports
        );
    }
    let mut paths = Vec::new();
    block_paths(&hir.fns[0].body, &mut paths);
    assert!(paths.iter().any(|p| p == "std::time::now"), "{paths:?}");
    assert!(
        paths.iter().any(|p| p == "std::time::duration"),
        "{paths:?}"
    );
}

#[test]
fn rfc0039_short_module_wildcard_works() {
    assert_clean("use time.*\nfn f() -> Float:\n    now()\n");
}

#[test]
fn rfc0039_an_unknown_wildcard_module_is_an_error() {
    assert_err("use nope.*\n", "unresolved wildcard import");
}

#[test]
fn rfc0039_conflicts_name_both_sources() {
    let errs = errors("from std.math import min\nfrom std.iter import min\n");
    assert!(
        errs.iter()
            .any(|e| e.contains("std::math::min") && e.contains("std::iter::min")),
        "{errs:#?}"
    );
}

#[test]
fn rfc0039_a_local_cannot_shadow_an_imported_name() {
    let errs = errors("from std.time import now\nfn f() -> Int:\n    let now = 1\n    now\n");
    assert!(
        errs.iter()
            .any(|e| e.contains("imported from `std::time::now`") && e.contains("local")),
        "{errs:#?}"
    );
}

#[test]
fn rfc0039_a_named_import_may_agree_with_a_wildcard() {
    assert_clean("use std.time.*\nfrom std.time import now\nfn f() -> Float:\n    now()\n");
}

// #583: the checker must resolve `List.slice` to the same std function the runtime implements,
// so that `check` passing is not a promise the interpreter cannot keep.
#[test]
fn list_slice_is_desugared_to_std_iter_slice() {
    let (hir, errs) = check("fn f(xs: List[Float]) -> List[Float]:\n    xs.slice(0, 2)\n");
    assert!(errs.is_empty(), "{errs:#?}");
    let tail = hir.fns[0].body.tail.as_ref().unwrap();
    assert_eq!(tail.ty, Ty::Vec(Box::new(Ty::Prim(telvax_hir::Prim::F64))));
    let mut paths = Vec::new();
    extern_paths(tail, &mut paths);
    assert_eq!(paths, vec!["std::iter::slice".to_string()], "{paths:?}");
    // The explicit form has exactly the same meaning.
    let (explicit, errs) =
        check("fn f(xs: List[Float]) -> List[Float]:\n    std.iter.slice(xs, 0, 2)\n");
    assert!(errs.is_empty(), "{errs:#?}");
    let mut explicit_paths = Vec::new();
    extern_paths(
        explicit.fns[0].body.tail.as_ref().unwrap(),
        &mut explicit_paths,
    );
    assert_eq!(paths, explicit_paths);
}

#[test]
fn a_local_binding_shadows_a_std_module() {
    // `image` is a parameter here, so `image.load` is a method call on it, not `std.image.load`.
    assert_err(
        r#"
fn f(image: Text) -> Text:
    image.load("x")
"#,
        "no method `load`",
    );
}

#[test]
fn omitted_parameter_types_are_inferred_and_written_into_hir() {
    let (hir, errs) = check(
        r#"
fn f(p) -> Text:
    let x = onnx.load(p)
    p
"#,
    );
    assert!(errs.is_empty(), "{errs:#?}");
    assert_eq!(hir.fns[0].params[0].ty, Ty::str());
}

#[test]
fn an_unconstrained_parameter_is_an_error_naming_it() {
    assert_err(
        r#"
fn f(p, q) -> Text:
    let x = onnx.load(q)
    q
"#,
        "cannot infer the type of parameter `p`",
    );
}

#[test]
fn a_bare_result_infers_its_value_type_from_ok() {
    let (hir, errs) = check("fn f() -> Result:\n    Ok(\"done\")\n");
    assert!(errs.is_empty(), "{errs:#?}");
    assert_eq!(
        hir.fns[0].ret,
        Ty::Result(Box::new(Ty::str()), Box::new(Ty::str()))
    );
}

#[test]
fn bare_lists_and_empty_literals_infer_from_push() {
    let (hir, errs) = check(
        r#"
type Row:
    file: Text
    label: Text

fn rows_of(path) -> (List, List):
    let t: Table[Row] = table.read_csv(path)
    var paths = []
    var labels = []
    for r in table.to_rows(t):
        paths.push(r.file)
        labels.push(r.label)
    (paths, labels)
"#,
    );
    assert!(errs.is_empty(), "{errs:#?}");
    let f = &hir.fns[0];
    assert_eq!(f.params[0].ty, Ty::str());
    assert_eq!(
        f.ret,
        Ty::Tuple(vec![
            Ty::Vec(Box::new(Ty::str())),
            Ty::Vec(Box::new(Ty::str()))
        ])
    );
}

#[test]
fn a_bare_result_defaults_its_error_type_to_text() {
    let (hir, errs) = check("fn f() -> Result:\n    Ok(())\n");
    assert!(errs.is_empty(), "{errs:#?}");
    assert_eq!(
        hir.fns[0].ret,
        Ty::Result(Box::new(Ty::Unit), Box::new(Ty::str()))
    );
}

#[test]
fn an_imported_name_cannot_be_declared_locally() {
    assert_err(
        "import http.Status\ntype Status:\n    code: Int\n",
        "both imported and declared",
    );
}

// ---- RFC 0034: script mode ----------------------------------------------------------------

#[test]
fn rfc0034_bare_binding_propagates_a_result_implicitly() {
    let (hir, errs) = check(
        r#"
fn inner() -> Result[Int, Text]:
    Ok(1)

fn outer() -> Result[Int, Text]:
    x = inner()
    Ok(x)
"#,
    );
    assert!(errs.is_empty(), "{errs:#?}");
    let outer = hir.fns.iter().find(|f| f.name == "outer").unwrap();
    let hir::Stmt::Expr(first) = &outer.body.stmts[0] else {
        panic!("{:?}", outer.body.stmts[0])
    };
    let hir::ExprKind::Block(block) = &first.kind else {
        panic!("{:?}", first.kind)
    };
    let hir::Stmt::Let { local, init } = &block.stmts[0] else {
        panic!("{:?}", block.stmts[0])
    };
    assert!(
        matches!(init.kind, hir::ExprKind::Try(_)),
        "{:?}",
        init.kind
    );
    assert_eq!(local.ty, Ty::Prim(telvax_hir::Prim::I64));
}

#[test]
fn rfc0034_explicit_question_mark_still_works() {
    assert_clean(
        r#"
fn inner() -> Result[Int, Text]:
    Ok(1)

fn outer() -> Result[Int, Text]:
    let x = inner()?
    Ok(x)
"#,
    );
}

#[test]
fn rfc0034_implicit_propagation_in_nested_calls() {
    assert_clean(
        r#"
fn inner() -> Result[Int, Text]:
    Ok(1)

fn use_it(x: Int) -> Int:
    x

fn outer() -> Result[Int, Text]:
    v = use_it(inner())
    Ok(v)
"#,
    );
}

#[test]
fn rfc0034_no_propagation_in_a_non_result_function() {
    assert_err(
        r#"
fn inner() -> Result[Int, Text]:
    Ok(1)

fn outer() -> Int:
    x = inner()
    x
"#,
        "mismatched types",
    );
}

#[test]
fn rfc0034_untyped_function_returning_ok_is_inferred_as_result() {
    assert_clean(
        r#"
fn inner() -> Result[Int, Text]:
    Ok(1)

fn outer():
    x = inner()
    Ok(x)
"#,
    );
}

#[test]
fn kaggle_fruit_example_is_clean() {
    let src = include_str!("../../../benchmarks/fruit-classification/kaggle_fruit.tvx");
    let (_, errs) = check(src);
    // `Sparse` comes from the `learn` package, which is not loaded by a bare `lower`. Everything
    // else in the example, including the folder helper, must check.
    let unexpected: Vec<_> = errs
        .iter()
        .filter(|e| !e.contains("cannot find type `Sparse`"))
        .collect();
    assert!(unexpected.is_empty(), "{unexpected:#?}");
}

#[test]
fn frame_from_image_dir_is_checked() {
    assert_clean(
        r#"
fn all(root: Text) -> Result[Frame, Text]:
    return std.frame.from_image_dir(root)

fn filtered(root: Text, classes: List[Text]) -> Result[Frame, Text]:
    return std.frame.from_image_dir(root, classes, 1000)
"#,
    );
    assert_err(
        r#"
fn bad(root: Text) -> Result[Frame, Text]:
    return std.frame.from_image_dir(root, 1000)
"#,
        "List[Text]",
    );
    assert_err(
        r#"
fn bad(root: Text, limit: Text) -> Result[Frame, Text]:
    return std.frame.from_image_dir(root, [], limit)
"#,
        "integer",
    );
    assert_err(
        r#"
fn bad(root: Text) -> Result[Frame, Text]:
    return std.frame.from_image_dir(root, [], 1, 2)
"#,
        "expected 1 to 3 argument(s), found 4",
    );
}

#[test]
fn rfc0034_dynamic_frame_csv_checks() {
    let (hir, errs) = check(
        r#"
fn f() -> Result:
    fr = frame.read_csv("data.csv")
    rows = fr.rows()
    col = fr.column("label")
    Ok(rows)
"#,
    );
    assert!(errs.is_empty(), "{errs:#?}");
    let f = hir.fns.iter().find(|f| f.name == "f").unwrap();
    let hir::Stmt::Expr(first) = &f.body.stmts[0] else {
        panic!("{:?}", f.body.stmts[0])
    };
    let hir::ExprKind::Block(block) = &first.kind else {
        panic!("{:?}", first.kind)
    };
    let hir::Stmt::Let { local, init } = &block.stmts[0] else {
        panic!("{:?}", block.stmts[0])
    };
    assert_eq!(local.ty, Ty::Frame);
    assert!(matches!(init.kind, hir::ExprKind::Try(_)));
}

#[test]
fn rfc0034_dynamic_endpoint_payload_checks() {
    let (hir, errs) = check(
        r#"
@endpoint(POST, "/predict")
fn predict(req):
    Ok(req.path)
"#,
    );
    assert!(errs.is_empty(), "{errs:#?}");
    let f = hir.fns.iter().find(|f| f.name == "predict").unwrap();
    assert!(
        matches!(&f.params[0].ty, Ty::Named(n) if n == "Value"),
        "{:?}",
        f.params[0].ty
    );
}

#[test]
fn ml_fit_logistic_is_typed() {
    assert_clean(
        "fn f() -> List[Float]:\n    std.ml.fit_logistic(std.sparse.from_rows([[(0, 1.0)]], 2), [0], 2, 1.0, 10)\n",
    );
    assert_err(
        "fn f() -> List[Float]:\n    std.ml.fit_logistic([[0.0]], [0], 2, 1.0, 10)\n",
        "argument 1 must be `Sparse`",
    );
    assert_err(
        "fn f() -> List[Float]:\n    std.ml.fit_logistic(std.sparse.from_rows([[(0, 1.0)]], 2), [\"a\"], 2, 1.0, 10)\n",
        "argument 2 must be `List[Int]`",
    );
    assert_err(
        "fn f() -> List[Float]:\n    std.ml.fit_logistic(std.sparse.from_rows([[(0, 1.0)]], 2), [0], 2, 1.0, 1.5)\n",
        "argument 5 must be an integer",
    );
    assert_err(
        "fn f() -> List[Float]:\n    std.ml.fit_logistic(std.sparse.from_rows([[(0, 1.0)]], 2), [0], 2, 1.0)\n",
        "expected 5 argument(s), found 4",
    );
}

#[test]
fn ml_fit_logistic_sgd_is_typed() {
    assert_clean(
        "fn f(x: Tensor[f64, N, D], y: Tensor[f64, N]) -> Float:\n    let m = std.ml.fit_logistic_sgd(x, y, 20, 0.01, 4096, 0.0001)\n    let wt: Tensor[f64, D] = std.tensor.from_vec(m.weights())\n    std.tensor.sum(wt) + m.bias()\n",
    );
    assert_clean(
        "fn f(x: Tensor[f64, N, D], y: Tensor[f64, N], z: Tensor[f64, M, D]) -> Tensor[f64, M]:\n    let m = std.ml.fit_logistic_sgd(x, y, 20, 0.01, 4096, 0.0001)\n    std.ml.predict_logistic_sgd(m, z)\n",
    );
    assert_clean(
        "type Row:\n    y: Float\n\nfn f(t: Table[Row]) -> Float:\n    std.ml.fit_logistic_sgd_batches(t, \"y\", 20, 0.01, 4096, 0.0001).bias()\n",
    );
    assert_err(
        "fn f(x: Tensor[f32, N, D], y: Tensor[f64, N]) -> Float:\n    std.ml.fit_logistic_sgd(x, y, 20, 0.01, 4096, 0.0001).bias()\n",
        "needs a Tensor[f64, N, D]",
    );
    assert_err(
        "fn f(x: Tensor[f64, N, D], y: Tensor[f64, N]) -> Float:\n    std.ml.fit_logistic_sgd(x, y, 20, 0.01, 0.5, 0.0001).bias()\n",
        "argument 5 must be an integer",
    );
    assert_err(
        "fn f(x: Tensor[f64, N, D], y: Tensor[f64, N]) -> Float:\n    std.ml.fit_logistic_sgd(x, y, 20, 0.01, 4096)\n",
        "expected 6 argument(s), found 5",
    );
}

#[test]
fn rfc0034_onnx_model_has_a_save_method() {
    assert_clean(
        r#"
from onnx import OnnxModel

fn f(m: OnnxModel) -> Result:
    m.save(1, "head.tvmodel")
    Ok(())
"#,
    );
}

#[test]
fn rfc0034_json_stringify_accepts_dynamic_values() {
    assert_clean(
        r#"
fn f(fr: Frame, m: Map[Text, Int]) -> Result:
    v = json.parse("{\"a\": 1}")
    a = json.stringify(fr)
    b = json.stringify(m)
    c = json.stringify(v)
    Ok(a)
"#,
    );
}

// ---- RFC 0040: operators on Date, Timestamp and Duration ---------------------------------------

fn time_tail(src: &str) -> (Ty, Vec<String>, hir::Expr) {
    let (hir, errs) = check(src);
    assert!(errs.is_empty(), "{errs:#?}");
    let tail = hir.fns[0].body.tail.as_ref().unwrap().clone();
    let mut paths = Vec::new();
    extern_paths(&tail, &mut paths);
    (tail.ty.clone(), paths, (*tail).clone())
}

#[test]
fn rfc0040_date_plus_int_is_a_date_that_adds_days() {
    let (ty, paths, _) = time_tail("fn f(d: Date) -> Date:\n    d + 2\n");
    assert_eq!(ty, Ty::Prim(telvax_hir::Prim::Date));
    assert_eq!(paths, vec!["std::time::add_days".to_string()]);
}

#[test]
fn rfc0040_date_minus_int_negates_the_days() {
    let (ty, paths, tail) = time_tail("fn f(d: Date, n: Int) -> Date:\n    d - n\n");
    assert_eq!(ty, Ty::Prim(telvax_hir::Prim::Date));
    assert_eq!(paths, vec!["std::time::add_days".to_string()]);
    let hir::ExprKind::Call { args, .. } = &tail.kind else {
        panic!("expected a std call, got {:?}", tail.kind);
    };
    assert!(
        matches!(
            &args[1].kind,
            hir::ExprKind::Unary {
                op: hir::UnOp::Neg,
                ..
            }
        ),
        "the days must be negated: {:?}",
        args[1].kind
    );
}

#[test]
fn rfc0040_timestamp_plus_duration_keeps_the_type() {
    let (ty, paths, _) =
        time_tail("fn f(t: Timestamp, d: std.time.Duration) -> Timestamp:\n    t + d\n");
    assert_eq!(ty, Ty::Prim(telvax_hir::Prim::Timestamp));
    assert_eq!(paths, vec!["std::time::add".to_string()]);
}

#[test]
fn rfc0040_duration_plus_timestamp_swaps_the_arguments() {
    let (ty, paths, tail) =
        time_tail("fn f(d: std.time.Duration, t: Timestamp) -> Timestamp:\n    d + t\n");
    assert_eq!(ty, Ty::Prim(telvax_hir::Prim::Timestamp));
    assert_eq!(paths, vec!["std::time::add".to_string()]);
    let hir::ExprKind::Call { args, .. } = &tail.kind else {
        panic!("expected a std call, got {:?}", tail.kind);
    };
    assert!(
        matches!(args[0].kind, hir::ExprKind::Local(_)),
        "the time comes first: {:?}",
        args[0].kind
    );
}

#[test]
fn rfc0040_timestamp_minus_duration_uses_sub() {
    let (ty, paths, _) =
        time_tail("fn f(t: Timestamp, d: std.time.Duration) -> Timestamp:\n    t - d\n");
    assert_eq!(ty, Ty::Prim(telvax_hir::Prim::Timestamp));
    assert_eq!(paths, vec!["std::time::sub".to_string()]);
}

#[test]
fn rfc0040_duration_arithmetic_keeps_the_named_type() {
    for (op, name) in [("+", "duration_add"), ("-", "duration_sub")] {
        let src = format!(
            "fn f(a: std.time.Duration, b: std.time.Duration) -> std.time.Duration:\n    a {op} b\n"
        );
        let (ty, paths, _) = time_tail(&src);
        assert_eq!(ty, Ty::Named("Duration".to_string()));
        assert_eq!(paths, vec![format!("std::time::{name}")], "{src}");
    }
}

#[test]
fn rfc0040_comparisons_of_time_values_are_bools() {
    assert_clean(
        r#"
fn f(a: Date, b: Date, t: Timestamp, x: std.time.Duration, y: std.time.Duration) -> Bool:
    a < b and t >= t and x == y and x != y
"#,
    );
    let (ty, paths, _) = time_tail("fn f(a: Date, b: Date) -> Bool:\n    a < b\n");
    assert_eq!(ty, Ty::bool());
    assert!(
        paths.is_empty(),
        "comparisons stay in the interpreter: {paths:?}"
    );
}

#[test]
fn rfc0040_unsupported_time_operators_name_both_types() {
    let errs = errors("fn f(d: Date, w: std.time.Duration) -> Date:\n    d + w\n");
    assert!(
        errs.iter()
            .any(|e| e.contains("`+`") && e.contains("Date") && e.contains("Duration")),
        "{errs:#?}"
    );
    let errs = errors("fn f(t: Timestamp, d: Date) -> Bool:\n    t < d\n");
    assert!(
        errs.iter()
            .any(|e| e.contains("`<`") && e.contains("Timestamp") && e.contains("Date")),
        "{errs:#?}"
    );
    let errs = errors("fn f(d: Date) -> Date:\n    d + 1.0\n");
    assert!(
        !errs.is_empty(),
        "a float day count is not an Int: {errs:?}"
    );
}

#[test]
fn from_floats_accepts_float_buffers_and_rejects_other_types() {
    assert_clean(
        "fn f(xs: List[Float], m: List[List[Float]], t: Tensor[f64, 4]) -> Text:\n    std.encoding.hex(std.crypto.sha256(std.bytes.from_floats(xs)))\n    std.encoding.hex(std.crypto.sha256(std.bytes.from_floats(m)))\n    std.encoding.hex(std.crypto.sha256(std.bytes.from_floats(t)))\n    \"\"",
    );
    assert_err(
        "fn f(xs: List[Int]) -> Bytes:\n    std.bytes.from_floats(xs)\n",
        "argument 1 must be a Float",
    );
    assert_err(
        "fn f(x: Text) -> Bytes:\n    std.bytes.from_floats(x)\n",
        "argument 1 must be a Float",
    );
    assert_clean("fn f(x: Float) -> Float:\n    std.math.round_to(x, 9)\n");
    assert_err(
        "fn f(x: Float) -> Float:\n    std.math.round_to(x, \"9\")\n",
        "argument 2 must be an integer",
    );
}

#[test]
fn sort_by_key_accepts_float_and_nullable_keys() {
    assert_clean(
        "type Pair:\n    p: Float\n    k: Text?\nfn f(xs: List[Pair]):\n    xs.sort_by_key(x => x.p)\n    xs.sort_by_key(x => x.k)\n    xs.sort_by((a, b) => a.p < b.p)\n",
    );
    assert_err(
        "fn f(xs: List[List[Int]]):\n    xs.sort_by_key(x => x)\n",
        "the key of `sort_by_key`",
    );
}

#[test]
fn list_add_keeps_element_type_checks() {
    assert_err(
        "fn f() -> List[Float]:\n    var xs: List[Float] = []\n    xs = xs + [\"a\"]\n    xs\n",
        "mismatched types",
    );
}

#[test]
fn rate_limiter_short_syntax_checks() {
    assert_clean(
        "let LIMIT = rate.new(60, 60.0)\n\n\
         async fn work(i: Int) -> Int:\n    \
             rate.acquire(LIMIT)\n    \
             LIMIT.acquire()\n    \
             LIMIT.available()\n    \
             return i\n\n\
         fn main():\n    \
             task.run(task.gather([work(1)]))\n",
    );
}

#[test]
fn prod_core_gcp_batch_and_http_batch_check() {
    assert_clean(
        "let L = rate.limit_global('bw', 60, 60.0)\n\n\
         async fn consume() -> Result[(), Text]:\n    \
             msgs = gcp.pubsub_pull('p', 's', 100)?\n    \
             ids = []\n    \
             rows = []\n    \
             for m in msgs:\n        \
                 ids.push(m.get('ackId').unwrap().as_text().unwrap())\n        \
                 rows.push(m)\n    \
             gcp.bigquery_insert_rows('p', 'd', 't', rows)?\n    \
             gcp.pubsub_ack('p', 's', ids)?\n    \
             return Ok(())\n\n\
         fn main() -> Result:\n    \
             r = gcp.bigquery_query_rows('p', 'select 1')?\n    \
             u = gcs_write_batch('b', r)?\n    \
             h = http.get_batch(['http://a', 'http://b'], {'X-Test': '1'})?\n    \
             L.acquire()\n    \
             time.sleep_until(0)\n    \
             task.run(consume())?\n    \
             return Ok(())\n",
    );
}
