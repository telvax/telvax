//! Both Set execution paths must give the same answer. The fused loop is the interpreter's
//! fast path for membership loops; `set_set_fastpath(false)` runs the same program statement by
//! statement. The programs also exercise keys that stay on the hash path (tuples, structs, enums)
//! and a dense set that grows past the bitmap bound.

use telvax_runtime::{Interp, Value};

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

fn shown(v: Value) -> String {
    format!("{v}")
}

/// The answer with the fused loop, and the answer with the ordinary evaluator.
fn both(src: &str, f: &str, n: i64) -> (String, String) {
    let args = || vec![Value::Int(n)];
    let fast = load(src).call(f, args()).expect("fast path failed");
    let slow_interp = load(src);
    slow_interp.set_set_fastpath(false);
    let slow = slow_interp.call(f, args()).expect("generic path failed");
    (shown(fast), shown(slow))
}

#[test]
fn fused_membership_loops_match_the_generic_path() {
    let src = r#"
fn work(n: Int) -> Text:
    let s: Set[Int] = {}
    var i = 0
    while i < n:
        s.insert(i)
        i += 1
    var found = 0
    i = 0
    while i < n:
        if s.contains(i):
            found += 1
        i += 1
    let evens: Set[Int] = {}
    i = 0
    while i < n:
        if i % 2 == 0:
            evens.insert(i)
        i += 1
    let both = s.union(evens)
    let common = s.intersection(evens)
    let diff = s.difference(evens)
    f"{found} {s.len()} {evens.len()} {both.len()} {common.len()} {diff.len()} {diff.to_list()}"
"#;
    for n in [0, 1, 2, 7, 200] {
        let (fast, slow) = both(src, "work", n);
        assert_eq!(fast, slow, "n = {n}");
    }
    // The checksum is the one a reader expects, not just the same on both paths.
    assert_eq!(both(src, "work", 6).0, "6 6 3 6 3 3 [1, 3, 5]");
}

#[test]
fn fused_loops_obey_the_same_key_rules() {
    let src = r#"
enum Color:
    Red
    Green

type Pair:
    a: Int
    b: Int

fn work(n: Int) -> Text:
    let tuples: Set[(Int, Int)] = {}
    var i = 0
    while i < n:
        tuples.insert((i, i + 1))
        i += 1
    let pairs: Set[Pair] = set()
    i = 0
    while i < n:
        pairs.insert(Pair(a: i, b: i))
        i += 1
    let colors: Set[Color] = set()
    colors.insert(Color.Red)
    colors.insert(Color.Green)
    colors.insert(Color.Red)
    f"{tuples.len()} {pairs.len()} {colors.len()} {tuples.to_list()} {colors.to_list()}"
"#;
    for n in [0, 1, 5, 50] {
        let (fast, slow) = both(src, "work", n);
        assert_eq!(fast, slow, "n = {n}");
    }
}

#[test]
fn a_dense_set_keeps_its_order_after_it_grows_past_the_bitmap() {
    let src = r#"
fn work(n: Int) -> Text:
    let s: Set[Int] = {}
    var i = 0
    while i < n:
        s.insert(i)
        i += 1
    s.insert(1_099_511_627_776)
    s.remove(1)
    let u = s.union({1_099_511_627_776, 2})
    let v = s.intersection({0, 2, 3})
    let w = s.difference({0, 2, 3})
    f"{s.len()} {s.contains(1)} {s.contains(2)} {u.len()} {v.len()} {w.len()} {v.to_list()}"
"#;
    for n in [0, 1, 4, 100] {
        let (fast, slow) = both(src, "work", n);
        assert_eq!(fast, slow, "n = {n}");
    }
}
