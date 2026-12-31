//! The text of the standard library reference (`docs/reference/std.md`).
//!
//! The functions and types are in `stdlib.rs`; this file says what each one does. A test
//! (`tests/reference.rs`) fails when an item has no entry here, when an entry names an item that does
//! not exist, and when `docs/reference/std.md` is not what [`reference_markdown`] writes.
//!
//! The signatures of the methods come from the tables in `stdlib.rs`. The signatures of the functions are
//! written here, because the type checker computes them with code.

use crate::stdlib;

/// One function: its path (`std::text::trim`), how it is written, and what it does.
#[derive(Debug)]
pub struct FunctionDoc {
    pub path: &'static str,
    pub signature: &'static str,
    pub summary: &'static str,
}

const fn f(path: &'static str, signature: &'static str, summary: &'static str) -> FunctionDoc {
    FunctionDoc {
        path,
        signature,
        summary,
    }
}

/// What a module is for, in the order the reference lists them.
pub const MODULES: &[(&str, &str)] = &[
    (
        "text",
        "Functions on `Text`. The same operations exist as methods (`s.trim()`).",
    ),
    (
        "string",
        "Deprecated: its functions are in `std.text` (`std.text.join`, `slice`, `repeat`). Edition 2027-preview removes it, and `telvax migrate` rewrites a program.",
    ),
    (
        "math",
        "Numbers. An `Int` argument gives an `Int` where that makes sense; a `Float` anywhere gives a `Float`.",
    ),
    (
        "iter",
        "Lists: `map`, `filter`, `fold` and the rest. Every function here is also a method of `List` (`xs.map(f)`).",
    ),
    (
        "map",
        "Building a `Map[K, V]`. The methods of a map (`insert`, `get`, ...) are listed under Methods.",
    ),
    (
        "option",
        "Function forms of the methods of `T?`. `o.map(f)` and `std.option.map(o, f)` are the same call.",
    ),
    (
        "result",
        "Function forms of the methods of `Result[T, E]`. `r.map(f)` and `std.result.map(r, f)` are the same call.",
    ),
    (
        "tensor",
        "Tensors. Shapes are checked before the program runs. Every function here is also a method (`a.matmul(b)`).",
    ),
    (
        "image",
        "JPEG and PNG images as `Tensor[f32, H, W, 3]` of RGB pixels in `0..=1`, with bilinear resizing and per-channel normalization. `load` needs the `fs.read` permission; `decode` takes bytes already in memory.",
    ),
    (
        "table",
        "Tables on Arrow. A function that reads data needs the row type written down: `let t: Table[Row] = ...`. Most are also methods of `Table`.",
    ),
    (
        "frame",
        "A dynamic profile of a table: `Table.describe()` gives a `Frame` whose columns are known at run time. `to_json` writes a pandas-like summary and needs the `fs.write` permission.",
    ),
    (
        "task",
        "`Task[T]`, what an `async fn` gives. `await` runs one; these run several.",
    ),
    (
        "time",
        "Clock and waiting, dates, durations and time zones.",
    ),
    ("set", "Sets of unique values (`Set[T]`)."),
    ("cache", "A map with a size limit and an expiry."),
    (
        "random",
        "Random values from the operating system (`uuid`, `int`), and `Generator`, a generator with a seed that gives the same numbers every time.",
    ),
    (
        "model",
        "Saving a trained model (its weights and its fitted preprocessing, any struct of them) to a safetensors file, and loading it back as the type the program names. Loading never runs anything from the file.",
    ),
    (
        "ml",
        "What goes around a model on a table: train/test splits, metrics, and preprocessing steps fitted on the training rows only (`Scaler`, `LabelEncoder`, `Features`). The numbers are scikit-learn's.",
    ),
    (
        "nn",
        "Training small networks on `Tensor[f32, ..]`: a reverse-mode tape, layers, losses, SGD and Adam. Shapes are checked before the program runs; a trained model is a tuple of tensors that `std.model` can save.",
    ),
    (
        "sparse",
        "`Sparse`, a matrix of `f32` where only the values that are not zero are stored (compressed sparse rows), for text features and other wide data.",
    ),
    (
        "vecstore",
        "`VecStore[D, Row]`, a local store of `f32` vectors of dimension `D` with a struct of scalar fields as metadata. Insert, search top-k with an optional metadata filter, remove by id, and save to / load from a safetensors file. It needs no remote service and no capability to be built or queried.",
    ),
    (
        "io",
        "Writing to the standard output and the standard error, and reading the standard input.",
    ),
    ("fs", "Files. Needs the `fs.read` / `fs.write` permission."),
    (
        "path",
        "Paths as text: join, split and compare them. They only read the text, never the disk, and need no permission. A path is read as the operating system does (`/` on Linux and macOS).",
    ),
    (
        "env",
        "Environment variables (`get`, which needs the `env` permission) and the words given to the program on the command line (`args`).",
    ),
    (
        "process",
        "The working directory and running other programs. The functions that start programs need the `process` capability and are refused in a service.",
    ),
    (
        "bytes",
        "`Bytes`: a sequence of bytes that does not change, for a file of any kind, a hash or a body. Made from a `Text` here, read from a file by `std.fs.read_bytes`, or by `std.encoding` and `std.crypto`.",
    ),
    (
        "encoding",
        "Bytes as text and back: hexadecimal and base64.",
    ),
    (
        "crypto",
        "Hashes on `Bytes`. They need no capability. For a `Text`, make the bytes with `std.bytes.from_text`.",
    ),
    (
        "plot",
        "Charts as SVG text: give the data and a title, get the image, and write it with `std.fs.write`. The same call gives the same text.",
    ),
    (
        "metrics",
        "Evaluation metrics over numeric columns (`auc`, `f1`, `log_loss`), plus counters the program makes, listed by the server's `/metrics`.",
    ),
    (
        "log",
        "Log lines in the format and at the level of `telvax serve`.",
    ),
    ("json", "JSON text."),
    ("test", "Assertions and mocks for `telvax test`."),
    ("debug", "Printing while a program is being written."),
    ("dist", "Running calls on other threads or machines."),
    (
        "http",
        "HTTP status values for `@endpoint` functions, and `std.http.client`, to make requests: `get`, `head`, `delete`, `post` and `put`.",
    ),
    (
        "ai",
        "Embeddings and language models. Without `--live` they are offline stand-ins that need no network.",
    ),
    (
        "db",
        "A vector database. Without `--live` it is a store in memory.",
    ),
];

pub const FUNCTIONS: &[FunctionDoc] = &[
    // ---- image (#532)
    f(
        "std::image::load",
        "std.image.load(path: Text) -> Result[Tensor[f32, H, W, 3], Text]",
        "Decodes a JPEG or PNG file into RGB pixels as `f32` in `0..=1`, with shape `[height, width, 3]`. The format is sniffed from the bytes, not the file name; EXIF rotation is applied and an alpha channel is dropped. Needs the `fs.read` permission. A missing, corrupt, unsupported or over-100-MB file gives an `Err` naming the path.",
    ),
    f(
        "std::image::decode",
        "std.image.decode(bytes: Bytes) -> Result[Tensor[f32, H, W, 3], Text]",
        "The same decoding as `std.image.load`, from bytes already in memory (for example an uploaded file), with no capability needed. Corrupt, unsupported or over-100-MB bytes give an `Err` naming the bytes.",
    ),
    f(
        "std::image::resize",
        "std.image.resize(t: Tensor[f32, H, W, 3], width: Int, height: Int) -> Tensor[f32, height, width, 3]",
        "Resizes an image tensor with bilinear sampling, pixel-centre aligned. Both dimensions must be positive and the channel count must stay 3; a bad dimension is an error naming the argument.",
    ),
    f(
        "std::image::normalize",
        "std.image.normalize(t: Tensor[f32, H, W, 3], mean: List[Float], std: List[Float]) -> Tensor[f32, H, W, 3]",
        "Applies `(t - mean[c]) / std[c]` to each channel `c`. Both lists need three values: finite means and positive, finite standard deviations; a bad list is an error naming the argument.",
    ),
    // ---- text
    f(
        "std::text::clean_whitespace",
        "std.text.clean_whitespace(text: Text) -> Text",
        "Replaces every run of whitespace (spaces, tabs, new lines) with one space and removes it at both ends.",
    ),
    f(
        "std::text::trim",
        "std.text.trim(text: Text) -> Text",
        "Removes whitespace at both ends.",
    ),
    f(
        "std::text::lowercase",
        "std.text.lowercase(text: Text) -> Text",
        "The text in lower case.",
    ),
    f(
        "std::text::uppercase",
        "std.text.uppercase(text: Text) -> Text",
        "The text in upper case.",
    ),
    f(
        "std::text::truncate",
        "std.text.truncate(text: Text, n: Int) -> Text",
        "The first `n` characters. A shorter text is returned whole.",
    ),
    f(
        "std::text::normalize",
        "std.text.normalize(text: Text, form: Text) -> Text",
        "Writes the text in a Unicode normalization form: `\"NFC\"`, `\"NFD\"`, `\"NFKC\"` or `\"NFKD\"`. Any other `form` is an error. `\"NFKD\"` splits an accented letter into the letter and a combining mark.",
    ),
    f(
        "std::text::strip_accents",
        "std.text.strip_accents(text: Text) -> Text",
        "The text without accents and other combining marks: `\"ação\"` becomes `\"acao\"`.",
    ),
    f(
        "std::text::remove_chars",
        "std.text.remove_chars(text: Text, chars: Text) -> Text",
        "The text without every character that appears in `chars`.",
    ),
    f(
        "std::text::matches",
        "std.text.matches(text: Text, pattern: Text) -> Bool",
        "Whether the pattern (a regular expression) matches anywhere in the text. An invalid pattern is an error.",
    ),
    f(
        "std::text::find",
        "std.text.find(text: Text, pattern: Text) -> Text?",
        "The first part of the text that the pattern matches, or `None`.",
    ),
    f(
        "std::text::find_all",
        "std.text.find_all(text: Text, pattern: Text) -> List[Text]",
        "Every part of the text that the pattern matches, left to right, without overlaps.",
    ),
    f(
        "std::text::replace_all",
        "std.text.replace_all(text: Text, pattern: Text, with: Text) -> Text",
        "The text with every match replaced by `with`, where `$1` is the first group and `${name}` a named group.",
    ),
    f(
        "std::text::split",
        "std.text.split(text: Text, sep: Text) -> List[Text]",
        "Cuts the text at every `sep`. An empty `sep` is an error.",
    ),
    f(
        "std::text::to_text",
        "std.text.to_text(value) -> Text",
        "Any value as text, the way `print` shows it.",
    ),
    f(
        "std::text::format",
        "std.text.format(value, spec: Text) -> Text",
        "Formats a value with a format spec, the part after `:` in an f-string: `.2f`, `>8`, `05d`, `+.1e`, `,`.",
    ),
    f(
        "std::text::join",
        "std.text.join(items: List[T], sep: Text) -> Text",
        "Shows every item as text and joins them with `sep`.",
    ),
    f(
        "std::text::slice",
        "std.text.slice(text: Text, start: Int, end: Int) -> Text",
        "The characters from `start` up to, not including, `end`. A negative index counts from the end; an index past the end stops at the end; `start` after `end` gives an empty text.",
    ),
    f(
        "std::text::repeat",
        "std.text.repeat(text: Text, n: Int) -> Text",
        "The text `n` times. A negative `n` is an error.",
    ),
    // ---- string
    f(
        "std::string::join",
        "std.string.join(items: List[T], sep: Text) -> Text",
        "Deprecated: write `std.text.join`, the same function. Edition 2027-preview removes `std.string`, and `telvax migrate` rewrites it.",
    ),
    f(
        "std::string::slice",
        "std.string.slice(text: Text, start: Int, end: Int) -> Text",
        "Deprecated: write `std.text.slice`, the same function. Edition 2027-preview removes `std.string`.",
    ),
    f(
        "std::string::repeat",
        "std.string.repeat(text: Text, n: Int) -> Text",
        "Deprecated: write `std.text.repeat`, the same function. Edition 2027-preview removes `std.string`.",
    ),
    // ---- math
    f(
        "std::math::pow",
        "std.math.pow(base, exp)",
        "`base` to the power `exp`. Two integers give an `Int` (an overflow or a negative exponent is an error: write `2.0 ** -1`); otherwise a `Float`.",
    ),
    f(
        "std::math::floor_div",
        "std.math.floor_div(a, b)",
        "Division rounded down, so `floor_div(-7, 2)` is `-4`. Division by zero is an error.",
    ),
    f(
        "std::math::min",
        "std.math.min(a, b)",
        "The smaller of two numbers, or of two `Text` values (compared character by character).",
    ),
    f(
        "std::math::max",
        "std.math.max(a, b)",
        "The larger of two numbers, or of two `Text` values (compared character by character).",
    ),
    f(
        "std::math::abs",
        "std.math.abs(x)",
        "The absolute value. The smallest `Int` has none, which is an error.",
    ),
    f(
        "std::math::sqrt",
        "std.math.sqrt(x) -> Float",
        "The square root.",
    ),
    f(
        "std::math::ln",
        "std.math.ln(x) -> Float",
        "The natural logarithm. It follows IEEE 754: `ln(0)` is `-inf` and the logarithm of a negative number is `NaN`; neither is an error.",
    ),
    f(
        "std::math::log2",
        "std.math.log2(x) -> Float",
        "The base 2 logarithm. `log2(0)` is `-inf` and a negative number gives `NaN`, as for `ln`.",
    ),
    f(
        "std::math::log10",
        "std.math.log10(x) -> Float",
        "The base 10 logarithm. `log10(0)` is `-inf` and a negative number gives `NaN`, as for `ln`.",
    ),
    f(
        "std::math::exp",
        "std.math.exp(x) -> Float",
        "`e` raised to `x`. It is `inf` when the result does not fit in a `Float`, not an error.",
    ),
    f(
        "std::math::sin",
        "std.math.sin(x) -> Float",
        "The sine of an angle in radians.",
    ),
    f(
        "std::math::cos",
        "std.math.cos(x) -> Float",
        "The cosine of an angle in radians.",
    ),
    f(
        "std::math::tan",
        "std.math.tan(x) -> Float",
        "The tangent of an angle in radians.",
    ),
    f(
        "std::math::atan2",
        "std.math.atan2(y, x) -> Float",
        "The angle in radians, from `-pi` to `pi`, of the point `(x, y)`: the arc tangent of `y / x` in the right quadrant. `atan2(0.0, 0.0)` is `0.0`.",
    ),
    f(
        "std::math::asin",
        "std.math.asin(x) -> Float",
        "The arc sine, in radians from `-pi / 2` to `pi / 2`. Outside `[-1, 1]` it is `NaN`.",
    ),
    f(
        "std::math::acos",
        "std.math.acos(x) -> Float",
        "The arc cosine, in radians from `0` to `pi`. Outside `[-1, 1]` it is `NaN`.",
    ),
    f(
        "std::math::atan",
        "std.math.atan(x) -> Float",
        "The arc tangent, in radians from `-pi / 2` to `pi / 2`.",
    ),
    f(
        "std::math::sinh",
        "std.math.sinh(x) -> Float",
        "The hyperbolic sine.",
    ),
    f(
        "std::math::cosh",
        "std.math.cosh(x) -> Float",
        "The hyperbolic cosine.",
    ),
    f(
        "std::math::tanh",
        "std.math.tanh(x) -> Float",
        "The hyperbolic tangent.",
    ),
    f(
        "std::math::cbrt",
        "std.math.cbrt(x) -> Float",
        "The cube root. It is negative for a negative `x`, unlike `x ** (1.0 / 3.0)`.",
    ),
    f(
        "std::math::hypot",
        "std.math.hypot(x, y) -> Float",
        "The length of the hypotenuse `sqrt(x*x + y*y)`, without overflowing on large values.",
    ),
    f(
        "std::math::clamp",
        "std.math.clamp(x, lo, hi)",
        "`x` restricted to `[lo, hi]`: `lo` when it is below, `hi` when it is above, otherwise `x`. Three `Int`s give an `Int` and a `Float` anywhere gives a `Float`. `lo` above `hi` is an error; a `NaN` value stays `NaN`.",
    ),
    f(
        "std::math::sign",
        "std.math.sign(x)",
        "`-1`, `0` or `1` for an `Int`; `-1.0`, `0.0` or `1.0` for a `Float`. A `NaN` value stays `NaN`.",
    ),
    f(
        "std::math::gcd",
        "std.math.gcd(a: Int, b: Int) -> Int",
        "The greatest common divisor, never negative; `gcd(0, 0)` is `0`. The magnitude of `i64::MIN` does not fit in an `Int` and is an error.",
    ),
    f(
        "std::math::lcm",
        "std.math.lcm(a: Int, b: Int) -> Int",
        "The least common multiple, never negative. An overflow is an error.",
    ),
    f(
        "std::math::factorial",
        "std.math.factorial(n: Int) -> Int",
        "`n!` for a whole number that is not negative. An overflow is an error; `factorial(20)` is the largest value that fits in an `Int`.",
    ),
    f(
        "std::math::binom",
        "std.math.binom(n: Int, k: Int) -> Int",
        "The binomial coefficient, the number of ways to choose `k` items from `n`. It is `0` when `k > n`; negative arguments and an overflow are errors.",
    ),
    f(
        "std::math::is_nan",
        "std.math.is_nan(x) -> Bool",
        "Whether `x` is `NaN`, the result of an undefined float operation.",
    ),
    f(
        "std::math::is_inf",
        "std.math.is_inf(x) -> Bool",
        "Whether `x` is positive or negative infinity. `NaN` is not infinity.",
    ),
    f(
        "std::math::pi",
        "std.math.pi() -> Float",
        "The number pi, the ratio of a circle to its diameter (`3.141592653589793`).",
    ),
    f(
        "std::math::e",
        "std.math.e() -> Float",
        "Euler's number, the base of the natural logarithm (`2.718281828459045`).",
    ),
    f(
        "std::math::tau",
        "std.math.tau() -> Float",
        "The number tau, one full turn in radians (`6.283185307179586`), twice `pi`.",
    ),
    f(
        "std::math::inf",
        "std.math.inf() -> Float",
        "Positive infinity, for example the result of `1.0 / 0.0`.",
    ),
    f(
        "std::math::nan",
        "std.math.nan() -> Float",
        "`NaN`, the result of an undefined float operation such as `0.0 / 0.0`.",
    ),
    f(
        "std::math::ln_gamma",
        "std.math.ln_gamma(x) -> Float",
        "The natural logarithm of the absolute value of the gamma function, so `ln_gamma(5)` is `ln(24)`. It does not overflow for large `x`, as `ln(gamma(x))` would. At `0` and the negative whole numbers, where the gamma function has a pole, it is `inf`. Accurate to about 1e-13.",
    ),
    f(
        "std::math::digamma",
        "std.math.digamma(x) -> Float",
        "The digamma function, the derivative of `ln_gamma`: `digamma(1)` is minus the Euler-Mascheroni constant. At `0` and the negative whole numbers it is `NaN`. Accurate to about 1e-13.",
    ),
    f(
        "std::math::floor",
        "std.math.floor(x) -> Float",
        "The largest whole number not above `x`, as a `Float`.",
    ),
    f(
        "std::math::ceil",
        "std.math.ceil(x) -> Float",
        "The smallest whole number not below `x`, as a `Float`.",
    ),
    f(
        "std::math::round",
        "std.math.round(x) -> Float",
        "The nearest whole number, as a `Float`. Halves round away from zero.",
    ),
    f(
        "std::math::round_to",
        "std.math.round_to(x: Float, decimals: Int) -> Float",
        "Rounds `x` to `decimals` decimal places with ties to even (NumPy's `np.round`), keeping `-0.0` and non-finite values. Use it before `std.bytes.from_floats` when hashing predictions rounded to 9 decimals.",
    ),
    f(
        "std::math::to_float",
        "std.math.to_float(x) -> Float",
        "A number as a `Float`.",
    ),
    f(
        "std::math::to_int",
        "std.math.to_int(x) -> Int",
        "A number as an `Int`, dropping the fraction (toward zero). `NaN` and infinity are errors.",
    ),
    f(
        "std::math::checked_add",
        "std.math.checked_add(a: Int, b: Int) -> Int?\nstd.math.wrapping_add(a: Int, b: Int) -> Int\nstd.math.saturating_add(a: Int, b: Int) -> Int",
        "Addition that reports the result in an option, wraps around the integer's size, or saturates at its largest and smallest values. The same three forms exist for `sub`, `mul`, `div` and `rem` (`checked_sub` / `wrapping_sub` / `saturating_sub`, and so on). `div` and `rem` by zero are `None` when checked and an error otherwise. A `None` means the exact result did not fit in the type; an ordinary `+` is still an error on overflow.",
    ),
    f(
        "std::math::checked_sub",
        "std.math.checked_sub(a: Int, b: Int) -> Int?",
        "The difference in an option, `None` when it does not fit.",
    ),
    f(
        "std::math::checked_mul",
        "std.math.checked_mul(a: Int, b: Int) -> Int?",
        "The product in an option, `None` when it does not fit.",
    ),
    f(
        "std::math::checked_div",
        "std.math.checked_div(a: Int, b: Int) -> Int?",
        "The quotient in an option; a zero divisor gives `None`.",
    ),
    f(
        "std::math::checked_rem",
        "std.math.checked_rem(a: Int, b: Int) -> Int?",
        "The remainder in an option; a zero divisor gives `None`.",
    ),
    f(
        "std::math::wrapping_add",
        "std.math.wrapping_add(a: Int, b: Int) -> Int",
        "Addition that wraps around the integer's size.",
    ),
    f(
        "std::math::wrapping_sub",
        "std.math.wrapping_sub(a: Int, b: Int) -> Int",
        "Subtraction that wraps around the integer's size.",
    ),
    f(
        "std::math::wrapping_mul",
        "std.math.wrapping_mul(a: Int, b: Int) -> Int",
        "Multiplication that wraps around the integer's size.",
    ),
    f(
        "std::math::wrapping_div",
        "std.math.wrapping_div(a: Int, b: Int) -> Int",
        "Division by a non-zero number; a zero divisor is an error.",
    ),
    f(
        "std::math::wrapping_rem",
        "std.math.wrapping_rem(a: Int, b: Int) -> Int",
        "The remainder of division by a non-zero number; a zero divisor is an error.",
    ),
    f(
        "std::math::saturating_add",
        "std.math.saturating_add(a: Int, b: Int) -> Int",
        "Addition that stops at the largest or smallest value of the integer.",
    ),
    f(
        "std::math::saturating_sub",
        "std.math.saturating_sub(a: Int, b: Int) -> Int",
        "Subtraction that stops at the largest or smallest value of the integer.",
    ),
    f(
        "std::math::saturating_mul",
        "std.math.saturating_mul(a: Int, b: Int) -> Int",
        "Multiplication that stops at the largest or smallest value of the integer.",
    ),
    // ---- iter
    f(
        "std::iter::map",
        "std.iter.map(items: List[T], f: (T) -> U) -> List[U]",
        "A list of `f` applied to every item.",
    ),
    f(
        "std::iter::filter",
        "std.iter.filter(items: List[T], keep: (T) -> Bool) -> List[T]",
        "The items for which `keep` is true, in order.",
    ),
    f(
        "std::iter::any",
        "std.iter.any(items: List[T], f: (T) -> Bool) -> Bool",
        "Whether `f` is true for at least one item.",
    ),
    f(
        "std::iter::all",
        "std.iter.all(items: List[T], f: (T) -> Bool) -> Bool",
        "Whether `f` is true for every item.",
    ),
    f(
        "std::iter::find",
        "std.iter.find(items: List[T], f: (T) -> Bool) -> T?",
        "The first item for which `f` is true, or `None`.",
    ),
    f(
        "std::iter::for_each",
        "std.iter.for_each(items: List[T], f: (T) -> ())",
        "Calls `f` on every item, in order.",
    ),
    f(
        "std::iter::fold",
        "std.iter.fold(items: List[T], init: A, f: (A, T) -> A) -> A",
        "Starts with `init` and replaces it with `f(acc, item)` for every item.",
    ),
    f(
        "std::iter::enumerate",
        "std.iter.enumerate(items: List[T]) -> List[(Int, T)]",
        "Pairs every item with its position, counting from 0.",
    ),
    f(
        "std::iter::zip",
        "std.iter.zip(a: List[T], b: List[U]) -> List[(T, U)]",
        "Pairs the items of two lists. It stops at the end of the shorter one.",
    ),
    f(
        "std::iter::sum",
        "std.iter.sum(items: List[N]) -> N",
        "The sum of a list of numbers: 0 for an empty list, a `Float` if any item is one. Float sums use the deterministic pairwise f64 accumulation contract of RFC 0050 (#635): contiguous blocks of 128 summed left-to-right, then pairwise-combined block totals. An `Int` overflow is an error.",
    ),
    f(
        "std::iter::min",
        "std.iter.min(items: List[T]) -> T?",
        "The smallest number or text, or `None` for an empty list.",
    ),
    f(
        "std::iter::max",
        "std.iter.max(items: List[T]) -> T?",
        "The largest number or text, or `None` for an empty list.",
    ),
    f(
        "std::iter::skip",
        "std.iter.skip(items: List[T], n: Int) -> List[T]",
        "The list without its first `n` items.",
    ),
    f(
        "std::iter::take",
        "std.iter.take(items: List[T], n: Int) -> List[T]",
        "At most the first `n` items.",
    ),
    f(
        "std::iter::count",
        "std.iter.count(items: List[T]) -> u64\nstd.iter.count(items: List[T], f: (T) -> Bool) -> u64",
        "The number of items, or with `f` how many of them make `f` true (the method `xs.count(f)`).",
    ),
    f(
        "std::iter::insert",
        "std.iter.insert(items: List[T], i: Int, x: T)",
        "Puts `x` at position `i`, moving the items after it. An index past the end or a negative one is an error. `xs.insert(0, x)`.",
    ),
    f(
        "std::iter::remove",
        "std.iter.remove(items: List[T], i: Int) -> T?",
        "Removes the item at `i` and gives it, or `None` when `i` is out of bounds.",
    ),
    f(
        "std::iter::append",
        "std.iter.append(items: List[T], other: List[T])",
        "Adds every item of `other` to the end of `items`. `push_all` is the same function; `extend` is a keyword in Telvax and cannot be a method name. `xs.append(ys)`.",
    ),
    f(
        "std::iter::push_all",
        "std.iter.push_all(items: List[T], other: List[T])",
        "The same as `std.iter.append`.",
    ),
    f(
        "std::iter::compact",
        "std.iter.compact(xs: List[T?]) -> List[T]",
        "The `Some` values of a list of optional values, in order, unwrapped. Use it on a nullable column of a table read from CSV or Parquet before calling numeric methods such as `mean`.",
    ),
    f(
        "std::iter::unique",
        "std.iter.unique(items: List[T]) -> List[T]",
        "The items with duplicates removed, keeping the first occurrence of each.",
    ),
    f(
        "std::iter::flat_map",
        "std.iter.flat_map(items: List[T], f: (T) -> List[U]) -> List[U]",
        "Applies `f` to every item and joins the lists it gives, in order.",
    ),
    f(
        "std::iter::group_by",
        "std.iter.group_by(items: List[T], f: (T) -> K) -> Map[K, List[T]]",
        "Groups the items by `f(item)`: each key maps to the items that produced it, in order. A key is a `Text`, an integer, a `Bool`, an enum, a tuple or a struct whose fields are themselves keys; a `Float` is not a key.",
    ),
    f(
        "std::iter::sort_by",
        "std.iter.sort_by(items: List[T], before: (T, T) -> Bool)",
        "Sorts in place; `before(a, b)` is true when `a` comes before `b`. The sort is stable, and ties keep the original order. Simple comparisons (field paths compared with `<`, `<=`, `>`, `>=`) run through a native Rust comparator with keys extracted once per item; other predicates fall back to the interpreted comparator.",
    ),
    f(
        "std::iter::sort_by_key",
        "std.iter.sort_by_key(items: List[T], f: (T) -> K)",
        "Sorts in place by `f(item)`, with the natural order of numbers (including `Float`), text, booleans and enum variants; nullable keys sort last. Floats use `-0.0 == 0.0` with NaN last. The sort is stable, with ties broken by input index, and simple key functions (field access, arithmetic, `int`) are evaluated natively without an interpreter callback per item.",
    ),
    f(
        "std::iter::index_of",
        "std.iter.index_of(items: List[T], x: T) -> u64?",
        "The position of the first item equal to `x`, or `None`.",
    ),
    f(
        "std::iter::chunks",
        "std.iter.chunks(items: List[T], n: Int) -> List[List[T]]",
        "Splits the list into lists of at most `n` items; the last one can be shorter. A size of 0 is an error.",
    ),
    f(
        "std::iter::windows",
        "std.iter.windows(items: List[T], n: Int) -> List[List[T]]",
        "Every run of `n` consecutive items, overlapping. A shorter list gives no windows; a size of 0 is an error.",
    ),
    f(
        "std::iter::min_by",
        "std.iter.min_by(items: List[T], f: (T) -> K) -> T?",
        "The item with the smallest `f(item)`, or `None` for an empty list. Ties keep the first item.",
    ),
    f(
        "std::iter::max_by",
        "std.iter.max_by(items: List[T], f: (T) -> K) -> T?",
        "The item with the largest `f(item)`, or `None` for an empty list. Ties keep the first item.",
    ),
    f(
        "std::iter::slice",
        "std.iter.slice(items: List[T], start: Int, end: Int) -> List[T]",
        "The items from `start` up to, not including, `end`, with the index rules of `std.text.slice`.",
    ),
    f(
        "std::iter::concat",
        "std.iter.concat(a: List[T], b: List[T]) -> List[T]",
        "A new list with the items of `a` and then those of `b`.",
    ),
    f(
        "std::iter::range",
        "std.iter.range(end: Int) -> List[Int]\nstd.iter.range(start: Int, end: Int) -> List[Int]",
        "The integers from `start` (0 if omitted) up to, not including, `end`.",
    ),
    f(
        "std::iter::len",
        "std.iter.len(value: T) -> u64",
        "The number of items of a `List`, `Map`, `Set`, `Tuple`, `Text`, `Table` or `Tensor`; `len(x)` needs no prefix. Text length is bytes, as in `Text.len`.",
    ),
    f(
        "std::collect",
        "std.collect(items: List[T]) -> List[T]",
        "Returns the list it is given.",
    ),
    // ---- map
    f(
        "std::map::new",
        "std.map.new() -> Map[K, V]",
        "An empty map. The key and value types come from the annotation: `let m: Map[Text, Int] = {}`.",
    ),
    f(
        "std::map::from_entries",
        "std.map.from_entries(entries: List[(K, V)]) -> Map[K, V]",
        "A map from `(key, value)` pairs. A key is a `Text`, an integer, a `Bool`, an enum, a tuple or a struct whose fields are themselves keys; a `Float` is not a key. Two equal keys compare by value, so `(1, 2)` is a key for a grid. A later pair replaces an earlier one with the same key.",
    ),
    f(
        "std::map::get_or",
        "std.map.get_or(m: Map[K, V], key: K, default: V) -> V",
        "The value at `key`, or `default` when it is absent. `m.get_or(\"a\", 0)`.",
    ),
    f(
        "std::map::update",
        "std.map.update(m: Map[K, V], key: K, f: (V?) -> V?)",
        "Calls `f` with the current value in an option. A `Some(v)` replaces it; a `None` removes the key. This counts words without a separate `get` and `insert`: `m.update(word, |v| Some(v.unwrap_or(0) + 1))`.",
    ),
    // ---- set
    f(
        "std::set::new",
        "std.set.new() -> Set[T]",
        "An empty set. The element type comes from the annotation: `let s: Set[Text] = std.set.new()`. Elements have the types a `Map` key has.",
    ),
    f(
        "std::set::from_items",
        "std.set.from_items(items: List[T]) -> Set[T]",
        "A set of the items of a list, with duplicates removed and the same order as `to_list`: the order of `Map` keys.",
    ),
    f(
        "std::set::insert",
        "std.set.insert(s: Set[T], item: T) -> Set[T]",
        "The set with `item` added. Copies share the storage, so this changes `s` too, as `Map.insert` does.",
    ),
    f(
        "std::set::insert_all",
        "std.set.insert_all(s: Set[T], items: List[T]) -> Set[T]",
        "Adds every item of the list in one call. The loop runs in the runtime instead of the interpreter, which is the way to build a large set; `s.insert_all(items)`.",
    ),
    f(
        "std::set::remove",
        "std.set.remove(s: Set[T], item: T) -> Set[T]",
        "The set with `item` taken away; an item that is not there changes nothing.",
    ),
    f(
        "std::set::contains",
        "std.set.contains(s: Set[T], item: T) -> Bool",
        "Whether the item is in the set. `item in s` writes the same check.",
    ),
    f(
        "std::set::contains_all",
        "std.set.contains_all(s: Set[T], items: List[T]) -> List[Bool]",
        "Whether each item of the list is in the set, in the same order, checked in one runtime call; `s.contains_all(items)`.",
    ),
    f(
        "std::set::count_present",
        "std.set.count_present(s: Set[T], items: List[T]) -> u64",
        "How many of the items are in the set, counted in one runtime call; `s.count_present(items)`.",
    ),
    f(
        "std::set::len",
        "std.set.len(s: Set[T]) -> u64",
        "The number of different items.",
    ),
    f(
        "std::set::is_empty",
        "std.set.is_empty(s: Set[T]) -> Bool",
        "Whether the set has no items.",
    ),
    f(
        "std::set::to_list",
        "std.set.to_list(s: Set[T]) -> List[T]",
        "The items as a list, in the deterministic order of `Map` keys; `for x in s` iterates that list.",
    ),
    f(
        "std::set::union",
        "std.set.union(a: Set[T], b: Set[T]) -> Set[T]",
        "The items in either set. Both sets are unchanged.",
    ),
    f(
        "std::set::intersection",
        "std.set.intersection(a: Set[T], b: Set[T]) -> Set[T]",
        "The items in both sets. Both sets are unchanged.",
    ),
    f(
        "std::set::difference",
        "std.set.difference(a: Set[T], b: Set[T]) -> Set[T]",
        "The items of `a` that are not in `b`. Both sets are unchanged.",
    ),
    f(
        "std::set::is_subset",
        "std.set.is_subset(a: Set[T], b: Set[T]) -> Bool",
        "Whether every item of `a` is in `b`.",
    ),
    // ---- option
    f(
        "std::option::map",
        "std.option.map(o: T?, f: (T) -> U) -> U?",
        "Function form of the `Option` method `map`.",
    ),
    f(
        "std::option::and_then",
        "std.option.and_then(o: T?, f: (T) -> U?) -> U?",
        "Function form of the `Option` method `and_then`.",
    ),
    f(
        "std::option::filter",
        "std.option.filter(o: T?, keep: (T) -> Bool) -> T?",
        "Function form of the `Option` method `filter`.",
    ),
    f(
        "std::option::ok_or",
        "std.option.ok_or(o: T?, error: E) -> Result[T, E]",
        "Function form of the `Option` method `ok_or`.",
    ),
    f(
        "std::option::unwrap_or_else",
        "std.option.unwrap_or_else(o: T?, f: () -> T) -> T",
        "Function form of the `Option` method `unwrap_or_else`.",
    ),
    f(
        "std::option::expect",
        "std.option.expect(o: T?, message: Text) -> T",
        "Function form of the `Option` method `expect`.",
    ),
    // ---- result
    f(
        "std::result::is_ok",
        "std.result.is_ok(r: Result[T, E]) -> Bool",
        "Function form of the `Result` method `is_ok`.",
    ),
    f(
        "std::result::is_err",
        "std.result.is_err(r: Result[T, E]) -> Bool",
        "Function form of the `Result` method `is_err`.",
    ),
    f(
        "std::result::unwrap",
        "std.result.unwrap(r: Result[T, E]) -> T",
        "Function form of the `Result` method `unwrap`.",
    ),
    f(
        "std::result::expect",
        "std.result.expect(r: Result[T, E], message: Text) -> T",
        "Function form of the `Result` method `expect`.",
    ),
    f(
        "std::result::unwrap_or",
        "std.result.unwrap_or(r: Result[T, E], default: T) -> T",
        "Function form of the `Result` method `unwrap_or`.",
    ),
    f(
        "std::result::unwrap_or_else",
        "std.result.unwrap_or_else(r: Result[T, E], f: (E) -> T) -> T",
        "Function form of the `Result` method `unwrap_or_else`.",
    ),
    f(
        "std::result::map",
        "std.result.map(r: Result[T, E], f: (T) -> U) -> Result[U, E]",
        "Function form of the `Result` method `map`.",
    ),
    f(
        "std::result::map_err",
        "std.result.map_err(r: Result[T, E], f: (E) -> F) -> Result[T, F]",
        "Function form of the `Result` method `map_err`.",
    ),
    f(
        "std::result::and_then",
        "std.result.and_then(r: Result[T, E], f: (T) -> Result[U, E]) -> Result[U, E]",
        "Function form of the `Result` method `and_then`.",
    ),
    f(
        "std::result::ok",
        "std.result.ok(r: Result[T, E]) -> T?",
        "Function form of the `Result` method `ok`.",
    ),
    f(
        "std::result::err",
        "std.result.err(r: Result[T, E]) -> E?",
        "Function form of the `Result` method `err`.",
    ),
    // ---- tensor
    f(
        "std::tensor::zeros",
        "std.tensor.zeros() -> Tensor[T, dims]",
        "A tensor of zeros. The element type and shape come from the annotation: `let t: Tensor[f32, 2, 3] = std.tensor.zeros()`.",
    ),
    f(
        "std::tensor::from_vec",
        "std.tensor.from_vec(values: List[T]) -> Tensor[T, dims]",
        "A tensor with the values of a list. The shape comes from the annotation, and the number of values must fit it.",
    ),
    f(
        "std::tensor::from_rows",
        "std.tensor.from_rows(rows: List[List[T]]) -> Tensor[T, R, C]",
        "A matrix with one row per list, when its size is only known as the program runs (`from_vec` takes the size from the annotation). Every row must have the same length. The elements are numbers: `Float` rows give `Tensor[Float, R, C]`, and an annotation `Tensor[f32, R, C]` makes them `f32`.",
    ),
    f(
        "std::tensor::stack",
        "std.tensor.stack(tensors: List[Tensor[f32, ..]]) -> Tensor[f32, N, ..]",
        "One batch from tensors of the same shape: the new first dimension is their number, in list order. The f32 buffers are joined once and kept contiguous, for a model that takes several images in one call (`OnnxModel.run_batch`).",
    ),
    f(
        "std::tensor::reshape",
        "std.tensor.reshape(t: Tensor) -> Tensor[T, dims]",
        "The same elements in another shape, written in the annotation. The number of elements must not change; a mismatch that can be seen before running is a compile error.",
    ),
    f(
        "std::tensor::to_vec",
        "std.tensor.to_vec(t: Tensor[T, dims]) -> List[T]",
        "The elements, row by row, as a list.",
    ),
    f(
        "std::tensor::to_f16",
        "std.tensor.to_f16(t: Tensor) -> Tensor[f16, dims]",
        "Converts a float tensor to packed IEEE 754 binary16 storage, rounding to nearest, ties to even (RFC 0048). Overflow gives infinity, underflow gives subnormals or signed zero. No language-level f16 scalar exists.",
    ),
    f(
        "std::tensor::to_bf16",
        "std.tensor.to_bf16(t: Tensor) -> Tensor[bf16, dims]",
        "Converts a float tensor to packed bfloat16 storage, rounding to nearest, ties to even (RFC 0048). Half-precision arithmetic converts to f32 and rounds once on storage.",
    ),
    f(
        "std::tensor::to_f32",
        "std.tensor.to_f32(t: Tensor) -> Tensor[f32, dims]",
        "Widens a float tensor to `f32` with the same shape. f16 and bf16 to f32 is exact (RFC 0048).",
    ),
    f(
        "std::tensor::to_f64",
        "std.tensor.to_f64(t: Tensor) -> Tensor[Float, dims]",
        "Widens a float tensor to `f64` with the same shape. f16 and bf16 to f64 is exact (RFC 0048).",
    ),
    f(
        "std::tensor::to_device",
        "std.tensor.to_device(t: Tensor[f32, ..]) -> Tensor[f32, ..]",
        "Copies an f32 tensor to the GPU once and keeps it there. Later `std.tensor` calls with this result run their kernels on the device buffer; no operand or intermediate is copied back to the host. Needs a build with the `gpu` feature (#592).",
    ),
    f(
        "std::tensor::to_host",
        "std.tensor.to_host(t: Tensor[f32, ..]) -> Tensor[f32, ..]",
        "The one explicit device-to-host copy of a tensor made by `to_device`. Pass a device tensor to any other API (a model, a table, JSON) only after this call: there is no implicit copy.",
    ),
    f(
        "std::tensor::add",
        "std.tensor.add(a: Tensor, b: Tensor) -> Tensor",
        "Element-wise sum with NumPy-style right-aligned broadcasting and RFC 0048 dtype promotion (f16 + bf16 -> f32; half tensors accumulate in f32 and round once on storage).",
    ),
    f(
        "std::tensor::sub",
        "std.tensor.sub(a: Tensor, b: Tensor) -> Tensor",
        "Element-wise difference with broadcasting and RFC 0048 dtype promotion.",
    ),
    f(
        "std::tensor::mul",
        "std.tensor.mul(a: Tensor, b: Tensor) -> Tensor",
        "Element-wise product with broadcasting and RFC 0048 dtype promotion (not a matrix product: see `matmul`).",
    ),
    f(
        "std::tensor::div",
        "std.tensor.div(a: Tensor, b: Tensor) -> Tensor",
        "Element-wise quotient with broadcasting and RFC 0048 dtype promotion.",
    ),
    f(
        "std::tensor::scale",
        "std.tensor.scale(t: Tensor, k: Float) -> Tensor",
        "Every element times `k`.",
    ),
    f(
        "std::tensor::relu",
        "std.tensor.relu(t: Tensor) -> Tensor",
        "Replaces negative elements with 0.",
    ),
    f(
        "std::tensor::ln",
        "std.tensor.ln(t: Tensor) -> Tensor",
        "The natural logarithm of every element, in the same shape. An element of 0 gives `-inf` and a negative one gives `NaN`, as `std.math.ln` does.",
    ),
    f(
        "std::tensor::exp",
        "std.tensor.exp(t: Tensor) -> Tensor",
        "`e` raised to every element, in the same shape.",
    ),
    f(
        "std::tensor::sigmoid",
        "std.tensor.sigmoid(t: Tensor) -> Tensor",
        "Stable logistic sigmoid for every element: `1 / (1 + exp(-x))` when `x >= 0`, else `exp(x) / (1 + exp(x))` (RFC 0050).",
    ),
    f(
        "std::tensor::asin",
        "std.tensor.asin(t: Tensor) -> Tensor",
        "The arc sine of every element, in the same shape. Outside `[-1, 1]` an element is `NaN`, as `std.math.asin` gives.",
    ),
    f(
        "std::tensor::acos",
        "std.tensor.acos(t: Tensor) -> Tensor",
        "The arc cosine of every element, in the same shape.",
    ),
    f(
        "std::tensor::atan",
        "std.tensor.atan(t: Tensor) -> Tensor",
        "The arc tangent of every element, in the same shape.",
    ),
    f(
        "std::tensor::sinh",
        "std.tensor.sinh(t: Tensor) -> Tensor",
        "The hyperbolic sine of every element, in the same shape.",
    ),
    f(
        "std::tensor::cosh",
        "std.tensor.cosh(t: Tensor) -> Tensor",
        "The hyperbolic cosine of every element, in the same shape.",
    ),
    f(
        "std::tensor::tanh",
        "std.tensor.tanh(t: Tensor) -> Tensor",
        "The hyperbolic tangent of every element, in the same shape.",
    ),
    f(
        "std::tensor::cbrt",
        "std.tensor.cbrt(t: Tensor) -> Tensor",
        "The cube root of every element, in the same shape.",
    ),
    f(
        "std::tensor::sign",
        "std.tensor.sign(t: Tensor) -> Tensor",
        "`-1`, `0` or `1` for every element (`NaN` stays `NaN`), in the same shape.",
    ),
    f(
        "std::tensor::softmax",
        "std.tensor.softmax(t: Tensor, axis: Int = -1, mask: Tensor[Bool, ..]? = None) -> Tensor",
        "Turns every slice along `axis` (last axis by default) into probabilities that sum to 1, using the stable max-subtraction formula and the pairwise sum of RFC 0048. `true` in `mask` blocks a position (sets it to -inf); the mask broadcasts to `t`'s shape. A fully masked slice gives NaN.",
    ),
    f(
        "std::tensor::sum",
        "std.tensor.sum(t: Tensor[T, dims]) -> T\nstd.tensor.sum(t: Tensor[T, dims], axis: Int?, keepdims: Bool = false) -> T | Tensor[T, dims]",
        "The sum of all elements under the deterministic pairwise accumulation contract (RFC 0050, #635; RFC 0048): blocks of 128 in index order, pairwise-combined block totals, in f32 for f16/bf16/f32 and in f64 for f64. With an `Int` axis (positive or negative), reduces along that axis and keeps the reduced axis as size 1 when `keepdims` is true.",
    ),
    f(
        "std::tensor::mean",
        "std.tensor.mean(t: Tensor[T, dims]) -> T\nstd.tensor.mean(t: Tensor[T, dims], axis: Int?, keepdims: Bool = false) -> T | Tensor[T, dims]",
        "The mean of all elements, or along `axis`, using the deterministic pairwise sum of RFC 0050 (#635) in the RFC 0048 accumulator dtype.",
    ),
    f(
        "std::tensor::max",
        "std.tensor.max(t: Tensor[T, dims]) -> T\nstd.tensor.max(t: Tensor[T, dims], axis: Int?, keepdims: Bool = false) -> T | Tensor[T, dims]",
        "The largest element, or the largest along `axis` with `keepdims` support.",
    ),
    f(
        "std::tensor::argmax",
        "std.tensor.argmax(t: Tensor) -> u64\nstd.tensor.argmax(t: Tensor, axis: Int?, keepdims: Bool = false) -> u64 | Tensor[i64, dims]",
        "The flat position of the largest element when the tensor is read row by row (the first one wins a tie), or the argmax along `axis`, returned as an `i64` tensor when a tensor shape results.",
    ),
    f(
        "std::tensor::masked_fill",
        "std.tensor.masked_fill(t: Tensor[d, dims], mask: Tensor[Bool, dims], value: Float) -> Tensor[d, dims]",
        "Replaces elements where `mask` is `true` with `value`; the mask broadcasts to `t`'s shape and `value` is computed in the accumulator and rounded once to `d`.",
    ),
    f(
        "std::tensor::causal_mask",
        "std.tensor.causal_mask(rows: Int, cols: Int, offset: Int = 0) -> Tensor[Bool, rows, cols]",
        "A boolean mask that is `true` at `(i, j)` iff `j > i + offset` (lower triangle including the diagonal is allowed). `true` means blocked.",
    ),
    f(
        "std::tensor::silu",
        "std.tensor.silu(t: Tensor) -> Tensor",
        "Swish / SiLU activation: `x * sigmoid(x)` in the accumulator, rounded once to the element type.",
    ),
    f(
        "std::tensor::gelu",
        "std.tensor.gelu(t: Tensor, approximate: Bool = true) -> Tensor",
        "Gaussian error linear unit. With `approximate = true`: `0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))`; otherwise `0.5*x*(1 + erf(x/sqrt(2)))`.",
    ),
    f(
        "std::tensor::rms_norm",
        "std.tensor.rms_norm(t: Tensor[d, dims], eps: Float, axis: Int = -1, weight: Tensor[d, dims]? = None) -> Tensor[d, dims]",
        "Root-mean-square normalization over `axis`: `rms = sqrt(sum_acc(x^2, axis)/n + eps)` and `y = (x_acc / rms) * weight_acc`, with `eps > 0`. `weight` broadcasts over the reduced axis.",
    ),
    f(
        "std::tensor::layer_norm",
        "std.tensor.layer_norm(t: Tensor[d, dims], eps: Float, axis: Int = -1, weight: Tensor[d, dims]? = None, bias: Tensor[d, dims]? = None) -> Tensor[d, dims]",
        "Layer normalization over `axis` using population variance, PyTorch convention, with `eps > 0`, then optional `weight` and `bias` broadcast over `axis`.",
    ),
    f(
        "std::tensor::standardize",
        "std.tensor.standardize(x: Tensor[f64, N, D], mu: Tensor[f64, D]? = None, sd: Tensor[f64, D]? = None) -> (Tensor[f64, N, D], Tensor[f64, D], Tensor[f64, D])",
        "Column-wise standardization of a `Tensor[f64, N, D]`, returning `(x', mu, sd)`. Without `mu`/`sd`, column means and population standard deviations are computed over the `N` rows with the deterministic pairwise-128 accumulation contract and zero-variance columns use `sd = 1.0`; pass the returned statistics to standardize another tensor with the same columns.",
    ),
    f(
        "std::tensor::sin",
        "std.tensor.sin(t: Tensor) -> Tensor",
        "The sine of every element, in the accumulator, rounded once to the element type.",
    ),
    f(
        "std::tensor::cos",
        "std.tensor.cos(t: Tensor) -> Tensor",
        "The cosine of every element, in the accumulator, rounded once to the element type.",
    ),
    f(
        "std::tensor::concat",
        "std.tensor.concat(xs: List[Tensor[d, dims]], axis: Int) -> Tensor[d, dims]",
        "Joins a list of tensors along `axis`; non-concat axes must match exactly (no broadcasting), and all elements are promoted by the RFC 0048 table.",
    ),
    f(
        "std::tensor::dot",
        "std.tensor.dot(a: Tensor[T, N], b: Tensor[T, N]) -> T",
        "The dot product of two vectors of the same length, summing products in ascending index order under the deterministic pairwise contract (RFC 0050, #635; RFC 0048) in the promoted accumulator dtype.",
    ),
    f(
        "std::tensor::matmul",
        "std.tensor.matmul(a: Tensor[T, ..., M, K], b: Tensor[T, ..., K, N]) -> Tensor[T, ..., M, N]\nstd.tensor.matmul(a: Tensor[T, ..., M, K], v: Tensor[T, K]) -> Tensor[T, ..., M]",
        "Batched matrix product: batch dimensions broadcast right-aligned, inner sizes `K` must agree. Every output element is the pairwise sum of products over `K` in ascending 128-element blocks (RFC 0050, #635; RFC 0048), in f32 for f16/bf16/f32 and in f64 for f64, rounded once on storage.",
    ),
    f(
        "std::tensor::transpose",
        "std.tensor.transpose(t: Tensor[d, dims], dim0: Int = -2, dim1: Int = -1) -> Tensor[d, dims]",
        "Swaps axes `dim0` and `dim1` (negative axes count from the end), for any rank >= 2.",
    ),
    f(
        "std::tensor::top_k",
        "std.tensor.top_k(x: Tensor[d, N], k: Int) -> (Tensor[i64, k], Tensor[d, k])",
        "The `k` largest values of a vector in descending order and their flat indices; ties break by lowest index. `k` must be in `1..=N`.",
    ),
    f(
        "std::tensor::sample",
        "std.tensor.sample(logits: Tensor[d, V], generator: Generator, temperature: Float = 1.0, top_p: Float = 1.0, top_k: Int = 0) -> Int",
        "One categorical token drawn with the explicit `std.random.Generator`: divides by `temperature > 0`, keeps `top_k` largest logits (`0` = all), applies nucleus `top_p` in `(0, 1]` by pairwise-summed probabilities, and draws with `generator.float()`. Deterministic for the same seed.",
    ),
    // ---- table
    f(
        "std::table::read_csv",
        "std.table.read_csv(path: Text) -> Table[Row]",
        "Reads a CSV file with a header line. A column is matched to the field of `Row` with the same name, in any order, and the columns that `Row` does not name are not read, so a type with the five columns you use reads a file of two hundred. When the header does not have every name of `Row` but has as many columns as `Row` has fields, the columns are read by position. Otherwise it is an error that names the missing column. Without a row type (`let t = read_csv(\"data.csv\")`, with the path written in the program) the columns are the ones of the file, read when the program is checked: `Int`, `Float`, `Bool` or `Text` by what every value is, each one `T?` because another file read into the same table may have empty values (whole numbers with empty values are `Float?`); a column whose name is not an identifier or is a reserved word is left out. `a.concat(read_csv(path))` takes the rows of `a`. An empty cell in a column that is not `T?` is an error. Needs `fs.read`.",
    ),
    f(
        "std::table::describe",
        "std.table.describe(t: Table[Row]) -> Frame",
        "A dynamic view of the table for a quick profile: `Frame.to_json` writes one object per column with `column`, `rows`, `nulls` and `unique` (the distinct non-null values as text, sorted), the same summary pandas gives. Like a `Table`, a `Frame` can be described again. Needs no capability.",
    ),
    f(
        "std::frame::to_json",
        "std.frame.to_json(frame: Frame, path: Text) -> None",
        "Writes the profile of the frame as pretty JSON, with two spaces of indentation: a JSON array with one object per column, in order, holding `column`, `rows`, `nulls` and `unique` (distinct non-null values as text, sorted). An empty cell counts as a null and is left out of `unique`. Needs `fs.write`.",
    ),
    f(
        "std::frame::columns",
        "std.frame.columns(frame: Frame) -> List[Text]",
        "The names of the frame's columns, in order. Needs no capability.",
    ),
    f(
        "std::frame::read_csv",
        "std.frame.read_csv(path: Text, columns: List[Text] = []) -> Result[Frame, Text]",
        "Reads the header and values of a CSV file without a declared row type (RFC 0034). The column types come from the file. The optional `columns` states the header the file must have; when the first row is data instead of a header, the `Err` names those columns and the row that was found, instead of failing later on a missing field. Use `frame.rows()` for record access or `frame.column(name)` for one column. A path that cannot be read gives an `Err` with the file's message. Needs `fs.read`.",
    ),
    f(
        "std::frame::from_image_dir",
        "std.frame.from_image_dir(path: Text, classes?: List[Text], limit?: Int) -> Result[Frame, Text]",
        "A frame of `file,label` rows from `path/<class>/*.jpg` (RFC 0045): the label is the name of the class's immediate folder, and `file` is the path passed to `std.image.load`. Without `classes`, every immediate subdirectory is a class, with names and files sorted for a reproducible order; with it, only those folders are read, in that order, and a missing one is an `Err`. `limit` caps the files taken per class (`0`, the default, means all; negative is an `Err`). Files ending in `.jpg`, `.jpeg` or `.png` (case-insensitive) are included; other files and deeper levels are skipped. A flat layout gives an `Err` explaining the expected folder layout. Needs `fs.read`.",
    ),
    f(
        "std::frame::rows",
        "std.frame.rows(frame: Frame) -> List[Value]",
        "One dynamic JSON object per row, keyed by column name (RFC 0034). A field is read with `row.get(\"name\").unwrap().as_text().unwrap()`; wrong types and missing fields give an empty `Option`. Needs no capability.",
    ),
    f(
        "std::frame::column",
        "std.frame.column(frame: Frame, name: Text) -> List[Value]",
        "One dynamic JSON value per cell of a column (RFC 0034). The element type is `Value` rather than a static `List[T?]`: the frame's schema is only known at run time when the path is a variable. A missing column is an error naming the column and the available ones. Needs no capability.",
    ),
    f(
        "std::table::read_parquet",
        "std.table.read_parquet(path: Text) -> Table[Row]",
        "Reads a Parquet file. The columns are matched to the fields of `Row` by name and converted to their types. Without a row type, when `path` is a string literal, a top-level text constant or a `main` default literal, the Arrow schema in the Parquet footer is read while the program is checked (RFC 0056 §3): integer columns become `Int`, floating-point columns `Float`, strings `Text`, booleans `Bool`, dates `Date`, timestamps `Timestamp` and binary columns `Bytes`, with `T?` for a nullable Arrow field. Relative paths are resolved from the working directory of `telvax check`, and only footer metadata is read. A missing, unreadable or non-literal path, or an unsupported column type, is a named error (`E-PARQUET-PATH`, `E-PARQUET-TYPE`) asking for an explicit row annotation. Not in `telvax-lite`. Needs `fs.read`.",
    ),
    f(
        "std::table::read_ipc",
        "std.table.read_ipc(path: Text) -> Table[Row]",
        "Reads an Arrow IPC file (Feather v2). The file is memory-mapped, so a file with one batch and no compression is not copied. Do not rewrite the file while the table is in use. Needs `fs.read`.",
    ),
    f(
        "std::table::read_flight",
        "std.table.read_flight(url: Text, ticket: Text) -> Table[Row]",
        "Fetches a table from an Arrow Flight server (`DoGet`). `url` is `grpc://host:port` or `grpc+tls://host:port`. Only in builds with the `flight` feature. Needs `net`.",
    ),
    f(
        "std::table::read_csv_batches",
        "std.table.read_csv_batches(path: Text, n: Int) -> List[Table[Row]]",
        "Reads a CSV file into tables of at most `n` rows, without building one joined copy. All of them are in memory. `n` must be at least 1. Needs `fs.read`.",
    ),
    f(
        "std::table::read_parquet_batches",
        "std.table.read_parquet_batches(path: Text, n: Int) -> List[Table[Row]]",
        "Like `read_csv_batches`, for a Parquet file. Not in `telvax-lite`.",
    ),
    f(
        "std::table::read_ipc_batches",
        "std.table.read_ipc_batches(path: Text, n: Int) -> List[Table[Row]]",
        "Like `read_csv_batches`, for an Arrow IPC file. The chunks share the memory-mapped file.",
    ),
    f(
        "std::table::sql",
        "std.table.sql(t: Table[Row], query: Text) -> Table[Out]\nstd.table.sql(t: Table[Row], query: Text, u: Table[U], v: Table[V], w: Table[W]) -> Table[Out]",
        "Runs a SQL query on the table, which is named `t` in the query. Up to three more tables can follow the query; they are named `u`, `v` and `w`, in order, so a query can join them (`t.sql(\"SELECT ... FROM t JOIN u ON t.id = u.id\", other)`). The result type is written in the annotation and its fields are matched to the columns by name. With no annotation, and the query written as a literal text (or a local or top-level constant bound to one), the columns are worked out from the query and the types of the tables: a plain `SELECT` with its `JOIN`s, `WHERE`, `GROUP BY`, `ORDER BY` and `LIMIT`, the usual aggregates, arithmetic, `CAST`, `CASE` and `COALESCE`, and the canonical RFC 0047 lowered feature pipeline (`WITH cleaned/ranked/dedup/stats/cust/merch ... SELECT` nine f64 features plus `is_fraud: Bool`, RFC 0056 §4). A column that is not a name needs `AS name`, a name that is no column is an error of the check, and a query this cannot read (other `WITH` clauses, a `UNION`, a subquery, a window function outside the canonical pipeline, a query built with an f-string) is a named error (`E-SQL-SCHEMA`) asking for an explicit row annotation. Not in `telvax-lite`.",
    ),
    f(
        "std::table::from_rows",
        "std.table.from_rows(rows: List[Row]) -> Table[Row]",
        "A table from a list of values of the row type.",
    ),
    f(
        "std::table::from_json",
        "std.table.from_json(values: List[Value]) -> Table[Row]",
        "A table of the row type written in the annotation (`let t: Table[Row] = std.table.from_json(records)`) from JSON objects (`std.json.Value`), each field taken by its name. A number or a text is converted to the type of the field: `\"12.5\"` becomes a `Float`, `12` a `Text`, `\"true\"` a `Bool`. A missing or `null` field is `None` for a field of type `T?` and an error otherwise; a value that cannot be converted is an error that names the row and the field. For columns known only as the program runs, build a long table and use `pivot` when the categories are known, or `sql` when they are not.",
    ),
    f(
        "std::table::lazy_csv",
        "std.table.lazy_csv(path: Text, batch_rows: Int) -> Table[Row]",
        "Opens a CSV file as a lazy table: the header is checked but no data batch is decoded until a result is asked for. The row type is the one written in the annotation, exactly as for `read_csv`, and needs `fs.read`. `batch_rows` must be at least 1. `take`, `filter` and `map` add transforms that run batch by batch; `to_rows`, `len` and `collect` force them, as does any other table operation.",
    ),
    f(
        "std::table::lazy_parquet",
        "std.table.lazy_parquet(path: Text, batch_rows: Int) -> Table[Row]",
        "The same as `lazy_csv` for a Parquet file. The row type comes from the annotation and needs `fs.read`; batches are decoded on demand in groups of `batch_rows` rows.",
    ),
    f(
        "std::table::to_rows",
        "std.table.to_rows(t: Table[Row]) -> List[Row]",
        "The rows as a list of values of the row type. On a lazy table this forces the stream and caches the result.",
    ),
    f(
        "std::table::collect",
        "std.table.collect(t: Table[Row]) -> Table[Row]",
        "Joins the surviving batches of a lazy table into one eager table. This is the forcing point that holds the whole result; on an eager table it gives the table back unchanged.",
    ),
    f(
        "std::table::len",
        "std.table.len(t: Table[Row]) -> u64",
        "The number of rows.",
    ),
    f(
        "std::table::sum",
        "std.table.sum(t: Table[Row], column: Text) -> Int | Int? | Float | Float?",
        "Totals a numeric column. Nulls are skipped; an all-null nullable column gives `None`, a non-nullable one `0`. An integer column sums with checked addition (the same overflow message as `group_by`), a float column gives a `Float`. A `Date`, `Timestamp` or other non-numeric column, or an unknown name, is an error that names the column and its type.",
    ),
    f(
        "std::table::mean",
        "std.table.mean(t: Table[Row], column: Text) -> Float | Float?",
        "The average of a numeric column, always a `Float`; an all-null nullable column gives `None` and a non-nullable one `0.0`. Nulls are skipped and the same diagnostics as `sum` apply to non-numeric columns and unknown names.",
    ),
    f(
        "std::table::write_csv",
        "std.table.write_csv(t: Table[Row], path: Text)",
        "Writes a CSV file with a header line. Needs `fs.write`.",
    ),
    f(
        "std::table::write_parquet",
        "std.table.write_parquet(t: Table[Row], path: Text, partition_by?: List[Text]) -> ()",
        "Writes a Parquet file. Not in `telvax-lite`. Needs `fs.write`.",
    ),
    f(
        "std::table::write_ipc",
        "std.table.write_ipc(t: Table[Row], path: Text)",
        "Writes an Arrow IPC file (Feather v2), which PyArrow, Polars and pandas read. Needs `fs.write`.",
    ),
    f(
        "std::table::write_flight",
        "std.table.write_flight(t: Table[Row], url: Text, path: Text)",
        "Sends the table to an Arrow Flight server (`DoPut`) under `path`. Only in builds with the `flight` feature. Needs `net`.",
    ),
    f(
        "std::table::head",
        "std.table.head(t: Table[Row], n: Int) -> Table[Row]",
        "The first `n` rows (all of them if there are fewer). `n` must not be negative.",
    ),
    f(
        "std::table::sample",
        "std.table.sample(t: Table[Row], n: Int, seed: Int) -> Table[Row]",
        "`n` rows of the table, chosen at random, none twice, in random order. The same `seed` gives the same rows on every machine and in every release (it is drawn with `std.random.Generator`). `n` from 0 to the number of rows; more is an error.",
    ),
    f(
        "std::table::with_column",
        "std.table.with_column(t: Table[Row], name: Text, f: (Row) -> V) -> Table",
        "The table with one more column. `name` is written in place as a text, it is not a column of `t` yet, and `f` is called with each row and gives the value, a number, a `Bool` or a `Text` (or an `Option` of one). The type of the rows of the result is worked out from `t` and `f`, as for `select`, so use the result as it is (`let u = t.with_column(\"polarity\", r => score(r.text))`) and read `u.polarity`.",
    ),
    f(
        "std::table::dropna",
        "std.table.dropna(t: Table[Row], columns: List[Text]) -> Table[Row]",
        "The rows that have a value in every one of the `columns`: a row is dropped when one of them is empty (a missing value) or, in a `Float` column, `NaN`. The row type does not change. A name that is not a column is an error that lists the columns. With an empty list nothing is dropped.",
    ),
    f(
        "std::table::tail",
        "std.table.tail(t: Table[Row], n: Int) -> Table[Row]",
        "The last `n` rows.",
    ),
    f(
        "std::table::sort_by",
        "std.table.sort_by(t: Table[Row], column: Text) -> Table[Row]",
        "The rows ordered by a column, smallest first. A name that is not a column is an error that lists the columns.",
    ),
    f(
        "std::table::sort_by_desc",
        "std.table.sort_by_desc(t: Table[Row], column: Text) -> Table[Row]",
        "The rows ordered by a column, largest first.",
    ),
    f(
        "std::table::concat",
        "std.table.concat(a: Table[Row], b: Table[Row]) -> Table[Row]",
        "The rows of `a` and then those of `b`. Both need the same row type.",
    ),
    f(
        "std::table::select",
        "std.table.select(t: Table[Row], columns: List[Text]) -> Table[{...}]",
        "Only the named columns, in the order given. The names are written as a list of text in place, and the result row is worked out from them, so no annotation is needed. A name that is not a column, or one named twice, is an error.",
    ),
    f(
        "std::table::group_by",
        "std.table.group_by(t: Table[Row], keys: List[Text], aggregations: List[Text]) -> Table[{...}]",
        "One row per distinct value of the key columns, in order of first appearance, then one column `<column>_<function>` for each aggregation written `column:function`: `sum` (`Int` for an integer column, `Float` for a decimal one), `mean` (`Float`), `min` and `max` (the column type) and `count` (`Int`, any column). Everything is written as text in lists in place, so the result row is worked out from them and needs no annotation. An unknown column or function, a column typed `T?` and a result column named twice are errors.",
    ),
    f(
        "std::table::left_join",
        "std.table.left_join(t: Table[Row], u: Table[U], on: List[Text]) -> Table[{...}]\nstd.table.left_join(t: Table[Row], u: Table[U], on: List[Text], suffix: Text) -> Table[{...}]",
        "The rows of `t` in order, each with the matching rows of `u`; a row without a match appears once with empty values in every column that came from `u`. `on` is a list of column names written in place, present in both tables and of the same primitive type; a null key never matches, as in SQL. The result row is worked out from the two schemas: the key columns once, from `t`, then the other columns of `t` and of `u`. Columns of `u` are `T?` (even when the source column was required), because a row may have no match. If a name appears in both tables and is not a key, pass a suffix (`t.left_join(u, on: [\"id\"], \"_u\")`) or rename the column first; otherwise it is an error. The methods compose with `select`, `group_by` and the other table methods.",
    ),
    f(
        "std::table::inner_join",
        "std.table.inner_join(t: Table[Row], u: Table[U], on: List[Text]) -> Table[{...}]\nstd.table.inner_join(t: Table[Row], u: Table[U], on: List[Text], suffix: Text) -> Table[{...}]",
        "Like `left_join`, but a row without a match is dropped and no column becomes optional. Duplicate non-key names still need a suffix or a rename.",
    ),
    f(
        "std::table::right_join",
        "std.table.right_join(t: Table[Row], u: Table[U], on: List[Text]) -> Table[{...}]\nstd.table.right_join(t: Table[Row], u: Table[U], on: List[Text], suffix: Text) -> Table[{...}]",
        "Like `left_join` with the tables exchanged: the rows of `u` are kept in order, the key comes from `u`, and columns of `t` become `T?`. A suffix applies to columns of `t` that clash with a name in `u`.",
    ),
    f(
        "std::table::pivot",
        "std.table.pivot(t: Table[Row], index: Text, column: Text, values: List[Text], categories: List[Text]) -> Table[{...}]",
        "Turns a long table into a wide one: one output row per distinct value of `index` (in order of first appearance), and one column `<category>_<value>` for each category in `categories` and each name in `values`. All four names are written as text in lists in place so the checker can write down the result row. Every generated column is optional, because an index value need not have a row for that category; a pair with two rows is an error (aggregate first with `group_by`), and so is an unknown category at run time or a value column that is not a primitive. The `column` of categories has to be `Text`.",
    ),
    f(
        "std::table::melt",
        "std.table.melt(t: Table[Row], id: List[Text], value: List[Text], variable: Text, value_name: Text) -> Table[{...}]",
        "Turns a wide table into a long one: one output row per input row and per name in `value`, in the order the value columns are given. The `id` columns keep their types and values; `variable` is a new `Text` column holding the name of the value column, and `value_name` holds its value (`T?` when any value column can be empty). Every name is written in place, all value columns must hold the same primitive type, and a result name that clashes with an `id` column is an error.",
    ),
    f(
        "std::table::split",
        "std.table.split(t: Table[Row], n: Int) -> List[Table[Row]]",
        "Cuts the table into tables of at most `n` rows that share its buffers, so nothing is copied. `n` must be at least 1.",
    ),
    f(
        "std::table::filter",
        "std.table.filter(t: Table[Row], keep: (Row) -> Bool) -> Table[Row]",
        "The rows for which `keep` is true.",
    ),
    f(
        "std::table::map",
        "std.table.map(t: Table[Row], f: (Row) -> Row) -> Table[Row]",
        "Builds a new row from each row. On a lazy table the function runs as each batch is read and does not change the receiver; the result keeps the declared row type.",
    ),
    // ---- task
    f(
        "std::task::gather",
        "std.task.gather(tasks: List[Task[T]]) -> Task[List[T]]",
        "A task that runs all of them at the same time and gives their values in the same order.",
    ),
    f(
        "std::task::run",
        "std.task.run(task: Task[T]) -> T",
        "Runs a task and waits for its value, which is what `await` does.",
    ),
    f(
        "std::task::spawn",
        "std.task.spawn(task: Task[T], on_error: (Text) -> () = ...) -> TaskHandle",
        "Starts a task and returns a `TaskHandle` at once. The task goes on after the function that started it has returned, so an `@endpoint` can answer `202` and finish later. The handle offers `is_done()`, `cancel()` and `wait(timeout_seconds?)`. If the task fails, `on_error` is called with the message (a job can then be marked as failed); without `on_error` the message is written to the standard error. At most 256 run at once. In `telvax run` and `telvax test` it waits for the task, as `run` does.",
    ),
    f(
        "std::task::sleep",
        "std.task.sleep(ms: Int) -> Task[()]",
        "A task that finishes after `ms` milliseconds.",
    ),
    // ---- time
    f(
        "std::time::sleep",
        "std.time.sleep(ms: Int)",
        "Waits `ms` milliseconds, blocking the thread.",
    ),
    f(
        "std::time::now",
        "std.time.now() -> Float",
        "The seconds since 1970-01-01 00:00 UTC, with a fraction.",
    ),
    f(
        "std::time::format",
        "std.time.format(t: Float, pattern: Text) -> Text",
        "The time `t` (seconds since 1970-01-01 00:00 UTC, as `now` gives) written in UTC with a `strftime` pattern: `format(0.0, \"%Y%m%d-%H%M%S\")` is `\"19700101-000000\"`. A pattern with an unknown `%` code is an error. This writes UTC; `in_zone` writes another IANA zone, and `date`, `add_days` and `add_days_in_zone` do date arithmetic.",
    ),
    f(
        "std::time::parse",
        "std.time.parse(text: Text, pattern: Text) -> Result[Float, Text]",
        "Reads a time written with a `strftime` pattern and gives it as seconds since 1970-01-01 00:00 UTC, the inverse of `format`. A pattern with only a date (`\"%Y-%m-%d\"`) is midnight. A pattern with a UTC offset (`%z`) is converted to UTC; without one the text is taken as UTC. The error says what could not be read.",
    ),
    // ---- io
    f(
        "std::io::print",
        "std.io.print(values: T...)",
        "Shows the values as text, separated by spaces, and writes them to the standard output without a new line.",
    ),
    f(
        "std::io::println",
        "std.io.println(values: T...)",
        "Shows any number of values as text, separated by spaces, and writes them with a new line. This is the `print` that needs no `std.` prefix.",
    ),
    f(
        "std::io::read_stdin",
        "std.io.read_stdin() -> Result[Text, Text]",
        "Everything that comes on the standard input, until it ends, as text: a command that reads what is piped into it (`echo text | telvax run app.tvx`). An input that is not UTF-8 is an `Err`.",
    ),
    f(
        "std::io::read_line",
        "std.io.read_line() -> Text",
        "One line from the standard input, without its line break; an empty text when the input has ended. For an interactive prompt, unlike `read_stdin`, it does not wait for the whole input to end.",
    ),
    f(
        "std::io::eprint",
        "std.io.eprint(text: Text)",
        "Writes the text to the standard error, without a new line.",
    ),
    f(
        "std::io::eprintln",
        "std.io.eprintln(text: Text)",
        "Writes the text and a new line to the standard error. Errors and diagnostics belong there, not on the standard output.",
    ),
    f(
        "std::io::is_terminal",
        "std.io.is_terminal() -> Bool",
        "Whether the standard output is a terminal, so a program can choose between a prompt and a format that another program reads.",
    ),
    // ---- fs
    f(
        "std::fs::read",
        "std.fs.read(path: Text) -> Result[Text, Text]",
        "The content of a file as text, or the reason it could not be read. Needs `fs.read`.",
    ),
    f(
        "std::fs::embed",
        "std.fs.embed(path: Text) -> Text",
        "The content of a file, read when the program is built and kept inside it. The path is a text literal, relative to the directory of the main file. Needs no capability.",
    ),
    f(
        "std::fs::write",
        "std.fs.write(path: Text, text: Text) -> Result[(), Text]",
        "Writes a text to a file, replacing it. Needs `fs.write`.",
    ),
    f(
        "std::fs::exists",
        "std.fs.exists(path: Text) -> Bool",
        "Whether the path exists. Needs `fs.read`.",
    ),
    f(
        "std::fs::create_dir",
        "std.fs.create_dir(path: Text) -> Result[(), Text]",
        "Creates a directory and the ones above it that are missing. It is not an error when the directory already exists. Needs `fs.write`.",
    ),
    f(
        "std::fs::list_dir",
        "std.fs.list_dir(path: Text) -> Result[List[Text], Text]",
        "The names of what is in a directory (files and directories, not the path), in alphabetical order, or the reason it could not be read. Needs `fs.read`.",
    ),
    f(
        "std::fs::walk",
        "std.fs.walk(path: Text) -> Result[List[Text], Text]",
        "The files under a directory, at any depth, as paths that start with `path`, in alphabetical order. Directories are not listed, only the files in them. Needs `fs.read`.",
    ),
    f(
        "std::fs::remove",
        "std.fs.remove(path: Text) -> Result[(), Text]",
        "Removes a file or an empty directory. A directory with something in it is an error, so it never removes a tree. Needs `fs.write`.",
    ),
    f(
        "std::fs::copy",
        "std.fs.copy(from: Text, to: Text) -> Result[(), Text]",
        "Copies a file to `to`, replacing it. The directory of `to` must exist. Needs `fs.read` and `fs.write`.",
    ),
    f(
        "std::fs::rename",
        "std.fs.rename(from: Text, to: Text) -> Result[(), Text]",
        "Moves or renames a file or a directory to `to`, replacing what is there. The directories above `to` must exist. Needs `fs.write`.",
    ),
    f(
        "std::fs::size",
        "std.fs.size(path: Text) -> Result[u64, Text]",
        "The size of a file in bytes, or the reason it could not be read. Needs `fs.read`.",
    ),
    f(
        "std::fs::modified",
        "std.fs.modified(path: Text) -> Result[Float, Text]",
        "When the file was last changed, as seconds since the Unix epoch (UTC), or the reason it could not be read. Needs `fs.read`.",
    ),
    f(
        "std::fs::is_dir",
        "std.fs.is_dir(path: Text) -> Bool",
        "Whether the path is a directory. A path that does not exist gives `False`. Needs `fs.read`.",
    ),
    f(
        "std::fs::permissions",
        "std.fs.permissions(path: Text) -> Result[Text, Text]",
        "The permissions of a file as three octal digits (for example `\"644\"`) on Unix, and `\"writable\"` or `\"read-only\"` elsewhere, or the reason it could not be read. Needs `fs.read`.",
    ),
    f(
        "std::fs::temp_dir",
        "std.fs.temp_dir() -> Result[Text, Text]",
        "A fresh empty directory under the system's temporary directory, as a path with `/` separators. It and everything in it are removed when the program exits. Needs `fs.write`.",
    ),
    f(
        "std::fs::temp_file",
        "std.fs.temp_file() -> Result[Text, Text]",
        "The path of an empty file in a fresh temporary directory, removed with it when the program exits. Needs `fs.write`.",
    ),
    f(
        "std::fs::read_lines",
        "std.fs.read_lines(path: Text) -> Result[List[Text], Text]",
        "The lines of a file without their line breaks, or the reason it could not be read. A final empty line after a trailing newline is not a line. Needs `fs.read`.",
    ),
    f(
        "std::fs::append",
        "std.fs.append(path: Text, text: Text) -> Result[(), Text]",
        "Adds `text` at the end of a file, creating it when it does not exist. Needs `fs.write`.",
    ),
    f(
        "std::fs::glob",
        "std.fs.glob(pattern: Text) -> Result[List[Text], Text]",
        "The files and directories whose path matches `pattern`, in alphabetical order. `*` and `?` match inside one path part; `**` crosses parts. A pattern with no wildcards that does not exist gives an empty list. A path is written with `/` on every system. Needs `fs.read`.",
    ),
    // ---- path
    f(
        "std::path::join",
        "std.path.join(path: Text, part: Text) -> Text",
        "`part` added to `path` with one `/` between them. `std.path` writes `/` on every system, Windows included (which reads it), so a program gives the same paths everywhere. When `part` is an absolute path, it replaces `path`. Join more than two with `join(join(a, b), c)`.",
    ),
    f(
        "std::path::parent",
        "std.path.parent(path: Text) -> Text?",
        "The path without its last part: `parent(\"a/b.txt\")` is `\"a\"` and `parent(\"b.txt\")` is `\"\"`. A root (`\"/\"`) or an empty path has none, so `None`.",
    ),
    f(
        "std::path::file_name",
        "std.path.file_name(path: Text) -> Text?",
        "The last part of the path: `file_name(\"a/b.txt\")` is `\"b.txt\"`. `None` when the path ends in `..` or is a root or empty.",
    ),
    f(
        "std::path::extension",
        "std.path.extension(path: Text) -> Text?",
        "The extension of the last part, without the dot: `extension(\"a/b.tar.gz\")` is `\"gz\"`. `None` when it has none, as for `\"a/b\"` and `\".hidden\"`.",
    ),
    f(
        "std::path::relative",
        "std.path.relative(path: Text, base: Text) -> Text?",
        "`path` seen from `base`: `relative(\"a/b/c.txt\", \"a\")` is `\"b/c.txt\"`. `None` when `path` is not under `base`. It compares parts, not characters, so `\"ab/c\"` is not under `\"a\"`, and it never reads the disk.",
    ),
    f(
        "std::path::absolute",
        "std.path.absolute(path: Text) -> Text",
        "`path` seen from the current directory when it is relative, with `.` and `..` resolved. It never checks that the path exists and needs no capability.",
    ),
    f(
        "std::path::normalize",
        "std.path.normalize(path: Text) -> Text",
        "The path with `.` parts dropped and `..` resolved where it can be. It only reads the text, never the disk, and needs no capability.",
    ),
    f(
        "std::path::is_absolute",
        "std.path.is_absolute(path: Text) -> Bool",
        "Whether the path starts at a root (a `/` on Unix, a drive on Windows). It needs no capability.",
    ),
    f(
        "std::path::stem",
        "std.path.stem(path: Text) -> Text?",
        "The last part without its extension: `stem(\"a/b.tar.gz\")` is `\"b.tar\"`. `None` when there is no file name.",
    ),
    f(
        "std::path::with_extension",
        "std.path.with_extension(path: Text, extension: Text) -> Text",
        "The path with the extension of its last part replaced: `with_extension(\"a/b.txt\", \"csv\")` is `\"a/b.csv\"`. An empty `extension` removes it.",
    ),
    // ---- cache
    f(
        "std::rate::new",
        "std.rate.new(max: Int, window_seconds: Int | Float) -> RateLimiter",
        "A thread-safe sliding-window rate limiter shared across `std.task.spawn` tasks and concurrent `@endpoint` requests. At most `max` calls pass in any `window_seconds`; `acquire()` blocks until a slot is free and `available()` reports the remaining slots. Use `rate.acquire(limiter)` (or `limiter.acquire()`) before each external API call to keep a global quota such as 60 req/min.",
    ),
    f(
        "std::rate::acquire",
        "std.rate.acquire(limiter: RateLimiter) -> None",
        "Wait until `limiter` has a slot in its window, then consume it. Shared by all clones of the limiter, including tasks on other threads and concurrent HTTP requests.",
    ),
    f(
        "std::rate::available",
        "std.rate.available(limiter: RateLimiter) -> Int",
        "How many calls are still allowed in the current window of `limiter`, without blocking.",
    ),
    f(
        "std::cache::new",
        "std.cache.new(max: Int, ttl_seconds: Float) -> Cache",
        "A cache that holds at most `max` entries and forgets an entry `ttl_seconds` after it was set. When it is full, `set` drops the entry that was used least recently. It is shared by every request like a top-level `Map`: each call is atomic. `max` and `ttl_seconds` must be above 0. With the annotation `Cache[Text, V]` (`let sessions: Cache[Text, Session] = std.cache.new(1000, 3600.0)`) the values are checked: `set` takes a `V` and `get` and `remove` give a `V?`. Without it, `get` gives an `Option` of whatever was stored.",
    ),
    // ---- random
    f(
        "std::random::uuid",
        "std.random.uuid() -> Text",
        "A random version 4 UUID as 32 lower case hexadecimal digits, from the operating system's random source. Fit for ids that must not be guessed. Needs no capability.",
    ),
    f(
        "std::random::int",
        "std.random.int(low: Int, high: Int) -> Int",
        "A random whole number from `low` to `high`, both included, all equally likely. `low` above `high` is an error. Needs no capability.",
    ),
    f(
        "std::fs::read_bytes",
        "std.fs.read_bytes(path: Text) -> Result[Bytes, Text]",
        "The content of a file as bytes, whatever it holds, or the reason it could not be read. Needs `fs.read`.",
    ),
    f(
        "std::fs::write_bytes",
        "std.fs.write_bytes(path: Text, data: Bytes) -> Result[(), Text]",
        "Writes the bytes to a file, replacing it. Needs `fs.write`.",
    ),
    f(
        "std::http::client::get",
        "std.http.client.get(url: Text)\nstd.http.client.get(url: Text, headers: Map[Text, Text]) -> Result[HttpResponse, Text]",
        "Sends a `GET` and gives the answer. Any status is an answer (`Ok`), a 404 or a 500 included: look at `status()` or `ok()`. Only a request that got no answer (the connection, a timeout of 30 seconds, a URL that is not one) is an `Err`, with the reason. A redirect is not followed: the answer is the 3xx with its `location` header. The body that is read is limited to 256 MB. Inside a request of `telvax serve` it sends a `traceparent` header with the trace of the request and a new span, so the service called can join the trace (a `traceparent` in `headers` is kept instead). Needs `net`, in every mode (`--live` or not), so a test replaces it with `std.test.mock`.",
    ),
    f(
        "std::http::client::head",
        "std.http.client.head(url: Text)\nstd.http.client.head(url: Text, headers: Map[Text, Text]) -> Result[HttpResponse, Text]",
        "Like `get`, with a `HEAD`: the headers and the status, no body. Needs `net`.",
    ),
    f(
        "std::http::client::delete",
        "std.http.client.delete(url: Text)\nstd.http.client.delete(url: Text, headers: Map[Text, Text]) -> Result[HttpResponse, Text]",
        "Like `get`, with a `DELETE`. Needs `net`.",
    ),
    f(
        "std::http::client::post",
        "std.http.client.post(url: Text, body: Text)\nstd.http.client.post(url: Text, body: Text, headers: Map[Text, Text]) -> Result[HttpResponse, Text]",
        "Like `get`, with a `POST`. The body is a `Text` (sent as its UTF-8 bytes) or `Bytes`; no `content-type` is added, so put one in `headers` when the server wants it. Needs `net`.",
    ),
    f(
        "std::http::client::put",
        "std.http.client.put(url: Text, body: Text)\nstd.http.client.put(url: Text, body: Text, headers: Map[Text, Text]) -> Result[HttpResponse, Text]",
        "Like `post`, with a `PUT`. Needs `net`.",
    ),
    f(
        "std::bytes::from_text",
        "std.bytes.from_text(text: Text) -> Bytes",
        "The UTF-8 bytes of a text. `to_text` is the way back.",
    ),
    f(
        "std::bytes::from_floats",
        "std.bytes.from_floats(values: List[Float] | Tensor[f64, ..] | Tensor[f32, ..]) -> Bytes",
        "The little-endian IEEE-754 float64 bytes of a Float, List[Float], nested List[List[Float]] or f64/f32 Tensor, flattened in row-major order with no per-element boxing: `-0.0`, infinities and NaN keep their bit patterns. Nulls and non-float values are errors. Use `std.math.round_to` for NumPy-style 1e-9 rounding of predictions before hashing.",
    ),
    f(
        "std::encoding::hex",
        "std.encoding.hex(data: Bytes) -> Text",
        "The bytes as lower case hexadecimal, two digits for each byte: `hex(from_text(\"hi\"))` is `\"6869\"`.",
    ),
    f(
        "std::encoding::from_hex",
        "std.encoding.from_hex(text: Text) -> Result[Bytes, Text]",
        "The bytes of hexadecimal text, in either case. An odd number of digits or a character that is not a digit is an error that says where.",
    ),
    f(
        "std::encoding::base64",
        "std.encoding.base64(data: Bytes) -> Text",
        "The bytes as base64 with the standard alphabet and `=` padding (RFC 4648): `base64(from_text(\"foo\"))` is `\"Zm9v\"`.",
    ),
    f(
        "std::encoding::from_base64",
        "std.encoding.from_base64(text: Text) -> Result[Bytes, Text]",
        "The bytes of base64 text with the standard alphabet and the padding. It is strict: a line break, a space, a missing or misplaced `=` or a character outside the alphabet is an error.",
    ),
    f(
        "std::crypto::sha256",
        "std.crypto.sha256(data: Bytes) -> Bytes",
        "The SHA-256 digest of the bytes, 32 bytes long. Use `std.encoding.hex` to write it as text. It is a hash, not a way to store a password.",
    ),
    f(
        "std::crypto::hmac_sha256",
        "std.crypto.hmac_sha256(key: Bytes, data: Bytes) -> Bytes",
        "The HMAC-SHA256 (RFC 2104) of `data` with `key`, 32 bytes long. The result is `Bytes`, so it can be the key of the next step, as a request signature needs.",
    ),
    f(
        "std::http::client::HttpResponse::new",
        "std.http.client.HttpResponse.new(status: Int, body: Text | Bytes, headers: Map[Text, Text]) -> HttpResponse",
        "An answer made by the program, for a test that replaces a call of `std.http.client` with `std.test.mock`: `std.test.mock(\"std.http.client.get\", (url, headers) => Ok(HttpResponse.new(200, \"{}\", {})))`. The header names are kept in lower case, as an answer from a server has them.",
    ),
    f(
        "std::random::Generator::new",
        "std.random.Generator.new(seed: Int) -> Generator",
        "A random number generator that starts from `seed`: the same seed gives the same numbers, on every machine and in every release. See `Generator` for the algorithm. It is not made for secrets or ids that must not be guessed: use `uuid` for those. Needs no capability.",
    ),
    // ---- model
    f(
        "std::model::save",
        "std.model.save(value: T, path: Text) -> Result[(), Text]",
        "Writes `value` to a file in the safetensors format: the tensors as raw little-endian bytes, named by where they are in the value (`weights`, `layers[0].bias`, `words.indptr`), and the shape of the value in the metadata. A value can be made of numbers, `Text`, `Bool`, lists, tuples, options, structs, tensors of `f32`, `Float` or `Int`, `Sparse`, and the fitted steps of `std.ml` (`Features`, `Scaler`, `LabelEncoder`), so a struct that holds the preprocessing and the weights is saved as one file. Needs `fs.write`.",
    ),
    f(
        "std::model::load",
        "std.model.load(path: Text) -> Result[T, Text]",
        "Reads a file written by `save` as the type `T` the program asks for (`let m: Result[Model, Text] = std.model.load(path)`). A file of another type (another struct, a field more or less, a tensor of another element type or size), of a newer format, or damaged is an `Err` that says which; the type in the file is in the message. Loading parses the header and copies bytes, and runs nothing from the file. Needs `fs.read`.",
    ),
    f(
        "std::model::load_safetensors",
        "std.model.load_safetensors(path: Text) -> Result[Map[Text, Tensor], Text]",
        "Reads a Hugging Face safetensors file: an 8-byte little-endian header length (max 104857600), a JSON header of `dtype`, `shape` and `data_offsets`, then raw little-endian tensor bytes. Supports `F32`, `F16`, `BF16`, `F64`, `I64`, `I32` and `BOOL`, `__metadata__` and shared-tensor aliases, without requiring Telvax metadata. Unsupported dtypes, bad offsets, overlapping tensors and malformed headers give named `Err`s. Needs `fs.read`.",
    ),
    f(
        "std::model::load_sharded",
        "std.model.load_sharded(dir: Text) -> Result[Map[Text, Tensor], Text]",
        "Reads a Hugging Face model directory with `model.safetensors.index.json`: loads every distinct shard once, resolves `weight_map` entries and shared-tensor aliases, rejects absolute paths and `..` in shard names, and checks `metadata.total_size` when present. Needs `fs.read`.",
    ),
    f(
        "std::transformer::load",
        "std.transformer.load(dir: Text, strict?: Bool) -> Result[CausalLM, Text]",
        "Reads `config.json`, `model.safetensors` or `model.safetensors.index.json`, and checks for `tokenizer.json` (or `tokenizer.model`) in `dir`, mapping Hugging Face parameter names into a native `CausalLM`. Missing keys and shape mismatches are named `Err`s; unexpected keys are ignored unless `strict = true`. Needs `fs.read`.",
    ),
    f(
        "std::transformer::KVCache::new",
        "std.transformer.KVCache.new(config: Config, batch: Int, max_len: Int, dtype: Text) -> KVCache",
        "Preallocates per-layer key/value buffers of shape `[B, Hkv, max_len, D]` for incremental decoding (`f32`, `f16`, `bf16` or `f64`; half types accumulate in `f32` and are stored rounded).",
    ),
    f(
        "std::transformer::forward",
        "std.transformer.forward(model: CausalLM, input_ids: Tensor[i64, B, T], cache?: KVCache, attention_mask?: Tensor[Bool, B, T]) -> (Tensor[f32, B, T, V], KVCache?)",
        "Runs the decoder-only Transformer: RMSNorm, rotate-half RoPE, grouped-query attention with causal mask (`true` blocks), SwiGLU FFN and final logits. `cache` is mutated in place when given and returned in the second tuple element; `attention_mask` marks blocked query positions with `true`.",
    ),
    f(
        "std::transformer::generate",
        "std.transformer.generate(model: CausalLM, tokenizer: Tokenizer, prompt: Text, max_new_tokens: Int, temperature?: Float, top_p?: Float, top_k?: Int, seed?: Int, cache?: KVCache) -> Text",
        "Encodes `prompt`, prefills with `forward`, then samples autoregressively with the KV cache until `eos_token_id` or `max_new_tokens`, and decodes with `skip_special_tokens = true`. Default parameters are greedy (`argmax`); non-default parameters use seeded `std.tensor.sample` with `std.random.Generator.new(seed)`.",
    ),
    f(
        "std::transformer::Config::from_file",
        "std.transformer.Config.from_file(path: Text) -> Result[Config, Text]",
        "Reads a Hugging Face `config.json` for `Qwen2ForCausalLM` or `LlamaForCausalLM` and validates `vocab_size`, `hidden_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `head_dim`, `intermediate_size`, `rope_theta`, `rms_norm_eps` and `rope_scaling.rope_type` (`default`, `linear`, `llama3`). Needs `fs.read`.",
    ),
    f(
        "std::model::to_bytes",
        "std.model.to_bytes(value: T) -> Result[Bytes, Text]",
        "The bytes `save` would write, to send or store elsewhere.",
    ),
    f(
        "std::model::from_bytes",
        "std.model.from_bytes(b: Bytes) -> Result[T, Text]",
        "`load` from bytes instead of a file.",
    ),
    f(
        "std::model::describe",
        "std.model.describe(path: Text) -> Result[Text, Text]",
        "The type of the value in a model file, as text (`Model { features: Features, weights: Tensor[f32, 7, 1], ... }`), to log when a service starts. Needs `fs.read`.",
    ),
    // ---- ml
    f(
        "std::ml::split",
        "std.ml.split(t: Table[Row], test_size: Float, seed: Int) -> (Table[Row], Table[Row])",
        "The rows shuffled with the seed (`std.random.Generator`) and cut in two: the training rows and the test rows. `test_size` is the share of the test, above 0 and below 1, rounded up as scikit-learn's `train_test_split`, so 40 rows and 0.25 give 30 and 10. The same seed gives the same split everywhere; the rows are not those of scikit-learn for the same number. Both parts need a row.",
    ),
    f(
        "std::ml::split_stratified",
        "std.ml.split_stratified(t: Table[Row], column: Text, test_size: Float, seed: Int) -> (Table[Row], Table[Row])",
        "Like `split`, with each class of `column` cut in the same share (rounded to the nearest row), so a rare class is in both parts.",
    ),
    f(
        "std::ml::split_by_time",
        "std.ml.split_by_time(t: Table[Row], test_size: Float) -> (Table[Row], Table[Row])",
        "The last rows as the test, in the order of the table: sort it by time first (`sort_by`). Nothing is shuffled, so no row of the future is used to train.",
    ),
    f(
        "std::ml::k_fold",
        "std.ml.k_fold(n: Int, k: Int, seed: Int) -> List[(List[Int], List[Int])]",
        "The rows `0` to `n - 1` shuffled and cut in `k` folds, as scikit-learn's `KFold(k, shuffle=True)`: for each fold, the training rows and the test rows, each in increasing order, to give to `std.table.take`. The first `n % k` folds have one row more. At least 2 folds and a row for each.",
    ),
    f(
        "std::ml::logistic_objective",
        "std.ml.logistic_objective(x: Sparse, y: List[Int], theta: List[Float], classes: Int, c: Float) -> (Float, List[Float])",
        "The objective of multinomial logistic regression with an L2 penalty and its gradient, for a solver such as L-BFGS: the mean log loss of the rows of `x` with the labels `y` (0 to `classes - 1`), plus `|W|^2 / (2 c n)`. `theta` holds the weights feature by feature (`features * classes` values), then the `classes` intercepts, which are not penalized. The loop over the rows runs natively; the `learn` package fits LogisticRegression with it.",
    ),
    f(
        "std::ml::fit_logistic_sgd",
        "std.ml.fit_logistic_sgd(x: Tensor[f64, N, D], y: Tensor[f64, N], epochs: Int, learning_rate: Float, batch_size: Int, l2: Float) -> LogisticSGDModel",
        "Fits L2-regularized logistic regression by deterministic sequential mini-batch SGD over an f64 tensor, with no shuffle, no padding and an unpadded final batch divisor. Stable sigmoid, simultaneous weight/bias update, and pairwise f64 accumulation over contiguous blocks of 128 values (RFC 0050, #634 and #635): reduction dimensions are summed block by block left-to-right and the block totals are combined pairwise, independent of CPU, BLAS and thread count. `epochs >= 0`, `learning_rate > 0`, `batch_size >= 1`, `l2 >= 0`, `D >= 1`, and `y` must contain only 0.0 and 1.0; errors name the kernel and the offending argument. Kernel memory is one `batch_size` f64 error vector plus `D` gradient and weight values, independent of `N`.",
    ),
    f(
        "std::ml::fit_logistic_sgd_batches",
        "std.ml.fit_logistic_sgd_batches(batches: Table, y_column: Text, epochs: Int, learning_rate: Float, batch_size: Int, l2: Float) -> LogisticSGDModel",
        "The Arrow columnar entry point of the native streaming SGD kernel: all numeric columns except `y_column` are the f64 features in schema order, consumed in deterministic sequential batches of `batch_size` rows with the same update rule and accumulation contract as `std.ml.fit_logistic_sgd`. Column buffers are read directly; kernel memory is bounded by one batch, not by the number of rows.",
    ),
    f(
        "std::ml::predict_logistic_sgd",
        "std.ml.predict_logistic_sgd(model: LogisticSGDModel, x: Tensor[f64, N, D]) -> Tensor[f64, N]",
        "Probabilities `sigmoid(x @ weights + bias)` from a fitted `LogisticSGDModel`, using the same stable sigmoid and pairwise f64 accumulation contract as training.",
    ),
    f(
        "std::ml::fit_logistic",
        "std.ml.fit_logistic(x: Sparse, y: List[Int], classes: Int, c: Float, iterations: Int) -> List[Float]",
        "Fits a multinomial logistic head with the same L-BFGS and line search as `learn.linear.fit_logistic`, from zeros and with a tolerance of 1e-6, entirely in native code: the objective, the direction and the optimiser loop all run without the interpreter. `y` holds class numbers from 0 to `classes - 1`, `c` is above 0 and `iterations` is at least 0. The result has the layout of `logistic_objective`: `features * classes` weights, then `classes` intercepts; the arithmetic is that of the interpreted path moved into Rust, so the numbers do not change. A bad label, a wrong number of rows, a non-positive `c` or a negative iteration count is an error that names the kernel and the argument.",
    ),
    f(
        "std::onnx::load",
        "std.onnx.load(path: Text, provider: Text = \"cpu\") -> Result[OnnxModel, Text]",
        "A model in the ONNX format, loaded by ONNX Runtime, its graph optimized and its operations spread over every core. `provider` is `cpu` (the default), `cuda`, `tensorrt`, `directml` or `coreml`; an unavailable provider is an `Err` naming the capability or the missing hardware, never a silent CPU fallback. In every build except `telvax-lite`: ONNX Runtime is loaded from the capability installed by `tvpm install onnx-runtime` (or `onnx-runtime-cuda` for the CUDA providers), from `TELVAX_CAP_PATH` or `~/.telvax/caps/<target>/onnx-runtime-<version>/`. Without it the call is an `Err` naming that command. The static `onnx` feature keeps linking ONNX Runtime for the transitional `telvax-onnx` build. A model exported from PyTorch or Hugging Face with Optimum (`optimum-cli export onnx`) runs as it is.",
    ),
    f(
        "std::onnx::providers",
        "std.onnx.providers() -> List[Text]",
        "The execution providers available in this build and loaded runtime, starting with `cpu` (RFC 0038). Needs the same installed capability as `std.onnx.load`; without it the call is an `Err` naming the install command. Use it in a health check or a test to tell what a machine can run.",
    ),
    f(
        "std::onnx::ints",
        "std.onnx.ints(values: List[Int], shape: List[Int]) -> OnnxValue",
        "An `int64` tensor of `shape` with `values` in row-major order, for a model: token ids, attention masks, positions. The values fill the shape exactly, or it is an error that says both sizes.",
    ),
    f(
        "std::onnx::floats",
        "std.onnx.floats(values: List[Float], shape: List[Int]) -> OnnxValue",
        "A `float32` tensor of `shape` with `values` in row-major order, for a model.",
    ),
    f(
        "std::onnx::from_tensor",
        "std.onnx.from_tensor(t: Tensor[f32, ..], shape?: List[Int]) -> OnnxValue",
        "A model input that shares `t`'s Arrow buffer: no element is copied when the tensor is handed over. The shape is the tensor's own, or the optional `shape` when the buffer has to be read with different dimensions (their sizes must still match). Use it for batches as well as single images.",
    ),
    f(
        "std::tokenize::load",
        "std.tokenize.load(path: Text) -> Result[Tokenizer, Text]",
        "A tokenizer from the `tokenizer.json` that Hugging Face models ship (WordPiece, BPE or unigram, with its normalization and special tokens), as `AutoTokenizer` loads it. Available in every build except `telvax-lite`; tokenizers is pure Rust.",
    ),
    f(
        "std::tokenize::sentencepiece",
        "std.tokenize.sentencepiece(model: Text, vocab: Text) -> Result[Tokenizer, Text]",
        "A unigram tokenizer from a SentencePiece model (`source.spm`) and a `vocab.json`, as MarianMT models ship them, which have no `tokenizer.json`: the pieces and their scores come from the model, their ids from the vocabulary, and `</s>` ends each encoding, as `MarianTokenizer` does. Available in every build except `telvax-lite`; tokenizers is pure Rust.",
    ),
    f(
        "std::ml::grow_forest",
        "std.ml.grow_forest(columns: List[List[Float]], y: List[Float], classes: Int, trees: Int, max_features: Int, max_depth: Int, seed: Int) -> List[(List[Int], List[Float], List[Int], List[Int], List[List[Float]])]",
        "The trees of a random forest, grown in native code on every core: the inner loop of the forests of the `learn` package. `columns` has one list per feature; `y` holds the class numbers `0` to `classes - 1`, or the values when `classes` is 0 (regression). The seed of each tree is drawn from `seed` first, and each tree draws a bootstrap sample and, at each node, `max_features` features from its own generator; a node is split at the cut of the best decrease of gini impurity (classes) or squared error (values), half way between two values; `max_depth` 0 has no limit. Each tree is `(feature, threshold, left, right, value)`: node `i` splits on `feature[i]` at `threshold[i]` (`<=` goes to `left[i]`) or is a leaf when `feature[i]` is -1, and `value[i]` is the share of each class or the mean. The forest is the same on any number of cores.",
    ),
    f(
        "std::ml::squared_hinge_objective",
        "std.ml.squared_hinge_objective(x: Sparse, y: List[Float], w: List[Float], c: Float) -> (Float, List[Float])",
        "The objective of a linear SVM with the squared hinge loss and its gradient: `|w|^2 / 2 + c * sum of max(0, 1 - y (w x + b))^2` for `y` of -1 or 1. `w` has one weight per feature and ends with the intercept `b`, which is penalized like the weights, as LinearSVC's `intercept_scaling=1`. The loop runs natively.",
    ),
    f(
        "std::ml::lbfgs_direction",
        "std.ml.lbfgs_direction(g: List[Float], steps: List[List[Float]], changes: List[List[Float]]) -> List[Float]",
        "The search direction of L-BFGS for the gradient `g`, from the last steps of the parameters and the changes of the gradient that came with them, oldest first: the two-loop recursion of Nocedal, natively. With no step yet it is minus the gradient, scaled to at most 1 in each part. A solver written in Telvax keeps the steps and does the line search.",
    ),
    f(
        "std::ml::lda_e_step",
        "std.ml.lda_e_step(x: Sparse, exp_topic_word: List[Float], topics: Int, prior: Float, start: List[Float]) -> (List[Float], List[Float])",
        "The variational E-step of Latent Dirichlet Allocation, as scikit-learn's: for each document of the counts `x`, from its `start` topic weights, at most 100 updates until they change by less than 1e-3 on average. `exp_topic_word` is exp(E[log beta]), one row of words per topic. Gives the topic weights of every document (row after row) and the statistics of every topic, which the M-step multiplies by `exp_topic_word`. The loop runs natively.",
    ),
    f(
        "std::ml::mae",
        "std.ml.mae(y_true: List[Float] | Tensor[T, N], y_pred: List[Float] | Tensor[T, N]) -> Float",
        "The mean absolute error. Each argument is a list of numbers or a tensor of one dimension (a numeric column, the output of a model); they are as many.",
    ),
    f(
        "std::ml::mse",
        "std.ml.mse(y_true, y_pred) -> Float",
        "The mean squared error.",
    ),
    f(
        "std::ml::rmse",
        "std.ml.rmse(y_true, y_pred) -> Float",
        "The square root of the mean squared error.",
    ),
    f(
        "std::ml::r2",
        "std.ml.r2(y_true, y_pred) -> Float",
        "The coefficient of determination: 1 for a perfect prediction, 0 for one as good as the mean, below 0 for a worse one. For a constant `y_true`, 1 when it is predicted exactly and 0 otherwise, as scikit-learn.",
    ),
    f(
        "std::ml::accuracy",
        "std.ml.accuracy(y_true: List[T], y_pred: List[T]) -> Float",
        "The share of rows predicted right. The labels are a list or a tensor of one dimension, of any type that prints (a `Text`, an `Int`, a `Bool`).",
    ),
    f(
        "std::ml::precision",
        "std.ml.precision(y_true: List[T], y_pred: List[T], average: Text) -> Float",
        "Of the rows predicted as a class, the share that are of it, averaged over the classes as `macro` (each class the same), `weighted` (by how many rows each class has) or `micro` (over all the rows). A class never predicted counts 0, as scikit-learn's `zero_division=0`.",
    ),
    f(
        "std::ml::recall",
        "std.ml.recall(y_true: List[T], y_pred: List[T], average: Text) -> Float",
        "Of the rows of a class, the share predicted as it, averaged as for `precision`.",
    ),
    f(
        "std::ml::f1",
        "std.ml.f1(y_true: List[T], y_pred: List[T], average: Text) -> Float",
        "The harmonic mean of precision and recall of each class, averaged as for `precision` (`macro` is the macro-F1).",
    ),
    f(
        "std::ml::confusion_matrix",
        "std.ml.confusion_matrix(y_true: List[T], y_pred: List[T]) -> (List[Text], List[List[Int]])",
        "The classes in order (as numbers when they all are, otherwise as text) and the matrix: row `i`, column `j` counts the rows of class `i` predicted as class `j`.",
    ),
    f(
        "std::ml::classification_report",
        "std.ml.classification_report(y_true: List[T], y_pred: List[T]) -> Text",
        "The precision, recall, F1 and number of rows of each class, the accuracy and the macro and weighted averages, in the text of scikit-learn's `classification_report`.",
    ),
    f(
        "std::ml::roc_auc",
        "std.ml.roc_auc(y_true: List[Bool], scores: List[Float]) -> Float",
        "The area under the ROC curve: the chance that a positive row scores above a negative one, ties counting half. It needs both positive and negative rows.",
    ),
    f(
        "std::ml::log_loss",
        "std.ml.log_loss(y_true: List[Float], scores: List[Float]) -> Float",
        "Binary log loss of probabilities, with both classes and probabilities clamped away from 0 and 1. Use it on the output of `GBDT.predict_proba`.",
    ),
    f(
        "std::ml::GBDT::fit",
        "std.ml.GBDT.fit(x: Tensor[f32, N, D], y: Tensor[f32, N], objective: Text, params: Map[Text, Float], seed: Int) -> GBDT",
        "Fits a histogram gradient booster on training rows only. `objective` is `binary`, `multiclass` or `regression`. The numeric parameters are `n_estimators`, `learning_rate`, `max_depth`, `min_child_weight`, `min_data_in_leaf`, `reg_lambda`, `gamma` and `max_bins`; unspecified ones use LightGBM-like defaults. The same seed gives the same trees.",
    ),
    f(
        "std::ml::GBDT::fit_valid",
        "std.ml.GBDT.fit_valid(x: Tensor[f32, N, D], y: Tensor[f32, N], vx: Tensor[f32, M, D], vy: Tensor[f32, M], objective: Text, params: Map[Text, Float], seed: Int) -> GBDT",
        "Like `fit`, with a validation split for early stopping. Put `early_stopping_rounds` in `params`: training stops after that many rounds without a better validation log loss (or RMSE for regression), and trees after the best iteration are discarded.",
    ),
    f(
        "std::ml::GBDT::predict",
        "std.ml.GBDT.predict(model: GBDT, x: Tensor[f32, N, D]) -> Tensor[f32, N]",
        "Predicted probabilities for binary, class labels for multiclass, values for regression. `model.predict(x)` is the same call.",
    ),
    f(
        "std::ml::GBDT::predict_proba",
        "std.ml.GBDT.predict_proba(model: GBDT, x: Tensor[f32, N, D]) -> Tensor[f32, ..]",
        "Class probabilities: `[N]` for binary and `[N, C]` for multiclass. Annotate the result tensor to check its shape. Not available for regression.",
    ),
    f(
        "std::ml::Scaler::fit",
        "std.ml.Scaler.fit(values: List[Float]) -> Scaler",
        "Learns the mean and the standard deviation of the training values.",
    ),
    f(
        "std::ml::LabelEncoder::fit",
        "std.ml.LabelEncoder.fit(values: List[Text]) -> LabelEncoder",
        "Learns the classes of the training values, in order; a class becomes its position.",
    ),
    f(
        "std::ml::Features::fit",
        "std.ml.Features.fit(train: Table[Row], target: Text, numeric: List[Text], categorical: List[Text]) -> Features",
        "Learns, from the training rows only, how a row becomes the input of a model: each `numeric` column standardized with its training mean and deviation (a `Date` or `Timestamp` as seconds since 1970, a `Bool` as 1 or 0), then each `categorical` column one-hot with its training classes. `target` names the column the model predicts; giving it as a feature is an error, since the model would read its answer. A column with missing values is an error.",
    ),
    f(
        "std::table::rolling",
        "std.table.rolling(t: Table[Row], name: Text, n: Int, f: (window: List[Row]) -> V) -> Table",
        "A row window of the last `n` rows, ending at the current row. `f` reduces the window; the named column holds its result. The first `n - 1` rows have no full window and are null, so the result column is `V?` (or `V?` when `f` already gives `V?`). The table is already in the order to window by; no time column is read.",
    ),
    f(
        "std::table::rolling_by",
        "std.table.rolling_by(t: Table[Row], name: Text, time: Text, duration: Duration, f: (window: List[Row]) -> V) -> Table",
        "A time window of the rows in `(t - duration, t]`, where `t` is the value of the `time` column at the current row. `time` must be a `Date` or `Timestamp` and the table must be sorted by it, or the call is an error naming the column and the `sort_by` to use. `duration` is a `std.time.duration` of seconds; a window always includes the current row. The result column is `V?`.",
    ),
    f(
        "std::table::resample",
        "std.table.resample(t: Table[Row], time: Text, interval: Text, name: Text, f: (window: List[Row]) -> V) -> Table",
        "Groups consecutive rows into UTC buckets of `interval` and reduces each bucket with `f`. The interval is a number and a unit: `s`, `m`, `h`, `d`, `w`, `mo` (`M` also means months). The result has two columns: the bucket start, of the same `Date` or `Timestamp` type as `time`, and `name`, of the type `f` gives. Rows with no time are an error, and so is a table not sorted by `time`.",
    ),
    f(
        "std::table::resample_in_zone",
        "std.table.resample_in_zone(t: Table[Row], time: Text, interval: Text, name: Text, zone: Text, f: (window: List[Row]) -> V) -> Table",
        "As `std.table.resample`, but the buckets follow the wall clock in the IANA `zone`, so a day at a DST change is 23 or 25 hours, the rule `std.time` uses. An ambiguous wall time takes its first occurrence and a nonexistent one is an error.",
    ),
    f(
        "std::table::shift",
        "std.table.shift(t: Table[Row], name: Text, n: Int) -> Table",
        "Moves the named column `n` rows down for a positive `n` (up for a negative one); the cells left empty are null. A column that cannot hold nulls is an error: declare it `V?` first, as pandas' `NaN` is a null here.",
    ),
    f(
        "std::table::diff",
        "std.table.diff(t: Table[Row], name: Text, n: Int) -> Table",
        "Replaces the named numeric column with `value - value.shift(n)`. A null on either side gives null; the first `n` rows are null. The column must be able to hold nulls (`Float?` or `Int?`).",
    ),
    f(
        "std::table::cum_sum",
        "std.table.cum_sum(t: Table[Row], name: Text) -> Table",
        "The running total of the named numeric column, in row order. A null input stays null and does not add to the total; an Int column gives an Int and a Float one a Float.",
    ),
    f(
        "std::table::rank",
        "std.table.rank(t: Table[Row], name: Text) -> Table",
        "Replaces the named column with the rank of its value among the non-null values, from 1, ties taking the smallest rank (pandas' `method=\"min\"`). Nulls stay null.",
    ),
    f(
        "std::table::take",
        "std.table.take(t: Table[Row], rows: List[Int]) -> Table[Row]\nstd.table.take(t: Table[Row], n: Int) -> Table[Row]",
        "The rows at those positions, in that order (the folds of `std.ml.k_fold`); a position may repeat. A position outside the table is an error. On a lazy table the second form keeps the first `n` surviving rows and stops reading as soon as it has them.",
    ),
    f(
        "std::time::weekday",
        "std.time.weekday(t: Timestamp | Date | Float) -> Int",
        "The day of the week in UTC, Monday 0 to Sunday 6 (as pandas' `dayofweek`). `t` is a `Timestamp`, a `Date`, or seconds since 1970.",
    ),
    f(
        "std::time::hour",
        "std.time.hour(t: Timestamp | Date | Float) -> Int",
        "The hour of the day in UTC, 0 to 23.",
    ),
    f(
        "std::time::epoch",
        "std.time.epoch(t: Timestamp | Date | Float) -> Float",
        "Seconds since 1970-01-01 UTC, the number a model reads for a time.",
    ),
    f(
        "std::time::year",
        "std.time.year(t: Timestamp | Date | Float) -> Int",
        "The calendar year in UTC of a time, which can be a `Timestamp`, a `Date` or seconds since 1970.",
    ),
    f(
        "std::time::month",
        "std.time.month(t: Timestamp | Date | Float) -> Int",
        "The month in UTC, 1 to 12.",
    ),
    f(
        "std::time::day",
        "std.time.day(t: Timestamp | Date | Float) -> Int",
        "The day of the month in UTC, 1 to 31.",
    ),
    f(
        "std::time::minute",
        "std.time.minute(t: Timestamp | Date | Float) -> Int",
        "The minute of the hour in UTC, 0 to 59.",
    ),
    f(
        "std::time::second",
        "std.time.second(t: Timestamp | Date | Float) -> Int",
        "The second of the minute in UTC, 0 to 59.",
    ),
    f(
        "std::time::date",
        "std.time.date(year: Int, month: Int, day: Int) -> Date",
        "A day written as ISO `YYYY-MM-DD` text, the same representation as a `Date` column of a `Table`. An invalid day is an error.",
    ),
    f(
        "std::time::datetime",
        "std.time.datetime(year: Int, month: Int, day: Int, hour: Int, minute: Int, second: Int) -> Timestamp",
        "An instant written as ISO `YYYY-MM-DDTHH:MM:SSZ` text, the same representation as a `Timestamp` column of a `Table`. An invalid date or time is an error.",
    ),
    f(
        "std::time::add_days",
        "std.time.add_days(t: Timestamp | Date | Float, days: Int) -> Timestamp | Date | Float",
        "A number of days later (or earlier, when negative). A `Date` gives a `Date`, a `Timestamp` gives a `Timestamp`, a number gives seconds since 1970. This is UTC arithmetic: for day-by-day work across a daylight-saving change, use `add_days_in_zone`.",
    ),
    f(
        "std::time::duration",
        "std.time.duration(seconds: Float) -> Duration",
        "A length of time. Its `seconds`, `minutes`, `hours` and `days` methods read it, `add` and `sub` combine two of them, and `compare` says which is longer.",
    ),
    f(
        "std::time::add",
        "std.time.add(t: Timestamp | Date | Float, d: Duration) -> Timestamp | Date | Float",
        "A time plus a duration, keeping the type of the time: a `Timestamp` gives a `Timestamp`, a `Date` gives a `Date` (both ISO text, shifted by the length), and a number gives seconds since 1970. `t + d` is the operator form.",
    ),
    f(
        "std::time::sub",
        "std.time.sub(t: Timestamp | Date | Float, d: Duration) -> Timestamp | Date | Float",
        "A time minus a duration, keeping the type of the time. `t - d` is the operator form.",
    ),
    f(
        "std::time::duration_add",
        "std.time.duration_add(a: Duration, b: Duration) -> Duration",
        "Two lengths of time added, as a new `Duration`. `a + b` is the operator form.",
    ),
    f(
        "std::time::duration_sub",
        "std.time.duration_sub(a: Duration, b: Duration) -> Duration",
        "The second length taken away from the first, as a new `Duration`. `a - b` is the operator form.",
    ),
    f(
        "std::time::zone_offset",
        "std.time.zone_offset(t: Timestamp | Date | Float, zone: Text) -> Result[Float, Text]",
        "The offset east of UTC in seconds at that instant in an IANA zone such as `America/Sao_Paulo`, with the daylight-saving rule for that date. An unknown zone is an `Err`.",
    ),
    f(
        "std::time::in_zone",
        "std.time.in_zone(t: Timestamp | Date | Float, zone: Text) -> Result[Text, Text]",
        "The instant written with the offset of an IANA zone (RFC 3339), for example `2026-12-03T09:30:00-03:00`. An unknown zone is an `Err`.",
    ),
    f(
        "std::time::from_zone",
        "std.time.from_zone(text: Text, zone: Text) -> Result[Float, Text]",
        "Reads an RFC 3339 wall-clock time in an IANA zone and gives seconds since 1970, applying that zone's daylight-saving rule. A wall-clock time that does not exist because the clocks went forward is an `Err`.",
    ),
    f(
        "std::time::add_days_in_zone",
        "std.time.add_days_in_zone(t: Timestamp | Date | Float, days: Int, zone: Text) -> Result[Float, Text]",
        "A number of days later keeping the wall-clock time of an IANA zone: adding a day across a daylight-saving change is 23 or 25 hours, not 24. An unknown zone, or a wall-clock time that does not exist, is an `Err`.",
    ),
    // ---- std.optim (RFC 0051, #624)
    f(
        "std::optim::SGD::new",
        "std.optim.SGD.new(learning_rate: Float, momentum: Float = 0.0) -> Optimizer",
        "Stochastic gradient descent, with optional momentum kept in the optimizer.",
    ),
    f(
        "std::optim::Adam::new",
        "std.optim.Adam.new(learning_rate: Float, beta1: Float = 0.9, beta2: Float = 0.999, epsilon: Float = 1e-8) -> Optimizer",
        "Bias-corrected Adam with persistent moment slots.",
    ),
    f(
        "std::optim::LinearWarmup::new",
        "std.optim.LinearWarmup.new(warmup_steps: Int, start_factor: Float = 0.0) -> Schedule",
        "Linear warmup multiplier from `start_factor` to 1.0 over `warmup_steps` steps.",
    ),
    f(
        "std::optim::step",
        "std.optim.step(optimizer: Optimizer, tape: Tape, t: Int? = None, accumulator: Accumulator? = None) -> StepReport",
        "Applies one update to the watched variables with gradients on `tape`. `t` is the 0-based step index required when a schedule is attached; `accumulator` gates the step until its microsteps are complete.",
    ),
    f(
        "std::optim::clip_grad_norm",
        "std.optim.clip_grad_norm(tape: Tape, max_norm: Float, eps: Float = 1e-6) -> Float",
        "Returns the pre-clip L2 norm of the gradients (pairwise-128 reduction) and scales every gradient by `min(1, max_norm / (norm + eps))`.",
    ),
    f(
        "std::optim::clip_grad_value",
        "std.optim.clip_grad_value(tape: Tape, max_value: Float) -> None",
        "Clamps every gradient element to `[-max_value, max_value]`.",
    ),
    // ---- std.autograd (RFC 0051, #623)
    f(
        "std::autograd::Tape::new",
        "std.autograd.Tape.new() -> Tape",
        "A fresh dynamic, multi-call recording. Create one per forward pass (or per training step); it becomes the active tape for differentiable `std.tensor` operations.",
    ),
    f(
        "std::autograd::watch",
        "std.autograd.watch(name: Text, value: Tensor[d, ...], trainable: Bool = true, no_decay: Bool = false) -> Var",
        "Registers a long-lived parameter once, outside any forward pass. Any active tape that sees an operation on this value records its adjoint; gradients and optimizer slots are keyed by `name`. A duplicate name is an error.",
    ),
    f(
        "std::autograd::freeze",
        "std.autograd.freeze(var: Var) -> None",
        "Marks a variable non-trainable: it gets a zero gradient and the optimizer does not change it. `var.freeze()` is the same call.",
    ),
    f(
        "std::autograd::detach",
        "std.autograd.detach(x: Tensor[d, ...]) -> Tensor[d, ...]",
        "Returns a tensor sharing the data but not the recording identity, so operations on the result are not traced.",
    ),
    f(
        "std::autograd::no_grad",
        "std.autograd.no_grad(tape: Tape, fn: () -> R) -> R",
        "Runs `fn` without recording differentiable operations; the previous scope is restored even if `fn` fails.",
    ),
    f(
        "std::autograd::retain_graph",
        "std.autograd.retain_graph(tape: Tape) -> None",
        "Keeps the recorded graph after `backward` so more backward passes can walk it.",
    ),
    f(
        "std::autograd::clear",
        "std.autograd.clear(tape: Tape) -> None",
        "Drops the nodes and accumulated gradients of a tape while keeping the current values of watched variables.",
    ),
    f(
        "std::autograd::backward",
        "std.autograd.backward(tape: Tape, loss: Tensor[d, ...] | Float, retain_graph: Bool = false, accumulate: Bool = false, scale: Float = 1.0) -> Grads",
        "Runs reverse-mode autodiff from `loss`. With `accumulate = false` gradients are replaced; with `true`, `scale * g` is added to the persistent buffer. By default the tape is consumed; `retain_graph` keeps it for another pass.",
    ),
    f(
        "std::autograd::grad",
        "std.autograd.grad(grads: Grads, var: Var) -> Result[Tensor[grad_d, ...], Text]",
        "The gradient of a watched variable, with the shape and dtype taken from the annotated result. `grad_d` is `f32` for `f16`/`bf16`/`f32` parameters and `Float` (`f64`) for `f64` parameters.",
    ),
    f(
        "std::autograd::checkpoint",
        "std.autograd.checkpoint(tape: Tape, segment: (Tape) -> R) -> R",
        "Runs `segment` on a temporary local tape, recording only its captured inputs and the closure. During `backward` the segment is recomputed and adjoints flow through the local tape, reducing peak activation memory.",
    ),
    f(
        "std::autograd::mse",
        "std.autograd.mse(prediction: Tensor[d, ...], target: Tensor[d, ...]) -> Tensor[f32, 1]",
        "Mean squared error, recorded on the active tape.",
    ),
    f(
        "std::autograd::bce",
        "std.autograd.bce(probability: Tensor[d, ...], target: Tensor[d, ...]) -> Tensor[f32, 1]",
        "Binary cross entropy from probabilities, clamped for numerical stability and recorded on the active tape.",
    ),
    f(
        "std::autograd::cross_entropy",
        "std.autograd.cross_entropy(logits: Tensor[f32, N, C], labels: Tensor[f32, N], ignore_index: Int = -100) -> Tensor[f32, 1]",
        "Softmax cross entropy with an ignored class index excluded from both numerator and denominator.",
    ),
    // ---- std.nn
    f(
        "std::nn::Tape::new",
        "std.nn.Tape.new() -> Tape",
        "A fresh recording for one training step. Create one inside the loop: its nodes and gradients are dropped at the end of the iteration.",
    ),
    f(
        "std::nn::bind",
        "std.nn.bind(tape: Tape, name: Text, value: Tensor[f32, ..]) -> Tensor[f32, ..]",
        "Registers a parameter under `name`, so `backward` accumulates its gradient and an optimizer can update it. Returns the tensor unchanged.",
    ),
    f(
        "std::nn::init",
        "std.nn.init(seed: Int, salt: Int) -> Tensor[f32, ..]",
        "Deterministic initial weights of the annotated shape, from xoshiro256** seeded with `(seed, salt)` and scaled by the fan-in. The same seed and salt always give the same tensor.",
    ),
    f(
        "std::nn::linear",
        "std.nn.linear(tape: Tape, x: Tensor[f32, N, I], weight: Tensor[f32, I, O], bias: Tensor[f32, O]) -> Tensor[f32, N, O]",
        "The Linear layer: `x @ weight + bias`. The inner dimension of the weight must be the number of columns of `x`; the bias must have the output shape. Both operands are recorded.",
    ),
    f(
        "std::nn::add",
        "std.nn.add(tape: Tape, a: Tensor[f32, ..], b: Tensor[f32, ..]) -> Tensor[f32, ..]",
        "Elementwise sum, recorded for autodiff. The two shapes must agree.",
    ),
    f(
        "std::nn::sub",
        "std.nn.sub(tape: Tape, a: Tensor[f32, ..], b: Tensor[f32, ..]) -> Tensor[f32, ..]",
        "Elementwise difference, recorded for autodiff.",
    ),
    f(
        "std::nn::mul",
        "std.nn.mul(tape: Tape, a: Tensor[f32, ..], b: Tensor[f32, ..]) -> Tensor[f32, ..]",
        "Elementwise product, recorded for autodiff.",
    ),
    f(
        "std::nn::matmul",
        "std.nn.matmul(tape: Tape, a: Tensor[f32, M, K], b: Tensor[f32, K, N]) -> Tensor[f32, M, N]",
        "Matrix product, recorded for autodiff. `[M, K] x [K]` is allowed too.",
    ),
    f(
        "std::nn::scale",
        "std.nn.scale(tape: Tape, a: Tensor[f32, ..], factor: Float) -> Tensor[f32, ..]",
        "Multiplies every element by a constant, recording the operation.",
    ),
    f(
        "std::nn::relu",
        "std.nn.relu(tape: Tape, a: Tensor[f32, ..]) -> Tensor[f32, ..]",
        "Rectified linear activation, recorded for autodiff.",
    ),
    f(
        "std::nn::sigmoid",
        "std.nn.sigmoid(tape: Tape, a: Tensor[f32, ..]) -> Tensor[f32, ..]",
        "Logistic activation, recorded for autodiff.",
    ),
    f(
        "std::nn::tanh",
        "std.nn.tanh(tape: Tape, a: Tensor[f32, ..]) -> Tensor[f32, ..]",
        "Hyperbolic tangent activation, recorded for autodiff.",
    ),
    f(
        "std::nn::softmax",
        "std.nn.softmax(tape: Tape, a: Tensor[f32, ..]) -> Tensor[f32, ..]",
        "Softmax over the last axis, recorded with its Jacobian-vector product.",
    ),
    f(
        "std::nn::sum",
        "std.nn.sum(tape: Tape, a: Tensor[f32, ..]) -> Tensor[f32, 1]",
        "Sums all elements into a scalar tensor; its gradient broadcasts back.",
    ),
    f(
        "std::nn::mean",
        "std.nn.mean(tape: Tape, a: Tensor[f32, ..]) -> Tensor[f32, 1]",
        "Averages all elements into a scalar tensor.",
    ),
    f(
        "std::nn::mse",
        "std.nn.mse(tape: Tape, prediction: Tensor[f32, ..], target: Tensor[f32, ..]) -> Tensor[f32, 1]",
        "Mean squared error, reduced to a scalar and recorded for autodiff.",
    ),
    f(
        "std::nn::bce",
        "std.nn.bce(tape: Tape, probability: Tensor[f32, ..], target: Tensor[f32, ..]) -> Tensor[f32, 1]",
        "Binary cross entropy from probabilities in (0, 1), clamped for numerical stability.",
    ),
    f(
        "std::nn::cross_entropy",
        "std.nn.cross_entropy(tape: Tape, logits: Tensor[f32, N, C], labels: Tensor[f32, N]) -> Tensor[f32, 1]",
        "Softmax cross entropy from logits and class indices, recorded for autodiff.",
    ),
    f(
        "std::nn::backward",
        "std.nn.backward(tape: Tape, loss: Tensor[f32, 1], retain_graph: Bool = false, accumulate: Bool = false, scale: Float = 1.0) -> Grads",
        "Runs the reverse pass and stores one gradient per parameter name. The loss must have been computed on this tape.",
    ),
    f(
        "std::nn::grad",
        "std.nn.grad(grads: Grads, name: Text) -> Tensor[f32, ..]",
        "A gradient by parameter name, with the shape from the annotated result. `grads.get(name)` is the same call without a shape check.",
    ),
    f(
        "std::nn::param",
        "std.nn.param(tape: Tape, name: Text) -> Tensor[f32, ..]",
        "The current value of a parameter after `step`, with the shape from the annotated result. Use it to carry weights into the next loop iteration.",
    ),
    f(
        "std::nn::SGD::new",
        "std.nn.SGD.new(learning_rate: Float) -> SGD",
        "Plain stochastic gradient descent: `parameter -= learning_rate * gradient`.",
    ),
    f(
        "std::nn::Adam::new",
        "std.nn.Adam.new(learning_rate: Float, beta1: Float, beta2: Float, epsilon: Float) -> Adam",
        "Adam with bias correction. Moments are kept in the optimizer, so a fresh tape does not reset them. `beta1` and `beta2` must be in [0, 1) and `epsilon` positive.",
    ),
    f(
        "std::nn::step",
        "std.nn.step(optimizer: SGD | Adam, tape: Tape, t: Int? = None, accumulator: Accumulator? = None) -> StepReport",
        "Applies the gradients of the last `backward` to the parameters of `tape`. `optimizer.step(tape)` is the same call.",
    ),
    // ---- sparse
    f(
        "std::sparse::from_rows",
        "std.sparse.from_rows(rows: List[List[(Int, Float)]], cols: Int) -> Sparse",
        "A matrix with one row per item of `rows`, each a list of `(column, value)` in any order, and `cols` columns. Values given twice for one place are added; zeros are not stored. A column from `cols` on is an error.",
    ),
    f(
        "std::sparse::from_triplets",
        "std.sparse.from_triplets(rows: Int, cols: Int, triplets: List[(Int, Int, Float)]) -> Sparse",
        "A `rows` by `cols` matrix from `(row, column, value)` in any order. Values given twice for one place are added; a place outside the matrix is an error.",
    ),
    f(
        "std::sparse::from_dense",
        "std.sparse.from_dense(t: Tensor[T, R, C]) -> Sparse",
        "The values of a tensor of 2 dimensions that are not zero, as `f32`.",
    ),
    // ---- metrics
    f(
        "std::metrics::count",
        "std.metrics.count(name: Text, labels: Map[Text, Text] = {}, by: Int = 1)",
        "Adds `by` (1 if left out) to the counter called `name`. The server lists it in `/metrics` when it runs with `--metrics`, under its own name with its own `# TYPE`: `name`, or `name{label=\"value\"}` with labels, so `std.metrics.count(\"jobs_total\", {\"status\": \"done\"})` is `jobs_total{status=\"done\"}`. A name is letters, digits, `_` and `:` and does not start with a digit (anything else is an error, because `/metrics` lists the name as it is), label names the same without `:`; at most 1,000 label sets per name. Needs no capability.",
    ),
    f(
        "std::metrics::set",
        "std.metrics.set(name: Text, value: Float, labels: Map[Text, Text] = {})",
        "Sets the gauge called `name` to `value`, an `Int` or a `Float`: a number that goes up and down, such as the entries of a cache. The last call wins. The server lists it in `/metrics` when it runs with `--metrics`, under its own name with `# TYPE name gauge`: `name value`, or `name{label=\"value\"} value` with labels. A value that is not finite is listed as `NaN`, `+Inf` or `-Inf`. The name and the labels follow the rules of `std.metrics.count`, with at most 1,000 label sets per name, and a name is a counter or a gauge, not both (using one for the other is an error). Needs no capability.",
    ),
    f(
        "std::metrics::auc",
        "std.metrics.auc(scores: List[Float] | Tensor[f64, N], labels: List[Int] | Tensor[i64, N]) -> Float",
        "Rank-based ROC AUC with average ranks for ties, matching scikit-learn's `roc_auc_score`. Scores order with `-0.0 == 0.0` and NaN last; a single-class input gives `0.5`.",
    ),
    f(
        "std::metrics::rank_sum",
        "std.metrics.rank_sum(scores: List[Float] | Tensor[f64, N], labels: List[Int] | Tensor[i64, N]) -> Float",
        "Sum of the average ranks of the positive labels, with the minimum positive rank sum `pos * (pos + 1) / 2` subtracted. `auc` divides this by `pos * neg`.",
    ),
    f(
        "std::metrics::f1",
        "std.metrics.f1(scores: List[Float] | Tensor[f64, N], labels: List[Int] | Tensor[i64, N], threshold: Float = 0.5) -> Float",
        "Binary F1 of `scores >= threshold` against 0/1 `labels`: `2 * tp / (2 * tp + fp + fn)`, or `0.0` when there are no positive predictions or labels.",
    ),
    f(
        "std::metrics::log_loss",
        "std.metrics.log_loss(probabilities: List[Float] | Tensor[f64, N], labels: List[Int] | Tensor[i64, N]) -> Float",
        "Binary log loss of probabilities against 0/1 `labels`, with probabilities clipped to `[1e-15, 1 - 1e-15]` and deterministic pairwise-128 summation.",
    ),
    // ---- log
    f(
        "std::log::debug",
        "std.log.debug(message: Text, fields: Map[Text, Text] = {})",
        "Writes a line at the level `debug`, for what helps while a program is being written. The line goes to the standard error. With `--log-format json` it is `{\"ts\": ..., \"level\": ..., \"message\": ..., <fields>}`; otherwise (and under `telvax run` and `telvax test`) it is `level message key=value`. A field called `ts`, `level` or `message` is left out. Inside a request of `telvax serve` the line also has the `trace_id` of the request and its `request_id`, unless the fields have their own. A line below `--log-level` (`info` by default) is not written. Needs no capability.",
    ),
    f(
        "std::log::info",
        "std.log.info(message: Text, fields: Map[Text, Text] = {})",
        "Writes a line at the level `info`, for what happened in the normal way. The line goes to the standard error. With `--log-format json` it is `{\"ts\": ..., \"level\": ..., \"message\": ..., <fields>}`; otherwise (and under `telvax run` and `telvax test`) it is `level message key=value`. A field called `ts`, `level` or `message` is left out. Inside a request of `telvax serve` the line also has the `trace_id` of the request and its `request_id`, unless the fields have their own. A line below `--log-level` (`info` by default) is not written. Needs no capability.",
    ),
    f(
        "std::log::warn",
        "std.log.warn(message: Text, fields: Map[Text, Text] = {})",
        "Writes a line at the level `warn`, for what went wrong but did not stop the work. The line goes to the standard error. With `--log-format json` it is `{\"ts\": ..., \"level\": ..., \"message\": ..., <fields>}`; otherwise (and under `telvax run` and `telvax test`) it is `level message key=value`. A field called `ts`, `level` or `message` is left out. Inside a request of `telvax serve` the line also has the `trace_id` of the request and its `request_id`, unless the fields have their own. A line below `--log-level` (`info` by default) is not written. Needs no capability.",
    ),
    f(
        "std::log::error",
        "std.log.error(message: Text, fields: Map[Text, Text] = {})",
        "Writes a line at the level `error`, for what failed. The line goes to the standard error. With `--log-format json` it is `{\"ts\": ..., \"level\": ..., \"message\": ..., <fields>}`; otherwise (and under `telvax run` and `telvax test`) it is `level message key=value`. A field called `ts`, `level` or `message` is left out. Inside a request of `telvax serve` the line also has the `trace_id` of the request and its `request_id`, unless the fields have their own. A line below `--log-level` (`info` by default) is not written. Needs no capability.",
    ),
    // ---- env
    f(
        "std::plot::bar",
        "std.plot.bar(labels: List[Text], values: List[Float], title: Text) -> Text",
        "A bar chart: one bar for each label, with a grid and the numbers of the vertical axis, 640 by 400. `labels` and `values` have the same length and `values` are finite numbers (a negative one hangs below the zero line); a label longer than 10 characters is cut for the axis. An empty list is an error.",
    ),
    f(
        "std::plot::line",
        "std.plot.line(xs: List[Float], ys: List[Float], title: Text) -> Text",
        "One series as a line, `ys` against `xs`, with a marker on each point when there are 60 or fewer. The points are joined in the order of `xs`. For dates, use the seconds of a time. `xs` and `ys` have the same length and are finite numbers. An empty list is an error.",
    ),
    f(
        "std::plot::lines",
        "std.plot.lines(xs: List[Float], series: Map[Text, List[Float]], title: Text) -> Text",
        "Several series against the same `xs`, each in its own color, with a legend of their names; the series are drawn in the order of their names. Each series has as many values as `xs`. The daily average of two scores, for instance: `lines(days, {\"textblob\": a, \"vader\": b}, \"Sentiment\")`.",
    ),
    f(
        "std::plot::density",
        "std.plot.density(values: List[Float], bins: Int, title: Text) -> Text",
        "A histogram scaled so that its area is 1, with the kernel density estimate drawn over it: a Gaussian kernel with the bandwidth of Scott's rule (the standard deviation times `n^(-1/5)`), as seaborn's `histplot(kde=True)` and SciPy's `gaussian_kde` use by default. `bins` from 1 to 1000.",
    ),
    f(
        "std::plot::box",
        "std.plot.box(groups: Map[Text, List[Float]], title: Text) -> Text",
        "A box plot for each group, in the order of their names: the box from the first to the third quartile (linear interpolation, as NumPy's default), a line at the median, whiskers to the furthest values within 1.5 times the height of the box (Tukey), and the values beyond them as circles. Every group needs a value.",
    ),
    f(
        "std::plot::scatter",
        "std.plot.scatter(xs: List[Float], ys: List[Float], groups: List[Text], title: Text) -> Text",
        "A point at each `(xs[i], ys[i])`. `groups` gives each point its group, as seaborn's `hue`: each group gets its own color and a line of the legend, in the order of their names. An empty `groups` draws every point in one color, with no legend. `xs`, `ys` and a non-empty `groups` have the same length. Petal length against width by species, for instance: `scatter(t.petal_length, t.petal_width, t.species, \"Petals\")`.",
    ),
    f(
        "std::plot::axis_titles",
        "std.plot.axis_titles(svg: Text, x: Text, y: Text) -> Text",
        "A chart of `std.plot` with a title under the horizontal axis and one beside the vertical axis: `axis_titles(bar(...), \"region\", \"sales\")`. An empty title is left out.",
    ),
    f(
        "std::plot::histogram",
        "std.plot.histogram(values: List[Float], bins: Int, title: Text) -> Text",
        "How the `values` are spread: `bins` bars (from 1 to 1000) of equal width between the smallest value and the largest, each as high as the number of values in it; the largest value is in the last bar. The values are finite numbers and there is at least one.",
    ),
    f(
        "std::env::args",
        "std.env.args() -> List[Text]",
        "The words after the function name in `telvax run app.tvx main ...`, as they were written (the flags that `run` itself reads, such as `--allow`, are not in the list). It is empty when the program is not started by `telvax run`. Needs no permission.",
    ),
    f(
        "std::process::exit",
        "std.process.exit(code: Int) -> Never",
        "Ends the program at once with the status `code`, from 0 to 255 (0 is success). The output written so far is flushed. It does not return, so it can end any branch. A `main` that returns an `Err` ends the program with status 1 and the error on the standard error without it.",
    ),
    f(
        "std::env::get",
        "std.env.get(name: Text) -> Text?",
        "The value of an environment variable, or `None` if it is not set. Needs `env`.",
    ),
    f(
        "std::env::set",
        "std.env.set(name: Text, value: Text)",
        "Sets a variable for this program: later calls to `std.env.get(name)` in the same program see `value`. It does not change the environment of the process that started the program (that is not safe when other threads are running), and the value is gone when the program ends. Needs `env`.",
    ),
    f(
        "std::process::cwd",
        "std.process.cwd() -> Text",
        "The working directory as an absolute path with `/` separators. Needs no capability.",
    ),
    f(
        "std::process::run",
        "std.process.run(command: Text, args: List[Text]) -> Result[(Int, Text, Text), Text]",
        "Runs another program and waits for it. The result is `(status, stdout, stderr)`; the streams are text even when the program wrote bytes (invalid UTF-8 becomes the replacement character). A command that cannot be started gives an `Err`. A command that exits with a non-zero status is still `Ok` with that status. `telvax serve` and the playground refuse it with an error: a service cannot let a request start a program on the host. Needs `process`.",
    ),
    f(
        "std::process::run_with",
        "std.process.run_with(command: Text, args: List[Text], input: Text, timeout_seconds: Float) -> Result[(Int, Text, Text), Text]",
        "Like `std.process.run`, but sends `input` to the child's standard input and kills it when it has not finished in `timeout_seconds`. A timeout is an `Err` with that reason. Needs `process`.",
    ),
    f(
        "std::env::live",
        "std.env.live() -> Bool",
        "Whether the program runs against the real services (`--live`, or `TELVAX_LIVE=1` for a binary of `telvax build`) and not their offline stand-ins: a program can check a key as soon as it gets one, or say on its page which mode it is in. Needs no capability.",
    ),
    // ---- json
    f(
        "std::json::stringify",
        "std.json.stringify(value) -> Text\nstd.json.stringify(value, indent: Int) -> Text",
        "The value as JSON text. `None` is `null` and `Some(x)` is just `x`. With `indent`, the text has one item per line, indented by that many spaces per level, as `json.dumps(value, indent=2)` of Python does; `indent` 0 or less gives the same compact text as without it.",
    ),
    f(
        "std::json::parse",
        "std.json.parse(text: Text) -> Result[T, Text]",
        "Reads JSON into the type written in the annotation: `let q: Result[Query, Text] = std.json.parse(body)`. A field typed `T?` may be left out of the object, and is `None`; any other missing field is an error. The error says what did not fit. Annotated `Result[Value, Text]` (`std.json.Value`), it reads any JSON, for data whose shape is only known as the program runs.",
    ),
    // ---- test
    f(
        "std::test::assert",
        "std.test.assert(condition: Bool)",
        "Fails the test, with `assertion failed`, if the condition is false.",
    ),
    f(
        "std::test::assert_eq",
        "std.test.assert_eq(left, right)",
        "Fails the test, showing both values, if they are not equal. Comparing two different types is a compile error.",
    ),
    f(
        "std::test::assert_msg",
        "std.test.assert_msg(condition: Bool, message: Text)",
        "Like `assert`, with your message.",
    ),
    f(
        "std::test::fail",
        "std.test.fail(message: Text) -> Never",
        "Fails the test with the message.",
    ),
    f(
        "std::test::mock",
        "std.test.mock(target, replacement)",
        "Replaces a function with another of the same type until `reset_mocks`. `target` is the function, or the path of a std function as `Text`.",
    ),
    f(
        "std::test::calls",
        "std.test.calls(target) -> Int",
        "How many times a mocked function was called. A function that was not mocked is an error.",
    ),
    f(
        "std::test::reset_mocks",
        "std.test.reset_mocks()",
        "Removes every mock.",
    ),
    // ---- debug
    f(
        "std::debug::dbg",
        "std.debug.dbg(value: T, label: Text) -> T",
        "Writes `label = value` to the standard error and returns the value, so it can be put in the middle of an expression.",
    ),
    // ---- dist
    f(
        "std::dist::map",
        "std.dist.map(items: List[T], work: (T) -> U) -> List[U]",
        "Like `std.iter.map`, but `work` must be the name of a top-level function. It runs on local threads, or on the machines of `--workers`, or on Ray from Python.",
    ),
    // ---- http
    f(
        "std::http::Status::BadRequest",
        "std.http.Status.BadRequest(message: Text) -> Status",
        "An HTTP 400. Returning it as the `Err` of an `@endpoint` function answers with that status.",
    ),
    f(
        "std::http::Status::Unauthorized",
        "std.http.Status.Unauthorized(message: Text) -> Status",
        "An HTTP 401.",
    ),
    f(
        "std::http::Status::Forbidden",
        "std.http.Status.Forbidden(message: Text) -> Status",
        "An HTTP 403.",
    ),
    f(
        "std::http::Status::NotFound",
        "std.http.Status.NotFound(message: Text) -> Status",
        "An HTTP 404.",
    ),
    f(
        "std::http::Status::Unprocessable",
        "std.http.Status.Unprocessable(message: Text) -> Status",
        "An HTTP 422.",
    ),
    f(
        "std::http::Response::new",
        "std.http.Response.new(body: T) -> Response",
        "An answer with status 200, no headers and `body` written as JSON.",
    ),
    f(
        "std::http::Response::text",
        "std.http.Response.text(body: Text) -> Response",
        "An answer with status 200 whose body is the text as it is, not written as JSON, with `content-type: text/plain; charset=utf-8`. `.status` and `.header` work as for any `Response`; a `.header(\"content-type\", ...)` replaces the content type.",
    ),
    f(
        "std::http::Response::html",
        "std.http.Response.html(body: Text) -> Response",
        "The same as `text`, with `content-type: text/html; charset=utf-8`: a page.",
    ),
    f(
        "std::http::Response::bytes",
        "std.http.Response.bytes(body: Bytes, content_type: Text) -> Response",
        "An answer with status 200 whose body is the bytes as they are, with the given `content-type`: an image, a PDF, a file to download (add `.header(\"content-disposition\", \"attachment; filename=report.csv\")`). An empty content type is an error.",
    ),
    f(
        "std::http::Response::events",
        "std.http.Response.events(producer: fn(Sink)) -> Response",
        "An answer of `text/event-stream`. The server calls `producer` while the client reads; each `sink.send(...)` is one event. `.status` and `.header` work as for any `Response`.",
    ),
    f(
        "std::http::Status::Internal",
        "std.http.Status.Internal(message: Text) -> Status",
        "An HTTP 500.",
    ),
    // ---- ai
    f(
        "std::ai::embeddings::OllamaEmbedder::new",
        "std.ai.embeddings.OllamaEmbedder.new(model: Text) -> OllamaEmbedder",
        "An embedder for a model such as `nomic-embed-text`. With `--live` it asks an Ollama server (needs `net`); otherwise a deterministic stand-in makes the vector.",
    ),
    f(
        "std::ai::llm::OpenAIClient::new",
        "std.ai.llm.OpenAIClient.new(model: Text) -> OpenAIClient",
        "A client for a language model. With `--live` it calls the OpenAI API (needs `net`); otherwise it answers with a fixed stand-in text that quotes the question.",
    ),
    // ---- db
    f(
        "std::db::postgres::PostgresClient::connect",
        "std.db.postgres.PostgresClient.connect(url: Text) -> PostgresClient",
        "A SQL client for a PostgreSQL server. The connection is opened by the first statement. Needs `--live` and the `net` permission.",
    ),
    f(
        "std::db::pgvector::PgVectorClient::connect",
        "std.db.pgvector.PgVectorClient.connect(url: Text) -> PgVectorClient",
        "A vector store. With `--live` and a `postgres://` address it uses PostgreSQL with pgvector (needs `net`); otherwise it is a store in memory.",
    ),
    // ---- vecstore
    f(
        "std::vecstore::new",
        "std.vecstore.new(dim: Int, metric: Text) -> VecStore[D, Row]",
        "An empty local store of `f32` vectors of dimension `dim`. `metric` is `cosine`, `dot` or `l2`. The dimension and the metadata row type come from the annotation: `let store: VecStore[768, Doc] = std.vecstore.new(768, \"cosine\")`. Both `store.dim()` and `store.metric()` can be read back. Needs no capability.",
    ),
    f(
        "std::vecstore::insert",
        "std.vecstore.insert(store: VecStore[D, Row], vector: Tensor[f32, D], metadata: Row) -> u64",
        "Adds one vector and its metadata, and gives the id to `remove`. The vector must have the store's dimension and the metadata must be the row type of the annotation, checked before the program runs. Insertion order breaks ties in a search.",
    ),
    f(
        "std::vecstore::remove",
        "std.vecstore.remove(store: VecStore[D, Row], id: u64) -> Bool",
        "Removes the row with this id, if it is there, and says whether one was removed.",
    ),
    f(
        "std::vecstore::len",
        "std.vecstore.len(store: VecStore[D, Row]) -> u64",
        "How many vectors the store holds.",
    ),
    f(
        "std::vecstore::metric",
        "std.vecstore.metric(store: VecStore[D, Row]) -> Text",
        "The similarity of the store: `cosine`, `dot` or `l2`.",
    ),
    f(
        "std::vecstore::dim",
        "std.vecstore.dim(store: VecStore[D, Row]) -> u64",
        "The declared dimension of the vectors.",
    ),
    f(
        "std::vecstore::search",
        "std.vecstore.search(store: VecStore[D, Row], query: Tensor[f32, D], k: Int) -> List[(f32, Row)]\nstd.vecstore.search(store: VecStore[D, Row], query: Tensor[f32, D], k: Int, filter: (Row) -> Bool) -> List[(f32, Row)]",
        "The `k` most similar rows, highest score first, as `(score, metadata)` pairs. `filter` keeps only the rows for which it is true. Scores use the store's similarity: cosine and dot are larger when closer, `l2` is the negative distance so it is larger when closer too. Equal scores keep insertion order, so the result is deterministic. Needs no capability.",
    ),
    f(
        "std::vecstore::save",
        "std.vecstore.save(store: VecStore[D, Row], path: Text) -> Result[(), Text]",
        "Writes the vectors as an `F32` tensor named `vectors` in a safetensors file; the dimension, similarity, row type and metadata rows are in its `__metadata__`. Needs `fs.write`.",
    ),
    f(
        "std::vecstore::load",
        "std.vecstore.load(path: Text) -> Result[VecStore[D, Row], Text]",
        "Reads a file written by `save` as the type in the annotation: `let s: Result[VecStore[768, Doc], Text] = std.vecstore.load(path)`. A file of another format, a newer version or a bad shape is an `Err` that says why. The file holds data only: nothing in it is run. Needs `fs.read`.",
    ),
    f(
        "std::vecstore::cosine",
        "std.vecstore.cosine(a: Tensor[f32, D], b: Tensor[f32, D]) -> f32",
        "Cosine similarity of two vectors, from -1 to 1. A zero vector has similarity 0 with everything. The two dimensions must agree.",
    ),
    f(
        "std::vecstore::dot",
        "std.vecstore.dot(a: Tensor[f32, D], b: Tensor[f32, D]) -> f32",
        "Dot product of two vectors of the same dimension. The two dimensions must agree.",
    ),
    f(
        "std::vecstore::l2",
        "std.vecstore.l2(a: Tensor[f32, D], b: Tensor[f32, D]) -> f32",
        "Negative Euclidean distance, so a larger value means the vectors are closer and the result sorts like `cosine` and `dot`. The two dimensions must agree.",
    ),
    f(
        "std::vecstore::embed",
        "std.vecstore.embed(text: Text) -> Tensor[f32, 768]",
        "The offline stand-in embedder: a deterministic, L2-normalised bag of hashed lowercase words from the same function the RAG tests use. Texts that share words get a higher cosine similarity. With a real model, call `OllamaEmbedder.embed(text)` instead and pass its vector to the store. Needs no capability.",
    ),
    f(
        "std::quantization::quantize_nf4",
        "std.quantization.quantize_nf4(w: Tensor[d, ...], compute_dtype?: Text, block_size?: Int, double_quant?: Bool) -> Result[QuantizedTensor, Text]",
        "Blockwise NF4 quantization (RFC 0053): 16-entry canonical codebook, block-64 absmax, affine uint8 double quantization and low-nibble-first packed codes. `compute_dtype` is `bf16` (default) or `f16`.",
    ),
    f(
        "std::quantization::dequantize_nf4",
        "std.quantization.dequantize_nf4(q: QuantizedTensor) -> Tensor[bf16|f16, ...]",
        "Dequantizes `q` back into a tensor of its compute dtype (round-to-nearest-even).",
    ),
    f(
        "std::quantization::quantized_matmul",
        "std.quantization.quantized_matmul(q: QuantizedTensor, x: Tensor[d, ..., K]) -> Tensor[d, ..., Out]",
        "Computes `x @ dequantized(q)^T` with `f32` pairwise-128 accumulation (RFC 0048/0050).",
    ),
    f(
        "std::quantization::quantize_model_nf4",
        "std.quantization.quantize_model_nf4(model: CausalLM, compute_dtype?: Text, block_size?: Int, double_quant?: Bool) -> Result[CausalLM, Text]",
        "Replaces the frozen base linear projections of a `CausalLM` with NF4 handles, leaving embeddings, norms, `lm_head` and LoRA adapters untouched.",
    ),
    f(
        "std::lora::Options::new",
        "std.lora.Options.new(r: Int, alpha?: Float, dropout?: Float, targets?: List[Text], use_rslora?: Bool) -> Options",
        "LoRA adapter options: rank `r`, scaling `alpha / r` (or `alpha / sqrt(r)` for rsLoRA), dropout, and Hugging Face target projection names.",
    ),
    f(
        "std::lora::wrap",
        "std.lora.wrap(model: CausalLM, opts: Options, seed?: Int) -> Result[LoRAModel, Text]",
        "Wraps a causal LM with trainable low-rank `A`/`B` adapters on each target projection. `A` is seeded uniformly and `B` starts at zero, so the wrapped model matches the base at step 0; base weights stay frozen.",
    ),
    f(
        "std::lora::params",
        "std.lora.params(model: LoRAModel) -> Map[Text, Tensor]",
        "The named `lora_A` / `lora_B` parameter tensors of the wrapped model in PEFT key order.",
    ),
    f(
        "std::lora::set_eval",
        "std.lora.set_eval(model: LoRAModel, eval: Bool) -> ()",
        "Enables or disables LoRA dropout (`true` disables it).",
    ),
    f(
        "std::lora::merge",
        "std.lora.merge(model: LoRAModel) -> Result[(), Text]",
        "Folds `scale * B @ A` into the base weights in place, tracking the delta for `unmerge`. Cannot merge an NF4-quantized base or merge twice.",
    ),
    f(
        "std::lora::unmerge",
        "std.lora.unmerge(model: LoRAModel) -> Result[(), Text]",
        "Subtracts the folded delta and restores the original base weights.",
    ),
    f(
        "std::lora::merged_model",
        "std.lora.merged_model(model: LoRAModel) -> Result[CausalLM, Text]",
        "Returns a plain `CausalLM` with the adapters folded into its weights.",
    ),
    f(
        "std::lora::save_adapter",
        "std.lora.save_adapter(model: LoRAModel, dir: Text) -> Result[(), Text]",
        "Writes PEFT-compatible `adapter_model.safetensors` and `adapter_config.json` into `dir`.",
    ),
    f(
        "std::lora::load_adapter",
        "std.lora.load_adapter(model: LoRAModel, dir: Text) -> Result[(), Text]",
        "Loads PEFT `lora_A` / `lora_B` tensors and validates `adapter_config.json` against the model and its `Options`.",
    ),
    f(
        "std::lora::save_merged",
        "std.lora.save_merged(model: LoRAModel, dir: Text) -> Result[(), Text]",
        "Writes `model.safetensors`, `config.json` and the tokenizer in Hugging Face layout, readable by `std.transformer.load`.",
    ),
    f(
        "std::lora::sft_loss",
        "std.lora.sft_loss(model: LoRAModel, batch: Batch) -> Tensor[f32, 1]",
        "Mean shifted cross-entropy of the wrapped model over a batch, ignoring `-100` prompt and padding labels.",
    ),
    f(
        "std::lora::Trainer::new",
        "std.lora.Trainer.new(model: LoRAModel, optimizer: AdamW, schedule?: Schedule, accum?: Int, seed?: Int) -> LoraTrainer",
        "Creates a native training state holding FP32 AdamW slots, an optional cosine schedule, gradient accumulation and a seeded xoshiro256** generator.",
    ),
    f(
        "std::lora::train_step",
        "std.lora.train_step(trainer: LoraTrainer, model: LoRAModel, batch: Batch, max_grad_norm?: Float) -> Result[Float?, Text]",
        "Runs one micro-batch through the LoRA backward pass, accumulates gradients, clips their norm and steps AdamW when ready, returning `Some(loss)` on an optimizer step.",
    ),
    f(
        "std::optim::AdamW::new",
        "std.optim.AdamW.new(lr: Float, beta1?: Float, beta2?: Float, eps?: Float, weight_decay?: Float, loss_scale?: Float, master_weights?: Bool) -> AdamW",
        "AdamW optimizer with FP32 `m`, `v` and master-weight slots.",
    ),
    f(
        "std::optim::CosineSchedule::new",
        "std.optim.CosineSchedule.new(total_steps: Int, min_lr?: Float, warmup_steps?: Int, base_lr?: Float) -> Schedule",
        "Cosine learning-rate schedule with linear warmup.",
    ),
    f(
        "std::optim::accumulate",
        "std.optim.accumulate(n: Int) -> Accumulator",
        "An accumulator that averages gradients over `n` micro-batches before an optimizer step.",
    ),
    f(
        "std::data::load_jsonl",
        "std.data.load_jsonl(path: Text) -> Result[Dataset, Text]",
        "Reads a JSONL SFT corpus with prompt and completion text fields.",
    ),
    f(
        "std::data::load_parquet",
        "std.data.load_parquet(path: Text, prompt_col: Text, completion_col: Text) -> Result[Dataset, Text]",
        "Reads the prompt and completion string columns of a Parquet SFT corpus.",
    ),
    f(
        "std::data::encode_sft",
        "std.data.encode_sft(dataset: Dataset, tokenizer: Tokenizer, max_seq_len: Int, add_eos?: Bool) -> Result[EncodedDataset, Text]",
        "Tokenizes prompts and completions into `input_ids` and `labels`, masking every prompt token with `-100` and optionally appending EOS.",
    ),
    f(
        "std::data::batches",
        "std.data.batches(encoded: EncodedDataset, batch_size: Int, pad_token_id: Int, shuffle?: Bool, seed?: Int) -> Result[List[Batch], Text]",
        "Right-pads encoded samples with `pad_token_id`, sets `attention_mask` to `true` for real tokens and pads `labels` with `-100`. `shuffle` uses a seeded xoshiro256** generator.",
    ),
    f(
        "std::checkpoint::State::new",
        "std.checkpoint.State.new(params: Map[Text, Tensor], optimizer?: AdamW, schedule?: Schedule, rng?: Generator, step?: Int, epoch?: Int, seed?: Int, meta?: Map[Text, Text]) -> State",
        "Pure snapshot of parameters, FP32 optimizer slots, schedule, 4×u64 RNG state, progress and metadata (RFC 0054).",
    ),
    f(
        "std::checkpoint::save",
        "std.checkpoint.save(dir: Text, state: State, force?: Bool) -> Result[(), Text]",
        "Atomically writes a versioned checkpoint directory with 2 GiB safetensors shards, SHA-256 checksums, optional PEFT adapter files and `checkpoint.json`.",
    ),
    f(
        "std::checkpoint::load",
        "std.checkpoint.load(dir: Text) -> Result[State, Text]",
        "Verifies manifest format, version, shard checksums, keys, optimizer slots, RNG algorithm and scheduler compatibility, then restores a `State`.",
    ),
    f(
        "std::eval::perplexity",
        "std.eval.perplexity(model: CausalLM, dataset: EncodedDataset, batch_size: Int) -> Result[Float, Text]",
        "Exponentiated mean shifted NLL over supervised (`!= -100`) tokens with `f32` accumulation.",
    ),
    f(
        "std::eval::exact_match",
        "std.eval.exact_match(model: CausalLM, tokenizer: Tokenizer, prompts: List[Text], references: List[Text], generate_opts: Map[Text, Float], seed?: Int) -> Result[Float, Text]",
        "Fraction of generations equal to references after whitespace collapse and lowercasing; deterministic with greedy decoding or a fixed seed.",
    ),
    f(
        "std::eval::latency",
        "std.eval.latency(model: CausalLM, tokenizer: Tokenizer, prompts: List[Text], generate_opts: Map[Text, Float], warmup?: Int, runs?: Int) -> Result[LatencyReport, Text]",
        "Measures p50/p95 per-request latency, median TTFT and generated tokens/s over `warmup` + `runs` generations.",
    ),
    f(
        "std::text::unescape_html",
        "std.text.unescape_html(text: Text) -> Text",
        "Decodes HTML entities (`&amp;`, `&lt;`, `&quot;`, numeric decimal/hex and common Latin-1 names), as `html.unescape` does for social-media comments.",
    ),
    f(
        "std::text::remove_emoji",
        "std.text.remove_emoji(text: Text) -> Text",
        "Removes emoji codepoints and their variation selectors, ZWJ, skin-tone and keycap extensions from the text.",
    ),
    f(
        "std::tensor::sqrt",
        "std.tensor.sqrt(t: Tensor[d, dims]) -> Tensor[d, dims]",
        "Element-wise square root, in the accumulator precision of the input.",
    ),
    f(
        "std::tensor::clip",
        "std.tensor.clip(t: Tensor[d, dims], min: Float, max: Float) -> Tensor[d, dims]",
        "Clamps every element between `min` and `max`.",
    ),
    f(
        "std::tensor::cumsum",
        "std.tensor.cumsum(t: Tensor[d, N]) -> Tensor[d, N]",
        "Inclusive cumulative sum along a rank-1 tensor.",
    ),
    f(
        "std::tensor::argsort",
        "std.tensor.argsort(t: Tensor[d, N]) -> Tensor[i64, N]",
        "Indices that sort a rank-1 tensor in ascending order; ties break by lowest index, as `np.argsort`.",
    ),
    f(
        "std::tensor::argmin",
        "std.tensor.argmin(t: Tensor[d, dims], axis?: Int, keepdims?: Bool) -> Int | Tensor[i64, dims]",
        "Index of the minimum value along `axis` (or of the whole tensor), with `axis` negative counting from the end.",
    ),
    f(
        "std::tensor::searchsorted",
        "std.tensor.searchsorted(edges: Tensor[d, E], values: Tensor[d, V], side?: Text) -> Tensor[i64, V]",
        "Insertion indices for `values` in the sorted `edges`, with `side` `\"right\"` (default) or `\"left\"`, as `np.searchsorted`.",
    ),
    f(
        "std::tensor::bincount",
        "std.tensor.bincount(t: Tensor[d, N], minlength?: Int) -> Tensor[f64, M]",
        "Counts of each non-negative integer in `t`, with at least `minlength` bins, as `np.bincount`.",
    ),
    f(
        "std::tensor::quantile",
        "std.tensor.quantile(t: Tensor[d, N], q: Float) -> Float",
        "Linear-interpolated `q`-quantile (`0 <= q <= 1`) of the non-NaN values of a rank-1 tensor, as `np.quantile`.",
    ),
    f(
        "std::tensor::unique_counts",
        "std.tensor.unique_counts(t: Tensor[d, N]) -> (Tensor[f64, K], Tensor[f64, K])",
        "Sorted distinct values and their counts, ignoring NaN, as `np.unique(..., return_counts=True)`.",
    ),
    f(
        "std::tensor::pairwise_distances",
        "std.tensor.pairwise_distances(t: Tensor[d, N, D]) -> Tensor[f64, N, N]",
        "Euclidean distances between every pair of rows via `||x_i||² + ||x_j||² - 2 x_i·x_j`.",
    ),
    f(
        "std::tensor::from_vec_dyn",
        "std.tensor.from_vec_dyn(xs: List[Float]) -> Tensor[f64, N]",
        "A rank-1 `f64` tensor whose length is inferred at runtime, without a static dimension annotation.",
    ),
    f(
        "std::tensor::reshape_as",
        "std.tensor.reshape_as(t: Tensor[d, dims], shape: List[Int]) -> Tensor[d, dims]",
        "Reinterprets the buffer of `t` with a runtime `shape` that has the same number of elements.",
    ),
    f(
        "std::tensor::load_npy",
        "std.tensor.load_npy(path: Text) -> Tensor[f64, dims]",
        "Reads a C-order NumPy `.npy` v1/v2/v3 array (`<f8`, `<f4`, `<i8`, `<i4`) into an `f64` tensor with the shape from its header.",
    ),
    f(
        "std::tensor::save_npy",
        "std.tensor.save_npy(path: Text, t: Tensor[d, dims]) -> ()",
        "Writes an `f64` tensor as a C-order `.npy` v1.0 file with `<f8` elements.",
    ),
    f(
        "std::ml::medoid",
        "std.ml.medoid(points: Tensor[f64, N, D], weights: Tensor[f64, N]) -> List[Float]",
        "The point minimizing `sum_j weights[j] * ||points[i] - points[j]||`, computed in a fused `O(N² D)` kernel with `O(N)` scratch using the symmetry of Euclidean distance.",
    ),
    f(
        "std::ml::kmeans",
        "std.ml.kmeans(x: Tensor[f64, N, D], k: Int, seed?: Int, n_init?: Int) -> (Tensor[i64, N], Tensor[f64, k, D], Float)",
        "K-means with k-means++ seeding compatible with `np.random.RandomState(seed)` and Lloyd iterations: gives `(labels, centers, inertia)`. `seed` defaults to 42 and `n_init` to 1.",
    ),
    f(
        "std::ml::kmeans_probabilities",
        "std.ml.kmeans_probabilities(x: Tensor[f64, N, D], centers: Tensor[f64, k, D], labels: Tensor[i64, N]) -> List[Float]",
        "Per-sample confidence proxy `1 - ||x_i - c[labels_i]|| / max_dist`, as the reference `KMeansWrapper.fit` implementation computes it.",
    ),
    f(
        "std::ml::silhouette_score",
        "std.ml.silhouette_score(x: Tensor[f64, N, D], labels: Tensor[i64, N]) -> Float",
        "Mean silhouette coefficient over Euclidean distances. Returns `-1` when there is only one cluster or one point per cluster, as `safe_silhouette` does.",
    ),
    f(
        "std::ml::silhouette_precomputed",
        "std.ml.silhouette_precomputed(distances: Tensor[f64, N, N], labels: Tensor[i64, N]) -> Float",
        "Mean silhouette coefficient over an already computed `[N, N]` distance matrix, so selecting `k` reuses the distances.",
    ),
    f(
        "std::ml::mmr",
        "std.ml.mmr(docs: Tensor[f64, N, D], query: Tensor[f64, D], lambda: Float, top_k: Int) -> List[Int]",
        "Maximum Marginal Relevance over cosine similarities: greedily selects `top_k` document indices balancing relevance to `query` against redundancy with documents already selected (`lambda` in `[0, 1]`).",
    ),
    f(
        "std::ml::hdbscan",
        "std.ml.hdbscan(x: Tensor[f64, N, D], min_cluster_size: Int, metric?: Text) -> Tensor[i64, N]",
        "Density-based clustering via mutual-reachability MST and an excess-of-mass cluster selection; returns cluster ids with `-1` for noise. `metric` is `\"euclidean\"` (default) or `\"cosine\"`.",
    ),
    f(
        "std::ml::umap",
        "std.ml.umap(x: Tensor[f64, N, D], n_components: Int, n_neighbors?: Int, seed?: Int) -> Tensor[f64, N, n_components]",
        "Dimensionality reduction via a fuzzy simplicial set and deterministic SGD optimisation, matching the UMAP parameters used by BERTopic (cosine distance, `min_dist=0.1`).",
    ),
    f(
        "std::ml::ttest_ind",
        "std.ml.ttest_ind(a: Tensor[f64, N], b: Tensor[f64, M]) -> (Float, Float)",
        "Welch two-sample t-test returning `(t_statistic, two_sided_p_value)` over two rank-1 samples.",
    ),
    f(
        "std::tokenize::encode_batch",
        "std.tokenize.encode_batch(tokenizer: Tokenizer, texts: List[Text], max_length: Int, pad_to_max?: Bool) -> (Tensor[i64, N, L], Tensor[i64, N, L])",
        "Batch tokenization with truncation and right padding that gives `(input_ids, attention_mask)` as dynamic `Tensor[i64, N, L]` ready for `std.onnx.from_tensor`.",
    ),
    f(
        "std::gcp::access_token",
        "std.gcp.access_token(scopes: List[Text], credentials_path?: Text) -> Result[Text, Text]",
        "Application Default Credentials token: `GOOGLE_OAUTH_ACCESS_TOKEN`/`ACCESS_TOKEN`, a service-account JSON (RS256 JWT exchange), or the GCP metadata server. Without an explicit path it follows the ADC chain, including Workload Identity in Cloud Run.",
    ),
    f(
        "std::gcp::gcs_read",
        "std.gcp.gcs_read(bucket: Text, object: Text, token?: Text) -> Result[Bytes, Text]",
        "Reads an object from Google Cloud Storage over REST; `token` defaults to ADC.",
    ),
    f(
        "std::gcp::gcs_write",
        "std.gcp.gcs_write(bucket: Text, object: Text, data: Text | Bytes, token?: Text) -> Result[(), Text]",
        "Uploads an object to Google Cloud Storage with `uploadType=media`; `token` defaults to ADC.",
    ),
    f(
        "std::gcp::bigquery_query",
        "std.gcp.bigquery_query(project: Text, query: Text, token?: Text) -> Result[Text, Text]",
        "Runs a Standard SQL query through the BigQuery REST API and returns the JSON reply as `Text` (parse it with `std.json.parse`); `token` defaults to ADC.",
    ),
    f(
        "std::table::explode",
        "std.table.explode(t: Table[Row], column: Text) -> Table[Row]",
        "Expands one row per element of a `List[T]` column, repeating all other columns. Empty and null lists emit no row; use `explode_outer` to emit one row with `None`.",
    ),
    f(
        "std::table::explode_outer",
        "std.table.explode_outer(t: Table[Row], column: Text) -> Table[Row]",
        "Like `explode`, but preserves rows whose list column is empty or `None`.",
    ),
    f(
        "std::table::read_json",
        "std.table.read_json(path: Text, multiline?: Bool) -> Table[Row]",
        "Reads newline-delimited JSON, a JSON array of objects, or a directory of JSON files (Spark `multiline=True`) into the declared `Table[Row]`. `multiline=true` parses each file as a complete JSON document first.",
    ),
    f(
        "std::gcp::bigquery_load",
        "std.gcp.bigquery_load(project: Text, dataset: Text, table: Text, source_uri: Text, token?: Text) -> Result[Text, Text]",
        "Submits a BigQuery load job (PARQUET or CSV from `gs://`) with `WRITE_TRUNCATE` and `CREATE_NEVER`, returning the job JSON as Text; `token` defaults to ADC. Override the endpoint with `TELVAX_BQ_ENDPOINT` for emulators.",
    ),
    f(
        "std::gcp::gcs_list",
        "std.gcp.gcs_list(bucket: Text, prefix?: Text, token?: Text) -> Result[Text, Text]",
        "Lists objects in a GCS bucket, returning the JSON reply as Text; `token` defaults to ADC. Override with `TELVAX_GCS_ENDPOINT`.",
    ),
    f(
        "std::gcp::gcs_copy",
        "std.gcp.gcs_copy(src_bucket: Text, src_object: Text, dst_bucket: Text, dst_object: Text, token?: Text) -> Result[(), Text]",
        "Copies an object between GCS buckets.",
    ),
    f(
        "std::gcp::gcs_delete",
        "std.gcp.gcs_delete(bucket: Text, object: Text, token?: Text) -> Result[(), Text]",
        "Deletes an object from GCS.",
    ),
    f(
        "std::gcp::secret_access",
        "std.gcp.secret_access(project: Text, secret: Text, version?: Text | Int, token?: Text) -> Result[Text, Text]",
        "Reads and base64-decodes a Secret Manager secret version (`latest` by default). Override with `TELVAX_SM_ENDPOINT`.",
    ),
    f(
        "std::gcp::pubsub_pull",
        "std.gcp.pubsub_pull(project: Text, subscription: Text, max_messages: Int, wait_seconds?: Int) -> Result[List[Value], Text]",
        "Pulls up to `max_messages` messages in one request and returns `[{ackId, data}]` with `data` decoded as UTF-8 Text. Use with `std.gcp.pubsub_ack` to process webhook streams in batches without one cold start per event. Override with `TELVAX_PUBSUB_ENDPOINT`.",
    ),
    f(
        "std::gcp::pubsub_ack",
        "std.gcp.pubsub_ack(project: Text, subscription: Text, ack_ids: List[Text]) -> Result[None, Text]",
        "Acknowledges a batch of Pub/Sub `ackId`s returned by `std.gcp.pubsub_pull`.",
    ),
    f(
        "std::gcp::bigquery_insert_rows",
        "std.gcp.bigquery_insert_rows(project: Text, dataset: Text, table: Text, rows: List[Value]) -> Result[None, Text]",
        "Streams a batch of JSON row objects directly to BigQuery via `tabledata.insertAll` (no GCS/LoadJob round trip). Errors from `insertErrors` are returned as `Err`.",
    ),
    f(
        "std::gcp::bigquery_query_rows",
        "std.gcp.bigquery_query_rows(project: Text, query: Text, token?: Text) -> Result[List[Value], Text]",
        "Like `std.gcp.bigquery_query`, but returns the rows as a `List[Value]` of objects (using the reply schema) without a second `std.json.parse`.",
    ),
    f(
        "std::gcp::gcs_write_batch",
        "std.gcp.gcs_write_batch(bucket: Text, objects: List[Value], token?: Text) -> Result[List[Text], Text]",
        "Uploads `[{name, data}]` in parallel (bounded by `TELVAX_HTTP_CONCURRENCY`, default 16), returning one name or `Err(...)` per object in order.",
    ),
    f(
        "std::http::get_batch",
        "std.http.get_batch(urls: List[Text], headers?: Map[Text, Text]) -> Result[List[Result[HttpResponse, Text]], Text]",
        "Short alias of `std.http.client.get_batch` for module-prefix syntax without `std.` or imports.",
    ),
    f(
        "std::http::client::get_batch",
        "std.http.client.get_batch(urls: List[Text], headers?: Map[Text, Text]) -> Result[List[Result[HttpResponse, Text]], Text]",
        "Runs bounded parallel GET requests (one `Result[HttpResponse, Text]` per URL, in order). Concurrency is `TELVAX_HTTP_CONCURRENCY` (default 16) and an optional process-wide quota is `TELVAX_HTTP_RATE_LIMIT=max/window_seconds` (e.g. `60/60`).",
    ),
    f(
        "std::rate::limit_global",
        "std.rate.limit_global(name: Text, max: Int, window_seconds: Int | Float) -> RateLimiter",
        "Returns the process-wide named sliding-window limiter `name`, creating it with `max` calls per `window_seconds` if needed. Shared across all `@endpoint` calls and `std.task.spawn` tasks, including worker interpreters in `TELVAX_THREADS`.",
    ),
    f(
        "std::time::sleep_until",
        "std.time.sleep_until(epoch_seconds: Int | Float) -> None",
        "Sleeps until the given Unix timestamp in seconds; returns immediately if it has passed. Useful for quota-aware scheduling instead of fixed sleeps.",
    ),
    f(
        "std::gcp::vertex_generate",
        "std.gcp.vertex_generate(project: Text, location: Text, model: Text, prompt: Text, token?: Text) -> Result[Text, Text]",
        "Calls Vertex AI `generateContent` for a Gemini model using ADC by default; returns the first candidate text. Override the endpoint with `TELVAX_VERTEX_ENDPOINT` for local emulation.",
    ),
    f(
        "std::gcp::pubsub_publish",
        "std.gcp.pubsub_publish(project: Text, topic: Text, data: Text, token?: Text) -> Result[Text, Text]",
        "Publishes a message to a Pub/Sub topic, returning the publish reply as Text. Override with `TELVAX_PUBSUB_ENDPOINT`.",
    ),
    f(
        "std::db::sqlite::query",
        "std.db.sqlite.query(path: Text, sql: Text, params?: List[Text | Int | Float | Bool | None]) -> Result[Text, Text]",
        "Runs a read-only SQL statement on a local SQLite database and returns the rows as a JSON array as `Text`. Available in builds with the `live` feature (#709).",
    ),
    f(
        "std::db::sqlite::execute",
        "std.db.sqlite.execute(path: Text, sql: Text, params?: List[Text | Int | Float | Bool | None]) -> Result[Int, Text]",
        "Runs an INSERT/UPDATE/DELETE on a local SQLite database and returns the number of affected rows. Available in builds with the `live` feature (#709).",
    ),
    f(
        "std::db::sqlite::open",
        "std.db.sqlite.open(path: Text) -> Result[SqliteDb, Text]",
        "Opens a persistent local SQLite connection (reused across statements, WAL supported). Available in builds with the `live` feature (#709).",
    ),
    f(
        "std::text::to_int",
        "std.text.to_int(text: Text) -> Int?",
        "Parses the trimmed text as a 64-bit integer, returning `None` when it is not a number.",
    ),
    f(
        "std::text::to_float",
        "std.text.to_float(text: Text) -> Float?",
        "Parses the trimmed text as a floating-point number, returning `None` when it is not a number.",
    ),
    f(
        "std::crypto::rsa_sign_jwt",
        "std.crypto.rsa_sign_jwt(private_key_pem: Text, header_json: Text, claims_json: Text) -> Result[Text, Text]",
        "Signs a JWT with RS256 (PKCS#1 v1.5, SHA-256) using a PKCS#8 PEM private key and returns the compact base64url `header.claims.signature` token (SharePoint Graph / OIDC client assertions).",
    ),
    f(
        "std::ml::cfa_loadings",
        "std.ml.cfa_loadings(x: Tensor[f64, N, D], names: List[Text], spec: Text) -> (Tensor[f64, D, F], List[Text])",
        "Confirmatory Factor Analysis (SEM/AFC) by maximum likelihood, compatible with `semopy.Model(\"f =~ x1 + x2 + ...\").fit(df)`: the first loading of each factor is fixed to 1, factor variances/covariances and residual variances are free. Returns `(loadings, factor_names)`; normalize with `abs(loadings) / sum(abs(loadings))` as `ad012` does.",
    ),
    f(
        "std::tensor::from_table",
        "std.tensor.from_table(t: Table) -> Tensor[f64, N, D]",
        "Converts the numeric columns of a `Table` into an `[N, D]` f64 tensor (e.g. feeding `std.ml.cfa_loadings`).",
    ),
    f(
        "std::db::sqlite::exec_raw",
        "std.db.sqlite.exec_raw(path: Text, sql: Text, params?: List | Text) -> Int",
        "Native-backend form of `execute`: returns affected rows directly and fails the program on error (#709).",
    ),
    f(
        "std::db::sqlite::query_raw",
        "std.db.sqlite.query_raw(path: Text, sql: Text, params?: List | Text) -> Text",
        "Native-backend form of `query`: returns the JSON rows as Text directly and fails the program on error (#709).",
    ),
    f(
        "std::http::get",
        "std.http.get(url: Text, headers?: Map[Text, Text]) -> Result[HttpResponse, Text]",
        "Short alias of `std.http.client.get` for module-prefix syntax without `std.` or imports.",
    ),
    f(
        "std::http::post",
        "std.http.post(url: Text, body: Text | Bytes, headers?: Map[Text, Text]) -> Result[HttpResponse, Text]",
        "Short alias of `std.http.client.post` for module-prefix syntax without `std.` or imports.",
    ),
    f(
        "std::infra::plan",
        "std.infra.plan(spec: Text) -> Result[Text, Text]",
        "Compares a JSON infrastructure spec with the current GCP REST state and returns a plan with `add`, `change` and `unchanged` resources. Uses ADC and `TELVAX_INFRA_ENDPOINT` for local emulation.",
    ),
    f(
        "std::infra::apply",
        "std.infra.apply(spec: Text) -> Result[Text, Text]",
        "Creates or updates the resources of a JSON infrastructure spec directly through GCP REST APIs and returns an apply report.",
    ),
    f(
        "std::infra::destroy",
        "std.infra.destroy(spec: Text) -> Result[Text, Text]",
        "Deletes the resources declared in a JSON infrastructure spec through GCP REST APIs.",
    ),
    f(
        "std::infra::state",
        "std.infra.state(spec: Text) -> Result[Text, Text]",
        "Reads the current GCP REST state of the resources declared in a JSON infrastructure spec.",
    ),
    f(
        "std::oidc::verify",
        "std.oidc.verify(token: Text, jwks_url: Text, issuer: Text, audience: Text) -> Result[Text, Text]",
        "Verifies an RS256 OIDC JWT against a JWKS document, checks `iss`, `aud` and `exp`, and returns the claim object as JSON `Text`. Intended for validating `x-user-token` in `@endpoint` handlers.",
    ),
    f(
        "std::docker::ping",
        "std.docker.ping() -> Result[Text, Text]",
        "Native Docker Engine API client (Unix socket or `TELVAX_DOCKER_HOST`), no CLI or Python SDK (#710).",
    ),
    f(
        "std::docker::version",
        "std.docker.version() -> Result[Text, Text]",
        "Returns the Engine version JSON as Text.",
    ),
    f(
        "std::docker::images_list",
        "std.docker.images_list() -> Result[Text, Text]",
        "Lists local images as JSON Text.",
    ),
    f(
        "std::docker::containers_list",
        "std.docker.containers_list(all?: Bool) -> Result[Text, Text]",
        "Lists containers as JSON Text.",
    ),
    f(
        "std::docker::container_create",
        "std.docker.container_create(image: Text, cmd: List[Text], env?: List[Text]) -> Result[Text, Text]",
        "Creates a container over the Engine API, returning its JSON with the id.",
    ),
    f(
        "std::docker::container_start",
        "std.docker.container_start(id: Text) -> Result[Text, Text]",
        "Starts a container.",
    ),
    f(
        "std::docker::container_wait",
        "std.docker.container_wait(id: Text) -> Result[Text, Text]",
        "Waits for a container and returns its exit status JSON.",
    ),
    f(
        "std::docker::container_remove",
        "std.docker.container_remove(id: Text) -> Result[Text, Text]",
        "Force-removes a container.",
    ),
    f(
        "std::docker::container_logs",
        "std.docker.container_logs(id: Text) -> Result[Text, Text]",
        "Reads container stdout/stderr logs.",
    ),
    f(
        "std::terraform::version",
        "std.terraform.version() -> Result[Text, Text]",
        "Runs `terraform version -json` natively, no Python wrapper (#710).",
    ),
    f(
        "std::terraform::init",
        "std.terraform.init(dir: Text) -> Result[Text, Text]",
        "Runs `terraform init` in `dir`.",
    ),
    f(
        "std::terraform::plan",
        "std.terraform.plan(dir: Text, vars_json?: Text) -> Result[Text, Text]",
        "Runs `terraform plan -json` and returns the machine-readable plan as Text.",
    ),
    f(
        "std::terraform::apply",
        "std.terraform.apply(dir: Text, vars_json?: Text) -> Result[Text, Text]",
        "Runs `terraform apply -json -auto-approve`.",
    ),
    f(
        "std::terraform::destroy",
        "std.terraform.destroy(dir: Text, vars_json?: Text) -> Result[Text, Text]",
        "Runs `terraform destroy -json -auto-approve`.",
    ),
    f(
        "std::terraform::output",
        "std.terraform.output(dir: Text) -> Result[Text, Text]",
        "Runs `terraform output -json`.",
    ),
    f(
        "std::terraform::state",
        "std.terraform.state(dir: Text) -> Result[Text, Text]",
        "Runs `terraform state pull`.",
    ),
    f(
        "std::terraform::plan_summary",
        "std.terraform.plan_summary(plan_json: Text) -> Result[Text, Text]",
        "Summarizes a `terraform plan -json` into `{\"add\":n,\"change\":n,\"remove\":n}` as Text.",
    ),
];

/// What a type of `std` is.
pub const TYPES: &[(&str, &str)] = &[
    (
        "std::http::Request",
        "The request an `@endpoint` function is answering. Give the function a parameter of this type to read it; it is not part of the payload.",
    ),
    (
        "std::http::Upload",
        "A file of a `multipart/form-data` request, from `req.uploads()`.",
    ),
    (
        "std::http::Response",
        "An answer with a status and headers, for an `@endpoint` function that returns more than a body with status 200: `Ok(Response.new(body).status(202).header(\"location\", url))`. The body is written as JSON.",
    ),
    (
        "std::http::client::HttpResponse",
        "What `std.http.client` gives back: the status, the headers and the body. The body is kept as bytes, so a page, an image or a file are all fine: `text()` reads it as UTF-8 text and `bytes()` gives it as it came.",
    ),
    (
        "std::transformer::CausalLM",
        "A native Hugging Face Qwen2/Llama causal language model made by `std.transformer.load`. Its `params()` map exposes named parameter tensors and `config()` returns its validated `Config`.",
    ),
    (
        "std::transformer::KVCache",
        "Preallocated key/value buffers made by `std.transformer.KVCache.new` for incremental decoding: `append`, `slice`, `len` and `clear`.",
    ),
    (
        "std::transformer::Config",
        "A validated Hugging Face Qwen2/Llama model config made by `std.transformer.Config::from_file`. Its accessors read geometry such as `hidden_size()`, `num_key_value_heads()` and `rope_scaling()`.",
    ),
    (
        "std::json::Value",
        "Made by `std.json.parse` with the annotation `Result[Value, Text]`, or found inside another `Value`. JSON as it came: null, a Bool, a number, a text, a list or an object. Its methods read it without declaring a type first, for data whose fields change from one record to the next (a number in one, a text in another). `std.json.stringify` writes it as it is, and `std.table.from_json` turns a list of objects into a table.",
    ),
    (
        "std::bytes::Bytes",
        "Made by `std.bytes.from_text`, `std.fs.read_bytes`, `std.encoding` or `std.crypto`. A sequence of bytes that never changes: `slice` and `concat` give new ones. Printing one shows its length (`Bytes(3)`), not its content: use `std.encoding.hex` to see it.",
    ),
    (
        "std::ml::Scaler",
        "Made by `std.ml.Scaler.fit(values)`: the mean and the population standard deviation of the training values, as scikit-learn's `StandardScaler` (a deviation of 0 scales by 1). `apply` uses them on other values, so the test rows are scaled with what the training rows gave.",
    ),
    (
        "std::ml::LabelEncoder",
        "Made by `std.ml.LabelEncoder.fit(values)`: the classes of the training values, in order.",
    ),
    (
        "std::ml::Features",
        "Made by `std.ml.Features.fit(train, target, numeric, categorical)`: everything learned from the training rows that turns a row into the input of a model. Because it is one value, the same scaling and encoding go wherever the model goes: an endpoint calls `transform` on its request, so a prediction cannot skip the preprocessing. `transform` gives the columns in the order of `names()`: the numeric ones, then one per class of each categorical one (`region=north`). A class not seen in training gives zeros, as scikit-learn's `OneHotEncoder(handle_unknown=\"ignore\")`.",
    ),
    (
        "std::optim::AdamW",
        "An `AdamW` optimizer with FP32 slots, also accepted by `std.lora.Trainer.new` (RFC 0053).",
    ),
    (
        "std::optim::Optimizer",
        "Made by `std.optim.SGD.new`, `Adam.new` or `AdamW.new`: holds persistent moment and FP32 master slots keyed by parameter name.",
    ),
    (
        "std::optim::StepReport",
        "Returned by `std.optim.step`: the step index, learning rate, pre-clip gradient norm and overflow flag.",
    ),
    (
        "std::autograd::Tape",
        "Made by `std.autograd.Tape.new()`: a dynamic multi-call reverse-mode recording over differentiable `std.tensor` operations.",
    ),
    (
        "std::autograd::Var",
        "Made by `std.autograd.watch`: a long-lived parameter handle read with `value()` and queried with `requires_grad()`.",
    ),
    (
        "std::autograd::Grads",
        "Made by `std.autograd.backward`: gradients of the watched variables, read with `std.autograd.grad` or `get(name)`.",
    ),
    (
        "std::nn::Tape",
        "Made by `std.nn.Tape.new()`: the operations of one training step, the named parameters and their gradients. Create a new tape each iteration of the training loop.",
    ),
    (
        "std::nn::Grads",
        "Made by `backward`: a gradient for each parameter of the tape, read by name with `get` or `std.nn.grad`.",
    ),
    (
        "std::nn::SGD",
        "Made by `std.nn.SGD.new(rate)`: plain stochastic gradient descent.",
    ),
    (
        "std::nn::Adam",
        "Made by `std.nn.Adam.new(rate, beta1, beta2, epsilon)`: Adam with bias correction and moments kept between steps.",
    ),
    (
        "std::nn::Optimizer",
        "Either `std.nn.SGD` or `std.nn.Adam`; both have `step(tape)`.",
    ),
    (
        "std::ml::GBDT",
        "Made by `std.ml.GBDT.fit` / `fit_valid`: a fitted histogram gradient booster with its bin edges, trees, classes and feature importances. `std.model.save` writes the whole model.",
    ),
    (
        "std::ml::LogisticSGDModel",
        "Made by `std.ml.fit_logistic_sgd` / `fit_logistic_sgd_batches`: f64 weights and bias fitted by the native streaming logistic SGD kernel. `weights()` returns the `List[Float]` of `D` weights and `bias()` returns the intercept.",
    ),
    (
        "std::onnx::OnnxModel",
        "Made by `std.onnx.load(path)`: a model run by ONNX Runtime. Available in every build except `telvax-lite`.",
    ),
    (
        "std::onnx::OnnxValue",
        "A tensor for or from a model, kept as ONNX Runtime has it, so an output goes back in as an input (the cache of a decoder) without becoming a list. Made from a Tensor by `std.onnx.from_tensor` (sharing its buffer), from a list by `std.onnx.ints` and `std.onnx.floats`, or given by `run`.",
    ),
    (
        "std::tokenize::Tokenizer",
        "Made by `std.tokenize.load` or `std.tokenize.sentencepiece`: turns text into the ids a model takes, and back. Available in every build except `telvax-lite`; tokenizers is pure Rust.",
    ),
    (
        "std::tokenize::Encoding",
        "What `Tokenizer.encode` made of a text: the ids, the tokens, where each one is in the text, and its word.",
    ),
    (
        "std::sparse::Sparse",
        "Made by `std.sparse.from_rows`, `from_triplets` or `from_dense`. A matrix of `f32` in compressed sparse row form: each row keeps its values that are not zero, in order of column, so memory grows with the number of those and not with rows times columns. It does not change: each method gives a new matrix. The shape is not part of the type, so the sizes of `matvec` and `matmul` are checked when they run. The products, sums and scaling run in native code.",
    ),
    (
        "std::random::Generator",
        "Made by `std.random.Generator.new(seed)`. The algorithm is documented and fixed: xoshiro256** with its four 64-bit words filled by splitmix64 from the bits of the seed; `float` is the top 53 bits of a draw divided by 2^53; a whole number below `n` is drawn by Lemire's multiply-and-reject method, so all are equally likely; `shuffle` and `sample` are a Fisher-Yates shuffle from the front. Changing any of this would change what a program prints for a seed, so it is a breaking change. The numbers are not those of NumPy: a program is reproducible within Telvax. A `Generator` is a handle: the places that hold it draw from one sequence, and two calls at once are taken one after the other.",
    ),
    (
        "std::time::Duration",
        "Made by `std.time.duration(seconds)`. A length of time stored as a number of seconds; `seconds`, `minutes`, `hours` and `days` read it in those units, `add` and `sub` combine two of them without changing either, and `compare` gives -1, 0 or 1. Two durations also add, subtract, compare and test equal as values; a `Timestamp` plus or minus a duration keeps its type and `date + 1` adds whole days (RFC 0040).",
    ),
    (
        "std::task::TaskHandle",
        "Handle to a background task started by `std.task.spawn`; check `is_done()`, request `cancel()` or bound the wait with `wait(timeout_seconds?)`.",
    ),
    (
        "std::rate::RateLimiter",
        "Made by `std.rate.new(max, window_seconds)`. A sliding-window quota shared by every clone of the limiter, including `std.task.spawn` tasks on other threads and concurrent `@endpoint` requests. Call `acquire()` before each external request to cap the total rate (e.g. 60 req/min).",
    ),
    (
        "std::cache::Cache",
        "Made by `std.cache.new(max, ttl_seconds)`. Keys are `Text`. Written `Cache[Text, V]` (or `Cache[V]`) in an annotation, its values are of type `V`: `set` checks them and `get` and `remove` give a `V?`. `get` and `set` count as a use of the key; an entry older than the ttl is not returned.",
    ),
    (
        "std::http::Next",
        "The rest of the chain, as the second parameter of a `@middleware` function: `next(req)` runs the next middleware and the route and gives their `Response`, which the middleware may change (`.header(...)`, `.status(...)`) or return as it is. A middleware that does not call `next` answers with its own `Response` and the route does not run. `next` can be called once.",
    ),
    (
        "std::http::Sink",
        "What the producer of `Response.events` receives. `send(data)` writes one event, `event(name, data)` a named one and `comment(text)` a comment.",
    ),
    (
        "std::db::sqlite::SqliteDb",
        "A persistent connection opened by `std.db.sqlite.open(path)`.",
    ),
    (
        "std::db::postgres::PostgresClient",
        "Made by `PostgresClient.connect(url)`. Its methods `execute` and `query` run SQL on a PostgreSQL server. Needs `--live` and the `net` permission.",
    ),
    (
        "std::http::Status",
        "An HTTP status with a message. The functions that make one are `std.http.Status.BadRequest` and the others listed under `http`.",
    ),
    (
        "std::ai::embeddings::OllamaEmbedder",
        "Made by `OllamaEmbedder.new(model)`. Its method `embed(text)` gives a `Tensor[f32, 768]`.",
    ),
    (
        "std::ai::llm::OpenAIClient",
        "Made by `OpenAIClient.new(model)`. `complete(prompt)` gives the answer to one prompt as `Text`; `chat(messages)` and `stream(messages, on_delta)` hold a conversation. The methods `with_system`, `temperature`, `max_tokens`, `stop`, `with_key` and `with_base_url` give a new client with that option, so a client can be set up once and shared. Live, it talks to any OpenAI-compatible server: `OPENAI_BASE_URL` or `with_base_url` (a local model, Gemini's OpenAI-compatible endpoint, ...).",
    ),
    (
        "std::ai::llm::LlmReply",
        "What `chat` and `stream` give: the text of the answer, why the model stopped, and the tokens it counted.",
    ),
    (
        "std::ai::llm::LlmError",
        "Why `chat` or `stream` failed, as a `kind` a program can test (`if e.kind() == \"rate_limit\"`): `invalid_key`, `model_not_found`, `rate_limit` (with `retry_after`), `refused` (the content filter), `timeout`, `server`, `network` or `bad_request`, and a `message` for people.",
    ),
    (
        "std::db::pgvector::PgVectorClient",
        "Made by `PgVectorClient.connect(url)`. Its methods store vectors with `insert` and build a search with `search_collection`, `with_vector` and `limit`; `execute` runs it and gives rows with `id`, `text` and `score`. The most similar come first; the default limit is 10.",
    ),
    (
        "std::db::pgvector::VectorQuery",
        "A search being built: the value of `search_collection`, `with_vector` and `limit`, and the argument of `execute`.",
    ),
    (
        "std::vecstore::VecStore",
        "Made by `std.vecstore.new(dim, metric)` with the annotation `VecStore[D, Row]`, or read from a safetensors file by `std.vecstore.load`. `D` is a literal dimension (or a type parameter in a generic function) and `Row` is a struct whose fields are numbers, bools or texts. `insert` takes a `Tensor[f32, D]` and a `Row` and gives an id; `search` gives `(score, Row)` pairs in a deterministic order; `remove`, `len`, `dim` and `metric` read or change it; `save` writes it. Every method works in the interpreter and needs no remote service. The native backend diagnoses a vector store as unsupported.",
    ),
    (
        "std::lora::Options",
        "LoRA rank, alpha, dropout, target projections and rsLoRA flag made by `std.lora.Options::new`.",
    ),
    (
        "std::lora::LoRAModel",
        "A `CausalLM` wrapped with trainable low-rank adapters; its base weights are frozen.",
    ),
    (
        "std::lora::LoraTrainer",
        "Native training state: AdamW slots, cosine schedule, gradient accumulator and RNG (RFC 0053/0054).",
    ),
    (
        "std::quantization::QuantizedTensor",
        "Blockwise NF4 codes, absmax and optional double quantization made by `std.quantization.quantize_nf4`.",
    ),
    (
        "std::optim::Schedule",
        "A cosine learning-rate schedule with warmup made by `std.optim.CosineSchedule::new`.",
    ),
    (
        "std::optim::Accumulator",
        "Averages gradients over several micro-batches before an optimizer step.",
    ),
    (
        "std::data::Dataset",
        "A list of `prompt`/`completion` records read from JSONL or Parquet.",
    ),
    (
        "std::data::EncodedDataset",
        "Tokenized `input_ids`/`labels` samples with prompt tokens masked as `-100`.",
    ),
    (
        "std::data::Batch",
        "Right-padded `input_ids`, `labels` and `attention_mask` tensors for one SFT step.",
    ),
    (
        "std::checkpoint::State",
        "A pure snapshot of parameters, optimizer, schedule, RNG, step/epoch and metadata.",
    ),
    (
        "std::eval::LatencyReport",
        "Measured `p50_ms`, `p95_ms`, `ttft_ms` and `tokens_per_s` from `std.eval.latency`.",
    ),
];

/// The methods of the types of `std` (the ones in `stdlib.rs`'s `METHODS`).
pub const STD_TYPE_METHODS: &[(&str, &str, &str, &str)] = &[
    (
        "Options",
        "scale",
        "() -> Float",
        "The adapter scaling `alpha / r`, or `alpha / sqrt(r)` when `use_rslora` is set.",
    ),
    ("Options", "r", "() -> Int", "The adapter rank."),
    ("Options", "alpha", "() -> Float", "The LoRA scaling alpha."),
    (
        "Options",
        "dropout",
        "() -> Float",
        "The LoRA dropout probability.",
    ),
    (
        "LoRAModel",
        "set_eval",
        "(eval: Bool) -> ()",
        "Enables (`true`) or disables LoRA dropout.",
    ),
    (
        "LoRAModel",
        "merge",
        "() -> Result[(), Text]",
        "Folds the adapters into the frozen base weights in place.",
    ),
    (
        "LoRAModel",
        "unmerge",
        "() -> Result[(), Text]",
        "Restores the original base weights by subtracting the folded delta.",
    ),
    (
        "LoRAModel",
        "merged_model",
        "() -> Result[CausalLM, Text]",
        "Returns a plain `CausalLM` with the adapters folded in.",
    ),
    (
        "LoRAModel",
        "save_adapter",
        "(dir: Text) -> Result[(), Text]",
        "Writes PEFT `adapter_model.safetensors` and `adapter_config.json`.",
    ),
    (
        "LoRAModel",
        "load_adapter",
        "(dir: Text) -> Result[(), Text]",
        "Restores PEFT adapter weights, validating rank and targets.",
    ),
    (
        "LoRAModel",
        "save_merged",
        "(dir: Text) -> Result[(), Text]",
        "Writes a Hugging Face model directory readable by `std.transformer.load`.",
    ),
    (
        "LoRAModel",
        "forward",
        "(input_ids: Tensor[i64, B, T]) -> Tensor[f32, B, T, V]",
        "Logits of the wrapped model including the LoRA delta.",
    ),
    (
        "LoRAModel",
        "logits",
        "(input_ids: Tensor[i64, B, T]) -> Tensor[f32, B, T, V]",
        "Alias of `forward`.",
    ),
    (
        "LoRAModel",
        "sft_loss",
        "(batch: Batch) -> Tensor[f32, 1]",
        "Mean shifted cross-entropy with `-100` labels ignored.",
    ),
    (
        "LoraTrainer",
        "step",
        "() -> Int",
        "Number of completed optimizer steps.",
    ),
    (
        "LoraTrainer",
        "lr",
        "() -> Float",
        "Current learning rate from the schedule.",
    ),
    (
        "LoraTrainer",
        "optimizer",
        "() -> AdamW",
        "The optimizer with its FP32 slots.",
    ),
    (
        "LoraTrainer",
        "rng",
        "() -> Generator",
        "A generator at the current xoshiro256** RNG state.",
    ),
    (
        "LoraTrainer",
        "rng_state",
        "() -> List[Int]",
        "The 4×u64 xoshiro256** state for checkpoints.",
    ),
    (
        "Schedule",
        "lr",
        "() -> Float",
        "The learning rate at the current schedule step.",
    ),
    (
        "QuantizedTensor",
        "dequantize",
        "() -> Tensor",
        "Dequantized weights in the compute dtype.",
    ),
    (
        "QuantizedTensor",
        "shape",
        "() -> List[Int]",
        "The `[Out, In]` shape of the quantized weight.",
    ),
    (
        "QuantizedTensor",
        "compute_dtype",
        "() -> Text",
        "The compute dtype (`bf16` or `f16`).",
    ),
    (
        "QuantizedTensor",
        "block_size",
        "() -> Int",
        "The NF4 absmax block size.",
    ),
    (
        "QuantizedTensor",
        "double_quant",
        "() -> Bool",
        "Whether absmax double quantization is enabled.",
    ),
    ("Dataset", "len", "() -> Int", "The number of SFT records."),
    (
        "Dataset",
        "records",
        "() -> List[Map[Text, Text]]",
        "The prompt/completion records.",
    ),
    (
        "EncodedDataset",
        "len",
        "() -> Int",
        "The number of encoded samples.",
    ),
    (
        "EncodedDataset",
        "samples",
        "() -> List[Map[Text, List[Int]]]",
        "The `input_ids` and masked `labels` of every sample.",
    ),
    (
        "EncodedDataset",
        "eos_token_id",
        "() -> Int",
        "The EOS token id used during encoding.",
    ),
    (
        "EncodedDataset",
        "pad_token_id",
        "() -> Int",
        "The pad token id used when batching.",
    ),
    (
        "Batch",
        "input_ids",
        "() -> Tensor",
        "Right-padded input ids `[B, T]`.",
    ),
    (
        "Batch",
        "labels",
        "() -> Tensor",
        "Right-padded labels with `-100` on prompt and pad tokens.",
    ),
    (
        "Batch",
        "attention_mask",
        "() -> Tensor",
        "`true` for real tokens, `false` for padding.",
    ),
    ("State", "step", "() -> Int", "The saved training step."),
    ("State", "epoch", "() -> Int", "The saved epoch."),
    ("State", "seed", "() -> Int", "The saved base seed."),
    (
        "State",
        "params",
        "() -> Map[Text, Tensor]",
        "The saved parameter tensors.",
    ),
    (
        "State",
        "meta",
        "() -> Map[Text, Text]",
        "The saved metadata map.",
    ),
    (
        "State",
        "optimizer",
        "() -> Result[AdamW, Text]",
        "The restored AdamW optimizer and FP32 slots.",
    ),
    (
        "State",
        "schedule",
        "() -> Result[Schedule, Text]",
        "The restored cosine schedule.",
    ),
    (
        "State",
        "rng",
        "() -> Result[Generator, Text]",
        "A generator restored to the saved xoshiro256** state.",
    ),
    (
        "LatencyReport",
        "p50_ms",
        "() -> Float",
        "Median request latency in milliseconds.",
    ),
    (
        "LatencyReport",
        "p95_ms",
        "() -> Float",
        "95th percentile request latency in milliseconds.",
    ),
    (
        "LatencyReport",
        "ttft_ms",
        "() -> Float",
        "Median time to first token in milliseconds.",
    ),
    (
        "LatencyReport",
        "tokens_per_s",
        "() -> Float",
        "Generated tokens divided by total generation seconds.",
    ),
    (
        "LatencyReport",
        "warmup",
        "() -> Int",
        "Number of warmup runs.",
    ),
    (
        "LatencyReport",
        "runs",
        "() -> Int",
        "Number of measured runs.",
    ),
    (
        "LatencyReport",
        "to_json",
        "() -> Value",
        "The report as a JSON value.",
    ),
    (
        "OllamaEmbedder",
        "embed",
        "(text: Text) -> Tensor[f32, 768]",
        "The embedding of the text.",
    ),
    (
        "OpenAIClient",
        "chat",
        "(messages: List[(Text, Text)]) -> Result[LlmReply, LlmError]",
        "Sends the conversation, a list of `(role, text)` with the roles `system`, `user` and `assistant` (the earlier turns are the memory), and gives the whole answer. The system prompt of `with_system` goes first. Offline it gives a fixed text that quotes the last message of the user. Needs `net` when live.",
    ),
    (
        "OpenAIClient",
        "stream",
        "(messages: List[(Text, Text)], on_delta: (Text) -> ()) -> Result[LlmReply, LlmError]",
        "Like `chat`, and calls `on_delta` with each piece of the answer as it comes, so a service can write it to the `Sink` of `Response.events` with no buffer. The whole answer is given at the end. An error of `on_delta` stops it.",
    ),
    (
        "OpenAIClient",
        "with_system",
        "(prompt: Text) -> OpenAIClient",
        "A client with this system prompt, sent first with each conversation.",
    ),
    (
        "OpenAIClient",
        "temperature",
        "(t: Float) -> OpenAIClient",
        "A client with this sampling temperature, from 0 to 2.",
    ),
    (
        "OpenAIClient",
        "max_tokens",
        "(n: Int) -> OpenAIClient",
        "A client whose answers are at most `n` tokens long.",
    ),
    (
        "OpenAIClient",
        "stop",
        "(words: List[Text]) -> OpenAIClient",
        "A client whose answers end before any of these texts.",
    ),
    (
        "OpenAIClient",
        "with_key",
        "(key: Text) -> OpenAIClient",
        "A client with this API key instead of `OPENAI_API_KEY`: the key a visitor gives, for instance. Without any key a live call is an `invalid_key` error.",
    ),
    (
        "OpenAIClient",
        "with_base_url",
        "(url: Text) -> OpenAIClient",
        "A client that talks to this OpenAI-compatible server instead of `OPENAI_BASE_URL` (`http://localhost:11434/v1` for Ollama).",
    ),
    ("LlmReply", "text", "() -> Text", "The answer."),
    (
        "LlmReply",
        "stop_reason",
        "() -> Text",
        "Why the model stopped: `stop` (it was done), `length` (`max_tokens` was reached), ...",
    ),
    (
        "LlmReply",
        "input_tokens",
        "() -> Int",
        "The tokens of the conversation, as the server counted them (0 when it does not say).",
    ),
    (
        "LlmReply",
        "output_tokens",
        "() -> Int",
        "The tokens of the answer, as the server counted them (0 when it does not say).",
    ),
    (
        "LlmError",
        "kind",
        "() -> Text",
        "`invalid_key`, `model_not_found`, `rate_limit`, `refused`, `timeout`, `server`, `network` or `bad_request`.",
    ),
    (
        "LlmError",
        "message",
        "() -> Text",
        "What happened, for a log or a person.",
    ),
    (
        "LlmError",
        "retry_after",
        "() -> Float?",
        "For `rate_limit`, the seconds the server asked to wait, when it said.",
    ),
    (
        "OpenAIClient",
        "complete",
        "(prompt: Text) -> Text",
        "The model's answer to the prompt.",
    ),
    (
        "Response",
        "status",
        "(code: Int) -> Response",
        "The same answer with this status, from 100 to 599. Any other value is an HTTP 500.",
    ),
    (
        "Response",
        "header",
        "(name: Text, value: Text) -> Response",
        "The same answer with this header; it replaces one of the same name, `content-type` included.",
    ),
    (
        "Response",
        "set_cookie",
        "(name: Text, value: Text) -> Response",
        "The same answer with a cookie for the browser, with safe settings: `Path=/`, `HttpOnly` (scripts of the page cannot read it), `SameSite=Lax`, and no `Max-Age`, so it lasts until the browser closes. Each call adds one; `req.cookie(name)` reads it back on the next requests. The value is cookie text (no spaces, commas, semicolons, quotes or backslashes): encode anything else, with `std.encoding.base64` for instance.",
    ),
    (
        "Response",
        "set_cookie_with",
        "(name: Text, value: Text, max_age: Int, path: Text, http_only: Bool, secure: Bool, same_site: Text) -> Response",
        "`set_cookie` with every setting (RFC 6265): `max_age` in seconds (below 0 for a cookie of the session, 0 to delete it), the `path` it is sent for, `http_only`, `secure` (sent over HTTPS only), and `same_site` (`Strict`, `Lax`, or `None`, which needs `secure`).",
    ),
    (
        "HttpResponse",
        "status",
        "() -> Int",
        "The status code: 200, 404, ...",
    ),
    (
        "HttpResponse",
        "ok",
        "() -> Bool",
        "Whether the status is from 200 to 299.",
    ),
    (
        "HttpResponse",
        "header",
        "(name: Text) -> Text?",
        "The value of a header, whatever the case of `name`, or `None`. A header that came more than once is joined with a comma.",
    ),
    (
        "HttpResponse",
        "headers",
        "() -> Map[Text, Text]",
        "Every header, with the names in lower case; one that came more than once is joined with a comma.",
    ),
    (
        "HttpResponse",
        "text",
        "() -> Result[Text, Text]",
        "The body read as UTF-8 text, or the position of the first byte that is not valid (use `bytes()` then).",
    ),
    (
        "HttpResponse",
        "bytes",
        "() -> Bytes",
        "The body as it came.",
    ),
    ("Bytes", "len", "() -> Int", "How many bytes there are."),
    (
        "Value",
        "get",
        "(key: Text) -> Value?",
        "The value of `key` in an object; `None` when it has no such key or is not an object.",
    ),
    (
        "Value",
        "at",
        "(i: Int) -> Value?",
        "The item at position `i` of a list; `None` when there is none or it is not a list.",
    ),
    (
        "Value",
        "as_text",
        "() -> Text?",
        "The text, when the value is a text.",
    ),
    (
        "Value",
        "as_float",
        "() -> Float?",
        "The number, when the value is a number.",
    ),
    (
        "Value",
        "as_int",
        "() -> Int?",
        "The number, when the value is a whole number (`3` or `3.0`).",
    ),
    (
        "Value",
        "as_bool",
        "() -> Bool?",
        "The Bool, when the value is one.",
    ),
    (
        "Value",
        "is_null",
        "() -> Bool",
        "Whether the value is `null`.",
    ),
    (
        "Value",
        "kind",
        "() -> Text",
        "What the value is: `null`, `bool`, `number`, `text`, `list` or `object`.",
    ),
    (
        "Value",
        "keys",
        "() -> List[Text]",
        "The keys of an object, in the order of the text; empty for anything else.",
    ),
    (
        "Value",
        "values",
        "() -> List[Value]",
        "The items of a list, or the values of an object in order; empty for anything else.",
    ),
    (
        "Value",
        "len",
        "() -> Int",
        "How many items a list has, keys an object has, or characters a text has; 0 for anything else.",
    ),
    (
        "Bytes",
        "is_empty",
        "() -> Bool",
        "Whether there are no bytes.",
    ),
    (
        "Bytes",
        "get",
        "(index: Int) -> Int?",
        "The byte at the index, from 0 to 255, or `None` when the index is negative or past the end.",
    ),
    (
        "Bytes",
        "slice",
        "(from: Int, to: Int) -> Bytes",
        "The bytes from `from` up to, not including, `to`. A negative index counts from the end and one past either end stops at it, as for `xs[from:to]`.",
    ),
    (
        "Bytes",
        "concat",
        "(other: Bytes) -> Bytes",
        "The bytes followed by `other`, as new bytes.",
    ),
    (
        "Bytes",
        "to_text",
        "() -> Result[Text, Text]",
        "The bytes read as UTF-8 text, or the position of the first byte that is not valid.",
    ),
    (
        "Bytes",
        "to_list",
        "() -> List[Int]",
        "The bytes as a list of integers from 0 to 255.",
    ),
    (
        "Scaler",
        "apply",
        "(values: List[Float]) -> List[Float]",
        "Standardizes values with the mean and population std fitted on the training rows.",
    ),
    (
        "Scaler",
        "inverse",
        "(values: List[Float]) -> List[Float]",
        "Reverses `apply`, recovering the original values.",
    ),
    (
        "Scaler",
        "mean",
        "() -> Float",
        "The fitted mean of the training values.",
    ),
    (
        "Scaler",
        "std",
        "() -> Float",
        "The fitted population standard deviation of the training values.",
    ),
    (
        "LabelEncoder",
        "encode",
        "(value: Text) -> Int?",
        "The integer code of a label seen when fitting, or `None` for an unseen label.",
    ),
    (
        "LabelEncoder",
        "decode",
        "(code: Int) -> Text?",
        "The label of a code, or `None` when the code is out of range.",
    ),
    (
        "LabelEncoder",
        "classes",
        "() -> List[Text]",
        "The fitted classes in sorted order.",
    ),
    (
        "Features",
        "transform",
        "(row: Map[Text, Float]) -> List[Float]",
        "Produces the feature vector of one row using the fitted statistics and encodings.",
    ),
    (
        "Features",
        "names",
        "() -> List[Text]",
        "The feature names in the order of the produced vector.",
    ),
    (
        "Features",
        "width",
        "() -> Int",
        "The number of features in the produced vector.",
    ),
    (
        "Features",
        "target",
        "() -> Text",
        "The name of the target column, if one was given when fitting.",
    ),
    (
        "Optimizer",
        "set_schedule",
        "(schedule: Schedule) -> None",
        "Attaches an LR schedule to the optimizer.",
    ),
    (
        "Optimizer",
        "state",
        "() -> Map[Text, Tensor[f32, ...]]",
        "A flat map of FP32 moment, master-weight and step slots, suitable for saving.",
    ),
    (
        "Optimizer",
        "load_state",
        "(state: Map[Text, Tensor[f32, ...]]) -> Result[(), Text]",
        "Restores saved slots, checking their shapes against the watched parameters.",
    ),
    (
        "Schedule",
        "step",
        "(t: Int) -> Float",
        "The learning-rate multiplier at 0-based step `t`.",
    ),
    (
        "Accumulator",
        "backward",
        "(tape: Tape, loss: Tensor[d, ...]) -> None",
        "Calls `backward` with `accumulate = true` and `scale = 1 / microsteps` and counts one call.",
    ),
    (
        "Accumulator",
        "ready",
        "() -> Bool",
        "Whether all `microsteps` backward calls have been made.",
    ),
    (
        "StepReport",
        "step",
        "() -> Int",
        "The 1-based optimizer update count.",
    ),
    (
        "StepReport",
        "lr",
        "() -> Float",
        "The learning rate used by this step.",
    ),
    (
        "StepReport",
        "grad_norm",
        "() -> Float",
        "The pre-clip L2 norm of the gradients.",
    ),
    (
        "StepReport",
        "overflow",
        "() -> Bool",
        "Whether a gradient overflow was detected.",
    ),
    (
        "Tape",
        "bind",
        "(name: Text, value: Tensor[f32, ..]) -> Tensor[f32, ..]",
        "Registers a parameter under `name` and returns it unchanged. The same call as `std.nn.bind(tape, name, value)`.",
    ),
    (
        "Tape",
        "backward",
        "(loss: Tensor[f32, 1], retain_graph: Bool = false, accumulate: Bool = false, scale: Float = 1.0) -> Grads",
        "Runs the reverse pass from `loss` and returns the gradients. The function form `std.autograd.backward` takes the tape as its first argument.",
    ),
    (
        "Tape",
        "retain_graph",
        "() -> None",
        "Keeps the graph after `backward` for another reverse pass.",
    ),
    (
        "Tape",
        "clear",
        "() -> None",
        "Drops nodes and gradients while keeping the current parameter values.",
    ),
    (
        "Tape",
        "checkpoint",
        "(segment: (Tape) -> R) -> R",
        "Records only the inputs and closure of `segment`, recomputing it during `backward`.",
    ),
    (
        "Var",
        "value",
        "() -> Tensor",
        "The current value of the watched variable.",
    ),
    (
        "Var",
        "requires_grad",
        "() -> Bool",
        "Whether the variable is trainable.",
    ),
    (
        "Var",
        "freeze",
        "() -> None",
        "Freezes the variable, so its gradient is zero.",
    ),
    (
        "Var",
        "name",
        "() -> Text",
        "The name given to `std.autograd.watch`.",
    ),
    (
        "Tape",
        "param",
        "(name: Text) -> Tensor[f32, ..]",
        "The current value of a parameter, after the last optimizer step. The function form `std.nn.param` also checks the annotated shape.",
    ),
    (
        "Grads",
        "get",
        "(name: Text) -> Tensor[f32, ..]",
        "The gradient of a parameter by name. The function forms `std.nn.grad` and `std.autograd.grad` also check the annotated shape.",
    ),
    (
        "AdamW",
        "step",
        "(tape: Tape, t: Int? = None, accumulator: Accumulator? = None) -> StepReport | () -> Int",
        "Applies one autograd update; with no arguments gives the update count of the native `AdamW` helper.",
    ),
    (
        "AdamW",
        "set_schedule",
        "(schedule: Schedule) -> None",
        "Attaches an LR schedule to the optimizer.",
    ),
    (
        "AdamW",
        "state",
        "() -> Map[Text, Tensor[f32, ...]]",
        "A flat map of FP32 moment, master-weight and step slots, suitable for saving.",
    ),
    (
        "AdamW",
        "load_state",
        "(state: Map[Text, Tensor[f32, ...]]) -> Result[(), Text]",
        "Restores saved slots, checking their shapes against the watched parameters.",
    ),
    (
        "Optimizer",
        "step",
        "(tape: Tape, t: Int? = None, accumulator: Accumulator? = None) -> StepReport",
        "Applies the gradients recorded on the tape to its parameters. AdamW keeps its moments and FP32 master slots in the optimizer.",
    ),
    (
        "GBDT",
        "predict",
        "(x: Tensor[f32, N, D]) -> Tensor[f32, N]",
        "Predictions: probabilities for binary, labels for multiclass, values for regression.",
    ),
    (
        "GBDT",
        "predict_proba",
        "(x: Tensor[f32, N, D]) -> Tensor[f32, ..]",
        "Class probabilities; `[N]` for binary, `[N, C]` for multiclass.",
    ),
    (
        "GBDT",
        "importances",
        "() -> Map[Text, Float]",
        "Normalized split gain per feature, in the order `f0`, `f1`, ... of the columns used for fitting.",
    ),
    (
        "GBDT",
        "best_iteration",
        "() -> Int",
        "The best iteration on the validation split.",
    ),
    (
        "GBDT",
        "n_trees",
        "() -> Int",
        "The number of trees kept in the model.",
    ),
    (
        "GBDT",
        "classes",
        "() -> List[Text]",
        "The classes in sorted order, for classification.",
    ),
    (
        "LogisticSGDModel",
        "weights",
        "() -> List[Float]",
        "The fitted f64 weight vector in feature order; use `std.tensor.from_vec` for a `Tensor[f64, D]`.",
    ),
    (
        "LogisticSGDModel",
        "bias",
        "() -> Float",
        "The fitted intercept; regularization is not applied to it.",
    ),
    (
        "CausalLM",
        "config",
        "() -> Config",
        "The validated `Config` of this model.",
    ),
    (
        "CausalLM",
        "params",
        "() -> Map[Text, Tensor]",
        "All named HF parameter tensors; tied `lm_head.weight` shares the embedding buffer.",
    ),
    (
        "KVCache",
        "append",
        "(layer: Int, k: Tensor, v: Tensor) -> None",
        "Writes `[B, Hkv, S, D]` keys and values for `layer` at `len()` and advances the length.",
    ),
    (
        "KVCache",
        "slice",
        "(layer: Int, start: Int, end: Int) -> (Tensor, Tensor)",
        "Returns the cached keys and values of `layer` in `[B, Hkv, end-start, D]` layout.",
    ),
    (
        "KVCache",
        "len",
        "() -> Int",
        "The number of cached sequence positions.",
    ),
    (
        "KVCache",
        "clear",
        "() -> None",
        "Resets the cached length to 0.",
    ),
    (
        "Config",
        "architectures",
        "() -> List[Text]",
        "The supported architecture names from `config.json`.",
    ),
    (
        "Config",
        "hidden_size",
        "() -> Int",
        "The model dimension `C`.",
    ),
    (
        "Config",
        "num_hidden_layers",
        "() -> Int",
        "The number of Transformer blocks.",
    ),
    (
        "Config",
        "num_attention_heads",
        "() -> Int",
        "The number of query heads `H`.",
    ),
    (
        "Config",
        "num_key_value_heads",
        "() -> Int",
        "The number of key/value heads `Hkv` for grouped-query attention.",
    ),
    (
        "Config",
        "intermediate_size",
        "() -> Int",
        "The SwiGLU inner dimension `I`.",
    ),
    (
        "Config",
        "head_dim",
        "() -> Int",
        "The dimension `D` of each attention head.",
    ),
    (
        "Config",
        "rope_theta",
        "() -> Float",
        "The RoPE base `base`.",
    ),
    (
        "Config",
        "rope_scaling",
        "() -> Value",
        "The `rope_scaling` object from `config.json` as `std.json.Value` (null when absent).",
    ),
    (
        "Config",
        "vocab_size",
        "() -> Int",
        "The number of token ids `V`.",
    ),
    (
        "Config",
        "max_position_embeddings",
        "() -> Int?",
        "The maximum supported sequence length, if set.",
    ),
    (
        "Config",
        "rms_norm_eps",
        "() -> Float",
        "The epsilon added inside RMSNorm.",
    ),
    (
        "Config",
        "tie_word_embeddings",
        "() -> Bool",
        "Whether `lm_head.weight` shares `model.embed_tokens.weight`.",
    ),
    (
        "Config",
        "eos_token_id",
        "() -> Int?",
        "The end-of-sequence token id, if set.",
    ),
    (
        "OnnxModel",
        "inputs",
        "() -> List[(Text, Text, List[Int])]",
        "The inputs of the model: name, element type (`float32`, `int64`...) and shape, `-1` for a dimension that is given at run time.",
    ),
    (
        "OnnxModel",
        "outputs",
        "() -> List[(Text, Text, List[Int])]",
        "The outputs of the model, as `inputs`.",
    ),
    (
        "OnnxModel",
        "run",
        "(inputs: Map[Text, OnnxValue]) -> Result[Map[Text, OnnxValue], Text]",
        "Runs the model on its inputs, by name, and gives every output by name. A missing input, a shape or an element type the model does not take is an `Err` with ONNX Runtime's message. Calls on one model run one after the other.",
    ),
    (
        "OnnxModel",
        "save",
        "(value, path: Text) -> Result[None, Text]",
        "Writes `value` with the safetensors format to `path`, exactly as `std.model.save(value, path)` does (same bytes, same errors; RFC 0034). Load it back with `std.model.load`/`model.load`. Needs `fs.write`.",
    ),
    (
        "OnnxModel",
        "run_batch",
        "(t: Tensor[f32, ..], chunk?: Int) -> Result[OnnxValue, Text]",
        "Runs the model on an f32 tensor whose first dimension is a batch: `std.tensor.stack` makes one from a list of images. `chunk` is the number of rows per ONNX Runtime call. Omit it to let the runtime pick one from the tensor shape (about 16 MB of input per call, clamped to 32-128 rows), pass a positive `Int` to set it, or pass 0 for one call over the whole batch. Fewer calls save dispatch but cost more to stack and split: 32-128 is the range to start tuning in, and a batch of a few thousand in one call is often slower than per-image `run`. The first model output is returned, with one row per input in the same order, so changing `chunk` does not change the result. A shape or element type the model does not take is a Text error.",
    ),
    (
        "OnnxValue",
        "shape",
        "() -> List[Int]",
        "The dimensions of the tensor.",
    ),
    (
        "OnnxValue",
        "kind",
        "() -> Text",
        "The element type: `float32`, `int64` or `bool`.",
    ),
    (
        "OnnxValue",
        "floats",
        "() -> List[Float]",
        "The values of a `float32` tensor, in row-major order.",
    ),
    (
        "OnnxValue",
        "rows",
        "(width: Int) -> List[List[Float]]",
        "The values of a `float32` tensor as rows of `width` values, taken straight from the contiguous buffer in row-major order. `width` is normally the last dimension of a batch output, so `model.run_batch(batch).unwrap().rows(width)` gives one feature row per input without slicing a flat list in the interpreter (#580). It is an error when `width` is not positive or does not divide the number of values.",
    ),
    (
        "OnnxValue",
        "ints",
        "() -> List[Int]",
        "The values of an `int64` or `bool` tensor, in row-major order.",
    ),
    (
        "OnnxValue",
        "top_k",
        "(k: Int, normalize: Text) -> List[List[(Int, Float)]]",
        "For each vector along the last dimension of a `float32` tensor (each row of the logits), its `k` largest values with their positions, largest first; a tie goes to the lower position. `normalize` is `none`, `softmax` or `log_softmax`, applied to each vector first. In native code: the step of a beam search over a vocabulary of 60,000 tokens, or the label of each token of a tagger.",
    ),
    (
        "OnnxValue",
        "take_rows",
        "(rows: List[Int]) -> OnnxValue",
        "The rows of the first dimension at `rows`, in that order, a row possibly more than once: the reordering of the cache of a decoder after a step of a beam search.",
    ),
    (
        "Tokenizer",
        "encode",
        "(text: Text) -> Result[Encoding, Text]",
        "The tokens of `text`, with the special tokens of the model.",
    ),
    (
        "Tokenizer",
        "decode",
        "(ids: List[Int], skip_special: Bool) -> Result[Text, Text]",
        "The text of `ids`, without the special tokens when `skip_special`.",
    ),
    (
        "Tokenizer",
        "id_of",
        "(token: Text) -> Int?",
        "The id of a token of the vocabulary (`</s>`, `<pad>`), or `None`.",
    ),
    (
        "Encoding",
        "ids",
        "() -> List[Int]",
        "The ids of the tokens, for the model.",
    ),
    (
        "Encoding",
        "tokens",
        "() -> List[Text]",
        "The tokens as text.",
    ),
    (
        "Encoding",
        "offsets",
        "() -> List[(Int, Int)]",
        "Where each token is in the text: the position of its first character and of the one after its last, in characters (as spaCy's `start_char` and `end_char`). A special token has `(0, 0)`.",
    ),
    (
        "Encoding",
        "words",
        "() -> List[Int?]",
        "The word of the text each token belongs to, or `None` for a special token: the sub-words of one word have the same number.",
    ),
    ("Sparse", "rows", "() -> Int", "The number of rows."),
    ("Sparse", "cols", "() -> Int", "The number of columns."),
    (
        "Sparse",
        "nnz",
        "() -> Int",
        "How many values are stored: the ones that are not zero.",
    ),
    (
        "Sparse",
        "get",
        "(row: Int, col: Int) -> Float",
        "The value at a place, 0 when nothing is stored there. A place outside the matrix is an error.",
    ),
    (
        "Sparse",
        "row",
        "(i: Int) -> List[(Int, Float)]",
        "The `(column, value)` pairs of row `i`, in order of column.",
    ),
    (
        "Sparse",
        "select_rows",
        "(rows: List[Int]) -> Sparse",
        "The rows in the order given (a train/test split); a row given twice appears twice.",
    ),
    (
        "Sparse",
        "select_cols",
        "(cols: List[Int]) -> Sparse",
        "The columns in the order given (the kept features): column `cols[j]` becomes column `j`.",
    ),
    (
        "Sparse",
        "row_sums",
        "() -> List[Float]",
        "The sum of each row.",
    ),
    (
        "Sparse",
        "col_sums",
        "() -> List[Float]",
        "The sum of each column.",
    ),
    (
        "Sparse",
        "row_counts",
        "() -> List[Int]",
        "How many values each row stores.",
    ),
    (
        "Sparse",
        "col_counts",
        "() -> List[Int]",
        "How many rows have a value in each column: the document frequency of a word.",
    ),
    (
        "Sparse",
        "normalize_rows",
        "() -> Sparse",
        "Each row divided by its length (L2 norm), so it has length 1; an empty row stays empty.",
    ),
    (
        "Sparse",
        "transpose",
        "() -> Sparse",
        "Rows become columns.",
    ),
    (
        "Sparse",
        "scale",
        "(k: Float) -> Sparse",
        "Every value times `k`.",
    ),
    (
        "Sparse",
        "scale_rows",
        "(weights: List[Float]) -> Sparse",
        "Row `i` times `weights[i]`; the list has one weight per row.",
    ),
    (
        "Sparse",
        "scale_cols",
        "(weights: List[Float]) -> Sparse",
        "Column `j` times `weights[j]` (the idf weights of TF-IDF); the list has one weight per column.",
    ),
    (
        "Sparse",
        "matvec",
        "(x: Tensor[f32, C]) -> Tensor[f32, R]",
        "The matrix times a vector with one value per column. Another length is an error.",
    ),
    (
        "Sparse",
        "matmul",
        "(b: Tensor[f32, C, K]) -> Tensor[f32, R, K]",
        "The matrix times a dense matrix with one row per column of this one. Other sizes are an error.",
    ),
    (
        "Sparse",
        "to_dense",
        "() -> Tensor[f32, R, C]",
        "The whole matrix as a dense tensor, zeros included: rows times columns values, so only for a small one.",
    ),
    (
        "Generator",
        "int",
        "(low: Int, high: Int) -> Int",
        "The next whole number from `low` to `high`, both included, all equally likely. `low` above `high` is an error.",
    ),
    (
        "Generator",
        "float",
        "() -> Float",
        "The next number from 0 up to, not including, 1, with 53 random bits.",
    ),
    (
        "Generator",
        "choice",
        "(items: List[T]) -> T",
        "One item of the list, chosen at random. An empty list is an error.",
    ),
    (
        "Generator",
        "shuffle",
        "(items: List[T]) -> List[T]",
        "A new list with the same items in a random order. The list that was given is not changed.",
    ),
    (
        "Generator",
        "sample",
        "(items: List[T], n: Int) -> List[T]",
        "`n` different items of the list, in random order (a list of `n` places, not a draw with repeats). `n` is from 0 to the length of the list. The list that was given is not changed.",
    ),
    (
        "Duration",
        "seconds",
        "() -> Float",
        "The length as a number of seconds.",
    ),
    (
        "Duration",
        "minutes",
        "() -> Float",
        "The length in minutes (60 seconds).",
    ),
    (
        "Duration",
        "hours",
        "() -> Float",
        "The length in hours (3600 seconds).",
    ),
    (
        "Duration",
        "days",
        "() -> Float",
        "The length in days (86400 seconds).",
    ),
    (
        "Duration",
        "add",
        "(other: Duration) -> Duration",
        "The two lengths added, as a new duration.",
    ),
    (
        "Duration",
        "sub",
        "(other: Duration) -> Duration",
        "The other length taken away from this one, as a new duration.",
    ),
    (
        "Duration",
        "compare",
        "(other: Duration) -> Int",
        "-1, 0 or 1 when this duration is shorter, equal to or longer than the other.",
    ),
    (
        "TaskHandle",
        "is_done",
        "() -> Bool",
        "Whether the background task has finished.",
    ),
    (
        "TaskHandle",
        "cancel",
        "() -> Bool",
        "Requests cooperative cancellation of the task, checked between statements; returns whether it was still running.",
    ),
    (
        "TaskHandle",
        "wait",
        "(timeout_seconds?: Float) -> Result[None, Text]",
        "Waits for the background task to finish, up to `timeout_seconds`; returns `Err` when the timeout expires.",
    ),
    (
        "RateLimiter",
        "acquire",
        "() -> None",
        "Blocks until a slot is free in the window, then consumes it. Safe to call from many tasks and requests at once.",
    ),
    (
        "RateLimiter",
        "available",
        "() -> Int",
        "How many calls are still allowed in the current window, without blocking.",
    ),
    (
        "Cache",
        "get",
        "(key: Text) -> V?",
        "The value of the key, or `None` if it is not there or has expired. Counts as a use of the key.",
    ),
    (
        "Cache",
        "set",
        "(key: Text, value: V)",
        "Stores the value, replacing the old one. If the cache is full, the entry used least recently is dropped.",
    ),
    (
        "Cache",
        "remove",
        "(key: Text) -> V?",
        "Removes the key and gives its value, or `None`.",
    ),
    (
        "Cache",
        "clear",
        "() -> Int",
        "Removes every entry and says how many there were.",
    ),
    (
        "Cache",
        "len",
        "() -> Int",
        "How many entries there are (an expired one counts until it is met).",
    ),
    (
        "Sink",
        "send",
        "(data: Text)",
        "Writes one event. A `Text` is sent as it is, any other value as JSON. A text with several lines becomes several `data:` lines. If the client has gone, this is an error that ends the producer.",
    ),
    (
        "Sink",
        "event",
        "(name: Text, data: Text)",
        "Writes an event with a name (an `event:` line), such as `done`.",
    ),
    (
        "Sink",
        "comment",
        "(text: Text)",
        "Writes a comment line (starts with `:`). Clients ignore it; it keeps the connection open.",
    ),
    (
        "Request",
        "header",
        "(name: Text) -> Text?",
        "The first value of the header, or `None`. The name is not case sensitive.",
    ),
    (
        "Request",
        "cookie",
        "(name: Text) -> Text?",
        "The value of a cookie the browser sent (from the `cookie` header), or `None`. The name is case sensitive, as cookies are.",
    ),
    (
        "Request",
        "method",
        "() -> Text",
        "The HTTP method, in capitals: `GET`, `POST`, ...",
    ),
    (
        "Request",
        "path",
        "() -> Text",
        "The path of the URL, as it was sent, without the query string.",
    ),
    (
        "Request",
        "body",
        "() -> Bytes",
        "The body as it came, whatever its content type (empty for `GET` and `DELETE`, and in a `@middleware`, which runs before the body is read).",
    ),
    (
        "Request",
        "text",
        "() -> Result[Text, Text]",
        "The body read as UTF-8 text, or the position of the first byte that is not valid.",
    ),
    (
        "Request",
        "form",
        "() -> Map[Text, Text]",
        "The text fields of a form body, `application/x-www-form-urlencoded` (an HTML form) or `multipart/form-data`; empty for any other body. A field sent twice keeps the last value. The same fields also fill the payload parameter of the endpoint, as a query string does.",
    ),
    (
        "Request",
        "uploads",
        "() -> List[Upload]",
        "The files of a `multipart/form-data` body (an `<input type=\"file\">`), in the order they came. The body of a request is limited to 2 MB.",
    ),
    (
        "Upload",
        "name",
        "() -> Text",
        "The name of the form field.",
    ),
    (
        "Upload",
        "filename",
        "() -> Text?",
        "The name of the file as the client sent it. It comes from the client: do not use it as a path without checking it.",
    ),
    (
        "Upload",
        "content_type",
        "() -> Text?",
        "The content type the client gave for the file, if any.",
    ),
    (
        "Upload",
        "bytes",
        "() -> Bytes",
        "The content of the file as it came.",
    ),
    (
        "Upload",
        "text",
        "() -> Result[Text, Text]",
        "The content of the file read as UTF-8 text, or the position of the first byte that is not valid.",
    ),
    (
        "Upload",
        "len",
        "() -> Int",
        "The size of the file in bytes.",
    ),
    (
        "SqliteDb",
        "execute",
        "(sql: Text, params?: List[Text | Int | Float | Bool | None]) -> Result[Int, Text]",
        "Runs an INSERT/UPDATE/DELETE (or a multi-statement script without params) on the persistent connection.",
    ),
    (
        "SqliteDb",
        "query",
        "(sql: Text, params?: List[Text | Int | Float | Bool | None]) -> Result[Text, Text]",
        "Runs a SELECT on the persistent connection and returns rows as a JSON array as Text.",
    ),
    (
        "PostgresClient",
        "execute",
        "(sql: Text, params) -> Result[Int, Text]",
        "Runs a statement and gives the number of rows it changed. `params` fill `$1`, `$2`, ... and are never written into the SQL: a list when they are of one type (`[\"a\", \"b\"]`), a tuple when not (`(\"done\", 3)`). `None` is `NULL`.",
    ),
    (
        "PostgresClient",
        "query",
        "(sql: Text, params) -> Result[List[Row], Text]",
        "Runs a query and gives its rows as a list of a `type` of the program, which must be written down: `let rows: List[Job] = db.query(sql, [id])?`. A field is read from the column of the same name; `T?` allows `NULL`. `json` and `jsonb` come as `Text`; a `timestamptz`, `numeric` or `uuid` column must be cast in the SQL (`created_at::text`).",
    ),
    (
        "PgVectorClient",
        "insert",
        "(collection: Text, id: Text, text: Text, vector: Tensor[f32, 768])",
        "Stores a document with its vector in a collection.",
    ),
    (
        "PgVectorClient",
        "search_collection",
        "(collection: Text) -> VectorQuery",
        "Starts a search in a collection.",
    ),
    (
        "PgVectorClient",
        "with_vector",
        "(vector: Tensor[f32, 768]) -> VectorQuery",
        "On a query: sets the vector to search for. A search needs one.",
    ),
    (
        "PgVectorClient",
        "limit",
        "(n: Int) -> VectorQuery",
        "On a query: sets how many rows to return; the default is 10.",
    ),
    (
        "PgVectorClient",
        "execute",
        "() -> List",
        "On a query: runs the search. The rows have `id`, `text` and `score`, the most similar first.",
    ),
    (
        "OpenAIClient",
        "with_tools",
        "(tools: List[Text]) -> OpenAIClient",
        "Sets JSON tool/function schemas to send in the `tools` field of `/chat/completions`.",
    ),
    (
        "OpenAIClient",
        "tool_choice",
        "(choice: Text) -> OpenAIClient",
        "Sets `tool_choice` (`\"auto\"`, `\"none\"`, `\"required\"` or a tool name).",
    ),
    (
        "OpenAIClient",
        "response_format",
        "(format: Text) -> OpenAIClient",
        "Sets `response_format` as a JSON object (e.g. `{\"type\":\"json_object\"}` or a `json_schema` object).",
    ),
    (
        "LlmReply",
        "tool_calls",
        "() -> List[Text]",
        "Tool calls returned by the provider as JSON objects with `id`, `type` and `function.name`/`function.arguments`; empty when the model did not call a tool.",
    ),
];

/// What the built-in methods do: (type, method, summary). The signatures are in `stdlib.rs`.
pub const METHODS: &[(&str, &str, &str)] = &[
    ("Text", "is_empty", "Whether the text has no characters."),
    (
        "Text",
        "len",
        "The length in bytes (a letter with an accent is more than one).",
    ),
    ("Text", "trim", "Removes whitespace at both ends."),
    ("Text", "trim_start", "Removes whitespace at the start."),
    ("Text", "trim_end", "Removes whitespace at the end."),
    (
        "Text",
        "strip_prefix",
        "The text without `prefix`, or `None` when it does not begin with it.",
    ),
    (
        "Text",
        "strip_suffix",
        "The text without `suffix`, or `None` when it does not end with it.",
    ),
    (
        "Text",
        "split_once",
        "The text before and after the first `sep` as a pair in an option, or `None` when `sep` is absent. An empty separator is an error.",
    ),
    (
        "Text",
        "rsplit",
        "The pieces separated by `sep`, from the right: the last piece comes first. `len()` counts bytes but the separator is compared as text; an empty separator is an error.",
    ),
    (
        "Text",
        "pad_left",
        "Pads on the left with the one-character `fill` until the text has `n` characters (`len()` still counts bytes). A text already that long is unchanged; a negative `n` or a `fill` of another length is an error.",
    ),
    (
        "Text",
        "pad_right",
        "Pads on the right with the one-character `fill` until the text has `n` characters. The same limits as `pad_left` apply.",
    ),
    (
        "Text",
        "count",
        "How many times `part` appears without overlapping. An empty `part` is an error.",
    ),
    (
        "Text",
        "is_digit",
        "Whether the text is exactly one Unicode numeric character (`'7'`, `'²'`). An empty or longer text is false.",
    ),
    (
        "Text",
        "is_alpha",
        "Whether the text is exactly one Unicode alphabetic character (`'a'`, `'é'`). An empty or longer text is false.",
    ),
    (
        "Text",
        "is_upper",
        "Whether the text is exactly one uppercase character (`'A'`, `'É'`). An empty or longer text is false.",
    ),
    (
        "Text",
        "to_title",
        "The text in title case: each word starts with an uppercase character and the rest is lower case. `len()` counts bytes, not characters.",
    ),
    ("Text", "to_lowercase", "The text in lower case."),
    ("Text", "to_uppercase", "The text in upper case."),
    ("Text", "contains", "Whether `part` appears in the text."),
    (
        "Text",
        "starts_with",
        "Whether the text begins with `prefix`.",
    ),
    ("Text", "ends_with", "Whether the text ends with `suffix`."),
    ("Text", "replace", "Every `from` replaced by `to`."),
    (
        "Text",
        "split",
        "Cuts the text at every `sep`. An empty `sep` is an error.",
    ),
    (
        "Text",
        "find",
        "The byte position of the first `part`, or `None`.",
    ),
    (
        "Text",
        "to_int",
        "The text as an `Int`, ignoring whitespace at the ends, or `None` if it is not one.",
    ),
    (
        "Text",
        "to_float",
        "The text as a `Float`, ignoring whitespace at the ends, or `None`.",
    ),
    ("Text", "chars", "The characters, each as a `Text`."),
    ("Text", "lines", "The lines, without their line breaks."),
    (
        "Text",
        "slice",
        "The characters from `start` up to `end`; see `std.text.slice`.",
    ),
    ("List", "is_empty", "Whether the list has no items."),
    ("List", "len", "The number of items."),
    (
        "List",
        "push",
        "Adds an item at the end. Lists are shared: every name for the list sees it.",
    ),
    (
        "List",
        "contains",
        "Whether an item equal to `x` is in the list.",
    ),
    ("List", "first", "The first item, or `None`."),
    ("List", "last", "The last item, or `None`."),
    (
        "List",
        "pop",
        "Removes and returns the last item, or `None`.",
    ),
    (
        "List",
        "get",
        "The item at position `i`, or `None` if there is none. A negative `i` gives `None`.",
    ),
    (
        "List",
        "sort",
        "Orders the list in place, smallest first. The items must be numbers, text or `Bool`.",
    ),
    ("List", "reverse", "Reverses the list in place."),
    ("List", "insert", "See `std.iter.insert`."),
    ("List", "remove", "See `std.iter.remove`."),
    ("List", "append", "See `std.iter.append`."),
    ("List", "push_all", "See `std.iter.push_all`."),
    ("List", "unique", "See `std.iter.unique`."),
    ("List", "flat_map", "See `std.iter.flat_map`."),
    ("List", "group_by", "See `std.iter.group_by`."),
    ("List", "sort_by", "See `std.iter.sort_by`."),
    ("List", "sort_by_key", "See `std.iter.sort_by_key`."),
    ("List", "index_of", "See `std.iter.index_of`."),
    ("List", "chunks", "See `std.iter.chunks`."),
    ("List", "windows", "See `std.iter.windows`."),
    ("List", "min_by", "See `std.iter.min_by`."),
    ("List", "max_by", "See `std.iter.max_by`."),
    ("List", "map", "See `std.iter.map`."),
    ("List", "filter", "See `std.iter.filter`."),
    ("List", "take", "See `std.iter.take`."),
    ("List", "skip", "See `std.iter.skip`."),
    ("List", "count", "How many items make `f` true."),
    ("List", "any", "See `std.iter.any`."),
    ("List", "all", "See `std.iter.all`."),
    ("List", "find", "See `std.iter.find`."),
    ("List", "for_each", "See `std.iter.for_each`."),
    ("List", "fold", "See `std.iter.fold`."),
    ("List", "enumerate", "See `std.iter.enumerate`."),
    ("List", "zip", "See `std.iter.zip`."),
    ("List", "sum", "See `std.iter.sum`."),
    ("List", "min", "See `std.iter.min`."),
    ("List", "max", "See `std.iter.max`."),
    ("List", "join", "See `std.string.join`."),
    ("List", "slice", "See `std.iter.slice`."),
    ("Option", "is_some", "Whether there is a value."),
    ("Option", "is_none", "Whether there is no value."),
    ("Option", "unwrap", "The value. `None` is an error."),
    ("Option", "unwrap_or", "The value, or `default` for `None`."),
    (
        "Option",
        "unwrap_or_else",
        "The value, or the result of `f()` for `None`.",
    ),
    (
        "Option",
        "expect",
        "The value. `None` is an error with your message.",
    ),
    ("Option", "map", "`Some(f(value))`, or `None` for `None`."),
    (
        "Option",
        "and_then",
        "`f(value)`, which is itself an option, or `None` for `None`.",
    ),
    (
        "Option",
        "filter",
        "The option itself if there is a value and `f(value)` is true, otherwise `None`.",
    ),
    (
        "Option",
        "ok_or",
        "`Ok(value)`, or `Err(error)` for `None`.",
    ),
    ("Result", "is_ok", "Whether it is an `Ok`."),
    ("Result", "is_err", "Whether it is an `Err`."),
    (
        "Result",
        "unwrap",
        "The value of an `Ok`. An `Err` is an error.",
    ),
    (
        "Result",
        "expect",
        "The value of an `Ok`. An `Err` is an error with your message.",
    ),
    (
        "Result",
        "unwrap_or",
        "The value of an `Ok`, or `default` for an `Err`.",
    ),
    (
        "Result",
        "unwrap_or_else",
        "The value of an `Ok`, or `f(error)` for an `Err`.",
    ),
    (
        "Result",
        "map",
        "Applies `f` to the value of an `Ok`; an `Err` stays as it is.",
    ),
    (
        "Result",
        "map_err",
        "Applies `f` to the error of an `Err`; an `Ok` stays as it is.",
    ),
    (
        "Result",
        "and_then",
        "For an `Ok`, `f(value)`, which is itself a `Result` with the same error type; an `Err` stays as it is.",
    ),
    (
        "Result",
        "ok",
        "`Some(value)` for an `Ok`, otherwise `None`.",
    ),
    (
        "Result",
        "err",
        "`Some(error)` for an `Err`, otherwise `None`.",
    ),
    (
        "Map",
        "insert",
        "Sets the value of a key, replacing the old one. Maps are shared like lists.",
    ),
    ("Map", "get", "The value of a key, or `None`."),
    ("Map", "get_or", "See `std.map.get_or`."),
    ("Map", "update", "See `std.map.update`."),
    (
        "Map",
        "remove",
        "Removes a key and returns its value, or `None`.",
    ),
    ("Map", "contains_key", "Whether the key is in the map."),
    ("Map", "len", "The number of entries."),
    ("Map", "is_empty", "Whether the map has no entries."),
    ("Map", "keys", "The keys, in key order."),
    ("Map", "values", "The values, in key order."),
    ("Map", "entries", "The `(key, value)` pairs, in key order."),
    ("Set", "insert", "Adds an item. Sets are shared like maps."),
    (
        "Set",
        "insert_all",
        "Adds a whole list in one runtime call.",
    ),
    (
        "Set",
        "remove",
        "Takes an item away; one that is not there changes nothing.",
    ),
    (
        "Set",
        "contains",
        "Whether the item is in the set; `x in s` writes the same check.",
    ),
    (
        "Set",
        "contains_all",
        "Whether each item of a list is present, in one runtime call.",
    ),
    (
        "Set",
        "count_present",
        "How many items of a list are present, in one runtime call.",
    ),
    ("Set", "len", "The number of different items."),
    ("Set", "is_empty", "Whether the set has no items."),
    (
        "Set",
        "to_list",
        "The items as a list, in the deterministic order of map keys.",
    ),
    ("Set", "union", "See `std.set.union`."),
    ("Set", "intersection", "See `std.set.intersection`."),
    ("Set", "difference", "See `std.set.difference`."),
    ("Set", "is_subset", "See `std.set.is_subset`."),
    ("Table", "len", "The number of rows."),
    ("Table", "is_empty", "Whether the table has no rows."),
    ("Table", "to_rows", "See `std.table.to_rows`."),
    ("Table", "sql", "See `std.table.sql`."),
    ("Table", "filter", "See `std.table.filter`."),
    ("Table", "map", "See `std.table.map`."),
    ("Table", "take", "See `std.table.take`."),
    ("Table", "collect", "See `std.table.collect`."),
    ("Table", "head", "See `std.table.head`."),
    ("Table", "tail", "See `std.table.tail`."),
    ("Table", "sort_by", "See `std.table.sort_by`."),
    ("Table", "sort_by_desc", "See `std.table.sort_by_desc`."),
    ("Table", "concat", "See `std.table.concat`."),
    ("Table", "split", "See `std.table.split`."),
    ("Table", "select", "See `std.table.select`."),
    ("Table", "dropna", "See `std.table.dropna`."),
    ("Table", "sample", "See `std.table.sample`."),
    ("Table", "with_column", "See `std.table.with_column`."),
    ("Table", "group_by", "See `std.table.group_by`."),
    ("Table", "left_join", "See `std.table.left_join`."),
    ("Table", "inner_join", "See `std.table.inner_join`."),
    ("Table", "right_join", "See `std.table.right_join`."),
    ("Table", "pivot", "See `std.table.pivot`."),
    ("Table", "melt", "See `std.table.melt`."),
    ("Table", "rolling", "See `std.table.rolling`."),
    ("Table", "rolling_by", "See `std.table.rolling_by`."),
    ("Table", "resample", "See `std.table.resample`."),
    (
        "Table",
        "resample_in_zone",
        "See `std.table.resample_in_zone`.",
    ),
    ("Table", "shift", "See `std.table.shift`."),
    ("Table", "diff", "See `std.table.diff`."),
    ("Table", "cum_sum", "See `std.table.cum_sum`."),
    ("Table", "rank", "See `std.table.rank`."),
    ("Tensor", "add", "See `std.tensor.add`."),
    ("Tensor", "sub", "See `std.tensor.sub`."),
    ("Tensor", "mul", "See `std.tensor.mul`."),
    ("Tensor", "div", "See `std.tensor.div`."),
    ("Tensor", "scale", "See `std.tensor.scale`."),
    ("Tensor", "relu", "See `std.tensor.relu`."),
    ("Tensor", "sigmoid", "See `std.tensor.sigmoid`."),
    ("Tensor", "ln", "See `std.tensor.ln`."),
    ("Tensor", "exp", "See `std.tensor.exp`."),
    ("Tensor", "asin", "See `std.tensor.asin`."),
    ("Tensor", "acos", "See `std.tensor.acos`."),
    ("Tensor", "atan", "See `std.tensor.atan`."),
    ("Tensor", "sinh", "See `std.tensor.sinh`."),
    ("Tensor", "cosh", "See `std.tensor.cosh`."),
    ("Tensor", "tanh", "See `std.tensor.tanh`."),
    ("Tensor", "cbrt", "See `std.tensor.cbrt`."),
    ("Tensor", "sign", "See `std.tensor.sign`."),
    ("Tensor", "softmax", "See `std.tensor.softmax`."),
    ("Tensor", "sum", "See `std.tensor.sum`."),
    ("Tensor", "mean", "See `std.tensor.mean`."),
    ("Tensor", "argmax", "See `std.tensor.argmax`."),
    ("Tensor", "dot", "See `std.tensor.dot`."),
    ("Tensor", "matmul", "See `std.tensor.matmul`."),
    ("Tensor", "transpose", "See `std.tensor.transpose`."),
    ("Tensor", "reshape", "See `std.tensor.reshape`."),
    ("Tensor", "to_vec", "See `std.tensor.to_vec`."),
];

/// The built-in method tables, by the name the reference uses for the type.
pub fn method_tables() -> [(&'static str, &'static [stdlib::BuiltinMethod]); 8] {
    use crate::ty::{Dim, Prim, Ty};
    let t = |ty: &Ty| stdlib::builtin_methods(ty);
    let unknown = || Box::new(Ty::Unknown);
    [
        ("Text", t(&Ty::Prim(Prim::Str))),
        ("List", t(&Ty::Vec(unknown()))),
        ("Option", t(&Ty::Option(unknown()))),
        ("Result", t(&Ty::Result(unknown(), unknown()))),
        ("Map", t(&Ty::Map(unknown(), unknown()))),
        ("Set", t(&Ty::Set(unknown()))),
        ("Table", t(&Ty::Table(String::new()))),
        (
            "Tensor",
            t(&Ty::Tensor {
                elem: unknown(),
                shape: vec![Dim::Lit(1)],
            }),
        ),
    ]
}

fn dotted(path: &str) -> String {
    path.replace("::", ".")
}

/// The module of a function path: `std::text::trim` is `text`. `std::collect` has no module and is
/// listed with the iterators.
fn module_of(path: &str) -> &str {
    let mut parts = path.split("::").skip(1);
    let first = parts.next().unwrap_or("");
    if parts.next().is_none() {
        "iter"
    } else {
        first
    }
}

/// A piece of the reference page: Markdown that is the same in every language (the names, the signatures, the
/// layout), or a text that a translation can replace, with the key the translation is filed under.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Segment {
    Fixed(String),
    Text { key: String, en: String },
}

/// FNV-1a 64 of a text, in hex: a translation records the hash of the English text it translates, so a changed
/// English text shows which translations are out of date.
pub fn text_hash(text: &str) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in text.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

struct Page(Vec<Segment>);

impl Page {
    fn fixed(&mut self, s: impl Into<String>) {
        let s = s.into();
        if let Some(Segment::Fixed(last)) = self.0.last_mut() {
            last.push_str(&s);
        } else {
            self.0.push(Segment::Fixed(s));
        }
    }

    fn text(&mut self, key: impl Into<String>, en: &str) {
        self.0.push(Segment::Text {
            key: key.into(),
            en: en.to_string(),
        });
    }

    fn function(&mut self, d: &FunctionDoc) {
        self.fixed(format!(
            "#### `{}`\n\n```text\n{}\n```\n\n",
            dotted(d.path),
            d.signature
        ));
        self.text(format!("fn.{}", d.path), d.summary);
        self.fixed("\n\n");
    }

    fn table_head(&mut self) {
        self.fixed("| ");
        self.text("label.method", "Method");
        self.fixed(" | ");
        self.text("label.what", "What it does");
        self.fixed(" |\n|---|---|\n");
    }
}

/// The reference as segments, in order. Joined, they are [`reference_markdown`]; the site joins them with the texts of
/// a translation (`docs/reference/std.json` in the repository of the language) where it has them.
pub fn reference_segments() -> Vec<Segment> {
    let mut p = Page(Vec::new());
    p.fixed("# ");
    p.text("page.title", "Standard library");
    p.fixed("\n\n");
    p.text(
        "page.intro",
        "Every function and method that the language provides, with its type and what it does. \
Functions are called by their path (`std.text.trim(s)`), or after an `import`, by the name. Many also work \
as methods (`s.trim()`) or in a pipeline (`s |> std.text.trim()`). \
A parameter written `Table[Row]`, `Tensor` or `T` stands for any type of that kind.",
    );
    p.fixed("\n\n");
    p.text(
        "page.generated",
        "This page is written by `reference_markdown` in `compiler/semantic/src/stdlib_docs.rs` and checked by a \
test: a function without an entry there, or a page that is out of date, fails the build.",
    );
    p.fixed("\n\n## ");
    p.text("heading.functions", "Functions");
    p.fixed("\n\n");
    for (module, intro) in MODULES {
        let docs: Vec<&FunctionDoc> = FUNCTIONS
            .iter()
            .filter(|d| module_of(d.path) == *module)
            .collect();
        if docs.is_empty() {
            continue;
        }
        p.fixed(format!("### `{module}`\n\n"));
        p.text(format!("module.{module}"), intro);
        p.fixed("\n\n");
        for d in docs {
            p.function(d);
        }
    }
    let rest: Vec<&FunctionDoc> = FUNCTIONS
        .iter()
        .filter(|d| !MODULES.iter().any(|(m, _)| module_of(d.path) == *m))
        .collect();
    if !rest.is_empty() {
        p.fixed("### ");
        p.text("heading.other", "Other");
        p.fixed("\n\n");
        for d in rest {
            p.function(d);
        }
    }

    p.fixed("## ");
    p.text("heading.types", "Types");
    p.fixed("\n\n");
    for (path, summary) in TYPES {
        p.fixed(format!("### `{}`\n\n", dotted(path)));
        p.text(format!("type.{path}"), summary);
        p.fixed("\n\n");
        let mut any = false;
        for (ty, name, sig, text) in STD_TYPE_METHODS {
            if path.rsplit("::").next() == Some(*ty) {
                if !any {
                    p.table_head();
                    any = true;
                }
                p.fixed(format!("| `{name}{sig}` | "));
                p.text(format!("method.{ty}.{name}"), text);
                p.fixed(" |\n");
            }
        }
        if any {
            p.fixed("\n");
        }
    }

    p.fixed("## ");
    p.text("heading.methods", "Methods");
    p.fixed("\n\n");
    p.text(
        "methods.intro",
        "The methods the language gives to its own types. `T`, `U`, `E` stand for any type.",
    );
    p.fixed("\n\n");
    for (ty, table) in method_tables() {
        p.fixed(format!("### `{ty}`\n\n"));
        p.table_head();
        for (name, sig) in table {
            let text = METHODS
                .iter()
                .find(|(t, n, _)| t == &ty && n == name)
                .map_or("", |(_, _, s)| *s);
            p.fixed(format!("| `{name}{sig}` | "));
            p.text(format!("builtin.{ty}.{name}"), text);
            p.fixed(" |\n");
        }
        p.fixed("\n");
    }
    p.fixed(
        "## Light-syntax inference (RFC 0056)\n\nWhen a parameter annotation is left out, its type is inferred from its default expression and from its uses at call sites across the whole module (defaults first, then a deterministic fixed point in source order). Integer literals in an inferred context default to `Int`, while explicit `i32` annotations keep the existing literal default. An omitted `->` is inferred from the body's tail or `return` expressions, including `main`. A constructor `Name(field: expr, ...)` with no declared `type Name` synthesises a structural record named `Name`, whose fields unify with `.field` accesses in callers. See RFC 0056 for the named diagnostics (`E-INFER-PARAM`, `E-INFER-RETURN`, `E-INFER-AMBIGUOUS`, `E-INFER-DEFAULT`, `E-PARQUET-PATH`, `E-PARQUET-TYPE`, `E-SQL-SCHEMA`, `E-RECORD-FIELDS`, `E-RECORD-CONFLICT`, `E-RECORD-FIELD`).\n\nOne canonical helper is consumed by the native vector kernels rather than by a Telvax call site and is seeded from the kernel contract when its parameters remain open: `fn dot(a: List[Float], b: List[Float]) -> Float` (the `a[i] * b[i]` accumulation body). No other uncalled function receives an implicit type.\n",
    );
    p.0
}

/// The whole reference, as Markdown.
pub fn reference_markdown() -> String {
    reference_segments()
        .into_iter()
        .map(|s| match s {
            Segment::Fixed(t) => t,
            Segment::Text { en, .. } => en,
        })
        .collect()
}

fn json_string(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// The segments as JSON, one per line: `{"md": ...}` for a fixed piece, `{"key", "en", "hash"}` for a text. The site
/// reads it (`docs/reference/std.segments.json`) to write the page of a language.
pub fn reference_segments_json() -> String {
    let lines: Vec<String> = reference_segments()
        .iter()
        .map(|s| match s {
            Segment::Fixed(t) => format!("{{\"md\": {}}}", json_string(t)),
            Segment::Text { key, en } => format!(
                "{{\"key\": {}, \"en\": {}, \"hash\": \"{}\"}}",
                json_string(key),
                json_string(en),
                text_hash(en)
            ),
        })
        .collect();
    format!("[\n{}\n]\n", lines.join(",\n"))
}
