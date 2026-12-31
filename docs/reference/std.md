# Standard library

Every function and method that the language provides, with its type and what it does. Functions are called by their path (`std.text.trim(s)`), or after an `import`, by the name. Many also work as methods (`s.trim()`) or in a pipeline (`s |> std.text.trim()`). A parameter written `Table[Row]`, `Tensor` or `T` stands for any type of that kind.

This page is written by `reference_markdown` in `compiler/semantic/src/stdlib_docs.rs` and checked by a test: a function without an entry there, or a page that is out of date, fails the build.

## Functions

### `text`

Functions on `Text`. The same operations exist as methods (`s.trim()`).

#### `std.text.clean_whitespace`

```text
std.text.clean_whitespace(text: Text) -> Text
```

Replaces every run of whitespace (spaces, tabs, new lines) with one space and removes it at both ends.

#### `std.text.trim`

```text
std.text.trim(text: Text) -> Text
```

Removes whitespace at both ends.

#### `std.text.lowercase`

```text
std.text.lowercase(text: Text) -> Text
```

The text in lower case.

#### `std.text.uppercase`

```text
std.text.uppercase(text: Text) -> Text
```

The text in upper case.

#### `std.text.truncate`

```text
std.text.truncate(text: Text, n: Int) -> Text
```

The first `n` characters. A shorter text is returned whole.

#### `std.text.normalize`

```text
std.text.normalize(text: Text, form: Text) -> Text
```

Writes the text in a Unicode normalization form: `"NFC"`, `"NFD"`, `"NFKC"` or `"NFKD"`. Any other `form` is an error. `"NFKD"` splits an accented letter into the letter and a combining mark.

#### `std.text.strip_accents`

```text
std.text.strip_accents(text: Text) -> Text
```

The text without accents and other combining marks: `"ação"` becomes `"acao"`.

#### `std.text.remove_chars`

```text
std.text.remove_chars(text: Text, chars: Text) -> Text
```

The text without every character that appears in `chars`.

#### `std.text.matches`

```text
std.text.matches(text: Text, pattern: Text) -> Bool
```

Whether the pattern (a regular expression) matches anywhere in the text. An invalid pattern is an error.

#### `std.text.find`

```text
std.text.find(text: Text, pattern: Text) -> Text?
```

The first part of the text that the pattern matches, or `None`.

#### `std.text.find_all`

```text
std.text.find_all(text: Text, pattern: Text) -> List[Text]
```

Every part of the text that the pattern matches, left to right, without overlaps.

#### `std.text.replace_all`

```text
std.text.replace_all(text: Text, pattern: Text, with: Text) -> Text
```

The text with every match replaced by `with`, where `$1` is the first group and `${name}` a named group.

#### `std.text.split`

```text
std.text.split(text: Text, sep: Text) -> List[Text]
```

Cuts the text at every `sep`. An empty `sep` is an error.

#### `std.text.to_text`

```text
std.text.to_text(value) -> Text
```

Any value as text, the way `print` shows it.

#### `std.text.format`

```text
std.text.format(value, spec: Text) -> Text
```

Formats a value with a format spec, the part after `:` in an f-string: `.2f`, `>8`, `05d`, `+.1e`, `,`.

#### `std.text.join`

```text
std.text.join(items: List[T], sep: Text) -> Text
```

Shows every item as text and joins them with `sep`.

#### `std.text.slice`

```text
std.text.slice(text: Text, start: Int, end: Int) -> Text
```

The characters from `start` up to, not including, `end`. A negative index counts from the end; an index past the end stops at the end; `start` after `end` gives an empty text.

#### `std.text.repeat`

```text
std.text.repeat(text: Text, n: Int) -> Text
```

The text `n` times. A negative `n` is an error.

#### `std.text.unescape_html`

```text
std.text.unescape_html(text: Text) -> Text
```

Decodes HTML entities (`&amp;`, `&lt;`, `&quot;`, numeric decimal/hex and common Latin-1 names), as `html.unescape` does for social-media comments.

#### `std.text.remove_emoji`

```text
std.text.remove_emoji(text: Text) -> Text
```

Removes emoji codepoints and their variation selectors, ZWJ, skin-tone and keycap extensions from the text.

#### `std.text.to_int`

```text
std.text.to_int(text: Text) -> Int?
```

Parses the trimmed text as a 64-bit integer, returning `None` when it is not a number.

#### `std.text.to_float`

```text
std.text.to_float(text: Text) -> Float?
```

Parses the trimmed text as a floating-point number, returning `None` when it is not a number.

### `string`

Deprecated: its functions are in `std.text` (`std.text.join`, `slice`, `repeat`). Edition 2027-preview removes it, and `telvax migrate` rewrites a program.

#### `std.string.join`

```text
std.string.join(items: List[T], sep: Text) -> Text
```

Deprecated: write `std.text.join`, the same function. Edition 2027-preview removes `std.string`, and `telvax migrate` rewrites it.

#### `std.string.slice`

```text
std.string.slice(text: Text, start: Int, end: Int) -> Text
```

Deprecated: write `std.text.slice`, the same function. Edition 2027-preview removes `std.string`.

#### `std.string.repeat`

```text
std.string.repeat(text: Text, n: Int) -> Text
```

Deprecated: write `std.text.repeat`, the same function. Edition 2027-preview removes `std.string`.

### `math`

Numbers. An `Int` argument gives an `Int` where that makes sense; a `Float` anywhere gives a `Float`.

#### `std.math.pow`

```text
std.math.pow(base, exp)
```

`base` to the power `exp`. Two integers give an `Int` (an overflow or a negative exponent is an error: write `2.0 ** -1`); otherwise a `Float`.

#### `std.math.floor_div`

```text
std.math.floor_div(a, b)
```

Division rounded down, so `floor_div(-7, 2)` is `-4`. Division by zero is an error.

#### `std.math.min`

```text
std.math.min(a, b)
```

The smaller of two numbers, or of two `Text` values (compared character by character).

#### `std.math.max`

```text
std.math.max(a, b)
```

The larger of two numbers, or of two `Text` values (compared character by character).

#### `std.math.abs`

```text
std.math.abs(x)
```

The absolute value. The smallest `Int` has none, which is an error.

#### `std.math.sqrt`

```text
std.math.sqrt(x) -> Float
```

The square root.

#### `std.math.ln`

```text
std.math.ln(x) -> Float
```

The natural logarithm. It follows IEEE 754: `ln(0)` is `-inf` and the logarithm of a negative number is `NaN`; neither is an error.

#### `std.math.log2`

```text
std.math.log2(x) -> Float
```

The base 2 logarithm. `log2(0)` is `-inf` and a negative number gives `NaN`, as for `ln`.

#### `std.math.log10`

```text
std.math.log10(x) -> Float
```

The base 10 logarithm. `log10(0)` is `-inf` and a negative number gives `NaN`, as for `ln`.

#### `std.math.exp`

```text
std.math.exp(x) -> Float
```

`e` raised to `x`. It is `inf` when the result does not fit in a `Float`, not an error.

#### `std.math.sin`

```text
std.math.sin(x) -> Float
```

The sine of an angle in radians.

#### `std.math.cos`

```text
std.math.cos(x) -> Float
```

The cosine of an angle in radians.

#### `std.math.tan`

```text
std.math.tan(x) -> Float
```

The tangent of an angle in radians.

#### `std.math.atan2`

```text
std.math.atan2(y, x) -> Float
```

The angle in radians, from `-pi` to `pi`, of the point `(x, y)`: the arc tangent of `y / x` in the right quadrant. `atan2(0.0, 0.0)` is `0.0`.

#### `std.math.asin`

```text
std.math.asin(x) -> Float
```

The arc sine, in radians from `-pi / 2` to `pi / 2`. Outside `[-1, 1]` it is `NaN`.

#### `std.math.acos`

```text
std.math.acos(x) -> Float
```

The arc cosine, in radians from `0` to `pi`. Outside `[-1, 1]` it is `NaN`.

#### `std.math.atan`

```text
std.math.atan(x) -> Float
```

The arc tangent, in radians from `-pi / 2` to `pi / 2`.

#### `std.math.sinh`

```text
std.math.sinh(x) -> Float
```

The hyperbolic sine.

#### `std.math.cosh`

```text
std.math.cosh(x) -> Float
```

The hyperbolic cosine.

#### `std.math.tanh`

```text
std.math.tanh(x) -> Float
```

The hyperbolic tangent.

#### `std.math.cbrt`

```text
std.math.cbrt(x) -> Float
```

The cube root. It is negative for a negative `x`, unlike `x ** (1.0 / 3.0)`.

#### `std.math.hypot`

```text
std.math.hypot(x, y) -> Float
```

The length of the hypotenuse `sqrt(x*x + y*y)`, without overflowing on large values.

#### `std.math.clamp`

```text
std.math.clamp(x, lo, hi)
```

`x` restricted to `[lo, hi]`: `lo` when it is below, `hi` when it is above, otherwise `x`. Three `Int`s give an `Int` and a `Float` anywhere gives a `Float`. `lo` above `hi` is an error; a `NaN` value stays `NaN`.

#### `std.math.sign`

```text
std.math.sign(x)
```

`-1`, `0` or `1` for an `Int`; `-1.0`, `0.0` or `1.0` for a `Float`. A `NaN` value stays `NaN`.

#### `std.math.gcd`

```text
std.math.gcd(a: Int, b: Int) -> Int
```

The greatest common divisor, never negative; `gcd(0, 0)` is `0`. The magnitude of `i64::MIN` does not fit in an `Int` and is an error.

#### `std.math.lcm`

```text
std.math.lcm(a: Int, b: Int) -> Int
```

The least common multiple, never negative. An overflow is an error.

#### `std.math.factorial`

```text
std.math.factorial(n: Int) -> Int
```

`n!` for a whole number that is not negative. An overflow is an error; `factorial(20)` is the largest value that fits in an `Int`.

#### `std.math.binom`

```text
std.math.binom(n: Int, k: Int) -> Int
```

The binomial coefficient, the number of ways to choose `k` items from `n`. It is `0` when `k > n`; negative arguments and an overflow are errors.

#### `std.math.is_nan`

```text
std.math.is_nan(x) -> Bool
```

Whether `x` is `NaN`, the result of an undefined float operation.

#### `std.math.is_inf`

```text
std.math.is_inf(x) -> Bool
```

Whether `x` is positive or negative infinity. `NaN` is not infinity.

#### `std.math.pi`

```text
std.math.pi() -> Float
```

The number pi, the ratio of a circle to its diameter (`3.141592653589793`).

#### `std.math.e`

```text
std.math.e() -> Float
```

Euler's number, the base of the natural logarithm (`2.718281828459045`).

#### `std.math.tau`

```text
std.math.tau() -> Float
```

The number tau, one full turn in radians (`6.283185307179586`), twice `pi`.

#### `std.math.inf`

```text
std.math.inf() -> Float
```

Positive infinity, for example the result of `1.0 / 0.0`.

#### `std.math.nan`

```text
std.math.nan() -> Float
```

`NaN`, the result of an undefined float operation such as `0.0 / 0.0`.

#### `std.math.ln_gamma`

```text
std.math.ln_gamma(x) -> Float
```

The natural logarithm of the absolute value of the gamma function, so `ln_gamma(5)` is `ln(24)`. It does not overflow for large `x`, as `ln(gamma(x))` would. At `0` and the negative whole numbers, where the gamma function has a pole, it is `inf`. Accurate to about 1e-13.

#### `std.math.digamma`

```text
std.math.digamma(x) -> Float
```

The digamma function, the derivative of `ln_gamma`: `digamma(1)` is minus the Euler-Mascheroni constant. At `0` and the negative whole numbers it is `NaN`. Accurate to about 1e-13.

#### `std.math.floor`

```text
std.math.floor(x) -> Float
```

The largest whole number not above `x`, as a `Float`.

#### `std.math.ceil`

```text
std.math.ceil(x) -> Float
```

The smallest whole number not below `x`, as a `Float`.

#### `std.math.round`

```text
std.math.round(x) -> Float
```

The nearest whole number, as a `Float`. Halves round away from zero.

#### `std.math.round_to`

```text
std.math.round_to(x: Float, decimals: Int) -> Float
```

Rounds `x` to `decimals` decimal places with ties to even (NumPy's `np.round`), keeping `-0.0` and non-finite values. Use it before `std.bytes.from_floats` when hashing predictions rounded to 9 decimals.

#### `std.math.to_float`

```text
std.math.to_float(x) -> Float
```

A number as a `Float`.

#### `std.math.to_int`

```text
std.math.to_int(x) -> Int
```

A number as an `Int`, dropping the fraction (toward zero). `NaN` and infinity are errors.

#### `std.math.checked_add`

```text
std.math.checked_add(a: Int, b: Int) -> Int?
std.math.wrapping_add(a: Int, b: Int) -> Int
std.math.saturating_add(a: Int, b: Int) -> Int
```

Addition that reports the result in an option, wraps around the integer's size, or saturates at its largest and smallest values. The same three forms exist for `sub`, `mul`, `div` and `rem` (`checked_sub` / `wrapping_sub` / `saturating_sub`, and so on). `div` and `rem` by zero are `None` when checked and an error otherwise. A `None` means the exact result did not fit in the type; an ordinary `+` is still an error on overflow.

#### `std.math.checked_sub`

```text
std.math.checked_sub(a: Int, b: Int) -> Int?
```

The difference in an option, `None` when it does not fit.

#### `std.math.checked_mul`

```text
std.math.checked_mul(a: Int, b: Int) -> Int?
```

The product in an option, `None` when it does not fit.

#### `std.math.checked_div`

```text
std.math.checked_div(a: Int, b: Int) -> Int?
```

The quotient in an option; a zero divisor gives `None`.

#### `std.math.checked_rem`

```text
std.math.checked_rem(a: Int, b: Int) -> Int?
```

The remainder in an option; a zero divisor gives `None`.

#### `std.math.wrapping_add`

```text
std.math.wrapping_add(a: Int, b: Int) -> Int
```

Addition that wraps around the integer's size.

#### `std.math.wrapping_sub`

```text
std.math.wrapping_sub(a: Int, b: Int) -> Int
```

Subtraction that wraps around the integer's size.

#### `std.math.wrapping_mul`

```text
std.math.wrapping_mul(a: Int, b: Int) -> Int
```

Multiplication that wraps around the integer's size.

#### `std.math.wrapping_div`

```text
std.math.wrapping_div(a: Int, b: Int) -> Int
```

Division by a non-zero number; a zero divisor is an error.

#### `std.math.wrapping_rem`

```text
std.math.wrapping_rem(a: Int, b: Int) -> Int
```

The remainder of division by a non-zero number; a zero divisor is an error.

#### `std.math.saturating_add`

```text
std.math.saturating_add(a: Int, b: Int) -> Int
```

Addition that stops at the largest or smallest value of the integer.

#### `std.math.saturating_sub`

```text
std.math.saturating_sub(a: Int, b: Int) -> Int
```

Subtraction that stops at the largest or smallest value of the integer.

#### `std.math.saturating_mul`

```text
std.math.saturating_mul(a: Int, b: Int) -> Int
```

Multiplication that stops at the largest or smallest value of the integer.

### `iter`

Lists: `map`, `filter`, `fold` and the rest. Every function here is also a method of `List` (`xs.map(f)`).

#### `std.iter.map`

```text
std.iter.map(items: List[T], f: (T) -> U) -> List[U]
```

A list of `f` applied to every item.

#### `std.iter.filter`

```text
std.iter.filter(items: List[T], keep: (T) -> Bool) -> List[T]
```

The items for which `keep` is true, in order.

#### `std.iter.any`

```text
std.iter.any(items: List[T], f: (T) -> Bool) -> Bool
```

Whether `f` is true for at least one item.

#### `std.iter.all`

```text
std.iter.all(items: List[T], f: (T) -> Bool) -> Bool
```

Whether `f` is true for every item.

#### `std.iter.find`

```text
std.iter.find(items: List[T], f: (T) -> Bool) -> T?
```

The first item for which `f` is true, or `None`.

#### `std.iter.for_each`

```text
std.iter.for_each(items: List[T], f: (T) -> ())
```

Calls `f` on every item, in order.

#### `std.iter.fold`

```text
std.iter.fold(items: List[T], init: A, f: (A, T) -> A) -> A
```

Starts with `init` and replaces it with `f(acc, item)` for every item.

#### `std.iter.enumerate`

```text
std.iter.enumerate(items: List[T]) -> List[(Int, T)]
```

Pairs every item with its position, counting from 0.

#### `std.iter.zip`

```text
std.iter.zip(a: List[T], b: List[U]) -> List[(T, U)]
```

Pairs the items of two lists. It stops at the end of the shorter one.

#### `std.iter.sum`

```text
std.iter.sum(items: List[N]) -> N
```

The sum of a list of numbers: 0 for an empty list, a `Float` if any item is one. Float sums use the deterministic pairwise f64 accumulation contract of RFC 0050 (#635): contiguous blocks of 128 summed left-to-right, then pairwise-combined block totals. An `Int` overflow is an error.

#### `std.iter.min`

```text
std.iter.min(items: List[T]) -> T?
```

The smallest number or text, or `None` for an empty list.

#### `std.iter.max`

```text
std.iter.max(items: List[T]) -> T?
```

The largest number or text, or `None` for an empty list.

#### `std.iter.skip`

```text
std.iter.skip(items: List[T], n: Int) -> List[T]
```

The list without its first `n` items.

#### `std.iter.take`

```text
std.iter.take(items: List[T], n: Int) -> List[T]
```

At most the first `n` items.

#### `std.iter.count`

```text
std.iter.count(items: List[T]) -> u64
std.iter.count(items: List[T], f: (T) -> Bool) -> u64
```

The number of items, or with `f` how many of them make `f` true (the method `xs.count(f)`).

#### `std.iter.insert`

```text
std.iter.insert(items: List[T], i: Int, x: T)
```

Puts `x` at position `i`, moving the items after it. An index past the end or a negative one is an error. `xs.insert(0, x)`.

#### `std.iter.remove`

```text
std.iter.remove(items: List[T], i: Int) -> T?
```

Removes the item at `i` and gives it, or `None` when `i` is out of bounds.

#### `std.iter.append`

```text
std.iter.append(items: List[T], other: List[T])
```

Adds every item of `other` to the end of `items`. `push_all` is the same function; `extend` is a keyword in Telvax and cannot be a method name. `xs.append(ys)`.

#### `std.iter.push_all`

```text
std.iter.push_all(items: List[T], other: List[T])
```

The same as `std.iter.append`.

#### `std.iter.compact`

```text
std.iter.compact(xs: List[T?]) -> List[T]
```

The `Some` values of a list of optional values, in order, unwrapped. Use it on a nullable column of a table read from CSV or Parquet before calling numeric methods such as `mean`.

#### `std.iter.unique`

```text
std.iter.unique(items: List[T]) -> List[T]
```

The items with duplicates removed, keeping the first occurrence of each.

#### `std.iter.flat_map`

```text
std.iter.flat_map(items: List[T], f: (T) -> List[U]) -> List[U]
```

Applies `f` to every item and joins the lists it gives, in order.

#### `std.iter.group_by`

```text
std.iter.group_by(items: List[T], f: (T) -> K) -> Map[K, List[T]]
```

Groups the items by `f(item)`: each key maps to the items that produced it, in order. A key is a `Text`, an integer, a `Bool`, an enum, a tuple or a struct whose fields are themselves keys; a `Float` is not a key.

#### `std.iter.sort_by`

```text
std.iter.sort_by(items: List[T], before: (T, T) -> Bool)
```

Sorts in place; `before(a, b)` is true when `a` comes before `b`. The sort is stable, and ties keep the original order. Simple comparisons (field paths compared with `<`, `<=`, `>`, `>=`) run through a native Rust comparator with keys extracted once per item; other predicates fall back to the interpreted comparator.

#### `std.iter.sort_by_key`

```text
std.iter.sort_by_key(items: List[T], f: (T) -> K)
```

Sorts in place by `f(item)`, with the natural order of numbers (including `Float`), text, booleans and enum variants; nullable keys sort last. Floats use `-0.0 == 0.0` with NaN last. The sort is stable, with ties broken by input index, and simple key functions (field access, arithmetic, `int`) are evaluated natively without an interpreter callback per item.

#### `std.iter.index_of`

```text
std.iter.index_of(items: List[T], x: T) -> u64?
```

The position of the first item equal to `x`, or `None`.

#### `std.iter.chunks`

```text
std.iter.chunks(items: List[T], n: Int) -> List[List[T]]
```

Splits the list into lists of at most `n` items; the last one can be shorter. A size of 0 is an error.

#### `std.iter.windows`

```text
std.iter.windows(items: List[T], n: Int) -> List[List[T]]
```

Every run of `n` consecutive items, overlapping. A shorter list gives no windows; a size of 0 is an error.

#### `std.iter.min_by`

```text
std.iter.min_by(items: List[T], f: (T) -> K) -> T?
```

The item with the smallest `f(item)`, or `None` for an empty list. Ties keep the first item.

#### `std.iter.max_by`

```text
std.iter.max_by(items: List[T], f: (T) -> K) -> T?
```

The item with the largest `f(item)`, or `None` for an empty list. Ties keep the first item.

#### `std.iter.slice`

```text
std.iter.slice(items: List[T], start: Int, end: Int) -> List[T]
```

The items from `start` up to, not including, `end`, with the index rules of `std.text.slice`.

#### `std.iter.concat`

```text
std.iter.concat(a: List[T], b: List[T]) -> List[T]
```

A new list with the items of `a` and then those of `b`.

#### `std.iter.range`

```text
std.iter.range(end: Int) -> List[Int]
std.iter.range(start: Int, end: Int) -> List[Int]
```

The integers from `start` (0 if omitted) up to, not including, `end`.

#### `std.iter.len`

```text
std.iter.len(value: T) -> u64
```

The number of items of a `List`, `Map`, `Set`, `Tuple`, `Text`, `Table` or `Tensor`; `len(x)` needs no prefix. Text length is bytes, as in `Text.len`.

#### `std.collect`

```text
std.collect(items: List[T]) -> List[T]
```

Returns the list it is given.

### `map`

Building a `Map[K, V]`. The methods of a map (`insert`, `get`, ...) are listed under Methods.

#### `std.map.new`

```text
std.map.new() -> Map[K, V]
```

An empty map. The key and value types come from the annotation: `let m: Map[Text, Int] = {}`.

#### `std.map.from_entries`

```text
std.map.from_entries(entries: List[(K, V)]) -> Map[K, V]
```

A map from `(key, value)` pairs. A key is a `Text`, an integer, a `Bool`, an enum, a tuple or a struct whose fields are themselves keys; a `Float` is not a key. Two equal keys compare by value, so `(1, 2)` is a key for a grid. A later pair replaces an earlier one with the same key.

#### `std.map.get_or`

```text
std.map.get_or(m: Map[K, V], key: K, default: V) -> V
```

The value at `key`, or `default` when it is absent. `m.get_or("a", 0)`.

#### `std.map.update`

```text
std.map.update(m: Map[K, V], key: K, f: (V?) -> V?)
```

Calls `f` with the current value in an option. A `Some(v)` replaces it; a `None` removes the key. This counts words without a separate `get` and `insert`: `m.update(word, |v| Some(v.unwrap_or(0) + 1))`.

### `option`

Function forms of the methods of `T?`. `o.map(f)` and `std.option.map(o, f)` are the same call.

#### `std.option.map`

```text
std.option.map(o: T?, f: (T) -> U) -> U?
```

Function form of the `Option` method `map`.

#### `std.option.and_then`

```text
std.option.and_then(o: T?, f: (T) -> U?) -> U?
```

Function form of the `Option` method `and_then`.

#### `std.option.filter`

```text
std.option.filter(o: T?, keep: (T) -> Bool) -> T?
```

Function form of the `Option` method `filter`.

#### `std.option.ok_or`

```text
std.option.ok_or(o: T?, error: E) -> Result[T, E]
```

Function form of the `Option` method `ok_or`.

#### `std.option.unwrap_or_else`

```text
std.option.unwrap_or_else(o: T?, f: () -> T) -> T
```

Function form of the `Option` method `unwrap_or_else`.

#### `std.option.expect`

```text
std.option.expect(o: T?, message: Text) -> T
```

Function form of the `Option` method `expect`.

### `result`

Function forms of the methods of `Result[T, E]`. `r.map(f)` and `std.result.map(r, f)` are the same call.

#### `std.result.is_ok`

```text
std.result.is_ok(r: Result[T, E]) -> Bool
```

Function form of the `Result` method `is_ok`.

#### `std.result.is_err`

```text
std.result.is_err(r: Result[T, E]) -> Bool
```

Function form of the `Result` method `is_err`.

#### `std.result.unwrap`

```text
std.result.unwrap(r: Result[T, E]) -> T
```

Function form of the `Result` method `unwrap`.

#### `std.result.expect`

```text
std.result.expect(r: Result[T, E], message: Text) -> T
```

Function form of the `Result` method `expect`.

#### `std.result.unwrap_or`

```text
std.result.unwrap_or(r: Result[T, E], default: T) -> T
```

Function form of the `Result` method `unwrap_or`.

#### `std.result.unwrap_or_else`

```text
std.result.unwrap_or_else(r: Result[T, E], f: (E) -> T) -> T
```

Function form of the `Result` method `unwrap_or_else`.

#### `std.result.map`

```text
std.result.map(r: Result[T, E], f: (T) -> U) -> Result[U, E]
```

Function form of the `Result` method `map`.

#### `std.result.map_err`

```text
std.result.map_err(r: Result[T, E], f: (E) -> F) -> Result[T, F]
```

Function form of the `Result` method `map_err`.

#### `std.result.and_then`

```text
std.result.and_then(r: Result[T, E], f: (T) -> Result[U, E]) -> Result[U, E]
```

Function form of the `Result` method `and_then`.

#### `std.result.ok`

```text
std.result.ok(r: Result[T, E]) -> T?
```

Function form of the `Result` method `ok`.

#### `std.result.err`

```text
std.result.err(r: Result[T, E]) -> E?
```

Function form of the `Result` method `err`.

### `tensor`

Tensors. Shapes are checked before the program runs. Every function here is also a method (`a.matmul(b)`).

#### `std.tensor.zeros`

```text
std.tensor.zeros() -> Tensor[T, dims]
```

A tensor of zeros. The element type and shape come from the annotation: `let t: Tensor[f32, 2, 3] = std.tensor.zeros()`.

#### `std.tensor.from_vec`

```text
std.tensor.from_vec(values: List[T]) -> Tensor[T, dims]
```

A tensor with the values of a list. The shape comes from the annotation, and the number of values must fit it.

#### `std.tensor.from_rows`

```text
std.tensor.from_rows(rows: List[List[T]]) -> Tensor[T, R, C]
```

A matrix with one row per list, when its size is only known as the program runs (`from_vec` takes the size from the annotation). Every row must have the same length. The elements are numbers: `Float` rows give `Tensor[Float, R, C]`, and an annotation `Tensor[f32, R, C]` makes them `f32`.

#### `std.tensor.stack`

```text
std.tensor.stack(tensors: List[Tensor[f32, ..]]) -> Tensor[f32, N, ..]
```

One batch from tensors of the same shape: the new first dimension is their number, in list order. The f32 buffers are joined once and kept contiguous, for a model that takes several images in one call (`OnnxModel.run_batch`).

#### `std.tensor.reshape`

```text
std.tensor.reshape(t: Tensor) -> Tensor[T, dims]
```

The same elements in another shape, written in the annotation. The number of elements must not change; a mismatch that can be seen before running is a compile error.

#### `std.tensor.to_vec`

```text
std.tensor.to_vec(t: Tensor[T, dims]) -> List[T]
```

The elements, row by row, as a list.

#### `std.tensor.to_f16`

```text
std.tensor.to_f16(t: Tensor) -> Tensor[f16, dims]
```

Converts a float tensor to packed IEEE 754 binary16 storage, rounding to nearest, ties to even (RFC 0048). Overflow gives infinity, underflow gives subnormals or signed zero. No language-level f16 scalar exists.

#### `std.tensor.to_bf16`

```text
std.tensor.to_bf16(t: Tensor) -> Tensor[bf16, dims]
```

Converts a float tensor to packed bfloat16 storage, rounding to nearest, ties to even (RFC 0048). Half-precision arithmetic converts to f32 and rounds once on storage.

#### `std.tensor.to_f32`

```text
std.tensor.to_f32(t: Tensor) -> Tensor[f32, dims]
```

Widens a float tensor to `f32` with the same shape. f16 and bf16 to f32 is exact (RFC 0048).

#### `std.tensor.to_f64`

```text
std.tensor.to_f64(t: Tensor) -> Tensor[Float, dims]
```

Widens a float tensor to `f64` with the same shape. f16 and bf16 to f64 is exact (RFC 0048).

#### `std.tensor.to_device`

```text
std.tensor.to_device(t: Tensor[f32, ..]) -> Tensor[f32, ..]
```

Copies an f32 tensor to the GPU once and keeps it there. Later `std.tensor` calls with this result run their kernels on the device buffer; no operand or intermediate is copied back to the host. Needs a build with the `gpu` feature (#592).

#### `std.tensor.to_host`

```text
std.tensor.to_host(t: Tensor[f32, ..]) -> Tensor[f32, ..]
```

The one explicit device-to-host copy of a tensor made by `to_device`. Pass a device tensor to any other API (a model, a table, JSON) only after this call: there is no implicit copy.

#### `std.tensor.add`

```text
std.tensor.add(a: Tensor, b: Tensor) -> Tensor
```

Element-wise sum with NumPy-style right-aligned broadcasting and RFC 0048 dtype promotion (f16 + bf16 -> f32; half tensors accumulate in f32 and round once on storage).

#### `std.tensor.sub`

```text
std.tensor.sub(a: Tensor, b: Tensor) -> Tensor
```

Element-wise difference with broadcasting and RFC 0048 dtype promotion.

#### `std.tensor.mul`

```text
std.tensor.mul(a: Tensor, b: Tensor) -> Tensor
```

Element-wise product with broadcasting and RFC 0048 dtype promotion (not a matrix product: see `matmul`).

#### `std.tensor.div`

```text
std.tensor.div(a: Tensor, b: Tensor) -> Tensor
```

Element-wise quotient with broadcasting and RFC 0048 dtype promotion.

#### `std.tensor.scale`

```text
std.tensor.scale(t: Tensor, k: Float) -> Tensor
```

Every element times `k`.

#### `std.tensor.relu`

```text
std.tensor.relu(t: Tensor) -> Tensor
```

Replaces negative elements with 0.

#### `std.tensor.ln`

```text
std.tensor.ln(t: Tensor) -> Tensor
```

The natural logarithm of every element, in the same shape. An element of 0 gives `-inf` and a negative one gives `NaN`, as `std.math.ln` does.

#### `std.tensor.exp`

```text
std.tensor.exp(t: Tensor) -> Tensor
```

`e` raised to every element, in the same shape.

#### `std.tensor.sigmoid`

```text
std.tensor.sigmoid(t: Tensor) -> Tensor
```

Stable logistic sigmoid for every element: `1 / (1 + exp(-x))` when `x >= 0`, else `exp(x) / (1 + exp(x))` (RFC 0050).

#### `std.tensor.asin`

```text
std.tensor.asin(t: Tensor) -> Tensor
```

The arc sine of every element, in the same shape. Outside `[-1, 1]` an element is `NaN`, as `std.math.asin` gives.

#### `std.tensor.acos`

```text
std.tensor.acos(t: Tensor) -> Tensor
```

The arc cosine of every element, in the same shape.

#### `std.tensor.atan`

```text
std.tensor.atan(t: Tensor) -> Tensor
```

The arc tangent of every element, in the same shape.

#### `std.tensor.sinh`

```text
std.tensor.sinh(t: Tensor) -> Tensor
```

The hyperbolic sine of every element, in the same shape.

#### `std.tensor.cosh`

```text
std.tensor.cosh(t: Tensor) -> Tensor
```

The hyperbolic cosine of every element, in the same shape.

#### `std.tensor.tanh`

```text
std.tensor.tanh(t: Tensor) -> Tensor
```

The hyperbolic tangent of every element, in the same shape.

#### `std.tensor.cbrt`

```text
std.tensor.cbrt(t: Tensor) -> Tensor
```

The cube root of every element, in the same shape.

#### `std.tensor.sign`

```text
std.tensor.sign(t: Tensor) -> Tensor
```

`-1`, `0` or `1` for every element (`NaN` stays `NaN`), in the same shape.

#### `std.tensor.softmax`

```text
std.tensor.softmax(t: Tensor, axis: Int = -1, mask: Tensor[Bool, ..]? = None) -> Tensor
```

Turns every slice along `axis` (last axis by default) into probabilities that sum to 1, using the stable max-subtraction formula and the pairwise sum of RFC 0048. `true` in `mask` blocks a position (sets it to -inf); the mask broadcasts to `t`'s shape. A fully masked slice gives NaN.

#### `std.tensor.sum`

```text
std.tensor.sum(t: Tensor[T, dims]) -> T
std.tensor.sum(t: Tensor[T, dims], axis: Int?, keepdims: Bool = false) -> T | Tensor[T, dims]
```

The sum of all elements under the deterministic pairwise accumulation contract (RFC 0050, #635; RFC 0048): blocks of 128 in index order, pairwise-combined block totals, in f32 for f16/bf16/f32 and in f64 for f64. With an `Int` axis (positive or negative), reduces along that axis and keeps the reduced axis as size 1 when `keepdims` is true.

#### `std.tensor.mean`

```text
std.tensor.mean(t: Tensor[T, dims]) -> T
std.tensor.mean(t: Tensor[T, dims], axis: Int?, keepdims: Bool = false) -> T | Tensor[T, dims]
```

The mean of all elements, or along `axis`, using the deterministic pairwise sum of RFC 0050 (#635) in the RFC 0048 accumulator dtype.

#### `std.tensor.max`

```text
std.tensor.max(t: Tensor[T, dims]) -> T
std.tensor.max(t: Tensor[T, dims], axis: Int?, keepdims: Bool = false) -> T | Tensor[T, dims]
```

The largest element, or the largest along `axis` with `keepdims` support.

#### `std.tensor.argmax`

```text
std.tensor.argmax(t: Tensor) -> u64
std.tensor.argmax(t: Tensor, axis: Int?, keepdims: Bool = false) -> u64 | Tensor[i64, dims]
```

The flat position of the largest element when the tensor is read row by row (the first one wins a tie), or the argmax along `axis`, returned as an `i64` tensor when a tensor shape results.

#### `std.tensor.masked_fill`

```text
std.tensor.masked_fill(t: Tensor[d, dims], mask: Tensor[Bool, dims], value: Float) -> Tensor[d, dims]
```

Replaces elements where `mask` is `true` with `value`; the mask broadcasts to `t`'s shape and `value` is computed in the accumulator and rounded once to `d`.

#### `std.tensor.causal_mask`

```text
std.tensor.causal_mask(rows: Int, cols: Int, offset: Int = 0) -> Tensor[Bool, rows, cols]
```

A boolean mask that is `true` at `(i, j)` iff `j > i + offset` (lower triangle including the diagonal is allowed). `true` means blocked.

#### `std.tensor.silu`

```text
std.tensor.silu(t: Tensor) -> Tensor
```

Swish / SiLU activation: `x * sigmoid(x)` in the accumulator, rounded once to the element type.

#### `std.tensor.gelu`

```text
std.tensor.gelu(t: Tensor, approximate: Bool = true) -> Tensor
```

Gaussian error linear unit. With `approximate = true`: `0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))`; otherwise `0.5*x*(1 + erf(x/sqrt(2)))`.

#### `std.tensor.rms_norm`

```text
std.tensor.rms_norm(t: Tensor[d, dims], eps: Float, axis: Int = -1, weight: Tensor[d, dims]? = None) -> Tensor[d, dims]
```

Root-mean-square normalization over `axis`: `rms = sqrt(sum_acc(x^2, axis)/n + eps)` and `y = (x_acc / rms) * weight_acc`, with `eps > 0`. `weight` broadcasts over the reduced axis.

#### `std.tensor.layer_norm`

```text
std.tensor.layer_norm(t: Tensor[d, dims], eps: Float, axis: Int = -1, weight: Tensor[d, dims]? = None, bias: Tensor[d, dims]? = None) -> Tensor[d, dims]
```

Layer normalization over `axis` using population variance, PyTorch convention, with `eps > 0`, then optional `weight` and `bias` broadcast over `axis`.

#### `std.tensor.standardize`

```text
std.tensor.standardize(x: Tensor[f64, N, D], mu: Tensor[f64, D]? = None, sd: Tensor[f64, D]? = None) -> (Tensor[f64, N, D], Tensor[f64, D], Tensor[f64, D])
```

Column-wise standardization of a `Tensor[f64, N, D]`, returning `(x', mu, sd)`. Without `mu`/`sd`, column means and population standard deviations are computed over the `N` rows with the deterministic pairwise-128 accumulation contract and zero-variance columns use `sd = 1.0`; pass the returned statistics to standardize another tensor with the same columns.

#### `std.tensor.sin`

```text
std.tensor.sin(t: Tensor) -> Tensor
```

The sine of every element, in the accumulator, rounded once to the element type.

#### `std.tensor.cos`

```text
std.tensor.cos(t: Tensor) -> Tensor
```

The cosine of every element, in the accumulator, rounded once to the element type.

#### `std.tensor.concat`

```text
std.tensor.concat(xs: List[Tensor[d, dims]], axis: Int) -> Tensor[d, dims]
```

Joins a list of tensors along `axis`; non-concat axes must match exactly (no broadcasting), and all elements are promoted by the RFC 0048 table.

#### `std.tensor.dot`

```text
std.tensor.dot(a: Tensor[T, N], b: Tensor[T, N]) -> T
```

The dot product of two vectors of the same length, summing products in ascending index order under the deterministic pairwise contract (RFC 0050, #635; RFC 0048) in the promoted accumulator dtype.

#### `std.tensor.matmul`

```text
std.tensor.matmul(a: Tensor[T, ..., M, K], b: Tensor[T, ..., K, N]) -> Tensor[T, ..., M, N]
std.tensor.matmul(a: Tensor[T, ..., M, K], v: Tensor[T, K]) -> Tensor[T, ..., M]
```

Batched matrix product: batch dimensions broadcast right-aligned, inner sizes `K` must agree. Every output element is the pairwise sum of products over `K` in ascending 128-element blocks (RFC 0050, #635; RFC 0048), in f32 for f16/bf16/f32 and in f64 for f64, rounded once on storage.

#### `std.tensor.transpose`

```text
std.tensor.transpose(t: Tensor[d, dims], dim0: Int = -2, dim1: Int = -1) -> Tensor[d, dims]
```

Swaps axes `dim0` and `dim1` (negative axes count from the end), for any rank >= 2.

#### `std.tensor.top_k`

```text
std.tensor.top_k(x: Tensor[d, N], k: Int) -> (Tensor[i64, k], Tensor[d, k])
```

The `k` largest values of a vector in descending order and their flat indices; ties break by lowest index. `k` must be in `1..=N`.

#### `std.tensor.sample`

```text
std.tensor.sample(logits: Tensor[d, V], generator: Generator, temperature: Float = 1.0, top_p: Float = 1.0, top_k: Int = 0) -> Int
```

One categorical token drawn with the explicit `std.random.Generator`: divides by `temperature > 0`, keeps `top_k` largest logits (`0` = all), applies nucleus `top_p` in `(0, 1]` by pairwise-summed probabilities, and draws with `generator.float()`. Deterministic for the same seed.

#### `std.tensor.sqrt`

```text
std.tensor.sqrt(t: Tensor[d, dims]) -> Tensor[d, dims]
```

Element-wise square root, in the accumulator precision of the input.

#### `std.tensor.clip`

```text
std.tensor.clip(t: Tensor[d, dims], min: Float, max: Float) -> Tensor[d, dims]
```

Clamps every element between `min` and `max`.

#### `std.tensor.cumsum`

```text
std.tensor.cumsum(t: Tensor[d, N]) -> Tensor[d, N]
```

Inclusive cumulative sum along a rank-1 tensor.

#### `std.tensor.argsort`

```text
std.tensor.argsort(t: Tensor[d, N]) -> Tensor[i64, N]
```

Indices that sort a rank-1 tensor in ascending order; ties break by lowest index, as `np.argsort`.

#### `std.tensor.argmin`

```text
std.tensor.argmin(t: Tensor[d, dims], axis?: Int, keepdims?: Bool) -> Int | Tensor[i64, dims]
```

Index of the minimum value along `axis` (or of the whole tensor), with `axis` negative counting from the end.

#### `std.tensor.searchsorted`

```text
std.tensor.searchsorted(edges: Tensor[d, E], values: Tensor[d, V], side?: Text) -> Tensor[i64, V]
```

Insertion indices for `values` in the sorted `edges`, with `side` `"right"` (default) or `"left"`, as `np.searchsorted`.

#### `std.tensor.bincount`

```text
std.tensor.bincount(t: Tensor[d, N], minlength?: Int) -> Tensor[f64, M]
```

Counts of each non-negative integer in `t`, with at least `minlength` bins, as `np.bincount`.

#### `std.tensor.quantile`

```text
std.tensor.quantile(t: Tensor[d, N], q: Float) -> Float
```

Linear-interpolated `q`-quantile (`0 <= q <= 1`) of the non-NaN values of a rank-1 tensor, as `np.quantile`.

#### `std.tensor.unique_counts`

```text
std.tensor.unique_counts(t: Tensor[d, N]) -> (Tensor[f64, K], Tensor[f64, K])
```

Sorted distinct values and their counts, ignoring NaN, as `np.unique(..., return_counts=True)`.

#### `std.tensor.pairwise_distances`

```text
std.tensor.pairwise_distances(t: Tensor[d, N, D]) -> Tensor[f64, N, N]
```

Euclidean distances between every pair of rows via `||x_i||² + ||x_j||² - 2 x_i·x_j`.

#### `std.tensor.from_vec_dyn`

```text
std.tensor.from_vec_dyn(xs: List[Float]) -> Tensor[f64, N]
```

A rank-1 `f64` tensor whose length is inferred at runtime, without a static dimension annotation.

#### `std.tensor.reshape_as`

```text
std.tensor.reshape_as(t: Tensor[d, dims], shape: List[Int]) -> Tensor[d, dims]
```

Reinterprets the buffer of `t` with a runtime `shape` that has the same number of elements.

#### `std.tensor.load_npy`

```text
std.tensor.load_npy(path: Text) -> Tensor[f64, dims]
```

Reads a C-order NumPy `.npy` v1/v2/v3 array (`<f8`, `<f4`, `<i8`, `<i4`) into an `f64` tensor with the shape from its header.

#### `std.tensor.save_npy`

```text
std.tensor.save_npy(path: Text, t: Tensor[d, dims]) -> ()
```

Writes an `f64` tensor as a C-order `.npy` v1.0 file with `<f8` elements.

#### `std.tensor.from_table`

```text
std.tensor.from_table(t: Table) -> Tensor[f64, N, D]
```

Converts the numeric columns of a `Table` into an `[N, D]` f64 tensor (e.g. feeding `std.ml.cfa_loadings`).

### `image`

JPEG and PNG images as `Tensor[f32, H, W, 3]` of RGB pixels in `0..=1`, with bilinear resizing and per-channel normalization. `load` needs the `fs.read` permission; `decode` takes bytes already in memory.

#### `std.image.load`

```text
std.image.load(path: Text) -> Result[Tensor[f32, H, W, 3], Text]
```

Decodes a JPEG or PNG file into RGB pixels as `f32` in `0..=1`, with shape `[height, width, 3]`. The format is sniffed from the bytes, not the file name; EXIF rotation is applied and an alpha channel is dropped. Needs the `fs.read` permission. A missing, corrupt, unsupported or over-100-MB file gives an `Err` naming the path.

#### `std.image.decode`

```text
std.image.decode(bytes: Bytes) -> Result[Tensor[f32, H, W, 3], Text]
```

The same decoding as `std.image.load`, from bytes already in memory (for example an uploaded file), with no capability needed. Corrupt, unsupported or over-100-MB bytes give an `Err` naming the bytes.

#### `std.image.resize`

```text
std.image.resize(t: Tensor[f32, H, W, 3], width: Int, height: Int) -> Tensor[f32, height, width, 3]
```

Resizes an image tensor with bilinear sampling, pixel-centre aligned. Both dimensions must be positive and the channel count must stay 3; a bad dimension is an error naming the argument.

#### `std.image.normalize`

```text
std.image.normalize(t: Tensor[f32, H, W, 3], mean: List[Float], std: List[Float]) -> Tensor[f32, H, W, 3]
```

Applies `(t - mean[c]) / std[c]` to each channel `c`. Both lists need three values: finite means and positive, finite standard deviations; a bad list is an error naming the argument.

### `table`

Tables on Arrow. A function that reads data needs the row type written down: `let t: Table[Row] = ...`. Most are also methods of `Table`.

#### `std.table.read_csv`

```text
std.table.read_csv(path: Text) -> Table[Row]
```

Reads a CSV file with a header line. A column is matched to the field of `Row` with the same name, in any order, and the columns that `Row` does not name are not read, so a type with the five columns you use reads a file of two hundred. When the header does not have every name of `Row` but has as many columns as `Row` has fields, the columns are read by position. Otherwise it is an error that names the missing column. Without a row type (`let t = read_csv("data.csv")`, with the path written in the program) the columns are the ones of the file, read when the program is checked: `Int`, `Float`, `Bool` or `Text` by what every value is, each one `T?` because another file read into the same table may have empty values (whole numbers with empty values are `Float?`); a column whose name is not an identifier or is a reserved word is left out. `a.concat(read_csv(path))` takes the rows of `a`. An empty cell in a column that is not `T?` is an error. Needs `fs.read`.

#### `std.table.describe`

```text
std.table.describe(t: Table[Row]) -> Frame
```

A dynamic view of the table for a quick profile: `Frame.to_json` writes one object per column with `column`, `rows`, `nulls` and `unique` (the distinct non-null values as text, sorted), the same summary pandas gives. Like a `Table`, a `Frame` can be described again. Needs no capability.

#### `std.table.read_parquet`

```text
std.table.read_parquet(path: Text) -> Table[Row]
```

Reads a Parquet file. The columns are matched to the fields of `Row` by name and converted to their types. Without a row type, when `path` is a string literal, a top-level text constant or a `main` default literal, the Arrow schema in the Parquet footer is read while the program is checked (RFC 0056 §3): integer columns become `Int`, floating-point columns `Float`, strings `Text`, booleans `Bool`, dates `Date`, timestamps `Timestamp` and binary columns `Bytes`, with `T?` for a nullable Arrow field. Relative paths are resolved from the working directory of `telvax check`, and only footer metadata is read. A missing, unreadable or non-literal path, or an unsupported column type, is a named error (`E-PARQUET-PATH`, `E-PARQUET-TYPE`) asking for an explicit row annotation. Not in `telvax-lite`. Needs `fs.read`.

#### `std.table.read_ipc`

```text
std.table.read_ipc(path: Text) -> Table[Row]
```

Reads an Arrow IPC file (Feather v2). The file is memory-mapped, so a file with one batch and no compression is not copied. Do not rewrite the file while the table is in use. Needs `fs.read`.

#### `std.table.read_flight`

```text
std.table.read_flight(url: Text, ticket: Text) -> Table[Row]
```

Fetches a table from an Arrow Flight server (`DoGet`). `url` is `grpc://host:port` or `grpc+tls://host:port`. Only in builds with the `flight` feature. Needs `net`.

#### `std.table.read_csv_batches`

```text
std.table.read_csv_batches(path: Text, n: Int) -> List[Table[Row]]
```

Reads a CSV file into tables of at most `n` rows, without building one joined copy. All of them are in memory. `n` must be at least 1. Needs `fs.read`.

#### `std.table.read_parquet_batches`

```text
std.table.read_parquet_batches(path: Text, n: Int) -> List[Table[Row]]
```

Like `read_csv_batches`, for a Parquet file. Not in `telvax-lite`.

#### `std.table.read_ipc_batches`

```text
std.table.read_ipc_batches(path: Text, n: Int) -> List[Table[Row]]
```

Like `read_csv_batches`, for an Arrow IPC file. The chunks share the memory-mapped file.

#### `std.table.sql`

```text
std.table.sql(t: Table[Row], query: Text) -> Table[Out]
std.table.sql(t: Table[Row], query: Text, u: Table[U], v: Table[V], w: Table[W]) -> Table[Out]
```

Runs a SQL query on the table, which is named `t` in the query. Up to three more tables can follow the query; they are named `u`, `v` and `w`, in order, so a query can join them (`t.sql("SELECT ... FROM t JOIN u ON t.id = u.id", other)`). The result type is written in the annotation and its fields are matched to the columns by name. With no annotation, and the query written as a literal text (or a local or top-level constant bound to one), the columns are worked out from the query and the types of the tables: a plain `SELECT` with its `JOIN`s, `WHERE`, `GROUP BY`, `ORDER BY` and `LIMIT`, the usual aggregates, arithmetic, `CAST`, `CASE` and `COALESCE`, and the canonical RFC 0047 lowered feature pipeline (`WITH cleaned/ranked/dedup/stats/cust/merch ... SELECT` nine f64 features plus `is_fraud: Bool`, RFC 0056 §4). A column that is not a name needs `AS name`, a name that is no column is an error of the check, and a query this cannot read (other `WITH` clauses, a `UNION`, a subquery, a window function outside the canonical pipeline, a query built with an f-string) is a named error (`E-SQL-SCHEMA`) asking for an explicit row annotation. Not in `telvax-lite`.

#### `std.table.from_rows`

```text
std.table.from_rows(rows: List[Row]) -> Table[Row]
```

A table from a list of values of the row type.

#### `std.table.from_json`

```text
std.table.from_json(values: List[Value]) -> Table[Row]
```

A table of the row type written in the annotation (`let t: Table[Row] = std.table.from_json(records)`) from JSON objects (`std.json.Value`), each field taken by its name. A number or a text is converted to the type of the field: `"12.5"` becomes a `Float`, `12` a `Text`, `"true"` a `Bool`. A missing or `null` field is `None` for a field of type `T?` and an error otherwise; a value that cannot be converted is an error that names the row and the field. For columns known only as the program runs, build a long table and use `pivot` when the categories are known, or `sql` when they are not.

#### `std.table.lazy_csv`

```text
std.table.lazy_csv(path: Text, batch_rows: Int) -> Table[Row]
```

Opens a CSV file as a lazy table: the header is checked but no data batch is decoded until a result is asked for. The row type is the one written in the annotation, exactly as for `read_csv`, and needs `fs.read`. `batch_rows` must be at least 1. `take`, `filter` and `map` add transforms that run batch by batch; `to_rows`, `len` and `collect` force them, as does any other table operation.

#### `std.table.lazy_parquet`

```text
std.table.lazy_parquet(path: Text, batch_rows: Int) -> Table[Row]
```

The same as `lazy_csv` for a Parquet file. The row type comes from the annotation and needs `fs.read`; batches are decoded on demand in groups of `batch_rows` rows.

#### `std.table.to_rows`

```text
std.table.to_rows(t: Table[Row]) -> List[Row]
```

The rows as a list of values of the row type. On a lazy table this forces the stream and caches the result.

#### `std.table.collect`

```text
std.table.collect(t: Table[Row]) -> Table[Row]
```

Joins the surviving batches of a lazy table into one eager table. This is the forcing point that holds the whole result; on an eager table it gives the table back unchanged.

#### `std.table.len`

```text
std.table.len(t: Table[Row]) -> u64
```

The number of rows.

#### `std.table.sum`

```text
std.table.sum(t: Table[Row], column: Text) -> Int | Int? | Float | Float?
```

Totals a numeric column. Nulls are skipped; an all-null nullable column gives `None`, a non-nullable one `0`. An integer column sums with checked addition (the same overflow message as `group_by`), a float column gives a `Float`. A `Date`, `Timestamp` or other non-numeric column, or an unknown name, is an error that names the column and its type.

#### `std.table.mean`

```text
std.table.mean(t: Table[Row], column: Text) -> Float | Float?
```

The average of a numeric column, always a `Float`; an all-null nullable column gives `None` and a non-nullable one `0.0`. Nulls are skipped and the same diagnostics as `sum` apply to non-numeric columns and unknown names.

#### `std.table.write_csv`

```text
std.table.write_csv(t: Table[Row], path: Text)
```

Writes a CSV file with a header line. Needs `fs.write`.

#### `std.table.write_parquet`

```text
std.table.write_parquet(t: Table[Row], path: Text, partition_by?: List[Text]) -> ()
```

Writes a Parquet file. Not in `telvax-lite`. Needs `fs.write`.

#### `std.table.write_ipc`

```text
std.table.write_ipc(t: Table[Row], path: Text)
```

Writes an Arrow IPC file (Feather v2), which PyArrow, Polars and pandas read. Needs `fs.write`.

#### `std.table.write_flight`

```text
std.table.write_flight(t: Table[Row], url: Text, path: Text)
```

Sends the table to an Arrow Flight server (`DoPut`) under `path`. Only in builds with the `flight` feature. Needs `net`.

#### `std.table.head`

```text
std.table.head(t: Table[Row], n: Int) -> Table[Row]
```

The first `n` rows (all of them if there are fewer). `n` must not be negative.

#### `std.table.sample`

```text
std.table.sample(t: Table[Row], n: Int, seed: Int) -> Table[Row]
```

`n` rows of the table, chosen at random, none twice, in random order. The same `seed` gives the same rows on every machine and in every release (it is drawn with `std.random.Generator`). `n` from 0 to the number of rows; more is an error.

#### `std.table.with_column`

```text
std.table.with_column(t: Table[Row], name: Text, f: (Row) -> V) -> Table
```

The table with one more column. `name` is written in place as a text, it is not a column of `t` yet, and `f` is called with each row and gives the value, a number, a `Bool` or a `Text` (or an `Option` of one). The type of the rows of the result is worked out from `t` and `f`, as for `select`, so use the result as it is (`let u = t.with_column("polarity", r => score(r.text))`) and read `u.polarity`.

#### `std.table.dropna`

```text
std.table.dropna(t: Table[Row], columns: List[Text]) -> Table[Row]
```

The rows that have a value in every one of the `columns`: a row is dropped when one of them is empty (a missing value) or, in a `Float` column, `NaN`. The row type does not change. A name that is not a column is an error that lists the columns. With an empty list nothing is dropped.

#### `std.table.tail`

```text
std.table.tail(t: Table[Row], n: Int) -> Table[Row]
```

The last `n` rows.

#### `std.table.sort_by`

```text
std.table.sort_by(t: Table[Row], column: Text) -> Table[Row]
```

The rows ordered by a column, smallest first. A name that is not a column is an error that lists the columns.

#### `std.table.sort_by_desc`

```text
std.table.sort_by_desc(t: Table[Row], column: Text) -> Table[Row]
```

The rows ordered by a column, largest first.

#### `std.table.concat`

```text
std.table.concat(a: Table[Row], b: Table[Row]) -> Table[Row]
```

The rows of `a` and then those of `b`. Both need the same row type.

#### `std.table.select`

```text
std.table.select(t: Table[Row], columns: List[Text]) -> Table[{...}]
```

Only the named columns, in the order given. The names are written as a list of text in place, and the result row is worked out from them, so no annotation is needed. A name that is not a column, or one named twice, is an error.

#### `std.table.group_by`

```text
std.table.group_by(t: Table[Row], keys: List[Text], aggregations: List[Text]) -> Table[{...}]
```

One row per distinct value of the key columns, in order of first appearance, then one column `<column>_<function>` for each aggregation written `column:function`: `sum` (`Int` for an integer column, `Float` for a decimal one), `mean` (`Float`), `min` and `max` (the column type) and `count` (`Int`, any column). Everything is written as text in lists in place, so the result row is worked out from them and needs no annotation. An unknown column or function, a column typed `T?` and a result column named twice are errors.

#### `std.table.left_join`

```text
std.table.left_join(t: Table[Row], u: Table[U], on: List[Text]) -> Table[{...}]
std.table.left_join(t: Table[Row], u: Table[U], on: List[Text], suffix: Text) -> Table[{...}]
```

The rows of `t` in order, each with the matching rows of `u`; a row without a match appears once with empty values in every column that came from `u`. `on` is a list of column names written in place, present in both tables and of the same primitive type; a null key never matches, as in SQL. The result row is worked out from the two schemas: the key columns once, from `t`, then the other columns of `t` and of `u`. Columns of `u` are `T?` (even when the source column was required), because a row may have no match. If a name appears in both tables and is not a key, pass a suffix (`t.left_join(u, on: ["id"], "_u")`) or rename the column first; otherwise it is an error. The methods compose with `select`, `group_by` and the other table methods.

#### `std.table.inner_join`

```text
std.table.inner_join(t: Table[Row], u: Table[U], on: List[Text]) -> Table[{...}]
std.table.inner_join(t: Table[Row], u: Table[U], on: List[Text], suffix: Text) -> Table[{...}]
```

Like `left_join`, but a row without a match is dropped and no column becomes optional. Duplicate non-key names still need a suffix or a rename.

#### `std.table.right_join`

```text
std.table.right_join(t: Table[Row], u: Table[U], on: List[Text]) -> Table[{...}]
std.table.right_join(t: Table[Row], u: Table[U], on: List[Text], suffix: Text) -> Table[{...}]
```

Like `left_join` with the tables exchanged: the rows of `u` are kept in order, the key comes from `u`, and columns of `t` become `T?`. A suffix applies to columns of `t` that clash with a name in `u`.

#### `std.table.pivot`

```text
std.table.pivot(t: Table[Row], index: Text, column: Text, values: List[Text], categories: List[Text]) -> Table[{...}]
```

Turns a long table into a wide one: one output row per distinct value of `index` (in order of first appearance), and one column `<category>_<value>` for each category in `categories` and each name in `values`. All four names are written as text in lists in place so the checker can write down the result row. Every generated column is optional, because an index value need not have a row for that category; a pair with two rows is an error (aggregate first with `group_by`), and so is an unknown category at run time or a value column that is not a primitive. The `column` of categories has to be `Text`.

#### `std.table.melt`

```text
std.table.melt(t: Table[Row], id: List[Text], value: List[Text], variable: Text, value_name: Text) -> Table[{...}]
```

Turns a wide table into a long one: one output row per input row and per name in `value`, in the order the value columns are given. The `id` columns keep their types and values; `variable` is a new `Text` column holding the name of the value column, and `value_name` holds its value (`T?` when any value column can be empty). Every name is written in place, all value columns must hold the same primitive type, and a result name that clashes with an `id` column is an error.

#### `std.table.split`

```text
std.table.split(t: Table[Row], n: Int) -> List[Table[Row]]
```

Cuts the table into tables of at most `n` rows that share its buffers, so nothing is copied. `n` must be at least 1.

#### `std.table.filter`

```text
std.table.filter(t: Table[Row], keep: (Row) -> Bool) -> Table[Row]
```

The rows for which `keep` is true.

#### `std.table.map`

```text
std.table.map(t: Table[Row], f: (Row) -> Row) -> Table[Row]
```

Builds a new row from each row. On a lazy table the function runs as each batch is read and does not change the receiver; the result keeps the declared row type.

#### `std.table.rolling`

```text
std.table.rolling(t: Table[Row], name: Text, n: Int, f: (window: List[Row]) -> V) -> Table
```

A row window of the last `n` rows, ending at the current row. `f` reduces the window; the named column holds its result. The first `n - 1` rows have no full window and are null, so the result column is `V?` (or `V?` when `f` already gives `V?`). The table is already in the order to window by; no time column is read.

#### `std.table.rolling_by`

```text
std.table.rolling_by(t: Table[Row], name: Text, time: Text, duration: Duration, f: (window: List[Row]) -> V) -> Table
```

A time window of the rows in `(t - duration, t]`, where `t` is the value of the `time` column at the current row. `time` must be a `Date` or `Timestamp` and the table must be sorted by it, or the call is an error naming the column and the `sort_by` to use. `duration` is a `std.time.duration` of seconds; a window always includes the current row. The result column is `V?`.

#### `std.table.resample`

```text
std.table.resample(t: Table[Row], time: Text, interval: Text, name: Text, f: (window: List[Row]) -> V) -> Table
```

Groups consecutive rows into UTC buckets of `interval` and reduces each bucket with `f`. The interval is a number and a unit: `s`, `m`, `h`, `d`, `w`, `mo` (`M` also means months). The result has two columns: the bucket start, of the same `Date` or `Timestamp` type as `time`, and `name`, of the type `f` gives. Rows with no time are an error, and so is a table not sorted by `time`.

#### `std.table.resample_in_zone`

```text
std.table.resample_in_zone(t: Table[Row], time: Text, interval: Text, name: Text, zone: Text, f: (window: List[Row]) -> V) -> Table
```

As `std.table.resample`, but the buckets follow the wall clock in the IANA `zone`, so a day at a DST change is 23 or 25 hours, the rule `std.time` uses. An ambiguous wall time takes its first occurrence and a nonexistent one is an error.

#### `std.table.shift`

```text
std.table.shift(t: Table[Row], name: Text, n: Int) -> Table
```

Moves the named column `n` rows down for a positive `n` (up for a negative one); the cells left empty are null. A column that cannot hold nulls is an error: declare it `V?` first, as pandas' `NaN` is a null here.

#### `std.table.diff`

```text
std.table.diff(t: Table[Row], name: Text, n: Int) -> Table
```

Replaces the named numeric column with `value - value.shift(n)`. A null on either side gives null; the first `n` rows are null. The column must be able to hold nulls (`Float?` or `Int?`).

#### `std.table.cum_sum`

```text
std.table.cum_sum(t: Table[Row], name: Text) -> Table
```

The running total of the named numeric column, in row order. A null input stays null and does not add to the total; an Int column gives an Int and a Float one a Float.

#### `std.table.rank`

```text
std.table.rank(t: Table[Row], name: Text) -> Table
```

Replaces the named column with the rank of its value among the non-null values, from 1, ties taking the smallest rank (pandas' `method="min"`). Nulls stay null.

#### `std.table.take`

```text
std.table.take(t: Table[Row], rows: List[Int]) -> Table[Row]
std.table.take(t: Table[Row], n: Int) -> Table[Row]
```

The rows at those positions, in that order (the folds of `std.ml.k_fold`); a position may repeat. A position outside the table is an error. On a lazy table the second form keeps the first `n` surviving rows and stops reading as soon as it has them.

#### `std.table.explode`

```text
std.table.explode(t: Table[Row], column: Text) -> Table[Row]
```

Expands one row per element of a `List[T]` column, repeating all other columns. Empty and null lists emit no row; use `explode_outer` to emit one row with `None`.

#### `std.table.explode_outer`

```text
std.table.explode_outer(t: Table[Row], column: Text) -> Table[Row]
```

Like `explode`, but preserves rows whose list column is empty or `None`.

#### `std.table.read_json`

```text
std.table.read_json(path: Text, multiline?: Bool) -> Table[Row]
```

Reads newline-delimited JSON, a JSON array of objects, or a directory of JSON files (Spark `multiline=True`) into the declared `Table[Row]`. `multiline=true` parses each file as a complete JSON document first.

### `frame`

A dynamic profile of a table: `Table.describe()` gives a `Frame` whose columns are known at run time. `to_json` writes a pandas-like summary and needs the `fs.write` permission.

#### `std.frame.to_json`

```text
std.frame.to_json(frame: Frame, path: Text) -> None
```

Writes the profile of the frame as pretty JSON, with two spaces of indentation: a JSON array with one object per column, in order, holding `column`, `rows`, `nulls` and `unique` (distinct non-null values as text, sorted). An empty cell counts as a null and is left out of `unique`. Needs `fs.write`.

#### `std.frame.columns`

```text
std.frame.columns(frame: Frame) -> List[Text]
```

The names of the frame's columns, in order. Needs no capability.

#### `std.frame.read_csv`

```text
std.frame.read_csv(path: Text, columns: List[Text] = []) -> Result[Frame, Text]
```

Reads the header and values of a CSV file without a declared row type (RFC 0034). The column types come from the file. The optional `columns` states the header the file must have; when the first row is data instead of a header, the `Err` names those columns and the row that was found, instead of failing later on a missing field. Use `frame.rows()` for record access or `frame.column(name)` for one column. A path that cannot be read gives an `Err` with the file's message. Needs `fs.read`.

#### `std.frame.from_image_dir`

```text
std.frame.from_image_dir(path: Text, classes?: List[Text], limit?: Int) -> Result[Frame, Text]
```

A frame of `file,label` rows from `path/<class>/*.jpg` (RFC 0045): the label is the name of the class's immediate folder, and `file` is the path passed to `std.image.load`. Without `classes`, every immediate subdirectory is a class, with names and files sorted for a reproducible order; with it, only those folders are read, in that order, and a missing one is an `Err`. `limit` caps the files taken per class (`0`, the default, means all; negative is an `Err`). Files ending in `.jpg`, `.jpeg` or `.png` (case-insensitive) are included; other files and deeper levels are skipped. A flat layout gives an `Err` explaining the expected folder layout. Needs `fs.read`.

#### `std.frame.rows`

```text
std.frame.rows(frame: Frame) -> List[Value]
```

One dynamic JSON object per row, keyed by column name (RFC 0034). A field is read with `row.get("name").unwrap().as_text().unwrap()`; wrong types and missing fields give an empty `Option`. Needs no capability.

#### `std.frame.column`

```text
std.frame.column(frame: Frame, name: Text) -> List[Value]
```

One dynamic JSON value per cell of a column (RFC 0034). The element type is `Value` rather than a static `List[T?]`: the frame's schema is only known at run time when the path is a variable. A missing column is an error naming the column and the available ones. Needs no capability.

### `task`

`Task[T]`, what an `async fn` gives. `await` runs one; these run several.

#### `std.task.gather`

```text
std.task.gather(tasks: List[Task[T]]) -> Task[List[T]]
```

A task that runs all of them at the same time and gives their values in the same order.

#### `std.task.run`

```text
std.task.run(task: Task[T]) -> T
```

Runs a task and waits for its value, which is what `await` does.

#### `std.task.spawn`

```text
std.task.spawn(task: Task[T], on_error: (Text) -> () = ...) -> TaskHandle
```

Starts a task and returns a `TaskHandle` at once. The task goes on after the function that started it has returned, so an `@endpoint` can answer `202` and finish later. The handle offers `is_done()`, `cancel()` and `wait(timeout_seconds?)`. If the task fails, `on_error` is called with the message (a job can then be marked as failed); without `on_error` the message is written to the standard error. At most 256 run at once. In `telvax run` and `telvax test` it waits for the task, as `run` does.

#### `std.task.sleep`

```text
std.task.sleep(ms: Int) -> Task[()]
```

A task that finishes after `ms` milliseconds.

### `time`

Clock and waiting, dates, durations and time zones.

#### `std.time.sleep`

```text
std.time.sleep(ms: Int)
```

Waits `ms` milliseconds, blocking the thread.

#### `std.time.now`

```text
std.time.now() -> Float
```

The seconds since 1970-01-01 00:00 UTC, with a fraction.

#### `std.time.format`

```text
std.time.format(t: Float, pattern: Text) -> Text
```

The time `t` (seconds since 1970-01-01 00:00 UTC, as `now` gives) written in UTC with a `strftime` pattern: `format(0.0, "%Y%m%d-%H%M%S")` is `"19700101-000000"`. A pattern with an unknown `%` code is an error. This writes UTC; `in_zone` writes another IANA zone, and `date`, `add_days` and `add_days_in_zone` do date arithmetic.

#### `std.time.parse`

```text
std.time.parse(text: Text, pattern: Text) -> Result[Float, Text]
```

Reads a time written with a `strftime` pattern and gives it as seconds since 1970-01-01 00:00 UTC, the inverse of `format`. A pattern with only a date (`"%Y-%m-%d"`) is midnight. A pattern with a UTC offset (`%z`) is converted to UTC; without one the text is taken as UTC. The error says what could not be read.

#### `std.time.weekday`

```text
std.time.weekday(t: Timestamp | Date | Float) -> Int
```

The day of the week in UTC, Monday 0 to Sunday 6 (as pandas' `dayofweek`). `t` is a `Timestamp`, a `Date`, or seconds since 1970.

#### `std.time.hour`

```text
std.time.hour(t: Timestamp | Date | Float) -> Int
```

The hour of the day in UTC, 0 to 23.

#### `std.time.epoch`

```text
std.time.epoch(t: Timestamp | Date | Float) -> Float
```

Seconds since 1970-01-01 UTC, the number a model reads for a time.

#### `std.time.year`

```text
std.time.year(t: Timestamp | Date | Float) -> Int
```

The calendar year in UTC of a time, which can be a `Timestamp`, a `Date` or seconds since 1970.

#### `std.time.month`

```text
std.time.month(t: Timestamp | Date | Float) -> Int
```

The month in UTC, 1 to 12.

#### `std.time.day`

```text
std.time.day(t: Timestamp | Date | Float) -> Int
```

The day of the month in UTC, 1 to 31.

#### `std.time.minute`

```text
std.time.minute(t: Timestamp | Date | Float) -> Int
```

The minute of the hour in UTC, 0 to 59.

#### `std.time.second`

```text
std.time.second(t: Timestamp | Date | Float) -> Int
```

The second of the minute in UTC, 0 to 59.

#### `std.time.date`

```text
std.time.date(year: Int, month: Int, day: Int) -> Date
```

A day written as ISO `YYYY-MM-DD` text, the same representation as a `Date` column of a `Table`. An invalid day is an error.

#### `std.time.datetime`

```text
std.time.datetime(year: Int, month: Int, day: Int, hour: Int, minute: Int, second: Int) -> Timestamp
```

An instant written as ISO `YYYY-MM-DDTHH:MM:SSZ` text, the same representation as a `Timestamp` column of a `Table`. An invalid date or time is an error.

#### `std.time.add_days`

```text
std.time.add_days(t: Timestamp | Date | Float, days: Int) -> Timestamp | Date | Float
```

A number of days later (or earlier, when negative). A `Date` gives a `Date`, a `Timestamp` gives a `Timestamp`, a number gives seconds since 1970. This is UTC arithmetic: for day-by-day work across a daylight-saving change, use `add_days_in_zone`.

#### `std.time.duration`

```text
std.time.duration(seconds: Float) -> Duration
```

A length of time. Its `seconds`, `minutes`, `hours` and `days` methods read it, `add` and `sub` combine two of them, and `compare` says which is longer.

#### `std.time.add`

```text
std.time.add(t: Timestamp | Date | Float, d: Duration) -> Timestamp | Date | Float
```

A time plus a duration, keeping the type of the time: a `Timestamp` gives a `Timestamp`, a `Date` gives a `Date` (both ISO text, shifted by the length), and a number gives seconds since 1970. `t + d` is the operator form.

#### `std.time.sub`

```text
std.time.sub(t: Timestamp | Date | Float, d: Duration) -> Timestamp | Date | Float
```

A time minus a duration, keeping the type of the time. `t - d` is the operator form.

#### `std.time.duration_add`

```text
std.time.duration_add(a: Duration, b: Duration) -> Duration
```

Two lengths of time added, as a new `Duration`. `a + b` is the operator form.

#### `std.time.duration_sub`

```text
std.time.duration_sub(a: Duration, b: Duration) -> Duration
```

The second length taken away from the first, as a new `Duration`. `a - b` is the operator form.

#### `std.time.zone_offset`

```text
std.time.zone_offset(t: Timestamp | Date | Float, zone: Text) -> Result[Float, Text]
```

The offset east of UTC in seconds at that instant in an IANA zone such as `America/Sao_Paulo`, with the daylight-saving rule for that date. An unknown zone is an `Err`.

#### `std.time.in_zone`

```text
std.time.in_zone(t: Timestamp | Date | Float, zone: Text) -> Result[Text, Text]
```

The instant written with the offset of an IANA zone (RFC 3339), for example `2026-12-03T09:30:00-03:00`. An unknown zone is an `Err`.

#### `std.time.from_zone`

```text
std.time.from_zone(text: Text, zone: Text) -> Result[Float, Text]
```

Reads an RFC 3339 wall-clock time in an IANA zone and gives seconds since 1970, applying that zone's daylight-saving rule. A wall-clock time that does not exist because the clocks went forward is an `Err`.

#### `std.time.add_days_in_zone`

```text
std.time.add_days_in_zone(t: Timestamp | Date | Float, days: Int, zone: Text) -> Result[Float, Text]
```

A number of days later keeping the wall-clock time of an IANA zone: adding a day across a daylight-saving change is 23 or 25 hours, not 24. An unknown zone, or a wall-clock time that does not exist, is an `Err`.

#### `std.time.sleep_until`

```text
std.time.sleep_until(epoch_seconds: Int | Float) -> None
```

Sleeps until the given Unix timestamp in seconds; returns immediately if it has passed. Useful for quota-aware scheduling instead of fixed sleeps.

### `set`

Sets of unique values (`Set[T]`).

#### `std.set.new`

```text
std.set.new() -> Set[T]
```

An empty set. The element type comes from the annotation: `let s: Set[Text] = std.set.new()`. Elements have the types a `Map` key has.

#### `std.set.from_items`

```text
std.set.from_items(items: List[T]) -> Set[T]
```

A set of the items of a list, with duplicates removed and the same order as `to_list`: the order of `Map` keys.

#### `std.set.insert`

```text
std.set.insert(s: Set[T], item: T) -> Set[T]
```

The set with `item` added. Copies share the storage, so this changes `s` too, as `Map.insert` does.

#### `std.set.insert_all`

```text
std.set.insert_all(s: Set[T], items: List[T]) -> Set[T]
```

Adds every item of the list in one call. The loop runs in the runtime instead of the interpreter, which is the way to build a large set; `s.insert_all(items)`.

#### `std.set.remove`

```text
std.set.remove(s: Set[T], item: T) -> Set[T]
```

The set with `item` taken away; an item that is not there changes nothing.

#### `std.set.contains`

```text
std.set.contains(s: Set[T], item: T) -> Bool
```

Whether the item is in the set. `item in s` writes the same check.

#### `std.set.contains_all`

```text
std.set.contains_all(s: Set[T], items: List[T]) -> List[Bool]
```

Whether each item of the list is in the set, in the same order, checked in one runtime call; `s.contains_all(items)`.

#### `std.set.count_present`

```text
std.set.count_present(s: Set[T], items: List[T]) -> u64
```

How many of the items are in the set, counted in one runtime call; `s.count_present(items)`.

#### `std.set.len`

```text
std.set.len(s: Set[T]) -> u64
```

The number of different items.

#### `std.set.is_empty`

```text
std.set.is_empty(s: Set[T]) -> Bool
```

Whether the set has no items.

#### `std.set.to_list`

```text
std.set.to_list(s: Set[T]) -> List[T]
```

The items as a list, in the deterministic order of `Map` keys; `for x in s` iterates that list.

#### `std.set.union`

```text
std.set.union(a: Set[T], b: Set[T]) -> Set[T]
```

The items in either set. Both sets are unchanged.

#### `std.set.intersection`

```text
std.set.intersection(a: Set[T], b: Set[T]) -> Set[T]
```

The items in both sets. Both sets are unchanged.

#### `std.set.difference`

```text
std.set.difference(a: Set[T], b: Set[T]) -> Set[T]
```

The items of `a` that are not in `b`. Both sets are unchanged.

#### `std.set.is_subset`

```text
std.set.is_subset(a: Set[T], b: Set[T]) -> Bool
```

Whether every item of `a` is in `b`.

### `cache`

A map with a size limit and an expiry.

#### `std.cache.new`

```text
std.cache.new(max: Int, ttl_seconds: Float) -> Cache
```

A cache that holds at most `max` entries and forgets an entry `ttl_seconds` after it was set. When it is full, `set` drops the entry that was used least recently. It is shared by every request like a top-level `Map`: each call is atomic. `max` and `ttl_seconds` must be above 0. With the annotation `Cache[Text, V]` (`let sessions: Cache[Text, Session] = std.cache.new(1000, 3600.0)`) the values are checked: `set` takes a `V` and `get` and `remove` give a `V?`. Without it, `get` gives an `Option` of whatever was stored.

### `random`

Random values from the operating system (`uuid`, `int`), and `Generator`, a generator with a seed that gives the same numbers every time.

#### `std.random.uuid`

```text
std.random.uuid() -> Text
```

A random version 4 UUID as 32 lower case hexadecimal digits, from the operating system's random source. Fit for ids that must not be guessed. Needs no capability.

#### `std.random.int`

```text
std.random.int(low: Int, high: Int) -> Int
```

A random whole number from `low` to `high`, both included, all equally likely. `low` above `high` is an error. Needs no capability.

#### `std.random.Generator.new`

```text
std.random.Generator.new(seed: Int) -> Generator
```

A random number generator that starts from `seed`: the same seed gives the same numbers, on every machine and in every release. See `Generator` for the algorithm. It is not made for secrets or ids that must not be guessed: use `uuid` for those. Needs no capability.

### `model`

Saving a trained model (its weights and its fitted preprocessing, any struct of them) to a safetensors file, and loading it back as the type the program names. Loading never runs anything from the file.

#### `std.model.save`

```text
std.model.save(value: T, path: Text) -> Result[(), Text]
```

Writes `value` to a file in the safetensors format: the tensors as raw little-endian bytes, named by where they are in the value (`weights`, `layers[0].bias`, `words.indptr`), and the shape of the value in the metadata. A value can be made of numbers, `Text`, `Bool`, lists, tuples, options, structs, tensors of `f32`, `Float` or `Int`, `Sparse`, and the fitted steps of `std.ml` (`Features`, `Scaler`, `LabelEncoder`), so a struct that holds the preprocessing and the weights is saved as one file. Needs `fs.write`.

#### `std.model.load`

```text
std.model.load(path: Text) -> Result[T, Text]
```

Reads a file written by `save` as the type `T` the program asks for (`let m: Result[Model, Text] = std.model.load(path)`). A file of another type (another struct, a field more or less, a tensor of another element type or size), of a newer format, or damaged is an `Err` that says which; the type in the file is in the message. Loading parses the header and copies bytes, and runs nothing from the file. Needs `fs.read`.

#### `std.model.load_safetensors`

```text
std.model.load_safetensors(path: Text) -> Result[Map[Text, Tensor], Text]
```

Reads a Hugging Face safetensors file: an 8-byte little-endian header length (max 104857600), a JSON header of `dtype`, `shape` and `data_offsets`, then raw little-endian tensor bytes. Supports `F32`, `F16`, `BF16`, `F64`, `I64`, `I32` and `BOOL`, `__metadata__` and shared-tensor aliases, without requiring Telvax metadata. Unsupported dtypes, bad offsets, overlapping tensors and malformed headers give named `Err`s. Needs `fs.read`.

#### `std.model.load_sharded`

```text
std.model.load_sharded(dir: Text) -> Result[Map[Text, Tensor], Text]
```

Reads a Hugging Face model directory with `model.safetensors.index.json`: loads every distinct shard once, resolves `weight_map` entries and shared-tensor aliases, rejects absolute paths and `..` in shard names, and checks `metadata.total_size` when present. Needs `fs.read`.

#### `std.model.to_bytes`

```text
std.model.to_bytes(value: T) -> Result[Bytes, Text]
```

The bytes `save` would write, to send or store elsewhere.

#### `std.model.from_bytes`

```text
std.model.from_bytes(b: Bytes) -> Result[T, Text]
```

`load` from bytes instead of a file.

#### `std.model.describe`

```text
std.model.describe(path: Text) -> Result[Text, Text]
```

The type of the value in a model file, as text (`Model { features: Features, weights: Tensor[f32, 7, 1], ... }`), to log when a service starts. Needs `fs.read`.

### `ml`

What goes around a model on a table: train/test splits, metrics, and preprocessing steps fitted on the training rows only (`Scaler`, `LabelEncoder`, `Features`). The numbers are scikit-learn's.

#### `std.ml.split`

```text
std.ml.split(t: Table[Row], test_size: Float, seed: Int) -> (Table[Row], Table[Row])
```

The rows shuffled with the seed (`std.random.Generator`) and cut in two: the training rows and the test rows. `test_size` is the share of the test, above 0 and below 1, rounded up as scikit-learn's `train_test_split`, so 40 rows and 0.25 give 30 and 10. The same seed gives the same split everywhere; the rows are not those of scikit-learn for the same number. Both parts need a row.

#### `std.ml.split_stratified`

```text
std.ml.split_stratified(t: Table[Row], column: Text, test_size: Float, seed: Int) -> (Table[Row], Table[Row])
```

Like `split`, with each class of `column` cut in the same share (rounded to the nearest row), so a rare class is in both parts.

#### `std.ml.split_by_time`

```text
std.ml.split_by_time(t: Table[Row], test_size: Float) -> (Table[Row], Table[Row])
```

The last rows as the test, in the order of the table: sort it by time first (`sort_by`). Nothing is shuffled, so no row of the future is used to train.

#### `std.ml.k_fold`

```text
std.ml.k_fold(n: Int, k: Int, seed: Int) -> List[(List[Int], List[Int])]
```

The rows `0` to `n - 1` shuffled and cut in `k` folds, as scikit-learn's `KFold(k, shuffle=True)`: for each fold, the training rows and the test rows, each in increasing order, to give to `std.table.take`. The first `n % k` folds have one row more. At least 2 folds and a row for each.

#### `std.ml.logistic_objective`

```text
std.ml.logistic_objective(x: Sparse, y: List[Int], theta: List[Float], classes: Int, c: Float) -> (Float, List[Float])
```

The objective of multinomial logistic regression with an L2 penalty and its gradient, for a solver such as L-BFGS: the mean log loss of the rows of `x` with the labels `y` (0 to `classes - 1`), plus `|W|^2 / (2 c n)`. `theta` holds the weights feature by feature (`features * classes` values), then the `classes` intercepts, which are not penalized. The loop over the rows runs natively; the `learn` package fits LogisticRegression with it.

#### `std.ml.fit_logistic_sgd`

```text
std.ml.fit_logistic_sgd(x: Tensor[f64, N, D], y: Tensor[f64, N], epochs: Int, learning_rate: Float, batch_size: Int, l2: Float) -> LogisticSGDModel
```

Fits L2-regularized logistic regression by deterministic sequential mini-batch SGD over an f64 tensor, with no shuffle, no padding and an unpadded final batch divisor. Stable sigmoid, simultaneous weight/bias update, and pairwise f64 accumulation over contiguous blocks of 128 values (RFC 0050, #634 and #635): reduction dimensions are summed block by block left-to-right and the block totals are combined pairwise, independent of CPU, BLAS and thread count. `epochs >= 0`, `learning_rate > 0`, `batch_size >= 1`, `l2 >= 0`, `D >= 1`, and `y` must contain only 0.0 and 1.0; errors name the kernel and the offending argument. Kernel memory is one `batch_size` f64 error vector plus `D` gradient and weight values, independent of `N`.

#### `std.ml.fit_logistic_sgd_batches`

```text
std.ml.fit_logistic_sgd_batches(batches: Table, y_column: Text, epochs: Int, learning_rate: Float, batch_size: Int, l2: Float) -> LogisticSGDModel
```

The Arrow columnar entry point of the native streaming SGD kernel: all numeric columns except `y_column` are the f64 features in schema order, consumed in deterministic sequential batches of `batch_size` rows with the same update rule and accumulation contract as `std.ml.fit_logistic_sgd`. Column buffers are read directly; kernel memory is bounded by one batch, not by the number of rows.

#### `std.ml.predict_logistic_sgd`

```text
std.ml.predict_logistic_sgd(model: LogisticSGDModel, x: Tensor[f64, N, D]) -> Tensor[f64, N]
```

Probabilities `sigmoid(x @ weights + bias)` from a fitted `LogisticSGDModel`, using the same stable sigmoid and pairwise f64 accumulation contract as training.

#### `std.ml.fit_logistic`

```text
std.ml.fit_logistic(x: Sparse, y: List[Int], classes: Int, c: Float, iterations: Int) -> List[Float]
```

Fits a multinomial logistic head with the same L-BFGS and line search as `learn.linear.fit_logistic`, from zeros and with a tolerance of 1e-6, entirely in native code: the objective, the direction and the optimiser loop all run without the interpreter. `y` holds class numbers from 0 to `classes - 1`, `c` is above 0 and `iterations` is at least 0. The result has the layout of `logistic_objective`: `features * classes` weights, then `classes` intercepts; the arithmetic is that of the interpreted path moved into Rust, so the numbers do not change. A bad label, a wrong number of rows, a non-positive `c` or a negative iteration count is an error that names the kernel and the argument.

#### `std.ml.grow_forest`

```text
std.ml.grow_forest(columns: List[List[Float]], y: List[Float], classes: Int, trees: Int, max_features: Int, max_depth: Int, seed: Int) -> List[(List[Int], List[Float], List[Int], List[Int], List[List[Float]])]
```

The trees of a random forest, grown in native code on every core: the inner loop of the forests of the `learn` package. `columns` has one list per feature; `y` holds the class numbers `0` to `classes - 1`, or the values when `classes` is 0 (regression). The seed of each tree is drawn from `seed` first, and each tree draws a bootstrap sample and, at each node, `max_features` features from its own generator; a node is split at the cut of the best decrease of gini impurity (classes) or squared error (values), half way between two values; `max_depth` 0 has no limit. Each tree is `(feature, threshold, left, right, value)`: node `i` splits on `feature[i]` at `threshold[i]` (`<=` goes to `left[i]`) or is a leaf when `feature[i]` is -1, and `value[i]` is the share of each class or the mean. The forest is the same on any number of cores.

#### `std.ml.squared_hinge_objective`

```text
std.ml.squared_hinge_objective(x: Sparse, y: List[Float], w: List[Float], c: Float) -> (Float, List[Float])
```

The objective of a linear SVM with the squared hinge loss and its gradient: `|w|^2 / 2 + c * sum of max(0, 1 - y (w x + b))^2` for `y` of -1 or 1. `w` has one weight per feature and ends with the intercept `b`, which is penalized like the weights, as LinearSVC's `intercept_scaling=1`. The loop runs natively.

#### `std.ml.lbfgs_direction`

```text
std.ml.lbfgs_direction(g: List[Float], steps: List[List[Float]], changes: List[List[Float]]) -> List[Float]
```

The search direction of L-BFGS for the gradient `g`, from the last steps of the parameters and the changes of the gradient that came with them, oldest first: the two-loop recursion of Nocedal, natively. With no step yet it is minus the gradient, scaled to at most 1 in each part. A solver written in Telvax keeps the steps and does the line search.

#### `std.ml.lda_e_step`

```text
std.ml.lda_e_step(x: Sparse, exp_topic_word: List[Float], topics: Int, prior: Float, start: List[Float]) -> (List[Float], List[Float])
```

The variational E-step of Latent Dirichlet Allocation, as scikit-learn's: for each document of the counts `x`, from its `start` topic weights, at most 100 updates until they change by less than 1e-3 on average. `exp_topic_word` is exp(E[log beta]), one row of words per topic. Gives the topic weights of every document (row after row) and the statistics of every topic, which the M-step multiplies by `exp_topic_word`. The loop runs natively.

#### `std.ml.mae`

```text
std.ml.mae(y_true: List[Float] | Tensor[T, N], y_pred: List[Float] | Tensor[T, N]) -> Float
```

The mean absolute error. Each argument is a list of numbers or a tensor of one dimension (a numeric column, the output of a model); they are as many.

#### `std.ml.mse`

```text
std.ml.mse(y_true, y_pred) -> Float
```

The mean squared error.

#### `std.ml.rmse`

```text
std.ml.rmse(y_true, y_pred) -> Float
```

The square root of the mean squared error.

#### `std.ml.r2`

```text
std.ml.r2(y_true, y_pred) -> Float
```

The coefficient of determination: 1 for a perfect prediction, 0 for one as good as the mean, below 0 for a worse one. For a constant `y_true`, 1 when it is predicted exactly and 0 otherwise, as scikit-learn.

#### `std.ml.accuracy`

```text
std.ml.accuracy(y_true: List[T], y_pred: List[T]) -> Float
```

The share of rows predicted right. The labels are a list or a tensor of one dimension, of any type that prints (a `Text`, an `Int`, a `Bool`).

#### `std.ml.precision`

```text
std.ml.precision(y_true: List[T], y_pred: List[T], average: Text) -> Float
```

Of the rows predicted as a class, the share that are of it, averaged over the classes as `macro` (each class the same), `weighted` (by how many rows each class has) or `micro` (over all the rows). A class never predicted counts 0, as scikit-learn's `zero_division=0`.

#### `std.ml.recall`

```text
std.ml.recall(y_true: List[T], y_pred: List[T], average: Text) -> Float
```

Of the rows of a class, the share predicted as it, averaged as for `precision`.

#### `std.ml.f1`

```text
std.ml.f1(y_true: List[T], y_pred: List[T], average: Text) -> Float
```

The harmonic mean of precision and recall of each class, averaged as for `precision` (`macro` is the macro-F1).

#### `std.ml.confusion_matrix`

```text
std.ml.confusion_matrix(y_true: List[T], y_pred: List[T]) -> (List[Text], List[List[Int]])
```

The classes in order (as numbers when they all are, otherwise as text) and the matrix: row `i`, column `j` counts the rows of class `i` predicted as class `j`.

#### `std.ml.classification_report`

```text
std.ml.classification_report(y_true: List[T], y_pred: List[T]) -> Text
```

The precision, recall, F1 and number of rows of each class, the accuracy and the macro and weighted averages, in the text of scikit-learn's `classification_report`.

#### `std.ml.roc_auc`

```text
std.ml.roc_auc(y_true: List[Bool], scores: List[Float]) -> Float
```

The area under the ROC curve: the chance that a positive row scores above a negative one, ties counting half. It needs both positive and negative rows.

#### `std.ml.log_loss`

```text
std.ml.log_loss(y_true: List[Float], scores: List[Float]) -> Float
```

Binary log loss of probabilities, with both classes and probabilities clamped away from 0 and 1. Use it on the output of `GBDT.predict_proba`.

#### `std.ml.GBDT.fit`

```text
std.ml.GBDT.fit(x: Tensor[f32, N, D], y: Tensor[f32, N], objective: Text, params: Map[Text, Float], seed: Int) -> GBDT
```

Fits a histogram gradient booster on training rows only. `objective` is `binary`, `multiclass` or `regression`. The numeric parameters are `n_estimators`, `learning_rate`, `max_depth`, `min_child_weight`, `min_data_in_leaf`, `reg_lambda`, `gamma` and `max_bins`; unspecified ones use LightGBM-like defaults. The same seed gives the same trees.

#### `std.ml.GBDT.fit_valid`

```text
std.ml.GBDT.fit_valid(x: Tensor[f32, N, D], y: Tensor[f32, N], vx: Tensor[f32, M, D], vy: Tensor[f32, M], objective: Text, params: Map[Text, Float], seed: Int) -> GBDT
```

Like `fit`, with a validation split for early stopping. Put `early_stopping_rounds` in `params`: training stops after that many rounds without a better validation log loss (or RMSE for regression), and trees after the best iteration are discarded.

#### `std.ml.GBDT.predict`

```text
std.ml.GBDT.predict(model: GBDT, x: Tensor[f32, N, D]) -> Tensor[f32, N]
```

Predicted probabilities for binary, class labels for multiclass, values for regression. `model.predict(x)` is the same call.

#### `std.ml.GBDT.predict_proba`

```text
std.ml.GBDT.predict_proba(model: GBDT, x: Tensor[f32, N, D]) -> Tensor[f32, ..]
```

Class probabilities: `[N]` for binary and `[N, C]` for multiclass. Annotate the result tensor to check its shape. Not available for regression.

#### `std.ml.Scaler.fit`

```text
std.ml.Scaler.fit(values: List[Float]) -> Scaler
```

Learns the mean and the standard deviation of the training values.

#### `std.ml.LabelEncoder.fit`

```text
std.ml.LabelEncoder.fit(values: List[Text]) -> LabelEncoder
```

Learns the classes of the training values, in order; a class becomes its position.

#### `std.ml.Features.fit`

```text
std.ml.Features.fit(train: Table[Row], target: Text, numeric: List[Text], categorical: List[Text]) -> Features
```

Learns, from the training rows only, how a row becomes the input of a model: each `numeric` column standardized with its training mean and deviation (a `Date` or `Timestamp` as seconds since 1970, a `Bool` as 1 or 0), then each `categorical` column one-hot with its training classes. `target` names the column the model predicts; giving it as a feature is an error, since the model would read its answer. A column with missing values is an error.

#### `std.ml.medoid`

```text
std.ml.medoid(points: Tensor[f64, N, D], weights: Tensor[f64, N]) -> List[Float]
```

The point minimizing `sum_j weights[j] * ||points[i] - points[j]||`, computed in a fused `O(N² D)` kernel with `O(N)` scratch using the symmetry of Euclidean distance.

#### `std.ml.kmeans`

```text
std.ml.kmeans(x: Tensor[f64, N, D], k: Int, seed?: Int, n_init?: Int) -> (Tensor[i64, N], Tensor[f64, k, D], Float)
```

K-means with k-means++ seeding compatible with `np.random.RandomState(seed)` and Lloyd iterations: gives `(labels, centers, inertia)`. `seed` defaults to 42 and `n_init` to 1.

#### `std.ml.kmeans_probabilities`

```text
std.ml.kmeans_probabilities(x: Tensor[f64, N, D], centers: Tensor[f64, k, D], labels: Tensor[i64, N]) -> List[Float]
```

Per-sample confidence proxy `1 - ||x_i - c[labels_i]|| / max_dist`, as the reference `KMeansWrapper.fit` implementation computes it.

#### `std.ml.silhouette_score`

```text
std.ml.silhouette_score(x: Tensor[f64, N, D], labels: Tensor[i64, N]) -> Float
```

Mean silhouette coefficient over Euclidean distances. Returns `-1` when there is only one cluster or one point per cluster, as `safe_silhouette` does.

#### `std.ml.silhouette_precomputed`

```text
std.ml.silhouette_precomputed(distances: Tensor[f64, N, N], labels: Tensor[i64, N]) -> Float
```

Mean silhouette coefficient over an already computed `[N, N]` distance matrix, so selecting `k` reuses the distances.

#### `std.ml.mmr`

```text
std.ml.mmr(docs: Tensor[f64, N, D], query: Tensor[f64, D], lambda: Float, top_k: Int) -> List[Int]
```

Maximum Marginal Relevance over cosine similarities: greedily selects `top_k` document indices balancing relevance to `query` against redundancy with documents already selected (`lambda` in `[0, 1]`).

#### `std.ml.hdbscan`

```text
std.ml.hdbscan(x: Tensor[f64, N, D], min_cluster_size: Int, metric?: Text) -> Tensor[i64, N]
```

Density-based clustering via mutual-reachability MST and an excess-of-mass cluster selection; returns cluster ids with `-1` for noise. `metric` is `"euclidean"` (default) or `"cosine"`.

#### `std.ml.umap`

```text
std.ml.umap(x: Tensor[f64, N, D], n_components: Int, n_neighbors?: Int, seed?: Int) -> Tensor[f64, N, n_components]
```

Dimensionality reduction via a fuzzy simplicial set and deterministic SGD optimisation, matching the UMAP parameters used by BERTopic (cosine distance, `min_dist=0.1`).

#### `std.ml.ttest_ind`

```text
std.ml.ttest_ind(a: Tensor[f64, N], b: Tensor[f64, M]) -> (Float, Float)
```

Welch two-sample t-test returning `(t_statistic, two_sided_p_value)` over two rank-1 samples.

#### `std.ml.cfa_loadings`

```text
std.ml.cfa_loadings(x: Tensor[f64, N, D], names: List[Text], spec: Text) -> (Tensor[f64, D, F], List[Text])
```

Confirmatory Factor Analysis (SEM/AFC) by maximum likelihood, compatible with `semopy.Model("f =~ x1 + x2 + ...").fit(df)`: the first loading of each factor is fixed to 1, factor variances/covariances and residual variances are free. Returns `(loadings, factor_names)`; normalize with `abs(loadings) / sum(abs(loadings))` as `ad012` does.

### `nn`

Training small networks on `Tensor[f32, ..]`: a reverse-mode tape, layers, losses, SGD and Adam. Shapes are checked before the program runs; a trained model is a tuple of tensors that `std.model` can save.

#### `std.nn.Tape.new`

```text
std.nn.Tape.new() -> Tape
```

A fresh recording for one training step. Create one inside the loop: its nodes and gradients are dropped at the end of the iteration.

#### `std.nn.bind`

```text
std.nn.bind(tape: Tape, name: Text, value: Tensor[f32, ..]) -> Tensor[f32, ..]
```

Registers a parameter under `name`, so `backward` accumulates its gradient and an optimizer can update it. Returns the tensor unchanged.

#### `std.nn.init`

```text
std.nn.init(seed: Int, salt: Int) -> Tensor[f32, ..]
```

Deterministic initial weights of the annotated shape, from xoshiro256** seeded with `(seed, salt)` and scaled by the fan-in. The same seed and salt always give the same tensor.

#### `std.nn.linear`

```text
std.nn.linear(tape: Tape, x: Tensor[f32, N, I], weight: Tensor[f32, I, O], bias: Tensor[f32, O]) -> Tensor[f32, N, O]
```

The Linear layer: `x @ weight + bias`. The inner dimension of the weight must be the number of columns of `x`; the bias must have the output shape. Both operands are recorded.

#### `std.nn.add`

```text
std.nn.add(tape: Tape, a: Tensor[f32, ..], b: Tensor[f32, ..]) -> Tensor[f32, ..]
```

Elementwise sum, recorded for autodiff. The two shapes must agree.

#### `std.nn.sub`

```text
std.nn.sub(tape: Tape, a: Tensor[f32, ..], b: Tensor[f32, ..]) -> Tensor[f32, ..]
```

Elementwise difference, recorded for autodiff.

#### `std.nn.mul`

```text
std.nn.mul(tape: Tape, a: Tensor[f32, ..], b: Tensor[f32, ..]) -> Tensor[f32, ..]
```

Elementwise product, recorded for autodiff.

#### `std.nn.matmul`

```text
std.nn.matmul(tape: Tape, a: Tensor[f32, M, K], b: Tensor[f32, K, N]) -> Tensor[f32, M, N]
```

Matrix product, recorded for autodiff. `[M, K] x [K]` is allowed too.

#### `std.nn.scale`

```text
std.nn.scale(tape: Tape, a: Tensor[f32, ..], factor: Float) -> Tensor[f32, ..]
```

Multiplies every element by a constant, recording the operation.

#### `std.nn.relu`

```text
std.nn.relu(tape: Tape, a: Tensor[f32, ..]) -> Tensor[f32, ..]
```

Rectified linear activation, recorded for autodiff.

#### `std.nn.sigmoid`

```text
std.nn.sigmoid(tape: Tape, a: Tensor[f32, ..]) -> Tensor[f32, ..]
```

Logistic activation, recorded for autodiff.

#### `std.nn.tanh`

```text
std.nn.tanh(tape: Tape, a: Tensor[f32, ..]) -> Tensor[f32, ..]
```

Hyperbolic tangent activation, recorded for autodiff.

#### `std.nn.softmax`

```text
std.nn.softmax(tape: Tape, a: Tensor[f32, ..]) -> Tensor[f32, ..]
```

Softmax over the last axis, recorded with its Jacobian-vector product.

#### `std.nn.sum`

```text
std.nn.sum(tape: Tape, a: Tensor[f32, ..]) -> Tensor[f32, 1]
```

Sums all elements into a scalar tensor; its gradient broadcasts back.

#### `std.nn.mean`

```text
std.nn.mean(tape: Tape, a: Tensor[f32, ..]) -> Tensor[f32, 1]
```

Averages all elements into a scalar tensor.

#### `std.nn.mse`

```text
std.nn.mse(tape: Tape, prediction: Tensor[f32, ..], target: Tensor[f32, ..]) -> Tensor[f32, 1]
```

Mean squared error, reduced to a scalar and recorded for autodiff.

#### `std.nn.bce`

```text
std.nn.bce(tape: Tape, probability: Tensor[f32, ..], target: Tensor[f32, ..]) -> Tensor[f32, 1]
```

Binary cross entropy from probabilities in (0, 1), clamped for numerical stability.

#### `std.nn.cross_entropy`

```text
std.nn.cross_entropy(tape: Tape, logits: Tensor[f32, N, C], labels: Tensor[f32, N]) -> Tensor[f32, 1]
```

Softmax cross entropy from logits and class indices, recorded for autodiff.

#### `std.nn.backward`

```text
std.nn.backward(tape: Tape, loss: Tensor[f32, 1], retain_graph: Bool = false, accumulate: Bool = false, scale: Float = 1.0) -> Grads
```

Runs the reverse pass and stores one gradient per parameter name. The loss must have been computed on this tape.

#### `std.nn.grad`

```text
std.nn.grad(grads: Grads, name: Text) -> Tensor[f32, ..]
```

A gradient by parameter name, with the shape from the annotated result. `grads.get(name)` is the same call without a shape check.

#### `std.nn.param`

```text
std.nn.param(tape: Tape, name: Text) -> Tensor[f32, ..]
```

The current value of a parameter after `step`, with the shape from the annotated result. Use it to carry weights into the next loop iteration.

#### `std.nn.SGD.new`

```text
std.nn.SGD.new(learning_rate: Float) -> SGD
```

Plain stochastic gradient descent: `parameter -= learning_rate * gradient`.

#### `std.nn.Adam.new`

```text
std.nn.Adam.new(learning_rate: Float, beta1: Float, beta2: Float, epsilon: Float) -> Adam
```

Adam with bias correction. Moments are kept in the optimizer, so a fresh tape does not reset them. `beta1` and `beta2` must be in [0, 1) and `epsilon` positive.

#### `std.nn.step`

```text
std.nn.step(optimizer: SGD | Adam, tape: Tape, t: Int? = None, accumulator: Accumulator? = None) -> StepReport
```

Applies the gradients of the last `backward` to the parameters of `tape`. `optimizer.step(tape)` is the same call.

### `sparse`

`Sparse`, a matrix of `f32` where only the values that are not zero are stored (compressed sparse rows), for text features and other wide data.

#### `std.sparse.from_rows`

```text
std.sparse.from_rows(rows: List[List[(Int, Float)]], cols: Int) -> Sparse
```

A matrix with one row per item of `rows`, each a list of `(column, value)` in any order, and `cols` columns. Values given twice for one place are added; zeros are not stored. A column from `cols` on is an error.

#### `std.sparse.from_triplets`

```text
std.sparse.from_triplets(rows: Int, cols: Int, triplets: List[(Int, Int, Float)]) -> Sparse
```

A `rows` by `cols` matrix from `(row, column, value)` in any order. Values given twice for one place are added; a place outside the matrix is an error.

#### `std.sparse.from_dense`

```text
std.sparse.from_dense(t: Tensor[T, R, C]) -> Sparse
```

The values of a tensor of 2 dimensions that are not zero, as `f32`.

### `vecstore`

`VecStore[D, Row]`, a local store of `f32` vectors of dimension `D` with a struct of scalar fields as metadata. Insert, search top-k with an optional metadata filter, remove by id, and save to / load from a safetensors file. It needs no remote service and no capability to be built or queried.

#### `std.vecstore.new`

```text
std.vecstore.new(dim: Int, metric: Text) -> VecStore[D, Row]
```

An empty local store of `f32` vectors of dimension `dim`. `metric` is `cosine`, `dot` or `l2`. The dimension and the metadata row type come from the annotation: `let store: VecStore[768, Doc] = std.vecstore.new(768, "cosine")`. Both `store.dim()` and `store.metric()` can be read back. Needs no capability.

#### `std.vecstore.insert`

```text
std.vecstore.insert(store: VecStore[D, Row], vector: Tensor[f32, D], metadata: Row) -> u64
```

Adds one vector and its metadata, and gives the id to `remove`. The vector must have the store's dimension and the metadata must be the row type of the annotation, checked before the program runs. Insertion order breaks ties in a search.

#### `std.vecstore.remove`

```text
std.vecstore.remove(store: VecStore[D, Row], id: u64) -> Bool
```

Removes the row with this id, if it is there, and says whether one was removed.

#### `std.vecstore.len`

```text
std.vecstore.len(store: VecStore[D, Row]) -> u64
```

How many vectors the store holds.

#### `std.vecstore.metric`

```text
std.vecstore.metric(store: VecStore[D, Row]) -> Text
```

The similarity of the store: `cosine`, `dot` or `l2`.

#### `std.vecstore.dim`

```text
std.vecstore.dim(store: VecStore[D, Row]) -> u64
```

The declared dimension of the vectors.

#### `std.vecstore.search`

```text
std.vecstore.search(store: VecStore[D, Row], query: Tensor[f32, D], k: Int) -> List[(f32, Row)]
std.vecstore.search(store: VecStore[D, Row], query: Tensor[f32, D], k: Int, filter: (Row) -> Bool) -> List[(f32, Row)]
```

The `k` most similar rows, highest score first, as `(score, metadata)` pairs. `filter` keeps only the rows for which it is true. Scores use the store's similarity: cosine and dot are larger when closer, `l2` is the negative distance so it is larger when closer too. Equal scores keep insertion order, so the result is deterministic. Needs no capability.

#### `std.vecstore.save`

```text
std.vecstore.save(store: VecStore[D, Row], path: Text) -> Result[(), Text]
```

Writes the vectors as an `F32` tensor named `vectors` in a safetensors file; the dimension, similarity, row type and metadata rows are in its `__metadata__`. Needs `fs.write`.

#### `std.vecstore.load`

```text
std.vecstore.load(path: Text) -> Result[VecStore[D, Row], Text]
```

Reads a file written by `save` as the type in the annotation: `let s: Result[VecStore[768, Doc], Text] = std.vecstore.load(path)`. A file of another format, a newer version or a bad shape is an `Err` that says why. The file holds data only: nothing in it is run. Needs `fs.read`.

#### `std.vecstore.cosine`

```text
std.vecstore.cosine(a: Tensor[f32, D], b: Tensor[f32, D]) -> f32
```

Cosine similarity of two vectors, from -1 to 1. A zero vector has similarity 0 with everything. The two dimensions must agree.

#### `std.vecstore.dot`

```text
std.vecstore.dot(a: Tensor[f32, D], b: Tensor[f32, D]) -> f32
```

Dot product of two vectors of the same dimension. The two dimensions must agree.

#### `std.vecstore.l2`

```text
std.vecstore.l2(a: Tensor[f32, D], b: Tensor[f32, D]) -> f32
```

Negative Euclidean distance, so a larger value means the vectors are closer and the result sorts like `cosine` and `dot`. The two dimensions must agree.

#### `std.vecstore.embed`

```text
std.vecstore.embed(text: Text) -> Tensor[f32, 768]
```

The offline stand-in embedder: a deterministic, L2-normalised bag of hashed lowercase words from the same function the RAG tests use. Texts that share words get a higher cosine similarity. With a real model, call `OllamaEmbedder.embed(text)` instead and pass its vector to the store. Needs no capability.

### `io`

Writing to the standard output and the standard error, and reading the standard input.

#### `std.io.print`

```text
std.io.print(values: T...)
```

Shows the values as text, separated by spaces, and writes them to the standard output without a new line.

#### `std.io.println`

```text
std.io.println(values: T...)
```

Shows any number of values as text, separated by spaces, and writes them with a new line. This is the `print` that needs no `std.` prefix.

#### `std.io.read_stdin`

```text
std.io.read_stdin() -> Result[Text, Text]
```

Everything that comes on the standard input, until it ends, as text: a command that reads what is piped into it (`echo text | telvax run app.tvx`). An input that is not UTF-8 is an `Err`.

#### `std.io.read_line`

```text
std.io.read_line() -> Text
```

One line from the standard input, without its line break; an empty text when the input has ended. For an interactive prompt, unlike `read_stdin`, it does not wait for the whole input to end.

#### `std.io.eprint`

```text
std.io.eprint(text: Text)
```

Writes the text to the standard error, without a new line.

#### `std.io.eprintln`

```text
std.io.eprintln(text: Text)
```

Writes the text and a new line to the standard error. Errors and diagnostics belong there, not on the standard output.

#### `std.io.is_terminal`

```text
std.io.is_terminal() -> Bool
```

Whether the standard output is a terminal, so a program can choose between a prompt and a format that another program reads.

### `fs`

Files. Needs the `fs.read` / `fs.write` permission.

#### `std.fs.read`

```text
std.fs.read(path: Text) -> Result[Text, Text]
```

The content of a file as text, or the reason it could not be read. Needs `fs.read`.

#### `std.fs.embed`

```text
std.fs.embed(path: Text) -> Text
```

The content of a file, read when the program is built and kept inside it. The path is a text literal, relative to the directory of the main file. Needs no capability.

#### `std.fs.write`

```text
std.fs.write(path: Text, text: Text) -> Result[(), Text]
```

Writes a text to a file, replacing it. Needs `fs.write`.

#### `std.fs.exists`

```text
std.fs.exists(path: Text) -> Bool
```

Whether the path exists. Needs `fs.read`.

#### `std.fs.create_dir`

```text
std.fs.create_dir(path: Text) -> Result[(), Text]
```

Creates a directory and the ones above it that are missing. It is not an error when the directory already exists. Needs `fs.write`.

#### `std.fs.list_dir`

```text
std.fs.list_dir(path: Text) -> Result[List[Text], Text]
```

The names of what is in a directory (files and directories, not the path), in alphabetical order, or the reason it could not be read. Needs `fs.read`.

#### `std.fs.walk`

```text
std.fs.walk(path: Text) -> Result[List[Text], Text]
```

The files under a directory, at any depth, as paths that start with `path`, in alphabetical order. Directories are not listed, only the files in them. Needs `fs.read`.

#### `std.fs.remove`

```text
std.fs.remove(path: Text) -> Result[(), Text]
```

Removes a file or an empty directory. A directory with something in it is an error, so it never removes a tree. Needs `fs.write`.

#### `std.fs.copy`

```text
std.fs.copy(from: Text, to: Text) -> Result[(), Text]
```

Copies a file to `to`, replacing it. The directory of `to` must exist. Needs `fs.read` and `fs.write`.

#### `std.fs.rename`

```text
std.fs.rename(from: Text, to: Text) -> Result[(), Text]
```

Moves or renames a file or a directory to `to`, replacing what is there. The directories above `to` must exist. Needs `fs.write`.

#### `std.fs.size`

```text
std.fs.size(path: Text) -> Result[u64, Text]
```

The size of a file in bytes, or the reason it could not be read. Needs `fs.read`.

#### `std.fs.modified`

```text
std.fs.modified(path: Text) -> Result[Float, Text]
```

When the file was last changed, as seconds since the Unix epoch (UTC), or the reason it could not be read. Needs `fs.read`.

#### `std.fs.is_dir`

```text
std.fs.is_dir(path: Text) -> Bool
```

Whether the path is a directory. A path that does not exist gives `False`. Needs `fs.read`.

#### `std.fs.permissions`

```text
std.fs.permissions(path: Text) -> Result[Text, Text]
```

The permissions of a file as three octal digits (for example `"644"`) on Unix, and `"writable"` or `"read-only"` elsewhere, or the reason it could not be read. Needs `fs.read`.

#### `std.fs.temp_dir`

```text
std.fs.temp_dir() -> Result[Text, Text]
```

A fresh empty directory under the system's temporary directory, as a path with `/` separators. It and everything in it are removed when the program exits. Needs `fs.write`.

#### `std.fs.temp_file`

```text
std.fs.temp_file() -> Result[Text, Text]
```

The path of an empty file in a fresh temporary directory, removed with it when the program exits. Needs `fs.write`.

#### `std.fs.read_lines`

```text
std.fs.read_lines(path: Text) -> Result[List[Text], Text]
```

The lines of a file without their line breaks, or the reason it could not be read. A final empty line after a trailing newline is not a line. Needs `fs.read`.

#### `std.fs.append`

```text
std.fs.append(path: Text, text: Text) -> Result[(), Text]
```

Adds `text` at the end of a file, creating it when it does not exist. Needs `fs.write`.

#### `std.fs.glob`

```text
std.fs.glob(pattern: Text) -> Result[List[Text], Text]
```

The files and directories whose path matches `pattern`, in alphabetical order. `*` and `?` match inside one path part; `**` crosses parts. A pattern with no wildcards that does not exist gives an empty list. A path is written with `/` on every system. Needs `fs.read`.

#### `std.fs.read_bytes`

```text
std.fs.read_bytes(path: Text) -> Result[Bytes, Text]
```

The content of a file as bytes, whatever it holds, or the reason it could not be read. Needs `fs.read`.

#### `std.fs.write_bytes`

```text
std.fs.write_bytes(path: Text, data: Bytes) -> Result[(), Text]
```

Writes the bytes to a file, replacing it. Needs `fs.write`.

### `path`

Paths as text: join, split and compare them. They only read the text, never the disk, and need no permission. A path is read as the operating system does (`/` on Linux and macOS).

#### `std.path.join`

```text
std.path.join(path: Text, part: Text) -> Text
```

`part` added to `path` with one `/` between them. `std.path` writes `/` on every system, Windows included (which reads it), so a program gives the same paths everywhere. When `part` is an absolute path, it replaces `path`. Join more than two with `join(join(a, b), c)`.

#### `std.path.parent`

```text
std.path.parent(path: Text) -> Text?
```

The path without its last part: `parent("a/b.txt")` is `"a"` and `parent("b.txt")` is `""`. A root (`"/"`) or an empty path has none, so `None`.

#### `std.path.file_name`

```text
std.path.file_name(path: Text) -> Text?
```

The last part of the path: `file_name("a/b.txt")` is `"b.txt"`. `None` when the path ends in `..` or is a root or empty.

#### `std.path.extension`

```text
std.path.extension(path: Text) -> Text?
```

The extension of the last part, without the dot: `extension("a/b.tar.gz")` is `"gz"`. `None` when it has none, as for `"a/b"` and `".hidden"`.

#### `std.path.relative`

```text
std.path.relative(path: Text, base: Text) -> Text?
```

`path` seen from `base`: `relative("a/b/c.txt", "a")` is `"b/c.txt"`. `None` when `path` is not under `base`. It compares parts, not characters, so `"ab/c"` is not under `"a"`, and it never reads the disk.

#### `std.path.absolute`

```text
std.path.absolute(path: Text) -> Text
```

`path` seen from the current directory when it is relative, with `.` and `..` resolved. It never checks that the path exists and needs no capability.

#### `std.path.normalize`

```text
std.path.normalize(path: Text) -> Text
```

The path with `.` parts dropped and `..` resolved where it can be. It only reads the text, never the disk, and needs no capability.

#### `std.path.is_absolute`

```text
std.path.is_absolute(path: Text) -> Bool
```

Whether the path starts at a root (a `/` on Unix, a drive on Windows). It needs no capability.

#### `std.path.stem`

```text
std.path.stem(path: Text) -> Text?
```

The last part without its extension: `stem("a/b.tar.gz")` is `"b.tar"`. `None` when there is no file name.

#### `std.path.with_extension`

```text
std.path.with_extension(path: Text, extension: Text) -> Text
```

The path with the extension of its last part replaced: `with_extension("a/b.txt", "csv")` is `"a/b.csv"`. An empty `extension` removes it.

### `env`

Environment variables (`get`, which needs the `env` permission) and the words given to the program on the command line (`args`).

#### `std.env.args`

```text
std.env.args() -> List[Text]
```

The words after the function name in `telvax run app.tvx main ...`, as they were written (the flags that `run` itself reads, such as `--allow`, are not in the list). It is empty when the program is not started by `telvax run`. Needs no permission.

#### `std.env.get`

```text
std.env.get(name: Text) -> Text?
```

The value of an environment variable, or `None` if it is not set. Needs `env`.

#### `std.env.set`

```text
std.env.set(name: Text, value: Text)
```

Sets a variable for this program: later calls to `std.env.get(name)` in the same program see `value`. It does not change the environment of the process that started the program (that is not safe when other threads are running), and the value is gone when the program ends. Needs `env`.

#### `std.env.live`

```text
std.env.live() -> Bool
```

Whether the program runs against the real services (`--live`, or `TELVAX_LIVE=1` for a binary of `telvax build`) and not their offline stand-ins: a program can check a key as soon as it gets one, or say on its page which mode it is in. Needs no capability.

### `process`

The working directory and running other programs. The functions that start programs need the `process` capability and are refused in a service.

#### `std.process.exit`

```text
std.process.exit(code: Int) -> Never
```

Ends the program at once with the status `code`, from 0 to 255 (0 is success). The output written so far is flushed. It does not return, so it can end any branch. A `main` that returns an `Err` ends the program with status 1 and the error on the standard error without it.

#### `std.process.cwd`

```text
std.process.cwd() -> Text
```

The working directory as an absolute path with `/` separators. Needs no capability.

#### `std.process.run`

```text
std.process.run(command: Text, args: List[Text]) -> Result[(Int, Text, Text), Text]
```

Runs another program and waits for it. The result is `(status, stdout, stderr)`; the streams are text even when the program wrote bytes (invalid UTF-8 becomes the replacement character). A command that cannot be started gives an `Err`. A command that exits with a non-zero status is still `Ok` with that status. `telvax serve` and the playground refuse it with an error: a service cannot let a request start a program on the host. Needs `process`.

#### `std.process.run_with`

```text
std.process.run_with(command: Text, args: List[Text], input: Text, timeout_seconds: Float) -> Result[(Int, Text, Text), Text]
```

Like `std.process.run`, but sends `input` to the child's standard input and kills it when it has not finished in `timeout_seconds`. A timeout is an `Err` with that reason. Needs `process`.

### `bytes`

`Bytes`: a sequence of bytes that does not change, for a file of any kind, a hash or a body. Made from a `Text` here, read from a file by `std.fs.read_bytes`, or by `std.encoding` and `std.crypto`.

#### `std.bytes.from_text`

```text
std.bytes.from_text(text: Text) -> Bytes
```

The UTF-8 bytes of a text. `to_text` is the way back.

#### `std.bytes.from_floats`

```text
std.bytes.from_floats(values: List[Float] | Tensor[f64, ..] | Tensor[f32, ..]) -> Bytes
```

The little-endian IEEE-754 float64 bytes of a Float, List[Float], nested List[List[Float]] or f64/f32 Tensor, flattened in row-major order with no per-element boxing: `-0.0`, infinities and NaN keep their bit patterns. Nulls and non-float values are errors. Use `std.math.round_to` for NumPy-style 1e-9 rounding of predictions before hashing.

### `encoding`

Bytes as text and back: hexadecimal and base64.

#### `std.encoding.hex`

```text
std.encoding.hex(data: Bytes) -> Text
```

The bytes as lower case hexadecimal, two digits for each byte: `hex(from_text("hi"))` is `"6869"`.

#### `std.encoding.from_hex`

```text
std.encoding.from_hex(text: Text) -> Result[Bytes, Text]
```

The bytes of hexadecimal text, in either case. An odd number of digits or a character that is not a digit is an error that says where.

#### `std.encoding.base64`

```text
std.encoding.base64(data: Bytes) -> Text
```

The bytes as base64 with the standard alphabet and `=` padding (RFC 4648): `base64(from_text("foo"))` is `"Zm9v"`.

#### `std.encoding.from_base64`

```text
std.encoding.from_base64(text: Text) -> Result[Bytes, Text]
```

The bytes of base64 text with the standard alphabet and the padding. It is strict: a line break, a space, a missing or misplaced `=` or a character outside the alphabet is an error.

### `crypto`

Hashes on `Bytes`. They need no capability. For a `Text`, make the bytes with `std.bytes.from_text`.

#### `std.crypto.sha256`

```text
std.crypto.sha256(data: Bytes) -> Bytes
```

The SHA-256 digest of the bytes, 32 bytes long. Use `std.encoding.hex` to write it as text. It is a hash, not a way to store a password.

#### `std.crypto.hmac_sha256`

```text
std.crypto.hmac_sha256(key: Bytes, data: Bytes) -> Bytes
```

The HMAC-SHA256 (RFC 2104) of `data` with `key`, 32 bytes long. The result is `Bytes`, so it can be the key of the next step, as a request signature needs.

#### `std.crypto.rsa_sign_jwt`

```text
std.crypto.rsa_sign_jwt(private_key_pem: Text, header_json: Text, claims_json: Text) -> Result[Text, Text]
```

Signs a JWT with RS256 (PKCS#1 v1.5, SHA-256) using a PKCS#8 PEM private key and returns the compact base64url `header.claims.signature` token (SharePoint Graph / OIDC client assertions).

### `plot`

Charts as SVG text: give the data and a title, get the image, and write it with `std.fs.write`. The same call gives the same text.

#### `std.plot.bar`

```text
std.plot.bar(labels: List[Text], values: List[Float], title: Text) -> Text
```

A bar chart: one bar for each label, with a grid and the numbers of the vertical axis, 640 by 400. `labels` and `values` have the same length and `values` are finite numbers (a negative one hangs below the zero line); a label longer than 10 characters is cut for the axis. An empty list is an error.

#### `std.plot.line`

```text
std.plot.line(xs: List[Float], ys: List[Float], title: Text) -> Text
```

One series as a line, `ys` against `xs`, with a marker on each point when there are 60 or fewer. The points are joined in the order of `xs`. For dates, use the seconds of a time. `xs` and `ys` have the same length and are finite numbers. An empty list is an error.

#### `std.plot.lines`

```text
std.plot.lines(xs: List[Float], series: Map[Text, List[Float]], title: Text) -> Text
```

Several series against the same `xs`, each in its own color, with a legend of their names; the series are drawn in the order of their names. Each series has as many values as `xs`. The daily average of two scores, for instance: `lines(days, {"textblob": a, "vader": b}, "Sentiment")`.

#### `std.plot.density`

```text
std.plot.density(values: List[Float], bins: Int, title: Text) -> Text
```

A histogram scaled so that its area is 1, with the kernel density estimate drawn over it: a Gaussian kernel with the bandwidth of Scott's rule (the standard deviation times `n^(-1/5)`), as seaborn's `histplot(kde=True)` and SciPy's `gaussian_kde` use by default. `bins` from 1 to 1000.

#### `std.plot.box`

```text
std.plot.box(groups: Map[Text, List[Float]], title: Text) -> Text
```

A box plot for each group, in the order of their names: the box from the first to the third quartile (linear interpolation, as NumPy's default), a line at the median, whiskers to the furthest values within 1.5 times the height of the box (Tukey), and the values beyond them as circles. Every group needs a value.

#### `std.plot.scatter`

```text
std.plot.scatter(xs: List[Float], ys: List[Float], groups: List[Text], title: Text) -> Text
```

A point at each `(xs[i], ys[i])`. `groups` gives each point its group, as seaborn's `hue`: each group gets its own color and a line of the legend, in the order of their names. An empty `groups` draws every point in one color, with no legend. `xs`, `ys` and a non-empty `groups` have the same length. Petal length against width by species, for instance: `scatter(t.petal_length, t.petal_width, t.species, "Petals")`.

#### `std.plot.axis_titles`

```text
std.plot.axis_titles(svg: Text, x: Text, y: Text) -> Text
```

A chart of `std.plot` with a title under the horizontal axis and one beside the vertical axis: `axis_titles(bar(...), "region", "sales")`. An empty title is left out.

#### `std.plot.histogram`

```text
std.plot.histogram(values: List[Float], bins: Int, title: Text) -> Text
```

How the `values` are spread: `bins` bars (from 1 to 1000) of equal width between the smallest value and the largest, each as high as the number of values in it; the largest value is in the last bar. The values are finite numbers and there is at least one.

### `metrics`

Evaluation metrics over numeric columns (`auc`, `f1`, `log_loss`), plus counters the program makes, listed by the server's `/metrics`.

#### `std.metrics.count`

```text
std.metrics.count(name: Text, labels: Map[Text, Text] = {}, by: Int = 1)
```

Adds `by` (1 if left out) to the counter called `name`. The server lists it in `/metrics` when it runs with `--metrics`, under its own name with its own `# TYPE`: `name`, or `name{label="value"}` with labels, so `std.metrics.count("jobs_total", {"status": "done"})` is `jobs_total{status="done"}`. A name is letters, digits, `_` and `:` and does not start with a digit (anything else is an error, because `/metrics` lists the name as it is), label names the same without `:`; at most 1,000 label sets per name. Needs no capability.

#### `std.metrics.set`

```text
std.metrics.set(name: Text, value: Float, labels: Map[Text, Text] = {})
```

Sets the gauge called `name` to `value`, an `Int` or a `Float`: a number that goes up and down, such as the entries of a cache. The last call wins. The server lists it in `/metrics` when it runs with `--metrics`, under its own name with `# TYPE name gauge`: `name value`, or `name{label="value"} value` with labels. A value that is not finite is listed as `NaN`, `+Inf` or `-Inf`. The name and the labels follow the rules of `std.metrics.count`, with at most 1,000 label sets per name, and a name is a counter or a gauge, not both (using one for the other is an error). Needs no capability.

#### `std.metrics.auc`

```text
std.metrics.auc(scores: List[Float] | Tensor[f64, N], labels: List[Int] | Tensor[i64, N]) -> Float
```

Rank-based ROC AUC with average ranks for ties, matching scikit-learn's `roc_auc_score`. Scores order with `-0.0 == 0.0` and NaN last; a single-class input gives `0.5`.

#### `std.metrics.rank_sum`

```text
std.metrics.rank_sum(scores: List[Float] | Tensor[f64, N], labels: List[Int] | Tensor[i64, N]) -> Float
```

Sum of the average ranks of the positive labels, with the minimum positive rank sum `pos * (pos + 1) / 2` subtracted. `auc` divides this by `pos * neg`.

#### `std.metrics.f1`

```text
std.metrics.f1(scores: List[Float] | Tensor[f64, N], labels: List[Int] | Tensor[i64, N], threshold: Float = 0.5) -> Float
```

Binary F1 of `scores >= threshold` against 0/1 `labels`: `2 * tp / (2 * tp + fp + fn)`, or `0.0` when there are no positive predictions or labels.

#### `std.metrics.log_loss`

```text
std.metrics.log_loss(probabilities: List[Float] | Tensor[f64, N], labels: List[Int] | Tensor[i64, N]) -> Float
```

Binary log loss of probabilities against 0/1 `labels`, with probabilities clipped to `[1e-15, 1 - 1e-15]` and deterministic pairwise-128 summation.

### `log`

Log lines in the format and at the level of `telvax serve`.

#### `std.log.debug`

```text
std.log.debug(message: Text, fields: Map[Text, Text] = {})
```

Writes a line at the level `debug`, for what helps while a program is being written. The line goes to the standard error. With `--log-format json` it is `{"ts": ..., "level": ..., "message": ..., <fields>}`; otherwise (and under `telvax run` and `telvax test`) it is `level message key=value`. A field called `ts`, `level` or `message` is left out. Inside a request of `telvax serve` the line also has the `trace_id` of the request and its `request_id`, unless the fields have their own. A line below `--log-level` (`info` by default) is not written. Needs no capability.

#### `std.log.info`

```text
std.log.info(message: Text, fields: Map[Text, Text] = {})
```

Writes a line at the level `info`, for what happened in the normal way. The line goes to the standard error. With `--log-format json` it is `{"ts": ..., "level": ..., "message": ..., <fields>}`; otherwise (and under `telvax run` and `telvax test`) it is `level message key=value`. A field called `ts`, `level` or `message` is left out. Inside a request of `telvax serve` the line also has the `trace_id` of the request and its `request_id`, unless the fields have their own. A line below `--log-level` (`info` by default) is not written. Needs no capability.

#### `std.log.warn`

```text
std.log.warn(message: Text, fields: Map[Text, Text] = {})
```

Writes a line at the level `warn`, for what went wrong but did not stop the work. The line goes to the standard error. With `--log-format json` it is `{"ts": ..., "level": ..., "message": ..., <fields>}`; otherwise (and under `telvax run` and `telvax test`) it is `level message key=value`. A field called `ts`, `level` or `message` is left out. Inside a request of `telvax serve` the line also has the `trace_id` of the request and its `request_id`, unless the fields have their own. A line below `--log-level` (`info` by default) is not written. Needs no capability.

#### `std.log.error`

```text
std.log.error(message: Text, fields: Map[Text, Text] = {})
```

Writes a line at the level `error`, for what failed. The line goes to the standard error. With `--log-format json` it is `{"ts": ..., "level": ..., "message": ..., <fields>}`; otherwise (and under `telvax run` and `telvax test`) it is `level message key=value`. A field called `ts`, `level` or `message` is left out. Inside a request of `telvax serve` the line also has the `trace_id` of the request and its `request_id`, unless the fields have their own. A line below `--log-level` (`info` by default) is not written. Needs no capability.

### `json`

JSON text.

#### `std.json.stringify`

```text
std.json.stringify(value) -> Text
std.json.stringify(value, indent: Int) -> Text
```

The value as JSON text. `None` is `null` and `Some(x)` is just `x`. With `indent`, the text has one item per line, indented by that many spaces per level, as `json.dumps(value, indent=2)` of Python does; `indent` 0 or less gives the same compact text as without it.

#### `std.json.parse`

```text
std.json.parse(text: Text) -> Result[T, Text]
```

Reads JSON into the type written in the annotation: `let q: Result[Query, Text] = std.json.parse(body)`. A field typed `T?` may be left out of the object, and is `None`; any other missing field is an error. The error says what did not fit. Annotated `Result[Value, Text]` (`std.json.Value`), it reads any JSON, for data whose shape is only known as the program runs.

### `test`

Assertions and mocks for `telvax test`.

#### `std.test.assert`

```text
std.test.assert(condition: Bool)
```

Fails the test, with `assertion failed`, if the condition is false.

#### `std.test.assert_eq`

```text
std.test.assert_eq(left, right)
```

Fails the test, showing both values, if they are not equal. Comparing two different types is a compile error.

#### `std.test.assert_msg`

```text
std.test.assert_msg(condition: Bool, message: Text)
```

Like `assert`, with your message.

#### `std.test.fail`

```text
std.test.fail(message: Text) -> Never
```

Fails the test with the message.

#### `std.test.mock`

```text
std.test.mock(target, replacement)
```

Replaces a function with another of the same type until `reset_mocks`. `target` is the function, or the path of a std function as `Text`.

#### `std.test.calls`

```text
std.test.calls(target) -> Int
```

How many times a mocked function was called. A function that was not mocked is an error.

#### `std.test.reset_mocks`

```text
std.test.reset_mocks()
```

Removes every mock.

### `debug`

Printing while a program is being written.

#### `std.debug.dbg`

```text
std.debug.dbg(value: T, label: Text) -> T
```

Writes `label = value` to the standard error and returns the value, so it can be put in the middle of an expression.

### `dist`

Running calls on other threads or machines.

#### `std.dist.map`

```text
std.dist.map(items: List[T], work: (T) -> U) -> List[U]
```

Like `std.iter.map`, but `work` must be the name of a top-level function. It runs on local threads, or on the machines of `--workers`, or on Ray from Python.

### `http`

HTTP status values for `@endpoint` functions, and `std.http.client`, to make requests: `get`, `head`, `delete`, `post` and `put`.

#### `std.http.client.get`

```text
std.http.client.get(url: Text)
std.http.client.get(url: Text, headers: Map[Text, Text]) -> Result[HttpResponse, Text]
```

Sends a `GET` and gives the answer. Any status is an answer (`Ok`), a 404 or a 500 included: look at `status()` or `ok()`. Only a request that got no answer (the connection, a timeout of 30 seconds, a URL that is not one) is an `Err`, with the reason. A redirect is not followed: the answer is the 3xx with its `location` header. The body that is read is limited to 256 MB. Inside a request of `telvax serve` it sends a `traceparent` header with the trace of the request and a new span, so the service called can join the trace (a `traceparent` in `headers` is kept instead). Needs `net`, in every mode (`--live` or not), so a test replaces it with `std.test.mock`.

#### `std.http.client.head`

```text
std.http.client.head(url: Text)
std.http.client.head(url: Text, headers: Map[Text, Text]) -> Result[HttpResponse, Text]
```

Like `get`, with a `HEAD`: the headers and the status, no body. Needs `net`.

#### `std.http.client.delete`

```text
std.http.client.delete(url: Text)
std.http.client.delete(url: Text, headers: Map[Text, Text]) -> Result[HttpResponse, Text]
```

Like `get`, with a `DELETE`. Needs `net`.

#### `std.http.client.post`

```text
std.http.client.post(url: Text, body: Text)
std.http.client.post(url: Text, body: Text, headers: Map[Text, Text]) -> Result[HttpResponse, Text]
```

Like `get`, with a `POST`. The body is a `Text` (sent as its UTF-8 bytes) or `Bytes`; no `content-type` is added, so put one in `headers` when the server wants it. Needs `net`.

#### `std.http.client.put`

```text
std.http.client.put(url: Text, body: Text)
std.http.client.put(url: Text, body: Text, headers: Map[Text, Text]) -> Result[HttpResponse, Text]
```

Like `post`, with a `PUT`. Needs `net`.

#### `std.http.client.HttpResponse.new`

```text
std.http.client.HttpResponse.new(status: Int, body: Text | Bytes, headers: Map[Text, Text]) -> HttpResponse
```

An answer made by the program, for a test that replaces a call of `std.http.client` with `std.test.mock`: `std.test.mock("std.http.client.get", (url, headers) => Ok(HttpResponse.new(200, "{}", {})))`. The header names are kept in lower case, as an answer from a server has them.

#### `std.http.Status.BadRequest`

```text
std.http.Status.BadRequest(message: Text) -> Status
```

An HTTP 400. Returning it as the `Err` of an `@endpoint` function answers with that status.

#### `std.http.Status.Unauthorized`

```text
std.http.Status.Unauthorized(message: Text) -> Status
```

An HTTP 401.

#### `std.http.Status.Forbidden`

```text
std.http.Status.Forbidden(message: Text) -> Status
```

An HTTP 403.

#### `std.http.Status.NotFound`

```text
std.http.Status.NotFound(message: Text) -> Status
```

An HTTP 404.

#### `std.http.Status.Unprocessable`

```text
std.http.Status.Unprocessable(message: Text) -> Status
```

An HTTP 422.

#### `std.http.Response.new`

```text
std.http.Response.new(body: T) -> Response
```

An answer with status 200, no headers and `body` written as JSON.

#### `std.http.Response.text`

```text
std.http.Response.text(body: Text) -> Response
```

An answer with status 200 whose body is the text as it is, not written as JSON, with `content-type: text/plain; charset=utf-8`. `.status` and `.header` work as for any `Response`; a `.header("content-type", ...)` replaces the content type.

#### `std.http.Response.html`

```text
std.http.Response.html(body: Text) -> Response
```

The same as `text`, with `content-type: text/html; charset=utf-8`: a page.

#### `std.http.Response.bytes`

```text
std.http.Response.bytes(body: Bytes, content_type: Text) -> Response
```

An answer with status 200 whose body is the bytes as they are, with the given `content-type`: an image, a PDF, a file to download (add `.header("content-disposition", "attachment; filename=report.csv")`). An empty content type is an error.

#### `std.http.Response.events`

```text
std.http.Response.events(producer: fn(Sink)) -> Response
```

An answer of `text/event-stream`. The server calls `producer` while the client reads; each `sink.send(...)` is one event. `.status` and `.header` work as for any `Response`.

#### `std.http.Status.Internal`

```text
std.http.Status.Internal(message: Text) -> Status
```

An HTTP 500.

#### `std.http.get_batch`

```text
std.http.get_batch(urls: List[Text], headers?: Map[Text, Text]) -> Result[List[Result[HttpResponse, Text]], Text]
```

Short alias of `std.http.client.get_batch` for module-prefix syntax without `std.` or imports.

#### `std.http.client.get_batch`

```text
std.http.client.get_batch(urls: List[Text], headers?: Map[Text, Text]) -> Result[List[Result[HttpResponse, Text]], Text]
```

Runs bounded parallel GET requests (one `Result[HttpResponse, Text]` per URL, in order). Concurrency is `TELVAX_HTTP_CONCURRENCY` (default 16) and an optional process-wide quota is `TELVAX_HTTP_RATE_LIMIT=max/window_seconds` (e.g. `60/60`).

#### `std.http.get`

```text
std.http.get(url: Text, headers?: Map[Text, Text]) -> Result[HttpResponse, Text]
```

Short alias of `std.http.client.get` for module-prefix syntax without `std.` or imports.

#### `std.http.post`

```text
std.http.post(url: Text, body: Text | Bytes, headers?: Map[Text, Text]) -> Result[HttpResponse, Text]
```

Short alias of `std.http.client.post` for module-prefix syntax without `std.` or imports.

### `ai`

Embeddings and language models. Without `--live` they are offline stand-ins that need no network.

#### `std.ai.embeddings.OllamaEmbedder.new`

```text
std.ai.embeddings.OllamaEmbedder.new(model: Text) -> OllamaEmbedder
```

An embedder for a model such as `nomic-embed-text`. With `--live` it asks an Ollama server (needs `net`); otherwise a deterministic stand-in makes the vector.

#### `std.ai.llm.OpenAIClient.new`

```text
std.ai.llm.OpenAIClient.new(model: Text) -> OpenAIClient
```

A client for a language model. With `--live` it calls the OpenAI API (needs `net`); otherwise it answers with a fixed stand-in text that quotes the question.

### `db`

A vector database. Without `--live` it is a store in memory.

#### `std.db.postgres.PostgresClient.connect`

```text
std.db.postgres.PostgresClient.connect(url: Text) -> PostgresClient
```

A SQL client for a PostgreSQL server. The connection is opened by the first statement. Needs `--live` and the `net` permission.

#### `std.db.pgvector.PgVectorClient.connect`

```text
std.db.pgvector.PgVectorClient.connect(url: Text) -> PgVectorClient
```

A vector store. With `--live` and a `postgres://` address it uses PostgreSQL with pgvector (needs `net`); otherwise it is a store in memory.

#### `std.db.sqlite.query`

```text
std.db.sqlite.query(path: Text, sql: Text, params?: List[Text | Int | Float | Bool | None]) -> Result[Text, Text]
```

Runs a read-only SQL statement on a local SQLite database and returns the rows as a JSON array as `Text`. Available in builds with the `live` feature (#709).

#### `std.db.sqlite.execute`

```text
std.db.sqlite.execute(path: Text, sql: Text, params?: List[Text | Int | Float | Bool | None]) -> Result[Int, Text]
```

Runs an INSERT/UPDATE/DELETE on a local SQLite database and returns the number of affected rows. Available in builds with the `live` feature (#709).

#### `std.db.sqlite.open`

```text
std.db.sqlite.open(path: Text) -> Result[SqliteDb, Text]
```

Opens a persistent local SQLite connection (reused across statements, WAL supported). Available in builds with the `live` feature (#709).

#### `std.db.sqlite.exec_raw`

```text
std.db.sqlite.exec_raw(path: Text, sql: Text, params?: List | Text) -> Int
```

Native-backend form of `execute`: returns affected rows directly and fails the program on error (#709).

#### `std.db.sqlite.query_raw`

```text
std.db.sqlite.query_raw(path: Text, sql: Text, params?: List | Text) -> Text
```

Native-backend form of `query`: returns the JSON rows as Text directly and fails the program on error (#709).

### Other

#### `std.rate.new`

```text
std.rate.new(max: Int, window_seconds: Int | Float) -> RateLimiter
```

A thread-safe sliding-window rate limiter shared across `std.task.spawn` tasks and concurrent `@endpoint` requests. At most `max` calls pass in any `window_seconds`; `acquire()` blocks until a slot is free and `available()` reports the remaining slots. Use `rate.acquire(limiter)` (or `limiter.acquire()`) before each external API call to keep a global quota such as 60 req/min.

#### `std.rate.acquire`

```text
std.rate.acquire(limiter: RateLimiter) -> None
```

Wait until `limiter` has a slot in its window, then consume it. Shared by all clones of the limiter, including tasks on other threads and concurrent HTTP requests.

#### `std.rate.available`

```text
std.rate.available(limiter: RateLimiter) -> Int
```

How many calls are still allowed in the current window of `limiter`, without blocking.

#### `std.transformer.load`

```text
std.transformer.load(dir: Text, strict?: Bool) -> Result[CausalLM, Text]
```

Reads `config.json`, `model.safetensors` or `model.safetensors.index.json`, and checks for `tokenizer.json` (or `tokenizer.model`) in `dir`, mapping Hugging Face parameter names into a native `CausalLM`. Missing keys and shape mismatches are named `Err`s; unexpected keys are ignored unless `strict = true`. Needs `fs.read`.

#### `std.transformer.KVCache.new`

```text
std.transformer.KVCache.new(config: Config, batch: Int, max_len: Int, dtype: Text) -> KVCache
```

Preallocates per-layer key/value buffers of shape `[B, Hkv, max_len, D]` for incremental decoding (`f32`, `f16`, `bf16` or `f64`; half types accumulate in `f32` and are stored rounded).

#### `std.transformer.forward`

```text
std.transformer.forward(model: CausalLM, input_ids: Tensor[i64, B, T], cache?: KVCache, attention_mask?: Tensor[Bool, B, T]) -> (Tensor[f32, B, T, V], KVCache?)
```

Runs the decoder-only Transformer: RMSNorm, rotate-half RoPE, grouped-query attention with causal mask (`true` blocks), SwiGLU FFN and final logits. `cache` is mutated in place when given and returned in the second tuple element; `attention_mask` marks blocked query positions with `true`.

#### `std.transformer.generate`

```text
std.transformer.generate(model: CausalLM, tokenizer: Tokenizer, prompt: Text, max_new_tokens: Int, temperature?: Float, top_p?: Float, top_k?: Int, seed?: Int, cache?: KVCache) -> Text
```

Encodes `prompt`, prefills with `forward`, then samples autoregressively with the KV cache until `eos_token_id` or `max_new_tokens`, and decodes with `skip_special_tokens = true`. Default parameters are greedy (`argmax`); non-default parameters use seeded `std.tensor.sample` with `std.random.Generator.new(seed)`.

#### `std.transformer.Config.from_file`

```text
std.transformer.Config.from_file(path: Text) -> Result[Config, Text]
```

Reads a Hugging Face `config.json` for `Qwen2ForCausalLM` or `LlamaForCausalLM` and validates `vocab_size`, `hidden_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `head_dim`, `intermediate_size`, `rope_theta`, `rms_norm_eps` and `rope_scaling.rope_type` (`default`, `linear`, `llama3`). Needs `fs.read`.

#### `std.onnx.load`

```text
std.onnx.load(path: Text, provider: Text = "cpu") -> Result[OnnxModel, Text]
```

A model in the ONNX format, loaded by ONNX Runtime, its graph optimized and its operations spread over every core. `provider` is `cpu` (the default), `cuda`, `tensorrt`, `directml` or `coreml`; an unavailable provider is an `Err` naming the capability or the missing hardware, never a silent CPU fallback. In every build except `telvax-lite`: ONNX Runtime is loaded from the capability installed by `tvpm install onnx-runtime` (or `onnx-runtime-cuda` for the CUDA providers), from `TELVAX_CAP_PATH` or `~/.telvax/caps/<target>/onnx-runtime-<version>/`. Without it the call is an `Err` naming that command. The static `onnx` feature keeps linking ONNX Runtime for the transitional `telvax-onnx` build. A model exported from PyTorch or Hugging Face with Optimum (`optimum-cli export onnx`) runs as it is.

#### `std.onnx.providers`

```text
std.onnx.providers() -> List[Text]
```

The execution providers available in this build and loaded runtime, starting with `cpu` (RFC 0038). Needs the same installed capability as `std.onnx.load`; without it the call is an `Err` naming the install command. Use it in a health check or a test to tell what a machine can run.

#### `std.onnx.ints`

```text
std.onnx.ints(values: List[Int], shape: List[Int]) -> OnnxValue
```

An `int64` tensor of `shape` with `values` in row-major order, for a model: token ids, attention masks, positions. The values fill the shape exactly, or it is an error that says both sizes.

#### `std.onnx.floats`

```text
std.onnx.floats(values: List[Float], shape: List[Int]) -> OnnxValue
```

A `float32` tensor of `shape` with `values` in row-major order, for a model.

#### `std.onnx.from_tensor`

```text
std.onnx.from_tensor(t: Tensor[f32, ..], shape?: List[Int]) -> OnnxValue
```

A model input that shares `t`'s Arrow buffer: no element is copied when the tensor is handed over. The shape is the tensor's own, or the optional `shape` when the buffer has to be read with different dimensions (their sizes must still match). Use it for batches as well as single images.

#### `std.tokenize.load`

```text
std.tokenize.load(path: Text) -> Result[Tokenizer, Text]
```

A tokenizer from the `tokenizer.json` that Hugging Face models ship (WordPiece, BPE or unigram, with its normalization and special tokens), as `AutoTokenizer` loads it. Available in every build except `telvax-lite`; tokenizers is pure Rust.

#### `std.tokenize.sentencepiece`

```text
std.tokenize.sentencepiece(model: Text, vocab: Text) -> Result[Tokenizer, Text]
```

A unigram tokenizer from a SentencePiece model (`source.spm`) and a `vocab.json`, as MarianMT models ship them, which have no `tokenizer.json`: the pieces and their scores come from the model, their ids from the vocabulary, and `</s>` ends each encoding, as `MarianTokenizer` does. Available in every build except `telvax-lite`; tokenizers is pure Rust.

#### `std.optim.SGD.new`

```text
std.optim.SGD.new(learning_rate: Float, momentum: Float = 0.0) -> Optimizer
```

Stochastic gradient descent, with optional momentum kept in the optimizer.

#### `std.optim.Adam.new`

```text
std.optim.Adam.new(learning_rate: Float, beta1: Float = 0.9, beta2: Float = 0.999, epsilon: Float = 1e-8) -> Optimizer
```

Bias-corrected Adam with persistent moment slots.

#### `std.optim.LinearWarmup.new`

```text
std.optim.LinearWarmup.new(warmup_steps: Int, start_factor: Float = 0.0) -> Schedule
```

Linear warmup multiplier from `start_factor` to 1.0 over `warmup_steps` steps.

#### `std.optim.step`

```text
std.optim.step(optimizer: Optimizer, tape: Tape, t: Int? = None, accumulator: Accumulator? = None) -> StepReport
```

Applies one update to the watched variables with gradients on `tape`. `t` is the 0-based step index required when a schedule is attached; `accumulator` gates the step until its microsteps are complete.

#### `std.optim.clip_grad_norm`

```text
std.optim.clip_grad_norm(tape: Tape, max_norm: Float, eps: Float = 1e-6) -> Float
```

Returns the pre-clip L2 norm of the gradients (pairwise-128 reduction) and scales every gradient by `min(1, max_norm / (norm + eps))`.

#### `std.optim.clip_grad_value`

```text
std.optim.clip_grad_value(tape: Tape, max_value: Float) -> None
```

Clamps every gradient element to `[-max_value, max_value]`.

#### `std.autograd.Tape.new`

```text
std.autograd.Tape.new() -> Tape
```

A fresh dynamic, multi-call recording. Create one per forward pass (or per training step); it becomes the active tape for differentiable `std.tensor` operations.

#### `std.autograd.watch`

```text
std.autograd.watch(name: Text, value: Tensor[d, ...], trainable: Bool = true, no_decay: Bool = false) -> Var
```

Registers a long-lived parameter once, outside any forward pass. Any active tape that sees an operation on this value records its adjoint; gradients and optimizer slots are keyed by `name`. A duplicate name is an error.

#### `std.autograd.freeze`

```text
std.autograd.freeze(var: Var) -> None
```

Marks a variable non-trainable: it gets a zero gradient and the optimizer does not change it. `var.freeze()` is the same call.

#### `std.autograd.detach`

```text
std.autograd.detach(x: Tensor[d, ...]) -> Tensor[d, ...]
```

Returns a tensor sharing the data but not the recording identity, so operations on the result are not traced.

#### `std.autograd.no_grad`

```text
std.autograd.no_grad(tape: Tape, fn: () -> R) -> R
```

Runs `fn` without recording differentiable operations; the previous scope is restored even if `fn` fails.

#### `std.autograd.retain_graph`

```text
std.autograd.retain_graph(tape: Tape) -> None
```

Keeps the recorded graph after `backward` so more backward passes can walk it.

#### `std.autograd.clear`

```text
std.autograd.clear(tape: Tape) -> None
```

Drops the nodes and accumulated gradients of a tape while keeping the current values of watched variables.

#### `std.autograd.backward`

```text
std.autograd.backward(tape: Tape, loss: Tensor[d, ...] | Float, retain_graph: Bool = false, accumulate: Bool = false, scale: Float = 1.0) -> Grads
```

Runs reverse-mode autodiff from `loss`. With `accumulate = false` gradients are replaced; with `true`, `scale * g` is added to the persistent buffer. By default the tape is consumed; `retain_graph` keeps it for another pass.

#### `std.autograd.grad`

```text
std.autograd.grad(grads: Grads, var: Var) -> Result[Tensor[grad_d, ...], Text]
```

The gradient of a watched variable, with the shape and dtype taken from the annotated result. `grad_d` is `f32` for `f16`/`bf16`/`f32` parameters and `Float` (`f64`) for `f64` parameters.

#### `std.autograd.checkpoint`

```text
std.autograd.checkpoint(tape: Tape, segment: (Tape) -> R) -> R
```

Runs `segment` on a temporary local tape, recording only its captured inputs and the closure. During `backward` the segment is recomputed and adjoints flow through the local tape, reducing peak activation memory.

#### `std.autograd.mse`

```text
std.autograd.mse(prediction: Tensor[d, ...], target: Tensor[d, ...]) -> Tensor[f32, 1]
```

Mean squared error, recorded on the active tape.

#### `std.autograd.bce`

```text
std.autograd.bce(probability: Tensor[d, ...], target: Tensor[d, ...]) -> Tensor[f32, 1]
```

Binary cross entropy from probabilities, clamped for numerical stability and recorded on the active tape.

#### `std.autograd.cross_entropy`

```text
std.autograd.cross_entropy(logits: Tensor[f32, N, C], labels: Tensor[f32, N], ignore_index: Int = -100) -> Tensor[f32, 1]
```

Softmax cross entropy with an ignored class index excluded from both numerator and denominator.

#### `std.quantization.quantize_nf4`

```text
std.quantization.quantize_nf4(w: Tensor[d, ...], compute_dtype?: Text, block_size?: Int, double_quant?: Bool) -> Result[QuantizedTensor, Text]
```

Blockwise NF4 quantization (RFC 0053): 16-entry canonical codebook, block-64 absmax, affine uint8 double quantization and low-nibble-first packed codes. `compute_dtype` is `bf16` (default) or `f16`.

#### `std.quantization.dequantize_nf4`

```text
std.quantization.dequantize_nf4(q: QuantizedTensor) -> Tensor[bf16|f16, ...]
```

Dequantizes `q` back into a tensor of its compute dtype (round-to-nearest-even).

#### `std.quantization.quantized_matmul`

```text
std.quantization.quantized_matmul(q: QuantizedTensor, x: Tensor[d, ..., K]) -> Tensor[d, ..., Out]
```

Computes `x @ dequantized(q)^T` with `f32` pairwise-128 accumulation (RFC 0048/0050).

#### `std.quantization.quantize_model_nf4`

```text
std.quantization.quantize_model_nf4(model: CausalLM, compute_dtype?: Text, block_size?: Int, double_quant?: Bool) -> Result[CausalLM, Text]
```

Replaces the frozen base linear projections of a `CausalLM` with NF4 handles, leaving embeddings, norms, `lm_head` and LoRA adapters untouched.

#### `std.lora.Options.new`

```text
std.lora.Options.new(r: Int, alpha?: Float, dropout?: Float, targets?: List[Text], use_rslora?: Bool) -> Options
```

LoRA adapter options: rank `r`, scaling `alpha / r` (or `alpha / sqrt(r)` for rsLoRA), dropout, and Hugging Face target projection names.

#### `std.lora.wrap`

```text
std.lora.wrap(model: CausalLM, opts: Options, seed?: Int) -> Result[LoRAModel, Text]
```

Wraps a causal LM with trainable low-rank `A`/`B` adapters on each target projection. `A` is seeded uniformly and `B` starts at zero, so the wrapped model matches the base at step 0; base weights stay frozen.

#### `std.lora.params`

```text
std.lora.params(model: LoRAModel) -> Map[Text, Tensor]
```

The named `lora_A` / `lora_B` parameter tensors of the wrapped model in PEFT key order.

#### `std.lora.set_eval`

```text
std.lora.set_eval(model: LoRAModel, eval: Bool) -> ()
```

Enables or disables LoRA dropout (`true` disables it).

#### `std.lora.merge`

```text
std.lora.merge(model: LoRAModel) -> Result[(), Text]
```

Folds `scale * B @ A` into the base weights in place, tracking the delta for `unmerge`. Cannot merge an NF4-quantized base or merge twice.

#### `std.lora.unmerge`

```text
std.lora.unmerge(model: LoRAModel) -> Result[(), Text]
```

Subtracts the folded delta and restores the original base weights.

#### `std.lora.merged_model`

```text
std.lora.merged_model(model: LoRAModel) -> Result[CausalLM, Text]
```

Returns a plain `CausalLM` with the adapters folded into its weights.

#### `std.lora.save_adapter`

```text
std.lora.save_adapter(model: LoRAModel, dir: Text) -> Result[(), Text]
```

Writes PEFT-compatible `adapter_model.safetensors` and `adapter_config.json` into `dir`.

#### `std.lora.load_adapter`

```text
std.lora.load_adapter(model: LoRAModel, dir: Text) -> Result[(), Text]
```

Loads PEFT `lora_A` / `lora_B` tensors and validates `adapter_config.json` against the model and its `Options`.

#### `std.lora.save_merged`

```text
std.lora.save_merged(model: LoRAModel, dir: Text) -> Result[(), Text]
```

Writes `model.safetensors`, `config.json` and the tokenizer in Hugging Face layout, readable by `std.transformer.load`.

#### `std.lora.sft_loss`

```text
std.lora.sft_loss(model: LoRAModel, batch: Batch) -> Tensor[f32, 1]
```

Mean shifted cross-entropy of the wrapped model over a batch, ignoring `-100` prompt and padding labels.

#### `std.lora.Trainer.new`

```text
std.lora.Trainer.new(model: LoRAModel, optimizer: AdamW, schedule?: Schedule, accum?: Int, seed?: Int) -> LoraTrainer
```

Creates a native training state holding FP32 AdamW slots, an optional cosine schedule, gradient accumulation and a seeded xoshiro256** generator.

#### `std.lora.train_step`

```text
std.lora.train_step(trainer: LoraTrainer, model: LoRAModel, batch: Batch, max_grad_norm?: Float) -> Result[Float?, Text]
```

Runs one micro-batch through the LoRA backward pass, accumulates gradients, clips their norm and steps AdamW when ready, returning `Some(loss)` on an optimizer step.

#### `std.optim.AdamW.new`

```text
std.optim.AdamW.new(lr: Float, beta1?: Float, beta2?: Float, eps?: Float, weight_decay?: Float, loss_scale?: Float, master_weights?: Bool) -> AdamW
```

AdamW optimizer with FP32 `m`, `v` and master-weight slots.

#### `std.optim.CosineSchedule.new`

```text
std.optim.CosineSchedule.new(total_steps: Int, min_lr?: Float, warmup_steps?: Int, base_lr?: Float) -> Schedule
```

Cosine learning-rate schedule with linear warmup.

#### `std.optim.accumulate`

```text
std.optim.accumulate(n: Int) -> Accumulator
```

An accumulator that averages gradients over `n` micro-batches before an optimizer step.

#### `std.data.load_jsonl`

```text
std.data.load_jsonl(path: Text) -> Result[Dataset, Text]
```

Reads a JSONL SFT corpus with prompt and completion text fields.

#### `std.data.load_parquet`

```text
std.data.load_parquet(path: Text, prompt_col: Text, completion_col: Text) -> Result[Dataset, Text]
```

Reads the prompt and completion string columns of a Parquet SFT corpus.

#### `std.data.encode_sft`

```text
std.data.encode_sft(dataset: Dataset, tokenizer: Tokenizer, max_seq_len: Int, add_eos?: Bool) -> Result[EncodedDataset, Text]
```

Tokenizes prompts and completions into `input_ids` and `labels`, masking every prompt token with `-100` and optionally appending EOS.

#### `std.data.batches`

```text
std.data.batches(encoded: EncodedDataset, batch_size: Int, pad_token_id: Int, shuffle?: Bool, seed?: Int) -> Result[List[Batch], Text]
```

Right-pads encoded samples with `pad_token_id`, sets `attention_mask` to `true` for real tokens and pads `labels` with `-100`. `shuffle` uses a seeded xoshiro256** generator.

#### `std.checkpoint.State.new`

```text
std.checkpoint.State.new(params: Map[Text, Tensor], optimizer?: AdamW, schedule?: Schedule, rng?: Generator, step?: Int, epoch?: Int, seed?: Int, meta?: Map[Text, Text]) -> State
```

Pure snapshot of parameters, FP32 optimizer slots, schedule, 4×u64 RNG state, progress and metadata (RFC 0054).

#### `std.checkpoint.save`

```text
std.checkpoint.save(dir: Text, state: State, force?: Bool) -> Result[(), Text]
```

Atomically writes a versioned checkpoint directory with 2 GiB safetensors shards, SHA-256 checksums, optional PEFT adapter files and `checkpoint.json`.

#### `std.checkpoint.load`

```text
std.checkpoint.load(dir: Text) -> Result[State, Text]
```

Verifies manifest format, version, shard checksums, keys, optimizer slots, RNG algorithm and scheduler compatibility, then restores a `State`.

#### `std.eval.perplexity`

```text
std.eval.perplexity(model: CausalLM, dataset: EncodedDataset, batch_size: Int) -> Result[Float, Text]
```

Exponentiated mean shifted NLL over supervised (`!= -100`) tokens with `f32` accumulation.

#### `std.eval.exact_match`

```text
std.eval.exact_match(model: CausalLM, tokenizer: Tokenizer, prompts: List[Text], references: List[Text], generate_opts: Map[Text, Float], seed?: Int) -> Result[Float, Text]
```

Fraction of generations equal to references after whitespace collapse and lowercasing; deterministic with greedy decoding or a fixed seed.

#### `std.eval.latency`

```text
std.eval.latency(model: CausalLM, tokenizer: Tokenizer, prompts: List[Text], generate_opts: Map[Text, Float], warmup?: Int, runs?: Int) -> Result[LatencyReport, Text]
```

Measures p50/p95 per-request latency, median TTFT and generated tokens/s over `warmup` + `runs` generations.

#### `std.tokenize.encode_batch`

```text
std.tokenize.encode_batch(tokenizer: Tokenizer, texts: List[Text], max_length: Int, pad_to_max?: Bool) -> (Tensor[i64, N, L], Tensor[i64, N, L])
```

Batch tokenization with truncation and right padding that gives `(input_ids, attention_mask)` as dynamic `Tensor[i64, N, L]` ready for `std.onnx.from_tensor`.

#### `std.gcp.access_token`

```text
std.gcp.access_token(scopes: List[Text], credentials_path?: Text) -> Result[Text, Text]
```

Application Default Credentials token: `GOOGLE_OAUTH_ACCESS_TOKEN`/`ACCESS_TOKEN`, a service-account JSON (RS256 JWT exchange), or the GCP metadata server. Without an explicit path it follows the ADC chain, including Workload Identity in Cloud Run.

#### `std.gcp.gcs_read`

```text
std.gcp.gcs_read(bucket: Text, object: Text, token?: Text) -> Result[Bytes, Text]
```

Reads an object from Google Cloud Storage over REST; `token` defaults to ADC.

#### `std.gcp.gcs_write`

```text
std.gcp.gcs_write(bucket: Text, object: Text, data: Text | Bytes, token?: Text) -> Result[(), Text]
```

Uploads an object to Google Cloud Storage with `uploadType=media`; `token` defaults to ADC.

#### `std.gcp.bigquery_query`

```text
std.gcp.bigquery_query(project: Text, query: Text, token?: Text) -> Result[Text, Text]
```

Runs a Standard SQL query through the BigQuery REST API and returns the JSON reply as `Text` (parse it with `std.json.parse`); `token` defaults to ADC.

#### `std.gcp.bigquery_load`

```text
std.gcp.bigquery_load(project: Text, dataset: Text, table: Text, source_uri: Text, token?: Text) -> Result[Text, Text]
```

Submits a BigQuery load job (PARQUET or CSV from `gs://`) with `WRITE_TRUNCATE` and `CREATE_NEVER`, returning the job JSON as Text; `token` defaults to ADC. Override the endpoint with `TELVAX_BQ_ENDPOINT` for emulators.

#### `std.gcp.gcs_list`

```text
std.gcp.gcs_list(bucket: Text, prefix?: Text, token?: Text) -> Result[Text, Text]
```

Lists objects in a GCS bucket, returning the JSON reply as Text; `token` defaults to ADC. Override with `TELVAX_GCS_ENDPOINT`.

#### `std.gcp.gcs_copy`

```text
std.gcp.gcs_copy(src_bucket: Text, src_object: Text, dst_bucket: Text, dst_object: Text, token?: Text) -> Result[(), Text]
```

Copies an object between GCS buckets.

#### `std.gcp.gcs_delete`

```text
std.gcp.gcs_delete(bucket: Text, object: Text, token?: Text) -> Result[(), Text]
```

Deletes an object from GCS.

#### `std.gcp.secret_access`

```text
std.gcp.secret_access(project: Text, secret: Text, version?: Text | Int, token?: Text) -> Result[Text, Text]
```

Reads and base64-decodes a Secret Manager secret version (`latest` by default). Override with `TELVAX_SM_ENDPOINT`.

#### `std.gcp.pubsub_pull`

```text
std.gcp.pubsub_pull(project: Text, subscription: Text, max_messages: Int, wait_seconds?: Int) -> Result[List[Value], Text]
```

Pulls up to `max_messages` messages in one request and returns `[{ackId, data}]` with `data` decoded as UTF-8 Text. Use with `std.gcp.pubsub_ack` to process webhook streams in batches without one cold start per event. Override with `TELVAX_PUBSUB_ENDPOINT`.

#### `std.gcp.pubsub_ack`

```text
std.gcp.pubsub_ack(project: Text, subscription: Text, ack_ids: List[Text]) -> Result[None, Text]
```

Acknowledges a batch of Pub/Sub `ackId`s returned by `std.gcp.pubsub_pull`.

#### `std.gcp.bigquery_insert_rows`

```text
std.gcp.bigquery_insert_rows(project: Text, dataset: Text, table: Text, rows: List[Value]) -> Result[None, Text]
```

Streams a batch of JSON row objects directly to BigQuery via `tabledata.insertAll` (no GCS/LoadJob round trip). Errors from `insertErrors` are returned as `Err`.

#### `std.gcp.bigquery_query_rows`

```text
std.gcp.bigquery_query_rows(project: Text, query: Text, token?: Text) -> Result[List[Value], Text]
```

Like `std.gcp.bigquery_query`, but returns the rows as a `List[Value]` of objects (using the reply schema) without a second `std.json.parse`.

#### `std.gcp.gcs_write_batch`

```text
std.gcp.gcs_write_batch(bucket: Text, objects: List[Value], token?: Text) -> Result[List[Text], Text]
```

Uploads `[{name, data}]` in parallel (bounded by `TELVAX_HTTP_CONCURRENCY`, default 16), returning one name or `Err(...)` per object in order.

#### `std.rate.limit_global`

```text
std.rate.limit_global(name: Text, max: Int, window_seconds: Int | Float) -> RateLimiter
```

Returns the process-wide named sliding-window limiter `name`, creating it with `max` calls per `window_seconds` if needed. Shared across all `@endpoint` calls and `std.task.spawn` tasks, including worker interpreters in `TELVAX_THREADS`.

#### `std.gcp.vertex_generate`

```text
std.gcp.vertex_generate(project: Text, location: Text, model: Text, prompt: Text, token?: Text) -> Result[Text, Text]
```

Calls Vertex AI `generateContent` for a Gemini model using ADC by default; returns the first candidate text. Override the endpoint with `TELVAX_VERTEX_ENDPOINT` for local emulation.

#### `std.gcp.pubsub_publish`

```text
std.gcp.pubsub_publish(project: Text, topic: Text, data: Text, token?: Text) -> Result[Text, Text]
```

Publishes a message to a Pub/Sub topic, returning the publish reply as Text. Override with `TELVAX_PUBSUB_ENDPOINT`.

#### `std.infra.plan`

```text
std.infra.plan(spec: Text) -> Result[Text, Text]
```

Compares a JSON infrastructure spec with the current GCP REST state and returns a plan with `add`, `change` and `unchanged` resources. Uses ADC and `TELVAX_INFRA_ENDPOINT` for local emulation.

#### `std.infra.apply`

```text
std.infra.apply(spec: Text) -> Result[Text, Text]
```

Creates or updates the resources of a JSON infrastructure spec directly through GCP REST APIs and returns an apply report.

#### `std.infra.destroy`

```text
std.infra.destroy(spec: Text) -> Result[Text, Text]
```

Deletes the resources declared in a JSON infrastructure spec through GCP REST APIs.

#### `std.infra.state`

```text
std.infra.state(spec: Text) -> Result[Text, Text]
```

Reads the current GCP REST state of the resources declared in a JSON infrastructure spec.

#### `std.oidc.verify`

```text
std.oidc.verify(token: Text, jwks_url: Text, issuer: Text, audience: Text) -> Result[Text, Text]
```

Verifies an RS256 OIDC JWT against a JWKS document, checks `iss`, `aud` and `exp`, and returns the claim object as JSON `Text`. Intended for validating `x-user-token` in `@endpoint` handlers.

#### `std.docker.ping`

```text
std.docker.ping() -> Result[Text, Text]
```

Native Docker Engine API client (Unix socket or `TELVAX_DOCKER_HOST`), no CLI or Python SDK (#710).

#### `std.docker.version`

```text
std.docker.version() -> Result[Text, Text]
```

Returns the Engine version JSON as Text.

#### `std.docker.images_list`

```text
std.docker.images_list() -> Result[Text, Text]
```

Lists local images as JSON Text.

#### `std.docker.containers_list`

```text
std.docker.containers_list(all?: Bool) -> Result[Text, Text]
```

Lists containers as JSON Text.

#### `std.docker.container_create`

```text
std.docker.container_create(image: Text, cmd: List[Text], env?: List[Text]) -> Result[Text, Text]
```

Creates a container over the Engine API, returning its JSON with the id.

#### `std.docker.container_start`

```text
std.docker.container_start(id: Text) -> Result[Text, Text]
```

Starts a container.

#### `std.docker.container_wait`

```text
std.docker.container_wait(id: Text) -> Result[Text, Text]
```

Waits for a container and returns its exit status JSON.

#### `std.docker.container_remove`

```text
std.docker.container_remove(id: Text) -> Result[Text, Text]
```

Force-removes a container.

#### `std.docker.container_logs`

```text
std.docker.container_logs(id: Text) -> Result[Text, Text]
```

Reads container stdout/stderr logs.

#### `std.terraform.version`

```text
std.terraform.version() -> Result[Text, Text]
```

Runs `terraform version -json` natively, no Python wrapper (#710).

#### `std.terraform.init`

```text
std.terraform.init(dir: Text) -> Result[Text, Text]
```

Runs `terraform init` in `dir`.

#### `std.terraform.plan`

```text
std.terraform.plan(dir: Text, vars_json?: Text) -> Result[Text, Text]
```

Runs `terraform plan -json` and returns the machine-readable plan as Text.

#### `std.terraform.apply`

```text
std.terraform.apply(dir: Text, vars_json?: Text) -> Result[Text, Text]
```

Runs `terraform apply -json -auto-approve`.

#### `std.terraform.destroy`

```text
std.terraform.destroy(dir: Text, vars_json?: Text) -> Result[Text, Text]
```

Runs `terraform destroy -json -auto-approve`.

#### `std.terraform.output`

```text
std.terraform.output(dir: Text) -> Result[Text, Text]
```

Runs `terraform output -json`.

#### `std.terraform.state`

```text
std.terraform.state(dir: Text) -> Result[Text, Text]
```

Runs `terraform state pull`.

#### `std.terraform.plan_summary`

```text
std.terraform.plan_summary(plan_json: Text) -> Result[Text, Text]
```

Summarizes a `terraform plan -json` into `{"add":n,"change":n,"remove":n}` as Text.

## Types

### `std.http.Request`

The request an `@endpoint` function is answering. Give the function a parameter of this type to read it; it is not part of the payload.

| Method | What it does |
|---|---|
| `header(name: Text) -> Text?` | The first value of the header, or `None`. The name is not case sensitive. |
| `cookie(name: Text) -> Text?` | The value of a cookie the browser sent (from the `cookie` header), or `None`. The name is case sensitive, as cookies are. |
| `method() -> Text` | The HTTP method, in capitals: `GET`, `POST`, ... |
| `path() -> Text` | The path of the URL, as it was sent, without the query string. |
| `body() -> Bytes` | The body as it came, whatever its content type (empty for `GET` and `DELETE`, and in a `@middleware`, which runs before the body is read). |
| `text() -> Result[Text, Text]` | The body read as UTF-8 text, or the position of the first byte that is not valid. |
| `form() -> Map[Text, Text]` | The text fields of a form body, `application/x-www-form-urlencoded` (an HTML form) or `multipart/form-data`; empty for any other body. A field sent twice keeps the last value. The same fields also fill the payload parameter of the endpoint, as a query string does. |
| `uploads() -> List[Upload]` | The files of a `multipart/form-data` body (an `<input type="file">`), in the order they came. The body of a request is limited to 2 MB. |

### `std.http.Upload`

A file of a `multipart/form-data` request, from `req.uploads()`.

| Method | What it does |
|---|---|
| `name() -> Text` | The name of the form field. |
| `filename() -> Text?` | The name of the file as the client sent it. It comes from the client: do not use it as a path without checking it. |
| `content_type() -> Text?` | The content type the client gave for the file, if any. |
| `bytes() -> Bytes` | The content of the file as it came. |
| `text() -> Result[Text, Text]` | The content of the file read as UTF-8 text, or the position of the first byte that is not valid. |
| `len() -> Int` | The size of the file in bytes. |

### `std.http.Response`

An answer with a status and headers, for an `@endpoint` function that returns more than a body with status 200: `Ok(Response.new(body).status(202).header("location", url))`. The body is written as JSON.

| Method | What it does |
|---|---|
| `status(code: Int) -> Response` | The same answer with this status, from 100 to 599. Any other value is an HTTP 500. |
| `header(name: Text, value: Text) -> Response` | The same answer with this header; it replaces one of the same name, `content-type` included. |
| `set_cookie(name: Text, value: Text) -> Response` | The same answer with a cookie for the browser, with safe settings: `Path=/`, `HttpOnly` (scripts of the page cannot read it), `SameSite=Lax`, and no `Max-Age`, so it lasts until the browser closes. Each call adds one; `req.cookie(name)` reads it back on the next requests. The value is cookie text (no spaces, commas, semicolons, quotes or backslashes): encode anything else, with `std.encoding.base64` for instance. |
| `set_cookie_with(name: Text, value: Text, max_age: Int, path: Text, http_only: Bool, secure: Bool, same_site: Text) -> Response` | `set_cookie` with every setting (RFC 6265): `max_age` in seconds (below 0 for a cookie of the session, 0 to delete it), the `path` it is sent for, `http_only`, `secure` (sent over HTTPS only), and `same_site` (`Strict`, `Lax`, or `None`, which needs `secure`). |

### `std.http.client.HttpResponse`

What `std.http.client` gives back: the status, the headers and the body. The body is kept as bytes, so a page, an image or a file are all fine: `text()` reads it as UTF-8 text and `bytes()` gives it as it came.

| Method | What it does |
|---|---|
| `status() -> Int` | The status code: 200, 404, ... |
| `ok() -> Bool` | Whether the status is from 200 to 299. |
| `header(name: Text) -> Text?` | The value of a header, whatever the case of `name`, or `None`. A header that came more than once is joined with a comma. |
| `headers() -> Map[Text, Text]` | Every header, with the names in lower case; one that came more than once is joined with a comma. |
| `text() -> Result[Text, Text]` | The body read as UTF-8 text, or the position of the first byte that is not valid (use `bytes()` then). |
| `bytes() -> Bytes` | The body as it came. |

### `std.transformer.CausalLM`

A native Hugging Face Qwen2/Llama causal language model made by `std.transformer.load`. Its `params()` map exposes named parameter tensors and `config()` returns its validated `Config`.

| Method | What it does |
|---|---|
| `config() -> Config` | The validated `Config` of this model. |
| `params() -> Map[Text, Tensor]` | All named HF parameter tensors; tied `lm_head.weight` shares the embedding buffer. |

### `std.transformer.KVCache`

Preallocated key/value buffers made by `std.transformer.KVCache.new` for incremental decoding: `append`, `slice`, `len` and `clear`.

| Method | What it does |
|---|---|
| `append(layer: Int, k: Tensor, v: Tensor) -> None` | Writes `[B, Hkv, S, D]` keys and values for `layer` at `len()` and advances the length. |
| `slice(layer: Int, start: Int, end: Int) -> (Tensor, Tensor)` | Returns the cached keys and values of `layer` in `[B, Hkv, end-start, D]` layout. |
| `len() -> Int` | The number of cached sequence positions. |
| `clear() -> None` | Resets the cached length to 0. |

### `std.transformer.Config`

A validated Hugging Face Qwen2/Llama model config made by `std.transformer.Config::from_file`. Its accessors read geometry such as `hidden_size()`, `num_key_value_heads()` and `rope_scaling()`.

| Method | What it does |
|---|---|
| `architectures() -> List[Text]` | The supported architecture names from `config.json`. |
| `hidden_size() -> Int` | The model dimension `C`. |
| `num_hidden_layers() -> Int` | The number of Transformer blocks. |
| `num_attention_heads() -> Int` | The number of query heads `H`. |
| `num_key_value_heads() -> Int` | The number of key/value heads `Hkv` for grouped-query attention. |
| `intermediate_size() -> Int` | The SwiGLU inner dimension `I`. |
| `head_dim() -> Int` | The dimension `D` of each attention head. |
| `rope_theta() -> Float` | The RoPE base `base`. |
| `rope_scaling() -> Value` | The `rope_scaling` object from `config.json` as `std.json.Value` (null when absent). |
| `vocab_size() -> Int` | The number of token ids `V`. |
| `max_position_embeddings() -> Int?` | The maximum supported sequence length, if set. |
| `rms_norm_eps() -> Float` | The epsilon added inside RMSNorm. |
| `tie_word_embeddings() -> Bool` | Whether `lm_head.weight` shares `model.embed_tokens.weight`. |
| `eos_token_id() -> Int?` | The end-of-sequence token id, if set. |

### `std.json.Value`

Made by `std.json.parse` with the annotation `Result[Value, Text]`, or found inside another `Value`. JSON as it came: null, a Bool, a number, a text, a list or an object. Its methods read it without declaring a type first, for data whose fields change from one record to the next (a number in one, a text in another). `std.json.stringify` writes it as it is, and `std.table.from_json` turns a list of objects into a table.

| Method | What it does |
|---|---|
| `get(key: Text) -> Value?` | The value of `key` in an object; `None` when it has no such key or is not an object. |
| `at(i: Int) -> Value?` | The item at position `i` of a list; `None` when there is none or it is not a list. |
| `as_text() -> Text?` | The text, when the value is a text. |
| `as_float() -> Float?` | The number, when the value is a number. |
| `as_int() -> Int?` | The number, when the value is a whole number (`3` or `3.0`). |
| `as_bool() -> Bool?` | The Bool, when the value is one. |
| `is_null() -> Bool` | Whether the value is `null`. |
| `kind() -> Text` | What the value is: `null`, `bool`, `number`, `text`, `list` or `object`. |
| `keys() -> List[Text]` | The keys of an object, in the order of the text; empty for anything else. |
| `values() -> List[Value]` | The items of a list, or the values of an object in order; empty for anything else. |
| `len() -> Int` | How many items a list has, keys an object has, or characters a text has; 0 for anything else. |

### `std.bytes.Bytes`

Made by `std.bytes.from_text`, `std.fs.read_bytes`, `std.encoding` or `std.crypto`. A sequence of bytes that never changes: `slice` and `concat` give new ones. Printing one shows its length (`Bytes(3)`), not its content: use `std.encoding.hex` to see it.

| Method | What it does |
|---|---|
| `len() -> Int` | How many bytes there are. |
| `is_empty() -> Bool` | Whether there are no bytes. |
| `get(index: Int) -> Int?` | The byte at the index, from 0 to 255, or `None` when the index is negative or past the end. |
| `slice(from: Int, to: Int) -> Bytes` | The bytes from `from` up to, not including, `to`. A negative index counts from the end and one past either end stops at it, as for `xs[from:to]`. |
| `concat(other: Bytes) -> Bytes` | The bytes followed by `other`, as new bytes. |
| `to_text() -> Result[Text, Text]` | The bytes read as UTF-8 text, or the position of the first byte that is not valid. |
| `to_list() -> List[Int]` | The bytes as a list of integers from 0 to 255. |

### `std.ml.Scaler`

Made by `std.ml.Scaler.fit(values)`: the mean and the population standard deviation of the training values, as scikit-learn's `StandardScaler` (a deviation of 0 scales by 1). `apply` uses them on other values, so the test rows are scaled with what the training rows gave.

| Method | What it does |
|---|---|
| `apply(values: List[Float]) -> List[Float]` | Standardizes values with the mean and population std fitted on the training rows. |
| `inverse(values: List[Float]) -> List[Float]` | Reverses `apply`, recovering the original values. |
| `mean() -> Float` | The fitted mean of the training values. |
| `std() -> Float` | The fitted population standard deviation of the training values. |

### `std.ml.LabelEncoder`

Made by `std.ml.LabelEncoder.fit(values)`: the classes of the training values, in order.

| Method | What it does |
|---|---|
| `encode(value: Text) -> Int?` | The integer code of a label seen when fitting, or `None` for an unseen label. |
| `decode(code: Int) -> Text?` | The label of a code, or `None` when the code is out of range. |
| `classes() -> List[Text]` | The fitted classes in sorted order. |

### `std.ml.Features`

Made by `std.ml.Features.fit(train, target, numeric, categorical)`: everything learned from the training rows that turns a row into the input of a model. Because it is one value, the same scaling and encoding go wherever the model goes: an endpoint calls `transform` on its request, so a prediction cannot skip the preprocessing. `transform` gives the columns in the order of `names()`: the numeric ones, then one per class of each categorical one (`region=north`). A class not seen in training gives zeros, as scikit-learn's `OneHotEncoder(handle_unknown="ignore")`.

| Method | What it does |
|---|---|
| `transform(row: Map[Text, Float]) -> List[Float]` | Produces the feature vector of one row using the fitted statistics and encodings. |
| `names() -> List[Text]` | The feature names in the order of the produced vector. |
| `width() -> Int` | The number of features in the produced vector. |
| `target() -> Text` | The name of the target column, if one was given when fitting. |

### `std.optim.AdamW`

An `AdamW` optimizer with FP32 slots, also accepted by `std.lora.Trainer.new` (RFC 0053).

| Method | What it does |
|---|---|
| `step(tape: Tape, t: Int? = None, accumulator: Accumulator? = None) -> StepReport | () -> Int` | Applies one autograd update; with no arguments gives the update count of the native `AdamW` helper. |
| `set_schedule(schedule: Schedule) -> None` | Attaches an LR schedule to the optimizer. |
| `state() -> Map[Text, Tensor[f32, ...]]` | A flat map of FP32 moment, master-weight and step slots, suitable for saving. |
| `load_state(state: Map[Text, Tensor[f32, ...]]) -> Result[(), Text]` | Restores saved slots, checking their shapes against the watched parameters. |

### `std.optim.Optimizer`

Made by `std.optim.SGD.new`, `Adam.new` or `AdamW.new`: holds persistent moment and FP32 master slots keyed by parameter name.

| Method | What it does |
|---|---|
| `set_schedule(schedule: Schedule) -> None` | Attaches an LR schedule to the optimizer. |
| `state() -> Map[Text, Tensor[f32, ...]]` | A flat map of FP32 moment, master-weight and step slots, suitable for saving. |
| `load_state(state: Map[Text, Tensor[f32, ...]]) -> Result[(), Text]` | Restores saved slots, checking their shapes against the watched parameters. |
| `step(tape: Tape, t: Int? = None, accumulator: Accumulator? = None) -> StepReport` | Applies the gradients recorded on the tape to its parameters. AdamW keeps its moments and FP32 master slots in the optimizer. |

### `std.optim.StepReport`

Returned by `std.optim.step`: the step index, learning rate, pre-clip gradient norm and overflow flag.

| Method | What it does |
|---|---|
| `step() -> Int` | The 1-based optimizer update count. |
| `lr() -> Float` | The learning rate used by this step. |
| `grad_norm() -> Float` | The pre-clip L2 norm of the gradients. |
| `overflow() -> Bool` | Whether a gradient overflow was detected. |

### `std.autograd.Tape`

Made by `std.autograd.Tape.new()`: a dynamic multi-call reverse-mode recording over differentiable `std.tensor` operations.

| Method | What it does |
|---|---|
| `bind(name: Text, value: Tensor[f32, ..]) -> Tensor[f32, ..]` | Registers a parameter under `name` and returns it unchanged. The same call as `std.nn.bind(tape, name, value)`. |
| `backward(loss: Tensor[f32, 1], retain_graph: Bool = false, accumulate: Bool = false, scale: Float = 1.0) -> Grads` | Runs the reverse pass from `loss` and returns the gradients. The function form `std.autograd.backward` takes the tape as its first argument. |
| `retain_graph() -> None` | Keeps the graph after `backward` for another reverse pass. |
| `clear() -> None` | Drops nodes and gradients while keeping the current parameter values. |
| `checkpoint(segment: (Tape) -> R) -> R` | Records only the inputs and closure of `segment`, recomputing it during `backward`. |
| `param(name: Text) -> Tensor[f32, ..]` | The current value of a parameter, after the last optimizer step. The function form `std.nn.param` also checks the annotated shape. |

### `std.autograd.Var`

Made by `std.autograd.watch`: a long-lived parameter handle read with `value()` and queried with `requires_grad()`.

| Method | What it does |
|---|---|
| `value() -> Tensor` | The current value of the watched variable. |
| `requires_grad() -> Bool` | Whether the variable is trainable. |
| `freeze() -> None` | Freezes the variable, so its gradient is zero. |
| `name() -> Text` | The name given to `std.autograd.watch`. |

### `std.autograd.Grads`

Made by `std.autograd.backward`: gradients of the watched variables, read with `std.autograd.grad` or `get(name)`.

| Method | What it does |
|---|---|
| `get(name: Text) -> Tensor[f32, ..]` | The gradient of a parameter by name. The function forms `std.nn.grad` and `std.autograd.grad` also check the annotated shape. |

### `std.nn.Tape`

Made by `std.nn.Tape.new()`: the operations of one training step, the named parameters and their gradients. Create a new tape each iteration of the training loop.

| Method | What it does |
|---|---|
| `bind(name: Text, value: Tensor[f32, ..]) -> Tensor[f32, ..]` | Registers a parameter under `name` and returns it unchanged. The same call as `std.nn.bind(tape, name, value)`. |
| `backward(loss: Tensor[f32, 1], retain_graph: Bool = false, accumulate: Bool = false, scale: Float = 1.0) -> Grads` | Runs the reverse pass from `loss` and returns the gradients. The function form `std.autograd.backward` takes the tape as its first argument. |
| `retain_graph() -> None` | Keeps the graph after `backward` for another reverse pass. |
| `clear() -> None` | Drops nodes and gradients while keeping the current parameter values. |
| `checkpoint(segment: (Tape) -> R) -> R` | Records only the inputs and closure of `segment`, recomputing it during `backward`. |
| `param(name: Text) -> Tensor[f32, ..]` | The current value of a parameter, after the last optimizer step. The function form `std.nn.param` also checks the annotated shape. |

### `std.nn.Grads`

Made by `backward`: a gradient for each parameter of the tape, read by name with `get` or `std.nn.grad`.

| Method | What it does |
|---|---|
| `get(name: Text) -> Tensor[f32, ..]` | The gradient of a parameter by name. The function forms `std.nn.grad` and `std.autograd.grad` also check the annotated shape. |

### `std.nn.SGD`

Made by `std.nn.SGD.new(rate)`: plain stochastic gradient descent.

### `std.nn.Adam`

Made by `std.nn.Adam.new(rate, beta1, beta2, epsilon)`: Adam with bias correction and moments kept between steps.

### `std.nn.Optimizer`

Either `std.nn.SGD` or `std.nn.Adam`; both have `step(tape)`.

| Method | What it does |
|---|---|
| `set_schedule(schedule: Schedule) -> None` | Attaches an LR schedule to the optimizer. |
| `state() -> Map[Text, Tensor[f32, ...]]` | A flat map of FP32 moment, master-weight and step slots, suitable for saving. |
| `load_state(state: Map[Text, Tensor[f32, ...]]) -> Result[(), Text]` | Restores saved slots, checking their shapes against the watched parameters. |
| `step(tape: Tape, t: Int? = None, accumulator: Accumulator? = None) -> StepReport` | Applies the gradients recorded on the tape to its parameters. AdamW keeps its moments and FP32 master slots in the optimizer. |

### `std.ml.GBDT`

Made by `std.ml.GBDT.fit` / `fit_valid`: a fitted histogram gradient booster with its bin edges, trees, classes and feature importances. `std.model.save` writes the whole model.

| Method | What it does |
|---|---|
| `predict(x: Tensor[f32, N, D]) -> Tensor[f32, N]` | Predictions: probabilities for binary, labels for multiclass, values for regression. |
| `predict_proba(x: Tensor[f32, N, D]) -> Tensor[f32, ..]` | Class probabilities; `[N]` for binary, `[N, C]` for multiclass. |
| `importances() -> Map[Text, Float]` | Normalized split gain per feature, in the order `f0`, `f1`, ... of the columns used for fitting. |
| `best_iteration() -> Int` | The best iteration on the validation split. |
| `n_trees() -> Int` | The number of trees kept in the model. |
| `classes() -> List[Text]` | The classes in sorted order, for classification. |

### `std.ml.LogisticSGDModel`

Made by `std.ml.fit_logistic_sgd` / `fit_logistic_sgd_batches`: f64 weights and bias fitted by the native streaming logistic SGD kernel. `weights()` returns the `List[Float]` of `D` weights and `bias()` returns the intercept.

| Method | What it does |
|---|---|
| `weights() -> List[Float]` | The fitted f64 weight vector in feature order; use `std.tensor.from_vec` for a `Tensor[f64, D]`. |
| `bias() -> Float` | The fitted intercept; regularization is not applied to it. |

### `std.onnx.OnnxModel`

Made by `std.onnx.load(path)`: a model run by ONNX Runtime. Available in every build except `telvax-lite`.

| Method | What it does |
|---|---|
| `inputs() -> List[(Text, Text, List[Int])]` | The inputs of the model: name, element type (`float32`, `int64`...) and shape, `-1` for a dimension that is given at run time. |
| `outputs() -> List[(Text, Text, List[Int])]` | The outputs of the model, as `inputs`. |
| `run(inputs: Map[Text, OnnxValue]) -> Result[Map[Text, OnnxValue], Text]` | Runs the model on its inputs, by name, and gives every output by name. A missing input, a shape or an element type the model does not take is an `Err` with ONNX Runtime's message. Calls on one model run one after the other. |
| `save(value, path: Text) -> Result[None, Text]` | Writes `value` with the safetensors format to `path`, exactly as `std.model.save(value, path)` does (same bytes, same errors; RFC 0034). Load it back with `std.model.load`/`model.load`. Needs `fs.write`. |
| `run_batch(t: Tensor[f32, ..], chunk?: Int) -> Result[OnnxValue, Text]` | Runs the model on an f32 tensor whose first dimension is a batch: `std.tensor.stack` makes one from a list of images. `chunk` is the number of rows per ONNX Runtime call. Omit it to let the runtime pick one from the tensor shape (about 16 MB of input per call, clamped to 32-128 rows), pass a positive `Int` to set it, or pass 0 for one call over the whole batch. Fewer calls save dispatch but cost more to stack and split: 32-128 is the range to start tuning in, and a batch of a few thousand in one call is often slower than per-image `run`. The first model output is returned, with one row per input in the same order, so changing `chunk` does not change the result. A shape or element type the model does not take is a Text error. |

### `std.onnx.OnnxValue`

A tensor for or from a model, kept as ONNX Runtime has it, so an output goes back in as an input (the cache of a decoder) without becoming a list. Made from a Tensor by `std.onnx.from_tensor` (sharing its buffer), from a list by `std.onnx.ints` and `std.onnx.floats`, or given by `run`.

| Method | What it does |
|---|---|
| `shape() -> List[Int]` | The dimensions of the tensor. |
| `kind() -> Text` | The element type: `float32`, `int64` or `bool`. |
| `floats() -> List[Float]` | The values of a `float32` tensor, in row-major order. |
| `rows(width: Int) -> List[List[Float]]` | The values of a `float32` tensor as rows of `width` values, taken straight from the contiguous buffer in row-major order. `width` is normally the last dimension of a batch output, so `model.run_batch(batch).unwrap().rows(width)` gives one feature row per input without slicing a flat list in the interpreter (#580). It is an error when `width` is not positive or does not divide the number of values. |
| `ints() -> List[Int]` | The values of an `int64` or `bool` tensor, in row-major order. |
| `top_k(k: Int, normalize: Text) -> List[List[(Int, Float)]]` | For each vector along the last dimension of a `float32` tensor (each row of the logits), its `k` largest values with their positions, largest first; a tie goes to the lower position. `normalize` is `none`, `softmax` or `log_softmax`, applied to each vector first. In native code: the step of a beam search over a vocabulary of 60,000 tokens, or the label of each token of a tagger. |
| `take_rows(rows: List[Int]) -> OnnxValue` | The rows of the first dimension at `rows`, in that order, a row possibly more than once: the reordering of the cache of a decoder after a step of a beam search. |

### `std.tokenize.Tokenizer`

Made by `std.tokenize.load` or `std.tokenize.sentencepiece`: turns text into the ids a model takes, and back. Available in every build except `telvax-lite`; tokenizers is pure Rust.

| Method | What it does |
|---|---|
| `encode(text: Text) -> Result[Encoding, Text]` | The tokens of `text`, with the special tokens of the model. |
| `decode(ids: List[Int], skip_special: Bool) -> Result[Text, Text]` | The text of `ids`, without the special tokens when `skip_special`. |
| `id_of(token: Text) -> Int?` | The id of a token of the vocabulary (`</s>`, `<pad>`), or `None`. |

### `std.tokenize.Encoding`

What `Tokenizer.encode` made of a text: the ids, the tokens, where each one is in the text, and its word.

| Method | What it does |
|---|---|
| `ids() -> List[Int]` | The ids of the tokens, for the model. |
| `tokens() -> List[Text]` | The tokens as text. |
| `offsets() -> List[(Int, Int)]` | Where each token is in the text: the position of its first character and of the one after its last, in characters (as spaCy's `start_char` and `end_char`). A special token has `(0, 0)`. |
| `words() -> List[Int?]` | The word of the text each token belongs to, or `None` for a special token: the sub-words of one word have the same number. |

### `std.sparse.Sparse`

Made by `std.sparse.from_rows`, `from_triplets` or `from_dense`. A matrix of `f32` in compressed sparse row form: each row keeps its values that are not zero, in order of column, so memory grows with the number of those and not with rows times columns. It does not change: each method gives a new matrix. The shape is not part of the type, so the sizes of `matvec` and `matmul` are checked when they run. The products, sums and scaling run in native code.

| Method | What it does |
|---|---|
| `rows() -> Int` | The number of rows. |
| `cols() -> Int` | The number of columns. |
| `nnz() -> Int` | How many values are stored: the ones that are not zero. |
| `get(row: Int, col: Int) -> Float` | The value at a place, 0 when nothing is stored there. A place outside the matrix is an error. |
| `row(i: Int) -> List[(Int, Float)]` | The `(column, value)` pairs of row `i`, in order of column. |
| `select_rows(rows: List[Int]) -> Sparse` | The rows in the order given (a train/test split); a row given twice appears twice. |
| `select_cols(cols: List[Int]) -> Sparse` | The columns in the order given (the kept features): column `cols[j]` becomes column `j`. |
| `row_sums() -> List[Float]` | The sum of each row. |
| `col_sums() -> List[Float]` | The sum of each column. |
| `row_counts() -> List[Int]` | How many values each row stores. |
| `col_counts() -> List[Int]` | How many rows have a value in each column: the document frequency of a word. |
| `normalize_rows() -> Sparse` | Each row divided by its length (L2 norm), so it has length 1; an empty row stays empty. |
| `transpose() -> Sparse` | Rows become columns. |
| `scale(k: Float) -> Sparse` | Every value times `k`. |
| `scale_rows(weights: List[Float]) -> Sparse` | Row `i` times `weights[i]`; the list has one weight per row. |
| `scale_cols(weights: List[Float]) -> Sparse` | Column `j` times `weights[j]` (the idf weights of TF-IDF); the list has one weight per column. |
| `matvec(x: Tensor[f32, C]) -> Tensor[f32, R]` | The matrix times a vector with one value per column. Another length is an error. |
| `matmul(b: Tensor[f32, C, K]) -> Tensor[f32, R, K]` | The matrix times a dense matrix with one row per column of this one. Other sizes are an error. |
| `to_dense() -> Tensor[f32, R, C]` | The whole matrix as a dense tensor, zeros included: rows times columns values, so only for a small one. |

### `std.random.Generator`

Made by `std.random.Generator.new(seed)`. The algorithm is documented and fixed: xoshiro256** with its four 64-bit words filled by splitmix64 from the bits of the seed; `float` is the top 53 bits of a draw divided by 2^53; a whole number below `n` is drawn by Lemire's multiply-and-reject method, so all are equally likely; `shuffle` and `sample` are a Fisher-Yates shuffle from the front. Changing any of this would change what a program prints for a seed, so it is a breaking change. The numbers are not those of NumPy: a program is reproducible within Telvax. A `Generator` is a handle: the places that hold it draw from one sequence, and two calls at once are taken one after the other.

| Method | What it does |
|---|---|
| `int(low: Int, high: Int) -> Int` | The next whole number from `low` to `high`, both included, all equally likely. `low` above `high` is an error. |
| `float() -> Float` | The next number from 0 up to, not including, 1, with 53 random bits. |
| `choice(items: List[T]) -> T` | One item of the list, chosen at random. An empty list is an error. |
| `shuffle(items: List[T]) -> List[T]` | A new list with the same items in a random order. The list that was given is not changed. |
| `sample(items: List[T], n: Int) -> List[T]` | `n` different items of the list, in random order (a list of `n` places, not a draw with repeats). `n` is from 0 to the length of the list. The list that was given is not changed. |

### `std.time.Duration`

Made by `std.time.duration(seconds)`. A length of time stored as a number of seconds; `seconds`, `minutes`, `hours` and `days` read it in those units, `add` and `sub` combine two of them without changing either, and `compare` gives -1, 0 or 1. Two durations also add, subtract, compare and test equal as values; a `Timestamp` plus or minus a duration keeps its type and `date + 1` adds whole days (RFC 0040).

| Method | What it does |
|---|---|
| `seconds() -> Float` | The length as a number of seconds. |
| `minutes() -> Float` | The length in minutes (60 seconds). |
| `hours() -> Float` | The length in hours (3600 seconds). |
| `days() -> Float` | The length in days (86400 seconds). |
| `add(other: Duration) -> Duration` | The two lengths added, as a new duration. |
| `sub(other: Duration) -> Duration` | The other length taken away from this one, as a new duration. |
| `compare(other: Duration) -> Int` | -1, 0 or 1 when this duration is shorter, equal to or longer than the other. |

### `std.task.TaskHandle`

Handle to a background task started by `std.task.spawn`; check `is_done()`, request `cancel()` or bound the wait with `wait(timeout_seconds?)`.

| Method | What it does |
|---|---|
| `is_done() -> Bool` | Whether the background task has finished. |
| `cancel() -> Bool` | Requests cooperative cancellation of the task, checked between statements; returns whether it was still running. |
| `wait(timeout_seconds?: Float) -> Result[None, Text]` | Waits for the background task to finish, up to `timeout_seconds`; returns `Err` when the timeout expires. |

### `std.rate.RateLimiter`

Made by `std.rate.new(max, window_seconds)`. A sliding-window quota shared by every clone of the limiter, including `std.task.spawn` tasks on other threads and concurrent `@endpoint` requests. Call `acquire()` before each external request to cap the total rate (e.g. 60 req/min).

| Method | What it does |
|---|---|
| `acquire() -> None` | Blocks until a slot is free in the window, then consumes it. Safe to call from many tasks and requests at once. |
| `available() -> Int` | How many calls are still allowed in the current window, without blocking. |

### `std.cache.Cache`

Made by `std.cache.new(max, ttl_seconds)`. Keys are `Text`. Written `Cache[Text, V]` (or `Cache[V]`) in an annotation, its values are of type `V`: `set` checks them and `get` and `remove` give a `V?`. `get` and `set` count as a use of the key; an entry older than the ttl is not returned.

| Method | What it does |
|---|---|
| `get(key: Text) -> V?` | The value of the key, or `None` if it is not there or has expired. Counts as a use of the key. |
| `set(key: Text, value: V)` | Stores the value, replacing the old one. If the cache is full, the entry used least recently is dropped. |
| `remove(key: Text) -> V?` | Removes the key and gives its value, or `None`. |
| `clear() -> Int` | Removes every entry and says how many there were. |
| `len() -> Int` | How many entries there are (an expired one counts until it is met). |

### `std.http.Next`

The rest of the chain, as the second parameter of a `@middleware` function: `next(req)` runs the next middleware and the route and gives their `Response`, which the middleware may change (`.header(...)`, `.status(...)`) or return as it is. A middleware that does not call `next` answers with its own `Response` and the route does not run. `next` can be called once.

### `std.http.Sink`

What the producer of `Response.events` receives. `send(data)` writes one event, `event(name, data)` a named one and `comment(text)` a comment.

| Method | What it does |
|---|---|
| `send(data: Text)` | Writes one event. A `Text` is sent as it is, any other value as JSON. A text with several lines becomes several `data:` lines. If the client has gone, this is an error that ends the producer. |
| `event(name: Text, data: Text)` | Writes an event with a name (an `event:` line), such as `done`. |
| `comment(text: Text)` | Writes a comment line (starts with `:`). Clients ignore it; it keeps the connection open. |

### `std.db.sqlite.SqliteDb`

A persistent connection opened by `std.db.sqlite.open(path)`.

| Method | What it does |
|---|---|
| `execute(sql: Text, params?: List[Text | Int | Float | Bool | None]) -> Result[Int, Text]` | Runs an INSERT/UPDATE/DELETE (or a multi-statement script without params) on the persistent connection. |
| `query(sql: Text, params?: List[Text | Int | Float | Bool | None]) -> Result[Text, Text]` | Runs a SELECT on the persistent connection and returns rows as a JSON array as Text. |

### `std.db.postgres.PostgresClient`

Made by `PostgresClient.connect(url)`. Its methods `execute` and `query` run SQL on a PostgreSQL server. Needs `--live` and the `net` permission.

| Method | What it does |
|---|---|
| `execute(sql: Text, params) -> Result[Int, Text]` | Runs a statement and gives the number of rows it changed. `params` fill `$1`, `$2`, ... and are never written into the SQL: a list when they are of one type (`["a", "b"]`), a tuple when not (`("done", 3)`). `None` is `NULL`. |
| `query(sql: Text, params) -> Result[List[Row], Text]` | Runs a query and gives its rows as a list of a `type` of the program, which must be written down: `let rows: List[Job] = db.query(sql, [id])?`. A field is read from the column of the same name; `T?` allows `NULL`. `json` and `jsonb` come as `Text`; a `timestamptz`, `numeric` or `uuid` column must be cast in the SQL (`created_at::text`). |

### `std.http.Status`

An HTTP status with a message. The functions that make one are `std.http.Status.BadRequest` and the others listed under `http`.

### `std.ai.embeddings.OllamaEmbedder`

Made by `OllamaEmbedder.new(model)`. Its method `embed(text)` gives a `Tensor[f32, 768]`.

| Method | What it does |
|---|---|
| `embed(text: Text) -> Tensor[f32, 768]` | The embedding of the text. |

### `std.ai.llm.OpenAIClient`

Made by `OpenAIClient.new(model)`. `complete(prompt)` gives the answer to one prompt as `Text`; `chat(messages)` and `stream(messages, on_delta)` hold a conversation. The methods `with_system`, `temperature`, `max_tokens`, `stop`, `with_key` and `with_base_url` give a new client with that option, so a client can be set up once and shared. Live, it talks to any OpenAI-compatible server: `OPENAI_BASE_URL` or `with_base_url` (a local model, Gemini's OpenAI-compatible endpoint, ...).

| Method | What it does |
|---|---|
| `chat(messages: List[(Text, Text)]) -> Result[LlmReply, LlmError]` | Sends the conversation, a list of `(role, text)` with the roles `system`, `user` and `assistant` (the earlier turns are the memory), and gives the whole answer. The system prompt of `with_system` goes first. Offline it gives a fixed text that quotes the last message of the user. Needs `net` when live. |
| `stream(messages: List[(Text, Text)], on_delta: (Text) -> ()) -> Result[LlmReply, LlmError]` | Like `chat`, and calls `on_delta` with each piece of the answer as it comes, so a service can write it to the `Sink` of `Response.events` with no buffer. The whole answer is given at the end. An error of `on_delta` stops it. |
| `with_system(prompt: Text) -> OpenAIClient` | A client with this system prompt, sent first with each conversation. |
| `temperature(t: Float) -> OpenAIClient` | A client with this sampling temperature, from 0 to 2. |
| `max_tokens(n: Int) -> OpenAIClient` | A client whose answers are at most `n` tokens long. |
| `stop(words: List[Text]) -> OpenAIClient` | A client whose answers end before any of these texts. |
| `with_key(key: Text) -> OpenAIClient` | A client with this API key instead of `OPENAI_API_KEY`: the key a visitor gives, for instance. Without any key a live call is an `invalid_key` error. |
| `with_base_url(url: Text) -> OpenAIClient` | A client that talks to this OpenAI-compatible server instead of `OPENAI_BASE_URL` (`http://localhost:11434/v1` for Ollama). |
| `complete(prompt: Text) -> Text` | The model's answer to the prompt. |
| `with_tools(tools: List[Text]) -> OpenAIClient` | Sets JSON tool/function schemas to send in the `tools` field of `/chat/completions`. |
| `tool_choice(choice: Text) -> OpenAIClient` | Sets `tool_choice` (`"auto"`, `"none"`, `"required"` or a tool name). |
| `response_format(format: Text) -> OpenAIClient` | Sets `response_format` as a JSON object (e.g. `{"type":"json_object"}` or a `json_schema` object). |

### `std.ai.llm.LlmReply`

What `chat` and `stream` give: the text of the answer, why the model stopped, and the tokens it counted.

| Method | What it does |
|---|---|
| `text() -> Text` | The answer. |
| `stop_reason() -> Text` | Why the model stopped: `stop` (it was done), `length` (`max_tokens` was reached), ... |
| `input_tokens() -> Int` | The tokens of the conversation, as the server counted them (0 when it does not say). |
| `output_tokens() -> Int` | The tokens of the answer, as the server counted them (0 when it does not say). |
| `tool_calls() -> List[Text]` | Tool calls returned by the provider as JSON objects with `id`, `type` and `function.name`/`function.arguments`; empty when the model did not call a tool. |

### `std.ai.llm.LlmError`

Why `chat` or `stream` failed, as a `kind` a program can test (`if e.kind() == "rate_limit"`): `invalid_key`, `model_not_found`, `rate_limit` (with `retry_after`), `refused` (the content filter), `timeout`, `server`, `network` or `bad_request`, and a `message` for people.

| Method | What it does |
|---|---|
| `kind() -> Text` | `invalid_key`, `model_not_found`, `rate_limit`, `refused`, `timeout`, `server`, `network` or `bad_request`. |
| `message() -> Text` | What happened, for a log or a person. |
| `retry_after() -> Float?` | For `rate_limit`, the seconds the server asked to wait, when it said. |

### `std.db.pgvector.PgVectorClient`

Made by `PgVectorClient.connect(url)`. Its methods store vectors with `insert` and build a search with `search_collection`, `with_vector` and `limit`; `execute` runs it and gives rows with `id`, `text` and `score`. The most similar come first; the default limit is 10.

| Method | What it does |
|---|---|
| `insert(collection: Text, id: Text, text: Text, vector: Tensor[f32, 768])` | Stores a document with its vector in a collection. |
| `search_collection(collection: Text) -> VectorQuery` | Starts a search in a collection. |
| `with_vector(vector: Tensor[f32, 768]) -> VectorQuery` | On a query: sets the vector to search for. A search needs one. |
| `limit(n: Int) -> VectorQuery` | On a query: sets how many rows to return; the default is 10. |
| `execute() -> List` | On a query: runs the search. The rows have `id`, `text` and `score`, the most similar first. |

### `std.db.pgvector.VectorQuery`

A search being built: the value of `search_collection`, `with_vector` and `limit`, and the argument of `execute`.

### `std.vecstore.VecStore`

Made by `std.vecstore.new(dim, metric)` with the annotation `VecStore[D, Row]`, or read from a safetensors file by `std.vecstore.load`. `D` is a literal dimension (or a type parameter in a generic function) and `Row` is a struct whose fields are numbers, bools or texts. `insert` takes a `Tensor[f32, D]` and a `Row` and gives an id; `search` gives `(score, Row)` pairs in a deterministic order; `remove`, `len`, `dim` and `metric` read or change it; `save` writes it. Every method works in the interpreter and needs no remote service. The native backend diagnoses a vector store as unsupported.

### `std.lora.Options`

LoRA rank, alpha, dropout, target projections and rsLoRA flag made by `std.lora.Options::new`.

| Method | What it does |
|---|---|
| `scale() -> Float` | The adapter scaling `alpha / r`, or `alpha / sqrt(r)` when `use_rslora` is set. |
| `r() -> Int` | The adapter rank. |
| `alpha() -> Float` | The LoRA scaling alpha. |
| `dropout() -> Float` | The LoRA dropout probability. |

### `std.lora.LoRAModel`

A `CausalLM` wrapped with trainable low-rank adapters; its base weights are frozen.

| Method | What it does |
|---|---|
| `set_eval(eval: Bool) -> ()` | Enables (`true`) or disables LoRA dropout. |
| `merge() -> Result[(), Text]` | Folds the adapters into the frozen base weights in place. |
| `unmerge() -> Result[(), Text]` | Restores the original base weights by subtracting the folded delta. |
| `merged_model() -> Result[CausalLM, Text]` | Returns a plain `CausalLM` with the adapters folded in. |
| `save_adapter(dir: Text) -> Result[(), Text]` | Writes PEFT `adapter_model.safetensors` and `adapter_config.json`. |
| `load_adapter(dir: Text) -> Result[(), Text]` | Restores PEFT adapter weights, validating rank and targets. |
| `save_merged(dir: Text) -> Result[(), Text]` | Writes a Hugging Face model directory readable by `std.transformer.load`. |
| `forward(input_ids: Tensor[i64, B, T]) -> Tensor[f32, B, T, V]` | Logits of the wrapped model including the LoRA delta. |
| `logits(input_ids: Tensor[i64, B, T]) -> Tensor[f32, B, T, V]` | Alias of `forward`. |
| `sft_loss(batch: Batch) -> Tensor[f32, 1]` | Mean shifted cross-entropy with `-100` labels ignored. |

### `std.lora.LoraTrainer`

Native training state: AdamW slots, cosine schedule, gradient accumulator and RNG (RFC 0053/0054).

| Method | What it does |
|---|---|
| `step() -> Int` | Number of completed optimizer steps. |
| `lr() -> Float` | Current learning rate from the schedule. |
| `optimizer() -> AdamW` | The optimizer with its FP32 slots. |
| `rng() -> Generator` | A generator at the current xoshiro256** RNG state. |
| `rng_state() -> List[Int]` | The 4×u64 xoshiro256** state for checkpoints. |

### `std.quantization.QuantizedTensor`

Blockwise NF4 codes, absmax and optional double quantization made by `std.quantization.quantize_nf4`.

| Method | What it does |
|---|---|
| `dequantize() -> Tensor` | Dequantized weights in the compute dtype. |
| `shape() -> List[Int]` | The `[Out, In]` shape of the quantized weight. |
| `compute_dtype() -> Text` | The compute dtype (`bf16` or `f16`). |
| `block_size() -> Int` | The NF4 absmax block size. |
| `double_quant() -> Bool` | Whether absmax double quantization is enabled. |

### `std.optim.Schedule`

A cosine learning-rate schedule with warmup made by `std.optim.CosineSchedule::new`.

| Method | What it does |
|---|---|
| `lr() -> Float` | The learning rate at the current schedule step. |
| `step(t: Int) -> Float` | The learning-rate multiplier at 0-based step `t`. |

### `std.optim.Accumulator`

Averages gradients over several micro-batches before an optimizer step.

| Method | What it does |
|---|---|
| `backward(tape: Tape, loss: Tensor[d, ...]) -> None` | Calls `backward` with `accumulate = true` and `scale = 1 / microsteps` and counts one call. |
| `ready() -> Bool` | Whether all `microsteps` backward calls have been made. |

### `std.data.Dataset`

A list of `prompt`/`completion` records read from JSONL or Parquet.

| Method | What it does |
|---|---|
| `len() -> Int` | The number of SFT records. |
| `records() -> List[Map[Text, Text]]` | The prompt/completion records. |

### `std.data.EncodedDataset`

Tokenized `input_ids`/`labels` samples with prompt tokens masked as `-100`.

| Method | What it does |
|---|---|
| `len() -> Int` | The number of encoded samples. |
| `samples() -> List[Map[Text, List[Int]]]` | The `input_ids` and masked `labels` of every sample. |
| `eos_token_id() -> Int` | The EOS token id used during encoding. |
| `pad_token_id() -> Int` | The pad token id used when batching. |

### `std.data.Batch`

Right-padded `input_ids`, `labels` and `attention_mask` tensors for one SFT step.

| Method | What it does |
|---|---|
| `input_ids() -> Tensor` | Right-padded input ids `[B, T]`. |
| `labels() -> Tensor` | Right-padded labels with `-100` on prompt and pad tokens. |
| `attention_mask() -> Tensor` | `true` for real tokens, `false` for padding. |

### `std.checkpoint.State`

A pure snapshot of parameters, optimizer, schedule, RNG, step/epoch and metadata.

| Method | What it does |
|---|---|
| `step() -> Int` | The saved training step. |
| `epoch() -> Int` | The saved epoch. |
| `seed() -> Int` | The saved base seed. |
| `params() -> Map[Text, Tensor]` | The saved parameter tensors. |
| `meta() -> Map[Text, Text]` | The saved metadata map. |
| `optimizer() -> Result[AdamW, Text]` | The restored AdamW optimizer and FP32 slots. |
| `schedule() -> Result[Schedule, Text]` | The restored cosine schedule. |
| `rng() -> Result[Generator, Text]` | A generator restored to the saved xoshiro256** state. |

### `std.eval.LatencyReport`

Measured `p50_ms`, `p95_ms`, `ttft_ms` and `tokens_per_s` from `std.eval.latency`.

| Method | What it does |
|---|---|
| `p50_ms() -> Float` | Median request latency in milliseconds. |
| `p95_ms() -> Float` | 95th percentile request latency in milliseconds. |
| `ttft_ms() -> Float` | Median time to first token in milliseconds. |
| `tokens_per_s() -> Float` | Generated tokens divided by total generation seconds. |
| `warmup() -> Int` | Number of warmup runs. |
| `runs() -> Int` | Number of measured runs. |
| `to_json() -> Value` | The report as a JSON value. |

## Methods

The methods the language gives to its own types. `T`, `U`, `E` stand for any type.

### `Text`

| Method | What it does |
|---|---|
| `is_empty() -> Bool` | Whether the text has no characters. |
| `len() -> u64` | The length in bytes (a letter with an accent is more than one). |
| `trim() -> Text` | Removes whitespace at both ends. |
| `trim_start() -> Text` | Removes whitespace at the start. |
| `trim_end() -> Text` | Removes whitespace at the end. |
| `strip_prefix(prefix: Text) -> Text?` | The text without `prefix`, or `None` when it does not begin with it. |
| `strip_suffix(suffix: Text) -> Text?` | The text without `suffix`, or `None` when it does not end with it. |
| `split_once(sep: Text) -> (Text, Text)?` | The text before and after the first `sep` as a pair in an option, or `None` when `sep` is absent. An empty separator is an error. |
| `rsplit(sep: Text) -> List[Text]` | The pieces separated by `sep`, from the right: the last piece comes first. `len()` counts bytes but the separator is compared as text; an empty separator is an error. |
| `pad_left(n, fill: Text) -> Text` | Pads on the left with the one-character `fill` until the text has `n` characters (`len()` still counts bytes). A text already that long is unchanged; a negative `n` or a `fill` of another length is an error. |
| `pad_right(n, fill: Text) -> Text` | Pads on the right with the one-character `fill` until the text has `n` characters. The same limits as `pad_left` apply. |
| `count(part: Text) -> u64` | How many times `part` appears without overlapping. An empty `part` is an error. |
| `is_digit() -> Bool` | Whether the text is exactly one Unicode numeric character (`'7'`, `'²'`). An empty or longer text is false. |
| `is_alpha() -> Bool` | Whether the text is exactly one Unicode alphabetic character (`'a'`, `'é'`). An empty or longer text is false. |
| `is_upper() -> Bool` | Whether the text is exactly one uppercase character (`'A'`, `'É'`). An empty or longer text is false. |
| `to_title() -> Text` | The text in title case: each word starts with an uppercase character and the rest is lower case. `len()` counts bytes, not characters. |
| `to_lowercase() -> Text` | The text in lower case. |
| `to_uppercase() -> Text` | The text in upper case. |
| `contains(part: Text) -> Bool` | Whether `part` appears in the text. |
| `starts_with(prefix: Text) -> Bool` | Whether the text begins with `prefix`. |
| `ends_with(suffix: Text) -> Bool` | Whether the text ends with `suffix`. |
| `replace(from: Text, to: Text) -> Text` | Every `from` replaced by `to`. |
| `split(sep: Text) -> List[Text]` | Cuts the text at every `sep`. An empty `sep` is an error. |
| `find(part: Text) -> u64?` | The byte position of the first `part`, or `None`. |
| `to_int() -> i64?` | The text as an `Int`, ignoring whitespace at the ends, or `None` if it is not one. |
| `to_float() -> f64?` | The text as a `Float`, ignoring whitespace at the ends, or `None`. |
| `chars() -> List[Text]` | The characters, each as a `Text`. |
| `lines() -> List[Text]` | The lines, without their line breaks. |
| `slice(start, end) -> Text` | The characters from `start` up to `end`; see `std.text.slice`. |

### `List`

| Method | What it does |
|---|---|
| `is_empty() -> Bool` | Whether the list has no items. |
| `len() -> u64` | The number of items. |
| `push(x: T)` | Adds an item at the end. Lists are shared: every name for the list sees it. |
| `insert(i, x: T)` | See `std.iter.insert`. |
| `remove(i) -> T?` | See `std.iter.remove`. |
| `append(other: List[T])` | See `std.iter.append`. |
| `push_all(other: List[T])` | See `std.iter.push_all`. |
| `unique() -> List[T]` | See `std.iter.unique`. |
| `flat_map(f: (T) -> List[U]) -> List[U]` | See `std.iter.flat_map`. |
| `group_by(f: (T) -> K) -> Map[K, List[T]]` | See `std.iter.group_by`. |
| `sort_by(before: (T, T) -> Bool)` | See `std.iter.sort_by`. |
| `sort_by_key(f: (T) -> K)` | See `std.iter.sort_by_key`. |
| `index_of(x: T) -> u64?` | See `std.iter.index_of`. |
| `chunks(n) -> List[List[T]]` | See `std.iter.chunks`. |
| `windows(n) -> List[List[T]]` | See `std.iter.windows`. |
| `min_by(f: (T) -> K) -> T?` | See `std.iter.min_by`. |
| `max_by(f: (T) -> K) -> T?` | See `std.iter.max_by`. |
| `contains(x: T) -> Bool` | Whether an item equal to `x` is in the list. |
| `first() -> T?` | The first item, or `None`. |
| `last() -> T?` | The last item, or `None`. |
| `pop() -> T?` | Removes and returns the last item, or `None`. |
| `get(i) -> T?` | The item at position `i`, or `None` if there is none. A negative `i` gives `None`. |
| `sort()` | Orders the list in place, smallest first. The items must be numbers, text or `Bool`. |
| `reverse()` | Reverses the list in place. |
| `map(f: (T) -> U) -> List[U]` | See `std.iter.map`. |
| `filter(f: (T) -> Bool) -> List[T]` | See `std.iter.filter`. |
| `take(n) -> List[T]` | See `std.iter.take`. |
| `skip(n) -> List[T]` | See `std.iter.skip`. |
| `count(f: (T) -> Bool) -> u64` | How many items make `f` true. |
| `any(f: (T) -> Bool) -> Bool` | See `std.iter.any`. |
| `all(f: (T) -> Bool) -> Bool` | See `std.iter.all`. |
| `find(f: (T) -> Bool) -> T?` | See `std.iter.find`. |
| `for_each(f: (T) -> ())` | See `std.iter.for_each`. |
| `fold(init: A, f: (A, T) -> A) -> A` | See `std.iter.fold`. |
| `enumerate() -> List[(u64, T)]` | See `std.iter.enumerate`. |
| `zip(other: List[U]) -> List[(T, U)]` | See `std.iter.zip`. |
| `sum() -> T` | See `std.iter.sum`. |
| `min() -> T?` | See `std.iter.min`. |
| `max() -> T?` | See `std.iter.max`. |
| `join(sep: Text) -> Text` | See `std.string.join`. |
| `slice(start, end) -> List[T]` | See `std.iter.slice`. |

### `Option`

| Method | What it does |
|---|---|
| `is_some() -> Bool` | Whether there is a value. |
| `is_none() -> Bool` | Whether there is no value. |
| `unwrap() -> T` | The value. `None` is an error. |
| `unwrap_or(default: T) -> T` | The value, or `default` for `None`. |
| `unwrap_or_else(f: () -> T) -> T` | The value, or the result of `f()` for `None`. |
| `expect(message: Text) -> T` | The value. `None` is an error with your message. |
| `map(f: (T) -> U) -> U?` | `Some(f(value))`, or `None` for `None`. |
| `and_then(f: (T) -> U?) -> U?` | `f(value)`, which is itself an option, or `None` for `None`. |
| `filter(f: (T) -> Bool) -> T?` | The option itself if there is a value and `f(value)` is true, otherwise `None`. |
| `ok_or(error: E) -> Result[T, E]` | `Ok(value)`, or `Err(error)` for `None`. |

### `Result`

| Method | What it does |
|---|---|
| `is_ok() -> Bool` | Whether it is an `Ok`. |
| `is_err() -> Bool` | Whether it is an `Err`. |
| `unwrap() -> T` | The value of an `Ok`. An `Err` is an error. |
| `expect(message: Text) -> T` | The value of an `Ok`. An `Err` is an error with your message. |
| `unwrap_or(default: T) -> T` | The value of an `Ok`, or `default` for an `Err`. |
| `unwrap_or_else(f: (E) -> T) -> T` | The value of an `Ok`, or `f(error)` for an `Err`. |
| `map(f: (T) -> U) -> Result[U, E]` | Applies `f` to the value of an `Ok`; an `Err` stays as it is. |
| `map_err(f: (E) -> F) -> Result[T, F]` | Applies `f` to the error of an `Err`; an `Ok` stays as it is. |
| `and_then(f: (T) -> Result[U, E]) -> Result[U, E]` | For an `Ok`, `f(value)`, which is itself a `Result` with the same error type; an `Err` stays as it is. |
| `ok() -> T?` | `Some(value)` for an `Ok`, otherwise `None`. |
| `err() -> E?` | `Some(error)` for an `Err`, otherwise `None`. |

### `Map`

| Method | What it does |
|---|---|
| `insert(key: K, value: V)` | Sets the value of a key, replacing the old one. Maps are shared like lists. |
| `get(key: K) -> V?` | The value of a key, or `None`. |
| `get_or(key: K, default: V) -> V` | See `std.map.get_or`. |
| `update(key: K, f: (V?) -> V?)` | See `std.map.update`. |
| `remove(key: K) -> V?` | Removes a key and returns its value, or `None`. |
| `contains_key(key: K) -> Bool` | Whether the key is in the map. |
| `len() -> u64` | The number of entries. |
| `is_empty() -> Bool` | Whether the map has no entries. |
| `keys() -> List[K]` | The keys, in key order. |
| `values() -> List[V]` | The values, in key order. |
| `entries() -> List[(K, V)]` | The `(key, value)` pairs, in key order. |

### `Set`

| Method | What it does |
|---|---|
| `insert(item: T)` | Adds an item. Sets are shared like maps. |
| `insert_all(items: List[T])` | Adds a whole list in one runtime call. |
| `remove(item: T)` | Takes an item away; one that is not there changes nothing. |
| `contains(item: T) -> Bool` | Whether the item is in the set; `x in s` writes the same check. |
| `contains_all(items: List[T]) -> List[Bool]` | Whether each item of a list is present, in one runtime call. |
| `count_present(items: List[T]) -> u64` | How many items of a list are present, in one runtime call. |
| `len() -> u64` | The number of different items. |
| `is_empty() -> Bool` | Whether the set has no items. |
| `to_list() -> List[T]` | The items as a list, in the deterministic order of map keys. |
| `union(other: Set[T]) -> Set[T]` | See `std.set.union`. |
| `intersection(other: Set[T]) -> Set[T]` | See `std.set.intersection`. |
| `difference(other: Set[T]) -> Set[T]` | See `std.set.difference`. |
| `is_subset(other: Set[T]) -> Bool` | See `std.set.is_subset`. |

### `Table`

| Method | What it does |
|---|---|
| `len() -> u64` | The number of rows. |
| `is_empty() -> Bool` | Whether the table has no rows. |
| `to_rows() -> List[row]` | See `std.table.to_rows`. |
| `sql(query: Text, u: Table, v: Table, w: Table) -> Table` | See `std.table.sql`. |
| `filter(keep: (row) -> Bool) -> Table` | See `std.table.filter`. |
| `map(f: (row) -> row) -> Table` | See `std.table.map`. |
| `take(n: Int) -> Table` | See `std.table.take`. |
| `collect() -> Table` | See `std.table.collect`. |
| `head(n: Int) -> Table` | See `std.table.head`. |
| `tail(n: Int) -> Table` | See `std.table.tail`. |
| `sort_by(column: Text) -> Table` | See `std.table.sort_by`. |
| `sort_by_desc(column: Text) -> Table` | See `std.table.sort_by_desc`. |
| `concat(other: Table) -> Table` | See `std.table.concat`. |
| `split(rows: Int) -> List[Table]` | See `std.table.split`. |
| `select(columns: List[Text]) -> Table` | See `std.table.select`. |
| `dropna(columns: List[Text]) -> Table` | See `std.table.dropna`. |
| `sample(n: Int, seed: Int) -> Table` | See `std.table.sample`. |
| `with_column(name: Text, f: (row) -> T) -> Table` | See `std.table.with_column`. |
| `group_by(keys: List[Text], aggregations: List[Text]) -> Table` | See `std.table.group_by`. |
| `left_join(u: Table, on: List[Text], suffix: Text) -> Table` | See `std.table.left_join`. |
| `inner_join(u: Table, on: List[Text], suffix: Text) -> Table` | See `std.table.inner_join`. |
| `right_join(u: Table, on: List[Text], suffix: Text) -> Table` | See `std.table.right_join`. |
| `pivot(index: Text, column: Text, values: List[Text], categories: List[Text]) -> Table` | See `std.table.pivot`. |
| `melt(id: List[Text], value: List[Text], variable: Text, value_name: Text) -> Table` | See `std.table.melt`. |
| `rolling(name: Text, n: Int, f: (window: List[row]) -> V) -> Table` | See `std.table.rolling`. |
| `rolling_by(name: Text, time: Text, duration: Duration, f: (window: List[row]) -> V) -> Table` | See `std.table.rolling_by`. |
| `resample(time: Text, interval: Text, name: Text, f: (window: List[row]) -> V) -> Table` | See `std.table.resample`. |
| `resample_in_zone(time: Text, interval: Text, name: Text, zone: Text, f: (window: List[row]) -> V) -> Table` | See `std.table.resample_in_zone`. |
| `shift(name: Text, n: Int) -> Table` | See `std.table.shift`. |
| `diff(name: Text, n: Int) -> Table` | See `std.table.diff`. |
| `cum_sum(name: Text) -> Table` | See `std.table.cum_sum`. |
| `rank(name: Text) -> Table` | See `std.table.rank`. |

### `Tensor`

| Method | What it does |
|---|---|
| `add(other) -> Tensor` | See `std.tensor.add`. |
| `sub(other) -> Tensor` | See `std.tensor.sub`. |
| `mul(other) -> Tensor` | See `std.tensor.mul`. |
| `div(other) -> Tensor` | See `std.tensor.div`. |
| `scale(k) -> Tensor` | See `std.tensor.scale`. |
| `relu() -> Tensor` | See `std.tensor.relu`. |
| `sigmoid() -> Tensor` | See `std.tensor.sigmoid`. |
| `ln() -> Tensor` | See `std.tensor.ln`. |
| `exp() -> Tensor` | See `std.tensor.exp`. |
| `asin() -> Tensor` | See `std.tensor.asin`. |
| `acos() -> Tensor` | See `std.tensor.acos`. |
| `atan() -> Tensor` | See `std.tensor.atan`. |
| `sinh() -> Tensor` | See `std.tensor.sinh`. |
| `cosh() -> Tensor` | See `std.tensor.cosh`. |
| `tanh() -> Tensor` | See `std.tensor.tanh`. |
| `cbrt() -> Tensor` | See `std.tensor.cbrt`. |
| `sign() -> Tensor` | See `std.tensor.sign`. |
| `softmax() -> Tensor` | See `std.tensor.softmax`. |
| `sum() -> number` | See `std.tensor.sum`. |
| `mean() -> number` | See `std.tensor.mean`. |
| `argmax() -> u64` | See `std.tensor.argmax`. |
| `dot(other) -> number` | See `std.tensor.dot`. |
| `matmul(other) -> Tensor` | See `std.tensor.matmul`. |
| `transpose() -> Tensor` | See `std.tensor.transpose`. |
| `reshape(shape) -> Tensor` | See `std.tensor.reshape`. |
| `to_vec() -> List` | See `std.tensor.to_vec`. |

## Light-syntax inference (RFC 0056)

When a parameter annotation is left out, its type is inferred from its default expression and from its uses at call sites across the whole module (defaults first, then a deterministic fixed point in source order). Integer literals in an inferred context default to `Int`, while explicit `i32` annotations keep the existing literal default. An omitted `->` is inferred from the body's tail or `return` expressions, including `main`. A constructor `Name(field: expr, ...)` with no declared `type Name` synthesises a structural record named `Name`, whose fields unify with `.field` accesses in callers. See RFC 0056 for the named diagnostics (`E-INFER-PARAM`, `E-INFER-RETURN`, `E-INFER-AMBIGUOUS`, `E-INFER-DEFAULT`, `E-PARQUET-PATH`, `E-PARQUET-TYPE`, `E-SQL-SCHEMA`, `E-RECORD-FIELDS`, `E-RECORD-CONFLICT`, `E-RECORD-FIELD`).

One canonical helper is consumed by the native vector kernels rather than by a Telvax call site and is seeded from the kernel contract when its parameters remain open: `fn dot(a: List[Float], b: List[Float]) -> Float` (the `a[i] * b[i]` accumulation body). No other uncalled function receives an implicit type.
