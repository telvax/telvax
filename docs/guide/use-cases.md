# Use cases

What Telvax is good for, with a program for each case that you can run from the repository root.
Every program below is in [`examples/`](../../examples) and is run by the commands shown.

| You want to | Look at | Runs with |
|---|---|---|
| Summarise a CSV or Parquet file | [`dataframe/sales.tvx`](../../examples/dataframe/sales.tvx) | `telvax run` |
| Check the shapes of a model before it runs | [`ml/forward.tvx`](../../examples/ml/forward.tvx) | `telvax run` |
| Serve a function over HTTP | [`service/sentiment.tvx`](../../examples/service/sentiment.tvx) | `telvax serve` |
| Build a RAG service | [`rag-service.tvx`](../../examples/rag-service.tvx) | `telvax serve` |
| Process text | [`text/word-count.tvx`](../../examples/text/word-count.tvx) | `telvax run` |
| Handle errors without exceptions | [`errors/parse-config.tvx`](../../examples/errors/parse-config.tvx) | `telvax run` |
| Write plain numeric code | [`basics/primes.tvx`](../../examples/basics/primes.tvx) | `telvax run`, or native with `telvax build` |

## 1. Data analysis on tables

A table is an Arrow table whose column names and types are worked out from the file or from a
structural record constructor, and checked before the program runs. `read_csv` infers nullable
columns (`T?`); to require non-nullable numeric columns, write a row type (e.g. `type Sale`) and
annotate the read. A column is read as a tensor without copying it.

```telvax
fn main():
    sales = read_csv("examples/dataframe/sales.csv")
    mean = sales.sql("SELECT AVG(price) AS mean_price FROM t")
    for row in mean:
        print(f"mean price: {row.mean_price}")

    by_region = sales.sql("SELECT region, SUM(units * price) AS revenue FROM t GROUP BY region ORDER BY revenue DESC")
    for row in by_region:
        print(f"{row.region}: {row.revenue}")
```

```sh
telvax run examples/dataframe/sales.tvx main
```

Use it for reports, feature preparation and quick checks of a data file. A misspelled column is a compile error instead of a failure halfway through a run. SQL (and Parquet) need the full build; `telvax-lite` keeps tables in memory and reads CSV.

## 2. Models whose shapes are checked

Tensor shapes are part of the type, so a matrix product of mismatched shapes does not compile:

```telvax
fn layer1(x, w):
    x.matmul(w).relu()

fn main():
    x = tensor.from_rows([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    w = tensor.from_rows([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    print(layer1(x, w))
```

```sh
telvax run examples/ml/forward.tvx main
telvax run examples/ml/forward.tvx main --device gpu      # needs a build with --features gpu
telvax run examples/ml/forward.tvx main --quantize int8   # int8 matrix products
```

Change the second row of `w` in `main` to `[7.0, 8.0]` (a `[4, 2]` tensor) and `telvax check` reports
``matmul inner dimensions differ: 3 and 4`` at the call. Shape checking works on inferred types too.
Weights come from `std.tensor.from_vec` here; a real model would load them from a file or a table.

## 3. Serving a function over HTTP

`@endpoint` turns a function into a route. The parameter type is the JSON body and is validated
for you; `Err(Status.BadRequest(...))` becomes a 400.

```telvax ignore
@endpoint(POST, "/v1/sentiment")
fn sentiment(input):
    if input.text.is_empty():
        return Err(Status.BadRequest("empty text"))
```

```sh
telvax serve examples/service/sentiment.tvx
curl -XPOST localhost:8080/v1/sentiment -H 'content-type: application/json' -d '{"text":"great and good"}'
# {"label":"positive","score":2}
curl -XPOST localhost:8080/v1/sentiment -H 'content-type: application/json' -d '{"text":""}'
# {"error":"empty text"}   (HTTP 400)
```

To ship it, `telvax build --serve examples/service/sentiment.tvx -o service --dockerfile` produces one
binary with the program embedded, plus a Dockerfile.

## 4. Retrieval-augmented generation

[`examples/rag-service.tvx`](../../examples/rag-service.tvx) embeds a question, searches a vector
store, builds a prompt from the hits and asks a model, as one `@endpoint`. Stages are chained with
`|>`:

```telvax ignore
answer = prompt |> llm.complete() |> std.text.trim()
```

```sh
telvax serve examples/rag-service.tvx          # offline stand-ins for the model and the database
telvax serve examples/rag-service.tvx --live   # Ollama, OpenAI and PostgreSQL with pgvector
```

The offline mode lets you develop and test the service without any of those running. `--live`
talks to the real ones.

## 5. Text processing

`Text`, `List` and `Map` have the methods you expect, and `List` has iterator methods (`map`,
`filter`, `fold`, `sum`, `enumerate`, `zip`, ...):

```telvax
fn count_words(text):
    counts = std.map.new()
    for word in text.to_lowercase().split(" "):
        seen = counts.get(word).unwrap_or(0)
        counts.insert(word, seen + 1)
    counts

fn main():
    print(count_words("a b a"))
```

```sh
telvax run examples/text/word-count.tvx main
```

## 6. Errors as values

There are no exceptions. A function that can fail returns `Result[T, E]` or `T?`, `match`
must cover every case, and `?` passes an error up to the caller.

```telvax ignore
fn port_of(line):
    let key, value = split_pair(line)?
```

```sh
telvax run examples/errors/parse-config.tvx main
```

## 7. Plain numeric code, interpreted or native

Integers, floats, loops and types of your own also work as an ordinary language. The interpreter runs
anything; the native backend (`--features llvm`) compiles the subset described in the
[README](../../README.md#language-notes).

```sh
telvax run examples/basics/primes.tvx main
telvax build examples/basics/primes.tvx -o primes     # native, needs --features llvm
```

## 7b. Script mode: shorter data programs

When the schema is in the file rather than in the source, write the pipeline with bare
assignments and let errors propagate:

```telvax
fn preprocess(path):
    img = image.load(path)
    Ok(img)

@endpoint(POST, "/predict")
fn predict(req):  # dynamic JSON payload
    model = onnx.load("backbone.onnx")
    path = req.path
    px = preprocess(path)
    Ok({"path": path, "model": model})
```

`frame.read_csv(path)`, `frame.rows()` and `frame.column(name)` read a CSV without declaring
a row type; `Table[Row]` and struct payloads remain available when you want static checks.
`model.save(value, path)` saves with `std.model.save` semantics. The complete example is
`benchmarks/fruit-classification/classify_script.tvx`.

## Beyond one file

* **Several files and packages:** `from util import helper` and `tvpm`, see the [tour](tour.md#modules-and-packages).
* **Many machines:** `std.dist.map` with `telvax worker`, see the [tour](tour.md#distribution).
* **From Python:** the `python/` module exchanges Arrow tables and NumPy arrays without copying.
* **In the browser:** the playground runs the checker and interpreter as WebAssembly.
* **Editor:** `telvax lsp` and the VS Code extension give diagnostics, hover and completion.

## When Telvax is not the right tool yet

The 1.x core and the edition 2026 syntax are stable. The native backend still covers a small subset,
and PTX and StableHLO output has not been run on NVIDIA GPUs or TPUs.
[`docs/design/status.md`](../design/status.md) lists what was verified and how.

## 11. Kaggle competitions

Kaggle accepts two kinds of submission. A **file submission** is a CSV or Parquet file you upload; a
**notebook submission** is a Kaggle Notebook that the host reruns and that must write the submission
file itself. Telvax can generate either.

### File submissions

Run Telvax locally and upload the result. [`examples/kaggle/submission.tvx`](../examples/kaggle/submission.tvx)
reads the competition CSVs with declared row types, fits `std.ml.Features` on the training split only,
and writes a typed `submission.parquet`:

```sh
telvax run examples/kaggle/submission.tvx main
```

`write_parquet` needs the full build; `telvax-lite` fails with a clear diagnostic. `write_csv` works in
both. A misspelled column is a compile error, so a schema change in the competition data is found
before the run, not after a submission.

### Notebook submissions

A notebook competition reruns the notebook with the internet setting chosen by the author and a
per-run time limit. Install from a pinned source and keep the notebook reproducible:

```sh
# once the bindings are published (issue #496); prefer a pinned version
pip install "telvax==<version>[kernel]"

# before #496, or in an offline rerun: publish the wheel as a Kaggle Dataset
pip install /kaggle/input/telvax-wheel/telvax-<version>-*.whl
```

Then either switch the notebook kernel to **Telvax** and write cells in Telvax, or stay in Python and
call the compiled program from a cell:

```python
import subprocess, sys
subprocess.run([sys.executable, "-m", "telvax", "run", "pipeline.tvx", "main"], check=True)
```

Both paths write the same file. Declare the submission row type in the Telvax program so the
competition's required filename and columns are checked before the rerun.

### What to check before submitting

- the output path and column names match the competition's `sample_submission` file;
- the program runs with internet **off**, using only files from the competition input or a Dataset;
- the whole run fits the competition limit (prize competitions currently allow 540 CPU minutes);
- `telvax check examples/kaggle/submission.tvx` and `telvax fmt --check examples/kaggle/submission.tvx`
  pass, so the program keeps compiling as the language evolves.

The point of using a compiler here is not a better leaderboard score by itself: it is that a target
leak or a train/serve schema mismatch fails before the run instead of producing a plausible, wrong
submission.
### The compiler as a leakage check

A notebook can put the target among the features and still print a perfect validation score. Telvax
refuses to fit in that situation: `std.ml.Features.fit(train, target, numeric, categorical)` takes the
target as a separate argument and errors when it also appears in `numeric` or `categorical`. The two
programs under `examples/kaggle/leakage-demo/` show the difference on the same CSV:

```sh
telvax run examples/kaggle/leakage-demo/no-leak.tvx main   # prints the honest AUC
telvax run examples/kaggle/leakage-demo/leak.tvx main      # fails: target also given as a feature
python3 examples/kaggle/leakage-demo/check.py ./target/release/telvax
```

The check script asserts both outcomes, so the demo cannot silently become a no-op. The same
guarantee applies at predict time: `Features.transform` reads only feature columns, and
`std.model.save` keeps the fitted steps with the model, so a served prediction cannot skip or change
the preprocessing.
