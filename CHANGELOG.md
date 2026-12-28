# Changelog

## 1.1.0-rc.6

<!-- Draft from the merged pull requests since v1.1.0-rc.5. Review before publishing. -->

* **Fixes:** dispatch release.yml after automatic RC tag ([#713](https://github.com/telvax/telvax/pull/713))
* **Fixes:** make release lite and Windows builds compile ([#715](https://github.com/telvax/telvax/pull/715))

* **Performance:** bater pandas e Python em média de coluna, describe, floresta e ONNX ([#695](https://github.com/telvax/telvax/pull/695))

* **Build (deps-dev):** bump @vscode/test-electron from 3.1.0 to 4.0.0 in /editors/vscode ([#655](https://github.com/telvax/telvax/pull/655))
* **Build (deps):** bump the rust-minor-and-patch group with 3 updates ([#656](https://github.com/telvax/telvax/pull/656))

## 1.0.0

Telvax 1.0.0. What it promises to keep stable in 1.x is in [What 1.0 promises](docs/guide/compatibility.md). The release
criterion was that every repository of [thentsation](https://github.com/thentsation) (except `eigrel` and
`eigrel-planning`) runs in Telvax and each port is faster than its Python: they do, measured by `benchmarks/ports/`.
This section lists everything since 0.49.0.

* **A `Set[T]` type and `std.set`:** `let s: Set[Text] = std.set.new()` gives a set of unique values with the element
  types a `Map` key has; `insert`, `remove`, `contains`, `len`, `is_empty`, `to_list`, iteration with `for x in s` and
  `union`, `intersection`, `difference` and `is_subset` are methods (`s.insert(x)`, `s.contains(x)`, `a.union(b)`),
  with the same names as functions in `std.set`. A set is written `let s = {1, 2, 3}` (or `{}` with an annotation),
  with no `std.` prefix. It has the element types of a `Map` key and the same deterministic order. This closes #446.

* **`std.time` has dates, durations and time zones:** `std.time.date` and `std.time.datetime` build the ISO text a
  `Date`/`Timestamp` column holds, `year`, `month`, `day`, `minute` and `second` read its parts, `add_days` does date
  arithmetic, `duration` gives a `Duration` that can be added to a time and compared, and `zone_offset`, `in_zone`,
  `from_zone` and `add_days_in_zone` work in IANA zones with the daylight-saving rule for the date. This closes #450.

* **The `telvax-onnx` release assets include Windows (x86_64):** the comment in `release-onnx.yml` now says what was
  actually checked in `ort` 2.0.0-rc.15: it has prebuilt ONNX Runtime for `x86_64-pc-windows-msvc`, so that target is
  built; it has none for `x86_64-apple-darwin` since 2.0.0-rc.11, so Intel Macs still build from source. This closes #458.

* **Pretrained models: `std.onnx` and `std.tokenize`, in a build with the `onnx` feature:** `std.onnx.load` runs a model
  exported to ONNX (with Optimum, from PyTorch or Hugging Face) on ONNX Runtime, on the CPU and on every core; the tensors
  stay native between calls (`OnnxValue`, with `top_k` and `take_rows` for the steps of a beam search), and
  `std.tokenize` reads a `tokenizer.json` or a SentencePiece model. The default and `lite` builds leave them out, and in
  them every function is an error that says so. Each release has the `telvax-onnx` binaries for Linux (x86_64, arm64) and macOS (Apple silicon) and the image
  tag `-onnx`; elsewhere build it with `cargo install telvax_cli --features onnx`. See the guide "Running pretrained models". This closes #398.

* **`OnnxValue.rows(width)` splits a `run_batch` output into feature rows natively:** the rows come straight from the
  contiguous f32 buffer instead of an interpreter loop over `floats()` and `slice`. The Kaggle fruit example now uses
  it to turn a batch output into one feature row per image. This closes #580.
* **`OnnxModel.run_batch(t, chunk?)` picks a chunk size from the tensor shape when none is given:** about 16 MB of
  f32 input per ONNX Runtime call, clamped to the 32-128 range to start tuning in; a positive `chunk` sets it and `0`
  keeps one call over the whole batch. The guides and the fruit benchmark now document the trade-off, and
  `bench_batch.tvx` measures the sizes on the same stacked batch. This closes #581.

* **The packages `marian` and `ner`, over `std.onnx`:** `marian` translates with the `opus-mt` MarianMT models (the beam
  search of `generate`, with the key-value cache of the decoder), identical to `transformers` on 50 of 50 sentences
  English to Spanish; `ner` finds named entities with a token-classification model (the `simple` aggregation of the
  pipeline), with the same spans, labels and scores. They are the repositories `telvax/marian` and `telvax/ner`. This
  closes #399 and #400.

* **Bedrock, DynamoDB and SQS in the `aws` package:** `aws.bedrock` (`converse` and `converse_stream`), `aws.dynamodb`
  (`get_item`, `put_item`, `query`) and `aws.sqs` (`send_message`, `receive_messages`, `delete_message`), over the same
  SigV4 signer and credential chain as S3, and each with `AWS_ENDPOINT_URL_<SERVICE>` for a stand-in. This closes #389.

* **Every repository of thentsation runs in Telvax, and faster than its Python:** the eleven ports (sentiment analysis,
  tweets, sales prediction, BNDES, the Gemini chat, the serverless chatbot, the three iris projects, the translator and
  the pseudonymizer) are measured by `benchmarks/ports/` end to end, from 1.3 times (the tweets) to far more (the chat's
  cold start, 26 s against 0.05 s). This is the criterion of #251 for 1.0.0.

* **The Dockerfiles of `--dockerfile` run on `distroless/base-nossl-debian12`:** the binary links only libc, libm and
  libgcc_s, and the libssl3 of `cc-debian12` carries a HIGH CVE that image scanners stop on (the first deploy of a
  Telvax service through the thentsation platform failed at Trivy). libgcc_s is copied from the build stage.

* **`telvax run` of a `main` that returns `Result[(), Text]` prints nothing when it succeeds**, as for a function that
  returns nothing; it used to print `Ok(None)`. Another `Ok` value is still printed.

* **`std.ml.grow_forest`, random forests in native code on every core:** the trees of a forest grow at the same time,
  each from a seed drawn first from the forest's seed, so the result is the same on any number of cores. The `learn`
  package uses it for `fit_forest_classifier` and `fit_forest_regressor`, and checks it against the same steps in
  Telvax. Part of #409.

* **The Dockerfiles of `--dockerfile` have a `test` stage and `APP_VERSION`:** `docker build --target test .` runs
  `telvax test .` in the build image, for CI, and a plain `docker build` skips it. `--build-arg APP_VERSION=<version>`
  puts the version of the build in the environment, for the program's own health endpoint; `/healthz` does not change.
  This is the contract of the thentsation CI/CD platform. This closes #396.

* **`std.plot.scatter(xs, ys, groups, title)`:** a point per pair, colored by group with a legend in the order of the
  names, as seaborn's `scatterplot(hue=...)`; an empty `groups` draws one color and no legend. Lists of different
  lengths are an error that says the three lengths. This closes #395.

* **Pre-releases can be released:** raising `version` in `Cargo.toml` to `1.0.0-rc.1` releases it, and the releases after
  it are `rc.2`, `rc.3`... until `Cargo.toml` declares `1.0.0`. The latest tag is chosen by SemVer precedence
  (`scripts/semver-max.sh`), which puts `1.0.0-rc.2` below `1.0.0`; before, the scripts could not count up from an rc tag
  and took it as newer than its release. A pre-release has no VS Code extension. This closes #391.

* **A typed `std.cache`:** `let sessions: Cache[Text, Session] = std.cache.new(1000, 3600.0)` gives a cache whose values are
  checked. `set` takes a `Session`, and `get` and `remove` give a `Session?`, so a struct kept in a cache is used like any
  other. `Cache` with no annotation works as before. This closes #374.

* **Gaps found by the acceptance ports of #251 (standard library):**
  * `std.model` shows a type as it is written (`model.SalesPredictor`, not `crate__model__SalesPredictor`), and a model
    loads in a program that has its type in another module; the fields are still checked one by one. This closes #378.
  * `std.http.client.HttpResponse.new(status, body, headers)` builds an answer, so a test can mock `std.http.client`
    directly. This closes #380.
  * Cookies: `req.cookie(name)`, and `resp.set_cookie(name, value)` (`Path=/`, `HttpOnly`, `SameSite=Lax`) or
    `set_cookie_with` with `max_age`, `path`, `http_only`, `secure` and `same_site` (RFC 6265). An answer can set several.
    This closes #382.
  * `std.env.live()` says whether the program runs against the real services. This closes #383.

* **JSON whose shape is known only at run time:**
  * `std.json.Value` holds any JSON, from `std.json.parse` annotated `Result[Value, Text]`. It has `get`, `at`, `as_text`,
    `as_float`, `as_int`, `as_bool`, `is_null`, `kind`, `keys`, `values` and `len`, and `std.json.stringify` writes it.
    This closes #372.
  * `std.table.from_json(values)` turns a list of JSON objects into a table of the annotated row type. It converts numbers
    and texts to the type of each field, and a missing or `null` field becomes `None` for a `T?` field. This closes #373.

* **Gaps found by the acceptance ports of #251 (command line and `tvpm`):**
  * A top-level constant with a literal value can be the default of a parameter (`fn main(trees: Int = TREES)`), for the
    flags of `telvax run` too. This closes #375.
  * The `serve:` block of an imported module is left out with a warning instead of an error, so a test file can import the
    module of a service and call its endpoints. This closes #376.
  * `--dockerfile` for a program in a package with dependencies writes the Dockerfile at the root of the package, copies it
    whole and runs `tvpm install` before the build (`--build-arg TVPM_REGISTRY=...` for another registry). This closes #377.
  * `tvpm check`, `run`, `serve` and `build` take a file of the package first (`tvpm serve src/api.tvx`). This closes #379.
  * `tvpm build --bundle` makes the binary of `telvax build --bundle`; it used to run the native backend. This closes #381.

* **Release:** the macOS and Windows binaries are built with thin LTO (and rust-lld on arm64 macOS), and Linux keeps fat LTO.
  The choice comes from the measured run of every variant on the five systems (#227, #235):
  * macOS arm64: from 40.4 to 16.2 minutes, the critical path of a release;
  * macOS x86_64: from 40.4 to 13.9 minutes;
  * those binaries are about 10% larger, 59 to 66 MB on arm64.

  Fat LTO with 16 codegen units was slower and larger everywhere. This closes #227 and #235.

* **Native inner loops for models:** four functions of `std.ml` run in native code the loops that solvers written in Telvax
  repeat at each step:
  * `logistic_objective`: the loss and gradient of multinomial logistic regression;
  * `squared_hinge_objective`: the same for a linear SVM;
  * `lda_e_step`: the variational E-step of LDA, which gives what scikit-learn's gives;
  * `lbfgs_direction`: the two-loop recursion of L-BFGS.

  The `learn` package uses them. On 4,000 tweets these models took 30 to 57 s each in the interpreter. This closes #366.

* **Gaps found by the port of tweet-sentiment-analysis:**
  * **Change:** an unknown escape in a string (`"\d+"`, `"\q"`) is an error that names it. The backslash used to be
    dropped without a word, so `"\d+"` was `"d+"`; write `r"\d+"` or `"\\d+"`. `\u{e9}` writes a Unicode character by
    its hex code. The tour lists the escapes. This closes #363.
  * `xs.count(f)` and `std.iter.count(xs, f)` count the items that make `f` true, as the reference says; the checker
    used to refuse the predicate. This closes #364.
  * `std.json.stringify` and the answers of `serve` write the fields of a struct in the order of the type, not in
    alphabetical order. This closes #365.
  * Texts that end in an escaped backslash on one line (`[":\\", ">:\\"]`) lex as they should; a test now keeps them so.
    This closes #362.

* **`std.path` on Windows:** `join`, `parent` and `relative` give paths with `/` on every system. Windows reads `/`, and a
  program now prints and compares the same paths on Windows as elsewhere; it gave `reports\a.json` there before.

* **Gaps found writing the first packages:**
  * `()` is the unit value, so `Ok(())` works. `() => x` is still a lambda. This closes #355.
  * `std.tensor.from_rows(rows)` builds a matrix whose size is only known as the program runs; `from_vec` takes the size
    from the annotation. This closes #356.
  * A std type written with its path (`g: std.random.Generator`), or imported under another name, is the type of its
    values. It used to be a mismatch. This closes #357.
  * The reference of `Text.slice` and `List.slice` points to `std.text.slice`, not the deprecated `std.string.slice`.
    This closes #358.
  * `std.math.sin`, `cos`, `tan`, `atan2(y, x)` and `pi()`. This closes #359.

* **The official package registry:**
  * `tvpm` uses `telvax/registry`, served at `https://telvax.github.io/registry`, when no `--registry` or `TVPM_REGISTRY` is
    given.
  * `tvpm search` works over HTTP, and matches the description too. It reads a `names.json` that `publish` and `yank`
    write.
  * `tvpm registry check` validates a registry and a change to it: checksums, owners, a license, immutable files, and the new
    versions passing `telvax check` and `telvax test`. It is what the registry runs on each pull request.
  * A version can be marked `removed` (malware, a legal order). Installing it fails with the reason.
  * `telvax.toml` takes `license`.
  * This closes #350.

* **What 1.0 promises:** a new page, `docs/guide/compatibility.md`, sets what 1.x keeps stable (the command line and its exit
  status, the fields of `check --json` and of the JSON log lines, the project and model files, the protocols). It also sets
  the platform tiers, what is experimental (the native backend, the accelerators, the preview edition), and what is not
  promised (speed, output for people).
  **Change:** from 1.0.0 the release workflow publishes releases, not pre-releases. A version with a suffix (`-rc.1`) stays
  a pre-release, and every 0.x release still is one. This closes #266.

* **Release:**
  * The Intel macOS binary is cross-compiled on the arm64 runner and verified there under Rosetta, so no job of the release
    uses the scarce `macos-15-intel` runners.
  * A release whose jobs were cancelled because no runner took them is run again once, by itself.
  * This closes #230.

* **Deploying a service:** a new guide, `docs/guide/deploy.md`, takes the image of `telvax build --serve --dockerfile` to Docker
  and Compose, AWS Lambda (with the AWS Lambda Web Adapter, including scheduled events), Google Cloud Run and Kubernetes
  (probes on `/healthz`, the time to stop, secrets, metrics). It also covers jobs built with `--bundle`.
  **Change:** the generated Dockerfiles now write the distroless user as `USER 65532:65532` instead of `USER nonroot`. It is the
  same user, but Kubernetes refuses a pod with `runAsNonRoot` whose image names its user by name. This closes #263.

* **Translated library reference, what's new and licenses on the site:**
  * A language translates the texts of the library reference, not the page: `docs/reference/std.json` in its repository
    holds the translations by key, each with the hash of the English text. The site writes the page from
    `docs/reference/std.segments.json`, which the reference generator now writes with `std.md`. A missing or stale text
    shows in English, and the signatures always come from the code. `node site/scripts/std-catalog.mjs` lists what is
    stale and missing. This closes #232.
  * What's new is translated a release at a time (`docs/about/whats-new.md`), with a link to the English page for older
    releases.
  * The licenses stay in English in every language, under a note that only the English text is binding. This closes #233.

* **Saving a model, `std.model`:**
  * `save(value, path)` writes any struct of tensors, `Sparse`, the fitted steps of `std.ml` (`Features`, `Scaler`,
    `LabelEncoder`) and plain values to a safetensors file. The tensors are named by their place in the value, so Python's
    `safetensors` reads the weights.
  * `load(path)` reads it back as the type the program annotates. Another type, a changed struct, a newer format or a
    damaged file is an `Err` that says which.
  * Loading runs nothing from the file.
  * `to_bytes`, `from_bytes` and `describe` (the stored type, as text).
  * This closes #256.

* **A tabular ML toolkit, `std.ml`:**
  * Splits: `split` (shuffled with a seed), `split_stratified`, `split_by_time` (the last rows as the test), and `k_fold`, with
    `std.table.take` to pick a fold's rows.
  * Metrics, with scikit-learn's definitions: `mae`, `mse`, `rmse`, `r2`, `accuracy`, `precision`, `recall` and `f1` (macro,
    micro or weighted), `confusion_matrix`, `classification_report` (the same text), and `roc_auc`. They take lists or a
    column of a table.
  * Steps that are values, fitted on the training rows only: `Scaler`, `LabelEncoder`, and `Features`, which standardizes the
    numeric columns, one-hot encodes the categorical ones and turns a table into the matrix of a model. Giving the target
    as a feature is an error.
  * Times as features: `std.time.weekday`, `hour` and `epoch`.
  * This closes #255.

* **Sparse matrices:** `std.sparse` gives `Sparse`, a matrix of `f32` in compressed sparse row form for text features and other
  wide data, where memory grows with the values that are not zero. Build it with `from_rows` (rows of `(column, value)`),
  `from_triplets` or `from_dense`; read `rows`, `cols`, `nnz`, `get`, `row`; select rows (a split) and columns (the kept
  features); `row_sums`, `col_sums`, `row_counts`, `col_counts` (document frequency); `normalize_rows` (L2), `scale`,
  `scale_rows`, `scale_cols` (idf weights), `transpose`; and the products `matvec` and `matmul` with dense tensors, in native
  code. `to_dense` gives a tensor. This closes #241.

* **A second edition, deprecations and `telvax migrate`:** a package can ask for `edition = "2027-preview"`, a rehearsal of the
  next edition that is not stable; without the line everything is still 2026. Its one change: `std.string` is gone, and
  `join`, `slice` and `repeat` are in `std.text` (in 2026 too). In 2026, `std.string` is deprecated: `telvax check` and the
  language server warn with what to write, and `telvax check --deny-warnings` makes it an error. `telvax migrate` rewrites a
  program or a package to the new edition (`--check` only says what would change). The compiler, the language server and
  bundles follow the edition of the package, and `tests/editions/2027-preview/` holds its frozen programs. This closes #265.

* **LLM chat:** `client.chat(messages)` sends a conversation (a `List[(Text, Text)]` of roles and texts, so the earlier turns are
  its memory) and gives an `LlmReply` (text, why it stopped, tokens) or an `LlmError` whose `kind` a program can test
  (`invalid_key`, `model_not_found`, `rate_limit` with `retry_after`, `refused`, `timeout`, `server`, `network`, `bad_request`).
  `client.stream(messages, on_delta)` calls a function with each piece as it comes. `with_system`, `temperature`,
  `max_tokens`, `stop`, `with_key` (a key the visitor gives) and `with_base_url` (any OpenAI-compatible server) give a new
  client. The offline stand-in answers `chat` and `stream` too. A live `OpenAIClient.new` no longer needs `OPENAI_API_KEY`
  at once: a call without any key is an `invalid_key` error. This closes #253.

* **Spans exported over OTLP:** with `OTEL_EXPORTER_OTLP_ENDPOINT` set, `telvax serve` sends a span for each request and for each
  call it makes while answering it (`std.http.client`, Ollama, OpenAI, PostgreSQL) to the collector, over OTLP/HTTP JSON,
  in the trace of the request's `traceparent`. Off by default; a collector that is down never slows a request. This closes
  #264.

* **`on_error: [report]` in `serve:`:** functions `fn report(req: Request, route: Text, message: Text)` called with each runtime
  error of an endpoint, with the message the client does not see, so a report to Sentry or another service is a function.
  An error the program chose (`Err(Status...)`) does not call them, and one that fails is logged and changes nothing.
  The line of a failure has the trace id too. Part of #264.

* **Trace context (W3C `traceparent`):** a request keeps the `traceparent` it came with when it is valid, or starts a trace;
  the trace id is in the request line and in the lines of `std.log` written during the request (with the request id),
  and `std.http.client` sends the trace on with a new span, so the logs of several services can be joined. Part of #264:
  spans exported over OTLP and the error hook are still to do.

* **`telvax build --bundle app.tvx -o app`:** one binary that runs `main` (or `--function f`) with its flags, for a batch job,
  as `--serve` does for a server: the program, the files of `std.fs.embed` and the interpreter in one file, which runs from
  any directory, with `--help`, defaults and the status 1 of an `Err`. `--dockerfile` writes a Dockerfile for it. This
  closes #249.

* **More charts in `std.plot`:** `lines(xs, series, title)` draws several series with a legend, `density(values, bins, title)` a
  histogram of area 1 with the kernel density estimate over it (Gaussian, Scott's bandwidth, as seaborn's `kde=True`),
  `box(groups, title)` a box plot for each group (quartiles as NumPy's default, Tukey's whiskers, the values beyond them
  as circles), and `axis_titles(svg, x, y)` adds the titles of the axes to any of them. This closes #243.

* **Forms and uploads:** an endpoint takes an HTML form (`application/x-www-form-urlencoded`) and `multipart/form-data` as
  well as JSON: the text fields fill its payload parameter, read by their types as a query string is. A `Request` now has
  `body()` (the `Bytes` as they came), `text()`, `form()` (the text fields) and `uploads()`, a list of `Upload` with `name`,
  `filename`, `content_type`, `bytes`, `text` and `len`. A body is limited to 2 MB (`413` above). This closes #252.

* **Static files and `Response.bytes`:** `static: "public"` in the `serve:` block (or `--static`, or `TELVAX_STATIC`) serves the
  files of a folder for the paths that no endpoint takes, with the content type of the extension, an `etag` and `304`,
  no listing and no way out of the folder (`..` and links that point out are a `404`). `Response.bytes(body, content_type)`
  answers with bytes as they are: an image, a PDF, a download. Part of #252: forms and file uploads are still to do.

* **`telvax run ... --help` shows the comment above the function:** the `#` lines right above `fn main` (or the function
  that is run) are printed as its description, before the options. This closes #247.

* **`tvpm new <name> --template job` and `--template service`:** a batch job (a `main` with flags and defaults, run by
  `telvax run`) and a service (an `@endpoint`), each with its test, a Dockerfile that starts from the published image,
  a README, a CHANGELOG, a `Makefile`, a pre-commit file and a CI workflow that runs the checks and builds the image.
  The test generates every template and runs `fmt --check`, `lint`, `check` and `test` on it. This closes #261.

* **`t.sample(n, seed)` and `t.with_column(name, f)`:** `sample` takes `n` rows at random, none twice, in random order, and the
  same seed gives the same rows in every release (it uses `std.random.Generator`). `with_column("polarity", r => score(r.text))`
  adds a column: the row type of the result is worked out from the table and from what `f` gives back, as `select` does,
  so use the result as it is and read `u.polarity`. A name that is taken, or not written in place, is a compile error.
  This closes #248.

* **`std.http.client`:** `get`, `head`, `delete`, `post` and `put` send a request (with headers, and a `Text` or `Bytes` body for
  `post` and `put`) and give an `HttpResponse` with `status()`, `ok()`, `header(name)`, `headers()`, `text()` and `bytes()`.
  Any status is an answer: 404 and 500 are `Ok`, and only a request with no answer (no connection, a timeout of 30
  seconds, a bad URL) is an `Err`. A redirect is not followed. It needs `net` live or not, unlike the clients of the AI and
  database services, because it has no offline stand-in; a test replaces it with `std.test.mock`. With `Bytes` and
  `std.crypto` this is what an S3 upload needs, and it closes #245 (the signature itself stays in a package).

* **`Bytes`, `std.encoding` and `std.crypto`:** `Bytes` is a sequence of bytes that does not change, with `len`, `is_empty`,
  `get`, `slice`, `concat`, `to_text` (UTF-8, a `Result`) and `to_list`. `std.bytes.from_text` makes one from a `Text`,
  `std.fs.read_bytes` and `write_bytes` read and write a file of any kind (with the capabilities of the text ones),
  `std.encoding` has `hex`, `from_hex`, `base64` and `from_base64` (RFC 4648, strict), and `std.crypto` has `sha256` and
  `hmac_sha256`, checked against the FIPS and RFC 4231 test vectors and against an AWS signing key. Part of #244 and #245:
  the HTTP client, a `Response` with a `Bytes` body and `b[i]` are still to do.

* **`std.random.Generator.new(seed)`:** a random number generator that starts from a seed, with `int(low, high)`, `float()`,
  `choice(items)`, `shuffle(items)` and `sample(items, n)`. The same seed gives the same numbers on every machine and
  in every release: the algorithm is xoshiro256** (filled by splitmix64) and a test keeps the numbers of three seeds
  fixed, checked against a separate implementation. It revisits the choice of RFC 0010 of having no seed, for the programs
  that need to be reproducible; `uuid` and `int` of the operating system stay as they were. The distributions (`normal`,
  `gamma`) are still to do.

* **`Response.text(body)` and `Response.html(body)`:** an `@endpoint` can answer with a page or plain text. The body is sent
  as it is, not written as JSON (it had quotes and escapes), with `content-type: text/html; charset=utf-8` or
  `text/plain; charset=utf-8`; `.status` and `.header` work as before, and a `.header("content-type", ...)` replaces the
  default (a CSV, for instance). `Response.new(value)` is still the JSON one. Part of #252: static files, forms and
  uploads, and `Response.bytes` (which needs `Bytes`) are still to do.

* **`std.plot`:** `bar(labels, values, title)`, `line(xs, ys, title)` and `histogram(values, bins, title)` give a chart as
  SVG text (640 by 400, a grid and the numbers on the axes), to write with `std.fs.write`. The same call gives the same
  text. Titles and labels are escaped, and bad input (lists of different lengths, no values, `NaN`, `bins` outside 1 to
  1000) is an error that says what. Part of #243: the density curve, axis titles, legends, several series and the box plot are
  still to do.

* **`tvpm new <name> --template lib`:** a library with a documented function and its test, a README, a CHANGELOG, a
  `Makefile`, a pre-commit file and a CI workflow that runs `telvax fmt --check`, `lint`, `check` and `test` (and
  `tvpm publish` on a tag when the repository has `TVPM_REGISTRY`). A test generates the files and runs those commands on
  them, so the template keeps passing its own checks. Part of #261: the `service` and `job` templates are still to do.

* **`t.dropna(columns)`, `std.time.format` and `std.time.parse`:** `dropna` drops the rows that have no value (an empty
  cell or, in a `Float` column, `NaN`) in any of the named columns, and keeps the row type. `format(t, pattern)` writes a
  time (seconds since 1970, as `std.time.now()` gives) in UTC with a `strftime` pattern and `parse(text, pattern)` reads
  one back as a `Result[Float, Text]`; a date alone is midnight and an offset (`%z`) is converted to UTC. There is still
  no local time zone and no date arithmetic.

* **`std.path`:** `join`, `parent`, `file_name`, `extension` and `relative` work on a path as text, without touching the
  disk and without a permission. `parent`, `file_name`, `extension` and `relative` give a `Text?`: `None` when there is
  none (`parent("/")`, `extension("a/b")`) or when the path is not under the base. `join` of an absolute part gives
  that part. A path is read as the operating system does.

* **`telvax run` reads flags, defaults and `--help`:** `telvax run app.tvx main --sample 5000 --num-topics 5` names the
  parameters of the function (`num_topics` is `--num-topics`, also `--name=value`; a `Bool` needs no value). A parameter with a
  default written as a literal can be left out, and an `Int?` is `None`. `--help` lists the parameters with their types
  and defaults. The words that are not flags work as before. A flag that is unknown, given twice, or without a value is an
  error that names it. Part of #247.

* **`std.process.exit`, `std.env.args`, and an `Err` from `main`:** `std.process.exit(code)` ends the program with a status
  from 0 to 255; `std.env.args()` gives the words after the function name; and a function run with `telvax run` that
  returns an `Err` now ends with status 1 and the error on the standard error, where it printed `Err(..)` and ended with
  status 0. Part of #247.

* **`std.math.ln_gamma` and `digamma`, and `std.tensor.ln` and `exp`:** the logarithm of the gamma function (it does not
  overflow for a large argument, and is `inf` at its poles) and its derivative (`NaN` at the poles), both accurate to
  about 1e-13; and the natural logarithm and the exponential of every element of a tensor, in the same shape, as methods
  too (`t.ln()`, `t.exp()`). They run on the CPU: on a GPU or in a native build they are not translated yet.

* **`t.to_rows()` and `std.json.stringify(value, indent)`:** a table gives its rows as a method, the same call as
  `std.table.to_rows(t)`, and `stringify` takes an optional width to write the JSON with one item per line, like
  `json.dumps(value, indent=2)` of Python. Part of #248: `with_column`, `dropna`, `Table.sample` and the time
  functions are still to do.

* **`std.fs.create_dir`, `list_dir`, `walk`, `remove` and `copy`:** make a directory (and the ones above it), list the names
  in one, list the files under one at any depth, remove a file or an empty directory (never a tree), and copy a file. All
  return a `Result` with the reason as text. `list_dir` and `walk` need `fs.read`, `create_dir` and `remove` need
  `fs.write`, and `copy` needs both. Part of #246: `std.path` and whether `std.fs.write` creates the missing folders are still to do.

* **`std.math.ln`, `log2`, `log10` and `exp`:** the logarithm and the exponential of a number, as a `Float`. They follow
  IEEE 754, so `ln(0)` is `-inf` and the logarithm of a negative number is `NaN`; neither is an error.

* **`telvax serve --watch`:** serves the program and starts the server again, on the same port, when a file of the program
  changes (the entry file, its modules, the files it embeds, `telvax.toml`, `telvax.lock`). A change with errors prints
  them and keeps the server that is running. `on_start` runs again and the state in memory is lost.

* **The release version counts every commit since the last tag:** when more than one merge goes in a release, the biggest
  bump wins, so a `feat:` followed by a `fix:` is a minor release and not a patch. Before, only the last commit counted.

* **`tvpm` in the command line reference:** `docs/reference/cli.md` now has every `tvpm` command, the registry layout,
  and what `telvax.toml` and `telvax.lock` contain.

* **The translations are on the documentation site:** the home page, the tour and the use cases in Brazilian Portuguese, Spanish and
  Simplified Chinese are at `/pt-br/`, `/es/` and `/zh-cn/` of <https://telvax.github.io/telvax/>, in the format of the English
  pages, with a language picker and the sidebar in the language. The other pages are shown in English, with a notice. They come from `telvax/docs-pt-br`, `docs-es` and
  `docs-zh-cn` when the site is built, and `dev` is built every day.

* **`std.metrics.set`, a gauge:** `std.metrics.set(name, value, labels)` sets a number that goes up and down, such as the
  entries of a cache, and the last call wins. `/metrics` lists it under its own name with `# TYPE name gauge`
  (`NaN`, `+Inf` and `-Inf` for a value that is not finite). It has the name rules and the 1,000 label sets of
  `std.metrics.count`, and a name is a counter or a gauge, not both. RFC 0021.

* **A counter name that Prometheus cannot read is an error:** `std.metrics.count(name)` without labels is listed in
  `/metrics` under `name`, so a name with a space or a dash would have broken the page. It now has the same rule as a
  counter with labels: letters, digits, `_` and `:`, not starting with a digit. A program that counted under such a name
  stops with an error that says so.

* **Translations:** the tour, the use cases and the README are translated into Brazilian Portuguese, Spanish and
  Simplified Chinese, in `telvax/docs-pt-br`, `telvax/docs-es` and `telvax/docs-zh-cn`. Each file starts with the commit
  of this repository it comes from.

* **`/metrics` uses the usual Prometheus names (breaking):** the two HTTP metrics are `http_requests_total{method,path,status}`
  and `http_request_duration_seconds{method,path}`, without the `telvax_` prefix and with `path` in place of `route`
  (its value is still the route as written in the program). A counter of `std.metrics.count(name)` is listed as `name`,
  not `telvax_counter_total{name="..."}`, the same as a counter with labels. A dashboard or an alert that uses the old
  names must change.

* **A runtime error in an endpoint answers `Internal server error`:** a function that fails at run time (an index out of
  bounds, a division by zero) used to answer `500` with the interpreter's message, which names the inside of the program.
  It now answers `Internal server error` in both error formats, and the message goes to the log with the request id.
  `Err(Status.Internal(message))` keeps sending its `message`.

* **File icon for `.tvx` files:** the VS Code extension has an icon theme, *Telvax File Icons*, that shows the Telvax logo
  on `.tvx` files (the dark part of the logo is light on dark themes), and its Marketplace icon no longer has a white background.

* **README and home page say what Telvax is and what the install leaves:** the first lines say that Telvax is a language
  run with a command-line tool, the install section says that nothing opens, that `telvax` and `tvpm` go in `~/.telvax/bin`
  and how to put the folder in `PATH`, and the quick start shows what `telvax run hello.tvx main` prints.

* **Function bodies compiled to closures:** the first time a function is called its body is turned into a tree of closures
  that already know their callee, their `std` path, their number literals and where a name is read, instead of looking
  at the kind of every node each time. The two evaluators share their state, so a node the compiler does not handle (`await`,
  trait calls) runs in the tree walker. Compiled code is used when nothing watches the run; with `telvax profile`,
  `--coverage`, a debugger or a step limit the tree walker runs, as before. The locals of a call come from a pool of the
  thread (no allocation), and a `Map` of 32 entries or more keeps a hash table beside its ordered tree for lookups.
  On the scorer of a service that analyzes 100 texts per request, one thread takes 0.64 s for 20,000 texts instead of 1.03 s,
  and the service answers about 1.5 times as many requests per second at 10 clients.

* **A smaller `Value`:** the clients of `OllamaEmbedder` and `OpenAIClient` and the callbacks of a stream and of a middleware
  are behind a pointer, so a value of the interpreter is 24 bytes, not 40, and every move of a value, a list of locals
  or a result is cheaper. A call of a `std` function no longer joins its path to find it, and `==`, `!=` and `+`
  with a text literal use the literal as it is. On the scorer of a service that analyzes 100 texts per request, one
  thread is about 6% faster than with the previous change and 15% faster than before the two.

* **Fewer allocations in the interpreter:** the arguments of a call (up to four) and the locals of a function (up to twelve)
  stay in place instead of in a heap list; `Some(x)` is one allocation, not four; `list.contains(x)` no longer copies
  the list; `to_lowercase()` and `to_uppercase()` of an ASCII text give the same text back when nothing changes; joining
  two short texts with `+` allocates once. On a service that scores 100 texts per request, the allocations went down by 38%
  and one thread ran about 9% faster.

* **Middleware written in Telvax:** a function marked `@middleware` with the form `fn(req: Request, next: Next) -> Response`
  wraps every request, and `middleware: [admin_only, version_header]` in the `serve:` block lists them, outermost first.
  `next(req)` gives the `Response` of the rest of the chain, whose status and headers can be changed; a middleware that does
  not call `next` answers by itself. The built-in options stay outside and unchanged. A middleware cannot read the body.

* **`env()` in the `serve:` block:** a line can read a variable when the server starts, `cors: env("CORS_ORIGINS", "*")`, so
  a deploy that already sets `LOG_FORMAT` or `CORS_ORIGINS` does not have to rename it to `TELVAX_*`. The `TELVAX_*`
  variables and the flags still win; `telvax check` refuses a default the option would refuse, and a variable it refuses
  stops the start naming the variable and the option.

* **`on_start` in the `serve:` block:** `on_start: [init_db, check_config]` lists functions that run once, in order, before
  `telvax serve` (or a binary from `build --serve`) listens. A function that gives an `Err` stops the start with its message
  and exit status 1, and `telvax check` reports a name that is not a function or one that takes parameters.

* **`std.log`:** `std.log.debug|info|warn|error(message, fields)` writes a line to the standard error in the format and at the
  level of `telvax serve` (`--log-format`, `--log-level`), so the lines of the program and the lines of the server read
  alike. The fields are a `Map[Text, Text]`.

* **A level for the log of a request:** the line has a `level` (`info` under 400, `warn` for 4xx, `error` for 5xx) and
  `telvax serve --log-level debug|info|warn|error`, `TELVAX_LOG_LEVEL` or `log_level` in the `serve:` block leaves out the
  lines below it (`info` by default). In `text` the line now starts with the level.

* **A `serve:` block for the options of the server:** the entry file can say how it is served, with fixed values
  (`serve:` then `metrics: True`, `cors: "*"`, `rate_limit: "100/min"`, ...), so the Makefile, the Dockerfile and the
  deploy workflow do not have to repeat the flags. A `TELVAX_*` variable or a flag still wins, `telvax check` reports a
  wrong name, type or value, and `telvax build --serve` keeps the block in the binary.

* **`std.cache`:** `std.cache.new(max, ttl_seconds)` makes a cache with a size limit and an expiry, shared by all requests:
  `get`, `set`, `remove`, `clear` and `len` on `Text` keys. When it is full the least recently used entry goes (per shard), and
  an entry older than the ttl is not returned. The values are not type checked yet.

* **Counters with labels, and the time of a request:** `std.metrics.count("jobs_total", {"status": "done"})` is listed in
  `/metrics` as `jobs_total{status="done"}` with its own `# TYPE`, so the names and labels of a dashboard can be kept
  (a counter without labels is still `telvax_counter_total{name="..."}`). A counter name has at most 1,000 label sets.
  `telvax serve --process-time-header` (or `TELVAX_PROCESS_TIME_HEADER=1`) adds `x-process-time-ms` to every answer.

* **`telvax fmt` and a negative number on its own line:** `-1` or `-a` as the last line of a block stays as written; it
  became `- 1`.

* **`len()` next to an `Int`:** `xs.len() > limit` and `xs.len() - 1 > i` work when the other side is a signed number
  (`Int`, or the `i32` of a literal); the two are read as `Int`. They failed with `mismatched operand types: u64 and
  i32`. Two `u64` values, or a `u64` and an unsigned type, are unchanged.

* **A failed background task can be told about:** `std.task.spawn(work(id), failed)` calls `failed(message)` when the task
  fails, so a job can be marked as failed. Without the second argument the message still goes to the standard error.

* **Faster services:** a request that scores 100 texts takes about a quarter of the time, and several requests at once
  scale with the cores. The compiled patterns of `std.text` are kept per thread and reused (copying one made a new
  search cache each time), `std.metrics.count` no longer takes one lock for all threads, the globals are read without a
  lock once the program has started, locals and function names are looked up with a cheaper hash, and a method call, an
  index or a field read on a name no longer copies the shared list, map or struct it looks at.

* **Stopping a server:** on `SIGTERM` or `Ctrl-C`, `telvax serve` (and a bundled binary) stops taking connections, finishes
  the requests in progress and waits for the tasks of `std.task.spawn`, for at most `--shutdown-wait N` seconds (30, or
  `TELVAX_SHUTDOWN_WAIT`). `/healthz` answers `503` meanwhile. A second signal leaves at once; leaving with work
  unfinished is exit status 1.

* **Errors as FastAPI writes them:** `telvax serve --error-format detail` (or `TELVAX_ERROR_FORMAT=detail`) answers the
  errors of the server as `{"detail": ...}`, a body or query that does not fit its type as `422` with the list of
  problems, and an unknown route as `{"detail": "Not Found"}`, so clients of a service that moved from FastAPI keep
  working. The OpenAPI document says `422` too. The default (`telvax`) is unchanged.

* **The Dockerfile from `build --serve`:** it copies the whole directory of the program, so a program of several modules
  and embedded files builds, and it starts from `ghcr.io/telvax/telvax` (or `--build-arg TELVAX_IMAGE=...`) instead of
  compiling Telvax from source, which took about 25 minutes.

* **Health check of a bundled server:** `service --healthcheck [/path]` asks the server on this machine (`/healthz` by
  default) and exits 0 on a 2xx answer and 1 otherwise, so a distroless container can check itself. The Dockerfile that
  `build --serve --dockerfile` writes has a `HEALTHCHECK` that uses it.

* **Constants between modules:** `from util import LIMIT, names` imports a top-level `let`. A list or a map is the same
  one in every module, so a change made in one is seen in the others. A name that starts with `_` stays private.

* **Constants in capitals:** `LIMITS.get(key)`, `NAMES.push(x)` and `CONFIG.size` work on a top-level `let` whose name
  starts with a capital. They were read as a type and failed with `cannot find LIMITS.get in this scope`.

* **Random values:** `std.random.uuid()` is a random version 4 identifier as 32 hexadecimal digits, for ids that must
  not be guessed, and `std.random.int(low, high)` a random whole number, both ends included. They come from the
  operating system and need no capability.

* **Optional fields in a request:** a field with a default written as a literal (`language: Text = "en"`) or typed
  `T?` may be left out of the JSON body or the query string; it takes the default, or `None`. The OpenAPI document no
  longer lists such a field as required and shows the default.

* **Work after the answer:** `std.task.spawn(task)` starts a task and returns at once, so an `@endpoint` can answer
  `202` and finish the work while the client polls. The task's error goes to the standard error; at most 256 run at a
  time. `telvax run` and `telvax test` wait for the task, as `std.task.run` does.

* **Patterns in text:** `std.text.matches(text, pattern)`, `find` (the first match, `Text?`), `find_all` and
  `replace_all(text, pattern, with)` use regular expressions (the Rust `regex` syntax: no look-around and no
  backreferences, which keeps a match from taking exponential time). An invalid pattern is an error that says why.
  Compiled patterns are kept, so calling one in every request is cheap.

* **SQL on PostgreSQL:** `std.db.postgres.PostgresClient.connect(url)` has `execute(sql, params)` (the rows changed) and
  `query(sql, params)`, whose rows come back as a list of your own `type`: `let rows: List[Job] = db.query("SELECT id,
  status FROM jobs WHERE status = $1", ["queued"])?`. Parameters are bound, not pasted into the SQL. It needs `--live`
  and `net`; `json`/`jsonb` columns are `Text`, and other types such as `timestamptz` are cast in the SQL
  (`created_at::text`). `?` now passes the type a context expects on to the call it is applied to.

* **CORS, a rate limit and security headers:** `telvax serve --cors "*"` (or a list of origins), `--rate-limit 100/min`
  (`429` with `retry-after` over the limit; `--trust-proxy` reads the client from `x-forwarded-for`) and
  `--security-headers`. A binary from `build --serve` takes `TELVAX_CORS`, `TELVAX_RATE_LIMIT`,
  `TELVAX_SECURITY_HEADERS` and `TELVAX_TRUST_PROXY`.

* **Metrics, logs and a request id:** `telvax serve --metrics` serves `GET /metrics` (Prometheus text: requests per
  method, route and status; a latency histogram; the counters made with the new `std.metrics.count(name, by)`).
  `--log-format json|text` writes one line per request to the standard error. With either, every answer has an
  `x-request-id` header. A binary from `build --serve` takes the same flags, or `TELVAX_METRICS` and `TELVAX_LOG_FORMAT`.

* **OpenAPI and a docs page:** every server answers `GET /openapi.json` (OpenAPI 3.0.3, built from the types of the
  endpoints: path and query parameters, body, answer, error) and `GET /docs` (a page that lists the routes). An
  endpoint of the program at one of those paths takes their place.

* **Files inside the binary:** `std.fs.embed("lexicons/vader.txt")` is a `Text` read when the program is built, so
  `telvax build --serve` makes one binary with its data files in it. The path is a literal, relative to the main file;
  a missing file or a computed path is an error when the program is checked.

* **Server-sent events:** `Response.events(producer)` answers with `text/event-stream`. The producer is a function
  that receives a `Sink`; `sink.send(data)`, `sink.event(name, data)` and `sink.comment(text)` write to the client
  as they are called. An error in the producer ends the stream with an `error` event; a client that goes away ends it
  at the next `send`.

* **State shared between requests (documented):** a top-level `let` that holds a `List` or a `Map` is shared by every
  request, and each `push`, `insert` or `remove` is atomic. This was already so; it is now in the tour and tested with
  concurrent calls. A top-level `var` is still not allowed.

* **Text normalisation:** `std.text.normalize(text, "NFKD")` writes the text in a Unicode form (`NFC`, `NFD`, `NFKC` or
  `NFKD`; another name is an error), `std.text.strip_accents(text)` removes accents (`"ação"` is `"acao"`) and
  `std.text.remove_chars(text, chars)` removes every character that is in `chars`.

* **Status and headers of the answer:** an `@endpoint` function can return `Ok(Response.new(body).status(202).header("location", url))`
  (`import std.http.Response`). `.status(code)` takes 100 to 599, any other value is an HTTP 500, and `.header` replaces a
  header of the same name, `content-type` included. A function that returns the value itself still answers `200`.

* **Request headers:** an `@endpoint` function can take a parameter of type `Request` (`import std.http.Request`).
  `req.header("x-admin-token")` is the first value of that header as `Text?` (the name is not case sensitive), and
  `req.method()` and `req.path()` are `Text`. The `Request` is not the payload, so it can come with a path
  parameter and a payload, and a `GET` or `DELETE` that has only a `Request` needs nothing else.

* **Route parameters:** `@endpoint(GET, "/v1/results/{job_id}")` reads `{job_id}` from the URL into the parameter
  of that name (`Text`, a number type or `Bool`). A value that does not convert is an HTTP 400. The parameter
  that is not in the path stays the payload, so `PUT "/v1/jobs/{id}"` still takes a JSON body, and a `POST` with
  only path parameters needs none. The path is checked: a name without a parameter, a parameter of a `type`,
  a name twice or two routes that differ only in a parameter name are compile errors.

* **VS Code extension icon:** the extension now has the Telvax logo as its icon.

* **Docker image:** every release publishes `ghcr.io/telvax/telvax` for `linux/amd64` and `linux/arm64`, tagged with
  the version and `latest`. It holds `telvax` and `tvpm`; `docker run --rm -v "$PWD:/work" -w /work ghcr.io/telvax/telvax run app.tvx main`.
  The Dockerfile that `build --serve` writes is unchanged.

* **`telvax schema`:** `telvax schema sales.csv` prints the `type` for the columns of a CSV, Parquet or Arrow file,
  to paste above `let t: Table[Sales] = read_csv("sales.csv")`. For a CSV the values give the types and a column
  with an empty value is written `T?`; `--name Row` picks the name. The compiler still does not read data files:
  `let t = read_csv(...)` without an annotation is an error.

* **Table `group_by`:** `t.group_by(["region"], ["units:sum", "price:mean"])` makes one row per distinct key, in
  order of first appearance, with a column `<column>_<function>` for each aggregation (`sum`, `mean`, `min`, `max`,
  `count`). The names are checked at compile time and the result row type is inferred, so it needs no annotation.
  It works in `telvax-lite` too.

* **Table `select`:** `t.select(["id", "name"])` keeps only those columns. The names are checked at compile time
  and the row type of the result is inferred from them, so it needs no annotation. It works in `telvax-lite` too.

* **Documentation versions:** the site keeps one folder per version, `dev` (the `main` branch) and one for each
  series of release (`0.30`), with a version picker in the header, like the manual of other languages. The root
  of the site goes to the newest series, and a link without a version is sent there. Every release publishes the
  documentation of its series.

* **Command line reference:** `docs/reference/cli.md` (and the site) describes every `telvax` command and option.
  A test checks that its synopsis is the output of `telvax --help` and that each command has a section.

* **Site, like the Python manual:** "What's new" (this changelog), an About section (reporting problems and
  contributing, security, code of conduct, the licenses), and the date each page last changed.

* **Standard library reference:** `docs/reference/std.md` (and the site) lists every `std` function, type and
  built-in method with its signature and what it does. A test fails when an item has no description, when a
  signature has a different number of parameters than the type checker takes, or when the page is out of date.

* **Documentation site:** the guide and the library reference are built into a website with Starlight and published to
  GitHub Pages (`site/`). `telvax` code blocks are highlighted with the VS Code grammar. Pull requests that touch
  the documentation build the site and check its links.

* **Arrow Flight client:** `std.table.read_flight(url, ticket)` and `std.table.write_flight(table, url, path)`
  fetch and send tables over gRPC (`grpc://` or `grpc+tls://`). They need the `net` permission and the `flight`
  feature (`cargo install telvax --features flight`), which is off by default because it adds gRPC; without it they
  report how to enable it. Client only.

* **Table chunks:** `t.split(n)` cuts a table into tables of at most `n` rows that share its buffers.
  `std.table.read_csv_batches`, `read_parquet_batches` and `read_ipc_batches` (`path`, `n`) read a file into a
  `List[Table[Row]]` without building one joined copy. The chunks are all in memory; there is no lazy reader yet.

* **Arrow IPC / Feather:** `std.table.read_ipc(path)` and `std.table.write_ipc(table, path)`. Reading maps the
  file into memory, so the columns are not copied (one batch, no compression). They also work in `telvax-lite`.

* **`Date` and `Timestamp` columns:** table row types can use `Date` (Arrow `Date32`) and `Timestamp` (Arrow
  `Timestamp(µs, UTC)`). Values are ISO-8601 `Text` in the program; Parquet, SQL and PyArrow see real temporal
  types. Date64 and other timestamp units are read too. No date arithmetic yet.

* **Optional table columns:** a field typed `T?` in a table's row type is a nullable Arrow column. Empty CSV
  cells, Parquet nulls and Arrow nulls from Python become `None`; `from_rows` writes `None` as null. A required
  column that finds an empty value now says to declare it `T?`.

* **Table methods:** `t.head(n)`, `t.tail(n)`, `t.sort_by("col")`, `t.sort_by_desc("col")`, `t.filter(r => ...)` and
  `a.concat(b)` return a table of the same row type. They use Arrow directly, so they work in `telvax-lite` too.

* **`telvax doc`:** writes a Markdown reference from the code: functions with their signatures, `type` fields
  and defaults, `enum` variants, `trait` and `extend` methods, and the `#` comment lines directly above each
  item. `telvax doc src/ -o REFERENCE.md`; `--public` skips names that start with `_`. It is the library
  `telvax_doc`.

* **Notebooks:** `pip install "telvax[kernel]"` adds a Jupyter kernel for Telvax (over `ipykernel`): each cell
  is Telvax, definitions and variables last from one cell to the next, the value of the last expression is
  shown (a table or a tensor as HTML), what the program prints is the cell's output, an error shows the line,
  Tab completes and Shift+Tab shows the type. `%load_ext telvax` adds `%%telvax` to a Python notebook. In Python,
  `telvax.Session` is the engine of both (`eval`, `type_of`, `complete`, `hover`, `variables`, `reset`).
  `python -m telvax.kernel install` registers the kernel when pip's data files are not used.

* **`telvax repl` completion:** Tab in the middle of a line, or on an empty line before the cursor, now completes
  at the cursor instead of four columns off.

* **HTML for tables and tensors:** `telvax_runtime::rich::html` shows a table as an HTML table (the first 50
  rows) and a tensor as a grid, for notebooks and pages.

* **A console in the playground:** under the editor, the same session as `telvax repl` runs in the browser.
  Definitions and variables last from one input to the next, a block ends with an empty line, Tab completes names,
  fields and methods, the arrow keys go through earlier lines, and `:type`, `:vars`, `:defs`, `:load`, `:reset`,
  `:clear` and `:help` are commands. **Load the program** enters the functions, types and variables of the editor.
  It has no files, environment or network, and a runaway input stops at the step limit.

* **`telvax repl`:** an interactive session. Type a definition (`fn`, `type`, `enum`, `trait`, `extend`,
  `import`), a variable (`let`, `var`), a statement or an expression and see the value. Definitions and
  variables last from one input to the next; a name can be defined again; a type error shows the line and
  leaves the session as it was. Blocks span lines and end with an empty line; Tab completes names, fields and
  methods; `:type`, `:vars`, `:defs`, `:load`, `:reset`, `:help` and `:quit`; history in `~/.telvax_history`;
  `--allow` as for `telvax run`. The session is the library `telvax_repl`, which the playground will use.

* **Debugging in VS Code:** the extension contributes a `telvax` debugger that starts `telvax dap`. F5 on a
  `.tvx` file debugs it without a `launch.json`; the commands **Telvax: Debug Current File** and **Telvax: Run
  Current File Without Debugging** are in the run menu of Telvax files; a launch configuration takes
  `program`, `function`, `args`, `stopOnEntry`, `noDebug` and `allow`. The test that runs inside a real VS
  Code now sets a breakpoint and reads the stack and variables.

* **`telvax dap`, a debug adapter:** speaks the Debug Adapter Protocol on standard input and output, so an
  editor can run a `.tvx` file in the interpreter and stop it at breakpoints (a breakpoint on a line with no
  statement moves to the next one), step over, into and out, pause, look at the calls in progress, open
  variables (lists, maps, types, variants and tuples expand), hover over a name or a field such as `p.x`, and
  see what the program prints in the debug console. The launch configuration takes `program`, `function`,
  `args`, `stopOnEntry`, `noDebug` and `allow`. The VS Code extension does not use it yet.

* **`telvax profile`:** runs a function and reports the time and calls per function (in the function
  itself and with its calls), the hits and time per statement, the time, rows and bytes of each `std`
  operation (`std.tensor.matmul`, `std.table.sql`, ...), and the memory (peak, bytes and number of
  allocations, and the bytes each function allocated). `--top N` limits the statements, `--json`,
  `--collapsed` (flame graph stacks) and `--speedscope` write files. It profiles the interpreter, not
  `telvax build` programs. In the library, `telvax_runtime::profile` and `telvax_runtime::alloc_count`.

* **Debugger hook in the interpreter:** `telvax_runtime::debug` lets a debugger be called before each
  statement, with the calls in progress, the variables of each call (name, type, value) and a way to
  look into lists, maps, types and variants. It is the base for a debug adapter; there is no `telvax debug`
  command or editor support yet. Without a debugger the cost is one flag check per statement.

* **References and rename across files:** find references and rename now follow `import` and
  `from .. import` into the other files of the project, for functions, types, enums, traits, variants,
  fields and methods. One rename edits every file that uses the name; a name imported `as` another keeps
  that alias. Files open in the editor count with their unsaved text. A rename is refused when a file
  has a syntax error, when the name belongs to a dependency, or when the project would have more errors
  after it (a collision). Go to definition on an imported type or variant opens the file that declares it.

* **Go to definition, references and rename for more than variables:** they now work on `type`s, `enum`s,
  `trait`s and aliases (in annotations, `impl`, constructions and patterns), enum variants
  (`Shape.Circle`, `case Shape.Circle(r)`), fields (`p.x`, `Point(x: 1)`, `Point(x: a)` patterns), methods
  (`p.norm()`, `Point.new()`) and top-level `let` globals. Renaming a method also renames it in the trait
  and in the types that implement it. While the file has a syntax error, definition and references keep
  working from the last good analysis, with positions moved past the edit; rename waits until the file parses.
  References no longer take the first match for the declaration, and the check that a rename does not
  collide with another name analyses the file with its imports.

* **Completion in context:** the language server now offers types after `:` and `->`, inside `List[..]`,
  `Map[..]` and `Table[..]`, after `type Id =` and for the fields of a `type` (built-in types, your
  `type`s, `enum`s, `trait`s, aliases and the type parameters in scope). After a dot it knows the methods
  of `Text`, `List`, `Map`, `Option`, `Result`, `Tensor` and `Table`, the methods of your types and the
  defaults of the traits they implement, and the methods of a trait-typed value; it follows calls in a
  chain (`s.trim().`, `xs.first().unwrap().`). `Shape.` lists the variants of an enum and `Point.` the
  functions without `self`. In a closure that is still being typed, the parameter has the type of the
  elements (`xs.map(p => p.`, `std.table.filter(t, r => r.`). Inside a string, the columns of a table are
  offered for `t["`, `t.sql("..` and `std.table.f(t, "..`; other strings and comments offer nothing.
  Items fit the type the code wants first (the parameter of the call, a `return`, the variable being
  assigned), then names in scope, then declarations, then keywords, and carry a detail and a short
  description. The method lists come from one table that the type checker also uses for its suggestions.

* **VS Code README:** the install commands pointed at `ntsation/telvax`, which does not exist; they use `telvax/telvax`.

* **VS Code snippets and a fuller README:** the extension adds snippets for `fn`, `main`, `type`, `enum`,
  `match`, `for`, `test`, `endpoint` and `trait`. Its README lists references, rename and formatting and
  explains how the release publishes to the Marketplace and Open VSX.

* **The documentation is tested:** every ```` ```telvax ```` block in the README, the tour and the use cases is
  checked, checked for formatting and, when it has `fn main`, run; every file under `examples/` is checked
  and checked for formatting. A block that is only a piece of a program is marked ```` ```telvax ignore ````.
  The tour and the use cases now format cleanly and read `examples/dataframe/sales.csv` from the repository root.

* **Lint rules you can configure:** the checks of `telvax lint` now have names (`unused-variable`,
  `unused-function`, `unreachable-case`) and a level, `allow`, `warn` (the default) or `deny`. Set them in
  a `[lint]` table in `telvax.toml` or with `--allow`, `--warn` and `--deny <rule>`; the flags win.
  `telvax lint --list-rules` lists them. A `deny`ed rule is an error and makes the command fail.

* **`telvax fmt` takes directories and shows a diff:** a directory means every `.tvx` file under it (hidden
  folders, `target`, `node_modules` and `.tvpm` are skipped), and no path means this directory.
  `--diff` prints the lines that would change as `@@ line N @@` blocks and writes nothing; like `--check`,
  it exits 1 when something would change. An unknown option is an error.

* **Coverage in `telvax test`:** `--coverage` prints, for each file of the project, the lines with code that
  the tests ran and the ones they did not; `--fail-under N` fails the run when fewer than N% ran. It
  counts lines, not branches, and leaves out the `test_`, `fixture_`, `teardown_` and `cases_` functions.

* **Mocks in `telvax test`:** `std.test.mock(price, fake_price)` or `std.test.mock("std.fs.read", fake_read)`
  replaces a function until the test ends; `std.test.calls(target)` counts the calls. A replacement for
  one of your functions must have its type.

* **Cases in `telvax test`:** `fn cases_double() -> List[(Int, Int)]` runs `test_double(x, want)` once for
  each item and lists each run as `test_double[(2, 4)]`. A tuple fills the first parameters; the rest are
  fixtures. An empty list or items of the wrong type fail the test with a message.

* **Fixtures in `telvax test`:** a test can take parameters; `fn test_x(db: Db)` gets `fixture_db()`, made
  again for each test, and `teardown_db(db)` runs after it even when the test fails. Fixtures can take
  other fixtures. `telvax lint` no longer calls `test_`, `fixture_` and `teardown_` functions unused.

* **`telvax test` takes a directory:** it runs every `test_*.tvx` and `*_test.tvx` file under it (no
  path means this directory), prints each file, and ends with one total. Files with no tests are skipped.

* **`tvpm new` writes valid Telvax, and `tvpm publish` checks first:** the files `new` and `init` create
  used `def` and `str` and failed `telvax check`; they now use `fn` and `Text`. `publish` type-checks the
  package (with its dependencies) and refuses to publish one that has errors, showing them. `tvpm check`,
  `run`, `serve` and `build` in a package with no dependencies no longer ask for `tvpm lock`.

* **`tvpm update [name...]`:** moves the locked versions to the newest that the requirements allow and
  says what changed (`updated mathx 1.0.0 -> 1.2.0`, `added`, `removed`, or `everything is up to date`),
  then downloads what is missing. With names, only those packages move and the others stay at their
  locked version unless a requirement forces them. Before, the only way to pick up a new version was to
  delete `telvax.lock`.

* **`telvax run` reads its arguments by type:** the words after the function are read as the types it
  declares, so `Text` keeps `123` as text and a `List[Int]` takes `[1,2,3]`. A wrong word says which
  argument and which type (`argument `b` of `add` is Int, and `x` is not a value of that type`), a
  wrong count lists the parameters, and an unknown function lists the ones the file has. The function
  name is optional: `telvax run app.tvx` runs `main`. Only `telvax check` prints "ok" now; `run`,
  `test` and `serve` no longer do.

* **`telvax check` takes many files, a package and `--json`:** `telvax check a.tvx b.tvx` checks each
  and says how many failed; `telvax check` with no file checks the entry of the package around the
  current directory (`telvax.toml`); `telvax check --json` prints one JSON array on stdout with, for
  each diagnostic, `file`, `line`, `column`, `end_line`, `end_column` (1-based), `severity`, `message`
  and `notes`. The exit code is 1 when any file has an error, in both modes.

* **`telvax doctor`:** prints the version, the syntax editions it reads, which features this binary was
  built with (tables, live services, GPU, native backend) and the environment variables that change
  its behavior; keys are shown as set or not set, never their value. An unknown command now says
  `unknown command `chek`; did you mean `check`?` instead of printing the whole usage.

* **The syntax is stable from here on:** programs in `tests/editions/2026/` are frozen and must keep
  passing `check`, `fmt --check` and their tests; a test fails if one is edited. `telvax.toml` takes
  `edition = "2026"` (`tvpm new` writes it; an unknown edition is an error). A change that would break
  an old program becomes a new edition. The rules are in `docs/guide/stability.md`.

* **`--allow` limits what a program may do:** `telvax run`, `test` and `serve` take
  `--allow fs.read,fs.write,fs,env,net,all,none`. A call that needs a capability that was not listed
  stops with a message that names the word to add. Without the flag everything is allowed, as before.
  The check happens when the program runs; it is not part of the types.

* **Built-in macros:** `assert!(cond)` quotes the condition when it fails, `assert!(cond, "message")`,
  `dbg!(value)` prints `value = result` to stderr and gives the value back, and `todo!()`,
  `unreachable!()` and `panic!("message")` stop the program (and fit any type). An unknown `name!(...)`
  names the macros that exist. Users cannot define macros. The formatter and the VS Code grammar know
  the `name!(` form.

* **The `|>` operator follows one rule:** `x |> stage` is the call `stage` with `x` as its first argument.
  Names and defaults now count that argument (`1 |> scale(k: 3)` and `1 |> scale` used to fail with
  "missing the argument" and "expected 2 argument(s)"), and a suffix after the stage applies to the
  result of the call (`s |> parse()?`, `n |> make().field`, `n |> items()[0]`; the first two were errors).
  `|>` binds looser than every operator, and the error for `x |> f == 1` says to write `(x |> f()) == 1`.

* **Inferred return type, more places:** a method without `->` (in a `type`, an `extend`, or an
  associated function) returns the type of its last expression; a method that implements a trait returns
  what the trait declares for it; and a global can call a function that has no `->`. `main`, tests,
  endpoints and generic functions still need it.

* **A generic that grows forever is an error:** `fn f[T](x: T): f([x])` is instantiated for `T`, then
  `List[T]`, then `List[List[T]]`, and so on; the checker never finished and used all the memory. A type
  of more than 200 parts in an instance is now an error that says the types keep growing.

* **Deeply nested code no longer hangs or crashes the compiler:** parentheses inside parentheses were
  read twice per level, so twenty levels took seconds and forty never finished; they now take linear
  time. Blocks nested past 64 levels and brackets past 200 are an error that says so, and the parser and
  the checker run on a stack of their own, so a long sum or calls inside calls are checked instead of
  overflowing the stack and ending the process.

* **Methods with type parameters of their own:** `fn map[U](self, f: (T) -> U) -> Stack[U]` in a generic
  or a plain `type`, or in an `extend`. The parameters are inferred from the call and may have limits
  (`[N: Num]`). Before, they were an error ("not supported yet").

* **Type arguments in a call:** `empty[Text]()`, `pair[Int, Text](1, "a")`. It makes a generic function
  that cannot infer its types from the arguments usable, and the "cannot infer" error now says so.

* **Built-in limits for type parameters:** `T: Num`, `T: Ord` and `T: Eq` (and `T: (Num, Ord)`) without
  declaring a trait. A call with a type that does not meet a limit is reported once, at the call, instead
  of again inside the generic function's body.

* **Function types:** `(Int, Int) -> Int` is a type, so a function can be a parameter, a field, a list
  element or a return value (`fn adder(n: Int) -> (Int) -> Int: x => x + n`). `() -> ()` stands for no
  value. A field that holds a function can be called (`handler.run(5)`), and a closure parameter can
  carry its type: `(x: Int) => x + 1`.

* **Imports can be renamed:** `from util import clamp as limit`, `import util.clamp as limit`. Importing
  a module as a whole (`import util`) is an error that says to write `from util import name`, and the
  messages for the modules of your own project no longer say `crate`.

* **Syntax errors say what to write:** a `{ }` body, a parameter without a type, `: Type` for a return
  type, and `use`, `const` and `function` now get the same hint as `def` and `pub`. The extra
  "unexpected `def`" that came before the hint is gone.

* **Methods on `Result` and `Option`:** `Result` has `is_ok`, `is_err`, `unwrap`, `expect`,
  `unwrap_or`, `unwrap_or_else`, `map`, `map_err`, `and_then`, `ok` and `err`; `Option` gains `map`,
  `and_then`, `filter`, `ok_or`, `unwrap_or_else` and `expect`. They are checked: a method that does not
  exist on a `Result` is an error (it used to pass without a type).

* **Inferred return type:** a top-level function without `->` returns the type of its last expression
  (`fn double(x: Int): x * 2` returns an `Int`). `main`, tests, endpoints, generic functions and
  methods still need the `->`.

* **Generic calls and literals:** `let a = id(3)` no longer fixes `a` to `i32` at the call; a later use
  such as `let n: Int = a` decides the type, and the default applies only if nothing does.

## 0.1.0

**Breaking: a new syntax.** Telvax is now easy to read for anyone who knows Python (blocks by
indentation, no braces or semicolons) and keeps its own words and ideas. The Rust-style syntax is gone.
The design is in `docs/design/sintaxe-pythonica.md`; the checker, the interpreter and the native
backend are unchanged except where noted.

```telvax
type Query:
    text: Text
    top_k: Int = 5

fn embed(text: Text) -> Tensor[f32, 768]:
    text
        |> std.text.clean_whitespace()
        |> std.text.truncate(512)
        |> embedder.embed()

@endpoint(POST, "/v1/rag/query")
fn handle(q: Query) -> Result[Reply, Status]:
    let docs = search(embed(q.text), limit: q.top_k)
    ...
```

### Language
* **Blocks:** a line that ends with `:` opens an indented block; `#` starts a comment.
* **Functions and variables:** `fn name(a: Int) -> Int:`; the last expression is the value, `return`
  leaves early. `let x = 1` cannot change, `var x = 1` can; a plain `x = 2` never declares.
* **Types:** `Int`, `Float`, `Text`, `Bool`, `List[T]`, `Map[K, V]`, `T?` for a value that may be `None`,
  `Result[T, E]`, `Tensor[f32, 2, 3]` (the dimensions follow the element type) and `Table[Row]`; sized
  numbers keep `i8`..`i64`, `u8`..`u64`, `f32`, `f64`. Error messages use the same names.
* **Your own types:** `type Point:` with fields and methods in one block, `type Circle(Shape)` to implement
  a trait, `extend Point:`, `enum Shape:` with one variant per line, `trait Shape:` and `type Stack[T]:`.
* **Named arguments and defaults:** `Query(text: "x")`, `search(q, limit: 3)`; a field or a parameter can
  have a default (`top_k: Int = 5`). Names are checked against the function.
* **Functions as values:** `x => x + 1`, `(a, b) => a + b`; an `fn` inside a function is a closure with
  several statements.
* **Words and operators:** `and`, `or`, `not`, `in`, `elif`, `True` / `False` / `None`, `a if c else b`,
  `for i in range(n)`, `for i, x in items`, `pass`. `x is Some(v)` replaces `if let` and `while let`.
* **Modules:** `.` replaces `::`; `from util import clamp`, `import util.clamp`. A name that starts with `_`
  is private; there is no `pub`.
* `@endpoint(POST, "/path")`; `print` ends the line (`std.io.print` does not); values print as
  `True`, `None`, `Point(x=1, y=2)`.
* Kept: `|>` (a line may start with it), `?`, `Some`, `Ok`, `Err`.

### Tools
* `telvax fmt` is rebuilt for indentation and checks that the tokens are unchanged.
* `telvax lint` no longer reports "needless `mut`"; an unused private function is one whose name starts
  with `_`.
* The language server, the VS Code grammar and the playground follow the new syntax.
* Syntax errors say what to write: `def` -> `fn`, a missing `:`, `;`, `..`, `x = 1` without `let`.
* `telvax-migrate` (`tools/migrate`) converts files written in the old Rust-style syntax and keeps their
  comments: `cargo run -p telvax_migrate -- file.tvx`. It will be removed in a later release.

### Moving a program
Run `telvax-migrate` on each file. What it cannot carry over: an `if` or `match` used as a value (write a
conditional expression, or assign inside the branches), blocks used as expressions, closed ranges
(`0..=n` is `range(0, n + 1)`), and typed closure parameters.

## 0.0.5

The project is now called **Telvax** (it was Novar). Everything was renamed: the binaries are `telvax`
and `tvpm`, source files end in `.tvx`, environment variables start with `TELVAX_`, the manifest is
`telvax.toml`, and the repository is `telvax/telvax`. Releases before this one keep the old names.

### Language
* **Errors and control flow:** `expr?` passes the error of a `Result` (or the `None` of an `Option`) up
  to the caller, and `if let` / `while let` match a single pattern.
* **Tuples:** the type `(A, B)`, values, `.0` / `.1`, patterns, and destructuring in `let`, `for` and
  closure parameters.
* **Iterator methods on `Vec`:** `map`, `filter`, `any`, `all`, `find`, `enumerate`, `zip`, `sum`, `min`,
  `max`, `fold`, `for_each`, `skip`, `join`; `Map::entries`.
* **`impl` blocks, traits and generics:** methods on structs and enums, `trait` with
  `impl Trait for Type`, trait-typed values dispatched at run time, and generic functions, structs,
  enums and impls with trait bounds.
* The new syntax runs in the interpreter; the native backend does not compile it yet.

### Docs and examples
* A use-cases guide (`docs/guide/use-cases.md`) and four new runnable examples: word count, a
  shape-checked network, an HTTP service that needs no model, and error handling with `?`.

### Fixes and security
* `rustls` 0.23.46 (RUSTSEC-2026-0349).
* The table tests no longer share a scratch file, and the bundle test waits for the server to answer.

### Releases
* Every pull request merged into `main` is now released automatically with the next patch version,
  so no file needs editing. The VS Code extension is packaged and attached to each release, and
  published to the Marketplace and Open VSX when their tokens are configured.

## 0.0.4

### Language
* **Friendlier syntax** (all additive): `println`, `print`, `read_csv` and `read_parquet` work
  without `std::`; tensors have methods (`x.matmul(w).relu().softmax()`, `sales.price.mean()`) and
  operators (`a + b`, `a * 2.0`); tables have `.sql(...)`; a row type can be written in place
  (`Table<{ region: String, revenue: f64 }>`); `fn main()` may return nothing.
* `Option<T>` (`Some`, `None`, `match`, `unwrap`, `unwrap_or`, ...) and `Map<K, V>` (`std::map::new()`,
  `insert`, `get`, `remove`, `contains_key`, `keys`, `values`, ...), also across the Python and JSON
  boundaries. `Vec` gains `first`, `last`, `pop`, `get`, `sort`, `reverse`; `String` gains `find`,
  `to_int`, `to_float`, `chars`, `lines`.
* Closure parameters can be annotated (`|x: i64| x + 1`), and assigning to a captured variable is a
  compile error (closures capture by value).

### Tools
* The language server finds references and renames variables and functions (a rename that would
  collide with another name is refused). `telvax fmt` indents the line after a trailing `=`.
* Quantization: `--quantize int8-channel` and `--quantize int4-channel` (interpreter only).

### GPU
* Nested tensor operations (`softmax(matmul(relu(matmul(x, w1)), w2))`) keep their intermediate
  results on the GPU. On the M4 a 3-layer network takes 44 ms against 9.0 s in the CPU interpreter;
  the chaining itself saves little there because memory is shared.

### Verification
* The playground page is tested in a real Chromium (Playwright), the extension inside a real VS
  Code, and every published release is installed and run on Linux, macOS and Windows by the release
  workflow. The LLVM job is blocking.
* CI also runs a build of the ~10 MB `lite` binary.


## 0.0.3

### Size
* Two builds per system: the full `telvax` (about 51 MB, down from 58 with full LTO) and a new
  `telvax-lite` (about 10 MB) without SQL and Parquet (tables in memory and CSV still work). `TELVAX_LITE=1` makes the install scripts
  pick it. Build it yourself with `--no-default-features --features live`.

### Language and errors
* `String`: `contains`, `starts_with`, `ends_with`, `replace`, `split`. `Vec`: `push`, `contains`.
* A method that does not exist on a built-in type is a compile error (it used to fail only when
  run), and misspelled names, types, fields and methods get a "did you mean ...?" note.
* A missing `;` is reported right after the previous token instead of listing every token that
  could follow.

### Dependencies
* `wgpu` 30 (tested on a real GPU), `lsp-server` 0.10, `vscode-languageclient` 10 and TypeScript 7
  (the extension now needs VS Code 1.91), newer GitHub Actions and maturin.

### Fixes
* The Dockerfile written by `build --serve` did not create `/out`; it builds now (CI builds it).


## 0.0.2

### Language
* `break` and `continue` in `while` and `for` loops (interpreter and native backend).
* Enums with tuple and unit variants, and `match` over enums, `Result`, integers, strings and
  booleans, with exhaustiveness checking. Enums cross module boundaries and travel as JSON.
  They run in the interpreter; the native backend reports them as unsupported.

### Tools
* `telvax fmt [--check]`: a token-based formatter that keeps comments and your line breaks. The
  language server formats documents too.
* `telvax lint [--deny-warnings]`: unused variables, needless `mut`, unused private functions.
* `telvax --version` and `--help`.

### Platforms and releases
* Windows: CI builds and tests it, releases include a `.zip`, and `scripts/install.ps1` installs
  it. Windows builds have not been run on a real machine by the author.
* Release binaries for Linux arm64 and macOS Intel; pushing a higher `version` to `main` tags and
  publishes a release automatically.
* Dependabot covers Cargo, pip, npm and GitHub Actions; the `time` advisories are fixed (Rust
  1.88 or newer is required).

### Measurements and docs
* The RAG endpoint was measured against a real Ollama and PostgreSQL+pgvector: about 1.9 ms mean
  overhead (`benchmarks/README.md`).
* `CONTRIBUTING.md`, issue templates, a CI job that builds the generated Dockerfile (not run yet).

## 0.0.1 - first public alpha

A first version for trying the language out. Expect rough edges and breaking changes.

### Works
* Front end: lexer, parser with error recovery, typed HIR, literal type inference, tensor shapes
  checked at compile time, `Table<Row>`, loops, `let mut`, arrays, f-strings, modules and `import`.
* `telvax check | run | serve | jit | build | lsp | worker`.
* Interpreter on Arrow: tensors, tables, SQL (DataFusion), CSV and Parquet.
* `@endpoint` functions served over HTTP, with JSON validation; `build --serve` bundles the
  service into one executable and can write a Dockerfile.
* `--live` talks to real Ollama, OpenAI-compatible APIs and PostgreSQL + pgvector.
* Native backend (`--features llvm`, LLVM 22): ints, floats, strings, structs, static-shape `f32`
  tensors, int8 quantized `matmul`.
* `--device gpu` (`--features gpu`): `f32` tensor operations on the GPU through wgpu.
* `--emit ptx` and `--emit stablehlo` for NVIDIA and TPU toolchains (generated, **not executed on
  that hardware**).
* `tvpm` package manager, language server, VS Code extension, Wasm playground, Python bindings
  (zero-copy NumPy, Arrow, Polars, PyTorch), Ray executor, cluster workers.

### Known limits
See [`docs/design/status.md`](docs/design/status.md). Notably: native executables do not serve HTTP
yet, PTX / StableHLO / CUDA-array interchange have not run on real NVIDIA or TPU hardware, the
Dockerfile was never built, and there are no enums, `break` or `continue`.
