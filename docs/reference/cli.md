# Command line

`telvax` is one program with several commands: `telvax <command> [options]`. `telvax --version` prints the
version and `telvax --help` prints the list below. `telvax doctor` says what the build you have can do. The package manager, `tvpm`, is [at the end](#tvpm).

## Synopsis

```text
usage:
  telvax check [--json] [--deny-warnings] [file.tvx...]     no file: the package in this directory
  telvax lint <file.tvx> [--allow|--warn|--deny rule]... [--deny-warnings] [--list-rules]
                                                            lint rules; `--list-rules` shows them all
  telvax fmt [--check] [--diff] [file.tvx|dir]...             format in place (`-` reads stdin; no path: this directory)
  telvax migrate [--check] [file.tvx|dir]...                rewrite a program to the next edition (2027-preview)
  telvax schema <file.csv|.parquet|.arrow> [--name Row]      the `type` for the columns of a data file
  telvax doc [--public] [-o out.md] [file.tvx|dir]...      Markdown reference from the types, signatures and `#` comments
  telvax test [file.tvx|dir] [name] [--allow list] [--max-depth N] [--coverage] [--fail-under N]
                                                            run the `test_*` functions (a directory: `test_*.tvx`, `*_test.tvx`)
  telvax run <file.tvx> [function] [args...] [--allow list] [--max-depth N] [--quantize int8|int8-channel|int4-channel] [--device gpu]
  telvax profile <file.tvx> [function] [args...] [--allow list] [--max-depth N] [--top N] [--json f] [--collapsed f] [--speedscope f]
                                                            time per function, line and std operation, and memory
  telvax infer <dir> --prompt <text> [--max-new-tokens N] [--temperature F] [--top-p F] [--top-k K] [--seed N]
                                                            local HF Qwen2/Llama decoding (CPU)
  telvax chat <dir> [--max-new-tokens N] [--temperature F] [--top-p F] [--top-k K] [--seed N]
                                                            interactive local decoding over `infer`
  telvax finetune --base <dir> --data <jsonl> [--lora r=16,alpha=32,dropout=0.05]
                  [--quantize nf4] [--targets q_proj,v_proj] [--epochs 2] [--lr 2e-4]
                  [--batch-size 4] [--grad-accum 4] [--max-seq-len 512] [--seed 0]
                  [--resume <checkpoint-dir>] [--out <dir>]
                                                            native LoRA/QLoRA SFT on CPU
  telvax eval --base <dir> [--adapter <dir>] --data <eval.jsonl> [--batch-size 4]
              [--seed 0] [--warmup 1] [--runs 3] [--quantize nf4] [--out <report.json>]
                                                            deterministic LLM evaluation
  telvax new <name> [--lib | --template lib|job|service]    create a project (delegates to `tvpm new`)
  telvax init                                               initialize a project here (`tvpm init`)
  telvax add <name>[@req] [--path DIR]                      add a dependency (`tvpm add`)
  telvax publish                                            publish this package (`tvpm publish`)
  telvax upgrade [version]                                  update the compiler (`telvaxup` or `telvax self`)
  telvax env [list|use|install|uninstall|active] [version]  manage installed compiler versions (`telvaxup`)
  telvax doctor                                             what this build can do and how it is set up
  telvax self update [version] | self uninstall             update or remove what the install script installed
  telvax repl [file.tvx...] [--allow list] [--max-depth N]  type definitions, variables and expressions and see the result
  telvax dap                                                debug adapter over stdio (breakpoints, stepping, variables)
  telvax lsp                                                language server over stdio
  telvax worker [--listen host:port] [--token T]            run calls for a coordinator
  telvax serve <file.tvx> [--port N] [--host H] [--seed docs.jsonl] [--live] [--allow list] [--max-depth N] [--quantize int8|int8-channel|int4-channel] [--device gpu] [--metrics] [--log-format json|text] [--log-level debug|info|warn|error] [--cors origins] [--rate-limit N/min] [--security-headers] [--process-time-header] [--shutdown-wait N] [--error-format telvax|detail] [--static DIR] [--watch]
  telvax build --serve <file.tvx> [-o out] [--dockerfile]   single-binary server (+ Dockerfile)
  telvax build --bundle <file.tvx> [-o out] [--function f] [--dockerfile]
                                                            single binary that runs `main` (or `f`) with its flags
  telvax jit <file.tvx> <function> [args...]                 (native, needs --features llvm)
  telvax build <file.tvx> [-o out] [--emit exe|obj|llvm-ir|mlir|ptx|stablehlo] [-O 0-3] [--sm sm_80]
                                                    (all but stablehlo need --features llvm)

--allow takes a list of fs.read, fs.write, fs, env, net, process, all, none. Without it everything is allowed.
```

This block is the output of `telvax --help`, and a test checks that it still is.

## Exit status

| Status | Meaning |
|---|---|
| 0 | The command did what it was asked. |
| 1 | It failed: a program with errors, a failing test, a file that needs formatting, a missing file. The reason is printed after `error:`. |
| 2 | It was called wrongly: an unknown command (with a suggestion when one is close) or options that do not fit. |

## Options several commands share

`--allow list`
: The permissions the program has: `fs.read`, `fs.write`, `fs` (both), `env`, `net`, `process`, `all` or `none`, separated by commas
  (`--allow fs.read,net`). A function that needs one that was not given stops with an error. `telvax serve` and the playground never grant `process`, so a request cannot start a program on the host. Without `--allow`
  everything is allowed. Taken by `run`, `test`, `profile`, `repl` and `serve`. (`lint` has its own
  `--allow rule`, see below.)

`--max-depth N`
: How deep calls may go before the interpreter reports a stack overflow. The default is 2000; `TELVAX_MAX_DEPTH=N` sets it too, which also covers a binary made by `telvax build --bundle` or `--serve`. The native stack grows on demand, so a larger number is safe; there is no tail-call optimisation. Taken by `run`, `test`, `profile`, `repl` and `serve`.

`--quantize int8 | int8-channel | int4-channel | none`
: Runs `f32` matrix products with integer arithmetic. See the section Quantization of the [tour](../guide/tour.md). Taken by `run`, `serve` and `build`.

`--device cpu | gpu`
: Where tensor operations run; `gpu` needs a build with the `gpu` feature and a GPU (`telvax doctor` says if the build has it). Taken by `run` and `serve`.

`--workers host:port,host:port`
: Sends the calls of `std.dist.map` to machines that run `telvax worker`. The environment variable `TELVAX_WORKERS` is the
  default. Taken by `run` and `serve`.

## Commands

### `telvax check`

Parses and type-checks the files named, or, with none, the package in the current directory (the one with a
`telvax.toml`). Prints each error with its place, and fails if there is any.
`--json` prints the diagnostics as JSON, one object each with `file`, `line`, `column`, `end_line`, `end_column`,
`severity`, `message` and `notes`, for editors and scripts.

### `telvax lint`

Checks a file, then reports code that is not used: variables, functions, cases that can never be reached.
`--list-rules` prints every rule with what it finds. The level of a rule (`allow`, `warn`, `deny`) comes from the
`[lint]` table of `telvax.toml` and then from the flags `--allow rule`, `--warn rule` and `--deny rule`.
`--deny-warnings` makes a warning fail the command.

The three original rules (`unused-variable`, `unused-function`, `unreachable-case`) warn by default. Five more are
opt-in, so that installing a newer Telvax cannot make an existing project fail: `shadowed-name`, `unused-import`,
`unused-result` (a `Result` whose value is thrown away), `always-true-comparison` and `unnecessary-var` (a `var`
nothing reassigns). Write `rule = "warn"` or `rule = "deny"` in `[lint]` to turn one on.

### `telvax migrate`

Rewrites a program or a package from edition 2026 to `2027-preview` where that can be done mechanically: today, every
`std.string.X` (a call, an `import`, and the expressions of f-strings; never text or comments) becomes `std.text.X`, and
the `edition` line of the package's `telvax.toml` is set to `2027-preview`. It says what it changed, file by file.
`--check` writes nothing, says what would change and fails when something would, for a CI. A directory means every `.tvx`
file under it; no path means this directory. See `docs/guide/stability.md`.

### `telvax fmt`

Rewrites files in the one format Telvax has, and prints `formatted <file>` for each one it changed. A folder means
every `.tvx` file under it; no path means the current directory; `-` reads the source from the standard input and
writes the result to the standard output. `--check` changes nothing and fails if a file would change, which is what a
CI job wants. `--diff` shows what would change.

The `[fmt]` table of `telvax.toml` sets `max-width` (the column past which a call, list or signature is wrapped at
its commas, default 200) and `quote` (`preserve`, `double` or `single`, default `preserve`). Wrapping only inserts
line breaks inside `()`, `[]` and `{}`, where layout is not syntax, and the formatter is idempotent: formatting a
file twice leaves the second pass with nothing to do. A setting is read from the nearest `telvax.toml` above each
file.

### `telvax schema`

Reads a `.csv`, `.parquet` or `.arrow` file and prints the `type` for its columns, to paste above
`let t: Table[Sales] = read_csv("sales.csv")`. A CSV is read in full: its header gives the names and its values the
types (`Int`, `Float`, `Bool`, `Date`, `Timestamp`, else `Text`), and a column with an empty value is written `T?`. For
Parquet and Arrow the file's own schema is used, including which columns may be empty. The type is named after the file
(`sales_2024.csv` gives `Sales2024`); `--name Row` picks another name. A column whose name is not a valid field name
(`unit price`) is reported, not renamed.

### `telvax doc`

Writes a Markdown reference of the functions, types, enums and traits in the files named (a folder means every `.tvx`
file under it), with the `#` comment lines written directly above each one. `--public` leaves out the names that
start with `_`. `-o out.md` writes a file instead of the standard output.

### `telvax test`

Runs the functions named `test_...` in a file; a test passes when it returns and fails when it stops with an error
(`assert`, `assert_eq`, `fail`, any runtime error). A folder runs every `test_*.tvx` and `*_test.tvx` file under it. A
second word, `name`, runs only the tests whose name contains it. It prints `N passed, M failed` and fails if any test
did. `--coverage` also reports which lines of the program the tests ran; `--fail-under N` (0 to 100) turns that into a
gate: the command fails if fewer than `N` percent of the lines ran. The functions of `std.test`, such as
`mock`, are in the [library reference](std.md).

### `telvax run`

Calls a function of a program: `telvax run app.tvx main`, or just `telvax run app.tvx` to call `main`. The words after the
function name are its arguments, in order. A `Text` parameter takes the word as it is; any other type takes JSON (`3`,
`true`, `[1, 2]`, `{"a": 1}`). The value the function returns is printed, unless it returns nothing.

A parameter can also be given by name, as a flag in kebab-case: `num_topics` is `--num-topics`, written `--num-topics 5` or
`--num-topics=5`. The words that are not flags come first and fill the parameters in order; a flag after them names the
rest.

```sh
telvax run report.tvx main --sample 5000 --num-topics 5 --verbose
```

A parameter that is left out takes its default, when it has one written as a literal (`sample: Int = 2000`), and is `None`
when its type is `Int?` or another optional. One with neither is an error that names the flag. A `Bool` parameter needs
no value: `--verbose` is `True`, and `--verbose=false` or `--verbose false` is `False`. An unknown flag, a flag that is
given twice, a flag with no value and a value of the wrong type are errors that say which flag and what was expected.

`telvax run report.tvx main --help` (or `-h`) prints the `#` comment written right above the function, as its description,
and the parameters with their types and defaults, and runs nothing.

The program can end with a status: `std.process.exit(code)` stops it at once with that code (0 to 255), and a function
that returns an `Err` ends it with status 1 and the error on the standard error. `std.env.args()` gives the words after the
function name, for a program that reads them itself.

### `telvax profile`

Runs a function like `run` and reports where the time and the memory went: per function, per line and per `std`
operation. `--top N` limits the report to the `N` statements that took the longest. `--json file`, `--collapsed file` (for flame graph tools) and
`--speedscope file` also write the report in those formats.

### `telvax new`

Creates a project directory with `telvax.toml`, `src/main.tvx` and the files a new project needs.
Delegates to `tvpm new`; the forms are `--lib`, `--template lib|job|service` and `<name>`.

### `telvax init`

Initializes `telvax.toml` in the current directory (delegates to `tvpm init`).

### `telvax add`

Adds a dependency to `telvax.toml` — `telvax add <name>[@req] [--path DIR]` — and downloads it on
the next `telvax check`/`telvax run`. Delegates to `tvpm add`.

### `telvax publish`

Publishes this package to a registry directory (delegates to `tvpm publish`).

### `telvax upgrade`

Updates the installed compiler. If `telvaxup` is on `PATH`, runs `telvaxup install [version]`;
otherwise runs `telvax self update [version]` on what the install script put on the machine.

### `telvax env`

Manages installed compiler versions through `telvaxup`: `telvax env` lists them, and
`telvax env use|install|uninstall|active [version]` switches or inspects the active version.

### `telvax infer`

Local decoding over a Hugging Face Qwen2/Llama model directory (`--prompt`, `--max-new-tokens`,
`--temperature`, `--top-p`, `--top-k`, `--seed`), on CPU.

### `telvax chat`

Interactive local decoding over `telvax infer` for a model directory, with the same generation flags.

### `telvax finetune`

Native LoRA/QLoRA supervised fine-tuning on CPU over a base model directory and a JSONL dataset
(`--base`, `--data`, `--lora`, `--quantize`, `--targets`, `--epochs`, `--lr`, `--batch-size`,
`--grad-accum`, `--max-seq-len`, `--seed`, `--out`).

### `telvax eval`

Deterministic LLM evaluation over a base model (and optional `--adapter`) and a JSONL dataset
(`--batch-size`, `--runs`, `--warmup`, `--quantize`, `--out`).

### `telvax doctor`

Prints `Telvax Environment Diagnostics`: one `[OK]` or `[WARN]` line for the CLI, the package manager,
architecture, runtime, standard library, package registry, LLVM backend, version manager and `PATH`,
followed by `Environment is ready.`. A `Details` section below lists the syntax editions, what this build
can do (`tables`, live services, GPU, native backend) and the environment variables that matter
(`TELVAX_LIVE`, `OLLAMA_HOST`, `OPENAI_API_KEY`, `TELVAX_WORKERS`, `TELVAX_CLUSTER_TOKEN`). A key or a
token is shown as `set` or `not set`, never its value. Put the output in a bug report.

### `telvax self`

For what `scripts/install.sh` or `scripts/install.ps1` installed. `telvax self update` installs the latest stable
release in the same folder, keeping the build (full or lite); `telvax self update 1.0.0` installs that version.
`telvax self uninstall` removes `telvax`, `tvpm` and the `PATH` line the installer added, and nothing else. A
program installed another way (cargo, a package manager) is left to that tool, and the command says so.

### `telvax repl`

Starts an interactive session: type definitions, variables and expressions, and see the result. Files named on the
command line are loaded first. The same session is in the playground. In the session, `:help` lists its commands.

### `telvax dap`

The debug adapter (breakpoints, stepping, variables), speaking the Debug Adapter Protocol over the standard input and
output. Editors start it; the VS Code extension does. You do not run it by hand.

### `telvax lsp`

The language server, speaking the Language Server Protocol over the standard input and output. Editors start it; the
VS Code extension does. You do not run it by hand.

### `telvax worker`

Runs calls for a coordinator, so that `--workers` can spread `std.dist.map` over machines. It listens on
`--listen host:port` (default `127.0.0.1:7077`) and, when `--token T` or the environment variable
`TELVAX_CLUSTER_TOKEN` is set, answers only to a coordinator that has the same token.

### `telvax serve`

Serves the `@endpoint` functions of a program over HTTP, with the request validated and the answer written as JSON,
until it is stopped (Ctrl-C or SIGTERM). It listens on `--host` (default `127.0.0.1`) and `--port` (default `8080`). A program
without `@endpoint` functions is an error. `--live` uses the real Ollama, OpenAI and PostgreSQL services instead of the
offline stand-ins (and needs `net`). `--seed docs.jsonl` fills the vector store before the first request: one JSON
object per line with the text fields `collection`, `id` and `text`; each text is embedded and stored.

`--watch` is for development. It watches the files of the program (the entry file, the modules it imports, the files it
embeds with `std.fs.embed`, and `telvax.toml` and `telvax.lock` of its project) and, when one changes, checks the
program and starts the server again on the same host and port. If the check fails, the errors are printed with their
lines and the server that is running is kept, so a typo does not take the service down. The new server runs `on_start`
again, and what the old one held in memory is lost. If the program has errors when `--watch` starts, it waits for a change instead of exiting.
Ctrl-C and SIGTERM stop the server and `--watch` together. The other options are passed to the server as they are.

`--metrics` serves `GET /metrics` in the Prometheus format: `http_requests_total{method,path,status}`, the
histogram `http_request_duration_seconds{method,path}`, the counters the program makes with
`std.metrics.count(name)` and the gauges it sets with `std.metrics.set(name, value)` (the last value wins), each under its own name
(`name`, or `name{label="value"}` with labels) and its own `# TYPE`. A name is a counter or a gauge, not both. `path` is the route as written in the program, so the number
of series does not grow with the ids in the URLs. `--log-format json` (or `text`) writes one line per request to the
standard error: time, level, request id, method, path without the query string, status and duration. The level is
`info` for a status under 400, `warn` for 4xx and `error` for 5xx; `--log-level` (or `TELVAX_LOG_LEVEL`) is the lowest one
that is written, `info` by default, so `--log-level warn` keeps only the requests that failed. The lines of
`std.log` follow the same format and level. With either flag every
answer has an `x-request-id` header, the one the client sent if it is short and plain, otherwise a new one; the
function can read it with `req.header("x-request-id")`. A program started with `telvax build --serve` takes the same
flags, or `TELVAX_METRICS=1` and `TELVAX_LOG_FORMAT=json`; a flag wins over the variable.

The request also has a W3C `traceparent` (Trace Context): the one the client sent when it is valid, otherwise a new trace.
Its trace id is in the request line (`trace_id=...`, or `"trace_id"` in JSON) and in the lines of `std.log` written
while the request is answered, with the request id, and `std.http.client` sends the trace on with a span of its own, so the
lines of two Telvax services, or of any service that reads `traceparent`, can be joined by the trace id. The function reads
it with `req.header("traceparent")`.

With `OTEL_EXPORTER_OTLP_ENDPOINT` (or `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`) set, the spans go to that collector over
OTLP/HTTP in its JSON encoding (`/v1/traces`): one for each request (`GET /items/{n}`, with the method, path, route and
status, and the reason of a runtime error), and one for each call the program makes while answering it: `std.http.client`,
the Ollama and OpenAI clients, and the statements to PostgreSQL (with their text). The service is named by
`OTEL_SERVICE_NAME`, or by the program's file. The spans are sent every 2 seconds and when the server stops; a collector that
does not answer loses them with one line on the standard error, and never slows a request.

A function that fails at run time (an index out of bounds, a division by zero) answers `500` with `Internal server error`, in both
error formats, because the interpreter's message names the inside of the program. The message goes to the standard error
with the request id, as a line `error GET /path 500 request_id=...: runtime error: ...` (a JSON object with `--log-format json`).
A function that returns `Err(Status.Internal(message))` keeps sending its `message`, because the program chose it.

`on_error: [report]` in the `serve:` block names functions written `fn report(req: Request, route: Text, message: Text):`
(or `-> Result[(), Text]`) that are called with each such runtime error: the request, the route as declared (`/items/{n}`)
and the message the client does not see. They are the place for a report to Sentry or any other service: a package
is a function, not a change of the server. They run on the thread of the request, after the answer is decided, so their
`std.log` lines have its trace and request ids; one that fails is written to the standard error and changes nothing.
An error the program chose (`Err(Status....)`) does not call them.

Three more options go around every answer. `--cors ORIGINS` (`*`, or origins separated by commas) lets a browser page of
an allowed origin read the answer: it adds `access-control-allow-origin` and answers a preflight `OPTIONS` with `204`;
credentials are not supported. `--rate-limit N/unit` (`second`, `minute` or `hour`) allows `N` requests from one client in
each window, and answers `429` with `retry-after` after that; the client is the address of the connection, or the first
address of `x-forwarded-for` with `--trust-proxy`. `/healthz` is never limited. `--shutdown-wait N` (or `TELVAX_SHUTDOWN_WAIT`) is the number of seconds a server that was stopped
waits for its requests and background tasks (30 by default). `--security-headers` adds
`x-content-type-options: nosniff`, `x-frame-options: DENY`, `referrer-policy: no-referrer` and `cache-control: no-store`
to the answers that do not set them. The variables are `TELVAX_CORS`, `TELVAX_RATE_LIMIT`, `TELVAX_SECURITY_HEADERS`
and `TELVAX_TRUST_PROXY`. The counts of the rate limit are kept in memory, per process.

`--static DIR` (or `static: "public"` in the block, or `TELVAX_STATIC`) serves the files of a folder, relative to the
program, for the paths that no endpoint takes: `GET /app.css` is `public/app.css` and `GET /` is `public/index.html`. The
routes of the program and the paths the server answers itself (`/healthz`, `/openapi.json`, `/docs`, `/metrics`) come
first. Only `GET` and `HEAD`; the content type comes from the extension, with an `etag` and `cache-control: no-cache`, so
a browser that has the file gets a `304`. There is no listing (a folder serves its `index.html` or nothing), and a path
that would leave the folder (`..`, a link that points out of it) is a `404`. A folder that does not exist stops the start.
A server made by `telvax build --serve` does not embed the folder: it reads it relative to where it runs.

These options can also be written in the program, in a `serve:` block of the entry file:

```
serve:
    metrics: True
    log_format: "json"
    log_level: "info"
    cors: "*"
    rate_limit: "100/min"
    security_headers: True
    process_time_header: True
    trust_proxy: False
    shutdown_wait: 30
    error_format: "detail"
    on_start: [init_db]
    on_error: [report]
    static: "public"
```

Each line is one of the options above (`--log-format` is `log_format`), with a fixed value: `True` or `False`, a whole
number of seconds, or a text. A line can instead read a variable when the server starts, `env("NAME")` or
`env("NAME", "default")`, as in `cors: env("CORS_ORIGINS", "*")`: the value is the text of the variable, or the default when
the variable is unset or empty (with no default the line is left out), read as the flag reads it. A `True or False` option
is on for `1` or `true`; the default of one is `1`, `true`, `0` or `false`. `telvax check` refuses a default that the option
would refuse; a variable that the option refuses (`LOG_LEVEL=loud`) stops the start with
`serve: LOG_LEVEL="loud" is not a value of `log_level`: ...`. Nothing is converted: `RATE_LIMIT_PER_MINUTE=100` is not
`100/min`. `telvax check` reports a name that is not in the list, a value of the wrong type or one the
flag would refuse, a name written twice and a second `serve:` block. The block of a module that the entry file imports is
left out with a warning, so a test file can import the module of a service and call its endpoints as functions. A
variable (`TELVAX_METRICS`, ...) wins over the block and a flag wins over the variable. `--port`, `--host`, `--live`,
`--allow`, `--seed`, `--quantize` and `--device` are not in the block: they depend on where the program runs. A binary
from `telvax build --serve` keeps the block.

`middleware: [names]` lists functions marked `@middleware`, of the form `fn name(req: Request, next: Next) -> Response`
(`Request`, `Response` and `Next` from `std.http`), outermost first. They run inside the built-in options and wrap every
request, the routes and `/health`, `/metrics`, `/openapi.json` and `/docs` too. A middleware that does not call `next`
answers by itself; one that calls it gets the `Response` of the rest of the chain, whose status and headers it may change
(the body is passed on as it was), and `next` can be called once. A middleware that fails answers with `500`. `telvax check`
refuses a name that is not a function marked `@middleware`, a wrong signature and a name written twice, and warns about a
`@middleware` of the entry file that the list does not mention. They run in the interpreter, which costs more than a built-in
option.

`on_start: [names]` is the one line that is not a literal: a list of top-level functions with no parameters, each giving
nothing or a `Result[(), Text]`, which run once, in the order written, before the port is opened (so `/health` does not
answer until they are done). They run with the permissions of the program (`--live`, `--allow`). A function that returns
an `Err`, or fails, stops the start: the message goes to the standard error as `on_start: NAME failed: MESSAGE` and the
exit status is 1. `telvax check` reports a name that is not a function, a function with parameters or another return type,
and a name written twice. A function can come from another file (`from db import init_db`). They do not run under `telvax run`
or `telvax test`.

### `telvax build --bundle`

`telvax build --bundle app.tvx -o app` writes one binary with the program, the files it reads with `std.fs.embed` and the
interpreter, as `--serve` does, for a program that is not a server: a batch job. When it starts it runs `main` (or the
function named by `--function f`) with its arguments, as `telvax run app.tvx main ...` would: the flags of the function, its
defaults, `--help` (with the name of the binary and the comment above the function), `--allow`, the status 1 of an `Err`.
It needs no source tree: `./app --who you --times 2` works from any directory. `--dockerfile` writes a `Dockerfile` that
builds it in the published image and runs it in a distroless one, with the arguments of `docker run IMAGE ...` as its
flags.

### `telvax build --serve`

Makes one executable that contains the program and the server: `telvax build --serve app.tvx -o app`. It copies the
`telvax` that runs the command and appends the program, so it is as large as `telvax`. When started it
serves the program: it listens on `0.0.0.0`, on `PORT` if that is set, and `--port` and `--host` still win. `HOST` sets
the address, and `TELVAX_LIVE=1` turns on `--live`. `app --healthcheck [/path]` asks the server of this machine for
`/path` (`/healthz` if left out; the port is `--port`, `PORT` or 8080) and exits 0 on a 2xx answer, 1 otherwise: a
container has no `curl` for that. `--dockerfile` also writes a `Dockerfile` for it next to the program: it copies the
whole directory (the other modules and the files read by `std.fs.embed` have to be there; a `.dockerignore` keeps out
the rest), builds from `ghcr.io/telvax/telvax` (or the image in `--build-arg TELVAX_IMAGE=...`) and has a `HEALTHCHECK`
that calls `--healthcheck`. It runs as the user `nonroot` of the distroless image, written as the number `65532:65532` so
Kubernetes can check `runAsNonRoot`. [Deploying a service](../guide/deploy.md) takes the image to Docker Compose, AWS Lambda,
Cloud Run and Kubernetes.

### `telvax build`

Compiles a program with the native backend (LLVM and MLIR), so it needs a `telvax` built with `--features llvm`; the
published binaries are not, and `telvax doctor` says. `--emit` picks the output: `exe` (default, a program named after
the file), `obj` (an object file), `llvm-ir` and `mlir` (printed), `ptx` (printed; `--sm sm_80` picks the GPU
generation) and `stablehlo` (printed). `device` prints the device-kernel manifest for device-resident
tensors: the kernels and explicit transfers a program needs, and the `std.tensor` call that made a
function unsupported. `-o` names the output file. `-O 0` to `-O 3` is the optimisation level
(default 2). `--emit ptx`, `--emit stablehlo` and `--emit device` do not need the native backend.

### `telvax jit`

Compiles a function with the native backend and calls it at once: `telvax jit app.tvx norm 3.0 4.0`. Needs `--features llvm`.

## `tvpm`

`tvpm` is the package manager. It reads `telvax.toml`, writes `telvax.lock`, and runs the matching `telvax` command with the
dependencies installed. `tvpm --help` prints the list of commands. `tvpm` finds the project in the current directory or the
nearest parent that has a `telvax.toml`. Exit status: 0 when the command did what it was asked, 1 when it failed (the reason
is printed after `error:`), 2 for an unknown command.

### Registry

A registry is a directory or an `http(s)://` URL with the same layout:
* `index/<name>.json` has one JSON line per published version (`name`, `vers`, `deps`, `cksum`, `yanked`, and `removed` and
  `description` when they apply).
* `packages/<name>-<version>.nvpkg` is a gzip-compressed tar with `telvax.toml`, `src/**/*.tvx` and the `README.md` and `LICENSE*`
  files if there are any.
* `names.json` lists each package with its newest usable version and its description, for `tvpm search`.
* `caps/index.json` maps each native capability name to its published versions.
* `caps/<name>-<version>.toml` is a native package: `type = "native"`, `[artifacts]` from target triple to asset
  filename, and `[download]` with the official artifact URL. Every asset has a `.sha256` sidecar.

Any static file host works. Native capability artifacts are fetched over HTTPS, never plain HTTP.

The **official registry** is [`telvax/registry`](https://github.com/telvax/registry), served at `https://telvax.github.io/registry`,
and `tvpm` uses it when no other is given. `--registry <where>`, before or after the command, or `TVPM_REGISTRY` names another.
Downloaded packages are unpacked in `$TVPM_HOME`, or `~/.tvpm`, and their checksum is checked against the index.

`tvpm publish` and `yank` write to a **directory**. To publish to the official registry, clone it, run
`tvpm publish --registry <clone>` and open a pull request with the result. Its workflow runs `tvpm registry check` on it, and
its README has the rules: a flat namespace, owners in `owners.json`, a license, and files that never change once published.

A version can be **yanked** (new resolutions skip it, existing lock files still install it). It can also be **removed**, only
for malware or a legal reason: its archive is deleted, its line stays with a `removed` reason, and installing it fails with
that reason.

### Commands

`tvpm new <name> [--lib | --template lib|job|service]`
: Creates the folder `<name>` with `telvax.toml`, `src/main.tvx` (`src/lib.tvx` with `--lib`) and a `.gitignore`. The name is
  lowercase letters, digits and single `_`, starting with a letter, and not `std`, `crate`, `self` or `super`.
  `--template lib` is `--lib` with the rest of what a library needs: a documented function and a test in `src/`
  (`src/test_lib.tvx`), a `README.md`, a `CHANGELOG.md`, a `Makefile` (`make check` runs `fmt --check`, `lint`, `check` and
  `test`), a `.pre-commit-config.yaml` and a CI workflow that runs the same checks and, on a tag `v*`, `tvpm publish` when the
  repository has the variable `TVPM_REGISTRY`. `--template job` is a program: `src/main.tvx` with a `main` that takes flags and
  has defaults (see `telvax run`), its test, and a `Dockerfile` that runs it in the published image `ghcr.io/telvax/telvax`.
  `--template service` is a service: an `@endpoint` and its test, a `Dockerfile` that serves it on port 8080 and an
  `.env.example`. Both have the README, CHANGELOG, `Makefile` (with `docker-build` and `docker-run`), pre-commit file,
  `.dockerignore` and a CI workflow that runs the checks and builds the image. An unknown template is an error before
  anything is written.

`tvpm init`
: Does the same in the current directory, named after it. Fails if `telvax.toml` is already there.

`tvpm add <name>[@req] [--path DIR]`
: Adds a dependency to `telvax.toml`. `name@1.2` writes that requirement; without one, `tvpm` looks up the newest version that is
  not yanked in the registry and writes `^<version>`. `--path DIR` depends on a directory (relative to the project) whose package
  has that name. It does not lock or download: run `tvpm install`.

`tvpm remove <name>`
: Removes a dependency from `telvax.toml`. If `name` is an installed native capability (or a name with a `-`, such as
  `onnx-runtime`), it removes the capability instead; see [Native capabilities](#native-capabilities).

`tvpm lock`
: Resolves the versions and writes `telvax.lock`. It prints each locked package.

`tvpm install`
: Locks if `telvax.lock` is missing or does not match `telvax.toml`, then downloads the registry packages that are not installed.
  This form takes no name and is unchanged.

`tvpm install <name>[@version]`
: Installs a native capability from the registry: `tvpm install onnx-runtime` picks the newest version for this target,
  and `tvpm install onnx-runtime@1.32.0` picks that one. It prints the installed version and path. It needs no
  `telvax.toml`; `--registry` (or `TVPM_REGISTRY`) selects the registry.

`tvpm caps`
: Lists the installed native capabilities with their versions, target triples and paths.

`tvpm update [name...]`
: Moves the locked versions to the newest that fit. With names, only those registry packages move, and the others stay where
  the lock has them unless a requirement forces them. It prints `updated name 1.0.0 -> 1.1.0` for each change.

`tvpm tree`
: Prints the dependency tree.

`tvpm search <text>`
: Lists the packages whose name or description contains `text` (in any case), each with its newest version that is not
  yanked and its description. It reads `names.json`, so it works with the official registry and with any URL.

`tvpm publish`
: Checks the package like `telvax check`, packs it and adds it to the directory registry. It fails if the package does not pass
  the check, if that version is already published (raise `version` first), or if it has a path dependency: a published package
  may depend only on registry packages.

`tvpm yank <name> <version> [--undo]`
: Marks a published version as yanked. A new resolution skips it, and a `telvax.lock` that already names it still installs it.
  `--undo` marks it again as available.

`tvpm registry check [dir] [--base DIR] [--author LOGIN]`
: Checks a registry directory against the rules of the official one:
  * every index line, its archive and checksum, and that the archive is the package and version the line says;
  * a license (`license` in `telvax.toml` or a LICENSE file);
  * no two names that are the same without their `_`;
  * that `names.json` matches the index.

  With `--base` (a checkout of the branch the change goes into) it also checks the change:
  * published archives and lines do not change, except to be yanked or removed, and no version or name is deleted;
  * `--author` owns every name it touches in `owners.json` (a new name must list its author);
  * each new version unpacks, passes `telvax check` with its dependencies from the registry, and passes `telvax test` in
    every file that has `test_` functions.

  Exits 1 with the list of problems.

`tvpm registry names [dir]`
: Writes `names.json` from the index. `publish` and `yank` do it themselves.

`tvpm check`, `run [file] [fn]`, `serve [file] [flags]`, `build [--serve | --bundle] [file] [flags]`
: Lock and install if needed, then run `telvax check`, `run`, `serve` or `build` on the entry file, or on a file of the
  package named first (`tvpm serve src/api.tvx`), with the rest of the words as arguments. `run` without a function calls
  `main`. `build --serve` and `build --bundle` make the binaries of `telvax build`. `tvpm` starts the `telvax` next to it, or the one in `TELVAX_BIN`, or
  the one in `PATH`.

### Native capabilities

A native capability is an optional shared library that a normal `telvax` binary loads at run time. The first one is
`onnx-runtime`, which `std.onnx` needs; without it, that module returns an error naming `tvpm install onnx-runtime`.
A capability is not a `.tvx` dependency: it is installed once per user, not into a project.

```sh
tvpm install onnx-runtime          # newest version for this target
tvpm install onnx-runtime@1.32.0   # a specific version
tvpm caps                          # what is installed
tvpm remove onnx-runtime
```

The install goes to `$TELVAX_CAP_PATH/<target>/<name>-<version>/`, or `~/.telvax/caps/<target>/<name>-<version>/`
when that variable is unset; `<target>` is the Rust target triple of the running binary (`TELVAX_TARGET` can override
it for cross-installs). The executable finds the library through `TELVAX_CAP_PATH` or that same default.

A capability is published in the registry as `caps/<name>-<version>.toml`:

```toml
[package]
name = "onnx-runtime"
version = "1.32.0"
type = "native"
onnx-runtime = "1.32"              # the ONNX Runtime minor version the binary expects

[download]
url = "https://github.com/microsoft/onnxruntime/releases/download/v{version}/"

[artifacts]
x86_64-unknown-linux-gnu = "libonnxruntime.so.1.32.0"
aarch64-apple-darwin = "libonnxruntime.1.32.0.dylib"
```

`{version}` and `{target}` in `url` are expanded. The named file and its `.sha256` sidecar are downloaded over HTTPS
and the install is refused on a checksum mismatch. A registry directory can keep the files next to the manifest (a
relative `url` then resolves against `caps/`), which is how the test fixture works without a network.

Before downloading, `tvpm` checks two things. The manifest must have an artifact for the current target; otherwise it
prints the target it was asked for and the ones that exist. Its `onnx-runtime` minor version must be the one the binary
was built against (1.32 for this release); otherwise the error names both versions. There is no opt-out: native code is
trusted code, so the artifact must come from the official registry and its checksum must match.

### `telvax.toml`

```toml
[package]
name = "app"                  # required
version = "0.1.0"             # required, semantic version
edition = "2026"              # the syntax the package is written in; "2026" when absent
description = "..."           # optional
entry = "src/app.tvx"         # optional; default src/main.tvx, then src/lib.tvx

[dependencies]
mathx = "^1.2"                         # from the registry
shared = { path = "../shared" }        # from a directory
pinned = { version = "=1.4.2" }        # the same as a string; not together with `path`

[lint]                                 # what `telvax lint` does for each rule: allow, warn or deny
unused-variable = "deny"
unused-function = "allow"
unused-import = "warn"                # the newer rules are opt-in

[fmt]                                  # what `telvax fmt` does
max-width = 88                         # wrap long lines past column 88 (default 200)
quote = "double"                       # preserve, double or single (default preserve)
```

A version requirement is the one of Cargo: `1.2` and `^1.2` mean `>=1.2.0, <2.0.0`, `~1.2` means `>=1.2.0, <1.3.0`, `=1.2.3`
means that version only, and `>=1, <3` combines two. Every package name resolves to one version; when two packages need
different ranges of a third, `tvpm` picks the newest version that fits both, and fails if there is none. An `edition` that this `telvax` does not read is an error that says which ones it reads.

### `telvax.lock`

`tvpm lock` writes it; do not edit it. It has one `[[package]]` for the project and for each package it depends on, with
`name`, `version`, `source` (`registry` or `path+<dir>`; none for the project itself), `checksum` for a registry package and
`dependencies`, a list of names. Commit it: every machine then uses the same versions. It is out of date when `telvax.toml` has
a dependency or a requirement that it does not cover, and `install`, `check`, `run`, `serve` and `build` lock again then.
