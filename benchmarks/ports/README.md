# The ports against their Python

Telvax 1.0.0 is released when every repository of thentsation (but `eigrel`) runs in Telvax and each port is faster than
its Python (#251). This folder measures it, as #408 decided:

* the main workload of each repository, end to end as a user runs it (start, imports and loading included);
* a job: one discarded run, then the median of 5 (`timeit.py`); peak memory is reported, not required;
* a service: the time to its first answer, then `http_load` (`benchmarks/src/bin/http_load.rs`) with 8 keep-alive
  connections for 10 s after 3 s of warm-up (`service.py`), the same client for both sides;
* a remote API is replaced on both sides by the same local stand-in (`bndes_api.py` for the CKAN API of BNDES);
* faster: a lower median (5% or more) for a job; more requests per second (5% or more) and a lower p99 for a service.

```sh
cargo build --release -p telvax_cli -p telvax_pkg -p telvax_bench
python3 benchmarks/ports/ports.py                  # every port; or name some: ports.py sales-prediction-project
```

`ports.py` clones the repositories (`main` for Python, `feat/telvax` for Telvax) into `$PORTS_WORK`, makes a virtualenv
from each one's pinned requirements, and a registry of `learn`, `mlflow` and `aws` from their repositories until they
are published (#390).

## Results

2026-11-29, a 2-core arm64 machine (Oracle Ampere, 11 GB), Telvax `develop` at 9329901, Python 3.12.

| Workload | Python | Telvax | Faster |
|---|---|---|---|
| sales-prediction-project: train | 4.277 s | 0.607 s | yes |
| sales-prediction-project: predict (8 connections) | 96.6 req/s, p99 139 ms, first answer 1.98 s | 2071.7 req/s, p99 14.9 ms, first answer 0.44 s | yes |
| mlops-iris-classifier: train | 9.712 s | 0.084 s | yes |
| mlops-iris-classifier: classify (8 connections) | 106.3 req/s, p99 91.2 ms, first answer 5.02 s | 3218.7 req/s, p99 8.9 ms, first answer 0.07 s | yes |
| iris-analysis-ml: analysis | 2.197 s | 0.179 s | yes |
| iris-classification-bentoml: train | 1.920 s | 0.092 s | yes |
| iris-classification-bentoml: classify (8 connections) | 413.0 req/s, p99 110 ms, first answer 4.54 s | 5889.8 req/s, p99 4.2 ms, first answer 0.14 s | yes |

Measured again on 2026-12-24 on the same 2-core arm64 VM (isolated forest fit, 1,668 rows × 4 standardized features, 100 trees, seed 42, one discarded run + median of 5, no start or I/O): Telvax `std.ml.grow_forest` takes **0.046 s** and scikit-learn `RandomForestRegressor` takes **0.175 s** — Telvax is **3.8× faster**, not an even match (the earlier 0.206 s × 0.191 s measurement was 7.9% slower than scikit-learn and above the 5% tie rule of #408). The end-to-end time is where Telvax is ahead. Still to measure: sentiment-analysis-api,
tweet-sentiment-analysis, bndes-data-pipeline, gemini-chatbot-app, serverless-chatbot-aws and the ONNX ports.
