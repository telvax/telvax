"""The benchmarks of the thentsation ports against their Python (#408): what 1.0.0 is released on (#251).

    python benchmarks/ports/ports.py [port...]        (all of them when none is given)

For each port it checks out the repository (`main` for Python, `feat/telvax` for Telvax) into `$PORTS_WORK`
(default `/tmp/telvax-ports`), makes a virtualenv from its pinned requirements, installs the Telvax version with the
packages of a registry made from their repositories (until they are published, #390), and times each workload with
`timeit.py` (jobs: one discarded run, then the median of 5) or `service.py` (services: the first answer, then
`http_load` with 8 connections for 10 s after 3 s). The `telvax`, `tvpm` and `http_load` of `$PORTS_BIN` (default
`target/release`) are used: build them with `cargo build --release -p telvax_cli -p telvax_pkg -p telvax_bench`.

Prints one JSON line per measurement, and at the end a Markdown table of both sides.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BIN = Path(os.environ.get("PORTS_BIN", ROOT / "target" / "release")).resolve()
WORK = Path(os.environ.get("PORTS_WORK", "/tmp/telvax-ports"))
ORG = "https://github.com/thentsation"
PACKAGES = ["learn", "mlflow", "aws"]
PY = sys.executable

# Each port: its repository, the requirements of its Python, the Telvax packages it needs, and its workloads. A job is
# (name, python command, telvax command); a service is (name, python command, telvax service file, ready path,
# path, body). Commands run in the repository (Python) or in its telvax/ folder (Telvax). `{py}` is the virtualenv.
PORTS = {
    "sales-prediction-project": {
        "requirements": "config/requirements.lock",
        "env": {"PYTHONPATH": "src"},
        "jobs": [("train", "{py}/bin/python src/main.py", "tvpm run main")],
        "services": [
            ("predict", "{py}/bin/uvicorn api.main:app --host 127.0.0.1 --port {port}", "src/service.tvx",
             "/health", "/predict", '{"features": [1711000000.0, 0, 100, 3]}'),
        ],
    },
    "mlops-iris-classifier": {
        "requirements": "config/requirements.lock",
        "env": {"PYTHONPATH": "src"},
        "data": [(".dvc-storage/files/md5/42/24576f0267bf88902f87f0f6200967", "data/iris.csv")],
        "jobs": [("train", "{py}/bin/python src/main.py", "tvpm run main")],
        "services": [
            ("classify", "{py}/bin/bentoml serve src.serving.iris_service:IrisClassifierService --production "
             "--host 127.0.0.1 --port {port}", "src/service.tvx", "/readyz", "/classify",
             '{"input_series": [[5.1, 3.5, 1.4, 0.2]]}'),
        ],
    },
    "bndes-data-pipeline": {
        "requirements": "requirements.lock",
        "env": {"PYTHONPATH": "src", "LOCAL_OUTPUT_DIR": "{out}", "BNDES_API_URL": "http://127.0.0.1:{api}/api/3/action"},
        # The CKAN API of BNDES, answered by bndes_api.py from what the real API answered once (cached in PORTS_WORK).
        "standin": "bndes_api.py",
        "jobs": [
            ("year 2023 to Parquet", "{py}/bin/python {here}/bndes_python.py 2023", "tvpm run main --year 2023"),
        ],
        "services": [],
    },
    "iris-analysis-ml": {
        "requirements": "config/requirements.lock",
        "env": {"PYTHONPATH": "src"},
        "jobs": [("analysis", "{py}/bin/python src/main.py", "tvpm run main")],
        "services": [],
    },
    "iris-classification-bentoml": {
        "requirements": "config/requirements.lock",
        "env": {"PYTHONPATH": "src"},
        "jobs": [("train", "{py}/bin/python src/main.py", "tvpm run main")],
        "services": [
            ("classify", "{py}/bin/bentoml serve services.iris_service:IrisClassifierService --production "
             "--host 127.0.0.1 --port {port}", "src/service.tvx", "/readyz", "/classify",
             '{"input_series": [[5.2, 2.3, 5.0, 0.7]]}'),
        ],
    },
}


def run(cmd, cwd=None, env=None, check=True):
    return subprocess.run(cmd, cwd=cwd, env=env, check=check, capture_output=True, text=True)


def checkout(name, branch):
    path = WORK / f"{name}@{branch.replace('/', '-')}"
    if not path.exists():
        run(["git", "clone", "-q", "--branch", branch, f"{ORG}/{name}", str(path)])
    else:
        run(["git", "pull", "-q", "--ff-only"], cwd=path)
    return path


def registry():
    reg = WORK / "registry"
    if not reg.exists():
        for p in PACKAGES:
            src = WORK / f"pkg-{p}"
            if not src.exists():
                run(["git", "clone", "-q", "--depth", "1", f"https://github.com/telvax/{p}", str(src)])
            run([str(BIN / "tvpm"), "publish", "--registry", str(reg)], cwd=src)
    return reg


def venv(name, repo, requirements):
    path = WORK / f"venv-{name}"
    if not path.exists():
        run([PY, "-m", "venv", str(path)])
        run([str(path / "bin" / "pip"), "install", "-q", "-r", str(repo / requirements)])
    return path


def measure(args):
    out = run([PY, *args], check=False)
    line = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else json.dumps({"error": out.stderr[-500:]})
    print(line, flush=True)
    return json.loads(line)


def bench(name, spec, port_numbers):
    py_repo = checkout(name, "main")
    tvx_repo = checkout(name, "feat/telvax")
    for src, dst in spec.get("data", []):
        for repo in (py_repo, tvx_repo):
            (repo / dst).parent.mkdir(parents=True, exist_ok=True)
            (repo / dst).write_bytes((repo / src).read_bytes())
    py = venv(name, py_repo, spec["requirements"])
    standin = None
    fill = {"out": str(WORK / f"out-{name}"), "api": "18190"}
    if spec.get("standin"):
        standin = subprocess.Popen([PY, str(HERE / spec["standin"]), str(WORK / f"cache-{name}"), fill["api"]])
        # The first call of each URL goes to the real API and fills the cache; the warm-up run of timeit.py makes it.
    extra = {k: v.format(**fill) for k, v in spec.get("env", {}).items()}
    env = dict(os.environ, **extra, PATH=f"{BIN}:{os.environ['PATH']}", TVPM_REGISTRY=str(registry()),
               BENTOML_HOME=str(WORK / f"bentoml-{name}"))
    os.environ.update(env)
    tvx = tvx_repo / "telvax"
    run([str(BIN / "tvpm"), "install"], cwd=tvx)
    rows = []
    for job, py_cmd, tvx_cmd in spec["jobs"]:
        cmd = py_cmd.format(py=py, here=HERE).split()
        a = measure([str(HERE / "timeit.py"), f"{name} {job} python", str(py_repo), "--", *cmd])
        b = measure([str(HERE / "timeit.py"), f"{name} {job} telvax", str(tvx), "--", *tvx_cmd.split()])
        rows.append((f"{name}: {job}", f"{a['median_s']} s", f"{b['median_s']} s",
                     a["median_s"] and b["median_s"] and b["median_s"] < 0.95 * a["median_s"]))
    for svc, py_cmd, tvx_file, ready, path, body in spec["services"]:
        binary = WORK / f"{name}-{svc}-service"
        run([str(BIN / "tvpm"), "run", "main"], cwd=tvx, check=False)
        run([str(BIN / "tvpm"), "build", "--serve", tvx_file, "-o", str(binary)], cwd=tvx)
        load = [str(BIN / "http_load"), "--path", path, "--body", body, "--connections", "8", "--duration", "10",
                "--warmup", "3"]
        p1, p2 = next(port_numbers), next(port_numbers)
        a = measure([str(HERE / "service.py"), f"{name} {svc} python", str(py_repo), str(p1), ready, *load, "--",
                     *py_cmd.format(py=py, port=p1).split()])
        b = measure([str(HERE / "service.py"), f"{name} {svc} telvax", str(tvx), str(p2), ready, *load, "--",
                     str(binary), "--port", str(p2)])
        faster = b["rps"] > 1.05 * a["rps"] and b["p99_ms"] < a["p99_ms"] and b["not_2xx"] == 0
        rows.append((f"{name}: {svc} (8 connections)",
                     f"{a['rps']} req/s, p99 {a['p99_ms']} ms, first answer {a['first_answer_s']} s",
                     f"{b['rps']} req/s, p99 {b['p99_ms']} ms, first answer {b['first_answer_s']} s", faster))
    if standin:
        standin.terminate()
    return rows


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    names = sys.argv[1:] or list(PORTS)
    ports = iter(range(18200, 18400))
    rows = []
    for name in names:
        rows += bench(name, PORTS[name], ports)
    print("\n| Workload | Python | Telvax | Faster |\n|---|---|---|---|")
    for workload, a, b, faster in rows:
        print(f"| {workload} | {a} | {b} | {'yes' if faster else '**no**'} |")


if __name__ == "__main__":
    main()
