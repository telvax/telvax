"""Starts a service, times its first answer, then loads it with http_load (#408).

    python service.py <label> <cwd> <port> <ready_path> <http_load> <load args...> -- <command...>

Prints one JSON line: label, seconds to the first 2xx answer of <ready_path>, and the result of http_load.
"""
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

label, cwd, port, ready, load = sys.argv[1:6]
rest = sys.argv[6:]
cut = rest.index("--")
load_args, cmd = rest[:cut], rest[cut + 1:]
env = dict(os.environ, MLFLOW_DISABLE_AGENT_HINT="1", PORT=port)
start = time.perf_counter()
p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
first = None
try:
    while time.perf_counter() - start < 60:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{ready}", timeout=1) as r:
                if 200 <= r.status < 300:
                    first = time.perf_counter() - start
                    break
        except Exception:
            time.sleep(0.02)
    if first is None:
        print(json.dumps({"label": label, "error": "no answer in 60 s"}))
        sys.exit(1)
    out = subprocess.run([load, "--port", port, *load_args], capture_output=True, text=True, check=True).stdout
    result = json.loads(out)
    print(json.dumps({"label": label, "first_answer_s": round(first, 3), **result}))
finally:
    os.killpg(p.pid, signal.SIGTERM)
    p.wait()
