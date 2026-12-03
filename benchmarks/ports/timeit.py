"""Times a command as #408 says: one discarded run, then the median of 5, with the peak memory of the slowest child.

    python timeit.py <label> <cwd> -- <command...>

Prints one JSON line: label, median and every run in seconds, peak RSS in MB, and the exit status of the last run.
"""
import json
import os
import resource
import statistics
import subprocess
import sys
import time

label, cwd = sys.argv[1], sys.argv[2]
cmd = sys.argv[sys.argv.index("--") + 1:]
runs, peak, status = [], 0.0, 0
env = dict(os.environ, MLFLOW_DISABLE_AGENT_HINT="1")
for i in range(6):
    start = time.perf_counter()
    p = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    took = time.perf_counter() - start
    status = p.returncode
    if status != 0:
        sys.stderr.write(p.stderr.decode()[-2000:])
        break
    if i > 0:
        runs.append(took)
    peak = max(peak, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024)
print(json.dumps({"label": label, "median_s": round(statistics.median(runs), 3) if runs else None,
                  "runs_s": [round(r, 3) for r in runs], "peak_mb": round(peak, 1), "status": status}))
