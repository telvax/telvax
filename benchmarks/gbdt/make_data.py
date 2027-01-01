"""Generate the deterministic fixture for the GBDT benchmark (RFC 0043).

Run with `python3 benchmarks/gbdt/make_data.py`; the checked-in `data.csv` is the result.
No network or downloads: the same LCG drives both the Telvax and the Python side through the CSV.
"""

import csv
import math
import os

N = 2000
SEED = 2026


def main():
    path = os.path.join(os.path.dirname(__file__), "data.csv")
    state = SEED
    rows = []
    for i in range(N):
        features = []
        for _ in range(8):
            state = (state * 1103515245 + 12345) % 2147483647
            features.append((state % 10000) / 10000.0)
        score = (features[0] - 0.5) * 3 + (features[1] > 0.6) * 1.5 \
            - (features[2] < 0.3) * 1.2 + math.sin(features[3] * 6.0)
        label = 1 if score > 0.9 else 0
        rows.append([i] + ["%.6f" % v for v in features] + [label])
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id"] + ["x%d" % j for j in range(8)] + ["y"])
        w.writerows(rows)
    print(path, len(rows), "rows")


if __name__ == "__main__":
    main()
