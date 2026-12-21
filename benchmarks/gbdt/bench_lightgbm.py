"""Python LightGBM side of the GBDT benchmark (RFC 0043).

Run with `python3 benchmarks/gbdt/bench_lightgbm.py` (needs lightgbm==4.5.0). It reads the
same checked-in `data.csv` and uses the same parameters as `train.tvx`; one fit is discarded
as a warm-up and the median of five is reported, as in benchmarks/fruit-classification.
"""

import csv
import os
import statistics
import time

import lightgbm as lgb
import numpy as np

FEATURES = ["x%d" % j for j in range(8)]
PARAMS = dict(objective="binary", learning_rate=0.1, max_depth=4,
              min_sum_hessian_in_leaf=1.0, min_data_in_leaf=5,
              lambda_l2=1.0, max_bin=64, seed=42, deterministic=True,
              force_col_wise=True, num_threads=1, verbosity=-1)
ROUNDS = 100


def load():
    path = os.path.join(os.path.dirname(__file__), "data.csv")
    with open(path) as f:
        rows = list(csv.DictReader(f))
    x = np.array([[float(r[k]) for k in FEATURES] for r in rows], dtype=np.float32)
    y = np.array([int(r["y"]) for r in rows], dtype=np.float32)
    return x, y


def run():
    x, y = load()
    train, predict = [], []
    for i in range(6):
        t0 = time.perf_counter()
        model = lgb.train(PARAMS, lgb.Dataset(x, label=y), num_boost_round=ROUNDS)
        t1 = time.perf_counter()
        p = model.predict(x)
        t2 = time.perf_counter()
        if i:
            train.append(t1 - t0)
            predict.append(t2 - t1)
    eps = 1e-12
    ll = -np.mean(y * np.log(np.clip(p, eps, 1)) + (1 - y) * np.log(np.clip(1 - p, eps, 1)))
    order = np.argsort(p)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(p))
    pos = ranks[y == 1]
    neg = ranks[y == 0]
    auc = (pos.sum() - len(pos) * (len(pos) - 1) / 2) / (len(pos) * len(neg))
    print("lightgbm train %.6fs predict %.6fs log_loss %.6f auc %.6f trees %d" % (
        statistics.median(train), statistics.median(predict), ll, auc, model.current_iteration()))


if __name__ == "__main__":
    run()
