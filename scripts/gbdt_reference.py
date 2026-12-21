"""Reference numbers for `runtime/tests/gbdt.rs` (RFC 0043, #499).

Run with `python3 scripts/gbdt_reference.py`. The first block is a pure-Python port of the
`std.ml.GBDT` kernel: no dependencies, and the Telvax test compares six decimals against it.
When lightgbm 4.5 is installed the second block scores the same fixtures with matching
parameters and reports the largest absolute difference, so the parity claim is measured
rather than guessed.

The fixtures are the ones written in `runtime/tests/gbdt.rs`; keep the two in sync.
"""

import math

BINARY_X = [
    [0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0],
    [2.0, 0.0], [2.0, 1.0], [3.0, 0.0], [3.0, 1.0],
]
BINARY_Y = [0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0]
REG_X = [[float(v)] for v in range(6)]
REG_Y = [1.0, 3.0, 5.0, 7.0, 9.0, 11.0]
MULTI_X = [[float(v)] for v in range(9)]
MULTI_Y = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0]


def params(n, depth, stop=0.0):
    return {
        "n_estimators": n, "learning_rate": 0.1, "max_depth": depth,
        "min_child_weight": 0.0, "min_data_in_leaf": 1.0, "reg_lambda": 1.0,
        "max_bins": 16.0, "early_stopping_rounds": stop, "gamma": 0.0,
    }


class Generator:
    """The deterministic generator of `runtime/src/value.rs` (splitmix64 seed, xoroshiro state)."""

    MASK = (1 << 64) - 1

    def __init__(self, seed):
        x = seed & self.MASK
        state = []
        for _ in range(4):
            x = (x + 0x9E3779B97F4A7C15) & self.MASK
            z = x
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & self.MASK
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & self.MASK
            state.append(z ^ (z >> 31))
        self.state = state

    def next_u64(self):
        s = self.state
        result = (((s[1] * 5) & self.MASK) << 7 | ((s[1] * 5) & self.MASK) >> 57) & self.MASK
        result = (result * 9) & self.MASK
        t = (s[1] << 17) & self.MASK
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        v = s[3]
        s[3] = ((v << 45) | (v >> 19)) & self.MASK
        return result


def bin_edges(column, max_bins):
    values = sorted(set(v for v in column if math.isfinite(v)))
    if len(values) <= max_bins:
        return values
    return [values[(i + 1) * (len(values) - 1) // (max_bins + 1)] for i in range(max_bins)]


def bin_of(value, edges):
    if not math.isfinite(value):
        return None  # usize::MAX in Rust
    lo, hi = 0, len(edges)
    while lo < hi:
        mid = (lo + hi) // 2
        if edges[mid] < value:
            lo = mid + 1
        else:
            hi = mid
    return lo


def grow(rows, binned, g, h, p, depth, gain_out):
    n = len(rows)
    sg = sum(g[i] for i in rows)
    sh = sum(h[i] for i in rows)
    leaf = -sg / (sh + p["reg_lambda"])
    if (depth >= p["max_depth"] or n < 2 * p["min_data_in_leaf"]
            or sh < 2.0 * p["min_child_weight"]):
        return {"leaf": leaf}
    best = (0.0, 0, 0)
    for feature in range(len(binned[0])):
        hist = [[0.0, 0.0, 0] for _ in range(int(p["max_bins"]) + 1)]
        for i in rows:
            b = binned[i][feature]
            slot = int(p["max_bins"]) if b is None else min(b, int(p["max_bins"]) - 1)
            hist[slot][0] += g[i]
            hist[slot][1] += h[i]
            hist[slot][2] += 1
        lg = lh = 0.0
        ln = 0
        for cut in range(int(p["max_bins"])):
            x = hist[cut]
            lg += x[0]
            lh += x[1]
            ln += x[2]
            rg = sg - lg - hist[int(p["max_bins"])][0]
            rh = sh - lh - hist[int(p["max_bins"])][1]
            rn = n - ln - hist[int(p["max_bins"])][2]
            if ln < p["min_data_in_leaf"] or rn < p["min_data_in_leaf"]:
                continue
            if lh < p["min_child_weight"] or rh < p["min_child_weight"]:
                continue
            gain = (0.5 * (lg * lg / (lh + p["reg_lambda"])
                           + rg * rg / (rh + p["reg_lambda"])
                           - sg * sg / (sh + p["reg_lambda"])) - p["gamma"])
            if gain > best[0]:
                best = (gain, feature, cut)
    if best[0] <= 0.0:
        return {"leaf": leaf}
    gain, feature, cut = best
    gain_out[feature] += gain
    left = [i for i in rows if binned[i][feature] is None or binned[i][feature] <= cut]
    right = [i for i in rows if binned[i][feature] is not None and binned[i][feature] > cut]
    return {"feature": feature, "cut": cut, "gain": gain,
            "left": grow(left, binned, g, h, p, depth + 1, gain_out),
            "right": grow(right, binned, g, h, p, depth + 1, gain_out)}


def tree_predict(tree, row):
    while "leaf" not in tree:
        b = row[tree["feature"]]
        tree = tree["left"] if b is None or b <= tree["cut"] else tree["right"]
    return tree["leaf"]


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def log_loss_binary(y, probs):
    n = max(len(y), 1)
    total = 0.0
    for a, b in zip(y, probs):
        q = min(max(b, 1e-12), 1.0 - 1e-12)
        total -= a * math.log(q) + (1.0 - a) * math.log(1.0 - q)
    return total / n


def rmse(y, preds):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(y, preds)) / max(len(y), 1))


def multiclass_loss(y, scores):
    n, c = max(len(y), 1), max(len(scores), 1)
    total = 0.0
    for i, label in enumerate(y):
        m = max(scores[k][i] for k in range(c))
        exps = [math.exp(scores[k][i] - m) for k in range(c)]
        total -= math.log(max(exps[int(label) % c] / sum(exps), 1e-12))
    return total / n


def fit(x, y, objective, p, seed, validation=None, early_stopping=0):
    rows, cols = len(x), len(x[0])
    if objective not in ("binary", "multiclass", "regression"):
        raise ValueError("unknown objective")
    if not rows or not cols or len(y) != rows:
        raise ValueError("x and y must have the same, non-zero number of rows")
    order = list(range(cols))
    rng = Generator(seed)
    for i in range(len(order) - 1, 0, -1):
        j = rng.next_u64() % (i + 1)
        order[i], order[j] = order[j], order[i]
    shuffled = [[r[j] for r in x] for j in order]
    bins = [bin_edges(c, p["max_bins"]) for c in shuffled]
    binned = [[bin_of(shuffled[j][i], bins[j]) for j in range(cols)] for i in range(rows)]

    seen = []
    for v in y:
        if v not in seen:
            seen.append(v)
    seen.sort()
    y_idx = [seen.index(v) for v in y]
    classes = ([] if objective == "regression" else
               ["0", "1"] if objective == "binary" else [str(v) for v in seen])
    n_classes = 1 if objective != "multiclass" else max(len(classes), 2)

    if objective == "regression":
        mean = sum(y) / rows
        f = [[mean] * rows]
    elif objective == "binary":
        pos = sum(1.0 for v in y if v > 0.5) / rows
        prior = min(max(pos, 1e-6), 1.0 - 1e-6)
        f = [[math.log(prior / (1.0 - prior))] * rows]
    else:
        f = [[math.log(max(sum(1.0 for k in y_idx if k == c) / rows, 1e-6))] * rows
             for c in range(n_classes)]

    vb = vy = None
    if validation is not None:
        vx, vy = validation
        vb = [[bin_of(vx[i][order[j]], bins[j]) for j in range(cols)] for i in range(len(vx))]

    base0 = [c[0] for c in f]
    trees = []
    importances = [0.0] * cols
    best_iteration, best_loss, stale = p["n_estimators"], math.inf, 0
    for _ in range(int(p["n_estimators"])):
        round_trees = []
        if objective == "multiclass":
            for c in range(n_classes):
                g, h = [], []
                for i in range(rows):
                    exps = [math.exp(f[k][i]) for k in range(n_classes)]
                    s = sum(exps)
                    q = exps[c] / s
                    g.append(q - (1.0 if y_idx[i] == c else 0.0))
                    h.append(max(q * (1.0 - q), 1e-6))
                gain = [0.0] * cols
                tree = grow(list(range(rows)), binned, g, h, p, 0, gain)
                for j, value in enumerate(gain):
                    importances[order[j]] += value
                for i in range(rows):
                    f[c][i] += p["learning_rate"] * tree_predict(tree, binned[i])
                round_trees.append(tree)
        else:
            if objective == "binary":
                g = [sigmoid(f[0][i]) - y[i] for i in range(rows)]
                h = [max(sigmoid(f[0][i]) * (1.0 - sigmoid(f[0][i])), 1e-6) for i in range(rows)]
            else:
                g = [f[0][i] - y[i] for i in range(rows)]
                h = [1.0] * rows
            gain = [0.0] * cols
            tree = grow(list(range(rows)), binned, g, h, p, 0, gain)
            for j, value in enumerate(gain):
                importances[order[j]] += value
            for i in range(rows):
                f[0][i] += p["learning_rate"] * tree_predict(tree, binned[i])
            round_trees.append(tree)
        trees.append(round_trees)
        if vb is not None:
            scores = predict(trees, vb, n_classes, base0, p["learning_rate"])
            loss = (rmse(vy, scores[0]) if objective == "regression" else
                    log_loss_binary(vy, [sigmoid(v) for v in scores[0]]) if objective == "binary" else
                    multiclass_loss(vy, scores))
            if loss < best_loss - 1e-12:
                best_loss, best_iteration, stale = loss, len(trees), 0
            else:
                stale += 1
                if early_stopping > 0 and stale >= early_stopping:
                    break
    trees = trees[:best_iteration]
    total = sum(importances)
    if total > 0.0:
        importances = [v / total for v in importances]
    return {"trees": trees, "bins": bins, "order": order, "base": base0, "features": ["f%d" % j for j in range(cols)],
            "classes": classes, "best_iteration": best_iteration, "importances": importances,
            "objective": objective, "learning_rate": p["learning_rate"]}


def predict(trees, binned, n_classes, base=None, p_lr=0.1):
    scores = [[0.0] * len(binned) for _ in range(n_classes)]
    if base:
        for c in range(min(len(base), n_classes)):
            scores[c] = [base[c]] * len(binned)
    for i, row in enumerate(binned):
        for t, round_trees in enumerate(trees):
            for c, tree in enumerate(round_trees):
                if c < n_classes:
                    scores[c][i] += p_lr * tree_predict(tree, row)
    return scores


def model_predict(model, x):
    cols = len(x[0])
    order = model["order"]
    binned = [[bin_of(x[i][order[j]], model["bins"][j]) for j in range(cols)] for i in range(len(x))]
    n_classes = len(model["trees"][0]) if model["trees"] else 1
    return predict(model["trees"][:model["best_iteration"]], binned, n_classes, model["base"], model["learning_rate"])


def six(values):
    return ",".join("%.6f" % v for v in values)


def run():
    out = {}
    m = fit(BINARY_X, BINARY_Y, "binary", params(10, 2), 42)
    p = [sigmoid(v) for v in model_predict(m, BINARY_X)[0]]
    out["binary_proba"] = p
    out["binary_importances"] = m["importances"]
    out["binary_loss"] = log_loss_binary(BINARY_Y, p)
    order = sorted(range(len(p)), key=lambda i: p[i])
    ranks = [0] * len(p)
    for rank, i in enumerate(order):
        ranks[i] = rank
    pos = [ranks[i] for i, v in enumerate(BINARY_Y) if v > 0.5]
    neg = [ranks[i] for i, v in enumerate(BINARY_Y) if v <= 0.5]
    auc = (sum(pos) - len(pos) * (len(pos) - 1) / 2) / (len(pos) * len(neg))
    out["binary_auc"] = auc
    print("binary", six(p), six(m["importances"]), m["best_iteration"], len(m["trees"]),
          "%.6f" % out["binary_loss"])

    m = fit(REG_X, REG_Y, "regression", params(5, 1), 7)
    pred = model_predict(m, REG_X)[0]
    out["regression"] = pred
    print("regression", six(pred), "%.6f" % rmse(REG_Y, pred))

    m = fit(MULTI_X, MULTI_Y, "multiclass", params(3, 1), 11)
    scores = model_predict(m, MULTI_X)
    probs = []
    for i in range(len(MULTI_X)):
        exps = [math.exp(scores[c][i] - max(scores[k][i] for k in range(len(scores))))
                for c in range(len(scores))]
        probs.extend(v / sum(exps) for v in exps)
    labels = [max(range(len(scores)), key=lambda c: scores[c][i]) for i in range(len(MULTI_X))]
    out["multiclass_proba"] = probs
    out["multiclass_labels"] = labels
    print("multiclass", six(probs), six([float(v) for v in labels]))

    m = fit(BINARY_X, BINARY_Y, "binary", params(50, 2, 2), 42,
            validation=(BINARY_X, BINARY_Y), early_stopping=2)
    out["early"] = (m["best_iteration"], len(m["trees"]))
    print("early", m["best_iteration"], len(m["trees"]))
    return out


def lightgbm_parity(ref):
    try:
        import lightgbm as lgb
    except ImportError:
        print("lightgbm: not installed (pip install lightgbm==4.5.0); parity not measured")
        return
    import numpy as np

    def train(x, y, objective, p, seed, num_class=None):
        # The native API avoids the sklearn-version coupling of LGBMClassifier.
        kw = dict(objective=objective, learning_rate=p["learning_rate"],
                  max_depth=int(p["max_depth"]),
                  min_sum_hessian_in_leaf=p["min_child_weight"],
                  min_data_in_leaf=int(p["min_data_in_leaf"]),
                  lambda_l2=p["reg_lambda"], max_bin=int(p["max_bins"]),
                  seed=seed, deterministic=True, force_col_wise=True,
                  num_threads=1, verbosity=-1)
        if num_class:
            kw["num_class"] = num_class
        data = lgb.Dataset(np.array(x, dtype=np.float32), label=np.array(y, dtype=np.float32))
        return lgb.train(kw, data, num_boost_round=int(p["n_estimators"]))

    b = train(BINARY_X, BINARY_Y, "binary", params(10, 2), 42)
    bp = b.predict(np.array(BINARY_X, dtype=np.float32))
    r = train(REG_X, REG_Y, "regression", params(5, 1), 7)
    rp = r.predict(np.array(REG_X, dtype=np.float32))
    m = train(MULTI_X, MULTI_Y, "multiclass", params(3, 1), 11, num_class=3)
    mp = m.predict(np.array(MULTI_X, dtype=np.float32)).reshape(-1)
    diffs = [
        max(abs(a - c) for a, c in zip(bp, ref["binary_proba"])),
        max(abs(a - c) for a, c in zip(rp, ref["regression"])),
        max(abs(a - c) for a, c in zip(mp, ref["multiclass_proba"])),
    ]
    print("lightgbm binary", six(list(bp)))
    print("lightgbm regression", six(list(rp)))
    print("lightgbm multiclass", six(list(mp)))
    print("max abs difference vs the Telvax reference:", ", ".join("%.6f" % d for d in diffs))
    print("match to three decimals:", all(d < 5e-4 for d in diffs))


if __name__ == "__main__":
    reference = run()
    lightgbm_parity(reference)
