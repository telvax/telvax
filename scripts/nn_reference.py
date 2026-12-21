"""Reference numbers for runtime/tests/nn.rs.

Run with `python3 scripts/nn_reference.py`. The implementation here is plain Python so the
numbers can be regenerated without installing anything; each block shows the equivalent
PyTorch calls with `torch.manual_seed(0)` and the same tensors. The Telvax test checks six
decimals against these values.
"""

BCE_CLAMP = 1e-7


def sigmoid(x):
    import math

    return 1.0 / (1.0 + math.exp(-x))


def softmax(row):
    import math

    m = max(row)
    e = [math.exp(x - m) for x in row]
    s = sum(e)
    return [x / s for x in e]


def grads():
    # torch: x, y, w, b = tensors([[1,2],[3,4]], [[1],[2]], [[0.5],[-0.5]], [[0.25]])
    #        w.requires_grad_(True); b.requires_grad_(True)
    #        loss = F.mse_loss(x @ w + b, y); loss.backward()
    x = [[1.0, 2.0], [3.0, 4.0]]
    y = [1.0, 2.0]
    w = [0.5, -0.5]
    b = 0.25
    pred = [x[i][0] * w[0] + x[i][1] * w[1] + b for i in range(2)]
    loss = sum((pred[i] - y[i]) ** 2 for i in range(2)) / 2
    gw = [
        sum(x[i][j] * 2 * (pred[i] - y[i]) / 2 for i in range(2)) for j in range(2)
    ]
    gb = sum(2 * (pred[i] - y[i]) / 2 for i in range(2))
    return loss, gw, gb


def softmax_grad():
    # torch: logits = tensor([[1,2,3],[1,1,1]], requires_grad=True)
    #        loss = F.cross_entropy(logits, tensor([0, 2])); loss.backward()
    logits = [[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]]
    labels = [0, 2]
    loss = 0.0
    for i, row in enumerate(logits):
        loss -= math.log(softmax(row)[labels[i]])
    loss /= len(logits)
    d = []
    for i, row in enumerate(logits):
        p = softmax(row)
        d.extend((p[j] - (1.0 if j == labels[i] else 0.0)) / len(logits) for j in range(3))
    return loss, d


def train(lr, steps, adam=False, b1=0.9, b2=0.999, eps=1e-8):
    # torch: w = tensor([[0.1],[-0.2]], requires_grad=True); b = tensor([0.], requires_grad=True)
    #        opt = torch.optim.SGD([w, b], lr=lr)  # or Adam([w, b], lr=lr, betas=(b1,b2), eps=eps)
    #        for _ in range(steps):
    #            opt.zero_grad(); loss = F.binary_cross_entropy(torch.sigmoid(x @ w + b), y)
    #            loss.backward(); opt.step()
    x = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    y = [0.0, 0.0, 0.0, 1.0]
    w = [0.1, -0.2]
    b = 0.0
    m = [0.0, 0.0, 0.0]
    v = [0.0, 0.0, 0.0]
    loss = 0.0
    for step in range(1, steps + 1):
        pred = [sigmoid(x[i][0] * w[0] + x[i][1] * w[1] + b) for i in range(4)]
        loss = 0.0
        dp = []
        for i in range(4):
            p = min(max(pred[i], BCE_CLAMP), 1 - BCE_CLAMP)
            loss -= (y[i] * math.log(p) + (1 - y[i]) * math.log(1 - p)) / 4
            # The tape differentiates BCE with respect to the probability, then sigmoid
            # multiplies by p * (1 - p): together dL/dlogit = (p - y) / n.
            dp.append((p - y[i]) / (p * (1 - p)) / 4 * pred[i] * (1 - pred[i]))
        gw = [sum(x[i][j] * dp[i] for i in range(4)) for j in range(2)]
        gb = sum(dp)
        params = [w[0], w[1], b]
        grads = [gw[0], gw[1], gb]
        for i, (p, g) in enumerate(zip(params, grads)):
            if adam:
                m[i] = b1 * m[i] + (1 - b1) * g
                v[i] = b2 * v[i] + (1 - b2) * g * g
                mhat = m[i] / (1 - b1**step)
                vhat = v[i] / (1 - b2**step)
                p -= lr * mhat / (math.sqrt(vhat) + eps)
            else:
                p -= lr * g
            if i < 2:
                w[i] = p
            else:
                b = p
    return loss, w, b


if __name__ == "__main__":
    import math

    loss, gw, gb = grads()
    print("grads", loss, gw, gb)
    loss, d = softmax_grad()
    print("softmax", loss, d)
    print("sgd", train(0.5, 100))
    print("adam", train(0.1, 100, adam=True))
