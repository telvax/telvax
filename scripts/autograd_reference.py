"""PyTorch reference numbers for the RFC 0051 CPU tiny-model fixtures.

Run with the project's Python environment (PyTorch). Prints the exact initial weights
and six-decimal gradients / 5-step AdamW parameters used by the Telvax tests.
"""

import torch

torch.manual_seed(42)

# Tiny MLP [8 -> 12 -> 4], matching the fixture in the Telvax tests.
X = torch.tensor(
    [
        [0.1, 0.2, -0.3, 0.4, -0.5, 0.6, 0.7, -0.8],
        [-0.2, 0.3, 0.4, -0.1, 0.5, -0.6, 0.2, 0.3],
        [0.4, -0.1, 0.2, 0.3, -0.2, 0.1, -0.3, 0.5],
    ],
    dtype=torch.float32,
)
W1 = (torch.randn(8, 12, dtype=torch.float32) * (8 ** -0.5)).round(decimals=6).requires_grad_(True)
B1 = torch.zeros(12, dtype=torch.float32, requires_grad=True)
W2 = (torch.randn(12, 4, dtype=torch.float32) * (12 ** -0.5)).round(decimals=6).requires_grad_(True)
B2 = torch.zeros(4, dtype=torch.float32, requires_grad=True)
Y = torch.tensor([1, -100, 2], dtype=torch.float32)


def mlp_loss(w1, b1, w2, b2):
    h = torch.relu(X @ w1 + b1)
    logits = h @ w2 + b2
    return torch.nn.functional.cross_entropy(logits, Y.long(), ignore_index=-100)


def six(t):
    return ",".join(f"{v:.6f}" for v in t.detach().flatten().tolist())


def main():
    print("W1_ROWS")
    for row in W1.detach().tolist():
        print("[" + ", ".join(f"{v:.6f}" for v in row) + "]")
    print("W2_ROWS")
    for row in W2.detach().tolist():
        print("[" + ", ".join(f"{v:.6f}" for v in row) + "]")

    loss = mlp_loss(W1, B1, W2, B2)
    loss.backward()
    print("LOSS", f"{loss.item():.6f}")
    for name, p in [("w1", W1), ("b1", B1), ("w2", W2), ("b2", B2)]:
        print("GRAD", name, six(p.grad))

    opt = torch.optim.AdamW(
        [
            {"params": [W1, W2], "weight_decay": 0.01},
            {"params": [B1, B2], "weight_decay": 0.0},
        ],
        lr=0.05,
        betas=(0.9, 0.95),
        eps=1e-8,
    )
    for t in range(5):
        opt.zero_grad()
        l = mlp_loss(W1, B1, W2, B2)
        l.backward()
        opt.step()
    print("ADAMW_LOSS", f"{mlp_loss(W1, B1, W2, B2).item():.6f}")
    print("ADAMW_W1", six(W1))
    print("ADAMW_W2", six(W2))
    print("ADAMW_B2", six(B2))


if __name__ == "__main__":
    main()
