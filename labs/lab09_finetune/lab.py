"""Lab 9: fine-tuning data checks and a LoRA layer in NumPy."""

import hashlib
import re

import numpy as np

ROLES = {"system", "user", "assistant"}

def norm(text: str) -> str:
    """Given: lower-case and collapse spaces, to compare messages."""
    return re.sub(r"\s+", " ", text.lower()).strip()

def user_text(row: dict) -> str:
    """Given: the normalised text of the first user message."""
    for m in row.get("messages", []):
        if m.get("role") == "user":
            return norm(m.get("content", ""))
    return ""

def validate_examples(rows: list):
    good, errors = [], []
    for i, row in enumerate(rows):
        msgs = row.get("messages")
        roles = (
            [m.get("role") for m in msgs] if isinstance(msgs, list) else
[]
        )
        if not msgs or not isinstance(msgs, list):
            errors.append((i, "no messages"))
        elif any(r not in ROLES for r in roles):
            errors.append((i, "bad role"))
        elif any(
            not isinstance(m.get("content"), str)
            or not m["content"].strip()
            for m in msgs
        ):
            errors.append((i, "empty content"))
        elif "user" not in roles:
            errors.append((i, "no user"))
        elif roles[-1] != "assistant":
            errors.append((i, "no reply"))
        else:
            good.append(row)
    return good, errors

def split_no_leak(rows: list, val_percent: int = 20):
    train, val = [], []
    for row in rows:
        h = int(hashlib.md5(user_text(row).encode()).hexdigest(), 16)
        (val if h % 100 < val_percent else train).append(row)
    return train, val

class LoRALinear:
    """y = x W^T + (alpha / r) * x A^T B^T, with W frozen."""

    def __init__(self, W, r: int, alpha: float, seed: int = 0):
        self.W = np.array(W, dtype=float)
        d_out, d_in = self.W.shape
        rng = np.random.default_rng(seed)
        self.A = rng.normal(0, 0.1, (r, d_in))
        self.B = np.zeros((d_out, r))
        self.scale = alpha / r

    def trainable_count(self) -> int:
        """Given: numbers in A and B (W is frozen)."""
        return self.A.size + self.B.size

    def forward(self, x):
        x = np.asarray(x, dtype=float)
        return x @ self.W.T + self.scale * (x @ self.A.T) @ self.B.T

    def merged_weight(self):
        return self.W + self.scale * (self.B @ self.A)

def train(layer: LoRALinear, X, Y, steps: int = 200, lr: float = 0.05):
    """Given: gradient descent on A and B only. Returns the loss list."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    losses = []
    for _ in range(steps):
        err = layer.forward(X) - Y
        losses.append(float(np.mean(err**2)))
        G = 2 * err / err.size
        H = X @ layer.A.T
        dB = layer.scale * G.T @ H
        dA = layer.scale * (G @ layer.B).T @ X
        layer.B -= lr * dB
        layer.A -= lr * dA
    return losses

def make_task(d_in=12, d_out=10, rank=2, n=64, seed=1):
    """Given: data whose true change to W has a small rank."""
    rng = np.random.default_rng(seed)

    W = rng.normal(size=(d_out, d_in))
    delta = rng.normal(size=(d_out, rank)) @ rng.normal(size=(rank,
d_in))
    X = rng.normal(size=(n, d_in))
    return W, X, X @ (W + 0.3 * delta).T

if __name__ == "__main__":
    W, X, Y = make_task()
    layer = LoRALinear(W, r=2, alpha=4)
    losses = train(layer, X, Y)
    print(round(losses[0], 3), "->", round(losses[-1], 3))
    print(
        "trainable",
        layer.trainable_count(),
        "of",
        W.size + layer.trainable_count(),
    )
    print(np.allclose(layer.forward(X), X @ layer.merged_weight().T))
    rows = [{"messages": [{"role": "user", "content": "Hi"}]}]
    print(validate_examples(rows)[1])
