"""Lab 2: the parts of a transformer. RECONSTRUCTED from the Chapter 2
description (the book PDFs do not include this solution). NumPy only."""
import numpy as np


def init_block(d, heads, seed=0):
    """Given in the book: random parameters for one block."""
    rng = np.random.default_rng(seed)

    def w(*shape):
        return rng.normal(0, 0.1, size=shape)

    return {
        "heads": heads,
        "wq": w(d, d), "wk": w(d, d), "wv": w(d, d), "wo": w(d, d),
        "w1": w(d, 4 * d), "b1": np.zeros(4 * d),
        "w2": w(4 * d, d), "b2": np.zeros(d),
    }


def positional_encoding(n, d):
    """Sinusoidal encoding of shape (n, d) (section 2.4)."""
    pe = np.zeros((n, d))
    pos = np.arange(n)[:, None]
    i = np.arange(0, d, 2)[None, :]
    angle = pos / np.power(10000.0, i / d)
    pe[:, 0::2] = np.sin(angle)
    pe[:, 1::2] = np.cos(angle[:, : d // 2])
    return pe


def layer_norm(x, eps=1e-5):
    """Each row to mean 0 and variance 1 (eps inside the square root)."""
    x = np.asarray(x, dtype=float)
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)


def split_heads(x, heads):
    """(n, d) -> (heads, n, d // heads)."""
    n, d = x.shape
    return x.reshape(n, heads, d // heads).transpose(1, 0, 2)


def merge_heads(x):
    """Exact inverse of split_heads: (heads, n, dh) -> (n, heads * dh)."""
    h, n, dh = x.shape
    return x.transpose(1, 0, 2).reshape(n, h * dh)


def softmax_rows(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def multi_head_attention(x, params, causal=True):
    """Project to q, k, v; split heads; score with the sqrt(d/h) scaling;
    apply the causal mask if asked; softmax; mix; merge; project out."""
    h = params["heads"]
    q = split_heads(x @ params["wq"], h)
    k = split_heads(x @ params["wk"], h)
    v = split_heads(x @ params["wv"], h)
    dh = q.shape[-1]
    scores = q @ k.transpose(0, 2, 1) / np.sqrt(dh)
    if causal:
        n = x.shape[0]
        mask = np.triu(np.ones((n, n), dtype=bool), k=1)
        scores = np.where(mask, -np.inf, scores)
    weights = softmax_rows(scores)
    return merge_heads(weights @ v) @ params["wo"]


def feed_forward(x, params):
    """Two linear layers with a ReLU between them."""
    hidden = np.maximum(0, x @ params["w1"] + params["b1"])
    return hidden @ params["w2"] + params["b2"]


def transformer_block(x, params, causal=True):
    """Pre-norm block (section 2.7)."""
    x = x + multi_head_attention(layer_norm(x), params, causal)
    x = x + feed_forward(layer_norm(x), params)
    return x


def count_params(d, layers, vocab, context):
    """Estimate from section 2.10: 12 d^2 per layer plus embeddings."""
    return vocab * d + context * d + layers * 12 * d * d


if __name__ == "__main__":
    print(count_params(768, 12, 50257, 1024))
    print(np.round(layer_norm([[1, 2, 3, 10]], eps=0), 3))
    print(positional_encoding(4, 4).round(3))
    params = init_block(8, 2)
    x = np.random.default_rng(1).normal(size=(5, 8))
    print(transformer_block(x, params).shape)
