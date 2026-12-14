"""Lab 3: subwords and word vectors. RECONSTRUCTED from the Chapter 3
description (the book PDFs do not include this solution). NumPy only."""
from collections import Counter

import numpy as np

END = "</w>"


def _merge(word, pair):
    """Given in the book: merge every adjacent occurrence of pair in word."""
    out, i = [], 0
    while i < len(word):
        if i < len(word) - 1 and (word[i], word[i + 1]) == pair:
            out.append(word[i] + word[i + 1])
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


def _regroup(words, pair):
    """Given in the book: apply one merge to every word in the corpus."""
    new = Counter()
    for word, count in words.items():
        new[_merge(word, pair)] += count
    return new


def bpe_train(corpus: dict, num_merges: int) -> list:
    """Learn merges. corpus maps word -> count. Words start as characters
    plus </w>; repeatedly merge the most frequent pair (weighted by word
    counts; ties go to the alphabetically smallest pair)."""
    words = Counter({tuple(w) + (END,): c for w, c in corpus.items()})
    merges = []
    for _ in range(num_merges):
        pairs = Counter()
        for word, count in words.items():
            for a, b in zip(word, word[1:]):
                pairs[(a, b)] += count
        if not pairs:
            break
        best = min(pairs, key=lambda p: (-pairs[p], p))
        merges.append(best)
        words = _regroup(words, best)
    return merges


def bpe_encode(word: str, merges: list) -> list:
    """Split one word by applying the merges in order."""
    pieces = tuple(word) + (END,)
    for pair in merges:
        pieces = _merge(pieces, pair)
    return list(pieces)


def cooccurrence(sentences, window: int = 2):
    """Return (vocab, matrix): a sorted vocabulary and counts of words
    within `window` places on either side."""
    tokens = [s.lower().split() for s in sentences]
    vocab = sorted({w for t in tokens for w in t})
    index = {w: i for i, w in enumerate(vocab)}
    m = np.zeros((len(vocab), len(vocab)))
    for t in tokens:
        for i, w in enumerate(t):
            lo, hi = max(0, i - window), min(len(t), i + window + 1)
            for j in range(lo, hi):
                if j != i:
                    m[index[w], index[t[j]]] += 1
    return vocab, m


def ppmi(matrix):
    """Positive pointwise mutual information; undefined or negative
    values become 0."""
    m = np.asarray(matrix, dtype=float)
    total = m.sum()
    rows = m.sum(axis=1, keepdims=True)
    cols = m.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log(m * total / (rows * cols))
    pmi[~np.isfinite(pmi)] = 0.0
    return np.maximum(pmi, 0.0)


def svd_embeddings(matrix, dim: int):
    """The first `dim` columns of U, each scaled by the square root of
    its singular value."""
    u, s, _ = np.linalg.svd(np.asarray(matrix, dtype=float))
    dim = min(dim, len(s))
    return u[:, :dim] * np.sqrt(s[:dim])


def cosine(a, b) -> float:
    """Cosine similarity, 0 if either vector is all zeros."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(a @ b / (na * nb))


if __name__ == "__main__":
    corpus = {"low": 5, "lower": 2, "newest": 6, "widest": 3}
    merges = bpe_train(corpus, 5)
    print(merges)
    print(bpe_encode("lowest", merges), bpe_encode("widest", merges))
