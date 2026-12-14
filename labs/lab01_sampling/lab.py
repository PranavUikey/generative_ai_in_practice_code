"""Lab 1: sampling. RECONSTRUCTED from the Chapter 1 description (the book
PDFs do not include this solution). Standard library only."""
import math
import random


def softmax(scores, temperature: float = 1.0) -> list:
    """Probabilities from scores. Divides by the temperature first and
    subtracts the largest score so huge scores do not overflow."""
    if temperature <= 0:
        raise ValueError("temperature must be greater than 0")
    scaled = [s / temperature for s in scores]
    top = max(scaled)
    exps = [math.exp(s - top) for s in scaled]
    total = sum(exps)
    return [e / total for e in exps]


def top_k_filter(probs, k: int) -> list:
    """Keep the k most likely tokens (ties go to the lower index),
    zero the rest and renormalise."""
    if k <= 0:
        raise ValueError("k must be at least 1")
    order = sorted(range(len(probs)), key=lambda i: (-probs[i], i))[:k]
    keep = set(order)
    kept = [p if i in keep else 0.0 for i, p in enumerate(probs)]
    total = sum(kept)
    return [p / total for p in kept]


def top_p_filter(probs, p: float) -> list:
    """Keep the smallest top group whose probabilities add up to at least p
    (always at least one token) and renormalise."""
    order = sorted(range(len(probs)), key=lambda i: (-probs[i], i))
    keep, running = set(), 0.0
    for i in order:
        keep.add(i)
        running += probs[i]
        if running >= p - 1e-12:
            break
    kept = [q if i in keep else 0.0 for i, q in enumerate(probs)]
    total = sum(kept)
    return [q / total for q in kept]


def sample(probs, rng) -> int:
    """Pick an index with the given probabilities, using rng.random()."""
    r = rng.random()
    running = 0.0
    last = 0
    for i, p in enumerate(probs):
        if p > 0:
            last = i
        running += p
        if r < running:
            return i
    return last


def generate(next_scores, prompt, n, temperature=1.0, k=None, p=None, seed=0):
    """Add n tokens one at a time.

    next_scores(tokens) -> list of scores, one per vocabulary token.
    For each token: temperature (softmax), then top-k, then top-p, then
    sample. Returns the prompt plus the n new token ids.
    """
    rng = random.Random(seed)
    tokens = list(prompt)
    for _ in range(n):
        probs = softmax(next_scores(tokens), temperature)
        if k is not None:
            probs = top_k_filter(probs, k)
        if p is not None:
            probs = top_p_filter(probs, p)
        tokens.append(sample(probs, rng))
    return tokens


if __name__ == "__main__":
    scores = [2.0, 1.0, 0.5, -1.0]  # Pune, Goa, Nashik, Paris
    for t in (0.5, 1.0, 2.0):
        print(t, [round(x * 100, 1) for x in softmax(scores, t)])
    probs = softmax(scores, 1.0)
    print("top-k 2:", [round(x * 100, 1) for x in top_k_filter(probs, 2)])
    print("top-p 0.9:", [round(x * 100, 1) for x in top_p_filter(probs, 0.9)])
    rng = random.Random(0)
    counts = [0] * 4
    for _ in range(5000):
        counts[sample(probs, rng)] += 1
    print("sampled:", [round(c / 50, 1) for c in counts])
