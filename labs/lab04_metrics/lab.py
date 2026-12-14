"""Lab 4: scoring text tasks. RECONSTRUCTED from the Chapter 4 description
(the book PDFs do not include this solution). Standard library only."""
import math
import re
from collections import Counter


def words(text: str) -> list:
    """Given in the book: lower-case words; keeps accented letters."""
    return re.findall(r"[^\W\d_]+|\d+", text.lower())


def _ngrams(tokens, n):
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def _overlap(a, b):
    """Clipped overlap: a token matches at most as often as in b."""
    ca, cb = Counter(a), Counter(b)
    return sum(min(c, cb[t]) for t, c in ca.items())


def accuracy(y_true, y_pred) -> float:
    if not y_true:
        return 0.0
    return sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)


def precision_recall_f1(y_true, y_pred, label):
    tp = sum(t == label and p == label for t, p in zip(y_true, y_pred))
    fp = sum(t != label and p == label for t, p in zip(y_true, y_pred))
    fn = sum(t == label and p != label for t, p in zip(y_true, y_pred))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


def rouge1_f1(candidate: str, reference: str) -> float:
    c, r = words(candidate), words(reference)
    if not c or not r:
        return 0.0
    hit = _overlap(c, r)
    if hit == 0:
        return 0.0
    p, q = hit / len(c), hit / len(r)
    return 2 * p * q / (p + q)


def bleu(candidate: str, reference: str, max_n: int = 2) -> float:
    c, r = words(candidate), words(reference)
    if not c or not r:
        return 0.0
    logs = []
    for n in range(1, max_n + 1):
        cn = _ngrams(c, n)
        if not cn:
            return 0.0
        precision = _overlap(cn, _ngrams(r, n)) / len(cn)
        if precision == 0:
            return 0.0
        logs.append(math.log(precision))
    score = math.exp(sum(logs) / max_n)
    if len(c) < len(r):
        score *= math.exp(1 - len(r) / len(c))
    return score


def chunk_text(text: str, max_words: int, overlap: int = 0) -> list:
    """Word windows of at most max_words that share `overlap` words."""
    if max_words <= overlap:
        raise ValueError("max_words must be greater than overlap")
    toks = text.split()
    if not toks:
        return []
    step = max_words - overlap
    chunks, start = [], 0
    while True:
        chunks.append(" ".join(toks[start:start + max_words]))
        if start + max_words >= len(toks):
            break
        start += step
    return chunks


def summarize_long(text, summarizer, max_words=500, overlap=0, max_rounds=3):
    """Map-reduce summary (section 4.6): chunk, summarise each chunk, join,
    repeat while still too long (at most max_rounds reduce rounds), then
    one final summarizer call."""
    rounds = 0
    while len(text.split()) > max_words and rounds < max_rounds:
        parts = chunk_text(text, max_words, overlap)
        text = " ".join(summarizer(p) for p in parts)
        rounds += 1
    return summarizer(text)


if __name__ == "__main__":
    ref = "Les animaux sont acceptés sur demande"
    for cand in ["Les animaux sont acceptés sur demande",
                 "Les animaux sont admis sur demande",
                 "Les animaux acceptés sur demande",
                 "Chiens interdits"]:
        print(round(bleu(cand, ref), 3), round(rouge1_f1(cand, ref), 3), cand)
