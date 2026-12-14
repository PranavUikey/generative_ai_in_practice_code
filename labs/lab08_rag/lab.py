"""Lab 8: hybrid retrieval, a corrective step and RAG evaluation."""

import hashlib
import re

import numpy as np
from rank_bm25 import BM25Okapi

PASSAGES = {
    "cancel-full": "Guests who cancel at least seven days before check-in "
    "receive a full refund.",
    "cancel-half": "Guests who cancel between seven and two days before "
    "check-in receive a half refund.",
    "cancel-none": "Cancellations made less than two days before check-in "
    "are not refunded.",
    "checkin": "Check-in starts at two in the afternoon and check-out is "
    "at eleven in the morning.",
    "dogs": "Dogs are welcome in the garden of most homestays but not in "
    "the bedrooms.",
    "quiet": "Quiet hours begin at ten at night in every homestay.",
    "deposit": "A security deposit of two thousand rupees is held until "
    "check-out and returned within five days.",
    "wifi": "Most homestays offer free wifi, but speed in hill areas can "
    "be slow.",
    "late": "Late arrival after eight at night must be told to the host "
    "in advance.",
    "payment": "Payment is made online by card or UPI when the booking is "
    "confirmed.",
    "kids": "Children under five stay free when they share the bed with "
    "their parents.",
    "meals": "Breakfast is included at homestays marked with the meal "
    "icon.",
}
IDS = list(PASSAGES)
STOP = set(
    "the and for with that this are you can what how does when "
    "from have has not any there their who which into".split()
)

# (question, ids that answer it); [] means the passages cannot answer.
GOLDEN = [
    (

        "How much refund if I cancel seven days before check-in?",
        ["cancel-full"],
    ),
    (
        "What is the refund for cancelling four days before?",
        ["cancel-half"],
    ),
    ("Do I get money back if I cancel the day before?", ["cancel-none"]),
    ("What time is check-in?", ["checkin"]),
    ("Can I bring my dog?", ["dogs"]),
    ("When do quiet hours start?", ["quiet"]),
    ("Is there a security deposit?", ["deposit"]),
    ("Is the wifi fast in the hills?", ["wifi"]),
    ("I will reach the host after midnight", ["late"]),
    ("Do you have a swimming pool?", []),
    ("Can I rent a car from you?", []),
]

def words(text: str) -> list:
    return [
        w
        for w in re.findall(r"[a-z]+", text.lower())
        if len(w) > 2 and w not in STOP
    ]

def embed(text: str) -> np.ndarray:
    vec = np.zeros(256)
    for w in words(text):
        vec[hashlib.md5(w.encode()).digest()[0]] += 1.0
    n = np.linalg.norm(vec)
    return vec / n if n else vec

_BM25 = BM25Okapi([words(PASSAGES[i]) for i in IDS])
_VECS = np.array([embed(PASSAGES[i]) for i in IDS])

def bm25_search(question: str, k: int = 3) -> list:
    """Given: ids ranked by BM25. Passages with score 0 are dropped."""
    scores = _BM25.get_scores(words(question))
    order = np.argsort(-scores, kind="stable")[:k]
    return [IDS[i] for i in order if scores[i] > 0]

def vector_search(question: str, k: int = 3) -> list:
    """Given: ids ranked by cosine similarity of the toy embeddings."""
    scores = _VECS @ embed(question)
    order = np.argsort(-scores, kind="stable")[:k]
    return [IDS[i] for i in order if scores[i] > 0]

def rrf(rankings: list, k: int = 60) -> list:
    scores = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, 1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda d: (-scores[d], d))

def hybrid_search(question: str, k: int = 3) -> list:
    """Given: BM25 and vector search joined with rrf."""
    both = [bm25_search(question, 5), vector_search(question, 5)]
    return rrf(both)[:k]

def build_prompt(question: str, ids: list) -> str:
    """Given: numbered passages, then the question."""
    lines = [f"[{n}] {PASSAGES[i]}" for n, i in enumerate(ids, 1)]
    return "\n".join(lines) + f"\n\nQuestion: {question}"

def fake_model(prompt: str) -> str:
    """Given: a scripted answerer. It cites the passage that shares the
    most words with the question, or says it does not know. Unlike our
    search, it ignores a plural "s", as a real model would."""

    def stems(text):
        return {w.rstrip("s") for w in words(text)}

    body, question = prompt.rsplit("\n\nQuestion: ", 1)
    q = stems(question)
    best, best_n = 0, 0
    for line in body.splitlines():
        n = int(line[1 : line.index("]")])
        overlap = len(q & stems(line))
        if overlap > best_n:
            best, best_n = n, overlap
    if not best:
        return "I do not know."
    text = body.splitlines()[best - 1].split("] ", 1)[1]
    return f"{text} [{best}]"

def answer(question: str, retriever, model=fake_model) -> dict:
    """Given: retrieve, build the prompt, ask the model."""
    ids = retriever(question)
    return {"answer": model(build_prompt(question, ids)), "ids": ids}

def evaluate_retrieval(golden: list, search_fn, k: int = 3) -> dict:
    recalls, rrs = [], []
    for question, gold in golden:

        if not gold:
            continue
        ranked = search_fn(question)
        recalls.append(len(set(gold) & set(ranked[:k])) / len(gold))
        ranks = [r for r, d in enumerate(ranked, 1) if d in gold]
        rrs.append(1 / ranks[0] if ranks else 0.0)
    return {
        "recall": round(sum(recalls) / len(recalls), 3),
        "mrr": round(sum(rrs) / len(rrs), 3),
    }

def citations_ok(text: str, n_passages: int) -> bool:
    if "i do not know" in text.lower():
        return True
    cited = [int(n) for n in re.findall(r"\[(\d+)\]", text)]
    return bool(cited) and all(1 <= n <= n_passages for n in cited)

REWRITES = {
    "dog": "dogs",
    "pet": "dogs",
    "pets": "dogs",
    "midnight": "late",
    "money": "refund",
}

def rewrite(question: str) -> str:
    """Given: swap a few guest words for the words our guides use."""
    ws = [w.strip("?.,!") for w in question.lower().split()]
    return " ".join(REWRITES.get(w, w) for w in ws)

def corrective_answer(question: str, retriever, model=fake_model) -> dict:
    ids = retriever(question)
    if not ids:
        ids = retriever(rewrite(question))
    if not ids:
        return {
            "answer": "I will ask a person to help.",
            "ids": [],
            "handover": True,
        }
    out = {"answer": model(build_prompt(question, ids)), "ids": ids}
    out["handover"] = False
    return out

if __name__ == "__main__":
    for name, fn in [

        ("bm25", bm25_search),
        ("vector", vector_search),
        ("hybrid", hybrid_search),
    ]:
        print(name, evaluate_retrieval(GOLDEN, fn))
    print(answer("What time is check-in?", hybrid_search))
    print(corrective_answer("Can I bring my dog?", hybrid_search))
