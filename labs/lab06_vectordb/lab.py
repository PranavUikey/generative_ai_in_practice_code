"""Lab 6: search by meaning with NumPy, FAISS and Chroma."""

import hashlib
import re
import uuid

import numpy as np

DIM = 256

DOCS = [
    ("d1", "Quiet riverside cottage with a garden in Kolhapur", "mh"),
    ("d2", "Beach house steps from the sand in Alibaug", "mh"),
    ("d3", "Dogs are welcome in the garden of this Goa villa", "goa"),
    ("d4", "Full refund if you cancel seven days before check-in",
"policy"),
    ("d5", "Half refund when you cancel between seven and two days",
"policy"),
    ("d6", "Riverside bungalow near the station in Goa", "goa"),
    ("d7", "Check-in starts at two in the afternoon", "policy"),
    ("d8", "Hill cottage with mountain views near Mahabaleshwar", "mh"),
]

def embed(text: str) -> np.ndarray:
    """A toy embedder: hashed word counts. It matches shared WORDS,
    not meaning. Real embeddings come from a model (section 6.9)."""
    vec = np.zeros(DIM)
    for word in re.findall(r"[a-z]+", text.lower()):
        if len(word) > 2:
            digest = hashlib.md5(word.encode()).digest()
            vec[digest[0] % DIM] += 1.0
    return vec

def normalize(matrix) -> np.ndarray:
    m = np.asarray(matrix, dtype=float)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return np.divide(m, norms, out=np.zeros_like(m), where=norms > 0)

def top_k(matrix, query, k: int):
    rows = normalize(matrix)
    q = normalize(np.asarray(query, dtype=float).reshape(1, -1))[0]
    scores = rows @ q
    order = np.argsort(-scores, kind="stable")[:k]
    return [int(i) for i in order], [float(scores[i]) for i in order]

def faiss_top_k(matrix, query, k: int):
    import faiss

    rows = normalize(matrix).astype("float32")
    q = normalize(np.asarray(query, dtype=float).reshape(1, -1))
    index = faiss.IndexFlatIP(rows.shape[1])
    index.add(rows)
    scores, ids = index.search(q.astype("float32"), min(k, len(rows)))
    return [int(i) for i in ids[0]], [float(s) for s in scores[0]]

def build_chroma(docs, embed_fn=embed):
    """Given: a fresh in-memory Chroma collection holding the docs."""
    import chromadb

    client = chromadb.EphemeralClient()
    col = client.create_collection("lab-" + uuid.uuid4().hex[:8])
    vectors = normalize([embed_fn(text) for _, text, _ in docs])
    col.add(
        ids=[d[0] for d in docs],
        embeddings=vectors.tolist(),
        documents=[d[1] for d in docs],
        metadatas=[{"region": d[2]} for d in docs],
    )
    return col

def chroma_query(col, query, k: int, where=None) -> list:
    q = normalize(np.asarray(query, dtype=float).reshape(1, -1))[0]
    args = {"query_embeddings": [q.tolist()], "n_results": k}
    if where is not None:
        args["where"] = where
    return col.query(**args)["ids"][0]

if __name__ == "__main__":
    matrix = [embed(text) for _, text, _ in DOCS]
    query = embed("riverside cottage with garden")
    idx, scores = top_k(matrix, query, 3)
    print([DOCS[i][0] for i in idx], [round(s, 2) for s in scores])
    print(faiss_top_k(matrix, query, 3)[0])
    col = build_chroma(DOCS)
    print(chroma_query(col, query, 3))
    print(chroma_query(col, query, 3, where={"region": "goa"}))
