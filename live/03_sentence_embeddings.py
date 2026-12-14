from sentence_transformers import SentenceTransformer

texts = ["peaceful riverside cottage with a garden",
         "noisy hostel next to the railway station",
         "quiet place near a river"]
model = SentenceTransformer("all-MiniLM-L6-v2")
emb = model.encode(texts, normalize_embeddings=True)
print(emb.shape)
print((emb @ emb.T).round(2))
