from google import genai

client = genai.Client()  # reads GEMINI_API_KEY
reply = client.models.embed_content(
    model="gemini-embedding-001",
    contents=["Peaceful riverside cottage", "quiet place near river"],
)
vectors = [e.values for e in reply.embeddings]
print(len(vectors), len(vectors[0]))
# Pass `vectors` to top_k / faiss_top_k / Chroma exactly as the toy vectors.
