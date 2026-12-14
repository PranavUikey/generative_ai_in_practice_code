import numpy as np
from google import genai
from google.genai import types

client = genai.Client()
texts = ["peaceful riverside cottage with a garden",
         "noisy hostel next to the railway station",
         "quiet place near a river"]
result = client.models.embed_content(
    model="gemini-embedding-001",
    contents=texts,
    config=types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY"),
)
vecs = np.array([e.values for e in result.embeddings])
vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
print(vecs.shape)
print((vecs @ vecs.T).round(2))
