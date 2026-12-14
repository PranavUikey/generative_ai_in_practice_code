import os
from google import genai
from google.genai import types

client = genai.Client()
response = client.models.generate_content(
    model=os.environ["GEMINI_MODEL"],
    contents="In one sentence, what is a homestay?",
    config=types.GenerateContentConfig(temperature=0.2, max_output_tokens=100),
)
print(response.text)
# Run it three times at temperature=0.2, then three times at 1.5, and compare.
