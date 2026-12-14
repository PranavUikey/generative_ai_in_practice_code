from transformers import pipeline

generator = pipeline("text-generation", model="gpt2")
out = generator("A homestay is", max_new_tokens=30,
                do_sample=True, temperature=0.7, top_k=50, top_p=0.9)
print(out[0]["generated_text"])
