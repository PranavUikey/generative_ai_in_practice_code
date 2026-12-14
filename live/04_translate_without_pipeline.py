from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

tok = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-fr")
model = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-en-fr")
batch = tok(["Pets are welcome on request."], return_tensors="pt", padding=True)
out = model.generate(**batch, max_new_tokens=60)
print(tok.batch_decode(out, skip_special_tokens=True))
