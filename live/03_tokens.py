from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("gpt2")
for text in ["Can I cancel my booking?", "मी माझे आरक्षण रद्द करू शकतो का?"]:
    ids = tok(text)["input_ids"]
    print(len(text), len(ids), tok.convert_ids_to_tokens(ids)[:12])
