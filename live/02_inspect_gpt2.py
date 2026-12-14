from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2", attn_implementation="eager")

cfg = model.config
print(cfg.n_layer, cfg.n_head, cfg.n_embd, cfg.n_positions, cfg.vocab_size)
print(sum(p.numel() for p in model.parameters()))  # compare with 2.10

inputs = tok("Our homestay is in Pune", return_tensors="pt")
print(tok.convert_ids_to_tokens(inputs["input_ids"][0]))
out = model(**inputs, output_attentions=True)
print(len(out.attentions), out.attentions[0].shape)  # layers; (batch, heads, n, n)
print(out.attentions[0][0, 0])  # one head in the first layer

probs = torch.softmax(out.logits[0, -1], dim=-1)
top = torch.topk(probs, 5)
for p, i in zip(top.values, top.indices):
    print(repr(tok.decode(int(i))), round(float(p), 3))
