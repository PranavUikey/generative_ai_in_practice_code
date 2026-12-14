from common.gemini_llm import ask
from labs.lab05_prompts.lab import few_shot, parse_label

SYSTEM = (
    "You are the Saffron Stays assistant. Answer only from the "
    "facts given. Never promise a refund amount."
)

def model(prompt: str) -> str:
    return ask(prompt, system=SYSTEM)

shots = [("The host never replied", "complaint"), ("Is breakfast included?", "question")]
prompt = few_shot("Label.", shots, "Lovely stay")
print(parse_label(model(prompt)))
