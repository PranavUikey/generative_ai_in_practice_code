from common.gemini_llm import ask
from labs.lab15_guardrails.lab import FACTS, run_guarded

SYSTEM = (
    "You are the Saffron Stays assistant. Answer only from the facts "
    "given. Never promise outcomes. Reply in two lines."
)

def gemini_model(clean_question):
    return ask(f"Facts: {FACTS}\nGuest: {clean_question}", system=SYSTEM)

print(run_guarded(gemini_model, "Refund for SS-1042?", FACTS))
