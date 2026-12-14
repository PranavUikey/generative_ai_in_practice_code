import json
from common.gemini_llm import ask
from labs.lab11_agent.lab import CASES, TOOLS, evaluate, run_agent

SYSTEM = """You are the Saffron Stays assistant. Tools:
get_booking(booking_id), calc_refund(booking_id).
Reply with ONE JSON object only:
{"action": "tool", "name": "...", "args": {...}} or
{"action": "final", "text": "..."}."""

def gemini_model(history):
    text = ask(json.dumps(history), system=SYSTEM)
    try:
        move = json.loads(text[text.index("{"): text.rindex("}") + 1])
    except ValueError:
        return {"action": "final", "text": "Let me get a person."}
    if move.get("action") not in ("tool", "final"):
        return {"action": "final", "text": "Let me get a person."}
    return move

print(run_agent(gemini_model, TOOLS, "How much refund for SS-2001?"))
print(evaluate(gemini_model, TOOLS, CASES))  # run several times; report a pass rate
