"""Chapter 10.11: swap the keyword test in classify for a model call."""
from common.gemini_llm import ask
import labs.lab10_langgraph.lab as lab

def classify(state):
    reply = ask(
        "Reply with one word, cancel or other: " + state["message"],
        system="You label guest messages.",
    ).strip().lower()
    intent = reply if reply in ("cancel", "other") else "other"
    return {"intent": intent, "log": [f"classify:{intent}"]}

lab.classify = classify  # build_graph looks the node up by name at build time
app = lab.build_graph()
print(app.invoke({"message": "Could you cancel SS-1042 please?", "log": []}))
