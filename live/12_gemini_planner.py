import json
from common.gemini_llm import ask
from labs.lab12_agentic.lab import CASES, WORKERS, evaluate_system

PLAN_PROMPT = """Split the guest message into subtasks.
Workers: billing (refunds, cancellations), info (check-in, breakfast,
parking). Reply with a JSON list only:
[{"worker": "billing", "task": "..."}]"""

def gemini_planner(question):
    text = ask(question, system=PLAN_PROMPT)
    try:
        plan = json.loads(text[text.index("["): text.rindex("]") + 1])
    except ValueError:
        return []
    ok = [s for s in plan
          if isinstance(s, dict) and {"worker", "task"} <= set(s)]
    return ok

print(evaluate_system(gemini_planner, WORKERS, CASES))
