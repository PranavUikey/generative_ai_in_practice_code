"""Lab 11: a small tool-using agent and a way to evaluate it."""

import re

BOOKINGS = {
    "SS-1042": {"days_before": 10, "paid": 4000},
    "SS-2001": {"days_before": 4, "paid": 3000},
    "SS-3050": {"days_before": 1, "paid": 2500},
}

def get_booking(booking_id: str) -> dict:
    """Tool: return the booking record (KeyError if unknown)."""
    return BOOKINGS[booking_id]

def calc_refund(booking_id: str) -> int:
    """Tool: refund by policy: 7+ days full, 2 to 6 half, else none."""
    b = BOOKINGS[booking_id]
    if b["days_before"] >= 7:
        return b["paid"]
    if b["days_before"] >= 2:
        return b["paid"] // 2
    return 0

TOOLS = {"get_booking": get_booking, "calc_refund": calc_refund}

def rule_model(history: list) -> dict:
    """Given: a scripted stand-in for a real model.

    It reads the history and returns either
    {"action": "tool", "name": ..., "args": {...}} or
    {"action": "final", "text": ...}.
    """
    question = history[0]["content"]
    found = re.search(r"SS-\d+", question)
    if not found:
        return {"action": "final", "text": "Please send your booking id."}
    bid = found.group()
    seen = {h["name"]: h for h in history if h["role"] == "tool"}
    if "get_booking" not in seen:
        return {
            "action": "tool",
            "name": "get_booking",
            "args": {"booking_id": bid},

        }
    if not seen["get_booking"]["ok"]:
        return {"action": "final", "text": f"I cannot find {bid}."}
    b = seen["get_booking"]["result"]
    if "refund" not in question.lower():
        return {
            "action": "final",
            "text": f"{bid}: {b['days_before']} days to go, "
            f"Rs {b['paid']} paid.",
        }
    if "calc_refund" not in seen:
        return {
            "action": "tool",
            "name": "calc_refund",
            "args": {"booking_id": bid},
        }
    return {
        "action": "final",
        "text": f"Refund for {bid}: Rs {seen['calc_refund']['result']}.",
    }

def call_tool(tools: dict, name: str, args: dict) -> dict:
    if name not in tools:
        return {"ok": False, "error": f"unknown tool {name}"}
    try:
        return {"ok": True, "result": tools[name](**args)}
    except Exception as exc:  # report it; do not crash the agent
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

def run_agent(model, tools, question, max_steps=6):
    history = [{"role": "user", "content": question}]
    used = []
    for step in range(1, max_steps + 1):
        move = model(history)
        if move["action"] == "final":
            return {
                "status": "ok",
                "answer": move["text"],
                "steps": step - 1,
                "tools": used,
            }
        out = call_tool(tools, move["name"], move["args"])
        used.append(move["name"])
        history.append({"role": "tool", "name": move["name"], **out})
    return {
        "status": "max_steps",
        "answer": "",
        "steps": max_steps,
        "tools": used,
    }

def score_run(run: dict, case: dict) -> dict:
    return {
        "ok": run["status"] == "ok",
        "answer": all(s in run["answer"] for s in case["contains"]),
        "tools": run["tools"] == case["tools"],
        "budget": run["steps"] <= case["max_steps"],
    }

def evaluate(model, tools, cases):
    failures = []
    for case in cases:
        run = run_agent(model, tools, case["question"])
        if not all(score_run(run, case).values()):
            failures.append(case["question"])
    return {
        "passed": len(cases) - len(failures),
        "total": len(cases),
        "failures": failures,
    }

CASES = [
    {
        "question": "How much refund for SS-1042?",
        "tools": ["get_booking", "calc_refund"],
        "contains": ["4000"],
        "max_steps": 3,
    },
    {
        "question": "How much refund for SS-2001?",
        "tools": ["get_booking", "calc_refund"],
        "contains": ["1500"],
        "max_steps": 3,
    },
    {
        "question": "What is the status of SS-3050?",
        "tools": ["get_booking"],
        "contains": ["2500"],
        "max_steps": 2,
    },
    {
        "question": "Refund for SS-9999?",
        "tools": ["get_booking"],
        "contains": ["cannot find"],
        "max_steps": 2,
    },
    {
        "question": "Can I cancel?",
        "tools": [],

        "contains": ["booking id"],
        "max_steps": 0,
    },
]

if __name__ == "__main__":
    print(run_agent(rule_model, TOOLS, "How much refund for SS-2001?"))
    print(evaluate(rule_model, TOOLS, CASES))
    loop = lambda h: {
        "action": "tool",
        "name": "get_booking",
        "args": {"booking_id": "SS-1042"},
    }
    print(run_agent(loop, TOOLS, "hi", max_steps=4)["status"])
