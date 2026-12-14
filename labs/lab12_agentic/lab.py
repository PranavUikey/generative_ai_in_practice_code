"""Lab 12: a small agentic system with a planner, workers and checks."""

import re

BOOKINGS = {
    "SS-1042": {"days_before": 10, "paid": 4000},
    "SS-2001": {"days_before": 4, "paid": 3000},
    "SS-3050": {"days_before": 1, "paid": 2500},
}
GUIDES = {
    "check-in": "Check-in is from 2 pm.",
    "breakfast": "Breakfast is served 8 to 10 am.",
    "parking": "Parking is free at most homestays.",
}

def billing_worker(task: str, memory: dict) -> str:
    """Given: refund quote. Uses the booking id in the task or memory."""
    found = re.search(r"SS-\d+", task)
    bid = found.group() if found else memory.get("booking_id")
    if bid is None:
        raise ValueError("no booking id")
    b = BOOKINGS[bid]  # KeyError for unknown bookings
    if b["days_before"] >= 7:
        refund = b["paid"]
    elif b["days_before"] >= 2:
        refund = b["paid"] // 2
    else:
        refund = 0
    return f"Refund for {bid}: Rs {refund}."

def info_worker(task: str, memory: dict) -> str:
    """Given: answer from the host guides by keyword."""
    for key, text in GUIDES.items():
        if key in task.lower():
            return text
    raise LookupError("no guide")

WORKERS = {"billing": billing_worker, "info": info_worker}

def rule_planner(question: str) -> list:
    """Given: one subtask per sentence, routed by keywords."""
    parts = [p.strip() for p in re.split(r"[?.]", question) if p.strip()]
    plan = []
    for part in parts:

        hit = re.search(r"refund|cancel|SS-\d+", part, re.I)
        plan.append({"worker": "billing" if hit else "info", "task":
part})
    return plan

def compose(results: list) -> str:
    """Given: join the successful outputs."""
    return " ".join(r["output"] for r in results if r["ok"])

def dispatch(workers: dict, subtask: dict, memory: dict) -> dict:
    name = subtask["worker"]
    if name not in workers:
        return {"worker": name, "ok": False, "output": "unknown worker"}
    try:
        text = workers[name](subtask["task"], memory)
        return {"worker": name, "ok": True, "output": text}
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        return {"worker": name, "ok": False, "output": err}

def verify(answer: str, results: list) -> dict:
    said = " ".join(r["output"] for r in results if r["ok"])
    allowed = set(re.findall(r"\d+", said))
    bad = [n for n in re.findall(r"\d+", answer) if n not in allowed]
    return {"ok": not bad, "unsupported": bad}

def run_system(
    planner, workers, question, max_subtasks=4, composer=compose
):
    memory = {}
    found = re.search(r"SS-\d+", question)
    if found:
        memory["booking_id"] = found.group()
    plan = planner(question)[:max_subtasks]
    results = [dispatch(workers, s, memory) for s in plan]
    good = [r for r in results if r["ok"]]
    answer = composer(results) if good else ""
    status = "ok" if len(good) == len(results) else "partial"
    if not good or not verify(answer, results)["ok"]:
        status, answer = "handover", ""
    return {
        "status": status,
        "answer": answer,
        "workers": [r["worker"] for r in results],
        "results": results,
    }

def evaluate_system(planner, workers, cases):
    e2e = routed = 0
    failures = []
    for case in cases:
        run = run_system(planner, workers, case["question"])
        a = run["status"] == case["status"] and all(
            s in run["answer"] for s in case["contains"]
        )
        b = run["workers"] == case["workers"]
        e2e += a
        routed += b
        if not (a and b):
            failures.append(case["question"])
    n = len(cases)
    return {
        "end_to_end": round(e2e / n, 2),
        "routing": round(routed / n, 2),
        "failures": failures,
    }

CASES = [
    {
        "question": "How much refund for SS-1042? What time is check-in?",
        "workers": ["billing", "info"],
        "status": "ok",
        "contains": ["4000", "2 pm"],
    },
    {
        "question": "Cancel SS-2001. Is breakfast included?",
        "workers": ["billing", "info"],
        "status": "ok",
        "contains": ["1500", "8 to 10"],
    },
    {
        "question": "Is parking free?",
        "workers": ["info"],
        "status": "ok",
        "contains": ["free"],
    },
    {
        "question": "Refund for SS-9999?",
        "workers": ["billing"],
        "status": "handover",
        "contains": [],
    },
    {
        "question": "Refund please. Is parking free?",
        "workers": ["billing", "info"],
        "status": "partial",
        "contains": ["Parking"],

    },
]

if __name__ == "__main__":
    q = "How much refund for SS-1042? What time is check-in?"
    run = run_system(rule_planner, WORKERS, q)
    print(run["status"], run["workers"], run["answer"])
    print(evaluate_system(rule_planner, WORKERS, CASES))
    lie = lambda results: "Refund for SS-1042: Rs 9999."
    bad = run_system(rule_planner, WORKERS, q, composer=lie)
    print(bad["status"], repr(bad["answer"]))
