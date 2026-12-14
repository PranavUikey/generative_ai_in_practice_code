"""Lab 10: a cancellation workflow as a LangGraph graph."""

import operator
import re
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

LIMIT = 5000  # refunds above this need a person (invented)
BOOKINGS = {
    "SS-1042": {"days_before": 10, "paid": 4000},
    "SS-2001": {"days_before": 4, "paid": 3000},
    "SS-3050": {"days_before": 1, "paid": 2500},
    "SS-4100": {"days_before": 12, "paid": 9000},
}

class State(TypedDict, total=False):
    message: str
    intent: str
    booking: dict
    decision: str
    refund: int
    log: Annotated[list, operator.add]

def classify(state: State) -> dict:
    """Given: is this a cancellation request?"""
    intent = "cancel" if "cancel" in state["message"].lower() else "other"
    return {"intent": intent, "log": [f"classify:{intent}"]}

def lookup(state: State) -> dict:
    """Given: find a booking id like SS-1042 in the message."""
    found = re.search(r"SS-\d+", state["message"])
    booking = BOOKINGS.get(found.group()) if found else None
    return {"booking": booking or {}, "log": ["lookup"]}

def route_after_classify(state: State) -> str:
    """Given: only cancellations continue."""
    return "lookup" if state["intent"] == "cancel" else "stop"

def route_after_lookup(state: State) -> str:

    """Given: no booking means we stop."""
    return "decide" if state["booking"] else "stop"

def decide(state: State) -> dict:
    b = state["booking"]
    if b["days_before"] >= 7:
        decision, refund = "full", b["paid"]
    elif b["days_before"] >= 2:
        decision, refund = "half", b["paid"] // 2
    else:
        decision, refund = "none", 0
    return {"decision": decision, "refund": refund, "log": ["decide"]}

def route_after_decide(state: State) -> str:
    return "review" if state["refund"] > LIMIT else "done"

def human_review(state: State) -> dict:
    answer = interrupt(
        {"booking": state["booking"], "refund": state["refund"]}
    )
    if answer == "approve":
        return {"log": ["human_review"]}
    return {"decision": "rejected", "refund": 0, "log": ["human_review"]}

def build_graph(checkpointer=None):
    g = StateGraph(State)
    for name, fn in [
        ("classify", classify),
        ("lookup", lookup),
        ("decide", decide),
        ("human_review", human_review),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "classify")
    g.add_conditional_edges(
        "classify", route_after_classify, {"lookup": "lookup", "stop":
END}
    )
    g.add_conditional_edges(
        "lookup", route_after_lookup, {"decide": "decide", "stop": END}
    )
    g.add_conditional_edges(
        "decide",
        route_after_decide,
        {"review": "human_review", "done": END},
    )
    g.add_edge("human_review", END)
    return g.compile(checkpointer=checkpointer)

if __name__ == "__main__":
    app = build_graph(InMemorySaver())
    cfg = {"configurable": {"thread_id": "guest-1"}}
    out = app.invoke({"message": "Please cancel SS-1042", "log": []},
cfg)
    print(out["decision"], out["refund"], out["log"])
    cfg2 = {"configurable": {"thread_id": "guest-2"}}
    app.invoke({"message": "Cancel SS-4100 please", "log": []}, cfg2)
    print("waiting for:", app.get_state(cfg2).next)
    done = app.invoke(Command(resume="approve"), cfg2)
    print(done["decision"], done["refund"], done["log"])
