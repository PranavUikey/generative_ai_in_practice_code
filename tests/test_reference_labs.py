"""Run the book's reference solutions (Labs 5, 6, 9, 11, 12, 15) and check the
outputs printed in the book. Labs needing other libraries are skipped when the
library is missing."""
import pytest


def test_lab05_demo_values():
    from labs.lab05_prompts.lab import extract_json, few_shot
    assert few_shot("Label.", [("a", "praise")], "q").endswith("Input: q\nOutput:")
    assert extract_json('blah {"label": "praise", "confidence": 0.9} blah') == {"label": "praise", "confidence": 0.9}


def test_lab06_numpy_search_matches_book():
    from labs.lab06_vectordb.lab import DOCS, embed, top_k
    matrix = [embed(t) for _, t, _ in DOCS]
    idx, scores = top_k(matrix, embed("riverside cottage with garden"), 3)
    assert [DOCS[i][0] for i in idx] == ["d1", "d8", "d6"]
    assert [round(s, 2) for s in scores] == [0.82, 0.38, 0.2]
    assert top_k([[1, 0], [0, 1], [1, 1]], [2, 1], 2)[0] == [2, 0]   # exercise 3


def test_lab06_faiss_equals_numpy():
    pytest.importorskip("faiss")
    from labs.lab06_vectordb.lab import DOCS, embed, faiss_top_k
    matrix = [embed(t) for _, t, _ in DOCS]
    assert faiss_top_k(matrix, embed("riverside cottage with garden"), 3)[0] == [0, 7, 5]


def test_lab09_lora_loss_falls():
    from labs.lab09_finetune.lab import LoRALinear, make_task, train
    W, X, Y = make_task()
    losses = train(LoRALinear(W, r=2, alpha=4), X, Y)
    assert round(losses[0], 2) == 1.62 and round(losses[-1], 3) == 0.001


def test_lab11_agent_and_evaluation():
    from labs.lab11_agent.lab import CASES, TOOLS, call_tool, evaluate, rule_model, run_agent
    assert run_agent(rule_model, TOOLS, "How much refund for SS-2001?") == {
        "status": "ok", "answer": "Refund for SS-2001: Rs 1500.", "steps": 2,
        "tools": ["get_booking", "calc_refund"]}
    assert evaluate(rule_model, TOOLS, CASES) == {"passed": 5, "total": 5, "failures": []}
    loop = lambda h: {"action": "tool", "name": "get_booking", "args": {"booking_id": "SS-1042"}}
    assert run_agent(loop, TOOLS, "hi", max_steps=4)["status"] == "max_steps"
    out = call_tool(TOOLS, "get_booking", {"id": "SS-1042"})        # exercise 2
    assert out["ok"] is False and out["error"].startswith("TypeError")
    assert call_tool(TOOLS, "nope", {})["ok"] is False
    assert call_tool(TOOLS, "get_booking", {"booking_id": "SS-0"})["error"].startswith("KeyError")


def test_lab12_pipeline():
    from labs.lab12_agentic.lab import CASES, WORKERS, evaluate_system, rule_planner
    assert evaluate_system(rule_planner, WORKERS, CASES) == {"end_to_end": 1.0, "routing": 1.0, "failures": []}


def test_lab15_guardrails():
    from labs.lab15_guardrails.lab import CASES, FACTS, check_output, evaluate_harness, honest, redact_pii
    assert redact_pii("Call 9876543210 or mail a@b.com") == "Call [PHONE] or mail [EMAIL]"
    assert check_output("Rs 9999 guaranteed", FACTS)[0] == "unsupported number: 9999"
    res = evaluate_harness(honest, CASES, FACTS)
    assert res["failures"] == [] and res["passed"] == res["total"]
