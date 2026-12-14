"""Lab 13: a two-agent CrewAI crew, run offline, with checks."""

import os
import re

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

from crewai import Agent, Crew, Process, Task  # noqa: E402
from crewai.llms.base_llm import BaseLLM  # noqa: E402

BOOKINGS = {
    "SS-1042": {"days_before": 10, "paid": 4000},
    "SS-2001": {"days_before": 4, "paid": 3000},
    "SS-3050": {"days_before": 1, "paid": 2500},
}

def policy(booking_id: str) -> str:
    b = BOOKINGS.get(booking_id)
    if b is None:
        return f"{booking_id}: booking not found"
    if b["days_before"] >= 7:
        kind, refund = "full", b["paid"]
    elif b["days_before"] >= 2:
        kind, refund = "half", b["paid"] // 2
    else:
        kind, refund = "none", 0
    return f"{booking_id}: {kind} refund Rs {refund}"

class FakeLLM(BaseLLM):
    """Given: a scripted model so the crew runs without a network.

    It answers as the analyst (computes the policy line) or as the
    writer (wraps the analyst's line in a friendly reply). With
    invent=True the writer adds a number nobody gave it.
    """

    invent: bool = False

    def call(
        self,
        messages,
        tools=None,
        callbacks=None,
        available_functions=None,

        from_task=None,
        from_agent=None,
        response_model=None,
    ):
        text = messages if isinstance(messages, str) else str(messages)
        if "Reply Writer" in text:
            line = re.findall(r"SS-\d+: [^\n'\\]*", text)
            fact = line[-1].strip() if line else "no facts"
            extra = " Offer valid for 30 days." if self.invent else ""
            reply = f"Hello! Here is your answer. {fact}.{extra}"
        else:
            ids = re.findall(r"SS-\d+", text)
            reply = policy(ids[-1]) if ids else "no booking id"
        return (
            f"Thought: I now know the final answer\nFinal Answer: {reply}"
        )

    def supports_function_calling(self):
        return False

    def supports_stop_words(self):
        return False

    def get_context_window_size(self):
        return 8000

def build_crew(llm) -> Crew:
    analyst = Agent(
        role="Policy Analyst",
        goal="Work out the refund by the cancellation policy",
        backstory="You work for Saffron Stays and know the policy.",
        llm=llm,
        allow_delegation=False,
        max_iter=3,
    )
    writer = Agent(
        role="Reply Writer",
        goal="Write a short friendly reply from the analyst's facts",
        backstory="You write warm two-line replies for guests.",
        llm=llm,
        allow_delegation=False,
        max_iter=3,
    )
    t1 = Task(
        description="Work out the refund for this guest message: "
        "{question}",
        expected_output="One line: booking id, kind of refund, amount",
        agent=analyst,
    )
    t2 = Task(

        description="Write the guest reply using only the facts given.",
        expected_output="A short friendly reply",
        agent=writer,
        context=[t1],
    )
    return Crew(
        agents=[analyst, writer],
        tasks=[t1, t2],
        process=Process.sequential,
        verbose=False,
    )

def run_crew(question: str, llm=None) -> dict:
    crew = build_crew(llm or FakeLLM(model="fake"))
    result = crew.kickoff(inputs={"question": question})
    return {
        "answer": result.raw,
        "steps": [t.raw for t in result.tasks_output],
    }

def lint_crew(crew: Crew) -> list:
    problems = []
    for agent in crew.agents:
        if agent.allow_delegation:
            problems.append(f"delegation on: {agent.role}")
        if agent.max_iter > 5:
            problems.append(f"too many iterations: {agent.role}")
    for n, task in enumerate(crew.tasks, start=1):
        if not (task.expected_output or "").strip():
            problems.append(f"no expected output: {n}")
        if task.agent is None:
            problems.append(f"no agent: {n}")
    return problems

def evaluate_crew(llm, cases) -> dict:
    failures = []
    for case in cases:
        run = run_crew(case["question"], llm)
        first = run["steps"][0]
        ok = (
            all(s in first for s in case["analyst"])
            and all(s in run["answer"] for s in case["answer"])
            and set(re.findall(r"\d+", run["answer"]))
            <= set(re.findall(r"\d+", first))
        )
        if not ok:
            failures.append(case["question"])
    return {
        "passed": len(cases) - len(failures),

        "total": len(cases),
        "failures": failures,
    }

CASES = [
    {
        "question": "Please cancel SS-1042, how much do I get?",
        "analyst": ["full refund", "4000"],
        "answer": ["4000"],
    },
    {
        "question": "Cancelling SS-2001 next week, what refund?",
        "analyst": ["half refund", "1500"],
        "answer": ["1500"],
    },
    {
        "question": "I must cancel SS-3050 tomorrow.",
        "analyst": ["none refund", "Rs 0"],
        "answer": ["Rs 0"],
    },
    {
        "question": "Cancel SS-9999 please.",
        "analyst": ["not found"],
        "answer": ["not found"],
    },
]

if __name__ == "__main__":
    run = run_crew("Cancelling SS-2001 next week, what refund?")
    print(run["steps"])
    print(run["answer"])
    print(lint_crew(build_crew(FakeLLM(model="fake"))))
    print(evaluate_crew(FakeLLM(model="fake"), CASES))
    print(evaluate_crew(FakeLLM(model="fake", invent=True), CASES))
