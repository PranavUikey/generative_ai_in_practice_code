from common.gemini_llm import ask
from labs.lab08_rag.lab import answer, hybrid_search

SYSTEM = (
    "Answer only from the numbered passages and cite them like [1]. "
    "If they do not answer the question, say you do not know."
)

def gemini(prompt: str) -> str:
    return ask(prompt, system=SYSTEM)

print(answer("What time is check-in?", hybrid_search, gemini))
