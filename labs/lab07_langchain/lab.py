"""Lab 7: LangChain pieces that run without a network."""

import re
from operator import itemgetter

from langchain_core.messages import AIMessage
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter

LABELS = ["complaint", "question", "praise"]

# In LangChain templates a literal brace is written twice.
LABEL_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Label the message as one of: {labels}. "
            'Reply with JSON like {{"label": "...", "confidence": 0.9}}.',
        ),
        ("human", "{message}"),
    ]
).partial(labels=", ".join(LABELS))

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer only from the context and cite it like [1]. "
            "If the context does not answer, say you do not know.\n\n"
            "Context:\n{context}",
        ),
        ("human", "{question}"),
    ]
)

DOCS = [
    "Dogs are welcome in the garden but not in the bedrooms.",
    "Full refund if you cancel seven days before check-in.",
    "Check-in starts at two in the afternoon.",
    "Quiet hours begin at ten at night.",
]

BOOKINGS = {"SS-1042": "confirmed, check-in 12 January"}

def check_label(data: dict) -> dict:
    """Given: reject labels or confidences that break the rules."""
    conf = data.get("confidence")
    if data.get("label") not in LABELS:
        raise ValueError(f"bad label: {data.get('label')!r}")
    if isinstance(conf, bool) or not 0 <= conf <= 1:
        raise ValueError(f"bad confidence: {conf!r}")
    return data

def format_docs(docs: list) -> str:
    """Given: number the passages so a reply can cite them."""
    return (
        "\n".join(f"[{i}] {d}" for i, d in enumerate(docs, 1)) or "(none)"
    )

def keyword_retriever(question: str, k: int = 2) -> list:
    """Given: the k documents sharing the most words with the
question."""
    words = {
        w for w in re.findall(r"[a-z]+", question.lower()) if len(w) > 3
    }
    scored = [
        (len(words & set(re.findall(r"[a-z]+", d.lower()))), d)
        for d in DOCS
    ]
    return [d for s, d in sorted(scored, key=lambda x: -x[0]) if s > 0][:k]

@tool
def booking_status(booking_id: str) -> str:
    """Return the status of a booking from its id."""
    return BOOKINGS.get(booking_id, "not found")

def label_chain(model):
    return (
        LABEL_PROMPT
        | model
        | JsonOutputParser()
        | RunnableLambda(check_label)
    )

def answer_chain(model, retriever):
    context = (
        itemgetter("question")

        | RunnableLambda(retriever)
        | RunnableLambda(format_docs)
    )
    inputs = {"context": context, "question": itemgetter("question")}
    return inputs | RAG_PROMPT | model | StrOutputParser()

def split_guide(text: str, size: int, overlap: int) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap
    )
    return [
        (f"guide#{i}", c) for i, c in
enumerate(splitter.split_text(text))
    ]

def run_tool_call(tools: dict, call: dict) -> str:
    tool_obj = tools.get(call["name"])
    if tool_obj is None:
        return f"error: unknown tool {call['name']}"
    try:
        return str(tool_obj.invoke(call["args"]))
    except Exception as exc:
        return f"error: {type(exc).__name__}"

def _fake_labeller(prompt_value):
    text = prompt_value.to_messages()[-1].content.lower()
    label = "question"
    if any(w in text for w in ("dirty", "broken", "rude")):
        label = "complaint"
    elif any(w in text for w in ("lovely", "great", "thank")):
        label = "praise"
    body = '{"label": "%s", "confidence": 0.9}' % label
    return AIMessage(content="```json\n" + body + "\n```")

def _fake_answerer(prompt_value):
    system = prompt_value.to_messages()[0].content
    context = system.split("Context:\n", 1)[1]
    if context.strip() == "(none)":
        return AIMessage(content="I do not know.")
    first = context.splitlines()[0]
    return AIMessage(content=f"According to the guide: {first}")

FAKE_LABELLER = RunnableLambda(_fake_labeller)
FAKE_ANSWERER = RunnableLambda(_fake_answerer)

if __name__ == "__main__":
    chain = label_chain(FAKE_LABELLER)

    print(chain.invoke({"message": "The room was dirty"}))
    print(chain.batch([{"message": "Lovely stay"}, {"message":
"Wifi?"}]))
    rag = answer_chain(FAKE_ANSWERER, keyword_retriever)
    print(rag.invoke({"question": "Do you allow dogs?"}))
    print(rag.invoke({"question": "Is breakfast included?"}))
    print(split_guide("Check-in is at two. " * 4, 40, 10)[:2])
    print(
        run_tool_call(
            {"booking_status": booking_status},
            {"name": "booking_status", "args": {"booking_id": "SS-1042"}},
        )
    )
