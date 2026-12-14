"""Lab 5: build the pieces of a prompt you can test."""

import json
import re

PLACEHOLDER = re.compile(r"\{(\w+)\}")
LABELS = ["complaint", "question", "praise"]

class MissingValue(KeyError):
    """A placeholder in the template had no value."""

class PromptTemplate:
    def __init__(self, text: str):
        self.text = text

    def fields(self) -> list[str]:
        """Placeholder names in order of first appearance."""
        return list(dict.fromkeys(PLACEHOLDER.findall(self.text)))

    def render(self, **values) -> str:
        missing = [n for n in self.fields() if n not in values]
        if missing:
            raise MissingValue(", ".join(missing))
        return PLACEHOLDER.sub(lambda m: str(values[m.group(1)]),
self.text)

def few_shot(instruction: str, examples: list, query: str) -> str:
    parts = [instruction]
    for text, label in examples:
        parts.append(f"Input: {text}\nOutput: {label}")
    parts.append(f"Input: {query}\nOutput:")
    return "\n\n".join(parts)

def extract_json(text: str) -> dict:
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("no json object")

def parse_label(raw: str):
    try:
        data = extract_json(raw)
    except ValueError:
        return None
    label, conf = data.get("label"), data.get("confidence")
    if label not in LABELS or isinstance(conf, bool):
        return None
    if not isinstance(conf, (int, float)) or not 0 <= conf <= 1:
        return None
    return {"label": label, "confidence": conf}

def run_prompt_tests(model, cases: list) -> list:
    failures = []
    for case in cases:
        reply = model(case["prompt"]).lower()
        missing = [
            w
            for w in case.get("must_contain", [])
            if w.lower() not in reply
        ]
        banned = [
            w
            for w in case.get("must_not_contain", [])
            if w.lower() in reply
        ]
        if missing or banned:
            failures.append(
                {"name": case["name"], "missing": missing, "banned":
banned}
            )
    return failures

def fake_model(prompt: str) -> str:
    """A scripted stand-in. It reads the last Input line for keywords."""
    last = prompt.rsplit("Input:", 1)[-1].lower()
    label = "question"
    if any(w in last for w in ("dirty", "broken", "rude", "refund")):
        label = "complaint"
    elif any(w in last for w in ("lovely", "great", "thank")):
        label = "praise"
    body = json.dumps({"label": label, "confidence": 0.9})
    return f"Sure! Here is the answer:\n```json\n{body}\n```"

if __name__ == "__main__":
    shots = [
        ("The room was dirty", "complaint"),
        ("Do you allow dogs?", "question"),

    ]
    prompt = few_shot("Label the message.", shots, "Lovely stay, thank you")
    print(prompt.splitlines()[-2:])
    print(parse_label(fake_model(prompt)))
    t = PromptTemplate("Hello {name}, booking {booking_id}. JSON: {}")
    print(t.fields(), t.render(name="Asha", booking_id=7))
