from common.gemini_llm import ask
from labs.lab05_prompts.lab import run_prompt_tests

# Use your own prompt-test cases (see Chapter 5 / Lab 5 for the format).
CASES = []

def baseline(prompt):
    return ask(prompt, system="Reply warmly in two lines.")

def candidate(prompt):
    raise NotImplementedError("call your fine-tuned model here")

for name, model in [("baseline", baseline), ("tuned", candidate)]:
    print(name, run_prompt_tests(model, CASES))
