import os
from crewai import LLM
from labs.lab13_crewai.lab import CASES, build_crew, evaluate_crew, run_crew

os.environ.setdefault("GEMINI_API_KEY", "")  # set outside your code in real use
llm = LLM(model="gemini/gemini-2.5-flash", temperature=0)
print(evaluate_crew(llm, CASES))  # run the four cases five times and compare
