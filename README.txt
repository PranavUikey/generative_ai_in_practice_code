Generative AI in Practice - code collected from the book PDFs
=============================================================

Run:   pip install -r requirements.txt
       pytest                          (offline tests)
       python labs/lab11_agent/lab.py  (any lab's demo)
Live:  pip install -r requirements-live.txt, copy .env.example, set the two
       variables, then run from this folder:  PYTHONPATH=. python live/11_gemini_agent.py

WHAT IS IN HERE AND WHERE IT CAME FROM
--------------------------------------
labs/lab05 ... lab15   Exact reference solutions from Appendix B of
                       Chapters 5-15, extracted from the PDFs. Each file was
                       checked against the PDF text (identical apart from
                       whitespace and the repair of lines the PDF had wrapped)
                       and parses as Python. Labs 5, 9, 11, 12 and 15 were run
                       and their output matches what the book prints. Labs 6
                       (FAISS/Chroma part), 7, 8, 10, 13 and 14 need libraries
                       that could not be installed where this was built, so
                       they are syntax-checked only: run their tests/demos on
                       your machine.
labs/lab01 ... lab04   RECONSTRUCTED. The Chapter 1-4 PDFs have no Appendix B,
                       so these were written from the chapter descriptions and
                       checked against the numbers printed in the chapters
                       (sampling tables, 124,318,464 parameters, BPE merges,
                       BLEU/ROUGE table, exercise answers). Function
                       signatures marked in the docstrings may differ from
                       your original lab files.
common/gemini_llm.py   RECONSTRUCTED (the book's Appendix D was not provided).
live/                  The "live code" and "Using a real model" listings from
                       the chapters. Scripts 09 and 13 contain a little glue
                       code I added around the book's snippet.
tests/                 Tests I wrote from the numbers and exercise answers in
                       the book. They are NOT the book's own pytest files.

NOT IN THE PDFS (so not in this zip)
------------------------------------
The book's own labs/*/test_*.py files, the starter versions of each lab with
NotImplementedError, Mini projects A-D, the final project, Appendix C
(project solutions) and Appendix D (Using the Gemini API). Send those and
they can be merged in.
