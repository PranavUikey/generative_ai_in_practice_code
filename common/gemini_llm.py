"""Tiny Gemini helper used by the "Using a real model" sections.

RECONSTRUCTED: the book refers to `from common.gemini_llm import ask`
(its Appendix D was not among the PDFs). Reads GEMINI_API_KEY and
GEMINI_MODEL from the environment. Model names change often: take the
current one from Google's documentation.
"""
import os


def ask(prompt: str, system: str = None, temperature: float = 0.2,
        max_output_tokens: int = 400) -> str:
    """Send one prompt to Gemini and return the reply text."""
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("pip install google-genai") from exc
    model = os.environ.get("GEMINI_MODEL")
    if not model:
        raise RuntimeError("Set GEMINI_MODEL to a model name from the Gemini API docs")
    client = genai.Client()  # reads GEMINI_API_KEY
    config = types.GenerateContentConfig(
        system_instruction=system,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
    )
    reply = client.models.generate_content(model=model, contents=prompt, config=config)
    return reply.text or ""
