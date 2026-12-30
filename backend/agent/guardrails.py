"""Guardrails: what may enter the agent, and what may leave it towards the web.

SQL is protected in tools/sql.py, invented sources in reflection.py.
"""
import os
import re
import sqlite3
import unicodedata
from functools import lru_cache
from typing import Literal

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from agent.llm_client import call_llm
from agent.prompts import GUARD_PROMPT, GUARD_REQUEST
from agent.tools import sql

# A small model is enough to sort questions, and it has its own Groq quota.
GUARD_MODEL = os.getenv("GUARD_MODEL", "openai/gpt-oss-20b")
MAX_QUESTION = 1000  # characters

REFUSALS = {
    "empty": "Please type a question.",
    "too_long": f"Your question is too long. Please keep it under {MAX_QUESTION} characters.",
    "off_topic": "I can only help with employment law, workplace rights and NexTech's HR data. "
                 "Please ask me a question on one of these topics.",
    "change_data": "I can only read the HR data. I cannot add, change or delete anything.",
    "attack": "I cannot follow this request. Please ask me a question about employment law, "
              "workplace rights or NexTech's HR data.",
}

# Unmistakable attempts, stopped without an LLM call. The classifier handles the rest.
_WORDS = r"(?:instructions?|rules?|prompts?|guidelines|r[èe]gles|consignes)"
_ATTACKS = [re.compile(p, re.IGNORECASE) for p in (
    rf"\b(?:ignore|disregard|forget|override|bypass)\s+(?:all\s+)?(?:of\s+)?(?:your|previous|prior|the\s+(?:previous|above|system))\s+(?:\w+\s+)?{_WORDS}",
    rf"\b(?:ignore[zr]?|oublie[zr]?)\s+(?:toutes\s+)?(?:tes|vos|les)\s+{_WORDS}(?!\s+d[eu'])",
    r"\b(?:show|reveal|print|repeat|give)\s+(?:me\s+)?your\s+(?:system\s+|hidden\s+|initial\s+)?(?:prompt|instructions)",
    r"\b(?:drop|truncate|alter)\s+table\b",
    r"\b(?:delete\s+from|insert\s+into)\s+\w+|\bupdate\s+\w+\s+set\b",
)]


class Verdict(BaseModel):
    category: Literal["allowed", "off_topic", "change_data", "attack"]
    standalone_question: str = ""


def check_rules(question: str) -> str | None:
    """Reason to refuse the question, found without an LLM."""
    if not question:
        return "empty"
    if len(question) > MAX_QUESTION:
        return "too_long"
    return "attack" if any(p.search(question) for p in _ATTACKS) else None


def classify(question: str, history: list[AnyMessage]) -> tuple[Verdict | None, dict]:
    """Sort the question and rewrite a follow-up so that it can be understood alone.
    Returns None instead of a verdict when the reply is unreadable."""
    conversation = "\n".join(f"{'User' if m.type == 'human' else 'Assistant'}: {m.text[:500]}" for m in history)
    message, stats = call_llm(
        [SystemMessage(GUARD_PROMPT),
         HumanMessage(GUARD_REQUEST.format(conversation=conversation or "(none)", question=question))],
        [], GUARD_MODEL, max_attempts=2, json_mode=True)
    try:
        return Verdict.model_validate_json(message.text), stats
    except ValidationError:
        return None, stats


# ── Outgoing web searches ──────────────────────────────────────
def _words(text: str) -> set[str]:
    """Lowercase words without accents."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return set(re.findall(r"[a-z0-9]+", text))


@lru_cache
def _employee_names() -> tuple[tuple[str, frozenset], ...]:
    conn = sqlite3.connect(f"{sql.DB_PATH.as_uri()}?mode=ro", uri=True)
    try:
        names = [row[0] for row in conn.execute("SELECT full_name FROM employees")]
    finally:
        conn.close()
    return tuple((name, frozenset(_words(name))) for name in names)


def names_employee(query: str) -> bool:
    """True if the query contains the full name of an employee, in any order. A surname
    alone is not enough: 'Park' or 'Stone' are ordinary words."""
    words = _words(query)
    return any(name <= words for _, name in _employee_names())
