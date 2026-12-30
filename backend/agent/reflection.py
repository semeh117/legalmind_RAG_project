"""Reflection: check a draft before it reaches the user.

1. check_draft: free checks in code (invented sources).
2. review_draft: an LLM critic compares the draft with the evidence.
"""
import re

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from agent.citations import cited_ids, label
from agent.llm_client import call_llm
from agent.prompts import CRITIC_PROMPT, CRITIC_REQUEST, FEEDBACK_PROMPT

UNCITED_EXTRACT = 200  # characters shown to the critic for evidence the draft does not cite


class Review(BaseModel):
    supported: bool        # every claim is backed by the evidence
    complete: bool         # every part of the question is answered, or honestly reported missing
    problems: list[str] = []
    search_hint: str = ""  # a better search, when information is missing

    @property
    def accepted(self) -> bool:
        return self.supported and self.complete


def check_draft(draft: str, evidence: list[dict], tool_names: list[str]) -> list[str]:
    """Problems that code can prove, without paying for an LLM call."""
    problems = []
    unknown = [i for i in cited_ids(draft) if i not in {e["id"] for e in evidence}]
    if unknown:
        problems.append(f"These cited ids do not exist: {', '.join(unknown)}.")
    known_urls = {e["source"]["url"].rstrip("/") for e in evidence if e["type"] == "web"}
    urls = {u.rstrip(".,;:/*") for u in re.findall(r"https?://[^\s)\]>\"】]+", draft)}
    if urls - known_urls:
        problems.append(f"These links were not returned by any search: {', '.join(sorted(urls - known_urls))}.")
    if any(re.search(rf"[\[【(][^\]】)]*{name}", draft) for name in tool_names):
        problems.append("A tool name is used as a source. Cite evidence ids such as D1 instead.")
    return problems


def _evidence_text(draft: str, evidence: list[dict]) -> str:
    """Cited items in full, the others shortened. All in full when nothing is cited,
    so the critic can tell whether 'not found' is true."""
    cited = cited_ids(draft)
    blocks = []
    for e in evidence:
        text = e["text"]
        if cited and e["id"] not in cited and len(text) > UNCITED_EXTRACT:
            text = text[:UNCITED_EXTRACT] + "… (shortened, not cited)"
        query = f"\nSQL: {e['source']['query']}" if e["type"] == "sql" else ""
        blocks.append(f"[{e['id']}] {label(e)}{query}\n{text}")
    return "\n\n".join(blocks) or "(none)"


def searches_text(trace: list[dict]) -> str:
    """What was searched, and what failed."""
    lines = [f"- {t['action']} {t['input']}: " + (t["error"] or f"{t['items']} item(s)")
             for t in trace if t["node"] == "tools"]
    return "\n".join(lines) or "(none)"


def review_draft(question: str, draft: str, evidence: list[dict], trace: list[dict], sources: str,
                 today: str, model: str, max_attempts: int) -> tuple[Review | None, dict]:
    """Ask the critic. Returns None instead of a review when its reply is unreadable.
    Raises LLMUnavailable like any LLM call."""
    message, stats = call_llm(
        [SystemMessage(CRITIC_PROMPT.format(today=today, sources=sources)),
         HumanMessage(CRITIC_REQUEST.format(question=question, searches=searches_text(trace),
                                            evidence=_evidence_text(draft, evidence), draft=draft))],
        [], model, max_attempts=max_attempts, json_mode=True)
    try:
        return Review.model_validate_json(message.text), stats
    except ValidationError:
        return None, stats


def make_feedback(problems: list[str], search_hint: str = "") -> str:
    """Message sent back to the agent after a rejection."""
    action = (f"Search again before answering. Suggestion: {search_hint}" if search_hint
              else "Correct the answer from the evidence you have, or search again if something is missing.")
    return FEEDBACK_PROMPT.format(problems="\n".join(f"- {p}" for p in problems) or "- The answer is not good enough.",
                                  action=action)
