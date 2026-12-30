"""Reflection with a scripted LLM: a bad draft is corrected, and loops always stop."""
import json
import os
import sys

import pytest
from langchain_core.messages import AIMessage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agent import graph, reflection
from agent.llm_client import LLMUnavailable
from agent.reflection import Review, _evidence_text, check_draft
from agent.state import MAX_LLM_CALLS, MAX_REFLECTIONS, MAX_TOOL_CALLS
from agent.tools import documents


def run_agent(question):
    return graph.run_agent(question, use_guard=False)


STATS = {"llm_calls": 1, "input_tokens": 100, "output_tokens": 10, "llm_seconds": 0.5, "wait_seconds": 0.0}
OK = {"supported": True, "complete": True}
WRONG = {"supported": False, "complete": True, "problems": ["'30 days' is not in D1"]}
MISSING = {"supported": True, "complete": False, "problems": ["bonus not answered"], "search_hint": "annual bonus"}


def ask(query, n=1):
    return AIMessage("", tool_calls=[{"name": "search_documents", "args": {"query": query}, "id": f"c{n}"}])


@pytest.fixture(autouse=True)
def fake_documents(monkeypatch):
    monkeypatch.setattr(documents, "_retrieve", lambda q: [
        {"rank": 1, "text": f"Text about {q}", "source": "contract.pdf", "page_number": 2, "chunk_number": q, "similarity": 0.6}])


@pytest.fixture
def script(monkeypatch):
    """script(agent=[...], critic=[...]): replies in order, the last one repeats."""
    def install(agent, critic):
        seen = {"agent": [], "critic": []}

        def play(who, replies):
            def fake(messages, tools, model, max_attempts=3, json_mode=False):
                seen[who].append(messages)
                reply = replies[min(len(seen[who]), len(replies)) - 1]
                if callable(reply):
                    reply = reply(len(seen[who]))
                if isinstance(reply, Exception):
                    raise reply
                if isinstance(reply, dict):
                    reply = AIMessage(json.dumps(reply))
                return (AIMessage(reply) if isinstance(reply, str) else reply), dict(STATS)
            return fake
        monkeypatch.setattr(graph, "call_llm", play("agent", agent))
        monkeypatch.setattr(reflection, "call_llm", play("critic", critic))
        return seen
    return install


def actions(state):
    return [t["action"] for t in state["trace"]]


# ── The critic's verdict ───────────────────────────────────────
def test_good_draft_is_accepted(script):
    script([ask("PTO"), "20 days [D1]"], [OK])
    s = run_agent("q")
    assert s["verified"] is True and s["reflections"] == 0
    assert s["answer"] == "20 days [contract.pdf, p. 2]"
    assert s["metrics"]["llm_calls"] == 3  # the critic's cost is counted
    assert actions(s)[-1] == "accepts the draft"


def test_bad_draft_is_rewritten(script):
    seen = script([ask("PTO"), "30 days [D1]", "20 days [D1]"], [WRONG, OK])
    s = run_agent("q")
    assert s["answer"].startswith("20 days") and s["verified"] is True and s["reflections"] == 1
    feedback = seen["agent"][2][-1].content
    assert "'30 days' is not in D1" in feedback
    assert seen["agent"][2][-2].content == "30 days [D1]"


def test_missing_information_triggers_a_new_search(script):
    seen = script([ask("PTO"), "20 days [D1]", ask("annual bonus", 2), "20 days [D1], 15% [D2]"], [MISSING, OK])
    s = run_agent("q")
    assert "annual bonus" in seen["agent"][2][-1].content
    assert s["tool_calls"] == 2 and [x["id"] for x in s["sources"]] == ["D1", "D2"] and s["verified"]


def test_critic_sees_question_searches_evidence_and_draft(script):
    seen = script([ask("PTO"), "20 days [D1]"], [OK])
    run_agent("How many days?")
    request = seen["critic"][0][-1].content
    for part in ("How many days?", "search_documents", "[D1] [contract.pdf, p. 2]", "Text about PTO", "20 days [D1]"):
        assert part in request


# ── Loops always stop ──────────────────────────────────────────
def test_stops_after_the_maximum_of_rejections(script):
    seen = script([ask("PTO"), lambda n: f"wrong {n} [D1]"], [WRONG])
    s = run_agent("q")
    assert s["reflections"] == MAX_REFLECTIONS and len(seen["critic"]) == MAX_REFLECTIONS
    assert s["answer"].startswith("wrong 4") and s["verified"] is False


def test_repeated_draft_is_not_reviewed_twice(script):
    seen = script([ask("PTO"), "same [D1]"], [WRONG])
    s = run_agent("q")
    assert len(seen["critic"]) == 1 and s["verified"] is False and s["answer"].startswith("same")


def test_worst_case_respects_every_limit(script):
    """The agent searches at every occasion and the critic always wants more."""
    def agent(n):
        return f"draft {n} [D1]" if n in (3, 5) or n > 6 else ask(f"q{n}", n)
    script([agent], [MISSING])
    s = run_agent("q")
    assert s["metrics"]["llm_calls"] <= MAX_LLM_CALLS and s["tool_calls"] <= MAX_TOOL_CALLS
    assert s["answer"] and s["verified"] is False


def test_forced_answer_receives_the_feedback(script, monkeypatch):
    monkeypatch.setattr(graph, "MAX_TOOL_CALLS", 1)
    seen = script([ask("PTO"), "30 days [D1]", "20 days [D1]"], [WRONG, OK])
    assert run_agent("q")["verified"] is True
    assert "'30 days' is not in D1" in seen["agent"][2][-1].content


# ── Failures ───────────────────────────────────────────────────
@pytest.mark.parametrize("critic", [LLMUnavailable("rate limit", dict(STATS)), "not json", '{"supported": "maybe"}'])
def test_broken_critic_keeps_the_answer_but_does_not_call_it_verified(script, critic):
    script([ask("PTO"), "20 days [D1]"], [critic])
    s = run_agent("q")
    assert s["answer"].startswith("20 days") and s["verified"] is None and s["error"] is None


def test_llm_failure_after_a_rejection_keeps_the_draft_as_unverified(script):
    script([ask("PTO"), "30 days [D1]", LLMUnavailable("rate limit", dict(STATS))], [WRONG])
    s = run_agent("q")
    assert s["answer"].startswith("30 days") and s["verified"] is False and s["error"] is None


# ── Code checks ────────────────────────────────────────────────
WEB = [{"id": "W1", "type": "web", "text": "t", "source": {"title": "T", "url": "https://a.com/x", "date": None}}]


@pytest.mark.parametrize("draft, n_problems", [
    ("Fine [W1].", 0), ("See https://a.com/x.", 0), ("Nothing was found.", 0),
    ("Invented [W7].", 1), ("See https://fake.com/y [W1].", 1), ("Text [search_web].", 1), ("Text【search_web】.", 1),
])
def test_check_draft(draft, n_problems):
    assert len(check_draft(draft, WEB, ["search_web"])) == n_problems


def test_invented_citation_is_sent_back_without_calling_the_critic(script):
    seen = script([ask("PTO"), "20 days [D9]", "20 days [D1]"], [OK])
    s = run_agent("q")
    assert len(seen["critic"]) == 1 and "D9" in seen["agent"][2][-1].content and s["verified"] is True


def test_uncited_evidence_is_shortened_only_when_something_is_cited():
    evidence = [{**WEB[0], "text": "a" * 500}, {**WEB[0], "id": "W2", "text": "b" * 500}]
    assert "a" * 500 in _evidence_text("x [W1]", evidence) and "b" * 500 not in _evidence_text("x [W1]", evidence)
    assert "b" * 500 in _evidence_text("nothing found", evidence)


def test_review_needs_both_criteria():
    assert not Review(supported=True, complete=False).accepted
    assert not Review(supported=False, complete=True).accepted
