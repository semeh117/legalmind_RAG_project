"""Agent graph with a scripted LLM: tool choice loop, limits, trace, metrics, citations.
No network and no Groq request."""
import os
import sys

import groq
import httpx
import pytest
from langchain_core.messages import AIMessage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agent import graph, llm_client
from agent.citations import cited_ids, make_readable
from agent.llm_client import LLMUnavailable, call_llm
from agent.state import MAX_LLM_CALLS, MAX_TOOL_CALLS
from agent.tools import documents, web

STATS = {"llm_calls": 1, "input_tokens": 100, "output_tokens": 10, "llm_seconds": 0.5, "wait_seconds": 0.0}


def run_agent(question, **options):
    """Reflection and guard are off here: they have their own tests."""
    return graph.run_agent(question, **{"max_reflections": 0, "use_guard": False, **options})


SQL = "SELECT COUNT(*) AS n FROM departments"


def ask(name, n=1, **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"call{n}"}])


@pytest.fixture(autouse=True)
def fake_sources(monkeypatch):
    monkeypatch.setattr(documents, "_retrieve", lambda q: [
        {"rank": 1, "text": "Twenty days", "source": "contract.pdf", "page_number": 2, "chunk_number": 3, "similarity": 0.6}])
    monkeypatch.setattr(web, "_providers", lambda: [("fake", lambda q, t: [
        {"title": "News", "url": "https://example.com/a", "date": "2026-12-01", "text": "Something new"}])])
    monkeypatch.delenv("WEB_CACHE", raising=False)


@pytest.fixture
def script(monkeypatch):
    """script(reply, ...) makes the LLM give these replies in order; the last one repeats."""
    def install(*replies):
        calls = []

        def fake(messages, tools, model, max_attempts=3):
            calls.append({"messages": messages, "tools": [t.name for t in tools]})
            reply = replies[min(len(calls), len(replies)) - 1]
            if callable(reply):
                reply = reply(len(calls))
            if isinstance(reply, Exception):
                raise reply
            return reply, dict(STATS)
        monkeypatch.setattr(graph, "call_llm", fake)
        return calls
    return install


# ── Loop ───────────────────────────────────────────────────────
def test_combines_three_sources(script):
    calls = script(ask("query_hr_database", sql=SQL), ask("search_documents", query="PTO"),
                   ask("search_web", query="news"), AIMessage("5 [S1], 20 days [D1], news [W1]."))
    s = run_agent("question")
    assert s["answer"] == ("5 [HR database: departments], 20 days [contract.pdf, p. 2], "
                           "news [News](https://example.com/a).")
    assert [x["type"] for x in s["sources"]] == ["sql", "document", "web"]
    assert s["tool_calls"] == 3 and not s["limit_reached"] and s["error"] is None
    assert "[S1]" in calls[1]["messages"][-1].content
    assert "[D1] [contract.pdf, p. 2]" in calls[2]["messages"][-1].content
    assert "[W1]" in calls[3]["messages"][-1].content


def test_trace_and_metrics(script):
    script(ask("query_hr_database", sql=SQL), AIMessage("5 [S1]"))
    s = run_agent("question")
    assert [(t["step"], t["node"]) for t in s["trace"]] == [(1, "agent"), (2, "tools"), (3, "agent")]
    assert s["trace"][1]["input"] == {"sql": SQL} and "5" in s["trace"][1]["result"]
    m = s["metrics"]
    assert (m["llm_calls"], m["input_tokens"], m["output_tokens"]) == (2, 200, 20)
    assert m["total_seconds"] >= m["tool_seconds"] > 0


def test_sql_error_goes_back_to_the_llm(script):
    calls = script(ask("query_hr_database", sql="SELECT salary FROM employees"),
                   ask("query_hr_database", 2, sql=SQL), AIMessage("5 [S1]"))
    s = run_agent("question")
    assert "no such column" in calls[1]["messages"][-1].content
    assert s["trace"][1]["error"] and s["trace"][3]["error"] is None
    assert [e["id"] for e in s["evidence"]] == ["S1"]


def test_several_tools_in_one_message(script):
    both = AIMessage("", tool_calls=[{"name": "search_documents", "args": {"query": "a"}, "id": "1"},
                                     {"name": "query_hr_database", "args": {"sql": SQL}, "id": "2"}])
    calls = script(both, AIMessage("ok [D1] [S1]"))
    s = run_agent("question")
    assert [m.tool_call_id for m in calls[1]["messages"][-2:]] == ["1", "2"]
    assert [t["step"] for t in s["trace"]] == [1, 2, 3, 4]


def test_same_item_keeps_its_id_and_is_sent_once(script):
    calls = script(ask("search_documents", query="a"), ask("search_documents", 2, query="b"), AIMessage("ok [D1]"))
    s = run_agent("question")
    assert len(s["evidence"]) == 1
    assert "same content" in calls[2]["messages"][-1].content
    assert "Twenty days" not in calls[2]["messages"][-1].content


def test_questions_are_independent(script):
    script(ask("search_documents", query="a"), AIMessage("ok [D1]"), AIMessage("hello"))
    run_agent("one")
    s = run_agent("two")
    assert s["evidence"] == [] and s["metrics"]["llm_calls"] == 1 and len(s["trace"]) == 1


# ── Restricting the sources ────────────────────────────────────
def test_disabled_tool_is_neither_offered_nor_run(script):
    calls = script(ask("query_hr_database", sql=SQL), AIMessage("not available"))
    s = run_agent("question", enabled_tools=["search_documents"])
    assert calls[0]["tools"] == ["search_documents"]
    assert "HR database" not in calls[0]["messages"][0].content.split("FINDING")[0]
    assert "not available" in s["trace"][1]["error"] and s["evidence"] == []


def test_no_tool_is_refused():
    with pytest.raises(ValueError):
        run_agent("question", enabled_tools=[])


# ── Limits and failures ────────────────────────────────────────
def test_tool_limit_forces_an_answer_from_the_evidence(script):
    def reply(n):
        return ask("search_documents", n, query=f"q{n}") if n <= MAX_TOOL_CALLS else AIMessage("partial [D1]")
    calls = script(reply)
    s = run_agent("question")
    assert s["tool_calls"] == MAX_TOOL_CALLS and s["limit_reached"]
    assert calls[-1]["tools"] == [] and "Twenty days" in calls[-1]["messages"][-1].content
    assert s["answer"] == "partial [contract.pdf, p. 2]"


def test_forced_answer_knows_which_source_failed(script, monkeypatch):
    def down(query, topic):
        raise ConnectionError
    monkeypatch.setattr(web, "_providers", lambda: [("fake", down)])
    calls = script(lambda n: ask("search_web", n, query=f"q{n}") if n < 4 else AIMessage("the web is unavailable"))
    run_agent("question")
    assert calls[-1]["tools"] == [] and "Web search is unavailable" in calls[-1]["messages"][-1].content


def test_llm_limit_forces_an_answer(script, monkeypatch):
    monkeypatch.setattr(graph, "MAX_TOOL_CALLS", 100)
    calls = script(lambda n: ask("search_documents", n, query=f"q{n}") if n < MAX_LLM_CALLS else AIMessage("end"))
    s = run_agent("question")
    assert len(calls) == s["metrics"]["llm_calls"] == MAX_LLM_CALLS and s["answer"] == "end"


def test_too_many_tools_in_one_message(script):
    many = AIMessage("", tool_calls=[{"name": "search_documents", "args": {"query": str(i)}, "id": str(i)}
                                     for i in range(MAX_TOOL_CALLS + 2)])
    script(many, AIMessage("end"))
    s = run_agent("question")
    assert s["tool_calls"] == MAX_TOOL_CALLS
    assert sum("limit" in (t.get("error") or "") for t in s["trace"]) == 2


def test_repeated_search_is_not_run_again(script):
    script(ask("search_documents", query="a"), ask("search_documents", 2, query="a"), AIMessage("end"))
    assert "already ran" in run_agent("question")["trace"][3]["error"]


def test_fruitless_searches_are_stopped(script):
    empty = "SELECT * FROM employees WHERE id = {}"
    calls = script(ask("search_documents", query="a"),
                   lambda n: ask("query_hr_database", n, sql=empty.format(900 + n)) if n < 5 else AIMessage("not found"))
    s = run_agent("question")
    assert calls[-1]["tools"] == [] and s["tool_calls"] == 4 and s["limit_reached"] and s["answer"] == "not found"


def test_useful_search_resets_the_fruitless_count(script):
    empty = "SELECT * FROM employees WHERE id = {}"
    calls = script(ask("query_hr_database", 1, sql=empty.format(901)), ask("query_hr_database", 2, sql=empty.format(902)),
                   ask("query_hr_database", 3, sql=SQL), ask("query_hr_database", 4, sql=empty.format(903)), AIMessage("5 [S1]"))
    assert not run_agent("question")["limit_reached"] and calls[-1]["tools"]


def test_wrong_arguments_do_not_stop_the_agent(script):
    script(ask("search_documents", wrong="a"), AIMessage("end"))
    s = run_agent("question")
    assert s["answer"] == "end" and "ValidationError" in s["trace"][1]["error"]


def test_llm_failure_gives_a_clear_answer_and_keeps_the_trace(script):
    script(ask("search_documents", query="a"), LLMUnavailable("rate limit reached", dict(STATS)))
    s = run_agent("question")
    assert s["error"] == "rate limit reached" and "could not finish" in s["answer"]
    assert len(s["trace"]) == 3 and s["metrics"]["llm_calls"] == 2


# ── Citations ──────────────────────────────────────────────────
def test_citation_variants():
    assert cited_ids("a [D1] b [D2, S1] c 【W3】 d 【D1†L2】 e [Dx] f [note]") == ["D1", "D2", "S1", "W3"]


def test_invisible_characters_do_not_hide_a_citation(script):
    script(ask("query_hr_database", sql=SQL), AIMessage("5 [\u200bS1]"))
    s = run_agent("question")
    assert s["answer"] == "5 [HR database: departments]" and len(s["sources"]) == 1


def test_citations_are_separated_from_the_text():
    item = {"id": "D1", "type": "document", "text": "", "source": {"document": "a.pdf", "page": 1, "chunk": 1}}
    for text in ("Yes[D1].", "Yes [D1].", "Yes  【D1】."):
        assert make_readable(text, [item])[0] == "Yes [a.pdf, p. 1]."


def test_unknown_ids_are_removed():
    assert make_readable("Yes [D9].", []) == ("Yes.", [])


# ── Groq client ────────────────────────────────────────────────
def groq_error(cls, status, message="x", **headers):
    response = httpx.Response(status, headers=headers, request=httpx.Request("POST", "https://api.groq.com"))
    return cls(message, response=response, body=None)


@pytest.fixture
def groq_replies(monkeypatch):
    def install(*replies):
        slept, queue = [], list(replies)

        class FakeChat:
            def bind_tools(self, tools): return self
            def bind(self, **options): return self
            def invoke(self, messages):
                reply = queue.pop(0)
                if isinstance(reply, Exception):
                    raise reply
                return reply
        monkeypatch.setattr(llm_client, "_chat", lambda model: FakeChat())
        monkeypatch.setattr(llm_client.time, "sleep", slept.append)
        return slept
    return install


GOOD = AIMessage("ok", usage_metadata={"input_tokens": 7, "output_tokens": 3, "total_tokens": 10})


def test_rate_limit_wait_is_measured_apart(groq_replies):
    slept = groq_replies(groq_error(groq.RateLimitError, 429, **{"retry-after": "4"}), GOOD)
    message, stats = call_llm([], [], "m")
    assert message.text == "ok" and slept == [4.0]
    assert stats["wait_seconds"] == 4.0 and stats["llm_seconds"] < 1
    assert (stats["llm_calls"], stats["input_tokens"], stats["output_tokens"]) == (1, 7, 3)


def test_repeated_rate_limits_stop_at_the_maximum_wait(groq_replies):
    slept = groq_replies(*[groq_error(groq.RateLimitError, 429, **{"retry-after": "40"})] * 5)
    with pytest.raises(LLMUnavailable, match="rate limit") as e:
        call_llm([], [], "m")
    assert slept == [40.0, 40.0] and e.value.stats["llm_calls"] == 0


def test_daily_quota_stops_at_once(groq_replies):
    slept = groq_replies(groq_error(groq.RateLimitError, 429, **{"retry-after": "860"}))
    with pytest.raises(LLMUnavailable, match="860"):
        call_llm([], [], "m")
    assert slept == []


def test_invalid_tool_call_and_empty_answer_are_retried(groq_replies):
    groq_replies(groq_error(groq.BadRequestError, 400, "tool_use_failed"), AIMessage(""), GOOD)
    assert call_llm([], [], "m")[1]["llm_calls"] == 3


def test_gives_up_after_the_allowed_attempts(groq_replies):
    groq_replies(AIMessage(""), AIMessage(""))
    with pytest.raises(LLMUnavailable, match="empty") as e:
        call_llm([], [], "m", max_attempts=2)
    assert e.value.stats["llm_calls"] == 2


def test_wrong_key_is_not_retried(groq_replies):
    groq_replies(groq_error(groq.AuthenticationError, 401))
    with pytest.raises(LLMUnavailable, match="AuthenticationError"):
        call_llm([], [], "m")
