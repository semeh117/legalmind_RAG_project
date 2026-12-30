"""Web tool with fake providers: no network, no Tavily credit."""
import os
import sys

import httpx
import pytest
from ddgs.exceptions import DDGSException

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agent.tools import web
from agent.tools.web import MAX_EXTRACT, search_web


def result(n=1, **changes):
    return {"title": f"Title {n}", "url": f"https://example.com/{n}", "date": None, "text": f"Text {n}", **changes}


def fail(query, topic):
    raise httpx.ConnectError("secret-key in message")


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test")
    monkeypatch.delenv("WEB_CACHE", raising=False)
    monkeypatch.setattr(web, "_tavily", fail)
    monkeypatch.setattr(web, "_duckduckgo", fail)


def call(query="eeoc news", **args):
    return search_web.invoke({"type": "tool_call", "id": "1", "name": "search_web", "args": {"query": query, **args}})


def test_results_carry_title_link_and_date(monkeypatch):
    monkeypatch.setattr(web, "_tavily", lambda q, t: [result(date="2026-12-01")])
    msg = call()
    assert "[Title 1](https://example.com/1) - 2026-12-01\nText 1" in msg.content
    assert "untrusted" in msg.content
    assert msg.artifact["provider"] == "tavily"
    assert msg.artifact["items"][0]["source"]["url"] == "https://example.com/1"


@pytest.mark.parametrize("tavily", [fail, lambda q, t: []])
def test_falls_back_to_duckduckgo(monkeypatch, tavily):
    monkeypatch.setattr(web, "_tavily", tavily)
    monkeypatch.setattr(web, "_duckduckgo", lambda q, t: [result()])
    assert call().artifact["provider"] == "duckduckgo"


def test_works_without_a_key(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "")
    monkeypatch.setattr(web, "_duckduckgo", lambda q, t: [result()])
    msg = call()
    assert msg.artifact["provider"] == "duckduckgo" and msg.artifact["failures"] == []


def test_total_failure_is_reported_without_details():
    msg = call()
    assert "unavailable" in msg.content and msg.artifact["error"]
    assert "secret-key" not in msg.content + str(msg.artifact)


def test_no_result_is_not_an_error(monkeypatch):
    monkeypatch.setattr(web, "_tavily", lambda q, t: [])
    monkeypatch.setattr(web, "_duckduckgo", lambda q, t: [])
    msg = call()
    assert "No web result" in msg.content and msg.artifact["error"] is None


def test_unusable_results_are_removed_and_long_ones_cut(monkeypatch):
    monkeypatch.setattr(web, "_tavily", lambda q, t: [
        result(1, text="x" * 5000), result(1), result(2, url="javascript:alert(1)"), result(3, text=None), result(4, title=None)])
    items = call().artifact["items"]
    assert [i["source"]["url"] for i in items] == ["https://example.com/1", "https://example.com/4"]
    assert len(items[0]["text"]) == MAX_EXTRACT
    assert items[1]["source"]["title"] == "https://example.com/4"


def test_topic_and_query_reach_the_provider(monkeypatch):
    seen = []
    monkeypatch.setattr(web, "_tavily", lambda q, t: seen.append((q, t)) or [result()])
    call("  age \n discrimination ", topic="news")
    assert seen == [("age discrimination", "news")]


def test_empty_query():
    assert "empty" in call("  ").content


def test_cache_replays_results_but_never_failures(monkeypatch, tmp_path):
    monkeypatch.setenv("WEB_CACHE", str(tmp_path / "cache.json"))
    assert call().artifact["error"]
    monkeypatch.setattr(web, "_tavily", lambda q, t: [result()])
    first = call().artifact
    monkeypatch.setattr(web, "_tavily", fail)
    assert call("EEOC news").artifact == first
    assert call(topic="news").artifact["error"]


def test_tavily_request_and_response(monkeypatch):
    monkeypatch.undo()
    monkeypatch.setenv("TAVILY_API_KEY", "test")
    sent = {}

    def post(url, **kwargs):
        sent.update(kwargs, url=url)
        return httpx.Response(200, request=httpx.Request("POST", url), json={"results": [
            {"title": "T", "url": "https://a.com", "content": "C", "published_date": "2026-12-01"}]})
    monkeypatch.setattr(httpx, "post", post)
    assert web._tavily("q", "news") == [{"title": "T", "url": "https://a.com", "date": "2026-12-01", "text": "C"}]
    assert sent["headers"]["Authorization"] == "Bearer test" and sent["json"]["topic"] == "news"
    assert sent["json"]["time_range"] == "year"
    web._tavily("q", "general")
    assert "time_range" not in sent["json"]


@pytest.mark.parametrize("raw, expected", [
    ("Tue, 08 Dec 2026 00:00:00 GMT", "2026-12-08"), ("2026-10-26T13:46:00+00:00", "2026-10-26"),
    ("2026-12-01", "2026-12-01"), ("yesterday", None), ("", None), (None, None),
])
def test_dates_are_normalized(raw, expected):
    assert web._iso_date(raw) == expected


def test_duckduckgo_no_results_exception(monkeypatch):
    monkeypatch.undo()

    class FakeDDGS:
        def __init__(self, **_): pass
        def text(self, *_, **__): raise DDGSException("No results found.")
    monkeypatch.setattr(web, "DDGS", FakeDDGS)
    assert web._duckduckgo("q", "general") == []
