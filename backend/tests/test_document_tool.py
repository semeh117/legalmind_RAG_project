"""Document tool. The retriever is replaced by a fake, except in the last test."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agent.tools import documents
from agent.tools.documents import search_documents


def call(query):
    return search_documents.invoke({"type": "tool_call", "id": "1", "name": "search_documents", "args": {"query": query}})


def chunk(similarity):
    return {"rank": 1, "text": "Twenty days", "source": "contract.pdf", "page_number": 2, "chunk_number": 3,
            "similarity": similarity}


def test_excerpts_carry_document_and_page(monkeypatch):
    monkeypatch.setattr(documents, "_retrieve", lambda q: [chunk(0.6)])
    msg = call("PTO")
    assert msg.content == "[contract.pdf, p. 2]\nTwenty days"
    assert msg.artifact["type"] == "document" and msg.artifact["error"] is None
    assert msg.artifact["items"][0]["source"] == {"document": "contract.pdf", "page": 2, "chunk": 3, "similarity": 0.6}


def test_weak_match_suggests_rephrasing_but_keeps_excerpts(monkeypatch):
    monkeypatch.setattr(documents, "_retrieve", lambda q: [chunk(0.1)])
    msg = call("pizza")
    assert msg.content.startswith("Weak match") and "Twenty days" in msg.content


def test_failure_is_reported_not_raised(monkeypatch):
    def broken(q):
        raise RuntimeError("index corrupted")
    monkeypatch.setattr(documents, "_retrieve", broken)
    msg = call("PTO")
    assert "failed" in msg.content and msg.artifact["error"] and msg.artifact["items"] == []


@pytest.mark.parametrize("query", ["", "   "])
def test_empty_query(query):
    assert "empty" in call(query).content


def test_same_chunks_as_the_classic_rag():
    """Real index: the tool returns exactly what the classic RAG retrieves."""
    from retrieval import collection, retrieve
    if not collection.count():
        pytest.skip("corpus not indexed: start the backend once")
    question = "How many days of Paid Time Off is the employee entitled to per year?"
    expected = [(c["source"], c["page_number"], c["chunk_number"], c["text"]) for c in retrieve(question)]
    got = [(i["source"]["document"], i["source"]["page"], i["source"]["chunk"], i["text"])
           for i in call(question).artifact["items"]]
    assert got == expected and len(got) == 4
