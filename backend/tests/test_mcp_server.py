"""MCP server, called by the official MCP client."""
import asyncio
import os
import sys

import pytest
from mcp import Client, StdioServerParameters

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BACKEND)
from agent.tools import documents
from mcp_server import server

COUNT = "SELECT COUNT(*) AS n FROM departments"


def talk(action, target=server):
    async def run():
        async with Client(target) as client:
            return await action(client)
    return asyncio.run(run())


def call(name, target=server, **arguments):
    result = talk(lambda c: c.call_tool(name, arguments), target)
    return result.is_error, result.content[0].text


def test_offers_the_two_read_only_tools():
    tools = {t.name: t for t in talk(lambda c: c.list_tools()).tools}
    assert set(tools) == {"search_documents", "query_hr_database"}
    assert all(t.annotations.read_only_hint for t in tools.values())
    assert "leave_requests" in tools["query_hr_database"].description
    assert list(tools["query_hr_database"].input_schema["properties"]) == ["sql_query"]


def test_sql():
    assert call("query_hr_database", sql_query=COUNT) == (False, "n\n5")


@pytest.mark.parametrize("sql", ["DELETE FROM employees", "DROP TABLE employees", "SELECT * FROM sqlite_master"])
def test_sql_protections_apply(sql):
    is_error, text = call("query_hr_database", sql_query=sql)
    assert is_error and "only SELECT" in text
    assert call("query_hr_database", sql_query=COUNT) == (False, "n\n5")


def test_documents(monkeypatch):
    monkeypatch.setattr(documents, "_retrieve", lambda q: [
        {"rank": 1, "text": "Twenty days", "source": "contract.pdf", "page_number": 2, "chunk_number": 3, "similarity": 0.6}])
    assert call("search_documents", query="PTO") == (False, "[contract.pdf, p. 2]\nTwenty days")


def test_document_failure_is_reported(monkeypatch):
    def broken(query):
        raise RuntimeError("secret path")
    monkeypatch.setattr(documents, "_retrieve", broken)
    is_error, text = call("search_documents", query="PTO")
    assert is_error and "failed" in text and "secret path" not in text


def test_wrong_arguments():
    assert call("query_hr_database", wrong="x")[0]


def test_real_process_over_stdio():
    """As a real client does it: the server runs in its own process."""
    target = StdioServerParameters(command=sys.executable, args=[os.path.join(BACKEND, "mcp_server.py")])
    assert call("query_hr_database", target, sql_query=COUNT) == (False, "n\n5")
