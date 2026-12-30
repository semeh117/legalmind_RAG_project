"""MCP server: gives the document and SQL tools of the agent to any MCP client.

    python backend/mcp_server.py        (the client starts it and talks over stdin/stdout)

Same functions as the agent, so the same protections: SQL stays read-only. The web tool is
not exposed: it would let any client spend the project's Tavily credits.
"""
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from agent.tools import documents, sql

server = MCPServer(
    "legalmind",
    title="LegalMind",
    instructions="Employment documents and the (fictional) HR database of NexTech Analytics Corp. "
                 "Use search_documents for rules and contract terms, query_hr_database for facts about staff.",
    log_level="WARNING",
)
READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)


@server.tool(description=documents.search_documents.description, annotations=READ_ONLY, structured_output=False)
def search_documents(query: str) -> str:
    evidence = documents.search(query)
    text = documents.format_evidence(evidence)
    if evidence["error"]:
        raise ToolError(text)
    return text


@server.tool(description=sql.query_hr_database.description, annotations=READ_ONLY, structured_output=False)
def query_hr_database(sql_query: str) -> str:
    result = sql.run_query(sql_query)
    text = sql.format_result(result)
    if result["error"]:
        raise ToolError(text)
    return text


if __name__ == "__main__":
    server.run("stdio")
