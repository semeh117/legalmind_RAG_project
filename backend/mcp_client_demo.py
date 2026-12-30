"""Demonstration: a separate MCP client uses LegalMind's tools, without the agent or the app.

    python backend/mcp_client_demo.py
"""
import asyncio
import os
import sys

from mcp import Client, StdioServerParameters

SERVER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mcp_server.py")

CALLS = [
    ("query_hr_database", {"sql_query": "SELECT d.name, COUNT(*) AS employees FROM employees e "
                                        "JOIN departments d ON d.id = e.department_id "
                                        "WHERE e.status = 'active' GROUP BY d.id"}),
    ("query_hr_database", {"sql_query": "DELETE FROM employees"}),
    ("search_documents", {"query": "paid time off days per year"}),
]


async def main() -> None:
    async with Client(StdioServerParameters(command=sys.executable, args=[SERVER])) as client:
        print("Tools offered by the server:")
        for tool in (await client.list_tools()).tools:
            print(f"  - {tool.name}: {tool.description.splitlines()[0]}")
        for name, arguments in CALLS:
            result = await client.call_tool(name, arguments)
            text = result.content[0].text
            print(f"\n> {name} {arguments}\n{'REFUSED' if result.is_error else 'OK'}: {text[:500]}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
