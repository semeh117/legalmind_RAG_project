"""SQL tool: read-only queries on the HR database.

The agent's LLM writes the SQL itself from the schema in the tool description. Safety
does not depend on the prompt: it is enforced here, on the database connection.
"""
import sqlite3
import time
from pathlib import Path

from langchain_core.tools import tool

from agent.tools.evidence import make_evidence

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "hr.db"
ALLOWED_TABLES = {"departments", "employees", "leave_requests"}
MAX_ROWS = 50
MAX_SECONDS = 2.0
MAX_VALUE_BYTES = 100_000  # stops queries that build huge strings in memory


def _connect(tables_read: set[str]) -> sqlite3.Connection:
    """Read-only connection; `tables_read` collects the tables the query touches."""
    conn = sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True)  # protection 1: read-only file

    def authorize(action, arg1, arg2, _database, _trigger):  # protection 2: allowlist
        if action == sqlite3.SQLITE_READ and arg1 in ALLOWED_TABLES:
            tables_read.add(arg1)
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION and arg2 != "load_extension":
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    conn.set_authorizer(authorize)
    conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_VALUE_BYTES)
    deadline = time.monotonic() + MAX_SECONDS  # protection 3: time limit
    conn.set_progress_handler(lambda: time.monotonic() > deadline, 1000)
    return conn


def _explain(error: Exception) -> str:
    """Error message the LLM can act on."""
    text = str(error)
    if "not authorized" in text or "prohibited" in text:
        return (f"Refused ({text}): only SELECT queries on "
                f"{', '.join(sorted(ALLOWED_TABLES))} are allowed.")
    if "interrupted" in text:
        return f"The query took more than {MAX_SECONDS:g} seconds. Simplify it."
    if "one statement" in text:
        return "Send one SELECT statement at a time."
    return f"SQL error: {text}. Correct the query using the schema."


def run_query(sql: str) -> dict:
    """Run one SELECT. Never raises for a bad query: the problem is in `error`."""
    tables: set[str] = set()
    result = {"query": sql.strip(), "columns": [], "rows": [], "tables": [],
              "truncated": False, "error": None}
    conn = None
    try:
        conn = _connect(tables)
        cursor = conn.execute(sql)
        if cursor.description is None:  # empty text or a comment
            result["error"] = "The query is empty. Send one SELECT statement."
            return result
        rows = cursor.fetchmany(MAX_ROWS + 1)
        result["columns"] = [c[0] for c in cursor.description]
        result["rows"] = [list(r) for r in rows[:MAX_ROWS]]
        result["truncated"] = len(rows) > MAX_ROWS
        result["tables"] = sorted(tables)
    except (sqlite3.Error, sqlite3.Warning, ValueError) as e:
        result["error"] = _explain(e)
    finally:
        if conn is not None:
            conn.close()
    return result


def has_data(result: dict) -> bool:
    """False without rows, and for an aggregate over nothing, which returns a row of NULLs."""
    return any(value is not None for row in result["rows"] for value in row)


def format_result(result: dict) -> str:
    """Text given to the LLM."""
    if result["error"]:
        return result["error"]
    if not has_data(result):
        return ("No matching data. Check the filters (exact names, dates, status values) "
                "and try another query, or report that the database has no such data.")
    lines = [" | ".join(result["columns"])]
    lines += [" | ".join("NULL" if v is None else str(v) for v in row) for row in result["rows"]]
    if result["truncated"]:
        lines.append(f"(only the first {MAX_ROWS} rows are shown: use COUNT, SUM or a filter)")
    return "\n".join(lines)


@tool("query_hr_database", response_format="content_and_artifact")
def query_hr_database(sql: str) -> tuple[str, dict]:
    """Query the HR database of NexTech Analytics Corp. with ONE read-only SQLite SELECT.
    Use it for facts about the company's own staff: headcount, salaries, hire dates, work mode, leave.

    Tables:
    departments(id, name, location, annual_budget)
      name: 'Engineering', 'Data & Analytics', 'Human Resources', 'Sales', 'Legal & Compliance'
    employees(id, full_name, birth_date, job_title, department_id -> departments.id,
              manager_id -> employees.id, hire_date, base_salary, work_mode, office_days_per_month, status)
      work_mode: 'remote', 'hybrid', 'on-site'; status: 'active', 'terminated'
      job_title: e.g. 'Data Engineer', 'Backend Developer', 'Account Executive'
      manager_id is NULL for some heads
    leave_requests(id, employee_id -> employees.id, leave_type, start_date, end_date, working_days, status)
      leave_type: 'PTO', 'sick', 'parental'; status: 'approved', 'pending', 'rejected'

    Rules:
    - Dates are 'YYYY-MM-DD' text; salaries and budgets are USD per year.
    - Current staff means employees.status = 'active'. Leave taken means leave_requests.status = 'approved'.
    - Age or years of service: count completed years, not just the difference between years.
    - For today's date, write the date given in the conversation, never 'now'.
    - Return names, not only ids. Compute totals in SQL.

    Examples:
    SELECT d.name, COUNT(*) AS n, ROUND(AVG(e.base_salary)) AS avg_salary FROM employees e
      JOIN departments d ON d.id = e.department_id WHERE e.status = 'active' GROUP BY d.id;
    SELECT e.full_name, SUM(l.working_days) AS days FROM employees e
      JOIN leave_requests l ON l.employee_id = e.id WHERE l.leave_type = 'PTO' AND l.status = 'approved'
      AND l.start_date BETWEEN '2026-01-01' AND '2026-12-31' GROUP BY e.id ORDER BY days DESC;
    """
    result = run_query(sql)
    text = format_result(result)
    items = []
    if has_data(result):
        items = [{"text": text, "source": {"query": result["query"], "tables": result["tables"]},
                  "table": {"columns": result["columns"], "rows": result["rows"]}}]
    return text, make_evidence("sql", result["query"], items, result["error"],
                               columns=result["columns"], rows=result["rows"], truncated=result["truncated"])
