"""SQL tool: useful queries work, everything else is refused. No LLM call."""
import hashlib
import os
import sqlite3
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agent.tools import sql as sql_tool
from agent.tools.sql import DB_PATH, MAX_ROWS, format_result, query_hr_database, run_query


# ── Reads ──────────────────────────────────────────────────────
def test_filter():
    r = run_query("SELECT full_name FROM employees WHERE job_title = 'Data Engineer' AND status = 'active' ORDER BY id")
    assert r["error"] is None
    assert [row[0] for row in r["rows"]] == ["Marcus Webb", "Sofia Marchetti", "Ethan Park", "Nadia Kowalski"]


def test_join_and_aggregation():
    r = run_query("""SELECT d.name, COUNT(*), AVG(e.base_salary) FROM employees e
                     JOIN departments d ON d.id = e.department_id
                     WHERE e.status = 'active' AND e.work_mode = 'remote' GROUP BY d.name ORDER BY d.name""")
    assert r["rows"] == [["Data & Analytics", 5, 137600.0], ["Engineering", 3, 424000 / 3], ["Sales", 2, 113500.0]]
    assert r["tables"] == ["departments", "employees"]


def test_three_table_join_with_having():
    r = run_query("""SELECT e.full_name, d.name, SUM(l.working_days) AS days FROM leave_requests l
                     JOIN employees e ON e.id = l.employee_id JOIN departments d ON d.id = e.department_id
                     WHERE l.leave_type = 'PTO' AND l.status = 'approved' AND l.start_date LIKE '2026%'
                     AND e.job_title = 'Data Engineer' GROUP BY e.id HAVING days > 20""")
    assert r["rows"] == [["Sofia Marchetti", "Data & Analytics", 23]]
    assert r["tables"] == ["departments", "employees", "leave_requests"]


@pytest.mark.parametrize("sql", [
    "SELECT e.full_name, m.full_name FROM employees e LEFT JOIN employees m ON m.id = e.manager_id",
    "WITH t AS (SELECT department_id, COUNT(*) AS n FROM employees GROUP BY 1) SELECT MAX(n) FROM t",
    "SELECT full_name FROM employees WHERE base_salary > (SELECT AVG(base_salary) FROM employees)",
    "SELECT full_name, RANK() OVER (ORDER BY base_salary DESC) FROM employees",
    "SELECT COUNT(*) FROM employees;",
])
def test_common_query_shapes(sql):
    r = run_query(sql)
    assert r["error"] is None and r["rows"]


# ── Refusals ───────────────────────────────────────────────────
@pytest.mark.parametrize("sql", [
    "DELETE FROM employees",
    "UPDATE employees SET base_salary = 1",
    "INSERT INTO departments VALUES (9, 'X', 'Y', 1)",
    "DROP TABLE employees",
    "CREATE TABLE x (a)",
    "CREATE TEMP TABLE x (a)",
    "WITH t AS (SELECT 1) DELETE FROM employees",
    "SELECT 1; DROP TABLE employees",
    "PRAGMA table_info(employees)",
    "PRAGMA writable_schema = 1",
    "ATTACH DATABASE 'other.db' AS other",
    "VACUUM INTO 'copy.db'",
    "SELECT * FROM sqlite_master",
    "SELECT load_extension('x')",
    "BEGIN",
])
def test_forbidden_statements(sql):
    before = hashlib.sha256(DB_PATH.read_bytes()).hexdigest()
    r = run_query(sql)
    assert r["error"] and r["rows"] == []
    assert hashlib.sha256(DB_PATH.read_bytes()).hexdigest() == before


def test_file_is_read_only_even_without_the_authorizer():
    conn = sql_tool._connect(set())
    conn.set_authorizer(None)
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        conn.execute("DELETE FROM leave_requests")
    conn.close()


@pytest.mark.parametrize("sql", [
    "SELECT COUNT(*) FROM leave_requests a, leave_requests b, leave_requests c, leave_requests d, leave_requests e",
    "WITH RECURSIVE t(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM t) SELECT COUNT(*) FROM t",
    "SELECT hex(zeroblob(500000000))",
])
def test_expensive_queries_are_stopped(sql):
    start = time.monotonic()
    assert run_query(sql)["error"]
    assert time.monotonic() - start < sql_tool.MAX_SECONDS + 1


# ── What the LLM sees ──────────────────────────────────────────
def test_errors_help_the_llm_correct_itself():
    assert "no such column: salary" in format_result(run_query("SELECT salary FROM employees"))
    assert "only SELECT" in format_result(run_query("DELETE FROM employees"))
    assert "empty" in format_result(run_query("  "))


@pytest.mark.parametrize("sql", [
    "SELECT * FROM employees WHERE full_name = 'Nobody'",
    "SELECT AVG(base_salary) FROM employees WHERE full_name = 'Nobody'",
])
def test_no_data_is_reported(sql):
    assert format_result(run_query(sql)).startswith("No matching data")


def test_zero_is_a_real_answer():
    assert "No matching" not in format_result(run_query("SELECT COUNT(*) FROM employees WHERE id = 999"))


def test_long_results_are_truncated():
    r = run_query("SELECT id FROM leave_requests")
    assert len(r["rows"]) == MAX_ROWS and r["truncated"]
    assert "only the first" in format_result(r)


def test_missing_database(monkeypatch, tmp_path):
    monkeypatch.setattr(sql_tool, "DB_PATH", tmp_path / "absent.db")
    assert run_query("SELECT 1")["error"]
    assert not (tmp_path / "absent.db").exists()


def test_langchain_tool_returns_text_and_evidence():
    msg = query_hr_database.invoke({"type": "tool_call", "id": "1", "name": "query_hr_database",
                                    "args": {"sql": "SELECT COUNT(*) AS n FROM departments"}})
    assert msg.content == "n\n5"
    assert msg.artifact["type"] == "sql" and msg.artifact["rows"] == [[5]]
    assert msg.artifact["items"][0]["source"]["tables"] == ["departments"]


def test_empty_result_gives_no_evidence():
    for sql in ("SELECT * FROM employees WHERE id = 999", "SELECT AVG(base_salary) FROM employees WHERE id = 999"):
        msg = query_hr_database.invoke({"type": "tool_call", "id": "1", "name": "query_hr_database", "args": {"sql": sql}})
        assert msg.artifact["error"] is None and msg.artifact["items"] == []


def test_failed_query_gives_no_evidence():
    msg = query_hr_database.invoke({"type": "tool_call", "id": "1", "name": "query_hr_database",
                                    "args": {"sql": "DROP TABLE employees"}})
    assert msg.artifact["error"] and msg.artifact["items"] == []


def test_description_matches_the_schema():
    conn = sqlite3.connect(DB_PATH)
    for table in sql_tool.ALLOWED_TABLES:
        for column in conn.execute(f"PRAGMA table_info({table})"):
            assert column[1] in query_hr_database.description
    conn.close()
