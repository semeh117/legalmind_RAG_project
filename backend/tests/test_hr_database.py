"""Checks the HR data: integrity, and the cases planted against the contract's rules."""
import os
import sqlite3
import sys
from datetime import date, timedelta

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
from create_db import DB_PATH, create_database


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("db") / "hr.db")
    create_database(path)
    conn = sqlite3.connect(path)
    yield conn
    conn.close()


def names(db, sql):
    return {row[0] for row in db.execute(sql)}


def test_committed_database_matches_scripts(db):
    committed = sqlite3.connect(DB_PATH)
    try:
        assert list(committed.iterdump()) == list(db.iterdump())
    finally:
        committed.close()


def test_foreign_keys_are_valid(db):
    assert db.execute("PRAGMA foreign_key_check").fetchall() == []


def test_working_days_match_dates(db):
    for start, end, days in db.execute("SELECT start_date, end_date, working_days FROM leave_requests"):
        a, b = date.fromisoformat(start), date.fromisoformat(end)
        assert days == sum((a + timedelta(i)).weekday() < 5 for i in range((b - a).days + 1))


def test_leave_is_after_hire_and_never_overlaps(db):
    assert not db.execute("""SELECT l.id FROM leave_requests l JOIN employees e ON e.id = l.employee_id
                             WHERE l.start_date < e.hire_date""").fetchall()
    assert not db.execute("""SELECT a.id, b.id FROM leave_requests a JOIN leave_requests b
                             ON a.employee_id = b.employee_id AND a.id < b.id
                             AND a.start_date <= b.end_date AND b.start_date <= a.end_date""").fetchall()


PTO_2026 = """SELECT e.full_name FROM employees e JOIN leave_requests l ON l.employee_id = e.id
              WHERE l.leave_type = 'PTO' AND l.status = 'approved' AND l.start_date LIKE '2026%' {}
              GROUP BY e.id HAVING SUM(l.working_days) > 20"""


def test_pto_above_contract_limit(db):
    assert names(db, PTO_2026.format("AND e.job_title = 'Data Engineer'")) == {"Sofia Marchetti"}
    # trap: also above 20 days, but the Data Engineer contract does not apply to this job
    assert names(db, PTO_2026.format("")) == {"Sofia Marchetti", "Ravi Menon"}


def test_office_days_above_contract_limit(db):
    assert names(db, """SELECT full_name FROM employees WHERE job_title = 'Data Engineer'
                        AND status = 'active' AND office_days_per_month > 3""") == {"Nadia Kowalski"}


def test_salary_below_contract(db):
    assert names(db, """SELECT full_name FROM employees WHERE job_title = 'Data Engineer'
                        AND status = 'active' AND base_salary < 135000""") == {"Ethan Park"}


def test_data_covers_severance_and_age_questions(db):
    years = [r[0] for r in db.execute("""SELECT CAST(strftime('%Y', '2026-12-31') AS INT) - CAST(strftime('%Y', hire_date) AS INT)
                                         FROM employees WHERE job_title = 'Data Engineer'""")]
    assert 3 in years and 6 in years
    assert db.execute("""SELECT COUNT(*) FROM employees WHERE status = 'active'
                         AND birth_date <= '1986-12-31'""").fetchone()[0] >= 5
