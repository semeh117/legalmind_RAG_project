"""Compliance agent: checks one written rule against the data of every employee it covers.

    START -> search -> plan -> check -> END
               ^        ^ |      |
               |        | v      |   a wrong plan, or a first "not checkable", goes back to the LLM
               +--------+--------+

The LLM reads the clause and writes the SQL. The code verifies its plan, then compares the
values with the limit itself: no verdict is ever decided by the LLM.
"""
import re
import time
from datetime import date
from functools import lru_cache
from typing import Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ValidationError

from agent.citations import add_evidence, clean_draft
from agent.guardrails import REFUSALS, check_rules
from agent.llm_client import AGENT_MODEL, LLMUnavailable, call_llm
from agent.prompts import COMPLIANCE_PROMPT, COMPLIANCE_REQUEST
from agent.state import Metrics
from agent.tools import documents, sql

# Rules of the corpus that the HR database can verify
DEFAULT_RULES = [
    "Annual base salary",
    "Paid time off (PTO) days taken per calendar year",
    "Office visits: days per month",
]
MAX_PLANS = 3  # LLM calls per rule, format errors excluded

OPERATORS = {
    "at_least": lambda value, limit: value >= limit,
    "at_most": lambda value, limit: value <= limit,
    "equal": lambda value, limit: value == limit,
}


class Plan(BaseModel):
    """What the LLM must return."""
    action: Literal["check", "search_again", "not_checkable"]
    reason: str = ""
    search_query: str = ""
    clause_id: str = ""
    quote: str = ""
    job_title: str = ""
    comparison: Literal["at_least", "at_most", "equal"] | None = None
    limit: float | None = None
    unit: str = ""
    sql: str = ""


class AuditState(TypedDict):
    rule: str
    model: str
    today: str
    year: int           # calendar year checked by the yearly rules
    search_query: str
    evidence: list[dict]
    plan: Plan | None
    plans: int
    problems: list[str]
    trace: list[dict]
    metrics: Metrics
    status: str         # "" while running, then "checked", "not_checkable" or "failed"
    reason: str         # why there is no verdict
    results: list[dict]
    doubted: bool       # a first "not_checkable" was sent back for a second look


def _step(state: AuditState, node: str, action: str, **details) -> list[dict]:
    return state["trace"] + [{"step": len(state["trace"]) + 1, "node": node, "action": action, "error": None, **details}]


def _add(metrics: Metrics, stats: dict) -> Metrics:
    return {**metrics, **{k: metrics[k] + v for k, v in stats.items()}}


# ─────────────────────────────────────────────────────────────
# Verification of the plan, in code
# ─────────────────────────────────────────────────────────────
def _plain(text: str) -> str:
    return re.sub(r"\W+", " ", text.replace("’", "'")).lower().strip()


def _numbers(text: str) -> set[float]:
    return {float(n.replace(",", "")) for n in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text)}


def covered_employees(job_title: str) -> set[str]:
    """Active staff with this job, read independently of the SQL written by the LLM."""
    title = job_title.replace("'", "''")
    rows = sql.run_query(f"SELECT full_name FROM employees WHERE status = 'active' AND job_title = '{title}'")["rows"]
    return {name for (name,) in rows}


def leave_years() -> list[int]:
    """Years with leave data, latest first."""
    rows = sql.run_query("SELECT DISTINCT CAST(substr(start_date, 1, 4) AS INTEGER) FROM leave_requests")["rows"]
    return sorted((year for (year,) in rows), reverse=True)


def verify_plan(plan: Plan, evidence: list[dict], year: int) -> tuple[list[str], dict | None]:
    """Problems of the plan, and the result of its query when it could run."""
    problems = []
    clause = next((e for e in evidence if e["id"] == plan.clause_id.strip("[] ")), None)
    if clause is None:
        problems.append(f"clause_id '{plan.clause_id}' does not exist.")
    else:
        if not plan.quote.strip() or _plain(plan.quote) not in _plain(clause["text"]):
            problems.append("The quote is not in the excerpt: copy it word for word.")
        scope = _plain(clause["source"]["document"].replace("_", " ") + " " + clause["text"])
        if not plan.job_title or _plain(plan.job_title) not in scope:
            problems.append(f"The document of this clause does not cover the job '{plan.job_title}'. "
                            "Use the job it covers, or answer not_checkable.")
    if plan.comparison is None or plan.limit is None:
        problems.append("comparison and limit are required.")
    elif plan.limit not in _numbers(plan.quote):
        problems.append(f"The limit {plan.limit:g} is not written in the quote.")
    elif {plan.limit, plan.limit / 100} & _numbers(plan.sql):
        # e.g. 0.15 * base_salary for a 15% bonus: a value made from the rule, not a fact about the employee
        problems.append("The query contains the limit itself. The value must be measured from the data only. "
                        "If no column measures it, answer not_checkable.")

    result = sql.run_query(plan.sql)
    if result["error"]:
        return problems + [f"The query failed. {result['error']}"], result
    if len(result["columns"]) != 2:
        return problems + ["The query must return exactly 2 columns: full_name and value."], result
    if "leave_requests" in result["tables"] and "'approved'" not in plan.sql:
        problems.append("Leave taken means leave_requests.status = 'approved'.")
    if "leave_requests" in result["tables"] and str(year) not in plan.sql:
        problems.append(f"The query must count the leave of the year {year}.")
    names = [row[0] for row in result["rows"]]
    expected = covered_employees(plan.job_title)
    if not expected:
        problems.append(f"No active employee has the job title '{plan.job_title}'.")
    elif sorted(map(str, names)) != sorted(expected):
        problems.append(f"The query must return each of the {len(expected)} active employees with this job exactly "
                        f"once, even those without leave (LEFT JOIN). It returned {len(names)} row(s).")
    if not all(isinstance(row[1], (int, float)) for row in result["rows"]):
        problems.append("Every value must be a number: use COALESCE(..., 0) for employees without any row.")
    return problems, result


# ─────────────────────────────────────────────────────────────
# Nodes
# ─────────────────────────────────────────────────────────────
def search_node(state: AuditState) -> dict:
    start = time.perf_counter()
    found = documents.search(state["search_query"])
    evidence, shown = add_evidence(state["evidence"], found)
    seconds = time.perf_counter() - start
    update = {
        "evidence": evidence, "metrics": _add(state["metrics"], {"tool_seconds": seconds}),
        "trace": _step(state, "tools", "search_documents", input={"query": state["search_query"]},
                       result=f"{len(shown)} excerpts", error=found["error"], seconds=round(seconds, 2)),
    }
    if found["error"]:
        update |= {"status": "failed", "reason": found["error"]}
    return update


def plan_node(state: AuditState) -> dict:
    """The LLM finds the clause and translates it into a limit and a query."""
    excerpts = "\n\n".join(f"[{e['id']}] {e['source']['document']}, p. {e['source']['page']}\n{e['text']}"
                           for e in state["evidence"])
    feedback = ""
    if state["problems"]:
        previous = state["plan"].model_dump_json() if state["plan"] else "(unreadable)"
        feedback = (f"YOUR PREVIOUS REPLY:\n{previous}\n\nIT WAS REFUSED:\n"
                    + "\n".join(f"- {p}" for p in state["problems"]) + "\nCorrect it.")
    try:
        message, stats = call_llm(
            [SystemMessage(COMPLIANCE_PROMPT.format(today=state["today"], year=state["year"], database=sql.query_hr_database.description)),
             HumanMessage(COMPLIANCE_REQUEST.format(rule=state["rule"], excerpts=excerpts, feedback=feedback))],
            [], state["model"], json_mode=True)
    except LLMUnavailable as e:
        return {"status": "failed", "reason": f"The LLM is not available: {e}.", "metrics": _add(state["metrics"], e.stats),
                "trace": _step(state, "agent", "LLM call failed", error=str(e))}
    cost = {"seconds": round(stats["llm_seconds"], 2), "tokens": stats["input_tokens"] + stats["output_tokens"]}
    update = {"metrics": _add(state["metrics"], stats), "plans": state["plans"] + 1}
    try:
        plan = Plan.model_validate_json(message.text)
        plan.quote = clean_draft(plan.quote)
    except ValidationError as e:
        fields = ", ".join(str(x["loc"][0]) if x["loc"] else "JSON" for x in e.errors())
        return {**update, "plan": None, "problems": [f"Unreadable reply, check: {fields}."],
                "trace": _step(state, "agent", "unreadable plan", error=fields, **cost)}
    update |= {"plan": plan, "problems": [],
               "trace": _step(state, "agent", {"check": "plans the check", "search_again": "asks for another search",
                                               "not_checkable": "cannot check this rule"}[plan.action],
                              result=plan.reason, **cost)}
    if plan.action == "not_checkable" and not state["doubted"] and update["plans"] < MAX_PLANS:
        # Giving up too early would hide a violation: ask once to look again.
        update |= {"doubted": True, "problems": [
            "Look again before giving up. Does an excerpt give a number for this topic (an amount to pay, a number of "
            "days, a maximum)? Does a database column record it? If both are true, plan the check. If the clause is "
            "missing, use search_again. Otherwise confirm not_checkable."]}
    elif plan.action == "not_checkable":
        update |= {"status": "not_checkable", "reason": plan.reason or "The sources do not allow this check."}
    elif plan.action == "search_again":
        update["search_query"] = plan.search_query.strip() or state["rule"]
    return update


def check_node(state: AuditState) -> dict:
    """Verify the plan, then compare each value with the limit."""
    plan, start = state["plan"], time.perf_counter()
    problems, result = verify_plan(plan, state["evidence"], state["year"])
    seconds = time.perf_counter() - start
    update = {"metrics": _add(state["metrics"], {"tool_seconds": seconds}), "problems": problems}
    details = {"input": {"sql": plan.sql}, "seconds": round(seconds, 2)}
    if problems:
        return {**update, "trace": _step(state, "check", "refuses the plan", error=" ".join(problems), **details)}
    respects = OPERATORS[plan.comparison]
    results = [{"employee": name, "value": value, "compliant": respects(value, plan.limit),
                "difference": round(value - plan.limit, 2)} for name, value in result["rows"]]
    results.sort(key=lambda r: (r["compliant"], r["employee"]))
    violations = sum(not r["compliant"] for r in results)
    return {**update, "status": "checked", "results": results,
            "trace": _step(state, "check", "compares each employee with the limit",
                           result=f"{violations} of {len(results)} do not respect the rule", **details)}


# ─────────────────────────────────────────────────────────────
# Graph
# ─────────────────────────────────────────────────────────────
def _retry(state: AuditState) -> str:
    return "plan" if state["plans"] < MAX_PLANS else END


def after_search(state: AuditState) -> str:
    return END if state["status"] else "plan"


def after_plan(state: AuditState) -> str:
    if state["status"]:
        return END
    if state["plan"] is None or state["plan"].action == "not_checkable":  # unreadable, or to be confirmed
        return _retry(state)
    if state["plan"].action == "search_again":
        return "search" if state["plans"] < MAX_PLANS else END
    return "check"


def after_check(state: AuditState) -> str:
    return END if state["status"] else _retry(state)


@lru_cache
def build_audit_graph():
    graph = StateGraph(AuditState)
    graph.add_node("search", search_node)
    graph.add_node("plan", plan_node)
    graph.add_node("check", check_node)
    graph.add_edge(START, "search")
    graph.add_conditional_edges("search", after_search, ["plan", END])
    graph.add_conditional_edges("plan", after_plan, ["search", "plan", "check", END])
    graph.add_conditional_edges("check", after_check, ["plan", END])
    return graph.compile()


def audit_rule(rule: str, model: str = AGENT_MODEL, today: str | None = None,
               year: int | None = None) -> dict:
    """Check one rule. `year` is the year of the yearly rules; by default the latest one with leave data, because
    the current year has none in its first days and everybody would look compliant.
    `status` is "checked", "not_checkable", "refused" or "failed"; only "checked" has verdicts."""
    rule, start = rule.strip(), time.perf_counter()
    metrics = Metrics(llm_calls=0, input_tokens=0, output_tokens=0, llm_seconds=0.0,
                      tool_seconds=0.0, wait_seconds=0.0, total_seconds=0.0)
    report = {"rule": rule, "status": "refused", "reason": "", "clause": None, "results": [], "trace": [], "metrics": metrics}
    blocked = check_rules(rule)
    if blocked:
        return {**report, "reason": REFUSALS[blocked]}

    state = build_audit_graph().invoke(AuditState(
        rule=rule, model=model, today=today or date.today().isoformat(), year=year or leave_years()[0], search_query=rule, evidence=[], plan=None,
        plans=0, problems=[], trace=[], metrics=metrics, status="", reason="", results=[], doubted=False))
    metrics = state["metrics"]
    metrics["total_seconds"] = time.perf_counter() - start - metrics["wait_seconds"]
    report |= {"status": state["status"] or "failed", "reason": state["reason"], "trace": state["trace"], "metrics": metrics}
    if not state["status"]:
        report["reason"] = f"No reliable check after {MAX_PLANS} attempts. " + " ".join(state["problems"])
    if state["status"] == "checked":
        plan = state["plan"]
        source = next(e for e in state["evidence"] if e["id"] == plan.clause_id.strip("[] "))["source"]
        report |= {
            "clause": {"document": source["document"], "page": source["page"], "quote": plan.quote},
            "job_title": plan.job_title, "comparison": plan.comparison, "limit": plan.limit, "unit": plan.unit,
            "sql": plan.sql, "results": state["results"],
            "year": state["year"] if "leave_requests" in plan.sql else None,  # None: the rule is not yearly
        }
    return report
