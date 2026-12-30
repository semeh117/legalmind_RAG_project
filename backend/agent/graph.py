"""The agent graph: the LLM chooses a tool, reads the result, and repeats until it can answer.

    START -> guard -> agent <-> tools
               |      ^ |
               v      | v rejected drafts go back
            refuse   reflect -> finalize -> END

A draft rejected by the review goes back to the agent, which rewrites it or searches again.
"""
import time
from datetime import date
from functools import lru_cache

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from agent.citations import add_evidence, clean_draft, label, make_readable, remove_citations
from agent.guardrails import REFUSALS, check_rules, classify, names_employee
from agent.llm_client import AGENT_MODEL, MAX_ATTEMPTS, LLMUnavailable, call_llm
from agent.memory import get_checkpointer
from agent.prompts import AGENT_PROMPT, FORCED_ANSWER_PROMPT, SOURCE_NAMES
from agent.reflection import check_draft, make_feedback, review_draft, searches_text
from agent.state import (MAX_FRUITLESS, MAX_LLM_CALLS, MAX_REFLECTIONS, MAX_TOOL_CALLS, MAX_TURNS,
                         RECURSION_LIMIT, AgentState, initial_state)
from agent.tools import documents, web
from agent.tools.documents import search_documents
from agent.tools.sql import query_hr_database
from agent.tools.web import search_web

LEGAL_NOTICE = "General information, not legal advice."

TOOLS = {t.name: t for t in (search_documents, query_hr_database, search_web)}


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────
def _step(state: AgentState, node: str, action: str, **details) -> list[dict]:
    """The trace with one more step."""
    return state["trace"] + [{"step": len(state["trace"]) + 1, "node": node, "action": action, **details}]


def _add_metrics(state: AgentState, stats: dict) -> dict:
    return {**state["metrics"], **{k: state["metrics"][k] + v for k, v in stats.items()}}


def _sources_text(state: AgentState) -> str:
    return ", ".join(SOURCE_NAMES[n] for n in state["enabled_tools"])


def _fruitless_searches(trace: list[dict]) -> int:
    """Searches without result since the last useful one, or since the last review."""
    count = 0
    for t in reversed(trace):
        if t["node"] == "reflect" or t.get("items"):
            break
        count += t["node"] == "tools"
    return count


def _short(text: str, size: int = 300) -> str:
    text = " ".join(text.split())
    return text if len(text) <= size else text[:size] + "…"


def _render(found: dict, shown: list[dict], raw: str) -> str:
    """Tool result as the LLM reads it, with the evidence ids."""
    if not shown:
        return raw  # error or nothing found: the tool's own message
    if found["type"] == "sql":
        return "\n".join(f"[{i['id']}]\n{i['text']}" for i in shown)
    module = documents if found["type"] == "document" else web
    return module.format_evidence({**found, "items": shown})


# ─────────────────────────────────────────────────────────────
# Nodes
# ─────────────────────────────────────────────────────────────
def guard_node(state: AgentState) -> dict:
    """Refuse what the assistant must not answer, and make follow-up questions explicit."""
    if not state["use_guard"]:
        return {}
    reason = check_rules(state["question"])
    if reason:
        return {"blocked": reason, "trace": _step(state, "guard", f"refuses: {reason}", error=None)}
    history = state.get("messages", [])
    try:
        verdict, stats = classify(state["question"], history)
        error = None if verdict else "unreadable reply"
    except LLMUnavailable as e:
        verdict, stats, error = None, e.stats, str(e)
    update = {"metrics": _add_metrics(state, stats)}
    details = {"seconds": round(stats["llm_seconds"], 2), "tokens": stats["input_tokens"] + stats["output_tokens"],
               "error": error}
    if verdict is None:
        # Let the question pass: the rules found nothing, and the tools can only read.
        action = "classifier not available, question accepted"
    elif verdict.category != "allowed":
        update["blocked"] = verdict.category
        action = f"refuses: {verdict.category}"
    else:
        action = "accepts the question"
        rewritten = verdict.standalone_question.strip()
        if history and rewritten and rewritten != state["question"] and check_rules(rewritten) is None:
            update["question"] = rewritten
            details["result"] = f"Understood as: {rewritten}"
    return {**update, "trace": _step(state, "guard", action, **details)}


def refuse_node(state: AgentState) -> dict:
    """Fixed message. The refused question is not remembered."""
    return {"answer": REFUSALS[state["blocked"]]}


def agent_node(state: AgentState) -> dict:
    """The LLM asks for a tool or drafts the answer."""
    calls_left = MAX_LLM_CALLS - state["metrics"]["llm_calls"]
    forced = (state["tool_calls"] >= MAX_TOOL_CALLS or calls_left <= 1
              or _fruitless_searches(state["trace"]) >= MAX_FRUITLESS)
    system = SystemMessage(AGENT_PROMPT.format(
        today=state["today"], sources=_sources_text(state)))
    if forced:
        # A new conversation without tool calls: the model cannot ask for a tool again.
        evidence = "\n\n".join(f"[{e['id']}] {label(e)}\n{e['text']}" for e in state["evidence"]) or "(nothing was found)"
        messages = [system, HumanMessage(FORCED_ANSWER_PROMPT.format(
            evidence=evidence, question=state["question"], feedback=state["feedback"],
            searches=searches_text(state["trace"])))]
        tools = []
    else:
        messages = [system, *state.get("messages", []), HumanMessage(state["question"]), *state["working_messages"]]
        tools = [TOOLS[n] for n in state["enabled_tools"]]

    try:
        message, stats = call_llm(messages, tools, state["model"], max_attempts=max(1, min(MAX_ATTEMPTS, calls_left)))
    except LLMUnavailable as e:
        # After a rejected draft, an imperfect answer marked as unverified is better than none.
        fallback = {"draft": state["rejected_draft"]} if state["rejected_draft"] else {"error": str(e)}
        return {
            **fallback, "metrics": _add_metrics(state, e.stats),
            "trace": _step(state, "agent", "LLM call failed", error=str(e), seconds=round(e.stats["llm_seconds"], 2)),
        }
    update = {"metrics": _add_metrics(state, stats), "limit_reached": forced}
    cost = {"seconds": round(stats["llm_seconds"], 2), "tokens": stats["input_tokens"] + stats["output_tokens"], "error": None}
    if message.tool_calls and not forced:
        names = ", ".join(c["name"] for c in message.tool_calls)
        update["working_messages"] = state["working_messages"] + [message]
        update["trace"] = _step(state, "agent", f"chooses {names}", **cost)
    else:
        update["draft"] = clean_draft(message.text)
        action = "drafts the answer (limit reached)" if forced else "drafts the answer"
        update["trace"] = _step(state, "agent", action, result=_short(update["draft"]), **cost)
    return update


def tools_node(state: AgentState) -> dict:
    """Run the tools the LLM asked for. Every request gets a reply, even a refused one."""
    evidence, trace_state, count = state["evidence"], dict(state), state["tool_calls"]
    replies, tool_seconds = [], 0.0
    previous = {(c["name"], str(c["args"])) for m in state["working_messages"][:-1] for c in getattr(m, "tool_calls", [])}

    for call in state["working_messages"][-1].tool_calls:
        name, args = call["name"], call["args"]
        start, error, n_items, sent = time.perf_counter(), None, 0, args
        if count >= MAX_TOOL_CALLS:
            content = error = f"Not run: the limit of {MAX_TOOL_CALLS} searches is reached."
        elif name not in state["enabled_tools"]:
            content = error = f"Tool '{name}' is not available. Use: {', '.join(state['enabled_tools'])}."
            count += 1
        elif (name, str(args)) in previous:
            content = error = "You already ran exactly this search. Change it, or answer with what you have."
            count += 1
        elif name == "search_web" and names_employee(str(args)):
            content = error = "Blocked for privacy: an employee's name is never sent to the web. Search without " \
                              "any name, or tell the user that you cannot search the web about an employee."
            count += 1
        else:
            count += 1
            previous.add((name, str(args)))
            try:
                message = TOOLS[name].invoke({**call, "type": "tool_call"})
                found, error = message.artifact, message.artifact["error"]
                evidence, shown = add_evidence(evidence, found)
                content, n_items = _render(found, shown, message.content), len(shown)
            except Exception as e:  # wrong arguments, or a bug in a tool: the agent continues
                error = f"{type(e).__name__}: {_short(str(e), 200)}"
                content = f"The tool failed ({error}). Check the arguments or use another source."
        seconds = time.perf_counter() - start
        tool_seconds += seconds
        replies.append(ToolMessage(content, tool_call_id=call["id"], name=name))
        trace_state["trace"] = _step(
            trace_state, "tools", name, input=sent, result=_short(content), items=n_items,
            seconds=round(seconds, 2), error=error)

    return {
        "working_messages": state["working_messages"] + replies, "evidence": evidence, "tool_calls": count,
        "trace": trace_state["trace"], "metrics": _add_metrics(state, {"tool_seconds": tool_seconds}),
    }


def reflect_node(state: AgentState) -> dict:
    """Accept the draft, or send it back to the agent with the problems found."""
    draft, metrics = state["draft"], state["metrics"]
    if draft == state["rejected_draft"]:  # the LLM failed or repeated itself: no use reviewing again
        return {"verified": False}
    calls_left = MAX_LLM_CALLS - metrics["llm_calls"]
    problems, hint = check_draft(draft, state["evidence"], list(TOOLS)), ""
    details = {"error": None}

    if problems:
        action = "code checks reject the draft"
    elif state["reflections"] >= state["max_reflections"] or calls_left < 1:
        return {"verified": False if state["reflections"] else None,
                "trace": _step(state, "reflect", "no review left, keeps the draft", error=None)}
    else:
        try:
            review, stats = review_draft(
                state["question"], draft, state["evidence"], state["trace"], _sources_text(state),
                state["today"], state["model"], max_attempts=min(MAX_ATTEMPTS, calls_left))
        except LLMUnavailable as e:
            review, stats, details["error"] = None, e.stats, str(e)
        metrics = _add_metrics(state, stats)
        calls_left = MAX_LLM_CALLS - metrics["llm_calls"]
        details |= {"seconds": round(stats["llm_seconds"], 2), "tokens": stats["input_tokens"] + stats["output_tokens"]}
        if review is None:  # the critic failed: do not punish the answer for it
            return {"metrics": metrics, "verified": None,
                    "trace": _step(state, "reflect", "review not available, keeps the draft", **details)}
        if review.accepted:
            return {"metrics": metrics, "verified": True,
                    "trace": _step(state, "reflect", "accepts the draft", **details)}
        problems, hint, action = review.problems, review.search_hint, "rejects the draft"

    details["result"] = _short(" ".join(problems) + (f" Search: {hint}" if hint else ""), 600)
    trace = _step(state, "reflect", action, **details)
    if state["reflections"] >= state["max_reflections"] or calls_left < 1:
        return {"metrics": metrics, "verified": False, "trace": trace}
    feedback = make_feedback(problems, hint)
    return {
        "metrics": metrics, "trace": trace, "feedback": feedback, "reflections": state["reflections"] + 1,
        "rejected_draft": draft, "draft": "",
        "working_messages": state["working_messages"] + [AIMessage(draft), HumanMessage(feedback)],
    }


def finalize_node(state: AgentState) -> dict:
    """Readable citations, sources used, and memory of the exchange."""
    if state["error"]:
        return {"answer": f"The assistant could not finish: {state['error']}. Please try again later.", "sources": []}
    answer, sources = make_readable(state["draft"], state["evidence"])
    exchange = [HumanMessage(state["user_question"]), AIMessage(remove_citations(state["draft"]))]
    return {
        "answer": answer, "sources": sources,
        "notice": LEGAL_NOTICE if any(s["type"] != "sql" for s in sources) else "",
        "messages": (state.get("messages", []) + exchange)[-2 * MAX_TURNS:],
    }


def after_guard(state: AgentState) -> str:
    return "refuse" if state["blocked"] else "agent"


def after_agent(state: AgentState) -> str:
    if state["error"]:
        return "finalize"
    if not state["draft"]:
        return "tools"
    return "reflect" if state["max_reflections"] else "finalize"


def after_reflect(state: AgentState) -> str:
    return "finalize" if state["draft"] else "agent"


def build_graph(checkpointer=None):
    graph = StateGraph(AgentState)
    graph.add_node("guard", guard_node)
    graph.add_node("refuse", refuse_node)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)
    graph.add_node("reflect", reflect_node)
    graph.add_node("finalize", finalize_node)
    graph.add_edge(START, "guard")
    graph.add_conditional_edges("guard", after_guard, ["agent", "refuse"])
    graph.add_edge("refuse", END)
    graph.add_conditional_edges("agent", after_agent, ["tools", "reflect", "finalize"])
    graph.add_conditional_edges("reflect", after_reflect, ["agent", "finalize"])
    graph.add_edge("tools", "agent")
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer)


@lru_cache
def _graph(with_memory: bool):
    return build_graph(get_checkpointer() if with_memory else None)


def run_agent(question: str, enabled_tools: list[str] | None = None, model: str = AGENT_MODEL,
              today: str | None = None, max_reflections: int = MAX_REFLECTIONS, use_guard: bool = True,
              thread_id: str | None = None) -> AgentState:
    """Answer one question. `enabled_tools` restricts the sources (documents only, for example);
    `today` can be fixed so that evaluation answers do not change with the date;
    `thread_id` identifies a conversation to remember (none: the question stands alone)."""
    names = list(TOOLS) if enabled_tools is None else [n for n in TOOLS if n in enabled_tools]
    if not names:
        raise ValueError(f"Choose at least one tool among: {', '.join(TOOLS)}")
    start = time.perf_counter()
    config = {"recursion_limit": RECURSION_LIMIT}
    options = {}
    if thread_id:
        config["configurable"] = {"thread_id": thread_id}
        options["durability"] = "exit"  # save once, at the end, not after every step
    state = _graph(bool(thread_id)).invoke(
        initial_state(question.strip(), names, model, today or date.today().isoformat(), max_reflections, use_guard),
        config, **options)
    elapsed = time.perf_counter() - start
    state["metrics"]["total_seconds"] = elapsed - state["metrics"]["wait_seconds"]
    return state
