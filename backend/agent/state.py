"""State of the agent graph and its limits."""
from typing import TypedDict

from langchain_core.messages import AnyMessage

MAX_TOOL_CALLS = 6    # per question
MAX_FRUITLESS = 3     # searches in a row that bring nothing
MAX_LLM_CALLS = 10    # per question, failed attempts included, rate-limit refusals excluded
MAX_TURNS = 5         # past questions and answers remembered
MAX_REFLECTIONS = 2   # rejected drafts per question
RECURSION_LIMIT = 40  # LangGraph's own safety net, never reached if the limits above work


class Metrics(TypedDict):
    llm_calls: int
    input_tokens: int
    output_tokens: int
    llm_seconds: float
    tool_seconds: float
    wait_seconds: float   # spent waiting for Groq's rate limit, not part of the answer time
    total_seconds: float  # whole question, without wait_seconds


class AgentState(TypedDict):
    messages: list[AnyMessage]          # memory: past questions and answers. The only field kept between questions
    user_question: str                  # as typed
    question: str                       # understandable without the conversation
    use_guard: bool
    blocked: str | None                 # why the question was refused
    notice: str                         # shown under answers that explain a rule
    enabled_tools: list[str]
    model: str
    today: str
    working_messages: list[AnyMessage]  # tool calls and results of this question
    evidence: list[dict]                # items found: {"id", "type", "text", "source"}
    trace: list[dict]                   # what happened, in order
    metrics: Metrics
    tool_calls: int
    max_reflections: int                # 0 switches reflection off
    reflections: int                    # drafts rejected so far
    feedback: str                       # what the last review asked for
    rejected_draft: str                 # kept in case no better one can be written
    verified: bool | None               # True: accepted by the critic, False: still had problems, None: not reviewed
    draft: str                          # answer citing evidence ids: "... [D1]"
    answer: str                         # answer shown to the user, with readable citations
    sources: list[dict]                 # evidence items the answer cites
    limit_reached: bool
    error: str | None


def initial_state(question: str, enabled_tools: list[str], model: str, today: str,
                  max_reflections: int = MAX_REFLECTIONS, use_guard: bool = True) -> AgentState:
    """Everything here is reset for each new question. `messages` is absent on purpose:
    LangGraph keeps the value saved for the conversation."""
    return AgentState(
        user_question=question, question=question, use_guard=use_guard, blocked=None, notice="", enabled_tools=enabled_tools, model=model, today=today,
        working_messages=[], evidence=[], trace=[],
        metrics=Metrics(llm_calls=0, input_tokens=0, output_tokens=0, llm_seconds=0.0,
                        tool_seconds=0.0, wait_seconds=0.0, total_seconds=0.0),
        tool_calls=0, max_reflections=max_reflections, reflections=0, feedback="", rejected_draft="",
        verified=None, draft="", answer="", sources=[], limit_reached=False, error=None,
    )
