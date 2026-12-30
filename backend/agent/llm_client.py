"""Calls to Groq: retries, and what each call costs (tokens, time, rate-limit wait)."""
import os
import time
from functools import lru_cache

import groq
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, AnyMessage
from langchain_groq import ChatGroq

load_dotenv()
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".env"))

# Same model and settings as the classic RAG (llm.py), so that both can be compared.
# AGENT_MODEL lets development runs use a model with its own quota.
AGENT_MODEL = os.getenv("AGENT_MODEL", "openai/gpt-oss-120b")
TEMPERATURE = 0.1
MAX_TOKENS = 2000

MAX_ATTEMPTS = 3
MAX_WAIT = 90.0  # seconds; a longer wait means the daily quota is used up


class LLMUnavailable(Exception):
    """The LLM could not answer. `stats` keeps the cost of the failed attempts."""

    def __init__(self, reason: str, stats: dict):
        super().__init__(reason)
        self.stats = stats


@lru_cache
def _chat(model: str) -> ChatGroq:
    # max_retries=0: retries are made here, so that waiting time is measured
    return ChatGroq(model=model, temperature=TEMPERATURE, max_tokens=MAX_TOKENS, max_retries=0, timeout=60)


def _retry_after(error: groq.RateLimitError) -> float:
    try:
        return float(error.response.headers["retry-after"])
    except (KeyError, ValueError):
        return 10.0


def call_llm(messages: list[AnyMessage], tools: list, model: str, max_attempts: int = MAX_ATTEMPTS,
             json_mode: bool = False) -> tuple[AIMessage, dict]:
    """One LLM step. Returns the message and its stats; raises LLMUnavailable."""
    stats = {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0, "llm_seconds": 0.0, "wait_seconds": 0.0}
    llm = _chat(model).bind_tools(tools) if tools else _chat(model)
    if json_mode:
        llm = llm.bind(response_format={"type": "json_object"})
    reason = "no attempt left"
    while stats["llm_calls"] < max_attempts:
        stats["llm_calls"] += 1
        start = time.perf_counter()
        pause = 0.0
        try:
            message = llm.invoke(messages)
            usage = message.usage_metadata or {}
            stats["input_tokens"] += usage.get("input_tokens", 0)
            stats["output_tokens"] += usage.get("output_tokens", 0)
            if message.tool_calls or message.text.strip():
                return message, stats
            reason = "empty answer"  # the reasoning used up the token budget
        except groq.RateLimitError as e:
            # Refused before the model ran: not an LLM call. Bounded by MAX_WAIT instead.
            stats["llm_calls"] -= 1
            pause = max(_retry_after(e), 1.0)
            if stats["wait_seconds"] + pause > MAX_WAIT:
                raise LLMUnavailable(f"rate limit reached, retry in {pause:.0f} s", stats) from e
        except groq.BadRequestError as e:
            # The model wrote an invalid tool call or invalid JSON: another try usually works.
            if not any(word in str(e).lower() for word in ("tool", "json")):
                raise LLMUnavailable("request refused by Groq", stats) from e
            reason = "invalid tool call or JSON"
        except (groq.APIConnectionError, groq.InternalServerError) as e:
            reason = type(e).__name__
            pause = 1.0
        except groq.APIError as e:  # wrong key, unknown model...: retrying is useless
            raise LLMUnavailable(type(e).__name__, stats) from e
        finally:
            stats["llm_seconds"] += time.perf_counter() - start
        if pause and stats["llm_calls"] < max_attempts:
            time.sleep(pause)
            stats["wait_seconds"] += pause
    raise LLMUnavailable(reason, stats)
