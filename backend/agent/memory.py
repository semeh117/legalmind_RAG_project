"""Conversation memory: a SQLite file that LangGraph writes after each answer."""
import os
import sqlite3
from functools import lru_cache

from langgraph.checkpoint.sqlite import SqliteSaver

MEMORY_PATH = os.getenv(
    "MEMORY_PATH", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "agent_memory.db"))


@lru_cache
def get_checkpointer() -> SqliteSaver:
    os.makedirs(os.path.dirname(os.path.abspath(MEMORY_PATH)), exist_ok=True)
    # FastAPI answers from several threads; SqliteSaver protects the connection with a lock.
    saver = SqliteSaver(sqlite3.connect(MEMORY_PATH, check_same_thread=False))
    saver.setup()
    return saver


def forget(thread_id: str) -> None:
    """Delete a conversation."""
    get_checkpointer().delete_thread(thread_id)
