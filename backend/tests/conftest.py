"""The tests never call Groq or Tavily. Fake keys let them run without a .env file, and
guarantee that a mistake cannot spend the real quota (.env does not replace existing variables)."""
import os

os.environ["GROQ_API_KEY"] = os.environ["TAVILY_API_KEY"] = "fake-key-for-tests"
