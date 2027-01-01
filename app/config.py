"""Settings, read from environment variables or the .env file."""

from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic_settings import BaseSettings

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")  # also exposes API keys to the LLM SDKs


class Settings(BaseSettings):
    llm_model: str = "openai:gpt-4.1"
    llm_max_tokens: int = 16000
    kb_dir: Path = ROOT / "data" / "kb"
    var_dir: Path = ROOT / "var"  # runtime data: vector index, tickets, conversations
    # "vector" scored best in evals/retrieval_eval.py. Re-run it when the documents change.
    retrieval_mode: Literal["vector", "keyword", "hybrid"] = "vector"
    top_k: int = 4
    max_retrieval_attempts: int = 2
    max_answer_attempts: int = 2
    max_tool_rounds: int = 5


settings = Settings()
