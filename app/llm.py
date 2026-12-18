
import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()


@lru_cache(maxsize=None)
def _create_llm(temperature: float = 0) -> ChatOpenAI:
    """Create and cache the OpenRouter LLM instance per temperature."""

    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        raise ValueError(
            "OPENROUTER_API_KEY is missing. "
            "Please check your .env file."
        )

    model = os.getenv("LLM_MODEL", "openrouter/free")

    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        max_tokens=1200,
        temperature=temperature,
    )


def get_llm(temperature: float | None = None) -> ChatOpenAI:
    """Return the cached OpenRouter LLM instance for the given temperature."""
    return _create_llm(0 if temperature is None else temperature)
