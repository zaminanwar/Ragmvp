"""Model factories and health check utilities."""

import httpx
from langchain_ollama import ChatOllama, OllamaEmbeddings

from src.config.settings import AppSettings, OllamaSettings


def get_chat_model(settings: AppSettings):
    """Create a chat model based on the configured provider."""
    if settings.llm.provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.llm.openai_model,
            api_key=settings.llm.openai_api_key,
            temperature=settings.ollama.temperature,
        )

    return ChatOllama(
        base_url=settings.ollama.base_url,
        model=settings.ollama.chat_model,
        temperature=settings.ollama.temperature,
        num_ctx=settings.ollama.num_ctx,
        request_timeout=settings.ollama.request_timeout,
    )


def get_embedding_model(settings: OllamaSettings) -> OllamaEmbeddings:
    """Create an OllamaEmbeddings instance."""
    return OllamaEmbeddings(
        base_url=settings.base_url,
        model=settings.embedding_model,
    )


async def check_ollama_health(base_url: str = "http://localhost:11434") -> dict:
    """Check Ollama connectivity and list available models."""
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(f"{base_url}/api/tags")
            resp.raise_for_status()
            data = resp.json()
            model_names = [m["name"] for m in data.get("models", [])]
            return {"status": "ok", "models": model_names}
    except Exception as e:
        return {"status": "error", "error": str(e), "models": []}
