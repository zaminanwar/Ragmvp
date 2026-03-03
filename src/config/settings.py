"""Central application configuration using Pydantic Settings."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings


class OllamaSettings(BaseSettings):
    model_config = {"env_prefix": "OLLAMA_", "env_file": ".env", "extra": "ignore"}

    base_url: str = "http://localhost:11434"
    chat_model: str = "qwen3:4b"
    embedding_model: str = "nomic-embed-text"
    temperature: float = 0.0
    num_ctx: int = 12288
    request_timeout: int = 300


class ChromaSettings(BaseSettings):
    model_config = {"env_prefix": "CHROMA_", "env_file": ".env", "extra": "ignore"}

    persist_directory: str = Field(default="data/chroma_db", validation_alias="CHROMA_PERSIST_DIR")
    collection_name: str = "documents"


class GraphRAGSettings(BaseSettings):
    model_config = {"env_prefix": "GRAPHRAG_", "env_file": ".env", "extra": "ignore"}

    project_dir: str = "."
    output_dir: str = "data/graphrag_output"
    input_dir: str = "data/input"
    community_level: int = 2


class IngestionSettings(BaseSettings):
    chunk_size: int = 500
    chunk_overlap: int = 50
    supported_extensions: list[str] = Field(
        default=[".pdf", ".docx", ".txt", ".html", ".md", ".csv"]
    )


class LLMSettings(BaseSettings):
    model_config = {"env_prefix": "LLM_", "env_file": ".env", "extra": "ignore"}

    provider: str = "ollama"  # "ollama" or "openai"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"


class AgentSettings(BaseSettings):
    max_retries: int = 3
    relevance_threshold: float = 0.7


class AppSettings(BaseSettings):
    model_config = {"env_file": ".env", "extra": "ignore"}

    llm: LLMSettings = Field(default_factory=LLMSettings)
    ollama: OllamaSettings = Field(default_factory=OllamaSettings)
    chroma: ChromaSettings = Field(default_factory=ChromaSettings)
    graphrag: GraphRAGSettings = Field(default_factory=GraphRAGSettings)
    ingestion: IngestionSettings = Field(default_factory=IngestionSettings)
    agent: AgentSettings = Field(default_factory=AgentSettings)
    data_dir: Path = Path("data")
