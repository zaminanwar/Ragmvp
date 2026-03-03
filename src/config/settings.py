"""Central application configuration using Pydantic Settings."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings


class OllamaSettings(BaseSettings):
    base_url: str = "http://localhost:11434"
    chat_model: str = "llama3.1:8b"
    embedding_model: str = "nomic-embed-text"
    temperature: float = 0.0
    num_ctx: int = 12288
    request_timeout: int = 300


class ChromaSettings(BaseSettings):
    persist_directory: str = "data/chroma_db"
    collection_name: str = "documents"


class GraphRAGSettings(BaseSettings):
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


class AgentSettings(BaseSettings):
    max_retries: int = 3
    relevance_threshold: float = 0.7


class AppSettings(BaseSettings):
    ollama: OllamaSettings = Field(default_factory=OllamaSettings)
    chroma: ChromaSettings = Field(default_factory=ChromaSettings)
    graphrag: GraphRAGSettings = Field(default_factory=GraphRAGSettings)
    ingestion: IngestionSettings = Field(default_factory=IngestionSettings)
    agent: AgentSettings = Field(default_factory=AgentSettings)
    data_dir: Path = Path("data")

    model_config = {"env_file": ".env", "env_nested_delimiter": "__"}
