from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    feishu_app_id: str | None = Field(default=None, alias="FEISHU_APP_ID")
    feishu_app_secret: str | None = Field(default=None, alias="FEISHU_APP_SECRET")
    feishu_enabled: bool = Field(default=False, alias="FEISHU_ENABLED")

    ollama_base_url: str = Field(default="http://127.0.0.1:11434", alias="OLLAMA_BASE_URL")
    ollama_model: str = Field(default="qwen3:4b", alias="OLLAMA_MODEL")
    vision_model: str = Field(default="qwen2.5vl:3b", alias="OLLAMA_VISION_MODEL")
    embedding_model: str = Field(default="nomic-embed-text", alias="EMBEDDING_MODEL")
    ollama_timeout_seconds: float = Field(default=90, alias="OLLAMA_TIMEOUT_SECONDS")
    ollama_think: bool = Field(default=False, alias="OLLAMA_THINK")
    max_image_bytes: int = Field(
        default=10 * 1024 * 1024,
        alias="MAX_IMAGE_BYTES",
        ge=1_024,
        le=30 * 1024 * 1024,
    )

    database_url: str = Field(default="sqlite:///./data/tutor.db", alias="DATABASE_URL")
    knowledge_dir: Path = Field(default=Path("./data/knowledge"), alias="KNOWLEDGE_DIR")
    qdrant_path: Path = Field(default=Path("./data/qdrant"), alias="QDRANT_PATH")
    rag_collection: str = Field(default="tutor_knowledge", alias="RAG_COLLECTION")
    rag_enabled: bool = Field(default=True, alias="RAG_ENABLED")
    rag_top_k: int = Field(default=4, alias="RAG_TOP_K", ge=1, le=10)
    rag_score_threshold: float = Field(default=0.35, alias="RAG_SCORE_THRESHOLD", ge=-1, le=1)
    rag_chunk_size: int = Field(default=900, alias="RAG_CHUNK_SIZE", ge=200, le=4000)
    rag_chunk_overlap: int = Field(default=150, alias="RAG_CHUNK_OVERLAP", ge=0, le=1000)

    web_search_enabled: bool = Field(default=False, alias="WEB_SEARCH_ENABLED")
    web_search_mode: Literal["ask", "always"] = Field(default="ask", alias="WEB_SEARCH_MODE")
    web_search_provider: Literal["tavily", "searxng"] = Field(
        default="tavily", alias="WEB_SEARCH_PROVIDER"
    )
    tavily_api_key: str | None = Field(default=None, alias="TAVILY_API_KEY")
    searxng_base_url: str | None = Field(default=None, alias="SEARXNG_BASE_URL")
    web_search_timeout_seconds: float = Field(
        default=15, alias="WEB_SEARCH_TIMEOUT_SECONDS", ge=3, le=60
    )
    web_search_max_results: int = Field(default=3, alias="WEB_SEARCH_MAX_RESULTS", ge=1, le=6)
    web_page_max_chars: int = Field(default=5_000, alias="WEB_PAGE_MAX_CHARS", ge=500, le=20_000)
    web_trusted_domains: str = Field(
        default=(
            "jpf.go.jp,nhk.or.jp,mext.go.jp,go.jp,ac.jp,kotobank.jp,"
            "weblio.jp,dictionary.goo.ne.jp,jisho.org"
        ),
        alias="WEB_TRUSTED_DOMAINS",
    )

    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    history_turns: int = Field(default=10, alias="HISTORY_TURNS", ge=1, le=50)
    review_batch_size: int = Field(default=5, alias="REVIEW_BATCH_SIZE", ge=1, le=20)
    reminder_timezone: str = Field(default="Asia/Shanghai", alias="REMINDER_TIMEZONE")
    reminder_interval_seconds: float = Field(
        default=20, alias="REMINDER_INTERVAL_SECONDS", ge=5, le=3600
    )

    @field_validator("database_url")
    @classmethod
    def require_sqlite_in_phase_two(cls, value: str) -> str:
        if not value.startswith("sqlite:///"):
            raise ValueError("Phase 2 only supports SQLite DATABASE_URL values.")
        return value

    @field_validator("rag_chunk_overlap")
    @classmethod
    def validate_overlap(cls, value: int, info) -> int:
        chunk_size = info.data.get("rag_chunk_size", 900)
        if value >= chunk_size:
            raise ValueError("RAG_CHUNK_OVERLAP must be smaller than RAG_CHUNK_SIZE.")
        return value

    @property
    def feishu_is_configured(self) -> bool:
        return bool(self.feishu_enabled and self.feishu_app_id and self.feishu_app_secret)

    @property
    def web_search_is_configured(self) -> bool:
        if not self.web_search_enabled:
            return False
        if self.web_search_provider == "tavily":
            return bool(self.tavily_api_key)
        return bool(self.searxng_base_url)

    @property
    def trusted_web_domains(self) -> tuple[str, ...]:
        return tuple(
            item.strip().lower()
            for item in self.web_trusted_domains.split(",")
            if item.strip()
        )

    def ensure_local_directories(self) -> None:
        if self.database_url.startswith("sqlite:///"):
            Path(self.database_url.removeprefix("sqlite:///")).parent.mkdir(
                parents=True, exist_ok=True
            )
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        self.qdrant_path.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
