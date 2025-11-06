"""Configuration management using environment variables and pydantic-settings."""

import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )
    
    # Project paths
    PROJECT_ROOT: Path = Field(default=Path(__file__).parent.parent)
    DATA_DIR: Path = Field(default=Path(__file__).parent.parent / "data")
    STORAGE_DIR: Path = Field(default=Path(__file__).parent.parent / "data" / "storage")
    RAW_DATA_DIR: Path = Field(default=Path(__file__).parent.parent / "data" / "raw")
    
    # ChromaDB settings
    CHROMA_DB_PATH: str = Field(default="./data/storage/chromadb")
    CHROMA_COLLECTION_NAME: str = Field(default="rules_collection")
    
    # Embedding model settings
    EMBEDDING_MODEL_NAME: str = Field(default="all-MiniLM-L6-v2")
    EMBEDDING_CACHE_SIZE: int = Field(default=1000)
    EMBEDDING_DEVICE: Optional[str] = Field(default=None)  # "cuda", "cpu", or None for auto
    
    # LLM API settings (LLM-agnostic)
    LLM_API_KEY: Optional[str] = Field(default=None)
    LLM_API_BASE_URL: Optional[str] = Field(default=None)
    LLM_MODEL_NAME: str = Field(default="gpt-3.5-turbo")
    LLM_PROVIDER: str = Field(default="openai")  # "openai", "anthropic", "local"
    LLM_TEMPERATURE: float = Field(default=0.7)
    LLM_MAX_TOKENS: int = Field(default=1000)
    
    # Retrieval settings
    RETRIEVAL_TOP_K: int = Field(default=5)
    RETRIEVAL_SCORE_THRESHOLD: float = Field(default=0.0)
    RETRIEVAL_USE_HYBRID: bool = Field(default=True)
    
    # Chat settings
    CHAT_HISTORY_LIMIT: int = Field(default=50)  # Max messages per session
    CHAT_STORAGE_PATH: str = Field(default="./data/storage/chat_history")
    CHAT_MAX_SESSIONS: int = Field(default=100)
    
    # Logging settings
    LOG_LEVEL: str = Field(default="INFO")
    LOG_FILE: Optional[str] = Field(default=None)
    
    # Performance settings
    BATCH_SIZE: int = Field(default=100)
    ENABLE_CACHING: bool = Field(default=True)
    
    # Security settings
    MAX_QUERY_LENGTH: int = Field(default=1000)
    MAX_RETRIEVAL_RESULTS: int = Field(default=20)
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Ensure directories exist
        self.STORAGE_DIR.mkdir(parents=True, exist_ok=True)
        self.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
        Path(self.CHAT_STORAGE_PATH).mkdir(parents=True, exist_ok=True)


# Global settings instance
settings = Settings()



