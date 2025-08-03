"""
Configuration management for LinkedIn Thought Leadership RAG System.

This module handles all configuration settings including environment variables,
API keys, model parameters, and system defaults.
"""

import os
from pathlib import Path
from typing import Optional, List
from pydantic import BaseSettings, Field


class Settings(BaseSettings):
    """Application settings with environment variable support."""
    
    # OpenAI Configuration
    openai_api_key: str = Field(..., env="OPENAI_API_KEY")
    openai_model: str = Field("gpt-4-turbo-preview", env="OPENAI_MODEL")
    openai_temperature: float = Field(0.7, env="OPENAI_TEMPERATURE")
    openai_max_tokens: int = Field(2000, env="OPENAI_MAX_TOKENS")
    
    # Vector Database Configuration
    chroma_persist_directory: str = Field("./data/vector_db", env="CHROMA_PERSIST_DIRECTORY")
    embedding_model: str = Field("all-MiniLM-L6-v2", env="EMBEDDING_MODEL")
    
    # Document Processing Configuration
    max_chunk_size: int = Field(1000, env="MAX_CHUNK_SIZE")
    chunk_overlap: int = Field(200, env="CHUNK_OVERLAP")
    max_documents_per_batch: int = Field(10, env="MAX_DOCUMENTS_PER_BATCH")
    
    # Content Generation Configuration
    max_post_length: int = Field(1300, env="MAX_POST_LENGTH")
    target_audience: str = Field("professional_network", env="TARGET_AUDIENCE")
    default_content_type: str = Field("thought_leadership", env="DEFAULT_CONTENT_TYPE")
    
    # Retrieval Configuration
    top_k_retrieval: int = Field(5, env="TOP_K_RETRIEVAL")
    similarity_threshold: float = Field(0.7, env="SIMILARITY_THRESHOLD")
    max_style_examples: int = Field(3, env="MAX_STYLE_EXAMPLES")
    
    # File Paths
    data_directory: Path = Field(Path("./data"), env="DATA_DIRECTORY")
    raw_documents_path: Path = Field(Path("./data/raw"), env="RAW_DOCUMENTS_PATH")
    processed_documents_path: Path = Field(Path("./data/processed"), env="PROCESSED_DOCUMENTS_PATH")
    config_directory: Path = Field(Path("./config"), env="CONFIG_DIRECTORY")
    
    # Supported File Types
    supported_file_types: List[str] = Field(
        default=[
            ".pdf", ".docx", ".txt", ".md", ".json", 
            ".csv", ".xlsx", ".html", ".xml"
        ],
        env="SUPPORTED_FILE_TYPES"
    )
    
    # API Configuration
    api_host: str = Field("0.0.0.0", env="API_HOST")
    api_port: int = Field(8000, env="API_PORT")
    api_debug: bool = Field(False, env="API_DEBUG")
    
    # Logging Configuration
    log_level: str = Field("INFO", env="LOG_LEVEL")
    log_file: Optional[str] = Field(None, env="LOG_FILE")
    
    # Performance Configuration
    batch_size: int = Field(5, env="BATCH_SIZE")
    max_concurrent_requests: int = Field(10, env="MAX_CONCURRENT_REQUESTS")
    
    # Content Analysis Configuration
    enable_trend_analysis: bool = Field(True, env="ENABLE_TREND_ANALYSIS")
    enable_engagement_prediction: bool = Field(True, env="ENABLE_ENGAGEMENT_PREDICTION")
    enable_style_analysis: bool = Field(True, env="ENABLE_STYLE_ANALYSIS")
    
    # Security Configuration
    enable_rate_limiting: bool = Field(True, env="ENABLE_RATE_LIMITING")
    max_requests_per_minute: int = Field(60, env="MAX_REQUESTS_PER_MINUTE")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._ensure_directories()
    
    def _ensure_directories(self):
        """Ensure all required directories exist."""
        directories = [
            self.data_directory,
            self.raw_documents_path,
            self.processed_documents_path,
            self.config_directory,
            Path(self.chroma_persist_directory),
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    @property
    def vector_db_path(self) -> Path:
        """Get the vector database path."""
        return Path(self.chroma_persist_directory)
    
    @property
    def prompts_config_path(self) -> Path:
        """Get the prompts configuration file path."""
        return self.config_directory / "prompts.yaml"
    
    @property
    def settings_config_path(self) -> Path:
        """Get the settings configuration file path."""
        return self.config_directory / "settings.yaml"


# Global settings instance
settings = Settings()


def get_settings() -> Settings:
    """Get the global settings instance."""
    return settings


def update_settings(**kwargs) -> Settings:
    """Update settings with new values."""
    global settings
    settings = Settings(**kwargs)
    return settings 