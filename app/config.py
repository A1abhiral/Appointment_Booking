from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # HuggingFace 
    HF_API_TOKEN: str

    # Pinecone 
    PINECONE_API_KEY: str
    PINECONE_INDEX_NAME: str = "palmmind-docs"
    PINECONE_CLOUD: str = "aws"
    PINECONE_REGION: str = "us-east-1"

    # Redis 
    REDIS_URL: str = "redis://localhost:6379/0"

    # Database 
    DATABASE_URL: str = "sqlite+aiosqlite:///./palmmind.db"

    # Model configuration 
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    CHAT_MODEL: str = "meta-llama/Llama-3.3-70B-Instruct"
    HF_INFERENCE_PROVIDER: str = "novita"
    EMBEDDING_DIMENSION: int = 384

    # Chunking defaults 
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 50
    SEMANTIC_THRESHOLD_PERCENTILE: int = 85


@lru_cache
def get_settings() -> Settings:
    """Return a cached ``Settings`` singleton."""
    return Settings() 
