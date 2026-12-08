from pydantic_settings import BaseSettings
from functools import lru_cache
from typing import Literal
from pydantic import Field, SecretStr


class Settings(BaseSettings):
    app_name: str = "Multi-Agent E-Commerce System"
    debug: bool = False

    # Operator-provisioned opaque credentials: digests, principals, roles and
    # expiry only. Empty registry denies all private API access.
    auth_credentials: SecretStr = SecretStr("[]")
    cors_allowed_origins: list[str] = Field(default_factory=list)

    # LLM
    llm_api_key: str = Field(default="", repr=False)  # Provision through ECOM_LLM_API_KEY.
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-v4-flash"
    llm_temperature: float = 0.7
    llm_max_tokens: int = 2048
    llm_connect_timeout: float = 2.0
    llm_read_timeout: float = 8.0
    llm_write_timeout: float = 8.0
    llm_pool_timeout: float = 2.0
    llm_max_retries: int = 1

    # Redis
    redis_url: str = "redis://localhost:6379/0"
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    feature_ttl_seconds: int = 8 * 86400
    memory_enabled: bool = True
    memory_retention_days: int = Field(default=30, ge=7, le=365)
    session_ttl_seconds: int = Field(default=86400, ge=1, le=7 * 86400)
    session_history_limit: int = Field(default=5, ge=1, le=20)
    session_prompt_chars: int = Field(default=2000, ge=256, le=8000)

    # Local semantic product index (no stock/transaction data).
    rag_enabled: bool = True
    rag_index_path: str = "./data/product_vectors"
    rag_collection: str = "products_bge_zh_v1"
    rag_embedding_model: str = "BAAI/bge-small-zh-v1.5"
    # Selected on the frozen rag_v1 development split (0.2/0.3/0.4).
    rag_semantic_weight: float = 0.4

    # Milvus
    milvus_host: str = "localhost"
    milvus_port: int = 19530
    milvus_collection: str = "product_embeddings"

    # Database
    database_url: str = "sqlite+aiosqlite:///./ecommerce.db"

    # MCP
    mcp_enabled: bool = False
    mcp_server_path: str = "mcp_server/server.py"
    mcp_timeout: float = 5.0

    # A/B Testing
    ab_test_enabled: bool = True
    ab_test_default_bucket_count: int = 100
    experiment_mode: Literal["fixed", "thompson"] = "fixed"
    experiment_window_seconds: int = Field(default=86400, ge=1, le=7 * 86400)
    experiment_exploration: float = Field(default=0.1, ge=0, le=1)
    experiment_daily_reward_limit: int = Field(default=10, ge=1, le=1000)

    # Agent timeouts (seconds)
    agent_timeout_user_profile: float = 5.0
    agent_timeout_product_rec: float = 8.0
    agent_timeout_marketing_copy: float = 10.0
    agent_timeout_inventory: float = 5.0

    model_config = {"env_file": ".env", "env_prefix": "ECOM_"}


@lru_cache()
def get_settings() -> Settings:
    return Settings()
