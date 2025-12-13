from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Server
    port: int = 8003
    host: str = "0.0.0.0"
    debug: bool = False

    # Anthropic
    anthropic_api_key: str = ""

    # OpenAI
    openai_api_key: str = ""

    # Tenant API
    tenant_api_url: str = "http://localhost:4001"

    # JWT
    jwt_secret: str = "your-tenant-jwt-secret"

    # CORS
    cors_origins: str = "http://localhost:3001"

    # Logging
    log_level: str = "INFO"

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
