"""Модуль центральной конфигурации через переменные окружения."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Класс настроек приложения: БД, Redis, Kafka, модель и API."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        protected_namespaces=("settings_",),
    )

    postgres_host: str = "127.0.0.1"
    postgres_port: int = 15432
    postgres_db: str = "effort_estimation"
    postgres_user: str = "effort"
    postgres_password: str = "effort"

    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0

    kafka_bootstrap: str = "localhost:9092"
    kafka_topic: str = "stories.raw"
    kafka_topic_features: str = "stories.features"
    kafka_topic_dlq: str = "stories.dlq"
    kafka_group: str = "effort-feature-writers"

    embedding_model: str = "all-MiniLM-L6-v2"
    hybrid_k: int = 5
    model_dir: str = str(PROJECT_ROOT / "models" / "artifacts")

    api_host: str = "0.0.0.0"
    api_port: int = 8000

    @property
    def postgres_dsn(self) -> str:
        """Метод формирования DSN PostgreSQL в формате libpq/URI."""
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def sqlalchemy_url(self) -> str:
        """Метод формирования URL SQLAlchemy с драйвером psycopg2."""
        return (
            f"postgresql+psycopg2://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


@lru_cache
def get_settings() -> Settings:
    """Функция получения закэшированного экземпляра настроек."""
    return Settings()
