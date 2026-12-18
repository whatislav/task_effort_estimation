"""Модуль схем запросов и ответов API оценки трудоёмкости (Pydantic)."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from api import constants as c


class PredictRequest(BaseModel):
    """Класс схемы запроса прогноза трудоёмкости."""

    description: str = Field(
        ...,
        min_length=3,
        max_length=5000,
        description=c.DESC_STORY_TEXT,
        examples=[c.EX_STORY_TEXT],
    )
    k: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description=c.DESC_NEIGHBORS_K,
        examples=[c.EX_NEIGHBORS_K],
    )

    @field_validator("description")
    @classmethod
    def strip_text(cls, value: str) -> str:
        """Метод очистки и проверки текста описания.

        Args:
            value: Исходная строка описания от клиента.

        Returns:
            Очищенная строка описания.

        Raises:
            ValueError: Если после удаления пробелов длина текста меньше трёх символов.
        """
        value = value.strip()
        if len(value) < 3:
            raise ValueError("description must contain at least 3 characters")
        return value

    model_config = {
        "json_schema_extra": {
            "examples": [c.EXAMPLE_PREDICT_REQUEST],
        }
    }


class Neighbor(BaseModel):
    """Класс описания исторического соседа, повлиявшего на прогноз."""

    description: str = Field(
        ...,
        description=c.DESC_NEIGHBOR_TEXT,
        examples=[c.EX_NEIGHBOR_TEXT],
    )
    effort: float = Field(
        ...,
        description=c.DESC_NEIGHBOR_EFFORT,
        examples=[c.EX_NEIGHBOR_EFFORT],
        ge=0,
    )
    similarity: float = Field(
        ...,
        description=c.DESC_NEIGHBOR_SIMILARITY,
        examples=[c.EX_NEIGHBOR_SIMILARITY],
    )


class PredictResponse(BaseModel):
    """Класс ответа эндпоинта ``POST /predict``."""

    predicted_effort: float = Field(
        ...,
        description=c.DESC_PREDICTED_EFFORT,
        examples=[c.EX_PREDICTED_EFFORT],
        ge=0,
    )
    neighbors: list[Neighbor] = Field(
        ...,
        description=c.DESC_NEIGHBORS_LIST,
    )
    latency_ms: float = Field(
        ...,
        description=c.DESC_LATENCY_MS,
        examples=[c.EX_LATENCY_MS],
        ge=0,
    )
    model: str = Field(
        default=c.EX_MODEL_ID,
        description=c.DESC_MODEL_ID,
        examples=[c.EX_MODEL_ID],
    )

    model_config = {
        "json_schema_extra": {
            "examples": [c.EXAMPLE_PREDICT_RESPONSE],
        }
    }


class HealthResponse(BaseModel):
    """Класс ответа проверки здоровья ``GET /health``."""

    model_config = {
        "protected_namespaces": (),
        "json_schema_extra": {
            "examples": [c.EXAMPLE_HEALTH_RESPONSE],
        },
    }

    status: str = Field(
        ...,
        description=c.DESC_HEALTH_STATUS,
        examples=[c.EX_HEALTH_STATUS],
    )
    model_ready: bool = Field(
        ...,
        description=c.DESC_MODEL_READY,
        examples=[c.EX_MODEL_READY],
    )
    artifacts: str = Field(
        ...,
        description=c.DESC_ARTIFACTS_PATH,
        examples=[c.EX_ARTIFACTS_PATH],
    )


class ServiceInfoResponse(BaseModel):
    """Класс краткой карты эндпоинтов сервиса."""

    service: str = Field(
        ...,
        description=c.DESC_SERVICE_NAME,
        examples=[c.EX_SERVICE_NAME],
    )
    docs: str = Field(
        ...,
        description=c.DESC_DOCS_PATH,
        examples=[c.EX_DOCS_PATH],
    )
    health: str = Field(
        ...,
        description=c.DESC_HEALTH_PATH,
        examples=[c.EX_HEALTH_PATH],
    )
    predict: str = Field(
        ...,
        description=c.DESC_PREDICT_PATH,
        examples=[c.EX_PREDICT_PATH],
    )

    model_config = {
        "json_schema_extra": {
            "examples": [c.EXAMPLE_SERVICE_INFO],
        }
    }


class ErrorResponse(BaseModel):
    """Класс тела ошибки HTTP для документации OpenAPI."""

    detail: str = Field(
        ...,
        description=c.DESC_ERROR_DETAIL,
        examples=[c.EX_ERROR_DETAIL],
    )
