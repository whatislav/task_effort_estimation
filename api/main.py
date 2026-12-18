"""Модуль точки входа FastAPI-приложения для инференса оценки трудоёмкости."""

from __future__ import annotations

import time

from fastapi import FastAPI, HTTPException, status

from api import constants as c
from api.model_loader import get_model, get_model_artifacts_path, is_model_ready
from api.schemas import (
    ErrorResponse,
    HealthResponse,
    Neighbor,
    PredictRequest,
    PredictResponse,
    ServiceInfoResponse,
)

app = FastAPI(
    title=c.APP_TITLE,
    description=c.APP_DESCRIPTION,
    version=c.APP_VERSION,
    openapi_tags=c.OPENAPI_TAGS,
    contact=c.APP_CONTACT,
    license_info=c.APP_LICENSE,
)


@app.get(
    "/",
    response_model=ServiceInfoResponse,
    tags=[c.TAG_SERVICE],
    summary=c.ROOT_SUMMARY,
    description=c.ROOT_DESCRIPTION,
    response_description=c.ROOT_RESPONSE_DESCRIPTION,
)
def root() -> ServiceInfoResponse:
    """Функция возврата краткой карты эндпоинтов сервиса.

    Returns:
        Схема с именем сервиса и путями ключевых эндпоинтов.
    """
    return ServiceInfoResponse(
        service=c.EX_SERVICE_NAME,
        docs=c.EX_DOCS_PATH,
        health=c.EX_HEALTH_PATH,
        predict=c.EX_PREDICT_PATH,
    )


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=[c.TAG_SERVICE],
    summary=c.HEALTH_SUMMARY,
    description=c.HEALTH_DESCRIPTION,
    response_description=c.HEALTH_RESPONSE_DESCRIPTION,
    responses={
        status.HTTP_200_OK: {
            "description": c.HEALTH_RESPONSE_200,
            "model": HealthResponse,
        },
    },
)
def health() -> HealthResponse:
    """Функция определения возможности загрузки гибридной модели.

    Returns:
        :class:`HealthResponse` со статусом готовности и путём к артефактам.
    """
    path = get_model_artifacts_path()
    loaded = is_model_ready()
    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_ready=loaded,
        artifacts=str(path),
    )


@app.post(
    "/predict",
    response_model=PredictResponse,
    tags=[c.TAG_PREDICTION],
    summary=c.PREDICT_SUMMARY,
    description=c.PREDICT_DESCRIPTION,
    response_description=c.PREDICT_RESPONSE_DESCRIPTION,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_200_OK: {
            "description": c.PREDICT_RESPONSE_200,
            "model": PredictResponse,
        },
        422: {
            "description": c.PREDICT_RESPONSE_422,
        },
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "description": c.PREDICT_RESPONSE_503,
            "model": ErrorResponse,
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            "description": c.PREDICT_RESPONSE_500,
            "model": ErrorResponse,
        },
    },
)
def predict(payload: PredictRequest) -> PredictResponse:
    """Функция оценки трудоёмкости текстового требования и подбора ближайших соседей.

    Args:
        payload: Валидированный запрос с описанием и необязательным ``k``.

    Returns:
        Прогноз трудоёмкости, поясняющие соседи и измеренная задержка.

    Raises:
        HTTPException: ``503``, если артефакты модели отсутствуют; ``500`` при
            непредвиденной ошибке инференса.
    """
    started = time.perf_counter()
    try:
        model = get_model()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    try:
        result = model.predict_with_neighbors(payload.description, k=payload.k)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {exc}",
        ) from exc

    latency_ms = (time.perf_counter() - started) * 1000
    return PredictResponse(
        predicted_effort=result["predicted_effort"],
        neighbors=[Neighbor(**n) for n in result["neighbors"]],
        latency_ms=latency_ms,
    )
