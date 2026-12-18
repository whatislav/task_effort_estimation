"""Модуль констант описаний и примеров для схем и OpenAPI-документации API."""

from __future__ import annotations

# --- PredictRequest ---

DESC_STORY_TEXT = "Текст user story или требования на естественном языке."
DESC_NEIGHBORS_K = "Необязательное число ближайших соседей для объяснения прогноза."

EX_STORY_TEXT = (
    "Как менеджер, я хочу создать контакт в CRM, чтобы вести учёт клиентов."
)
EX_NEIGHBORS_K = 5

EXAMPLE_PREDICT_REQUEST = {
    "description": EX_STORY_TEXT,
    "k": EX_NEIGHBORS_K,
}

# --- Neighbor ---

DESC_NEIGHBOR_TEXT = "Текст найденной исторической задачи."
DESC_NEIGHBOR_EFFORT = "Фактическая трудоёмкость задачи в story points."
DESC_NEIGHBOR_SIMILARITY = "Косинусное сходство запроса с этим соседом."

EX_NEIGHBOR_TEXT = "Добавить форму создания контакта в CRM."
EX_NEIGHBOR_TEXT_ALT = "Реализовать поиск контактов по имени."
EX_NEIGHBOR_EFFORT = 5.0
EX_NEIGHBOR_EFFORT_ALT = 3.0
EX_NEIGHBOR_SIMILARITY = 0.87
EX_NEIGHBOR_SIMILARITY_ALT = 0.71

EXAMPLE_NEIGHBOR = {
    "description": EX_NEIGHBOR_TEXT,
    "effort": EX_NEIGHBOR_EFFORT,
    "similarity": EX_NEIGHBOR_SIMILARITY,
}

EXAMPLE_NEIGHBOR_ALT = {
    "description": EX_NEIGHBOR_TEXT_ALT,
    "effort": EX_NEIGHBOR_EFFORT_ALT,
    "similarity": EX_NEIGHBOR_SIMILARITY_ALT,
}

# --- PredictResponse ---

DESC_PREDICTED_EFFORT = "Оценка трудоёмкости в story points."
DESC_NEIGHBORS_LIST = "Top-k исторических аналогов, использованных для оценки."
DESC_LATENCY_MS = "Задержка обработки запроса в миллисекундах."
DESC_MODEL_ID = "Идентификатор семейства обслуживающей модели."

EX_PREDICTED_EFFORT = 4.2
EX_LATENCY_MS = 12.5
EX_MODEL_ID = "hybrid_ga"

EXAMPLE_PREDICT_RESPONSE = {
    "predicted_effort": EX_PREDICTED_EFFORT,
    "neighbors": [EXAMPLE_NEIGHBOR, EXAMPLE_NEIGHBOR_ALT],
    "latency_ms": EX_LATENCY_MS,
    "model": EX_MODEL_ID,
}

# --- HealthResponse ---

DESC_HEALTH_STATUS = "Статус сервиса: ``ok``, если модель готова, иначе ``degraded``."
DESC_MODEL_READY = "Признак успешной загрузки артефактов модели."
DESC_ARTIFACTS_PATH = "Ожидаемый путь к файлам гибридной модели."

EX_HEALTH_STATUS = "ok"
EX_MODEL_READY = True
EX_ARTIFACTS_PATH = "models/artifacts/hybrid"

EXAMPLE_HEALTH_RESPONSE = {
    "status": EX_HEALTH_STATUS,
    "model_ready": EX_MODEL_READY,
    "artifacts": EX_ARTIFACTS_PATH,
}

# --- ServiceInfoResponse ---

DESC_SERVICE_NAME = "Имя сервиса."
DESC_DOCS_PATH = "Путь к интерактивной OpenAPI-документации (Swagger UI)."
DESC_HEALTH_PATH = "Путь к проверке готовности модели."
DESC_PREDICT_PATH = "Метод и путь эндпоинта прогноза трудоёмкости."

EX_SERVICE_NAME = "effort-estimation"
EX_DOCS_PATH = "/docs"
EX_HEALTH_PATH = "/health"
EX_PREDICT_PATH = "POST /predict"

EXAMPLE_SERVICE_INFO = {
    "service": EX_SERVICE_NAME,
    "docs": EX_DOCS_PATH,
    "health": EX_HEALTH_PATH,
    "predict": EX_PREDICT_PATH,
}

# --- ErrorResponse ---

DESC_ERROR_DETAIL = "Человекочитаемое описание ошибки."
EX_ERROR_DETAIL = "Model artifacts not found at models/artifacts/hybrid"

# --- OpenAPI: приложение и теги ---

APP_TITLE = "Effort Estimation API"
APP_VERSION = "1.0.0"
APP_DESCRIPTION = (
    "API оценки трудоёмкости IT user stories.\n\n"
    "Модель сочетает семантический поиск аналогов (Sentence-BERT + FAISS) "
    "с весами генетического алгоритма и возвращает прогноз в story points "
    "вместе с ближайшими историческими соседями для объяснимости.\n\n"
    "**Основные эндпоинты:**\n"
    "- `GET /health` — готовность артефактов модели;\n"
    "- `POST /predict` — прогноз трудоёмкости по тексту требования."
)
APP_CONTACT = {"name": "Effort Estimation"}
APP_LICENSE = {"name": "Academic / course project"}

TAG_SERVICE = "service"
TAG_PREDICTION = "prediction"

OPENAPI_TAGS = [
    {
        "name": TAG_SERVICE,
        "description": "Служебные эндпоинты: карта API и проверка готовности.",
    },
    {
        "name": TAG_PREDICTION,
        "description": "Инференс гибридной модели оценки трудоёмкости.",
    },
]

# --- OpenAPI: роуты ---

ROOT_SUMMARY = "Карта сервиса"
ROOT_DESCRIPTION = "Возвращает имя сервиса и пути ключевых эндпоинтов для discovery."
ROOT_RESPONSE_DESCRIPTION = "Краткая карта доступных эндпоинтов."

HEALTH_SUMMARY = "Проверка готовности модели"
HEALTH_DESCRIPTION = (
    "Проверяет, что артефакты гибридной модели доступны и могут быть загружены. "
    "При отсутствии артефактов возвращает `status=degraded` и `model_ready=false` "
    "без ошибки HTTP — удобно для оркестраторов и liveness/readiness probe."
)
HEALTH_RESPONSE_DESCRIPTION = "Статус готовности и путь к артефактам модели."
HEALTH_RESPONSE_200 = "Ответ получен; смотрите поля `status` и `model_ready`."

PREDICT_SUMMARY = "Прогноз трудоёмкости"
PREDICT_DESCRIPTION = (
    "Принимает текст user story / требования и возвращает оценку трудоёмкости "
    "в story points, список ближайших исторических аналогов и задержку инференса.\n\n"
    "Параметр `k` ограничивает число соседей в ответе (по умолчанию — значение модели)."
)
PREDICT_RESPONSE_DESCRIPTION = "Прогноз, соседи и метрика задержки."
PREDICT_RESPONSE_200 = "Успешный прогноз."
PREDICT_RESPONSE_422 = "Ошибка валидации тела запроса (Pydantic)."
PREDICT_RESPONSE_503 = "Артефакты модели не найдены или недоступны."
PREDICT_RESPONSE_500 = "Непредвиденная ошибка инференса."
