# Ссылка на GitHub

https://github.com/whatislav/task_effort_estimation

# Effort Estimation (Semantic Similarity + GA)

ML-проект итоговой аттестации: оценка трудоёмкости IT-задач (story points) по тексту требований на основе семантического сходства с историческими user stories.

Метод: **Sentence-BERT → FAISS k-NN → Genetic Algorithm weighting**, плюс сравнение с классическими регрессорами на эмбеддингах.

## Быстрый старт

```bash
# 1. Окружение
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
# Postgres в Docker слушает localhost:15432

# 2. Offline ETL (CSV layers без Docker)
python -m src.etl_pipeline

# 3. Обучение (классика + hybrid GA)
python -m src.models.train --ga-generations 30 --ga-population 50

# 4. API локально
uvicorn api.main:app --reload --port 8000

# 5. Тесты
pytest
```

### Docker Compose (Postgres + Redis + Kafka + API + ETL/streaming)

```bash
cd deployment
docker compose up --build -d
```

Поднимаются сервисы: `postgres`, `redis`, `kafka`, `api`, one-shot `etl` и `kafka-producer`, long-running `kafka-consumer`.

Kafka listeners:

- хост: `localhost:9092`
- контейнеры: `kafka:29092`

Маршрутизация топиков: `stories.raw` → consumer → Postgres Feature Store; ack в `stories.features`, ошибки в `stories.dlq`.

Дополнительно (online FS с хоста):

```bash
python -m feature_store.offline
python -m feature_store.online
```

Локальный streaming без Compose-сервисов:

```bash
python -m streaming.producer
python -m streaming.consumer 20
```

## Структура

См. каталоги `src/`, `sql/`, `notebooks/`, `api/`, `feature_store/`, `streaming/`, `deployment/`, `docs/`.

## Метрики (текущий chronological test, 59/20/20)

| Модель | MAE | MBRE | Pred(25) |
|--------|-----|------|----------|
| Equal-weights kNN | 1.35 | 0.81 | 0.25 |
| Hybrid GA (финал) | 1.27 | 0.76 | 0.50 |
| SVR (лучший classical) | 1.19 | 0.69 | 0.35 |

Источник: `data/processed/experiment_results.json`.

## API

`POST /predict`

```json
{"description": "Контакты: создание/редактирование контакта", "k": 5}
```

Ответ: `predicted_effort`, `neighbors[]`, `latency_ms`.
