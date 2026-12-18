"""Модуль ленивой загрузки и кэширования гибридной модели оценки трудоёмкости."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from src.utils.config import get_settings

if TYPE_CHECKING:
    from src.models.hybrid import HybridEffortEstimator


@lru_cache
def get_model() -> HybridEffortEstimator:
    """Функция однократной загрузки гибридной модели с кэшированием в памяти.

    Returns:
        Обученный :class:`~src.models.hybrid.HybridEffortEstimator`, готовый
        к инференсу.

    Raises:
        FileNotFoundError: Если каталог с артефактами hybrid отсутствует.
    """
    from src.models.serialize import load_hybrid_model

    settings = get_settings()
    path = Path(settings.model_dir) / "hybrid"
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifacts not found at {path}. Run: python -m src.models.train"
        )
    return load_hybrid_model(path)


def get_model_artifacts_path() -> Path:
    """Функция получения каталога артефактов гибридной модели.

    Returns:
        Путь к ``models/artifacts/hybrid``.
    """
    settings = get_settings()
    return Path(settings.model_dir) / "hybrid"


def clear_model_cache() -> None:
    """Функция сброса кэша модели для повторного чтения артефактов."""
    get_model.cache_clear()


def is_model_ready() -> bool:
    """Функция проверки наличия артефактов и возможности загрузки модели.

    Returns:
        ``True``, если ``get_model`` завершился успешно, иначе ``False``.
    """
    try:
        get_model()
        return True
    except Exception:
        return False
