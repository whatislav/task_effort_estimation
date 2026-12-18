import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def project_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def sample_stories():
    return [
        {"description": "Контакты: создать контакт", "effort": 3.0, "module": "Контакты", "source_file": "Спринт 1.csv"},
        {"description": "Задачи: список задач", "effort": 5.0, "module": "Задачи", "source_file": "Спринт 1.csv"},
        {"description": "Поиск: фильтр по полям", "effort": 8.0, "module": "Поиск", "source_file": "Спринт 2.csv"},
        {"description": "Запросы: восстановление запроса", "effort": 2.0, "module": "Запросы", "source_file": "Спринт 2.csv"},
        {"description": "Контрагенты: редактирование", "effort": 3.0, "module": "Контрагенты", "source_file": "Спринт 3.csv"},
    ]
