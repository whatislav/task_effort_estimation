"""Модуль гибридного оценщика трудоёмкости: семантический поиск и веса GA."""

import numpy as np

from .ga_optimiser import WeightOptimiser
from .retriever import SemanticSimilarityRetriever


class HybridEffortEstimator:
    """Класс гибридного оценщика на FAISS-соседях и весах GA."""

    def __init__(self, k: int = 5, model_name: str = "all-MiniLM-L6-v2"):
        """Метод инициализации гибридного оценщика.

        Args:
            k: Число ближайших соседей.
            model_name: Имя модели Sentence-BERT.
        """
        self.k = k
        self.model_name = model_name
        self.retriever = SemanticSimilarityRetriever(model_name)
        self.weights = None
        self.is_trained = False

    def fit(self, train_descriptions, train_efforts, val_descriptions=None, val_efforts=None):
        """Метод построения индекса на обучающей выборке и оптимизации весов GA."""
        self.retriever.fit(train_descriptions, train_efforts)

        if val_descriptions is not None and val_efforts is not None:
            optimiser = WeightOptimiser(
                self.retriever,
                k=self.k,
                population_size=50,
                n_generations=30,
            )
            self.weights = optimiser.optimise(val_descriptions, val_efforts)
        else:
            self.weights = np.ones(self.k) / self.k

        self.is_trained = True
        return self

    def predict(self, query: str) -> float:
        """Метод прогноза трудоёмкости для одного текстового запроса."""
        if not self.is_trained:
            raise RuntimeError("Model not trained. Call fit() first.")
        indices, similarities = self.retriever.retrieve(query, self.k)
        weighted_sum = np.sum(
            self.weights[: len(indices)]
            * similarities
            * self.retriever.task_efforts[indices]
        )
        weight_sum = np.sum(self.weights[: len(indices)] * similarities)
        if weight_sum == 0:
            return float(np.mean(self.retriever.task_efforts))
        return float(weighted_sum / weight_sum)

    def predict_with_neighbors(self, query: str, k: int | None = None):
        """Метод прогноза трудоёмкости с возвратом ближайших соседей для объяснения."""
        k = k or self.k
        indices, similarities = self.retriever.retrieve(query, k)
        prediction = self.predict(query)
        neighbors = []
        for idx, sim in zip(indices, similarities):
            neighbors.append(
                {
                    "description": self.retriever.task_descriptions[int(idx)],
                    "effort": float(self.retriever.task_efforts[int(idx)]),
                    "similarity": float(sim),
                }
            )
        return {"predicted_effort": prediction, "neighbors": neighbors}

    def predict_batch(self, queries):
        """Метод пакетного прогноза трудоёмкости для списка текстовых запросов."""
        return [self.predict(q) for q in queries]
