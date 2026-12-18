"""Модуль генетической оптимизации весов соседей (DEAP)."""

import random

import numpy as np
from deap import base, creator, tools, algorithms
from sklearn.metrics import mean_absolute_error


class WeightOptimiser:
    """Класс генетического оптимизатора весов соседей по валидационному MAE."""

    def __init__(self, retriever, k=5, population_size=50, n_generations=30):
        """Метод создания оптимизатора с заданными параметрами эволюции."""
        self.retriever = retriever
        self.k = k
        self.population_size = population_size
        self.n_generations = n_generations

    def _predict(self, query, weights, retriever, k):
        """Метод расчёта взвешенного прогноза трудоёмкости для одного запроса."""
        indices, similarities = retriever.retrieve(query, k)
        weighted_sum = np.sum(
            weights[: len(indices)] * similarities * retriever.task_efforts[indices]
        )
        weight_sum = np.sum(weights[: len(indices)] * similarities)
        if weight_sum == 0:
            return float(np.mean(retriever.task_efforts))
        return float(weighted_sum / weight_sum)

    def _evaluate(self, individual, X_val, y_val):
        """Метод оценки особи как минус MAE на валидации (для максимизации fitness)."""
        weights = np.array(individual)
        preds = [self._predict(query, weights, self.retriever, self.k) for query in X_val]
        mae = mean_absolute_error(y_val, preds)
        return (-mae,)

    def optimise(self, X_val, y_val):
        """Метод запуска GA и получения лучшего вектора весов."""
        if hasattr(creator, "FitnessMax"):
            del creator.FitnessMax
        if hasattr(creator, "Individual"):
            del creator.Individual

        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
        creator.create("Individual", list, fitness=creator.FitnessMax)

        toolbox = base.Toolbox()
        toolbox.register("attr_float", random.uniform, 0, 1)
        toolbox.register(
            "individual",
            tools.initRepeat,
            creator.Individual,
            toolbox.attr_float,
            n=self.k,
        )
        toolbox.register("population", tools.initRepeat, list, toolbox.individual)
        toolbox.register("evaluate", self._evaluate, X_val=list(X_val), y_val=list(y_val))
        toolbox.register("mate", tools.cxUniform, indpb=0.5)
        toolbox.register("select", tools.selTournament, tournsize=3)

        def mutate_bounded(individual):
            tools.mutGaussian(individual, mu=0, sigma=0.1, indpb=0.2)
            for i in range(len(individual)):
                individual[i] = max(0.0, min(1.0, individual[i]))
            return (individual,)

        toolbox.register("mutate", mutate_bounded)

        pop = toolbox.population(n=self.population_size)
        hof = tools.HallOfFame(1)
        stats = tools.Statistics(lambda ind: ind.fitness.values)
        stats.register("avg", np.mean)
        stats.register("min", np.min)
        stats.register("max", np.max)

        algorithms.eaSimple(
            pop,
            toolbox,
            cxpb=0.7,
            mutpb=0.2,
            ngen=self.n_generations,
            stats=stats,
            halloffame=hof,
            verbose=False,
        )
        return np.array(hof[0], dtype=np.float64)
