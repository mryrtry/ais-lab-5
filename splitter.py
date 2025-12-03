"""
Инструменты для разбиения данных на обучающую и тестовую выборки.
"""

import random
from dataclasses import dataclass
from typing import Dict, List


@dataclass
class TrainTestSplit:
    """Обертка над обучающим и тестовым набором."""

    x_train: List[Dict[str, int]]
    y_train: List[bool]
    x_test: List[Dict[str, int]]
    y_test: List[bool]


class DatasetSplitter:
    """Создает детерминированное разбиение train/test с помощью переданного RNG."""

    @staticmethod
    def split(
        features: List[Dict[str, int]],
        labels: List[bool],
        test_ratio: float,
        rng: random.Random,
    ) -> TrainTestSplit:
        """Перемешивает индексы, делит их и возвращает соответствующие подмножества."""
        indices = list(range(len(features)))
        rng.shuffle(indices)
        split = int(len(indices) * (1 - test_ratio))
        train_idx, test_idx = indices[:split], indices[split:]

        x_train = [features[i] for i in train_idx]
        y_train = [labels[i] for i in train_idx]
        x_test = [features[i] for i in test_idx]
        y_test = [labels[i] for i in test_idx]
        return TrainTestSplit(x_train, y_train, x_test, y_test)
