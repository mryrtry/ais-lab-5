"""
Дерево решений для бинарной классификации без сторонних ML-библиотек.
"""

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence


@dataclass
class DecisionTreeNode:
    """Узел дерева: содержит признак для ветвления, прогноз и потомков."""

    feature: Optional[str]
    prediction: bool
    probability: float
    children: Dict[Any, "DecisionTreeNode"] = field(default_factory=dict)

    def is_leaf(self) -> bool:
        """Возвращает True, если у узла нет потомков."""
        return not self.children


class DecisionTreeClassifier:
    """
    Простейшее n-арное дерево решений с выбором признака по приросту информации.

    Рассматривает случайный поднабор признаков (sqrt(n)), заданный при обучении.
    """

    def __init__(self, feature_subset_size: int, rng):
        self.feature_subset_size = feature_subset_size
        self.rng = rng
        self.root: Optional[DecisionTreeNode] = None
        self.selected_features: List[str] = []

    @staticmethod
    def _entropy(labels: Sequence[bool]) -> float:
        total = len(labels)
        if total == 0:
            return 0.0
        positives = sum(labels)
        negatives = total - positives
        ent = 0.0
        for count in (positives, negatives):
            if count == 0:
                continue
            prob = count / total
            ent -= prob * math.log2(prob)
        return ent

    @staticmethod
    def _information_gain(
        samples: Sequence[Dict[str, int]],
        labels: Sequence[bool],
        feature: str,
    ) -> float:
        base_entropy = DecisionTreeClassifier._entropy(labels)
        total = len(samples)
        subsets: Dict[Any, List[int]] = {}
        for idx, sample in enumerate(samples):
            value = sample[feature]
            subsets.setdefault(value, []).append(idx)

        weighted_entropy = 0.0
        for subset_indices in subsets.values():
            subset_labels = [labels[i] for i in subset_indices]
            weight = len(subset_indices) / total
            weighted_entropy += weight * DecisionTreeClassifier._entropy(subset_labels)
        return base_entropy - weighted_entropy

    def fit(
        self,
        samples: List[Dict[str, int]],
        labels: List[bool],
        feature_names: Iterable[str],
    ) -> None:
        """
        Обучает дерево на выборке, случайно выбирая подмножество признаков.

        Args:
            samples: список словарей признаков.
            labels: бинарные метки.
            feature_names: полный список признаков, из которого выбирается поднабор.
        """
        available = list(feature_names)
        subset_size = min(len(available), max(1, self.feature_subset_size))
        self.selected_features = self.rng.sample(available, subset_size)
        self.root = self._build_tree(samples, labels, self.selected_features)

    def _build_tree(
        self,
        samples: List[Dict[str, int]],
        labels: List[bool],
        available_features: List[str],
    ) -> DecisionTreeNode:
        positives = sum(labels)
        probability = positives / len(labels)
        majority_label = probability >= 0.5

        if probability in (0.0, 1.0) or not available_features:
            return DecisionTreeNode(None, majority_label, probability)

        gains = [
            (self._information_gain(samples, labels, feature), feature)
            for feature in available_features
        ]
        best_gain, best_feature = max(gains, key=lambda x: x[0])
        if best_gain <= 0:
            return DecisionTreeNode(None, majority_label, probability)

        node = DecisionTreeNode(best_feature, majority_label, probability)
        remaining_features = [f for f in available_features if f != best_feature]
        subsets: Dict[Any, List[int]] = {}
        for idx, sample in enumerate(samples):
            subsets.setdefault(sample[best_feature], []).append(idx)

        for value, subset_indices in subsets.items():
            child_samples = [samples[i] for i in subset_indices]
            child_labels = [labels[i] for i in subset_indices]
            node.children[value] = self._build_tree(child_samples, child_labels, remaining_features)
        return node

    def predict_proba(self, sample: Dict[str, int]) -> float:
        """Возвращает вероятность положительного класса для одного объекта."""
        if not self.root:
            raise RuntimeError("Модель не обучена.")
        return self._predict_proba_node(self.root, sample)

    def _predict_proba_node(self, node: DecisionTreeNode, sample: Dict[str, int]) -> float:
        if node.feature is None or node.is_leaf():
            return node.probability
        value = sample.get(node.feature)
        child = node.children.get(value)
        if child:
            return self._predict_proba_node(child, sample)
        # Если встретили unseen-значение, используем априорную вероятность узла.
        return node.probability

    def predict(self, sample: Dict[str, int]) -> bool:
        """Возвращает предсказанный класс для одного объекта."""
        return self.predict_proba(sample) >= 0.5
