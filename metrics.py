"""
Бинарные метрики без использования сторонних библиотек.
"""

from typing import Optional, Sequence, Tuple


class BinaryMetrics:
    """Рассчитывает accuracy, precision, recall, AUC-ROC и AUC-PR вручную."""

    @staticmethod
    def confusion_matrix(y_true: Sequence[bool], y_pred: Sequence[bool]) -> Tuple[int, int, int, int]:
        """Возвращает (TP, TN, FP, FN)."""
        tp = sum(t and p for t, p in zip(y_true, y_pred))
        tn = sum((not t) and (not p) for t, p in zip(y_true, y_pred))
        fp = sum((not t) and p for t, p in zip(y_true, y_pred))
        fn = sum(t and (not p) for t, p in zip(y_true, y_pred))
        return tp, tn, fp, fn

    @staticmethod
    def accuracy(y_true: Sequence[bool], y_pred: Sequence[bool]) -> float:
        correct = sum(t == p for t, p in zip(y_true, y_pred))
        return correct / len(y_true)

    @staticmethod
    def precision(y_true: Sequence[bool], y_pred: Sequence[bool]) -> float:
        tp, _, fp, _ = BinaryMetrics.confusion_matrix(y_true, y_pred)
        if tp + fp == 0:
            return 0.0
        return tp / (tp + fp)

    @staticmethod
    def recall(y_true: Sequence[bool], y_pred: Sequence[bool]) -> float:
        tp, _, _, fn = BinaryMetrics.confusion_matrix(y_true, y_pred)
        if tp + fn == 0:
            return 0.0
        return tp / (tp + fn)

    @staticmethod
    def auc_roc(y_true: Sequence[bool], scores: Sequence[float]) -> Optional[float]:
        positives = sum(y_true)
        negatives = len(y_true) - positives
        if positives == 0 or negatives == 0:
            return None

        pairs = sorted(zip(scores, y_true), key=lambda x: x[0], reverse=True)
        tp = fp = 0
        prev_tpr = prev_fpr = 0.0
        area = 0.0

        for _, label in pairs:
            if label:
                tp += 1
            else:
                fp += 1
            tpr = tp / positives
            fpr = fp / negatives
            # Площадь трапеции между соседними точками.
            area += (fpr - prev_fpr) * (tpr + prev_tpr) / 2
            prev_tpr, prev_fpr = tpr, fpr
        return area

    @staticmethod
    def auc_pr(y_true: Sequence[bool], scores: Sequence[float]) -> Optional[float]:
        positives = sum(y_true)
        if positives == 0:
            return None

        pairs = sorted(zip(scores, y_true), key=lambda x: x[0], reverse=True)
        tp = fp = 0
        prev_recall = 0.0
        prev_precision = 1.0
        area = 0.0

        for _, label in pairs:
            if label:
                tp += 1
            else:
                fp += 1
            recall_value = tp / positives
            precision_value = tp / (tp + fp)
            # Площадь трапеции на графике precision-recall.
            area += (recall_value - prev_recall) * (precision_value + prev_precision) / 2
            prev_recall, prev_precision = recall_value, precision_value
        return area

    @staticmethod
    def roc_curve_points(y_true: Sequence[bool], scores: Sequence[float]):
        """
        Возвращает список точек (FPR, TPR) для ROC-кривой.

        Если нет как минимум одного положительного и отрицательного примера,
        возвращает пустой список.
        """
        positives = sum(y_true)
        negatives = len(y_true) - positives
        if positives == 0 or negatives == 0:
            return []

        pairs = sorted(zip(scores, y_true), key=lambda x: x[0], reverse=True)
        tp = fp = 0
        points = [(0.0, 0.0)]

        for _, label in pairs:
            if label:
                tp += 1
            else:
                fp += 1
            tpr = tp / positives
            fpr = fp / negatives
            points.append((fpr, tpr))
        return points

    @staticmethod
    def pr_curve_points(y_true: Sequence[bool], scores: Sequence[float]):
        """
        Возвращает список точек (recall, precision) для PR-кривой.

        Если отсутствуют положительные объекты, возвращает пустой список.
        """
        positives = sum(y_true)
        if positives == 0:
            return []

        pairs = sorted(zip(scores, y_true), key=lambda x: x[0], reverse=True)
        tp = fp = 0
        points = [(0.0, 1.0)]  # стартовая точка

        for _, label in pairs:
            if label:
                tp += 1
            else:
                fp += 1
            recall_value = tp / positives
            precision_value = tp / (tp + fp) if (tp + fp) > 0 else 1.0
            points.append((recall_value, precision_value))
        return points
