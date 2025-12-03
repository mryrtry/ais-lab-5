"""
Запускает полный эксперимент: загрузка данных, обучение дерева и оценка метрик.
"""

import math
import random
from typing import List, Optional

from dataset import StudentDataset
from metrics import BinaryMetrics
from model import DecisionTreeClassifier
from splitter import DatasetSplitter
from plots import Plotter


SUCCESS_THRESHOLD = 5  # грейд >= порога -> студент успешен
TEST_RATIO = 0.3
RANDOM_SEED = random.randint(0, 50)
ROC_PATH = "roc_curve.png"
PR_PATH = "pr_curve.png"


class ExperimentRunner:
    """Координирует загрузку, разбиение, обучение и вывод результатов."""

    def __init__(
        self,
        success_threshold: int = SUCCESS_THRESHOLD,
        test_ratio: float = TEST_RATIO,
        random_seed: int = RANDOM_SEED,
    ):
        self.success_threshold = success_threshold
        self.test_ratio = test_ratio
        self.rng = random.Random(random_seed)

    def run(self, csv_path: str = "data.csv") -> None:
        """Выполняет эксперимент от загрузки данных до печати метрик."""
        dataset = StudentDataset.from_csv(csv_path, self.success_threshold)
        subset_size = max(1, math.isqrt(len(dataset.feature_names)))

        split = DatasetSplitter.split(
            dataset.features, dataset.labels, self.test_ratio, self.rng
        )

        model = DecisionTreeClassifier(subset_size, self.rng)
        model.fit(split.x_train, split.y_train, dataset.feature_names)

        test_scores = [model.predict_proba(sample) for sample in split.x_test]
        test_preds = [score >= 0.5 for score in test_scores]

        acc = BinaryMetrics.accuracy(split.y_test, test_preds)
        prec = BinaryMetrics.precision(split.y_test, test_preds)
        rec = BinaryMetrics.recall(split.y_test, test_preds)
        roc = BinaryMetrics.auc_roc(split.y_test, test_scores)
        pr = BinaryMetrics.auc_pr(split.y_test, test_scores)
        roc_points = BinaryMetrics.roc_curve_points(split.y_test, test_scores)
        pr_points = BinaryMetrics.pr_curve_points(split.y_test, test_scores)

        Plotter.plot_roc(roc_points, ROC_PATH)
        Plotter.plot_pr(pr_points, PR_PATH)

        self._print_report(
            total=len(dataset.features),
            selected_features=model.selected_features,
            train_size=len(split.x_train),
            test_size=len(split.x_test),
            accuracy=acc,
            precision=prec,
            recall=rec,
            auc_roc=roc,
            auc_pr=pr,
            roc_path=ROC_PATH if roc_points else None,
            pr_path=PR_PATH if pr_points else None,
        )

    @staticmethod
    def _print_report(
        total: int,
        selected_features: List[str],
        train_size: int,
        test_size: int,
        accuracy: float,
        precision: float,
        recall: float,
        auc_roc: Optional[float],
        auc_pr: Optional[float],
        roc_path: Optional[str],
        pr_path: Optional[str],
    ) -> None:
        """Печатает конфигурацию эксперимента и метрики."""
        print(f"Всего объектов: {total}")
        print(f"Выбранные признаки (sqrt(n)): {selected_features}")
        print(f"Размер train: {train_size}, размер test: {test_size}")
        print(f"Accuracy: {accuracy:.3f}")
        print(f"Precision: {precision:.3f}")
        print(f"Recall: {recall:.3f}")
        print(f"AUC-ROC: {auc_roc:.3f}" if auc_roc is not None else "AUC-ROC: N/A")
        print(f"AUC-PR: {auc_pr:.3f}" if auc_pr is not None else "AUC-PR: N/A")
        if roc_path:
            print(f"ROC-график сохранен в {roc_path}")
        if pr_path:
            print(f"PR-график сохранен в {pr_path}")
