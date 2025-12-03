"""
Построение графиков ROC и PR по заранее посчитанным точкам.
"""

from typing import Iterable, Tuple

import matplotlib.pyplot as plt


class Plotter:
    """Статические методы для сохранения ROC/PR графиков в PNG."""

    @staticmethod
    def plot_roc(points: Iterable[Tuple[float, float]], path: str) -> None:
        pts = list(points)
        if not pts:
            print("ROC-график не построен: недостаточно данных для кривой.")
            return

        xs, ys = zip(*pts)
        plt.figure()
        plt.plot(xs, ys, label="ROC")
        plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC-кривая")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(path)
        plt.close()

    @staticmethod
    def plot_pr(points: Iterable[Tuple[float, float]], path: str) -> None:
        pts = list(points)
        if not pts:
            print("PR-график не построен: отсутствуют положительные объекты.")
            return

        recalls, precisions = zip(*pts)
        plt.figure()
        plt.plot(recalls, precisions, label="Precision-Recall")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("PR-кривая")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(path)
        plt.close()
