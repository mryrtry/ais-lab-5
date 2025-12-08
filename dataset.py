import csv
from dataclasses import dataclass
from typing import Dict, List


def _clean_field(name: str) -> str:
    return name.replace("\ufeff", "").strip()


@dataclass
class StudentDataset:
    features: List[Dict[str, int]]
    labels: List[bool]
    feature_names: List[str]

    @classmethod
    def from_csv(cls, path: str, success_threshold: int) -> "StudentDataset":
        features: List[Dict[str, int]] = []
        labels: List[bool] = []

        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for raw_row in reader:
                row = {_clean_field(k): v for k, v in raw_row.items()}
                label = int(row["GRADE"]) >= success_threshold
                labels.append(label)

                feature_values = {
                    k: int(v)
                    for k, v in row.items()
                    if k not in {"STUDENT ID", "GRADE"}
                }
                features.append(feature_values)

        feature_names = sorted(features[0].keys())
        return cls(features, labels, feature_names)
