"""
Точка входа: запускает эксперимент с деревом решений для данных студентов.
"""

from experiment import ExperimentRunner


def main() -> None:
    runner = ExperimentRunner()
    runner.run("data.csv")


if __name__ == "__main__":
    main()
