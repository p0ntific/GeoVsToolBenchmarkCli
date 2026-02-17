"""Генерация JSON-отчёта по pipeline."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ml_benchmark.storage.artifacts import ArtifactsManager
from ml_benchmark.storage.models_registry import ModelsRegistry


class Reporter:
    """Генератор сводного JSON-отчёта по всем экспериментам.

    Собирает данные о моделях, датасетах и оценках из ArtifactsManager
    и ModelsRegistry, формирует единый отчёт со сравнением результатов.
    """

    def __init__(self, artifacts: ArtifactsManager, registry: ModelsRegistry):
        self.artifacts = artifacts
        self.registry = registry

    def generate(self) -> dict[str, Any]:
        """Сгенерировать полный отчёт по всем экспериментам."""
        report: dict[str, Any] = {
            "generated_at": datetime.now(timezone.utc).isoformat() + "Z",
            "models": {},
            "datasets": {},
            "experiments": {},
            "comparison": {},
        }

        # Collect models
        for m in self.registry.list_all():
            report["models"][m.name] = {
                "provider": m.provider,
                "model": m.model or m.uri,
                "source": m.source,
                "description": m.description,
            }

        # Collect datasets
        for ds_name in self.artifacts.list_datasets():
            report["datasets"][ds_name] = self.artifacts.get_dataset_summary(ds_name)

        # Collect evaluations
        for eval_info in self.artifacts.list_all_evaluations():
            key = f"{eval_info['model']}__{eval_info['dataset']}"
            eval_data = self.artifacts.load_evaluation(Path(eval_info["eval_path"]))
            report["experiments"][key] = eval_data

        # Comparison
        if report["experiments"]:
            accuracies: dict[str, float] = {}
            for key, data in report["experiments"].items():
                metrics = data.get("metrics", data)
                acc = metrics.get("accuracy", 0)
                accuracies[key] = acc

            if accuracies:
                best_key = max(accuracies, key=accuracies.get)  # type: ignore[arg-type]
                report["comparison"] = {
                    "best_accuracy": {"experiment": best_key, "value": accuracies[best_key]},
                    "all_accuracies": accuracies,
                }

        return report

    def save(self, report: dict[str, Any], path: Path) -> Path:
        """Сохранить отчёт в JSON-файл."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        return path
