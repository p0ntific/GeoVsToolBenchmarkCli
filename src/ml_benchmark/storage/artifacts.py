"""Менеджер артефактов — хранение датасетов, результатов, оценок."""

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ml_benchmark.models.dataset import DatasetMeta


class ArtifactsManager:
    """Управление артефактами.

    Структура:
        artifacts/datasets/{dataset_name}/dataset.json, meta.json
        artifacts/results/{model}--{dataset}--{timestamp}.jsonl
        artifacts/evaluations/{model}--{dataset}--{timestamp}.json
        artifacts/charts/{experiment_id}_{chart}.png
        artifacts/reports/report_{timestamp}.json
    """

    def __init__(self, base_dir: Path):
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)

    # === Датасеты ===

    def get_dataset_dir(self, dataset_name: str) -> Path:
        return self.base_dir / "datasets" / dataset_name

    def list_datasets(self) -> list[str]:
        """Список всех датасетов."""
        datasets_dir = self.base_dir / "datasets"
        if not datasets_dir.exists():
            return []
        return sorted(d.name for d in datasets_dir.iterdir() if d.is_dir())

    def dataset_exists(self, dataset_name: str) -> bool:
        return self.get_dataset_dir(dataset_name).exists()

    def delete_dataset(self, dataset_name: str) -> None:
        """Удалить датасет для перезаписи."""
        dataset_dir = self.get_dataset_dir(dataset_name)
        if dataset_dir.exists():
            shutil.rmtree(dataset_dir)

    def save_dataset(
        self,
        dataset_name: str,
        items: list[dict],
        meta: DatasetMeta,
    ) -> Path:
        """Сохранить dataset.json + meta.json."""
        dataset_dir = self.get_dataset_dir(dataset_name)
        dataset_dir.mkdir(parents=True, exist_ok=True)

        with open(dataset_dir / "dataset.json", "w", encoding="utf-8") as f:
            json.dump(items, f, ensure_ascii=False, indent=2)
        with open(dataset_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta.model_dump(), f, ensure_ascii=False, indent=2)

        return dataset_dir

    def load_dataset(self, dataset_name: str) -> tuple[list[dict], dict]:
        """Загрузить items и meta."""
        dataset_dir = self.get_dataset_dir(dataset_name)

        items: list[dict] = []
        meta: dict = {}

        dataset_path = dataset_dir / "dataset.json"
        meta_path = dataset_dir / "meta.json"

        if dataset_path.exists():
            with open(dataset_path, encoding="utf-8") as f:
                items = json.load(f)
        if meta_path.exists():
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)

        return items, meta

    def has_dataset(self, dataset_name: str) -> bool:
        d = self.get_dataset_dir(dataset_name)
        return (d / "dataset.json").exists()

    def get_dataset_summary(self, dataset_name: str) -> dict[str, Any]:
        """Сводка по датасету."""
        _, meta = self.load_dataset(dataset_name)
        return {
            "name": dataset_name,
            "item_count": meta.get("item_count", 0),
            "dataset_type": meta.get("dataset_type", "benchmark"),
            "data_source": meta.get("data_source", "synthetic"),
            "source": meta.get("source", "unknown"),
        }

    # === Результаты ===

    def save_results(self, model: str, dataset_name: str, results: list[dict]) -> Path:
        """Сохранить результаты inference."""
        results_dir = self.base_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M")
        path = results_dir / f"{model}--{dataset_name}--{ts}.jsonl"

        with open(path, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        return path

    def get_latest_results(self, model: str, dataset_name: str) -> Path | None:
        """Найти последний файл результатов."""
        results_dir = self.base_dir / "results"
        if not results_dir.exists():
            return None
        files = sorted(results_dir.glob(f"{model}--{dataset_name}--*.jsonl"))
        return files[-1] if files else None

    def load_results(self, path: Path) -> list[dict]:
        """Загрузить результаты из JSONL."""
        results = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    results.append(json.loads(line))
        return results

    def list_results_for_dataset(self, dataset_name: str) -> list[dict[str, str]]:
        """Список всех файлов результатов для датасета."""
        results_dir = self.base_dir / "results"
        if not results_dir.exists():
            return []
        result = []
        for f in sorted(results_dir.glob(f"*--{dataset_name}--*.jsonl")):
            parts = f.stem.split("--")
            if len(parts) >= 3:
                result.append(
                    {
                        "model": parts[0],
                        "dataset": parts[1],
                        "timestamp": parts[2],
                        "path": str(f),
                        "label": f"{parts[0]} ({parts[2]})",
                    }
                )
        return result

    # === Оценки ===

    def save_evaluation(self, model: str, dataset_name: str, metrics: dict) -> Path:
        eval_dir = self.base_dir / "evaluations"
        eval_dir.mkdir(parents=True, exist_ok=True)

        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M")
        path = eval_dir / f"{model}--{dataset_name}--{ts}.json"

        with open(path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)

        return path

    def get_latest_evaluation(self, model: str, dataset_name: str) -> Path | None:
        eval_dir = self.base_dir / "evaluations"
        if not eval_dir.exists():
            return None
        files = sorted(eval_dir.glob(f"{model}--{dataset_name}--*.json"))
        return files[-1] if files else None

    def load_evaluation(self, path: Path) -> dict:
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def list_all_evaluations(self) -> list[dict[str, str]]:
        """Список всех оценок с timestamp."""
        eval_dir = self.base_dir / "evaluations"
        if not eval_dir.exists():
            return []
        result = []
        for f in sorted(eval_dir.glob("*.json")):
            parts = f.stem.split("--")
            if len(parts) >= 3:
                ts = parts[2]
                result.append(
                    {
                        "model": parts[0],
                        "dataset": parts[1],
                        "timestamp": ts,
                        "eval_path": str(f),
                        "label": f"{parts[0]} / {parts[1]} ({ts})",
                    }
                )
        return result

    # === Графики ===

    def get_charts_dir(self) -> Path:
        d = self.base_dir / "charts"
        d.mkdir(parents=True, exist_ok=True)
        return d

    # === Отчёты ===

    def save_report(self, report: dict) -> Path:
        reports_dir = self.base_dir / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)

        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M")
        path = reports_dir / f"report_{ts}.json"

        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        return path

    def save_group_eval(self, report: dict, dataset_name: str | None = None) -> Path:
        """Сохранить отчёт групповой оценки моделей."""
        reports_dir = self.base_dir / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)

        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M")
        if dataset_name:
            path = reports_dir / f"group_eval_{dataset_name}_{ts}.json"
        else:
            path = reports_dir / f"group_eval_{ts}.json"

        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        return path

    def list_group_eval_reports(self) -> list[dict[str, str]]:
        """Список всех отчётов групповой оценки."""
        reports_dir = self.base_dir / "reports"
        if not reports_dir.exists():
            return []
        result = []
        for f in sorted(reports_dir.glob("group_eval_*.json")):
            result.append(
                {
                    "name": f.stem,
                    "path": str(f),
                }
            )
        return result
