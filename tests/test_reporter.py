"""Tests for core/reporter.py."""

import json
from unittest.mock import MagicMock

from ml_benchmark.core.reporter import Reporter
from ml_benchmark.models.experiment import ModelInfo


class TestReporter:
    def _make_reporter(self):
        artifacts = MagicMock()
        registry = MagicMock()
        return Reporter(artifacts=artifacts, registry=registry), artifacts, registry

    def test_generate_with_models(self):
        reporter, artifacts, registry = self._make_reporter()
        registry.list_all.return_value = [
            ModelInfo(name="baseline", model="yandexgpt-5.1-pro", provider="zeliboba", source="config"),
        ]
        artifacts.list_datasets.return_value = []
        artifacts.list_all_evaluations.return_value = []

        report = reporter.generate()
        assert "generated_at" in report
        assert "baseline" in report["models"]
        assert report["models"]["baseline"]["provider"] == "zeliboba"

    def test_generate_with_datasets(self):
        reporter, artifacts, registry = self._make_reporter()
        registry.list_all.return_value = []
        artifacts.list_datasets.return_value = ["ds1"]
        artifacts.get_dataset_summary.return_value = {
            "name": "ds1",
            "item_count": 100,
            "dataset_type": "benchmark",
            "data_source": "synthetic",
        }
        artifacts.list_all_evaluations.return_value = []

        report = reporter.generate()
        assert "ds1" in report["datasets"]
        assert report["datasets"]["ds1"]["item_count"] == 100

    def test_generate_empty(self):
        reporter, artifacts, registry = self._make_reporter()
        registry.list_all.return_value = []
        artifacts.list_datasets.return_value = []
        artifacts.list_all_evaluations.return_value = []

        report = reporter.generate()
        assert report["models"] == {}
        assert report["datasets"] == {}
        assert report["experiments"] == {}

    def test_generate_with_evaluations(self):
        reporter, artifacts, registry = self._make_reporter()
        registry.list_all.return_value = []
        artifacts.list_datasets.return_value = []
        artifacts.list_all_evaluations.return_value = [
            {"model": "m1", "dataset": "ds1", "timestamp": "2024-01-01", "eval_path": "/tmp/eval.json"},
        ]
        artifacts.load_evaluation.return_value = {"accuracy": 0.95, "macro_f1": 0.93}

        report = reporter.generate()
        assert "m1__ds1" in report["experiments"]

    def test_generate_comparison(self):
        reporter, artifacts, registry = self._make_reporter()
        registry.list_all.return_value = []
        artifacts.list_datasets.return_value = []
        artifacts.list_all_evaluations.return_value = [
            {"model": "m1", "dataset": "ds1", "timestamp": "t1", "eval_path": "/tmp/e1.json"},
            {"model": "m2", "dataset": "ds1", "timestamp": "t2", "eval_path": "/tmp/e2.json"},
        ]
        artifacts.load_evaluation.side_effect = [
            {"accuracy": 0.8, "macro_f1": 0.78},
            {"accuracy": 0.95, "macro_f1": 0.93},
        ]

        report = reporter.generate()
        assert "best_accuracy" in report["comparison"]
        assert report["comparison"]["best_accuracy"]["value"] == 0.95

    def test_save(self, tmp_path):
        reporter, _, _ = self._make_reporter()
        report = {"generated_at": "2024-01-01", "models": {}}

        path = tmp_path / "report.json"
        result = reporter.save(report, path)

        assert result == path
        assert path.exists()
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        assert data["generated_at"] == "2024-01-01"
