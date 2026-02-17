"""Smoke tests for core/plotter.py — verify no exceptions and files created."""

import pytest

from ml_benchmark.core.plotter import PipelinePlots, ResultsVisualizer


class TestResultsVisualizer:
    def test_init_creates_dir(self, tmp_path):
        output = tmp_path / "charts"
        ResultsVisualizer(str(output))
        assert output.exists()

    def test_plot_accuracy_comparison(self, tmp_path):
        vis = ResultsVisualizer(str(tmp_path))
        metrics = {
            "exp1": {"accuracy": 0.85},
            "exp2": {"accuracy": 0.92},
        }
        vis.plot_accuracy_comparison(metrics)
        assert (tmp_path / "accuracy_comparison.png").exists()

    def test_plot_confusion_matrix(self, tmp_path):
        vis = ResultsVisualizer(str(tmp_path))
        cm = {
            "labels": ["ResolveEntities", "SearchTags"],
            "matrix": [[45, 5], [3, 47]],
        }
        path = vis.plot_confusion_matrix(cm, "test-exp")
        assert path is not None

    def test_plot_confusion_matrix_empty(self, tmp_path):
        vis = ResultsVisualizer(str(tmp_path))
        with pytest.raises(ValueError, match="Пустая матрица"):
            vis.plot_confusion_matrix({"labels": [], "matrix": []}, "test")

    def test_plot_per_class_metrics(self, tmp_path):
        vis = ResultsVisualizer(str(tmp_path))
        cm = {
            "ResolveEntities": {"precision": 0.9, "recall": 0.85, "f1_score": 0.87},
            "SearchTags": {"precision": 0.88, "recall": 0.92, "f1_score": 0.90},
        }
        path = vis.plot_per_class_metrics(cm, "test-exp")
        assert path is not None

    def test_plot_error_distribution(self, tmp_path):
        vis = ResultsVisualizer(str(tmp_path))
        errors = {
            "GEO -> TAG": 5,
            "TAG -> GEO": 3,
            "no_prediction": 2,
        }
        path = vis.plot_error_distribution(errors, "test-exp")
        assert path is not None

    def test_plot_improvement(self, tmp_path):
        vis = ResultsVisualizer(str(tmp_path))
        baseline = {"accuracy": 0.8, "macro_f1": 0.78, "weighted_f1": 0.79}
        tuned = {"accuracy": 0.95, "macro_f1": 0.94, "weighted_f1": 0.95}
        path = vis.plot_improvement(baseline, tuned)
        assert path is not None


class TestPipelinePlots:
    def test_init_creates_dir(self, tmp_path):
        output = tmp_path / "pipeline_charts"
        PipelinePlots(str(output))
        assert output.exists()

    def test_plot_benchmark_distribution(self, tmp_path):
        pp = PipelinePlots(str(tmp_path))
        pp.plot_benchmark_distribution(geo_count=750, tag_count=750)
        assert (tmp_path / "benchmark_distribution.png").exists()

    def test_plot_humanize_quality(self, tmp_path):
        pp = PipelinePlots(str(tmp_path))
        path = pp.plot_humanize_quality(total=100, changed=85)
        assert path is not None

    def test_plot_data_split(self, tmp_path):
        pp = PipelinePlots(str(tmp_path))
        path = pp.plot_data_split(
            train_count=670,
            test_count=330,
            train_geo=335,
            train_tag=335,
            test_geo=165,
            test_tag=165,
        )
        assert path is not None

    def test_plot_inference_results(self, tmp_path):
        pp = PipelinePlots(str(tmp_path))
        experiments = {
            "baseline": {"total": 100, "success": 95, "duration_sec": 60},
            "tuned": {"total": 100, "success": 99, "duration_sec": 55},
        }
        path = pp.plot_inference_results(experiments)
        assert path is not None

    def test_plot_classification_metrics(self, tmp_path):
        pp = PipelinePlots(str(tmp_path))
        metrics = {
            "accuracy": 0.95,
            "macro_f1": 0.94,
            "weighted_f1": 0.95,
            "correct": 95,
            "incorrect": 5,
            "class_metrics": {
                "ResolveEntities": {"precision": 0.95, "recall": 0.93, "f1_score": 0.94},
                "SearchTags": {"precision": 0.92, "recall": 0.95, "f1_score": 0.93},
            },
            "confusion_matrix": {
                "labels": ["ResolveEntities", "SearchTags"],
                "matrix": [[47, 3], [2, 48]],
            },
        }
        path = pp.plot_classification_metrics(metrics, "test-exp")
        assert path is not None

    def test_plot_experiments_comparison(self, tmp_path):
        pp = PipelinePlots(str(tmp_path))
        experiments = {
            "baseline": {"accuracy": 0.8, "macro_f1": 0.78},
            "tuned": {"accuracy": 0.95, "macro_f1": 0.94},
        }
        path = pp.plot_experiments_comparison(experiments)
        assert path is not None
