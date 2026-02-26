"""Tests for storage/artifacts.py."""

from ml_benchmark.models.dataset import DatasetMeta
from ml_benchmark.storage.artifacts import ArtifactsManager


class TestArtifactsManager:
    def setup_method(self, tmp_path=None):
        pass

    def _make_manager(self, tmp_path) -> ArtifactsManager:
        return ArtifactsManager(tmp_path / "artifacts")

    def test_save_and_load_dataset(self, tmp_path):
        am = self._make_manager(tmp_path)
        items = [
            {"question": "q1", "label": "GEO"},
            {"question": "q2", "label": "TAG"},
        ]
        meta = DatasetMeta(name="ds1", item_count=2, geo_count=1, tag_count=1)

        am.save_dataset("ds1", items, meta)

        loaded_items, loaded_meta = am.load_dataset("ds1")
        assert loaded_items == items
        assert loaded_meta["name"] == "ds1"
        assert loaded_meta["item_count"] == 2

    def test_list_datasets(self, tmp_path):
        am = self._make_manager(tmp_path)
        assert am.list_datasets() == []

        meta = DatasetMeta(name="ds1")
        am.save_dataset("ds1", [], meta)
        am.save_dataset("ds2", [], DatasetMeta(name="ds2"))

        datasets = am.list_datasets()
        assert "ds1" in datasets
        assert "ds2" in datasets

    def test_dataset_exists(self, tmp_path):
        am = self._make_manager(tmp_path)
        assert am.dataset_exists("ds1") is False

        am.save_dataset("ds1", [], DatasetMeta(name="ds1"))
        assert am.dataset_exists("ds1") is True

    def test_has_dataset(self, tmp_path):
        am = self._make_manager(tmp_path)
        assert am.has_dataset("ds1") is False

        am.save_dataset("ds1", [{"q": "test"}], DatasetMeta(name="ds1"))
        assert am.has_dataset("ds1") is True

    def test_delete_dataset(self, tmp_path):
        am = self._make_manager(tmp_path)
        am.save_dataset("ds1", [], DatasetMeta(name="ds1"))
        assert am.dataset_exists("ds1")

        am.delete_dataset("ds1")
        assert not am.dataset_exists("ds1")

    def test_get_dataset_summary(self, tmp_path):
        am = self._make_manager(tmp_path)
        meta = DatasetMeta(
            name="ds1",
            item_count=100,
            source="generated",
            dataset_type="benchmark",
            data_source="synthetic",
        )
        am.save_dataset("ds1", [], meta)

        summary = am.get_dataset_summary("ds1")
        assert summary["name"] == "ds1"
        assert summary["item_count"] == 100
        assert summary["dataset_type"] == "benchmark"
        assert summary["data_source"] == "synthetic"

    def test_save_and_load_results(self, tmp_path):
        am = self._make_manager(tmp_path)
        results = [
            {"question_id": "q1", "response": "r1"},
            {"question_id": "q2", "response": "r2"},
        ]

        path = am.save_results("model1", "ds1", results)
        assert path.exists()

        loaded = am.load_results(path)
        assert len(loaded) == 2
        assert loaded[0]["question_id"] == "q1"

    def test_get_latest_results(self, tmp_path):
        am = self._make_manager(tmp_path)
        assert am.get_latest_results("model1", "ds1") is None

        am.save_results("model1", "ds1", [{"q": "r"}])
        latest = am.get_latest_results("model1", "ds1")
        assert latest is not None

    def test_save_and_load_evaluation(self, tmp_path):
        am = self._make_manager(tmp_path)
        metrics = {"accuracy": 0.95, "macro_f1": 0.93}

        path = am.save_evaluation("model1", "ds1", metrics)
        assert path.exists()

        loaded = am.load_evaluation(path)
        assert loaded["accuracy"] == 0.95

    def test_list_all_evaluations(self, tmp_path):
        am = self._make_manager(tmp_path)
        assert am.list_all_evaluations() == []

        am.save_evaluation("model1", "ds1", {"accuracy": 0.9})

        evals = am.list_all_evaluations()
        assert len(evals) == 1
        assert evals[0]["model"] == "model1"
        assert evals[0]["dataset"] == "ds1"

    def test_get_charts_dir(self, tmp_path):
        am = self._make_manager(tmp_path)
        charts = am.get_charts_dir()
        assert charts.exists()
        assert charts.name == "charts"

    def test_save_report(self, tmp_path):
        am = self._make_manager(tmp_path)
        report = {"generated_at": "2024-01-01", "models": {}}

        path = am.save_report(report)
        assert path.exists()
        assert "report_" in path.name
