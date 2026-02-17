"""Tests for core/splitter.py."""

from ml_benchmark.core.splitter import DataSplitter


class TestDataSplitter:
    def setup_method(self):
        self.splitter = DataSplitter()

    def test_basic_split_ratio(self, sample_dataset_items):
        train, test, stats = self.splitter.split(sample_dataset_items, train_ratio=0.67, seed=42)
        assert len(train) + len(test) == len(sample_dataset_items)
        assert stats["total"] == len(sample_dataset_items)
        assert stats["train_count"] == len(train)
        assert stats["test_count"] == len(test)

    def test_reproducibility(self, sample_dataset_items):
        train1, test1, _ = self.splitter.split(sample_dataset_items, seed=42)
        train2, test2, _ = self.splitter.split(sample_dataset_items, seed=42)
        assert train1 == train2
        assert test1 == test2

    def test_different_seeds(self, sample_dataset_items):
        train1, _, _ = self.splitter.split(sample_dataset_items, seed=42)
        train2, _, _ = self.splitter.split(sample_dataset_items, seed=123)
        assert train1 != train2

    def test_no_data_loss(self, sample_dataset_items):
        train, test, _ = self.splitter.split(sample_dataset_items, seed=42)
        all_items = train + test
        assert len(all_items) == len(sample_dataset_items)
        for item in sample_dataset_items:
            assert item in all_items

    def test_empty_data(self):
        train, test, stats = self.splitter.split([], seed=42)
        assert train == []
        assert test == []
        assert stats["total"] == 0

    def test_single_element(self):
        data = [{"question": "test", "label": "GEO"}]
        train, test, _stats = self.splitter.split(data, seed=42)
        assert len(train) + len(test) == 1

    def test_stats_contain_label_counts(self, sample_dataset_items):
        _, _, stats = self.splitter.split(sample_dataset_items, seed=42)
        assert "train_geo" in stats
        assert "train_tag" in stats
        assert "test_geo" in stats
        assert "test_tag" in stats
        total_geo = stats["train_geo"] + stats["test_geo"]
        total_tag = stats["train_tag"] + stats["test_tag"]
        expected_geo = sum(1 for x in sample_dataset_items if x["label"] == "GEO")
        expected_tag = sum(1 for x in sample_dataset_items if x["label"] == "TAG")
        assert total_geo == expected_geo
        assert total_tag == expected_tag

    def test_ratio_zero(self, sample_dataset_items):
        train, test, _ = self.splitter.split(sample_dataset_items, train_ratio=0.0, seed=42)
        assert len(train) == 0
        assert len(test) == len(sample_dataset_items)

    def test_ratio_one(self, sample_dataset_items):
        train, test, _ = self.splitter.split(sample_dataset_items, train_ratio=1.0, seed=42)
        assert len(train) == len(sample_dataset_items)
        assert len(test) == 0
