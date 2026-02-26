"""Tests for models/dataset.py."""

import pytest
from pydantic import ValidationError

from ml_benchmark.models.dataset import DatasetItem, DatasetMeta, ValidationReport


class TestDatasetItem:
    def test_valid_geo(self):
        item = DatasetItem(question="квартира у метро Сокол", label="GEO")
        assert item.question == "квартира у метро Сокол"
        assert item.label == "GEO"

    def test_valid_tag(self):
        item = DatasetItem(question="рядом с парком", label="TAG")
        assert item.label == "TAG"

    def test_invalid_label(self):
        with pytest.raises(ValidationError):
            DatasetItem(question="test", label="INVALID")

    def test_serialization(self):
        item = DatasetItem(question="test", label="GEO")
        d = item.model_dump()
        assert d["question"] == "test"
        assert d["label"] == "GEO"


class TestDatasetMeta:
    def test_defaults(self):
        meta = DatasetMeta(name="test")
        assert meta.name == "test"
        assert meta.source == "generated"
        assert meta.item_count == 0
        assert meta.geo_count == 0
        assert meta.tag_count == 0
        assert meta.dataset_type == "benchmark"
        assert meta.data_source == "synthetic"
        assert meta.humanized is False

    def test_created_at_auto(self):
        meta = DatasetMeta(name="test")
        assert meta.created_at.endswith("Z")

    def test_serialization_roundtrip(self):
        meta = DatasetMeta(
            name="ds1",
            item_count=100,
            dataset_type="train",
            data_source="real",
        )
        d = meta.model_dump()
        restored = DatasetMeta(**d)
        assert restored.name == meta.name
        assert restored.item_count == 100
        assert restored.dataset_type == "train"
        assert restored.data_source == "real"


class TestValidationReport:
    def test_defaults(self):
        report = ValidationReport()
        assert report.is_valid is False
        assert report.total_items == 0
        assert report.geo_count == 0
        assert report.tag_count == 0
        assert report.errors == []
        assert report.warnings == []
