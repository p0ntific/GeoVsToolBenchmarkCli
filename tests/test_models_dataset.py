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
        assert meta.total_items == 0
        assert meta.train_count == 0
        assert meta.test_count == 0
        assert meta.geo_count == 0
        assert meta.tag_count == 0
        assert meta.humanized is False
        assert meta.split_ratio == 0.67

    def test_created_at_auto(self):
        meta = DatasetMeta(name="test")
        assert meta.created_at.endswith("Z")

    def test_serialization_roundtrip(self):
        meta = DatasetMeta(name="ds1", total_items=100, train_count=67, test_count=33)
        d = meta.model_dump()
        restored = DatasetMeta(**d)
        assert restored.name == meta.name
        assert restored.total_items == 100


class TestValidationReport:
    def test_defaults(self):
        report = ValidationReport()
        assert report.is_valid is False
        assert report.total_items == 0
        assert report.geo_count == 0
        assert report.tag_count == 0
        assert report.errors == []
        assert report.warnings == []
