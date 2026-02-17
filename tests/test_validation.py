"""Tests for utils/validation.py."""

import json

from ml_benchmark.utils.validation import validate_dataset_file


class TestValidateDatasetFile:
    def test_valid_file(self, tmp_path):
        path = tmp_path / "valid.json"
        data = [
            {"question": "квартира у метро Сокол", "label": "GEO"},
            {"question": "рядом с парком", "label": "TAG"},
        ]
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

        report = validate_dataset_file(path)
        assert report.is_valid is True
        assert report.geo_count == 1
        assert report.tag_count == 1
        assert report.errors == []

    def test_nonexistent_file(self, tmp_path):
        path = tmp_path / "missing.json"
        report = validate_dataset_file(path)
        assert report.is_valid is False
        assert any("не найден" in e for e in report.errors)

    def test_invalid_json(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text("{invalid}", encoding="utf-8")
        report = validate_dataset_file(path)
        assert report.is_valid is False
        assert any("JSON" in e for e in report.errors)

    def test_non_array_root(self, tmp_path):
        path = tmp_path / "obj.json"
        path.write_text('{"key": "value"}', encoding="utf-8")
        report = validate_dataset_file(path)
        assert report.is_valid is False
        assert any("массивом" in e for e in report.errors)

    def test_empty_array(self, tmp_path):
        path = tmp_path / "empty.json"
        path.write_text("[]", encoding="utf-8")
        report = validate_dataset_file(path)
        assert report.is_valid is False
        assert any("Пустой" in e for e in report.errors)

    def test_missing_question(self, tmp_path):
        path = tmp_path / "no_q.json"
        data = [{"label": "GEO"}]
        path.write_text(json.dumps(data), encoding="utf-8")
        report = validate_dataset_file(path)
        assert report.is_valid is False
        assert any("question" in e for e in report.errors)

    def test_missing_label(self, tmp_path):
        path = tmp_path / "no_label.json"
        data = [{"question": "test"}]
        path.write_text(json.dumps(data), encoding="utf-8")
        report = validate_dataset_file(path)
        assert report.is_valid is False
        assert any("label" in e for e in report.errors)

    def test_invalid_label(self, tmp_path):
        path = tmp_path / "bad_label.json"
        data = [{"question": "test", "label": "INVALID"}]
        path.write_text(json.dumps(data), encoding="utf-8")
        report = validate_dataset_file(path)
        assert report.is_valid is False
        assert any("GEO|TAG" in e for e in report.errors)

    def test_empty_question(self, tmp_path):
        path = tmp_path / "empty_q.json"
        data = [{"question": "", "label": "GEO"}]
        path.write_text(json.dumps(data), encoding="utf-8")
        report = validate_dataset_file(path)
        assert report.is_valid is False

    def test_non_dict_items(self, tmp_path):
        path = tmp_path / "strings.json"
        data = ["just a string", 42]
        path.write_text(json.dumps(data), encoding="utf-8")
        report = validate_dataset_file(path)
        assert report.is_valid is False
        assert any("объектом" in e for e in report.errors)

    def test_error_truncation(self, tmp_path):
        path = tmp_path / "many_errors.json"
        data = [{"bad": "item"} for _ in range(20)]
        path.write_text(json.dumps(data), encoding="utf-8")
        report = validate_dataset_file(path)
        assert report.is_valid is False
        # Errors are truncated at around 10-12
        assert len(report.errors) <= 15
