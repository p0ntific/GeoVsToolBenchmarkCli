"""Tests for core/converter.py."""

import json

from ml_benchmark.core.converter import DatasetConverter, TuningExample


class TestTuningExample:
    def test_to_dict(self):
        ex = TuningExample(
            request=[{"role": "system", "text": "prompt"}, {"role": "user", "text": "question"}],
            response="<tool_call>...</tool_call>",
        )
        d = ex.to_dict()
        assert "request" in d
        assert "response" in d
        assert len(d["request"]) == 2

    def test_to_jsonl_line(self):
        ex = TuningExample(
            request=[{"role": "user", "text": "test"}],
            response="response",
        )
        line = ex.to_jsonl_line()
        data = json.loads(line)
        assert data["request"][0]["text"] == "test"


class TestDatasetConverter:
    def setup_method(self):
        self.converter = DatasetConverter(system_prompt="Test system prompt")

    def test_convert_item_geo(self):
        example = self.converter._convert_item("квартира у метро Сокол", "GEO")
        assert example.request[0]["role"] == "system"
        assert example.request[1]["role"] == "user"
        assert "ResolveEntities" in example.response
        assert "SearchTags" not in example.response

    def test_convert_item_tag(self):
        example = self.converter._convert_item("рядом с парком", "TAG")
        assert "SearchTags" in example.response
        assert "ResolveEntities" not in example.response

    def test_generate_thinking_geo(self):
        thinking = self.converter._generate_thinking("GEO")
        assert "географическое" in thinking.lower() or "ResolveEntities" in thinking

    def test_generate_thinking_tag(self):
        thinking = self.converter._generate_thinking("TAG")
        assert "характеристик" in thinking.lower() or "SearchTags" in thinking

    def test_generate_tool_call_geo(self):
        tc = self.converter._generate_tool_call("метро Сокол", "GEO")
        assert "ResolveEntities" in tc
        assert "метро Сокол" in tc

    def test_generate_tool_call_tag(self):
        tc = self.converter._generate_tool_call("рядом с парком", "TAG")
        assert "SearchTags" in tc

    def test_convert_from_benchmark(self, tmp_path):
        benchmark = [
            {"question": "квартира у метро Сокол", "label": "GEO"},
            {"question": "рядом с парком", "label": "TAG"},
            {"question": "жильё на Тверской", "label": "GEO"},
        ]
        input_path = tmp_path / "benchmark.json"
        input_path.write_text(json.dumps(benchmark, ensure_ascii=False), encoding="utf-8")

        output_path = tmp_path / "output.jsonl"
        count = self.converter.convert_from_benchmark(str(input_path), str(output_path))

        assert count == 3
        assert output_path.exists()

        lines = output_path.read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) == 3
        for line in lines:
            data = json.loads(line)
            assert "request" in data
            assert "response" in data
            assert len(data["request"]) == 2

    def test_convert_with_thinking_disabled(self, tmp_path):
        converter = DatasetConverter(system_prompt="prompt", include_thinking=False)
        example = converter._convert_item("test", "GEO")
        assert "<thinking>" not in example.response

    def test_convert_with_thinking_enabled(self):
        example = self.converter._convert_item("test", "GEO")
        assert "<thinking>" in example.response

    def test_validate_dataset_valid(self, tmp_path):
        path = tmp_path / "valid.jsonl"
        examples = [
            {
                "request": [{"role": "system", "text": "p"}, {"role": "user", "text": "q"}],
                "response": "ResolveEntities",
            },
            {"request": [{"role": "user", "text": "q2"}], "response": "SearchTags"},
        ]
        with open(path, "w", encoding="utf-8") as f:
            for ex in examples:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")

        report = self.converter.validate_dataset(str(path))
        assert report["valid_examples"] == 2
        assert report["invalid_examples"] == 0

    def test_validate_dataset_invalid_lines(self, tmp_path):
        path = tmp_path / "invalid.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            f.write("not valid json\n")
            f.write('{"request": "not a list", "response": "test"}\n')

        report = self.converter.validate_dataset(str(path))
        assert report["invalid_examples"] == 2
