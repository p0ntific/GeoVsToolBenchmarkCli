"""Tests for core/evaluator.py — ToolCallParser, MetricsCollector, Evaluator."""

import json

from ml_benchmark.core.evaluator import (
    BenchmarkItem,
    Evaluator,
    MetricsCollector,
    ParsedToolCall,
    ParseResult,
    ToolCallParser,
)
from ml_benchmark.models.experiment import InferenceResult
from ml_benchmark.models.metrics import EvaluationMetrics

# ==================== ToolCallParser ====================


class TestParsedToolCall:
    def test_valid(self):
        tc = ParsedToolCall(name="ResolveEntities", arguments={"text": "test"})
        assert tc.is_valid is True

    def test_invalid_with_error(self):
        tc = ParsedToolCall(name="ResolveEntities", parse_error="bad json")
        assert tc.is_valid is False

    def test_invalid_empty_name(self):
        tc = ParsedToolCall(name="")
        assert tc.is_valid is False


class TestParseResult:
    def test_first_tool(self):
        r = ParseResult(tool_calls=[ParsedToolCall(name="SearchTags")])
        assert r.first_tool == "SearchTags"

    def test_first_tool_empty(self):
        r = ParseResult()
        assert r.first_tool is None

    def test_tool_names(self):
        r = ParseResult(
            tool_calls=[
                ParsedToolCall(name="ResolveEntities"),
                ParsedToolCall(name="SearchTags"),
            ]
        )
        assert r.tool_names == ["ResolveEntities", "SearchTags"]

    def test_valid_tool_calls(self):
        r = ParseResult(
            tool_calls=[
                ParsedToolCall(name="ResolveEntities"),
                ParsedToolCall(name="Bad", parse_error="err"),
            ]
        )
        assert len(r.valid_tool_calls) == 1


class TestToolCallParser:
    def setup_method(self):
        self.parser = ToolCallParser()

    def test_parse_single_tool_call(self):
        response = """<tool_call>
<name>ResolveEntities</name>
<arguments>{"text": "метро Сокол"}</arguments>
</tool_call>"""
        result = self.parser.parse(response)
        assert result.has_tool_calls
        assert len(result.tool_calls) == 1
        assert result.first_tool == "ResolveEntities"
        assert result.tool_calls[0].arguments == {"text": "метро Сокол"}

    def test_parse_multiple_tool_calls(self):
        response = """<tool_call>
<name>ResolveEntities</name>
<arguments>{"text": "Сокол"}</arguments>
</tool_call>
<tool_call>
<name>SearchTags</name>
<arguments>{"text": "парк"}</arguments>
</tool_call>"""
        result = self.parser.parse(response)
        assert len(result.tool_calls) == 2
        assert result.tool_names == ["ResolveEntities", "SearchTags"]

    def test_parse_with_thinking(self):
        response = """<thinking>
Вижу конкретное название метро.
</thinking>

<tool_call>
<name>ResolveEntities</name>
<arguments>{"text": "метро Сокол"}</arguments>
</tool_call>"""
        result = self.parser.parse(response)
        assert result.has_tool_calls
        assert "конкретное название" in result.thinking_content
        assert result.first_tool == "ResolveEntities"

    def test_parse_with_observing(self):
        response = """<observing>
Some observation
</observing>
<tool_call>
<name>SearchTags</name>
<arguments>{"text": "test"}</arguments>
</tool_call>"""
        result = self.parser.parse(response)
        assert "Some observation" in result.observing_content

    def test_parse_empty_string(self):
        result = self.parser.parse("")
        assert not result.has_tool_calls
        assert result.first_tool is None

    def test_parse_no_tool_calls(self):
        result = self.parser.parse("Just a plain text response without any tool calls.")
        assert not result.has_tool_calls

    def test_parse_malformed_json(self):
        response = """<tool_call>
<name>ResolveEntities</name>
<arguments>{invalid json}</arguments>
</tool_call>"""
        result = self.parser.parse(response)
        assert result.has_tool_calls
        assert result.tool_calls[0].arguments == {}
        assert result.tool_calls[0].parse_error is not None
        assert len(result.parse_errors) == 1

    def test_parse_empty_arguments(self):
        response = """<tool_call>
<name>SearchTags</name>
<arguments></arguments>
</tool_call>"""
        result = self.parser.parse(response)
        assert result.has_tool_calls
        assert result.tool_calls[0].arguments == {}
        assert result.tool_calls[0].parse_error is None

    def test_parse_trailing_comma_json(self):
        response = """<tool_call>
<name>ResolveEntities</name>
<arguments>{"text": "test",}</arguments>
</tool_call>"""
        result = self.parser.parse(response)
        assert result.tool_calls[0].arguments == {"text": "test"}

    def test_normalize_tool_name_case_insensitive(self):
        assert self.parser._normalize_tool_name("resolveentities") == "ResolveEntities"
        assert self.parser._normalize_tool_name("SEARCHTAGS") == "SearchTags"
        assert self.parser._normalize_tool_name("ResolveEntities") == "ResolveEntities"

    def test_normalize_tool_name_unknown(self):
        assert self.parser._normalize_tool_name("UnknownTool") == "UnknownTool"

    def test_extract_first_tool(self):
        response = """<tool_call>
<name>SearchTags</name>
<arguments>{"text": "test"}</arguments>
</tool_call>"""
        assert self.parser.extract_first_tool(response) == "SearchTags"

    def test_extract_first_tool_none(self):
        assert self.parser.extract_first_tool("no tool calls here") is None

    def test_parse_batch(self):
        responses = {
            "q1": '<tool_call><name>ResolveEntities</name><arguments>{"t":"a"}</arguments></tool_call>',
            "q2": '<tool_call><name>SearchTags</name><arguments>{"t":"b"}</arguments></tool_call>',
            "q3": "no tool call",
        }
        results = self.parser.parse_batch(responses)
        assert len(results) == 3
        assert results["q1"].first_tool == "ResolveEntities"
        assert results["q2"].first_tool == "SearchTags"
        assert results["q3"].first_tool is None

    def test_strict_mode_known_tool(self):
        parser = ToolCallParser(strict=True)
        response = """<tool_call>
<name>ResolveEntities</name>
<arguments>{"text": "test"}</arguments>
</tool_call>"""
        result = parser.parse(response)
        assert result.tool_calls[0].is_valid

    def test_strict_mode_unknown_tool(self):
        parser = ToolCallParser(strict=True)
        response = """<tool_call>
<name>UnknownTool</name>
<arguments>{"text": "test"}</arguments>
</tool_call>"""
        result = parser.parse(response)
        assert not result.tool_calls[0].is_valid
        assert "Неизвестный инструмент" in result.tool_calls[0].parse_error

    def test_other_content_extracted(self):
        response = """Some preamble text.

<tool_call>
<name>SearchTags</name>
<arguments>{}</arguments>
</tool_call>

Some trailing text."""
        result = self.parser.parse(response)
        assert "preamble" in result.other_content
        assert "trailing" in result.other_content


# ==================== MetricsCollector ====================


class TestMetricsCollector:
    def test_perfect_predictions(self):
        collector = MetricsCollector(known_labels=["ResolveEntities", "SearchTags"])
        collector.add_sample("ResolveEntities", "ResolveEntities", "q1")
        collector.add_sample("SearchTags", "SearchTags", "q2")
        collector.add_sample("ResolveEntities", "ResolveEntities", "q3")
        collector.add_sample("SearchTags", "SearchTags", "q4")

        metrics = collector.compute()
        assert metrics.accuracy == 1.0
        assert metrics.correct == 4
        assert metrics.incorrect == 0
        assert metrics.no_prediction == 0

    def test_all_wrong(self):
        collector = MetricsCollector(known_labels=["ResolveEntities", "SearchTags"])
        collector.add_sample("SearchTags", "ResolveEntities", "q1")
        collector.add_sample("ResolveEntities", "SearchTags", "q2")

        metrics = collector.compute()
        assert metrics.accuracy == 0.0
        assert metrics.incorrect == 2

    def test_mixed_predictions(self):
        collector = MetricsCollector(known_labels=["ResolveEntities", "SearchTags"])
        collector.add_sample("ResolveEntities", "ResolveEntities", "q1")
        collector.add_sample("SearchTags", "SearchTags", "q2")
        collector.add_sample("SearchTags", "ResolveEntities", "q3")  # wrong
        collector.add_sample("ResolveEntities", "SearchTags", "q4")  # wrong

        metrics = collector.compute()
        assert metrics.accuracy == 0.5
        assert metrics.correct == 2
        assert metrics.incorrect == 2

    def test_no_prediction(self):
        collector = MetricsCollector(known_labels=["ResolveEntities", "SearchTags"])
        collector.add_sample(None, "ResolveEntities", "q1")
        collector.add_sample("SearchTags", "SearchTags", "q2")

        metrics = collector.compute()
        assert metrics.no_prediction == 1
        assert metrics.correct == 1

    def test_empty_string_as_no_prediction(self):
        collector = MetricsCollector(known_labels=["ResolveEntities", "SearchTags"])
        collector.add_sample("", "ResolveEntities", "q1")

        metrics = collector.compute()
        assert metrics.no_prediction == 1

    def test_confusion_matrix(self):
        collector = MetricsCollector(known_labels=["ResolveEntities", "SearchTags"])
        collector.add_sample("ResolveEntities", "ResolveEntities", "q1")
        collector.add_sample("ResolveEntities", "ResolveEntities", "q2")
        collector.add_sample("SearchTags", "ResolveEntities", "q3")  # FP for SearchTags, FN for RE
        collector.add_sample("SearchTags", "SearchTags", "q4")

        metrics = collector.compute()
        assert metrics.confusion_matrix is not None
        cm = metrics.confusion_matrix
        assert "ResolveEntities" in cm.labels
        assert "SearchTags" in cm.labels

    def test_precision_recall_f1(self):
        # 3 RE correct, 1 RE wrong (predicted ST), 2 ST correct, 1 ST wrong (predicted RE)
        collector = MetricsCollector(known_labels=["ResolveEntities", "SearchTags"])
        collector.add_sample("ResolveEntities", "ResolveEntities")
        collector.add_sample("ResolveEntities", "ResolveEntities")
        collector.add_sample("ResolveEntities", "ResolveEntities")
        collector.add_sample("SearchTags", "ResolveEntities")  # error
        collector.add_sample("SearchTags", "SearchTags")
        collector.add_sample("SearchTags", "SearchTags")
        collector.add_sample("ResolveEntities", "SearchTags")  # error

        metrics = collector.compute()
        # RE: TP=3, FP=1 (predicted RE when actual was ST), FN=1 (actual RE predicted as ST)
        # Precision RE = 3/(3+1) = 0.75
        # Recall RE = 3/(3+1) = 0.75
        re_metrics = metrics.class_metrics["ResolveEntities"]
        assert re_metrics.precision == 0.75
        assert re_metrics.recall == 0.75

    def test_reset(self):
        collector = MetricsCollector()
        collector.add_sample("RE", "RE")
        assert len(collector.samples) == 1
        collector.reset()
        assert len(collector.samples) == 0

    def test_error_examples(self):
        collector = MetricsCollector(known_labels=["ResolveEntities", "SearchTags"])
        collector.add_sample("SearchTags", "ResolveEntities", "q1", "test question")
        metrics = collector.compute()
        assert "ResolveEntities -> SearchTags" in metrics.error_by_type

    def test_empty_samples(self):
        collector = MetricsCollector()
        metrics = collector.compute()
        assert metrics.total_samples == 0
        assert metrics.accuracy == 0.0


# ==================== BenchmarkItem ====================


class TestBenchmarkItem:
    def test_expected_tool_geo(self):
        item = BenchmarkItem(id="q1", question="test", label="GEO")
        assert item.expected_first_tool == "ResolveEntities"

    def test_expected_tool_tag(self):
        item = BenchmarkItem(id="q1", question="test", label="TAG")
        assert item.expected_first_tool == "SearchTags"


# ==================== Evaluator ====================


class TestEvaluator:
    def test_evaluate_perfect(self, sample_benchmark_items, sample_inference_results):
        evaluator = Evaluator()
        metrics = evaluator.evaluate(sample_inference_results, sample_benchmark_items)

        assert metrics.accuracy == 1.0
        assert metrics.correct == 3
        assert metrics.total_samples == 3

    def test_evaluate_with_errors(self, sample_benchmark_items):
        # Create wrong predictions
        wrong_results = [
            InferenceResult(
                question_id="q_00000",
                question="квартира у метро Сокол",
                response='<tool_call><name>SearchTags</name><arguments>{"t":"x"}</arguments></tool_call>',
                model="m",
            ),
            InferenceResult(
                question_id="q_00001",
                question="квартира рядом с парком",
                response='<tool_call><name>ResolveEntities</name><arguments>{"t":"x"}</arguments></tool_call>',
                model="m",
            ),
            InferenceResult(
                question_id="q_00002",
                question="жильё на Тверской",
                response='<tool_call><name>SearchTags</name><arguments>{"t":"x"}</arguments></tool_call>',
                model="m",
            ),
        ]
        evaluator = Evaluator()
        metrics = evaluator.evaluate(wrong_results, sample_benchmark_items)
        assert metrics.accuracy == 0.0
        assert metrics.incorrect == 3

    def test_evaluate_no_tool_call(self, sample_benchmark_items):
        results = [
            InferenceResult(
                question_id="q_00000",
                question="test",
                response="I don't know what to do",
                model="m",
            ),
        ]
        benchmark = [sample_benchmark_items[0]]
        evaluator = Evaluator()
        metrics = evaluator.evaluate(results, benchmark)
        assert metrics.no_prediction == 1

    def test_evaluate_stores_last_metrics(self, sample_benchmark_items, sample_inference_results):
        evaluator = Evaluator()
        evaluator.evaluate(sample_inference_results, sample_benchmark_items)
        assert evaluator.last_metrics is not None
        assert evaluator.last_metrics.accuracy == 1.0

    def test_evaluate_stores_details(self, sample_benchmark_items, sample_inference_results):
        evaluator = Evaluator()
        evaluator.evaluate(sample_inference_results, sample_benchmark_items, save_details=True)
        assert len(evaluator.last_details) == 3
        assert all(d["is_correct"] for d in evaluator.last_details)

    def test_evaluate_from_files(self, tmp_path, sample_benchmark_items, sample_inference_results):
        # Write predictions JSONL
        pred_path = tmp_path / "predictions.jsonl"
        with open(pred_path, "w", encoding="utf-8") as f:
            for r in sample_inference_results:
                f.write(json.dumps(r.model_dump(), ensure_ascii=False) + "\n")

        # Write benchmark JSON
        bench_path = tmp_path / "benchmark.json"
        items = [{"question": b.question, "label": b.label} for b in sample_benchmark_items]
        with open(bench_path, "w", encoding="utf-8") as f:
            json.dump(items, f, ensure_ascii=False)

        evaluator = Evaluator()
        metrics = evaluator.evaluate_from_files(str(pred_path), str(bench_path))
        assert metrics.accuracy == 1.0

    def test_save_results(self, tmp_path, sample_benchmark_items, sample_inference_results):
        evaluator = Evaluator()
        evaluator.evaluate(sample_inference_results, sample_benchmark_items)

        output = tmp_path / "eval.json"
        evaluator.save_results(str(output), experiment_id="test-exp")

        assert output.exists()
        with open(output, encoding="utf-8") as f:
            data = json.load(f)
        assert data["experiment_id"] == "test-exp"
        assert "metrics" in data

    def test_save_results_no_evaluation(self):
        import pytest

        evaluator = Evaluator()
        with pytest.raises(ValueError, match="Нет результатов"):
            evaluator.save_results("/tmp/none.json")

    def test_compare_experiments(self):
        from ml_benchmark.models.metrics import ClassMetrics

        baseline = EvaluationMetrics(
            accuracy=0.8,
            macro_f1=0.78,
            weighted_f1=0.79,
            class_metrics={"ResolveEntities": ClassMetrics(label="RE", precision=0.8, recall=0.8, f1_score=0.8)},
        )
        tuned = EvaluationMetrics(
            accuracy=0.95,
            macro_f1=0.94,
            weighted_f1=0.95,
            class_metrics={"ResolveEntities": ClassMetrics(label="RE", precision=0.95, recall=0.95, f1_score=0.95)},
        )

        evaluator = Evaluator()
        comparison = evaluator.compare_experiments({"baseline": baseline, "tuned": tuned})

        assert comparison["accuracy"]["baseline"] == 0.8
        assert comparison["accuracy"]["tuned"] == 0.95
        assert "improvement" in comparison
        assert comparison["improvement"]["accuracy_delta"] == pytest.approx(0.15)

    def test_get_error_analysis_no_results(self):
        evaluator = Evaluator()
        analysis = evaluator.get_error_analysis()
        assert "error" in analysis

    def test_get_error_analysis(self, sample_benchmark_items):
        results = [
            InferenceResult(
                question_id="q_00000",
                question="test",
                response="<tool_call><name>SearchTags</name><arguments>{}</arguments></tool_call>",
                model="m",
            ),
        ]
        evaluator = Evaluator()
        evaluator.evaluate(results, [sample_benchmark_items[0]])
        analysis = evaluator.get_error_analysis()
        assert analysis["total_errors"] > 0
        assert "error_patterns" in analysis


import pytest  # noqa: E402 — needed for parametrize marker at module level
