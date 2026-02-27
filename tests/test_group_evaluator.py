"""Тесты для core/group_evaluator.py."""

import json

import numpy as np
import pytest

from ml_benchmark.core.evaluator import BenchmarkItem
from ml_benchmark.core.group_evaluator import GroupEvaluator
from ml_benchmark.models.experiment import InferenceResult
from ml_benchmark.models.group_eval import BootstrapCI, GroupEvalReport


@pytest.fixture
def benchmark_items():
    return [
        BenchmarkItem(id="q_00000", question="квартира у метро Сокол", label="GEO"),
        BenchmarkItem(id="q_00001", question="квартира с балконом", label="TAG"),
        BenchmarkItem(id="q_00002", question="жильё на Тверской", label="GEO"),
        BenchmarkItem(id="q_00003", question="квартира с камином", label="TAG"),
    ]


@pytest.fixture
def perfect_predictions():
    return [
        InferenceResult(
            question_id="q_00000",
            question="квартира у метро Сокол",
            response='<tool_call><name>ResolveEntities</name><arguments>{"t":"a"}</arguments></tool_call>',
            model="m1",
        ),
        InferenceResult(
            question_id="q_00001",
            question="квартира с балконом",
            response='<tool_call><name>SearchTags</name><arguments>{"t":"b"}</arguments></tool_call>',
            model="m1",
        ),
        InferenceResult(
            question_id="q_00002",
            question="жильё на Тверской",
            response='<tool_call><name>ResolveEntities</name><arguments>{"t":"c"}</arguments></tool_call>',
            model="m1",
        ),
        InferenceResult(
            question_id="q_00003",
            question="квартира с камином",
            response='<tool_call><name>SearchTags</name><arguments>{"t":"d"}</arguments></tool_call>',
            model="m1",
        ),
    ]


@pytest.fixture
def half_wrong_predictions():
    return [
        InferenceResult(
            question_id="q_00000",
            question="квартира у метро Сокол",
            response='<tool_call><name>SearchTags</name><arguments>{}</arguments></tool_call>',
            model="m2",
        ),
        InferenceResult(
            question_id="q_00001",
            question="квартира с балконом",
            response='<tool_call><name>SearchTags</name><arguments>{}</arguments></tool_call>',
            model="m2",
        ),
        InferenceResult(
            question_id="q_00002",
            question="жильё на Тверской",
            response='<tool_call><name>SearchTags</name><arguments>{}</arguments></tool_call>',
            model="m2",
        ),
        InferenceResult(
            question_id="q_00003",
            question="квартира с камином",
            response='<tool_call><name>SearchTags</name><arguments>{}</arguments></tool_call>',
            model="m2",
        ),
    ]


def _write_predictions(path, predictions):
    with open(path, "w", encoding="utf-8") as f:
        for p in predictions:
            f.write(json.dumps(p.model_dump(), ensure_ascii=False) + "\n")


def _write_benchmark(path, items):
    data = [{"question": i.question, "label": i.label} for i in items]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


class TestGroupEvaluatorInit:
    def test_default_params(self):
        ge = GroupEvaluator()
        assert ge.n_bootstrap == 1000
        assert ge.alpha == 0.05

    def test_custom_params(self):
        ge = GroupEvaluator(n_bootstrap=100, alpha=0.01, seed=123)
        assert ge.n_bootstrap == 100
        assert ge.alpha == 0.01


class TestBuildBinaryMatrix:
    def test_perfect_model(self, benchmark_items, perfect_predictions):
        ge = GroupEvaluator()
        q_ids, matrix = ge._build_binary_matrix([perfect_predictions], ["m1"], benchmark_items)
        assert len(q_ids) == 4
        assert all(row[0] == 1 for row in matrix)

    def test_half_wrong_model(self, benchmark_items, half_wrong_predictions):
        ge = GroupEvaluator()
        _q_ids, matrix = ge._build_binary_matrix([half_wrong_predictions], ["m2"], benchmark_items)
        correct_count = sum(row[0] for row in matrix)
        assert correct_count == 2

    def test_two_models(self, benchmark_items, perfect_predictions, half_wrong_predictions):
        ge = GroupEvaluator()
        _q_ids, matrix = ge._build_binary_matrix(
            [perfect_predictions, half_wrong_predictions],
            ["m1", "m2"],
            benchmark_items,
        )
        assert len(matrix) == 4
        assert len(matrix[0]) == 2
        assert sum(row[0] for row in matrix) == 4
        assert sum(row[1] for row in matrix) == 2

    def test_missing_prediction(self, benchmark_items):
        partial = [
            InferenceResult(
                question_id="q_00000",
                question="тест",
                response='<tool_call><name>ResolveEntities</name><arguments>{}</arguments></tool_call>',
                model="m",
            ),
        ]
        ge = GroupEvaluator()
        _q_ids, matrix = ge._build_binary_matrix([partial], ["m"], benchmark_items)
        assert matrix[0][0] == 1
        assert matrix[1][0] == 0


class TestPrecisionRecallF1:
    def test_perfect(self):
        correct = np.array([1, 1, 1, 1])
        is_geo = np.array([True, False, True, False])
        is_tag = np.array([False, True, False, True])
        p, r, f = GroupEvaluator._precision_recall_f1(correct, is_geo, is_tag)
        assert p == 1.0
        assert r == 1.0
        assert f == 1.0

    def test_all_wrong(self):
        correct = np.array([0, 0, 0, 0])
        is_geo = np.array([True, False, True, False])
        is_tag = np.array([False, True, False, True])
        p, r, f = GroupEvaluator._precision_recall_f1(correct, is_geo, is_tag)
        assert p == 0.0
        assert r == 0.0
        assert f == 0.0

    def test_empty(self):
        correct = np.array([])
        is_geo = np.array([])
        is_tag = np.array([])
        p, r, f = GroupEvaluator._precision_recall_f1(correct, is_geo, is_tag)
        assert p == 0.0
        assert r == 0.0
        assert f == 0.0


class TestBootstrapCI:
    def test_make_ci(self):
        ge = GroupEvaluator(n_bootstrap=50)
        ci = ge._make_ci(0.9, [0.88, 0.89, 0.90, 0.91, 0.92] * 10)
        assert isinstance(ci, BootstrapCI)
        assert ci.value == 0.9
        assert ci.lower <= ci.value <= ci.upper


class TestCochranQ:
    def test_identical_models(self):
        ge = GroupEvaluator()
        matrix = np.array([[1, 1], [0, 0], [1, 1], [1, 1]])
        result = ge._cochran_q_test(matrix)
        assert result.significant is False

    def test_single_model(self):
        ge = GroupEvaluator()
        matrix = np.array([[1], [0], [1]])
        result = ge._cochran_q_test(matrix)
        assert result.statistic is None


class TestMcnemarPairwise:
    def test_two_models(self):
        ge = GroupEvaluator()
        matrix = np.array([[1, 0], [1, 1], [0, 1], [1, 1]])
        result = ge._mcnemar_pairwise(matrix, ["m1", "m2"])
        assert result.n_pairs == 1
        assert len(result.pairs) == 1
        assert result.pairs[0].model_a == "m1"
        assert result.pairs[0].model_b == "m2"

    def test_three_models(self):
        ge = GroupEvaluator()
        matrix = np.array([[1, 0, 1], [1, 1, 0], [0, 1, 1]])
        result = ge._mcnemar_pairwise(matrix, ["a", "b", "c"])
        assert result.n_pairs == 3
        assert len(result.pairs) == 3


class TestErrorAnalysis:
    def test_all_correct(self, benchmark_items):
        ge = GroupEvaluator()
        q_ids = [b.id for b in benchmark_items]
        matrix = [[1, 1]] * 4
        result = ge._error_analysis(q_ids, matrix, ["m1", "m2"], benchmark_items)
        assert result.all_fail.count == 0
        assert result.disagree.count == 0

    def test_all_fail(self, benchmark_items):
        ge = GroupEvaluator()
        q_ids = [b.id for b in benchmark_items]
        matrix = [[0, 0]] * 4
        result = ge._error_analysis(q_ids, matrix, ["m1", "m2"], benchmark_items)
        assert result.all_fail.count == 4

    def test_disagree(self, benchmark_items):
        ge = GroupEvaluator()
        q_ids = [b.id for b in benchmark_items]
        matrix = [[1, 0], [0, 1], [1, 1], [0, 0]]
        result = ge._error_analysis(q_ids, matrix, ["m1", "m2"], benchmark_items)
        assert result.disagree.count == 2


class TestRunFullAnalysis:
    def test_full_pipeline(self, tmp_path, benchmark_items, perfect_predictions, half_wrong_predictions):
        pred_path_1 = tmp_path / "m1.jsonl"
        pred_path_2 = tmp_path / "m2.jsonl"
        bench_path = tmp_path / "benchmark.json"

        _write_predictions(pred_path_1, perfect_predictions)
        _write_predictions(pred_path_2, half_wrong_predictions)
        _write_benchmark(bench_path, benchmark_items)

        ge = GroupEvaluator(n_bootstrap=50, seed=42)
        report = ge.run_full_analysis(
            results_paths=[pred_path_1, pred_path_2],
            model_labels=["perfect", "half_wrong"],
            benchmark_path=bench_path,
        )

        assert isinstance(report, GroupEvalReport)
        assert len(report.model_names) == 2
        assert len(report.question_ids) == 4
        assert "perfect" in report.metrics_with_ci
        assert report.metrics_with_ci["perfect"].accuracy.value == 1.0
        assert report.metrics_with_ci["half_wrong"].accuracy.value == 0.5

    def test_full_pipeline_serialization(self, tmp_path, benchmark_items, perfect_predictions, half_wrong_predictions):
        pred_path_1 = tmp_path / "m1.jsonl"
        pred_path_2 = tmp_path / "m2.jsonl"
        bench_path = tmp_path / "benchmark.json"

        _write_predictions(pred_path_1, perfect_predictions)
        _write_predictions(pred_path_2, half_wrong_predictions)
        _write_benchmark(bench_path, benchmark_items)

        ge = GroupEvaluator(n_bootstrap=50, seed=42)
        report = ge.run_full_analysis([pred_path_1, pred_path_2], ["m1", "m2"], bench_path)

        report_dict = report.model_dump()
        restored = GroupEvalReport.model_validate(report_dict)
        assert restored.model_names == report.model_names
        assert restored.cochran_q.statistic == report.cochran_q.statistic
