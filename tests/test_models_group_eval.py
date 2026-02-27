"""Тесты для models/group_eval.py."""

from ml_benchmark.models.group_eval import (
    BootstrapCI,
    CochranQResult,
    ErrorAnalysis,
    ErrorAnalysisItem,
    ErrorAnalysisSection,
    GroupEvalReport,
    McnemarPair,
    McnemarResult,
    ModelMetricsWithCI,
)


class TestBootstrapCI:
    def test_defaults(self):
        ci = BootstrapCI(value=0.95, lower=0.92, upper=0.98)
        assert ci.value == 0.95
        assert ci.lower == 0.92
        assert ci.upper == 0.98

    def test_serialization(self):
        ci = BootstrapCI(value=0.5, lower=0.3, upper=0.7)
        d = ci.model_dump()
        assert d == {"value": 0.5, "lower": 0.3, "upper": 0.7}


class TestModelMetricsWithCI:
    def test_all_fields(self):
        ci = BootstrapCI(value=0.9, lower=0.85, upper=0.95)
        m = ModelMetricsWithCI(accuracy=ci, precision=ci, recall=ci, f1=ci)
        assert m.accuracy.value == 0.9
        assert m.f1.lower == 0.85


class TestCochranQResult:
    def test_defaults(self):
        r = CochranQResult()
        assert r.statistic is None
        assert r.pvalue is None
        assert r.significant is False

    def test_with_values(self):
        r = CochranQResult(statistic=15.2, pvalue=0.001, significant=True)
        assert r.significant is True


class TestMcnemarPair:
    def test_pair(self):
        p = McnemarPair(model_a="m1", model_b="m2", statistic=4.0, pvalue=0.04, significant=True)
        assert p.model_a == "m1"
        assert p.significant is True


class TestMcnemarResult:
    def test_defaults(self):
        r = McnemarResult()
        assert r.alpha == 0.05
        assert r.pairs == []
        assert r.pvalue_matrix == {}

    def test_with_pairs(self):
        pair = McnemarPair(model_a="a", model_b="b")
        r = McnemarResult(n_pairs=1, pairs=[pair])
        assert len(r.pairs) == 1


class TestErrorAnalysis:
    def test_defaults(self):
        ea = ErrorAnalysis()
        assert ea.disagree.count == 0
        assert ea.best_only.examples == []
        assert ea.all_fail.count == 0

    def test_with_items(self):
        item = ErrorAnalysisItem(question_id="q1", question="тест", model_results={"m1": 1, "m2": 0})
        section = ErrorAnalysisSection(count=1, examples=[item])
        ea = ErrorAnalysis(disagree=section)
        assert ea.disagree.count == 1
        assert ea.disagree.examples[0].question == "тест"


class TestGroupEvalReport:
    def test_defaults(self):
        r = GroupEvalReport()
        assert r.question_ids == []
        assert r.model_names == []
        assert r.binary_matrix == []
        assert r.metrics_with_ci == {}

    def test_full_roundtrip(self):
        ci = BootstrapCI(value=0.9, lower=0.85, upper=0.95)
        metrics = ModelMetricsWithCI(accuracy=ci, precision=ci, recall=ci, f1=ci)
        report = GroupEvalReport(
            question_ids=["q1", "q2"],
            model_names=["m1", "m2"],
            binary_matrix=[[1, 0], [1, 1]],
            metrics_with_ci={"m1": metrics, "m2": metrics},
            cochran_q=CochranQResult(statistic=5.0, pvalue=0.02, significant=True),
        )

        d = report.model_dump()
        restored = GroupEvalReport.model_validate(d)
        assert restored.model_names == ["m1", "m2"]
        assert restored.cochran_q.significant is True
        assert restored.metrics_with_ci["m1"].accuracy.value == 0.9
