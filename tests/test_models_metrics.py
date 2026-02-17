"""Tests for models/metrics.py."""

from ml_benchmark.models.metrics import ClassMetrics, ConfusionMatrix, EvaluationMetrics


class TestClassMetrics:
    def test_defaults(self):
        m = ClassMetrics(label="GEO")
        assert m.precision == 0.0
        assert m.recall == 0.0
        assert m.f1_score == 0.0
        assert m.support == 0

    def test_custom_values(self):
        m = ClassMetrics(label="TAG", precision=0.95, recall=0.9, f1_score=0.92, support=50)
        assert m.precision == 0.95
        assert m.support == 50


class TestConfusionMatrix:
    def test_defaults(self):
        cm = ConfusionMatrix()
        assert cm.labels == []
        assert cm.matrix == []

    def test_with_data(self):
        cm = ConfusionMatrix(labels=["GEO", "TAG"], matrix=[[45, 5], [3, 47]])
        assert cm.labels == ["GEO", "TAG"]
        assert cm.matrix[0][0] == 45


class TestEvaluationMetrics:
    def test_defaults(self):
        m = EvaluationMetrics()
        assert m.total_samples == 0
        assert m.accuracy == 0.0
        assert m.class_metrics == {}

    def test_to_summary(self):
        m = EvaluationMetrics(
            total_samples=100,
            correct=90,
            incorrect=8,
            no_prediction=2,
            accuracy=0.9,
            macro_f1=0.89,
            weighted_f1=0.90,
            class_metrics={
                "ResolveEntities": ClassMetrics(
                    label="ResolveEntities", precision=0.95, recall=0.9, f1_score=0.92, support=50
                ),
                "SearchTags": ClassMetrics(label="SearchTags", precision=0.86, recall=0.88, f1_score=0.87, support=50),
            },
        )
        summary = m.to_summary()
        assert "90.00%" in summary
        assert "ResolveEntities" in summary
        assert "SearchTags" in summary

    def test_serialization_roundtrip(self):
        m = EvaluationMetrics(total_samples=10, correct=8, accuracy=0.8)
        d = m.model_dump()
        restored = EvaluationMetrics(**d)
        assert restored.accuracy == m.accuracy
