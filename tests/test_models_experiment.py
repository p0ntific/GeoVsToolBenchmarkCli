"""Tests for models/experiment.py."""

from ml_benchmark.models.experiment import InferenceConfig, InferenceResult, ModelInfo


class TestInferenceResult:
    def test_creation(self):
        r = InferenceResult(
            question_id="q_00001",
            question="test question",
            response="test response",
            model="test-model",
        )
        assert r.question_id == "q_00001"
        assert r.response == "test response"

    def test_defaults(self):
        r = InferenceResult(question_id="q1", question="q")
        assert r.response == ""
        assert r.model == ""
        assert r.duration_ms == 0
        assert r.usage is None
        assert r.error is None
        assert r.timestamp.endswith("Z")

    def test_serialization_roundtrip(self):
        r = InferenceResult(question_id="q1", question="q", response="r", model="m")
        d = r.model_dump()
        restored = InferenceResult(**d)
        assert restored.question_id == r.question_id
        assert restored.response == r.response


class TestInferenceConfig:
    def test_defaults(self):
        c = InferenceConfig(experiment_id="exp1", system_prompt="prompt")
        assert c.temperature == 0.1
        assert c.max_tokens == 4096
        assert c.delay_between_requests == 0.5


class TestModelInfo:
    def test_defaults(self):
        m = ModelInfo(name="test-model")
        assert m.model == ""
        assert m.uri == ""
        assert m.provider == "yandex_cloud"
        assert m.source == "config"
        assert m.tags == []

    def test_custom_model(self):
        m = ModelInfo(
            name="fine-tuned",
            uri="gpt://folder/model@tuning",
            provider="yandex_cloud",
            source="custom",
        )
        assert m.uri == "gpt://folder/model@tuning"
        assert m.source == "custom"
