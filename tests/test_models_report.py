"""Tests for models/report.py."""

from ml_benchmark.models.report import PipelineReport


class TestPipelineReport:
    def test_defaults(self):
        r = PipelineReport()
        assert r.generated_at.endswith("Z")
        assert r.models == {}
        assert r.datasets == {}
        assert r.experiments == {}
        assert r.comparison == {}

    def test_serialization(self):
        r = PipelineReport(models={"m1": {"provider": "yandex_cloud"}})
        d = r.model_dump()
        assert d["models"]["m1"]["provider"] == "yandex_cloud"
