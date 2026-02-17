"""Shared fixtures for tests."""

import matplotlib

matplotlib.use("Agg")

import pytest


@pytest.fixture
def sample_dataset_items():
    """Sample dataset items as dicts."""
    return [
        {"question": "квартира у метро Сокол", "label": "GEO"},
        {"question": "квартира у парка Горького", "label": "GEO"},
        {"question": "ищу квартиру рядом с парком", "label": "TAG"},
        {"question": "квартира с камином и балконом", "label": "TAG"},
        {"question": "жильё на Тверской", "label": "GEO"},
        {"question": "хочу квартиру с видом на реку", "label": "TAG"},
    ]


@pytest.fixture
def sample_benchmark_items():
    """Sample BenchmarkItem instances."""
    from ml_benchmark.core.evaluator import BenchmarkItem

    return [
        BenchmarkItem(id="q_00000", question="квартира у метро Сокол", label="GEO"),
        BenchmarkItem(id="q_00001", question="квартира рядом с парком", label="TAG"),
        BenchmarkItem(id="q_00002", question="жильё на Тверской", label="GEO"),
    ]


@pytest.fixture
def sample_inference_results():
    """Sample InferenceResult instances with tool_call responses."""
    from ml_benchmark.models.experiment import InferenceResult

    return [
        InferenceResult(
            question_id="q_00000",
            question="квартира у метро Сокол",
            response=(
                "<thinking>\nВижу конкретное название\n</thinking>\n\n"
                "<tool_call>\n<name>ResolveEntities</name>\n"
                '<arguments>{"text": "квартира у метро Сокол"}</arguments>\n</tool_call>'
            ),
            model="test-model",
        ),
        InferenceResult(
            question_id="q_00001",
            question="квартира рядом с парком",
            response=(
                "<tool_call>\n<name>SearchTags</name>\n"
                '<arguments>{"text": "квартира рядом с парком"}</arguments>\n</tool_call>'
            ),
            model="test-model",
        ),
        InferenceResult(
            question_id="q_00002",
            question="жильё на Тверской",
            response=(
                "<tool_call>\n<name>ResolveEntities</name>\n"
                '<arguments>{"text": "жильё на Тверской"}</arguments>\n</tool_call>'
            ),
            model="test-model",
        ),
    ]


@pytest.fixture
def artifacts_dir(tmp_path):
    """Temporary artifacts directory."""
    d = tmp_path / "artifacts"
    d.mkdir()
    return d


@pytest.fixture
def saves_dir(tmp_path):
    """Temporary saves directory."""
    d = tmp_path / "saves"
    d.mkdir()
    return d
