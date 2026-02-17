"""Tests for config/constants.py."""

from ml_benchmark.config.constants import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_BENCHMARK_COUNT,
    DEFAULT_DELAY,
    DEFAULT_MAX_TOKENS,
    DEFAULT_RETRIES,
    DEFAULT_SEED,
    DEFAULT_TEMPERATURE,
    DEFAULT_TIMEOUT,
    DEFAULT_TRAIN_RATIO,
    LABEL_TO_TOOL,
    TOOL_TO_LABEL,
    VALID_LABELS,
)


class TestLabelMappings:
    def test_label_to_tool_geo(self):
        assert LABEL_TO_TOOL["GEO"] == "ResolveEntities"

    def test_label_to_tool_tag(self):
        assert LABEL_TO_TOOL["TAG"] == "SearchTags"

    def test_tool_to_label_is_inverse(self):
        for label, tool in LABEL_TO_TOOL.items():
            assert TOOL_TO_LABEL[tool] == label

    def test_valid_labels(self):
        assert {"GEO", "TAG"} == VALID_LABELS

    def test_valid_labels_match_label_to_tool_keys(self):
        assert set(LABEL_TO_TOOL.keys()) == VALID_LABELS


class TestDefaults:
    def test_temperature_range(self):
        assert 0 <= DEFAULT_TEMPERATURE <= 1

    def test_max_tokens_positive(self):
        assert DEFAULT_MAX_TOKENS > 0

    def test_timeout_positive(self):
        assert DEFAULT_TIMEOUT > 0

    def test_delay_non_negative(self):
        assert DEFAULT_DELAY >= 0

    def test_retries_positive(self):
        assert DEFAULT_RETRIES > 0

    def test_train_ratio_valid(self):
        assert 0 < DEFAULT_TRAIN_RATIO < 1

    def test_seed_is_int(self):
        assert isinstance(DEFAULT_SEED, int)

    def test_benchmark_count_positive(self):
        assert DEFAULT_BENCHMARK_COUNT > 0

    def test_batch_size_positive(self):
        assert DEFAULT_BATCH_SIZE > 0
