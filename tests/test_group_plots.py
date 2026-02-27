"""Тесты для commands/group_plots.py."""

import pytest

from ml_benchmark.commands.group_plots import _extract_dataset_name


class TestExtractDatasetName:
    @pytest.mark.parametrize(
        ("report_name", "expected"),
        [
            ("group_eval_benchmark-combined_2026-02-27_14-22", "benchmark-combined"),
            ("group_eval_benchmark-real_2026-02-27_15-03", "benchmark-real"),
            ("group_eval_my_dataset_2026-01-01_00-00", "my_dataset"),
            ("group_eval_2026-02-27_14-22", "2026-02-27_14-22"),
            ("something_else", "unknown"),
            ("group_eval_", ""),
        ],
    )
    def test_extract(self, report_name: str, expected: str):
        assert _extract_dataset_name(report_name) == expected

    def test_no_prefix(self):
        assert _extract_dataset_name("random_report_name") == "unknown"

    def test_complex_dataset_name(self):
        name = "group_eval_bench_mark_v2_2026-12-31_23-59"
        assert _extract_dataset_name(name) == "bench_mark_v2"
