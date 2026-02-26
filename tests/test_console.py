"""Tests for utils/console.py — smoke tests verifying no exceptions."""

from ml_benchmark.utils.console import (
    console,
    make_status_table,
    print_error,
    print_header,
    print_info,
    print_success,
    print_warning,
)


class TestConsoleFunctions:
    def test_print_header_no_exception(self):
        print_header("Test Header")

    def test_print_success_no_exception(self):
        print_success("Test success")

    def test_print_warning_no_exception(self):
        print_warning("Test warning")

    def test_print_error_no_exception(self):
        print_error("Test error")

    def test_print_info_no_exception(self):
        print_info("Test info")

    def test_console_exists(self):
        assert console is not None


class TestMakeStatusTable:
    def test_with_data(self):
        datasets = [{"name": "ds1", "item_count": 100, "dataset_type": "benchmark", "data_source": "synthetic"}]
        models = [{"name": "baseline", "provider": "zeliboba"}]
        panel = make_status_table(datasets, models, saves_count=2)
        assert panel is not None

    def test_empty_data(self):
        panel = make_status_table([], [])
        assert panel is not None

    def test_with_saves(self):
        panel = make_status_table([], [], saves_count=5)
        assert panel is not None
