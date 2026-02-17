"""Tests for models/save_state.py."""

from ml_benchmark.models.save_state import SaveState


class TestSaveState:
    def test_creation(self):
        s = SaveState(
            id="save_001",
            stage="inference",
            model="test-model",
            dataset_name="ds1",
            total_count=10,
            pending_ids=["q_0", "q_1", "q_2"],
        )
        assert s.id == "save_001"
        assert s.stage == "inference"
        assert s.total_count == 10

    def test_is_complete_false(self):
        s = SaveState(
            id="s1",
            stage="inference",
            model="m",
            total_count=3,
            pending_ids=["q_0"],
            processed_ids=["q_1", "q_2"],
        )
        assert s.is_complete is False

    def test_is_complete_true(self):
        s = SaveState(
            id="s1",
            stage="inference",
            model="m",
            total_count=3,
            pending_ids=[],
            processed_ids=["q_0", "q_1", "q_2"],
        )
        assert s.is_complete is True

    def test_update_progress(self):
        s = SaveState(
            id="s1",
            stage="inference",
            model="m",
            total_count=4,
            processed_ids=["q_0", "q_1"],
        )
        s.update_progress()
        assert s.progress == 50.0

    def test_update_progress_zero_total(self):
        s = SaveState(id="s1", stage="inference", model="m", total_count=0)
        s.update_progress()
        assert s.progress == 0.0

    def test_defaults(self):
        s = SaveState(id="s1", stage="inference", model="m")
        assert s.created_at.endswith("Z")
        assert s.last_updated.endswith("Z")
        assert s.progress == 0.0
        assert s.processed_ids == []
        assert s.pending_ids == []
        assert s.errors == {}
        assert s.config == {}
