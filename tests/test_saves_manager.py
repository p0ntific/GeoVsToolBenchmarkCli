"""Tests for storage/saves_manager.py."""

from ml_benchmark.storage.saves_manager import SavesManager


class TestSavesManager:
    def _make_manager(self, tmp_path) -> SavesManager:
        return SavesManager(tmp_path / "saves")

    def test_create_save(self, tmp_path):
        sm = self._make_manager(tmp_path)
        state = sm.create_save(
            stage="inference",
            model="test-model",
            dataset_name="ds1",
            total_ids=["q_0", "q_1", "q_2"],
        )
        assert state.stage == "inference"
        assert state.model == "test-model"
        assert state.total_count == 3
        assert len(state.pending_ids) == 3

    def test_load_save(self, tmp_path):
        sm = self._make_manager(tmp_path)
        state = sm.create_save("inference", "m", "ds1", ["q_0", "q_1"])
        loaded = sm.load_save(state.id)
        assert loaded is not None
        assert loaded.id == state.id
        assert loaded.total_count == 2

    def test_load_save_nonexistent(self, tmp_path):
        sm = self._make_manager(tmp_path)
        assert sm.load_save("nonexistent") is None

    def test_list_saves(self, tmp_path):
        sm = self._make_manager(tmp_path)
        assert sm.list_saves() == []

        sm.create_save("inference", "m1", "ds1", ["q_0"])
        sm.create_save("generate", "m2", "ds2", ["q_1"])

        saves = sm.list_saves()
        assert len(saves) == 2

    def test_list_incomplete(self, tmp_path):
        sm = self._make_manager(tmp_path)
        state = sm.create_save("inference", "m", "ds1", ["q_0", "q_1"])

        # Complete one
        sm.mark_processed(state, "q_0")
        sm.update_save(state)

        incomplete = sm.list_incomplete()
        assert len(incomplete) == 1

        # Complete the other
        sm.mark_processed(state, "q_1")
        sm.update_save(state)

        incomplete = sm.list_incomplete()
        assert len(incomplete) == 0

    def test_find_save(self, tmp_path):
        sm = self._make_manager(tmp_path)
        sm.create_save("inference", "m", "ds1", ["q_0"])

        found = sm.find_save("inference", "m", "ds1")
        assert found is not None
        assert found.model == "m"

    def test_find_save_not_found(self, tmp_path):
        sm = self._make_manager(tmp_path)
        assert sm.find_save("inference", "m", "ds1") is None

    def test_mark_processed(self, tmp_path):
        sm = self._make_manager(tmp_path)
        state = sm.create_save("inference", "m", "ds1", ["q_0", "q_1", "q_2"])

        sm.mark_processed(state, "q_0")
        assert "q_0" not in state.pending_ids
        assert "q_0" in state.processed_ids

        sm.mark_processed(state, "q_1", error="timeout")
        assert "q_1" in state.processed_ids
        assert state.errors["q_1"] == "timeout"

    def test_update_save(self, tmp_path):
        sm = self._make_manager(tmp_path)
        state = sm.create_save("inference", "m", "ds1", ["q_0", "q_1"])

        sm.mark_processed(state, "q_0")
        sm.update_save(state)

        loaded = sm.load_save(state.id)
        assert "q_0" in loaded.processed_ids
        assert loaded.progress == 50.0

    def test_delete_save(self, tmp_path):
        sm = self._make_manager(tmp_path)
        state = sm.create_save("inference", "m", "ds1", ["q_0"])

        assert sm.delete_save(state.id) is True
        assert sm.load_save(state.id) is None
        assert sm.delete_save(state.id) is False

    def test_count_incomplete(self, tmp_path):
        sm = self._make_manager(tmp_path)
        assert sm.count_incomplete() == 0

        sm.create_save("inference", "m", "ds1", ["q_0"])
        assert sm.count_incomplete() == 1

    def test_load_or_create_new(self, tmp_path):
        sm = self._make_manager(tmp_path)
        state = sm.load_or_create("inference", "m", "ds1", ["q_0"])
        assert state.model == "m"

    def test_load_or_create_existing(self, tmp_path):
        sm = self._make_manager(tmp_path)
        state1 = sm.create_save("inference", "m", "ds1", ["q_0", "q_1"])
        state2 = sm.load_or_create("inference", "m", "ds1", ["q_0", "q_1"])
        assert state2.id == state1.id

    def test_atomic_write(self, tmp_path):
        """Verify no .tmp files left after write."""
        sm = self._make_manager(tmp_path)
        sm.create_save("inference", "m", "ds1", ["q_0"])

        saves_dir = tmp_path / "saves"
        tmp_files = list(saves_dir.glob("*.tmp"))
        assert len(tmp_files) == 0
