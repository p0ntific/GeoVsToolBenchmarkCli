"""Менеджер сохранений для прерванных операций."""

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from ml_benchmark.models.save_state import SaveState


class SavesManager:
    """Управление сохранениями прерванных операций (генерация, inference)."""

    def __init__(self, saves_dir: Path):
        self.saves_dir = saves_dir
        self.saves_dir.mkdir(parents=True, exist_ok=True)

    def _get_path(self, save_id: str) -> Path:
        return self.saves_dir / f"{save_id}.json"

    def create_save(
        self,
        stage: str,
        model: str,
        dataset_name: str,
        total_ids: list[str],
        config: Optional[dict] = None,
    ) -> SaveState:
        """Создать новое сохранение."""
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        save_id = f"save_{ts}_{stage}_{model}"

        state = SaveState(
            id=save_id,
            stage=stage,
            model=model,
            dataset_name=dataset_name,
            total_count=len(total_ids),
            pending_ids=list(total_ids),
            config=config or {},
        )

        self._write(state)
        return state

    def load_or_create(
        self,
        stage: str,
        model: str,
        dataset_name: str,
        total_ids: list[str],
        config: Optional[dict] = None,
    ) -> SaveState:
        """Загрузить существующее сохранение или создать новое."""
        existing = self.find_save(stage, model, dataset_name)
        if existing:
            return existing
        return self.create_save(stage, model, dataset_name, total_ids, config)

    def find_save(self, stage: str, model: str, dataset_name: str) -> Optional[SaveState]:
        """Найти незавершённое сохранение для stage+model+dataset."""
        for save in self.list_saves():
            if (
                save.stage == stage
                and save.model == model
                and save.dataset_name == dataset_name
                and not save.is_complete
            ):
                return save
        return None

    def update_save(self, state: SaveState) -> None:
        """Обновить сохранение на диске."""
        state.update_progress()
        self._write(state)

    def mark_processed(self, state: SaveState, item_id: str, error: Optional[str] = None) -> None:
        """Отметить элемент как обработанный."""
        if item_id in state.pending_ids:
            state.pending_ids.remove(item_id)
        if item_id not in state.processed_ids:
            state.processed_ids.append(item_id)
        if error:
            state.errors[item_id] = error

    def list_saves(self) -> list[SaveState]:
        """Список всех сохранений."""
        saves = []
        for path in sorted(self.saves_dir.glob("save_*.json")):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                saves.append(SaveState(**data))
            except Exception:
                continue
        return saves

    def list_incomplete(self) -> list[SaveState]:
        """Список незавершённых сохранений."""
        return [s for s in self.list_saves() if not s.is_complete]

    def load_save(self, save_id: str) -> Optional[SaveState]:
        path = self._get_path(save_id)
        if not path.exists():
            return None
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return SaveState(**data)

    def delete_save(self, save_id: str) -> bool:
        path = self._get_path(save_id)
        if path.exists():
            path.unlink()
            return True
        return False

    def count_incomplete(self) -> int:
        return len(self.list_incomplete())

    def _write(self, state: SaveState) -> None:
        path = self._get_path(state.id)
        temp_path = path.with_suffix(".tmp")
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(state.model_dump(), f, ensure_ascii=False, indent=2)
        temp_path.rename(path)
