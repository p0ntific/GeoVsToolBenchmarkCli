"""Реестр моделей — YAML-backed хранилище config + custom моделей."""

from datetime import datetime, timezone
from pathlib import Path

import yaml

from ml_benchmark.models.experiment import ModelInfo


class ModelsRegistry:
    """Реестр моделей из configs/models.yaml.

    Разделяет config_models (read-only) и custom_models (read-write).
    """

    def __init__(self, path: Path):
        self._path = path
        self._config_models: dict[str, dict] = {}
        self._custom_models: dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            return
        with open(self._path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        self._config_models = data.get("config_models", {})
        self._custom_models = data.get("custom_models", {})

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "config_models": self._config_models,
            "custom_models": self._custom_models,
        }
        with open(self._path, "w", encoding="utf-8") as f:
            yaml.dump(data, f, allow_unicode=True, default_flow_style=False, sort_keys=False)

    def list_all(self) -> list[ModelInfo]:
        """Все модели (config + custom)."""
        result = []
        for name, info in self._config_models.items():
            result.append(
                ModelInfo(
                    name=name,
                    model=info.get("model", ""),
                    uri=info.get("model_uri", ""),
                    provider=info.get("provider", "yandex_cloud"),
                    description=info.get("description", ""),
                    delay_between_requests=info.get("delay_between_requests", 0.5),
                    tags=info.get("tags", []),
                    source="config",
                )
            )
        for name, info in self._custom_models.items():
            result.append(
                ModelInfo(
                    name=name,
                    model=info.get("model", ""),
                    uri=info.get("uri", ""),
                    provider=info.get("provider", "yandex_cloud"),
                    description=info.get("description", ""),
                    delay_between_requests=info.get("delay_between_requests", 2.0),
                    added_at=info.get("added_at", ""),
                    tags=info.get("tags", []),
                    source="custom",
                )
            )
        return result

    def list_names(self) -> list[str]:
        """Имена всех моделей."""
        return list(self._config_models.keys()) + list(self._custom_models.keys())

    def get(self, name: str) -> ModelInfo | None:
        """Получить модель по имени."""
        for m in self.list_all():
            if m.name == name:
                return m
        return None

    def add_custom(
        self,
        name: str,
        uri: str,
        provider: str = "yandex_cloud",
        description: str = "",
        delay: float = 2.0,
    ) -> ModelInfo:
        """Добавить кастомную fine-tuned модель."""
        added_at = datetime.now(timezone.utc).isoformat() + "Z"
        entry = {
            "uri": uri,
            "provider": provider,
            "description": description,
            "added_at": added_at,
            "delay_between_requests": delay,
        }
        self._custom_models[name] = entry
        self._save()
        return ModelInfo(
            name=name,
            uri=uri,
            provider=provider,
            description=description,
            delay_between_requests=delay,
            added_at=added_at,
            source="custom",
        )

    def remove_custom(self, name: str) -> bool:
        if name in self._custom_models:
            del self._custom_models[name]
            self._save()
            return True
        return False

    def get_model_or_uri(self, name: str) -> str:
        """Получить model name или URI для создания клиента."""
        m = self.get(name)
        if not m:
            return name
        return m.uri or m.model or name

    def get_provider(self, name: str) -> str:
        """Получить провайдер модели."""
        m = self.get(name)
        return m.provider if m else "yandex_cloud"

    def get_delay(self, name: str) -> float:
        """Получить задержку между запросами."""
        m = self.get(name)
        return m.delay_between_requests if m else 0.5
