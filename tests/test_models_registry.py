"""Tests for storage/models_registry.py."""

import yaml

from ml_benchmark.storage.models_registry import ModelsRegistry


class TestModelsRegistry:
    def _make_registry(self, tmp_path, config_models=None, custom_models=None) -> ModelsRegistry:
        models_yaml = tmp_path / "models.yaml"
        data = {
            "config_models": config_models
            or {
                "baseline": {
                    "model": "yandexgpt-5.1-pro",
                    "provider": "zeliboba",
                    "description": "Baseline model",
                    "delay_between_requests": 0.5,
                },
            },
            "custom_models": custom_models or {},
        }
        models_yaml.write_text(yaml.dump(data, allow_unicode=True), encoding="utf-8")
        return ModelsRegistry(models_yaml)

    def test_load(self, tmp_path):
        registry = self._make_registry(tmp_path)
        models = registry.list_all()
        assert len(models) == 1
        assert models[0].name == "baseline"

    def test_list_names(self, tmp_path):
        registry = self._make_registry(tmp_path)
        names = registry.list_names()
        assert "baseline" in names

    def test_get_existing(self, tmp_path):
        registry = self._make_registry(tmp_path)
        model = registry.get("baseline")
        assert model is not None
        assert model.name == "baseline"
        assert model.provider == "zeliboba"

    def test_get_nonexistent(self, tmp_path):
        registry = self._make_registry(tmp_path)
        assert registry.get("nonexistent") is None

    def test_add_custom(self, tmp_path):
        registry = self._make_registry(tmp_path)
        model = registry.add_custom(
            name="fine-tuned-v1",
            uri="gpt://folder/model@tuning",
            provider="yandex_cloud",
            description="Fine-tuned model",
        )
        assert model.name == "fine-tuned-v1"
        assert model.uri == "gpt://folder/model@tuning"
        assert model.source == "custom"
        assert model.added_at.endswith("Z")

        # Verify persisted
        names = registry.list_names()
        assert "fine-tuned-v1" in names

    def test_remove_custom(self, tmp_path):
        registry = self._make_registry(tmp_path)
        registry.add_custom("ft", "gpt://x", "yandex_cloud")
        assert registry.get("ft") is not None

        result = registry.remove_custom("ft")
        assert result is True
        assert registry.get("ft") is None

    def test_remove_nonexistent(self, tmp_path):
        registry = self._make_registry(tmp_path)
        assert registry.remove_custom("nonexistent") is False

    def test_get_model_or_uri(self, tmp_path):
        registry = self._make_registry(tmp_path)
        # Config model has model field
        result = registry.get_model_or_uri("baseline")
        assert result == "yandexgpt-5.1-pro"

    def test_get_model_or_uri_custom(self, tmp_path):
        registry = self._make_registry(tmp_path)
        registry.add_custom("ft", "gpt://folder/model@tuning", "yandex_cloud")
        result = registry.get_model_or_uri("ft")
        assert result == "gpt://folder/model@tuning"

    def test_get_model_or_uri_unknown(self, tmp_path):
        registry = self._make_registry(tmp_path)
        result = registry.get_model_or_uri("unknown")
        assert result == "unknown"

    def test_get_provider(self, tmp_path):
        registry = self._make_registry(tmp_path)
        assert registry.get_provider("baseline") == "zeliboba"
        assert registry.get_provider("unknown") == "yandex_cloud"

    def test_get_delay(self, tmp_path):
        registry = self._make_registry(tmp_path)
        assert registry.get_delay("baseline") == 0.5
        assert registry.get_delay("unknown") == 0.5

    def test_empty_file(self, tmp_path):
        path = tmp_path / "empty.yaml"
        path.write_text("", encoding="utf-8")
        registry = ModelsRegistry(path)
        assert registry.list_all() == []

    def test_nonexistent_file(self, tmp_path):
        path = tmp_path / "missing.yaml"
        registry = ModelsRegistry(path)
        assert registry.list_all() == []

    def test_persistence(self, tmp_path):
        registry = self._make_registry(tmp_path)
        registry.add_custom("ft", "gpt://x", "yandex_cloud")

        # Reload from disk
        registry2 = ModelsRegistry(tmp_path / "models.yaml")
        model = registry2.get("ft")
        assert model is not None
        assert model.uri == "gpt://x"
