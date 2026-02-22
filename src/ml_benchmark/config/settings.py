"""Загрузка и управление конфигурацией."""

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from ml_benchmark.config.constants import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_CONFIGS_DIR,
    DEFAULT_DELAY,
    DEFAULT_MAX_TOKENS,
    DEFAULT_SAVES_DIR,
    DEFAULT_TEMPERATURE,
    DEFAULT_TIMEOUT,
)


def _read_env(name: str, base_dir: Path | None = None) -> str | None:
    """Прочитать переменную окружения из env или .env файлов."""
    value = os.getenv(name)
    if value:
        return value

    search_paths: list[str] = []
    if base_dir:
        search_paths.append(str(base_dir / ".env"))
        search_paths.append(str(base_dir.parent / ".env"))

    for path in search_paths:
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if not s or s.startswith("#") or "=" not in s:
                        continue
                    k, v = s.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip('"').strip("'")
                    if k == name and v:
                        return v
        except Exception:
            pass
    return None


class Settings:
    """Конфигурация приложения — загрузка YAML + .env."""

    def __init__(self, config_path: str | Path = "configs/default.yaml"):
        self._config_path = Path(config_path)
        self._data: dict[str, Any] = {}
        self._base_dir = self._find_base_dir()
        self._load()

    def _find_base_dir(self) -> Path:
        """Определить корень проекта (где лежит pyproject.toml или configs/)."""
        path = self._config_path.resolve()
        if path.parent.name == "configs":
            return path.parent.parent
        return path.parent

    def _load(self) -> None:
        full_path = self._base_dir / self._config_path if not self._config_path.is_absolute() else self._config_path
        if full_path.exists():
            with open(full_path, encoding="utf-8") as f:
                self._data = yaml.safe_load(f) or {}

    @property
    def base_dir(self) -> Path:
        return self._base_dir

    def get(self, key: str, default: Any = None) -> Any:
        """Получить значение по ключу с точечной нотацией."""
        keys = key.split(".")
        value = self._data
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value

    # === Пути ===

    @property
    def artifacts_dir(self) -> Path:
        return self._base_dir / self.get("paths.artifacts", DEFAULT_ARTIFACTS_DIR)

    @property
    def saves_dir(self) -> Path:
        return self._base_dir / self.get("paths.saves", DEFAULT_SAVES_DIR)

    @property
    def configs_dir(self) -> Path:
        return self._base_dir / self.get("paths.configs", DEFAULT_CONFIGS_DIR)

    # === API ===

    @property
    def api_provider(self) -> str:
        return self.get("api.provider", "yandex_cloud")

    @property
    def model(self) -> str:
        return self.get("api.model", "yandexgpt-5.1-pro")

    @property
    def timeout(self) -> int:
        return self.get("api.timeout", DEFAULT_TIMEOUT)

    # === Tokens (из .env) ===

    @property
    def yc_iam_token(self) -> str | None:
        return _read_env("YC_IAM_TOKEN", self._base_dir)

    @property
    def yc_oauth_token(self) -> str | None:
        return _read_env("YC_OAUTH_TOKEN", self._base_dir)

    def get_token(self, provider: str) -> str | None:
        """Получить токен для провайдера из .env (имя переменной: {PROVIDER}_TOKEN)."""
        env_name = f"{provider.upper()}_TOKEN"
        return _read_env(env_name, self._base_dir)

    # === Inference ===

    @property
    def temperature(self) -> float:
        return self.get("inference.temperature", DEFAULT_TEMPERATURE)

    @property
    def max_tokens(self) -> int:
        return self.get("inference.max_tokens", DEFAULT_MAX_TOKENS)

    @property
    def delay_between_requests(self) -> float:
        return self.get("inference.delay_between_requests", DEFAULT_DELAY)

    # === Data ===

    @property
    def train_ratio(self) -> float:
        return self.get("data.train_ratio", 0.67)

    @property
    def seed(self) -> int:
        return self.get("data.seed", 42)

    # === Промпты ===

    def list_prompts(self) -> list[str]:
        """Список доступных промптов из configs/prompts.json."""
        prompts_path = self.configs_dir / "prompts.json"
        if not prompts_path.exists():
            return []
        with open(prompts_path, encoding="utf-8") as f:
            return list(json.load(f).keys())

    def get_prompt(self, name: str) -> str:
        """Получить промпт по имени.

        Если промпт содержит секцию ``system_prompt:``, извлекает только её содержимое.
        """
        prompts_path = self.configs_dir / "prompts.json"
        with open(prompts_path, encoding="utf-8") as f:
            prompts = json.load(f)
        if name not in prompts:
            raise KeyError(f"Промпт '{name}' не найден в prompts.json")
        content = prompts[name]
        return self._extract_system_prompt(content)

    @staticmethod
    def _extract_system_prompt(content: str) -> str:
        """Извлечь секцию system_prompt из YAML-подобного текста.

        Если ``system_prompt:`` не найден, возвращает содержимое как есть.
        """
        if "system_prompt:" not in content:
            return content

        lines = content.split("\n")
        in_prompt = False
        prompt_lines: list[str] = []

        for line in lines:
            if line.strip().startswith("system_prompt:"):
                in_prompt = True
                after_colon = line.split("system_prompt:", 1)[1].strip()
                if after_colon.startswith("|"):
                    continue
                if after_colon:
                    prompt_lines.append(after_colon)
            elif in_prompt:
                # Конец секции: строка без отступа с двоеточием — это новый YAML-ключ
                if line and not line[0].isspace() and ":" in line:
                    break
                prompt_lines.append(line)

        return "\n".join(prompt_lines).strip()

    # === Фабрика клиентов ===

    def create_llm_client(
        self,
        provider: str | None = None,
        model_or_uri: str | None = None,
    ):
        """Создать LLM-клиент.

        Args:
            provider: Провайдер (yandex_cloud или кастомный). По умолчанию из конфига.
            model_or_uri: Имя модели или URI. По умолчанию из конфига.
        """
        from ml_benchmark.clients import CUSTOM_CLIENTS, YandexCloudClient

        provider = provider or self.api_provider
        model = model_or_uri or self.model

        # Встроенный провайдер
        if provider == "yandex_cloud":
            iam_token = self.yc_iam_token
            if not iam_token:
                oauth = self.yc_oauth_token
                if oauth:
                    iam_token = self._exchange_oauth_for_iam(oauth)
                else:
                    raise ValueError("YC_IAM_TOKEN или YC_OAUTH_TOKEN не установлен в .env файле")
            return YandexCloudClient(iam_token=iam_token, model_uri=model, timeout=self.timeout)

        # Кастомные провайдеры
        if provider in CUSTOM_CLIENTS:
            client_cls = CUSTOM_CLIENTS[provider]
            token = self.get_token(provider)
            if not token:
                raise ValueError(f"{provider.upper()}_TOKEN не установлен в .env файле")
            return client_cls(token=token, model_name=model, timeout=self.timeout)

        available = ["yandex_cloud", *list(CUSTOM_CLIENTS.keys())]
        raise ValueError(f"Провайдер '{provider}' не найден. Доступные: {', '.join(available)}")

    def _exchange_oauth_for_iam(self, oauth_token: str) -> str:
        """Обменять OAuth-токен на IAM-токен."""
        import urllib.request

        from ml_benchmark.config.constants import YC_IAM_URL

        data = json.dumps({"yandexPassportOauthToken": oauth_token}).encode("utf-8")
        req = urllib.request.Request(
            YC_IAM_URL,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))["iamToken"]


@lru_cache
def get_settings(config_path: str = "configs/default.yaml") -> Settings:
    """Получить кэшированный экземпляр настроек."""
    return Settings(config_path)
