---
name: add-client
description: Добавление нового LLM-клиента в проект. Используй когда нужно подключить нового провайдера API (OpenAI, Anthropic, локальную модель и т.п.) — создаёт класс клиента, регистрирует его и генерирует тесты.
---

# Добавить нового LLM-клиента

Создай нового клиента для LLM API в проекте ML Benchmark.

## Контекст

Проект использует plugin-архитектуру для LLM-клиентов. Все клиенты наследуют `BaseClient` из `src/ml_benchmark/clients/base.py`.

### Базовый интерфейс

```python
from ml_benchmark.clients.base import BaseClient, Message, ChatResponse

class BaseClient(ABC):
    @property
    @abstractmethod
    def model(self) -> str: ...

    @abstractmethod
    def chat(self, messages: list[Message], temperature: float = 0.2, max_tokens: int = 4096) -> ChatResponse: ...

    @abstractmethod
    def chat_retry(self, messages: list[Message], temperature: float = 0.2, max_tokens: int = 4096, retries: int = 3, backoff_sec: float = 1.5) -> ChatResponse: ...
```

### Типы данных

```python
@dataclass
class Message:
    role: str  # "system", "user", "assistant"
    content: str

@dataclass
class ChatResponse:
    content: str
    raw_response: dict[str, Any]
    model: str
    usage: dict[str, int] | None = None
```

## Инструкции

1. **Создай файл** `src/ml_benchmark/clients/{provider_name}.py`:
   - Класс `{Provider}Client(BaseClient)`
   - `__init__` принимает токен/ключ, model URI, timeout, retry параметры
   - `model` property возвращает имя модели
   - `chat()` — один запрос через HTTP (используй `urllib.request` как в `yandex_cloud.py`)
   - `chat_retry()` — с экспоненциальным backoff для 429, 500-504

2. **Зарегистрируй** в `src/ml_benchmark/clients/__init__.py`:
   - Добавь import в секцию регистрации
   - Добавь в `CUSTOM_CLIENTS` dict или рядом с `YandexCloudClient`

3. **Добавь поддержку** в `src/ml_benchmark/config/settings.py`:
   - В метод `create_llm_client()` добавь ветку для нового провайдера

4. **Напиши тесты** в `tests/test_clients_{provider}.py`:
   - Тест создания клиента
   - Тест `chat()` с мок-ответом
   - Тест `chat_retry()` с ошибками и успехом
   - Тест `model` property

5. **Проверь**:
   ```bash
   ruff check src/ml_benchmark/clients/
   pytest tests/test_clients*.py -v
   ```

## Пример

Смотри `src/ml_benchmark/clients/yandex_cloud.py` как образец. Ключевые отличия для нового провайдера:
- Другой URL API
- Другой формат payload
- Другая схема аутентификации
- Другой формат ответа (маппинг на ChatResponse)

Соблюдай соглашения: docstrings на русском, type hints, line-length <= 120.
