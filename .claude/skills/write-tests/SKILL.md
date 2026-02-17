---
name: write-tests
description: Написание unit-тестов для модуля проекта. Используй когда нужно написать или дополнить тесты — генерирует pytest-классы с фикстурами, мок-клиентами и проверкой граничных случаев по паттернам проекта.
---

# Написать тесты для модуля

Напиши unit-тесты для указанного модуля проекта ML Benchmark.

## Контекст

Тесты расположены в `tests/`, используют pytest. Общие фикстуры в `tests/conftest.py`.

### Доступные фикстуры (conftest.py)

- `sample_dataset_items` — список dict с полями `question` и `label` (GEO/TAG)
- `sample_benchmark_items` — список `BenchmarkItem(id, question, label)`
- `sample_inference_results` — список `InferenceResult` с tool_call ответами
- `artifacts_dir(tmp_path)` — временная директория для артефактов
- `saves_dir(tmp_path)` — временная директория для сохранений

### Паттерн тестов

```python
"""Тесты для модуля {module_name}."""

import pytest

from ml_benchmark.module import ClassName


class TestClassName:
    """Тесты для ClassName."""

    def setup_method(self):
        """Настройка перед каждым тестом."""
        self.instance = ClassName()

    def test_basic_functionality(self):
        """Проверить базовую функциональность."""
        result = self.instance.method(input_data)
        assert result == expected

    def test_edge_case_empty_input(self):
        """Проверить пустой ввод."""
        result = self.instance.method([])
        assert result == default_value

    def test_error_handling(self):
        """Проверить обработку ошибок."""
        with pytest.raises(ValueError, match="сообщение"):
            self.instance.method(invalid_input)
```

### Паттерн тестов с фикстурами

```python
class TestWithFixtures:
    def test_with_sample_data(self, sample_dataset_items):
        """Тест с использованием общей фикстуры."""
        result = process(sample_dataset_items)
        assert len(result) > 0

    def test_with_tmp_dir(self, tmp_path):
        """Тест с временными файлами."""
        test_file = tmp_path / "test.json"
        test_file.write_text('[]')
        result = load(str(test_file))
        assert result == []
```

### Паттерн мок-клиентов

```python
from ml_benchmark.clients.base import BaseClient, ChatResponse, Message

class MockClient(BaseClient):
    def __init__(self, responses=None):
        self._model = "mock-model"
        self.responses = responses or ["default response"]
        self.call_count = 0

    @property
    def model(self):
        return self._model

    def chat(self, messages, temperature=0.2, max_tokens=4096):
        response = self.responses[min(self.call_count, len(self.responses) - 1)]
        self.call_count += 1
        return ChatResponse(content=response, raw_response={}, model=self._model)

    def chat_retry(self, messages, **kwargs):
        return self.chat(messages)
```

## Инструкции

1. **Прочитай модуль**, для которого нужны тесты
2. **Создай файл** `tests/test_{module_name}.py`
3. **Определи тест-классы** для каждого публичного класса/функции
4. **Покрой сценарии**:
   - Happy path (основной сценарий)
   - Граничные случаи (пустые данные, один элемент)
   - Ошибочные данные (невалидный ввод)
   - Edge cases специфичные для модуля
5. **Используй фикстуры** из conftest.py где возможно
6. **Проверь**:
   ```bash
   pytest tests/test_{module_name}.py -v --cov=ml_benchmark.{module_path}
   ruff check tests/test_{module_name}.py
   ```

Именование: `test_{что_тестируем}_{сценарий}`, например `test_parse_empty_response`, `test_split_single_item`.

Docstrings тестов — на русском, кратко описывают что проверяется.
