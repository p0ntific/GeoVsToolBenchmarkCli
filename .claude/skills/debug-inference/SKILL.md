---
name: debug-inference
description: Диагностика проблем с inference в ML Benchmark. Используй когда inference не работает, возвращает ошибки, пустые ответы, 401/403/429, некорректную классификацию или прерывается.
---

# Диагностика проблем с inference

Помоги пользователю найти и устранить проблему с inference в ML Benchmark.

## Типичные проблемы

### 1. Ошибка аутентификации (401/403)

**Проверь:**
- Файл `.env` существует и содержит `YC_OAUTH_TOKEN`
- Токен не истёк (OAuth-токены Yandex Cloud живут ~12 часов)
- IAM-токен корректно получается

**Файлы:**
- `src/ml_benchmark/config/settings.py` — загрузка токена
- `src/ml_benchmark/clients/yandex_cloud.py` — аутентификация

### 2. Rate limiting (429)

**Проверь:**
- `delay_between_requests` в `configs/default.yaml` (по умолчанию 0.5 сек)
- Для дообученных моделей рекомендуется 2.0+ сек
- `chat_retry()` должен обрабатывать 429 с экспоненциальным backoff

**Файлы:**
- `src/ml_benchmark/core/runner.py` — `InferenceRunner`
- `src/ml_benchmark/clients/yandex_cloud.py` — retry-логика

### 3. Пустые ответы / нет tool_call

**Проверь:**
- Системный промпт в `configs/prompts.json` корректно инструктирует модель
- Парсер обрабатывает формат ответа: `ToolCallParser` в `src/ml_benchmark/core/evaluator.py`
- Ответ модели содержит `<tool_call>` теги

**Диагностика:**
```python
from ml_benchmark.core.evaluator import ToolCallParser
parser = ToolCallParser()
result = parser.parse(response_text)
print(result.has_tool_calls)
print(result.first_tool)
print(result.parse_errors)
```

### 4. Неверная классификация

**Проверь:**
- Маппинг label -> tool: `LABEL_TO_TOOL` в `src/ml_benchmark/config/constants.py`
  - GEO -> ResolveEntities
  - TAG -> SearchTags
- Модель может использовать другие имена инструментов — проверь `_normalize_tool_name()`
- Посмотри `error_by_type` в результатах оценки

### 5. Прерванный inference

**Проверь:**
- `saves/` директория содержит `.json` файлы с состоянием
- Запусти пункт 10 в меню для возобновления
- Или найди сохранение программно:
  ```python
  from ml_benchmark.storage.saves_manager import SavesManager
  from pathlib import Path
  mgr = SavesManager(Path("saves/"))
  for save in mgr.list_incomplete():
      print(save.id, save.stage, save.progress_pct)
  ```

## Инструкции

1. Определи тип проблемы из описания пользователя
2. Прочитай соответствующие файлы конфигурации и кода
3. Предложи конкретное решение с кодом
4. Если нужно — напиши диагностический скрипт
5. Проверь, что исправление не ломает тесты:
   ```bash
   pytest tests/ -v
   ```
