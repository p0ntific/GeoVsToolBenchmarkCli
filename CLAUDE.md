# ML Benchmark — Инструкции для Claude Code

## Описание проекта

ML Benchmark — интерактивный CLI для бенчмаркинга моделей YandexGPT на задаче классификации запросов: **GEO** (географические объекты) vs **TAG** (теговый поиск). Проект написан на Python 3.10+, интерфейс и комментарии на русском языке.

## Структура проекта

```
src/ml_benchmark/
├── cli.py                  # Главный цикл меню (App), 11 пунктов
├── clients/                # LLM-клиенты (plugin-архитектура)
│   ├── base.py             #   BaseClient (ABC), Message, ChatResponse
│   ├── yandex_cloud.py     #   YandexCloudClient
│   └── custom/             #   Кастомные клиенты (gitignored, NDA)
├── commands/               # Обработчики команд меню
│   ├── generate.py         #   1. Сгенерировать датасет
│   ├── upload.py           #   2. Загрузить датасет
│   ├── convert.py          #   3. Конвертировать датасет → JSONL
│   ├── models.py           #   4. Управление моделями
│   ├── run.py              #   5. Запустить тест
│   ├── group_eval.py       #   6. Оценка группы моделей
│   ├── plots.py            #   7. Построить графики
│   ├── group_plots.py      #   8. Графики из отчёта группы
│   ├── report.py           #   9. Сформировать отчёт
│   ├── saves.py            #   10. Загрузить сохранение
│   └── help.py             #   11. Помощь
├── config/                 # Настройки (YAML + .env)
│   ├── constants.py        #   Константы, маппинги, дефолты
│   └── settings.py         #   Settings (загрузка конфигурации)
├── core/                   # Бизнес-логика
│   ├── evaluator.py        #   ToolCallParser, MetricsCollector, Evaluator
│   ├── group_evaluator.py  #   GroupEvaluator (стат. сравнение моделей)
│   ├── runner.py           #   InferenceRunner
│   ├── generator.py        #   Генерация синтетических данных
│   ├── humanizer.py        #   Очеловечивание запросов
│   ├── splitter.py         #   DataSplitter
│   ├── converter.py        #   DatasetConverter
│   ├── plotter.py          #   ResultsVisualizer, PipelinePlots
│   └── reporter.py         #   Reporter
├── models/                 # Pydantic-схемы данных
│   ├── dataset.py          #   DatasetItem, DatasetMeta, ValidationReport
│   ├── experiment.py       #   InferenceResult, InferenceConfig, ModelInfo
│   ├── metrics.py          #   ClassMetrics, EvaluationMetrics, ConfusionMatrix
│   ├── group_eval.py       #   GroupEvalReport, McnemarResult, CochranQResult
│   ├── report.py           #   Схемы отчётов
│   └── save_state.py       #   SaveState
├── storage/                # Файловые менеджеры
│   ├── artifacts.py        #   ArtifactsManager
│   ├── models_registry.py  #   ModelsRegistry
│   └── saves_manager.py    #   SavesManager
└── utils/
    ├── console.py          #   Rich-консоль, стили
    └── validation.py       #   Валидация датасетов
```

## Ключевые паттерны

### Dependency Injection

Все команды получают одинаковый набор зависимостей:

```python
def execute(
    settings: Settings,
    artifacts: ArtifactsManager,
    registry: ModelsRegistry,
    saves: SavesManager,
) -> None:
```

### Plugin-архитектура клиентов

Клиенты наследуют `BaseClient` (ABC) и реализуют:
- `model` (property) — имя модели
- `chat(messages, temperature, max_tokens)` → `ChatResponse`
- `chat_retry(messages, ...)` → `ChatResponse` с повторными попытками

Регистрация в `clients/__init__.py` через `CUSTOM_CLIENTS` dict.

### Pydantic-модели

Все данные описаны через `pydantic.BaseModel`. Для новых моделей — файл в `models/`.

## Соглашения по коду

- **Язык**: комментарии, docstrings, UI — русский
- **Стиль**: PEP 8, ruff (line-length=120)
- **Типы**: type hints обязательны для models/, рекомендуются везде
- **Docstrings**: Google-style, на русском
- **Тесты**: pytest, фикстуры в `conftest.py`, классы `TestXxx` с `setup_method()`

## Команды разработки

```bash
# Линтер
ruff check src/ tests/

# Форматирование
ruff format src/ tests/

# Типы
mypy src/ml_benchmark/

# Тесты
pytest --cov=ml_benchmark --cov-report=term-missing

# Запуск приложения
ml-benchmark
```

## Важно

- **Секреты**: `.env`, `configs/models.yaml`, `configs/prompts.json` — в `.gitignore`, НИКОГДА не коммитить
- **NDA-клиенты**: `src/ml_benchmark/clients/custom/` — gitignored, не трогать
- Все зависимости в `pyproject.toml`, установка: `pip install -e ".[dev]"`
- Покрытие тестами >= 70% (сейчас ~85%)
- Unicode (кириллица) — допустим, ruff настроен соответственно (RUF001-003 ignored)

## Скиллы (автоматические)

В `.claude/skills/` настроены скиллы, которые Claude подключает автоматически по контексту задачи:

| Скилл              | Когда активируется                            |
| ------------------- | --------------------------------------------- |
| `add-client`        | Нужно подключить нового LLM-провайдера        |
| `add-command`       | Нужно добавить пункт в CLI-меню               |
| `write-tests`       | Нужно написать или дополнить тесты             |
| `add-metric`        | Нужно добавить метрику оценки                  |
| `usage-guide`       | Вопросы об установке, настройке, запуске       |
| `debug-inference`   | Проблемы с inference (ошибки, пустые ответы)   |

## Команды (ручной вызов)

В `.claude/commands/` есть slash-команды для вызова вручную:

- `/project:add-client` — добавление нового LLM-клиента
- `/project:add-command` — добавление новой команды в CLI-меню
- `/project:write-tests` — написание тестов для модуля
- `/project:add-metric` — добавление новой метрики оценки
- `/project:usage-guide` — справка по использованию проекта
- `/project:debug-inference` — диагностика проблем с inference
