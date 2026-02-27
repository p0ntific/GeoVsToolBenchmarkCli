# ML Benchmark

[![CI](https://github.com/p0ntific/GeoVsToolBenchmarkCli/actions/workflows/ci.yml/badge.svg)](https://github.com/p0ntific/GeoVsToolBenchmarkCli/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Интерактивный CLI-инструмент для бенчмаркинга моделей YandexGPT на задаче классификации запросов: **GEO** (географические объекты) vs **TAG** (теговый поиск).

Инструмент позволяет генерировать датасеты, запускать inference на различных моделях, оценивать качество классификации (precision, recall, F1) и сравнивать результаты дообучения.

## Возможности

- **Генерация датасетов** — создание синтетических данных для обучения и тестирования
- **Загрузка данных** — импорт собственных train/test выборок в формате JSON
- **Управление моделями** — добавление и настройка моделей YandexGPT (baseline и дообученных)
- **Inference** — запуск моделей на тестовых данных с автоматическим сохранением прогресса
- **Оценка** — вычисление метрик (accuracy, precision, recall, F1, confusion matrix)
- **Групповое сравнение** — статистические тесты (Кохрен Q, Макнемара) для сравнения моделей
- **Визуализация** — построение сравнительных графиков между моделями
- **Отчёты** — генерация подробных JSON-отчётов с метриками и анализом ошибок

## Пример использования

```bash
$ ml-benchmark
```

Приложение запускается в интерактивном режиме с текстовым меню:

```
┌──────────────────────────────────┐
│          ML Benchmark            │
├──────────────────────────────────┤
│  Датасеты: 1 (GEO: 50, TAG: 50) │
│  Модели: 2                       │
│  Сохранения: 0                   │
└──────────────────────────────────┘

> Выберите действие:
  1. Сгенерировать датасет
  2. Загрузить датасет
  3. Конвертировать датасет → JSONL
  4. Управление моделями
  5. Запустить тест
  6. Оценка группы моделей
  7. Построить графики
  8. Графики из отчёта группы
  9. Сформировать отчёт
  10. Загрузить сохранение
  11. Помощь
  Выход
```

### Типичный сценарий работы

1. **Подготовка данных**: сгенерировать или загрузить датасет (пункт 1 или 2)
2. **Конвертация**: при необходимости конвертировать в JSONL для дообучения (пункт 3)
3. **Настройка моделей**: добавить baseline и дообученную модель (пункт 4)
4. **Запуск теста**: выбрать датасет и модель, запустить inference (пункт 5)
5. **Групповое сравнение**: статистический анализ нескольких моделей (пункт 6)
6. **Анализ результатов**: построить графики и сгенерировать отчёт (пункты 7-9)

### Формат входных данных

Датасет представляет собой JSON-файл, где каждый элемент содержит вопрос и метку класса:

```json
[
    {"question": "квартира у метро Сокол", "label": "GEO"},
    {"question": "квартира с балконом и камином", "label": "TAG"}
]
```

## Установка и запуск

### Требования

- Python >= 3.10
- Токены доступа к API Yandex Cloud (см. раздел [Конфигурация](#конфигурация))

### Установка

```bash
# Клонировать репозиторий
git clone https://github.com/p0ntific/GeoVsToolBenchmarkCli.git
cd GeoVsToolBenchmarkCli

# Создать виртуальное окружение
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# Установить пакет
pip install -e .

# Для разработки (с линтером, тестами и т.д.)
pip install -e ".[dev]"
```

### Конфигурация

1. Создайте файл `.env` в корне проекта с токенами:

```bash
YC_OAUTH_TOKEN=ваш_oauth_токен_yandex_cloud
```

2. Скопируйте пример конфигурации моделей:

```bash
cp configs/models.yaml.example configs/models.yaml
```

3. При необходимости отредактируйте `configs/default.yaml` (API-настройки, параметры inference).

### Запуск

```bash
ml-benchmark
```

Или напрямую через модуль:

```bash
python -m ml_benchmark
```

## Разработка

### Настройка окружения

```bash
pip install -e ".[dev]"

# Установить pre-commit хуки
pip install pre-commit
pre-commit install
```

### Запуск проверок

```bash
# Линтер
ruff check src/ tests/

# Форматирование
ruff format src/ tests/

# Проверка типов
mypy src/ml_benchmark/

# Тесты с покрытием
pytest --cov=ml_benchmark --cov-report=term-missing
```

## Архитектура

```
src/ml_benchmark/
├── cli.py                  # Главный цикл интерактивного меню (11 пунктов)
├── clients/                # Клиенты для LLM API
│   ├── base.py             #   Абстрактный базовый клиент (BaseClient)
│   ├── yandex_cloud.py     #   Реализация для Yandex Cloud API
│   └── custom/             #   Кастомные клиенты (gitignored)
├── commands/               # Обработчики команд меню
│   ├── generate.py         #   Генерация датасетов
│   ├── upload.py           #   Загрузка пользовательских данных
│   ├── convert.py          #   Конвертация в JSONL
│   ├── models.py           #   Управление моделями
│   ├── run.py              #   Запуск inference
│   ├── group_eval.py       #   Оценка группы моделей (стат. тесты)
│   ├── plots.py            #   Визуализация
│   ├── group_plots.py      #   Графики из отчёта группы
│   ├── report.py           #   Генерация отчётов
│   ├── saves.py            #   Загрузка сохранений
│   └── help.py             #   Помощь
├── config/                 # Конфигурация
│   ├── constants.py        #   Константы (метки, URL, значения по умолчанию)
│   └── settings.py         #   Загрузка настроек из YAML + .env
├── core/                   # Ядро логики
│   ├── evaluator.py        #   Парсер tool_calls + метрики + оценка
│   ├── group_evaluator.py  #   Групповое сравнение (Кохрен Q, Макнемара)
│   ├── runner.py           #   Inference runner с сохранениями
│   ├── generator.py        #   Генерация синтетических данных
│   ├── humanizer.py        #   Очеловечивание запросов
│   ├── splitter.py         #   Разделение данных train/test
│   ├── converter.py        #   Конвертация форматов данных
│   ├── plotter.py          #   Построение графиков (matplotlib/seaborn)
│   └── reporter.py         #   Генерация JSON-отчётов
├── models/                 # Pydantic-схемы данных
│   ├── dataset.py          #   DatasetItem, DatasetMeta
│   ├── experiment.py       #   InferenceResult, InferenceConfig
│   ├── metrics.py          #   ClassMetrics, EvaluationMetrics
│   ├── group_eval.py       #   GroupEvalReport, McnemarResult, CochranQResult
│   ├── report.py           #   Схемы отчётов
│   └── save_state.py       #   SaveState для прерванных операций
├── storage/                # Управление файлами и артефактами
│   ├── artifacts.py        #   Менеджер датасетов и результатов
│   ├── models_registry.py  #   Реестр конфигураций моделей
│   └── saves_manager.py    #   Менеджер сохранений
└── utils/                  # Утилиты
    ├── console.py          #   Rich-консоль и форматирование
    └── validation.py       #   Валидация ввода
```

### Поток данных

```
Пользователь → Меню (cli.py) → Команда (commands/) → Клиент API (clients/)
                                                           ↓
Отчёт (reporter) ← Визуализация (plotter) ← Оценка (evaluator) ← Результаты (storage/)
```

### Ключевые компоненты

| Компонент | Описание |
|-----------|----------|
| `BaseClient` | Абстрактный клиент LLM API с методами `chat()` и `chat_retry()` |
| `ToolCallParser` | Парсер XML-подобных tool_calls из ответов модели |
| `Evaluator` | Оценка классификации: accuracy, precision, recall, F1, confusion matrix |
| `GroupEvaluator` | Статистическое сравнение группы моделей (Кохрен Q, Макнемара) |
| `InferenceRunner` | Запуск inference с поддержкой автосохранений при прерывании |
| `ArtifactsManager` | Менеджер жизненного цикла датасетов и результатов |
| `SavesManager` | Персистентное хранение прогресса для возобновления операций |

## Автоматизация разработки (Claude Code)

Проект включает набор **скиллов** и **команд** для [Claude Code](https://docs.anthropic.com/en/docs/claude-code), которые упрощают типовые задачи разработки.

### Скиллы (автоматические)

Скиллы в `.claude/skills/` подключаются автоматически по контексту задачи — Claude сам определяет, когда их применить:

| Скилл              | Когда активируется                                          |
| ------------------- | ----------------------------------------------------------- |
| `add-client`        | Подключение нового LLM-провайдера (OpenAI, Anthropic и др.) |
| `add-command`       | Добавление нового пункта в интерактивное CLI-меню           |
| `write-tests`       | Написание unit-тестов для модуля                             |
| `add-metric`        | Добавление метрики оценки (Cohen's Kappa, MCC и др.)        |
| `usage-guide`       | Вопросы об установке, настройке, запуске проекта             |
| `debug-inference`   | Диагностика проблем с inference                              |

### Команды (ручной вызов)

Команды в `.claude/commands/` вызываются вручную через slash-команды:

```bash
/project:add-client        /project:add-metric
/project:add-command       /project:usage-guide
/project:write-tests       /project:debug-inference
```

Подробнее — в [agents.md](agents.md).

## Используемые технологии

- [Pydantic](https://docs.pydantic.dev/) — валидация данных и сериализация
- [Rich](https://rich.readthedocs.io/) — форматирование вывода в терминале
- [InquirerPy](https://inquirerpy.readthedocs.io/) — интерактивные CLI-меню
- [matplotlib](https://matplotlib.org/) / [seaborn](https://seaborn.pydata.org/) — визуализация
- [pandas](https://pandas.pydata.org/) — обработка данных
- [Ruff](https://docs.astral.sh/ruff/) — линтинг и форматирование кода
- [pytest](https://docs.pytest.org/) — тестирование

## Лицензия

Этот проект распространяется под лицензией MIT. Подробности в файле [LICENSE](LICENSE).
