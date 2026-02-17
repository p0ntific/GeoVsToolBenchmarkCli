---
name: usage-guide
description: Пошаговая справка по использованию проекта ML Benchmark. Используй когда пользователь спрашивает как установить, настроить, запустить проект, подготовить данные или проанализировать результаты.
---

# Справка по использованию ML Benchmark

Покажи пользователю пошаговое руководство по работе с проектом.

## Установка

```bash
# Клонировать
git clone https://github.com/p0ntific/GeoVsToolBenchmarkCli.git
cd GeoVsToolBenchmarkCli

# Виртуальное окружение
python -m venv .venv
source .venv/bin/activate

# Установка
pip install -e .          # Для использования
pip install -e ".[dev]"   # Для разработки
```

## Конфигурация

### 1. Токены (.env)

Создай `.env` в корне проекта:
```
YC_OAUTH_TOKEN=ваш_oauth_токен
```

Получить токен: https://oauth.yandex.ru/

### 2. Модели (configs/models.yaml)

```bash
cp configs/models.yaml.example configs/models.yaml
```

Добавить дообученную модель:
```yaml
custom_models:
  my_tuned_model:
    uri: 'ds://...'
    provider: 'yandex_cloud'
    description: 'Моя дообученная модель'
    delay_between_requests: 2.0
```

### 3. Промпты (configs/prompts.json)

Создай `configs/prompts.json` с системными промптами:
```json
{
  "default": "Ты помощник по поиску недвижимости..."
}
```

## Типичный workflow

### Шаг 1: Подготовка данных

Запусти `ml-benchmark`, выбери:
- **Пункт 1** — сгенерировать синтетические данные
- **Пункт 2/3** — загрузить свой train/test файл

Формат файла:
```json
[
  {"question": "квартира у метро Сокол", "label": "GEO"},
  {"question": "квартира с балконом", "label": "TAG"}
]
```

### Шаг 2: Настройка моделей

**Пункт 4** — управление моделями:
- Добавить дообученную модель по URI
- Просмотреть список доступных моделей

### Шаг 3: Запуск теста

**Пункт 5** — запустить inference:
1. Выбрать датасет
2. Выбрать модель
3. Выбрать системный промпт
4. Дождаться завершения (прогресс отображается)
5. Согласиться на оценку результатов

При прерывании (Ctrl+C) прогресс сохраняется автоматически.

### Шаг 4: Анализ результатов

- **Пункт 6** — построить сравнительные графики
- **Пункт 7** — сгенерировать JSON-отчёт

### Шаг 5: Возобновление

- **Пункт 8** — загрузить сохранение прерванной операции

## Структура артефактов

```
artifacts/
├── datasets/{name}/       # Датасеты (train.json, test.json, meta.json)
├── results/               # Результаты inference (JSONL)
├── evaluations/           # Метрики оценки (JSON)
├── charts/                # Графики (PNG)
└── reports/               # Отчёты (JSON)
```

## Команды разработки

```bash
ruff check src/ tests/                           # Линтер
ruff format src/ tests/                           # Форматирование
mypy src/ml_benchmark/                            # Проверка типов
pytest --cov=ml_benchmark --cov-report=term-missing  # Тесты
```
