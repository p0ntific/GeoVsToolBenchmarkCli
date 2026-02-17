# Как помочь проекту

Спасибо за интерес к ML Benchmark! Я рад любому вкладу.

## Сообщить о проблеме

Если вы нашли баг или хотите предложить улучшение:

1. Проверьте, нет ли уже [открытого issue](https://github.com/p0ntific/GeoVsToolBenchmarkCli/issues) по вашей теме
2. Создайте новый issue с описанием проблемы и шагами воспроизведения

## Внести изменения

1. Форкните репозиторий
2. Создайте ветку от `main`:
    ```bash
    git checkout -b feature/my-feature
    ```
3. Настройте окружение:
    ```bash
    pip install -e ".[dev]"
    pre-commit install
    ```
4. Внесите изменения и убедитесь, что проверки проходят:
    ```bash
    ruff check src/ tests/
    ruff format src/ tests/
    mypy src/ml_benchmark/
    pytest --cov=ml_benchmark
    ```
5. Оформите коммиты в соответствии с [Conventional Commits](https://www.conventionalcommits.org/):
    ```
    feat: добавить поддержку нового провайдера
    fix: исправить парсинг tool_calls с вложенным JSON
    docs: обновить README
    ```
6. Создайте Pull Request с описанием изменений

## Стиль кода

- Форматирование и линтинг: **Ruff** (настроен в `pyproject.toml`)
- Проверка типов: **mypy**
- Длина строки: **120 символов**
- Язык комментариев и docstrings: **русский**
- Стиль docstrings: Google-style

## Связь с разработчиками

Создайте [issue](https://github.com/p0ntific/GeoVsToolBenchmarkCli/issues) на GitHub.
