---
name: add-command
description: Добавление новой команды в интерактивное CLI-меню. Используй когда нужно добавить новый пункт меню — создаёт обработчик команды с правильной сигнатурой DI и регистрирует в cli.py.
---

# Добавить новую команду в CLI-меню

Создай новую команду для интерактивного меню ML Benchmark.

## Контекст

Все команды — функции `execute()` в `src/ml_benchmark/commands/`. Они регистрируются в `cli.py` через `COMMAND_MAP`.

### Сигнатура команды

```python
def execute(
    settings: Settings,
    artifacts: ArtifactsManager,
    registry: ModelsRegistry,
    saves: SavesManager,
) -> None:
```

### Зависимости

- `Settings` — конфигурация, пути, создание клиентов
- `ArtifactsManager` — хранение датасетов, результатов, оценок, графиков
- `ModelsRegistry` — реестр моделей (config + custom)
- `SavesManager` — сохранение/возобновление прерванных операций

### UI-инструменты

```python
from InquirerPy import inquirer          # Интерактивные меню
from ml_benchmark.utils.console import (
    console,        # Rich Console
    print_header,   # Заголовок секции
    print_success,  # Успешное сообщение
    print_warning,  # Предупреждение
    print_error,    # Ошибка
    print_info,     # Информация
)
```

## Инструкции

1. **Создай файл** `src/ml_benchmark/commands/{command_name}.py`:
   - Функция `execute(settings, artifacts, registry, saves) -> None`
   - Используй `print_header("Название")` в начале
   - Используй `inquirer.select()` / `inquirer.text()` / `inquirer.confirm()` для ввода
   - Обработка ошибок через `print_error()`

2. **Зарегистрируй** в `src/ml_benchmark/cli.py`:
   - Добавь import в начало файла: `from ml_benchmark.commands import {command_name}`
   - Добавь пункт в `MENU_CHOICES`:
     ```python
     {"name": "N. Описание команды", "value": "command_name"},
     ```
   - Добавь в `COMMAND_MAP`:
     ```python
     "command_name": command_name.execute,
     ```

3. **Проверь**:
   ```bash
   ruff check src/ml_benchmark/commands/{command_name}.py
   ```

## Шаблон команды

```python
"""Описание команды."""

from InquirerPy import inquirer

from ml_benchmark.config.settings import Settings
from ml_benchmark.storage.artifacts import ArtifactsManager
from ml_benchmark.storage.models_registry import ModelsRegistry
from ml_benchmark.storage.saves_manager import SavesManager
from ml_benchmark.utils.console import console, print_error, print_header, print_success


def execute(
    settings: Settings,
    artifacts: ArtifactsManager,
    registry: ModelsRegistry,
    saves: SavesManager,
) -> None:
    """Выполнить команду."""
    print_header("Название команды")

    # 1. Получить ввод от пользователя
    # 2. Загрузить/провалидировать данные
    # 3. Выполнить логику
    # 4. Сохранить результаты
    # 5. Показать результат

    print_success("Готово!")
```

Смотри `src/ml_benchmark/commands/run.py` как образец сложной команды, `src/ml_benchmark/commands/help.py` как образец простой.
