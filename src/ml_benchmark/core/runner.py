"""Inference runner с поддержкой сохранений."""

import json
import time
from pathlib import Path
from typing import Any, Optional, Callable

from ml_benchmark.clients.base import BaseClient, Message
from ml_benchmark.models.experiment import InferenceResult, InferenceConfig
from ml_benchmark.models.save_state import SaveState
from ml_benchmark.storage.saves_manager import SavesManager


class InferenceRunner:
    """Runner для inference с поддержкой сохранений.

    Поддерживает:
    - Продолжение с сохранения при прерывании
    - Сохранение результатов в JSONL
    - Callback on_result для отображения прогресса на уровне CLI

    Пример:
        runner = InferenceRunner(
            client=client,
            saves_manager=SavesManager(Path("saves/")),
            results_dir="results/"
        )

        results = runner.run(
            config=InferenceConfig(
                experiment_id="baseline_v1",
                system_prompt=system_prompt,
            ),
            questions=questions,
            saves_manager=saves_manager,
            save_state=save_state,
        )
    """

    def __init__(
        self,
        client: BaseClient,
        results_dir: str = "results",
    ):
        """Инициализация inference runner.

        Args:
            client: LLM клиент для inference
            results_dir: Директория для результатов
        """
        self.client = client
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def _get_results_path(self, experiment_id: str) -> Path:
        """Получить путь к файлу результатов."""
        safe_id = experiment_id.replace("/", "_").replace("\\", "_")
        return self.results_dir / f"{safe_id}.results.jsonl"

    def _load_existing_results(self, experiment_id: str) -> dict[str, InferenceResult]:
        """Загрузить существующие результаты."""
        results: dict[str, InferenceResult] = {}
        path = self._get_results_path(experiment_id)

        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            data = json.loads(line)
                            results[data["question_id"]] = InferenceResult(**data)
            except Exception as e:
                print(f"Ошибка загрузки существующих результатов: {e}")

        return results

    def _append_result(self, results_path: Path, result: InferenceResult) -> None:
        """Добавить результат в файл."""
        with open(results_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(result.model_dump(), ensure_ascii=False) + "\n")

    def _run_single(
        self,
        question_id: str,
        question: str,
        config: InferenceConfig,
    ) -> InferenceResult:
        """Запустить inference для одного вопроса."""
        start_time = time.time()

        try:
            messages = [
                Message(role="system", content=config.system_prompt),
                Message(role="user", content=question),
            ]

            response = self.client.chat_retry(
                messages=messages,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
            )

            duration_ms = int((time.time() - start_time) * 1000)

            return InferenceResult(
                question_id=question_id,
                question=question,
                response=response.content,
                model=response.model,
                duration_ms=duration_ms,
                usage=response.usage,
            )

        except Exception as e:
            duration_ms = int((time.time() - start_time) * 1000)
            print(f"Ошибка inference для {question_id}: {e}")

            return InferenceResult(
                question_id=question_id,
                question=question,
                response="",
                model=self.client.model,
                duration_ms=duration_ms,
                error=str(e),
            )

    def run(
        self,
        config: InferenceConfig,
        questions: dict[str, str],
        saves_manager: SavesManager,
        save_state: SaveState,
        on_result: Optional[Callable[[InferenceResult], None]] = None,
        results_path: Optional[Path] = None,
    ) -> list[InferenceResult]:
        """Запустить inference на всех вопросах.

        Args:
            config: Конфигурация inference
            questions: Словарь question_id -> текст вопроса
            saves_manager: Менеджер сохранений
            save_state: Состояние сохранения
            on_result: Опциональный callback для каждого результата
            results_path: Путь к JSONL файлу результатов (по умолчанию автогенерация)

        Returns:
            Список всех InferenceResult
        """
        if results_path is None:
            results_path = self._get_results_path(config.experiment_id)

        # Загрузить существующие результаты
        results = self._load_existing_results(config.experiment_id)

        # Получить ожидающие элементы
        pending = list(save_state.pending_ids)

        if not pending:
            print(f"Все {len(questions)} вопросов уже обработаны")
            return list(results.values())

        print(f"Обработка {len(pending)} вопросов "
              f"({len(save_state.processed_ids)} уже готово)")

        for question_id in pending:
            question = questions[question_id]

            # Запустить inference
            result = self._run_single(question_id, question, config)
            results[question_id] = result

            # Сохранить результат
            self._append_result(results_path, result)

            # Обновить сохранение
            saves_manager.mark_processed(
                save_state,
                question_id,
                error=result.error,
            )
            saves_manager.update_save(save_state)

            # Callback
            if on_result:
                on_result(result)

            # Задержка между запросами
            if config.delay_between_requests > 0:
                time.sleep(config.delay_between_requests)

        print(f"Inference завершён: {len(results)} результатов, "
              f"{len(save_state.errors)} ошибок")

        return list(results.values())

    def get_results(self, experiment_id: str) -> list[InferenceResult]:
        """Загрузить все результаты эксперимента."""
        results = self._load_existing_results(experiment_id)
        return list(results.values())

    def get_summary(self, experiment_id: str) -> dict[str, Any]:
        """Получить сводку по эксперименту."""
        results = self.get_results(experiment_id)

        if not results:
            return {"error": "Результаты не найдены"}

        successful = [r for r in results if not r.error]
        failed = [r for r in results if r.error]

        durations = [r.duration_ms for r in successful]
        avg_duration = sum(durations) / len(durations) if durations else 0

        total_tokens = sum(
            (r.usage or {}).get("total_tokens", 0)
            for r in successful
        )

        return {
            "experiment_id": experiment_id,
            "всего": len(results),
            "успешно": len(successful),
            "ошибки": len(failed),
            "успешность": len(successful) / len(results) * 100 if results else 0,
            "среднее_время_мс": avg_duration,
            "всего_токенов": total_tokens,
            "модель": results[0].model if results else "неизвестно",
        }
