"""Клиент для Yandex Cloud Foundation Models API (fine-tuned модели)."""

import json
import time
import urllib.error
import urllib.request
from typing import Optional

from ml_benchmark.clients.base import BaseClient, ChatResponse, Message


class YandexCloudClient(BaseClient):
    """Клиент для Yandex Cloud Foundation Models API.

    Для дообученных моделей с URI: gpt://folder_id/model/version@tuning_suffix
    """

    API_URL = "https://llm.api.cloud.yandex.net/foundationModels/v1/completion"

    def __init__(
        self,
        iam_token: str,
        model_uri: str,
        timeout: int = 120,
        max_retries: int = 10,
        retry_delay: float = 2.0,
    ):
        self.iam_token = iam_token
        self.model_uri = model_uri
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self._model_name = model_uri

    @property
    def model(self) -> str:
        return self._model_name

    def chat(
        self,
        messages: list[Message],
        temperature: float = 0.1,
        max_tokens: int = 4096,
    ) -> ChatResponse:
        payload = {
            "modelUri": self.model_uri,
            "completionOptions": {
                "temperature": temperature,
                "maxTokens": max_tokens,
            },
            "messages": [{"role": m.role, "text": m.content} for m in messages],
        }
        data = json.dumps(payload).encode("utf-8")

        req = urllib.request.Request(
            url=self.API_URL,
            data=data,
            headers={
                "Authorization": f"Bearer {self.iam_token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            response_data = json.loads(resp.read().decode("utf-8"))

        result = response_data.get("result", {})
        alternatives = result.get("alternatives", [])
        if not alternatives:
            raise ValueError(f"Пустой ответ от YC API: {response_data}")

        text = alternatives[0].get("message", {}).get("text", "")
        usage_raw = result.get("usage", {})
        usage = {
            "input_tokens": int(usage_raw.get("inputTextTokens", 0)),
            "output_tokens": int(usage_raw.get("completionTokens", 0)),
            "total_tokens": int(usage_raw.get("totalTokens", 0)),
        }

        return ChatResponse(
            content=text,
            raw_response=response_data,
            model=self._model_name,
            usage=usage,
        )

    def chat_retry(
        self,
        messages: list[Message],
        temperature: float = 0.1,
        max_tokens: int = 4096,
        retries: int = 10,
        backoff_sec: float = 2.0,
    ) -> ChatResponse:
        last_err: Optional[Exception] = None

        for i in range(retries):
            try:
                return self.chat(messages, temperature, max_tokens)
            except urllib.error.HTTPError as e:
                last_err = e
                if e.code == 429:
                    time.sleep(min(backoff_sec * (2**i), 60))
                elif e.code in (500, 502, 503, 504):
                    time.sleep(backoff_sec * (i + 1))
                else:
                    raise
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last_err = e
                time.sleep(backoff_sec * (i + 1))

        if last_err:
            raise last_err
        raise RuntimeError("Все попытки исчерпаны")
