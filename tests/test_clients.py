"""Tests for clients/base.py."""

from ml_benchmark.clients.base import BaseClient, ChatResponse, Message


class TestMessage:
    def test_creation(self):
        m = Message(role="user", content="hello")
        assert m.role == "user"
        assert m.content == "hello"

    def test_system_message(self):
        m = Message(role="system", content="You are a helper.")
        assert m.role == "system"


class TestChatResponse:
    def test_creation(self):
        r = ChatResponse(content="response", raw_response={"id": "123"}, model="test")
        assert r.content == "response"
        assert r.model == "test"

    def test_with_usage(self):
        r = ChatResponse(
            content="test",
            raw_response={},
            model="m",
            usage={"input_tokens": 10, "output_tokens": 20},
        )
        assert r.usage["input_tokens"] == 10

    def test_without_usage(self):
        r = ChatResponse(content="test", raw_response={}, model="m")
        assert r.usage is None


class ConcreteClient(BaseClient):
    """Concrete implementation for testing."""

    def __init__(self):
        self._model = "test-model"
        self.last_messages = None

    @property
    def model(self):
        return self._model

    def chat(self, messages, temperature=0.2, max_tokens=4096):
        self.last_messages = messages
        return ChatResponse(content="response", raw_response={}, model=self._model)

    def chat_retry(self, messages, temperature=0.2, max_tokens=4096, retries=3, backoff_sec=1.5):
        return self.chat(messages, temperature, max_tokens)


class TestBaseClient:
    def test_chat_with_prompt_user_only(self):
        client = ConcreteClient()
        result = client.chat_with_prompt("hello")
        assert result.content == "response"
        assert len(client.last_messages) == 1
        assert client.last_messages[0].role == "user"
        assert client.last_messages[0].content == "hello"

    def test_chat_with_prompt_with_system(self):
        client = ConcreteClient()
        client.chat_with_prompt("hello", system="Be helpful")
        assert len(client.last_messages) == 2
        assert client.last_messages[0].role == "system"
        assert client.last_messages[0].content == "Be helpful"
        assert client.last_messages[1].role == "user"


class TestClientRegistry:
    def test_imports(self):
        from ml_benchmark.clients import BaseClient, ChatResponse, Message

        assert BaseClient is not None
        assert Message is not None
        assert ChatResponse is not None

    def test_custom_clients_is_dict(self):
        from ml_benchmark.clients import CUSTOM_CLIENTS

        assert isinstance(CUSTOM_CLIENTS, dict)
