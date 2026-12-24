from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar, runtime_checkable

import httpx
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class LLMError(RuntimeError):
    """Typed error raised on LLM transport failure, HTTP error, or invalid JSON output."""


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Normalized metadata and raw text returned by an LLM JSON generation call."""

    text: str
    input_tokens: int
    output_tokens: int
    model: str


@runtime_checkable
class LLMClient(Protocol):
    """Contract for pluggable structured-JSON LLM providers."""

    def generate_json(self, system: str, user: str, schema: type[T]) -> tuple[T, LLMResponse]:
        """Generate and validate a JSON payload conforming to `schema`."""
        ...


def _augment_system_with_schema(system: str, schema: type[BaseModel]) -> str:
    schema_json = json.dumps(schema.model_json_schema(), sort_keys=True)
    return (
        f"{system}\n\n"
        "Respond strictly with a single valid JSON object conforming to this JSON Schema "
        "(no markdown fences or commentary):\n"
        f"{schema_json}"
    )


def _parse_structured_output[T: BaseModel](raw_text: str, schema: type[T], provider: str) -> T:
    cleaned = raw_text.strip()
    if not cleaned:
        raise LLMError(f"{provider} returned an empty JSON response")
    try:
        return schema.model_validate_json(cleaned)
    except (ValidationError, ValueError) as exc:
        raise LLMError(
            f"{provider} returned invalid JSON for schema {schema.__name__} ({type(exc).__name__})"
        ) from None


def _post_json_with_retries(
    url: str,
    *,
    headers: dict[str, str],
    json_body: dict[str, Any],
    provider: str,
    timeout: float,
    max_retries: int,
    backoff_base: float,
    client: httpx.Client | None,
    sleep_fn: Callable[[float], None],
) -> dict[str, Any]:
    if max_retries < 0:
        raise ValueError("max_retries must be non-negative")

    owns_client = client is None
    http_client = httpx.Client(timeout=timeout) if owns_client else client
    try:
        for attempt in range(max_retries + 1):
            try:
                response = http_client.post(
                    url,
                    headers=headers,
                    json=json_body,
                    timeout=timeout,
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt < max_retries:
                    sleep_fn(backoff_base * (2**attempt))
                    continue
                raise LLMError(
                    f"{provider} request failed after {attempt + 1} attempt(s) "
                    f"({type(exc).__name__})"
                ) from None

            if response.status_code in _RETRYABLE_STATUS_CODES:
                if attempt < max_retries:
                    sleep_fn(backoff_base * (2**attempt))
                    continue
                raise LLMError(
                    f"{provider} returned HTTP {response.status_code} "
                    f"after {attempt + 1} attempt(s)"
                )

            if not (200 <= response.status_code < 300):
                raise LLMError(f"{provider} returned HTTP {response.status_code}")

            try:
                payload = response.json()
            except ValueError as exc:
                raise LLMError(
                    f"{provider} returned non-JSON HTTP response ({type(exc).__name__})"
                ) from None

            if not isinstance(payload, dict):
                raise LLMError(f"{provider} returned unexpected top-level JSON payload type")
            return payload
    finally:
        if owns_client:
            http_client.close()

    raise LLMError(f"{provider} request failed unexpectedly")  # pragma: no cover


def _safe_int(value: Any) -> int:
    try:
        return int(value) if value is not None else 0
    except (TypeError, ValueError):
        return 0


class GeminiLLMClient:
    """Google Gemini REST client using `x-goog-api-key` header and JSON output mode."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        *,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout: float = 30.0,
        max_retries: int = 2,
        backoff_base: float = 0.2,
        client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key or not api_key.strip():
            raise LLMError("Gemini API key must be non-empty")
        self._api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self._client = client
        self._sleep_fn = sleep_fn

    def __repr__(self) -> str:
        return f"GeminiLLMClient(model={self.model!r}, base_url={self.base_url!r})"

    def generate_json(self, system: str, user: str, schema: type[T]) -> tuple[T, LLMResponse]:
        url = f"{self.base_url}/models/{self.model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        augmented_system = _augment_system_with_schema(system, schema)
        body: dict[str, Any] = {
            "system_instruction": {"parts": [{"text": augmented_system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"responseMimeType": "application/json"},
        }
        data = _post_json_with_retries(
            url,
            headers=headers,
            json_body=body,
            provider="gemini",
            timeout=self.timeout,
            max_retries=self.max_retries,
            backoff_base=self.backoff_base,
            client=self._client,
            sleep_fn=self._sleep_fn,
        )

        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise LLMError("gemini returned no candidates")
        content = candidates[0].get("content") if isinstance(candidates[0], dict) else None
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(parts, list) or not parts:
            raise LLMError("gemini candidate contained no content parts")
        raw_text = "".join(
            part["text"]
            for part in parts
            if isinstance(part, dict)
            and not part.get("thought")
            and isinstance(part.get("text"), str)
        )
        parsed = _parse_structured_output(raw_text, schema, "gemini")
        usage = data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else {}
        return parsed, LLMResponse(
            text=raw_text,
            input_tokens=_safe_int(usage.get("promptTokenCount")),
            output_tokens=_safe_int(usage.get("candidatesTokenCount")),
            model=self.model,
        )


class OpenAILLMClient:
    """OpenAI Chat Completions REST client using JSON object response format."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        *,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 30.0,
        max_retries: int = 2,
        backoff_base: float = 0.2,
        client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key or not api_key.strip():
            raise LLMError("OpenAI API key must be non-empty")
        self._api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self._client = client
        self._sleep_fn = sleep_fn

    def __repr__(self) -> str:
        return f"OpenAILLMClient(model={self.model!r}, base_url={self.base_url!r})"

    def generate_json(self, system: str, user: str, schema: type[T]) -> tuple[T, LLMResponse]:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": _augment_system_with_schema(system, schema)},
                {"role": "user", "content": user},
            ],
            "response_format": {"type": "json_object"},
        }
        data = _post_json_with_retries(
            url,
            headers=headers,
            json_body=body,
            provider="openai",
            timeout=self.timeout,
            max_retries=self.max_retries,
            backoff_base=self.backoff_base,
            client=self._client,
            sleep_fn=self._sleep_fn,
        )

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMError("openai returned no choices")
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        raw_text = message.get("content") if isinstance(message, dict) else None
        if not isinstance(raw_text, str):
            raise LLMError("openai choice message contained no text content")
        parsed = _parse_structured_output(raw_text, schema, "openai")
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        model_name = data.get("model") if isinstance(data.get("model"), str) else self.model
        return parsed, LLMResponse(
            text=raw_text,
            input_tokens=_safe_int(usage.get("prompt_tokens")),
            output_tokens=_safe_int(usage.get("completion_tokens")),
            model=model_name,
        )


class OllamaLLMClient:
    """Local Ollama `/api/chat` client using structured JSON schema format."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.1",
        *,
        timeout: float = 60.0,
        max_retries: int = 2,
        backoff_base: float = 0.2,
        client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self._client = client
        self._sleep_fn = sleep_fn

    def __repr__(self) -> str:
        return f"OllamaLLMClient(model={self.model!r}, base_url={self.base_url!r})"

    def generate_json(self, system: str, user: str, schema: type[T]) -> tuple[T, LLMResponse]:
        url = f"{self.base_url}/api/chat"
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": _augment_system_with_schema(system, schema)},
                {"role": "user", "content": user},
            ],
            "format": schema.model_json_schema(),
            "stream": False,
        }
        data = _post_json_with_retries(
            url,
            headers={"Content-Type": "application/json"},
            json_body=body,
            provider="ollama",
            timeout=self.timeout,
            max_retries=self.max_retries,
            backoff_base=self.backoff_base,
            client=self._client,
            sleep_fn=self._sleep_fn,
        )

        message = data.get("message")
        raw_text = message.get("content") if isinstance(message, dict) else None
        if not isinstance(raw_text, str):
            raise LLMError("ollama response contained no message content")
        parsed = _parse_structured_output(raw_text, schema, "ollama")
        model_name = data.get("model") if isinstance(data.get("model"), str) else self.model
        return parsed, LLMResponse(
            text=raw_text,
            input_tokens=_safe_int(data.get("prompt_eval_count")),
            output_tokens=_safe_int(data.get("eval_count")),
            model=model_name,
        )


FakeResponseItem = BaseModel | str | tuple[BaseModel | str, LLMResponse] | BaseException


class FakeLLMClient:
    """Deterministic scripted LLMClient for unit tests and offline evaluation."""

    def __init__(
        self,
        responses: Sequence[FakeResponseItem] | None = None,
        *,
        handler: Callable[[str, str, type[BaseModel]], FakeResponseItem] | None = None,
        model: str = "fake-llm",
    ) -> None:
        self._responses: list[FakeResponseItem] = list(responses or [])
        self._handler = handler
        self.model = model
        self.calls: list[tuple[str, str, type[BaseModel]]] = []

    def generate_json(self, system: str, user: str, schema: type[T]) -> tuple[T, LLMResponse]:
        self.calls.append((system, user, schema))
        if self._handler is not None:
            item = self._handler(system, user, schema)
        elif self._responses:
            item = self._responses.pop(0)
        else:
            raise LLMError("FakeLLMClient has no remaining scripted responses")

        if isinstance(item, BaseException):
            raise item

        response_meta: LLMResponse | None = None
        raw_payload: BaseModel | str
        if isinstance(item, tuple):
            raw_payload, response_meta = item
        else:
            raw_payload = item

        if isinstance(raw_payload, str):
            parsed = _parse_structured_output(raw_payload, schema, "fake")
            text = raw_payload
        else:
            if isinstance(raw_payload, schema):
                parsed = raw_payload
            else:
                try:
                    parsed = schema.model_validate(raw_payload.model_dump())
                except ValidationError as exc:
                    raise LLMError(
                        f"fake model mismatch for schema {schema.__name__} ({type(exc).__name__})"
                    ) from None
            text = parsed.model_dump_json()

        meta = response_meta or LLMResponse(
            text=text,
            input_tokens=0,
            output_tokens=0,
            model=self.model,
        )
        return parsed, meta
