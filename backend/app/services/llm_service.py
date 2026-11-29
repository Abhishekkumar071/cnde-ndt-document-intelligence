"""LLM access through the official Google Gen AI SDK (``google-genai``).

The rest of the app depends only on ``LLMService.generate_json``: give it a system instruction,
a prompt and a Pydantic schema, get back a validated instance of that schema. Gemini enforces
the schema at decoding time (``response_schema``), so the output is machine-readable JSON
rather than free text that has to be parsed with regexes.

Reliability
-----------
- Transient errors (429 rate limit, 5xx overload) are retried by the SDK with exponential
  backoff (``HttpRetryOptions``).
- If the primary model is still overloaded, or is unavailable (404), the next model in
  ``LLM_FALLBACK_MODELS`` is tried.
- Authentication/request errors (400/401/403) fail immediately: retrying cannot fix them.
- Every failure is raised as ``LLMServiceError`` (HTTP 502) with a message that never
  contains the API key.
"""

import logging
import time
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

from google import genai
from google.genai import errors, types
from pydantic import BaseModel, ValidationError

from app.core.exceptions import LLMServiceError

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

RETRYABLE_STATUS = (429, 500, 502, 503, 504)
FALLBACK_STATUS = (404, *RETRYABLE_STATUS)


@dataclass
class LLMResult(Generic[T]):
    parsed: T
    model: str
    latency_ms: float


class LLMService(Protocol):
    def generate_json(self, *, system: str, prompt: str, schema: type[T]) -> LLMResult[T]: ...


class GeminiLLM:
    def __init__(
        self,
        api_key: str,
        model: str,
        fallback_models: list[str] | None = None,
        temperature: float = 0.0,
        thinking_level: str = "",
        timeout_s: float = 60.0,
        max_retries: int = 3,
        client: genai.Client | None = None,
    ):
        self.models = [model, *[m for m in (fallback_models or []) if m != model]]
        self.temperature = temperature
        self.thinking_level = thinking_level
        self._client = client
        if self._client is None and api_key.strip():
            self._client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(
                    timeout=int(timeout_s * 1000),  # milliseconds
                    retry_options=types.HttpRetryOptions(
                        attempts=max_retries, http_status_codes=list(RETRYABLE_STATUS)
                    ),
                ),
            )

    def _config(self, system: str, schema: type[BaseModel]) -> types.GenerateContentConfig:
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=self.temperature,
            response_mime_type="application/json",
            response_schema=schema,
            # No tools are used; disabling automatic function calling avoids extra SDK work.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        if self.thinking_level:
            config.thinking_config = types.ThinkingConfig(thinking_level=self.thinking_level)
        return config

    def generate_json(self, *, system: str, prompt: str, schema: type[T]) -> LLMResult[T]:
        if self._client is None:
            raise LLMServiceError("LLM is not configured: set GEMINI_API_KEY in backend/.env")

        last_error = "no model attempted"
        for model in self.models:
            started = time.perf_counter()
            try:
                response = self._client.models.generate_content(
                    model=model, contents=prompt, config=self._config(system, schema)
                )
            except errors.APIError as exc:
                last_error = f"{model}: HTTP {exc.code} {exc.status or ''}".strip()
                if exc.code in FALLBACK_STATUS:
                    logger.warning("LLM %s failed (%s); trying next model", model, last_error)
                    continue
                raise LLMServiceError(f"LLM request rejected ({last_error})") from exc
            except Exception as exc:  # network errors, timeouts
                last_error = f"{model}: {type(exc).__name__}"
                logger.warning("LLM %s failed (%s); trying next model", model, last_error)
                continue

            latency_ms = (time.perf_counter() - started) * 1000
            parsed = self._parse(response, schema)
            if parsed is None:
                last_error = f"{model}: response did not match the expected JSON schema"
                logger.warning("LLM %s returned invalid structured output", model)
                continue
            logger.info("LLM %s answered in %.0f ms", model, latency_ms)
            return LLMResult(parsed=parsed, model=model, latency_ms=round(latency_ms, 1))

        raise LLMServiceError(f"All LLM models failed (last error: {last_error})")

    @staticmethod
    def _parse(response, schema: type[T]) -> T | None:
        if isinstance(response.parsed, schema):
            return response.parsed
        try:  # fall back to validating the raw JSON text ourselves
            return schema.model_validate_json(response.text or "")
        except (ValidationError, ValueError):
            return None


def _check_models() -> None:
    """Ping the configured model chain once each and report latency (run before a demo):
    python -m app.services.llm_service"""

    class Ping(BaseModel):
        ok: bool

    from app.core.config import get_settings

    s = get_settings()
    for model in [s.llm_model, *s.llm_fallback_model_list]:
        llm = GeminiLLM(s.gemini_api_key, model, [], thinking_level=s.llm_thinking_level,
                        timeout_s=s.llm_timeout_s, max_retries=1)
        started = time.perf_counter()
        try:
            llm.generate_json(system="Reply with ok=true.", prompt="ping", schema=Ping)
            status = "OK"
        except LLMServiceError as exc:
            status = f"FAILED - {exc.message}"
        print(f"{model:28s} {time.perf_counter() - started:5.1f}s  {status}")


if __name__ == "__main__":
    _check_models()
