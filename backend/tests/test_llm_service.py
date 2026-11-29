"""Phase 6 tests: Gemini LLM wrapper (fake client — no network, no API key)."""

import os
from types import SimpleNamespace

import pytest
from google.genai import errors
from pydantic import BaseModel

from app.core.exceptions import LLMServiceError
from app.services.llm_service import GeminiLLM


class Out(BaseModel):
    status: str
    answer: str


class FakeModels:
    """Plays back a scripted sequence of responses/exceptions and records calls."""

    def __init__(self, script):
        self.script = list(script)
        self.calls: list[str] = []
        self.configs = []

    def generate_content(self, *, model, contents, config):
        self.calls.append(model)
        self.configs.append(config)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def make_llm(script, models=("primary", "fallback"), **kwargs):
    fake = FakeModels(script)
    llm = GeminiLLM(
        api_key="unused", model=models[0], fallback_models=list(models[1:]),
        client=SimpleNamespace(models=fake), **kwargs,
    )
    return llm, fake


def ok(parsed=None, text=""):
    return SimpleNamespace(parsed=parsed, text=text)


def api_error(code, status):
    cls = errors.ServerError if code >= 500 else errors.ClientError
    return cls(code, {"error": {"code": code, "message": "x", "status": status}})


def test_returns_parsed_schema_instance_and_model_used():
    llm, fake = make_llm([ok(Out(status="answered", answer="A [S1]"))])
    result = llm.generate_json(system="sys", prompt="p", schema=Out)
    assert result.parsed == Out(status="answered", answer="A [S1]")
    assert result.model == "primary" and fake.calls == ["primary"]


def test_request_uses_json_schema_and_temperature():
    llm, fake = make_llm([ok(Out(status="a", answer="b"))], temperature=0.0, thinking_level="low")
    llm.generate_json(system="be grounded", prompt="p", schema=Out)
    config = fake.configs[0]
    assert config.response_mime_type == "application/json"
    assert config.response_schema is Out
    assert config.temperature == 0.0
    assert config.system_instruction == "be grounded"
    assert config.thinking_config.thinking_level.value.lower() == "low"
    assert config.automatic_function_calling.disable is True


def test_falls_back_to_raw_text_when_parsed_is_missing():
    llm, _ = make_llm([ok(parsed=None, text='{"status": "not_found", "answer": ""}')])
    assert llm.generate_json(system="s", prompt="p", schema=Out).parsed.status == "not_found"


@pytest.mark.parametrize("code,status", [(503, "UNAVAILABLE"), (429, "RESOURCE_EXHAUSTED"), (404, "NOT_FOUND")])
def test_overloaded_or_unavailable_model_falls_back_to_next(code, status):
    llm, fake = make_llm([api_error(code, status), ok(Out(status="answered", answer="x"))])
    result = llm.generate_json(system="s", prompt="p", schema=Out)
    assert fake.calls == ["primary", "fallback"] and result.model == "fallback"


def test_invalid_json_from_one_model_tries_the_next():
    llm, fake = make_llm([ok(parsed=None, text="not json"), ok(Out(status="answered", answer="x"))])
    assert llm.generate_json(system="s", prompt="p", schema=Out).model == "fallback"


@pytest.mark.parametrize("code,status", [(400, "INVALID_ARGUMENT"), (401, "UNAUTHENTICATED"), (403, "PERMISSION_DENIED")])
def test_auth_or_request_errors_fail_immediately_without_fallback(code, status):
    llm, fake = make_llm([api_error(code, status)])
    with pytest.raises(LLMServiceError, match=str(code)):
        llm.generate_json(system="s", prompt="p", schema=Out)
    assert fake.calls == ["primary"]


def test_all_models_failing_raises_llm_service_error():
    llm, _ = make_llm([api_error(503, "UNAVAILABLE"), api_error(503, "UNAVAILABLE")])
    with pytest.raises(LLMServiceError, match="All LLM models failed"):
        llm.generate_json(system="s", prompt="p", schema=Out)


def test_missing_api_key_raises_clear_error():
    with pytest.raises(LLMServiceError, match="GEMINI_API_KEY"):
        GeminiLLM(api_key="  ", model="m").generate_json(system="s", prompt="p", schema=Out)


def test_duplicate_fallback_model_is_not_tried_twice():
    llm, _ = make_llm([], models=("same", "same", "other"))
    assert llm.models == ["same", "other"]


# --- live smoke test: opt-in only (RUN_LLM_TESTS=1), never runs in CI -----------------


@pytest.mark.skipif(os.getenv("RUN_LLM_TESTS") != "1", reason="set RUN_LLM_TESTS=1 to call the real Gemini API")
def test_live_gemini_returns_structured_answer():
    from app.core.config import get_settings
    from app.schemas.chat import AnswerDraft

    s = get_settings()
    llm = GeminiLLM(s.gemini_api_key, s.llm_model, s.llm_fallback_model_list, thinking_level=s.llm_thinking_level)
    result = llm.generate_json(
        system="Answer only from the passage and cite it as [S1].",
        prompt='<passage id="S1">Radiography detects porosity in welds.</passage>\nQUESTION: What does radiography detect in welds?',
        schema=AnswerDraft,
    )
    assert result.parsed.status == "answered" and "S1" in result.parsed.answer
