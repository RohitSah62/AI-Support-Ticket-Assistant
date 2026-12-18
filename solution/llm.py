"""Modular LLM client abstraction supporting Google Gemini, OpenAI-compatible APIs, and mock mode."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Protocol

import requests

from solution.config import Settings


@dataclass
class LLMResponse:
    data: dict[str, Any]
    input_tokens: int
    output_tokens: int
    cost_usd: float
    model: str


class LLMClient(Protocol):
    def generate_json(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        ...


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


class GeminiLLMClient:
    """Google Gemini client using the official google-genai SDK."""

    def __init__(self, settings: Settings) -> None:
        if not settings.gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set. "
                "Add it to .env or set LLM_PROVIDER=mock for offline testing."
            )
        from google import genai
        from google.genai import types

        self._client = genai.Client(api_key=settings.gemini_api_key)
        self._types = types
        self._model = settings.llm_model
        self._in_cost = settings.llm_input_cost_per_1m
        self._out_cost = settings.llm_output_cost_per_1m

    def generate_json(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        response = self._client.models.generate_content(
            model=self._model,
            contents=user_prompt,
            config=self._types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )
        raw_text = response.text or "{}"
        data = _extract_json(raw_text)

        usage = getattr(response, "usage_metadata", None)
        in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
        cost = round((in_tok / 1_000_000) * self._in_cost + (out_tok / 1_000_000) * self._out_cost, 6)
        return LLMResponse(
            data=data,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
            model=self._model,
        )


class OpenAICompatibleLLMClient:
    """OpenAI-compatible REST client (works with OpenAI, Groq, Ollama, etc.)."""

    def __init__(self, settings: Settings) -> None:
        if not settings.openai_api_key and "localhost" not in settings.openai_base_url:
            raise ValueError("OPENAI_API_KEY is required for openai_compatible provider.")
        self._api_key = settings.openai_api_key
        self._base_url = settings.openai_base_url.rstrip("/")
        self._model = settings.llm_model
        self._in_cost = settings.llm_input_cost_per_1m
        self._out_cost = settings.llm_output_cost_per_1m

    def generate_json(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        payload = {
            "model": self._model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        resp = requests.post(
            f"{self._base_url}/chat/completions",
            headers=headers,
            json=payload,
            timeout=30,
        )
        resp.raise_for_status()
        body = resp.json()
        content = body["choices"][0]["message"]["content"]
        data = _extract_json(content)
        usage = body.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens", 0) or 0)
        out_tok = int(usage.get("completion_tokens", 0) or 0)
        cost = round((in_tok / 1_000_000) * self._in_cost + (out_tok / 1_000_000) * self._out_cost, 6)
        return LLMResponse(
            data=data,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
            model=self._model,
        )


class MockLLMClient:
    """Deterministic offline client for unit tests without external API calls."""

    def generate_json(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        lower = user_prompt.lower()
        is_non_support = any(k in lower for k in ("train our team", "build us a new report", "new feature"))
        is_unclear = len(user_prompt.split("<UNTRUSTED_TICKET_TEXT>")[-1].split()) < 12
        is_tech = any(k in lower for k in ("deadlock", "hotfix", "database lock", "patch", "inv-val-900"))
        module = "finance" if "bill" in lower or "fin-" in lower else (
            "inventory" if "stock" in lower or "inv-" in lower else "other"
        )
        data = {
            "solvable_by_ai": {
                "value": not is_non_support,
                "confidence": 0.9,
                "reason": "Request is out of support scope." if is_non_support else "Standard ERP support issue.",
            },
            "clarity": {
                "is_clear": not is_unclear,
                "missing_information": ["exact error message", "steps to reproduce"] if is_unclear else [],
                "suggested_rewrite": "Please provide the exact error message and document number." if is_unclear else None,
            },
            "classification": {"module": module},
            "requires_technical_team": is_tech and not is_non_support,
            "solution": None if is_non_support else {
                "summary": "This issue has been escalated to the technical team." if is_tech else "Follow the standard functional resolution steps.",
                "steps": ["Wait for technical team confirmation."] if is_tech else ["Verify settings and retry."],
                "audience": "client" if is_tech else "functional",
            },
            "technical_solution": {
                "root_cause_hypothesis": "Database lock or known defect.",
                "fix_steps": ["Inspect blocking session and apply hotfix."],
                "affected_components": ["batch job"],
            } if (is_tech and not is_non_support) else None,
            "citations": [],
        }
        return LLMResponse(
            data=data,
            input_tokens=0,
            output_tokens=0,
            cost_usd=0.0,
            model="mock-deterministic",
        )


def create_llm_client(settings: Settings) -> LLMClient:
    if settings.llm_provider == "gemini":
        return GeminiLLMClient(settings)
    if settings.llm_provider == "openai_compatible":
        return OpenAICompatibleLLMClient(settings)
    if settings.llm_provider == "mock":
        return MockLLMClient()
    raise ValueError(f"Unsupported LLM_PROVIDER: {settings.llm_provider}")
