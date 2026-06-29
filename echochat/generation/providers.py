from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Protocol


UPSTAGE_BASE_URL = "https://api.upstage.ai/v1"
DEFAULT_UPSTAGE_MODEL = "solar-pro3"


@dataclass
class ModelUnavailable(Exception):
    model: str
    message: str
    pull_command: str | None = None

    def __str__(self) -> str:
        if self.pull_command:
            return f"{self.message}. Try: {self.pull_command}"
        return self.message


class LLMProvider(Protocol):
    name: str
    default_models: list[str]

    def generate(self, model: str, prompt: str) -> str:
        ...


class OllamaProvider:
    name = "ollama"
    default_models = ["qwen3.5:9b", "gemma4:e4b"]

    def generate(self, model: str, prompt: str) -> str:
        try:
            import ollama
        except ModuleNotFoundError as exc:
            raise ModelUnavailable(model=model, message="ollama Python package is not installed") from exc

        try:
            response = ollama.generate(
                model=model,
                prompt=prompt,
                think=False,
                options={"num_predict": 80, "temperature": 0, "seed": 7},
            )
        except Exception as exc:
            message = _safe_error_message(exc)
            pull_command = f"ollama pull {model}" if "not found" in message.lower() or "pull" in message.lower() else None
            raise ModelUnavailable(model=model, message=message, pull_command=pull_command) from exc

        if isinstance(response, dict):
            return str(response.get("response", "")).strip()
        if hasattr(response, "response"):
            return str(response.response).strip()
        return str(response).strip()


class UpstageProvider:
    name = "upstage"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str = UPSTAGE_BASE_URL,
        timeout: float = 30.0,
        client=None,
    ):
        load_provider_env()
        self.api_key = api_key if api_key is not None else os.getenv("UPSTAGE_API_KEY")
        self.model = model or os.getenv("UPSTAGE_MODEL", DEFAULT_UPSTAGE_MODEL)
        self.base_url = base_url
        self.timeout = timeout
        self._client = client
        self.default_models = [self.model]

    def generate(self, model: str, prompt: str) -> str:
        selected_model = model or self.model
        if not self.api_key:
            raise ModelUnavailable(
                model=selected_model,
                message="UPSTAGE_API_KEY is not set; set it before using LLM_PROVIDER=upstage",
            )

        client = self._client or self._build_client()
        try:
            response = client.chat.completions.create(
                model=selected_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                timeout=self.timeout,
            )
        except TimeoutError as exc:
            raise ModelUnavailable(model=selected_model, message="Upstage API request timed out") from exc
        except Exception as exc:
            message = _safe_error_message(exc, secrets=[self.api_key])
            if _looks_like_timeout(message):
                message = "Upstage API request timed out"
            else:
                message = f"Upstage API request failed: {message}"
            raise ModelUnavailable(model=selected_model, message=message) from exc

        return _extract_chat_completion_text(response)

    def _build_client(self):
        try:
            from openai import OpenAI
        except ModuleNotFoundError as exc:
            raise ModelUnavailable(model=self.model, message="openai Python package is not installed") from exc

        return OpenAI(api_key=self.api_key, base_url=self.base_url)


def build_llm_provider(provider_name: str | None = None) -> LLMProvider:
    load_provider_env()
    selected = (provider_name or os.getenv("LLM_PROVIDER", "ollama")).strip().lower()
    if selected == "ollama":
        return OllamaProvider()
    if selected == "upstage":
        return UpstageProvider()
    raise ValueError(f"Unsupported LLM_PROVIDER: {selected}. Expected 'ollama' or 'upstage'.")


def load_provider_env(path: str | Path = ".env") -> None:
    try:
        from dotenv import load_dotenv
    except ModuleNotFoundError:
        _load_env_file_without_override(Path(path))
        return

    load_dotenv(path)


def _extract_chat_completion_text(response) -> str:
    choices = getattr(response, "choices", None)
    if not choices and isinstance(response, dict):
        choices = response.get("choices")
    if not choices:
        return ""

    first = choices[0]
    message = getattr(first, "message", None)
    if message is None and isinstance(first, dict):
        message = first.get("message")

    content = getattr(message, "content", None)
    if content is None and isinstance(message, dict):
        content = message.get("content")
    return str(content or "").strip()


def _safe_error_message(exc: Exception, secrets: list[str | None] | None = None) -> str:
    message = str(exc)
    for secret in secrets or []:
        if secret:
            message = message.replace(secret, "[redacted]")
    return message


def _looks_like_timeout(message: str) -> bool:
    lowered = message.lower()
    return "timeout" in lowered or "timed out" in lowered


def _load_env_file_without_override(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key or key in os.environ:
            continue
        value = value.strip().strip('"').strip("'")
        os.environ[key] = value
