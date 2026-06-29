from __future__ import annotations

from echochat.generation.providers import ModelUnavailable, OllamaProvider


class OllamaClient(OllamaProvider):
    """Backward-compatible name for the default Ollama provider."""
