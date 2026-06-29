import os
import unittest
from unittest.mock import patch

from echochat.generation.providers import (
    DEFAULT_UPSTAGE_MODEL,
    UPSTAGE_BASE_URL,
    ModelUnavailable,
    OllamaProvider,
    UpstageProvider,
    build_llm_provider,
)


class FakeMessage:
    content = " upstage reply "


class FakeChoice:
    message = FakeMessage()


class FakeResponse:
    choices = [FakeChoice()]


class FakeCompletions:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return FakeResponse()


class FakeChat:
    def __init__(self):
        self.completions = FakeCompletions()


class FakeOpenAIClient:
    def __init__(self):
        self.chat = FakeChat()


class ProviderTests(unittest.TestCase):
    def test_provider_factory_defaults_to_ollama(self):
        with patch("echochat.generation.providers.load_provider_env"), patch.dict(os.environ, {}, clear=True):
            provider = build_llm_provider()

        self.assertIsInstance(provider, OllamaProvider)

    def test_provider_factory_selects_upstage_from_env(self):
        with patch("echochat.generation.providers.load_provider_env"), patch.dict(os.environ, {"LLM_PROVIDER": "upstage", "UPSTAGE_API_KEY": "test-key"}, clear=True):
            provider = build_llm_provider()

        self.assertIsInstance(provider, UpstageProvider)
        self.assertEqual(provider.base_url, UPSTAGE_BASE_URL)

    def test_upstage_provider_requires_api_key_without_leaking_secret(self):
        provider = UpstageProvider(api_key="", model="solar-mini")

        with self.assertRaises(ModelUnavailable) as raised:
            provider.generate("solar-mini", "prompt")

        self.assertIn("UPSTAGE_API_KEY is not set", str(raised.exception))
        self.assertNotIn("test-key", str(raised.exception))

    def test_upstage_provider_uses_chat_completion_client(self):
        client = FakeOpenAIClient()
        provider = UpstageProvider(api_key="test-key", model="solar-mini", client=client)

        reply = provider.generate("solar-mini", "prompt")

        self.assertEqual(reply, "upstage reply")
        call = client.chat.completions.calls[0]
        self.assertEqual(call["model"], "solar-mini")
        self.assertEqual(call["messages"], [{"role": "user", "content": "prompt"}])
        self.assertEqual(call["temperature"], 0)

    def test_upstage_provider_default_model_is_solar_pro3(self):
        with patch("echochat.generation.providers.load_provider_env"), patch.dict(os.environ, {}, clear=True):
            provider = UpstageProvider(api_key="test-key")

        self.assertEqual(provider.default_models, [DEFAULT_UPSTAGE_MODEL])

    def test_upstage_error_message_redacts_api_key(self):
        class FailingCompletions:
            def create(self, **kwargs):
                raise RuntimeError("bad key test-key failed")

        client = FakeOpenAIClient()
        client.chat.completions = FailingCompletions()
        provider = UpstageProvider(api_key="test-key", model="solar-mini", client=client)

        with self.assertRaises(ModelUnavailable) as raised:
            provider.generate("solar-mini", "prompt")

        self.assertIn("[redacted]", str(raised.exception))
        self.assertNotIn("test-key", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
