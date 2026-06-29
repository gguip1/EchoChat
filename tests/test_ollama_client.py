import sys
import types
import unittest

from echochat.generation.ollama_client import OllamaClient


class ResponseObject:
    response = "짧은 답변"


class OllamaClientTests(unittest.TestCase):
    def test_extracts_response_from_ollama_object_result(self):
        calls = []

        def generate(**kwargs):
            calls.append(kwargs)
            return ResponseObject()

        fake_ollama = types.SimpleNamespace(generate=generate)
        original = sys.modules.get("ollama")
        sys.modules["ollama"] = fake_ollama
        try:
            self.assertEqual(OllamaClient().generate("fake-model", "prompt"), "짧은 답변")
            self.assertIs(calls[0]["think"], False)
            self.assertEqual(calls[0]["options"]["temperature"], 0)
            self.assertEqual(calls[0]["options"]["seed"], 7)
        finally:
            if original is None:
                sys.modules.pop("ollama", None)
            else:
                sys.modules["ollama"] = original


if __name__ == "__main__":
    unittest.main()
