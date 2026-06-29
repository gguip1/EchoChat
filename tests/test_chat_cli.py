import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from scripts.chat import ChatConfig, ChatError, main, run_chat


class FakeProvider:
    name = "fake"
    default_models = ["fake-model"]

    def __init__(self):
        self.prompts = []

    def generate(self, model, prompt):
        self.prompts.append((model, prompt))
        return "fake reply"


class RetryProvider:
    name = "fake"
    default_models = ["fake-model"]

    def __init__(self):
        self.prompts = []
        self.outputs = ["same reply", "same reply", "new reply"]

    def generate(self, model, prompt):
        self.prompts.append((model, prompt))
        return self.outputs.pop(0)


class ChatCliTests(unittest.TestCase):
    def test_missing_file_stops_with_clear_error(self):
        config = ChatConfig(file=Path("missing.txt"), me="Me", target="Friend")

        with self.assertRaisesRegex(ChatError, "Missing file"):
            run_chat(config)

    def test_help_exits_successfully(self):
        with redirect_stdout(StringIO()), self.assertRaises(SystemExit) as raised:
            main(["--help"])

        self.assertEqual(raised.exception.code, 0)

    def test_runs_one_chat_turn_with_fake_provider(self):
        provider = FakeProvider()
        config = ChatConfig(
            file=Path("tests/fixtures/kakao_sample_ko.txt"),
            me="Me",
            target="Friend",
            debug=True,
        )

        with (
            redirect_stdout(StringIO()),
            patch("scripts.chat.build_llm_provider", return_value=provider),
            patch("builtins.input", side_effect=["hello", ""]),
        ):
            run_chat(config)

        self.assertEqual(provider.prompts[0][0], "fake-model")
        self.assertIn("Current user input:\nhello", provider.prompts[0][1])

    def test_retries_once_when_reply_repeats_recent_output(self):
        provider = RetryProvider()
        config = ChatConfig(
            file=Path("tests/fixtures/kakao_sample_ko.txt"),
            me="Me",
            target="Friend",
        )

        with (
            redirect_stdout(StringIO()),
            patch("scripts.chat.build_llm_provider", return_value=provider),
            patch("builtins.input", side_effect=["first", "again", ""]),
        ):
            run_chat(config)

        self.assertEqual(len(provider.prompts), 3)
        self.assertIn("Quality correction", provider.prompts[2][1])
        self.assertIn("repeated_recent_reply", provider.prompts[2][1])


if __name__ == "__main__":
    unittest.main()
