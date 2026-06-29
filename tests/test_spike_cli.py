import unittest
from pathlib import Path

from scripts.spike import SpikeConfig, SpikeError, run_spike


class FakeModelClient:
    def generate(self, model, prompt):
        return f"{model}: ok"


class SpikeCliTests(unittest.TestCase):
    def test_missing_file_stops_with_clear_error(self):
        config = SpikeConfig(file=Path("missing.txt"), me="Me", target="Friend")

        with self.assertRaisesRegex(SpikeError, "Missing file"):
            run_spike(config, model_client=FakeModelClient())

    def test_missing_speaker_lists_available_speakers(self):
        config = SpikeConfig(
            file=Path("tests/fixtures/kakao_sample_ko.txt"),
            me="Me",
            target="Ghost",
        )

        with self.assertRaisesRegex(SpikeError, "Available speakers"):
            run_spike(config, model_client=FakeModelClient())

    def test_default_ignored_bot_speaker_keeps_one_to_one_spike_usable(self):
        output = Path("reports/test-bot-filter.html")
        config = SpikeConfig(
            file=Path("tests/fixtures/kakao_sample_ko_with_bot.txt"),
            me="Me",
            target="Friend",
            sample_size=1,
            output=output,
            models=["fake-model"],
        )

        result = run_spike(config, model_client=FakeModelClient())

        self.assertEqual({message.speaker for message in result.messages_for_turns}, {"Me", "Friend"})
        self.assertEqual(len(result.replay.rows), 1)

    def test_too_few_pairs_writes_style_only_report(self):
        output = Path("reports/test-style-only.html")
        config = SpikeConfig(
            file=Path("tests/fixtures/kakao_sample_ko.txt"),
            me="Me",
            target="Friend",
            sample_size=99,
            output=output,
            models=["fake-model"],
        )

        result = run_spike(config, model_client=FakeModelClient())

        self.assertTrue(output.exists())
        self.assertEqual(result.replay.rows, [])
        self.assertIn("Too few turn pairs", output.read_text(encoding="utf-8"))

    def test_output_path_creation_with_fake_model(self):
        output = Path("reports/test-run.html")
        config = SpikeConfig(
            file=Path("tests/fixtures/kakao_sample_ko.txt"),
            me="Me",
            target="Friend",
            sample_size=1,
            output=output,
            models=["fake-model"],
        )

        result = run_spike(config, model_client=FakeModelClient())

        self.assertTrue(output.exists())
        self.assertEqual(len(result.replay.rows), 1)
        self.assertIn("fake-model: ok", output.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
