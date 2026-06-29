import unittest

from echochat.evaluation.replay import ModelUnavailable, _generate_with_one_retry, run_replay
from echochat.evaluation.report_html import render_html_report
from echochat.features.style_profile import RawFeatureTable, StyleProfile
from echochat.turns import TurnPair


class FakeModelClient:
    def generate(self, model, prompt):
        if model == "missing-model":
            raise ModelUnavailable(model=model, message="model is not installed", pull_command=f"ollama pull {model}")
        return f"{model}: 가능"


class RecordingModelClient:
    def __init__(self):
        self.prompts = []

    def generate(self, model, prompt):
        self.prompts.append(prompt)
        return f"가능-{len(self.prompts)}"


class RetryRecordingModelClient:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.prompts = []

    def generate(self, model, prompt):
        self.prompts.append(prompt)
        return self.outputs.pop(0)


class ReplayReportTests(unittest.TestCase):
    def test_replay_records_model_outputs_unavailable_models_and_html_report(self):
        pairs = [
            TurnPair("오늘 가능?", "ㅇㅇ", "2024-12-20 10:00", "2024-12-20 10:01"),
            TurnPair("내일 점심?", "국밥 ㄱ", "2024-12-20 11:00", "2024-12-20 11:01"),
        ]
        profile = StyleProfile(
            target="Friend",
            raw=RawFeatureTable(total_target_turns=2, median_chars=4, short_reply_ratio=1.0),
            brief="The speaker usually replies briefly.",
        )

        replay = run_replay(
            pairs=pairs,
            profile=profile,
            model_names=["fake-model", "missing-model"],
            model_client=FakeModelClient(),
            sample_size=1,
            example_limit=5,
        )
        html = render_html_report(profile=profile, replay=replay, note=None)

        self.assertEqual(len(replay.rows), 1)
        self.assertEqual(replay.rows[0].model_replies["fake-model"].text, "fake-model: 가능")
        self.assertFalse(replay.rows[0].model_replies["missing-model"].available)
        self.assertIn("ollama pull missing-model", html)
        self.assertIn("Style Profile", html)
        self.assertIn("Replay Comparison", html)
        self.assertIn("오늘 가능?", html)

    def test_replay_prompt_includes_recent_generated_replies_after_first_row(self):
        pairs = [
            TurnPair("오늘 가능?", "ㅇㅇ", "2024-12-20 10:00", "2024-12-20 10:01"),
            TurnPair("내일 점심?", "국밥 ㄱ", "2024-12-20 11:00", "2024-12-20 11:01"),
        ]
        profile = StyleProfile(
            target="Friend",
            raw=RawFeatureTable(total_target_turns=2, median_chars=4, short_reply_ratio=1.0),
            brief="The speaker usually replies briefly.",
        )
        client = RecordingModelClient()

        run_replay(
            pairs=pairs,
            profile=profile,
            model_names=["fake-model"],
            model_client=client,
            sample_size=2,
            example_limit=5,
        )

        self.assertIn("가능-1", client.prompts[1])

    def test_retry_prompt_names_repeated_marker_category(self):
        profile = StyleProfile(
            target="Friend",
            raw=RawFeatureTable(total_target_turns=20, median_chars=6, short_reply_ratio=0.8),
            brief="The speaker usually replies briefly.",
        )
        client = RetryRecordingModelClient(outputs=["ㅇㅋ", "봤어"])

        reply = _generate_with_one_retry(
            model="fake-model",
            prompt="Base prompt",
            model_client=client,
            holdout=TurnPair("노상관", "ㅇㅋ", "2024-12-20 10:00", "2024-12-20 10:01"),
            retrieval_examples=[],
            recent_replies=["ㅇㅋ"],
            profile=profile,
        )

        self.assertEqual(reply.text, "봤어")
        self.assertEqual(len(client.prompts), 2)
        self.assertIn("repeated_marker:agreement", client.prompts[1])
        self.assertIn("Avoid repeating marker categories: agreement", client.prompts[1])


if __name__ == "__main__":
    unittest.main()
