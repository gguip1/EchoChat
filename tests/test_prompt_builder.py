import unittest

from echochat.features.style_profile import RawFeatureTable, StyleProfile
from echochat.generation.prompt_builder import build_prompt_pack
from echochat.retrieval.base import RetrievedExample, RetrievalResult
from echochat.turns import TurnPair


class PromptBuilderTests(unittest.TestCase):
    def test_labels_retrieved_examples_as_evidence_not_templates(self):
        profile = StyleProfile(
            target="Friend",
            raw=RawFeatureTable(total_target_turns=4, median_chars=8, short_reply_ratio=0.7),
            brief="The speaker usually replies briefly.",
        )
        retrieval = RetrievalResult(
            confidence="high",
            examples=[
                RetrievedExample(
                    pair=TurnPair("오늘 가능?", "ㅇㅇ ㅋㅋ", "2024-12-20 10:00", "2024-12-20 10:01"),
                    score=0.9,
                )
            ],
        )

        pack = build_prompt_pack(
            user_input="오늘 가능?",
            profile=profile,
            retrieval=retrieval,
            recent_replies=["ㄱㄱ"],
            response_strategy="short acknowledgement",
        )

        self.assertIn("Evidence examples", pack.prompt)
        self.assertIn("These examples are evidence, not templates", pack.prompt)
        self.assertIn("Do not copy evidence examples", pack.prompt)
        self.assertIn("Do not mechanically repeat surface markers", pack.prompt)
        self.assertNotIn("Use ㅋㅋ often", pack.prompt)
        self.assertLess(len(pack.prompt), 12000)

    def test_payment_status_update_gets_ack_strategy_without_hallucination_prompt(self):
        profile = StyleProfile(
            target="Friend",
            raw=RawFeatureTable(total_target_turns=10, median_chars=6, short_reply_ratio=0.8),
            brief="The speaker usually replies briefly.",
        )
        retrieval = RetrievalResult(confidence="low", examples=[])

        pack = build_prompt_pack(
            user_input="은행 점검 이슈\n12 12 에 보냄",
            profile=profile,
            retrieval=retrieval,
            recent_replies=[],
        )

        self.assertEqual(pack.input_type, "payment/status update")
        self.assertEqual(pack.response_strategy, "brief status acknowledgement")
        self.assertIn("Do not infer extra plans or dates", pack.prompt)
        self.assertIn("Do not turn status updates into questions", pack.prompt)

    def test_completed_status_update_does_not_invite_role_reversal(self):
        profile = StyleProfile(
            target="Friend",
            raw=RawFeatureTable(total_target_turns=10, median_chars=6, short_reply_ratio=0.8),
            brief="The speaker usually replies briefly.",
        )
        retrieval = RetrievalResult(confidence="medium", examples=[])

        pack = build_prompt_pack(
            user_input="저기 마크방에올림",
            profile=profile,
            retrieval=retrieval,
            recent_replies=[],
        )

        self.assertEqual(pack.input_type, "payment/status update")
        self.assertEqual(pack.response_strategy, "brief status acknowledgement")
        self.assertIn("Do not claim you will do an action the user already reported as done", pack.prompt)

    def test_recent_marker_categories_are_named_as_avoidance_context(self):
        profile = StyleProfile(
            target="Friend",
            raw=RawFeatureTable(total_target_turns=10, median_chars=6, short_reply_ratio=0.8),
            brief="The speaker usually replies briefly.",
        )
        retrieval = RetrievalResult(confidence="low", examples=[])

        pack = build_prompt_pack(
            user_input="노상관",
            profile=profile,
            retrieval=retrieval,
            recent_replies=["ㅇㅋ", "ㅇㅇ"],
        )

        self.assertEqual(pack.response_strategy, "short reaction without agreement marker")
        self.assertIn("Recent marker categories to avoid: agreement", pack.prompt)
        self.assertIn("avoid marker tokens:", pack.prompt)
        self.assertIn("ㅇㅋ", pack.prompt)

    def test_attention_ping_prefers_minimal_punctuation_reaction(self):
        profile = StyleProfile(
            target="Friend",
            raw=RawFeatureTable(total_target_turns=10, median_chars=6, short_reply_ratio=0.8),
            brief="The speaker usually replies briefly.",
        )
        retrieval = RetrievalResult(confidence="medium", examples=[])

        pack = build_prompt_pack(
            user_input="님\n님님\n님님님",
            profile=profile,
            retrieval=retrieval,
            recent_replies=[],
        )

        self.assertEqual(pack.input_type, "attention ping")
        self.assertEqual(pack.response_strategy, "minimal attention reaction")
        self.assertIn("For attention pings", pack.prompt)
        self.assertIn("single punctuation-style reaction", pack.prompt)

    def test_includes_recent_live_conversation_for_reference_resolution(self):
        profile = StyleProfile(
            target="Friend",
            raw=RawFeatureTable(total_target_turns=10, median_chars=6, short_reply_ratio=0.8),
            brief="The speaker usually replies briefly.",
        )
        retrieval = RetrievalResult(confidence="low", examples=[])

        pack = build_prompt_pack(
            user_input="what did we decide?",
            profile=profile,
            retrieval=retrieval,
            recent_replies=["let's play ranked"],
            recent_turns=[("Me", "wanna play league?"), ("Friend", "let's play ranked")],
        )

        self.assertIn("Recent live conversation", pack.prompt)
        self.assertIn("Me: wanna play league?", pack.prompt)
        self.assertIn("Friend: let's play ranked", pack.prompt)
        self.assertIn("do not invent facts", pack.prompt)


if __name__ == "__main__":
    unittest.main()
