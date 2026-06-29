import unittest

from echochat.features.style_profile import StyleProfile, RawFeatureTable
from echochat.generation.quality_checks import check_reply_quality
from echochat.retrieval.base import RetrievedExample
from echochat.turns import TurnPair


class QualityCheckTests(unittest.TestCase):
    def test_flags_copied_evidence_and_repeated_recent_reply(self):
        pair = TurnPair("오늘 가능?", "ㅇㅇ 연락드림", "2024-12-20 10:00", "2024-12-20 10:01")
        evidence = [RetrievedExample(pair=pair, score=0.9)]

        flags = check_reply_quality(
            reply="ㅇㅇ 연락드림",
            user_input="오늘 가능?",
            retrieved_examples=evidence,
            recent_replies=["ㅇㅇ 연락드림"],
            profile=None,
        )

        self.assertIn("copied_evidence_reply", flags)
        self.assertIn("repeated_recent_reply", flags)

    def test_flags_language_mismatch_length_outlier_and_assistant_voice(self):
        profile = StyleProfile(
            target="Friend",
            raw=RawFeatureTable(total_target_turns=3, median_chars=5, short_reply_ratio=0.8),
            brief="The speaker usually replies briefly.",
        )

        flags = check_reply_quality(
            reply="As an AI assistant, I can help you understand the situation in detail.",
            user_input="오늘 가능?",
            retrieved_examples=[],
            recent_replies=[],
            profile=profile,
        )

        self.assertIn("language_mismatch", flags)
        self.assertIn("length_outlier", flags)
        self.assertIn("assistant_like_reply", flags)

    def test_flags_question_back_on_confirmation_input(self):
        flags = check_reply_quality(
            reply="ㅇㅇ 12000원 맞아?ㅋㅋ",
            user_input="12000원 맞나?",
            retrieved_examples=[],
            recent_replies=[],
            profile=None,
        )

        self.assertIn("question_back_on_confirmation", flags)

    def test_flags_formal_korean_reply_for_casual_short_profile(self):
        profile = StyleProfile(
            target="Friend",
            raw=RawFeatureTable(total_target_turns=20, median_chars=12, short_reply_ratio=0.44),
            brief="The speaker usually replies briefly.",
        )

        flags = check_reply_quality(
            reply="맞아요, 12000원 맞습니다.",
            user_input="12000원 맞나?",
            retrieved_examples=[],
            recent_replies=[],
            profile=profile,
        )

        self.assertIn("formal_korean_reply", flags)

    def test_flags_unsupported_emoji_when_target_profile_rarely_uses_emoji(self):
        profile = StyleProfile(
            target="Friend",
            raw=RawFeatureTable(total_target_turns=20, median_chars=12, short_reply_ratio=0.44, emoji_ratio=0.0),
            brief="The speaker usually replies briefly.",
        )

        flags = check_reply_quality(
            reply="ㅇㅋ 😄",
            user_input="노상관",
            retrieved_examples=[],
            recent_replies=[],
            profile=profile,
        )

        self.assertIn("unsupported_emoji", flags)

    def test_punctuation_only_reply_is_not_language_mismatch_or_copy(self):
        evidence = [
            RetrievedExample(
                pair=TurnPair("님", "?", "2024-12-20 10:00", "2024-12-20 10:01"),
                score=0.9,
            )
        ]

        flags = check_reply_quality(
            reply="?",
            user_input="님\n님님\n님님님",
            retrieved_examples=evidence,
            recent_replies=[],
            profile=None,
        )

        self.assertNotIn("language_mismatch", flags)
        self.assertNotIn("copied_evidence_reply", flags)

    def test_flags_role_inversion_on_completed_status_update(self):
        flags = check_reply_quality(
            reply="알았어, 올릴게.",
            user_input="저기 마크방에올림",
            retrieved_examples=[],
            recent_replies=[],
            profile=None,
        )

        self.assertIn("role_inversion_on_status_update", flags)


if __name__ == "__main__":
    unittest.main()
