import unittest

from echochat.features.lexicon import MarkerDetector
from echochat.features.style_profile import build_style_profile
from echochat.turns import TurnPair


def pair(me_text, target_text):
    return TurnPair(me_text=me_text, target_text=target_text, me_start="2024-12-20 10:00", target_start="2024-12-20 10:01")


class FeatureExtractionTests(unittest.TestCase):
    def test_marker_detector_maps_language_specific_tokens_to_categories(self):
        detector = MarkerDetector.from_default_lexicons()

        markers = detector.detect("ㅇㅇ ㅋㅋ later lol")

        self.assertIn("agreement", markers)
        self.assertIn("laughter", markers)
        self.assertIn("ㅇㅇ", markers["agreement"])
        self.assertIn("ㅋㅋ", markers["laughter"])
        self.assertIn("lol", markers["laughter"])

    def test_marker_detector_works_with_empty_lexicon(self):
        detector = MarkerDetector({})

        self.assertEqual(detector.detect("ㅋㅋ lol ㅇㅇ"), {})

    def test_single_syllable_korean_markers_require_boundaries(self):
        detector = MarkerDetector({"hesitation": ["음", "어"], "agreement": ["ㅇㅋ"]})

        self.assertEqual(detector.detect("맞음 알겠어"), {})

        markers = detector.detect("음... 어? ㅇㅋㅇㅋ")
        self.assertIn("hesitation", markers)
        self.assertIn("agreement", markers)

    def test_builds_profile_and_generation_safe_style_brief(self):
        pairs = [
            pair("오늘 가능?", "ㅇㅇ\n알바 끝나고 연락드림"),
            pair("좀 피곤함", "ㅋㅋ 쉬셈"),
            pair("내일 갈까?", "어캐 생각하시나요?"),
            pair("고마워", "ㄱㅅ"),
            pair("어디감", "집에 가는중"),
        ]

        profile = build_style_profile(pairs, target="Friend")

        self.assertEqual(profile.target, "Friend")
        self.assertEqual(profile.raw.total_target_turns, 5)
        self.assertGreater(profile.raw.short_reply_ratio, 0)
        self.assertGreater(profile.raw.question_ratio, 0)
        self.assertGreater(profile.raw.direct_answer_ratio, 0)
        self.assertIn("laughter", profile.raw.marker_examples)
        self.assertIn("agreement", profile.raw.marker_examples)
        self.assertIn("usually replies", profile.brief)
        self.assertNotIn("ㅋㅋ", profile.brief)
        self.assertNotIn("ㅇㅇ", profile.brief)


if __name__ == "__main__":
    unittest.main()
