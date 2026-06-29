import unittest

from echochat.kakao_parser import KakaoMessage
from echochat.turns import SpeakerValidationError, build_turn_pairs


def msg(speaker, text, minute):
    return KakaoMessage(date="2024-12-19", time=f"20:{minute:02d}", speaker=speaker, text=text, line_number=minute)


def msg_at(speaker, text, date, time, line_number=1):
    return KakaoMessage(date=date, time=time, speaker=speaker, text=text, line_number=line_number)


class TurnBuilderTests(unittest.TestCase):
    def test_groups_consecutive_messages_into_me_to_target_pairs(self):
        messages = [
            msg("Me", "오늘 가능?", 1),
            msg("Me", "늦어도 됨", 2),
            msg("Friend", "ㅇㅇ", 3),
            msg("Friend", "알바 끝나고 연락드림", 4),
            msg("Me", "오키", 5),
            msg("Friend", "ㄱㅅ", 6),
        ]

        pairs = build_turn_pairs(messages, me="Me", target="Friend")

        self.assertEqual(len(pairs), 2)
        self.assertEqual(pairs[0].me_text, "오늘 가능?\n늦어도 됨")
        self.assertEqual(pairs[0].target_text, "ㅇㅇ\n알바 끝나고 연락드림")
        self.assertEqual(pairs[1].me_text, "오키")
        self.assertEqual(pairs[1].target_text, "ㄱㅅ")

    def test_ignores_target_messages_until_first_me_turn(self):
        messages = [
            msg("Friend", "님", 1),
            msg("Me", "왜", 2),
            msg("Friend", "저 살짝 늦을듯용", 3),
        ]

        pairs = build_turn_pairs(messages, me="Me", target="Friend")

        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0].me_text, "왜")
        self.assertEqual(pairs[0].target_text, "저 살짝 늦을듯용")

    def test_rejects_group_chat_for_first_spike(self):
        messages = [msg("Me", "hi", 1), msg("Friend", "yo", 2), msg("Other", "hello", 3)]

        with self.assertRaisesRegex(SpeakerValidationError, "group chat"):
            build_turn_pairs(messages, me="Me", target="Friend")

    def test_reports_missing_requested_speaker(self):
        messages = [msg("Me", "hi", 1), msg("Friend", "yo", 2)]

        with self.assertRaisesRegex(SpeakerValidationError, "Missing speaker"):
            build_turn_pairs(messages, me="Me", target="Ghost")

    def test_splits_consecutive_same_speaker_messages_after_time_gap(self):
        messages = [
            msg_at("Me", "payment later", "2024-12-23", "23:58", 1),
            msg_at("Friend", "ok", "2024-12-23", "23:59", 2),
            msg_at("Friend", "new topic next day", "2024-12-24", "12:03", 3),
        ]

        pairs = build_turn_pairs(messages, me="Me", target="Friend", max_turn_gap_minutes=30)

        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0].target_text, "ok")

    def test_skips_stale_target_reply_after_response_gap(self):
        messages = [
            msg_at("Me", "bbq tomorrow?", "2024-12-21", "00:51", 1),
            msg_at("Friend", "unrelated money topic", "2024-12-23", "23:57", 2),
        ]

        pairs = build_turn_pairs(messages, me="Me", target="Friend", max_response_gap_minutes=720)

        self.assertEqual(pairs, [])


if __name__ == "__main__":
    unittest.main()
