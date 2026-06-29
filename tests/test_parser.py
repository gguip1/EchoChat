import unittest
from pathlib import Path

from echochat.kakao_parser import MessageFilterRules, load_default_filter_rules, parse_kakao_export, parse_kakao_file


class KakaoParserTests(unittest.TestCase):
    def test_parses_korean_export_dates_times_and_multiline_messages(self):
        fixture = Path("tests/fixtures/kakao_sample_ko.txt")

        result = parse_kakao_file(fixture)

        self.assertEqual(result.speakers, ["Friend", "Me"])
        self.assertEqual(len(result.messages), 9)
        self.assertEqual(result.messages[0].date, "2024-12-19")
        self.assertEqual(result.messages[0].time, "19:58")
        self.assertEqual(result.messages[0].speaker, "Friend")
        self.assertEqual(result.messages[0].text, "님")
        self.assertEqual(result.messages[3].text, "ㅇㅇ\n좋음")
        self.assertEqual(result.messages[4].time, "00:04")

    def test_parses_english_am_pm_tokens(self):
        fixture = Path("tests/fixtures/kakao_sample_en.txt")

        result = parse_kakao_file(fixture)

        self.assertEqual([message.time for message in result.messages], ["00:10", "00:11", "13:05", "13:06"])
        self.assertEqual(result.messages[-1].text, "later maybe lol")

    def test_filters_media_and_transfer_system_messages(self):
        lines = [
            "--------------- 2024년 12월 20일 금요일 ---------------",
            "[Me] [오전 1:00] 사진",
            "[Me] [오전 1:01] 이모티콘",
            "[Me] [오전 1:02] 12,000원을 보냈어요.",
            "송금 받기 전까지 보낸 분은 내역 상세화면에서 취소할 수 있어요.",
            "[Friend] [오전 1:03] 받음",
        ]

        result = parse_kakao_export(lines)

        self.assertEqual([(message.speaker, message.text) for message in result.messages], [("Friend", "받음")])

    def test_filters_payment_settlement_and_file_artifact_messages(self):
        lines = [
            "--------------- 2024년 12월 20일 금요일 ---------------",
            "[Me] [오전 1:00] 정산을 시작합니다!",
            "요청인원 : 4명",
            "전체금액 : 16,000원",
            "4,000원 송금해 주세요~",
            "[Friend] [오전 1:01] 송금봉투가 도착했어요.",
            "[Friend] [오전 1:01] 송금봉투를 받았어요.",
            "*(안내) 받은 분은 매일 이자 혜택 및 송금 수수료 무료 업데이트 대상자예요.",
            "[Me] [오전 1:02] 송금 요청 메시지가 도착했습니다.",
            "- 요청 금액: 4,000원",
            "바로 보내기로 빠르게 송금하세요!",
            "[Friend] [오전 1:02] 파일: 응급실 약제실 근무 매뉴얼.hwp",
            "여기",
            "전주병원 근무 팁들",
            "[Friend] [오전 1:03] ㅇㅇ",
        ]

        result = parse_kakao_export(lines)

        self.assertEqual([(message.speaker, message.text) for message in result.messages], [("Friend", "ㅇㅇ")])

    def test_accepts_custom_filter_rules_without_code_changes(self):
        lines = [
            "--------------- 2024년 12월 20일 금요일 ---------------",
            "[Me] [오전 1:00] KEEP",
            "[Friend] [오전 1:01] CUSTOM_SYSTEM_BANNER",
            "custom continuation",
            "[Friend] [오전 1:02] visible reply",
        ]
        rules = MessageFilterRules(exact={"CUSTOM_SYSTEM_BANNER"}, contains=set(), prefixes=set(), regexes=[])

        result = parse_kakao_export(lines, filter_rules=rules)

        self.assertEqual([(message.speaker, message.text) for message in result.messages], [("Me", "KEEP"), ("Friend", "visible reply")])

    def test_default_filter_rules_are_loaded_from_json(self):
        rules = load_default_filter_rules()

        self.assertIn("사진", rules.exact)
        self.assertIn("송금봉투를 받았어요.", rules.contains)
        self.assertIn("파일:", rules.prefixes)

    def test_collects_diagnostics_for_unmatched_content(self):
        lines = [
            "not a kakao header",
            "--------------- 2024년 12월 20일 금요일 ---------------",
            "still not a message",
        ]

        result = parse_kakao_export(lines)

        self.assertEqual(result.messages, [])
        self.assertIn("not a kakao header", result.diagnostics.unmatched_lines)
        self.assertIn("still not a message", result.diagnostics.unmatched_lines)


if __name__ == "__main__":
    unittest.main()
