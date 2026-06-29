import unittest

from echochat.retrieval.tfidf import TfidfRetriever
from echochat.turns import TurnPair


def pair(me_text, target_text):
    return TurnPair(me_text=me_text, target_text=target_text, me_start="2024-12-20 10:00", target_start="2024-12-20 10:01")


class RetrievalTests(unittest.TestCase):
    def test_returns_high_confidence_relevant_pairs_up_to_limit(self):
        retriever = TfidfRetriever(
            [
                pair("오늘 알바 끝나고 가능?", "ㅇㅇ 연락드림"),
                pair("내일 점심 뭐먹음", "국밥 ㄱ"),
                pair("과제 했냐", "아직"),
            ]
        )

        result = retriever.retrieve("알바 끝나고 가능?", limit=2)

        self.assertEqual(result.confidence, "high")
        self.assertLessEqual(len(result.examples), 2)
        self.assertEqual(result.examples[0].pair.target_text, "ㅇㅇ 연락드림")

    def test_low_confidence_returns_no_direct_examples(self):
        retriever = TfidfRetriever([pair("오늘 알바 끝나고 가능?", "ㅇㅇ 연락드림")])

        result = retriever.retrieve("completely unrelated english input", limit=5)

        self.assertEqual(result.confidence, "low")
        self.assertEqual(result.examples, [])


if __name__ == "__main__":
    unittest.main()
