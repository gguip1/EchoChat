from __future__ import annotations

from dataclasses import dataclass
from statistics import median

from echochat.features.base import RawFeatureTable
from echochat.features.lexicon import MarkerDetector
from echochat.features.response_types import estimate_response_type
from echochat.turns import TurnPair


@dataclass
class StyleProfile:
    target: str
    raw: RawFeatureTable
    brief: str


def build_style_profile(pairs: list[TurnPair], target: str, detector: MarkerDetector | None = None) -> StyleProfile:
    detector = detector or MarkerDetector.from_default_lexicons()
    raw = build_raw_feature_table(pairs, detector)
    return StyleProfile(target=target, raw=raw, brief=build_style_brief(raw))


def build_raw_feature_table(pairs: list[TurnPair], detector: MarkerDetector) -> RawFeatureTable:
    target_texts = [pair.target_text.strip() for pair in pairs if pair.target_text.strip()]
    total = len(target_texts)
    if total == 0:
        return RawFeatureTable()

    lengths = [len(text.replace("\n", " ")) for text in target_texts]
    marker_counts: dict[str, int] = {}
    marker_examples: dict[str, list[str]] = {}
    response_type_counts: dict[str, int] = {}

    for text in target_texts:
        markers = detector.detect(text)
        for category, examples in markers.items():
            marker_counts[category] = marker_counts.get(category, 0) + 1
            marker_examples.setdefault(category, [])
            for example in examples:
                if example not in marker_examples[category] and len(marker_examples[category]) < 5:
                    marker_examples[category].append(example)

        response_type = estimate_response_type(text, detector)
        response_type_counts[response_type] = response_type_counts.get(response_type, 0) + 1

    question_count = sum(1 for text in target_texts if "?" in text or "？" in text)
    acknowledgement_count = sum(1 for text in target_texts if "agreement" in detector.detect(text))

    return RawFeatureTable(
        total_target_turns=total,
        median_chars=int(median(lengths)),
        average_chars=sum(lengths) / total,
        short_reply_ratio=_ratio(sum(1 for length in lengths if length <= 10), total),
        emoji_ratio=_ratio(sum(1 for text in target_texts if _has_emoji(text)), total),
        question_ratio=_ratio(question_count, total),
        follow_up_question_ratio=_ratio(question_count, total),
        direct_answer_ratio=_ratio(response_type_counts.get("direct_reply", 0), total),
        acknowledgement_ratio=_ratio(acknowledgement_count, total),
        punctuation_counts={mark: sum(text.count(mark) for text in target_texts) for mark in ("?", "!", "~", ".")},
        marker_frequencies={category: _ratio(count, total) for category, count in marker_counts.items()},
        marker_examples=marker_examples,
        response_type_counts=response_type_counts,
    )


def build_style_brief(raw: RawFeatureTable) -> str:
    if raw.total_target_turns == 0:
        return "There is not enough target-speaker history, so keep replies natural, concise, and context-aware."

    lines: list[str] = []
    if raw.short_reply_ratio >= 0.4 or raw.median_chars <= 12:
        lines.append("The speaker usually replies briefly.")
    else:
        lines.append("The speaker often gives short-to-medium messenger-style replies.")

    if raw.acknowledgement_ratio >= 0.2 or "agreement" in raw.marker_frequencies:
        lines.append("The speaker often acknowledges the previous message before adding a small reaction.")
    if raw.question_ratio >= 0.2:
        lines.append("The speaker sometimes continues the exchange with a follow-up question.")
    if raw.marker_frequencies:
        lines.append("The speaker sometimes uses casual surface markers when the context is playful, but not mechanically.")

    lines.append("Prefer a natural chat reply over an explanatory assistant answer.")
    return " ".join(lines)


def _ratio(value: int, total: int) -> float:
    return 0.0 if total == 0 else value / total


def _has_emoji(text: str) -> bool:
    return any(
        "\U0001f300" <= char <= "\U0001faff"
        or "\u2600" <= char <= "\u27bf"
        for char in text
    )
