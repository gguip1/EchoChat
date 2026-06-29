from __future__ import annotations

from difflib import SequenceMatcher

from echochat.features.lexicon import MarkerDetector
from echochat.features.style_profile import StyleProfile
from echochat.retrieval.base import RetrievedExample


def check_reply_quality(
    reply: str,
    user_input: str,
    retrieved_examples: list[RetrievedExample],
    recent_replies: list[str],
    profile: StyleProfile | None,
) -> list[str]:
    flags: list[str] = []
    stripped = reply.strip()
    punctuation_only = _is_punctuation_only(stripped)

    if not punctuation_only and any(_similarity(stripped, example.pair.target_text) >= 0.88 for example in retrieved_examples):
        flags.append("copied_evidence_reply")

    if any(_similarity(stripped, recent) >= 0.85 for recent in recent_replies):
        flags.append("repeated_recent_reply")

    repeated_marker = _repeated_marker_category(stripped, recent_replies)
    if repeated_marker:
        flags.append(f"repeated_marker:{repeated_marker}")

    if not punctuation_only and _language_mismatch(user_input, stripped):
        flags.append("language_mismatch")

    if _is_confirmation_question(user_input) and _asks_question(stripped):
        flags.append("question_back_on_confirmation")

    if _role_inversion_on_status_update(user_input, stripped):
        flags.append("role_inversion_on_status_update")

    if profile and profile.raw.median_chars > 0 and len(stripped) > max(40, profile.raw.median_chars * 3):
        flags.append("length_outlier")

    lowered = stripped.lower()
    if "as an ai" in lowered or "assistant" in lowered or "i can help" in lowered:
        flags.append("assistant_like_reply")

    if profile and _looks_formal_korean(stripped) and profile.raw.short_reply_ratio >= 0.3:
        flags.append("formal_korean_reply")

    if profile and _has_emoji(stripped) and profile.raw.emoji_ratio < 0.05:
        flags.append("unsupported_emoji")

    return flags


def _similarity(left: str, right: str) -> float:
    return SequenceMatcher(None, left.strip(), right.strip()).ratio()


def _language_mismatch(user_input: str, reply: str) -> bool:
    input_has_hangul = _has_hangul(user_input)
    reply_has_hangul = _has_hangul(reply)
    input_has_latin = _has_latin(user_input)
    reply_has_latin = _has_latin(reply)

    if input_has_hangul and not reply_has_hangul:
        return True
    if input_has_latin and not input_has_hangul and reply_has_hangul and not reply_has_latin:
        return True
    return False


def _has_hangul(text: str) -> bool:
    return any("\uac00" <= char <= "\ud7a3" or "\u3131" <= char <= "\u318e" for char in text)


def _has_latin(text: str) -> bool:
    return any(("a" <= char.lower() <= "z") for char in text)


def _is_punctuation_only(text: str) -> bool:
    return bool(text) and not any(char.isalnum() for char in text)


def _role_inversion_on_status_update(user_input: str, reply: str) -> bool:
    compact_input = user_input.replace(" ", "").replace("\n", "")
    compact_reply = reply.replace(" ", "").replace("\n", "")
    completed_markers = ("보냄", "보냈", "보내놓", "올림", "올렸", "올려둠", "올려놈", "넣었", "완료")
    future_action_markers = ("보낼게", "보내줄게", "올릴게", "올려줄게", "넣을게", "해줄게", "할게", "하겠")
    return any(marker in compact_input for marker in completed_markers) and any(
        marker in compact_reply for marker in future_action_markers
    )


def _is_confirmation_question(text: str) -> bool:
    normalized = text.replace(" ", "")
    has_question = "?" in normalized or "？" in normalized
    confirmation_markers = ("맞나", "맞아", "맞지", "맞죠", "맞음", "맞는")
    return has_question and any(marker in normalized for marker in confirmation_markers)


def _asks_question(text: str) -> bool:
    return "?" in text or "？" in text


def _looks_formal_korean(text: str) -> bool:
    formal_markers = ("습니다", "입니다", "드립니다", "해드릴까요", "도와드릴까요")
    return _has_hangul(text) and any(marker in text for marker in formal_markers)


def _has_emoji(text: str) -> bool:
    return any(
        "\U0001f300" <= char <= "\U0001faff"
        or "\u2600" <= char <= "\u27bf"
        for char in text
    )


def _repeated_marker_category(reply: str, recent_replies: list[str]) -> str | None:
    detector = MarkerDetector.from_default_lexicons()
    reply_categories = set(detector.detect(reply))
    if not reply_categories:
        return None

    recent_categories: set[str] = set()
    for recent in recent_replies[-3:]:
        recent_categories.update(detector.detect(recent))

    overlap = reply_categories & recent_categories
    return sorted(overlap)[0] if overlap else None
