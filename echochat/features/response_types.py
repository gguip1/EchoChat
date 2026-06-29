from __future__ import annotations

from echochat.features.lexicon import MarkerDetector


def estimate_response_type(text: str, detector: MarkerDetector | None = None) -> str:
    detector = detector or MarkerDetector.from_default_lexicons()
    stripped = text.strip()
    markers = detector.detect(stripped)

    if "?" in stripped or "？" in stripped:
        return "follow_up_question"
    if len(stripped) <= 4:
        return "minimal_reply"
    if "agreement" in markers:
        return "acknowledgement"
    if "laughter" in markers:
        return "light_reaction"
    return "direct_reply"
