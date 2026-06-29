from __future__ import annotations

import json
import re
from pathlib import Path


class MarkerDetector:
    def __init__(self, lexicon: dict[str, list[str]]):
        self.lexicon = {category: list(tokens) for category, tokens in lexicon.items()}

    @classmethod
    def from_default_lexicons(cls) -> "MarkerDetector":
        lexicon_dir = Path(__file__).resolve().parents[1] / "data" / "lexicons"
        merged: dict[str, list[str]] = {}
        for file_name in ("common.json", "ko.json", "en.json"):
            path = lexicon_dir / file_name
            if not path.exists():
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            for category, tokens in data.items():
                merged.setdefault(category, [])
                for token in tokens:
                    if token not in merged[category]:
                        merged[category].append(token)
        return cls(merged)

    def detect(self, text: str) -> dict[str, list[str]]:
        found: dict[str, list[str]] = {}
        lowered = text.lower()
        for category, tokens in self.lexicon.items():
            for token in tokens:
                haystack = lowered if _is_ascii(token) else text
                needle = token.lower() if _is_ascii(token) else token
                if needle and _contains_marker(haystack, needle):
                    found.setdefault(category, [])
                    if token not in found[category]:
                        found[category].append(token)
        return found


def _is_ascii(text: str) -> bool:
    return all(ord(char) < 128 for char in text)


def _contains_marker(text: str, marker: str) -> bool:
    if _is_single_hangul_syllable(marker):
        return re.search(rf"(?<![가-힣]){re.escape(marker)}(?![가-힣])", text) is not None
    return marker in text


def _is_single_hangul_syllable(text: str) -> bool:
    return len(text) == 1 and "\uac00" <= text <= "\ud7a3"
