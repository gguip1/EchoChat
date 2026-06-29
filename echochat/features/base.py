from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RawFeatureTable:
    total_target_turns: int = 0
    median_chars: int = 0
    average_chars: float = 0.0
    short_reply_ratio: float = 0.0
    emoji_ratio: float = 0.0
    question_ratio: float = 0.0
    follow_up_question_ratio: float = 0.0
    direct_answer_ratio: float = 0.0
    acknowledgement_ratio: float = 0.0
    punctuation_counts: dict[str, int] = field(default_factory=dict)
    marker_frequencies: dict[str, float] = field(default_factory=dict)
    marker_examples: dict[str, list[str]] = field(default_factory=dict)
    response_type_counts: dict[str, int] = field(default_factory=dict)
