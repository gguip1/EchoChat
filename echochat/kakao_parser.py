from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Iterable


DATE_HEADER_RE = re.compile(
    r"^-+\s*(?P<year>\d{4})년\s*(?P<month>\d{1,2})월\s*(?P<day>\d{1,2})일\b.*-+$"
)
MESSAGE_RE = re.compile(
    r"^\[(?P<speaker>.+?)\]\s+\[(?P<period>오전|오후|AM|PM)\s+(?P<hour>\d{1,2}):(?P<minute>\d{2})\]\s?(?P<text>.*)$",
    re.IGNORECASE,
)

DEFAULT_FILTER_RULES_PATH = Path(__file__).resolve().parent / "data" / "filters" / "kakao_ko.json"


@dataclass(frozen=True)
class KakaoMessage:
    date: str
    time: str
    speaker: str
    text: str
    line_number: int


@dataclass
class ParserDiagnostics:
    unmatched_lines: list[str] = field(default_factory=list)


@dataclass
class ParseResult:
    messages: list[KakaoMessage]
    diagnostics: ParserDiagnostics

    @property
    def speakers(self) -> list[str]:
        seen: list[str] = []
        for message in self.messages:
            if message.speaker not in seen:
                seen.append(message.speaker)
        return seen


@dataclass(frozen=True)
class MessageFilterRules:
    exact: set[str] = field(default_factory=set)
    contains: set[str] = field(default_factory=set)
    prefixes: set[str] = field(default_factory=set)
    regexes: list[re.Pattern[str]] = field(default_factory=list)

    def matches(self, text: str) -> bool:
        stripped = text.strip()
        return (
            stripped in self.exact
            or any(snippet in stripped for snippet in self.contains)
            or any(stripped.startswith(prefix) for prefix in self.prefixes)
            or any(pattern.search(stripped) for pattern in self.regexes)
        )


def load_default_filter_rules(path: str | Path = DEFAULT_FILTER_RULES_PATH) -> MessageFilterRules:
    return load_filter_rules(path)


def load_filter_rules(path: str | Path) -> MessageFilterRules:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return MessageFilterRules(
        exact=set(data.get("exact", [])),
        contains=set(data.get("contains", [])),
        prefixes=set(data.get("prefixes", [])),
        regexes=[re.compile(pattern) for pattern in data.get("regexes", [])],
    )


def parse_kakao_file(path: str | Path, filter_rules: MessageFilterRules | None = None) -> ParseResult:
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as handle:
        return parse_kakao_export(handle.readlines(), filter_rules=filter_rules)


def parse_kakao_export(lines: Iterable[str], filter_rules: MessageFilterRules | None = None) -> ParseResult:
    filter_rules = filter_rules or load_default_filter_rules()
    messages: list[KakaoMessage] = []
    diagnostics = ParserDiagnostics()
    current_date: str | None = None
    current_message: KakaoMessage | None = None

    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.rstrip("\n").rstrip("\r")
        stripped = line.strip()
        if not stripped:
            continue

        date_match = DATE_HEADER_RE.match(stripped)
        if date_match:
            current_date = _format_date(date_match)
            current_message = None
            continue

        message_match = MESSAGE_RE.match(stripped)
        if message_match and current_date:
            speaker = message_match.group("speaker").strip()
            text = message_match.group("text").strip()
            if _is_filtered_message(text, filter_rules):
                current_message = None
                continue

            current_message = KakaoMessage(
                date=current_date,
                time=_format_time(message_match.group("period"), message_match.group("hour"), message_match.group("minute")),
                speaker=speaker,
                text=text,
                line_number=line_number,
            )
            messages.append(current_message)
            continue

        if current_message and not _is_filtered_message(stripped, filter_rules):
            current_message = KakaoMessage(
                date=current_message.date,
                time=current_message.time,
                speaker=current_message.speaker,
                text=f"{current_message.text}\n{stripped}",
                line_number=current_message.line_number,
            )
            messages[-1] = current_message
        elif not _is_ignorable_metadata(stripped):
            diagnostics.unmatched_lines.append(stripped)

    return ParseResult(messages=messages, diagnostics=diagnostics)


def _format_date(match: re.Match[str]) -> str:
    year = int(match.group("year"))
    month = int(match.group("month"))
    day = int(match.group("day"))
    return f"{year:04d}-{month:02d}-{day:02d}"


def _format_time(period: str, hour_text: str, minute_text: str) -> str:
    hour = int(hour_text)
    minute = int(minute_text)
    normalized_period = period.upper()

    if normalized_period in {"오후", "PM"} and hour != 12:
        hour += 12
    elif normalized_period in {"오전", "AM"} and hour == 12:
        hour = 0

    return f"{hour:02d}:{minute:02d}"


def _is_filtered_message(text: str, filter_rules: MessageFilterRules) -> bool:
    return filter_rules.matches(text)


def _is_ignorable_metadata(text: str) -> bool:
    return text.startswith("저장한 날짜") or text.startswith("Saved on") or "카카오톡 대화" in text or text.startswith("Chat with")
