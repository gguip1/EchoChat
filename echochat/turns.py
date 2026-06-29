from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from echochat.kakao_parser import KakaoMessage


class SpeakerValidationError(ValueError):
    pass


@dataclass(frozen=True)
class Turn:
    speaker: str
    text: str
    start_date: str
    start_time: str
    end_date: str
    end_time: str


@dataclass(frozen=True)
class TurnPair:
    me_text: str
    target_text: str
    me_start: str
    target_start: str


def build_turn_pairs(
    messages: list[KakaoMessage],
    me: str,
    target: str,
    max_turn_gap_minutes: int = 30,
    max_response_gap_minutes: int = 720,
) -> list[TurnPair]:
    _validate_speakers(messages, me, target)
    turns = _group_consecutive_messages(messages, max_turn_gap_minutes=max_turn_gap_minutes)
    pairs: list[TurnPair] = []
    pending_me: Turn | None = None

    for turn in turns:
        if turn.speaker == me:
            pending_me = turn
        elif turn.speaker == target and pending_me:
            if _minutes_between_turns(pending_me, turn) > max_response_gap_minutes:
                pending_me = None
                continue
            pairs.append(
                TurnPair(
                    me_text=pending_me.text,
                    target_text=turn.text,
                    me_start=f"{pending_me.start_date} {pending_me.start_time}",
                    target_start=f"{turn.start_date} {turn.start_time}",
                )
            )
            pending_me = None

    return pairs


def _validate_speakers(messages: list[KakaoMessage], me: str, target: str) -> None:
    speakers = {message.speaker for message in messages}
    if len(speakers) > 2:
        raise SpeakerValidationError(f"group chat is out of scope for this spike: {sorted(speakers)}")

    missing = [speaker for speaker in (me, target) if speaker not in speakers]
    if missing:
        raise SpeakerValidationError(f"Missing speaker(s): {', '.join(missing)}. Available speakers: {', '.join(sorted(speakers))}")


def _group_consecutive_messages(messages: list[KakaoMessage], max_turn_gap_minutes: int) -> list[Turn]:
    turns: list[Turn] = []
    current_messages: list[KakaoMessage] = []

    for message in messages:
        if current_messages and _starts_new_turn(current_messages[-1], message, max_turn_gap_minutes):
            turns.append(_messages_to_turn(current_messages))
            current_messages = []
        current_messages.append(message)

    if current_messages:
        turns.append(_messages_to_turn(current_messages))

    return turns


def _starts_new_turn(previous: KakaoMessage, current: KakaoMessage, max_turn_gap_minutes: int) -> bool:
    return previous.speaker != current.speaker or _minutes_between_messages(previous, current) > max_turn_gap_minutes


def _messages_to_turn(messages: list[KakaoMessage]) -> Turn:
    first = messages[0]
    last = messages[-1]
    return Turn(
        speaker=first.speaker,
        text="\n".join(message.text for message in messages if message.text),
        start_date=first.date,
        start_time=first.time,
        end_date=last.date,
        end_time=last.time,
    )


def _minutes_between_turns(previous: Turn, current: Turn) -> float:
    return (_parse_timestamp(current.start_date, current.start_time) - _parse_timestamp(previous.end_date, previous.end_time)).total_seconds() / 60


def _minutes_between_messages(previous: KakaoMessage, current: KakaoMessage) -> float:
    return (_parse_timestamp(current.date, current.time) - _parse_timestamp(previous.date, previous.time)).total_seconds() / 60


def _parse_timestamp(date: str, time: str) -> datetime:
    return datetime.strptime(f"{date} {time}", "%Y-%m-%d %H:%M")
