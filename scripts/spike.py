from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from echochat.evaluation.replay import ReplayResult, run_replay
from echochat.evaluation.report_html import render_html_report
from echochat.features.style_profile import build_style_profile
from echochat.generation.prompt_builder import build_prompt_pack
from echochat.generation.providers import build_llm_provider
from echochat.kakao_parser import ParseResult, parse_kakao_file
from echochat.retrieval.tfidf import TfidfRetriever
from echochat.turns import SpeakerValidationError, TurnPair, build_turn_pairs


DEFAULT_MODELS = ["qwen3.5:9b", "gemma4:e4b"]
DEFAULT_IGNORED_SPEAKERS = ["플레이봇"]


class SpikeError(RuntimeError):
    pass


@dataclass
class SpikeConfig:
    file: Path
    me: str
    target: str
    models: list[str] = field(default_factory=lambda: list(DEFAULT_MODELS))
    ignored_speakers: list[str] = field(default_factory=lambda: list(DEFAULT_IGNORED_SPEAKERS))
    sample_size: int = 20
    examples: int = 5
    output: Path | None = None
    interactive: bool = False


@dataclass
class SpikeResult:
    parse: ParseResult
    messages_for_turns: list
    pairs: list[TurnPair]
    profile: object
    replay: ReplayResult
    output: Path


def run_spike(config: SpikeConfig, model_client=None) -> SpikeResult:
    if not config.file.exists():
        raise SpikeError(f"Missing file: {config.file}")

    parse = parse_kakao_file(config.file)
    if not parse.messages:
        sample = "; ".join(parse.diagnostics.unmatched_lines[:5])
        raise SpikeError(f"Unsupported or unparseable export. Sample unmatched lines: {sample}")

    messages_for_turns = _filter_ignored_speakers(parse.messages, config)

    try:
        pairs = build_turn_pairs(messages_for_turns, me=config.me, target=config.target)
    except SpeakerValidationError as exc:
        raise SpikeError(f"{exc}. Available speakers: {', '.join(_speaker_names(messages_for_turns))}") from exc

    profile = build_style_profile(pairs, target=config.target)
    try:
        model_client = model_client or build_llm_provider()
    except ValueError as exc:
        raise SpikeError(str(exc)) from exc
    model_names = _resolve_model_names(config.models, model_client)
    note = None

    if len(pairs) < config.sample_size:
        note = f"Too few turn pairs for requested sample size ({len(pairs)} pairs, sample size {config.sample_size}); generated style report only."
        replay = ReplayResult(rows=[], model_names=model_names)
    else:
        replay = run_replay(
            pairs=pairs,
            profile=profile,
            model_names=model_names,
            model_client=model_client,
            sample_size=config.sample_size,
            example_limit=config.examples,
        )

    output = config.output or _default_output_path()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_html_report(profile=profile, replay=replay, note=note), encoding="utf-8")

    if config.interactive:
        run_interactive_chat(pairs=pairs, profile=profile, config=config, model_client=model_client, model_names=model_names)

    return SpikeResult(parse=parse, messages_for_turns=messages_for_turns, pairs=pairs, profile=profile, replay=replay, output=output)


def run_interactive_chat(pairs: list[TurnPair], profile, config: SpikeConfig, model_client, model_names: list[str] | None = None) -> None:
    retriever = TfidfRetriever(pairs)
    recent_replies: list[str] = []
    primary_model = (model_names or config.models)[0]
    print("Interactive chat started. Press Ctrl+C or enter an empty line to stop.")
    while True:
        user_input = input(f"{config.me}: ").strip()
        if not user_input:
            break
        retrieval = retriever.retrieve(user_input, limit=config.examples)
        prompt_pack = build_prompt_pack(user_input, profile, retrieval, recent_replies)
        try:
            reply = model_client.generate(primary_model, prompt_pack.prompt)
        except Exception as exc:
            reply = str(exc)
        recent_replies.append(reply)
        print(f"{config.target}: {reply}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the EchoChat local KakaoTalk style spike.")
    parser.add_argument("--file", required=True, type=Path)
    parser.add_argument("--me", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument(
        "--ignore-speaker",
        action="append",
        default=list(DEFAULT_IGNORED_SPEAKERS),
        help="Speaker name to ignore before enforcing 1:1 scope. Can be repeated.",
    )
    parser.add_argument("--sample-size", type=int, default=20)
    parser.add_argument("--examples", type=int, default=5)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args(argv)

    config = SpikeConfig(
        file=args.file,
        me=args.me,
        target=args.target,
        models=args.models,
        ignored_speakers=args.ignore_speaker,
        sample_size=args.sample_size,
        examples=args.examples,
        output=args.output,
        interactive=args.interactive,
    )

    try:
        result = run_spike(config)
    except SpikeError as exc:
        parser.exit(2, f"error: {exc}\n")

    print(f"Report written: {result.output}")
    return 0


def _default_output_path() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M")
    return Path("reports") / f"run-{timestamp}.html"


def _filter_ignored_speakers(messages: list, config: SpikeConfig) -> list:
    ignored = {speaker for speaker in config.ignored_speakers if speaker not in {config.me, config.target}}
    if not ignored:
        return messages
    return [message for message in messages if message.speaker not in ignored]


def _speaker_names(messages: list) -> list[str]:
    names: list[str] = []
    for message in messages:
        if message.speaker not in names:
            names.append(message.speaker)
    return names


def _resolve_model_names(config_models: list[str], model_client) -> list[str]:
    provider_defaults = list(getattr(model_client, "default_models", []) or [])
    if provider_defaults and config_models == DEFAULT_MODELS:
        return provider_defaults
    return config_models


if __name__ == "__main__":
    raise SystemExit(main())
