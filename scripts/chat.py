from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from echochat.features.style_profile import build_style_profile
from echochat.evaluation.replay import build_retry_prompt
from echochat.generation.prompt_builder import build_prompt_pack
from echochat.generation.quality_checks import check_reply_quality
from echochat.generation.providers import ModelUnavailable, build_llm_provider
from echochat.kakao_parser import parse_kakao_file
from echochat.retrieval.tfidf import TfidfRetriever
from echochat.turns import SpeakerValidationError, build_turn_pairs


DEFAULT_IGNORED_SPEAKERS = ["플레이봇"]


class ChatError(RuntimeError):
    pass


@dataclass
class ChatConfig:
    file: Path
    me: str
    target: str
    model: str | None = None
    examples: int = 5
    ignored_speakers: list[str] = field(default_factory=lambda: list(DEFAULT_IGNORED_SPEAKERS))
    debug: bool = False
    debug_prompt: bool = False


def run_chat(config: ChatConfig) -> None:
    if not config.file.exists():
        raise ChatError(f"Missing file: {config.file}")

    parse = parse_kakao_file(config.file)
    if not parse.messages:
        sample = "; ".join(parse.diagnostics.unmatched_lines[:5])
        raise ChatError(f"Unsupported or unparseable export. Sample unmatched lines: {sample}")

    messages = _filter_ignored_speakers(parse.messages, config)
    try:
        pairs = build_turn_pairs(messages, me=config.me, target=config.target)
    except SpeakerValidationError as exc:
        raise ChatError(f"{exc}. Available speakers: {', '.join(_speaker_names(messages))}") from exc

    if not pairs:
        raise ChatError("No usable me -> target turn pairs were found for this chat.")

    try:
        provider = build_llm_provider()
    except ValueError as exc:
        raise ChatError(str(exc)) from exc

    model = config.model or _default_model(provider)
    profile = build_style_profile(pairs, target=config.target)
    retriever = TfidfRetriever(pairs)
    recent_replies: list[str] = []
    recent_turns: list[tuple[str, str]] = []

    print(f"EchoChat chat started with provider={provider.name}, model={model}.")
    if config.debug:
        print(
            "[debug] "
            f"messages={len(messages)}, pairs={len(pairs)}, "
            f"target_turns={profile.raw.total_target_turns}, "
            f"median_chars={profile.raw.median_chars}, "
            f"short_reply_ratio={profile.raw.short_reply_ratio:.2f}"
        )
        print(f"[debug] style_brief={profile.brief}")
    print("Enter an empty line or press Ctrl+C to stop.")
    print()

    while True:
        try:
            user_input = input(f"{config.me}: ").strip()
        except KeyboardInterrupt:
            print()
            break

        if not user_input:
            break

        retrieval = retriever.retrieve(user_input, limit=config.examples)
        prompt_pack = build_prompt_pack(
            user_input=user_input,
            profile=profile,
            retrieval=retrieval,
            recent_replies=recent_replies,
            recent_turns=recent_turns,
        )

        if config.debug:
            _print_debug_context(
                prompt_pack=prompt_pack,
                retrieval=retrieval,
                recent_replies=recent_replies,
                provider_name=provider.name,
                model=model,
            )

        if config.debug_prompt:
            print("\n--- prompt ---")
            print(prompt_pack.prompt)
            print("--- end prompt ---\n")

        try:
            reply = provider.generate(model, prompt_pack.prompt)
        except ModelUnavailable as exc:
            print(f"{config.target}: [model unavailable] {exc}")
            continue
        except Exception as exc:
            print(f"{config.target}: [generation failed] {exc}")
            continue

        flags = check_reply_quality(reply, user_input, retrieval.examples, recent_replies, profile)
        if config.debug:
            print(f"[debug] raw_reply={reply!r}")
            print(f"[debug] quality_flags={flags or ['none']}")

        if flags:
            retry_prompt = build_retry_prompt(prompt_pack.prompt, flags)
            if config.debug:
                print(f"[debug] retrying_once_for={flags}")
            try:
                retry_reply = provider.generate(model, retry_prompt)
                retry_flags = check_reply_quality(retry_reply, user_input, retrieval.examples, recent_replies, profile)
                if config.debug:
                    print(f"[debug] retry_raw_reply={retry_reply!r}")
                    print(f"[debug] retry_quality_flags={retry_flags or ['none']}")
                reply = retry_reply
                flags = retry_flags
            except ModelUnavailable as exc:
                if config.debug:
                    print(f"[debug] retry_model_unavailable={exc}")
            except Exception as exc:
                if config.debug:
                    print(f"[debug] retry_generation_failed={exc}")

        recent_replies.append(reply)
        recent_turns.append((config.me, user_input))
        recent_turns.append((config.target, reply))
        print(f"{config.target}: {reply}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chat with an EchoChat target speaker from a KakaoTalk export.")
    parser.add_argument("--file", required=True, type=Path, help="Path to a KakaoTalk .txt export.")
    parser.add_argument("--me", required=True, help="Your speaker name exactly as it appears in the export.")
    parser.add_argument("--target", required=True, help="Target speaker name exactly as it appears in the export.")
    parser.add_argument("--model", help="Override the provider's default model for this chat.")
    parser.add_argument("--examples", type=int, default=5, help="Number of retrieved historical examples to include.")
    parser.add_argument(
        "--ignore-speaker",
        action="append",
        default=list(DEFAULT_IGNORED_SPEAKERS),
        help="Speaker name to ignore before enforcing 1:1 scope. Can be repeated.",
    )
    parser.add_argument("--debug", action="store_true", help="Print provider, retrieval, strategy, and quality debug info.")
    parser.add_argument("--debug-prompt", action="store_true", help="Print prompts before each model call.")
    args = parser.parse_args(argv)

    config = ChatConfig(
        file=args.file,
        me=args.me,
        target=args.target,
        model=args.model,
        examples=args.examples,
        ignored_speakers=args.ignore_speaker,
        debug=args.debug,
        debug_prompt=args.debug_prompt,
    )

    try:
        run_chat(config)
    except ChatError as exc:
        parser.exit(2, f"error: {exc}\n")

    return 0


def _default_model(provider) -> str:
    models = list(getattr(provider, "default_models", []) or [])
    if not models:
        raise ChatError(f"Provider {provider.name} does not define a default model.")
    return models[0]


def _filter_ignored_speakers(messages: list, config: ChatConfig) -> list:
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


def _print_debug_context(prompt_pack, retrieval, recent_replies: list[str], provider_name: str, model: str) -> None:
    print(
        "[debug] "
        f"provider={provider_name}, model={model}, "
        f"input_type={prompt_pack.input_type}, "
        f"strategy={prompt_pack.response_strategy}, "
        f"retrieval_confidence={retrieval.confidence}, "
        f"examples={len(retrieval.examples)}, "
        f"recent_replies={len(recent_replies)}"
    )
    for index, example in enumerate(retrieval.examples[:3], start=1):
        me_text = _single_line(example.pair.me_text)
        target_text = _single_line(example.pair.target_text)
        print(f"[debug] example{index} score={example.score:.2f} me={me_text!r} target={target_text!r}")
    print(f"[debug] prompt_chars={len(prompt_pack.prompt)}")


def _single_line(text: str, limit: int = 100) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 3] + "..."


if __name__ == "__main__":
    raise SystemExit(main())
