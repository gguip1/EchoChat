from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from echochat.features.style_profile import StyleProfile
from echochat.generation.ollama_client import ModelUnavailable
from echochat.generation.prompt_builder import build_prompt_pack
from echochat.generation.quality_checks import check_reply_quality
from echochat.retrieval.base import RetrievedExample
from echochat.retrieval.tfidf import TfidfRetriever
from echochat.turns import TurnPair


class ModelClient(Protocol):
    def generate(self, model: str, prompt: str) -> str:
        ...


@dataclass
class ModelReply:
    text: str
    flags: list[str] = field(default_factory=list)
    available: bool = True
    pull_command: str | None = None


@dataclass
class ReplayRow:
    user_input: str
    actual_target_reply: str
    retrieved_examples: list[RetrievedExample]
    retrieval_confidence: str
    response_strategy: str
    model_replies: dict[str, ModelReply]


@dataclass
class ReplayResult:
    rows: list[ReplayRow]
    model_names: list[str]


def run_replay(
    pairs: list[TurnPair],
    profile: StyleProfile,
    model_names: list[str],
    model_client: ModelClient,
    sample_size: int,
    example_limit: int,
) -> ReplayResult:
    rows: list[ReplayRow] = []
    recent_by_model = {model: [] for model in model_names}

    for index, holdout in enumerate(pairs[:sample_size]):
        retrieval_pairs = pairs[:index] + pairs[index + 1 :]
        retrieval = TfidfRetriever(retrieval_pairs).retrieve(holdout.me_text, limit=example_limit)
        model_replies: dict[str, ModelReply] = {}
        response_strategy = ""

        for model in model_names:
            prompt_pack = build_prompt_pack(
                user_input=holdout.me_text,
                profile=profile,
                retrieval=retrieval,
                recent_replies=recent_by_model[model],
            )
            response_strategy = response_strategy or prompt_pack.response_strategy
            reply = _generate_with_one_retry(
                model=model,
                prompt=prompt_pack.prompt,
                model_client=model_client,
                holdout=holdout,
                retrieval_examples=retrieval.examples,
                recent_replies=recent_by_model[model],
                profile=profile,
            )
            model_replies[model] = reply
            if reply.available and reply.text:
                recent_by_model[model].append(reply.text)

        rows.append(
            ReplayRow(
                user_input=holdout.me_text,
                actual_target_reply=holdout.target_text,
                retrieved_examples=retrieval.examples,
                retrieval_confidence=retrieval.confidence,
                response_strategy=response_strategy,
                model_replies=model_replies,
            )
        )

    return ReplayResult(rows=rows, model_names=model_names)


def _generate_with_one_retry(
    model: str,
    prompt: str,
    model_client: ModelClient,
    holdout: TurnPair,
    retrieval_examples: list[RetrievedExample],
    recent_replies: list[str],
    profile: StyleProfile,
) -> ModelReply:
    try:
        text = model_client.generate(model, prompt)
        flags = check_reply_quality(text, holdout.me_text, retrieval_examples, recent_replies, profile)
        if flags:
            retry_text = model_client.generate(model, build_retry_prompt(prompt, flags))
            retry_flags = check_reply_quality(retry_text, holdout.me_text, retrieval_examples, recent_replies, profile)
            return ModelReply(text=retry_text, flags=retry_flags)
        return ModelReply(text=text, flags=[])
    except ModelUnavailable as exc:
        return ModelReply(text=str(exc), flags=["model_unavailable"], available=False, pull_command=exc.pull_command)


def build_retry_prompt(prompt: str, flags: list[str]) -> str:
    repeated_categories = sorted(
        flag.split(":", 1)[1] for flag in flags if flag.startswith("repeated_marker:")
    )
    correction_lines = [
        "Quality correction:",
        f"- Previous output had quality flags: {', '.join(flags)}.",
    ]
    if repeated_categories:
        correction_lines.append(f"- Avoid repeating marker categories: {', '.join(repeated_categories)}.")
    if "repeated_recent_reply" in flags:
        correction_lines.append("- Do not reuse recent generated replies verbatim.")
    if "copied_evidence_reply" in flags:
        correction_lines.append("- Do not copy any retrieved evidence reply.")
    if "question_back_on_confirmation" in flags:
        correction_lines.append("- Answer confirmation inputs directly instead of asking another question.")
    if "role_inversion_on_status_update" in flags:
        correction_lines.append("- Acknowledge completed status updates; do not say you will perform the completed action.")
    if "unsupported_emoji" in flags:
        correction_lines.append("- Remove emoji unless the evidence strongly supports them.")
    if "formal_korean_reply" in flags:
        correction_lines.append("- Use casual messenger Korean, not formal assistant Korean.")
    if "language_mismatch" in flags:
        correction_lines.append("- Keep the reply in the same natural language as the input.")
    if "length_outlier" in flags:
        correction_lines.append("- Make the retry much shorter.")
    if "assistant_like_reply" in flags:
        correction_lines.append("- Do not mention assistants, AI, or offer explanatory help.")
    correction_lines.append("- Regenerate once and return only the reply text.")
    return "\n\n".join([prompt, "\n".join(correction_lines)])


_build_retry_prompt = build_retry_prompt
