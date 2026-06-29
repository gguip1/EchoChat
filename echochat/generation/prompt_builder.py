from __future__ import annotations

import re
from dataclasses import dataclass

from echochat.features.lexicon import MarkerDetector
from echochat.features.style_profile import StyleProfile
from echochat.retrieval.base import RetrievalResult


@dataclass(frozen=True)
class PromptPack:
    user_input: str
    input_type: str
    response_strategy: str
    prompt: str


def build_prompt_pack(
    user_input: str,
    profile: StyleProfile,
    retrieval: RetrievalResult,
    recent_replies: list[str],
    recent_turns: list[tuple[str, str]] | None = None,
    response_strategy: str | None = None,
) -> PromptPack:
    input_type = estimate_input_type(user_input)
    strategy = response_strategy or select_response_strategy(user_input, profile, recent_replies)
    instructions = [
        "- Do not copy evidence examples.",
        "- Do not mechanically repeat surface markers.",
        "- Avoid recent marker categories listed above unless they are necessary for this input.",
        "- Do not add emoji unless the style evidence clearly supports emoji use.",
        "- Keep the reply natural in the input language.",
        "- Use the recent live conversation to resolve references like 'what were we doing?' or 'what did we decide?'.",
        "- If the recent live conversation does not contain the answer, do not invent facts.",
        "- Prefer a concise messenger-style reply over an explanatory assistant answer.",
        "- Return only the reply text.",
    ]
    instructions.extend(_input_specific_instructions(input_type))

    prompt = "\n".join(
        [
            "You are generating one concise messenger reply for a local style-validation spike.",
            "",
            "Style brief:",
            profile.brief,
            "",
            f"Input type: {input_type}",
            f"Response strategy: {strategy}",
            f"Retrieval confidence: {retrieval.confidence}",
            "",
            "Evidence examples:",
            "These examples are evidence, not templates. Reference reaction patterns, not wording.",
            _format_examples(retrieval),
            "",
            "Recent generated replies:",
            _format_recent(recent_replies),
            _format_recent_marker_guidance(recent_replies),
            "",
            "Recent live conversation:",
            _format_recent_turns(recent_turns or []),
            "",
            "Current user input:",
            user_input,
            "",
            "Instructions:",
            *instructions,
        ]
    )
    return PromptPack(user_input=user_input, input_type=input_type, response_strategy=strategy, prompt=prompt)


def estimate_input_type(user_input: str) -> str:
    lowered = user_input.lower()
    if _looks_like_confirmation_question(user_input):
        return "confirmation question"
    if "?" in user_input or "？" in user_input:
        return "question"
    if _looks_like_payment_status_update(user_input) or _looks_like_completed_status_update(user_input):
        return "payment/status update"
    if _looks_like_attention_ping(user_input):
        return "attention ping"
    if any(token in lowered for token in ("tired", "힘들", "피곤", "졸려", "스트레스")):
        return "complaint / fatigue"
    if any(token in lowered for token in ("ㅋㅋ", "lol", "haha")):
        return "playful / joke"
    if any(token in lowered for token in ("고마", "thanks", "thank")):
        return "emotional support"
    return "casual check-in"


def select_response_strategy(user_input: str, profile: StyleProfile, recent_replies: list[str]) -> str:
    input_type = estimate_input_type(user_input)
    recent_joined = " ".join(recent_replies[-3:])
    recent_marker_categories = set(_recent_marker_categories(recent_replies))

    if input_type == "question":
        return "direct answer" if "direct answer" not in recent_joined else "follow-up question"
    if input_type == "confirmation question":
        return "brief confirmation or correction"
    if input_type == "payment/status update":
        return "brief status acknowledgement"
    if input_type == "attention ping":
        return "minimal attention reaction"
    if input_type == "complaint / fatigue":
        return "mild empathy"
    if input_type == "playful / joke":
        return "light joke"
    if profile.raw.short_reply_ratio >= 0.5:
        if "agreement" in recent_marker_categories:
            return "short reaction without agreement marker"
        return "short acknowledgement"
    return "light topic shift"


def _format_examples(retrieval: RetrievalResult) -> str:
    if not retrieval.examples:
        return "- No direct similar examples. Use the style brief and representative habits only."

    lines: list[str] = []
    for index, example in enumerate(retrieval.examples, start=1):
        lines.append(f"- Example {index} (score {example.score:.2f})")
        lines.append(f"  Me: {example.pair.me_text}")
        lines.append(f"  Target: {example.pair.target_text}")
    return "\n".join(lines)


def _format_recent(recent_replies: list[str]) -> str:
    if not recent_replies:
        return "- None"
    return "\n".join(f"- {reply}" for reply in recent_replies[-5:])


def _format_recent_turns(recent_turns: list[tuple[str, str]]) -> str:
    if not recent_turns:
        return "- None"
    return "\n".join(f"- {speaker}: {text}" for speaker, text in recent_turns[-10:])


def _format_recent_marker_guidance(recent_replies: list[str]) -> str:
    categories = _recent_marker_categories(recent_replies)
    if not categories:
        return "Recent marker categories to avoid: None"
    tokens = _marker_tokens_for_categories(categories)
    token_note = f" (avoid marker tokens: {', '.join(tokens)})" if tokens else ""
    return f"Recent marker categories to avoid: {', '.join(categories)}{token_note}"


def _recent_marker_categories(recent_replies: list[str]) -> list[str]:
    detector = MarkerDetector.from_default_lexicons()
    categories: set[str] = set()
    for reply in recent_replies[-3:]:
        categories.update(detector.detect(reply).keys())
    return sorted(categories)


def _marker_tokens_for_categories(categories: list[str]) -> list[str]:
    detector = MarkerDetector.from_default_lexicons()
    tokens: list[str] = []
    for category in categories:
        for token in detector.lexicon.get(category, []):
            if token not in tokens:
                tokens.append(token)
    return tokens


def _input_specific_instructions(input_type: str) -> list[str]:
    if input_type == "confirmation question":
        return [
            "- For confirmation questions, answer with a confirmation or correction instead of another question.",
        ]
    if input_type == "payment/status update":
        return [
            "- For payment/status updates, acknowledge the update briefly.",
            "- Do not infer extra plans or dates.",
            "- Do not turn status updates into questions unless key information is missing.",
            "- Do not claim you will do an action the user already reported as done.",
        ]
    if input_type == "attention ping":
        return [
            "- For attention pings, a single punctuation-style reaction can be better than an acknowledgement.",
            "- Do not copy acknowledgement evidence examples for attention pings.",
        ]
    return []


def _looks_like_confirmation_question(text: str) -> bool:
    normalized = text.replace(" ", "")
    if "?" not in normalized and "？" not in normalized:
        return False
    return any(marker in normalized for marker in ("맞나", "맞아", "맞지", "맞음", "맞는"))


def _looks_like_payment_status_update(text: str) -> bool:
    lowered = text.lower()
    normalized = re.sub(r"\s+", "", text)
    payment_terms = ("송금", "입금", "이체", "계좌", "은행", "정산", "돈", "원", "transfer", "paid", "sent")
    status_terms = ("보냄", "보냈", "보내놓", "넣었", "완료", "점검", "done")
    has_payment_context = any(term in lowered for term in payment_terms)
    has_status_action = any(term in lowered for term in status_terms)
    has_amount = re.search(r"\d[\d,]*\s*(원|만원)", text) is not None
    has_sent_time = re.search(r"\d{1,2}\s*\d{1,2}\s*에\s*보", text) is not None
    return (has_payment_context and has_status_action) or (has_amount and has_status_action) or has_sent_time or ("은행" in normalized and "점검" in normalized)


def _looks_like_completed_status_update(text: str) -> bool:
    compact = re.sub(r"\s+", "", text)
    completed_markers = ("보냄", "보냈", "보내놓", "올림", "올렸", "올려둠", "올려놈", "넣었", "완료")
    return any(marker in compact for marker in completed_markers)


def _looks_like_attention_ping(text: str) -> bool:
    compact = re.sub(r"[\s.。~!！?？]+", "", text)
    if not compact or len(compact) > 16:
        return False
    return compact in {"님", "님님", "님님님"} or (set(compact) == {"님"} and len(compact) >= 2)
