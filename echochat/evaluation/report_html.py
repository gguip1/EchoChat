from __future__ import annotations

from html import escape

from echochat.evaluation.replay import ReplayResult
from echochat.features.style_profile import StyleProfile


def render_html_report(profile: StyleProfile, replay: ReplayResult, note: str | None) -> str:
    sections = [
        "<!doctype html>",
        "<html lang=\"en\">",
        "<head>",
        "<meta charset=\"utf-8\">",
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">",
        "<title>EchoChat Local Spike Report</title>",
        "<style>",
        "body{font-family:Arial,sans-serif;line-height:1.5;margin:32px;color:#202124;background:#f8fafc}",
        "main{max-width:1040px;margin:0 auto;background:white;padding:28px;border:1px solid #d8dee8}",
        "h1,h2{margin-top:0} table{border-collapse:collapse;width:100%;margin:12px 0 24px}",
        "th,td{border:1px solid #d8dee8;padding:8px;vertical-align:top;text-align:left} th{background:#eef2f7}",
        ".flag{color:#9f1239;font-weight:bold}.muted{color:#5f6b7a}.reply{white-space:pre-wrap}",
        "</style>",
        "</head><body><main>",
        "<h1>EchoChat Local Spike Report</h1>",
    ]

    if note:
        sections.append(f"<p class=\"flag\">{escape(note)}</p>")

    sections.extend(_profile_section(profile))
    sections.extend(_replay_section(replay))
    sections.append("</main></body></html>")
    return "\n".join(sections)


def _profile_section(profile: StyleProfile) -> list[str]:
    raw = profile.raw
    marker_rows = "".join(
        f"<tr><td>{escape(category)}</td><td>{frequency:.2f}</td><td>{escape(', '.join(raw.marker_examples.get(category, [])))}</td></tr>"
        for category, frequency in sorted(raw.marker_frequencies.items())
    )
    if not marker_rows:
        marker_rows = "<tr><td colspan=\"3\" class=\"muted\">No marker categories detected.</td></tr>"

    return [
        "<section>",
        "<h2>Style Profile</h2>",
        f"<p>{escape(profile.brief)}</p>",
        "<table>",
        "<tr><th>Metric</th><th>Value</th></tr>",
        f"<tr><td>Target</td><td>{escape(profile.target)}</td></tr>",
        f"<tr><td>Total target turns</td><td>{raw.total_target_turns}</td></tr>",
        f"<tr><td>Median chars</td><td>{raw.median_chars}</td></tr>",
        f"<tr><td>Short reply ratio</td><td>{raw.short_reply_ratio:.2f}</td></tr>",
        f"<tr><td>Question ratio</td><td>{raw.question_ratio:.2f}</td></tr>",
        f"<tr><td>Direct answer ratio</td><td>{raw.direct_answer_ratio:.2f}</td></tr>",
        "</table>",
        "<h3>Marker Categories</h3>",
        "<table><tr><th>Category</th><th>Frequency</th><th>Observed Examples</th></tr>",
        marker_rows,
        "</table>",
        "</section>",
    ]


def _replay_section(replay: ReplayResult) -> list[str]:
    sections = ["<section>", "<h2>Replay Comparison</h2>"]
    if not replay.rows:
        sections.append("<p class=\"muted\">No replay rows were generated.</p>")
        sections.append("</section>")
        return sections

    for index, row in enumerate(replay.rows, start=1):
        sections.append(f"<h3>Replay {index}</h3>")
        sections.append("<table>")
        sections.append(f"<tr><th>User input</th><td class=\"reply\">{escape(row.user_input)}</td></tr>")
        sections.append(f"<tr><th>Actual target reply</th><td class=\"reply\">{escape(row.actual_target_reply)}</td></tr>")
        sections.append(f"<tr><th>Retrieval confidence</th><td>{escape(row.retrieval_confidence)}</td></tr>")
        sections.append(f"<tr><th>Response strategy</th><td>{escape(row.response_strategy)}</td></tr>")
        sections.append(f"<tr><th>Evidence examples</th><td>{_format_examples(row)}</td></tr>")
        for model_name in replay.model_names:
            reply = row.model_replies[model_name]
            flags = ", ".join(reply.flags) if reply.flags else "none"
            pull = f"<br><span class=\"muted\">{escape(reply.pull_command)}</span>" if reply.pull_command else ""
            sections.append(
                f"<tr><th>{escape(model_name)}</th><td class=\"reply\">{escape(reply.text)}"
                f"<br><span class=\"flag\">Quality flags: {escape(flags)}</span>{pull}</td></tr>"
            )
        sections.append("</table>")

    sections.append("</section>")
    return sections


def _format_examples(row) -> str:
    if not row.retrieved_examples:
        return "<span class=\"muted\">No direct examples used.</span>"

    lines = []
    for example in row.retrieved_examples:
        lines.append(
            f"<div><strong>score {example.score:.2f}</strong><br>"
            f"Me: <span class=\"reply\">{escape(example.pair.me_text)}</span><br>"
            f"Target: <span class=\"reply\">{escape(example.pair.target_text)}</span></div>"
        )
    return "".join(lines)
