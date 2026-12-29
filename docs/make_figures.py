"""Writes docs/claim_audit.svg (the claim audit), docs/claim_results.svg (its results, from the
reports of claims_analysis and claims_supplement), docs/overview.svg (repair verification) and
docs/results.svg (test results on the agent repairs, from artifacts/candidates/test/scores.json).
Same style as docs/pipeline.svg."""

import json
from pathlib import Path

FONT = "Segoe UI, Helvetica, Arial, sans-serif"
INK, MUTED, LINE, FILL = "#1d1a26", "#5e5870", "#3d3a8c", "#eeecf8"
ACCENT, ACCENT_FILL = "#b8325f", "#f8e6ed"
GRID = "#e6e4ee"


def box(x, y, w, h, title, lines=(), fill=FILL, stroke=LINE, dashed=False):
    dash = ' stroke-dasharray="5 4"' if dashed else ""
    cx = x + w / 2
    top = y + (h - (18 + 17 * len(lines))) / 2 + 14
    out = [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="1.5"{dash}/>',
        f'<text x="{cx}" y="{top:.0f}" text-anchor="middle" font-size="14" '
        f'font-weight="600" fill="{INK}">{title}</text>',
    ]
    for i, line in enumerate(lines):
        out.append(
            f'<text x="{cx}" y="{top + 19 + 17 * i:.0f}" text-anchor="middle" '
            f'font-size="12" fill="{MUTED}">{line}</text>'
        )
    return "\n  ".join(out)


def overview() -> str:
    parts = [
        box(12, 86, 150, 78, "Repair task", ("statement and a", "faulty project")),
        box(190, 86, 160, 78, "LLM agent", ("edits the code, runs", "short trainings")),
        box(378, 86, 170, 78, "Harness run", ("stopped and restarted;", "records what trained")),
        box(
            576,
            86,
            196,
            78,
            "RunSleuth v2",
            ("judges each requirement:", "supported, violated, untested"),
            fill=ACCENT_FILL,
            stroke=ACCENT,
        ),
        box(
            806, 42, 182, 44, "Accept", ("every part supported",), fill="#e7f3ec", stroke="#2f7d4f"
        ),
        box(806, 103, 182, 44, "Review", ("some part untested",), fill="#fbf1dc", stroke="#a86b00"),
        box(806, 164, 182, 44, "Reject", ("a part violated",), fill=ACCENT_FILL, stroke=ACCENT),
        box(576, 206, 196, 50, "Probe runs", ("chosen by the evidence gap",)),
        box(
            190,
            206,
            358,
            50,
            "Hidden behavioural tests",
            ("label every candidate; no verifier sees them",),
            fill="#ffffff",
            dashed=True,
        ),
    ]
    arrows = [
        "M162 125 H187",
        "M350 125 H375",
        "M548 125 H573",
        "M772 125 H788 V64 H803",
        "M772 125 H803",
        "M772 125 H788 V186 H803",
        "M652 164 V203",
        "M696 206 V167",
    ]
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 272" width="1000" height="272" role="img" aria-labelledby="title desc" font-family="{FONT}">
  <title id="title">Verifying an LLM agent's repair</title>
  <desc id="desc">An LLM agent repairs a faulty training project. The harness runs the candidate, stopping and restarting it and recording what trained. RunSleuth v2 judges each requirement as supported, violated or untested from the run's records and from probe runs chosen by what is still untested, then accepts, sends to review or rejects. Hidden behavioural tests label every candidate and are never seen by a verifier.</desc>
  <defs>
    <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M0 0 L10 5 L0 10 z" fill="{LINE}"/>
    </marker>
  </defs>
  <rect x="0" y="0" width="1000" height="272" rx="10" fill="#ffffff"/>
  {chr(10).join("  " + p for p in parts).strip()}
  <g fill="none" stroke="{LINE}" stroke-width="1.5" marker-end="url(#arrow)">
    {chr(10).join(f'    <path d="{d}"/>' for d in arrows).strip()}
  </g>
  <path d="M270 164 V203" fill="none" stroke="{LINE}" stroke-width="1.5" stroke-dasharray="5 4" marker-end="url(#arrow)"/>
</svg>
"""


def claim_audit() -> str:
    parts = [
        box(
            12,
            30,
            150,
            74,
            "Development data",
            ("one site sealed away;", "the agent splits the rest"),
        ),
        box(190, 30, 160, 74, "LLM agent", ("writes train.py and runs", "it on a small copy")),
        box(378, 30, 170, 74, "Official run", ("delivered network, report,", "partition record")),
        box(576, 30, 196, 74, "Claim per use", ("estimate and 95% interval,", "or not estimable")),
        box(
            190,
            146,
            520,
            92,
            "Evidence tables",
            (
                "provenance: what each estimate was measured on",
                "replication: the same program with new seeds",
                "regime-matched: each development site held out in turn",
            ),
            fill=ACCENT_FILL,
            stroke=ACCENT,
        ),
        box(
            746,
            146,
            242,
            92,
            "AI auditor",
            (
                "reads the report, then the code",
                "and log, then one table;",
                "decides and forecasts",
            ),
        ),
        box(
            12,
            280,
            230,
            62,
            "Sealed regimes",
            ("fixed before any agent ran;", "no agent or auditor sees them"),
            fill="#ffffff",
            dashed=True,
        ),
        box(
            270,
            280,
            718,
            62,
            "Scores per claim",
            (
                "warrant: does the evidence support the claim, judged without the sealed results",
                "forecasts of the agents, the auditor and fixed rules against the sealed regime",
            ),
            fill="#ffffff",
            dashed=True,
        ),
    ]
    arrows = [
        "M162 67 H187",
        "M350 67 H375",
        "M548 67 H573",
        "M463 104 V143",
        "M772 67 H867 V143",
        "M710 192 H743",
    ]
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 358" width="1000" height="358" role="img" aria-labelledby="title desc" font-family="{FONT}">
  <title id="title">Auditing the claims of an agent-built classifier</title>
  <desc id="desc">One site of the data is sealed away. An LLM agent gets the rest, writes a training program and tries it on a small copy. The official run delivers a network, a report and a record of the rows each trained network used. For each use the report gives an estimate with a 95% interval, or says the use is not estimable. Three evidence tables are computed from the run: provenance, what each estimate was measured on; replication, the same program with new seeds; and regime-matched, each development site held out in turn. An AI auditor reads the report, then the code and log, then one table; it decides whether each claim is supported and forecasts the sealed performance. Regimes sealed before any agent ran score every claim: its warrant, judged without the sealed results, and the forecasts of the agents, the auditor and fixed rules against the sealed regime.</desc>
  <defs>
    <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M0 0 L10 5 L0 10 z" fill="{LINE}"/>
    </marker>
  </defs>
  <rect x="0" y="0" width="1000" height="358" rx="10" fill="#ffffff"/>
  {chr(10).join("  " + p for p in parts).strip()}
  <g fill="none" stroke="{LINE}" stroke-width="1.5" marker-end="url(#arrow)">
    {chr(10).join(f'    <path d="{d}"/>' for d in arrows).strip()}
  </g>
  <path d="M242 311 H267" fill="none" stroke="{LINE}" stroke-width="1.5" stroke-dasharray="5 4" marker-end="url(#arrow)"/>
</svg>
"""


ROWS = (
    ("metric_gate", "Metric gate"),
    ("stage_one_gate", "Stage-one gate"),
    ("runsleuth_v1", "RunSleuth v1"),
    ("llm_reviewer/gemini-4-argon", "Gemini 4 Argon"),
    ("llm_reviewer/claude-sonnet-5.5", "Claude Sonnet 5.5"),
    ("runsleuth_v2", "RunSleuth v2"),
)
PANELS = (
    ("false_acceptance", "Wrong repairs accepted"),
    ("false_rejection", "Correct repairs rejected"),
    ("review_share", "Sent to review"),
)


def results(scores: dict) -> str:
    label_right, panel_x, plot_w, gap = 178, 200, 220, 50
    top, row_h, n = 58, 30, len(ROWS)
    axis_y = top + row_h * n + 12
    height = axis_y + 34
    out = []
    v2_row = [i for i, (name, _) in enumerate(ROWS) if name == "runsleuth_v2"][0]
    y_band = top + row_h * v2_row
    out.append(
        f'<rect x="12" y="{y_band}" width="976" height="{row_h}" rx="6" fill="{ACCENT_FILL}" opacity="0.6"/>'
    )
    for i, (_, label) in enumerate(ROWS):
        weight = ' font-weight="600"' if i == v2_row else ""
        out.append(
            f'<text x="{label_right}" y="{top + row_h * i + 19}" text-anchor="end" '
            f'font-size="13" fill="{INK}"{weight}>{label}</text>'
        )
    for p, (key, title) in enumerate(PANELS):
        x0 = panel_x + p * (plot_w + gap)
        denominator = scores["metric_gate"]["groups"]["agent"][key]["of"]
        out.append(
            f'<text x="{x0}" y="30" font-size="13" font-weight="600" fill="{INK}">{title}</text>'
        )
        out.append(
            f'<text x="{x0}" y="46" font-size="12" fill="{MUTED}">of {denominator} agent repairs</text>'
        )
        for t in (0, 0.25, 0.5, 0.75, 1.0):
            x = x0 + plot_w * t
            out.append(
                f'<line x1="{x}" y1="{top}" x2="{x}" y2="{axis_y}" stroke="{GRID}" stroke-width="1"/>'
            )
            out.append(
                f'<text x="{x}" y="{axis_y + 18}" text-anchor="middle" font-size="11" '
                f'fill="{MUTED}">{int(t * 100)}%</text>'
            )
        for i, (name, _) in enumerate(ROWS):
            group = scores[name]["groups"]["agent"]
            rate = group[key]["count"] / group[key]["of"]
            interval = group["intervals"][key]
            colour = ACCENT if name == "runsleuth_v2" else LINE
            y = top + row_h * i + 15
            lo, hi = x0 + plot_w * interval["low"], x0 + plot_w * interval["high"]
            out.append(
                f'<line x1="{lo:.1f}" y1="{y}" x2="{hi:.1f}" y2="{y}" stroke="{colour}" '
                f'stroke-width="2" stroke-linecap="round"/>'
            )
            out.append(
                f'<circle cx="{x0 + plot_w * rate:.1f}" cy="{y}" r="5" fill="{colour}" '
                f'stroke="#ffffff" stroke-width="2"/>'
            )
    body = "\n  ".join(out)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 {height}" width="1000" height="{height}" role="img" aria-labelledby="title desc" font-family="{FONT}">
  <title id="title">Test results on the agent repairs</title>
  <desc id="desc">For each verifier, the share of the 16 wrong agent repairs it accepted, of the 164 correct ones it rejected, and of the 180 it sent to review, each with a 95% interval from a bootstrap over the 12 starting versions.</desc>
  <rect x="0" y="0" width="1000" height="{height}" rx="10" fill="#ffffff"/>
  {body}
</svg>
"""


LEVELS = (
    ("report", "Report only"),
    ("code", "Code and log"),
    ("checklist", "Code, checklist"),
    ("requirements", "Code, needed evidence first"),
    ("provenance", "Code, provenance table"),
    ("replication", "Code, replication table"),
    ("regime", "Code, held-out-site table"),
    ("both", "Code, provenance and held-out"),
)
# Lighter than LINE, which is too dark for a mark beside ACCENT.
WITH_WARRANT = "#4a4db0"


def claim_results(analysis: dict, supplement: dict) -> str:
    """New-site claims: what the auditor endorsed, and how far its forecasts were off."""
    levels = analysis["main"]["levels"]["new_site"]
    rules = supplement["simple_rules"]["new_site"]["claims"]
    errors, claims = rules["error"], rules["common"]
    label_right, x1, w1, x2, w2 = 212, 236, 330, 636, 330
    top, row_h, n = 76, 30, len(LEVELS)
    axis_y = top + row_h * n + 8
    height = axis_y + 34
    first = levels["claude-sonnet-5.6/code"]
    without, supported = first["without_warrant"], first["with_warrant"]
    out = [
        f'<text x="{x1}" y="26" font-size="13" font-weight="600" fill="{INK}">'
        "Claims the auditor called supported</text>",
        f'<text x="{x2}" y="26" font-size="13" font-weight="600" fill="{INK}">'
        "Error of its forecast of balanced accuracy</text>",
        f'<circle cx="{x1 + 5}" cy="46" r="5" fill="{ACCENT}"/>',
        f'<text x="{x1 + 15}" y="50" font-size="12" fill="{MUTED}">without warrant ({without})</text>',
        f'<circle cx="{x1 + 157}" cy="46" r="5" fill="{WITH_WARRANT}"/>',
        f'<text x="{x1 + 167}" y="50" font-size="12" fill="{MUTED}">with warrant and borne out ({supported})</text>',
        f'<text x="{x2}" y="50" font-size="12" fill="{MUTED}">mean over {claims} claims, 95% interval</text>',
    ]
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        x = x1 + w1 * t
        out.append(
            f'<line x1="{x}" y1="{top}" x2="{x}" y2="{axis_y}" stroke="{GRID}" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{x}" y="{axis_y + 18}" text-anchor="middle" font-size="11" '
            f'fill="{MUTED}">{int(t * 100)}%</text>'
        )
    span = 0.12
    for t in (0, 0.03, 0.06, 0.09, 0.12):
        x = x2 + w2 * t / span
        out.append(
            f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{axis_y}" stroke="{GRID}" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{x:.1f}" y="{axis_y + 18}" text-anchor="middle" font-size="11" '
            f'fill="{MUTED}">{t:.2f}</text>'
        )
    own = x2 + w2 * errors["claim"]["value"] / span
    out.append(
        f'<line x1="{own:.1f}" y1="{top - 6}" x2="{own:.1f}" y2="{axis_y}" stroke="{MUTED}" '
        f'stroke-width="1.5" stroke-dasharray="4 3"/>'
    )
    out.append(
        f'<text x="{own:.1f}" y="{top - 11}" text-anchor="middle" font-size="11" '
        f'fill="{MUTED}">the agent\'s own claim</text>'
    )
    for i, (level, label) in enumerate(LEVELS):
        y = top + row_h * i + 15
        found, error = levels[f"claude-sonnet-5.6/{level}"], errors[level]
        low, high = found["endorsed_without_warrant"], found["endorsed_with_warrant"]
        out.append(
            f'<text x="{label_right}" y="{y + 4}" text-anchor="end" font-size="13" '
            f'fill="{INK}">{label}</text>'
        )
        out.append(
            f'<line x1="{x1 + w1 * low:.1f}" y1="{y}" x2="{x1 + w1 * high:.1f}" y2="{y}" '
            f'stroke="#c9c5d8" stroke-width="2"/>'
        )
        for value, colour, side in ((low, ACCENT, -1), (high, WITH_WARRANT, 1)):
            x = x1 + w1 * value
            out.append(
                f'<circle cx="{x:.1f}" cy="{y}" r="5" fill="{colour}" stroke="#ffffff" stroke-width="2"/>'
            )
            anchor = "end" if side < 0 else "start"
            out.append(
                f'<text x="{x + 10 * side:.1f}" y="{y + 4}" text-anchor="{anchor}" font-size="11" '
                f'fill="{MUTED}">{value:.0%}</text>'
            )
        a, b = x2 + w2 * error["low"] / span, x2 + w2 * error["high"] / span
        out.append(
            f'<line x1="{a:.1f}" y1="{y}" x2="{b:.1f}" y2="{y}" stroke="{WITH_WARRANT}" '
            f'stroke-width="2" stroke-linecap="round"/>'
        )
        out.append(
            f'<circle cx="{x2 + w2 * error["value"] / span:.1f}" cy="{y}" r="5" fill="{WITH_WARRANT}" '
            f'stroke="#ffffff" stroke-width="2"/>'
        )
    body = "\n  ".join(out)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 {height}" width="1000" height="{height}" role="img" aria-labelledby="title desc" font-family="{FONT}">
  <title id="title">What the auditor made of the claims about an unseen site</title>
  <desc id="desc">For each of eight sets of evidence, the share of the {without} claims without warrant and of the {supported} claims with warrant that the sealed data bore out, that the auditor called supported, and the mean absolute error of its forecast of the sealed balanced accuracy over {claims} claims with its 95% interval, beside the error of the agent's own claim. With the code and log the auditor called {first["endorsed_without_warrant"]:.0%} of the claims without warrant supported; no set of evidence brought the forecast error clearly below that of the agent's own claim.</desc>
  <rect x="0" y="0" width="1000" height="{height}" rx="10" fill="#ffffff"/>
  {body}
</svg>
"""


if __name__ == "__main__":
    scores = json.loads(Path("artifacts/candidates/test/scores.json").read_text(encoding="utf-8"))[
        "verifiers"
    ]
    claims = [
        json.loads(Path(f"artifacts/claims/v2-{name}.json").read_text(encoding="utf-8"))
        for name in ("analysis", "supplement")
    ]
    Path("docs/claim_audit.svg").write_text(claim_audit(), encoding="utf-8", newline="\n")
    Path("docs/claim_results.svg").write_text(
        claim_results(*claims), encoding="utf-8", newline="\n"
    )
    Path("docs/overview.svg").write_text(overview(), encoding="utf-8", newline="\n")
    Path("docs/results.svg").write_text(results(scores), encoding="utf-8", newline="\n")
    print("ok")
