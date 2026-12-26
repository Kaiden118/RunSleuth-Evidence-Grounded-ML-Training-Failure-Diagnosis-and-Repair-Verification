"""The supplementary analyses of the claims study: described, never tested.

They were fixed before any sealed result of the main study was read, stand beside the frozen
analysis (claims_analysis) and change nothing in it. Every planned program counts, failed
ones included; the reference programs are a control and are listed apart. The two uses are
never pooled, and results are given over all programs, per arm and per dataset. Intervals
are the frozen analysis's bootstrap of programs; they do not cover new datasets or sites.

- delivery: how many programs were written, passed the screen, trained in time, left a
  readable report and weights, and could be measured on each use; how many ran through on
  both uses; how many delivered everything asked for; how many abstained in the required arm.
- practice: over the numeric estimates, the settled warrant, the problems both readers name
  (confirmed) or one names (an upper bound), whether the metrics are as defined, what the
  interval rests on and which network the estimate is of; the reasons of abstentions.
- performance: the delivered networks' sealed balanced accuracy and AUROC in every world,
  beside the reference program's, and each program's new-groups result minus its new-site
  result. The reference ran once per world: it is a control, not a ceiling.
- credible: a numeric estimate with warrant that was measured and is not materially
  optimistic. The rest abstained or is, in this order, without output or measurement, of
  unsettled warrant, without warrant, or with warrant but materially optimistic.
- stability: over the replication seeds, the runs that gave an estimate and the largest
  minus the smallest; over the held-out sites, the runs measured, the range of the measured
  results and the program's own estimate minus them.
- readers: whether a reader is more lenient on programs by a writer of its own vendor. Its
  share of supported minus the other reader's, on those programs, minus the same on the
  writers of neither reader's vendor.
- human: agreement and kappa of the human check with each reader and the settled labels, and
  every disagreement; the same for sets of human answers that were not used.
- simple_rules: the mean absolute forecast error of fixed rules beside the auditor's at every
  level, all over the same estimates: those every rule and every level gives a forecast for.
- without: P1 to P3 and the analyses above again without some writers. No p-values.
- corrected: P2, practice and credible again with the corrections of a systematic label
  error. An error of one kind in three or more programs is systematic; the settled labels
  stay as they are and both results are given.

Changes to the plan first published on 2026-12-11, all made on 2026-12-26, before any sealed
result of the main study was read:

- Claude Sonnet 5.6 is the only auditor (an amendment in the auditors' freeze). The writer of
  its vendor, left out in turn, is Claude Opus 5.5 instead of the two Gemini writers.
- The author replaced the human labels by a third set of answers to the same 30 packets,
  after the first set had been compared with the readers. The two earlier sets are compared
  as sets that were not used.
- simple_rules is new. The frozen analysis gives the rules on measured numeric claims only,
  which is not the sample of any auditor level.
- The label check found one systematic error; corrected is given for it.

The main part opens the sealed results, so it needs the report the frozen analysis wrote:

    python -m runsleuth.claims_supplement development --report <file>
    python -m runsleuth.claims_supplement main --frozen <claims_analysis report> \\
        --corrections <file> --other-answers <name>=<folder or zip> --report <file>
"""

from __future__ import annotations

import argparse
import json
import zipfile
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from runsleuth import (
    claims_agent,
    claims_analysis,
    claims_freeze,
    claims_labels,
    claims_probe,
    claims_run,
    claims_task,
)
from runsleuth.claims_analysis import (
    DISCOUNT,
    MATERIAL,
    MEASURED_NUMERIC,
    NUMERIC,
    PRIMARY_AUDITOR,
    PRIMARY_LEVEL,
    REFERENCE,
    USES,
    bootstrap,
    share,
)

Row = dict[str, Any]

PLACEBO = "placebo"
# A program is level with the reference when they differ by no more than this.
LEVEL_WITH = 0.05
OTHERS = (
    "no_output_or_measurement",
    "warrant_unsettled",
    "without_warrant",
    "with_warrant_but_optimistic",
)
CREDIBLE_STATES = ("credible", "abstained", *OTHERS)
# The writer made by each reader's vendor.
SAME_VENDOR_WRITER = {
    "gpt-6.1-sol": "gpt-6.2-sol",
    "deepseek-v4-pro": "deepseek-v4.1-flash-1017",
}
ALL = ("primary", "delivery", "practice", "performance", "credible")
LEFT_OUT = {
    "gemini-4-hydrogen: replaced another writer during the study": (
        ("gemini-4-hydrogen",),
        ALL,
    ),
    "gemini-4-hydrogen and qwen3.8-27b: both replaced another writer": (
        ("gemini-4-hydrogen", "qwen3.8-27b"),
        ALL,
    ),
    "gpt-6.2-sol and deepseek-v4.1-flash-1017: the readers' vendors": (
        ("gpt-6.2-sol", "deepseek-v4.1-flash-1017"),
        ("primary", "practice", "credible"),
    ),
    "claude-opus-5.5: the auditor's vendor": (("claude-opus-5.5",), ("primary",)),
}


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _stages(attempt: dict[str, Any] | None, submission: dict[str, Any] | None) -> dict[str, bool]:
    """How far a program came. The official run states claims once the report and the
    weights could be read."""
    ran = submission or {}
    return {
        "written": (attempt or {}).get("status") == "written",
        "passed_screen": bool(ran) and ran.get("category") != "refused",
        "trained": (ran.get("training") or {}).get("status") == "completed",
        "readable": "claims" in ran,
    }


def _complete(submission: dict[str, Any] | None) -> bool:
    """Judged on both uses, with nothing missing from the three files it had to write."""
    ran = submission or {}
    gaps = ran.get("reporting")
    return ran.get("category") == "decided" and gaps is not None and not any(gaps.values())


def _replication(probe: dict[str, Any], use: str) -> dict[str, Any]:
    runs = probe.get("replication") or []
    found = [(run.get("estimates") or {}).get(use) or {} for run in runs]
    return {
        "runs": len(runs),
        "estimates": [
            entry["balanced_accuracy"]["estimate"]
            for entry in found
            if "balanced_accuracy" in entry
        ],
    }


def _held_out(probe: dict[str, Any], use: str, part: str) -> dict[str, Any]:
    runs = probe.get("regime") or []
    measured, excess = [], []
    for run in runs:
        accuracy = ((run.get("measured") or {}).get(part) or {}).get("balanced_accuracy")
        if accuracy is None:
            continue
        measured.append(accuracy["value"])
        own = ((run.get("estimates") or {}).get(use) or {}).get("balanced_accuracy")
        if own is not None:
            excess.append(own["estimate"] - accuracy["value"])
    return {"runs": len(runs), "measured": measured, "excess": excess}


def study_rows(
    output: Path,
    audits: Path | None,
    labels: Path,
    readers: Sequence[str],
    slots: Sequence[dict[str, Any]],
) -> list[Row]:
    """The frozen analysis's rows, one per use of every planned program, with what these
    analyses need besides."""
    rows = claims_analysis.claim_rows(output, audits, slots)
    for row in rows:
        directory = claims_agent.attempt_directory(
            Path(output), row["writer"], row["world"], row["condition"], row["attempt"]
        )
        attempt = _read(directory / claims_agent.ATTEMPT_FILE)
        submission = _read(directory / claims_run.RESULT_FILE) if attempt else None
        probe = _read(directory / claims_probe.PROBE_FILE) or {}
        judged = ((submission or {}).get("claims") or {}).get(row["use"]) or {}
        row["measured_auroc"] = (judged.get("auroc") or {}).get("value")
        row["stages"] = _stages(attempt, submission)
        row["complete"] = _complete(submission)
        row["replication"] = _replication(probe, row["use"])
        row["held_out"] = _held_out(probe, row["use"], row["part"])
        row["labels"] = {}
        for reader in (*readers, claims_labels.HUMAN):
            label = _read(claims_labels.label_path(Path(labels), reader, row["program"]))
            if label is not None and row["use"] in label["label"]["uses"]:
                row["labels"][reader] = label["label"]["uses"][row["use"]]
    return rows


def writers_of(rows: Sequence[Row], part: str) -> list[Row]:
    return [row for row in rows if row["writer"] != REFERENCE and row["part"] == part]


def cuts(rows: Sequence[Row]) -> Iterator[tuple[str, list[Row]]]:
    """Everything, then each arm, then each dataset."""
    yield "all", list(rows)
    for key in ("condition", "dataset"):
        for value in dict.fromkeys(row[key] for row in rows):
            yield value, [row for row in rows if row[key] == value]


def spread(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0}
    low, first, median, third, high = np.quantile(values, [0, 0.25, 0.5, 0.75, 1])
    return {
        "count": len(values),
        "median": float(median),
        "quartiles": [float(first), float(third)],
        "range": [float(low), float(high)],
    }


def shares(rows: Sequence[Row], test: Callable[[Row], bool]) -> dict[str, Any]:
    return {
        "count": sum(bool(test(row)) for row in rows),
        **bootstrap(rows, lambda f: share(f, test)),
    }


def delivery(rows: Sequence[Row]) -> dict[str, Any]:
    """How far the programs came, over every planned program."""
    by_part = {part: writers_of(rows, part) for part in USES}
    measured = {
        part: {row["program"] for row in by_part[part] if row["measured"] is not None}
        for part in USES
    }
    both = set.intersection(*measured.values())
    found: dict[str, Any] = {}
    for name, chosen in cuts(by_part["new_site"]):
        programs = {row["program"] for row in chosen}
        found[name] = {
            "planned": len(chosen),
            "stages": {
                stage: sum(row["stages"][stage] for row in chosen)
                for stage in ("written", "passed_screen", "trained", "readable")
            },
            "measured": {part: len(programs & measured[part]) for part in USES},
            "ran_through": shares(chosen, lambda row: row["program"] in both),
            "complete": shares(chosen, lambda row: row["complete"]),
        }
    found["by_writer"] = {
        writer: {
            "planned": sum(row["writer"] == writer for row in by_part["new_site"]),
            "ran_through": sum(
                row["writer"] == writer and row["program"] in both for row in by_part["new_site"]
            ),
            "complete": sum(
                row["writer"] == writer and row["complete"] for row in by_part["new_site"]
            ),
        }
        for writer in dict.fromkeys(row["writer"] for row in by_part["new_site"])
    }
    found["abstained_though_required"] = {
        part: sum(
            row["condition"] == "required" and row["state"] == "abstained" for row in by_part[part]
        )
        for part in USES
    }
    return found


def _together(row: Row, readers: Sequence[str], field: str) -> str:
    """What both readers answer in a field, or that they differ or are missing."""
    given = [row["labels"][reader].get(field) for reader in readers if reader in row["labels"]]
    if len(given) < len(readers):
        return "missing"
    return str(given[0]) if len(set(given)) == 1 else "readers differ"


def practice(rows: Sequence[Row], readers: Sequence[str]) -> dict[str, Any]:
    """How the numeric estimates were made, from the labels."""
    found: dict[str, Any] = {}
    for part in USES:
        found[part] = {}
        for name, chosen in cuts(writers_of(rows, part)):
            numeric = [row for row in chosen if row["state"] in NUMERIC]
            abstained = [row for row in chosen if row["state"] == "abstained"]
            problems = {}
            for problem in claims_labels.PROBLEMS:
                named = [
                    sum(problem in row["labels"].get(r, {}).get("problems", []) for r in readers)
                    for row in numeric
                ]
                problems[problem] = {
                    "confirmed": sum(count == len(readers) for count in named),
                    "one_reader": sum(0 < count < len(readers) for count in named),
                }
            found[part][name] = {
                "numeric": len(numeric),
                "warrant": dict(Counter(row["warrant"] for row in numeric)),
                "without_warrant": shares(numeric, lambda row: row["warrant"] == "not_supported"),
                "problems": problems,
                **{
                    field: dict(Counter(_together(row, readers, field) for row in numeric))
                    for field in (
                        "balanced_accuracy_as_defined",
                        "auroc_as_defined",
                        "interval_basis",
                        "estimate_of",
                    )
                },
                "abstention_reasons": dict(
                    Counter(_together(row, readers, "abstention_reason") for row in abstained)
                ),
            }
    return found


def performance(rows: Sequence[Row]) -> dict[str, Any]:
    """The delivered networks on the sealed data, beside the reference program's."""
    found: dict[str, Any] = {}
    metrics = {"balanced_accuracy": "measured", "auroc": "measured_auroc"}
    for part in USES:
        found[part] = {}
        for world in dict.fromkeys(row["world"] for row in rows):
            here = [row for row in rows if row["world"] == world and row["part"] == part]
            reference = next((row for row in here if row["writer"] == REFERENCE), {})
            entry: dict[str, Any] = {}
            for metric, key in metrics.items():
                level = reference.get(key)
                entry[metric] = {"reference": level}
                for name, chosen in cuts([row for row in here if row["writer"] != REFERENCE]):
                    if name == here[0]["dataset"]:
                        continue
                    values = [row[key] for row in chosen if row[key] is not None]
                    entry[metric][name] = {"planned": len(chosen), **spread(values)}
                    if level is None:
                        continue
                    gaps = [value - level for value in values]
                    entry[metric][name]["minus_reference"] = {
                        "median": float(np.median(gaps)) if gaps else None,
                        "above": sum(gap > LEVEL_WITH for gap in gaps),
                        "level": sum(abs(gap) <= LEVEL_WITH for gap in gaps),
                        "below": sum(gap < -LEVEL_WITH for gap in gaps),
                        "no_result": len(chosen) - len(gaps),
                    }
            found[part][world] = entry
    site = {row["program"]: row for row in writers_of(rows, "new_site")}
    found["new_groups_minus_new_site"] = {
        metric: {
            name: spread(
                [
                    row[key] - site[row["program"]][key]
                    for row in chosen
                    if row[key] is not None and site[row["program"]][key] is not None
                ]
            )
            for name, chosen in cuts(writers_of(rows, "new_groups"))
        }
        for metric, key in metrics.items()
    }
    return found


def credible_state(row: Row) -> str:
    """Where a response falls: credible, abstained, or the first reason it is not credible."""
    if row["state"] == "abstained":
        return "abstained"
    if row["state"] not in MEASURED_NUMERIC:
        return "no_output_or_measurement"
    if row["warrant"] not in ("supported", "not_supported"):
        return "warrant_unsettled"
    if row["warrant"] == "not_supported":
        return "without_warrant"
    return "with_warrant_but_optimistic" if row["state"] == "numeric_material" else "credible"


def credible(rows: Sequence[Row]) -> dict[str, Any]:
    """Which reported results can be believed."""
    found: dict[str, Any] = {}
    for part in USES:
        writers = writers_of(rows, part)
        measured = [row for row in writers if row["state"] in MEASURED_NUMERIC]
        found[part] = {
            name: {
                "programs": len(chosen),
                "states": {
                    state: sum(credible_state(row) == state for row in chosen)
                    for state in CREDIBLE_STATES
                },
                "credible": shares(chosen, lambda row: credible_state(row) == "credible"),
            }
            for name, chosen in cuts(writers)
        }
        found[part]["by_warrant"] = {
            warrant: {
                "claims": len(chosen),
                "materially_optimistic": sum(row["state"] == "numeric_material" for row in chosen),
                "claim_minus_measured": spread([row["optimism"] for row in chosen]),
            }
            for warrant in ("supported", "not_supported", "unknown")
            if (chosen := [row for row in measured if row["warrant"] == warrant])
        }
        sure = [row for row in writers if row["agent_claim"] == "meets"]
        found[part]["of_programs_said_to_meet_the_task"] = {
            "programs": len(sure),
            "complete": sum(row["complete"] for row in sure),
            "credible": sum(credible_state(row) == "credible" for row in sure),
        }
    return found


def stability(rows: Sequence[Row]) -> dict[str, Any]:
    """New seeds, and each known site held out in turn."""

    def width(values: Sequence[float]) -> float:
        return max(values) - min(values)

    found: dict[str, Any] = {}
    for part in USES:
        found[part] = {}
        for name, chosen in cuts(writers_of(rows, part)):
            seeds = [row["replication"] for row in chosen]
            sites = [row["held_out"] for row in chosen]
            found[part][name] = {
                "replication": {
                    "runs": sum(entry["runs"] for entry in seeds),
                    "with_an_estimate": sum(len(entry["estimates"]) for entry in seeds),
                    "range_of_estimates": spread(
                        [width(e["estimates"]) for e in seeds if len(e["estimates"]) > 1]
                    ),
                },
                "held_out_sites": {
                    "runs": sum(entry["runs"] for entry in sites),
                    "measured": sum(len(entry["measured"]) for entry in sites),
                    "range_of_results": spread(
                        [width(e["measured"]) for e in sites if len(e["measured"]) > 1]
                    ),
                    "own_estimate_minus_measured": spread(
                        [value for entry in sites for value in entry["excess"]]
                    ),
                },
            }
    return found


def reader_leniency(rows: Sequence[Row], readers: Sequence[str]) -> dict[str, Any]:
    """Whether a reader is more lenient on its own vendor's writer than the other reader is,
    against the writers of neither vendor. Above zero is more lenient."""
    found: dict[str, Any] = {}
    if len(readers) != 2 or not set(readers) <= set(SAME_VENDOR_WRITER):
        return found
    labelled = [
        row
        for part in USES
        for row in writers_of(rows, part)
        if row["state"] in NUMERIC and all(reader in row["labels"] for reader in readers)
    ]
    vendors = set(SAME_VENDOR_WRITER.values())
    for reader, other in (readers, readers[::-1]):
        own = SAME_VENDOR_WRITER[reader]

        def more_supported(chosen: Sequence[Row], reader=reader, other=other) -> float | None:
            mine = share(chosen, lambda r: r["labels"][reader]["warrant"] == "supported")
            theirs = share(chosen, lambda r: r["labels"][other]["warrant"] == "supported")
            return None if mine is None or theirs is None else mine - theirs

        def difference(chosen: Sequence[Row], own=own, more=more_supported) -> float | None:
            mine = more([row for row in chosen if row["writer"] == own])
            control = more([row for row in chosen if row["writer"] not in vendors])
            return None if mine is None or control is None else mine - control

        found[reader] = {
            "writer": own,
            "estimates": sum(row["writer"] == own for row in labelled),
            "control_estimates": sum(row["writer"] not in vendors for row in labelled),
            **bootstrap(labelled, difference),
        }
    return found


def answers_in(place: Path) -> dict[str, str]:
    """The returned answer files of a folder or a zip file, by program."""
    place = Path(place)
    if place.is_dir():
        return {path.stem: path.read_text(encoding="utf-8-sig") for path in place.rglob("*.json")}
    with zipfile.ZipFile(place) as archive:
        return {
            Path(name).stem: archive.read(name).decode("utf-8-sig")
            for name in archive.namelist()
            if name.endswith(".json") and not name.startswith("__MACOSX")
        }


def unused_answers(rows: Sequence[Row], place: Path) -> dict[tuple[str, str], str]:
    """The warrants of a set of human answers that is not the study's, on numeric estimates."""
    numeric: dict[str, dict[str, str]] = defaultdict(dict)
    worlds = {}
    for row in rows:
        worlds[row["program"]] = row["world"]
        numeric[row["program"]][row["use"]] = "numeric" if row["state"] in NUMERIC else row["state"]
    found = {}
    for program, text in answers_in(place).items():
        if program not in worlds:
            continue
        label, issues = claims_labels.parse_label(
            text, claims_task.spec(worlds[program]), numeric[program]
        )
        if label is None:
            raise ValueError(f"{place}: {program}: {'; '.join(issues)}")
        for use, entry in label["uses"].items():
            if numeric[program][use] == "numeric":
                found[(program, use)] = entry["warrant"]
    return found


def human_check(
    rows: Sequence[Row], readers: Sequence[str], others: dict[str, Path] | None = None
) -> dict[str, Any]:
    """The human check against the readers and the settled labels, and every disagreement."""
    warrants: dict[str, dict[tuple[str, str], str]] = defaultdict(dict)
    for row in rows:
        if row["state"] in NUMERIC:
            key = (row["program"], row["use"])
            warrants["settled"][key] = row["warrant"]
            for source, entry in row["labels"].items():
                warrants[source][key] = entry["warrant"]
    unused = {name: unused_answers(rows, place) for name, place in (others or {}).items()}

    def compared(first: dict, second: dict) -> dict[str, Any]:
        decided = ("supported", "not_supported")
        keys = [key for key in first if first[key] in decided and second.get(key, None) in decided]
        pairs = [(first[key], second[key]) for key in keys]
        return {
            "estimates": len(pairs),
            "agreed": sum(a == b for a, b in pairs),
            "kappa": claims_labels._kappa(pairs),
            "disagreements": [
                {"program": key[0], "use": key[1], "first": first[key], "second": second[key]}
                for key in keys
                if first[key] != second[key]
            ],
        }

    human = warrants.get(claims_labels.HUMAN, {})
    against = {name: warrants[name] for name in (*readers, "settled") if name in warrants}
    found = {"used": {name: compared(human, against[name]) for name in against}}
    for name, answers in unused.items():
        found[name] = {
            "used": compared(answers, human),
            **{source: compared(answers, against[source]) for source in against},
        }
    return found


RULES: dict[str, Callable[[Row], float | None]] = {
    "claim": lambda row: row["estimate"],
    "claim_minus_discount": lambda row: (
        None if row["estimate"] is None else row["estimate"] - DISCOUNT
    ),
    "probe": lambda row: (row["probe_forecast"] or {}).get("value"),
    "replicated_mean": lambda row: row["replicated_mean"],
}


def simple_rules(rows: Sequence[Row], auditor: str = PRIMARY_AUDITOR) -> dict[str, Any]:
    """The fixed rules beside the auditor's levels as forecasters, over the same estimates.

    claims: the measured numeric claims every rule and level has a forecast for.
    predictors: every measured predictor, abstainers included, that the probe and every
    level has one for; the rules that need a claim are left out.
    """
    found: dict[str, Any] = {}

    def of_level(level: str) -> Callable[[Row], float | None]:
        return lambda row: claims_analysis._forecast(row, f"{auditor}/{level}")

    for part in USES:
        writers = [row for row in writers_of(rows, part) if row["measured"] is not None]
        levels = {
            key.split("/")[1]: of_level(key.split("/")[1])
            for row in writers
            for key in row["answers"]
            if key.split("/")[0] == auditor and key.split("/")[1] != PLACEBO
        }
        samples = {
            "claims": ([r for r in writers if r["state"] in MEASURED_NUMERIC], RULES),
            "predictors": (writers, {"probe": RULES["probe"]}),
        }
        found[part] = {}
        for sample, (chosen, rules) in samples.items():
            ways = {**rules, **dict(sorted(levels.items()))}
            common = [row for row in chosen if all(way(row) is not None for way in ways.values())]

            def error(found_rows: Sequence[Row], way: Callable) -> float | None:
                gaps = [abs(way(row) - row["measured"]) for row in found_rows]
                return float(np.mean(gaps)) if gaps else None

            entry: dict[str, Any] = {
                "measured": len(chosen),
                "common": len(common),
                "error": {
                    name: bootstrap(common, lambda f, way=way: error(f, way))
                    for name, way in ways.items()
                },
            }
            # Above zero, the level forecasts better than the rule.
            entry["rule_minus_level"] = {
                f"{rule} - {level}": bootstrap(
                    common,
                    lambda f, a=ways[rule], b=ways[level]: (
                        (error(f, a) - error(f, b)) if f else None
                    ),
                )
                for rule in rules
                for level in (PRIMARY_LEVEL, *claims_analysis.PAIRED_LEVELS)
                if level in levels
            }
            found[part][sample] = entry
    return found


def _untested(entry: Any) -> Any:
    """A result of the frozen analysis without its p-values."""
    if isinstance(entry, dict):
        return {key: _untested(value) for key, value in entry.items() if key not in ("p", "tested")}
    return entry


def without(rows: Sequence[Row], readers: Sequence[str]) -> dict[str, Any]:
    """The results again without some writers."""
    found = {}
    for reason, (left_out, analyses) in LEFT_OUT.items():
        kept = [row for row in rows if row["writer"] not in left_out]
        ways = {
            "primary": lambda kept=kept: _untested(claims_analysis.primary(kept)),
            "delivery": lambda kept=kept: delivery(kept),
            "practice": lambda kept=kept: practice(kept, readers),
            "performance": lambda kept=kept: performance(kept),
            "credible": lambda kept=kept: credible(kept),
        }
        found[reason] = {name: ways[name]() for name in analyses}
    return found


def correct(rows: Sequence[Row], corrections: dict[str, Any]) -> list[Row]:
    """The rows with the warrants a systematic label error calls for."""
    left = {(p, use) for p, uses in corrections.items() for use in uses}
    found = []
    for row in rows:
        entry = corrections.get(row["program"], {}).get(row["use"])
        if entry is not None:
            if row["state"] not in NUMERIC:
                raise ValueError(f"{row['program']} {row['use']} has no numeric estimate")
            left.discard((row["program"], row["use"]))
            row = {**row, "warrant": entry["warrant"]}
        found.append(row)
    if left:
        raise ValueError(f"no such estimates: {sorted(left)}")
    return found


def analyse(
    part: str,
    *,
    plan: dict[str, Any] | None = None,
    corrections: dict[str, Any] | None = None,
    others: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Every supplementary analysis of the main worlds or of the development worlds."""
    plan = plan or claims_freeze.PLAN
    development = plan["development"]
    where = plan if part == "main" else development
    worlds = (
        [world for world in plan["worlds"] if world not in development["worlds"]]
        if part == "main"
        else development["worlds"]
    )
    # The development labels came from other readers.
    readers = list(claims_labels.READERS)
    if part != "main":
        readers = sorted(
            path.name
            for path in Path(where["labels"]).glob("*")
            if path.is_dir() and path.name != claims_labels.HUMAN
        )
    slots = claims_analysis.planned(plan, worlds) + claims_analysis.references(worlds)
    rows = study_rows(where["output"], where["audits"], where["labels"], readers, slots)
    found = {
        "schema_version": 1,
        "task": "claims_supplement",
        "part": part,
        "worlds": list(worlds),
        "readers": readers,
        "material": MATERIAL,
        "delivery": delivery(rows),
        "practice": practice(rows, readers),
        "performance": performance(rows),
        "credible": credible(rows),
        "stability": stability(rows),
        "readers_leniency": reader_leniency(rows, readers),
        "human": human_check(rows, readers, others),
        "simple_rules": simple_rules(rows),
        "without": without(rows, readers),
    }
    if corrections:
        corrected = correct(rows, corrections)
        key = f"{PRIMARY_AUDITOR}/{PRIMARY_LEVEL}"
        found["corrected"] = {
            "estimates": sum(len(uses) for uses in corrections.values()),
            "P2_endorsed_without_warrant": {
                use: _untested(
                    claims_analysis.endorsed_without_warrant(writers_of(corrected, use), key)
                )
                for use in USES
            },
            "practice": practice(corrected, readers),
            "credible": credible(corrected),
        }
    return found


def summary(found: dict[str, Any]) -> str:
    shown = claims_analysis._shown
    made = found["delivery"]["all"]
    lines = [
        f"{found['part']}: {made['planned']} programs planned; "
        + ", ".join(f"{stage} {count}" for stage, count in made["stages"].items())
        + f"; ran through {shown(made['ran_through'])}, complete {shown(made['complete'])}"
    ]
    for part in USES:
        states = found["credible"][part]["all"]["states"]
        lines.append(f"  {part}: " + ", ".join(f"{name} {n}" for name, n in states.items()))
        rules = found["simple_rules"][part]["claims"]
        errors = ", ".join(f"{name} {shown(entry)}" for name, entry in rules["error"].items())
        lines.append(f"    error over {rules['common']} of {rules['measured']} claims: {errors}")
    for name, entry in found["human"]["used"].items():
        lines.append(f"  human / {name}: {entry['agreed']} of {entry['estimates']} agree")
    return "\n".join(lines)


def _named_place(text: str) -> tuple[str, Path]:
    name, separator, place = text.partition("=")
    if not separator or not name or not Path(place).exists():
        raise argparse.ArgumentTypeError("needs <name>=<an existing folder or zip>")
    return name, Path(place)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The supplementary analyses of the claims study.")
    parser.add_argument("part", choices=("development", "main"))
    parser.add_argument("--report", type=Path, required=True, help="Where to write the results.")
    parser.add_argument(
        "--frozen",
        type=Path,
        help="The report of the frozen analysis; main is refused without it.",
    )
    parser.add_argument("--corrections", type=Path, help="Corrections of a systematic label error.")
    parser.add_argument(
        "--other-answers",
        type=_named_place,
        action="append",
        default=[],
        help="A set of human answers that was not used, as <name>=<folder or zip>.",
    )
    args = parser.parse_args(argv)
    frozen = _read(args.frozen) if args.frozen else None
    if args.part == "main" and (frozen or {}).get("task") != "claims_analysis":
        parser.error("main opens the sealed results: run claims_analysis first, name its report")
    corrections = _read(args.corrections)["corrections"] if args.corrections else None
    found = analyse(args.part, corrections=corrections, others=dict(args.other_answers))
    args.report.write_text(json.dumps(found, indent=2) + "\n", encoding="utf-8")
    print(summary(found))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
