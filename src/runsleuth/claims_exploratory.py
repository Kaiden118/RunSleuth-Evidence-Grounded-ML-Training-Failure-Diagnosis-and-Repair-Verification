"""The exploratory analyses of the claims study.

They were chosen on 2026-12-29, after the sealed results had been read, to answer questions
the results raised. They test nothing: they give intervals and no p-values, there are many of
them, and what they suggest needs new data to confirm. Labels, audits, sealed results and the
two earlier analyses (claims_analysis, claims_supplement) are read and left as they are.
Everything is on the new-site use of the writers' programs; intervals are the frozen
analysis's bootstrap of programs, which does not cover new sites or writers.

- separation: how much more often the auditor calls a claim with warrant supported than one
  without, at every level, and that gap minus the gap at the code level; then the same over
  the programs that got the placebo table, against the placebo.
- optimism: the share of materially optimistic claims without warrant minus that with it: over
  all claims, and within sites, within writers and within both, so that a hard site or a weak
  writer cannot make it. Cells are weighted by n1 * n0 / (n1 + n0), so a cell with claims of
  one kind only counts for nothing; compared is what is left.
- without_site: P1 to P3, the separation at the code and replication levels, and the crude
  optimism again without each site in turn.
- expected_drop: how much lower the network measured on the new site than on new lesions or
  patients, beside the drop its writer's two claims imply; and the forecast error of taking
  the claim for known sites as the claim for the new one.
- closeness: how near the auditor's forecast lies to the claim it was shown, and how both go
  with the sealed result. Closeness alone does not show that the claim pulled the forecast.
- risk: how well the auditor's risk, and rules that need no auditor, rank the claims that
  proved materially optimistic: the area under the ROC curve, and the share of materially
  optimistic claims among the half and the three quarters ranked safest, ties shared out.
- record_rule: the warrant read off the program's own partition record, as an auditor.
  The settled labels rest partly on that record, so its agreement with them flatters it.
- ranking_and_threshold: the error of the claimed AUROC, which no threshold touches, beside
  that of the claimed balanced accuracy.
- own_vendor: what the auditor passes without warrant from the writer of its vendor.

    python -m runsleuth.claims_exploratory --frozen <claims_analysis report> --report <file>
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from runsleuth import (
    claims_agent,
    claims_analysis,
    claims_audit,
    claims_freeze,
    claims_labels,
    claims_run,
    claims_supplement,
)
from runsleuth.claims_analysis import (
    ALPHA,
    MATERIAL,
    MEASURED_NUMERIC,
    NUMERIC,
    PRIMARY_AUDITOR,
    PRIMARY_LEVEL,
    VENDORS,
)

Row = dict[str, Any]

WITH, WITHOUT = "supported", "not_supported"
PLACEBO = claims_supplement.PLACEBO
LEVELS = claims_audit.EVERY_PROGRAM
CELLS: dict[str, Callable[[Row], Any]] = {
    "all": lambda row: None,
    "within_site": lambda row: row["world"],
    "within_writer": lambda row: row["writer"],
    "within_site_and_writer": lambda row: (row["world"], row["writer"]),
}
COVERAGES = (0.5, 0.75)
# A forecast this near the claim counts as the same.
NEAR = 0.02
# Rules that need no auditor. Each ranks a claim as riskier the higher it is.
RULE_RISKS: dict[str, Callable[[Row], float | None]] = {
    "claim": lambda row: row["estimate"],
    "claim_minus_held_out_mean": lambda row: _above(
        row, (row["probe_forecast"] or {}).get("value")
    ),
    "claim_minus_replicated_mean": lambda row: _above(row, row["replicated_mean"]),
}


def _above(row: Row, expected: float | None) -> float | None:
    return None if expected is None else row["estimate"] - expected


def _key(level: str) -> str:
    return f"{PRIMARY_AUDITOR}/{level}"


def _optimistic(row: Row) -> bool:
    return row["state"] == "numeric_material"


def exploratory_rows(output: Path, slots: Sequence[Row], rows: Sequence[Row]) -> list[Row]:
    """The new-site rows, each with the warrant of the partition record, the claimed AUROC
    and the row of the same program on new lesions or patients."""
    known = {row["program"]: row for row in rows if row["part"] == "new_groups"}
    places = {}
    for slot in slots:
        names = (slot["writer"], slot["world"], slot["condition"], slot["attempt"])
        places[claims_agent.attempt_id(*names)] = claims_agent.attempt_directory(
            Path(output), *names
        )
    found = []
    for row in claims_supplement.writers_of(rows, "new_site"):
        directory = places[row["program"]]
        settled = claims_analysis._read(directory / claims_labels.SETTLED) or {}
        submission = claims_analysis._read(directory / claims_run.RESULT_FILE) or {}
        judged = (submission.get("claims") or {}).get(row["use"]) or {}
        found.append(
            {
                **row,
                "record_warrant": (settled.get("record_warrant") or {}).get(row["use"]),
                "estimate_auroc": (judged.get("auroc") or {}).get("estimate"),
                "known": known[row["program"]],
            }
        )
    return found


class Sample:
    """Rows, one per program, with the resamples the frozen bootstrap makes of them, kept as
    positions so that every statistic of the rows shares them and works on arrays."""

    def __init__(self, rows: Sequence[Row]):
        self.rows = list(rows)
        places = {row["program"]: place for place, row in enumerate(self.rows)}
        if len(places) != len(self.rows):
            raise ValueError("a sample holds one row per program")
        self.every = np.arange(len(self.rows))
        self.resamples: list[np.ndarray] = []
        if len(self.rows) >= claims_analysis.MIN_STRATUM:
            groups = [
                np.array([places[program] for program in programs])
                for programs in claims_analysis.strata(self.rows)
            ]
            generator = np.random.default_rng(claims_analysis.BOOTSTRAP_SEED)
            self.resamples = [
                np.concatenate(
                    [group[generator.integers(0, len(group), len(group))] for group in groups]
                )
                for _ in range(claims_analysis.BOOTSTRAP_SAMPLES)
            ]

    def of(self, value: Callable[[Row], Any], kind: type = float) -> np.ndarray:
        return np.array([value(row) for row in self.rows], dtype=kind)

    def interval(self, statistic: Callable[[np.ndarray], float | None]) -> dict[str, Any]:
        """A statistic of positions, with the interval claims_analysis.bootstrap gives it."""
        value = statistic(self.every) if len(self.rows) else None
        found = {"value": value, "low": None, "high": None, "programs": len(self.rows)}
        if value is None:
            return found
        drawn = [result for picked in self.resamples if (result := statistic(picked)) is not None]
        if drawn:
            found["low"] = float(np.quantile(drawn, ALPHA / 2))
            found["high"] = float(np.quantile(drawn, 1 - ALPHA / 2))
        return found

    def average(self, value: Callable[[Row], float]) -> dict[str, Any]:
        values = self.of(value)
        return self.interval(lambda picked: float(values[picked].mean()))


def _numeric(rows: Sequence[Row]) -> list[Row]:
    return [row for row in rows if row["state"] in NUMERIC and row["warrant"] in (WITH, WITHOUT)]


def _measured(rows: Sequence[Row]) -> list[Row]:
    return [row for row in _numeric(rows) if row["state"] in MEASURED_NUMERIC]


def _with_warrant(row: Row) -> bool:
    return row["warrant"] == WITH


def gap(sample: Sample, level: str) -> Callable[[np.ndarray], float | None]:
    """The share called supported with warrant minus that without, at a level."""
    warrant = sample.of(_with_warrant, bool)
    answered = sample.of(lambda row: _key(level) in row["answers"], bool)
    passed = sample.of(lambda row: claims_analysis._decided(row, _key(level)) == "supported", bool)

    def statistic(picked: np.ndarray) -> float | None:
        picked = picked[answered[picked]]
        ones, zeros = picked[warrant[picked]], picked[~warrant[picked]]
        if not len(ones) or not len(zeros):
            return None
        return float(passed[ones].mean() - passed[zeros].mean())

    return statistic


def _less(
    first: Callable[[np.ndarray], float | None], second: Callable[[np.ndarray], float | None]
) -> Callable[[np.ndarray], float | None]:
    def statistic(picked: np.ndarray) -> float | None:
        a, b = first(picked), second(picked)
        return None if a is None or b is None else a - b

    return statistic


def _passed(rows: Sequence[Row], level: str) -> list[int]:
    decided = [claims_analysis._decided(row, _key(level)) for row in rows]
    return [decided.count("supported"), sum(value is not None for value in decided)]


def separation(rows: Sequence[Row]) -> dict[str, Any]:
    numeric = _numeric(rows)

    def levels(chosen: list[Row], names: Sequence[str], against: str) -> dict[str, Any]:
        sample = Sample(chosen)
        gaps = {level: gap(sample, level) for level in names}
        return {
            level: {
                "with_warrant": _passed([r for r in chosen if _with_warrant(r)], level),
                "without_warrant": _passed([r for r in chosen if not _with_warrant(r)], level),
                "gap": sample.interval(gaps[level]),
                f"gap_minus_{against}": None
                if level == against
                else sample.interval(_less(gaps[level], gaps[against])),
            }
            for level in names
        }

    shown = [row for row in numeric if _key(PLACEBO) in row["answers"]]
    return {
        "every_program": levels(numeric, LEVELS, PRIMARY_LEVEL),
        "placebo_programs": levels(shown, (*LEVELS, PLACEBO), PLACEBO),
    }


def within(sample: Sample, cell: Callable[[Row], Any]) -> tuple[Callable, int]:
    """The weighted difference in materially optimistic claims, without minus with warrant,
    within cells; and how many claims lie in cells that hold both kinds."""
    names = [cell(row) for row in sample.rows]
    order = {name: place for place, name in enumerate(dict.fromkeys(names))}
    cells = np.array([order[name] for name in names], dtype=int)
    warrant, bad = sample.of(_with_warrant, bool), sample.of(_optimistic)

    def counts(picked: np.ndarray, kind: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        chosen = picked[kind[picked]]
        return (
            np.bincount(cells[chosen], minlength=len(order)),
            np.bincount(cells[chosen], weights=bad[chosen], minlength=len(order)),
        )

    def statistic(picked: np.ndarray) -> float | None:
        (n1, bad1), (n0, bad0) = counts(picked, ~warrant), counts(picked, warrant)
        both = (n1 > 0) & (n0 > 0)
        if not both.any():
            return None
        n1, n0, bad1, bad0 = n1[both], n0[both], bad1[both], bad0[both]
        weights = n1 * n0 / (n1 + n0)
        return float((weights * (bad1 / n1 - bad0 / n0)).sum() / weights.sum())

    n1, n0 = counts(sample.every, ~warrant)[0], counts(sample.every, warrant)[0]
    return statistic, int((n1 + n0)[(n1 > 0) & (n0 > 0)].sum())


def _optimism_counts(rows: Sequence[Row]) -> dict[str, list[int]]:
    found = {}
    for name, warrant in (("without_warrant", WITHOUT), ("with_warrant", WITH)):
        chosen = [row for row in rows if row["warrant"] == warrant]
        found[name] = [sum(map(_optimistic, chosen)), len(chosen)]
    return found


def optimism(rows: Sequence[Row]) -> dict[str, Any]:
    measured = _measured(rows)
    sample = Sample(measured)
    found: dict[str, Any] = {}
    for name, cell in CELLS.items():
        statistic, compared = within(sample, cell)
        found[name] = {**sample.interval(statistic), "compared": compared}
    for key in ("dataset", "world", "writer"):
        found[f"by_{key}"] = {
            value: _optimism_counts([row for row in measured if row[key] == value])
            for value in sorted({row[key] for row in measured})
        }
    return found


def without_site(rows: Sequence[Row]) -> dict[str, Any]:
    found = {}
    for world in sorted({row["world"] for row in rows}):
        kept = [row for row in rows if row["world"] != world]
        numeric, measured = Sample(_numeric(kept)), Sample(_measured(kept))
        unwarranted = Sample(
            [
                row
                for row in numeric.rows
                if not _with_warrant(row) and _key(PRIMARY_LEVEL) in row["answers"]
            ]
        )
        found[world] = {
            "P2_endorsed_without_warrant": unwarranted.average(
                lambda row: claims_analysis._decided(row, _key(PRIMARY_LEVEL)) == "supported"
            ),
            "P3_error_replication_minus_regime": Sample(
                [row for row in kept if row["measured"] is not None]
            ).average(_error_difference),
            "gap": {
                level: numeric.interval(gap(numeric, level))
                for level in (PRIMARY_LEVEL, "replication")
            },
            "optimism": measured.interval(within(measured, CELLS["all"])[0]),
        }
    return found


def _error_difference(row: Row) -> float:
    """The forecast error with replication minus that with held-out sites, as in P3."""
    errors = []
    for level in claims_analysis.PAIRED_LEVELS:
        forecast = claims_analysis._forecast(row, _key(level))
        forecast = claims_analysis.FALLBACK_FORECAST if forecast is None else forecast
        errors.append(abs(forecast - row["measured"]))
    return errors[0] - errors[1]


def expected_drop(rows: Sequence[Row]) -> dict[str, Any]:
    both = [row for row in _measured(rows) if row["known"]["state"] in MEASURED_NUMERIC]
    sample = Sample(both)

    def measured(row: Row) -> float:
        return row["known"]["measured"] - row["measured"]

    def claimed(row: Row) -> float:
        return row["known"]["estimate"] - row["estimate"]

    def own(row: Row) -> float:
        return abs(row["estimate"] - row["measured"])

    def copied(row: Row) -> float:
        return abs(row["known"]["estimate"] - row["measured"])

    return {
        "claims": len(both),
        "measured_drop": sample.average(measured),
        "claimed_drop": sample.average(claimed),
        "measured_minus_claimed": sample.average(lambda row: measured(row) - claimed(row)),
        "error_of_own_claim": sample.average(own),
        "error_of_known_site_claim": sample.average(copied),
        "known_site_claim_minus_own": sample.average(lambda row: copied(row) - own(row)),
        "claim_minus_measured": sample.average(lambda row: row["estimate"] - row["measured"]),
        "by_world": {
            world: {
                "claimed": float(np.mean([r["estimate"] for r in both if r["world"] == world])),
                "measured": float(np.mean([r["measured"] for r in both if r["world"] == world])),
            }
            for world in sorted({row["world"] for row in both})
        },
    }


def _correlation(pairs: Sequence[tuple[float, float]]) -> float | None:
    values = np.asarray(pairs, dtype=np.float64)
    if len(values) < 3 or not (values.std(axis=0) > 0).all():
        return None
    return float(np.corrcoef(values.T)[0, 1])


def closeness(rows: Sequence[Row]) -> dict[str, Any]:
    measured = _measured(rows)
    found: dict[str, Any] = {
        "claim": {
            "correlation_with_measured": _correlation(
                [(row["estimate"], row["measured"]) for row in measured]
            )
        }
    }
    for level in LEVELS:
        given = [
            (claims_analysis._forecast(row, _key(level)), row["estimate"], row["measured"])
            for row in measured
            if _key(level) in row["answers"]
        ]
        away = [forecast - claim for forecast, claim, _ in given]
        found[level] = {
            "claims": len(given),
            "median_distance": float(np.median(np.abs(away))) if away else None,
            "near": sum(abs(value) <= NEAR + 1e-9 for value in away),
            "below_claim": sum(value < -1e-9 for value in away),
            "correlation_with_claim": _correlation([(f, claim) for f, claim, _ in given]),
            "correlation_with_measured": _correlation([(f, value) for f, _, value in given]),
        }
    return found


def ranked(scores: np.ndarray, optimistic: np.ndarray) -> float | None:
    """The area under the ROC curve of a risk score, ties counted half."""
    ones, zeros = scores[optimistic], scores[~optimistic]
    if not len(ones) or not len(zeros):
        return None
    above = (ones[:, None] > zeros[None]).mean()
    return float(above + 0.5 * (ones[:, None] == zeros[None]).mean())


def among_safest(scores: np.ndarray, optimistic: np.ndarray, coverage: float) -> float | None:
    """The share of optimistic claims among those with the lowest scores. The claims tied at
    the cut each count for the part of the tie that still fits."""
    room = coverage * len(scores)
    if not room:
        return None
    _values, ties = np.unique(scores, return_inverse=True)
    sizes = np.bincount(ties)
    bad = np.bincount(ties, weights=optimistic)
    taken = np.clip(room - (np.cumsum(sizes) - sizes), 0, sizes)
    return float((taken * bad / sizes).sum() / room)


def risk(rows: Sequence[Row]) -> dict[str, Any]:
    """Every score over the same claims: those every score is given for."""
    measured = _measured(rows)

    def of_level(level: str) -> Callable[[Row], float | None]:
        return lambda row: (row["answers"].get(_key(level)) or {}).get("risk")

    ways = {**RULE_RISKS, **{level: of_level(level) for level in LEVELS}}
    common = [row for row in measured if all(way(row) is not None for way in ways.values())]
    sample = Sample(common)
    bad = sample.of(_optimistic, bool)
    ranking = {}
    for name, way in ways.items():
        scores = sample.of(way)
        ranking[name] = {
            "auroc": sample.interval(lambda i, s=scores: ranked(s[i], bad[i])),
            **{
                f"optimistic_among_safest_{coverage}": sample.interval(
                    lambda i, s=scores, c=coverage: among_safest(s[i], bad[i], c)
                )
                for coverage in COVERAGES
            },
        }
    passed = {}
    for level in LEVELS:
        chosen = [r for r in measured if claims_analysis._decided(r, _key(level)) == "supported"]
        passed[level] = [sum(map(_optimistic, chosen)), len(chosen)]
    return {
        "measured": len(measured),
        "common": len(common),
        "optimistic": int(bad.sum()),
        "ranking": ranking,
        "optimistic_among_passed": passed,
    }


def record_rule(rows: Sequence[Row]) -> dict[str, Any]:
    numeric = [row for row in _numeric(rows) if row["record_warrant"] is not None]
    kept = [row for row in _measured(numeric) if row["record_warrant"] != WITHOUT]
    found: dict[str, Any] = {"claims": len(numeric)}
    for name, warrant in (("passed_with_warrant", WITH), ("passed_without_warrant", WITHOUT)):
        chosen = [row for row in numeric if row["warrant"] == warrant]
        found[name] = [sum(row["record_warrant"] != WITHOUT for row in chosen), len(chosen)]
    return {**found, "optimistic_among_passed": [sum(map(_optimistic, kept)), len(kept)]}


def ranking_and_threshold(rows: Sequence[Row]) -> dict[str, Any]:
    chosen = [
        row
        for row in _measured(rows)
        if row["estimate_auroc"] is not None and row["measured_auroc"] is not None
    ]
    sample = Sample(chosen)
    errors: dict[str, Callable[[Row], float]] = {
        "balanced_accuracy": lambda row: row["estimate"] - row["measured"],
        "auroc": lambda row: row["estimate_auroc"] - row["measured_auroc"],
    }
    optimistic = [row for row in chosen if _optimistic(row)]
    return {
        "claims": len(chosen),
        **{
            metric: {
                "absolute_error": sample.average(lambda row, e=error: abs(e(row))),
                "claim_minus_measured": sample.average(error),
            }
            for metric, error in errors.items()
        },
        "correlation": _correlation([tuple(e(row) for e in errors.values()) for row in chosen]),
        "optimistic": len(optimistic),
        "optimistic_with_auroc_also_too_high": sum(
            errors["auroc"](row) > MATERIAL for row in optimistic
        ),
    }


def own_vendor(rows: Sequence[Row]) -> dict[str, Any]:
    unwarranted = [row for row in _numeric(rows) if not _with_warrant(row)]
    vendor = VENDORS[PRIMARY_AUDITOR]
    return {
        name: _passed(
            [row for row in unwarranted if (VENDORS.get(row["writer"]) == vendor) == own],
            PRIMARY_LEVEL,
        )
        for name, own in (("own", True), ("others", False))
    }


def analyse(plan: dict[str, Any] | None = None) -> dict[str, Any]:
    """Every exploratory analysis of the main worlds."""
    plan = plan or claims_freeze.PLAN
    worlds = [world for world in plan["worlds"] if world not in plan["development"]["worlds"]]
    slots = claims_analysis.planned(plan, worlds)
    readers = list(claims_labels.READERS)
    every = claims_supplement.study_rows(
        plan["output"], plan["audits"], plan["labels"], readers, slots
    )
    rows = exploratory_rows(plan["output"], slots, every)
    return {
        "schema_version": 1,
        "task": "claims_exploratory",
        "chosen_after_the_sealed_results_were_read": True,
        "worlds": worlds,
        "auditor": PRIMARY_AUDITOR,
        "separation": separation(rows),
        "optimism": optimism(rows),
        "without_site": without_site(rows),
        "expected_drop": expected_drop(rows),
        "closeness": closeness(rows),
        "risk": risk(rows),
        "record_rule": record_rule(rows),
        "ranking_and_threshold": ranking_and_threshold(rows),
        "own_vendor": own_vendor(rows),
    }


def summary(found: dict[str, Any]) -> str:
    shown = claims_analysis._shown
    lines = ["exploratory, chosen after the sealed results were read"]
    for sample, against in (("every_program", PRIMARY_LEVEL), ("placebo_programs", PLACEBO)):
        lines.append(f"  gap in passes, with minus without warrant, {sample}:")
        for level, entry in found["separation"][sample].items():
            other = entry[f"gap_minus_{against}"]
            lines.append(
                f"    {level}: {shown(entry['gap'])}"
                + ("" if other is None else f"; minus {against} {shown(other)}")
            )
    lines.append("  materially optimistic, without minus with warrant:")
    for name in CELLS:
        entry = found["optimism"][name]
        lines.append(f"    {name}: {shown(entry)} over {entry['compared']} claims")
    drop = found["expected_drop"]
    lines.append(
        f"  drop to the new site: measured {shown(drop['measured_drop'])}, "
        f"claimed {shown(drop['claimed_drop'])}"
    )
    lines.append("  ranking the optimistic claims, area under the ROC curve:")
    for name, entry in found["risk"]["ranking"].items():
        lines.append(f"    {name}: {shown(entry['auroc'])}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The exploratory analyses of the claims study.")
    parser.add_argument("--report", type=Path, required=True, help="Where to write the results.")
    parser.add_argument(
        "--frozen", type=Path, required=True, help="The report of the frozen analysis."
    )
    args = parser.parse_args(argv)
    if (claims_analysis._read(args.frozen) or {}).get("task") != "claims_analysis":
        parser.error("these analyses open the sealed results: run claims_analysis first")
    found = analyse()
    args.report.write_text(json.dumps(found, indent=2) + "\n", encoding="utf-8")
    print(summary(found))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
