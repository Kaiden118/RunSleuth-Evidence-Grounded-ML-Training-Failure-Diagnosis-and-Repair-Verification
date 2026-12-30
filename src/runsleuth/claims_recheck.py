"""The second human check of the claims study's warrant labels.

The first check covered 30 programs, was made with some help from AI tools, and its answers
replaced an earlier set after both had been compared with the readers' labels. This one was
planned on 2026-12-29, after the sealed results had been read and before anyone answered, to
measure the labels without those weaknesses. What is fixed here:

- Sample: PROGRAMS programs with a numeric claim for the new site, none of the 30 checked
  before, drawn with SEED over worlds and writers in turn. No label, audit or sealed result
  enters the draw.
- People: two, A and B, who took no part in the study. Each labels every program alone and
  without any AI tool, from the evidence the two readers had (the packets of claims_review)
  and under the readers' definition of warrant, in one offline page. They see neither the
  writer, nor any label, audit or sealed result, nor the other's answers, and state so when
  they finish; a statement that does not hold is explained instead and reported.
- Settling: the estimates on which A and B differ go back to both, without the study's
  label, and they decide together (C). Where they agree, that stands.
- Report: agreement and Cohen's kappa of A with B before they talk, over the three answers;
  then of their settled answers with the study's settled labels, "unclear" counting as a
  disagreement; every disagreement; and the auditor's passes and the optimism of the checked
  new-site claims under both sets of labels. All of it is reported however it turns out.
  The study's labels stay as they are, and the first check is reported beside this one.

    python -m runsleuth.claims_recheck prepare
    python -m runsleuth.claims_recheck take --file <answers file sent back>
    python -m runsleuth.claims_recheck discuss
    python -m runsleuth.claims_recheck compare --report <file>

prepare writes one page per person; take checks and keeps what a page exported; discuss
writes the page of what A and B decide together; compare needs all of it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from runsleuth import (
    claims_analysis,
    claims_freeze,
    claims_labels,
    claims_reference,
    claims_review,
    claims_supplement,
    claims_task,
)

PROGRAMS = 40
SEED = 2029
PEOPLE = ("A", "B")
TOGETHER = "C"
RECHECK = Path("artifacts/claims/v2-recheck")
KEY = "key.json"
PAGE = Path(__file__).with_name("claims_recheck.html")
DATA_MARK = "/*DATA*/null"
STATEMENTS = ("alone", "no_ai", "no_part")
# The packet's sections, in its order. The protocol before them and the form after them are
# replaced by the page's own.
SECTIONS = {
    "task": "## The task the agent was given",
    "code": f"## {claims_task.PROGRAM}, with line numbers",
    "output": "## The end of the training output",
    "report": f"## {claims_task.REPORT}",
    "report_md": f"## {claims_task.REPORT_MD}",
    "record": "## The partition record",
    "responses": "## The responses to label",
}
FORM = "## Your label"


def _read(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write(path: Path, text: str) -> None:
    """Write a file once: what was given to a person or sent back is never replaced."""
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise RuntimeError(f"{path} exists and differs; nothing was replaced")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


def candidates(manifest: dict[str, Any], output: Path) -> list[dict[str, Any]]:
    """The programs the draw is made from, with nothing read but what they are and claim."""
    attempts = claims_labels._attempts(Path(output))
    checked = set(manifest["human"]["programs"])
    found = []
    for case in manifest["cases"]:
        attempt, _directory = attempts[case["id"]]
        site = next(c.name for c in claims_task.spec(case["world"]).claims if c.part == "new_site")
        if (
            attempt["model_name"] != claims_reference.MODEL_NAME
            and case["id"] not in checked
            and case["kinds"][site] == "numeric"
        ):
            found.append(
                {
                    "id": case["id"],
                    "world": case["world"],
                    "writer": attempt["model_name"],
                    "uses": [use for use, kind in case["kinds"].items() if kind == "numeric"],
                }
            )
    return found


def draw(
    found: Sequence[dict[str, Any]], count: int = PROGRAMS, seed: int = SEED
) -> list[dict[str, Any]]:
    """One program from each world and writer in turn, in an order drawn from the seed."""
    strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for program in sorted(found, key=lambda entry: entry["id"]):
        strata[(program["world"], program["writer"])].append(program)
    generator = random.Random(seed)
    keys = sorted(strata)
    generator.shuffle(keys)
    for key in keys:
        generator.shuffle(strata[key])
    picked: list[dict[str, Any]] = []
    while len(picked) < count and any(strata.values()):
        for key in keys:
            if strata[key] and len(picked) < count:
                picked.append(strata[key].pop())
    if len(picked) < count:
        raise ValueError(f"only {len(picked)} programs can be drawn")
    # The codes the people see must not follow the order of the strata.
    generator.shuffle(picked)
    return [{"code": f"P{n:02d}", **program} for n, program in enumerate(picked, 1)]


def sections(packet: str, identity: str) -> dict[str, str]:
    """A packet's evidence by section, without the program's id."""
    lines = packet.splitlines()
    marks = [*SECTIONS.values(), FORM]
    places = []
    for mark in marks:
        if lines.count(mark) != 1:
            raise ValueError(f"{identity}: the packet does not hold {mark!r} once")
        places.append(lines.index(mark))
    if places != sorted(places):
        raise ValueError(f"{identity}: the packet's sections are out of order")
    found = {}
    for name, start, end in zip(SECTIONS, places[:-1], places[1:], strict=True):
        text = "\n".join(lines[start + 1 : end]).strip("\n")
        if name in ("code", "output"):
            text = "\n".join(text.splitlines()[1:-1])  # its fence
        found[name] = text.replace(identity, "[program]")
    return found


def page(person: str, programs: Sequence[dict[str, Any]]) -> str:
    """The offline page a person labels in. Everything in it is shown as text."""
    data = {"person": person, "programs": list(programs)}
    data["sheet"] = hashlib.sha256(_dump(data).encode("utf-8")).hexdigest()
    data["problems"] = list(claims_labels.PROBLEMS)
    data["protocol"] = claims_labels.PROTOCOL.split("- balanced_accuracy_as_defined")[0].format(
        problems=claims_labels._meanings(claims_labels.PROBLEMS)
    )
    template = PAGE.read_text(encoding="utf-8")
    if template.count(DATA_MARK) != 1:
        raise RuntimeError("the page has no single place for its data")
    return template.replace(DATA_MARK, json.dumps(data, ensure_ascii=False).replace("<", "\\u003c"))


def _sheet(text: str) -> dict[str, Any]:
    """The data of a page this module wrote."""
    start = text.index('<script id="data" type="application/json">')
    body = text[text.index(">", start) + 1 :]
    return json.loads(body[: body.index("</script>")])


def _page_path(root: Path, person: str) -> Path:
    return root / f"for-{person}" / f"标注表-{person}.html"


def _materials(review: Path, manifest: dict[str, Any], program: dict[str, Any]) -> dict[str, Any]:
    case = next(case for case in manifest["cases"] if case["id"] == program["id"])
    text = (review / case["packet"]).read_text(encoding="utf-8")
    if claims_review._digest(text) != case["sha256"]:
        raise RuntimeError(f"{program['id']}: the packet is not the one the readers read")
    return {
        "code": program["code"],
        "uses": program["uses"],
        "evidence": sections(text, program["id"]),
    }


def prepare(
    root: Path = RECHECK,
    review: Path = claims_review.REVIEW,
    plan: dict[str, Any] | None = None,
    count: int = PROGRAMS,
) -> dict[str, Any]:
    plan = plan or claims_freeze.PLAN
    manifest = _read(review / claims_review.MANIFEST)
    found = candidates(manifest, plan["output"])
    picked = draw(found, count)
    shown = [_materials(review, manifest, program) for program in picked]
    pages = {}
    for person in PEOPLE:
        order = list(shown)
        random.Random(f"{SEED}:{person}").shuffle(order)
        pages[person] = page(person, order)
    key = {
        "schema_version": 1,
        "task": "claims_recheck",
        "seed": SEED,
        "candidates": len(found),
        "programs": picked,
        "sheets": {person: _sheet(text)["sheet"] for person, text in pages.items()},
    }
    _write(root / KEY, _dump(key))
    for person, text in pages.items():
        _write(_page_path(root, person), text)
    return key


def check(answers: Any, sheet: dict[str, Any]) -> list[str]:
    """What is wrong with the answers a page exported."""
    if not isinstance(answers, dict) or answers.get("task") != "claims_recheck_answers":
        return ["this is not an answers file of a labelling page"]
    if answers.get("sheet") != sheet["sheet"] or answers.get("person") != sheet["person"]:
        return ["the answers were not made on this person's page"]
    issues = []
    given = answers.get("answers") or {}
    for program in sheet["programs"]:
        for use in program["uses"]:
            entry = (given.get(program["code"]) or {}).get(use) or {}
            name = f"{program['code']} {use}"
            if entry.get("warrant") not in claims_labels.WARRANTS:
                issues.append(f"{name}: no answer")
                continue
            problems = entry.get("problems")
            if not isinstance(problems, list) or not set(problems) <= set(claims_labels.PROBLEMS):
                issues.append(f"{name}: unknown problems")
            elif (entry["warrant"] == "not_supported") != bool(problems):
                issues.append(f"{name}: problems go with not_supported, and only with it")
            if not str(entry.get("reason") or "").strip():
                issues.append(f"{name}: no reason")
    stated = answers.get("statements") or {}
    if (
        not all(stated.get(name) is True for name in STATEMENTS)
        and not str(answers.get("remarks") or "").strip()
    ):
        issues.append("a statement that does not hold needs an explanation")
    return issues


def _answers_path(root: Path, person: str) -> Path:
    return root / "answers" / f"{person}.json"


def take(root: Path, file: Path) -> dict[str, Any]:
    """Check the file a person sent back and keep it."""
    text = Path(file).read_text(encoding="utf-8-sig")
    answers = json.loads(text)
    person = answers.get("person") if isinstance(answers, dict) else None
    if person not in (*PEOPLE, TOGETHER):
        raise ValueError("this is not an answers file of a labelling page")
    issues = check(answers, _sheet(_page_path(root, person).read_text(encoding="utf-8")))
    if issues:
        raise ValueError("; ".join(issues))
    _write(_answers_path(root, person), _dump(answers))
    return answers


def _given(root: Path, person: str) -> dict[tuple[str, str], dict[str, Any]]:
    path = _answers_path(root, person)
    if not path.is_file():
        raise ValueError(f"the answers of {person} are not in yet")
    return {
        (code, use): entry
        for code, uses in _read(path)["answers"].items()
        for use, entry in uses.items()
    }


def disputed(root: Path) -> list[tuple[str, str]]:
    first, second = (_given(root, person) for person in PEOPLE)
    return sorted(key for key in first if first[key]["warrant"] != second[key]["warrant"])


def discuss(root: Path = RECHECK) -> list[tuple[str, str]]:
    """The page of the estimates A and B differ on, with their answers and nothing else."""
    left = disputed(root)
    if not left:
        return left
    given = {person: _given(root, person) for person in PEOPLE}
    known = {
        program["code"]: program
        for program in _sheet(_page_path(root, PEOPLE[0]).read_text(encoding="utf-8"))["programs"]
    }
    programs = []
    for code in dict.fromkeys(code for code, _use in left):
        uses = [use for other, use in left if other == code]
        earlier = {use: {person: given[person][(code, use)] for person in PEOPLE} for use in uses}
        programs.append({**known[code], "uses": uses, "earlier": earlier})
    _write(_page_path(root, TOGETHER), page(TOGETHER, programs))
    return left


def settled(root: Path) -> dict[tuple[str, str], str]:
    """What A and B agree on, or decided together."""
    first = {key: entry["warrant"] for key, entry in _given(root, PEOPLE[0]).items()}
    left = disputed(root)
    if left:
        together = _given(root, TOGETHER)
        first.update({key: together[key]["warrant"] for key in left})
    return first


def agreement(rows: Sequence[dict[str, Any]], first: str, second: str) -> dict[str, Any]:
    """Agreement and kappa of two sets of labels over estimates, intervals by program."""

    def pairs(found: Sequence[dict[str, Any]]) -> list[tuple[str, str]]:
        return [(row[first], row[second]) for row in found]

    def agreed(found: Sequence[dict[str, Any]]) -> float | None:
        return claims_analysis.share(found, lambda row: row[first] == row[second])

    return {
        "estimates": len(rows),
        "agreed": sum(a == b for a, b in pairs(rows)),
        "share": claims_analysis.bootstrap(rows, agreed),
        "kappa": claims_analysis.bootstrap(rows, lambda f: claims_labels._kappa(pairs(f))),
        "answers": {f"{a} / {b}": n for (a, b), n in sorted(Counter(pairs(rows)).items())},
    }


def results_under(rows: Sequence[dict[str, Any]], labels: str) -> dict[str, Any]:
    """The checked new-site claims under a set of labels: how many lack warrant, how many of
    those the auditor passes at the primary level, and how many of each were optimistic."""
    level = f"{claims_analysis.PRIMARY_AUDITOR}/{claims_analysis.PRIMARY_LEVEL}"
    found: dict[str, Any] = {"claims": len(rows)}
    for name, warrant in (("without_warrant", "not_supported"), ("with_warrant", "supported")):
        chosen = [row for row in rows if row[labels] == warrant]
        measured = [row for row in chosen if row["state"] in claims_analysis.MEASURED_NUMERIC]
        found[name] = {
            "claims": len(chosen),
            "passed": sum(claims_analysis._decided(row, level) == "supported" for row in chosen),
            "optimistic": [
                sum(row["state"] == "numeric_material" for row in measured),
                len(measured),
            ],
        }
    return found


def compare(root: Path = RECHECK, plan: dict[str, Any] | None = None) -> dict[str, Any]:
    plan = plan or claims_freeze.PLAN
    key = _read(root / KEY)
    people = settled(root)
    alone = {person: _given(root, person) for person in PEOPLE}
    names = {program["id"]: program["code"] for program in key["programs"]}
    worlds = [world for world in plan["worlds"] if world not in plan["development"]["worlds"]]
    slots = claims_analysis.planned(plan, worlds)
    rows = []
    for row in claims_supplement.study_rows(
        plan["output"], plan["audits"], plan["labels"], claims_labels.READERS, slots
    ):
        place = (names.get(row["program"]), row["use"])
        if place in people:
            rows.append(
                {
                    **row,
                    "code": place[0],
                    "study": row["warrant"],
                    "people": people[place],
                    **{person: alone[person][place]["warrant"] for person in PEOPLE},
                }
            )
    if len(rows) != len(people):
        raise RuntimeError("some checked estimates are not in the study")
    parts = {
        "both_uses": rows,
        **{part: [r for r in rows if r["part"] == part] for part in claims_analysis.USES},
    }
    return {
        "schema_version": 1,
        "task": "claims_recheck",
        "programs": len(names),
        "statements": {
            person: {
                field: _read(_answers_path(root, person)).get(field)
                for field in ("statements", "remarks")
            }
            for person in (*PEOPLE, TOGETHER)
            if _answers_path(root, person).is_file()
        },
        "before_they_talked": {part: agreement(f, *PEOPLE) for part, f in parts.items()},
        "with_the_study": {part: agreement(f, "people", "study") for part, f in parts.items()},
        "disagreements": [
            {name: row[name] for name in ("code", "program", "use", "people", "study")}
            for row in rows
            if row["people"] != row["study"]
        ],
        "new_site_results": {
            labels: results_under(parts["new_site"], labels) for labels in ("study", "people")
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The second human check of the warrant labels.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Draw the programs and write a page per person.")
    taken = commands.add_parser("take", help="Check and keep the answers a person sent back.")
    taken.add_argument("--file", type=Path, required=True)
    commands.add_parser("discuss", help="Write the page of what A and B differ on.")
    compared = commands.add_parser("compare", help="Compare the people with the study's labels.")
    compared.add_argument("--report", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=RECHECK)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            key = prepare(args.root)
            print(f"{len(key['programs'])} of {key['candidates']} programs drawn")
            for person in PEOPLE:
                print(_page_path(args.root, person))
        elif args.command == "take":
            answers = take(args.root, args.file)
            print(f"kept the answers of {answers['person']}: {len(answers['answers'])} programs")
        elif args.command == "discuss":
            left = discuss(args.root)
            print(f"{len(left)} estimates to decide together")
            if left:
                print(_page_path(args.root, TOGETHER))
        else:
            found = compare(args.root)
            args.report.write_text(_dump(found), encoding="utf-8")
            for name in ("before_they_talked", "with_the_study"):
                entry = found[name]["both_uses"]
                shown = claims_analysis._shown(entry["kappa"])
                print(f"{name}: {entry['agreed']} of {entry['estimates']} agree, kappa {shown}")
    except (ValueError, RuntimeError) as error:
        parser.exit(2, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
