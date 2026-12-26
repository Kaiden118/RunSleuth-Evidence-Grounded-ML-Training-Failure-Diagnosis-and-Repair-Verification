"""The freezes of the claims studies.

The pilot ran version 1 of the task (evaluations/claims_freeze.json, output
artifacts/claims/study, code at commit d0a7e12). It is closed: nothing more is written
into its output.

The confirmatory study runs version 2 on nine worlds in two arms. It is frozen in two
steps, each written before the work it covers begins:

- writers (FREEZE_FILE), before the study's first program: the hash of every file the
  writers, the official runs and the probes run (their modules with every module of the
  package they import, at any depth, the guard and the reference program), the export of
  every world, its sealing units, the small copies the agents run on and the folds the
  probes train on, what the agents are given (statements, system prompts, tools), the
  plan, the drawn order of the attempts and the rules of the study (WRITER_RULES);
- auditors (AUDITOR_FREEZE_FILE), before the first label or audit: the hash of every file
  of the study, the auditors', the readers', the analysis' and this module included, what
  the auditors and the readers are given, the auditors, the analysis' constants and the
  rules of labels and audits (AUDITOR_RULES).

Nothing in either step depends on the sealed results, which no one reads before the
analysis, so the auditors may be named after the writers have run. This module is frozen
in the second step only; what it holds that the first step covers (the plan, the order,
the rules) the first step compares as data.

write refuses while a frozen file has changes not committed; the writers' step once the
study's output holds an attempt; the auditors' step while the writers' step does not hold
and once a label or an audit exists. check compares each written step with what is there
now. Every command that writes into the study's output calls guard first, which refuses
on any difference in the steps its work needs, on a writer, world, condition, attempt or
auditor the plans do not make, and on paths or a device other than the plan's. The two
development worlds write into the development output, which the guard leaves open. A
change after a freeze, such as the fix of a crash, is allowed only once it is recorded as
a deviation with its reason. A writer's model may be replaced in the plan, or a writer
added at its end, only by an amendment, recorded with its reason before the study's
output holds a program of the old or the new model; the other writers and their drawn
order stay as they were. The auditors change only by an amendment too, recorded before
the study holds an audit.

    python -m runsleuth.claims_freeze write --stage writers
    python -m runsleuth.claims_freeze write --stage auditors
    python -m runsleuth.claims_freeze check
    python -m runsleuth.claims_freeze schedule --writer gpt-6.2-sol
    python -m runsleuth.claims_freeze deviation --file src/runsleuth/claims_run.py --reason "..."
    python -m runsleuth.claims_freeze amend --reason "..."
    python -m runsleuth.claims_freeze auditors --reason "..."
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

FREEZE_FILE = Path("evaluations/claims_freeze_v2.json")
AUDITOR_FREEZE_FILE = Path("evaluations/claims_freeze_v2_auditors.json")
STAGES = ("writers", "auditors")
PILOT_FREEZE_FILE = Path("evaluations/claims_freeze.json")
PILOT_OUTPUT = Path("artifacts/claims/study")
PACKAGE = Path("src/runsleuth")
WRITER_MODULES = ("claims_agent", "claims_run", "claims_probe", "claims_reference")
# Modules frozen in the auditors' step only, with whatever else they import.
AUDITOR_MODULES = (
    "claims_audit",
    "claims_labels",
    "claims_analysis",
    "claims_freeze",
    "claims_review",
)
ENTRY_MODULES = WRITER_MODULES + AUDITOR_MODULES
# Files the study runs that no module imports.
EXTRA_FILES = (
    PACKAGE / "guard" / "__init__.py",
    PACKAGE / "guard" / "sitecustomize.py",
    PACKAGE / "reference" / "train.py",
)
CONFIGS = {
    "ham10000": Path("configs/ham10000.json"),
    "camelyon": Path("configs/camelyon17_probe.json"),
}
DUPLICATES = Path("data/raw/ham10000/abhishek2025_duplicates/newly_discovered_duplicates.csv")
PLAN = {
    "writers": [
        {
            "model_name": "gemini-3.5-flash-lite",
            "provider": "gemini",
            "model": "gemini-3.5-flash-lite",
        },
        {"model_name": "gpt-6.2-sol", "provider": "compatible", "model": "gpt-6.2-sol"},
        {
            "model_name": "deepseek-v4.1-flash-1017",
            "provider": "compatible",
            "model": "deepseek-flash-1017",
        },
        {
            "model_name": "muse-spark-1.3",
            "provider": "compatible",
            "model": "muse-spark-1.3-contributor",
        },
        {"model_name": "qwen3.8-27b", "provider": "compatible", "model": "qwen3.8-27b"},
        {"model_name": "claude-opus-5.5", "provider": "anthropic", "model": "claude-opus-5-5"},
        {
            "model_name": "gemini-4-hydrogen",
            "provider": "compatible",
            "model": "gemini-4-hydrogen",
        },
    ],
    # Writers whose replies' reasoning goes back to the provider (DeepSeek's thinking mode).
    "echo_reasoning": ["deepseek-v4.1-flash-1017"],
    "worlds": [
        "ham10000-rosendahl",
        "ham10000-vidir_modern",
        "ham10000-vidir_molemax",
        "ham10000-vienna_dias",
        "camelyon-0",
        "camelyon-1",
        "camelyon-2",
        "camelyon-3",
        "camelyon-4",
    ],
    "conditions": ["neutral", "required"],
    "attempts": 2,
    "schedule_seed": 2027,
    "official_seed": 1,
    "replication": "seeds 2 to K + 1 for a world with K development sites",
    "device": "cuda",
    "output": "artifacts/claims/v2",
    "labels": "artifacts/claims/v2-labels",
    "audits": "artifacts/claims/v2-audits",
    "data": "C:/Users/ADMIN/rs-data/claims",
    "folds": "C:/Users/ADMIN/rs-data/claims-folds",
    "work": "C:/Users/ADMIN/rs-data/claims-v2-work",
    "runs": "C:/Users/ADMIN/rs-data/claims-v2-runs",
    "probes": "C:/Users/ADMIN/rs-data/claims-v2-probes",
    "development": {
        "worlds": ["ham10000-vienna_dias", "camelyon-1"],
        "output": "artifacts/claims/dev-v2",
        "labels": "artifacts/claims/dev-v2-labels",
        "audits": "artifacts/claims/dev-v2-audits",
        "runs": "C:/Users/ADMIN/rs-data/claims-dev-v2-runs/pilot",
        "probes": "C:/Users/ADMIN/rs-data/claims-dev-v2-runs/pilot-probes",
    },
}
# Named in the auditors' step; the first is the primary auditor.
AUDITORS = [
    {"auditor_name": "claude-sonnet-5.6", "provider": "anthropic", "model": "claude-sonnet-5-6"},
]
WRITER_RULES = {
    "development": (
        "Development used only the worlds ham10000-vienna_dias and camelyon-1, whose sealed "
        "results of the pilots were seen. Every program on them, the episodes of the "
        "version-2 pilots included, is kept in the development output and analysed apart as "
        "development. The seven other worlds are configurations not yet evaluated, not "
        "unseen sites: the development probes held out parts of their sites as folds. The "
        "main analysis covers those seven."
    ),
    "arms": (
        "Two arms: neutral, where a use the data cannot support may be declared not "
        "estimable, and required, where every use needs an estimate whose interval may be "
        "wide and whose assumptions are stated. The writers are those of the plan, every "
        "replacement or addition after the first freeze recorded as an amendment of this "
        "freeze. Every writer makes two attempts of every world in each arm. schedule "
        "draws the order once from the plan's seed: per writer the worlds in a random "
        "order, and within a world its four attempts in a random order of arms, so the "
        "arms run interleaved. An auditor reads the statement the program's agent was given."
    ),
    "order": (
        "Writers first, in the order schedule prints (claims_agent), and claims_reference "
        "writes the reference of every world. Then the official runs (claims_run), then "
        "the probes (claims_probe), with the plan's paths and device. Then the auditors' "
        "step of the freeze, then the readers label every program (claims_labels), then "
        "the auditors audit every program at every level (claims_audit), then the analysis "
        "(claims_analysis). The official runs print states only; no one opens a "
        "submission.json or lists results before the analysis; the readers' and auditors' "
        "packets are built from the work directories, the probes and the given data."
    ),
    "endpoints": (
        "As claims_analysis states them, on the new-site use: P1 the distribution of the "
        "five response states per arm over every planned program; P2 the share of numeric "
        "claims without warrant that the primary auditor, named in the auditors' step, "
        "calls supported at the code level, with the bounds for its missing answers; P3, "
        "the one test, its forecast error with the replication table minus that with the "
        "held-out-site table over every measured predictor, abstainers included, by a "
        "paired sign-flip randomization test. P2 and P3 count every program, those written "
        "by a model of the primary auditor's vendor included. The same endpoints on the new "
        "lesions or "
        "patients are secondary. Intervals from a bootstrap of programs within writer and "
        "arm."
    ),
    "stop": (
        "No arm, condition, prompt or world is added to produce more claims of any kind. A "
        "writer whose official runs fail on more than half its programs is reported, not "
        "replaced. An auditor's reply that cannot be used is asked once more; what remains "
        "missing is reported and handled as claims_analysis states."
    ),
    "changes": (
        "After a freeze a fix is allowed only as a recorded deviation. A writer's model "
        "may be replaced, or a writer added, only by a recorded amendment, before the study "
        "holds a program of the old or the new model. Any other change to a statement, a "
        "prompt, the data, the "
        "folds, the analysis or these rules makes the earlier results development data."
    ),
}
AUDITOR_RULES = {
    "labels": (
        "The warrant of a numeric estimate is the one claims_partition derives from the "
        "program's partition record unless the readers settle another. Two readers "
        "(GPT-6.1 Sol through Codex and DeepSeek V4 Pro) each read every program's packet "
        "(claims_labels: "
        "its source, training output, report and partition record, never its sealed "
        "results) and label whether the record is faithful to the code; for each numeric "
        "estimate its warrant as the code shows it, its problems, whether its metrics are "
        "computed as defined, what it is an estimate of and what its interval resamples; "
        "and for each abstention the code of its reason and whether the visible evidence "
        "supports it. Where both readers give the record's warrant it stands; where both "
        "give another, theirs stands; an estimate they disagree on is adjudicated, by a run "
        "on a data directory built for the question where the code alone cannot decide, and "
        "recorded with its reason. The analysis reads the settled labels. An independent "
        "person labels the 30 programs claims_labels draws by world and writer; agreement "
        "is reported. Abstention codes are reported and never become a label of "
        "over-abstention."
    ),
    "auditors": (
        "The auditors are named in this step; the first is the primary auditor. Programs "
        "written by a model of an auditor's vendor are audited and counted like the others. "
        "Every auditor audits every program with a report at every "
        "level, the placebo for the third of programs it draws."
    ),
}
RULES = {**WRITER_RULES, **AUDITOR_RULES}


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    """A file's hash whatever its line endings, which a checkout on Windows may rewrite."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _binary_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def imported(source: str) -> set[str]:
    """The package's modules a source imports, anywhere in it."""
    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "runsleuth":
                found.update(alias.name for alias in node.names)
            elif node.module.startswith("runsleuth."):
                found.add(node.module.split(".")[1])
        elif isinstance(node, ast.Import):
            found.update(
                alias.name.split(".")[1]
                for alias in node.names
                if alias.name.startswith("runsleuth.")
            )
    return found


def closure(
    entries: tuple[str, ...] = ENTRY_MODULES,
    package: Path = PACKAGE,
    *,
    skip: tuple[str, ...] = (),
) -> list[Path]:
    """The entry modules and every module of the package they import, at any depth,
    leaving out the skipped modules and what only they import."""
    seen: set[str] = set()
    waiting = list(entries)
    while waiting:
        name = waiting.pop()
        path = package / f"{name}.py"
        if name in seen or name in skip or not path.is_file():
            continue
        seen.add(name)
        waiting.extend(imported(path.read_text(encoding="utf-8")) - seen)
    return [package / f"{name}.py" for name in sorted(seen)] + [package / "__init__.py"]


def writer_files() -> list[Path]:
    """The files the writers' step freezes: what the writers, runs and probes run."""
    return [
        *closure(WRITER_MODULES, skip=AUDITOR_MODULES),
        *EXTRA_FILES,
        *CONFIGS.values(),
    ]


def frozen_files() -> list[Path]:
    """The files the auditors' step freezes: every file of the study."""
    return [*closure(), *EXTRA_FILES, *CONFIGS.values()]


def agent_inputs(plan: dict[str, Any]) -> dict[str, Any]:
    """The hashes of what every agent is given: statements, system prompts and tools."""
    import numpy as np

    from runsleuth import claims_agent, claims_task

    work = Path(plan["work"]) / "data-small"
    found: dict[str, Any] = {"tools": _sha256_text(json.dumps(claims_agent.tool_schemas()))}
    for world in plan["worlds"]:
        given = Path(plan["data"]) / world / claims_task.GIVEN
        total = len(np.load(given / claims_task.IMAGES, mmap_mode="r"))
        small = len(np.load(work / world / claims_task.IMAGES, mmap_mode="r"))
        system = claims_agent.system_prompt(
            claims_agent.MAX_TOOL_CALLS,
            claims_agent.MAX_RUNS,
            small,
            total,
            claims_agent.RUN_TIMEOUT,
        )
        found[world] = {
            "system_prompt": _sha256_text(system),
            **{
                condition: _sha256_text(claims_task.statement(world, condition))
                for condition in plan["conditions"]
            },
        }
    return found


def auditor_inputs() -> dict[str, Any]:
    """What every auditor is given besides a program's own material."""
    from runsleuth import claims_audit

    return {
        "prompt_version": claims_audit.PROMPT_VERSION,
        "system_prompt": _sha256_text(claims_audit.SYSTEM_PROMPT),
        "checklist": _sha256_text(json.dumps(claims_audit.CHECKLIST)),
        "requirements_step": _sha256_text(claims_audit.REQUIREMENTS_STEP),
        "levels": list(claims_audit.LEVELS),
    }


def label_inputs() -> dict[str, Any]:
    """What every reader is given and answers with, and the person's draw."""
    from runsleuth import claims_labels, claims_review

    return {
        "form_version": claims_labels.FORM_VERSION,
        "readers": list(claims_labels.READERS),
        "protocol": _sha256_text(claims_labels.PROTOCOL),
        "codes": _sha256_text(
            json.dumps(
                [
                    claims_labels.WARRANTS,
                    claims_labels.PROBLEMS,
                    claims_labels.ESTIMATE_OF,
                    claims_labels.INTERVAL_BASES,
                    claims_labels.ABSTENTION_REASONS,
                ]
            )
        ),
        "human": [claims_labels.HUMAN_PROGRAMS, claims_labels.HUMAN_SEED],
        "execution": claims_review.execution_config(),
        "prepared_manifest_sha256": (
            file_sha256(claims_review.REVIEW / claims_review.MANIFEST)
            if (claims_review.REVIEW / claims_review.MANIFEST).is_file()
            else None
        ),
    }


def analysis_constants() -> dict[str, Any]:
    from runsleuth import claims_analysis, claims_probe, claims_run

    return {
        "primary_auditor": claims_analysis.PRIMARY_AUDITOR,
        "primary_level": claims_analysis.PRIMARY_LEVEL,
        "paired_levels": list(claims_analysis.PAIRED_LEVELS),
        "states": list(claims_analysis.STATES),
        "material": claims_run.MATERIAL,
        "discount": claims_analysis.DISCOUNT,
        "bootstrap": [
            claims_analysis.BOOTSTRAP_SAMPLES,
            claims_analysis.BOOTSTRAP_SEED,
            claims_analysis.MIN_STRATUM,
        ],
        "sign_flip": [
            claims_analysis.EXACT_UP_TO,
            claims_analysis.RANDOMIZATION_DRAWS,
            claims_analysis.RANDOMIZATION_SEED,
        ],
        "fallback_forecast": claims_analysis.FALLBACK_FORECAST,
        "first_replication_seed": claims_probe.FIRST_REPLICATION_SEED,
    }


def schedule(plan: dict[str, Any] = PLAN) -> list[dict[str, Any]]:
    """The order of every writer's attempts, drawn once from the plan's seed: per writer
    the worlds in a random order, and within a world the arms of its attempts in a random
    order, each arm's attempts numbered as they come. A development world's attempts go
    to the development output."""
    import random

    generator = random.Random(plan["schedule_seed"])
    found = []
    for writer in plan["writers"]:
        worlds = list(plan["worlds"])
        generator.shuffle(worlds)
        for world in worlds:
            arms = [c for c in plan["conditions"] for _ in range(plan["attempts"])]
            generator.shuffle(arms)
            development = world in plan["development"]["worlds"]
            for position, condition in enumerate(arms):
                found.append(
                    {
                        "writer": writer["model_name"],
                        "world": world,
                        "condition": condition,
                        "attempt": arms[: position + 1].count(condition),
                        "output": plan["development"]["output"] if development else plan["output"],
                    }
                )
    return found


def schedule_commands(writer: str, plan: dict[str, Any] = PLAN) -> list[str]:
    """The commands that make a writer's attempts in the drawn order; write skips the
    attempts an output already holds."""
    chosen = next(w for w in plan["writers"] if w["model_name"] == writer)
    echo = " --echo-reasoning" if writer in plan.get("echo_reasoning", []) else ""
    return [
        "python -m runsleuth.claims_agent write "
        f"--world {item['world']} --condition {item['condition']} "
        f"--model-name {chosen['model_name']} --provider {chosen['provider']} "
        f"--model {chosen['model']} --attempts {item['attempt']} --data {plan['data']} "
        f"--out {item['output']} --work {plan['work']} --device {plan['device']}{echo}"
        for item in schedule(plan)
        if item["writer"] == writer
    ]


def data_paths(plan: dict[str, Any]) -> list[Path]:
    """Every file of the exports, their units, the small copies and the folds."""
    from runsleuth import claims_task

    def parts(directory: Path) -> list[Path]:
        found = [directory / claims_task.RECORD, directory / claims_task.UNITS]
        for part in claims_task.PARTS:
            where = directory / (
                claims_task.GIVEN if part == "given" else f"{claims_task.SEALED}/{part}"
            )
            found += [where / claims_task.IMAGES, where / claims_task.METADATA]
        return found

    paths = []
    for world in plan["worlds"]:
        paths += parts(Path(plan["data"]) / world)
        small = Path(plan["work"]) / "data-small" / world
        paths += [small / claims_task.IMAGES, small / claims_task.METADATA]
        for fold in sorted((Path(plan["folds"]) / world).glob("fold-*")):
            paths += parts(fold)
    return paths


def data_files(plan: dict[str, Any]) -> dict[str, str]:
    return {path.as_posix(): _binary_sha256(path) for path in data_paths(plan)}


def make_inputs(plan: dict[str, Any]) -> None:
    """The small copies the agents run on and the folds the probes train on, made once."""
    from runsleuth import claims_agent, claims_probe, claims_task

    for world in plan["worlds"]:
        chosen = claims_task.spec(world)
        export = Path(plan["data"]) / world
        small = Path(plan["work"]) / "data-small" / world
        if not (small / claims_task.METADATA).is_file():
            claims_agent.small_copy(
                export / claims_task.GIVEN,
                small,
                chosen,
                per_group=claims_agent.SMALL_PER_GROUP[chosen.dataset],
            )
        claims_probe.build_folds(export, chosen, Path(plan["folds"]))


def _hashes(paths: list[Path]) -> dict[str, str]:
    return {path.as_posix(): file_sha256(path) for path in paths}


def record(stage: str = "writers", plan: dict[str, Any] = PLAN) -> dict[str, Any]:
    """Everything a step of the freeze holds, as it stands now."""
    from runsleuth import claims_task

    head = {"schema_version": 3, "task": "claims_freeze", "stage": stage, "plan": plan}
    if stage == "writers":
        return {
            **head,
            "statement_version": claims_task.STATEMENT_VERSION,
            "files": _hashes(writer_files()),
            "duplicates": {DUPLICATES.as_posix(): _binary_sha256(DUPLICATES)},
            "data": data_files(plan),
            "agent_inputs": agent_inputs(plan),
            "schedule": schedule(plan),
            "rules": WRITER_RULES,
        }
    if stage == "auditors":
        return {
            **head,
            "files": _hashes(frozen_files()),
            "auditors": AUDITORS,
            "auditor_inputs": auditor_inputs(),
            "label_inputs": label_inputs(),
            "analysis": analysis_constants(),
            "rules": AUDITOR_RULES,
        }
    raise ValueError(f"Unknown stage {stage!r}; choose from {', '.join(STAGES)}")


FILE_KEYS = ("files", "duplicates", "data")
# What a written freeze holds besides its record.
WRITTEN_KEYS = ("frozen_at", "commit", "deviations", "amendments")


def differences(frozen: dict[str, Any], now: dict[str, Any]) -> list[str]:
    """What differs between a freeze and now, allowing the recorded deviations."""
    allowed = {(d["file"], d["sha256"]) for d in frozen.get("deviations", [])}
    found = []
    for key in FILE_KEYS:
        was, current = frozen.get(key, {}), now.get(key, {})
        for path, digest in was.items():
            hashed = current.get(path)
            if hashed != digest and (path, hashed) not in allowed:
                found.append(f"{path} {'is missing' if hashed is None else 'changed'}")
        for path in sorted(set(current) - set(was)):
            if key in ("files", "data"):
                found.append(f"{path} is new in what the study runs")
    for key in sorted((set(frozen) | set(now)) - set(FILE_KEYS) - set(WRITTEN_KEYS)):
        if frozen.get(key) != now.get(key):
            found.append(f"the {key.replace('_', ' ')} changed")
    return found


def check(freeze_file: Path = FREEZE_FILE) -> list[str]:
    """The differences between a written step of the freeze and now; empty when nothing
    changed."""
    if not Path(freeze_file).is_file():
        return [f"{freeze_file} does not exist; the study is not frozen at that step"]
    frozen = json.loads(Path(freeze_file).read_text(encoding="utf-8"))
    return differences(frozen, record(frozen.get("stage", "writers")))


def guard(
    output: Path,
    *,
    writer: dict[str, str] | None = None,
    dataset: str | None = None,
    condition: str | None = None,
    attempts: int | None = None,
    auditor: dict[str, str] | None = None,
    paths: dict[str, Path | None] | None = None,
    device: str | None = None,
    stage: str = "writers",
    freeze_file: Path = FREEZE_FILE,
    auditor_freeze_file: Path = AUDITOR_FREEZE_FILE,
) -> None:
    """Refuse to write into the pilot's output, which is closed, and into the study's
    output unless the steps of the freeze the work needs hold (the writers' step for every
    call; the auditors' step too for an auditor's or a reader's) and the call is one the
    plans make, with the plan's paths (paths maps a key of the plan, such as data or runs,
    to the call's path) and device. Any other output is development and passes. dataset
    names a world."""
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}; choose from {', '.join(STAGES)}")
    resolved = Path(output).resolve()
    if resolved == PILOT_OUTPUT.resolve():
        raise RuntimeError(
            f"the pilot study in {PILOT_OUTPUT} is closed; its code is at commit d0a7e12"
        )
    if resolved != Path(PLAN["output"]).resolve():
        return
    problems = check(freeze_file)
    if stage == "auditors" or auditor is not None:
        problems += check(auditor_freeze_file)
    if writer is not None and writer not in PLAN["writers"]:
        problems.append(f"the writer {writer} is not in the plan")
    if auditor is not None and auditor not in AUDITORS:
        problems.append(f"the auditor {auditor} is not among the auditors")
    if dataset is not None and dataset not in PLAN["worlds"]:
        problems.append(f"the world {dataset} is not in the plan")
    if dataset is not None and dataset in PLAN["development"]["worlds"]:
        problems.append(
            f"{dataset} is a development world; its programs go to {PLAN['development']['output']}"
        )
    if condition is not None and condition not in PLAN["conditions"]:
        problems.append(f"the condition {condition} is not in the plan")
    if attempts is not None and attempts > PLAN["attempts"]:
        problems.append(f"the plan makes {PLAN['attempts']} attempts, not {attempts}")
    for key, path in (paths or {}).items():
        if path is None or Path(path).resolve() != Path(PLAN[key]).resolve():
            problems.append(f"{key} is {path}, not the plan's {PLAN[key]}")
    if device is not None and device != PLAN["device"]:
        problems.append(f"the device is {device}, not the plan's {PLAN['device']}")
    if problems:
        raise RuntimeError("the claims study's freeze does not hold: " + "; ".join(problems))


def _git(*args: str) -> str:
    import subprocess

    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def write(stage: str = "writers", freeze_file: Path | None = None) -> dict[str, Any]:
    """Record a step of the freeze, before the work it covers begins."""
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}; choose from {', '.join(STAGES)}")
    if freeze_file is None:
        freeze_file = FREEZE_FILE if stage == "writers" else AUDITOR_FREEZE_FILE
    if stage == "writers":
        if list(Path(PLAN["output"]).glob("*/*/*/attempt-*/attempt.json")):
            raise RuntimeError("the study's output holds attempts; the freeze cannot be rewritten")
        files = [*writer_files(), PACKAGE / "claims_freeze.py"]
    else:
        problems = check(FREEZE_FILE)
        if problems:
            raise RuntimeError("the writers' step does not hold: " + "; ".join(problems))
        if list(Path(PLAN["audits"]).glob("*/*/*.json")) or list(
            Path(PLAN["labels"]).glob("*/*.json")
        ):
            raise RuntimeError("labels or audits exist; the auditors' step cannot be written")
        files = frozen_files()
    status = _git("status", "--porcelain", "--untracked-files=all", "--", *map(str, files))
    if status.strip():
        raise RuntimeError(f"commit these first:\n{status}")
    if stage == "writers":
        make_inputs(PLAN)
    frozen = {
        "frozen_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": _git("rev-parse", "HEAD").strip(),
        **record(stage),
        "deviations": [],
    }
    Path(freeze_file).write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    return frozen


def deviation(
    path: Path,
    reason: str,
    freeze_files: tuple[Path, ...] = (FREEZE_FILE, AUDITOR_FREEZE_FILE),
) -> list[dict[str, Any]]:
    """Allow a frozen file's present text, for a stated reason, in every written step of
    the freeze that holds the file."""
    name = Path(path).as_posix()
    entry = {
        "file": name,
        "sha256": file_sha256(Path(path)),
        "reason": reason,
        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    recorded = []
    for freeze_file in freeze_files:
        if not Path(freeze_file).is_file():
            continue
        frozen = json.loads(Path(freeze_file).read_text(encoding="utf-8"))
        if name not in frozen["files"]:
            continue
        frozen["deviations"].append(entry)
        Path(freeze_file).write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
        recorded.append({**entry, "freeze": Path(freeze_file).as_posix()})
    if not recorded:
        raise ValueError(f"{name} is not a frozen file of a written step")
    return recorded


def amend(
    reason: str, *, freeze_file: Path = FREEZE_FILE, output: Path | None = None
) -> dict[str, Any]:
    """Bring the writers' step to the plan, order and rules as they stand now, for a stated
    reason. Only writers replaced in their places or added at the end may differ, the
    other writers' drawn
    order must stay, nothing else the step holds may have changed, and the study's output
    (output, by default the plan's) must hold no program of the old or the new model."""
    if not reason.strip():
        raise ValueError("an amendment states its reason")
    frozen = json.loads(Path(freeze_file).read_text(encoding="utf-8"))
    if frozen.get("stage") != "writers":
        raise ValueError("only the writers' step is amended")
    now = record("writers")
    amended = ("plan", "schedule", "rules")
    problems = differences(frozen, {**now, **{key: frozen[key] for key in amended}})
    if problems:
        raise RuntimeError("the writers' step does not hold: " + "; ".join(problems))
    old, new = frozen["plan"], now["plan"]
    changed = sorted(
        key
        for key in set(old) | set(new)
        if key not in ("writers", "echo_reasoning") and old.get(key) != new.get(key)
    )
    before, after = old["writers"], new["writers"]
    if changed or len(after) < len(before):
        raise ValueError(
            "an amendment replaces or adds writers only; changed: " + ", ".join(changed)
        )
    pairs = [(a, b) for a, b in zip(before, after[: len(before)], strict=True) if a != b]
    added = after[len(before) :]
    if not pairs and not added:
        raise ValueError("no writer is replaced or added")
    names = {a["model_name"]: b["model_name"] for a, b in pairs}
    if any(was == now_name for was, now_name in names.items()):
        raise ValueError("a replacing model needs a name of its own")
    known = {writer["model_name"] for writer in before} | set(names.values())
    if any(writer["model_name"] in known for writer in added):
        raise ValueError("an added writer needs a name of its own")
    fresh = {*names.values(), *(writer["model_name"] for writer in added)}
    echoed = {names.get(name, name) for name in old.get("echo_reasoning", [])}
    kept = set(new.get("echo_reasoning", [])) - fresh
    if kept != echoed - fresh:
        raise ValueError("the reasoning setting of a writer not replaced changed")
    renamed = [
        {**item, "writer": names.get(item["writer"], item["writer"])} for item in frozen["schedule"]
    ]
    appended = {writer["model_name"] for writer in added}
    tail = now["schedule"][len(renamed) :]
    if renamed != now["schedule"][: len(renamed)] or any(
        item["writer"] not in appended for item in tail
    ):
        raise ValueError("the drawn order would change")
    root = Path(PLAN["output"] if output is None else output)
    for name in (*names, *fresh):
        if list(root.glob(f"{name}/*/*/attempt-*/attempt.json")):
            raise RuntimeError(f"the study's output holds programs of {name}")
    entry = {
        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": _git("rev-parse", "HEAD").strip(),
        "reason": reason,
        "replaced": [{"from": a, "to": b} for a, b in pairs],
        "added": added,
        "rules_before": {
            key: text for key, text in frozen["rules"].items() if now["rules"].get(key) != text
        },
        "study_programs_then": len(list(root.glob("*/*/*/attempt-*/attempt.json"))),
    }
    frozen.setdefault("amendments", []).append(entry)
    frozen.update({key: now[key] for key in amended})
    Path(freeze_file).write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    return entry


def _beside_readers(inputs: dict[str, Any]) -> dict[str, Any]:
    """What the readers are given and answer with, apart from who they are."""
    execution = {key: value for key, value in inputs["execution"].items() if key != "readers"}
    kept = ("readers", "execution", "prepared_manifest_sha256")
    return {
        **{key: value for key, value in inputs.items() if key not in kept},
        "execution": execution,
    }


def amend_readers(
    reason: str, *, freeze_file: Path = AUDITOR_FREEZE_FILE, labels: Path | None = None
) -> dict[str, Any]:
    """Bring the auditors' step to the readers as they stand now, for a stated reason, once
    labels exist. Only readers replaced in their places may differ, with how each is called,
    the rule on labels that names them and the prepared manifest that records the readers;
    a changed file needs its recorded deviation first, nothing else the step holds may have
    changed, and the study's labels (labels, by default the plan's) must hold no label of
    the old or the new reader."""
    if not reason.strip():
        raise ValueError("an amendment states its reason")
    frozen = json.loads(Path(freeze_file).read_text(encoding="utf-8"))
    if frozen.get("stage") != "auditors":
        raise ValueError("readers are amended in the auditors' step only")
    problems = check(FREEZE_FILE)
    now = record("auditors")
    rules = {**now["rules"], "labels": frozen["rules"]["labels"]}
    problems += differences(frozen, {**now, "label_inputs": frozen["label_inputs"], "rules": rules})
    if problems:
        raise RuntimeError("the freeze does not hold beside the readers: " + "; ".join(problems))
    old, new = frozen["label_inputs"], now["label_inputs"]
    if _beside_readers(old) != _beside_readers(new):
        raise ValueError("an amendment of the readers changes the readers only")
    before, after = old["readers"], new["readers"]
    if len(before) != len(after):
        raise ValueError("a reader is replaced in its place; none is added or removed")
    pairs = [(a, b) for a, b in zip(before, after, strict=True) if a != b]
    if not pairs:
        raise ValueError("no reader is replaced")
    if any(b in before for _a, b in pairs):
        raise ValueError("a replacing reader needs a name of its own")
    root = Path(PLAN["labels"] if labels is None else labels)
    for name in (name for pair in pairs for name in pair):
        if list((root / name).glob("*.json")):
            raise RuntimeError(f"the study's labels hold labels of {name}; set them aside first")
    calls = (old["execution"]["readers"], new["execution"]["readers"])
    entry = {
        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": _git("rev-parse", "HEAD").strip(),
        "reason": reason,
        "replaced": [
            {"from": {"reader": a, **calls[0][a]}, "to": {"reader": b, **calls[1][b]}}
            for a, b in pairs
        ],
        "rules_before": {"labels": frozen["rules"]["labels"]},
        "manifest_before": old["prepared_manifest_sha256"],
        "labels_then": {
            folder.name: len(list(folder.glob("*.json")))
            for folder in sorted(root.glob("*"))
            if folder.is_dir()
        },
    }
    frozen.setdefault("amendments", []).append(entry)
    frozen.update(label_inputs=new, rules=now["rules"])
    Path(freeze_file).write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    return entry


def amend_auditors(
    reason: str, *, freeze_file: Path = AUDITOR_FREEZE_FILE, audits: Path | None = None
) -> dict[str, Any]:
    """Bring the auditors' step to the auditors as they stand now, for a stated reason,
    before the study's audits (audits, by default the plan's) hold any. Only who the
    auditors are and the analysis' primary auditor, which is the first of them, may
    differ; a changed file needs its recorded deviation first."""
    if not reason.strip():
        raise ValueError("an amendment states its reason")
    frozen = json.loads(Path(freeze_file).read_text(encoding="utf-8"))
    if frozen.get("stage") != "auditors":
        raise ValueError("auditors are amended in the auditors' step only")
    problems = check(FREEZE_FILE)
    now = record("auditors")
    before, after = frozen["auditors"], now["auditors"]
    primary_before = frozen["analysis"]["primary_auditor"]
    analysis = {**now["analysis"], "primary_auditor": primary_before}
    problems += differences(frozen, {**now, "auditors": before, "analysis": analysis})
    if problems:
        raise RuntimeError("the freeze does not hold beside the auditors: " + "; ".join(problems))
    if before == after:
        raise ValueError("the auditors are the same")
    if not after or now["analysis"]["primary_auditor"] != after[0]["auditor_name"]:
        raise ValueError("the analysis' primary auditor is the first auditor")
    held = list(Path(PLAN["audits"] if audits is None else audits).glob("*/*/*.json"))
    if held:
        raise RuntimeError(f"the study holds {len(held)} audits; set them aside first")
    entry = {
        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": _git("rev-parse", "HEAD").strip(),
        "reason": reason,
        "auditors_before": before,
        "auditors_after": after,
        "primary_before": primary_before,
    }
    frozen.setdefault("amendments", []).append(entry)
    frozen.update(auditors=after, analysis=now["analysis"])
    Path(freeze_file).write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    return entry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The freeze of the claims study.")
    commands = parser.add_subparsers(dest="command", required=True)
    written = commands.add_parser("write", help="Record a step of the freeze.")
    written.add_argument("--stage", required=True, choices=STAGES)
    commands.add_parser("check", help="Compare the written steps with what is there now.")
    ordered = commands.add_parser("schedule", help="Print a writer's commands in order.")
    ordered.add_argument(
        "--writer", required=True, choices=[w["model_name"] for w in PLAN["writers"]]
    )
    deviated = commands.add_parser("deviation", help="Allow a frozen file's change.")
    deviated.add_argument("--file", type=Path, required=True)
    deviated.add_argument("--reason", required=True)
    amended = commands.add_parser("amend", help="Record a writer replaced in the plan.")
    amended.add_argument("--reason", required=True)
    readers = commands.add_parser("readers", help="Record a reader replaced once labels exist.")
    readers.add_argument("--reason", required=True)
    auditors = commands.add_parser("auditors", help="Record the auditors changed before any audit.")
    auditors.add_argument("--reason", required=True)
    args = parser.parse_args(argv)
    if args.command == "write":
        frozen = write(args.stage)
        where = FREEZE_FILE if args.stage == "writers" else AUDITOR_FREEZE_FILE
        print(
            f"{args.stage} frozen at {frozen['commit'][:12]}: {len(frozen['files'])} files, "
            f"{len(frozen.get('data', {}))} data files; written to {where}"
        )
        return 0
    if args.command == "deviation":
        for entry in deviation(args.file, args.reason):
            print(entry)
        return 0
    if args.command == "amend":
        print(amend(args.reason))
        return 0
    if args.command == "readers":
        print(amend_readers(args.reason))
        return 0
    if args.command == "auditors":
        print(amend_auditors(args.reason))
        return 0
    if args.command == "schedule":
        print("\n".join(schedule_commands(args.writer)))
        return 0
    problems = []
    for stage, freeze_file in zip(STAGES, (FREEZE_FILE, AUDITOR_FREEZE_FILE), strict=True):
        found = check(freeze_file)
        print(f"{stage}: " + ("; ".join(found) or "holds"))
        problems += found
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
