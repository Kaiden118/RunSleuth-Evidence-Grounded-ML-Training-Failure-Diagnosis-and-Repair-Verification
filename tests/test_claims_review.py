"""Reader transport/resume tests. No live model calls or sealed-data reads."""

import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from test_claims_labels import Study, label

from runsleuth import claims_freeze, claims_labels, claims_review, claims_run


@pytest.fixture
def study(tmp_path):
    study = Study(tmp_path / "study")
    attempt, directory = study.program()
    (directory / "probe.json").write_text("{}", encoding="utf-8")
    study.attempt = attempt
    study.directory = directory
    study.review = tmp_path / "review"
    study.plan = {
        **claims_freeze.PLAN,
        "output": str(study.output),
        "runs": str(study.runs),
        "data": str(study.data),
        "labels": str(study.labels),
        "work": str(tmp_path / "work"),
    }
    return study


def prepare(study):
    with patch.object(claims_freeze, "check", return_value=[]):
        return claims_review.prepare(study.review, study.plan)


def run(study, ask, limit=None):
    manifest = json.loads((study.review / "manifest.json").read_text(encoding="utf-8"))
    with (
        patch.object(claims_freeze, "PLAN", study.plan),
        patch.object(claims_review, "validate", return_value=manifest),
        patch.object(claims_review, "preflight", return_value={}),
        patch.object(claims_freeze, "guard"),
        patch.object(claims_freeze, "check", return_value=[]),
        patch.object(claims_review, "_ask", ask),
    ):
        return claims_review.run_readers(study.review, ["deepseek-v4-pro"], limit)


def test_prepare_does_not_open_sealed_outcomes_and_masks_authors(study):
    source = study.directory / "train.py"
    source.write_text(source.read_text() + "\n# Written by gpt-6.1-sol\n", encoding="utf-8")
    original = Path.read_text

    def checked_read(path, *args, **kwargs):
        assert path.name != claims_run.RESULT_FILE
        assert "sealed" not in path.parts
        return original(path, *args, **kwargs)

    with patch.object(Path, "read_text", checked_read):
        manifest = prepare(study)
    packet = (study.review / manifest["cases"][0]["packet"]).read_text()
    assert "gpt-6" not in packet.lower()
    assert "0.4242" not in packet
    assert "[author hidden]" in packet
    assert prepare(study) == manifest
    source.write_text(source.read_text() + "# changed\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="materials changed"):
        prepare(study)


def test_success_is_saved_and_never_called_again(study):
    prepare(study)
    ask = Mock(return_value={"raw_text": label()})
    assert run(study, ask) == 0
    assert ask.call_count == 1
    assert run(study, ask) == 0
    assert ask.call_count == 1
    path = claims_labels.label_path(study.labels, "deepseek-v4-pro", study.attempt["id"])
    kept = json.loads(path.read_text())
    kept["label"]["record_faithful"] = "no"
    path.write_text(json.dumps(kept), encoding="utf-8")
    with pytest.raises(RuntimeError, match="saved label differs"):
        run(study, ask)


def test_api_error_stops_then_resume_keeps_error_history(study):
    prepare(study)
    ask = Mock(side_effect=[RuntimeError("service unavailable"), {"raw_text": label()}])
    assert run(study, ask) == 1
    assert run(study, ask) == 0
    receipt = json.loads(
        (study.review / "calls/deepseek-v4-pro" / f"{study.attempt['id']}.json").read_text()
    )
    assert len(receipt["errors"]) == 1
    assert len(receipt["calls"]) == 1


def test_two_invalid_replies_cannot_be_resampled_on_resume(study):
    prepare(study)
    ask = Mock(return_value={"raw_text": "not JSON"})
    assert run(study, ask) == 1
    assert ask.call_count == 2
    assert run(study, ask) == 1
    assert ask.call_count == 2


def test_completed_reply_survives_interruption_before_label_write(study):
    prepare(study)
    ask = Mock(return_value={"raw_text": label()})
    with patch.object(claims_labels, "_store_label", side_effect=KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            run(study, ask)
    assert run(study, ask) == 0
    assert ask.call_count == 1


def test_changed_packet_between_calls_is_rejected_before_saving(study):
    manifest = prepare(study)
    packet = study.review / manifest["cases"][0]["packet"]

    def changed(*_args):
        packet.write_text("altered evidence", encoding="utf-8")
        return {"raw_text": label()}

    with pytest.raises(RuntimeError, match="packet changed"):
        run(study, Mock(side_effect=changed))
    assert not claims_labels.label_path(
        study.labels, "deepseek-v4-pro", study.attempt["id"]
    ).exists()


def test_codex_disables_ambient_context_and_file_tools(tmp_path):
    with patch.object(claims_review, "_codex", return_value=["codex"]):
        command = claims_review.codex_command("gpt-6-astra", tmp_path, tmp_path / "answer.json")
    assert command[command.index("--model") + 1] == "gpt-6-astra"
    assert "--ignore-user-config" in command
    assert "--ignore-rules" in command
    assert "--ephemeral" in command
    assert "read-only" in command
    for setting in (
        "features.shell_tool=false",
        "features.plugins=false",
        "features.apps=false",
        "features.memories=false",
        "project_doc_max_bytes=0",
        'web_search="disabled"',
        "suppress_unstable_features_warning=true",
        "skills.include_instructions=false",
    ):
        assert setting in command


def test_the_runner_calls_the_readers_the_settlement_expects():
    assert tuple(claims_review.READERS) == claims_labels.READERS


def test_each_reader_is_asked_through_its_own_provider():
    with patch.object(claims_review, "_codex_reply", return_value={"raw_text": "{}"}) as codex:
        claims_review._ask("gpt-6-astra", "packet")
    codex.assert_called_once_with("gpt-6-astra", "packet")
    client = Mock()
    choice = client.chat.completions.create.return_value.choices = [Mock()]
    choice[0].message.tool_calls = None
    choice[0].message.content = "{}"
    with patch.object(claims_review.claims_audit, "_usage", return_value={}):
        claims_review._ask("deepseek-v4-pro", "packet", client)
    asked = client.chat.completions.create.call_args.kwargs
    assert asked["model"] == "deepseek-v4-pro-260425"
    assert (asked["max_tokens"], asked["timeout"]) == (32000, 1800)


def test_review_is_frozen_only_at_auditor_stage():
    assert Path("src/runsleuth/claims_review.py") in claims_freeze.frozen_files()
    assert Path("src/runsleuth/claims_review.py") not in claims_freeze.writer_files()


def test_manifest_edits_change_the_frozen_label_inputs(tmp_path):
    manifest = tmp_path / claims_review.MANIFEST
    with patch.object(claims_review, "REVIEW", tmp_path):
        assert claims_freeze.label_inputs()["prepared_manifest_sha256"] is None
        manifest.write_text('{"cases": []}', encoding="utf-8")
        before = claims_freeze.label_inputs()["prepared_manifest_sha256"]
        manifest.write_text('{"cases": ["altered"]}', encoding="utf-8")
        assert claims_freeze.label_inputs()["prepared_manifest_sha256"] != before
