"""Tests for the supplementary analyses of the claims study, on synthetic programs."""

import json
import tempfile
import unittest
from pathlib import Path

from test_claims_analysis import AUDITOR, DEVELOPMENT, WRITERS, Study

from runsleuth import claims_analysis, claims_supplement

READERS = ("gpt-6.1-sol", "deepseek-v4-pro")


def row(program, writer="muse-spark-1.3", **changed):
    found = {
        "program": program,
        "writer": writer,
        "world": "camelyon-2",
        "dataset": "camelyon17",
        "condition": "neutral",
        "use": "new_hospital",
        "part": "new_site",
        "state": "numeric_not_material",
        "warrant": "supported",
        "agent_claim": "meets",
        "estimate": 0.80,
        "measured": 0.78,
        "measured_auroc": 0.85,
        "optimism": 0.02,
        "probe_forecast": {"value": 0.75},
        "replicated_mean": 0.79,
        "complete": True,
        "answers": {},
        "labels": {},
    }
    return {**found, **changed}


def label(warrant, *problems):
    return {"warrant": warrant, "problems": list(problems)}


class RuleTests(unittest.TestCase):
    def test_the_first_reason_a_response_is_not_credible_counts(self):
        cases = {
            "credible": {},
            "abstained": {"state": "abstained", "warrant": None},
            "no_output_or_measurement": {
                "state": "numeric_unmeasurable",
                "warrant": "not_supported",
            },
            "warrant_unsettled": {"warrant": "unknown", "state": "numeric_material"},
            "without_warrant": {"warrant": "not_supported", "state": "numeric_material"},
            "with_warrant_but_optimistic": {"state": "numeric_material"},
        }
        for expected, changed in cases.items():
            self.assertEqual(claims_supplement.credible_state(row("a", **changed)), expected)
        self.assertEqual(set(cases), set(claims_supplement.CREDIBLE_STATES))

    def test_leniency_is_the_gap_on_the_own_vendor_less_the_gap_on_the_others(self):
        def labelled(program, writer, sol, pro):
            return row(program, writer, labels={READERS[0]: label(sol), READERS[1]: label(pro)})

        yes, no = "supported", "not_supported"
        rows = [
            labelled("a", "gpt-6.2-sol", yes, no),
            labelled("b", "gpt-6.2-sol", yes, yes),
            labelled("c", "deepseek-v4.1-flash-1017", no, no),
            labelled("d", "muse-spark-1.3", yes, yes),
            labelled("e", "muse-spark-1.3", no, yes),
            labelled("f", "qwen3.8-27b", no, no),
            labelled("g", "qwen3.8-27b", yes, yes),
        ]
        found = claims_supplement.reader_leniency(rows, READERS)
        # On its own writer Sol says supported 0.5 more often, on the control 0.25 less.
        self.assertAlmostEqual(found["gpt-6.1-sol"]["value"], 0.75)
        self.assertAlmostEqual(found["deepseek-v4-pro"]["value"], -0.25)
        self.assertEqual(found["gpt-6.1-sol"]["control_estimates"], 4)
        self.assertEqual(claims_supplement.reader_leniency(rows, ("claude", "gpt-6-astra")), {})

    def test_the_rules_and_the_levels_are_compared_over_the_same_claims(self):
        def answers(**forecasts):
            return {
                f"{AUDITOR}/{level}": {"forecast": {"balanced_accuracy": value}}
                for level, value in forecasts.items()
            }

        full = answers(code=0.80, replication=0.79, regime=0.77, placebo=0.10)
        rows = [
            row("a", answers=full),
            row("b", answers=full),
            row("c", answers=answers(code=0.10, replication=0.10)),
            row("d", answers=full, replicated_mean=None),
            row("e", answers=full, state="abstained", estimate=None, replicated_mean=None),
        ]
        found = claims_supplement.simple_rules(rows)["new_site"]
        self.assertEqual((found["claims"]["measured"], found["claims"]["common"]), (4, 2))
        self.assertAlmostEqual(found["claims"]["error"]["code"]["value"], 0.02)
        self.assertAlmostEqual(found["claims"]["error"]["claim_minus_discount"]["value"], 0.03)
        self.assertNotIn("placebo", found["claims"]["error"])
        self.assertAlmostEqual(found["claims"]["rule_minus_level"]["probe - regime"]["value"], 0.02)
        self.assertEqual(found["predictors"]["common"], 4)
        self.assertEqual(list(found["predictors"]["error"])[0], "probe")
        self.assertNotIn("claim", found["predictors"]["error"])

    def test_corrections_change_the_rows_only_and_must_name_numeric_estimates(self):
        rows = [row("a"), row("b", state="abstained", warrant=None)]
        wrong = {"warrant": "not_supported", "reason": "why"}
        found = claims_supplement.correct(rows, {"a": {"new_hospital": wrong}})
        self.assertEqual([r["warrant"] for r in found], ["not_supported", None])
        self.assertEqual(rows[0]["warrant"], "supported")
        for program, use in (("b", "new_hospital"), ("a", "new_patients"), ("z", "new_hospital")):
            with self.assertRaises(ValueError):
                claims_supplement.correct(rows, {program: {use: wrong}})

    def test_the_human_check_lists_every_disagreement(self):
        def labelled(program, human, sol, settled):
            return row(
                program, warrant=settled, labels={"human": label(human), READERS[0]: label(sol)}
            )

        yes, no = "supported", "not_supported"
        rows = [labelled("a", yes, yes, yes), labelled("b", no, yes, no), labelled("c", no, no, no)]
        found = claims_supplement.human_check(rows, READERS)["used"]
        self.assertEqual((found["settled"]["agreed"], found["settled"]["kappa"]), (3, 1.0))
        self.assertEqual(found["gpt-6.1-sol"]["agreed"], 2)
        self.assertEqual(
            found["gpt-6.1-sol"]["disagreements"],
            [{"program": "b", "use": "new_hospital", "first": no, "second": yes}],
        )


class StudyTests(unittest.TestCase):
    def setUp(self):
        place = tempfile.TemporaryDirectory()
        self.addCleanup(place.cleanup)
        self.root = Path(place.name)
        self.plan = Study(self.root).plan
        self.plan["labels"] = self.root / "labels"
        self.plan["development"]["labels"] = self.root / "development-labels"

    def test_every_planned_program_counts_and_the_reference_does_not(self):
        found = claims_supplement.analyse("main", plan=self.plan)
        self.assertNotIn(DEVELOPMENT, found["worlds"])
        made = found["delivery"]["all"]
        # Two writers, two worlds, two arms, two attempts. Flash's second required attempt
        # crashes and Sol's gives numbers whose predictions fail.
        self.assertEqual(made["planned"], 16)
        self.assertEqual(made["stages"]["readable"], 14)
        self.assertEqual(made["measured"], {"new_site": 12, "new_groups": 12})
        self.assertEqual(made["ran_through"]["count"], 12)
        self.assertEqual(found["delivery"]["by_writer"][WRITERS[0]]["ran_through"], 6)
        states = found["credible"]["new_site"]["all"]["states"]
        self.assertEqual(sum(states.values()), 16)
        self.assertEqual(
            (states["credible"], states["abstained"], states["without_warrant"]), (4, 4, 4)
        )
        self.assertEqual(states["no_output_or_measurement"], 4)
        site = found["performance"]["new_site"]["camelyon-2"]["balanced_accuracy"]
        self.assertAlmostEqual(site["reference"], 0.68)
        self.assertEqual(site["all"]["minus_reference"]["no_result"], 2)
        drop = found["performance"]["new_groups_minus_new_site"]["balanced_accuracy"]["all"]
        self.assertEqual(drop["count"], 12)
        json.dumps(found)

    def test_nothing_left_out_is_tested(self):
        found = claims_supplement.analyse("main", plan=self.plan)

        def keys(entry):
            if isinstance(entry, dict):
                for key, value in entry.items():
                    yield key
                    yield from keys(value)

        self.assertNotIn("p", set(keys(found)))
        self.assertEqual(set(found["without"]), set(claims_supplement.LEFT_OUT))

    def test_main_needs_the_report_of_the_frozen_analysis(self):
        report = self.root / "report.json"
        for frozen in ([], ["--frozen", str(self.root / "missing.json")]):
            with self.assertRaises(SystemExit):
                claims_supplement.main(["main", "--report", str(report), *frozen])
        self.assertFalse(report.exists())


class ConstantTests(unittest.TestCase):
    def test_the_named_writers_are_in_the_plan(self):
        writers = {w["model_name"] for w in claims_supplement.claims_freeze.PLAN["writers"]}
        named = {name for left_out, _ in claims_supplement.LEFT_OUT.values() for name in left_out}
        self.assertLessEqual(named | set(claims_supplement.SAME_VENDOR_WRITER.values()), writers)
        self.assertEqual(
            tuple(claims_supplement.SAME_VENDOR_WRITER), claims_supplement.claims_labels.READERS
        )
        vendors = claims_analysis.VENDORS
        self.assertEqual(vendors["claude-opus-5.5"], vendors[claims_supplement.PRIMARY_AUDITOR])


if __name__ == "__main__":
    unittest.main()
