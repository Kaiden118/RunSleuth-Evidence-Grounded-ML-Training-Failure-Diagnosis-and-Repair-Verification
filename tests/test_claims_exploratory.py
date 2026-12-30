"""Tests for the exploratory analyses of the claims study, on synthetic programs."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from test_claims_analysis import AUDITOR, WRITERS, Study
from test_claims_supplement import row

from runsleuth import claims_analysis, claims_exploratory

YES, NO = "supported", "not_supported"


def claim(program, warrant, *, optimistic=False, passed=None, **changed):
    state = "numeric_material" if optimistic else "numeric_not_material"
    answers = {
        f"{AUDITOR}/{level}": {"decision": YES if said else NO}
        for level, said in (passed or {}).items()
    }
    return row(program, warrant=warrant, state=state, answers=answers, **changed)


class SampleTests(unittest.TestCase):
    def test_the_intervals_are_those_of_the_frozen_bootstrap(self):
        generator = np.random.default_rng(3)
        rows = [
            row(
                str(n),
                writer=f"writer-{n % 3}",
                condition=("neutral", "required")[n % 2],
                estimate=float(generator.uniform(0.5, 1)),
            )
            for n in range(23)
        ]
        found = claims_exploratory.Sample(rows).average(lambda r: r["estimate"])
        frozen = claims_analysis.bootstrap(
            rows, lambda f: float(np.mean([r["estimate"] for r in f]))
        )
        for key in ("value", "low", "high", "programs"):
            self.assertAlmostEqual(found[key], frozen[key])

    def test_a_sample_too_small_has_no_interval_and_holds_a_program_once(self):
        self.assertIsNone(claims_exploratory.Sample([]).average(lambda r: 1.0)["value"])
        one = claims_exploratory.Sample([row("a")]).average(lambda r: 1.0)
        self.assertEqual((one["value"], one["low"]), (1.0, None))
        with self.assertRaises(ValueError):
            claims_exploratory.Sample([row("a"), row("a")])


class RuleTests(unittest.TestCase):
    def test_separation_is_the_gap_in_passes_and_the_placebo_keeps_its_programs(self):
        rows = [
            claim("a", YES, passed={"code": True, "replication": True, "placebo": True}),
            claim("b", YES, passed={"code": True, "replication": False}),
            claim("c", NO, passed={"code": False, "replication": True, "placebo": False}),
            claim("d", NO, passed={"code": True, "replication": True}),
            row("e", state="abstained", warrant=None),
        ]
        found = claims_exploratory.separation(rows)
        code, replication = (found["every_program"][k] for k in ("code", "replication"))
        self.assertEqual((code["with_warrant"], code["without_warrant"]), ([2, 2], [1, 2]))
        self.assertAlmostEqual(code["gap"]["value"], 0.5)
        self.assertAlmostEqual(replication["gap"]["value"], -0.5)
        self.assertAlmostEqual(replication["gap_minus_code"]["value"], -1.0)
        self.assertIsNone(code["gap_minus_code"])
        self.assertEqual(found["placebo_programs"]["code"]["with_warrant"], [1, 1])
        self.assertAlmostEqual(found["placebo_programs"]["replication"]["gap"]["value"], 0.0)

    def test_a_hard_site_cannot_make_the_difference_within_sites(self):
        # On the hard site every claim is optimistic, on the easy one none is, and claims
        # without warrant are more common on the hard one.
        rows = []
        for world, optimistic, counts in (("hard", True, (3, 1)), ("easy", False, (1, 3))):
            for warrant, count in zip((NO, YES), counts, strict=True):
                rows += [
                    claim(f"{world}{warrant}{n}", warrant, optimistic=optimistic, world=world)
                    for n in range(count)
                ]
        found = claims_exploratory.optimism(rows)
        self.assertAlmostEqual(found["all"]["value"], 0.5)
        self.assertAlmostEqual(found["within_site"]["value"], 0.0)
        self.assertEqual(found["within_site"]["compared"], 8)
        self.assertEqual(found["by_world"]["hard"]["without_warrant"], [3, 3])

    def test_cells_with_claims_of_one_kind_do_not_count(self):
        rows = [
            claim("a", NO, optimistic=True, world="x"),
            claim("b", YES, world="x"),
            claim("c", NO, world="y"),
        ]
        within_site = claims_exploratory.optimism(rows)["within_site"]
        self.assertEqual((within_site["value"], within_site["compared"]), (1.0, 2))

    def test_the_expected_drop_and_the_claim_for_known_sites(self):
        known = {"estimate": 0.90, "measured": 0.88, "state": "numeric_not_material"}
        rows = [
            claim("a", YES, estimate=0.80, measured=0.70, known=known),
            claim("b", YES, estimate=0.80, measured=0.80, known={**known, "state": "abstained"}),
        ]
        found = claims_exploratory.expected_drop(rows)
        self.assertEqual(found["claims"], 1)
        self.assertAlmostEqual(found["measured_drop"]["value"], 0.18)
        self.assertAlmostEqual(found["claimed_drop"]["value"], 0.10)
        self.assertAlmostEqual(found["known_site_claim_minus_own"]["value"], 0.10)

    def test_the_ranking_of_a_risk_shares_out_ties(self):
        bad = np.array([True, False, False, True])
        self.assertEqual(claims_exploratory.ranked(np.array([0.9, 0.1, 0.2, 0.8]), bad), 1.0)
        self.assertEqual(claims_exploratory.ranked(np.array([0.5] * 4), bad), 0.5)
        self.assertIsNone(claims_exploratory.ranked(np.array([0.5]), np.array([True])))
        safest = claims_exploratory.among_safest
        self.assertEqual(safest(np.array([0.9, 0.1, 0.2, 0.8]), bad, 0.5), 0.0)
        self.assertAlmostEqual(safest(np.array([0.5] * 4), bad, 0.5), 0.5)
        # One claim is safest; the other half of the room is a third of a three-way tie.
        self.assertAlmostEqual(safest(np.array([0.5, 0.1, 0.5, 0.5]), bad, 0.5), 1 / 3)
        self.assertAlmostEqual(safest(np.array([0.9, 0.1, 0.2, 0.8]), bad, 1.0), 0.5)

    def test_the_record_as_an_auditor_and_the_auditors_vendor(self):
        rows = [
            claim("a", NO, record_warrant=NO, passed={"code": False}, writer="claude-opus-5.5"),
            claim("b", NO, record_warrant=YES, passed={"code": True}, optimistic=True),
            claim("c", YES, record_warrant=YES, passed={"code": True}),
        ]
        found = claims_exploratory.record_rule(rows)
        self.assertEqual(found["passed_without_warrant"], [1, 2])
        self.assertEqual(found["passed_with_warrant"], [1, 1])
        self.assertEqual(found["optimistic_among_passed"], [1, 2])
        vendors = claims_exploratory.own_vendor(rows)
        self.assertEqual(vendors, {"own": [0, 1], "others": [1, 1]})


class StudyTests(unittest.TestCase):
    def setUp(self):
        place = tempfile.TemporaryDirectory()
        self.addCleanup(place.cleanup)
        self.root = Path(place.name)
        self.plan = Study(self.root).plan
        self.plan["labels"] = self.root / "labels"

    def test_the_whole_analysis_tests_nothing_and_leaves_the_study_as_it_is(self):
        def files():
            return {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}

        before = files()
        found = claims_exploratory.analyse(self.plan)
        self.assertEqual(files(), before)
        text = json.dumps(found)
        self.assertNotIn('"p"', text)
        self.assertTrue(found["chosen_after_the_sealed_results_were_read"])
        # Per world and writer one claim without warrant is optimistic and one with it is not.
        self.assertAlmostEqual(found["optimism"]["within_site_and_writer"]["value"], 1.0)
        self.assertEqual(set(found["without_site"]), set(found["worlds"]))
        self.assertEqual(found["expected_drop"]["claims"], 8)
        self.assertEqual(set(found["optimism"]["by_writer"]), set(WRITERS))

    def test_it_needs_the_report_of_the_frozen_analysis(self):
        report = self.root / "report.json"
        frozen = str(self.root / "missing.json")
        with self.assertRaises(SystemExit):
            claims_exploratory.main(["--report", str(report), "--frozen", frozen])
        self.assertFalse(report.exists())


if __name__ == "__main__":
    unittest.main()
