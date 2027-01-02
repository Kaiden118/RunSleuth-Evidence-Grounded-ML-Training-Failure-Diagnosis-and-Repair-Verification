"""Tests for the later human checks of the warrant labels, on synthetic programs."""

import json
import re
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from test_claims_analysis import DEVELOPMENT, Study

from runsleuth import claims_labels, claims_recheck, claims_review, claims_task

YES, NO = "supported", "not_supported"


def packet(identity):
    """A packet with every section, whose program tries to break out of the page."""
    marks = claims_recheck.SECTIONS
    bodies = {name: f"{name} of the program" for name in marks}
    bodies["code"] = "```python\n   1  print('</script><b>&')  # " + identity + "\n```"
    bodies["output"] = "```\nepoch 1\n```"
    bodies["report_md"] = "## Data\n\nwords"
    parts = [f"# Reading program {identity}\n\nprotocol"]
    parts += [f"{mark}\n\n{bodies[name]}" for name, mark in marks.items()]
    return "\n\n".join([*parts, f"{claims_recheck.FORM}\n\nform"])


class RecheckTests(unittest.TestCase):
    def setUp(self):
        place = tempfile.TemporaryDirectory()
        self.addCleanup(place.cleanup)
        self.base = Path(place.name)
        self.plan = Study(self.base).plan
        self.plan["labels"] = self.base / "labels"
        self.review = self.base / "review"
        self.round = replace(
            claims_recheck.THIRD,
            root=self.base / "recheck",
            programs=4,
            earlier=(),
            site_only=False,
        )
        (self.review / "packets").mkdir(parents=True)
        cases = []
        for path in sorted(Path(self.plan["output"]).glob("*/*/*/*/attempt.json")):
            attempt = json.loads(path.read_text(encoding="utf-8"))
            result = json.loads((path.parent / "submission.json").read_text(encoding="utf-8"))
            if "report" not in result:
                continue
            text = packet(attempt["id"])
            (self.review / "packets" / f"{attempt['id']}.md").write_text(text, encoding="utf-8")
            kinds = claims_labels.kinds(result["report"], claims_task.spec(attempt["world"]))
            cases.append(
                {
                    "id": attempt["id"],
                    "packet": f"packets/{attempt['id']}.md",
                    "sha256": claims_review._digest(text),
                    "world": attempt["world"],
                    "kinds": kinds,
                }
            )
        self.manifest = {"cases": cases, "human": {"programs": [cases[0]["id"]]}}
        self.save_manifest()

    def save_manifest(self):
        path = self.review / claims_review.MANIFEST
        path.write_text(json.dumps(self.manifest), encoding="utf-8")

    def prepare(self, **changed):
        return claims_recheck.prepare(replace(self.round, **changed), self.review, self.plan)

    def sheet(self, person):
        path = claims_recheck._page_path(self.round, person)
        return claims_recheck._sheet(path.read_text(encoding="utf-8"))

    def answer(self, sender, decide, **changed):
        """Fill a person's page and send it back."""
        sheet = self.sheet(sender)
        answers = {}
        for program in sheet["programs"]:
            answers[program["code"]] = {}
            for use in program["uses"]:
                warrant = decide(program["code"], use)
                problems = ["selection_on_estimate_data"] if warrant == NO else []
                answers[program["code"]][use] = {
                    "warrant": warrant,
                    "problems": problems,
                    "reason": "line 1",
                }
        filled = {
            "task": "claims_recheck_answers",
            "person": sender,
            "sheet": sheet["sheet"],
            "statements": dict.fromkeys(claims_recheck.STATEMENTS, True),
            "remarks": "",
            "answers": answers,
            **changed,
        }
        path = self.base / f"sent-{sender}.json"
        path.write_text(json.dumps(filled), encoding="utf-8")
        return path

    def test_the_draw_leaves_out_the_checked_the_abstained_and_the_reference(self):
        found = claims_recheck.candidates(self.manifest, self.plan["output"])
        names = {program["id"] for program in found}
        self.assertNotIn(self.manifest["human"]["programs"][0], names)
        self.assertNotIn("reference", {program["writer"] for program in found})
        self.assertNotIn(DEVELOPMENT, {program["world"] for program in found})
        kinds = {case["id"]: case["kinds"] for case in self.manifest["cases"]}
        for program in found:
            self.assertEqual(set(kinds[program["id"]].values()), {"numeric"})
        picked = claims_recheck.draw(found, 4, seed=1)
        self.assertEqual(picked, claims_recheck.draw(list(reversed(found)), 4, seed=1))
        # Four strata of world and writer: one program from each before a second from any.
        self.assertEqual(len({(p["world"], p["writer"]) for p in picked}), 4)
        with self.assertRaises(ValueError):
            claims_recheck.draw(found, 100, seed=1)

    def test_a_later_check_draws_no_program_of_an_earlier_one(self):
        first = self.prepare(root=self.base / "first", programs=3, letter="P")
        later = self.prepare(earlier=(self.base / "first",))
        self.assertFalse(
            {program["id"] for program in first["programs"]}
            & {program["id"] for program in later["programs"]}
        )
        self.assertEqual(later["candidates"], first["candidates"] - 3)
        self.assertEqual({program["code"][0] for program in later["programs"]}, {"Q"})
        with self.assertRaises(FileNotFoundError):
            self.prepare(root=self.base / "other", earlier=(self.base / "missing",))

    def test_a_check_of_the_new_site_asks_about_nothing_else(self):
        both = self.prepare(root=self.base / "both")
        key = self.prepare(site_only=True)
        self.assertEqual(
            [program["id"] for program in key["programs"]],
            [program["id"] for program in both["programs"]],
        )
        for program in key["programs"]:
            site = [
                c.name for c in claims_task.spec(program["world"]).claims if c.part == "new_site"
            ]
            self.assertEqual(program["uses"], site)
        for person in claims_recheck.PEOPLE:
            file = self.answer(person, lambda code, use: YES)
            claims_recheck.take(replace(self.round, site_only=True), file)
        found = claims_recheck.compare(self.round, self.plan)
        self.assertEqual(found["with_the_study"]["new_site"]["estimates"], 4)
        self.assertEqual(set(found["with_the_study"]), {"both_uses", "new_site"})

    def test_the_marked_words_are_the_same_for_every_program(self):
        self.prepare()
        for person in claims_recheck.PEOPLE:
            self.assertEqual(self.sheet(person)["find"], claims_recheck.FIND)
        words = {name: re.compile(found, re.I) for name, found in claims_recheck.FIND.items()}
        self.assertTrue(words["选阈值"].search("thr = best_threshold(model, val)"))
        self.assertTrue(words["医院或来源"].search("for site in sites:"))
        self.assertFalse(words["医院或来源"].search("import os"))

    def test_the_third_check_is_the_one_that_was_announced(self):
        second, third = claims_recheck.SECOND, claims_recheck.THIRD
        self.assertEqual((second.programs, second.seed), (40, 2029))
        self.assertEqual((third.programs, third.seed), (20, 2030))
        self.assertEqual(third.earlier, (second.root,))
        self.assertEqual((second.site_only, third.site_only), (False, True))

    def test_the_pages_hold_the_same_evidence_and_nothing_that_unblinds(self):
        key = self.prepare()
        pages = {
            person: claims_recheck._page_path(self.round, person).read_text(encoding="utf-8")
            for person in claims_recheck.PEOPLE
        }
        for text in pages.values():
            for program in key["programs"]:
                self.assertNotIn(program["id"], text)
                self.assertNotIn(program["writer"], text)
            # The program's own markup stays text: the page has its two scripts and no more.
            self.assertEqual(text.count("</script>"), 2)
            self.assertNotIn("warrant_of_study", text)
        first, second = (self.sheet(person)["programs"] for person in claims_recheck.PEOPLE)
        self.assertEqual(sorted(p["code"] for p in first), sorted(p["code"] for p in second))
        by_code = {program["code"]: program for program in second}
        self.assertTrue(all(program == by_code[program["code"]] for program in first))
        evidence = first[0]["evidence"]
        self.assertEqual(evidence["code"], "   1  print('</script><b>&')  # [program]")
        self.assertEqual(evidence["report_md"], "## Data\n\nwords")
        self.assertEqual(set(first[0]), {"code", "uses", "evidence"})

    def test_a_changed_packet_is_refused(self):
        for case in self.manifest["cases"]:
            case["sha256"] = "0" * 64
        self.save_manifest()
        with self.assertRaises(RuntimeError):
            self.prepare()

    def test_what_was_handed_out_or_sent_back_is_never_replaced(self):
        self.prepare()
        self.prepare()
        with self.assertRaises(RuntimeError):
            self.prepare(programs=3)
        claims_recheck.take(self.round, self.answer("A", lambda code, use: YES))
        with self.assertRaises(RuntimeError):
            claims_recheck.take(self.round, self.answer("A", lambda code, use: NO))

    def test_answers_must_be_complete_and_from_the_persons_own_page(self):
        self.prepare()
        for changed in (
            {"sheet": self.sheet("B")["sheet"]},
            {"person": "X"},
            {"answers": {}},
            {"statements": {"alone": True, "no_ai": False, "no_part": True}},
        ):
            with self.assertRaises(ValueError):
                claims_recheck.take(self.round, self.answer("A", lambda code, use: YES, **changed))
        with self.assertRaises(ValueError):
            claims_recheck.take(self.round, self.answer("A", lambda code, use: "maybe"))
        explained = {
            "statements": {"alone": True, "no_ai": False, "no_part": True},
            "remarks": "used a translator",
        }
        claims_recheck.take(self.round, self.answer("A", lambda code, use: YES, **explained))

    def test_the_two_settle_what_they_differ_on_before_the_study_is_compared(self):
        key = self.prepare()
        code = key["programs"][0]["code"]
        site = next(use for use in key["programs"][0]["uses"] if use.startswith("new_"))
        with self.assertRaises(ValueError):
            claims_recheck.discuss(self.round)
        claims_recheck.take(self.round, self.answer("A", lambda c, use: YES))
        claims_recheck.take(
            self.round, self.answer("B", lambda c, use: NO if (c, use) == (code, site) else YES)
        )
        self.assertEqual(claims_recheck.discuss(self.round), [(code, site)])
        with self.assertRaises(ValueError):
            claims_recheck.compare(self.round, self.plan)
        together = self.sheet("C")["programs"]
        self.assertEqual([(p["code"], p["uses"]) for p in together], [(code, [site])])
        self.assertEqual(together[0]["earlier"][site]["B"]["warrant"], NO)
        spent = {"started_at": "2027-01-02", "seconds": {code: 60}, "pasted": {}}
        claims_recheck.take(self.round, self.answer("C", lambda c, use: NO, work=spent))
        found = claims_recheck.compare(self.round, self.plan)
        alone = found["before_they_talked"]["both_uses"]
        self.assertEqual((alone["estimates"], alone["agreed"]), (8, 7))
        self.assertEqual(found["with_the_study"]["both_uses"]["estimates"], 8)
        self.assertEqual(
            len(found["disagreements"]), 8 - found["with_the_study"]["both_uses"]["agreed"]
        )
        self.assertEqual(found["new_site_results"]["people"]["claims"], 4)
        self.assertEqual(set(found["statements"]), {"A", "B", "C"})
        self.assertEqual(found["statements"]["C"]["work"], spent)
        json.dumps(found)

    def test_people_who_agree_on_everything_have_nothing_to_discuss(self):
        self.prepare()
        for person in claims_recheck.PEOPLE:
            claims_recheck.take(self.round, self.answer(person, lambda code, use: YES))
        self.assertEqual(claims_recheck.discuss(self.round), [])
        self.assertFalse(claims_recheck._page_path(self.round, "C").exists())
        found = claims_recheck.compare(self.round, self.plan)
        self.assertEqual(found["before_they_talked"]["both_uses"]["share"]["value"], 1.0)
        # Everyone says the same, so kappa is not defined.
        self.assertIsNone(found["before_they_talked"]["both_uses"]["kappa"]["value"])


if __name__ == "__main__":
    unittest.main()
