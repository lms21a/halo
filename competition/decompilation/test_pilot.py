"""Regression checks for the complete assembly-to-C grading path."""

import csv
import io
import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path

from corpus import items
from curriculum import SKILLS, STAGES, TOPICS, topic
from pilot import LEVELS, build_prompt, extract_first_c_block, load_answers, run, suite_items


class PilotTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.folder = Path(scratch.name)
        self.answers = self.folder / "answers.jsonl"

    def rows(self, sources, corpus=None):
        rows = []
        for item in items() if corpus is None else corpus:
            if item.id not in sources:
                continue
            for level in LEVELS:
                row, _ = build_prompt(item, level, self.folder)
                rows.append({"id": row["id"], "prompt_sha256": row["prompt_sha256"], "answer": sources[item.id]})
        return rows

    def grade(self, rows, suite="pilot", *, stage=None, family=None, skills=()):
        self.answers.write_text("".join(json.dumps(row) + "\n" for row in rows))
        output = io.StringIO()
        with redirect_stdout(output):
            run(
                Namespace(
                    command="grade",
                    answers=self.answers,
                    seed=42,
                    suite=suite,
                    first_c_block=False,
                    stage=stage,
                    topic=family,
                    skill=list(skills),
                ),
                self.folder,
            )
        return json.loads(output.getvalue())

    def test_first_block_keeps_the_first_candidate(self):
        raw = "Here is the function.\n```c\nfirst\n```\nOr:\n```c\nsecond\n```"
        self.assertEqual(extract_first_c_block(raw), "first\n")
        self.assertEqual(extract_first_c_block("plain C"), "plain C")

    def test_originals_pass_both_variants(self):
        report = self.grade(self.rows({item.id: item.source for item in items()}))
        self.assertEqual(report["outcomes"], {"passed": 48}, report["results"])
        self.assertEqual(report["both_levels"], {"passed": 24, "total": 24})

    def test_hard_suite_has_disjoint_sources_and_executable_references(self):
        hard = suite_items("hard")
        self.assertEqual([i.id for i in hard], [f"h{index:02d}" for index in range(1, 25)])
        self.assertEqual(len({i.source for i in [*items(), *hard]}), 48)
        rows = self.rows({i.id: i.source for i in hard}, hard)
        self.assertEqual(len({r["prompt_sha256"] for r in rows}), 48)
        report = self.grade(rows, "hard")
        self.assertEqual(report["outcomes"], {"passed": 48}, report["results"])

    def test_curriculum_inventory_and_expansion_references(self):
        corpus = suite_items("curriculum")
        expansion = suite_items("expansion")
        self.assertEqual([i.id for i in expansion], [f"q{n:02d}" for n in range(1, 53)])
        self.assertEqual(len(corpus), 100)
        expected_ids = {i.id for i in items() + suite_items("hard") + expansion}
        self.assertEqual({i.id for i in corpus}, expected_ids)
        for attr in ("id", "source", "name"):
            self.assertEqual(len({getattr(i, attr) for i in corpus}), 100, attr)
        self.assertEqual({i.stage for i in corpus}, set(STAGES))
        self.assertEqual({topic(i) for i in corpus}, set(TOPICS))
        self.assertEqual({s for i in corpus for s in i.skills}, set(SKILLS))
        for item in corpus:
            self.assertTrue(2 <= len(set(item.skills)) == len(item.skills) <= 4, item.id)
            self.assertTrue(item.boundaries, item.id)
        rows = self.rows({i.id: i.source for i in expansion}, expansion)
        self.assertEqual(len({r["prompt_sha256"] for r in rows}), 104)
        report = self.grade(rows, "expansion")
        self.assertEqual(report["outcomes"], {"passed": 104}, report["results"])
        self.assertEqual(report["both_levels"], {"passed": 52, "total": 52})

    def test_filtered_catalog_and_score_replay(self):
        inventory = suite_items("curriculum")
        required = ["signedness", "bounds"]
        members = [
            i
            for i in inventory
            if i.stage == 1 and topic(i) == "representation" and all(s in i.skills for s in required)
        ]
        output = io.StringIO()
        with redirect_stdout(output):
            run(
                Namespace(command="catalog", suite="curriculum", stage=1, topic="representation", skill=required),
                self.folder,
            )
        catalog = list(csv.DictReader(io.StringIO(output.getvalue())))
        self.assertEqual([row["id"] for row in catalog], [i.id for i in members])
        self.assertIn("f01", [i.id for i in members])
        outside = next(i for i in inventory if i not in members)
        rows = self.rows({i.id: i.source for i in (members[0], outside)}, [members[0], outside])
        report = self.grade(rows[1:], "curriculum", stage=1, family="representation", skills=required)
        self.assertEqual(report["both_levels"], {"passed": 0, "total": len(members)})
        metrics = report["by_curriculum"]
        for bucket in (metrics["stage"]["1"], metrics["topic"]["representation"], metrics["skill"]["bounds"]):
            self.assertEqual(
                bucket,
                {
                    "questions": len(members),
                    "answered_variants": 1,
                    "both_passed": 0,
                    "passed_by_level": {"O0": 0, "O2": 1},
                },
            )

    def test_optimal_score_with_wrong_tie_break_fails_on_buffer(self):
        item = next(i for i in suite_items("expansion") if i.name == "mark_nonadjacent_optimum")
        changed = item.source.replace("candidate > best[i]", "candidate >= best[i]")
        self.assertNotEqual(changed, item.source)
        rows = self.rows({item.id: changed}, [item])
        report = self.grade(rows, "expansion", stage=4, family="optimization", skills=["buffer-writes"])
        for result in report["results"]:
            if result["id"].startswith(item.id + "-"):
                self.assertEqual((result["status"], result["mismatch"]), ("wrong_output", "buffer"))
        self.assertEqual(report["outcomes"]["wrong_output"], 2)

    def test_failing_and_missing_answers_keep_their_denominators(self):
        corpus = items()
        scalar, other = [i for i in corpus if i.kind == "scalar"][:2]
        write = next(i for i in corpus if i.kind == "write")
        # Alter one observable byte outside the logical payload, preserving the return.
        wrong_write = (
            write.source.replace(" f(", " inner(", 1)
            + "\n"
            + write.signature
            + """
        {
            int32_t result = inner(p, n, x);
            p[n] ^= 1;
            return result;
        }
        """
        )
        rows = self.rows(
            {
                scalar.id: scalar.signature + " { return 123456789; }",
                other.id: "invalid C",
                write.id: wrong_write,
            }
        )
        report = self.grade(rows)
        self.assertEqual(report["outcomes"], {"wrong_output": 4, "compile_error": 2, "missing": 42})
        by_id = {r["id"]: r for r in report["results"]}
        self.assertEqual(by_id[write.id + "-O2"]["mismatch"], "buffer")
        self.assertEqual(by_id[scalar.id + "-O0"]["mismatch"], "return_value")
        self.assertEqual(report["by_level"]["O2"], {"passed": 0, "total": 24})

    def test_signed_sensor_accepts_equivalent_c_and_catches_byte_swap(self):
        item = next(i for i in items() if i.name == "signed_sensor")
        equivalent = (
            item.signature
            + """
        {
            if (n <= 1) return -4096;
            unsigned word = (((unsigned)p[1] << 8) + p[0]) & 4095;
            return (int)(word ^ 2048) - 2048;
        }
        """
        )
        rows = self.rows({item.id: equivalent})
        rows[0]["answer"] = "```c\n" + equivalent + "\n```"
        rows[1]["answer"] = equivalent.replace("p[1] << 8) + p[0]", "p[0] << 8) + p[1]")
        report = self.grade(rows)
        self.assertEqual(report["outcomes"], {"passed": 1, "wrong_output": 1, "missing": 46})
        self.assertEqual(report["both_levels"]["passed"], 0)

    def test_timeout_and_signature_mismatch_are_scored_per_answer(self):
        item = next(i for i in items() if i.kind == "scalar")
        rows = self.rows({item.id: item.signature + " { for (;;) {} }"})
        rows[1]["answer"] = "double f(double x) { return x; }"
        report = self.grade(rows)
        self.assertEqual(report["outcomes"], {"timeout": 1, "compile_error": 1, "missing": 46})

    def test_predictions_are_bound_to_one_prompt(self):
        item = items()[0]
        row = self.rows({item.id: item.source})[0]
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.grade([{**row, "prompt_sha256": "wrong"}])
        self.answers.write_text((json.dumps(row) + "\n") * 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_answers(self.answers)


if __name__ == "__main__":
    unittest.main()
