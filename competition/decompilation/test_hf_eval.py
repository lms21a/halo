"""Check the release layout, its frozen prompt membership and failed exports."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from export_hf_eval import FREEZE, export


class EvalExportTest(unittest.TestCase):
    def test_frozen_test_split_and_portable_layout(self):
        freeze = json.loads(FREEZE.read_text())
        with tempfile.TemporaryDirectory() as scratch:
            destination = Path(scratch) / "eval"
            export(destination)
            rows = [json.loads(line) for line in (destination / "data/test.jsonl").read_text().splitlines()]
            expected = {
                f"{key}-{variant}": digest
                for key, source in freeze["items"].items()
                for variant, digest in source["prompt_sha256"].items()
            }
            self.assertEqual(len(rows), 320)
            self.assertEqual({r["id"]: r["prompt_sha256"] for r in rows}, expected)
            self.assertEqual(Counter(r["variant"] for r in rows), dict.fromkeys(freeze["variants"], 80))
            self.assertEqual([p.name for p in (destination / "data").iterdir()], ["test.jsonl"])
            self.assertTrue((destination / "evaluator/driver.c").is_file())
            self.assertEqual((destination / "metadata" / FREEZE.name).read_bytes(), FREEZE.read_bytes())
            with self.assertRaises(FileExistsError):
                export(destination)

    def test_altered_saved_prompt_leaves_no_bundle(self):
        freeze = json.loads(FREEZE.read_text())
        key = next(iter(freeze["items"]))
        variant = freeze["variants"][0]
        row = {
            "id": f"{key}-{variant}",
            "prompt_sha256": freeze["items"][key]["prompt_sha256"][variant],
            "prompt": "altered",
        }
        with tempfile.TemporaryDirectory() as scratch:
            destination = Path(scratch) / "eval"
            saved = Path(scratch) / "saved.jsonl"
            saved.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "prompt differs from freeze"):
                export(destination, saved)
            self.assertFalse(destination.exists())


if __name__ == "__main__":
    unittest.main()
