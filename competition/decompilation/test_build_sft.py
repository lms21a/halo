"""Regression checks for source assignment and the GCC reference witness."""

import unittest
from collections import Counter
from dataclasses import replace

from build_sft import MODULES, VARIANTS, build_one, overlap_report, partition


class SFTBuildTest(unittest.TestCase):
    def test_stable_source_splits_follow_stage_quotas(self):
        specs = [r for module in MODULES for r in module.items()]
        splits = partition(specs)
        self.assertEqual(splits, partition(list(reversed(specs))))
        for split, expected in (("train", [9, 18, 45, 63, 45]), ("validation", [1, 2, 5, 7, 5])):
            counts = Counter(i.stage for i, _, _ in specs if splits[i.id] == split)
            self.assertEqual([counts[s] for s in range(1, 6)], expected)

    def test_rejects_duplicate_normalized_source(self):
        item = MODULES[0].items()[0][0]
        reserved = replace(item, id="t00", name="reserved", body="\n" + item.body)
        with self.assertRaisesRegex(ValueError, "normalized source duplicate"):
            overlap_report([item], [reserved])

    def test_witness_checks_observable_result(self):
        spec = MODULES[0].items()[0]
        item, code, payload = spec
        rows, count = build_one(spec)
        self.assertEqual([r["id"] for r in rows], [f"{item.id}-{v}" for v in VARIANTS])
        self.assertGreater(count, 64)
        with self.assertRaisesRegex(ValueError, "invalid witness"):
            build_one((item, code + 1, payload))


if __name__ == "__main__":
    unittest.main()
