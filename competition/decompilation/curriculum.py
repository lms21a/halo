"""Curriculum labels, question selection and score breakdowns for function recovery."""

import csv
from collections import defaultdict

STAGES = {
    1: "Primitives",
    2: "Scans and transforms",
    3: "Interacting rules",
    4: "Composed algorithms",
    5: "Multi-pass reconstruction and selection",
}
TOPICS = (
    "representation",
    "numeric",
    "signal",
    "text",
    "records",
    "state-machines",
    "sequences",
    "ordering",
    "grids",
    "optimization",
)
SKILLS = (
    "bit-fields",
    "byte-order",
    "signedness",
    "rounding",
    "saturation",
    "bounds",
    "loop-state",
    "tie-breaking",
    "early-exit",
    "error-contract",
    "buffer-writes",
    "nested-loops",
    "state-machine",
    "indirect-indexing",
    "recurrence",
    "ordering",
    "packed-output",
)
# The pilot and hard suites retain their original family labels for older analyses.
_LEGACY_TOPICS = {
    "integer": "representation",
    "branch": "numeric",
    "loop": "sequences",
    "layout": "records",
    "writes": "sequences",
    "state": "state-machines",
    "subsequences": "sequences",
    "dynamic-programming": "optimization",
    "permutations": "ordering",
    "windows": "sequences",
    "substrings": "sequences",
    "monotone-stack": "optimization",
    "grid": "grids",
}


def topic(item):
    return _LEGACY_TOPICS.get(item.category, item.category)


def select_questions(items, stage, family, skills):
    return [
        item
        for item in items
        if (stage is None or item.stage == stage)
        and (family is None or topic(item) == family)
        and all(skill in item.skills for skill in skills)
    ]


def write_catalog(file, items):
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(("id", "name", "stage", "stage_name", "topic", "skills", "abi", "source_suite"))
    for item in items:
        origin = {"f": "pilot", "h": "hard", "q": "expansion", "t": "heldout"}[item.id[0]]
        writer.writerow(
            (item.id, item.name, item.stage, STAGES[item.stage], topic(item), " ".join(item.skills), item.kind, origin)
        )


def grouped_scores(items, results, levels):
    outcomes = {row["id"]: row["status"] for row in results}
    groups = {name: defaultdict(list) for name in ("stage", "topic", "skill")}
    for item in items:
        groups["stage"][item.stage].append(item)
        groups["topic"][topic(item)].append(item)
        for skill in item.skills:
            groups["skill"][skill].append(item)
    breakdown = {}
    for dimension, buckets in groups.items():
        breakdown[dimension] = {}
        for label, members in sorted(buckets.items()):
            pairs = [tuple(outcomes[f"{item.id}-{level}"] for level in levels) for item in members]
            breakdown[dimension][label] = {
                "questions": len(members),
                "answered_variants": sum(status != "missing" for pair in pairs for status in pair),
                "both_passed": sum(
                    all(outcomes[f"{item.id}-{v}"] == "passed" for v in levels[:2]) for item in members
                ),
                "passed_by_level": {
                    level: sum(pair[n] == "passed" for pair in pairs) for n, level in enumerate(levels)
                },
            }
    return breakdown
