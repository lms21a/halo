"""Build function-level x86-64 prompts and score recovered C on their original object code."""

import argparse
import hashlib
import json
import platform
import re
import struct
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen

from corpus import cases, items
from isolation import CandidateError, compile_program, link_reference, run_program

LEVELS = ("O0", "O2")
CALLS = {"scalar": "f(x, y)", "read": "f(p, n)", "write": "f(p, n, x)"}
DRIVER = Path(__file__).with_name("driver.c")
HEADERS = "#include <stdint.h>\n#include <stddef.h>\n"


def build_prompt(item, level, folder):
    obj = folder / "reference.o"
    subprocess.run(
        [
            "gcc",
            "-m64",
            "-march=x86-64",
            "-std=c11",
            f"-{level}",
            "-fno-stack-protector",
            "-fcf-protection=none",
            "-fno-tree-vectorize",
            "-fno-tree-switch-conversion",
            "-fno-jump-tables",
            "-fno-tree-loop-distribute-patterns",
            "-c",
            "-x",
            "c",
            "-",
            "-o",
            str(obj),
        ],
        input=HEADERS + item.source,
        text=True,
        check=True,
    )
    dump = subprocess.check_output(
        ["objdump", "-dr", "-M", "intel", "--no-show-raw-insn", "--disassemble=f", str(obj)], text=True
    )
    if "R_X86_64_" in dump or "<f>:" not in dump:
        raise ValueError(f"{item.id} at {level} requires information outside the function")
    assembly = dump.split("<f>:", 1)[1].strip()
    prompt = (
        "Recover this Linux x86-64 System V function in C11. Return one complete definition using "
        "the supplied signature. stdint.h and stddef.h are available.\n\n"
        f"{item.signature}\n\nIntel syntax, offsets in hexadecimal:\n{assembly}\n"
    )
    return {
        "id": f"{item.id}-{level}",
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "prompt": prompt,
    }, obj.read_bytes()


def load_answers(path):
    answers = {}
    with path.open() as rows:
        for line_number, line in enumerate(rows, 1):
            row = json.loads(line)
            if not isinstance(row, dict) or any(
                not isinstance(row.get(key), str) for key in ("id", "prompt_sha256", "answer")
            ):
                raise ValueError(f"invalid prediction at line {line_number}")
            if row["id"] in answers:
                raise ValueError(f"duplicate prediction for {row['id']}")
            answers[row["id"]] = row
    return answers


def complete(prompt, args):
    body = json.dumps(
        {
            "model": args.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": args.max_tokens,
            "n": 1,
        }
    ).encode()
    request = Request(args.endpoint.rstrip("/") + "/chat/completions", body, {"Content-Type": "application/json"})
    with urlopen(request, timeout=args.request_timeout) as response:
        answer = json.load(response)["choices"][0]["message"]["content"]
    if not isinstance(answer, str):
        raise ValueError("endpoint returned a non-text completion")
    return answer


def grade_answer(answer, item, driver, inputs, expected, folder):
    fenced = re.fullmatch(r"```(?:c|C)?[^\S\n]*\n(.*?)\n?```", answer.strip(), flags=re.DOTALL)
    source = fenced[1] if fenced else answer
    try:
        executable = compile_program(source, driver, item.signature, folder)
        actual = run_program(executable, inputs, folder)
    except CandidateError as exc:
        return {"status": exc.status, "detail": str(exc)[:1000]}
    if actual == expected:
        return {"status": "passed"}
    if len(actual) != len(expected):
        return {"status": "wrong_output", "detail": "unexpected output length"}
    offset = next(i for i, pair in enumerate(zip(actual, expected, strict=True)) if pair[0] != pair[1])
    return {
        "status": "wrong_output",
        "case_index": offset // 84,
        "mismatch": "return_value" if offset % 84 < 4 else "buffer",
    }


def write_row(file, row):
    file.write(json.dumps(row) + "\n")
    file.flush()


def run(args, folder, answer_file=None):
    corpus = items()
    predictions = load_answers(args.answers) if args.command == "grade" else {}
    known = {f"{item.id}-{level}" for item in corpus for level in LEVELS}
    if unknown := predictions.keys() - known:
        raise ValueError(f"unknown prediction IDs: {sorted(unknown)}")
    results = []
    prompt_hashes = {}
    for item in corpus:
        vectors = list(cases(item, args.seed)) if args.command != "prompts" else []
        inputs = b"".join(struct.pack("<III", x, y, len(p)) + p for x, y, p in vectors)
        driver = DRIVER.read_text().replace("PILOT_PROTOTYPE", item.signature).replace("PILOT_CALL", CALLS[item.kind])
        previous = None
        for level in LEVELS:
            row, obj = build_prompt(item, level, folder)
            if args.command == "prompts":
                write_row(sys.stdout, row)
                continue
            key = row["id"]
            prompt_hashes[key] = row["prompt_sha256"]
            if args.command == "evaluate":
                answer = complete(row["prompt"], args)
                write_row(answer_file, {"id": key, "prompt_sha256": row["prompt_sha256"], "answer": answer})
            elif key in predictions:
                if predictions[key]["prompt_sha256"] != row["prompt_sha256"]:
                    raise ValueError(f"prompt hash mismatch for {key}; use the same compiler and prompt version")
                answer = predictions[key]["answer"]
            else:
                results.append({"id": key, "level": level, "status": "missing"})
                continue
            try:
                original = link_reference(obj, driver, folder)
                expected = run_program(original, inputs, folder)
            except CandidateError as exc:
                raise RuntimeError(f"reference failed for {key}: {exc}") from exc
            if not vectors or len(expected) != len(vectors) * 84 or (previous is not None and previous != expected):
                raise RuntimeError(f"invalid or inconsistent reference output for {key}")
            previous = expected
            verdict = grade_answer(answer, item, driver, inputs, expected, folder)
            results.append({"id": key, "level": level, "cases": len(vectors), **verdict})

    if args.command == "prompts":
        return
    passed = {r["id"] for r in results if r["status"] == "passed"}
    summary = {
        "case_seed": args.seed,
        "prompt_hashes": prompt_hashes,
        "disassembler": subprocess.check_output(["objdump", "--version"], text=True).splitlines()[0],
        "compiler": subprocess.check_output(["gcc", "-dumpfullversion"], text=True).strip(),
        "by_level": {
            level: {"passed": sum(f"{item.id}-{level}" in passed for item in corpus), "total": len(corpus)}
            for level in LEVELS
        },
        "both_levels": {
            "passed": sum(all(f"{i.id}-{level}" in passed for level in LEVELS) for i in corpus),
            "total": len(corpus),
        },
        "outcomes": dict(Counter(r["status"] for r in results)),
        "results": results,
    }
    predictions_path = args.save_answers if args.command == "evaluate" else args.answers
    with predictions_path.open("rb") as saved:
        summary["answers_sha256"] = hashlib.file_digest(saved, "sha256").hexdigest()
    if args.command == "evaluate":
        summary["generation"] = {"model": args.model, "temperature": 0, "max_tokens": args.max_tokens}
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prompts", help="emit model-facing prompts as JSONL")
    grade = commands.add_parser("grade", help="score recorded first answers")
    grade.add_argument("--answers", type=Path, required=True)
    model = commands.add_parser("evaluate", help="collect and score one response per prompt from a served model")
    model.add_argument("--endpoint", required=True, help="OpenAI-compatible base URL including /v1")
    model.add_argument("--model", required=True)
    model.add_argument("--save-answers", type=Path, required=True, help="new JSONL path for replay")
    model.add_argument("--max-tokens", type=int, default=4096)
    model.add_argument("--request-timeout", type=float, default=300)
    for command in (grade, model):
        command.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        parser.error("this pilot requires x86-64 Linux")
    with tempfile.TemporaryDirectory(prefix="halo-decompile-") as folder:
        if args.command == "evaluate":
            with args.save_answers.open("x") as answers:
                run(args, Path(folder), answers)
        else:
            run(args, Path(folder))


if __name__ == "__main__":
    main()
