"""Execution-verified Linux x86-64 C11 decompilation environment for Halo Environmental GRPO."""

from __future__ import annotations

import contextlib
import logging
import os
import re
import resource
import signal
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from halo.config_validation import require_finite
from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.episode_keys import COMPLETED_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.environments.registry import register_environment
from halo.inference.response import ENGINE_CUT_FINISH_REASONS
from halo.rewards.samples import CUT_TOOL_CALLS_KEY

_DECOMP_DIR = str(Path(__file__).resolve().parent)
if _DECOMP_DIR not in sys.path:
    sys.path.insert(0, _DECOMP_DIR)

import build_rl_pool  # noqa: E402
import build_sft  # noqa: E402
import corpus as decomp_corpus  # noqa: E402
import isolation  # noqa: E402
import pilot  # noqa: E402
from competition.decompilation.rl_pool import all_items as load_rl_pool_items  # noqa: E402

logger = logging.getLogger(__name__)

SandboxMode = Literal["auto", "bwrap", "subprocess"]
_VALID_SANDBOX_MODES = ("auto", "bwrap", "subprocess")
_VALID_VARIANTS = frozenset(build_rl_pool.GCC_TRAIN_VARIANTS)
_SUBPROCESS_AS_LIMIT_BYTES = 1024 * 1024 * 1024
_FENCE_RE = re.compile(r"```(?:c|C)?[^\S\n]*\n(.*?)\n?```", flags=re.DOTALL)


@dataclass(frozen=True)
class _CachedReference:
    item: Any
    driver: str
    inputs: bytes
    expected: bytes


def _strip_single_fence(source: str) -> str:
    match = _FENCE_RE.fullmatch(source.strip())
    return match[1] if match else source


def _limit_child(*, cpu_s: int, fsize: int, as_bytes: int | None) -> Any:
    def _apply() -> None:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
        resource.setrlimit(resource.RLIMIT_FSIZE, (fsize, fsize))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        if as_bytes is not None:
            with contextlib.suppress(OSError, ValueError):
                resource.setrlimit(resource.RLIMIT_AS, (as_bytes, as_bytes))

    return _apply


def _run_limited_subprocess(
    command: list[str],
    *,
    compiling: bool,
    data: bytes = b"",
    cwd: Path,
) -> bytes:
    cap = isolation.MAX_ARTIFACT if compiling else isolation.MAX_OUTPUT
    cpu_s = 8 if compiling else 2
    timeout_s = 12 if compiling else 3
    env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C"} if compiling else {"LC_ALL": "C"}
    # Dynamic glibc binaries in containers may reserve virtual space above 512 MiB; cap execution at 1 GiB.
    as_bytes = None if compiling else _SUBPROCESS_AS_LIMIT_BYTES
    with (
        tempfile.TemporaryFile(dir=cwd) as inputs,
        tempfile.TemporaryFile(dir=cwd) as output,
        tempfile.TemporaryFile(dir=cwd) as errors,
    ):
        inputs.write(data)
        inputs.seek(0)
        with subprocess.Popen(
            command,
            cwd=cwd,
            stdin=inputs,
            stdout=output,
            stderr=errors,
            env=env,
            start_new_session=True,
            preexec_fn=_limit_child(cpu_s=cpu_s, fsize=cap, as_bytes=as_bytes),
        ) as child:
            try:
                status = child.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired as exc:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
                raise isolation.CandidateError("timeout", "Wall-clock limit exceeded") from exc
        errors.seek(0)
        diagnostic = errors.read(1024).decode(errors="replace").strip()
        if (
            output.seek(0, os.SEEK_END) >= cap
            or errors.seek(0, os.SEEK_END) >= cap
            or status in (-signal.SIGXFSZ, 128 + signal.SIGXFSZ)
        ):
            raise isolation.CandidateError("output_limit", "Output exceeded the limit")
        if status in (-signal.SIGKILL, 128 + signal.SIGKILL, -signal.SIGXCPU, 128 + signal.SIGXCPU):
            raise isolation.CandidateError("timeout", "CPU limit exceeded or process was killed")
        if status:
            raise isolation.CandidateError(
                "compile_error" if compiling else "runtime_error", diagnostic or f"Exit {status}"
            )
        output.seek(0)
        return output.read(cap)


def _compile_and_run_subprocess(source: str, driver: str, signature: str, inputs: bytes, folder: Path) -> bytes:
    if len(source.encode()) > isolation.MAX_SOURCE:
        raise isolation.CandidateError("compile_error", "Answer exceeds the source size limit")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        work = Path(tmp)
        unit_c = work / "unit.c"
        unit_o = work / "unit.o"
        driver_c = work / "driver.c"
        driver_o = work / "driver.o"
        exe = work / "program"
        unit_c.write_text(f"#include <stdint.h>\n#include <stddef.h>\n{signature};\n{source}", encoding="utf-8")
        driver_c.write_text(driver, encoding="utf-8")
        _run_limited_subprocess(
            [
                "gcc",
                "-std=c11",
                "-O2",
                "-pipe",
                "-fno-lto",
                "-Werror=implicit-function-declaration",
                "-c",
                str(unit_c),
                "-o",
                str(unit_o),
            ],
            compiling=True,
            cwd=work,
        )
        _run_limited_subprocess(
            [
                "gcc",
                "-std=c11",
                "-O2",
                "-pipe",
                "-fno-lto",
                "-c",
                str(driver_c),
                "-o",
                str(driver_o),
            ],
            compiling=True,
            cwd=work,
        )
        _run_limited_subprocess(
            ["gcc", "-Wl,-z,noexecstack", "-o", str(exe), str(unit_o), str(driver_o)],
            compiling=True,
            cwd=work,
        )
        exe.chmod(0o500)
        return _run_limited_subprocess([str(exe)], compiling=False, data=inputs, cwd=work)


def _grade_with_backend(
    answer: str,
    ref: _CachedReference,
    folder: Path,
    *,
    backend: Literal["bwrap", "subprocess"],
) -> dict[str, Any]:
    if backend == "bwrap":
        return pilot.grade_answer(answer, ref.item, ref.driver, ref.inputs, ref.expected, folder)
    source = _strip_single_fence(answer)
    try:
        actual = _compile_and_run_subprocess(source, ref.driver, ref.item.signature, ref.inputs, folder)
    except isolation.CandidateError as exc:
        return {"status": exc.status, "detail": str(exc)[:1000]}
    if actual == ref.expected:
        return {"status": "passed"}
    if len(actual) != len(ref.expected):
        return {"status": "wrong_output", "detail": "unexpected output length"}
    offset = next(i for i, pair in enumerate(zip(actual, ref.expected, strict=True)) if pair[0] != pair[1])
    return {
        "status": "wrong_output",
        "case_index": offset // 84,
        "mismatch": "return_value" if offset % 84 < 4 else "buffer",
    }


def _load_train_specs() -> dict[str, tuple[Any, int | None, bytes | None]]:
    """Strictly the verified GCC training functions (180 sft-train + 240 rl_pool) — never validation, dev, or held-out."""
    specs = [row for module in build_sft.MODULES for row in module.items()]
    splits = build_sft.partition(specs)
    train_map: dict[str, tuple[Any, int | None, bytes | None]] = {
        item.id: (item, gold_ret, gold_payload) for item, gold_ret, gold_payload in specs if splits[item.id] == "train"
    }
    for item in load_rl_pool_items():
        if item.id in train_map:
            raise ValueError(f"Duplicate training item id {item.id!r} between build_sft and rl_pool")
        train_map[item.id] = (item, None, None)
    return train_map


class DecompilationEnvironment(EnvironmentBase):
    """Single-turn execution-graded x86-64 C11 decompilation environment over the GCC training function pool."""

    DEFAULT_MAX_TURNS = 1
    requires_answer = False
    SHAPING_COMPONENTS = ("length_cap_penalty",)
    LENGTH_CUTOFF_NUDGE = "Your response hit the token limit. Return one complete C11 function definition."
    EMPTY_TURN_NUDGE = "Your response was empty. Return one complete C11 function definition."

    def __init__(
        self,
        *,
        case_seed: int = build_sft.SEED,
        sandbox_mode: SandboxMode = "auto",
        length_cap_penalty: float = 0.0,
        first_c_block: bool = True,
        **kwargs: Any,
    ):
        if sandbox_mode not in _VALID_SANDBOX_MODES:
            raise ValueError(f"sandbox_mode must be one of {_VALID_SANDBOX_MODES}, got {sandbox_mode!r}")
        require_finite(type(self).__name__, ge=0, le=1, length_cap_penalty=length_cap_penalty)
        super().__init__(**kwargs)
        self.case_seed = int(case_seed)
        self.sandbox_mode: SandboxMode = sandbox_mode
        self.length_cap_penalty = float(length_cap_penalty)
        self.first_c_block = bool(first_c_block)
        self._train_specs = _load_train_specs()
        self._ref_cache: dict[str, _CachedReference] = {}
        self._resolved_backend: Literal["bwrap", "subprocess"] | None = None

    def _resolve_backend(self) -> Literal["bwrap", "subprocess"]:
        if self._resolved_backend is not None:
            return self._resolved_backend
        if self.sandbox_mode in ("bwrap", "subprocess"):
            self._resolved_backend = self.sandbox_mode
            return self._resolved_backend
        if self._probe_sandbox("bwrap"):
            self._resolved_backend = "bwrap"
            return self._resolved_backend
        if self._probe_sandbox("subprocess"):
            logger.warning(
                "DecompilationEnvironment: bwrap sandbox unavailable in this runtime; falling back to "
                "resource-limited subprocess grading."
            )
            self._resolved_backend = "subprocess"
            return self._resolved_backend
        raise RuntimeError(
            "DecompilationEnvironment could not run either bwrap or subprocess GCC grading. "
            "Ensure x86-64 gcc is installed and working."
        )

    @staticmethod
    def _probe_sandbox(backend: Literal["bwrap", "subprocess"]) -> bool:
        signature = "int32_t f(int32_t x, int32_t y)"
        source = "int32_t f(int32_t x, int32_t y) { return x + y; }"
        driver = (
            pilot.DRIVER.read_text().replace("PILOT_PROTOTYPE", signature).replace("PILOT_CALL", pilot.CALLS["scalar"])
        )
        inputs = struct.pack("<III", 3, 4, 0)
        expected_prefix = struct.pack("<i", 7)
        try:
            with tempfile.TemporaryDirectory(prefix="halo-decomp-probe-") as tmp:
                folder = Path(tmp)
                if backend == "bwrap":
                    exe = isolation.compile_program(source, driver, signature, folder)
                    actual = isolation.run_program(exe, inputs, folder)
                else:
                    actual = _compile_and_run_subprocess(source, driver, signature, inputs, folder)
            return len(actual) == 84 and actual[:4] == expected_prefix
        except (OSError, RuntimeError, subprocess.SubprocessError, isolation.CandidateError):
            return False

    def verify_backend(self) -> None:
        super().verify_backend()
        backend = self._resolve_backend()
        if not self._probe_sandbox(backend):
            raise RuntimeError(
                f"DecompilationEnvironment backend {backend!r} failed its GCC compile-and-run smoke test."
            )

    def _get_reference(self, item_id: str) -> _CachedReference:
        cached = self._ref_cache.get(item_id)
        if cached is not None:
            return cached
        item, gold_return, gold_payload = self._train_specs[item_id]
        vectors = list(decomp_corpus.cases(item, self.case_seed))
        inputs = b"".join(struct.pack("<III", x, y, len(p)) + p for x, y, p in vectors)
        driver = (
            pilot.DRIVER.read_text()
            .replace("PILOT_PROTOTYPE", item.signature)
            .replace("PILOT_CALL", pilot.CALLS[item.kind])
        )
        backend = self._resolve_backend()
        with tempfile.TemporaryDirectory(prefix="halo-decomp-ref-") as tmp:
            folder = Path(tmp)
            if backend == "bwrap":
                exe = isolation.compile_program(item.source, driver, item.signature, folder)
                expected = isolation.run_program(exe, inputs, folder)
            else:
                expected = _compile_and_run_subprocess(item.source, driver, item.signature, inputs, folder)
        if len(expected) != len(vectors) * 84:
            raise RuntimeError(f"Reference output length mismatch for train item {item_id}")
        if gold_return is not None and gold_payload is not None:
            witness = struct.pack("<i", gold_return) + b"\xa5" * 8 + gold_payload + b"\xa5" * (72 - len(gold_payload))
            if expected[:84] != witness:
                raise RuntimeError(f"Reference output witness mismatch for train item {item_id}")
        cached = _CachedReference(item=item, driver=driver, inputs=inputs, expected=expected)
        self._ref_cache[item_id] = cached
        return cached

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        ctx = context or {}
        prompt_id = ctx.get("id")
        if not isinstance(prompt_id, str) or "-" not in prompt_id:
            raise ValueError(
                f"DecompilationEnvironment requires context['id'] formatted as '<item_id>-<variant>', got {prompt_id!r}. "
                "Add 'id' to context_fields."
            )
        item_id, _, variant = prompt_id.partition("-")
        if item_id not in self._train_specs:
            raise ValueError(
                f"DecompilationEnvironment refused non-training item {item_id!r} (prompt id {prompt_id!r}): "
                "only verified GCC training functions are admitted."
            )
        if variant not in _VALID_VARIANTS:
            raise ValueError(
                f"DecompilationEnvironment refused unknown variant {variant!r} (prompt id {prompt_id!r}); "
                f"expected one of {sorted(_VALID_VARIANTS)}."
            )
        item = self._train_specs[item_id][0]
        return self._init_trajectory(
            prompt,
            ctx,
            extra_info={
                "decomp_prompt_id": prompt_id,
                "decomp_item_id": item_id,
                "decomp_variant": variant,
                "slices": {"stage": f"stage{item.stage}", "variant": variant},
            },
        )

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        ctx = context or {}
        if ctx.get("finish_reason") in ENGINE_CUT_FINISH_REASONS:
            return self._recover_length_cutoff(
                trajectory, in_tool_call=bool(ctx.get(CUT_TOOL_CALLS_KEY)), last_turn=True
            )
        if not (action or "").strip():
            return self._recover_empty_turn(trajectory, last_turn=True)
        trajectory.info[COMPLETED_KEY] = True
        return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info={})

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        if trajectory.info.get("length_cutoff"):
            trajectory.info["decomp_status"] = "length_capped"
            shaping = {"length_cap_penalty": -self.length_cap_penalty} if self.length_cap_penalty else {}
            return EpisodeGrade(0.0, shaping=shaping)
        if trajectory.info.get("empty"):
            trajectory.info["decomp_status"] = "empty"
            return EpisodeGrade(0.0)
        assistant = trajectory.last_assistant_message()
        raw_answer = assistant.content if assistant is not None else ""
        candidate = pilot.extract_first_c_block(raw_answer) if self.first_c_block else raw_answer
        if not candidate.strip():
            trajectory.info["decomp_status"] = "empty"
            return EpisodeGrade(0.0)
        item_id = trajectory.info["decomp_item_id"]
        try:
            ref = self._get_reference(item_id)
            backend = self._resolve_backend()
            with tempfile.TemporaryDirectory(prefix="halo-decomp-grade-") as tmp:
                verdict = _grade_with_backend(candidate, ref, Path(tmp), backend=backend)
        except Exception as exc:  # grader/toolchain infra fault must invalidate rather than poison the baseline
            logger.error("Decompilation grader infrastructure failure on %s: %s", item_id, exc)
            trajectory.info["decomp_status"] = "grader_error"
            return self._invalid_grade(trajectory, f"decompilation grader error: {exc}")
        status = str(verdict.get("status", "unknown"))
        trajectory.info["decomp_status"] = status
        return EpisodeGrade(1.0 if status == "passed" else 0.0)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        status = trajectory.info.get("decomp_status", "unknown")
        metrics["outcome/passed"] = 1.0 if status == "passed" else 0.0
        metrics["outcome/compile_error"] = 1.0 if status == "compile_error" else 0.0
        metrics["outcome/wrong_output"] = 1.0 if status == "wrong_output" else 0.0
        metrics["outcome/runtime_error"] = 1.0 if status in ("runtime_error", "timeout", "output_limit") else 0.0
        metrics["outcome/length_capped"] = 1.0 if status == "length_capped" else 0.0
        return metrics


def register_decompilation_environment(*, override: bool = True) -> None:
    register_environment("decompilation", lambda env_config: DecompilationEnvironment(**env_config), override=override)
