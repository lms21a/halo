"""Compile and run recovered C in fresh Linux user, mount, network and PID namespaces."""

import ctypes
import errno
import json
import os
import platform
import signal
import subprocess
import tempfile
from functools import cache
from pathlib import Path

MAX_SOURCE = 64 * 1024
MAX_ARTIFACT = 4 * 1024 * 1024
MAX_OUTPUT = 256 * 1024


class CandidateError(Exception):
    """A particular answer failed to build or run within the grader's limits."""

    def __init__(self, status: str, message: str):
        super().__init__(message)
        self.status = status


@cache
def _syscall_filter(compiling: bool) -> bytes:
    # Bubblewrap installs this filter before the initial exec. Static libc needs a
    # few startup calls even for a function that only reads stdin and writes stdout.
    seccomp = ctypes.CDLL("libseccomp.so.2")
    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    seccomp.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    seccomp.seccomp_export_bpf.argtypes = [ctypes.c_void_p, ctypes.c_int]
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
    context = seccomp.seccomp_init(0x00050000 | errno.EPERM)  # SCMP_ACT_ERRNO
    if not context:
        raise RuntimeError("libseccomp could not initialize the syscall filter")
    try:
        allowed = (
            "execve read write readv writev fstat newfstatat lseek close exit exit_group "
            "brk mmap munmap mprotect mremap madvise arch_prctl set_tid_address set_robust_list "
            "rseq uname prlimit64 getrandom readlink readlinkat rt_sigaction rt_sigprocmask "
            "rt_sigreturn futex clock_gettime getpid gettid"
        )
        if compiling:
            # GCC pipes cc1 output into as. Permit its children and file access in
            # the toolchain mount, but keep keyrings, sockets and namespaces closed.
            allowed += (
                " fork vfork wait4 waitid openat access faccessat faccessat2 stat lstat "
                "fchmod chmod unlink unlinkat pread64 pwrite64 fcntl pipe pipe2 dup dup2 dup3 "
                "getrusage times sysinfo getcwd getdents64 getuid geteuid getgid getegid "
                "sigaltstack ioctl"
            )
        for name in allowed.split():
            number = seccomp.seccomp_syscall_resolve_name(name.encode())
            if number < 0 or seccomp.seccomp_rule_add(context, 0x7FFF0000, number, 0) != 0:  # SCMP_ACT_ALLOW
                raise RuntimeError(f"libseccomp could not allow {name}")
        with tempfile.TemporaryFile() as rules:
            if seccomp.seccomp_export_bpf(context, rules.fileno()) != 0:
                raise RuntimeError("libseccomp could not export the syscall filter")
            rules.seek(0)
            return rules.read()
    finally:
        seccomp.seccomp_release(context)


def _sandbox(command, mounts, folder, *, compiling, data=b""):
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("The pilot requires x86-64 Linux")
    cap = MAX_ARTIFACT if compiling else MAX_OUTPUT
    cpu = 8 if compiling else 2
    argv = [
        "/usr/bin/prlimit",
        f"--cpu={cpu}:{cpu}",
        "--as=536870912:536870912",
        f"--fsize={cap}:{cap}",
        "--nofile=64:64",
        "--core=0:0",
        "--",
        "/usr/bin/bwrap",
        "--unshare-all",
        "--unshare-user",
        "--die-with-parent",
        "--new-session",
        "--cap-drop",
        "ALL",
        "--clearenv",
    ]
    if compiling:
        for directory in ("/usr/bin", "/usr/include", "/usr/lib", "/usr/lib64"):
            argv += ["--ro-bind", directory, directory]
        for directory in ("bin", "lib", "lib64"):
            argv += ["--symlink", "usr/" + directory, "/" + directory]
        argv += ["--setenv", "PATH", "/usr/bin", "--dev-bind", "/dev/null", "/dev/null"]
        command = ["/usr/bin/prlimit", "--nproc=16:16", "--", *command]
    for mode, source, target in mounts:
        argv += [mode, str(source), target]
    argv += ["--remount-ro", "/"]
    with (
        tempfile.TemporaryFile(dir=folder) as rules,
        tempfile.TemporaryFile(dir=folder) as status_file,
        tempfile.TemporaryFile(dir=folder) as inputs,
        tempfile.TemporaryFile(dir=folder) as output,
        tempfile.TemporaryFile(dir=folder) as errors,
    ):
        rules.write(_syscall_filter(compiling))
        rules.seek(0)
        passed = (rules.fileno(), status_file.fileno())
        argv += ["--as-pid-1", "--seccomp", str(rules.fileno()), "--json-status-fd", str(status_file.fileno())]
        inputs.write(data)
        inputs.seek(0)
        # The host files bound writable are individual size-limited artifacts.
        # There is no writable directory, /proc, host home, or inherited environment.
        with subprocess.Popen(
            [*argv, "--", *command],
            stdin=inputs,
            stdout=output,
            stderr=errors,
            pass_fds=passed,
            env={"LC_ALL": "C"},
            start_new_session=True,
        ) as child:
            try:
                status = child.wait(timeout=12 if compiling else 3)
            except subprocess.TimeoutExpired as timeout:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
                raise CandidateError("timeout", "Wall-clock limit exceeded") from timeout
        errors.seek(0)
        diagnostic = errors.read(1024).decode(errors="replace").strip()
        status_file.seek(0)
        if not any("exit-code" in json.loads(line) for line in status_file):
            raise RuntimeError(f"Sandbox setup failed: {diagnostic or status}")
        if (
            output.seek(0, os.SEEK_END) >= cap
            or errors.seek(0, os.SEEK_END) >= cap
            or status in (-signal.SIGXFSZ, 128 + signal.SIGXFSZ)
        ):
            raise CandidateError("output_limit", "Sandbox output exceeded the limit")
        if status in (-signal.SIGKILL, 128 + signal.SIGKILL, -signal.SIGXCPU, 128 + signal.SIGXCPU):
            raise CandidateError("timeout", "Sandbox CPU limit exceeded or process was killed")
        if status:
            raise CandidateError("compile_error" if compiling else "runtime_error", diagnostic or f"Exit {status}")
        output.seek(0)
        return output.read(cap)


def _compile(source, folder, optimization):
    unit = folder / "unit.c"
    unit.write_text(source)
    obj = folder / "unit.o"
    obj.touch()
    _sandbox(
        [
            "/usr/bin/gcc",
            "-std=c11",
            "-" + optimization,
            "-pipe",
            "-fno-lto",
            "-Werror=implicit-function-declaration",
            "-c",
            "/unit.c",
            "-o",
            "/unit.o",
        ],
        [("--ro-bind", unit, "/unit.c"), ("--bind", obj, "/unit.o")],
        folder,
        compiling=True,
    )
    return obj.read_bytes()


@cache
def _library(name):
    # Calling ld directly keeps the linker from needing a writable directory for
    # collect2's temporary files. GCC supplies its distro-specific startup paths.
    path = Path(
        subprocess.check_output(
            ["/usr/bin/gcc", f"-print-file-name={name}"],
            text=True,
            env={"PATH": "/usr/bin", "LC_ALL": "C"},
        ).strip()
    ).resolve()
    if not path.is_file() or not path.is_relative_to("/usr/lib"):
        raise RuntimeError(f"GCC's static linking files are missing ({name})")
    return str(path)


def link_reference(obj: bytes, driver: str, folder: Path) -> bytes:
    """Link the supplied function object with a separately compiled trusted driver."""
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        work = Path(temp)
        try:
            driver_obj = _compile(driver, work, "O2")
        except CandidateError as exc:
            raise RuntimeError(f"Could not compile the grader driver: {exc}") from exc
        candidate = work / "candidate.o"
        candidate.write_bytes(obj)
        harness = work / "driver.o"
        harness.write_bytes(driver_obj)
        exe = work / "program"
        exe.touch()
        _sandbox(
            [
                "/usr/bin/ld",
                "-static",
                "-z",
                "noexecstack",
                "-o",
                "/program",
                *map(_library, ("crt1.o", "crti.o", "crtbeginT.o")),
                "/candidate.o",
                "/driver.o",
                "--start-group",
                *map(_library, ("libc.a", "libgcc.a", "libgcc_eh.a")),
                "--end-group",
                *map(_library, ("crtend.o", "crtn.o")),
            ],
            [
                ("--ro-bind", candidate, "/candidate.o"),
                ("--ro-bind", harness, "/driver.o"),
                ("--bind", exe, "/program"),
            ],
            work,
            compiling=True,
        )
        return exe.read_bytes()


def compile_program(source: str, driver: str, signature: str, folder: Path, optimization: str = "O2") -> bytes:
    """Compile one recovered function using its required prototype and link its grader."""
    if optimization not in ("O0", "O2"):
        raise ValueError(f"Invalid optimization level {optimization}")
    if len(source.encode()) > MAX_SOURCE:
        raise CandidateError("compile_error", "Answer exceeds the source size limit")
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        prefix = f"#include <stdint.h>\n#include <stddef.h>\n{signature};\n"
        obj = _compile(prefix + source, Path(temp), optimization)
        return link_reference(obj, driver, folder)


def run_program(program: bytes, data: bytes, folder: Path) -> bytes:
    """Execute a statically linked function grader with only its input and binary."""
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        exe = Path(temp) / "program"
        exe.write_bytes(program)
        exe.chmod(0o500)
        return _sandbox(["/program"], [("--ro-bind", exe, "/program")], folder, compiling=False, data=data)
