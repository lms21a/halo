"""Disassemble and package a position-independent function and its local constants."""

import re
import subprocess

VARIANTS = ("gcc-O0", "gcc-O2", "gcc-O3", "clang-O2")
# Keeping constants in the same image preserves the instruction displacements
# when the grader's static linker places it next to the C test driver.
LAYOUT = """SECTIONS {
    . = 0;
    .text : { *(.text .text.*) }
    .rodata : { *(.rodata .rodata.*) }
    /DISCARD/ : { *(.note.GNU-stack) *(.comment) *(.llvm_addrsig) }
}
ASSERT(f == 0, "function must start the image")
"""


def output(*command):
    return subprocess.check_output(command, text=True)


def compile_variant(source, variant, folder):
    compiler, level = variant.split("-")
    obj = folder / "reference.o"
    flags = [
        "-m64",
        "-march=x86-64",
        "-std=c11",
        "-ffreestanding",
        "-fPIC",
        "-fno-stack-protector",
        "-fcf-protection=none",
        "-fno-jump-tables",
        "-fno-asynchronous-unwind-tables",
        "-fno-unwind-tables",
    ]
    if compiler == "gcc":
        flags.append("-fno-tree-switch-conversion")
    subprocess.run(
        [compiler, "-" + level, *flags, "-c", "-x", "c", "-", "-o", obj], input=source, text=True, check=True
    )

    # Reject calls to libc, outlined helpers, writable state and absolute addresses.
    functions = [s.split()[-1] for s in output("nm", "--defined-only", obj).splitlines() if " t " in s.lower()]
    if functions != ["f"] or output("nm", "-u", obj).strip():
        raise ValueError("expected one self-contained function with no undefined symbols")
    sections = output("objdump", "-h", obj)
    alloc = re.findall(r"^\s*\d+\s+(\S+)\s+([0-9a-f]+).*?2\*\*(\d+)\n[^\n]*\bALLOC\b", sections, re.M)
    alignment = 1
    for name, size, exponent in alloc:
        if int(size, 16):
            if name != ".text" and not (name == ".rodata" or name.startswith(".rodata.")):
                raise ValueError(f"unexpected allocated section {name}")
            alignment = max(alignment, 1 << int(exponent))
    relocations = re.findall(r"\bR_X86_64_\w+", output("objdump", "-r", obj))
    if set(relocations) - {"R_X86_64_PC32"}:
        raise ValueError("unexpected non-PC-relative relocation")

    layout = folder / "layout.ld"
    layout.write_text(LAYOUT)
    view = folder / "function.elf"
    subprocess.run(["ld", "--build-id=none", "-x", "-T", layout, "-o", view, obj], check=True)
    assembly = (
        output("objdump", "-d", "-M", "intel", "--no-show-raw-insn", "--disassemble=f", view)
        .split("<f>:", 1)[1]
        .strip()
    )
    if any(name.startswith(".rodata") and int(size, 16) for name, size, _ in alloc):
        constants = (
            output("objdump", "-s", "-j", ".rodata", view).split("Contents of section .rodata:\n", 1)[1].rstrip()
        )
        assembly += "\n\nRead-only bytes at the displayed hexadecimal addresses:\n" + constants

    blob = folder / "function.bin"
    subprocess.run(["objcopy", "-O", "binary", "-j", ".text", "-j", ".rodata", view, blob], check=True)
    subprocess.run(
        [
            "objcopy",
            "-I",
            "binary",
            "-O",
            "elf64-x86-64",
            "-B",
            "i386:x86-64",
            "--strip-all",
            "--set-section-alignment",
            f".data={alignment}",
            "--rename-section",
            ".data=.text,alloc,load,readonly,code,contents",
            "--add-symbol",
            "f=.text:0,global,function",
            blob,
            obj,
        ],
        check=True,
    )
    return assembly, obj.read_bytes()
