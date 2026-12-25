"""Binary hygiene, Mach-O signature, NEON ISA, reg-31 scan, and privacy/CI checks."""

from __future__ import annotations

import pathlib
import re
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BINARY = REPO_ROOT / "dist" / "tsfilter_arm64"

PRIVATE_PATH_RE = re.compile(
    "/"
    + "Users/[A-Za-z0-9_.-]+|"
    + "/"
    + "home/[A-Za-z0-9_.-]+|"
    + "/"
    + "Volumes/[A-Za-z0-9_.-]+|"
    + r"\$HOME/"
    + "dotfiles"
)
PERSONAL_EMAIL_RE = re.compile(
    r"[A-Za-z0-9._%+-]+@" + r"(?!users\.noreply\.github\.com)[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
)

TEXT_SUFFIXES = {
    ".py",
    ".c",
    ".h",
    ".sh",
    ".md",
    ".json",
    ".do",
    ".toml",
    ".txt",
    ".yml",
    ".yaml",
    ".csv",
}
EXACT_TEXT_NAMES = {"LICENSE"}


def test_binary_exists_and_size_under_64kib() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY}"
    size = BINARY.stat().st_size
    assert 0 < size <= 65536, f"Binary size {size} B exceeds 65536 B (64 KiB) budget"


def test_zero_external_symbols_nm_u() -> None:
    res = subprocess.run(["nm", "-u", str(BINARY)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"nm -u failed with exit {res.returncode}: {res.stderr}"
    assert res.stdout.strip() == "", f"Unexpected external symbols in {BINARY}:\n{res.stdout}"


def test_codesign_valid() -> None:
    res = subprocess.run(["codesign", "-vvv", str(BINARY)], capture_output=True, text=True, check=False)
    combined = res.stdout + "\n" + res.stderr
    assert res.returncode == 0 and "valid on disk" in combined, f"codesign failed:\n{combined}"


def test_neon_opcodes_hardware_timer_and_no_invalid_words() -> None:
    res = subprocess.run(["otool", "-tvj", str(BINARY)], capture_output=True, text=True, check=True)
    disasm = res.stdout

    bad_long = [ln for ln in disasm.splitlines() if "\t.long\t" in ln]
    assert bad_long == [], f"Illegal instruction words in disassembly:\n{bad_long[:10]}"

    for opcode in ("fmla.2d", "fmls.2d", "fmul.2d", "fadd.2d", "fsub.2d", "fdiv.2d", "fsqrt.2d", "dup.2d"):
        assert opcode in disasm, f"Expected 128-bit NEON FP64 opcode `{opcode}` missing from binary"

    assert "CNTVCT_EL0" in disasm or "cntvct_el0" in disasm.lower(), "CNTVCT_EL0 hardware timer missing"
    assert "CNTFRQ_EL0" in disasm or "cntfrq_el0" in disasm.lower(), "CNTFRQ_EL0 hardware counter frequency missing"
    assert "svc\t#0x80" in disasm, "Direct XNU syscall trap `svc #0x80` missing"


def test_zero_reg31_misuse_in_disassembly() -> None:
    res = subprocess.run(["otool", "-tvj", str(BINARY)], capture_output=True, text=True, check=True)
    allowed_sp_re = re.compile(
        r"^\t(?:(?:sub|add)\tsp, sp, #0x[0-9a-f]+|"
        r"add\tx\d+, sp, #0x[1-9a-f][0-9a-f]*|"
        r"(?:stp|ldp|str|ldr)\t.+,\s*\[sp(?:,\s*#-?0x[0-9a-f]+)?\]!?|"
        r"(?:stp|ldp|str|ldr)\t.+,\s*\[sp\],\s*#0x[0-9a-f]+)$",
        flags=re.IGNORECASE,
    )
    bad: list[str] = []
    for ln in res.stdout.splitlines():
        m = re.match(r"^[0-9a-f]{16}\t[0-9a-f]{8}(\t.*)$", ln)
        if not m:
            continue
        body = m.group(1)
        if re.search(r"\b(?:xzr|wzr)\b", body, flags=re.IGNORECASE):
            bad.append(ln)
            continue
        if re.search(r"\bsp\b", body, flags=re.IGNORECASE) and not allowed_sp_re.match(body):
            bad.append(ln)
    assert bad == [], "Forbidden register-31 (SP/XZR/WZR) instruction found:\n" + "\n".join(bad[:10])


def test_no_private_local_paths_personal_emails_or_workflows() -> None:
    workflows_dir = REPO_ROOT / ".github" / "workflows"
    if workflows_dir.exists():
        wf_files = list(workflows_dir.glob("*"))
        assert wf_files == [], f"Unexpected GitHub Actions workflows present: {wf_files}"

    # Scan compiled ARM64 binary bytes for leaked local paths
    bin_raw = BINARY.read_bytes()
    for needle in (b"/" + b"Users/", b"/" + b"home/", b"/" + b"Volumes/", b"$HOME/" + b"dotfiles"):
        assert needle not in bin_raw, f"Private path byte pattern {needle!r} found in {BINARY}"

    offenders: list[str] = []
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in {".git", "__pycache__", ".pytest_cache", ".ruff_cache", "dist", "build"} for part in path.parts):
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES and path.name not in EXACT_TEXT_NAMES:
            continue
        txt = path.read_text(encoding="utf-8", errors="ignore")
        for idx, line in enumerate(txt.splitlines(), start=1):
            if PRIVATE_PATH_RE.search(line) or PERSONAL_EMAIL_RE.search(line):
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{idx}: {line.strip()[:100]}")
    assert offenders == [], "Hardcoded private paths or personal emails found:\n" + "\n".join(offenders[:15])
