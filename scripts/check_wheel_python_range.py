#!/usr/bin/env python3
"""Check one dinkster-aimdo wheel against the running Python.

The wheel must declare Python 3.12 or newer and carry the expected tags, the
same in its file name and in its WHEEL file. The running Python must install it
and import the package from the installed files. A stub wheel must also import
without its library and report that from init.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

REQUIRES_PYTHON = "Requires-Python: >=3.12"
KINDS = {
    # kind: (interpreter and ABI of every tag, native libraries in the wheel)
    "native": ("cp312-abi3", 1),
    "stub": ("py3-none", 0),
}
MACHINES = ("x86_64", "aarch64", "amd64", "arm64")
# What a host may rely on where the stub is installed: every module that needs no torch
# imports, and init says there is no library instead of raising.
STUB_CONTRACT = """
from dinkster_aimdo import control, host_buffer, malloc_graph, model_mmap, model_vbar, storage, vram_buffer
assert control.init() is False and control.lib is None
assert control.init_devices([0]) is False
"""


def wheel_tags(name: str, wheel_file: str, kind: str) -> list[str]:
    """Returns the tags of a wheel, given its file name and the text of its WHEEL file.

    The two must name the same tags. Every tag has the interpreter and ABI of the kind. A
    native wheel may name several platforms, as a repaired Linux wheel does, but they are all
    one system on one machine; a stub wheel suits any platform.
    """
    python, abi, platform = name.removesuffix(".whl").split("-")[-3:]
    named = {f"{p}-{a}-{q}" for p in python.split(".") for a in abi.split(".") for q in platform.split(".")}
    declared = {line.removeprefix("Tag: ") for line in wheel_file.splitlines() if line.startswith("Tag: ")}
    if not declared or named != declared:
        raise SystemExit(f"{name} is named for {sorted(named)} and declares {sorted(declared)}")
    expected = KINDS[kind][0]
    for tag in declared:
        if tag.rsplit("-", 1)[0] != expected:
            raise SystemExit(f"{name} has tag {tag}, expected each to be {expected}")
    platforms = {tag.rsplit("-", 1)[1] for tag in declared}
    if kind == "stub":
        if platforms != {"any"}:
            raise SystemExit(f"{name} is not for any platform: {sorted(declared)}")
        return sorted(declared)
    targets = {
        (re.match("[a-z]*", platform)[0], next((machine for machine in MACHINES if platform.endswith("_" + machine)), None))
        for platform in platforms
    }
    if len(targets) != 1 or None in next(iter(targets)):
        raise SystemExit(f"{name} is not for one system on one known machine: {sorted(declared)}")
    return sorted(declared)


def check_wheel(wheel: Path, kind: str) -> None:
    native_count = KINDS[kind][1]
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        info = {
            Path(name).name: archive.read(name).decode()
            for name in names
            if Path(name).parent.name.endswith(".dist-info")
        }
    if REQUIRES_PYTHON not in info["METADATA"].splitlines():
        raise SystemExit(f"{wheel.name} does not declare {REQUIRES_PYTHON!r}")
    tags = wheel_tags(wheel.name, info["WHEEL"], kind)
    native = [name for name in names if name.endswith((".so", ".dll"))]
    if len(native) != native_count:
        raise SystemExit(f"{wheel.name} holds native libraries {native}, expected {native_count}")

    install = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", str(wheel)],
        capture_output=True,
        text=True,
        check=False,
    )
    sys.stdout.write(install.stdout)
    sys.stderr.write(install.stderr)
    if install.returncode != 0:
        raise SystemExit(f"{wheel.name} did not install on Python {sys.version.split()[0]}")

    # Import from an empty directory so a source checkout cannot stand in for
    # the installed files.
    with tempfile.TemporaryDirectory() as directory:
        imported = subprocess.run(
            [sys.executable, "-c", "import dinkster_aimdo.control as c; print(c.__file__)"],
            capture_output=True,
            text=True,
            cwd=directory,
            check=True,
        ).stdout.strip()
        if kind == "stub":
            subprocess.run([sys.executable, "-c", STUB_CONTRACT], cwd=directory, check=True)
    installed = subprocess.run(
        [sys.executable, "-m", "pip", "show", "dinkster-aimdo"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    location = next(
        line.split(": ", 1)[1] for line in installed.splitlines() if line.startswith("Location: ")
    )
    if Path(imported).resolve().parent.parent != Path(location).resolve():
        raise SystemExit(f"imported {imported}, not the files installed under {location}")
    print(f"installed on Python {sys.version.split()[0]}: {wheel.name}, {tags}, {native}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=sorted(KINDS), required=True)
    parser.add_argument("directory", type=Path, help="directory holding exactly one wheel")
    args = parser.parse_args()
    wheels = sorted(args.directory.glob("*.whl"))
    if len(wheels) != 1:
        raise SystemExit(f"expected one wheel in {args.directory}, found {[w.name for w in wheels]}")
    check_wheel(wheels[0], args.kind)


if __name__ == "__main__":
    main()
