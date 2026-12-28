#!/usr/bin/env python3
"""Check one dinkster-aimdo wheel against the running Python.

The wheel must declare Python 3.12 or newer and carry the expected tag. Python
3.12 and newer must install it and import the package from the installed
files; older Pythons must be refused by pip.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

MINIMUM_PYTHON = (3, 12)
REQUIRES_PYTHON = "Requires-Python: >=3.12"
KINDS = {
    # kind: (wheel tag prefix, native libraries in the wheel)
    "native": ("Tag: cp312-abi3-", 1),
    "stub": ("Tag: py3-none-any", 0),
}
REFUSALS = ("requires a different Python", "is not a supported wheel on this platform")


def check_wheel(wheel: Path, kind: str) -> None:
    tag, native_count = KINDS[kind]
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        info = {
            Path(name).name: archive.read(name).decode()
            for name in names
            if Path(name).parent.name.endswith(".dist-info")
        }
    if REQUIRES_PYTHON not in info["METADATA"].splitlines():
        raise SystemExit(f"{wheel.name} does not declare {REQUIRES_PYTHON!r}")
    tags = [line for line in info["WHEEL"].splitlines() if line.startswith("Tag: ")]
    # A repaired Linux wheel names each platform it suits in a tag of its own.
    if not tags or not all(line.startswith(tag) for line in tags):
        raise SystemExit(f"{wheel.name} has tags {tags}, expected each to start {tag!r}")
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
    if sys.version_info < MINIMUM_PYTHON:
        if install.returncode == 0:
            raise SystemExit(f"{wheel.name} installed on Python {sys.version.split()[0]}")
        if not any(refusal in install.stderr for refusal in REFUSALS):
            raise SystemExit("pip failed for a reason other than the Python version")
        print(f"refused on Python {sys.version.split()[0]}: {wheel.name}")
        return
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
