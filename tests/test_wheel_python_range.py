from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_wheel_python_range.py"
SPEC = importlib.util.spec_from_file_location("check_wheel_python_range", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
checker = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = checker
SPEC.loader.exec_module(checker)


def tags(kind: str, named: str, *declared: str) -> list[str]:
    wheel_file = "Wheel-Version: 1.0\n" + "".join(f"Tag: {tag}\n" for tag in declared)
    return checker.wheel_tags(f"dinkster_aimdo-0.6.2-{named}.whl", wheel_file, kind)


class WheelTagTests(unittest.TestCase):
    def test_accepts_the_tags_the_release_builds(self) -> None:
        linux = ("cp312-abi3-manylinux2014_x86_64", "cp312-abi3-manylinux_2_17_x86_64")
        # A repaired Linux wheel names two platforms, in either order.
        self.assertEqual(tags("native", "cp312-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64", *linux), list(linux))
        self.assertEqual(tags("native", "cp312-abi3-win_arm64", "cp312-abi3-win_arm64"), ["cp312-abi3-win_arm64"])
        self.assertEqual(tags("stub", "py3-none-any", "py3-none-any"), ["py3-none-any"])

    def test_rejects_other_tags(self) -> None:
        rejected = {
            "no declared tag": ("native", "cp312-abi3-win_amd64"),
            "name and declaration differ": ("native", "cp312-abi3-win_amd64", "cp312-abi3-win_arm64"),
            "name has a tag more": (
                "native", "cp312-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64", "cp312-abi3-manylinux2014_x86_64"),
            "older interpreter": ("native", "cp311-abi3-win_amd64", "cp311-abi3-win_amd64"),
            "version-specific ABI": ("native", "cp312-cp312-win_amd64", "cp312-cp312-win_amd64"),
            "mixed interpreters": (
                "native", "cp312.cp313-abi3-win_amd64", "cp312-abi3-win_amd64", "cp313-abi3-win_amd64"),
            "mixed ABIs": ("native", "cp312-abi3.cp312-win_amd64", "cp312-abi3-win_amd64", "cp312-cp312-win_amd64"),
            "mixed machines": (
                "native", "cp312-abi3-manylinux2014_x86_64.manylinux2014_aarch64",
                "cp312-abi3-manylinux2014_x86_64", "cp312-abi3-manylinux2014_aarch64"),
            "mixed systems": (
                "native", "cp312-abi3-manylinux2014_x86_64.musllinux_1_2_x86_64",
                "cp312-abi3-manylinux2014_x86_64", "cp312-abi3-musllinux_1_2_x86_64"),
            "unknown machine": ("native", "cp312-abi3-linux_riscv64", "cp312-abi3-linux_riscv64"),
            "native wheel for any platform": ("native", "cp312-abi3-any", "cp312-abi3-any"),
            "stub for one platform": ("stub", "py3-none-win_amd64", "py3-none-win_amd64"),
            "stub for one interpreter": ("stub", "cp312-none-any", "cp312-none-any"),
        }
        for reason, arguments in rejected.items():
            with self.subTest(reason), self.assertRaises(SystemExit):
                tags(*arguments)


if __name__ == "__main__":
    unittest.main()
