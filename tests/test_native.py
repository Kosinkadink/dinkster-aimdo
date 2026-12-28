"""Builds each test in tests/native with the library's sources and runs it."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
COMPILER = shutil.which("cc") or shutil.which("gcc")


@unittest.skipUnless(sys.platform == "linux" and COMPILER, "needs Linux and a C compiler")
class NativeTests(unittest.TestCase):
    def test_native_checks_pass(self) -> None:
        # Everything but the file that installs the hooks into a loaded CUDA.
        sources = [
            str(path)
            for directory in ("src", "src-posix")
            for path in sorted((REPO_ROOT / directory).glob("*.c"))
            if path.name != "cuda-funchooks.c"
        ]
        tests = sorted((REPO_ROOT / "tests" / "native").glob("*.c"))
        self.assertTrue(tests)
        for test in tests:
            with self.subTest(test.stem), tempfile.TemporaryDirectory() as directory:
                binary = Path(directory) / test.stem
                subprocess.run(
                    [COMPILER, "-O1", "-g", "-pthread", "-DAIMDO_CUDA", f"-I{REPO_ROOT / 'src'}", "-o", str(binary),
                     *sources, str(test), "-ldl"],
                    check=True,
                )
                result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=300)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr[-2000:])
                self.assertNotIn("FAIL", result.stdout)
                self.assertIn("PASS", result.stdout)


if __name__ == "__main__":
    unittest.main()
