"""trim_pool() names one device, reports what the library measured, and says why nothing was trimmed."""
from __future__ import annotations

import ctypes
import unittest
from unittest import mock

from dinkster_aimdo import control

MIB = 2**20


class FakeLibrary:
    """Answers for device 1 only, with the bytes and the status a test sets."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, int]] = []
        self.answer = (0, 0, 0)

    def get_devctx(self, device_id: int) -> int | None:
        return 0x1000 + device_id if device_id == 1 else None

    def aimdo_pool_trim(self, devctx: int, shortfall: int, released: object, cached: object) -> int:
        self.calls.append((devctx, shortfall))
        status, gave, keeps = self.answer
        ctypes.cast(released, ctypes.POINTER(ctypes.c_uint64))[0] = gave
        ctypes.cast(cached, ctypes.POINTER(ctypes.c_uint64))[0] = keeps
        return status


class PoolTrimTests(unittest.TestCase):
    def setUp(self) -> None:
        self.library = FakeLibrary()
        patch = mock.patch.object(control, "lib", self.library)
        patch.start()
        self.addCleanup(patch.stop)

    def test_reports_the_bytes_the_library_measured_for_the_device_named(self) -> None:
        # More than 4 GiB each: the counts are not cut to 32 bits on the way.
        self.library.answer = (0, 5000 * MIB, 6000 * MIB)

        result = control.trim_pool(1, 256 * MIB)

        self.assertEqual(result, control.PoolTrim(released=5000 * MIB, cached=6000 * MIB, status="trimmed"))
        self.assertEqual(self.library.calls, [(0x1001, 256 * MIB)])

    def test_names_every_reason_nothing_was_trimmed(self) -> None:
        # The order of aimdo_pool_trim()'s results in src/control.c.
        names = ["trimmed", "not_needed", "nothing_cached", "capturing", "wrong_context", "inside_allocation", "unsupported", "failed",
                 "nothing_released"]
        for status, name in enumerate(names):
            self.library.answer = (status, 0, 0)
            self.assertEqual(control.trim_pool(1, MIB).status, name)

    def test_asks_the_library_nothing_without_a_shortfall(self) -> None:
        for shortfall in (0, -MIB):
            self.assertEqual(control.trim_pool(1, shortfall), control.PoolTrim(0, 0, "not_needed"))
        self.assertEqual(self.library.calls, [])

    def test_a_library_built_without_the_call_trims_nothing(self) -> None:
        self.library = mock.Mock(spec=["get_devctx"])
        self.library.get_devctx.return_value = 0x1001

        with mock.patch.object(control, "lib", self.library):
            self.assertEqual(control.trim_pool(1, MIB), control.PoolTrim(0, 0, "unsupported"))

    def test_refuses_a_device_the_library_was_not_started_on(self) -> None:
        for shortfall in (MIB, 0):
            with self.assertRaises(RuntimeError):
                control.trim_pool(0, shortfall)
        self.assertEqual(self.library.calls, [])

    def test_refuses_a_library_that_was_not_started(self) -> None:
        with mock.patch.object(control, "lib", None), self.assertRaises(RuntimeError):
            control.trim_pool(1, MIB)

    def test_graph_trim_uses_only_the_named_device_and_reports_unsupported(self) -> None:
        self.assertEqual(control.trim_graph_pool(1), "unsupported")
        self.library.aimdo_graph_pool_trim = mock.Mock(return_value=0)
        self.assertEqual(control.trim_graph_pool(1), "trimmed")
        self.library.aimdo_graph_pool_trim.assert_called_once_with(0x1001)
        self.library.aimdo_graph_pool_trim.return_value = 7
        self.assertEqual(control.trim_graph_pool(1), "failed")
        with self.assertRaises(RuntimeError):
            control.trim_graph_pool(0)


if __name__ == "__main__":
    unittest.main()
