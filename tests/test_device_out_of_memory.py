"""Only exhaustion the driver reported is raised as out of memory."""
from __future__ import annotations

import sys
import types
import unittest
from unittest import mock

from dinkster_aimdo import control, model_vbar, vram_buffer
from test_model_vbar import FakeVBARLibrary, make_vbar

OUT_OF_MEMORY = 2
INVALID_VALUE = 1
UNKNOWN = 999
FAULT_ABOVE_WATERMARK = 1
FAULT_FAILED = 2
FAULT_EXHAUSTED = 3


class FakeLibrary(FakeVBARLibrary):
    _name = "aimdo.so"
    result = 0

    def vbar_fault(self, devctx: object, ptr: int, offset: int, size: int, signature: object) -> int:
        return self.result

    def vrambuf_create(self, device: int, max_size: int) -> int:
        return 1

    def vrambuf_get(self, ptr: int) -> int:
        return 4096

    def vrambuf_grow_status(self, ptr: int, required_size: int) -> int:
        return self.result

    def vrambuf_destroy(self, ptr: int) -> bool:
        return True


class DeviceOutOfMemoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.library = FakeLibrary()
        for patch in (
            mock.patch.object(model_vbar, "lib", self.library),
            mock.patch.object(vram_buffer, "lib", self.library),
            mock.patch.object(control, "get_devctx", return_value=object()),
            mock.patch.object(control, "_torch_out_of_memory_error", None),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def grow(self, result: int) -> tuple:
        buffer = vram_buffer.VRAMBuffer(64 * 1024**2, 0)
        self.library.result = result
        try:
            return buffer.get(1024)
        finally:
            buffer._ptr = None

    def fault(self, result: int) -> object:
        vbar = make_vbar(self.library)
        self.library.result = result
        try:
            return vbar.fault(vbar.base_addr, 1)
        finally:
            vbar._ptr = None

    def test_a_buffer_the_driver_had_no_memory_for_is_out_of_memory(self) -> None:
        with self.assertRaises(control.DeviceOutOfMemoryError):
            self.grow(OUT_OF_MEMORY)

    def test_any_other_failure_to_grow_is_not(self) -> None:
        for result in (INVALID_VALUE, UNKNOWN):
            with self.subTest(result), self.assertRaises(RuntimeError) as raised:
                self.grow(result)
            self.assertNotIsInstance(raised.exception, control.DeviceOutOfMemoryError)
            self.assertIn(str(result), str(raised.exception))
        self.assertEqual(self.grow(0)[1:], (4096, 1024))

    def test_a_fault_the_driver_had_no_memory_for_is_out_of_memory(self) -> None:
        with self.assertRaises(control.DeviceOutOfMemoryError):
            self.fault(FAULT_EXHAUSTED)

    def test_any_other_fault_is_not(self) -> None:
        with self.assertRaises(RuntimeError) as raised:
            self.fault(FAULT_FAILED)
        self.assertNotIsInstance(raised.exception, control.DeviceOutOfMemoryError)
        self.assertIsNone(self.fault(FAULT_ABOVE_WATERMARK))

    def test_it_is_pytorch_s_out_of_memory_too_where_pytorch_is_loaded(self) -> None:
        class OutOfMemoryError(RuntimeError):
            pass

        with mock.patch.dict(sys.modules, {"torch": types.SimpleNamespace(OutOfMemoryError=OutOfMemoryError)}):
            with self.assertRaises(OutOfMemoryError) as raised:
                self.grow(OUT_OF_MEMORY)
            self.assertIsInstance(raised.exception, control.DeviceOutOfMemoryError)
            with self.assertRaises(RuntimeError) as raised:
                self.grow(UNKNOWN)
            self.assertNotIsInstance(raised.exception, OutOfMemoryError)

    def test_without_pytorch_it_is_the_library_s_alone(self) -> None:
        with mock.patch.dict(sys.modules, {"torch": None}):
            with self.assertRaises(control.DeviceOutOfMemoryError) as raised:
                self.fault(FAULT_EXHAUSTED)
        self.assertEqual(type(raised.exception), control.DeviceOutOfMemoryError)


if __name__ == "__main__":
    unittest.main()
