from __future__ import annotations

import gc
import weakref
import unittest
from unittest import mock

from dinkster_aimdo import model_vbar


class FakeVBARLibrary:
    def __init__(self) -> None:
        self.page_counts: list[int] = []
        self.residency_types: list[weakref.ReferenceType[type]] = []

    def vbar_allocate(self, devctx: object, size: int, device: int, pageout_callback: object) -> int:
        self.pageout_callback = pageout_callback
        return 1

    def vbar_get(self, devctx: object, ptr: int) -> int:
        return 1024

    def vbar_fault(
        self,
        devctx: object,
        ptr: int,
        offset: int,
        size: int,
        signature: object,
    ) -> int:
        return 0

    def vbar_get_nr_pages(self, devctx: object, ptr: int) -> int:
        return self.page_counts.pop(0)

    def vbar_get_residency(
        self,
        devctx: object,
        ptr: int,
        buffer: object,
        nr_pages: int,
    ) -> None:
        self.residency_types.append(weakref.ref(type(buffer)))

    def vbar_set_watermark(self, devctx: object, ptr: int, size: int) -> bool:
        return self.pageout_callback(0, size)

    def vbar_unpin(self, devctx: object, ptr: int, offset: int, size: int) -> bool:
        return self.pageout_callback(offset, size)

    def vbar_free_memory(self, devctx: object, ptr: int, size: int) -> int:
        return size if self.pageout_callback(0, size) else -1

    def vbar_writeback_complete(self, devctx: object, ptr: int, complete: bool) -> None:
        self.writeback_complete = complete

    def vbar_free(self, devctx: object, ptr: int) -> None:
        pass


def make_vbar(library: FakeVBARLibrary, pageout_callback: object = None) -> model_vbar.ModelVBAR:
    with (
        mock.patch.object(model_vbar, "lib", library),
        mock.patch.object(model_vbar.control, "get_devctx", return_value=object()),
    ):
        return model_vbar.ModelVBAR(128 * 1024**2, 0, pageout_callback=pageout_callback)


class ModelVBARTypeRetentionTests(unittest.TestCase):
    def make_vbar(self, library: FakeVBARLibrary) -> model_vbar.ModelVBAR:
        return make_vbar(library)

    def test_fault_retains_one_type_per_signature_length(self) -> None:
        library = FakeVBARLibrary()
        vbar = self.make_vbar(library)

        with mock.patch.object(model_vbar, "lib", library):
            first = vbar.fault(vbar.base_addr, 1)
            second = vbar.fault(vbar.base_addr, 1)

            self.assertIs(type(first), type(second))
            self.assertIsNot(first, second)

            retained_type = weakref.ref(type(first))
            del first
            del second
            gc.collect()

            third = vbar.fault(vbar.base_addr, 1)

        self.assertIs(retained_type(), type(third))

    def test_residency_type_changes_only_with_page_count(self) -> None:
        library = FakeVBARLibrary()
        library.page_counts = [2, 2, 3]
        vbar = self.make_vbar(library)

        with mock.patch.object(model_vbar, "lib", library):
            self.assertEqual(vbar.get_residency(), [0, 0])
            gc.collect()
            first_type = library.residency_types[-1]
            self.assertIsNotNone(first_type())

            self.assertEqual(vbar.get_residency(), [0, 0])
            gc.collect()
            second_type = library.residency_types[-1]
            self.assertIs(first_type(), second_type())

            self.assertEqual(vbar.get_residency(), [0, 0, 0])
            third_type = library.residency_types[-1]

        self.assertIsNot(second_type(), third_type())


class ModelVBARPageoutTests(unittest.TestCase):
    """The library calls the page-out callback with a byte range before it unmaps the range."""

    def test_callback_receives_the_range_and_reports_success(self) -> None:
        library = FakeVBARLibrary()
        ranges: list[tuple[int, int]] = []
        vbar = make_vbar(library, lambda offset, size: ranges.append((offset, size)))

        with mock.patch.object(model_vbar, "lib", library):
            self.assertEqual(vbar.free_memory(64 * 1024**2), 64 * 1024**2)
            vbar.set_watermark(32 * 1024**2)
            vbar.unpin(vbar.base_addr + 4096, 512)

        self.assertEqual(ranges, [(0, 64 * 1024**2), (0, 32 * 1024**2), (4096, 512)])

    def test_failed_writeback_stops_the_operation_that_evicted(self) -> None:
        def fail(offset: int, size: int) -> None:
            raise OSError("backing file is full")

        library = FakeVBARLibrary()
        vbar = make_vbar(library, fail)

        with mock.patch.object(model_vbar, "lib", library), self.assertLogs(level="ERROR"):
            with self.assertRaises(RuntimeError):
                vbar.free_memory(64 * 1024**2)
            with self.assertRaises(RuntimeError):
                vbar.set_watermark(0)
            with self.assertRaises(RuntimeError):
                vbar.unpin(vbar.base_addr, 512)

    def test_read_only_vbar_passes_no_callback(self) -> None:
        library = FakeVBARLibrary()
        make_vbar(library)

        self.assertFalse(library.pageout_callback)

    def test_says_whether_an_allocation_may_take_its_pages(self) -> None:
        # Without a callback always; with one only while its writebacks are declared complete.
        library = FakeVBARLibrary()
        plain = make_vbar(library)
        writable = make_vbar(library, lambda offset, size: None)
        with mock.patch.object(model_vbar, "lib", library):
            self.assertTrue(plain.evicted_by_allocations())
            plain.set_writeback_complete(False)
            self.assertTrue(plain.evicted_by_allocations())

            self.assertFalse(writable.evicted_by_allocations())
            writable.set_writeback_complete()
            self.assertTrue(writable.evicted_by_allocations())
            writable.set_writeback_complete(False)
            self.assertFalse(writable.evicted_by_allocations())


if __name__ == "__main__":
    unittest.main()
