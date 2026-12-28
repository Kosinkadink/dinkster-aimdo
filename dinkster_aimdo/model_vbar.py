import ctypes
import logging

from . import control, host_buffer

lib = control.lib
PageoutCallback = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_uint64, ctypes.c_uint64)

# Bindings
if lib is not None:
    lib.vbar_allocate.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int, PageoutCallback]
    lib.vbar_allocate.restype = ctypes.c_void_p

    lib.vbar_writeback_set.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64,
                                       ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
    lib.vbar_writeback_set.restype = ctypes.c_bool

    lib.vbar_writeback_clear.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.vbar_writeback_clear.restype = None

    lib.vbar_writeback_pending.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.vbar_writeback_pending.restype = ctypes.c_bool

    lib.vbar_writeback_complete.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool]
    lib.vbar_writeback_complete.restype = None

    lib.vbar_evicted_by_allocations.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.vbar_evicted_by_allocations.restype = ctypes.c_bool

    lib.vbar_set_watermark_limit.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]

    lib.vbar_set_watermark.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.vbar_set_watermark.restype = ctypes.c_bool

    lib.vbars_reset_watermark_limits.argtypes = [ctypes.c_void_p]

    lib.vbar_prioritize.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]

    lib.vbar_deprioritize.argtypes = [ctypes.c_void_p, ctypes.c_void_p]

    lib.vbar_get.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.vbar_get.restype = ctypes.c_uint64

    lib.vbar_free.argtypes = [ctypes.c_void_p, ctypes.c_void_p]

    lib.vbar_fault.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint32)]
    lib.vbar_fault.restype = ctypes.c_int

    lib.vbar_unpin.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
    lib.vbar_unpin.restype = ctypes.c_bool

    lib.vbar_loaded_size.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.vbar_loaded_size.restype = ctypes.c_size_t

    lib.vbar_free_memory.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
    lib.vbar_free_memory.restype = ctypes.c_int64

    lib.vbars_analyze.argtypes = [ctypes.c_void_p, ctypes.c_bool]
    lib.vbars_analyze.restype = ctypes.c_uint64

    lib.vbar_get_nr_pages.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.vbar_get_nr_pages.restype = ctypes.c_size_t

    lib.vbar_get_watermark.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.vbar_get_watermark.restype = ctypes.c_size_t

    lib.vbar_get_residency.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]

class ModelVBAR:
    def __init__(self, size, device, pageout_callback=None):
        """The optional callback completes writeback before returning. Of the VBAR's methods it
        may call only set_writeback(), clear_writeback() and writeback_saved().

        It runs only inside calls made on a VBAR. A CUDA allocation that needs room, PyTorch's
        included, never runs it, and leaves a VBAR that has one alone unless its owner registers
        what must be saved with set_writeback() and declares that with set_writeback_complete().
        """
        def invoke(offset, size):
            try:
                pageout_callback(offset, size)
                return True
            except BaseException:
                # ctypes cannot unwind a Python exception through the native caller.
                logging.exception("VBAR pageout callback failed")
                return False

        self._pageout_callback = PageoutCallback(invoke) if pageout_callback is not None else PageoutCallback()
        self._devctx = control.get_devctx(device)
        self._ptr = lib.vbar_allocate(self._devctx, int(size), device, self._pageout_callback)
        if not self._ptr:
            raise MemoryError("VBAR allocation failed")
        self.device = device
        self.max_size = size
        self.offset = 0
        self.base_addr = lib.vbar_get(self._devctx, self._ptr)
        # ctypes weakly caches generated array types, so retain them for this VBAR.
        self._signature_types = {}
        self._residency_type = None
        # What each registered writeback needs alive: its file and the owner of its host memory.
        self._writebacks = {}

    def prioritize(self, malloc_async_clamp=None):
        if malloc_async_clamp is None:
            malloc_async_clamp = ctypes.c_uint64(-1).value
        lib.vbar_prioritize(self._devctx, self._ptr, malloc_async_clamp)

    def deprioritize(self):
        lib.vbar_deprioritize(self._devctx, self._ptr)

    def alloc(self, num_bytes):
        self.offset = (self.offset + 511) & ~511

        if self.offset + num_bytes > self.max_size:
            raise MemoryError("VBAR OOM")

        alloc = self.base_addr + self.offset
        self.offset += num_bytes
        return (self, alloc, num_bytes)

    #define VBAR_PAGE_SIZE (32 << 20)

    #define VBAR_FAULT_SUCCESS      0
    #define VBAR_FAULT_OOM          1
    #define VBAR_FAULT_ERROR        2
    #define VBAR_FAULT_EXHAUSTED    3

    def fault(self, alloc, size):
        offset = alloc - self.base_addr
        # +2, one for misalignment and one for rounding
        length = size // (32 * 1024 ** 2) + 2
        signature_type = self._signature_types.get(length)
        if signature_type is None:
            signature_type = ctypes.c_uint32 * length
            self._signature_types[length] = signature_type
        signature = signature_type()
        res = lib.vbar_fault(self._devctx, self._ptr, offset, size, signature)
        if res == 0:
            return signature
        elif res == 1:
            return None
        elif res == 3:
            raise control.device_out_of_memory("Fault failed: device out of memory")
        else:
            raise RuntimeError(f"Fault failed: {res}")

    def unpin(self, alloc, size):
        offset = alloc - self.base_addr
        if not lib.vbar_unpin(self._devctx, self._ptr, offset, size):
            raise RuntimeError("VBAR unpin failed")

    def set_writeback(self, alloc, range_size, size, host_ptr=None, file_obj=None, file_offset=0, keep_alive=None):
        """Tells the library that the device holds the only current copy of a tensor.

        The tensor is `size` bytes at `alloc`, in an allocation of `range_size` bytes that
        must be resident. Until clear_writeback(), the library saves the whole tensor before
        it unmaps any page of the allocation, whoever evicts it and from wherever, PyTorch's
        allocator included: to `host_ptr` when given, else to `file_obj` at `file_offset`.
        writeback_saved() then reports it. Nothing of the caller's runs at that point, so the
        destination must stay valid for as long as the registration stands: the VBAR holds
        `file_obj` and `keep_alive`, the owner of the host memory, until then, and the caller
        registers again before the destination changes. Registering again replaces it.
        A page-out callback, where it runs, runs first: a tensor it saves and clears is not
        saved again.
        """
        if (host_ptr is None) == (file_obj is None):
            raise ValueError("A writeback needs exactly one destination")
        handle = 0 if file_obj is None else host_buffer._file_handle(file_obj)
        if not lib.vbar_writeback_set(self._devctx, self._ptr, alloc - self.base_addr, int(range_size), int(size),
                                      host_ptr, handle, int(file_offset)):
            raise RuntimeError("VBAR writeback registration failed")
        self._writebacks[alloc] = (file_obj, keep_alive)

    def clear_writeback(self, alloc):
        """The device copy at `alloc` is no longer the only current one, or is discarded."""
        if alloc in self._writebacks:
            if self._ptr:
                lib.vbar_writeback_clear(self._devctx, self._ptr, alloc - self.base_addr)
            del self._writebacks[alloc]

    def writeback_saved(self, alloc):
        """True once the library saved the tensor registered at `alloc`, until it is cleared or
        registered again. close() saves nothing."""
        return (alloc in self._writebacks
                and not lib.vbar_writeback_pending(self._devctx, self._ptr, alloc - self.base_addr))

    def set_writeback_complete(self, complete=True):
        """Declares that every device copy the page-out callback would save is registered.

        A CUDA allocation that needs room may then take this VBAR's pages: the library saves
        the registered tensors and the callback is not called there.
        """
        lib.vbar_writeback_complete(self._devctx, self._ptr, bool(complete))

    def evicted_by_allocations(self):
        """Whether a CUDA allocation that needs room takes this VBAR's pages: always without a
        page-out callback, and with one only while set_writeback_complete() stands.

        This is the library's own answer, the one the allocation acts on. vbars_analyze()
        counts the pages of the VBARs for which it is true, and loaded_size() counts a
        VBAR's pages either way: pages an allocation leaves are room only once a VBAR call
        has freed them.
        """
        return bool(lib.vbar_evicted_by_allocations(self._devctx, self._ptr))

    def loaded_size(self):
        return lib.vbar_loaded_size(self._devctx, self._ptr)

    def set_watermark_limit(self, size_bytes):
        lib.vbar_set_watermark_limit(self._devctx, self._ptr, size_bytes)

    def set_watermark(self, size_bytes):
        if not lib.vbar_set_watermark(self._devctx, self._ptr, size_bytes):
            raise RuntimeError("VBAR set_watermark failed")

    def free_memory(self, size_bytes):
        freed = lib.vbar_free_memory(self._devctx, self._ptr, int(size_bytes))
        if freed < 0:
            raise RuntimeError("VBAR free_memory failed")
        return freed

    def get_nr_pages(self):
        return lib.vbar_get_nr_pages(self._devctx, self._ptr)

    def get_watermark(self):
        return lib.vbar_get_watermark(self._devctx, self._ptr)

    def get_residency(self):
        """Returns a list of per-page status flags.
        Bit 0 (& 1): resident in VRAM
        Bit 1 (& 2): pinned
        """
        nr_pages = self.get_nr_pages()
        if self._residency_type is None or self._residency_type._length_ != nr_pages:
            self._residency_type = ctypes.c_uint8 * nr_pages
        buf = self._residency_type()
        lib.vbar_get_residency(self._devctx, self._ptr, buf, nr_pages)
        return list(buf)

    def close(self):
        ptr = getattr(self, "_ptr", None)
        aimdo_lib = getattr(control, "lib", None)
        if aimdo_lib is not None and ptr:
            aimdo_lib.vbar_free(self._devctx, ptr)
            self._ptr = None
            self._pageout_callback = None
            self._writebacks.clear()

    def __del__(self):
        self.close()

def vbar_fault(alloc):
    vbar, offset, size = alloc
    return vbar.fault(offset, size)

def vbar_unpin(alloc):
    if alloc is not None:
        vbar, offset, size = alloc
        vbar.unpin(offset, size)

def vbar_signature_compare(a, b):
    if a is None or b is None:
        return False
    if len(a) != len(b):
        raise ValueError(f"Signatures of mismatched length {len(a)} != {len(b)}")
    return memoryview(a) == memoryview(b)

def vbars_reset_watermark_limits():
    for devctx in control.devctxs:
        lib.vbars_reset_watermark_limits(devctx)

def vbars_analyze(device=None):
    if lib is None or not control.devctxs:
        return 0

    devctx = control.devctxs[0] if device is None else control.get_devctx(device)

    return lib.vbars_analyze(devctx, False)
