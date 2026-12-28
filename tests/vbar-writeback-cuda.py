"""Ranges registered with set_writeback() are saved by the library before their pages go.

Run on a disposable CUDA host with the matching native Aimdo build.

The library saves a registered tensor itself, with no callback, so it can do so inside a
hooked CUDA allocation. PyTorch's allocator holds its mutex there: Python entered on that
thread would need the GIL, which a thread polling torch.cuda.memory_allocated() keeps while
it waits for the same mutex, and a garbage collection that is due would free a CUDA tensor
into the allocator the thread is already inside.

Each case runs in its own process with a time limit:
  ranges   VBAR calls: a tensor that spans two pages is saved whole when one of them goes,
           and so is one whose allocation only ends on the page that goes, tensors on other
           pages are left registered, a host and a file destination both
           receive exact bytes, a failed save keeps the page and the registration (from a
           VBAR call and from a hooked allocation), a destination the caller let go of is
           kept alive, close() saves nothing, and a page-out callback runs first and can
           save and clear a tensor itself or move its destination
  control  a held card and a PyTorch allocation that only fits by taking the pages of a VBAR
           whose owner has a callback and declared its registrations complete: it succeeds
           without the callback, the saved bytes are exact, and they reload exactly. The
           library says beforehand that it will: evicted_by_allocations() and what
           vbars_analyze() counts follow the declaration, also when it is withdrawn
  poll     the same while a second thread polls memory statistics
  due      the same with a collection due, whose garbage owns a CUDA tensor
"""
import ctypes
import gc
import os
import subprocess
import sys
import tempfile
import threading
import weakref

os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
CASES = ("ranges", "control", "poll", "due")
LIMIT = 60

if len(sys.argv) == 1:
    failed = []
    for case in CASES:
        try:
            outcome = "returned" if subprocess.run([sys.executable, __file__, case], timeout=LIMIT).returncode == 0 else "failed"
        except subprocess.TimeoutExpired:
            outcome = "did not return"
        if outcome != "returned":
            failed.append(case)
        print("VBAR_WRITEBACK", case, outcome, flush=True)
    assert not failed, f"registered ranges were not saved, or saving them waited: {failed}"
    print("VBAR_WRITEBACK_PASS", flush=True)
    sys.exit(0)

case = sys.argv[1]

import torch
import dinkster_aimdo.control as aimdo

assert aimdo.init("cuda") and aimdo.init_device(0)
from dinkster_aimdo.model_vbar import ModelVBAR, vbars_analyze
from dinkster_aimdo.torch import get_tensor_from_raw_ptr

aimdo.set_log_warning()
device = torch.device("cuda", 0)
torch.empty(1, device=device)
M = 1024 ** 2
PAGE = 32 * M


def file_bytes(file, offset, size):
    file.seek(offset)
    return torch.frombuffer(bytearray(file.read(size)), dtype=torch.uint8)


def filled(vbar, size):
    """Faults the whole VBAR, fills it with random bytes and returns a host copy of them."""
    assert vbar.fault(vbar.base_addr, size) is not None
    value = get_tensor_from_raw_ptr(vbar.base_addr, size, device)
    value.random_(0, 256)
    expected = value.cpu()
    del value
    vbar.unpin(vbar.base_addr, size)
    return expected


if case == "ranges":
    size = 4 * PAGE
    vbar = ModelVBAR(size, 0)
    expected = filled(vbar, size)
    file = tempfile.TemporaryFile(buffering=0)

    # One tensor across pages 2 and 3, one inside page 1 whose allocation reaches into page 2,
    # one in page 0.
    spans, spans_size = 2 * PAGE + 5 * M, 40 * M
    inner, inner_range, inner_size = PAGE + 20 * M, 14 * M, 10 * M + 123
    first, first_size = 0, 3 * M
    saved_spans = torch.zeros(spans_size, dtype=torch.uint8)
    saved_first = torch.zeros(first_size, dtype=torch.uint8)
    vbar.set_writeback(vbar.base_addr + spans, spans_size, spans_size, host_ptr=saved_spans.data_ptr())
    vbar.set_writeback(vbar.base_addr + inner, inner_range, inner_size, file_obj=file, file_offset=4096)
    vbar.set_writeback(vbar.base_addr + first, first_size, first_size, host_ptr=saved_first.data_ptr())

    # Page 3 goes: the spanning tensor is saved whole, from both pages, and only it.
    assert vbar.free_memory(PAGE) == PAGE and vbar.get_residency() == [1, 1, 1, 0]
    assert vbar.writeback_saved(vbar.base_addr + spans)
    assert bool((saved_spans == expected[spans:spans + spans_size]).all())
    assert not vbar.writeback_saved(vbar.base_addr + inner) and not vbar.writeback_saved(vbar.base_addr + first)
    assert os.fstat(file.fileno()).st_size == 0 and not bool(saved_first.any())

    # Page 2 holds only the end of the file tensor's allocation: its owner would see the
    # allocation as no longer resident, so the tensor is saved now, tensor bytes only.
    assert vbar.free_memory(PAGE) == PAGE and vbar.get_residency() == [1, 1, 0, 0]
    assert vbar.writeback_saved(vbar.base_addr + inner)
    assert os.fstat(file.fileno()).st_size == 4096 + inner_size
    assert bool((file_bytes(file, 4096, inner_size) == expected[inner:inner + inner_size]).all())
    assert vbar.free_memory(PAGE) == PAGE and vbar.get_residency() == [1, 0, 0, 0]
    assert not vbar.writeback_saved(vbar.base_addr + first) and not bool(saved_first.any())

    # A range with a page that is not resident is refused; a cleared one is not saved.
    try:
        vbar.set_writeback(vbar.base_addr + inner, inner_range, inner_size, file_obj=file, file_offset=4096)
    except RuntimeError:
        pass
    else:
        raise AssertionError("a range that is not resident was registered")
    vbar.clear_writeback(vbar.base_addr + first)
    assert not vbar.writeback_saved(vbar.base_addr + first)
    assert vbar.free_memory(PAGE) == PAGE and vbar.loaded_size() == 0 and not bool(saved_first.any())

    # A save that fails keeps the page, its bytes and the registration, in VBAR calls and in
    # hooked allocations, and a repaired destination then works.
    vbar.set_watermark(size)
    expected = filled(vbar, size)
    with tempfile.TemporaryDirectory() as directory:
        open(os.path.join(directory, "backing"), "wb").close()
        unwritable = open(os.path.join(directory, "backing"), "rb", buffering=0)
        vbar.set_writeback(vbar.base_addr + 3 * PAGE + M, 2 * M, 2 * M, file_obj=unwritable)
        cuda = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        cuda.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        cuda.cuMemAllocAsync.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t, ctypes.c_void_p]
        headroom = aimdo.get_simple_vram_headroom()
        try:
            vbar.free_memory(PAGE)
        except RuntimeError:
            pass
        else:
            raise AssertionError("a failed save was lost")
        aimdo.set_simple_vram_headroom(1 << 60)  # Every allocation now wants every page.
        pointer = ctypes.c_uint64(123)
        assert cuda.cuMemAlloc_v2(ctypes.byref(pointer), 1024) == 999 and pointer.value == 0
        pointer = ctypes.c_uint64(123)
        assert cuda.cuMemAllocAsync(ctypes.byref(pointer), 1024, torch.cuda.current_stream().cuda_stream) == 999 and pointer.value == 0
        aimdo.set_simple_vram_headroom(headroom)
        assert vbar.get_residency() == [1, 1, 1, 1] and not vbar.writeback_saved(vbar.base_addr + 3 * PAGE + M)
        value = get_tensor_from_raw_ptr(vbar.base_addr, size, device)
        assert bool((value.cpu() == expected).all())
        del value
        vbar.set_watermark(size)
        vbar.set_writeback(vbar.base_addr + 3 * PAGE + M, 2 * M, 2 * M, file_obj=file, file_offset=0)
        assert vbar.free_memory(PAGE) == PAGE
        assert bool((file_bytes(file, 0, 2 * M) == expected[3 * PAGE + M:3 * PAGE + 3 * M]).all())
        unwritable.close()

    # The VBAR keeps a destination alive that its caller let go of, until the caller clears it.
    path = os.path.join(tempfile.mkdtemp(), "backing")
    open(path, "wb").close()
    vbar.set_watermark(size)
    expected = filled(vbar, size)
    vbar.set_writeback(vbar.base_addr + 3 * PAGE, M, M, file_obj=open(path, "r+b", buffering=0))
    host = torch.zeros(M, dtype=torch.uint8)
    owner = weakref.ref(host)
    vbar.set_writeback(vbar.base_addr + 3 * PAGE + 2 * M, M, M, host_ptr=host.data_ptr(), keep_alive=host)
    del host
    gc.collect()
    assert vbar.free_memory(PAGE) == PAGE
    assert bool((file_bytes(open(path, "rb"), 0, M) == expected[3 * PAGE:3 * PAGE + M]).all())
    assert bool((owner() == expected[3 * PAGE + 2 * M:3 * PAGE + 3 * M]).all())
    vbar.clear_writeback(vbar.base_addr + 3 * PAGE + 2 * M)
    assert owner() is None

    # Destruction discards: nothing is saved, and nothing reads as saved.
    kept = torch.zeros(M, dtype=torch.uint8)
    vbar.set_writeback(vbar.base_addr, M, M, host_ptr=kept.data_ptr())
    vbar.close()
    assert not bool(kept.any()) and not vbar.writeback_saved(vbar.base_addr)

    # In a VBAR call the owner's callback runs first. What it saves and clears is not saved
    # again; what it leaves registered is, where the callback last said.
    own = torch.zeros(M, dtype=torch.uint8)
    untouched = torch.zeros(M, dtype=torch.uint8)
    left = torch.zeros(M, dtype=torch.uint8)
    moved_from = torch.zeros(M, dtype=torch.uint8)
    moved_to = torch.zeros(M, dtype=torch.uint8)
    calls = []

    def pageout(offset, length):
        calls.append((offset, length, vbar.writeback_saved(vbar.base_addr + 5 * M)))
        own.copy_(get_tensor_from_raw_ptr(vbar.base_addr, M, device))
        vbar.clear_writeback(vbar.base_addr)
        vbar.set_writeback(vbar.base_addr + 9 * M, M, M, host_ptr=moved_to.data_ptr())

    vbar = ModelVBAR(PAGE, 0, pageout_callback=pageout)
    vbar.set_writeback_complete()
    expected = filled(vbar, PAGE)
    vbar.set_writeback(vbar.base_addr, M, M, host_ptr=untouched.data_ptr())
    vbar.set_writeback(vbar.base_addr + 5 * M, M, M, host_ptr=left.data_ptr())
    vbar.set_writeback(vbar.base_addr + 9 * M, M, M, host_ptr=moved_from.data_ptr())
    assert vbar.free_memory(PAGE) == PAGE and calls == [(0, PAGE, False)]
    assert bool((own == expected[:M]).all()) and not bool(untouched.any())
    assert bool((left == expected[5 * M:6 * M]).all()) and vbar.writeback_saved(vbar.base_addr + 5 * M)
    assert bool((moved_to == expected[9 * M:10 * M]).all()) and not bool(moved_from.any())
    vbar.close()
    os._exit(0)


class Node:
    pass


def make_collection_due():
    """Leaves an unreachable cycle that owns a CUDA tensor, and the young count past its threshold."""
    gc.collect()
    gc.disable()
    keep = [[] for _ in range(5000)]
    node = Node()
    node.me = node
    node.tensor = torch.empty(M, dtype=torch.uint8, device=device)
    del node
    return keep


size = 512 * M
calls = []
vbar = ModelVBAR(size, 0, pageout_callback=lambda offset, length: calls.append(offset))
expected = filled(vbar, size)
assert not vbar.evicted_by_allocations() and vbars_analyze(0) == 0
vbar.set_writeback_complete()
assert vbar.evicted_by_allocations() and vbars_analyze(0) == size
vbar.set_writeback_complete(False)
assert not vbar.evicted_by_allocations() and vbars_analyze(0) == 0
vbar.set_writeback_complete()
file = tempfile.TemporaryFile(buffering=0)
# Two tensors cover the VBAR: the lower one is saved to host memory, the upper one to a file.
low, low_size = 3 * M, 300 * M
high, high_size = 320 * M, 150 * M + 77
saved_low = torch.zeros(low_size, dtype=torch.uint8)
vbar.set_writeback(vbar.base_addr + low, low_size, low_size, host_ptr=saved_low.data_ptr())
vbar.set_writeback(vbar.base_addr + high, size - high, high_size, file_obj=file, file_offset=12345)
free, _ = torch.cuda.mem_get_info(device)
held = torch.empty(free - 256 * M, dtype=torch.uint8, device=device)

if case == "poll":
    def poll():
        # The statistics call keeps the GIL while it waits for the allocator's mutex.
        while True:
            torch.cuda.memory_allocated(device)

    threading.Thread(target=poll, daemon=True).start()

keep = make_collection_due() if case == "due" else None
gc.enable()
# With a collection due, the list is the allocation that schedules it; no Python runs before the hook.
taken = torch.empty([640 * M], dtype=torch.uint8, device=device)
assert vbar.loaded_size() < size, "the allocation did not need the VBAR's pages"
assert not calls, "the page-out callback ran inside the allocation"
assert vbar.writeback_saved(vbar.base_addr + low) and vbar.writeback_saved(vbar.base_addr + high)
saved_high = file_bytes(file, 12345, high_size)
assert bool((saved_low == expected[low:low + low_size]).all()), "the tensor saved to host memory differs"
assert bool((saved_high == expected[high:high + high_size]).all()), "the tensor saved to the file differs"

# What was saved reloads exactly.
del taken, held
torch.cuda.synchronize()
torch.cuda.empty_cache()
vbar.set_watermark(size)
assert vbar.fault(vbar.base_addr, size) is not None
value = get_tensor_from_raw_ptr(vbar.base_addr, size, device)
value[low:low + low_size].copy_(saved_low)
value[high:high + high_size].copy_(saved_high)
torch.cuda.synchronize()
assert bool((value[low:low + low_size].cpu() == expected[low:low + low_size]).all())
assert bool((value[high:high + high_size].cpu() == expected[high:high + high_size]).all())
os._exit(0)
