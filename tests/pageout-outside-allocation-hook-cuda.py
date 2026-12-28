"""A VBAR's page-out callback must never run inside a hooked CUDA allocation.

Run on a disposable CUDA host with the matching native Aimdo build.

PyTorch's allocator holds its mutex while it calls the CUDA allocation function this
library hooks. A callback that ran there would enter Python on that thread:
- it would need the GIL, which another thread can hold while it waits for the same
  mutex, as torch.cuda.memory_allocated() does: the two wait on each other;
- a garbage collection that is due would run in it, and a CUDA tensor it frees needs
  the allocator's mutex again: the thread waits on itself.
So an allocation that needs room leaves a VBAR that has a callback alone, and the
callback runs only inside VBAR calls its owner makes.

Each case runs in its own process with a time limit: a held card, a resident VBAR with
a page-out callback that the hook would take first, a resident VBAR without one, and an
allocation that only fits by taking pages. It must take them from the VBAR without a
callback, as the library said it would: evicted_by_allocations() is false for the first
VBAR and vbars_analyze() counts the second one's pages only. Then the first VBAR's pages
are freed explicitly, which must write them back.
  control  nothing else going on
  poll     a second thread polls memory statistics throughout
  due      a collection due before the allocation and before the explicit free, whose
           garbage owns a CUDA tensor
"""
import gc
import os
import subprocess
import sys
import threading

os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
CASES = ("control", "poll", "due")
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
        print("PAGEOUT_OUTSIDE_HOOK", case, outcome, flush=True)
    assert not failed, f"a page-out callback ran inside an allocation, or an explicit page-out did not: {failed}"
    print("PAGEOUT_OUTSIDE_HOOK_PASS", flush=True)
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


calls = []
size = 512 * M
saved = torch.zeros(size, dtype=torch.uint8)


def written(offset, length):
    # As a real callback does: read the pages back, and allocate enough containers to make a
    # collection due by itself.
    saved[offset:offset + length].copy_(get_tensor_from_raw_ptr(vbar.base_addr + offset, length, device))
    calls.append((offset, length, len([[] for _ in range(5000)])))


vbar = ModelVBAR(size, 0, pageout_callback=written)
assert vbar.fault(vbar.base_addr, size) is not None
value = get_tensor_from_raw_ptr(vbar.base_addr, size, device)
value.fill_(7)
del value
vbar.unpin(vbar.base_addr, size)
plain_size = 1024 * M
plain = ModelVBAR(plain_size, 0)  # Created later, so the hook reaches it after the VBAR above.
assert plain.fault(plain.base_addr, plain_size) is not None
plain.unpin(plain.base_addr, plain_size)
assert not vbar.evicted_by_allocations() and plain.evicted_by_allocations()
assert vbars_analyze(0) == plain_size, "pages an allocation leaves were counted as room"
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
taken = torch.empty([768 * M], dtype=torch.uint8, device=device)
assert not calls, "a page-out callback ran inside the allocation"
assert vbar.loaded_size() == size, "the allocation took pages of a VBAR that has a callback"
assert plain.loaded_size() < plain_size, "the allocation did not need a VBAR's pages"
assert vbars_analyze(0) == plain.loaded_size()

keep = make_collection_due() if case == "due" else None
gc.enable()
assert vbar.free_memory(size) == size
assert sorted((offset, length) for offset, length, _ in calls) == [(offset, PAGE) for offset in range(0, size, PAGE)]
assert bool((saved == 7).all()), "the explicit page-out did not save the pages"
os._exit(0)
