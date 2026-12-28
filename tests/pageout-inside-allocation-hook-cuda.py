"""A page-out callback that runs inside the allocation hook must not wait on PyTorch's allocator.

Run on a disposable CUDA host with the matching native Aimdo build.

PyTorch's async allocator holds its mutex while it calls cudaMallocAsync, which this
library hooks. An allocation that needs a VBAR's pages runs that VBAR's page-out callback
there. If a garbage collection that is due ran during the callback, a CUDA tensor it frees
would need the allocator's mutex again and the thread would wait on itself.

Each case runs in its own process with a time limit: a held card, a resident VBAR with a
page-out callback, and an allocation that needs the VBAR's pages.
  control   no collection due
  due       a collection due, whose garbage owns a CUDA tensor
  disabled  the same with collection disabled by the caller, which must stay disabled
"""
import gc
import os
import subprocess
import sys

os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
CASES = ("control", "due", "disabled")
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
        print("PAGEOUT_IN_HOOK", case, outcome, flush=True)
    assert not failed, f"page-out inside the hook waited on the allocator or changed collection: {failed}"
    print("PAGEOUT_IN_HOOK_PASS", flush=True)
    sys.exit(0)

case = sys.argv[1]

import torch
import dinkster_aimdo.control as aimdo

assert aimdo.init("cuda") and aimdo.init_device(0)
from dinkster_aimdo.model_vbar import ModelVBAR
from dinkster_aimdo.torch import get_tensor_from_raw_ptr

aimdo.set_log_warning()
device = torch.device("cuda", 0)
torch.empty(1, device=device)
M = 1024 ** 2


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


def written(offset, length):
    # As a real callback does, allocate enough containers to make a collection due by itself.
    calls.append((offset, length, len([[] for _ in range(5000)])))


size = 1024 * M
vbar = ModelVBAR(size, 0, pageout_callback=written)
assert vbar.fault(vbar.base_addr, size) is not None
value = get_tensor_from_raw_ptr(vbar.base_addr, size, device)
value.fill_(7)
del value
vbar.unpin(vbar.base_addr, size)
free, _ = torch.cuda.mem_get_info(device)
held = torch.empty(free - 256 * M, dtype=torch.uint8, device=device)

keep = None if case == "control" else make_collection_due()
if case != "disabled":
    gc.enable()
# The list is the allocation that schedules the collection; no Python runs before the hook.
taken = torch.empty([768 * M], dtype=torch.uint8, device=device)
assert calls, "the allocation did not need the VBAR's pages"
assert gc.isenabled() == (case != "disabled"), "collection was not left as the caller had it"
os._exit(0)
