"""Python entered from the allocation hook must not wait on PyTorch's allocator.

Run on a disposable CUDA host with the matching native Aimdo build.

PyTorch's async allocator holds its mutex while it calls cudaMallocAsync, which this
library hooks. When the hook enters Python, through the log callback or a VBAR's page-out
callback, a garbage collection that is due runs there; a CUDA tensor it frees needs the
allocator's mutex again and the thread waits on itself.

Each case runs in its own process with a time limit:
  log      default log level, a collection due, one small allocation
  pageout  log level warning; a held card, a resident VBAR with a page-out callback, a
           collection due, and an allocation that needs the VBAR's pages
The -control cases are the same with no collection due and must always return.
"""
import gc
import os
import subprocess
import sys

os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
CASES = ("log-control", "log", "pageout-control", "pageout")
LIMIT = 60

if len(sys.argv) == 1:
    stuck = []
    for case in CASES:
        try:
            subprocess.run([sys.executable, __file__, case], check=True, timeout=LIMIT)
        except subprocess.TimeoutExpired:
            stuck.append(case)
        print("PYTHON_IN_HOOK", case, "did not return" if case in stuck else "returned", flush=True)
    assert not stuck, f"waited on the allocator inside the hook: {stuck}"
    print("PYTHON_IN_HOOK_PASS", flush=True)
    sys.exit(0)

case = sys.argv[1]

import torch
import dinkster_aimdo.control as aimdo

assert aimdo.init("cuda") and aimdo.init_device(0)
from dinkster_aimdo.model_vbar import ModelVBAR
from dinkster_aimdo.torch import get_tensor_from_raw_ptr

if case.startswith("pageout"):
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
request = 128
if case.startswith("pageout"):
    size = 1024 * M
    vbar = ModelVBAR(size, 0, pageout_callback=lambda offset, length: calls.append((offset, length)))
    assert vbar.fault(vbar.base_addr, size) is not None
    value = get_tensor_from_raw_ptr(vbar.base_addr, size, device)
    value.fill_(7)
    del value
    vbar.unpin(vbar.base_addr, size)
    free, _ = torch.cuda.mem_get_info(device)
    held = torch.empty(free - 256 * M, dtype=torch.uint8, device=device)
    request = 768 * M

keep = None if case.endswith("-control") else make_collection_due()
gc.enable()
# The list is the allocation that schedules the collection; no Python runs before the hook.
taken = torch.empty([request], dtype=torch.uint8, device=device)
assert not case.startswith("pageout") or calls, "the allocation did not need the VBAR's pages"
os._exit(0)
