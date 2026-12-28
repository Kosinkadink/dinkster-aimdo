"""A line logged inside the allocation hook must not run Python there.

Run on a disposable CUDA host with the matching native Aimdo build.

PyTorch's async allocator holds its mutex while it calls cudaMallocAsync and
cudaFreeAsync, which this library hooks, and the hook logs. If a log line entered
Python on that thread, a garbage collection that is due would run there, and a CUDA
tensor it frees needs the allocator's mutex again: the thread waits on itself.

Each case runs in its own process with a time limit, at the default log level and
again with every line enabled:
  alloc  a collection due, then one small allocation
  free   a collection due, then one free
The -control cases are the same with no collection due. Every case must return, and
must still see the hook's lines arrive through Python logging.
"""
import gc
import logging
import os
import subprocess
import sys
import time

os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
CASES = tuple(f"{operation}{trace}{control}" for operation in ("alloc", "free")
              for trace in ("", "-trace") for control in ("-control", ""))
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
        print("LOG_IN_HOOK", case, outcome, flush=True)
    assert not failed, f"logging inside the hook waited on the allocator or lost its lines: {failed}"
    print("LOG_IN_HOOK_PASS", flush=True)
    sys.exit(0)

case = sys.argv[1]

import torch
import dinkster_aimdo.control as aimdo


class HookLines(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        message = record.getMessage()
        if "aimdo_cuda_malloc_async" in message or "aimdo_cuda_free_async" in message:
            self.lines.append(message)


hook_lines = HookLines()
logging.getLogger().addHandler(hook_lines)
logging.getLogger().setLevel(logging.DEBUG)

assert aimdo.init("cuda") and aimdo.init_device(0)
if "-trace" in case:
    aimdo.set_log_vverbose()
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


held = [torch.empty(128, dtype=torch.uint8, device=device)]
keep = None if case.endswith("-control") else make_collection_due()
expected = "aimdo_cuda_free_async" if case.startswith("free") else "aimdo_cuda_malloc_async"
hook_lines.lines.clear()
gc.enable()
# The new list is the allocation that schedules the collection; no Python runs before the hook.
if case.startswith("free"):
    held[0] = []
else:
    taken = torch.empty([128], dtype=torch.uint8, device=device)

deadline = time.monotonic() + 10
while not any(expected in line for line in hook_lines.lines) and time.monotonic() < deadline:
    time.sleep(0.01)
assert any(expected in line for line in hook_lines.lines), "the hook's log lines did not reach Python logging"
os._exit(0)
