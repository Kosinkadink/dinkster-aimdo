"""Logging inside PyTorch's allocator must not enter Python.

Run on a disposable CUDA host with the matching native Aimdo build.

PyTorch's allocators hold their mutex while they call the CUDA allocation and free
functions this library hooks, and the hook logs. If a log line entered Python on that
thread:
- a garbage collection that is due would run there, and a CUDA tensor it frees needs
  the allocator's mutex again: the thread waits on itself;
- the thread would need the GIL, which another thread can hold while it waits for the
  same mutex, as torch.cuda.memory_allocated() does: the two wait on each other.

Each case runs in its own process with a time limit, at the default log level and
again with every line enabled:
  alloc        a collection due, then one small allocation
  free         a collection due, then one free
  poll         a second thread polls memory statistics while this one allocates and frees
  poll-native  the same on PyTorch's own allocator, emptying its cache after every free
The -control cases are the same with no collection due. Every case must return with no
native line seen by Python logging, and with every line enabled the hook's lines must
be on the process's stderr.
"""
import gc
import logging
import os
import subprocess
import sys
import threading

os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
CASES = tuple(f"{operation}{trace}{control}" for operation in ("alloc", "free")
              for trace in ("", "-trace") for control in ("-control", ""))
CASES += tuple(f"{operation}{trace}" for operation in ("poll", "poll-native") for trace in ("", "-trace"))
LIMIT = 60


def hook_line(case):
    if case.startswith("poll-native"):
        return "Freed:"
    return "aimdo_cuda_malloc_async" if case.startswith("alloc") else "aimdo_cuda_free_async"


if len(sys.argv) == 1:
    failed = []
    for case in CASES:
        environment = dict(os.environ, PYTORCH_ALLOC_CONF="backend:native") if case.startswith("poll-native") else None
        try:
            child = subprocess.run([sys.executable, __file__, case], timeout=LIMIT, env=environment,
                                   stderr=subprocess.PIPE, text=True, errors="replace")
            outcome = "returned" if child.returncode == 0 else "failed"
            if outcome == "returned" and "-trace" in case and hook_line(case) not in child.stderr:
                outcome = "logged no hook line to stderr"
            if outcome != "returned":
                sys.stderr.write(child.stderr[-2000:])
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


class NativeLines(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        message = record.getMessage()
        if message.startswith("aimdo:"):
            self.lines.append(message)


native_lines = NativeLines()
logging.getLogger().addHandler(native_lines)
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


if case.startswith("poll"):
    polling = threading.Event()
    polling.set()

    def poll():
        # The statistics call keeps the GIL while it waits for the allocator's mutex.
        while polling.is_set():
            torch.cuda.memory_allocated(device)

    threading.Thread(target=poll, daemon=True).start()
    for _ in range(100):
        value = torch.empty(16 * M, dtype=torch.uint8, device=device)
        del value
        if case.startswith("poll-native"):
            torch.cuda.empty_cache()
    polling.clear()
else:
    held = [torch.empty(128, dtype=torch.uint8, device=device)]
    keep = None if case.endswith("-control") else make_collection_due()
    gc.enable()
    # The new list is the allocation that schedules the collection; no Python runs before the hook.
    if case.startswith("free"):
        held[0] = []
    else:
        taken = torch.empty([128], dtype=torch.uint8, device=device)

assert not native_lines.lines, f"a native log line entered Python: {native_lines.lines[0]}"
os._exit(0)
