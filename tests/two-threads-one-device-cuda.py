"""Two threads on one device: a VBAR owner and a PyTorch allocation that takes its pages.

Run on a disposable CUDA host with the matching native Aimdo build. This reproduces a crash;
it is not expected to pass without the `locked` argument.

The library keeps a device's VBARs, their pins, residency and watermarks without a lock, so
a VBAR call on one thread and a hooked CUDA allocation on another must not overlap. Here
they do. The owner thread keeps raising its VBAR's watermark, faulting it, filling it with a
new value, registering that value for write-back and unpinning it. The allocating thread
keeps making a PyTorch allocation that only fits by taking the VBAR's pages, and gives the
memory back. A third thread polls memory statistics. Every value the owner wrote must be
found again: still on the device, or saved exactly.

usage: two-threads-one-device-cuda.py <seconds> [nopoll] [plain] [locked]
  nopoll  no statistics thread
  plain   no callback and no registration: the owner only faults, fills and unpins, which
          also runs on a library without set_writeback()
  locked  one lock serializes the owner's VBAR calls and the other thread's allocation; the
          control that finishes

Without `locked` the process ends with a CUDA illegal memory access or a segmentation
fault, usually within seconds. It exits 0 when it ran for the whole time with no error and,
unless `plain`, at least one value saved by the library.
"""
import os
import sys
import threading
import time

os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
import torch
import dinkster_aimdo.control as aimdo

assert aimdo.init("cuda") and aimdo.init_device(0)
from dinkster_aimdo.model_vbar import ModelVBAR, vbar_signature_compare
from dinkster_aimdo.torch import get_tensor_from_raw_ptr

aimdo.set_log_warning()
device = torch.device("cuda", 0)
torch.empty(1, device=device)
M = 1024 ** 2
seconds = float(sys.argv[1])
size = 512 * M
plain = "plain" in sys.argv
vbar = ModelVBAR(size, 0) if plain else ModelVBAR(size, 0, pageout_callback=lambda offset, length: callbacks.append(offset))
if not plain:
    vbar.set_writeback_complete()
SLACK = 1024 * M
callbacks = []
host = torch.zeros(size, dtype=torch.uint8)
counts = {"written": 0, "saved": 0, "resident": 0, "fault_failed": 0, "allocated": 0, "alloc_failed": 0}
errors = []
stop = threading.Event()


class NoLock:
    def __enter__(self):
        pass

    def __exit__(self, *args):
        pass


serial = threading.Lock() if "locked" in sys.argv else NoLock()


def owner():
    signature = None
    value = None
    try:
        while not stop.is_set():
            failed = False
            with serial:
                vbar.set_watermark(size)  # A displaced VBAR keeps its lowered watermark until its owner raises it.
                new = vbar.fault(vbar.base_addr, size)
                if new is None:
                    counts["fault_failed"] += 1
                    failed = True
                if not failed:
                    tensor = get_tensor_from_raw_ptr(vbar.base_addr, size, device)
                    if value is not None and not plain:
                        if vbar.writeback_saved(vbar.base_addr):
                            counts["saved"] += 1
                            if not bool((host == value).all()):
                                errors.append(f"saved bytes differ from {value}")
                        elif vbar_signature_compare(new, signature):
                            counts["resident"] += 1
                            if not bool((tensor == value).all()):
                                errors.append(f"resident bytes differ from {value}")
                        else:
                            errors.append(f"value {value} was displaced without being saved")
                        vbar.clear_writeback(vbar.base_addr)
                    value = (counts["written"] % 250) + 1
                    tensor.fill_(value)
                    torch.cuda.synchronize()
                    if not plain:
                        vbar.set_writeback(vbar.base_addr, size, size, host_ptr=host.data_ptr(), keep_alive=host)
                    signature = new
                    counts["written"] += 1
                    del tensor
                    vbar.unpin(vbar.base_addr, size)
            if failed:
                time.sleep(0.01)
                continue
            time.sleep(0.002)
    except Exception as error:
        errors.append(f"owner: {error!r}")
        stop.set()


def allocator():
    try:
        while not stop.is_set():
            with serial:
                try:
                    taken = torch.empty([SLACK + 384 * M], dtype=torch.uint8, device=device)
                    counts["allocated"] += 1
                    del taken
                except torch.OutOfMemoryError:
                    counts["alloc_failed"] += 1
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            time.sleep(0.002)
    except Exception as error:
        errors.append(f"allocator: {error!r}")
        stop.set()


def poll():
    while not stop.is_set():
        torch.cuda.memory_allocated(device)


assert vbar.fault(vbar.base_addr, size) is not None
vbar.unpin(vbar.base_addr, size)
free, _ = torch.cuda.mem_get_info(device)
held = torch.empty(free - SLACK, dtype=torch.uint8, device=device)
threads = [threading.Thread(target=owner), threading.Thread(target=allocator)]
if "nopoll" not in sys.argv:
    threads.append(threading.Thread(target=poll, daemon=True))
for thread in threads:
    thread.start()
time.sleep(seconds)
stop.set()
for thread in threads[:2]:
    thread.join(30)
alive = [thread.name for thread in threads[:2] if thread.is_alive()]
print("TWO_THREADS_ONE_DEVICE", counts, "callbacks", len(callbacks), "errors", errors[:5], "still running", alive, flush=True)
os._exit(1 if errors or alive or not (plain or counts["saved"]) else 0)
