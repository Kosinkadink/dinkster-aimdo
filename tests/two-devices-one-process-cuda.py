"""Two devices in one process: one device's held page-out callback does not stop the other.

Run on a disposable CUDA host with the matching native Aimdo build.

One process initializes both devices. Each has a VBAR of its own with a page-out callback
that saves its pages to a host buffer of its own, and distinct values in every page. A
thread pages out the first device's VBAR, and its callback stops at a barrier. While it is
held there:
  - another VBAR call on the same device must wait (so the callback does hold that device);
  - a thread on the second device must finish, within a time limit, a VBAR call that runs
    that device's own callbacks, an exact comparison of what they saved, a fault that fills
    the pages again and reads them back, and a CUDA allocation the library hooks.
The barrier is then lifted, the first device's page-out finishes, and what its callback
saved is compared exactly. The same is done with the devices' roles exchanged.

The library does not choose the CUDA context: a thread makes a device current before it
makes VBAR calls for that device, as every thread here does.

usage: two-devices-one-process-cuda.py [first second]   device indexes, default 0 1
       two-devices-one-process-cuda.py same [device]    control for a host with one device:
           both roles on it. The second role must then wait for the barrier, not finish.
       two-devices-one-process-cuda.py cross [first second]   a separate question, in a
           process of its own: a thread whose current device is the first pages out the
           second device's VBAR, as a host does that frees another device's model.

Uses about 400 MiB of each device and ends in seconds. A watchdog ends the process after
120 seconds with every thread's stack. Exits 0 with TWO_DEVICES_ONE_PROCESS_PASS, with
ONE_DEVICE_WAITS_PASS for `same`, or with CROSS_DEVICE_CALL_PASS for `cross`.
"""
import faulthandler
import functools
import os
import sys
import threading
import time

faulthandler.dump_traceback_later(120, exit=True)
os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
import torch
import dinkster_aimdo.control as aimdo

same = "same" in sys.argv and "cross" not in sys.argv
numbers = [int(argument) for argument in sys.argv[1:] if argument.isdigit()]
if same:
    indexes = [(numbers + [0])[0]] * 2
else:
    indexes = (numbers + [0, 1])[:2] if len(numbers) != 1 else None
    assert indexes and indexes[0] != indexes[1], "name two different devices, or `same`"
    assert torch.cuda.device_count() > max(indexes), f"this host has {torch.cuda.device_count()} CUDA device(s)"
assert aimdo.init("cuda") and aimdo.init_devices(sorted(set(indexes))), "both devices in one process"
from dinkster_aimdo.model_vbar import ModelVBAR
from dinkster_aimdo.torch import get_tensor_from_raw_ptr

aimdo.set_log_warning()
M = 1024 ** 2
PAGE = 32 * M
PAGES = 4
SIZE = PAGES * PAGE
LIMIT = 30  # seconds any step may take
errors = []


def on_device(method):
    @functools.wraps(method)
    def call(self, *args):
        with torch.cuda.device(self.index):
            # A thread that has made no CUDA call yet has no current context, whatever
            # device PyTorch names as current: this call binds the device's.
            torch.cuda.synchronize(self.index)
            return method(self, *args)

    return call


class Owner:
    """One device's VBAR, the host buffer its callback saves to, and what its pages should hold."""

    def __init__(self, index, base):
        self.index = index
        self.device = torch.device("cuda", index)
        torch.empty(1, device=self.device)
        self.base = base
        self.round = 0
        self.host = torch.zeros(SIZE, dtype=torch.uint8)
        self.callbacks = []
        self.entered = threading.Event()
        self.release = threading.Event()
        self.hold = False
        self.held_for = None
        self.vbar = ModelVBAR(SIZE, index, pageout_callback=self.pageout)
        self.other = ModelVBAR(PAGE, index)

    def values(self):
        return [(self.base + 16 * self.round + page) % 250 + 1 for page in range(PAGES)]

    def pageout(self, offset, length):
        if self.hold and not self.callbacks:
            started = time.time()
            self.entered.set()
            if not self.release.wait(2 * LIMIT):
                errors.append(f"device {self.index}: nothing lifted the barrier")
            self.held_for = time.time() - started
        self.callbacks.append(offset)
        self.host[offset:offset + length].copy_(get_tensor_from_raw_ptr(self.vbar.base_addr + offset, length, self.device))

    @on_device
    def fill(self):
        self.round += 1
        self.vbar.set_watermark(SIZE)
        assert self.vbar.fault(self.vbar.base_addr, SIZE) is not None, f"device {self.index}: no room for {SIZE // M} MiB"
        tensor = get_tensor_from_raw_ptr(self.vbar.base_addr, SIZE, self.device)
        for page, value in enumerate(self.values()):
            tensor[page * PAGE:(page + 1) * PAGE].fill_(value)
        torch.cuda.synchronize(self.device)
        read = [int(tensor[page * PAGE + 7]) for page in range(PAGES)] + [int(tensor[-1])]
        del tensor
        self.vbar.unpin(self.vbar.base_addr, SIZE)
        assert read == self.values() + [self.values()[-1]], f"device {self.index} reads back {read}"

    @on_device
    def page_out(self):
        """A VBAR call that runs this device's callback for every page."""
        self.callbacks.clear()
        self.vbar.set_watermark(0)
        assert self.vbar.loaded_size() == 0 and sorted(self.callbacks) == [page * PAGE for page in range(PAGES)], \
            f"device {self.index}: {len(self.callbacks)} callbacks, {self.vbar.loaded_size() // M} MiB left"
        for page, value in enumerate(self.values()):
            saved = self.host[page * PAGE:(page + 1) * PAGE]
            assert bool((saved == value).all()), f"device {self.index} page {page}: saved {int(saved[0])}, wrote {value}"

    @on_device
    def another_call(self):
        assert self.other.fault(self.other.base_addr, PAGE) is not None
        self.other.unpin(self.other.base_addr, PAGE)
        self.other.set_watermark(0)
        self.other.set_watermark(PAGE)

    @on_device
    def progress(self):
        """What a device must be able to finish while another device's callback is held."""
        self.page_out()
        self.fill()
        value = self.values()[0]
        taken = torch.full([64 * M], value, dtype=torch.uint8, device=self.device)
        torch.cuda.synchronize(self.device)
        assert int(taken[0]) == value and int(taken[-1]) == value and taken.device.index == self.index
        del taken


def run(target, done):
    def body():
        try:
            target()
        except Exception as error:
            errors.append(repr(error))
        done.set()

    thread = threading.Thread(target=body, daemon=True)
    thread.start()
    return thread


def held_callback(holder, mover):
    """Holds `holder`'s page-out callback at the barrier. Returns how long `mover` took, or None if it waited."""
    holder.fill()
    mover.fill()
    holder.entered.clear()
    holder.release.clear()
    holder.hold = True
    paged, called, moved = threading.Event(), threading.Event(), threading.Event()
    run(holder.page_out, paged)
    assert holder.entered.wait(LIMIT), f"device {holder.index}: the callback was never called {errors}"

    try:
        run(holder.another_call, called)
        assert not called.wait(1), f"device {holder.index}: another VBAR call ran beside the held callback"
        started = time.time()
        run(mover.progress, moved)
        finished = moved.wait(2 if same else LIMIT)
        seconds = time.time() - started if finished else None
        assert not paged.is_set() and not holder.release.is_set() and not errors, errors
    finally:
        holder.release.set()
    assert paged.wait(LIMIT) and called.wait(LIMIT) and moved.wait(LIMIT), "a thread did not return after the barrier"
    holder.hold = False
    assert not errors, errors
    assert holder.held_for is not None and (seconds is None or seconds < holder.held_for)
    return seconds


first, second = Owner(indexes[0], 10), Owner(indexes[1], 130)
if "cross" in sys.argv:
    second.fill()
    with torch.cuda.device(first.index):
        torch.cuda.synchronize(first.index)
        assert torch.cuda.current_device() == first.index
        Owner.page_out.__wrapped__(second)  # every page saved exactly, by a thread on the other device
        assert torch.cuda.current_device() == first.index, "the call left the thread on another device"
    second.fill()
    first.fill()
    first.page_out()
    print("CROSS_DEVICE_CALL_PASS", {"caller on": first.index, "VBAR on": second.index}, flush=True)
    faulthandler.cancel_dump_traceback_later()
    sys.exit(0)
took = [held_callback(first, second), held_callback(second, first)]
# Neither device's buffer holds the other's values, on the host or on the device.
for owner in (first, second):
    owner.fill()
    owner.page_out()
    assert set(owner.host.unique().tolist()) == set(owner.values()), f"device {owner.index}: foreign bytes"
print("TWO_DEVICES_ONE_PROCESS", {"devices": indexes, "other device finished in": [None if s is None else round(s, 3) for s in took],
                                  "callback held for": [round(first.held_for, 3), round(second.held_for, 3)]}, "errors", errors, flush=True)
if same:
    assert took == [None, None], f"one device let a second VBAR call finish beside a held callback: {took}"
    print("ONE_DEVICE_WAITS_PASS", flush=True)
else:
    assert None not in took, f"a device waited for the other device's callback: {took}"
    print("TWO_DEVICES_ONE_PROCESS_PASS", flush=True)
faulthandler.cancel_dump_traceback_later()
