"""On a full card the library raises out of memory, and only then.

Run on a disposable CUDA host with the matching native Aimdo build.

The card is filled with a PyTorch tensor, which the library cannot page out. A buffer that
cannot grow and a fault of a range its VBAR is to keep then raise DeviceOutOfMemoryError,
which is a torch.OutOfMemoryError as well. A buffer that cannot grow because a VBAR's page
could not be saved raises a RuntimeError that is neither, and a fault of a range the VBAR
may give up returns None as it always did.
"""
import logging
import os

os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")

import torch
import dinkster_aimdo.control as aimdo

assert aimdo.init("cuda") and aimdo.init_device(0)
from dinkster_aimdo.model_vbar import ModelVBAR
from dinkster_aimdo.vram_buffer import VRAMBuffer

M = 1024 ** 2
device = torch.device("cuda", 0)
torch.empty(1, device=device)  # A VBAR needs the device's CUDA context current on this thread.


def fill():
    free, _ = torch.cuda.mem_get_info(device)
    return torch.empty(free - 16 * M, dtype=torch.uint8, device=device)


def refuse(offset, length):
    raise OSError("the backing file is full")


unsaved = ModelVBAR(256 * M, 0, pageout_callback=refuse)
assert unsaved.fault(unsaved.base_addr, 256 * M) is not None
unsaved.unpin(unsaved.base_addr, 256 * M)
buffer = VRAMBuffer(2048 * M, 0)
buffer.get(16 * M)

held = [fill()]
logging.disable(logging.ERROR)  # The callback's failure is logged.
try:
    buffer.get(512 * M)
except aimdo.DeviceOutOfMemoryError:
    raise AssertionError("pages that could not be saved were reported as exhaustion")
except torch.OutOfMemoryError:
    raise AssertionError("pages that could not be saved were reported as PyTorch's exhaustion")
except RuntimeError as error:
    print("DEVICE_MEMORY_EXHAUSTED unsaved pages:", error, flush=True)
else:
    raise AssertionError("the buffer grew on a full card")
logging.disable(logging.NOTSET)
assert unsaved.loaded_size() == 256 * M

unsaved.close()  # Destruction discards its pages.
held.append(fill())
try:
    buffer.get(512 * M)
except torch.OutOfMemoryError as error:
    assert isinstance(error, aimdo.DeviceOutOfMemoryError), type(error).__mro__
    print("DEVICE_MEMORY_EXHAUSTED buffer:", error, flush=True)
else:
    raise AssertionError("the buffer grew on a full card")

vbar = ModelVBAR(256 * M, 0)
assert vbar.fault(vbar.base_addr, 64 * M) is None, "a range the VBAR may give up is not resident, without an error"
vbar.prioritize()  # Raises the watermark the fault lowered.
vbar.set_watermark_limit(64 * M)
try:
    vbar.fault(vbar.base_addr, 64 * M)
except torch.OutOfMemoryError as error:
    assert isinstance(error, aimdo.DeviceOutOfMemoryError), type(error).__mro__
    print("DEVICE_MEMORY_EXHAUSTED fault:", error, flush=True)
else:
    raise AssertionError("a range was faulted on a full card")

del held
torch.cuda.empty_cache()
assert buffer.get(512 * M)[2] == 512 * M
assert vbar.fault(vbar.base_addr, 64 * M) is not None
vbar.unpin(vbar.base_addr, 64 * M)
vbar.close()
del buffer
print("DEVICE_MEMORY_EXHAUSTED_PASS", flush=True)
