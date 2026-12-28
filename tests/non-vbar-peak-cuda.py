"""What a device counts beside its VBARs' resident pages, and the peak of that.

Run on a disposable CUDA host with the matching native Aimdo build.

control.get_non_vbar_vram_usage(device) returns (current, baseline, peak): the device
memory the library accounts for the process that is not a VBAR's resident pages, the
value at the last reset, and the most it has been since. On a real device:
  - faulting a VBAR and paging it out move the library's total and not this count;
  - a PyTorch allocation and a VRAM buffer are both in it, by their exact sizes;
  - a buffer that grows after an allocation was freed leaves the peak where the
    allocation put it: the sum of the two separate peaks never was in use, and the
    count says so where adding PyTorch's peak to the buffer's size would not;
  - held together they are their sum;
  - the pages of a captured allocation graph are in it;
  - a reset starts again from what is counted now.

usage: non-vbar-peak-cuda.py [device]
Runs with PyTorch's allocator as PYTORCH_ALLOC_CONF sets it (cudaMallocAsync by
default). Exits 0 with NON_VBAR_PEAK_PASS. Uses about 700 MiB of the device.
"""
import os
import sys

os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
import torch
import dinkster_aimdo.control as aimdo

index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
assert aimdo.init("cuda") and aimdo.init_device(index)
from dinkster_aimdo.model_vbar import ModelVBAR
from dinkster_aimdo.torch import get_tensor_from_raw_ptr
from dinkster_aimdo.vram_buffer import VRAMBuffer

aimdo.set_log_warning()
device = torch.device("cuda", index)
M = 1024 ** 2
WEIGHTS = 256 * M
TAKEN = 300 * M
BUFFER = 64 * M


def count():
    return aimdo.get_non_vbar_vram_usage(index)


def total():
    return aimdo.lib.get_total_vram_usage(aimdo.get_devctx(index))


def take():
    return torch.full([TAKEN], 7, dtype=torch.uint8, device=device)


def given_back():
    """Once the caller dropped its tensor: PyTorch's own allocator keeps the memory until its cache is emptied."""
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()


vbar = ModelVBAR(WEIGHTS, index)
buffer = VRAMBuffer(16 * BUFFER, index)
# Once before anything is measured: what PyTorch sets up on first use is not the subject.
take()
given_back()
assert vbar.fault(vbar.base_addr, WEIGHTS) is not None
get_tensor_from_raw_ptr(vbar.base_addr, WEIGHTS, device).fill_(1)
vbar.unpin(vbar.base_addr, WEIGHTS)
vbar.set_watermark(0)
vbar.set_watermark(WEIGHTS)
torch.cuda.synchronize(device)

aimdo.reset_non_vbar_vram_peak(index)
torch.cuda.reset_peak_memory_stats(device)
base = count()[0]
torch_base = torch.cuda.memory_allocated(device)
assert count() == (base, base, base), count()

# A VBAR's pages: in the total, not in the count.
before = total()
assert vbar.fault(vbar.base_addr, WEIGHTS) is not None
weights = get_tensor_from_raw_ptr(vbar.base_addr, WEIGHTS, device)
weights.fill_(3)
torch.cuda.synchronize(device)
assert int(weights[0]) == 3 and int(weights[-1]) == 3
del weights
vbar.unpin(vbar.base_addr, WEIGHTS)
assert vbar.loaded_size() == WEIGHTS and total() - before == WEIGHTS, (vbar.loaded_size(), total() - before)
assert count() == (base, base, base), f"faulting a VBAR moved the count: {count()} from {base}"

# A PyTorch allocation, then a buffer once it is gone: two peaks at different moments.
taken = take()
assert count() == (base + TAKEN, base, base + TAKEN), (count(), base)
del taken
given_back()
assert count() == (base, base, base + TAKEN), (count(), base)
buffer.get(BUFFER)
torch_peak = torch.cuda.max_memory_allocated(device) - torch_base
separate = torch_peak + buffer.size()
assert count() == (base + BUFFER, base, base + TAKEN), (count(), base)
assert torch_peak == TAKEN and separate == TAKEN + BUFFER, (torch_peak, buffer.size())
apart = count()[2] - base

# The same two held together.
taken = take()
assert count() == (base + BUFFER + TAKEN, base, base + BUFFER + TAKEN), (count(), base)
together = count()[2] - base
del taken
given_back()

# A VBAR paged out: out of the total, the count as it was.
before = total()
vbar.set_watermark(0)
assert vbar.loaded_size() == 0 and before - total() == WEIGHTS
assert count() == (base + BUFFER, base, base + BUFFER + TAKEN), (count(), base)

# Pages of a captured allocation graph, which only the stream-ordered allocator makes.
if "cudaMallocAsync" in os.environ["PYTORCH_ALLOC_CONF"]:
    graph = aimdo.record(torch.cuda.current_stream(device))
    captured = torch.empty(20 * M, dtype=torch.uint8, device=device)
    assert graph.physical_bytes >= 20 * M and count()[0] == base + BUFFER + graph.physical_bytes, (count(), graph.physical_bytes)
    del captured
    graph.pop()
    del graph
    torch.cuda.synchronize(device)
    assert count()[0] == base + BUFFER, count()

aimdo.reset_non_vbar_vram_peak(index)
assert count() == (base + BUFFER,) * 3, count()

print("NON_VBAR_PEAK", {"allocator": os.environ["PYTORCH_ALLOC_CONF"], "device": index, "baseline MiB": base / M,
                        "peak apart MiB": apart / M, "sum of separate peaks MiB": separate / M,
                        "peak together MiB": together / M, "VBAR MiB": WEIGHTS / M}, flush=True)
assert apart == TAKEN and together == TAKEN + BUFFER
print("NON_VBAR_PEAK_PASS", flush=True)
