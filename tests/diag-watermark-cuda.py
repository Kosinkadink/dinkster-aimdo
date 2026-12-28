"""Run on a disposable CUDA host with the diagnostic Aimdo build.

Every change of a VBAR's watermark must be in the ring, at the site that made it,
and every refused fault must say which of the three returns refused it.
"""
import os
import sys

os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")

import torch
import comfy_aimdo.control as aimdo

assert aimdo.init("cuda") and aimdo.init_device(0)
from comfy_aimdo.model_vbar import ModelVBAR
from comfy_aimdo.vram_buffer import VRAMBuffer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "diagnostics"))
import aimdo_diag

PAGE = 32 * 1024 ** 2
GIB = 1024 ** 3
ring = aimdo_diag.Ring(aimdo.lib)
watermarks = {}  # vbar pointer -> the watermark the records say it has
seen = []


def take(expect_sites=None):
    """Reads the new records and checks that each VBAR's changes form one chain."""
    records = ring.read()
    for r in records:
        if r["kind"] == "watermark":
            assert r["watermark_before"] != r["watermark_after"], r
            assert watermarks[r["vbar"]] == r["watermark_before"], (watermarks[r["vbar"]], r)
            watermarks[r["vbar"]] = r["watermark_after"]
        seen.append(r)
    if expect_sites is not None:
        assert [(r["kind"], r["site"]) for r in records] == expect_sites, [aimdo_diag.describe(r) for r in records]
    return records


def settled(*vbars):
    take()
    for vbar in vbars:
        assert watermarks[vbar._ptr] == vbar.get_watermark(), (watermarks[vbar._ptr], vbar.get_watermark())


def make(size):
    vbar = ModelVBAR(size, 0)
    watermarks[vbar._ptr] = vbar.get_nr_pages()
    return vbar


free, total = torch.cuda.mem_get_info(0)
assert ring.lost == 0

# Calls that set the watermark themselves.
small = make(4 * GIB)
small.prioritize()
take([])  # already at every page: nothing changed
small.set_watermark(GIB)
r, = take([("watermark", "set_watermark")])
assert (r["watermark_before"], r["watermark_after"], r["request"]) == (128, 32, GIB)

assert small.fault(small.base_addr + 40 * PAGE, PAGE) is None
r, = take([("fault_refused", "fault_entry")])
assert (r["vbar"], r["requester"], r["page_start"], r["page_end"]) == (small._ptr, small._ptr, 40, 41)
assert r["watermark_before"] == r["watermark_after"] == 32  # above it before the call

small.prioritize()
r, = take([("watermark", "prioritize")])
assert (r["watermark_before"], r["watermark_after"]) == (32, 128)

assert small.fault(small.base_addr, 2 * PAGE) is not None
small.unpin(small.base_addr, 2 * PAGE)
take([])
assert small.free_memory(3 * PAGE) == 2 * PAGE
r, = take([("watermark", "free_memory")])
assert (r["watermark_before"], r["watermark_after"], r["pages_unmapped"], r["resident_after"]) == (128, 0, 2, 0)
assert r["request"] == 3 * PAGE
small.prioritize()
take([("watermark", "prioritize")])
settled(small)

# A fault that needs room takes it from the VBAR below it, in its allocation check.
low = make(total)
room = (free - 2 * GIB) // (8 * PAGE) * 8 * PAGE
for offset in range(0, room, 8 * PAGE):  # in steps: one fault wants its range in spare room twice
    assert low.fault(low.base_addr + offset, 8 * PAGE) is not None
    low.unpin(low.base_addr + offset, 8 * PAGE)
take([])
settled(low, small)
assert low.get_watermark() == low.get_nr_pages()
small.prioritize()
assert small.fault(small.base_addr, 3 * GIB) is not None
small.unpin(small.base_addr, 3 * GIB)
records = take()
checks = [r for r in records if r["site"] == "fault_alloc_check"]
assert checks and all(r["kind"] == "watermark" and r["vbar"] == low._ptr and r["requester"] == small._ptr
                      and (r["page_start"], r["page_end"]) == (0, 96) for r in checks), records
assert sum(r["pages_unmapped"] for r in checks) >= 16  # at least what the fault lacked
assert checks[0]["request"] < 0  # the surplus the check started from
assert checks[0]["poll_seq"] >= 1 and checks[0]["capacity"] == total
settled(low, small)

# So does a CUDA allocation the library hooks, and it says what it asked for.
before = low.get_watermark()
block = torch.empty(3 * GIB, dtype=torch.uint8, device="cuda:0")
records = take()
hooked = [r for r in records if r["site"] in ("malloc", "malloc_async")]
assert hooked and hooked[0]["vbar"] == low._ptr and hooked[0]["requester"] == 0, records
assert hooked[0]["deficit_size"] >= 3 * GIB and hooked[0]["request"] == hooked[0]["deficit"] > 0, hooked[0]
assert hooked[0]["deficit"] == max(hooked[0]["deficit_simple"], hooked[0]["deficit_delta"]) + hooked[0]["extra_headroom"]
assert low.get_watermark() < before
settled(low, small)
del block
torch.cuda.empty_cache()

# A buffer the library grows itself.
before = low.get_watermark() + small.get_watermark()
room = torch.cuda.mem_get_info(0)[0]
buffer = VRAMBuffer(room + 2 * GIB, 0)
buffer.get(room + GIB, 0)
records = take()
grown = [r for r in records if r["site"] in ("vrambuf", "vrambuf_retry")]
assert grown and low.get_watermark() + small.get_watermark() < before, records
settled(low, small)
del buffer

# Once the watermark fell during a call, the refusal says so.
small.set_watermark(0)
small.prioritize()
take()
low.set_watermark_limit(low.get_watermark() * PAGE)  # nothing below gives way
block = torch.empty(torch.cuda.mem_get_info(0)[0] - GIB // 2, dtype=torch.uint8, device="cuda:0")
small.prioritize()  # the allocation may have lowered it already
take()
entry = small.get_watermark()
assert entry == 128
assert small.fault(small.base_addr, 4 * GIB) is None
records = take()
refused, = [r for r in records if r["kind"] == "fault_refused"]
assert refused["site"] in ("fault_alloc_check", "fault_entry"), refused
assert refused["watermark_before"] == entry and refused["watermark_after"] == small.get_watermark() < 128, refused
lowered = [r for r in records if r["kind"] == "watermark" and r["vbar"] == small._ptr]
assert lowered and lowered[-1]["site"] == refused["site"] and lowered[-1]["pages_unmapped"] == 0, records
settled(low, small)

assert ring.lost == 0
sites = sorted({(r["kind"], r["site"]) for r in seen})
print("DIAG_WATERMARK", len(seen), "records", sites, flush=True)
for r in seen[-3:]:
    print(" ", aimdo_diag.describe(r), flush=True)
print("DIAG_WATERMARK_PASS", flush=True)
