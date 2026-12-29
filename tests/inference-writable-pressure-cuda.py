"""Dirty pages of a writable model survive eviction under device pressure, in dinkster-inference.

Run on a disposable CUDA host with the matching native Aimdo build and a dinkster-inference
checkout on PYTHONPATH. The library imports comfy_aimdo, so this test presents this package
to it under that name, in this process only; --upstream leaves the installed comfy_aimdo in
place as a control.

A writable model is written while resident. Part of the card is then held and a read-only
model larger than what is left is walked twice, so the library evicts the writable model's
pages and can keep only part of the read-only model on the device. Every value is read back
and compared: the writable model's from wherever its write-back put them, the read-only
model's from the device where it is resident and from its file where it is not.

--withhold-callback gives the writable model's VBAR no page-out callback. An inference that
registers its device copies with set_writeback() still passes: the library saves them. One
that relies on the callback alone loses its writes on eviction and must fail, which is the
check that this test can fail.
"""
import argparse
import importlib
import importlib.abc
import importlib.util
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--upstream", action="store_true", help="use the installed comfy_aimdo")
parser.add_argument("--withhold-callback", action="store_true", help="give the writable VBAR no page-out callback")
parser.add_argument("--no-pins", action="store_true", help="no page-locked host copies: write-back goes to the file")
parser.add_argument("--fast-disk", action="store_true", help="load both models with the fast disk policy")
parser.add_argument("--hold-gib", type=float, default=None, help="device memory held; default leaves 5 GiB free")
arguments = parser.parse_args()

os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")

if not arguments.upstream:
    class _AsComfyAimdo(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        """comfy_aimdo.<name> is dinkster_aimdo.<name>, imported when first asked for."""

        def find_spec(self, fullname, path, target=None):
            if fullname == "comfy_aimdo" or fullname.startswith("comfy_aimdo."):
                return importlib.util.spec_from_loader(fullname, self, is_package=fullname == "comfy_aimdo")
            return None

        def create_module(self, spec):
            return importlib.import_module("dinkster_aimdo" + spec.name[len("comfy_aimdo"):])

        def exec_module(self, module):
            pass

    sys.meta_path.insert(0, _AsComfyAimdo())

import torch
import comfy_aimdo.control as aimdo

assert aimdo.init("cuda") and aimdo.init_device(0)
aimdo.set_log_warning()  # At the default level every allocation's trace line enters Python inside the hook.
import comfy_aimdo.model_vbar
from dinkster_inference import memory_management, model_management, model_patcher, model_prefetch, ops, utils

memory_management.aimdo_enabled = True
model_management.DISABLE_PINNED_MEMORY = arguments.no_pins
device = torch.device("cuda", 0)
torch.empty(1, device=device)
PAGE = 32 << 20
TILE = 4093  # Prime, so a value's place in its tile follows its offset in the tensor.

# Every VBAR the library makes, and the ranges it was asked to page out.
vbars = []
RealVBAR = comfy_aimdo.model_vbar.ModelVBAR


class RecordingVBAR(RealVBAR):
    def __init__(self, size, device_index, pageout_callback=None):
        self.given_callback = pageout_callback is not None
        self.paged_out = []
        if pageout_callback is not None:
            given = pageout_callback

            def pageout_callback(offset, length):
                self.paged_out.append((offset, length))
                given(offset, length)

            if arguments.withhold_callback:
                pageout_callback = None
        super().__init__(size, device_index, pageout_callback=pageout_callback)
        vbars.append(self)


comfy_aimdo.model_vbar.ModelVBAR = RecordingVBAR


def tile(seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(1, 256, (TILE,), dtype=torch.uint8, generator=generator).to(device)


def expected(seed, start, length):
    values = tile(seed)
    first = start % TILE
    return values.repeat((first + length) // TILE + 1)[first:first + length]


def visit(layer, seed, write):
    """Reads, or writes, the whole of one tensor in pieces; returns whether a read matched."""
    matched = True
    model_prefetch.pin_modules([layer], device)
    with layer.access(device, write=write) as (value, _):
        for start in range(0, value.numel(), PAGE):
            piece = value[start:start + PAGE]
            if write:
                piece.copy_(expected(seed, start, piece.numel()))
            elif not torch.equal(piece, expected(seed, start, piece.numel())):
                matched = False
    model_prefetch.cleanup_prefetched_modules(None, [layer])
    return matched


def build(sizes, writable):
    model = torch.nn.ModuleList([ops.WritableWeight((size,), torch.uint8) for size in sizes])
    model.comfy_writable = writable
    state, file = utils.create_safetensors(model.state_dict())
    model.load_state_dict(state, assign=True)
    patcher = model_patcher.ModelPatcherDynamic(model, device, torch.device("cpu"), fast_disk=arguments.fast_disk)
    patcher.load(device)
    return model, patcher, file


free, total = torch.cuda.mem_get_info(device)
hold_bytes = int(arguments.hold_gib * 2**30) if arguments.hold_gib is not None else free - (5 << 30)
assert hold_bytes > 0, "the card has less than 5 GiB free"

# The writable model, written while it is resident.
writable_sizes = [PAGE + 123, 13, (256 << 20) + 37, (512 << 20) + 5, 200 << 20]
writable, writable_patcher, writable_file = build(writable_sizes, True)
writable_vbar = vbars[-1]
assert writable_vbar.given_callback, "the library gave its writable model no page-out callback"
for index, layer in enumerate(writable):
    visit(layer, 100 + index, write=True)
torch.cuda.synchronize(device)
resident_before = writable_patcher.loaded_size()
assert resident_before >= sum(writable_sizes), (resident_before, sum(writable_sizes))
assert all(layer._v_signature is not None for layer in writable if layer.weight.numel() > 16 * 1024)

# A read-only model that does not fit in what the held card leaves.
held = torch.empty(hold_bytes, dtype=torch.uint8, device=device)
readonly_sizes = [(1 << 30) + 77 * index for index in range(5)]
readonly, readonly_patcher, readonly_file = build(readonly_sizes, False)
readonly_vbar = vbars[-1]
assert not readonly_vbar.given_callback, "a read-only model was given a page-out callback"
source = torch.empty(max(readonly_sizes), dtype=torch.uint8)
for index, layer in enumerate(readonly):
    piece = source[:layer.weight.numel()]
    for start in range(0, piece.numel(), PAGE):
        piece[start:start + PAGE].copy_(expected(200 + index, start, min(PAGE, piece.numel() - start)))
    memory_management.write_tensor_file_slice(layer.weight, piece)
del source

readonly_matched = True
readonly_resident_by_visit = []
for _ in range(2):
    for index, layer in enumerate(readonly):
        readonly_matched &= visit(layer, 200 + index, write=False)
        readonly_resident_by_visit.append(readonly_patcher.loaded_size() >> 20)
torch.cuda.synchronize(device)
resident_under_pressure = writable_patcher.loaded_size()
readonly_resident = max(readonly_resident_by_visit)

# The card is free again: the writable model comes back and is read.
del held
writable_patcher.load(device)
writable_matched = [visit(layer, 100 + index, write=False) for index, layer in enumerate(writable)]
torch.cuda.synchronize(device)
resident_after = writable_patcher.loaded_size()

# Its values also reach the backing file once written out.
writable_patcher.flush_writes()
file_matched = []
for index, layer in enumerate(writable):
    stored = torch.empty(layer.weight.shape, dtype=torch.uint8)
    assert memory_management.read_tensor_file_slice_into(layer.weight, stored)
    file_matched.append(torch.equal(stored, expected(100 + index, 0, stored.numel()).cpu()))

print("RESULT", {
    "aimdo": RealVBAR.__module__,
    "pins": not arguments.no_pins, "fast_disk": arguments.fast_disk, "callback_withheld": arguments.withhold_callback,
    "held_mib": hold_bytes >> 20,
    "writable_resident_mib": [resident_before >> 20, resident_under_pressure >> 20, resident_after >> 20],
    "writable_ranges_paged_out": len(writable_vbar.paged_out),
    "writable_bytes_paged_out": sum(length for _, length in writable_vbar.paged_out),
    "readonly_resident_mib_by_visit": readonly_resident_by_visit, "readonly_of_mib": sum(readonly_sizes) >> 20,
    "readonly_ranges_paged_out": len(readonly_vbar.paged_out),
    "writable_matched": writable_matched, "file_matched": file_matched, "readonly_matched": readonly_matched,
}, flush=True)

assert readonly_resident < sum(readonly_sizes) >> 20, "the read-only model fit; hold more of the card"
assert readonly_resident > 0, "none of the read-only model was resident; hold less of the card"
assert resident_under_pressure < resident_before, "the writable model was not evicted"
assert not readonly_vbar.paged_out
assert readonly_matched, "a read-only value changed across eviction and reload"
assert all(writable_matched), "a written value was lost across eviction and reload"
assert all(file_matched), "a written value did not reach the backing file"
assert arguments.withhold_callback or writable_vbar.paged_out, "pages left the device without a page-out callback"
assert resident_after > resident_under_pressure, "the writable model did not come back to the device"

for patcher in (writable_patcher, readonly_patcher):
    patcher.unpatch_model(device_to=torch.device("cpu"))
for model in (writable, readonly):
    model.dynamic_vbars.clear()
for vbar in vbars:
    vbar.close()
writable_file.close()
readonly_file.close()
print("INFERENCE_WRITABLE_PRESSURE_PASS", flush=True)
