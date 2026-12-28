"""What a device's default memory pool gives back to one trim_pool() call.

Run on a disposable CUDA host with the matching native Aimdo build, one trial a process:

    python tests/pool-trim-granularity-cuda.py <shape> <request>

tests/pool-trim-granularity.sh runs every shape with every request.

A trial holds two tensors whose bytes it knows, allocates the tensors of its shape around
the second and frees them, so that PyTorch's pool keeps their memory for reuse. It waits
for the device, asks trim_pool() once for the request, and reads what changed from the
driver itself: the pool's reserved and used bytes and the device's free memory, none of
them through the library. It then checks the two tensors' bytes and frees them.

A shape is the sizes freed, in MiB, in allocation order; "keep" is where the second held
tensor is allocated. A request is the shortfall asked for: nothing, 1 MiB, 48 MiB, half of
what the pool keeps for reuse, or all of it.

Prints one line, POOL_TRIM_TRIAL and a JSON object. The exit code is 0 where the trial
measured something, also a pool that gave back less than asked or nothing; 3 where the
host or the build is not what the trial needs, before anything was trimmed; 4 where the
call or the device did something no correct trim does. "end" in the object is the pool
once the trial's own tensors are freed.
"""
import ctypes
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")

import torch
import dinkster_aimdo.control as aimdo

M = 1024 ** 2
HELD = 32 * M
SHAPES = {
    "blocks": [32, 32, 32, 32, "keep", 32, 32, 32, 32],
    "one": [256, "keep"],
    "mixed": [1, 2, 4, 8, "keep", 16, 32, 64, 128],
}
REQUESTS = ("zero", "small", "mid", "half", "exact")
# CUmemPool_attribute
RELEASE_THRESHOLD, RESERVED_CURRENT, USED_CURRENT = 4, 5, 7

record = {}


def finish(code, reason=None):
    record["exit"] = code
    if reason:
        record["stopped"] = reason
    print("POOL_TRIM_TRIAL", json.dumps(record, sort_keys=True), flush=True)
    sys.exit(code)


if len(sys.argv) != 3 or sys.argv[1] not in SHAPES or sys.argv[2] not in REQUESTS:
    sys.exit(f"usage: {sys.argv[0]} {'|'.join(SHAPES)} {'|'.join(REQUESTS)}")
shape, request = sys.argv[1:]
record.update(shape=shape, request=request, freed_mib=[size for size in SHAPES[shape] if size != "keep"], torch=torch.__version__)

# The build under test, and no other: the module's file, the one library it loaded, its bytes.
library = Path(aimdo.__file__).resolve().parent / "aimdo.so"
record.update(module=str(Path(aimdo.__file__).resolve()), library_sha256=hashlib.sha256(library.read_bytes()).hexdigest())
if os.environ.get("POOL_TRIM_LIB_SHA256", record["library_sha256"]) != record["library_sha256"]:
    finish(3, "the library beside the module is not the build that was to be tested")
if not (aimdo.init("cuda") and aimdo.init_device(0)):
    finish(3, "the library did not start on device 0")
loaded = sorted({line.split()[-1] for line in open("/proc/self/maps") if line.rstrip().endswith("aimdo.so")})
record["loaded"] = loaded
if loaded != [str(library)]:
    finish(3, "the library loaded is not the one beside the module")

device = torch.device("cuda", 0)
anchor = torch.empty(1, device=device)  # The device's CUDA context is current on this thread from here.
record["backend"] = torch.cuda.get_allocator_backend()
if record["backend"] != "cudaMallocAsync":
    finish(3, "PyTorch does not allocate from a memory pool")

cuda = ctypes.CDLL("libcuda.so.1")
cuda.cuDeviceGetDefaultMemPool.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
cuda.cuMemPoolGetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]


def driver(result, what):
    if result:
        finish(3, f"{what} failed: CUDA error {result}")


def pool(attribute):
    handle, value, ordinal = ctypes.c_void_p(), ctypes.c_uint64(), ctypes.c_int()
    driver(cuda.cuDeviceGet(ctypes.byref(ordinal), 0), "cuDeviceGet")
    driver(cuda.cuDeviceGetDefaultMemPool(ctypes.byref(handle), ordinal), "cuDeviceGetDefaultMemPool")
    driver(cuda.cuMemPoolGetAttribute(handle, attribute, ctypes.byref(value)), "cuMemPoolGetAttribute")
    return value.value


def measure():
    """The pool and the device as the driver has them, and PyTorch's own counts."""
    return {
        "pool_reserved": pool(RESERVED_CURRENT),
        "pool_used": pool(USED_CURRENT),
        "driver_free": torch.cuda.mem_get_info(device)[0],
        "torch_allocated": torch.cuda.memory_allocated(device),
        "torch_reserved": torch.cuda.memory_reserved(device),
    }


def held(seed):
    host = torch.randint(0, 256, (HELD,), dtype=torch.uint8, generator=torch.Generator().manual_seed(seed))
    return host, host.to(device)


record["release_threshold"] = pool(RELEASE_THRESHOLD)
record["start"] = measure()
if record["start"]["driver_free"] < 3 * 1024 * M:
    finish(3, "less than 3 GiB of the device is free")

kept = [held(1)]
freed = []
for size in SHAPES[shape]:
    if size == "keep":
        kept.append(held(2))
    else:
        freed.append(torch.empty(size * M, dtype=torch.uint8, device=device).fill_(1))
torch.cuda.synchronize(device)
record["allocated"] = measure()
asked = len(kept) * HELD + sum(record["freed_mib"]) * M
if record["allocated"]["pool_used"] - record["start"]["pool_used"] < asked:
    finish(3, "PyTorch's tensors are not in the device's default memory pool")

del freed
record["freed_before_wait"] = measure()
torch.cuda.synchronize(device)
record["before"] = before = measure()
cached = before["pool_reserved"] - before["pool_used"]
shortfall = {"zero": 0, "small": M, "mid": 48 * M, "half": cached // 2, "exact": cached}[request]
record.update(cached_before=cached, shortfall=shortfall)

# The one call of the trial.
try:
    result = aimdo.trim_pool(0, shortfall)
except Exception as error:
    record["after"] = measure()
    finish(4, f"trim_pool raised {type(error).__name__}: {error}")
record["after"] = after = measure()
record.update(status=result.status, released=result.released, cached=result.cached,
              pool_gave_back=before["pool_reserved"] - after["pool_reserved"],
              driver_free_rose=after["driver_free"] - before["driver_free"])

record["held_intact"] = all(torch.equal(tensor.cpu(), host) for host, tensor in kept)
del kept, anchor
torch.cuda.synchronize(device)
record["end"] = measure()

if not record["held_intact"]:
    finish(4, "a tensor in use lost its bytes")
if after["pool_used"] != before["pool_used"]:
    finish(4, "the bytes in use changed across the trim")
# A call that needs nothing asks the library nothing, and reports no bytes.
counts = (0, 0) if result.status == "not_needed" else (record["pool_gave_back"], after["pool_reserved"] - after["pool_used"])
if (result.released, result.cached) != counts or (result.status == "not_needed" and record["pool_gave_back"]):
    finish(4, "the library's counts are not the driver's")
expected = {"not_needed"} if not shortfall else {"nothing_cached"} if not cached else {"trimmed", "nothing_released"}
if result.status not in expected or (result.status == "trimmed") != (result.released > 0):
    finish(4, "the status does not fit the request and the bytes")
finish(0)
