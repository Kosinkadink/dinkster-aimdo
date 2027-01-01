# Dinkster AIMDO

AIMDO (AI Model Dynamic Offloader) lets a PyTorch application keep model
weights in GPU memory while there is room and reload evicted weights from
host memory when needed. The application must manage the weights through
AIMDO. Installing the package alone does not change how PyTorch loads a model.

**To install or update Dinkster, follow the [Dinkster guide](https://github.com/Kosinkadink/Dinkster).**
The managed Python runtime selects its dependencies. The instructions below
are for developers integrating the allocator in a separate environment.

## Check the released Python package

Use Python 3.12+ and install [PyTorch](https://pytorch.org/get-started/locally/)
2.8+ separately. Native offloading with the 0.6.2 wheels requires an NVIDIA
GPU, CUDA 12.8+ and a compatible PyTorch build on Linux or Windows 11+.

```sh
python -m pip install dinkster-aimdo==0.6.2
```

Run this in a fresh Python process. Call `control.init()` **before importing
PyTorch**, including modules such as `dinkster_aimdo.torch` that import it.

```python
from dinkster_aimdo import control

loaded = control.init()
import torch

ready = loaded and torch.cuda.is_available() and control.init_device(torch.cuda.current_device())
print("Native library loaded:", loaded)
print("Device initialized:", ready)
```

Loading the library does not prove a device is available. If `ready` is
false, skip AIMDO allocations and use ordinary PyTorch tensors. If it is
true, see the [layer example](https://github.com/Kosinkadink/dinkster-aimdo/blob/main/examples/example.py)
for weight allocation, reuse and fallback. That example assumes CUDA device
0 and deliberately creates memory pressure. Use an idle test GPU.

## What the wheels contain

- [PyPI](https://pypi.org/project/dinkster-aimdo/0.6.2/) provides CUDA native
  wheels for Linux x86_64 and aarch64 and Windows x64 and ARM64. These use
  the CPython 3.12 stable ABI. A matching platform tag does not guarantee
  compatible hardware or drivers.
- Where no native wheel matches, pip can select the pure Python wheel, for
  example on macOS. It has no native library. The import works and
  `control.init()` returns `False`.
- The [GitHub releases](https://github.com/Kosinkadink/dinkster-aimdo/releases)
  contain native wheels and a JSON manifest with the source commit, filenames,
  platform tags, sizes and SHA-256 hashes. The pure Python wheel is PyPI-only.

## How to use a weight safely

Create a `ModelVBAR` (Virtual Base Address Register) for the model. It reserves
GPU address space without allocating physical VRAM. Allocate weights in order
of importance, highest priority first. **Accessing an unmapped weight can
crash the process.** Keep a host copy and call `vbar_fault(weight)` before
each use.

1. If the result is `None`, copy the host weight into a temporary PyTorch
   tensor on the device. Use that tensor for this layer and release it after use.
2. Otherwise, compare the returned signature with the last one saved for this
   weight using `vbar_signature_compare`. On first use or a mismatch, copy
   the host data into the mapped tensor with `copy_()` and save the signature.
   A matching signature means the previous contents can be reused.
3. After using a successfully mapped weight, call `vbar_unpin(weight)` so
   the allocator can evict it under pressure.

Newer VBARs have priority over older ones. Within a VBAR, lower addresses
have priority. Mapping a higher-priority weight can evict lower-priority
weights. Eviction sets a watermark above which faults fail immediately,
avoiding repeated reloads on each iteration. Call `prioritize()` when
returning to an older model to promote its VBAR and reset its watermark.

The CUDA backend reserves, creates and maps memory with `cuMemAddressReserve`,
`cuMemCreate` and `cuMemMap`. AIMDO cannot distinguish heavy use from
fragmentation in PyTorch's caching allocator. If unused reservations crowd
out the next model, release unused tensors and call `torch.cuda.empty_cache()`
between model runs. This does not free live tensors.

## Experimental AMD source build

The HIP backend uses the corresponding HIP virtual memory APIs. It requires
ROCm 7+ and a compatible PyTorch build. The published 0.6.2 wheels do not
include it. On Linux, from a source checkout with GCC, CMake, Make, curl,
tar and patch installed, build both libraries before installing the package:

```sh
AIMDO_BUILD_ROCM=1 bash scripts/build-linux-aimdo.sh
python -m pip install .
```

The script downloads and builds funchook and writes `aimdo.so` and
`aimdo_rocm.so` into `dinkster_aimdo/`. For a Windows HIP build, compile
`src-hip/dispatch.c` instead of `src-cuda/dispatch.c` with
`/D__HIP_PLATFORM_AMD__` and output `aimdo_rocm.dll`.

## Testing

Development tests use standard GIL Python 3.14, the default in `.python-version`.
Run them from the repository root:

```sh
python -m unittest discover -s tests -p 'test_*.py'
```

## License and security

This project is licensed under [GPL-3.0](https://github.com/Kosinkadink/dinkster-aimdo/blob/main/LICENSE).
The original author/copyright holder reserves the right to offer the software
under alternative licenses in the future. See the [security policy](https://github.com/Kosinkadink/dinkster-aimdo/blob/main/SECURITY.md)
for private vulnerability reporting.
