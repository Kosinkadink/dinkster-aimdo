# Dinkster AIMDO

AIMDO (AI Model Dynamic Offloader) lets a PyTorch application keep model
weights in GPU memory while there is room and reload evicted weights from
host memory when needed. The application must manage the weights through
AIMDO. Installing the package alone does not change how PyTorch loads a model.

**To install or update Dinkster, follow the [Dinkster guide](https://github.com/Kosinkadink/Dinkster).**
Use `release-manifest.json` attached to [your release](https://github.com/Kosinkadink/Dinkster/releases).
For example, [Dinkster 0.0.27](https://github.com/Kosinkadink/Dinkster/releases/tag/v0.0.27)
shipped `comfy-aimdo`, while [this main snapshot](https://github.com/Kosinkadink/Dinkster/blob/acd949ac4a1116f54cdc6668472c8c112e9da8c8/pyproject.toml)
pins `dinkster-aimdo`. The names identify different distributions even
when the version numbers match. Do not swap them in a managed installation.
The example below is for a separate PyTorch application.

## Check the released Python package

Use a fresh Python 3.12 environment on Linux or Windows 11+ with an NVIDIA
GPU and a CUDA 13.0-compatible driver. Install CUDA PyTorch before AIMDO:

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
python -m pip install numpy dinkster-aimdo==0.6.2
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
if not ready:
    raise RuntimeError("Check the native wheel and CUDA driver")

from dinkster_aimdo.model_vbar import ModelVBAR, vbar_fault, vbar_unpin
from dinkster_aimdo.torch import aimdo_to_tensor

device = torch.cuda.current_device()
torch.cuda.set_device(device)  # Make the CUDA context current before mapping.
model = ModelVBAR(64 * 1024**2, device=device)
weight = model.alloc(1024**2)
if vbar_fault(weight) is None:
    raise RuntimeError("Could not map the weight")
try:
    data = aimdo_to_tensor(weight, torch.device("cuda", device))
    data.fill_(1)
    print(data.device, data.sum().item())  # cuda:0 1048576 on the first GPU
finally:
    vbar_unpin(weight)
```

This example maps one MiB, sums the bytes on the GPU and releases the pin.
For a larger workload, see the [layer example](https://github.com/Kosinkadink/dinkster-aimdo/blob/main/examples/example.py)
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

## Development and contributions

Dinkster manages memory and locking per CUDA device. Applications can trim
the memory pool and register writeback for weights modified on the GPU before
eviction. The default Dinkster engine queue runs one workflow at a time;
using multiple GPUs does not require increasing that limit.

Report bugs and propose features in the [Dinkster issue tracker](https://github.com/Kosinkadink/Dinkster/issues).
Send allocator pull requests directly to this repository.

The allocator started from [comfy-aimdo](https://github.com/Comfy-Org/comfy-aimdo).
Rattus designed VBAR and wrote the allocator and PyTorch integration.
Other contributors include asagi4, Alexis Rolland, 0xDELUXA and Tijana Vukovic.

## License and security

This project is licensed under [GPL-3.0](https://github.com/Kosinkadink/dinkster-aimdo/blob/main/LICENSE).
The original author/copyright holder reserves the right to offer the software
under alternative licenses in the future. See the [security policy](https://github.com/Kosinkadink/dinkster-aimdo/blob/main/SECURITY.md)
for private vulnerability reporting.
