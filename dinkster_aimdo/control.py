import os
import ctypes
import typing
import platform
from pathlib import Path
import logging
import importlib.util
import sys

lib = None
devctxs = []
_LOG_CALLBACK = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p)

# The driver's result for an allocation it had no memory for.
CUDA_ERROR_OUT_OF_MEMORY = 2


class DeviceOutOfMemoryError(RuntimeError):
    """The driver had no device memory left for the library.

    Raised only when the driver itself reported exhaustion, after the library gave up the
    pages it could. Every other failure stays the RuntimeError it was. Raise it with
    device_out_of_memory(), which makes it a torch.OutOfMemoryError as well.
    """


_torch_out_of_memory_error = None


def device_out_of_memory(message):
    """Returns the DeviceOutOfMemoryError to raise.

    Where PyTorch is loaded it is also a torch.OutOfMemoryError, so whatever handles
    PyTorch's own exhaustion handles the library's alike.
    """
    global _torch_out_of_memory_error
    if _torch_out_of_memory_error is None:
        base = getattr(sys.modules.get("torch"), "OutOfMemoryError", None)
        if base is None:
            return DeviceOutOfMemoryError(message)
        _torch_out_of_memory_error = type("DeviceOutOfMemoryError", (DeviceOutOfMemoryError, base), {})
    return _torch_out_of_memory_error(message)


def detect_vendor():
    version = ""
    hip = None
    cuda = None
    try:
        torch_spec = importlib.util.find_spec("torch")
        for folder in torch_spec.submodule_search_locations:
            ver_file = Path(folder) / "version.py"
            if ver_file.is_file():
                spec = importlib.util.spec_from_file_location("torch_version_import", ver_file)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                version = module.__version__
                hip = getattr(module, "hip", None)
                cuda = getattr(module, "cuda", None)
    except Exception as e:
        logging.warning("Failed to detect Torch version")
        pass

    # torch.version.hip/cuda are authoritative. The local version segment is only
    # a fallback: ROCm nightlies do not always carry a +rocm suffix.
    if hip:
        return "rocm"
    if cuda:
        return "cuda"

    if '+cu' in version:
        return "cuda"
    if '+rocm' in version:
        return "rocm"
    return None


def init(implementation: str | None = None, simple_vram_headroom: int | None = None, nvml_pressure: bool = False):
    global lib

    if lib is not None:
        if simple_vram_headroom is not None:
            lib.set_simple_vram_headroom(int(simple_vram_headroom))
        lib.set_nvml_pressure(bool(nvml_pressure))
        return True

    if implementation is None:
        implementation = detect_vendor()

    if implementation is None:
        logging.warning("Could not autodetect AIMDO implementation, assuming Nvidia")
        implementation = "cuda"

    impl = {
        "cuda": "aimdo",
        "rocm": "aimdo_rocm",
    }[implementation]

    try:
        base_path = Path(__file__).parent.resolve()
        system = platform.system()
        if system == "Windows":
            ext = "dll"
            mode = 0
        elif system == "Linux":
            ext = "so"
            mode = 258
        else:
            logging.info(f"dinkster-aimdo unsupported operating system: {system}")
            logging.info(f"NOTE: dinkster-aimdo currently only supports Windows and Linux")
            return False
        lib = ctypes.CDLL(str(base_path / f"{impl}.{ext}"), mode=mode)
    except Exception as e:
        logging.info(f"dinkster-aimdo failed to load: {e}")
        logging.info(f"NOTE: dinkster-aimdo currently only supports Nvidia and AMD GPUs")
        return False

    # The library writes its log lines to stderr itself. No Python callback is
    # registered: a line can be logged inside PyTorch's allocator, under its lock,
    # where entering Python can wait forever (see set_log_callback in src/debug.c).
    lib.set_log_callback.argtypes = [_LOG_CALLBACK]
    lib.set_log_callback.restype = None

    lib.get_total_vram_usage.argtypes = [ctypes.c_void_p]
    lib.get_total_vram_usage.restype = ctypes.c_uint64

    lib.aimdo_analyze.argtypes = [ctypes.c_void_p]

    lib.set_simple_vram_headroom.argtypes = [ctypes.c_int64]
    lib.set_simple_vram_headroom.restype = None

    lib.get_simple_vram_headroom.argtypes = []
    lib.get_simple_vram_headroom.restype = ctypes.c_int64

    lib.set_nvml_pressure.argtypes = [ctypes.c_bool]
    lib.set_nvml_pressure.restype = None

    lib.init.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    lib.init.restype = ctypes.c_bool

    lib.get_devctx.argtypes = [ctypes.c_int]
    lib.get_devctx.restype = ctypes.c_void_p

    lib.malloc_graph_create.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool]
    lib.malloc_graph_create.restype = ctypes.c_void_p

    lib.malloc_graph_push.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.malloc_graph_push.restype = ctypes.c_bool

    lib.malloc_graph_pause.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_bool]
    lib.malloc_graph_pause.restype = ctypes.c_bool

    lib.malloc_graph_set_stream.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.malloc_graph_set_stream.restype = ctypes.c_bool

    lib.malloc_graph_pop.argtypes = [ctypes.c_void_p]
    lib.malloc_graph_pop.restype = ctypes.c_int

    lib.malloc_graph_abort.argtypes = [ctypes.c_void_p]
    lib.malloc_graph_abort.restype = ctypes.c_bool

    lib.malloc_graph_stat.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.malloc_graph_stat.restype = ctypes.c_uint64

    lib.malloc_graph_destroy.argtypes = [ctypes.c_void_p]
    lib.malloc_graph_destroy.restype = None

    # A library built without it still starts; trim_pool() then says "unsupported".
    if hasattr(lib, "aimdo_pool_trim"):
        lib.aimdo_pool_trim.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
        lib.aimdo_pool_trim.restype = ctypes.c_int
    if hasattr(lib, "aimdo_graph_pool_trim"):
        lib.aimdo_graph_pool_trim.argtypes = [ctypes.c_void_p]
        lib.aimdo_graph_pool_trim.restype = ctypes.c_int

    if simple_vram_headroom is not None:
        lib.set_simple_vram_headroom(int(simple_vram_headroom))
    lib.set_nvml_pressure(bool(nvml_pressure))

    return True

def init_devices(device_ids):
    global devctxs

    if lib is None:
        return False

    if devctxs:
        logging.warning("dinkster-aimdo devices are already initialized, call deinit() first")
        return False

    requested = []
    headrooms = []
    for device_id in device_ids:
        if isinstance(device_id, tuple):
            if len(device_id) != 2:
                raise ValueError("device tuple must be (device_id, extra_vram_headroom)")
            device_id, headroom = device_id
        else:
            headroom = 0

        headroom = int(headroom)
        if headroom < 0:
            raise ValueError("extra_vram_headroom must be non-negative")
        requested.append(int(device_id))
        headrooms.append(headroom)

    if not requested:
        return False

    if not lib.plat_init():
        return False

    device_array = (ctypes.c_int * len(requested))(*requested)
    headroom_array = (ctypes.c_uint64 * len(headrooms))(*headrooms)
    if lib.init(device_array, headroom_array, len(requested)):
        devctxs = [get_devctx(device_id) for device_id in requested]
        return True

    devctxs = []
    lib.plat_cleanup()
    return False

def init_device(device_id, extra_vram_headroom: int = 0):
    if extra_vram_headroom:
        device_id = (device_id, extra_vram_headroom)
    return init_devices([device_id])


def record(stream, assert_graph_breaks=False):
    from .malloc_graph import record as malloc_graph_record
    return malloc_graph_record(stream, assert_graph_breaks)

def get_devctx(device_id: int):
    devctx = lib.get_devctx(int(device_id))
    if devctx:
        return devctx
    raise RuntimeError(f"dinkster-aimdo device {device_id} is not initialized")

class PoolTrim(typing.NamedTuple):
    """What trim_pool() did. Memory came back only where `released` is positive."""

    released: int
    cached: int
    status: str


# aimdo_pool_trim() in src/control.c.
_POOL_TRIM_STATUS = ("trimmed", "not_needed", "nothing_cached", "capturing", "wrong_context", "inside_allocation", "unsupported", "failed",
                     "nothing_released")


def trim_pool(device_id: int, shortfall: int) -> PoolTrim:
    """Give cached PyTorch memory of one device back to the driver.

    For a caller that is `shortfall` bytes short of driver memory on `device_id`, as
    torch.cuda.mem_get_info reports it. PyTorch's cudaMallocAsync backend keeps freed
    memory in the device's default memory pool for its own reuse, where neither a VBAR
    nor a VRAM buffer can use it. The pool is asked once, to keep what is in use and of
    the rest all but the shortfall. It gives back whole blocks, so it can give back
    less than the shortfall; the rest of what it keeps is never trimmed to make up.

    Only this device is touched, and nothing of PyTorch is called. The device is waited
    for first, as torch.cuda.synchronize(device_id) does, with no lock of the library
    held. `released` is by how much the pool's reservation fell and `cached` what it
    still keeps for reuse, in bytes, both read from the pool. `status` is:

    trimmed            memory was given back
    not_needed         the shortfall is not positive
    nothing_cached     the pool keeps nothing that it could give back
    nothing_released   the pool gave nothing back: what it keeps is in blocks larger
                       than the shortfall
    capturing          an allocation graph is active on the device, on some thread;
                       nothing is trimmed while a CUDA graph may be captured
    wrong_context      the calling thread's current CUDA context is not this device's
    inside_allocation  called from inside a CUDA allocation or a page-out callback
    unsupported        the driver has no memory pools, the backend is not CUDA, or the
                       native library was built without the call
    failed             the driver refused a call; `released` is what was measured

    RuntimeError is raised where the library, or this device in it, was not started.

    The caller sees to what the library cannot: that the thread's current context is the
    device's, and that no thread captures a CUDA graph on the device outside an
    allocation graph of this library. A device that another job is running on gives up
    working memory that job will ask for again.
    """
    shortfall = int(shortfall)
    if lib is None:
        raise RuntimeError("dinkster-aimdo is not initialized")
    devctx = get_devctx(device_id)
    if shortfall <= 0:
        return PoolTrim(0, 0, "not_needed")
    if not hasattr(lib, "aimdo_pool_trim"):
        return PoolTrim(0, 0, "unsupported")
    released, cached = ctypes.c_uint64(0), ctypes.c_uint64(0)
    status = lib.aimdo_pool_trim(devctx, shortfall, ctypes.byref(released), ctypes.byref(cached))
    return PoolTrim(released.value, cached.value, _POOL_TRIM_STATUS[status])


def trim_graph_pool(device_id: int) -> str:
    """Return unused CUDA graph backing without destroying executable graphs.

    The caller exclusively controls submissions on this device and excludes capture
    and replay enqueue across the native context fence and trim. A current job alone
    does not establish this. The current CUDA context must be the named device's.
    No PyTorch call or allocator lock is held during the fence.

    Returns a trim_pool status. `trimmed` means the call succeeded, possibly returning
    zero bytes. Reread physical driver free before admission. `failed` leaves completion
    or context health uncertain; preserve owners and quarantine rather than retrying.
    Unsupported backends and older native libraries return `unsupported`.
    """
    if lib is None:
        raise RuntimeError("dinkster-aimdo is not initialized")
    devctx = get_devctx(device_id)
    if not hasattr(lib, "aimdo_graph_pool_trim"):
        return "unsupported"
    return _POOL_TRIM_STATUS[lib.aimdo_graph_pool_trim(devctx)]


def set_simple_vram_headroom(headroom: int):
    """Set the VRAM the simple budget keeps free, in bytes.

    One process wide value, compared against each device's own capacity. It
    is separate from the per device extra_vram_headroom given to
    init_devices(). Only the simple budget term reads it; the measured poll
    term keeps its own compile time floor of 256 MB (VRAM_HEADROOM) and the
    budget takes the larger of the two, so raising this above 256 MB is
    honoured but lowering it below 256 MB changes nothing. Raising it takes
    effect at the next VBAR fault or hooked device allocation and is honoured
    by evicting VBAR pages only; torch allocations are counted against it
    but never refused. Lowering it does not refill anything by itself: pages
    come back when a VBAR is next prioritized, which ComfyUI does when it
    loads a model.
    """
    headroom = int(headroom)
    if headroom < 0 or headroom > (1 << 60):
        raise ValueError("simple_vram_headroom must be between 0 and 2**60 bytes")
    if lib is None:
        raise RuntimeError("dinkster-aimdo is not initialized")
    lib.set_simple_vram_headroom(headroom)

def get_simple_vram_headroom():
    if lib is None:
        raise RuntimeError("dinkster-aimdo is not initialized")
    return int(lib.get_simple_vram_headroom())

def deinit():
    global lib, devctxs
    if lib is not None:
        lib.cleanup()
        devctxs = []
        lib.plat_cleanup()
        lib.set_log_callback(ctypes.cast(None, _LOG_CALLBACK))
    lib = None


def set_log_none(): lib.set_log_level_none()
def set_log_critical(): lib.set_log_level_critical()
def set_log_error(): lib.set_log_level_error()
def set_log_warning(): lib.set_log_level_warning()
def set_log_info(): lib.set_log_level_info()
def set_log_debug(): lib.set_log_level_debug()
def set_log_verbose(): lib.set_log_level_verbose()
def set_log_vverbose(): lib.set_log_level_vverbose()

def analyze():
    if lib is None:
        return
    for devctx in devctxs:
        lib.aimdo_analyze(devctx)

def get_total_vram_usage():
    if lib is None:
        return 0
    return sum(lib.get_total_vram_usage(devctx) for devctx in devctxs)
