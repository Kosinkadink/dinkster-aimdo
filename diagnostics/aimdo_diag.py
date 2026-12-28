"""Reads the diagnostic ring of an aimdo build that has one (src/diag.h).

Call read() from Python after a library call returns, never from a callback the
library makes. It takes no lock in the library and changes nothing there.

    from comfy_aimdo import control
    import aimdo_diag
    ring = aimdo_diag.Ring(control.lib)
    ...
    for record in ring.read():
        print(aimdo_diag.describe(record))
"""
import ctypes

SITES = {
    0: "none",
    1: "fault_entry",
    2: "fault_alloc_check",
    3: "fault_backup_free",
    4: "malloc",
    5: "malloc_retry",
    6: "malloc_async",
    7: "malloc_async_retry",
    8: "vrambuf",
    9: "vrambuf_retry",
    10: "graph",
    11: "graph_retry",
    12: "free_memory",
    13: "set_watermark",
    14: "prioritize",
}
KINDS = {1: "watermark", 2: "fault_refused"}
POLL_METHODS = {0: "none", 1: "capacity", 2: "dxcore", 3: "wddm", 4: "nvml", 5: "cumemgetinfo", 6: "meminfo"}
# The sites whose request is the budget_deficit() the record carries.
DEFICIT_SITES = (1, 4, 6, 8, 10)


class Record(ctypes.Structure):
    _fields_ = [
        ("seq", ctypes.c_uint64),
        ("tick_ms", ctypes.c_uint64),
        ("kind", ctypes.c_uint32),
        ("site", ctypes.c_uint32),
        ("device", ctypes.c_int32),
        ("thread", ctypes.c_uint32),
        ("vbar", ctypes.c_uint64),
        ("requester", ctypes.c_uint64),
        ("watermark_before", ctypes.c_uint32),
        ("watermark_after", ctypes.c_uint32),
        ("pages_unmapped", ctypes.c_uint32),
        ("resident_after", ctypes.c_uint32),
        ("page_start", ctypes.c_uint32),
        ("page_end", ctypes.c_uint32),
        ("request", ctypes.c_int64),
        ("usage", ctypes.c_uint64),
        ("capacity", ctypes.c_uint64),
        ("headroom", ctypes.c_int64),
        ("extra_headroom", ctypes.c_uint64),
        ("deficit_seq", ctypes.c_uint64),
        ("deficit_size", ctypes.c_int64),
        ("deficit_simple", ctypes.c_int64),
        ("deficit_delta", ctypes.c_int64),
        ("deficit", ctypes.c_int64),
        ("deficit_polled", ctypes.c_uint32),
        ("poll_method", ctypes.c_uint32),
        ("poll_seq", ctypes.c_uint64),
        ("poll_tick_ms", ctypes.c_uint64),
        ("poll_deficit_sync", ctypes.c_int64),
        ("poll_usage", ctypes.c_uint64),
        ("poll_budget", ctypes.c_uint64),
        ("poll_budget_usage", ctypes.c_uint64),
        ("poll_free", ctypes.c_uint64),
    ]


class Ring:
    def __init__(self, lib, batch=4096):
        lib.aimdo_diag_record_size.restype = ctypes.c_uint32
        lib.aimdo_diag_head.restype = ctypes.c_uint64
        lib.aimdo_diag_read.argtypes = [ctypes.c_uint64, ctypes.POINTER(Record), ctypes.c_uint32]
        lib.aimdo_diag_read.restype = ctypes.c_uint32
        if lib.aimdo_diag_record_size() != ctypes.sizeof(Record):
            raise RuntimeError("this reader does not match the library's record")
        self._lib = lib
        self._buffer = (Record * batch)()
        self.seq = lib.aimdo_diag_head()  # start after what was written before
        self.lost = 0

    def read(self):
        """Every record since the last read, oldest first, as dicts. self.lost counts the
        records the ring dropped before they were read."""
        out = []
        while True:
            n = self._lib.aimdo_diag_read(self.seq, self._buffer, len(self._buffer))
            if not n:
                return out
            for i in range(n):
                record = {name: getattr(self._buffer[i], name) for name, _ in Record._fields_}
                self.lost += record["seq"] - self.seq - 1
                self.seq = record["seq"]
                record["kind"] = KINDS.get(record["kind"], record["kind"])
                record["site"] = SITES.get(record["site"], record["site"])
                record["poll_method"] = POLL_METHODS.get(record["poll_method"], record["poll_method"])
                out.append(record)


def describe(r):
    M = 1024 ** 2
    text = (f"#{r['seq']} {r['kind']} at {r['site']}: vbar {r['vbar']:#x} watermark "
            f"{r['watermark_before']} -> {r['watermark_after']}, unmapped {r['pages_unmapped']}, "
            f"resident {r['resident_after']}")
    if r["requester"]:
        text += f", fault pages {r['page_start']}..{r['page_end']} of {r['requester']:#x}"
    text += (f"; request {r['request'] // M} MiB, usage {r['usage'] // M} of {r['capacity'] // M} MiB; "
             f"deficit #{r['deficit_seq']} size {r['deficit_size'] // M} simple {r['deficit_simple'] // M} "
             f"delta {r['deficit_delta'] // M} = {r['deficit'] // M} MiB "
             f"({'polled' if r['deficit_polled'] else 'cached poll'}); poll #{r['poll_seq']} {r['poll_method']} "
             f"sync {r['poll_deficit_sync'] // M} budget {r['poll_budget'] // M} "
             f"budget usage {r['poll_budget_usage'] // M} free {r['poll_free'] // M} MiB")
    return text
