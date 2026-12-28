# Watermark diagnostic build

This branch is comfy-aimdo v0.6.2 (8d6077b58333d651ea46cef4ab880a8adb7ac9ce) plus a
diagnostic ring. It is for attribution runs only and is not meant to be merged or released.

The library writes one record each time a VBAR's watermark changes, naming the call that
changed it and the numbers that call acted on, and one record each time `vbar_fault` returns 1,
naming which of its three returns refused. Writing a record takes no lock, allocates nothing,
logs nothing and calls no Python, so it is safe inside a hooked CUDA allocation. No decision
of the library reads the ring.

Read it from Python after a library call returns, never inside a callback the library makes:

    import aimdo_diag
    ring = aimdo_diag.Ring(comfy_aimdo.control.lib)
    records = ring.read()      # dicts, oldest first; ring.lost counts dropped records

`src/diag.h` documents every field and site. The ring holds 65536 records.

The Python package is unchanged: only the native library differs, and it adds three exports
(`aimdo_diag_record_size`, `aimdo_diag_head`, `aimdo_diag_read`).

`tests/diag-watermark-cuda.py` checks on a CUDA device that the records of each VBAR form one
unbroken chain that ends at `get_watermark()`, across every call that moves a watermark.
