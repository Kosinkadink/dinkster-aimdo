# The pure-Python wheel as a CPU-only option

CPU evidence for Kosinkadink/comfy-vibe-station#2374. Nothing here is part of the library.

Subject: `dinkster_aimdo-0.6.2.post2-py3-none-any.whl`, the stub wheel the build job uploads as
artifact `wheels-none` (run 52334079031 from 2d6e23a1), beside the four native wheels of the same
run. Hashes are in `wheels.sha256`.

- `imports.py`: imports dinkster-inference 17d37945 the way its CI does on CPU, lists the
  `dinkster_aimdo` modules that loads, and calls `control.init` and what follows it.
- `bootstrap_probe.py`: runs the worker bootstrap of Dinkster 23c6b844
  (`dinkster_workers/aimdo_bootstrap.py`, copied unchanged) before torch is imported.
- `run-tests.sh`: the CPU tests of dinkster-inference 17d37945 that name `dinkster_aimdo`, once
  with the stub installed and once with the native Linux wheel.
- `select.sh`: which file pip picks per target from one directory, offline.

Every run was inside a sandbox with no NVIDIA device nodes and `CUDA_VISIBLE_DEVICES` empty.
The environments were two fresh venvs on Python 3.13.14, each with one wheel installed by pip
and torch 2.15.0+cu132 and the other requirements on the path; the stub environment holds no
native AIMDO library. No macOS, Windows or aarch64 machine was used.

Results are in `logs/`.

## Candidate wheels named 0.6.2

`candidate-0.6.2-wheels.sha256` lists the five wheels of run 52492696747
(`dev/release-candidate-0.6.2-2374` fa4df148). `logs/selection-0.6.2.txt` is `select.sh` run on
those five, with the version in it changed to 0.6.2.
