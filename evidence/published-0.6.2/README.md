# The published 0.6.2

CPU evidence for Kosinkadink/comfy-vibe-station#2374. Nothing here is part of the library.

- `published.sha256`: the five files of `dinkster-aimdo` 0.6.2 as downloaded from PyPI, and
  the manifest of GitHub release v0.6.2.
- `logs/resolution-from-index.txt`: what pip resolves for the wheel of dinkster-inference
  00daf94dc827bb3fef2258724a6534eafbf2e744 from the index alone; a dry run.
- `logs/import-pypi.log`: that wheel installed with its pin taken from the index, imported
  outside the checkout (`../downstream-0.6.2/import_check.py`).
- `logs/tests-summary.txt`: CPU tests on that install.

The install was by pip into a fresh Python 3.13.14 venv with torch 2.15.0+cu132 and the other
requirements already on its path. Runs were in a sandbox with no NVIDIA device nodes.
