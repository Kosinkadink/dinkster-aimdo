# dinkster-inference 9ea9792d through its CI steps, on the published dinkster-aimdo 0.6.2

CPU evidence for Kosinkadink/comfy-vibe-station#2374. Nothing here is part of the library.

`ci.sh` runs the steps of `.github/workflows/ci.yml` of Kosinkadink/dinkster-inference
9ea9792d4d2b52dc4b69874f0fec69de46330887 in order, in a fresh Python 3.12.3 venv, with every
requirement installed from the index. It ran on 270K-Plus2 in a sandbox with no NVIDIA device
nodes and `CUDA_VISIBLE_DEVICES` empty.

- `logs/steps.txt`: each step's exit status and time.
- `logs/results.txt`: the last line of each check and why tests were skipped.
- `logs/freeze.txt`: what was installed.
