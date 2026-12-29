# dinkster-inference 00daf94d on the wheels named 0.6.2

CPU evidence for Kosinkadink/comfy-vibe-station#2374. Nothing here is part of the library.

Subject: Kosinkadink/dinkster-inference 00daf94dc827bb3fef2258724a6534eafbf2e744, which pins
`dinkster-aimdo==0.6.2`, with the five candidate wheels of run 52492696747. Hashes of the built
inference wheel and of the candidates are in `wheels.sha256`.

- `logs/inference-wheel-metadata.txt`: what the built wheel declares.
- `logs/resolution-linux-x86_64.txt`: every distribution pip resolves for that wheel on Linux
  x86_64 with the candidates offered beside the index; a dry run, nothing installed.
- `import_check.py`, `logs/import-native.log`, `logs/import-universal.log`: the import form of
  dinkster-inference CI, run outside the checkout, with the wheel installed and its pin
  satisfied from the candidates: once the native Linux wheel, once only the pure-Python one.
- `run-ci-tests.sh`, `logs/tests-summary.txt`: the two pytest steps of dinkster-inference CI.

The install was by pip into a fresh Python 3.13.14 venv; torch 2.15.0+cu132 and the other
requirements were already on its path, so pip took only dinkster-inference and dinkster-aimdo.
Runs were in a sandbox with no NVIDIA device nodes and `CUDA_VISIBLE_DEVICES` empty. The
sandbox also had no network, which four tests that build a distribution need; that file was
run again with network.
