#!/bin/bash
# The steps of dinkster-inference .github/workflows/ci.yml at 9ea9792d, in order, in a fresh
# Python 3.12 venv. Each step's exit status is recorded; a failed step does not stop the rest.
D="$1"
cd "$D/checkout"
export RUNNER_TEMP="$D/tmp" PIP_CACHE_DIR="$D/pipcache" PIP_DISABLE_PIP_VERSION_CHECK=1 CUDA_VISIBLE_DEVICES=
step() { n="$1"; shift; echo "=== $n: start $(date -u +%H:%M:%S)" >> "$D/logs/steps.txt"; ( "$@" ) > "$D/logs/$n.log" 2>&1; rc=$?; echo "=== $n: exit $rc at $(date -u +%H:%M:%S)" >> "$D/logs/steps.txt"; }
python3.12 -m venv "$D/venv" && . "$D/venv/bin/activate"
python --version > "$D/logs/python.txt" 2>&1
step 01-classified-library-files python tools/check_library_files.py
step 02-dependency-declarations python tools/check_dependencies.py
upstream() { set -euo pipefail
  recorded=$(grep -oE '[0-9a-f]{40}' docs/ledger.md | head -n 1); echo "recorded $recorded"
  git init --quiet "$RUNNER_TEMP/upstream"
  git -C "$RUNNER_TEMP/upstream" fetch --quiet --depth 1 https://github.com/Comfy-Org/ComfyUI.git "$recorded"
  git -C "$RUNNER_TEMP/upstream" checkout --quiet FETCH_HEAD
  python tools/check_upstream_parity.py --differences --declared tools/fork_differences.txt --upstream "$RUNNER_TEMP/upstream"; }
step 03-upstream-parity upstream
build() { python -m pip install --upgrade build && python -m build --wheel; }
step 04-build-wheel build
install() { python -m pip install dist/*.whl && python -m pip install -r tests-unit/requirements.txt && python -m pip install ruff; }
step 05-install install
python -m pip freeze > "$D/logs/freeze.txt" 2>&1
imports() { cd "$RUNNER_TEMP" && python -c "import dinkster_inference.cli_args as c; c.args.cpu = True; import dinkster_inference.sd, dinkster_inference.samplers, dinkster_inference.model_management"; }
step 06-standalone-imports imports
step 07-ruff python -m ruff check dinkster_inference comfy node_helpers.py tools
step 08-hook-cache-and-padding python -m pytest -q tests-unit/model_patcher_hook_cache_test.py tests-unit/qwen_generation_padding_test.py
step 09-conditioning python -m pytest -q tests-unit/sampler_batch_inputs_test.py tests-unit/regional_conditioning_test.py tests-unit/sequence_split_test.py tests-unit/qwen_placement_test.py
step 10-retained python -m pytest -q tests-unit/comfy_test tests-unit/comfy_quant tests-unit/workflow_comparison_test.py tests-unit/release_test.py tests-unit/dependencies_test.py tests-unit/library_files_test.py tests-unit/gguf_test.py tests-unit/qwen_image_generation_test.py tests-unit/minimax_reference_pruning_test.py tests-unit/checkpoint_metadata_test.py tests-unit/configuration_hooks_test.py tests-unit/hook_bypass_test.py tests-unit/controlnet_keyframes_test.py tests-unit/qwen_diffsynth_control_test.py tests-unit/zimage_conditioning_control_test.py tests-unit/strength_schedule_test.py tests-unit/hook_schedule_test.py tests-unit/memory_reservations_test.py tests-unit/multigpu_context_test.py tests-unit/graph_lifetime_test.py tests-unit/prefetch_ownership_test.py tests-unit/next_block_prefetch_test.py tests-unit/seedvr_cache_transfer_test.py tests-unit/bypass_loader_test.py tests-unit/block_placement_test.py tests-unit/block_placement_reservations_test.py tests-unit/step_noise_test.py tests-unit/strength_curve_test.py
echo "=== done $(date -u +%H:%M:%S)" >> "$D/logs/steps.txt"
