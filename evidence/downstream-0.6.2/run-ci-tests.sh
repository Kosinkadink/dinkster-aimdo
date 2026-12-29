#!/bin/bash
# The two pytest steps of dinkster-inference CI (.github/workflows/ci.yml at 00daf94d), run from
# the checkout as CI does, with the wheel and the dinkster-aimdo 0.6.2 candidate installed.
LANE=$LANE
D=$LANE/aimdo-stub/down
cd $LANE/aimdo-stub/inference-00da
run() { n=$1; shift; timeout 1700 bwrap --ro-bind / / --dev /dev --tmpfs /tmp --unshare-net --die-with-parent \
  env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= $D/venv313/bin/python -m pytest -q -p no:cacheprovider -o console_output_style=classic -rfE "$@" > $D/logs/tests-$n.log 2>&1; echo "$n exit=$?" >> $D/logs/tests-exit.txt; }
run conditioning tests-unit/sampler_batch_inputs_test.py tests-unit/regional_conditioning_test.py tests-unit/sequence_split_test.py tests-unit/qwen_placement_test.py
run retained tests-unit/comfy_test tests-unit/comfy_quant tests-unit/workflow_comparison_test.py tests-unit/release_test.py tests-unit/dependencies_test.py tests-unit/library_files_test.py tests-unit/gguf_test.py tests-unit/qwen_image_generation_test.py tests-unit/minimax_reference_pruning_test.py tests-unit/checkpoint_metadata_test.py tests-unit/configuration_hooks_test.py tests-unit/hook_bypass_test.py tests-unit/controlnet_keyframes_test.py tests-unit/qwen_diffsynth_control_test.py tests-unit/zimage_conditioning_control_test.py tests-unit/strength_schedule_test.py tests-unit/hook_schedule_test.py tests-unit/memory_reservations_test.py tests-unit/multigpu_context_test.py tests-unit/graph_lifetime_test.py tests-unit/prefetch_ownership_test.py tests-unit/next_block_prefetch_test.py tests-unit/seedvr_cache_transfer_test.py tests-unit/bypass_loader_test.py tests-unit/block_placement_test.py tests-unit/block_placement_reservations_test.py tests-unit/step_noise_test.py tests-unit/strength_curve_test.py
