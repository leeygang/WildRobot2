#!/usr/bin/env bash
# Warm-start the recovery run from the reviewed, deployed v0.43.0 weights.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

parent=results/wr2_walking/wr2_pitch10_phase_20261228_232257_seed3/checkpoints/000186683392
if [[ ! -f "$parent/ppo_network_config.json" || ! -f "$parent/manifest.ocdbt" ]]; then
    echo "Missing +186,683,392 Brax checkpoint at $parent. Extract the complete wr2-recovery-linux.tar.gz." >&2
    exit 1
fi
exec uv run --locked --python "${UV_PYTHON:-3.10}" --extra training \
    python -u -m wr2.locomotion.train \
    --config wr2/locomotion/configs/ppo_walking_recovery.yaml \
    --restore-checkpoint "$parent" "$@"
