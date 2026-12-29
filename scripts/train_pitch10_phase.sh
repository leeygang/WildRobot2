#!/usr/bin/env bash
# Continue the verified +200M walk/stop checkpoint with a neutral phase at rest.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

parent=results/wr2_walking/wr2_pitch10_stop_from160m_20261228_131150_seed3/checkpoints/000200017920
if [[ ! -f "$parent/ppo_network_config.json" || ! -f "$parent/manifest.ocdbt" ]]; then
    echo "Missing Brax checkpoint at $parent. Extract the complete wr2-phase-linux.tar.gz package." >&2
    exit 1
fi

exec uv run --locked --python "${UV_PYTHON:-3.10}" --extra training \
    python -u -m wr2.locomotion.train \
    --config wr2/locomotion/configs/ppo_walking_pitch10_phase.yaml \
    --restore-checkpoint "$parent" "$@"
