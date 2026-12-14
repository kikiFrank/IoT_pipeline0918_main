#!/bin/bash
set -eu
umask 077
cd /mnt/workspace/face-reid-1213/ai-box_stream_pipeline
export AIBOX_ROOT="$PWD"
if systemctl is-active --quiet aibox-pipeline; then echo "formal pipeline active"; exit 2; fi
source scripts/runtime_graphics_env.sh
source scripts/aibox_graphics_gate.sh
aibox_graphics_gate_for_start
ulimit -n 65536 2>/dev/null || true
export AIBOX_WEBRTC_SPLITTER=demux AIBOX_GFX_EINVAL_WARN=1 GST_DEBUG=0
exec python3 -B tests/face_reid/20261214_single_box/scripts/verify_local.py "$@"
