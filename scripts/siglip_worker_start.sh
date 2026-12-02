#!/bin/bash
# systemd entry for aibox-siglip-worker.
#
# check-package.sh accepts only ExecStart commands under /opt/aibox, so this
# wrapper lives in the package and execs the worker in the foreground.
set -euo pipefail

R=/opt/aibox/pipeline

set -a
. "$R/scripts/runtime_graphics_env.sh"
set +a

export GST_PLUGIN_PATH="$R/runtime_plugins"
export GST_ML_MODULES_DIR="$R/plugins/ml_modules"
export GST_REGISTRY=/var/lib/aibox/embedding/gst_registry.bin

exec "$R/build_unified/aibox_siglip_worker" \
  --config "$R/config_snapshots/siglip_worker/worker.txt"
