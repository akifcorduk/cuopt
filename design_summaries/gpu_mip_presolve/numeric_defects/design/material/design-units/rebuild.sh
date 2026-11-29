#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
"$here/build.sh" release | tail -1
bash "$here/../repro/tools/build_driver.sh" "$here/tree/gpu_presolve" "$here/build/release" "$here/build/rp_driver"
"$here/build_trace.sh" | tail -1
