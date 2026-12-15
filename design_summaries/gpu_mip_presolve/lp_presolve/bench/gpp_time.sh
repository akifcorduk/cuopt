#!/bin/bash
# usage: gpp_time.sh <tag> <list with "name path" lines>
# GPU-Preprocessor alone, with its own settings (no eager module loading): reduced size and its
# timers per model, into results/<tag>/gpp/<name>.log. Run when nothing else uses the GPU.
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
tag=$1; list=$2
gp=${GPP_BIN:-/tmp/lpp/hpr/GPU-Preprocessor/build/bin}
out=$here/results/$tag/gpp
mkdir -p "$out"
export LD_LIBRARY_PATH=/opt/conda/envs/cuopt_dev/lib:$LD_LIBRARY_PATH
unset CUDA_MODULE_LOADING
while read -r name path; do
  log=$out/$name.log
  if grep -q "^exit " "$log" 2> /dev/null; then continue; fi
  "$gp/gpu_preprocessor_mps" "$path" $GPP_ARGS > "$log.tmp" 2>&1
  echo "exit $?" >> "$log.tmp"
  mv "$log.tmp" "$log"
done < "$list"
echo finished > "$here/results/$tag/done_gpp"
