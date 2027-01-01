#!/bin/bash
# usage: setup_node.sh [assert|release]      (inside the container, from this folder)
# Builds libcuopt, cuopt_cli, solve_MIP and the tests of this worktree on the node's local
# disk, /tmp/gmp/<kind>: the scratch has no room for a build tree. Writes
# /tmp/gmp/setup_<kind>.log and ends it with "build rc=<code>".
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
wt=$(cd "$here/.." && pwd)
kind=${1:-assert}
flag=""
[ "$kind" = assert ] && flag="-a"
mkdir -p /tmp/gmp
ls /home/scratch.acoerduek_sw/cuopt_dev/datasets/mip/miplib2017/*.mps > /tmp/gmp/models240.txt
(
  cd "$wt" && LIBCUOPT_BUILD_DIR=/tmp/gmp/$kind ./compile.sh $flag
  echo "build rc=$?"
) > /tmp/gmp/setup_$kind.log 2>&1
tail -n 3 /tmp/gmp/setup_$kind.log
