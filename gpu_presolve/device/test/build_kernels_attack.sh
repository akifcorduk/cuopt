#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Builds the review driver kernels_attack.cpp against a finished build directory of the device
# project, with the compile line and the link line that this directory has for fold_test: the
# same options, the same libraries, and no edit of CMakeLists.txt.
#
#   build_kernels_attack.sh <device build dir> <kernels_attack.cpp> <executable>
#
# The source may be a copy outside the source tree: the directory of fold_test.cpp is added as
# an include directory, so that "../src/kernels.hpp" is the header of the built tree.

set -euo pipefail
BUILD=$(cd "$1" && pwd)
SOURCE=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
OUT=$3
mkdir -p "$(dirname "$OUT")"
OUT=$(cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")

cd "$BUILD"
COMPILE=$(
  python3 - "$BUILD/compile_commands.json" "$SOURCE" "$OUT.o" << 'EOF'
import json
import os
import sys

entries = [e for e in json.load(open(sys.argv[1])) if e["file"].endswith("/test/fold_test.cpp")]
assert len(entries) == 1, "one compile line of fold_test.cpp expected"
command = entries[0].get("command") or " ".join(entries[0]["arguments"])
source = entries[0]["file"]
assert command.count(" -c " + source) == 1 and command.count(" -o ") == 1
head, tail = command.split(" -o ", 1)
obj = tail.split(" ", 1)[0]
command = command.replace(" -o " + obj, " -o " + sys.argv[3])
command = command.replace(" -c " + source, " -I" + os.path.dirname(source) + " -c " + sys.argv[2])
print(command)
EOF
)
LINK=$(ninja -t commands fold_test | tail -1)
case "$LINK" in
  *"CMakeFiles/fold_test.dir/test/fold_test.cpp.o -o fold_test "*) ;;
  *)
    echo "build_kernels_attack.sh: unexpected link line of fold_test: $LINK" >&2
    exit 1
    ;;
esac
LINK=${LINK/CMakeFiles\/fold_test.dir\/test\/fold_test.cpp.o -o fold_test /$OUT.o -o $OUT }
echo "compile: $COMPILE"
echo "link: $LINK"
bash -c "$COMPILE"
bash -c "$LINK"
sha256sum "$OUT"
