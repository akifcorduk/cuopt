# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The flags check on compile databases that are wrong on purpose.

usage: flags_tamper.py <device build dir> <flags_check.py>

Each case edits a copy of the compile_commands.json of a finished build of
the device project and runs flags_check.py on it: a line that lost an option
or got one that changes arithmetic must be refused, the unchanged database
and a harmless option must be accepted. Returns 0 when every verdict is the
expected one. Written by the review of T12 of M2 of the GPU plan; it found
three lines that the check accepted.
"""

import copy
import json
import os
import shlex
import subprocess
import sys
import tempfile

build, script = sys.argv[1], sys.argv[2]
base = json.load(open(os.path.join(build, "compile_commands.json")))
sources = os.path.join(build, "flags_check_sources.txt")


def edit(entries, name, remove=(), add=()):
    for e in entries:
        if e["file"].endswith("/" + name):
            t = (
                shlex.split(e["command"])
                if "command" in e
                else list(e["arguments"])
            )
            t = [x for x in t if x not in remove]
            k = t.index("-c") if "-c" in t else len(t)
            t[k:k] = list(add)
            e.pop("command", None)
            e["arguments"] = t
            return
    raise SystemExit("no entry " + name)


cases = [
    ("unchanged", lambda es: None, 0),
    (
        "fold.cu without --fmad=false",
        lambda es: edit(es, "fold.cu", remove=["--fmad=false"]),
        1,
    ),
    (
        "singletons.cu without -Xcompiler=-ffp-contract=off",
        lambda es: edit(
            es, "singletons.cu", remove=["-Xcompiler=-ffp-contract=off"]
        ),
        1,
    ),
    (
        "fills.cu without -Xcompiler=-mfma",
        lambda es: edit(es, "fills.cu", remove=["-Xcompiler=-mfma"]),
        1,
    ),
    (
        "fold_test.cpp without -ffp-contract=off",
        lambda es: edit(es, "fold_test.cpp", remove=["-ffp-contract=off"]),
        1,
    ),
    (
        "fills_test.cpp without -mfma",
        lambda es: edit(es, "fills_test.cpp", remove=["-mfma"]),
        1,
    ),
    (
        "fills_test.cpp with -ffast-math",
        lambda es: edit(es, "fills_test.cpp", add=["-ffast-math"]),
        1,
    ),
    (
        "state_build_bench.cpp with -Ofast",
        lambda es: edit(es, "state_build_bench.cpp", add=["-Ofast"]),
        1,
    ),
    (
        "fold_test.cpp with -funsafe-math-optimizations",
        lambda es: edit(
            es, "fold_test.cpp", add=["-funsafe-math-optimizations"]
        ),
        1,
    ),
    (
        "fold_test.cpp with -ffp-contract=fast behind off",
        lambda es: edit(es, "fold_test.cpp", add=["-ffp-contract=fast"]),
        1,
    ),
    (
        "fold.cu with --use_fast_math",
        lambda es: edit(es, "fold.cu", add=["--use_fast_math"]),
        1,
    ),
    (
        "fold.cu with --fmad=true behind false",
        lambda es: edit(es, "fold.cu", add=["--fmad=true"]),
        1,
    ),
    (
        "fills.cu with -Xcompiler=-ffast-math",
        lambda es: edit(es, "fills.cu", add=["-Xcompiler=-ffast-math"]),
        1,
    ),
    (
        "fills.cu with -Xcompiler -ffast-math (two arguments)",
        lambda es: edit(es, "fills.cu", add=["-Xcompiler", "-ffast-math"]),
        1,
    ),
    (
        "fold.cu with -ffast-math forwarded",
        lambda es: edit(es, "fold.cu", add=["-ffast-math"]),
        1,
    ),
    (
        "fold.cu has no compile line",
        lambda es: es.remove(
            [e for e in es if e["file"].endswith("/fold.cu")][0]
        ),
        1,
    ),
    (
        "a source nobody listed",
        lambda es: es.append(dict(es[0], file="/tmp/stranger.cpp")),
        1,
    ),
    (
        "fold_test.cpp with -fno-signed-zeros",
        lambda es: edit(es, "fold_test.cpp", add=["-fno-signed-zeros"]),
        1,
    ),
    (
        "fold_test.cpp with a response file @hidden.rsp",
        lambda es: edit(es, "fold_test.cpp", add=["@hidden.rsp"]),
        1,
    ),
    (
        "fold.cu with --options-file hidden.txt",
        lambda es: edit(es, "fold.cu", add=["--options-file", "hidden.txt"]),
        1,
    ),
    (
        "fold_test.cpp with -mno-fma behind -mfma",
        lambda es: edit(es, "fold_test.cpp", add=["-mno-fma"]),
        1,
    ),
    (
        "fold_test.cpp with -ffp-contract=on",
        lambda es: edit(
            es,
            "fold_test.cpp",
            remove=["-ffp-contract=off"],
            add=["-ffp-contract=on"],
        ),
        1,
    ),
    (
        "fold_test.cpp with -fno-trapping-math (harmless)",
        lambda es: edit(es, "fold_test.cpp", add=["-fno-trapping-math"]),
        0,
    ),
]
wrong = 0
for name, change, expected in cases:
    es = copy.deepcopy(base)
    change(es)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(es, f)
    run = subprocess.run(
        [sys.executable, script, f.name, "--sources", sources],
        capture_output=True,
        text=True,
    )
    os.unlink(f.name)
    fails = [
        line for line in run.stdout.splitlines() if line.startswith("FAIL")
    ]
    verdict = (
        "as expected"
        if (run.returncode != 0) == (expected != 0)
        else "NOT AS EXPECTED"
    )
    wrong += verdict != "as expected"
    print(
        "%-62s exit %d %s %s"
        % (
            name,
            run.returncode,
            verdict,
            ("| " + fails[0].split("/")[-1][:70]) if fails else "",
        )
    )
print("flags_tamper: %d cases, %d not as expected" % (len(cases), wrong))
sys.exit(1 if wrong else 0)
