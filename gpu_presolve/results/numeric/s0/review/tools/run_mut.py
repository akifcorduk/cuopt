# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wrong engines of check/make_mutants.py against the tests of a tree, reusing a release build.

run_mut.py <tree (gpu_presolve dir)> <release build dir (obj/ inside)> <work dir> <jobs> <name>...
Per wrong engine: the changed sources and every source that includes a changed header are
compiled (flags of build_host_local.sh, release), linked with the other objects of the build
into gprs_tests (and gprs_fuzz), and the tests are run. A wrong engine that changes a header
which a test or a check header includes is refused (none of the chosen ones does).
Prints: name | exit | totals | failing tests.
"""

import os
import re
import subprocess
import sys

tree, build, work, jobs = (
    sys.argv[1],
    sys.argv[2],
    sys.argv[3],
    int(sys.argv[4]),
)
names = sys.argv[5:]
sys.path.insert(0, os.path.join(tree, "check"))
import make_mutants as M  # noqa: E402

os.makedirs(work, exist_ok=True)
r = subprocess.run(
    [
        sys.executable,
        os.path.join(tree, "check", "make_mutants.py"),
        os.path.join(work, "src"),
    ]
    + names,
    capture_output=True,
    text=True,
)
if r.returncode != 0:
    print(r.stdout, r.stderr)
    sys.exit(1)
flags = [
    "-std=c++17",
    "-O2",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-ffp-contract=off",
    "-I" + os.path.join(tree, "include"),
]
src_dir = os.path.join(tree, "src")


def includes(path):
    return set(re.findall(r'#include "([^"]+)"', open(path).read()))


# which sources include which internal headers, transitively
headers = [f for f in os.listdir(src_dir) if f.endswith(".hpp")]
direct = {
    f: includes(os.path.join(src_dir, f))
    for f in os.listdir(src_dir)
    if f.endswith((".hpp", ".cpp"))
}


def reach(f, seen=None):
    seen = seen or set()
    for h in direct.get(f, ()):
        if h in direct and h not in seen:
            seen.add(h)
            reach(h, seen)
    return seen


outside = set()
for d in ("tests", "check", "tools"):
    for f in os.listdir(os.path.join(tree, d)):
        if f.endswith((".hpp", ".cpp")):
            for inc in includes(os.path.join(tree, d, f)):
                if "src/" in inc:
                    h = inc.split("src/")[-1]
                    outside.add(h)
                    outside |= reach(h)

for name in names:
    m = M.MUTANTS[name]
    if isinstance(m, tuple):
        m = [m]
    changed = set(x[0] for x in m)
    if changed & outside:
        print(
            "%s: changes %s, which a test or check includes: not run here"
            % (name, sorted(changed & outside))
        )
        continue
    todo = set(f for f in changed if f.endswith(".cpp"))
    for f in direct:
        if f.endswith(".cpp") and (reach(f) & changed):
            todo.add(f)
    out = os.path.join(work, "build", name)
    os.makedirs(out, exist_ok=True)
    procs = []
    bad = False
    for f in sorted(todo):
        cmd = (
            ["c++"]
            + flags
            + [
                "-c",
                os.path.join(work, "src", name, "src", f),
                "-o",
                os.path.join(out, "src_" + f[:-4] + ".o"),
            ]
        )
        procs.append(
            subprocess.Popen(
                cmd, stderr=open(os.path.join(out, "compile.log"), "a")
            )
        )
        if len(procs) >= jobs:
            bad |= any(p.wait() != 0 for p in procs)
            procs = []
    bad |= any(p.wait() != 0 for p in procs)
    if bad:
        print("%s: does not compile (%s/compile.log)" % (name, out))
        continue
    objs = []
    for f in sorted(os.listdir(os.path.join(build, "obj"))):
        if f.startswith("src_"):
            objs.append(
                os.path.join(out, f)
                if f[4:-2] + ".cpp" in todo
                else os.path.join(build, "obj", f)
            )
    tests = [
        os.path.join(build, "obj", f)
        for f in sorted(os.listdir(os.path.join(build, "obj")))
        if f.startswith("tests_")
    ]
    if (
        subprocess.run(
            ["c++"]
            + flags
            + tests
            + objs
            + ["-o", os.path.join(out, "gprs_tests")]
        ).returncode
        != 0
    ):
        print("%s: does not link" % name)
        continue
    subprocess.run(
        ["c++"]
        + flags
        + [
            os.path.join(build, "obj", "tools_gprs_fuzz.o"),
            os.path.join(build, "obj", "tests_oracle.o"),
        ]
        + objs
        + ["-o", os.path.join(out, "gprs_fuzz")]
    )
    t = subprocess.run(
        [os.path.join(out, "gprs_tests")], capture_output=True, text=True
    )
    open(os.path.join(out, "tests.txt"), "w").write(t.stdout)
    open(os.path.join(out, "tests.err"), "w").write(t.stderr)
    lines = t.stdout.splitlines()
    failing = [ln[5:] for ln in lines if ln.startswith("FAIL ")]
    pending = [ln.split()[1] for ln in lines if ln.startswith("pending ")]
    total = lines[-1] if lines else "no output"
    print(
        "%s: exit %d | %s | recompiled %s | FAIL: %s"
        % (
            name,
            t.returncode,
            total,
            " ".join(sorted(todo)),
            " ".join(failing),
        )
    )
    sys.stdout.flush()
