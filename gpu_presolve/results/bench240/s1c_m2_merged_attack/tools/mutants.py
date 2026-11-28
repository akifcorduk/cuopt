#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""mutants.py <what: tests|camp|both> <first seed> <seeds per profile> <parallel> <table> [name]...

The wrong engines of check/make_mutants.py of the merged tree (written before by
  python3 check/make_mutants.py <scratch>/mutants/src
into mutants/src/<name>/src). Each is built with the release flags of build_host_local.sh
(-Werror included): the sources that differ from the tree, and the sources that include an
internal header that differs, are compiled; every other object, the tests and the tools come
from my release build of the right engine. Tests whose own source includes a changed internal
header are compiled against the wrong header as well.
tests: gprs_tests. camp: gprs_fuzz without a profile option, with --singletons, --columns and
--probing; an engine sw_* runs the four kinds with --switches instead.
One line per engine in <table>.
"""

import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

S = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = os.path.join(S, "export", "merged", "gpu_presolve")
BASE = os.path.join(S, "build", "merged", "release")
DIR = os.path.join(S, "mutants", "src")
FLAGS = [
    "-std=c++17",
    "-O2",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-ffp-contract=off",
    "-I" + G + "/include",
]


def read(p):
    with open(p, "rb") as f:
        return f.read()


def one(name, what, first, count):
    mut = os.path.join(DIR, name, "src")
    out = os.path.join(S, "mutants", "build", name)
    os.makedirs(out, exist_ok=True)
    changed_headers = [
        h
        for h in os.listdir(os.path.join(G, "src"))
        if h.endswith(".hpp")
        and read(os.path.join(G, "src", h)) != read(os.path.join(mut, h))
    ]
    objs, changed = [], []
    for f in sorted(os.listdir(os.path.join(G, "src"))):
        if not f.endswith(".cpp"):
            continue
        text = read(os.path.join(mut, f))
        same = text == read(os.path.join(G, "src", f)) and not any(
            ('"%s"' % h).encode() in text for h in changed_headers
        )
        stem = f[:-4]
        if same:
            objs.append(os.path.join(BASE, "obj", "src_%s.o" % stem))
            continue
        obj = os.path.join(out, stem + ".o")
        r = subprocess.run(
            ["c++"] + FLAGS + ["-c", os.path.join(mut, f), "-o", obj],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            return "%-28s BUILD FAILED (%s): %s" % (
                name,
                f,
                r.stderr.strip().split("\n")[0][:160],
            )
        objs.append(obj)
        changed.append(f)
    if not changed:
        return "%-28s NO SOURCE DIFFERS" % name
    line = "%-28s files %s" % (name, ",".join(changed + changed_headers))
    if what in ("tests", "both"):
        tobjs = []
        for f in sorted(os.listdir(os.path.join(G, "tests"))):
            if not f.endswith(".cpp"):
                continue
            text = read(os.path.join(G, "tests", f))
            hit = [
                h
                for h in changed_headers
                if ('"../src/%s"' % h).encode() in text
            ]
            if hit:
                # The test includes ../src/<header>: compile a copy next to the wrong sources.
                tdir = os.path.join(out, "tests")
                os.makedirs(tdir, exist_ok=True)
                obj = os.path.join(out, "tests_" + f[:-4] + ".o")
                r = subprocess.run(
                    ["c++"]
                    + FLAGS
                    + [
                        "-I" + os.path.join(G, "tests"),
                        "-include",
                        os.path.join(mut, hit[0]),
                        "-c",
                        os.path.join(G, "tests", f),
                        "-o",
                        obj,
                    ],
                    capture_output=True,
                    text=True,
                )
                if r.returncode != 0:
                    obj = os.path.join(BASE, "obj", "tests_%s.o" % f[:-4])
                tobjs.append(obj)
            else:
                tobjs.append(os.path.join(BASE, "obj", "tests_%s.o" % f[:-4]))
        exe = os.path.join(out, "gprs_tests")
        r = subprocess.run(
            ["c++"] + FLAGS + tobjs + objs + ["-o", exe],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            return line + " | tests LINK FAILED"
        r = subprocess.run(
            [exe], capture_output=True, text=True, errors="replace"
        )
        open(os.path.join(out, "tests.txt"), "w").write(r.stdout + r.stderr)
        fails = re.findall(r"^FAIL (\S+)", r.stdout, re.M)
        last = (r.stdout.strip().split("\n") or [""])[-1][:50]
        line += " | tests: exit %d, failed %d, last line: %s [%s]" % (
            r.returncode,
            len(fails),
            last,
            " ".join(fails[:4]),
        )
    if what in ("camp", "both"):
        exe = os.path.join(out, "gprs_fuzz")
        r = subprocess.run(
            ["c++"]
            + FLAGS
            + objs
            + [
                os.path.join(BASE, "obj", "tools_gprs_fuzz.o"),
                os.path.join(BASE, "obj", "tests_oracle.o"),
                "-o",
                exe,
            ],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            return line + " | campaign LINK FAILED"
        tot = dict(
            runs=0,
            finished=0,
            crashed=0,
            models=0,
            oracle=0,
            structure=0,
            second=0,
            sides=0,
            accepted=0,
        )
        sw = ["--switches"] if name.startswith("sw_") else []
        for k, kind in enumerate(
            [[], ["--singletons"], ["--columns"], ["--probing"]]
        ):
            r = subprocess.run(
                [exe, str(first + k * 2 * count), str(count)] + kind + sw,
                capture_output=True,
                text=True,
                errors="replace",
            )
            open(os.path.join(out, "camp_%d.txt" % k), "w").write(
                r.stdout + r.stderr
            )
            tot["runs"] += 1
            tot["crashed"] += r.returncode not in (0, 1)
            for ln in r.stdout.split("\n"):
                w = ln.split()
                if ln.startswith("models "):
                    tot["models"] += int(w[1])
                    tot["oracle"] += int(w[7])
                elif ln.startswith("structure "):
                    tot["finished"] += 1
                    tot["structure"] += int(w[4])
                elif ln.startswith("crush "):
                    tot["second"] += int(w[14])
                elif ln.startswith("sides "):
                    tot["sides"] += int(w[6])
                elif ln.startswith("accepted "):
                    tot["accepted"] += int(w[4]) + int(w[8])
        line += " | campaign: " + " ".join("%s %d" % kv for kv in tot.items())
    return line


def main():
    what, first, count, par, table = (
        sys.argv[1],
        int(sys.argv[2]),
        int(sys.argv[3]),
        int(sys.argv[4]),
        sys.argv[5],
    )
    names = sys.argv[6:] or sorted(
        n
        for n in os.listdir(DIR)
        if os.path.isdir(os.path.join(DIR, n, "src"))
    )
    with ThreadPoolExecutor(max_workers=par) as pool, open(table, "a") as f:
        for line in pool.map(lambda n: one(n, what, first, count), names):
            f.write(line + "\n")
            f.flush()
    print("done", len(names))


main()
