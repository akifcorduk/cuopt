#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""repin.py <tree (gpu_presolve dir of the hold export)> <release build dir> <work dir>

The tests that set the band of rounding (the pins of the default hold), with the pin turned to
the tolerance share: does each test change its outcome? A test whose pin is not what decides
it keeps its line.

Variants (each: the changed test file compiled, linked with the other test objects and the
library of the release build, gprs_tests run):
  none                      the tree as it is
  generated                 every "options.implied_band = (implied_band_t)0;" of
                            test_numeric_catalogue.cpp and test_numeric_critics.cpp is (..)1
  band                      with_rounding() of test_numeric_band.cpp returns the tolerance share
  singleton_all             every "implied_band = implied_band_t::rounding" of
                            test_columns_singleton.cpp is tolerance_share
  singleton_<k>             the k-th of them alone
Prints, per variant, the tests whose line differs from the run of the tree as it is, and per
test file the tests that set rounding with their outcome before and after.
"""

import os
import re
import subprocess
import sys

FLAGS = [
    "-std=c++17",
    "-O2",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-ffp-contract=off",
]


def blocks(text):
    """Return name -> (pending, body) of the tests of a source."""
    found = {}
    marks = [
        (m.start(), m.group(1), m.group(2))
        for m in re.finditer(r"^GPRS_(PENDING_)?TEST\(\s*(\w+)", text, re.M)
    ]
    for k, (at, pending, name) in enumerate(marks):
        end = marks[k + 1][0] if k + 1 < len(marks) else len(text)
        found[name] = (bool(pending), text[at:end])
    return found


def outcomes(path):
    lines = {}
    for line in open(path):
        w = line.split()
        if len(w) >= 2 and w[0] in ("pass", "FAIL", "pending"):
            lines[w[1]] = w[0]
    return lines


def build_run(tree, release, work, tag, changed):
    """changed: {test file name: new text}. Returns the outcome of every test."""
    d = os.path.join(work, tag)
    os.makedirs(d, exist_ok=True)
    objects = []
    for obj in sorted(os.listdir(os.path.join(release, "obj"))):
        if not obj.startswith("tests_"):
            continue
        src = obj[len("tests_") : -2] + ".cpp"
        if src in changed:
            # beside the tests of the tree, so that its relative includes hold
            path = os.path.join(tree, "tests", "zz_repin_%s_%s" % (tag, src))
            with open(path, "w") as f:
                f.write(changed[src])
            out = os.path.join(d, obj)
            code = subprocess.run(
                ["c++"]
                + FLAGS
                + ["-I" + os.path.join(tree, "include"), "-c", path, "-o", out]
            ).returncode
            os.remove(path)
            if code != 0:
                sys.exit("%s: %s does not compile" % (tag, src))
            objects.append(out)
        else:
            objects.append(os.path.join(release, "obj", obj))
    exe = os.path.join(d, "gprs_tests")
    code = subprocess.run(
        ["c++"]
        + FLAGS
        + objects
        + [os.path.join(release, "libgprs_host.a"), "-o", exe]
    ).returncode
    if code != 0:
        sys.exit("%s: does not link" % tag)
    with (
        open(os.path.join(d, "tests.txt"), "w") as f,
        open(os.path.join(d, "tests.err"), "w") as e,
    ):
        subprocess.run([exe], stdout=f, stderr=e)
    return outcomes(os.path.join(d, "tests.txt"))


def main():
    tree, release, work = sys.argv[1], sys.argv[2], sys.argv[3]

    def read(name):
        return open(os.path.join(tree, "tests", name)).read()

    base = build_run(tree, release, work, "none", {})
    print(
        "the tree as it is: %d tests, %d pass, %d FAIL, %d pending"
        % (
            len(base),
            sum(v == "pass" for v in base.values()),
            sum(v == "FAIL" for v in base.values()),
            sum(v == "pending" for v in base.values()),
        )
    )

    def report(tag, run, pinned):
        moved = sorted(n for n in base if run.get(n) != base[n])
        print(
            "== %s: %d tests change their line: %s"
            % (
                tag,
                len(moved),
                ", ".join(
                    "%s %s->%s" % (n, base[n], run.get(n)) for n in moved
                ),
            )
        )
        for name, pending in sorted(pinned.items()):
            print(
                "   %-70s %s | %s -> %s%s"
                % (
                    name,
                    "pending" if pending else "enabled",
                    base.get(name),
                    run.get(name),
                    ""
                    if run.get(name) != base.get(name)
                    else "   <-- THE PIN DECIDES NOTHING",
                )
            )

    # generated files
    gen = {}
    pinned = {}
    pat = re.compile(r"(options\.implied_band\s*=\s*\(implied_band_t\))0;")
    for name in ("test_numeric_catalogue.cpp", "test_numeric_critics.cpp"):
        text = read(name)
        for test, (pending, body) in blocks(text).items():
            if pat.search(body):
                pinned[test] = pending
        gen[name] = pat.sub(r"\g<1>1;", text)
    report(
        "generated (catalogue, critics): rounding -> tolerance share",
        build_run(tree, release, work, "generated", gen),
        pinned,
    )

    # No assignment of the band at all (the default options): the siblings that set the tolerance
    # share must keep their line.
    anyband = re.compile(
        r"^\s*options\.implied_band\s*=\s*\(implied_band_t\)[01];\n", re.M
    )
    share = {}
    for name in ("test_numeric_catalogue.cpp", "test_numeric_critics.cpp"):
        for test, (pending, body) in blocks(read(name)).items():
            if re.search(
                r"options\.implied_band\s*=\s*\(implied_band_t\)1;", body
            ):
                share[test] = pending
    run = build_run(
        tree,
        release,
        work,
        "nopin",
        {
            n: anyband.sub("", read(n))
            for n in ("test_numeric_catalogue.cpp", "test_numeric_critics.cpp")
        },
    )
    print(
        "== generated, no assignment of the band (the default options): the tests that set the "
        "tolerance share"
    )
    for name, pending in sorted(share.items()):
        print(
            "   %-78s %s | %s -> %s%s"
            % (
                name,
                "pending" if pending else "enabled",
                base.get(name),
                run.get(name),
                "" if run.get(name) == base.get(name) else "   <-- CHANGES",
            )
        )

    # The tests that set rounding with the three switches of M1 set back as well, and the same
    # with the tolerance share: a test that passes in both positions of the band is a test of
    # M1's switches under the band of rounding only when it fails here with the pin.
    back = (
        "\n  options.singleton_rounding = singleton_rounding_t::column;"
        "\n  options.column_crossing = column_crossing_t::column_tolerance;"
        "\n  options.rest_error = rest_error_t::with_own_term;"
    )
    for tag, value in (("m1back_pin", "0"), ("m1back_share", "1")):
        changed = {}
        for name in ("test_numeric_catalogue.cpp", "test_numeric_critics.cpp"):
            changed[name] = pat.sub(
                r"\g<1>%s;%s" % (value, back.replace("\\", "\\\\")), read(name)
            )
        report(
            "generated, the switches of M1 set back and the band at %s"
            % ("rounding" if value == "0" else "the tolerance share"),
            build_run(tree, release, work, tag, changed),
            pinned,
        )

    # test_numeric_band.cpp
    text = read("test_numeric_band.cpp")
    pinned = {
        t: p for t, (p, b) in blocks(text).items() if "with_rounding()" in b
    }
    old = "  options.implied_band = implied_band_t::rounding;"
    head = text.index("options_t with_rounding()")
    at = text.index(old, head)
    flipped = (
        text[:at]
        + "  options.implied_band = implied_band_t::tolerance_share;"
        + text[at + len(old) :]
    )
    report(
        "test_numeric_band.cpp: with_rounding() gives the tolerance share",
        build_run(
            tree, release, work, "band", {"test_numeric_band.cpp": flipped}
        ),
        pinned,
    )

    # test_columns_singleton.cpp
    text = read("test_columns_singleton.cpp")
    pat2 = re.compile(r"(implied_band\s*=\s*implied_band_t::)rounding;")
    sites = [m.start() for m in pat2.finditer(text)]
    tests = blocks(text)
    pinned = {t: p for t, (p, b) in tests.items() if pat2.search(b)}
    report(
        "test_columns_singleton.cpp: all %d sites" % len(sites),
        build_run(
            tree,
            release,
            work,
            "singleton_all",
            {
                "test_columns_singleton.cpp": pat2.sub(
                    r"\g<1>tolerance_share;", text
                )
            },
        ),
        pinned,
    )
    for k, at in enumerate(sites):
        m = pat2.match(text, at)
        one = text[:at] + m.group(1) + "tolerance_share;" + text[m.end() :]
        line = text.count("\n", 0, at) + 1
        owner = [
            t
            for t, (p, b) in tests.items()
            if text.find(b) <= at < text.find(b) + len(b)
        ]
        report(
            "test_columns_singleton.cpp: site %d (line %d, in %s)"
            % (k, line, owner),
            build_run(
                tree,
                release,
                work,
                "singleton_%d" % k,
                {"test_columns_singleton.cpp": one},
            ),
            {},
        )


main()
