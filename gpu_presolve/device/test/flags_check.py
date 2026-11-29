# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check of the compile options of every source of the device project.

usage: flags_check.py <compile_commands.json> [--sources <file>] [--machine <name>]
       flags_check.py --self-test

A source that includes an engine header must be compiled without contraction
of a product and a sum into a fused multiply-add, on every side:

  a CUDA source   --fmad=false for the device code and -ffp-contract=off for
                  its host code (-Xcompiler=-ffp-contract=off), and on x86-64
                  -mfma for its host code (-Xcompiler=-mfma)
  a C++ source    -ffp-contract=off, and on x86-64 -mfma

and no source may have an option that changes arithmetic (the fast-math
family, or contraction switched on again by a later option). A missing option
shows in no comparison of arrays and can change bits by link order, so this
check is the only guard. Options that a compile line takes from a file (@file
of the host compiler, --options-file of nvcc) are read from that file; a file
that cannot be read is a finding. On x86-64 the last of -mfma and -mno-fma
must be -mfma.

Every entry of compile_commands.json is checked. With --sources (one path per
line, written by CMakeLists.txt for the targets that got their options from
gprs_device_options) every listed source must have an entry and every entry
must be listed, so that neither a source nor a target can stay outside the
check. --machine is the processor the options are judged for (default: the
machine the script runs on).

Returns 0 when every source has its options, 1 when one has not, 2 on a usage
error. --self-test runs the rules on made-up compile lines and returns 0 when
each wrong line is refused and each right line is accepted.
"""

import argparse
import json
import os
import platform
import shlex
import sys
import tempfile

# What a compiler may be told that changes the value of a floating-point
# expression. The first four are the ones the M2 spec names; the others are
# the parts of -ffast-math that change values when given alone.
FORBIDDEN_HOST = {
    "-ffast-math",
    "-Ofast",
    "-funsafe-math-optimizations",
    "-fassociative-math",
    "-freciprocal-math",
    "-ffinite-math-only",
    "-fno-signed-zeros",
    "-fcx-limited-range",
    "-ffp-model=fast",
    "-ffp-model=aggressive",
}
FORBIDDEN_NVCC = {"--use_fast_math", "-use_fast_math"}
RESPONSE_OPTIONS = ("--options-file", "-optf")
CUDA_SUFFIXES = (".cu",)
CXX_SUFFIXES = (".cpp", ".cc", ".cxx")
X86_64 = ("x86_64", "amd64")


def tokens_of(entry):
    """Return the compile line of an entry as a list of arguments."""
    if "arguments" in entry:
        return list(entry["arguments"])
    return shlex.split(entry["command"])


def expanded(tokens, directory, found, depth=0):
    """Return the arguments with every options file replaced by its content.

    @file is the response file of the host compiler, --options-file (-optf)
    the one of nvcc. What such a file holds is checked like the line itself;
    a file that cannot be read is added to `found`.
    """
    out = []
    k = 0
    while k < len(tokens):
        token = tokens[k]
        names = None
        if token.startswith("@") and len(token) > 1:
            names = [token[1:]]
        elif token in RESPONSE_OPTIONS and k + 1 < len(tokens):
            names = tokens[k + 1].split(",")
            k += 1
        else:
            for option in RESPONSE_OPTIONS:
                if token.startswith(option + "="):
                    names = token[len(option) + 1 :].split(",")
        if names is None:
            out.append(token)
        for name in names or []:
            try:
                if depth >= 8:
                    raise OSError("nested too deep")
                with open(os.path.join(directory, name)) as f:
                    inner = shlex.split(f.read())
            except OSError:
                found.append(
                    "takes options from a file that cannot be read: %s" % name
                )
                continue
            out.extend(expanded(inner, directory, found, depth + 1))
        k += 1
    return out


def host_options(tokens, cuda):
    """Return the options that reach the host compiler, in their order.

    For a CUDA source these are the arguments of -Xcompiler (separated by
    commas) and, because CMake passes -forward-unknown-to-host-compiler,
    the options themselves.
    """
    if not cuda:
        return list(tokens)
    out = []
    k = 0
    while k < len(tokens):
        token = tokens[k]
        if token in ("-Xcompiler", "--compiler-options") and k + 1 < len(
            tokens
        ):
            out.extend(tokens[k + 1].split(","))
            k += 2
            continue
        for prefix in ("-Xcompiler=", "--compiler-options="):
            if token.startswith(prefix):
                out.extend(token[len(prefix) :].split(","))
                break
        else:
            out.append(token)
        k += 1
    return out


def fmad_values(tokens):
    """Return the values of every --fmad option of an nvcc line, in order."""
    values = []
    for k, token in enumerate(tokens):
        for name in ("--fmad", "-fmad"):
            if token == name and k + 1 < len(tokens):
                values.append(tokens[k + 1])
            elif token.startswith(name + "="):
                values.append(token[len(name) + 1 :])
    return values


def problems_of(source, tokens, machine, directory=""):
    """Return what is wrong with the compile line of one source."""
    cuda = source.endswith(CUDA_SUFFIXES)
    if not cuda and not source.endswith(CXX_SUFFIXES):
        return ["a source of a kind the check does not know"]
    found = []
    tokens = expanded(tokens, directory, found)
    host = expanded(host_options(tokens, cuda), directory, found)
    contract = [o for o in host if o.startswith("-ffp-contract=")]
    side = "-Xcompiler=" if cuda else ""
    if not contract:
        found.append("lacks %s-ffp-contract=off" % side)
    elif any(o != "-ffp-contract=off" for o in contract):
        found.append("has %s" % ", ".join(sorted(set(contract))))
    if machine.lower() in X86_64:
        fma = [o for o in host if o in ("-mfma", "-mno-fma")]
        if "-mfma" not in fma:
            found.append("lacks %s-mfma" % side)
        elif fma[-1] != "-mfma":
            found.append("has %s-mno-fma behind -mfma" % side)
    if cuda:
        fmad = fmad_values(tokens)
        if not fmad:
            found.append("lacks --fmad=false")
        elif any(v != "false" for v in fmad):
            found.append("has --fmad=%s" % ",".join(fmad))
        for option in tokens:
            if option in FORBIDDEN_NVCC:
                found.append("has %s" % option)
    for option in host:
        if option in FORBIDDEN_HOST:
            found.append("has %s" % option)
    return found


def check(entries, listed, machine):
    """Return the lines of everything that is wrong, and the sources seen."""
    lines = []
    seen = set()
    for entry in entries:
        source = os.path.realpath(
            os.path.join(entry.get("directory", ""), entry["file"])
        )
        seen.add(source)
        for problem in problems_of(
            source, tokens_of(entry), machine, entry.get("directory", "")
        ):
            lines.append("%s: %s" % (source, problem))
        if listed is not None and source not in listed:
            lines.append(
                "%s: compiled by a target that did not get its options from"
                " gprs_device_options()" % source
            )
    if listed is not None:
        for source in sorted(listed - seen):
            lines.append("%s: no compile line" % source)
    if not entries:
        lines.append("no compile line at all")
    return lines, seen


def verdicts(cases):
    """Return the number of made-up compile lines with a wrong verdict."""
    wrong = 0
    for source, line, machine, good in cases:
        found = problems_of(source, line, machine)
        if (not found) != good:
            wrong += 1
            print(
                "FAIL %s on %s: %s, expected %s: %s"
                % (
                    source,
                    machine,
                    found or "accepted",
                    "accepted" if good else "refused",
                    " ".join(line),
                )
            )
    return wrong


def self_test():
    """Run the rules on made-up lines; return the number of wrong verdicts."""
    cuda = [
        "nvcc",
        "-forward-unknown-to-host-compiler",
        "-O3",
        "--fmad=false",
        "-Xcompiler=-ffp-contract=off",
        "-Xcompiler=-mfma",
        "-x",
        "cu",
        "-c",
        "a.cu",
    ]
    cxx = ["g++", "-O2", "-ffp-contract=off", "-mfma", "-c", "a.cpp"]

    def without(line, option):
        return [o for o in line if o != option]

    cases = [
        ("a.cu", cuda, "x86_64", True),
        ("a.cpp", cxx, "x86_64", True),
        ("a.cu", without(cuda, "-Xcompiler=-mfma"), "aarch64", True),
        ("a.cpp", without(cxx, "-mfma"), "arm64", True),
        (
            "a.cu",
            without(cuda, "--fmad=false") + ["--fmad", "false"],
            "x86_64",
            True,
        ),
        (
            "a.cu",
            without(
                without(cuda, "-Xcompiler=-mfma"),
                "-Xcompiler=-ffp-contract=off",
            )
            + ["-Xcompiler", "-ffp-contract=off,-mfma"],
            "x86_64",
            True,
        ),
        ("a.cu", without(cuda, "--fmad=false"), "x86_64", False),
        (
            "a.cu",
            without(cuda, "-Xcompiler=-ffp-contract=off"),
            "x86_64",
            False,
        ),
        ("a.cu", without(cuda, "-Xcompiler=-mfma"), "x86_64", False),
        ("a.cu", cuda + ["--fmad=true"], "x86_64", False),
        ("a.cu", cuda + ["--use_fast_math"], "x86_64", False),
        ("a.cu", cuda + ["-Xcompiler=-ffast-math"], "x86_64", False),
        ("a.cu", cuda + ["-Xcompiler", "-O2,-Ofast"], "x86_64", False),
        ("a.cu", cuda + ["-ffast-math"], "x86_64", False),
        ("a.cu", cuda + ["-Xcompiler=-ffp-contract=fast"], "x86_64", False),
        ("a.cpp", without(cxx, "-ffp-contract=off"), "x86_64", False),
        ("a.cpp", without(cxx, "-mfma"), "x86_64", False),
        ("a.cpp", cxx + ["-ffast-math"], "x86_64", False),
        ("a.cpp", cxx + ["-Ofast"], "x86_64", False),
        ("a.cpp", cxx + ["-funsafe-math-optimizations"], "x86_64", False),
        ("a.cpp", cxx + ["-ffp-contract=fast"], "x86_64", False),
        ("a.cpp", cxx + ["-fassociative-math"], "x86_64", False),
        ("a.f90", cxx, "x86_64", False),
        ("a.cpp", cxx + ["-mno-fma"], "x86_64", False),
        ("a.cpp", cxx + ["-mno-fma", "-mfma"], "x86_64", True),
        ("a.cu", cuda + ["-Xcompiler=-mno-fma"], "x86_64", False),
    ]
    # Options in a file: read like the line; a file that is not there is
    # refused.
    with tempfile.TemporaryDirectory() as directory:
        files = {
            "fast.rsp": "-O2 -ffast-math\n",
            "good.rsp": "-ffp-contract=off\n-mfma\n",
            "nvcc_fast.txt": "--use_fast_math\n",
            "nvcc_good.txt": "--fmad=false -Xcompiler=-ffp-contract=off\n",
            "nested.rsp": "@%s\n" % os.path.join(directory, "fast.rsp"),
        }
        for name, text in files.items():
            with open(os.path.join(directory, name), "w") as f:
                f.write(text)

        def at(name):
            return os.path.join(directory, name)

        bare_cxx = without(without(cxx, "-ffp-contract=off"), "-mfma")
        bare_cuda = without(
            without(cuda, "--fmad=false"), "-Xcompiler=-ffp-contract=off"
        )
        cases += [
            ("a.cpp", cxx + ["@" + at("fast.rsp")], "x86_64", False),
            ("a.cpp", cxx + ["@" + at("nested.rsp")], "x86_64", False),
            ("a.cpp", cxx + ["@" + at("missing.rsp")], "x86_64", False),
            ("a.cpp", bare_cxx + ["@" + at("good.rsp")], "x86_64", True),
            ("a.cpp", bare_cxx + ["@good.rsp"], "x86_64", False),
            (
                "a.cu",
                cuda + ["--options-file", at("nvcc_fast.txt")],
                "x86_64",
                False,
            ),
            (
                "a.cu",
                cuda + ["-optf=" + at("nvcc_fast.txt")],
                "x86_64",
                False,
            ),
            (
                "a.cu",
                cuda + ["--options-file", at("missing.txt")],
                "x86_64",
                False,
            ),
            (
                "a.cu",
                bare_cuda + ["--options-file", at("nvcc_good.txt")],
                "x86_64",
                True,
            ),
            (
                "a.cu",
                cuda + ["-Xcompiler=@" + at("fast.rsp")],
                "x86_64",
                False,
            ),
        ]
        wrong = verdicts(cases)
    here = os.path.realpath("a.cu")
    other = os.path.realpath("b.cu")
    entry = {"directory": "", "file": "a.cu", "arguments": cuda}
    lists = [
        ([entry], {here}, True),
        ([entry], None, True),
        ([entry], {here, other}, False),
        ([entry], set(), False),
        ([], None, False),
        (
            [{"directory": "", "file": "a.cu", "command": "nvcc -c a.cu"}],
            None,
            False,
        ),
    ]
    for entries, listed, good in lists:
        lines, _ = check(entries, listed, "x86_64")
        if (not lines) != good:
            wrong += 1
            print("FAIL list case %s %s: %s" % (entries, listed, lines))
    print(
        "flags_check self-test: %d compile lines and %d lists, %d wrong verdicts"
        % (len(cases), len(lists), wrong)
    )
    return wrong


def main():
    """Check a compile database or run the self-test."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("compile_commands", nargs="?")
    parser.add_argument("--sources")
    parser.add_argument("--machine", default=platform.machine())
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return 1 if self_test() else 0
    if not args.compile_commands:
        parser.print_usage(sys.stderr)
        return 2
    with open(args.compile_commands) as f:
        entries = json.load(f)
    listed = None
    if args.sources:
        with open(args.sources) as f:
            listed = {
                os.path.realpath(line.strip()) for line in f if line.strip()
            }
    lines, seen = check(entries, listed, args.machine)
    for line in lines:
        print("FAIL " + line)
    print(
        "flags_check: %d sources for %s, %d findings"
        % (len(seen), args.machine, len(lines))
    )
    return 1 if lines else 0


if __name__ == "__main__":
    sys.exit(main())
