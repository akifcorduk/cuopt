# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Clause 2 of the gate of M2 of the GPU plan on random models: the seed list.

    m2_seeds.py --base <gprs_ident> --device <gprs_ident_device> --seeds <first>:<count>[,...]
                --paths pinned,managed [--runs 3] --out <directory> [--profiles ...]
                [--modes default,primal] [--jobs 2] [--every-line]

Runs the identity tool of the base engine and its device variant with the same arguments and
compares what they print, line by line (M2 spec, section 6.3). The arguments are those of
tools/run_ident.sh: `random <first seed> <seeds per profile> <mode>` without a profile option
(plain) and with --singletons, --columns and --probing; --every-line adds --verbose, so that
every result is a line and not every chunk of seeds.

The device variant runs with GPRS_STATE_BUILD=device, GPRS_MEMORY_PATH=<path> and
GPRS_DEVICE_SUMMARY=<file> in its environment, --runs times per memory path. Its summary is
the last line of that file: a JSON object, or words <key>=<value>, with "calls" (presolve
calls), the states the device built ("device_builds"; also read: "device", "built_by_device")
and the fallbacks ("fallbacks": a count, or an object of counts by reason). A run counts only
when the summary says that the device built the state of every call and that nothing fell
back, and counts at least one call per seed: a forced run that fell back to the host, or
whose calls did not go through the device source, would print the base engine's lines
without testing anything.

Prints per profile, mode, seed range and path: lines, lines that differ, calls, device builds,
fallbacks. Writes the outputs and <out>/summary.json with the identity of the run. Exit code
1 when a line differs, a state was not built by the device, a summary is missing or a tool
failed.
"""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import m2_common

PROFILES = {
    "plain": [],
    "singletons": ["--singletons"],
    "columns": ["--columns"],
    "probing": ["--probing"],
}
DEVICE_KEYS = ("device_builds", "device", "built_by_device")


def read_summary(path):
    """Return (calls, device builds, fallbacks) of a summary file, or None."""
    try:
        lines = [
            line.strip()
            for line in Path(path).read_text().splitlines()
            if line.strip()
        ]
    except OSError:
        return None
    if not lines:
        return None
    try:
        fields = json.loads(lines[-1])
    except ValueError:
        fields = dict(
            w.split("=", 1)
            for w in lines[-1].replace(",", " ").split()
            if "=" in w
        )
    if not isinstance(fields, dict):
        return None
    try:
        calls = int(fields["calls"])
        device = int(next(fields[k] for k in DEVICE_KEYS if k in fields))
        fallbacks = fields.get("fallbacks", 0)
        if isinstance(fallbacks, dict):
            fallbacks = sum(int(v) for v in fallbacks.values())
        fallbacks = int(fallbacks) + sum(
            int(v) for k, v in fields.items() if k.startswith("fallback_")
        )
    except (KeyError, StopIteration, ValueError, TypeError):
        return None
    return calls, device, fallbacks


def run_tool(command, env, out_path, timeout):
    """Run a tool with its output in a file; return its exit code (None: killed)."""
    with open(out_path, "w") as out, open(str(out_path) + ".err", "w") as err:
        try:
            return subprocess.run(
                command, stdout=out, stderr=err, env=env, timeout=timeout
            ).returncode
        except subprocess.TimeoutExpired:
            return None
        except OSError as failure:
            err.write(str(failure))
            return 127


def main():
    """Run both tools and compare; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--base", required=True, help="gprs_ident of the base engine"
    )
    parser.add_argument(
        "--device", required=True, help="gprs_ident_device of M2"
    )
    parser.add_argument(
        "--seeds", required=True, help="<first seed>:<seeds per profile>[,...]"
    )
    parser.add_argument(
        "--profiles", default="plain,singletons,columns,probing"
    )
    parser.add_argument("--modes", default="default,primal")
    parser.add_argument("--paths", default="pinned,managed")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--out", required=True)
    parser.add_argument("--every-line", action="store_true")
    parser.add_argument("--kill-after", type=float, default=7200.0)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").unlink(missing_ok=True)
    identity = m2_common.tool_identity(args.device)
    identity["base_tool"] = args.base
    identity["base_checksum"] = m2_common.run_info.file_checksum(args.base)
    if identity["tool_checksum"] is None or identity["base_checksum"] is None:
        sys.exit("cannot read the tools %s and %s" % (args.base, args.device))
    plain_env = {
        k: v for k, v in os.environ.items() if not k.startswith("GPRS_")
    }

    cases = []
    for item in args.seeds.split(","):
        first, _, count = item.partition(":")
        if not first.isdigit() or not count.isdigit() or int(count) < 1:
            sys.exit(
                "--seeds takes <first seed>:<seeds per profile>, not %s" % item
            )
        for profile in args.profiles.split(","):
            if profile not in PROFILES:
                sys.exit("no profile %s (%s)" % (profile, ", ".join(PROFILES)))
            for mode in args.modes.split(","):
                tag = "%s_%s_%s_%s" % (mode, profile, first, count)
                arguments = ["random", first, count, mode] + PROFILES[profile]
                cases.append(
                    (
                        tag,
                        arguments + (["--verbose"] if args.every_line else []),
                    )
                )

    def base_run(case):
        tag, arguments = case
        return tag, run_tool(
            [args.base] + arguments,
            plain_env,
            out / ("base_%s.txt" % tag),
            args.kill_after,
        )

    def device_run(task):
        (tag, arguments), path, run = task
        stem = "device_%s.%s.run%d" % (tag, path, run)
        summary_path = out / (stem + ".summary")
        summary_path.unlink(missing_ok=True)
        env = dict(plain_env)
        env.update(
            {
                "GPRS_STATE_BUILD": "device",
                "GPRS_MEMORY_PATH": path,
                "GPRS_DEVICE_SUMMARY": str(summary_path),
            }
        )
        code = run_tool(
            [args.device] + arguments,
            env,
            out / (stem + ".txt"),
            args.kill_after,
        )
        return tag, path, run, code, read_summary(summary_path)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        base_codes = dict(pool.map(base_run, cases))
        tasks = [
            (c, p, r)
            for c in cases
            for p in args.paths.split(",")
            for r in range(args.runs)
        ]
        results = list(pool.map(device_run, tasks))

    failures, rows = 0, []
    for tag, path, run, code, summary in results:
        want = (out / ("base_%s.txt" % tag)).read_text().splitlines()
        have = (
            (out / ("device_%s.%s.run%d.txt" % (tag, path, run)))
            .read_text()
            .splitlines()
        )
        differing = sum(1 for a, b in zip(want, have) if a != b) + abs(
            len(want) - len(have)
        )
        reasons = []
        if base_codes[tag] != 0:
            reasons.append(
                "the base tool ended with exit code %s" % base_codes[tag]
            )
        if code != 0:
            reasons.append("the device tool ended with exit code %s" % code)
        if not want:
            reasons.append("the base tool printed nothing")
        if differing:
            reasons.append("%d lines differ" % differing)
        if summary is None:
            reasons.append("no summary of the device tool")
        else:
            calls, device, fallbacks = summary
            if calls < 1 or device != calls or fallbacks != 0:
                reasons.append(
                    "the device built %d of %d states, %d fallbacks"
                    % (device, calls, fallbacks)
                )
            # Every seed is at least one presolve call (tools/gprs_ident.cpp): fewer calls
            # in the summary are calls that did not go through the device source.
            seeds = int(tag.rsplit("_", 1)[1])
            if calls < seeds:
                reasons.append(
                    "the summary counts %d calls for %d seeds" % (calls, seeds)
                )
        rows.append(
            {
                "case": tag,
                "path": path,
                "run": run,
                "lines": len(want),
                "differing": differing,
                "summary": summary,
                "reasons": reasons,
            }
        )
        print(
            "%s %s run %d: %d lines, %d differ, %s%s"
            % (
                tag,
                path,
                run,
                len(want),
                differing,
                "no summary"
                if summary is None
                else "%d calls, %d device builds, %d fallbacks" % summary,
                "" if not reasons else " -- FAILS: " + "; ".join(reasons),
            )
        )
        failures += bool(reasons)
    with open(out / "summary.json", "w") as f:
        json.dump(
            {
                "identity": identity,
                "seeds": args.seeds,
                "failures": failures,
                "rows": rows,
            },
            f,
            indent=1,
        )
    print(
        "%d comparisons, %d fail: the seed list %s"
        % (
            len(rows),
            failures,
            "holds" if failures == 0 and rows else "DOES NOT HOLD",
        )
    )
    return 1 if failures or not rows else 0


if __name__ == "__main__":
    sys.exit(main())
