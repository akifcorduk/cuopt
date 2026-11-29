# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the host tool and the device tool of one commit on CSR dumps, in turn.

Usage:
  hybrid_step1_run.py --host-tool <gprs_presolve>
      --device-tool <gprs_presolve_device> --out <dir> --passes <n>
      [--jobs <n>] [--min-nnz <n>] [--only <name>,...]
      [--host-arg=<flag>]... [--device-arg=<flag>]... <set>=<dump dir> ...

Per pass and per dump: first the host tool, then the device tool with
--state-build device, one process at a time (with --jobs above 1 several
instances run side by side: for a check of the results, not for times).
--host-arg and --device-arg give a side further flags of its tool.
Each run leaves <out>/pass<k>/<set>/<name>.<side>.json (the report of the
tool, with "tool_wall_seconds", "exit_code" and "stderr" added). A run whose
file exists is skipped, so a restart continues. --min-nnz reads the nonzeros
from the header of the dump (GPRSCSR1: the magic, then rows, columns and
nonzeros as int64).
"""

import argparse
import json
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def dump_nnz(path):
    """Return the nonzeros in the header of a dump, or -1."""
    with open(path, "rb") as f:
        head = f.read(32)
    if len(head) < 32 or head[:8] != b"GPRSCSR1":
        return -1
    return struct.unpack("<qqq", head[8:32])[2]


def run(tool, extra, dump, target):
    """Run one tool on one dump and write its report to target."""
    if target.is_file():
        return
    tmp = target.with_suffix(".tool.json")
    begin = time.perf_counter()
    done = subprocess.run(
        [tool, str(dump), "--json", str(tmp)] + extra,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    wall = time.perf_counter() - begin
    report = {}
    if tmp.is_file():
        with open(tmp) as f:
            report = json.load(f)
        tmp.unlink()
    report["tool_wall_seconds"] = wall
    report["exit_code"] = done.returncode
    report["stderr"] = done.stderr[-2000:]
    part = target.with_suffix(".part")
    with open(part, "w") as f:
        json.dump(report, f)
    part.rename(target)


def main():
    """Run the passes."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--host-tool", required=True)
    parser.add_argument("--device-tool", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--min-nnz", type=int, default=0)
    parser.add_argument("--only")
    parser.add_argument("--host-arg", action="append", default=[])
    parser.add_argument("--device-arg", action="append", default=[])
    parser.add_argument("sets", nargs="+")
    args = parser.parse_args()
    only = set(args.only.split(",")) if args.only else None

    work = []
    for item in args.sets:
        name, directory = item.split("=", 1)
        for dump in sorted(Path(directory).glob("*.csr")):
            if only is not None and dump.stem not in only:
                continue
            if args.min_nnz > 0 and dump_nnz(dump) < args.min_nnz:
                continue
            work.append((name, dump))
    print("%d dumps, %d passes" % (len(work), args.passes), flush=True)

    def one(pass_number, name, dump):
        directory = Path(args.out) / ("pass%d" % pass_number) / name
        directory.mkdir(parents=True, exist_ok=True)
        run(
            args.host_tool,
            args.host_arg,
            dump,
            directory / (dump.stem + ".host.json"),
        )
        run(
            args.device_tool,
            ["--state-build", "device"] + args.device_arg,
            dump,
            directory / (dump.stem + ".device.json"),
        )

    for k in range(1, args.passes + 1):
        begin = time.time()
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(lambda w: one(k, w[0], w[1]), work))
        print("pass %d done in %.0f s" % (k, time.time() - begin), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
