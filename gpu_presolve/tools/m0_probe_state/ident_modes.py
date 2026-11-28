# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""M0 probe "state without history": the switches on the random models.

Usage: ident_modes.py <gprs_ident> <first seed> <seeds per profile>
                      <mode>[:VAR=value,...] ...

Runs tools/gprs_ident.cpp (random, --verbose) once without a switch and once
with the environment of the mode, on the models of the campaign generator
without a profile option, with --singletons and with --columns, and compares
the two outputs line by line (one line per presolve result). Counts, per
mode: results compared; results whose status or reduced-model hash differs;
of the others, results whose record stack differs; of the rest, results
whose statistics differ (rounds, fixed point, rebuilds, calls, work,
findings of a family). Prints the first results of each kind.
"""

import os
import subprocess
import sys


def stream(tool, first, count, variant, env_add):
    """Start gprs_ident and return the process."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GPRS_")}
    env.update(env_add)
    command = [tool, "random", str(first), str(count), "default", "--verbose"]
    command += variant
    return subprocess.Popen(
        command, env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
    )


def main():
    """Compare every mode with the base."""
    tool, first, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    for text in sys.argv[4:]:
        name, _, rest = text.partition(":")
        env_add = dict(item.split("=", 1) for item in rest.split(",") if item)
        totals = {"results": 0, "model": 0, "stack": 0, "statistics": 0}
        split = {"status": 0, "values": 0, "reductions": 0}
        examples = {"model": [], "stack": [], "statistics": []}
        for variant in ([], ["--singletons"], ["--columns"]):
            a = stream(tool, first, count, variant, {})
            b = stream(tool, first, count, variant, env_add)
            for x, y in zip(a.stdout, b.stdout):
                if " | " not in x:
                    continue
                totals["results"] += 1
                if x == y:
                    continue
                px, py = x.split(" | "), y.split(" | ")
                tx, ty = px[1].split(), py[1].split()
                if px[0] != py[0]:
                    sys.exit("the two runs are not on the same models: %s | %s" % (px[0], py[0]))
                if tx[0] != ty[0] or tx[1] != ty[1]:
                    kind = "model"
                    # Of them: another status; the same status and the same record stack
                    # (the reduced model differs in values only); the same status and
                    # another record stack (other reductions).
                    if tx[0] != ty[0]:
                        split["status"] += 1
                    elif tx[tx.index("stack") + 1] == ty[ty.index("stack") + 1]:
                        split["values"] += 1
                    else:
                        split["reductions"] += 1
                elif tx[tx.index("stack") + 1] != ty[ty.index("stack") + 1]:
                    kind = "stack"
                else:
                    kind = "statistics"
                totals[kind] += 1
                if len(examples[kind]) < 3:
                    examples[kind].append(
                        "%s %s: %s -> %s"
                        % (" ".join(variant) or "plain", px[0], px[1][:90], py[1][:90])
                    )
            a.wait()
            b.wait()
            if a.returncode != 0 or b.returncode != 0:
                sys.exit("gprs_ident failed: %s %s" % (a.returncode, b.returncode))
        print(
            "%s %s: %d results; status or reduced model differs on %d (another status %d, "
            "same status and record stack %d, same status and another record stack %d); "
            "record stack alone on %d; statistics alone on %d"
            % (
                name,
                env_add,
                totals["results"],
                totals["model"],
                split["status"],
                split["values"],
                split["reductions"],
                totals["stack"],
                totals["statistics"],
            ),
            flush=True,
        )
        for kind, lines in examples.items():
            for line in lines:
                print("  %s: %s" % (kind, line), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
