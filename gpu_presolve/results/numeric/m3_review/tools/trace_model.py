# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model of a trace of attack_dump as a model file of tools/numeric/judge.py.

Usage: trace_model.py <trace.jsonl> <name> [note] > model.txt

Step 0 of the trace is the model that the presolve got (with the skew of the campaign tool).
Every number is written as the hex float of the trace.
"""

import json
import sys


def main():
    """Print the model file."""
    with open(sys.argv[1]) as f:
        first = json.loads(f.readline())
    assert first["name"] == "model"
    name = sys.argv[2]
    lo = float.fromhex(first["offset_lo"])
    assert lo == 0.0, "offset with a low part"
    print("# id: %s" % name)
    print("# class: review of M3")
    if len(sys.argv) > 3:
        print("# note: %s" % sys.argv[3])
    print(
        "M %s %d %d %s"
        % (name, len(first["cols"]), len(first["rows"]), first["offset_hi"])
    )
    for c in first["cols"]:
        assert c["status"] == 0
        print("C %s %s %d %s" % (c["lower"], c["upper"], c["type"], c["cost"]))
    for r in first["rows"]:
        print(
            "R %s %s %d %s"
            % (
                r["lower"],
                r["upper"],
                len(r["entries"]),
                " ".join("%d %s" % (j, a) for j, a in r["entries"]),
            )
        )


if __name__ == "__main__":
    main()
