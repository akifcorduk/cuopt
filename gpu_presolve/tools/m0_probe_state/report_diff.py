# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""M0 probe "state without history": the fields of two reports that differ.

Usage: report_diff.py <report a.json> <report b.json>

Prints every leaf of the two gprs_presolve reports whose value differs,
seconds and the fields that run_modes.py adds left out.
"""

import json
import sys

SKIP = ("seconds", "wall_seconds", "load_average", "file")


def leaves(value, prefix, out):
    """Collect {path: leaf} of a JSON value."""
    if isinstance(value, dict):
        for key, item in value.items():
            if not any(s in key for s in SKIP):
                leaves(item, prefix + "." + key if prefix else key, out)
    elif isinstance(value, list):
        for k, item in enumerate(value):
            leaves(item, "%s[%d]" % (prefix, k), out)
    else:
        out[prefix] = value


def main():
    """Print the differences."""
    a, b = {}, {}
    leaves(json.load(open(sys.argv[1])), "", a)
    leaves(json.load(open(sys.argv[2])), "", b)
    for key in sorted(set(a) | set(b)):
        if a.get(key) != b.get(key):
            print("%s: %s -> %s" % (key, a.get(key), b.get(key)))


if __name__ == "__main__":
    main()
