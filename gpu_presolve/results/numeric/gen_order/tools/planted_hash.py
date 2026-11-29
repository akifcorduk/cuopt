#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One hash over the models of a seed of the planted-class generator.

  planted_hash.py <seed> <count> [<knobs>]

The models are those of tools/numeric/campaign.py (models, with the knobs of
its option --knobs), each as the lines of its model file, every number with
the digits that repr gives it. Prints the Python version, the count and the
SHA-256 over the model files, and with a fourth argument the model files
themselves. Two machines draw the same models of a seed when the hashes are
equal. The generator is Python, so the order of its draws is that of the
text; what can differ between two machines is the Python version (the
methods of random) and the C library (10.0 ** x and math.log2).
"""

import hashlib
import os
import sys

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "..",
        "..",
        "..",
        "tools",
        "numeric",
    ),
)
import campaign  # noqa: E402


def main():
    """Print the hash and return the exit code."""
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    seed = int(sys.argv[1])
    count = int(sys.argv[2])
    knobs = campaign.parse_knobs(sys.argv[3] if len(sys.argv) > 3 else "")
    show = len(sys.argv) > 4
    digest = hashlib.sha256()
    models = 0
    for k, (spec, _, _, _) in enumerate(campaign.models(seed, count, knobs)):
        text = "\n".join(
            campaign.model_file(spec, "planted_%d_%d" % (seed, k))
        )
        digest.update(text.encode() + b"\n")
        models += 1
        if show:
            print(text)
    print(
        "python %s seed %d knobs %s models %d sha256 %s"
        % (
            sys.version.split()[0],
            seed,
            ",".join(sorted(knobs)) or "none",
            models,
            digest.hexdigest(),
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
