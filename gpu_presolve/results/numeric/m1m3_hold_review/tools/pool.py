#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""pool.py <jobs> <command file> <log>: the commands of the file (one per line: "<tag> | <shell
command>"), at most <jobs> at a time; one log line per command with its exit code and seconds.
"""

import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor


def main():
    jobs, path, log = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    items = []
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#"):
            tag, _, cmd = line.partition(" | ")
            items.append((tag, cmd))

    def one(item):
        tag, cmd = item
        t0 = time.time()
        code = subprocess.run(
            cmd, shell=True, executable="/bin/bash"
        ).returncode
        with open(log, "a") as f:
            f.write(
                "%s %s: exit %d in %d s\n"
                % (time.strftime("%H:%M:%S"), tag, code, time.time() - t0)
            )
        return code

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        codes = list(pool.map(one, items))
    print(
        "%d commands, %d with a non-zero exit"
        % (len(codes), sum(1 for c in codes if c))
    )


main()
