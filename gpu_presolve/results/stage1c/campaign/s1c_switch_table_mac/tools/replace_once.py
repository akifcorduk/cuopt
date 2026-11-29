# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""replace_once.py <in> <out> <old> <new>: the file with its one occurrence of <old> replaced."""

import sys

text = open(sys.argv[1]).read()
if text.count(sys.argv[3]) != 1:
    sys.exit(
        f"replace_once.py: {text.count(sys.argv[3])} occurrences of {sys.argv[3]!r}"
    )
open(sys.argv[2], "w").write(text.replace(sys.argv[3], sys.argv[4]))
