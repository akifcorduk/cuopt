#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""own_mutants.py <tree copy> <name>: the wrong trees of the check of the default hold.

  v_pin_sets_share     the pinned value implied_band_rounding sets tolerance_share
  v_flag_ignored       --implied-band <name> is parsed (name checked) and the option is left
  v_flag_rounding_ignored  --implied-band rounding is parsed and ignored; tolerance-share is set
  v_set_ignored        gprs_ident --set implied_band=<v> is taken and sets nothing
Each is one exact text replacement; the script stops when the text is not found exactly once.
"""

import sys
from pathlib import Path

MUTANTS = {
    "v_pin_sets_share": (
        "tools/switch_values.hpp",
        "   [](gprs::options_t& o) { o.implied_band = gprs::implied_band_t::rounding; }},",
        "   [](gprs::options_t& o) { o.implied_band = gprs::implied_band_t::tolerance_share; }},",
    ),
    "v_flag_ignored": (
        "tools/option_flags.hpp",
        "    int k = name_index(implied_band_names, 2, value);\n"
        "    if (k < 0) { return -1; }\n"
        "    o.implied_band = (gprs::implied_band_t)k;\n",
        "    int k = name_index(implied_band_names, 2, value);\n"
        "    if (k < 0) { return -1; }\n",
    ),
    "v_flag_rounding_ignored": (
        "tools/option_flags.hpp",
        "    int k = name_index(implied_band_names, 2, value);\n"
        "    if (k < 0) { return -1; }\n"
        "    o.implied_band = (gprs::implied_band_t)k;\n",
        "    int k = name_index(implied_band_names, 2, value);\n"
        "    if (k < 0) { return -1; }\n"
        "    if (k == 1) { o.implied_band = (gprs::implied_band_t)k; }\n",
    ),
}


def main():
    tree, name = Path(sys.argv[1]), sys.argv[2]
    file, old, new = MUTANTS[name]
    text = (tree / file).read_text()
    if text.count(old) != 1:
        print(
            "%s: the text to replace occurs %d times in %s"
            % (name, text.count(old), file)
        )
        return 1
    (tree / file).write_text(text.replace(old, new))
    print("%s: %s" % (name, tree / file))
    return 0


sys.exit(main())
