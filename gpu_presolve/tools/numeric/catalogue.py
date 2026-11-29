# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The models of the numerical repair, as exact models (exact.py).

models/catalogue/: the 83 models of the catalogue of numerical defects
(design_summaries/gpu_mip_presolve/numeric_defects/CATALOGUE.md, classes A
to C and the other model files of that directory) as the reproduction step
of the repair design judged them. models/critics/: the models that the
critics of the design built. index.txt of each directory gives the order.
models/tests/: models that tests were made from after the design round.
Those of a class that the catalogue got after the round (ADDED: class B13,
the side shift of a subtraction of the parallel rows) are part of the
catalogue run of the judge (catalogue()), behind the 83.

A model file holds comment lines (# id:, # class:, # source:, # note:),
the model as M/C/R lines (tools/gprs_numeric.cpp; decimal numbers that
read back as the doubles of the model), the model's own option sets as O
lines and points of the model to crush as P lines.

Each entry is a dict: id, cls, model, own (O lines), points, note, source,
file. The models of campaign seeds are stored as files and not generated,
so that a change of the generator does not change the catalogue:
  catalogue.py seeds <gprs_numeric>
compares each of them with the model that the tool generates today.
"""

import os
import subprocess
import sys
from fractions import Fraction as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import exact as X  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")


def load_file(path, form="tagged"):
    """Return the entry of one model file."""
    text = open(path).read()
    name = os.path.splitext(os.path.basename(path))[0]
    meta = {"id": name, "class": "-", "note": "", "source": ""}
    own, points = [], []
    for line in text.splitlines():
        w = line.split()
        if line.startswith("# ") and ":" in line:
            key, value = line[2:].split(":", 1)
            if key in meta:
                meta[key] = value.strip()
        elif w and w[0] == "O":
            own.append(line.strip())
        elif w and w[0] == "P":
            points.append([F(float(v)) for v in w[1:]])
    if form == "tagged":
        model = X.load_tagged(text)
    elif form == "rows":
        model = X.load_rows_first(path)
    elif form == "cols":
        model = X.load_cols_first(path)
    else:
        sys.exit("no model format %s (tagged, rows, cols)" % form)
    return {
        "id": meta["id"],
        "cls": meta["class"],
        "model": model,
        "own": own,
        "points": points,
        "note": meta["note"],
        "source": meta["source"],
        "file": path,
    }


def load_dir(name):
    """Return the entries of a directory of models/ in the order of its index."""
    base = os.path.join(MODELS, name)
    out = []
    for line in open(os.path.join(base, "index.txt")):
        if line.strip():
            out.append(load_file(os.path.join(base, line.strip() + ".txt")))
    return out


def entries():
    """Return the 83 models of the catalogue."""
    return load_dir("catalogue")


# The models of the classes that the catalogue got after the design round,
# files of models/tests/ in the order of the tables. B13: the subtraction
# of an equation from a row with a parallel core moved the sides by the
# rounded factor times the right-hand side (options_t::subtraction_shift).
ADDED = [
    "B13_seed_7100182910335",
    "B13_min_3col",
    "B13_min_3col_factors_3_7",
    "B13_min_3col_side_one_off",
    "B13_default_min_decimal",
    "B13_default_min_dyadic",
    "B13_default_min_lost",
    "B13_default_obj_A2_13885",
    "B13_default_lost_optimum",
    "B13_default_infeasible",
    "B13_default_single_singleton_passes",
    "B13_cont_free_cost3",
    "B13_cont_boxneg_costm3",
    "B13_fixed_column_default_decimal",
    "B13_merged_equation_fixed_term",
]


def added():
    """Return the models of the classes added after the design round."""
    base = os.path.join(MODELS, "tests")
    return [load_file(os.path.join(base, name + ".txt")) for name in ADDED]


def catalogue():
    """Return the models of the catalogue run: the 83 and the added ones."""
    return entries() + added()


def critics():
    """Return the models of the critics of the repair design."""
    return load_dir("critics")


def seed_of(entry):
    """Return (profile, seed, flags) of an entry that a campaign seed made."""
    src = entry["source"]
    if not src.startswith("gprs_fuzz, profile "):
        return None
    w = src.replace(",", " ").replace("(", " ").split()
    profile, seed = w[2], w[4]
    flags = [f for f in ("--singletons", "--columns", "--probing") if f in src]
    return profile, seed, flags


def check_seeds(driver):
    """Compare the stored models of campaign seeds with those generated."""
    same = other = 0
    for e in catalogue():
        s = seed_of(e)
        if s is None:
            continue
        profile, seed, flags = s
        text = subprocess.run(
            [driver, "gen", "x", profile, seed] + flags,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        if X.load_tagged(text) == e["model"]:
            same += 1
        else:
            other += 1
            print("another model: %s" % e["id"])
    print(
        "%d stored models of campaign seeds are those that the tool "
        "generates, %d are not" % (same, other)
    )
    return 1 if other else 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "seeds":
        sys.exit(check_seeds(sys.argv[2]))
    for e in catalogue():
        print("%-8s %s" % (e["cls"], e["id"]))
