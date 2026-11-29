# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""export_critics.py <out dir>
Kept as the record of where the model files came from; it ran once, against the working
material of the design round (MAT below).
One-off: the models that the critics of the repair design built (material/critique-validity m_a,
m_b, m_f, m_g, m_h; material/synthesis/atk m_s; material/critique-gpu-and-way/models) as model
files of the repository: tools/numeric/models/critics/<name>.txt and index.txt.
"""

import importlib
import math
import os
import sys

MAT = "/Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/design_summaries/gpu_mip_presolve/numeric_defects/design/material"
REPO_NUM = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "..",
    "..",
    "tools",
    "numeric",
)
sys.path.insert(0, REPO_NUM)
import exact as X  # noqa: E402

out = sys.argv[1]
os.makedirs(out, exist_ok=True)


def text(v, sign):
    if v is None or (isinstance(v, float) and math.isinf(v)):
        return "inf" if sign > 0 else "-inf"
    return repr(float(v))


index = []


def write(name, cls, source, note, cols, rows, own=()):
    lines = ["# id: " + name, "# class: " + cls, "# source: " + source]
    if note:
        lines.append("# note: " + note)
    lines.append("M %s %d %d 0.0" % (name, len(cols), len(rows)))
    for c in cols:
        cost = c[3] if len(c) > 3 else 0.0
        lines.append(
            "C %s %s %d %s"
            % (
                text(c[0], -1),
                text(c[1], 1),
                1 if c[2] else 0,
                repr(float(cost)),
            )
        )
    for lo, hi, ent in rows:
        items = " ".join(
            "%d %s" % (j, repr(float(a))) for j, a in sorted(ent.items())
        )
        lines.append(
            "R %s %s %d %s" % (text(lo, -1), text(hi, 1), len(ent), items)
        )
    lines += list(own)
    open(os.path.join(out, name + ".txt"), "w").write("\n".join(lines) + "\n")
    m = X.load_tagged("\n".join(lines))
    assert X.same_as_doubles(m), name
    index.append(name)


batches = [
    ("critique-validity", "m_a", "validity critique, first batch (m_a.py)"),
    ("critique-validity", "m_b", "validity critique, second batch (m_b.py)"),
    (
        "critique-validity",
        "m_f",
        "validity critique, minimal forms of campaign models (m_f.py)",
    ),
    ("critique-validity", "m_g", "validity critique, verdicts (m_g.py)"),
    (
        "critique-validity",
        "m_h",
        "validity critique, start step and integer alias (m_h.py)",
    ),
    ("synthesis/atk", "m_s", "synthesis, reruns of critique claims (m_s.py)"),
]
for d, mod, source in batches:
    sys.path.insert(0, MAT + "/" + d)
    module = importlib.import_module(mod)
    sys.path.pop(0)
    for name, spec in module.MODELS.items():
        cls = name.split("_")[0]
        cols = []
        for c in spec["cols"]:
            lo, hi = c[0], c[1]
            # models read from files hold Fractions and None
            cols.append(
                (
                    None if lo is None else float(lo),
                    None if hi is None else float(hi),
                    c[2],
                    float(c[3]) if len(c) > 3 else 0.0,
                )
            )
        rows = []
        for r in spec["rows"]:
            lo, hi, ent = r
            rows.append(
                (
                    None if lo is None else float(lo),
                    None if hi is None else float(hi),
                    {int(j): float(a) for j, a in ent.items()},
                )
            )
        write(
            name,
            cls,
            source,
            spec.get("note", ""),
            cols,
            rows,
            spec.get("own", ()),
        )

gpu = MAT + "/critique-gpu-and-way/models"
notes = {
    "subtree_chain": "a - 1e4 r = 0; r - c = 0; 1e4 c - d = 0; c in [5e-7, 1], r in [-1, 0]: a tolerance inside an alias tree, times the rows below",
    "subtree_a": "r - c = 0; 1e4 c - d = 0 with c >= 5e-7, r <= 0, small row first",
    "subtree_b": "the same with the large row first",
    "fz_7202714": "-3 x1 - x4 = -5, x1 integer in [0, 3], x4 integer in [0, 1]; campaign seed 7202714",
}
for name in ("subtree_chain", "subtree_a", "subtree_b", "fz_7202714"):
    raw = open(gpu + "/" + name + ".txt").read()
    m = X.load_tagged(raw)
    own = [line.strip() for line in raw.splitlines() if line.startswith("O ")]
    cols = [
        (
            None if c[0] is None else float(c[0]),
            None if c[1] is None else float(c[1]),
            c[2],
            float(c[3]),
        )
        for c in m["cols"]
    ]
    rows = [
        (
            None if r[1] is None else float(r[1]),
            None if r[2] is None else float(r[2]),
            {j: float(a) for j, a in r[0].items()},
        )
        for r in m["rows"]
    ]
    lines_before = len(index)
    write(
        name,
        "chain" if name.startswith("subtree") else "fz",
        "GPU critique (critique-gpu-and-way/models/%s.txt)" % name,
        notes[name],
        cols,
        rows,
        own,
    )
    if name == "fz_7202714":
        # the model file has an offset of 5
        p = os.path.join(out, name + ".txt")
        t = (
            open(p)
            .read()
            .replace(
                "M fz_7202714 5 1 0.0",
                "M fz_7202714 5 1 %r" % float(m["offset"]),
            )
        )
        open(p, "w").write(t)
open(os.path.join(out, "index.txt"), "w").write("\n".join(index) + "\n")
print(len(index), "models")
