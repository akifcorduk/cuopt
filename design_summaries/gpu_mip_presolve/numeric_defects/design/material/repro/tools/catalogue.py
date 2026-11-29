"""The models of numeric_defects/CATALOGUE.md, by entry, as exact models (tools/exact.py).

Each entry: (id, class, loader). entries() returns dicts with
  id, cls, model, own (O lines for rp_driver), points (points of the model to crush), note.
"""

import os
import re
import subprocess
import sys
from fractions import Fraction as F

import exact as X

HERE = os.path.dirname(os.path.abspath(__file__))
W = os.path.dirname(HERE)
REPO = "/Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve"
NUM = REPO + "/design_summaries/gpu_mip_presolve/numeric_defects/models"
C28 = W + "/c28f/gpu_presolve/results/stage1c/attack_extreme_seeds"
CFC = W + "/cfcf/gpu_presolve/results/bench240/s1c_m2_merged_attack"
GEN_897 = W + "/bin/rp_driver_release"
GEN_5611 = W + "/bin/rp_gen_5611"


def D(v):
    """A decimal or a float as the double the engine gets, exactly."""
    return None if v is None else F(float(v))


def build(cols, rows, offset=0):
    return {
        "cols": [[D(lo), D(hi), bool(i), D(c)] for lo, hi, i, c in cols],
        "rows": [[{j: D(a) for j, a in e.items()}, D(lo), D(hi)] for e, lo, hi in rows],
        "offset": D(offset),
    }


def alias_model(swap):
    cols = [(-1.0, 1.0, 0, 0.0), (5e-3, 1.0, 0, 0.0), (-1.0, 0.0, 0, 0.0)]
    big = ({0: 1e4, 1: -1.0}, 0.0, 0.0)
    small = ({0: 1.0, 2: -1.0}, 0.0, 0.0)
    return build(cols, [small, big] if swap else [big, small])


def merge_model(swap):
    cols = [(0.0, 10.0, 0, 0.0), (0.0, 10.0, 0, 0.0)]
    small = ({0: 1.0, 1: 1.0}, None, 5.0)
    big = ({0: 1e6, 1: 1e6}, 5e6 + 0.4, None)
    return build(cols, [big, small] if swap else [small, big])


def int_models():
    a = build([(0.0, 10.0, 1, 1.0)], [({0: 1e4}, 20000.004, None)])
    b = build([(0.0, 10.0, 1, 1.0), (0.0, 1.0, 1, 0.0)], [({0: 1e4, 1: 1.0}, 20000.004, None), ({1: 1.0}, None, 0.0)])
    c = build([(0.0, 10.0, 1, 1.0)], [({0: 1.0}, 2.0000004, None)])
    return a, b, c


def gen(binary, ident, profile, seed, flags):
    args = [binary, "gen", ident, profile, str(seed)] + [f for f in flags if f != "--switches"]
    text = subprocess.run(args, capture_output=True, text=True, check=True).stdout
    return X.load_tagged(text), text


def fuzz_point(line):
    """The feasible point that an oracle message names, as Fractions of its doubles."""
    m = re.search(r"feasible point \{([^}]*)\}", line)
    if not m:
        return None
    return [F(float(v.rstrip("."))) for v in m.group(1).split(",")]


SEEDS = [
    # class, id, profile, seed, flags, campaign (1: fa8430e24 generator = 897 tree, 2: 5611b07df)
    ("C1", "a2", "open_ends", 5302642968, ["--singletons"], 1),
    ("C1", "a3", "huge_parallel", 10100538218, [], 1),
    ("C1", "n1", "dense", 1000003670828, [], 1),
    ("C1", "n2", "huge_parallel", 1000052005627, [], 1),
    ("C1", "n3", "huge_equations", 1000052005627, [], 1),
    ("C1", "n4", "dense", 1000070054017, [], 1),
    ("C1", "m4", "open_ends", 1000294564032, ["--columns"], 1),
    ("C1", "m6", "bounded_continuous", 1000427998608, ["--singletons"], 1),
    ("C2", "b", "open_ends", 403349198, [], 1),
    ("C2", "n5", "huge_parallel", 1000074524938, [], 1),
    ("C2", "n6", "huge_equations", 1000149468558, ["--singletons"], 1),
    ("C2", "n7", "open_ends", 1000110929538, ["--singletons"], 1),
    ("C2", "n8", "equations", 1000118664898, ["--singletons"], 1),
    ("C2", "m1", "huge_parallel", 1000209869848, ["--columns"], 1),
    ("C2", "m3", "huge_parallel", 1000242124018, ["--columns"], 1),
    ("C2", "m5", "huge_parallel", 1000342975398, [], 1),
    ("C2", "m7", "huge_equations", 1000409012258, ["--singletons"], 1),
    ("C2", "m8", "huge_parallel", 1000409012258, ["--singletons"], 1),
    ("C2", "m9", "open_ends", 1000407955258, ["--singletons"], 1),
    ("X", "n9", "huge_parallel", 1000130321033, ["--singletons"], 1),
    ("C1", "s1", "binary", 2000288957215, ["--columns", "--switches"], 2),
    ("C1", "s2", "huge_parallel", 2000219054768, ["--columns", "--switches"], 2),
    ("C1", "s3", "huge_parallel", 2000290657558, ["--columns", "--switches"], 2),
    ("C1", "s4", "huge_equations", 2000046240541, ["--switches"], 2),
    ("C1", "s5", "binary", 2000143400775, ["--singletons", "--switches"], 2),
    ("C2", "s6", "huge_equations", 2000441508493, ["--singletons", "--switches"], 2),
    ("C2", "s7", "huge_equations", 2000221017098, ["--columns", "--switches"], 2),
    ("C2", "s8", "huge_equations", 2000282741238, ["--columns", "--switches"], 2),
    ("C2", "s9", "huge_equations", 2000054779158, ["--switches"], 2),
    ("C2", "s10", "huge_parallel", 2000054779158, ["--switches"], 2),
    ("C2", "s11", "huge_parallel", 2000078578158, ["--switches"], 2),
]


def campaign2_points():
    """The feasible points of the failure lines of the second node campaign (commit 694a644bb)."""
    points = {}
    base = "gpu_presolve/results/stage1c/campaign/s1c_m1sw_sw1/"
    for name in ("assert_singletons", "release_columns", "release_plain", "release_singletons"):
        text = subprocess.run(
            ["git", "-C", REPO, "show", "694a644bb:" + base + name + ".failures.txt"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for line in text.splitlines():
            m = re.search(r"profile (\S+) seed (\d+)", line)
            p = fuzz_point(line)
            if m and p:
                points[(m.group(1), int(m.group(2)))] = p
    return points


def campaign1_points():
    points = {}
    path = W + "/seeds/fuzz_897.txt"
    if not os.path.exists(path):
        return points
    for line in open(path):
        m = re.search(r"FAIL profile (\S+) seed (\d+)", line)
        p = fuzz_point(line)
        if m and p:
            points[(m.group(1), int(m.group(2)))] = p
    return points


def entries(with_extra=True):
    out = []

    def add(ident, cls, model, own=(), points=(), note=""):
        out.append({"id": ident, "cls": cls, "model": model, "own": list(own), "points": list(points), "note": note})

    R, Cf = X.load_rows_first, X.load_cols_first
    add("A1 two_stage_b", "A1", R(C28 + "/part3/models/two_stage_b.txt"))
    add("A2 decimal_c", "A2", R(C28 + "/part3/models/decimal_c.txt"))
    add("A3 a_sub68", "A3", R(C28 + "/part2/models/a_sub68.txt"))
    add("A4 reg1", "A4", R(C28 + "/part5/models/reg1.txt"))
    add("A5 seed 20000361780", "A5", R(C28 + "/part5/models/skew_singletons_seed_20000361780_default.txt"), ["O seed variant 20000361780"])
    add("A5 seed 9000001738", "A5", R(C28 + "/part3/models/skew_seed_9000001738_parallel_equations.txt"), ["O seed variant 9000001738"])
    add("A5 seed 20000017657", "A5", R(C28 + "/part5/models/skew_singletons_seed_20000017657_parallel_equations.txt"), ["O seed variant 20000017657"])
    add("A5 seed 20000211590", "A5", R(C28 + "/part5/models/skew_singletons_seed_20000211590_huge_parallel.txt"), ["O seed variant 20000211590"])
    add("A6 lost_1000213883241", "A6", R(NUM + "/triage/lost_1000213883241.txt"))
    add("A6 lost_head", "A6", R(NUM + "/triage/lost_head.txt"))
    add("A6 lost_head_b", "A6", R(NUM + "/triage/lost_head_b.txt"))
    add("A7 a_side60", "A7", R(C28 + "/part2/models/a_side60.txt"))
    add("A7 a_sub60", "A7", R(C28 + "/part2/models/a_sub60.txt"))
    add("B1 alias, large row first", "B1", alias_model(False), ["O only_doubleton only doubleton"])
    add("B1 alias, large row second", "B1", alias_model(True), ["O only_doubleton only doubleton"])
    ia, ib, ic = int_models()
    add("B2 1e4 x >= 20000.004", "B2", ia)
    add("B2 1e4 x + y >= 20000.004, y <= 0", "B2", ib)
    add("B2 x >= 2.0000004", "B2", ic)
    add("B3 merge, small row first", "B3", merge_model(False), ["O only_parallel only parallel_rows"])
    add("B3 merge, large row first", "B3", merge_model(True), ["O only_parallel only parallel_rows"])
    add("B4 band_chain", "B4", X.load_tagged(open(NUM + "/switches_review/band_chain.txt").read()))
    add("B4 band_chain5", "B4", X.load_tagged(open(NUM + "/switches_review/band_chain5.txt").read()))
    for name in ("dbl_3461_one", "dbl_3461_two", "dbl_35265"):
        add("B5 " + name, "B5", Cf(NUM + "/parallel_rows/" + name + ".txt"))
    add("B6 stack_c", "B6", Cf(CFC + "/models/stack_c.txt"))
    add("B7 stack_a", "B7", Cf(CFC + "/models/stack_a.txt"))
    add("B8 both_800068", "B8", Cf(CFC + "/models/both_800068.txt"))
    add("B9 edge_5475757", "B9", Cf(NUM + "/parallel_rows/edge_5475757.txt"))
    tiny = tiny_830892()
    if tiny is not None:
        add("B9 tiny gap seed 830892", "B9", tiny, ["O four only row_rules,doubleton,parallel_rows,simple_probing", "O three only row_rules,doubleton,parallel_rows"])
    m, _ = gen(GEN_897, "p1", "parallel_scale", 163040003575, ["--probing", "--singletons"])
    add("B10 seed 163040003575", "B10", m, ["O seed switches 163040003575", "O seed_dbl_off off doubleton"])

    p1, p2 = campaign1_points(), campaign2_points()
    for cls, ident, profile, seed, flags, campaign in SEEDS:
        binary = GEN_897 if campaign == 1 else GEN_5611
        m, _ = gen(binary, ident, profile, seed, flags)
        note = ""
        if campaign == 2:
            m897, _ = gen(GEN_897, ident, profile, seed, flags)
            note = "generator of 5611b07df; the generator of 897d43eb0 draws %s model" % (
                "the same" if m897 == m else "another"
            )
        kind = "switches" if "--switches" in flags else "variant"
        pts = []
        p = (p1 if campaign == 1 else p2).get((profile, seed))
        if p is not None and len(p) == len(m["cols"]):
            pts.append(p)
        add("%s %s %s %d %s" % (cls, ident, profile, seed, " ".join(flags)), cls, m, ["O seed %s %d" % (kind, seed)], pts, note)

    if with_extra:
        for name in sorted(os.listdir(NUM + "/parallel_rows")):
            if name.startswith(("dbl_", "edge_")):
                continue
            add("extra parallel_rows/" + name[:-4], "extra", Cf(NUM + "/parallel_rows/" + name))
        for name in sorted(os.listdir(NUM + "/switches_review")):
            if name.startswith("band_chain"):
                continue
            add("extra switches_review/" + name[:-4], "extra", X.load_tagged(open(NUM + "/switches_review/" + name).read()))
        add("extra triage/sub_skew", "extra", R(NUM + "/triage/sub_skew.txt"))
        add("extra part3/two_stage_a", "extra", R(C28 + "/part3/models/two_stage_a.txt"))
        add("extra part3/probe1", "extra", R(C28 + "/part3/models/probe1.txt"))
        add("extra part3/probe2", "extra", R(C28 + "/part3/models/probe2.txt"))
        add("extra part2/a_side3000", "extra", R(C28 + "/part2/models/a_side3000.txt"))
    return out


def tiny_830892():
    """Seed 830892 of family gap of the merge attack's exact judge (tools/interplay.py), the one
    of its tiny models that the attack traced."""
    sys.path.insert(0, NUM + "/m2_validity")
    sys.path.insert(0, CFC + "/tools")
    argv, sys.argv = sys.argv, ["catalogue", "none"]  # sp_exact.py runs its main() on import
    try:
        source = open(CFC + "/tools/interplay.py").read().split("\ndef main():")[0]
        space = {"__name__": "interplay_defs"}
        exec(compile(source, "interplay.py", "exec"), space)
        m = space["build"](830892, "gap")
    except Exception as e:  # the generator is the review's; say so if it does not load
        sys.stderr.write("tiny model not built: %r\n" % (e,))
        return None
    finally:
        sys.argv = argv
        sys.path.pop(0)
        sys.path.pop(0)
    if m is None:
        return None
    m = {"cols": [list(c) for c in m["cols"]], "rows": [[dict(r[0]), r[1], r[2]] for r in m["rows"]], "offset": m.get("offset", F(0))}
    # the review's driver gets repr(float(v)): the model of the engine is the doubles
    for c in m["cols"]:
        for k in (0, 1, 3):
            c[k] = D(c[k])
    for r in m["rows"]:
        r[0] = {j: D(a) for j, a in r[0].items()}
        r[1], r[2] = D(r[1]), D(r[2])
    m["offset"] = D(m["offset"])
    return m
