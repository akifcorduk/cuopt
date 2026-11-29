#!/usr/bin/env python3
"""vformula.py <vbatch binary> [count] [seed]

Own test of the residue formula on factors, sides and shapes the triage did not use.
Random models T (target with singleton columns) and E (equation without one):
  E = sE * (a . x = bE),  T = sT * (m * a . x + c . s  {=, >=, <=, range}  m * bE + delta)
with the parallel rows alone (only=parallel_rows), so the rows come back as the subtraction left them.
For every result with a row addition the kept side(s) of T are compared with
  (1) the engine's arithmetic replayed here in doubles: shifted_side(side, fl(T.first / E.first), rhs)
  (2) the exact value side - fl(f) * rhs (Fractions), and the formula
      (side - f * rhs) - (fl(f) - f) * rhs   [f = T.first / E.first exact]
  (3) the bound |engine side - exact row side| <= 2^-53 * |f * rhs|.
"""
import random
import subprocess
import sys
from fractions import Fraction as F

binary = sys.argv[1]
count = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 20261129)
candidate = len(sys.argv) > 4 and sys.argv[4] == "candidate"  # the binary runs a repaired shift (environment)


def two_prod(a, b):
    p = a * b
    return p, float(F(a) * F(b) - F(p))


def two_sum(a, b):
    s = a + b
    z = s - a
    return s, (a - (s - z)) + (b - z)


def shifted_side(side, a, b):
    hi, lo = two_prod(a, b)
    d, err = two_sum(side, -hi)
    return d + (err - lo)


def num(v):
    return "inf" if v == float("inf") else "-inf" if v == float("-inf") else repr(float(v))


FACTORS = [3, 5, 6, 7, 10, 11, 13, 100, 1000, 12345, 65537, 99991, 262144, 524288, 786433, 999983,
           999999, 1000003, 1048576, 1234567, 2097151, 3000017, 4166666, 4166667, 7654321, 16777259]

cases = []
lines = []
for k in range(count):
    ncore = rng.choice([2, 2, 3])
    a = [rng.choice([-7, -5, -3, -2, -1, 1, 2, 3, 5, 7]) for _ in range(ncore)]
    m = rng.choice([1, 1, 1, 2, 3, -1, -2])
    nsing = rng.choice([1, 1, 2, 3])
    c = [rng.choice([-3, -2, -1, 1, 2, 3]) for _ in range(nsing)]
    if rng.random() < 0.5:
        sT, sE = rng.choice(FACTORS), rng.choice(FACTORS)
    else:
        sT, sE = rng.randint(1, 6000000), rng.randint(1, 6000000)
    bE = rng.choice([0, 1, -1, 7, 24, -24, 100, 9999, -31337, rng.randint(-400000, 400000)])
    delta = rng.choice([0, 0, 0, 0, 1, -1, 2, -5, 1000])
    kind = rng.choice(["eq", "eq", "ge", "le", "range"])
    fixed = rng.random() < 0.25  # one more core column, fixed by its bounds
    fixed_value = rng.choice([-3, 1, 12, 250])
    afix = rng.choice([-3, 2, 5])
    # columns: core 0..ncore-1 (0 continuous free, others integer), [fixed], singletons
    cols = [(float("-inf"), float("inf"), 0, 0)]
    for j in range(1, ncore):
        lo = rng.randint(-3, 3)
        cols.append((lo, lo + rng.randint(1, 3), rng.randint(-2, 2), 1))
    nfix = 1 if fixed else 0
    if fixed:
        cols.append((fixed_value, fixed_value, 1, 1))
    for j in range(nsing):
        lo = rng.randint(-2, 2)
        cols.append((lo, lo + rng.randint(1, 2), rng.randint(-2, 2), 1))
    # rows (scaled, integers)
    rowE = [(j, sE * a[j]) for j in range(ncore)]
    rowT = [(j, sT * m * a[j]) for j in range(ncore)]
    sideE = sE * bE
    baseT = m * bE + delta
    if fixed:
        rowE.append((ncore, sE * afix))
        rowT.append((ncore, sT * m * afix))
        sideE += sE * afix * fixed_value
        baseT += m * afix * fixed_value
    for j in range(nsing):
        rowT.append((ncore + nfix + j, sT * c[j]))
    sideT = sT * baseT
    width = rng.choice([1, 3, 10])
    if kind == "eq":
        lowT, upT = sideT, sideT
    elif kind == "ge":
        lowT, upT = sideT, float("inf")
    elif kind == "le":
        lowT, upT = float("-inf"), sideT
    else:
        lowT, upT = sideT, sideT + sT * width
    if max(abs(sideE), abs(sideT) + 6e7) >= 2**53:
        continue
    order = rng.random() < 0.5  # E first or T first
    rows = [(sideE, sideE, rowE), (lowT, upT, rowT)]
    tindex = 1
    if order:
        rows.reverse()
        tindex = 0
    tok = [str(2), str(len(cols)), "0"]
    for lo, up, ent in rows:
        tok += [num(lo), num(up), str(len(ent))]
        for j, v in ent:
            tok += [str(j), num(v)]
    for lo, up, cost, typ in cols:
        tok += [num(lo), num(up), num(cost), str(typ)]
    cases.append(dict(k=k, sT=sT, sE=sE, m=m, a=a, bE=bE, delta=delta, kind=kind, fixed=fixed, afix=afix,
                      fixed_value=fixed_value, lowT=lowT, upT=upT, tindex=tindex,
                      Tfirst=sT * m * a[0], Efirst=sE * a[0], sideE=sideE, c=c))
    lines.append("%d only=parallel_rows,dump,nooracle %s" % (len(cases) - 1, " ".join(tok)))

out = subprocess.run([binary], input="\n".join(lines) + "\n", capture_output=True, text=True).stdout.splitlines()
assert len(out) == len(cases)

made = refused = 0
bit_equal = exact_equal = formula_ok = bound_ok = sides = 0
zero_exact = zero_engine_nonzero = 0
zero_formula_exact = zero_within_bound = zero_above_1e9 = 0
zero_largest = zero_ratio = 0.0
other = other_exact = other_rounded = 0
largest = 0.0
largest_ratio = 0.0
norebuild_form = 0
bad = []
cand_total = cand_nearest = cand_zero = cand_zero_ok = 0
cand_worst = 0.0
cand_ex = []
refused_but_expected = 0
made_stats = {"|f|>1": 0, "size>1e8": 0}
for cs, line in zip(cases, out):
    parts = line.split(" || ")
    fac = [p for p in parts if p.startswith("F ")]
    f_exact = F(cs["Tfirst"], cs["Efirst"])
    fixed_E = F(cs["sE"] * cs["afix"] * cs["fixed_value"]) if cs["fixed"] else F(0)
    fixed_T = F(cs["sT"] * cs["m"] * cs["afix"] * cs["fixed_value"]) if cs["fixed"] else F(0)
    rhs = F(cs["sideE"]) - fixed_E
    if not fac:
        refused += 1
        # the claim: refused when |f| > 1 or a size is above 1e8
        sizes = [abs(float(f_exact) * float(rhs)), abs(cs["sideE"]), abs(float(fixed_E))]
        sizes += [abs(v) for v in (cs["lowT"], cs["upT"]) if abs(v) != float("inf")]
        if abs(f_exact) <= 1 and max(sizes) <= 1e8 and rhs != 0:
            refused_but_expected += 1
            if len(bad) < 10:
                bad.append(("refused although |f| <= 1 and sizes <= 1e8", cs, line))
        continue
    made += 1
    made_stats["|f|>1"] += abs(f_exact) > 1
    factor = float.fromhex(fac[0].split()[3])
    assert factor == float(cs["Tfirst"]) / float(cs["Efirst"]), (factor, cs)
    rrow = [p for p in parts if p.startswith("R @%d " % cs["tindex"])]
    if not rrow:
        bad.append(("target row missing", cs, line))
        continue
    t = rrow[0].split()
    eng = [float("-inf") if t[2] == "-inf" else float.fromhex(t[2]), float("inf") if t[3] == "inf" else float.fromhex(t[3])]
    for side, e in zip((cs["lowT"], cs["upT"]), eng):
        if abs(side) == float("inf"):
            assert e == side
            continue
        sides += 1
        # form A: the fixed terms left the side before the subtraction (rebuild), form B: they are still in
        # the entries at the subtraction and leave at the extraction.
        sideA = float(F(side) - fixed_T)
        replayA = shifted_side(sideA, factor, float(rhs))
        replayB = float(F(shifted_side(float(side), factor, float(rhs))) - fixed_T)
        exact_new = F(side) - fixed_T - F(factor) * rhs          # side - fl(f) * rhs, exact
        exact_row = F(side) - fixed_T - f_exact * rhs             # the exact row's side
        if candidate:
            want = float(exact_row)
            cand_total += 1
            cand_nearest += e == want
            cand_zero += exact_row == 0
            cand_zero_ok += exact_row == 0 and e == 0.0
            if e != want:
                dev = abs(F(e) - exact_row)
                cand_worst = max(cand_worst, float(dev))
                if len(cand_ex) < 5:
                    cand_ex.append((cs["sT"], cs["sE"], cs["m"], cs["bE"], cs["delta"], cs["kind"], cs["fixed"], e, want))
            continue
        if e == replayA:
            bit_equal += 1
        elif e == replayB:
            norebuild_form += 1
            bit_equal += 1
            continue
        else:
            bad.append(("engine side differs from the replay", cs, line, e, replayA, replayB))
            continue
        exact_equal += F(e) == exact_new
        formula_ok += F(e) == exact_row - (F(factor) - f_exact) * rhs
        diff = abs(F(e) - exact_row)
        bnd = F(1, 2**53) * abs(f_exact * rhs)
        if diff <= bnd or (F(e) != exact_new):
            bound_ok += diff <= bnd + abs(F(e) - exact_new)
        largest = max(largest, float(diff))
        if bnd > 0:
            largest_ratio = max(largest_ratio, float(diff / bnd))
        if exact_row == 0:
            zero_exact += 1
            zero_engine_nonzero += e != 0.0
            zero_formula_exact += F(e) == -(F(factor) - f_exact) * rhs
            zero_within_bound += abs(F(e)) <= bnd
            zero_largest = max(zero_largest, abs(e))
            if bnd > 0:
                zero_ratio = max(zero_ratio, float(abs(F(e)) / bnd))
            zero_above_1e9 += abs(e) > 1e-9
        else:
            other += 1
            other_exact += F(e) == exact_new
            # the stored side is one double: the exact difference rounded
            other_rounded += e == float(exact_new)

if candidate:
    print("CANDIDATE: models", len(cases), "| subtractions", made, "| finite sides", cand_total, "| kept side == the exact row side rounded to the nearest double:",
          cand_nearest, "| exact side 0:", cand_zero, "of them kept side 0:", cand_zero_ok, "| largest deviation where not nearest:", cand_worst)
    for x in cand_ex:
        print("    (sT, sE, m, bE, delta, kind, fixed, kept side, nearest double):", x)
    sys.exit(0)
print("models", len(cases), "| subtraction made", made, "| not made", refused, "| not made although |f| <= 1, rhs != 0 and every size <= 1e8:", refused_but_expected)
print("made with |f| > 1:", made_stats["|f|>1"])
print("finite sides of made subtractions:", sides, "| engine == replay of its double arithmetic:", bit_equal,
      "(of them in the form without a rebuild before the subtraction: %d)" % norebuild_form)
print("  of the", sides - norebuild_form, "sides in the rebuilt form: engine == exact side - fl(f)*rhs:", exact_equal,
      "| == (side - f*rhs) - (fl(f)-f)*rhs:", formula_ok, "| within 2^-53 |f*rhs| of the exact row:", bound_ok)
print("  largest |engine side - exact row side|:", largest, "| largest in units of 2^-53 |f*rhs|:", largest_ratio)
print("  sides whose exact row side is 0:", zero_exact, "| engine side not 0 there:", zero_engine_nonzero)
print("  exact row side 0: engine side == -(fl(f)-f)*rhs exactly:", zero_formula_exact, "| |side| <= 2^-53 |f*rhs|:", zero_within_bound,
      "| largest |side|:", zero_largest, "| largest in units of 2^-53 |f*rhs|:", zero_ratio, "| above 1e-9:", zero_above_1e9)
print("  exact row side not 0:", other, "| engine side == side - fl(f)*rhs exactly:", other_exact,
      "| engine side == that value rounded to the nearest double:", other_rounded)
print("anomalies:", len(bad))
for b in bad[:10]:
    print("  ", b)
