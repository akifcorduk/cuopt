import sys, math, statistics as st
def load(path):
    rows = []
    for line in open(path):
        if not line.startswith("| ") or line.startswith("| Model") or line.startswith("|---"):
            continue
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        num = lambda s: float(s.replace(",", ""))
        r = {"name": c[0], "rows": num(c[1]), "cols": num(c[2]), "nnz": num(c[3])}
        for k, arm in enumerate(("pslp", "gpu", "hpr")):
            b = 4 + 4 * k
            r[arm] = {"nnz": num(c[b]), "pre": num(c[b + 1]), "time": num(c[b + 2]), "by": c[b + 3]}
        rows.append(r)
    return rows
def gm(v): return math.exp(sum(math.log(x) for x in v) / len(v))
def sgm(v, s): return math.exp(sum(math.log(x + s) for x in v) / len(v)) - s
for tag in sys.argv[1:]:
    R = load(tag)
    print("=====", tag.split("/")[-1], len(R), "models; original nnz total", f"{sum(r['nnz'] for r in R):,.0f}")
    for arm in ("pslp", "gpu", "hpr"):
        pre = [r[arm]["pre"] for r in R]
        tot = [r[arm]["time"] for r in R]
        share = [r[arm]["nnz"] / r["nnz"] for r in R]
        red = [1 - s for s in share]
        left = sum(r[arm]["nnz"] for r in R)
        orig = sum(r["nnz"] for r in R)
        frac = [p / t for p, t in zip(pre, tot)]
        pos = [s for s in share if s > 0]
        print(f"{arm:5s} presolve: sum {sum(pre):7.2f} mean {sum(pre)/len(pre):.3f} geomean {gm([max(p,1e-3) for p in pre]):.4f} "
              f"sgm1 {sgm(pre,1):.4f} median {st.median(pre):.3f} max {max(pre):.2f} ({R[pre.index(max(pre))]['name']}) "
              f"| share of total time: sum-based {sum(pre)/sum(tot):.3f}, mean per model {sum(frac)/len(frac):.3f}")
        print(f"      nnz: left mean share {sum(share)/len(share):.4f} (removed {sum(red)/len(red):.4f}) median share {st.median(share):.4f} "
              f"geomean share (>0, n={len(pos)}) {gm(pos):.4f} | total left {left:,.0f} = {left/orig:.4f} of original (removed {1-left/orig:.4f})")
        # throughput: original nnz per second of presolve
        print(f"      original nnz per presolve second (sum/sum): {orig/sum(pre)/1e6:.1f} M/s")
    def h2h(a, b, key, tol):
        w = l = t = 0
        for r in R:
            x, y = r[a][key], r[b][key]
            if x < y * (1 - tol): w += 1
            elif x > y * (1 + tol): l += 1
            else: t += 1
        return w, t, l
    for a, b in (("gpu", "hpr"), ("gpu", "pslp"), ("hpr", "pslp")):
        print(f"{a} vs {b}: presolve faster/within5%/slower {h2h(a,b,'pre',0.05)} | fewer nnz / within 1% / more {h2h(a,b,'nnz',0.01)}")
    # without irish-electricity
    R2 = [r for r in R if r["name"] != "irish-electricity"]
    for arm in ("pslp", "gpu", "hpr"):
        share = [r[arm]["nnz"] / r["nnz"] for r in R2]
        print(f"w/o irish {arm}: mean share {sum(share)/len(share):.4f} geomean share {gm(share):.4f} presolve sum {sum(r[arm]['pre'] for r in R2):.2f} geomean {gm([max(r[arm]['pre'],1e-3) for r in R2]):.4f}")
    # size classes
    for lo, hi, nm in ((0, 2e6, "<2M nnz"), (2e6, 2e7, "2M-20M"), (2e7, 1e12, ">=20M")):
        S = [r for r in R if lo <= r["nnz"] < hi]
        s = f"class {nm} (n={len(S)}):"
        for arm in ("pslp", "gpu", "hpr"):
            pre = [r[arm]["pre"] for r in S]
            share = [r[arm]["nnz"] / r["nnz"] for r in S]
            s += f" {arm} pre sum {sum(pre):.2f} gm {gm([max(p,1e-3) for p in pre]):.3f} share {sum(share)/len(share):.3f};"
        print(s)
    # largest nnz differences gpu vs hpr
    d = sorted(R, key=lambda r: (r["gpu"]["nnz"] - r["hpr"]["nnz"]) / r["nnz"])
    print("gpu smaller than hpr (share of original):", [(r["name"], round((r["gpu"]["nnz"] - r["hpr"]["nnz"]) / r["nnz"], 3)) for r in d[:6]])
    print("gpu larger than hpr:", [(r["name"], round((r["gpu"]["nnz"] - r["hpr"]["nnz"]) / r["nnz"], 3)) for r in d[-6:]])
    d = sorted(R, key=lambda r: r["gpu"]["pre"] - r["hpr"]["pre"])
    print("gpu presolve slower than hpr by (s):", [(r["name"], round(r["gpu"]["pre"] - r["hpr"]["pre"], 3)) for r in d[-8:]])
    print("gpu presolve faster than hpr by (s):", [(r["name"], round(r["gpu"]["pre"] - r["hpr"]["pre"], 3)) for r in d[:5]])
