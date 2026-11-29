# convert.py <kind> <in> <out>: writes a model in the "nrows ncols offset" text format of inv_trace.
# kind probe: "ncols nrows", per column "lower upper integer cost", per row "lower upper n (col value)*".
# kind mcr:   "M ? ncols nrows", "C lower upper integer cost", "R lower upper n (col value)*", "E".
import sys
kind, src, dst = sys.argv[1:4]
words = open(src).read().split()
cols, rows = [], []
if kind == "probe":
    ncols, nrows = int(words[0]), int(words[1]); p = 2
    for j in range(ncols):
        lo, up, integer, cost = words[p:p+4]; p += 4
        cols.append((lo, up, cost, str(int(float.fromhex(integer) if 'x' in integer else float(integer)))))
    for i in range(nrows):
        lo, up, n = words[p], words[p+1], int(words[p+2]); p += 3
        rows.append((lo, up, words[p:p+2*n])); p += 2*n
elif kind == "mcr":
    p = 0
    while p < len(words):
        w = words[p]
        if w == "M": p += 4
        elif w == "C":
            lo, up, integer, cost = words[p+1:p+5]; p += 5
            cols.append((lo, up, cost, integer))
        elif w == "R":
            lo, up, n = words[p+1], words[p+2], int(words[p+3]); p += 4
            rows.append((lo, up, words[p:p+2*n])); p += 2*n
        elif w == "E": break
        else: raise SystemExit("bad word " + w)
with open(dst, "w") as f:
    f.write("%d %d 0\n" % (len(rows), len(cols)))
    for lo, up, e in rows:
        f.write("%s %s %d %s\n" % (lo, up, len(e)//2, " ".join(e)))
    for lo, up, cost, t in cols:
        f.write("%s %s %s %s\n" % (lo, up, cost, t))
