"""to_rows_first.py <model file of tri_driver> : the same model in the "rows first" form of
numeric_defects/models/triage ("nrows ncols offset", per row "lower upper n (col value)*", per
column "lower upper cost type"), which exact.load_rows_first of the material reads."""
import sys
d = {}
for line in open(sys.argv[1]):
    w = line.split()
    if not w or w[0].startswith("#"):
        continue
    d[w[0]] = w[1:]
n, m = int(d["nrows"][0]), int(d["ncols"][0])
start = [int(v) for v in d["row_start"]]
print(n, m, d["objective_offset"][0])
for i in range(n):
    ent = " ".join("%s %s" % (d["col_index"][e], d["value"][e]) for e in range(start[i], start[i + 1]))
    print(d["row_lower"][i], d["row_upper"][i], start[i + 1] - start[i], ent)
for j in range(m):
    print(d["col_lower"][j], d["col_upper"][j], d["cost"][j], d["col_type"][j])
