import sys, collections
f=sys.argv[1]
sec=None; colrows=collections.defaultdict(list); cost={}; rowtype={}; rhs={}; rng={}; bounds=collections.defaultdict(list); objname=None
for line in open(f, errors="replace"):
    if not line.strip() or line[0]=="*": continue
    if line[0] not in " \t":
        sec=line.split()[0]; continue
    p=line.split()
    if sec=="ROWS":
        rowtype[p[1]]=p[0]
        if p[0]=="N" and objname is None: objname=p[1]
    elif sec=="COLUMNS":
        if len(p)>=3 and p[1]=="'MARKER'": continue
        c=p[0]
        for i in range(1,len(p),2):
            r=p[i]; v=float(p[i+1])
            if r==objname: cost[c]=v
            else: colrows[c].append((r,v))
    elif sec=="RHS":
        for i in range(1,len(p),2): rhs[p[i]]=float(p[i+1])
    elif sec=="RANGES":
        for i in range(1,len(p),2): rng[p[i]]=float(p[i+1])
    elif sec=="BOUNDS":
        bounds[p[2]].append((p[0], float(p[3]) if len(p)>3 else None))
rows=collections.defaultdict(list)
for c,v in colrows.items():
    for r,a in v: rows[r].append((c,a))
print("rows", len(rowtype)-1, "cols", len(colrows), "nnz", sum(len(v) for v in colrows.values()))
print("row types", collections.Counter(rowtype.values()).most_common())
rl=collections.Counter(len(v) for v in rows.values()); print("row lengths (len:count)", sorted(rl.items())[:12], "... max", max(rl))
cl=collections.Counter(len(v) for v in colrows.values()); print("col lengths", sorted(cl.items())[:8], "... max", max(cl))
print("bound kinds", collections.Counter(tuple(sorted(k for k,_ in b)) for b in bounds.values()).most_common(6), "cols without bounds entry", len(colrows)-len(bounds))
print("cost nonzero", sum(1 for c in colrows if cost.get(c,0)!=0), "ranges", len(rng))
# short rows: show type and structure
for L in (1,2,3):
    ex=[r for r,v in rows.items() if len(v)==L][:3]
    tl=collections.Counter(rowtype[r] for r,v in rows.items() if len(v)==L)
    print("rows of length", L, dict(tl))
    for r in ex:
        print("   ", r, rowtype[r], "rhs", rhs.get(r,0), [(c,a,len(colrows[c]),cost.get(c,0),bounds.get(c)) for c,a in rows[r]])
