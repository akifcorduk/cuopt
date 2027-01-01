import re, glob, os, csv, sys
B="/Users/acoerduek/Documents/benchmarks"
out_dir=sys.argv[1]
runs=["benchmark_1f80ca1d9_3"]
for run in runs:
    res={}
    for f in glob.glob(f"{B}/{run}/final_result_*.csv"):
        for r in csv.reader(open(f)):
            if r and r[0].endswith(".mps"): res[r[0][:-4]]=(int(float(r[1])),float(r[2]),int(float(r[7])))
    rows=[]
    for name,(feas,obj,opt) in sorted(res.items()):
        f=f"{B}/{run}/{run}/{name}.log"
        tp=tc=tb=None
        if os.path.exists(f):
            for line in open(f,errors="ignore"):
                m=re.match(r"Papilo presolve time: ([\d.]+)",line)
                if m: tp=float(m.group(1))
                m=re.match(r"cuOpt presolve time: ([\d.]+)",line)
                if m: tc=float(m.group(1))
                m=re.match(r"Explored \d+ nodes .* in ([\d.]+)s",line)
                if m: tb=float(m.group(1))
        rows.append((name,feas,obj,opt,tp,tc,tb))
    optimal=[r for r in rows if r[3]==1]
    def total(r): return (r[4] or 0)+(r[5] or 0)+(r[6] or 0)
    print(run,"instances",len(rows),"optimal",len(optimal))
    for lim in (30,60,120,200,250,300,350,400,600):
        print("  optimal with presolve + search time <= %3d s: %d"%(lim,sum(1 for r in optimal if total(r)<=lim)))
    print("  optimal instances where PaPILO alone took > 20 s:",[(r[0],r[4]) for r in optimal if (r[4] or 0)>20])
    border=sorted([r for r in optimal if 150<total(r)],key=total)
    print("  optimal after 150 s:",[(r[0],round(total(r))) for r in border])
    easy=sorted([r for r in optimal if total(r)<=25],key=total)
    with open(out_dir+"/easy_optimal.txt","w") as fh:
        for r in easy: fh.write("%s %.10g %.1f\n"%(r[0],r[2],total(r)))
    print("  easy (<= 25 s):",len(easy))
