import re, glob, os, sys, csv
B="/Users/acoerduek/Documents/benchmarks"
run="benchmark_1f80ca1d9_3"
N="/Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/design_summaries/gpu_mip_presolve/simple_arch/results/step5/sweep_mip_240_release_pool_allblocks_block64_1.txt"
pap={}
for f in glob.glob(f"{B}/{run}/{run}/*.log"):
    name=os.path.basename(f)[:-4]
    o=p=t=None
    with open(f, errors="ignore") as fh:
        for i,line in enumerate(fh):
            if i>80: break
            m=re.match(r"Solving a problem with (\d+) constraints, (\d+) variables \((\d+) integers\), and (\d+) nonzeros",line)
            if m: o=tuple(map(int,m.groups()))
            m=re.match(r"Presolved problem: (\d+) constraints, (\d+) variables \((\d+) integer\), (\d+) nonzeros",line)
            if m: p=tuple(map(int,m.groups()))
            m=re.match(r"Papilo presolve time: ([\d.]+)",line)
            if m: t=float(m.group(1))
    pap[name]=(o,p,t)
core={}
for line in open(N):
    if not line.startswith("PSC_SWEEP"): continue
    d=dict(kv.split("=",1) for kv in line.split()[1:] if "=" in kv)
    core[d["model"].replace(".mps","")]=d
opt={}
for d in ["benchmark_162f5633e_0","benchmark_1f80ca1d9_3","benchmark_1f80ca1d9_0"]:
    for f in glob.glob(f"{B}/{d}/final_result_*.csv"):
        for r in csv.reader(open(f)):
            if r and r[0].endswith(".mps"):
                opt.setdefault(r[0][:-4],[]).append(int(float(r[7])))
rows=[]
tot=dict(o=0,p=0,c=0); nboth=0; miss=[]
for k,(o,p,t) in sorted(pap.items()):
    if k not in core or o is None: miss.append(k); continue
    c=core[k]
    if p is None: p=(o[0],o[1],o[2],o[3])
    cn=int(c["red_nnz"]); nboth+=1
    tot["o"]+=o[3]; tot["p"]+=p[3]; tot["c"]+=cn
    rows.append((k,o[3],p[3],cn,p[0],int(c["red_rows"]),p[1],int(c["red_cols"]),t,opt.get(k,[])))
print("instances",nboth,"missing",miss[:10])
print("nnz orig %d papilo %d (%.1f%% removed) core %d (%.1f%% removed)"%(tot["o"],tot["p"],100*(1-tot["p"]/tot["o"]),tot["c"],100*(1-tot["c"]/tot["o"])))
import math
def gm(v): return math.exp(sum(math.log(max(x,1e-9)) for x in v)/len(v))
print("geomean remaining share: papilo %.3f core %.3f"%(gm([r[2]/max(r[1],1) for r in rows]),gm([r[3]/max(r[1],1) for r in rows])))
print("papilo time: sum %.1f s, max %.1f, >5s: %d, >30s: %d"%(sum(r[8] or 0 for r in rows),max(r[8] or 0 for r in rows),sum(1 for r in rows if (r[8] or 0)>5),sum(1 for r in rows if (r[8] or 0)>30)))
better=[r for r in rows if r[2]<0.9*r[3]]
worse=[r for r in rows if r[3]<0.9*r[2]]
print("papilo removes >10%% more nnz than core on %d; core more on %d; within 10%% on %d"%(len(better),len(worse),len(rows)-len(better)-len(worse)))
if "-v" in sys.argv:
    print("%-34s %10s %10s %10s %8s %8s %8s %8s %6s opt"%("model","nnz","pap_nnz","core_nnz","pap_r","core_r","pap_c","core_c","t_pap"))
    for r in sorted(better,key=lambda r:r[2]/max(r[3],1))[:int(sys.argv[sys.argv.index("-v")+1])]:
        print("%-34s %10d %10d %10d %8d %8d %8d %8d %6.1f %s"%(r[0][:34],r[1],r[2],r[3],r[4],r[5],r[6],r[7],r[8] or 0,"".join(map(str,r[9]))))
