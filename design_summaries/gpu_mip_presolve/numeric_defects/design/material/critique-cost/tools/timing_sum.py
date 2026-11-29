import json, sys, statistics
names = ["base","ledger_off","ledger_on","exact_off","exact_1279","exact_1535","units_off","units_on"]
T = {}
for n in names:
    runs = [json.load(open("out/time/%s_%d.json" % (n, p))) for p in (1,2,3)]
    T[n] = {k: min(r[k]["seconds"] for r in runs) for k in runs[0]}
    T[n+"_sums"] = [sum(r[k]["seconds"] for k in r) for r in runs]
base = T["base"]
print("%-12s %8s %8s %7s   %s" % ("config","sum(min)","ratio","median","sums of the three passes"))
for n in names:
    s = sum(T[n].values())
    big = [k for k in base if base[k] > 0.01]
    med = statistics.median(T[n][k]/base[k] for k in big)
    worst = sorted(((T[n][k]/base[k], k) for k in big), reverse=True)[:3]
    print("%-12s %8.3f %8.3f %7.3f   %s   worst %s" % (n, s, s/sum(base.values()), med, ["%.2f" % x for x in T[n+"_sums"]], [(round(a,2),b) for a,b in worst]))
print("instances above 0.01 s:", len(big))
