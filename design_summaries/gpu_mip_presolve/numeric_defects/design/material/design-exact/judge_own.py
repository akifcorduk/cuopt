import json,sys
ms=sys.argv[1:]
reps={m:{it["id"]:it for it in json.load(open("judge/m%s.json"%m))} for m in ms}
for m in ms:
    wrong=[];tol=[];ex=[]
    for i,it in reps[m].items():
        for r in it["results"]:
            if r["set"].startswith("off_") or r["set"]=="primal": continue
            (wrong if r["verdict"]=="WRONG" else tol if r["verdict"]=="tol" else ex).append((i,r["set"],r["status"],r.get("reduced"),r.get("reduced_exact"), (r.get("worst_row_violation") or [None])[0]))
    print("mask",m,"own sets (default, seed, only_*): exact",len(ex),"tol",len(tol),"WRONG",len(wrong))
    if m!="0":
        for w in wrong: print("    WRONG",w)
        for w in tol: print("    tol",w)
