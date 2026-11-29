#!/usr/bin/env python3
"""vclassify.py <vbatch> <input file> <engine output> <control output>
The failing models of an attack run again under other option sets: which family is needed, and whether
the model fails with every family off (the oracle's own verdict at such sizes)."""
import subprocess, sys, collections, os
vb, inp, eng, ctl = sys.argv[1:5]
E = {l.split(' ', 1)[0]: l.rstrip('\n') for l in open(eng)}
C = {l.split(' ', 1)[0]: l.rstrip('\n') for l in open(ctl)}
I = {l.split(' ', 1)[0]: l.rstrip('\n') for l in open(inp)}
fail_e = [k for k, l in E.items() if ' FAIL ' in l]
fail_c = [k for k, l in C.items() if ' FAIL ' in l]
only_e = [k for k in fail_e if ' FAIL ' not in C[k]]
only_c = [k for k in fail_c if ' FAIL ' not in E[k]]
diff_status = [k for k in E if E[k].split(' || ')[0] != C[k].split(' || ')[0]]
print("models", len(E), "| with a row addition", sum(' add 0 ' not in l for l in E.values()), "| outside the class", sum(' outside ' in l for l in E.values()))
print("engine FAIL", len(fail_e), "| control FAIL", len(fail_c), "| FAIL in the engine only", len(only_e), "| FAIL in the control only", len(only_c),
      "| result line differs", len(diff_status))
def rerun(ids, spec, env=None):
    lines = []
    for k in ids:
        parts = I[k].split(' ', 2)
        lines.append("%s %s %s" % (parts[0], spec, parts[2]))
    e = dict(os.environ); e.update(env or {})
    out = subprocess.run([vb], input="\n".join(lines) + "\n", capture_output=True, text=True, env=e).stdout.splitlines()
    return {l.split(' ', 1)[0]: l for l in out}
specs = ["only=", "off=parallel_rows", "off=tightening", "off=doubleton", "off=propagation", "off=row_rules"]
both = [k for k in fail_e if k in set(fail_c)]
print("-- FAIL in both: the same models under other option sets (count still FAIL)")
res = {s: rerun(both, s) for s in specs}
for s in specs:
    print("   %-22s %d of %d" % (s, sum(' FAIL ' in l for l in res[s].values()), len(both)))
own = [k for k in both if ' FAIL ' in res["only="][k]]
rest = [k for k in both if k not in set(own)]
print("   fail with every family off (the oracle's own):", len(own), "| the rest:", len(rest))
cnt = collections.Counter()
for k in rest:
    need = tuple(s for s in specs[1:] if ' FAIL ' not in res[s][k])
    cnt[need] += 1
for need, n in cnt.most_common():
    print("     passes with", need if need else "(none of the single switches)", ":", n)
for k in rest[:5]:
    print("     e.g.", E[k][:160]); print("          ", I[k][:400])
print("-- FAIL in the engine only (the residue is needed):", len(only_e))
msg = collections.Counter(E[k].split(' | ')[1].split(' || ')[0] if ' | ' in E[k] else '?' for k in only_e)
for m, n in msg.most_common(12):
    print("   %5d x %s" % (n, m))
if only_e:
    r2 = {s: rerun(only_e, s) for s in specs}
    for s in specs:
        print("   %-22s still FAIL %d of %d" % (s, sum(' FAIL ' in l for l in r2[s].values()), len(only_e)))
    for k in only_e[:6]:
        print("   e.g.", E[k][:200]); print("        control:", C[k][:120]); print("        ", I[k][:600])
print("-- FAIL in the control only:", len(only_c))
for k in only_c[:6]:
    print("   e.g.", C[k][:200]); print("        engine:", E[k][:120]); print("        ", I[k][:600])
