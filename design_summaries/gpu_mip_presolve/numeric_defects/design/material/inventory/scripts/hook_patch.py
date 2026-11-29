# Writes a copy of src/presolve.cpp of 897d43eb0 that calls inv_hook(name, st, ps, findings) after every step.
import re, sys
src, dst = sys.argv[1], sys.argv[2]
text = open(src).read()
decl = ("namespace gprs {\n"
        "void (*inv_hook)(const char*, const state_t&, const postsolve_t&, long long) = nullptr;\n"
        "}\n")
last = [m for m in re.finditer(r"^#include .*$", text, re.M)][-1]
text = text[: last.end()] + "\n\n" + decl + text[last.end():]
def after(text, needle, call, count=1):
    n = text.count(needle)
    if n != count:
        raise SystemExit("hook_patch: %d matches of %r, want %d" % (n, needle, count))
    return text.replace(needle, needle + call)
def hook(name, findings="-1"):
    return "\n    if (inv_hook) { inv_hook(%s, st, result.postsolve, %s); }" % (name, findings)
text = after(text, "rule_result_t r                  = family.run(st, budget, result.postsolve, opt);", hook("rule_name(rule)", "(long long)r.findings"))
text = after(text, "rule_result_t r = propagation.make_explicit(st, result.postsolve, opt);", hook('"make_explicit"', "(long long)r.findings"))
text = after(text, "bool feasible                    = start_step(st, result.postsolve);", hook('"start_step"'))
text = after(text, "    st.absorb_fixed_terms();", hook('"absorb_fixed_terms"'))
text = after(text, "      st.rebuild();\n      ++result.rebuilds;", hook('"rebuild"'))
open(dst, "w").write(text)
