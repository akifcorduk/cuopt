"""seeds.py <driver> <out prefix> <profile:seed> ...: campaign seeds (generator of the prototype
tree, which is that of 897d43eb0) through the judge, at the defaults and at the seed's options."""
import os, sys
sys.path.insert(0, os.environ["REPRO_TOOLS"])
import catalogue as C, judge as J
driver, prefix, items = sys.argv[1], sys.argv[2], sys.argv[3:]
def models():
    out = []
    for it in items:
        profile, seed = it.split(":")
        m = C.gen(driver, "s", profile, int(seed), [])[0]
        out.append({"id": "%s %s" % (profile, seed), "cls": "S", "model": m, "own": ["O seed variant %s" % seed], "points": [], "note": ""})
    return out
C.entries = lambda with_extra=True: models()
sys.argv = [sys.argv[0], driver, prefix]
J.main()
