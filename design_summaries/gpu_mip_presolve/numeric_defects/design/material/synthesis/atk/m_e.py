import json
MODELS = {}
def take(seed, key):
    d = json.load(open("out/camp_%d.json" % seed))["wrong"][str(key)]["spec"]
    MODELS["c%d_%d" % (seed, key)] = {"note": "campaign seed %d #%d" % (seed, key), "cols": [tuple(c) for c in d["cols"]],
                    "rows": [(r[0], r[1], {int(j): a for j, a in r[2].items()}) for r in d["rows"]]}
for s, k in [(22, 16263), (24, 2600), (21, 858), (22, 11586), (24, 3557), (24, 5298), (22, 5039), (11, 8625), (22, 447), (24, 6326), (22, 18978), (21, 818), (23, 1655), (12, 2086)]:
    take(s, k)
