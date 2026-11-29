import json
inf = float("inf")
MODELS = {}
def take(path, key, name):
    d = json.load(open(path))["wrong"][key]["spec"]
    MODELS[name] = {"note": "campaign %s #%s" % (path, key), "cols": [tuple(c) for c in d["cols"]],
                    "rows": [(r[0], r[1], {int(j): a for j, a in r[2].items()}) for r in d["rows"]]}
take("out/camp_11.json", "6554", "c11_6554")
take("out/camp_11.json", "1541", "c11_1541")
take("out/camp_12.json", "9596", "c12_9596")
take("out/camp_12.json", "9566", "c12_9566")
take("out/camp_11.json", "5114", "c11_5114")
