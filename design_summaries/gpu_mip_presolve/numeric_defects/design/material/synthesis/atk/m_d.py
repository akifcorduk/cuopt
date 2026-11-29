import json
MODELS = {}
def take(path, key, name):
    d = json.load(open(path))["wrong"][key]["spec"]
    MODELS[name] = {"note": "campaign %s #%s" % (path, key), "cols": [tuple(c) for c in d["cols"]],
                    "rows": [(r[0], r[1], {int(j): a for j, a in r[2].items()}) for r in d["rows"]]}
take("out/camp_11.json", "1089", "c11_1089")
take("out/camp_11.json", "6442", "c11_6442")
take("out/camp_11.json", "6069", "c11_6069")
take("out/camp_12.json", "196", "c12_196")
take("out/camp_11.json", "480", "c11_480")
take("out/camp_11.json", "156", "c11_156")
