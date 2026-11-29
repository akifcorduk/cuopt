import json, sys, os
src, out = sys.argv[1], sys.argv[2]
keys = ["wrong_results", "other_defects", "other_paths", "open", "for_owner"]
def walk(o, path, found):
    if isinstance(o, dict):
        for k, v in o.items():
            if k in keys:
                found.append((path + "/" + k, v))
            else:
                walk(v, path + "/" + k, found)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            walk(v, path + "[%d]" % i, found)
for root, dirs, files in os.walk(src):
    for f in sorted(files):
        if not f.endswith(".json"): continue
        p = os.path.join(root, f)
        rel = os.path.relpath(p, src)
        try:
            d = json.load(open(p))
        except Exception as e:
            print("FAIL", rel, e); continue
        found = []
        walk(d, "", found)
        o = os.path.join(out, rel.replace("/", "__") + ".txt")
        with open(o, "w") as fh:
            fh.write("TOP KEYS: %s\n" % (list(d.keys()) if isinstance(d, dict) else type(d)))
            for path, v in found:
                fh.write("\n===== %s =====\n" % path)
                fh.write(json.dumps(v, indent=1, ensure_ascii=False))
                fh.write("\n")
        print(rel, len(found), os.path.getsize(o))
