"""Count the wrong engines (check/make_mutants.py of the 897 tree) whose text
anchors are still found exactly once in each prototype tree's src."""
import importlib.util, sys
from pathlib import Path
base = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("mm", base / "check" / "make_mutants.py")
mm = importlib.util.module_from_spec(spec); spec.loader.exec_module(mm)
M = mm.MUTANTS
print("mutants in the 897 tree:", len(M))
byfile = {}
for name, edits in M.items():
    for file, old, new in ([edits] if isinstance(edits, tuple) else edits):
        byfile.setdefault(file, set()).add(name)
print("mutants by file:", {k: len(v) for k, v in sorted(byfile.items())})
for label, tree in [a.split("=", 1) for a in sys.argv[2:]]:
    src = Path(tree) / "src"
    broken = []
    for name, edits in M.items():
        for file, old, new in ([edits] if isinstance(edits, tuple) else edits):
            text = (src / file).read_text()
            if text.count(old) != 1:
                broken.append((name, file, text.count(old)))
                break
    print("==", label, "broken anchors:", len(broken), "of", len(M))
    files = {}
    for n, f, c in broken:
        files.setdefault(f, []).append(n)
    for f, ns in sorted(files.items()):
        print("   ", f, len(ns), ", ".join(ns[:12]) + (" ..." if len(ns) > 12 else ""))
