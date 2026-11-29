#!/usr/bin/env python3
"""split_patch.py <patch> <out> : the patch without the section of rules_parallel_rows.cpp."""
import sys, re
src = open(sys.argv[1]).read()
parts = re.split(r"(?m)^(?=diff -ru)", src)
keep = [p for p in parts if p.strip() and "rules_parallel_rows.cpp" not in p.split("\n", 1)[0]]
open(sys.argv[2], "w").write("".join(keep))
print("sections", len([p for p in parts if p.strip()]), "kept", len(keep))
