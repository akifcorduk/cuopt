#!/usr/bin/env python3
"""vextract.py <vbatch input file> <id> <out model file> [comment]: one attack model as a model file."""
import sys
l = [x for x in open(sys.argv[1]) if x.startswith(sys.argv[2] + ' ')][0].split(' ', 2)[2].split()
nr, nc = int(l[0]), int(l[1]); at = 3
out = ["%d %d %s" % (nr, nc, l[2])]
for i in range(nr):
    n = int(l[at + 2]); out.append(" ".join(l[at:at + 3 + 2 * n])); at += 3 + 2 * n
for j in range(nc):
    out.append(" ".join(l[at:at + 4])); at += 4
head = "# %s\n" % sys.argv[4] if len(sys.argv) > 4 else ""
open(sys.argv[3], 'w').write(head + "\n".join(out) + "\n")
open(sys.argv[3].replace('.txt', '.nocomment.txt'), 'w').write("\n".join(out) + "\n")
print("\n".join(out))
