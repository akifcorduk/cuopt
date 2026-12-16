#!/usr/bin/env python3
# Structure summary of an MPS file: rows by (type, length), columns by (bounds, cost sign, length),
# and a few sample rows of each of the most common row shapes.
import sys, collections

def read(path):
    rows = {}; order = []; cols = collections.OrderedDict(); cost = {}; rhs = {}; rng = {}
    lo = {}; up = {}; obj = None; sec = None
    for line in open(path):
        if not line.strip() or line[0] == '*':
            continue
        if line[0] != ' ' and line[0] != '\t':
            sec = line.split()[0]; continue
        t = line.split()
        if sec == 'ROWS':
            if t[0] == 'N':
                if obj is None: obj = t[1]
            else:
                rows[t[1]] = t[0]; order.append(t[1])
        elif sec == 'COLUMNS':
            if len(t) >= 3 and t[1] == "'MARKER'": continue
            c = t[0]; cols.setdefault(c, [])
            for i in range(1, len(t) - 1, 2):
                if t[i] == obj: cost[c] = float(t[i + 1])
                elif t[i] in rows: cols[c].append((t[i], float(t[i + 1])))
        elif sec == 'RHS':
            for i in range(1, len(t) - 1, 2): rhs[t[i]] = float(t[i + 1])
        elif sec == 'RANGES':
            for i in range(1, len(t) - 1, 2): rng[t[i]] = float(t[i + 1])
        elif sec == 'BOUNDS':
            k = t[0]; c = t[2] if len(t) > 2 else None
            v = float(t[3]) if len(t) > 3 else 0.0
            if k == 'UP':
                up[c] = v
                if v < 0 and c not in lo: lo[c] = float('-inf')
            elif k == 'LO': lo[c] = v
            elif k == 'FX': lo[c] = v; up[c] = v
            elif k == 'FR': lo[c] = float('-inf'); up[c] = float('inf')
            elif k == 'MI': lo[c] = float('-inf')
            elif k == 'PL': up[c] = float('inf')
            elif k == 'BV': lo[c] = 0.0; up[c] = 1.0
    return rows, order, cols, cost, rhs, rng, lo, up

def main():
    path = sys.argv[1]; nsample = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    rows, order, cols, cost, rhs, rng, lo, up = read(path)
    byrow = collections.defaultdict(list)
    for c, es in cols.items():
        for r, v in es: byrow[r].append((c, v))
    def ctype(c):
        l = lo.get(c, 0.0); u = up.get(c, float('inf'))
        if l == float('-inf') and u == float('inf'): b = 'free'
        elif l == u: b = 'fixed'
        elif l == float('-inf'): b = 'ub'
        elif u == float('inf'): b = 'lb0' if l == 0 else 'lb'
        else: b = 'box0' if l == 0 else 'box'
        k = cost.get(c, 0.0); s = '0' if k == 0 else ('+' if k > 0 else '-')
        return b + '/c' + s
    print('rows %d cols %d nnz %d' % (len(rows), len(cols), sum(len(e) for e in cols.values())))
    rs = collections.Counter(); sample = collections.defaultdict(list)
    for r in order:
        es = byrow.get(r, [])
        shape = (rows[r] + ('r' if r in rng else ''), len(es) if len(es) < 12 else '12+',
                 'rhs0' if rhs.get(r, 0.0) == 0 else 'rhs',
                 ' '.join(sorted(collections.Counter(ctype(c) for c, _ in es).keys())) if len(es) < 12 else '')
        rs[shape] += 1
        if len(sample[shape]) < nsample: sample[shape].append(r)
    print('row shapes (type, length, rhs, column kinds): count')
    for shape, n in rs.most_common(14):
        print('  ', shape, n)
        for r in sample[shape]:
            es = byrow.get(r, [])
            print('      %s rhs %g: %s' % (r, rhs.get(r, 0.0),
                  ' '.join('%+g*%s[%s,len%d]' % (v, c, ctype(c), len(cols[c])) for c, v in es[:8])))
    cs = collections.Counter()
    for c, es in cols.items():
        cs[(ctype(c), len(es) if len(es) < 12 else '12+')] += 1
    print('column shapes (bounds/cost sign, length): count')
    for shape, n in cs.most_common(14): print('  ', shape, n)

main()
