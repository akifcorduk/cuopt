"""Verifier's order check (own code): every row order and column order of a model through my driver."""
import itertools, subprocess, sys, collections
def load(path):
    kv = {}; key = None
    for line in open(path):
        if line.startswith('#'): continue
        for t in line.split():
            if t[0].isalpha() and t != 'inf':
                key = t; kv[key] = []
            else:
                kv[key].append(t)
    return kv
def rows_of(kv):
    rs = list(map(int, kv['row_start'])); out = []
    for i in range(int(kv['nrows'][0])):
        out.append(([(int(kv['col_index'][e]), kv['value'][e]) for e in range(rs[i], rs[i+1])], kv['row_lower'][i], kv['row_upper'][i]))
    return out
def write(path, kv, rperm, cperm):
    # rperm[newrow] = oldrow ; cperm[newcol] = oldcol
    rows = rows_of(kv); n = int(kv['ncols'][0]); inv = {old: new for new, old in enumerate(cperm)}
    new_rows = []
    for old in rperm:
        ent, lo, hi = rows[old]
        new_rows.append((sorted((inv[j], v) for j, v in ent), lo, hi))
    with open(path, 'w') as f:
        f.write('nrows %d ncols %d\nrow_start' % (len(new_rows), n))
        k = 0; f.write(' 0')
        for ent, lo, hi in new_rows:
            k += len(ent); f.write(' %d' % k)
        f.write('\ncol_index ' + ' '.join(str(j) for ent, lo, hi in new_rows for j, v in ent))
        f.write('\nvalue ' + ' '.join(v for ent, lo, hi in new_rows for j, v in ent))
        f.write('\nrow_lower ' + ' '.join(lo for ent, lo, hi in new_rows))
        f.write('\nrow_upper ' + ' '.join(hi for ent, lo, hi in new_rows))
        for key in ('col_lower', 'col_upper', 'cost', 'col_type'):
            f.write('\n' + key + ' ' + ' '.join(kv[key][old] for old in cperm))
        f.write('\noffset %s\n' % kv['offset'][0])
model, driver = sys.argv[1], sys.argv[2]
optsets = [a.split() for a in sys.argv[3:]]
kv = load(model)
nr, nc = int(kv['nrows'][0]), int(kv['ncols'][0])
for opts in optsets:
    res = collections.Counter(); fails = []
    for rp in itertools.permutations(range(nr)):
        for cp in itertools.permutations(range(nc)):
            write('models/_perm.txt', kv, rp, cp)
            out = subprocess.run([driver, '--model', 'models/_perm.txt', '--quiet'] + opts, capture_output=True, text=True).stdout
            v = [l for l in out.splitlines() if l.startswith('verdict')][0]
            st = out.splitlines()[0].split()[1]
            res[(st, v[:60])] += 1
            if 'FAIL' in v: fails.append((rp, cp))
    print('options', ' '.join(opts) or '(default)', ':', nr and len(list(itertools.permutations(range(nr)))) * len(list(itertools.permutations(range(nc)))), 'orders')
    for k, n in sorted(res.items(), key=lambda t: -t[1]):
        print('   %4d x %s | %s' % (n, k[0], k[1]))
    if fails and len(fails) < 400:
        print('   failing: rows', sorted(set(r for r, c in fails)), '; column orders', len(set(c for r, c in fails)))
