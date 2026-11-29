"""dump_model.py <catalogue id substring> <out file>: a catalogue model in the format of inv_trace."""
import sys
sys.path.insert(0, '../repro/tools')
import catalogue as C
def f(v, lo):
    if v is None: return '-inf' if lo else 'inf'
    return float(v).hex()
for e in C.entries():
    if sys.argv[1] in e['id']:
        m = e['model']
        out = ['%d %d %s' % (len(m['rows']), len(m['cols']), float(m['offset']).hex())]
        for ent, lo, hi in m['rows']:
            out.append('%s %s %d %s' % (f(lo, 1), f(hi, 0), len(ent), ' '.join('%d %s' % (j, float(a).hex()) for j, a in sorted(ent.items()))))
        for lo, hi, isint, c in m['cols']:
            out.append('%s %s %s %d' % (f(lo, 1), f(hi, 0), float(c).hex(), 1 if isint else 0))
        open(sys.argv[2], 'w').write('\n'.join(out) + '\n')
        print(e['id'], '->', sys.argv[2]); break
