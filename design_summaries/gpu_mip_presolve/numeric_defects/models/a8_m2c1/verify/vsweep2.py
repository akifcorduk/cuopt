"""Verifier's sweeps, part 2 (own code)."""
import subprocess
from fractions import Fraction as F
def run(text, opts):
    open('models/_sweep.txt', 'w').write(text)
    out = subprocess.run(['./build/vd', '--model', 'models/_sweep.txt', '--quiet'] + opts, capture_output=True, text=True).stdout
    v = [l for l in out.splitlines() if l.startswith('verdict')][0]
    return 'FAIL' if 'FAIL' in v else 'ok'
def min3(U, f0=1, f1=1):
    v = [4*f0, -4*f0, -1*f1, -4*f1, 3*f1]
    return ("nrows 2 ncols 3\nrow_start 0 2 5\ncol_index 0 2 0 1 2\nvalue %s\nrow_lower -inf %r\nrow_upper 0 %r\n"
            "col_lower 0 0 -inf\ncol_upper 1 1 %r\ncost -1 0 0\ncol_type 1 1 0\noffset 0\n") % (' '.join(repr(float(x)) for x in v), float(-2*f1), float(-2*f1), U)
print("B'. factor f1 on the equation with U = 3e19 / f1, so that the term stays 9e19 (row rules off | default)")
for f in [1, 2, 3, 4, 5, 7, 8, 10, 100, 1000, 12345, 65537, 1000003, 2**20, 0.5, 0.25, 2**-10]:
    U = 3e19 / f
    print("   f1 = %-9g U = %-9.3g %s | %s" % (f, U, run(min3(U, f1=f), ['--off', 'row_rules']), run(min3(U, f1=f), [])))
print("C'. factor f0 < 1 on the inequality, with the parallel rows off as well (row rules off, parallel rows off | row rules off)")
for f in [0.5, 0.25, 2**-10, 0.75, 0.9]:
    print("   f0 = %-9g %s | %s" % (f, run(min3(3e19, f0=f), ['--off', 'row_rules', '--off', 'parallel_rows']), run(min3(3e19, f0=f), ['--off', 'row_rules'])))
print("E. mirrored column (y = -x2 with lower bound -3e19): 4 x0 + 4 y <= 0; -x0 - 4 x1 - 3 y = -2 (row rules off | default)")
t = "nrows 2 ncols 3\nrow_start 0 2 5\ncol_index 0 2 0 1 2\nvalue 4 4 -1 -4 -3\nrow_lower -inf -2\nrow_upper 0 -2\ncol_lower 0 0 -3e19\ncol_upper 1 1 inf\ncost -1 0 0\ncol_type 1 1 0\noffset 0\n"
print("   %s | %s" % (run(t, ['--off', 'row_rules']), run(t, [])))
print("F. the 2 by 2 form with the bound given: 4 x0 - 4 x1 <= 0; -x0 + m x1 = m - 1; x1 in [(m-1)/m - delta, 1]; delta = 4.0679e-12 (row rules off | default)")
fails = []
for m in range(2, 41):
    L = float(F(m - 1, m)) - 4.0679e-12
    t = "nrows 2 ncols 2\nrow_start 0 2 4\ncol_index 0 1 0 1\nvalue 4 -4 -1 %d\nrow_lower -inf %d\nrow_upper 0 %d\ncol_lower 0 %r\ncol_upper 1 1\ncost -1 0\ncol_type 1 0\noffset 0\n" % (m, m - 1, m - 1, L)
    a, b = run(t, ['--off', 'row_rules']), run(t, [])
    if a == 'FAIL' or b == 'FAIL': fails.append((m, a, b))
print("   m in 2..40: fail with the row rules off:", [m for m, a, b in fails if a == 'FAIL'], "; fail at the defaults:", [m for m, a, b in fails if b == 'FAIL'])
print("G. the 2 by 2 form, m = 3, delta swept (row rules off | default)")
for dlt in [0, 1e-16, 3.7e-16, 1e-15, 1e-14, 1e-13, 5e-13, 6e-13, 7e-13, 1e-12, 4.0679e-12, 1e-11, 3e-11, 5e-11, 5.5e-11, 6e-11, 1e-10, 1e-9, 1e-7, 1e-6, 1e-3]:
    L = float(F(2, 3)) - dlt
    t = "nrows 2 ncols 2\nrow_start 0 2 4\ncol_index 0 1 0 1\nvalue 4 -4 -1 3\nrow_lower -inf 2\nrow_upper 0 2\ncol_lower 0 %r\ncol_upper 1 1\ncost -1 0\ncol_type 1 0\noffset 0\n" % L
    print("   delta = %-9g %s | %s" % (dlt, run(t, ['--off', 'row_rules']), run(t, [])))
