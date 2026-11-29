"""Verifier's sweeps (own code) on the 3-column model: the huge bound, row factors, the sign of the bound."""
import subprocess, sys
def run(text, opts):
    open('models/_sweep.txt', 'w').write(text)
    out = subprocess.run(['./build/vd', '--model', 'models/_sweep.txt', '--quiet'] + opts, capture_output=True, text=True).stdout
    v = [l for l in out.splitlines() if l.startswith('verdict')][0]
    return 'FAIL' if 'FAIL' in v else 'ok', out.splitlines()[0].split()[1]
def min3(U='3e19', f0=1, f1=1, a=(4, -4), b=(-1, -4, 3), side1=-2):
    v = [a[0]*f0, a[1]*f0, b[0]*f1, b[1]*f1, b[2]*f1]
    return ("nrows 2 ncols 3\nrow_start 0 2 5\ncol_index 0 2 0 1 2\nvalue %s\nrow_lower -inf %r\nrow_upper %r %r\n"
            "col_lower 0 0 -inf\ncol_upper 1 1 %s\ncost -1 0 0\ncol_type 1 1 0\noffset 0\n") % (' '.join(repr(float(x)) for x in v), float(side1*f1), 0.0, float(side1*f1), U)
print("A. upper bound U of the continuous column (row rules off | default)")
Us = ['1', '1e6', '1e12', '1e15', '1e17', '1e18', '3e18', '4e18', '5e18', '5.5e18', '6e18', '7e18', '8e18', '1e19', '2e19', '3e19', '3.3e19', '3.33e19', '3.34e19', '3.4e19', '4e19', '1e20', '1e22', 'inf']
for U in Us:
    print("   U = %-8s 3U = %-9.3g %s | %s" % (U, 3*float(U), run(min3(U), ['--off', 'row_rules'])[0], run(min3(U), [])[0]))
print("B. factor on row 1 (the equation), U = 3e19 (row rules off | default)")
for f in [1, 2, 3, 4, 5, 7, 8, 10, 100, 1000, 12345, 65537, 1000003, 2**20, 0.5, 0.25, 2**-10]:
    print("   f1 = %-9g %s | %s" % (f, run(min3(f1=f), ['--off', 'row_rules'])[0], run(min3(f1=f), [])[0]))
print("C. factor on row 0 (the inequality), U = 3e19 (row rules off | default)")
for f in [1, 2, 3, 4, 5, 7, 8, 10, 100, 1000, 12345, 65537, 1000003, 2**20, 0.5, 0.25, 2**-10]:
    print("   f0 = %-9g %s | %s" % (f, run(min3(f0=f), ['--off', 'row_rules'])[0], run(min3(f0=f), [])[0]))
print("D. coefficient m of the continuous column in the equation: -x0 - 4 x1 + m x2 = -2, U = 9e19 / m (row rules off | default)")
for m in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]:
    U = repr(9e19 / m)
    print("   m = %-3d %s | %s" % (m, run(min3(U=U, b=(-1, -4, m)), ['--off', 'row_rules'])[0], run(min3(U=U, b=(-1, -4, m)), [])[0]))
