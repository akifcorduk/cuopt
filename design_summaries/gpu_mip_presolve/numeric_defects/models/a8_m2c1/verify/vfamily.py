"""Verifier's family run (own code): the 2 by 2 form with the bound given, row 0 = a x0 - a x1 <= 0,
row 1 = -x0 + m x1 = m - 1, x1 in [(m-1)/m - delta, 1], through a driver with an environment."""
import subprocess, sys, os
from fractions import Fraction as F
def run(driver, env, text, opts):
    open('models/_fam.txt', 'w').write(text)
    e = dict(os.environ); e.update(env)
    out = subprocess.run([driver, '--model', 'models/_fam.txt', '--quiet'] + opts, capture_output=True, text=True, env=e).stdout
    v = [l for l in out.splitlines() if l.startswith('verdict')][0]
    return 'FAIL' if 'FAIL' in v else 'ok'
def model(a, m, delta=4.0679e-12):
    L = float(F(m - 1, m)) - delta
    return "nrows 2 ncols 2\nrow_start 0 2 4\ncol_index 0 1 0 1\nvalue %r %r -1 %d\nrow_lower -inf %d\nrow_upper 0 %d\ncol_lower 0 %r\ncol_upper 1 1\ncost -1 0\ncol_type 1 0\noffset 0\n" % (float(a), float(-a), m, m - 1, m - 1, L)
if __name__ == '__main__':
    runs = [("engine", './build/vd', {}), ("exact proto 128", './build/vd_px', {'GPRS_EXACT': '128'}), ("exact proto 200", './build/vd_px', {'GPRS_EXACT': '200'}),
            ("units proto 517 (M1)", './build/vd_pu', {'GPRS_NUM': '517'}), ("units proto 16", './build/vd_pu', {'GPRS_NUM': '16'}), ("units proto 2047", './build/vd_pu', {'GPRS_NUM': '2047'})]
    for label, afun in [("a = 4", lambda m: 4), ("a = m + 1", lambda m: m + 1), ("a = 4.5 m", lambda m: 4.5 * m), ("a = 1.1 m", lambda m: 1.1 * m)]:
        for name, drv, env in runs:
            for optname, opts in [("row rules off, parallel rows off", ['--off', 'row_rules', '--off', 'parallel_rows']), ("row rules off", ['--off', 'row_rules']), ("default", [])]:
                fails = [m for m in range(2, 61) if run(drv, env, model(afun(m), m), opts) == 'FAIL']
                print("%-10s %-22s %-34s lost: %2d of 59 %s" % (label, name, optname, len(fails), fails if len(fails) <= 12 else str(fails[:12]) + '...'))
