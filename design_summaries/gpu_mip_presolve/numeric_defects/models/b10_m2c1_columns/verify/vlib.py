"""Verifier's helpers: the case file of vdriver, row / column permutations, runs."""
import subprocess, copy, os, re
HERE = os.path.dirname(os.path.abspath(__file__))
S = "7000268437029"
FAILING = ["--variant", S, "--draw", S]

class Case:
    def __init__(self, path=None):
        if path: self.read(path)
    def read(self, path):
        t = open(path).read().split()
        it = iter(t)
        self.nrows = int(next(it)); self.ncols = int(next(it))
        start = [int(next(it)) for _ in range(self.nrows + 1)]
        nnz = start[-1]
        idx = [int(next(it)) for _ in range(nnz)]
        val = [float(next(it)) for _ in range(nnz)]
        self.rows = [[(idx[e], val[e]) for e in range(start[i], start[i + 1])] for i in range(self.nrows)]
        self.row_lower = [float(next(it)) for _ in range(self.nrows)]
        self.row_upper = [float(next(it)) for _ in range(self.nrows)]
        self.col_lower = [float(next(it)) for _ in range(self.ncols)]
        self.col_upper = [float(next(it)) for _ in range(self.ncols)]
        self.cost = [float(next(it)) for _ in range(self.ncols)]
        self.col_type = [int(next(it)) for _ in range(self.ncols)]
        self.offset = float(next(it))
        self.row_scale = [float(next(it)) for _ in range(self.nrows)]
        self.col_scale = [float(next(it)) for _ in range(self.ncols)]
    def write(self, path):
        g = lambda v: " ".join(repr(float(x)) if x == x and abs(x) != float('inf') else ("inf" if x > 0 else "-inf") for x in v)
        start = [0]
        for r in self.rows: start.append(start[-1] + len(r))
        with open(path, "w") as f:
            f.write(f"{self.nrows} {self.ncols}\n")
            f.write(" ".join(map(str, start)) + "\n")
            f.write(" ".join(str(j) for r in self.rows for j, _ in r) + "\n")
            f.write(g([a for r in self.rows for _, a in r]) + "\n")
            for v in (self.row_lower, self.row_upper, self.col_lower, self.col_upper, self.cost): f.write(g(v) + "\n")
            f.write(" ".join(map(str, self.col_type)) + "\n")
            f.write(g([self.offset]) + "\n")
            f.write(g(self.row_scale) + "\n" + g(self.col_scale) + "\n")
    def copy(self): return copy.deepcopy(self)
    def permute_rows(self, order):       # new row k is old row order[k]
        c = self.copy()
        c.rows = [self.rows[i] for i in order]
        for name in ("row_lower", "row_upper", "row_scale"): setattr(c, name, [getattr(self, name)[i] for i in order])
        return c
    def permute_cols(self, order, sort_rows=True):       # new column k is old column order[k]
        c = self.copy()
        new_of = {old: new for new, old in enumerate(order)}
        c.rows = [[(new_of[j], a) for j, a in r] for r in self.rows]
        if sort_rows: c.rows = [sorted(r) for r in c.rows]
        for name in ("col_lower", "col_upper", "cost", "col_type", "col_scale"): setattr(c, name, [getattr(self, name)[j] for j in order])
        return c

def run(driver, case_or_args, options, tmp=None, full=False):
    if isinstance(case_or_args, Case):
        tmp = tmp or os.path.join(HERE, "models", f"_tmp_{os.getpid()}.txt")
        case_or_args.write(tmp)
        args = ["--model", tmp]
    else:
        args = list(case_or_args)
    p = subprocess.run([driver] + args + list(options) + ([] if full else ["--quiet"]), capture_output=True, text=True)
    out = p.stdout
    m = re.search(r"^RESULT (\S+) (\S+)$", out, re.M)
    status = m.group(1) if m else f"exit{p.returncode}"
    verdict = m.group(2) if m and len(m.groups()) > 1 else "?"
    orc = re.search(r"^ORACLE (.*)$", out, re.M)
    return status, verdict, (orc.group(1) if orc else p.stderr.strip()[-200:]), out
