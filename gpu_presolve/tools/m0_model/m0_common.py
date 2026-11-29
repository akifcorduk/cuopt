# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers of the M0 time model (plain Python, no packages).

Every loader names the machine of the seconds it returns:
  V  = node viking-cr-194 (container 60e1dd75aaed, 28 CPUs of a shared Xeon Platinum 8480CL,
       one H200). Engine, HiGHS, device steps and device kernels of M0 were timed there.
  E  = node ipp2-0047 (EPYC 7413, 48 CPUs, quiet). Only ratios of host probes come from it.
  P  = a shared viking node with an H200 (28 CPUs allowed, load 26 to 42), stored state build.
Counts (rows, work, findings, sizes) are the same on every machine.
"""

import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
G = os.path.dirname(os.path.dirname(HERE))  # gpu_presolve
INP = os.path.join(G, "results", "gpu_s1_m0", "model", "inputs")
OUT = os.path.join(G, "results", "gpu_s1_m0", "model")

CLASSES = [
    "below 5e4",
    "5e4 to 1e5",
    "1e5 to 2e5",
    "2e5 to 1e6",
    "1e6 to 1e7",
    "from 1e7",
]
CASC = ("row_rules", "propagation", "tightening", "dual_fixing")
STRUCT = ("parallel_rows", "doubleton", "singleton_cols")
FAM7 = CASC + STRUCT
NOWORK = ("simple_probing", "dual_cols", "parallel_cols")
PARTS = ("state", "start", "storage", "finish", "hash")

SETS = {
    "bench240": dict(
        label="the 240",
        steps="steps_bench240.csv",
        times="time_bench240_instances.csv",
        stored="results/bench240/s1c_m1sw/release_all/summary.json",
        passes=5,
    ),
    "dev31": dict(
        label="the 31",
        steps="steps_dev31.csv",
        times="time_dev31_instances.csv",
        stored="results/stage1/host/s1c_m1sw/release_dev/summary.json",
        passes=5,
    ),
    "large9": dict(
        label="the nine",
        steps="steps_large9.csv",
        times="time_large9_instances.csv",
        stored="results/stage1/host/s1c_m1sw/release_large/summary.json",
        passes=2,
    ),
}


def cls(nnz):
    if nnz < 5e4:
        return CLASSES[0]
    if nnz < 1e5:
        return CLASSES[1]
    if nnz < 2e5:
        return CLASSES[2]
    if nnz < 1e6:
        return CLASSES[3]
    if nnz < 1e7:
        return CLASSES[4]
    return CLASSES[5]


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fnum(x, default=None):
    if x is None or x == "":
        return default
    return float(x)


def quantile(v, q):
    v = sorted(v)
    if not v:
        return float("nan")
    k = q * (len(v) - 1)
    i = int(k)
    j = min(i + 1, len(v) - 1)
    return v[i] + (v[j] - v[i]) * (k - i)


def median(v):
    return quantile(v, 0.5)


def solve(a, b):
    """Solve a x = b for a small square system by Gaussian elimination with pivoting."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(m[r][i]))
        m[i], m[p] = m[p], m[i]
        if abs(m[i][i]) < 1e-300:
            raise ValueError("singular system")
        for r in range(i + 1, n):
            f = m[r][i] / m[i][i]
            for k in range(i, n + 1):
                m[r][k] -= f * m[i][k]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (m[i][n] - sum(m[i][k] * x[k] for k in range(i + 1, n))) / m[i][
            i
        ]
    return x


def fit_relative(xs, ys, nonneg=True):
    """Least squares of the relative error: minimise sum ((x . c - y) / y)^2.

    xs: list of regressor tuples, ys: list of positive targets. With nonneg a regressor whose
    coefficient comes out negative is dropped (coefficient 0) and the fit is repeated.
    """
    k = len(xs[0])
    active = list(range(k))
    while True:
        a = [[0.0] * len(active) for _ in active]
        b = [0.0] * len(active)
        for x, y in zip(xs, ys):
            w = 1.0 / (y * y)
            for i, ii in enumerate(active):
                b[i] += w * x[ii] * y
                for j, jj in enumerate(active):
                    a[i][j] += w * x[ii] * x[jj]
        c = solve(a, b)
        if nonneg and any(v < 0 for v in c):
            worst = min(range(len(active)), key=lambda i: c[i])
            del active[worst]
            continue
        out = [0.0] * k
        for i, ii in enumerate(active):
            out[ii] = c[i]
        return out


def predict(c, x):
    return sum(ci * xi for ci, xi in zip(c, x))


def ratio_stats(meas, pred):
    """Quantiles of measured over predicted, and the ratio of the sums."""
    r = [m / p for m, p in zip(meas, pred) if p > 0]
    return dict(
        n=len(r),
        q10=quantile(r, 0.1),
        q25=quantile(r, 0.25),
        q50=quantile(r, 0.5),
        q75=quantile(r, 0.75),
        q90=quantile(r, 0.9),
        sum_ratio=sum(meas) / sum(pred),
        abs_err_median=median([abs(x - 1) for x in r]),
    )


def stored_summary(rel):
    with open(os.path.join(G, rel)) as f:
        d = json.load(f)
    return {x["name"]: x for x in d["instances"]}, d


def fmt(x, w=9, p=3):
    return ("%" + str(w) + "." + str(p) + "f") % x
