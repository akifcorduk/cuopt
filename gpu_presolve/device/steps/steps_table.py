# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tables of the device steps (Stage 1 GPU plan, milestone M0, AM-33 (a)).

Reads the JSON files that step_bench wrote for the step files of one node
and prints: the bit comparison per form; one line per step with the host
and device times; the fixed cost of a step per form and size class (steps
with little work); the cost per listed entry on the host and on the device
(steps with much work) and the break-even work; which form of a propagation
step is the fastest against the integer comparison of rule H6; the parts of
a step; the fold; the hand-over per size class; the fixed-cost mocks.

Seconds are the smallest of the repetitions of a step unless a column says
median. All seconds of one table are of the node named in its files.

    steps_table.py <dir with *.json> [--csv <file>] [--small 2000] [--large 100000]
"""

import argparse
import glob
import json
import os
import statistics

CLASSES = [
    (0, 5e4, "below 5e4"),
    (5e4, 1e5, "5e4 to 1e5"),
    (1e5, 2e5, "1e5 to 2e5"),
    (2e5, 1e6, "2e5 to 1e6"),
    (1e6, 1e7, "1e6 to 1e7"),
    (1e7, 1e30, "from 1e7"),
]
PROP_FORMS = ["prop_cols", "prop_sweep", "prop_rows"]
ROWS_FORMS = ["rows_cols", "rows_sweep"]
# The same forms with one launch for a short list (step_bench --small-lines).
ONE_FORMS = [f + "/one" for f in ROWS_FORMS + PROP_FORMS]


def size_class(slots):
    """Name of the size class of an instance with that many nonzeros."""
    for low, high, name in CLASSES:
        if low <= slots < high:
            return name
    return "?"


def work(d):
    """Work units of a step: 8 per visited row plus its live entries (section 4 of the plan)."""
    return 8 * d["listed_live"] + d["listed_entries"]


def us(seconds):
    """Seconds as microseconds with one decimal."""
    return "%.1f" % (1e6 * seconds)


def med(values):
    """Median, or nan for no values."""
    return statistics.median(values) if values else float("nan")


def load(directory, fresh=False):
    """Step results of a directory, sorted by size and step.

    With fresh, the runs on states whose activities were summed from scratch
    (step_bench --fresh, files *.fresh.json); without, the others.
    """
    steps = []
    for path in sorted(glob.glob(os.path.join(directory, "*.json"))):
        if path.endswith(".fresh.json") != fresh:
            continue
        try:
            with open(path) as f:
                d = json.load(f)
        except (OSError, ValueError):
            continue
        if "forms" not in d:
            continue
        d["file"] = os.path.basename(path)[: -len(".json")]
        d["dev"] = {
            f["form"]: f for f in d["forms"] if f["executor"] == "device"
        }
        steps.append(d)
    steps.sort(
        key=lambda d: (
            d["slots"],
            d["instance"],
            d["family"],
            d["call"],
            d["step"],
        )
    )
    return steps


def step_seconds(form):
    """Smallest and median seconds of the device step of a form."""
    s = form.get("seconds")
    if not s:
        return None, None
    return s["step"]["smallest"], s["step"]["median"]


def table_equality(steps):
    """Bit comparison per form."""
    print(
        "A. Bit comparison of the device step with the host step (arrays and values per step file)"
    )
    print(
        "%-14s %6s %10s %10s %8s %s"
        % (
            "form",
            "steps",
            "compared",
            "differing",
            "refresh",
            "steps with a difference",
        )
    )
    for form in ROWS_FORMS + PROP_FORMS + ONE_FORMS:
        n = compared = differing = refresh = 0
        bad = []
        for d in steps:
            f = d["dev"].get(form)
            if not f:
                continue
            n += 1
            compared += f["compared"]
            differing += f["differing"]
            refresh += f["status"]["refresh"] > 0
            if f["differing"]:
                names = [c["name"] for c in f["checks"] if c.get("differ")]
                bad.append("%s (%s)" % (d["file"], "; ".join(names[:3])))
        print(
            "%-14s %6d %10d %10d %8d %s"
            % (form, n, compared, differing, refresh, ", ".join(bad[:6]))
        )
    replay = sum(d["replay_differs"] for d in steps)
    dead = 0
    for d in steps:
        for f in d["dev"].values():
            for c in f["checks"]:
                if c["name"].startswith(
                    "row list masks that differ on dead rows"
                ):
                    dead = max(dead, c["value"])
    print(
        "replay of the host step against its step file: %d values differ over %d files"
        % (replay, len(steps))
    )
    print(
        "largest number of dead rows whose list mask differs from the host's in one step: %d"
        % dead
    )
    nodes = sorted(
        {"%s (%s)" % (d["host"], d["device"].split(",")[0]) for d in steps}
    )
    loads = [float(d["load"].split()[0]) for d in steps if d["load"]]
    print(
        "node: %s; load during the runs %.1f to %.1f"
        % ("; ".join(nodes), min(loads), max(loads))
    )
    print()


def table_steps(steps, csv_path):
    """One line per step."""
    header = (
        "instance,family,call,step,nonzeros,class,rows,cols,listed,live,entries,touched_entries,"
        "candidates,findings,marked_rows,host_us,host_median_us,host_call_us,"
        + ",".join(
            "%s_us,%s_median_us" % (f, f) for f in ROWS_FORMS + PROP_FORMS
        )
        + ",fold_us,launches,differing"
    )
    lines = [header]
    print(
        "B. Steps (microseconds, smallest of the repetitions; host = FIND + APPLY of the batch prototype)"
    )
    print(
        "%-28s %-4s %9s %9s %10s %8s %9s | %9s %9s %9s %9s %9s | %8s"
        % (
            "step",
            "fam",
            "nonzeros",
            "listed",
            "entries",
            "findings",
            "host",
            "cols",
            "sweep",
            "rows",
            "r_cols",
            "r_sweep",
            "fold",
        )
    )
    for d in steps:
        dev = d["dev"]
        any_form = next(iter(dev.values())) if dev else None
        st = any_form["status"] if any_form else {}
        cols = dev.get("prop_cols") or dev.get("rows_cols")
        touched = cols["status"]["touched_entries"] if cols else 0
        marked = sum(st.get("dirty_class", []))
        host = d["host_seconds"]["find_apply"]
        cells = []
        csv_cells = []
        for form in ROWS_FORMS + PROP_FORMS:
            s, m = step_seconds(dev[form]) if form in dev else (None, None)
            cells.append(us(s) if s is not None else "-")
            csv_cells += [
                "%.3f" % (1e6 * s) if s is not None else "",
                "%.3f" % (1e6 * m) if m is not None else "",
            ]
        fold = min(
            [
                f["seconds"]["fold"]["smallest"]
                for f in dev.values()
                if f.get("seconds")
            ]
            or [float("nan")]
        )
        launches = "/".join(
            str(f["seconds"]["launches"])
            for f in dev.values()
            if f.get("seconds")
        )
        differing = sum(f["differing"] for f in dev.values())
        name = "%s.%s.c%d.s%d" % (
            d["instance"][:16],
            d["family"],
            d["call"],
            d["step"],
        )
        print(
            "%-28s %-4s %9d %9d %10d %8d %9s | %9s %9s %9s %9s %9s | %8s"
            % (
                name,
                d["family"],
                d["slots"],
                d["listed"],
                d["listed_entries"],
                d["host_result"]["findings"],
                us(host["smallest"]),
                cells[2],
                cells[3],
                cells[4],
                cells[0],
                cells[1],
                us(fold),
            )
        )
        lines.append(
            ",".join(
                [
                    d["instance"],
                    d["family"],
                    str(d["call"]),
                    str(d["step"]),
                    str(d["slots"]),
                    size_class(d["slots"]),
                    str(d["nrows"]),
                    str(d["ncols"]),
                    str(d["listed"]),
                    str(d["listed_live"]),
                    str(d["listed_entries"]),
                    str(touched),
                    str(st.get("candidates", 0)),
                    str(d["host_result"]["findings"]),
                    str(marked),
                    "%.3f" % (1e6 * host["smallest"]),
                    "%.3f" % (1e6 * host["median"]),
                    "%.3f" % (1e6 * d["host_seconds"]["call"]["smallest"]),
                ]
                + csv_cells
                + ["%.3f" % (1e6 * fold), launches, str(differing)]
            )
        )
    print()
    if csv_path:
        with open(csv_path, "w") as f:
            f.write("\n".join(lines) + "\n")


def table_fixed(steps, small):
    """Fixed cost: steps with little work, per form and size class."""
    print(
        "C. Fixed cost of a device step: steps with at most %d listed entries (microseconds)"
        % small
    )
    print(
        "%-14s %-12s %5s %9s %9s %9s %9s | %9s %9s"
        % (
            "form",
            "class",
            "steps",
            "smallest",
            "median",
            "largest",
            "med.of.med",
            "host.med",
            "fold.med",
        )
    )
    for form in ROWS_FORMS + PROP_FORMS:
        for _, _, name in CLASSES:
            rows = [
                d
                for d in steps
                if size_class(d["slots"]) == name
                and form in d["dev"]
                and d["listed_entries"] <= small
                and d["dev"][form].get("seconds")
            ]
            if not rows:
                continue
            t = [step_seconds(d["dev"][form])[0] for d in rows]
            tm = [step_seconds(d["dev"][form])[1] for d in rows]
            host = [d["host_seconds"]["find_apply"]["smallest"] for d in rows]
            fold = [
                d["dev"][form]["seconds"]["fold"]["smallest"] for d in rows
            ]
            print(
                "%-14s %-12s %5d %9s %9s %9s %9s | %9s %9s"
                % (
                    form,
                    name,
                    len(rows),
                    us(min(t)),
                    us(med(t)),
                    us(max(t)),
                    us(med(tm)),
                    us(med(host)),
                    us(med(fold)),
                )
            )
    print()


def table_unit(steps, large):
    """Cost per work unit: steps with much work."""
    print(
        "D. Cost per work unit (8 per visited row + its live entries): steps with at least %d units"
        % large
    )
    print(
        "   (nanoseconds per unit; the whole step with its fixed cost divided by its work)"
    )
    print(
        "%-14s %-12s %5s | %9s %9s %9s | %9s %9s %9s | %9s"
        % (
            "form",
            "class",
            "steps",
            "dev.min",
            "dev.med",
            "dev.max",
            "host.min",
            "host.med",
            "host.max",
            "host/dev",
        )
    )
    for form in ROWS_FORMS + PROP_FORMS:
        for _, _, name in CLASSES:
            rows = [
                d
                for d in steps
                if size_class(d["slots"]) == name
                and form in d["dev"]
                and work(d) >= large
                and d["dev"][form].get("seconds")
            ]
            if not rows:
                continue
            dev = [
                1e9 * step_seconds(d["dev"][form])[0] / work(d) for d in rows
            ]
            host = [
                1e9 * d["host_seconds"]["find_apply"]["smallest"] / work(d)
                for d in rows
            ]
            ratio = [h / v for h, v in zip(host, dev)]
            print(
                "%-14s %-12s %5d | %9.3f %9.3f %9.3f | %9.3f %9.3f %9.3f | %9.1f"
                % (
                    form,
                    name,
                    len(rows),
                    min(dev),
                    med(dev),
                    max(dev),
                    min(host),
                    med(host),
                    max(host),
                    med(ratio),
                )
            )
    print()


def table_rows_per_row(steps, large):
    """Row rules: cost per visited row (the class of most rows needs no scan)."""
    print(
        "D2. Row rules, cost per visited row: steps with at least %d visited rows (nanoseconds per row)"
        % large
    )
    print(
        "%-14s %-12s %5s | %9s %9s %9s | %9s %9s %9s | %9s"
        % (
            "form",
            "class",
            "steps",
            "dev.min",
            "dev.med",
            "dev.max",
            "host.min",
            "host.med",
            "host.max",
            "host/dev",
        )
    )
    for form in ROWS_FORMS:
        for _, _, name in CLASSES:
            rows = [
                d
                for d in steps
                if size_class(d["slots"]) == name
                and form in d["dev"]
                and d["listed_live"] >= large
                and d["dev"][form].get("seconds")
            ]
            if not rows:
                continue
            dev = [
                1e9 * step_seconds(d["dev"][form])[0] / d["listed_live"]
                for d in rows
            ]
            host = [
                1e9
                * d["host_seconds"]["find_apply"]["smallest"]
                / d["listed_live"]
                for d in rows
            ]
            ratio = [h / v for h, v in zip(host, dev)]
            print(
                "%-14s %-12s %5d | %9.2f %9.2f %9.2f | %9.2f %9.2f %9.2f | %9.1f"
                % (
                    form,
                    name,
                    len(rows),
                    min(dev),
                    med(dev),
                    max(dev),
                    min(host),
                    med(host),
                    max(host),
                    med(ratio),
                )
            )
    print()


def break_even_values(steps):
    """Per (form, class): steps, a, mark, b, b.max, h of the line t = a + b * work."""
    out = {}
    for form in ROWS_FORMS + PROP_FORMS + ONE_FORMS:
        every = [
            step_seconds(d["dev"][form])[0]
            for d in steps
            if form in d["dev"]
            and d["dev"][form].get("seconds")
            and work(d) <= 2000
        ]
        for _, _, name in CLASSES:
            rows = [
                d
                for d in steps
                if size_class(d["slots"]) == name
                and form in d["dev"]
                and d["dev"][form].get("seconds")
            ]
            if len(rows) < 2:
                continue
            small = [
                step_seconds(d["dev"][form])[0]
                for d in rows
                if work(d) <= 2000
            ]
            big = [d for d in rows if work(d) > 20000]
            mark = ""
            if small:
                a = med(small)
            elif every:
                a = med(every)
                mark = "*"
            else:
                a = None
            b = b_max = None
            if a is not None and big:
                slopes = [
                    (step_seconds(d["dev"][form])[0] - a) / work(d)
                    for d in big
                ]
                b = med(slopes)
                b_max = max(slopes)
            host = [
                d["host_seconds"]["find_apply"]["smallest"] / work(d)
                for d in big
            ]
            h = med(host) if host else None
            out[(form, name)] = (len(rows), a, mark, b, b_max, h)
    return out


def table_break_even(steps):
    """Per form and class: fixed cost, cost per unit, host cost per unit, break-even work."""
    print(
        "E. Fixed cost, cost per work unit and break-even work, per family form and size class"
    )
    print(
        "   device: t = a + b * work; a = median of the steps of the class with at most 2,000 units"
    )
    print(
        "   (of all classes when the class has none, marked *); b = median over the steps above"
    )
    print(
        "   20,000 units of (t - a) / work, b.max the largest; host: h = median of host seconds per"
    )
    print("   unit of the same steps; break-even work = a / (h - b)")
    print(
        "%-14s %-12s %5s %10s %12s %12s %12s %14s"
        % (
            "form",
            "class",
            "steps",
            "a (us)",
            "b (ns/unit)",
            "b.max",
            "h (ns/unit)",
            "break-even",
        )
    )
    for (form, name), (n, a, mark, b, b_max, h) in break_even_values(
        steps
    ).items():
        even = "-"
        if a is not None and b is not None and h is not None:
            even = "%.0f" % (a / (h - b)) if h > b else "never"
        print(
            "%-14s %-12s %5d %10s %12s %12s %12s %14s"
            % (
                form,
                name,
                n,
                (us(a) + mark) if a is not None else "-",
                "%.3f" % (1e9 * b) if b is not None else "-",
                "%.3f" % (1e9 * b_max) if b_max is not None else "-",
                "%.3f" % (1e9 * h) if h is not None else "-",
                even,
            )
        )
    print()


def table_passes(passes):
    """The values of table E in every pass: how far they move on a shared machine."""
    print(
        "K. Passes: the fixed cost a (us), the device cost b and the host cost h (ns per unit) of"
    )
    print(
        "   table E in each of %d passes over the same step files (smallest .. largest over the"
        % len(passes)
    )
    print(
        "   passes; a pass times the steps host, device, host, device, ... file by file)"
    )
    print(
        "%-14s %-12s %5s %19s %21s %21s"
        % ("form", "class", "steps", "a (us)", "b (ns/unit)", "h (ns/unit)")
    )
    values = [break_even_values(steps) for steps in passes]
    for key in values[0]:
        cells = []
        for index, scale, fmt in (
            (1, 1e6, "%.1f"),
            (3, 1e9, "%.3f"),
            (5, 1e9, "%.3f"),
        ):
            got = [
                v[key][index]
                for v in values
                if key in v and v[key][index] is not None
            ]
            if got:
                cells.append(
                    (fmt + " .. " + fmt) % (scale * min(got), scale * max(got))
                )
            else:
                cells.append("-")
        print(
            "%-14s %-12s %5d %19s %21s %21s"
            % (key[0], key[1], values[0][key][0], *cells)
        )
    picks = (
        ("host", lambda d: d["host_seconds"]["find_apply"]["smallest"]),
        (
            "device, prop_sweep",
            lambda d: step_seconds(d["dev"]["prop_sweep"])[0]
            if "prop_sweep" in d["dev"]
            else None,
        ),
        (
            "device, rows_cols",
            lambda d: step_seconds(d["dev"]["rows_cols"])[0]
            if "rows_cols" in d["dev"]
            else None,
        ),
    )
    for label, pick in picks:
        by_file = {}
        for steps in passes:
            for d in steps:
                t = pick(d)
                if t:
                    by_file.setdefault(d["file"], []).append(t)
        spread = sorted(
            max(times) / min(times) - 1
            for times in by_file.values()
            if len(times) == len(passes)
        )
        if spread:
            print(
                "smallest time of a step over the passes, largest over smallest less 1, %s: median %.1f%%, "
                "nine tenths of the steps within %.1f%%, largest %.1f%% (%d steps)"
                % (
                    label,
                    100 * med(spread),
                    100 * spread[int(0.9 * (len(spread) - 1))],
                    100 * spread[-1],
                    len(spread),
                )
            )
    print()


def table_h6(steps):
    """Which propagation form is the fastest, against the integer comparison of H6."""
    print(
        "F. Form of a propagation step (rule H6): the fastest form against the entries of the columns"
    )
    print(
        "   that the listed rows reach (touched) over the entries of the listed rows (listed)"
    )
    print(
        "%-28s %10s %10s %8s %9s %9s %9s  %s"
        % (
            "step",
            "listed",
            "touched",
            "t/l",
            "cols",
            "sweep",
            "rows",
            "fastest",
        )
    )
    wins = {}
    points = []
    for d in steps:
        if d["family"] != "prop":
            continue
        dev = d["dev"]
        if not all(f in dev and dev[f].get("seconds") for f in PROP_FORMS):
            continue
        t = {f: step_seconds(dev[f])[0] for f in PROP_FORMS}
        best = min(t, key=t.get)
        listed = d["listed_entries"]
        touched = dev["prop_cols"]["status"]["touched_entries"]
        ratio = touched / listed if listed else float("inf")
        wins[best] = wins.get(best, 0) + 1
        points.append(
            (
                ratio,
                t["prop_rows"] < t["prop_cols"],
                listed,
                touched,
                d["slots"],
            )
        )
        name = "%s.c%d.s%d" % (d["instance"][:18], d["call"], d["step"])
        print(
            "%-28s %10d %10d %8.2f %9s %9s %9s  %s"
            % (
                name,
                listed,
                touched,
                ratio,
                us(t["prop_cols"]),
                us(t["prop_sweep"]),
                us(t["prop_rows"]),
                best,
            )
        )
    print(
        "fastest form, steps: %s"
        % ", ".join("%s %d" % kv for kv in sorted(wins.items()))
    )
    # The factor k of the rule 'row-driven when touched > k * listed' with the fewest wrong steps.
    best_k, best_wrong = None, None
    for k in sorted({p[0] for p in points} | {0.5, 1, 2, 4, 8, 16, 32, 64}):
        wrong = sum((p[0] > k) != p[1] for p in points)
        if best_wrong is None or wrong < best_wrong:
            best_k, best_wrong = k, wrong
    if points:
        print(
            "rows faster than cols on %d of %d steps; the rule 'row-driven when touched > k * listed' "
            "is wrong on the fewest steps (%d) for k = %.2f"
            % (sum(p[1] for p in points), len(points), best_wrong, best_k)
        )
    print()


def solve(matrix, rhs):
    """Solution of a small linear system by elimination; None when it is singular."""
    n = len(rhs)
    a = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-300:
            return None
        a[col], a[pivot] = a[pivot], a[col]
        for r in range(n):
            if r != col:
                factor = a[r][col] / a[col][col]
                for k in range(col, n + 1):
                    a[r][k] -= factor * a[col][k]
    return [a[i][n] / a[i][i] for i in range(n)]


def relative_fit(rows):
    """Least squares in relative terms of t = sum c_k * x_k over rows of (xs, t)."""
    n = len(rows[0][0])
    matrix = [[0.0] * n for _ in range(n)]
    rhs = [0.0] * n
    for xs, t in rows:
        w = 1.0 / (t * t)
        for i in range(n):
            rhs[i] += w * xs[i] * t
            for k in range(n):
                matrix[i][k] += w * xs[i] * xs[k]
    return solve(matrix, rhs)


def table_form_rule(steps):
    """Cost lines of the three propagation forms in integers of the step, and the rule they give."""
    print(
        "F2. Propagation forms as lines in integers that the driver knows before the step"
    )
    print(
        "    sweep: t = a + c1 * (rows + columns + nonzeros of the model) + c2 * listed entries"
    )
    print(
        "    cols:  t = a + c1 * (rows + columns of the model) + c2 * listed + c3 * touched entries"
    )
    print(
        "    rows:  t = a + c1 * (rows + columns of the model) + c2 * listed entries"
    )
    print(
        "    (least squares of the relative error over the steps; listed: entries of the listed rows;"
    )
    print("    touched: slots of the columns that the listed rows reach)")
    data = []
    for d in steps:
        dev = d["dev"]
        if d["family"] != "prop" or not all(
            f in dev and dev[f].get("seconds") for f in PROP_FORMS
        ):
            continue
        t = {f: step_seconds(dev[f])[0] for f in PROP_FORMS}
        lines = d["nrows"] + d["ncols"]
        listed = d["listed_entries"]
        touched = dev["prop_cols"]["status"]["touched_entries"]
        data.append((d, t, lines, lines + d["slots"], listed, touched))
    if len(data) < 8:
        print("    too few steps")
        print()
        return
    fits = {
        "prop_sweep": relative_fit(
            [((1.0, x[3], x[4]), x[1]["prop_sweep"]) for x in data]
        ),
        "prop_cols": relative_fit(
            [((1.0, x[2], x[4], x[5]), x[1]["prop_cols"]) for x in data]
        ),
        "prop_rows": relative_fit(
            [((1.0, x[2], x[4]), x[1]["prop_rows"]) for x in data]
        ),
    }
    for form, c in fits.items():
        if c is None:
            print("    %-11s no fit" % form)
            continue
        text = "a = %.1f us" % (1e6 * c[0]) + "".join(
            ", c%d = %.4f ns" % (k, 1e9 * c[k]) for k in range(1, len(c))
        )
        errors = []
        for x in data:
            xs = {
                "prop_sweep": (1.0, x[3], x[4]),
                "prop_cols": (1.0, x[2], x[4], x[5]),
                "prop_rows": (1.0, x[2], x[4]),
            }[form]
            model = sum(ck * xk for ck, xk in zip(c, xs))
            errors.append(abs(model / x[1][form] - 1))
        errors.sort()
        print(
            "    %-11s %s; error of the line: median %.0f%%, nine tenths of the steps within %.0f%% (%d steps)"
            % (
                form,
                text,
                100 * med(errors),
                100 * errors[int(0.9 * (len(errors) - 1))],
                len(errors),
            )
        )
    if all(fits.values()):
        right = loss = best = 0.0
        count = 0
        for x in data:
            model = {
                "prop_sweep": sum(
                    c * v
                    for c, v in zip(fits["prop_sweep"], (1.0, x[3], x[4]))
                ),
                "prop_cols": sum(
                    c * v
                    for c, v in zip(fits["prop_cols"], (1.0, x[2], x[4], x[5]))
                ),
                "prop_rows": sum(
                    c * v for c, v in zip(fits["prop_rows"], (1.0, x[2], x[4]))
                ),
            }
            pick = min(model, key=model.get)
            fastest = min(x[1], key=x[1].get)
            count += pick == fastest
            right += x[1][pick]
            best += x[1][fastest]
            loss = max(loss, x[1][pick] / x[1][fastest])
        always = {f: sum(x[1][f] for x in data) for f in PROP_FORMS}
        print(
            "    the form with the smallest line is the fastest form on %d of %d steps; summed seconds of the"
            % (count, len(data))
        )
        print(
            "    steps: fastest form each %.6f, form of the rule %.6f (largest loss on one step %.2f times),"
            % (best, right, loss)
        )
        print(
            "    always sweep %.6f, always cols %.6f, always rows %.6f"
            % (always["prop_sweep"], always["prop_cols"], always["prop_rows"])
        )
    print()


def table_parts(steps):
    """Parts of a step, mean of the profile repetitions, median over steps, by class."""
    print(
        "G. Parts of a device step (microseconds; repetitions that wait for the device after each part;"
    )
    print(
        "   median over the steps of a class) and the number of launches and read-backs"
    )
    names = ["reset", "select", "find", "sort", "apply", "readback", "fold"]
    print(
        "%-14s %-12s %5s " % ("form", "class", "steps")
        + " ".join("%9s" % n for n in names)
        + "  launches read-backs"
    )
    for form in ROWS_FORMS + PROP_FORMS:
        for _, _, name in CLASSES:
            rows = [
                d
                for d in steps
                if size_class(d["slots"]) == name
                and form in d["dev"]
                and d["dev"][form].get("seconds")
                and d["dev"][form]["seconds"]["profile_reps"] > 0
            ]
            if not rows:
                continue
            cells = [
                us(med([d["dev"][form]["seconds"]["parts"][n] for d in rows]))
                for n in names
            ]
            launches = sorted(
                {d["dev"][form]["seconds"]["launches"] for d in rows}
            )
            reads = sorted(
                {d["dev"][form]["seconds"]["readbacks"] for d in rows}
            )
            print(
                "%-14s %-12s %5d " % (form, name, len(rows))
                + " ".join("%9s" % c for c in cells)
                + "  %s %s"
                % (
                    "-".join(map(str, (launches[0], launches[-1]))),
                    "-".join(map(str, (reads[0], reads[-1]))),
                )
            )
    print()


def table_fold(steps):
    """The fold after a step."""
    print(
        "H. Fold of the marked rows after a step (device; the selection of the marked rows over all"
    )
    print(
        "   rows, the fold kernels and a wait; microseconds; per class of the instance)"
    )
    print(
        "%-12s | %5s %9s | %5s %11s %13s %9s %9s %12s"
        % (
            "class",
            "steps",
            "no mark",
            "steps",
            "rows.median",
            "entries.med",
            "us.min",
            "us.median",
            "ns/entry big",
        )
    )
    for _, _, name in CLASSES:
        rows = []
        for d in steps:
            if size_class(d["slots"]) != name:
                continue
            for f in d["dev"].values():
                if not f.get("seconds"):
                    continue
                marked = sum(f["status"]["dirty_class"])
                entries = 0
                for c in f["checks"]:
                    if c["name"].startswith(
                        "fold: entries of the marked rows"
                    ):
                        entries = c["value"]
                rows.append(
                    (marked, entries, f["seconds"]["fold"]["smallest"])
                )
                break
        if not rows:
            continue
        none = [r[2] for r in rows if r[0] == 0]
        some = [r for r in rows if r[0] > 0]
        big = [1e9 * r[2] / r[1] for r in some if r[1] >= 100000]
        print(
            "%-12s | %5d %9s | %5d %11s %13s %9s %9s %12s"
            % (
                name,
                len(none),
                us(med(none)) if none else "-",
                len(some),
                "%d" % med([r[0] for r in some]) if some else "-",
                "%d" % med([r[1] for r in some]) if some else "-",
                us(min(r[2] for r in some)) if some else "-",
                us(med([r[2] for r in some])) if some else "-",
                "%.3f" % med(big) if big else "-",
            )
        )
    print()


def table_handover(steps):
    """Hand-over of the whole state per size class."""
    rows = [d for d in steps if "handover" in d]
    if not rows:
        return
    print(
        "I. Hand-over of the whole state (stores and row and column arrays; milliseconds, smallest)"
    )
    print(
        "%-12s %-22s %9s | %9s %9s | %9s %9s | %11s %11s | %7s"
        % (
            "class",
            "instance",
            "MiB",
            "down.page",
            "up.page",
            "down.pin",
            "up.pin",
            "down.page+",
            "down.pin+",
            "GB/s",
        )
    )
    seen = set()
    for d in rows:
        if d["instance"] in seen:
            continue
        seen.add(d["instance"])
        h = d["handover"]
        rate = (
            h["bytes"] / h["down_pageable"][0] / 1e9
            if h["down_pageable"][0] > 0
            else 0
        )
        print(
            "%-12s %-22s %9.1f | %9.3f %9.3f | %9.3f %9.3f | %11.3f %11.3f | %7.1f"
            % (
                size_class(d["slots"]),
                d["instance"][:22],
                h["bytes"] / 1048576.0,
                1e3 * h["down_pageable"][0],
                1e3 * h["up_pageable"][0],
                1e3 * h["down_pinned"][0],
                1e3 * h["up_pinned"][0],
                1e3 * h["down_pageable_create"][0],
                1e3 * h["down_pinned_create"][0],
                rate,
            )
        )
    print(
        "   down: device to host; up: host to device; +: the host memory is created inside the time"
    )
    print(
        "   (pageable: malloc and first touch; pinned: cudaHostAlloc); GB/s: down into pageable memory"
    )
    print()


def table_mocks(steps):
    """Fixed costs of the device."""
    rows = [d["mocks"] for d in steps if "mocks" in d]
    if not rows:
        return
    print(
        "J. Fixed costs of the device (microseconds; median over %d runs of the smallest, and of the median)"
        % len(rows)
    )
    keys = [
        ("launch_sync", "one empty kernel and a wait"),
        ("launch_readback", "one empty kernel and a read-back of the record"),
        (
            "step_launches",
            "%d empty kernels and one read-back" % rows[0]["kernels"],
        ),
        ("step_graph", "the same as one launch of a CUDA graph"),
        ("step_graph_params", "the graph with new parameters for every node"),
        ("graph_instantiate", "building and instantiating the graph"),
        (
            "persistent_round_trip",
            "a command to a resident kernel and its answer",
        ),
    ]
    for key, text in keys:
        vals = [
            m[key]
            for m in rows
            if key != "persistent_round_trip" or m["persistent_ok"]
        ]
        if not vals:
            print("%-52s not run" % text)
            continue
        print(
            "%-52s %9s %9s"
            % (
                text,
                us(med([v[0] for v in vals])),
                us(med([v[1] for v in vals])),
            )
        )
    print()


def reduce_results(directory, out):
    """Write the result files without the checks that agree.

    Of every compared array a full file names its length; the reduced file keeps the
    number of compared arrays, the arrays that differ and the notes.
    """
    os.makedirs(out, exist_ok=True)
    for path in sorted(glob.glob(os.path.join(directory, "*.json"))):
        try:
            with open(path) as f:
                d = json.load(f)
        except (OSError, ValueError):
            continue
        for form in d.get("forms", []):
            form["checks"] = [
                c for c in form["checks"] if "value" in c or c.get("differ")
            ]
        with open(os.path.join(out, os.path.basename(path)), "w") as f:
            json.dump(d, f, separators=(",", ":"))
            f.write("\n")


def main():
    """Print the tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--csv")
    parser.add_argument(
        "--reduce",
        help="directory for the result files without the equal checks",
    )
    parser.add_argument("--small", type=int, default=2000)
    parser.add_argument(
        "--passes", nargs="*", default=[], help="directories of further passes"
    )
    parser.add_argument("--large", type=int, default=100000)
    args = parser.parse_args()
    if args.reduce:
        reduce_results(args.directory, args.reduce)
    steps = load(args.directory)
    if not steps:
        print("no step results in %s" % args.directory)
        return
    table_equality(steps)
    table_steps(steps, args.csv)
    # The model of the special cases is built to be awkward (one column in 70,000 rows, a row
    # of 65,600 entries): it is in the comparison and in the list of steps, not in the timings.
    steps = [d for d in steps if d["instance"] != "special"]
    fresh = load(args.directory, fresh=True)
    if fresh:
        print(
            "The steps in which today's engine sums a row again, on states with fresh activities:"
        )
        table_equality(fresh)
    table_fixed(steps, args.small)
    table_unit(steps, args.large)
    table_rows_per_row(steps, 10000)
    table_break_even(steps)
    table_h6(steps)
    table_form_rule(steps)
    table_parts(steps)
    table_fold(steps)
    table_handover(steps)
    table_mocks(steps)
    if args.passes:
        passes = [steps]
        names = {d["file"] for d in steps}
        for directory in args.passes:
            passes.append(
                [d for d in load(directory) if d["instance"] != "special"]
            )
            names &= {d["file"] for d in passes[-1]}
        # Only the step files that every pass holds.
        table_passes([[d for d in p if d["file"] in names] for p in passes])


if __name__ == "__main__":
    main()
