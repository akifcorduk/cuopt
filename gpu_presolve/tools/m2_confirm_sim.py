# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How often the confirmation of the per-instance time clause clears a real loss.

    python3 tools/m2_confirm_sim.py [real] [model] [--trials 150] [--series 200]

The rule (M2 spec, section 6.5; open decision 9.11 (b)), as tools/m2_gate.py implements it:
side C fails a cell when its smallest seconds over the passes 1 to 3, or 1 to 4, are above the
larger of 1.05 times the host's and the host's plus 2 ms; a failing cell gets eight more runs
of each side and is evaluated once more on the smallest of all its runs. Asked here, with the
noise of the stored runs of the run m0b (results/gpu_s1_m0b/time: node ipp2-0041, one process
at a time; sides P, O and B with ten runs each on the 240 and the 31): at which rate is a side
that is slower in truth cleared, and at which rate does a side without a loss fail.

real   Stored runs only. The ten runs of one side of one instance are split at random into a
       "side" and a "host" of five runs; the clause on the first n1 runs of each, the
       confirmation on n1 + n2 of each (3 + 2 and 4 + 1: what ten runs hold). A loss is
       planted by a factor on the side's seconds. Fewer runs than the rule has, so the rates
       of clearing are upper bounds of a kind: more runs clear less.
model  seconds = floor * (1 + E), E a gamma variable with one scale per instance and part
       (the state seconds; the rest of the call), fitted to the ten runs. The shape and a
       factor on the scale are chosen so that the model gives the stored distribution of
       smallest-of-5 over smallest-of-5; a second, wider fit has at least the stored share of
       ratios below 1.05 / 1.06, which is what clears a loss of 6%. Then the rule itself:
       four passes, the cells of passes 1-3 and 1-4, eight more runs of each side, one reading
       (whole-call seconds against one host) and all eight readings (two hosts, whole and
       state seconds); and a series of all instances without any loss.

A figure of this script is a figure of that node and of a model of its noise, not a
measurement of the node of the gate. Random numbers are seeded: the output repeats.
"""

import argparse
import csv
import gzip
import random
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
RUNS = PROJECT / "results" / "gpu_s1_m0b" / "time"
RELATIVE, ABSOLUTE = 0.05, 0.002
CONFIRM_RUNS = 8
SIDES = ("P", "O", "B")
FILES = (
    ("bench240", "bench240"),
    ("bench240m", "bench240"),
    ("dev31", "dev31"),
    ("dev31m", "dev31"),
)
FACTORS = (1.0, 1.06, 1.08, 1.10, 1.15)
BANDS = ("40 ms and more", "below 40 ms")


def slower(side, host):
    """The bound of the clause: more than the larger of 5% and 2 ms slower."""
    return side > max((1.0 + RELATIVE) * host, host + ABSOLUTE)


def stored_runs():
    """Return {(set, instance, side): [(whole seconds, state seconds)]} with ten runs each."""
    runs = {}
    for name, tag in FILES:
        with gzip.open(RUNS / (name + ".runs.csv.gz"), "rt") as f:
            for r in csv.DictReader(f):
                if r["side"] in SIDES and not r["error"] and r["seconds"]:
                    runs.setdefault(
                        (tag, r["instance"], r["side"]), []
                    ).append((float(r["seconds"]), float(r["s_state"] or 0.0)))
    return {k: v for k, v in runs.items() if len(v) == 10}


def band(seconds):
    return BANDS[0] if seconds >= 0.04 else BANDS[1]


def part_real(runs, rng, splits):
    """The clause and a short confirmation on stored runs alone."""
    print(
        "\nreal runs: one side of one engine split into two (%d random splits of its ten "
        "runs per instance and side)" % splits
    )
    for k, metric in enumerate(("whole", "state")):
        for n1, n2 in ((3, 2), (4, 1)):
            for factor in FACTORS[:4]:
                counts = {b: [0, 0, 0] for b in BANDS}
                for values in runs.values():
                    seconds = [v[k] for v in values]
                    c = counts[band(min(seconds))]
                    for _ in range(splits):
                        rng.shuffle(seconds)
                        side = [factor * x for x in seconds[:5]]
                        host = seconds[5:]
                        c[0] += 1
                        if slower(min(side[:n1]), min(host[:n1])):
                            c[1] += 1
                            c[2] += slower(
                                min(side[: n1 + n2]), min(host[: n1 + n2])
                            )
                for b in BANDS:
                    trials, failed, stayed = counts[b]
                    print(
                        "  %-5s %-14s %d runs per side, confirmed on %d: true factor %.2f: "
                        "fails as written %6.2f%%, of those cleared %5.1f%%, fails after the "
                        "confirmation %6.2f%% (%d trials)"
                        % (
                            metric,
                            b,
                            n1,
                            n1 + n2,
                            factor,
                            100.0 * failed / trials,
                            100.0 * (failed - stayed) / failed
                            if failed
                            else 0.0,
                            100.0 * stayed / trials,
                            trials,
                        )
                    )


class model_t:
    """Gamma noise above a floor, one scale per instance, side and part."""

    def __init__(self, runs, shape, scale, rng):
        self.shape, self.rng = shape, rng
        unit = [
            sorted(rng.gammavariate(shape, 1.0) for _ in range(10))
            for _ in range(20000)
        ]
        # Of ten draws: the mean of the other nine above the smallest, and the smallest.
        spread = sum((sum(d) - 10 * d[0]) / 9 for d in unit) / len(unit)
        lowest = sum(d[0] for d in unit) / len(unit)
        self.entries = {}
        for key, values in runs.items():
            parts = []
            for seconds in (
                [v[1] for v in values],
                [v[0] - v[1] for v in values],
            ):
                low = min(seconds)
                if low <= 0:
                    parts.append((max(low, 0.0), 0.0))
                    continue
                theta = scale * (sum(seconds) - 10 * low) / 9 / low / spread
                parts.append((low / (1.0 + theta * lowest), theta))
            self.entries[key] = (parts, min(v[0] for v in values))

    def draw(self, key):
        """Return (whole seconds, state seconds) of one run."""
        (state, rest), _ = self.entries[key]
        s = state[0] * (
            1.0
            + (self.rng.gammavariate(self.shape, state[1]) if state[1] else 0)
        )
        r = rest[0] * (
            1.0
            + (self.rng.gammavariate(self.shape, rest[1]) if rest[1] else 0)
        )
        return s + r, s

    def band(self, key):
        return band(self.entries[key][1])


def quantile(values, p):
    return values[int(p * (len(values) - 1))]


def five_against_five(model, runs, rng, splits=100):
    """Return the ratios smallest-of-5 over smallest-of-5 of the stored runs, or of the model."""
    ratios = []
    for key, values in runs.items():
        seconds = [v[0] for v in values]
        if min(seconds) < 0.04:
            continue
        for _ in range(splits):
            if model is None:
                rng.shuffle(seconds)
                ratios.append(min(seconds[:5]) / min(seconds[5:]))
            else:
                a = min(model.draw(key)[0] for _ in range(5))
                b = min(model.draw(key)[0] for _ in range(5))
                ratios.append(a / b)
    return sorted(ratios)


def describe(ratios):
    clearing = sum(1 for x in ratios if x <= 1.05 / 1.06) / len(ratios)
    text = (
        "1%% %.4f, 5%% %.4f, 25%% %.4f, 75%% %.4f, 95%% %.4f, 99%% %.4f"
        % tuple(
            quantile(ratios, p) for p in (0.01, 0.05, 0.25, 0.75, 0.95, 0.99)
        )
    )
    return text + "; share at or below 1.05 / 1.06: %.3f" % clearing, clearing


def rule(model, key, factor, hosts, metrics):
    """One instance through the rule; return (cells failing as written, cells still failing)."""
    side = [model.draw(key) for _ in range(4)]
    side = [(factor * w, factor * s) for w, s in side]
    host = [[model.draw(key) for _ in range(4)] for _ in range(hosts)]
    written = [
        (h, m, n)
        for h in range(hosts)
        for m in metrics
        for n in (3, 4)
        if slower(min(x[m] for x in side[:n]), min(x[m] for x in host[h][:n]))
    ]
    more = {}
    for h in sorted({cell[0] for cell in written}):
        runs = [model.draw(key) for _ in range(CONFIRM_RUNS)]
        more[h] = (
            [(factor * w, factor * s) for w, s in runs],
            [model.draw(key) for _ in range(CONFIRM_RUNS)],
        )
    still = 0
    for h, m, n in written:
        a = min([x[m] for x in side[:n]] + [x[m] for x in more[h][0]])
        b = min([x[m] for x in host[h][:n]] + [x[m] for x in more[h][1]])
        still += slower(a, b)
    return len(written), still


def part_model(runs, rng, trials, series):
    """Fit the model to the stored runs and put instances through the rule."""
    real = five_against_five(None, runs, rng)
    text, real_share = describe(real)
    print(
        "\nthe model against the stored runs, instances of 40 ms and more, whole-call seconds, "
        "smallest of 5 over smallest of 5:"
    )
    print("  stored runs (%d splits):     %s" % (len(real), text))
    fits = []
    for shape in (1.0, 2.0, 5.0):
        for scale in (1.0, 1.25, 1.5, 2.0):
            model = model_t(runs, shape, scale, rng)
            ratios = five_against_five(model, runs, rng)
            text, share = describe(ratios)
            distance = sum(
                abs(quantile(ratios, p) - quantile(real, p))
                for p in (0.01, 0.05, 0.95, 0.99)
            )
            fits.append((distance, shape, scale, share))
            print(
                "  shape %.0f, scale times %.2f: %s (distance %.4f)"
                % (shape, scale, text, distance)
            )
    nearest = min(fits)
    enough = [f for f in fits if f[3] >= real_share]
    wider = min(enough) if enough else max(fits, key=lambda f: f[3])
    chosen = [("the nearest fit", nearest)]
    if wider != nearest:
        chosen.append(
            (
                "the nearest fit with at least the stored share that clears 6%",
                wider,
            )
        )
    for label, (_, shape, scale, _) in chosen:
        model = model_t(runs, shape, scale, rng)
        print(
            "\nthe rule in the model, %s (shape %.0f, scale times %.2f): four passes, the cells "
            "of passes 1-3 and 1-4, %d more runs of each side; %d trials per instance and side"
            % (label, shape, scale, CONFIRM_RUNS, trials)
        )
        for reading, hosts, metrics in (
            ("one reading (whole-call seconds, one host)", 1, (0,)),
            ("all eight readings (whole and state, two hosts)", 2, (0, 1)),
        ):
            for factor in FACTORS:
                counts = {b: [0, 0, 0] for b in BANDS}
                for key in model.entries:
                    c = counts[model.band(key)]
                    for _ in range(trials):
                        written, still = rule(
                            model, key, factor, hosts, metrics
                        )
                        c[0] += 1
                        c[1] += written > 0
                        c[2] += still > 0
                for b in BANDS:
                    total, failed, stayed = counts[b]
                    print(
                        "  %s, %-14s true factor %.2f: fails as written %6.2f%%; of those "
                        "the confirmation clears every cell %5.1f%%; fails after the "
                        "confirmation %6.2f%%; passes the gate %6.2f%%"
                        % (
                            reading,
                            b,
                            factor,
                            100.0 * failed / total,
                            100.0 * (failed - stayed) / failed
                            if failed
                            else 0.0,
                            100.0 * stayed / total,
                            100.0 * (total - stayed) / total,
                        )
                    )
        keys = [key for key in model.entries if key[2] == "P"]
        failed = stayed = cells = left = 0
        for _ in range(series):
            written = still = 0
            for key in keys:
                w, s = rule(model, key, 1.0, 2, (0, 1))
                written += w
                still += s
            failed += written > 0
            stayed += still > 0
            cells += written
            left += still
        print(
            "  no loss anywhere, a series of %d instances (side P of the 240 and the 31), all "
            "eight readings, %d series: the gate fails as written in %.1f%% (%.2f cells per "
            "series), after the confirmation in %.1f%% (%.3f cells per series)"
            % (
                len(keys),
                series,
                100.0 * failed / series,
                cells / series,
                100.0 * stayed / series,
                left / series,
            )
        )


def main():
    """Run the parts that were asked."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("parts", nargs="*", default=["real", "model"])
    parser.add_argument("--trials", type=int, default=150)
    parser.add_argument("--series", type=int, default=200)
    parser.add_argument("--splits", type=int, default=300)
    args = parser.parse_args()
    runs = stored_runs()
    print(
        "stored runs of m0b (node ipp2-0041): %d instances and sides with ten runs (the 240 "
        "and the 31; sides %s)" % (len(runs), ", ".join(SIDES))
    )
    rng = random.Random(1129)
    if "real" in args.parts:
        part_real(runs, rng, args.splits)
    if "model" in args.parts:
        part_model(runs, rng, args.trials, args.series)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
