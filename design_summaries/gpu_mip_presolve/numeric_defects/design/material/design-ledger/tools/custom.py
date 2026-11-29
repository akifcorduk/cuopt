"""custom.py <driver> <out prefix>: own models of the ledger design through the judge of the
reproduction step (tools/judge.py of numeric_design/repro)."""
import os, sys
sys.path.insert(0, os.environ["REPRO_TOOLS"])
import catalogue as C, judge as J

def models():
    out = []
    def add(ident, model, own=()):
        out.append({"id": ident, "cls": "L", "model": model, "own": list(own), "points": [], "note": ""})
    b = C.build
    # L1: a singleton row with a large coefficient gives a bound; the bound is then dropped as
    # implied within the band of a free singleton column.
    add("L1 band after a singleton row, 1e4 y <= 1e4 (1 - 1.5e-7)",
        b([(0.0, 1 - 1.5e-7, 0, -1.0), (0.0, 1.0, 1, 0.0), (0.0, 1.0, 1, 0.0)],
          [({0: 1e4}, None, 1e4 * (1 - 1.5e-7)), ({0: 1.0, 1: 0.5, 2: 0.5}, 1.0, 1.0)]))
    # L2: the same with a redundant row of two entries in place of the singleton row.
    add("L2 band after a redundant row, 1e4 y + w <= 1e4 (1 - 1.5e-7) + 1",
        b([(0.0, 1 - 1.5e-7, 0, -1.0), (0.0, 1.0, 1, 0.0), (0.0, 1.0, 1, 0.0), (0.0, 1.0, 1, 0.0)],
          [({0: 1e4, 3: 1.0}, None, 1e4 * (1 - 1.5e-7) + 1.0), ({0: 1.0, 1: 0.5, 2: 0.5}, 1.0, 1.0),
           ({3: 1.0, 1: 1.0}, None, 2.0)]))
    # L3 (X2 of the inventory): side rounding and drift of row tightening together.
    add("L3 tightening: side rounding plus drift",
        b([(0.0, 100.0, 1, 1.0), (0.0, 100.0, 1, 1.0)],
          [({0: 1 - 9e-10, 1: 2.0}, 100.00000095, None), ({0: 1.0, 1: 2.0}, None, 150.0)]))
    # L4 (X3 of the inventory): a crossing judged in the units of the column.
    add("L4 propagation: 0.001 x + y <= -5e-7",
        b([(0.0, 5.0, 1, 1.0), (0.0, 1.0, 0, 1.0)], [({0: 0.001, 1: 1.0}, None, -5e-7)]))
    # L5: two rows that close twice on one kept row through different families: a start-step
    # crossing and a redundancy gap.
    add("L5 crossed sides at the start plus a redundancy gap",
        b([(0.0, 1.0, 0, 1.0), (0.0, 1.0, 0, 1.0)],
          [({0: 1.0, 1: 1.0}, 2.0000008, 2.0)]))
    # L6: a fixed column next to a side of 4e11 (the pattern of kept_off_A).
    add("L6 fixed term next to a side of 4e11",
        b([(-7e7, 1e7, 0, 1.0), (-2e5, 1e5, 0, 1.0), (12345678.9, 12345678.9, 0, 0.0)],
          [({0: 2621440.0, 1: -2097152.0, 2: 0.4}, -430734353888.44, -430733777171.64)]))
    return out

C.entries = lambda with_extra=True: models()
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2]]
J.main()
