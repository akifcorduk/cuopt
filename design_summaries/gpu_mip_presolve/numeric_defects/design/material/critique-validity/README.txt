numeric_design/critique-validity: attack on the three designs under the lens VALIDITY (2026-11-29).
Nothing in the repository or in the other work directories was changed. Everything ran on this Mac,
at most 2 processes at a time. Nothing was built: the binaries are those of the other steps
(repro/bin/rp_driver_release = engine of 897d43eb0; design-ledger/bin/rp_driver_ledger with
GPRS_LEDGER_REDUNDANT=1; design-exact/bin/rp_driver_proto with GPRS_EXACT=1279 and 1535;
design-units/build/rp_driver with GPRS_NUM=2047). Judge: repro/tools/judge.py and exact.py.

atk.py <module> [filter] [--sets a,b] [--all] [--v] [--cfg a,b]   own models through every binary, judged exactly;
        "probe" = the optimum of the reduced model relaxed by 1e-6, postsolved (what a tolerant solver may return)
m_a.py  first batch: S (a bound that stands for a row, then a take in column units), T (start step, integer alias),
        P (propagation), VD (verdict from a bound of a small row), LD (a real coefficient of a few rounding units)
m_b.py  chains (BCH6), hidden integer reader (UC3), rounding of a moved coefficient (IBPR), the designs' own new models
m_c.py .. m_e.py   models taken from the campaigns (by seed and number)
m_f.py  minimal forms of what the campaign found (UB1 band times alias scale, S1r redundant row then integer root)
m_g.py  verdicts: every row within the tolerance at one point (VS1 to VS3)
m_h.py  start-step closing plus the side rounding of an integer alias edge (T3, T4)
campaign.py <seed> <count>   random models of the class, every binary, exact judge -> out/camp_<seed>.json
camp_hard.py                 totals of seeds 11, 12, 21 to 24 (100,000 models) and the hard results per prototype -> out/camp_hard.txt
camp_show.py, tab.py, tab2.py   tables
out/rerun_*.json|txt         repro/tools/judge.py rerun on the engine and the three prototypes (873 results each;
                             0 differences to the stored verdicts of the design steps)
out/m_*.txt                  the outputs of the model batches
