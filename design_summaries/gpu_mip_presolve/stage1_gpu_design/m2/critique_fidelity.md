# Critique of SPEC_draft.md (milestone M2 of the GPU plan): fidelity to the plan and to the owner

Written on 2026-11-29. Read only; nothing was built or run on a node. The spec is
`/private/tmp/claude-502/-Users-acoerduek-Documents-workspace-cuopt-wt-cuopt-b/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/gpu_m2/SPEC_draft.md`
("spec:n" is its line n). "PLAN:n" is line n of
`design_summaries/gpu_mip_presolve/stage1_gpu_design/PLAN.md`, "final.json:n" line n of `final.json`
beside it, "DESIGN:n" and "ASSUMPTIONS:n" lines of the files in `design_summaries/gpu_mip_presolve/`,
`G/` is `gpu_presolve/` in the repository
`/Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve`.

## What I read and ran

- The spec completely (2,205 lines).
- PLAN.md completely (867 lines: the plan text, AM-1 to AM-39, AM-40 to AM-71).
- final.json: the entries of the state build and the start step (lines 5 to 22), the milestones M0 to
  M7 and M12 (215 to 254, 276 to 280), the defect at 370 to 373, the fields assumptions,
  open_for_owner and unsure (479 to 634), the heads of acceptance and hybrid_rule.
- DESIGN.md lines 44 to 62, 100 to 276 (A4, A9 to A14), 420 to 569, 828 to 838.
- ASSUMPTIONS.md: the first lines of AS-288, AS-304, AS-307, AS-308, AS-455, AS-459, AS-531 and
  the titles of AS-465, AS-532, AS-533 (the highest entry is AS-533, as the spec says).
- M0_REPORT.md lines 84 to 96, 171, 179, 202, 268, 272, 277; the `m0/*.json` files only through
  a search for "M2".
- REPAIR_DESIGN.md only the lines that name `row_flags`, the dirty byte and "add no state"
  (8, 59, 103, 175, 187, 272).
- Code: `G/src/state_build.cpp` completely; `G/src/presolve.cpp` 440 to 593; `G/src/hash.cpp` 128
  to 185; `G/device/include/gprs/device/state_build.hpp` and `G/device/CMakeLists.txt` completely;
  `G/CMakeLists.txt` 25 to 60; `cpp/src/presolve/CMakeLists.txt` 1 to 40; the head comment of
  `G/device/test/state_build_test.cpp`.
- Ran: `git branch`, `git log` (read only), `grep`, `sed`, and two Python readers (one for places
  in the plan files, one that counts the instances of both testbed lists by size).

Checked and found right (so that nobody checks them again): every content item of M2 in
final.json:228 has a task (context T7; memory resource T2 and T7; the existing build T7, singleton
counts T9, fold T10; arrays moved in T3 and T5; size switch T5; overhead columns T5, T7, T13);
AM-47 is T2; the reservation of AM-53 is T6 and T7; the start of the work at `d2e49ffc3` (the
head; only S0 of the repair is merged, `cc45f54fc`); the old positions of AM-40 for M2 (spec:128
to 130 against PLAN:473, 565, 610); int32 counts in M2 (PLAN:301); long rows in today's order in M2
(PLAN:473 with PLAN:565); the contraction options and the NaN rule (PLAN:516, 526); the phase hashes
start after the start step (`presolve.cpp:468`), so the array clause before the start step and
the hash clause after it do not overlap; the register entries the spec cites say what it says
(AS-304 "no switch yet: needs one", AS-455 "What will set it: the warm crossover of the device
state build"); 25 of the 240 and 18 of the 40 have at least 1.3e6 nonzeros (my count agrees with
spec:1781); the six size classes hold 93, 21, 29, 67, 28, 2 on the 240.

No finding is of the kind "the spec makes the implementer build another thing than M2". The
findings are about the reach of the gate, about work that is moved or left on the host without
the record the owner asked for, and about decisions.

---

## Serious

### 1. The hash clause runs fewer sets than the base engine has stored hashes for

The clause is "Every stored hash equal with the device build forced, three runs, both memory
paths" (final.json:229). With the amendments the stored hashes of the base engine are:

- "the stored runs on the 240, the 40 and the fixed seed list, in both builds" (the gate of M1,
  final.json:224), which M1 "takes again" at the base engine (AM-46 (b), PLAN:534);
- the phase-hash sequences "for the base engine on the unit models, the 240 and the 40" (AM-47,
  PLAN:546).

The spec quotes AM-47 with the unit models (spec:1600 to 1602) and then runs the 240, the 31, the
nine, the four status instances and the hand-made list only; its pass condition names these sets
(spec:1651 to 1653). The unit models are left to a host test with a source that builds the arrays
on the host (spec:1310 to 1315, open decision 9.4 at spec:1979 to 1984): that test runs no
device. The fixed seed list is named nowhere in the spec. The hash clause runs the release
device build only (spec:1627), although the assertion device build exists (spec:1524) and the
stored runs are "in both builds". The sentence "No clause is weakened below" (spec:1508) is
therefore not true for this clause. I did not find where the fixed seed list lives in the tree;
the M1 gate names it.

Wording the spec should have (section 6.3, and a task for the tool):

"The clause covers every set for which a hash of the base engine is stored when the gate runs:
the 240, the 40, the four status instances, the fixed seed list of the gate of M1, and the
phase-hash sequences of the unit models once M1's harness has stored them. A seed and a unit
model have options of their own, so they cannot be run from a dump: the device project builds
the tool that produced the stored hashes of these sets with the definition `GPRS_WITH_DEVICE`,
as T8 does for `gprs_presolve.cpp`, and runs it with the device forced, three runs, both memory
paths. The release build runs all sets; the assertion build runs the same sets once on the pinned
path. If a store does not exist at the gate (M1 has not written it), the report names the set,
the clause is recorded as not yet met for it, and the run is owed when the store exists; it is
not counted as met."

### 2. The base engine is defined by the rebase, not by AM-40

AM-40: the base engine is "the head of the project branch after the stateless milestones of the
numerical repair", and "The report of M1 names its commit and stores its hashes and its seconds"
(PLAN:473). M1 starts from that head (AM-46 (a), PLAN:533), so M1 is not in the base engine, and
the host parts of M11 follow "right after M1" (PLAN:748). AM-67 item 4: M2 "is rebased on the
base engine before its gate" (PLAN:746).

The spec turns this round: the base engine is "built from the commit that M2 is rebased onto"
(spec:134 to 135, spec:1521). T15 and section 7.3 expect M1's work in the tree at the rebase
("T1 drops out if the macro is there; the call of M1's self-test replaces the empty function if
it exists", spec:1489 to 1490; "If M1's bit test is in the tree at the rebase", spec:1869). A
head with M1 in it is not the base engine, and a head with host parts of M11 in it can have
other hashes. The spec gives the implementer no rule to find the commit.

Wording the spec should have (section 1.2, the table of 6.1, T15, open decision 9.5):

"The base engine is one commit, B: the first head of the project branch on which S0, M1, M3 and
M2 of the repair are merged. It is the commit that the report of M1 names (AM-40). T15 rebases
the M2 branch onto B itself, also when the project branch has moved on, and the build `base` is
B. The report of M2 names B by its full hash. If the report of M1 later names another commit,
the hash clause is run again against that commit. If the orchestrator wants the gate on a later
head (for example with M1 under it, to have the self-test at context creation), that changes
AM-67 item 4: it is decided under A14 and recorded, and the gate then first shows that this head
gives B's hashes on every set and B's seconds within 2% in every size class."

### 3. The decisions of section 9 have no record rule, and three of them are the owner's

A14: "Every such decision is written into HISTORY.md as 'decided under A14' with its reason and
its measured facts, gets a register entry with the switch that reverses it, and is listed for
the owner at the return. Decisions that change a default of the engine keep both positions
switchable" (DESIGN:268 to 272). The plan repeats it: "Each decision under A14 gets an entry in
ASSUMPTIONS.md with the switch that reverses it, or with the sentence that no setting reverses
it" (PLAN:464). AM-35 puts the register entries into every gate (PLAN:423).

The spec says only "The orchestrator decides these; the owner is away" (spec:1947 to 1948) and
"write the register entries and the history entry" (spec:1492 to 1493). The tasks name a
register entry for part of the decisions. None is named for 9.5 (when the gate runs), 9.9 (the
byte budget and its default 0), 9.11 (what the time clauses compare), 9.12 (the 2% rule), 9.16
(the hook), 9.18 (no RMM), 9.19 (which CCCL), 9.22 (machine and lock), 9.26 (which clauses run on
both paths). Three points are on the owner's list of AM-68 and stay there whatever the
orchestrator sets: the behaviour after a failed allocation (D7, PLAN:785; the register says
"HISTORY.md records no decision under A14 on it", ASSUMPTIONS:5882), the warm call (PLAN:786),
and the order against A9 (PLAN:783, 790). Open decision 9.25 names A9 and leaves out A12
("Nothing after M0 starts before the owner has seen its numbers", DESIGN:226; AM-68 point 13,
PLAN:790).

Wording the spec should have (head of section 9, and one line in T15):

"Every decision of this section that the orchestrator takes is a decision under A14. It is
written into HISTORY.md as 'decided under A14' with its reason and the measured facts, it gets a
register entry with the switch that reverses it or with the sentence that no setting reverses
it, and it is put on the list for the owner (AM-68). 9.10 (D7), 9.15 (the warm call) and 9.25
(A9, D3, and the start without the owner's look at the numbers of M0, A12) are the owner's
points: what is set here is provisional until the owner answers, and both positions stay
switchable. T15 holds a table with one line per decision of section 9: the choice, the HISTORY
entry, the register entry, the switch."

### 4. Parallel work stays on the host on the managed path for a reason that does not hold there

The owner: "all methods that can be parallelized should be on GPU"; "What stays on the host
needs a measured reason (small models, short work lists, chains that are not parallel)"
(DESIGN:182 to 186, 197 to 198). The plan's state build on the device has "list masks by a fill"
(final.json:8; PLAN:88 "masks; scheduling lists by length class").

Section 8.2 of the spec keeps the constants, the derived sizes, the lists and their masks on the
host in a device state build. The reason for the constants and the derived sizes is "a device
fill adds a download of the same bytes" (spec:1925 to 1926). That holds on the pinned path. On
the managed path nothing is downloaded (spec:570 to 571), so the reason does not hold; open
decision 9.24 then says only that "the managed path is functional only" (spec:2126 to 2127),
which is no measured reason. The reason for the lists is "a device build of a form the plan
replaces would be thrown away" (spec:1927), a reason of planning. None of the reasons is a
measurement of the other form: the figures are M0's copy speeds, and one of them is misquoted
(finding 14).

Wording the spec should have (section 8.2 and open decision 9.24):

"On the managed path the constants, the derived sizes and the fills of the lists and masks are
written by the device in place (maps; no transfer), behind a variant `host_part = host | device`
that is tested for bits like every other variant. On the pinned path the benchmark of T11
measures the same variant once on its fixed list (the device computes them and they are
downloaded), so that the register entry of section 8.2 holds a measured figure per size class.
If the orchestrator leaves any of it on the host, that is device work put off to M6: it is
recorded under A14 with the measured figure, and it is on the list for the owner. The reason
'M3 replaces the form' for the lists is named as a reason of planning, not as a measured one."

### 5. The row account: who fills it on the device, a check that hides a missing fill, and Q4

The plan: "M2: the state build fills the three arrays with the start values or with the input
arrays, and its gate 'Every state array bit-equal' covers them once they exist; M2 starts before
M3 and reserves them in the layout" (AM-53 (f), PLAN:609). M6 has "the arrays of the row account
in the hand-over" (PLAN:750), nothing else of them. Q4 is to be settled "Before the repair's M2
is merged and before M2 of this plan fixes the layout" (PLAN:799); the register says the
assistant decides it "when M2 of the repair is started" (ASSUMPTIONS:5922 and 5928). The repair
design puts `row_flags` into `state_t` (REPAIR_DESIGN.md:59).

The spec reserves only, which agrees with AM-67 item 4 (PLAN:746). Four things are wrong or
missing around it:

- Open decision 9.21 gives the device fill to M6 ("M3 adds the host fill behind its switch, M6
  the device", spec:2107 to 2108). The plan does not: the fill at the state build belongs to
  M2's part, and M2's array clause covers it "once they exist". As written, nobody owns it
  between M3 and M6.
- T6 lets the consistency check accept "0 or `nrows` elements" for each of the three
  (spec:1337 to 1338) without a condition. Once M3 has the switch `row_account`, a device build
  that forgets the fill passes this check with empty arrays.
- T6 adds a member `row_flags` to `state_t` now (spec:1335 to 1336) and T7 fixes the layout
  table, before Q4 is settled. If the answer is "state from the base engine on", the repair's
  M2 brings its own `row_flags`, filled and hashed; T6's empty member of the same name meets it
  at the rebase, and T6 lists no conflict (spec:1344 to 1348; spec:136 to 137 says the rebase
  conflicts only where section 5 says).
- That a new array of the base engine enters the comparison rests on a look by hand at the
  rebase (spec:238 to 240). The first gate clause is "every state array".

Wording the spec should have (T6, T4, section 8.1, open decisions 9.7 and 9.21):

"The reservation is the three names, types and places in the layout table and in the size
count. In `state_t` the members `row_left` and `row_err` are added empty; `row_flags` is not
added before Q4 is settled (AS-531), and T6 and the layout table of T7 are marked 'not final
before Q4'. The check reads: 0 elements while the engine has no switch `row_account`; M3
replaces the line by `nrows` in the position on and 0 in the position off. Once M3 has built
the account, the fill at the state build (the start values, or the arrays of the options) is
part of the device state build, as the plan gives it to M2 (PLAN:609): it is written in the one
place from which both constructors derive what the device does not deliver, and the array
clause of M2 is run again at the gate of `row_account` with the switch on, on both memory
paths. This is an item of M3's task list by name; it is not left to M6. `state_compare.cpp`
holds a guard at compile time (for example a `static_assert` on `sizeof(state_t)`, or one list
of members that the comparison and its test both walk), so that a member added to `state_t`
does not compile before someone has decided how it is compared."

### 6. The landing benchmark has no baseline, and a variant is named that no switch has

The owner's review rule: "every kernel variant benchmarked before it replaces the current one"
(PLAN:147; DESIGN:550). Today's builder sizes the result vectors and then copies into them
(`state_build.hpp:97-99`, `download_resize_seconds`); the download into untouched memory is
"Measurement only" there (`state_build.hpp:83-86`). The spec itself quotes that the untouched
form was slower in the stored runs (4.146 s against 3.492 s on waipa, spec:855 to 856) and that
"an untouched pageable destination alone does not pay" (spec:1171 to 1172). Yet the default of
M2 is the untouched pageable destination (spec:1190), and the benchmark compares it with huge
pages and with page-locked arrays only (spec:1171 to 1174). The current form is not a side. The
definition of the landing column names "a pre-fault where that variant is on" (spec:859), but
`host_arrays_t` has `pageable` and `locked` only (spec:672), `state_options_t` has no such
switch (spec:678 to 686), and sections 4.7 and 4.9 list no such variant. So the form that the
stored runs found fastest without huge pages can drop out of M2 without a measurement, and that
bears on the crossover and on the two time clauses.

In the same place: the spec replaces `state_builder_t` and `build_options_t` (spec:818 to 819)
and says the pinned staging transfers "stay variants of the bench" (spec:980 to 982), but
`build_variants_t` (spec:763 to 772) has no transfer field, and `reserve_staging`,
`untouched_destination` and the cuSPARSE product `spmv_ones` (`state_build.hpp:142-146, 156-164`)
are not mentioned.

Wording the spec should have (sections 3.5, 3.7, 4.7, 4.9, 3.6):

"The landing of today's builder (the host writes the pages once before the copy) is the current
form and stays in the benchmark as the baseline: a third value `host_arrays = pageable_touched`
(the host touches every page of the array before the copy; no value is kept), next to `pageable`
(untouched), `pageable` with huge pages, and `locked`. The default is the fastest of the four by
the rule of section 4.10. 'No zero fill' is the plan's content and is kept as a switch position
in every case; it becomes the default only if the table shows that it is not slower. With
`pageable_touched` the first touch is in the landing column. Of the existing header, `transfer_t`
with `reserve_staging` stays as `build_variants_t::transfer` for the bench and the test, and
`spmv_ones` stays as a bench function; or each is dropped with one sentence in the register."

---

## Minor

### 7. The managed slab is put off to M6 without a place in the plan and without an entry in section 9

The plan defines the managed path as "the same arrays in one managed slab with preferred
location GPU and accessed-by host" (PLAN:135), and M2's content is "the memory resource with the
pinned and the managed path" (final.json:228). The spec builds "one managed allocation per array
in M2" and says the slab "needs the size plan of M6 (section 8)" (spec:573 to 574). Section 8.1
has no row for the slab, section 9 has no decision for it, and the head of the spec promises
that every "Proposed" form is listed in section 9 (spec:21 to 23). Here the plan does give a
form.

Wording: a new open decision "9.27 One managed slab or one managed allocation per array.
The plan says one slab (PLAN:135). Under today's engine the host grows state arrays
(`G/src/state_ops.cpp:179-181`), which a slab of fixed size cannot hold. Options: (a) one
allocation per array in M2, the slab with the device-owned state in M6; (b) one slab for the
arrays that do not grow, single allocations for the three slot arrays of the column store.
Recommended: ... Undo: ...", a row in section 8.1 that names it as put off by this decision and
not by the plan, and a register entry of its own.

### 8. AM-43 and AM-41 are not named

"Against the HiGHS Stage 1 reference the same per-instance gate holds at every milestone from
now on" (AM-43, PLAN:507), and the time gate from 1e6 nonzeros "holds for the hybrid path"
(AM-41 (c), PLAN:482). The spec does not mention either.

Wording (section 6.6): "M2 changes no result. Equal hashes in clause 2 mean that the reduced
models are the base engine's, so the gate per instance of AM-43 holds for M2 exactly where it
holds for the base engine; the report of M2 says so with the base engine's figures. The time
gate of AM-41 (c) for the hybrid path follows from clause 4 and the base engine's seconds
against HiGHS; M2 runs no HiGHS, and the report says so."

### 9. Five "open" decisions are decided by the plan

- 9.1: M2 "has a threshold of its own (1.3e6 nonzeros until the warm crossover is measured)"
  (final.json:7), and `device_min_nnz` stays at 100,000 (PLAN:677). Option (b) contradicts both.
  Only the name is open.
- 9.2: "exact int32 counts in the position incremental" (AM-16, PLAN:301).
- 9.3: the gate is against the base engine with `long_row_order` in its old position (PLAN:473,
  565); option (c) breaks the owner's rule and option (b) builds M3's switch.
- 9.6: "M1 puts the call of the self-test into both libraries" (PLAN:519).
- 9.21: M2 "reserves the arrays of the row account" (PLAN:746).

Wording: move the five into a short list "Decided by the plan, recorded here" with the plan line
each, and keep as open only what the plan leaves: the name of the switch (9.1); the exception
to the owner's uint16 rule in M2, which goes on the list for the owner (9.2); the Q4 point
(9.7).

### 10. No hash run shows that huge pages and page-locked arrays change time only

"host arrays from the presolve's resource with huge pages change time only" has the switch
`huge_pages = off | on` (final.json:571 to 573). The spec runs `--huge-pages` in one time pass
that is "no condition" (spec:1790 to 1793); the comparison tool of the array clause has no flag
for huge pages or for the kind of host array (spec:1563); only the unit test runs "each kind of
host array" (spec:1366 to 1367). The content item "huge pages on request" has no gate command.

Wording (section 6.3): "One more run, as for the second CCCL: the 240 and the 40 once with the
device forced and `--huge-pages`, once with `--host-arrays locked`, and the 240 once with the
host forced and `--huge-pages`; each compared with `m2_hashes.py` in the same way."

### 11. The first touch is a figure of its own in the plan and is inside "download" in the spec

"Upload, the landing of the results in host memory and the first touch of host memory are
reported beside the bound, per size class" (AM-61, PLAN:691). In the spec the page faults of an
untouched destination are in the download column and "the clock cannot separate them from the
copy" (spec:853 to 856). The landing column is then close to zero by its definition.

Wording (section 3.7): "The tables of the gate show the first touch per size class once: the
download seconds with untouched arrays less the download seconds with `pageable_touched` arrays
(finding 6), from the same series. The text of the report says that the landing column of the
default does not hold it."

### 12. The end test of AS-304 is owed and not named

AS-304 has as its test at the end "hash identity with the device path forced on the 240 and the
40, the campaign with the device path forced, then three alternating timing runs above the
switch size" (ASSUMPTIONS:5627). The spec gives the random draw to M6 (spec:1907) and does not
say that a campaign with the device path forced is still owed.

Wording (section 8.1, one row): "A campaign with the device state build forced | the register's
end test of AS-304; it needs a campaign tool that links the device (finding 1 builds one for the
seed list); not a condition of the gate of M2; owed, named in the register entry of the size
switch."

### 13. The arithmetic of one term is written twice, not only the composition

The plan: "The arithmetic of every rule lives in shared headers of value functions ... that both
compile" (PLAN:78); the first reason of the identity rule is "one function of values per rule"
(PLAN:124). The host's term function is `add_term` in `G/src/state_build.cpp:75-97` (the first
term of a lane, the infinite term as a * 0, the written maximum). The spec takes the device's
term function from the test file of M0 (spec:1110 to 1112) and says that "the composition" is
written twice (spec:1113 to 1118); the register entry of T10 says the same (spec:1419 to 1420).

Wording (section 4.6 and T10): "Until M3 writes the fold once, two things exist twice: the term
function (host `add_term`, device `fold_term`) and the composition. The register entry names
both and names the three levels of bit comparison as the tie. Open decision 9.20 says so; its
option (c) is not 'rejected because it writes the arithmetic twice', since the chosen form does
that for the term function."

### 14. A figure in a recorded reason is misquoted

Section 8.2 gives "a copy to pageable host memory runs at 5.7 to 17 GB/s ... (PLAN:692)"
(spec:1924). PLAN:692 has "5.7 to 13.8 GB/s down" for states below 1e7 nonzeros; the larger
states are given in seconds (0.35 to 0.45 s for 5.8 to 7.2 GB). A reason for host work is the
owner's "measured reason" and should quote the figure as it stands.

Wording: "5.7 to 13.8 GB/s below 1e7 nonzeros, and 0.35 to 0.45 s for the states of 5.8 to
7.2 GB of three of the nine (PLAN:692)."

### 15. The gate tools are not shown to fail on a wrong kernel

"A check counts only after it failed on its wrong engine" (PLAN:139). The spec plants faults in
the unit test (spec:968 to 969, 1158 to 1160, 1400) and tests `m2_gate.py` on a made-up series
(spec:1461 to 1462). The comparison tool of the array clause and the forced hash run are not run
with a planted fault.

Wording (T13): "`gprs_state_compare` and `gprs_presolve_device` take `--fault <name>`. On three
instances each planted fault makes `m2_arrays.py` and `m2_hashes.py` end with exit code 1; the
result is stored with the gate."

### 16. The crossover table should show how far the threshold is from the break-even

The plan measures the crossover again in M6 because the cost of the host creating the result
arrays "does not arise when the state stays on the device" (final.json:9); the M2 crossover is
one of the two things that set `device_min_nnz` (AS-455, ASSUMPTIONS:5844); AM-28 keeps a
threshold from being raised past its break-even (PLAN:370). The spec's rule moves the threshold
above every instance that misses 5% or 2 ms (spec:1686 to 1690) and prints the instances between
the old and the new default.

Wording (section 6.4): "Below the table the script also prints: the smallest size from which the
device is faster in the sum without the condition per instance; every instance that keeps the
threshold above that size, with its figures; and the same crossover computed from upload plus
device seconds alone (without download and landing), which is the figure that carries over to
M6. A crossover above 1.3e6 is reported to the owner with this split; it is no reason to keep
the state build on the host in M6."

---

## What I did not check

- REPAIR_DESIGN.md beyond the six lines named; HISTORY.md (one search for Q4 only).
- M0_REPORT.md beyond the lines named; the content of the `m0/*.json` files.
- final.json fields other than those named above.
- The three scope files (two searches only); the spec_parts and tools beside the spec.
- `G/include/gprs/state.hpp`, `numerics.hpp`, `presolve.hpp`, `G/src/state_storage.cpp`,
  `state_ops.cpp`, `G/device/src/state_build.cu`, the device test and bench, the tools and the
  analysis scripts: the spec's statements about them are not checked by me.
- The branches `m0/*`, `m0b/batch-time`, `numeric-m1`, `numeric-m3` (I saw only that they exist
  and that no branch of the repair's M2 exists).
- Where "the fixed seed list" of the gate of M1 lives; I did not find a file of that name.
- The stored figure 4.146 s against 3.492 s (I saw that stored runs with an untouched
  destination exist under `G/results/stage1/device/state_build_m1/`, not their numbers).
- Whether the proposed interfaces compile, whether the kernels give the host's bits, and every
  performance figure: other lenses.
