# Decisions on the open points of the M2 spec (GPU plan, device state build)

Decided by the assistant on 2026-11-29 under amendment A14 of DESIGN.md (the owner is away and has not seen them; HISTORY Entry 87). **Every open decision of section 9 of `SPEC.md` is taken as the spec recommends.** The table repeats each with what undoes it. Three of them are the owner's points and stay on the list for the owner's return: 9.9 (what happens after a failed device allocation, D7), 9.16 (what a warm call is) and 9.24 (the order against A9 and A12). Two more go on that list as exceptions to rules of the owner: 9.2 (exact int32 counts in M2, where the review rule of PR 2372 asks for uint16 counts: the uint16 arrays come with M3 and M6) and 9.6 (the work lists and their masks stay host work in M2 for a reason of planning, not a measured one).

One departure from the letter of the gate is among them and is to be read as such: 9.11 (a cell of the per-instance time clause that fails on three passes is decided by a confirmation fixed before the series; every cleared cell is listed). Reason: on stored runs one engine against itself fails the clause in 10 of 20 evaluations. Reversal: read the verdict as written.

| No. | Point | Decision | What undoes it |
|---|---|---|---|
| 9.1 | The name of the size switch (the plan gives the threshold of 1.3e6 and no name) | (a) | Rename the option at M6; time only. |
| 9.2 | The exception to the owner's review rule on uint16 counts: M2 builds exact int32 counts, as AM-16 says for today's position | (a) | M3 and M6 add the uint16 arrays as outputs of the same scan. |
| 9.3 | What 'the hand-made models' of the gate are | (d) | Add or drop a group in m2_handmade.py. |
| 9.4 | The base commit B and when the gate runs | (a) | Run the hash clause again against M1's store. |
| 9.5 | The dirty byte (Q4 of AM-68): row_flags and the finality of the layout | (a) | Nothing to undo. |
| 9.6 | The work lists and their masks stay host work in M2 (a reason of planning, not a measured one) | (a) | M3 (the form) and M6 (the device). |
| 9.7 | Whether the constants, derived sizes and input copies are built on the device in M2 (task T11, variant host_part) | (a) | The switch. |
| 9.8 | state_build_bytes and the byte budget in M2 | (a) | M6 replaces it by the plan of the whole engine. |
| 9.9 | After a failed device allocation (the owner's D7; provisional) | (a) with both positions built | The default of the switch. Stays on the owner's list. |
| 9.10 | What the per-instance time clause compares | (a) together with 9.11 (b) | The orchestrator names the one reading; the script prints every reading in any case. |
| 9.11 | A cell of the per-instance clause that fails on three passes | (b) | Read the verdict 'as written'. |
| 9.12 | The 2% rule of AM-70 (b) on the off position, and a device context in the process | (a) | None needed; it changes no result. |
| 9.13 | Three runs or a balanced number of passes | (a) | Read one of the two. |
| 9.14 | The host arrays on the pinned path: positions, default, page-locked with huge pages, page creation by threads | (a); page creation by several host threads is listed for the owner and not built | The switch. |
| 9.15 | How huge pages are asked | (a) | The switch; (b) needs no code. |
| 9.16 | What 'warm' means (the owner's point; provisional) | (a) | --warm 0 or a second build in the tool; time only. Stays on the owner's list. |
| 9.17 | How the engine reaches the device build | (a) | (b) is a wrapper of the same pieces. |
| 9.18 | The container of the state arrays | (a) | The type is one alias away from (b). |
| 9.19 | RMM | (a) now, (c) at M12 | An RMM implementation of image_memory_t. |
| 9.20 | Which CCCL the gate uses | (a) | -DCCCL_DIR. |
| 9.21 | The host-and-device macro and the term function of the fold | (a) | Drop the commit when M1's macro is merged. |
| 9.22 | The machine, the lock and the scratch | (a) | None needed. |
| 9.23 | The host constructor without double writes (T15, not named by the plan) | (a) | Revert one commit; time only. |
| 9.24 | The order against A9 and A12 (the owner's point) | (a) | The owner overrules and the rules go first; nothing has to be reverted. |
| 9.25 | What 'both memory paths' covers | (a) | Add the managed side to series 2. |
| 9.26 | One managed slab (the plan's form) or one managed allocation per array | (a) | The resource ignores the hint. |
| 9.27 | One device block per build | (a) | The variant. |
| 9.28 | The rule that sets the default threshold | (b) | The value of the option. |
| 9.29 | The assertion build in the hash clause | (a), unless the first assertion pass shows that the nine take more node time than the rest of the gate together; then (b) for the nine only | Run the missing passes. |
| 9.30 | What becomes of the existing bench variants | (a) | The code is at d2e49ffc3. |

The gate (task T16) cannot run before the base commit B exists (the first head with S0, M1, M3 and M2 of the numerical repair). Tasks T1 to T15 are built before that, on the head `68e68fe5e` and rebased onto B.
