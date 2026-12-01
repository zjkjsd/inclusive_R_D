# Step B1, piece 2: dated record of the PDG-comparison review

*Naming (2026-12-01): Part B steps renumbered (old B0–B9 = new B1–B10; step B1 is the former B0, the decay-table step); the Part B design pieces are now "design topics"; the old plan was split into PLAN_A/B/C. Regions renamed 2026-12-01: SR, CC-comb (former comb CR), WC-tight (former WC with the SR cut), WC-comb (former WC); RS is now CC.*

**Main goal of this file:** keep, with dates, the facts, options, sources and decisions behind every
rule and value of piece 2 (the comparison of the decay file with PDG that gives each exclusive line its
correction c = BF_PDG / BF_MC).

**How to read this file.** Start from the review file [`docs/B1_PIECE2_REVIEW.md`](B1_PIECE2_REVIEW.md):
it has the summary, the current value of every line and the table of all points with links here. Come
here for the reasons of one decision: the index below names the section. The numbers in a section are
those of its date. The body of this file (from "Record" on) is the text of 2026-11-17/18, unchanged
apart from the names of 2026-12-01.

**Section numbers of the review file.** The record names sections 0, 1, 2, 3, 4 and 6 of the review file
(and "this file" in sections written before the split, 2026-11-18). On 2026-12-01 the review file was
renumbered: old section 0 (files, CSV columns, flags) is now section 4; 1 (decisions with current values)
is 5; 2 (rules) is 6; 3 (exceptions register) is 8; 4 (open items) is 9; 6 (new session) is 11.

**Status labels** (as in the review file): OPEN (not decided), AGREED (decided, not yet implemented),
DONE (implemented and the tables rerun), PROPOSED (suggested, not yet discussed point by point).

## Summary

- **Method (section 2, 2a):** the order of the sources of c (M1: exact, product, then a total only for
  its direct line), the non-resonant D(\*)πℓν lines (M2), which c may become weights (M3, decided in
  piece 4), no cached D-decay table for now (M4); what the coded rule changed.
- **Checks and implementations of 2026-11-17 (2b, 2c, E6, 4):** isospin pairs; the actions
  `direct_line`, `extra_uncertainty`, `isospin`; the three modes D1 (D⁻a₁⁺), D2 (D(\*)D_s0\*), D3
  (D\*±D∓); the ψ(2S)K₁(1270)⁺ entry excluded (E6).
- **The cases (5–5h):** the direct lines of PDG totals (G3/G4), what the amplitude analyses say, the
  ψ(3770) and D D̄ K totals (G5, P1), lines with the wrong flavor (G6), the J/ψ K totals (G7), the
  reference columns and node report (N2), two independent reviews (R1, R2) and the audit of the review
  file (R3).
- **2026-11-18 (5i–5k):** the audit of the case file (R4) raised P2–P6 (P5 from the Belle/Belle II
  D(\*)ηπ paper); all were decided and implemented the same day.

## Index

| Section | Date | What it holds | Link |
|---|---|---|---|
| Introduction | 2026-11-18 | the review file's introduction before the split | [Record](#record) |
| 2 | 2026-11-16/17 | method points M1–M4 with facts, options and decisions | [2. Method points](#2-method-points) |
| 2a | 2026-11-17 | what the implementation of M1 and M2 changed: the rule as coded, values before and after | [2a](#2a-what-the-implementation-of-m1-and-m2-changed-2026-11-17) |
| 2b | 2026-11-17 | isospin pairs of B⁰ and B⁺ lines (b → cℓν, b → cc̄s); `b_mode_isospin_check.csv` | [2b](#2b-isospin-pairs-2026-11-17) |
| 2c | 2026-11-17 | D1, D2 and ψ(3770)K⁰ implemented; new actions `direct_line`, `extra_uncertainty`, `isospin` with the lifetime ratio | [2c](#2c-d1-d2-and-ψ3770k⁰-implemented-2026-11-17) |
| E6 | 2026-11-17 | B⁺ → ψ(2S)K₁(1270)⁺ against the ψ(2S)K⁺π⁺π⁻ total; entry S041.858 excluded | [E6](#e6-b--ψ2sk₁1270-and-the-ψ2skππ-total-discussion-of-2026-11-17) |
| 4 | 2026-11-16/17 | the three modes that needed a decision: D1 (B⁰ → D⁻a₁⁺), D2 (D(\*)D_s0\*(2317)), D3 (D\*±D∓) | [4](#4-the-three-modes-that-need-a-decision) |
| 5 | 2026-11-18 | the cases of the case file by PDG entry, grouped, with status | [5. Cases](#5-cases) |
| 5a | 2026-11-17 | G3/G4: the direct lines of PDG totals (remainder, clamp at 0, 20 % interference term); total BF loss | [5a](#5a-g3-and-g4-the-direct-lines-discussion-of-2026-11-17) |
| 5b | 2026-11-17 | R1: findings of the first independent review | [5b](#5b-findings-of-the-independent-review-2026-11-17) |
| 5c | 2026-11-17 | what six amplitude analyses say about the non-resonant parts | [5c](#5c-what-the-amplitude-analyses-say-2026-11-17) |
| 5d | 2026-11-17 | G5 and P1: ψ(3770) and the D D̄ K totals; option P+ | [5d](#5d-g5-ψ3770-and-the-d-d̄-k-totals-2026-11-17) |
| 5e | 2026-11-17 | N2: reference columns (`dec_lines`, `fed_nodes`, `node_info`) and the node report | [5e](#5e-reference-columns-and-node-report-2026-11-17) |
| 5f | 2026-11-17 | G6: lines written with the wrong flavor (D\*∓K⁰π±, D̄\*⁰K⁺K\*⁰) | [5f](#5f-g6-lines-written-with-the-wrong-flavor-2026-11-17) |
| 5g | 2026-11-17 | R2: second independent review, 14 findings fixed, 2 refuted | [5g](#5g-second-independent-review-2026-11-17) |
| 5h | 2026-11-17/18 | G7: J/ψ Kπ, J/ψ Kππ, J/ψ ωK totals; R3: audit of the review file | [5h](#5h-g7-jψ-kπ-jψ-kππ-jψ-ωk-2026-11-17-and-the-audit-of-this-file-2026-11-18) |
| 5i | 2026-11-18 | R4: audit of the case file; new points P2–P6 with facts, options and decisions | [5i](#5i-audit-of-the-case-file-2026-11-18) |
| 5j | 2026-11-18 | implementation of P2–P5 (`nonres_direct`, `external`, `exclude_node`); exceptions 28 → 57 | [5j](#5j-implementation-of-p2p5-2026-11-18) |
| 5k | 2026-11-18 | implementation of P6 (`fold`, E22); exceptions 57 → 75 | [5k](#5k-implementation-of-p6-2026-11-18) |

There are no sections 1, 3 and 6 here: they stayed in the review file (now sections 5, 8 and 11).

---

## Record

The discussion record of piece 2, moved out of `docs/B1_PIECE2_REVIEW.md` on 2026-11-18 without
changes: sections 2 to 5k and the E6 discussion keep their text, headings and numbers. The numbers in
a section are those of its date; the current value of every line is in the review file, section 1 (now section 5).
Mentions of sections 0, 1, 3 and 6, and of "this file" in sections written before the split, refer
to the review file as it was then (its sections 0, 1, 3 and 6 are still in the review file).

The introduction of the review file before the split, kept here:


> Discussion record for the comparison of the decay file with PDG (step B1, piece 2 of
> the old plan, section B.13; plan and summary now in `docs/B1_PIECE2_REVIEW.md`). Every point has a number, the facts, the
> options, a recommendation and a decision. A decision is entered only after it was discussed and
> agreed. Status labels: OPEN (not decided), AGREED (decided, not yet implemented), DONE (implemented
> and the tables rerun).
>
> Last updated: 2026-11-18 (P2–P6 decided and implemented, sections 5i–5k).
>
> **State.** Every point of the review is decided and implemented (2026-11-16 and 2026-11-17). The
> audit of the case file (2026-11-18, section 5i) raised three new points, P2–P4, and the
> Belle/Belle II D(\*)ηπ paper a fourth, P5; the check of P2 a fifth, P6. P2–P6 are DONE
> (implemented 2026-11-18, sections 5j and 5k). P2 and P5 touch lines with a visible
> yield share. Also open, for later steps: N1 (uncertainty of lines with no PDG entry, with piece 3) and the
> semileptonic gap modes (M2 and the D(\*)ππℓν lines of G5, to be replaced by the Belle II
> recommendation).
>
> **How to read this file.** Section 1 is the decision table with the **current** value of every line it
> names. Section 3 is the register of all entries of the exceptions file. Sections 2 to 5h are the
> dated record of the discussion: the numbers there are those of the time they were written; where
> later work changed a value, section 1 gives the current one and the later section that changed it.
>
> Line numbers ("line 697") refer to `Samples/dec/DECAY_BELLE2_rel08.DEC`. Most are in the B⁰ and B⁺
> blocks; anti-B lines (B̄⁰ 2000–3999, B⁻ 5500–7299) are named only where a decision concerns them.
>

## 2. Method points

### M1. Order of the sources

*Terms.* A **product entry** is a PDG entry for a decay chain, quoted as one number:
B(B⁰ → D₁⁻ ℓ⁺ν) × B(D₁⁻ → D̄\*⁰π⁻) = (2.85 ± 0.25)·10⁻³. A **multi-body entry** ("node") is a PDG
entry for a final state, whatever produced it: B(B⁰ → D̄\*⁰π⁻ ℓ⁺ν) = (5.44 ± 0.28)·10⁻³. This one
*includes* D₁, D′₁ and D₂\* decaying to D̄\*⁰π⁻, plus any non-resonant part.

*Why the order matters.* The decay-file line D₁⁻ ℓ⁺ν appears in both entries: directly in the
product entry, and as one of several contributors to the multi-body entry. One of the two has to
set its c.

- Multi-body entry first (the plan as written): D₁, D′₁ and D₂\* ℓν all receive the *same* c = 0.74,
  the ratio of the D̄\*⁰π⁻ℓν entry to the sum of everything in the decay file that feeds it.
- Product entry first (as implemented): each state gets its own c from its own measurement.

| B⁰ line | dec line (e, μ) | c, product first | c, multi-body first |
|---|---|---|---|
| D₁⁻ ℓ⁺ν | 368, 392 | 0.96 ± 0.07 | 0.74 ± 0.04 |
| D′₁⁻ ℓ⁺ν | 370, 394 | 0.93 ± 0.21 | 0.74 ± 0.04 |
| D₂\*⁻ ℓ⁺ν | 371, 395 | 0.84 ± 0.09 | 0.74 ± 0.04 |

*Recommendation.* Product first. It is the more specific measurement, and it gives what you expect:
a different c for each D\*\* state.

*Decision:* AGREED (2026-11-17). Product entries set the c of the D\*\* lines. Your reason, which
is stronger than "order": the multi-body entry is an inclusive rate (sum over the intermediate
states) and must not be used for a single resonance line at all; like is compared with like. A
multi-body entry is the right comparison only for a decay-file line that is itself that inclusive
final state.

*To confirm before implementing: how far the rule reaches.* As coded, a resonance line **without**
its own exact or product entry still takes a c from a multi-body entry (what is left of the total
after the measured lines). Applying your rule everywhere means: such a line gets no c (class
`none`, c = 1). That would settle by rule G3 (D′₁ρ⁺ c = 17, D′₁π⁺ c = 79), the resonance lines of
G7 (J/ψ K₂\*, J/ψ K′₁) and most of the 33 small cases. The direct lines would still be compared
with the total minus the measured resonance lines.

*Confirmed and implemented (2026-11-17).* The rule applies everywhere. A resonance line without
its own exact or product entry is flagged `unmeasured`: class `none`, c = 1, σ_c = 1 (100 %).
Details and effects: section 2a.

### M2. Non-resonant D(\*)π ℓν lines

*Facts.* The decay file has non-resonant lines B → D(\*)π ℓν (Goity–Roberts model, 0.092 % each for
the charged-pion modes in B⁰, 0.100 % in B⁺; B⁰: lines 374–377 (e) and 398–401 (μ); B⁺: lines 4006–4009 and 4033–4036). PDG has **no** measurement of the non-resonant part: its D(\*)π ℓν entries
are totals that include the D\*\* states. So the only way to get a c for these lines is by
subtraction: total minus the D\*\* products. That subtraction does not work (cases C2, C4, C8):

- D̄\*⁰π⁻ ℓν (C2): the three D\*\* products already add up to more than the total. Nothing is left;
  the code falls back to a crude ratio (c = 0.74) that has no physical meaning for this line.
- D̄⁰π⁻ ℓν (C4): the decay file's D₀\* ℓν is five times above PDG's upper limit, so it was held at
  c = 1; the subtraction then gives the non-resonant line c = 2.45.

*Options.*
1. Treat the non-resonant D(\*)π ℓν lines as **not measured** (class `none`, c = 1). They then
   belong with the gap modes, with a wide prior (piece 4). The D\*\* lines keep their product c.
2. Keep the subtraction results.

*Recommendation.* Option 1. It matches your statement that the D\*\* ℓν resonances and the
non-resonant D\*π ℓν must not be mixed, and it avoids numbers that only reflect inconsistencies
between PDG entries. Implemented as one exception per entry ("do not derive c for non-resonant
lines from this total").

*Related question for you.* B⁰ → D₀\*⁻ ℓ⁺ν (lines 369, 393; B⁺: 4001, 4028): the decay file has 0.362 % × B(D₀\* → D̄⁰π⁻) 0.667 =
0.241 %; PDG gives an upper limit of 0.044 % for this product (S042.418). In B⁺ the same product is
measured, (0.090 ± 0.054) %, c = 0.35 ± 0.21. Should the B⁰ line follow the B⁺ measurement
(isospin), stay at c = 1 with a wide prior, or be scaled to the limit?
(These were three alternatives. "Isospin" means: the B⁰ line takes the c of the B⁺ line,
0.35 ± 0.21; c = 1 was a different option.)

*Decision:* AGREED for now (2026-11-17). Option 1: the non-resonant D(\*)π ℓν lines are class
`none`, c = 1, and go with the gap modes (wide prior, piece 4); the D\*\* lines keep their product
c. B⁰ → D₀\*⁻ℓ⁺ν takes the B⁺ value by isospin, c = 0.35 ± 0.21. The Belle II treatment of the gap
modes will be discussed after the BB̄ background study, and this point is revisited then.

*Three things to know about the isospin choice.*
- With c = 0.35 the B⁰ product is 0.084 ± 0.051 %, still above PDG's upper limit of 0.044 %
  (S042.418), by 0.8σ of the B⁺ error. The line keeps the flag `above_limit`.
- The D̄⁰π⁻ℓν total (C4) then fails to close from the other side: the decay file gives about
  0.29 % after c against PDG's 0.364 ± 0.020 % (about −3.5σ; estimate by hand, to be confirmed by
  the rerun). The missing 0.07 % is where a larger non-resonant part would go.
- It needed a new action in the exceptions file, `isospin` (added 2026-11-17).

*Implemented (2026-11-17).* You accepted that the B⁰ value stays above the limit. Ten new entries
in the exceptions file: eight `force_class` (the non-resonant lines, e and μ) and two `isospin`
(D₀\*⁻ e and μ). Check of all isospin pairs: section 2b.

### M3. Which c may become weights

AGREED in principle (2026-11-16): c from exact and product matches, and from node matches without a
warning flag, are candidates for weights; flagged modes keep c = 1 with a wider prior. The flagged
cases are discussed one by one first (section 5). Final rule: piece 4.

### M4. PDG table for D decays

*Question.* Should the D-meson branching fractions be cached and compared as well?

*Facts.* The B-level comparison does not need them: the stored truth is the B's direct daughters.
What the D decays do affect:

- D⁺ → K⁻π⁺π⁺ (decay file 9.38 %): a common factor of every component with a D⁺, signal and
  normalization included. It largely cancels in R(D).
- The chains that end in a D⁺: D\*⁺ → D⁺π⁰/γ (32.3 % in the decay file), D\*\* → D(\*)π, D_s\*\* → D K.
  A wrong value there changes how many D⁺ a given B decay delivers. This acts the same way on all B
  modes with that parent.
- Inclusive D → K_L X and D → ℓ X rates: these matter for the K_L check (Part C) and for the
  cascade leptons, not for step B1.

*Recommendation.* Not now. For Part B a short check of the few chain BFs listed above against PDG
is enough (an hour of work, a table in the working document). A cached D table becomes useful for
Part C (K1 needs the inclusive D → K⁰ X rates) and can be built then with the same code
(`build_pdg_table` would need a parent argument; the parents are fixed in `PDG_PARENTS`).

*Decision:* AGREED (2026-11-17): not now. The short check of the chain BFs is still to do.

## 2a. What the implementation of M1 and M2 changed (2026-11-17)

*The rule as coded.*
1. A line with an exact or a product entry takes its c from it (unchanged).
2. A multi-body PDG entry gives a c only to its **direct line** (the decay-file line with exactly
   that final state): the entry minus everything else that feeds it. In that subtraction a line
   with a c enters with its c and error; a line without a c enters with c = 1 ± 1; a line that the
   decay file puts above its own PDG limit enters as limit/2 ± limit/2.
3. A line that reaches a measured total only through a resonance, and has no entry of its own, is
   `unmeasured`: class `none`, c = 1, σ_c = 1.
4. The switch for the old order (`PRODUCT_BEFORE_NODE`) is removed.

*Numbers.* 131 final states of the B⁰ and B⁺ blocks changed their c or its source:

| Change | Final states |
|---|---|
| c from a total → `unmeasured` (c = 1 ± 1) | 85 |
| c from a total → class `limit` (c = 1; the line has its own upper limit) | 20 |
| direct line: c recomputed (other lines now enter with c = 1 ± 1) | 24 |
| limit → isospin (D₀\*⁻ e, μ) | 2 |

16 of the 85 `unmeasured` final states have a yield share above 0.05 %. The extreme values are
gone: D′₁ρ⁺ (line 4321, was c = 17), D′₁⁻π⁺ (line 737, was c = 79). `c_extreme` remains on the four
D_s0\* lines (D2), D₀\*⁻π⁺ (E2), D̄⁰π⁺π⁻ (C12) and a few lines below 0.03 %.

*Two consequences that go beyond what you asked.* Confirmed on 2026-11-17.

1. **A direct line whose remainder is unusable gets no c.** Before, when "total minus the rest"
   was negative or more than 100 % uncertain, all lines of the total were scaled by PDG / MC, with
   the small PDG error. Scaling the resonance lines is now excluded, and scaling the direct line
   alone neither closes the total nor has a meaningful error (the objection you raised for line
   4108). Such a direct line is now `unmeasured` too, with the flag `remainder_unstable`: 20 final
   states. The largest: D⁺D⁻K⁺ (line 4216, 2.4 %, was 0.50), D⁻π⁺π⁺ (4301, 0.5 %, was 0.90),
   D\*⁻K⁰π⁺ (797, 0.1 %, was 0.58), D̄\*⁰K⁺K̄\*⁰ (4345, 0.1 %, was 0.83), D̄\*⁰π⁺π⁻ (693, was 0.39), J/ψK⁰π⁺ (B⁺, 4070, was 0.50),
   J/ψK⁺π⁻ (440, was 0.65), J/ψK⁰π⁺π⁻ (453, was 0.22).
2. **Totals are no longer forced to close.** With c = 1 on the unmeasured lines the decay-file sum
   can stay away from the PDG total; the flag `node_not_closed` records it. For the D(\*)π ℓν totals
   after M2:

| PDG total | PDG | Decay file after c | Pull |
|---|---|---|---|
| S042.311, B⁰ → D̄⁰π⁻ℓν | 0.364 ± 0.020 % | 0.292 % | −3.5σ |
| S042.312, B⁰ → D̄\*⁰π⁻ℓν | 0.544 ± 0.028 % | 0.689 % | +5.2σ |
| S041.418, B⁺ → D⁻π⁺ℓν | 0.382 ± 0.020 % | 0.349 % | −1.6σ |
| S041.419, B⁺ → D\*⁻π⁺ℓν | 0.542 ± 0.028 % | 0.652 % | +3.9σ |

   The D\*π totals are exceeded by the D\*\* products alone plus the non-resonant line; the Dπ
   totals are undershot. This is the inconsistency between PDG entries noted under M2, now visible
   instead of absorbed into the non-resonant line. Input for the gap-mode discussion.

*Sample composition.* The class "c from a multi-body total" shrinks, "no c" grows by the same
amount; at most 0.8 % of the yield moves (hadB, CC-comb: 9.3 % → 8.5 %; hadB, SR: 10.1 % → 9.6 % for the node class).

*Tests.* `scripts/tests/test_pdg_match.py`: 30 tests pass (one new, for the isospin action and
check; the tests of the old rule were rewritten to the new one). `test_decay_table.py`: 15 pass.

## 2b. Isospin pairs (2026-11-17)

*What was checked.* For transitions that conserve isospin, the B⁰ and the B⁺ decay with u and d
exchanged have the same width, so B(B⁺) / B(B⁰) = τ(B⁺)/τ(B⁰) = 1.076. This holds for semileptonic
decays to charm (b → cℓν) and for b → cc̄s decays (two charm hadrons or a charmonium, with a D_s or a
kaon). It does **not** hold for b → cūd (D\*\*π, Dρ, …), where other amplitudes differ between B⁰ and
B⁺; those are not paired. Function `isospin_report`; table `b_mode_isospin_check.csv`.

| | Pairs | Of which semileptonic |
|---|---|---|
| both lines have their own c | 53 | 16 |
| only the B⁺ line | 9 | 2 (D₀\*ℓν e, μ: the exception) |
| only the B⁰ line | 6 | 0 |
| neither | 86 | 24 |

*Consistency where both are measured.* χ² = 62 for 53 pairs (the e and μ rows are the same
measurement twice); no pair beyond 2.5σ. The largest: χ_c2K⁺π⁻ / χ_c2K⁰π⁺ (2.5σ), J/ψK⁰ / J/ψK⁺
(2.0σ; B⁺/B⁰ = 1.14, i.e. 1.06 ± 0.03 times the expected 1.076), D₂\*ℓν (2.0σ, B⁺ 26 ± 16 % above
1.076 × B⁰), D⁻D\*⁺K⁰ / D̄⁰D\*⁰K⁺ (1.9σ), D⁻D⁰K⁺ / D̄⁰D⁺K⁰ (1.6σ); D′₁ℓν: B⁺ 36 % below 1.076 × B⁰, 1.2σ.
(Column `r_pdg` is the ratio divided by 1.076.)
PDG is consistent with isospin at the level of its errors, so using it for D₀\* is supported.

*The decay file itself.* For 53 of the 154 pairs the decay file's own ratio is more than 10 % away
from 1.076 (for example D̄\*⁰D\*⁰K⁺ / D\*⁻D\*⁺K⁰: 1.39 = 1.29 × 1.076; D̄⁰D⁰K⁺ / D⁻D⁺K⁰: 1.93 = 1.80 × 1.076;
column `r_mc` is B⁺/B⁰ divided by 1.076). In most of them
each line follows its own PDG value. Column `r_mc`.

*Candidates for the same exception* (one line measured, the partner not), by yield share:

| Unmeasured line (dec line) | Share % | Now | Partner | c by isospin |
|---|---|---|---|---|
| B⁰ → ψ(3770)K⁰ (592–594) | 0.8 | limit, c = 1, above its limit | B⁺ → ψ(3770)K⁺ (4162), exact 0.89 ± 0.23 | 0.84 |
| B⁺ → D⁺D⁻K⁺ (4216) | 2.4 | `unmeasured` | B⁰ → D⁰D̄⁰K⁰ (658), from its total 0.77 ± 0.47 | 1.02 |
| B⁰ → ψ(2S)K⁰π⁺π⁻ (492) | 0.01 | `unmeasured` | B⁺ → ψ(2S)K⁺π⁺π⁻ (4105), 0.67 ± 0.35 | 1.36 |
| B⁰ → η_c(2S)K⁰, B⁺ → χ_c0K\*⁺ and eight more charmonium lines | < 0.01 | | | |

Nothing is applied to these; the first is the only one with a visible share and a partner with an
exact entry.

## 2c. D1, D2 and ψ(3770)K⁰ implemented (2026-11-17)

Three new exception actions were needed: `direct_line` (a resonance line that stands for the final
state of a PDG total), `extra_uncertainty` (a relative uncertainty added in quadrature to σ_c), and
the `isospin` action now transfers the corrected BF with the lifetime ratio (BF(B⁺) = 1.076 ×
BF(B⁰)) instead of copying c. For D₀\*ℓν this changes nothing visible (0.346).

| Point | Line (dec line) | Before | Now |
|---|---|---|---|
| D1 | B⁰ → D⁻a₁⁺ (697) | exact S042.93: 0.56 ± 0.30 | total S042.88: 1.06 ± 0.11; the total closes |
| D2 | B⁰ → D⁻D_s0\*⁺ (790) | 0.143 ± 0.022 | 0.143 ± 0.036 |
| D2 | B⁰ → D\*⁻D_s0\*⁺ (791) | 0.085 ± 0.034 | 0.085 ± 0.038 |
| D2 | B⁺ → D̄⁰D_s0\*⁺ (4339) | 0.104 ± 0.019 | 0.104 ± 0.028 |
| D2 | B⁺ → D̄\*⁰D_s0\*⁺ (4340) | 0.053 ± 0.041 | 0.053 ± 0.042 |
| I1 | B⁰ → ψ(3770)K⁰ (592–594) | limit, c = 1 | isospin: 0.84 ± 0.21 |

*D1, why a new action.* Under M1 a resonance line takes nothing from a total. D⁻a₁⁺ is the
exception by construction: the decay file's direct D⁻π⁺π⁺π⁻ line (699) has BF 0,
and its comment and that of the a₁ line (697) say the a₁ line stands for the whole final state. The `direct_line` entry states this for S042.88; S042.93 is
excluded.

*D2.* 20 % of c is added in quadrature, as agreed. Strictly the effect is one-sided: if
B(D_s0\* → D_sπ⁰) is below 100 %, c can only be larger, by up to 25 %.

*Side effects, all expected from the mechanism but worth knowing.*
- **D⁻K⁺K̄\*⁰ (line 795, 0.43 % share): c = 0.81 → 0.35 ± 0.14.** The decay file sends 5 % of the a₁⁺
  to K̄\*⁰K⁺, so D⁻a₁⁺ alone gives 0.053 % of D⁻K⁺K̄\*⁰, against PDG's total of 0.077 ± 0.006 %
  (S042.218). With the a₁ line at c = 1.06, little is left for the direct line (0.058 % in the
  decay file). This is the side effect announced under D1; the direct line carries the correction.
- **D⁻D⁺K⁰ (line 652, 3.4 % share): c = 0.94 → 0.78 ± 0.23.** The ψ(3770)K⁰ part of this total was
  counted as half its PDG limit; with the isospin value it is larger, so less is left for the
  direct line.
- **D⁰D̄⁰K⁰ (line 658, 0.05 %): c = 0.77 → `unmeasured`.** Same cause: the ψ(3770)K⁰ part now takes
  most of the total (0.027 ± 0.011 %), and the rest is more than 100 % uncertain.
- ψ(3770)K⁰ keeps the flag `above_limit`: after the correction its D⁰D̄⁰ product (2.1·10⁻⁴) is still
  above the limit S042.393 (1.23·10⁻⁴); the D⁺D⁻ product (1.66·10⁻⁴) is now below S042.394
  (1.88·10⁻⁴). (Corrected after review, R1.7.)

*Case numbers.* The case file is regenerated after every change and its numbering follows the
ranking, so the numbers C1–C18 of 2026-11-16 no longer apply. From here on, cases are referred to
by their PDG entry (section 5).

*Independent review.* Findings in section 5b.

### E6. B⁺ → ψ(2S)K₁(1270)⁺ and the ψ(2S)K⁺π⁺π⁻ total (discussion of 2026-11-17)

*Facts.*
- Line 4105: ψ(2S)K⁺π⁺π⁻, PHSP, 4.341·10⁻⁴. Equal to PDG's total S041.144,
  (4.34 ± 0.54)·10⁻⁴, to all digits.
- Line 4108: ψ(2S)K₁⁺, PHSP, 4.0·10⁻⁴ (a round number, no comment in the file). The decay file
  sends 35.7 % of the K₁⁺ to K⁺π⁺π⁻ (ρ⁰K⁺ 14 %, K\*⁰π⁺ 10.67 % × 2/3, K⁺π⁺π⁻ 14.44 %, ωK⁺ 11 % × 1.5 %).
  So line 4108 adds 1.43·10⁻⁴ of ψ(2S)K⁺π⁺π⁻ on top of line 4105: 5.77·10⁻⁴ in all, 1.33 times
  the PDG total. This is the double counting you describe.
- The other 64.3 % of line 4108 (2.57·10⁻⁴) ends in ψ(2S)K⁰π⁺π⁰, ψ(2S)K⁺π⁰π⁰ and ψ(2S)K⁺π⁺π⁻π⁰.
  PDG has no entry for these; the decay file also has direct lines for the first two (4107 and
  4106, 1.0·10⁻⁴ each). This part is not double counted against any measurement.
- PDG lists, from the amplitude analysis (LHCb, JHEP 01 (2025) 054, arXiv:2407.12475): ψ(2S)K₁(1270)⁺
  × B(K₁ → K⁺π⁺π⁻) = (3.30 ± 0.80)·10⁻⁵ (S041.858), next to "(P-wave)" 3.26·10⁻⁵ and "(D-wave)"
  2.96·10⁻⁵, and seventeen more components (S041.852–857, S041.861–871: K₁(1400), K\*(1410), K\*(1680), K(1460),
  K₂\*(1430), ψ(4360) and exotic states).
- **Checked against the paper (2026-11-17, PDF provided by you).** Table 1 of the paper gives
  the fit fractions of the 53 amplitudes. The K₁(1270)⁺ appears three times: "B⁺ → ψ(2S)K₁(1270)⁺"
  7.60 ± 0.85 ± 1.35 %, "B⁺[P] → …" 7.52 ± 0.60 ± 1.08 %, "B⁺[D] → …" 6.81 ± 0.45 ± 1.18 %; the
  text says the K₁(1270)⁺ is "produced in S-, P- and D-wave B⁺ decays". Multiplied by the total
  4.34·10⁻⁴ these are exactly the three PDG values. So S041.858 is the **S-wave only**, as exception
  E6 assumed. The whole K₁(1270)⁺ is the sum, 21.9 %, plus the S–D interference term of table 15
  (+2.0 %): 22–24 % of the total, (9.5–10.4)·10⁻⁵, with an uncertainty of about 15 % from the fit
  fractions. No P–S or P–D interference term is listed above the table's 0.3 % threshold.
- In the B⁰ block the analogous lines are 492 (ψ(2S)K⁰π⁺π⁻, 2.0·10⁻⁴) and 495 (ψ(2S)K₁⁰,
  4.0·10⁻⁴); together 3.43·10⁻⁴ against PDG's 2.8·10⁻⁴ (S042.615). There the direct line is not a
  copy of the total.
- Largest yield share of these lines: 0.02 %.

*Options.*

| # | Line 4108, ψ(2S)K₁⁺ | Line 4105, direct | Total K⁺π⁺π⁻ | Remark |
|---|---|---|---|---|
| 1 (your proposal) | c = 0 | c = 1.00 ± 0.12 (total) | closed | removes also the 2.57·10⁻⁴ that goes to the unmeasured final states; no K₁ at all, while the paper finds it to be the largest conventional contribution (22–24 %) |
| 2 | c = 0.67–0.73 from the three waves together | total minus the K₁ part: c = 0.76–0.78 | closed | the rule of M1 applied to both lines; needs a hand-made sum of S041.858–860 |
| 3 (as coded now) | 0.75 ± 0.09 | 0.75 ± 0.09 | closed | one common factor from the total |

Using S041.858 alone (c = 0.23) is ruled out by the paper: it is one of three waves.

*Assessment of your reasoning.* Both findings hold: the PHSP model of line 4105 cannot describe
the resonant structure (a shape issue), and line 4108 double counts the K⁺π⁺π⁻ part of line 4105.
Two reservations on c = 0: it also removes the 64 % of the K₁ line that is not double counted, and
the paper measures a large ψ(2S)K₁(1270)⁺ component. With the paper's numbers, the like-for-like
comparison of M1 (option 2) gives c ≈ 0.7 for line 4108 and c ≈ 0.77 for line 4105, which is what
the code already does with one common factor (option 3: 0.75 for both). The decay file's K₁ share
of the K⁺π⁺π⁻ final state (1.43 / 5.77 = 25 %) happens to agree with the measured 22–24 %; only
the sum is 33 % too high.

*Where the same pattern occurs.* Searched for: a direct line whose BF equals the PDG total within
5 %, while resonance lines add at least 5 % of the total on top. 24 PDG entries. Those with a
yield share of at least 0.02 %:

| PDG total | Direct line (dec line) | Resonance lines on top (dec line), as a fraction of the total | MC / PDG | Share % | Case | How the code resolved it then (before G3/G4, P1 and G6; current values in section 1) |
|---|---|---|---|---|---|---|
| S041.339, B⁺ → D\*⁻D\*⁺K⁺ | 4219 | ψ(4160)K⁺ (4171) 0.12 | 1.12 | 24.4 | – | resonance keeps its exact c (0.99); direct line c = 0.88 |
| S042.264, B⁰ → D⁻D⁺K⁰ | 652 | ψ(3770)K⁰ (592–594) 0.26 | 1.26 | 3.4 | – | resonance has only a limit (c = 1); direct line c = 0.94 |
| S041.336, B⁺ → D⁻D⁺K⁺ | 4216 | ψ(3770)K⁺ (4162) 0.91, ψ(4160)K⁺ (4171) 0.09 | 2.00 | 2.4 | C5 | resonance exact c = 0.89; direct line c = 0.50 (unstable) |
| S041.332, B⁺ → D̄⁰D⁰K⁺ | 4210 | ψ(3770)K⁺ (4162) 0.18 | 1.19 | 1.7 | – | direct line c = 0.83 |
| S042.313, B⁰ → D⁻K⁰π⁺ | 799 | D⁻K\*⁺ (755) 0.61 | 1.61 | 0.30 | – | resonance exact c = 1.00; direct line c = 0.39 |
| S042.239, B⁰ → D̄\*⁰π⁺π⁻ | 693 | D₁⁻π⁺ (736), D̄\*⁰ρ⁰ (779), D′₁⁻π⁺ (737), D₂\*⁻π⁺ (739): 1.58 | 2.58 | 0.26 | C9 | not resolved (27 times the total after c) |
| S042.314, B⁰ → D\*⁻K⁰π⁺ | 797 | D\*⁻K\*⁺ (754) 0.73 | 1.73 | 0.11 | C10 | resonance exact c = 1.00; direct line c = 0.58 |
| S042.1, B⁰ → D̄⁰π⁺π⁻ | 692 | D̄⁰ρ⁰ (778), D₀\*⁻π⁺ (738), D₂\*⁻π⁺ (739): 0.88 | 1.88 | 0.09 | C12 | resonances keep exact / product c; direct line c = 0.28 |
| S041.528, B⁺ → J/ψ ωK⁺ | 4087 | J/ψK₁⁺ (4079) 0.62 | 1.67 | 0.07 | – | resonance exact c = 1.00; direct line c = 0.36 |
| S042.440, B⁰ → J/ψ ωK⁰ | 464 | J/ψK₁⁰ (457) 0.62 | 1.69 | 0.06 | C17 | direct line c = 0.33 |
| S042.211, B⁰ → J/ψK⁰π⁺π⁻ | 453 | J/ψK⁰ρ⁰ (468), J/ψK\*⁺π⁻ (469), J/ψK₁⁰ (457), …: 3.6 | 4.63 | 0.06 | C14–C16 | not resolved |
| S042.161, B⁰ → Λ̄_c⁻pπ⁺π⁻ | 816 | Σ̄_c\*⁻⁻pπ⁺ (817) 0.12 | 1.14 | 0.05 | – | resonance exact c = 0.84; direct line c = 0.89 |
| S041.144, B⁺ → ψ(2S)K⁺π⁺π⁻ | 4105 | ψ(2S)K₁⁺ (4108) 0.33 | 1.33 | 0.02 | – | E6 |

The other eleven are below 0.02 % (charmless, baryonic, χ_c2). In every row but E6, S042.264 and the two
unresolved ones the resonance line has a measurement of its own, so it is kept and the direct
line is reduced to "total minus resonances" (option 2 above). In S042.264 the resonance line ψ(3770)K⁰
(592–594) had only the product limits S042.393 and S042.394 (it later took its c by isospin, E11). E6 is the only row where the
resonance line has no entry of its own in use, and that only because exception E6 removed it.

*After your reply of 2026-11-17* (c = 0 withdrawn; c = 0.75 ± 0.09 on line 4108 not supported,
its error being that of the total, not of a measurement of the K₁ line). Agreed. The M1 rule now
gives, with exception E6 unchanged:

| Line | Result | Where it comes from |
|---|---|---|
| 4108, ψ(2S)K₁⁺ | `unmeasured`, c = 1 ± 1 | no entry of its own in use (S041.858 is one of three waves) |
| 4105, ψ(2S)K⁺π⁺π⁻ | c = 0.67 ± 0.35 | total (4.34 ± 0.54)·10⁻⁴ minus the K₁ part (1.43 ± 1.43)·10⁻⁴ |

The total closes exactly. The value for line 4105 lies between your two acceptable choices (1 and
0.75), with an error that reflects the unknown K₁ part. The paper's K₁(1270) fraction (22–24 %,
c ≈ 0.7 for line 4108) is inside the 1 ± 1.

An alternative that uses the paper: give line 4108 the sum of the three waves by hand,
c ≈ 0.70 ± 0.15, and line 4105 then gets 0.77 ± 0.14. It needs an exception that carries a value
not in PDG as one entry. Not recommended for a 0.02 % mode.

*Recommendation.* Accept the rule's result above; nothing more to implement.

*Decision:* DONE (2026-11-17), confirmed: the rule's result stands.

## 4. The three modes that need a decision

### D1. B⁰ → D⁻ a₁⁺ (case C1)

- Decay file, line 697: 1.071 %, with the comment "Interpreting D3pi BF as fully (D- a1(->3pi))
  decay". With B(a₁⁺ → π⁺π⁺π⁻) = 0.5175 from the decay file this gives 0.554 % of D⁻π⁺π⁺π⁻.
- PDG entries:

| PDG entry | Value | Note |
|---|---|---|
| S042.88, D⁻π⁺π⁺π⁻ (total) | (0.598 ± 0.061) % | PDG fit, 10 % precision |
| S042.89, non-resonant part | (0.39 ± 0.19) % | old measurement |
| S042.91, D⁻π⁺ρ⁰ | (0.11 ± 0.10) % | old measurement |
| S042.93, D⁻ a₁(1260)⁺ | (0.60 ± 0.33) % | old measurement, 54 % error |

- The automatic rule takes the entry with the same particles, S042.93: c = 0.56 ± 0.30. After that
  the decay file has only 0.32 % of D⁻3π, 4.5σ below the total.
- Using the total instead: c = 1.06 ± 0.11.
- The mode is up to 15 % of the exclusive yield in one table.

*Options.* (1) total S042.88, c = 1.06 ± 0.11; (2) direct entry, c = 0.56 ± 0.30; (3) c = 1 with a
wide prior.

*Recommendation.* Option 1: it is the measurement the decay-file authors used, and by far the most
precise. Side effect to accept or not: excluding the old sub-entries S042.91 and S042.93 changes one
other line, D⁻K⁺K̄\*⁰ (line 795, BF 0.058 %, share up to 0.43 %), from c = 0.81 to about 0.40 (implemented with only S042.93 excluded: 0.35, see 2c); to be checked when the
exception is written. Separate remark: the decay file makes all D⁻3π through the a₁, while PDG's old
sub-entries suggest a sizeable non-resonant part. That is a shape question (`resonance_mismatch`
type), not a rate question.

*Decision:* AGREED (2026-11-17): option 1, c = 1.06 ± 0.11 from the total S042.88. The side effect
on D⁻K⁺K̄\*⁰ (line 795) is reported when the exception is written.

### D2. B → D(\*) D_s0\*(2317)

| Line | Decay file | PDG product with D_s0\* → D_s π⁰ | c |
|---|---|---|---|
| B⁰ → D⁻ D_s0\*⁺ (790) | 0.738 % | (0.105 ± 0.016) % | 0.143 ± 0.022 |
| B⁰ → D\*⁻ D_s0\*⁺ (791) | 1.769 % | (0.150 ± 0.060) % | 0.085 ± 0.034 |
| B⁺ → D̄⁰ D_s0\*⁺ (4339) | 0.762 % | (0.079 ± 0.014) % | 0.104 ± 0.019 |
| B⁺ → D̄\*⁰ D_s0\*⁺ (4340) | 1.706 % | (0.090 ± 0.070) % | 0.053 ± 0.041 |

- The four decay-file values equal the PDG values of the D_s\*⁺ modes (D⁻D_s\*⁺ 0.738 %,
  D\*⁻D_s\*⁺ 1.769 %, …) to all digits: they were copied onto the wrong lines.
- The decay file sends D_s0\* → D_s⁺π⁰ in 100 % of the cases (D K is commented out). PDG gives
  B(D_s0\* → D_s π⁰) = 100 +0/−20 %, so c could be up to 25 % larger, still about 0.1.
- These modes reach 0.8–10 % of the exclusive yield (B⁰ lines 7–10 %, B⁺ lines 0.8–1.8 %), and your `PDG_CORRECTIONS` already applies exactly
  these four ratios.

*Recommendation.* Keep them as weights, now with their uncertainties, and add the −20 % of the
sub-decay as an extra uncertainty on c. The D_s⁺π⁰ final state itself contains no D⁺ from the
D_s0\*, so the D⁺ in these events is the other D; the correction is a pure rate change.

*Decision:* AGREED (2026-11-17): the four product c are kept as weights, with their uncertainties
and the −20 % of B(D_s0\* → D_s π⁰) as an extra uncertainty on c.

### D3. B⁰ → D\*⁺D⁻ and D\*⁻D⁺

- Decay file, lines 613 and 614: 0.0305 % each, 0.061 % together.
- PDG has two entries: S042.155 "D\*(2010)⁺D⁻" = (6.12 ± 1.53)·10⁻⁴ and S042.511 "D±D\*∓
  (CP-averaged)" = (6.14 ± 0.58)·10⁻⁴.
- Read literally, S042.155 is one charge state: that line would get c = 2.0 and the other no c.
- Both PDG values equal the *sum* of the two decay-file lines. The experiments measure the two
  charge states together. So I read both entries as the sum: both lines c = 1.01 ± 0.10 (E4, E5).
- **Checked against the source (2026-11-16).** The value of S042.511 is the Belle measurement
  M. Röhrken et al., arXiv:1203.6647: B(B⁰ → D\*±D∓) = (6.14 ± 0.29 ± 0.50)·10⁻⁴; the two errors in
  quadrature give the ±0.58 of the PDG entry. In the paper:
  - the signal is one yield, 886.8 ± 39.3 events "in all reconstructed modes combined", from B
    candidates built from a D\*⁺ and a D⁻ with charge conjugates implied (its ref. 18), i.e. D\*⁺D⁻
    and D\*⁻D⁺ together;
  - one branching fraction is derived from that yield and the number of BB̄ pairs;
  - the text states that D\*⁺D⁻ and D\*⁻D⁺ are not CP eigenstates and that the decay has four
    flavor-charge configurations (its Eq. 2), all of which enter the sample.
  So the number is the **sum** of the two charge states, averaged over B⁰ and B̄⁰ ("CP-averaged" in
  PDG's wording). The paper has no sentence that says "sum" in so many words; the conclusion
  follows from how the yield is defined.
- This agrees with the decay file: 2 × 0.0305 % = 0.061 %.
- S042.155 (6.12 ± 1.53)·10⁻⁴ comes from other, older measurements, which were not checked. It is
  less precise by a factor 2.6, and S042.511 alone fixes both lines, so it is not needed.

*Decision:* AGREED (2026-11-16). Both lines take c = 1.01 ± 0.10 from S042.511 as the sum (E4).
S042.155 stays excluded (E5); if its sources turn out to be the single charge state, the conclusion
does not change, because it would then be superseded by the more precise sum.

## 5. Cases

The cases are in `docs/B1_PIECE2_CASES.md`, with all numbers and the decay-file line of every mode.
The file is regenerated after each change and the cases are renumbered, so they are identified here
by their PDG entry. Present state (2026-11-18, after the case-file audit of section 5i): 17 cases in
full, 40 small ones; the case number in brackets is the present one.

| Group | PDG entry (case now) | dec lines | What is common | Status |
|---|---|---|---|---|
| G1 | S042.88 D⁻π⁺π⁺π⁻ (no longer a case) | 697 | D⁻a₁⁺ against the D⁻3π total | DONE (D1) |
| G2 | S041.419 (1), S042.312 (2), S042.311 (4) D(\*)πℓν | 374, 376, 398, 400; 4006, 4008, 4033, 4035 | non-resonant D(\*)πℓν | DONE (M2); the totals stay open by decision |
| G3 | S042.239 D̄\*⁰π⁺π⁻ (8); S041.215 D̄₁⁰ρ⁺ (an upper limit), S041.12, S042.19 no longer cases | 4319, 4321, 4315; 736, 737, 739; 693, 779 | D\*\*ρ, D\*\*π lines that took c = 17 and 79 from what was left of a total | DONE (2026-11-17), section 5a |
| G4 | S041.14 D⁻π⁺π⁺ (7), S042.1 D̄⁰π⁺π⁻ (11) | 4301, 4316, 4314; 692, 778, 738, 739 | direct line plus resonances exceed the total | DONE (2026-11-17), section 5a |
| G5 | S041.336 D⁻D⁺K⁺ (5), S042.609 D⁰D̄⁰K⁺π⁻ (6), S042.556 D⁻π⁺π⁻ℓν (3) | 4216, 4162, 4171; 597–600, 602, 674; 379, 403, 4011, 4038 | ψ(3770) feeding D D̄ K totals; Dππℓν direct lines | DONE (2026-11-17), section 5d |
| G6 | S042.314 D\*⁻K⁰π⁺ (9), S041.289 D̄\*⁰K⁺K̄\*⁰ (10) | 797, 798, 754; 4345, 4349, 5888, 5892 | lines written with the wrong K\*⁰ / K⁰ flavor (`flavor_twin`) | DONE (2026-11-17), section 5f |
| G7 | S041.612 (12), S041.19 (13), S041.528 (14), S042.211 (15), S042.440 (16), S042.4 (17); S042.212, S042.213 close and are no longer cases | 4067–4087; 433–436, 440, 453, 457–459, 464, 468, 469 | J/ψ Kπ, J/ψ Kππ and J/ψ ωK: PDG's sub-entries do not add up to its totals | DONE (2026-11-17), section 5h |

Decisions per group:

| Group | Decision | Reason |
|---|---|---|
| G3, G4 | every direct line takes the remainder of its total, clamped at 0; σ_c adds 20 % of the subtracted part (option 1b); B⁺ → D̄₁⁰ρ⁺ at limit/2 ± limit/2 | the non-resonant part is in general only a remainder (your proposal; exceptions: P2); resonance lines take nothing from a total (M1) |
| G5 | P1 option P+; B⁰ → D⁰D̄⁰K⁺π⁻ kept; Dππℓν direct lines keep the remainder | the per-channel ψ(3770)K⁺ entries follow the newer analyses; D⁰D̄⁰K⁺π⁻ has no direct line; the decay file built the Dππℓν lines as this remainder |
| G6 | D\*∓K⁰π± as a charge sum; the two ΔS = 2 lines vetoed; anti-B lines with a different BF take the conjugate's corrected BF | BaBar 2005 measured both charge combinations together; Belle 2002's value was conjugated without flipping the K\*⁰ |
| G7 | option (a): the rules as agreed, B⁰ → J/ψK⁰π⁺π⁻ stays flagged | no option within the rules closes it (section 5h); at most 0.06 % of the yield |

The 39 small cases (table at the end of the case file, each below 0.05 % of the yield): no
individual treatment; the M1 rule removed every c that came from a flagged total for a resonance
line.

## 5a. G3 and G4: the direct lines (discussion of 2026-11-17)

*Your proposal.* The direct line of a PDG total is, in the decay file, a PHSP line meant as the
non-resonant part. PDG measures the total inclusively; the non-resonant part is never measured,
only a remainder. (Not true in general, found on 2026-11-18: PDG measures it for some totals; point P2,
section 5i.) So its c should make the total match PDG: c = (total − Σ c·other lines) / BF of
the direct line, clamped at 0 if negative, with an uncertainty larger than that of the remainder
alone, since the total is not exactly the sum of its parts (interference). AGREED as principle.

*Correction of a number I gave on 2026-11-17.* For B⁺ → D⁻π⁺π⁺ the remainder is **c = 0.29 ± 0.50**,
not negative: 0.1073 % − 1.16 × 0.0553 % (D̄₀\*⁰π⁺) − 1.01 × 0.0340 % (D̄₂\*⁰π⁺) = 0.0087 %, against
0.030 % in the decay file. It was flagged unstable because its error exceeds the value.

*What the two Belle II notes did with the same situation* (B⁰ tag modes: BELLE2-NOTE-PH-2022-046 (file name; the draft's title page
reads 2022-xxx, v0.x.x of 7 October 2022), M. Liu et al.; B⁺ tag modes: BELLE2-NOTE-PH-2022-002 v1.0.1 of 16 October 2023,
G. de Marino et al.):
- The most common error they found is ours: a PDG inclusive total written into the decay file as
  the non-resonant line, with the resonances added on top (in Belle II partly from an automatic
  PDG parser). Their fix: set the non-resonant line to 0 where data show the resonances dominate
  (D⁽\*⁾3π → all into D⁽\*⁾a₁; D⁽\*⁾ππ⁰ → all ρ), or to the remainder "to fill the inclusive
  measurement" (marker ∪), e.g. B⁺ → D⁻π⁺π⁺ = 0.03 % (in our decay file, line 4301, commented "remaining after D\*\*pi BFs"). Interference ignored.
- Lines with no measurement were set explicitly to 0 so that PYTHIA does not generate them; the
  branching fraction removed (about 4 %) was given back to PYTHIA to keep the sum at 100 %.
- D\*\*ρ = 2 × D\*\*π, from a prediction, not a measurement; non-resonant D\*\*ππ⁰ set to 0.
- Validation with data (B → Dπ recoil sample, sPlot), no fine-tuning; the remaining data/MC
  differences are then dominated by the PDG uncertainties.
- **Our decay file (rel08, MC16) already contains these changes**: lines tagged "LMH 06/2023" (B⁰)
  and "NR 06/2023" (B⁺), e.g. lines 697–699, 710–711, 4252–4254, 4280–4282, 4301, 4312 with the D\*\*ρ⁺ lines 4315, 4317, 4319, 4321. Our
  comparison reproduces them (D⁻a₁⁺ closes after D1, D\*⁻a₁⁺ c = 1.01, D̄\*⁰a₁⁺ c = 1.04).
- **Not fixed in rel08**: B⁰ → D̄⁰π⁺π⁻ (line 692) and D̄\*⁰π⁺π⁻ (693) are still copies of the PDG
  totals with the D\*\*π and ρ⁰ lines on top (the B⁰ note lists D̄⁰π⁺π⁻ as its section 10, but the
  draft gives only the PDG values and a table of Belle/Belle II fractions there, with no discussion
  and no proposed change). The same pattern is in D⁻K⁰π⁺ (799), D\*⁻K⁰π⁺ (797), D D̄ K (652, 658,
  4210, 4216), J/ψωK (464, 4087) and B⁰ → J/ψK⁰π⁺π⁻ (453); B⁺ → J/ψK⁺π⁺π⁻ (4083) was already set to the remainder after the K₁,
  K₂\* lines (formula on line 4082). Your rule is the notes' "∪" treatment.

*What the rule gives* (direct lines with a visible share; interference allowance as in option b
below):

| Total | Direct line (dec line) | Share % | Now | Remainder | With rule |
|---|---|---|---|---|---|
| B⁺ → D⁻D⁺K⁺ | 4216 | 2.4 | unmeasured 1 ± 1 | 0.10 ± 0.38 | 0.10 ± 0.42 |
| B⁺ → D⁻π⁺π⁺ (G4) | 4301 | 0.53 | unmeasured 1 ± 1 | 0.29 ± 0.50 | 0.29 ± 0.83 |
| B⁰ → D\*⁻K⁰π⁺ (G6) | 797 | 0.11 | unmeasured 1 ± 1 | 0.27 ± 0.29 | 0.27 ± 0.32 |
| B⁺ → D̄\*⁰K⁺K̄\*⁰ (G6) | 4345 | 0.10 | unmeasured 1 ± 1 | 0.49 ± 0.50 | 0.49 ± 0.59 |
| B⁰ → D̄⁰π⁺π⁻ (G4) | 692 | 0.04 | 0.28 ± 0.06 | 0.28 ± 0.06 | 0.28 ± 0.16 |
| B⁰ → D̄\*⁰π⁺π⁻ (G3) | 693 | 0.04 | unmeasured 1 ± 1 | −0.43 ± 0.68 | 0 ± 0.74 (clamped) |
| B⁰ → D̄⁰D⁰K⁰ | 658 | 0.05 | unmeasured 1 ± 1 | 0.22 ± 0.46 | 0.22 ± 0.48 |
| B⁰ → J/ψK⁰π⁺π⁻ (G7) | 453 | 0.02 | unmeasured 1 ± 1 | −1.83 ± 1.08 | 0 ± 1.23 (clamped) |

99 direct final states in all take a c from a total (88 PHSP, including the four Dππℓν lines;
9 with BTOSLLBALL: 8 B → K(\*)ℓℓ and B⁺ → π⁺μ⁺μ⁻; D⁻a₁⁺ by exception; D\*∓D± as a sum); 21 of them
had no usable remainder: 14 with σ > c, 7 negative.

*Open choices.*
1. **The interference allowance.** The LHCb ψ(2S)K⁺π⁺π⁻ amplitude analysis gives a scale: its 25 fit fractions (Table 1) sum to 102.7 ± 8.6 %, and single interference terms reach ±8 % of the total.
   (a) 10 % of the PDG total, divided by the BF of the direct line: also enlarges lines that are
   (almost) alone in their total (other lines 2 % and 12 % of the total) (D⁻a₁⁺ 1.06 ± 0.11 → ± 0.15; D\*⁻D\*⁺K⁺ ± 0.15 → ± 0.18), where there is
   nothing to interfere with in the decay file.
   (b) 20 % of the part that is subtracted (the other lines, after c), divided by the BF of the
   direct line: zero when the direct line is alone, large when the remainder is a small
   difference (D⁻π⁺π⁺). **Recommended**; numbers in the table above.
2. **Scope.** Apply to every direct line (replacing consequence 1 of section 2a: "unstable → unmeasured"),
   not only G3/G4. Recommended. Exceptions: the semileptonic non-resonant D(\*)πℓν lines (M2), see 3.
3. **M2 and the new rule.** Read literally, the rule would give the non-resonant D(\*)πℓν lines
   c = 1.78 ± 0.75 (B⁰ D̄⁰π⁻ℓν), 1.33 ± 0.77 (B⁺ D⁻π⁺ℓν) (± 0.60 and ± 0.58 without the interference allowance) and 0 (both D\*πℓν, negative remainders).
   You decided M2 as gap modes for now; recommendation: keep M2 until the gap-mode discussion.
4. **B⁺ → D̄₁⁰ρ⁺ (line 4319, share 3.0 %).** The decay file has 0.372 % (2 × D̄₁⁰π⁺, the D\*\*ρ = 2 ×
   D\*\*π assumption of the B⁺ note), 2.7 times PDG's upper limit 0.14 % (S041.215, CLEO). It is now
   class limit, c = 1, flagged above_limit. Options: keep; scale to the limit (c = 0.38); or limit/2
   ± limit/2 (c = 0.19 ± 0.19), the convention already used inside remainders. D̄₂\*⁰ρ⁺ (0.17 % vs
   < 0.47 %) and D₂\*⁻ρ⁺ (0.085 % vs < 0.49 %) are within their limits; D₁⁻ρ⁺, D′₁ρ and D₀\*ρ have no
   PDG entry (B⁰ and B⁺).

*An idea beyond the remainder.* Where an amplitude analysis exists, its fit fractions measure the
non-resonant (S-wave) part directly, as the LHCb paper did for E6: B⁰ → D̄⁰π⁺π⁻ (Belle 2007, LHCb
2015), B⁺ → D⁻π⁺π⁺ (Belle 2004, BaBar 2009, LHCb 2016), B⁺ → D⁺D⁻K⁺ (LHCb 2020), B⁰ → D̄⁰K⁺π⁻
(LHCb). The remainder absorbs every inconsistency between PDG entries; a fit fraction does not. One
example to check: in B⁺ → D⁺D⁻K⁺ the PDG product ψ(3770)K⁺ × B(ψ(3770) → D⁺D⁻) is 81 % of the PDG
total, while the LHCb amplitude analysis found, as far as I remember, a ψ(3770) fit fraction of
order 10 % (to be read from the paper). arxiv.org is not reachable from this session.

*Total branching fraction.* With all c applied, the exclusive lines lose 3.4 % (B⁰) and 3.7 % (B⁺)
of all B decays (of which semileptonic 1.0 % and 0.55 %). The notes gave such a loss back to
PYTHIA. In our model the PYTHIA normalizations are free (`docs/B_DESIGN_REVIEW.md`, section 6, 'The reweighting model'), so they absorb it; if they were
fixed, the B decays would sum to about 96.5 %. To keep in mind for piece 4.

*Implemented (2026-11-17).* Decisions: option 1b (σ_c adds 20 % of the subtracted part, divided by
the BF of the direct line), all direct lines, M2 kept, B⁺ → D̄₁⁰ρ⁺ c = 0.19 ± 0.19 (new action
`half_limit`). Forced classes (M2) are now applied before the totals are split (R1.1). Effect
against the previous table: 24 final states change c; four more (the M2 lines D̄⁰π⁻eν, D̄⁰π⁻μν, D⁻π⁺eν,
D⁻π⁺μν) keep c = 1 and only lose the PDG id of the total (R1.1).

| Line (dec line) | Share % | Before | Now |
|---|---|---|---|
| B⁺ → D̄₁⁰ρ⁺ (4319) | 3.0 | limit, 1 | half_limit, 0.19 ± 0.19 |
| B⁺ → D⁺D⁻K⁺ (4216) | 2.4 | unmeasured, 1 ± 1 | 0.10 ± 0.42 |
| B⁺ → D⁻π⁺π⁺ (4301) | 0.53 | unmeasured, 1 ± 1 | 0.29 ± 0.83 |
| B⁰ → D\*⁻K⁰π⁺ (797) | 0.11 | unmeasured, 1 ± 1 | 0.27 ± 0.32 |
| B⁺ → D̄\*⁰K⁺K̄\*⁰ (4345) | 0.10 | unmeasured, 1 ± 1 | 0.49 ± 0.59 |
| B⁰ → D̄⁰π⁺π⁻ (692) | 0.04 | 0.28 ± 0.06 | 0.28 ± 0.16 |
| B⁰ → D̄\*⁰π⁺π⁻ (693) | 0.04 | unmeasured, 1 ± 1 | 0 ± 0.74 (clamped) |

Seven direct lines are clamped at 0 (all below 0.04 %); 25 have σ_c > c. The exclusive lines then
lost 3.5 % (B⁰) and 4.1 % (B⁺) of all B decays (after P1 and G6: 3.6 % and 4.3 %). Tests: 30 and 15 pass (rewritten for the rule,
with expected values computed by hand from the node table; new tests for half_limit).

## 5b. Findings of the independent review (2026-11-17)

Four reviewers were started on the rule change, the new exceptions and the numbers; two finished
(rule logic; recomputation of the numbers), the others and the verification step stopped at a
usage limit. Findings, all checked against the code by me, none changing a number with a visible
share. Status 2026-11-17: R1.1, R1.2, R1.5, R1.6 (documented), R1.9 fixed; R1.7 corrected in the text of 2c; R1.3 no longer
applies (no direct line is rejected any more); R1.4, R1.8, R1.10 left as noted.

| # | Finding | Effect | Proposed fix |
|---|---|---|---|
| R1.1 | `force_class` is applied after the totals are split: the M2 lines keep the PDG id, bf_pdg and p_node of the total, and the node table still lists the c they had | cosmetic in the table; the −3.5σ closure of S042.311 is a consequence of M2 (lines kept at c = 1) and remains after the fix | apply forced classes before the split; forced lines enter remainders with 1 ± 1 |
| R1.2 | A limit equal to the decay-file BF is read as "above the limit" through float rounding (8.2e-7 stored as 8.199999999999999e-7) | p Λ̄π⁰ (line 5021, share 0): c = 0.77 instead of 0.68 | compare with a relative tolerance of 1e-6 |
| R1.3 | A direct line rejected as unstable by one total could still take c from a second total of the same final state | toy only | superseded by the new rule of 5a |
| R1.4 | The node with a `direct_line` exception is processed first; other direct lines feeding it would enter with 1 ± 1 | toy only; on the real files S042.88 subtracts only D₁⁻π⁺ (product c) | process it first only for the stand-in line, or flag it |
| R1.5 | The isospin check treats the 20 % D2 term as independent for the B⁰ and B⁺ D_s0\* lines, although it is common | pulls of those two pairs −0.95 / −0.70 instead of −1.52 / −0.75 | use σ without the common term in the check |
| R1.6 | bf_pdg of isospin rows is the transferred B⁰ value, not the value of the named B⁺ entry | column meaning only | document it |
| R1.7 | ψ(3770)K⁰: after the correction only the D⁰D̄⁰ product limit (S042.393) is exceeded, not both | the text of 2c | corrected in section 2c (end of the side-effects list) |
| R1.8 | D⁻a₁⁺ at c = 1.06 alone gives 3.5·10⁻³ of D⁻π⁺ρ⁰ against PDG (1.1 ± 1.0)·10⁻³ (S042.91, old), +2.4σ, unflagged | side effect of D1, below threshold | none; noted |
| R1.9 | The capping loop inside the remainder never fires on the real files and would flag a line below its limit | dead code path | remove it |
| R1.10 | Variance of a chained remainder counts one unmeasured line twice | errors slightly conservative (one charmless mode) | none |

## 5c. What the amplitude analyses say (2026-11-17)

Six papers read from arXiv: LHCb 2009.00026 (B⁺ → D⁺D⁻K⁺), LHCb 1505.01710 and Belle hep-ex/0611054
(B⁰ → D̄⁰π⁺π⁻), LHCb 1608.01289, Belle hep-ex/0307021 and BaBar 0901.1291 (B⁺ → D⁻π⁺π⁺).

*General.* None of the nominal models has a flat phase-space term with a quoted fraction; what is
called non-resonant is an S-wave with a running phase or a form factor, and the virtual D\*_v / B\*_v
tails (10 % and 3–5 %) are not phase space either. The split between a broad D₀\* and a Dπ S-wave is
model dependent (BaBar: f(D₀\*) between 57 % and 88 % across models). Sums of fit fractions: 106.6 %
(D⁺D⁻K⁺), 115–118 % (D̄⁰π⁺π⁻), 115–116 % (D⁻π⁺π⁺), i.e. net interference of 7–18 % of the total.
The 20 % of the subtracted part (1b) is of the same size: for D⁻π⁺π⁺ it is 18 % of the total.

*B⁰ → D̄⁰π⁺π⁻ (line 692): the remainder agrees.* The PDG products used for D̄⁰ρ⁰ and D₀\*⁻π⁺ are
close to LHCb's isobar values (3.21 and 0.76·10⁻⁴; LHCb 3.21 and 0.77); for D₂\*⁻π⁺ the PDG average 2.38·10⁻⁴ is used (LHCb 2.44). Everything that has no own line in the decay file (ππ S-wave
16.4 %, f₂(1270) 10.3 %, D\*_v 9.2 %, ρ(1450), ρ(1700), ω, D₃\* 3.6 %) is 39.5 % of the fit fractions,
34 % after dividing by their sum (114.9 %, ππ S-wave counted as one). The remainder gives the PHSP line 28 ± 16 %. Consistent.

*B⁺ → D⁻π⁺π⁺ (line 4301): consistent within the large error.* With PDG's D₀\* product (6.4·10⁻⁴,
from Belle/BaBar Breit–Wigner fits, 60 %) and D₂\* (33 %), 8 ± 23 % is left. LHCb puts the full
S-wave at 49 % of the normalised total, D₂\* at 31 %, and D\*_v, B\*_v, D₁\*(2680), D₃\*, D₂\*(3000)
(no own lines) at about 20 %. With LHCb's numbers the PHSP line would get c ≈ 0.7 and D̄₀\*⁰π⁺
c ≈ 1.0 instead of 1.16. Within the present uncertainties; no change proposed.

*B⁺ → D⁺D⁻K⁺ (line 4216, share 2.4 %): the PDG entries contradict the amplitude analysis.* PDG's
ψ(3770)K⁺ (S041.360) times B(ψ(3770) → D⁺D⁻) of the decay file is 81 % (corrected 2026-11-17; 91 % was the decay-file value before c) of PDG's D⁺D⁻K⁺ total
(S041.336, 2.2 ± 0.7 ·10⁻⁴). LHCb measures the ψ(3770) fit fraction as 14.5 ± 1.4 %; ψ(4160) is
6.6 %, and the rest (χ_c0,2(3930) 10.9 %, ψ(4040) 5.0 %, ψ(4415) 9.2 %, X₀,₁(2900) 36.2 %, D⁻K⁺
S-wave 24.2 %) has no own line in the decay file: about 80 % of the total after normalisation.
LHCb gives no absolute branching fraction, so it cannot say whether PDG's ψ(3770)K⁺ is too high or
the total too low. Present result: PHSP line 0.10 ± 0.42, ψ(3770)K⁺ 0.89 ± 0.23. Options:
(a) keep (the large σ covers it); (b) use LHCb's fractions with PDG's total: PHSP line
c ≈ 0.80 × 2.2·10⁻⁴ / 2.2·10⁻⁴ ≈ 0.8 ± 0.3, and the D⁺D⁻ part of ψ(3770)K⁺ at 14.5 % of the total,
which would put the ψ(3770)K⁺ line at c ≈ 0.16, against its own PDG value; (c) as (a), with a flag
and a wider σ on ψ(3770)K⁺. The ψ(3770)K⁺ line also feeds D⁰D̄⁰K⁺ (4210, c = 0.83) and appears in
the isospin transfer to ψ(3770)K⁰ (I1), so (b) moves those too.

## 5d. G5: ψ(3770) and the D D̄ K totals (2026-11-17)

*P1 option (c) implemented.* ψ(3770)K⁺ (line 4162): c = 0.89, σ_c 0.23 → 0.75 (extra_uncertainty
80 %, new flag `measurement_conflict`), carried to the isospin image ψ(3770)K⁰ and into the
remainders of the D D̄ K totals (they are now computed with the widened σ). D⁺D⁻K⁺ line: 0.10 ±
0.77.

*Correction to the explanation of P1.* PDG lists B⁺ → ψ(3770)K⁺ three times:

| PDG entry | Value | c for line 4162 |
|---|---|---|
| S041.360, ψ(3770)K⁺ (total) | (4.34 ± 1.10)·10⁻⁴ | 0.89 ± 0.23 (used: exact match first) |
| S041.362, ψ(3770)K⁺ × B(ψ → D⁺D⁻) | (0.94 ± 0.35)·10⁻⁴ | 0.47 ± 0.17 |
| S041.361, ψ(3770)K⁺ × B(ψ → D⁰D̄⁰) | (1.55 ± 0.49)·10⁻⁴ | 0.61 ± 0.19 |

The two per-channel entries agree with each other (combined c = 0.53 ± 0.13, χ² = 0.3) but not with
the total (0.89 ± 0.23). The "81 %" of 5c combined the total with the decay file's 41 % for
ψ → D⁺D⁻. PDG's own D⁺D⁻ product is 0.94·10⁻⁴, i.e. 43 % of the D⁺D⁻K⁺ total, against LHCb's 14.5 %
(0.32·10⁻⁴): a 1.8σ difference in the product, not a factor 5.6. The main inconsistency is inside
PDG, between the ψ(3770)K⁺ total and its channels. (PDG's ψ(4040), ψ(4160), ψ(4415) → D⁺D⁻ products
are LHCb's fit fractions times the D⁺D⁻K⁺ total.)

*Options for line 4162* (simulated; the lines that depend on it move with it):

| | ψ(3770)K⁺ (4162) | D⁺D⁻K⁺ (4216) | D̄⁰D⁰K⁺ (4210) | ψ(3770)K⁰ (593, 594) | D⁻D⁺K⁰ (652) | D̄⁰D⁰K⁰ (658) |
|---|---|---|---|---|---|---|
| (c), now: total, widened | 0.89 ± 0.75 | 0.10 ± 0.77 | 0.83 ± 0.26 | 0.84 ± 0.71 | 0.78 ± 0.30 | 0.22 ± 0.79 |
| P: per-channel products | 0.53 ± 0.13 | 0.43 ± 0.36 | 0.89 ± 0.23 | 0.50 ± 0.12 | 0.87 ± 0.23 | 0.54 ± 0.44 |
| P+: products, widened to reach LHCb (c ≈ 0.16) | 0.53 ± 0.37 | 0.43 ± 0.48 | 0.89 ± 0.24 | 0.50 ± 0.35 | 0.87 ± 0.25 | 0.54 ± 0.53 |

P and P+ need one exception: exclude S041.360 for this line (so the products set c), plus the
extra uncertainty (65 %) for P+. Recommendation: P+. The products are the like-for-like
comparison for a line whose events are D D̄ K (M1), they agree with each other, and the remaining
tension with LHCb is covered.

*The sources of the three entries (2026-11-17; pdgapi.lbl.gov listings and the papers).*

| PDG entry | Measurements used in the average (pdgapi) | Listed, not used |
|---|---|---|
| S041.360 total, 4.34 ± 1.10 | Belle 2004 (Chistov) 4.8 ± 1.3; BaBar 2020 (Lees, recoil) 3.2 ± 2.1 | BaBar 2006 (superseded by 2020); Belle 2018 (Kato, recoil) < 2.3, central −0.2 ± 1.4 |
| S041.361 × D⁰D̄⁰, 1.55 ± 0.49 (S = 1.4) | Belle 2008 (Brodzicka) 2.2 ± 0.6; BaBar 2015 (Dalitz, interference included) 1.18 ± 0.44 | Belle 2004 3.4 ± 0.9; BaBar 2008 1.41 ± 0.37 (both superseded) |
| S041.362 × D⁺D⁻, 0.94 ± 0.35 | Belle 2004 1.4 ± 0.8; BaBar 2008 0.84 ± 0.38 | – |

All three averages are reproduced exactly from the inputs marked as used. Facts that matter:
- Belle 2004's total (4.8) is not a measurement of its own: it is the sum of its two products
  (0.34 + 0.14)·10⁻³, assuming D⁰D̄⁰ + D⁺D⁻ = 100 % of ψ(3770) decays. Its D⁰D̄⁰ product (3.4) is
  superseded in S041.361 by Belle 2008 on 4.7 times the data (2.2), but it still drives the total.
- The recoil measurements (BaBar 2020, Belle 2018) do not use the D D̄ channels and are
  independent. BaBar 2020 (3.2 ± 2.1, an input of the 4.34 average) cannot tell 4.34 from 2.6
  (0.5σ and 0.3σ). Belle 2018 (< 2.3, central −0.2 ± 1.4) is 2.7σ below the then world average.
- The products, divided by PDG's ψ(3770) → D⁰D̄⁰ = 51.6 ± 4.7 % and → D⁺D⁻ = 41.2 ± 3.8 %, give a
  total of 2.6 ± 0.6; with BaBar 2020 and Belle 2018 added, 2.2 ± 0.6.
- PDG also lists LHCb's ψ(3770) fit fraction as Γ(ψ(3770)K⁺)/Γ(D⁻D⁺K⁺) = 0.352 (14.5 % divided by
  0.41); it is not part of the 4.34 average. With PDG's D⁺D⁻K⁺ total it would mean a ψ(3770)K⁺ total of
  only 0.8·10⁻⁴.
- The D⁺D⁻ product rests on fewer than 10 signal events per experiment.
- PDG's ψ(3770) branching fractions equal the decay file's (0.52, 0.41), so no c changes; for the
  weight, the decay file's values are the right ones by construction (the MC generates with them).

*Decision (2026-11-17): P+, implemented.* B⁺ → ψ(3770)K⁺ 0.53 ± 0.37; D⁺D⁻K⁺ (4216) 0.43 ± 0.48;
D̄⁰D⁰K⁺ (4210) 0.89 ± 0.24; ψ(3770)K⁰ 0.50 ± 0.35; D⁻D⁺K⁰ (652) 0.87 ± 0.25; D̄⁰D⁰K⁰ (658) 0.54 ± 0.53.

*Conclusion of the reading (written before the decision above).* The per-channel products are the better basis for line 4162; the total carries a
superseded measurement. P+ (c = 0.53, σ_c widened to 0.37 so that LHCb's c ≈ 0.16 lies about 1σ away)
remains the recommendation.

*Other G5 cases.*
- **B⁰ → D⁰D̄⁰K⁺π⁻ (S042.609).** PDG (3.51 ± 0.47)·10⁻⁴; the decay file gives 5.72·10⁻⁴ (4.7σ above),
  all through resonance lines without an own entry: ψ(3770)K\*⁰ (597–600, share 1.08 %),
  ψ(3770)K⁺π⁻ (602), D̄⁰K\*⁰D⁰ (674). There is no direct line, so under M1 nothing takes a c; all
  three stay unmeasured (1 ± 1) and the total stays flagged. DECIDED (2026-11-17): keep. The
  PDG value now travels with the flagged lines (columns fed_nodes, node_info; node report).
- **New case B⁰ → D⁻π⁺π⁻ℓν (S042.556) and B⁺ → D̄⁰π⁺π⁻ℓν (S041.649).** Their direct lines (379,
  403 μ; 4011, 4038 μ) are non-resonant semileptonic gap modes like those of M2; under the new rule
  they took the remainder: 1.38 ± 1.6 and 2.38 ± 1.35 (shares 0.13–0.19 %). DECIDED (2026-11-17): keep the
  remainder (the decay file built these lines as "the measured rate not covered by B → D₁ℓν", and
  the D\*ππℓν lines already take measured c); to be revisited with the Belle II gap-mode
  recommendation.
- B⁺ → D⁻D⁺K⁺ (S041.336): follows the choice above.

## 5e. Reference columns and node report (2026-11-17)

Mode table (`b_mode_pdg_table.csv`), new columns: `dec_lines` (decay-file line numbers of the
final state, own block), `fed_nodes` (measured PDG totals the line feeds with at least 10 % of its
rate), `node_info` (for each: "id: PDG value ± error, decay file sum, after c (pull)"). Lines
flagged for the same total share its id. New file `b_mode_pdg_nodes.csv`: one row per PDG entry fed
by B⁰/B⁺ lines (591), with value, error, decay-file sum before and after c, closure pull, role and
every feeding line with its decay-file lines, class and c.

## 5f. G6: lines written with the wrong flavor (2026-11-17)

Two cases with a visible share. The other `flavor_twin` lines are below 0.02 %: two charm lines whose
twins are upper limits (S042.351, S042.317), and charmless lines with no visible share, whose twins
are partly measured (S042.228, S042.402, S041.277) and partly upper limits: no action proposed.

*B⁰ → D\*∓K⁰π± (lines 797, 798; share 0.11 %).* PDG S042.314 "B⁰ → D\*(2010)⁻K⁰π⁺" = 3.0·10⁻⁴ is one
measurement, BaBar 2005 (hep-ex/0412040): B(B⁰ → D\*∓K⁰π±) = (3.0 ± 0.7 ± 0.3)·10⁻⁴, with K_S⁰, i.e.
both charge combinations together (the paper writes ∓/± throughout; its D\*∓K\*± = 3.2·10⁻⁴ is the
resonant part). The decay file has D\*⁻K⁰π⁺ (797) and D\*⁺K⁰π⁻ (798) at 3.0·10⁻⁴ each: the
measured sum written on each charge combination, as in D3. (D∓K⁰π± = 4.9·10⁻⁴ is written once, on
D⁻K⁰π⁺, line 799.) Proposal: rewrite S042.314 as the sum D\*⁻K⁰π⁺ + D\*⁺K⁰π⁻ (like E4); both lines
then share the remainder after D\*⁻K\*⁺ (754, exact 1.00): c = 0.13 ± 0.16 each (now: 797 c = 0.27 ±
0.32, 798 no c).

*B± → D̄\*⁰K±K\* (lines 4345, 4349; 5888, 5892; share 0.10 %).* Quark content: B⁺ → D̄\*⁰K⁺K̄\*⁰ is
b̄ → c̄ud̄ with an ss̄ pair (allowed); B⁺ → D̄\*⁰K⁺K\*⁰ needs two s̄ quarks (ΔS = 2), forbidden in the
Standard Model at this level. PDG S041.289 (B⁺ → D̄\*⁰K⁺K̄\*⁰) averages Belle 2002 (hep-ex/0207041,
written there as B⁻ → D\*⁰K⁻K\*⁰ = 15.3·10⁻⁴) and Belle II 2024 (11.9·10⁻⁴).

| Block | Line | Final state | BF | Allowed? | Origin (inferred) | c now |
|---|---|---|---|---|---|---|
| B⁺ | 4345 | D̄\*⁰K⁺K̄\*⁰ | 5.9·10⁻⁴ | yes | 2021 update: total minus the D̄\*⁰a₁⁺ part | 0.49 ± 0.59 (remainder) |
| B⁺ | 4349 | D̄\*⁰K⁺K\*⁰ | 1.5·10⁻³ | no | Belle 2002 value, K\*⁰ not flipped when conjugated | 1 (none) |
| B⁻ | 5888 | D\*⁰K⁻K̄\*⁰ | 5.9·10⁻⁴ | no | 2021 update, conjugated without flipping K\*⁰ | 1 (none) |
| B⁻ | 5892 | D\*⁰K⁻K\*⁰ | 1.5·10⁻³ | yes | Belle 2002 value, correct | 1 (BF differs from its B⁺ conjugate) |

Each block thus has one allowed line and one forbidden line, with the two BFs swapped, and the
old Belle 2002 value was not removed by the 2021 update. Proposal: (a) c = 0 for the two forbidden
lines (new exception action `veto`); (b) the allowed B⁻ line takes the corrected rate of its B⁺
conjugate (CP symmetry): c = 0.49 × 5.9·10⁻⁴ / 1.5·10⁻³ = 0.19 ± 0.23. For (b) the general rule for
anti-B rows whose BF differs from the conjugate would change from "c = 1" to "transfer the corrected
BF"; on the present table this affects only this line.

*Decision (2026-11-17): both proposals, implemented.* New exception action `veto` (c = 0 ± 0, how
`veto`); one entry, for B⁺ line 4349; the B⁻ line 5888 is its conjugate and inherits c = 0 (an
exception can only name a B⁰ or B⁺ line; anti-B rows follow their conjugate, and the loader now
rejects anything else). The rule for anti-B rows whose BF differs from their conjugate is now
"transfer the corrected BF" (flag `cp_transfer`); four anti-B rows changed: 5888 (0), 5892
(0.19 ± 0.23), and the B̄⁰ D\*K⁰π lines 2607, 2608, which follow 797/798 (0.13 ± 0.16).

## 5g. Second independent review (2026-11-17)

Three reviewers (logic, numbers recomputed from the files, documentation and tests) and one
verifier per finding; 16 findings, 14 confirmed, 2 refuted. None changed a c with a visible share.
Fixed:
- The closure counted a line without a c that the decay file puts above its own limit with c = 1,
  while its remainder counted it as limit/2: the closure now uses the same value (only
  K′\*⁺π⁻, line 1659, and the charmless total S042.84 change: pull +6.1 → about +1).
- An extra uncertainty on a line whose c comes from a total is now applied before larger totals
  subtract that line (no such line today).
- A forced line (M2) keeps its class and enters remainders as 1 ± 1 even when it has an own limit.
- The isospin target carries `extra_rel` of its source; an anti-B row whose c is not carried over
  loses `measurement_conflict` and `extra_rel` (superseded by the transfer rule of 5f).
- The node report listed the BF = 0 K⁰ line for K⁰ final states; it now lists every line with
  BF > 0 (e.g. ψ(3770)K⁰: lines 593, 594).
- A total processed first because of a `direct_line` exception now flags `order_dependent` if a
  line it subtracted as 1 ± 1 gets a c later (does not happen on the real files).
- Wording: limit_capped, remainder_unstable, the node report (final-state entries only: 591 rows
  for 561 entries, lepton entries once per flavor), the P+ exception reason (LHCb about 1σ away).
Refuted: "limit lines below their limit should be flagged unmeasured" (behaviour as intended;
part of N1) and "remainder_unstable should use the widened σ" (it describes the remainder).

## 5h. G7: J/ψ Kπ, J/ψ Kππ, J/ψ ωK (2026-11-17), and the audit of this file (2026-11-18)

*G7.* After the rules of M1 and G3/G4, seven of the eight totals of the group close. One does not:
B⁰ → J/ψK⁰π⁺π⁻ (S042.211), (4.46 ± 0.40)·10⁻⁴ (LHCb 2014, 0.493 × B(J/ψK⁰); CDF 2002). Lines that feed
it (contribution to the final state, 10⁻⁴):

| Line | What it is | Contribution | c, source | After c |
|---|---|---|---|---|
| 468 | J/ψK⁰ρ⁰ | 5.39 | 0.63 ± 0.58, S042.212 (CDF 2002 only, (5.4 ± 3.0)·10⁻⁴) | 3.42 |
| 469 | J/ψK\*⁺π⁻ | 5.13 | 0.63 ± 0.58, S042.213 (CDF 2002 only, (7.7 ± 4.3)·10⁻⁴) | 3.24 |
| 457 | J/ψK₁(1270)⁰ (36 % to K⁰π⁺π⁻) | 4.62 | 1.00 ± 0.36, S042.203 (Belle 2001 only) | 4.62 |
| 459, 458 | J/ψK₂\*⁰, J/ψK₁′⁰ | 1.13 | `unmeasured`, 1 ± 1 | 1.13 |
| 453 | J/ψK⁰π⁺π⁻ phase space (direct line, about the PDG total) | 4.35 | remainder −7.9 → 0 ± 1.23 (clamped) | 0 |
| | sum | 20.6 | | 12.4 |

The decay file stays 2.8 times above the total (+20σ, `node_not_closed`). Facts:
- The only line the total can adjust (the direct line) is already at 0.
- The two CDF sub-entries are each larger than the total; they agree with CDF's own total (1.24 ×
  B(J/ψK⁰)), which LHCb's measurement replaced at less than half. Dropping them would make lines
  468, 469 `unmeasured` (1 ± 1): sum after c 16.3, worse. Without the two lines at all, J/ψK₁⁰ and
  J/ψK₂\*⁰, J/ψK₁′⁰ alone give 5.75 against 4.46 (3σ).
- The isospin partner B⁺ → J/ψK⁺π⁺π⁻ = (8.1 ± 1.3)·10⁻⁴ is 1.7 times the B⁰ total divided by 1.076
  (2.2σ): the B⁰ total itself may be low.
- Largest share of the lines: 0.06 %.

Options: (a) keep, flagged; (b) drop the CDF entries (3.6 times); (c) scale all six lines by one
factor (closes, but breaks M1 and overrides the J/ψK₁⁰ measurement); (d) use the isospin image of
the B⁺ total (1.7 times). **Decision (2026-11-17): (a).** The PDG value travels with the lines
(`node_info`).

*Audit of this file (R3, 2026-11-18).* Six auditors went through the file section by section against
the code, the exceptions file, the outputs, the decay file and the papers; each finding was given to
a separate verifier (17 verifications stopped at a usage limit and were checked by hand). 81 findings,
2 refuted. Changes:
- Rewritten from the current state: the header, section 0 (files, columns, all `how` values and
  flags), section 1 (decision table with current values), section 3 (register of all 28 entries
  and all actions), section 5 (case numbers, group decisions), section 6 (prompt moved to
  `docs/NEXT_SESSION.md`).
- Corrected in place in the dated sections: B⁺ non-resonant lines are 0.100 % (M2); the yield
  moved in 2a is up to 0.8 %; the isospin examples of 2b (ratios divided by 1.076, list of the
  largest pulls, count of one-sided pairs); D⁻a₁⁺ line 699 has BF 0 (2c); the E6 component count
  (seventeen, not ten); the shares of D⁻K⁺K̄\*⁰ (0.43 %) and of the D_s0\* lines (0.8–10 %); the
  LHCb ψ(2S)K⁺π⁺π⁻ table has 25 fit fractions; the direct-line counts of 5a (99 final states, 21
  without usable remainder); four values of the 5a proposal table (implemented values); the
  Belle II note references; the PDG D₂\*⁻π⁺ product (2.38, PDG average); the reading of BaBar 2020
  in 5d; the twins of 5f; R1.7 in the status lists.
- Dates: entries made on 2026-11-17 had been dated 2026-11-18; corrected on 2026-11-17.

## 5i. Audit of the case file (2026-11-18)

Two auditors (an independent recomputation of every number; a physicist's reading of every case
against the decisions) and one verifier per finding.

*Numbers.* Every header and line of the then 20 full cases, and all 39 table rows, were recomputed
from the decay file and the PDG cache and agree with the case file (largest difference in a pull
4·10⁻⁵σ, from rounding). One share was wrong (the largest share of a K⁰ final state was taken from the
last of its K⁰/K_S⁰/K_L⁰ rows instead of the largest: ψ(3770)K⁰ shows 0.83 %, not 0.00 %).

*Selection, fixed in the generator* (no c changes):
- `node_not_closed` inherited from another total no longer makes an entry a case: S042.212
  (J/ψK⁰ρ⁰) and S042.213 (J/ψK\*⁺π⁻) close exactly and only echoed S042.211.
- Upper-limit entries are not cases: S041.215 (B⁺ → D̄₁⁰ρ⁺, half_limit, E12) is no longer shown as a
  total.
- Exact entries that do not close are cases: B⁰ → K⁰f₀(1500) (S042.586, 1.29·10⁻⁶) disagrees with the
  other PDG entry of the same final state (S042.503, 1.33·10⁻⁵), which gives line 1662 its c = 3.9;
  now in the table (share 0).
- The text states that only lines with P ≥ 10 % count for the ranking, and how `limit_capped` lines
  enter the sums.

*P2. PDG measures the non-resonant part of some totals.* The premise of G3/G4 (5a), "the
non-resonant part is never measured, only a remainder", is not true in general. The cache has 23
measured entries of kind `nonres`, which the code stores and never uses. Those that concern a line:

| PDG entry | Value | Direct line (dec line) | c from the entry | c now (remainder) | Share % |
|---|---|---|---|---|---|
| S041.765 B⁺ → D⁻D⁺K⁺ nonresonant | (5.32 ± 1.78)·10⁻⁵ = LHCb's 24.2 % D⁻K⁺ S-wave × PDG total | 4216 | 0.24 ± 0.08 | 0.43 ± 0.48 | 2.4 |
| S042.360 B⁰ → Λ̄_c⁻pπ⁺π⁻ (nonresonant) | (5.4 ± 1.0)·10⁻⁴ (BaBar 2013, Belle 2007) | 816 | 0.53 ± 0.10 | 0.89 ± 0.13 | 0.05 |
| S041.723 B⁺ → pΛ̄π⁺π⁻ nonresonant | 5.9·10⁻⁶ | 5022 | 0.52 | 0.22 | 0 |
| S042.367, S041.59, S042.282, S041.228 (K⁰π⁺π⁻, K⁺π⁻π⁺, K⁺π⁻π⁰, π⁺π⁻π⁺ NR) | 1.39·10⁻⁵, 1.63·10⁻⁵, 2.8·10⁻⁶, 5.3·10⁻⁶ | 1068, 4518, 1070, 4517 (the decay file copied these values: "PDGLive => Nonresonant BF") | 1.0 | 0, 0, 3.0, 0.59 | 0 |
| S042.89, S041.166 (D⁻π⁺π⁺π⁻, D̄⁰π⁺π⁺π⁻ NR) | 0.39 %, 0.51 % (old CLEO) | 699, 4254: BF 0 (D1, Belle II tag-mode notes) | – | – | – |

Options: (a) use a measured non-resonant entry as the exact source of its direct line (the total
becomes a closure check only); (b) keep the remainder everywhere and write down why (the phase-space
line stands for everything without a line of its own: for D⁺D⁻K⁺ that is LHCb's X(2900),
χ_c0,2(3930), ψ(4040), ψ(4415) besides the S-wave, about 80 % of the total); (c) per line: (a) where
the decay file's line is that non-resonant measurement (the charmless lines, c = 1), (b) where the
line has to carry components without lines of their own (D⁺D⁻K⁺). Recommendation: (c). For
Λ̄_c⁻pπ⁺π⁻ the two give 0.53 and 0.89; which components have lines of their own decides.

*P2, check and decision (2026-11-18).* An independent check (recomputation from the decay file and
the PDG cache; pdgapi listings; LHCb arXiv:2009.00026 and arXiv:2406.03156, BaBar arXiv:1302.0191 and
arXiv:1011.3929, Belle hep-ex/0608025) confirmed the numbers above and found the table above
incomplete. Corrections and additions:
- The cache has 37 non-resonant entries: 24 measured (not 23; S042.90, D\*⁻3π NR = 0 ± 0.25 %, was
  left out; its line 712 has BF 0) and 13 limits.
- **B⁺ → D⁻D⁺K⁺ (4216).** LHCb Table 4 fit fractions: ψ(3770) 14.5, χ_c0(3930) 3.7, χ_c2(3930) 7.2,
  ψ(4040) 5.0, ψ(4160) 6.6, ψ(4415) 9.2, X₀(2900) 5.6, X₁(2900) 30.6, non-resonant (D⁻K⁺ S-wave)
  24.2 % (sum 106.6 %). PDG's total S041.336 rests on BaBar 2011 alone. Only ψ(3770)K⁺ (4162) and
  ψ(4160)K⁺ (4171) have lines; the components without a line are 85.5 % of the total and can come
  only from 4216. After P1, ψ(3770)K⁺ supplies 1.07·10⁻⁴ (48 % of the total, LHCb 14.5 %); the
  remainder absorbs that excess. A fit-fraction rule (c = 0.86 ± 0.29) would leave the total 1.3σ
  high and contradict P1.
- **B⁺ → D\*∓D±K⁺ (4217, 4218; shares 2.84 %, 2.88 %), missing above.** S041.830–833 are LHCb 2024's
  four NR waves NR(1⁻⁻), NR(0⁻⁻), NR(1⁺⁺), NR(0⁻⁺), summed over both charge combinations: 7.54·10⁻⁴,
  61 % of S041.337 + S041.338 = 12.3·10⁻⁴ (LHCb normalized to about 6.8·10⁻⁴ per combination, not
  PDG's 6.3). The rest is η_c(3945), h_c(4000), χ_c1(4010), h_c(4300), χ_c2(3930), ψ(4040),
  T_cs̄0(2870), T_cs̄1(2900), none with a line. The NR entries would cut both lines by 40 %, wrongly.
- **B⁰ → Λ̄_c⁻pπ⁺π⁻ (816).** "Non-resonant" in both papers means "not through Σ_c(2455) or
  Σ_c(2520)" (it contains Σ_c(2800), N\*, ρ, ...); both totals include the Σ_c modes. Every measured
  Σ_c component has a line (817, 818, 819), so the NR entry is the like-for-like value. The present
  0.886 is too large because the narrow Σ_c(2455) lines are not folded into the total (P6); folded,
  the remainder is 0.59 ± 0.15, consistent with 0.53 ± 0.10.
- Missing above, share 0 or unchanged c: S042.579 η_cK⁺π⁻ (NR) gives 0.40 against the remainder
  2.14 ± 0.70 for line 510 (the decay file has only η_cK\*⁰ besides it; the LHCb paper not read);
  S042.446 ωK⁺π⁻ NR = line 1159 (copied, now class none); S042.506, S041.230, S041.231 (lines 1078,
  4519, 4520, copied); S041.704 K⁺μ⁺μ⁻ (line 4437, 0.73 against 0.746 now); S041.579 B⁺ → D̄₁⁰π⁺ ×
  B(D̄₁⁰ → D̄⁰π⁺π⁻ NR) = 2.2·10⁻⁴, the like-for-like product of line 4318 × the D₁ → D⁰π⁺π⁻ PHSP
  line (0.172): c_prod 0.69 (line 4318 keeps its exact c 0.78 ± 0.33); S041.310 (K⁺π⁻)NR π⁺γ (its
  line 4424 is commented out).
- Line 818 (B⁰ → Σ̄_c(2455)⁰pπ⁻) is set to 1·10⁻⁵ with the comment "Gamma_506 UL<0.31e-4", the limit of
  the Σ_c(2520)⁰ mode; PDG measures the Σ_c(2455)⁰ mode at 1.08·10⁻⁴ (S042.223), so it already takes
  c = 10.8. Noted, no action (share 0.005 %).

**Decision (2026-11-18): option (c), AGREED, not yet implemented.** Per line, in the exceptions file
(new action naming the NR entry; the total becomes a closure check only):
- NR entry as the source: 816 (0.53 ± 0.10), 1068, 1070, 1078, 4517, 4518, 4519, 4520, 1159 (≈ 1.0),
  5022 (0.52), 4437 (0.73).
- Remainder kept: 4216 (0.43 ± 0.48), 4217 and 4218 (0.96), 510 (2.14 ± 0.70), because their lines
  stand for components that have no line of their own.
- S041.579: a product cross-check of line 4318 only (c_prod), c unchanged.
Reason: a measured non-resonant part is the right source only where the decay file has a line for
every other measured component; otherwise the phase-space line carries those components too.
Visible effect: only line 816 (0.048 %).

*P6. Narrow resonances inside PDG totals (opened 2026-11-18, from the P2 check).* A line feeds a total
only through broad resonances (width ≥ 10 MeV); narrow ones are never folded. That is right where the
measurement vetoes them (checked: D\* in Dππ, D̄⁰K⁺π⁻, Dππℓν; charmonium in K(\*)ℓℓ, J/ψ4π, J/ψηK,
J/ψKππ) and wrong where it includes them, so the direct line's remainder is too large. Found (judged
from the papers or footnotes):

| Total | Narrow state inside | Direct line(s) | Share % | c now → folded |
|---|---|---|---|---|
| B⁰ → D\*⁻D⁺K⁰ + D⁻D\*⁺K⁰ (S042.265, BaBar 2011 "including nonresonant and resonant modes") | D_s1(2536)⁺ → D\*⁺K⁰ (line 801) | 653 + 654 | 3.3 + 8.4 | 0.985 → 0.964 |
| B⁺ → D̄\*⁰D\*⁰K⁺ (S041.335) | D_s1(2536)⁺ (4347) | 4213 | 1.0 | 0.987 → 0.942 |
| B⁺ → D̄⁰D\*⁰K⁺ (S041.334) | D_s1(2536)⁺ (4346) | 4212 | 0.58 | 0.996 → 0.964 |
| B⁰ → Λ̄_c⁻pπ⁺π⁻ (S042.161) | Σ_c(2455) (818, 819) | 816 | 0.048 | 0.886 → 0.594 (P2 then uses the NR entry) |
| B⁰ → J/ψK\*⁰π⁺π⁻ (S042.214, CDF 2002 counts ψ(2S) candidates) | ψ(2S) → J/ψππ (481–483) | 472 | 0.039 | 0.965 → 0.66 |
| B⁰ → J/ψπ⁺π⁻, B⁺ → π⁺π⁻π⁺, B⁺ → J/ψK⁺π⁺π⁻ | ω → π⁺π⁻ | 451, 4517, 4083 | ≤ 0.005 | −0.02 … −0.09 |
| K K K, K\*K K, K⁺K⁻π⁰ totals (LEES 2012O keeps φ and χ_c0) | φ (and χ_c0) | 4520, 1078, 4668, 1222, 1080 | 0 | −0.05 … −0.22 |

D_s1(2536) decays 100 % to D\*K in the decay file (half D\*⁺K⁰, half D\*⁰K⁺). Numbers from the check,
estimated by hand (σ approximate), not yet from a rerun. Still OPEN: options and decision.

*P3. Entries measured in a mass window.* A scan of the footnotes of all 615 PDG entries that decay-file
lines use or feed (pdgapi listings; 5 did not parse) finds window cuts only in charmless, radiative
and baryonic modes, at most 0.014 % of the yield: B⁰ → ρ⁰K⁺π⁻ (S042.461, only 0.75 < M(Kπ) < 1.2 GeV:
gives line 1140 c = 0 and flags the exact lines 1173, 1180), B⁰ → K⁺π⁻γ (S042.231, only
1.25 < M(Kπ) < 1.6 GeV: flags the exact K\*⁰γ line 871 `node_not_closed`), the B → Kππγ totals
(S041.307, S041.308, S041.474, S042.310, S042.376; M(Kππ) < 1.8–2.4 GeV), and some p p̄ / ΛΛ̄ modes
(M(p p̄) or M(ΛΛ̄) cuts). Proposal: exclude the entries whose averaged measurements are all
restricted (`exclude_node`), so that no flag on an exact line comes from them. No charm mode is
affected.

*P3, check and decision (2026-11-18).* The windows were re-read in the pdgapi footnotes: S042.461
(Kyeong 2009, 0.75 < M(K⁺π⁻) < 1.20 GeV), S042.231 (Nishida 2002, 1.25 < M(Kπ) < 1.6 GeV), S041.307,
S041.308, S041.474, S042.310, S042.376 (BaBar 2016 and 2007, Belle 2005 and 2002; M(Kππ) < 1.8–2.4
GeV); every averaged input is restricted. Effects now: line 1140 (ρ⁰K⁺π⁻) c = 0 (clamped remainder);
`node_not_closed` on exact lines 1139, 1173, 1180, 1666, 1859, 1883 (S042.461), 871, 876, 877
(S042.231), 4415–4420, 874–877 (the Kππγ totals). Largest share 0.014 % (4419). No charm mode.
**Decision (2026-11-18): option (a), AGREED, not yet implemented.** `exclude_node` for every entry
whose averaged measurements are all window-restricted, with the window in `reason`; line 1140 then
has no entry (class none, c = 1). Reason: a windowed rate cannot be compared with the full final
state, and its only effect is false flags on exact lines.

*P4. LHCb 2023, B⁺ → (K_S⁰Kπ)K* (AAIJ 2023AH, normalized to B⁺ → J/ψK⁺): S041.797 K⁰K⁺K⁻π⁺ =
3.4·10⁻⁴ gives line 4676 c = 29.5; S041.799 χ_c0K⁰π⁺ = 1.45·10⁻³ gives line 4130 c = 6.8; S041.798
K⁰K⁺K⁺π⁻ does not close (0.1, −8.5σ). The values look ten times too large next to related modes
(K⁺K⁻K⁺, χ_c0K⁺ = 1.5·10⁻⁴), and η_c, χ_c0 are not folded, so the charmonium part lands on the
phase-space lines. Proposal: exclude the three entries until the paper is read. At most 0.004 % of
the yield.

*P4, check and decision (2026-11-18).* Paper read: LHCb, arXiv:2304.14891 v2, PRD 108, 032010 (2023);
each of the three PDG entries is this measurement alone. Lines and values now: S041.797 sets the
direct line 4676 (1·10⁻⁵) to c = 29.5 ± 3.9 (also fed by 4668, 4671, 4682, 4684, 5083); S041.798 has no
direct line, its feeders (4669, 4670, 4683, 4685, 4627, 5090) are unmeasured and the total is −8.5σ;
S041.799 sets line 4130 (χ_c0K⁰π⁺, 2·10⁻⁴) to c = 6.8 ± 1.1 (4129, χ_c0K\*⁺ at its PDG limit, also
feeds it). Shares: 4129 0.013 %, 4130 0.004 %, the rest 0.
- Content of the totals: LHCb subtracts open charm only (D⁰, D_s peaks, Table 20); charmonium stays
  (η_c alone 24 % of K_S⁰K⁺K⁻π⁺ by Table 21; J/ψ, η_c(2S), χ_c0, χ_c1 about 12 % more). The code does
  not fold η_c, χ_c0 (`NO_FOLD_DEFAULT`) or J/ψ, so that part lands on line 4676. With charmonium, φ
  and ω folded, the decay file gives 1.10·10⁻⁴ (K⁰K⁺K⁻π⁺; now 6.0·10⁻⁵) and 0.63·10⁻⁴ (K⁰K⁺K⁺π⁻; now
  2.7·10⁻⁵): still 3–4.5 times below PDG.
- Normalization (our reading, not confirmed; no erratum on INSPIRE): with B(X) = f₂ R₂(X) × 5.71·10⁻⁶
  (eq. 35), the charmonium modes have f₂ = 1 (η_cK⁺: 2.83 = 4.95 × 0.571; they reproduce PDG), while
  K⁰K⁺K⁻π⁺ (34.01 = 2.89 × 20.6 × 0.571), K⁰K⁺K⁺π⁻ (28.01 = 2.89 × 17.0 × 0.571) and χ_c0K⁰π⁺
  (1.45·10⁻³ = 2.89 × 0.53 × 5.71·10⁻⁶ × 165) have f₂ = 2.89 = 2/B(K_S → π⁺π⁻). Signal and reference
  are both reconstructed with K_S → π⁺π⁻ and the reference BF (PDG M070.335, K_S⁰K±π∓) refers to K_S,
  so we expect a net factor 1 (×2 for K⁰, ×½ for the one charge combination of the reference). With
  f₂ = 1: 1.18·10⁻⁴, 0.97·10⁻⁴ (close to the folded decay file) and 5.0·10⁻⁴. Consistent with this
  reading: LHCb's own 2.6–3.2σ tension of χ_c2K⁰π⁺ with Belle, and χ_c0K⁰π⁺ = 1.45·10⁻³ against
  BaBar's B(χ_c0K\*⁺) < 2.1·10⁻⁴.
**Decision (2026-11-18): option (a), AGREED, not yet implemented.** `exclude_node` for S041.797,
S041.798, S041.799, with both points in `reason`. Line 4676: class none, c = 1; line 4130: no c from
these entries; the `node_not_closed` flags of S041.798 go away. Reason: the totals contain
charmonium that the matching does not fold, and their normalization is in doubt; the effect on the
yield is at most 0.013 %. Options not taken: fold charmonium only (4676 would still get c ≈ 23);
use the values divided by 2.89 (our own unconfirmed re-derivation).

*P5. B⁰ → D\*⁻ηπ⁺ and B⁺ → D̄⁰ηπ⁺ measured (added 2026-11-18).* Source: Belle (711 fb⁻¹) + Belle II
(365 fb⁻¹), "Studies of the decays B⁰ → D\*⁻ηπ⁺ and B⁺ → D̄⁰ηπ⁺ in Belle and Belle II",
BELLE2-PUB-PH-2025-024 v12 (JHEP draft, plots marked preliminary), provided by the user; it is
ref. [22] of the B → X_sγ note. Facts, checked by two independent readers:
- B(B⁰ → D\*⁻ηπ⁺) = (2.78 ± 0.24 ± 0.19)·10⁻⁴, B(B⁺ → D̄⁰ηπ⁺) = (5.70 ± 0.26 ± 0.44)·10⁻⁴. The
  D_s⁺ → ηπ⁺ contributions are not signal, and the band M(ηπ) = 1.90–2.05 GeV is vetoed: the totals
  are the sums of nine (M, M(ηπ)) bins (tables 3, 4) without that band. Interpolating the
  neighbouring bins, the band would add about 4–6 % (phase space alone: 6.8 % and 6.4 %).
- Structure: B⁰ is about half B⁰ → D̄\*\*⁰η (D̄\*\*⁰ → D\*⁻π⁺: (1.46 ± 0.15)·10⁻⁴), with no D\*\*⁻/D′ →
  D\*⁻η signal (< 3.1·10⁻⁵); B⁺ is mostly D̄⁰a₀(980)⁺ / a₂(1320)⁺ (about 60 %, not separated), plus
  D̄\*\*⁰(→ D̄⁰η)π⁺ = (0.85 ± 0.25)·10⁻⁴ (3.2σ).
- B⁰ → D⁻ηπ⁺ and B⁺ → D̄\*⁰ηπ⁺ are not measured.
- Decay file: these final states have one explicit line each, phase space: 733 (D\*⁻ηπ⁺,
  2.56·10⁻⁴) and 4269 (D̄⁰ηπ⁺, 4·10⁻⁴); 732 (D⁻ηπ⁺) and 4293 (D̄\*⁰ηπ⁺) are the unmeasured partners.
  No B → D a₀/a₂ or B⁰ → D̄\*\*⁰η line exists and no D\*\* decay block has an η channel. All four are
  now class none, c = 1.
- c from the paper: line 733 c = 2.78/2.56 = 1.09 ± 0.12; line 4269 c = 5.70/4.00 = 1.43 ± 0.13
  (stat and syst in quadrature; without the D_s-band correction).
- Caveat: the generic PYTHIA lines (e.g. B⁰ lines 2134–2158) can also make these final states; in
  MC15 they were the only source (X_sγ note). The c above scales only the explicit lines.

Options: (a) leave the four lines at c = 1 (N1) until PDG lists the result; (b) new exception
action `external` (mother, key, value, error, source) that sets c = value/BF_MC for a line with no
PDG entry, flag `external`; apply it to 733 and 4269, keep 732 and 4293 at c = 1 ± 1; (c) as (b),
and also give 732 and 4293 the measured ratios of their partners (1.09, 1.43) with 100 %
uncertainty, as the X_sγ note does. Sub-choice for (b)/(c): use the totals as published, or add
the D_s-band estimate (+5 %) as an extra uncertainty. Recommendation: (b), totals as published
with the band as an extra 5 % uncertainty; the PYTHIA part goes to piece 3 (the "PYTHIA ≥ 2 charm"
class does not cover it, so the check is a truth-level count of D\*⁻ηπ⁺ / D̄⁰ηπ⁺ from PYTHIA
lines). Shapes stay phase space; the paper's binned maps (tables 3, 4) could correct them later.

*P5, check and decision (2026-11-18).* Numbers re-read in the PDF (abstract lines 16–17; the two
results on pp. 25 and 27; D_s veto 1.90–2.05 GeV in M(ηπ), lines 367–368, 391–394). Max yield shares:
732 and 733 0.26 %, 4269 and 4293 0.03 %. Why PYTHIA does not make these B decays (corrected
2026-11-18; an earlier version of this paragraph gave the sample count below as the proof, which it is
not): the daughter-order rule can only show that a decay is PYTHIA, never that it is not. The reason
is the Belle II patch `evtgen-02-00-01-avoid-double-counting.patch` (belle2/externals, applied in
`Makefile.targets` since 2021-03-17): after each PYTHIA decay of a B, `EvtDecayTable::inChannelList`
compares the first-generation daughters, as a set (order ignored), with every non-PYTHIA line of
that B's decay table, zero-BF lines included; on a match PYTHIA decays the B again (up to 1000 times).
Lines 732, 733, 4269, 4293 exist, so PYTHIA cannot produce B → D(\*)ηπ with these three daughters.
Not excluded by the patch: PYTHIA reaching D(\*)ηπ through a resonance among the B daughters (D(\*)a₀⁺,
D(\*)a₂⁺, D̄\*\*⁰η). In the 12 sample files no PYTHIA decay has such a daughter list (count of
2026-11-18); PYTHIA does make D(\*)ηπ⁺ plus further particles (4–7 daughters), which are other final
states. So the caveat above does not apply to our samples. The externals version of MC16rd is not
traced (`docs/B1_PIECE1_REVIEW.md`, section 4.4); release-08 postdates the patch. B → D(\*)D_s with D_s → ηπ reaches the same final state through the narrow D_s,
which is not folded; that agrees with the paper, which excludes it (consistent with P6).
**Decision (2026-11-18): option (b), AGREED, not yet implemented.** New exception action `external`
(mother, key, value, error, source; flag `external`): line 733 c = 2.78/2.56 = 1.09 ± 0.13, line 4269
c = 5.70/4.00 = 1.43 ± 0.14 (totals as published; stat and syst in quadrature plus 5 % for the vetoed
D_s band); 732 and 4293 stay at c = 1 ± 1 (N1). Reason: the only measurement of these final states;
the action is generic and can later carry the gap-mode recommendation. Shapes stay phase space.

*Also checked:* B⁺ → D⁺K⁺π⁻ (line 5464) c = 275 is a real correction (the decay file's 2·10⁻⁸ against
LHCb's 5.6·10⁻⁶), share 0.

*P6, check and decision (2026-11-18).* Full list of the D_s1(2536) cases (the P2 check had found three
of the eight totals): every B → D(\*)D_s1⁺ line (801 D⁻, 802 D\*⁻, 4346 D̄⁰, 4347 D̄\*⁰; product c 0.64, 0.60,
0.88, 1.07) feeds two D(\*)D̄(\*)K final states through D_s1⁺ → D\*⁺K⁰ / D\*⁰K⁺ (50 % each). S042.266
also averages Belle 2007 (DALSENO 2007, arXiv:0706.2045) and BaBar 2006 (AUBERT,B 2006Q,
hep-ex/0608016), read on 2026-11-18: both obtain the BF from all candidates (Belle's Mbc–ΔE fit;
BaBar quotes the D_s1(2536) fraction of the total, 0.092) and remove the D_s1 region only in their
time-dependent CP analyses, so they include it as BaBar 2011 does.
**Decision (2026-11-18): option (a), DONE.** A `fold` exception per total whose measurement includes
the narrow state (E22), with the measurement and the reason in `reason`; a test for `fold`.
Options not taken: only the D_s1 entries; folding every narrow state by default with `no_fold` where
vetoed.

## 5j. Implementation of P2–P5 (2026-11-18)

Implemented in `scripts/tools/pdg_match.py` (new actions `nonres_direct` and `external`, loader checks,
docstring), `Samples/dec/pdg_exceptions.json` (28 → 57 entries: E17–E21 in section 3) and
`scripts/tests/test_pdg_match.py` (new test `test_nonres_external_and_windows_nov18`; the old
assertion c ≈ 6.8 for χ_c0K⁰π⁺ replaced). Tests: 33 (pdg_match) and 15 (decay_table) pass. Outputs
rerun: `b_mode_pdg_table.csv`, `b_mode_pdg_review.csv` (462 → 531 rows), `b_mode_pdg_nodes.csv`
(591 → 576), `b_mode_isospin_check.csv` (χ_c0Kπ pair only_bp → neither), `docs/B1_PIECE2_CASES.md`
(17 cases in full, 28 small; was 40). A rerun reproduces the outputs exactly.

Every B⁰/B⁺ line whose c or σ_c moved (anti-B conjugates follow):

| Line | Final state | Before | After | Max share % |
|---|---|---|---|---|
| 733 | D\*⁻ηπ⁺ | 1 (none) | 1.086 ± 0.131 (external) | 0.26 |
| 4269 | D̄⁰ηπ⁺ | 1 (none) | 1.425 ± 0.146 (external) | 0.03 |
| 816 | Λ̄_c⁻pπ⁺π⁻ | 0.886 ± 0.135 | 0.530 ± 0.096 (nonres) | 0.048 |
| 4130 | χ_c0K⁰π⁺ | 6.78 ± 1.14 | 1 (none; P4) | 0.004 |
| 1068 | π⁺π⁻K⁰ | 0 ± 0.87 | 0.997 ± 0.16 | 0 |
| 1070 | K⁺π⁻π⁰ | 3.04 ± 2.63 | 1.00 ± 0.23 | 0 |
| 1078 | K⁺K⁻K⁰ | 0.716 ± 0.039 | 1.00 ± 0.31 | 0 |
| 1159 | ωK⁺π⁻ | 1 (none) | 1.00 ± 0.19 | 0 |
| 4517 | π⁺π⁻π⁺ | 0.585 ± 0.61 | 1.00 ± 0.24 | 0 |
| 4518 | K⁺π⁻π⁺ | 0 ± 0.77 | 0.998 ± 0.11 | 0 |
| 4519 | K⁺K⁻π⁺ | 2.73 ± 0.29 | 1.00 ± 0.16 | 0 |
| 4520 | K⁺K⁻K⁺ | 1.29 ± 0.067 | 0.998 ± 0.16 | 0 |
| 5022 | pΛ̄π⁺π⁻ | 0.217 ± 0.28 | 0.525 ± 0.098 | 0 |
| 4437 | K⁺μ⁺μ⁻ | 0.746 ± 0.059 | 0.728 ± 0.046 | 0 |
| 1140 | ρ⁰K⁺π⁻ | 0 ± 2.9 | 1 (none; P3) | 0 |
| 4676 | K⁺K⁻K⁰π⁺ | 29.5 ± 3.9 | 1 (none; P4) | 0 |
| 5026 | ΛΛ̄K\*⁺ | 1 ± 0.48 (exact, S041.539) | 1 (none; P3) | 0 |

- 16 lines that fed only excluded totals lose `unmeasured` (1 ± 1 → class none, c = 1 without σ;
  N1 will settle these): 1859, 1903, 1977, 1978, 2011, 4627, 4669–4671, 4682–4685, 5090, 5312, 5355;
  share 0.
- Unchanged as decided: 4216 (0.427 ± 0.481), 4217 (0.959), 4218 (0.957), 510 (2.14); 732 and 4293
  (c = 1); 4318 (0.783 ± 0.328, c_prod 0.985 → 0.946).
- BF by class: B⁰ node 3.42 → 3.31 %, none 10.61 → 10.58 %, new nonres 0.11 %, external 0.03 %; B⁺
  node 3.38 → 3.35 %, none 10.45 → 10.43 %, nonres 0.006 %, external 0.04 %. Yield by class: at most
  0.06 points move from had_none to had_exact (WC-comb hadB), ≤ 0.03 elsewhere (`nonres` and `external`
  count as had_exact).

To note:
1. *The σ of line 4269 is 0.146*, from the agreed formula (√(0.26² + 0.44² + 0.285²)/4.00); the
   decision record had rounded it to 0.14. Corrected in section 1 (0.15).
2. *Charmless totals no longer close, as expected under option (c):* with the non-resonant entry
   as the source of the direct line, the totals become closure checks, and the decay file's
   resonance lines do not add up to them: S042.80 (K⁰π⁺π⁻) +9.1σ, S042.81 (K⁰K⁺K⁻) +8.9σ, S041.282
   (K⁺π⁻π⁺) +6.6σ, S041.284 (K⁺K⁻π⁺) −6.8σ, S041.160 (K⁺K⁻K⁺) −4.9σ, S041.24 (pΛ̄π⁺π⁻) +2.6σ, S042.161
   (Λ̄_c⁻pπ⁺π⁻) −2.7σ. About 40 charmless exact lines get `node_not_closed`, all at share 0. The
   Λ̄_c⁻pπ⁺π⁻ and KKK totals are the unfolded Σ_c(2455) and φ of P6 (folded, Λ̄_c⁻pπ⁺π⁻ closes at
   about −0.5σ).
3. *S041.443 against S041.579:* same sub-decay signature; S041.443's LHCb input includes D₁ → D\*⁻π⁺,
   so the two are different quantities. The existing de-duplication keeps the more precise S041.579
   and marks S041.443 duplicate: they are not averaged, and the cross-check of line 4318 is now
   like for like with the decay file's D₁ → D⁰π⁺π⁻ (non-D\*) line.
4. *P3, baryonic windows found by the footnote scan* (49 baryonic entries used by the table):
   S041.356 (ΛΛ̄π⁺, a limit) and S041.539 (ΛΛ̄K\*⁺): M(ΛΛ̄) < 2.85 GeV; S041.744 (pp̄π⁺π⁰):
   M(π⁺π⁰) < 1.3 GeV; S042.32 (pp̄π⁺π⁻), S042.571 (pp̄K⁺π⁻): M(pp̄) < 2.85 GeV. Not excluded (they veto
   charmonium, not a window): S041.357, S042.455, S042.456, S041.21, S041.313.
5. *Review list grew by about 70 rows:* excluding an entry adds `exception_applied` to every line
   that fed it, so these charmless lines are now listed with why = flag (behavior unchanged).

## 5k. Implementation of P6 (2026-11-18)

18 `fold` entries (E22); exceptions file 57 → 75 entries. New test `test_narrow_folds_p6`; the
sum-node assertion of `test_real_misc` (S042.265) now subtracts the D_s1 line. Tests: 34 and 15
pass. Outputs and the case file rerun; the rerun reproduces itself.

Every B⁰/B⁺ line whose c moved (anti-B conjugates follow):

| Line | Final state | Total | how | Before | After | Max share % |
|---|---|---|---|---|---|---|
| 4207 | D̄\*⁰D\*⁺K⁰ | S041.331 | exact → node | 1.000 ± 0.134 | 0.945 ± 0.135 | 14.73 |
| 4205 | D̄⁰D\*⁺K⁰ | S041.330 | exact → node | 1.000 ± 0.101 | 0.948 ± 0.103 | 9.89 |
| 655 | D\*⁻D\*⁺K⁰ | S042.266 | exact → node | 1.000 ± 0.080 | 0.969 ± 0.081 | 8.65 |
| 654 | D⁻D\*⁺K⁰ | S042.265 | node | 0.985 ± 0.082 | 0.964 ± 0.082 | 8.43 |
| 649 | D\*⁻D\*⁰K⁺ | S042.263 | exact → node | 1.000 ± 0.087 | 0.976 ± 0.087 | 8.22 |
| 653 | D\*⁻D⁺K⁰ | S042.265 | node | 0.985 ± 0.082 | 0.964 ± 0.082 | 3.26 |
| 647 | D⁻D\*⁰K⁺ | S042.261 | exact → node | 1.000 ± 0.119 | 0.960 ± 0.120 | 2.70 |
| 4213 | D̄\*⁰D\*⁰K⁺ | S041.335 | node | 0.987 ± 0.117 | 0.942 ± 0.118 | 1.04 |
| 4212 | D̄⁰D\*⁰K⁺ | S041.334 | node | 0.996 ± 0.077 | 0.964 ± 0.078 | 0.58 |
| 472 | J/ψK\*⁰π⁺π⁻ | S042.214 | node | 0.965 ± 0.334 | 0.662 ± 0.342 | 0.039 |
| 451 | J/ψπ⁺π⁻ | S042.241 | node | 0.623 ± 1.283 | 0.607 ± 1.284 | 0.005 |
| 1080 | K⁺K⁻π⁰ | S042.230 | node | 0.510 ± 1.178 | 0.461 ± 1.182 | 0 |
| 1222 | K⁻K⁺K\*⁰ | S042.85 | node | 0.391 ± 0.759 | 0.172 ± 0.770 (now c_extreme) | 0 |
| 4083 | J/ψK⁺π⁺π⁻ | S041.19 | node | 1.050 ± 5.116 | 0.962 ± 5.137 | 0 |
| 4668 | K⁻K⁺K\*⁺ | S041.164 | node | 0.689 ± 0.674 | 0.501 ± 0.684 (now remainder_unstable) | 0 |

- Closure of the totals that are closure checks only: S042.161 (Λ̄_c⁻pπ⁺π⁻) −2.7σ → −0.5σ; S041.160
  (K⁺K⁻K⁺) −4.9σ → −1.2σ; S041.63 (π⁺π⁻π⁺) +1.6σ → +1.7σ; S042.81 (K⁰K⁺K⁻) +8.9σ → +13.5σ (with φ
  and χ_c0 folded the decay file is further above the PDG total; share 0).
- Yield by class: the five lines that were `exact` are now direct lines of a total (`node`), so up
  to 5.5 points of the yield move from "had. exact" to "had. node" (SR hadB: 32.1 → 26.6 and 10.1 →
  15.6); a change of class only.
- BF by class: B⁰ exact 30.4 → 28.3 %, node 3.3 → 5.5 %; B⁺ exact 35.0 → 33.8 %, node 3.4 → 4.7 %.
