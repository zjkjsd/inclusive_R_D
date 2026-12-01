# Step B1, piece 2: comparison of the decay file with PDG (review)

*Naming (2026-12-01): Part B steps renumbered (old B0–B9 = new B1–B10; step B1 is the former B0, the decay-table step); the Part B design pieces are now "design topics"; the old plan was split into PLAN_A/B/C. Regions renamed 2026-12-01: SR, CC-comb (former comb CR), WC-tight (former WC with the SR cut), WC-comb (former WC); RS is now CC.*

**Main goal of piece 2:** give every exclusive line of the decay file a correction c = BF_PDG / BF_MC
with an uncertainty σ_c, by comparing the decay file with PDG per PDG final state (not line by line),
and say for every line whether it is "measured".

Status: **DONE** (2026-11-17; follow-up points P2–P7 DONE 2026-11-18 and 2026-11-19). Parts of it were
later superseded by pieces 3 and 4 (see "Later changes" below). Last updated: 2026-12-01
(restructured; the piece-2 parts of section B.13 of the old plan `BDT_OPTIMIZATION_AND_BBBAR_PLAN.md`
merged in; content of 2026-11-27 unchanged apart from names).

**How to read this file.** Read the Summary (section 1) and the two big-picture tables (section 2)
first. Section 3 lists every point of piece 2 with its decision in one line and a link to its details.
Sections 4–11 are the details: files and CSV columns, the decisions with all current values, the
rules, the code, the exceptions register, the open items and the history. The reasons behind each
decision (facts, options, sources, the numbers of their day) are in the dated record
[`docs/B1_PIECE2_RECORD.md`](B1_PIECE2_RECORD.md); "record, section 5d" points there. The big picture of
Part B is in [`docs/PLAN_B_BBBAR_MODEL.md`](PLAN_B_BBBAR_MODEL.md); piece 1 (the parser) is in
[`docs/B1_PIECE1_REVIEW.md`](B1_PIECE1_REVIEW.md).

**Status labels** (as in all Part B files)

| Label | Meaning |
|---|---|
| **DONE** | implemented and the tables rerun (tests pass) |
| **AGREED** | discussed and agreed, not implemented yet |
| **STATED** | an input or fact provided by the analyst |
| **PROPOSED** | suggested, not yet discussed point by point |
| **OPEN** | not decided |

**Terms used in this file**

| Term | Meaning |
|---|---|
| comb | `bkg_combinatorial`: true D and true ℓ from *different* B mesons of the same BB̄ event. Two B decays per candidate: the "D side" (the B that made the D) and the "ℓ side" (the B that made the lepton) |
| hadB | `bkg_hadronicB_secondaryL`: true D and true ℓ from *one* hadronic B decay, the ℓ from a secondary charm decay. One B decay per candidate |
| SR | signal region, `lgb_tight` (Part A, [`docs/PLAN_A_SR_BDT_CUT.md`](PLAN_A_SR_BDT_CUT.md)) |
| CC-comb | correct-charge combinatorial control region (former "comb CR"): a BDT cut that selects comb + hadB; today `lgb_comb` |
| WC-comb | wrong-charge (same-sign: D and ℓ of the same charge) sample with the comb cut `lgb_comb` (former "WC"); WC-tight is the wrong-charge sample with the SR cut |
| decay file | `Samples/dec/DECAY_BELLE2_rel08.DEC`, the EvtGen master decay file of the MC16rd generic production |
| line, block | one decay of a B in the decay file (B → daughters, with a BF); a block is the list of lines of one B flavor |
| exclusive / PYTHIA | a B decay generated from an explicit line of the decay file / by PYTHIA (the inclusive "rest") |
| BF_MC | the rate of a final state in the decay file |
| PDG entry (node) | one branching-fraction entry of the PDG listing. `S042.n` is a B⁰ entry, `S041.n` a B⁺ entry; n is PDG's permanent identifier |
| total | a PDG entry for a multi-body final state that several decay-file lines feed (directly or through resonances) |
| direct line | the phase-space line of a multi-body final state, meant as its non-resonant part |
| product entry | a PDG entry of the form B(B → X Y) × B(X → …) |
| c, σ_c | correction of one exclusive line, c = BF_PDG / BF_MC, and its absolute uncertainty; c = 1 means "no correction" |
| pull | (c − 1) / σ_c: how many σ the decay file is away from PDG |
| gap modes | semileptonic D(\*)πℓν, D(\*)ππℓν, D(\*)ηℓν lines that fill the gap between the inclusive B → X_cℓν rate and the sum of the measured exclusive ones |
| N₁, N₂ | scale factors of the unmeasured hadronic B decays with one charm quark and with a cc̄ pair; defined in piece 3 |

Line numbers ("line 697") refer to `Samples/dec/DECAY_BELLE2_rel08.DEC`. Most are in the B⁰ and B⁺
blocks; anti-B lines (B̄⁰ 2000–3999, B⁻ 5500–7299) are named only where a decision concerns them.

**Later changes (update of 2026-11-27).** Pieces 3 and 4 superseded parts of this file: N1 by piece 3
(point 3.3); M3 by piece 4, point 4.1 (every c is a nominal event weight); M1 (D\*\*ℓν) and M2 by 4.6/4.7
(HFLAV 2023 `override` values; non-resonant D(\*)πℓν masked at c = 0; B⁰ D₀\*ℓν by `override`, 0.08 %;
exceptions E7 and E8 removed); the G5 Dππℓν remainders are now 2.64 (379, 403) and 3.33 (4011, 4038). The
exceptions file has 166 entries; the new actions `external`, `sub_decay`, `override`, `tau_ratio` are
documented in `pdg_match.py` and in [`docs/B1_PIECE3_REVIEW.md`](B1_PIECE3_REVIEW.md) (point 3.4, section 4.8) and
[`docs/B1_PIECE4_REVIEW.md`](B1_PIECE4_REVIEW.md) (points 4.5–4.7, sections 9–11). Current values: the decision table of
[`docs/B1_PIECE4_REVIEW.md`](B1_PIECE4_REVIEW.md) (sections 3 and 13).

**About the record file.** The review and the record were split on 2026-11-18; nothing was removed in
the split: the record holds the earlier sections 2 to 5k and the E6 discussion unchanged, and the
introduction of the file before the split. On 2026-12-01 this file was renumbered: the old sections 0,
1, 2, 3, 4 and 6 that the record mentions are now sections 4, 5, 6, 8, 9 and 11.


## 1. Summary

What piece 2 decided and built (DONE unless marked):

- **The unit of comparison is the PDG entry, not the decay-file line.** BF_MC of an entry is the sum
  over all decay-file lines that reach its final state, following the decay file's own sub-decays of
  broad resonances (section 6).
- **c comes from three sources, in a fixed order: exact, product, node** (M1, G3/G4). A multi-body total
  gives a c only to its **direct line** (the remainder after all other lines, clamped at 0, with 20 % of
  the subtracted part added to σ_c for interference). A resonance line never takes a c from a total.
- **Lines without a c:** `unmeasured` (feeds a measured total, no entry of its own) c = 1 ± 1; `limit`
  c = 1 (limit/2 ± limit/2 where the decay file is above the limit); `none` (no PDG entry) c = 1, since
  piece 3 (N1) with ± 1; `inclusive` (X_u ℓν, X_s) c = 1.
- **Fixed conventions:** K⁰ and K_S⁰ are one symbol (factor 2 per K_S, multi-K_S entries give no c);
  PDG "ℓ" entries apply to e and μ with the full value; anti-B rows take the result of their
  B⁰/B⁺ conjugate (`cp_transfer` where the blocks differ).
- **An exceptions file** (`Samples/dec/pdg_exceptions.json`) corrects the automatic matching, each entry
  with its reason: misprints in the PDG listing, charge-summed entries, entries measured in a mass window,
  lines with the wrong flavor, measurements not in PDG. 79 entries at the end of piece 2 (register E1–E23,
  section 8); 166 since piece 4 (2026-11-26).
- **Mode decisions with a visible yield:** B⁰ → D⁻a₁⁺ from the D⁻3π total (D1); D(\*)D_s0\*(2317) products
  with 20 % extra (D2); D\*±D∓ as a charge sum (D3); ψ(3770)K⁺ from the per-channel products, widened for
  the LHCb tension (P1); B⁰ → ψ(3770)K⁰ by isospin (I1); B⁺ → D̄₁⁰ρ⁺ at limit/2 (G3); two wrong-flavor B±
  lines vetoed (G6); the D\*⁻ηπ⁺ and D̄⁰ηπ⁺ lines from a Belle/Belle II paper not yet in PDG (P5).
- **Follow-up points P2–P7 (2026-11-18/19):** measured non-resonant entries as source of the direct line
  (P2); window-restricted and doubtful entries excluded (P3, P4); narrow resonances folded where the
  measurement includes them (P6); two B⁰ lines with the wrong charm flavor vetoed and reported to
  Belle II (P7).
- **Four independent checks** (R1–R4): two code reviews, an audit of this document and of the case file;
  all findings fixed or noted.
- **Headline:** about 40 % (B⁰) and 45 % (B⁺) of all B decays are exclusive lines with a measured c; about
  10.5 % are exclusive lines without a PDG measurement. With all c applied the exclusive lines lose
  3.6 % (B⁰) and 4.3 % (B⁺) of all B decays (4.75 % and 5.59 % after pieces 3 and 4). Section 2.
- **Superseded later:** N1 by piece 3, M3 by piece 4 (4.1), the semileptonic decisions M1 (D\*\*ℓν) and M2
  by piece 4 (4.6/4.7); see "Later changes" above.
- **Still open (recorded, not forced):** totals that stay above PDG by decision, charmless totals that no
  longer close, and the shapes of phase-space lines (c corrects rates only). Section 9.


## 2. Big-picture tables

### 2.1 Headline numbers: share of all B decays by class

Exclusive lines of the decay file, share of all B decays (end of piece 2, 2026-11-17):

| Class | B⁰ | B⁺ |
|---|---|---|
| measured, exact | 30.5 % | 35.0 % |
| measured, node (direct lines) | 3.4 % | 3.4 % |
| measured, product | 5.7 % | 6.8 % |
| measured, isospin | 0.8 % | – |
| limit only | 0.3 % | 0.6 % |
| no PDG entry or unmeasured | 10.6 % | 10.5 % |
| inclusive | 0.4 % | 0.4 % |

- Final states with a c: 242 (B⁰) and 221 (B⁺); |pull| < 1 for 170 and 172, |pull| > 3 for 22 and 17.
- All c applied, the exclusive lines lose 3.6 % (B⁰) and 4.3 % (B⁺) of all B decays (semileptonic
  about 1.0 % and 0.6 %). Belle II's tag-mode study gave such a loss back to PYTHIA; here the free
  PYTHIA normalizations of the model absorb it (piece 4). *Update 2026-11-24:* with the piece-3
  externals the loss is 5.5 % (B⁰) and 6.0 % (B⁺); *update 2026-11-27:* after the semileptonic
  corrections of 4.6/4.7 it is 4.75 % (B⁰) and 5.59 % (B⁺) (semileptonic 0.23 / 0.18 %), k = 1.10 / 1.13;
  piece 4 (4.1) keeps no rescaling, N₁ free (`docs/B1_PIECE4_REVIEW.md`).
- Largest corrections with a visible share: D(\*)D_s0\*(2317) 0.05–0.14 (D2); D⁺D⁻K⁺ 0.43 ± 0.48 and
  ψ(3770)K⁺ 0.53 ± 0.37 (P1); D̄₁⁰ρ⁺ 0.19 ± 0.19; B⁺ D̄₀\*⁰ℓν 0.35 ± 0.21 and B⁰ D₀\*⁻ℓν by isospin
  (piece-2 values; since 4.6/4.7 both by `override` to HFLAV 2023, c = 0.206 and 0.221).

### 2.2 Yield by class in the samples

Percent of the PID-weighted yield (e and μ, run1 and run2, charged and neutral B), per region and
table. "comb, D side" and "comb, ℓ side" are the two B decays of comb; "hadB" is the one B decay of
hadB. Classes: "excl. SL" exclusive semileptonic; "had." exclusive hadronic, by source of c; "had. none"
hadronic exclusive lines without a PDG measurement.

*Date of the numbers.* This table is of the end of piece 2 (2026-11-17). It predates the piece-3
externals (about 3 % of the yield moved from "had. none" to "had. exact"), and an exact → node shift of
1–6 points is already in the repository's first commit: see the M1 side findings (2026-11-30) in
[`docs/B1_MODEL_CODE_REVIEW.md`](B1_MODEL_CODE_REVIEW.md). The current shares by model class are the
three share tables of [`docs/PLAN_B_BBBAR_MODEL.md`](PLAN_B_BBBAR_MODEL.md), section 3.

| Region | Table | excl. SL | had. exact | had. node | had. product | had. isospin | had. limit | had. none | inclusive | PYTHIA, 0 charm | PYTHIA, 1 charm | PYTHIA, ≥ 2 charm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SR | comb, D side | 13.4 | 10.4 | 4.2 | 1.8 | 0.1 | 0.0 | 14.4 | 0.0 | 0.1 | 38.6 | 17.1 |
| SR | comb, ℓ side | 50.5 | 7.3 | 1.9 | 1.8 | 0.0 | 0.1 | 5.9 | 0.5 | 0.2 | 26.8 | 5.0 |
| SR | hadB | 0.8 | 32.1 | 10.1 | 9.2 | 0.3 | 0.0 | 25.5 | 0.0 | 0.0 | 2.2 | 19.8 |
| CC-comb | comb, D side | 7.6 | 13.6 | 4.5 | 3.0 | 0.1 | 0.2 | 14.3 | 0.0 | 0.1 | 42.8 | 13.8 |
| CC-comb | comb, ℓ side | 45.3 | 9.6 | 2.2 | 2.5 | 0.0 | 0.1 | 6.4 | 0.6 | 0.2 | 28.2 | 4.8 |
| CC-comb | hadB | 0.6 | 21.5 | 9.1 | 7.0 | 0.3 | 0.0 | 31.6 | 0.0 | 0.0 | 5.1 | 24.8 |
| WC-comb | comb, D side | 7.0 | 10.8 | 3.7 | 3.0 | 0.1 | 0.4 | 14.3 | 0.0 | 0.1 | 50.5 | 10.1 |
| WC-comb | comb, ℓ side | 76.4 | 5.0 | 1.0 | 1.5 | 0.0 | 0.0 | 3.9 | 1.1 | 0.1 | 7.8 | 3.2 |
| WC-comb | hadB | 6.0 | 12.9 | 3.5 | 3.3 | 0.0 | 0.3 | 14.3 | 0.0 | 0.0 | 51.8 | 7.8 |

- "had. none" (hadronic exclusive lines without a PDG measurement) is 14–32 % of the yield and is
  the subject of piece 3, together with the PYTHIA columns.


## 3. Points dealt with

### 3.1 Decided points

The full decision of each point, with all current values, is in [section 5](#5-decisions-with-their-current-values);
the reasons are in the record.

| # | Point | Status | Decision in one line | Details |
|---|---|---|---|---|
| — | Plan of piece 2 (unit, classes, hand-checked list, conventions, output) | PROPOSED 2026-11-13, then implemented | the plan as written, refined by the points below | [§10.1](#101-the-plan-of-2026-11-13-proposed) |
| M1 | Sources of c | DONE (2026-11-17) | resonance lines only from their own exact or product entry, else `unmeasured` 1 ± 1; a total gives c only to its direct line. D\*\*ℓν values since superseded by 4.6 | [§5](#5-decisions-with-their-current-values), [§6](#6-rules-as-implemented); record 2 (M1), 2a |
| M2 | Non-resonant D(\*)πℓν lines | DONE (2026-11-17); superseded 2026-11-26 by 4.6/4.7 | then `unmeasured` 1 ± 1, B⁰ D₀\*ℓν by isospin; now masked (c = 0), D₀\*ℓν by `override` | [§5](#5-decisions-with-their-current-values); record 2 (M2), 2a |
| M3 | Which c may become weights | AGREED in principle (2026-11-16); superseded by 4.1 | exact, product and direct-line c; final rule in piece 4 | [§5](#5-decisions-with-their-current-values); record 2 (M3) |
| M4 | Cache D-meson decays from PDG | AGREED (2026-11-17) | not now; short check of the D chain BFs for Part B, D table with Part C | [§5](#5-decisions-with-their-current-values); record 2 (M4) |
| E1–E5 | Misprint rewrites, D_sJ charge, D\*±D∓ as a sum | DONE (2026-11-16, 2026-11-17) | rewrite or exclude the PDG entries | [§8](#8-the-exceptions-file) |
| E6 | ψ(2S)K₁(1270)⁺ against the ψ(2S)K⁺π⁺π⁻ total | DONE (2026-11-17) | entry excluded; line 4108 `unmeasured` | [§5](#5-decisions-with-their-current-values), [§8](#8-the-exceptions-file); record E6 |
| D1 | B⁰ → D⁻a₁⁺ | DONE (2026-11-17) | c from the D⁻π⁺π⁺π⁻ total: 1.06 ± 0.11 | [§5](#5-decisions-with-their-current-values); record 4 (D1) |
| D2 | B → D(\*)D_s0\*(2317) | DONE (2026-11-17) | product c with 20 % extra uncertainty | [§5](#5-decisions-with-their-current-values); record 4 (D2) |
| D3 | B⁰ → D\*±D∓ | DONE (2026-11-16) | both lines from the charge-sum entry: 1.01 ± 0.10 | [§5](#5-decisions-with-their-current-values); record 4 (D3) |
| I1 | B⁰ → ψ(3770)K⁰ | DONE (2026-11-17) | by isospin from B⁺: 0.50 ± 0.35 | [§5](#5-decisions-with-their-current-values); record 2c |
| G1 | D⁻a₁⁺ against the D⁻3π total | DONE (2026-11-17) | = D1 | [§5](#5-decisions-with-their-current-values) |
| G2 | Non-resonant D(\*)πℓν | DONE (2026-11-17) | = M2; the D(\*)πℓν totals stay open | [§5](#5-decisions-with-their-current-values) |
| G3–G4 | Direct (non-resonant phase-space) lines of a PDG total | DONE (2026-11-17) | c = remainder of the total, clamped at 0, σ_c + 20 % of the subtracted part | [§5](#5-decisions-with-their-current-values); record 5a |
| G5 | ψ(3770) and the D D̄ K totals | DONE (2026-11-17) | option P+ of P1; Dππℓν direct lines keep the remainder | [§5](#5-decisions-with-their-current-values); record 5d |
| G6 | Lines with the wrong flavor | DONE (2026-11-17) | S042.314 as a charge sum; line 4349 vetoed; `cp_transfer` for 5892 | [§5](#5-decisions-with-their-current-values); record 5f |
| G7 | J/ψ Kπ, J/ψ Kππ, J/ψ ωK totals | DONE (2026-11-17) | option (a): rules as agreed; J/ψK⁰π⁺π⁻ stays 2.8 × PDG, flagged | [§5](#5-decisions-with-their-current-values); record 5h |
| P1 | B⁺ → ψ(3770)K⁺ and the D⁺D⁻K⁺ total | DONE (2026-11-17) | option P+: c from the per-channel products, 0.53 ± 0.37, `measurement_conflict` | [§5](#5-decisions-with-their-current-values); record 5d |
| N1 | Lines with no PDG entry anywhere | DONE (2026-11-20, in piece 3) | c = 1 ± 1; above own limit: limit/2 ± limit/2 | [§5](#5-decisions-with-their-current-values); [`docs/B1_PIECE3_REVIEW.md`](B1_PIECE3_REVIEW.md), point 3.3 (section 4.7) |
| N2 | PDG reference attached to flagged lines | DONE (2026-11-17) | columns `dec_lines`, `fed_nodes`, `node_info`; node report | [§4](#4-files-and-how-to-read-them); record 5e |
| R1 | First independent review | DONE (2026-11-17) | five findings fixed, others corrected, superseded or noted | [§5](#5-decisions-with-their-current-values); record 5b |
| R2 | Second independent review | DONE (2026-11-17) | 14 findings fixed, 2 refuted | record 5g |
| R3 | Audit of this document | DONE (2026-11-18) | stale parts rewritten, wrong facts corrected | record 5h |
| R4 | Audit of the case file | DONE (2026-11-18) | generator fixed; numbers confirmed independently | record 5i |
| P2 | PDG entries for the non-resonant part of a total | DONE (2026-11-18) | option (c): the NR entry is the source of the direct line where possible | [§5](#5-decisions-with-their-current-values); record 5i, 5j |
| P3 | Entries measured in a mass window | DONE (2026-11-18) | option (a): `exclude_node` | [§5](#5-decisions-with-their-current-values); record 5i, 5j |
| P4 | LHCb 2023 B⁺ → (K_S⁰Kπ)K entries | DONE (2026-11-18) | option (a): `exclude_node` | [§5](#5-decisions-with-their-current-values); record 5i, 5j |
| P5 | Belle/Belle II B⁰ → D\*⁻ηπ⁺, B⁺ → D̄⁰ηπ⁺ (not in PDG) | DONE (2026-11-18) | option (b): new action `external` | [§5](#5-decisions-with-their-current-values); record 5i, 5j |
| P6 | Narrow resonances inside PDG totals | DONE (2026-11-18) | option (a): `fold` per total | [§5](#5-decisions-with-their-current-values); record 5i, 5k |
| P7 | B⁰ lines 806 and 1002 with the wrong charm flavor | DONE (2026-11-19, in piece 3) | veto, rewrite the PDG texts, report to Belle II | [§5](#5-decisions-with-their-current-values); [`docs/B1_PIECE3_REVIEW.md`](B1_PIECE3_REVIEW.md), section 4.5 |

### 3.2 Still open from piece 2

| Item | Status | One line | Details |
|---|---|---|---|
| Totals that stay above PDG by decision | OPEN (recorded, flagged, not forced) | J/ψK⁰π⁺π⁻ 2.8×, D⁰D̄⁰K⁺π⁻ 1.6×, the D(\*)πℓν totals | [§9](#9-open-items) |
| Charmless totals that no longer close since P2/P6 | OPEN (recorded, share 0) | five totals between −6.8σ and +13.5σ | [§9](#9-open-items) |
| Shapes of phase-space lines | OPEN (recorded) | c corrects rates only, not the resonance content | [§9](#9-open-items) |
| Short check of the D chain BFs (M4) | AGREED, still to do | a table of the few chain BFs against PDG | [§5](#5-decisions-with-their-current-values); record 2 (M4) |
| N1, semileptonic gap modes, piece-4 questions | settled later (pieces 3 and 4) | see "Later changes" | [§9](#9-open-items) |


---

# Details

## 4. Files and how to read them

| File | What it is | Who reads it |
|---|---|---|
| `docs/B1_PIECE2_REVIEW.md` (this file) | current state: decisions, rules, exceptions register, open items | you and Claude; edited by hand |
| `docs/B1_PIECE2_RECORD.md` | the dated discussion behind the decisions (sections 2 to 5k of the file before the split, unchanged) | for the reasons and sources of a decision |
| `docs/B1_PIECE2_CASES.md` | the numbered cases with all numbers; regenerated by `scripts/tools/pdg_review_cases.py` | you; not edited by hand |
| `csv_output/b_mode_pdg_review.csv` | every mode worth a look (462 rows at the end of piece 2; 601 on 2026-11-27), to sort and filter | optional, for browsing |
| `csv_output/b_mode_pdg_table.csv` | the full result, one row per exclusive final state (5017 rows) | the code; read with `pdg_match.read_table` |
| `csv_output/b_mode_pdg_nodes.csv` | node report: every PDG final-state entry fed by B⁰/B⁺ lines (591 rows for 561 entries at the end of piece 2; 574 rows on 2026-11-27; lepton entries once for e, once for μ), with value, decay-file sum before and after c, closure pull and every feeding line with its decay-file lines (record, section 5e) | for looking up a total |
| `csv_output/b_mode_isospin_check.csv` | pairs of B⁰ and B⁺ lines related by isospin (154 rows), record, section 2b | optional |
| `Samples/dec/pdg_exceptions.json` | corrections to the automatic matching (79 entries at the end of piece 2; 166 since piece 4, 2026-11-26), each with its reason; register in section 8 | you and Claude |
| `Samples/dec/pdg_bf_B_2026.json` | the PDG values (2026 edition) | the code |
| `docs/REFERENCES.md` | register of the papers and notes behind the decisions (identifiers, version read, what was taken); no PDFs in the repository | you and Claude |

**The quickest way through the results** is the case file: 17 cases in full, ordered by how much
yield they touch, and 28 small ones in one table. Cases are renumbered at every regeneration, so
this file refers to them by PDG entry. The review CSV is the same information per mode, for when you
want to look something up.

### 4.1 Columns of the CSVs

| Column | Meaning |
|---|---|
| `mother_pdg`, `key`, `names` | the B (511, 521 and their antiparticles) and the final state, as PDG codes and as names |
| `dec_lines` | the decay-file line numbers of the final state, in its own block |
| `bf_mc` | rate of this final state in the decay file |
| `pdg_class` | `measured` (a PDG value exists; c derived, except for zero-BF lines, which have none), `limit` (only an upper limit), `none` (no PDG entry, or `unmeasured`, or vetoed), `inclusive` (X_u ℓν and similar) |
| `how` | where c comes from: `exact` = a PDG entry for exactly this final state; `product` = a PDG entry of the form B(B → X Y) × B(X → …); `node` = the line is the direct line of a multi-body PDG entry and takes what is left of it after the other lines; `isospin` = the corrected BF of the isospin partner in the other B block (exception); `half_limit` = c = limit/2 ± limit/2 (exception); `veto` = c = 0 (exception); empty = no c |
| `pdgids` | the PDG entries used. `S042.n` is a B⁰ entry, `S041.n` a B⁺ entry; the number is PDG's permanent identifier of the entry |
| `bf_pdg`, `bf_pdg_err` | the PDG value and error that were used (for `isospin` rows: the transferred value for this line) |
| `c`, `sigma_c` | c = BF_PDG / BF_MC and its uncertainty (absolute) |
| `pull` | (c − 1) / sigma_c: how many σ the decay file is away from PDG |
| `f_res_mc` | for a multi-body final state: the fraction of it that the decay file produces through resonances (1 − direct line / total) |
| `f_res_pdg` | the same fraction according to PDG: the sum of PDG's resonant sub-entries divided by the total. A lower bound, since PDG may not list all resonances. Much larger than `f_res_mc` means the decay file puts into a phase-space line what is really resonant |
| `c_prod` | c from the product entries of the line, whenever it has some (equal to c when the product is the source) |
| `extra_rel` | relative uncertainty added by an `extra_uncertainty` exception |
| `flags` | warnings, see below |
| `alt_pdgids` | with `node_ambiguous`: the other PDG entry this line could have taken its c from |
| `fed_nodes` | the measured PDG final-state entries this line feeds (with at least 10 % of its rate) |
| `node_info` | for each of them: "id: PDG value ± error, decay-file sum, after c (pull)" |
| `unclosed_nodes` | with `node_not_closed`: the entries the decay file still misses by more than 3σ after all c are applied |
| `twin_pdgids` | with `flavor_twin`: a PDG entry that matches this line if the K⁰/K\*⁰ flavor or the charge assignment is ignored; the entry suggests the decay file wrote the wrong flavor |
| `max_share` | review file only: the largest share of the exclusive yield that this mode has in any of the 72 sample tables (12 samples × comb D side, comb ℓ side, hadB × charged, neutral) |
| `max_share_table` | the table where that happens |
| `n_top95` | in how many of the 72 tables the mode is among those that cover 95 % of the exclusive hadronic yield |
| `why` | why the row is in the review: `top95` (large yield), `pull` (c more than 3σ from 1), `flag` (carries a warning) |

### 4.2 Flags

Current meaning:

| Flag | Meaning |
|---|---|
| `unmeasured` | the line feeds a measured PDG total but has no entry of its own (or is kept as a gap mode): c = 1, σ_c = 1 |
| `remainder_unstable` | the remainder that gave a direct line its c is less than 1σ from 0 (σ of the remainder > c) |
| `remainder_clamped` | that remainder was negative; c = 0 |
| `node_not_closed` | a PDG total fed by this line still differs from the decay-file sum after c by more than 3σ (`unclosed_nodes`) |
| `node_ambiguous` | the line could have taken its c from another total of the same size (`alt_pdgids`) |
| `order_dependent` | a total processed first because of a `direct_line` exception subtracted a line that got its c later |
| `limit_capped` | a line without c that the decay file puts above its own PDG limit; counted as limit/2 ± limit/2 in remainders and in the closure |
| `above_limit` | the decay file (or c × BF) is above a PDG limit of the line |
| `c_extreme` | c outside 1/3 … 3 (not set for vetoed lines) |
| `measurement_conflict` | the c rests on measurements in tension; σ_c widened (P1) |
| `isospin` | c from the isospin partner (exception) |
| `cp_transfer` | anti-B line whose BF differs from its B⁰/B⁺ conjugate: the conjugate's corrected BF is transferred (G6) |
| `block_asymmetric` | the B and anti-B blocks of the decay file differ for this mode |
| `flavor_twin` | see `twin_pdgids` |
| `resonance_mismatch` | PDG's resonant fraction exceeds the decay file's by more than 0.3 |
| `multi_ks` | PDG entry with several K_S: no c |
| `tau`, `zero_bf`, `exception_applied` | τ mode; zero-BF line of the decay file; an exception touched the line |


## 5. Decisions with their current values

Current values (2026-11-18, from `b_mode_pdg_table.csv`; for the points superseded by pieces 3 and 4
see "Later changes" at the top).

| # | Point | Status | Decision and current values |
|---|---|---|---|
| M1 | Sources of c | DONE (2026-11-17) | a resonance line is compared only with its own exact or product entry; without one it is `unmeasured`, c = 1 ± 1. A multi-body total gives a c only to its direct line (G3–G4). D\*\*ℓν in B⁰: D₁ 0.96 ± 0.07 (368), D′₁ 0.93 ± 0.21 (370) (values of 2026-11-17; since 4.6 `override`: D₁ 0.832, D′₁ 0.643, D₂\* 0.853), D₂\* 0.84 ± 0.09 (371) |
| M2 | Non-resonant D(\*)πℓν lines | DONE (2026-11-17); superseded 2026-11-26 by piece 4, 4.6/4.7 (masked, c = 0; D₀\*ℓν by `override`) | class `none`, `unmeasured`, c = 1 ± 1 (lines 374, 376, 398, 400; 4006, 4008, 4033, 4035); B⁰ → D₀\*⁻ℓν (369, 393) by isospin from B⁺ (4001): 0.35 ± 0.21, above its own limit (accepted) |
| M3 | Which c may become weights (piece 4) | AGREED in principle (2026-11-16) | exact, product and direct-line c; flagged cases gone through first. Final rule: piece 4 |
| M4 | Cache D-meson decays from PDG | AGREED (2026-11-17) | not now; a short check of the D chain BFs for Part B, a cached D table with Part C |
| E1–E5 | Misprint rewrites, D_sJ charge, D\*±D∓ as a sum | DONE (2026-11-16 and 2026-11-17) | register in section 8 |
| E6 | ψ(2S)K₁(1270)⁺ against the ψ(2S)K⁺π⁺π⁻ total | DONE (2026-11-17), follows from M1 | line 4108 `unmeasured`, c = 1 ± 1; line 4105 0.67 ± 0.36 |
| D1 | B⁰ → D⁻a₁⁺ | DONE (2026-11-17) | c from the D⁻π⁺π⁺π⁻ total S042.88: 1.06 ± 0.11 (697); side effect D⁻K⁺K̄\*⁰ (795) 0.35 ± 0.24 |
| D2 | B → D(\*)D_s0\*(2317) | DONE (2026-11-17) | product c with 20 % added: 0.14 ± 0.04 (790), 0.085 ± 0.038 (791), 0.10 ± 0.03 (4339), 0.05 ± 0.04 (4340) |
| D3 | B⁰ → D\*±D∓ | DONE (2026-11-16) | both lines (613, 614) from the sum S042.511: 1.01 ± 0.10; S042.155 excluded |
| I1 | B⁰ → ψ(3770)K⁰ by isospin | DONE (2026-11-17) | from B⁺ → ψ(3770)K⁺; since P1: 0.50 ± 0.35 (592–594) |
| G1 | D⁻a₁⁺ against the D⁻3π total | DONE (2026-11-17) | = D1 |
| G2 | Non-resonant D(\*)πℓν | DONE (2026-11-17) | = M2; the D(\*)πℓν totals stay open (S042.311 −3.5σ, S042.312 +5.2σ, S041.419 +3.9σ) |
| G3–G4 | Direct (non-resonant PHSP) lines of a PDG total | DONE (2026-11-17), record, section 5a | every direct line: c = remainder of the total, clamped at 0; σ_c adds 20 % of the subtracted part. D⁻π⁺π⁺ (4301) 0.29 ± 0.83; D̄⁰π⁺π⁻ (692) 0.28 ± 0.16; D̄\*⁰π⁺π⁻ (693) 0 ± 0.74; B⁺ → D̄₁⁰ρ⁺ (4319) 0.19 ± 0.19 (half_limit); D′₁π⁺ (737), D̄′₁⁰ρ⁺ (4321) `unmeasured` |
| G5 | ψ(3770) and the D D̄ K totals | DONE (2026-11-17), record, section 5d | P1 option P+; D⁺D⁻K⁺ (4216) 0.43 ± 0.48, D̄⁰D⁰K⁺ (4210) 0.89 ± 0.24, D⁻D⁺K⁰ (652) 0.87 ± 0.25, D̄⁰D⁰K⁰ (658) 0.54 ± 0.53; B⁰ → D⁰D̄⁰K⁺π⁻ kept (resonance lines unmeasured, total flagged); B → Dππℓν direct lines keep the remainder: 1.38 ± 1.59 (379, 403), 2.38 ± 1.35 (4011, 4038), until the gap-mode recommendation (since piece 4: 2.64 and 3.33) |
| G6 | Lines with the wrong flavor | DONE (2026-11-17), record, section 5f | S042.314 read as the sum of both charge combinations: 797, 798 0.13 ± 0.16; B⁺ line 4349 vetoed (c = 0), its B⁻ conjugate 5888 inherits it; B⁻ line 5892 takes the corrected BF of 4345 (0.49 ± 0.59): 0.19 ± 0.23 (`cp_transfer`) |
| G7 | J/ψ Kπ, J/ψ Kππ and J/ψ ωK totals | DONE (2026-11-17), record, section 5h | option (a): rules as agreed; B⁰ → J/ψK⁰π⁺π⁻ stays 2.8 times PDG (flagged), its direct line 453 at 0 ± 1.23 |
| P1 | B⁺ → ψ(3770)K⁺ and the D⁺D⁻K⁺ total | DONE (2026-11-17), option P+ (record, section 5d) | c from the per-channel products S041.361/362, total S041.360 excluded: 0.53 ± 0.37 (4162, `measurement_conflict`) |
| N1 | Lines with no PDG entry anywhere | DONE (2026-11-20), docs/B1_PIECE3_REVIEW.md, point 3.3 (section 4.7) | every hadronic line without a c: c = 1 ± 1; limit lines above their own limit: limit/2 ± limit/2 (`limit_auto`); model classes N₁/N₂ in piece 3 |
| N2 | PDG reference attached to flagged lines | DONE (2026-11-17), record, section 5e | columns `dec_lines`, `fed_nodes`, `node_info`; node report |
| R1 | First independent review | DONE (2026-11-17), record, section 5b | fixed R1.1, R1.2, R1.5, R1.6, R1.9; R1.7 corrected in the text of 2c; R1.3 superseded; R1.4, R1.8, R1.10 noted |
| R2 | Second independent review | DONE (2026-11-17), record, section 5g | 14 findings fixed, 2 refuted |
| R3 | Audit of this document | DONE (2026-11-18), record, section 5h | stale parts rewritten; wrong facts corrected in place |
| R4 | Audit of the case file | DONE (2026-11-18), record, section 5i | generator fixed: 17 cases in full, 40 small; numbers confirmed by an independent recomputation |
| P2 | PDG entries for the non-resonant part of a total (24 measured, so far unused) | DONE (2026-11-18), record, sections 5i, 5j | option (c), per line: the NR entry is the source of lines 816 (0.53 ± 0.10), 1068, 1070, 1078, 1159, 4517–4520 (≈ 1.0), 5022 (0.52), 4437 (0.73); the remainder stays for 4216 (0.43 ± 0.48), 4217, 4218 (0.96) and 510; S041.579 a product cross-check of 4318 only |
| P3 | PDG entries measured in a mass window, compared with the full final state | DONE (2026-11-18), record, sections 5i, 5j | option (a): `exclude_node` for the entries whose averaged measurements are all window-restricted (S042.461, S042.231, S041.307, S041.308, S041.474, S042.310, S042.376 and the p p̄ / ΛΛ̄ ones); line 1140 becomes class none, c = 1; false `node_not_closed` flags removed; ≤ 0.014 % of the yield |
| P4 | LHCb 2023 B⁺ → (K_S⁰Kπ)K entries (S041.797–799) giving c = 29.5 and 6.8 | DONE (2026-11-18), record, sections 5i, 5j | option (a): `exclude_node` S041.797, S041.798, S041.799 (charmonium inside the totals; normalization apparently 2.89 times the paper's own ratios, unconfirmed); line 4676 class none c = 1; line 4130 without these entries; ≤ 0.013 % of the yield |
| P5 | Belle/Belle II measurement of B⁰ → D\*⁻ηπ⁺ and B⁺ → D̄⁰ηπ⁺ (BELLE2-PUB-PH-2025-024, not in PDG) | DONE (2026-11-18), record, sections 5i, 5j | option (b): new exception action `external`; lines 733 c = 1.09 ± 0.13, 4269 c = 1.43 ± 0.15 (totals as published, 5 % extra for the vetoed D_s band); 732 and 4293 stay at 1 ± 1 (N1) |
| P6 | Narrow resonances (not folded by default) inside PDG totals | DONE (2026-11-18), record, sections 5i, 5k | option (a): `fold` per total (E22, 18 entries). D_s1(2536) in the D(\*)D̄(\*)K totals: 655 0.969 ± 0.081, 649 0.976 ± 0.087, 647 0.960 ± 0.120, 653/654 0.964 ± 0.082, 4205 0.948 ± 0.103, 4207 0.945 ± 0.135, 4212 0.964 ± 0.078, 4213 0.942 ± 0.118; Σ_c(2455) in S042.161 (closes, −0.5σ); ψ(2S) in S042.214: 472 0.662 ± 0.342; φ (χ_c0) and ω in charmless totals (share 0) |
| P7 | B⁰ lines 806 (D\*⁰π⁺π⁺π⁻π⁻) and 1002 (Λ̄ΛD⁰), and their B̄⁰ conjugates 2616, 2812, written with the wrong charm flavor; matched exact to S042.195, S042.457, whose texts lack the bar | DONE (2026-11-19), docs/B1_PIECE3_REVIEW.md, section 4.5 | veto both lines (conjugates inherit), rewrite S042.195 and S042.457 to the anti-charm form, report to Belle II (`docs/DECAY_FILE_ISSUES_FOR_BELLE2.md`); 0.27 % of B⁰ decays, max share 0.07 % |


## 6. Rules as implemented

Summary of the rules of `scripts/tools/pdg_match.py` (module docstring) as they stand after all
decisions; the reasons are in the record (sections named in brackets) and in section 5.

- *Unit of comparison:* the PDG entry (node), not the decay-file line. BF_MC of an entry is the sum
  over the exclusive B lines of BF_line × P(line → final state of the entry), following the decay
  file's own sub-decays.
- *Folding:* a daughter is replaced by its decays if it is broad (width ≥ 10 MeV, lifetime 0) and not
  named in the entry. Narrow states (D\*, D_s\*, D_s0\*, J/ψ, ψ(2S), η, ω, φ, Σ_c(2455), D_s1(2536),
  K_S⁰, ...) and η_c, η_c(2S), χ_c0 are not folded, except into the entries whose measurement
  includes them (`fold` exceptions, P6, record 5i and 5k).
- *Neutral kaons:* K⁰, K̄⁰, K_S⁰ and K_L⁰ are one symbol; an entry with one K_S⁰ (K_L⁰) is multiplied
  by 2; entries with two or more are flagged `multi_ks` and give no c.
- *Leptons:* PDG "ℓ" entries are compared with the e and with the μ final state, each with the full
  value.
- *Sources of c, in this order* (M1, G3/G4; record 2 and 5a):
  1. `exact`: a measured entry for exactly this final state, fed by no other line;
  2. `product`: B(B → X Y) × B(X → …) against BF_line × BF_sub of the decay file (independent product
     entries combined with inverse-variance weights);
  3. `node`: only for the direct (phase-space) line of a measured multi-body total: c = (total −
     other lines after their c) / BF, clamped at 0 (`remainder_clamped`); lines without a c are
     subtracted as 1 ± 1, lines above their own limit as limit/2 ± limit/2; σ_c adds 20 % of the
     subtracted part for interference.
  A line that reaches a total only through a resonance never takes a c from it (M1).
- *Measured non-resonant parts* (P2, record 5i): where the decay file has a line for every other
  measured component, the PDG non-resonant entry is the source of the direct line (`nonres_direct`,
  how `nonres`); the total becomes a closure check. Otherwise the direct line keeps the remainder.
- *Measurements outside PDG* (P5): `external` (how `external`), refused once PDG has an entry.
- *Entries not used* (`exclude_node`): window-restricted measurements (P3), entries in conflict or
  with doubtful content (E5, E6, E9, E14, P4); register in section 8.
- *Lines without a c:* `unmeasured` (feeds a measured total, no entry of its own) c = 1 ± 1;
  `limit` c = 1; `none` (no PDG entry) c = 1 without σ (N1 open; since piece 3, 3.3: c = 1 ± 1);
  `inclusive` (X_u ℓν, X_s) c = 1.
- *Anti-B rows* take the result of their B⁰/B⁺ conjugate; where the two blocks have different BFs,
  the corrected BF is transferred (`cp_transfer`, G6).
- *Checks, flags only:* closure of every measured total after c (`node_not_closed`),
  `resonance_mismatch`, `above_limit`, `flavor_twin`, `measurement_conflict`, `c_extreme`,
  `block_asymmetric` (flag list in section 4.2).

### 6.1 The rules as summarized at the end of piece 2 (2026-11-17, old plan B.13)

The same rules in the short form of the old plan, with the exceptions grouped by topic:

- **Sources of c.** (1) exact: a PDG entry for exactly the final state; (2) product: PDG product
  B(B → X Y) × B(X → …) against BF_line × BF_sub of the decay file; (3) node: a multi-body PDG total
  gives a c only to its **direct line** (the phase-space line meant as non-resonant): c = (total −
  all other lines) / BF, clamped at 0, σ_c includes 20 % of the subtracted part for interference
  (M1, G3/G4). A resonance line never takes a c from a total.
- **Lines without a c:** `unmeasured` (feeds a measured total but has no entry of its own) c = 1 ± 1;
  `limit` c = 1 (or limit/2 ± limit/2 in remainders if the decay file is above it); `none` (no PDG
  entry at all) c = 1 without σ (to settle with piece 3, point N1); `inclusive` (X_u ℓν) c = 1.
- **Exceptions** (actions rewrite, exclude_node, force_class, isospin, direct_line,
  extra_uncertainty, half_limit, veto): misprints of the listing; D\*±D∓ and D\*∓K⁰π± read as charge
  sums (D3, G6); non-resonant D(\*)πℓν kept at 1 ± 1 as gap modes (M2); B⁰ → D₀\*⁻ℓν and
  ψ(3770)K⁰ from their B⁺ partners by isospin (piece-2 state; since B1 piece 4, 4.6/4.7, the
  non-resonant D(\*)πℓν lines are masked, c = 0, and D₀\*ℓν is an `override` to HFLAV 2023; new actions
  `external`, `sub_decay`, `override`, `tau_ratio`); D⁻a₁⁺ from the D⁻3π total (D1); 20 % extra on the
  D_s0\* products (D2); ψ(3770)K⁺ from the per-channel products, widened for the LHCb tension (P1);
  D̄₁⁰ρ⁺ at limit/2 (G3); two wrong-flavor B± lines vetoed (G6).
- **anti-B rows** take the result of the B⁰/B⁺ conjugate; where the two blocks have different BFs,
  the corrected BF is transferred (`cp_transfer`).
- **Checks, flags only:** every measured total is checked after c (`node_not_closed`, 63 final
  states; the PDG value travels with each line in `node_info`); `resonance_mismatch`,
  `above_limit`, `flavor_twin`, `measurement_conflict`, `c_extreme`, `block_asymmetric`.


## 7. The code: `scripts/tools/pdg_match.py` (DONE, 2026-11-17)

Analysis code needs numpy, pandas and `decay_table` (piece 1) only.

| Function | What it does |
|---|---|
| `build_pdg_table` | writes `Samples/dec/pdg_bf_B_2026.json`: all 1273 BF entries of B⁰ (584) and B⁺ (689), every level. The only place that imports `pdg` |
| `load_pdg_table`, `load_exceptions` | read the cached table and `Samples/dec/pdg_exceptions.json` (75 entries on 2026-11-18; 166 since B1 piece 4, 2026-11-26; each with its reason) |
| `parse_description`, `make_nodes` | PDG text → entry kind (plain, product, sum, nonres, unkeyed) and daughters as evt.pdl codes |
| `DecayGraph` | sub-decay tables of the decay file; folds broad resonances |
| `build_mode_pdg_table` | one row per (B flavor, final state): class, how, c, σ_c, pull, flags, PDG ids, decay-file lines, the PDG totals the line feeds (`fed_nodes`, `node_info`); optional node table |
| `node_report` | one row per PDG final-state entry fed by the decay file: value, decay-file sum before and after c, pull, feeding lines (`b_mode_pdg_nodes.csv`) |
| `isospin_report` | B⁰/B⁺ pairs of b → cℓν and b → cc̄s lines (`b_mode_isospin_check.csv`) |
| `review_report` | modes to check by hand, and the yield by class per region |

Run `python3 scripts/tools/pdg_match.py`: writes `b_mode_pdg_table.csv` (5017 rows),
`b_mode_pdg_review.csv` (601), `b_mode_pdg_nodes.csv` (574), `b_mode_isospin_check.csv` (154) in
`csv_output` (sizes of 2026-11-27; 462 and 591 at the end of piece 2). Tests:
`scripts/tests/test_pdg_match.py` (38 tests on 2026-11-27, 32 at the end of piece 2; no `pdg`
package, no network).

The case file `docs/B1_PIECE2_CASES.md` is regenerated by `scripts/tools/pdg_review_cases.py`.


## 8. The exceptions file

`Samples/dec/pdg_exceptions.json` holds the corrections to the automatic matching: 166 entries since 2026-11-26 (79 at the end of piece 2, 28 until P2–P7 were implemented on 2026-11-18; pieces 3–4 added `external`, `sub_decay`, `override`, `tau_ratio` entries and removed E7 and E8, see `docs/B1_PIECE3_REVIEW.md` and `docs/B1_PIECE4_REVIEW.md`; the register below is the piece-2 state),
each with an `action` and a `reason` (with the PDG text where a PDG entry is concerned). It is read
every time the table is built; without an entry, the automatic rule applies. An entry names a PDG
entry (`pdgid`) or a decay-file final state (`mother`, `key`); a final state must be in the B⁰ or the
B⁺ block (the loader refuses anything else): the anti-B rows follow their conjugate. Actions:

| Action | Effect |
|---|---|
| `rewrite` | the text of the PDG entry is replaced by `description` before it is parsed. For misprints and incomplete texts in the PDG listing, and for entries that are sums of charge states |
| `exclude_node` | the entry is not used at all |
| `fold` / `no_fold` | for one final-state entry: add or remove resonances that are counted as part of it (`fold` used since P6; `no_fold` not used) |
| `force_class` | set the class of a final state by hand; applied before the totals are split, so the line takes no c from a total |
| `isospin` | a B⁰ (B⁺) line takes the corrected BF of its isospin partner in the other block (divided or multiplied by the lifetime ratio 1.076), which must have an exact or product c |
| `direct_line` | a line that reaches a PDG total through a resonance is treated as the direct line of that total (the decay file routes the whole final state through it) |
| `extra_uncertainty` | a relative uncertainty added in quadrature to σ_c; an optional `flag` is added to the line (`measurement_conflict` in P1) |
| `half_limit` | a line that the decay file puts above its own PDG upper limit takes c = limit/2 ± limit/2 (class limit) |
| `veto` | a line that should not exist (wrong flavor) takes c = 0 ± 0 (class none); its anti-B conjugate inherits it |
| `nonres_direct` | (P2) a measured PDG non-resonant entry is the source of the direct line of its total: c = value/BF, how `nonres`, flag `nonres_source`; the total only enters the closure check. The entry names `pdgid`, `mother`, `key`; it is refused if the entry's final state is not the line's |
| `external` | (P5) a measurement not in PDG: c = value/BF_MC, σ_c = error/BF_MC, how `external`, flag `external`, `pdgids` = `external:<source>`. Refused once PDG has an exact or product entry for the final state |

*On the particle names.* Both `description` and the quoted text in `reason` use **PDG's** spelling,
because `description` is parsed like any PDG text. The four spellings you noticed are PDG's own, in
one and the same entry: PDG writes `Dbar_2^*(2460)-` in the first half and `D^*_2()-` in the second.
PDG's bar marks the charm content (an anti-charm meson), which is redundant once the charge is
given, and PDG itself is not consistent about it. The parser accepts all of them and maps them to
one particle of `evt.pdl`, `D_2*-` (code −415). The name table (`PDG_NAMES` in `pdg_match.py`) was
checked entry by entry against `evt.pdl` in the review.

Register (current effect; "was" gives the value before the entry where it matters):

| # | Entries | dec lines | Action | Why | Effect now | Status |
|---|---|---|---|---|---|---|
| E1 | S042.124, B⁰ → D₂\*(2460)⁻π⁺, D₂\*⁻ → "D⁰π⁻" | 739 | rewrite to D̄⁰π⁻ | a D₂\*⁻ (c̄d) decays to D̄⁰π⁻; "D⁰π⁻" would change charm by two units. PDG writes D̄⁰π⁻ in the neighboring entries | D₂\*⁻π⁺ c = 1.39 ± 0.09 from its product entry | DONE (2026-11-16) |
| E2 | S042.385, B⁰ → D₀\*⁻π⁺, D₀\*⁻ → "D⁰π⁻" | 738 | rewrite to D̄⁰π⁻ | same misprint | D₀\*⁻π⁺ c = 0.27 ± 0.03 | DONE (2026-11-16) |
| E3 | S042.100, B⁰ → D_sJ(2457)⁺ D\*(2010), D_sJ⁺ → D_s⁺γ | 793 | rewrite: D\*(2010)⁻ | PDG gives no charge for the D\*; charge conservation fixes it | a cross-check (`c_prod`) for D\*⁻D_s1⁺; its c stays the exact one, 1.00 ± 0.24 | DONE (2026-11-16) |
| E4 | S042.511, B⁰ → D±D\*∓ (CP-averaged) = 6.14·10⁻⁴ | 613, 614 | rewrite as the sum D\*⁺D⁻ + D\*⁻D⁺ | D3 (Belle, arXiv:1203.6647) | both lines c = 1.01 ± 0.10 | DONE (2026-11-16) |
| E5 | S042.155, B⁰ → D\*(2010)⁺D⁻ = 6.12·10⁻⁴ | 614 | exclude | D3; S042.511 fixes both lines | avoids c = 2 for one charge state | DONE (2026-11-16); its own sources not checked |
| E6 | S041.858, B⁺ → ψ(2S)K₁(1270)⁺, K₁ → K⁺π⁺π⁻ = 3.3·10⁻⁵ | 4108 (direct line 4105) | exclude | the S-wave only of three K₁(1270) waves of the LHCb amplitude analysis (record, section E6) | line 4108 `unmeasured`, c = 1 ± 1 (was 0.23 from this entry, then 0.75 ± 0.09 as a common factor); line 4105 0.67 ± 0.36 | DONE (2026-11-17) |
| E7 | 8 entries: non-resonant D̄\*⁰π⁻ℓν, D̄⁰π⁻ℓν (B⁰), D\*⁻π⁺ℓν, D⁻π⁺ℓν (B⁺), e and μ | 374, 376, 398, 400; 4006, 4008, 4033, 4035 | force_class `none` | M2: not measured; a c from "total minus D\*\*" is not used | `unmeasured`, c = 1 ± 1 | DONE (2026-11-17); removed in piece 4 (4.6/4.7) |
| E8 | 2 entries: B⁰ → D₀\*⁻ℓ⁺ν, e and μ | 369, 393 | isospin from B⁺ → D̄₀\*⁰ℓ⁺ν (4001, 4028; S041.503) | M2: only a limit in B⁰ | c = 0.35 ± 0.21 (was 1); stays above the limit S042.418 (accepted) | DONE (2026-11-17); removed in piece 4 (4.6/4.7) |
| E9 | 2 entries: S042.93 (D⁻a₁⁺ = 0.60 ± 0.33 %) and S042.88 (D⁻π⁺π⁺π⁻ = 0.598 ± 0.061 %) | 697 | exclude S042.93; `direct_line` for S042.88 | D1 | c = 1.06 ± 0.11 (was 0.56 ± 0.30) | DONE (2026-11-17) |
| E10 | 4 entries: the D(\*)D_s0\* lines | 790, 791, 4339, 4340 | extra_uncertainty 20 % | D2: B(D_s0\* → D_sπ⁰) = 100 +0 −20 % | σ_c larger (values in section 5) | DONE (2026-11-17) |
| E11 | B⁰ → ψ(3770)K⁰ | 592–594 | isospin from B⁺ → ψ(3770)K⁺ (4162) | only product limits in B⁰, exceeded by the decay file | c = 0.50 ± 0.35 (was 1; 0.84 ± 0.21 before P1) | DONE (2026-11-17) |
| E12 | S041.215 (limit), B⁺ → D̄₁⁰ρ⁺ | 4319 | half_limit | the decay file is 2.7 times above the limit (G3, record, section 5a) | c = 0.19 ± 0.19 (was 1) | DONE (2026-11-17) |
| E13 | B⁺ → ψ(3770)K⁺ | 4162 | extra_uncertainty 65 %, flag `measurement_conflict` | P1: LHCb's fit fraction would give c ≈ 0.16 (record, section 5d) | σ_c 0.13 → 0.37 | DONE (2026-11-17) |
| E14 | S041.360, B⁺ → ψ(3770)K⁺ (total) | 4162 | exclude | P1: its average still carries Belle 2004's value, superseded in the per-channel entries (record, section 5d) | c from S041.361/362: 0.53 (was 0.89) | DONE (2026-11-17) |
| E15 | S042.314, B⁰ → D\*⁻K⁰π⁺ = 3.0·10⁻⁴ | 797, 798 | rewrite as the sum D\*⁻K⁰π⁺ + D\*⁺K⁰π⁻ | G6: BaBar 2005 measured both charge combinations together (K_S) | both lines c = 0.13 ± 0.16 (was 797 0.27 ± 0.32, 798 no c) | DONE (2026-11-17) |
| E16 | B⁺ → D̄\*⁰K⁺K\*⁰ | 4349 (conjugate 5888) | veto | G6: ΔS = 2; Belle 2002's value conjugated without flipping the K\*⁰ | c = 0 (was 1); 5888 inherits it | DONE (2026-11-17) |
| E17 | 11 `nonres_direct`: S042.360, S042.367, S042.282, S042.506, S042.446, S041.228, S041.59, S041.230, S041.231, S041.723, S041.704 | 816, 1068, 1070, 1078, 1159, 4517, 4518, 4519, 4520, 5022, 4437 | nonres_direct | P2 (record, section 5i) | 816 0.530 ± 0.096 (was 0.886 ± 0.135); the charmless lines ≈ 1.0; 5022 0.525 ± 0.098; 4437 0.728 ± 0.046 | DONE (2026-11-18) |
| E18 | S041.579, B⁺ → D̄₁⁰π⁺ × B(D̄₁⁰ → D̄⁰π⁺π⁻ NR) | 4318 | rewrite to the plain product text | P2: a product cross-check of line 4318 only | c_prod 0.985 → 0.946; S041.443 (same sub-decay, includes D₁ → D\*⁻π⁺) now marked duplicate, not averaged; c stays 0.783 ± 0.328 | DONE (2026-11-18) |
| E19 | 12 `exclude_node`: S042.461, S042.231, S041.307, S041.308, S041.474, S042.310, S042.376; S041.356, S041.539, S041.744, S042.32, S042.571 | 1140, 5026; flags on 871, 874–877, 1139, 1173, 1180, 1666, 1859, 1883, 4415–4420 | exclude_node | P3: every averaged measurement in a mass window (window in `reason`) | 1140 none, c = 1 (was 0); 5026 none (was exact 1 ± 0.48 from S041.539) | DONE (2026-11-18) |
| E20 | 3 `exclude_node`: S041.797, S041.798, S041.799 | 4676, 4130 | exclude_node | P4 (record, section 5i) | 4676 none, c = 1 (was 29.5); 4130 none, c = 1 (was 6.8) | DONE (2026-11-18) |
| E21 | 2 `external`: B⁰ → D\*⁻ηπ⁺, B⁺ → D̄⁰ηπ⁺ (BELLE2-PUB-PH-2025-024 v12) | 733, 4269 | external | P5 | 1.086 ± 0.131, 1.425 ± 0.146 (was 1) | DONE (2026-11-18) |
| E22 | 18 `fold`: D'_s1+ into S042.261, S042.263, S042.265, S042.266, S041.330, S041.331, S041.334, S041.335; Σ̄_c(2455)⁰,⁻⁻ into S042.161; ψ(2S) into S042.214; φ and χ_c0 into S041.160, S042.81; φ into S041.164, S042.85, S042.230; ω into S042.241, S041.63, S041.19 | 647, 649, 653–655, 4205, 4207, 4212, 4213, 472, 451, 1080, 1222, 4083, 4668 | fold | P6 (record, section 5i): the measurement includes the narrow state | values in section 5 and record, section 5k | DONE (2026-11-18) |
| E23 | S042.195, S042.457 (rewrite to the anti-charm form); B⁰ lines 806 (D\*⁰π⁺π⁺π⁻π⁻) and 1002 (Λ̄ΛD⁰) (veto) | 806, 1002 (conjugates 2616, 2812) | rewrite, veto | P7 (docs/B1_PIECE3_REVIEW.md, section 4.5): wrong charm flavor, copied from PDG texts without the bar | 806, 1002 c = 0 (were exact, 1.00 ± 0.18 and 1.00 ± 0.28); the conjugates follow | DONE (2026-11-19) |


## 9. Open items

### 9.1 Open items as of 2026-11-27

From piece 2, to be taken up later (copied from the state paragraph, old plan B.13 (section 9.2 below)
and record 5j, 5k):

- **N1** (section 5): the uncertainty of lines with no PDG entry at all; proposed c = 1 ± 1; with
  piece 3. Since 5j, 16 more lines (1859, 1903, 1977, 1978, 2011, 4627, 4669–4671, 4682–4685, 5090,
  5312, 5355; share 0) are in this class because the only totals they fed were excluded.
  *Settled:* piece 3, 3.3 (c = 1 ± 1, DONE 2026-11-20).
- **Semileptonic gap modes:** the Belle II recommendation will replace M2 (non-resonant D(\*)πℓν at
  c = 1 ± 1), the remainder values of the D(\*)ππℓν direct lines of G5 (1.38 ± 1.59 for 379, 403;
  2.38 ± 1.35 for 4011, 4038) and settle the D(\*)ηℓν lines (387, 388, 411, 412; 4022, 4023, 4049,
  4050; c = 1 now; the D(\*)ηπ paper argues they are not the gap: record, section 5i (P5), and the
  X_sγ-note paragraph of old plan B.13, now in `docs/B1_PIECE3_REVIEW.md`, section 4.2). *Settled:* piece 4, 4.7
  (see "Later changes" at the top).
- **Totals that stay above PDG by decision**, flagged and not forced: B⁰ → J/ψK⁰π⁺π⁻ (2.8×, G7),
  B⁰ → D⁰D̄⁰K⁺π⁻ (1.6×, G5), the D(\*)πℓν totals (S042.311 −3.5σ, S042.312 +5.2σ, S041.419 +3.9σ; M2).
- **Charmless totals that no longer close** since P2 (record 5j point 2, 5k), all at share 0:
  S042.80 (K⁰π⁺π⁻) +9.1σ, S041.282 (K⁺π⁻π⁺) +6.6σ, S041.284 (K⁺K⁻π⁺) −6.8σ, S041.24 (pΛ̄π⁺π⁻) +2.6σ,
  S042.81 (K⁰K⁺K⁻) +13.5σ after P6.
- **Shapes:** the decay file's phase-space lines do not describe the measured resonance content
  (amplitude analyses of D̄⁰π⁺π⁻, D⁻π⁺π⁺, D⁺D⁻K⁺, D\*D K, ψ(2S)K⁺π⁺π⁻, D(\*)ηπ); c corrects rates only.
- **Piece 4:** which c become weights (M3), correlations, the τ modes. *Settled:* piece 4 (AGREED
  2026-11-27), `docs/B1_PIECE4_REVIEW.md`.

### 9.2 "Still open from piece 2" as written in the old plan (B.13, 2026-11-17)

Still open from piece 2, to be taken up later (*update 2026-11-27:* the first two items are settled: the
gap modes by B1 piece 4, 4.7 (non-resonant D(\*)πℓν masked, D(\*)ηℓν and D(\*)ππℓν to the Belle II xwiki
table, the M2 entries removed); N1 by piece 3, 3.3 (c = 1 ± 1); `docs/B1_PIECE4_REVIEW.md`):

- Semileptonic gap modes (non-resonant D(\*)πℓν, D(\*)ππℓν, D(\*)ηℓν): the Belle II recommendation
  will replace M2 and the remainder values of the Dππℓν lines.
- N1: the uncertainty of lines with no PDG entry at all (proposed: the `unmeasured` convention,
  c = 1 ± 1); piece 3.
- Totals that stay above PDG by construction and are flagged, not forced: B⁰ → J/ψK⁰π⁺π⁻ (2.8×, G7),
  B⁰ → D⁰D̄⁰K⁺π⁻ (1.6×), the D(\*)πℓν totals (M2).
- Shapes: the decay file's phase-space lines do not describe the measured resonance content
  (amplitude analyses of D̄⁰π⁺π⁻, D⁻π⁺π⁺, D⁺D⁻K⁺, ψ(2S)K⁺π⁺π⁻); c corrects rates only.


## 10. History

### 10.1 The plan of 2026-11-13 (PROPOSED)

Written before coding, from the scouting of piece 1 (the "measured, ≥ 3 bodies" class of the first-look
composition is where line-by-line matching fails, 4–16 % of the yield; 147 distinct exclusive hadronic
modes cover 95 % of that yield; `docs/B1_PIECE1_REVIEW.md`). Kept as written; sections 5–8 say how
it was carried out.

**Piece 2 plan (PROPOSED, 2026-11-13; to discuss before coding).**

1. *PDG table, cached.* A script reads every B⁰ and B⁺ branching fraction from the `pdg` package
   (all levels, including those the API hides by default) and writes one JSON file with the PDG
   identifier, the text, value, errors, limit flag and the edition. Analysis code reads only this
   file. A parser of the PDG text gives each node its daughter set, or a product chain
   (B → X Y, X → …).
2. *Unit of comparison = PDG node.* For each measured node, BF_MC(node) is the sum over the
   decay-file lines that produce its final state, following the decay file's own sub-decays of the
   resonances the node folds in (e.g. J/ψ K⁺π⁻ includes the K\* lines). Nested nodes are resolved
   from the most exclusive one down; the non-resonant line gets the remainder. Product nodes compare
   with BF(B line) × BF(sub-decay) of the decay file. Then c = BF_PDG / BF_MC and σ from the PDG
   error, for every line that feeds the node.
3. *Classes of an exclusive line.* Measured: it feeds a measured node (final state or product).
   Estimated: no node, or only an upper limit (flagged).
4. *Hand-checked list.* Automatic matching for all lines; a hand-checked override file (one line of
   justification per entry) only for the ~150 modes that carry 95 % of the exclusive hadronic yield
   in some region, plus every node whose c is more than 3σ from 1. The resonance list of each node
   is part of that file.
5. *Fixed conventions.* K⁰ in the decay file vs K_S in PDG: factor 2 per kaon, multi-K_S modes
   flagged. PDG "ℓ" nodes apply to e and μ, fully correlated. Asymmetric errors: the mean. Modes
   whose two flavor blocks differ (J/ψ K\*⁰ etc.) are combined per physical mode first.
6. *Output.* A mode table per (B flavor, final state): class, BF_MC, c, σ, PDG identifiers, and a
   flag for the hand-checked entries. Tests: the node sums, the product nodes, and the known cases
   (J/ψ K⁺π⁻, D̄⁰π⁺π⁻, D_s0\*, D\*\*ℓν, J/ψ K₁).

Not in piece 2: whether c is applied as a weight or only sets a prior width, correlations between
modes, and the source of the semileptonic BFs (piece 4).

### 10.2 Piece 2 DONE (2026-11-17)

The old plan's entry for piece 2 read: "DONE (2026-11-17): all review points decided and implemented;
record in `docs/B1_PIECE2_REVIEW.md`, cases in `docs/B1_PIECE2_CASES.md`". Its summary (old plan
B.13) said: every rule and decision is in this review file (then: section 1 the decision table,
section 2 the rules as implemented, section 3 the exceptions register; now sections 5, 6 and 8); the
reasons, with decay-file line numbers and PDG sources, are in the dated record
`docs/B1_PIECE2_RECORD.md` (sections 2–5k; split from the review file on 2026-11-18); the numbered
cases are in `docs/B1_PIECE2_CASES.md` (regenerated by `scripts/tools/pdg_review_cases.py`). The
functions, rules and numbers of that summary are in sections 2, 6.1 and 7 of this file.

**State on 2026-11-27.** Every point of piece 2 is decided and implemented (2026-11-16 to 2026-11-18;
P2–P6 in record, sections 5i–5k; P7 on 2026-11-19 in piece 3).


## 11. Starting a new session

The prompt for the next session is in `docs/NEXT_SESSION.md` (kept outside this record so that it
can be replaced without editing the discussion).
