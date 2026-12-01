# Step B1, piece 4: priors and how the corrections enter the model (review)

*Naming (2026-12-01): Part B steps renumbered (old B0–B9 = new B1–B10; step B1 is the former B0, the decay-table step); the Part B design pieces are now "design topics"; the old plan was split into PLAN_A/B/C. Regions renamed 2026-12-01: SR, CC-comb (former comb CR), WC-tight (former WC with the SR cut), WC-comb (former WC); RS is now CC.*

**Main goal of piece 4:** decide how the corrections of pieces 2 and 3 (the per-line c, the classes N₁, N₂,
r_s, and the semileptonic parameters) enter the BBbar background model: as event weights or as prior
widths, with which correlations, and which extra parameters the model needs for the hadronic and the
semileptonic decays.

Status: **AGREED** (2026-11-27): all eight points 4.1–4.8 are decided. The rate corrections of 4.5–4.7 are
**DONE** in `scripts/tools/pdg_match.py` and `Samples/dec/pdg_exceptions.json` (166 entries; tests 38 + 15
pass). The event weights (ε, θ, D₁), r_SL and r_broad+gap, the composition nuisances and the toys of 4.1/4.2
are coded in the model-code points M1–M6 (`docs/B1_MODEL_CODE_REVIEW.md`; order and layout AGREED
2026-11-28; M1, line lookup and model classes, DONE 2026-11-30 in `scripts/tools/bbbar_model.py`, with the
class shares per region; M2, parameterized weights, DONE 2026-11-30: `bbbar_model.ModelWeights`, generator
constants in `Samples/dec/bbbar_model_norms.json`; M3–M6 OPEN).

Last updated: 2026-12-01 (restructured: summary and big-picture tables in front, one details section per
point; the facts of the old sections 2.2 and 2.3 moved to points 4.1 and 4.2; content otherwise as of
2026-11-27, plus the note of 2026-11-30 in 4.4). Before: 2026-11-27 (piece 4 complete: 4.8 decided).

**How to read this file.** Read the Summary (section 1) and the big-picture tables (section 2) first:
they say what the model now does and how much each decision moves the samples. Section 3 lists every
point with its decision and a link. The details follow: section 4 is the background (the Belle II notes
read for this piece and the Belle II semileptonic recipe); sections 5–12 hold one point each (context,
facts, options, decision, implementation, dated follow-ups); section 13 is the full decision table of
2026-11-27; section 14 maps the old section numbers. The big picture of Part B is in
`docs/PLAN_B_BBBAR_MODEL.md`; the design of the model in `docs/B_DESIGN_REVIEW.md`.

Same conventions as pieces 2 and 3 (`docs/B1_PIECE2_REVIEW.md`, `docs/B1_PIECE3_REVIEW.md`): every point
has the facts, the options, a recommendation and a decision; a decision is entered only after it was
discussed and agreed. Each point opens with a short *context* paragraph: what problem the point solves and
where it sits in the model (rule agreed 2026-11-25).

**Status labels** (as in all Part B files)

| Label | Meaning |
|---|---|
| **DONE** | implemented, tables rerun (tests pass) |
| **AGREED** | discussed and decided, not implemented yet |
| **STATED** | an input or fact provided by the analyst |
| **PROPOSED** | suggested, not yet discussed point by point |
| **OPEN** | still to be settled |

**Terms used in this file**

| Term | Meaning |
|---|---|
| comb | `bkg_combinatorial`: true D and true ℓ from *different* B mesons of the same BB̄ event. Two B decays per candidate: the "D side" (the B that made the D) and the "ℓ side" (the B that made the lepton) |
| hadB | `bkg_hadronicB_secondaryL`: true D and true ℓ from *one* hadronic B decay, the ℓ from a secondary charm decay (one B decay per candidate) |
| SR | signal region, `lgb_tight` (`docs/PLAN_A_SR_BDT_CUT.md`) |
| CC-comb | correct-charge combinatorial control region (former "CR", "comb CR"), where the model is tuned; today `lgb_comb` |
| WC-comb | the wrong-charge (same-sign: D and ℓ of the same charge) sample with the CC-comb cut (former "WC"); WC-tight is the wrong-charge sample with the SR cut `lgb_tight` (not used in this record) |
| yield, share | PID-weighted comb + hadB yield, e + μ, run1 + run2, from the mode tables `bbbar_modes_*.csv`; a comb candidate counts on both sides; "first order" = linear in (c − 1) |
| transfer | the ratio of two samples (CC-comb → SR, CC-comb → WC-comb) once a common normalization is free; what the tuning in CC-comb passes to the SR |
| c, σ_c | correction of one exclusive decay-file line, c = BF_PDG / BF_MC (piece 2), and its uncertainty |
| N₁ | scale factor of the unmeasured decays with a single charm quark (b → c + light quarks), exclusive and PYTHIA (piece 3) |
| N₂, r_s | scale factor of the unmeasured decays with a cc̄ pair (b → cc̄s(d)); r_s is the extra factor of its D_s class (weight N₂·r_s) (piece 3) |
| k | the factor by which PYTHIA would have to be scaled to give back the rate the exclusive lines lose when all c are applied (unitarity) |
| ε | isospin parameter of PYTHIA single-charm decays (point 4.3) |
| θ | composition nuisance of the D(\*)D̄(\*)K\* lines (point 4.4) |
| r_SL, r_broad+gap | semileptonic rate parameters: D, D\*, narrow D\*\* ℓν / broad D\*\* + gap ℓν (point 4.6) |
| D\*\*, narrow, broad | the four orbitally excited charm mesons; narrow D₁(2420), D₂\*(2460); broad D₀\*(2300), D₁′(2430) |
| gap | the part of the inclusive B → X_cℓν rate not covered by the measured D, D\*, D\*\* ℓν modes (point 4.7) |
| NP, eigen-NP, toys | nuisance parameter; one NP per eigenvector of a covariance; toys = random draws of all c from their uncertainties, propagated through the tuning |
| FF, HAMMER, MCAmbulance | form factors; the tool that reweights FFs per event; the tool that reweights the broad D\*\* lineshapes (point 4.8) |
| SLME, xwiki | the Belle II semileptonic/missing-energy working group; its page "Correction of BF(B to Xc l ν) in generic MC" |
| `bkg_model_only` | flag of the B → Dτν rows: their c is used in the BBbar model only, never for the signal (point 4.6) |
| 4.x / 3.x | a bare number 4.x is a point of this piece; 3.x is a point of piece 3 (`docs/B1_PIECE3_REVIEW.md`); M1, M2 in the piece-2 sense are points of `docs/B1_PIECE2_REVIEW.md` |
| "piece N" / "design topic N" | piece N of step B1 (pieces 1–5) / topic N of the Part B design (`docs/B_DESIGN_REVIEW.md`; topic 7 is the validation) |
| step B2 … B10 | Part B steps (`docs/PLAN_B_BBBAR_MODEL.md`, section 5): B4 Fisher run, B5 tuning code, B10 hand-over to the SR |

Line numbers refer to `Samples/dec/DECAY_BELLE2_rel08.DEC`. Semileptonic rates are per light lepton, in % of
the decays of that B flavor.

## 1. Summary

What piece 4 decided (2026-11-24 to 2026-11-27; the parameters enter `docs/PLAN_B_BBBAR_MODEL.md`,
section 4 "The model in one page"):

- **How corrections enter (4.1).** Every c is a nominal event weight in all samples (CC-comb, WC-comb, SR). The σ_c
  are not free parameters: toys of all c go through the linearized tuning into the SR prediction and enter
  the SR prior as a few eigen-NPs (shared with the SR templates at B10). **No unitarity rescaling:** N₁ is
  free and compared with k = 1.10 (B⁰) / 1.13 (B⁺) (exclusive-line loss 4.75 / 5.59 % of B decays).
  N₂ = 0.93 ± 0.13 and r_s = 1.00 ± 0.25 (ρ = −0.6) start at their prior centers.
- **Correlations (4.2).** Each c is a sum of named sources (construction correlations plus documented
  common components), drawn together in the toys. Transfers move by about 0.4 % (CC-comb → SR) and 0.8–1.0 %
  (CC-comb → WC-comb). Two checks: the three-body D_s Dπ externals were 8 % too low and are corrected (DONE
  2026-11-25); the BaBar 2011 normalization to PDG 2008 D branching fractions is recorded, not corrected.
- **PYTHIA isospin (4.3).** One common ε = 0.2 ± 0.2: w_same = 1 − ε, w_other = 1 + εR, R = 6.0 (B⁰) /
  7.5 (B⁺), rate kept.
- **D(\*)D̄(\*)K\* composition (4.4).** One rate-conserving nuisance θ = −0.35 ± 0.35 on the share of the
  lines with a direct D±. S042.609, Λ_cΛ̄_cK and D_sD_sK are closure checks in the validation (design topic
  7), not constraints.
- **D₁(2420) decay table (4.5).** Event weight D\*π × 1.073, Dππ × 0.891 on `D_genMotherPDG`/`D_genGMPDG`;
  the product c of the D₁ lines recomputed with it (DONE 2026-11-26).
- **Semileptonic parameters (4.6).** **r_SL** (D, D\*, narrow D\*\* ℓν; 1.00 ± 0.05) and **r_broad+gap**;
  D(\*)ℓν and D\*\*ℓν to HFLAV 2023 (B⁺ = 1.076 × B⁰); τ lines = SM R × the light-lepton c; **the B → Dτν
  correction is for the background model only, never in the SR signal template or the signal fit**
  (`bkg_model_only`); D\*\*τν with LHCb-scaled or theory R (DONE 2026-11-26).
- **Gap modes (4.7).** Rates from the Belle II xwiki table (HFLAV 2023), non-resonant D(\*)πℓν masked,
  r_broad+gap prior 1.0 ± 0.86 lognormal, composition nuisances D/D\*, non-resonant D(\*)π, η/ππ, a
  gap-model shape nuisance from a proxy reweighting; no τ gap (rates DONE 2026-11-26).
- **Form factors (4.8).** No FF or lineshape weights for comb now (estimated 0.1–0.6 % on the transfers);
  one global HAMMER + MCAmbulance weight set for every semileptonic B decay of the event later (B10),
  once the truth of both B is stored.
- **Semileptonic sums** per light lepton after piece 4: B⁰ 10.26 %, B⁺ 11.04 % (xwiki 10.27, 11.05).

What passes on:

- **To the code (B5 tuning, and a module for the model weights; coding points M1–M6 in
  `docs/B1_MODEL_CODE_REVIEW.md`):** the ε, θ and D₁ event weights; r_SL and r_broad+gap as parameters with
  their priors; the 4.7 composition nuisances and the gap-shape proxy; the toy machinery of 4.1/4.2; the
  `bkg_model_only` rule.
- **To B4 (Fisher run):** r_SL, r_broad+gap, ε (prior or free); the comb FF size check (4.8).
- **To design topic 7 (validation):** the closure checks of 4.4; the D(\*)πℓν node tension of 4.7.
- **To B10 (SR hand-over):** whether the comb part of B⁰ → D⁻τν follows the fitted R(D⁺); sharing of NPs
  with the SR templates; the SR to-do list of 4.8 (HAMMER, MCAmbulance, workspace modifiers); carrying the
  global weights (PDG c, D₁ table and the other confident corrections) into the SR templates.
- **Outside the analysis:** the SLME question on non-resonant D(\*)πℓν
  (`docs/SLME_NONRESONANT_DPILNU_NOTE.md`, raised by the user) and the request for unskimmed MC16rd gap
  samples; the MCAmbulance width question.
- **Next reprocessing** (`docs/NEXT_REPROCESSING.md`): signed ancestor-B PDG, daughter count, 10 slots; the
  true B-daughter four-vectors and MCAmbulance inputs for both B; `mcDaughter(0, M)`.
- **Part C / H3:** the inclusive D-decay composition (raised 2026-11-23; `docs/PLAN_C_KL_CHECK.md`).

## 2. Big-picture tables

### 2.1 What piece 4 puts into the model

| Parameter or weight | Acts on | Value / prior | Point | Status |
|---|---|---|---|---|
| c (per line) | every exclusive line with a c (piece 2, piece 3) | nominal event weight in CC-comb, WC-comb, SR; σ_c only through toys → SR eigen-NPs | 4.1, 4.2 | AGREED; rates DONE; toys M4/M5 OPEN |
| N₁ | unmeasured b → c + light quarks | free, start 1; compare with k = 1.10 / 1.13 | 4.1 | AGREED |
| N₂, r_s | unmeasured b → cc̄s(d); D_s class | start at prior centers 0.93 ± 0.13, 1.00 ± 0.25, ρ = −0.6 | 4.1 | AGREED |
| ε | PYTHIA hadronic single-charm decays (D or D\* among the B daughters) | 0.2 ± 0.2, common to B⁰ and B⁺ | 4.3 | AGREED |
| θ | direct-D± share of the D(\*)D̄(\*)K\* family | −0.35 ± 0.35, rate-conserving | 4.4 | AGREED |
| w_D₁ | every D₁(2420) decay | D\*π × 1.073 ± 0.046, Dππ × 0.891 ± 0.076 (one nuisance) | 4.5 | line c DONE; event weight AGREED |
| r_SL | D, D\*, narrow D\*\* ℓν; τ lines follow their partner | 1.00 ± 0.05 (B4 Fisher: prior or free) | 4.6 | AGREED |
| r_broad+gap | broad D\*\* ℓν and the gap modes | 1.0 ± 0.86, lognormal | 4.6, 4.7 | AGREED |
| gap nuisances | D/D\* (± 50 %), non-resonant D(\*)π (0 ↔ measured remainder), η/ππ (± 50 %); rate-conserving | – | 4.7 | AGREED |
| gap shape | gap-model shape nuisance from a proxy reweighting | – | 4.7 (d) | AGREED; M3 OPEN |
| FF, lineshape | not a BBbar parameter: one global HAMMER + MCAmbulance set at B10 | – | 4.8 | AGREED |

Coded values (generator constants such as R and the exact D₁ weights): `docs/B1_MODEL_CODE_REVIEW.md`, M2.

### 2.2 Semileptonic rates per class

B → X_cℓν per light lepton, % of the decays of that B flavor. "Before" = PDG 2026 c at the start of piece 4
(2026-11-22); "after" = the values implemented on 2026-11-26 (4.5–4.7). Details in sections
[4](#4-background-belle-ii-notes-read-for-piece-4), [10](#10-point-46-semileptonic-parameters-tau-modes-and-targets)
and [11](#11-point-47-semileptonic-gap-modes).

| Class | B⁰ decay file rel08 | B⁰ before | B⁰ after | B⁺ after | Parameter | Source after piece 4 |
|---|---|---|---|---|---|---|
| D ℓν | 2.14 | 2.12 | 2.11 | 2.270 | r_SL | HFLAV 2023; B⁺ = 1.076 × B⁰ |
| D\* ℓν | 5.11 | 4.90 | 4.90 | 5.272 | r_SL | HFLAV 2023; B⁺ = 1.076 × B⁰ |
| D₁ ℓν | 0.704 | 0.675 | 0.585 | 0.630 | r_SL | HFLAV 2023 isospin average |
| D₂\* ℓν | 0.347 | 0.292 | 0.296 | 0.318 | r_SL | HFLAV 2023 isospin average |
| D₁′ ℓν | 0.401 | 0.374 | 0.258 | 0.278 | r_broad+gap | HFLAV 2023 isospin average |
| D₀\* ℓν | 0.362 | 0.125 | 0.08 ± 0.10 | 0.08 ± 0.10 | r_broad+gap | xwiki (4.7) |
| non-resonant D(\*)π ℓν | 0.276 | 0.276 (1 ± 1) | 0 (masked) | 0 (masked) | gap nuisance | xwiki |
| Dππ ℓν | 0.049 | 0.057 | 0.07 | 0.07 | r_broad+gap | xwiki totals; PDG-measured π⁺π⁻ lines kept |
| D\*ππ ℓν | 0.245 | 0.191 | 0.20 | 0.22 | r_broad+gap | same |
| Dη + D\*η ℓν | 0.434 | 0.434 | 0.88 + 0.88 | 0.92 + 0.92 | r_broad+gap | xwiki (100 % uncertainty) |
| D_s(\*)K ℓν | – | – | PDG c | PDG c | – | outside the gap |
| **sum** | **10.07** | **9.44** | **10.26** | **11.04** | | xwiki 10.27 / 11.05 |

The decay-file and "before" columns are those of the Belle II recipe table (section 4). The per-line table of
4.7 (section 11) lists as "current BF" of the B⁰ gap lines 0.083 (Dππ, lines 379–381), 0.191 (D\*ππ, lines
383–385) and 0.217 each (Dη, D\*η); the two tables were not reconciled in the record.

PDG 2026 inclusive B → X_c eν: 10.08 ± 0.37 % (B⁰), 10.79 ± 0.37 % (B⁺); HFLAV 2023 10.63 ± 0.15 %.

τ lines (c after piece 4; τ lines are tied to their light-lepton partner):

| Line (B⁰ / B⁺) | Mode | c before (PDG) | c after | Prior |
|---|---|---|---|---|
| 418 / 4056 | B → Dτν (`bkg_model_only`) | 1.126 / 1.115 | 0.976 / 0.973 | SM R(D) = 0.296, 15 % |
| 417 / 4055 | B → D\*τν | 1.139 / 1.325 | 0.944 / 0.946 | SM R(D\*) = 0.254, 15 % |
| 420–423 / 4058–4061 | D\*\*τν | 1 (no c) | total 0.66 % → 0.135 % (B⁰), 0.144 % (B⁺) after 4.6; D₀\*τν lowered again in 4.7 | 30 % narrow, 50 % broad |

### 2.3 Where the semileptonic decays sit in our samples

Share of the comb + hadB yield (comb counted on both sides, c of 2026-11-26 before the 4.6/4.7
corrections; [section 10](#10-point-46-semileptonic-parameters-tau-modes-and-targets)):

| Share of the comb + hadB yield | CC-comb | SR | WC-comb |
|---|---|---|---|
| all semileptonic | 44.6 % | 42.6 % | 82.4 % |
| of which on the comb ℓ side | 38.3 % | 33.6 % | 75.9 % |
| B⁰ D ℓν / D\* ℓν | 6.5 / 14.8 % | 6.7 / 13.3 % | 11.0 / 32.8 % |
| B⁺ D ℓν / D\* ℓν | 1.7 / 5.6 % | 1.6 / 5.9 % | 2.8 / 9.5 % |
| narrow D\*\* (D₁, D₂\*), B⁰ + B⁺ | 4.4 % | 3.3 % | 8.5 % |
| broad D\*\* (D₀\*, D₁′), B⁰ + B⁺ | 1.8 % | 1.3 % | 3.5 % |
| gap lines (D(\*)π, D(\*)ππ, D(\*)η, D_sK), B⁰ + B⁺ | 4.4 % | 3.2 % | 8.0 % |
| D τν + D\* τν (about half on the D side) | 4.4 % | 5.9 % | 4.9 % |
| D\*\*τν: decay file / corrected with R(D\*\*) | 1.45 / 0.27 % | 1.63 / 0.30 % | 2.0 / 0.36 % |

The WC-comb sample is the most semileptonic one (its ℓ side is 70 % semileptonic, mostly B⁰ D\*ℓν; facts of
4.2). It is also what constrains ε (4.3).

### 2.4 How much each decision moves the samples

Comb + hadB yield, first order. A yield change is absorbed by the free normalizations of the tuning; what
reaches the SR is mostly the transfer.

| Item | Yield (comb + hadB) CC-comb / SR / WC-comb | Transfer (comb + hadB) CC-comb → SR / CC-comb → WC-comb | Point |
|---|---|---|---|
| all c of pieces 2–3 applied (2026-11-24) | −10.3 / −9.6 / −11.5 % | +0.7 / −1.2 % | 4.1 |
| uncertainty from all σ_c, independent | ± 1.3 / 1.3 / 1.7 % | ± 0.4 / 0.8 % | 4.1 |
| same, with the correlations of the 4.2 source model | up to about ± 1.9 % | ± 0.38–0.40 / 0.81–0.98 % | 4.2 |
| N₂ prior alone (± 13 % on about a third of the yield) | about ± 4–5 % | – | 4.1 |
| three-body D_s Dπ externals × 1.081 (DONE) | +0.049 / +0.047 / +0.056 % | – | 4.2 |
| ε = 0.2 (both flavors) | −4.2 / −2.7 / +1.9 % | after N₁ refit in CC-comb: SR +0.29 %, WC-comb +5.9 % | 4.3 |
| θ: 30 % of the direct-D± lines' rate moved | – | −0.12 / +0.72 % | 4.4 |
| D₁(2420) event weight | about −0.07 % in every region | – | 4.5 |
| semileptonic and τ corrections of 4.6 (DONE) | −2.70 / −2.91 / −4.06 % | −0.21 / −1.36 % | 4.6 |
| gap rates of 4.7 (DONE) | +4.6 / +3.3 / +7.5 % | −1.3 / +2.9 % | 4.7 |
| comb FF weights (not applied; estimate) | 0.1–0.3 / 0.1–0.3 / 0.2–0.6 % | 0.1–0.3 / 0.2–0.6 % (up to ≈ 1 %) | 4.8 |

## 3. Points dealt with in piece 4

Order agreed on 2026-11-22: 4.1 first (every later point is written in its terms), then 4.2, the hadronic
points 4.3–4.5, then the semileptonic points 4.6–4.8 (they wait for the recommendation and are the larger
yield: 45–77 % of the comb ℓ side is semileptonic).

| # | Point | Status | Decision (one line) | Details |
|---|---|---|---|---|
| 4.1 | How the corrections enter: event weights, prior widths, or both; unitarity; starting values of N₂, r_s | AGREED (2026-11-24) | (a1) c as nominal event weights; (b3) σ_c by toys into SR eigen-NPs; (c1) no unitarity rescaling, N₁ free; (D) start at the prior centers | [section 5](#5-point-41-how-the-corrections-enter) |
| 4.2 | Correlations between the corrections | AGREED (2026-11-25); check 1 DONE (2026-11-25) | (b): each c a sum of named sources drawn in the toys; three-body D_s Dπ externals corrected × 1.081 | [section 6](#6-point-42-correlations-between-the-corrections) |
| 4.3 | Isospin parameter for PYTHIA single-charm decays (piece 3, point 3.5) | AGREED (2026-11-25) | (a): one common ε = 0.2 ± 0.2, rate kept | [section 7](#7-point-43-isospin-parameter-for-pythia-single-charm-decays) |
| 4.4 | Composition of the D(\*)D̄(\*)K\* lines (piece 3, point 3.4) and the S042.609 closure check | AGREED (2026-11-25) | (b): one nuisance θ = −0.35 ± 0.35 on the direct-D± share; (i) closure checks only | [section 8](#8-point-44-composition-of-the-ddk-star-lines-and-the-s042609-closure-check) |
| 4.5 | The D₁(2420) decay table (piece 3, point 3.7) | AGREED (2026-11-25); line c DONE (2026-11-26) | (a): event weight D\*π × 1.073, Dππ × 0.891; product c recomputed | [section 9](#9-point-45-the-d12420-decay-table) |
| 4.6 | r_SL split; τ modes; D\*\* targets; normalization modes | AGREED (2026-11-26); (b)–(d) DONE (2026-11-26) | (a2) r_SL + r_broad+gap; (b1 + b4) SM R for τ, `bkg_model_only` for Dτν; (c2) HFLAV D\*\*; (d2) isospin D(\*)ℓν | [section 10](#10-point-46-semileptonic-parameters-tau-modes-and-targets) |
| 4.7 | Semileptonic gap modes (Belle II recommendation) | AGREED (2026-11-26); (a) DONE (2026-11-26) | xwiki rates, non-resonant D(\*)π masked; r_broad+gap 1.0 ± 0.86; composition nuisances; no τ gap | [section 11](#11-point-47-semileptonic-gap-modes) |
| 4.8 | Form-factor reweighting (HAMMER): in this model or a global correction | AGREED (2026-11-27) | (a), sharpened: no comb FF weights now; one global HAMMER + MCAmbulance set for both B at B10 | [section 12](#12-point-48-form-factor-reweighting-hammer) |

Open findings recorded on the way (not decisions of their own):

| Finding | Status | Where |
|---|---|---|
| BaBar 2011 D(\*)D̄(\*)K normalized to PDG 2008 D branching fractions (−1 to −5 % per mode) | recorded, no change (inside the ≈ 6 % common BaBar component) | [section 6](#6-point-42-correlations-between-the-corrections), check 2 |
| S042.266 averages BaBar 2011 with its own subset BaBar 2006; LHCb vs BaBar D(\*)D̄(\*)K ratios 2.3σ apart; LHCb R\* 1.31 vs 1.32 | flagged | [section 6](#6-point-42-correlations-between-the-corrections) |
| r_s anti-correlated with the LHCb externals (σ(r_s) about 0.07, ρ about −0.3) | carried by the toys | [section 6](#6-point-42-correlations-between-the-corrections) |
| Unmeasured B⁰ ψ(3770)K\*, ψ(3770)Kπ lines probably high (S042.609) | noted; lines in N₂ | [section 8](#8-point-44-composition-of-the-ddk-star-lines-and-the-s042609-closure-check) |
| Measured Dπℓν totals pull −9.4σ / −9.9σ (PDG errors only) once non-resonant D(\*)πℓν is masked | known tension of the recommendation; raised with SLME | [section 11](#11-point-47-semileptonic-gap-modes) |
| MCAmbulance uses release-09 masses and widths: D₁′ℓν weights 0.960 (e, μ) / 0.981 (τ) of the right ones | renormalize, or set rel08 `m_nom`/`g_nom`; optional question to the developer | [section 12](#12-point-48-form-factor-reweighting-hammer) |
| `B0_mcDaughter_0_M` is not the D\*\* mass (it is `daughterMCInvariantMass(0)`) | `mcDaughter(0, M)` at the next reprocessing | [section 12](#12-point-48-form-factor-reweighting-hammer) |

---

# Details

## 4. Background: Belle II notes read for piece 4

*Read 2026-11-22 and 2026-11-23 (old section 2.1). These notes are the source of most facts below; the recipe table is the starting point of points 4.6 and 4.7.*

### The notes

All are Belle II internal documents (copies kept privately, not in this repository; `docs/REFERENCES.md`
gets a row when a decision rests on one). Each was read in full by a reader and checked page by page
by an independent checker; the checked extractions were kept in the session scratchpad.

| Note | MC | Useful for |
|---|---|---|
| BELLE2-NOTE-PH-2026-035 v8 (1 Nov 2026), B → D(\*)ηℓν, hadronic FEI | MC16rd, release 08 (its decay-file columns equal ours) | 4.1 (nominal weights + SysVar eigen-NPs, PYTHIA at 1 ± 100 %), 4.2 (PDG D\* correlation matrix), 4.6–4.8 (Table 4.4: current SLME D\*\* and gap values; dedicated MC16rd gap samples; HAMMER BLPRXP/BLR), D-decay c (Table 4.3), release-08 global tags |
| BELLE2-NOTE-PH-2025-031 v4.2 (8 Dec 2025), R(D\*) and P_τ, hadronic FEI (parts 1, 2, 4) | MC15rd, release 06 | 4.1 (SysVar: 500 weight variations, PCA, normsys + histosys with ρ = 1 for BFs; 20 + 24 NPs for single/double-charm BFs; BBbar reweighting dropped after WG review Q20 in favour of CR normalizations), 4.6 (τ via theory R(D\*\*), τ gap 0.32 %), 4.7 (Sec. 3.2.3, Tables 5–7; gap prior 50 % vs 100 %, Q84) |
| BELLE2-NOTE-PH-2025-051 v0.4, B → X_sγ, hadronic FEI (file 2) | MC15rd, release 06 | 4.1 (per-mode ±1σ templates; "unmatched" class rescaled to conserve the BB̄ count (≈ 1.2), free normalization plus one shape NP; matched/unmatched normalizations correlated about −0.8); its "79 NPs" does not match its tables (22 + 19 non-zero modes) |
| BELLE2-NOTE-PH-2023-037 v5.04 (9 Aug 2023), inclusive R(X_τ/ℓ), R(X_e/μ) | MC14ri_a | 4.7 (gap via broad D\*\*: efficiency +40–80 % for D(\*)ππℓν vs phase space; M_X peak 2.15 vs 2.6 GeV; data pull the gap down), the 2022 version of the semileptonic recipe (Table 6.2, its decay-file column equals our release 08), secondary and fake leptons (wrong-charge sideband; MC low by 7–31 %, p_ℓ dependent), inclusive D-decay composition (D⁺ → K⁻X 30.5 % vs PDG 25.7 ± 1.4; D⁰ → K⁰X 39.9 vs 47 ± 4; for Part C and the cascade-lepton hypothesis H3, not piece 4) |

### The Belle II semileptonic recipe

The semileptonic recipe the notes follow is one page, "Correction of BF(B → Xcℓν) in generic MC"
(F. Bernlochner; Confluence 2022 in the R(X) note, xwiki in the R(D\*) note). Its versions, B⁰:

| Component | decay file rel08 | 2022 (R(X) note) | HFLAV 2023 based (R(D\*) note) | 2025/26 SLME (D(\*)ηℓν note) | ours now (PDG 2026 c) |
|---|---|---|---|---|---|
| D ℓν | 2.14 | 2.24 ± 0.07 | 2.11 ± 0.05 | (PDG 2025 2.10) | 2.12 |
| D\* ℓν | 5.11 | 5.11 ± 0.11 | 4.90 ± 0.11 | (4.87) | 4.90 |
| D₀\* ℓν | 0.362 | 0.39 ± 0.07 | 0.12 (error printed 0.26, a typo for ≈ 0.03) | 0.08 ± 0.04 | 0.125 |
| D₁′ ℓν | 0.401 | 0.39 ± 0.08 | 0.26 ± 0.04 | 0.26 ± 0.04 | 0.374 |
| D₁ ℓν | 0.704 | 0.62 ± 0.10 | 0.59 ± 0.10 | 0.59 ± 0.10 | 0.675 |
| D₂\* ℓν | 0.347 | 0.27 ± 0.03 | 0.299 ± 0.027 | 0.299 ± 0.027 | 0.292 |
| D(\*)πℓν non-resonant | 0.276 | not listed | not listed | 0 | 0.276 (1 ± 1) |
| Dππℓν | 0.049 | 0.06 ± 0.09 | 0.07 ± 0.08 | 0.07 ± 0.08 | 0.057 |
| D\*ππℓν | 0.245 | 0.20 ± 0.10 | 0.20 ± 0.10 | 0.20 ± 0.10 | 0.191 |
| Dη + D\*ηℓν | 0.434 | 0.82 (100 %) | 1.72 (22 %) | 1.76 (100 %) | 0.434 |
| sum | 10.07 | 10.10 | 10.27 | 10.27 | 9.44 |

- The 2025/26 values close the sum at 10.27 % (B⁰; 10.99 % B⁺), an inclusive value derived from HFLAV;
  Dη and D\*η take (10.27 − 8.23 − 0.07 − 0.20)/2 = 0.885 each. *(Note 2026-11-26: 0.885 is the arithmetic of the
  printed sum 8.23 and equals the 2026 SLME/MC16rd value 8.8·10⁻³; the R(D\*) note's own value, 0.86, follows
  from the true sum of its Table 6 rows, 8.279.)* HFLAV 2023 (arXiv:2411.18639) itself
  quotes B(B → Xcℓν) = 10.63 ± 0.15 % (eq. 106) and has no D(\*)ππℓν or D(\*)ηℓν average.
- *Update 2026-11-26:* the "ours now" column predates 4.5 (B⁰ D₁ now 0.666, Dππ 0.071; sum 9.45 %, B⁺
  10.28 %); the D₁′ comparison below compares a B⁰ product with a B⁻ one (HFLAV in B⁰ units is
  0.172 ± 0.027 %, so the difference is 0.077 %, +1.3σ). Details in 4.6 ([section 10](#10-point-46-semileptonic-parameters-tau-modes-and-targets)). *Update 2026-11-27:* after 4.6 and
  4.7 the values are the HFLAV 2023 / xwiki ones (non-resonant D(\*)πℓν masked); the sums are 10.26 % (B⁰) and
  11.04 % (B⁺), so the "abnormal" sum below is resolved (4.7, [section 11](#11-point-47-semileptonic-gap-modes)).
- **Abnormal:** with the current PDG-2026 c our B⁰ sum is 9.44 % (B⁺ 10.28 %), against PDG 2026
  B⁰ → X_c eν 10.08 ± 0.37 % (S042.375; B⁺ 10.79 ± 0.37, S041.473): the D\*\* lines are lowered to PDG
  while the gap lines keep their decay-file values. For 4.6/4.7.
- D\*\* targets differ from our PDG-product c (HFLAV isospin average vs PDG per flavor), largest for
  B⁰ D₁′ (PDG product 0.249 ± 0.055 % against HFLAV 0.185 ± 0.029 %). For 4.6.
- τ: decay-file D\*\*τν 0.66 % (lines 420–423) against 0.10–0.14 % in every recipe; no τ gap lines in
  the decay file (recipes: 0.12–0.32 %). τ → eνν, μνν in the decay file (block from line 8046):
  0.178175, 0.173937 = PDG; no correction needed. For 4.6.
- Normalization modes: B⁺ D̄\*⁰ℓν is 5.53 ± 0.22 % in PDG 2026 and HFLAV 2023 (direct average),
  5.27 in the R(D\*) note (B⁰ × lifetime ratio), 5.26 in the D(\*)ηℓν note (PDG 2025). For 4.6.

## 5. Point 4.1: how the corrections enter

### Facts for 4.1 (2026-11-24)

How the model is used (old plan B.1, B.3, B.7; now `docs/B_DESIGN_REVIEW.md`, sections 1 'Goal and use', 3 'Target of the CC-comb cut optimization' and 7 'Workflow'): the model is tuned in CC-comb (and WC-comb) by a Poisson
deviance fit (Minuit; priors as normsys-like penalties; Barlow–Beeston-lite), and the HESSE covariance
of its parameters becomes the SR prior (one normsys per eigenvector in pyhf). So a correction can
enter at two places: in the tuning (fixed weight, or a constrained parameter) and in the SR prior.

Sizes, from the 36 mode tables (`bbbar_modes_*.csv`, e + μ, run1 + run2, comb + hadB, PID weights),
first order in (c − 1); comb modes count on both sides (fractions of the comb + hadB yield).
Script in the session scratchpad (`p41_facts.py`, `p41_group.py`).

| | CC-comb | SR | WC-comb |
|---|---|---|---|
| yield change when all c are applied | −10.3 % | −9.6 % | −11.5 % |
| of which hadronic measured / external / semileptonic | −5.2 / −3.3 / −1.7 % | −5.2 / −3.3 / −1.0 % | −3.9 / −3.7 / −3.7 % |
| yield uncertainty from all σ_c (physical BFs independent; e/μ and conjugates merged) | 1.3 % | 1.3 % | 1.7 % |
| same, LHCb externals fully correlated instead of independent (external part; 0.17 % is with B and anti-B rows independent, 0.23–0.25 % with conjugates merged; corrected 2026-11-24, point 4.2, [section 6](#6-point-42-correlations-between-the-corrections)) | 0.72 % instead of 0.17 % | 0.74 % instead of 0.17 % | 0.78 % instead of 0.17 % |

Transfer (the ratio of two samples, once a common normalization is free):

| | CC-comb → SR | CC-comb → WC-comb | SR → WC-comb |
|---|---|---|---|
| change of the ratio from the nominal c | +0.7 % | −1.2 % | −1.9 % |
| uncertainty of the ratio from σ_c (independent physical BFs) | 0.4 % | 0.8 % | 1.0 % |
| physical BFs with a σ_c in the samples | 326 | 359 | 316 |
| BFs carrying 90 % / 99 % of that variance | 18 / 51 | 16 / 45 | 17 / 40 |

- Largest contributions CC-comb → SR: B⁰ → D⁻τ⁺ν (c 1.13 ± 0.23), D_s\*⁺D⁻ (1.00 ± 0.21), D̄\*⁰π⁻ℓν (1 ± 1),
  D\*⁻a₁⁺, D⁺D⁻K⁰, D⁻a₁⁺. CC-comb → WC-comb: B⁰ → D\*⁻ℓν (0.959 ± 0.023, 17 % more of the WC-comb yield), the
  non-resonant D(\*)πℓν lines (1 ± 1), D₁′ℓν, D₀\*ℓν.
- Classes with a model parameter (N₁, N₂ with r_s, PYTHIA) carry 60–80 % of the yield: PYTHIA single
  charm 43–60 %, unmeasured b → cc̄s (exclusive + PYTHIA) 25–38 %. The N₂ prior alone (± 13 % on about
  a third of the yield) is about ± 4–5 % of the yield, several times the σ_c total.
- Unitarity: all c applied, the exclusive lines lose **5.5 % (B⁰) and 6.0 % (B⁺) of all B decays**
  (semileptonic −1.0 / −0.6 %, LHCb externals −1.5 / −1.4 %). The old plan, section B.13 (piece-2 summary; now `docs/B1_PIECE2_REVIEW.md`), still quotes 3.6 / 4.3 % (before
  piece-3 point 3.4); to be updated. Giving this rate back to PYTHIA would scale it by k = 1.114 (B⁰), 1.138 (B⁺)
  (the B → X_sγ note: ≈ 1.2). *Note 2026-11-27:* the old plan's B.13 was updated on 2026-11-24; after 4.6/4.7 the loss is
  4.75 / 5.59 %, k = 1.10 / 1.13. The leading σ_c sources above are of 2026-11-24: since 4.6/4.7 B⁰ → D⁻τν is
  0.976 ± 0.146 (`bkg_model_only`), the non-resonant D(\*)πℓν lines are masked, and the gap σ_c are carried by
  r_broad+gap and the composition nuisances; the toy transfer σ is to be recomputed when the toys are coded.
- The N₂, r_s prior of piece 3 (point 3.2) is absolute: it was derived with the measured lines after c and PYTHIA at
  weight 1, so it assumes no unitarity rescaling.

### Discussion record (opened 2026-11-24)

*Context.* Pieces 2 and 3 produced a correction c ± σ_c for each exclusive decay-file line and
parameters (N₁, N₂, r_s, …) for the decays without one. This point decides how they are used: whether
the c change the MC (event weights) or only set allowed ranges, where their uncertainties go (into the
tuning fit, or propagated separately into the SR prior), and how the total B decay rate is kept
consistent once the measured lines are lowered.

Facts: the subsection above.

*Questions and options (presented 2026-11-24).*
- (A) Nominal values: (a1) apply c as event weights in every sample; (a2) keep c = 1 and only widen
  the priors.
- (B) The σ_c: (b1) not propagated, left to the data-calibrated transfer term u; (b2) the ~20–50
  leading BFs as Gaussian-constrained NPs in the tuning, the rest lumped; (b3) c fixed in the tuning,
  toys of all c propagated through the linearized tuning (the Fisher gradients of `docs/B_DESIGN_REVIEW.md`, section 3 'Target of the CC-comb cut optimization'; old plan B.3) into the SR
  prediction, covariance added to the SR prior as eigen-NPs.
- (C) Unitarity (the exclusive lines lose 5.5 / 6.0 % of B decays when all c are applied): (c1) no
  rescaling, N₁ free absorbs the rate; (c2) rescale PYTHIA by k = 1.114 / 1.138 before the fit (as
  the B → X_sγ note), N₂ prior re-expressed as 0.93/k; (c3, raised in the discussion) Σ BF = 1 per B
  flavor as a constraint that fixes N₁ from the other parameters.
- (D) Starting values: N₂, r_s at their prior centers.

*Questions answered in the discussion (2026-11-24).* (1) Unitarity: the generic MC is a fixed number
of BB̄ pairs, so lowering measured lines without raising anything describes a world where 5.5 % of
the B⁰ decay into nothing; the rate must go to unmeasured decays (unmeasured exclusive + PYTHIA),
since measured ones are pinned. (2) The N₂ prior is absolute: it constrains the sum of the unmeasured
b → cc̄s decays through inclusive upper-vertex rates (BaBar 2007 D_s⁺X and wrong-sign D X per flavor,
Belle 2023 D_s X) = measured lines after c + N₂ × (unmeasured exclusive + PYTHIA share from generator
truth); it does not constrain the split among the unmeasured modes (4.4). (3) c covers the exclusive
lines (exact, product, node, isospin, external, and the 1 ± 1 / limit conventions), semileptonic lines
included; not the N₁/N₂ lines, PYTHIA, X_u ℓν, D decays or resonance sub-decays.

**Decision (2026-11-24): a1, b3, c1 and D, AGREED.** Reasons: the nominal c move the yield by about
10 % and the CC-comb → SR / CC-comb → WC-comb composition by about 1 %, so they must be applied (all four Belle II
notes do); their σ add only 0.4–0.8 % to a transfer, and keeping them out of the tuning stops measured
BFs from acting as shape knobs (`docs/B_DESIGN_REVIEW.md`, 'The reweighting model'; old plan B.6) while toys carry the correlations of 4.2 and give eigen-NPs that
can be shared with the SR physics templates; the N₂ prior was derived without a unitarity rescaling,
so c1 keeps it valid, and the fitted N₁ against k is a physics check; starting at the prior centers
costs nothing. Nothing to implement now: (a1) is already how the c are meant to be used; (b3) belongs
to the tuning code (B5) and the hand-over (B10); the Fisher diagnostic to step B4.

## 6. Point 4.2: correlations between the corrections

### Facts for 4.2 (2026-11-24)

Collected by four independent readers, each checked by a second one: (i) an inventory of the sources
shared by construction in our c table, (ii) BaBar 2011 D(\*)D̄(\*)K (arXiv:1011.3929), (iii) PDG-level
correlations and common sub-decay normalizations (PDG 2026 printed listings, pdg 2026.0 SQLite),
(iv) the 20 LHCb externals of piece 3 (point 3.4). Scripts and outputs in the session scratchpad (`p42/`). Numbers are
first order, from the 4.1 leverages; "transfer" = the CC-comb → SR and CC-comb → WC-comb ratios with a common
normalization free; baseline = e/μ and conjugates merged, every physical BF independent:
**CC-comb → SR 0.38 %, CC-comb → WC-comb 0.81 %, yield 1.26 / 1.34 / 1.66 % (CC-comb / SR / WC-comb).**

| Source | Members | Kind | Transfer CC-comb → SR / CC-comb → WC-comb | Yield σ CC-comb / SR / WC-comb |
|---|---|---|---|---|
| e and μ of one PDG lepton entry | 118 rows (B⁰ 366/390 … 383/407, 830/831, 835/836; B⁺ 3998/4025 … 4377/4378) | full (same entry) | 0.36 / 0.63 if independent → 0.38 / 0.81 | 36 / 33 / 71 % of the yield |
| charge conjugates | all anti-B rows (cp_transfer: 5888, 5892) | full | 0.27 / 0.57 if independent → 0.38 / 0.81 | 0.89 / 0.95 / 1.17 → 1.26 / 1.34 / 1.66 |
| isospin copies (B⁰ D₀\*ℓν 369/393 from 4001/4028; ψ(3770)K⁰ 592–594 from 4162) | 2 groups | full | CC-comb → WC-comb +0.013 | small |
| one PDG entry for several final states (K⁰/K_S/K_L splits, flavor twins: 46 shared entries) | e.g. 428–430 S042.23 | full | < 0.001 | < 0.01 |
| node remainders (direct line = total − fed lines) | 89 nodes, 58 with fed lines in the toys; ρ e.g. −0.37 (652), −0.61 (658), −0.70 (4216), −0.27 (4210) | anti-correlated with the fed lines; positive between remainders sharing a feeder | −0.003 / −0.005 | small |
| D_s0\*(2317) products, common 20 % (B(D_s0\* → D_sπ⁰) = 100 +0 −20 %) | 790, 791, 4339, 4340 | full on the 20 % | +0.0 / +0.005 | 0.12 → 0.15 % (group) |
| LHCb externals (20 lines + conjugates) | 623–632, 4182–4192 | components: S042.49 9.8 % (shared with line 620, D\*⁻D_s⁺), R_LHCb 6.7 %, fit fractions per D\*\* state, D₁ fraction 10 %, R\* 12 %, bridge 30 % (8 three-body lines), D_s\*/D_s | ±0.015 | group 0.23 (indep.) → 0.44 (components) → 0.72 (ρ = 1) |
| **all construction correlations together** | | | **0.38 / 0.82** | **1.34 / 1.41 / 1.74** |
| BaBar 2011 D(\*)D̄(\*)K, 22 entries (646–661, 4204–4219; 20 equal to BaBar alone) | 12.6 / 14.1 / 7.7 % of the yield | common component = Table III columns (i) detection/PID and (j) D(\*), K_S BFs + B counting: 4.5–8.4 % per mode (≈ 6 %), rest independent; reproduces BaBar's summed systematic (24.9 / 28.7 vs 24 / 28 ·10⁻⁴) | 0.38 / 0.85 | group 0.44 → 0.81 % |
| PDG constrained-fit correlation matrices (printed listings only; B⁰ 24 parameters, B⁺ 13; 27 of our c) | largest B⁰ D\*ℓν–D\*τν 40 %, B⁺ 33 % | partial | < 0.01 | +0.02–0.03 |
| B(D_s → φπ) rescaling (8.9 %) inside PDG D(\*)D_s(\*) averages (common fraction e.g. 4.5 % S042.50, 5.5 % S042.49) | 11–13 % of the yield | full on that part | 0.39 / 0.82 | 1.36 / 1.47 / 1.70 |
| D⁰, D⁺, D\*, D_s sub-decay normalizations (0.4–1.7 % each) | every D-based c | full per species | unchanged | 1.47 / 1.55 / 1.86 |
| Υ(4S) f₀₀ / f₊₋ (measurements assuming equal production; +2.9 % / −2.2 %, B⁰ against B⁺) | all c | anti-correlated B⁰ / B⁺ (upper estimate: modern ones already rescaled) | 0.38 / 0.85 | +0.6–0.85 |
| B⁰ / B⁺ D(\*)ℓν share inputs (HFLAV B⁰ D\*ℓν 4.90 % assumes isospin; same analyses in both) | 366/390, 367/391, 3998/4025, 3999/4026 | ρ 0.5–1 | 0.38 / 0.85–0.98 | WC-comb 1.74 → 1.8–2.1 |
| D\*\*ℓν B⁰ / B⁺ (same analyses: Meier 2023, BaBar 2009Y simultaneous fit, …) | 368–371, 4000–4003 (+ μ) | partial positive | not computed; expected a few 0.01 on CC-comb → WC-comb | – |

Reading: correlations change the **absolute** yield uncertainty (1.3 → up to about 1.9 %) but hardly
the **transfers** (CC-comb → SR stays 0.38–0.40 %; CC-comb → WC-comb 0.81 → at most about 0.98 %), because a common
component cancels between samples with a similar composition. The B⁰/B⁺ D(\*)ℓν, f₀₀/f₊₋ and BaBar
common terms matter for CC-comb → WC-comb (the WC-comb ℓ side is 70 % semileptonic, mostly B⁰ D\*ℓν).

Abnormal findings (2026-11-24, to decide):
- **The 0.72 "non-D₂\* part" of the three-body D_s Dπ externals** (exception of line 4189 and its
  family): 1 − FF(D₂\*) = 1 − 0.222 = 0.778 (0.736 if the other small components of arXiv:2212.02717
  Table 6 are removed as well); (0.80 ± 0.19)/(1.11 ± 0.24)·10⁻³ = 0.72 in piece 3 (point 3.4; `docs/B1_PIECE3_REVIEW.md`, section 4.8) is not reproduced. If
  0.778 is right, the c of the 8 three-body lines (16 rows, about 2.8 % of the yield) are 8 % too low
  (about +0.2 % of the yield). To check against the piece-3 derivation.
- BaBar 2011 normalized its D(\*)D̄(\*)K to the PDG 2008 D branching fractions; with PDG 2026 values
  all 22 c would move together by an estimated −2 to −5 % (PDG 2008 values not verified).
- S042.266 (B⁰ → D\*⁻D\*⁺K⁰) averages BaBar 2011 with BaBar 2006, a subset of the same data that 2011
  supersedes: c(655) 0.969 ± 0.081 against 0.988 ± 0.099 with BaBar 2011 alone.
- LHCb ratios between D(\*)D̄(\*)K modes (in the listings, not in the PDG averages) are about 2.3σ
  from BaBar's own ratios (e.g. lines 646/648).
- LHCb arXiv:2405.00098 prints R\* = 1.31 in the abstract and 1.32 ± 0.07 ± 0.14 in the body (we use
  1.32).
- The piece-3 (point 3.2) refit of N₂, r_s held the externals fixed; through the D_s X constraint r_s is
  anti-correlated with them (estimated σ(r_s) about 0.07 from this, ρ about −0.3; refit not re-run).

### Discussion record (opened 2026-11-24)

*Context.* After 4.1 the uncertainties of the c are propagated by toys: in each toy every c is drawn
from its uncertainty, the MC is reweighted, the tuning is redone (linearized) and the SR prediction
recorded; the spread is the uncertainty that enters the SR prior. This point decides how the toys draw
the c: which ones must move together because they share a source (one PDG number used for the e and
the μ line; 20 LHCb-based lines built on one measured BF; 22 BaBar modes with a common systematic) or
move oppositely (a remainder line computed as total − other lines). Independent draws get the
uncertainty wrong: too small on an absolute yield (correlated errors add linearly), and possibly wrong
in either direction on a ratio between two samples (a common shift cancels there). The tuning fits free
normalizations in CC-comb, so what reaches the SR is mostly the CC-comb → SR ratio ("transfer").

Facts: the subsection above.

*Options (presented 2026-11-24; context explained 2026-11-25 at the user's request).* (a) construction
correlations only (bookkeeping of how c were built); (b) (a) plus the documented common components,
each c a sum of named sources drawn in the toys; (c) (a) plus ρ = 1 inside each family (upper bound).

**Decision (2026-11-25): option (b), AGREED.** Reasons: it gives the right absolute yield uncertainty
and the right transfers; most of it already exists as the readers' scratch source model (reproduces
every table σ_c within 3 %); sources that also act in the SR fit (f₀₀/f₊₋, D branching fractions,
D(\*)ℓν) can share their nuisance parameters with it at B10. The value of the B⁰/B⁺ semileptonic
correlation is set in 4.6. Implementation: a component file and the toy generator, with the tuning
code (B5). Also agreed: the possible errors 1 and 2 (the first two abnormal findings in the facts above) are checked now (below); 3 and 4
stay flagged; 5 (r_s with the externals) is carried by the toys.

*Check 1 (2026-11-25): the "non-D₂\* part" 0.72 of the three-body D_s Dπ externals.* The chain, from
the exceptions file and the table: the D₂\* part of B⁺ → D⁻D_s⁺π⁺ is B(B⁺ → D̄₂\*⁰D_s⁺) after its
external c (line 4186: 0.62·10⁻³) × B(D̄₂\*⁰ → D⁻π⁺) of the decay file (0.3998) = 2.48·10⁻⁴; divided
by the D₂\* fit fraction 22.2 % (arXiv:2212.02717, Table 6) the total is 1.115·10⁻³. The phase-space
line 4189 should carry everything except D₂\* (no other component of the amplitude fit has its own
decay-file line; the virtual D\*⁰, the Dπ S-wave, interference and the small D\*\*/T_cs terms are all
in the phase-space line): 1.115 × (1 − 0.222) = **0.868·10⁻³**, factor 0.778. The value used,
0.80·10⁻³ (factor 0.72), is not reproduced by any reading of the paper (removing the small D\*\*/T_cs
components as well gives 0.736; normalizing to the sum of fit fractions, 94.7 %, gives 0.766); the
derivation script of 2026-11-20 is no longer available. **Proposed correction (not implemented):** all
eight three-body externals (4189–4192, 629–632 and conjugates) are built from the 0.80·10⁻³ value
(π⁰ lines × ½, D_s\* lines × 0.9, B⁰ ÷ 1.076), so they all scale by 0.778/0.72 = **1.081**: e.g. c(4189)
0.222 ± 0.085 → 0.240 ± 0.092. (Corrected 2026-11-25: the effect is about +0.05 % on the comb + hadB yield, not +0.2 %: the lines are
about 2.8 % of it but carry c ≈ 0.2, so the change is 2.8 % × 0.2 × 0.08.) The piece-3 (point 3.2) prior is not
affected beyond rounding (the lines are outside N₂).

**Implemented (2026-11-25, approved by the user).** `Samples/dec/pdg_exceptions.json`: the 8 external
entries rebuilt from the B⁺ → D⁻D_s⁺π⁺ non-D₂\* rate 1.115·10⁻³ × 0.778 = 0.8675·10⁻³ (π⁰ lines × ½,
D_s\* lines × 0.9, B⁰ ÷ 1.076); value and error scaled by the same factor (1.083–1.099; the old B⁰
values were rounded), note added to each reason. `python3 scripts/tools/pdg_match.py` rerun; exactly
these 16 rows of `b_mode_pdg_table.csv` changed (16 lines of `b_mode_pdg_review.csv`, 8 of
`b_mode_isospin_check.csv`; nodes file unchanged):

| Lines (conjugates) | Final state | c before | c after |
|---|---|---|---|
| 4189 (5732) | B⁺ → D_s⁺D⁻π⁺ | 0.222 ± 0.085 | 0.241 ± 0.092 |
| 4190 (5733) | B⁺ → D_s⁺D̄⁰π⁰ | 0.222 ± 0.083 | 0.241 ± 0.090 |
| 4191 (5734) | B⁺ → D_s\*⁺D⁻π⁺ | 0.195 ± 0.113 | 0.211 ± 0.123 |
| 4192 (5735) | B⁺ → D_s\*⁺D̄⁰π⁰ | 0.200 ± 0.117 | 0.217 ± 0.126 |
| 630 (2440) | B⁰ → D_s⁺D̄⁰π⁻ | 0.200 ± 0.076 | 0.218 ± 0.082 |
| 629 (2439) | B⁰ → D_s⁺D⁻π⁰ | 0.206 ± 0.079 | 0.224 ± 0.087 |
| 632 (2442) | B⁰ → D_s\*⁺D̄⁰π⁻ | 0.181 ± 0.107 | 0.196 ± 0.116 |
| 631 (2441) | B⁰ → D_s\*⁺D⁻π⁰ | 0.183 ± 0.109 | 0.202 ± 0.120 |

Yield of comb + hadB (first order): CC-comb +0.049 %, SR +0.047 %, WC-comb +0.056 %. Class shares of the samples
are unchanged (the class of these lines did not change). Tests: `test_lhcb_ds_lines_34` expected values
updated (D_s⁺D⁻π⁺ 0.222 → 0.241, D_s\*⁺D⁻π⁰ 0.183 → 0.202); 37 and 15 tests pass.

*Check 2 (2026-11-25): BaBar 2011 normalized to the PDG 2008 D branching fractions.* The paper
(arXiv:1011.3929, ref. [17] = PDG 2008) reconstructs D⁰ → K⁻π⁺, K⁻π⁺π⁰, K⁻π⁺π⁻π⁺ and D⁺ → K⁻π⁺π⁺, and
D\*⁰ → D⁰π⁰, D⁰γ. PDG 2008 (summary tables, pdg.lbl.gov/2008, checked 2026-11-25) against PDG 2026:
K⁻π⁺ 3.89 → 3.936 % (+1.2 %), K⁻π⁺π⁰ 13.9 → 14.39 % (+3.5 %), K⁻π⁺π⁻π⁺ 8.10 → 8.205 % (+1.3 %),
D⁺ → K⁻π⁺π⁺ 9.22 → 9.313 % (+1.0 %), D\*⁰ → D⁰π⁰ 61.9 → 64.67 % (+4.5 %), D\*⁰ → D⁰γ 38.1 → 35.3 %
(−7.3 %), D\*⁺ → D⁰π⁺ 67.7 → 67.69 % (0). A measured BF scales inversely with these, so the BaBar values
would move by about −1 to −5 % per mode (D⁰D̄⁰ modes most; D\*⁰ modes partly cancel between π⁰ and γ);
the PDG 2026 entries equal the BaBar numbers (not rescaled). The exact factor per mode needs the paper's
yield split over the D sub-modes, which is not published. **Proposal (not implemented):** no change of
the nominal c; the shift is below the ≈ 6 % common BaBar component that the toys already carry
(option b), and its size (about −0.4 % of the yield, transfers unchanged) is recorded here.

## 7. Point 4.3: isospin parameter for PYTHIA single-charm decays

*Discussion record, opened 2026-11-25.*

*Context.* PYTHIA makes about 40 % (B⁰) / 36 % (B⁺) of all B decays as hadronic decays with one charm
hadron. Because the decay file switches off PYTHIA's orbitally excited mesons (piece 3, point 3.5), none of these
decays produce a D\*\*; the charm meson at the lower vertex then almost always keeps the isospin of the
spectator quark (B⁰ → D⁻, D\*⁻; B⁺ → D̄⁰, D̄\*⁰). In nature part of this charm comes through D\*\* → D⁽\*⁾π,
which swaps the isospin in 2/3 of the decays. The result (piece 3, point 3.5): too many D⁻ from B⁰ and too few D̄⁰,
against BaBar 2007 (and D± X too high against CLEO 1997). Our analysis reconstructs D⁺, so these
decays are 30–40 % of the comb D side. Piece-3 point 3.5 agreed on one constrained parameter for this; this
point fixes its definition, rate conservation and prior.

*Facts (generator truth `truth_{mixed,charged}.root`, 5.2·10⁵ B⁰ and 4.1·10⁵ B⁺ decays; piece-2 c on the
exclusive lines; scripts `scratchpad/p43/`).*

| | B⁰ | B⁺ |
|---|---|---|
| PYTHIA hadronic single-charm decays, % of B decays | 40.3 | 36.2 |
| first-generation charm meson of the spectator's isospin ("same": D⁻/D\*⁻ for B⁰, D̄⁰/D̄\*⁰ for B⁺), % of them | 75.1 (D 40.9, D\* 34.2) | 77.9 (D 42.1, D\* 35.8) |
| of the other isospin ("other"), % | 12.5 | 10.4 |
| D_s / charm baryon / D\*\* / none at the lower vertex, % | 2.2 / 7.6 / **0** / 2.6 | 1.9 / 7.3 / **0** / 2.5 |
| R = N_same / N_other | 6.0 | 7.5 |
| MC lower-vertex D± X / D⁰ X (multiplicity, %) | 45.3 / 38.9 | 7.4 / 76.7 |
| BaBar 2007 (hep-ex/0606026) | 36.9 ± 3.3 / 47.4 ± 2.8 | 9.9 ± 1.2 / 79 ± 4 |
| ε that matches it (definition below) | 0.40 ± 0.16 (D±), 0.40 ± 0.13 (D⁰) | 0.13 ± 0.06 (D±), −0.11 ± 0.19 (D⁰) |

Each 0.1 of ε moves 2.1 (B⁰) / 1.9 (B⁺) points of lower-vertex D± X. The two flavors disagree by about
2σ (piece 3, point 3.5: 0.38 ± 0.14 against 0.08 ± 0.06); BaBar's D⁰ + D̄⁰ total is 1.6σ above Belle 2023's (piece 3, point 3.5), so
part of the B⁰ value may be BaBar's. Expectation if the missing D\*\* are the cause: ε ≈ 2/3 × the D\*\*
share of the lower-vertex charm (about 15–25 % by analogy with semileptonic decays), i.e. 0.1–0.17.

In our samples (mode tables, comb counted on both sides as in 4.1): PYTHIA single-charm B⁰ "same"
decays are 52 / 37 / 49 % of the CC-comb / SR / WC-comb yield, B⁰ "other" 1.5 / 1.1 / 0.5 %, B⁺ "same" 2.0 / 1.3 /
0.9 %, B⁺ "other" (B⁺ → D⁻X) 3.3 / 2.4 / **7.5 %**. Effect of ε (first order):

| ε (B⁰, B⁺) | CC-comb | SR | WC-comb | after N₁ refit in CC-comb: SR | WC-comb |
|---|---|---|---|---|---|
| 0.2, 0.2 | −4.2 % | −2.7 % | +1.9 % | +0.29 % | +5.9 % |
| 0.4, 0.1 | −15.1 % | −10.5 % | −12.7 % | +0.27 % | +1.8 % |
| 0.4, 0 | −17.3 % | −12.2 % | −18.2 % | +0.18 % | −1.5 % |
| 0, 0.1 | +2.2 % | +1.7 % | +5.5 % | +0.10 % | +3.3 % |

- ε_B⁰ is almost degenerate with the free N₁ (B⁰ "same" is most of the PYTHIA single-charm yield in a
  D⁺ sample): after N₁ absorbs it, the SR moves by at most 0.3 %.
- ε_B⁺ acts through B⁺ → D⁻X, 7.5 % of WC-comb: about +3 % of the WC-comb yield per 0.1 after N₁. The WC-comb sample
  is what constrains this parameter.

*Options (presented 2026-11-25).* (a) one common ε for both flavors, prior 0.2 ± 0.2; (b) ε_B⁰ and ε_B⁺
with BaBar priors 0.40 ± 0.15 and 0.13 ± 0.06; (c) two parameters with 0.2 ± 0.2 each.

*Definition (presented with the options).* PYTHIA hadronic decays (no lepton among the B daughters)
with exactly one charm hadron, which is a D or D\* among the B daughters (D_s, charm baryons excluded).
"Same": charm meson of the spectator's isospin (B⁰: D⁻, D\*⁻; B̄⁰: D⁺, D\*⁺; B⁺: D̄⁰, D̄\*⁰; B⁻: D⁰, D\*⁰);
"other": the other one. Weights w_same = 1 − ε, w_other = 1 + ε·R, R = N_same/N_other (truth: 6.0, 7.5),
so the PYTHIA single-charm rate is unchanged (consistent with 4.1, c1). Read from the ancestor-B
daughter lists already in the ntuple. Limitation: a weight cannot add the pion of a real D\*\* decay;
that kinematic difference is left to the slope a and the transfer term. The few PYTHIA b̄ → ūcs̄ decays
(0.39 / 0.36 %) with an upper-vertex D are classified by the same charge rule (negligible).

**Decision (2026-11-25): option (a) and the definition, AGREED.** Reasons: the missing-D\*\* mechanism
is isospin symmetric (the same 2/3 swap for D\*\*⁻ and D\*\*⁰); a separate ε_B⁰ would be fixed by its
prior alone, because the free N₁ absorbs it in a D⁺ sample, while a common ε is constrained by the WC-comb
sample (B⁺ → D⁻X, 7.5 % of WC-comb) and applied consistently to both flavors; BaBar's 2σ flavor difference,
partly BaBar's own (its D⁰ total is 1.6σ above Belle 2023), is not imposed as a prior. Implementation:
with the tuning code (B5); the per-flavor fit is a validation cross-check (design topic 7).

## 8. Point 4.4: composition of the DDK-star lines and the S042.609 closure check

*The D(\*)D̄(\*)K\* lines and the S042.609 closure check. Discussion record, opened 2026-11-25.*

*Context.* The decay file has 12 D(\*)D̄(\*)K\* lines per B flavor (B⁰ 664–677, B⁺ 4221–4234; 2.75 % of B
decays per flavor) with round BFs: 2.5·10⁻³ for DD, D\*D, DD\* and 5·10⁻³ for D\*D\* (pattern 1:1:1:2),
one fifth of that for the color-suppressed neutral-pair lines. Nothing is measured; in piece 3 (point 3.4) they stayed
in the N₂ class, so N₂ scales their total together with PYTHIA's double-charm decays. Two things can be
wrong: their total (handled by N₂) and their internal composition, which N₂ cannot change. For a D⁺
sample the composition matters because a line with a D± among the B daughters gives a D⁺ candidate
directly, a line with only a D\*± gives it through D\*⁺ → D⁺π⁰/γ (32 %), and neutral pairs hardly at all.
Piece-3 point 3.4 also named one measurement as a closure check: LHCb's B⁰ → D⁰D̄⁰K⁺π⁻ (S042.609), which contains the
color-suppressed line 674 and PYTHIA decays.

*Facts (collected 2026-11-25 by three readers, each checked by a second; scripts in the session
scratchpad `p44/`).*

Symmetry estimate per line: B(K\* line) = R × B(measured D(\*)D̄(\*)K mode with the same D charges, PDG
2026, isospin-averaged, B⁺ = 1.076 × B⁰) × phase-space factor, R = B(DDK\*)/B(DDK) = 0.8 ± 0.4.

| | DD | D\*D, DD\* | D\*D\* | family total B⁰ / B⁺ |
|---|---|---|---|---|
| decay file | 2.5 | 2.5 | 5 | 2.75 / 2.75 % |
| phase-space factor (constant matrix element) | 0.44 | 0.36–0.37 | 0.26–0.27 | |
| estimate with the factor, c | 0.12–0.18 | 0.21–0.66 | 0.37–0.45 | 0.91 ± 0.45 / 0.98 ± 0.49 % (c 0.33 / 0.36) |
| estimate without the factor, c | 0.24–0.50 | 0.5–2.0 | 1.3–1.9 | 2.93 / 3.25 % (c 1.07 / 1.18) |

- The absolute level is not known to better than a factor 3: it depends on whether R is a ratio of
  branching fractions (phase space already included, like two-body V/P ratios J/ψK\*/J/ψK 1.4, DK\*/DK
  1.5–2.2, D_s\*/D_s 0.8–2.4) or of amplitudes. LHCb's m(K⁺π⁻) plot in arXiv:2007.04280 suggests a K\*⁰
  fraction of 20–32 % in D⁰D̄⁰K⁺π⁻ (read by eye), i.e. R ≈ 1.3 ± 0.7 for that mode. No other measurement
  or limit exists in PDG 2026; the LHCb thesis (Bernstein, Syracuse 2022, INSPIRE 2649734) could not be
  read (the hosts were refused by the proxy).
- The composition pattern is robust in every variant: the measured D(\*)D̄(\*)K modes are about 1:3:5:10
  (DD : D\*D : DD\* : D\*D\*), so the DD lines are relatively over-produced in the file (c of DD lines about
  half of the family average, D\*D\* lines about 1.3 times).
- Piece 3's per-line values (point 3.4; `docs/B1_PIECE3_REVIEW.md`, section 4.8) (669: 0.28, 4221: 0.40) correspond to no phase-space factor; its family total of
  2.1 / 2.3 % was not reproduced by either reading (2.9 % without, 0.9 % with the factor). Piece 3's
  per-table maxima (4221 49 %, 11.5 %) are shares of the exclusive part of a table (as in
  `review_report`); of the full table they are at most about 6 % in large tables (29.5 % in a tiny WC-comb
  hadB table).

In our samples (comb + hadB, comb counted on both sides, first order):

| | CC-comb | SR | WC-comb |
|---|---|---|---|
| the 24 lines (+ conjugates) | 11.3 % | 11.6 % | 6.5 % |
| of which lines with a direct D± | 8.0 % | 8.4 % | 4.5 % |
| lines with a D\*± only / neutral only | 3.1 / 0.2 % | 3.0 / 0.2 % | 1.9 / 0.2 % |

Per unit branching fraction a direct-D± line gives about 3 times the yield of a D\*±-only line and 28
times that of a neutral-only line. Largest lines: 669 (D⁻D⁺K\*⁰, 1.8 % of the CC-comb), 670, 672, 671, 4222,
4221 (about 1 % each).

Effect on the transfers (N₂ class total held at its prior, N₁ refitted in CC-comb):

| change | CC-comb → SR | CC-comb → WC-comb |
|---|---|---|
| family × 0.8 (normalization only) | +0.02 % | +0.31 % |
| per-line symmetry composition (variants) | −0.3 to −0.4 % | +1.1 to +1.5 % |
| 30 % of the rate moved from DD to D\*D\* lines | −0.10 % | +0.41 % |
| 30 % of the direct-D± lines' rate moved to the other lines of the family | −0.12 % | +0.72 % |
| for comparison: all σ_c of 4.2 | 0.38 % | 0.82 % |

- The family normalization is nearly degenerate with N₂ (4.2 % of the CC-comb yield per % of B decays against
  3.8 for the N₂ class on average): no separate normalization is needed.
- The one composition axis that matters for a D⁺ sample is the fraction of the family's rate in lines
  with a direct D± (DD vs D\*D\* in the D⁻D⁺K\*⁰ block; which meson is the D\* in the blocks with one
  charged meson). Neutral pairs and the color-suppressed lines do not matter (0.2 %).

S042.609 closure (B⁰ → D⁰D̄⁰K⁺π⁻, LHCb definition: whole K⁺π⁻ spectrum, only the D\*⁻ region vetoed, no
D\*⁰ feed-down): PDG 2026 (3.51 ± 0.47)·10⁻⁴ (= LHCb ratio 0.142 × S042.262). MC (generator truth +
decay file, piece-2 c, N₂ = 0.93): **(10.35 ± 0.30)·10⁻⁴, 2.95 ± 0.40 times the measurement.** Composition:
PYTHIA direct D⁰D̄⁰K⁺π⁻ 47 % (272 truth decays), line 674 D⁰D̄⁰K\*⁰ 30 %, ψ(3770)K\*⁰ and ψ(3770)K⁺π⁻
(lines 600, 602; unmeasured, c = 1) 23 %. A common scale on line 674 and PYTHIA would have to be
0.13–0.41 (depending on the ψ(3770) lines), against N₂ = 0.93. The final state is about 0.09 % of B⁰
decays (about 1 % of the N₂ class) and contains no D⁺: it tests PYTHIA's neutral double-charm content,
not the axis that matters for us.

Other measured double-charm final states that only PYTHIA produces (MC with N₂ / PDG 2026):
B⁰ → Λ_c⁺Λ̄_c⁻K⁰ (S042.356) 0.61 ± 0.15; B⁺ → Λ_c⁺Λ̄_c⁻K⁺ (S041.463) 0.44 ± 0.08; B⁺ → D_s⁺D_s⁻K⁺
(S041.789, D_s class) 3.3 ± 1.2. With S042.609 (2.95) they pull in opposite directions: PYTHIA's
b → cc̄s composition is off by factors 2–3 channel by channel, which no single N₂ can fix.

Side finding: the B⁰ ψ(3770)K\*, ψ(3770)Kπ lines (593–607) have c = 1 (unmeasured), while the B⁺
ψ(3770)K⁺ line has c = 0.53 (measured); different final states, so no isospin rule applies, but
S042.609 suggests they are high too.

*Options (presented 2026-11-25).* Composition: (a) no parameter, left to the transfer term u; (b) one
rate-conserving nuisance θ on the direct-D± share, prior −0.35 ± 0.35; (c) as (b) centered on the decay
file, 0 ± 0.35; (d) per-line symmetry estimates as c, out of N₂. Closure: (i) S042.609 and the three
PYTHIA-only channels as closure checks in the validation; (ii) S042.609 as a constraint on a
PYTHIA-composition parameter.

**Decision (2026-11-25): (b) and (i), AGREED.** Reasons: the direction of the composition (DD lines
over-produced relative to D\*D\* in the file) follows from the measured D(\*)D̄(\*)K modes in every
variant, while the absolute level is uncertain by a factor 3 and stays with N₂; θ acts on the only axis
that moves our transfers (CC-comb → WC-comb up to about 1.5 %). The four closure channels contain no D⁺ and pull in
opposite directions (PYTHIA's b → cc̄s composition off by factors 2–3), so they are reported, not fitted;
the unmeasured B⁰ ψ(3770)K\* lines (593–607) keep c = 1 ± 1 with a note. Implementation: with the tuning
code (B5); the closure table in design topic 7. *Note (2026-11-30, M1 of `docs/B1_MODEL_CODE_REVIEW.md`):* the
unmeasured ψ(3770) lines (597–607; 4163–4169) are in N₂ (decision 3.3 of piece 3: charmonium of any mass),
their 1 ± 1 is not drawn in the toys; 592–594 (ψ(3770)K⁰) are measured by isospin (c 0.503).

## 9. Point 4.5: the D1(2420) decay table

*Discussion record, opened 2026-11-25.*

*Context.* A c corrects how often a B decays to a given set of daughters; it cannot correct how a
daughter resonance decays afterwards. The decay file's D₁(2420) table (lines 9621–9638) gives
D₁ → D\*π 59.9 % and D₁ → Dππ 40.1 %; the measurements of piece 3 (point 3.7) say Dππ/D\*π is 0.83 ± 0.11 of the file's
ratio. This matters for us because D₁ → Dππ produces a D± directly, while D₁ → D\*π produces it only
through D\*± → D±π⁰/γ. Two things follow: the D⁺ yield from D₁ decays is off, and the line c of the D₁
lines, which were built from PDG products through D₁ → D\*π and D₁ → Dππ (piece 2), absorbed the
inconsistency.

*Facts (2026-11-25).*
- Decay file, D₁(2420)⁰ (line 9632; D₁⁺ at 9621 by isospin): D\*⁺π⁻ 0.3994, D\*⁰π⁰ 0.1997, D⁰π⁺π⁻ 0.1719,
  D⁰π⁰π⁰ 0.1145, D⁺π⁻π⁰ 0.1145 ("modes with neutral pions inferred assuming isospin", comment line 9617).
- Measured (piece 3, point 3.7): Dππ/D\*π = 0.83 ± 0.11 of the file's (Belle 2023 arXiv:2211.09833 B⁺ 0.98 ± 0.17, B⁰
  0.77 ± 0.19; LHCb arXiv:1109.6831 0.68 ± 0.20). With the file's isospin pattern: B(D₁ → D\*π) = 0.643
  (D\*⁺π⁻ 0.429 ± 0.019), B(D₁ → Dππ) = 0.357. Ratio to the file: **w_D\*π = 1.074 ± 0.046, w_Dππ =
  0.889 ± 0.076** (one parameter: fully anti-correlated; total D₁ rate kept).
- D± per D₁ decay (file): from D₁± (B⁰ lines) 0.286 directly (Dππ) + 0.065 through D\*±; from D₁⁰
  (B⁺ lines) 0.115 directly + 0.129 through D\*±. With the weights: −7.7 % (D₁±) and −1.2 % (D₁⁰).
- The PDG products and the line c (PDG 2026, decay-file BF × sub-BF; c before → after the sub-decay
  correction):

| Line | Product | c from it, now | after dividing by w |
|---|---|---|---|
| 368/392 B⁰ → D₁⁻ℓν (line c 0.959 ± 0.074, χ² 1.17) | S042.420 (→ D̄\*⁰π⁻) 2.85·10⁻³ | 1.014 | 0.945 |
| | S042.623 (→ D⁻π⁺π⁻) 1.02·10⁻³ | 0.843 | 0.948 |
| 4000/4027 B⁺ → D̄₁⁰ℓν (line c 0.909 ± 0.050, χ² 1.23) | S041.257 (→ D\*⁻π⁺) 2.84·10⁻³ | 0.939 | 0.875 |
| | S041.783 (→ D̄⁰π⁺π⁻) 1.05·10⁻³ | 0.807 | 0.907 |
| 736 B⁰ → D₁⁻π⁺ (only the Dππ product) | S042.331 0.99·10⁻⁴ | 0.621 | 0.698 |
| 4318 B⁺ → D̄₁⁰π⁺ (exact, S041.214) | total, independent of the sub-decay | 0.783 | 0.783 |

  The two products of each D₁ℓν line agree once the sub-decay is corrected (0.945 / 0.948; 0.875 /
  0.907), which is the measured ratio seen from another side. The four D₁D_s externals of piece 3 (point 3.4) already
  divide by 0.429 instead of 0.399, so they assume the corrected sub-decay: without the event weight,
  their D\*π branch is generated 7 % short. D₁τν (420, 4058) and D₁ρ (740, 4319) have no product; the
  weight applies to them as to every D₁(2420).
- In our samples (D-side and hadB tables, comb + hadB): B decays with a D₁(2420) among the daughters
  carry about 1 % of the yield on the D side (largest D₁D_s\*, D₁ℓν); the event weight changes the comb +
  hadB yield by about −0.07 % in every region. The ℓ-side D₁ℓν decays (1.5–4.5 % of the yield) are
  unaffected, because the reconstructed D does not come from them. Larger is the effect on the
  SR physics template D\*\*ℓν (B⁰ → D₁⁻ℓν, D₁⁻ → D⁻ππ: −11 % on that branch), which is outside the
  BBbar model.
- Truth needed: `D_genMotherPDG` = D₁(2420) (±10413, ±10423) for a D directly from D₁; `D_genMotherPDG`
  = D\*± or D\*⁰ and `D_genGMPDG` = D₁(2420) for a D through D\*. Both are in the ntuples (`docs/B_DESIGN_REVIEW.md`, 'The reweighting model'; old plan B.6).

*Options (presented 2026-11-25).* (a) event weight on every D₁(2420) decay (one nuisance) and the
product c of the D₁ lines recomputed with the corrected table; (b) only the line c, no event weight;
(c) no change.

**Decision (2026-11-25): option (a), AGREED; the line c implemented on 2026-11-26.** Reasons: the only
option consistent with the measured ratio, with the PDG products (the two products of each D₁ℓν line
then agree) and with the piece-3 (point 3.4) externals (which already divide by 0.429); one weight on two existing
truth variables; the same weight belongs to the SR D\*\*ℓν template (B10).

*Implemented (2026-11-26).* New exception action `sub_decay` in `scripts/tools/pdg_match.py` (validated
in `load_exceptions`; `DecayGraph.reweight` multiplies the lines of a resonance's block with n daughters
by weights[n] and normalizes again; applied before any product prediction or fold), documented in the
module docstring. One entry in `Samples/dec/pdg_exceptions.json` (99 → 100 entries): particles D_10,
anti-D_10, D_1+, D_1−, weights {2: 1.0731, 3: 0.8907} (B(D₁ → D\*⁺π⁻) = 0.4286). `pdg_match.py` rerun.
Changed rows of `b_mode_pdg_table.csv` (B⁰/B⁺ rows; anti-B rows follow):

| Lines | Final state | c before | c after | note |
|---|---|---|---|---|
| 368, 392 | B⁰ → D₁⁻ℓν | 0.959 ± 0.074 (χ²_prod 1.17) | 0.946 ± 0.073 (χ²_prod 0.00) | the two products agree |
| 4000, 4027 | B⁺ → D̄₁⁰ℓν | 0.909 ± 0.050 (χ²_prod 1.23) | 0.881 ± 0.049 (χ²_prod 0.06) | |
| 736 | B⁰ → D₁⁻π⁺ | 0.621 ± 0.140 | 0.697 ± 0.157 | only the Dππ product |
| 379, 403 | B⁰ → D⁻π⁺π⁻ℓν (direct line, remainder of S042.556) | 1.38 ± 1.59 | 2.05 ± 1.48 | less of the total goes through D₁ → Dππ |
| 4011, 4038 | B⁺ → D̄⁰π⁺π⁻ℓν (remainder of S041.649) | 2.38 ± 1.35 | 3.08 ± 1.24 (now `c_extreme`) | same; gap lines, revisited in 4.7 |
| 693 | B⁰ → D̄\*⁰π⁻π⁺ (clamped remainder) | 0 ± 0.735 | 0 ± 0.743 | |

Node closures that moved (pull before → after): S042.312 B⁰ → D̄\*⁰π⁻ℓν +5.2 → +5.7σ and S041.419 B⁺ →
D\*⁻π⁺ℓν +3.9 → +4.3σ (more D₁ → D\*π; these totals were already flagged above PDG in piece 2, point M2, and are 4.6/4.7
matters); S042.239 +1.2 → +1.4σ; S041.2 −0.85 → −0.66σ; the others below 0.05σ. `b_mode_pdg_review.csv` 46
lines, `b_mode_pdg_nodes.csv` 28 lines, `b_mode_isospin_check.csv` 8 lines changed. Tests: new
`test_d1_sub_decay_45`; `test_real_semileptonic` and the D₁π share in `test_real_review_fixes` updated to
the corrected table (the B⁰ → D⁻a₁⁺ remainder is unchanged, because c(736) × B(D₁ → Dππ) is); 38 and 15
tests pass. The weight's uncertainty is not added to σ_c: it is one source in the toys (4.2), shared by
the event weight and the c of these lines.

*Follow-up questions (user, 2026-11-26).*
1. *Other excited charm states.* Decay-file tables against PDG 2026 (pdg 2026.0 database):
   - D₂\*(2460) (lines 9675–9694): Dπ/D\*π = 1.498 in the file against 1.52 ± 0.14 (M254R3): consistent.
   - D₁′(2430), D₀\*(2300): one channel each (D\*π, Dπ), fixed by spin and parity; PDG only "seen"; no
     table issue. Their problem is the lineshape (broad Breit–Wigner tails, R(X) and D(\*)ηℓν notes),
     which is kinematic and belongs to 4.7/4.8.
   - D_s1(2536) (D'_s1, line 9714): file D\*⁺K⁰ : D\*⁰K⁺ = 1 : 1; PDG 31 ± 7 % : 36 ± 6 % (ratio 1.18 ± 0.16),
     plus D⁺π⁻K⁺ 1.0 ± 0.25 % and D_sππ "seen" not in the file. The D⁺ per D_s1(2536) decay changes
     from 0.162 to about 0.16: negligible.
   - D_s1(2460) (D_s1, line 9724): file D_s\*π⁰ 0.80, D_sγ 0.20; PDG 48 ± 11 %, 18 ± 4 %, D_sπ⁺π⁻ 4.3 %,
     D_s0\*γ 3.7 %: within the errors, and no D± is produced. D_s0\*(2317) → D_sπ⁰ 100 % (the
     sub-decay uncertainty is the 20 % of exception D2 of piece 2). D_s2\*(2573): DK 0.9, D\*K 0.1, PDG only limits.
   - D\*(2010), D\*(2007): equal to PDG (the D(\*)ηℓν note, Table 4.1).
   So D₁(2420) is the only excited state with a measured inconsistency in its decay table; it is
   also the one whose two channels give the D⁺ in different ways (directly or through D\*).
2. *Consequence for the PYTHIA isospin parameter (4.3).* No change of the definition. (i) No double
   counting: PYTHIA decays contain no D\*\* in the truth, so the D₁ event weight never acts on them, and ε
   never acts on the exclusive D\*\* lines. (ii) The physics expectation of ε changes a little: the 2/3
   isospin swap holds for two-body D\*\* → D⁽\*⁾π decays; D₁ → Dππ swaps only in the D⁺π⁻π⁰ / D⁰π⁺π⁰
   channels (29 % of Dππ in the file), so D₁ swaps in about 0.643 × 2/3 + 0.357 × 0.29 = 0.53 of its
   decays. The expectation for ε moves from 0.10–0.17 to about 0.08–0.15, well inside the prior
   0.2 ± 0.2. (iii) A D\*\* also adds a pion; for D₁ → Dππ two. ε does not add them (stated in 4.3);
   the multiplicity slope a and the transfer term carry it.

## 10. Point 4.6: semileptonic parameters, tau modes and targets

*r_SL, τ modes, D\*\* targets and normalization modes. Discussion record, opened 2026-11-26.*

*Context.* Semileptonic B decays enter our samples mostly through the comb ℓ side: the lepton of one B
is paired with a D from the other B. The model so far has one parameter r_SL for every decay with a
lepton daughter (old plan B.6; now `docs/B_DESIGN_REVIEW.md`, 'The reweighting model'). This point decides (a) whether one r_SL is enough or the semileptonic family
must be split; (b) how the τ modes are corrected (their decay-file rates come from theory ratios, and
correcting them with measured rates would feed the R(D) anomaly that our analysis tests into the
background; the D\*\*τν lines are about 6 times too high, the user confirmed they must be corrected with
R(D\*\*)); (c) which values the D\*\*ℓν lines are corrected to (PDG per flavor, our current c, or the
HFLAV isospin averages that the Belle II recipe uses); (d) the same question for B → Dℓν, D\*ℓν. The gap
modes are point 4.7; (a) and (c) set how much room is left for them.

*Facts (2026-11-26; three readers, each checked by a second; scripts in the session scratchpad
`p46/`, `p46code/`).*

Sizes (share of the comb + hadB yield, comb counted on both sides, current c):

| | CC-comb | SR | WC-comb |
|---|---|---|---|
| all semileptonic | 44.6 % | 42.6 % | 82.4 % |
| of which on the comb ℓ side | 38.3 % | 33.6 % | 75.9 % |
| B⁰ D ℓν / D\* ℓν | 6.5 / 14.8 % | 6.7 / 13.3 % | 11.0 / 32.8 % |
| B⁺ D ℓν / D\* ℓν | 1.7 / 5.6 % | 1.6 / 5.9 % | 2.8 / 9.5 % |
| narrow D\*\* (D₁, D₂\*), B⁰ + B⁺ | 4.4 % | 3.3 % | 8.5 % |
| broad D\*\* (D₀\*, D₁′), B⁰ + B⁺ | 1.8 % | 1.3 % | 3.5 % |
| gap lines (D(\*)π, D(\*)ππ, D(\*)η, D_sK), B⁰ + B⁺ | 4.4 % | 3.2 % | 8.0 % |
| D τν + D\* τν (about half on the D side) | 4.4 % | 5.9 % | 4.9 % |
| D\*\*τν: decay file / corrected with R(D\*\*) | 1.45 / 0.27 % | 1.63 / 0.30 % | 2.0 / 0.36 % |

Transfer ratios (SR/CC-comb, WC-comb/CC-comb per unit of each component): light-lepton b → c 0.90 (1.95); within it
B⁰ narrow D\*\* 0.70, broad 0.63, gap 0.71 (WC-comb 2.06, 2.06, 1.85); τ modes the other way: Dτν 1.40,
D\*τν 1.31, D\*\*τν about 1.13; N₁ (PYTHIA single charm) 0.72 (0.97).

(a) With one common r_SL refitted in CC-comb, +1σ on each component leaves in the SR: B⁰ gap at 100 %
−0.80 %, B⁰ broad D\*\* at 50 % −0.22 %, Dτν and D\*τν at 10 % +0.10 % each, everything else ≤ 0.08 %
(sum in quadrature 0.86 %, 0.27 % without the gap); CC-comb → WC-comb 0.39 % (largest Dτν −0.20, D\*τν −0.17,
B⁰ D\*ℓν +0.16, B⁺ gap −0.15, B⁰ broad +0.14 %). With N₁ and one r_SL fitted to CC-comb + WC-comb together, the SR
keeps 0.89 %: that part no N₁/r_SL combination absorbs. Light-lepton D, D\* and narrow D\*\* move together;
broad D\*\* and gap have nearly the same transfer as each other (0.63, 0.71), different from the rest.

(b) τ modes.
- Decay file: D\*τν, Dτν (B⁰ 417, 418; B⁺ 4055, 4056) are set to R(D\*) = 0.258, R(D) = 0.299 of the
  light-lepton lines (HFLAV 2016 theory, line comments); CLN/HQET3 form factors against BGL for the
  light leptons. D\*\*τν (B⁰ 420–423, B⁺ 4058–4061) 0.13/0.13/0.20/0.20 % for D₁/D₀\*/D₁′/D₂\* (0.66 % per
  flavor; implied R 0.17–0.58), inherited unchanged from MC14; their own LLSW parameters (Bernlochner–
  Ligeti 2017 Approx. C) predict R ≈ 0.06–0.10. No τ gap lines.
- Current table: PDG 2026 τ entries, c = 1.126 (B⁰ Dτν), 1.139 (B⁰ D\*τν), 1.115, 1.325 (B⁺); implied R
  0.34/0.31/0.35/0.34. Line 418 is our own signal decay; in comb it is 1.7 % (CC-comb) / 2.4 % (SR) of the
  yield. Measured R in the background model = the R(D) excess put into the background, partly from
  overlapping Belle (II) data.
- SM: HFLAV 2023 R(D) = 0.296 ± 0.004, R(D\*) = 0.254 ± 0.005; measured 0.342 ± 0.026, 0.286 ± 0.012
  (ρ −0.39; ratio to SM 1.155, 1.126). SM R × our light-lepton BFs: c = 0.981 ± 0.031 (418), 0.944 ± 0.030
  (417), 0.947 ± 0.029 (4056), 0.992 ± 0.044 (4055).
- R(D\*\*) theory (BLR 2018, arXiv:1711.03110 eq. 38; used by the R(D\*) note via BLPR 2023): D₀\* 0.08 ± 0.03,
  D₁′ 0.05 ± 0.02, D₁ 0.10 ± 0.02, D₂\* 0.07 ± 0.01 (BL 2017, used by the R(X) note: 0.08 ± 0.04, 0.06 ± 0.02,
  0.10 ± 0.02, 0.07 ± 0.01). **The only measurement:** LHCb arXiv:2501.14943 (PRL 135, 021802, 2025; 3.5σ),
  B⁻ → D\*\*⁰τν for D₁ + D₂\* together: R(D\*\*⁰₁,₂) = 0.13 ± 0.04, against their SM 0.09 ± 0.02 (ratio
  1.44 ± 0.52). Nothing for the broad states; no Belle or Belle II measurement. Belle II's published
  R(D\*) assumes 0.085 ± 0.012 with 100 % on the BF; LHCb's R(D(\*)) analyses use the theory with 50 %.
- D\*\*τν c with theory R × our D\*\*ℓν: B⁰ D₁ 0.51 ± 0.11, D₀\* 0.08 ± 0.05, D₁′ 0.09 ± 0.04, D₂\* 0.10 ± 0.02;
  B⁺ 0.51, 0.08, 0.06, 0.14; total 0.116 % (B⁰), 0.118 % (B⁺) against 0.66 %. With LHCb's narrow R (× 1.44
  on D₁, D₂\*) the total is about 0.155 %.
- τ gap, top-down (R(X_c) = 0.223 ± 0.005 × inclusive − exclusive τ sum): B⁰ 0.26 ± 0.11 %, B⁺ 0.23 ± 0.12 %
  (0.30, 0.28 with HFLAV's inclusive); bottom-up (R ≈ 0.05–0.10 × light gap, as the published Belle II
  R(D\*)) 0.08–0.16 %. No lines to reweight: dedicated samples, or the D\*\*τν lines as carriers (4.7).
- All τ changes together: comb + hadB yield −1.9 / −2.3 / −2.5 % (CC-comb / SR / WC-comb), transfers −0.38 % (CC-comb →
  SR), −0.58 % (CC-comb → WC-comb). Corrected B⁺ τ total 2.46 % with the gap, against PDG B⁺ → τνX 2.51 ± 0.44 %
  (the current table gives 3.4 %).

(c) D\*\*ℓν targets (per light lepton, %):

| | B⁰ ours | B⁰ HFLAV | B⁰ SLME | B⁺ ours | B⁺ HFLAV | B⁺ SLME |
|---|---|---|---|---|---|---|
| D₁ | 0.666 ± 0.051 | 0.585 ± 0.041 | 0.59 | 0.667 ± 0.037 | 0.630 ± 0.044 | 0.64 |
| D₂\* | 0.292 ± 0.032 | 0.299 ± 0.027 | 0.299 | 0.397 ± 0.024 | 0.321 ± 0.029 | 0.321 |
| D₁′ | 0.374 ± 0.083 | 0.258 ± 0.040 | 0.26 | 0.256 ± 0.086 | 0.278 ± 0.044 | 0.28 |
| D₀\* | 0.125 ± 0.075 | 0.117 ± 0.029 | 0.08 | 0.135 ± 0.081 | 0.126 ± 0.032 | 0.08 |
| sum | 1.457 | 1.259 | 1.229 | 1.455 | 1.355 | 1.321 |

HFLAV values: B⁻ products of Tables 34–37 × 3/2 ÷ the fraction of the full width (D₁ 0.4286 after 4.5,
D₂\* × 2.52), B⁰ = B⁻/1.076. Why ours differ: PDG averages each flavor separately and includes Belle 2008
(Liventsev, arXiv:0711.3252) together with Belle 2023 (Meier, arXiv:2211.09833) from overlapping data;
HFLAV drops Belle 2008, rescales BaBar to current inputs, adds LEP/CLEO/D0 for the narrow states and
combines B⁰ and B⁺ by isospin. Our per-flavor values break isospin (B⁺/B⁰ 1.00 for D₁, 1.36 for D₂\*, 0.69
for D₁′; expected 1.076), and the PDG B⁰ products give D₂\* Dπ/D\*π = 2.13 ± 0.47 against 1.52 ± 0.14. D₀\*:
the B⁰ limit (Meier 2023, S042.418 < 4.4·10⁻⁴ → < 0.066 % for the full D₀\*) conflicts with B⁺ and older
B⁰ measurements (HFLAV χ² 11/1, scale factor 3.3); SLME's 0.08 is not reproducible from one source
(the same note uses 0.12–0.13 in its App. C). Yield effect of HFLAV instead of ours: −0.66 / −0.46 / −1.31 %
(CC-comb / SR / WC-comb); SLME −0.79 / −0.57 / −1.53 %.

(d) Normalization modes: PDG 2026 B⁰ D\*ℓν 4.90 ± 0.12 and Dℓν 2.12 ± 0.06 are HFLAV's; B⁺ D̄\*⁰ℓν
5.53 ± 0.22 rests on CLEO and two BaBar results only (χ² 7.0/2, CL 3 %, no Belle or Belle II); D̄⁰ℓν 2.21 ±
0.06. Isospin (B⁺ = 1.076 × B⁰, with HFLAV's ±2 % Coulomb allowance): D\* 5.27, D 2.27 (c 0.960, 0.983
instead of 1.007, 0.957). B⁺/B⁰ measured: D\* 1.129 ± 0.053, D 1.042 ± 0.042, inclusive 1.070 ± 0.052. Yield
effect of the isospin values: −0.23 / −0.25 / −0.40 %.

Semileptonic sums with our current c: B⁰ 9.45 %, B⁺ 10.28 % against PDG inclusive 10.08 ± 0.37 / 10.79 ±
0.37 (HFLAV 10.63 ± 0.15 split by lifetime: 10.24 / 11.02). Room for the gap after D + D\* + D\*\*: 1.60
(ours, PDG inclusive) to 2.00 % (HFLAV D\*\*, isospin normalization, HFLAV inclusive) for B⁰; 1.59–2.16 % for
B⁺; the gap lines now hold 0.97 / 1.08 %.

*Options (presented 2026-11-26).* (a) a1 one r_SL; a2 r_SL (D, D\*, narrow D\*\*) + r_broad+gap, τ tied to
their partners; a3 one parameter per component. (b) D(\*)τν: b1 SM R × light-lepton c, 15 % prior; b2
measured PDG values. D\*\*τν: b3 theory R per state, 50 %; b4 LHCb measurement for the narrow states
(× 1.44, 30 %), theory for the broad states (50 %). (c) c1 PDG per flavor; c2 HFLAV isospin averages;
c3 SLME recipe values. (d) d1 PDG per flavor; d2 isospin (B⁰ HFLAV, B⁺ = 1.076 × B⁰ ± 2 %).

**Decision (2026-11-26): a2, b1 + b4, c2, d2, AGREED.** The user added, and confirmed the same day: the
D(\*)τν correction uses the **SM** R(D), not the measured value; the correction of B → Dτν (B⁰ → D⁻τ⁺ν is
the signal, B⁺ → D̄⁰τ⁺ν its isospin partner) is applied **only in this background study** (the BBbar
model: comb and hadB), **never** to the signal in the signal region or in the final signal fit, whose
rate is the quantity measured; at B10 decide whether the comb part of B⁰ → D⁻τν should instead follow
the fitted R(D⁺). Reasons: (a) the only residual a single r_SL leaves is broad D\*\* + gap (same transfer
as each other, different from D, D\*, narrow D\*\*); (b) measured τ rates would put the tested R(D)
excess into the background (and partly count overlapping data twice); LHCb's R(D\*\*⁰₁,₂) is the only
measurement and covers the narrow states; (c) PDG per flavor averages overlapping Belle data and breaks
isospin, HFLAV is reproducible and is the basis of the Belle II recipes; (d) PDG's B⁺ D\*⁰ℓν rests on CLEO
and BaBar only (CL 3 %); isospin makes B⁰ and B⁺ fully correlated, which settles the B⁰/B⁺ correlation
left open in 4.2 (ρ = 1).

*Implemented (2026-11-26).* `scripts/tools/pdg_match.py`: two new exception actions, documented in
the module docstring and validated in `load_exceptions`: `override` (an external target replaces the
PDG c of a line; the PDG result stays visible: exact entries appended to `pdgids`, products in
`c_prod`) and `tau_ratio` (c = R × c_partner × BF_MC(partner) / BF_MC(line), σ_c = relative × c, optional
flag). Both act inside the block match, before the node pass, so remainders and closures use them.
`Samples/dec/pdg_exceptions.json`: 100 → 134 entries (+24 `override`, +12 `tau_ratio`; the two piece-2 (M2)
`isospin` entries of B⁰ → D₀\*⁻ℓν removed, replaced by overrides). Values (per light lepton): B⁰ D\*ℓν
4.90 ± 0.11 %, Dℓν 2.11 ± 0.05 %; B⁺ D̄\*⁰ℓν 5.272 ± 0.159 %, D̄⁰ℓν 2.270 ± 0.070 %; D\*\*ℓν B⁺ (B⁰) D₁
0.630 ± 0.045 (0.585 ± 0.043), D₂\* 0.318 ± 0.023 (0.296 ± 0.022), D₁′ 0.278 ± 0.044 (0.258 ± 0.041), D₀\*
0.126 ± 0.104 (0.117 ± 0.097) % (D₂\* divided by the decay file's D\*⁺π⁻ fraction 0.2669; D₀\* error × 3.3).
`python3 scripts/tools/pdg_match.py` rerun. Changed rows (B⁰/B⁺; anti-B rows follow):

| Lines | Final state | c before | c after |
|---|---|---|---|
| 366/390 | B⁰ → D\*⁻ℓν | 0.959 ± 0.023 (exact) | 0.959 ± 0.022 (override) |
| 367/391 | B⁰ → D⁻ℓν | 0.991 ± 0.028 | 0.986 ± 0.023 |
| 3998/4025 | B⁺ → D̄\*⁰ℓν | 1.007 ± 0.040 | 0.960 ± 0.029 |
| 3999/4026 | B⁺ → D̄⁰ℓν | 0.957 ± 0.026 | 0.983 ± 0.031 |
| 368/392, 4000/4027 | D₁ℓν | 0.946 / 0.881 (product) | 0.832 / 0.832 |
| 369/393, 4001/4028 | D₀\*ℓν | 0.346 / 0.346 (isospin / product) | 0.324 ± 0.267 / 0.324 ± 0.267 |
| 370/394, 4002/4029 | D₁′ℓν | 0.932 / 0.595 | 0.643 / 0.644 |
| 371/395, 4003/4030 | D₂\*ℓν | 0.842 / 1.066 | 0.853 / 0.854 |
| 418, 4056 | B → Dτν (`bkg_model_only`) | 1.126 / 1.115 (PDG) | 0.976 ± 0.146 / 0.973 ± 0.146 |
| 417, 4055 | B → D\*τν | 1.139 / 1.325 (PDG) | 0.944 ± 0.142 / 0.946 ± 0.142 |
| 420/4058 | D₁τν | 1 (no c) | 0.649 ± 0.195 / 0.698 ± 0.209 |
| 421/4059 | D₀\*τν | 1 | 0.072 / 0.078 (± 50 %) |
| 422/4060 | D₁′τν | 1 | 0.065 / 0.069 (± 50 %) |
| 423/4061 | D₂\*τν | 1 | 0.150 / 0.161 (± 30 %) |
| 379/403, 4011/4038 | Dπ⁺π⁻ℓν remainder lines (gap, 4.7) | 2.05 / 3.08 | 2.64 / 3.33 |

D\*\*τν total per flavor: 0.66 % → 0.135 % (B⁰), 0.144 % (B⁺). Node closures that moved: the PDG τ
entries now pull −3.1σ (S042.390 B⁰ D\*τν) and −2.6σ (S041.499 B⁺), −0.65σ and −0.39σ for Dτν (expected:
SM against measured); B⁰ → D̄\*⁰π⁻ℓν (S042.312) +5.7 → +1.8σ, B⁺ → D\*⁻π⁺ℓν (S041.419) +4.3 → +3.5σ, B⁺ →
D⁻π⁺ℓν (S041.418) −1.6 → −3.5σ, B⁰ → D̄⁰π⁻ℓν (S042.311) −3.5 → −3.7σ (the D(\*)πℓν totals, piece-2 point M2, for 4.7);
S041.145 +1.0σ, S041.146 −1.2σ (PDG per flavor against isospin). Comb + hadB yield, first order: CC-comb
−2.70 % (τ −1.86, D\*\*ℓν −0.67, D(\*)ℓν −0.23, gap remainders +0.05), SR −2.91 %, WC-comb −4.06 %; transfers
CC-comb → SR −0.21 %, CC-comb → WC-comb −1.36 %. Light-lepton b → c semileptonic sums now B⁰ 9.25 %, B⁺ 9.98 % (gap room
for 4.7). Tests: `test_real_semileptonic` rewritten for 4.6 (overrides, ratios, `bkg_model_only`);
`test_real_coverage` (new `how` values and flags, class shares), `test_isospin`, `test_csv_round_trip`,
`test_d1_sub_decay_45` and `test_real_review_fixes` updated; 38 and 15 tests pass.

**Rule for the analysis code (2026-11-26):** rows flagged `bkg_model_only` (B → Dτν and conjugates)
are corrected in the BBbar model only; the signal component of the SR fit never uses their c.

## 11. Point 4.7: semileptonic gap modes

*Discussion record, opened 2026-11-26.*

*Context.* The measured inclusive B → X_cℓν rate exceeds the sum of the measured exclusive modes (D, D\*,
D\*\*) by about 2 % of B decays per flavor: the "gap". Generic MC fills it with unmeasured decays: in our
decay file non-resonant D(\*)πℓν (Goity–Roberts), D(\*)ππℓν and D(\*)ηℓν (phase space). In our samples
these lines are 4.5 % (CC-comb), 3.3 % (SR), 8.1 % (WC-comb) of the comb + hadB yield, 80 % of it on the comb ℓ side.
Belle II analyses fill the gap with D(\*)ππℓν and D(\*)ηℓν produced through a broad D\*\* (D₁′ or D₀\*),
with dedicated MC samples. Until the Belle II xwiki page is available, the user takes the R(D\*) note
(BELLE2-NOTE-PH-2025-031 v4.2, Sec. 3.2.3, Tables 5–7) as the recommendation (decided 2026-11-26). 4.6
left the prior of r_broad+gap (broad D\*\* + gap) to this point. Four questions: (a) the rates of the gap
lines, (b) the r_broad+gap prior, (c) composition nuisances and the τ gap, (d) the kinematics (phase
space against D\*\*-mediated).

*Facts (2026-11-26; three readers, each checked by a second; scripts in the session scratchpad `p47/`).*

The recommendation (R(D\*) note, per light lepton, %): B⁰ Dππ 0.07 ± 0.08, D\*ππ 0.20 ± 0.10, Dη 0.86 ± 0.19,
D\*η 0.86 ± 0.19; B⁺ 0.07 ± 0.09, 0.22 ± 0.10, 0.90 ± 0.20, 0.90 ± 0.20; all through D₁′/D₀\* (D(\*)ππ 50/50,
D\*η via D₁′, Dη via D₀\*). Non-resonant D(\*)πℓν is not mentioned; the note's budget (inclusive 10.27 /
10.99 = D + D\* + D\*\* + gap) leaves it no room, so it implies 0 (the SLME MC16rd values set it to 0
explicitly). D_s(\*)Kℓν is outside the gap (excluded from the inclusive) and keeps its PDG c. τ gap: R(X_c)
× inclusive − exclusive τ = 0.322 ± 0.076 (B⁰), 0.334 ± 0.082 (B⁺), cocktail 1/8 Dππ, 3/8 D\*ππ, 3/8 D\*η,
1/8 Dη (Table 7; its f and luminosity columns contradict each other, so the cocktail actually used is
uncertain). Prior widths: Table 6 errors (22 % on D(\*)η); 50 % proposed by the authors (Q84); 100 % asked by
the reviewer and used by the SLME for MC16rd (D(\*)ηℓν note: 0.88 ± 0.88, 0.92 ± 0.92). The note's D/D\*/D\*\*
values equal our 4.6 HFLAV values within 0.015 % in total, so its gap applies on top of 4.6 unchanged.

Per line (B⁰ / B⁺; decay-file BF → recommended, implied c; one c per category over the decay file's charge
split):

| Category | B⁰ lines | current BF | recommended | c | B⁺ lines | current BF | recommended | c |
|---|---|---|---|---|---|---|---|---|
| D(\*)π non-res. | 374–377 (398–401) | 0.276 | 0 | 0 | 4006–4009 (4033–4036) | 0.300 | 0 | 0 |
| Dππ | 379–381 (403–405) | 0.083 | 0.07 | 1.43 | 4011–4013 (4038–4040) | 0.107 | 0.07 | 1.32 |
| D\*ππ | 383–385 (407–409) | 0.191 | 0.20 | 0.82 | 4015–4017 (4042–4044) | 0.220 | 0.22 | 0.84 |
| Dη | 387 (411) | 0.217 | 0.86 | 3.96 | 4022 (4049) | 0.201 | 0.90 | 4.48 |
| D\*η | 388 (412) | 0.217 | 0.86 | 3.96 | 4023 (4050) | 0.201 | 0.90 | 4.48 |
| gap total | | 0.984 | 1.99 | | | 1.088 (incl. D_sK) | 2.15 | |

Variant A′: keep the PDG-measured π⁺π⁻ lines at their PDG c (379/403 2.64, 383/407 0.49, 4011/4038 3.33,
4015/4042 0.62) and fill only the rest of each category; it changes the yields by ≤ 0.03 % and keeps every
D(\*)ππℓν closure at 0σ (the common-c split gives −1.1 to +1.5σ, −2.4σ for B⁺ D̄⁰π⁺π⁻).

Consistency: semileptonic b → c sum per lepton now 9.25 % (B⁰), 9.98 % (B⁺); with the recommendation 10.26 /
10.98 % (PDG 2026 inclusive 10.08 ± 0.37, 10.79 ± 0.37: +0.5σ, +0.7σ). With D(\*)π non-resonant at 0 the
measured Dπℓν totals pull: B⁰ → D̄⁰π⁻ℓν (S042.311, 0.364 ± 0.021 %) MC 0.196 % and B⁺ → D⁻π⁺ℓν (S041.418)
0.211 %, −8σ with the PDG errors only, about −2.4σ with the D₀\* uncertainty (c 0.32 ± 0.27) included (now
about −1.1σ); the D\*πℓν totals become −1.5σ and −0.1σ. Closing the Dπ totals through D₀\* would need 0.37 %,
5.6 times the Belle B⁰ limit (S042.418); the missing Dπℓν (0.25 % over both charge modes) can only be
non-resonant or broad Dπ, or part of the gap.

Effect in our samples (first order, comb + hadB): the recommendation as c only: CC-comb +4.9 %, SR +3.6 %, WC-comb
+8.1 % (D(\*)η × 4: +6.2 / +4.6 / +10.7 %; D(\*)π → 0: −1.2 / −1.0 / −2.5 %); transfers CC-comb → SR −1.3 %, CC-comb → WC-comb
+3.1 %. Gap leverage afterwards 8.9 / 6.6 / 14.9 %. With r_broad+gap refitted in CC-comb, a common change of
the gap leaves 0 in the SR and ≤ 0.12 % in WC-comb; left to its prior, each 25 % of gap uncertainty moves CC-comb → SR
by 0.57 %. The prior implied by the gap width: 0.22 (Table 6 errors), 0.43 (50 %), 0.86 (100 %).
Composition changes that a common r_broad+gap does not absorb (SR residual / WC-comb residual after the CC-comb refit):
D-type against D\*-type within the gap (50 %): −0.17 / +0.58 % (B⁰ Dη, D⁻ directly, against D\*η, D⁻ only
through D\*⁻); D(\*)π non-resonant from 0 to the PDG remainder (about 0.3 %, rate-conserving): +0.14 / +0.41 %;
η against ππ (50 % of η moved): −0.07 / +0.24 %. τ gap carried by the broad D\*\*τν lines (D₀\*τ 1/4, D₁′τ
3/4: c 421 0.072 → 0.692, 422 0.064 → 1.272, 4059 0.078 → 0.719, 4060 0.069 → 1.320): yields +0.6 / +0.7 /
+0.9 %, transfers +0.09 / +0.26 %; leaving it out leaves 0.23 % in the SR. The carriers' D± content differs
from the cocktail's (D side only).

Kinematics: release 08 has only phase-space gap lines (the D₀\*, D₁′ tables have no η or ππ channel). The
resonant model changes efficiencies by +40–80 % for D(\*)ππ and +11–19 % for D(\*)η at preselection (R(X)
note Table 5.2), the q² > 4 GeV² loss 3 % against 15 % (D(\*)ηℓν note), M_X peak 2.1–2.2 against 2.6 GeV; the
D(\*)η resonant model lives entirely in the broad Breit–Wigner tail (thresholds 2.41–2.56 GeV above the
poles), so it depends on the lineshape treatment. *Correction (2026-12-01, model-code point M3,
`docs/B1_MODEL_CODE_REVIEW.md`):* the two quotes in the middle of this sentence are not true-level
kinematics. A generator-level toy of both models (release-08 phase space, and the dedicated files as EvtGen
generates them) gives a true M_X median of 2.54 / 2.76 GeV (resonant Dη / D\*η, peaking at threshold) and
2.42–2.46 GeV (resonant D(\*)ππ) against 3.20 / 3.30 and 3.64–3.71 GeV for phase space, i.e. a shift of
0.5–0.6 GeV (η) and 1.2 GeV (ππ); the note's 2.1–2.2 against 2.6 GeV must be a reconstructed (tag-side)
M_X or a mode mixture. The fraction with q² > 4 GeV² is larger in the resonant model (Dη 12 against 9 %,
D(\*)ππ 16–18 against 2–3 %), so "3 % against 15 %" can only be read as phase space 3 % against resonant
15 % (D(\*)ππ). The private notes could not be checked; the conclusion of this point is unchanged. The SLME MC16rd dedicated samples exist only as FEI-skimmed
uDSTs (skim 11180500), not usable for this analysis without the unskimmed mdst; no MC16rd τ-gap samples
exist. Our ntuples identify gap B decays by truth (ancestor-B daughter lists), so phase-space gap events can be
removed, but they store no true kinematics of the comb B (B0_mcMomTransfer2 is the true q² of the
candidate's own B only, 0 for comb); a proxy reweighting in reconstructed p\*_ℓ, p\*_D with generator-level
maps is possible now, a proper one needs the ancestor-B daughter four-vectors at the next reprocessing.
Extra evidence on the size: the R(X) data pull the gap down by about 10 %; R(D(\*)) fits see little
D(\*)ηℓν; the D(\*)ηℓν analysis expects limits of 7–8·10⁻⁴ per mode against the 0.86 % assumed.

*New inputs (user, 2026-11-26): the Belle II xwiki page, its "Latest Update" slides, and the dedicated
decay files.*

- **xwiki "Correction of BF(B to Xc l ν) in generic MC"** (Physics SLMissing / MC Samples WG1; printed by
  the user; last modified by R. van Tonder on 2026-11-17). Latest table "HFLAV 2023, computed by M. Prim",
  per light lepton, B± / B⁰: D 2.27 / 2.11 %, D\* 5.27 / 4.90 %, D₁ 0.64 ± 0.10 / 0.59 ± 0.10, D₀\* 0.08 ± 0.04 /
  0.08 ± 0.03, D₁′ 0.28 / 0.26 ± 0.04, D₂\* 0.32 / 0.30 ± 0.03, Dππ 0.07 ± 0.09 / 0.07 ± 0.08, D\*ππ 0.22 / 0.20 ±
  0.10, D_sK 0.030 ± 0.013, D_s\*K 0.029 ± 0.019, **Dη = D\*η 0.92 ± 0.15 / 0.88 ± 0.14 %**, X_c 11.05 ± 0.16 /
  10.27 ± 0.15 %. This equals the D(\*)ηℓν note's Table 4.4 (which quotes ±100 % on D(\*)η) and differs from the
  R(D\*) note in D₀\* (0.08 against 0.12) and hence D(\*)η (0.88 against 0.86). The page text: non-resonant
  D(\*)πℓν "not much space … it is recommended to mask these kinds of decays and instead fill the gap with
  alternative possible candidate modes like D(\*)η … As this is purely a guess … these modes are assigned a
  100 % uncertainty"; the room for non-resonant D(\*)π is quoted as B(D\*\*(→ Dπ)ℓν) − B(Dπℓν) = (0.03 ± 0.09) %
  and (−0.11 ± 0.11) % for D\*π, computed with the HFLAV 2018/2021 D₀\* (0.42 / 0.39 %). With the HFLAV 2023 D₀\*
  (0.08 %) the same subtraction leaves about 0.19 % (B⁰ → D̄⁰π⁻ℓν, charged-pion mode): the argument for zero
  predates the D₀\* update, while the 2023 table keeps zero.
- **"Update of b → c ℓν MC Branching Fractions & Gap Model"** (M. Prim, indico 12225, GapUpdate.pdf):
  HFLAV 2021 → 2023 changes (B⁰ Dℓν 2.24 → 2.11, D\*ℓν 5.11 → 4.90; D₀\* product 0.280 → 0.084); plan for the
  generic decay file: HFLAV 2023 values, Goity–Roberts D(\*)πℓν set to 0 ("compatible with zero, epsilon BR
  absorbed into gap"), gap through intermediate resonances (`D_0*-gap → D⁻η`, `D'_1-gap → D\*⁻η` aliases,
  LLSW), D(\*)ππ possibly via D(\*)(2S); a 25/75 split of Dη : D\*η (spin counting) was considered and taken out
  "for easier comparison". Preliminary; not in our release 08.
- **Dedicated decay files** (basf2 main, `decfiles/dec`, checked 2026-11-26, commit 7bae88bf): 1196700001/02
  (B⁰ → D₁′⁻ℓν, D₁′ → Dππ / D\*ππ), 1196700003/04 (D₀\*), 1196708000 (D₁′ → D\*⁻η), 1196708001 (D₀\* → D⁻η),
  B⁺ 12967000xx likewise: LLSW 0.68 −0.2 0.3 (as our broad D\*\* lines), e and μ 50/50, D(\*)ππ charge split
  3 : 2 : 2 (D⁻π⁺π⁻ : D̄⁰π⁻π⁰ : D⁻π⁰π⁰, the same as our decay file), one B decays to the gap mode and the other
  generically (VSS_BMIX "B0sig anti-B0sig B0 anti-B0", the Belle II signal convention; B⁺ 0.5 B⁻sig B⁺ + 0.5 B⁻
  B⁺sig). τ-gap files 1196300001/04, 1196308000/01 the same with τ. So the samples are gap ⊗ generic, suitable
  in principle for comb; MC16rd versions exist only FEI-skimmed (4.7 facts above).
- Measured Dπℓν totals cannot be fed by the gap modes: D(\*)η final states contain the η decay products and do
  not appear in an exclusive B → D̄⁰π⁻ℓν measurement (missing mass ≈ 0, no extra particles).

*Revised options after the new inputs (presented 2026-11-26).* (a) rates from the xwiki table (non-resonant
D(\*)π = 0, D(\*)η 0.88 / 0.92 %, D(\*)ππ to the totals keeping the PDG-measured π⁺π⁻ lines), D₀\*ℓν aligned to
0.08 %; (b) r_broad+gap prior 1.0 ± 0.86 lognormal; (c) composition nuisances D/D\*, non-resonant D(\*)π, η/ππ;
no τ gap (the user: a minor effect, absorbed by the other parameters; the simplest treatment first);
(d) rates only plus a shape nuisance, with the follow-ups.

**Decision (2026-11-26): the revised proposal, AGREED.** Reasons: it follows the official Belle II
recommendation; the one place where it conflicts with measurements (non-resonant D(\*)πℓν, see the new-inputs
paragraph) is covered by a nuisance and raised with SLME by the user (note for the working group:
`docs/SLME_NONRESONANT_DPILNU_NOTE.md`, added to the repository on 2026-11-26; a PDF copy is with the user); the r_broad+gap prior follows the 100 % the xwiki text assigns
to the gap modes and costs nothing if the CC-comb and WC-comb constrain the parameter (to be checked by the Fisher
run of B4); the τ gap is small and broad.

*Implemented (2026-11-26).* `scripts/tools/pdg_match.py`: `override` accepts value 0 (masking a line).
`Samples/dec/pdg_exceptions.json` 134 → 166 entries: +40 `override` (non-resonant D(\*)π 16 lines at 0,
D(\*)η 8 lines, D(\*)ππ π⁰ lines 16), the 8 piece-2 (M2) `force_class` entries of the non-resonant lines removed, the two
D₀\*ℓν overrides changed to 0.08 ± 0.10 %. Each reason names the xwiki table. Changed rows (e lines shown; μ
lines and anti-B rows the same):

| Lines | Final state | c before | c after |
|---|---|---|---|
| 374–377, 4006–4009 | non-resonant D(\*)πℓν | 1 (± 1 or none) | 0 (masked) |
| 387, 388 | B⁰ → D⁻ηℓν, D\*⁻ηℓν | 1 | 4.055 ± 4.055 |
| 4022, 4023 | B⁺ → D̄⁰ηℓν, D̄\*⁰ηℓν | 1 | 4.577 ± 4.577 |
| 380, 381 | B⁰ → D̄⁰π⁻π⁰ℓν, D⁻π⁰π⁰ℓν | 1 | 0.523 ± 0.598 |
| 384, 385 | B⁰ → D̄\*⁰π⁻π⁰ℓν, D\*⁻π⁰π⁰ℓν | 1 | 1.064 ± 0.532 |
| 4012, 4013 | B⁺ → D⁻π⁺π⁰ℓν, D̄⁰π⁰π⁰ℓν | 1 | 0 ± 3.0 (the measured π⁺π⁻ line already fills 0.07 %) |
| 4016, 4017 | B⁺ → D\*⁻π⁺π⁰ℓν, D̄\*⁰π⁰π⁰ℓν | 1 | 1.000 ± 0.455 |
| 369, 4001 | D₀\*ℓν | 0.324 / 0.324 | 0.221 / 0.206 (± 0.276 / 0.257) |
| 421, 4059 | D₀\*τν (ratio follows) | 0.072 / 0.078 | 0.049 / 0.049 |

Semileptonic b → c sums per light lepton: B⁰ 10.26 %, B⁺ 11.04 % (xwiki 10.27, 11.05). Node closures: B⁰ →
D̄⁰π⁻ℓν (S042.311) −3.7 → −9.4σ and B⁺ → D⁻π⁺ℓν (S041.418) −3.5 → −9.9σ (PDG errors only; the known tension of
the recommendation), B⁰ → D̄\*⁰π⁻ℓν +1.8 → −1.5σ, B⁺ → D\*⁻π⁺ℓν +3.5 → −0.1σ. Comb + hadB yield, first order:
CC-comb +4.6 % (D(\*)η +6.0, non-resonant D(\*)π −1.2, D₀\* −0.2), SR +3.3 %, WC-comb +7.5 %; transfers CC-comb → SR −1.3 %,
CC-comb → WC-comb +2.9 %. Tests: `test_real_semileptonic` (masked lines, D(\*)η, D(\*)ππ split, inclusive closure) and
`test_real_coverage` (c = 0 from overrides, class shares) updated; 38 and 15 tests pass.

Note for the toys (4.1, 4.2): the gap lines' rate uncertainty is carried by r_broad+gap and the composition
nuisances; their σ_c is documented in the table but not drawn again in the toys.

## 12. Point 4.8: form-factor reweighting (HAMMER)

*Discussion record, opened 2026-11-26.*

*Context.* Points 4.1–4.7 change only the **rates** of decay-file lines. A semileptonic line also has a
**shape**: the form factors (FF) of its EvtGen model set the q², lepton-momentum and D-momentum spectra,
and therefore how much of the line falls into each BDT region and into the fit variable p_D_l. Belle II
analyses replace the generator FFs with fitted ones by per-event weights from HAMMER (BLPRXP for D(\*)ℓν and
D(\*)τν, BLR for D\*\*), and carry the FF uncertainties as eigen-NPs. HAMMER weights keep each mode's total
rate (shape only), so in our model an FF change acts through Δε/ε × share on the yields and through the
difference between regions on the transfers CC-comb → SR and CC-comb → WC-comb. The question of this point: is the FF
correction part of the BBbar model (a parameter or nominal weight here), a global correction applied to
all semileptonic components, or deferred.

*Facts (2026-11-26; three readers, each checked by a second; scripts in the session scratchpad `p48/`).*

Generator models (release 08; anti-B and B⁻ blocks identical; the dedicated signal and D\*\* dec files carry
the same models and parameters; equal string for string to Table 4.6 of the D(\*)ηℓν note):

| Mode | B⁰ lines | B⁺ lines | Model and parameters | Target in Belle II notes |
|---|---|---|---|---|
| D ℓν | 367, 391 | 3999, 4026 | BGL 0.0126 −0.094 0.34 −0.1 / 0.0115 −0.057 0.12 0.4 (Glattauer, arXiv:1510.03657) | BLPRXP |
| D\* ℓν | 366, 390 | 3998, 4025 | BGL 0.02596 −0.06049 0.01311 0.01713 0.00753 −0.09346 (arXiv:2008.09341) | BLPRXP |
| D τν (our signal), D\* τν | 418, 417 | 4056, 4055 | HQET3 = CLN, HFLAV 2016 (1.0541 1.128 1.0; 0.912 1.205 1.15 1.404 0.854) | BLPRXP |
| D₁, D₂\* ℓν/τν | 368, 371, 392, 395, 420, 423 | 4000, 4003, 4027, 4030, 4058, 4061 | LLSW 0.71 −1.6 −0.5 2.9 (BL 2017 Approx. C) | BLR (narrow, 4 NPs) |
| D₀\*, D₁′ ℓν/τν | 369, 370, 393, 394, 421, 422 | 4001, 4002, 4028, 4029, 4059, 4060 | LLSW 0.68 −0.2 0.3 (BL 2017 Approx. C) | BLR (broad, 3 NPs) + MCAmbulance lineshape |
| non-resonant D(\*)π ℓν | 374–377, 398–401 | 4006–4009, 4033–4036 | GOITY_ROBERTS (masked since 4.7) | none |
| D(\*)ππ, D(\*)η, D_s(\*)K ℓν | 379–388, 403–412 | 4011–4023, 4038–4050 | PHSP | none (replace by D\*\*-mediated, 4.7 (d)) |

- **Targets** (checked against the papers): BLPRXP = Bernlochner, Ligeti, Papucci, Prim, Robinson, Xiong,
  PRD 106, 096015 (2022), **arXiv:2206.11281** (2206.11282 is their Λ_b paper), Table VII: 9 parameters →
  9 eigen-NPs, one set for D, D\*, ℓ and τ; R(D) = 0.288(4), R(D\*) = 0.249(1). BLR = arXiv:1711.03110
  Table V: narrow 0.70 ± 0.07, −1.6 ± 0.2, −0.5 ± 0.3, 2.9 ± 1.4 (generator 0.71, …, 2.9 ± 1.6: no central
  change); broad 0.70 ± 0.21, **+0.2 ± 1.4, 0.6 ± 0.3** (generator 0.68, −0.2, 0.3: ζ′ changes sign, ζ₁ doubles).
- **Practice.** D(\*)ηℓν note (MC16rd): HAMMER v1.4.1, NPs FF_BLPRXP_combined (9), FF_BLR_narrow_combined (4),
  FF_BLR_broad_bkg (3), FF_BLR_broad_signal (3); eigen-decomposition from HAMMER; MCAmbulance without
  systematic. R(X) note: ±1.5σ for broad D\*\* and gap, plus the generator → BLPRXP difference as an extra
  uncertainty.
- **Sizes in the notes.** R(D\*) note Table 44 (MC15rd, a different D\* BGL generator set): D(\*) FF 0.14 %,
  D(\*\*) FF 1.3 % of R(D\*). D(\*)ηℓν note Table 6.6: b → c FF 0.21–0.45 %; FF of the signal D\*\* 5.3–7.2 %
  (dominant). R(X) note Tab. 7.3: FF total 7.9 % (D\*ℓν model difference 4.6 %, broad D\*\* 2.5 %, gap 1.8 %), an
  inclusive lepton-spectrum analysis.
- **HAMMER availability.** Hammer 1.4.1 (C++ and Python) is in the basf2 externals v02-04-01 pinned by
  light-2609-luna; basf2 has no HAMMER module (offline reweighting). Not installed in this container.
- **Our code.** No FF reweighting anywhere (grep for hammer, BLPR, BGL, CLN, LLSW: only the decay-table
  parser). The BBbar model weights are per-line rates only; the SR fit (`fitting.py`) has normfactor,
  normsys and staterror, no shape modifier.
- **Truth in our ntuples.** No true four-vector of any particle. Own B: `B0_mcMomTransfer2` = true q²
  (basf2 Variables.cc: p_B − daughters with |PDG| > 16, PHOTOS photons counted in X); 0 exactly for comb (B0
  matched to Υ(4S)). `B0_mcDaughter_0_M` is the true mass of the matched reconstructed D (daughterMCInvariantMass),
  not M_X. Other B: only the unsigned daughter-PDG lists (7 slots), which identify the mode but give no kinematics.
- **What can be reweighted now.** Own-B D ℓν: practically exactly from q² (P → Pℓν, massless lepton). Own-B
  D τν, D\* ℓν/τν, narrow D\*\*: only the q² marginal (helicity angles and τ kinematics missing). Own-B broad D\*\*:
  not possible (M_X missing; `mcDaughter(0, M)` would give it at the next reprocessing). **Comb (the BBbar
  model) and the tag side: not possible**; only a proxy E[w | reconstructed p\*_ℓ or p\*_D, mode] from
  generator-level maps, the same proxy as 4.7 (d).
- **Size estimate for the BBbar model** (helicity-amplitude calculation for D\*ℓν in the Υ(4S) frame; the
  decay-file BGL gives physical FFs, h_A1(1) = 0.86–0.91, R1(1) = 1.18–1.29): moving to data-driven CLN fits
  (proxy for BLPRXP, which needs HAMMER) changes the fraction of leptons above p\*_ℓ = 0.8–1.2 GeV by
  +0.5 to +1.4 % (HFLAV 2019) or +1 to +3 % (HFLAV 2016); D ℓν ≤ 0.25 %. With the shares of 4.6: yields
  0.1–0.3 % (CC-comb, SR), 0.2–0.6 % (WC-comb); transfers CC-comb → SR ≈ 0.1–0.3 %, CC-comb → WC-comb ≈ 0.2–0.6 % (up to ≈ 1 % if the
  HFLAV 2023 BGL fits, whose convention could not be reproduced, are right: an uncertainty of a factor 2–3
  until HAMMER is run). Broad D\*\*, leading-order proxy: target central shift ≈ −1 % on the lepton fraction,
  ±1.5σ up to ≈ 10 %; × share 1.3–3.5 % → 0.05–0.2 %, mostly absorbed by r_broad+gap. D(\*)τν CLN → BLPRXP:
  < 0.1 %. Compare 4.6 (0.2–1.4 %) and 4.7 (1.3–2.9 %, and the phase-space gap kinematics, ε +11 to +80 %):
  **FF effects are subleading**, comparable to the 4.6 items.

*Inputs from the user (2026-11-27) and the checks they led to.* The first version of this point
(2026-11-26) listed four "abnormal findings" and options built on them. The user added: (1) HAMMER is
usually applied to signal; the working group asks for it on the signal templates in the SR, after the
BBbar/K_L study, which should hand over global weights (PDG corrections and other confident ones);
(2) the pyhf workspace is preliminary, so a missing modifier is a to-do item, not an anomaly; (3) the
MCAmbulance widths and the variables it needs (the working group recommends MCAmbulance for D\*\*ℓν);
(4) whether `B0_mcDaughter_0_M` equals `mcDaughter(0, M)`. Three checks, each re-checked by a second
reader (scratchpad `p48/`, `r08src/`):

- **HAMMER in practice.** (iii) Signal: standard. (i) Own-B normalization and backgrounds: every source
  reweights them and gives them their own FF NPs: R(D\*) note Table 32 (D(\*)ℓν/τν → BLPRXP, all D\*\* → BLR;
  "D(\*\*) FF", 4 NPs, 1.3 % on R(D\*), larger than the D(\*) FF 0.14 %); D(\*)ηℓν note (FF_BLR_broad_bkg and
  FF_BLR_narrow_combined for the background D\*\*, decorrelated from the signal D\*\*); R(X) note Table 6.4;
  Belle II 2401.02840 and 2504.11220; Belle 1507.03233 and 1904.08794 (ISGW → LLSW). (ii) The other B
  (comb, tag side): no Belle II note or paper says it applies HAMMER there; the generic BBbar background is
  handled with free normalizations from sidebands and empirical reweightings (R(X) "BB background
  reweighting" in (p_ℓ, M_X); the R(D\*) note's sideband reweighting, later dropped). Two softer precedents:
  Belle 1507.03233 applies its D\*\* and D(\*)ℓν FF weights to "the background MC", defined as the generic
  b → c sample; the R(D\*) note's gap section notes that truth-level changes to one B also move the BBbar
  template. So the user's view holds for comb; own-B backgrounds are reweighted like the signal.
- **MCAmbulance** (github.com/Herren/MCAmbulance, HEAD 70dd2da of 2026-09-15; Herren and van Tonder,
  arXiv:2602.18378). The README (line 9) says the masses and widths are the basf2 evt.pdl defaults and
  links the file on `main`. The numbers in `defaults.py` are those of **release-09** (D₀\* 2349/221 and
  2300/274 MeV, equal to our rel08; D₁′ 2427/314 MeV), not of `main` (D₀\* 2343/229, D₁′ 2412/314) and not of
  rel08 (D₁′ 2427/**384** MeV; `Samples/dec/evt_rel08.pdl` is byte-identical to basf2 release-08-00-00).
  For the two-body channels in our file (D₀\* → Dπ, D₁′ → D\*π) the lineshape cancels per event and the
  configured mass and width enter only a global constant (`semileptonic.py` 110–122): the weight shape in
  m is unchanged and the D₁′ℓν weights come out **0.960 (e, μ) / 0.981 (τ) times** the right ones (B⁰ and
  B⁺); D₀\* is exact (ratio 1.00000). It vanishes if the D₁′ℓν weights are renormalized or `m_nom`/`g_nom` set
  to the rel08 values. The correction itself is large: B⁰ D₁′eν ⟨m⟩ 2.567 → 2.447 GeV, fraction above
  2.8 GeV 18 % → 5 %; weights 2.05 at m = 2.2 GeV to 0.07 at 3.5 GeV (D₁′μ). Per event it needs: the true
  D\*\* mass (the MCParticle mass, not rebuilt from daughters, because of PHOTOS), the B charge, the D\*\* type
  (D₀\* or D₁′) and the lepton flavor (τ itself for τ modes); no q², no FF parameters (its LLSW defaults
  0.68 −0.2 0.3 equal our lines 369/370). Not covered: narrow D₁, D₂\* (paper: 2–5 % q² effects, 10–20 % at low
  q² for τ), PHSP and Goity–Roberts lines; hadronic B → D\*\*X decays (lines 623–624, 737–742, 4182–4183,
  4316–4321) must not be reweighted, so a lepton sibling is required. EvtGen mass range (from the
  cms-externals EvtGen mirror, not the rel08 build): upper edge M + 15Γ, `max_Dm` sets only the lower edge,
  so our broad lineshapes are not truncated (the earlier open question is closed).
- **`B0_mcDaughter_0_M`** (basf2 release-08-00-00 and 08-02-06 sources, identical; user agreed 2026-11-27):
  `daughterMCInvariantMass(0)` is the mass of the MC match of the reconstructed daughter 0 (the D⁻), while
  `mcDaughter(0, M)` is the generator mass of the first MC daughter of the B's match (the D\*\* in D\*\*ℓν, a B
  in comb). They agree for signal and D⁻ℓν, not for D\*\* or comb. The alias name suggests otherwise because
  its siblings `mcDaughter_0_PDG`, `mcDaughter_1_PDG` do use the MC daughters. `mcDaughter(0, M)` and
  `mcDaughter(0, InvM)` are the same (an MC-built particle has no daughters).

*Revised reading of the first-version findings.* (1) Signal (CLN, line 418) and normalization (BGL, 367/391)
FF families differ: not an anomaly; it is what the planned HAMMER reweighting of the SR templates to BLPRXP
removes (to-do below). (2) Workspace modifiers: to-do items (below). (3) MCAmbulance width: a constant −4 %
(e, μ) / −2 % (τ) on D₁′ℓν weights only, removed by renormalizing; worth one question to the developer
(release-09 numbers while the README links `main`), not a blocker. (4) The reprocessing list: still
needed, now with the MCAmbulance inputs (`docs/NEXT_REPROCESSING.md`, 2026-11-27 item).

*To-do for the SR fit (B10; development items, not anomalies).*
- HAMMER on the signal and own-B templates: D⁻τν (signal), D⁻ℓν (normalization), D\*τν, D\*ℓν → BLPRXP
  (9 eigen-NPs, one set for ℓ and τ); D\*\*ℓν/τν → BLR (narrow 4, broad 3 NPs); MCAmbulance on D₀\*/D₁′ℓν/τν. The
  same weights on the own-B components in CC-comb and WC-comb, and (decision below) on every semileptonic decay of the
  other B once its truth is stored: one global weight set, event weight = product over the two B.
- Workspace: normfactor or prior for D\*\*ℓν and the gap (now staterror only in μ, absent in e), FF eigen-NPs
  as histosys, the BBbar eigen-NPs of 4.1, the `bkg_model_only` rule for Dτν.
- Truth needed for own-B HAMMER on D\*, D\*\* and τ modes (angles, τ daughters): see the reprocessing list.

*Revised options (2026-11-27).* All three keep the split: HAMMER and MCAmbulance on own-B components are the
global SR step (to-do above); this point only decides what the BBbar model does for comb.
(a) No FF or lineshape weights for comb in the BBbar model. Comb FF effects (estimated 0.1–0.6 % on the
transfers, broad D\*\* mostly inside r_broad+gap) are covered by r_SL, r_broad+gap and the kinematic tuning;
the size estimate is recorded and checked in B4 (Fisher run). At the next reprocessing store the
MCAmbulance inputs for both B mesons, so MCAmbulance (the working-group recommendation for D\*\*ℓν) can then
also be applied to comb D\*\*ℓν, and a comb HAMMER cross-check becomes possible if the four-vectors are stored.
(b) As (a), plus explicit shape-only nuisances for comb FF now (proxy maps in reconstructed p\*_ℓ, p\*_D).
(c) As (a), but no truth for the other B at the next reprocessing (own-B inputs only).
Recommendation: (a). Reasons: no precedent for HAMMER on the other B; the effect is subleading next to
4.6/4.7; (b) adds parameters for an effect below the existing priors, against the "simplest first" rule of
4.7; MCAmbulance's correction on broad D\*\* is large in m (above), so the cheap event-level inputs are worth
storing for comb as well.

*Question from the user (2026-11-27): why HAMMER on the signal B and not on the tag B, when both feed comb?*
Analyses reweight the signal-side B because its templates (signal, normalization, own-B D\*\*ℓν) are
separated by their FF-dependent shapes, so an FF error moves R(D) at first order. The other B is skipped for
practical reasons, not physics: with hadronic FEI the tag B is hadronic (no FF); a semileptonic other B
appears only in misreconstructed background, where its kinematics are diluted by random pairing and
selection and absorbed by free normalizations or empirical reweightings; and its truth decay tree is
rarely stored. In our untagged analysis argument 2 does not hold and 3 only partly: the comb lepton comes
from the other B's semileptonic decay in 38 / 34 / 76 % of comb (CC-comb / SR / WC-comb) and |p\*_ℓ| enters p_D_l.
What keeps the effect small now is its size (lepton fraction above 0.8–1.2 GeV moves by 0.5–1.4 % between
realistic D\*ℓν FF sets). The consistent rule is therefore to weight every semileptonic decay of the event.

**Decision (2026-11-27): option (a), sharpened as above, AGREED.** Reasons: an FF or lineshape weight is a
property of the decay, so the target is one global set of weights for both B mesons; until the truth of
the other B is stored the comb effect is subleading and inside the existing priors; adding comb FF
nuisances now (b) would add parameters below the existing priors; storing the truth for both B (not
only the own B, (c)) is cheap and lets the SR HAMMER step reweight comb consistently. Nothing to implement
in piece 4. Follow-ups: the to-do list above (B10), the reprocessing items, the B4 size check.

## 13. Decision table in full (2026-11-27)

*The decision table as it stood at the end of piece 4 (old section 1), with the full decision text and current values; step and section names updated.*

| # | Point | Status | Decision and current values |
|---|---|---|---|
| 4.1 | How the corrections enter: event weights, prior widths, or both; the total B rate (unitarity); starting values of N₂, r_s (open from piece 3, point 3.2) | AGREED (2026-11-24), [section 5](#5-point-41-how-the-corrections-enter) | (a1) every c is applied as a nominal event weight in all samples (CC-comb, WC-comb, SR); (b3) the σ_c are not free in the tuning: toys of all c (with the 4.2 correlations) are propagated through the linearized tuning into the SR prediction, and the resulting covariance enters the SR prior as a few eigen-NPs (to be shared with the SR physics templates at B10); a Fisher run with the leading ~20–50 BFs as constrained NPs is a diagnostic in step B4; (c1) no unitarity rescaling: N₁, N₂ are absolute rate scales, N₁ free; the fitted N₁ is compared with k = 1.10 (B⁰) / 1.13 (B⁺) (exclusive-line loss 4.75 / 5.59 % of B decays after 4.5–4.7, 2026-11-27; 1.11 / 1.14 on 2026-11-24); (D) starting values = prior centers: N₂ = 0.93, r_s = 1.00, N₁ = 1, a = 0 |
| 4.2 | Correlations between corrections (e/μ, isospin-derived c, BaBar 2011 D D̄ K, the LHCb D_s externals, shared sub-decay BFs, node remainders, D\* BFs) | AGREED (2026-11-25), [section 6](#6-point-42-correlations-between-the-corrections) | option (b): each c is written as a sum of named sources and the toys draw the sources: construction correlations (one variable per physical BF for e/μ, conjugates, shared PDG entries, isospin copies; node remainders and LHCb externals recomputed from their drawn inputs) plus the documented common components (BaBar 2011 common ≈ 6 % per mode, LHCb component model, D_s0\* 20 %, φπ rescaling fractions, PDG fit matrices, D-species sub-decay normalizations, one f₀₀/f₊₋ term, B⁰/B⁺ semileptonic correlation with its value set in 4.6); r_s drawn together with the externals; sources also present in the SR fit shared with it at B10. Effect: transfer CC-comb → SR about 0.38–0.40 %, CC-comb → WC-comb about 0.8–1.0 %; yield 1.3 → up to about 1.9 % |
| 4.3 | Isospin parameter for PYTHIA single-charm decays (piece 3, point 3.5) | AGREED (2026-11-25), [section 7](#7-point-43-isospin-parameter-for-pythia-single-charm-decays) | option (a): one common ε for B⁰ and B⁺, Gaussian prior **ε = 0.2 ± 0.2** (start at 0.2); applies to PYTHIA hadronic decays with one charm hadron that is a D or D\* among the B daughters; w_same = 1 − ε (charm meson of the spectator's isospin), w_other = 1 + ε·R with R = N_same/N_other from generator truth (B⁰ 6.0, B⁺ 7.5), so the PYTHIA single-charm rate per flavor is kept; two separate ε (BaBar priors 0.40 ± 0.15, 0.13 ± 0.06, or 0.2 ± 0.2 each) as a validation cross-check |
| 4.4 | Composition nuisance for D(\*)D̄(\*)K\* (piece 3, point 3.4) and the S042.609 closure check | AGREED (2026-11-25), [section 8](#8-point-44-composition-of-the-ddk-star-lines-and-the-s042609-closure-check) | (b): one rate-conserving nuisance θ on the share of the D(\*)D̄(\*)K\* family (B⁰ 664–677, B⁺ 4221–4234, conjugates) in lines with a D± among the B daughters (664, 666, 669, 670, 671, 4221, 4222, 4231, 4232, 4233): w_direct = 1 + θ, w_rest = 1 − θ·BF_direct/BF_rest per flavor (family total stays with N₂); common to B⁰ and B⁺; Gaussian prior **θ = −0.35 ± 0.35** (centered on the measured D(\*)D̄(\*)K pattern, decay file at 1σ). (i): S042.609, Λ_cΛ̄_cK⁰, Λ_cΛ̄_cK⁺ and D_s⁺D_s⁻K⁺ are closure checks in the validation (design topic 7), not constraints; MC/measured now 2.95 ± 0.40, 0.61 ± 0.15, 0.44 ± 0.08, 3.3 ± 1.2 |
| 4.5 | The D₁(2420) decay table (piece 3, point 3.7): event weight on `D_genMotherPDG` | AGREED (2026-11-25); line c DONE (2026-11-26), [section 9](#9-point-45-the-d12420-decay-table) | (a): every D₁(2420) decay is reweighted, D\*π × **1.073**, Dππ × **0.891** (one nuisance, ±0.046 / ±0.076 anti-correlated; total D₁ rate kept), from `D_genMotherPDG` = D₁ (D from Dππ) or `D_genMotherPDG` = D\* and `D_genGMPDG` = D₁ (D through D\*π), in all samples and, at B10, in the D\*\*ℓν template; the product c through D₁ use the corrected table (`sub_decay` exception): D₁ℓν B⁰ 0.959 → 0.946, B⁺ 0.909 → 0.881 (since 4.6 only the product c; the D₁ℓν line c is the HFLAV override 0.832), B⁰ D₁π 0.621 → 0.697 |
| 4.6 | r_SL: one parameter or a split; τ modes; D\*\* targets; normalization-mode values | AGREED (2026-11-26); (b)–(d) DONE (2026-11-26), [section 10](#10-point-46-semileptonic-parameters-tau-modes-and-targets) | (a2) two semileptonic parameters: **r_SL** for D, D\*, narrow D\*\* ℓν (B⁰ and B⁺ common, prior 1.00 ± 0.05; Fisher in B4 decides prior or free) and **r_broad+gap** for broad D\*\* + gap ℓν (prior in 4.7); τ lines follow their light-lepton partner × R. (b1) D(\*)τν = **SM** R (0.296, 0.254) × the light-lepton c, 15 % prior; **B → Dτν correction for the background model only, never in the SR signal template or the signal fit** (flag `bkg_model_only`; at B10 decide whether its comb part follows the fitted R(D⁺)); (b4) D\*\*τν = R × D\*\*ℓν, R = LHCb-scaled theory for D₁ (0.144), D₂\* (0.101) ± 30 %, theory for D₀\* (0.08), D₁′ (0.05) ± 50 %; τ gap → 4.7. (c2) D\*\*ℓν = HFLAV 2023 isospin averages. (d2) D(\*)ℓν: B⁰ HFLAV isospin-combined (4.90, 2.11 %), B⁺ = 1.076 × B⁰ ± 2 % |
| 4.7 | Semileptonic gap modes (Belle II recommendation) | AGREED (2026-11-26); (a) DONE (2026-11-26), [section 11](#11-point-47-semileptonic-gap-modes) | recommendation = Belle II xwiki HFLAV 2023 table (2026-11-17). (a) gap rates: Dη = D\*η 0.88 % (B⁰) / 0.92 % (B⁺) per light lepton (100 %), D(\*)ππ to the xwiki totals (0.07 / 0.20 %, B⁺ 0.07 / 0.22 %) keeping the PDG-measured π⁺π⁻ lines, non-resonant D(\*)πℓν masked (c = 0), D_s(\*)Kℓν at PDG c, D₀\*ℓν aligned to 0.08 % (± 0.10 % kept); (b) r_broad+gap prior 1.0 ± 0.86 lognormal; (c) rate-conserving nuisances D/D\* ± 50 %, non-resonant D(\*)π 0 ↔ measured remainder, η/ππ ± 50 %; no τ gap; (d) rates only, gap-model shape nuisance from a proxy reweighting; ask SLME for unskimmed MC16rd mdst of the dedicated samples; truth four-vectors at the next reprocessing; non-resonant D(\*)π issue reported to SLME by the user |
| 4.8 | Form-factor reweighting (HAMMER): in this model or a global correction | AGREED (2026-11-27), [section 12](#12-point-48-form-factor-reweighting-hammer) | (a), sharpened: FF (HAMMER: BLPRXP for D(\*)ℓν/τν, BLR for D\*\*) and lineshape (MCAmbulance: D₀\*, D₁′) weights attach to **decays, not to the candidate's role**: once the truth exists they apply to every semileptonic B decay of the event (event weight = product over the two B), in all regions, as one global correction set up with the SR HAMMER step (B10). Now: no comb FF weights in the BBbar model (truth missing; estimated 0.1–0.6 % on the transfers, possibly ×2–3) — covered by r_SL, r_broad+gap and the kinematic tuning, size checked in the B4 Fisher run. Next reprocessing: MCAmbulance inputs and four-vectors for both B (planned input, `docs/NEXT_REPROCESSING.md`). MCAmbulance D₁′ width: renormalize D₁′ℓν weights (or set rel08 `m_nom`/`g_nom`); question to the developer optional |

Order agreed on 2026-11-22: 4.1 first (every later point is written in its terms), then 4.2, the
hadronic points 4.3–4.5, then the semileptonic points 4.6–4.8 (they wait for the recommendation and
are the larger yield: 45–77 % of the comb ℓ side is semileptonic).

## 14. Map from the old section numbers

| Old (`docs/B0_PIECE4_REVIEW.md`) | Now |
|---|---|
| 1. Decisions | section 3 (one-line decisions); section 13 (full text) |
| 2.1 Belle II notes read for piece 4 | section 4 |
| 2.2 Facts for 4.1 | section 5, "Facts for 4.1" |
| 2.3 Facts for 4.2 | section 6, "Facts for 4.2" |
| 3.1 How the corrections enter | section 5 |
| 3.2 Correlations between the corrections | section 6 |
| 3.3 Isospin parameter for PYTHIA single-charm decays | section 7 |
| 3.4 The D(\*)D̄(\*)K\* lines and the S042.609 closure check | section 8 |
| 3.5 The D₁(2420) decay table | section 9 |
| 3.6 r_SL, τ modes, D\*\* targets and normalization modes | section 10 |
| 3.7 Semileptonic gap modes | section 11 |
| 3.8 Form-factor reweighting (HAMMER) | section 12 |
| 4. Piece 4: summary and what passes on | section 1 |
| old plan B.13, piece-4 row | status lines at the top |
