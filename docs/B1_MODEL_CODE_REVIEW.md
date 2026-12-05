# Step B1 model code: coding the BBbar background model (review, M1–M6)

*Naming (2026-12-01): Part B steps renumbered (old B0–B9 = new B1–B10; step B1 is the former B0, the decay-table step); the Part B design pieces are now "design topics"; the old plan was split into PLAN_A/B/C. Regions renamed 2026-12-01: SR, CC-comb (former comb CR), WC-tight (former WC with the SR cut), WC-comb (former WC); RS is now CC.*

**Main goal:** turn the model decided in step B1 piece 4 (`docs/B1_PIECE4_REVIEW.md`) into tested code,
in six coding points M1–M6: the line lookup and model classes (M1), the parameterized weights (M2), the
gap-shape proxy (M3), the source model and toys of the c (M4), their propagation into the SR prior (M5) and
the loader hook (M6). Piece 5 of step B1 (code layout) is recorded here too.

Last updated: 2026-12-05 (M6.7 findings decided; M6.8 decided and DONE; the tuning is ready for the analyst's rerun). Before: 2026-12-04 (M6 first run checked: closure failed numerically, data fit failed; plan for M6.6–M6.8 agreed, M6.6 opened; section 3.6). Before: 2026-12-04 (M5 done and validated, section 3.5; M6 opened and implemented, section 3.6). Before: 2026-12-01 (M3 decided and implemented, section 3.3); 2026-11-30 (M1 and M2 decided and
implemented; SLME reply on non-resonant D(\*)πℓν in 3.2).
Restructured 2026-12-01 (summary, big-picture tables and point table added in front; the record itself,
sections 1–3 of the details, is unchanged apart from the step names; piece 5 added from the old plan).

**How to read this file.** Read the summary, then the two big-picture tables (where the background comes
from, and the parameters with their values), then the point table. Each point links to its details. The
details keep the original numbering (section 1 decisions in full, section 2 files, section 3 the dated
discussion record), so references such as "M1 fact 6" in the code still point to the right place.

**Status labels**

| Label | Meaning |
|---|---|
| **OPEN** | still to be settled |
| **PROPOSED** | suggested, not yet discussed point by point |
| **AGREED** | discussed and decided, not implemented yet |
| **DONE** | implemented, tests pass |
| **STATED** | an input or fact provided by the analyst |

A decision is entered only after it was discussed and agreed. Every point of the record opens with a short
*context* paragraph, then facts, options with a recommendation, and the decision (same convention as the
piece-3 and piece-4 records).

**Terms used here**

| Term | Meaning |
|---|---|
| comb | combinatorial background (`bkg_combinatorial`): true D and true ℓ from *different* B mesons of the same BB̄ event; two B decays to weight, the "D side" and the "ℓ side" |
| hadB | `bkg_hadronicB_secondaryL`: true D and true ℓ from *one* hadronic B decay, the ℓ from a secondary charm decay; one B decay to weight |
| SR | signal region, the BDT cut `lgb_tight` (Part A, `docs/PLAN_A_SR_BDT_CUT.md`) |
| CC-comb | correct-charge combinatorial control region (former "comb CR"): the BDT cut that selects comb + hadB (today `lgb_comb`) |
| WC-comb / WC-tight | wrong-charge (same-sign D and ℓ) sample with the CC-comb cut `lgb_comb` (former "WC") / with the SR cut `lgb_tight` (data blind until step B9) |
| yield | the PID-weighted comb + hadB yield of the 12 sample tables `csv_output/bbbar_modes_*.csv` (e and μ, run1 and run2 summed), per region (CC-comb, SR, WC-comb) and table (comb D side, comb ℓ side, hadB) |
| exclusive / PYTHIA | a B decay generated from an explicit line of the decay file / by PYTHIA (the inclusive "rest") |
| c, σ_c | correction of one exclusive decay line, c = BF_PDG / BF_MC (1 if not measured), and its uncertainty; table `csv_output/b_mode_pdg_table.csv` |
| N₁ | scale factor of the unmeasured hadronic B decays with one charm quark (b → c + light quarks), exclusive and PYTHIA |
| N₂, r_s | scale factor of the unmeasured b → cc̄s(d) decays (two open charm or a charmonium); r_s scales the D_s class inside N₂ |
| ε | isospin parameter of PYTHIA single-charm decays ("same" / "other" charge of the D) |
| θ | composition nuisance of the D(\*)D̄(\*)K\* family (share of the lines with a direct D±) |
| a | multiplicity slope of the PYTHIA decays |
| r_SL, r_broad+gap | scale of the D, D\*, D₁, D₂\* ℓν lines / of the broad D\*\* ℓν and gap lines |
| 7-slot list | the ntuples store the first 7 daughters of each B; "full" = 7 slots filled, "truncated" = daughters certainly missing |
| `dmID` | the key of the current tuning: \|product of the daughter PDG codes\| |
| line numbers | refer to `Samples/dec/DECAY_BELLE2_rel08.DEC` |
| 4.1–4.8, 3.1–3.7 | the points of piece 4 (`docs/B1_PIECE4_REVIEW.md`) and of piece 3 (`docs/B1_PIECE3_REVIEW.md`); where the original record cited a section number of the old piece-3 or piece-4 record, the point number is given instead (old piece-4 section 3.3 = point 4.3; old piece-3 section 3.6 = point 3.3) |

## Summary

- **Piece 5, code layout and committed inputs: AGREED.** Develop and test in separate modules; merge into
  `utilities.py` at the end if it fits. `evt_rel08.pdl` is committed next to the decay file. The cached PDG
  table goes with piece 2. ([details](#4-piece-5-code-layout-and-committed-inputs))
- **Order and layout of the coding: AGREED (2026-11-28).** Order M1 → M2 → M3 (decision, probably
  deferred) → B2 (composition study) on the mode tables → M4 → M5 → M6. Code in
  `scripts/tools/bbbar_model.py` (M1, M2, M3 hook, B2 composition) and `scripts/tools/bbbar_toys.py` (M4,
  M5), tests in `scripts/tests/`. ([3.0](#30-order-and-code-layout-2026-11-27-agreed-2026-11-28))
- **M1, line lookup and model class per B decay: DONE (2026-11-30).** Every B decay is looked up by
  (signed flavor, `mode_key`) in `b_mode_pdg_table.csv`, not by `dmID`; the c is read from the decay's own
  row; a fixed precedence gives each row exactly one model class. The toys draw by class. Weights act on
  comb (both B) and hadB (its B); the component scope is a code parameter. 9 tests.
  ([3.1](#31-m1-line-lookup-and-model-class-per-b-decay-opened-2026-11-30))
- **M1 finding, flavor-ambiguous decays: DONE (2026-11-30).** A neutral decay of unknown flavor takes the
  BF-weighted mean of the B⁰ and B̄⁰ rows (the rows differ for 6 charmless final states, none in the samples).
- **M2, parameterized weights: DONE (2026-11-30).** All piece-4 parameters are coded as weights
  (`bbbar_model.ModelWeights`); generator-level constants in `Samples/dec/bbbar_model_norms.json`. Key
  values: **R = 5.8504 (B⁰) / 7.1885 (B⁺)** for ε, **w₂ = 1.07311, w₃ = 0.89075** for D₁, **N₁ unitarity
  values 1.134 / 1.170**. Each weight keeps its rate where the decision says so. 14 tests in total.
  ([3.2](#32-m2-parameterized-weights-opened-2026-11-30))
- **SL/ME working-group reply (2026-11-30):** non-resonant D(\*)πℓν stays at zero (residuals Dπ 0.26 ±
  0.28 %, D\*π 0.03 ± 0.04 %); consistent with M2-e. Two questions remain OPEN for the user to raise (the
  D₀\*ℓν rate 0.08 or 0.126 %; the carrier of the Dπ leftover).
- **Possible future changes (not issues now):** weights on every component in the tuning regions (if the
  same weights enter the SR templates at B10); reweighting the inclusive second B (it enters only the ROE
  and the BDT efficiency).
- **M3, gap-shape proxy: DONE (2026-12-01).** The gap modes D(\*)ηℓν, D(\*)ππℓν are generated with flat
  phase space in release 08 but through broad D\*\* in the Belle II recommendation, where the lepton is
  harder (mean p\*_ℓ +0.18 to +0.21 GeV for η, +0.43 for ππ). **One shape nuisance s_gap** (0 = release 08,
  1 = recommended model; Gaussian 0 ± 1) reweights the gap B by generator-level ratio maps in the
  reconstructed p\*_ℓ (primary lepton) or p\*_D, normalized so the gap rate stays with r_broad+gap. Maps from
  a toy (`scripts/mc_truth/gap_shape_toy.py` → `Samples/dec/bbbar_gap_shape_maps.json`), to be replaced by
  maps from the recommended gap MC that the analyst will provide. Expected effect after the CC-comb refit ≈ 0.1–0.2 %
  (up to ≈ 0.5 % if the regions select differently in p\*_ℓ). 15 tests.
  ([3.3](#33-m3-gap-shape-proxy-opened-2026-12-01))
- **M4, source model of the c and toys: AGREED and DONE (2026-12-02).** Five points: every c is a linear
  expression in named sources frozen at the nominal construction (M4.1 b); the common components of 4.2,
  carved out of the quoted errors, f₊₋/f₀₀ added (M4.2 A1, L1); Gaussian sources, clip at 0, one-sided
  D_s0\* (M4.3); the analytic covariance is the result, toys check it (M4.4 a); the full source model goes
  to M5 (M4.5 a). **Result (16 tables, D_M window, all channels): transfer σ CC-comb → SR 0.384 %, →
  WC-comb 0.752 %, → WC-tight 1.057 %; yields 1.70–1.97 %** (construction correlations alone: 0.370 /
  0.601 / 0.872 %, yields 1.29–1.46 %). Code `scripts/tools/bbbar_toys.py`, 8 tests.
  ([3.4](#34-m4-source-model-of-the-c-and-toy-generator-opened-2026-12-02))
- **M6 first run (analyst, 2026-12-04): not usable yet.** The Asimov closure fails because the deviance carries
  rounding noise that HESSE picks up (the Fisher matrix and M5 are right); the data fit fails (θ < −1 gives negative
  weights, deviance ∞) after being pulled far outside the priors by a data/MC difference present before the tuning
  (window data/MC 0.83–0.86, a shape in MissM2 and p_D_l; also before `lgb_comb`, user). 5b on the joint setup is
  fine (SR window parameter block 0.85 / 1.05 %, c block 1.07 / 1.57 %, e / μ). Plan AGREED: M6.6 (stable deviance),
  M6.7 (fit robustness), M6.8 (outputs), rerun; the data/MC difference to B3 with coded diagnostics.
  ([3.6](#m6-first-run-on-the-data-analyst-2026-12-04-checked-2026-12-04))
- **Next:** B2 on the mode tables (DONE) → M4 (source model and toys) → M5 (propagation, eigen-NPs) → M6 (loader
  hook, tuning adapter, removal of the obsolete fakeD factors 0.87 / 1.0 and `common_cut`).

## Big-picture tables

### Where the comb and hadB background comes from: shares by model class

From M1 fact 6 (2026-11-30). Each cell is "raw / with nominal c": raw MC, and MC with every B decay weighted
by the nominal c of its own decay-file row (parameters at 1). The first two columns are shares of all B
decays from generator truth. The other columns are the yield per region and table in % of the column: the
comb D side, the comb ℓ side and hadB are counted separately (the comb product weight of both B needs the
ntuples). The same classes summed over tables are in `docs/PLAN_B_BBBAR_MODEL.md`, section 3.

| Class | B⁰ decays, % (raw / c) | B⁺ decays, % (raw / c) | CC-comb comb D | CC-comb comb ℓ | CC-comb hadB | SR comb D | SR comb ℓ | SR hadB | WC-comb comb D | WC-comb comb ℓ | WC-comb hadB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| measured hadronic (exact, product, node, nonres, isospin, external) | 22.25 / 18.08 | 25.59 / 20.62 | 23.8 / 20.4 | 16.3 / 13.3 | 46.7 / 39.2 | 18.4 / 15.9 | 12.7 / 10.3 | 60.4 / 54.2 | 22.2 / 17.7 | 8.7 / 6.7 | 24.8 / 19.6 |
| N₁ exclusive | 0.80 / 0.80 | 0.90 / 0.61 | 0.5 / 0.4 | 0.4 / 0.4 | 0.1 / 0.1 | 0.1 / 0.1 | 0.2 / 0.2 | 0.1 / 0.1 | 0.8 / 0.7 | 0.1 / 0.1 | 0.8 / 0.7 |
| N₁ PYTHIA, ε "same" | 30.51 / 30.51 | 28.38 / 28.38 | 39.7 / 41.4 | 23.9 / 24.7 | 4.6 / 5.3 | 35.6 / 36.8 | 22.4 / 23.3 | 2.0 / 2.3 | 43.2 / 45.9 | 6.4 / 6.6 | 47.9 / 50.5 |
| N₁ PYTHIA, ε "other" | 5.24 / 5.24 | 3.95 / 3.95 | 3.1 / 3.2 | 2.4 / 2.5 | 0.4 / 0.5 | 3.0 / 3.1 | 2.4 / 2.5 | 0.2 / 0.2 | 7.3 / 7.7 | 0.8 / 0.8 | 3.9 / 4.1 |
| N₁ PYTHIA, rest (D_s, charm baryon) | 4.59 / 4.59 | 3.84 / 3.84 | 0.0 / 0.0 | 1.9 / 1.9 | 0.0 / 0.0 | 0.0 / 0.0 | 2.0 / 2.1 | 0.0 / 0.0 | 0.0 / 0.0 | 0.6 / 0.6 | 0.0 / 0.0 |
| N₂ exclusive, θ family (D(\*)D̄(\*)K\*) | 2.73 / 2.73 | 2.70 / 2.70 | 8.3 / 8.6 | 2.5 / 2.6 | 14.1 / 16.0 | 9.6 / 9.9 | 2.5 / 2.6 | 10.7 / 12.3 | 5.0 / 5.3 | 1.6 / 1.6 | 4.2 / 4.5 |
| N₂ exclusive, D_s class (D_s(\*)Dππ, D_sD_s) | 1.49 / 1.49 | 1.46 / 1.46 | 2.6 / 2.7 | 1.5 / 1.5 | 7.0 / 8.0 | 2.1 / 2.2 | 1.4 / 1.4 | 5.1 / 5.9 | 4.0 / 4.2 | 0.8 / 0.9 | 4.3 / 4.5 |
| N₂ exclusive, other (charmonium, ψ(3770), …) | 0.59 / 0.55 | 0.63 / 0.63 | 0.5 / 0.5 | 0.2 / 0.2 | 1.6 / 1.8 | 0.6 / 0.6 | 0.2 / 0.2 | 0.9 / 1.1 | 0.3 / 0.4 | 0.1 / 0.1 | 0.3 / 0.3 |
| N₂ PYTHIA (D_s class included) | 6.50 / 6.50 | 5.82 / 5.82 | 13.8 / 14.5 | 4.9 / 5.1 | 24.8 / 28.2 | 17.1 / 17.7 | 5.1 / 5.3 | 19.8 / 22.8 | 10.1 / 10.7 | 3.3 / 3.4 | 7.8 / 8.2 |
| r_SL: D, D\*, D₁, D₂\* ℓν | 16.61 / 15.79 | 17.89 / 17.01 | 3.6 / 3.6 | 34.3 / 33.7 | 0.1 / 0.1 | 6.7 / 6.7 | 38.5 / 38.1 | 0.1 / 0.1 | 3.0 / 3.0 | 60.3 / 58.5 | 0.5 / 0.5 |
| τ lines with r_SL partners | 2.27 / 1.97 | 2.44 / 2.14 | 2.3 / 2.1 | 3.5 / 3.1 | 0.2 / 0.2 | 4.3 / 4.0 | 5.3 / 4.9 | 0.3 / 0.3 | 2.1 / 1.8 | 3.6 / 3.2 | 2.9 / 2.5 |
| r_broad+gap: broad D\*\* ℓν and their τ | 1.87 / 0.70 | 1.96 / 0.73 | 0.8 / 0.2 | 3.3 / 1.3 | 0.1 / 0.0 | 1.3 / 0.3 | 3.0 / 1.1 | 0.1 / 0.0 | 1.0 / 0.2 | 5.4 / 2.3 | 1.0 / 0.2 |
| r_broad+gap: gap D(\*)η | 0.88 / 3.56 | 0.78 / 3.57 | 0.5 / 2.0 | 1.8 / 7.7 | 0.1 / 0.5 | 0.6 / 2.5 | 1.5 / 6.5 | 0.1 / 0.6 | 0.4 / 1.9 | 2.8 / 12.1 | 0.9 / 4.0 |
| r_broad+gap: gap D(\*)ππ | 0.57 / 0.52 | 0.62 / 0.59 | 0.2 / 0.2 | 1.0 / 1.0 | 0.0 / 0.0 | 0.2 / 0.2 | 0.8 / 0.8 | 0.0 / 0.0 | 0.3 / 0.3 | 1.7 / 1.6 | 0.5 / 0.4 |
| r_broad+gap: gap non-resonant D(\*)π (masked, c = 0) | 0.53 / 0.00 | 0.61 / 0.00 | 0.2 / 0.0 | 1.2 / 0.0 | 0.0 / 0.0 | 0.2 / 0.0 | 1.2 / 0.0 | 0.0 / 0.0 | 0.2 / 0.0 | 2.2 / 0.0 | 0.2 / 0.0 |
| other (charmless, X_uℓν, D_sKℓν, X_s, vetoed) | 2.58 / 2.31 | 2.42 / 2.31 | 0.1 / 0.1 | 1.0 / 1.0 | 0.0 / 0.0 | 0.1 / 0.1 | 0.9 / 0.9 | 0.0 / 0.0 | 0.1 / 0.1 | 1.5 / 1.5 | 0.0 / 0.0 |
| sum | | | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |

What to take from it: the B of the D (comb D side and hadB) is mostly hadronic, with PYTHIA single charm
(N₁) and N₂ as the large classes; the comb ℓ side is mostly semileptonic (r_SL), most of all in WC-comb. With the
M2-a D-side rule about 0.1 % of the comb D yield moves from "other" to "N₁ PYTHIA rest" (note under fact 6).

### The parameters and their values (from M2)

Every per-B weight is c × the parameters of the B decay's class. A comb event multiplies the weights of its
two B decays; a hadB event has one B decay; the D₁ factor multiplies the event once. The tuning (step B5,
wired in at M6) fits the parameters; the Fisher run of step B4 tests which of them the data determine.

| Parameter | Acts on (comb: both B; hadB: its B, unless noted) | Start / prior | Constants and values (M2) | Rate kept? |
|---|---|---|---|---|
| c (per line) | exclusive lines, from each decay's own row | fixed nominal weights; σ_c through toys (M4, OPEN) | `b_mode_pdg_table.csv` | – |
| N₁ | unmeasured single charm: exclusive and PYTHIA | free, start 1; one for B⁰ and B⁺ | compared with the unitarity values **1.134 (B⁰) / 1.170 (B⁺)** (not with k = 1.10 / 1.13) | no (free) |
| N₂, r_s | unmeasured b → cc̄s(d); r_s on the D_s class | as decided in piece 3: N₂ = 0.93 ± 0.13, r_s = 1.00 ± 0.25, correlation −0.6 (bivariate prior) | – | no |
| ε | N₁ PYTHIA: w_same = 1 − ε, w_other = 1 + ε·R | prior 0.2 ± 0.2 | **R = 5.8504 (B⁰), 7.1885 (B⁺)**, from truth with the M1 7-slot rule | yes, exactly |
| θ | D(\*)D̄(\*)K\* family: direct D± lines × (1 + θ), rest × (1 − θ·S_direct/S_rest) | start −0.35, constrained (prior −0.35 ± 0.35, piece 4, 4.4) | S_direct/S_rest = **0.833 (B⁰), 0.310 (B⁺)** | yes, per flavor |
| a | all PYTHIA decays (charmless included): w = exp(a n)/⟨exp(a n)⟩ per (\|B\|, PYTHIA cell), n = 7-slot n_body | free; one a | n_body counts per cell in `bbbar_model_norms.json` | yes, per cell |
| w_D₁ | the event, once, through the candidate D's chain (comb and hadB alike): × w₃ if \|D_genMotherPDG\| ∈ {10413, 10423}; × w₂ if \|D_genMotherPDG\| = 413 and \|D_genGMPDG\| ∈ {10413, 10423} | one nuisance κ | **w₂ = 1.07311** + 0.046 κ, **w₃ = 0.89075** (σ 0.069) | yes |
| r_SL | D, D\*, D₁, D₂\* ℓν; their τ lines | Gaussian 1.00 ± 0.05, common to B⁰/B⁺ | – | no |
| r_broad+gap | broad D\*\* ℓν (and τ) and the gap lines | lognormal, median 1, σ_ln = ln 1.86 = 0.621, common to B⁰/B⁺ | – | no |
| gap D/D\* κ | gap lines per (flavor, lepton): D-type × (1 + 0.5κ), D\*-type × (1 − 0.5κ S_D/S_D\*) | nuisance | – | yes |
| gap non-resonant ν | masked non-resonant D(\*)πℓν lines get ν × the node remainder; rate taken from the D(\*)η lines | ν ∈ [0, 1], half-Gaussian, nominal 0 | remainders S042.311 0.1924 %, S042.312 0.0422 %, S041.418 0.2012 %, S041.419 0.0016 % | yes |
| gap η/ππ κ | 0.5κ of the η rate moved to the ππ lines, spread by BF_MC | nuisance | – | yes |
| s_gap (M3) | D(\*)η and D(\*)ππ gap B decays: × (1 + s_gap (w(p\*) − 1)), p\* = `ell_CMS_p` (primary lepton) on the ℓ side, `D_CMS_p` on the D side | nominal 0 (release-08 shape), Gaussian 0 ± 1 (1 = recommended resonant shape) | ratio maps per (D/D\*, η/ππ, e/μ) in `Samples/dec/bbbar_gap_shape_maps.json` | yes (generator level, by construction) |
| weight 1, no parameter | X_uℓν, charmless τ, X_s; D_s(\*)Kℓν (fixed PDG c) | – | not under the slope a | – |

First-order yield changes (comb + hadB, % of the region yield, CC-comb / SR / WC-comb; from the M2 facts):

| Change | CC-comb | SR | WC-comb |
|---|---|---|---|
| ε = 0.2 (raw MC, R of the code) | −4.41 | −2.86 | +1.46 |
| ε = 0.2, after an N₁ refit in CC-comb | – | +0.26 | +5.72 |
| θ = −0.35 (raw MC) | −2.08 | −2.25 | −1.07 |
| r_SL + 0.05 (with c) | +1.83 | +1.80 | +3.40 |
| r_broad+gap at +1σ (1.86) | +9.2 | +6.8 | +16.1 |
| gap D/D\* κ = 1 | +0.58 | +0.61 | +0.40 |
| gap non-resonant ν = 1 | −0.03 | +0.15 | +0.46 |
| gap η/ππ κ = 1 | −0.86 | −0.86 | −1.16 |
| D₁ weights | −0.06 to −0.08 (transfers ≈ 0.01) | | |

## Points dealt with

| # | Point | Status | Decision in one line | Details |
|---|---|---|---|---|
| P5 | Code layout and committed inputs (step-B1 piece 5) | AGREED | separate modules, merged into `utilities.py` at the end if it fits; `evt_rel08.pdl` committed; cached PDG table with piece 2 | [section 4](#4-piece-5-code-layout-and-committed-inputs) |
| – | Order and code layout of M1–M6 | AGREED (2026-11-28) | M1 → M2 → M3 → B2 → M4 → M5 → M6; `bbbar_model.py`, `bbbar_toys.py` | [3.0](#30-order-and-code-layout-2026-11-27-agreed-2026-11-28) |
| M1 | Line lookup and model class per B decay | AGREED, DONE (2026-11-30) | key (signed flavor, `mode_key`); own-row c; one class per row by precedence; toys by class; weights on comb and hadB | [3.1](#31-m1-line-lookup-and-model-class-per-b-decay-opened-2026-11-30) |
| M1 | Flavor-ambiguous final states with different c | DONE (2026-11-30) | BF-weighted mean of the B⁰ and B̄⁰ rows | [3.1](#31-m1-line-lookup-and-model-class-per-b-decay-opened-2026-11-30) |
| M1 | Scope: weights on every component; reweighting the second B | STATED (user, 2026-11-30): possible future change, not an issue now | kept as a code parameter; second B a possible future improvement | [3.1](#31-m1-line-lookup-and-model-class-per-b-decay-opened-2026-11-30) |
| M2 | Parameterized weights (M2-a … M2-h) | AGREED, DONE (2026-11-30) | as in the parameter table above | [3.2](#32-m2-parameterized-weights-opened-2026-11-30) |
| M2 | SL/ME reply on non-resonant D(\*)πℓν | DONE (checked 2026-11-30); two questions OPEN | stays at zero; consistent with M2-e; D₀\* rate and carrier of the leftover to raise with the group | [3.2](#32-m2-parameterized-weights-opened-2026-11-30) |
| M2 | PYTHIA modes 43 vs 63/65 in conjugate blocks | DONE (checked 2026-11-30; no action) | no effect in truth; no action (decay-file issue 6e) | [3.2](#32-m2-parameterized-weights-opened-2026-11-30) |
| M2 | Ntuple slot order | STATED (user, 2026-11-30) | taken equal to the generator order (first 7 daughters) | [3.2](#32-m2-parameterized-weights-opened-2026-11-30) |
| M3 | Gap-shape proxy (4.7 d) | DONE (2026-12-01) | one nuisance s_gap, toy ratio maps in p\*_ℓ / p\*_D; recommended gap MC later | [3.3](#33-m3-gap-shape-proxy-opened-2026-12-01) |
| M4 | Source model of the c and toy generator (4.2) | AGREED, DONE (2026-12-02) | five points: M4.1 c as a function of sources, M4.2 common components, M4.3 draw rules, M4.4 analytic covariance or toys, M4.5 hand-over to M5 | [3.4](#34-m4-source-model-of-the-c-and-toy-generator-opened-2026-12-02) |
| M5 | Propagation through the linearized tuning; eigen-NPs | AGREED, DONE (2026-12-04): M5.1–M5.5 and the addendum of 2026-12-03; run on the ntuples by the user and validated (refits within 1 % of the linearization) | – | [3.5](#35-m5-propagation-into-the-sr-prior-opened-2026-12-02) |
| M6 | Loader hook and the tuning on the model | IMPLEMENTED (2026-12-04): M6.1–M6.5 AGREED (rewrite with the loader in `bbbar_io.py`; Minuit only; defaults kinematic-2d, CC-comb + WC-comb, joint e + μ; outputs O1, plots P2, closure C1; old reweighting deprecated). **First run (analyst, 2026-12-04): closure failed (numerical noise of the deviance), data fit failed (θ < −1, negative weights; a large data/MC difference before the tuning)**; plan M6.6–M6.8 AGREED (2026-12-04) | – | [3.6](#36-m6-loader-hook-and-the-tuning-on-the-model-opened-2026-12-04) |
| M6.6 | Stable deviance (no rounding noise for HESSE) | AGREED, DONE (2026-12-04) | (a) stable rewrite of `deviance_terms`, HESSE flags and the Asimov deviance in the JSON, `test_stable_deviance` | [3.6](#m66-stable-deviance-opened-2026-12-04) |
| M6.7 | Robustness of the fit (physical limits, attempts, Gauss–Newton restart, ν ≤ 0 bins, mask) | AGREED, DONE (2026-12-04); two findings decided 2026-12-05 (k_etapipi ≤ 1.6; s_gap range kept, flagged), implemented with M6.8 | a1 physical limits, b1 every attempt recorded and the best kept, c1 safe Gauss–Newton then SIMPLEX, d1 bins with ν ≤ 0 named, e1 mask ≥ 1 raw MC event, f1 ν_nonres in two stages | [3.6](#m67-robustness-of-the-fit-opened-2026-12-04) |
| M6.8 | Outputs: invalid fit flagged; `tuned_weights` refuses an invalid tuning | AGREED, DONE (2026-12-05) | a1 `usable` flag with reasons, b1 at/near-limit flags, c1 strict JSON, d1 status on the plots, e1 data fit runs after a failed closure but is not usable, f1 `tuned_weights` refuses an unusable tuning | [3.6](#m68-outputs-of-the-tuning-opened-2026-12-05) |
| – | Data/MC difference before the tuning (window 0.83–0.86, a shape in MissM2 and p_D_l) | STATED answers (user, 2026-12-04): present before `lgb_comb`, run1 ≈ run2, generic MC 4 × data; diagnostics to be coded (user request) | goes to B3 | same |

# Details

## 1. Decisions in full

The decision table of the record, with the full text of each decision and its current values.

| # | Point | Status | Decision and current values |
|---|---|---|---|
| – | Order and code layout | AGREED (2026-11-28), section 3.0 | order M1 → M2 → M3 (decision, probably deferred) → B2 on the mode tables → M4 → M5 → M6; modules `scripts/tools/bbbar_model.py` (M1, M2, M3 hook, B2 composition) and `scripts/tools/bbbar_toys.py` (M4, M5); inputs and outputs in section 2; tests `scripts/tests/test_bbbar_model.py`, `test_bbbar_toys.py`; merged into `utilities.py` once step B1 is complete (piece 5) |
| M1 | Line lookup and model class per B decay | AGREED (2026-11-30); DONE (2026-11-30, `scripts/tools/bbbar_model.py`, 9 tests), section 3.1 | **(a)** key = (signed flavor, `mode_key` of the stored order without trailing photons) into `b_mode_pdg_table.csv`, c from the decay's **own** row (anti-B rows included; not from the partner, not `dmID`); precedence veto → semileptonic → inclusive → measured (by `how`) → θ family → N₂ D_s class → N₂ → N₁ → charmless; flavor-unknown exclusive decays (same order in both blocks) take the BF-weighted mean of the B⁰ and B̄⁰ rows (changed from "the B⁰ row" on 2026-11-30; the rows agree for 509 of 515 such final states and all 57 in the samples); truncated 7-slot lists classified by stored content and flagged; ψ(3770) lines in N₂ (593/594 stay measured, isospin); b → u W(→ cs̄) lines in N₁ by content; B⁰ → D_sD_s in the D_s class; D_s(\*)Kℓν fixed PDG c, no parameter; X_uℓν, charmless τ and X_s weight 1, no parameter, not under the slope a. **(b)** the toys draw by class: measured hadronic (exact, product, nonres, isospin, external; node lines through their inputs), the r_SL lines (D, D\*, D₁, D₂\* ℓν), τ lines (R and partner as separate sources), charmless lines (1 ± 1 or limit/2 ± limit/2, truncated at 0); not drawn: N₁/N₂ lines (half_limit and limit ones included; nominal weight N × c), broad D\*\* and all gap lines (the PDG π⁺π⁻ lines included), X_uℓν; N₁/N₂ lines feeding a remainder keep the remainder at its nominal value (0.012 % of the yield); r_SL prior vs drawn σ_c overlap revisited at B4. **(c)** charmonium-only decays stay in N₂; the N₂ prior was fitted to ≥ 2 open charm only (mismatch 0.71 % of B decays, 0.027 % of the yield; recorded). **(d)** weights act on comb (product over its two B decays) and hadB (its B) only; subject to change: applying them to every component in the tuning regions (user's point, 2026-11-30), provided the same weights enter the SR templates (B10); the component scope is a parameter of the code |
| M2 | Parameterized weights | AGREED (2026-11-30); DONE (2026-11-30, `bbbar_model.ModelWeights`, `scripts/mc_truth/model_norms.py` → `Samples/dec/bbbar_model_norms.json`, 5 more tests), section 3.2 | **(a) ε**: R = N_same/N_other computed in code from truth with the M1 7-slot rule, **5.8504 (B⁰), 7.1885 (B⁺)** (rate kept exactly); prior 0.2 ± 0.2 kept; D-side rule: a D-side PYTHIA list (full or truncated) without stored charm → `n1_py_rest`. **(b) θ**: ratio Σ BF·c direct/rest per flavor from the table (0.833 B⁰, 0.310 B⁺), start −0.35, constrained parameter. **(c) D₁**: × w₃ if \|D_genMotherPDG\| ∈ {10413, 10423}, × w₂ if \|D_genMotherPDG\| = 413 and \|D_genGMPDG\| ∈ {10413, 10423}; w₂ = 0.6429/0.5991 = **1.07311** + 0.046 κ, w₃ = (1 − 0.5991 w₂)/0.4009 (**0.89075**; rate exact; σ(w₃) = 0.069 by conservation, the record's 0.076 superseded); candidate chain only; one toy source with the D₁-table c (M4). **(d)** r_SL Gaussian 1.00 ± 0.05; r_broad+gap lognormal, median 1, σ_ln = ln 1.86 = 0.621; both common to B⁰/B⁺. **(e)** gap nuisances per (flavor, lepton), rate-conserving: D/D\* κ: D-type gap lines × (1 + 0.5κ), D\*-type × (1 − 0.5κ S_D/S_D\*); non-resonant ν ∈ [0, 1] (half-Gaussian, nominal 0): masked lines get ν × the node remainder (charged pion; π⁰ half), the rate taken from the D(\*)η lines; η/ππ κ: 0.5κ of the η rate moved to the ππ lines, spread by BF_MC. **(f) a**: n = 7-slot n_body; w = exp(a n)/⟨exp(a n)⟩ per (\|B\|, PYTHIA cell) at generator level (rate kept per cell); one a; charmless PYTHIA under a. **(g)** one N₁ (free, start 1) for B⁰ and B⁺, compared with the unitarity values **1.134 / 1.170** (not k); N₂, r_s as decided. **(h)** code as listed; the tuning adapter and the removal of the old fakeD factors in M6 |
| M3 | Gap-shape proxy (4.7 d) | AGREED (2026-12-01); DONE (2026-12-01, `bbbar_model.ModelWeights.gap_shape_factor`, `scripts/mc_truth/gap_shape_toy.py` → `Samples/dec/bbbar_gap_shape_maps.json`, 1 more test), section 3.3 | option (a): one constrained nuisance **s_gap**, nominal 0 (release-08 phase-space shape, as 4.7 d), Gaussian prior 0 ± 1, s_gap = 1 = the Belle II resonant gap model; common to η and ππ, B⁰ and B⁺, both sides; the eta and ππ gap B decays get × (1 + s_gap (w(p\*) − 1)), w = generator-level ratio map resonant / phase space per (D or D\*, η or ππ, e or μ), in `ell_CMS_p` for a primary lepton (\|ell_genMotherPDG\| = 511, 521) and `D_CMS_p` on the D side; maps normalized over the full phase space, so the gap rate stays with r_broad+gap; maps from a toy now, to be replaced by maps from the recommended gap MC (the analyst will provide it; no basf2 generator job); the non-resonant lines get no shape factor |
| M4 | Source model of the c and toy generator (4.2) | plan AGREED (2026-12-02), section 3.4 | done in five points M4.1–M4.5, one at a time. **M4.1 AGREED (2026-12-02): option (b)**, a linear source table frozen at the nominal construction, `csv_output/b_mode_c_sources.csv` (row, source, coefficient) written by `pdg_match.py`, with a per-row step (clamp at 0; × R for the τ rows); sources `pdg:<id>`, `ext:`/`ovr:<entry>`, `R:<pair>`, `interf:<node>`, `unset:<node>`, `erel:<entry>` and the M4.2 components; node chain resolved in the nominal order; τ rows drawn as R × partner; checks: reproduces every c and σ_c, about 20 full rebuilds agree. **M4.2 AGREED (2026-12-02): A1 with L1**: the eight common components of 3.4 (BaBar 2011 per mode, φπ, D species, f₊₋/f₀₀, D_s0\* one-sided, LHCb parts, PDG fit matrices left out, B⁰/B⁺ semileptonic); components inside a quoted error are taken out of it (table σ_c kept), f₊₋/f₀₀ added on top. **M4.3 AGREED (2026-12-02): S1, P1, D1**: Gaussian sources with the symmetrized σ, c < 0 clipped at 0, D_s0\* one-sided with the nominal at the PDG central value, fixed seed. **M4.4 AGREED (2026-12-02): (a)**, the analytic covariance is the result, 1000 toys check it. **M4.5 AGREED (2026-12-02): (a)**, the full source model goes to M5, truncation there. **DONE (2026-12-02)**: `pdg_match.py` (linear expressions, `c_source_tables`), `scripts/tools/bbbar_toys.py` (`SourceModel`, components, toys, checks), `Samples/dec/c_common_sources.json`, 8 tests; transfer σ CC-comb → SR / WC-comb / WC-tight 0.384 / 0.752 / 1.057 % (construction only: 0.370 / 0.601 / 0.872 %); details in 3.4 "Implementation" |
| M5 | Propagation through the linearized tuning; eigen-NPs | AGREED (2026-12-02), section 3.5 | M5.1 (a) one shared objective, minimized by the tuning and differentiated by M5, Asimov at the start values (B8: tuned point), Gauss–Newton H, ν_nonres fixed at its boundary; M5.2 (a) per-event weight factors f_k, histosys + normsys, yield table; M5.3 (a) two blocks, `bbbar_c_eig_k` and `bbbar_par_eig_k`, r_s–LHCb as a shift of the r_s prior centre; M5.4 whitened by the SR bin statistics, 99 % (at most 20), remainder yield as a normsys per channel, f₊₋/f₀₀, D BFs and B⁰/B⁺ D(\*)ℓν kept as named NPs, one decomposition over all SR channels; M5.5 C1, O1, T1, outputs committed. **Code DONE (2026-12-02)**: `scripts/tools/bbbar_fit.py`, the M5 part of `bbbar_toys.py`, driver `scripts/5b_BBbkg_c_propagation.py` (run by the user), 6 tests; see 3.5 "M5 implementation"; addendum of 2026-12-03 implemented; **run on the ntuples and validated (2026-12-04)**: SR window c block 1.06 / 1.46 %, parameter block 1.07 / 1.53 % (e / μ) |
| M6 | Loader hook and the tuning on the model | M6.1–M6.5 AGREED and IMPLEMENTED (2026-12-04), section 3.6; first run 2026-12-04 not usable; M6.6–M6.8 AGREED as a plan (2026-12-04), M6.6 and M6.7 DONE (2026-12-04), M6.8 DONE (2026-12-05); next the analyst's rerun | M6.1 rewrite, loader `bbbar_io.py`, old script in `Old_scripts/`; M6.2 Minuit only (MIGRAD strategy 1 → 2 → Gauss–Newton start, HESSE, MINOS optional); M6.3 kinematic-2d, CC-comb + WC-comb, joint e + μ, all M2 parameters with priors, ν_nonres in [0, 1], run1 + run2; M6.4 O1 outputs, P2 plots committed, C1 closure; M6.5 old reweighting deprecated, `tuned_weights` helper; fakeD factors 0.87 / 1.0 and `common_cut` dropped. First run: closure failed (rounding noise of the deviance seen by HESSE), data fit failed (θ < −1, negative weights; data/MC difference before the tuning, to B3); M6.6 stable deviance and M6.7 fit robustness DONE (2026-12-04), M6.8 outputs DONE (2026-12-05), next the analyst's rerun |

## 2. Input and output files

| File | Exists | Role |
|---|---|---|
| `Samples/dec/DECAY_BELLE2_rel08.DEC`, `evt_rel08.pdl` | yes | decay file and particle list (lines, daughters, BF_MC) |
| `Samples/dec/pdg_bf_B_2026.json`, `pdg_exceptions.json` | yes | cached PDG values and the 166 hand corrections; `pdg_match.py` turns them into the c |
| `csv_output/b_mode_pdg_table.csv` | yes | one row per (B flavor, final state): c, σ_c, class, PDG ids, decay-file lines; M1 looks every exclusive B decay up here |
| `csv_output/b_mode_pdg_nodes.csv`, `b_mode_isospin_check.csv`, `b_mode_pdg_review.csv` | yes | node totals and feeders (M4 remainders), isospin pairs, review list |
| `csv_output/bbbar_modes_*.csv` (16) | yes | yields per decay mode and side (SR, CC-comb, WC-tight, WC-comb; re-exported 2026-12-02 with the `dm_region` and `sig_bin` columns; the share table above is of the 12 tables of 2026-11-13); test data of M1–M5 and input of B2 |
| `Samples/mc_truth/truth_{mixed,charged}.root` | yes | generator truth of B decays (12 slots, no kinematics): R for ε, class tests |
| `Samples/dec/bbbar_model_norms.json` | yes (M2, 2026-11-30) | generator constants written by `scripts/mc_truth/model_norms.py`: R, n_body counts per PYTHIA cell, class rates |
| `Samples/dec/bbbar_gap_shape_maps.json` | yes (M3, 2026-12-01) | gap-shape ratio maps written by `scripts/mc_truth/gap_shape_toy.py` |
| `Samples/dec/c_common_sources.json` | yes (M4, 2026-12-02), written by `bbbar_toys.write_common_json` from the constants of `bbbar_toys.py` (each with its source) | the 19 common components of M4.2 (BaBar 2011, the LHCb chain, φπ, D species, f₊₋/f₀₀, D_s0\*, B⁰/B⁺ pairs), with the sources they act on and their relative size |
| `csv_output/b_mode_c_sources.csv` | yes (M4, 2026-12-02), written by `pdg_match.py` | each c as a sum of named sources: row (of `b_mode_pdg_table.csv`), mother_pdg, key, a0, source, coef (dc per 1σ of the source) |
| `csv_output/b_mode_c_source_list.csv` | yes (M4, 2026-12-02), written by `pdg_match.py` | the sources: name, kind (pdg, ovr, ext, R, erel, limit, unm, interf), value, relative uncertainty, info |
| `csv_output/bbbar_composition_{shares,distances,leverage}.csv` | yes (B2, 2026-12-01), written by `bbbar_model.py` | model-class fractions per region, the distances D(X, Y) and the leverages |
| toy and eigen-NP output | to create (M5) | name and place fixed in M5 |

## 3. Discussion record

### 3.0 Order and code layout (2026-11-27, agreed 2026-11-28)

*Context.* Piece 4 decided the model; its weights, parameters and toys are still to be coded, and B2 (the
composition study) needs the class codes. This point fixes the order of the coding points and where the code
lives.

Facts that decided it: no lookup from an event to its decay-file row existed (the tuning keys on `dmID`), so
the class function comes first; the scratch source model of 4.2 (session scratchpad of 2026-11-24, `p42/`)
is gone and must be rebuilt as a committed file (targets in the piece-4 facts for 4.2, `docs/B1_PIECE4_REVIEW.md`:
every σ_c within 3 %, transfers CC-comb → SR 0.38 %, CC-comb → WC-comb 0.81 %, yield 1.26 / 1.34 / 1.66 %); the mode tables
hold per-side marginals only (the comb product weight is exact only on the ntuples); the truth files have no
kinematics and no D₁ decays; propagating the toys needs the B5 tuning code, while drawing them does not.

**Decision (2026-11-28): the proposed order and layout, AGREED** (section 1). The same day
`Notebooks/Plotting/csv_output/` moved to `csv_output/` at the repository root (user's request; paths
updated everywhere, outputs unchanged), and `truth_b_decays_summary.csv` was refreshed with the current c
(it dated from 2026-11-20; lower-vertex D± X after c: B⁰ 45.35 → 46.64 %, B⁺ 7.35 → 6.67 %; the N₂/r_s fit
unchanged). First-order consequence for 4.3: the BaBar-matching ε becomes about 0.46 (B⁰, was 0.40) and 0.17
(B⁺, was 0.13) on the D± numbers; to be redone in M2.

### 3.1 M1: line lookup and model class per B decay (opened 2026-11-30)

*Context.* Every piece-4 weight acts on a class of B decays: a c on an exclusive line, N₁/N₂/r_s on the
unmeasured decays, ε/θ/D₁ inside them, r_SL and r_broad+gap on the semileptonic ones. M1 is the function
that turns one B decay of an event (side, b_abs, 7-slot daughter list) into its decay-file row, nominal c
and model class; the weights (M2), the toys (M4) and the B2 composition read its output. The current tuning
has none: it keys on `dmID` = |product of the daughter PDG codes|.

*Facts (2026-11-30; five agents, every BF and yield number recomputed by an independent script that agreed
to 0.1 point; scripts in the session scratchpad `m1/`).*

1. The lookup exists in pieces: `decay_table.classify_decays` decides exclusive or PYTHIA; the row is
   `mode_key` of the stored order (trailing photons removed) in `pdg_match.table_lookup`. Every exclusive
   decay of the 12 tables (932,590 of 1,547,040 weighted candidates) finds its row; the classifier's line is
   in the row's `dec_lines` for 100 % of the weight.
2. `dmID` cannot be the key: sign loss merges signed daughter sets that are different table rows for 19.6 %
   of the yield (e.g. 52790073 = D\*⁻K̄⁰D⁺ and D\*⁻K⁰D⁺); 28 rows overflow int64; one photon handled, ≥ 2
   photons on 1.9 % of the yield.
3. Anti-B rows: B⁻ line 5892 has c 0.194, its partner 4345 c 0.494, with the same BF × c; the B⁻ block swaps
   the two BFs (decay-file issue 1.3). `cp_transfer` gets this right in the table, so the c is read from the
   decay's own row.
4. Neutral B of unknown flavor: exclusive 0.33 % of the yield (57 modes, the B⁰ and B̄⁰ rows have the same c
   for all of them); PYTHIA neutral decays never have a flavor (42 % of the neutral yield), which ε does not
   need (for a neutral B "same" = D±/D\*± whatever the sign).
5. Truncated 7-slot lists: full or truncated 5.0 % of the yield, all PYTHIA (the longest exclusive line has
   6 daughters; in truth photons always come last). N₁ → N₂ changes in 2 of 20,503 truth decays when cut at
   7 slots; estimated class changes ≤ 0.055 % of any table's yield.
6. With the precedence of the decision every row with BF > 0 has exactly one class. Shares per class:
   B decays from generator truth (raw / with c), and yield per region and table (raw / with nominal c, %
   of the column; c of each side's own B, parameters at 1; the comb product weight needs the ntuples).
   The table is in the big-picture section above ("Where the comb and hadB background comes from").

   *Note (2026-11-30, M2-a):* with the D-side rule (a D-side PYTHIA list with 7 filled slots and no stored
   charm is N₁ "rest") about 0.1 % of the comb D yield moves from "other" to "N₁ PYTHIA rest" in every
   region (CC-comb, SR, WC-comb: 0.0 → 0.1 and 0.1 → 0.0 in the table above); no other cell changes by more than 0.05.

7. Points where the records were silent or contradicted each other: every unmeasured hadronic line has
   c = 1 ± 1 in the table (piece-3 point 3.3, the old piece-3 record's section 3.6), while 4.1 does not draw the N₁/N₂ lines (they carry σ on 8.2 %
   of the yield, 212 rows; the charmless lines to be drawn are 0.005 %); which σ_c the toys draw (the 4.1 list
   predates `override` and `ratio`; the PDG-measured gap π⁺π⁻ lines 379/403, 383/407, 4011/4038, 4015/4042
   are `exact`/`node`; broad D\*\*ℓν has σ_c, e.g. D₀\* 0.221 ± 0.276, besides the 86 % r_broad+gap prior;
   half_limit N₁/N₂ lines 4319 D̄₁⁰ρ⁺ c 0.188, 523–526, 2090); N₁/N₂ lines feeding a total whose remainder
   was computed with them at c = 1 (449, 458, 459, 495, 737, 4080, 4108, …; 22 rows, 0.012 % of the yield);
   ψ(3770)K\* lines in N₂ by piece-3 decision 3.3 but "keep c = 1 ± 1" in the 4.4 text (and 593/594 are
   measured, isospin c 0.503); the N₂ prior fitted to ≥ 2 open charm only (`truth_analysis.py`) while the
   class holds charmonium-only decays (0.71 % of B decays in truth, not the 0.45 % of piece-3 point 3.3;
   0.027 % of the yield); no parameter stated for D_s(\*)Kℓν (B⁺ only, 0.03 %), X_uℓν (0.37 %), charmless τ
   and X_s (≈ 0).

*Options (presented 2026-11-30).* (M1-a) the lookup and class map as in the decision (no alternative
recommended); (M1-b) (i) draw by class as in the decision; (ii) also draw broad D\*\* σ_c (double counting
with r_broad+gap); (iii) do not draw the r_SL-class σ_c (loses the D/D\*/D\*\* composition in the
transfers, which matters for CC-comb → WC-comb); (M1-c) (i) keep charmonium-only decays in N₂ and record the
mismatch; (ii) move them to N₁ or to weight 1; (M1-d) (i) weights on comb and hadB only; (ii) the c on every
component now (double counting with the SR template normalizations before B10).

**Decision (2026-11-30): M1-a, M1-b (i), M1-c (i), M1-d (i), AGREED.** Reasons: the table key has none of
the `dmID` problems and reproduces every exclusive decay; drawing by class follows the records (4.1 point
(3), the 4.7 note, piece-3 decision 3.3) and avoids drawing the same rate twice through a σ_c and a class
parameter; the remaining r_SL overlap disappears if B4 makes r_SL free and is listed otherwise; moving
charmonium out of N₂ would reopen piece-3 point 3.3 for a 0.027 % effect; comb and hadB are the components
whose B decays the current tuning already weights.

*User's note on M1-d (2026-11-30).* The tuning uses only control-region data and MC, so if the model is
right it should apply to every event there, not to some components, and the MC should then describe the data
better. Kept as a possible change; the condition (agreed in the discussion) is that the same weights enter the
SR templates at B10, so that CC-comb, WC-comb and SR MC are treated alike; only the candidate's own B can be weighted
for the non-comb components (their other B is not stored); fakeD, fakeL, fakeTracks and continuum have no
reliable B truth. The code takes the component scope as a parameter.

*User's comments on the scope (2026-11-30, after the decision).*
1. The same weights must reach the SR templates: agreed.
2. Truth of the other B outside comb: the reconstruction stores truth only for explicitly reconstructed
   particles; for comb the D and the lepton come from different B, so both daughter lists exist; for the
   other components the second B is fully inclusive and its truth is not stored. More variables can be added
   at the next reprocessing if needed. Question: does the inclusive second B need reweighting? *View given
   (not a decision):* (a) its decays are not selected (unlike the two B of comb, which must make the D and the
   lepton), so a weight there must change only the composition, not the rate: per B flavor the weights must
   average to 1 over all decays (Σ BF·w = 1 at generator level), otherwise a template's normalization moves for
   no physical reason; our model is not rate-conserving by construction (N₁ free, no unitarity rescaling, 4.1
   c1), so a normalized version would be needed; (b) what it changes is everything built from the rest of the
   event: the ROE variables (nROE in the tuning, `kinematic-2d-plus-roe`), the event-shape inputs of the BDTs
   (continuum suppression variables) and so the efficiency per tag-decay class; (c) the size can be estimated
   with comb, where the ℓ-side B plays the role of the inclusive B; a shape change of the ROE variables there
   is the expected effect for the other components; (d) if it matters, the daughter list of the second B for
   all components goes into `docs/NEXT_REPROCESSING.md`, and the normalized weights become part of the global
   weight set of B10 (like the 4.8 HAMMER weights, which also act on both B). *User (2026-11-30):* the second
   B enters only the ROE and the BDT efficiency, not the two fit variables directly, so the effect is minor:
   a **possible future improvement**, not an issue to solve now.
3. Ultimately one model for BBbar events and possibly a simpler one for continuum; generator truth for
   fakeD, fakeL and fakeTracks can be added if needed. *User (2026-11-30):* the focus is the BBbar
   background; continuum and the other components get a simple model or are taken as described by the MC.
4. The fakeD scale factors 0.87 (run1) and 1.0 (run2) are obsolete (old, inconsistent between the runs; one
   reason for Part A): not used any more; the fakeD normalization is to be re-measured with the tuned SR cut.
   The old plan's B.3 was updated accordingly (now `docs/B_DESIGN_REVIEW.md`, section 3 "Target of the CC-comb
   cut optimization"); the factors are still hard-coded in `5_BBbkg_weights_optuna_minuit.py` (to remove in
   M6).

*Implemented (2026-11-30).* `scripts/tools/bbbar_model.py`:
- `ModelTable`: reads `b_mode_pdg_table.csv` and gives every row its model class (`classify_table_rows`,
  precedence of the decision), the parameters that scale it (`m_param`) and the toy rule (`m_draw`: yes,
  inputs for node remainders, ratio for τ lines, no); lookup by (signed flavor, `mode_key`).
- `classify_lists(d, b_abs)`: exclusive or PYTHIA from `decay_table.classify_decays`; exclusive decays get
  their own row (key without trailing PHOTOS photons; flavor-unknown: the B⁰ row, with a warning if the
  B̄⁰ row has another c; since replaced by the BF-weighted mean, see the finding below); PYTHIA decays get N₂
  (≥ 2 open charm or a charmonium; D_s class if a D_s(\*)), N₁ same / other (exactly one open-charm hadron
  and it is a D or D\*: charged D for a neutral B, neutral D for a charged B = same) / rest, or charmless.
- `classify_side` (ntuple columns), `classify_samples` (scope parameter, default comb both B and hadB its B),
  `classify_mode_tables`, `class_shares` (the share table, raw or with c).
- `scripts/tests/test_bbbar_model.py`, 9 tests: class counts of fact 6, the θ family and its direct/rest
  split against the line list of 4.4 (and the 24 conjugate rows), single lines of every class, the toy rules
  (N₁/N₂ rows carry σ but are not drawn; 4319 is N₁ × 0.188; gap π⁺π⁻ lines not drawn), the own-row c of
  5892, flavor-ambiguous decays, the ε rule on synthetic PYTHIA lists, the ntuple wrapper and the scope
  against the table path, and the share table (all 16 × 9 cells of fact 6, raw and with c, reproduced to the
  0.05 rounding; 10 cells in the test). 38 + 15 older tests pass.
- While implementing: the θ "direct" share first used D± or D\*±; 4.4 says D± (411) only (10 direct, 14
  rest rows), corrected before any result was recorded.

*Finding (2026-11-30): flavor-ambiguous final states with different c.* 515 neutral final states are listed
in the same daughter order in both blocks (truly flavor-ambiguous for the classifier); for 509 the two rows
have the same c, for 6 they differ: ρ⁻b₁⁺ / ρ⁺b₁⁻ (1810, 1811 and 3620, 3621: c 1 against 0.234, half_limit),
π∓K±K̄⁰ (1075, 1076 / 2885, 2886: node 3.11 against 1), K∓K\*⁰π± (1215, 1217 / 3025, 3027: node 0.641 against
1). All charmless, BF ~ 10⁻⁶, none in the 12 sample tables (the 57 ambiguous modes there have equal c, fact
4). The exact rule is the BF-weighted mean (BF_B·c_B + BF_B̄·c_B̄)/(BF_B + BF_B̄), the decay coming from either
flavor in proportion to its BF. **Decision (2026-11-30, user): switch to the BF-weighted mean, DONE**
(`bbbar_model._flavor_mean`, exact decay-file BFs; class and toy rule stay those of the B⁰ row; test on
ρ⁻b₁⁺: mean of 1 and 0.234; share table unchanged).

*Side findings for later points (2026-11-30).*
- ε (M2): the agreed charge rule, which includes the upper-vertex D of b̄ → ūcs̄ (2150, 5515), gives
  R = 5.82 (B⁰) / 7.19 (B⁺) from truth, not 6.0 / 7.5; with 6.0 / 7.5 and ε = 0.2 the PYTHIA single-charm rate
  rises by 0.19 / 0.25 % of B decays instead of being kept. Proposal for M2: compute R in the code from truth
  with the same rule.
- The ε sample shares of piece-4 point 4.3 (the piece-4 record's section 3.3; B⁰ "same" 52 / 37 / 49 % of
  CC-comb / SR / WC-comb) are not reproduced (now 29 / 23 / 25 % of the region yield, 40 / 36 / 43 % of the comb D
  side); to be redone in M2 with the refreshed lower-vertex rates. *Correction (2026-11-30, M2 facts):* this
  was a normalization mismatch, not a discrepancy: the 4.3 numbers reproduce exactly (52.11 / 36.97 /
  48.76 %) with comb counted on both sides in the numerator and once in the denominator, i.e. a first-order
  sensitivity, not a share of the yield.
- The yield-by-class table of the old plan (B.13; now `docs/B1_PIECE2_REVIEW.md`, section 2.2 "Yield by
  class in the samples") predates the piece-3 externals (about 3 % of the yield moved from "had. none" to
  "had. exact"), and an exact → node shift of 1–6 points is already in the repository's first commit; update
  when the plan is next revised.

### 3.2 M2: parameterized weights (opened 2026-11-30)

*Context.* M1 gives every B decay a class and a nominal c. M2 turns the piece-4 parameters into weights on
those classes: N₁, N₂, r_s, ε, θ, the PYTHIA slope a, r_SL, r_broad+gap and the three gap nuisances of 4.7, plus
the D₁(2420) weight on the candidate D's chain. The per-B weight is c × the parameters of its class; comb
multiplies its two B, hadB has one; the D₁ factor multiplies the event once. The tuning (B5, wired in at M6)
fits the parameters; B4 tests which of them the data determine.

*Facts (2026-11-30; four agents, the key numbers recomputed by an independent fifth; scripts in the session
scratchpad `m2/`).*
- ε: the record's R = 6.0 / 7.5 counts first-generation lower-vertex charm only (reproduced: 6.0005 /
  7.4814); the agreed definition, and the M1 code, also classify the upper-vertex D of b → ucs̄ (2150, 5515)
  by the charge rule (0.19–0.21 % of B decays), which gives R = 5.8504 / 7.1885 (7-slot code rule; 5.8196 /
  7.1897 with 12 slots). Only the R of the same rule keeps the rate; 6.0 / 7.5 adds +0.156 / +0.246 % of B
  decays at ε = 0.2. Lower-vertex D± X / D⁰ X with the current c (truth): B⁰ 46.64 / 38.39 %, B⁺ 6.67 /
  77.64 %; BaBar-matching ε (4.3 method, slopes recomputed): B⁰ 0.465 ± 0.158 (D±), 0.45 ± 0.14 (D⁰); B⁺
  0.172 ± 0.064 (D±), −0.07 ± 0.20 (D⁰). First order, ε = 0.2 (raw, R of the code): CC-comb −4.41 %, SR −2.86 %, WC-comb
  +1.46 %; after an N₁ refit in CC-comb: SR +0.26 %, WC-comb +5.72 %. The 4.3 table is reproduced with R = 6.0 / 7.5
  (its after-refit column scales the PYTHIA N₁ cells only). Truncated lists: 669 B⁰ (0.129 %) and 221 B⁺
  truth decays have their only charm beyond slot 7 and fall to charmless PYTHIA in the 7-slot code; on the
  comb D side this is 0.11–0.12 % of the yield.
- θ: S_direct/S_rest = 12.5/15.0 (B⁰), 6.5/21.0 (B⁺) ·10⁻³; all 24 family rows have c = 1 ± 1, not drawn;
  rate kept exactly. No starting value in the records. θ = −0.35, first order (raw): CC-comb −2.08 %, SR −2.25 %,
  WC-comb −1.07 %; transfers with a common normalization free −0.17 / +1.0 %, with N₂ free −0.09 / +0.36 %. The
  4.4 row (−0.12 / +0.72 % for "30 % moved") is not reproduced (−0.15 / +0.86 % at θ = −0.30). Line 674 is
  a "rest" line: the prior centre raises the S042.609 closure from 2.95 to about 3.2 (estimate).
- D₁: decay-file lines 9621–9627 (D₁⁺), 9632–9638 (D₁⁰), D\*⁺ 8113–8117 (B(D\*⁺ → D⁺X) = 0.323), D\*⁰ → D⁰
  only; `D_genGMPDG` = `genMotherPDG(1)` (`Recon_scripts/2_Reconstruction.py`:226, 249). D⁺ per D₁ decay:
  D₁⁺ 0.351 → 0.324, D₁⁰ 0.244 → 0.240 with the weights. D₁ among the D-side B daughters: 1.1–1.5 % of the
  yield; effect −0.06 to −0.08 %, transfers ≈ 0.01 % (exact value needs the ntuple columns). The product c
  of the D₁ lines use the corrected table (checked: 368, 4000, 736); the HFLAV override of D₁ℓν and the D₁D_s
  externals use 0.4286 / 0.429 hard-coded.
- r_SL +0.05 (with c): CC-comb +1.83 %, SR +1.80 %, WC-comb +3.40 %. r_broad+gap: 0.86 = 100 % × gap/(broad + gap)
  (0.857); median-1 lognormal +1σ (1.86): +9.2 / +6.8 / +16.1 %; a mean-1 reading would move the central
  value to 0.76.
- Gap nuisances (with c, first order, implemented forms): D/D\* κ = 1: +0.58 / +0.61 / +0.40 %; non-resonant
  ν = 1: −0.03 / +0.15 / +0.46 %; η/ππ κ = 1: −0.86 / −0.86 / −1.16 % (CC-comb / SR / WC-comb). Node remainders (PDG −
  MC after c, per light lepton): S042.311 0.1924 %, S042.312 0.0422 %, S041.418 0.2012 %, S041.419 0.0016 %.
- a: the reweighting model of the old plan (B.6; now `docs/B_DESIGN_REVIEW.md`, section 6 "The reweighting
  model") defines neither n nor n̄. Truth mean n of PYTHIA: 4.75 (exact), 4.68 (7 slots); n > 7 for 4.7 /
  5.0 %. exp(a(n − n̄)) is not rate-conserving (+1.7 to +2.2 % of all B decays at \|a\| = 0.2) and, with a
  per-flavor n̄, moves rate between cells (a = +0.2: N₂ −12 %, N₁ rest −18 %, N₁ other +15 %).
- Unitarity at the starting values (code classes, generator level): total B rate 94.48 % (B⁰), 93.73 % (B⁺);
  N₁ needed 1.134 / 1.170. The record's k = 1.10 / 1.13 rescales all PYTHIA instead.

*Options and recommendations (presented 2026-11-30):* M2-a … M2-h as in the decision table (alternatives
shown: R = 6.0 / 7.5; θ start 0; rounded D₁ weights; mean-1 lognormal; the D/D\* nuisance on the η pair only;
the non-resonant rate not conserved or taken from η + ππ; multiplicative η/ππ; exp(a(n − n̄)) with n̄ per
flavor or per class; two N₁ per flavor).

*SL/ME working group reply (2026-11-30, forwarded by the user) on `docs/SLME_NONRESONANT_DPILNU_NOTE.md`.*
With HFLAV 2023 (PRD 113, 012008, Tables 33–37), B⁰ converted to B⁺ with τ⁺/τ⁰ = 1.076, all pion charges
(× 3/2): inclusive Dπℓν 0.577 ± 0.022 %, D\*πℓν 0.837 ± 0.031 %; resonant Dπ 0.320 ± 0.281 % (D₀\* 0.126 ±
0.285, D₂\* 0.194 ± 0.023), D\*π 0.810 ± 0.027 %; residuals **Dπ 0.26 ± 0.28 %, D\*π 0.03 ± 0.04 %**, both
compatible with zero, so non-resonant D(\*)πℓν stays at zero. Caveat: the D₀\* error is inflated from 0.021 to
0.19 (product) because Belle and BaBar disagree (χ² 11/1); with the HFLAV error the Dπ residual is 0.26 ±
0.04 (5.7σ). D₀\* is an S-wave and close to phase space; EvtGen PHSP misses the V−A structure and the
Goity–Roberts model gives a wrong lepton spectrum. *Checked (2026-11-30):* the arithmetic reproduces (e.g.
Dπ average 0.385 → 0.577; 5.7σ with the HFLAV error). *Assessment:* consistent with M2-e: nominal 0 (the
masked lines), and a one-sided nuisance whose full range is the leftover: our remainders × 3/2 are 0.29 %
(B⁰; 0.31 % in B⁺ normalization) and 0.30 % (B⁺) for Dπ, 0.06 % (B⁰) and 0.002 % (B⁺) for D\*π, i.e. ν = 1 is
about 1σ of their residual. The difference between their 0.26 and our 0.30 is the D₀\* rate: the reply uses
0.126 % (B⁺) = HFLAV, while the xwiki table, and our model since 4.7, use 0.08 %. *Re-read 2026-11-30
(user's question on the 3/2).* The 3/2 is 1/f_π with f_π = B(D\*\* → D(\*)π⁺)/B(D\*\* → D(\*)π) = 2/3 (xwiki,
section B → D\*\*ℓν: the isospin Clebsch–Gordan of an I = ½ state into D(\*)(I = ½) + π(I = 1); the experiments
reconstruct only the charged-pion mode). Both the measured inclusive Dπℓν (charged-pion modes) and the
D\*\* products (Tables 34–37, charged-pion modes) are multiplied by it to get all pion charges; in the
difference it cancels (residual 0.17 % per charged mode). In the reply 0.084 % is the HFLAV product
B(B⁻ → D₀\*⁰ℓν) × B(D₀\*⁰ → D⁺π⁻) and 0.126 % the full D₀\*ℓν rate. In the xwiki HFLAV-2023 table D₁ (0.64),
D₁′ (0.28) and D₂\* (0.32) are full rates (their products × 3/2, as in the reply: 0.405 + Dππ, 0.278, 0.194 +
0.128), and the older tables give D₀\* = 0.28 × 3/2 = 0.42 %; the 2023 D₀\* entry, 0.08 %, equals the product
without the 3/2. So the table's D₀\* is very likely the charged-pion product, and the full rate consistent with
the reply is 0.126 % (B⁺), 0.117 % (B⁰). Our model took 0.08 % as the full rate (4.7). Question (1) to the
group therefore reads: is the D₀\* entry of the 2023 table missing the factor 1/f_π? If yes: D₀\*ℓν +0.046 /
+0.043 % (B⁺ / B⁰), the D(\*)η gap −0.023 % per mode to keep X_c closed, and our Dπ remainder becomes their
0.26 %. Open, for the user to raise with the group: (1) which D₀\* rate the generic-MC recommendation means
(0.08 or 0.126 %; with 0.126 the D(\*)η gap would shrink by about 0.046 % per flavor to keep the inclusive
closed); (2) whether the Dπ leftover is better carried by the D₀\*ℓν lines (S-wave, LLSW form factors) than
by the masked Goity–Roberts lines, given the group's remark on the GR lepton spectrum (a change of carrier of
the ν nuisance; not implemented).

**Decision (2026-11-30, user): M2-a to M2-h AGREED, conditional on the SLME reply being consistent with
them; judged consistent (assessment above).** Reasons: each weight keeps its rate where the decision says so
(checked at generator level), the constants come from the same 7-slot classification the ntuples use, and
the parameters start at their prior centres (4.1 D).

*Implemented (2026-11-30).*
- `scripts/tools/bbbar_model.py`: `PARAMETERS` (start values and priors), `start_params`, `neutral_params`,
  `prior_penalty` (−2 ln prior; N₂, r_s bivariate), `d1_weights`, `ModelWeights` (`side_weight`,
  `d1_weight`, `event_weight`, `slope_norm`; per-row constants: θ ratio, gap D/D\* slope, non-resonant and
  η/ππ terms from `b_mode_pdg_nodes.csv`), `apply_d_side_rule` (applied by `classify_side` and
  `classify_mode_tables` on the D side), `n_body` in the output, `load_classified` and `first_order_change`
  (first-order yield changes from the sample tables).
- `scripts/mc_truth/model_norms.py` → `Samples/dec/bbbar_model_norms.json`: R, the n_body counts of every
  PYTHIA cell per \|B\|, class rates (519,890 B⁰ and 408,758 B⁺ truth decays; D-side rule at generator level:
  669 / 221 decays).
- Tests (`scripts/tests/test_bbbar_model.py`, 14 now): D₁ weights and their rate; R, ε rate and slope rate per
  cell at generator level; θ and each gap nuisance keep the rate per flavor and lepton on the table, and the
  moved non-resonant rate equals the remainders × 3/2; side-weight rules, priors and the D-side rule; first-
  order ε and θ effects reproduce the facts (−4.409 / −2.863 / +1.455 %, −2.075 / −2.247 / −1.069 %).
- Combination of the gap nuisances: g_D/D\* × (c + ν term + η/ππ term), each rate-conserving alone, the
  product to second order.

*Open from M2 (2026-11-30).* (1) The B⁰ and B̄⁰ PYTHIA blocks use different PYTHIA modes on two lines
(2142–2143: PYTHIA 43; 3952–3953: 65 and 63; B⁺ 5509–5510 and B⁻ 7052–7053: 43; the B_s blocks use 65 in
both conjugates, 7449/7904). PYTHIA 8 manual (ParticleDecays; read 2026-11-30 from a GitHub mirror of the
htmldoc, the official pythia.org redirects to pythia8.web.cern.ch, refused by the proxy): 43 = random
multiplicity ≥ 3, 63/65 = fixed multiplicity 3/5. Generator truth shows no effect (B⁰ and B̄⁰ single-charm
PYTHIA multiplicity distributions agree within 0.5 point per bin); listed in
`docs/DECAY_FILE_ISSUES_FOR_BELLE2.md` (6e); no action for the model. (2) The ntuple slot order is taken equal
to the generator order (first 7 daughters), as instructed by the user (2026-11-30). (3) The SLME questions
above.

### 3.3 M3: gap-shape proxy (opened 2026-12-01)

*Context.* Decision 4.7 (d) corrects the gap modes (B → D(\*)ηℓν, D(\*)ππℓν) in rate only and keeps their
release-08 kinematics, with "a gap-model shape nuisance from a proxy reweighting". Release 08 generates them
with flat phase space; the Belle II recommendation generates them through broad D\*\* resonances, where the
lepton is harder. The ntuples store no true kinematics of the comb B, so the shape can only be reweighted in
reconstructed momenta, with maps "recommended model ÷ phase space" made at generator level: a proxy.

*Facts (2026-12-01; four agents, the toy and the source reading checked by an independent fifth; scripts in
the session scratchpad `m3/`).*
- Release 08 (our decay file, byte-identical to basf2 release-08-01 to -03): gap lines 379–388, 403–412
  (B⁰), 4011–4023, 4038–4050 (B⁺), all PHSP; no η or ππ channel in the D₀\*, D₁′ tables.
- Recommended model: the dedicated decay files 1196708000/01, 1196700001–04 and 1296708000/01, 1296700001–04
  (basf2 `decfiles/dec`, identical at main, light-2609-luna, release-08-03): B → D₀\*/D₁′ ℓν with LLSW 0.68
  −0.2 0.3, D\*\* → D(\*)η or D(\*)ππ by phase space. No "D₀\*-gap" aliases exist in basf2. The D(\*)η
  thresholds (2.42 / 2.56 GeV) lie above the D₀\*, D₁′ poles; EvtGen (R02-00 code, GitHub mirror) then draws
  the D\*\* mass from a non-relativistic Breit–Wigner tail cut at threshold. LLSW is a basf2 model
  (`generators/evtgen/models/src/EvtLLSWFF.cc`).
- Toy of both models (generator level; LLSW transcribed; the release-08 side exact phase space), mean p\*_ℓ
  (e): Dη 0.88 → 1.06, D\*η 0.85 → 1.05, Dππ 0.74 → 1.17, D\*ππ 0.71 → 1.15 GeV; leptons above 1.2 GeV
  25 → 39 %, 21 → 40 %, 13 → 49 %, 11 → 47 %; mean p\*_D unchanged for η (narrower), +0.18 / +0.21 GeV for
  ππ; true M_X median 3.20 / 3.30 → 2.54 / 2.76 GeV (η), 3.64–3.71 → 2.42–2.46 GeV (ππ).
- Cross-check suggested by the user (the resonant gap should look like broad D\*\*ℓν with a heavier D\*\*):
  same toy, broad D₀\* → Dπ ℓν and D₁′ → D\*π ℓν: mean p\*_ℓ 1.15 / 1.20 GeV, M_X median 2.36 / 2.48 GeV,
  against the resonant gap 1.06 / 1.06 GeV at 2.54 / 2.76 GeV and the phase-space gap 0.89 / 0.85 GeV. The
  resonant gap sits just below broad D\*\*ℓν (heavier D\*\* by 0.18–0.28 GeV, lepton softer by 0.09–0.15 GeV),
  as expected.
- Size: the gap is about 9 / 7 / 16 % of the CC-comb / SR / WC-comb yield with c, 99 % of the effect on the comb ℓ side.
  With no p\* selection in the regions: CC-comb +0.81 %, SR +0.53 %, WC-comb +1.57 % at s_gap = 1; after r_broad+gap is
  refitted in CC-comb: SR −0.07 %, WC-comb +0.17 %. If CC-comb and SR select differently in p\*_ℓ, CC-comb → SR moves by about
  0.85–1.3 % × the difference of their efficiency slopes per GeV (needs the ntuples).
- Mixing of the gap samples (user's request, 2026-12-01; re-read from BELLE2-NOTE-PH-2025-031 v4.2, the
  R(D\*) note, section 3.2.3, Table 5, light leptons): Dππ = D₁′(Dππ) 1196700001 f = 0.5 + D₀\*(Dππ) 1196700003
  f = 0.5; D\*ππ = D₁′(D\*ππ) 1196700002 0.5 + D₀\*(D\*ππ) 1196700004 0.5; D\*η = D₁′(D\*η) 1196708000 f = 1;
  Dη = D₀\*(Dη) 1196708001 f = 1 (B⁺ the same with 12967xxxxx). The maps use exactly this mixing. Table 6 of
  the same note labels the light modes "Dππ (via D₁′)", "D\*ππ (via D₀\*)", and the text (lines 372–380)
  says the τ gap merges D(\*)ππ into a single resonance because "the 50-50 split assumed for the light modes
  was arbitrary" (Table 7: τ cocktail 1/8 D₁′(Dππ), 3/8 D₀\*(D\*ππ), 3/8 D₁′(D\*η), 1/8 D₀\*(Dη)); the τ gap is
  not in our model (decision 4.7 c). The note's section 5.7 (gap replacement, Table 30) reports that
  replacing the phase-space gap by these samples raised its expected D\*\*ℓν yields by +28 / +44 / +77 % in
  its three B⁰ modes (a selection with a lower bound on the lepton momentum).
- Two 4.7 statements (M_X peak 2.1–2.2 against 2.6 GeV, q² > 4 GeV² 3 against 15 %) are not true-level
  kinematics; corrected in `docs/B1_PIECE4_REVIEW.md`, point 4.7 (correction note of 2026-12-01).

*Options (presented 2026-12-01).* (a) implement the hook now with toy maps, s_gap nominal 0, prior 0 ± 1,
replace the maps later; (b) defer, the shape uncertainty only in the transfer term u; (c) as (a) with nominal
s_gap = 1. The user asked for a simpler explanation first (given: same physics, fewer words).

**Decision (2026-12-01, user): option (a), AGREED.** No basf2 generator job (a relatively minor effect); the
analyst will provide the recommended signal MC of the gap modes later, whose maps replace the toy's.
Correct the 4.7 statements (done).

*Implemented (2026-12-01).*
- `scripts/mc_truth/gap_shape_toy.py` (numpy; 200,000 events per sample, about 5 minutes) →
  `Samples/dec/bbbar_gap_shape_maps.json`: ratio maps f_resonant / f_phase-space in p\*_ℓ and p\*_D per
  (D or D\*, η or ππ, e or μ); 0.1 GeV bins merged until each holds ≥ 1000 phase-space events; densities
  normalized over the full phase space (Σ f_PHSP w = 1). Means of the committed maps (e): Dη p\*_ℓ 0.884 →
  1.060, D\*η 0.848 → 1.054, Dππ 0.736 → 1.171, D\*ππ 0.708 → 1.150 GeV.
- `scripts/tools/bbbar_model.py`: parameter `s_gap` (start 0, Gaussian 0 ± 1); per-row map key;
  `gap_shape_ratio`, `gap_shape_factor`; `side_weight(..., pstar, var)`; `event_weight` passes `ell_CMS_p`
  (NaN, i.e. no factor, for a secondary lepton by `ell_genMotherPDG`) and `D_CMS_p`. The mode tables carry no
  momenta, so the factor is evaluated only on the ntuples (M6). Without the map file the model runs and
  refuses s_gap ≠ 0.
- Test `test_gap_shape` (15 tests in total): every map keeps the rate, the resonant lepton is harder, the
  factor applies only to η / ππ gap rows, primary leptons only on the ℓ side.
- Limits: true p\* stands for reconstructed p\*; no PHOTOS; D\* unpolarised; B⁺ modes use the B⁰ maps; no
  correction of the ROE or missing-mass effects of the η/π products (those need the event-level truth of
  the next reprocessing).

### 3.4 M4: source model of the c and toy generator (opened 2026-12-02)

*Context.* Every measured decay-file line carries a correction c ± σ_c (pieces 2 and 3). After 4.1 the c
are fixed nominal event weights; their σ_c are not fit parameters but are propagated by toys (or their
linear equivalent) through the linearized tuning into the SR prediction (M5). After 4.2 (option b) the
σ_c must be drawn with their correlations: each c is written as a sum of named sources (construction
correlations plus documented common components), and the sources are drawn. M4 builds this source
model and the generator that draws it; M5 uses it. Code: `scripts/tools/bbbar_toys.py` (agreed in 3.0),
inputs `Samples/dec/c_common_sources.json` and `csv_output/b_mode_c_sources.csv` (section 2).

*Plan (proposed 2026-12-02; AGREED by the user 2026-12-02).* Five points, one at a time:

| # | Point | Proposal when the plan was agreed |
|---|---|---|
| M4.1 | How each c is written as a function of named sources | freeze the table structure at nominal; `pdg_match.py` writes `b_mode_c_sources.csv` (row, source, coefficient) with a per-row step (clamp at 0, τ ratio); the full rebuild as a cross-check on about 20 toys |
| M4.2 | The common components (`c_common_sources.json`) | the 4.2 list with the values checked on 2026-12-02, plus the findings below |
| M4.3 | How each source is drawn | Gaussian by default; one-sided for D_s0\*; truncation at 0 where c ≥ 0; 1 ± 1 lines stay nominal (M1 b) |
| M4.4 | Analytic covariance or toys | the exact linear covariance A Σ Aᵀ as the result; about 1000 toys check the non-Gaussian parts |
| M4.5 | What M4 hands to M5 | ∂c/∂source for every row; leading sources kept apart, the rest lumped |

*General facts (2026-12-02; four readers in the session scratchpad `m4/`, re-checked where stated).*

1. **Sizes on the 16 tables** (D_M window, comb with both B decays, first order, every physical BF
   independent; e/μ lines of one PDG entry and conjugates merged; script `m4/numbers/c_leverage.py`):
   yields SR / CC-comb / WC-tight / WC-comb 1.40 / 1.25 / 1.32 / 1.25 %; transfers CC-comb → SR 0.37 %
   (e 0.35, μ 0.55), CC-comb → WC-comb 0.60 %, CC-comb → WC-tight 0.84 %. 350 physical BFs with σ_c are in
   the samples; 13 / 48 of them carry 90 / 99 % of the CC-comb → SR variance (16 / 47 for CC-comb →
   WC-comb). With the B⁰/B⁺ D(\*)/D\*\*ℓν inputs fully correlated (4.6): 0.37 / 0.67 / 0.91 %.
   Against 2026-11-24 (0.38 / 0.81 %): CC-comb → SR agrees; CC-comb → WC-comb is lower mainly because the
   broad D\*\*ℓν and gap lines are no longer drawn since 4.6/4.7 (r_broad+gap carries them; drawing broad
   D\*\* again gives 0.66 %), and the non-resonant D(\*)πℓν lines are masked.
2. **Leading sources, CC-comb → SR** (share of the variance): lines 621 B⁰ → D_s\*⁺D⁻ (c 0.997 ± 0.215,
   exact) 20.5 %; 710 D\*⁻a₁⁺ (1.009 ± 0.212) 12.9 %; 652 D⁻D⁺K⁰ (0.868 ± 0.246, node) 9.9 %; 418 D⁻τν
   (0.976 ± 0.146, ratio) 9.4 %; 697 D⁻a₁⁺ (1.061 ± 0.111, node) 9.2 %; 653/654 D\*⁻D⁺K⁰ 6.7 %; 417 D\*⁻τν
   5.9 %; 619 D⁻D_s⁺ 5.2 %. **CC-comb → WC-comb:** 366/390 B⁰ → D\*⁻ℓν (0.959 ± 0.022) 39.9 %, then 621,
   4206 (B⁺ → D̄\*⁰D⁺K⁰), 368/392 D₁ℓν, 792 D_s1⁺D⁻. By class: measured exact 49 %, node remainders 30 %,
   τ lines 16 % of the CC-comb → SR variance; for CC-comb → WC-comb the r_SL lines 52 %.
3. **Common components, checked against their sources (2026-12-02)**, for M4.2: BaBar 2011
   (arXiv:1011.3929, Table III columns (i) and (j)) 4.5–8.4 % per mode, mean 6.0 %; the φπ rescaling share
   per PDG entry 0.9–10.6 % (B(D_s → φπ⁺) = 4.5 ± 0.4 %, S034.6); D sub-decay BFs of PDG 2026; f₊₋/f₀₀ =
   1.052 ± 0.031 (HFLAV, PDG M047R10), +2.9 % / −2.2 % on B⁰ / B⁺ BFs measured assuming equal production;
   D_s0\* → D_sπ⁰ = (100 +0 −20) % (M172.1); the LHCb values of 2405.00098 and 2212.02717 reproduce the
   exception entries; the PDG constrained-fit correlation matrices exist only in the listing PDFs (B⁰ 24
   parameters, B⁺ 13; parsable). Findings to settle in M4.2: (i) the D_s0\* term is one-sided (c can only
   rise, by 0 to +25 %), the table adds a symmetric 20 %; (ii) three LHCb components are not in the 4.2
   list: an assumed 30 % "D\*\* composition of the D_s\*⁺ mode" on the R\* lines 4183, 4185, 4187, 624,
   626, 628; D_s\*/D_s = 0.9 ± 0.4 (no source) on 4191, 4192, 631, 632; the decay-file
   B(D₂\* → Dπ)/B(D₂\* → D\*π) = 1.50 used in the bridge (not checked against PDG); (iii) S042.266 (line
   655) averages BaBar 2011 with Belle 2007 and BaBar 2006, S041.332 (line 4210) BaBar with Belle 2008, so
   their BaBar common share is about 4 %, not 6 %; (iv) BaBar column (j) contains the D sub-decay BF errors:
   a D-species term must not also act on those 22 rows; (v) 40 rows use PDG fit parameters, not 27.
4. **For M5/M6** (recorded here, decided there): the current tuning fits 5 n-body class weights with no
   priors and no BCS; its objective is a 2D deviance plus α × an nROE shape deviance, whose HESSE is not a
   validated covariance (`scripts/5_BBbkg_weights_optuna_minuit.py:633-636`); its pre-cut lacks
   `ell_p < 4`, which `offline_cut` and the mode tables have; whether the tuning applies the D_M window is
   not settled between `docs/B_DESIGN_REVIEW.md` (section 2) and `docs/PLAN_B_BBBAR_MODEL.md` (section 2).

#### M4.1 How each c is written as a function of named sources (AGREED 2026-12-02)

*Context.* A toy needs, for every table row, its c as a function of a small set of independent inputs
("sources"): one per physical PDG value, external or override entry, τ ratio R, and common component. Rows
that share a source then move together, and a node remainder moves against the lines it subtracts. This
point decides how that function is represented; which common components exist (M4.2) and how each source
is drawn (M4.3) come after.

*Facts (2026-12-02; `scripts/tools/pdg_match.py`, `csv_output/b_mode_pdg_table.csv`, 5017 rows;
re-checked in the code where a line is cited).*

1. **The kinds of c** (rows of all four blocks with BF_MC > 0 / physical BFs, e/μ and conjugates merged):
   exact 595 / 271 (c = V / BF_MC, one PDG id); node 186 / 88; override 128 / 32 (HFLAV 2023 and the
   Belle II xwiki table; B⁰ and B⁺ copies from one isospin average, ratio 1.076; 20 masked rows c = 0 ± 0);
   product 54 / 27 (inverse-variance mean over product nodes); external 44 / 22 (20 LHCb, 2 Belle II);
   ratio 24 / 12 (τ lines: c = R × c_partner × BF_MC(partner) / BF_MC, six R values); nonres 22 / 11;
   half_limit 19 / 9; isospin 6 / 1 (ψ(3770)K⁰ from the B⁺ row); veto 6 / 3; about 3500 rows without a
   measurement at 1 ± 1 (not drawn, M1 b). PDG errors are symmetrized ((err⁺ + err⁻)/2,
   `pdg_match.py:722`); 82 of the 404 PDG ids used have errors more than 5 % asymmetric.
2. **Node remainders** (`pdg_match.py:1160-1215`): c = max(0, (V − Σ_k c_k f_k) / Σ_free f), with f_k =
   BF_MC × P(graph) of the fed lines; a fed line with its own c enters with c_k ± σ_k, one without a c
   with 1 ± 1, a capped one with limit/2 ± limit/2; σ_c adds 0.2 × the subtracted sum in quadrature
   (`F_INTERFERENCE`, line 168). Nodes are done in a fixed order (by body count and relative error), so a
   remainder can use the c of another node row. 89 node entries, 302 feeders (97 node lines, 76 exact, 23
   product, 72 without a c, 24 limits without a c, ...); 8 rows clamped at 0, 38 flagged
   `remainder_unstable` (σ_c > c).
3. **What the node σ_c is made of** (my split of `b_mode_pdg_nodes.csv`, scratchpad `m41/node_var.py`; the
   recomputed σ equals the table σ_c, median ratio 1.000): averaged over the 89 nodes, 65 % of the variance
   is the node's own PDG error, 9 % the measured feeders, 13 % the 1 ± 1 feeders, 13 % the interference
   term. Weighted by the CC-comb → SR transfer leverage: **93 % PDG error, 6 % measured feeders, 1 %
   interference, 0 % from 1 ± 1 feeders** (CC-comb → WC-comb 93 / 5 / 2 / 0 %). For the leading node rows
   652, 697, 653/654, 655: the PDG error is 85–99 %.
4. **τ ratio rows:** σ_c = (relative error of R) × c only (B⁰ → D⁻τν: 0.146 / 0.976 = 15.0 %); the σ of
   the light-lepton partner is not in it. Drawn as R × partner, the row gets 15.2 % and moves with the
   D ℓν line.
5. **A full rebuild works** with perturbed inputs: `build_mode_pdg_table(pdg_table=, exceptions=,
   dec_all=, mode_table=)` takes its inputs in memory; 6.7–7.3 s per call here with the defaults (about 4 s
   with the inputs preloaded, reader's timing), so 1000 toys ≈ 1–2 h. Some choices inside depend on the
   drawn values: the node order and the choice of the product node use relative errors, the cap tests
   raise errors, clamps at 0.
6. **Frozen at nominal, every c is linear in its inputs** except: the clamp max(0, ·) (node, masked and
   limit rows), the τ rows (R × partner, a product), and the product rows through D₁ (the w₂ of the D₁
   table enters 1/pred; w₂ is fixed in `pdg_match.py:1512`, its nuisance is the M2 κ).
7. **What the table already identifies:** `pdgids` (shared by e/μ and the four blocks), `prod_pdgids`, the
   `override:`/`external:`/`ratio:` source strings, `extra_rel`, `flags`, `dec_lines`. Missing for a source
   model: the feeder coefficients of each node (only as text in `b_mode_pdg_nodes.csv`), the link of a τ
   row to its partner and its R, the isospin partner key, the D₁ dependence.

*Options.*

- **(a) Full rebuild per toy:** draw every input, rerun `build_mode_pdg_table`. Exact also beyond first
  order, no new bookkeeping; but 1–2 h per 1000 toys, no analytic covariance, and the structure (node
  order, product choice) can change from toy to toy, so a toy can test a different construction rather
  than a different BF.
- **(b) Linear source table frozen at nominal, with a per-row step** (recommended): `pdg_match.py` writes
  `csv_output/b_mode_c_sources.csv` with rows (table row, source, coefficient) and a per-row step:
  clamp at 0 for node, masked and limit rows; × R for the τ rows. Sources: `pdg:<id>` (one per PDG value,
  so e/μ, conjugates and the four blocks share it), `ext:`/`ovr:<entry>` (B⁰/B⁺ isospin copies share
  it), `R:<pair>`, `interf:<node>` (one per node), `unset:<node>` (the 1 ± 1 and limit feeders of a node,
  one per node, so the table σ_c is reproduced), `erel:<entry>` (the extra relative errors), and the M4.2
  components. The node chain is resolved at write time in the nominal order (exact for the frozen
  construction). Fast (a toy is a matrix product), gives the analytic covariance of M4.4, and the
  coefficients are what M5 needs. Check: (i) with nominal sources it reproduces every c, and with
  independent sources every σ_c of the table (except where M4.2 adds components); (ii) about 20 full
  rebuilds of option (a) agree with it within their structural changes.
- **(c) One source per row, correlations added by hand** (e/μ, conjugates, groups): simplest, but loses
  the node–feeder anti-correlation (6 % of the node transfer variance) and the τ–partner link, and each
  M4.2 component has to be re-entered row by row.

*Recommendation:* (b). In it, the 1 ± 1 feeders stay one `unset:<node>` source per node (0 % of the
transfer variance, kept so the table σ_c is reproduced; the N₁/N₂ lines themselves are not drawn, M1 b),
and the τ rows are drawn as R × partner (15.0 → 15.2 % for D⁻τν).

**Decision (user, 2026-12-02): option (b), AGREED.** Reasons: exact for the frozen construction, fast, it
gives the analytic covariance (M4.4) and the coefficients M5 needs; a full rebuild per toy could change the
construction itself from toy to toy, and one source per row loses the node–feeder and τ–partner links.
Not implemented yet (implementation when the user says so).

#### M4.2 The common components (AGREED 2026-12-02)

*Context.* Decision 4.2 (b) adds, on top of the construction correlations of M4.1, the documented common
components: an uncertainty that several measured c share (one experiment's systematic, one sub-decay BF
used to normalize several measurements, the B⁰/B⁺ production ratio). In the toys each is one source that
moves its rows together. This point fixes the list, the value and rows of each, and how a component
enters a row's σ_c; the result is `Samples/dec/c_common_sources.json`.

*Facts (2026-12-02).* Sizes are first order, % of the comb + hadB yield per 1σ of the component, on the 16
tables (D_M window, both B decays of comb, both conjugate blocks); "T" = change of the transfer CC-comb →
SR / → WC-comb / → WC-tight. Baseline with every physical BF independent: T σ = 0.37 / 0.60 / 0.84 %.
Script: scratchpad `m41/common_sizes.py`. Values re-checked on pdgapi.lbl.gov where marked (✓).

| # | Component | Value and source | Rows | Yield SR / CC-comb | T (CC-comb → SR / WC-comb / WC-tight) |
|---|---|---|---|---|---|
| 1 | BaBar 2011 D(\*)D̄(\*)K common systematic | Table III columns (i) detection/PID and (j) D(\*), K_S BFs + B counting, √(i² + j²) per mode: 4.5–8.4 %, mean 6.0 % (arXiv:1011.3929); line 655 (S042.266 also averages Belle 2007 and BaBar 2006) about 4.2 %, line 4210 (S041.332 also Belle 2008) about 3.9 % | 646–661, 4204–4219 and conjugates (44 rows) | 0.66 / 0.63 | +0.03 / −0.27 / −0.29 |
| 2 | B(D_s → φπ⁺) rescaling inside PDG averages | B = 4.49 ± 0.40 % (S034.6 ✓); PDG rescales each measurement and prints the rescaling as a second error; share of that error per average 0.9–10.6 % (S042.49 5.5 %, S042.50 4.3 %, S042.103 8.5 %, S041.175 8.9 %, S041.177 9.1 %, S042.389 10.6 %, ...); the 20 LHCb lines inherit S042.49 | 619–622, 790, 810, 4178–4181, 4339, 4341, the LHCb lines (64 rows) | 0.78 / 0.65 | +0.13 / −0.17 / −0.33 |
| 3 | D sub-decay normalizations, one per species | PDG 2026: D⁺ → K⁻π⁺π⁺ 1.5 %, D⁰ modes 0.8–3.5 %, D\*⁺ → D⁰π⁺ 0.7 %, D\*⁰ modes 1.4 / 2.5 % (they sum to 1), D_s → K⁺K⁻π⁺ 1.5 %; which D modes each PDG input used is not recorded, so ρ = 1 on every measured hadronic row with that D is an upper estimate | measured hadronic rows by D content | D⁺: 0.33 / 0.29 (0.18 / 0.17 without the BaBar rows) | D⁺: +0.04 / −0.11 / −0.16 (without BaBar rows: +0.01 / −0.06 / −0.10); the others ≤ 0.04 |
| 4 | Υ(4S) production ratio | f₊₋/f₀₀ = 1.052 ± 0.031 (M047R10 ✓), f₀₀ = 0.4861 (M047R12 ✓); a BF measured assuming equal production moves by ±1.5 % (B⁰ up, B⁺ down) per 1σ; the PDG errors of such measurements do not contain it; modern measurements already use the measured fractions, so it is an upper estimate | measured hadronic rows (exact, node, product, nonres) | 0.38 / 0.37 | +0.01 / −0.10 / −0.17 (on all drawn rows, the semileptonic included: −0.01 / +0.20 / +0.26) |
| 5 | D_s0\*(2317) → D_sπ⁰ | (100 +0 −20) % (M172.1 ✓); the decay file has 1.0; the table adds a symmetric 20 % to the σ_c, but c ∝ 1/B can only rise (0 to +25 %) | 790, 791, 4339, 4340 and conjugates | 0.08 / 0.08 (for +12.5 %) | 0.00 / −0.02 / −0.04 |
| 6 | LHCb external component model | inside each external error (the `reason` of each entry): S042.49 9.8 % (all 20 lines); D\*\* fit fraction per state (2405.00098, 2212.02717); R\* = 1.32 ± 0.16 (the 6 D_s\*⁺ lines); "D\*\* composition of the D_s\*⁺ mode, ± 30 %" (the same 6 lines); D₁ sub-decay 10 % (the 4 D₁ lines); bridge 30 % (8 three-body lines); D_s\*/D_s = 0.9 ± 0.4, assumed (4 lines); the B⁰ lines are isospin copies of the B⁺ ones | 623–632, 4182–4192 and conjugates (40 rows) | S042.49: 0.24 / 0.23; composition 30 %: 0.30 / 0.28; bridge: 0.20 / 0.21 | each ≤ 0.015 / ≤ 0.016 / ≤ 0.06 |
| 7 | PDG constrained-fit correlations | only in the 2026 listing PDFs (B⁰ 24 parameters, B⁺ 13; parsable); 40 rows use a fit parameter; the large ρ (D\*ℓν–D\*τν 40 %) act on rows that are HFLAV overrides or τ ratios, where they do not apply | 40 rows | +0.02–0.03 (4.2) | < 0.01 (4.2) |
| 8 | B⁰/B⁺ semileptonic inputs (4.6) | B⁺ = 1.076 × B⁰ ± 2 % (HFLAV isospin averages): one override entry shared by both, plus an independent 2 % isospin-ratio source on B⁺ (reproduces σ_c: B⁺ D̄\*⁰ℓν 0.960 ± 0.029 = 0.022 ⊕ 2 %) | the r_SL and τ rows | – | with ρ = 1: T 0.37 / 0.67 / 0.91 (fact 1 of 3.4) |

Further facts: (a) components 1, 2, 3 and 6 are already inside the quoted errors (BaBar's systematic, the
PDG second error, each measurement's systematic, the external's error), so adding them on top would count
them twice; component 4 is not in any quoted error; component 5 is in the table as a symmetric 20 %.
(b) BaBar column (j) contains the D sub-decay BF errors of those 22 modes, so component 3 must not act on
them as well. (c) The piece-3 refit of N₂, r_s held the LHCb externals fixed; r_s is anti-correlated with
them (ρ ≈ −0.3, estimated in 4.2; r_s is a tuning parameter with a prior).

*Options.*

- **How a component enters a row:** (A1) carved out of the row's σ_c (the row keeps σ_c; its independent
  part becomes √(σ_c² − (r·c)²)) for components already inside a quoted error (1, 2, 3, 6), added on top
  for the one that is not (4), and component 5 replacing the symmetric 20 %; (A2) every component added on
  top (upper bound, double counts 1, 2, 3, 6).
- **The list:** (L1) all eight as in the table; (L2) only those that move a transfer by ≥ 0.05 % (1, 2,
  3 D⁺, 4), the others left independent inside each σ_c.

*Recommendation:* A1 with L1, and in detail: 1 with the per-mode shares (4.2 % for 655, 3.9 % for 4210);
2 as one source with the per-entry shares; 3 one source per species, per row the PDG relative error times
the number of such D in the final state, not on the 22 BaBar rows; 4 one source, ±1.5 % anti-correlated
B⁰/B⁺, on the measured hadronic rows only (not on the HFLAV overrides, which use measured fractions, nor
on the LHCb externals), nominal c unchanged; 5 one common one-sided source (its draw rule in M4.3); 6 the
components as written in each entry's reason, one source each, the B⁰ copies sharing the B⁺ sources; 7
not included (below 0.01 % on every transfer; recorded); 8 one shared override source plus the 2 %
ratio source. The r_s–external correlation (c) is left to M5, where the r_s prior enters the tuning.

**Decision (user, 2026-12-02): A1 with L1, AGREED, with the details of the recommendation.** Components 1,
2, 3 and 6 are taken out of the σ_c of their rows (the table σ_c are kept); component 4 is added on top
(±1.5 %, B⁰/B⁺ anti-correlated, measured hadronic rows only, nominal c unchanged); component 5 replaces the
symmetric 20 % by one common one-sided source; component 3 does not act on the 22 BaBar rows; component 7
is not included (< 0.01 % on every transfer); component 8 is one shared override source plus a 2 % ratio
source; the r_s–external correlation goes to M5. Reasons: it keeps the quoted errors without double
counting, and the full list costs little once the source table of M4.1 exists. Implemented 2026-12-02 (see "M4 implementation").

#### M4.3 How each source is drawn (AGREED 2026-12-02)

*Context.* With the source table of M4.1 and the components of M4.2, a toy draws every source once and
maps the draws to the c of all rows. This point fixes the distribution of each kind of source and what is
done with an unphysical c < 0. Under M4.4 (if the analytic covariance becomes the main result) these rules
matter for the toys only, which check the non-Gaussian parts.

*Facts (2026-12-02; per physical BF on the 16 tables, scratchpad `m4/numbers/c_leverage_bf.csv`).*

1. **Most of the variance is in moderate errors.** Share of the transfer variance (CC-comb → SR / →
   WC-comb / → WC-tight) by σ_c/c of the row: ≤ 10 %: 18 / 60 / 46 %; 10–30 %: 79 / 32 / 45 %; 30–50 %:
   1.1 / 6.3 / 8.4 %; 50–100 %: 1.2 / 0.9 / 0.4 %; > 100 %: 0.4 / 0.6 / 0.3 %. Rows with σ_c/c ≤ 30 % (190 of
   348 BFs) carry 91–97 %; for them P(c < 0) of a Gaussian is below 0.04 %.
2. **Large relative errors** (120 BFs above 50 %) are mostly the charmless lines at 1 ± 1 (85) and limits;
   the largest in the transfers: line 594 ψ(3770)K_L 0.50 ± 0.35, 4216 D⁺D⁻K⁺ (node) 0.43 ± 0.48, 4191
   D_s\*⁺D⁻π⁺ (LHCb) 0.21 ± 0.12, 4162 ψ(3770)K⁺ 0.53 ± 0.37; each ≤ 0.03 % per σ on a transfer.
3. **Asymmetric PDG errors** are symmetrized in the table (`pdg_match.py:722`). PDG ids with an asymmetry
   above 10 % carry 0.1 / 0.3 / 0.4 % of the transfer variance; above 20 %, none. The leading rows (621,
   710, 652, 697, 653/654, 619, 730, 686, 655) have symmetric errors.
4. **Existing conventions:** node remainders are clamped at 0 (`max(c_raw, 0)`, `pdg_match.py:1205`); the
   M1 (b) rule draws the charmless lines as 1 ± 1 or limit/2 ± limit/2 truncated at 0; the masked rows are
   c = 0 ± 0 (not drawn).
5. **D_s0\* → D_sπ⁰ = (100 +0 −19.8) %** (M172.1, checked 2026-12-02): the PDG central value is the upper
   edge. Drawn as B = 1 − |N(0, 0.198)|, the four lines get c × 1/B: mean factor about 1.20, nominal at
   B = 1. Their whole effect is 0.08 % of the yield per +12.5 % (M4.2 table).

*Options.*

- **Shape of a source:** (S1) Gaussian with the symmetrized σ for every source except D_s0\*; (S2)
  asymmetric (bifurcated) Gaussians where PDG gives asymmetric errors; (S3) lognormal for sources with a
  relative error above 30 %.
- **c < 0:** (P1) clip each row at 0 after the map (the per-row step of M4.1, as the table already does for
  nodes and M1 (b) for the charmless lines); (P2) redraw the toy (truncated Gaussian), which also shifts the
  mean of the others.
- **D_s0\*:** (D1) one-sided as in fact 5, nominal c unchanged (PDG central value); (D2) also move the
  nominal c to the mean (+20 % on these lines).

*Recommendation:* S1, P1, D1. Fact 1 and 3 show that the shape and the asymmetries change less than 2 % of
the transfer variance; clipping follows the conventions the table already uses; the PDG central value
stays the nominal, as for every other line. Toys: a fixed seed, the number of toys set in M4.4.

**Decision (user, 2026-12-02): S1, P1 and D1, AGREED.** Every source Gaussian with the symmetrized σ, a
row with c < 0 clipped at 0 after the map, the D_s0\* source one-sided (B = 1 − |N(0, 0.198)|) with the
nominal c at the PDG central value; fixed seed. Reasons: facts 1 and 3 (shape and asymmetries < 2 % of the
transfer variance), and the clip follows the conventions of the table. Implemented 2026-12-02.

#### M4.4 Analytic covariance or toys (AGREED 2026-12-02)

*Context.* Two ways give the covariance of the c and, through M5, of the SR prediction: the linear
covariance A Σ Aᵀ from the source table (exact to first order, no noise), or toys (draws, then the spread).
This point decides which is the result handed to M5 and which is the check, and how many toys.

*Facts (2026-12-02).*

1. **What is not linear:** the clip at 0 (P1) and the node clamp, which touch rows carrying at most
   1.6–2 % of the transfer variance (M4.3 fact 1); the D_s0\* one-sided source (0.08 % of the yield); the
   τ rows R × partner (second-order term σ_R σ_partner ≈ 15 % × 2.3 %); the comb event weight c_D-side ×
   c_ℓ-side (second-order cross term, both σ small). All the rest is linear in the sources.
2. **Toy precision:** with N toys the relative error on a σ is 1/√(2N) (1000 toys: 2.2 %; 500: 3.2 %), on
   a correlation about 1/√N (1000: 3 %). Eigenvectors with small eigenvalues are unstable in toys
   (noise), exact in the analytic form.
3. **Cost:** with the M4.1 table a toy is a sparse product (about 5000 rows × about 1000 sources):
   milliseconds; the full rebuild (option a of M4.1) takes 4–7 s per toy and is kept for about 20 toys as
   the structural check.
4. **Practice:** the Belle II R(D\*) note (BELLE2-NOTE-PH-2025-031) used 500 weight variations and a PCA
   (SysVar) for its BF systematics (`docs/B1_PIECE4_REVIEW.md`, section 4).
5. **D_s0\* in the analytic form:** with D1 the nominal is the upper edge; its variance about the nominal
   is 0.198² (the half-Gaussian's second moment about 1), its variance about its own mean 0.198² (1 − 2/π)
   = 0.119².

*Options.*

- **(a) Analytic as the result, toys as the check** (recommended): Cov = J A Σ Aᵀ Jᵀ handed to M5; 1000
  toys (fixed seed) check it: every transfer and yield σ must agree within the toy precision (about 3 %),
  and the toy mean shift (clips, D_s0\*) is reported; a larger difference is investigated, not averaged.
  D_s0\* enters the analytic form with its second moment about the nominal (0.198).
- **(b) Toys as the result** (500–1000, PCA of the toy spread), the analytic form as the check: follows
  the SysVar practice, carries the non-linear parts directly, but has toy noise in the eigen-NPs.
- **(c) Analytic only:** no check of the non-linear parts.

*Recommendation:* (a): the non-linear parts are below 2 % of the variance, so the exact form loses nothing
and gives noise-free eigen-NPs; the toys keep a check on it and on the code.

**Decision (user, 2026-12-02): option (a), AGREED.** The analytic covariance J A Σ Aᵀ Jᵀ is the result
handed to M5; 1000 toys (fixed seed) check it (every yield and transfer σ within about 3 %, the toy mean
shift reported, larger differences investigated); D_s0\* enters the analytic form with its second moment
about the nominal (0.198; for c ∝ 1/B this is 0.319 c, see the implementation); the 20 full rebuilds of M4.1 stay as the structural check. Implemented 2026-12-02.

#### M4.5 What M4 hands to M5 (AGREED 2026-12-02)

*Context.* M5 propagates the c uncertainties through the linearized tuning into the SR prediction and
turns the result into eigen-NPs for the SR prior. This point fixes what M4 delivers for that: in which
form, at which level (sources, rows, or already reduced), and where any truncation happens.

*Facts (2026-12-02).*

1. **What M5 needs** (from the tuning reader, 3.4 fact 4 and `docs/B_DESIGN_REVIEW.md`, section 3): per
   region and bin, the derivative of the predicted yield with respect to each source, ∂ν_i/∂s =
   Σ_row (∂ν_i/∂c_row) A_row,s, and the same for the tuning parameters (from `ModelWeights`). ∂ν_i/∂c_row
   needs the ntuples: one weighted histogram per row (an event enters through its D-side row and, for comb,
   its ℓ-side row), filled in one pass over the events by the row index `m_row` of M1. On the mode tables
   only region totals exist (as in `leverage`).
2. **Size:** 614 table rows (350 physical BFs) appear in the samples; about 850 sources (565 PDG ids in
   the table, 32 override and 22 external entries, 6 R, one interference and one 1 ± 1 source per node
   (89 each), the extra relative errors and about 40 common components). A dense rows × sources matrix in
   σ units is below 40 MB; `scipy` is not installed here, so dense numpy (or a list of (row, source,
   coefficient) entries) is the simple form.
3. **The sources are independent and of unit variance** after M4.1–M4.3 (all correlations are in A), so
   Cov(c) = A Aᵀ with A in σ units; a source vector maps to δc by one product (plus the clip of P1 in toys).
4. **Concentration:** 13 / 48 BFs carry 90 / 99 % of the CC-comb → SR variance (region totals); per bin of
   the tuning variables other rows can matter, which only the ntuples show.
5. **Shared NPs at B10:** decision 4.2 keeps the sources that also act in the SR fit (f₊₋/f₀₀, the D
   branching fractions, the D(\*)ℓν inputs) shareable with it; that needs named sources, not eigenvectors.

*Options.*

- **(a) The full source model, truncation in M5** (recommended): M4 hands `b_mode_c_sources.csv` and a
  `bbbar_toys.SourceModel` with the nominal c per row (keyed by `m_row`), A in σ units, the source names
  and kinds, `delta_c(source_vector)` and `toys(n, seed)`; M5 builds the per-row templates, projects to
  sources and decides how many eigen-NPs to keep, at the level of the SR prediction where it matters.
- **(b) Truncate in M4:** keep the leading K sources by their effect on the region totals, lump the rest
  into one source per region; smaller input to M5, but the ranking uses totals, not the bins, and the
  lumped part loses its correlations.
- **(c) Hand only the row covariance** (614 × 614): M5 decomposes it; simple, but the source names are
  lost, so nothing can be shared with the SR fit at B10.

*Recommendation:* (a): exact, small, and it keeps the named sources needed at B10; every reduction is
then made once, in M5, on the quantity that enters the SR prior.

**Decision (user, 2026-12-02): option (a), AGREED.** M4 hands the full source model (`b_mode_c_sources.csv`
and `bbbar_toys.SourceModel`: nominal c per row keyed by `m_row`, A in σ units, source names and kinds,
`delta_c`, `toys(n, seed)`); every truncation into eigen-NPs is made in M5. With this, all five points of
M4 are decided; implementation when the user says so. The user asked on the same day what M5 means, since
the BBbar study works in the control regions (answer recorded in 3.5, context).

#### M4 implementation (DONE 2026-12-02)

*What was coded (the user said "implement M4", 2026-12-02).*

- **`scripts/tools/pdg_match.py`** (M4.1): wherever a c is set, its linear expression in named sources is set
  too (`lin`: source → dc per 1σ; `a0`: the c before the clamp of a node remainder). Sources: `pdg:<id>`
  (one per PDG value), `ovr:`/`ext:<mother>:<key>` (e and μ share them), `R:<source>` (B⁰ and B⁺ share it),
  `erel:` (extra_uncertainty), `limit:` (half_limit), `unm:` (1 ± 1), `interf:<node>`; a node subtracts
  every line with that line's own sources (also the 1 ± 1 and limit/2 lines, so it moves against them);
  τ rows = R × partner; isospin copies and CP transfers scale their source's expression. The table itself
  is unchanged (`c`, `sigma_c`, `how` identical). New outputs: `csv_output/b_mode_c_sources.csv` (5735
  entries), `b_mode_c_source_list.csv` (2377 sources). The linear σ equals the table σ_c on every row except
  the 24 τ rows (partner added: B⁰ → D⁻τν 15.0 → 15.2 %) and 4 node rows whose inputs share a source
  (lines 453/2263 and 4083/5626, by up to 5 %).
- **`scripts/tools/bbbar_toys.py`** (M4.2–M4.5): the component constants with their sources and
  `write_common_json` → `Samples/dec/c_common_sources.json` (19 components); `SourceModel` (A = dc/dz in σ
  units for every row of the mode table, only the rows that M1 (b) draws; components applied as carve,
  add, merge or pair); `sigma`, `covariance`, `delta_c`, `toys(n, seed)`; `yield_gradients` and
  `yield_sigmas` on the sample tables; `toy_check`; `rebuild_check` (full rebuilds of the PDG table).
- **Tests** `scripts/tests/test_bbbar_toys.py` (8, about 1 minute); the other suites unchanged: 38 / 15 / 16.

*Choices made in the implementation (not decided points; for review):*

1. The 22 BaBar 2011 shares and the 12 φπ shares are applied to PDG ids (`BABAR_2011`, `PHI_PI`); 11 of the
   12 φπ ids are used in the table (S041.28 is not).
2. D species: per PDG value, the relative error times the number of such D in its measured final state (a
   D\* counts also as a D⁰, a D₁/D₂\* as a D\*⁺; a parent decayed in the description is replaced by the first
   alternative of its decay); D⁰ is taken as 1.5 % (its modes have 0.8–3.5 %).
3. The LHCb chain follows the reasons of the exception entries: S042.49 (9.8 %, linked to the source
   `pdg:S042.49` itself, so the LHCb lines inherit its φπ share), R\* (12.1 %) and the 30 % composition on
   the D_s\*⁺ lines, the D₁ 10 %, the bridge (the part of 4189 beyond 4186) on the 8 three-body lines,
   D_s\*/D_s (44 %); the fit fractions take what is left. Where an entry's quoted error is smaller than its
   named parts in quadrature, the fit fraction is trimmed (7 entries: the D₁′ and three-body π⁰ lines and
   their B⁰ copies).
4. f₊₋/f₀₀ acts on the rows of kinds exact, product, node, nonres and isospin that are not semileptonic,
   with the sign of the B whose BF was measured (+1.51 % for S042, −1.44 % for S041 ids); not on externals,
   overrides or τ rows, even where they share a PDG source (the LHCb lines through S042.49). For the most
   precise modes it raises σ_c by up to 26 % (e.g. B⁺ → J/ψK⁺, σ_c 1.9 %).
5. D_s0\*: the four 20 % extra uncertainties merged into one one-sided source; toys use c / B with B = 1 −
   0.2 |z| (clipped at 0.2); the analytic column is the second moment of c about the nominal, 0.319 c.
6. B⁰/B⁺ pairs (the HFLAV overrides by isospin partner, and the LHCb B⁰ copies): a common source with the
   smaller of the two remaining relative errors, the rest independent (B⁰/B⁺ D\*ℓν: 2.24 % common, ρ 0.75).
7. A τ line of a broad D\*\* state keeps its R only (its partner is under r_broad+gap, not drawn).
8. Yield gradients use the weight per unit c (rows clamped at c = 0 keep their gradient).

*Before / after* (16 tables, D_M window, % of the comb + hadB yield; "independent" = the reader's sizing of
fact 1, every physical BF independent):

| Quantity (all channels; e / μ) | independent | construction (M4.1) | with components (M4.2) |
|---|---|---|---|
| transfer CC-comb → SR | 0.37 | 0.370 (0.354 / 0.546) | **0.384** (0.357 / 0.619) |
| transfer CC-comb → WC-comb | 0.60 | 0.601 (0.572 / 0.617) | **0.752** (0.713 / 0.768) |
| transfer CC-comb → WC-tight | 0.84 | 0.872 (0.892 / 0.815) | **1.057** (1.069 / 0.988) |
| yield CC-comb / SR / WC-comb / WC-tight | 1.25 / 1.40 / 1.25 / 1.32 | 1.29 / 1.46 / 1.32 / 1.45 | **1.78 / 1.97 / 1.70 / 1.76** |

Leading sources of the CC-comb → SR variance: B⁰ → D_s\*⁺D⁻ (S042.103) 15.8 %, the φπ rescaling 11.8 %,
D\*⁻a₁⁺ (S042.87) 10.7 %, R(D) 10.4 %, R(D\*) 8.1 %, D⁻a₁⁺ 7.7 %, D⁻D⁺K⁰ 7.2 %, BaBar 2011 common 4.4 %. Of
CC-comb → WC-comb: the common B⁰/B⁺ D\*ℓν part 37.9 % (all B⁰/B⁺ pairs 46.5 %), BaBar 2011 19.6 %, φπ 4.9 %,
f₊₋/f₀₀ 1.4 %. Every LHCb part is below 0.4 % of any transfer variance; the D species below 1 %.

*Checks.* (i) Toys against the analytic σ: 1000 toys give ratios 0.962–1.001 (toy precision 2.2 %; the
yields move together, one set of toys); 4000 toys with two seeds give 0.986–1.016 on every yield and
transfer; linear toys (no clip) agree with the analytic σ within their 1.1 % precision, the clips change a
transfer by less than 0.5 %. Toy mean shift (clips, D_s0\*): +0.08 to +0.17 % on the yields, at most 0.08 %
on the transfers. (ii) 20 full rebuilds of the PDG table with drawn inputs: every drawn row whose
construction did not switch agrees exactly with the frozen linear model (deviation 0, clipped at 0 on both
sides), except the τ rows (R × partner, second order: median 0.014 σ_c, at most 0.20 σ_c); 0–6 rows per toy
switch construction (B⁺ → K⁺ℓℓ and K\*⁺ℓℓ between two PDG nodes of the same size, already flagged
`node_ambiguous`; f₀(1500)K⁰ between its two PDG entries), which the frozen model keeps at nominal by design.

*Independent review (2026-12-02, two readers) and what changed.* Found and fixed before this record: f₊₋/f₀₀
reached the LHCb externals through S042.49 (with the B⁰ sign on the B⁺ lines) and 38 semileptonic rows
(now restricted by row kind, choice 4); the 1 ± 1 and limit lines subtracted in a node were one lumped
`unset:` source, independent of their own rows (now each with its own source); the overflow cap trimmed
the 30 % composition on lines 4183/624 (now the fit fractions are carved last); the D-species count missed
the B-level D of descriptions with a sub-decay; the D_s0\* analytic column was 0.2 c instead of the second
moment 0.319 c; rows clamped at 0 had no yield gradient; three tests could not fail on what they named
(now strict). Effect of the fixes on the transfers: at most 0.003 percentage points.



### 3.5 M5: propagation into the SR prior (opened 2026-12-02)

*Context (also the answer to the user's question of 2026-12-02).* Every fit of Part B happens in the control
regions; nothing is fitted in the SR and no SR data are looked at. But the purpose of the tuning is the SR:
(1) the model parameters (N₁, ε, r_broad+gap, ...) are fitted in CC-comb (and WC-comb), with every decay line
at its nominal c; (2) the same per-decay weights are applied to the comb + hadB MC that makes the SR
templates (B10); (3) the weights are not exact, so the SR comb + hadB templates get a prior, a few NPs in the
pyhf fit. M5 computes the part of that prior that comes from the c: when a c moves by its uncertainty, the
control-region prediction changes, the tuning refits and the parameters absorb most of it, and the SR template
changes directly and through the refitted parameters. What survives is the "transfer" (CC-comb → SR 0.384 %
on the totals, M4). M5 linearizes this for every M4 source and condenses it into eigen-NPs. It uses MC only;
the SR fit variables enter only through the template shapes.

*Facts (2026-12-02; two readers in the session scratchpad `m5/`, numbers recomputed here).*

1. **Region totals** (mode tables, D_M window, nominal c; script `m5/yield_level.py`): σ of the SR comb + hadB
   yield from the c before any tuning 1.90 / 2.14 / 1.96 / 2.13 % (run1 e / run1 μ / run2 e / run2 μ); after a
   free normalization fitted in CC-comb 0.34 / 0.67 / 0.40 / 0.51 %; after a refit of N₁ alone 0.64 / 1.07 /
   0.69 / 0.99 % (N₁ moves the SR yield by only 0.65–0.75 of its CC-comb change). So what the tuning fits
   decides what survives.
2. **Correlations** of the surviving SR change (after a free normalization): run1–run2 0.96 (e), 0.95 (μ);
   e–μ 0.42–0.72. Eigenvalues of the 4 × 4 covariance: 81.5 %, 17.3 %, 0.9 %, 0.3 %: on the totals two NPs
   carry 99 %. Per bin of the SR fit variables more can matter; only the ntuples show it.
3. **What the documents fix:** 4.1 (b3): the c are fixed in the tuning, their uncertainty goes through the
   linearized tuning into the SR prior as "a few eigen-NPs", shared with the SR physics templates at B10; the
   linearization is the Fisher-gradient form of `docs/B_DESIGN_REVIEW.md` section 3 (σ_B/B = √(gᵀCg)/B_SR);
   M4.5: the full source model is the input, every truncation is made in M5; M4.2: the r_s–LHCb correlation
   (ρ ≈ −0.3) enters here; 4.2: the sources also present in the SR fit (f₊₋/f₀₀, D branching fractions,
   D(\*)ℓν) stay shareable. The design review proposes one normsys per eigenvector; the 4.8 SR to-do list names
   "the BBbar eigen-NPs of 4.1" without a modifier type.
4. **Not decided anywhere:** which fit is linearized (CC-comb alone or joint with WC-comb) and which
   parameters are free or constrained (B4/B5); yield or shape (normsys or histosys); how the c block combines
   with the uncertainty of the tuned parameters (the HESSE block); the number of NPs and their split per
   channel, run or region; where u × D (B6) goes; the output file.
5. **The SR fit today** (`scripts/tools/fitting.py`, `Notebooks/3_fitting_cabinetry_2d_SR.ipynb`): 2D
   B0_recMissM2 × p_D_l, SR (D_M window) and D_M-sideband channels; e and μ in separate workspaces, run1 and
   run2 merged; comb and hadB are separate templates with only a staterror; only normsys and staterror
   modifiers exist; bins with MC below a threshold are dropped, so the bin list depends on the templates.
   To-do items for B10 (not M5 anomalies; the SR fit is preliminary): the tuned BBbar weights and the PID
   weights are not applied to the SR templates yet; `create_workspace` has no hook for extra modifiers.
6. **Needs the ntuples:** every per-bin derivative (one weighted histogram per decay row and per parameter);
   on the mode tables only region totals exist. The code can be written and tested on the mode tables and on
   small synthetic templates; the user runs it on the ntuples.

*Proposed plan (2026-12-02; to agree).*

| # | Point | Proposal |
|---|---|---|
| M5.1 | What is linearized | the tuning objective as M6/B5 will define it (regions, bins, parameters, priors), through one shared function, so M5 and the tuning cannot diverge; tested with CC-comb + WC-comb and the current parameter set |
| M5.2 | Yield or shape | per bin of the SR fit (shape and yield), delivered as per-event weight variations so that the SR templates are rebuilt with their own bin mask; a yield-only summary beside it |
| M5.3 | Combination with the tuned parameters | two blocks: the c block (from the M4 sources, refit included) and the parameter block (the tuned parameters' covariance); independent by construction; the r_s–LHCb correlation as a joint prior |
| M5.4 | Truncation and split | one eigen-decomposition over all SR channels (e, μ; run1, run2 if the SR fit splits them), NPs kept up to 99 % of the variance, the rest lumped into one; the sources shared with the SR fit kept named |
| M5.5 | Output and tests | a file per eigen-NP and SR sample (comb, hadB), the code in `bbbar_toys.py`, tests on the mode tables and synthetic templates |

*Plan (AGREED by the user 2026-12-02):* the five points above, in that order; M5 before M6.

#### M5.1 What is linearized (AGREED 2026-12-02)

*Context: what "linearized tuning" means.* The tuning finds the parameters θ (N₁, ε, r_SL, ...) that make the
predicted control-region histograms ν(θ, c) agree best with the data n: it minimizes the Poisson deviance
D = 2 Σ_bins [ν − n + n ln(n/ν)] plus the prior penalty. M5 asks: if the true c were c₀ + δc instead of the
nominal c₀ (which the tuning keeps fixed), how far would the fitted θ move, and how wrong would the SR
prediction be? Answering it exactly would need one full refit per source (about 2000). For small δc the
answer is linear: the data move by J_c δc (J_c = ∂ν/∂c, from the events of each decay line), the fit
compensates by δθ = H⁻¹ J_θᵀ V⁻¹ J_c δc, with J_θ = ∂ν/∂θ, V = diag(ν) (the Poisson variances) and
H = J_θᵀ V⁻¹ J_θ + the prior precision (the curvature of the fit, the inverse of its covariance). The SR
prediction made with the nominal c and the refitted θ then misses the truth by
δY_SR = J_θ,SR δθ − J_c,SR δc. With δc = A z (M4), every source z gets its SR miss, and the covariance of the
misses over all sources is the c block of the SR prior. Everything is evaluated on MC (Asimov: n = ν at the
nominal point), as decided for the target ("only MC enters"); nothing depends on the data. The same
J_θ and H also give the uncertainty of the tuned parameters themselves (J_θ,SR H⁻¹ J_θ,SRᵀ, the parameter
block of M5.3).

*The question of M5.1:* which objective is linearized: regions, bins and variables, parameters (free or with a
prior), and the other ingredients of the tuning fit (MC statistics, contamination nuisances).

*Facts (2026-12-02; illustration on the region totals, no bins: scratchpad `m5/lin_demo.py`; σ of the SR
comb + hadB yield from the c, e / μ).*

1. **The answer depends on the fit.** No tuning: 1.92 / 2.13 %. A free overall normalization in CC-comb:
   0.36 / 0.62 %. N₁ alone: 0.66 / 1.04 %. All M2 parameters with their priors (k_d1 and s_gap need the
   ntuples; a and ν held fixed, below), CC-comb alone or CC-comb + WC-comb: 0.66 / 1.03–1.04 %, i.e. the same
   as N₁ alone: with only totals, the data can move only the free parameter, the others stay at their priors.
2. **On totals the parameters stay prior-dominated:** the parameter block on the SR yield is 1.74 / 2.08 %,
   larger than the c block. The constraining power must come from the shapes (the bins), which only the
   ntuples give; the totals illustration is a lower limit of what M5 has to handle, not an estimate.
3. **Degeneracies and boundaries:** with totals only, N₁ and the slope a are degenerate (both free; the
   matrix H is singular); bins separate them (a changes the multiplicity, hence the shapes). ν_nonres sits on
   the boundary of its half-Gaussian prior (nominal 0): a linear expansion is not defined there.
4. **The tuning today** (`scripts/5_BBbkg_weights_optuna_minuit.py`): CC-comb only, per lepton channel, run1 +
   run2 together; 2D B0_recMissM2 (20 bins, −4 to 10) × p_D_l (20 bins, 0.2 to 4) with a fixed mask of bins with
   raw MC ≥ 1, plus α × a shape-only nROE deviance (15 bins); 5 class weights, no priors, no MC-statistics
   term; Optuna then Minuit. M6 replaces the weights by `ModelWeights` and `prior_penalty`.
5. **What the design leaves to B4/B5:** the joint CC-comb + WC-comb fit (AGREED in principle), the fit model
   (kinematic-2d, kinematic-2d-plus-roe or missm2-roe-2d, all allowed, I10), contamination nuisances θ_k and
   Barlow–Beeston-lite (PROPOSED), which parameters are free or constrained (B4 Fisher run).
6. **Per event the derivatives are exact:** an event's weight is a product over its B decays, linear in each
   c, so ∂w/∂c_row = w / c_row for each of its B decays of that row (w with c = 1 where c = 0); and J_θ follows
   from `ModelWeights.event_weight` (analytic, or a small finite step).

*Options.*

- **(a) One shared objective** (recommended): one function builds ν(θ, c) and the deviance from per-event
  inputs for a given configuration (regions, variables and bins, parameters and priors, optional MC-statistics
  and contamination terms); the M6 adapter minimizes it, M5 differentiates the same function. M5 then works
  for whatever B4/B5 choose and is rerun when they change; reference configuration for tests: CC-comb +
  WC-comb, the 2D kinematic bins of today, all M2 parameters with their priors.
- **(b) A frozen reference configuration in M5 only**, revisited at B5: quicker now, but two codes that must be
  kept equal.
- **(c) Region totals only:** possible now on the mode tables, but fact 2 shows it misses what matters.

*Recommendation:* (a), with: the linearization point at the start values on Asimov MC now, recomputed at the
tuned point at B8 with the same code; H in the expected (Gauss–Newton) form, exact on Asimov; a parameter at a
boundary (ν_nonres at 0) held fixed in the linearization, recorded as such; MC-statistics and contamination
terms included exactly when the objective includes them; validation by a few full nonlinear refits with
shifted c once the ntuples and the tuning exist.

**Decision (user, 2026-12-02): option (a), AGREED, with the details of the recommendation.** One shared
objective function (ν(θ, c) and the deviance for a configuration of regions, bins, parameters with priors and
optional MC-statistics / contamination terms) is minimized by the tuning (M6) and differentiated by M5;
linearization at the start values on Asimov MC now, recomputed at the tuned point at B8; H in the expected
(Gauss–Newton) form; ν_nonres held fixed at its boundary; a few full refits with shifted c as the validation once
the ntuples and the tuning exist. Reference configuration for the tests: CC-comb + WC-comb, the 2D kinematic bins
of today, all M2 parameters with their priors.

#### M5.2 Yield or shape (AGREED 2026-12-02)

*Context.* A c moves events of some decay modes, and those modes sit in different places of the SR fit plane
(MissM2 × p_D_l): a semileptonic second B, for example, gives the lepton a different momentum than a hadronic
one. So the SR miss of M5.1 can change the shape of the comb + hadB templates, not only their size. In pyhf a
size-only uncertainty is a normsys (one factor per sample and channel), a shape uncertainty a histosys (an
up and a down template per bin). This point decides which one M5 delivers, and in what form.

*Facts (2026-12-02).*

1. **The SR fit** (`scripts/tools/fitting.py`, `Notebooks/3_fitting_cabinetry_2d_SR.ipynb`): 2D B0_recMissM2 ×
   p_D_l, fine binning (MissM2 10 + 30 bins, p_D_l about 50 bins), flattened over the bins whose total MC is at
   least 10 (`bin_threshold`), so the bin list depends on the templates and is not returned; a D_M-sideband
   channel next to the SR; e and μ separate workspaces, run1 + run2 merged; comb and hadB separate templates;
   only normsys and staterror modifiers exist today.
2. **The size of the shape effect is unknown here:** the mode tables have no kinematics; the per-bin
   derivatives need the ntuples (M5 fact 6). The class compositions differ between regions and sides (pies of
   2026-12-02), and r_broad+gap, ε and r_SL move the transfers by 1–7 % (B2), so shape effects are plausible
   but not measured.
3. **Per event, every NP is a weight factor:** for an eigen-NP k (a direction u_k in the sources), an event's
   relative weight change is f_k = Σ over its B decays (A_b u_k)/c_b, plus the refit term
   Σ_p (∂ ln w/∂θ_p) δθ_p,k (M5.1). Templates filled with w (1 ± f_k) are the up and down variations, in any
   binning and mask, in the sidebands too. Linear, so up and down are symmetric.
4. **Practice:** the Belle II R(D\*) note (BELLE2-NOTE-PH-2025-031, part 1) used normsys + histosys from a PCA
   of 500 weight variations for its branching-fraction systematics (`docs/B1_PIECE4_REVIEW.md`, section 4).

*Options.*

- **(a) Shape and yield, delivered as per-event weight factors** (recommended): M5 returns, per eigen-NP, a
  function (and the coefficients behind it) that gives f_k for any candidate table with the M1 class columns;
  the SR code fills the up and down templates with its own binning and mask and enters them as histosys (with
  the yield part as normsys, as pyhf does for histosys + normsys); M5 also writes a yield-only table per NP and
  SR channel for checks.
- **(b) Per-bin arrays on a fixed bin list:** simpler to read in, but tied to one binning and mask, which the SR
  code chooses from the templates.
- **(c) Yield only (normsys):** fits today's workspace code as it is, but drops any shape effect, which cannot
  be shown to be small without the ntuples.

*Recommendation:* (a): it carries the shape, is independent of the SR binning, and with the yield table it still
gives the normsys numbers if the shape turns out negligible (decided then, from the ntuples).

**Decision (user, 2026-12-02): option (a), AGREED.** M5 delivers, per eigen-NP, the per-event weight factor f_k
(c shift of the candidate's B decays plus the refit term); the SR code fills the up / down templates w (1 ± f_k)
with its own binning, mask and sideband channel, entered as histosys + normsys with one name per NP in every
channel; plus a yield-only table per NP and SR channel. The user asked how the shape is evaluated: on the SR
candidates themselves, by filling the SR histograms with those weights (shape = bin ratio up / nominal); the
refit term needs the same weighted histograms in the tuning regions. No new ntuple variables are needed (the
daughter slots of both B, D_genMotherPDG, D_genGMPDG, D_CMS_p, ell_CMS_p, ell_genMotherPDG, the fit variables,
total_PIDweight, B_D_ReChi2 are all in the variable lists of `utilities.py`).

**Rule (stated by the user, 2026-12-02): Belle II requires that analysts run data and MC themselves; they are
not passed to agents. Toys and truth CSV tables are allowed.** So the M5 code is written and tested here on the
mode tables, truth tables and synthetic samples, and the user runs it on the ntuples (the M5.5 question of where
it runs is settled by this rule).


#### M5.3 Combination with the uncertainty of the tuned parameters (AGREED 2026-12-02)

*Context.* The SR comb + hadB prior has two parts. (1) The **parameter block**: the tuned parameters θ are known
only to their fit uncertainty (data statistics, priors, later MC statistics and contamination terms):
C_θ = H⁻¹ from the tuning fit, propagated to the SR templates as J_θ,SR C_θ J_θ,SRᵀ; this is the "HESSE block of
the model parameters is the prior for the SR" of `docs/B_DESIGN_REVIEW.md` section 3. (2) The **c block** of
M5.1: the miss caused by the c, after the refit. This point decides how the two are combined into NPs.

*Facts (2026-12-02).*

1. **Independent by construction:** the c are fixed in the tuning (4.1 b3), so the c block depends on the
   sources z only, and the parameter block on the data fluctuations and the priors only; their covariances
   add. One exception: the r_s–LHCb correlation (fact 4).
2. **Sizes on the region totals** (M5.1 fact 2, prior-dominated, so upper values): parameter block 1.74 / 2.08 %
   of the SR yield (e / μ), c block 0.66 / 1.04 %. With the bins both shrink, the parameter block most.
3. **Where each block is evaluated:** the parameter block on Asimov MC now (expected), on the data fit at B8;
   the c block on Asimov MC always (it is the effect of the c, not of the data).
4. **The r_s–LHCb correlation** (decision 4.2 and M4.2): the piece-3 refit of N₂, r_s held the 20 LHCb
   externals fixed; through the inclusive D_s X constraint r_s is anti-correlated with them, estimated
   σ(r_s) ≈ 0.07 from this, ρ ≈ −0.3 (4.2 facts; the refit was not re-run; `scripts/mc_truth/p32_prior_scan.py`
   is the piece-3 script). The LHCb parts carry at most 0.6 % of any transfer variance (M4).
5. **pyhf:** a normsys or histosys has an independent unit-Gaussian constraint; correlated parameters must
   therefore enter as eigenvectors (rotations) of their covariance, whichever option is chosen.
6. **The tuning is per lepton channel** (B2.5; today's script too), but most parameters are the same physics
   for e and μ (r_SL, N₂, θ, ε, ...). Fitted separately, the prior-dominated directions would look independent
   between e and μ in the SR, although they are one physical quantity. This is a point for M5.4 and B5 (joint
   e + μ tuning with shared parameters, or a correlated treatment), recorded here because it decides what C_θ is.

*Options.*

- **(a) Two blocks, each rotated to its own eigen-NPs** (recommended): `bbbar_c_eig_k` from the c block
  (M5.4 truncation; its named sources stay available for sharing at B10) and `bbbar_par_eig_k` from C_θ (at most
  one per tuned parameter); the r_s–LHCb correlation entered as a shift of the r_s prior centre with the LHCb
  sources (r_s → r_s + β z_LHCb, β from a rerun of the piece-3 refit, or from the 4.2 estimate), which puts its
  effect into the c block.
- **(b) One combined covariance and one set of eigen-NPs:** fewest NPs, but mixes data-driven and c-driven
  directions, so the block from the data fit (B8) and the c block can no longer be updated or shared separately.
- **(c) As (a), with the r_s–LHCb correlation neglected and recorded** (its effect is below 0.6 % of the
  transfer variance).

*Addendum to fact 4 (2026-12-02, from `scripts/mc_truth/p32_prior_scan.py`):* the piece-3 constraint is
r_s = (D_s X − M_s) / (N₂ (U_s + f_s P)), with M_s the rate of the measured D_s-producing lines after c (the LHCb
lines among them; B⁰: M_s = 5.68 %, U_s = 3.97 %, P = 8.16 % of B decays; f_s scanned 0–0.4). So β follows
analytically for every M4 source: δr_s = −δM_s / (N₂ (U_s + f_s P)), with δM_s the source's change of M_s;
no refit is needed, only f_s enters (its piece-3 range).

*Recommendation:* (a), with β computed per source from this relation (f_s at its piece-3 central value, the
range as a check).

**Decision (user, 2026-12-02): option (a), AGREED.** Two blocks, each rotated to its own eigen-NPs:
`bbbar_c_eig_k` (the c block, refit included; its named sources stay available for B10) and `bbbar_par_eig_k`
(the covariance of the tuned parameters, at most one per parameter); the r_s–LHCb correlation enters the c block
as a shift of the r_s prior centre, δr_s = −δM_s / (N₂ (U_s + f_s P)) per source, f_s at its piece-3 central
value, its range as a check. Open for M5.4 / B5: the e–μ correlation of the parameter block (fact 6).

#### M5.4 Truncation and split (AGREED 2026-12-02)

*Context.* The c block is a covariance over every bin of every SR channel (MissM2 × p_D_l, SR and D_M sidebands,
e and μ, comb and hadB): thousands of bins, driven by about 2000 sources. The SR fit needs a handful of NPs.
This point decides how the block is decomposed, how many eigen-NPs are kept, what happens to the rest, which
sources stay named instead of being rotated, and over which channels one decomposition runs.

*Facts (2026-12-02).*

1. **Rank:** the c block is (bins × sources) · (bins × sources)ᵀ, so its rank is at most the number of sources
   (about 2160); an SVD of the bins × sources matrix gives the eigen-NPs directly. The parameter block has at
   most 13 directions.
2. **Concentration on the totals** (M5 fact 2): after a free normalization, two eigenvalues carry 99 % of the
   4 × 4 (run × lepton) covariance (81.5 %, 17.3 %); run1 and run2 are 0.95–0.96 correlated, e and μ 0.42–0.72.
   Per bin, unknown until the ntuples are run.
3. **What matters for the fit is the size compared with the statistical precision of each bin:** a direction
   of 1 % on a bin with 10 % statistical error is irrelevant, the same on a bin with 0.5 % is not. A
   decomposition of the raw covariance ranks directions by their size in events, not by their effect on the fit.
4. **The SR fit today** has e and μ as separate workspaces and run1 + run2 merged; an NP name used in both
   workspaces is correlated only in a combined fit. The decomposition can run over all channels together; each
   workspace then uses its part of every NP (correct variance in each channel; the e–μ correlation needs the
   combined fit).
5. **Sources that also act in the SR fit** (4.2, M4.5): f₊₋/f₀₀, the D sub-decay BFs, the B⁰/B⁺ D(\*)ℓν inputs. In
   the c block they carry: CC-comb → SR transfer variance f₊₋/f₀₀ 0.2 %, D species below 0.3 %, the B⁰/B⁺ pairs
   2.3 % (M4); CC-comb → WC-comb much more (pairs 46 %). Whether the SR fit gets NPs for them is a B10 question.

*Options.*

- **Metric:** (M1) decompose the covariance in units of the expected statistical uncertainty of each SR bin
  (all components, Asimov), so the eigenvalues rank the effect on the fit; (M2) the raw covariance in events.
- **How many:** (K1) keep eigen-NPs until 99 % of the (whitened) variance, at most 20; (K2) a fixed number.
- **The rest:** (R1) its yield part as one normsys per SR channel, its shape part dropped and the dropped fraction
  recorded; (R2) dropped, fraction recorded; (R3) one extra NP along the remainder's largest direction.
- **Named sources:** (S1) the sources of fact 5 kept out of the rotation, delivered as their own NPs
  (`bbbar_c_src_<name>`), so B10 can tie them to the SR fit's own NPs; (S2) everything rotated.
- **Split:** (P1) one decomposition over all SR channels (e, μ; SR and sidebands; comb and hadB; runs if the SR
  fit splits them); (P2) one per lepton channel.

*Recommendation:* M1, K1, R1, S1, P1; the parameter block (at most 13 directions) kept whole. The truncation is
redone when the tuning configuration changes (B5) and at the tuned point (B8).

**Decision (user, 2026-12-02): M1, K1, R1, S1, P1, AGREED.** The c block is decomposed in units of the expected
statistical uncertainty of each SR bin (all components, Asimov); eigen-NPs kept until 99 % of that variance, at
most 20; the rest: its yield part as one normsys per SR channel, its shape part dropped and the dropped fraction
recorded; f₊₋/f₀₀, the D sub-decay BFs and the B⁰/B⁺ D(\*)ℓν sources kept out of the rotation as their own NPs
(`bbbar_c_src_<name>`); one decomposition over all SR channels (e and μ, SR and sidebands, comb and hadB, runs if
split); the parameter block kept whole; the truncation redone when B5 changes the configuration and at B8.

#### M5.5 Output, code and tests (AGREED 2026-12-02)

*Context.* The last point of M5: what the code is, where it lives, what it writes, and how it is tested here
without the ntuples (Belle II rule of M5.2: the user runs it on data and MC).

*Facts (2026-12-02).*

1. **Code layout agreed in 3.0:** `bbbar_model.py` (M1–M3, B2), `bbbar_toys.py` (M4, M5). The shared objective
   of M5.1 is used by M5 and by the tuning (M6), so it is not M5-only code.
2. **What the run needs on the user's machine:** the classified candidates (`bbbar_model.classify_samples`) of the
   tuning regions and of the SR channels, with the columns listed in M5.2; the tuning configuration (regions,
   variables, bins, parameters, priors); the source model of M4 (in the repository). Only comb + hadB enter per
   event; the other MC components of the tuning regions enter as fixed histograms (c and θ do not act on them).
3. **What it produces** is aggregated numbers only, no events: the linearization (H, C_θ, the refit δθ per
   source), the eigen-NPs (eigenvalues, source-space vectors, kept fraction, the remainder per channel), the
   named-source NPs, and a yield table per NP, SR channel and sample. The SR template code then needs one
   function that turns these into the per-event factors f_k for its own candidates.
4. **The tuning outputs today** go to `BBbkg_weights/*.json` (whitelisted in `.gitignore`), written by
   `scripts/5_BBbkg_weights_optuna_minuit.py`.
5. **What can be tested here:** synthetic candidate tables (B decays drawn from the table rows, random
   kinematics), on which a full nonlinear refit can be compared with the linearization; the mode-table totals,
   which must reproduce the M5.1 facts; the eigen-decomposition (orthogonality, kept fraction, named sources
   excluded); the per-event factors against the linear prediction. scipy is not installed here, so the test
   refit is a small Newton (Gauss–Newton) loop in numpy.

*Options.*

- **Code:** (C1) the shared objective in a new module `scripts/tools/bbbar_fit.py` (used by M5 and the M6
  adapter), the propagation in `bbbar_toys.py` (`propagate`, `eigen_nps`, `event_factors`), and a driver the user
  runs, `scripts/5b_BBbkg_c_propagation.py`, that loads the trees as the tuning script does (cut → BCS, PID
  weights, classification) and writes the outputs; at M6 the tuning script and the driver share the loader;
  (C2) everything in `bbbar_toys.py` and the driver folded into the tuning script at once (M6 work done now).
- **Outputs:** (O1) `BBbkg_weights/bbbar_c_nps_<config>.json` (linearization, eigen-NPs, named NPs, remainder) and
  `BBbkg_weights/bbbar_c_nps_<config>_yields.csv`; (O2) the same under `csv_output/`.
- **Tests:** (T1) `scripts/tests/test_bbbar_fit.py` (objective, its derivatives against finite differences,
  the Newton refit) and more tests in `test_bbbar_toys.py` (linearization against full refits on synthetic
  samples, the totals of M5.1, eigen-NPs, named sources, factors).

*Recommendation:* C1, O1, T1.

*Question for the user:* the outputs are aggregated numbers (no candidates), like the sample tables already in
`csv_output/`. May they be committed and read by the agent (to check them and to write the record), or should
they stay on the user's machine with only a summary passed on?

**Decision (user, 2026-12-02): C1, O1, T1, AGREED; the outputs may be committed** (and read by the agent). The
shared objective in `scripts/tools/bbbar_fit.py`; the propagation (`propagate`, `eigen_nps`, `event_factors`) in
`bbbar_toys.py`; the driver `scripts/5b_BBbkg_c_propagation.py`, run by the user on the ntuples (loader shared
with the tuning script at M6); outputs `BBbkg_weights/bbbar_c_nps_<config>.json` and `..._yields.csv`, committed;
tests `scripts/tests/test_bbbar_fit.py` and more in `test_bbbar_toys.py`. With this, all five points of M5 are
decided; implementation when the user says so.



#### M5 implementation (code DONE 2026-12-02; first run by the user pending)

*What was coded (the user said "implement M5", 2026-12-02).*

- **`scripts/tools/bbbar_fit.py`** (M5.1): `Term` (one histogram: region, variables and edges, cut, kind
  'poisson' or 'shape', weight α), `Part` (the comb or hadB candidates of a term), `Objective`: ν(θ, c), the
  deviance (Poisson + `prior_penalty`), `jac_theta` (central differences), `jac_rows` (exact per event: an
  event's weight is linear in the c of each B decay; the same row on both sides gives c², also exact), the
  expected Fisher F = Σ α Jᵀ V⁻¹ J + ½ ∇² prior (covariance = F⁻¹), and a Gauss–Newton `fit`. Fitted by default:
  every M2 parameter but ν_nonres (held at its boundary). `bbbar_model.ModelWeights.side_weights` returns the
  per-side factors (event weight unchanged, to 1e-15).
- **`scripts/tools/bbbar_toys.py`** (M5.1–M5.5): `propagate` (per tuning fit: F, C = F⁻¹, the refit
  Δ = F⁻¹ (G + K B), the r_s truth shift B, and per SR term and component D = J_z − J_θ (Δ − B), "truth minus
  prediction" per source); `rs_beta` (M5.3); `eigen_nps` (M5.4: whitening by √(total expected events), named
  sources out, SVD, 99 % or 20, remainder per SR term, parameter block per channel); `np_yields`;
  `write_np_outputs` / `load_np_outputs` (JSON with a fingerprint of the source model); `event_factors` (M5.2:
  dw per candidate and NP; the SR code fills base × (w ± dw)); `validate_refits` (full nonlinear refits).
- **Driver `scripts/5b_BBbkg_c_propagation.py`** (run by the user): loads each region as its notebook does (CC-comb:
  `MC_<ch>_comb`, derived variables, `lgb_comb` → BCS on the stored probabilities; WC-comb: `B0_wc_<ch>`, BDT
  evaluated, `lgb_comb` → BCS; SR: `MC_<ch>_loose`, BDT evaluated, `lgb_tight` → BCS, no D\* veto, as Part A),
  PID weights in every region, no π⁰ weights, MC × 0.25, run1 + run2; reference configuration of M5.1; SR terms
  D_M window and sidebands with the binning of the preliminary SR fit, the bins with at least 10 expected events
  (M5's own rule; changed 2026-12-03, see the answers below); writes
  `BBbkg_weights/bbbar_c_nps_<tag>.json`, `..._yields.csv` and the validation CSVs.
- **Tests** `scripts/tests/test_bbbar_fit.py` (6, about 2 minutes): derivatives against finite differences;
  the refit recovers the truth; the linearization against full nonlinear refits (parameters and SR miss within
  10 %, the r_s–LHCb path within 5 %); eigen-NPs (orthonormal, kept fraction, named sources out), JSON round
  trip, event factors reproduce the template change; β and M_s; a dry run of the driver pipeline on synthetic
  samples. Other suites: bbbar_model 16, bbbar_toys 8 pass (pdg_match, decay_table unchanged).

*Facts from the implementation.*

1. **M_s reconciled with piece 3:** counting the upper-vertex D_s⁺ of the measured lines (D_s⁺, D_s\*⁺, D_s0\*⁺,
   D_s1(2460)⁺; not D_s1(2536)⁺, which decays to D(\*)K), M_s = 6.650 % (B⁰) / 6.815 % (B⁺); without the LHCb
   lines (moved into "measured" on 2026-11-20) 5.683 / 5.779 %, the piece-3 inputs of 2026-11-19 (5.683 / 5.784).
   σ(r_s) from the c sources through β: 0.092 (f_s = 0.2; the JSON lists f_s = 0 and 0.4 too); the largest single
   source is the φπ rescaling.
2. **Synthetic dry run** (not representative of the real samples): SR c block 0.5–0.7 % of the comb + hadB yield,
   parameter block about 2.4 %; the 20-NP cap binds (random kinematics spread the variance); the validation
   refits agree with the linearization to better than 0.4 %.

*Independent review (2026-12-02, two readers) and what changed.* Fixed before this record: the validation refit
built its truth at θ₀ instead of θ₀ + B z (36 % "disagreement" for sources with β ≠ 0, 0.7 % once fixed);
`rs_beta` counted D_s1(2536) instead of D_s1(2460) (evt.pdl names); the driver's SR mask used raw counts instead
of the fit's weighted rule; the driver's SR lacked the D\* veto of the SR fit notebook; minor: a warning when r_s
is not fitted, the parameter-NP numbering per channel, reproducible seeds in the tests, stricter test assertions
(the r_s–LHCb path against a refit, the SR miss in the dry run). Checked correct by the reviewers: the Fisher and
deviance conventions (F equals ½ of the Hessian of the deviance to 3·10⁻⁷), the shape-term Jacobian, the c
derivatives (5·10⁻¹³), propagate against full refits, eigen_nps against a brute-force decomposition, the
side_weights refactor.

*Questions and to-do items for the user (2026-12-02; the SR fit is preliminary, so these are not anomalies).*

1. **BCS in the SR fit notebook:** `Notebooks/3_fitting_cabinetry_2d_SR.ipynb` (cell 5) selects the SR with
   `query(lgb_tight)` only; since the `MC_*_loose` trees are without BCS (2026-12-01), its templates have several
   candidates per event, unlike the decided SR chain (`lgb_tight` → BCS, B2.3) and the exported SR tables. The
   driver follows the decided chain. Is the notebook still to be updated?
2. **SR fit weights and samples:** the fit uses neither PID nor π⁰ weights, scales D\*\*ℓν broad by 1.435 and the
   gap by 0, and its e and μ cells exclude different templates (e excludes D\*\*ℓν, D\*τν, D\*\*τν, the gap; μ does
   not). The driver's SR mask approximates the fit (all generic MC × 0.25); B10 must use the fit's own mask.
3. **π⁰ efficiency correction:** applied to the SR MC (3_Plot_norm), not to CC-comb or WC (6_Plot_BBbkg, 5_Plot_WC);
   the driver follows the notebooks. For the tuning (M6/B5) the regions should be treated alike.

*Answers of the user (2026-12-03) and what changed in the driver (same day).*

1. The SR fit notebook is outdated; the correct SR chain is `lgb_tight` → BCS (as the driver does).
2. `Notebooks/3_fitting_cabinetry_2d_SR.ipynb` is very preliminary (Asimov only, most systematics missing): an
   incomplete reference, not a template. The SR is blind and studied on MC only, so far without correction
   weights; the control-region study compares data and MC and needs the corrections (as in Part A).
   *Changed:* the driver no longer copies the notebook: the SR has no D\* veto (as Part A,
   `bdt_cut_optimization.load_candidates`, and the SR sample tables) and the SR bins are M5's own rule (at least 10
   expected events, all MC, base weights). PID weights are kept in every region, the SR included, so that CR and SR
   predictions carry the same MC weighting in the transfer (to revisit if the user prefers the SR without them).
3. The π⁰ weights are not ready and are only needed for the D\* veto region, not part of this work. *Changed:* no π⁰
   weights in the driver.

#### M5 addendum: binning, MC statistics, the other components (2026-12-03)

*Context.* After M5 was coded, the user asked (2026-12-03) to use the automatic binning of Part A and why the
MC statistics were missing, and whether the BBbar model applies to the other components. In the reference
configuration of M5.1 every component other than comb and hadB was a fixed histogram.

**Decisions (user, 2026-12-03), AGREED, not implemented yet.**

1. **Binning:** the automatic rule of Part A (`bdt_cut_optimization.auto_cr_bins`: BCS candidates of the
   region in the D_M window, data and MC together, unweighted; each axis from the 0.1 % to the 99.9 % quantile,
   rounded outward to 0.5 (MissM2) and 0.1 (p_D_l), 20 bins per axis, overflow folded into the edge bins) for
   CC-comb and WC-comb; the same rule on MC only for the SR (blind). Every binning is written to the outputs.
2. **MC statistics:** Barlow–Beeston-lite: bin variance ν + Σw² in the linearization; the closed-form factor per
   bin in the tuning fit (no extra parameters). With MC at 4 × data it adds about 25 % to each bin's variance.
3. **The other components, in the control regions** (in the SR the model stays on comb + hadB only). The model
   applies to every BB̄ event whose B decays are known:

   | Component | B decay weighted by the model | Normalization |
   |---|---|---|
   | comb | both B | model |
   | hadB, signal and normalization modes (Dτν, D(\*)ℓν, D\*\*ℓν, gap; other signal) | the one B that made the D and the lepton | model (no separate contamination prior: r_SL, r_broad+gap and the c carry it) |
   | other TDTl | none: a check category that must contain no candidate (user, 2026-12-03); the driver stops if it is not empty | – |
   | fakeL (real D, misidentified lepton) | the B of the D | no extra prior; the misidentification systematic comes later from the PID fake-rate uncertainty of the Belle II framework (to-do) |
   | fakeD from BB̄ (`B0_isContinuumEvent == 0`) | the lepton's B, when the lepton is real | free, one per region and channel, fitted with D_M-sideband histograms of each region in the same fit (as in the SR fit) |
   | fakeTracks (BB̄) | none (one can't tell which particle is real) | prior 20 % |
   | every qq̄ event (`B0_isContinuumEvent == 1`: continuum, qq̄ fake D, qq̄ fakeTracks) | none (no B) | prior from the off-resonance sample (Part A's partition by event origin) |

4. **Fact stated by the user:** the daughter-slot columns are filled for every candidate whose D or lepton is real
   and comes from a B decay; they are empty for fakeTracks and for particles matched to the Υ(4S) or to Geant4
   secondaries. An empty side gets the class `no_b` and weight 1 in `bbbar_model`, so no special case is needed.

5. **PID corrections (user, 2026-12-03):** applied in every region, the SR included (the user first asked for the
   control regions only, then corrected it the same day).

*Implemented (2026-12-03):* `bbbar_fit.py` (groups, `Norm` free / normsys with a shape term, Barlow–Beeston-lite,
`auto_edges` = Part A's rule, overflow folded), the driver (every component assigned as in the table; fakeD
normalizations with the D_M-sideband terms; priors read from the stored file, checked against the current cut),
`scripts/5a_continuum_priors.py`; tests `test_bbbar_fit.py` 9 (bbbar_model 16, bbbar_toys 8). *Independent review
(2026-12-03) and fixes:* Part A's cut parser only cuts `combinatorial_prob` from above, so `lgb_comb`
(`combinatorial_prob > 0.5`) could not be passed to it: 5a now applies the region cut itself and measures at the open
cut (BCS on the surviving candidates, so still cut → BCS), and the driver compares the selection strings directly; the
deviance now includes the shape term in its per-bin factor, so its curvature equals the Fisher information (checked to
0.2 %); the MC statistics scale with the group normalizations; normsys is linear (1σ = the width exactly; with
(1 + w)^θ it was ln(1.2) = 18.2 % for 20 %); weak test assertions made strict. Checked correct by the reviewer:
`auto_edges` equals `auto_cr_bins` on the same samples, `bin_index` equals Part A's, the API calls of the driver and of
5a exist with the signatures used, the file paths and trees match the notebooks.

*Continuum prior (proposal of the user, 2026-12-03; AGREED the same day with the details below):* measure it once from the off-resonance
sample and store it for fast use, rather than rerunning the off-resonance sample in every fit. Fact: Part A
(`bdt_cut_optimization.offres_cr`, with the beam-energy correction) found the off-resonance data/MC ratio to
depend on the BDT output (1.10 → 1.56 across `continuum_prob` slices; R = 1.07 ± 0.03 at the SR cut), so the prior
depends on each region's cut and must be stored per selection. Agreed (user, 2026-12-03): a small script measures it
once per region cut (`scripts/5a_continuum_priors.py`, Part A's `offres_cr` with the beam-energy correction) and stores
R, R_err, n = max(|R − 1|, R_err) and δ with the selection in `BBbkg_weights/continuum_priors.json`; the fits use n
as the prior width and δ as a per-bin shape variance; an entry whose selection differs from the region's current cut
(`lgb_comb` is still to be tuned, B7) stops the fit until the script is rerun. The wrong-charge off-resonance trees
exist but were never checked: the script reports their statistics and flags entries with fewer than 100 data
candidates.

#### M5 first run on the ntuples (user, 2026-12-04; checked 2026-12-04)

*Inputs committed by the user:* `BBbkg_weights/continuum_priors.json` (5a) and
`BBbkg_weights/bbbar_c_nps_kinematic-2d_CC+WC_run1+run2.json` (5b). The yields CSV was not committed because
`.gitignore` did not whitelist CSV files in `BBbkg_weights/` (line added 2026-12-04).

*Continuum priors (off-resonance data / MC, Part A's measurement, at each region's cut):*

| Region | e: R ± R_err, n, δ, data | μ: R ± R_err, n, δ, data |
|---|---|---|
| CC-comb | 1.085 ± 0.032, 0.085, 0.195, 1496 | 0.909 ± 0.046, 0.091, 0.168, 490 |
| WC-comb | 1.095 ± 0.054, 0.095, 0.160, 577 | 1.036 ± 0.087, 0.087, 0.249, 186 |
| SR | 1.111 ± 0.042, 0.111, 0.108, 969 | 0.969 ± 0.052, 0.052, 0.000, 449 |
| WC-tight | 1.238 ± 0.081, 0.238, 0.295, 357 | 1.032 ± 0.099, 0.099, 0.151, 156 |

The wrong-charge off-resonance trees have enough statistics for a normalization prior (WC-comb: 577 / 186 data
candidates, R_err 5.4 / 8.7 %; none flagged `low_stat`); the μ shape term rests on 14 degrees of freedom. The
off-resonance MissM2 extends to about −15 (known from Part A).

*M5 result (Asimov, reference configuration with the addendum):* binning per region from Part A's rule (e.g. CC-comb
window e: MissM2 −11.0 … 9.5, p_D_l 0.4 … 4.1, 20 × 20); 1018 whitened SR bins; 20 c eigen-NPs kept (the cap binds:
97.6 % of the whitened variance; the first three carry 67 %, 13 %, 8 %), 10 named NPs, 34 parameter NPs (17 per
channel); remainder yield below 0.05 % in the SR window, 0.25–0.37 % in the SR sidebands. Expected uncertainty of the
tuned parameters (e / μ; prior in brackets): N₁ 0.037 / 0.045 (free), ε 0.050 / 0.058 (0.2), a 0.040 / 0.044 (free),
N₂ 0.080 / 0.089 (0.13), θ 0.21 / 0.24 (0.35), r_SL 0.013 / 0.015 (0.05), r_broad+gap 0.056 / 0.078 (σ_ln 0.62),
s_gap 0.13 (1), k_dds 0.26 / 0.28 (1), k_etapipi 0.23 / 0.27 (1), r_s 0.21 / 0.22 (0.25), k_d1 1.0 (1, no power),
fakeD normalizations 1.2–1.8 %. The binned shapes constrain most parameters well beyond their priors (on the totals they
stayed at the priors, M5.1 fact 2); this is the statistical expectation on MC and assumes the model describes the
shapes, which the validation (design topic 7) must test.

*SR yield sizes (yields CSV committed by the user 2026-12-04; each NP's change of the SR comb + hadB yield, summed in
quadrature per block; the c block includes the remainder):*

| SR term | comb + hadB yield | c block | parameter block |
|---|---|---|---|
| D_M window, e | 19 719 | 1.06 % | 1.07 % |
| D_M window, μ | 7 826 | 1.46 % | 1.53 % |
| D_M sidebands, e | 176 | 1.19 % | 1.32 % |
| D_M sidebands, μ | 78 | 1.55 % | 1.90 % |

The leading c eigen-NP (67 % of the whitened c variance; +0.9 % (e) / +1.3 % (μ) of the SR window yield) is the
B⁰ → D(\*)D_s(\*) family: the D_s → φπ rescaling, B⁰ → D⁻D_s\*⁺ (S042.103, ±21 %), S042.254, S042.98, S042.49, the
D_s0\* source; it moves the SR hadB by +3.0 % and comb by −0.2 %. These measured modes make hadB events (the D from the
B, the lepton from the D_s); hadB is 35 % of the SR comb + hadB but 18 % (e) / 11 % (μ) of CC-comb, and no model
parameter acts on measured lines, so the tuning cannot absorb them: this is why the c block is larger than the
region-total estimate of M5.1 (0.66 / 1.04 % for an N₁ refit). The second NP (13 %) is the same family against the
BaBar 2011 D D̄ K common part; the third (8 %) the τ ratios R(D\*), R(D).

*Validation (user's rerun with `--validate 3`, committed 2026-12-04):* three full nonlinear refits per channel with
the c of one source shifted by 1σ (the sources with the largest refit, two of them with the r_s–LHCb term β ≠ 0)
agree with the linearization: the largest parameter shift is 0.033–0.052, the refit differs from it by at most
0.0003 (below 1 %), and the SR miss differs by 0.3–1.0 %. The rerun reproduced the JSON and the yields CSV exactly.
**M5 is DONE:** the linearized propagation holds on the real samples.

### 3.6 M6: loader hook and the tuning on the model (opened 2026-12-04)

*Context.* M6 is the last coding point of step B1. The BBbar model (M1–M3), the c source model (M4) and the shared
objective with its loader (M5, `bbbar_fit.py`, `5b_BBbkg_c_propagation.py`) exist, but the real tuning,
`scripts/5_BBbkg_weights_optuna_minuit.py`, still fits the old model: five class weights from a hand list of
measured modes (`dmID`), no priors, on CC-comb alone. M6 makes the tuning fit the M2 model on data with the shared
objective, so that the tuning (B5) and the propagation (M5) are one function. The tuning configuration itself (fit
model, regions, which parameters are free) is decided at B4/B5; M6 builds the machinery with those as options.

*Facts (2026-12-04; `scripts/5_BBbkg_weights_optuna_minuit.py`, 1120 lines; the M5 reader of 2026-12-02).*

1. **Today's tuning:** CC-comb only (`MC_<ch>_comb`, `Data_<ch>_comb`), per lepton channel, run1 + run2 together;
   pre-cut without `ell_p < 4` (the mode tables and the M5 driver use `offline_cut`, which has it); no BCS (the trees
   are without BCS since 2026-12-01); `common_cut` = D_M window and `fakeD_prob < 0.1` and `sig_prob < 0.1`;
   fixed fakeD factors 0.87 (run1) / 1.0 (run2), obsolete; PID column `total_PID_weight` (the notebooks and M5 use
   `total_PIDweight`); fit models kinematic-2d (MissM2 20 × p_D_l 20), kinematic-2d-plus-roe (plus α × an nROE
   shape term) and missm2-roe-2d; fixed bin mask (raw MC ≥ 1); Optuna (TPE) then Minuit (MIGRAD, HESSE, MINOS), whose
   HESSE of the composite deviance is not a validated covariance (its own comment); output
   `BBbkg_weights/best_bbbar_weights_*.json` (6 files). Baseline result: weights 2.097 / 0.001 / 0.690 / 0.001 / 0.212
   (two at their lower bound), deviance 713.
2. **What already exists for the new tuning:** the loader of the M5 driver (every region as its notebook, cut → BCS,
   PID weights, classification of every component); `bbbar_fit.Objective` (the agreed configuration: CC-comb +
   WC-comb, D_M window and sidebands, Part A binning, fakeD normalizations, continuum and fakeTracks priors,
   Barlow–Beeston-lite, all M2 parameters with their priors, optional 'shape' terms such as nROE) with `deviance`
   (checked: its curvature equals the Fisher information) and a Gauss–Newton `fit`; `ModelWeights.event_weight` gives
   the tuned weight of any candidate.
3. **Who uses the old reweighting** (`utilities.prepare_bbbar_reweighting`, `apply_bbbar_weights`,
   `reweight_BBbar_background`, `measured_pdg_list`): the tuning script, `fitting.py` (a note), the plotting notebooks
   `6_Plot_BBbkg_*` and `3_Plot_norm_e_run1` (`BB_weight`), two old scripts and an old notebook.
4. **Validated on the ntuples (M5):** the expected parameter uncertainties are far below the priors for N₁, ε, r_SL,
   r_broad+gap, so the fit is well conditioned at the start values on Asimov.

*Proposed plan (2026-12-04; to agree).*

| # | Point | Proposal |
|---|---|---|
| M6.1 | Script layout | the loader of the M5 driver moved to one module (`scripts/tools/bbbar_io.py`) used by the driver and the tuning; `5_BBbkg_weights_optuna_minuit.py` rewritten as the tuning on `bbbar_fit.Objective` (the old version stays in the git history, or moves to `Old_scripts/`) |
| M6.2 | Optimizer | Minuit (MIGRAD, HESSE; MINOS optional) on `Objective.deviance` from the start values; Optuna dropped (the deviance is smooth and regularized by the priors; Optuna served the bounded class weights) |
| M6.3 | Configuration options | fit model (kinematic-2d default; + nROE shape term; MissM2 × nROE), regions (CC-comb + WC-comb, or CC-comb alone), free / constrained / fixed parameters, runs; recorded in the output |
| M6.4 | Outputs and checks | JSON with the tuned parameters, the HESSE covariance (compared with the expected Fisher), the deviance and χ²/ndf per term, the prior pulls; data/MC plots per term (PDF, US Letter); closure tests (Asimov fit returns the start values; a toy fit is unbiased) |
| M6.5 | The old reweighting | the old `utilities` functions marked obsolete and kept until the plotting notebooks use `ModelWeights.event_weight` (a small helper); `common_cut`, the fakeD factors and the pre-cut without `ell_p < 4` disappear with the rewrite |

*Plan AGREED (user, 2026-12-04)*, M6.1 settled with it:

**M6.1 Script layout: AGREED (user, 2026-12-04).** The old `scripts/5_BBbkg_weights_optuna_minuit.py` is outdated:
it moves to `Old_scripts/` unchanged, and the tuning is rewritten from scratch on the shared objective; the loader of
the M5 driver moves to one module, `scripts/tools/bbbar_io.py`, used by the driver and the new tuning.

#### M6.2 Optimizer (AGREED 2026-12-04)

*Context.* The new tuning minimizes `bbbar_fit.Objective.deviance` on the control-region data: about 17 parameters
per lepton channel (the M2 parameters, the fakeD normalizations, the continuum and fakeTracks nuisances). This point
decides how it is minimized and how the covariance of the tuned parameters is obtained.

*Facts (2026-12-04).*

1. The old script used Optuna (TPE) and then Minuit, because its five class weights were bounded and two of them ran
   into their bounds; the new objective is smooth, has priors on every parameter but N₁, a and the fakeD
   normalizations, and is well conditioned at the start values (M5 run: expected σ far below the priors).
2. Bounded parameters: r_broad+gap > 0 (lognormal prior), the fakeD normalizations > 0, ν_nonres in [0, 1]
   (half-Gaussian; held fixed in M5's linearization because it sits on its boundary).
3. `Objective.deviance` profiles the Barlow–Beeston-lite factor per bin in closed form, so Minuit sees only the
   physics parameters; its curvature equals the Fisher information (checked to 0.2 %), so HESSE at the minimum and the
   M5 covariance are the same quantity (data instead of Asimov).
4. iminuit is used by the old script on the user's machine; installed here (2.33.0) for the tests.

*Options.*

- **(a) Minuit only** (recommended): MIGRAD (strategy 1; 2 as a retry) from the start values, limits for the bounded
  parameters, HESSE for the covariance, MINOS optional for the parameters near a limit; if MIGRAD fails, restart from
  the Gauss–Newton solution of `Objective.fit`.
- **(b) Optuna then Minuit**, as today: a global search first; slower, useful only if the deviance had several
  minima, which nothing indicates.
- **(c) Gauss–Newton only** (`Objective.fit`), its Fisher matrix as the covariance: no extra dependency, but no limits
  and no check of the covariance by HESSE.

*Recommendation:* (a); ν_nonres fitted within [0, 1] in the tuning (at B8 the propagation then uses its fitted value,
or keeps it fixed if it stays at 0).

**Decision (user, 2026-12-04): option (a), AGREED.** Minuit only: MIGRAD (strategy 1, 2 as a retry) from the start
values with limits for the bounded parameters, HESSE for the covariance, MINOS optional near a limit, restart from the
Gauss–Newton solution if MIGRAD fails; ν_nonres fitted within [0, 1]. Not implemented yet.

#### M6.3 Configuration options (AGREED 2026-12-04)

*Context.* The tuning settings themselves are decided at B4/B5; the code must offer them as options, with an agreed
default, and record them in the output.

*Facts (2026-12-04).*

1. **Fit models of today's script:** kinematic-2d (MissM2 × p_D_l), kinematic-2d-plus-roe (the 2D term plus α × a
   shape-only nROE term, α = 0.5 or 1), missm2-roe-2d (MissM2 × nROE); results of all three are in `BBbkg_weights/`.
   The 2D + nROE form counts every event twice (once in each histogram), so its deviance is not a likelihood and its
   HESSE is not a covariance (the script's own comment); missm2-roe-2d is one histogram and has no such problem.
2. **Regions:** the joint CC-comb + WC-comb fit is AGREED in principle (design, role of WC-comb); WC-comb is what
   separates N₂ from N₁ and constrains r_SL (B2 leverage).
3. **Channels:** today one fit per lepton channel. The physics parameters (N₁, N₂, ε, θ, r_SL, …) are the same for e
   and μ; fitted separately, the SR sees their e and μ uncertainties as independent (M5.3 fact 6). A joint e + μ fit
   would share them and keep per-channel nuisances (fakeD, continuum, fakeTracks).
4. **Parameters:** expected σ from the M5 run (e / μ): k_d1 1.0 (= its prior, no power), s_gap 0.13, ε 0.05, r_SL
   0.013; B4's Fisher run decides free / constrained / fixed (r_SL and ε "prior or free" are open there).
5. **Runs:** run1 + run2 together today; the D_M-sideband fakeD normalizations and the continuum priors are per
   region and channel, not per run.

*Options and recommendation.*

| Option | Choices | Recommended default |
|---|---|---|
| Fit model | kinematic-2d; missm2-roe-2d; kinematic-2d-plus-roe (study only, no valid covariance) | kinematic-2d |
| Regions | CC-comb + WC-comb; CC-comb alone | CC-comb + WC-comb |
| Channels | joint e + μ with shared physics parameters (per-channel fakeD, continuum, fakeTracks nuisances); one fit per channel | joint e + μ; separate fits as a cross-check option |
| Parameters | all M2 parameters (ν_nonres within [0, 1]); any parameter can be fixed, or its prior dropped (for B4) | all, with their priors |
| Runs | run1 + run2 together; one run | together |

A joint e + μ fit changes M5 too (one setup instead of two; the parameter block then carries the e–μ correlation);
the propagation code handles it without change, the driver would build one objective with both channels' terms.

**Decision (user, 2026-12-04): the recommended defaults, AGREED.** Fit model kinematic-2d (options missm2-roe-2d, and
2D + nROE for studies only); regions CC-comb + WC-comb (option CC-comb alone); one joint e + μ fit with shared physics
parameters and per-channel fakeD, continuum and fakeTracks nuisances (option: one fit per channel, as a cross-check);
all M2 parameters with their priors, ν_nonres within [0, 1] (options to fix a parameter or drop its prior, for B4);
run1 + run2 together (option one run). The M5 driver follows the same choice (one joint setup). Not implemented yet.

#### M6.4 Outputs and checks (AGREED 2026-12-04)

*Context.* What the tuning writes and how its result is checked before it is used (B5–B8, B10).

*Facts (2026-12-04).*

1. The tuning runs on control-region data (not blind). Its result is a few numbers (the tuned parameters, their
   covariance, goodness-of-fit) that the user allows to commit (M5.5).
2. **The repository is public on GitHub** (`docs/REFERENCES.md`), and plots of Belle II data need collaboration
   approval before they are shown publicly. The repository already holds MC-only plots (e.g. the composition pies).
3. The deviance's curvature equals the expected Fisher information (2026-12-03), so on Asimov data HESSE must
   reproduce M5's covariance: a direct check of the fit and of M5 together.
4. One full fit costs a few Gauss–Newton or MIGRAD iterations over all candidates (the M5 validation refits took
   minutes per channel on the user's machine).

*Options.*

- **Outputs:** (O1) `BBbkg_weights/bbbar_tuning_<tag>.json`: configuration and binning, MIGRAD status and EDM, the
  tuned parameters with HESSE errors (MINOS where run) and the correlation matrix, the prior pulls
  ((θ̂ − prior centre)/prior width) and the ratio post-fit σ / prior σ, the deviance per term with its number of bins,
  and the expected (Asimov) σ beside the observed; plus `..._terms.csv` (per term and bin: data, prediction before and
  after, pull).
- **Plots:** data / MC per term (MissM2 and p_D_l projections, before and after the tuning, with pulls), PDF on US
  Letter: (P1) written outside the repository (or to an ignored folder) because they show data, the numbers being
  committed; (P2) committed like the MC plots.
- **Checks:** (C1) every run first fits its own Asimov data set (must return the start values, and HESSE must match
  M5's expected covariance within a few %), then the data; `--toys N` optionally fits N Poisson toys of the Asimov
  data and reports the pull mean and width per parameter; (C2) the Asimov check only.

*Recommendation:* O1, P1 (an ignored folder `BBbkg_weights/plots_local/`), C1.

**Decision (user, 2026-12-04): O1, P2, C1, AGREED.** The JSON and the per-bin CSV as in O1; the data / MC plots are
committed (P2; the user chose this knowing that the repository is public); every run fits its own Asimov data set
first (closure, HESSE against M5's expected covariance), optional `--toys N`. Not implemented yet.

#### M6.5 The old reweighting (AGREED 2026-12-04)

*Context.* With the new tuning, the old BBbar reweighting of `utilities.py` (class weights by `dmID`) is obsolete. This
point decides what happens to it and to the notebooks that use it.

*Facts (2026-12-04).*

1. Old code in `scripts/tools/utilities.py`: `measured_pdg_list` (line 290), `prepare_bbbar_reweighting` (1648),
   `apply_bbbar_weights` (1697), `reweight_BBbar_background` (1744); used by the old tuning script (moving to
   `Old_scripts/`, M6.1), a note in `fitting.py`, and the plotting notebooks `6_Plot_BBbkg_{e,mu}_{run1,run2}` (2 cells
   each), `5_Plot_WC_e_run1` (2 cells) and `3_Plot_norm_e_run1` (1 cell), which plot with `BB_weight`.
2. The new weight of any candidate is `bbbar_model.ModelWeights.event_weight` at the tuned parameters, after the
   classification of M1 (`classify_samples`) and only on the components in scope (comb + hadB in the SR; every BB
   event in the control regions).
3. Piece 5 (AGREED): the model code is merged into `utilities.py` at the end of step B1 if it fits.

*Options.*

- **(a) Deprecate and replace** (recommended): a helper `bbbar_model.tuned_weights(samples, tuning_json, region)`
  (classification, the region's scope, the tuned parameters; a column `BB_weight`) so the notebooks change one call;
  the old functions get a deprecation warning and stay until the notebooks use the helper (after the first tuning
  result), then are removed at the piece-5 merge; the note in `fitting.py` updated.
- **(b) Remove now** and update the notebooks at once (they then have no BBbar weights until the first tuning result).
- **(c) Leave them** untouched next to the new code.

**Decision (user, 2026-12-04): option (a), AGREED**, and "please proceed": M6 is implemented next.

#### M6 implementation (2026-12-04)

*What was written.*

| File | Content |
|---|---|
| `scripts/tools/bbbar_io.py` (new) | the loaders moved from the M5 driver (`load_region`, `samples_of` now also returning the selected data, `read_continuum_priors`, `check_other_tdtl`), the fit models (`FIT_MODELS`: kinematic-2d; missm2-roe-2d with nROE bins 0, …, 13 and ≥ 14; kinematic-2d-plus-roe with an nROE shape term × α), the binning (`all_edges`: Part A's rule for MissM2 and p_D_l, fixed nROE bins), `build_cr_objective` (one objective over any set of channels: terms `<region>_<win/sb>_<channel>[suffix]`, groups from `bbbar_model.group_name`, per channel `norm_fakeD_<region>_<ch>` free, `theta_qq_<region>_<ch>` normsys n, δ, `theta_fakeTracks_<ch>` normsys 0.20), `build_sr_objective`, `data_histograms` |
| `scripts/5_BBbkg_tuning.py` (new) | the tuning: loads CC-comb + WC-comb MC and data, closure on its own Asimov data, the data fit, outputs, plots; options of M6.3 (`--fit-model`, `--regions`, `--separate-channels`, `--fix`, `--no-prior`, `--runs`), `--minos`, `--toys N` |
| `scripts/tools/bbbar_fit.py` | `minuit_fit` (MIGRAD strategy 1 → strategy 2 → start from the Gauss–Newton solution; limits r_bg > 0, free norms > 0, ν_nonres in [0, 1], a start on a limit moved one step inside; HESSE; MINOS optional), `poisson_toys`, `Objective.deviance_terms` (deviance per term), `Objective(no_prior=…)` (a dropped prior; N₂ and r_s together, one bivariate prior) |
| `scripts/tools/bbbar_model.py` | `cr_sides` (the control-region assignment of the addendum, moved from the driver), `sr_sides`, `group_name`, `tuned_weights` (M6.5 helper: classification where missing, the region's scope, the tuned parameters and, in the control regions, the fitted fakeD, continuum and fakeTracks scales of that region and channel) |
| `scripts/5b_BBbkg_c_propagation.py` | uses `bbbar_io`; one joint e + μ setup (label `e+mu`; `--separate-channels` for one per channel); the default tag gets `_sep` for the separate fits |
| `scripts/tools/utilities.py`, `fitting.py` | `prepare_bbbar_reweighting`, `apply_bbbar_weights`, `reweight_BBbar_background` warn (DeprecationWarning, M6.5); the note in `fitting.py` points to the new tuning. `measured_pdg_list` is a list, not a function, and is still used by the dmID classification: no warning |
| `.gitignore` | `Notebooks/Plotting/plots/bbbar_tuning/` whitelisted (P2) |
| `scripts/tests/test_bbbar_tuning.py` (new) | Minuit closure and HESSE = Fisher⁻¹ on a small objective; the joint objective (groups, norms, `--fix`, `--no-prior`, nROE bins, data histograms per channel); the tuning end to end on synthetic samples and pseudo-data (closure passed, valid fit, outputs, US Letter pages) and `tuned_weights` against the objective's prediction in every control-region term (equal to 10⁻⁹) |

*Choices made in the implementation (within the decisions).*

1. **The closure fixes ν_nonres at its start value 0** (its boundary): M5 linearizes without it, and HESSE is not defined on
   a limit. The data fit floats it within [0, 1]. Closure criteria: |θ̂ − θ₀| ≤ 0.05 σ_HESSE for every parameter and
   |σ_HESSE / σ_expected − 1| ≤ 5 %, with σ_expected from the inverse Fisher information (M5's C).
2. **Prior pulls:** Gaussian (θ̂ − μ)/σ; lognormal ln(θ̂/median)/s (σ_prior reported as median × s); half-Gaussian θ̂/σ;
   N₂, r_s the marginal of the bivariate prior; normsys θ̂ itself. Free parameters and dropped priors: none.
3. **Separate channels** write one JSON per channel (`bbbar_tuning_<tag>_<ch>.json`), the joint fit one file.
4. **Plots:** one US Letter page per term, the projection on each axis (data, MC before and after, pulls with the bin
   variance of the objective), in `Notebooks/Plotting/plots/bbbar_tuning/bbbar_tuning_<tag>.pdf`.

*Independent review (2026-12-04), all fixed the same day.*

| # | Finding | Fix |
|---|---|---|
| 1 | The Gauss–Newton restart of `minuit_fit` (third try) gave NaN with ν_nonres fitted (its half-Gaussian prior is infinite below 0, so the prior Hessian is not finite there), floated fixed parameters, and ignored the limits | Gauss–Newton on the free parameters without ν_nonres (`GN_EXCLUDED`), started from the last MIGRAD point, clipped into the limits; skipped if not finite |
| 2 | `--no-prior` accepted any name and, for a Norm, recorded a dropped prior that was still applied | `check_options`: `--no-prior` only for M2 parameters with a prior; `--fix` for M2 parameters and the norms of the fitted channels; unknown names stop the run |
| 3 | kinematic-2d-plus-roe: the CSV and the plots showed the nROE shape term unnormalized, the deviance normalizes it to the data | CSV and plots show the prediction as the deviance sees it |
| 4 | `--separate-channels --fix theta_fakeTracks_e` stopped at the μ fit | names checked over all channels; another fit's norm is ignored |
| 5 | `event_factors` with a wrong setup label (`'e'` instead of `'e+mu'`) raised a bare StopIteration | a ValueError naming the setups; docstring updated |
| 6 | a test changed `bbbar_io.SR_MIN_MC` without restoring it | restored |

Tests of the fixes: `test_bbbar_tuning.test_review_fixes`.

*WC-tight (user, 2026-12-04): treated like the other control regions.* WC-tight is a control region whose data can be
unblinded, so its templates get the control-region scope: `tuned_weights(..., region='WC-tight')` weights every BB event
as in CC-comb and WC-comb (`cr_sides`). WC-tight is not in the tuning; for now it only validates the tuning (plan), so
the tuning has no fakeD, continuum or fakeTracks normalization for it and `tuned_weights` leaves those at 1 there.

*Tests (2026-12-04), after the review fixes, all passing:* `test_bbbar_tuning.py` 4 (new), `test_bbbar_fit.py` 9 (the
M5 dry run now with one joint e + μ setup), `test_bbbar_toys.py` 8, `test_bbbar_model.py` 16, `test_pdg_match.py` 38,
`test_decay_table.py` 15. On the synthetic samples the closure passes (23 parameters, 3184 bins), the data fit is
valid, and `tuned_weights` reproduces the fitted prediction of every control-region term.

*To run (analyst):* `python3 scripts/5_BBbkg_tuning.py` (then `python3 scripts/5b_BBbkg_c_propagation.py` for the
joint-setup NPs). Commit `BBbkg_weights/bbbar_tuning_<tag>.json`, `..._terms.csv` and
`Notebooks/Plotting/plots/bbbar_tuning/bbbar_tuning_<tag>.pdf`.

#### M6 first run on the data (analyst, 2026-12-04; checked 2026-12-04)

*Context.* The analyst ran `scripts/5_BBbkg_tuning.py` (joint e + μ, CC-comb + WC-comb, kinematic-2d, 23 parameters,
1382 bins) and `scripts/5b_BBbkg_c_propagation.py --validate 3` on the joint setup, and committed the outputs
(commit c2bb5c2: `BBbkg_weights/bbbar_tuning_kinematic-2d_CC+WC_run1+run2{.json,_terms.csv}`, the plots
`Notebooks/Plotting/plots/bbbar_tuning/bbbar_tuning_kinematic-2d_CC+WC_run1+run2.pdf`, and the 5b JSON, yields and
`_validation_e+mu.csv`). The check was done here with an independent investigation and an adversarial verification of
each finding (scratch code outside the repository; no ntuples). The 5b JSON carries the date 2026-12-05 (the
analyst's local date, UTC+9); the work date here is 2026-12-04 (UTC).

*Result in one line:* the closure is marked FAILED by a numerical defect of the deviance (not of the model); the data
fit FAILED (not valid, deviance infinite) after it was pushed far outside the priors by a large data/MC difference
that exists before the tuning. The tuned values must not be used. 5b (start values, independent of the data fit) is
fine.

*Facts.*

1. **Closure (Asimov):** valid, EDM 8.4·10⁻¹¹, the start values returned to 10⁻⁹, but `passed: false`: HESSE /
   expected = 0.905 (r_s), 0.921 (a), 0.930 (ε), 0.933 (N₂), 0.976 (N₁), 0.977 (k_dds), 0.988–0.994 (θ, r_SL, r_bg,
   k_etapipi), 1.000 (k_d1); tolerance 5 %. The deviance at the minimum is −1.0·10⁻¹² (exact value 0).
2. **Cause of fact 1 (reproduced on the synthetic samples of `test_bbbar_tuning.py` at 10 × statistics, confirmed by
   an independent toy):** the expected σ (inverse Fisher, used by M5) is right: a finite-difference Hessian of the
   deviance with steps 0.003–0.3 σ equals the Fisher matrix to 10⁻⁴, as the algebra says (at Asimov γ = 1, so the
   parameter dependence of the Barlow–Beeston-lite variance adds no curvature). HESSE is wrong: Minuit takes its
   second differences with steps of 10⁻⁷ to 3·10⁻⁵ σ, where the deviance changes by 10⁻¹² to 10⁻¹⁰, the size of its
   rounding noise. `Objective.deviance_terms` (`bbbar_fit.py:350-360`) subtracts numbers of size n per bin
   (2(μ − n + n ln(n/μ)) and γ = ½(b + √(b² + 4 n d²))), so the noise grows with the bin contents (real fit: 4.7·10⁵
   events, up to 5386 per bin; synthetic test: at most 169). A second HESSE call on the same minimum moves r_s from
   0.995 to 0.941: noise. M5's numbers do not use the deviance (only `fisher` and the Gauss–Newton `fit`) and are not
   affected.
3. **Data fit:** valid False, EDM nan, deviance ∞, nfcn 8000, restarts [strategy 2, Gauss–Newton start]; errors and
   correlations NaN. Both MIGRAD runs ended invalid; the Gauss–Newton restart (no limits, no line search, no
   convergence check) jumped to θ = −1.42, where the direct-D± lines of the D(\*)D̄(\*)K\* family get the weight
   N₂(1 + θ) = −0.17 (`bbbar_model.py:712`); one masked bin (CC-comb_win_e bin 13, MissM2 −11 … −9.975,
   p_D_l 2.805 … 2.99, 0 data, 0.159 predicted before) went to −0.044, and `deviance_terms` returns ∞ for the whole
   term. The last MIGRAD started at ∞ and did not move (the 8000 calls are spent there; no call limit is set). The
   values in the JSON are the Gauss–Newton point; the two earlier MIGRAD results were discarded by `minuit_fit`.
4. **Values at that point (not a minimum):** N₁ 1.07, N₂ 0.40 (pull −4.1), r_s 1.58 (+2.3), ε −0.035 (−1.2),
   θ −1.42 (−3.1), a −1.74 (7-body PYTHIA decays at ≈ 10⁻³ of 3-body), r_SL 1.115 (+2.3), r_bg 0.109 (−3.6),
   k_etapipi 1.60, s_gap 0.76, θ_qq CC-comb e +3.0 (+26 %), θ_qq WC-comb e +5.1 (+49 %), fakeD normalizations
   1.026–1.055; prior penalty 86.7 (normsys terms included). Window terms after: deviance 222–255 per term (finite
   ones), sidebands 181–232.
5. **Physical ranges (every event weight ≥ 0), from the code constants:** θ ∈ (−1, 1.2) (direct lines 1 + θ; the
   rest 1 − θ·S_d/S_r, S_d/S_r = 0.833 B⁰ / 0.310 B⁺); ε ∈ (−0.139, 1) (R = 5.85 / 7.19); k_dds ∈ (−2, 2.27);
   k_etapipi < 2 − 0.4 ν_nonres (η lines), and k_etapipi < 0 makes the c = 0 B⁺ ππ gap rows negative (if MC events
   fall on them; not checked); s_gap ∈ (−0.05, 1.15) over the gap maps; k_d1 ∈ (−23, 13); N₁, N₂, r_s, r_SL > 0.
   Limits exist only for r_bg, ν_nonres and the free normalizations (`bbbar_fit.py:466`).
6. **Outputs do not mark the failure:** `config.covariance_valid` is true (set from the fit model only), the plot says
   "MC after tuning", the JSON holds NaN / Infinity tokens, the closure result does not stop the run, and
   `tuned_weights` (signature `(samples, tuning, region, channel, …)`; the M6.5 text above gives three arguments)
   reads the parameters without checking `status.valid`.
7. **Data / MC before the tuning (from `_terms.csv`):** in the D_M window 0.842 (CC-comb e), 0.858 (WC-comb e),
   0.827 (CC-comb μ), 0.840 (WC-comb μ); in the sidebands 0.961, 0.969, 0.954, 0.978. Mostly a shape: one free scale
   per term removes only 7–35 % of the Pearson χ² in the window. In all eight terms data / MC falls with MissM2 and
   rises with p_D_l: window 0.29–0.53 at p_D_l < 1 GeV, 1.12–1.54 above 3 GeV; mean MissM2 of the data 0.56–0.87 GeV²
   below MC, mean p_D_l 0.12–0.20 GeV above; the sidebands show the same trend 2–3 × weaker (true D concentrated in the
   window). The fakeD normalizations went up in the fit, so the deficit is not in fakeD. Within their priors the model
   parameters move about 10 % of the yield at first order (big-picture table above), not 15–20 % plus a factor 2–3 in
   the soft corner.
8. **Not new:** the old tuning (no overall normalization) absorbed the same excess: measured hadronic × 2.26 (e) /
   × 1.93 (μ), two of its five class weights on their lower bound.
9. **Against a luminosity offset:** a luminosity or file error would scale window and sidebands alike; Part A measured
   data / MC = 1.000 ± 0.004 in the run2 D_M sidebands at the SR cut; the off-resonance ratios are 0.91–1.10.
10. **5b on the joint setup** (SR comb + hadB, σ per block, first M5 run per channel → joint):

    | SR term | c block | parameter block |
    |---|---|---|
    | D_M window, e | 1.06 → 1.07 % | 1.07 → 0.85 % |
    | D_M window, μ | 1.46 → 1.57 % | 1.53 → 1.05 % |
    | D_M sidebands, e | 1.19 → 1.19 % | 1.32 → 1.05 % |
    | D_M sidebands, μ | 1.55 → 1.65 % | 1.90 → 1.38 % |

    The parameter block shrinks (shared physics parameters); the μ c block grows (μ now follows a tuning dominated by
    e). 20 c eigen-NPs kept (97.8 % of the whitened variance, was 97.6 %; the first carries 70 %, was 67 %, still the
    B⁰ → D(\*)D_s(\*) family), 10 named NPs, 22 parameter NPs (one setup); remainder 0.02 / 0.04 % (window e / μ),
    0.25 / 0.36 % (sidebands). The expected σ of the 5b Fisher matrix equal the closure's `expected` exactly. Validation
    refits (φπ rescaling, S042.103, S042.88): largest Δθ 0.042–0.057, refit minus linearization ≤ 0.0004, SR miss
    0.74–1.09 %. 5b linearizes at the start values and does not depend on the data fit.
11. **Plots:** 8 pages, US Letter (612 × 792 pt); they show the shape of fact 7 (before) and the invalid point
    (after).

*Answers of the analyst (STATED, 2026-12-04)* to the questions of fact 7: (1) the window offset and the slope are
already there before the `lgb_comb` cut, possibly slightly different; (2) run1 and run2 are quite similar, if not
exactly; all generic MC samples have 4 × the data luminosity. Request: add code to the scripts that checks and
answers these questions directly from MC and control-region data (window vs sidebands, before and after the BDT
cut, per run, per truth component and lepton origin), rather than by hand.

*Plan (AGREED, user 2026-12-04).* Before step B1 closes, M6 gets three more points, one at a time: **M6.6** stable
deviance; **M6.7** robustness of the fit (physical limits, best attempt kept and every attempt recorded, safe
Gauss–Newton restart, finite continuation for a bin with ν ≤ 0, fit mask); **M6.8** outputs (invalid fit flagged in
the JSON and the plots; `tuned_weights` refuses an invalid tuning); then the analyst reruns. The data/MC difference of
fact 7 goes to **B3** (fingerprints), with the diagnostics the analyst asked for in a user-run script; until then the
data-fit values are not read as physics. Piece 5 (recommended: keep the modules, re-export from `utilities.py`,
remove the deprecated functions; needs a decision on `Old_scripts/`) and the switch of the notebooks to
`tuned_weights` come after a valid tuning. Next steps: B4 use A here from the 5b Fisher matrix; B3; C1 (first confirm
that `nMC_K_L` is in the ntuples); B5/B6 after them.

#### M6.6 Stable deviance (opened 2026-12-04)

*Context.* The tuning minimizes `Objective.deviance` with Minuit and takes the covariance of the tuned parameters
from HESSE (M6.2); the closure compares HESSE with the inverse Fisher information that M5 propagates (M6.4 C1). At
the statistics of the real samples the deviance as coded carries rounding noise of about 10⁻¹², which HESSE's tiny
steps pick up (fact 2 above): the closure fails, and every HESSE covariance (data fit, toy pulls) is unreliable. This
point decides how the deviance is computed. The model, the Fisher matrix and M5 are not touched.

*Facts (2026-12-04).*

1. The two expressions that lose precision are per bin: the Poisson part 2(μ − n + n ln(n/μ)) (terms of size n
   cancel to about (μ − n)²/n) and the Barlow–Beeston-lite factor γ = ½(b + √(b² + 4 n d²)), b = 1 − ν d² (a root
   near 1 computed as a sum of two terms of size 1).
2. A rewrite with the same mathematics: residual r = ν − n; g = γ − 1 = −2 r d² / (A + √(A² − 4 r d²)), A = 1 + ν d²
   (the stable small root); μ − n = r + g ν; penalty g² / d²; Poisson part 2 n (x − ln(1 + x)) with x = (μ − n)/n
   (`log1p`), and 2 μ for n = 0. Its rounding error scales with |μ − n|, not with n. Tested here by patching it onto
   `Objective` (scratch, repository untouched): the same deviance on pseudo-data (relative difference 1.7·10⁻¹⁶),
   exactly 0 at the Asimov point, second differences at 10⁻⁷ … 10⁻⁵ σ equal to the Fisher value, closure HESSE /
   expected = 1.0000 for every parameter without a limit, unchanged by a second HESSE call.
3. Telling Minuit the function's precision (`m.precision = 1e-12` or `1e-10`) fixed the synthetic case but not an
   independent toy with real-like statistics and strongly correlated parameters (second-call ratios 0.2–0.7).
4. The current code sets γ = 1 where d² ≤ 0; `extra = variance − ν` can be slightly negative from rounding when the
   MC statistics are tiny: the rewrite needs d² = max(d², 0).
5. For parameters with a limit, Minuit converts the error from its internal coordinates with a finite 1σ step; on the
   real fit that is below 10⁻⁴ (r_bg σ 0.045), on the synthetic samples r_bg 0.983 (σ 0.62).
6. The existing tests do not see the problem (synthetic bins too small); a cheap test: on synthetic samples with the
   counts scaled by about 100, the deviance at the Asimov point minus the prior must be exactly 0 (now about 10⁻¹²),
   and the second difference at 10⁻⁶ σ must equal the Fisher diagonal (now 0.90–0.97).

*Options.*

- **(a) Stable rewrite** of `deviance_terms` (fact 2, with d² ≥ 0), plus the test of fact 6; HESSE diagnostics
  (`has_accurate_covar`, `has_made_posdef_covar`, `hesse_failed`) and the closure's deviance at the Asimov point
  written to the JSON. Recommended.
- **(b) Keep the deviance and set `m.precision`:** one line, but not robust (fact 3).
- **(c) (a) and also `m.precision`:** adds nothing once the noise is gone, and fact 3 shows it can hurt.

*Recommendation:* (a). The closure tolerance (5 %) stays: with the noise removed the expected and true curvature agree
to 10⁻⁴.

**Decision (user, 2026-12-04): option (a), AGREED**, to be implemented at once.

*Implementation (DONE 2026-12-04).*

| File | Change |
|---|---|
| `scripts/tools/bbbar_fit.py` | `Objective.deviance_terms` in the stable form of fact 2 (g = γ − 1 as the stable small root, μ − n = (ν − n) + g ν, Poisson part 2 n (x − log1p x), 2 μ for n = 0), d² = max(d², 0); a bin with ν ≤ 0 still gives ∞ (M6.7). `minuit_fit` returns Minuit's HESSE flags (`hesse`: accurate, made_posdef, failed) |
| `scripts/5_BBbkg_tuning.py` | the JSON records the HESSE flags of the closure and of the data fit (`closure.hesse`, `status.hesse`) and the closure's `deviance_at_start` (the Asimov deviance at the start values without the priors; must be 0 up to about 10⁻¹⁴) |
| `scripts/tests/test_bbbar_tuning.py` | new `test_stable_deviance`: one term with about 5·10⁵ events per bin, MC statistics and a shaped normsys; the Asimov deviance is exactly 0, the second difference at 10⁻⁶ σ equals the Fisher diagonal (10⁻³), HESSE equals the inverse Fisher matrix (10⁻³), and away from the Asimov point (a bin with n = 0 included) the value equals the old form to 10⁻⁹. On the old code it fails (second difference / Fisher = 114 for the normalization) |

*What changed (before → after).* The deviance value is the same (relative 10⁻¹⁶ on pseudo-data); only its rounding
noise is gone. Nothing committed moves: M5 (`fisher`, Gauss–Newton `fit`) does not use the deviance, so the 5b outputs
stay as they are; the tuning outputs change at the analyst's next run. Expected on the real samples (from the
synthetic study at 10 × statistics, fact 2): closure HESSE / expected 0.90–0.99 → 1.000 for the parameters without a
limit. The closure tolerance stays 5 %.

*Tests (2026-12-04), all passing:* `test_bbbar_tuning.py` 5 (4 + the new one), `test_bbbar_fit.py` 9,
`test_bbbar_toys.py` 8, `test_bbbar_model.py` 16, `test_pdg_match.py` 38, `test_decay_table.py` 15.

#### M6.7 Robustness of the fit (opened 2026-12-04)

*Context.* The tuning must end at a physical point and say clearly how it got there, whatever the data/MC difference
(the difference itself is what the tuning is for; whether the model can describe it is B3/B6). The first run ended at
an unphysical point (θ = −1.42, negative event weights, deviance ∞) because the parameters have no physical limits,
`minuit_fit` keeps only its last attempt, and the Gauss–Newton restart has no limits or line search (first-run facts
3–6). This point decides the limits and the fallback logic of `bbbar_fit.minuit_fit`; the model is not changed.

*Question of the analyst (2026-12-04) and answer.* M6 tunes the model parameters (N₁, N₂, ε, θ, a, r_SL, …) on the
control-region data; M6 is the code. The later steps use it: B4 decides from the Fisher matrix which parameters are
free, constrained or fixed; B5 fixes the settings; B6 is the pre-tuning at the baseline CC-comb, with the choice of the
model by cross-predictions (CC-comb ↔ WC-comb, ↔ the band); B7 optimizes the CC-comb cut on MC; B8 is the final tuning
in the new CC-comb, whose result is the SR prior. The first run was a first B6-like fit with the default settings. A
large data/MC difference is expected and is the reason for the tuning; a fit that cannot converge to a physical point
is a code problem (this point), and a fit that converges only with parameters far outside their priors says the model
is missing something (B3).

*Facts (2026-12-04; code of `bbbar_model.py:700-745`, `bbbar_fit.py:466-560`).*

1. **Limits today:** r_bg (10⁻³, ∞), ν_nonres [0, 1], the free fakeD normalizations (10⁻³, ∞). Nothing else.
2. **Physical ranges** (every event weight ≥ 0): θ ∈ (−1, 1.2) (direct lines × (1 + θ); the rest × (1 − θ·S_d/S_r),
   S_d/S_r = 0.833 B⁰, 0.310 B⁺); ε ∈ (−0.139, 1) (1 − ε; 1 + εR, R = 5.85 / 7.19); k_dds ∈ (−2, 2.27);
   s_gap ∈ (−0.053, 1.146) (1 + s(w − 1) with the map ratios w = 0.127 … 19.8 of
   `Samples/dec/bbbar_gap_shape_maps.json`; the extremes are the ππ lepton-momentum maps); k_d1 ∈ (−23, 13);
   N₁, N₂, r_s, r_SL > 0. The slope a keeps every weight positive (exp(a n)/⟨exp(a n)⟩); it has no physical limit.
3. **k_etapipi:** for κ < 0 every ππ gap row loses the same additive amount 0.5 κ S_η / ΣBF_MC(ππ), whatever its c.
   The eight B⁺ → D⁻π⁺π⁰ℓν / D̄⁰π⁰π⁰ℓν rows (lines 4012, 4013, 4039, 4040, 5555, 5556, 5582, 5583) have c = 0, so any
   κ < 0 makes them negative; they hold 362 candidates in the 16 mode tables (about 0.02 % of each region's yield). The
   η rows go negative for κ > 2 − 0.4 ν_nonres. So the physical range is κ ∈ [0, 2 − 0.4 ν_nonres), half of the
   N(0, 1) prior. The first run went to +1.60.
4. **Attempts:** `minuit_fit` runs MIGRAD (strategy 1), MIGRAD (strategy 2), then MIGRAD from a Gauss–Newton point, and
   returns only the last; the first two results (finite, invalid) are lost; no attempt checks that its start is finite.
5. **Gauss–Newton restart** (`Objective.fit`): full steps, no line search, no check that the deviance falls or stays
   finite, no limits (only r_bg, ν_nonres and the norms are clipped afterwards), no convergence flag.
6. **Bins with ν ≤ 0** make the whole term ∞ (`deviance_terms`); with every weight ≥ 0 (limits of fact 2) ν can only
   reach 0, not go below, and only if every MC event of a bin gets weight 0.
7. **Fit mask:** a bin enters if it holds ≥ 1 raw MC event (`min_mc = 1`); 170 of the 1382 fitted bins have a
   prediction below 1; Barlow–Beeston-lite accounts for the MC statistics.
8. **ν_nonres** starts on its boundary 0 (moved 10⁻⁶ inside) and ended there in the first run; a minimum on a limit
   often makes MIGRAD or HESSE invalid. The closure keeps it fixed at 0, as M5.

*Options and recommendation.*

| # | Item | Options | Recommended |
|---|---|---|---|
| a | Physical limits | (a1) Minuit limits from fact 2 (slightly inside), also for k_etapipi [0, 2) and s_gap (−0.05, 1.14); a has none; (a2) reparameterize θ and the gap nuisances so every value is physical; (a3) no limits, rely on a penalty for negative weights | (a1); a parameter that ends on a limit is reported (M6.8) |
| b | Attempts | (b1) record every attempt (start, deviance, valid, EDM, calls, values) in the JSON and return the best one (valid with the lowest deviance, else the lowest finite); never start from an infinite point; (b2) as now | (b1) |
| c | Restart when MIGRAD fails | (c1) keep the Gauss–Newton restart of M6.2, made safe: steps halved until the deviance falls and stays finite, each step projected into the limits, a convergence flag, used only if better; then SIMPLEX → MIGRAD as the last try; (c2) replace Gauss–Newton by SIMPLEX → MIGRAD (a change of M6.2) | (c1) |
| d | Bins with ν ≤ 0 | (d1) keep ∞ (unreachable inside the limits except ν = 0 exactly) and name the bins and terms in the output; (d2) a finite quadratic continuation below a small ν | (d1) |
| e | Fit mask | (e1) keep ≥ 1 raw MC event (Barlow–Beeston-lite covers the MC statistics; the failure came from negative weights); (e2) raise to e.g. ≥ 10, or merge sparse bins | (e1); revisit at B5 |
| f | ν_nonres on its boundary | (f1) two stages: fit with ν_nonres fixed at 0, then free it from that point and report whether it moves (the better of the two is kept); (f2) free from the start, as now; (f3) fixed at 0 in the tuning | (f1) |

The k_etapipi range of fact 3 is a model point (the negative half of its prior is unphysical as coded); an
alternative would be to take the ππ rate in proportion to c × BF for κ < 0 (bound then about −0.16). With (a1) the
limit [0, 2) is used and the prior stays as decided; to revisit at B4 if the parameter matters.

**Decision (user, 2026-12-04): a1, b1, c1, d1, e1, f1, AGREED**, to be implemented at once.

*Implementation (DONE 2026-12-04).*

| File | Change |
|---|---|
| `scripts/tools/bbbar_fit.py` | `physical_limits(W)` computes the ranges of fact 2 from the model constants (open bounds 10⁻³ inside): N₁, N₂, r_s, r_SL, r_bg > 0.001; θ (−0.999, 1.199); ε (−0.138, 0.999); k_dds (−1.999, 2.273); s_gap (−0.052, 1.145); k_d1 (−23.3, 12.96); k_etapipi [0, 1.999]; ν_nonres [0, 1]; a none. `default_limits` uses them (and > 0.001 for the free normalizations). `minuit_fit` rewritten: per stage MIGRAD (strategy 1) → MIGRAD strategy 2 → MIGRAD from a safe Gauss–Newton point → SIMPLEX + MIGRAD, stopping at the first valid; no MIGRAD from a point with an infinite deviance; ν_nonres first fixed at its start, then freed from the best point (`TWO_STAGE`); every attempt recorded (stage, name, start deviance, deviance, valid, EDM, calls, values); the best kept (valid first, then the lowest deviance) and HESSE run on it. `safe_gauss_newton`: steps halved until the deviance is finite and lower, every point projected into the limits, a convergence flag; used only if converged and better. `Objective.gn_step` (the step of `fit`, which is unchanged) and `Objective.nonpositive_bins` |
| `scripts/5_BBbkg_tuning.py` | the closure runs without limits (its minimum is the start, inside every range; with the limits the dry run failed: k_etapipi starts on its bound 0, and Minuit's error transform near the narrow s_gap range gave HESSE / expected = 1.13 for s_gap); the data fit uses the physical limits; the JSON `status` gets `attempts`, `kept`, `limits`, `nonpositive_bins`; `config.minimizer` describes the chain |
| `scripts/tests/test_bbbar_tuning.py` | new `test_fit_robustness` (6 tests in the file now): every row of the PDG table keeps a weight ≥ 0 with each parameter at both bounds (s_gap over the map ratios, k_d1 through the D₁ weights); a start with ν < 0 is skipped without limits and fitted with them; the safe Gauss–Newton stays inside a tight limit and lowers the deviance; the joint synthetic fit runs both stages with every attempt inside the limits and ends valid. The dry run checks the new JSON fields and that the closure's Asimov deviance is below 10⁻¹² |

*Found during the implementation (to decide).* The upper bound of k_etapipi depends on ν_nonres: the η rows stay ≥ 0
for κ ≤ 2(1 − ν·moved/S_η), and moved/S_η ≤ 0.200, so κ ≤ 1.60 at ν_nonres = 1. The agreed box [0, 2) is exact
only at ν_nonres = 0; the corner κ > 1.6 with ν_nonres > 0 still gives negative η weights (the test documents it). The
first run had κ = 1.595 with ν_nonres = 0.

*Second finding (to decide).* The s_gap range (−0.052, 1.145) comes from the toy gap-shape maps (ππ lepton-momentum
ratios 0.13 … 19.8 in the tails); the expected σ of s_gap on the real samples is 0.095, larger than the distance 0.052
to the lower limit, so in the data fit s_gap may end on its limit and its HESSE error is then of limited meaning. The
maps are toys, to be replaced by the recommended gap MC (M3).

*Tests (2026-12-04), all passing:* `test_bbbar_tuning.py` 6, `test_bbbar_fit.py` 9, `test_bbbar_toys.py` 8,
`test_bbbar_model.py` 16, `test_pdg_match.py` 38, `test_decay_table.py` 15.

*What changed (before → after).* No committed number moves (M5 does not use `minuit_fit`); the tuning output changes
at the analyst's next run: the fit can no longer leave the physical ranges, and the JSON shows every attempt.

**Decisions on the two findings (user, 2026-12-05): both recommendations AGREED**, implemented with M6.8. (1) The upper
limit of k_etapipi becomes 1.6 (= 2(1 − 0.200), safe for every ν_nonres in [0, 1]) instead of 2. (2) The s_gap range
stays as computed from the toy maps; a parameter that ends on or near a limit is flagged in the outputs (M6.8), until
the recommended gap MC replaces the toy maps.

#### M6.8 Outputs of the tuning (opened 2026-12-05)

*Context.* The tuning JSON and plots are what the later steps (B4–B10, the notebooks through `tuned_weights`) read. The
first run showed that a failed fit is not marked: the numbers of an invalid point look like a result and could be
used. This point decides how the outputs state the status of the fit and how `tuned_weights` reacts to it.

*Facts (2026-12-05; `scripts/5_BBbkg_tuning.py`, `scripts/tools/bbbar_model.py`).*

1. `config.covariance_valid` is set from the fit model alone (`5_BBbkg_tuning.py:283`); in the first run it was true
   while `status.valid` was false and every error NaN.
2. The JSON is written with `json.dump(..., default=float)` (line 296), which writes the non-standard tokens `NaN` and
   `Infinity` (570 and 2 lines in the first run); strict JSON readers (and some tools) reject them.
3. The plots label the fitted prediction "MC after tuning" (line 213) and the page title carries only the tag and date
   (line 301), whatever the fit status.
4. A failed closure is printed and recorded (`closure.passed`) but does not change anything else.
5. `tuned_weights(samples, tuning, region, channel, ...)` (`bbbar_model.py:1000`) reads `parameters` and `norms` and
   never looks at `status` or `closure`; it would have applied θ = −1.42. The M6.5 record above gives it with three
   arguments; it has four (channel).
6. Since M6.7 the parameters have limits. Minuit gives per parameter `lower_limit` / `upper_limit` and a global
   `fmin.has_parameters_at_limit`, but no per-parameter "on a limit" flag; HESSE errors of a parameter within about
   1σ of a limit are distorted by the bounded transform (the s_gap case of M6.7).
7. `summary()` prints status and closure; nothing is stored about "near a limit".

*Options.*

| # | Item | Options | Recommended |
|---|---|---|---|
| a | One status flag | (a1) `status.usable` = fit valid, HESSE accurate, finite deviance, no bin with ν ≤ 0, closure passed; `status.reasons` lists what failed; `config.covariance_valid` = fit model allows it and the fit is usable; (a2) only fix `covariance_valid` | (a1) |
| b | Parameters at a limit | (b1) per parameter `at_limit` (distance to a bound < 10⁻³ of the range or of 1) and `near_limit` (distance < 1 HESSE σ), listed in `status.at_limit` / `status.near_limit`; a parameter at a limit does not make the fit unusable but is named; (b2) none | (b1) |
| c | Strict JSON | (c1) NaN / ∞ written as `null` (`allow_nan=False` after conversion); (c2) as now | (c1) |
| d | Plots | (d1) the page title carries the status (usable / NOT USABLE and the reasons); when not usable the fitted curve is labelled "MC at the last fit point (fit not usable)"; parameters at a limit listed on the first page; (d2) as now | (d1) |
| e | Closure failure | (e1) the data fit still runs (its result is informative) but `usable` is false and a warning is printed; (e2) stop before the data fit | (e1) |
| f | `tuned_weights` | (f1) raise an error if the JSON is not `usable`, unless `allow_unusable=True` is passed (then a warning); a plain parameter dict is accepted as now; (f2) warn only | (f1) |

The M6.5 text is corrected to the four-argument signature with the implementation.

**Decision (user, 2026-12-05): a1, b1, c1, d1, e1, f1, AGREED**, to be implemented at once (with the two M6.7
findings).

*Implementation (DONE 2026-12-05).*

| File | Change |
|---|---|
| `scripts/tools/bbbar_fit.py` | `physical_limits`: k_etapipi upper limit 2(1 − max moved/S_η) − 10⁻³ = 1.599 (was 1.999), computed from the η rows of the model |
| `scripts/5_BBbkg_tuning.py` | `status.usable` and `status.reasons` (fit valid, HESSE accurate, finite deviance, no bin with ν ≤ 0, closure passed); `status.at_limit` / `status.near_limit` and per parameter `at_limit` / `near_limit` (`limit_flags`: on a limit = within 10⁻³ of the range, or of max(1, \|bound\|) one-sided; near = within 1 HESSE σ); `config.covariance_valid` = fit model allows it and the fit is usable; strict JSON (`strict_json`: NaN and ∞ → null, `allow_nan=False`); plots: the page title carries "fit usable" or "fit NOT USABLE (reasons)", the fitted curve of an unusable fit is red and labelled "MC at the last fit point (fit not usable)", the first page lists the parameters on or within 1σ of a limit; a warning is printed after a failed closure and for an unusable fit; `summary` prints the status; `meta.decisions` cites M6.1–M6.8 |
| `scripts/tools/bbbar_model.py` | `tuned_weights(samples, tuning, region, channel, model=None, column='BB_weight', norms=True, allow_unusable=False)`: a tuning JSON that is not usable raises a ValueError (an older JSON without the flag counts as usable only if its fit was valid and its closure passed), `allow_unusable=True` gives a warning instead; a plain parameter dict is used as before |
| `scripts/tests/test_bbbar_tuning.py` | new `test_output_flags` (limit flags, usable and reasons, strict JSON, the plots of an unusable fit on US Letter, `tuned_weights` refusing an unusable tuning and the committed first run of 2026-12-04, the warning with `allow_unusable`, a plain dict accepted); the dry run checks `usable`, `covariance_valid` and that the JSON has no NaN / Infinity token; `test_fit_robustness` checks the k_etapipi bound 1.599 with ν_nonres = 1 |

*Tests (2026-12-05), all passing:* `test_bbbar_tuning.py` 7, `test_bbbar_fit.py` 9, `test_bbbar_toys.py` 8,
`test_bbbar_model.py` 16, `test_pdg_match.py` 38, `test_decay_table.py` 15.

*Signature of `tuned_weights` (correcting M6.5 above, which gives three arguments):* `tuned_weights(samples, tuning,
region, channel, ...)`.

*What changed (before → after).* No committed number moves. In the tuning output: the k_etapipi limit 1.999 → 1.599;
new fields `status.usable`, `status.reasons`, `status.at_limit`, `status.near_limit`, per-parameter `at_limit` /
`near_limit`; `config.covariance_valid` now false for an unusable fit (it was true in the first run); NaN / Infinity
written as null. `tuned_weights` now refuses the committed first-run JSON.

## 4. Piece 5: code layout and committed inputs

*Context.* Step B1 was split into five pieces (old plan B.13; the list is now in `docs/B1_PIECE1_REVIEW.md`,
"The five pieces of step B1"). Piece 5 fixes where the code of step B1 lives and which inputs are
committed. It applies to all modules of step B1: `decay_table.py` (piece 1), `pdg_match.py` (piece 2) and
the model code of this file (`bbbar_model.py`, `bbbar_toys.py`).

**Decision: AGREED** (old plan B.13, piece 5).
- Develop and test in separate modules; merge into `utilities.py` at the end if it fits (once step B1 is
  complete; for the model code see section 1, "Order and code layout").
- `Samples/dec/evt_rel08.pdl` (the EvtGen particle list of release 08: names → PDG codes, charges) is
  committed next to the decay file.
- The cached PDG table (`Samples/dec/pdg_bf_B_2026.json`): with piece 2 (`docs/B1_PIECE2_REVIEW.md`).

Background: `utilities.py` (now split into `utilities.py`, fitting and plotting files) is the shared library
of the analysis; the BBbar classification and weights of the former `bbbar_reweighting.py` are already merged
into it, and it will hold the shared model definition of Part B.

## 5. Map from the old layout

| Before 2026-12-01 | Now |
|---|---|
| title "B0 model code" | "Step B1 model code" (step B0 is now step B1) |
| section 1, Decisions | "Points dealt with" (one line each) and details section 1 (full text) |
| section 2, Input and output files | details section 2 (`bbbar_model_norms.json` row added from section 3.2) |
| section 3.0–3.2 | details sections 3.0–3.2 (unchanged numbers; the share table of fact 6 moved to the big-picture tables) |
| old plan B.13, piece 5 | details section 4 |
| step names in the text | B1 (composition study) → B2; B3 (Fisher) → B4; B4 (tuning code) → B5; B9 (hand-over to the SR) → B10 |
| "piece-4 3.3", "the 3.3 method/numbers/table"; "piece-3 3.6"; "decision 3.3" | point 4.3; piece-3 point 3.3 (old piece-3 section 3.6); piece-3 decision 3.3 |
