# Part B: BBbar background control regions and BBbar background model (plan)

*Naming (2026-12-01): Part B steps renumbered (old B0–B9 = new B1–B10; step B1 is the former B0, the decay-table step); the Part B design pieces are now "design topics"; the old plan was split into PLAN_A/B/C. Regions renamed 2026-12-01: SR, CC-comb (former comb CR), WC-tight (former WC with the SR cut), WC-comb (former WC); RS is now CC.*

Main goal: predict the comb + hadB background in the signal region (SR) from the control regions
(the tuning region CC-comb and the wrong-charge regions WC-comb and WC-tight), with a physics-based
correction of the generator and an uncertainty that the SR fit can use.

Last updated: 2026-12-05 (parameter table rewritten with full definitions, section 4). Before: 2026-12-04 (M6 first run checked; plan M6.6–M6.8; B3 input). Before: 2026-12-01 (split from the old plan, whose last update was 2026-11-27; status taken from
`docs/B1_MODEL_CODE_REVIEW.md`: M1 and M2 DONE 2026-11-30; share tables of 2026-12-01 added; regions renamed
and B2 decisions of 2026-12-01 added).

**How to read this file.** This is the big picture only. Each section ends with links; the reasons,
facts, options and dated decisions are in the review files. Start with sections 1–3, then the model
(section 4) and the steps (section 5).

**Status labels** (used in all Part B and Part C files)

| Label | Meaning |
|---|---|
| **DONE** | implemented and run (tests pass) |
| **AGREED** | discussed and agreed, not implemented yet |
| **STATED** | an input or fact provided by the analyst |
| **PROPOSED** | suggested, not yet discussed point by point |
| **OPEN** | still to be settled |

**How the discussion runs.** A complicated topic is split into physically meaningful points, discussed
one at a time. A point becomes AGREED only after explicit agreement; the next starts only then.

## Terms used below

| Term | Meaning |
|---|---|
| comb | `bkg_combinatorial`: true D and true ℓ from *different* B mesons of the same BB̄ event (two B decays to model: the "D side" and the "ℓ side") |
| hadB | `bkg_hadronicB_secondaryL`: true D and true ℓ from *one* hadronic B decay, the ℓ from a secondary charm decay (one B decay to model) |
| SR | signal region, `lgb_tight` (Part A, `docs/PLAN_A_SR_BDT_CUT.md`) |
| CR | control region (generic) |
| CC / WC | correct-charge reconstruction (the regular one: D and ℓ of opposite charge, as for signal; formerly "RS", right sign) / wrong-charge (same-sign) reconstruction |
| BBbar background control regions | the control regions of the BBbar background study, CC-comb, WC-tight and WC-comb together (user, 2026-12-01; also "combinatorial control regions") |
| CC-comb | the tuning region: correct charge, a BDT cut that selects comb + hadB; today `lgb_comb`, later the tuned cut of step B7 (former "comb CR") |
| WC-comb | wrong charge with the CC-comb cut (former "WC", "WC with the comb cut") |
| WC-tight | wrong charge with the SR cut `lgb_tight` (former "WC with the SR cut"); data blind until step B9 |
| BCS | best-candidate selection (one candidate per event) |
| exclusive / PYTHIA | a B decay generated from an explicit line of the decay file / by PYTHIA (inclusive, "the rest") |
| c | correction of one exclusive decay line: c = BF_PDG / BF_MC (1 if no measurement), with uncertainty σ_c |
| N₁, N₂ | scale factors of the unmeasured hadronic B decays with one charm quark (b → c + light quarks) and with a cc̄ pair (b → cc̄s(d)) |
| NP | nuisance parameter of a fit |
| u | transfer coefficient: non-closure per unit of composition distance D(X, Y) between two samples |
| D(X, Y) | composition distance between samples X and Y: √Σ_c (f_X,c − f_Y,c)², f_X,c = share of the comb + hadB yield of X in model class c (`docs/B_DESIGN_REVIEW.md`, section 3) |

## 1. Goal and why

- **STATED.** Comb + hadB are badly modeled by the generator, mainly through poorly simulated hadronic B
  decays (wrong or missing branching fractions, PYTHIA "rest"). A normsys prior alone is not enough.
- **AGREED.** Replace `lgb_comb` with an optimized BDT cut that selects comb + hadB (the **target**) and
  suppresses everything else (the **contamination**: Dτν, D\*τν, D\*\*τν, Dℓν, D\*ℓν, D\*\*ℓν + gap,
  fakeD, continuum, fakeL, fakeTracks).
- **AGREED.** The comb + hadB events in the tuning region (CC-comb) must come from similar physics sources
  as in the SR: similar decay composition and a similar 2D distribution of the fit variables.
- **Use.** If CC-comb is pure enough it becomes a simultaneous fit channel; otherwise the data/MC
  correction measured there is applied in the SR, and its uncertainty becomes the prior. PROPOSED: both
  uses are equivalent for the expected uncertainty if the prior keeps the correlations: in pyhf one
  normsys per eigenvector of the parameter covariance, on all affected templates.
- **Target of the CC-comb cut (AGREED in principle):** the expected uncertainty of the predicted SR comb + hadB
  yield, σ_B/B = √(gᵀ C g) / B_SR (C from the Fisher matrix of the CC-comb fit on MC, g = derivatives of the SR
  yield), plus a transfer term σ_transfer = u × D(CC-comb, SR). Only MC enters the target; the CC-comb data are
  not looked at while choosing the cut. The result replaces the comb placeholder of Part A.

Design status: topics 1 and 3–7 AGREED; topic 2 (why the current parameters misbehave, regularization)
discussed, revisit if needed.

Details: `docs/B_DESIGN_REVIEW.md`, sections 1–3 (goal and use, definitions, target of the CC-comb cut
optimization with the contamination priors and MC statistics) and 4 (inputs and baseline, existing tuning
result); design topics: its table "Design topics and other items".

## 2. Samples and regions

One signal region and three control regions, named by the charge of the reconstruction (correct charge
CC = the regular reconstruction; wrong charge WC) and the BDT cut (user, 2026-12-01).

| Region | Charge | Definition | Role |
|---|---|---|---|
| SR | CC | `lgb_tight` → BCS → D_M window (in the sample tables the window is the `dm_region` column) | where the prediction is needed |
| CC-comb (former comb CR, RS "pure corner") | CC | `lgb_comb` → BCS (DECIDED by the user, 2026-12-01: `common_cut` is dropped; the tuning region is defined by `lgb_comb`, later by the tuned BDT cut of step B7, then BCS) | tuning sample |
| WC-comb (former WC with the comb cut) | WC | trees `B0_wc_e`, `B0_wc_mu`; same cut as CC-comb (PROPOSED), own BCS | AGREED: used in the tuning (different mix of the same physics) |
| WC-tight (former WC with the SR cut) | WC | `lgb_tight` → BCS on the WC trees | AGREED: blind check once the model is frozen (step B9); its data stay blind until B9; its MC composition is exported like the others |

**CC-comb band next to the SR** (former "RS band"; a part of CC-comb, not a fifth region): CC-comb with a
lower bound on `sig_prob`, just below the SR's `sig_prob>0.52` (PROPOSED cut direction); more SR-like, more
contaminated; cross-prediction with the rest of CC-comb. The band is chosen later from the coarse `sig_bin`
column of the sample tables (`sig_prob` < 0.1, 0.1–0.3, ≥ 0.3), one band only (user, 2026-12-01: few
slices, because the statistics go down with each slice).

D_M: the D_M signal window is not cut in the sample tables; it is the column `dm_region` (rule of
2026-12-01, also for future steps: keep a selection as a column rather than cut on it).

Disjointness (AGREED): CC-comb = CC-comb cut and not SR cut, at candidate level; event-level overlap is
accepted but measured. The SR has no `combinatorial_prob` cut, so CC-comb is in effect a `sig_prob` sideband.

**Key cuts (STATED)**

| Name | Definition |
|---|---|
| `lgb_tight` (SR) | `sig_prob>0.52 and fakeD_prob<0.13 and continuum_prob<0.11` |
| `lgb_loose` | `sig_prob>0.2 and fakeD_prob<0.15 and continuum_prob<0.5 and combinatorial_prob<0.6` |
| `lgb_comb` | `fakeD_prob<0.15 and continuum_prob<0.5 and combinatorial_prob>0.5` |
| `common_cut` (former tuning cut; dropped 2026-12-01; only in `Old_scripts/5_BBbkg_weights_optuna_minuit.py` since M6, 2026-12-04) | `1.855 < D_M < 1.885 and fakeD_prob < 0.1 and sig_prob < 0.1` |
| D_M signal window | `1.855 < D_M < 1.885` |
| D_M sidebands | `D_M < 1.85 or 1.9 < D_M` |

| Sample | Trees |
|---|---|
| correct charge (CC), candidate level | `B0_e`, `B0_mu` |
| wrong charge (WC), candidate level | `B0_wc_e`, `B0_wc_mu` |
| current CC-comb (tuning input) | `MC_{e,mu}_comb`, `Data_{e,mu}_comb` in `Samples/4S_{run}_deimos_BDT_{e,mu}_3.root` (without BCS since the regeneration; `lgb_comb` → BCS applied after loading, user 2026-12-01) |
| input of the SR sample tables | `MC_{e,mu}_loose` in the same files: regenerated without BCS (user, 2026-12-01); the SR chain is `lgb_tight` → BCS (cut, then BCS) |

**Sample tables (DONE, 2026-11-13; re-exported 2026-12-02).** `csv_output/bbbar_modes_<run>_<ch>_<region>.csv`;
per decay mode and side, PID-weighted yield in `sum_w`. They are the test data of the model code and the
input of step B2.
- *First export (2026-11-13, replaced 2026-12-02):* 12 files, {run1, run2} × {e, μ} × {CC-comb, WC-comb, SR}
  (`bbbar_modes_<run>_<ch>_CC-comb.csv`, `..._WC-comb.csv`, `..._SR.csv`; former names `..._combCR.csv`,
  `..._wc_combCR.csv`). All 72 tables pass `validation_report`. They predate the `dm_region` and `sig_bin`
  columns and are read as 'all' for both.
- *Re-export by the user (DONE 2026-12-02; decision of 2026-12-01):* 16 files, WC-tight added (MC only; its data stay
  blind until B9). New columns instead of cuts: `dm_region` ('window' 1.855 < D_M < 1.885; 'sideband'
  D_M < 1.85 or > 1.9; 'gap' in between) and `sig_bin` (`sig_prob` < 0.1, 0.1–0.3, ≥ 0.3; for the CC-comb
  band). The SR tables follow `lgb_tight` → BCS (the `MC_*_loose` trees were regenerated without BCS).
  The gap is not in the tables: the reconstruction keeps only 1.79–1.82, 1.855–1.885 and 1.92–1.95 GeV
  (`Recon_scripts/2_Reconstruction.py:137`); old and new tables were exported with cut → BCS.

**Luminosity (STATED).** run1 ≈ 365/fb, run2 (partial) ≈ 125/fb, total ≈ 490/fb; generic MC is 4 × data.

## 3. What the background is made of

Three tables of the comb + hadB composition by model class (source: `bbbar_model` on the 12 sample
tables, e and μ, run1 and run2 summed, 2026-12-01).

**How to read them.**
- Rows are the model classes of section 4: first the hadronic classes (measured lines with a fixed c, N₁,
  N₂), then the semileptonic ones (r_SL, τ, broad D\*\*, gap), then "Other".
- Each cell is "raw / with nominal c": raw MC, and MC with every B decay weighted by the nominal c of its
  own decay-file row. In % of the column.
- Table 1 counts both B decays of each comb event and the one B decay of each hadB event. Table 2 counts
  the B that made the D (comb D side + hadB). Table 3 counts the B that made the lepton (comb ℓ side +
  hadB). hadB has a single B that makes both the D and the lepton, so it is in all three tables.
- The last row gives the number of B decays counted (raw sum of weights).

What to take from them: the B of the D is over 90 % hadronic in every region. Its largest class is
PYTHIA single charm (N₁; raw about 37 % in CC-comb and 51 % in WC-comb), except in the SR, where the
measured exclusive lines (33 %) come before PYTHIA single charm (26 %). The B of the lepton is 61–67 %
hadronic in CC-comb and SR but 75 % semileptonic in WC-comb. That different mix is why WC-comb adds
information. WC-tight is not in these tables (12 tables of 2026-12-01); its shares per channel are in
`csv_output/bbbar_composition_shares.csv` since the re-export (2026-12-02): it resembles WC-comb (D = 4.2 %),
not the SR (D = 19.7 %); `docs/B2_COMPOSITION_REVIEW.md`, B2.9.

**Table 1: both B decays of every event (comb: two, hadB: one)**

| Class | CC-comb | SR | WC-comb |
|---|---|---|---|
| Measured hadronic exclusive (fixed c) | 22.4 / 18.6 | 25.1 / 21.2 | 15.5 / 12.2 |
| N₁: unmeasured single-charm exclusive | 0.4 / 0.4 | 0.2 / 0.2 | 0.5 / 0.4 |
| N₁: PYTHIA single charm, ε "same" | 29.4 / 30.8 | 23.2 / 24.6 | 25.0 / 26.1 |
| N₁: PYTHIA single charm, ε "other" | 2.6 / 2.7 | 2.1 / 2.3 | 4.0 / 4.2 |
| N₁: PYTHIA single charm, rest (D_s, baryon) | 0.9 / 1.0 | 0.8 / 0.9 | 0.3 / 0.4 |
| N₂: D(\*)D̄(\*)K\* family (θ) | 6.1 / 6.4 | 7.0 / 7.5 | 3.3 / 3.4 |
| N₂: D_s class, exclusive (r_s) | 2.5 / 2.6 | 2.5 / 2.6 | 2.4 / 2.5 |
| N₂: other exclusive (charmonium, …) | 0.4 / 0.4 | 0.5 / 0.5 | 0.2 / 0.2 |
| N₂: PYTHIA (D_s class included) | 10.7 / 11.2 | 12.9 / 13.7 | 6.7 / 7.0 |
| SL: D, D\*, D₁, D₂\* ℓν (r_SL) | 17.3 / 17.2 | 17.8 / 18.0 | 31.4 / 31.1 |
| SL: τν of those (r_SL) | 2.7 / 2.4 | 3.9 / 3.6 | 2.9 / 2.5 |
| SL: broad D\*\* ℓν and τν (r_broad+gap) | 1.9 / 0.7 | 1.7 / 0.6 | 3.2 / 1.3 |
| SL gap: D(\*)ηℓν | 1.0 / 4.5 | 0.8 / 3.7 | 1.6 / 7.1 |
| SL gap: D(\*)ππℓν | 0.6 / 0.6 | 0.4 / 0.4 | 1.0 / 0.9 |
| SL gap: non-resonant D(\*)πℓν (masked, c = 0) | 0.6 / 0.0 | 0.5 / 0.0 | 1.2 / 0.0 |
| Other (charmless, X_uℓν, D_sKℓν, vetoed) | 0.5 / 0.5 | 0.4 / 0.4 | 0.8 / 0.8 |
| **all hadronic** | **75.4 / 74.1** | **74.4 / 73.4** | **58.0 / 56.4** |
| **all semileptonic b → c** (r_SL, τ, broad D\*\*, gap) | **24.1 / 25.4** | **25.2 / 26.3** | **41.3 / 42.9** |
| B decays counted (raw sum_w) | 647,472 | 219,296 | 680,272 |

**Table 2: the B of the D (comb D side + hadB)**

| Class | CC-comb | SR | WC-comb |
|---|---|---|---|
| Measured hadronic exclusive (fixed c) | 27.5 / 23.2 | 33.2 / 28.4 | 22.2 / 17.8 |
| N₁: unmeasured single-charm exclusive | 0.4 / 0.4 | 0.1 / 0.1 | 0.8 / 0.7 |
| N₁: PYTHIA single charm, ε "same" | 34.1 / 36.1 | 23.8 / 25.5 | 43.3 / 46.0 |
| N₁: PYTHIA single charm, ε "other" | 2.7 / 2.8 | 2.0 / 2.1 | 7.2 / 7.7 |
| N₁: PYTHIA single charm, rest (D_s, baryon) | 0.1 / 0.1 | 0.1 / 0.1 | 0.1 / 0.1 |
| N₂: D(\*)D̄(\*)K\* family (θ) | 9.2 / 9.7 | 10.0 / 10.7 | 5.0 / 5.3 |
| N₂: D_s class, exclusive (r_s) | 3.3 / 3.5 | 3.2 / 3.4 | 4.0 / 4.2 |
| N₂: other exclusive (charmonium, …) | 0.6 / 0.7 | 0.7 / 0.8 | 0.3 / 0.4 |
| N₂: PYTHIA (D_s class included) | 15.6 / 16.5 | 18.0 / 19.3 | 10.0 / 10.7 |
| SL: D, D\*, D₁, D₂\* ℓν (r_SL) | 3.0 / 3.1 | 4.4 / 4.5 | 3.0 / 3.0 |
| SL: τν of those (r_SL) | 2.0 / 1.8 | 2.9 / 2.8 | 2.1 / 1.8 |
| SL: broad D\*\* ℓν and τν (r_broad+gap) | 0.7 / 0.2 | 0.9 / 0.2 | 1.0 / 0.2 |
| SL gap: D(\*)ηℓν | 0.4 / 1.8 | 0.4 / 1.8 | 0.4 / 1.9 |
| SL gap: D(\*)ππℓν | 0.2 / 0.2 | 0.1 / 0.2 | 0.3 / 0.3 |
| SL gap: non-resonant D(\*)πℓν (masked, c = 0) | 0.1 / 0.0 | 0.1 / 0.0 | 0.2 / 0.0 |
| Other (charmless, X_uℓν, D_sKℓν, vetoed) | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| **all hadronic** | **93.5 / 93.0** | **91.1 / 90.5** | **93.0 / 92.8** |
| **all semileptonic b → c** (r_SL, τ, broad D\*\*, gap) | **6.5 / 7.0** | **8.9 / 9.5** | **7.0 / 7.2** |
| B decays counted (raw sum_w) | 351,764 | 133,069 | 342,461 |

**Table 3: the B of the lepton (comb ℓ side + hadB)**

| Class | CC-comb | SR | WC-comb |
|---|---|---|---|
| Measured hadronic exclusive (fixed c) | 21.1 / 17.1 | 29.5 / 24.7 | 8.9 / 6.9 |
| N₁: unmeasured single-charm exclusive | 0.3 / 0.3 | 0.2 / 0.2 | 0.1 / 0.1 |
| N₁: PYTHIA single charm, ε "same" | 20.8 / 21.9 | 15.2 / 16.4 | 7.0 / 7.2 |
| N₁: PYTHIA single charm, ε "other" | 2.1 / 2.2 | 1.6 / 1.7 | 0.8 / 0.9 |
| N₁: PYTHIA single charm, rest (D_s, baryon) | 1.6 / 1.7 | 1.3 / 1.4 | 0.6 / 0.6 |
| N₂: D(\*)D̄(\*)K\* family (θ) | 4.3 / 4.6 | 5.4 / 5.8 | 1.6 / 1.6 |
| N₂: D_s class, exclusive (r_s) | 2.4 / 2.5 | 2.7 / 2.9 | 0.9 / 0.9 |
| N₂: other exclusive (charmonium, …) | 0.4 / 0.4 | 0.4 / 0.5 | 0.1 / 0.1 |
| N₂: PYTHIA (D_s class included) | 8.1 / 8.5 | 10.3 / 11.0 | 3.3 / 3.4 |
| SL: D, D\*, D₁, D₂\* ℓν (r_SL) | 28.8 / 28.7 | 25.0 / 25.6 | 59.5 / 57.8 |
| SL: τν of those (r_SL) | 3.0 / 2.7 | 3.5 / 3.4 | 3.6 / 3.2 |
| SL: broad D\*\* ℓν and τν (r_broad+gap) | 2.8 / 1.2 | 2.0 / 0.8 | 5.3 / 2.2 |
| SL gap: D(\*)ηℓν | 1.5 / 6.6 | 1.0 / 4.5 | 2.8 / 12.0 |
| SL gap: D(\*)ππℓν | 0.9 / 0.9 | 0.6 / 0.6 | 1.6 / 1.5 |
| SL gap: non-resonant D(\*)πℓν (masked, c = 0) | 1.0 / 0.0 | 0.8 / 0.0 | 2.1 / 0.0 |
| Other (charmless, X_uℓν, D_sKℓν, vetoed) | 0.8 / 0.8 | 0.6 / 0.6 | 1.5 / 1.5 |
| **all hadronic** | **61.2 / 59.1** | **66.5 / 64.6** | **23.4 / 21.7** |
| **all semileptonic b → c** (r_SL, τ, broad D\*\*, gap) | **38.0 / 40.0** | **32.9 / 34.8** | **75.1 / 76.7** |
| B decays counted (raw sum_w) | 351,764 | 133,069 | 342,461 |

Per-table (comb D, comb ℓ, hadB separately) and per-flavor shares: `docs/B1_MODEL_CODE_REVIEW.md`, M1.

## 4. The model in one page

**What a model is (AGREED, design topic 1).** A rule that turns an event's MC truth into a weight with a
few parameters. Tuning finds the parameters in the tuning regions (CC-comb, WC-comb); prediction applies
the same rule to the SR MC.
Factors multiply; each parameter is attached to one step of the decay chain (then multiplying is exact).
Global effects are corrected globally: K_L is in Part C (`docs/PLAN_C_KL_CHECK.md`), form factors later.

**How the corrections enter (AGREED, B1 piece 4, point 4.1).**
- Every c is a **nominal event weight** in all samples (CC-comb, WC-comb, WC-tight, SR). The weight of one B
  decay is c × the parameters of its class; a comb event multiplies its two B decays, hadB has one; the D₁ factor
  multiplies the event once.
- The σ_c are **not free parameters**: toys of all c, drawn from the source model of 4.2 (each c a sum of
  named sources), go through the linearized tuning into the SR prediction and enter the SR prior as a few
  **eigen-NPs** (shared with the SR templates at B10). No unitarity rescaling.
- Weights act on comb and hadB only (scope is a code parameter; applying them to every component in the
  tuning regions is a possible change, provided the same weights enter the SR templates at B10).
- The contamination components get nuisances θ_k with priors (fakeD and continuum measured in their own
  CRs; fixed widths for the others); see `docs/B_DESIGN_REVIEW.md`.

**Parameters at a glance.** "Prior" is a penalty in the fit, not a hard range (see "How to read the
priors" below). Fit range: the range the minimizer may explore, set so that no weight turns negative (M6.7).

| Parameter | One-line meaning | Acts on (model class) | Prior | Fit range | Source of the prior | Status |
|---|---|---|---|---|---|---|
| c (per line) | fixed correction of one decay-file line, BF_PDG / BF_MC | measured exclusive lines | fixed; σ_c in eigen-NPs | – | PDG, piece 2 | DONE |
| N₁ | scale of unmeasured single-charm hadronic B decays | `n1_excl`, `n1_py_*` | free (start 1) | > 0 | – (unitarity 1.134 / 1.170 for comparison) | DONE (M2) |
| ε | isospin split of PYTHIA single charm | `n1_py_same`, `n1_py_other` | 0.2 ± 0.2 | −0.138 … 0.999 | BaBar 2007 D X rates, point 4.3 | DONE (M2) |
| N₂ | scale of unmeasured b → cc̄s(d) decays | `n2_*` | 0.93 ± 0.13, ρ(N₂, r_s) = −0.6 | > 0 | wrong-sign D X rate, point 3.2 | DONE (M2) |
| r_s | extra scale of the D_s subset of N₂ | `n2_ds_excl`, `n2_ds_py` | 1.00 ± 0.25 | > 0 | D_s X rate, point 3.2 | DONE (M2) |
| θ | direct-D± share in the D(\*)D̄(\*)K\* family | `n2_theta_direct`, `n2_theta_rest` | −0.35 ± 0.35 | −0.999 … 1.199 | measured D(\*)D̄(\*)K pattern, point 4.4 | DONE (M2) |
| a | multiplicity slope of PYTHIA decays | all `*_py` cells | free (start 0) | none | – | DONE (M2) |
| k_d1 | D₁(2420) → D\*π vs Dππ split | events whose D comes from a D₁ | 0 ± 1 | −23.3 … 13.0 | PDG D₁ table, point 4.5 | DONE (M2) |
| r_SL | scale of B → D, D\*, D₁, D₂\* ℓν (and τν) | `sl_rsl`, `sl_tau_rsl` | 1.00 ± 0.05 | > 0 | HFLAV / PDG exclusive SL, point 4.6 | DONE (M2) |
| r_bg | scale of broad D\*\* and gap SL decays | `sl_broad`, `sl_tau_broad`, gap classes | lognormal, median 1, σ_ln = ln 1.86 | > 0 | inclusive − exclusive SL gap, point 4.6 | DONE (M2) |
| k_dds | D vs D\* split inside the gap | gap classes | 0 ± 1 (± 50 % at k = ±1) | −1.999 … 2.27 | point 4.7 | DONE (M2) |
| ν_nonres | non-resonant D(\*)πℓν taken from the D(\*)η gap | gap classes | half-Gaussian, ν ∈ [0, 1], nominal 0 | 0 … 1 | point 4.7, SL/ME note | DONE (M2) |
| k_etapipi | D(\*)η vs D(\*)ππ split inside the gap | gap classes | 0 ± 1 | 0 … 1.599 | point 4.7 | DONE (M2, range M6.8) |
| s_gap | shape of the gap decays: phase space (0) to resonant (1) | D(\*)η, D(\*)ππ gap lines | 0 ± 1 | −0.052 … 1.145 | point 4.7 d, M3 (toy maps) | DONE (M3) |
| fit norms | fakeD (free), continuum and fakeTracks (normsys) per channel | non-BBbar components | see M6 | > 0 | own control regions | DONE (M6) |
| charmless | measured lines c, unmeasured 1 ± 1, PYTHIA 1 under a | charmless classes | fixed | – | – | DONE |
| FF, lineshape | not a BBbar parameter: global HAMMER + MCAmbulance weights at B10 | every SL B decay | – | – | point 4.8 | AGREED |
| p\*_D slope | slope in the D momentum of PYTHIA decays | `*_py` | free | – | – | later, if needed |

Values in code: `PARAMETERS` and `MVN_PRIOR` in `scripts/tools/bbbar_model.py`; fit ranges:
`physical_limits` in `scripts/tools/bbbar_fit.py`.

**Definitions in full.**

*The weight of an event.* Every B decay in the MC is put into one model class (from its daughter list
and whether it came from an exclusive decay-file line or from PYTHIA). Its weight is

  w_B = c_line × (factor of its class),

with c_line = 1 for PYTHIA decays. A comb event (two B decays involved) gets w_B1 × w_B2, a hadB event
(one B) gets w_B. If the candidate D comes from a D₁(2420), the event gets the D₁ factor on top.
Weights act on comb and hadB only; the other components have their own normalizations ("fit norms").
"Rate-conserving" below means that the parameter moves rate between classes of one B flavor without
changing the total branching fraction of those classes.

*How to read the priors.* A prior μ ± σ is a penalty ((x − μ)/σ)² added to the fit's −2 ln L. It says
"before looking at our data, outside sources put x near μ, with an uncertainty σ". The fit may go beyond
μ ± σ if our data pull hard enough; the penalty grows with each σ. "Free" means no penalty: only our
data decide. "Fixed" means not fitted. The fit range (table) is separate: it only stops the minimizer
from reaching values where a weight would be negative.

- **c (per line).** c = BF_PDG / BF_MC for one exclusive line of the decay file (product, node, isospin and
  external rules of piece 2). Unmeasured lines carry c = 1 ± 1, lines with only a limit c = limit/2 ±
  limit/2. The c are fixed in the tuning; their uncertainties σ_c are propagated by toys into a few eigen
  nuisances of the SR fit (M4, M5), not fitted here.
- **N₁.** One factor for all hadronic B decays with a single charm quark that have no measurement: the
  unmeasured exclusive lines and all PYTHIA single-charm decays. These are the largest class of the B that
  makes the D (about 37 % in CC-comb, table 2). Free, because no inclusive measurement pins this remainder better
  than our data. If the B decays add up to 100 % (unitarity), N₁ would be 1.134 (B⁰) / 1.170 (B⁺); the fit
  value is compared with these.
- **ε (isospin split).** PYTHIA in our decay file makes no D\*\* in generic B decays (the L = 1 settings
  are commented out, decay-file lines 291–295). So the c quark always pairs with the spectator quark of
  the B: a B̄⁰ gives a D⁺ or D\*⁺ ("same" isospin as the spectator), almost never a D⁰. In nature, part
  of these decays go through D\*\* and feed the "other" D. The MC therefore has too many charged D from
  B⁰: B⁰ → D⁻X is 45.7 % in the MC against 36.9 ± 3.3 % measured (BaBar 2007). ε moves rate from "same"
  to "other": w_same = 1 − ε, w_other = 1 + ε R, with R = N_same / N_other at generator level (5.8504 for
  B⁰, 7.1885 for B⁺), so the total stays at N₁. One ε for both flavors; prior 0.2 ± 0.2 (point 4.3).
- **N₂ and r_s.** N₂ scales the unmeasured b → cc̄s(d) decays: two open-charm hadrons or a charmonium
  among the B daughters, exclusive (unmeasured lines) or PYTHIA. r_s scales the D_s subset on top
  (weight N₂ × r_s). Two numbers are needed because two different measurements constrain them: the
  "wrong-sign" D rate (a B̄ giving a D̄⁰ or D⁻, whose c̄ comes from the W⁻ → c̄s vertex) fixes the
  whole class, N₂; the inclusive D_s X rate (BaBar 2007, Belle 2023) fixes the D_s part,
  N₂ × r_s. Both measurements share inputs, hence the correlation −0.6. Prior N₂ = 0.93 ± 0.13, r_s =
  1.00 ± 0.25 (point 3.2).
- **θ.** Inside N₂, the D(\*)D̄(\*)K\* family (B⁰ lines 664–677, B⁺ lines 4221–4234 and conjugates)
  has lines with a D± among the B daughters ("direct", lines 664, 666, 669–671, 4221, 4222, 4231–4233)
  and the rest. Weights w_direct = 1 + θ and w_rest = 1 − θ S_d / S_r, with S_d / S_r the BF × c sums
  (0.833 for B⁰, 0.310 for B⁺): rate-conserving, the family total stays with N₂. Prior −0.35 ± 0.35:
  centered on the measured D(\*)D̄(\*)K pattern, with the decay file at 1σ (point 4.4).
- **a (multiplicity slope).** PYTHIA decays (single charm, cc̄ and charmless) get exp(a n) / ⟨exp(a n)⟩,
  n = number of stored daughters (photons from PHOTOS removed, at most 7 slots), and ⟨…⟩ the generator
  average over the same (flavor, PYTHIA cell). The average keeps each cell's rate, so a only changes the
  shape: a > 0 favors many-body decays (softer D and lepton). Free, one a for all cells.
- **k_d1.** The D₁(2420) decay table: decay file D\*π 59.91 %, Dππ 40.09 % (lines 9622–9637); target
  D\*π 64.29 % (point 4.5). Weights w₂ = 0.6429 / 0.5991 + 0.046 k_d1 = 1.0731 + 0.046 k_d1 for D\*π and
  w₃ from rate conservation (0.8908 at k_d1 = 0) for Dππ. Applied once per event, from the truth of the
  D's mother and grandmother. Prior 0 ± 1.
- **r_SL.** Scale of B → D, D\*, D₁, D₂\* ℓν; their τν partners follow with the same factor. Prior 1.00
  ± 0.05 (measured exclusive SL rates, point 4.6); step B4 decides whether it stays a prior or goes free.
- **r_bg (r_broad+gap).** Scale of the broad D\*\* (D₀\*, D₁′) ℓν and τν and of the gap modes (the
  inclusive B → X_cℓν rate not covered by the exclusive lines: D(\*)ηℓν, D(\*)ππℓν, non-resonant
  D(\*)πℓν). Lognormal prior with median 1 and σ_ln = ln 1.86 (a factor 1.86 at 1σ), because this rate
  is poorly known and must stay positive (point 4.6).
- **Gap nuisances (k_dds, ν_nonres, k_etapipi).** They reshuffle the gap without changing its total (per
  flavor and lepton), all multiplied by r_bg:
  - k_dds: D vs D\*. D gap lines × (1 + 0.5 k_dds), D\* gap lines × (1 − 0.5 k_dds S_D / S_D\*).
  - ν_nonres: the measured D(\*)πℓν node minus its resonant lines (the "remainder") is given to the
    non-resonant lines (c = 0 at ν = 0, the remainder at ν = 1) and taken from the D(\*)η lines.
    Half-Gaussian in [0, 1], nominal 0 (generic-MC recommendation: "no room"; see
    `docs/SLME_NONRESONANT_DPILNU_NOTE.md`).
  - k_etapipi: moves 50 % of the D(\*)η rate per unit k to D(\*)ππ. Its upper fit range 1.599 keeps the
    η lines positive even at ν_nonres = 1 (M6.8).
- **s_gap.** Shape of the D(\*)η and D(\*)ππ gap decays. Each gets 1 + s_gap (w(p\*) − 1), with w the
  ratio of the recommended resonant shape to the release-08 phase space, in the lepton momentum (lepton
  side) or D momentum (D side). 0 = phase space as in the MC, 1 = recommended. Toy maps for now (M3), to
  be replaced by the recommended gap MC.
- **Fit norms.** Not part of the BBbar model, but fitted with it: fakeD free per channel; continuum and
  fakeTracks as normsys with priors from their own control regions (M6).

Truth needed is already read: daughter lists of the ancestor B of the D and of the lepton, `D_mcPDG`,
`D_genMotherPDG` / `D_genGMPDG`, `ell_genMotherPDG`.

## 5. Steps

Order (AGREED, design topic 6): pre-tuning at the baseline CC-comb (B6) → CC-comb cut optimization, MC only (B7) →
final tuning in the new CC-comb (B8). The step contents are PROPOSED unless marked otherwise.

| Step | What | Purpose | Inputs | Status | Details |
|---|---|---|---|---|---|
| B1 | Decay-table parser, PDG matching, model code | classify every B decay (exclusive measured / estimated / PYTHIA); BF_MC; c ± σ_c; class weights | decay file, PDG; no data | in progress: pieces 1–3 DONE; piece 4 AGREED (rates DONE, weights coded in M2, toys M4 DONE, M5 DONE and validated 2026-12-04); piece 5 AGREED; M1–M5 DONE, M6 IMPLEMENTED 2026-12-04; first run 2026-12-04 not usable (closure: numerical noise; data fit failed); fixes M6.6–M6.8 agreed, M6.6 (stable deviance), M6.7 (fit robustness) DONE 2026-12-04, M6.8 (outputs) DONE 2026-12-05; rerun by the analyst next (section 6) | `docs/B1_*.md` |
| B2 | Composition study | model-class fractions in CC-comb, the CC-comb band, WC-comb, WC-tight, SR comb; distances D(X, Y) | MC only; mode tables, class codes | IN PROGRESS (decisions 2026-12-01, [`docs/B2_COMPOSITION_REVIEW.md`](B2_COMPOSITION_REVIEW.md)); first share tables 2026-12-01 (section 3); code done; rerun on the re-exported 16 tables (with `dm_region`, `sig_bin`) DONE 2026-12-02, numbers moved by ≤ 0.05 points (B2.9) | [`docs/B2_COMPOSITION_REVIEW.md`](B2_COMPOSITION_REVIEW.md), `docs/B1_MODEL_CODE_REVIEW.md` |
| B3 | Fingerprints of H1–H3 | which generator weakness matches the observed data/MC patterns | MC + existing data/MC plots | method AGREED (design topic 4); looking only, no fit; first input (2026-12-04): the pre-tuning data/MC of the M6 run (window 0.83–0.86, falling with MissM2, rising with p_D_l; present before `lgb_comb`, run1 ≈ run2, user); diagnostics to be coded in a user-run script (user request 2026-12-04) | `docs/B_DESIGN_REVIEW.md`, section 9 |
| B4 | Fisher model design (Use A) | which parameters are measurable: free, prior or merged | MC only | method AGREED (design topic 5); first: predicted vs HESSE errors of the existing JSON | `docs/B_DESIGN_REVIEW.md`, sections 3–4 |
| B5 | Tuning code | priors, regularized parameters, Barlow–Beeston-lite, CC-comb + WC-comb joint fit, both fit models, CC-comb definition read from file | code | PROPOSED; code written in M6 (2026-12-04: `scripts/5_BBbkg_tuning.py`, Minuit, joint CC-comb + WC-comb, joint e + μ, Barlow–Beeston-lite, priors); settings decided here | `docs/B_DESIGN_REVIEW.md`, sections 3 and 7 |
| B6 | Pre-tuning at the baseline CC-comb | fit models simple → complex; cross-predictions CC-comb ↔ WC-comb, CC-comb ↔ its band; choose the model; u | MC + data | needs C1 first | `docs/B_DESIGN_REVIEW.md`, sections 5, 7, 8 |
| B7 | CC-comb cut optimization (Use B) | CC-comb cut that best predicts the SR comb + hadB yield | MC only (+ fakeD/continuum CR measurements) | CC-comb data not looked at | `docs/B_DESIGN_REVIEW.md`, section 3 |
| B8 | Final tuning in the optimized CC-comb | weights + covariance = the SR prior | MC + data | re-tests the model chosen in B6; if it fails in the new CC-comb: one more iteration from B6 | `docs/B_DESIGN_REVIEW.md`, section 7 |
| B9 | Blind check: WC-tight | does the frozen model extrapolate into the SR's BDT region? | MC + data | looked at once, after B8 | `docs/B_DESIGN_REVIEW.md`, sections 5 and 8 |
| B10 | Hand-over to the SR | replace the comb placeholder; normsys per eigenvector in pyhf; re-check the SR optimum | MC (+ CR data as in Part A) | closes the loop with Part A | `docs/PLAN_A_SR_BDT_CUT.md` |
| C1 | K_L sensitivity (K1) | does a plausible K_L mismodeling move R(D)? | MC only | before B6 | `docs/PLAN_C_KL_CHECK.md` |
| C2 | K_L data fit (K2) | K_L vs D\*/D\*\* feed-down; global vs B-specific | MC + data (off-res, q² < 3, D\* veto) | only if C1 says it matters | `docs/PLAN_C_KL_CHECK.md` |
| C3 | K_L output (K3) | global correction or systematic | – | feeds B6, B8 and the SR fit | `docs/PLAN_C_KL_CHECK.md` |

B1–B4 and C1 can run in parallel. Part A leftovers (sculpting check, PID weights regeneration) are
independent of this table. Validation (AGREED, design topic 7): cross-predictions with pass criteria
fixed beforehand (ladder V1–V5), u = Δ / D, the simplest physical model that passes.

## 6. Where step B1 stands

Order of the coding points (AGREED 2026-11-28): M1 → M2 → M3 (decision, probably deferred) → B2 on the
mode tables → M4 → M5 → M6.

| Item | What | Status | Review file |
|---|---|---|---|
| piece 1 | decay-file parser, final-state table, generator classification (`decay_table.py`) | DONE (2026-11-12) | `docs/B1_PIECE1_REVIEW.md` |
| piece 2 | PDG comparison per PDG final state; definition of "measured" (`pdg_match.py`) | DONE (2026-11-17) | `docs/B1_PIECE2_REVIEW.md`, `docs/B1_PIECE2_RECORD.md`, `docs/B1_PIECE2_CASES.md` |
| piece 3 | exclusive modes without a measurement: N₁/N₂, priors, LHCb-based c, c = 1 ± 1 | DONE (2026-11-20) | `docs/B1_PIECE3_REVIEW.md` |
| piece 4 | priors and how corrections enter (4.1–4.8) | AGREED (2026-11-27); rate corrections DONE (166 exceptions); weights and toys to be coded in M1–M6 (M1, M2 DONE) | `docs/B1_PIECE4_REVIEW.md` |
| piece 5 | code layout: separate modules, merged into `utilities.py` at the end | AGREED | `docs/B1_MODEL_CODE_REVIEW.md` |
| M1 | line lookup and model class per B decay | DONE (2026-11-30) | `docs/B1_MODEL_CODE_REVIEW.md` |
| M2 | parameterized weights (`ModelWeights`, `bbbar_model_norms.json`) | DONE (2026-11-30) | same |
| M3 | gap-shape proxy (4.7 d) | DONE (2026-12-01) | same |
| M4 | source model of the c and toy generator (4.2) | AGREED, DONE (2026-12-02): transfer σ from the c CC-comb → SR 0.384 %, → WC-comb 0.752 %, → WC-tight 1.057 % | same |
| M5 | propagation through the linearized tuning; eigen-NPs | DONE (2026-12-04, validated on the ntuples; rerun on the joint e + μ setup 2026-12-04: SR window parameter block 0.85 / 1.05 %, c block 1.07 / 1.57 %, e / μ) | same |
| M6 | the tuning rewritten on the model (`scripts/5_BBbkg_tuning.py`, loader `scripts/tools/bbbar_io.py`); old script in `Old_scripts/`; fakeD factors dropped (fakeD free per region and channel); old reweighting deprecated | IMPLEMENTED (2026-12-04); first run (2026-12-04) not usable: the Asimov closure fails on rounding noise of the deviance, the data fit fails (θ < −1 gives negative weights) after a large pull by a data/MC difference present before the tuning (window data/MC 0.83–0.86, a shape in MissM2 and p_D_l); plan M6.6 stable deviance, M6.7 fit robustness (DONE 2026-12-04), M6.8 outputs (DONE 2026-12-05), rerun by the analyst (AGREED 2026-12-04); the data/MC difference goes to B3 | same |

## 7. Open issues and items carried forward

| Issue | Status | Where |
|---|---|---|
| Which BDT sideband definition is current: `lgb_comb` + `common_cut`, or `combinatorial_prob>0.6, sig_prob<0.1, fakeD_prob<0.1, continuum_prob<0.4` (ANALYSIS_CONTEXT, August slides) | DECIDED (2026-12-01): `lgb_comb` → BCS, no `common_cut` | `docs/B_DESIGN_REVIEW.md`, section 4 |
| Do the `MC_*_comb` trees contain BCS? (the `MC_*_loose` trees were regenerated without BCS, user 2026-12-01) | answered (user, 2026-12-01; recorded in the B2 review, B2.3): all trees are without BCS, the comb trees included; the CC-comb export cells apply cut → BCS; the same BCS step is in the new tuning (`bbbar_io.load_region`, M6, 2026-12-04) | [`docs/B2_COMPOSITION_REVIEW.md`](B2_COMPOSITION_REVIEW.md#b23-tuning-region-and-the-selection-chain) |
| fakeD scale factors 0.87 (run1) / 1.0 (run2) obsolete (user, 2026-11-30); re-measure fakeD with the tuned SR cut (D_M sidebands), run1 and run2 alike; remove from `5_BBbkg_weights_optuna_minuit.py` | DONE in M6 (2026-12-04): the new tuning has no such factors, fakeD is a free normalization per region and channel fitted with the D_M sidebands | `docs/B_DESIGN_REVIEW.md`, section 3; `docs/B1_MODEL_CODE_REVIEW.md`, M6 |
| Single and double charm share one slope a? Regularization vs smooth functions (design topic 2, revisit if needed) | OPEN (B4 decides a) | `docs/B_DESIGN_REVIEW.md`, section 6 |
| To B4 (Fisher): r_SL, r_broad+gap, ε prior or free; comb FF size check (4.8); r_SL prior vs drawn σ_c overlap | carried forward | `docs/B1_PIECE4_REVIEW.md`, `docs/B1_MODEL_CODE_REVIEW.md` |
| To design topic 7 (validation): closure checks S042.609, ΛcΛ̄cK, D_sD_sK lines (4.4); D(\*)πℓν node tension (4.7) | carried forward | `docs/B1_PIECE4_REVIEW.md` |
| To B10: comb part of B⁰ → D⁻τν vs fitted R(D⁺) (D τν correction `bkg_model_only`); NPs shared with the SR templates; SR to-do list of 4.8 (HAMMER, MCAmbulance, workspace modifiers); global weights into the SR; `applies_to` of the placeholder must cover hadB | carried forward | `docs/B1_PIECE4_REVIEW.md`, `docs/PLAN_A_SR_BDT_CUT.md` |
| Weights on every component in the tuning regions; reweighting the inclusive second B (ROE, BDT efficiency only) | possible future change / improvement | `docs/B1_MODEL_CODE_REVIEW.md`, M1 |
| SLME questions: which D₀\*ℓν rate (0.08 or 0.126 %); carrier of the non-resonant Dπ leftover | OPEN, for the user to raise | `docs/SLME_NONRESONANT_DPILNU_NOTE.md`; `docs/B1_MODEL_CODE_REVIEW.md`, M2 |
| PYTHIA modes 43 vs 63/65 in conjugate blocks: no effect seen, no action | recorded | `docs/DECAY_FILE_ISSUES_FOR_BELLE2.md` (6e) |
| Totals above PDG by decision, broken charmless totals, phase-space shapes (c corrects rates only) | recorded | `docs/B1_PIECE2_REVIEW.md` |
| Inclusive D-decay composition for Part C / H3 | carried forward | `docs/PLAN_C_KL_CHECK.md` |
| New ntuple variables (signed ancestor-B PDG, daughter count, 10 slots, true four-vectors of both B, MCAmbulance inputs, `mcDaughter(0, M)`) | with the next reprocessing | `docs/NEXT_REPROCESSING.md` |

## 8. Files

| File | Role | Status |
|---|---|---|
| `scripts/tools/decay_table.py` | piece 1: decay-file parser, generator classification | DONE |
| `scripts/tools/pdg_match.py`, `scripts/tools/pdg_review_cases.py` | piece 2–4: PDG comparison, per-line c; review cases | DONE |
| `scripts/tools/bbbar_model.py` | M1, M2, M3 (gap-shape factor), B2 composition: classes, weights, share tables, composition, distance D, leverage | DONE (M1–M3; B2 code 2026-12-01) |
| `scripts/tools/bbbar_toys.py`, `scripts/tools/bbbar_fit.py`, `scripts/5b_BBbkg_c_propagation.py` | M4 (DONE 2026-12-02), M5 (DONE 2026-12-04: run on the ntuples and validated) | done |
| `scripts/mc_truth/model_norms.py`, `truth_analysis.py` | generator constants; truth analysis | DONE |
| `scripts/tools/utilities.py` (`decay_mode_table`, `export_bbbar_decay_mode_tables`, BBbar weights) | shared library; will hold the final model | DONE (current version) |
| `scripts/5_BBbkg_weights_optuna_minuit.py` | current BBbar weight tuning; to extend (B5) | DONE (current version) |
| `scripts/tests/test_decay_table.py` (15), `test_pdg_match.py` (38), `test_bbbar_model.py` (16) | tests | pass |
| `Samples/dec/DECAY_BELLE2_rel08.DEC`, `evt_rel08.pdl` | decay file and particle list of MC16rd (release 08) | STATED |
| `Samples/dec/pdg_bf_B_2026.json`, `pdg_exceptions.json` | cached PDG values; 166 hand corrections | DONE |
| `Samples/dec/bbbar_model_norms.json` | R, n_body counts, class rates | DONE |
| `Samples/mc_truth/truth_{mixed,charged}.root` | generator truth of B decays | DONE |
| `csv_output/b_mode_pdg_table.csv` (+ `_nodes`, `_review`, `b_mode_isospin_check.csv`) | one row per (B flavor, final state) | DONE |
| `csv_output/bbbar_modes_*.csv` (16) | sample tables (section 2) | DONE (re-exported 2026-12-02 with WC-tight, `dm_region`, `sig_bin`) |
| `csv_output/truth_b_decays_summary.csv` | truth summary | DONE |
| `Samples/dec/c_common_sources.json`, `csv_output/b_mode_c_sources.csv`, `csv_output/b_mode_c_source_list.csv` | source model of the c (M4) | DONE (2026-12-02) |
| `csv_output/bbbar_composition_{shares,distances,leverage}.csv` | class fractions, D(X, Y) and transfer leverage (B2, `bbbar_model.write_composition_tables`) | DONE; rerun on the 16 tables 2026-12-02 ([`docs/B2_COMPOSITION_REVIEW.md`](B2_COMPOSITION_REVIEW.md)) |
| notebook 8 (MC only: composition, CC-comb cut), tuning script, validation section or notebook 9 | Part B workflow | PROPOSED |

Docs: this plan; `docs/B_DESIGN_REVIEW.md` (design); `docs/B2_COMPOSITION_REVIEW.md` (step B2); `docs/B1_PIECE1_REVIEW.md` … `docs/B1_MODEL_CODE_REVIEW.md`
(step B1); `docs/PLAN_A_SR_BDT_CUT.md`, `docs/PLAN_C_KL_CHECK.md`; `docs/NEXT_REPROCESSING.md`,
`docs/DECAY_FILE_ISSUES_FOR_BELLE2.md`, `docs/REFERENCES.md`, `docs/NEXT_SESSION.md`. Index: `docs/README.md`.

## 9. Why these choices (brief)

- *Target = uncertainty of the SR comb prediction:* CC-comb exists to predict the SR, so judge it by that,
  not by purity alone.
- *MC-only target:* choosing the cut without looking at CC-comb data keeps the later data fit unbiased.
- *Priors on contaminations:* with zero width, a mismodeled contamination is absorbed into the BBbar weights.
- *Wrong-charge sample:* a different mix of the same physics adds equations; a model that works in one mix
  only is fitting the sample, not the physics.
- *Parameters attached to decay steps:* the generator multiplies the step probabilities, so such
  corrections multiply exactly and transfer between samples.
- *Regularization:* classes with similar shapes are degenerate; unregularized weights trade against each
  other (the old fit: measured 2.10, two classes at 0.001) and do not transfer.
- *Priors from the decay table and PDG:* measured modes are known; letting them float turns them into
  shape knobs.
- *Fingerprints before fits:* comparing predicted patterns with existing data/MC plots identifies the
  missing physics without tuning on data.
