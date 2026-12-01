# Part B: combinatorial control region and BBbar background model (plan)

*Naming (2026-12-01): Part B steps renumbered (old B0–B9 = new B1–B10; step B1 is the former B0, the decay-table step); the Part B design pieces are now "design topics"; the old plan was split into PLAN_A/B/C.*

Main goal: predict the comb + hadB background in the signal region (SR) from a control region (CR),
with a physics-based correction of the generator and an uncertainty that the SR fit can use.

Last updated: 2026-12-01 (split from the old plan, whose last update was 2026-11-27; status taken from
`docs/B1_MODEL_CODE_REVIEW.md`: M1 and M2 DONE 2026-11-30; share tables of 2026-12-01 added).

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
| comb CR | combinatorial control region: a BDT cut that selects comb + hadB; today `lgb_comb` |
| RS / WC | right-sign sample (D and ℓ of opposite charge, as for signal) / wrong-charge (same-sign) sample |
| BCS | best-candidate selection (one candidate per event) |
| exclusive / PYTHIA | a B decay generated from an explicit line of the decay file / by PYTHIA (inclusive, "the rest") |
| c | correction of one exclusive decay line: c = BF_PDG / BF_MC (1 if no measurement), with uncertainty σ_c |
| N₁, N₂ | scale factors of the unmeasured hadronic B decays with one charm quark (b → c + light quarks) and with a cc̄ pair (b → cc̄s(d)) |
| NP | nuisance parameter of a fit |
| u | transfer coefficient: non-closure per unit of composition distance D(X, Y) between two samples |

## 1. Goal and why

- **STATED.** Comb + hadB are badly modeled by the generator, mainly through poorly simulated hadronic B
  decays (wrong or missing branching fractions, PYTHIA "rest"). A normsys prior alone is not enough.
- **AGREED.** Replace `lgb_comb` with an optimized BDT cut that selects comb + hadB (the **target**) and
  suppresses everything else (the **contamination**: Dτν, D\*τν, D\*\*τν, Dℓν, D\*ℓν, D\*\*ℓν + gap,
  fakeD, continuum, fakeL, fakeTracks).
- **AGREED.** The comb + hadB events in the CR must come from similar physics sources as in the SR:
  similar decay composition and a similar 2D distribution of the fit variables.
- **Use.** If the CR is pure enough it becomes a simultaneous fit channel; otherwise the data/MC
  correction measured there is applied in the SR, and its uncertainty becomes the prior. PROPOSED: both
  uses are equivalent for the expected uncertainty if the prior keeps the correlations: in pyhf one
  normsys per eigenvector of the parameter covariance, on all affected templates.
- **Target of the CR cut (AGREED in principle):** the expected uncertainty of the predicted SR comb + hadB
  yield, σ_B/B = √(gᵀ C g) / B_SR (C from the Fisher matrix of the CR fit on MC, g = derivatives of the SR
  yield), plus a transfer term σ_transfer = u × D(CR, SR). Only MC enters the target; the comb CR data are
  not looked at while choosing the cut. The result replaces the comb placeholder of Part A.

Design status: topics 1 and 3–7 AGREED; topic 2 (why the current parameters misbehave, regularization)
discussed, revisit if needed.

Details: `docs/B_DESIGN_REVIEW.md`, sections 1–3 (goal and use, definitions, target of the CR cut
optimization with the contamination priors and MC statistics) and 4 (inputs and baseline, existing tuning
result); design topics: its table "Design topics and other items".

## 2. Samples and regions

| Region | Definition | Role |
|---|---|---|
| comb CR (RS, "pure corner") | `lgb_comb` → BCS (DECIDED by the user, 2026-12-01: `common_cut` is dropped; the tuning region is defined by `lgb_comb`, later by the tuned BDT cut of step B7, then BCS) | tuning sample |
| RS band next to the SR | the comb CR cut plus an optional lower bound on `sig_prob`: a band just below the SR's `sig_prob>0.52` (PROPOSED cut direction) | more SR-like, more contaminated; cross-prediction with the corner |
| WC with the comb cut | trees `B0_wc_e`, `B0_wc_mu`; same cut as the comb CR (PROPOSED), own BCS | AGREED: used in the tuning (different mix of the same physics) |
| WC with the SR cut | `lgb_tight` on the WC trees | AGREED: blind check once the model is frozen (step B9) |
| SR | `lgb_tight` → BCS → D_M window | where the prediction is needed |

Disjointness (AGREED): CR = CR cut and not SR cut, at candidate level; event-level overlap is accepted but
measured. The SR has no `combinatorial_prob` cut, so the comb CR is in effect a `sig_prob` sideband.

**Key cuts (STATED)**

| Name | Definition |
|---|---|
| `lgb_tight` (SR) | `sig_prob>0.52 and fakeD_prob<0.13 and continuum_prob<0.11` |
| `lgb_loose` | `sig_prob>0.2 and fakeD_prob<0.15 and continuum_prob<0.5 and combinatorial_prob<0.6` |
| `lgb_comb` | `fakeD_prob<0.15 and continuum_prob<0.5 and combinatorial_prob>0.5` |
| `common_cut` (former tuning cut; dropped 2026-12-01, still in `5_BBbkg_weights_optuna_minuit.py`, to remove in M6) | `1.855 < D_M < 1.885 and fakeD_prob < 0.1 and sig_prob < 0.1` |
| D_M signal window | `1.855 < D_M < 1.885` |
| D_M sidebands | `D_M < 1.85 or 1.9 < D_M` |

| Sample | Trees |
|---|---|
| right-sign, candidate level | `B0_e`, `B0_mu` |
| wrong-charge | `B0_wc_e`, `B0_wc_mu` |
| current comb CR (tuning input) | `MC_{e,mu}_comb`, `Data_{e,mu}_comb` in `Samples/4S_{run}_deimos_BDT_{e,mu}_3.root` |

**Sample tables (DONE, 2026-11-13).** `csv_output/bbbar_modes_*.csv`: 12 files, {run1, run2} × {e, μ} ×
{comb CR, WC with the comb cut, SR}; per decay mode and side, PID-weighted yield in `sum_w`. All 72
tables pass `validation_report`. They are the test data of the model code and the input of step B2.
Still missing for B2: the RS band next to the SR; WC with the SR cut comes only at B9.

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
PYTHIA single charm (N₁; raw about 37 % in the comb CR and 51 % in WC), except in the SR, where the
measured exclusive lines (33 %) come before PYTHIA single charm (26 %). The B of the lepton is 61–67 %
hadronic in the comb CR and SR but 75 % semileptonic in WC. That different mix is why WC adds information.

**Table 1: both B decays of every event (comb: two, hadB: one)**

| Class | comb CR | SR | WC |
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

| Class | comb CR | SR | WC |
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

| Class | comb CR | SR | WC |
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
few parameters. Tuning finds the parameters in the CR; prediction applies the same rule to the SR MC.
Factors multiply; each parameter is attached to one step of the decay chain (then multiplying is exact).
Global effects are corrected globally: K_L is in Part C (`docs/PLAN_C_KL_CHECK.md`), form factors later.

**How the corrections enter (AGREED, B1 piece 4, point 4.1).**
- Every c is a **nominal event weight** in all samples (CR, WC, SR). The weight of one B decay is c × the
  parameters of its class; a comb event multiplies its two B decays, hadB has one; the D₁ factor
  multiplies the event once.
- The σ_c are **not free parameters**: toys of all c, drawn from the source model of 4.2 (each c a sum of
  named sources), go through the linearized tuning into the SR prediction and enter the SR prior as a few
  **eigen-NPs** (shared with the SR templates at B10). No unitarity rescaling.
- Weights act on comb and hadB only (scope is a code parameter; applying them to every component in the
  tuning regions is a possible change, provided the same weights enter the SR templates at B10).
- The contamination components get nuisances θ_k with priors (fakeD and continuum measured in their own
  CRs; fixed widths for the others); see `docs/B_DESIGN_REVIEW.md`.

**Parameters**

| Parameter | Acts on | Value / prior | Status |
|---|---|---|---|
| c (per line) | measured exclusive lines (exact, product, node, isospin, external); unmeasured lines c = 1 ± 1, limit lines limit/2 ± limit/2 | from PDG and externals; 166 hand corrections | DONE (rates); toys M4 OPEN |
| N₁ | unmeasured b → c + light quarks (exclusive and PYTHIA, single charm) | free, start 1, one for B⁰ and B⁺; compare with unitarity values 1.134 / 1.170 | AGREED; coded (M2) |
| ε | isospin of PYTHIA single charm: w_same = 1 − ε, w_other = 1 + ε·R; R = 5.8504 (B⁰), 7.1885 (B⁺) | prior 0.2 ± 0.2 | AGREED; coded (M2) |
| N₂, r_s | unmeasured b → cc̄s(d) (two open charm or charmonium); D_s class × N₂·r_s | N₂ = 0.93 ± 0.13, r_s = 1.00 ± 0.25, correlation −0.6 | AGREED; coded (M2) |
| θ | direct-D± share of the D(\*)D̄(\*)K\* family, rate-conserving; ratio direct/rest 0.833 (B⁰), 0.310 (B⁺) | prior −0.35 ± 0.35 | AGREED; coded (M2) |
| a | all PYTHIA decays (charmless included): exp(a·n)/⟨exp(a·n)⟩ per (\|B\|, PYTHIA cell), n = stored daughters without PHOTOS photons (7 slots); rate kept per cell | free; one a to start | AGREED; coded (M2) |
| w_D₁ | D₁(2420) decays on the candidate chain (`D_genMotherPDG`, `D_genGMPDG`): D\*π × 1.07311, Dππ × 0.89075 | one nuisance, ±0.046 / ±0.069 (rate kept) | AGREED; coded (M2) |
| r_SL | D, D\*, narrow D\*\* (D₁, D₂\*) ℓν; τ lines follow their partner × R | Gaussian 1.00 ± 0.05 (B4 Fisher: prior or free) | AGREED; coded (M2) |
| r_broad+gap | broad D\*\* (D₀\*, D₁′) ℓν and the gap modes | lognormal, median 1, σ_ln = ln 1.86 = 0.621 | AGREED; coded (M2) |
| gap nuisances | per (flavor, lepton), rate-conserving: D/D\* (± 50 %); non-resonant D(\*)πℓν = ν × the node remainder, ν ∈ [0, 1] (half-Gaussian, nominal 0); η/ππ (± 50 %) | nuisances | AGREED; coded (M2) |
| gap shape s_gap | D(\*)η, D(\*)ππ gap B decays reweighted by generator-level maps (recommended resonant ÷ release-08 phase space) in the reconstructed p\*_ℓ / p\*_D (4.7 d, M3) | nominal 0, Gaussian 0 ± 1 (1 = recommended shape) | DONE (M3, 2026-12-01; toy maps, to be replaced by the recommended gap MC) |
| charmless | measured lines c, unmeasured c = 1 ± 1, PYTHIA weight 1 under a (≤ 0.17 % of the yield) | fixed | AGREED |
| FF and lineshape | not a BBbar parameter: one global HAMMER + MCAmbulance weight set for every semileptonic B decay of the event, at B10 once both B truths are stored; meanwhile inside r_SL, r_broad+gap and the tuning | – | AGREED (4.8) |
| p\*_D slope | PYTHIA decays | free | later, if needed |

Truth needed is already read: daughter lists of the ancestor B of the D and of the lepton, `D_mcPDG`,
`D_genMotherPDG` / `D_genGMPDG`, `ell_genMotherPDG`. Details: `docs/B_DESIGN_REVIEW.md`, section 6 (the
reweighting model), `docs/B1_PIECE3_REVIEW.md` (N₁, N₂, r_s), `docs/B1_PIECE4_REVIEW.md` (4.1–4.8),
`docs/B1_MODEL_CODE_REVIEW.md` (M1, M2: classes and coded weights).

## 5. Steps

Order (AGREED, design topic 6): pre-tuning at the baseline CR (B6) → CR cut optimization, MC only (B7) →
final tuning in the new CR (B8). The step contents are PROPOSED unless marked otherwise.

| Step | What | Purpose | Inputs | Status | Details |
|---|---|---|---|---|---|
| B1 | Decay-table parser, PDG matching, model code | classify every B decay (exclusive measured / estimated / PYTHIA); BF_MC; c ± σ_c; class weights | decay file, PDG; no data | in progress: pieces 1–3 DONE; piece 4 AGREED (rates DONE, weights coded in M2, toys M4–M5); piece 5 AGREED; M1, M2 DONE (section 6) | `docs/B1_*.md` |
| B2 | Composition study | model-class fractions in RS corner, RS band, WC (comb cut), WC (SR cut), SR comb; distances D(X, Y) | MC only; mode tables, class codes | PROPOSED; first share tables 2026-12-01 (section 3); next (M3 DONE 2026-12-01) | `docs/B1_MODEL_CODE_REVIEW.md` |
| B3 | Fingerprints of H1–H3 | which generator weakness matches the observed data/MC patterns | MC + existing data/MC plots | method AGREED (design topic 4); looking only, no fit | `docs/B_DESIGN_REVIEW.md`, section 9 |
| B4 | Fisher model design (Use A) | which parameters are measurable: free, prior or merged | MC only | method AGREED (design topic 5); first: predicted vs HESSE errors of the existing JSON | `docs/B_DESIGN_REVIEW.md`, sections 3–4 |
| B5 | Tuning code | priors, regularized parameters, Barlow–Beeston-lite, RS + WC joint fit, both fit models, CR definition read from file | code | PROPOSED; no results yet; adapter in M6 | `docs/B_DESIGN_REVIEW.md`, sections 3 and 7 |
| B6 | Pre-tuning at the baseline CR | fit models simple → complex; cross-predictions RS ↔ WC, corner ↔ band; choose the model; u | MC + data | needs C1 first | `docs/B_DESIGN_REVIEW.md`, sections 5, 7, 8 |
| B7 | CR cut optimization (Use B) | CR that best predicts the SR comb + hadB yield | MC only (+ fakeD/continuum CR measurements) | comb CR data not looked at | `docs/B_DESIGN_REVIEW.md`, section 3 |
| B8 | Final tuning in the optimized CR | weights + covariance = the SR prior | MC + data | re-tests the model chosen in B6; if it fails in the new CR: one more iteration from B6 | `docs/B_DESIGN_REVIEW.md`, section 7 |
| B9 | Blind check: WC with the SR cut | does the frozen model extrapolate into the SR's BDT region? | MC + data | looked at once, after B8 | `docs/B_DESIGN_REVIEW.md`, sections 5 and 8 |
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
| M4 | source model of the c and toy generator (4.2) | OPEN | same |
| M5 | propagation through the linearized tuning; eigen-NPs | OPEN | same |
| M6 | loader hook (class codes at load time); adapter for `5_BBbkg_weights_optuna_minuit.py`; drop the fakeD factors | OPEN | same |

## 7. Open issues and items carried forward

| Issue | Status | Where |
|---|---|---|
| Which BDT sideband definition is current: `lgb_comb` + `common_cut`, or `combinatorial_prob>0.6, sig_prob<0.1, fakeD_prob<0.1, continuum_prob<0.4` (ANALYSIS_CONTEXT, August slides) | DECIDED (2026-12-01): `lgb_comb` → BCS, no `common_cut` | `docs/B_DESIGN_REVIEW.md`, section 4 |
| fakeD scale factors 0.87 (run1) / 1.0 (run2) obsolete (user, 2026-11-30); re-measure fakeD with the tuned SR cut (D_M sidebands), run1 and run2 alike; remove from `5_BBbkg_weights_optuna_minuit.py` | AGREED; to do in M6 | `docs/B_DESIGN_REVIEW.md`, section 3; `docs/B1_MODEL_CODE_REVIEW.md`, M6 |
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
| `scripts/tools/bbbar_model.py` | M1, M2, M3 (gap-shape factor), B2 composition: classes, weights, share tables | DONE (M1–M3) |
| `scripts/tools/bbbar_toys.py` | M4, M5 | to create |
| `scripts/mc_truth/model_norms.py`, `truth_analysis.py` | generator constants; truth analysis | DONE |
| `scripts/tools/utilities.py` (`decay_mode_table`, `export_bbbar_decay_mode_tables`, BBbar weights) | shared library; will hold the final model | DONE (current version) |
| `scripts/5_BBbkg_weights_optuna_minuit.py` | current BBbar weight tuning; to extend (B5) | DONE (current version) |
| `scripts/tests/test_decay_table.py` (15), `test_pdg_match.py` (38), `test_bbbar_model.py` (14) | tests | pass |
| `Samples/dec/DECAY_BELLE2_rel08.DEC`, `evt_rel08.pdl` | decay file and particle list of MC16rd (release 08) | STATED |
| `Samples/dec/pdg_bf_B_2026.json`, `pdg_exceptions.json` | cached PDG values; 166 hand corrections | DONE |
| `Samples/dec/bbbar_model_norms.json` | R, n_body counts, class rates | DONE |
| `Samples/mc_truth/truth_{mixed,charged}.root` | generator truth of B decays | DONE |
| `csv_output/b_mode_pdg_table.csv` (+ `_nodes`, `_review`, `b_mode_isospin_check.csv`) | one row per (B flavor, final state) | DONE |
| `csv_output/bbbar_modes_*.csv` (12) | sample tables (section 2) | DONE |
| `csv_output/truth_b_decays_summary.csv` | truth summary | DONE |
| `Samples/dec/c_common_sources.json`, `csv_output/b_mode_c_sources.csv` | source model of the c (M4) | to create |
| `csv_output/bbbar_composition_*.csv` | class fractions and D(X, Y) (B2) | to create |
| notebook 8 (MC only: composition, CR cut), tuning script, validation section or notebook 9 | Part B workflow | PROPOSED |

Docs: this plan; `docs/B_DESIGN_REVIEW.md` (design); `docs/B1_PIECE1_REVIEW.md` … `docs/B1_MODEL_CODE_REVIEW.md`
(step B1); `docs/PLAN_A_SR_BDT_CUT.md`, `docs/PLAN_C_KL_CHECK.md`; `docs/NEXT_REPROCESSING.md`,
`docs/DECAY_FILE_ISSUES_FOR_BELLE2.md`, `docs/REFERENCES.md`, `docs/NEXT_SESSION.md`. Index: `docs/README.md`.

## 9. Why these choices (brief)

- *Target = uncertainty of the SR comb prediction:* the CR exists to predict the SR, so judge it by that,
  not by purity alone.
- *MC-only target:* choosing the cut without looking at CR data keeps the later data fit unbiased.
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
