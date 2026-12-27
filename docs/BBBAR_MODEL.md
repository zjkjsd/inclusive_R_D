# The BBbar background model (comb + hadB)

Last updated: 2026-12-22 (sections 2.2 and 2.3: the new control-region cut, b7-cut); 2026-12-22 (section 3.3: D over all classes for u × D, user; b7-transfer); 2026-12-21 (sections 6.16, 6.17, 10: rerun result, upper-vertex D⁺ ruled out; V4 gap carried as
u × D, user; b6-dplus-run);
2026-12-21 (study factor k_dpup behind `--dplus-up`: section 6.17, section 10, b6-dplus-diag);
2026-12-21 (k_pv implemented behind `--pv-up`: parameter table, section 6.16, section 10; b6-dplus-code); 2026-12-21 (section 10: pair-truth result, upper-vertex D⁺ share the leading candidate, b6-pairs-run); 2026-12-20 (section 10: charge-correlated physics without a parameter, b6-pairs); 2026-12-05 (created from the old plan and review files listed in `docs/README.md`, "Reorganized 2026-12-05"); 2026-12-05: expected σ from the joint e + μ fit; mismatch fixes; general terms moved to `docs/README.md`

**How to read this file.** It says *what the model is*: its scope, the regions and components it acts on,
the composition of the background, the model classes, the per-line corrections c, every parameter with its
evidence, the truth inputs, the code and the closure checks. Big-picture tables first, then numbered sections
by topic, details last in each section. General terms (regions, comb, hadB, exclusive / PYTHIA, c, N₁, N₂, BCS, ...)
are defined once in `docs/README.md`, "Terms used everywhere"; the model-specific terms in section 2.1. Status labels (DONE, AGREED, STATED, PROPOSED, OPEN) as in
`docs/README.md`. Point ids (3.2, 4.3, M2-a, B2.6, ...) label the dated record of each decision in
`DECISIONS_LOG.md`. Elsewhere: steps and status of Part B → `PART_B_PLAN.md`; how c is derived →
`DECAY_TABLE_AND_PDG.md`; how the fit uses the model, σ_c propagation, eigen-NPs → `BBBAR_FIT.md`; MC
categories and physics → `ANALYSIS_CONTEXT.md`. Decay-file line numbers refer to
`Samples/dec/DECAY_BELLE2_rel08.DEC`; rates are in % of the decays of one B flavor; semileptonic rates per
light lepton.

## Summary

- **Problem.** The comb + hadB background (a true D and a true lepton that do not come from one semileptonic B
  decay) is badly modeled by the generator, mainly through hadronic B decays with wrong or missing branching
  fractions and the PYTHIA "rest". A single normalization uncertainty cannot describe that.
- **What the model does.** It turns the MC truth of an event (the decay lists of the B mesons that made the D
  and the lepton) into a weight. Each B decay is put into one *model class*; its weight is the fixed PDG
  correction c of its decay-file line times a few parameters of its class. A comb event multiplies the weights
  of its two B decays; hadB has one B decay.
- **Two kinds of correction.** (1) *Known rates*: c = BF_PDG / BF_MC per exclusive decay-file line, applied as
  fixed nominal weights everywhere; their uncertainties enter the SR fit through toys, not as fit parameters.
  (2) *Unknown rates and shapes*: 13 parameters (N₁, ε, N₂, r_s, θ, a, k_d1, r_SL, r_bg, k_dds, ν_nonres,
  k_etapipi, s_gap), each attached to one step of the decay chain, each with a prior from outside measurements
  or free.
- **Where it acts.** Tuned in the control regions CC-comb and WC-comb (every BB̄ event weighted there), checked
  in WC-tight, applied in the SR to comb + hadB.
- **What it is made of.** The B that makes the D is over 90 % hadronic in every region; its largest class is
  PYTHIA single charm (N₁). The B that makes the lepton is 61-67 % hadronic in CC-comb and the SR but 75 %
  semileptonic in WC-comb: that is why WC-comb adds information.
- **Status.** Classes, weights and gap-shape factor coded and tested (M1-M3 DONE, 2026-11-30 / 2026-12-01);
  composition study done (B2); σ_c source model and propagation done (M4, M5; see `BBBAR_FIT.md`).

## Big picture

### Parameters at a glance

"Prior" is a penalty in the fit, not a hard range (section 6.1). Fit range: where the minimizer may go so
that no weight turns negative (point M6.7). Expected σ: Asimov fit (a fit to the MC expectation itself, no
fluctuations) on the joint e + μ setup (point M6.3; `BBbkg_weights/bbbar_tuning_kinematic-2d_CC+WC_run1+run2.json`,
`expected_sigma`, 2026-12-04; section 6.1).

| Parameter (code) | One-line meaning | Acts on (`m_class`) | Prior | Fit range | Exp. σ (e + μ) | Evidence of the prior | Status | Section |
|---|---|---|---|---|---|---|---|---|
| c (per line) | fixed correction of one decay-file line, BF_PDG / BF_MC | measured exclusive lines, SL lines, charmless | fixed; σ_c via toys → SR eigen-NPs | – | – | PDG (piece 2), HFLAV / Belle II recipe (4.6, 4.7), LHCb (3.4) | DONE | 5 |
| N₁ (`N1`) | scale of unmeasured single-charm hadronic B decays | `n1_excl`, `n1_py_*` | free (start 1) | > 0 | 0.031 | none (unitarity 1.134 / 1.170 for comparison) | DONE (M2) | 6.3 |
| ε (`eps`) | isospin split of PYTHIA single charm | `n1_py_same`, `n1_py_other` | 0.2 ± 0.2 | −0.138 … 0.999 | 0.040 | BaBar 2007 lower-vertex D X rates | DONE (M2) | 6.4 |
| N₂ (`N2`) | scale of unmeasured b → cc̄s(d) decays | `n2_*` | 0.93 ± 0.13, ρ(N₂, r_s) = −0.6 | > 0 | 0.068 | wrong-sign D X rate | DONE (M2) | 6.5 |
| r_s (`r_s`) | extra scale of the D_s subset of N₂ | `n2_ds_excl`, `n2_ds_py` | 1.00 ± 0.25 | > 0 | 0.19 | D_s X rate | DONE (M2); fixed at 1 (trim) | 6.5 |
| θ (`theta`) | direct-D± share in the D(\*)D̄(\*)K\* family | `n2_theta_direct`, `n2_theta_rest` | −0.35 ± 0.35 | −0.999 … 1.199 | 0.18 | measured D(\*)D̄(\*)K pattern | DONE (M2); fixed at −0.35 (trim) | 6.6 |
| a (`a`) | multiplicity slope of PYTHIA decays | all `*_py` cells | free (start 0) | none | 0.033 | none | DONE (M2) | 6.7 |
| k_d1 (`k_d1`) | D₁(2420) → D\*π vs Dππ split | events whose D comes from a D₁ | 0 ± 1 | −23.3 … 12.96 | 0.99 (no power) | PDG and Belle / LHCb D₁ ratios | DONE (M2); fixed at 0 (trim) | 6.8 |
| r_SL (`r_SL`) | scale of B → D, D\*, D₁, D₂\* ℓν (and τν) | `sl_rsl`, `sl_tau_rsl` | 1.00 ± 0.05 | > 0 | 0.0096 | HFLAV 2023 exclusive SL | DONE (M2) | 6.9 |
| r_bg (`r_bg`, "r_broad+gap") | scale of broad D\*\* and gap SL decays | `sl_broad`, `sl_tau_broad`, `sl_gap_*` | lognormal, median 1, σ_ln = ln 1.86 | > 0 | 0.045 | inclusive − exclusive SL (gap 100 %) | DONE (M2) | 6.10 |
| k_dds (`k_dds`) | D vs D\* split inside the gap | `sl_gap_*` | 0 ± 1 (± 50 % at k = ±1) | −1.999 … 2.273 | 0.19 | judgement (recipe gives no split) | DONE (M2) | 6.11 |
| ν_nonres (`nu_nonres`) | non-resonant D(\*)πℓν taken from the D(\*)η gap | `sl_gap_*` | half-Gaussian σ 1 on [0, 1], nominal 0 | 0 … 1 | – (fixed in M5) | Belle II recipe ("no room"); SLME reply | DONE (M2); fixed at 0 (trim) | 6.11 |
| k_etapipi (`k_etapipi`) | D(\*)η vs D(\*)ππ split inside the gap | `sl_gap_eta`, `sl_gap_pipi` | 0 ± 1 | 0 … 1.599 | 0.18 | judgement | DONE (M2; range 2026-12-05); fixed at 0 (trim) | 6.11 |
| s_gap (`s_gap`) | gap decay shape: phase space (0) to resonant (1) | `sl_gap_eta`, `sl_gap_pipi` | 0 ± 1 | −0.052 … 1.145 | 0.095 | Belle II resonant gap model (toy maps) | DONE (M3) | 6.12 |
| charmless, X_uℓν, X_s, D_s(\*)Kℓν | fixed weights, no parameter | `charmless_*`, `xu_lnu`, `sl_dsk`, ... | fixed | – | – | – | DONE | 6.13 |
| FF, lineshape | not a BBbar parameter: global HAMMER + MCAmbulance weights at B10 | every SL B decay | – | – | – | point 4.8 | AGREED | 6.14 |
| k_pv (`k_pv`) | pseudoscalar vs vector share of the upper-vertex D of PYTHIA b → cc̄s(d): × (1 + k) upper D⁺/D⁰, × (1 − k R) upper D\*⁺/D\*⁰ | `n2_py` (label `upv`) | −0.7 ± 0.3; off (0, fixed) unless `--pv-up` | −0.999 … 0.711 | – (not yet fitted) | BaBar 2007 x/x\* and inclusive D⁺X / D⁰X | CODED 2026-12-21 (study flag, b6-dplus-code) | 6.16 |
| p\*_D shape (A, p₀) | soft-D suppression 1 − A exp(−p\*_D/p₀) of D-side PYTHIA decays, reconstructed `D_CMS_p` (B4-pD, B4-pD-form) | `*_py` (D side) | A free, p₀ fixed 0.4 GeV | – | A < 1; p₀ > 0 | – | CODED 2026-12-08 (B4-code) | 6.14 |

Values in code: `PARAMETERS` and `MVN_PRIOR` in `scripts/tools/bbbar_model.py`; fit ranges:
`physical_limits` in `scripts/tools/bbbar_fit.py`. Fit normalizations of the other components (fakeD,
continuum, fakeTracks) are not model parameters: `BBBAR_FIT.md`. Which parameters the nominal tuning fits freely or with a prior, with
their fitted values and prior pulls: `BBBAR_FIT.md`, section 2.8.

**Fixed in the nominal tuning since 2026-12-26 (trim, user):** r_s, θ, k_d1, ν_nonres and k_etapipi stay in the model but are held at
their prior centers (settings key `fix`), with the two fakeTracks yields. In short: the data do not measure them (or agree with the center), the SR
yield hardly depends on them (+0.4 % for all together), and each center comes from a measurement or a recommendation. The others stay
free because they have no outside center, or the data measure them and they move the SR yield. Reasons one by one: `DECISIONS_LOG.md`, trim.
With r_s fixed at 1 the prior of N₂ is 0.93 ± 0.104 (the bivariate prior at r_s = 1).

### Why these 22 parameters

The nominal tuning (trim, 2026-12-26) fits 22 parameters: 10 of the BB̄ model, 4 continuum yields, 8 for the fake D. Checked 2026-12-26 on that fit; method, all tested simplifications and the decision: `DECISIONS_LOG.md`, minimal.
"Without it": the parameter fixed at the value in brackets and all others refitted (quadratic estimate); ΔD = rise of the fit deviance; SR = change of the comb + hadB yield in the window, e / μ. "> 100": far outside the fit, excluded.

**Why the model is already small.** Each unknown has one number for everything: the same for e and μ, B⁰ and B⁺, run 1 and run 2, CC-comb and WC-comb, the D side and the lepton side. Decays with a measured rate have no parameter
(their errors go into the SR through 5b). What the data cannot tell apart is fixed (trim). What is left are separate physics questions without a good enough answer from outside, which our data do answer.

| Parameter | What we do not know, and why no other parameter can take over | Without it: ΔD; SR (%) |
|---|---|---|
| N₁ | How often B decays to one charm hadron plus light hadrons in modes that nobody measured. PYTHIA fills them in (about 40 % of all B decays in the MC); no measurement gives the scale. The largest unknown of the comb. | 82; −3.7 / −6.6 (1) |
| N₂ | The same for b → cc̄s(d), decays with two charm hadrons. They give softer D and leptons from the second charm, and their share differs between the control regions and the SR, so N₁ cannot stand in: with N₁ = N₂ the SR moves by +1.4 / +2.0 % (bins form +2.5 / +3.6 %). | 66; +6.6 / +8.6 (0.93) |
| ε | How often PYTHIA should make the "other" D (D⁰ against D⁺). PYTHIA makes no D\*\*, so its charm always keeps the spectator quark; nature does not. It sets how many of these decays give our D⁺. | 12.4; −0.9 / −0.2 (0.2); 4.7; +0.5 / +0.1 (0) |
| a | How many particles PYTHIA puts into a decay. It sets the D and lepton momenta of the N₁ and N₂ decays at a fixed rate, which N₁ and N₂ cannot do. | 7.1; −1.0 / −1.3 (0) |
| pd_kt, pd_beta | The momentum of the D in PYTHIA decays, beyond the multiplicity: PYTHIA makes too many slow D. pd_kt suppresses the slowest D (a power of p\*_D), pd_beta the decays with a heavy rest of the B (exp(−β m_X²)). The rates cannot do this, and the data need both. | 87; +0.7 / +0.4 (kt 0), 18 (kt 1); 218 (beta 0) |
| r_SL | The rate of B → D, D\*, D₁, D₂\* ℓν, known to 5 % outside, to 1 % in our data. It is the main lepton source of WC-comb. It also carries the CC / WC tension (V4): fixed, it would hide it. | 68; +2.2 / +1.6 (1) |
| r_bg | The rate of the broad D\*\* and the unmeasured "gap" semileptonic decays, known only to a factor 1.9. The data want 0.36 ± 0.03, far from r_SL, so one common semileptonic scale is excluded. | > 100; −6.1 / −4.7 (1); > 100 (= r_SL) |
| k_dds | Whether the gap decays contain a D or a D\*. No measurement. The data want almost no direct D (at the limit). The limit is not an outside number, so the parameter stays, with its error. | > 100; +0.6 / +0.4 (0) |
| s_gap | The momentum shape of the gap decays: phase space (0, our MC) or resonant (1, recommended). The data lie between, 0.38 ± 0.19. The closest call. | 4.0; −0.5 / −0.4 (0); 10.5; +0.7 / +0.7 (1) |
| θ_qq (4) | The continuum yield per region and channel. Not free choices: each is its own off-resonance measurement with its known error, a constraint and not a new freedom. | 39 for the four; +1.1 / +0.5 (0) |
| fake-D yields (4) | How many random Kππ combinations pass, per region and channel; the MC is 3-8 % low and the D_M sidebands measure it. CC-comb and WC-comb select different events (one yield for both: ΔD 12, SR −0.4 / −0.6 %). e and μ differ in misidentified leptons (5 % against 9-14 %), which no other parameter covers. | 31 for the four; −1.0 / −0.9 (1) |
| fake-D tilts (4) | The D momentum of these combinations, wrong in the MC: a little in CC-comb (0.05-0.07 per GeV), a lot in WC-comb (0.19-0.25). One slope for both regions is excluded (ΔD 58). Without them the continuum yield bends to imitate the slope (`DECISIONS_LOG.md`, wcsb-diag). | 24 for the two of CC-comb; −1.1 / −1.0 (0); 67, 89 in WC-comb |

**What could still go, but stays (user 2026-12-26):** one tilt for e and μ per region (22 → 20): ΔD 4.5 for 2, SR within 0.04 %, no physics reason against it. Kept apart because e and μ differ by 2.0σ in WC-comb and nothing changes in the SR (`DECISIONS_LOG.md`, minimal).

### Model classes at a glance

Every B decay gets one class (section 4). Weight columns: c = the line's own correction; s_a =
exp(a n)/⟨exp(a n)⟩ (slope, section 6.7); R = N_same / N_other of the ε rule (section 6.4); S_d / S_r = rate
ratio of the direct and rest lines of the θ family (section 6.6). Last columns: share of all B decays in
generator truth, raw / with nominal c (M1, 2026-11-30); a single number means raw and with-c are equal (c = 1,
e.g. PYTHIA decays).

| Share-table group | Classes (`m_class`) | Weight of the B decay | σ_c drawn in toys | B⁰ decays (%) | B⁺ decays (%) |
|---|---|---|---|---|---|
| measured hadronic exclusive | `meas_exact`, `meas_product`, `meas_node`, `meas_nonres`, `meas_isospin`, `meas_external`, `meas_zero_bf` | c | yes (node lines through their inputs: the 178 hadronic node rows; the 8 semileptonic node rows, the Dπ⁺π⁻ℓν gap lines, are not drawn, by design; `meas_zero_bf` no) | 22.25 / 18.08 | 25.59 / 20.62 |
| N₁ exclusive | `n1_excl` | N₁ · c | no | 0.80 / 0.80 | 0.90 / 0.61 |
| N₁ PYTHIA "same" | `n1_py_same` | N₁ (1 − ε) s_a | no | 30.51 | 28.38 |
| N₁ PYTHIA "other" | `n1_py_other` | N₁ (1 + ε R) s_a | no | 5.24 | 3.95 |
| N₁ PYTHIA rest (D_s, charm baryon) | `n1_py_rest` | N₁ s_a | no | 4.59 | 3.84 |
| N₂ exclusive, θ family | `n2_theta_direct`, `n2_theta_rest` | N₂ (1 + θ) / N₂ (1 − θ S_d/S_r) | no | 2.73 | 2.70 |
| N₂ exclusive, D_s class | `n2_ds_excl` | N₂ r_s c | no | 1.49 | 1.46 |
| N₂ exclusive, other (charmonium, ψ(3770), ...) | `n2_excl` | N₂ c | no | 0.59 / 0.55 | 0.63 / 0.63 |
| N₂ PYTHIA | `n2_py`, `n2_ds_py` | N₂ s_a (× r_s for the D_s class) | no | 6.50 | 5.82 |
| r_SL: D, D\*, D₁, D₂\* ℓν | `sl_rsl` | r_SL c | yes | 16.61 / 15.79 | 17.89 / 17.01 |
| τν of those | `sl_tau_rsl` | r_SL c | ratio (R and partner) | 2.27 / 1.97 | 2.44 / 2.14 |
| broad D\*\* ℓν and τν | `sl_broad`, `sl_tau_broad` | r_bg c | no (τ: R only) | 1.87 / 0.70 | 1.96 / 0.73 |
| gap D(\*)ηℓν | `sl_gap_eta` | r_bg × gap nuisances × shape | no | 0.88 / 3.56 | 0.78 / 3.57 |
| gap D(\*)ππℓν | `sl_gap_pipi` | r_bg × gap nuisances × shape | no | 0.57 / 0.52 | 0.62 / 0.59 |
| gap non-resonant D(\*)πℓν | `sl_gap_nonres` | r_bg × ν × remainder (c = 0 at ν = 0) | no | 0.53 / 0.00 | 0.61 / 0.00 |
| other | `veto` (0), `charmless_excl` (c, drawn), `charmless_py` (s_a), `sl_dsk`, `sl_charmless` (c, drawn), `sl_other` (c), `xu_lnu`, `inclusive_other` (1), `py_sl` (never occurs) | as listed | as listed | 2.58 / 2.31 | 2.42 / 2.31 |
| no ancestor B | `no_b` (empty side) | 1 | no | – | – |

### Composition at a glance

Comb + hadB, e and μ, run1 and run2 summed; raw MC / with nominal c (section 3). Sample state: "12 tables,
all D_M" = the share tables of 2026-12-01 (section 3.1); "16 tables, window" = the rerun of 2026-12-02 on the
re-exported tables, D_M signal window only (sections 3.3, 3.5). The two differ by ≤ 0.1 points in the shares.

| Quantity | CC-comb | SR | WC-comb | WC-tight | Sample state |
|---|---|---|---|---|---|
| B of the D: hadronic (%) | 93.5 / 93.0 | 91.1 / 90.5 | 93.0 / 92.8 | – | 12 tables, all D_M |
| B of the D: largest class (raw %) | N₁ PYTHIA "same" 34.1 | measured exclusive 33.2 | N₁ PYTHIA "same" 43.3 | – | 12 tables, all D_M |
| B of the lepton: semileptonic b → c (%) | 38.0 / 40.0 | 32.9 / 34.8 | 75.1 / 76.7 | – | 12 tables, all D_M |
| hadB share of the comb + hadB yield, e / μ (%) | 17.9 / 10.8 | 35.4 / 34.8 | 2.1 / 0.1 | 2.7 / 0.2 | 16 tables, window |
| distance to the SR, class set `no_model` (%) | 1.65 | 0 | 6.07 | 8.18 | 16 tables, window |
| B decays counted (raw sum_w, both B of comb) | 647,472 | 219,296 | 680,272 | – | 12 tables, all D_M |

## 1. What the model is and its scope

*Context.* The SR fit needs the comb + hadB yield and shape in the SR with a defensible uncertainty. The SR
data cannot tune it (signal is there), so a rule is tuned where comb + hadB dominate and carried to the SR.
This section says what that rule is, which events it touches, and what it deliberately leaves out.

### 1.1 Definition (AGREED, design topic 1; record: DECISIONS_LOG.md, design topic 1)

- A model is a rule that turns an event's MC truth into a weight using a few parameters. *Tuning* finds the
  parameter values in the tuning regions (CC-comb, WC-comb); *prediction* applies the same rule, with those
  values, to the SR MC.
- Building blocks: class scale factors; smooth functions (e.g. the slope exp(a n) in the number of daughters);
  for each parameter a choice of free, with a prior, or fixed.
- Factors multiply. Each parameter is the correction of its own property given the others (adding or removing
  one can shift the others). Multiplying is exact when each parameter is attached to one step of the decay
  chain, because the generator multiplies the probabilities of those steps; a parameter defined by an
  event-level property shared by several steps (e.g. "has a true K_L") is only an approximation.
- Global effects are corrected globally, not inside this model: K_L in Part C (`docs/PART_C_KL.md`),
  form factors and lineshapes in one global weight set at B10 (point 4.8, section 6.14). The model holds only
  what is specific to comb + hadB: the B decays that make the D and the lepton.

### 1.2 Why a new model (design topic 2, discussed, revisit if needed; record: DECISIONS_LOG.md, design topic 2)

The previous tuning (`best_bbbar_weights_kinematic-2d-plus-roe_alpha1_roetail14_run1run2_e_replaceFalse_minuit.json`,
e channel; file deleted 2026-12-08, OUT-CLEAN, in the git history; script now in `Old_scripts/5_BBbkg_weights_optuna_minuit.py`) fitted free class weights: measured
hadronic 2.10 ± 0.06, unmeasured 2-body 0.001 (at the limit), 3-body 0.69 ± 0.11, 4-body 0.001 (at the limit),
5+-body 0.21 ± 0.04; correlations −0.77 (measured vs 3-body) and −0.78 (3-body vs 5+). It behaves like an
unregularized unfolding: classes with similar shapes trade against each other, the weights are not physics
and do not transfer between samples (weights fitted in a BDT sideband did not transfer to the WC sample).
Two physical readings of that fit (AGREED, design topic 4): PYTHIA's unmeasured decays produce too many, too
soft particles; data have more D from double charm (b → cc̄s) than MC. The new model replaces free weights
by measured rates (c) and a few parameters with priors. The old reweighting (`reweight_BBbar_background`,
classes by `dmID`) is deprecated (M6.5, 2026-12-04); `ANALYSIS_CONTEXT.md` sections 2-3 still describe it.

### 1.3 Which events the weights act on (AGREED 2026-12-03, DONE; record: DECISIONS_LOG.md, M5 addendum, M1-d)

| Component | Control regions (CC-comb, WC-comb, WC-tight): B decay weighted | SR: B decay weighted |
|---|---|---|
| comb | both B (D side and ℓ side) | both B |
| hadB | its one B | its one B |
| signal and normalization modes (Dτν, D(\*)ℓν, D\*\*ℓν, gap, other signal) | the one B that made D and ℓ (no separate contamination prior: r_SL, r_bg and the c carry it) | c only (own templates; b10-weights) |
| fakeL (real D, misidentified lepton) | the B of the D | the B of the D (b10-weights) |
| fakeD from BB̄ (`B0_isContinuumEvent == 0`) | the lepton's B, when the lepton is real | the lepton's B (b10-weights) |
| fakeTracks | none | none |
| continuum (`B0_isContinuumEvent == 1`) | none (no B) | none |
| other TDTl (true D and true lepton in no other category) | must be empty (check category; the code raises an error otherwise) | – |

- An empty side (no ancestor B, e.g. a particle matched to the Υ(4S) or a Geant4 secondary) gets class
  `no_b` and weight 1. STATED (user, 2026-12-03): the daughter-slot columns are filled for every candidate
  whose D or lepton is real and comes from a B decay.
- WC-tight only validates the tuning (user, 2026-12-04): every BB̄ event weighted, its normalizations stay 1.
- Until 2026-12-03 the scope was comb + hadB everywhere (M1-d, 2026-11-30); the scope is a code parameter
  (`DEFAULT_SCOPE`, `cr_sides`, `sr_sides`). The other SR templates (b10-weights, user 2026-12-26): signal, normalization, D\*\* and gap get
  the decay rates c only, fakeL and fakeD the tuned weights as in the CRs; switchable in the SR fit (`BBBAR_FIT.md`, 7.4).
- How the normalizations of the other components are fitted: `BBBAR_FIT.md`.
- **Long-term scope** (STATED, user 2026-11-30): ultimately one model for all BB̄ events; continuum and the other
  components get a simpler model or are taken as the MC describes them; generator truth for fakeD, fakeL and
  fakeTracks can be added if needed. The focus now is BB̄.

### 1.4 What the model does not correct

- **Shapes of exclusive lines.** c corrects rates only, not phase-space shapes; exceptions are the gap shape
  (s_gap) and the PYTHIA multiplicity (a).
- **Form factors and lineshapes** (point 4.8): one global HAMMER + MCAmbulance weight set at B10 (section 6.14).
- **K_L:** Part C. Reason: K_L acts on every component through the ROE; fitting it in CC-comb would make the
  comb parameters absorb a global effect.
- **The second (inclusive) B of non-comb events** (STATED, user 2026-11-30: possible future improvement). It
  enters only through the ROE and the BDT efficiency. A reweighting there would have to change composition
  only (Σ BF·w = 1 per flavor), which this model does not do by construction (N₁ free); its size could be
  estimated with comb, whose ℓ-side B plays the inclusive B. Needs the daughter list of that B:
  `mcB1_*`, `mcB2_*` of the full reprocessing (`docs/NEXT_REPROCESSING.md`, section 2).
- **Known generator deficiencies without a parameter** (3.6, AGREED 2026-11-20; record: DECISIONS_LOG.md,
  point 3.6): upper-vertex Λ_c⁺ (MC 0.09 % / 0.07 % vs BaBar 2007 1.6 ± 0.9 % / 2.1 +0.9 −0.6 %; missing events
  cannot be weighted up) and charmonium composition (ψ(2S), χ_c short by 2.5-4.6σ). Their effect on D rates is
  inside the N₂ prior and the transfer term (section 3.3); charmonium is ≤ 0.24 % of the ℓ-side yield (0 on the D side),
  charmed baryons ≤ 1.2 % of the CC ℓ side. Reported in `docs/DECAY_FILE_ISSUES_FOR_BELLE2.md` (6c).
- **Pions of missing D\*\* decays:** ε moves charge, not the extra pion of a real D\*\* → D(\*)π decay; the slope
  a and the transfer term (section 3.3) carry the kinematic difference.

### 1.5 Design principles (reasons)

- Parameters attached to decay steps: the generator multiplies step probabilities, so the corrections multiply
  exactly and transfer between samples.
- Priors from the decay table and PDG: measured modes are known; letting them float turns them into shape knobs.
- Regularization: classes with similar shapes are degenerate; without priors they trade against each other.
- Wrong-charge sample: a different mix of the same physics adds equations; a model that works in one mix only
  fits the sample, not the physics.
- Rate conservation where the physics says "redistribution": a *rate-conserving* parameter moves rate between
  classes of one B flavor without changing their total BF. ε, θ, k_d1, a and the gap nuisances are
  rate-conserving; N₁, N₂, r_s, r_SL, r_bg change rates.

## 2. Regions and components

*Context.* The model is tuned in control regions and applied in the SR; this section defines both and the two
components it describes. MC categories in general: `ANALYSIS_CONTEXT.md`, section 2.

### 2.1 Components and terms

| Term | Meaning |
|---|---|
| D side / ℓ side | the B decays the model weights: comb has two, the **D side** (the B that made the D) and the **ℓ side** (the B that made the lepton); hadB has one, its single B (the "D side" in code). comb, hadB themselves: `docs/README.md` |
| target | comb + hadB (AGREED) |
| contamination | everything else in a control region: Dτν, D\*τν, D\*\*τν, Dℓν, D\*ℓν, D\*\*ℓν + gap, fakeD, continuum, fakeL, fakeTracks (AGREED) |

**Terms used in this file.** Physics terms first, then abbreviations and labels. General terms (exclusive /
PYTHIA, BCS, ROE, Asimov fit, f₊₋ / f₀₀, SLME, TDTl, point ids): `docs/README.md`.

| Term | Meaning |
|---|---|
| measured / unmeasured line | exclusive line with / without a PDG measurement of its final state; unmeasured = PDG class `none` or `limit` in `csv_output/b_mode_pdg_table.csv` (section 4.0) |
| lower / upper vertex | in b → c W⁻, the *lower-vertex* charm is the c from b → c; the *upper-vertex* charm comes from W⁻ → c̄s (double charm, b → cc̄s) |
| wrong-sign D | a D made from the upper-vertex c̄ (a B̄ giving a D̄⁰ or D⁻); its rate measures double charm (sections 6.2, 6.5) |
| narrow / broad D\*\* | the L = 1 charm mesons: narrow D₁(2420), D₂\*(2460); broad D₀\*, D₁′ (PDG codes in section 4.2) |
| gap | the part of B → X_cℓν not covered by the D, D\*, D\*\* exclusive lines; in the model D(\*)ηℓν, D(\*)ππℓν and non-resonant D(\*)πℓν (parameters: sections 6.10-6.12) |
| transfer | ratio of a region's comb + hadB yield to that of CC-comb (sections 3.3, 3.4) |
| transfer term | u × D(CC-comb, SR): the part of the SR uncertainty for composition differences the parameters do not follow (section 3.3; `PART_B_PLAN.md`, `BBBAR_FIT.md`) |
| rate-conserving | a parameter that moves rate between classes of one B flavor without changing their total BF (section 1.5) |
| kinds of c | where the c of a line comes from (c itself: `docs/README.md`; as a weight: section 5.2). Kinds (`how` column): exact (the line's final state measured), product (product of measured BFs of a decay chain), node (remainder of a measured total after its other lines), nonres (a measured non-resonant part), isospin (from the isospin partner row), external (LHCb or Belle II value not in PDG), override (external target such as HFLAV replaces the PDG value), τ ratio (R × light-lepton partner), half_limit (limit/2 for a line above its PDG limit), veto (c = 0). Details: `DECAY_TABLE_AND_PDG.md` |
| `mode_key` | the signed daughter set of a decay, the lookup key into the PDG table (section 4.2) |
| `dmID` | \|product of the daughter PDG codes\|, key of the old reweighting (section 4.2) |
| φπ rescaling | the common normalization of D_s BFs measured relative to D_s → φπ (a source of the c toys) |
| xwiki | the Belle II wiki page with the recipe for B → X_cℓν rates in generic MC (section 5.3) |
| LLSW | Leibovich-Ligeti-Stewart-Wise form factors of B → D\*\*ℓν |
| Goity-Roberts | the model of the decay file's non-resonant D(\*)πℓν lines |

### 2.2 Regions (user, 2026-12-01; B2.1 AGREED and DONE; record: DECISIONS_LOG.md, B2.1)

Named by the charge of the reconstruction (CC = correct charge, D and ℓ of opposite charge, the regular one,
formerly "RS"; WC = wrong charge, same sign) and the BDT cut. "BBbar background control regions" = CC-comb,
WC-comb and WC-tight together.

| Region | Charge | Definition | Role |
|---|---|---|---|
| SR | CC | `lgb_tight` → BCS → D_M window | where the prediction is needed |
| CC-comb (former comb CR) | CC | the B7 cut (below) → BCS (AGREED, user 2026-12-22, b7-cut); until then `lgb_comb` → BCS (STATED, user 2026-12-01: `common_cut` dropped) | tuning region |
| WC-comb (former WC) | WC | trees `B0_wc_e`, `B0_wc_mu`; same cut as CC-comb, own BCS | AGREED: used in the tuning |
| WC-tight (former WC with the SR cut) | WC | `lgb_tight` → BCS on the WC trees | AGREED: data blind until the check of the frozen model (B9), then unblinded like any control region (user, 2026-12-05); unblinded 2026-12-26, check passed (v5-window-run) |

- **Selection chain (AGREED):** MVA cut → BCS (minimum `B_D_ReChi2`) → D_M signal window, as in the SR.
- **Disjointness (AGREED):** at candidate level CC-comb = CC-comb cut and not SR cut; event-level overlap is
  accepted but measured. The SR has no `combinatorial_prob` cut, so CC-comb is in effect a `sig_prob` sideband.
- **CC-comb band next to the SR** (former "RS band"; a part of CC-comb, not a fifth region; B2.7 AGREED
  2026-12-01): CC-comb with a lower bound on `sig_prob`, more SR-like and more contaminated, for a
  cross-prediction with the rest of CC-comb. One band only, chosen later from the coarse `sig_bin` column. The
  BDT probabilities sum to 1, so `combinatorial_prob > 0.5` forces `sig_prob < 0.5`: a band reaching the SR edge
  (0.52) needs a looser comb cut (`PART_B_PLAN.md`, B7).

### 2.3 Key cuts (STATED)

| Name | Definition |
|---|---|
| `lgb_tight` (SR) | `sig_prob>0.52 and fakeD_prob<0.13 and continuum_prob<0.11` |
| `lgb_loose` | `sig_prob>0.2 and fakeD_prob<0.15 and continuum_prob<0.5 and combinatorial_prob<0.6` |
| `lgb_comb` (control regions until 2026-12-22) | `fakeD_prob<0.15 and continuum_prob<0.5 and combinatorial_prob>0.5` |
| B7 cut (`comb_cut` of `scripts/tools/bbbar_settings.json`, b7-cut) | `fakeD_prob<0.15 and continuum_prob<0.5 and combinatorial_prob>0.4 and sig_prob>0.05 and not (lgb_tight)` |
| `common_cut` (former tuning cut, dropped 2026-12-01; only in `Old_scripts/`) | `1.855 < D_M < 1.885 and fakeD_prob < 0.1 and sig_prob < 0.1` |
| D_M signal window | `1.855 < D_M < 1.885` |
| D_M sidebands | `D_M < 1.85 or 1.9 < D_M` |

### 2.4 Trees and sample tables

- **Trees (STATED).** CC candidates `B0_e`, `B0_mu`; WC `B0_wc_e`, `B0_wc_mu`. Tuning input `MC_{e,mu}_comb`,
  `Data_{e,mu}_comb` and SR-table input `MC_{e,mu}_loose` in `Samples/4S_{run}_deimos_BDT_{e,mu}_3.root`. All
  trees are without BCS (user, 2026-12-01; B2.3); cut → BCS is applied after loading (`bbbar_io.load_region`).
- **Sample tables (DONE 2026-11-13; re-exported 2026-12-02).** `csv_output/bbbar_modes_<run>_<ch>_<region>.csv`:
  per decay mode and side, PID-weighted yield `sum_w`; test data of the model code and input of B2. Current: 16
  files, {run1, run2} × {e, μ} × {SR, CC-comb, WC-comb, WC-tight} (WC-tight MC only); the first export of 12
  files is replaced (`DECISIONS_LOG.md`).
- **Columns instead of cuts (B2.2, AGREED and DONE 2026-12-01; rule for future steps).** `dm_region` ('window',
  'sideband', 'gap') and `sig_bin` (`sig_prob` < 0.1, 0.1-0.3, ≥ 0.3) are columns, not cuts. The 'gap' label is
  never filled: the reconstruction keeps only 1.79-1.82, 1.855-1.885 and 1.92-1.95 GeV
  (`Recon_scripts/2_Reconstruction.py:137`). Facts (2026-12-02): 99.0-99.2 % of every table is in the window;
  SR and WC-tight are all `sig_bin` ≥ 0.3; CC-comb (e, run1) is 64 / 29 / 7 % in the three bins.

### 2.5 Why the wrong-charge regions have a different mix

From one B, charm and lepton always have opposite charge, so WC has essentially no signal, normalization or
hadB. From two B mesons, the most common pairing (D from b → c of one B + primary lepton of the other) is
*same-sign*; it reaches CC only through B⁰ mixing (χ_d ≈ 0.19 of neutral pairs). CC comb comes instead from a D
plus a cascade lepton of the other B, or from an upper-vertex D (double charm) plus a primary lepton. So in WC
the ℓ side is mostly semileptonic and the D side mostly single charm (section 3). WC-tight is the only
comb-rich data sample in the SR's BDT region without signal.

## 3. Composition of the background by model class

*Context.* Which classes make the background in each region decides which parameters matter and how far the
tuning regions are from the SR. These are MC facts (step B2; results DONE 2026-12-02; the class set used for
the distance is fixed at B6). Numbers come from `bbbar_model` on the sample tables.

### 3.1 Share tables by view (2026-12-01; 12 tables, all D_M; record: DECISIONS_LOG.md, B2.4)

Each cell: raw MC / with every B decay weighted by the nominal c of its own row, in % of the column. Table 1
counts both B decays of each comb event and the one B decay of hadB; table 2 the B of the D (comb D side +
hadB); table 3 the B of the lepton (comb ℓ side + hadB). The rerun on the 16 tables (D_M window, 2026-12-02)
moved every number by ≤ 0.05 points (CC-comb cells by ≤ 0.1). WC-tight per channel and D_M region:
`csv_output/bbbar_composition_shares.csv`.

**Table 1: both B decays of every event**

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
| SL: broad D\*\* ℓν and τν (r_bg) | 1.9 / 0.7 | 1.7 / 0.6 | 3.2 / 1.3 |
| SL gap: D(\*)ηℓν | 1.0 / 4.5 | 0.8 / 3.7 | 1.6 / 7.1 |
| SL gap: D(\*)ππℓν | 0.6 / 0.6 | 0.4 / 0.4 | 1.0 / 0.9 |
| SL gap: non-resonant D(\*)πℓν (masked, c = 0) | 0.6 / 0.0 | 0.5 / 0.0 | 1.2 / 0.0 |
| Other (charmless, X_uℓν, D_sKℓν, vetoed) | 0.5 / 0.5 | 0.4 / 0.4 | 0.8 / 0.8 |
| **all hadronic** | **75.4 / 74.1** | **74.4 / 73.4** | **58.0 / 56.4** |
| **all semileptonic b → c** | **24.1 / 25.4** | **25.2 / 26.3** | **41.3 / 42.9** |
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
| SL: broad D\*\* ℓν and τν (r_bg) | 0.7 / 0.2 | 0.9 / 0.2 | 1.0 / 0.2 |
| SL gap: D(\*)ηℓν | 0.4 / 1.8 | 0.4 / 1.8 | 0.4 / 1.9 |
| SL gap: D(\*)ππℓν | 0.2 / 0.2 | 0.1 / 0.2 | 0.3 / 0.3 |
| SL gap: non-resonant D(\*)πℓν (masked, c = 0) | 0.1 / 0.0 | 0.1 / 0.0 | 0.2 / 0.0 |
| Other (charmless, X_uℓν, D_sKℓν, vetoed) | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| **all hadronic** | **93.5 / 93.0** | **91.1 / 90.5** | **93.0 / 92.8** |
| **all semileptonic b → c** | **6.5 / 7.0** | **8.9 / 9.5** | **7.0 / 7.2** |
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
| SL: broad D\*\* ℓν and τν (r_bg) | 2.8 / 1.2 | 2.0 / 0.8 | 5.3 / 2.2 |
| SL gap: D(\*)ηℓν | 1.5 / 6.6 | 1.0 / 4.5 | 2.8 / 12.0 |
| SL gap: D(\*)ππℓν | 0.9 / 0.9 | 0.6 / 0.6 | 1.6 / 1.5 |
| SL gap: non-resonant D(\*)πℓν (masked, c = 0) | 1.0 / 0.0 | 0.8 / 0.0 | 2.1 / 0.0 |
| Other (charmless, X_uℓν, D_sKℓν, vetoed) | 0.8 / 0.8 | 0.6 / 0.6 | 1.5 / 1.5 |
| **all hadronic** | **61.2 / 59.1** | **66.5 / 64.6** | **23.4 / 21.7** |
| **all semileptonic b → c** | **38.0 / 40.0** | **32.9 / 34.8** | **75.1 / 76.7** |
| B decays counted (raw sum_w) | 351,764 | 133,069 | 342,461 |

Reading: the B of the D is > 90 % hadronic everywhere; its largest class is PYTHIA single charm (N₁, raw about
37 % in CC-comb, 51 % in WC-comb), except in the SR, where the measured exclusive lines (33 %) come before it
(26 %). The B of the lepton is 61-67 % hadronic in CC-comb and SR, 75 % semileptonic in WC-comb. The gap rows
grow with c (D(\*)η raised to the Belle II recipe, non-resonant D(\*)π masked; section 5.3).

### 3.2 Shares per table: comb D side, comb ℓ side, hadB separately (M1 fact 6, 2026-11-30)

Same classes, raw / with c, % of each column (comb counted per side; the exact comb product weight needs the
ntuples). On 2026-11-30 the D-side rule (section 4.3) moved ≈ 0.1 % of the comb D yield from "other" to
"N₁ PYTHIA rest"; the cells below include it.

| Class | CC-comb D | CC-comb ℓ | CC-comb hadB | SR D | SR ℓ | SR hadB | WC-comb D | WC-comb ℓ | WC-comb hadB |
|---|---|---|---|---|---|---|---|---|---|
| measured hadronic | 23.8/20.4 | 16.3/13.3 | 46.7/39.2 | 18.4/15.9 | 12.7/10.3 | 60.4/54.2 | 22.2/17.7 | 8.7/6.7 | 24.8/19.6 |
| N₁ exclusive | 0.5/0.4 | 0.4/0.4 | 0.1/0.1 | 0.1/0.1 | 0.2/0.2 | 0.1/0.1 | 0.8/0.7 | 0.1/0.1 | 0.8/0.7 |
| N₁ PYTHIA "same" | 39.7/41.4 | 23.9/24.7 | 4.6/5.3 | 35.6/36.8 | 22.4/23.3 | 2.0/2.3 | 43.2/45.9 | 6.4/6.6 | 47.9/50.5 |
| N₁ PYTHIA "other" | 3.1/3.2 | 2.4/2.5 | 0.4/0.5 | 3.0/3.1 | 2.4/2.5 | 0.2/0.2 | 7.3/7.7 | 0.8/0.8 | 3.9/4.1 |
| N₁ PYTHIA rest | 0.1/0.1 | 1.9/1.9 | 0.0/0.0 | 0.1/0.1 | 2.0/2.1 | 0.0/0.0 | 0.1/0.1 | 0.6/0.6 | 0.0/0.0 |
| N₂ θ family | 8.3/8.6 | 2.5/2.6 | 14.1/16.0 | 9.6/9.9 | 2.5/2.6 | 10.7/12.3 | 5.0/5.3 | 1.6/1.6 | 4.2/4.5 |
| N₂ D_s class exclusive | 2.6/2.7 | 1.5/1.5 | 7.0/8.0 | 2.1/2.2 | 1.4/1.4 | 5.1/5.9 | 4.0/4.2 | 0.8/0.9 | 4.3/4.5 |
| N₂ other exclusive | 0.5/0.5 | 0.2/0.2 | 1.6/1.8 | 0.6/0.6 | 0.2/0.2 | 0.9/1.1 | 0.3/0.4 | 0.1/0.1 | 0.3/0.3 |
| N₂ PYTHIA | 13.8/14.5 | 4.9/5.1 | 24.8/28.2 | 17.1/17.7 | 5.1/5.3 | 19.8/22.8 | 10.1/10.7 | 3.3/3.4 | 7.8/8.2 |
| r_SL | 3.6/3.6 | 34.3/33.7 | 0.1/0.1 | 6.7/6.7 | 38.5/38.1 | 0.1/0.1 | 3.0/3.0 | 60.3/58.5 | 0.5/0.5 |
| τ (r_SL) | 2.3/2.1 | 3.5/3.1 | 0.2/0.2 | 4.3/4.0 | 5.3/4.9 | 0.3/0.3 | 2.1/1.8 | 3.6/3.2 | 2.9/2.5 |
| broad D\*\* and τ | 0.8/0.2 | 3.3/1.3 | 0.1/0.0 | 1.3/0.3 | 3.0/1.1 | 0.1/0.0 | 1.0/0.2 | 5.4/2.3 | 1.0/0.2 |
| gap D(\*)η | 0.5/2.0 | 1.8/7.7 | 0.1/0.5 | 0.6/2.5 | 1.5/6.5 | 0.1/0.6 | 0.4/1.9 | 2.8/12.1 | 0.9/4.0 |
| gap D(\*)ππ | 0.2/0.2 | 1.0/1.0 | 0.0/0.0 | 0.2/0.2 | 0.8/0.8 | 0.0/0.0 | 0.3/0.3 | 1.7/1.6 | 0.5/0.4 |
| gap non-resonant | 0.2/0.0 | 1.2/0.0 | 0.0/0.0 | 0.2/0.0 | 1.2/0.0 | 0.0/0.0 | 0.2/0.0 | 2.2/0.0 | 0.2/0.0 |
| other | 0.0/0.0 | 1.0/1.0 | 0.0/0.0 | 0.0/0.0 | 0.9/0.9 | 0.0/0.0 | 0.0/0.0 | 1.5/1.5 | 0.0/0.0 |

Other facts of the samples: hadB is 35 % of the SR comb + hadB yield but 18 % (e) / 11 % (μ) of CC-comb, and no
parameter acts on its measured lines; the gap is ≈ 9 / 7 / 16 % of the CC-comb / SR / WC-comb yield with c (mostly
on the comb ℓ side, see the gap rows above; 99 % of the s_gap effect sits there, section 6.12); B decays with a
D₁(2420) among the D-side daughters are 1.1-1.5 % of the yield; neutral B of unknown flavor and truncated 7-slot
lists: section 4.3. Our signal line 418 (B⁰ → D⁻τ⁺ν) is 1.7 %
(CC-comb) / 2.4 % (SR) of the comb yield.

### 3.3 Composition distance D (B2.6, AGREED 2026-12-01; record: DECISIONS_LOG.md, B2.6)

*Why.* The model corrects only differences its parameters follow (a free N₁ follows a different PYTHIA
single-charm fraction). Differences in classes no parameter follows can bias CC-comb → SR; at B6 a
cross-prediction measures the miss per unit D (the transfer coefficient u), and u × D(CC-comb, SR) enters the
SR uncertainty as the *transfer term* (`PART_B_PLAN.md`, `BBBAR_FIT.md`). A *transfer* is the ratio of a region's
comb + hadB yield to that of CC-comb.

D(X, Y) = √Σ_c (f_X,c − f_Y,c)², f_X,c = share of region X's whole comb + hadB yield in class c, at the finest
class level (`bbbar_model.CLASSES`), both B decays of comb, nominal c, D_M window, not renormalized inside a set.
Class sets (`CLASS_SETS`): `all`; `no_N1N2` (classes not scaled by N₁ or N₂); `no_model` (classes without any
model parameter: almost only measured lines, whose σ_c the toys cover). The transfer term uses `all` (b7-transfer,
AGREED, user 2026-12-22), the set of the u of b6-dplus-run: the V4 gap sits in N1 and r_SL, whose classes the other sets drop. The
cut scan (script 9) computes the same D from the candidates at every cut.

| Set (%, 16 tables, window, 2026-12-02) | SR–CC-comb | CC-comb–WC-comb | SR–WC-comb | SR–WC-tight | CC-comb–WC-tight | WC-tight–WC-comb |
|---|---|---|---|---|---|---|
| all | 7.07 | 16.28 | 16.70 | 19.65 | 19.49 | 4.25 |
| no_N1N2 | 2.31 | 14.78 | 14.90 | 18.36 | 18.33 | 4.20 |
| no_model | 1.65 | 4.43 | 6.07 | 8.18 | 6.59 | 2.37 |
| no_model, e / μ | 1.14 / 3.67 | 4.19 / 4.53 | 5.12 / 8.05 | 7.25 / 10.10 | 6.45 / 6.47 | 2.46 / 2.21 |

D(SR, CC-comb) for `no_N1N2` was 3.05 % with a group-level set and 2.33 % on the 12 tables (2026-12-01).
Full table: `csv_output/bbbar_composition_distances.csv`.

### 3.4 Leverage: which parameters move the transfers (B2, 2026-12-02)

First-order change (%) of the yield ratio of each region to CC-comb, per step of about one prior width
(`bbbar_model.leverage`, D_M window). k_d1 and s_gap need the ntuples (sections 6.8, 6.12).

| Parameter step | CC-comb → SR | CC-comb → WC-comb | CC-comb → WC-tight |
|---|---|---|---|
| r_bg × 1.86 | −2.74 | +6.24 | +4.10 |
| N₁ +10 % | −1.81 | 0.00 | −0.17 |
| ε +0.2 | +1.72 | +6.56 | +6.19 |
| a +0.1 | +0.31 | +0.34 | +0.91 |
| N₂ +0.13 | +0.22 | −1.75 | −1.59 |
| θ +0.35 | +0.20 | −1.14 | −1.18 |
| ν_nonres +1 | +0.17 | +0.49 | +1.06 |
| r_s +0.25 | −0.14 | −0.13 | −0.17 |
| r_SL +0.05 | −0.04 | +1.45 | +1.89 |
| k_dds +1 / k_etapipi +1 | +0.01 / +0.02 | −0.22 / −0.22 | +0.05 / −0.60 |

WC-comb cannot separate N₁ from an overall scale; it separates N₂ from N₁ and constrains r_SL and ε. Per channel:
`csv_output/bbbar_composition_leverage.csv` (e.g. r_bg CC-comb → SR −2.2 % e, −4.2 % μ).

### 3.5 Lepton channels, runs and WC-tight (B2.5, B2.9)

- **e vs μ** (STATED decision 2026-12-01: every B2 output per lepton channel, runs summed). D(e, μ), all classes:
  11.8 % (CC-comb), 10.6 % (SR), 9.2 % (WC-comb). Lepton-side r_SL share e / μ: CC-comb 23.0 / 43.7 %, SR
  21.0 / 37.3 %, WC-comb 51.3 / 68.9 %, WC-tight 56.0 / 74.0 %. Likely reason: the muon momentum threshold (0.6 vs
  0.3 GeV) removes soft cascade leptons (also visible in the hadB shares, composition table above).
- **run1 vs run2:** D = 1.5 / 3.1 / 1.1 % (CC-comb / SR / WC-comb); largest single difference SR r_SL 15.0 vs
  17.4 % (e), cause unknown (section 10).
- **WC-tight** (2026-12-02): close to WC-comb (D = 4.2 %), far from the SR (D = 19.7 %; 8.2 % in `no_model`); it
  differs from WC-comb mostly through a, ν_nonres and r_bg (multiplicity and SL gap modes). So step B9 tests
  the extrapolation of the frozen model in the BDT (`lgb_comb` → `lgb_tight`) on wrong-charge events, not the
  SR composition itself.

## 4. Model classes: how a B decay is classified

*Context.* A parameter can only act on decays the code can recognize from the stored truth. This section gives
the rules that put every B decay of every event into exactly one class (M1, AGREED and DONE 2026-11-30;
`bbbar_model.py`). How the decay file is parsed and how c is derived: `DECAY_TABLE_AND_PDG.md`.

### 4.0 Two kinds of B decay

- **Exclusive** decay: generated from an explicit decay-file line with its own BF (e.g. B⁰ → D⁻π⁺). It is
  *measured* if its row of `csv_output/b_mode_pdg_table.csv` has a PDG measurement of the final state, and
  *unmeasured* if the row's PDG class is `none` or `limit`. Measured lines get their c (section 5).
- **PYTHIA** decay: the inclusive remainder of each B, given in the decay file only at quark level (B⁰ lines
  2134-2158, B⁺ 5503-5523, e.g. b̄ → c̄ud̄); PYTHIA decides the hadrons. Its weight has no c (c = 1).
- The stored truth tells them apart (`decay_table.classify_decays`): a daughter list that matches an exclusive
  row is exclusive, everything else is PYTHIA (section 4.2).

### 4.1 Classes by quark process (3.3, DONE 2026-11-20; record: DECISIONS_LOG.md, point 3.3)

- **N₁** = hadronic decays with one charm quark (b → c + light quarks) without a measurement: unmeasured
  exclusive lines and PYTHIA single-charm decays alike. **N₂** = b → cc̄s(d) without a measurement: two open-charm
  hadrons or a charmonium of any mass among the B daughters, exclusive or PYTHIA. **D_s class** = N₂ decays with
  a D_s-family meson among the daughters, regardless of vertex: 0.16 % of B decays (PYTHIA, a lower-vertex D_s⁻
  from ss̄ popping) are in it without an upper-vertex D_s; the alternative "upper-vertex D_s" rule was
  considered and not adopted (small effect; the ntuple truth classifies the same way). Reason: same physics and same lack of
  measurement → same parameter; these are what the inclusive priors (section 6.5) constrain.
- Charmonium below the DD̄ threshold is in N₂ by this rule (the alternative mass rule differs by ≈ 0.45 % of B
  decays, no open charm). The N₂ prior was fitted to ≥ 2 open charm only; the charmonium-only decays (0.71 % of B
  decays in truth, 0.027 % of the yield) stay in N₂ (M1-c, recorded).
- ψ(3770)K(\*)(π) lines 597-607 (B⁰) and 4163-4169 (B⁺) (ψ(3770) → DD̄ 93 % in the file) are unmeasured and in
  N₂; 592-594 (ψ(3770)K⁰) are measured by isospin from the B⁺ row (c 0.503).
- **Vetoed** (P7, DONE): lines 806, 1002 (B⁰) and conjugates 2616, 2812 (wrong charm flavor), c = 0; 0.27 % of B⁰
  decays.
- **Charmless** (AGREED 2026-11-20): no parameter of their own (measured c; unmeasured 1 ± 1 per line; PYTHIA
  weight 1 under the slope a); at most 0.17 % of any table (a charmless B enters only as the other B).

### 4.2 Exclusive decays: row lookup and precedence (M1-a; record: DECISIONS_LOG.md, M1-a)

- Key = (signed B flavor, `mode_key` of the stored daughter order without trailing photons) into
  `csv_output/b_mode_pdg_table.csv`; c is read from the decay's **own** row (anti-B rows included). Every
  exclusive decay of the 12 tables (932,590 of 1,547,040 weighted candidates) finds its row, and the classifier's
  line is in that row's `dec_lines` for 100 % of the weight.
- `dmID` (|product of daughter PDG codes|, key of the old reweighting) cannot be the key: the sign loss merges
  different signed daughter sets for 19.6 % of the yield, 28 rows overflow int64, ≥ 2 photons on 1.9 % of the
  yield. Own row, not partner row: e.g. B⁻ line 5892 has c 0.194, its partner 4345 c 0.494 (the B⁻ block swaps two
  BFs; decay-file issue 1.3).
- Particle groups (`bbbar_model.py`): narrow D\*\* D₁(2420), D₂\*(2460) = {10413, 10423, 415, 425}; broad D\*\* D₀\*,
  D₁′ = {10411, 10421, 20413, 20423}; D_s family = {431, 433, 10431, 20433, 10433, 435}.
- Precedence (one class per row): veto → semileptonic → inclusive → measured (by `how`) → θ family → N₂ D_s
  class → N₂ → N₁ → charmless.
- Semileptonic rows: one D, D\*, D₁, D₂\* and nothing else → `sl_rsl` / `sl_tau_rsl`; D₀\*, D₁′ → `sl_broad` /
  `sl_tau_broad`; D/D\* + η → `sl_gap_eta`; + one pion → `sl_gap_nonres`; + two pions → `sl_gap_pipi` (light
  leptons only); D_s-family + kaon → `sl_dsk`; other single charm → `sl_other`; no charm → `sl_charmless`;
  inclusive semileptonic → `xu_lnu`.
- Hadronic unmeasured rows (PDG class none or limit): ≥ 2 charm or charmonium: three-body with two D/D\* and one
  K\* → θ family (`n2_theta_direct` if a D± (411, not D\*±) is among the daughters, else `n2_theta_rest`); any
  D_s-family → `n2_ds_excl`; else `n2_excl`; one charm → `n1_excl`; else `charmless_excl`. Measured rows:
  `meas_<how>`, how ∈ {exact, product, node, nonres, isospin, external}; BF 0 → `meas_zero_bf`.
- Special assignments: b → u W(→ cs̄) lines in N₁ by content; B⁰ → D_sD_s in the D_s class; D_s(\*)Kℓν (B⁺ only,
  0.03 %) at fixed PDG c; X_uℓν (0.37 %), charmless τ and X_s (≈ 0) at weight 1, not under the slope a.
- **Flavor-ambiguous final states** (user, 2026-11-30, DONE): 515 neutral final states are listed in the same order
  in both blocks; 6 have different c (ρ⁻b₁⁺/ρ⁺b₁⁻ 1810, 1811 / 3620, 3621; π∓K±K̄⁰ 1075, 1076 / 2885, 2886;
  K∓K\*⁰π± 1215, 1217 / 3025, 3027; all charmless, BF ~ 10⁻⁶, none in the tables). Rule: BF-weighted mean
  (BF_B c_B + BF_B̄ c_B̄)/(BF_B + BF_B̄), σ likewise; class and toy rule of the B⁰ row.

### 4.3 PYTHIA decays (M1, M2-a; record: DECISIONS_LOG.md, M1-a, M2-a)

- Semileptonic → `py_sl` (should not occur). ≥ 2 open charm or a charmonium → N₂ (`n2_ds_py` with a D_s-family
  particle, else `n2_py`). Exactly one open-charm hadron: a D or D\* → ε rule, "same" = charm meson of the
  spectator's isospin (charged D/D\* for a neutral B, neutral for a charged B, whatever the signs; the
  upper-vertex D of b → ucs̄ by the same rule) → `n1_py_same` / `n1_py_other`; a D_s or charm baryon →
  `n1_py_rest`; no charm → `charmless_py`.
- **D-side rule** (M2-a, 2026-11-30): a D-side PYTHIA decay whose stored (full or truncated) 7-slot list holds no
  charm lost it beyond slot 7 → `n1_py_rest` (N₁ × slope, no ε) instead of `charmless_py`. In truth 669 B⁰
  (0.129 %) and 221 B⁺ decays have their only charm beyond slot 7; 0.11-0.12 % of the comb D-side yield.
- **Truncated lists:** 7 stored slots are full or truncated for 5.0 % of the yield, all PYTHIA (the longest
  exclusive line has 6 daughters). Classified by stored content and flagged; N₁ → N₂ changes in 2 of 20,503
  truth decays when cut at 7 slots (≤ 0.055 % of any table).
- **Unknown neutral flavor:** exclusive 0.33 % of the yield (57 modes; B⁰ and B̄⁰ rows have the same c for all);
  PYTHIA neutral decays never carry a flavor (42 % of the neutral yield), which ε does not need.
- Output columns per side: `m_class`, `m_row` (−1 for PYTHIA), `m_c`, `m_sigma_c`, `m_param`, `m_draw`,
  `gen_class`, `list_state`, `b_flavor`, `n_charm`, `n_charmonium`, `flavor_ambiguous`, `n_body`.
- `list_state`: the ntuples store the first 7 daughters of each B; a list is "full" when all 7 slots are filled
  and "truncated" when daughters are certainly missing (`list_state > 0` for either); charm counts and `n_body`
  are then lower bounds.
- `m_draw` (how σ_c enters the toys, section 5.5): `yes` (σ_c drawn), `inputs` (node remainder recomputed from
  its drawn inputs), `ratio` (τ line: R and partner drawn as separate sources; for a broad partner only R), `no`.
  A `yes` row without a finite σ_c > 0 becomes `no`.

### 4.4 What the generator produces (generator truth and decay file)

Unmeasured hadronic exclusive lines (decay file, % of B decays; facts 2026-11-19, before the 3.4 externals):

| | B⁰ | B⁺ |
|---|---|---|
| all class none (of which "unmeasured" flag) | 8.14 (0.26) | 7.96 (0.22) |
| limit class, separately | 0.25 | 0.64 |
| two open-charm hadrons | 6.71 | 6.68 |
| – D(\*)D̄(\*)K\* (664-677; 4221-4234) | 2.75 | 2.75 |
| – D_s(\*)D(\*)π(π) (629-638; 4189-4198) | 2.58 | 2.57 |
| – D\*\*D_s(\*) (623-628; 4182-4187) | 1.36 | 1.36 |
| one open-charm hadron, class none only (D\*\*ρ 0.33 / 0.29; B⁺ includes the vetoed line 4349, 0.15) | 0.67 | 0.49 |
| charmonium | 0.50 | 0.56 |
| charmless | 0.26 | 0.23 |

Of these, D\*\*D_s(\*) and the three-body D_s(\*)Dπ (lines 629-632, 4189-4192) left N₂ in 3.4 with LHCb-based
external c (family c ≈ 0.6 ± 0.1 and ≈ 0.2); D_s(\*)Dππ (633-638, 4193-4198) stays in N₂ (D_s class), the
D(\*)D̄(\*)K\* family stays in N₂ under θ. Derivation of the externals: `DECAY_TABLE_AND_PDG.md`.

PYTHIA lines (quark level; B⁰ lines 2134-2158, B⁺ 5503-5523):

| | B⁰ | B⁺ |
|---|---|---|
| all PYTHIA | 48.32 | 43.34 |
| one charm, mesonic (b̄ → c̄ud̄, c̄us̄) | 34.94 | 31.03 |
| one charm, diquark (Λ̄_c, Ξ̄_c) | 4.08 | 3.81 |
| b̄ → c̄cs̄ (2147; 5512) | 7.19 | 6.71 |
| b̄ → c̄cd̄ (2148; 5513) | 0.58 | 0.36 |
| b̄ → ūcs̄ (2150; 5515) | 0.39 | 0.36 |
| charmless | 1.53 | 1.42 |

- In truth, an upper-vertex charm quark of PYTHIA ends as D_s 0.201 / 0.203, D⁰ + D⁺ 0.685 / 0.672, Λ_c
  0.012 / 0.011, charmonium 0.101 / 0.114 (B⁰ / B⁺).
- **PYTHIA makes no D\*\*** in generic B decays: the "Control of L=1 mesons" settings PARJ(14)-PARJ(17) = 0.05 are
  commented out (decay-file lines 291-295), so PYTHIA uses its default without L = 1 mesons. The lower-vertex
  charm is a D or D\* with V/(P+V) = 0.455 / 0.458. This is the basis of ε (section 6.4).
- Like for like (b → cc̄s including charmonium), the unmeasured exclusive and the PYTHIA parts are about equal:
  7.24 vs 7.19 % (B⁰), 7.30 vs 6.71 % (B⁺).

## 5. The event weight and the per-line corrections c

*Context.* Most of what is wrong in the generator is known: PDG measures many exclusive rates. Those
corrections enter as fixed weights; the parameters of section 6 act on top. This section gives the weight
formula, how c enters and how its uncertainty is handled. The derivation of each c (PDG matching, nodes,
isospin, exceptions file): `DECAY_TABLE_AND_PDG.md`; the toys and eigen-NPs: `BBBAR_FIT.md`.

### 5.1 The weight of an event

    w_B = c_line × f_class(parameters)          (c_line = 1 for PYTHIA decays)
    w_event = w_B(D side) × w_B(ℓ side) × w_D1   (comb)
    w_event = w_B × w_D1                          (hadB and the other one-B components of section 1.3)

f_class is the class factor of the classes table (big picture). w_D1 is the D₁(2420) factor of section 6.8,
applied once per event from the truth of the candidate D's mother and grandmother. "Rate-conserving": section
1.5. At
`neutral_params` (N₁ = N₂ = r_s = 1, all shifts 0) every weight is c; at `start_params` the parameters sit at
their prior centers (N₂ 0.93, θ −0.35, ε 0.2) and N₁ = 1, a = 0.

### 5.2 c as nominal weights (4.1, AGREED 2026-11-24, DONE; record: DECISIONS_LOG.md, point 4.1)

- Every c is a **nominal event weight** in every sample (CC-comb, WC-comb, WC-tight, SR); c = BF_PDG / BF_MC
  per exclusive line, 1 if unmeasured. Reason: the nominal c move the yield by ≈ 10 % and the transfers by
  ≈ 1 % (all c of pieces 2-3, 2026-11-24: yield −10.3 / −9.6 / −11.5 % in CC-comb / SR / WC-comb, transfer
  CC-comb → SR +0.7 %, → WC-comb −1.2 %), so they must be applied (all four Belle II notes read do).
- c covers exclusive lines (exact, product, node, isospin, external, override, τ ratio, and the conventions
  below), semileptonic lines included; it does **not** cover the N₁/N₂ class parameters, PYTHIA, X_uℓν, D decays
  or resonance sub-decays (the D₁ table is the one exception, section 6.8).
- Conventions (3.3): every hadronic line without a measurement has c = 1 ± 1; a limit line above its own limit
  c = limit/2 ± limit/2; vetoed lines c = 0. Kinds of c: section 2.1; row counts per kind and the hand
  corrections (`Samples/dec/pdg_exceptions.json`): `DECAY_TABLE_AND_PDG.md`.
- c corrects rates, not shapes; totals above PDG are kept by decision (`DECAY_TABLE_AND_PDG.md`).

### 5.3 Nominal semileptonic rates (4.6, 4.7, DONE 2026-11-26; record: DECISIONS_LOG.md, points 4.6, 4.7)

The SL classes start from the Belle II recipe "Correction of BF(B → X_cℓν) in generic MC" (xwiki, HFLAV 2023
table computed by M. Prim; equal to Table 4.4 of the D(\*)ηℓν note), the parameters r_SL and r_bg scale them.
Per light lepton, % of B decays.

| Class | Decay file B⁰ | 2022 recipe (R(X) note) | HFLAV 2023 (R(D\*) note) | Ours B⁰ (current c; xwiki values) | Ours B⁺ | Parameter |
|---|---|---|---|---|---|---|
| D ℓν | 2.14 | 2.24 ± 0.07 | 2.11 ± 0.05 | 2.11 | 2.270 | r_SL |
| D\* ℓν | 5.11 | 5.11 ± 0.11 | 4.90 ± 0.11 | 4.90 | 5.272 | r_SL |
| D₁ ℓν | 0.704 | 0.62 ± 0.10 | 0.59 ± 0.10 | 0.585 | 0.630 | r_SL |
| D₂\* ℓν | 0.347 | 0.27 ± 0.03 | 0.299 ± 0.027 | 0.296 | 0.318 | r_SL |
| D₁′ ℓν | 0.401 | 0.39 ± 0.08 | 0.26 ± 0.04 | 0.258 | 0.278 | r_bg |
| D₀\* ℓν | 0.362 | 0.39 ± 0.07 | 0.12 | 0.08 ± 0.10 | 0.08 ± 0.10 | r_bg |
| non-resonant D(\*)πℓν | 0.276 | – | – | 0 (masked) | 0 (masked) | r_bg, ν_nonres |
| Dππℓν | 0.049 | 0.06 ± 0.09 | 0.07 ± 0.08 | 0.07 | 0.07 | r_bg |
| D\*ππℓν | 0.245 | 0.20 ± 0.10 | 0.20 ± 0.10 | 0.20 | 0.22 | r_bg |
| Dηℓν + D\*ηℓν | 0.434 | 0.82 (100 %) | 1.72 (22 %) | 0.88 + 0.88 (100 %) | 0.92 + 0.92 | r_bg |
| D_s(\*)Kℓν | – | – | – | PDG c | PDG c | none |
| **sum** | **10.07** | 10.10 | 10.27 | **10.26** | **11.04** | xwiki 10.27 / 11.05 |

- **D(\*)ℓν** (4.6 d2): B⁰ HFLAV isospin-combined, B⁺ = 1.076 × B⁰ ± 2 %, so B⁰ and B⁺ are fully correlated.
  Reason: PDG's B⁺ D\*⁰ℓν 5.53 ± 0.22 % rests on CLEO and two BaBar results only (χ² 7.0/2, CL 3 %).
- **D\*\*ℓν** (4.6 c2): HFLAV 2023 isospin averages. Reason: PDG per flavor averages overlapping Belle data
  (Belle 2008 with Belle 2023) and breaks isospin (B⁺/B⁰ 1.00 for D₁, 1.36 for D₂\*, 0.69 for D₁′).
- **Gap** (4.7 a): rates of the xwiki table; non-resonant D(\*)πℓν masked (c = 0, as the recipe says); D(\*)η fills
  the rest ("purely a guess", 100 %); D(\*)ππ to the recipe totals keeping the PDG-measured π⁺π⁻ lines; D₀\*ℓν
  aligned to 0.08 %; no τ gap (small and broad; user: simplest first). Gap lines and their c:
  `DECAY_TABLE_AND_PDG.md`. Known tension: the measured Dπℓν totals pull once the non-resonant lines are masked
  (sections 6.11, 9; SLME note).
- **τ lines** (4.6 b1 + b4): D(\*)τν = SM R(D) = 0.296, R(D\*) = 0.254 (HFLAV 2023) × light-lepton c, 15 % prior
  (per-line c: `DECAY_TABLE_AND_PDG.md`). D\*\*τν = R × D\*\*ℓν with
  R = 0.144 (D₁), 0.101 (D₂\*) (theory × LHCb 1.44) ± 30 %, 0.08 (D₀\*), 0.05 (D₁′) ± 50 %; the decay file's 0.66 %
  per flavor becomes 0.133 % (B⁰) / 0.143 % (B⁺) after 4.7 (per-line c: `DECAY_TABLE_AND_PDG.md`, section 7.2).
  Reason: measured τ rates would put the tested R(D) excess into the background.
- **Rule `bkg_model_only`** (user, 2026-11-26): the c of B → Dτν rows (B⁰ → D⁻τ⁺ν, our signal, and its B⁺
  isospin partner) is used in the BBbar model only, never for the signal component of the SR fit.

### 5.4 No unitarity rescaling (4.1 c1)

Generic MC is a fixed number of BB̄ pairs. With all c applied the exclusive lines lose 4.75 % (B⁰) / 5.59 % (B⁺) of
all B decays (after 4.5-4.7); that rate must go to the unmeasured decays. The model does not rescale anything to
restore it: N₁ is free and N₂ has an absolute prior (derived with measured lines after c and PYTHIA at weight 1).
The fitted N₁ is compared with the value that would restore 100 % at the starting values of the code classes:
total B rate 94.48 % (B⁰), 93.73 % (B⁺) → **N₁ = 1.134 / 1.170**. (Rescaling all PYTHIA instead would need
k = 1.10 / 1.13; was 1.114 / 1.138 until 2026-11-27.)

### 5.5 Uncertainty of c: source model and toys (summary; 4.2 AGREED 2026-11-25, M4 DONE 2026-12-02; record: DECISIONS_LOG.md, points 4.1, 4.2, M1-b, M4)

- The σ_c are **not fit parameters**. Keeping them out of the tuning stops measured BFs from acting as shape
  knobs; they add only 0.4-0.8 % to a transfer. Toys of all c go through the linearized tuning into the SR
  prediction and enter the SR prior as a few **eigen-NPs**, shared with the SR templates at B10 (`BBBAR_FIT.md`).
- **Source model (4.2 b):** each c is a linear expression in named sources (one variable per physical BF shared
  by e/μ, conjugates, shared PDG entries and isospin copies; node remainders and LHCb externals recomputed from
  their drawn inputs) plus documented common components (BaBar 2011 D(\*)D̄(\*)K ≈ 6 % per mode, LHCb component
  model, D_s0\* one-sided 20 %, φπ rescaling, D-species sub-decay normalizations, f₊₋/f₀₀ = 1.052 ± 0.031, B⁰/B⁺
  SL correlation 1, the D₁ table). Reason: independent draws give a wrong absolute yield uncertainty; common
  components cancel between samples of similar composition but not between CC-comb and WC-comb.
- **Which σ_c are drawn (M1-b, AGREED 2026-11-30):** drawn: measured hadronic lines (node lines through their
  inputs: the 178 hadronic node rows), r_SL lines, τ lines (R and partner as separate sources), charmless lines (truncated at 0). Not drawn:
  N₁/N₂ lines (their rate is the parameter's), broad D\*\* and all gap lines (carried by r_bg and the gap
  nuisances; the PDG π⁺π⁻ lines included: the exact lines 383/407 and 4015/4042, and the node lines 379/403 and
  4011/4038, which with their conjugates are the 8 semileptonic node rows, by design not drawn), X_uℓν. Reason: no rate drawn
  twice. The overlap of the r_SL prior with the drawn r_SL-line σ_c is revisited at B4.
- **Size** of the c uncertainty on transfers and yields, and its leading sources (M4): `BBBAR_FIT.md`.

## 6. Parameters

*Context.* The parameters correct what no exclusive measurement fixes: rates of unmeasured classes, charge and
composition splits inside a class, the PYTHIA multiplicity, the SL rates and the gap. Each is attached to one
step of the decay chain. For each: definition, formula, prior, the evidence that sets the prior, range, size,
status and record. The M2 weights were AGREED by the user on 2026-11-30 (DONE): each weight keeps its rate where
decided (checked at generator level), constants come from the same 7-slot classification as the ntuples, and
parameters start at their prior centers.

### 6.1 How to read the priors and ranges

- A prior μ ± σ is a penalty ((x − μ)/σ)² added to the fit's −2 ln L: "before looking at our data, outside
  sources put x near μ with uncertainty σ". The fit may go beyond μ ± σ if our data pull hard enough. "Free" = no
  penalty; "fixed" = not fitted. Other prior forms in `prior_penalty`: lognormal ((ln x − ln median)/σ_ln)²
  (∞ for x ≤ 0); half-Gaussian (x/σ)² on [0, upper] (∞ outside); joint Gaussian (N₂, r_s).
- The **fit range** is separate: the region where every event weight is ≥ 0 (M6.7 a1, AGREED and DONE
  2026-12-04), computed by `physical_limits` from the model constants, open bounds moved 10⁻³ inside. How the
  fits use the ranges: `BBBAR_FIT.md`.
- **Expected σ** (Asimov fit on the joint e + μ setup, point M6.3, 2026-12-04) shows where our data constrain beyond the prior; it assumes the model
  describes the shapes (validation: `PART_B_PLAN.md`).

### 6.2 Shared evidence: MC inclusive charm rates vs measurements

Several priors (N₂, r_s, ε) come from inclusive charm rates of B decays (upper / lower vertex and wrong-sign D:
section 2.1). MC = generator truth with the piece-2 c,
before the 3.4 externals (2026-11-20; raw in brackets); multiplicities in %. Generator-truth input: one MC16rd
file each of mixed and charged generic MC (519,890 B⁰ and 408,758 B⁺ decays; section 7).

| Rate | Measured (B⁰; B⁺) | Source (PDG id) | MC B⁰ | MC B⁺ | Pull |
|---|---|---|---|---|---|
| D_s⁺ X, upper vertex | 10.3 +2.1 −1.8; 7.9 +1.4 −1.3 | BaBar 2007 (S042.294, S041.384) | 11.08 (13.23) | 11.04 (13.38) | +0.4; +2.2 |
| D_s± X, B average | 10.6 ± 0.6 (S = 1.7); Belle 2023 11.28 ± 0.43 | S049.113; arXiv:2305.10098 | 12.4 (14.7) avg | | +2.6 vs Belle |
| D_s⁻ X, lower vertex | < 2.6 (paper 1.5 ± 0.8); 1.10 +0.40 −0.32 | S042.295, S041.385 | 1.41 | 1.32 | ok |
| wrong-sign D (D⁰ + D⁺) X | 10.4 ± 1.9; 11.1 ± 0.9 | BaBar 2007 (sums quoted by BaBar 2011) | 11.48 | 11.37 | +0.6; +0.3 |
| D⁺ X, upper vertex | < 3.9 (paper 2.3 ± 1.1); 2.5 ± 0.5 | S042.292, S041.382 | 3.27 | 3.49 | +0.9; +2.0 |
| D± X, B average | 23.3 ± 1.2 (PDG S049.116, mostly CLEO 1997); BaBar 2007 sum ≈ 25.4 ± 1.8 | PDG S049.116 (CLEO 1997, CLEO 1992, ARGUS 1991) | 29.8 (30.9) | | +5.4; +2.4 |
| D⁰ X, B average | 66.63 ± 1.77 | Belle 2023 | 67.1 | | +0.3 |
| Λ_c⁺ X, upper vertex | 1.6 ± 0.9 (paper); 2.1 +0.9 −0.6 | BaBar 2007 | 0.086 | 0.069 | −1.7; −3.4 |
| J/ψ X | 1.094 ± 0.032 | S049.106 | 1.08 | 1.08 | −0.4 |
| ψ(2S) / χ_c1 / χ_c2 X | 0.307 / 0.355 / 0.100 | S049.124, S049.170 | 0.24 / 0.23 / 0.06 (avg) | | −3.2 / −4.6 / −2.5 |
| n_c (charmonium counts 2) | 1.19 ± 0.06; 1.20 ± 0.06 | S042.300, S041.390 | 1.18 | 1.18 | ok |
| 22 D(\*)D̄(\*)K modes | BaBar 2011 sums (values: `DECAY_TABLE_AND_PDG.md`, section 9) | BaBar 2011 (S042.270, S041.340) | | | closes after piece 2 |

D± X and D⁰ X B averages: weighted with f₀₀ = 0.4861 (PDG M047R12), piece-2 c.

Reading: upper-vertex charm is **wrongly composed, not uniformly too large**: too much D_s, too little
non-strange D. A single N₂ cannot fix a wrong D_s/D composition, hence r_s. The 22-mode sum constrains only
measured lines. After the 3.4 externals (N₂ = r_s = 1): D_s X 11.00 % (average), D_s⁺ X 9.62 / 9.65 %, wrong-sign D
unchanged.

### 6.3 N₁: unmeasured single charm (3.3, 4.1 c1, M2-g; DONE; record: DECISIONS_LOG.md, points 3.3, 4.1, M2-g)

- **Definition.** One factor for all hadronic B decays with a single charm quark and no measurement: unmeasured
  exclusive lines (`n1_excl`, weight N₁ c, c = 1 or a half-limit value such as 0.188 on line 4319) and all PYTHIA
  single-charm decays (`n1_py_*`, weight N₁ × ε factor × slope). Generator size: PYTHIA decays with one charm hadron 40.3 % (B⁰)
  / 36.2 % (B⁺) of B decays (generator truth, hadron content: the classes `n1_py_*`), unmeasured single-charm
  exclusive 0.81 / 0.90 % at the decay-file BF (classes none + limit, vetoed lines out; 0.81 / 0.60 % with c, line
  4319 at c = 0.188). The PYTHIA number counts hadrons in truth, so it differs from the quark-level sum of
  the mesonic and diquark one-charm lines of section 4.4 (39.02 / 34.84 %); e.g. b → ucs̄ decays with one D count
  here. The largest
  class of the B that makes the D (about 37 % in CC-comb, table 2).
- **Prior: free, start 1**, one N₁ for B⁰ and B⁺ (two per flavor rejected, M2-g). Reason: no inclusive
  measurement pins this remainder better than our data.
- **Check:** the fitted value is compared with the unitarity value of section 5.4.
- **Range** > 0. **Expected σ** 0.031. **Leverage:** section 3.4. N₁ and a are degenerate on totals
  only; the bins separate them.

### 6.4 ε: isospin split of PYTHIA single charm (3.5, 4.3, M2-a; DONE; record: DECISIONS_LOG.md, points 3.5, 4.3, M2-a)

- **Why.** PYTHIA makes no D\*\* (section 4.4), so the c quark always pairs with the spectator quark: a B̄⁰ gives a
  D⁺ or D\*⁺ ("same" isospin as the spectator), almost never a D⁰. In nature part of these decays goes through
  D\*\* → D(\*)π, which swaps the isospin in 2/3 of decays and feeds the "other" D. Our analysis reconstructs D⁺,
  and these decays are 30-40 % of the comb D side.
- **Definition (AGREED).** PYTHIA hadronic decays with exactly one charm hadron that is a D or D\* among the B
  daughters (D_s and charm baryons excluded; `n1_py_rest`). Weights w_same = 1 − ε, w_other = 1 + ε R, both ×
  N₁ × slope, with R = N_same / N_other at generator level, so the PYTHIA single-charm rate of each flavor stays
  at N₁. R = **5.8504 (B⁰), 7.1885 (B⁺)**, computed in code with the M1 7-slot rule, which also classifies the
  upper-vertex D of b → ucs̄ (lines 2150, 5515). The record's 6.0 / 7.5 counted first-generation lower-vertex
  charm only and would add +0.156 / +0.246 % of B decays at ε = 0.2. One ε for both flavors.
- **Truth facts (4.3; first-generation lower-vertex counting, which gives the superseded R = 6.0 / 7.5):** of the
  PYTHIA decays with one charm hadron (section 6.3), "same" 75.1 / 77.9 %, "other" 12.5 / 10.4 %, D_s / charm
  baryon / none at the lower vertex 2.2 / 7.6 / 2.6 % (B⁰), 1.9 / 7.3 / 2.5 % (B⁺).
- **Evidence for the prior 0.2 ± 0.2.** Lower-vertex rates with current c (truth) vs BaBar 2007 (hep-ex/0606026,
  the only per-flavor measurement): B⁰ D± X 46.64 % vs 36.9 ± 3.3, D⁰ X 38.39 % vs 47.4 ± 2.8; B⁺ D± X 6.67 % vs
  9.9 ± 1.2, D⁰ X 77.64 % vs 79 ± 4. Each 0.1 of ε moves 2.1 (B⁰) / 1.9 (B⁺) points of lower-vertex D± X. The ε
  that matches BaBar: B⁰ 0.465 ± 0.158 (D±), 0.45 ± 0.14 (D⁰); B⁺ 0.172 ± 0.064 (D±), −0.07 ± 0.20 (D⁰): the
  flavors disagree by ≈ 2σ, and BaBar's D⁰ + D̄⁰ total is 1.6σ above Belle 2023's 66.63 ± 1.77 % (which MC
  matches: 66.6 % with current c), so part of the B⁰ value may be BaBar's own. The D± X average points the same way in two experiments
  (MC 29.5 % with current c, 29.8 % with piece-2 c, vs PDG 23.3 ± 1.2 % (S049.116, mostly CLEO 1997), BaBar ≈
  25.4 ± 1.8 %). If missing D\*\* are the cause, ε ≈ 2/3 × the D\*\*
  share of lower-vertex charm (≈ 15-25 % by analogy with SL decays) ≈ 0.10-0.17; with the D₁ decay table of 4.5
  (D₁ swaps isospin in ≈ 0.53 of decays) ≈ 0.08-0.15. Hence a wide prior that covers mechanism and BaBar.
- **Decision (4.3 a, 2026-11-25):** one common ε = 0.2 ± 0.2, start 0.2. Reason: the missing-D\*\* mechanism is
  isospin symmetric; a separate ε_B⁰ would be fixed by its prior alone (N₁ absorbs it in a D⁺ sample), while a
  common ε is constrained by WC-comb through B⁺ → D⁻X (7.5 % of WC-comb); BaBar's flavor difference is not imposed.
  Per-flavor ε is a validation cross-check (section 9).
- **No double counting with k_d1:** PYTHIA decays have no D\*\* in truth, so the D₁ weight never acts on them; ε
  never acts on exclusive D\*\* lines.
- **Range** (−0.138, 0.999) (1 − ε ≥ 0, 1 + εR ≥ 0). **Expected σ** 0.040. **Size:** section 6.15.
  **Leverage:** section 3.4.

### 6.5 N₂ and r_s: unmeasured b → cc̄s(d) and its D_s part (3.1, 3.2, 3.4, M2; DONE; record: DECISIONS_LOG.md, points 3.1, 3.2, M5.3)

- **Definition.** N₂ scales the unmeasured b → cc̄s(d) decays (two open-charm hadrons or a charmonium among the
  daughters; unmeasured exclusive lines `n2_excl`, `n2_theta_*`, `n2_ds_excl` and PYTHIA `n2_py`, `n2_ds_py`).
  r_s scales the D_s class on top (weight N₂ r_s). Since 3.4 the D_s class holds the D_s(\*)Dππ lines and PYTHIA's
  D_s: 3.00 / 2.85 % of B⁰ / B⁺ decays.
- **Why two numbers.** Two measurements constrain different combinations: the wrong-sign D rate (a B̄ giving a
  D̄⁰ or D⁻, whose c̄ comes from W⁻ → c̄s) fixes N₂; the inclusive D_s X rate fixes N₂ × r_s (section 6.2: the
  MC has too much D_s and too little non-strange upper-vertex charm). Option (e) of 3.1: one N₂ for exclusive and
  PYTHIA alike plus one constrained composition parameter.
- **Equations** (per flavor, upper-vertex rates): D_s⁺ X = M_s + N₂ r_s (U_s + f_s P); (D⁰ + D⁺) X = M_d + N₂ (U_d +
  f_d P); Λ_c⁺ X = N₂ f_Λ P, with f_s + f_d + f_Λ + f_ψ = 1. M = measured lines after c, U = unmeasured exclusive,
  P = PYTHIA lines with an upper-vertex c quark (8.16 / 7.43 % of B decays); f from generator truth (section 4.4).
  Inputs of 2026-11-19, before the 3.4 externals (%): B⁰ M_s 5.68, U_s 3.97, M_d 3.83, U_d 2.89; B⁺ M_s 5.78,
  U_s 3.96, M_d 4.28, U_d 2.91. Since 3.4 the LHCb D\*\*D_s(\*) and three-body D_s(\*)Dπ lines count as measured:
  M_s = 6.650 % (B⁰) / 6.815 % (B⁺), and U_s is smaller by the same lines; the fit below uses this state.
- **Fit** (`scripts/mc_truth/truth_analysis.py`, N₂ and r_s common to B⁰ and B⁺, five measurements: BaBar 2007
  D_s⁺ X and (D⁰ + D⁺) X per flavor, plus one D_s X average; after the 3.4 externals):

  | D_s X input | N₂ | r_s | ρ | χ² (dof) |
  |---|---|---|---|---|
  | Belle 2023 11.28 ± 0.43 | 0.93 ± 0.13 | 1.13 ± 0.21 | −0.75 | 2.1 (3) |
  | PDG average 10.6 ± 0.6 | 0.94 ± 0.13 | 0.90 ± 0.22 | −0.58 | 1.5 (3) |
  | PDG average, scale factor | 0.94 ± 0.13 | 0.87 ± 0.29 | −0.44 | 1.4 (3) |
  | BaBar 2007 only | 0.94 ± 0.13 | 0.75 ± 0.45 | −0.30 | 1.3 (2) |

- **Prior (AGREED 2026-11-20):** correlated Gaussian N₂ = 0.93 ± 0.13, r_s = 1.00 ± 0.25, ρ = −0.6; start at the
  centers. Reason: N₂ is stable over the inputs; r_s depends on the D_s X input (0.75-1.13), which the width covers;
  the correlation is physical (shared inputs). Was N₂ = 0.94 ± 0.12, r_s = 0.80 ± 0.15, ρ = −0.8 before the 3.4
  externals (same day). The prior is absolute (no unitarity rescaling, section 5.4).
- **r_s and the LHCb externals (M5.3 a, 2026-12-02):** through the D_s X constraint r_s is anti-correlated with
  the 20 LHCb external c (σ(r_s) ≈ 0.07 from them, ρ ≈ −0.3); how this enters the toys: `BBBAR_FIT.md`.
- **Why the D_s class can be separated** (raw MC, 2026-11-19): D_s class / DD̄ class on the comb D side 0.32
  (CC-comb), 0.22 (SR), 0.73 (WC-comb); in the D_s class the upper-vertex charm is the D_s, so its D⁺ is
  lower-vertex, like single charm. The leverage exists only in a joint CC-comb + WC-comb fit. Cost of not
  separating (D_s × 0.8, DD̄ × 1.2, one factor fitted in CC-comb): SR misses ≈ −0.8 % of the comb D-side yield and
  +0.5 % of hadB.
- **Range** > 0 each. **Expected σ** N₂ 0.068, r_s 0.19. **Size:** the N₂ prior alone (± 13 % on
  ≈ 1/3 of the yield) moves the yield by ≈ ± 4-5 %, several times all σ_c. **Leverage:** section 3.4.

### 6.6 θ: composition of the D(\*)D̄(\*)K\* family (4.4, M2-b; DONE; record: DECISIONS_LOG.md, points 4.4, M2-b)

- **Why.** Inside N₂ the decay file has 12 unmeasured D(\*)D̄(\*)K\* lines per flavor (B⁰ 664-677, B⁺ 4221-4234 and
  conjugates; 2.75 % of B decays) with round BFs 2.5·10⁻³ for DD, D\*D, DD\* and 5·10⁻³ for D\*D\* (pattern
  1:1:1:2), a fifth of that for the color-suppressed neutral pairs. N₂ scales their total; it cannot change
  their composition. For a D⁺ sample the composition matters: a line with a D± among the B daughters gives a D⁺
  directly; per unit BF it gives ≈ 3× the yield of a D\*±-only line and 28× a neutral-only line. The family is
  11.3 / 11.6 / 6.5 % of the CC-comb / SR / WC-comb yield, the direct-D± lines 8.0 / 8.4 / 4.5 %.
- **Definition.** Direct lines (a D±, PDG 411, among the B daughters): 664, 666, 669, 670, 671 (B⁰), 4221, 4222,
  4231, 4232, 4233 (B⁺): 10 rows; the other 14 rows are "rest". Weights (all c = 1, × N₂): w_direct = 1 + θ,
  w_rest = 1 − θ S_d / S_r, S = Σ BF·c per signed mother: S_d / S_r = 0.833 (B⁰, 12.5 / 15.0 ·10⁻³), 0.310 (B⁺,
  6.5 / 21.0 ·10⁻³). Rate-conserving per flavor: the family total stays with N₂. One θ for B⁰ and B⁺.
- **Evidence for the prior −0.35 ± 0.35.** Nothing is measured for D(\*)D̄(\*)K\*. A symmetry estimate,
  B(K\* line) = R × B(measured D(\*)D̄(\*)K mode with the same D charges) × phase-space factor with R = 0.8 ± 0.4,
  leaves the absolute level uncertain by a factor 3 (family 0.9-2.9 % depending on the phase-space factor), but
  the composition pattern is robust: the measured D(\*)D̄(\*)K modes go ≈ 1:3:5:10 (DD : D\*D : DD\* : D\*D\*), so the
  DD lines are over-produced in the file (c ≈ half the family average) and D\*D\* under-produced. The center
  −0.35 moves ≈ 30-35 % of the direct lines' rate to the others; the decay file (θ = 0) sits at 1σ. The LHCb
  m(K⁺π⁻) plot in arXiv:2007.04280 suggests R ≈ 1.3 ± 0.7; an LHCb thesis with 11 such BFs (Bernstein 2022) could
  not be read.
- **Decision (4.4 b, 2026-11-25):** one rate-conserving θ on the direct-D± share. Reason: the direction follows
  from every variant of the estimate; θ acts on the only axis that moves our transfers (CC-comb → WC-comb by up
  to ≈ 1.5 %); the family normalization is degenerate with N₂ (no separate normalization); neutral pairs and
  color-suppressed lines do not matter (0.2 %). Closure channels are checks, not constraints (section 9).
- **Range** (−0.999, 1.199). **Expected σ** 0.18. **Size** (M2): yield section 6.15; transfers with a
  common normalization free −0.17 % (→ SR) / +1.0 % (→ WC-comb), with N₂ free −0.09 / +0.36 %. **Leverage:**
  section 3.4.

### 6.7 a: multiplicity slope of PYTHIA decays (M2-f; DONE; record: DECISIONS_LOG.md, M2-f, design topic 2)

- **Why.** The old fit's pattern (unmeasured 2- and 4-body at 0, 5+-body low) reads as PYTHIA decays with too
  many, too soft particles (section 1.2). A smooth slope in the multiplicity replaces free n-body weights.
- **Definition.** Every PYTHIA decay (single charm, cc̄ and charmless cells: `n1_py_same`, `n1_py_other`,
  `n1_py_rest`, `n2_py`, `n2_ds_py`, `charmless_py`) gets s_a = exp(a n) / ⟨exp(a n)⟩, n = number of stored
  daughters (PHOTOS photons removed, at most 7 slots), ⟨…⟩ = generator average over the same (|B|, PYTHIA
  cell); counts in `Samples/dec/bbbar_model_norms.json`; computed as exp(a n − log⟨exp(a n)⟩) in log space, finite
  for any a (slope-norm, 2026-12-13). The average keeps each cell's rate, so a only changes
  the shape: a > 0 favors many-body decays (softer D and lepton).
- **Evidence for the normalization.** The design's exp(a(n − n̄)) defined neither n nor n̄; truth mean n of
  PYTHIA is 4.75 (4.68 in 7 slots), n > 7 for 4.7 / 5.0 %; exp(a(n − n̄)) is not rate-conserving (+1.7 to +2.2 % of
  all B decays at |a| = 0.2) and with a per-flavor n̄ moves rate between cells (a = +0.2: N₂ −12 %, N₁ rest −18 %,
  N₁ other +15 %).
- **Prior: free, start 0**; one a for all cells (whether single and double charm share it: section 10). No
  physical limit (weights stay positive). **Expected σ** 0.033. **Leverage:** section 3.4.

### 6.8 k_d1: the D₁(2420) decay table (3.7, 4.5, M2-c; DONE; record: DECISIONS_LOG.md, points 3.7, 4.5, M2-c)

- **Why.** A line c corrects the rate B → daughters; it cannot correct how a daughter resonance decays
  afterwards. D₁ → Dππ gives a D± directly, D₁ → D\*π only through D\*± → D±X (B(D\*⁺ → D⁺X) = 0.323). The decay
  file (D₁⁺ lines 9621-9627, D₁⁰ 9632-9638) has D\*π 59.91 %, Dππ 40.09 % (neutral-pion modes by isospin). D₁(2420)
  is the only excited charm state with a measured decay-table inconsistency (D₂\*, D₁′, D₀\*, D_s1, D_s0\*, D_s2\*
  and D\* checked, 2026-11-26).
- **Evidence.** The measured Dππ/D\*π ratios (Belle 2023, LHCb 2011) average 0.83 ± 0.11 of the file's ratio,
  and the PDG products agree (values: `DECAY_TABLE_AND_PDG.md`, section 8.3; the file's D₁ table: its section
  2.4). → B(D₁ → D\*π) = 0.6429 (D\*⁺π⁻ 0.4286), B(D₁ → Dππ) =
  0.357, file isospin pattern kept.
- **Definition.** Event factor through the candidate D's chain (every event the model weights, section 1.3;
  once per event): × w₃ if
  |`D_genMotherPDG`| ∈ {10413, 10423} (D from D₁ → Dππ); × w₂ if |`D_genMotherPDG`| = 413 and |`D_genGMPDG`| ∈
  {10413, 10423} (D from a D\*± from D₁ → D\*π); else 1. w₂ = 0.6429/0.5991 + 0.046 k_d1 = **1.0731** + 0.046 k_d1;
  w₃ = (1 − 0.5991 w₂)/0.4009 = **0.8908** at k_d1 = 0 (rate exact; σ(w₃) = 0.069 by conservation, was 0.076 in
  the 4.5 record). Prior 0 ± 1 on the one nuisance k_d1. It applies to every D₁(2420) decay, including D₁τν
  (420, 4058) and D₁ρ (740, 4319); at B10 also to the SR D\*\*ℓν template.
- **Consistency.** The product c of the D₁ lines were recomputed with the corrected table (4.5, DONE 2026-11-26),
  and the HFLAV D₁ℓν override and the D₁D_s externals use 0.4286 / 0.429; without the event weight their D\*π
  branch would be generated 7 % short. The weight's uncertainty is one toy source shared by the event weight and
  the c of affected lines.
- **Size:** D⁺ per D₁ decay 0.351 → 0.324 (D₁⁺), 0.244 → 0.240 (D₁⁰); yield section 6.15, transfers ≈ 0.01 %. The
  ℓ-side D₁ℓν decays (1.5-4.5 % of the yield) are not affected, because the reconstructed D does not come from
  them; this is why the factor follows the candidate D's chain. **Range** (−23.3, 12.96) (w₂, w₃ ≥ 0). **Expected σ** 0.99 (no power: prior only).

### 6.9 r_SL: exclusive semileptonic rates (4.6 a2, M2-d; DONE; record: DECISIONS_LOG.md, points 4.6, M2-d)

- **Definition.** Scale of B → D, D\*, D₁, D₂\* ℓν (`sl_rsl`) and of their τν partners (`sl_tau_rsl`, same factor),
  common to B⁰ and B⁺. Not rate-conserving.
- **Prior 1.00 ± 0.05.** Evidence: the measured exclusive rates (HFLAV 2023, table of section 5.3) are known to a
  few %, D\*ℓν to 2.2 %.
- **Why separate from broad D\*\* and gap.** With one common r_SL refitted in CC-comb, +1σ on each component leaves
  in the SR: B⁰ gap (100 %) −0.80 %, B⁰ broad D\*\* (50 %) −0.22 %, D(\*)τν (10 %) +0.10 % each, the rest ≤ 0.08 %;
  D, D\* and narrow D\*\* move together, while broad D\*\* and gap have a different transfer (SR/CC-comb 0.63, 0.71
  vs 0.90 for light-lepton b → c). Options: one r_SL, two (chosen), one per component.
- **Range** > 0. **Expected σ** 0.0096 (shapes constrain it well beyond the prior). **Size:** section 6.15.
  **Leverage:** section 3.4. Prior or free: step B4.

### 6.10 r_bg (r_broad+gap): broad D\*\* and gap rates (4.6 a2, 4.7 b, M2-d; DONE; record: DECISIONS_LOG.md, points 4.6, 4.7, M2-d)

- **Definition.** Scale of the broad D\*\* (D₀\*, D₁′) ℓν and τν (`sl_broad`, `sl_tau_broad`) and of the gap modes,
  the part of B → X_cℓν not covered by the exclusive lines (D(\*)ηℓν, D(\*)ππℓν, non-resonant D(\*)πℓν), common to
  B⁰ and B⁺. The gap is ≈ 2 % of B decays per flavor; the MC had 0.98 % (B⁰) / 1.09 % (B⁺, including
  D_sKℓν) with the c in place before point 4.7 (the decay file itself has 1.00 % for
  B⁰).
- **Prior: lognormal, median 1, σ_ln = ln 1.86 = 0.621** (a factor 1.86 at 1σ; the record writes "1.0 ± 0.86
  lognormal"). Evidence: the recipe gives the gap 100 % uncertainty ("purely a guess"; SLME MC16rd D(\*)η 0.88 ±
  0.88 %); 0.86 = 100 % × gap / (broad + gap) (0.857). Lognormal because the rate is poorly known and must stay
  positive; median 1 keeps the central value (a mean-1 reading would move it to 0.76). Other hints: R(X)
  data pull the gap down by ≈ 10 %; R(D(\*)) fits see little D(\*)ηℓν; the D(\*)ηℓν analysis expects limits of
  7-8·10⁻⁴ per mode against the ≈ 0.9 % per mode assumed (0.86 % in the R(D\*) note,
  0.88 % in the xwiki table).
- **Range** > 0. **Expected σ** 0.045. **Size:** section 6.15. **Leverage:** section 3.4. A common gap change refitted in CC-comb leaves 0 in the SR; left to its prior,
  each 25 % of gap uncertainty moves CC-comb → SR by 0.57 %.

### 6.11 Gap composition nuisances k_dds, ν_nonres, k_etapipi (4.7 c, M2-e; DONE; record: DECISIONS_LOG.md, points 4.7, M2-e, M6.7)

*Why.* r_bg refitted in CC-comb absorbs a common gap change, but not changes of the gap's composition, which
the data and the recipe leave open: D vs D\* type −0.17 % (SR) / +0.58 % (WC-comb) residual for 50 %; non-resonant
D(\*)π 0 → measured remainder +0.14 / +0.41 %; η vs ππ (50 % moved) −0.07 / +0.24 %. Each nuisance reshuffles
the gap without changing its total per flavor and lepton; all are multiplied by r_bg. Combined as g_D/D\* ×
(c + ν term + η/ππ term), where g_D/D\* is the k_dds factor below and the two terms are the ν_nonres and
k_etapipi shifts; each is rate-conserving alone, the product to second order. Gap σ_c are not drawn in
the toys (section 5.5).

- **k_dds (D vs D\*).** D-type gap lines × (1 + 0.5 k_dds), D\*-type × (1 − 0.5 k_dds S_D/S_D\*), S = Σ BF·c of the
  gap rows of that type. Prior 0 ± 1 (± 50 % at k = ±1). Range (−1.999, 2.273). Expected σ 0.19. Size: section 6.15.
- **ν_nonres (non-resonant D(\*)πℓν).** The masked non-resonant lines (c = 0) get ν × the node remainder
  (measured D(\*)πℓν node minus its resonant lines; the charged-pion line the full remainder, the π⁰ line half),
  the moved rate taken from the D(\*)η lines. Remainders per light lepton: S042.311 0.1924 % (B⁰ D), S042.312
  0.0422 % (B⁰ D\*), S041.418 0.2012 % (B⁺ D), S041.419 0.0016 % (B⁺ D\*). Prior half-Gaussian σ 1 on [0, 1],
  nominal 0. Evidence for 0: the generic-MC recommendation ("no room" for non-resonant Dπ). Evidence for the
  range: the SLME reply (2026-11-30; `docs/SLME_NONRESONANT_DPILNU_NOTE.md`): from HFLAV 2023 (PRD 113, 012008),
  inclusive Dπℓν 0.577 ± 0.022 %, D\*πℓν 0.837 ± 0.031 %, resonant 0.320 ± 0.281 % and 0.810 ± 0.027 % → residuals
  Dπ 0.26 ± 0.28 %, D\*π 0.03 ± 0.04 % (the D₀\* error inflated to 0.19 because Belle and BaBar disagree, χ² 11/1;
  with the HFLAV error 0.26 ± 0.04, 5.7σ). Our remainders × 3/2 are 0.29 % (B⁰) and 0.30 % (B⁺) for Dπ, so ν = 1
  ≈ 1σ of their residual; the 0.26 vs 0.30 difference is the D₀\* rate (0.126 % in the reply, 0.08 % in the
  recipe and our model). Size: section 6.15. How the fits treat ν_nonres: `BBBAR_FIT.md`.
- **k_etapipi (η vs ππ).** 0.5 k of the η rate is moved to the ππ lines, spread by BF_MC (η rows −0.5 c k; ππ rows
  + 0.5 k S_η / ΣBF_MC(ππ)). Prior 0 ± 1 (50 % of η → ππ at k = 1). Range [0,
  1.599]: k < 0 makes the eight c = 0 B⁺ → D⁻π⁺π⁰ℓν / D̄⁰π⁰π⁰ℓν rows (4012, 4013, 4039, 4040 and conjugates 5555,
  5556, 5582, 5583; ≈ 0.02 % of each region) negative, and the η rows turn negative above 2(1 − 0.200 ν_nonres);
  1.6 is safe for every ν_nonres (user, 2026-12-05; was [0, 1.999] from 2026-12-04). The prior stays as decided,
  so only its upper half is used; the alternative for k < 0 is recorded for B4. Expected σ 0.18. Size: section
  6.15.

### 6.12 s_gap: shape of the gap decays (4.7 d, M3; DONE 2026-12-01; record: DECISIONS_LOG.md, points 4.7, M3)

- **Why.** Release 08 has only phase-space gap lines (379-388, 403-412; 4011-4023, 4038-4050; no η or ππ channel in
  the D₀\*, D₁′ tables). The Belle II resonant gap model (B → D₀\*/D₁′ ℓν with LLSW 0.68 −0.2 0.3, D\*\* → D(\*)η or
  D(\*)ππ; decay files 1196708000/01, 1196700001-04 and 12967xxxxx for B⁺) changes the kinematics: at generator
  level (e) mean p\*_ℓ Dη 0.88 → 1.06, D\*η 0.85 → 1.05, Dππ 0.74 → 1.17, D\*ππ 0.71 → 1.15 GeV; leptons above
  1.2 GeV 25 → 39 %, 21 → 40 %, 13 → 49 %, 11 → 47 %; mean p\*_D unchanged for η, +0.18 / +0.21 GeV for ππ; true
  M_X median 3.20 / 3.30 → 2.54 / 2.76 GeV (η), 3.64-3.71 → 2.42-2.46 GeV (ππ). The resonant gap lies just below
  broad D\*\*ℓν, as expected. (Statements of the 4.7 record about M_X peaks and q² were not true-level kinematics;
  corrected 2026-12-01.)
- **Definition.** Each D(\*)η and D(\*)ππ gap B decay (not the non-resonant lines) gets 1 + s_gap (w(p\*) − 1), w =
  generator-level ratio resonant / phase space per (D or D\*, η or ππ, e or μ), in p\*_ℓ = `ell_CMS_p` on the ℓ
  side (primary leptons only, |`ell_genMotherPDG`| ∈ {511, 521}; otherwise factor 1) and p\*_D = `D_CMS_p` on the D
  side. Maps normalized over the full phase space (Σ f_PHSP w = 1), so the gap rate stays with r_bg. s_gap = 0:
  phase space as in the MC; 1: recommended model. One s_gap for η and ππ, B⁰ and B⁺, both sides. Sample mixing as
  in the R(D\*) note (Table 5): Dππ and D\*ππ 50/50 from D₁′ and D₀\*, D\*η from D₁′, Dη from D₀\*.
- **Prior 0 ± 1** (option a, user 2026-12-01). Reason: no
  basf2 generator job needed now; the analyst provides the recommended gap MC later, whose maps replace the toy's.
- **Proxy limits:** true p\* stands for reconstructed p\*; no PHOTOS; D\* unpolarized; B⁺ uses the B⁰ maps; no ROE
  or missing-mass effects of the η/π products. Without the map file the model runs but refuses s_gap ≠ 0; the
  mode tables carry no momenta, so s_gap is evaluable only on the ntuples.
- **Range** (−0.052, 1.145) from the map ratios 0.127 … 19.8 (ππ lepton-momentum tails). Expected σ 0.095 (joint e + μ
  Asimov fit, 2026-12-04, the source of every expected σ in this file). The first M5 run, with e and μ fitted
  separately, quoted one value, 0.13, for e and μ (the record does not split it); if each channel gave about 0.13, the joint fit expects 0.13/√2 = 0.092, close to 0.095. The expected σ exceeds the distance to the
  lower limit, so s_gap may end on its limit;
  kept as computed and flagged until the recommended gap MC replaces the toy maps (user, 2026-12-05). **Size:** at
  s_gap = 1 without p\* selection +0.81 / +0.53 / +1.57 %; after r_bg refitted in CC-comb SR −0.07 %, WC-comb
  +0.17 %; expected effect ≈ 0.1-0.2 % (up to ≈ 0.5 %) depending on p\*_ℓ selection differences.

### 6.13 Fixed parts without a parameter

- Charmless exclusive: measured c, unmeasured 1 ± 1 per line (σ drawn); charmless PYTHIA: weight 1 under the
  slope a (section 4.1). Fallback if the Fisher matrix shows they matter: one loose normalization (≈ ± 50 %).
- Weight 1, no parameter, not under a: X_uℓν, charmless τ, X_s, inclusive hadronic rows; D_s(\*)Kℓν at PDG c.
- Veto: weight 0.

### 6.14 Not parameters of this model

- **Form factors and lineshapes (4.8, AGREED 2026-11-27; record: DECISIONS_LOG.md, point 4.8).** FF (HAMMER:
  BLPRXP for D(\*)ℓν/τν, BLR for D\*\*) and lineshape (MCAmbulance: D₀\*, D₁′) weights belong to *decays*, not to a
  candidate's role: once truth of both B is stored, one global weight set multiplies every SL B decay of the event
  in all regions, set up with the SR HAMMER step (B10). Now: no FF weights for comb (truth missing); estimated
  0.1-0.6 % on transfers (factor 2-3 uncertain), covered by r_SL, r_bg and the kinematic tuning; size checked at
  B4. Reason: the comb lepton comes from the other B's SL decay in 38 / 34 / 76 % of comb (CC-comb / SR / WC-comb),
  so the consistent rule weights every SL decay of the event. Generator models per line and HAMMER targets:
  `REFERENCES.md`; SR to-do: `PART_B_PLAN.md`.
- **p\*_D shape** of PYTHIA decays (AGREED 2026-12-08, B4-pD; record: DECISIONS_LOG.md, B4-pD): a D-side parameter on
  the D-side PYTHIA cells as a function of the reconstructed `D_CMS_p` (true D only); form w = 1 − A exp(−p\*_D / p₀)
  (B4-pD-form; free p\*_D bins as the form cross-check); normalized at generator level per (|B|, PYTHIA cell)
  from the D⁺ `pCMS` of the truth job (B4-pD-norm). **Coded 2026-12-08 (B4-code):** `pd_A` (start 0, no prior,
  fitted) and `pd_p0` (start 0.4 GeV, fixed by default: it is not identifiable at A = 0; `--free-pd-p0`);
  `ModelWeights.side_weight(..., var='pD')` multiplies the cells n1_py_same/other/rest, n2_py, n2_ds_py by
  (1 − A exp(−p/p₀)) / ⟨1 − A exp(−p/p₀)⟩_cell, the mean taken over the generated D± `pCMS` spectrum of the cell
  (`pd_counts` in `Samples/dec/bbbar_model_norms.json`, 10 MeV bins); a cell with fewer than 200 generated D± uses the
  same cell of both |B| (B⁺ n1_py_same: 0, B⁰ n1_py_other: 1, B⁺ n1_py_rest: 17), then all cells. The factor keeps
  the generated D± yield per cell; in decays with two D± (n2_py: 3914 of B⁰, 1827 of B⁺) it conserves the per-decay
  rate only on average, and its product with the slope exp(a n) is normalized separately (no n–p correlation).
  Physical limit A < 1 (w ≥ 0 at every p); no momentum (mode tables) or NaN: factor 1. **Free bins (F3, B4-pD-bins,
  2026-12-09):** pd_f1..pd_f8 on the target's p\*_D edges, factor f_i / Σ_j (generated fraction of the cell in bin j)
  f_j on the same cells, pd_f5 (0.8-1.0 GeV) fixed at 1; used with `--pd-form bins` (pd_A, pd_p0 fixed), otherwise
  all 1. **Power form (a) (B4-pD-shapes, 2026-12-09):** `pd_k`, `pd_lam`: factor p^k exp(−λp) / ⟨...⟩_cell on the
  same cells (k = λ = 0: none; k = 1, λ = 0: the ramp of B4-run2); used with `--pd-form power`. **Physics form (B4-pD-mx, 2026-12-09):** `pd_kt`, `pd_beta`: factor
  p^kt exp(−β m_X²) / ⟨...⟩_cell on the same cells, m_X² = m_B² + m_D² − 2 m_B E_D (E_D from p\*_D) the mass of the
  system X recoiling against the D in B → D X, with the B taken at rest in the CMS (m_B = 5.2795, m_D = 1.86966 GeV;
  the B motion, ≈ 0.34 GeV, smears this mildly and is neglected). kt = threshold (phase-space edge) power, β > 0 = a
  lighter X than PYTHIA (fast D enhanced); kt = β = 0: none; used with `--pd-form mx`, the default since 2026-12-10 (B4-mx-nominal); systematic bins − mx:
  `BBBAR_FIT.md`, 7.3. Coded as exp(kt ln p −
  β (m_X² − m_X²(0))): the constant cancels in the normalization. Since m_X² is linear in E_D, it is the power form
  with E_D in place of p and a physical meaning for the sign. Power and physics factors are evaluated as exp(log shape −
  log⟨shape⟩) (`pd_power_factor`, `pd_mx_factor`; slope-norm, 2026-12-13): finite for any parameter values.
- **Fit normalizations** (fakeD free per region and channel, continuum and fakeTracks with priors): `BBBAR_FIT.md`.

### 6.15 Sizes: first-order yield changes (M2, comb + hadB, % of each region's yield)

| Change | CC-comb | SR | WC-comb |
|---|---|---|---|
| ε = 0.2 (raw MC) | −4.41 | −2.86 | +1.46 |
| ε = 0.2, after N₁ refitted in CC-comb | – | +0.26 | +5.72 |
| θ = −0.35 (raw) | −2.08 | −2.25 | −1.07 |
| r_SL + 0.05 (with c) | +1.83 | +1.80 | +3.40 |
| r_bg × 1.86 | +9.2 | +6.8 | +16.1 |
| k_dds = 1 | +0.58 | +0.61 | +0.40 |
| ν_nonres = 1 | −0.03 | +0.15 | +0.46 |
| k_etapipi = 1 | −0.86 | −0.86 | −1.16 |
| D₁ weights (k_d1 = 0) | −0.06 to −0.08 | −0.06 to −0.08 | −0.06 to −0.08 |

Within their priors the parameters move ≈ 10 % of the yield at first order; a data/MC difference much larger
than that means the model is missing something (step B3, `PART_B_PLAN.md`).

### 6.16 k_pv: P/V share of PYTHIA upper-vertex charm (b6-dplus, CODED 2026-12-21 behind `--pv-up`; record: DECISIONS_LOG.md, b6-dplus, b6-dplus-code)

- **Why.** The V4 gap (CC-comb and WC-comb want different N₁ and r_SL) is matched best by too much upper-vertex D⁺
  in the MC (b6-pairs-run). In PYTHIA b → cc̄s(d) (`n2_py`, decay-file lines 2147-2148, 3957-3958, 5512-5513,
  7055-7056) the charm of the W is a pseudoscalar D 57 % of the time (P/V 1.36 B⁰, 1.34 B⁺); BaBar 2007 (PRD 75,
  072002) measures x/x\* = 0.23 +0.25 −0.19 for the upper-vertex D⁻ X / D\*⁻ X of B⁻.
- **Label.** Column `upv` of the class outputs: in `n2_py` 'P' if the upper-vertex non-strange charm meson among the
  7 stored daughters is a D⁺ or D⁰, 'V' if a D\*⁺ or D\*⁰, '' otherwise (no such meson, or undetermined). Upper =
  the charm (positive codes) of a B, the anticharm of a B̄. B± from the daughter charge; B⁰ from the sign of the net
  strangeness of the daughters (K⁰_S / K⁰_L count 0), else the common type of the two charm mesons. On the truth
  the label is right wherever set; 93 % of B⁰ and all B⁺ decays with an upper D get one.
- **Weight.** N₂ (1 + k_pv) for P, N₂ (1 − k_pv R) for V, N₂ for '', R = N_P / N_V of the labels at generator level
  (1.405 B⁰, 1.339 B⁺; `Samples/dec/bbbar_model_norms.json`, 'pv'), so the cell's rate is kept exactly; the slope a
  and the p\*_D forms are normalized over the k-weighted cell. θ, r_s, N₁, ε are untouched.
- **Prior and range.** Gaussian −0.7 ± 0.3 (x/x\* alone: best at −1, 1σ [−1, −0.30]; inclusive D⁺ share: −0.95,
  [−1, −0.40]; spin counting −0.57). Range (−0.999, 0.711 = 1/R_B⁰ − 0.001).
- **Status.** Off (k_pv = 0, fixed, its prior not counted) unless the tuning runs with `--pv-up` (tag `_kpv`), which
  starts it at −0.7. Expected reach (independent review, first order at −0.7): CC −3.9 %, WC −1.1 %, SR −4.8 %,
  CC − WC −2.8 % against the V4 gap 15.5 %, about 18 % of it. PYTHIA's lower-vertex D of the same decays has the
  same P excess (P/V 1.37 / 1.39); left out for now (the measured prior is for the upper vertex; a both-meson form
  moves CC − WC no more). With the model-size rule, θ and k_pv are the first merge candidate at the trim stage.
- **Result** (b6-dplus-run, 2026-12-21): CC-only −0.11 ± 0.19, WC-only −0.64 ± 0.21, joint −0.56 ± 0.16 (WC and
  joint agree with the prior; the joint deviance falls by 13), but the V4 gap and the N1 / r_SL tension are
  unchanged. Stays behind its flag; a trim-stage question.

### 6.17 k_dpup: free upper-vertex D⁺ factor, a study, not a model parameter (b6-dplus-diag, CODED 2026-12-21 behind `--dplus-up`; record: DECISIONS_LOG.md, b6-dplus-diag)

- **Why.** A one-off diagnostic next to the k_pv rerun (user 2026-12-21): can too much upper-vertex D⁺ close the
  V4 gap at all, and how large must the change be? k_pv is limited by its prior to −15 to −27 % of upper-vertex D⁺.
- **Label.** Per candidate (`bbbar_model.dplus_upper_mask`): the D is a true D± (|D_mcPDG| = 411) from the upper
  vertex of its B, sign(D_mcPDG) · sign(flavour of the D's B) > 0, the flavour as in the pair truth
  (`bbbar_pairs.side_flavor`: D_b_flavor, then the generator mother / grandmother, then the n1 rule); unknown flavour
  = not upper. Needs D_mcPDG, D_b_flavor, D_genMotherPDG, D_genGMPDG and the D side's classes (in the slim tuning
  columns since 2026-12-21; with k_dpup ≠ 0 a missing column stops the weights).
- **Weight.** × (1 + k_dpup) on the labelled candidates of every component whose D side carries the model weight
  (comb, hadB, fakeL, …), any class, as a candidate factor next to the D1 factor. No prior, no rate conservation,
  start 0, range (−0.999, 4).
- **Status.** Off (k_dpup = 0, fixed) unless the tuning runs with `--dplus-up` (tag `_dpup`), allowed only with
  CC-comb among the regions (WC-comb alone: a flat direction). Never in a nominal tuning: 5b, the cut scan, the SR
  templates, `pd_form_shift` and SR weights refuse such a tuning. In V4 it is shared like a model parameter (CC → WC
  uses the CC-only value; WC → CC uses 0).
- **Result** (b6-dplus-run, 2026-12-21): CC-only +0.45 ± 0.16 (more upper-vertex D⁺), joint −0.19 ± 0.06; CC → WC
  worse (+21 % instead of +16 %). Upper-vertex D⁺ is not what splits CC-comb and WC-comb.

## 7. Truth inputs

*Context.* The model can only use what the ntuples and the generator-truth files store; this section lists it
and its limits.

- **Ntuple columns (already read):** daughter lists of the ancestor B of the D and of the lepton
  (`<side>_<511|521>_<i>_daughterPDG`, 7 slots, generator order, unsigned flavor of the B), `D_mcPDG`,
  `D_genMotherPDG`, `D_genGMPDG` (= `genMotherPDG(1)`, `Recon_scripts/2_Reconstruction.py`:226, 249),
  `ell_genMotherPDG`, `ell_CMS_p`, `D_CMS_p`, `B0_isContinuumEvent`. Also kept at load time: `nMC_K_L` (Part C),
  `B0_nROE_Tracks_my_mask`.
- **Generator truth:** `Samples/mc_truth/truth_{mixed,charged}.root` (one official MC16rd file each, experiment 18;
  259,945 and 204,379 events; 519,890 B⁰ and 408,758 B⁺ decays; 12 slots, no kinematics, no D₁ decays; produced by
  `scripts/mc_truth/b_decay_truth_basf2.py`, light-2609-luna). Checks: exclusive fraction 51.65 % (file 51.68 %)
  B⁰, 56.59 % (56.66 %) B⁺; every mode at its BF (χ² = 910 for 789 modes); same-flavor fraction of B⁰ pairs 0.190
  (χ_d ≈ 0.186), so the stored B is the flavor at decay. Analysis `scripts/mc_truth/truth_analysis.py`, summary
  `csv_output/truth_b_decays_summary.csv` (refreshed 2026-11-28 with current c).
- **Generator constants:** `scripts/mc_truth/model_norms.py` → `Samples/dec/bbbar_model_norms.json` (R, n_body
  counts per PYTHIA cell and |B|, class rates, generated D± p\* per D-side cell, and since 2026-12-21 the 'pv' entry
  of k_pv: per upper-vertex type of `n2_py` the decays, n_body and D± p\* counts, R = N_P / N_V; rerun 2026-12-21,
  earlier numbers unchanged); `scripts/mc_truth/gap_shape_toy.py` →
  `Samples/dec/bbbar_gap_shape_maps.json` (200,000 events per sample; 0.1 GeV bins merged to ≥ 1000 phase-space
  events); node remainders from `csv_output/b_mode_pdg_nodes.csv`.
- **Limits:** 7 non-photon daughters in 3.5-6.5 % of comb candidates (a hidden 8th could be a second charm hadron);
  B flavor unknown for 0.3-1.9 % of neutral-B candidates (34 final states differ between the B⁰ and B̄⁰ blocks);
  no true four-vectors (`B0_mcMomTransfer2` is 0 for comb; `B0_mcDaughter_0_M` is the true mass of the matched D,
  not the D\*\* mass). The selected-candidate tables are biased and cannot give PYTHIA hadron content. Fixes with
  the next reprocessing (signed ancestor-B PDG, daughter count, 10 slots, four-vectors of both B,
  `B0_mcXc_M` = `mcDaughter(0, M)`; all in the script since 2026-12-27): `docs/NEXT_REPROCESSING.md`, section 2.
- PYTHIA uses different modes on two lines of the conjugate blocks (43 vs 63/65); truth shows no effect (no action;
  `docs/DECAY_FILE_ISSUES_FOR_BELLE2.md`, 6e).

## 8. Code

*Context.* Where the model lives and how to call it. Fit, toys and the tuning script: `BBBAR_FIT.md`.

| File | Content | Status |
|---|---|---|
| `scripts/tools/bbbar_model.py` | M1 classes, M2 weights, M3 gap-shape factor, B2 composition, CR/SR scope, `tuned_weights` | DONE |
| `Samples/dec/bbbar_model_norms.json` | R, n_body counts, class rates, p\*_D spectra, k_pv 'pv' entry (from `scripts/mc_truth/model_norms.py`; rerun 2026-12-21) | DONE |
| `Samples/dec/bbbar_gap_shape_maps.json` | toy gap-shape maps (from `scripts/mc_truth/gap_shape_toy.py`) | DONE (toy; to be replaced) |
| `csv_output/bbbar_composition_{shares,distances,leverage}.csv` | B2 outputs (`python3 scripts/tools/bbbar_model.py`) | DONE (rerun 2026-12-02) |
| `scripts/tests/test_bbbar_model.py` | 16 tests | pass |

- **Main entry points of `bbbar_model.py`:** `ModelTable` (PDG table with `m_class`, `m_param`, `m_draw` and the
  lookup), `classify_lists`, `classify_side`, `classify_samples`, `classify_mode_tables`, `apply_d_side_rule`,
  `class_shares`, `load_classified`; constants `CLASSES`, `GROUPS`, `DEFAULT_SCOPE`, `PARAMETERS`, `MVN_PRIOR`,
  `NONRES_NODES`, `D1_BF_2BODY` (0.5991), `D1_BF_3BODY` (0.4009), `D1_BF_2BODY_TARGET` (0.6429), `D1_SIGMA_2BODY`
  (0.046); `start_params`, `neutral_params`, `prior_penalty`, `d1_weights`; `ModelWeights` (`side_weight`,
  `d1_weight`, `event_weight`, `side_weights`, `slope_norm`, `slope_log_norm`, `gap_shape_factor`); `first_order_change`; B2
  `composition`, `distance`, `leverage`, `write_composition_tables`, `CLASS_SETS`; `cr_sides`, `sr_sides`,
  `tuned_weights` (writes `BB_weight`; refuses an unusable tuning unless `allow_unusable=True`).
- `side_weight(use_c=False)` gives raw-MC weights (every c = 1; masked lines 0 only via 'zero'); a weight is applied
  only for a side with an ancestor B.
- **Tests** cover: class counts, θ family and direct/rest split, every class, toy rules, own-row c of 5892,
  flavor-ambiguous mean, ε rule, scope, share table; D₁ weights and rate; R, ε and slope rate per cell at
  generator level; θ and each gap nuisance keep the rate per flavor and lepton; moved non-resonant rate =
  remainders × 3/2; priors; D-side rule; first-order ε and θ; gap maps keep the rate. `test_fit_robustness`
  (`scripts/tests/test_bbbar_tuning.py`): every PDG-table row keeps a weight ≥ 0 with each parameter at both
  bounds.
- **Layout (piece 5, AGREED):** separate modules now (`bbbar_model.py`; toys in `bbbar_toys.py`), merged into or
  re-exported from `scripts/tools/utilities.py` at the end of B1 (re-export and removal of the deprecated
  functions PROPOSED). Deprecated (M6.5, AGREED 2026-12-04): `utilities.measured_pdg_list`,
  `prepare_bbbar_reweighting`, `apply_bbbar_weights`, `reweight_BBbar_background`; they stay until the notebooks
  switch to `tuned_weights`.

## 9. Closure checks of the model

*Context.* Checks that the model reproduces what it should, independent of the tuning. External closure
channels are reported, not fitted (4.4 i). Fit closure (Asimov) and M5 validation: `BBBAR_FIT.md`.

| Check | Result | Status |
|---|---|---|
| S042.609: B⁰ → D⁰D̄⁰K⁺π⁻ (LHCb arXiv:2007.04280, whole K⁺π⁻ spectrum, only the D\*⁻ region vetoed; PDG 2026 (3.51 ± 0.47)·10⁻⁴) | MC (truth + decay file, piece-2 c, N₂ = 0.93) (10.35 ± 0.30)·10⁻⁴ = **2.95 ± 0.40** × measurement; made of PYTHIA direct D⁰D̄⁰K⁺π⁻ 47 %, line 674 (D⁰D̄⁰K\*⁰, a θ "rest" line) 30 %, ψ(3770)K\*⁰ / ψ(3770)K⁺π⁻ (600, 602; unmeasured) 23 %; θ at its prior center raises it to ≈ 3.2. A check, not a constraint: the final state has no D⁺ and is ≈ 0.09 % of B⁰ decays (≈ 1 % of the N₂ class), so it tests PYTHIA's neutral double-charm content, not the θ axis; fitting it would need a common scale of 0.13-0.41 on line 674 and PYTHIA against N₂ = 0.93 | to design topic 7 (validation) |
| B⁰ → Λ_c⁺Λ̄_c⁻K⁰ (S042.356), B⁺ → Λ_c⁺Λ̄_c⁻K⁺ (S041.463), B⁺ → D_s⁺D_s⁻K⁺ (S041.789, D_s class): MC with N₂ / PDG | 0.61 ± 0.15, 0.44 ± 0.08, 3.3 ± 1.2: with S042.609 they pull in opposite directions; PYTHIA's b → cc̄s composition is off by factors 2-3 channel by channel, which no single N₂ fixes; these states contain no D⁺ | to design topic 7 |
| D(\*)πℓν nodes S042.311, S041.418 with the non-resonant lines masked | large negative pulls with PDG errors only (values: `DECAY_TABLE_AND_PDG.md`, section 7.3); known tension, ν_nonres covers it | to design topic 7; SLME |
| per-flavor ε fitted against BaBar 2007 | cross-check of the common ε | to design topic 7 |
| N₂, r_s prior fit; BaBar 2011 22-mode sum; J/ψ X, n_c, D⁰ X | χ² 2.1/3 (Belle input); the 22-mode sum closes (`DECAY_TABLE_AND_PDG.md`, section 9); the rest agree (section 6.2) | DONE |
| fitted N₁ vs unitarity | compare with the unitarity value (section 5.4) | after the tuning |
| generator-level rate conservation of ε, θ, a, D₁ (BF₂w₂ + BF₃w₃ = 1), gap nuisances, gap maps | exact (tests) | DONE |
| row lookup, share-table reproduction, weights ≥ 0 inside the fit ranges | 100 % of the exclusive weight found; 16 × 9 cells to 0.05; `test_fit_robustness` | DONE |

Idea, not done: the uncertainty of the unmeasured classes should cover the change to an older (release 6) decay
file, as the B → X_sγ note does.

## 10. Open items about the model

| Item | Status | Where it is decided |
|---|---|---|
| Which parameters the data determine; r_SL, ε (and r_bg) with prior or free; comb FF size | OPEN | step B4 (Fisher run), `BBBAR_FIT.md` |
| Overlap of the r_SL prior with the drawn σ_c of r_SL lines | OPEN | B4 |
| Do single and double charm share one slope a? Regularization vs smooth functions (design topic 2) | OPEN | B4 |
| k_etapipi: use the negative half (alternative rule for k < 0) if the parameter matters | recorded | B4 |
| Recommended gap MC from the analyst, to replace the toy maps; then revisit the s_gap range and limit flag | OPEN | M3 follow-up |
| SLME: which D₀\*ℓν rate the recommendation means (0.08 or 0.126 %; with 0.126 % the D(\*)η gap shrinks ≈ 0.046 % per flavor); whether the Dπ leftover is better carried by the D₀\*ℓν lines than by the masked Goity-Roberts lines | OPEN, for the user to raise | `docs/SLME_NONRESONANT_DPILNU_NOTE.md` |
| Reweighting the second (inclusive) B of non-comb events | possible future improvement | `docs/NEXT_REPROCESSING.md` if it matters |
| Class set of the distance D | fixed at B6 with the model | B6 |
| Missing B2 inputs: joint comb table (D-side × ℓ-side class, exact product weight), p\*_ℓ and p\*_D per class, Σw² per mode for errors of D | PROPOSED, not decided | B2 |
| run1 vs run2: SR r_SL share 15.0 vs 17.4 % (e) | cause unknown | B2 |
| Charmonium-only decays in N₂ while the N₂ prior was fitted to ≥ 2 open charm (section 4.1) | recorded, no action | – |
| Charge-correlated physics with no parameter, which sets CC-comb relative to WC-comb: B⁰ mixing as seen after selection, cascade leptons (D, D_s, Λ_c → ℓX rates and spectra are not corrected: c acts on B decay lines only), the D⁺ share from B⁰ vs B⁺ (only ε); suspected cause of the V4 failure (v4-run, v4-fdwin-run) | OPEN; pair truth checked 2026-12-21 (b6-pairs-run): mixing excluded; the leading candidate is too much upper-vertex D⁺ (MC D⁺ share of upper-vertex non-strange D 0.28 / 0.31 vs 0.22 ± 0.10 / 0.23 ± 0.05 measured, B⁰ / B⁺; N₂ cannot change the share); design agreed 2026-12-21 (b6-dplus): k_pv, the P/V share of PYTHIA upper-vertex charm (PYTHIA P/V 1.36 vs BaBar 0.23), coded behind `--pv-up` (b6-dplus-code, section 6.16); expected to close about 18 % of the V4 gap; with it a one-off free upper-vertex D⁺ factor k_dpup behind `--dplus-up` (user 2026-12-21, b6-dplus-diag, section 6.17); rerun checked 2026-12-21 (b6-dplus-run): upper-vertex D⁺ ruled out (CC alone wants +45 %), k_pv leaves V4 failing; the user chose to carry the gap as the transfer term u × D (u ≈ 0.8-1.5) with the nominal model: the physics stays OPEN, its effect is carried as u × D | B6, `PART_B_PLAN.md` sections 9, 13 |
| Unmeasured B⁰ ψ(3770)K\*, ψ(3770)Kπ lines probably high (S042.609) | noted; lines stay in N₂ | – |
| Better ε prior from Belle's unpublished B⁺/B⁰ → D X numbers (arXiv:2411.14032); absolute B⁺ → D⁻D_s⁺π⁺ (removes the 30 % bridge error of the externals); LHCb thesis D(\*)D̄(\*)K\* BFs (would constrain θ) | possible improvements | – |
| MCAmbulance lineshape weights (not a parameter of this model, section 6.14) | to do at B10 | `PART_B_PLAN.md` |
