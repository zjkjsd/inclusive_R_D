# BDT selection optimization and BBbar background modeling

Working document for the inclusive tagged R(D+) analysis. It records what was done for the
signal-region BDT cut optimization, and the plan and decisions so far for the combinatorial control
region, the BBbar background model and a global K_L check.

Last updated: 2026-11-27 (B0 piece 4 decided: overview, B.6, B.13; status labels aligned with Appendix A).

**Status labels**

| Label | Meaning |
|---|---|
| **DONE** | implemented and run |
| **AGREED** | discussed and agreed, not implemented yet |
| **STATED** | an input or fact you provided |
| **PROPOSED** | suggested, not yet discussed piece by piece |
| **OPEN** | still to be settled |

**How the discussion runs.** Complicated topics are split into physically meaningful pieces and
discussed one at a time. A piece becomes AGREED only after explicit agreement, and the next piece
starts only then. Appendix A lists the pieces and their status.

## Overview

| Part | Topic | Status |
|---|---|---|
| A | Signal-region (SR) BDT cut optimization | DONE: the final tight cut is the new `util.lgb_tight` |
| B | Combinatorial control region (comb CR) and BBbar background model | design AGREED (pieces 1, 3–7; piece 2 discussed, revisit if needed; Appendix A); B0 pieces 1–4 DONE or AGREED (piece 4 decided 2026-11-27; its model weights still to be coded), piece 5 AGREED (B.13) |
| C | Global K_L check | AGREED as a separate track; not started |

| File | Role | Status |
|---|---|---|
| `bdt_cut_optimization.py` | module: candidate loading, fast FOM, control regions, Fisher target, search, working points, diagnostics | DONE |
| `7_bdt_cut_optimization.ipynb` | driver notebook for Part A | DONE |
| `scripts/tests/test_bdt_cut_optimization.py` | tests of the module | DONE |
| `5_BBbkg_weights_optuna_minuit.py` | current BBbar weight tuning; to be extended in Part B | DONE (current version) |
| `utilities.py` (now split into `utilities.py`, fitting and plotting files) | shared library; the BBbar classification and weights of the former `bbbar_reweighting.py` are merged into it, and it will hold the shared model definition of Part B | DONE (current version) |
| `utilities.decay_mode_table`, `export_bbbar_decay_mode_tables` | decay-mode tables (CSV) of the BBbar background, input for B0 (B.11); one tagged file per sample since 2026-11-12 (B.13) | DONE |
| `scripts/tools/decay_table.py`, `scripts/tests/test_decay_table.py` | B0 piece 1: decay-file parser, final-state table, generator classification (B.13). To be merged into `utilities.py` once B0 is complete | DONE |
| `Samples/dec/evt_rel08.pdl` | EvtGen particle list of release 08 (names → PDG codes, charges) | STATED |
| `docs/NEXT_REPROCESSING.md` | variables to add at the next ntuple reprocessing | DONE; keep updated |
| notebook 8 | Part B, MC only: composition study and comb CR cut optimization | PROPOSED |
| K_L notebook | Part C | PROPOSED |

## Procedure at a glance (PROPOSED order; reasoning in piece 6)

| Step | What | Purpose | Inputs | Notes |
|---|---|---|---|---|
| B0 | Decay-table parser + PDG matching | classify modes (exclusive measured / estimated / PYTHIA); BF_MC; priors c_k ± σ_k | decay table, PDG | no data; five pieces (B.13): pieces 1–3 DONE, piece 4 AGREED (rates DONE, weights and toys to code), piece 5 AGREED |
| B1 | Composition study | truth-class fractions in RS corner, RS band, WC (comb cut), WC (SR cut), SR comb | MC only | class codes stored at load time |
| B2 | Fingerprints of H1–H3 | which generator weakness matches the observed data/MC patterns | MC + existing data/MC plots | looking only, no fit |
| B3 | Fisher model design (Use A) | which parameters are measurable; free vs prior vs merged | MC only | first: predicted vs HESSE errors of the existing JSON |
| B4 | Tuning code | priors, regularized parameters, Barlow–Beeston-lite, RS + WC joint fit, both fit models, CR definition read from file | code | no results yet |
| B5 | Pre-tuning at the baseline CR | fit models from simple to complex; cross-predictions RS ↔ WC and corner ↔ band; choose the model; u | MC + data | needs C1 first |
| B6 | CR cut optimization (Use B) | CR that best predicts the SR comb + hadB yield | MC only (+ fakeD/continuum CR measurements) | data in the comb CR not looked at |
| B7 | Final tuning in the optimized CR | weights + covariance = the SR prior | MC + data | |
| B8 | Blind check: WC with the SR cut | does the frozen model extrapolate into the SR's BDT region? | MC + data | looked at once, after B7 |
| B9 | Hand-over to the SR | replace the comb placeholder; normsys per eigenvector in pyhf; re-check the SR optimum | MC (+ CR data as in Part A) | closes the loop with Part A |
| C1 | K_L sensitivity (K1) | does a plausible K_L mismodeling move R(D)? | MC only | before B5 |
| C2 | K_L data fit (K2) | K_L vs D\*/D\*\* feed-down; global vs B-specific | MC + data (off-res, q² < 3, D\* veto) | only if C1 says it matters |
| C3 | K_L output (K3) | global correction or systematic | — | feeds B5, B7 and the SR fit |

B0–B3 and C1 can run in parallel. B7 re-tests the model chosen in B5; if it fails in the new CR,
go back to B5 with the new CR as the starting point (one more iteration). Part A leftovers (sculpting check, PID weights regeneration) are
independent of this table.

---

## Part A: signal-region BDT cut optimization (DONE)

### A.1 Goal and decisions

- Choose the thresholds of the multiclass BDT cut
  `sig_prob > t1 and fakeD_prob < t2 and continuum_prob < t3 and combinatorial_prob < t4`,
  the same for e and μ.
- An intermediate working point: the target includes data/MC mismodeling measured in control
  regions, but is built without the final fit setup. Re-optimize on the total R(D) uncertainty once
  the full Asimov fit is ready.
- A figure-of-merit (FOM) based optimization is acceptable: systematics may dominate, so the purely
  statistical R(D) uncertainty is not the target.

### A.2 Inputs

- Run2 generic MC; run1 e was partly used in the BDT training. Candidate-level samples (no MVA cut,
  no BCS) from `bco.load_candidates`. The `MC_*_loose` trees can't be used: they are already
  post-BCS after `lgb_loose`.
- MC corrections: PID weights (`CORRECTIONS = ['pid']`), one weight per candidate.
- Luminosity: MC weights × `LUMI_SCALE = 0.25` (generic MC = 4 × data), so yields, Z and σ_S/S are
  at data luminosity. Bin thresholds count raw MC events.
- Halves: optimize on half A (even event number), validate on half B. Half yields are scaled to the
  full luminosity (`HALF_LUMI_FACTOR = 2`). Control regions use the same half of their data and MC.
- Independent cross-check: run1 μ.

### A.3 Selection chain

- MVA cut → BCS (minimum `B_D_ReChi2`) → D_M signal window (1.855–1.885 GeV), as in the fit. BCS
  therefore competes candidates from the whole D_M range.
- This is the nominal chain (`bcs_order='cut_then_bcs'`), equal to lgb_loose without BCS →
  lgb_tight → BCS.
- The old chain (lgb_loose → BCS → lgb_tight, the current `MC_*_loose` trees) is reproduced with
  `bcs_order='bcs_then_cut', bcs_base=util.lgb_loose`.
- e and μ are independent channels; their Z² add.

### A.4 Statistical target

- Signal s = Dτν. Background b = the six non-physics backgrounds the BDT suppresses: fakeD,
  continuum, combinatorial, hadronicB_secondaryL, fakeL, fakeTracks. Physics backgrounds
  (D(\*,\*\*)ℓν/τν) enter neither.
- Binned FOM in the SR fit binning (`MM2_bins_sr × p_D_l_bins_sr`):
  Z² = Σ_channels Σ_bins ŝ(ŝ − 1)/(n − 1) (default `estimator='unbiased'`), or ŝ²/n (`'plain'`).
- The plain estimator carries an MC-statistics excess p(1 − p)(1 − e^−(s+b)) per bin. The default
  removes it exactly for every n ≥ 2, with a generalization for weighted MC. The derivation is in the
  module docstring and the notebook; the tests check it by exact Poisson summation.
- Only bins with ≥ 10 raw MC signal + background candidates enter (`MIN_BIN_COUNT`).
- `excess_frac` reports the share of Z² that the plain estimator would add.

### A.5 Target with control-region systematics

Each control region (CR) compares total data with total MC after the same BDT cut and BCS, in its own
2D binning: the 0.1–99.9 % quantiles of the region's BCS candidates without a BDT cut, 20 bins per
axis, with overflow counted in the edge bins. It gives two fractions:

- **Normalization** n = max(|R − 1|, σ_R), with R = data/MC. The offset is kept as an uncertainty. On
  one half: n² = max((R − 1)² − σ_R,half², 0) + σ_R².
- **Shape** δ = excess variance after scaling MC to the data total. Adjacent bins with fewer than 10
  expected events are **merged** into groups of ≥ 10 (not dropped), so no event is lost
  (`utilities.excess_variance`, `low_count='merge'`). At least 10 groups are needed; with fewer,
  δ comes from the M²miss projection, or is 0. In practice the projection is almost never used: a
  sample too sparse for 10 groups in 2D is too sparse in the projection as well.
- **Rule for future code (STATED 2026-11-13):** data/MC comparisons merge low-count bins; they do not
  drop them. This applies to the comb CR and to the tuning (Part B) too.

| Region | Data / MC | Describes in the SR |
|---|---|---|
| D_M sidebands | on-resonance run2 data + run1 μ / the matching MC | fake D from BB̄ events |
| Off-resonance | run1 + run2 off-resonance data / MC; Mbc and ΔE recomputed at 10.58 GeV before the offline cut and the BDT | all qq̄ events (`B0_isContinuumEvent == 1`) |
| Combinatorial | placeholder with hand-set n, δ; not active | `bkg_combinatorial`; to be replaced by Part B |

The regions partition the SR backgrounds by event origin, so no SR event is counted twice.

**Target.** σ_S/S of the Dτν yield from the Fisher matrix of
ν_i = μ s_i + b_i + Σ_k α_k b_k,i, with a Gaussian prior of width n_k on each α_k and per-bin variance
s_i + b_i + Σ_k (δ_k b_k,i)². Single-bin form:
(σ_S/S)² = (S + B)/S² + Σ_k (n_k² + δ_k²)(B_k/S)².

- Without CRs, σ_S/S = 1/Z exactly.
- The result is broken down into stat, norm and shape parts, plus the impact of each region.

### A.6 Search and working points

- **Grids:** thresholds on grids of 35 points uniform in single-cut Dτν efficiency, from 1 down to
  0.10, rounded to 2 decimals.
- **Coordinate descent:** three starts (open, lgb_tight, lgb_loose). A check of the 80 grid neighbors
  restarts the descent if a diagonal move is better.
- **Optuna cross-check** (multivariate TPE or CMA-ES): the top 10 trials of half A are re-evaluated
  on half B, and the best one there is kept.
- **Optuna Pareto front** (NSGA-II): the statistical vs the systematic part of σ_S/S.
- **Working points:**
  - tight = the loosest point within 1σ_Z of the optimum (σ_Z from bootstrap), reached by greedy
    loosening;
  - loose = the loosest point within 5 % of the optimum.

### A.7 Choice of the final working point

Three candidates, all with the CR systematics: the coordinate descent, the Optuna cross-check, and
the minimum of the Pareto front. They were judged on the validation half B. Optuna was chosen; tight
and loose then follow from the working-point rules.

### A.8 Results

Numbers are at run2 data luminosity (≈ 125/fb), with half yields scaled to the full run2 sample. CRs:
D_M sidebands + off-resonance. S and B are the Dτν and the six-background yields in the fit bins of
the D_M signal window.

| Working point | Cut | σ_S/S, half A | σ_S/S, half B | half B: stat / norm / shape | S, B (half B) |
|---|---|---|---|---|---|
| final optimum | `sig_prob>0.56 and fakeD_prob<0.13 and continuum_prob<0.11 and combinatorial_prob<0.89` | 12.8 % | 15.1 % | 11.8 / 8.9 / 3.2 % | 1239, 36606 |
| **final tight = new `lgb_tight`** | `sig_prob>0.52 and fakeD_prob<0.13 and continuum_prob<0.11` | 12.9 % | 15.7 % | 11.8 / 9.8 / 3.1 % | 1270, 38520 |
| final loose | `sig_prob>0.52 and fakeD_prob<0.14 and continuum_prob<0.11` | 13.4 % | 16.2 % | 11.8 / 10.6 / 3.6 % | 1325, 42114 |
| previous `lgb_tight` | `fakeD_prob<0.09 and continuum_prob<0.15 and combinatorial_prob<0.35` | 13.0 % | 15.9 % | 11.8 / 10.3 / 2.6 % | 1038, 25390 |
| `lgb_loose` | `sig_prob>0.2 and fakeD_prob<0.15 and continuum_prob<0.5 and combinatorial_prob<0.6` | 16.2 % | 16.9 % | 11.3 / 10.7 / 6.7 % | 1894, 81086 |

Other findings:

- With statistics only, the optimum is much looser: `sig_prob>0.38 and fakeD_prob<0.17 and
  continuum_prob<0.57`, Z* = 9.56 ± 0.16 on half A. The CR terms move it to tighter fakeD and
  continuum cuts.
- With a bin threshold of 5, 10 or 20 events, the optimum barely moves: only the fakeD threshold
  shifts, between 0.17 and 0.21. The plain estimator would choose a different point
  (`sig_prob>0.5 and fakeD_prob<0.13 and combinatorial_prob<0.46`).
- CR measurements at the final tight cut:
  - D_M sidebands: R = 1.000 ± 0.004, δ = 6.8 % (χ²/ndf = 398/101);
  - off-resonance: R = 1.07 ± 0.03, δ = 6.8 % (χ²/ndf = 38/34).

### A.9 Diagnostics

Available in the module:

- efficiency tables per truth category, at candidate and event level;
- ROC of `sig_prob` with the working points;
- N−1 scans with the uncertainty breakdown;
- data/MC ratio in slices of one BDT output (`ratio_slices`);
- validation report (halves A/B, both BCS orders).

`ratio_slices` at the final optimum shows that the data/MC ratio depends on the BDT outputs:

| Region | Sliced output | Data/MC ratio across slices | χ²/ndf of a constant ratio |
|---|---|---|---|
| D_M sidebands | `continuum_prob` | 0.99 → 1.19 | 169/7 |
| D_M sidebands | `fakeD_prob` | 0.98 → 1.08 | 49/8 |
| off-resonance | `continuum_prob` | 1.10 → 1.56 | 20/7 |

So the MC models these outputs imperfectly in the CRs, and the offset term R − 1 partly follows the
cut.

### A.10 Tests

`scripts/tests/test_bdt_cut_optimization.py` checks:

- the fast selection and FOM against a direct pandas implementation (both BCS orders, halves, NaN
  ranks, thresholds, estimators);
- the estimator excess by exact Poisson summation, and the weighted estimator with toys;
- the CR measurements (R, n, δ, halves, auto binning, overflow);
- the Fisher target (single-bin formula, no-CR limit, luminosity scaling);
- the off-resonance beam-energy correction, efficiencies, ROC, Optuna, Pareto and the MC corrections.

### A.11 Open items from Part A

- Sculpting check of the new working point (N−1 study on candidate-level components) and the q² < 3
  data/MC check of the BDT outputs (notebook section 13).
- The BDT-output dependence of the data/MC ratio in the CRs (A.9).
- Replace the combinatorial placeholder with the Part B result; its `applies_to` must then cover
  hadronicB_secondaryL too.
- Regenerate the PID weights with the Belle II systematics framework (PID weights moved the optimum a
  lot), then re-check.
- Re-optimize on the total R(D) uncertainty once the full Asimov fit is ready.
- A global K_L correction from Part C, if one is needed, would apply to all MC.
- SETTLED 2026-11-13: low-count bins are merged, not dropped (A.5 corrected). The A.8 numbers were
  produced with merging.
- FIXED 2026-11-13: the half A/B split read a column `event` that the loader no longer keeps since
  `apply_mva_bcs` stopped renaming the event IDs (e33ce1d); it now uses `__event__`. A fresh run of
  notebook 7 would have stopped with a KeyError; cached candidate files written before e33ce1d have
  the old names and must be regenerated.

---

## Part B: combinatorial control region and BBbar background model (design agreed; not implemented)

### B.1 Goal and use

- **AGREED.** Replace `lgb_comb` with an optimized BDT cut that selects `bkg_combinatorial` +
  `bkg_hadronicB_secondaryL` and suppresses the other backgrounds, the signal and the normalization
  modes.
- **AGREED.** The comb + hadB events selected in the CR must come from similar physics sources as in
  the SR: similar decay-type composition and a similar 2D distribution of the fit variables.
- **STATED.** Comb + hadB have large MC mismodeling, mainly from poorly simulated hadronic B decays, so
  a normsys prior alone is not enough.
  - If the CR is pure enough, it becomes a simultaneous fit channel.
  - Otherwise, the data/MC correction measured in it is applied, and its uncertainty becomes the
    normsys prior.
- **PROPOSED.** For the expected uncertainty, the two uses are equivalent as long as the prior keeps
  the correlations between the fitted parameters. In pyhf that means one normsys per eigenvector of
  their covariance, attached to all affected templates.

### B.2 Definitions

| Item | Choice | Status |
|---|---|---|
| Target sample | `bkg_combinatorial` + `bkg_hadronicB_secondaryL` | AGREED |
| Contamination | Dτν, D\*τν, D\*\*τν, Dℓν, D\*ℓν, D\*\*ℓν + gap, fakeD, continuum, fakeL, fakeTracks | AGREED (fakeL and fakeTracks come from other sources, so they count as contamination) |
| SR reference | `lgb_tight` = `sig_prob>0.52 and fakeD_prob<0.13 and continuum_prob<0.11` | AGREED |
| Cut directions | `sig_prob <`, `fakeD_prob <`, `continuum_prob <`, `combinatorial_prob >`; optional lower bound on `sig_prob` (a band next to the SR) | PROPOSED |
| Chain | MVA cut → BCS → D_M signal window, as in the SR | AGREED |
| Disjointness | at candidate level: CR = CR cut and not SR cut. Event-level overlap is accepted but measured (MC and data), with an optional veto to show its cost | AGREED |
| Binning | auto binning per region | AGREED |

Physical picture: the SR has no `combinatorial_prob` cut, so the comb CR is effectively a sideband in
`sig_prob`. Closer to 0.52 is more SR-like but more contaminated.

### B.3 Target of the CR cut optimization

**AGREED in principle:** a Fisher-based uncertainty plus a transfer term (option 3). **PROPOSED** for
the details:

- **The target** is the expected uncertainty with which the tuned model predicts the SR comb + hadB
  yield:

  σ_B/B = √(gᵀ C g) / B_SR

  - C is the covariance of the model parameters, from the Fisher matrix of the CR fit on MC
    expectations (Asimov). It includes the contamination priors and the MC statistics.
  - g is the derivative of the SR comb + hadB yield with respect to each model parameter.

  This is the number that becomes the prior in the SR fit, and it replaces the combinatorial
  placeholder of Part A.
- **Transfer term.** Composition differences that the fit can resolve cost precision, not bias. What
  it can't resolve enters a transfer term:

  σ_transfer = u × (distance between the CR and SR distributions of the unresolved quantity),

  where u is calibrated from data (B.5).

  - The distance D(X, Y) between two samples is √Σ_c (f_X,c − f_Y,c)², with f_X,c the fraction of
    the sample's comb + hadB yield in truth class c (from MC). The classes c are the composition axes
    the chosen model does not float.
  - Calibration: a cross-prediction between two samples that misses by Δ gives u = Δ / D. Then
    σ_transfer(CR → SR) = u × D(CR, SR). The same D definition is used for both, so its arbitrary
    parts largely cancel.
- **Only MC in the target.** Data enter only through the fakeD and continuum measurements of their
  own CRs, so the comb CR data are not looked at while choosing the cut.

**Contamination priors (AGREED).** Central values come from MC. *Update 2026-11-30 (user):* the old fakeD
scale factors (0.87 for run1, 1.0 for run2, still hard-coded in `5_BBbkg_weights_optuna_minuit.py`) are
obsolete and not used any more; the fakeD normalization is to be re-measured with the tuned SR cut of Part A
(D_M sidebands), consistently for run1 and run2.

| Component | Prior width |
|---|---|
| fakeD | measured in the D_M sidebands at the CR cut |
| continuum (+ qq̄ fake D) | measured off-resonance at the CR cut |
| Dℓν, D\*ℓν | 5 % |
| D\*\*ℓν + gap | 50 % |
| Dτν, D\*τν | 15 % |
| D\*\*τν | 30 % |
| fakeL, fakeTracks | 20 % |
| BBbar_semileptonic (target sample; fixed at 1 in the current tuning) | 10 % (5 % in the first-model proposal); settled in design piece 3 as a yield-weighted combination; since B0 piece 4 (4.6/4.7) the semileptonic rates enter the model as r_SL (1.00 ± 0.05) and r_broad+gap (1.0 ± 0.86 lognormal), B.6 |

**Priors in the tuning (PROPOSED).**

- One nuisance θ_k per constrained component. Its yield is scaled by (1 + width)^θ_k, as a pyhf
  normsys does, and a penalty θ_k² is added to the deviance.
- Optuna explores the model parameters at θ = 0; Minuit then fits all parameters.
- The HESSE block of the model parameters is the prior for the SR, already widened by the
  contamination uncertainties.

**MC statistics (PROPOSED).** Barlow–Beeston-lite in the tuning:

- one factor γ per bin on the total prediction, with a Gaussian prior of width δ = √Σw² / m;
- its best value has a closed form, γ = ½[(1 − mδ²) + √((1 − mδ²)² + 4nδ²)], so it adds no Minuit
  parameters.

In the target this means a bin variance of m + Σw². With MC at 4 × data, it adds about 25 % to each
bin's variance.

**Fit models and variables (AGREED).**

- Keep `kinematic-2d` and `kinematic-2d-plus-roe` (and `missm2-roe-2d`) as options, in the tuning and
  in the target.
- The tuning variables need not be the SR fit variables; p\*_D and p\*_ℓ separately are candidates.

### B.4 Inputs and baseline

- **Luminosity (STATED).** run1 ≈ 365/fb, run2 (partial) ≈ 125/fb, total ≈ 490/fb; generic MC is
  4 × data.
  - PROPOSED: the optimization uses run2 MC (≈ 500/fb) scaled to 490/fb, and the target models the
    template statistics of the run1 + run2 MC.
- **Nominal tuning (STATED).** `kinematic-2d-plus-roe`, ROE strength 1, ROE tail ≥ 14,
  `cap_nbody=5`, weights on both sides of comb events (`weight_ell_side=True`), no mode replacement,
  run1 + run2.
- **Current CR (STATED).** The `MC_{e,mu}_comb` / `Data_{e,mu}_comb` trees are `lgb_comb`, then BCS.
  The tuning adds `common_cut = 1.855 < D_M < 1.885 and fakeD_prob < 0.1 and sig_prob < 0.1`.
- **Baseline for comparisons (STATED):** `lgb_comb` + `common_cut`, then BCS.
  - PROPOSED: for the check against the existing HESSE errors, reproduce the trees' exact chain
    instead (`lgb_comb` → BCS → `common_cut`).
- **OPEN.** `docs/ANALYSIS_CONTEXT.md` and the August slides define the BDT sideband as
  `combinatorial_prob>0.6, sig_prob<0.1, fakeD_prob<0.1, continuum_prob<0.4`. Which definition is
  current? The context doc may need updating.

**Existing tuning result** (`best_bbbar_weights_kinematic-2d-plus-roe_alpha1_roetail14_run1run2_e_replaceFalse_minuit.json`,
e channel):

| Parameter | Fitted weight |
|---|---|
| measured hadronic | 2.10 ± 0.06 |
| unmeasured 2-body | 0.001 (at the lower limit) |
| unmeasured 3-body | 0.69 ± 0.11 |
| unmeasured 4-body | 0.001 (at the lower limit) |
| unmeasured 5+-body | 0.21 ± 0.04 |

- Correlations: −0.77 (measured vs 3-body) and −0.78 (3-body vs 5+).
- Deviance: 451 for 173 bins in 2D, and 262 for the 15 ROE bins.

**Diagnosis (AGREED).** The five class weights behave like an unregularized unfolding: classes with
similar shapes are traded against each other, and parameters end at the limits. The weights are not
physics and don't transfer between samples.

**Two physical readings (AGREED, design piece 4; B.10):**

- PYTHIA's unmeasured decays produce too many, too soft particles.
- Data have more D's from double-charm decays (b → cc̄s) than MC.

**Measured list (STATED).** It was built from the daughter-PDG products of the ancestor B of the D
and of the lepton in comb + hadB. The top ~150 by yield were compared with PDG by hand, so coverage is
incomplete. Improving it was design piece 3 (AGREED): replaced by the automatic B0 PDG matching (B.13).

### B.5 The wrong-charge (WC, same-sign) sample

**STATED.** Trees `B0_wc_e` and `B0_wc_mu` (run1 and run2), with the same paths and branches as the
right-sign (RS) trees.

**Physics (explained):**

- **Same B:** the charm and the lepton always have opposite charges. So WC has essentially no signal,
  normalization or hadronicB_secondaryL.
- **Different B's:** the most common pairing, a D from b → c of one B plus the primary lepton of the
  other, is same-sign. It reaches the RS sample only through B⁰ mixing (χ_d ≈ 0.19 of neutral pairs).
  RS comb comes instead from:
  - a D plus a cascade lepton of the other B;
  - an upper-vertex D (double-charm decays) plus a primary lepton.
- So the WC ℓ side is mostly semileptonic, and its D side mostly single-charm decays. That is a
  different composition from the RS comb, as observed.

**Roles (AGREED in principle).** A sample with a different mix of the same physics adds independent
equations:

1. **Test:** fit in one sample and predict the other. The same works between the RS pure corner and
   the band next to the SR.
2. **Size the transfer term:** the remaining non-closure divided by the composition difference gives u.
3. **Constrain:** once a model passes, fit the RS comb CR and WC together.

**Plan.**

- AGREED: WC with the comb BDT cut is used in the tuning.
- AGREED: WC with the SR BDT cut is a blind verification once the model is frozen. It is the only
  comb-rich data sample in the SR's BDT region with no signal.
- PROPOSED: WC gets the same cut as the comb CR, and its own BCS.

**Earlier experience (STATED).** Hadronic-B weights fitted in one of the BDT-sideband / WC samples did
not transfer to the other. We read this as the model missing a distinction (like single vs double
charm); the same gap would bias the CR → SR transfer.

### B.6 The reweighting model

**Concepts (AGREED, piece 1).**

- A model is a rule that turns an event's MC truth into a weight, using a few parameters.
  - Tuning finds the parameter values in the CR.
  - Prediction applies the same rule, with those values, to the SR MC.
- The building blocks are:
  - class scale factors;
  - smooth functions, e.g. w = N·exp(a·(n − n̄)) in the number of daughters n;
  - for each parameter, a choice of free, with a prior, or fixed.
- Factors multiply. Each parameter is the correction of its own property, given the other
  parameters. Adding or removing a parameter can shift the fitted values of the others.
- Multiplying is exact when each parameter is attached to one step of the decay chain, because the
  generator multiplies the probabilities of those steps. A parameter defined by an event-level
  property shared by several steps (e.g. "has a true K_L") is an approximation.
- Global effects are corrected globally. The comb model holds only what is specific to comb: the B
  decays that make the D and the lepton. K_L moved to Part C.
- **Tag-side truth (STATED).** The ntuple stores the daughter lists of the ancestor B of the D and of
  the lepton.
  - For comb these are the two B's of the event.
  - For other components the tag-side truth is not saved, so B-decay parameters can't be applied to
    their tag side. Event-level quantities such as `nMC_K_L` can.

**Model parameters (first-model proposal of design pieces 2–4; rows updated with the B0 decisions of pieces 3 and 4, AGREED; event weights, r_SL / r_broad+gap, nuisances and toys still to be coded, B4).**

| Parameter | Multiplies the weight of… | Treatment |
|---|---|---|
| (r_meas, first proposal) | replaced by B0 piece 4 (4.1, 4.2): every measured c is a nominal event weight; the σ_c go through toys with the 4.2 source model into SR eigen-NPs | not a free parameter |
| r_SL | light-lepton D, D\*, narrow D\*\* ℓν (piece 4, 4.6); τ lines follow their partner × R | prior 1.00 ± 0.05 (B3 Fisher: prior or free) |
| r_broad+gap | broad D\*\* (D₀\*, D₁′) ℓν and the gap modes (4.6) | prior 1.0 ± 0.86 lognormal (4.7) |
| gap composition | rate-conserving nuisances D/D\* (± 50 %), non-resonant D(\*)π (0 ↔ measured remainder), η/ππ (± 50 %); gap-model shape nuisance from a proxy reweighting (4.7) | nuisances |
| ε | PYTHIA single-charm isospin: w_same = 1 − ε, w_other = 1 + ε·R (4.3); R = 5.850 (B⁰), 7.189 (B⁺) from truth with the code's rule (M2-a) | prior 0.2 ± 0.2 |
| θ | direct-D± share of the D(\*)D̄(\*)K\* family, rate-conserving (4.4) | prior −0.35 ± 0.35 |
| w_D₁ | D₁(2420) decay table: D\*π × 1.073, Dππ × 0.891 (4.5), on `D_genMotherPDG` / `D_genGMPDG` | nuisance ±0.046 / ±0.076 |
| (none) | form factors and broad-D\*\* lineshape (4.8): not a BBbar parameter; one global HAMMER + MCAmbulance weight set for every semileptonic decay of the event, set up with the SR step (B9) once the truth of both B is stored; comb FF effect for now inside r_SL, r_broad+gap and the tuning | – |
| N₁ | unmeasured b → c + light quarks: PYTHIA and unmeasured exclusive decays with a single charm quark (piece 3, 3.3); with an isospin parameter for its PYTHIA part (3.5) | free, one for B⁰ and B⁺ (M2-g; compare with the unitarity values 1.134 / 1.170 at the starting values); isospin parameter ε with a prior (piece 4) |
| N₂ | unmeasured b → cc̄s(d): PYTHIA and unmeasured exclusive decays with a cc̄ pair (two open-charm hadrons or charmonium) (3.1, 3.3); D_s class scaled by N₂·r_s | prior N₂ = 0.93 ± 0.13, r_s = 1.00 ± 0.25, correlation −0.6 (3.2, revised after 3.4) |
| a | all PYTHIA decays (charmless included), by exp(a · n)/⟨exp(a · n)⟩ per (\|B\|, PYTHIA cell) at generator level, n = stored daughters without PHOTOS photons (7 slots); rate kept per cell (M2-f, 2026-11-30) | free |
| (none) | charmless decays: measured lines c, unmeasured c = 1 ± 1 per line, PYTHIA weight 1 under the slope a (≤ 0.17 % of the yield; piece 3, 2026-11-20; M2-f) | fixed |
| later, if needed: p\*_D slope | PYTHIA decays | free |

The truth information needed is already read: the daughter lists, `D_mcPDG`, `D_genMotherPDG` /
`D_genGMPDG` and `ell_genMotherPDG`.

**OPEN:**

- whether single- and double-charm decays share one slope a (M2-f: one a to start; B3 Fisher decides);
- regularization vs smooth functions (design piece 2; discussed, revisit if needed);
- which parameters the data can determine: the Fisher run of step B3 (method agreed in design piece 5).

(Design pieces 3 and 4 are AGREED, Appendix A: the priors and the measured list came from the B0 PDG
matching, B.13; the hypotheses are B.10.)

### B.7 Workflow (AGREED, design piece 6)

1. **MC only.**
   - Store truth-based class codes when loading.
   - Composition of the RS pure corner, the RS band, WC (comb cut), WC (SR cut) and the SR comb.
   - Fisher check of which parameters each candidate model can determine.
2. **Tuning code.**
   - The CR definition is read from a file, and candidates are selected through the module (cut →
     BCS).
   - Priors, regularized parameters, Barlow–Beeston-lite, a joint RS + WC fit, cross-predictions,
     both fit models.
3. **Data.** Fit models from simple to complex, freeze the model, run the blind WC SR-cut check, and
   take u from the remaining non-closure.
4. **CR cut optimization** with the chosen model, then the final tuning and the SR prior (which
   replaces the placeholder of Part A).

In short: pre-tuning (model choice at the baseline CR) → CR cut optimization → final tuning.

**File layout (AGREED in principle).** The steps share one model definition and one code base, but
run separately:

- notebook 8 (MC only), which writes the CR definition;
- the tuning script (data);
- a validation section, or notebook 9.

The shared model definition lives in `utilities.py` (where the former `bbbar_reweighting.py` code
now is).

### B.8 Validation (AGREED, design piece 7)

- **Cross-predictions:** RS pure corner ↔ RS band, and RS ↔ WC. The final blind check is WC with the
  SR cut.
- Pick the simplest physical model that passes. The remaining non-closure sets u.
- Before the ROE term steers the model, find out where the nROE mismatch comes from:
  - off-resonance shows detector and beam-background effects;
  - a Dℓν-rich region adds one generic B.

### B.9 Still to discuss

- Design piece 2 only, if needed (pieces 1, 3–7 AGREED, Appendix A).
- Reconciling the BDT sideband definitions (B.4).
- The BBbar_semileptonic prior: settled in piece 3 (derived as a yield-weighted combination, not
  chosen by hand).

### B.10 Diagnosing the generator (AGREED, piece 4)

- Method: hypothesis → fingerprint → comparison. For each hypothesis, reweight the affected MC events
  (selected by truth) by a trial amount and record how each histogram changes in each sample; compare
  these fingerprints with the observed data/MC ratios before fitting anything.
- Hypotheses:
  - H1, PYTHIA multiplicity: too many, too soft particles → trend in p\*_D and nROE, similar in RS
    and WC.
  - H2, double-charm rate (b → cc̄s) → mainly normalization, larger in RS (all upper-vertex D's)
    than in WC.
  - H3, cascade leptons → trend at low p\*_ℓ, mainly in RS. May be covered by H1.
- Observables: p\*_D and p\*_ℓ separately (their sum blurs H1 and H3), nROE, M²miss.
- A parameter is kept only if it improves the fit in both RS and WC, improves the cross-predictions,
  and has a physically sensible value. What remains after the last useful parameter sets u.

### B.11 Decay-mode tables: input for the decay-table parser (B0)

**Code (DONE).** `utilities.export_bbbar_decay_mode_tables` writes the decay-mode tables from the
`classify_mc_dict` samples: comb {charged, neutral} B × {D side, ℓ side}, and hadB {charged,
neutral} (D side only, since D and lepton share one B). One row per (canonical mode, raw daughter
order), with signed PDG codes, the candidate count, `mode_total`, `n_orders`, `n_daughters`
(photons included) and `truncated`. It first wrote six files with fixed names (the run1 e files
used below); it now writes one tagged file per sample (B.13).

**Design choices.**

- Signed PDG codes: `abs()` merges different decays (B⁺ → D⁻π⁺π⁺ vs B⁺ → D⁺π⁻π⁺) and loses the B
  flavor needed to match the right block of the decay table.
- Canonical order (by |PDG|, particle before antiparticle, empty slots last) identifies the mode; the
  raw order is kept because it carries generator information.
- **Daughter order as a PYTHIA tag (STATED):** EvtGen writes the daughters in the order of the `.dec`
  line, PYTHIA does not. A mode seen in more than one order has PYTHIA contributions; candidates in
  the `.dec` order are EvtGen or PYTHIA by chance (likely in 2-body modes). This gives at least a
  lower bound on the PYTHIA share per mode and helps with the exclusive-vs-PYTHIA ambiguity of piece 3.
  **Superseded by B.12:** exclusive and PYTHIA final states turn out to be disjoint, so the mode itself
  identifies the generator and the order is only a cross-check.

**Findings from the run1 e comb CR sample (`MC_e_comb`, `lgb_comb` + BCS, no `common_cut`).**

| Table | Candidates | Distinct modes | Top 150 modes cover | Candidates in modes seen in > 1 order |
|---|---|---|---|---|
| comb charged, D side | 32,745 | 4,479 | 62 % | 31 % |
| comb charged, ℓ side | 32,745 | 5,332 | 66 % | 12 % |
| comb neutral, D side | 138,712 | 13,321 | 45 % | 52 % |
| comb neutral, ℓ side | 138,712 | 15,831 | 52 % | 32 % |
| hadB charged | 10,827 | 1,138 | 80 % | 31 % |
| hadB neutral | 26,935 | 2,014 | 79 % | 24 % |

- Checks passed: no quark or string codes and no −1 before a filled slot, so −1 always means an empty
  slot; every candidate has exactly one ancestor-B list; for comb the D- and ℓ-side B's are both
  charged or both neutral (B⁺B⁻ or B⁰B̄⁰ pairs); for hadB the D and lepton lists are identical in
  100 % of candidates.
- The top 150 modes cover only 45–66 % of the comb candidates, so a hand-made measured list can't be
  complete: automate the classification (B0).
- Many modes appear in several daughter orders (up to 52 % of the comb neutral D-side candidates):
  PYTHIA contributes widely.
- Photons among the B daughters: 16–21 % of ℓ-side candidates (final-state radiation in semileptonic
  decays) vs 3–6 % on the D side. The parser should remove photons to identify the mode and keep a
  radiative flag, consistent with `measured_pdg_rad`.
- The 7th daughter slot is filled for 4–7 % of comb candidates (< 1 % of hadB); such decays may have
  more than 7 daughters. Harmless for the n-body classes (5+), but a hidden 8th daughter could be a
  second charm hadron. See the variables notes.

**Decay table (STATED).** `Samples/dec/DECAY_BELLE2_rel08.DEC` is the master decay file of the MC16rd
generic production. It is byte-identical to `decfiles/dec/DECAY_BELLE2.DEC` of basf2 release-08-00-10
and release-08-03-00, and differs from release-08-00-00. STATED: MC16rd used release-08-00-08,
-08-00-10, -08-01-10 and -08-03-00; their differences are taken as negligible here and are not
followed up. The externals version is not known and is not traced. `validation_report` tests on
every classified sample that the veto and the daughter-order convention hold (B.13); it can't tell
whether the hadronic lines or the BFs of the file are those of the production.

### B.12 Scouting for B0: findings from the decay file, the CSVs and the PDG API (2026-11-12)

Throwaway prototypes only, no repository code yet. Every number was reproduced by a second,
independent script. Sample: the six CSVs (run1 e, `MC_e_comb`).

**Decay file.**

- Four explicit B blocks (B0, anti-B0, B+, B-), one decay per line, no continuation lines.

| Block | Lines | PYTHIA lines (BF) | Exclusive lines with BF > 0 (BF) | Zero-BF lines |
|---|---|---|---|---|
| B0 / anti-B0 | 1381 | 20 (48.3 %) | 1299 (51.7 %) | 62 |
| B+ / B- | 1181 | 16 (43.3 %) | 1131 (56.7 %) | 34 |

- The conjugate blocks are not exact mirrors: 34 (neutral) and 18 (charged) final states differ, e.g.
  the K\*S / K\*L alias lines keep K\*0 in the anti-B0 block. All four blocks must be parsed as written.
- Alias lines (K\*S, K\*L, K\*0T) share one final state; their BFs are summed.
- The `particle` package fails on 17 names (D'_1±, D(2S), D\*(2S), Xu, Xsd, Xsu) and gives a wrong code
  for f'_0. The name → PDG-code map must come from basf2's `evt.pdl`.
- Comments can't define "measured": about 85 % of the exclusive lines carry no marker, the inline
  `Gamma_N` numbers are stale (0 of 42 correct in PDG 2026), and some `#$ BF(...)` directives point to
  the wrong particle.

**Exclusive vs PYTHIA (changes B.11).**

- After removing the trailing photons, a decay either matches an exclusive line, and is then stored in
  that line's daughter order, or matches no line. Exceptions: 8 of about 390,000 candidates. No
  candidate sits on a zero-BF line.
- Reason: a Belle II patch of EvtGen (`evtgen-02-00-01-avoid-double-counting.patch` in the externals)
  makes PYTHIA retry when its final state equals any listed channel of the same B, including zero-BF
  lines. That the MC16rd externals contain this patch is not confirmed, but the data behave so.
  *Checked 2026-11-18 in the source (belle2/externals; EvtGen R02-00-01):* the patch is applied in
  `Makefile.targets` since 2021-03-17. After each PYTHIA decay it calls `EvtDecayTable::inChannelList`,
  which compares the first-generation daughters as a set (order ignored) with every line of the
  parent's table except PYTHIA/JETSET lines, and redecays on a match (at most 1000 trials). So a
  listed final state (zero-BF lines included) never comes from PYTHIA as first-generation daughters;
  it can still come from PYTHIA through a resonance among the daughters (a different daughter list).
  The externals version of MC16rd itself is still not traced; release-08 postdates the patch.
- So the generator class is a lookup of (B charge, daughter set). The daughter order is a cross-check.

| Table | Exclusive | PYTHIA |
|---|---|---|
| comb charged, D side | 54.5 % | 45.5 % |
| comb charged, ℓ side | 73.8 % | 26.2 % |
| comb neutral, D side | 40.9 % | 59.1 % |
| comb neutral, ℓ side | 58.5 % | 41.5 % |
| hadB charged | 62.3 % | 37.7 % |
| hadB neutral | 71.6 % | 28.5 % |

- All semileptonic decays are exclusive; PYTHIA modes never contain a lepton.
- PYTHIA modes are a long tail (the top 40 cover 10–40 %), so PYTHIA can only be treated by class
  (charm count, multiplicity), not per mode.
- Photons are always last in the stored order. A few lines have a genuine photon (K\* γ, Xsd γ): match
  the full list first, then strip.
- 7 filled slots does not mean truncated: 484 candidates are an exclusive decay plus photons; the lists
  with 7 non-photon daughters (3.5–6.5 % of comb) are certainly PYTHIA, with unknown true multiplicity
  and charm count.
- The B flavor is not stored. For neutral B it can't be recovered for 0.3–1.9 % of candidates; the
  class does not depend on it, BF_MC does for the 34 asymmetric final states.

**PDG matching (pdg package, 2026 edition, works offline).**

| Exclusive lines, share of all B decays | B0 | B+ |
|---|---|---|
| PDG measurement of the same final state | 34.1 % | 38.5 % |
| only a product of BFs measured (D\*\*, D_s0\*, D_s1) | 5.8 % | 7.0 % |
| only an upper limit | 1.0 % | 0.3 % |
| no PDG entry | 10.4 % | 10.6 % |

- "No PDG entry" is mostly double-charm placeholders (D(\*)D(\*)K\*, D_s(\*)D nπ: 6.7 % of B decays) and
  the semileptonic gap and D\*\*τν modes (about 2 %). In the tables it is 10–44 % of the D-side
  candidates.
- Where PDG and the decay file agree on the meaning of a mode, c = BF_PDG/BF_MC is 1 within 1σ for
  most modes; about half of the nodes have c = 1 exactly.
- Matching line by line is wrong for multi-body final states: the PDG value includes the resonances
  that the decay file lists separately (J/ψ K⁺π⁻: naive c = 3.8, 0.87 after adding the K\* lines). The
  comparison must be made per PDG final state, summing the lines that feed it.
- The same summing shows real double counting in the decay file (D̄⁰π⁺π⁻: c = 0.53).
- D_s0\*(2317): the lines B → D(\*) D_s0\* carry the D_s\* BFs, 7–12 times the PDG product. These decays
  are 2–8 % of the candidates. `PDG_CORRECTIONS` already corrects exactly these four modes, without
  uncertainty.
- Broad D\*\* ℓν (D_0\*, D'_1) are 40–65 % above the PDG products; the narrow states agree.
- The yield-weighted r_meas width is 3–4 % if the modes are uncorrelated and 14–19 % if fully
  correlated. The "~15 %" of B.6 is the fully correlated case.

### B.13 B0 in five pieces

| # | Piece | Status |
|---|---|---|
| 1 | Generator classification: parser + lookup of the final state | AGREED and DONE |
| 2 | PDG comparison: the unit (PDG final state, not decay-file line), the definition of "measured", product-of-BF modes, K⁰ vs K_S, upper limits | DONE (2026-11-17): all review points decided and implemented; record in `docs/B0_PIECE2_REVIEW.md`, cases in `docs/B0_PIECE2_CASES.md` |
| 3 | Exclusive modes without a measurement: how they enter the model. | DONE (2026-11-20): classes N₁/N₂ by quark process with priors, LHCb-based c for the D\*\*D_s and D_s Dπ lines, c = 1 ± 1 for the rest, isospin parameter for PYTHIA single charm; record in `docs/B0_PIECE3_REVIEW.md` (section 4 is the summary) |
| 4 | Priors: c_k applied as weights or only setting widths; correlations between modes; one r_SL or a split (D, D\*, narrow D\*\* vs broad D\*\* + gap); τ modes (their MC BF comes from a theory R(D\*), so a PDG correction would be circular) | AGREED (2026-11-27), all points 4.1–4.8; rate corrections of 4.5–4.7 DONE (166 exceptions); the event weights (ε, θ, D₁), r_SL/r_broad+gap, the composition nuisances and the toys of 4.1/4.2 are to be coded (B4). Record and summary in `docs/B0_PIECE4_REVIEW.md` (section 1 decisions, section 4 summary). Coding: points M1–M6 in `docs/B0_MODEL_CODE_REVIEW.md` (order and layout AGREED 2026-11-28; M1, line lookup and model classes, DONE 2026-11-30 in `scripts/tools/bbbar_model.py`, with the class shares per region; M2, parameterized weights, DONE 2026-11-30: `bbbar_model.ModelWeights`, generator constants in `Samples/dec/bbbar_model_norms.json`) |
| 5 | Code layout and committed inputs | AGREED: develop and test in separate modules; merge into `utilities.py` at the end if it fits. `evt_rel08.pdl` is committed next to the decay file. Cached PDG table: with piece 2 |

**Piece 1 (DONE): `scripts/tools/decay_table.py`.** Needs numpy and pandas only.

| Function | What it does |
|---|---|
| `load_pdl` | names, PDG codes and charges from `evt_rel08.pdl` |
| `parse_dec` | one row per decay line: BF, daughters (aliases resolved, order kept), model, comment, `#$` directive. Handles Alias, ChargeConj, CDecay, ModelAlias and the PHOTOS keyword; stops on an unknown particle or model |
| `build_mode_table` | exclusive final states per B flavor: summed BF (alias lines share a final state), line numbers, daughter orders, zero-BF flag; PYTHIA lines kept apart |
| `classify_decays` | per stored daughter list: exclusive or PYTHIA, semileptonic flag and lepton, numbers of open-charm hadrons, charmonia and baryons, number of daughters without PHOTOS photons, B flavor where known, BF_MC, decay-file line, state of the list |
| `classify_b_decays` | the same on ntuple columns (`<side>_<511|521>_<i>_daughterPDG`) |
| `validation_report` | tests the mechanism on a classified sample; warns if it fails |
| `load_mode_tables`, `classify_mode_tables` | read a `bbbar_modes_<tag>.csv` file and classify its tables |

Rules of the classification:

- A decay is **exclusive** if its daughter set is listed for an allowed B flavor and its stored order
  is the order of a decay-file line. Otherwise it is **PYTHIA**.
- A genuine photon is kept: the full list is tried first, then trailing photons are removed one at a
  time (K\*γ + FSR stays K\*γ; ηK⁰γ is not read as ηK⁰).
- Set listed, order not: PYTHIA. These are PYTHIA decays of the flavor whose block lacks the line (8
  candidates in the six tables).
- B flavor: from the charge for a charged B; for a neutral B from the block (or the order) that
  matches, when only one does. Otherwise unknown, and BF_MC is the mean of the two blocks.
- The 7-slot list has three states: complete; full (7 slots, charge consistent, more daughters
  possible); truncated (charge inconsistent, daughters certainly missing). Charm counts and the number
  of daughters are lower bounds in the last two.
- Inclusive pseudo-particles (Xu, Xsd, Xsu) are exclusive lines with a flag; they are not counted as
  charm.
- `validation_report` expects: no decay on a zero-BF mode; set-but-not-order matches only for sets
  listed for the other flavor, at the 10⁻⁵ level; no PYTHIA decay that is semileptonic or has fewer
  than 3 daughters. It is blind to missing or extra hadronic lines with 3 or more daughters and to
  different BFs: a decay missing from the file is simply called PYTHIA.
- Flavor-ambiguous modes whose two blocks give different BFs (J/ψ K\*⁰ and 12 others) are flagged
  (`bf_blocks_differ`); piece 2 must combine them per physical mode before forming a c_k.
- Where the file lists both X Y and X Y γ (ηK⁺, η′K⁺, φK⁺, Λ̄p), a decay X Y with one PHOTOS photon is
  assigned to the radiative line. About 10⁻⁶ of B⁺ decays; the class is unaffected.

Tests (`scripts/tests/test_decay_table.py`): block sizes and sums, single lines, alias groups and the
B⁰/B̄⁰ asymmetry, CDecay, the quark-content rules against every particle
of the list, the photon rules, the six CSVs (reference yields of B.12, to the candidate), the
warnings of `validation_report` on doctored samples, EvtGen's rules for repeated blocks, and the
export function with its long format.

Independent review (2026-11-12): a second implementation written from the decay-file text agreed
on every row of the six tables (88,605 rows) and on all 363 blocks of the decay file. It found no
wrong result; its robustness points are implemented.

**Decay-mode tables per sample (DONE).** `export_bbbar_decay_mode_tables(samples, tag, ...)` writes one
file `bbbar_modes_<tag>.csv` per sample, with the columns `tag`, `selection`, `component`, `side`,
`b_abs`, the mode columns, `n_candidates` and `sum_w` (optional weights). It refuses to overwrite an
existing file and accepts samples without hadronicB_secondaryL (wrong-charge). The six older files
(run1 e) stay as test inputs.

**Tables (DONE, 2026-11-13).** Twelve files: {run1, run2} × {e, μ} × {comb CR, wrong-charge with the
comb cut, SR (`lgb_tight`)}, with the PID weight in `sum_w`. All 72 tables pass `validation_report`;
`bbbar_modes_run1_e_combCR.csv` reproduces the six older run1 e files exactly and is the test
reference. Still missing for B1: the RS band next to the SR, and the wrong-charge sample with the SR
cut (later, at B8).

**Composition by generator and PDG class (first look, piece-1 classes and the scouting prototype of
the PDG match).** Percent of the PID-weighted comb + hadB yield, e and μ, run1 and run2 summed:

| Region | Table | excl. SL | excl. had., PDG measured, 2-body | excl. had., PDG measured, ≥ 3 bodies | excl. had., PDG product only | excl. had., no PDG entry | PYTHIA, 1 charm | PYTHIA, ≥ 2 charm |
|---|---|---|---|---|---|---|---|---|
| SR | comb, D side | 13.4 | 3.9 | 10.7 | 1.7 | 14.4 | 38.6 | 17.1 |
| SR | comb, ℓ side | 51.0 | 5.2 | 3.9 | 1.9 | 5.9 | 26.8 | 5.0 |
| SR | hadB | 0.8 | 25.4 | 16.4 | 9.1 | 25.9 | 2.2 | 19.8 |
| comb CR | comb, D side | 7.6 | 8.1 | 9.9 | 2.9 | 14.5 | 42.8 | 13.8 |
| comb CR | comb, ℓ side | 45.9 | 7.5 | 4.3 | 2.5 | 6.5 | 28.2 | 4.8 |
| comb CR | hadB | 0.6 | 14.4 | 16.2 | 6.7 | 31.8 | 5.1 | 24.8 |
| WC | comb, D side | 7.0 | 7.3 | 7.2 | 3.0 | 14.6 | 50.5 | 10.1 |
| WC | comb, ℓ side | 77.4 | 3.6 | 2.3 | 1.5 | 3.9 | 7.8 | 3.2 |

- PYTHIA without charm and exclusive modes with only an upper limit are below 0.5 % everywhere.
- The "measured, ≥ 3 bodies" column is where line-by-line matching fails (resonances, B.12): 4–16 %
  of the yield. Piece 2 must treat it per PDG final state.
- Exclusive hadronic modes needed to cover 95 % of that yield: 59–124 per table; 147 distinct modes
  over all regions and tables. That is the scale of a hand-checked list.
- The PDG classes come from the scouting prototype and are indicative only (known false negatives,
  e.g. J/ψ K₁).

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

**Piece 2 (DONE, 2026-11-17).** `scripts/tools/pdg_match.py`; analysis code needs numpy, pandas and
`decay_table` only. Every rule and decision is in `docs/B0_PIECE2_REVIEW.md` (section 1 the decision table, section 2
the rules as implemented, section 3 the exceptions register); the reasons, with decay-file line
numbers and PDG sources, are in the dated record `docs/B0_PIECE2_RECORD.md` (sections 2–5k; split
from the review file on 2026-11-18);
the numbered cases are in `docs/B0_PIECE2_CASES.md` (regenerated by
`scripts/tools/pdg_review_cases.py`). This section is the summary.

| Function | What it does |
|---|---|
| `build_pdg_table` | writes `Samples/dec/pdg_bf_B_2026.json`: all 1273 BF entries of B⁰ (584) and B⁺ (689), every level. The only place that imports `pdg` |
| `load_pdg_table`, `load_exceptions` | read the cached table and `Samples/dec/pdg_exceptions.json` (75 entries on 2026-11-18; 166 since B0 piece 4, 2026-11-26; each with its reason) |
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

Rules (details and reasons: review file):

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
  ψ(3770)K⁰ from their B⁺ partners by isospin (piece-2 state; since B0 piece 4, 4.6/4.7, the non-resonant
  D(\*)πℓν lines are masked, c = 0, and D₀\*ℓν is an `override` to HFLAV 2023; new actions `external`,
  `sub_decay`, `override`, `tau_ratio`); D⁻a₁⁺ from the D⁻3π total (D1); 20 % extra on the
  D_s0\* products (D2); ψ(3770)K⁺ from the per-channel products, widened for the LHCb tension (P1);
  D̄₁⁰ρ⁺ at limit/2 (G3); two wrong-flavor B± lines vetoed (G6).
- **anti-B rows** take the result of the B⁰/B⁺ conjugate; where the two blocks have different BFs,
  the corrected BF is transferred (`cp_transfer`).
- **Checks, flags only:** every measured total is checked after c (`node_not_closed`, 63 final
  states; the PDG value travels with each line in `node_info`); `resonance_mismatch`,
  `above_limit`, `flavor_twin`, `measurement_conflict`, `c_extreme`, `block_asymmetric`.

Headline numbers (exclusive lines, share of all B decays):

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
  piece 4 (4.1) keeps no rescaling, N₁ free (`docs/B0_PIECE4_REVIEW.md`).
- Largest corrections with a visible share: D(\*)D_s0\*(2317) 0.05–0.14 (D2); D⁺D⁻K⁺ 0.43 ± 0.48 and
  ψ(3770)K⁺ 0.53 ± 0.37 (P1); D̄₁⁰ρ⁺ 0.19 ± 0.19; B⁺ D̄₀\*⁰ℓν 0.35 ± 0.21 and B⁰ D₀\*⁻ℓν by isospin (piece-2 values; since 4.6/4.7 both by `override` to HFLAV 2023, c = 0.206 and 0.221).

Yield by class, percent of the PID-weighted yield (e and μ, run1 and run2, charged and neutral B):

| Region | Table | excl. SL | had. exact | had. node | had. product | had. isospin | had. limit | had. none | inclusive | PYTHIA, 0 charm | PYTHIA, 1 charm | PYTHIA, ≥ 2 charm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SR | comb, D side | 13.4 | 10.4 | 4.2 | 1.8 | 0.1 | 0.0 | 14.4 | 0.0 | 0.1 | 38.6 | 17.1 |
| SR | comb, ℓ side | 50.5 | 7.3 | 1.9 | 1.8 | 0.0 | 0.1 | 5.9 | 0.5 | 0.2 | 26.8 | 5.0 |
| SR | hadB | 0.8 | 32.1 | 10.1 | 9.2 | 0.3 | 0.0 | 25.5 | 0.0 | 0.0 | 2.2 | 19.8 |
| comb CR | comb, D side | 7.6 | 13.6 | 4.5 | 3.0 | 0.1 | 0.2 | 14.3 | 0.0 | 0.1 | 42.8 | 13.8 |
| comb CR | comb, ℓ side | 45.3 | 9.6 | 2.2 | 2.5 | 0.0 | 0.1 | 6.4 | 0.6 | 0.2 | 28.2 | 4.8 |
| comb CR | hadB | 0.6 | 21.5 | 9.1 | 7.0 | 0.3 | 0.0 | 31.6 | 0.0 | 0.0 | 5.1 | 24.8 |
| WC | comb, D side | 7.0 | 10.8 | 3.7 | 3.0 | 0.1 | 0.4 | 14.3 | 0.0 | 0.1 | 50.5 | 10.1 |
| WC | comb, ℓ side | 76.4 | 5.0 | 1.0 | 1.5 | 0.0 | 0.0 | 3.9 | 1.1 | 0.1 | 7.8 | 3.2 |
| WC | hadB | 6.0 | 12.9 | 3.5 | 3.3 | 0.0 | 0.3 | 14.3 | 0.0 | 0.0 | 51.8 | 7.8 |

- "had. none" (hadronic exclusive lines without a PDG measurement) is 14–32 % of the yield and is
  the subject of piece 3, together with the PYTHIA columns.

Still open from piece 2, to be taken up later (*update 2026-11-27:* the first two items are settled: the
gap modes by B0 piece 4, 4.7 (non-resonant D(\*)πℓν masked, D(\*)ηℓν and D(\*)ππℓν to the Belle II xwiki
table, the M2 entries removed); N1 by piece 3, 3.3 (c = 1 ± 1); `docs/B0_PIECE4_REVIEW.md`):

- Semileptonic gap modes (non-resonant D(\*)πℓν, D(\*)ππℓν, D(\*)ηℓν): the Belle II recommendation
  will replace M2 and the remainder values of the Dππℓν lines.
- N1: the uncertainty of lines with no PDG entry at all (proposed: the `unmeasured` convention,
  c = 1 ± 1); piece 3.
- Totals that stay above PDG by construction and are flagged, not forced: B⁰ → J/ψK⁰π⁺π⁻ (2.8×, G7),
  B⁰ → D⁰D̄⁰K⁺π⁻ (1.6×), the D(\*)πℓν totals (M2).
- Shapes: the decay file's phase-space lines do not describe the measured resonance content
  (amplitude analyses of D̄⁰π⁺π⁻, D⁻π⁺π⁺, D⁺D⁻K⁺, ψ(2S)K⁺π⁺π⁻); c corrects rates only.

**Piece 3 (proposal of 2026-11-18; DONE 2026-11-20, decisions and summary in `docs/B0_PIECE3_REVIEW.md`): exclusive modes without a measurement.**

Facts (from `b_mode_pdg_table.csv` and `b_mode_pdg_review.csv`):

| Hadronic exclusive lines without a PDG measurement | B⁰ | B⁺ |
|---|---|---|
| all (class none, of which `unmeasured`: feeding a measured total) | 8.2 % of all B decays (0.3 %) | 8.0 % (0.2 %) |
| two open-charm hadrons (b → cc̄s: D(\*)D̄(\*)K\*, D_s(\*)D(\*)π(π), D\*\*D_s(\*)) | 6.7 % | 6.7 % |
| one open-charm hadron (D\*\*ρ, ...) | 0.7 % | 0.5 % |
| charmonium | 0.5 % | 0.5 % |
| no charm | 0.3 % | 0.2 % |

- In the samples they are 14–32 % of the yield ("had. none" above) and almost all double charm. The
  largest lines are among the modes that make 95 % of the exclusive hadronic yield in 34–36 of the
  72 tables: B⁺ → D̄⁰D⁺K\*⁰ (line 4221, up to 49 % in a small WC table), D_s⁺D⁻π⁺ (4189, 19 %),
  D̄\*⁰D⁺K\*⁰ (4222, 12 %), D_s\*⁺D⁻π⁺(π⁰) (4191, 4196, 11 %), D̄₂\*⁰D_s⁺ (4186, 10 %), B⁰ → D⁻D⁺K\*⁰ (669, 8 %).
- The decay file gives no source for almost all of them (no comment on 1716 of 1729 lines; a few
  say isospin, "assumed" or "set at the limit"). Many sit at round values (2.5·10⁻³, 5·10⁻³).
- They are the exclusive counterpart of the PYTHIA ≥ 2 charm decays (N₂): both are b → cc̄s.

Proposal, to discuss point by point:
1. **One class for unmeasured b → cc̄s.** Treat the exclusive double-charm lines without a
   measurement and the PYTHIA ≥ 2 charm decays as one class with one scale factor (N₂ extended),
   instead of fixing the exclusive part at c = 1. Otherwise N₂ measures only the PYTHIA part while
   an equally unknown, larger exclusive part is held fixed.
2. **Constrain the sum, not the lines.** Inclusive measurements bound the total: B(B → D D̄ K X)
   (BaBar 2011: 3.7 % for B⁰, 4.1 % for B⁺ over all measured D(\*)D̄(\*)K), B(B → D_s X), B(B → D D̄ X)
   (upper-vertex charm), the number of charm hadrons per B. A loose prior on the class total from
   these, and a shape freedom (e.g. the exp(a·(n − n̄)) slope, or D(\*)D̄(\*)K\* vs D_s D(\*)π(π)
   split), would replace per-line guesses.
3. **N1 (per-line uncertainty).** For the lines kept individually (single charm, charmonium,
   charmless: about 1.5 % of B decays), the `unmeasured` convention c = 1 ± 1, unless a symmetry
   gives a better estimate (isospin partner measured: the `isospin` action already exists).
4. **Checks before deciding.** Isospin and SU(3) relations between the large double-charm lines and
   measured modes (e.g. D̄⁰D⁺K\*⁰ against the measured D̄⁰D⁺K⁰ and the K\*/K ratio in D(\*)D̄(\*)K),
   and the inclusive totals above against the decay file's sums (exclusive + PYTHIA).

**How another Belle II analysis models the same background (BELLE2-NOTE-PH-2025-051 v0.4, B → X_sγ
with hadronic tagging, MC15rd; section 6.3, tables 18 and 19; read 2026-11-18).**

- *Method.* Signal-side B decays are corrected mode by mode: to the latest measurement, or to the
  release-9 decay-file value ("Rel9/Rel6", with 100 % uncertainty); non-resonant D(\*)nπ modes are set
  to 0, following the two tag-mode notes (their refs. [20, 21], the notes read for G3/G4). Everything
  not corrected ("unmatched", too fragmented to match) is scaled by one common factor that keeps the
  number of BB̄ events fixed (≈ 1.2) and its normalization floats in the signal fit. Every corrected
  mode gets its own nuisance parameter (its +1σ weight as a template variation): 79 in all (35 B⁰,
  44 B⁺). They checked that the unmatched uncertainty covers the shape difference to the old
  (release-6) model.
- *Comparison with our c.* Where both use a measurement the weights agree: B⁰ → D D_s0\* 0.142 (ours
  0.143), B⁺ → D̄⁰ρ⁺ 0.698 (0.72), D\*⁻a₁⁺ 0.99 (1.01), D̄\*⁰a₁⁺ 0.96 (1.04). Their Rel9/Rel6
  factors reproduce our rel08 values for the modes the tag-mode notes changed (e.g. D⁻a₁⁺ 1.786 ×
  0.6 % = 1.071 % = our line 697; D₁⁻π⁺ 9.3 × 0.01 % = 0.093 % = line 736, assuming round release-6
  values): our MC16 decay file already has these updates.
- *New information.* B⁰ → D\*⁻ηπ⁺ and B⁺ → D̄⁰ηπ⁺ were measured by Belle and Belle II (their ref.
  [22], BELLE2-PUB-PH-2025-024, a JHEP draft, v12, provided by the user on 2026-11-18; not on arXiv
  or INSPIRE, not in PDG). Their weights are 0.0899 (D\*⁻ηπ⁺), 0.15 (D̄⁰ηπ⁺) and, with 100 %
  uncertainty, 0.0821 (D⁻ηπ⁺) and 0.161 (D̄\*⁰ηπ⁺); in their MC15 sample these final states came
  from PYTHIA8 (note line 685–686), at an implied rate of about 3·10⁻³. Our rel08 decay file has
  explicit phase-space lines at 2.56·10⁻⁴ (B⁰, lines 732, 733) and 4·10⁻⁴ (B⁺, 4269, 4293),
  commented "Limit provided to invalidate eta as a candidate for SL gap (to be measured)", class
  none. *Correction (2026-11-18):* an earlier version of this paragraph said our lines were 6–12
  times too high; that was wrong. With the paper in hand, line 733 is 8 % low (c = 1.09 ± 0.12) and
  line 4269 is 30 % low (c = 1.43 ± 0.13); the small weights of the X_sγ note correct their much
  larger PYTHIA rate, not our values. Details and the open decision: P5 in
  `docs/B0_PIECE2_RECORD.md`, section 5i. The paper also limits the D\*\*/D′ → D(\*)η part
  (B⁰: < 3.1·10⁻⁵ against a naive (4–8)·10⁻⁴ needed for the gap) and concludes that B → D(\*)ηℓν is
  unlikely to fill the semileptonic gap; this bears on the D(\*)ηℓν lines (387, 388, 411, 412 at
  2.17·10⁻³ and 4022, 4023, 4049, 4050 at 2.01·10⁻³, c = 1 now), which wait for the gap-mode
  recommendation.
- *For pieces 3 and 4.* Their "unmatched" class with a free normalization is our piece-3 point 1
  (one class for the unmeasured modes, normalization free), applied to everything not matched,
  single and double charm alike. Their one-nuisance-parameter-per-corrected-mode is one answer to
  the piece-4 question "c as weights or as prior widths": nominal weights plus a ±1σ template per
  mode. A validation of the same kind (the unmatched uncertainty must cover the change to an older
  decay-file model) would be a cheap check for us too, if the MC15 (release-6) decay file is at hand.

---

## Part C: global K_L check (AGREED as a separate track)

### C.1 Why global

- K_L come from D decays, from fragmentation and from B decays. So every component is affected:
  signal, normalization, fakeD, continuum, combinatorial, hadronicB_secondaryL, fakeL and fakeTracks.
- An escaping K_L adds missing mass. A Dℓν event with a tag-side K_L, for example, moves to higher
  M²miss, toward Dτν. A K_L problem would therefore matter for the SR fit itself.
- So K_L is not a parameter of the comb model.

### C.2 Sources, and which sample sees them

| Source | On-resonance (all components) | Off-resonance |
|---|---|---|
| D decays (c → s, D → K_L X) | yes | yes (cc̄ events) |
| strange-quark production in fragmentation | yes | yes |
| detector response to a K_L (partial calorimeter deposits entering the ROE) | yes | yes |
| B-decay specific: b → cc̄s strangeness, B → D K⁰ X, kaon content of PYTHIA B decays | yes | no |

Most kaons in B decays come from c → s, so the first row is probably the largest source. A K_L
effect seen on-resonance but not off-resonance would point to the last row.

### C.3 Why q² < 3 alone isn't enough

- In q² < 3, Dτν is forbidden (q² < m_τ²). There, MC overshoots data at M²miss > 0 (August slides),
  which is attributed to D\*ℓν / D\*\*ℓν.
- Too many K_L in MC would give the same symptom. Without a direct K_L observable
  (`B0_nROE_NeutralHadrons_my_mask` was dropped as mismodeled), that sample alone can't separate the
  two explanations.
- Combining samples with different mixtures can:

| Sample | K_L sources | Signal side |
|---|---|---|
| off-resonance | D decays, fragmentation, detector; no B decays | no D\*/D\*\* feed-down |
| q² < 3 | generic tag-side B (all sources) | mostly Dℓν |
| D\* veto region | the same tag side | mostly D\*ℓν |

### C.4 Steps

**K1. Sensitivity (MC only).**

- Reweight every MC event by (1 + ε)^`nMC_K_L`, with ε = 10–20 %. A plausible size comes from
  comparing the generator's inclusive D → K⁰ X rates with the PDG values.
- Compare the M²miss shapes in the SR, q² < 3, the D\* veto region and off-resonance, and the shift
  of the Asimov R(D).
- If the shift is small compared with the other systematics, assign it as a systematic and stop.
  Otherwise go to K2.

**K2. Data.**

- Fit off-resonance, q² < 3 and the D\* veto region together, with one K_L factor and one D\*/D\*\*
  feed-down factor.
- The same K_L factor everywhere means a global effect. A difference between on- and off-resonance
  means it is specific to B decays.

**K3. Output.** One of:

- a global MC correction, registered next to PID in the MC corrections and applied to all components
  wherever MC is loaded;
- a systematic variation on all templates.

### C.5 Connections to the other parts

- **Part B:** the comb model has no K_L parameter. K1 runs before the comb model is fitted to data,
  so those fits don't absorb a K_L effect. A K3 correction is a fixed input to the comb tuning, like
  PID.
- **Part A:** with a correction, the D_M-sideband and off-resonance measurements are redone.
- **SR fit:** the correction or the systematic applies to every template.
- **The q² < 3 overshoot at M²miss > 0:** K2 tells how much of it is K_L rather than D\*/D\*\*.
- **Code:** keep `nMC_K_L` when loading (the module's list of kept columns).

### C.6 Limitations and ntuple variables

- The reweighting changes how many K_L there are, not how the detector responds to each one. With the
  current ntuples, the detector side can only be probed through its overall effect off-resonance.
- `nMC_K_L` is enough for K1. STATED: it counts all K_L in the event, regardless of acceptance.
- STATED: extra K_L variables will be added to the reconstruction only if K1 shows that K_L matters.
- If K1 shows that K_L matters, add these in a single ntuple production:
  - the K_L ancestry (mother and grandmother PDG), to attribute the source and attach a correction to
    the right decay step;
  - momentum and polar angle;
  - if possible, whether it produced a calorimeter cluster that entered the ROE, and that cluster's
    energy.
- Truth E or p alone adds little.

---

## Notes: variables that may be needed later

| Variable | Needed for | When to add |
|---|---|---|
| `nMC_K_L` (kept at load time) | K_L sensitivity (C1) | now; already in the ntuples (counts all K_L in the event) |
| `B0_nROE_Tracks_my_mask` (kept at load time) | nROE term of the tuning, H1 fingerprint | now; already in the ntuples |
| `D_CMS_p`, `ell_CMS_p` separately (kept at load time) | tuning variables, H1/H3 fingerprints | now; already in the ntuples |
| `ell_genMotherPDG`, `D_genMotherPDG`, `D_genGMPDG`, daughter lists → truth class codes at load time | composition study, model parameters | now; already in the ntuples |
| K_L ancestry (mother / grandmother PDG) | attribute K_L to its source, correct the right decay step | only if C1 shows K_L matters |
| K_L momentum and polar angle | K_L spectrum and detector-response studies | only if C1 shows K_L matters |
| calorimeter cluster from the K_L entering the ROE (flag, energy) | K_L detector response | only if C1 shows K_L matters; if feasible |
| number of daughters of the ancestor B, and 10 daughter slots instead of 7 | detect truncated daughter lists (7 non-photon daughters in 3.5–6.5 % of comb candidates); a hidden 8th daughter could be a second charm hadron | with the next reprocessing |
| signed PDG code of the ancestor B | B flavor (unknown for 0.3–1.9 % of neutral-B candidates; 34 final states differ between the B⁰ and B̄⁰ blocks) | with the next reprocessing |
| daughter list of the ROE's (tag-side) B ancestor | apply B-decay parameters to the tag side of all components | with the next reprocessing: covered by the event-level truth of both B (decision 4.8; `docs/NEXT_REPROCESSING.md`) |
| true four-vectors of both B and their daughters; MCAmbulance and HAMMER inputs; `mcDaughter(0, M)` | gap-mode reweighting (4.7), form-factor and lineshape weights for every semileptonic B decay (4.8) | with the next reprocessing (`docs/NEXT_REPROCESSING.md`) |

New reconstruction variables are requested together, in one reprocessing, because reprocessing is
the expensive part.
The list to act on is `docs/NEXT_REPROCESSING.md` (also flagged in `Recon_scripts/2_Reconstruction.py`).

## Reasoning behind the main choices

Short motivation for each decision, so the "why" survives with the "what".

**Part A**

- *Unbiased FOM estimator:* the plain s²/n gains p(1−p) per bin from MC fluctuations alone, which
  moves the optimum; the factorial-moment form removes this exactly.
- *Optimize on half A, choose on half B:* every search picks its own best fluctuation; only an
  independent half can compare methods fairly.
- *CR systematics in the target:* the statistical FOM alone prefers loose cuts that keep poorly
  modeled backgrounds; with n and δ the optimum moves to where the MC can be trusted.
- *n = max(|R−1|, σ_R):* the measured offset already contains the statistical scatter; adding σ_R
  again would count it twice.

**Part B**

- *Target = uncertainty of the SR comb prediction:* the CR exists to predict the SR, so it should be
  judged by how well it does that, not by its purity alone.
- *MC-only target:* choosing the cut without looking at CR data keeps the later data fit unbiased.
- *Priors on contaminations:* with zero width, a mismodeled contamination is silently absorbed into the
  BBbar weights.
- *Wrong-charge sample:* a sample with a different mix of the same physics adds equations; a model
  that only works in one mix is fitting the sample, not the physics.
- *Parameters attached to decay steps:* the generator multiplies the probabilities of each step, so
  such corrections multiply exactly and transfer between samples.
- *Regularization:* classes with similar shapes are degenerate; unregularized weights trade against
  each other (the 2.1 and the zeros) and do not transfer.
- *Priors from the decay table and PDG:* measured modes are known; letting them float turns them into
  shape knobs.
- *Fingerprints before fits:* comparing predicted patterns with existing data/MC plots identifies the
  missing physics without tuning anything on data.

**Part C**

- *K_L outside the comb model:* K_L affects every component through the ROE; fitting it in the comb CR
  would make the comb parameters absorb a global effect.
- *Several samples for K_L:* in q² < 3 alone a K_L excess looks like D\*/D\*\* feed-down; samples with
  different mixtures separate them.
- *Sensitivity first (K1):* it decides cheaply whether the data study and new ntuple variables are
  worth doing.

## Appendix A: discussion pieces

| # | Piece | Your questions | Status |
|---|---|---|---|
| 1 | What a model and its parameters are | Q4 | AGREED, including overlapping factors; K_L moved to Part C |
| 2 | Why the current parameters misbehave; regularization | Q3.2 | discussed (mostly clear; revisit if needed) |
| 3 | Priors: role in the fit, where the numbers come from; improving the measured list | Q3.1, Q2 | AGREED: decay-table parser + automatic PDG matching (PDG Python API) to classify modes (exclusive measured / exclusive estimated / PYTHIA), get BF_MC and per-mode c_k ± σ_k; r_meas and r_SL priors as yield-weighted combinations. Scripts to be written together when coding starts (decay-table format and ancestor-daughter truth variables need care) |
| 4 | Where the generator might be wrong, how to test it, how RS and WC help | Q3.3, Q5 | AGREED (B.10) |
| 5 | The Fisher matrix, for both the tuning design and the cut optimization | Q6 | AGREED: one Fisher tool; Use A = model design (cut fixed), Use B = CR cut optimization (model fixed); first validated against the existing HESSE errors |
| 6 | Order of work: pre-tuning → cut optimization → final tuning | Q1 | AGREED: the cut target needs a model (parameters) and u, the model needs data in a CR → pre-tune at the baseline CR, optimize the cut (MC only), final tuning in the new CR; the final tuning re-tests the model, and if it fails, one more iteration from B5 |
| 7 | Validation: cross-predictions, WC with the SR cut, tag side | Q7 | AGREED: validation ladder V1–V5 with pass criteria fixed beforehand; u = Δ / D; tag-side variables only if the check in the normalization-rich regions matches the H1 fingerprint |

## Appendix B: key cuts and samples

| Name | Definition |
|---|---|
| `lgb_tight` (SR) | `sig_prob>0.52 and fakeD_prob<0.13 and continuum_prob<0.11` |
| `lgb_loose` | `sig_prob>0.2 and fakeD_prob<0.15 and continuum_prob<0.5 and combinatorial_prob<0.6` |
| `lgb_comb` | `fakeD_prob<0.15 and continuum_prob<0.5 and combinatorial_prob>0.5` |
| `common_cut` (tuning) | `1.855 < D_M < 1.885 and fakeD_prob < 0.1 and sig_prob < 0.1` |
| D_M signal window | `1.855 < D_M < 1.885` |
| D_M sidebands | `D_M < 1.85 or 1.9 < D_M` |

| Sample | Trees |
|---|---|
| right-sign, candidate level | `B0_e`, `B0_mu` |
| wrong-charge | `B0_wc_e`, `B0_wc_mu` |
| current comb CR (tuning input) | `MC_{e,mu}_comb`, `Data_{e,mu}_comb` in `Samples/4S_{run}_deimos_BDT_{e,mu}_3.root` |
