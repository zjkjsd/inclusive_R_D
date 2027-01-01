# The BBbar fit: tuning in the control regions and propagation to the SR

> **Complete technical version.** Start with the short page: [../BBBAR_FIT.md](../BBBAR_FIT.md).

Last updated: 2026-12-28. Earlier changes: git history of this file and `DECISIONS_LOG.md`.

**How to read this file.** It says *how the BBbar model is fitted and how its uncertainty reaches the SR*: the
tuning fit (regions, terms, components, likelihood, minimizer, checks, outputs), the uncertainty of the per-line
corrections c (source model M4, propagation M5), the first fit on data (M6) and the Fisher tool of step B4.
Big-picture tables first, then numbered sections by topic, each opening with a short context paragraph; details
last. Fit terms (deviance, Asimov, Fisher information, HESSE, normsys, eigen-NP, transfer, ...) are defined in
section 1.2; the summary and the tables above it use them as labels. Status labels (DONE, AGREED, STATED, PROPOSED, OPEN) as in `docs/details/README.md`. Point ids
(M4.2, M5.3, M6.7, design topic 5, ...) label the dated record of each decision in `DECISIONS_LOG.md`.
"Design review section n" and item ids I2, I8, I11 cite the design-time review of Part B (retired; see `DECISIONS_LOG.md`, "How to read"); their
records are in `DECISIONS_LOG.md` under the same labels, the I8/I11 procedures in `PART_B_PLAN.md`.
Elsewhere: what the model is (classes, parameters, priors, evidence, fit ranges, composition) →
`BBBAR_MODEL.md`; how each c and σ_c is derived → `DECAY_TABLE_AND_PDG.md`; steps B1-B10, B3 diagnostics,
B7 cut, validation ladder → `PART_B_PLAN.md`; physics and MC categories → `ANALYSIS_CONTEXT.md`.

## Summary

- **What the fit does.** It compares the MC with the data in two control regions, CC-comb and WC-comb, and
  finds the values of the 22 fitted parameters (10 of the BB̄ model, 12 of the other components) that make
  them agree, within their priors. Each lepton channel (e, μ) has its own histograms; the physics parameters
  are shared by both. Nothing is fitted in the SR and no SR data are looked at.
- **How it compares.** Three-dimensional histograms (`kinematic-3d`: p\*_D, p\*_ℓ and the angle between them), in the D_M window and in the D_M
  sidebands, are compared bin by bin with a Poisson likelihood. The limited MC statistics widen each bin
  (Barlow-Beeston-lite), the priors add penalties, and Minuit finds the minimum and the covariance.
- **What reaches the SR.** The tuned parameters and their covariance (the *parameter block*), and the effect
  of the uncertainties of the fixed per-line corrections c (the *c block*). The c are not fitted: their
  uncertainties are described by a linear source model (M4: c = a₀ + A z), propagated analytically through the
  linearized fit into the SR templates (M5; toys only check it) and condensed into a few nuisance parameters (eigen-NPs) for the SR fit (B10).
- **Status (2026-12-28).** The nominal tuning `..._nominal_b7_pid2_trim_fdtilt` is final on the present ntuples (trim-run): usable, V1 to V3 passed or accepted, V4 carried as
  u × D, V5 passed. The fit of R(D⁺) and R(D\*) (section 7.5) runs on Asimov data. Sections 10 and 11 describe the first runs (December 4-6) and are history.

## Big picture

### Fit setup at a glance

| Item | Setting | Section |
|---|---|---|
| Regions fitted | CC-comb + WC-comb (`bbbar_io.CR_REGIONS`); WC-tight only validates the tuning; SR only receives | 2.1 |
| D_M intervals | window `1.855 < D_M < 1.885`, sidebands `(D_M < 1.85) or (1.9 < D_M)`: two terms per region and channel | 2.1 |
| Lepton channels, runs | e and μ in one joint fit, physics parameters shared; run1 + run2 summed | 2.1 |
| Terms | 8 Poisson terms `<region>_<win\|sb>_<channel>` | 2.1 |
| Variables, bins | `kinematic-3d` (p\*_D, p\*_ℓ, cos θ\* between them; B4, set in `bbbar_settings.json`); the first runs used `kinematic-2d` (B0_recMissM2 × p_D_l) | 2.2 |
| Bin mask | raw MC count (all components) ≥ 1 (1382 bins in the first run) | 2.2 |
| Event weight | PID weight × 0.25 (MC = 4 × data) × model weight × group scale | 2.3 |
| Model parameters | all 13 M2/M3 parameters with their priors (`BBBAR_MODEL.md`, "Parameters at a glance"); ν_nonres in [0, 1] in two stages. Since trim (2026-12-26) five of them are held at their prior centers: k_d1, k_etapipi, θ, r_s, ν_nonres | 2.8, 3.4, 5.3 |
| fakeD | free, one per region and channel (4), fixed by the D_M sideband terms | 2.5 |
| fakeD p\*_D tilt | free, one per region and channel (4), factor 1 + t·(p\*_D − 1 GeV); nominal since tilt-nominal (2026-12-18; settings `fakeD_tilt`, tag `..._nominal_fdtilt`) | 2.5 |
| qq̄ (continuum, qq̄ fake D, qq̄ fakeTracks) | normsys, one per region and channel (4), width from off-resonance data (5a) | 2.5 |
| fakeTracks (BB̄) | normsys, one per channel (2), width 20 %; fixed at the MC yield since trim (2026-12-26) | 2.5, 2.8 |
| Signal and normalization modes, hadB, fakeL | weighted by the model, no separate prior | 2.5 |
| Fitted in total | since trim (2026-12-26): 22 = 12 free + 10 with a prior; with the tilt (2026-12-18 to trim): 29 = 12 free + 17 with a prior; before (kinematic-3d, mx, 2026-12-16): 25 = 8 free + 17 with a prior; 12 p\*_D parameters of the other forms fixed; 24 in M5 (ν_nonres held, own NP since nu-np) | 2.8, 9.2 |
| Likelihood | Poisson deviance + Barlow-Beeston-lite (closed form) + priors | 3 |
| Minimizer | iminuit MIGRAD → restarts (strategy 2, safe Gauss-Newton, SIMPLEX), best attempt kept, HESSE; MINOS optional | 5 |
| Fit ranges | physical limits (every event weight ≥ 0) in the data fit; none in the Asimov closure | 5.2 |
| Checks | Asimov closure before the data fit; optional Poisson toys; usable flag | 6 |

### Outputs at a glance

| File | Written by | Content | Commit? | Status |
|---|---|---|---|---|
| `BBbkg_weights/continuum_priors.json` | `scripts/5a_continuum_priors.py` | off-resonance data/MC per region cut and channel | yes | DONE 2026-12-04 |
| `Samples/dec/c_common_sources.json` | `scripts/tools/bbbar_toys.py` | 19 common σ_c components (M4.2) | yes | DONE 2026-12-02 |
| `BBbkg_weights/bbbar_tuning_<tag>.json` | `scripts/5_BBbkg_tuning.py` | config, binning, status, parameters, correlation, terms, closure, norms | yes (analyst) | first run NOT USABLE; rerun pending |
| `BBbkg_weights/bbbar_tuning_<tag>_terms.csv` | same | data and prediction before/after per term and bin | yes | same |
| `Notebooks/Plotting/plots/bbbar_tuning/bbbar_tuning_<tag>.pdf` | same | one US Letter page per term | yes (M6.4 P2) | same |
| `BBbkg_weights/bbbar_c_nps_<tag>.json` | `scripts/5b_BBbkg_c_propagation.py` | Fisher matrix, covariance, c and parameter eigen-NPs | yes | DONE (joint e + μ, 2026-12-04) |
| `BBbkg_weights/bbbar_c_nps_<tag>_yields.csv`, `_validation_<setup>.csv` | same | yield change per NP, SR term, component; validation refits | yes | DONE; the superseded per-channel `_validation_e/_mu.csv` were deleted 2026-12-08 (user) |

Default tag: `kinematic-2d_CC+WC_run1+run2`. Only aggregated numbers are committed; ntuples are never passed to
agents (Belle II rule, user 2026-12-02): the analyst runs every script that reads them.

### Decisions at a glance

One line each; the dated facts and options are in `DECISIONS_LOG.md` under the point id.

| Point | Decision (current) | Status, date | Reason (one line) | Section |
|---|---|---|---|---|
| 4.1 (b3) | c fixed in the tuning; σ_c propagated through the linearized tuning into SR eigen-NPs | AGREED 2026-11-24; DONE via M4/M5 | keeps measured BFs from acting as shape knobs (1.1) | 1.1, 8.1 |
| 4.2 (b) | each c = named sources: construction correlations + common components | AGREED 2026-11-25 | right absolute yield σ and right transfers | 8.1 |
| design topic 5 | one Fisher tool: Use A (B4, model design), Use B (B7, cut), validated against HESSE | AGREED | same quantity serves both uses | 12 |
| M3 (fit part) | s_gap evaluated only on the ntuples (mode tables carry no momenta); range from the toy maps; flagged near its limit | DONE 2026-12-01 / flag 2026-12-05 | → `BBBAR_MODEL.md`, section 6.12 | 5.2, 6.2 |
| M4.1 (b) | c linear in named sources, frozen at the nominal construction | DONE 2026-12-02 | exact for the frozen construction, fast, analytic covariance | 8.2 |
| M4.2 A1 + L1 | all 8 common-component kinds, carved out of quoted errors (f₊₋/f₀₀ added on top) | DONE 2026-12-02 | keeps quoted errors without double counting | 8.3 |
| M4.3 S1, P1, D1 | Gaussian (symmetrized), clip at 0, D_s0* one-sided, fixed seed | DONE 2026-12-02 | shape and asymmetry change < 2 % of transfer variance | 8.4 |
| M4.4 (a) | analytic covariance is the result; 1000 toys and 20 rebuilds check it | DONE 2026-12-02 | non-linear parts < 2 % of the variance | 8.5 |
| M4.5 (a) | full source model handed to M5; every truncation in M5 | DONE 2026-12-02 | exact, small, keeps named sources for B10 | 8.6 |
| M5.1 (a) | one shared objective, minimized by the tuning and differentiated by M5; linearized on Asimov MC, at the start values until 2026-12-12, at the tuned values since (5b-relin) | DONE 2026-12-02 | tuning and propagation cannot diverge | 9.2 |
| M5.2 (a) | per-event weight factors → SR histosys + normsys; yield table beside | DONE 2026-12-02 | carries shape, independent of the SR binning | 9.3 |
| M5.3 (a) | two blocks (c, parameters), each rotated to its own eigen-NPs; r_s-LHCb as a shift of the r_s prior center | DONE 2026-12-02 | keeps data-driven and c-driven directions apart | 9.4 |
| M5.4 M1, K1, R1, S1, P1 | whitened by SR bin statistics; 99 % at most 20; remainder as yield normsys; named sources kept out; one decomposition | DONE 2026-12-02 | eigenvalues rank the effect on the fit; named sources can be shared at B10 | 9.5 |
| M5.5 C1, O1, T1 | objective in `bbbar_fit.py`, propagation in `bbbar_toys.py`, driver 5b; outputs in `BBbkg_weights/`, committed | DONE 2026-12-02 | – | 9.6 |
| M5 addendum | Part A binning; Barlow-Beeston-lite; all BB̄ events weighted in the CRs; fakeD free + sidebands; qq̄ and fakeTracks normsys; PID weights everywhere | DONE 2026-12-03 | user decisions of 2026-12-03 | 2, 3 |
| M6.1 | new `scripts/5_BBbkg_tuning.py` on the shared objective; loader `bbbar_io.py`; old script to `Old_scripts/` | DONE 2026-12-04 | old script fitted the deprecated model | 13 |
| M6.2 (a) | Minuit only (MIGRAD, HESSE, MINOS optional); Optuna dropped | DONE 2026-12-04 | deviance smooth and regularized by priors | 5.1 |
| M6.3 | defaults of the setup table above; 5b follows the joint setup | DONE 2026-12-04 | physics parameters are the same for e and μ | 2.1 |
| M6.4 O1, P2, C1 | JSON + terms CSV; plots committed; Asimov closure first, optional toys | DONE 2026-12-04 | user chose P2 knowing the repository is public (recommendation was P1, an ignored folder) | 6, 7 |
| M6.5 (a) | old reweighting deprecated; `tuned_weights` helper | DONE 2026-12-04 | – | 7.2 |
| M6.6 (a) | stable rewrite of the deviance | DONE 2026-12-04 | rounding error now scales with \|μ − n\|, not n | 3.3 |
| M6.7 a1-f1 | physical limits; every attempt recorded, best kept; safe Gauss-Newton then SIMPLEX; ν ≤ 0 bins stay ∞ and named; mask ≥ 1 raw MC; ν_nonres in two stages | DONE 2026-12-04; findings 2026-12-05 (k_etapipi ≤ 1.6, s_gap range kept and flagged) | the first data fit ran into negative weights | 5 |
| M6.8 a1-f1 | usable flag with reasons; at/near-limit flags; strict JSON; status on plots; data fit runs after a failed closure but is not usable; `tuned_weights` refuses an unusable fit | DONE 2026-12-05 | the first run's outputs did not mark its failure | 6.2, 7 |

## 1. Role of the fit and terms

*Context.* The model (`BBBAR_MODEL.md`) is a rule from MC truth to an event weight with 13 parameters. This
file covers the next two links of the chain **model → fit → SR**: the fit sets the parameters with the
control-region data, and the propagation turns what is not known about the result into a prior for the SR fit.

### 1.1 What the fit is for (AGREED, design review section 1, 4.1 b3, M5 context)

- **Two uses of CC-comb** (STATED, design review): if CC-comb is pure enough it could be a channel of the SR fit;
  otherwise the correction measured there is applied to the SR MC and its uncertainty becomes the SR prior. For
  the expected uncertainty both are the same as long as the prior keeps the correlations of the fitted
  parameters. The chosen way: fit in the CRs, propagate.
- **The chain** (M5 context, 2026-12-02): (1) the parameters are fitted in CC-comb and WC-comb with every
  decay-file line at its nominal c; (2) the same weights are applied to the comb + hadB MC of the SR templates
  (B10); (3) the weights are not exact, so the SR comb + hadB templates get a prior made of a few NPs: the
  covariance of the tuned parameters (parameter block) and the effect of σ_c (c block).
- **Why c is not fitted** (4.1 b3): a measured BF floating in the fit becomes a shape knob; its uncertainty moves
  a transfer by only 0.4-0.8 %. A c that moves changes the CR prediction; the refit absorbs most of it; what
  survives in the SR is the *transfer* (term: `BBBAR_MODEL.md`, section 3.3).
- **Why priors and contamination nuisances** (design review section 12): classes with similar shapes are
  degenerate and trade against each other without priors; a contamination with zero width would be silently
  absorbed into the BBbar weights.
- **Previous tuning (replaced, M6.1).** `Old_scripts/5_BBbkg_weights_optuna_minuit.py`: CC-comb only, per
  channel, 5 free n-body class weights, no priors, no MC-statistics term, no BCS, fixed fakeD factors 0.87
  (run1) / 1.0 (run2) (obsolete, user 2026-11-30), Optuna then Minuit; its objective (2D deviance + α × nROE
  shape deviance) counts every event twice, so its HESSE is not a covariance. Nominal e result: deviance 713 =
  451 (173 bins in 2D) + 262 (15 nROE bins); weights and correlations: `BBBAR_MODEL.md`, section 1.2. Outputs
  `BBbkg_weights/best_bbbar_weights_*.json` (6 files) were deleted 2026-12-08 (OUT-CLEAN; in the git history).

### 1.2 Terms used in this file

| Term | Meaning |
|---|---|
| term | one histogram of the fit: a region, a D_M interval and a channel (e.g. `CC-comb_win_e`), with its bins and weight α |
| ν, n | prediction (expected data events) and data count of one bin |
| Poisson deviance | D = 2 Σ_bins [ν − n + n ln(n/ν)] = −2 ln of the Poisson likelihood ratio to a perfect fit; 0 when ν = n; minimizing D maximizes the likelihood. Minuit `errordef = 1` |
| prior penalty | −2 ln of a prior, added to D (forms: `BBBAR_MODEL.md`, section 6.1) |
| normsys | a nuisance θ_k that scales a component by (1 + width × θ_k) with penalty θ_k², so 1 σ = the width. pyhf's normsys uses (1 + width)^θ instead (check at B10) |
| histosys | a nuisance with an up and a down template per bin (pyhf) |
| Barlow-Beeston-lite (BB-lite) | one factor γ per bin on the total prediction with a Gaussian prior whose width is the relative MC-statistics uncertainty; its best value has a closed form, so it adds no fit parameter (section 3.3) |
| Asimov data set | the MC prediction at the start values used as if it were data (no fluctuations); a fit to it must return the start values |
| Fisher information F | expected curvature of −ln L: F = Σ α Jᵀ V⁻¹ J + ½ ∇²(prior penalty), J = ∂ν/∂θ, V = bin variance; C = F⁻¹ is the expected covariance ("expected σ" = √diag C) |
| Gauss-Newton | minimization step δθ = F⁻¹ [Σ α Jᵀ V⁻¹ (n − ν) − ½ ∇ prior]; exact on Asimov data, used by M5 and the tests |
| MIGRAD, SIMPLEX, HESSE, MINOS | Minuit's gradient minimizer, its derivative-free minimizer, its covariance from the numerical second derivatives at the minimum, and its asymmetric (profile) errors; EDM = estimated distance to the minimum |
| closure | fit of the Asimov data set: must return the start values with HESSE errors equal to the expected σ |
| pull | (data − prediction)/√V per bin; *prior pull* = (fitted − prior center)/prior σ per parameter |
| eigen-NP | an eigenvector of a covariance scaled by √eigenvalue: an independent unit-Gaussian nuisance for the SR fit (`bbbar_c_eig_k`, `bbbar_par_eig_<setup>_k`) |
| c block / parameter block | SR prior parts from σ_c (refit included) / from the covariance of the tuned parameters |
| source | an independent unit-Gaussian variable z of the σ_c model; c = clip(a₀ + A z, 0) |
| Use A / Use B | the two uses of the Fisher tool: model design with the cut fixed (B4) / cut optimization with the model fixed (B7) |
| transfer | ratio of a region's comb + hadB yield to that of CC-comb; what a c shift leaves after the refit (`BBBAR_MODEL.md`, section 3.3) |
| r_s-LHCb term | a c source that moves the r_s prior center (section 9.4) |
| node, feeder, interference term | a PDG total fed by several decay-file lines; the lines feeding it; the node's interference part (`DECAY_TABLE_AND_PDG.md`, section 5.3) |
| 16 tables | the 16 sample decay-mode files `csv_output/bbbar_modes_<tag>.csv` ({run1, run2} × {e, μ} × 4 regions; `DECAY_TABLE_AND_PDG.md`, section 3.3) |
| Part A | the SR BDT-cut study (`PART_A_SR_CUT.md`; context `ANALYSIS_CONTEXT.md`), whose binning and off-resonance method the fit reuses |
| M1 (b), piece 3, piece 5 | which σ_c are drawn (`BBBAR_MODEL.md`, section 5.5); the N₂/r_s inclusive-rate constraint (`BBBAR_MODEL.md`, section 6.5); the merge that moves the notebooks to the new weights (`BBBAR_MODEL.md`, section 8) |

Notation: some letters are reused, always by section. D is the Poisson deviance (1.2, 3), D_SR the SR miss per
source (9.2) and D the composition distance in "u × D" (12; `BBBAR_MODEL.md`, section 3.3). B is the truth shift
of the parameters (9.2, 9.7), B_SR the SR yield (12) and B the D_s0\* draw factor (8.3), besides the B mesons. F is
the Fisher matrix; the fixed histograms of 2.4 are H_g.

## 2. Fit configuration

*Context.* What the fit compares: which regions, which histograms, which events with which weights, and how
the components other than comb + hadB enter. Code: `scripts/tools/bbbar_io.py` (`build_cr_objective`,
`all_edges`, `FIT_MODELS`, `load_region`), `scripts/tools/bbbar_fit.py` (`Term`, `Part`, `Norm`,
`auto_edges`).

### 2.1 Regions, intervals, channels, terms (M6.3, M5 addendum; DONE)

- **Regions:** CC-comb and WC-comb (the B7 cut, then BCS; until 2026-12-22 `lgb_comb`; b7-cut); definitions: `BBBAR_MODEL.md`, section 2.2. The
  cut comes from `comb_cut` of `scripts/tools/bbbar_settings.json` (null = `lgb_comb`; b5-settings, 2026-12-12),
  which also holds the provisional defaults of script 5 (fit model, p\*_D forms, regions, channels, runs, tag).
  Option `--regions CC-comb` fits CC-comb alone. WC-tight is not in the tuning (user, 2026-12-04): it validates
  it. The SR is used only by M5 (MC, cut `lgb_tight` → BCS, no D\* veto as in Part A). The SR fit itself leaves out the D\* veto region (b10-dstveto, 2026-12-26; section 7.4).
- **D_M intervals:** window (`D_WINDOW = '1.855 < D_M < 1.885'`) and sidebands (`D_SIDEBANDS = '(D_M < 1.85)
  or (1.9 < D_M)'`); the sideband terms measure the fakeD normalizations.
- **Channels:** e and μ in **one joint fit** with shared physics parameters and per-channel nuisances (M6.3);
  `--separate-channels` = one fit per channel (cross-check, one JSON each, `bbbar_tuning_<tag>_sep_<ch>.json` with
  the default tag). Setup label of the
  joint fit in 5b: `e+mu`. **Runs:** run1 + run2 together; fakeD and continuum nuisances are per region and
  channel, not per run.
- **Terms:** `<region>_<win|sb>_<channel>[suffix]`; `term_channel` recovers the channel. Default: 8 Poisson terms.

### 2.2 Fit models, binning and mask (M6.3, M5 addendum 1, M6.7 e1)

| Fit model (`--fit-model`) | Terms | Use |
|---|---|---|
| `kinematic-2d` (default) | one Poisson term per region and interval on (B0_recMissM2, p_D_l) | nominal |
| `missm2-roe-2d` | (B0_recMissM2, B0_nROE_Tracks_my_mask), Poisson; nROE bins 0..13 and ≥ 14 | option |
| `kinematic-2d-plus-roe` | kinematic-2d plus an nROE *shape* term (prediction scaled to the data total, weight α = `--alpha`, default 1) | study only: every event enters twice, so the deviance is not a likelihood and HESSE is not a covariance (`config.covariance_valid` false, warning) |
| `kinematic-3d` | one Poisson term per region and interval on (`D_CMS_p`, `ell_CMS_p`, `B0_CMS_cos_angle_0_1`), fixed edges (below) | the B4 target (B4-target, coded 2026-12-08); MissM2 × p_D_l is drawn as a check at the fitted parameters (`*_check-kinematic-2d.pdf`, not fitted); the SR stays `kinematic-2d` |

The nROE term stays a study option until the origin of the nROE mismatch is known (design review I11:
off-resonance and a Dℓν-rich region; `PART_B_PLAN.md`).

- **Automatic binning** (Part A rule `bdt_cut_optimization.auto_cr_bins`, reimplemented as
  `bbbar_fit.auto_edges`; reviewer: identical edges and bin index): reference sample = the region's BCS
  candidates at the open BDT cut (CC-comb: the selected candidates, since the open CC data contain the SR; WC-comb: all WC candidates, WC-tight
  included, for the bin edges only, user 2026-12-22; b7-cut),
  data and MC together, unweighted, each D_M interval separately; per axis the
  0.1 % and 99.9 % quantiles, moved inward until ≥ 5 candidates lie beyond each edge, rounded outward to 0.5
  (MissM2) / 0.1 (p_D_l); 20 × 20 bins; overflow folded into the edge bins. SR: same rule on MC only (blind).
  `--no-data-binning` uses MC only. Every binning is written to the outputs. Example (first run): CC-comb window
  e, MissM2 −11.0 … 9.5, p_D_l 0.4 … 4.1.
- **p\*_D form** (`--pd-form`, one or several): `none`; `exp` (1 − A exp(−p/p₀), p₀ fixed); `exp-free`
  (p₀ free); `bins` (free weight per p\*_D bin of the target, pd_f5 fixed; B4-pD-bins); `power` (p^k exp(−λp);
  B4-pD-shapes); `mx` (physics form p^kt exp(−β m_X²), m_X the mass recoiling against the D, B at rest; B4-pD-mx; **the default** since
  2026-12-10, B4-mx-nominal; `--free-pd-p0` alone still gives exp-free). Several forms: fitted one after the other on the same samples, outputs `<tag>_<form>`, comparison
  `<tag>_shapes.csv` and `<tag>_shapes.pdf` (2026-12-09); with mx and bins also the p\*_D form systematic
  `<tag>_pdform_syst.csv` (section 7.3).
- **pd_p0 free** (`--free-pd-p0`): pd_A then starts at 0.5 (`--pd-a-start`), since at pd_A = 0 the fit cannot
  determine p₀ (B4-pA-start, 2026-12-09).
- **3D target edges** (B4-binning, `bbbar_io.PD3_EDGES`, `pl3_edges`, `COS3_EDGES`), the same in every region and
  D_M interval: p\*_D 0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.3, 1.7, 3.0 GeV; p\*_ℓ from a per-channel lower edge (0.1 % quantile
  of the open reference candidates of all control regions and both intervals, ≥ 5 below, rounded down to 0.1 GeV),
  then those of 0.4, 0.6, 0.9, 1.3, 1.7, 2.1, 3.0 above it (electrons ≈ 0.2 → 7 bins, muons ≈ 0.4 → 6); cosθ\* −1,
  −0.3, 0.2, 0.6, 1. The last edge stands for ∞ (overflow folded). The run prints the data per axis bin and the in-fit
  bins with < 5 data to confirm the edges (B4-binning).
- **Mask:** a bin enters if its raw MC count (all components) is ≥ 1 (`min_mc = 1`, M6.7 e1; revisit at B5).
  In the first run 170 of 1382 fitted bins predicted < 1 event; BB-lite carries their MC statistics. SR mask
  in M5: total expected events (all MC, base weights) ≥ 10 (`SR_MIN_MC`).

### 2.3 Event weights and units

- Base weight `m5_base_weight` = PID weight (`total_PIDweight`) × `MC_SCALE = 0.25` (MC luminosity is 4 × data),
  so every prediction is in expected data events. PID corrections in every region, SR included (user
  2026-12-03); no π⁰ weights. Lepton ID efficiency: two-photon table up to 1.5 GeV lab momentum for cos θ −0.682 to
  0.8829, Bhabha (e) or radiative μμ (μ) table everywhere else (pid-switch, 2026-12-24; `utilities.LEPTON_EFF_TWOPHOTON`).
- Model weight: `ModelWeights.event_weight` (`BBBAR_MODEL.md`, section 5.1). Which B decays it weights in the
  CRs and in the SR: `BBBAR_MODEL.md`, section 1.3 (`cr_sides`, `sr_sides`). The category `bkg_other_TDTl` must be
  empty: `check_other_tdtl` stops the run otherwise.

### 2.4 Prediction

Each candidate belongs to a normalization group (`bbbar_model.group_name`): `model` (no normalization),
`fakeD_<region>_<ch>`, `qq_<region>_<ch>` (every event with `B0_isContinuumEvent == 1`), `fakeTracks_<ch>`.
Per bin

  ν_i(θ) = Σ_groups s_g(θ) [H_g,i + Σ_(events e in bin i, group g) b_e w_e(θ)],

with H_g the fixed histogram of candidates without model weights, b_e the base weight, w_e the model weight and
s_g the group scale (1 for `model`; the parameter value for a free norm; max(1 + width × θ, 10⁻⁶) for a normsys).

### 2.5 Other components and their normalizations (M5 addendum 3, AGREED and DONE 2026-12-03)

Which B decays the model weights per component: `BBBAR_MODEL.md`, section 1.3.

| Component | Normalization in the fit | Parameter |
|---|---|---|
| comb, hadB | none (the model parameters) | – |
| signal and normalization modes (Dτν, D(\*)ℓν, D\*\*ℓν, gap) | none | – |
| fakeL | none; a misID systematic from the Belle II PID fake-rate uncertainty is a to-do | – |
| fakeD from BB̄ | **free**, one per region and channel, start 1, > 10⁻³; fixed by the sideband terms | `norm_fakeD_<region>_<ch>` |
| fakeD p\*_D tilt (wcsb-tilt 2026-12-18; nominal since tilt-nominal 2026-12-18, settings `fakeD_tilt`; `--no-fakeD-tilt` turns it off) | **free** 'coef', one per region and channel, start 0, ±0.6, no prior; factor 1 + t·(clip(p\*_D, 0, 2.6) − 1.0 GeV) on BB fake D | `tilt_fakeD_<region>_<ch>` |
| every qq̄ event (continuum, qq̄ fake D, qq̄ fakeTracks) | normsys, width n and shape δ from off-resonance (5a) | `theta_qq_<region>_<ch>` |
| fakeTracks from BB̄ | normsys, width 20 % (`FAKE_TRACKS_WIDTH`, user 2026-12-03) | `theta_fakeTracks_<ch>` |

- Joint e + μ, two regions: 4 fakeD + 4 qq̄ + 2 fakeTracks = 10 normalizations; with the 13 model parameters 23
  fitted.
- With `--fakeD-tilt` 4 more free parameters (29 fitted, 12 free; section 2.8); in the fit a twin Part with weight base·x (group
  `<fakeD group>|pDtilt`), so ν = norm·(H₀ + t·H₁) exactly; the twin is not in the MC-statistics variance. The
  JSON records `config.fakeD_tilt` and `fakeD_tilt_form`; `tuned_weights` applies it in the control regions (in the SR fake D is not
  weighted by the tuning); 5b records it in its NP JSON, and `pd_form_shift` and script 7 refuse to pair tilted
  and untilted inputs.
- **Study option** `--fakeD-win` (fdwin, user 2026-12-20; not nominal): one more free Norm per region,
  `win_fakeD_<region>` (start 1, > 10⁻³, no prior, shared by e and μ), on the BB fake D of the D_M **window** terms
  only, so the fake-D window / sideband ratio of each region is free. In the fit the window fake-D Parts are in the
  group `<fakeD group>|win` (tilt twin `<fakeD group>|win|pDtilt`), scaled by norm_fakeD and the tilt as before and
  by the window factor. The JSON records `config.fakeD_win` and `fakeD_win_form`; the tag ends in `_fdwin`.
  `tuned_weights` refuses such a tuning in the control regions (per-candidate weights do not know the D_M interval;
  the SR is not affected); 5b records it in its NP JSON, and `pd_form_shift`, script 7 and V4 refuse to pair it with a
  tuning without it. Purpose:
  test whether the V4 failure (v4-split-run) comes from the fake-D window / sideband extrapolation.
- **Study option** `--pv-up` (k_pv, b6-dplus-code, 2026-12-21; not nominal): fits the model parameter k_pv, the P/V
  share of PYTHIA upper-vertex charm (`BBBAR_MODEL.md`, section 6.16), from its prior centre −0.7 (prior −0.7 ± 0.3,
  range −0.999 … 0.711). Without it k_pv is fixed at 0 (in the config's fixed list) and its prior is not counted.
  The JSON records `config.pv_up` and `pv_form`; the tag ends in `_kpv`. Every rebuild of the tuning's objective
  (5b, V3, V4, toys, scans, cut scan) starts k_pv at −0.7 (`bbbar_io.tuning_settings`, the BB-lite variance is built
  at the start); `tuned_weights` applies the tuned k_pv (per-candidate label `upv`); 5b records it, and
  `pd_form_shift`, script 7 and V4 refuse to pair it with a tuning without it. `--no-prior k_pv` needs `--pv-up`;
  `--fix k_pv` with `--pv-up` is refused.
- **Study option** `--dplus-up` (k_dpup, b6-dplus-diag, 2026-12-21; a one-off diagnostic, never nominal): fits a free
  factor 1 + k_dpup (no prior, start 0, range −0.999 … 4) on every candidate whose D is a true upper-vertex D±
  (`BBBAR_MODEL.md`, section 6.17). Allowed only with CC-comb among the regions (CC-only, joint); without the option
  k_dpup is fixed at 0. The JSON records `config.dplus_up` and `dplus_up_form`; the tag ends in `_dpup` (after
  `_kpv`). In V4 it is shared like a model parameter: CC → WC uses the CC-only value and its error, WC → CC uses 0,
  so a `--dplus-up` CC-only tuning pairs with a plain WC-only one. 5b, the cut scan (9), the SR templates (7),
  `pd_form_shift` and SR weights refuse such a tuning; `tuned_weights` in a control region applies it (script 14).
- A Norm may carry a **shape term** δ: a relative per-bin variance (δ ν_group)² added to the bin variance (as in
  Part A's control regions); used for qq̄.
- Replaced: the design-time contamination priors (5 % Dℓν/D\*ℓν, 15 % Dτν/D\*τν, 30 % D\*\*τν, 50 % D\*\*ℓν +
  gap, 20 % fakeL; design review section 3) were superseded on 2026-12-03 by this table; the fixed fakeD
  factors 0.87 / 1.0 by the free fakeD normalizations (design review I2: obsolete; the sidebands measure
  fakeD in the same fit).

### 2.6 Continuum priors (`scripts/5a_continuum_priors.py`; user proposal, AGREED and DONE 2026-12-03)

Off-resonance data vs MC measured once per region cut with Part A's machinery
(`bdt_cut_optimization.load_candidates` with the beam-energy correction to the Υ(4S) energy, PID weights on MC,
MC × 0.25; `offres_cr(...).measure(cut)`: cut → BCS → D_M window → automatic binning). Stored per
`'<region>|<ch>'`: R = data/MC, R_err, width **n = max(|R − 1|, R_err)**, shape δ (excess variance), χ²/ndf,
n_data, n_mc, bins, selection, date. Reason for per-selection storage (Part A): off-resonance data/MC depends on
the BDT output (1.10 → 1.56 across `continuum_prob` slices; 1.07 ± 0.03 at the SR cut). The fits read the entry
whose selection equals the region's current cut; otherwise the run stops (or `--continuum-placeholder WIDTH`).
A new control-region cut (B7) makes the entries stale: rerun 5a. Entries with < 100 off-resonance data candidates are
flagged `low_stat` (none now). 5a applies the region cut itself (Part A's cut parser cuts `combinatorial_prob`
only from above).

Committed values (2026-12-04):

| Region | e: R ± R_err, n, δ, data | μ: R ± R_err, n, δ, data |
|---|---|---|
| CC-comb | 1.085 ± 0.032, 0.085, 0.195, 1496 | 0.909 ± 0.046, 0.091, 0.168, 490 |
| WC-comb | 1.095 ± 0.054, 0.095, 0.160, 577 | 1.035 ± 0.087, 0.087, 0.249, 186 |
| SR | 1.111 ± 0.042, 0.111, 0.108, 969 | 0.969 ± 0.052, 0.052, 0.000, 449 |
| WC-tight | 1.238 ± 0.081, 0.238, 0.295, 357 | 1.032 ± 0.099, 0.099, 0.151, 156 |

The wrong-charge off-resonance trees had never been checked before; they have enough statistics for a
normalization prior. The μ WC-comb shape term rests on 14 dof.

### 2.7 Data loading (`bbbar_io.load_region`, `samples_of`)

CC-comb at the B7 cut (b7-cut): raw trees `B0_<ch>` of the files named for WC-comb below, BDT evaluated; at `lgb_comb` (`comb_cut` null)
trees `MC_<ch>_comb` / `Data_<ch>_comb` of `4S_<run>_deimos_BDT_<ch>_3.root` (stored BDT outputs);
WC-comb: `B0_wc_<ch>` (MC `Samples/MC16rd/4S_<run>_deimos_1/*.root`, data `Samples/Data/4S_<run>_deimos_1.root`),
BDT evaluated; SR: `MC_<ch>_loose`, BDT evaluated, data never loaded (never unblinded; `DECISIONS_LOG.md`, SR-blind). Chain: `offline_cut` (at
reading) → region cut → BCS → PID weights (MC) → `util.classify_mc_dict` → `bbbar_model.classify_samples` (both
sides in the CRs). `5_BBbkg_tuning.py` then keeps only the columns the tuning reads (`bbbar_io.tuning_columns`: fit
axes, D_M, weights, continuum flag, model columns; S1, 2026-12-08).

**Speed (S1, 2026-12-08; exact, same method).** Each Part's candidates are turned once into arrays
(`ModelWeights.prepare`: class masks, rows, c, n_body, |B|, momenta, D1 masks) and keep only the model columns; the
Part histograms (base × model weight per bin) are cached over the last `MODEL_CACHE` = 4 model-parameter points, so
a step in a Norm (16 of the ~40 free parameters) only rescales them. Same operations as before: the event weights are
bit-identical, the predictions equal to 1e-12 (`test_s1_speedup_exact`). Synthetic timing: one evaluation 0.067 s →
0.0036 s per 124 k candidates; closure 31 s → 1 s, data fit 69 s → 5 s (same number of evaluations).

### 2.8 Parameters of the nominal tuning: free and constrained (recorded 2026-12-17)

**Since 2026-12-26 (trim, user) seven of them are fixed at their prior centers** by the settings key `fix`: k_d1, k_etapipi, θ_fakeTracks e and μ (0),
θ (−0.35), r_s (1), ν_nonres (0). 22 are fitted: 12 free (N1, a, pd_kt, pd_beta, four fake-D norms, four fake-D tilts) and 10 with a prior (N2, ε, r_SL,
r_bg, k_dds, s_gap, four θ_qq). Why these seven, why at the centers, why not the others: `DECISIONS_LOG.md`, trim. Tag `..._b7_pid2_trim_fdtilt`; checked
2026-12-26 (trim-run). What follows from it:
- The JSON's `parameters` hold only the fitted ones; the fixed ones are in `config.fixed` with their values in `config.fixed_values`. Every later
  step (`tuned_weights`, 5b, V3, V4, toys, scans, templates) takes a parameter that is not in `parameters` at its start value, which is that center.
- N2's prior is the bivariate one at r_s = 1: 0.93 ± 0.104; the summary shows its pull against this width.
- 5b makes no ν_nonres NP, and leaves out the r_s - LHCb correlation (M5.3) with a warning (below 0.1 % of the SR yield).
- `--fix NAMES` replaces the settings list for one run, `--fix` alone frees all; both then need their own `--tag`.

Source: `BBbkg_weights/bbbar_tuning_kinematic-3d_CC+WC_run1+run2_nominal_b7_pid2_trim_fdtilt_mx.json` (2026-12-26). Meanings: `BBBAR_MODEL.md`,
"Parameters at a glance". Also fixed: the parameters of the other p\*_D forms, `pd_A`, `pd_p0`, `pd_f1`-`pd_f8`, `pd_k`, `pd_lam`, and k_pv, k_dpup (off).
The table of the first nominal tuning (25 fitted, 2026-12-16) is in the git history of this file.

**Free (12), no prior:**

| Parameter | Meaning | Fitted value ± HESSE |
|---|---|---|
| N1 | scale of unmeasured single-charm hadronic B decays | 0.762 ± 0.026 |
| a | multiplicity slope of PYTHIA decays | −0.177 ± 0.066 |
| pd_kt | p\*_D form mx: power of p\*_D | 0.688 ± 0.074 |
| pd_beta | p\*_D form mx: exp(−β m_X²) slope | 0.207 ± 0.014 |
| norm_fakeD, CC-comb e / WC-comb e | fake-D yield | 1.043 ± 0.013 / 1.073 ± 0.017 |
| norm_fakeD, CC-comb μ / WC-comb μ | fake-D yield | 1.025 ± 0.013 / 1.080 ± 0.018 |
| tilt_fakeD, CC-comb e / WC-comb e | fake-D p\*_D tilt | 0.068 ± 0.016 / 0.186 ± 0.023 |
| tilt_fakeD, CC-comb μ / WC-comb μ | fake-D p\*_D tilt | 0.049 ± 0.019 / 0.254 ± 0.027 |

**Constrained (10), with a prior.** "σ_post / σ_prior": HESSE error over the prior width (small: the data decide;
near 1: the prior decides). "Prior pull": (value − prior center) / prior width (r_bg: in ln x).

| Parameter | Meaning | Prior | Fitted ± HESSE | σ_post / σ_prior | Prior pull |
|---|---|---|---|---|---|
| N2 | scale of unmeasured b → cc̄s(d) decays | 0.93 ± 0.104 (at r_s = 1) | 0.641 ± 0.036 | 0.34 | −2.78 |
| eps | isospin split of PYTHIA single charm | 0.20 ± 0.20 | 0.076 ± 0.035 | 0.18 | −0.62 |
| r_SL | scale of B → D, D\*, D₁, D₂\* ℓν | 1.00 ± 0.05 | 1.087 ± 0.011 | 0.21 | +1.75 |
| r_bg | scale of broad D\*\* and gap SL decays | log-normal, median 1, σ_ln = ln 1.86 | 0.358 ± 0.031 | 0.05 | −1.65 |
| k_dds | D vs D\* split in the gap | 0 ± 1 | −1.999 ± 0.095 (at its limit) | 0.09 (not reliable at the limit) | −2.00 |
| s_gap | gap shape: phase space (0) to resonant (1) | 0 ± 1 | 0.382 ± 0.191 | 0.19 | +0.38 |
| theta_qq, CC-comb e | continuum yield (normsys, width from 5a) | 0 ± 1 | 1.64 ± 0.36 | 0.36 | +1.64 |
| theta_qq, WC-comb e | continuum yield | 0 ± 1 | 1.03 ± 0.22 | 0.22 | +1.03 |
| theta_qq, CC-comb μ | continuum yield | 0 ± 1 | −0.31 ± 0.37 | 0.37 | −0.31 |
| theta_qq, WC-comb μ | continuum yield | 0 ± 1 | 0.59 ± 0.36 | 0.36 | +0.59 |

The data decide every one of the ten (σ_post / σ_prior at most 0.37). Large prior pulls: N2 (−2.8), k_dds (−2.0, at its limit), r_SL (+1.8). At a limit: k_dds only.
Why each of the 22 is needed, and what was tried to remove more: `BBBAR_MODEL.md`, "Why these 22 parameters"; `DECISIONS_LOG.md`, minimal.

## 3. Likelihood (code: `bbbar_fit.Objective`)

*Context.* The number the minimizer lowers: how far the prediction is from the data, counting Poisson
fluctuations, the MC statistics and the priors.

### 3.1 The objective

  −2 ln L = Σ_terms α_t Σ_(masked bins) [Poisson part + BB-lite penalty] + prior penalty.

α_t = 1 for every Poisson term. A masked bin with ν ≤ 0 makes its term +∞ (M6.7 d1: kept, because inside the
physical limits ν can reach 0 only exactly; such bins are named in `status.nonpositive_bins`).

### 3.2 Bin variance

  V_i = ν_i + Σ_g s_g² Σw²_g,i + Σ_(shaped Norms) (δ_k ν_k,i)².

Σw² per group is frozen at the start-value model weights and scaled by the group scale squared (review fix
2026-12-03). With MC at 4 × data the MC term adds about 25 % to each bin's variance.

### 3.3 Barlow-Beeston-lite in the stable form (M5 addendum 2; M6.6 a, DONE 2026-12-04)

The prediction gets a factor γ = 1 + g per bin with prior penalty g²/d², where d² = (V − ν)/ν² (≥ 0) is the
relative extra variance, so that the curvature of the deviance equals the Fisher information. Profiling g in
closed form (small root of g² + g (1 + ν d²) + (ν − n) d² = 0), with r = ν − n and A = 1 + ν d²:

  g = −2 r d² / (A + √(A² − 4 r d²)),   μ − n = r + g ν,
  bin contribution = 2 n (x − ln(1 + x)) + g²/d²,  x = (μ − n)/n   (2 μ for n = 0).

`log1p` is used, so the rounding error scales with |μ − n|, not with n. Same value as the textbook form
2(μ − n + n ln(n/μ)) with γ = ½[b + √(b² + 4 n d²)], b = 1 − ν d² (relative 10⁻¹⁶), exactly 0 at the Asimov
point. The textbook form left a noise of 10⁻¹² that HESSE picked up in the first run (section 11.2).

### 3.4 Priors

- Model parameters: `bbbar_model.prior_penalty` (Gaussian, lognormal, half-Gaussian, joint Gaussian N₂/r_s;
  values `BBBAR_MODEL.md`, "Parameters at a glance"). Plus θ_k² per normsys.
- `--no-prior NAME` (for B4): the prior of an M2 parameter is dropped (N₂ and r_s only together); the measured
  normsys priors cannot be dropped. `--fix NAME`: held at its start value (default: the settings list `fix`, section 2.8). Unknown names stop the run
  (`check_options`).
- The fit starts at `start_params` (prior centers; N₁ = 1, a = 0; 4.1 D, AGREED 2026-11-24).

### 3.5 Shape terms

A `shape` term (nROE) is scaled to the data total over its mask before the deviance (`_effective`); its
Jacobian follows (`_shape_jac`). Only in `kinematic-2d-plus-roe`.

## 4. Fisher information, Gauss-Newton, Asimov (code: `Objective.fisher`, `fit`)

*Context.* The fit's expected precision, needed before any data fit: for the closure test, for M5 and for the
design tool of B4.

- **Derivatives.** ∂ν/∂θ by central differences (`FD_STEP = 10⁻³`, absolute). ∂ν/∂c_row exact per event: an event
  weight is linear in the c of each of its B decays (same row on both sides of comb gives c², also exact);
  checked to 5·10⁻¹³.
- **Fisher matrix** `fisher` = Σ_t α_t J_tᵀ V_t⁻¹ J_t over the masked bins + ½ × Hessian of the prior penalty
  (`prior_half_hessian`, central differences 10⁻³). Checks: equals ½ × Hessian of the deviance to 3·10⁻⁷
  (2026-12-02); in the first-run diagnosis (2026-12-04, synthetic samples at 10 × statistics) a finite-difference
  Hessian with steps 0.003-0.3 σ equals F to 10⁻⁴ (at the Asimov point γ = 1, so the parameter dependence of the
  BB-lite variance adds no curvature); after M6.6 the second difference at 10⁻⁶ σ equals F to 10⁻³
  (`test_stable_deviance`).
- **Expected covariance** C = F⁻¹ at the start values on Asimov data (`expected_covariance` in the tuning, also
  what M5 propagates). Expected σ of the model parameters (joint e + μ): `BBBAR_MODEL.md`, "Parameters at a
  glance"; of the normalizations: section 10.4.
- **Gauss-Newton** (`gn_step`, `fit(iters=30, tol=10⁻¹⁰)`): used by the tests and the M5 validation refits; the
  tuning uses Minuit.
- `DEFAULT_FITTED` = every M2 parameter except ν_nonres, which sits on the boundary of its half-Gaussian prior
  at the start value, where a linear expansion is not defined. Used by M5; the tuning fits ν_nonres too.

## 5. Minimizer, physical limits, two-stage ν_nonres (code: `bbbar_fit.minuit_fit`)

*Context.* How the minimum is found and kept in the region where every weight is physical. The chain was
hardened after the first data fit (section 11).

### 5.1 The chain (M6.2 a, M6.7 b1, c1)

Per stage: MIGRAD (strategy 1) → MIGRAD strategy 2 from the best finite point → MIGRAD from a *safe
Gauss-Newton* point → SIMPLEX then MIGRAD; stop at the first valid attempt.

- Safe Gauss-Newton (`safe_gauss_newton`): steps halved up to 20 times until the deviance is finite and lower,
  every point projected into the limits, convergence flag (30 iterations, tol 10⁻⁸); excludes ν_nonres and fixed
  parameters; used only if converged and better.
- MIGRAD never starts where the deviance is infinite; a start on a limit is moved 10⁻³ of the span inside.
- Every attempt is recorded (stage, name, start deviance, deviance, valid, EDM, calls, values); the best is kept
  (valid first, then lowest deviance) and HESSE is run on it. MINOS with `--minos`.
- Returned: values, errors, covariance and correlation (free parameters), valid, EDM, deviance, calls,
  restarts, attempts, kept, limits, HESSE flags (accurate, made_posdef, failed).
- Was (2026-12-04, first run): strategy 1 → 2 → MIGRAD from an unprotected Gauss-Newton solution, only the last
  attempt returned. The module docstring of `5_BBbkg_tuning.py` still describes it (stale).

### 5.2 Physical limits (M6.7 a1, AGREED and DONE 2026-12-04; findings 2026-12-05)

`physical_limits(W)` computes, from the model constants, the range of each parameter in which every event weight
is ≥ 0; open bounds are moved 10⁻³ inside (`LIMIT_MARGIN`); free normalizations > 10⁻³. The ranges are listed in
`BBBAR_MODEL.md`, "Parameters at a glance" (fit range column). Fit-specific points:

- **k_etapipi** [0, 1.599] and **s_gap** (−0.052, 1.145): why, see `BBBAR_MODEL.md`, sections 6.11, 6.12. In the
  fit, s_gap may end on its lower limit and is then flagged (section 6.2; M3 follow-up).
- Minuit's bounded transform distorts HESSE errors within ≈ 1 σ of a limit (below 10⁻⁴ for r_bg at σ 0.045;
  HESSE/expected 0.983 for r_bg at σ 0.62 on synthetic samples; 1.13 for s_gap in the dry run with limits):
  hence the near-limit flag.
- Options were a1 Minuit limits / a2 reparameterize / a3 penalty for negative weights.

### 5.3 ν_nonres in two stages (M6.7 f1)

(Not used when ν_nonres is fixed, as in the nominal tuning since trim, 2026-12-26.)

Stage 1 with ν_nonres fixed at its start value 0 (its boundary), stage 2 freed from the best point of stage 1;
the best of all attempts is kept (`TWO_STAGE`). Reason: a minimum on a limit often makes MIGRAD or HESSE
invalid. M5 holds ν_nonres at 0 (section 9.2); at B8 the propagation uses its fitted value (or fixed, if it stays
at 0).

### 5.4 Toys

`--toys N` (`poisson_toys`, seed 20261204): N Poisson fluctuations of the Asimov data, each fitted; pull
(value − start)/HESSE error per toy and parameter; the JSON stores n, n_valid, pull mean and width.

## 6. Checks and usability (M6.4 C1, M6.8)

*Context.* Before a fit result can be used it must pass a closure on its own expectation, and the outputs must
say plainly whether it is usable.

### 6.1 Asimov closure (`closure` in `5_BBbkg_tuning.py`)

Minuit fit of the objective's own Asimov data, **without limits** (its minimum is the start, inside every
range; with limits a dry run failed: k_etapipi starts on its bound 0, and the transform near the narrow s_gap
range gave HESSE/expected 1.13), ν_nonres fixed (`NOT_COMPARED`). Passes if valid and, for every free
parameter, |θ̂ − θ₀|/σ_HESSE ≤ 0.05 (`CLOSURE_VALUE_TOL`) and |σ_HESSE/σ_expected − 1| ≤ 0.05
(`CLOSURE_SIGMA_TOL`). Also recorded: `deviance_at_start` (Asimov deviance at the start, without priors; must be
0 up to ≈ 10⁻¹⁴), HESSE flags, restarts. A failed closure does not stop the data fit (M6.8 e1: informative), but
the result is not usable.

### 6.2 Usable flag and limit flags (M6.8 a1, b1)

- `status.usable` = fit valid AND HESSE accurate AND finite deviance AND no masked bin with ν ≤ 0 AND closure
  passed; `status.reasons` lists the failures ('fit not valid', 'HESSE covariance not accurate', 'deviance not
  finite', 'bins with a prediction <= 0', 'Asimov closure failed'). `config.covariance_valid` = fit model allows
  it AND usable.
- `at_limit`: distance to a bound < 10⁻³ of the range (of max(1, |bound|) for a one-sided limit); `near_limit`:
  distance < 1 HESSE σ. Per parameter and in `status`. A parameter on a limit does not make the fit unusable. In the
  V1 toys such a parameter, and one biased only through a parameter at a limit, is reported, not judged (v1-limit-rule, v1-leftovers; with several at a limit each is tried on its own, v1-limit-each, at a Bonferroni-corrected group difference, v1-limit-bonf;
  `DECISIONS_LOG.md`).
- Strict JSON (c1): NaN and ∞ written as `null` (`allow_nan=False`); the first run had 570 NaN and 2 Infinity
  tokens.
- Plots (d1): the page title says "fit usable" or "fit NOT USABLE (reasons)"; the curve of an unusable fit is red,
  labeled "MC at the last fit point (fit not usable)"; parameters on or near a limit are listed on page 1.

### 6.3 V3 monitor: variables not in the fit (v3-monitor, IMPLEMENTED 2026-12-17)

Ladder rung V3 (`PART_B_PLAN.md`, section 13), run at the end of every tuning (`--no-v3` skips it) and standalone
with `scripts/12_BBbkg_v3_projections.py --tuning <JSON>`; code `scripts/tools/bbbar_v3.py`. The user asked
(2026-12-17) to watch the SR fit variables MissM2 and p_D_l on every tuning, not only the tuning variables.

- Projections (`bbbar_io.MONITOR_MODELS`, never fitted): MissM2, p_D_l, nROE, D_M (1D), and kinematic-2d
  (MissM2 × p_D_l); one term per region × D_M interval × channel (40 terms for CC + WC, e + μ). Binning: Part A's
  automatic rule per region and interval on the tuning's reference candidates (D_M step 0.005 GeV, 20 bins; the
  1D MissM2 and p_D_l edges equal the kinematic-2d axes), nROE the fixed bins; the edges are in the verdict JSON.
- Objective built with the tuning's settings (regions, channels, continuum priors, no_prior, start values; MC Σw²
  frozen at the start values as in the tuning). Before: ν at the start values, V = diag(`Objective.variance`)
  (Poisson + MC Σw² + continuum shape). After: ν at the tuned values (every parameter of the JSON, ν_nonres
  included), V = diag(`variance`) + J C Jᵀ, J = ∂ν/∂θ over the tuning's free parameters, C from the JSON's HESSE
  errors and correlation matrix (ν_nonres' error is 0.90, its V1 toy spread, by default, keeping its correlations; script 12's `--nu-sigma S` replaces it, `--nu-hesse` keeps HESSE 0.153; v3-tolerance 2026-12-17).
- χ² = rᵀ V⁻¹ r over the term's mask (raw MC ≥ 1), ndf = its bins; **passed** = p_after ≥ 0.01 AND χ²_after ≤
  χ²_before + √(2 ndf), every term by itself (v3-tolerance, user 2026-12-17: one standard deviation of a χ²
  with ndf degrees of freedom, so a term the tuning does not change cannot fail on noise). The combined χ² per projection (all terms, block covariance) is reported, not
  judged. The data were fitted (in other variables), and J C Jᵀ is added in full: the after-χ² is conservative.
- Outputs: `BBbkg_weights/bbbar_tuning_<tag>_v3.csv` (per term: n_bins, data, predictions, χ² and p before and
  after, passed; reported, not judged: data_over_pred and a shape-only χ² with the prediction scaled to the data,
  its variance k·ν + k²·(MC Σw² + shape²), ndf − 1, v3-bins 2026-12-19), `_v3_bins.csv` (v3-bins: per projection,
  term and bin the edges with `under<j>` / `over<j>` flags for the edge bins that hold the folded overflow, judged or
  not, data, prediction before and after, variance, tuning band √diag(J C Jᵀ), a per-bin pull with the band's
  diagonal only (the judged χ² uses its correlation), and the prediction per component before (`comp_before_*`) and
  after (`comp_*`) the tuning: `model:<sample component>`, `fakeD`, `fakeD-tilt` (the tilt's part), `qq`,
  `fakeTracks`), `_v3.json` (v3_passed, failed terms, criteria, covariance source, binning), PDF
  `bbbar_tuning_<tag>_v3.pdf` (summary page, then per projection, channel and region the window and sidebands
  with data, MC before and after with its band, pulls).
- **First run on the nominal tuning** (`12`, analyst 2026-12-18, commit 393c97a; ν_nonres σ 0.90): 31 of 40 terms
  pass. Before the tuning 38 of 40 fail (data/MC 0.83-0.98 per term; the D_M WC-comb sidebands pass); after, data/MC 0.98-1.01.
  - MissM2 (the SR fit variable): 8 of 8 pass (p 0.04-0.81). D_M: 8 of 8 (p 0.03-0.98).
  - p_D_l: 7 of 8; WC-comb_sb_mu fails (χ² 157.6 → 37.2 for 16 bins, p 0.002).
  - MissM2 × p_D_l (kinematic-2d): 6 of 8; WC-comb_sb_e (χ² 285.0 / 156, p < 10⁻³) and WC-comb_sb_mu (194.4 / 148,
    p 0.006) fail: the same terms as V2 (WC-comb sidebands).
  - nROE: 2 of 8 (only the WC-comb sidebands pass); χ² falls from 69-1438 to 13-108 per 15 bins, but a shape
    remains: after the tuning, in the window terms and CC-comb_sb_e, MC is above the data at the low (1-5 tracks)
    and high (12-14) ends and below at 7-9, i.e. the data distribution is narrower; in CC-comb_sb_mu mainly at 11-14. This is the known nROE mismatch of the B3 diagnostics (too many
    high-multiplicity BB events in MC; `DECISIONS_LOG.md`, B3-inputs-run1 2026-12-06, item 6; origin open, design review I11),
    not a new effect of the tuning.

### 6.4 V4 cross-predictions (v4-xpred, IMPLEMENTED 2026-12-19)

Ladder rung V4 (`PART_B_PLAN.md`, section 13): fit CC-comb alone, predict WC-comb, and the reverse. Code
`scripts/tools/bbbar_v4.py`, driver `scripts/13_BBbkg_cross_prediction.py --cc <CC-only JSON> --wc <WC-only JSON>`; the
two inputs are single-region tunings of `5_BBbkg_tuning.py` (`--regions CC-comb`, `--regions WC-comb`) with the same
settings (checked: fit model, channels, runs, p\*_D form, tilt, estimator, CR cut, fixed parameters; not
kinematic-2d-plus-roe). The user chose to refit the target's own nuisances (2026-12-19).
- **Held at the source tuning:** every BBbar model parameter (they set comb + hadB) and theta_fakeTracks_<ch> (shared
  by the regions).
- **Refitted on the target data** (window and sidebands, the target tuning's objective, binning, priors and
  estimator): the target region's norm_fakeD, tilt_fakeD and theta_qq per channel. The sidebands pin the fake D.
- **Δ** = (data − prediction) / predicted comb + hadB yield (bkg_combinatorial and bkg_hadronicB_secondaryL; not
  fakeL or the signal and normalization modes of the 'model' group), over the D_M-window bins in the fit mask,
  per channel and for e + μ.
- **σ_Δ** (over the model yield): the source tuning's HESSE covariance over its free shared parameters (ν_nonres σ
  0.90, as V3), propagated linearly with the nuisances refitted (R = −F_ηη⁻¹ F_ηs, Gauss-Newton Fisher information of
  the target objective with the nuisance priors), in quadrature with the data and MC statistics of every target bin
  (Poisson + MC Σw² + continuum shape), with the refit's response to them, and with the spread of the refitted
  nuisances from their priors (theta_qq; b^T P_ηη b, b = F_ηη⁻¹ g_η; review 2026-12-19). A nuisance that ends its refit
  within 10⁻³ of a limit is flagged (`at_limit`) and held there in the propagation.
- **Passed** per direction and channel (e, μ): refit valid and |Δ| ≤ 2σ_Δ; V4 passed = all four. The e + μ row is
  reported, not judged.
- **u** = |Δ| / D and u_err = σ_Δ / D per class set (all, no_N1N2, no_model; D of the D_M window, view both,
  computed from the loaded MC at the cut of the run since 2026-12-22, b7-cut; before that from
  `csv_output/bbbar_composition_distances.csv`, at `lgb_comb`); B7 uses the set `all` (b7-transfer).
- Also reported: Δ at the target's own tuning (near 0) and per target term the Barlow-Beeston-lite deviance at the
  cross-prediction and at the target's own tuning.
- **Per-parameter split** (v4-split, 2026-12-19; `_split.csv`): Δ = (n − ν_own) / y + T, T the shift from moving
  every shared parameter from the target's own value to the source value (nuisances refitted). Per differing
  parameter the linear part at the own and the cross point and their mean, and the exact move alone; exact moves of
  N1 + r_SL, of the p\*_D form (pd_kt + pd_beta) and of all the others together (every nuisance free, as in the
  cross refit); row 'total' = T, with gap_own = (n − ν_own) / y and delta = gap_own + T. The prediction is not linear
  in the parameters and correlated parameters have large opposite linear parts, so read the groups (and pairs such
  as pd_kt + pd_beta), not single parameters. `--no-one-at-a-time` skips the exact refits (19 per direction).
- **Per bin** (v4-bins; `_bins.csv`): per target term and bin the data, cross-prediction, own prediction, variance,
  pull, comb + hadB and the components; the PDF shows the p\*_D, p\*_ℓ, cosθ projections of every target term.
- **With the fdwin study** (`--fakeD-win` in both single-region tunings; 2026-12-20): win_fakeD_<target> is one of
  the target's own nuisances, refitted with the others. It can take up a window excess of fake-D shape, so read the
  V4 Δ together with the single-region N1 and r_SL (do they now agree?) and with the fitted window factors.
- Outputs: `BBbkg_weights/bbbar_v4_<tag>.csv`, `_terms.csv`, `_split.csv`, `_bins.csv`, `.json` (verdict), PDF
  `Notebooks/Plotting/plots/bbbar_tuning/bbbar_v4_<tag>.pdf` (US Letter: summary, split, projections); <tag> = the CC
  tag with _CC_ → _xpred_.
- **fdwin result** (v4-fdwin-run, 2026-12-20): the single-region N1 and r_SL do not move; CC → WC passes only because
  the WC window factor refits 0.86 → 1.31, WC → CC still fails; the fake-D window ratio is not the cause.

### 6.5 Pair truth of comb + hadB, CC vs WC (b6-pairs, IMPLEMENTED 2026-12-20)

The V4 follow-up the user chose (look for missing physics before changing the model). MC only, no fit. Code
`scripts/tools/bbbar_pairs.py`, driver `python3 scripts/14_BBbkg_pair_truth.py` (defaults: the joint, CC-only and
WC-only tilt-nominal tunings as weight sets besides the nominal start point; their settings give runs, channels
and the CR cut; fdwin tunings refused; the tilt-nominal V4 table for the gap).
- **Labels** of every comb and hadB candidate of CC-comb and WC-comb: B pair (B0B0_OF unmixed, B0B0_SF mixed,
  B0B0_unk, B+B-, hadB, other), D vertex (lower / upper / unk from the D charge and the flavour of its B), lepton
  origin (primary, tau, cascade from D⁰, D⁺, D_s, Λ_c, other charm, charmonium, other). Flavour of a side's B: the
  classification's b_flavor, else a generator mother or grandmother B of the classified |B|, else (D side, `n1_*`)
  the D charge.
- **Table** `BBbkg_weights/bbbar_pairs_<tag>.csv`: Σw, Σw² per weight set, region, channel, D_M interval (window,
  sidebands), component, labels, p\*_ℓ × p\*_D bin (the kinematic-3d edges, overflow folded).
- **Fingerprints** (`_fingerprints.csv`): dY/Y of comb + hadB in the window for δ = 10 % of each hypothesis
  (mixing: SF × (1 + δ), OF × (1 − δ χ_d/(1 − χ_d)); cascade per species and all; upper-vertex D; B⁺B⁻; τ; primary;
  hadB), per p\*_ℓ bin and in total, e, μ and e + μ; first order, no refit.
- **Verdict** (`_verdict.csv`): d_CC, d_WC, d_WC − d_CC; with the V4 gap g = (Δ(CC → WC) − Δ(WC → CC)) / 2 the δ that
  closes it at first order, needed δ = δ · g / (d_WC − d_CC); unk_share_CC/WC = share of B⁰ pairs of unknown flavour
  (not scaled by the mixing fingerprint). A hypothesis is a candidate only if its needed δ is plausible for that rate.
- Also `_shares.csv`, `.json`, PDF `Notebooks/Plotting/plots/bbbar_tuning/bbbar_pairs_<tag>.pdf` (US Letter: shares
  vs p\*_ℓ, fingerprints vs p\*_ℓ, verdict). `--from-csv <table>` re-derives everything in seconds.
- **Result** (b6-pairs-run, checked 2026-12-21): CC above p\*_ℓ 1.3 GeV is half mixed B⁰, half upper-vertex D. In
  total no single hypothesis closes the gap at a plausible δ. The gap rises with p\*_ℓ (0.07-0.12 below 0.9 GeV,
  0.17-0.23 above); fitted per (p\*_ℓ, p\*_D) bin, upper-vertex D matches the shape best (δ −0.48 to −0.59 alone,
  −0.42 to −0.51 with a low-p\*_ℓ cascade-like term), mixing worse and excluded by χ_d. The MC has too much
  upper-vertex D⁺ against PDG (B⁺ → D⁺X) while N₂ moves D⁰ and D⁺ together; the first-order size is 1.5-2σ beyond
  the measurement, so only a refit with a new parameter can tell. Options with the user (`DECISIONS_LOG.md`,
  b6-pairs-run). The user chose a new parameter: k_pv (b6-dplus), coded behind `--pv-up` (b6-dplus-code); expected to
  close about 18 % of the gap at first order (independent review). With it the user chose a one-off free
  upper-vertex D⁺ factor, k_dpup behind `--dplus-up` (b6-dplus-diag, 2026-12-21): it says whether upper-vertex D⁺ can
  close the gap at all (first order asked for −42 to −59 %; the measurements allow about −20 to −25 %).
  **Result** (b6-dplus-run, 2026-12-21): k_pv CC −0.11 ± 0.19, WC −0.64 ± 0.21, joint −0.56 ± 0.16; N1 / r_SL tension
  unchanged (4.1σ / 4.4σ); V4 CC → WC +15.3 / +14.9 %, WC → CC −11.9 / −18.9 % (e / μ), all four rows fail. k_dpup
  CC-only +0.45 ± 0.16 (more upper-vertex D⁺, not less), joint −0.19 ± 0.06; its CC → WC is worse (+21 / +22 %). So
  upper-vertex D⁺ is not the cause: the first-order pair-truth lead does not survive the refit. **Decision** (user
  2026-12-21): V4 FAILED, its non-closure is carried as the transfer term u × D (u ≈ 0.8-1.0 e, 1.1-1.5 μ from the
  nominal V4), the nominal model stays; the exact u is decided at B7 (`PART_B_PLAN.md`, sections 9 and 15).

### 6.6 V5 WC-tight check (v5-rule, IMPLEMENTED 2026-12-26)

Ladder rung V5 (step B9): the frozen tuning predicts the D_M window of WC-tight, a region it was not fitted to. Code `scripts/tools/bbbar_v5.py`, driver `scripts/8_BBbkg_wc_tight_check.py --tuning <mx JSON>`.
- **Held at the tuning:** every BBbar model parameter and theta_fakeTracks. **Fitted to the WC-tight D_M sidebands only:** norm_fakeD and tilt_fakeD per channel, with the continuum at its 5a prior (θ_qq = 0 ± 1). The window is a pure prediction.
- **Yield test** per channel: |data − prediction| ≤ 2 σ_tot, in units of the predicted comb + hadB. σ_tot = quadrature of u × D(WC-comb, WC-tight) (u from the V4 file of the same tag), the tuning covariance, the continuum prior, c (1.06 %), the p\*_D form (bins − mx),
  the fake-D fit, the Poisson error of the predicted window yield and the MC statistics. The tuning parameters and the continuum also move the fake-D fit; this is propagated linearly.
- **Shape tests:** MissM2 and p_D_l in the window, per channel, χ² with the full covariance and the MissM2 tail uncertainty (±5 % below −3.8 GeV², ±8 % above 7.7 GeV²), p ≥ 0.01.
  Also in the covariance (user 2026-12-26, v5-sidebands-run): the fake-D shape uncertainty `fakeD_shape`, the window's BB̄ fake D × (sideband data / prediction − 1) with zero total, one per variable and channel.
- **Stages:** `--open none` (default; reads no WC-tight data, prints σ_tot and the limits with the fake-D values of WC-comb), `--open sidebands` (the fake-D fit and the final limits), `--open window` (the verdict; refused without the sidebands stage of the same tuning).
- **State (v5-sidebands-run, 2026-12-26):** sidebands opened; fake-D yield 1.116 ± 0.010 (e), 1.056 ± 0.011 (μ), slope 0; allowed window yields 28995 to 31056 (e), 16938 to 18135 (μ). **Window (v5-window-run, 2026-12-26): PASSED**, yields +0.36 σ (e) and +0.27 σ (μ), shapes p = 0.31 to 0.62.

## 7. Outputs and use of the result

*Context.* What the tuning writes and how an analysis notebook applies the tuned weights.

### 7.1 Files of `5_BBbkg_tuning.py` (M6.4 O1, P2)

- **JSON** `BBbkg_weights/bbbar_tuning_<tag>.json`: `meta` (writer, date, decisions M6.1-M6.8), `config`
  (channels, regions, fit model, α, covariance_valid, fixed, no_prior, D_M intervals, MC scale, MC statistics,
  fakeTracks width, continuum priors per region and channel, minimizer, runs), `binning` (edges per term),
  `status` (valid, EDM, deviance, calls, restarts, HESSE, attempts, kept, limits, nonpositive_bins, prior penalty,
  n_bins, n_free, at_limit, near_limit, usable, reasons), `parameters` (value, error, start, fixed, MINOS, prior
  center and σ, prior pull, σ_post/σ_prior, expected σ, at/near limit), `correlation`, `terms` (deviance
  before/after, bins), `closure`, `norms` (groups, kind, width, shape; read by `tuned_weights`), optional `toys`.
  Prior pulls: Gaussian (θ̂ − μ)/σ; lognormal ln(θ̂/median)/σ_ln (σ_prior = median × σ_ln); half-Gaussian θ̂/σ;
  N₂, r_s marginal; normsys θ̂ itself; none for free parameters or dropped priors.
- **Terms CSV** `<tag>_terms.csv`: per term and bin: term, region, channel, bin, in_fit, bin edges, data,
  prediction before and after, pull (with the objective's bin variance).
- **Plots** `Notebooks/Plotting/plots/bbbar_tuning/bbbar_tuning_<tag>.pdf`: one US Letter page per term,
  projections on each axis (data, MC before dashed and after, pulls); "edge bins include overflow". Committed by
  the user's choice (P2) although the repository is public and plots of Belle II data need collaboration approval
  before public showing.
- Console summary: status, parameter table (value, error, expected, prior pull, post/prior), deviance per term.

### 7.2 `tuned_weights` for users (M6.5 a, M6.8 f1)

`bbbar_model.tuned_weights(samples, tuning, region, channel, model=None, column='BB_weight', norms=True,
allow_unusable=False)` writes the BBbar weight of every candidate in place. `tuning` = tuning JSON (path or dict)
or a plain parameter dict.
- Which events get the model weight per region: `BBBAR_MODEL.md`, section 1.3. With `norms=True` the fitted
  fakeD, qq̄ and fakeTracks scales of that region and channel are applied in CC-comb and WC-comb; in WC-tight
  they stay 1 (it only validates the tuning).
- A JSON whose fit is not usable raises `ValueError` (an older JSON without the flag counts as usable only if
  valid and closure passed); `allow_unusable=True` gives a warning instead; a plain dict is taken as is. The
  committed first-run JSON is refused (tested). Reproduces the fitted prediction of every CR term to 10⁻⁹.
- The notebooks switch to it after a usable tuning; the deprecated functions: `BBBAR_MODEL.md`, section 8.

### 7.3 The p\*_D form systematic (B4-mx-nominal, AGREED and DONE 2026-12-10)

The nominal p\*_D correction is the physics form mx; the free bins (no assumed shape) are the alternative. The
systematic is the difference of the two tunings, each with all its parameters refit (so the readjustment of a, N₁,
N₂, ... to the form is included):
- **Control regions:** `5_BBbkg_tuning.py --pd-form mx bins` writes `<tag>_pdform_syst.csv`: per term and per p\*_D
  bin ('all' = the whole term; bins in the fit), the fitted prediction of mx (nominal) and of bins (alternative),
  delta = bins − mx, rel = delta / mx.
- **SR templates:** `bbbar_model.pd_form_shift(samples, nominal, alternative, region, channel)` writes per candidate
  dw = w(bins) − w(mx) (column `BB_dw_pd_form`, both from `tuned_weights`); it refuses two tunings with different
  fit model, regions, channels, runs, D_M intervals, MC scale or binning, or with the same form. One nuisance
  `bbbar_pd_form` (`PD_FORM_NP`), linear and symmetric as the M5 NPs: templates base × (w_nom ± dw), histosys +
  normsys, +1σ = bins.
- The M5 propagation follows the nominal tuning (section 9.2, 5b-align): with an mx tuning it fits kt and β, so
  their uncertainty is in the parameter NPs; the form choice itself is only in `bbbar_pd_form`.

### 7.4 SR templates for the SR fit (sr-templates, skeleton step 2, DONE 2026-12-11)

`scripts/7_BBbkg_sr_templates.py --tuning <nominal mx JSON> --alternative <bins JSON> --nps <5b NP JSON>`
(module `scripts/tools/bbbar_templates.py`; analyst runs it; SR MC only, channels and runs from the tuning):
- **Templates** of comb and hadB per channel and D_M interval over (MissM2, p_D_l); window 1.855 < D_M < 1.885,
  sidebands D_M < 1.85 or 1.9 < D_M; arrays (n_MissM2, n_p_D_l). **Binning** (template-binning, user 2026-12-13:
  the automatic rule wherever it applies, one binning per round of tuning): default `--binning auto` = the SR edges
  of the 5b NP file (Part A's automatic rule, made in the same round as the tuning's CR edges), overflow folded as
  in 5b and the tuning, so the template yields equal 5b's; `--binning partA` = the SR fit code's fixed edges
  (`fitting.create_templates_new`: `MM2_bins_sr` × `p_D_l_bins_sr`, `MM2_bins_sb` × `p_D_l_bins_sb`,
  np.histogram2d, no overflow; MissM2 in [−2.5, 10], p_D_l in [0.4, 4.8]). The other SR templates
  (signal, normalization, fakeD, ...) use the same edges (b10-weights).
- **Nominal** = base × w_t, w_t the tuned weight (`tuned_weights`, SR); sumw2 for the staterror.
- **Variations** (linear, symmetric: up = nominal + Δ, down = nominal − Δ):
  - the 5b c eigen-NPs, named NPs and parameter NPs: Δ = base × w_t × dw / w₀, dw from `event_factors` at the 5b
    linearization point θ₀ and w₀ the weight there. Since 5b-relin (2026-12-12) θ₀ is the tuned point, so w₀ = w_t
    and Δ = base × dw (the formula stays general for NP files made with `--linearize-at start`);
  - `bbbar_pd_form`: Δ = base × (w(bins) − w(mx)) (section 7.3);
  - the 5b remainder per SR term: one yield normsys `bbbar_c_remainder_<term>` (both components);
  - `bbbar_missm2_low`, `bbbar_missm2_high` (b10-tails, user 2026-12-26): +5 % of the candidates below −3.8 GeV², +8 % of those above 7.7 GeV² (`bbbar_model.MISSM2_TAILS`), the rest fixed; each shared by e and μ and by comb and hadB;
  - `bbbar_transfer` (b10-transfer, user 2026-12-26): the V4 non-closure, Δ = base × (w(WC-only tuning) − w(CC-only tuning)) / 2, and the normsys `bbbar_transfer_yield`, which completes the e + μ window yield to u × D(CC-comb, SR) = 4.8 % in quadrature (b10-templates-run). The single-region tunings, the V4 file (u) and
    the cut scan (D) are found by name (`--cc`, `--wc`, `--v4`, `--scan`); JSON key `transfer`.
- **Checks of the inputs:** the NP JSON was made from the nominal (fit model and p\*_D form), the nominal is mx, the
  alternative another form of the same run (`pd_form_shift` checks configuration and binning), one joint setup.
- **Outputs** `BBbkg_weights/bbbar_sr_templates_<tag>`: `.npz` (keys `<term>|<component>|nominal`, `|sumw2`,
  `|delta|<np>`), `.json` (meta, inputs, binning, NP list, normsys), `_summary.csv` (per term, component, NP:
  nominal yield, Δ yield, rel, shape_rel = Σ|Δ| / yield); console: yield uncertainty per block.
- **NPs of the SR fit** (b10-nps, user 2026-12-26): the files hold all 57 NPs; `select_nps(info, summary)` keeps those with Σ|Δ| ≥ 0.3 % of the comb + hadB yield in the D_M window of e or μ (18 with the two of the transfer term; 16 before the D\* veto region left the SR) and adds the yield part of the dropped ones and the 5b remainders in quadrature to `bbbar_transfer_yield`.
- **Use:** `bbbar_templates.read_templates(base)` and `pyhf_samples(arrays, info, term, mask=None, min_rel=0)`
  give pyhf sample dicts (data, staterror, one histosys per NP, the remainder normsys); the SR fit applies its own
  bin mask. Tested: a valid pyhf workspace from them.
- **Other SR components** (b10-weights, user 2026-12-26): script 7 fills signal, normalization, D\*\*, gap, fakeL, fakeD, fakeTracks and continuum on the same binning in the weight modes `none`, `rates`, `tuned` (`weight_mode_templates`; npz keys `<term>|<component>|weights|<mode>`, `|weights_sumw2|<mode>`; yields in `_weights.csv`).
  Agreed modes `SR_WEIGHTS`: comb + hadB, fakeL, fakeD `tuned`, decays `rates`. In the SR fit `other_samples(arrays, info, term, weights=sr_weights(fakeL='none'))` switches a group; `pyhf_samples` takes `weights` too.
  D\*\*ℓν and the gap carry three parameters there (b10-dss-size, user 2026-12-26; `dss_modifiers`): narrow size ±12 %, broad + gap size × / ÷ 1.86, and the shape of broad + gap from c to tuned weights at equal yield.
- **B → Dτν and B → D\*τν inside the backgrounds** (b10-comb-signal, user 2026-12-26): in comb, hadB, fakeL and fakeD the candidates with such a decay behind their D or lepton (the B decays that carry the weights) get arrays of their own next to those of the whole component: `<term>|<component>_Dtaunu|...`, `<component>_Dsttaunu`; for a study also `_Dlnu` and `_Dstlnu` (`decay_labels`).
  `pyhf_samples` and `other_samples` return the rest and the parts; factors (`FACTORS`, `pieces`): Dℓν `mu_Dlnu`, signal `mu_Dlnu` × `mu_RD` (R(D⁺) / 0.296), D\*ℓν `mu_Dstlnu`, D\*τν `mu_Dstlnu` × `mu_RDst` (R(D\*) / 0.254), the τ parts of the backgrounds only `mu_RD` or `mu_RDst`. `follow=()` keeps the parts at the SM rate, `follow=tuple(PARTS)` links the D(\*)ℓν parts to the fitted yields too. The prior errors of these two rates are not in the c NPs of the templates, but for the small shift of the tuned parameters they would cause (`without_rate_sources`).
- **D\* veto region** (b10-dstveto, user 2026-12-26): the SR terms are without 0.135 < ΔM < 0.145 GeV; the region has the terms `DstVeto_win_e`, `DstVeto_win_mu` (D_M window only), with the bin edges and the 5b remainder of the SR window. `_dstveto.csv`: yields in both and the part that leaves the SR; JSON key `dst_veto`: fraction of the sidebands, shift of the comb + hadB composition, expected statistical error of R(D\*) (`rate_precision`).
- The fit with these templates: section 7.5 (it replaces the SR fit notebook and Part A's placeholder, B10 item 1).

### 7.5 The fit of R(D\*) and R(D⁺) (b10-joint-fit, b10-fit-script; coded 2026-12-26, Asimov data only)

`python3 scripts/15_RD_fit.py --templates BBbkg_weights/bbbar_sr_templates_<tag>` (module `scripts/tools/rd_fit.py`; no ntuples, a few minutes).

The stages are the steps 1, 2 and 3 of the report. (Until 2026-12-28 `joint` was called step 2.)

| Stage | Channels (each e and μ) | Fitted | Use |
|---|---|---|---|
| `veto` | D\* veto region (D_M window), D_M sidebands | R(D\*); R(D⁺) held at 0.296 ± 15 % | result for the working group, before the final fit |
| `full` | SR + D\* veto region added up (no cut on ΔM), D_M sidebands | R(D⁺); R(D\*) constrained to the world average, ± 0.011 | cross-check without the slow π⁰ (b10-nosplit, user 2026-12-30); on data only with the final fit |
| `joint` | SR window, D\* veto region, D_M sidebands | R(D⁺) and R(D\*) | the final fit, the main result |

- **Free:** `mu_Dlnu`, `mu_Dstlnu`, `mu_RD` = R(D⁺) / 0.296 (joint), `mu_RDst` = R(D\*) / 0.254. Signal = `mu_Dlnu` × `mu_RD` × MC yield, so R(D⁺) comes out of the fit with its error, nothing is divided by hand.
- **Constrained:** the NPs of `select_nps`, the three of D\*\*ℓν + gap, fake leptons, fake tracks and continuum per channel, D\*\*τν, and two that move events between the D\* veto region and the SR with their sum fixed: `random_pi0` (all components without a true D\*ℓν or D\*τν; one for e and μ) and `slow_pi0_eff` (D\*ℓν and D\*τν; only in stage joint, in stage veto it cancels). Sizes: `SIZES`, with four provisional ones (b10-fit-script).
- **Stage `full`:** `add_full` adds the templates of the two regions (terms `Full_win_<ch>`); no `random_pi0`, no `slow_pi0_eff`, two fake D slopes, `RDst_WA` instead of `mu_RDst`, centered at 0.254 as the Asimov data (for data to be moved to the world average 0.280). The sidebands are the same as in the other stages.
- **Fake D** (b10-fakeD-shape, user 2026-12-27): one free factor per bin and channel (pyhf `shapefactor`, `shape_fakeD_e`, `shape_fakeD_mu`), the same in the SR window, the D\* veto region and the sidebands. The sideband data give its yield and shape; the MC gives only the ratio window / sidebands per bin. Four constrained slopes `fakeD_slope_<missm2|pDl>_<SR|DstVeto>` of this ratio, ± 10 % at the ends of −4 to 8 GeV² and 1 to 4 GeV, shared by e and μ (b10-fakeD-ratio, user 2026-12-28).
- **Bins:** the same in all regions of a channel (script 7 gives the sidebands the edges of the window); neighboring template bins are joined until each has 10 expected events in every D_M window and 10 expected fake D in the sidebands (`merge_groups`, `common_groups`), about 95 per channel.
- **MC statistics:** as pyhf's staterror, one factor γ per bin, but its best value is put in directly: γ = [b + √(b² + 4nδ²)] / 2 with b = 1 − λδ² (λ expected, n observed, δ the relative MC error). Same minimum and errors as the full pyhf fit (tested), without one more parameter per bin.
- **Minimum:** Newton steps with the Fisher matrix, halved until −ln L goes down (`Model.fit`); some 230 parameters, a fit takes seconds.
- **Error list:** from the Fisher information at the nominal point (per bin 1 / (λ + λ²δ²)); a part = what the total error loses in quadrature when the parameters of the part are held. "Data statistics" is the exception: the error with all constrained parameters and the MC factors held. It is **not** the whole statistical part: the data also determine the large nuisance parameters and the fake D factors. Without MC statistics the error on R(D⁺) is √(21.6² − 9.6²) = 19.3 %, and 21.6 / 19.3 = 1.12 = √1.25, as for a purely statistical error with 4× MC. Scaling with the luminosity: log, b10-stat.
- **First run (2026-12-27, b10-fit-run):** R(D\*) ± 13.1 % (veto); R(D⁺) ± 17.8 %, R(D\*) ± 12.9 % (joint). The R(D\*) error was too small, because the model had no uncertainty on the fake D shape. With the shape from the sidebands (rerun 2026-12-28, b10-fakeD-shape): R(D\*) ± 24.2 % (veto); R(D⁺) ± 19.9 %, R(D\*) ± 20.9 % (joint). With the four slopes (rerun 2026-12-28, b10-fakeD-ratio): R(D\*) ± 29.4 % (veto); R(D⁺) ± 21.6 %, R(D\*) ± 25.4 % (joint). Stage `full` (run 2026-12-30, b10-nosplit): R(D⁺) ± 27.8 %. Linking the Dℓν and D\*ℓν parts changes no error by more than 0.13 points; a 5 % higher rate shifts the results by at most 0.9 % (b10-linked-test).
- **Tests printed by every run:** Asimov data with R(D⁺) or R(D\*) 15 % higher must come back; the same with the Dτν and D\*τν parts of the backgrounds held at the SM rate shows the bias that b10-comb-signal avoids. Stage `full`: the true R(D\*) at the world average, the constraint at 0.254. All stages: Dℓν and D\*ℓν in the backgrounds linked to the fitted yields, and the shift of the normal fit if one of them is 5 % more frequent everywhere (`linked_test`, b10-linked-test).
- `--asimov-from BASE --tag NAME`: Asimov data from a second template file, fitted with the nominal model; gives the shift of the results (a new gap sample; the K_L test of Part C, step C1, has its own script 16). `--workspace DIR`: the full pyhf workspaces (large, not committed).
- **Report** `Notebooks/Plotting/plots/rd_fit/rdfit_<tag>.pdf` (`scripts/tools/rd_fit_plots.py`, 50 pages): overview with contents, samples and yields, all templates; then per stage the modifiers of every sample, the effect of each constrained parameter on MissM2 and p_D_l, fit result with the parts of the error and the tests, shape of the fake D, pulls and impacts, correlation matrix, projections of every region (all events, and the part where the τ modes are strongest); last page: the linked test.
  The projections use the template bins. Band before the fit: the constrained parameters at their widths and the MC statistics; after the fit: the covariance with the MC factors fitted too. Impact: shift of the result when a parameter is held one error (after the fit) above its value.
- **cabinetry figures** `rdfit_<tag>_cabinetry.pdf` (`write_cabinetry`; user 2026-12-26; 34 pages): `modifier_grid` per region, `data_mc` in the bins of the fit, `pulls`, `correlation_matrix` (pruning 0.3). `cabinetry_results(st)` gives the fit as cabinetry `FitResults`. The error band of `data_mc` is computed here (`band`), because `cabinetry.model_utils.prediction` needs every pair of parameters (one MC factor per bin included) in every bin; on a small model both agree (tested).
- **Errors and correlations** come from the Fisher matrix at the minimum: exact for Asimov data; HESSE was off by up to 8 % for single nuisance parameters.
- **Other outputs:** `BBbkg_weights/rdfit_<tag>.json`, `_parameters.csv` (value, error, correlation, impact), `_samples.csv` (every sample with its modifiers and sizes), `_correlation_<stage>.csv`, `_fakeD.csv` (the factors of the fake D: bin, events per region, error).

## 8. Uncertainty of the c: the source model (4.1 b3, 4.2, M4; DONE 2026-12-02)

*Context.* The c are fixed weights in the fit, but each has an uncertainty σ_c (per line:
`DECAY_TABLE_AND_PDG.md`; which σ_c are drawn: `BBBAR_MODEL.md`, section 5.5). Their errors are correlated
(section 8.1). This section is the model of those correlations; section 9 pushes it through the fit. Code:
`scripts/tools/bbbar_toys.py` (top half), `pdg_match.c_source_tables`.

### 8.1 Why a source model (4.2, AGREED 2026-11-25)

Independent draws per line give a wrong absolute yield uncertainty (too small) and wrong transfers either way
(common shifts cancel in a ratio). Each c is therefore a sum of named sources: **construction correlations**
(one variable per physical BF shared by e/μ lines, charge conjugates, shared PDG entries, isospin copies; node
remainders and LHCb externals recomputed from drawn inputs) and **common components** (section 8.3). Options
were (a) construction correlations only, (c) (a) + ρ = 1 per family (upper bound). The B⁰/B⁺ SL correlation
was set by 4.6 d2 (isospin, B⁺ = 1.076 × B⁰).

### 8.2 Linear source table (M4.1 b)

- c_row = clip(a₀ + Σ_s A_row,s z_s, 0), z_s ~ N(0, 1), A in σ units, frozen at the nominal construction, written
  by `pdg_match.py`. Construction, source kinds, file format and the non-linear parts (clamp, τ rows, D₁
  products; k_d1 carries the D₁ table): `DECAY_TABLE_AND_PDG.md`, section 10.2. 2164 sources act on the sample
  rows (5b JSON).
- Each 1 ± 1 or limit line has its own source (review fix 2026-12-02; was one lumped source per node).
- Only rows that M1 (b) draws carry coefficients (`m_draw` yes / inputs / ratio); the τ line of a broad D\*\*
  state keeps its R only. The 22 N₁/N₂ rows that feed a node remainder (0.012 % of the yield; 449, 458, 459, 495,
  737, 4080, 4108, ...) are not drawn: the remainders they feed keep their 1 ± 1 contribution at nominal. Line
  4319 (N₁ × 0.188, half_limit) is not drawn.
- Node σ weighted by the CC-comb → SR leverage: 93 % PDG error, 6 % measured feeders, 1 % interference term,
  0 % 1 ± 1 feeders (CC-comb → WC-comb 93 / 5 / 2 / 0 %); leading node rows 652, 697, 653/654, 655 are 85-99 %
  PDG error.

### 8.3 Common components (M4.2 A1 + L1; `Samples/dec/c_common_sources.json`, 19 entries)

Modes: *carve* (taken out of the quoted error, which keeps its total), *add* (on top), *merge* (sources become
one), *pair* (B⁰/B⁺ copies share the smaller common part, rest independent). Last column: first-order change of the
transfer σ (percentage points) per 1 σ when the component is switched on, relative to the independent-BF baseline
0.37 / 0.60 / 0.84 % (16 tables, D_M window).

| # | Component | Value, source | Rows | Mode | Δ transfer → SR / → WC-comb / → WC-tight (points) |
|---|---|---|---|---|---|
| 1 | BaBar 2011 D(\*)D̄(\*)K common systematics | Table III cols (i)+(j), √(i² + j²) per mode 3.9-8.4 %, mean ≈ 6 % (arXiv:1011.3929); S042.266 4.2 %, S041.332 3.9 % (averaged with Belle) | 22 PDG ids (646-661, 4204-4219 + conj.) | carve | +0.03 / −0.27 / −0.29 |
| 2 | B(D_s → φπ) = 4.49 ± 0.40 % (S034.6) rescaling inside PDG averages | share 0.9-10.6 % per average (e.g. S042.49 5.5, S042.103 8.5 %); 11 of 12 ids used; LHCb lines inherit S042.49 | 64 rows | carve | +0.13 / −0.17 / −0.33 |
| 3 | D sub-decay normalizations, one per species | D⁺ → Kππ 1.5 %, D⁰ modes 1.5 %, D\*⁺ → D⁰π⁺ 0.73 %, D\*⁰ 1.4 %, D_s → KKπ 1.5 % × number of such D; ρ = 1 is an upper estimate; not on the 22 BaBar rows | measured hadronic | carve | D⁺: +0.04 / −0.11 / −0.16; others ≤ 0.04 |
| 4 | Υ(4S) f₊₋/f₀₀ = 1.052 ± 0.031 (M047R10) | +1.51 % (B⁰) / −1.44 % (B⁺) per σ; only exact, product, node, nonres, isospin rows that are not SL | measured hadronic | add | +0.01 / −0.10 / −0.17 |
| 5 | D_s0\*(2317) → D_sπ⁰ = (100 +0 −19.8) % (M172.1) | one one-sided source (c only rises); toys c/B, B = 1 − 0.2\|z\| clipped at 0.2; analytic column 0.319 c (second moment about the nominal, which is the upper edge) | 790, 791, 4339, 4340 + conj. | merge | 0.00 / −0.02 / −0.04 |
| 6 | LHCb external component model | S042.49 9.8 % (all 20 lines), R\* = 1.32 ± 0.16, 30 % D\*\* composition (D_s\*⁺ lines), D₁ 10 %, bridge 30 % (8 three-body lines), D_s\*/D_s = 0.9 ± 0.4; fit fractions carved last (7 trimmed: fit-fraction part reduced so the parts do not exceed the quoted error); B⁰ lines isospin copies | 623-632, 4182-4192 + conj. | carve | each ≤ 0.015 / ≤ 0.016 / ≤ 0.06 |
| 7 | PDG constrained-fit correlations | not included | 40 rows | – | < 0.01 |
| 8 | B⁰/B⁺ SL overrides (HFLAV isospin averages) | shared override source + 2 % ratio source; B⁰/B⁺ D\*ℓν 2.24 % common, ρ 0.75 | r_SL and τ rows | pair | (ρ = 1, B⁰/B⁺ SL inputs fully correlated: transfer σ 0.37 / 0.67 / 0.91) |

The r_s-LHCb correlation is handled in M5 (section 9.4). Review fixes 2026-12-02 (f₊₋/f₀₀ had reached externals
and 38 SL rows; lumped `unset:` source; overflow cap; D-species count; D_s0\* column 0.2 c → 0.319 c; clamped rows
without gradient; three weak tests) moved transfers by ≤ 0.003 points.

### 8.4 Draw rules (M4.3 S1, P1, D1)

Gaussian sources with symmetrized PDG errors; c < 0 clipped at 0 after the map; D_s0\* one-sided with the nominal
c at the PDG central value (its upper edge); seed 20261202. Reason: rows with σ_c/c ≤ 30 % carry 91-97 % of the
transfer variance and ids with > 10 % asymmetric errors only 0.1-0.4 %.

### 8.5 Analytic covariance and checks (M4.4 a)

Cov(c) = A Aᵀ; a yield or transfer σ = √(J A Aᵀ Jᵀ). Checks: 1000 toys / analytic 0.962-1.001 (toy precision
2.2 %); 4000 toys with two seeds 0.986-1.016; linear toys within 1.1 %; clips change a transfer < 0.5 %; toy
mean shift +0.08 to +0.17 % on yields, ≤ 0.08 % on transfers. 20 full rebuilds of the PDG table with drawn
inputs: every drawn row whose construction did not switch (a switch = the toy picks a different PDG node or entry
for the row) agrees exactly, τ rows to median 0.014 σ_c (max
0.20); 0-6 rows per toy switch construction (B⁺ → K⁺ℓℓ / K\*⁺ℓℓ between two equal PDG nodes, flagged
`node_ambiguous`; f₀(1500)K⁰) and stay nominal by design.

### 8.6 Hand-over and API (M4.5 a)

`SourceModel` (c, a₀, A, names, kind, drawn; `sigma()`, `covariance(rows)`, `delta_c(z)`, `toys(n,
seed=20261202)`), `yield_gradients`, `yield_sigmas`, `toy_check(n=1000)`, `rebuild_check(n=20)`. Its fingerprint
(sha256 of names and A, 16 hex) is stored with every M5 output; `load_np_outputs` refuses a file made with
another source model. Current: 366dc4b291269494.

### 8.7 Sizes (M4 result, current; 16 tables, D_M window, % of comb + hadB yield)

| Quantity (all; e / μ) | every BF independent | construction (M4.1) | with components (M4.2) |
|---|---|---|---|
| transfer CC-comb → SR | 0.37 | 0.370 (0.354 / 0.546) | **0.384** (0.357 / 0.619) |
| transfer CC-comb → WC-comb | 0.60 | 0.601 (0.572 / 0.617) | **0.752** (0.713 / 0.768) |
| transfer CC-comb → WC-tight | 0.84 | 0.872 (0.892 / 0.815) | **1.057** (1.069 / 0.988) |
| yield CC-comb / SR / WC-comb / WC-tight | 1.25 / 1.40 / 1.25 / 1.32 | 1.29 / 1.46 / 1.32 / 1.45 | **1.78 / 1.97 / 1.70 / 1.76** |

- Leading sources of the CC-comb → SR variance: B⁰ → D_s\*⁺D⁻ (S042.103) 15.8 %, φπ rescaling 11.8 %, D\*⁻a₁⁺
  (S042.87) 10.7 %, R(D) 10.4 %, R(D\*) 8.1 %, D⁻a₁⁺ 7.7 %, D⁻D⁺K⁰ 7.2 %, BaBar 2011 common 4.4 %. Of CC-comb →
  WC-comb: common B⁰/B⁺ D\*ℓν part 37.9 % (all pairs 46.5 %), BaBar 2011 19.6 %, φπ 4.9 %, f₊₋/f₀₀ 1.4 %. Every
  LHCb part < 0.4 %, D species < 1 %.
- 350 physical BFs with σ_c in the samples; 13 / 48 carry 90 / 99 % of the CC-comb → SR variance.
- Was: 0.4 / 0.8 % (4.1, 2026-11-24) and 0.38 / 0.81-0.98 % (4.2, 2026-11-25), before the semileptonic
  overrides of 4.6/4.7. The CC-comb → WC-comb transfer fell mainly because broad D\*\* and gap lines are no longer
  drawn (r_bg carries them) and the non-resonant lines are masked.

## 9. Propagation into the SR: linearized tuning and eigen-NPs (M5; DONE 2026-12-04)

*Context.* When a c moves by its σ, the CR prediction changes, the tuning refits and absorbs most of it, and
the SR template changes directly and through the refitted parameters. M5 computes this for every source,
linearly, on MC only, and condenses it, together with the covariance of the tuned parameters, into the NPs of the
SR prior. Code: `bbbar_toys.py` (bottom half: `propagate`, `rs_beta`, `eigen_nps`, `np_yields`,
`write_np_outputs`, `load_np_outputs`, `event_factors`, `validate_refits`), driver
`scripts/5b_BBbkg_c_propagation.py`.

### 9.1 Why the fit decides what survives (facts 2026-12-02, region totals)

σ of the SR comb + hadB yield from all c (run1 e / run1 μ / run2 e / run2 μ): before any tuning 1.90 / 2.14 /
1.96 / 2.13 %; after a free CC-comb normalization 0.34 / 0.67 / 0.40 / 0.51 %; after a refit of N₁ alone 0.64 /
1.07 / 0.69 / 0.99 % (N₁ moves the SR yield by only 0.65-0.75 of its CC-comb change). On totals the parameters
are prior-dominated and N₁ and a are degenerate: the constraining power comes from the shapes, so the
propagation must work per bin (it needs the ntuples).

### 9.2 What is linearized (M5.1 a)

One shared objective (`bbbar_fit.Objective`, section 3): the tuning minimizes it, M5 differentiates it.
Linearization at the tuning's fitted values on Asimov MC made there (5b-relin, DONE 2026-12-12; before: the start
values); ν_nonres held at its tuned value (its boundary); the priors keep their centres; SR objective with the same fitted list and no MC-statistics term (`build_sr_objective`). Per setup:

  F = K + ½ ∇²prior (K = Σ α J_θᵀ V⁻¹ J_θ),  C = F⁻¹,
  G = Σ α J_θᵀ V⁻¹ J_z,  J_z = (∂ν/∂c) A   (CR response per source),
  Δ = F⁻¹ (G + K B)                         (refit of the parameters per source),
  D_SR = J_z,SR − J_θ,SR (Δ − B)              (SR "truth minus prediction" per source σ),

B = truth shift of the parameters per source: a source can move the "true" value of a parameter because the r_s
prior center depends on measured BFs (only the r_s row; section 9.4). Joint e + μ: one setup (`e+mu`),
22 fitted parameters (13 − ν_nonres + 10 normalizations) in the 2026-12-04 run. Options were (b) a frozen reference
configuration in M5 only, (c) region totals only.

**Settings from the nominal tuning** (5b-align, AGREED and DONE 2026-12-10): `5b_BBbkg_c_propagation.py --tuning
BBbkg_weights/bbbar_tuning_<tag>.json` takes from that JSON (`bbbar_io.tuning_settings`) the fit model, regions,
channels, runs, joint or separate channels, the control-region binning (the same edges, so the same bins), the
continuum priors, no_prior and the fitted parameters = the tuning's free parameters but ν_nonres (held at its
boundary). With the nominal mx 3D tuning: 24 fitted (13 − ν_nonres + kt, β + 10 normalizations). The SR keeps
Part A's binning on MissM2 × p_D_l. The output config records the tuning file, fit model and p\*_D form; the
default tag is the tuning tag. **Linearization point** (5b-relin, AGREED and DONE 2026-12-12): the tuning's fitted
values (`tuning_settings(...)['tuned']`, every parameter of the JSON; `--linearize-at start` keeps the start values,
tag `<tag>_start`). Validation refits (5b-relin-run, 2026-12-13): the prior is recentred at θ₀ for them
(`Objective.recentre_prior`: the penalty minus its tangent plane at θ₀; gradient 0 there, Hessian unchanged), so the
Asimov refit returns θ₀ and the check tests the linearization alone (`ref_max_shift` ≈ 0). Reason: at kt = β = 0 the mx factor is 1 and its derivatives differ from those at the fit result
(σ(kt) 0.026 at the start values vs 0.084 from the data fit, 5b-run-mx; parameter block 0.7-1.1 % in 5b vs
1.4-1.7 % in the templates, sr-templates-run). Without
a tuning (tests only) the old defaults stay.

### 9.3 Shape and yield (M5.2 a)

`event_factors(df, component, channel, doc, model, weights)` gives, per candidate and NP, dw at +1 σ (direct c
shift minus the refit term). The SR code fills up/down templates base × (w ± dw) with its own binning and mask,
enters them as histosys + normsys with one name per NP in every channel, and has a yield-only table beside
(`_yields.csv`: np, channel, term, component, nominal, delta, rel). `channel` = setup label (`e+mu`). Options were
(b) per-bin arrays on a fixed bin list, (c) yield only.

### 9.4 Two blocks and the r_s-LHCb term (M5.3 a)

- **c block** `bbbar_c_eig_k`: the D_SR of all sources, refit included. **Parameter block**
  `bbbar_par_eig_<setup>_k`: eigenvectors of C, dθ = Q √λ (λ > 10⁻¹² λ_max), kept whole. Independent by
  construction (c fixed in the tuning), so the covariances add.
- **ν_nonres NP** `bbbar_par_nu_nonres_<setup>` (nu-np, 2026-12-17; only if the tuning fitted ν_nonres, so none since trim, 2026-12-26): ν_nonres is held at its bound 1 in the
  refits, so the parameter block C is conditional on it. The V1 toys (toys-1217) showed that the data barely
  constrain it (spread 0.90, not the at-limit HESSE 0.153) and that r_bg moves with it. `bound_block`: Fisher over
  the fitted parameters plus ν_nonres (the prior's curvature from the inside of the bound), C_full = its inverse;
  the NP moves ν_nonres by σ = √C_full[ν,ν] towards the inside (down) and the others by
  C_full[:,ν] / C_full[ν,ν] × shift, so C + v vᵀ = C_full (no double counting). `--nu-sigma S` replaces σ
  (direction kept). Its template is linear and symmetric like every NP; in truth ν_nonres can only go down.
  `--validate` adds a full nonlinear refit with ν_nonres moved (`validate_bound`; `_validation_nu_<setup>.csv`).
- **r_s-LHCb:** the D_s X constraint on r_s (`BBBAR_MODEL.md`, section 6.5, "Equations", for the symbols M_s,
  U_s, P, f_s and their values) used the LHCb externals; a source that moves the measured upper-vertex D_s rate
  M_s shifts the r_s prior center by

    δr_s = −δM_s / (N₂ (U_s + f_s P)),

  averaged over B⁰ and B⁺ (`rs_beta`; code constants `RS_INPUTS` U_s = 3.972 / 3.959 %, P = 8.16 / 7.43 %; f_s =
  0.2, range 0-0.4; N₂ = 0.93). M_s counts D_s⁺, D_s\*⁺, D_s0\*⁺, D_s1(2460)⁺ (not D_s1(2536)⁺) of measured lines.
  σ(r_s) from **all** c
  sources through β: 0.128 / 0.092 / 0.072 at f_s = 0 / 0.2 / 0.4 (largest single source: φπ rescaling); the
  ≈ 0.07 with ρ ≈ −0.3 in `BBBAR_MODEL.md`, section 6.5, is the 4.2 estimate from the LHCb externals alone.
- Options were (b) one combined covariance, (c) r_s-LHCb neglected (< 0.6 %).

### 9.5 Truncation (M5.4 M1, K1, R1, S1, P1)

c block whitened by 1/√(expected SR bin content, all components, Asimov), so each eigenvalue is a variance in
units of the SR statistical error (a 1 % shift matters on a bin with 0.5 % statistical error, not on one with
10 %) and the cut keeps what matters to the SR fit; SVD; NPs kept until 99 % of the
whitened variance, at most 20 (`KEEP_FRACTION`, `MAX_NPS`); the remainder enters as one yield normsys per SR
term (shape dropped, fraction recorded); named sources stay out of the rotation as their own NPs
(`bbbar_c_src_<name>`: f₊₋/f₀₀, the five D-species sources, B⁰/B⁺ D(\*)eν override and isospin sources) so that
B10 can tie them to the SR fit's own NPs; one decomposition over all SR channels (e and μ, window and sidebands,
comb and hadB). Redone when B5 changes the configuration and at B8. Options were M2 raw events, K2 fixed
number, R2 drop / R3 one extra NP, S2 all rotated, P2 per lepton channel.

### 9.6 Output file (M5.5 C1, O1, T1)

`bbbar_c_nps_<tag>.json`: `meta` (decisions, source-model fingerprint, n_sources, config, convention: "each NP is
the truth minus the prediction of the SR comb + hadB templates for its source direction at +1 σ, linear,
symmetric"), `setups` (channel, fitted, θ₀, Fisher, covariance, σ, Δ, truth shift), `c_nps` (name, variance,
fraction, sparse direction), `named_nps`, `par_nps` (name, channel, dθ, variance), `remainder` per SR term,
`kept_fraction`, `n_bins`, `rs_beta`.

### 9.7 Validation (`--validate N`)

For the N sources with the largest refit, a full nonlinear refit (Gauss-Newton) of the tuning on Asimov data
with shifted c and truth θ₀ + B z (review fix 2026-12-02: truth was θ₀, which faked a 36 % disagreement).
Columns: source, β, largest dθ (linear), refit − linear, SR miss difference.

## 10. M5 results (history; joint e + μ setup, current; run by the analyst 2026-12-04, commit c2bb5c2)

*Context.* What the propagation gives on the real samples, with the M6.3 configuration. It linearizes at the start
values and does not depend on the data fit, so M6.6-M6.8 did not change it (no rerun needed). The JSON `meta`
date 2026-12-05 is the analyst's local date (UTC+9).

### 10.1 Setup

Channels e, μ in one setup; CC-comb + WC-comb; B0_recMissM2 × p_D_l, Part A binning; real continuum priors;
22 fitted parameters; 1018 whitened SR bins (SR window and sidebands, e and μ, ≥ 10 expected events).

### 10.2 NPs

- **c eigen-NPs:** 20 kept (the cap binds), 97.78 % of the whitened variance of the rotated part (1.486, in
  units of the SR bin statistical variance, section 9.5). Shares
  of the first ones: 69.95, 11.21, 7.21, 2.16, 1.25, 1.15 %, then < 1 % each. The leading NP is the B⁰ →
  D(\*)D_s(\*) family (φπ rescaling, S042.103 ± 21 %, S042.254, S042.98, S042.49, D_s0\* source): it moved SR hadB
  by +3.0 % and comb by −0.2 % in the first (per-channel) run; the second is the same family against the BaBar 2011 common part; the third the τ
  ratios R(D\*), R(D). Why the c block exceeds the region-total estimate: hadB is 35 % of SR comb + hadB but 18 %
  (e) / 11 % (μ) of CC-comb, and no model parameter acts on measured lines, so the tuning cannot absorb them.
- **Named NPs** (10; whitened variance): f00_fpm 0.061, D_Kpipi 0.019, D0_modes 0.013, iso_ovr_511_413 0.008,
  iso_ovr_511_411 0.006, ovr_521_423 0.005, Dstp_D0pi 0.003, Ds_KKpi 0.002, ovr_521_421 0.001, Dst0_modes 0.000.
- **Parameter NPs:** 22 (eigenvalues 0.981, 0.935, 0.897, 0.779, 0.528, 0.291, 0.200, 0.052, … down to 10⁻⁵).
- **Remainder** (yield normsys): SR_win_e 0.020 %, SR_win_μ 0.042 %, SR_sb_e 0.253 %, SR_sb_μ 0.362 %.

### 10.3 Size per SR term (relative to the nominal comb + hadB yield)

| SR term | nominal comb + hadB (comb / hadB) | c block (with remainder) | parameter block |
|---|---|---|---|
| window e | 19 719 (12 872 / 6 848) | 1.07 % | 0.85 % |
| window μ | 7 826 (5 205 / 2 621) | 1.57 % | 1.05 % |
| sidebands e | 176 (113 / 62) | 1.22 % | 1.05 % |
| sidebands μ | 78 (52 / 26) | 1.65 % | 1.38 % |

Was (first M5 run, one fit per channel, 2026-12-04): c block 1.06 / 1.46 / 1.19 / 1.55 %, parameter block 1.07 /
1.53 / 1.32 / 1.90 %, 34 parameter NPs, 97.6 % kept. Reading: the parameter block shrinks because the physics
parameters are shared; the μ c block grows because μ now follows a tuning dominated by e.

### 10.4 Expected σ of the tuned parameters

Model parameters: `BBBAR_MODEL.md`, "Parameters at a glance" (5b `setups[0].sigma` equals the closure's
expected σ exactly). Normalizations: fakeD 1.08 % (CC-comb e), 1.42 % (WC-comb e), 1.18 % (CC-comb μ), 1.46 %
(WC-comb μ); θ_qq 0.45, 0.73, 0.54, 0.88 (same order; in units of the off-resonance width: the CR data constrain
the continuum beyond its prior); θ_fakeTracks 0.95 (e), 0.96 (μ) (prior-dominated). Per-channel first run:
larger σ (history: `DECISIONS_LOG.md`, M5).

### 10.5 Validation refits

| Source shifted by 1 σ | β | largest dθ (linear) | refit − linear | SR miss difference |
|---|---|---|---|---|
| φπ rescaling | −0.0578 | 0.0569 | 0.00040 | 1.09 % |
| pdg:S042.103 | −0.0139 | 0.0505 | 0.00035 | 0.74 % |
| pdg:S042.88 | 0 | 0.0418 | 0.00007 | 0.76 % |

The linearization holds on the real samples: refit minus linearization ≤ 0.0004, SR miss within ≈ 1 %. A rerun
reproduced the JSON and yields CSV exactly.

## 11. The first fit on data (history; M6 first run, 2026-12-04)

*Context.* The analyst ran the new tuning once on data with the defaults (a first B6-like fit). It failed, for
two separate reasons; the fixes are M6.6-M6.8. The result must not be used or read as physics.

### 11.1 What ran

Joint e + μ, CC-comb + WC-comb, `kinematic-2d`, 23 parameters, 1382 bins in 8 terms (in-fit bins 142-202 per
term; data 416 846 events in the fit, predicted 471 593 before the tuning, largest bin 5386 predicted).
Committed in c2bb5c2: tuning JSON (old format: no usable or limit flags, `covariance_valid` true while `valid`
false), terms CSV, 8-page PDF.

### 11.2 Closure failure: rounding noise (→ M6.6)

Closure valid, EDM 8.4·10⁻¹¹, start values returned to 10⁻⁹, but **not passed**: HESSE/expected 0.905 (r_s),
0.921 (a), 0.930 (ε), 0.933 (N₂), 0.976 (N₁), 0.977 (k_dds), 0.988-0.994 (θ, r_SL, r_bg, k_etapipi), 0.999-1.000 (s_gap, k_d1);
normalizations 0.984-1.004. Cause: the expected σ is right (finite-difference Hessian = Fisher to 10⁻⁴); HESSE
took steps of 10⁻⁷ to 3·10⁻⁵ σ, where the deviance changes by 10⁻¹² to 10⁻¹⁰ = the rounding noise of the
textbook deviance, which grows with the bin contents (up to 5386 events per bin; synthetic tests had at most
169). A second HESSE moved r_s from 0.995 to 0.941. M5 does not use the deviance and was unaffected. Expected
after M6.6 (synthetic study): HESSE/expected 1.000 for parameters away from a limit.

### 11.3 Data-fit failure: negative weights (→ M6.7, M6.8)

Not valid, EDM NaN, deviance ∞, 8000 calls; errors and correlations NaN. After MIGRAD strategies 1 and 2, the
unprotected Gauss-Newton restart (no limits, no line search) jumped to θ = −1.42, where the direct-D± lines of
the D(\*)D̄(\*)K\* family get weight N₂(1 + θ) = −0.17; one masked bin (CC-comb_win_e bin 13: MissM2 −11 … −9.975,
p_D_l 2.805 … 2.99, 0 data, 0.159 predicted) went to −0.044 and made its term ∞; the last MIGRAD started at ∞
and did not move. The JSON holds that point, not a minimum.

Values there, kept only because they show how far the data pulled (prior pulls in brackets): N₂ 0.40 (−4.1),
r_s 1.58 (+2.3), θ −1.42 (−3.1), a −1.74 (7-body PYTHIA decays at ≈ 10⁻³ of 3-body), r_SL 1.115 (+2.3), r_bg
0.109 (−3.6), k_etapipi 1.60 (on the later limit); θ_qq CC-comb e +3.0, WC-comb e +5.1 (+26 %, +49 %); fakeD
1.026-1.055; prior penalty 86.7. Deviance per term before → after: window 3130-5203 → 222-255 (finite ones),
sidebands 360-485 → 181-232.

The outputs did not mark the failure (`covariance_valid` true, plot "MC after tuning", NaN tokens, closure did
not stop the run, `tuned_weights` read the values without checking): → M6.8.

### 11.4 First look at data: data/MC before the tuning

These numbers are kept here because they come from the fit's own terms CSV and explain the pull; the
diagnosis (B3 fingerprints and the user-run diagnostics script) is in `PART_B_PLAN.md` (B3).

| In-fit data / MC before tuning | CC-comb e | WC-comb e | CC-comb μ | WC-comb μ |
|---|---|---|---|---|
| D_M window | 0.842 | 0.858 | 0.827 | 0.840 |
| D_M sidebands | 0.961 | 0.969 | 0.954 | 0.978 |

- Mostly shape: one free scale per term removes only 7-35 % of the Pearson χ² in the window. In all 8 terms
  data/MC falls with MissM2 and rises with p_D_l (window 0.29-0.53 at p_D_l < 1 GeV, 1.12-1.54 above 3 GeV; data
  mean MissM2 0.56-0.87 GeV² below MC, mean p_D_l 0.12-0.20 GeV above); the sidebands show the same trend 2-3 ×
  weaker. The fakeD normalizations went up, so the deficit is not fakeD. How far the model parameters can move
  the yield within their priors: `BBBAR_MODEL.md`, section 6.15.
- Not new: the old tuning absorbed the same excess (measured hadronic × 2.26 e / × 1.93 μ, two of five weights
  on the lower bound).
- Not luminosity: that would scale window and sidebands alike; Part A finds data/MC = 1.000 ± 0.004 in the run2
  D_M sidebands at the SR cut; off-resonance ratios are 0.91-1.10.
- STATED (analyst, 2026-12-04): the window offset and slope are already there before the `lgb_comb` cut; run1 ≈
  run2; all generic MC is 4 × data luminosity.

### 11.5 Plan (AGREED 2026-12-04) and current state

M6.6, M6.7, M6.8 one at a time (all DONE 2026-12-04/05; sections 3.3, 5, 6), then the analyst's rerun; the data/MC
difference goes to B3; no data-fit value is read as physics until then.

**State on 2026-12-05 (done; result in section 11.6): awaiting the analyst's rerun** (`python3 scripts/5_BBbkg_tuning.py`; commit the
JSON, terms CSV and PDF, which replace the first run). Check first, in this order:
1. Closure passed; HESSE/expected ≈ 1 for every parameter away from a limit; `closure.deviance_at_start` ≈ 0.
2. `status.usable` and `status.reasons`; `status.attempts` and which one was kept.
3. Parameters at or near a limit (s_gap and k_etapipi are the candidates).
4. Prior pulls and σ_post/σ_prior against the first run; deviance per term; the plots.

Reading: if the fit does not reach a valid physical minimum, it is a code problem (M6.7 follow-up); if it is
valid but far outside the priors, the model is missing something → B3 (`PART_B_PLAN.md`).

### 11.6 The rerun (analyst 2026-12-05, commit 4ba2864; checked 2026-12-06)

*Context.* The same setup as section 11.1, after M6.6-M6.8. Record: `DECISIONS_LOG.md`, M6-rerun.

- **Closure: passed.** Valid, start values returned exactly, `deviance_at_start` 0.0; HESSE/expected 0.99998-1.00001
  for all 22 compared parameters (ν_nonres not compared).
- **Data fit: `usable` true, no reasons.** Stage 1 (ν_nonres fixed) MIGRAD valid, deviance 1829.2; stage 2 MIGRAD
  valid, 1826.5, kept. EDM 1.0·10⁻⁵, HESSE accurate (not forced positive), no bin ≤ 0, prior penalty 118.6.
- **On a limit** (why: `BBBAR_MODEL.md`, sections 6.6, 6.11, 6.12; section 5.2):

| Parameter | Value | Limit | Reading |
|---|---|---|---|
| θ | −0.999 | lower, w_direct = 1 + θ = 0 | real pull: 3.6 expected σ (0.18) from −0.35; −1.42 without limits in the first run |
| k_dds | −1.999 | lower, D-type gap lines at weight 0 | gap composition barely seen (below) |
| ν_nonres | 1.000 | upper end of its prior support | idem |
| k_etapipi | 0.000 | lower, c = 0 B⁺ ππ rows | idem; k < 0 alternative recorded for B4 |
| s_gap | 1.145 | upper, smallest map ratio 0.127 | idem; leans to harder leptons |

  The four gap nuisances are multiplied by r_bg = 0.128, so their data-only σ grows to ≈ expected σ / r_bg ≈ 1.5
  (k_dds), 1.4 (k_etapipi), 0.7 (s_gap) (estimate): the minimum is flat and they end in corners; stage 1 sat in
  another corner (k_dds +0.38, ν 0, k_etapipi 1.60, s_gap 0.93). HESSE errors and correlations of parameters on a
  limit are transform artifacts (θ: 1.37, σ_post/σ_prior 3.9; correlations ≈ 0).
- **Values** (prior pull, σ_post/σ_prior; first run in brackets): N₁ 1.080 ± 0.023 (1.072); N₂ 0.335 ± 0.052 (−4.6,
  0.40; 0.399); r_s 1.62 ± 0.22 (+2.5, 0.86; 1.575); ε −0.020 ± 0.022 (−1.1, 0.11); a −1.70 ± 0.11 (free; −1.74);
  r_SL 1.100 ± 0.009 (+2.0, 0.18; 1.115); r_bg 0.128 ± 0.028 (−3.3, 0.04; 0.109); k_d1 0.10 (prior); fakeD 1.03-1.05;
  θ_qq CC-comb / WC-comb e +4.5 / +6.7, μ +1.0 / +1.9 (first run +3.0 / +5.1, +0.2 / +0.9); fakeTracks ±0.9-1.0.
- **Deviance per term** before → after: windows 3130-5203 → 210-245, sidebands 360-485 → 181-221; per bin
  CC-comb 0.91-1.24, WC-comb sidebands 1.22-1.41, WC-comb windows 1.52 (e) / 1.67 (μ).
- **Plots:** projections follow the data; worst residual a data excess (pull +3 to +5) at p_D_l ≈ 3-3.5 GeV in the
  WC-comb windows, e and μ.
- **Raised:** (1) all large pulls (N₂, θ, r_bg, a) remove soft-D / high-MissM2 components, the direction of the
  pre-tuning difference (section 11.4): the physics parameters absorb it → B3; (2) a = −1.70 puts 7-body PYTHIA
  decays at ≈ 10⁻³ of 3-body; (3) the e/μ split of θ_qq is not produced by shared physics parameters; (4) WC-comb
  windows fit worst; (5) the JSON's `meta.decisions` points to the deleted `B1_MODEL_CODE_REVIEW.md`.
- **Next:** B3 diagnostics (`PART_B_PLAN.md`, section 5); profile scans of θ and the gap nuisances (proposed, a
  separate point).

## 12. The Fisher design tool (design topic 5; Use A at B4, Use B at B7)

*Context.* Which parameters can the control-region data determine, and which CC-comb cut predicts the SR best?
Both questions are answered from the expected covariance, without fitting data.

- **Tool** (AGREED): `bbbar_fit.Objective.fisher` and `expected_covariance` (section 4). Use A = model design with
  the cut fixed (B4: each parameter free, with prior, merged or fixed); Use B = CC-comb cut optimization with the
  model fixed (B7). First validated against HESSE: the old JSON's HESSE is not a covariance (section 1.1); on the
  first run the closure ratios were 0.905-1.000 (noise, section 11.2); after M6.6 1.0000 on synthetic data; the
  real check is the rerun.
- **Quantity.** σ_B/B = √(gᵀ C g)/B_SR, C from the Fisher matrix of the fit on MC (Asimov) with contamination
  nuisances and MC statistics, g = ∂(SR comb + hadB yield)/∂θ. This is exactly the M5 parameter block per SR
  term (section 10.3; g from J_θ,SR). Only MC enters. The B7 target adds the transfer term u × D (both computed by
  `scripts/9_BBbkg_cut_scan.py`, b7-transfer) and is in `PART_B_PLAN.md` (B7). Note: the design review wrote "the Fisher matrix of the CC-comb fit"; the agreed fit is
  joint CC-comb + WC-comb (M6.3).
- **Inputs available now:** the committed 5b JSON holds the joint Fisher matrix and C (`setups[0].fisher`,
  22 × 22). Options in the code: `--fix`, `--no-prior` (tuning), `Objective(no_prior=..., fitted=...)`. A diagnostic
  of 4.1: the Fisher run with the leading 20-50 BFs as constrained NPs. No dedicated B4 script exists yet; B7: script 9.
- **Next** (plan 2026-12-04): B4 Use A from the committed 5b Fisher matrix. The parameter questions B4 must answer
  are listed in `BBBAR_MODEL.md`, section 10.
- B7 use of the tool, with its statistics (PROPOSED, design review I8): `PART_B_PLAN.md` (B7).

## 13. How to run and what to commit

The analyst runs these scripts (they read the ntuples); commit only the listed aggregated outputs.

| Command | When | Writes (commit) |
|---|---|---|
| `python3 scripts/5a_continuum_priors.py` (`--regions`, `--channels`; `--regions R --cut "..."` for a new cut) | once per region cut; again after B7 | `BBbkg_weights/continuum_priors.json` |
| `python3 scripts/5_BBbkg_tuning.py` | after 5a; now: the rerun | `bbbar_tuning_<tag>.json`, `_terms.csv`, the PDF |
| `python3 scripts/5b_BBbkg_c_propagation.py --channels e mu --runs run1 run2 --validate 3` | when the configuration or source model changes | `bbbar_c_nps_<tag>.json`, `_yields.csv`, `_validation_<setup>.csv` |
| `python3 scripts/12_BBbkg_v3_projections.py --tuning BBbkg_weights/bbbar_tuning_<tag>.json` | for a tuning run before the V3 monitor existed, or with `--nu-sigma S` / `--nu-hesse` (5 runs it itself; default ν_nonres σ 0.90) | `bbbar_tuning_<tag>_v3.csv`, `_v3_bins.csv`, `_v3.json`, the `_v3.pdf` |
| `python3 scripts/5_BBbkg_tuning.py --regions CC-comb --pd-form mx --tag kinematic-3d_CC_run1+run2_nominal_fdtilt` and the same with `--regions WC-comb` (`_WC_` tag) | for V4 (the two can run at the same time) | `bbbar_tuning_<tag>.json`, `_terms.csv`, the PDFs, the `_v3` files |
| `python3 scripts/13_BBbkg_cross_prediction.py --cc <CC-only JSON> --wc <WC-only JSON>` | V4, after the two single-region tunings | `bbbar_v4_<tag>.csv`, `_terms.csv`, `_split.csv`, `_bins.csv`, `.json`, the PDF |
| `python3 scripts/14_BBbkg_pair_truth.py` | b6-pairs (MC only), after the tilt-nominal joint and single-region tunings and their V4 | `bbbar_pairs_<tag>.csv`, `_fingerprints.csv`, `_verdict.csv`, `_shares.csv`, `.json`, the PDF |
| the two single-region tunings and the joint one with `--fakeD-win` (tags `..._fdtilt_fdwin`), then script 13 on the two `_fdwin` JSONs | fdwin study (2026-12-20) | as above, tags ending in `_fdwin` |
| the two single-region tunings with `--pv-up` (same commands, tags `..._fdtilt_kpv`), the joint one `python3 scripts/5_BBbkg_tuning.py --pd-form mx --pv-up`, then script 13 on the two `_kpv` JSONs | k_pv study (b6-dplus-code, 2026-12-21; the three tunings can run at the same time) | as above, tags ending in `_kpv` |
| the CC-only tuning with `--dplus-up` (tag `..._CC_..._fdtilt_dpup`), the joint one `python3 scripts/5_BBbkg_tuning.py --pd-form mx --dplus-up`, then script 13 with `--cc` the `_dpup` CC-only JSON and `--wc` the plain WC-only one (`..._WC_run1+run2_nominal_fdtilt.json`, 2026-12-19) | k_dpup diagnostic (b6-dplus-diag, 2026-12-21; can run at the same time as the k_pv tunings) | as above, tags ending in `_dpup` |
| `python3 scripts/15_RD_fit.py --templates BBbkg_weights/bbbar_sr_templates_<tag>` (no ntuples) | after script 7 | `rdfit_<tag>.json`, `_parameters.csv`, `_samples.csv`, `_correlation_<stage>.csv`, `_fakeD.csv`, the PDF in `plots/rd_fit/` |
| `python3 scripts/tools/bbbar_toys.py` (no ntuples) | when the c or components change | `Samples/dec/c_common_sources.json`; prints source count and toy checks |

- Options of the tuning: `--channels`, `--runs`, `--regions`, `--fit-model`, `--alpha`, `--separate-channels`,
  `--fix NAME…`, `--no-prior NAME…`, `--minos`, `--toys N` (e.g. 50), `--samples-dir`, `--wc-dir`, `--priors`,
  `--continuum-placeholder W`, `--no-data-binning`, `--no-plots`, `--tag`. 5b shares the loader options plus
  `--validate N` (default 3). Needs uproot, numpy, pandas, lightgbm, iminuit (tuning), matplotlib.
- `.gitignore` whitelists `BBbkg_weights/`, `BBbkg_weights/*.csv` (since 2026-12-04) and
  `Notebooks/Plotting/plots/bbbar_tuning/`.

## 14. Code and tests

| File | Content |
|---|---|
| `scripts/tools/bbbar_fit.py` | `Term`, `Part`, `Norm`, `Objective` (ν, deviance, variance, priors, Jacobians, Fisher, Gauss-Newton), `auto_edges`, `physical_limits`, `default_limits`, `minuit_fit`, `safe_gauss_newton`, `poisson_toys` |
| `scripts/tools/bbbar_io.py` | loaders, `FIT_MODELS`, `all_edges`, `build_cr_objective`, `build_sr_objective`, `read_continuum_priors`, `check_other_tdtl` |
| `scripts/tools/bbbar_v3.py` | the V3 monitor (section 6.3): `build_v3_objectives`, `v3_evaluate`, `tuning_covariance`, `run_v3` |
| `scripts/tools/bbbar_toys.py` | M4 components and `SourceModel`; M5 propagation, eigen-NPs, outputs, `event_factors`, validation |
| `scripts/5_BBbkg_tuning.py`, `5a_continuum_priors.py`, `5b_BBbkg_c_propagation.py` | drivers (section 13) |
| `bbbar_model.py` (`cr_sides`, `sr_sides`, `group_name`, `tuned_weights`) | `BBBAR_MODEL.md`, section 8 |

Tests (no ntuples needed; all pass 2026-12-05). Run from the repository root:

    python3 scripts/tests/test_bbbar_fit.py      # ~3-5 min
    python3 scripts/tests/test_bbbar_toys.py     # ~1-2 min
    python3 scripts/tests/test_bbbar_tuning.py   # ~8 min

- `scripts/tests/test_bbbar_fit.py` (9): derivatives (θ to 5·10⁻³, c rows to 10⁻⁹); Gauss-Newton recovers truth;
  linearization vs full refits (10 %; r_s-LHCb path 5 %); eigen-NPs, event factors, JSON round trip; `rs_beta`;
  CR assignment and `auto_edges`; MC statistics; deviance curvature = Fisher (2·10⁻³); driver dry run.
- `scripts/tests/test_bbbar_toys.py` (8): linear table reproduces the c; shared sources; drawn rows; carve keeps
  σ; f₊₋/f₀₀ signs; D_s0\* one-sided; toys vs analytic (5 %); rebuild check.
- `scripts/tests/test_bbbar_tuning.py` (7): stable deviance (≈ 5·10⁵ events per bin; old form failed with ratio
  114); fit robustness (weights ≥ 0 at both bounds of every parameter, safe Gauss-Newton, two stages); output
  flags (committed first run refused); Minuit closure; joint objective and options; dry run (closure passes, 23
  parameters, 3184 synthetic bins, `tuned_weights` = prediction to 10⁻⁹); review fixes.

## 15. Open items about the fit

| Item | Status | Where |
|---|---|---|
| Analyst's rerun of the tuning after M6.6-M6.8; check as in section 11.5 | DONE 2026-12-06 (section 11.6) | – |
| Data/MC shape difference before the tuning (section 11.4) | DONE (slow D of PYTHIA decays; p\*_D form) | B3, `PART_B_PLAN.md` |
| B4 Use A from the 5b Fisher matrix: which parameters free, with prior, fixed | DONE (trim: 22 fitted, 7 fixed) | B4 |
| Fit mask ≥ 1 raw MC event vs ≥ 10 or merged bins | kept as it is; script 15 merges bins to at least 10 events | B5 |
| Linearization and truncation at the tuned point; ν_nonres at its fitted value; parameter block from the data fit | DONE (5b-relin; ν_nonres is fixed since trim) | B8 |
| s_gap limit and flag until the recommended gap MC replaces the toy maps | recorded | M3 follow-up |
| Continuum priors stale at the new control-region cut (b7-cut): rerun 5a | DONE 2026-12-23 (b7-cut-run) | B7 |
| fakeL misID systematic from the Belle II PID fake-rate uncertainty | to do | – |
| nROE term only after the origin of the nROE mismatch is known (I11) | AGREED condition | B3 / validation |
| B10: SR templates from `event_factors` with the SR's own mask (histosys + normsys); MissM2 tails and transfer term DONE (b10-tails, b10-transfer); named NPs tied to the SR fit's NPs; tuned and PID weights on the SR templates (`create_workspace` has no modifier hook yet); pyhf normsys convention (exponential) vs the linear one here; whether the SR keeps PID weights | DONE on the present ntuples (sections 7.4, 7.5) | B10, `PART_B_PLAN.md` |
| Notebooks to `tuned_weights`, removal of the deprecated functions | to do with the new ntuples | piece 5 |
| `_validation_e.csv`, `_validation_mu.csv` (per-channel run) beside the joint outputs | DELETED 2026-12-08 (user: remove outputs no longer needed) | – |
| Stale texts: `5_BBbkg_tuning.py` docstring (minimizer chain, "M6.1-M6.5"), `bbbar_toys.propagate` docstring ("per lepton channel"), `scripts/README.md` and `README.md` (old script) | to fix | code / READMEs |
