# Part A: signal-region BDT cut optimization (DONE)

*Naming (2026-12-01): Part B steps renumbered (old B0–B9 = new B1–B10; step B1 is the former B0, the decay-table step); the Part B design pieces are now "design topics"; the old plan was split into PLAN_A/B/C. Regions renamed 2026-12-01: SR, CC-comb (former comb CR), WC-tight (former WC with the SR cut), WC-comb (former WC); RS is now CC. In this file "CR" still means a control region in general (the D_M sidebands, off-resonance and the combinatorial placeholder of section 4.2); CC-comb is the comb BDT region of Part B.*

**Main goal.** Choose the cut on the four multiclass-BDT outputs that defines the signal region (SR) of
the inclusive tagged R(D+) analysis, using a target that includes the data/MC mismodeling measured in
control regions. The result is the new `util.lgb_tight`.

This file is Part A of the former working document `docs/BDT_OPTIMIZATION_AND_BBBAR_PLAN.md` (last
updated 2026-11-27), rewritten on 2026-12-01 as one self-contained document. Part A is finished; this file
records what was done, why, what came out, and what is left. Part B (the BBbar background model) is in
`docs/PLAN_B_BBBAR_MODEL.md`; Part C (the global K_L check) is in `docs/PLAN_C_KL_CHECK.md`.

**How to read this file.** Sections 1–2 give the goal and the result; that is enough for most readers.
Sections 3–4 explain how the result was obtained. Sections 5–6 hold the numbers and checks. Section 7
lists the decisions, section 8 what is still open, section 9 the reasons behind the main choices, and
section 10 the code.

**Status labels**

| Label | Meaning |
|---|---|
| **DONE** | implemented and run |
| **AGREED** | discussed and agreed, not implemented yet |
| **STATED** | an input or fact provided by the analyst |
| **PROPOSED** | suggested, not yet discussed point by point |
| **OPEN** | still to be settled |
| **SETTLED / FIXED** | (used in the record of section 8) a question answered, or a bug repaired, on the given date |

**Terms used in this file**

| Term | Meaning |
|---|---|
| BDT outputs | the four class probabilities of the multiclass BDT: `sig_prob`, `fakeD_prob`, `continuum_prob`, `combinatorial_prob` |
| SR | signal region: the BDT cut of this file, then the best-candidate selection, then the D_M signal window |
| CR | control region: a sample where one background dominates and data can be compared with MC |
| BCS | best-candidate selection: one candidate per event, the one with the smallest `B_D_ReChi2` |
| D_M signal window | 1.855 < D_M < 1.885 GeV (reconstructed D mass) |
| D_M sidebands | D_M < 1.85 or 1.9 < D_M (GeV) |
| Dτν | the signal, B → D τ ν |
| fakeD | the reconstructed Kππ combination does not come from a real D± (`bkg_fakeD`) |
| continuum | true D and true ℓ, but the event is e⁺e⁻ → qq̄ (`B0_isContinuumEvent == 1`), not Υ(4S) → BB̄ (`bkg_continuum`) |
| comb | combinatorial background (`bkg_combinatorial`): true D and true ℓ, but from *different* B mesons of the same BB̄ event |
| hadB | `bkg_hadronicB_secondaryL`: true D and true ℓ from one B, but the B decay is hadronic (e.g. B → D D(s) X) and the lepton is a *secondary* one from a charm decay |
| fakeL, fakeTracks | the lepton is not a true lepton; one of the D daughters' tracks is a fake or clone track |
| the six backgrounds | fakeD, continuum, comb, hadB, fakeL, fakeTracks: the non-physics backgrounds the BDT is trained to suppress |
| physics backgrounds | D(\*,\*\*)ℓν and D(\*,\*\*)τν other than the signal; they are not part of the target |
| FOM | figure of merit; here the binned significance Z |
| σ_S/S | expected relative uncertainty of the Dτν yield (the target of the optimization) |
| half A, half B | the MC (and CR data) split by event number: even = half A (optimize), odd = half B (validate) |
| n, δ | normalization and shape mismodeling fractions measured in a CR (section 4.2) |
| run1, run2 | the two data-taking periods; run1 ≈ 365/fb, run2 (partial) ≈ 125/fb, total ≈ 490/fb (STATED; `docs/PLAN_B_BBBAR_MODEL.md`, section 2 'Samples and regions') |

The truth categories are defined in full in `docs/ANALYSIS_CONTEXT.md`.

---

## 1. Goal

- Choose the thresholds t1–t4 of the multiclass BDT cut

  `sig_prob > t1 and fakeD_prob < t2 and continuum_prob < t3 and combinatorial_prob < t4`,

  the same for the e and μ channels.
- This is an **intermediate working point**. The target includes the data/MC mismodeling measured in
  control regions, but it is built without the final fit setup. Once the full Asimov fit is ready, the
  cut is re-optimized on the total R(D) uncertainty.
- A FOM-based optimization is acceptable. Systematics may dominate, so the purely statistical R(D)
  uncertainty is not the target; σ_S/S with CR systematics is.

## 2. Result in brief

**The final cut (new `util.lgb_tight`, DONE):**

`sig_prob>0.52 and fakeD_prob<0.13 and continuum_prob<0.11`

(no `combinatorial_prob` cut). It is the "tight" working point: the loosest point within 1σ_Z of the
optimum found by Optuna.

| | final tight (new `lgb_tight`) | previous `lgb_tight` |
|---|---|---|
| σ_S/S, half A (optimization) | 12.9 % | 13.0 % |
| σ_S/S, half B (validation) | 15.7 % | 15.9 % |
| half B: stat / norm / shape | 11.8 / 9.8 / 3.1 % | 11.8 / 10.3 / 2.6 % |
| S, B (half B) | 1270, 38520 | 1038, 25390 |

Numbers at run2 data luminosity (≈ 125/fb); S = Dτν yield, B = six-background yield in the fit bins of
the D_M signal window; CRs used: D_M sidebands and off-resonance. Full table in section 5.

Headline observations:

- Compared with the previous cut, the new one keeps about 22 % more signal at a slightly better σ_S/S.
- The CR systematics move the optimum to tighter fakeD and continuum cuts than a statistics-only
  optimization would choose.
- The data/MC ratio in the CRs depends on the BDT outputs (section 6). This is an open item.

---

## 3. Setup

### 3.1 Inputs and samples

- **MC.** Run2 generic MC. Run1 e was partly used in the BDT training, so it is not used here.
- **Candidate-level samples** (no MVA cut, no BCS) from `bco.load_candidates` (trees `B0_e`, `B0_mu`).
  The `MC_*_loose` trees were not used: they were taken to be post-BCS after `lgb_loose` (corrected
  2026-12-01: the trees were regenerated without BCS). Candidate-level samples are needed in any case
  (user, 2026-12-01): the tuned cut is applied before BCS, so each iteration starts from the candidates →
  applies the cut → BCS → evaluates → tunes the cut for the next iteration.
- **MC corrections.** PID weights (`CORRECTIONS = ['pid']`), one weight per candidate.
- **Luminosity.** MC weights × `LUMI_SCALE = 0.25` (generic MC = 4 × data), so yields, Z and σ_S/S are
  at data luminosity. Bin thresholds count raw MC events.
- **Halves.** Optimize on half A (even event number), validate on half B. Half yields are scaled to the
  full luminosity (`HALF_LUMI_FACTOR = 2`). Control regions use the same half of their data and MC.
- **Independent cross-check:** run1 μ.

### 3.2 Selection chain

- MVA cut → BCS (minimum `B_D_ReChi2`) → D_M signal window (1.855–1.885 GeV), as in the fit. BCS
  therefore competes candidates from the whole D_M range.
- This is the nominal chain (`bcs_order='cut_then_bcs'`). It equals lgb_loose without BCS → lgb_tight →
  BCS.
- The old chain (lgb_loose → BCS → lgb_tight, then thought to be the chain of the `MC_*_loose` trees) is
  reproduced with `bcs_order='bcs_then_cut', bcs_base=util.lgb_loose` (corrected 2026-12-01: the trees were
  regenerated without BCS, so their tables follow the nominal chain lgb_tight → BCS).
- e and μ are independent channels; their Z² add.

### 3.3 Key cuts and samples

| Name | Definition |
|---|---|
| `lgb_tight` (SR, new) | `sig_prob>0.52 and fakeD_prob<0.13 and continuum_prob<0.11` |
| `lgb_tight` (previous) | `fakeD_prob<0.09 and continuum_prob<0.15 and combinatorial_prob<0.35` |
| `lgb_loose` | `sig_prob>0.2 and fakeD_prob<0.15 and continuum_prob<0.5 and combinatorial_prob<0.6` |
| D_M signal window | `1.855 < D_M < 1.885` |
| D_M sidebands | `D_M < 1.85 or 1.9 < D_M` |

| Sample | Trees |
|---|---|
| correct charge (CC), candidate level | `B0_e`, `B0_mu` |

(The CC-comb cuts and the wrong-charge (WC) trees belong to Part B: `docs/PLAN_B_BBBAR_MODEL.md`.)

---

## 4. Method

### 4.1 Statistical target

- Signal s = Dτν. Background b = the six backgrounds: fakeD, continuum, comb, hadB, fakeL, fakeTracks.
  Physics backgrounds (D(\*,\*\*)ℓν/τν) enter neither.
- Binned FOM in the SR fit binning (`MM2_bins_sr × p_D_l_bins_sr`):

  Z² = Σ_channels Σ_bins ŝ(ŝ − 1)/(n − 1) (default `estimator='unbiased'`), or ŝ²/n (`'plain'`).

- Why the default: the plain estimator carries an MC-statistics excess p(1 − p)(1 − e^−(s+b)) per bin.
  The default removes it exactly for every n ≥ 2, with a generalization for weighted MC. The derivation
  is in the module docstring and the notebook; the tests check it by exact Poisson summation.
- Only bins with ≥ 10 raw MC signal + background candidates enter (`MIN_BIN_COUNT`).
- `excess_frac` reports the share of Z² that the plain estimator would add.

### 4.2 Control-region systematics

Each CR compares total data with total MC after the same BDT cut and BCS, in its own 2D binning: the
0.1–99.9 % quantiles of the region's BCS candidates without a BDT cut, 20 bins per axis, with overflow
counted in the edge bins. It gives two fractions:

- **Normalization** n = max(|R − 1|, σ_R), with R = data/MC. The offset is kept as an uncertainty. On
  one half: n² = max((R − 1)² − σ_R,half², 0) + σ_R².
- **Shape** δ = excess variance after scaling MC to the data total. Adjacent bins with fewer than 10
  expected events are **merged** into groups of ≥ 10 (not dropped), so no event is lost
  (`utilities.excess_variance`, `low_count='merge'`). At least 10 groups are needed; with fewer, δ comes
  from the M²miss projection, or is 0. In practice the projection is almost never used: a sample too
  sparse for 10 groups in 2D is too sparse in the projection as well.
- **Rule for future code (STATED 2026-11-13):** data/MC comparisons merge low-count bins; they do not
  drop them. This applies to CC-comb and to the tuning (Part B) too.

| Region | Data / MC | Describes in the SR |
|---|---|---|
| D_M sidebands | on-resonance run2 data + run1 μ / the matching MC | fake D from BB̄ events |
| Off-resonance | run1 + run2 off-resonance data / MC; Mbc and ΔE recomputed at 10.58 GeV before the offline cut and the BDT | all qq̄ events (`B0_isContinuumEvent == 1`) |
| Combinatorial | placeholder with hand-set n, δ; not active. Decision (user, 2026-12-01): Part A uses **no BBbar background control region** (CC-comb, WC-tight, WC-comb): the BBbar MC is badly modeled and would bias the SR tuning; to reconsider once the BBbar weights are tuned, most likely still no | `bkg_combinatorial` (comb); to be replaced by the Part B result (step B10), whose `applies_to` must then cover hadB (`bkg_hadronicB_secondaryL`) too (leftover A-3) |

The regions partition the SR backgrounds by event origin, so no SR event is counted twice.

### 4.3 The target with CR systematics

σ_S/S of the Dτν yield comes from the Fisher matrix of

ν_i = μ s_i + b_i + Σ_k α_k b_k,i,

with a Gaussian prior of width n_k on each α_k (k = CR) and per-bin variance s_i + b_i + Σ_k (δ_k b_k,i)².
Single-bin form:

(σ_S/S)² = (S + B)/S² + Σ_k (n_k² + δ_k²)(B_k/S)².

- Without CRs, σ_S/S = 1/Z exactly.
- The result is broken down into stat, norm and shape parts, plus the impact of each region.

### 4.4 Search and working points

- **Grids:** thresholds on grids of 35 points uniform in single-cut Dτν efficiency, from 1 down to 0.10,
  rounded to 2 decimals.
- **Coordinate descent:** three starts (open, lgb_tight, lgb_loose). A check of the 80 grid neighbors
  restarts the descent if a diagonal move is better.
- **Optuna cross-check** (multivariate TPE or CMA-ES): the top 10 trials of half A are re-evaluated on
  half B, and the best one there is kept.
- **Optuna Pareto front** (NSGA-II): the statistical vs the systematic part of σ_S/S.
- **Working points:**
  - tight = the loosest point within 1σ_Z of the optimum (σ_Z from bootstrap), reached by greedy
    loosening;
  - loose = the loosest point within 5 % of the optimum.

### 4.5 Choice of the final working point

Three candidates, all with the CR systematics: the coordinate descent, the Optuna cross-check, and the
minimum of the Pareto front. They were judged on the validation half B. **Optuna was chosen**; tight and
loose then follow from the working-point rules of section 4.4. The final tight point became the new
`lgb_tight`.

---

## 5. Results

Numbers are at run2 data luminosity (≈ 125/fb), with half yields scaled to the full run2 sample. CRs:
D_M sidebands + off-resonance. S and B are the Dτν and the six-background yields in the fit bins of the
D_M signal window.

| Working point | Cut | σ_S/S, half A | σ_S/S, half B | half B: stat / norm / shape | S, B (half B) |
|---|---|---|---|---|---|
| final optimum | `sig_prob>0.56 and fakeD_prob<0.13 and continuum_prob<0.11 and combinatorial_prob<0.89` | 12.8 % | 15.1 % | 11.8 / 8.9 / 3.2 % | 1239, 36606 |
| **final tight = new `lgb_tight`** | `sig_prob>0.52 and fakeD_prob<0.13 and continuum_prob<0.11` | 12.9 % | 15.7 % | 11.8 / 9.8 / 3.1 % | 1270, 38520 |
| final loose | `sig_prob>0.52 and fakeD_prob<0.14 and continuum_prob<0.11` | 13.4 % | 16.2 % | 11.8 / 10.6 / 3.6 % | 1325, 42114 |
| previous `lgb_tight` | `fakeD_prob<0.09 and continuum_prob<0.15 and combinatorial_prob<0.35` | 13.0 % | 15.9 % | 11.8 / 10.3 / 2.6 % | 1038, 25390 |
| `lgb_loose` | `sig_prob>0.2 and fakeD_prob<0.15 and continuum_prob<0.5 and combinatorial_prob<0.6` | 16.2 % | 16.9 % | 11.3 / 10.7 / 6.7 % | 1894, 81086 |

Other findings:

- **Statistics only.** The optimum is much looser: `sig_prob>0.38 and fakeD_prob<0.17 and
  continuum_prob<0.57`, Z* = 9.56 ± 0.16 on half A. The CR terms move it to tighter fakeD and continuum
  cuts.
- **Bin threshold.** With a threshold of 5, 10 or 20 events, the optimum barely moves: only the fakeD
  threshold shifts, between 0.17 and 0.21. The plain estimator would choose a different point
  (`sig_prob>0.5 and fakeD_prob<0.13 and combinatorial_prob<0.46`).
- **CR measurements at the final tight cut:**
  - D_M sidebands: R = 1.000 ± 0.004, δ = 6.8 % (χ²/ndf = 398/101);
  - off-resonance: R = 1.07 ± 0.03, δ = 6.8 % (χ²/ndf = 38/34).

## 6. Diagnostics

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

So the MC models these outputs imperfectly in the CRs, and the offset term R − 1 partly follows the cut.
This is open item A-2 of section 8.

---

## 7. Decisions

| # | Decision | Status | Where |
|---|---|---|---|
| D1 | One cut on four BDT outputs, the same for e and μ | DONE | section 1 |
| D2 | Intermediate working point; re-optimize on the total R(D) uncertainty once the full Asimov fit is ready | DONE (the re-optimization is open item A-5) | sections 1, 8 |
| D3 | FOM-based target with CR systematics, not the statistical R(D) uncertainty | DONE | sections 1, 4.3 |
| D4 | Run2 generic MC, candidate level, PID weights, scaled to data luminosity; optimize on half A, validate on half B; run1 μ as cross-check | DONE | section 3.1 |
| D5 | Nominal chain: MVA cut → BCS → D_M signal window | DONE | section 3.2 |
| D6 | Unbiased (factorial-moment) FOM estimator; bins with ≥ 10 raw MC candidates | DONE | section 4.1 |
| D7 | CR systematics n = max(\|R − 1\|, σ_R) and δ from the excess variance; low-count bins merged, not dropped | DONE; the merging rule STATED 2026-11-13 for all future code | section 4.2 |
| D8 | CRs used: D_M sidebands and off-resonance; the combinatorial (BBbar) control region is a placeholder, not active; no BBbar background control region in the SR tuning (user, 2026-12-01: the BBbar MC would bias it; reconsider after the BBbar weights are tuned, likely no) | DONE | section 4.2 |
| D9 | Search: coordinate descent, Optuna cross-check, Optuna Pareto front; tight = loosest within 1σ_Z, loose = loosest within 5 % | DONE | section 4.4 |
| D10 | Optuna chosen on half B; final tight = new `lgb_tight` | DONE | sections 4.5, 5 |

## 8. Leftovers and where they stand

Items left open by Part A (old section A.11), with their place in the new document set. Part A is done;
these items do not block it. They are also independent of the Part B step table.

| # | Item | Status | Where it stands (2026-12-01) |
|---|---|---|---|
| A-1 | Sculpting check of the new working point (N−1 study on candidate-level components) and the q² < 3 data/MC check of the BDT outputs (notebook 7, section 13) | OPEN | Part A leftover |
| A-2 | The BDT-output dependence of the data/MC ratio in the CRs (section 6) | OPEN | Part A leftover |
| A-3 | Replace the combinatorial placeholder with the Part B result; its `applies_to` must then cover hadronicB_secondaryL (hadB) too. Whether the BBbar background control regions then enter the SR tuning: reconsider at that point, most likely not (user, 2026-12-01) | OPEN | Part B step B10 (hand-over to the SR), `docs/PLAN_B_BBBAR_MODEL.md`, section 5 'Steps' and section 7 'Open issues' |
| A-4 | Regenerate the PID weights with the Belle II systematics framework (the PID weights moved the optimum a lot), then re-check | OPEN | Part A leftover |
| A-5 | Re-optimize on the total R(D) uncertainty once the full Asimov fit is ready | OPEN | after the full Asimov fit; step B10 also re-checks the SR optimum |
| A-6 | A global K_L correction from Part C, if one is needed, would apply to all MC; with a correction, the D_M-sideband and off-resonance measurements are redone | OPEN (Part C not started) | Part C, step C3 (K3), `docs/PLAN_C_KL_CHECK.md` |
| A-7 | Low-count bins: merged, not dropped | SETTLED 2026-11-13 | section 4.2 corrected; the section 5 numbers were produced with merging |
| A-8 | Half A/B split read a column `event` that the loader no longer keeps | FIXED 2026-11-13 | see below |

*A-8 in detail (FIXED 2026-11-13).* The half A/B split read a column `event` that the loader no longer
keeps since `apply_mva_bcs` stopped renaming the event IDs (e33ce1d); it now uses `__event__`. A fresh run
of notebook 7 would have stopped with a KeyError. Cached candidate files written before e33ce1d have the
old names and must be regenerated.

*Related, from Part B (update 2026-11-30, user).* The old fakeD scale factors (0.87 for run1, 1.0 for
run2) were one reason for Part A. They are obsolete and not used any more (they are still hard-coded in
`5_BBbkg_weights_optuna_minuit.py`, to be removed). The fakeD normalization is to be re-measured in the D_M
sidebands with the tuned SR cut of Part A, consistently for run1 and run2. Details:
`docs/B_DESIGN_REVIEW.md`, section 3 'Target of the CC-comb cut optimization' (contamination priors), and `docs/B1_MODEL_CODE_REVIEW.md` (point M6, the adapter for `5_BBbkg_weights_optuna_minuit.py`).

## 9. Reasoning behind the main choices

- *Unbiased FOM estimator:* the plain s²/n gains p(1−p) per bin from MC fluctuations alone, which moves
  the optimum; the factorial-moment form removes this exactly.
- *Optimize on half A, choose on half B:* every search picks its own best fluctuation; only an
  independent half can compare methods fairly.
- *CR systematics in the target:* the statistical FOM alone prefers loose cuts that keep poorly modeled
  backgrounds; with n and δ the optimum moves to where the MC can be trusted.
- *n = max(|R−1|, σ_R):* the measured offset already contains the statistical scatter; adding σ_R again
  would count it twice.

## 10. Files and tests

| File | Role | Status |
|---|---|---|
| `scripts/tools/bdt_cut_optimization.py` | module: candidate loading, fast FOM, control regions, Fisher target, search, working points, diagnostics | DONE |
| `Notebooks/7_bdt_cut_optimization.ipynb` | driver notebook for Part A | DONE |
| `scripts/tests/test_bdt_cut_optimization.py` | tests of the module | DONE |
| `scripts/tools/utilities.py` | shared library: cut strings (`lgb_tight`, `lgb_loose`), fit binning, `excess_variance`, `apply_mva_bcs` | DONE (current version) |

`scripts/tests/test_bdt_cut_optimization.py` checks:

- the fast selection and FOM against a direct pandas implementation (both BCS orders, halves, NaN ranks,
  thresholds, estimators);
- the estimator excess by exact Poisson summation, and the weighted estimator with toys;
- the CR measurements (R, n, δ, halves, auto binning, overflow);
- the Fisher target (single-bin formula, no-CR limit, luminosity scaling);
- the off-resonance beam-energy correction, efficiencies, ROC, Optuna, Pareto and the MC corrections.
