# Part B design review: BBbar background control regions and BBbar background model

*Naming (2026-12-01): Part B steps renumbered (old B0–B9 = new B1–B10; step B1 is the former B0, the decay-table step); the Part B design pieces are now "design topics"; the old plan was split into PLAN_A/B/C. Regions renamed 2026-12-01: SR, CC-comb (former comb CR), WC-tight (former WC with the SR cut), WC-comb (former WC); RS is now CC.*

**Main goal.** Fix how Part B works before it is coded: what the comb control region (CC-comb) must do, how its
BDT cut is judged, what the reweighting model of the BBbar background looks like, and in which order
the work is done and validated.

Brief plan: `docs/PLAN_B_BBBAR_MODEL.md`. This file holds the details of the old plan's sections B.1–B.10,
its "Notes: variables that may be needed later", the Part B reasoning (and the Part C reasoning where it
concerns the comb model), Appendix A (the design pieces, now **design topics 1–7**) and Appendix B (key
cuts and samples). Source: the former `docs/BDT_OPTIMIZATION_AND_BBBAR_PLAN.md`, last updated 2026-11-27
("B0 piece 4 decided", i.e. step B1 piece 4 in the new naming), with the user update of 2026-11-30 on the
fakeD scale factors. The decay-table work of step B1 (old B.11–B.13) is in the `docs/B1_*.md` files.

**How to read this file.** Read the Summary and the big-picture tables first. The table of design topics
and items says what was decided and links to the detailed section. The details come last, in the order
of the old plan; a short map from the old section numbers is at the end of the details.

**Status labels**

| Label | Meaning |
|---|---|
| **DONE** | implemented and run |
| **AGREED** | discussed and agreed, not implemented yet |
| **STATED** | an input or fact provided by the analyst |
| **PROPOSED** | suggested, not yet discussed point by point |
| **OPEN** | still to be settled |

"Discussed (revisit if needed)" marks design topic 2: talked through and mostly clear, but not formally
closed.

**How the discussion runs.** A complicated topic is split into physically meaningful pieces (here: design
topics), discussed one at a time. A topic becomes AGREED only after explicit agreement, and the next one
starts only then.

**Terms**

| Term | Meaning |
|---|---|
| comb | `bkg_combinatorial`: true D and true ℓ from *different* B mesons of the same BB̄ event |
| hadB | `bkg_hadronicB_secondaryL`: true D and true ℓ from *one* hadronic B decay, the ℓ from a secondary (cascade) decay |
| SR | signal region, `lgb_tight` (Part A, `docs/PLAN_A_SR_BDT_CUT.md`) |
| CR | control region (generic) |
| CC / WC | correct-charge reconstruction (the regular one: D and ℓ of opposite charge, as for signal; formerly "RS", right sign) / wrong-charge (same-sign) reconstruction |
| SR, CC-comb, WC-comb, WC-tight | the four regions (`docs/PLAN_B_BBBAR_MODEL.md`, section 2): SR = CC with `lgb_tight`; CC-comb = CC with `lgb_comb` (later the tuned cut of step B7), the tuning region (former "comb CR"); WC-comb = WC with the CC-comb cut (former "WC"); WC-tight = WC with `lgb_tight` (former "WC with the SR cut"), data blind until step B9 |
| BCS | best-candidate selection (one candidate per event) |
| contamination | everything in CC-comb that is not comb + hadB (see [Definitions](#2-definitions)) |
| exclusive / PYTHIA | a B decay generated from an explicit decay-file line / by PYTHIA (inclusive "rest") |
| BF_MC, c | branching fraction in the MC decay file; c = BF_PDG / BF_MC, the correction of one exclusive line, with uncertainty σ_c (c_k ± σ_k for mode k) |
| N₁, N₂ | scale factors of the unmeasured hadronic B decays with one charm quark (b → c + light quarks) and with a cc̄ pair (b → cc̄s(d)) |
| gap | semileptonic "gap" modes (D(\*)ππℓν, D(\*)ηℓν, ...) that fill the difference between the inclusive and the sum of exclusive B → X_c ℓν rates |
| Fisher matrix, Asimov | expected curvature of the likelihood; computed on the MC expectation used as pseudo-data (Asimov), it gives the expected parameter covariance C |
| HESSE | Minuit's covariance from the second derivatives at the fit minimum |
| normsys | a pyhf normalization modifier: yield × (1 + width)^θ with a unit-Gaussian nuisance θ |
| ROE, nROE | rest of event; number of ROE tracks (`B0_nROE_Tracks_my_mask`) |
| p\*_D, p\*_ℓ | D and lepton momenta in the CMS frame (`D_CMS_p`, `ell_CMS_p`) |
| u, D(X, Y) | transfer coefficient (non-closure per unit composition distance) and the composition distance between samples X and Y ([Target](#3-target-of-the-cc-comb-cut-optimization)) |
| Use A / Use B | the two uses of one Fisher tool: model design with the cut fixed (step B4) / CC-comb cut optimization with the model fixed (step B7) |

## Summary

- **Goal and use (AGREED).** Replace `lgb_comb` with an optimized BDT cut that selects comb + hadB and
  suppresses everything else; the comb + hadB in CC-comb must come from physics sources similar to the SR.
  CC-comb becomes a simultaneous fit channel if pure enough, otherwise a data/MC correction with a normsys
  prior (PROPOSED: one normsys per eigenvector, so both uses are equivalent).
- **Target of the CC-comb cut (AGREED in principle; details PROPOSED):** the expected uncertainty of the
  predicted SR comb + hadB yield, σ_B/B = √(gᵀ C g) / B_SR, plus a transfer term u × D(CC-comb, SR). **Only MC
  enters the target**; the CC-comb data are not looked at while choosing the cut.
- Contamination priors (AGREED): fakeD and continuum measured in their own CRs, fixed widths for the
  others. **The old fakeD scale factors (0.87 run1, 1.0 run2) are obsolete (user, 2026-11-30)**; fakeD is to
  be re-measured with the tuned SR cut of Part A.
- **Diagnosis of the existing tuning (AGREED):** the five class weights behave like an unregularized
  unfolding (2.10, two at the lower limit 0.001, correlations −0.77 / −0.78); they are not physics and do
  not transfer.
- The WC sample (AGREED in principle) adds independent equations: test by cross-prediction, size u,
  constrain in a joint CC-comb + WC-comb fit; WC-tight is the blind final check.
- **The reweighting model (AGREED, design topic 1):** a rule from MC truth to a weight, with parameters
  attached to steps of the decay chain; factors multiply; global effects (K_L) are corrected globally (Part C).
- The first-model parameter proposal (design topics 2–4) was later **fixed by step B1**: the per-line
  corrections c, N₁, N₂ and r_s, ε, θ, w_D₁, r_SL, r_broad+gap, the gap nuisances and the slope a.
  See `docs/B1_PIECE3_REVIEW.md`, `docs/B1_PIECE4_REVIEW.md` and `docs/B1_MODEL_CODE_REVIEW.md` (the
  weights were coded in M2, DONE 2026-11-30).
- Workflow (AGREED, design topic 6): pre-tuning at the baseline CC-comb (B6) → CC-comb cut optimization, MC only (B7)
  → final tuning (B8). Validation (AGREED, design topic 7): cross-predictions, ladder V1–V5, the simplest
  physical model that passes. Generator diagnosis (AGREED, design topic 4): hypotheses H1–H3 tested by
  fingerprints before any fit (step B3).
- **Still OPEN:** which BDT-sideband definition is current; whether single and double charm share one slope
  a (step B4 decides); regularization vs smooth functions (design topic 2, revisit if needed); which
  parameters the data can determine (step B4 Fisher run).

## Big-picture tables

**Definitions of CC-comb** (details in [Definitions](#2-definitions))

| Item | Choice | Status |
|---|---|---|
| Target sample | `bkg_combinatorial` + `bkg_hadronicB_secondaryL` | AGREED |
| Contamination | Dτν, D\*τν, D\*\*τν, Dℓν, D\*ℓν, D\*\*ℓν + gap, fakeD, continuum, fakeL, fakeTracks | AGREED |
| SR reference | `lgb_tight` = `sig_prob>0.52 and fakeD_prob<0.13 and continuum_prob<0.11` | AGREED |
| Chain | MVA cut → BCS → D_M signal window, as in the SR | AGREED |
| Disjointness | CC-comb = CC-comb cut and not SR cut (candidate level); event-level overlap measured | AGREED |

**Contamination priors in the CC-comb fit** (details in [Target](#3-target-of-the-cc-comb-cut-optimization))

| Component | Prior width |
|---|---|
| fakeD | measured in the D_M sidebands at the CC-comb cut |
| continuum (+ qq̄ fake D) | measured off-resonance at the CC-comb cut |
| Dℓν, D\*ℓν | 5 % |
| D\*\*ℓν + gap | 50 % |
| Dτν, D\*τν | 15 % |
| D\*\*τν | 30 % |
| fakeL, fakeTracks | 20 % |
| BBbar_semileptonic | see the full table in [Target](#3-target-of-the-cc-comb-cut-optimization) (since B1 piece 4: r_SL, r_broad+gap) |

**The existing tuning result (baseline; e channel)** (details in [Inputs and baseline](#4-inputs-and-baseline))

| Parameter | Fitted weight |
|---|---|
| measured hadronic | 2.10 ± 0.06 |
| unmeasured 2-body | 0.001 (at the lower limit) |
| unmeasured 3-body | 0.69 ± 0.11 |
| unmeasured 4-body | 0.001 (at the lower limit) |
| unmeasured 5+-body | 0.21 ± 0.04 |

The full model parameter table is in [The reweighting model](#6-the-reweighting-model).

## Design topics and other items

**Design topics 1–7** (the former "discussion pieces" of the old plan's Appendix A; "User questions" are
the analyst's original question numbers)

| # | Design topic | User questions | Status | Decision | Details |
|---|---|---|---|---|---|
| 1 | What a model and its parameters are | Q4 | AGREED | including overlapping factors; K_L moved to Part C | [Reweighting model](#6-the-reweighting-model) |
| 2 | Why the current parameters misbehave; regularization | Q3.2 | discussed (mostly clear; revisit if needed) | regularization vs smooth functions still OPEN | [Inputs and baseline](#4-inputs-and-baseline), [Reweighting model](#6-the-reweighting-model) |
| 3 | Priors: role in the fit, where the numbers come from; improving the measured list | Q3.1, Q2 | AGREED; carried out in step B1 | decay-table parser + automatic PDG matching (PDG Python API) to classify modes and get BF_MC and c_k ± σ_k; r_meas and r_SL priors as yield-weighted combinations | [Topic 3 decision](#topic-3-decision-in-full), `docs/B1_*.md` |
| 4 | Where the generator might be wrong, how to test it, how CC and WC help | Q3.3, Q5 | AGREED | hypotheses H1–H3, fingerprints before fits (step B3) | [Diagnosing the generator](#9-diagnosing-the-generator) |
| 5 | The Fisher matrix, for the tuning design and the cut optimization | Q6 | AGREED | one Fisher tool; Use A = model design (cut fixed, step B4), Use B = CC-comb cut optimization (model fixed, step B7); first validated against the existing HESSE errors | [Target](#3-target-of-the-cc-comb-cut-optimization) |
| 6 | Order of work: pre-tuning → cut optimization → final tuning | Q1 | AGREED | pre-tune at the baseline CC-comb (B6), optimize the cut on MC (B7), final tuning in the new CC-comb (B8); if the model fails there, one more iteration from B6 | [Workflow](#7-workflow) |
| 7 | Validation: cross-predictions, WC-tight (WC with the SR cut), tag side | Q7 | AGREED | ladder V1–V5 with pass criteria fixed beforehand; u = Δ / D; tag-side variables only if the check in the normalization-rich regions matches the H1 fingerprint | [Validation](#8-validation) |

**Other items**

| # | Item | Status | Decision | Details |
|---|---|---|---|---|
| I1 | Which BDT-sideband definition is current: `lgb_comb` + `common_cut`, or `combinatorial_prob>0.6, sig_prob<0.1, fakeD_prob<0.1, continuum_prob<0.4` (`docs/ANALYSIS_CONTEXT.md`, August slides) | DECIDED (2026-12-01) | the user: the tuning region is `lgb_comb` (later the tuned BDT cut of B7) → BCS; `common_cut` is dropped; the context doc may need updating | [Inputs and baseline](#4-inputs-and-baseline) |
| I2 | Old fakeD scale factors 0.87 (run1) / 1.0 (run2) in `5_BBbkg_weights_optuna_minuit.py` | AGREED (user, 2026-11-30) | obsolete; re-measure fakeD with the tuned SR cut (D_M sidebands), run1 and run2 alike; removal in M6 | [Target](#3-target-of-the-cc-comb-cut-optimization) |
| I3 | Single and double charm share one slope a? | OPEN | one a to start (M2-f); the step B4 Fisher run decides | [Reweighting model](#6-the-reweighting-model) |
| I4 | Which parameters the data can determine | OPEN | Fisher run of step B4 (method AGREED, design topic 5) | [Reweighting model](#6-the-reweighting-model) |
| I5 | BBbar_semileptonic prior | AGREED (settled in design topic 3) | yield-weighted combination, not chosen by hand; since B1 piece 4 replaced by r_SL and r_broad+gap | [Target](#3-target-of-the-cc-comb-cut-optimization) |
| I6 | Cut directions, optional lower bound on `sig_prob` (CC-comb band next to the SR) | PROPOSED | user, 2026-12-01: the band is chosen later from the coarse `sig_bin` column of the sample tables (< 0.1, 0.1–0.3, ≥ 0.3), one band only (few slices: statistics) | [Definitions](#2-definitions) |
| I7 | Priors as nuisances θ_k; Optuna at θ = 0 then Minuit; Barlow–Beeston-lite for MC statistics | PROPOSED | – | [Target](#3-target-of-the-cc-comb-cut-optimization) |
| I8 | Optimization on run2 MC scaled to 490/fb; HESSE check with the trees' exact chain | PROPOSED | – | [Inputs and baseline](#4-inputs-and-baseline) |
| I9 | WC-comb gets the same cut as CC-comb and its own BCS | PROPOSED | – | [WC sample](#5-the-wrong-charge-wc-same-sign-sample) |
| I10 | Fit models and tuning variables | AGREED | keep `kinematic-2d`, `kinematic-2d-plus-roe`, `missm2-roe-2d` as options; p\*_D and p\*_ℓ separately are candidates | [Target](#3-target-of-the-cc-comb-cut-optimization) |
| I11 | Origin of the nROE mismatch, before the ROE term steers the model | AGREED (part of validation) | check off-resonance and a Dℓν-rich region | [Validation](#8-validation) |
| I12 | File layout: notebook 8, tuning script, validation section or notebook 9; shared model in `utilities.py` | AGREED in principle | – | [Workflow](#7-workflow) |
| I13 | Variables that may be needed later | see table | some already read; others with the next reprocessing | [Variables](#11-variables-that-may-be-needed-later) |

---

## Details

### 1. Goal and use

(Old plan B.1.)

- **AGREED.** Replace `lgb_comb` with an optimized BDT cut that selects `bkg_combinatorial` +
  `bkg_hadronicB_secondaryL` and suppresses the other backgrounds, the signal and the normalization
  modes.
- **AGREED.** The comb + hadB events selected in CC-comb must come from similar physics sources as in
  the SR: similar decay-type composition and a similar 2D distribution of the fit variables.
- **STATED.** Comb + hadB have large MC mismodeling, mainly from poorly simulated hadronic B decays, so
  a normsys prior alone is not enough.
  - If CC-comb is pure enough, it becomes a simultaneous fit channel.
  - Otherwise, the data/MC correction measured in it is applied, and its uncertainty becomes the
    normsys prior.
- **PROPOSED.** For the expected uncertainty, the two uses are equivalent as long as the prior keeps
  the correlations between the fitted parameters. In pyhf that means one normsys per eigenvector of
  their covariance, attached to all affected templates.

### 2. Definitions

(Old plan B.2.)

| Item | Choice | Status |
|---|---|---|
| Target sample | `bkg_combinatorial` + `bkg_hadronicB_secondaryL` | AGREED |
| Contamination | Dτν, D\*τν, D\*\*τν, Dℓν, D\*ℓν, D\*\*ℓν + gap, fakeD, continuum, fakeL, fakeTracks | AGREED (fakeL and fakeTracks come from other sources, so they count as contamination) |
| SR reference | `lgb_tight` = `sig_prob>0.52 and fakeD_prob<0.13 and continuum_prob<0.11` | AGREED |
| Cut directions | `sig_prob <`, `fakeD_prob <`, `continuum_prob <`, `combinatorial_prob >`; optional lower bound on `sig_prob` (a CC-comb band next to the SR; one band, chosen from the `sig_bin` column, user 2026-12-01) | PROPOSED |
| Chain | MVA cut → BCS → D_M signal window, as in the SR | AGREED |
| Disjointness | at candidate level: CC-comb = CC-comb cut and not SR cut. Event-level overlap is accepted but measured (MC and data), with an optional veto to show its cost | AGREED |
| Binning | auto binning per region | AGREED |

Physical picture: the SR has no `combinatorial_prob` cut, so CC-comb is effectively a sideband in
`sig_prob`. Closer to 0.52 is more SR-like but more contaminated.

### 3. Target of the CC-comb cut optimization

(Old plan B.3; design topic 5 for the Fisher tool.)

**AGREED in principle:** a Fisher-based uncertainty plus a transfer term (option 3). **PROPOSED** for
the details:

- **The target** is the expected uncertainty with which the tuned model predicts the SR comb + hadB
  yield:

  σ_B/B = √(gᵀ C g) / B_SR

  - C is the covariance of the model parameters, from the Fisher matrix of the CC-comb fit on MC
    expectations (Asimov). It includes the contamination priors and the MC statistics.
  - g is the derivative of the SR comb + hadB yield with respect to each model parameter.

  This is the number that becomes the prior in the SR fit, and it replaces the combinatorial
  placeholder of Part A.
- **Transfer term.** Composition differences that the fit can resolve cost precision, not bias. What
  it can't resolve enters a transfer term:

  σ_transfer = u × (distance between the CC-comb and SR distributions of the unresolved quantity),

  where u is calibrated from data (role 2 of the WC sample, [section 5](#5-the-wrong-charge-wc-same-sign-sample)).

  - The distance D(X, Y) between two samples is √Σ_c (f_X,c − f_Y,c)², with f_X,c the fraction of
    the sample's comb + hadB yield in truth class c (from MC). The classes c are the composition axes
    the chosen model does not float.
  - Calibration: a cross-prediction between two samples that misses by Δ gives u = Δ / D. Then
    σ_transfer(CC-comb → SR) = u × D(CC-comb, SR). The same D definition is used for both, so its arbitrary
    parts largely cancel.
- **Only MC in the target.** Data enter only through the fakeD and continuum measurements of their
  own CRs, so the CC-comb data are not looked at while choosing the cut.

**Contamination priors (AGREED).** Central values come from MC. *Update 2026-11-30 (user):* the old fakeD
scale factors (0.87 for run1, 1.0 for run2, still hard-coded in `5_BBbkg_weights_optuna_minuit.py`) are
obsolete and not used any more; the fakeD normalization is to be re-measured with the tuned SR cut of Part A
(D_M sidebands), consistently for run1 and run2. (Their removal from the script is part of M6,
`docs/B1_MODEL_CODE_REVIEW.md`.)

| Component | Prior width |
|---|---|
| fakeD | measured in the D_M sidebands at the CC-comb cut |
| continuum (+ qq̄ fake D) | measured off-resonance at the CC-comb cut |
| Dℓν, D\*ℓν | 5 % |
| D\*\*ℓν + gap | 50 % |
| Dτν, D\*τν | 15 % |
| D\*\*τν | 30 % |
| fakeL, fakeTracks | 20 % |
| BBbar_semileptonic (target sample; fixed at 1 in the current tuning) | 10 % (5 % in the first-model proposal); settled in design topic 3 as a yield-weighted combination; since B1 piece 4 (4.6/4.7) the semileptonic rates enter the model as r_SL (1.00 ± 0.05) and r_broad+gap (1.0 ± 0.86 lognormal), see [section 6](#6-the-reweighting-model) |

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

**The Fisher tool (AGREED, design topic 5).** One Fisher tool serves both uses: Use A = model design
(cut fixed; step B4), Use B = CC-comb cut optimization (model fixed; step B7). It is first validated against
the existing HESSE errors ([section 4](#4-inputs-and-baseline)).

### 4. Inputs and baseline

(Old plan B.4; design topic 2 for the diagnosis.)

- **Luminosity (STATED).** run1 ≈ 365/fb, run2 (partial) ≈ 125/fb, total ≈ 490/fb; generic MC is
  4 × data.
  - PROPOSED: the optimization uses run2 MC (≈ 500/fb) scaled to 490/fb, and the target models the
    template statistics of the run1 + run2 MC.
- **Nominal tuning (STATED).** `kinematic-2d-plus-roe`, ROE strength 1, ROE tail ≥ 14,
  `cap_nbody=5`, weights on both sides of comb events (`weight_ell_side=True`), no mode replacement,
  run1 + run2.
- **Current CC-comb (STATED).** The `MC_{e,mu}_comb` / `Data_{e,mu}_comb` trees are `lgb_comb`, then BCS.
  *(Corrected 2026-12-01: all trees were regenerated without BCS, the comb trees included; the CC-comb
  notebooks apply `lgb_comb` → BCS, the tuning script needs the same step (M6); `docs/B2_COMPOSITION_REVIEW.md`, B2.3.)*
  The tuning adds `common_cut = 1.855 < D_M < 1.885 and fakeD_prob < 0.1 and sig_prob < 0.1`.
- **Baseline for comparisons (STATED):** `lgb_comb` + `common_cut`, then BCS. *Superseded (user, 2026-12-01):* the
  baseline and tuning region is `lgb_comb` → BCS without `common_cut`; the D_M window is kept as a column of the
  sample tables (`dm_region`) instead of a cut.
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

**Two physical readings (AGREED, design topic 4; [section 9](#9-diagnosing-the-generator)):**

- PYTHIA's unmeasured decays produce too many, too soft particles.
- Data have more D's from double-charm decays (b → cc̄s) than MC.

**Measured list (STATED).** It was built from the daughter-PDG products of the ancestor B of the D
and of the lepton in comb + hadB. The top ~150 by yield were compared with PDG by hand, so coverage is
incomplete. Improving it was design topic 3 (AGREED): replaced by the automatic PDG matching of step B1
(`docs/B1_PIECE1_REVIEW.md`, `docs/B1_PIECE2_REVIEW.md`).

### 5. The wrong-charge (WC, same-sign) sample

(Old plan B.5.)

**STATED.** Trees `B0_wc_e` and `B0_wc_mu` (run1 and run2), with the same paths and branches as the
correct-charge (CC; formerly right-sign, RS) trees.

**Physics (explained):**

- **Same B:** the charm and the lepton always have opposite charges. So WC has essentially no signal,
  normalization or hadronicB_secondaryL.
- **Different B's:** the most common pairing, a D from b → c of one B plus the primary lepton of the
  other, is same-sign. It reaches the CC sample only through B⁰ mixing (χ_d ≈ 0.19 of neutral pairs).
  CC comb comes instead from:
  - a D plus a cascade lepton of the other B;
  - an upper-vertex D (double-charm decays) plus a primary lepton.
- So the WC ℓ side is mostly semileptonic, and its D side mostly single-charm decays. That is a
  different composition from the CC comb, as observed. (The share tables of 2026-12-01 in
  `docs/PLAN_B_BBBAR_MODEL.md`, section 3, quantify this.)

**Roles (AGREED in principle).** A sample with a different mix of the same physics adds independent
equations:

1. **Test:** fit in one sample and predict the other. The same works between CC-comb and
   its band next to the SR.
2. **Size the transfer term:** the remaining non-closure divided by the composition difference gives u.
3. **Constrain:** once a model passes, fit CC-comb and WC-comb together.

**Plan.**

- AGREED: WC-comb (WC with the comb BDT cut) is used in the tuning.
- AGREED: WC-tight (WC with the SR BDT cut) is a blind verification once the model is frozen (step B9);
  its data stay blind until then, its MC composition is exported like the other regions (2026-12-01). It is the
  only comb-rich data sample in the SR's BDT region with no signal.
- PROPOSED: WC-comb gets the same cut as CC-comb, and its own BCS.

**Earlier experience (STATED).** Hadronic-B weights fitted in one of the BDT-sideband / WC samples did
not transfer to the other. We read this as the model missing a distinction (like single vs double
charm); the same gap would bias the CC-comb → SR transfer.

### 6. The reweighting model

(Old plan B.6; design topics 1–4; parameters fixed later by step B1.)

**Concepts (AGREED, design topic 1).**

- A model is a rule that turns an event's MC truth into a weight, using a few parameters.
  - Tuning finds the parameter values in the tuning regions (CC-comb, WC-comb).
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
  decays that make the D and the lepton. K_L moved to Part C (`docs/PLAN_C_KL_CHECK.md`).
- **Tag-side truth (STATED).** The ntuple stores the daughter lists of the ancestor B of the D and of
  the lepton.
  - For comb these are the two B's of the event.
  - For other components the tag-side truth is not saved, so B-decay parameters can't be applied to
    their tag side. Event-level quantities such as `nMC_K_L` can.

**Model parameters** (first-model proposal of design topics 2–4; rows updated with the step-B1 decisions
of pieces 3 and 4, AGREED; as of the old plan (2026-11-27) the event weights, r_SL / r_broad+gap, the
nuisances and the toys were still to be coded, step B5). Point numbers 3.x refer to
`docs/B1_PIECE3_REVIEW.md`, 4.x to `docs/B1_PIECE4_REVIEW.md`, M2-x to `docs/B1_MODEL_CODE_REVIEW.md`.

| Parameter | Multiplies the weight of… | Treatment |
|---|---|---|
| (r_meas, first proposal) | replaced by B1 piece 4 (4.1, 4.2): every measured c is a nominal event weight; the σ_c go through toys with the 4.2 source model into SR eigen-NPs | not a free parameter |
| r_SL | light-lepton D, D\*, narrow D\*\* ℓν (B1 piece 4, 4.6); τ lines follow their partner × R | prior 1.00 ± 0.05 (B4 Fisher: prior or free) |
| r_broad+gap | broad D\*\* (D₀\*, D₁′) ℓν and the gap modes (4.6) | prior 1.0 ± 0.86 lognormal (4.7) |
| gap composition | rate-conserving nuisances D/D\* (± 50 %), non-resonant D(\*)π (0 ↔ measured remainder), η/ππ (± 50 %); gap-model shape nuisance from a proxy reweighting (4.7) | nuisances |
| ε | PYTHIA single-charm isospin: w_same = 1 − ε, w_other = 1 + ε·R (4.3); R = 5.850 (B⁰), 7.189 (B⁺) from truth with the code's rule (M2-a) | prior 0.2 ± 0.2 |
| θ | direct-D± share of the D(\*)D̄(\*)K\* family, rate-conserving (4.4) | prior −0.35 ± 0.35 |
| w_D₁ | D₁(2420) decay table: D\*π × 1.073, Dππ × 0.891 (4.5), on `D_genMotherPDG` / `D_genGMPDG` | nuisance ±0.046 / ±0.076 |
| (none) | form factors and broad-D\*\* lineshape (4.8): not a BBbar parameter; one global HAMMER + MCAmbulance weight set for every semileptonic decay of the event, set up with the SR step (B10) once the truth of both B is stored; comb FF effect for now inside r_SL, r_broad+gap and the tuning | – |
| N₁ | unmeasured b → c + light quarks: PYTHIA and unmeasured exclusive decays with a single charm quark (B1 piece 3, 3.3); with an isospin parameter for its PYTHIA part (3.5) | free, one for B⁰ and B⁺ (M2-g; compare with the unitarity values 1.134 / 1.170 at the starting values); isospin parameter ε with a prior (B1 piece 4) |
| N₂ | unmeasured b → cc̄s(d): PYTHIA and unmeasured exclusive decays with a cc̄ pair (two open-charm hadrons or charmonium) (3.1, 3.3); D_s class scaled by N₂·r_s | prior N₂ = 0.93 ± 0.13, r_s = 1.00 ± 0.25, correlation −0.6 (3.2, revised after 3.4) |
| a | all PYTHIA decays (charmless included), by exp(a · n)/⟨exp(a · n)⟩ per (\|B\|, PYTHIA cell) at generator level, n = stored daughters without PHOTOS photons (7 slots); rate kept per cell (M2-f, 2026-11-30) | free |
| (none) | charmless decays: measured lines c, unmeasured c = 1 ± 1 per line, PYTHIA weight 1 under the slope a (≤ 0.17 % of the yield; B1 piece 3, 2026-11-20; M2-f) | fixed |
| later, if needed: p\*_D slope | PYTHIA decays | free |

*Later status (from `docs/B1_MODEL_CODE_REVIEW.md`, M2 DONE 2026-11-30):* the parameterized weights are
coded (`bbbar_model.ModelWeights`, `Samples/dec/bbbar_model_norms.json`), including r_SL, r_broad+gap
(lognormal, median 1, σ_ln = ln 1.86 = 0.621) and the gap nuisances; R is computed in code as 5.8504 (B⁰),
7.1885 (B⁺); for w_D₁ the code uses D\*π × 1.07311, Dππ × 0.89075 with σ(w₃) = 0.069 by rate conservation
(the record's 0.076 superseded). Still OPEN there: the gap-shape proxy (M3), the source model of the c
and the toys (M4), the propagation into eigen-NPs (M5), the loader hook and tuning adapter (M6).

The truth information needed is already read: the daughter lists, `D_mcPDG`, `D_genMotherPDG` /
`D_genGMPDG` and `ell_genMotherPDG`.

**OPEN:**

- whether single- and double-charm decays share one slope a (M2-f: one a to start; the step B4 Fisher
  run decides);
- regularization vs smooth functions (design topic 2; discussed, revisit if needed);
- which parameters the data can determine: the Fisher run of step B4 (method agreed in design topic 5).

(Design topics 3 and 4 are AGREED: the priors and the measured list came from the step-B1 PDG matching,
`docs/B1_PIECE2_REVIEW.md` … `docs/B1_PIECE4_REVIEW.md`; the hypotheses are in
[section 9](#9-diagnosing-the-generator).)

#### Topic 3 decision in full

Design topic 3 (priors: role in the fit, where the numbers come from; improving the measured list;
questions Q3.1, Q2) is AGREED: a decay-table parser + automatic PDG matching (PDG Python API) to classify
modes (exclusive measured / exclusive estimated / PYTHIA), get BF_MC and per-mode c_k ± σ_k; r_meas and
r_SL priors as yield-weighted combinations. Scripts to be written together when coding starts (the
decay-table format and the ancestor-daughter truth variables need care). This became step B1
(`docs/B1_PIECE1_REVIEW.md` to `docs/B1_MODEL_CODE_REVIEW.md`); r_meas was later replaced by nominal
per-line c (B1 piece 4, 4.1).

### 7. Workflow

(Old plan B.7; AGREED, design topic 6.)

1. **MC only.**
   - Store truth-based class codes when loading.
   - Composition of CC-comb, the CC-comb band, WC-comb, WC-tight and the SR comb (step B2,
     `docs/B2_COMPOSITION_REVIEW.md`).
   - Fisher check of which parameters each candidate model can determine.
2. **Tuning code.**
   - The CC-comb definition is read from a file, and candidates are selected through the module (cut →
     BCS).
   - Priors, regularized parameters, Barlow–Beeston-lite, a joint CC-comb + WC-comb fit, cross-predictions,
     both fit models.
3. **Data.** Fit models from simple to complex, freeze the model, run the blind WC-tight check, and
   take u from the remaining non-closure.
4. **CC-comb cut optimization** with the chosen model, then the final tuning and the SR prior (which
   replaces the placeholder of Part A).

In short: pre-tuning (model choice at the baseline CC-comb, step B6) → CC-comb cut optimization (step B7) → final
tuning (step B8). Why this order (design topic 6): the cut target needs a model (parameters) and u, and
the model needs data in a CR. So pre-tune at the baseline CC-comb, optimize the cut (MC only), and do the final
tuning in the new CC-comb. The final tuning re-tests the model chosen in B6; if it fails in the new CC-comb, go back
to B6 with the new CC-comb as the starting point (one more iteration). The step table is in
`docs/PLAN_B_BBBAR_MODEL.md`, section 5.

**File layout (AGREED in principle).** The steps share one model definition and one code base, but
run separately:

- notebook 8 (MC only), which writes the CC-comb definition;
- the tuning script (data);
- a validation section, or notebook 9.

The shared model definition lives in `utilities.py` (where the former `bbbar_reweighting.py` code
now is).

### 8. Validation

(Old plan B.8; AGREED, design topic 7.)

- **Cross-predictions:** CC-comb ↔ its band next to the SR, and CC-comb ↔ WC-comb. The final blind check
  is WC-tight (step B9).
- Pick the simplest physical model that passes. The remaining non-closure sets u.
- Validation ladder V1–V5 with pass criteria fixed beforehand; u = Δ / D.
- Tag-side variables only if the check in the normalization-rich regions matches the H1 fingerprint.
- Before the ROE term steers the model, find out where the nROE mismatch comes from:
  - off-resonance shows detector and beam-background effects;
  - a Dℓν-rich region adds one generic B.

### 9. Diagnosing the generator

(Old plan B.10; AGREED, design topic 4; carried out in step B3.)

- Method: hypothesis → fingerprint → comparison. For each hypothesis, reweight the affected MC events
  (selected by truth) by a trial amount and record how each histogram changes in each sample; compare
  these fingerprints with the observed data/MC ratios before fitting anything.
- Hypotheses:
  - H1, PYTHIA multiplicity: too many, too soft particles → trend in p\*_D and nROE, similar in CC
    and WC.
  - H2, double-charm rate (b → cc̄s) → mainly normalization, larger in CC (all upper-vertex D's)
    than in WC.
  - H3, cascade leptons → trend at low p\*_ℓ, mainly in CC. May be covered by H1.
- Observables: p\*_D and p\*_ℓ separately (their sum blurs H1 and H3), nROE, M²miss.
- A parameter is kept only if it improves the fit in both CC-comb and WC-comb, improves the cross-predictions,
  and has a physically sensible value. What remains after the last useful parameter sets u.

### 10. Still to discuss

(Old plan B.9.)

- Design topic 2 only, if needed (topics 1, 3–7 AGREED).
- Reconciling the BDT sideband definitions ([section 4](#4-inputs-and-baseline); OPEN).
- The BBbar_semileptonic prior: settled in design topic 3 (derived as a yield-weighted combination, not
  chosen by hand).

### 11. Variables that may be needed later

(Old plan "Notes: variables that may be needed later".)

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
| daughter list of the ROE's (tag-side) B ancestor | apply B-decay parameters to the tag side of all components | with the next reprocessing: covered by the event-level truth of both B (decision 4.8 of B1 piece 4; `docs/NEXT_REPROCESSING.md`) |
| true four-vectors of both B and their daughters; MCAmbulance and HAMMER inputs; `mcDaughter(0, M)` | gap-mode reweighting (4.7), form-factor and lineshape weights for every semileptonic B decay (4.8) | with the next reprocessing (`docs/NEXT_REPROCESSING.md`) |

New reconstruction variables are requested together, in one reprocessing, because reprocessing is
the expensive part. The list to act on is `docs/NEXT_REPROCESSING.md` (also flagged in
`Recon_scripts/2_Reconstruction.py`).

### 12. Reasoning behind the main choices

(Old plan "Reasoning behind the main choices", Part B, and the Part C bullet that concerns the comb
model. The other Part C reasons are in `docs/C_KL_CHECK_REVIEW.md`.)

- *Target = uncertainty of the SR comb prediction:* CC-comb exists to predict the SR, so it should be
  judged by how well it does that, not by its purity alone.
- *MC-only target:* choosing the cut without looking at CC-comb data keeps the later data fit unbiased.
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
- *K_L outside the comb model (Part C):* K_L affects every component through the ROE; fitting it in the
  CC-comb would make the comb parameters absorb a global effect.

### 13. Key cuts and samples

(Old plan Appendix B.)

| Name | Definition |
|---|---|
| `lgb_tight` (SR) | `sig_prob>0.52 and fakeD_prob<0.13 and continuum_prob<0.11` |
| `lgb_loose` | `sig_prob>0.2 and fakeD_prob<0.15 and continuum_prob<0.5 and combinatorial_prob<0.6` |
| `lgb_comb` | `fakeD_prob<0.15 and continuum_prob<0.5 and combinatorial_prob>0.5` |
| `common_cut` (former tuning cut; dropped 2026-12-01) | `1.855 < D_M < 1.885 and fakeD_prob < 0.1 and sig_prob < 0.1` |
| D_M signal window | `1.855 < D_M < 1.885` |
| D_M sidebands | `D_M < 1.85 or 1.9 < D_M` |

| Sample | Trees |
|---|---|
| correct charge (CC), candidate level | `B0_e`, `B0_mu` |
| wrong charge (WC), candidate level | `B0_wc_e`, `B0_wc_mu` |
| current CC-comb (tuning input) | `MC_{e,mu}_comb`, `Data_{e,mu}_comb` in `Samples/4S_{run}_deimos_BDT_{e,mu}_3.root` (without BCS since the regeneration; `lgb_comb` → BCS applied after loading, user 2026-12-01) |
| input of the SR sample tables | `MC_{e,mu}_loose` in the same files: regenerated without BCS (user, 2026-12-01); the SR chain is `lgb_tight` → BCS (cut, then BCS) |

### 14. Map from the old plan

| Old plan (`docs/BDT_OPTIMIZATION_AND_BBBAR_PLAN.md`) | New place |
|---|---|
| B.1 Goal and use | section 1 |
| B.2 Definitions | section 2 |
| B.3 Target of the CR cut optimization | section 3 |
| B.4 Inputs and baseline | section 4 |
| B.5 The WC sample | section 5 |
| B.6 The reweighting model | section 6 (brief version in `docs/PLAN_B_BBBAR_MODEL.md`, section 4) |
| B.7 Workflow | section 7 (step table in `docs/PLAN_B_BBBAR_MODEL.md`, section 5) |
| B.8 Validation | section 8 |
| B.9 Still to discuss | section 10 |
| B.10 Diagnosing the generator | section 9 |
| B.11, B.12, piece-1 part of B.13 | `docs/B1_PIECE1_REVIEW.md` |
| B.13, pieces 2–5 | `docs/B1_PIECE2_REVIEW.md`, `docs/B1_PIECE3_REVIEW.md`, `docs/B1_PIECE4_REVIEW.md`, `docs/B1_MODEL_CODE_REVIEW.md` |
| Notes: variables that may be needed later | section 11 |
| Reasoning, Part B (+ the K_L bullet of Part C) | section 12 |
| Appendix A (discussion pieces 1–7) | table "Design topics 1–7" above |
| Appendix B (key cuts and samples) | section 13 |
| Old step names B0–B9 | steps B1–B10 (`docs/PLAN_B_BBBAR_MODEL.md`, section 5) |
