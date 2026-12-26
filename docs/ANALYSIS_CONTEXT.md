# Analysis Context: Inclusive R(D±) Measurement

Last updated: 2026-12-05 (reorganization: the old BBbar reweighting, old priors and the old BDT sideband replaced
by links to `BBBAR_MODEL.md`, `BBBAR_FIT.md` and the current regions; luminosities added)

**How to read this file.** It is the physics context of the analysis: the analysis flow, the MC event
categories, the fit model and variables, the order of corrections, the control regions, a map of the repository
and the working conventions. It is meant as a map for anyone (including future me) picking the repository back
up after a break. Details live elsewhere and are linked, not repeated: the SR cut → `PART_A_SR_CUT.md`; the
BBbar background model → `BBBAR_MODEL.md`; its fit → `BBBAR_FIT.md`; the plan of Part B → `PART_B_PLAN.md`;
region and step names, status labels → `README.md`.

## Summary

- **Measurement.** Inclusive-tagging R(D±) at Belle II: signal B⁰ → D⁻τν with D⁺ → K⁻π⁺π⁺; the other B is not
  reconstructed (rest of event only).
- **Data.** Proc16 + Prompt16 data, MC16rd, `light-2505-deimos`: run1 ≈ 365/fb, run2 (partial) ≈ 125/fb,
  total ≈ 490/fb; the generic MC is 4 × the data luminosity (STATED; `PART_B_PLAN.md`, section 2). The next
  major production is expected to use `light-2607-kasei`. **Before that reprocessing, read
  `docs/NEXT_REPROCESSING.md`**: it lists the variables that must be added to the ntuples.
- **Selection.** A four-class BDT; the signal region (SR) is `lgb_tight` → best-candidate selection (BCS) →
  D_M signal window.
- **Fit.** 2D binned likelihood fit of M²_miss × p_D_l with `pyhf` / `cabinetry`.
- **Main analysis-specific correction.** The BBbar background (comb + hadB) model, tuned in control regions.

## 1. Analysis Flow

*Context.* From the reconstruction to the yield fit, in the order the work is done.

1. **Event reconstruction** (`Recon_scripts/`)
   - `B_sig`: 4 final-state particles, no slow pion — `D± -> K∓ π± π±`
     recombined with a lepton (`e` or `μ`), `B_sig -> D ell`.
   - `B_tag`: ROE (rest-of-event) masks only; no full hadronic/semileptonic
     tag-side reconstruction.
2. **Preselection** (applied during reconstruction)
   - Track-quality and PID-NN requirements on final-state particles
     (`pionIDNN`, `kaonIDNN`, `electronIDNN`, `muonIDNN`).
   - Vertex-quality cuts on the D and B vertices (`vtxReChi2`).
   - Loose selections on D, B, and ROE kinematics (`roeMbc`, `roeDeltae`,
     `TagVReChi2IP`, etc.), left loose enough to retain BDT training
     statistics.
3. **Final candidate / event selection**
   - Multiclass LightGBM BDT (4 classes: signal, fakeD, continuum,
     combinatorial) trained on continuum-suppression + D/B kinematic
     variables (`scripts/2_LightGBM_Tuner.py`, `scripts/4_LightGBM_Multiclass_Training.py`).
   - Final event selection cuts on the BDT output probabilities
     (`sig_prob`, `fakeD_prob`, `continuum_prob`, `combinatorial_prob`): the SR cut `lgb_tight`, then the
     BCS, then the D_M signal window (DONE; `PART_A_SR_CUT.md`, sections 2-3).
4. **MC validation in data control regions**
   - Apply Belle II–recommended corrections first (see §4).
   - Where data/MC discrepancies remain large, derive analysis-specific
     corrections (the BBbar background model is the main one so far; `BBBAR_MODEL.md`).
5. **Systematics evaluation**
   - MC statistics, continuum background normalization, D**ℓν and gap-mode
     modeling, D*τν and D**τν feed-down, BBbar background modeling.
6. **Yield extraction**
   - 2D binned likelihood fit with `pyhf`, using `cabinetry` for workspace
     handling (see §3).

## 2. Event Category Definitions

*Context.* Every MC candidate is put into one truth category; the templates of the fit and the BBbar model are
built on these categories.

Categories are built by `utilities.classify_mc_dict()` and labeled via
`DecayMode_new`. Definitions:

- **Signal** — `B_sig` is a correctly reconstructed `B -> D τν` decay, and
  `B_tag` is a real (but generic) B decay.
- **Normalization** — same as signal but `B -> D ℓν` (ℓ = e, μ).
- **Signal-like physics backgrounds** — `B_sig` is reconstructed from a
  *true* D and a *true* lepton, but the parent decay has additional
  daughters that were not reconstructed on the signal side. The missing
  daughter(s) end up in the ROE, so `B_tag` is not a genuine independent B
  decay but "real B decay + leftover from B_sig". Example: `B -> D* τν`,
  `D* -> D π`, where the `π` is missed and folds into the ROE. This bucket
  covers:
    - `B -> D*(**) τν`, `B -> D*(**) ℓν`
    - Semileptonic "gap" modes (`D ℓν` gap-pi / gap-eta in code, merged into
      `D ℓν_gap`)
  These are the `hadronicB_secondaryL`-adjacent "signals" category in code
  (`B2D_tau`, `B2D_ell`, `B2Dst_tau`, `B2Dst_ell`, `B2Dstst_*`, etc.)
- **Other backgrounds:** fake-object categories take priority in
  `classify_mc_dict()`. A continuum event with a fake D, fake lepton, or
  fake/clone D track is assigned to `bkg_fakeD`, `bkg_fakeL`, or
  `bkg_fakeTracks` without a `B0_isContinuumEvent==0` requirement. The
  continuum flag is applied only when separating the categories with a true D
  and a true lepton.
    - `bkg_fakeD` — the reconstructed `Kππ` combination does not come from
      a real D± (`0 < D_mcErrors < 512`).
    - `bkg_fakeL` / `bkg_fakeTracks` — the lepton is not a true lepton, or
      one of the D daughters' tracks is a fake/clone track
      (`D_mcErrors == 512`).
    - `bkg_continuum` — true D, true ℓ, but the event is `e+e- -> qq̄`
      (`B0_isContinuumEvent==1`), not `Υ(4S) -> BB̄`.
    - `bkg_combinatorial` — true D, true ℓ, but they come from *different*
      B mesons in the same `BB̄` event.
    - `bkg_hadronicB_secondaryL` — true D, true ℓ, single B decay, but it is
      actually a hadronic B decay such as `B -> D D(s) X` where one of the
      charm mesons decays semileptonically (`D -> K ℓν`) and that
      *secondary* lepton is the one used in the B_sig reconstruction.
    - `bkg_other_TDTl`, `bkg_other_signal` — catch-alls for true-D candidates in no other category;
      `bkg_other_TDTl` must be empty in the BBbar tuning (`BBBAR_FIT.md`, section 2.3).

`bkg_combinatorial` and `bkg_hadronicB_secondaryL` (short: comb and hadB) form the **BBbar background**. It is
described by the BBbar background model: each B decay that made the D or the lepton is put into a *model class*
and weighted by the fixed PDG correction c of its decay-file line times a few class parameters
(`BBBAR_MODEL.md`: scope and components in sections 1-2, model classes in section 4, weights in section 5,
parameters in section 6). The previous reweighting (`utilities.reweight_BBbar_background`: classes by `dmID`,
n-body classes, mode replacement) is deprecated (`BBBAR_MODEL.md`, sections 1.2 and 8).

## 3. Fit Model

*Context.* The SR fit that extracts the yields, and the upstream BBbar tuning fit that feeds it.

- **Variables:** `B0_recMissM2` (missing mass squared, `M²_miss`) and
  `p_D_l` (`|p*_D| + |p*_ℓ|`, scalar sum of D and lepton CM-frame momenta).
- **Templates:** 2D histograms built per MC category (see §2).
- **Yield extraction:** binned likelihood fit with `pyhf`
  (`fitting.create_workspace`, `create_templates_new`), fit executed via
  `cabinetry`/`iminuit` (`fitting.pyhf_utils`, `toy_utils`). The current SR fit notebook is a preliminary
  reference, not a template (`PART_B_PLAN.md`, section 12, item 8).
- **BBbar background tuning** (a separate, upstream step feeding the main fit): `scripts/5_BBbkg_tuning.py`
  fits the 13 model parameters and 10 normalizations of the other components jointly in CC-comb and WC-comb
  (e and μ, D_M window and sidebands) with a Poisson likelihood, Barlow-Beeston-lite and priors; the result
  reaches the SR fit as weights plus eigen-NPs (`BBBAR_FIT.md`: setup in "Big picture", likelihood in section
  3, propagation into the SR in section 9).

## 4. Correction Order

*Context.* Which corrections are applied to the MC, and in which order.

1. Start from Belle II collaboration-recommended corrections
   (`b2help-recommendation`): track momentum scale & energy loss, PID
   efficiency/fake-rate tables (made by `scripts/1_create_PIDweights.py`, applied by
   `utilities.apply_pid_corrections`; the lepton efficiency comes from the two-photon sample at low and from
   Bhabha (e) or radiative μμ (μ) at higher lab momentum and in the outer cos θ bins, `DECISIONS_LOG.md`, pid-switch).
2. Global corrections that act on every component: a K_L correction if the Part C check needs one
   (`PART_C_KL.md`); form-factor (HAMMER) and lineshape (MCAmbulance) weights at step B10
   (`BBBAR_MODEL.md`, section 6.14).
3. Analysis-specific corrections where data/MC discrepancies persist:
   - The BBbar background model (comb + hadB), tuned in CC-comb and WC-comb (`BBBAR_MODEL.md`,
     `BBBAR_FIT.md`; status: `PART_B_PLAN.md`).
   - FakeD and continuum normalizations. In the BBbar tuning, fakeD from BB̄ is a free normalization per
     region and channel, fixed by the D_M sideband terms, and every qq̄ event has a normsys whose width and
     shape term come from off-resonance data per region and channel (`BBBAR_FIT.md`, sections 2.5-2.6). At the
     SR cut, Part A measures data/MC = 1.000 ± 0.004 in the D_M sidebands and 1.07 ± 0.03 off resonance
     (`PART_A_SR_CUT.md`, section 5). The old candidate priors (fakeD ±3.5 % from the D-mass sideband,
     continuum ±15 % from `4S_offres`) predate the current cuts and are not used.

## 5. Validation Plan / Control Regions

*Context.* Regions where one component dominates, so that data can check the MC.

| Region | Purpose |
|---|---|
| `q² < 3` (inverse D* veto excluded) | `B -> D ℓν` dominant — checks core fit variables |
| D* veto region (`0.135 < ΔM_D* < 0.145`) | `B -> D* ℓν` dominant; fit of R(D*), not part of the SR (b10-dstveto, 2026-12-26) |
| Υ(4S) off-resonance sample | Continuum background modeling (Part A; continuum priors of the BBbar tuning) |
| D-mass (`m(Kππ)`) sidebands | FakeD modeling / normalization (Part A; fakeD normalizations of the BBbar tuning) |
| BBbar background control regions: CC-comb, WC-comb, WC-tight | BBbar background modeling. CC-comb (correct charge, the B7 cut → BCS; until 2026-12-22 `lgb_comb`) and WC-comb (wrong charge, same cut) tune the model; WC-tight (wrong charge, `lgb_tight`) only checks it, data blind until step B9. Definitions: `BBBAR_MODEL.md`, section 2.2; cuts: section 2.3 |

Known open issues surfaced during validation (see slides for details):
Ecms/experiment-level data-MC discrepancies in several run1/run2
experiments (hypothesized to trace to background-overlay run mismatches),
a fixed (non-run-dependent) BBbar cross section in MC16rd despite Ecms
drift, and slow-π0 efficiency corrections for the D* veto region still
pending an updated MC16rd table (expected summer 2026).

## 6. Repository Map

*Context.* Where things are. The files of Part B by step: `PART_B_PLAN.md`, section 17.

| Path | Role |
|---|---|
| `Recon_scripts/1_Reconstruction_test.py`, `2_Reconstruction.py` | basf2 steering scripts, signal-side + ROE/tag-side reconstruction, e and μ channels, includes wrong-charge reconstruction for `4S` energy |
| `Recon_scripts/3_Reconstruction_gapMC.py`, `gap_samples.json` | the same reconstruction for the gap mode signal MC, with the truth of both B mesons, and the sample list (`GAP_MC.md`) |
| `Recon_scripts/submit_local_jobs.sh` | Local batch submission helper for the steering scripts |
| `scripts/2_LightGBM_Tuner.py` | Optuna/LightGBMTunerCV tuning for the binary off-resonance data/MC check; currently does not tune the final four-class classifier |
| `scripts/3_LightGBM_Binary_Training.py` | Binary data/MC BDT (off-resonance validation) |
| `scripts/1_create_PIDweights.py` | PID correction tables from the Belle II systematics framework |
| `scripts/4_LightGBM_Multiclass_Training.py` | Final 4-class signal-selection BDT training |
| `scripts/5_BBbkg_tuning.py`, `5a_continuum_priors.py`, `5b_BBbkg_c_propagation.py` | BBbar tuning, its continuum priors, the σ_c propagation into the SR (`BBBAR_FIT.md`, section 13) |
| `scripts/tools/utilities.py` | Shared library: variable lists, MC classification (`classify_mc_dict`), corrections, MVA/BCS, the deprecated old BBbar reweighting, decorrelation study |
| `scripts/tools/bbbar_model.py`, `bbbar_fit.py`, `bbbar_io.py`, `bbbar_toys.py`, `decay_table.py`, `pdg_match.py` | BBbar background model, fit, loaders, σ_c toys, decay table and PDG comparison (`BBBAR_MODEL.md`, section 8; `BBBAR_FIT.md`, section 14; `DECAY_TABLE_AND_PDG.md`) |
| `scripts/tools/fitting.py` | Template/workspace construction for `pyhf`, D-mass fit, `pyhf_utils`, `toy_utils` |
| `scripts/tools/plotting.py` | Plotting helpers (`mpl` class, PID heatmap, fit projections) |
| `scripts/tools/bdt_cut_optimization.py` | BDT working-point optimization (`PART_A_SR_CUT.md`) |
| `Notebooks/` | MC-truth checks, PID studies, BDT sample preparation, fit examples, and data/MC control-region plots |
| `Fit_toys/` | Toy-fit workflow and example `pyhf` workspaces |
| `BBbkg_weights/` | BBbar tuning outputs (tuning JSON, c-NP JSON, continuum priors); the old `best_bbbar_weights_*.json` were deleted 2026-12-08 (OUT-CLEAN; in the git history) |
| `Samples/dec/`, `csv_output/` | Committed decay-file, PDG and model inputs; aggregated tables |
| `Old_scripts/` | Superseded scripts, e.g. the old BBbar tuning `5_BBbkg_weights_optuna_minuit.py` |

## 7. Decisions Pending

- For internal review / referees: is a 10% unblinding ready?
- Is a full unblinding of the signal region possible on the current
  timeline?

## 8. Open Questions

- Does the BBbar background model, tuned in CC-comb and WC-comb, predict the SR well enough for a `pyhf` fit
  to data? It is tested by cross-predictions and the WC-tight check (`PART_B_PLAN.md`, section 13); the first
  tuning on data (2026-12-04) was not usable and is to be rerun (`BBBAR_FIT.md`, section 11).
- Are the remaining systematics (MC statistics, D**ℓν/gap-mode modeling,
  D*τν/D**τν feed-down, fakeD/continuum normalization) small enough for
  the final fit, or do they need further reduction first?

## 9. Editing and Analysis Conventions

- **Run/channel parameterization:** offline work is generally evaluated for
  `run1`/`run2` and `e`/`mu`. New reusable stages should expose these choices
  rather than silently hard-coding one combination; see the `--runs` and `--channels` options of
  `scripts/5_BBbkg_tuning.py` for an example.
- **Category names are interfaces:** strings such as `bkg_fakeD` and `bkg_combinatorial` (`DecayMode_new`) and
  the model classes of `bbbar_model.py` (`CLASSES`, `GROUPS`) are dictionary keys shared by classification,
  weighting and workspace code. Rename them only as a coordinated migration. Missing weight-map entries can
  otherwise fall back to a weight of 1.
- **The support mask is fixed:** the fit mask comes from raw (unweighted) MC counts, not from trial weights;
  recomputing it from the weights would make the likelihood support depend on the parameters being fitted
  (`BBBAR_FIT.md`, section 2.2).
- **Likelihood convention:** the iminuit cost is a Poisson deviance with
  `errordef = 1.0`. Preserve this convention when interpreting or extending
  HESSE/MINOS intervals.
- **Physics constants are not cleanup targets:** PDG-code products, the decay-table and PDG inputs in
  `Samples/dec/`, and the old `measured_pdg_norad` and `hadronicB_replacement_map` encode decay-mode and
  branching-fraction decisions. Do not simplify or deduplicate them without
  validating the physics inputs.
- **External paths are not portable:** grid locations and PID/systematics CSV
  paths may be absolute and user specific. Parameterize them when generalizing
  a workflow; do not copy external calibration inputs into the repository.
- **basf2 and offline Python are different environments:** steering scripts
  under `Recon_scripts/` require basf2. Do not treat failure to import basf2 in
  a plain Python environment as a steering-code defect.
- **Protect analysis provenance:** do not commit `Samples/` (except the committed
  inputs in `Samples/dec/` and `Samples/mc_truth/`), Optuna databases,
  large ROOT files, or other regenerable outputs. Changes to selections, fit
  bins, fixed/floating parameters, or systematic assumptions must be called
  out explicitly because status material can quote results from the prior
  configuration.
