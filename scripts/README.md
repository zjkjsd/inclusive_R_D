# `scripts/`

Last updated: 2026-12-06 (6_BBbkg_diagnostics.py added; --grid mode; MERGE-20, --from-csv; 2026-12-07 --truth, --modes, fewer output files, --cands, --cutflow); 2026-12-05 (reduced to how to run each script; meaning and decisions are in `docs/`, index
`docs/details/README.md`)

Offline analysis scripts (after grid reconstruction) and the Python modules they share. Notebooks in
`Notebooks/` and `Fit_toys/` import the same modules. **Who runs it:** "analyst" = reads data or MC ntuples
(Belle II rule: ntuples are never passed to the coding sessions, so the analyst runs these); "here" = needs only
committed inputs (`Samples/dec/`, `Samples/mc_truth/`, `csv_output/`) or toys, so it runs in any checkout.

```text
scripts/
├── 1_create_PIDweights.py              # PID correction tables from the Belle II systematics framework
├── 2_LightGBM_Tuner.py                 # Optuna tuner, off-resonance binary data/MC check
├── 3_LightGBM_Binary_Training.py       # off-resonance binary data/MC BDT
├── 4_LightGBM_Multiclass_Training.py   # four-class signal-selection BDT
├── 5_BBbkg_tuning.py                   # BBbar tuning in the control regions (Minuit)
├── 5a_continuum_priors.py              # continuum priors from off-resonance, once per region cut
├── 5b_BBbkg_c_propagation.py           # sigma_c propagation into SR eigen-NPs
├── 7_BBbkg_sr_templates.py             # SR templates: comb + hadB with the BBbar NPs, the others per weight mode
├── 8_BBbkg_wc_tight_check.py           # V5 check of the frozen tuning on WC-tight (blind by default)
├── 9_BBbkg_cut_scan.py                 # B7: expected SR comb + hadB sigma per CC-comb cut (MC only)
├── 10_BBbkg_toys.py                    # V1 toys of the nominal tuning (parallel jobs + merge; MC only)
├── 10b_BBbkg_toys_b2luigi.py           # the same toy jobs + merge on KEKCC LSF in one command (b2luigi)
├── 11_BBbkg_profile_scans.py           # V2 profile scans of the tuning's parameters (b2luigi jobs; CR data)
├── 12_BBbkg_v3_projections.py          # V3 monitor of a tuning: projections not in the fit (CR data)
├── 13_BBbkg_cross_prediction.py        # V4 cross-predictions CC-comb <-> WC-comb from two single-region tunings (CR data)
├── 14_BBbkg_pair_truth.py              # b6-pairs: comb + hadB by B pair, D vertex, lepton origin; fingerprints (MC only)
├── 15_RD_fit.py                       # fit of R(D*) in the D* veto region and of R(D+) and R(D*) with the SR (Asimov only)
├── 16_KL_sensitivity.py                # Part C, C1: shift of R(D+) and R(D*) when the MC has a wrong number of K_L (MC only)
├── 17_KL_data_fit.py                   # Part C, C2, first try: how many K_L the control-region data want (CR data)
├── 6_BBbkg_diagnostics.py              # B3 diagnostics of the data/MC difference before the tuning
├── tools/                              # shared modules, imported by scripts and notebooks
├── mc_truth/                           # generator truth of MC16rd B decays and model constants
└── tests/                              # standalone tests, no ntuples
```

## Running the scripts

Run every script from the **repository root**:

```bash
python3 scripts/4_LightGBM_Multiclass_Training.py -o multiclass
```

Input and output paths of the numbered scripts (`Samples/...`, `BDTs/LightGBM/...`, `BBbkg_weights/...`) are
relative to the working directory, so running from inside `scripts/` will not find the samples. Each script adds
`scripts/tools/` to `sys.path` itself. Use `--help` for the full option list of any script.

### Pipeline scripts

| Script | Who | Inputs → outputs | Notes |
|---|---|---|---|
| `1_create_PIDweights.py` | analyst | Belle II systematics framework (KEKCC, `--sf-path`) → `MC16_sys_tables/MC16_pid_tables/<table>.csv` and `.png` (30 tables), `pid_tables_<run>.json` (date, framework version, settings) | in the basf2 environment of the old notebook; `--runs run1` and `--runs run2` can run at the same time, then `--check` (all tables complete and made by this script? compares the two lepton samples, `lepton_efficiency_samples.pdf`; needs no framework); `--tables 'e_*' 'mu_*'` only the 14 tables from lepton samples; `--list` the settings; an incomplete new table never replaces the old one (`docs/details/DECISIONS_LOG.md`, pid-tables, pid-pi-bins) |
| `2_LightGBM_Tuner.py` | analyst | `Samples/MC16rd/...4Soffres...`, `Samples/Data/...4Soffres...` → study `sqlite:///BDTs/LightGBM/lgbm_<objective>_study.db` | Optuna / `LightGBMTunerCV` for the off-resonance binary data/MC check. Run with `-o binary`: the default `multiclass` objective does not match its binary labels. It does not tune the four-class model |
| `3_LightGBM_Binary_Training.py` | analyst | off-resonance data and MC → `BDTs/LightGBM/lgbm_<objective>.txt`, metric plots | data/MC modeling check |
| `4_LightGBM_Multiclass_Training.py` | analyst | `Samples/BDT_training_sample.root` → `BDTs/LightGBM/lgbm_<objective>_v3.txt`, `eval_result_v3.json`, metric plots | four-class BDT (signal, fakeD, continuum, combinatorial) used in the selection; hard-coded parameters |
| `5a_continuum_priors.py` | analyst | off-resonance data and MC → `BBbkg_weights/continuum_priors.json` | once per region cut; rerun after a cut change (`--regions R --cut "..."`); meaning: `docs/details/BBBAR_FIT.md`, section 2.6 |
| `5_BBbkg_tuning.py` | analyst | `Samples/4S_<run>_deimos_BDT_<ch>_3.root` (CC), WC trees under `--wc-dir`, the 5a priors → `BBbkg_weights/bbbar_tuning_<tag>.json`, `<tag>_terms.csv`, PDF in `Notebooks/Plotting/plots/bbbar_tuning/` | defaults from `scripts/tools/bbbar_settings.json` (b5-settings): kinematic-3d (p\*_D × p\*_ℓ × cosθ\* with fixed edges, plus the MissM2 × p_D_l check PDF), p\*_D forms mx + bins, CC-comb + WC-comb at its `comb_cut`, joint e + μ, run1 + run2, its tag; `--settings` another file; Asimov closure first, then the data fit; options `--toys N`, `--minos`, `--fix` (parameters held at their start values; default the settings list `fix`, trim 2026-12-26; another list, or `--fix` alone for none, needs `--tag`), `--no-prior`, `--pd-form` one or several of none, exp, exp-free, bins, power, mx (p\*_D correction; mx = physics form p^kt exp(−β m_X²), the default; with mx and bins also `<tag>_pdform_syst.csv`, the p\*_D form systematic, SR side `bbbar_model.pd_form_shift`; several: one run, outputs `<tag>_<form>` plus `<tag>_shapes.csv` / `.pdf`), `--free-pd-p0` (pd_p0 is fixed at 0.4 GeV by default; when free, pd_A starts at `--pd-a-start`, default 0.5), `--estimator` (quasi, the default from the settings: quasi-likelihood, iterated, bb-bias-fix 2026-12-16; deviance: the biased fit of the tunings before 2026-12-16, for comparison; the JSON records it, `status.gof_deviance` is the Barlow-Beeston-lite deviance), `--separate-channels`, `--regions`, `--runs`, `--fit-model`; after every fit the V3 monitor (v3-monitor, 2026-12-17: MissM2, p_D_l, nROE, D_M and MissM2 × p_D_l before / after against the data → `<tag>_v3.csv`, `_v3.json`, `_v3.pdf`), `--no-v3` skips it. `--fakeD-tilt` / `--no-fakeD-tilt` (wcsb-tilt, 2026-12-18): a free p\*_D tilt of BB fake D per region and channel; default from the settings (`fakeD_tilt`: on since tilt-nominal 2026-12-18); the tag ends in `_fdtilt` with the tilt and never without it. `--fakeD-win` (fdwin study, 2026-12-20; off by default): a free factor `win_fakeD_<region>` on the BB fake D of the D_M window only, per region, shared by e and μ (a free fake-D window / sideband ratio); the tag ends in `_fdwin`. `--pv-up` (k_pv study, b6-dplus-code 2026-12-21; off by default): fits k_pv, the P/V share of PYTHIA upper-vertex charm (`docs/details/BBBAR_MODEL.md` section 6.16), from its prior centre −0.7; without it k_pv is fixed at 0; the tag ends in `_kpv`. `--dplus-up` (k_dpup diagnostic, b6-dplus-diag 2026-12-21; off by default, never nominal, only with CC-comb): a free factor 1 + k_dpup on every candidate whose D is a true upper-vertex D± (`docs/details/BBBAR_MODEL.md` section 6.17); the tag ends in `_dpup`; 5b, 7, 9 refuse such a tuning. Meaning, checks and what to commit: `docs/details/BBBAR_FIT.md`, sections 2-7 and 13; study option `--mu-eff-table Radmumu` (the radiative μμ muon ID table at every momentum instead of both tables, tag `_muRad`; mu-dip, pid-switch) |
| `5b_BBbkg_c_propagation.py` | analyst | `--tuning BBbkg_weights/bbbar_tuning_<tag>.json` (fit model, regions, channels, runs, CR binning, continuum priors and free parameters taken from it), same samples (SR MC included) → `BBbkg_weights/bbbar_c_nps_<tag>.json`, `<tag>_yields.csv` (aggregated, may be committed) | linearized at the tuned values (5b-relin; objective built at the tuning's start values, then moved to the tuned values: the tuning's BB-lite Σw², tuning-objective; `--linearize-at start`: the start values, tag `<tag>_start`); `--validate N` full refits per setup (default 3; plus one for the ν_nonres NP); ν_nonres held, with its own parameter NP (nu-np; `--nu-sigma S` replaces its linear σ), or without one when the tuning fixes it (trim); meaning: `docs/details/BBBAR_FIT.md`, sections 9-10 |
| `7_BBbkg_sr_templates.py` | analyst | `--tuning` (nominal mx JSON), `--alternative` (bins JSON), `--nps` (5b NP JSON), `--binning auto` (default: the 5b edges of the SR window for the window and the sidebands, overflow folded; `partA`: fixed SR fit edges, not for script 15), for the transfer term the CC-only and WC-only tunings, the V4 JSON and the cut-scan CSV (found by name), SR MC → `BBbkg_weights/bbbar_sr_templates_<tag>.npz`, `.json`, `_summary.csv`, `_weights.csv` | all SR templates in the weight modes none / rates / tuned (b10-weights); SR comb + hadB after the tuning with one up/down per BBbar NP (5b NPs, `bbbar_pd_form`, `bbbar_missm2_low` / `_high`, `bbbar_transfer` and `bbbar_transfer_yield`, remainder normsys); `bbbar_templates.select_nps`, `pyhf_samples`, `other_samples`, `sr_weights` for the SR fit; `docs/details/BBBAR_FIT.md`, section 7.4 |
| `8_BBbkg_wc_tight_check.py` | analyst | `--tuning` (nominal JSON; its `_bins` tuning and V4 JSON are found by name), WC-tight and WC-comb MC (WC-tight data only with `--open sidebands` / `--open window`, B9) → `BBbkg_weights/bbbar_wctight_<tag>_v5.json`, `_v5.csv`, `_v5_bins.csv`, `_yields.csv`, `.json`, `Notebooks/Plotting/plots/bbbar_wctight/bbbar_wctight_<tag>.pdf`, `_v5.pdf` | V5: pass / fail check of the frozen tuning on WC-tight (v5-rule); blind by default (limits only); `docs/details/PART_B_PLAN.md`, section 11 |
| `9_BBbkg_cut_scan.py` | analyst | `--tuning` (nominal JSON), grids `--fakeD`, `--continuum`, `--comb`, `--sig-max`, `--sig-min` ('none' = no cut; default SR veto, `--no-sr-veto`; `--extra`, `--max-files`), raw CC and WC MC trees, SR MC; no data → `BBbkg_weights/bbbar_cutscan_<tag>.csv`, `.json` | B7 tool: per candidate CC-comb cut the expected σ_B/B of the SR comb + hadB yield after the tuning (parameter and c blocks), D(CC-comb, SR) and the transfer term u × D (`--u`, `--combine`); `--from-csv` ranks finished scans without ntuples; `docs/details/PART_B_PLAN.md`, section 9 |
| `10_BBbkg_toys.py` | analyst | `--tuning` (nominal JSON), `--first K --n N` per job (toy k is the same whatever the split; jobs can run in parallel), then `--merge`; CR MC only, no data → jobs `BBbkg_weights/bbbar_toys_<tag>_<first>-<last>.csv`; merge `_pulls.csv`, `_deviance.csv`, `.json`, PDF in `Notebooks/Plotting/plots/bbbar_toys/` | ladder V1: Poisson toys at the tuned point with the prior measurements drawn around it, fitted like the data; pull criteria (mean within ±0.2, width 0.85-1.15) and the V2 deviance reference per term; with `--nps <5b NP JSON>` the V1 verdict of v1-limit-rule / v1-leftovers (parameters at or near a limit, parameters biased only through one at a limit (each at-limit parameter tried on its own, `limit_parameter`, v1-limit-each; group difference ≥ 2σ Bonferroni-corrected for their number, `diff_needed`, v1-limit-bonf; at-limit pull mean within 0.2 and 2 × its error of 0, and 2 combined errors away from the other toys' mean), and accepted leftovers reported, not judged; SR yield pulls judged; `_sr_yield.csv`); `docs/details/PART_B_PLAN.md`, section 13 |
| `10b_BBbkg_toys_b2luigi.py` | analyst | as script 10: `--tuning`, `--toys` (200), `--per-job` (default from the batch-jobs rule 2026-12-19: at least 100 jobs, each under 1 h; 2 for 200 toys; a rerun keeps the first value), `--queue` (s; the command prints the job plan and warns against the rule or s's 150 min CPU limit), `--job-slots` (1; memory on KEKCC), `--prepare-slots` (8 = 32 GB; the one job that loads the samples into `b2luigi_work/cache/`), `--no-cache` (each job loads the ntuples), then b2luigi's `--dry-run` or `--batch` → the same files as script 10; b2luigi's logs and task files under `b2luigi_work/<tag>/` (git-ignored) | needs b2luigi ≥ 1.3.0; one probe first (`--toys 2 --per-job 2 --tag memtest --batch`: its logs print the loading time, the fit time per toy, the `--per-job` for jobs of about 2 h and the peak memory); the toys fluctuate the templates (toy-fluct); rerun the same command after failed jobs (only missing jobs are submitted), `--remerge` to merge again; usage in the docstring; `docs/details/DECISIONS_LOG.md`, v1-toys-b2luigi, toys-per-job |
| `11_BBbkg_profile_scans.py` | analyst | `--tuning` (nominal JSON), optional `--params`, `--points-per-job` (default from the batch-jobs rule: each side split so that there are at least 100 jobs of under 1 h; 5 for the tilt nominal, 166 jobs; a rerun keeps the first split), `--queue` (s), `--job-slots`, `--prepare-slots`, `--no-cache` (as 10b; shares 10b's samples cache), then `--dry-run` or `--batch`; CR MC and data (no SR) → `BBbkg_weights/bbbar_scan_<tag>_points.csv`, `_summary.csv`, `.json`, PDF in `Notebooks/Plotting/plots/bbbar_scans/`; job files and logs in `b2luigi_work/scan_<tag>/` (git-ignored) | ladder V2: each free parameter at tuned ± 0.25 … 3 HESSE, others refitted; one minimum, Δ = 1 crossings within 1 ± 0.2 of HESSE (PROPOSED); one job per parameter and side; needs b2luigi ≥ 1.3.0; `docs/details/DECISIONS_LOG.md`, scans |
| `12_BBbkg_v3_projections.py` | analyst | `--tuning` (a tuning JSON), optional `--nu-sigma S` (ν_nonres' σ in the tuning covariance; default 0.90, its V1 toy spread; `--nu-hesse` keeps HESSE 0.153), `--tag`, `--no-data-binning` (if the tuning used it), `--settings`, `--no-plots`; CR MC and data (no SR) → `BBbkg_weights/bbbar_tuning_<tag>_v3.csv` (with a shape-only χ²), `_v3_bins.csv` (per bin and component, v3-bins), `_v3.json`, PDF `Notebooks/Plotting/plots/bbbar_tuning/bbbar_tuning_<tag>_v3.pdf` | ladder V3 on an existing tuning (5 runs the same monitor at its end): per projection and term χ² before (stat + MC Σw² + continuum shape) and after (plus the tuning covariance), passed = p_after ≥ 0.01 and χ²_after ≤ χ²_before + √(2 ndf) (v3-tolerance); checks the CR cut; `docs/details/BBBAR_FIT.md`, section 6.3 |
| `13_BBbkg_cross_prediction.py` | analyst | `--cc`, `--wc` (two single-region tunings of script 5, `--regions CC-comb` and `--regions WC-comb`, same settings), optional `--distances` (a CSV with D; default: D is computed from the loaded MC, at the cut of the run; b7-cut), `--nu-sigma S` / `--nu-hesse`, `--no-one-at-a-time` (skip the exact refits of the split), `--tag`, `--no-data-binning`, `--settings`, `--no-plots`; CR MC and data (no SR) → `BBbkg_weights/bbbar_v4_<tag>.csv`, `_terms.csv`, `_split.csv` (per-parameter split of Δ, v4-split), `_bins.csv` (per bin), `.json`, PDF `Notebooks/Plotting/plots/bbbar_tuning/bbbar_v4_<tag>.pdf` | ladder V4 (v4-xpred 2026-12-19): per direction the shared parameters at the source tuning, the target's own nuisances refitted; Δ over the predicted comb + hadB in the target window, passed = \|Δ\| ≤ 2σ_Δ per channel; u = \|Δ\| / D; `docs/details/BBBAR_FIT.md`, section 6.4 |
| `14_BBbkg_pair_truth.py` | analyst | optional `--tunings NAME=JSON ...` (default joint, CC, WC tilt-nominal), `--v4` (default the tilt-nominal V4 table; `''` for none), `--channels`, `--tag` (default `kinematic-3d_run1+run2_nominal_fdtilt`), `--settings`, `--no-plots`, `--from-csv TABLE` (re-derive); CR MC only → `BBbkg_weights/bbbar_pairs_<tag>.csv`, `_fingerprints.csv`, `_verdict.csv`, `_shares.csv`, `.json`, PDF `Notebooks/Plotting/plots/bbbar_tuning/bbbar_pairs_<tag>.pdf` | b6-pairs (2026-12-20): which charge-correlated physics sets CC relative to WC (mixing, cascades per charm species, upper-vertex D, B⁺B⁻); first-order δ needed to close the V4 gap; `docs/details/BBBAR_FIT.md`, section 6.5 |
| `15_RD_fit.py` | analyst | `--templates` (script 7's files), `--stages veto joint`, `--asimov-from` + `--tag` (Asimov data from other templates), `--workspace`; no ntuples, no data → `BBbkg_weights/rdfit_<tag>.json`, `_parameters.csv`, `_samples.csv`, `_correlation_<stage>.csv`, `_fakeD.csv`, the report `plots/rd_fit/rdfit_<tag>.pdf`, the cabinetry figures `rdfit_<tag>_cabinetry.pdf` | expected errors of R(D\*) and R(D⁺) and what they are made of; modules `tools/rd_fit.py`, `tools/rd_fit_plots.py`; `docs/details/BBBAR_FIT.md`, section 7.5 |
| `16_KL_sensitivity.py` | analyst | `--templates` (script 7's files), `--refill sr cr` (read the ntuples again), `--tuning`, `--priors`, `--samples-dir`, `--wc-dir`; SR MC and CR MC with `nMC_K_L`, no data → `BBbkg_weights/kl_sensitivity_<tag>.json`, `_shifts.csv`, `_nkl.csv`, `_tuning.csv`, the report `plots/rd_fit/kl_sensitivity_<tag>.pdf`; `kl_sr_<tag>.npz`, `kl_cr_<tag>.npz` (not committed) | Part C, step C1: every MC event weighted by (1 + ε)^n, n = number of K_L; modules `tools/kl_sensitivity.py`, `tools/kl_sensitivity_plots.py`; `docs/details/PART_C_KL.md`, section 3 |
| `17_KL_data_fit.py` | analyst | `--tuning`, `--variables` (`missm2`, default: M²miss × p_D_ℓ, tag `_missm2`; `tuning`: p\*_D, p\*_ℓ, angle), `--samples-dir`, `--wc-dir`; MC and data of the control regions, `kl_sensitivity_<tag>.json` and `kl_sr_<tag>.npz` of script 16 → `BBbkg_weights/kl_fit_<tag>.json`, `_parts.csv`, `_scan.csv`, the report `plots/rd_fit/kl_fit_<tag>.pdf` | Part C, step C2, first try: the BBbar tuning with the K_L change ε as one more parameter; modules `tools/kl_fit.py`, `tools/kl_fit_plots.py`; `docs/details/PART_C_KL.md`, section 4 |
| `6_BBbkg_diagnostics.py` | analyst | CC trees `B0_<ch>` and WC trees `B0_wc_<ch>` of the deimos_1 data (`--samples-dir`) and MC (`--mc-dir`), BDT evaluated → `BBbkg_weights/bbbar_diagnostics_<tag>.csv`, `.json`, PDF in `Notebooks/Plotting/plots/bbbar_diagnostics/` (aggregated, may be committed) | B3: data/MC per D_M interval, selection level (no cut, `lgb_comb`, continuum slice), run, channel, truth component and lepton origin; SR events removed (never unblinded); `--max-files N` for a quick test; `--inputs`: the BDT inputs, score slices and off-resonance data vs MC; `--grid`: 2D tables (fakeD_prob × p\*_D, × nROE, combinatorial_prob × p\*_D), D_M sideband sub-ranges, per run, per-cell R_fD / R_cb / R_trueD (`_grid.csv`); `--truth`: true D split by D parent (D_genMotherPDG / D_genGMPDG), mother table, p\*_D × nROE grid (`_truth*.csv`); `--modes`: comb + hadB split by the decay of the ancestor B of the D (BBbar-model groups, multiplicity), table of B decays per p\*_D × nROE cell with enrichment (`_modes.csv`, `_modes_cells.csv`); `--cands`: candidates per event and data/MC before vs after the BCS (`_cands.csv`, `_cands_counts.csv`); `--cutflow`: read without the offline cut, per-term data/MC efficiency vs p\*_D (N-1) and the cut variables in p\*_D slices (`_cutflow.csv`; slower, more memory); every summary and plot merges bins until the error is ≤ 20 % (rule MERGE-20); `--from-csv <table>.csv` redoes the PDF from a committed table (no ntuples); derived tables (`_summary`, `_ranking`, `_transfer`, ...) only with `--summaries` (not committed; user 2026-12-07); meaning: `docs/details/PART_B_PLAN.md`, section 5 |

The old tuning `5_BBbkg_weights_optuna_minuit.py` is in `Old_scripts/` (not the default workflow).

### Tools and generator-truth scripts that write committed files

| Command | Who | Writes | Meaning |
|---|---|---|---|
| `python3 scripts/tools/pdg_match.py [--rebuild-pdg]` | here (`--rebuild-pdg` needs the `pdg` package) | `csv_output/b_mode_pdg_table.csv`, `b_mode_pdg_nodes.csv`, `b_mode_pdg_review.csv`, `b_mode_isospin_check.csv`, `b_mode_c_sources.csv`, `b_mode_c_source_list.csv` (and `Samples/dec/pdg_bf_B_2026.json` with `--rebuild-pdg`) | `docs/details/DECAY_TABLE_AND_PDG.md`, sections 10-12 |
| `python3 scripts/tools/pdg_review_cases.py` | here | `docs/details/B1_PIECE2_CASES.md` (generated; do not edit the file by hand) | `docs/details/DECAY_TABLE_AND_PDG.md`, section 6.8 |
| `python3 scripts/tools/bbbar_toys.py` | here | `Samples/dec/c_common_sources.json`; prints the toy checks on the sample tables | `docs/details/BBBAR_FIT.md`, section 8 |
| `python3 scripts/tools/bbbar_model.py` | here | `csv_output/bbbar_composition_{shares,distances,leverage}.csv` (step B2) | `docs/details/BBBAR_MODEL.md`, section 3 |
| `python3 scripts/tools/plot_bbbar_composition_pies.py` | here | `Notebooks/Plotting/plots/bbbar_composition/bbbar_composition_pies.pdf`, PNGs, `csv_output/bbbar_composition_pie_shares.csv` | `docs/details/BBBAR_MODEL.md`, section 3 |
| `basf2 scripts/mc_truth/b_decay_truth_basf2.py -i <mdst> -o truth_mixed.root` | analyst (basf2, local mdst sample only; never on the grid, user 2026-12-08) | generator-truth ROOT file (committed copies: `Samples/mc_truth/truth_{mixed,charged}.root`) | `docs/details/BBBAR_MODEL.md`, section 7 |
| `python3 scripts/mc_truth/check_truth_file.py <file.root> ...` | whoever made the file | prints sanity checks | as above |
| `python3 scripts/mc_truth/truth_analysis.py [--toys N]` | here (committed truth files) | `csv_output/truth_b_decays_summary.csv` | `docs/details/BBBAR_MODEL.md`, sections 4.4, 6.2, 7 |
| `python3 scripts/mc_truth/model_norms.py` | here (committed truth files; under a minute; last rerun 2026-12-21 for k_pv) | `Samples/dec/bbbar_model_norms.json` | `docs/details/BBBAR_MODEL.md`, sections 6.4, 6.7, 6.16 |
| `python3 scripts/mc_truth/gap_shape_toy.py` | here (toy) | `Samples/dec/bbbar_gap_shape_maps.json` | `docs/details/BBBAR_MODEL.md`, section 6.12 |
| `python3 scripts/mc_truth/p32_prior_scan.py` | here (toy) | prints the N₂ / r_s prior scan | `docs/details/BBBAR_MODEL.md`, section 6.5 |

The sample decay-mode tables `csv_output/bbbar_modes_<run>_<ch>_<region>.csv` (16: {run1, run2} × {e, μ} ×
{SR, CC-comb, WC-comb, WC-tight}) are exported by the analyst from the ntuples with
`utilities.export_bbbar_decay_mode_tables` (plotting notebooks); see `docs/details/DECAY_TABLE_AND_PDG.md`, section 3.3.

## Shared modules (`tools/`)

| Module | Contents |
|---|---|
| `utilities.py` | variable lists and cut strings (`lgb_tight`, `lgb_comb`, ...), fit binning constants, truth categories, corrections (PID, π⁰), MVA application and BCS, MC classification (`classify_mc_dict`), the deprecated old BBbar reweighting, the decorrelation study, shared statistics helpers |
| `fitting.py` | templates, `pyhf` workspaces, D-mass fit, pull linearity, `pyhf_utils`, `toy_utils` |
| `plotting.py` | colormap, PID-weight heatmap, the `mpl` data/MC plotting class, fit-projection plots |
| `bdt_cut_optimization.py` | Part A library behind `Notebooks/7_bdt_cut_optimization.ipynb` (`docs/details/PART_A_SR_CUT.md`) |
| `decay_table.py`, `pdg_match.py`, `pdg_review_cases.py` | decay-file parser and classification; PDG comparison and per-line c (`docs/details/DECAY_TABLE_AND_PDG.md`) |
| `bbbar_model.py`, `bbbar_toys.py`, `bbbar_fit.py`, `bbbar_io.py`, `bbbar_v3.py`, `bbbar_v4.py`, `bbbar_v5.py`, `bbbar_b2luigi.py`, `bbbar_templates.py`, `bbbar_cutscan.py`, `plot_bbbar_composition_pies.py`, `bbbar_settings.json` | BBbar model classes and weights, `tuned_weights`; σ_c source model and propagation; the tuning objective and Minuit fit; loaders of the control regions and the samples cache (fingerprint, read, write); the V3 monitor (script 12 and the end of script 5); the V4 cross-predictions (script 13); the b2luigi prepare job shared by 10b and 11; the provisional B5 settings (defaults of script 5, the CR cut `comb_cut`: the B7 cut since 2026-12-22, b7-cut); composition plots (`docs/details/BBBAR_MODEL.md`, section 8; `docs/details/BBBAR_FIT.md`, section 14) |

### Import direction

Imports go one way only:

```text
utilities  ←  fitting
utilities  ←  plotting
utilities  ←  bdt_cut_optimization
```

`utilities.py` imports none of them, and `fitting.py` does not import `plotting.py`; a helper needed by both
belongs in `utilities.py`. A circular import would make which names exist depend on import order. A side effect:
`import utilities` does not pull in `pyhf`, `cabinetry` or `iminuit`; only `import fitting` needs them.

### Using the modules in a notebook

```python
import sys
sys.path.append('/home/belle/zhangboy/inclusive_R_D/scripts/tools/')   # change to your checkout
import utilities as util
import fitting
import plotting

samples = util.classify_mc_dict(df, 'e')
templates = fitting.create_templates_new(samples, bins_sr, bins_sb, ...)
mpl = plotting.mpl(samples, data)
```

Calls that used to be `util.create_workspace`, `util.mpl`, `util.my_cmap`, etc. are now
`fitting.create_workspace`, `plotting.mpl`, `plotting.my_cmap`; a call left on the old module fails with
`AttributeError: module 'utilities' has no attribute ...`.

## Tests

All run here; no ntuples are read. Status of 2026-12-05: all pass.

```bash
python3 scripts/tests/test_bdt_cut_optimization.py   # synthetic events against a direct pandas implementation
python3 scripts/tests/test_decay_table.py            # 15 tests; committed Samples/dec/ (no network)
python3 scripts/tests/test_pdg_match.py              # 38 tests; committed Samples/dec/ (no network)
python3 scripts/tests/test_bbbar_model.py            # 24 tests; also reads csv_output/ (PDG table, 16 sample tables), ~1 min
python3 scripts/tests/test_bbbar_toys.py             # 8 tests
python3 scripts/tests/test_bbbar_fit.py              # 13 tests, ~5 min
python3 -m pytest scripts/tests/test_bbbar_tuning.py # 34 tests (the script alone runs the first 7), ~1 h (test_v1_toys ~8 min); 5_BBbkg_tuning.py end to end on synthetic samples, the V3 monitor (test_v3_monitor ~80 s)
python3 scripts/tests/test_bbbar_b2luigi.py          # 3 tests, need b2luigi >= 1.3.0 (skipped without); 10b and 11 on stand-in LSF commands, the samples cache
python3 scripts/tests/test_bbbar_diagnostics.py      # 28 tests, seconds; 6_BBbkg_diagnostics.py (selection, blinding, --inputs, --grid, --truth, --modes, --cands, --cutflow, --tracks, MERGE-20, --from-csv, PDF)
python3 scripts/tests/test_pid_tables.py            # 5 tests, seconds; 1_create_PIDweights.py with a stand-in framework, utilities.lepton_efficiency_table; one needs sysvar (basf2), skipped without
python3 -m pytest scripts/tests/test_bbbar_pairs.py # 4 tests, ~40 s; bbbar_pairs.py and 14_BBbkg_pair_truth.py (labels, fingerprints, verdict, outputs)
python3 -m pytest scripts/tests/test_rd_fit.py      # 11 tests, ~1 min; rd_fit.py and 15_RD_fit.py (made-up templates, against pyhf and cabinetry)
python3 -m pytest scripts/tests/test_kl_sensitivity.py # 7 tests, ~5 min; kl_sensitivity.py and 16_KL_sensitivity.py (made-up templates and candidates, whole chain of scripts 5, 5b, 7, 16)
python3 -m pytest scripts/tests/test_kl_fit.py      # 5 tests, ~1.5 min; kl_fit.py and 17_KL_data_fit.py (made-up samples, a known number of K_L is found again)
python3 scripts/tests/test_reconstruction.py        # 9 tests, seconds; Recon_scripts/3_Reconstruction_2611.py with stand-ins for basf2 (data = MC selection, variables the analysis reads, truth chains), gap_samples.json
```

What each test file covers: `docs/details/DECAY_TABLE_AND_PDG.md`, section 11; `docs/details/BBBAR_MODEL.md`, section 8;
`docs/details/BBBAR_FIT.md`, section 14; `docs/details/PART_A_SR_CUT.md`, section 10.

The six BBbar files at once on 4 cores (work-parallel; needs `pip install pytest-xdist`): 97 tests, 16.8 min on
2026-12-17 (one at a time: hours).

```bash
OMP_NUM_THREADS=1 python3 -m pytest -n 4 -q scripts/tests/test_bbbar_{fit,toys,tuning,model,diagnostics,b2luigi}.py
```
