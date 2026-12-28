<p align="left">
  <img src="https://www.belle2.org/common/logo.png" alt="Belle II logo" width="20%">
</p>

# inclusive_R_D

Belle II analysis code for measuring \(R(D^{\pm})\) with an inclusive-tagging method. The signal-side
candidate is reconstructed from a charged D meson and a lepton; the tag side is inferred from rest-of-event
(ROE) masks rather than an exclusive tag reconstruction.

The repository covers the chain from grid reconstruction and ntuple production to LightGBM training, the
BBbar background model and its tuning, template construction, and a two-dimensional binned likelihood fit with
`pyhf`. The analysis is split by data-taking period (`run1`, `run2`) and lepton channel (`e`, `mu`).

**Documentation:** start with [docs/README.md](docs/README.md): short pages that explain the physics, the state and the next steps.
Methods, numbers and the record of all decisions are in [docs/details/](docs/details/README.md). Read
[the analysis context](docs/ANALYSIS_CONTEXT.md) before changing selections, MC categories, fit bins, corrections or other physics logic.
All data and MC will be processed again with `light-2611-makemake`: [docs/NEXT_REPROCESSING.md](docs/NEXT_REPROCESSING.md).

## Repository layout

| Path | Purpose |
|---|---|
| `Recon_scripts/` | basf2 steering scripts for grid production (needs a full basf2 release), plus a local `bsub` test wrapper |
| `scripts/` | Numbered offline pipeline scripts and their shared modules (`scripts/tools/`), the generator-truth scripts (`scripts/mc_truth/`) and the tests (`scripts/tests/`); how to run each: [scripts/README.md](scripts/README.md) |
| `Notebooks/` | Training-set preparation, PID studies, truth checks, fitting examples, data/MC plots (`Notebooks/Plotting/`) |
| `Fit_toys/` | Toy-fit workflow and example `pyhf` workspaces |
| `BBbkg_weights/` | Outputs of the BBbar tuning and σ_c propagation (JSON, CSV) and the continuum priors |
| `csv_output/` | Committed decision tables of the BBbar model (sample decay-mode tables, PDG comparison, sources, composition); the code writes here by absolute path |
| `Samples/` | Local grid ntuples (never commit them); exceptions: the committed inputs `Samples/dec/` (decay file, evt.pdl, PDG cache, exceptions, model constants) and `Samples/mc_truth/` (generator truth) |
| `docs/` | Documentation: short pages ([start](docs/README.md)); technical versions in [docs/details/](docs/details/README.md) |
| `Old_scripts/` | Superseded implementations kept for reference (e.g. the old BBbar tuning); not the default workflow |

A map of the files by role: `docs/details/ANALYSIS_CONTEXT.md`, section 6; the Part B files by step:
`docs/details/PART_B_PLAN.md`, section 17.

## How to run

Run the scripts from the repository root (for example `python scripts/4_LightGBM_Multiclass_Training.py`),
because their input and output paths (`Samples/`, `BDTs/`, `BBbkg_weights/`) are relative to it. Numbered
scripts and notebooks follow pipeline order; keep that convention when adding a stage. Per script (inputs,
outputs, options, who runs it): [scripts/README.md](scripts/README.md).

1. **Reconstruct on the grid** with `Recon_scripts/2_Reconstruction.py` (present ntuples) or `3_Reconstruction_2611.py` (next ones) (basf2): electron, muon and wrong-charge
   ntuples. Store the output below `Samples/`.
2. **Prepare the BDT training inputs:** `Notebooks/2_create_BDTtrainingSet.ipynb`.
3. **Train the classifiers:** `scripts/4_LightGBM_Multiclass_Training.py` (four-class selection BDT);
   `scripts/2_LightGBM_Tuner.py` and `scripts/3_LightGBM_Binary_Training.py` are the off-resonance data/MC check.
4. **Choose the SR cut:** `Notebooks/7_bdt_cut_optimization.ipynb` with `scripts/tools/bdt_cut_optimization.py`
   (Part A, DONE: `docs/details/PART_A_SR_CUT.md`).
5. **Tune the BBbar background model** in the control regions: `scripts/5a_continuum_priors.py`, then
   `scripts/5_BBbkg_tuning.py`; propagate the σ_c with `scripts/5b_BBbkg_c_propagation.py`
   (Part B: `docs/details/PART_B_PLAN.md`, `docs/details/BBBAR_FIT.md`).
6. **Build templates and fit:** `scripts/7_BBbkg_sr_templates.py`, then `scripts/15_RD_fit.py` for R(D⁺) and R(D\*) on the MC expectation
   ([docs/SR_FIT.md](docs/SR_FIT.md)). Older examples: `scripts/tools/fitting.py`, `Notebooks/3_fitting_cabinetry_2d_SR.ipynb`.
7. **Validate** with the data/MC notebooks in `Notebooks/Plotting/` in unblinded control regions; these checks do
   not unblind the SR.

PID correction tables (Belle II systematics framework): `scripts/1_create_PIDweights.py`; it replaces the notebook
`1_create_PIDweights.ipynb`. Other notebooks: `0_Print_MCDecayString.ipynb` (MC classification against decay trees).

## Environment

The offline workflow uses, among others:

```text
cabinetry  iminuit  lightgbm  matplotlib  numpy  optuna
pandas     pyhf     termcolor uncertainties uproot
```

No pinned environment or lockfile is provided: use versions compatible with the active Belle II analysis
environment (present ntuples `light-2505-deimos`, next ones `light-2611-makemake`) and record them when producing results. The scripts in
`Recon_scripts/` and `scripts/mc_truth/b_decay_truth_basf2.py` need a full basf2 release.

## Before making changes

Follow the conventions of `docs/details/ANALYSIS_CONTEXT.md`, section 9 (run/channel split, category names as
interfaces, fixed fit-support mask, provenance) and the one-way import direction of `scripts/tools/`
([scripts/README.md](scripts/README.md)). Do not commit ntuples,
Optuna databases, ROOT output or other large regenerable files. The `.gitignore` ignores everything by default;
new directories with files to commit need a whitelist line there.
