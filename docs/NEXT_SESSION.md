# Prompt for the next session

*Naming (2026-12-01): Part B steps renumbered (old B0–B9 = new B1–B10); regions SR, CC-comb, WC-tight, WC-comb; RS is now CC.*

Last updated: 2026-12-04. Copy the block below into a new Claude Code session in this repository.

**Before starting the new session (analyst):** run the M6 tuning and the M5 propagation on the ntuples and commit
their outputs to the branch the new session will use (this session's work is on `claude/tender-meitner-g5nvri`):

    python3 scripts/5_BBbkg_tuning.py
    python3 scripts/5b_BBbkg_c_propagation.py --validate 3

Commit `BBbkg_weights/bbbar_tuning_kinematic-2d_CC+WC_run1+run2.json`, `..._terms.csv`,
`Notebooks/Plotting/plots/bbbar_tuning/bbbar_tuning_kinematic-2d_CC+WC_run1+run2.pdf`, and the new
`BBbkg_weights/bbbar_c_nps_kinematic-2d_CC+WC_run1+run2{.json,_yields.csv,_validation_e+mu.csv}`.
Replace this file when the work moves on; the plans and review records keep the history (earlier prompts are in the
git history of this file).

---

> I'm continuing the inclusive tagged R(D+) analysis (Belle II; D⁺ → K⁻π⁺π⁺, signal B⁰ → D⁻τν, not
> FEI-tagged, MC16rd, decay file `Samples/dec/DECAY_BELLE2_rel08.DEC`), Part B (BBbar background model).
> Step B1: pieces 1–4 decided and implemented; the model code M1–M5 is DONE (M5 validated on the ntuples
> 2026-12-04); **M6 (the new tuning) was implemented on 2026-12-04** and I have now run it for the first time:
> `scripts/5_BBbkg_tuning.py` (Minuit; first an Asimov closure, then the data fit; one joint e + μ fit over
> CC-comb + WC-comb with shared physics parameters and per-channel fakeD, continuum and fakeTracks nuisances;
> loader and objectives in `scripts/tools/bbbar_io.py`, the objective in `scripts/tools/bbbar_fit.py`, the weights
> helper `bbbar_model.tuned_weights`), and the M5 driver `scripts/5b_BBbkg_c_propagation.py` on the joint setup.
> Old tuning: `Old_scripts/5_BBbkg_weights_optuna_minuit.py`; the old reweighting functions in `utilities.py` are
> deprecated (removed at the piece-5 merge). WC-tight is a control region like the others (data can be unblinded)
> but is not in the tuning: it only validates the tuning (user, 2026-12-04). Step B2 (composition) code and first
> results are done.
>
> Read first: `docs/README.md` (index); `docs/PLAN_B_BBBAR_MODEL.md` (steps B1–B10 with status);
> `docs/B1_MODEL_CODE_REVIEW.md`, the Summary, the points table and section 3.6 (M6 decisions M6.1–M6.5, the
> implementation, the review and the run instructions); section 3.5 (M5 and its addendum) when needed;
> `docs/B_DESIGN_REVIEW.md` for the design (validation ladder, B4–B9); `docs/B2_COMPOSITION_REVIEW.md`.
>
> Tests (all passing 2026-12-04): `scripts/tests/test_bbbar_tuning.py` (4, ~5 min), `test_bbbar_fit.py` (9, ~5 min),
> `test_bbbar_toys.py` (8), `test_bbbar_model.py` (16), `test_pdg_match.py` (38), `test_decay_table.py` (15).
>
> How I want to work:
> - Explain in plain words first and keep messages short; give details when I ask.
> - PDF files made for me use the US Letter page size.
> - Before the options of each point, explain the context briefly: what problem the point solves and
>   where it sits in the model (also as a short context paragraph in the record).
> - One point at a time. For each point, show me the facts (with decay-file line numbers and PDG
>   ids, and the source papers when a number matters) and the options with your recommendation, and
>   wait for my decision.
> - After each decision, record it (status, decision, reason) in the record file, with a decision
>   table with current values at the top and a dated record below. Implement only when I say so, rerun
>   the scripts and the tests, and tell me what changed (before/after for every value that moved).
> - Belle II rule (user, 2026-12-02): analysts run data and MC themselves; ntuples are not passed to agents.
>   Toys and truth CSV tables are allowed. Code that needs the ntuples is written and tested here, the user runs it.
> - The SR fit notebook `Notebooks/3_fitting_cabinetry_2d_SR.ipynb` is preliminary (Asimov only): a reference, not a
>   template (user, 2026-12-03). The SR chain is lgb_tight -> BCS; SR studies are MC only so far; control-region
>   studies need the data/MC corrections. pi0 weights: not ready, only for the D* veto region.
> - Before calling a file or a number abnormal, read the reconstruction script (`Recon_scripts/2_Reconstruction.py`)
>   and the notebooks that produced it (user, 2026-12-02).
> - Raise anything abnormal instead of fixing it silently. The pyhf workspace and the SR fit are
>   preliminary: a missing systematic or modifier there is a to-do item to list, not an anomaly.
>   Add decay-file problems to `docs/DECAY_FILE_ISSUES_FOR_BELLE2.md` and critical references to
>   `docs/REFERENCES.md`. Belle II internal documents (PDFs) are never committed.
> - Check numbers against their source (decay file, PDG via pdgapi.lbl.gov, the papers on
>   arXiv/INSPIRE, the basf2 source on GitHub: belle2/basf2, tag light-2609-luna or release-08) rather
>   than from memory, and say so when you could not check something.
> - Dates: write the actual date of the day the work is done; check it.
> - If a web site you need is blocked, tell me the host and I will allow it (gitlab.cern.ch was not
>   reachable). New directories with files to commit may need a whitelist line in `.gitignore` (it
>   ignores everything by default).
>
> Start by checking the committed tuning outputs: the closure (passed? HESSE vs expected σ), the data fit status
> (valid, EDM, restarts), the parameters with their prior pulls and σ_post/σ_prior, the deviance per term, and the
> plots; compare the 5b outputs with the first M5 run (per channel, 2026-12-04) and the validation refits. Report in
> plain words, raise anything abnormal, then propose how to close step B1 (piece-5 merge into `utilities.py`, the
> notebooks switched to `tuned_weights`) and what comes next (B3 fingerprints, B4 Fisher design, C1 K_L
> sensitivity, then B5/B6 tuning settings), and wait for my agreement.
