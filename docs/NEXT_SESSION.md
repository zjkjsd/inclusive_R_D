# Prompt for the next session

*Naming: parts, steps, pieces, regions and point ids as in `docs/README.md` (documentation reorganized 2026-12-05).*

Last updated: 2026-12-05 (rerun of the tuning committed; documentation reorganized by topic). Copy the block below into a new Claude Code session in this repository.

**State when this prompt was written (2026-12-05):** the analyst reran the M6 tuning with the fixes M6.6–M6.8 and
committed its outputs on `claude/tender-meitner-g5nvri` (commit `4ba2864`, "upload results for script 5"):
`BBbkg_weights/bbbar_tuning_kinematic-2d_CC+WC_run1+run2.json`, `..._terms.csv` and
`Notebooks/Plotting/plots/bbbar_tuning/bbbar_tuning_kinematic-2d_CC+WC_run1+run2.pdf`. A first glance at the JSON
(not yet reviewed): closure passed; data fit valid and usable (deviance 1826.5); five parameters at a limit (θ, k_dds,
k_etapipi, ν_nonres, s_gap), none near one. The 5b propagation needs no rerun.
Replace this file when the work moves on; `docs/DECISIONS_LOG.md` keeps the dated record of the decisions (earlier
prompts are in the git history of this file).

---

> I'm continuing the inclusive tagged R(D+) analysis (Belle II; D⁺ → K⁻π⁺π⁺, signal B⁰ → D⁻τν, not
> FEI-tagged, MC16rd, decay file `Samples/dec/DECAY_BELLE2_rel08.DEC`), Part B (BBbar background model).
> Step B1: pieces 1–4 decided and implemented; the model code M1–M5 is DONE (M5 validated on the ntuples
> 2026-12-04); **M6 (the new tuning)** was implemented on 2026-12-04; its first run failed (closure: rounding noise of
> the deviance; data fit: θ < −1 gave negative weights after a large pull by a data/MC difference present before the
> tuning), which M6.6 (stable deviance), M6.7 (physical limits, attempts, safe restart, ν_nonres in two stages) and
> M6.8 (usable flag, limit flags, strict JSON, `tuned_weights` refuses an unusable fit) fixed; I have now rerun it (commit `4ba2864`):
> `scripts/5_BBbkg_tuning.py` (Minuit; first an Asimov closure, then the data fit; one joint e + μ fit over
> CC-comb + WC-comb with shared physics parameters and per-channel fakeD, continuum and fakeTracks nuisances;
> loader and objectives in `scripts/tools/bbbar_io.py`, the objective in `scripts/tools/bbbar_fit.py`, the weights
> helper `bbbar_model.tuned_weights`), and the M5 driver `scripts/5b_BBbkg_c_propagation.py` on the joint setup.
> Old tuning: `Old_scripts/5_BBbkg_weights_optuna_minuit.py`; the old reweighting functions in `utilities.py` are
> deprecated (removed at the piece-5 merge). WC-tight is not in the tuning: it only validates it; its data stay blind until B9,
> then are unblinded like any other control region (user, 2026-12-05). Step B2 (composition) code and first
> results are done.
>
> Documentation (reorganized by topic on 2026-12-05; each content once, other files link to it):
> `docs/README.md` is the index (reading order, the general terms, naming, status labels); `docs/PART_B_PLAN.md` is the
> plan (steps B1–B10 with status, validation ladder, next actions, open issues); the reference files say what is:
> `docs/BBBAR_MODEL.md` (the model, its classes and parameters), `docs/DECAY_TABLE_AND_PDG.md` (decay table, PDG
> comparison, every c), `docs/BBBAR_FIT.md` (the tuning fit, the σ_c propagation M4/M5, the first fit on data M6);
> `docs/DECISIONS_LOG.md` is the dated record of every decision (`### <id>: ...`, why and how); `docs/PART_C_KL.md`
> is Part C; `docs/PART_A_SR_CUT.md` is Part A (done). Current state goes into the reference files, the dated
> record of a new decision into `DECISIONS_LOG.md`.
>
> Read first: `docs/README.md`; `docs/PART_B_PLAN.md` (Summary, big-picture table, section 14); `docs/BBBAR_FIT.md`,
> the Summary and sections 5-7 and 11 (minimizer and limits, checks and usable flag, outputs, the first run and the
> plan of 2026-12-04); sections 9-10 (M5) when needed; `docs/BBBAR_MODEL.md` for the parameters (section 6);
> `docs/DECISIONS_LOG.md`, M6.6-M6.8 and M6-plan2, for the reasons.
>
> Tests (all passing 2026-12-05): `scripts/tests/test_bbbar_tuning.py` (7, ~8 min), `test_bbbar_fit.py` (9, ~5 min),
> `test_bbbar_toys.py` (8), `test_bbbar_model.py` (16), `test_pdg_match.py` (38, ~19 min), `test_decay_table.py` (15), `test_bdt_cut_optimization.py` (needs
> `pip install uproot lightgbm uncertainties` in a fresh container).
>
> How I want to work:
> - Explain in plain words first and keep messages short; give details when I ask.
> - PDF files made for me use the US Letter page size.
> - Histograms and diagnostics (rule MERGE-20, 2026-12-06): merge adjacent bins until the statistical error of what is
>   shown is at most 20 %; decide from the errors (counts), never from the values; keep the fine bins in the CSV;
>   flag and grey out what stays above 20 %; no conclusions from such bins.
> - Before the options of each point, explain the context briefly: what problem the point solves and
>   where it sits in the model (also as a short context paragraph in the record).
> - One point at a time. For each point, show me the facts (with decay-file line numbers and PDG
>   ids, and the source papers when a number matters) and the options with your recommendation, and
>   wait for my decision.
> - After each decision, record it: the dated entry (context/facts, options, decision, reason) in
>   `docs/DECISIONS_LOG.md`, and the current state (status, values) in the reference or plan file of the topic. Implement only when I say so, rerun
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
> - Commands for me run with `python3`, never `python` (user, 2026-12-14). Give exact commands, and say which can run
>   in parallel and which must run in order.
> - Long work (user, 2026-12-16): run long jobs (test suites, toy studies) as tracked background tasks, so the
>   result is picked up when they end, never with sleep-and-poll. Split big tasks into small independent pieces
>   (one test file or test group per task, toys in batches) and run them at the same time, with agents where the
>   work allows (reviews, checks, independent analyses); run in order only what depends on an earlier result. Do
>   not wait hours for a result that parallel pieces would give sooner.
> - If a web site you need is blocked, tell me the host and I will allow it (gitlab.cern.ch was not
>   reachable). New directories with files to commit may need a whitelist line in `.gitignore` (it
>   ignores everything by default).
>
> Start by checking the rerun (a first glance: usable, but θ, k_dds, k_etapipi, ν_nonres and s_gap end at a limit;
> find out why for each, using `docs/BBBAR_FIT.md`, section 5.2, and `docs/BBBAR_MODEL.md`, section 6): the closure (passed? HESSE / expected near 1, `deviance_at_start` 0), the data fit
> (`status.usable` and its reasons, the attempts and the one kept, parameters on or near a limit), the parameters
> with their prior pulls and σ_post/σ_prior against the first run (2026-12-04), the deviance per term, and the plots.
> Report in plain words and raise anything abnormal. Then the plan agreed on 2026-12-04: the pre-tuning data/MC
> difference (D_M window data/MC 0.83–0.86, falling with MissM2, rising with p_D_l; already there before `lgb_comb`,
> run1 ≈ run2, user) goes to B3 with a user-run diagnostics script (window vs sidebands, before/after the BDT cut,
> per run, per truth component and lepton origin); B4 use A from the committed 5b Fisher matrix; C1 (first confirm
> that `nMC_K_L` is in the ntuples); piece 5 (recommended: keep the modules, re-export from `utilities.py`, remove the
> deprecated functions; decide about `Old_scripts/`) and the notebooks switched to `tuned_weights` after a usable
> tuning. Wait for my agreement before each point.
