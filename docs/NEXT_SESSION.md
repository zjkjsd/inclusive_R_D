# Prompt for the next session

*Naming: parts, steps, pieces, regions and point ids as in `docs/README.md` (documentation reorganized 2026-12-05).*

Last updated: 2026-12-20 (V4 fails, fdwin ruled out, pair-truth check b6-pairs written; the work now runs in a
claude.ai project with threads, see "Where to work"). Earlier prompts are in the git history of this file;
`docs/DECISIONS_LOG.md` keeps the dated record of the decisions. Replace this file when the work moves on.

## Where to work: claude.ai project (recommended) or Claude Code

Since 2026-12-20 the work runs in a claude.ai **project** ("Inclusive R D", repository attached) instead of one
long Claude Code session. Recommendation (2026-12-20): **stay in the project**, for these reasons:
- The loop of this analysis is asynchronous: Claude writes and tests code, the analyst runs it on KEKCC and commits
  "upload results from script ...", then asks for a check. A thread waits for that message at no cost, and the
  analyst can send it from the phone; the app shows a checklist and notifies on replies.
- Option choices go on **decision cards** (one tap; the choice is recorded), which suits "one point at a time,
  show the options, wait for my decision".
- **Project memory** survives every thread: working preferences, the branch, the current state. A new thread starts
  from it plus this file, without copying a prompt.
- **Threads per topic** keep context small and focused (e.g. "V4: find the missing physics", "Part C: K_L check",
  "piece 5 cleanup"); independent topics can run at the same time, and the project chat gives one overview.
- **Project files** (`/mnt/project-files/`) hold things that must outlive a thread but do not belong in git.
What to keep in mind in the project:
- Threads cannot read earlier Claude Code sessions; the repository docs (this file, `PART_B_PLAN.md`,
  `DECISIONS_LOG.md`) stay the authoritative record, so they must be kept current at the end of every step.
- Each thread is given its own default push branch. All Part B work stays on **`claude/tender-meitner-g5nvri`**
  (user, 2026-12-20: "you can push to the branch that this work has been using"); tell a new thread so if it
  asks.
- Each thread runs in a fresh container: `pip install iminuit uproot lightgbm matplotlib scipy pytest uncertainties`
  before the tests; for the b2luigi tests also `pip install --no-deps "b2luigi>=1.3.0"` and
  `pip install parse colorama cachetools webdavclient3 typer shellingham xrootd` (a plain `pip install b2luigi`
  fails on Python 3.13: its tenacity pin pulls an old luigi that does not build).
How to use it: one thread per step of the plan; start a thread with "continue Part B, read docs/NEXT_SESSION.md";
results and questions come back in that thread; ask the coordinator (project chat) for a new thread when the topic
changes. If you go back to Claude Code, this file works unchanged as its opening prompt (copy the block below).

**State when this prompt was written (2026-12-20).** All work is on `claude/tender-meitner-g5nvri` (no PR).
The nominal tuning is the fake-D-tilt one, `BBbkg_weights/bbbar_tuning_kinematic-3d_CC+WC_run1+run2_nominal_fdtilt.json`
(mx p\*_D form, quasi-likelihood). Ladder: V1 PASSED, V2 passed, V3 31 of 40 with every failure documented,
**V4 FAILS**: CC-comb alone and WC-comb alone want N1 0.57 vs 0.80 and r_SL 1.05 vs 1.21 (4-5σ), each predicting the
other region's comb + hadB 13-21 % wrong (v4-run, v4-split-run). The fdwin study (a free fake-D window / sideband
factor per region) does not close it (v4-fdwin-run): the tension is in the comb + hadB model. The user chose to look
for missing physics first (b6-pairs): `scripts/14_BBbkg_pair_truth.py` (MC only) splits comb + hadB by B pair
(mixed / unmixed B⁰, B⁺B⁻, hadB), D vertex and lepton origin, and gives each hypothesis's first-order fingerprint
and the δ it needs to close the V4 gap. Written and tested 2026-12-20; **the analyst runs it next**:

```bash
python3 scripts/14_BBbkg_pair_truth.py
```

and commits `BBbkg_weights/bbbar_pairs_kinematic-3d_run1+run2_nominal_fdtilt*` (csv, json) and
`Notebooks/Plotting/plots/bbbar_tuning/bbbar_pairs_kinematic-3d_run1+run2_nominal_fdtilt.pdf`.

---

> I'm continuing the inclusive tagged R(D+) analysis (Belle II; D⁺ → K⁻π⁺π⁺, signal B⁰ → D⁻τν, not
> FEI-tagged, MC16rd, decay file `Samples/dec/DECAY_BELLE2_rel08.DEC`), Part B (BBbar background model), on branch
> `claude/tender-meitner-g5nvri`. The model, the tuning (`scripts/5_BBbkg_tuning.py`), the σ_c propagation (5b),
> the SR templates (7), the toys (10, 10b), scans (11), V3 (12) and V4 (13) are done; the nominal tuning is
> `..._nominal_fdtilt`. V4 fails (CC-comb and WC-comb want different N1 and r_SL); a free fake-D window factor did
> not explain it. I am running `scripts/14_BBbkg_pair_truth.py` (b6-pairs) to find which charge-correlated physics
> (B⁰ mixing after selection, cascade leptons per charm species, upper-vertex D, B⁺B⁻ share) the model misses.
>
> Read first: `docs/README.md`; `docs/PART_B_PLAN.md` (Summary, section 13 validation ladder, V4 row; section 14);
> `docs/BBBAR_FIT.md` sections 6.4 (V4) and 6.5 (pair truth); `docs/BBBAR_MODEL.md` sections 2.5 (why WC has a
> different mix) and 10; `docs/DECISIONS_LOG.md` entries v4-run, v4-split-run, fdwin, v4-fdwin-run, b6-pairs.
>
> Next: when I say the pair-truth outputs are committed, check them: the shares (does CC above p\*_ℓ ≈ 1.2 GeV come
> mostly from mixed B⁰ pairs or from upper-vertex D?), the fingerprints and `_verdict.csv` (which hypothesis has a
> plausible needed δ, with the share of B⁰ pairs of unknown flavour in mind; first order only, V4's Δ is after the
> target-nuisance refit), and the PDF. Then propose the model change at B6 (a new parameter for the hypothesis that
> passes, with its prior from measurements, checked against PDG / HFLAV) or, if none passes, the per-region comb
> normalization or carrying u. Each option with my decision first.
>
> Tests (all passing 2026-12-20; run each file as its own background task, they take up to ~1 h):
> `scripts/tests/test_bbbar_tuning.py` (~1 h), `test_bbbar_fit.py`, `test_bbbar_toys.py`, `test_bbbar_model.py`,
> `test_bbbar_v4.py`, `test_bbbar_pairs.py` (4, ~40 s), `test_bbbar_diagnostics.py`, `test_bbbar_b2luigi.py`,
> `test_pdg_match.py`, `test_decay_table.py`, `test_bdt_cut_optimization.py`; a fresh container needs
> `pip install iminuit uproot lightgbm matplotlib scipy pytest uncertainties`.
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
