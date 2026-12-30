# Where the work stands, and how we work

*Last updated: 2026-12-30. Read [README](README.md) first for the overview. This page is kept short: replace it when the work moves on. Earlier versions are in the git history,
and every decision with its date is in [details/DECISIONS_LOG](details/DECISIONS_LOG.md).*

## 1. State

| Topic | State | Next |
|---|---|---|
| Part A, signal region | done on the present ntuples | repeat with the new ones |
| Part B, BB̄ model | final (22 parameters); blind test in WC-tight passed | repeat with the new ones |
| Final fit | works on the MC expectation: R(D⁺) ± 22 %, R(D\*) ± 25 % | **analyst:** run script 15 once more (new step 2 without the ΔM split, test of linked backgrounds; log: b10-nosplit, b10-linked-test). Then **paused** until the new ntuples exist (b10-pause) |
| Part C, K_L | a 20-30 % error would matter; the data say +1 ± 4 % on average; ±10 % as uncertainty for now | **paused** until the new ntuples exist; then K_S and the K_L sources ([PART_C_KL](PART_C_KL.md), section 4) |
| Reprocessing | independent review and local test of the script done, fine | **analyst:** one small grid project of each kind (`submit_grid_2611.py test --submit`) ([NEXT_REPROCESSING](NEXT_REPROCESSING.md), section 5) |
| Gap modes | semileptonic samples ready | processed with everything else; ask for the τ samples |

**Priorities** (user, 2026-12-26): Part C, then gap modes, then D\*\* mass shapes (MCAmbulance), then form factors (HAMMER).

**Do not ask for on the present ntuples:** the data of the D\* veto region, and a new cut scan (script 9). Both come with the new ntuples.

**Names of the current files:** tag `kinematic-3d_CC+WC_run1+run2_nominal_b7_pid2_trim_fdtilt` in `BBbkg_weights/`; settings in `scripts/tools/bbbar_settings.json`.

## 2. Rules that never change

- **The analyst runs data and MC. Ntuples are never given to agents.** Code is written and tested here with toys and with committed tables, then the analyst runs it and commits the output.
- **Data of the signal region are never looked at.** Data of the D\* veto region only after an explicit go-ahead by the user.
- **Belle II internal documents are never committed.** The repository is public.
- All work goes to the branch `claude/tender-meitner-g5nvri`. Pull before pushing, because several threads use it.

## 3. How the user wants to work

- Plain words first and short messages. Details on request.
- One point at a time: the problem, the facts with their source, the options with a recommendation. Then wait for the decision.
- After a decision: a dated entry in the log, then the current state in the page of the topic (short page, and `details/` if numbers or methods change).
- **Pages in `docs/` stay short and pedagogical** (user, 2026-12-28): the physics and the goal first, few numbers, no run history. History and technical detail go to `details/`.
- Few model parameters, each with a physics reason.
- Report anything abnormal instead of repairing it silently. Read the reconstruction script and the notebooks before calling a number abnormal.
- Check numbers at their source (decay file, PDG, papers, basf2 code), not from memory.
- New decay-file problems go to [details/DECAY_FILE_ISSUES_FOR_BELLE2](details/DECAY_FILE_ISSUES_FOR_BELLE2.md), papers that decided something to [details/REFERENCES](details/REFERENCES.md).
- Commands with `python3`; say which ones can run in parallel. PDF files in US Letter.
- In histograms, merge bins until the statistical error is at most 20 %, and draw no conclusion from bins above that (log: MERGE-20).
- Do not change the user's existing scripts in a big way: write a new file next to the old one.

## 4. Practical notes for a new container

```bash
pip install iminuit uproot lightgbm matplotlib scipy pytest uncertainties pyhf cabinetry
pip install --no-deps "b2luigi>=1.3.0"      # only for the b2luigi tests, with the next line
pip install parse colorama cachetools webdavclient3 typer shellingham xrootd luigi
```

- Tests are in `scripts/tests/`. Run one file at a time in the background: `test_bbbar_tuning.py` takes about an hour, most others seconds to minutes.
- `pip install pdg` gives the PDG 2026 database offline.
- New folders with files to commit may need a line in `.gitignore`, which ignores everything by default.
- After a change in `rd_fit.py` or `bbbar_templates.py`, run `test_rd_fit.py` and `test_kl_sensitivity.py`.
