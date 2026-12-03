# Prompt for the next session

*Naming (2026-12-01): Part B steps renumbered (old B0–B9 = new B1–B10; step B1 is the former B0, the decay-table step); the Part B design pieces are now "design topics"; the old plan was split into PLAN_A/B/C. Regions renamed 2026-12-01: SR, CC-comb (former comb CR), WC-tight (former WC with the SR cut), WC-comb (former WC); RS is now CC.*

Last updated: 2026-12-01. Copy the block below into a new Claude Code session in this repository.

**Before starting the new session (analyst):** commit and push the re-exported sample tables
(`csv_output/bbbar_modes_<run>_<ch>_{SR,CC-comb,WC-tight,WC-comb}.csv`, 16 files) to the branch the new
session will use (this session's work is on `claude/tender-meitner-g5nvri`; start the new session from it,
or merge it first). No other file is needed now. Later: the recommended gap MC (for the M3 maps); Belle II
notes (PDFs) only if a point asks for them, uploaded again (they are never committed).
Replace this file when the work moves on; the plans and the review records (`docs/PLAN_B_BBBAR_MODEL.md`,
`docs/B_DESIGN_REVIEW.md`, `docs/B1_PIECE*_REVIEW.md`, `docs/B1_PIECE2_RECORD.md`,
`docs/B1_MODEL_CODE_REVIEW.md`, `docs/B2_COMPOSITION_REVIEW.md`) keep the history. The prompt of 2026-11-27 (start of the model code) is
in the git history of this file.

---

> I'm continuing the inclusive tagged R(D+) analysis (Belle II; D⁺ → K⁻π⁺π⁺, signal B⁰ → D⁻τν, not
> FEI-tagged, MC16rd, decay file `Samples/dec/DECAY_BELLE2_rel08.DEC`), Part B (BBbar background model),
> steps B1 (the decay-table step) and B2 (the composition study). In step B1, pieces 1–3 are DONE. Piece 4 (priors and how the corrections enter
> the model) is decided: all points 4.1–4.8 are AGREED, and the rate corrections of 4.5–4.7 are
> implemented in `scripts/tools/pdg_match.py` and `Samples/dec/pdg_exceptions.json` (166 hand
> corrections). Piece 5 (code layout: separate modules, merged into `utilities.py` at the end) is AGREED.
> **We are coding the piece-4 model (step B1 model code, points M1–M6).** The order and code layout were
> agreed on 2026-11-28: M1 → M2 → M3 (decision, probably deferred) → B2 (composition study) on the mode
> tables → M4 → M5 → M6. **M1** (line lookup and model class per B decay) and **M2** (parameterized
> weights: ε, θ, the D₁ table, r_SL, r_broad+gap, the gap nuisances, the slope a, N₁) are **DONE**
> (2026-11-30, `scripts/tools/bbbar_model.py`, `scripts/mc_truth/model_norms.py` →
> `Samples/dec/bbbar_model_norms.json`). **M3** (gap-shape proxy: one nuisance s_gap with toy ratio maps in
> p\*_ℓ / p\*_D, `scripts/mc_truth/gap_shape_toy.py` → `Samples/dec/bbbar_gap_shape_maps.json`; to be
> replaced by maps from the recommended gap MC the analyst will provide) is **DONE** (2026-12-01).
> **Step B2** (composition study) is **IN PROGRESS** (decisions of 2026-12-01 in
> `docs/B2_COMPOSITION_REVIEW.md`): the regions are now SR (correct charge CC, `lgb_tight`), CC-comb (CC,
> `lgb_comb`: the tuning region, `lgb_comb` → BCS, no `common_cut`), WC-comb (wrong charge, `lgb_comb`) and
> WC-tight (WC, `lgb_tight`; data blind until B9, MC exported like the others). The B2 code is **DONE** on
> the existing 12 sample tables (`bbbar_model.composition`, `distance`, `leverage`,
> `write_composition_tables` → `csv_output/bbbar_composition_{shares,distances,leverage}.csv`). **We are
> waiting for my re-export** of the sample tables: 16 files (WC-tight added) with the columns `dm_region`
> (D_M window / sideband / gap) and `sig_bin` (`sig_prob` < 0.1, 0.1–0.3, ≥ 0.3; one band next to the SR
> is chosen from it later, few slices because of the statistics); rule: keep a selection as a column
> rather than cut on it. All trees (`MC_*_loose`, `MC_*_comb`, the WC trees) were regenerated without BCS:
> every chain is cut → BCS after loading (the SR `lgb_tight` → BCS; the CC-comb export cells apply
> `lgb_comb` → BCS); the tuning script still needs that BCS step (M6). CC-comb, WC-tight and WC-comb
> together are the "BBbar background control regions" (or "combinatorial control regions"). Part A (the SR
> BDT cut) uses no BBbar background control region, because the BBbar MC would bias it; reconsider once the
> BBbar weights are tuned, most likely still no. After the re-export: rerun B2 on the new tables. **Next: M4** (source model of the c and toy generator, 4.2), M5
> (propagation through the linearized tuning into eigen-NPs for the SR prior) and M6 (loader hook and the
> adapter for `5_BBbkg_weights_optuna_minuit.py`; drop the obsolete fakeD factors 0.87 / 1.0 and `common_cut` there).
>
> Read first:
> - `docs/README.md`: the index of the documents, the reading order and the status labels.
> - `docs/PLAN_B_BBBAR_MODEL.md`: the big picture of Part B (steps B1–B10 with status, the model in one
>   page, the share tables, open issues).
> - `docs/B2_COMPOSITION_REVIEW.md`: the B2 decisions of 2026-12-01 and the first results (distance D,
>   transfer leverage), and what waits for the re-export.
> - `docs/B1_MODEL_CODE_REVIEW.md`: the Summary and the table of points (M1–M6, current values); read the
>   detailed section of a point (M1, M2, the SLME reply in 3.2) when a point refers to it.
> - When needed: `docs/B1_PIECE4_REVIEW.md` (piece-4 decisions 4.1–4.8; each dated section opens with a
>   context paragraph), `docs/B1_PIECE3_REVIEW.md` and `docs/B1_PIECE2_REVIEW.md` for the earlier pieces,
>   `docs/B_DESIGN_REVIEW.md` (design of Part B: the reweighting model and its parameter table, workflow,
>   validation); `docs/REFERENCES.md`; `docs/DECAY_FILE_ISSUES_FOR_BELLE2.md`; `docs/NEXT_REPROCESSING.md`
>   (variables for the next ntuple production, including the MCAmbulance and HAMMER inputs of 4.8);
>   `docs/SLME_NONRESONANT_DPILNU_NOTE.md` (the non-resonant D(\*)πℓν question I raised with SLME).
>
> Code and data: `scripts/tools/decay_table.py` (decay-file parser, classification),
> `scripts/tools/pdg_match.py` (PDG comparison and the per-line c; `python3 scripts/tools/pdg_match.py`;
> exception actions include `external`, `sub_decay`, `override`, `tau_ratio`), `scripts/tools/bbbar_model.py`
> (M1 model classes, M2 weights, M3 gap shape, B2 composition), `Samples/dec/pdg_exceptions.json`, `Samples/dec/pdg_bf_B_2026.json`
> (cached PDG values), `Samples/dec/bbbar_model_norms.json` (generator constants, from
> `scripts/mc_truth/model_norms.py`), outputs in `csv_output/` (`b_mode_pdg_table.csv`,
> `b_mode_pdg_review.csv`, `b_mode_pdg_nodes.csv`, `b_mode_isospin_check.csv`, the sample tables
> `bbbar_modes_<run>_<ch>_{CC-comb,WC-comb,SR}.csv` (WC-tight after the re-export), the B2 outputs
> `bbbar_composition_*.csv`, `truth_b_decays_summary.csv`). The BBbar weights of the current tuning are in
> `utilities.py` (`prepare_bbbar_reweighting`, `apply_bbbar_weights`) and
> `5_BBbkg_weights_optuna_minuit.py`. Generator truth of MC16rd B decays:
> `Samples/mc_truth/truth_{mixed,charged}.root`, analysed by `scripts/mc_truth/truth_analysis.py` (needs
> `pip install uproot scipy`). The candidate ntuples are not in the cloud container; code that needs them
> is tested on the mode tables or run by me. Tests: `python3 scripts/tests/test_pdg_match.py` (38),
> `python3 scripts/tests/test_decay_table.py` (15) and `python3 scripts/tests/test_bbbar_model.py` (16;
> about 1 minute).
>
> Points carried forward (piece-4 summary and the model-code record): B4 Fisher run for r_SL,
> r_broad+gap, ε and the comb FF size (and the overlap of the r_SL prior with the drawn σ_c, M1);
> design-topic-7 (validation) closure checks (S042.609, ΛcΛ̄cK, D_sD_sK, the D(\*)πℓν node tension); at
> B10, whether the comb part of B⁰ → D⁻τν follows the fitted R(D⁺) (the D τν correction is
> `bkg_model_only`, never in the SR signal template or the signal fit; SM R(D) is used), sharing NPs with
> the SR templates, the SR to-do list of the piece-4 review, section 12 (point 4.8; HAMMER and MCAmbulance on every
> semileptonic B decay of the event, workspace modifiers), and carrying the global weights into the SR
> (also the M1 (d) scope question: the weights may act on every component of the tuning regions,
> provided the same weights enter the SR templates); the inclusive D-decay composition for Part C / H3.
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
> Start by checking whether I have re-exported the sample tables (16 files in `csv_output/` with the
> `dm_region` and `sig_bin` columns). If yes, rerun B2 on them (`bbbar_model.write_composition_tables`, the
> tests), tell me what changed (before/after) and update `docs/B2_COMPOSITION_REVIEW.md`. Then give an
> overview of M4 (source model of the c and toy generator, 4.2) and of what remains of step B1 (M5, M6):
> propose how to do M4, with the facts that decide it, and wait for my agreement before the first point.
