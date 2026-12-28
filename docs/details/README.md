# Index of the technical documentation

> **New here?** Start with the short pages: [../README.md](../README.md). This folder holds the complete technical versions, for looking things up.

Last updated: 2026-12-28 (moved to `docs/details/`; short pages with the same names in `docs/`; docs-short).

**How to read.** This folder documents the inclusive tagged R(D+) analysis of Belle II: signal B⁰ → D⁻τν with
D⁺ → K⁻π⁺π⁺, the other B not reconstructed (rest of event only), MC16rd. Every topic is written once, in one
file; other files link to it as "FILE, section N" instead of repeating it. This index gives the reading order,
one line per document, the general terms (the only copy; the other files link here), the naming of parts,
steps, pieces and point ids, and the status labels.

## Summary

- The analysis has three parts: **A** chooses the signal-region (SR) BDT cut (DONE); **B** builds and fits a
  model of the BBbar background (comb + hadB), steps B1-B10; **C** checks the K_L modeling globally (C1-C3).
- Each part has one *plan* file (why, steps, status, next actions). Part B also has three *reference* files
  (what the model is; how the decay table and the PDG comparison give the per-line corrections c; how the model
  is fitted). The dated record of every decision (facts, options, reasons) is in one file, `DECISIONS_LOG.md`.
- **Where a change is written:** the short page when the physics, the result or the next step changes; the file here when methods, numbers or code change; every decision in `DECISIONS_LOG.md`.
- Start with `ANALYSIS_CONTEXT.md` for the physics, then the plan of the part you work on, then a reference
  file for the topic you need. Open `DECISIONS_LOG.md` only to see why something was decided.

## Reading order

1. `README.md` (repository root): what the repository contains and how to run it.
2. `docs/details/ANALYSIS_CONTEXT.md`: the physics: analysis flow, MC categories, fit model, corrections, control
   regions, editing conventions.
3. The plans: `docs/details/PART_A_SR_CUT.md` (done), `docs/details/PART_B_PLAN.md`, `docs/details/PART_C_KL.md`.
4. For Part B, the reference files by topic: `docs/details/BBBAR_MODEL.md`, `docs/details/DECAY_TABLE_AND_PDG.md`,
   `docs/details/BBBAR_FIT.md`.
5. When needed: `docs/details/DECISIONS_LOG.md` (why and when each decision was made) and the special files below.
6. To start a working session: `docs/NEXT_SESSION.md`.

## Documents

| Document | What it is |
|---|---|
| `ANALYSIS_CONTEXT.md` | Physics context: analysis flow, MC event categories, fit model, order of corrections, control regions, repository map, editing conventions |
| `PART_A_SR_CUT.md` | Part A (DONE): the SR BDT cut optimization in one file: method, results, decisions, leftovers |
| `PART_B_PLAN.md` | Part B plan: goal, steps B1-B10 with status, validation ladder, next actions, open issues, files by step |
| `BBBAR_MODEL.md` | Part B reference: what the BBbar model is: scope, regions, composition, model classes, per-line corrections c as weights, every parameter with its prior and evidence, truth inputs, code |
| `DECAY_TABLE_AND_PDG.md` | Part B reference (step B1, pieces 1-2): the decay file, exclusive vs PYTHIA, the matching rules with PDG, every kind of c with an example, the exceptions file, semileptonic and LHCb-based c, outputs, how to rerun |
| `BBBAR_FIT.md` | Part B reference: the tuning fit in the control regions (likelihood, minimizer, checks, outputs), the σ_c source model and its propagation into SR eigen-NPs, the first fit on data, the Fisher design tool |
| `DECISIONS_LOG.md` | Dated record of every decision of Parts B and C, one entry per point id (`### <id>: ...`): facts, options, decision, reason, where the current state is written |
| `PART_C_KL.md` | Part C: the global K_L check (steps C1-C3), plan and reference in one file |
| `REFERENCES.md` | Register of the critical references behind the Part B decisions (Belle II notes, papers, PDG, generator) |
| `DECAY_FILE_ISSUES_FOR_BELLE2.md` | Problems found in the Belle II decay file, written up for the collaboration |
| `SLME_NONRESONANT_DPILNU_NOTE.md` | Note for the SL/ME working group on non-resonant B → D(\*)πℓν, with the reply |
| `REPROCESSING_ADDITIONS.md` | Additions to `3_Reconstruction_2611.py`: electron momentum cut, photon efficiency mask, D\*\* daughter, generated decay as text (all in the script) |
| `NEXT_REPROCESSING.md` | The full reprocessing with `light-2611-makemake`: what to settle first, new variables, changes of the selection, samples, submission, what to redo afterwards |
| `GAP_MC.md` | Gap mode signal MC (B → D\*\*ℓν and D\*\*τν with D\*\* → D(\*)ππ, D(\*)η): samples, run steps, plan for the SR fit |
| `../NEXT_SESSION.md` | Where the work stands, working rules, next steps (only in `docs/`) |
| `recommendation_2611.txt` | Output of `b2help-recommendation` for the new release |
| `B1_PIECE2_CASES.md` | Generated list of the PDG final states whose comparison with the decay file needs a look (written by `scripts/tools/pdg_review_cases.py`; do not edit by hand; `DECAY_TABLE_AND_PDG.md`, section 6.8) |

## Terms used everywhere

General terms, used with one meaning in every file. Terms of one topic are defined in that topic's file:
model terms in `BBBAR_MODEL.md`, section 2.1; decay-table terms in `DECAY_TABLE_AND_PDG.md`, section 1; fit terms
in `BBBAR_FIT.md`, section 1.2. MC event categories: `ANALYSIS_CONTEXT.md`, section 2.

| Term | Meaning |
|---|---|
| SR | signal region: correct charge, `lgb_tight` → BCS → D_M signal window (cut from Part A); its data are never unblinded in this work (user, 2026-12-06) |
| CR | control region (generic) |
| CC / WC | correct-charge reconstruction (the regular one: D and ℓ of opposite charge, as for signal; formerly "RS", right sign) / wrong-charge (same-sign) reconstruction |
| CC-comb | correct charge, the B7 cut since 2026-12-22 (`BBBAR_MODEL.md`, 2.3; b7-cut), before that `lgb_comb`: the tuning region, rich in comb + hadB (former "comb CR") |
| WC-comb | wrong charge, same cut as CC-comb (former "WC"); also used in the tuning |
| WC-tight | wrong charge, `lgb_tight` (former "WC with the SR cut"); data opened in step B9, 2026-12-26 (V5 passed) |
| BBbar background control regions | CC-comb, WC-comb and WC-tight together (definitions and cuts: `BBBAR_MODEL.md`, sections 2.2-2.3) |
| comb | `bkg_combinatorial`: true D and true ℓ from *different* B mesons of the same BB̄ event |
| hadB | `bkg_hadronicB_secondaryL`: true D and true ℓ from *one* hadronic B decay, the ℓ from a secondary charm decay |
| BBbar background | comb + hadB, the target of the Part B model |
| TDTl | true D and true lepton; category `bkg_other_TDTl`: such candidates in no other category |
| BF | branching fraction |
| decay file | `Samples/dec/DECAY_BELLE2_rel08.DEC`, the EvtGen decay file of the MC16rd generic production; line numbers refer to it |
| exclusive / PYTHIA decay | a B decay generated from an explicit decay-file line with its own BF / by PYTHIA from the inclusive quark-level lines |
| c, σ_c | correction of one exclusive decay-file line, c = BF_PDG / BF_MC, with absolute uncertainty σ_c; c = 1 means no correction (kinds of c: `DECAY_TABLE_AND_PDG.md`, section 5) |
| N₁, N₂ | scale factors of the unmeasured hadronic B decays with one charm quark / with a cc̄ pair (`BBBAR_MODEL.md`, sections 6.3, 6.5) |
| BCS | best-candidate selection: one candidate per event, minimum `B_D_ReChi2` |
| ROE | rest of event: tracks and clusters not used by the candidate |
| D_M window / sidebands | `1.855 < D_M < 1.885` GeV / `D_M < 1.85 or 1.9 < D_M` |
| Asimov fit | fit to the MC expectation itself, without fluctuations; gives the expected σ |
| f₊₋ / f₀₀ | ratio of B⁺B⁻ to B⁰B̄⁰ production at the Υ(4S) |
| SLME (SL/ME) | Belle II semileptonic and missing-energy working group |
| analyst / here | the analyst runs everything that reads data or MC ntuples (Belle II rule); "here" = the coding sessions, which never read ntuples (toys and committed truth or CSV tables are allowed) |

## Naming of parts, steps, pieces and point ids

- **Parts:** A (SR BDT cut, DONE), B (BBbar background control regions and model), C (global K_L check).
- **Part B steps B1-B10** (`PART_B_PLAN.md`). Step B1 is the decay-table and model-code step (the former "B0");
  B2 is the composition study, B10 the hand-over to the SR.
- **Pieces of step B1:** 1 parser and exclusive/PYTHIA classification, 2 PDG comparison, 3 unmeasured modes,
  4 priors and how the corrections enter, 5 code layout. The coding of the model is points **M1-M6** (M1
  classes, M2 weights, M3 gap shape, M4 σ_c source model, M5 propagation, M6 tuning).
- **Design topics 1-7** (the former "design pieces" of Part B) are the design-time decisions; they are not the
  pieces of step B1.
- **Point ids** label the entries of `DECISIONS_LOG.md` (`### <id>: <title> (<status>, <date>)`): piece numbers
  give the ids of their points (1.13, 3.3, 4.6, ...), piece 2 also uses G3, P2, E12, ...; the model code M1-a,
  M4.2, M6.7, ...; step B2 B2.1-B2.9; the design topics "design topic n" and items I1-I13; Part C C1 (K1), ....
  The reference files cite them as "DECISIONS_LOG.md, <id>"; the log's "How to read" explains id clashes (for
  example piece-2 M1-M4 against the model-code M1-M6).
- **Part C steps** C1-C3 (also called K1-K3).
- "B0" always means the neutral B meson (B⁰, the B0 block of the decay file, branch names such as `B0_mcPDG`),
  never a step.

## Status labels

| Label | Meaning |
|---|---|
| **DONE** | implemented and run |
| **AGREED** | discussed and agreed, not implemented yet |
| **STATED** | an input or fact provided by the analyst |
| **PROPOSED** | suggested, not yet discussed point by point |
| **OPEN** | still to be settled |

Progress words such as IMPLEMENTED, next, to do, not started are not labels; `PART_B_PLAN.md` explains them.

## Reorganized 2026-12-05

The documentation was reorganized by topic on 2026-12-05 (`DECISIONS_LOG.md`, Reorg-2026-12-05). The files
below were replaced; git history keeps them. Their content is now in:

| Old file | New home |
|---|---|
| `PLAN_A_SR_BDT_CUT.md` | renamed `PART_A_SR_CUT.md` |
| `PLAN_B_BBBAR_MODEL.md` | `PART_B_PLAN.md` (steps, status, next actions); `BBBAR_MODEL.md` (samples, composition, the model and its parameters); history: `DECISIONS_LOG.md`, PLAN_B history |
| `B_DESIGN_REVIEW.md` | `BBBAR_MODEL.md`, section 1 (definition, scope, design principles); `PART_B_PLAN.md` (steps, validation ladder); `BBBAR_FIT.md` (workflow, Fisher tool); record: `DECISIONS_LOG.md`, section 1 |
| `B1_PIECE1_REVIEW.md` | `DECAY_TABLE_AND_PDG.md`, sections 2-3; record: `DECISIONS_LOG.md`, section 2 |
| `B1_PIECE2_REVIEW.md`, `B1_PIECE2_RECORD.md` | `DECAY_TABLE_AND_PDG.md`, sections 4-13; record: `DECISIONS_LOG.md`, section 3 |
| `B1_PIECE3_REVIEW.md` | `BBBAR_MODEL.md`, sections 4 and 6 (N₁, N₂, r_s); `DECAY_TABLE_AND_PDG.md`, section 8 (LHCb-based c); record: `DECISIONS_LOG.md`, section 4 |
| `B1_PIECE4_REVIEW.md` | `BBBAR_MODEL.md`, sections 5-6 (c as weights, priors); `DECAY_TABLE_AND_PDG.md`, section 7 (semileptonic and τ lines); `BBBAR_FIT.md`, section 8 (σ_c source model); record: `DECISIONS_LOG.md`, section 5 |
| `B1_MODEL_CODE_REVIEW.md` | M1-M3: `BBBAR_MODEL.md`, sections 4, 6, 8; M4-M6: `BBBAR_FIT.md`; record: `DECISIONS_LOG.md`, sections 6-9 |
| `B2_COMPOSITION_REVIEW.md` | `BBBAR_MODEL.md`, sections 2-3; `PART_B_PLAN.md`, section 4; record: `DECISIONS_LOG.md`, B2.1-B2.9 |
| `PLAN_C_KL_CHECK.md`, `C_KL_CHECK_REVIEW.md` | `PART_C_KL.md`; record: `DECISIONS_LOG.md`, section 11 |
