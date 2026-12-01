# Documentation index

*Naming (2026-12-01): Part B steps renumbered (old B0–B9 = new B1–B10; step B1 is the former B0, the decay-table step); the Part B design pieces are now "design topics"; the old plan was split into PLAN_A/B/C. Regions renamed 2026-12-01: SR, CC-comb (former comb CR), WC-tight (former WC with the SR cut), WC-comb (former WC); RS is now CC.*

This folder documents the inclusive tagged R(D+) analysis of Belle II (signal B⁰ → D⁻τν with
D⁺ → K⁻π⁺π⁺, not FEI-tagged, MC16rd). Created 2026-12-01, when the former working document
`docs/BDT_OPTIMIZATION_AND_BBBAR_PLAN.md` (last updated 2026-11-27) was split into three plans
(Parts A, B, C) and review files.

**How to read the documents.** Each *plan* (PLAN_A/B/C) gives the big picture of one part: why, what,
setup, status and decisions, with links. Each *review* file holds the details of one step or piece: a
summary first, then the big-picture tables, a table of all points with their status, and the dated
details last. Read a plan first and open a review only for the point you need.

## Reading order

1. `README.md` (repository root): what the repository contains and how to run it.
2. `docs/ANALYSIS_CONTEXT.md`: the physics: categories, fit model, control regions, guardrails.
3. The plans: `docs/PLAN_A_SR_BDT_CUT.md`, then `docs/PLAN_B_BBBAR_MODEL.md`, then
   `docs/PLAN_C_KL_CHECK.md`.
4. The reviews of the part you work on (below), in step order.

## Documents

| Document | What it is |
|---|---|
| `ANALYSIS_CONTEXT.md` | Physics context: MC categories, fit model and variables, control regions, open issues, editing guardrails |
| `PLAN_A_SR_BDT_CUT.md` | Part A (DONE): the signal-region BDT cut optimization in one self-contained file: method, results, decisions, leftovers |
| `PLAN_B_BBBAR_MODEL.md` | Part B plan: the regions (SR, CC-comb, WC-comb, WC-tight) and the BBbar background model: goal, samples, composition, the model in one page, steps B1–B10 with status, open issues |
| `B_DESIGN_REVIEW.md` | Part B design: target of the CC-comb cut, inputs, wrong-charge sample, the reweighting model, workflow, validation (design topics 1–7), variables that may be needed later, key cuts |
| `B1_PIECE1_REVIEW.md` | Step B1, piece 1: decay-file parser and generator classification (exclusive vs PYTHIA), scouting of 2026-11-12 |
| `B1_PIECE2_REVIEW.md` | Step B1, piece 2: comparison of the decay file with PDG; the per-line correction c ± σ_c; decisions and rules |
| `B1_PIECE2_RECORD.md` | Step B1, piece 2: dated record of the facts, options and reasons behind each piece-2 decision |
| `B1_PIECE2_CASES.md` | Step B1, piece 2: generated list of PDG final states whose comparison needs a look (written by `scripts/tools/pdg_review_cases.py`; do not edit by hand) |
| `B1_PIECE3_REVIEW.md` | Step B1, piece 3: B decays without a measurement (classes N₁, N₂, r_s; generator truth) |
| `B1_PIECE4_REVIEW.md` | Step B1, piece 4: priors and how the corrections enter the model (points 4.1–4.8) |
| `B1_MODEL_CODE_REVIEW.md` | Step B1 model code (points M1–M6) and piece 5 (code layout): coding the model of piece 4 |
| `B2_COMPOSITION_REVIEW.md` | Step B2: composition study (region names, columns instead of cuts, distance D, the band next to the SR; decisions of 2026-12-01) |
| `PLAN_C_KL_CHECK.md` | Part C plan: the global K_L check (steps C1–C3), brief |
| `C_KL_CHECK_REVIEW.md` | Part C details: sources, why q² < 3 alone is not enough, steps, limitations |
| `REFERENCES.md` | Register of the critical references behind the Part B decisions (Belle II notes, papers, PDG) |
| `DECAY_FILE_ISSUES_FOR_BELLE2.md` | Problems found in the Belle II decay file, written up for the collaboration |
| `SLME_NONRESONANT_DPILNU_NOTE.md` | Note for the SL/ME working group on non-resonant B → D(\*)πℓν, with the reply |
| `NEXT_REPROCESSING.md` | Variables to add to the ntuples at the next reprocessing |
| `NEXT_SESSION.md` | Prompt to start the next working session (where the work stands, working rules) |

## Terms used everywhere

| Term | Meaning |
|---|---|
| SR | signal region: correct charge, `lgb_tight` (defined in Part A) |
| CR | control region (generic) |
| CC / WC | correct-charge reconstruction (the regular one: D and ℓ of opposite charge, as for signal; formerly "RS", right sign) / wrong-charge (same-sign) reconstruction |
| CC-comb | correct charge, `lgb_comb` (later the tuned comb cut of step B7): the tuning region, rich in comb + hadB (former "comb CR") |
| WC-comb | wrong charge, `lgb_comb` (former "WC", "WC with the comb cut") |
| WC-tight | wrong charge, `lgb_tight` (former "WC with the SR cut"); data blind until step B9 |
| comb | `bkg_combinatorial`: true D and true ℓ from different B mesons of the same BB̄ event |
| hadB | `bkg_hadronicB_secondaryL`: true D and true ℓ from one hadronic B decay, the ℓ from a secondary charm decay |
| exclusive / PYTHIA | a B decay generated from an explicit decay-file line / by PYTHIA |
| c | correction of one exclusive decay-file line, c = BF_PDG / BF_MC, with uncertainty σ_c |
| N₁, N₂ | scale factors of the unmeasured hadronic B decays with one charm quark / with a cc̄ pair |

## Naming of steps and pieces

- **Parts:** A (SR BDT cut, DONE), B (BBbar background model), C (global K_L check).
- **Part B steps B1–B10.** Step B1 is the decay-table step (the former "B0"); it has five pieces:
  1 parser, 2 PDG comparison, 3 unmeasured modes, 4 priors and how corrections enter, 5 code layout; its
  coding is the "B1 model code" (M1–M6). B2 is the composition study, B10 the hand-over to the SR.
- **Design topics 1–7** (the former "design pieces" of Part B) are in `B_DESIGN_REVIEW.md`; they are not
  the pieces of step B1.
- **Part C steps** C1–C3 (also called K1–K3) are unchanged.
- "B0" in the documents now always means the neutral B meson (B⁰, the B0 block of the decay file, branch
  names such as `B0_mcPDG`), never a step.

## Status labels

| Label | Meaning |
|---|---|
| **DONE** | implemented and run |
| **AGREED** | discussed and agreed, not implemented yet |
| **STATED** | an input or fact provided by the analyst |
| **PROPOSED** | suggested, not yet discussed point by point |
| **OPEN** | still to be settled |
