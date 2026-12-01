# Part C: global K_L check (brief plan)

*Naming (2026-12-01): Part B steps renumbered (old B0–B9 = new B1–B10; step B1 is the former B0, the decay-table step); the Part B design pieces are now "design topics"; the old plan was split into PLAN_A/B/C.*

**Status: AGREED as a separate track; not started.** Details, options and reasoning:
`docs/C_KL_CHECK_REVIEW.md`.

This file is Part C of the former working document `docs/BDT_OPTIMIZATION_AND_BBBAR_PLAN.md` (last updated
2026-11-27), split out on 2026-12-01. Status labels (DONE, AGREED, STATED, PROPOSED, OPEN) are explained in
the review file.

## Why a global K_L check

- A K_L usually escapes the detector. Its missing energy adds missing mass (M²miss), so a Dℓν event with a
  tag-side K_L moves toward the signal Dτν. A K_L mismodeling would therefore matter for the signal-region
  (SR) fit itself.
- K_L come from D decays, from fragmentation and from B decays, so **every** component is affected:
  signal, normalization, fakeD, continuum, comb, hadB, fakeL and fakeTracks (terms as in
  `docs/PLAN_A_SR_BDT_CUT.md`).
- So K_L is a global question, **not a parameter of the comb model** of Part B (Part B design topic 1, "What a model and its parameters are", AGREED; `docs/B_DESIGN_REVIEW.md`, section 6 'The reweighting model').

## Purpose

Find out cheaply whether a plausible K_L mismodeling moves R(D). Only if it does, measure it in data and
turn it into a global MC correction or a systematic.

## Sources and samples (setup)

| Source of K_L | On-resonance (all components) | Off-resonance |
|---|---|---|
| D decays (c → s, D → K_L X); probably the largest | yes | yes (cc̄ events) |
| strange-quark production in fragmentation | yes | yes |
| detector response to a K_L (partial calorimeter deposits entering the ROE) | yes | yes |
| B-decay specific: b → cc̄s strangeness, B → D K⁰ X, kaon content of PYTHIA B decays | yes | no |

There is no direct K_L observable in the current ntuples, and in q² < 3 alone a K_L excess looks like
D\*/D\*\* feed-down. Three samples with different mixtures separate the two:

| Sample | K_L sources | Signal side |
|---|---|---|
| off-resonance | D decays, fragmentation, detector; no B decays | no D\*/D\*\* feed-down |
| q² < 3 | generic tag-side B (all sources) | mostly Dℓν |
| D\* veto region | the same tag side | mostly D\*ℓν |

## Steps

| Step | What | Purpose | Inputs | Status |
|---|---|---|---|---|
| C1 (K1) | K_L sensitivity | does a plausible K_L mismodeling (reweight by (1 + ε)^`nMC_K_L`, ε = 10–20 %) move the Asimov R(D)? | MC only | AGREED, not started; run before B6 |
| C2 (K2) | K_L data fit | one K_L factor vs one D\*/D\*\* feed-down factor; global vs B-specific | MC + data (off-resonance, q² < 3, D\* veto) | AGREED, only if C1 says it matters |
| C3 (K3) | K_L output | a global MC correction (next to PID) or a systematic on all templates | — | AGREED; feeds B6, B8 and the SR fit |

If C1 shows a small effect, it becomes a systematic and Part C stops there.

## Connections

- **Part B** (`docs/PLAN_B_BBBAR_MODEL.md`): the comb model has no K_L parameter. C1 runs before the comb
  model is fitted to data (step B6, pre-tuning), so those fits don't absorb a K_L effect. A C3 correction is
  a fixed input to the comb tuning (steps B6 and B8), like PID. Steps B1–B4 and C1 can run in parallel.
- **Part A** (`docs/PLAN_A_SR_BDT_CUT.md`): with a correction, the D_M-sideband and off-resonance
  measurements are redone (Part A leftover A-6).
- **SR fit:** the correction or the systematic applies to every template.
- **The q² < 3 overshoot of MC at M²miss > 0:** C2 tells how much of it is K_L rather than D\*/D\*\*.
- **New ntuple variables** (K_L ancestry, momentum and angle, calorimeter cluster) only if C1 shows that
  K_L matters; listed in `docs/NEXT_REPROCESSING.md`.
- **Carried from Part B:** the inclusive D-decay composition (D⁺ → K⁻X, D⁰ → K⁰X; raised 2026-11-23 in
  `docs/B1_PIECE4_REVIEW.md`), a cached PDG table of D decays for C1 (point M4 of `docs/B1_PIECE2_REVIEW.md`),
  and the check of where the `nMC_K_L` branch comes from. Pointers: `docs/C_KL_CHECK_REVIEW.md`, 'Related notes
  from other documents'.

## Files

| File | Role | Status |
|---|---|---|
| K_L notebook | Part C | PROPOSED |
| `nMC_K_L` kept at load time (the module's list of kept columns; `utilities.analysis_variables`) | input of C1 | already in the ntuples |
| `docs/NEXT_REPROCESSING.md` | K_L variables to add if C1 shows that K_L matters | DONE; keep updated |
| `docs/C_KL_CHECK_REVIEW.md` | details of Part C | — |
