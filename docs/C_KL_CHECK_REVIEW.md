# Part C review: global K_L check

*Naming (2026-12-01): Part B steps renumbered (old B0–B9 = new B1–B10; step B1 is the former B0, the decay-table step); the Part B design pieces are now "design topics"; the old plan was split into PLAN_A/B/C. Regions renamed 2026-12-01: SR, CC-comb (former comb CR), WC-tight (former WC with the SR cut), WC-comb (former WC); RS is now CC.*

**Main goal.** Decide whether the MC models K_L well enough for R(D), and if not, correct it globally
(for all MC components) rather than inside the comb model of Part B.

Brief plan: `docs/PLAN_C_KL_CHECK.md`. This file holds the details of the old plan's sections C.1–C.6 and the
Part C reasoning (former `docs/BDT_OPTIMIZATION_AND_BBBAR_PLAN.md`, last updated 2026-11-27).

**How to read this file.** The Summary and the two tables give the picture. The issue table lists the steps
and the known limitations, each with a link to its detailed section. The details come last.

**Status labels**

| Label | Meaning |
|---|---|
| **DONE** | implemented and run |
| **AGREED** | discussed and agreed, not implemented yet |
| **STATED** | an input or fact provided by the analyst |
| **PROPOSED** | suggested, not yet discussed point by point |
| **OPEN** | still to be settled |

**Terms.** K_L: the long-lived neutral kaon; it usually leaves the detector unseen. ROE: rest of event,
everything not used in the signal-side D ℓ candidate; the tag side (B_tag) is built from it. M²miss: missing mass squared, one of
the two SR fit variables. SR: signal region; CR: control region. Comb: combinatorial background (true D and
true ℓ from different B mesons); hadB: `bkg_hadronicB_secondaryL` (secondary lepton from a hadronic B decay).
Off-resonance: data taken below the Υ(4S), with only qq̄ events. D\* veto region: 0.135 < ΔM_D\* < 0.145, dominated
by D\*ℓν (`docs/ANALYSIS_CONTEXT.md`). Feed-down: D\*ℓν / D\*\*ℓν events that look like Dℓν because the slow pion or photon is lost.

## Summary

- **K_L is a global question, not a comb parameter** (AGREED; Part B design topic 1 moved K_L to Part C).
  K_L come from D decays, fragmentation and B decays and affect every component through the ROE and M²miss.
- K_L sources differ between on- and off-resonance: only B-decay-specific sources are missing
  off-resonance. D decays (c → s) are probably the largest source.
- q² < 3 alone can't separate a K_L excess from D\*/D\*\* feed-down; off-resonance, q² < 3 and the D\* veto
  region together can (AGREED).
- **K1 (sensitivity, MC only) first** (AGREED): reweight by (1 + ε)^`nMC_K_L`, ε = 10–20 %, and look at the
  shift of the Asimov R(D). Small → a systematic, stop. Not started.
- K2 (data fit, one K_L factor + one feed-down factor) only if K1 says it matters (AGREED). Not started.
- K3 (output): a global MC correction next to PID, or a systematic on all templates (AGREED). Not started.
- **New K_L ntuple variables only if K1 shows that K_L matters** (STATED).

## Big-picture tables

**Where K_L come from, and which sample sees them**

| Source | On-resonance (all components) | Off-resonance |
|---|---|---|
| D decays (c → s, D → K_L X) | yes | yes (cc̄ events) |
| strange-quark production in fragmentation | yes | yes |
| detector response to a K_L (partial calorimeter deposits entering the ROE) | yes | yes |
| B-decay specific: b → cc̄s strangeness, B → D K⁰ X, kaon content of PYTHIA B decays | yes | no |

**Samples with different mixtures**

| Sample | K_L sources | Signal side |
|---|---|---|
| off-resonance | D decays, fragmentation, detector; no B decays | no D\*/D\*\* feed-down |
| q² < 3 | generic tag-side B (all sources) | mostly Dℓν |
| D\* veto region | the same tag side | mostly D\*ℓν |

## Points and issues

| # | Point | Status | Decision | Details |
|---|---|---|---|---|
| K1 | Sensitivity (MC only) = step C1 | AGREED; not started | reweight by (1 + ε)^`nMC_K_L`, ε = 10–20 %; compare M²miss shapes and the Asimov R(D) shift; small → systematic, stop | [Steps](#c4-steps) |
| K2 | Data fit = step C2 | AGREED; only if K1 says it matters | joint fit of off-resonance, q² < 3, D\* veto with one K_L and one feed-down factor | [Steps](#c4-steps) |
| K3 | Output = step C3 | AGREED | global MC correction (next to PID) or systematic on all templates | [Steps](#c4-steps) |
| L1 | Reweighting changes the number of K_L, not the detector response | known limitation | detector side probed only through its overall effect off-resonance | [Limitations](#c6-limitations-and-ntuple-variables) |
| L2 | `nMC_K_L` counts all K_L in the event, regardless of acceptance | STATED | enough for K1 | [Limitations](#c6-limitations-and-ntuple-variables) |
| L3 | Extra K_L variables in the reconstruction | STATED | only if K1 shows that K_L matters; then all in a single ntuple production | [Limitations](#c6-limitations-and-ntuple-variables) |
| L4 | Truth E or p of the K_L alone | known limitation | adds little | [Limitations](#c6-limitations-and-ntuple-variables) |
| L5 | Origin of the `nMC_K_L` branch | OPEN (to check) | in `2_Reconstruction.py` it appears only in commented-out lines; confirm where it comes from, and keep it | [Related notes](#related-notes-from-other-documents) |

---

## Details

### C.1 Why global

- K_L come from D decays, from fragmentation and from B decays. So every component is affected: signal,
  normalization, fakeD, continuum, combinatorial, hadronicB_secondaryL, fakeL and fakeTracks.
- An escaping K_L adds missing mass. A Dℓν event with a tag-side K_L, for example, moves to higher M²miss,
  toward Dτν. A K_L problem would therefore matter for the SR fit itself.
- So K_L is not a parameter of the comb model. (Part B design topic 1, "What a model and its parameters
  are", AGREED: global effects are corrected globally; K_L moved to Part C. See `docs/B_DESIGN_REVIEW.md`,
  section 6 'The reweighting model'.)

### C.2 Sources, and which sample sees them

The table is in [Big-picture tables](#big-picture-tables). Most kaons in B decays come from c → s, so the
first row (D decays) is probably the largest source. A K_L effect seen on-resonance but not off-resonance
would point to the last row (B-decay specific).

### C.3 Why q² < 3 alone isn't enough

- In q² < 3, Dτν is forbidden (q² < m_τ²). There, MC overshoots data at M²miss > 0 (August slides), which is
  attributed to D\*ℓν / D\*\*ℓν.
- Too many K_L in MC would give the same symptom. Without a direct K_L observable
  (`B0_nROE_NeutralHadrons_my_mask` was dropped as mismodeled), that sample alone can't separate the two
  explanations.
- Combining samples with different mixtures can (second table in [Big-picture tables](#big-picture-tables)).

### C.4 Steps

**K1. Sensitivity (MC only).** Step C1 of the plan; to run before step B6 (pre-tuning of the comb model).

- Reweight every MC event by (1 + ε)^`nMC_K_L`, with ε = 10–20 %. A plausible size comes from comparing the
  generator's inclusive D → K⁰ X rates with the PDG values.
- Compare the M²miss shapes in the SR, q² < 3, the D\* veto region and off-resonance, and the shift of the
  Asimov R(D).
- If the shift is small compared with the other systematics, assign it as a systematic and stop. Otherwise
  go to K2.

**K2. Data.** Step C2; only if C1 says it matters.

- Fit off-resonance, q² < 3 and the D\* veto region together, with one K_L factor and one D\*/D\*\* feed-down
  factor.
- The same K_L factor everywhere means a global effect. A difference between on- and off-resonance means it
  is specific to B decays.

**K3. Output.** Step C3; feeds steps B6 and B8 and the SR fit. One of:

- a global MC correction, registered next to PID in the MC corrections and applied to all components
  wherever MC is loaded;
- a systematic variation on all templates.

### C.5 Connections to the other parts

- **Part B:** the comb model has no K_L parameter. K1 runs before the comb model is fitted to data, so those
  fits don't absorb a K_L effect. A K3 correction is a fixed input to the comb tuning, like PID. Steps B1–B4
  and C1 can run in parallel (`docs/PLAN_B_BBBAR_MODEL.md`).
- **Part A:** with a correction, the D_M-sideband and off-resonance measurements are redone
  (`docs/PLAN_A_SR_BDT_CUT.md`, leftover A-6).
- **SR fit:** the correction or the systematic applies to every template.
- **The q² < 3 overshoot at M²miss > 0:** K2 tells how much of it is K_L rather than D\*/D\*\*.
- **Code:** keep `nMC_K_L` when loading (the module's list of kept columns).

### C.6 Limitations and ntuple variables

- The reweighting changes how many K_L there are, not how the detector responds to each one. With the
  current ntuples, the detector side can only be probed through its overall effect off-resonance.
- `nMC_K_L` is enough for K1. STATED: it counts all K_L in the event, regardless of acceptance.
- STATED: extra K_L variables will be added to the reconstruction only if K1 shows that K_L matters.
- If K1 shows that K_L matters, add these in a single ntuple production:
  - the K_L ancestry (mother and grandmother PDG), to attribute the source and attach a correction to the
    right decay step;
  - momentum and polar angle;
  - if possible, whether it produced a calorimeter cluster that entered the ROE, and that cluster's energy.
- Truth E or p alone adds little.

K_L rows of the old plan's "variables that may be needed later" (the full table is in
`docs/B_DESIGN_REVIEW.md`, section 11 'Variables that may be needed later'; the list to act on is `docs/NEXT_REPROCESSING.md`):

| Variable | Needed for | When to add |
|---|---|---|
| `nMC_K_L` (kept at load time) | K_L sensitivity (C1) | now; already in the ntuples (counts all K_L in the event) |
| K_L ancestry (mother / grandmother PDG) | attribute K_L to its source, correct the right decay step | only if C1 shows K_L matters |
| K_L momentum and polar angle | K_L spectrum and detector-response studies | only if C1 shows K_L matters |
| calorimeter cluster from the K_L entering the ROE (flag, energy) | K_L detector response | only if C1 shows K_L matters; if feasible |

New reconstruction variables are requested together, in one reprocessing, because reprocessing is the
expensive part.

### Reasoning behind the main choices

- *K_L outside the comb model:* K_L affects every component through the ROE; fitting it in CC-comb (the comb tuning region) would
  make the comb parameters absorb a global effect.
- *Several samples for K_L:* in q² < 3 alone a K_L excess looks like D\*/D\*\* feed-down; samples with
  different mixtures separate them.
- *Sensitivity first (K1):* it decides cheaply whether the data study and new ntuple variables are worth
  doing.

### Related notes from other documents

Pointers only; the text stays in its own file.

- **Inclusive D → K⁰ X rates for K1.** `docs/B1_PIECE2_RECORD.md`: a cached PDG table of D decays is not
  needed for step B1, but becomes useful for Part C (K1 needs the inclusive D → K⁰ X rates); it can be built
  then with the same code (`build_pdg_table` would need a parent argument; the parents are fixed in
  `PDG_PARENTS`). Point M4 of `docs/B1_PIECE2_REVIEW.md` (AGREED 2026-11-17): a cached D table with Part C.
- **Inclusive D-decay composition** (raised 2026-11-23; for Part C and the cascade-lepton hypothesis H3).
  `docs/B1_PIECE4_REVIEW.md` quotes BELLE2-NOTE-PH-2023-037 v5.04: D⁺ → K⁻X 30.5 % in MC vs PDG 25.7 ± 1.4;
  D⁰ → K⁰X 39.9 vs 47 ± 4. Also carried in `docs/NEXT_SESSION.md`.
- **Global weights before HAMMER** (user, 2026-11-27, in `docs/B1_PIECE4_REVIEW.md`): the working group asks
  for HAMMER on the signal templates in the SR after the BBbar/K_L study, which should hand over global
  weights.
- **Origin of the `nMC_K_L` branch** (`docs/NEXT_REPROCESSING.md`, "To check while there"): it is used by the
  analysis (`utilities.analysis_variables`), but in `2_Reconstruction.py` it appears only in commented-out
  lines. Confirm where the branch of the current ntuples comes from, and keep it.
