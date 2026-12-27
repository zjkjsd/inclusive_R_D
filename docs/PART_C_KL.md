# Part C: the global K_L check (steps C1-C3, also called K1-K3)

Last updated: 2026-12-27 (section 7: the K_L variables are in the script for the full reprocessing, behind a switch). 2026-12-05 (created from the old plan and review files listed in `docs/README.md`, "Reorganized 2026-12-05"; content unchanged since the old plan of 2026-11-27)

**How to read this file.** It is the plan and the reference of Part C in one place: why the part exists, which
steps lead to the goal, where each step stands, how it connects to Parts A and B, and what is still open. Read
the Summary and the big-picture tables first; sections 1-8 give one topic each, with a short context paragraph
first; the files come last. Status labels (DONE, AGREED, STATED, PROPOSED, OPEN) are explained in
`docs/README.md`; "not started" and "to check" are progress words, not labels. A decision appears once here; its
dated record (facts, options, reasons) is in `DECISIONS_LOG.md`, section 11, under the id given in brackets.
Steps C1, C2, C3 of the plan are the same as points K1, K2, K3 of the former review file; this file says C1-C3.

**Terms.** K_L: the long-lived neutral kaon; it usually leaves the detector unseen. ROE: rest of event,
everything not used in the signal-side D ℓ candidate; the tag side (B_tag) is built from it. M²miss: missing
mass squared, one of the two SR fit variables. SR: signal region; CR: control region; CC-comb: the comb tuning
region of Part B. Comb: combinatorial background (true D and true ℓ from different B mesons); hadB:
`bkg_hadronicB_secondaryL` (secondary lepton from a hadronic B decay). Off-resonance: data taken below the
Υ(4S), with only qq̄ events. D\* veto region: 0.135 < ΔM_D\* < 0.145, dominated by D\*ℓν
(`docs/ANALYSIS_CONTEXT.md`). Feed-down: D\*ℓν / D\*\*ℓν events that look like Dℓν because the slow pion or
photon is lost. Asimov R(D): the R(D) fitted on the expected (MC) data set; its shift measures a bias.

## Summary

- **Goal.** Decide whether the MC models K_L well enough for R(D), and if not, correct it globally (for all MC
  components) rather than inside the BBbar (comb) model of Part B.
- **Why global.** K_L come from D decays, fragmentation and B decays and affect every component through the ROE
  and M²miss: an escaping K_L pushes a Dℓν event toward the signal Dτν (AGREED; section 1).
- **How to tell K_L from feed-down.** In q² < 3 alone a K_L excess looks like D\*/D\*\* feed-down;
  off-resonance, q² < 3 and the D\* veto region together can separate the two (AGREED; section 2).
- **Steps** (all AGREED, none started):
  - **C1, sensitivity (MC only), first:** reweight by (1 + ε)^`nMC_K_L` with ε = 10-20 % and look at the shift
    of the Asimov R(D). Small → a systematic, and Part C stops there. Runs before B6.
  - **C2, data fit,** only if C1 says it matters: one K_L factor and one feed-down factor.
  - **C3, output:** a global MC correction next to PID, or a systematic on all templates.
- **New K_L ntuple variables** only if C1 shows that K_L matters (STATED; section 7).
- **Before C1:** `nMC_K_L` is in the present ntuples (checked 2026-12-26; section 8). The reconstruction script has
  it only in commented-out lines since 2026-10-21: put them back before the next production.

## Big picture

**Steps**

| Step | What | Purpose | Inputs | Status | Details |
|---|---|---|---|---|---|
| C1 (K1) | K_L sensitivity | does a plausible K_L mismodeling (reweight by (1 + ε)^`nMC_K_L`, ε = 10-20 %) move the Asimov R(D)? | MC only | AGREED, not started; run before B6; first confirm `nMC_K_L` (section 8) | section 3 |
| C2 (K2) | K_L data fit | one K_L factor vs one D\*/D\*\* feed-down factor; global vs B-specific | MC + data (off-resonance, q² < 3, D\* veto region) | AGREED, only if C1 says it matters | section 4 |
| C3 (K3) | K_L output | a global MC correction (next to PID) or a systematic on all templates | C1 or C2 | AGREED; feeds B6, B8 and the SR fit | section 5 |

If C1 shows a small effect, it becomes a systematic and Part C stops there.

**Where K_L come from, and which sample sees them**

| Source of K_L | On-resonance (all components) | Off-resonance |
|---|---|---|
| D decays (c → s, D → K_L X); probably the largest | yes | yes (cc̄ events) |
| strange-quark production in fragmentation | yes | yes |
| detector response to a K_L (partial calorimeter deposits entering the ROE) | yes | yes |
| B-decay specific: b → cc̄s strangeness, B → D K⁰ X, kaon content of PYTHIA B decays | yes | no |

**Samples with different mixtures**

| Sample | K_L sources | Signal side |
|---|---|---|
| off-resonance | D decays, fragmentation, detector; no B decays | no D\*/D\*\* feed-down |
| q² < 3 | generic tag-side B (all sources) | mostly Dℓν |
| D\* veto region | the same tag side | mostly D\*ℓν |

## 1. Why a global K_L check (AGREED; record: DECISIONS_LOG.md, C-global)

*Context.* A K_L usually escapes the detector, so its energy is missing. If the MC has the wrong number of K_L,
every template moves in M²miss, including the ones the SR fit uses to measure R(D).

- An escaping K_L adds missing mass. A Dℓν event with a tag-side K_L, for example, moves to higher M²miss,
  toward Dτν. A K_L mismodeling would therefore matter for the SR fit itself.
- K_L come from D decays, from fragmentation and from B decays, so **every** component is affected: signal,
  normalization, fakeD, continuum, comb, hadB, fakeL and fakeTracks (terms as in `docs/PART_A_SR_CUT.md`).
- So K_L is a global question, **not a parameter of the comb model** of Part B. This is Part B design topic 1,
  "What a model and its parameters are" (AGREED): global effects are corrected globally, and K_L moved to
  Part C (`BBBAR_MODEL.md`, sections 1.1 and 1.4; `DECISIONS_LOG.md`, design topic 1).
- Reason: K_L acts on every component through the ROE; fitting it in CC-comb would make the comb parameters
  absorb a global effect.

## 2. Sources, samples, and why q² < 3 alone is not enough (AGREED; record: DECISIONS_LOG.md, C-samples)

*Context.* There is no direct K_L observable in the current ntuples, so a K_L effect can only be seen through
its footprint in M²miss. That footprint has a look-alike, D\*/D\*\* feed-down; samples with different mixtures
of the two tell them apart.

- **Sources** (first table of the big picture). Most kaons in B decays come from c → s, so D decays are
  probably the largest source. K_L sources differ between on- and off-resonance only in the last row: a K_L
  effect seen on-resonance but not off-resonance would point to B-decay-specific sources.
- **The look-alike.** In q² < 3, Dτν is forbidden (q² < m_τ²). There, MC overshoots data at M²miss > 0 (August
  slides), which is attributed to D\*ℓν / D\*\*ℓν. Too many K_L in MC would give the same symptom.
- **No direct K_L observable:** `B0_nROE_NeutralHadrons_my_mask` was dropped as mismodeled. So q² < 3 alone
  can't separate the two explanations.
- **The way out:** combine off-resonance (K_L without B decays and without feed-down), q² < 3 (mostly Dℓν) and
  the D\* veto region (mostly D\*ℓν), which share the tag side but differ on the signal side (second table of
  the big picture).

## 3. Step C1 (K1): sensitivity, MC only (AGREED, not started; record: DECISIONS_LOG.md, C1 (K1))

*Context.* Before any data study or new ntuple variables, find out cheaply whether a plausible K_L
mismodeling moves R(D) at all.

- **When:** before step B6 (pre-tuning of the comb model), so that the comb fits to data don't absorb a K_L
  effect. Steps B1-B4 and C1 can run in parallel (`PART_B_PLAN.md`, sections 14 and 16).
- **Before it:** confirm that `nMC_K_L` is in the ntuples (section 8).
- **Method:**
  - Reweight every MC event by (1 + ε)^`nMC_K_L`, with ε = 10-20 %. A plausible size comes from comparing the
    generator's inclusive D → K⁰ X rates with the PDG values (inputs: section 8).
  - Compare the M²miss shapes in the SR, q² < 3, the D\* veto region and off-resonance, and the shift of the
    Asimov R(D).
- **Outcome:** if the shift is small compared with the other systematics, assign it as a systematic and stop.
  Otherwise go to C2.
- Reason for this order: C1 decides cheaply whether the data study and new ntuple variables are worth doing.

## 4. Step C2 (K2): K_L data fit (AGREED, only if C1 says it matters; record: DECISIONS_LOG.md, C2 (K2))

*Context.* If C1 shows that K_L matters, the size of the mismodeling has to be measured in data, separately
from the feed-down that looks like it (section 2).

- Fit off-resonance, q² < 3 and the D\* veto region together, with one K_L factor and one D\*/D\*\* feed-down
  factor.
- The same K_L factor everywhere means a global effect. A difference between on- and off-resonance means it
  is specific to B decays.
- C2 also tells how much of the q² < 3 overshoot of MC at M²miss > 0 is K_L rather than D\*/D\*\*.

## 5. Step C3 (K3): output (AGREED; record: DECISIONS_LOG.md, C3 (K3))

*Context.* Whatever C1 or C2 finds has to reach every template in one consistent way.

One of:

- a global MC correction, registered next to PID in the MC corrections and applied to all components
  wherever MC is loaded;
- a systematic variation on all templates.

The output feeds steps B6 and B8 and the SR fit (section 6).

## 6. Connections to Parts A and B and to the SR fit

*Context.* Part C changes inputs that the other parts use, so its timing and its output are fixed relative to
them.

- **Part B** (`PART_B_PLAN.md`, section 16): the comb model has no K_L parameter. C1 runs before the comb model
  is fitted to data (step B6, pre-tuning). A C3 correction is a fixed input to the comb tuning (steps B6 and
  B8), like PID.
- **Part A** (`PART_A_SR_CUT.md`, leftover A-6): with a correction, the D_M-sideband and off-resonance
  measurements are redone.
- **SR fit:** the correction or the systematic applies to every template.
- **The q² < 3 overshoot at M²miss > 0:** C2 tells how much of it is K_L (section 4).
- **Global weights before HAMMER** (user, 2026-11-27; `DECISIONS_LOG.md`, 4.8-F1 and 4.8-Q): the working group
  asks for HAMMER on the signal templates in the SR after the BBbar/K_L study, which should hand over global
  weights (PDG corrections and other confident ones). A C3 correction is one of them.
- **Code:** keep `nMC_K_L` when loading (section 8).

## 7. Limitations and ntuple variables (record: DECISIONS_LOG.md, C-L1-L4)

*Context.* C1 uses only a count of K_L per event. This section says what that count can and cannot test, and
which variables would be added if K_L turns out to matter.

| # | Point | Status |
|---|---|---|
| L1 | The reweighting changes how many K_L there are, not how the detector responds to each one. With the current ntuples, the detector side can only be probed through its overall effect off-resonance. | known limitation |
| L2 | `nMC_K_L` counts all K_L in the event, regardless of acceptance; that is enough for C1. | STATED |
| L3 | Extra K_L variables are added to the reconstruction only if C1 shows that K_L matters, and then all in a single ntuple production. | STATED |
| L4 | Truth E or p of the K_L alone adds little. | known limitation |

K_L variables (the list to act on is `docs/NEXT_REPROCESSING.md`; the old "variables that may be needed later"
record is `DECISIONS_LOG.md`, I13):

| Variable | Needed for | When to add |
|---|---|---|
| `nMC_K_L` (kept at load time) | K_L sensitivity (C1) | now; in the current ntuples as far as the analysis uses it (counts all K_L in the event); origin to confirm (section 8) |
| K_L ancestry (mother and grandmother PDG) | attribute each K_L to its source and attach a correction to the right decay step | only if C1 shows K_L matters |
| K_L momentum and polar angle | K_L spectrum and detector-response studies | only if C1 shows K_L matters |
| calorimeter cluster from the K_L entering the ROE (flag, energy) | K_L detector response | only if C1 shows K_L matters; if feasible |

New reconstruction variables are requested together, in one reprocessing, because reprocessing is the
expensive part. That reprocessing is decided (user, 2026-12-26; `NEXT_REPROCESSING.md`): all these variables are in
`Recon_scripts/2_Reconstruction.py`, switched on with `KL_DETAILS = True` (tree `MC_KL`; `nKLcl_ROE`, `E_KLcl_ROE`). So C1 has to be
done, on the present ntuples, before the first big submission.

## 8. Open items and inputs carried from Part B

*Context.* Three things were raised while working on Part B and are needed by C1; one check has to be made
before C1 can run.

| Item | Status | What | Where the text lives |
|---|---|---|---|
| C1: confirm `nMC_K_L` is in the ntuples (C-L5) | DONE 2026-12-26: it is in all 8 MC trees (run 1 and 2, e and μ, `_loose` and `_comb`; checked by the user) | `nMC_K_L` is used by the analysis (kept at load time in `utilities.analysis_variables`, `scripts/tools/utilities.py`; also used by `classify_mc_KL` there), but `Recon_scripts/2_Reconstruction.py` has it only in commented-out lines. Confirm where the branch of the current ntuples comes from, and keep it. **Git history (2026-12-26):** written by the reconstruction from 2026-03-11 to 2026-10-21, then commented out with the new basf2 version; the present ntuples are older and have it. | `docs/NEXT_REPROCESSING.md`, "To check while there"; `PART_B_PLAN.md`, section 15 |
| Inclusive D → K⁰ X rates for C1 (a cached PDG table of D decays) | AGREED 2026-11-17, to do with Part C | Not needed for step B1 (the B-level c), but C1 needs the inclusive D → K⁰ X rates to size ε. It can be built with the same code: `build_pdg_table` in `scripts/tools/pdg_match.py` would need a parent argument (the parents are fixed in `PDG_PARENTS`). | `DECISIONS_LOG.md`, piece-2 M4; `DECAY_TABLE_AND_PDG.md`, section 13 |
| Inclusive D-decay composition (raised 2026-11-23; also for the cascade-lepton hypothesis H3 of step B3) | to use in C1 | BELLE2-NOTE-PH-2023-037 v5.04: D⁺ → K⁻X 30.5 % in MC vs PDG 25.7 ± 1.4 %; D⁰ → K⁰X 39.9 % vs 47 ± 4 %. | `DECISIONS_LOG.md`, 4-notes; the note: `REFERENCES.md` |
| Global weights before HAMMER (user, 2026-11-27) | record | see section 6 | `DECISIONS_LOG.md`, 4.8-F1, 4.8-Q |

**The Asimov R(D⁺) for C1** (2026-12-26): `scripts/15_RD_fit.py --templates <nominal> --asimov-from <template files with the K_L weight> --tag <name>` fits
Asimov data made from the second file with the nominal model and prints the shift of R(D⁺) and R(D\*) (`BBBAR_FIT.md`, section 7.5). The first run of the fit is checked
(2026-12-27, b10-fit-run: R(D⁺) ± 17.8 %), so C1 can start; its final number needs the decision on the fake D shape (b10-fakeD-shape), which a K_L weight changes too. Script 7 cannot
apply the weight (1 + ε)^`nMC_K_L` yet; that is part of C1.

## Files

| File | Role | Status |
|---|---|---|
| K_L notebook | Part C (C1, then C2 if needed) | PROPOSED |
| `scripts/tools/utilities.py` (`analysis_variables`, the list of kept columns) | keeps `nMC_K_L` at load time, input of C1 | in place; origin of the branch OPEN (section 8) |
| `docs/NEXT_REPROCESSING.md` | K_L variables, written behind the switch `KL_DETAILS` (sections 1 and 2 there) | DONE 2026-12-27; C1 decides on the switch |
| `docs/DECISIONS_LOG.md`, section 11 | dated record of the Part C decisions | DONE |
