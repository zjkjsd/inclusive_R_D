# Part C: the global K_L check (steps C1-C3, also called K1-K3)

> **Complete technical version.** Start with the short page: [../PART_C_KL.md](../PART_C_KL.md).

Last updated: 2026-12-28 (**second run of script 17 checked: ε = +1.0 ± 4.1 %**; c2-run2, c3-provisional). 2026-12-28. Earlier changes: git history of this file and `DECISIONS_LOG.md`.

**How to read this file.** It is the plan and the reference of Part C in one place: why the part exists, which
steps lead to the goal, where each step stands, how it connects to Parts A and B, and what is still open. Read
the Summary and the big-picture tables first; sections 1-8 give one topic each, with a short context paragraph
first; the files come last. Status labels (DONE, AGREED, STATED, PROPOSED, OPEN) are explained in
`docs/details/README.md`; "not started" and "to check" are progress words, not labels. A decision appears once here; its
dated record (facts, options, reasons) is in `DECISIONS_LOG.md`, section 11, under the id given in brackets.
Steps C1, C2, C3 of the plan are the same as points K1, K2, K3 of the former review file; this file says C1-C3.

**Terms.** K_L: the long-lived neutral kaon; it usually leaves the detector unseen. ROE: rest of event,
everything not used in the signal-side D ℓ candidate; the tag side (B_tag) is built from it. M²miss: missing
mass squared, one of the two SR fit variables. SR: signal region; CR: control region; CC-comb: the comb tuning
region of Part B. Comb: combinatorial background (true D and true ℓ from different B mesons); hadB:
`bkg_hadronicB_secondaryL` (secondary lepton from a hadronic B decay). Off-resonance: data taken below the
Υ(4S), with only qq̄ events. D\* veto region: 0.135 < ΔM_D\* < 0.145, dominated by D\*ℓν
(`docs/details/ANALYSIS_CONTEXT.md`). Feed-down: D\*ℓν / D\*\*ℓν events that look like Dℓν because the slow pion or
photon is lost. Asimov R(D): the R(D) fitted on the expected (MC) data set; its shift measures a bias.

## Summary

- **Goal.** Decide whether the MC models K_L well enough for R(D), and if not, correct it globally (for all MC
  components) rather than inside the BBbar (comb) model of Part B.
- **Why global.** K_L come from D decays, fragmentation and B decays and affect every component through the ROE
  and M²miss: an escaping K_L pushes a Dℓν event toward the signal Dτν (AGREED; section 1).
- **How to tell K_L from feed-down.** In q² < 3 alone a K_L excess looks like D\*/D\*\* feed-down;
  off-resonance, q² < 3 and the D\* veto region together can separate the two (AGREED; section 2).
- **Steps** (all AGREED; C1 is done, C2 is in progress):
  - **C1, sensitivity (MC only), first:** reweight by (1 + ε)^`nMC_K_L` with ε = 10-20 % and look at the shift
    of the Asimov R(D). Small → a systematic, and Part C stops there. **DONE 2026-12-28: not small** (section 3).
  - **C2, data fit:** needed. First run not usable (parts of the data disagree, M²miss was not in the fit); second run next (section 4).
  - **C3, output:** a global MC correction next to PID, or a systematic on all templates.
- **New K_L ntuple variables** and K_S candidates are in the new reconstruction script (section 7).
- **`nMC_K_L`** is in the present ntuples (checked 2026-12-26; section 8); the new reconstruction script writes it again.

## Big picture

**Steps**

| Step | What | Purpose | Inputs | Status | Details |
|---|---|---|---|---|---|
| C1 (K1) | K_L sensitivity | does a plausible K_L mismodeling (reweight by (1 + ε)^`nMC_K_L`, ε = 10-20 %) move the Asimov R(D)? | MC only | DONE 2026-12-28 (`scripts/16_KL_sensitivity.py`): K_L matters | section 3 |
| C2 (K2) | K_L data fit | one K_L factor vs one D\*/D\*\* feed-down factor; global vs B-specific | MC + data (off-resonance, q² < 3, D\* veto region) | AGREED; needed (C1, 2026-12-28); first try on the present ntuples done (c2-run, c2-run2): ε = +1 ± 4 %, final result from the new ntuples | section 4 |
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
  normalization, fakeD, continuum, comb, hadB, fakeL and fakeTracks (terms as in `docs/details/PART_A_SR_CUT.md`).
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

## 3. Step C1 (K1): sensitivity, MC only (AGREED; coded 2026-12-27; record: DECISIONS_LOG.md, C1 (K1), c1-code)

*Context.* Before any data study or new ntuple variables, find out cheaply whether a plausible K_L
mismodeling moves R(D) at all. It was planned before step B6; it runs now, with the final BBbar tuning and the Asimov SR fit of B10.

**Question.** Nature has another K_L rate than the MC. How far is the fitted R(D⁺) and R(D\*) then from the truth?

**Method** (`scripts/tools/kl_sensitivity.py`). Every MC event gets the weight (1 + ε)^n, n = `nMC_K_L`. The weighted MC is the pseudo-data, the
unweighted model of `scripts/15_RD_fit.py` is fitted to it, and the shift of R(D⁺) and R(D\*) is the result, for ε = ±10, ±20, ±30 and +45 % (section 8).

| Choice | Main variant | Also computed | Why |
|---|---|---|---|
| BBbar tuning | fitted again to control regions with the same K_L change | tuning fixed | in nature the control-region data have the same K_L, so the tuning has absorbed a part of the effect |
| number of events | BB events scaled by one common factor, so that the Dℓν yield stays; all continuum events (with a fake D too) keep their own yield | every component keeps its yield, only shapes change (tuning fixed); the weight as it is (also changes the number of B mesons: not a physical case) | the Dℓν yield is free in the fit, so a common factor of signal and Dℓν cancels in R(D⁺); the exact factor, the mean weight of all generated events, is not known from the selected ntuples; the continuum yield is known from off-resonance data |
| shape of the fake D in the D_M window | as in the fit: free per bin, from the sidebands (b10-fakeD-shape, user 2026-12-27) | – | the same K_L change in the window and in the sidebands cancels in the fit |

- **How much of the shift is a change of yields:** the script prints, with the tuning fixed, the difference between the common factor and "every component keeps
  its yield". A component with more K_L than Dℓν (hadB, comb, fake D) gains yield with the common factor; the refit of the tuning takes most of this out again.
- The parameter k_dds of the tuning is at its limit; it stays there in the main variant. A variant with k_dds free is computed too.
- The refit of the tuning is linear (Fisher matrix at the tuned point); two full fits of the main variant (ε = −30 and +45 %) check it. The SR fit is always a full fit.
- The report also shows which component causes the shift, the number of K_L per component and region, and the change of the M²miss shape in the SR, the
  D\* veto region, q² < 3 GeV² and the D_M sidebands. All continuum events of the on-resonance MC, fake D included, stand for off-resonance (the off-resonance
  ntuples have no `nMC_K_L`).
- **Checked on made-up samples (independent review, 2026-12-27):** the main result agrees with a full recalculation (weighted candidates, full refit of the tuning,
  new templates, MIGRAD fit) within 0.01 of the expected error at ε = ±20 %, and within 0.03 at ±30 %.

**What C1 does not test:** how the detector responds to a K_L (L1 in section 7; section 8 has the size known from Belle II), K_S (whose rate would change together with that of K_L, and which is partly
seen), the momentum of the K_L, and different changes for K_L from D decays, from B decays and from fragmentation (one ε for all). `nMC_K_L` also
counts K_L made in the detector.

**Run** (analyst; **after the rerun of script 7 for b10-fakeD-shape, 2026-12-27**, with `--refill sr` if the script has run before; needs the `.npz` file of script 7, reads the SR MC and the control-region MC once, no data):

```bash
python3 scripts/16_KL_sensitivity.py --templates BBbkg_weights/bbbar_sr_templates_kinematic-3d_CC+WC_run1+run2_nominal_b7_pid2_trim_fdtilt_mx
```

The first run takes about 0.5-1 hour and 5-8 GB of memory (estimates; a batch job needs 3 slots of 4 GB). Later runs take about 10 minutes and below 1 GB.

Commit `BBbkg_weights/kl_sensitivity_<tag>.json`, `_shifts.csv`, `_nkl.csv`, `_tuning.csv` and
`Notebooks/Plotting/plots/rd_fit/kl_sensitivity_<tag>.pdf`. The files `kl_sr_<tag>.npz` and `kl_cr_<tag>.npz` stay on the analyst's machine: with them the
script runs again without the ntuples. After a rerun of script 7 with the same tuning (common bins for the fake D shape) only `--refill sr` is needed,
after a new tuning `--refill sr cr`; the script stops and says so when the files do not belong together.

**Outcome.** If the shift is small, it becomes a systematic and Part C stops. Otherwise go to C2. Limit for "small" (AGREED, user 2026-12-27, before the run; c1-limit): at ε = −20 %
and at ε = +30 %, the two ends of what the measurements allow (section 8), the main shift is below one third of the expected total error, about 6 % for R(D⁺) and 7 %
for R(D\*) with the errors expected for the new fake D fit (19 and 21 %, to be confirmed by the run of script 15); a systematic of that size raises the total error by 5 %.
The result also decides the switch `KL_DETAILS` of the full reprocessing (section 7).

**Result (2026-12-28, c1-run): the K_L effect is not small, C2 is needed.** Shift divided by the expected error (limit 0.33): R(D⁺) −0.32 at ε = −20 % and +0.60 at +30 %; R(D\*) −0.75 and +1.38.
It comes from comb + hadB (0.91 K_L per event, Dℓν 0.37); the BBbar tuning absorbs more than half of it. So the switch `KL_DETAILS` is `True` (set 2026-12-28).

**Rerun with the four fake D slopes (2026-12-28, c1-rerun):** the errors are larger and the shifts of R(D\*) half as big, those of R(D⁺) a little bigger. The conclusion stays: above the limit of 0.33.

| ε | R(D⁺) (error 21.6 %) | R(D\*) (25.4 %) | R(D\*), D\* veto region alone (29.4 %) |
|---|---|---|---|
| −20 % | −8.5 % (−0.40) | −8.9 % (−0.35) | −11.2 % (−0.38) |
| ±10 % | −4.4 / +4.7 % (0.2) | −4.6 / +4.8 % (0.2) | −5.7 / +5.8 % (0.2) |
| +30 % | +15.1 % (+0.70) | +15.0 % (+0.59) | +17.8 % (+0.61) |

An ε known to 16 % keeps all three below one third of their errors.

## 4. Step C2 (K2): K_L data fit (AGREED, only if C1 says it matters; record: DECISIONS_LOG.md, C2 (K2))

*Context.* If C1 shows that K_L matters, the size of the mismodeling has to be measured in data, separately
from the feed-down that looks like it (section 2).

**What C1 adds (2026-12-28):** in q² < 3 the K_L weight hardly changes the M²miss shape, in the SR, the D\* veto region and the sidebands it raises the high end.
So q² < 3 measures mostly the feed-down; the control regions and the D_M sidebands, whose data are open, are better handles on K_L.

- Fit off-resonance, q² < 3 and the D\* veto region together, with one K_L factor and one D\*/D\*\* feed-down
  factor.
- The same K_L factor everywhere means a global effect. A difference between on- and off-resonance means it
  is specific to B decays.
- C2 also tells how much of the q² < 3 overshoot of MC at M²miss > 0 is K_L rather than D\*/D\*\*.

### First try on the present ntuples (AGREED, user 2026-12-28; record: c2-first, c2-code)

**Question.** Can our data measure the number of K_L well enough, and do all parts of the data want the same number? The final result comes from the new ntuples.

**Data.** Only data that are already open: the control regions CC-comb and WC-comb with their D_M windows and D_M sidebands, the same candidates as in the BBbar tuning. No SR data, no data of the D\* veto region.

**Method** (`scripts/tools/kl_fit.py`). The BBbar tuning gets one more free parameter, ε, with the K_L weight of step C1; all its other free parameters are fitted again together with ε,
and ε has no prior. This is needed because the present tuning has already absorbed a part of a wrong K_L number (section 3).

| Choice | Main | Also computed |
|---|---|---|
| number of events | as in C1: one common factor for BB events, continuum keeps its yield | every component keeps its yield, only shapes count |
| ε | one for everything | one per control region, per D_M interval (window, sidebands), per lepton, per origin of the event (fake D, true D of BB events, continuum) |
| fit | full fits at ε = −30 to +30 % (profile) | linear fit at the tuned point; it also gives the expected error from the MC alone |

**Limits, fixed before the run.**
1. *Precise enough:* the error of ε moves R(D⁺) and R(D\*) by less than one third of their expected errors (c1-limit). With C1 as run on 2026-12-28 this is an error of ε of 8 % (from R(D\*); R(D⁺) alone would allow 19 %).
   The script takes the slopes and the expected errors from the output of script 16.
2. *One K_L factor:* the parts of the data agree with one ε (p ≥ 0.01 for each of the four ways to split them).

| Result | What follows |
|---|---|
| precise and all parts agree | ε is a candidate for a correction; on the new ntuples it is repeated per source of the K_L |
| precise, parts differ | not one K_L factor: the origin of the event tells where to look (B decays or continuum) |
| not precise | the control regions are not enough; the new ntuples need another handle (next paragraph) |

**What this fit cannot tell.** Anything else that is wrong in the variables of the fit (at high M²miss: photons, clusters of the ROE) looks like K_L too. So a value of ε is a number of an effective factor, not a proof that K_L are wrong.

**First run (2026-12-28, c2-run): precise, but the parts of the data do not agree.** One ε for everything: +8.4 ± 3.3 % (shapes only +10.2 ± 3.3 %; full fits agree). Per part:

| Split | ε (main variant) | p (equal) |
|---|---|---|
| control region | CC-comb +6.0 ± 3.4 %, WC-comb +17.0 ± 4.4 % | 0.003 |
| D_M interval | window +2.3 ± 3.5 %, sidebands +19.4 ± 3.9 % | 4 × 10⁻⁸ |
| lepton | e +13.2 ± 3.6 %, μ +1.9 ± 3.8 % | 4 × 10⁻⁴ (shapes only 0.97) |
| origin of the event | fake D +22.7 ± 4.7 %, true D of BB −9.8 ± 4.7 %, continuum +5 ± 18 % | 1 × 10⁻⁷ |

So +8 % must not be used as a K_L factor. **And this run says little about K_L, because of a mistake in its design (Claude's):** the histograms of the BBbar tuning are p\*_D, p\*_ℓ and the angle between them. M²miss, where an escaping
K_L leaves its mark, is not in them. ε then takes up what is left over in the momenta, most of all for the fake D, whose momentum is corrected only by a straight line.

**Second run: the same fit in M²miss × p_D_ℓ (c2-missm2), the variables of the SR fit.** `--variables missm2` (now the default): the tuning parameters are fitted again to these histograms, with their priors, then together with ε. Same candidates, same
two limits. If it is K_L, this fit has to find one ε for all parts. A first look at M²miss after the tuning (V3 projections, no ε): above 4 GeV² data / MC is 0.89-1.07 without the last bin, with errors of 3-8 %
per bin and no common trend; the tuning may have absorbed a part, so only the fit can tell.

**Result of the second run (2026-12-28, c2-run2): ε = +1.0 ± 4.1 %** (shapes only −2.1 ± 4.0 %; full fits agree; all valid). Precise enough (limit 16 %). The error is statistical, from data and MC.

| Split | ε, main variant | p | p, shapes only |
|---|---|---|---|
| control region | CC-comb −1.3 ± 4.3 %, WC-comb +8.3 ± 5.4 % | 0.032 | 0.047 |
| D_M interval | window −2.7 ± 4.4 %, sidebands +6.5 ± 4.8 % | 0.021 | **0.006** |
| lepton | e +4.9 ± 4.5 %, μ −3.5 ± 4.6 % | 0.023 | 0.61 |
| origin of the event | fake D +11.7 ± 6.2 %, true D of BB −7.5 ± 5.9 %, continuum −8 ± 16 % | 0.038 | **0.0001** (fake D +13.3 ± 6.0 %, true D −26.1 ± 7.0 %) |

- **Limits:** the main variant passes both, but all four p values are low (they are not independent: same data). Shapes only, two splits are below 0.01. In both runs the fake D wants more K_L and the true D fewer.
- **What it excludes:** one common change of −20 % or +30 % (χ² rises by 29 and 48; shapes only 23 and 66), so also the +30 % of the Belle II K⁺νν̄ analysis as one factor for all our events.
- **What it does not show:** that K_L from every source are right. χ² is 1723 for 1466 degrees of freedom, so the fit does not describe everything in M²miss × p_D_ℓ; some tuning parameters move far from the nominal tuning (r_bg −5.0σ, r_SL −3.4σ).
- **For R(D):** ε = ±10 %, which contains the first run (+8.4 %) and all parts of the main variant except the center of the fake D (+11.7 %), whose shape the fit takes from the sidebands, moves R(D⁺) and R(D\*) by about ±5 %, 0.2 of their expected errors. The −26 % of the true D (shapes only), taken for
  all K_L, would be −11 % (0.5).
- **Decision (c3-provisional, user 2026-12-28):** no correction; an uncertainty of ε = ±10 % until the new ntuples, where K_S and the source of each K_L decide. For now it is added in quadrature: R(D⁺) 21.6 → 22.1 %, R(D\*) 25.4 → 25.8 %.

**For the new ntuples: count K_S (AGREED, user 2026-12-28, c2-kshort).** A neutral kaon becomes a K_S or a K_L with equal probability, and K_S → π⁺π⁻ can be reconstructed. The number of K_S in data and MC therefore gives the
number of K_L directly, without M²miss, per region and momentum. It does not test how the detector responds to a K_L.
In the script since 2026-12-28 (tree `KS`, `NEXT_REPROCESSING.md`, section 2).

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

K_L variables (the list to act on is `docs/details/NEXT_REPROCESSING.md`; the old "variables that may be needed later"
record is `DECISIONS_LOG.md`, I13):

| Variable | Needed for | When to add |
|---|---|---|
| `nMC_K_L` (kept at load time) | K_L sensitivity (C1) | now; in all on-resonance MC trees of the current ntuples (counts all K_L in the event; section 8) |
| K_L ancestry (mother and grandmother PDG) | attribute each K_L to its source and attach a correction to the right decay step | only if C1 shows K_L matters |
| K_L momentum and polar angle | K_L spectrum and detector-response studies | only if C1 shows K_L matters |
| calorimeter cluster from the K_L entering the ROE (flag, energy) | K_L detector response | only if C1 shows K_L matters; if feasible |

New reconstruction variables are requested together, in one reprocessing, because reprocessing is the
expensive part. That reprocessing is decided (user, 2026-12-26; `NEXT_REPROCESSING.md`): all these variables are in
`Recon_scripts/3_Reconstruction_2611.py`, switched on with `KL_DETAILS = True` (tree `MC_KL`; `nKLcl_ROE`, `E_KLcl_ROE`). C1 was
done first, on the present ntuples (2026-12-28), and switched them on.

## 8. Open items and inputs carried from Part B

*Context.* What Part B left for C1, and what is known about the size of ε.

| Item | Status | What | Where the text lives |
|---|---|---|---|
| C1: confirm `nMC_K_L` is in the ntuples (C-L5) | DONE 2026-12-26: it is in all 8 MC trees (run 1 and 2, e and μ, `_loose` and `_comb`; checked by the user) | `nMC_K_L` is used by the analysis (kept at load time in `utilities.analysis_variables`, `scripts/tools/utilities.py`; also used by `classify_mc_KL` there), but `Recon_scripts/2_Reconstruction.py` has it only in commented-out lines. Confirm where the branch of the current ntuples comes from, and keep it. **Git history (2026-12-26):** written by the reconstruction from 2026-03-11 to 2026-10-21, then commented out with the new basf2 version; the present ntuples are older and have it. | `docs/details/NEXT_REPROCESSING.md`, "To check while there"; `PART_B_PLAN.md`, section 15 |
| Inclusive D → K⁰ X rates for C1 (AGREED 2026-11-17) | DONE 2026-12-27 | They size ε: see "How large can ε be" below. The rates come from the decay file (a sum over all lines, resonances included) and the PDG 2026 package; no cached D-decay table was needed. | `DECISIONS_LOG.md`, c1-size, piece-2 M4 |
| Inclusive D-decay composition (raised 2026-11-23; also for the cascade-lepton hypothesis H3 of step B3) | replaced for K⁰ by c1-size | BELLE2-NOTE-PH-2023-037 v5.04: D⁺ → K⁻X 30.5 % in MC vs PDG 25.7 ± 1.4 %; D⁰ → K⁰X 39.9 % vs 47 ± 4 % (the old PDG value). | `DECISIONS_LOG.md`, 4-notes; the note: `REFERENCES.md` |
| Global weights before HAMMER (user, 2026-11-27) | record | see section 6 | `DECISIONS_LOG.md`, 4.8-F1, 4.8-Q |

### How large can ε be? (c1-size, 2026-12-27)

The measurements do not agree on the sign, so C1 tests both.

| Source | What it says | As ε |
|---|---|---|
| B → K⁰/K̄⁰ X, PDG 2026 (ARGUS 1994, CLEO 1987) | 0.64 ± 0.04 per B; the MC has 0.75 (B⁺ 0.70, B⁰ 0.81) | −16 ± 5 % |
| D → K_S X, BESIII 2023 | D⁰ 20.75 ± 0.23 % (MC 21.1 %), D⁺ 33.1 ± 0.4 % (MC 31.2 %) | −2 % (D⁰), +8 % (D⁺) |
| Belle II, B⁺ → K⁺νν̄ | control samples want (30 ± 10) % more B → D → K_L X; the paper compares with the old D → K⁰ X values | +30 % as an event weight; +41 to +50 % if it is read as a D → K_L X rate |
| Belle II, same paper: K_L in the calorimeter | data have 17 ± 9 % fewer deposits from a K_L than the MC | not a number of K_L, but it acts like more unseen K_L (positive ε); not tested by C1 |

- MC numbers: decay file release 08 and the truth files. Per B the MC has 0.375 K_L; 74 % of the neutral kaons go through a charm hadron.
- The new BESIII values leave no room for 10-20 % more K_L **per D decay**. The Belle II excess is therefore more likely an effective factor of a
  missing-energy selection (number, momentum and detector response of the K_L together) than a branching fraction.
- The MC has more D⁺ and D_s per B than the PDG (0.31 against 0.23, 0.15 against 0.11; known, `BBBAR_MODEL.md`, table of the inclusive rates). So most of the excess of K⁰ per B comes from charm yields, not from the D decays.
  One factor for all K_L is fine for a test of the sensitivity, but **it must not be used as a correction**: that has to be done per source (C2, C3).
- The weight (1 + ε)^n is applied per event. The rate of one decay with a K_L probability p changes by less, (1 + ε)/(1 + pε): ε = +30 % is +22 % for D⁰ and +19 % for D⁺.

## Files

| File | Role | Status |
|---|---|---|
| `scripts/16_KL_sensitivity.py`, `scripts/tools/kl_sensitivity.py`, `kl_sensitivity_plots.py` | step C1: K_L weight, shift of the fit, report | run and checked 2026-12-28 |
| `scripts/tests/test_kl_sensitivity.py` | tests on made-up templates and samples | DONE 2026-12-27 |
| `scripts/17_KL_data_fit.py`, `scripts/tools/kl_fit.py`, `kl_fit_plots.py` | step C2, first try: ε as a parameter of the BBbar tuning, control-region data | both runs checked 2026-12-28 |
| `scripts/tests/test_kl_fit.py` | tests on made-up samples | DONE 2026-12-28 |
| `scripts/tools/utilities.py` (`analysis_variables`, the list of kept columns) | keeps `nMC_K_L` at load time, input of C1 | in place |
| `docs/details/NEXT_REPROCESSING.md` | K_L variables, written behind the switch `KL_DETAILS` (sections 1 and 2 there) | DONE 2026-12-27; C1 decides on the switch |
| `docs/details/DECISIONS_LOG.md`, section 11 | dated record of the Part C decisions | DONE |
