# Gap mode signal MC: samples, processing, use in the SR fit

> **Complete technical version.** Start with the short page: [../GAP_MC.md](../GAP_MC.md).

*Naming: parts, steps, pieces, regions and point ids as in `docs/details/README.md`.*

Last updated: 2026-12-28. Earlier changes: git history of this file and `DECISIONS_LOG.md`.

## Summary

- **Why.** The inclusive B → Xℓν rate is larger than the sum of the measured exclusive decays. This "gap" is filled in our generic
  MC with phase-space B → D(\*)η ℓν and D(\*)ππ ℓν decays, and with nothing for τ. The SL/ME working group asks for the dedicated
  samples instead, in which the gap goes through the broad D\*\* (D₀\*, D₁′ → D(\*)ππ, D(\*)η), for ℓ = e, μ and for τ, scaled to the
  branching fractions of BELLE2-NOTE-PH-2025-031 (working group review, 2026-11).
- **Priority** (user, 2026-12-26): after Part C, before MCAmbulance and HAMMER.
- **Processing** (user, 2026-12-26): with `light-2611-makemake`, as part of the full reprocessing of data and MC, with the same script as every other
  sample, `Recon_scripts/3_Reconstruction_2611.py` (`NEXT_REPROCESSING.md`). There is no separate gap script any more.
- **Semileptonic samples: ready.** 12 unskimmed MC16rd collections, about 10⁷ events each (section 1).
- **Semitauonic samples: no MC16rd production known** (section 1). To be asked of the working group's data-production contact.
- **Open:** section 5.

## 1. Samples

The list for the code is `Recon_scripts/gap_samples.json` (event type, decay, f, BF, collection). **Change the BFs and f only there**: the
working group is updating them (2026-12-22).

In every event one B decays to the gap mode, the other one generically. The semileptonic files are half e, half μ. Collections:
`/belle/collection/MC/MC16rd_signal_Signal_<event type>_v2` (v2 since 2025-10-31: experiment 18 reproduced; data-production request 212).

| Event type | Decay | f | BF per ℓ [%] | own D⁺? | 10⁷ events / expected in 490 fb⁻¹ |
|---|---|---|---|---|---|
| 1196700001 | B⁰ → D₁′ℓν, D₁′ → Dππ | 1/2 | 0.07 ± 0.08 | yes | 29 |
| 1196700002 | B⁰ → D₁′ℓν, D₁′ → D\*ππ | 1/2 | 0.20 ± 0.10 | yes | 10 |
| 1196700003 | B⁰ → D₀\*ℓν, D₀\* → Dππ | 1/2 | 0.07 ± 0.08 | yes | 29 |
| 1196700004 | B⁰ → D₀\*ℓν, D₀\* → D\*ππ | 1/2 | 0.20 ± 0.10 | yes | 10 |
| 1196708000 | B⁰ → D₁′ℓν, D₁′ → D\*η | 1 | 0.86 ± 0.19 | yes | 1.2 |
| 1196708001 | B⁰ → D₀\*ℓν, D₀\* → Dη | 1 | 0.86 ± 0.19 | yes | 1.2 |
| 1296700001 | B⁺ → D₁′ℓν, D₁′ → Dππ | 1/2 | 0.07 ± 0.09 | yes | 27 |
| 1296700002 | B⁺ → D₁′ℓν, D₁′ → D\*ππ | 1/2 | 0.22 ± 0.10 | yes | 9 |
| 1296700003 | B⁺ → D₀\*ℓν, D₀\* → Dππ | 1/2 | 0.07 ± 0.09 | yes | 27 |
| 1296700004 | B⁺ → D₀\*ℓν, D₀\* → D\*ππ | 1/2 | 0.22 ± 0.10 | yes | 9 |
| 1296708000 | B⁺ → D₁′ℓν, D₁′ → D\*⁰η | 1 | 0.90 ± 0.20 | **no** | 1.1 |
| 1296708001 | B⁺ → D₀\*ℓν, D₀\* → D⁰η | 1 | 0.90 ± 0.20 | **no** | 1.1 |

Semitauonic (total BF: B⁰ 0.322 ± 0.076 %, B⁺ 0.334 ± 0.082 %, shared out with f; every τ decay allowed):

| Event type | Decay | f | own D⁺? |
|---|---|---|---|
| 1196300001 / 1296300001 | D₁′τν, D₁′ → Dππ | 1/8 | yes / yes |
| 1196300004 / 1296300004 | D₀\*τν, D₀\* → D\*ππ | 3/8 | yes / yes |
| 1196308000 / 1296308000 | D₁′τν, D₁′ → D\*η | 3/8 | yes / **no** |
| 1196308001 / 1296308001 | D₀\*τν, D₀\* → Dη | 1/8 | yes / **no** |

- The four B⁺ η samples give only D⁰ and D\*⁰ from the signal B, so no candidate with a true D⁺ and lepton of that B. They add nothing to
  the gap template and can be left for last or skipped.
- The τ samples exist for MC15rd (3·10⁶ events each). In April 2026 there were no semitauonic MC16rd samples; the request made then
  (358) covers only the user's Dτν, D\*τν, D\*\*τν signal files (1163340001, 1163342000, 1163344000, 3·10⁷ each, collections `_v1`).
  Quick check whether they exist by now:
  `gb2_ds_search collection --list_all_collections '/belle/collection/MC/*' | grep MC16rd_signal | grep -E "1[12]9630(0001|0004|8000|8001)"`
- `gb2_ds_count_events` on these collections counts only one experiment (it gave 9 · 10⁵ of 1·10⁷); the files are all there
  (`gb2_ds_search collection --list_datasets`).

**Weight of one event:** `2 × N_leptons × N_Υ(4S) × f_xx × f × BF / N_generated`, with N_leptons = 2 for the e + μ samples and 1 for τ,
f_xx = f₀₀ or f₊₋ as used in the MC (0.4857, 0.5143). N_generated = events processed by our own jobs, run 1 and run 2 separately
(histogram `event_counter/expNum` in the output, filled before any cut), so lost jobs do no harm.
**Do not use the luminosity column of the note for τ:** for the semileptonic samples it agrees with this formula to 0.1 %, but for τ
the printed values are 3.3 times (f = 1/8) and 30 times (f = 3/8) the formula's; they grow with f, where they must fall.

## 2. Variables of the gap modes

All of them are in every MC file of the common script (`NEXT_REPROCESSING.md`, section 2):

- the decay trees of both true B, `mcB1_*` and `mcB2_*`: they tell the gap decay (first daughter D₁′ or D₀\*, its daughters) and are the inputs of MCAmbulance
  and HAMMER;
- `D_ancestorB_index`, `ell_ancestorB_index`, to compare with `mcB1_index`, `mcB2_index`: is the candidate from the B with the gap decay?
- `mcB1_0_M`, `mcB2_0_M`: the generated D\*\* mass; `B0_mcXc_M`: the same for the matched B (only if |`B0_mcPDG`| is 511 or 521);
- `event_counter/expNum`: processed events per experiment, for N_generated.

## 3. Run steps (user)

Settings, local test and submission: `NEXT_REPROCESSING.md`, sections 1 and 5. In the local test of a gap sample `mcB1_0_PDG` or `mcB2_0_PDG` must be
± 20413 / 20423 (D₁′) or ± 10411 / 10421 (D₀\*) in nearly every row. For the grid, one project per sample, all at the same time, in a gbasf2 shell
(`NEXT_REPROCESSING.md`, section 4):

```bash
for t in 1196700001 1196700002 1196700003 1196700004 1196708000 1196708001 \
         1296700001 1296700002 1296700003 1296700004; do
  gbasf2 3_Reconstruction_2611.py -p gap_${t}_makemake_1 -s light-2611-makemake \
         -i /belle/collection/MC/MC16rd_signal_Signal_${t}_v2 --input_grouping size \
         --evtpersec <from the local test> --force
done
```

- First run one sample without `--force` and read the summary (files per job, CPU time). `--input_grouping size` is needed because run 1 and run 2 files are in
  one project.
- If gbasf2 does not accept the collection: write its LPNs (`gb2_ds_search collection --list_datasets <collection>`) into a file and use `--input_dslist <file>`
  instead of `-i`.
- Run 1 and run 2 are in the same project (experiments up to 26 are run 1); they are separated offline with `__experiment__`.

## 4. Plan: from the ntuples to the SR fit (PROPOSED, nothing coded)

1. **Same chain as the generic MC:** stored BDTs evaluated, SR selection (`lgb_tight` → BCS), PID weights, run 1 and run 2 separately.
2. **Keep only the gap candidates:** true D and true lepton, both from the B whose first daughter is a D₁′ or D₀\* that decays to η or to two
   pions. In generic MC these D\*\* decay only to D(\*)π, so the truth chain alone identifies the gap. Everything else in these
   samples (comb, hadB, fake D, fake lepton) is dropped, because the generic MC and the BBbar model describe it already.
   `utilities.get_truth_categories` cannot be used as it is: it would call these candidates broad D\*\*ℓν or D\*\*τν.
3. **Semileptonic gap:** the weighted sample replaces the generic phase-space gap template, in the SR and in the D\* veto region (the
   entry `bbbar_templates.GAP` of the template file of script 7; `scripts/15_RD_fit.py --asimov-from` then gives the shift of R(D⁺) and R(D\*)).
   No decay-rate weight c on it: the BF in the weight is the recommended one. The uncertainties `dss_broad_gap_size` and
   `dss_broad_gap_shape` stay; the "tuned" side of the shape term needs a new definition, since s_gap no longer applies to this template.
4. **Semitauonic gap:** a new small template next to D\*\*τν, which is missing today.
5. **BBbar model:** not retuned. Its toy maps for the gap shape (s_gap, `BBBAR_MODEL.md`, 6.12) are compared with the new samples; only a
   difference larger than the s_gap uncertainty is brought to the user.
6. **MCAmbulance, then HAMMER** as event weights from `mcB1_*`, `mcB2_*`.

MC statistics: the η samples are only 1.2 times the data, fewer than the generic MC has, with weights near 0.86.

## 5. Open points

| Point | Status |
|---|---|
| Semitauonic gap samples for MC16rd | OPEN: email to the data-production contact drafted for the user |
| N_Υ(4S) of the release-8 data | KNOWN (`recommendation_2611.txt`): run 1 (380.9 ± 5.5)·10⁶, run 2 (139.7 ± 2.1)·10⁶ |
| The updated BFs of the working group | OPEN, needed for the weights, not for the processing |
| Plan of section 4 | PROPOSED, to be decided point by point |
