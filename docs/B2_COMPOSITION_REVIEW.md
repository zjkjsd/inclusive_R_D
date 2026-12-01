# Step B2: composition study (review)

*Naming (2026-12-01): Part B steps renumbered (old B0–B9 = new B1–B10); regions renamed 2026-12-01: SR,
CC-comb (former comb CR), WC-tight (former WC with the SR cut), WC-comb (former WC); RS is now CC.*

**Main goal:** describe what the comb + hadB background is made of in the signal region and the three
control regions, in the model classes of step B1, so that the tuning (B5–B8) knows which differences its
parameters follow and which go into the transfer uncertainty u × D.

Status labels: OPEN, AGREED (decided, not implemented), DONE (implemented, tests pass). Last updated:
2026-12-01. MC only. "Yield" = PID-weighted comb + hadB yield of the sample tables (e and μ, run1 and
run2 summed unless stated).

## Summary

- **Regions renamed (AGREED, DONE 2026-12-01).** Charge of the reconstruction × BDT cut: **SR**
  (correct charge, `lgb_tight`), **CC-comb** (correct charge, `lgb_comb`: the tuning region), **WC-tight**
  (wrong charge, `lgb_tight`), **WC-comb** (wrong charge, `lgb_comb`). Code, file names, tags, notebooks
  and docs follow. ([B2.1](#b21-region-names))
- **Keep information as columns, not cuts (AGREED, DONE).** The sample tables carry `dm_region`
  (D_M window / sideband / gap) and `sig_bin` (sig_prob < 0.1, 0.1–0.3, ≥ 0.3). This rule applies to
  later steps too. ([B2.2](#b22-columns-instead-of-cuts))
- **Tuning region = `lgb_comb` → BCS (DECIDED by the user).** `common_cut` is dropped; later the tuned
  comb cut replaces `lgb_comb`. ([B2.3](#b23-tuning-region-and-the-selection-chain))
- **WC-tight:** its MC composition is exported and used like the other regions; its data stay blind
  until step B9. ([B2.4](#b24-wc-tight))
- **Per lepton channel (AGREED).** e and μ compositions differ strongly (lepton side of CC-comb: r_SL 23 %
  for e, 44 % for μ), so every B2 output is given per channel. ([B2.5](#b25-e-and-μ))
- **Distance D (AGREED):** fine classes, both B decays counted, with c, in the D_M window (when the
  tables have it); three class sets reported now, the set is fixed at B6. **D(CC-comb, SR) = 7.1 % (all
  classes), 2.3 % (after N₁, N₂), 1.7 % (after the full model).** ([B2.6](#b26-the-distance-d))
- **Band next to the SR (AGREED):** one band only, chosen later by merging `sig_bin` bins.
  ([B2.7](#b27-band-next-to-the-sr))
- **Code DONE:** `bbbar_model.composition`, `distance`, `leverage`, `write_composition_tables` →
  `csv_output/bbbar_composition_{shares,distances,leverage}.csv`; 16 tests.
- **All trees are without BCS** (user, 2026-12-01, including the `MC_*_comb` trees): BCS is applied in the
  notebooks (CC-comb export cells now do cut → BCS) and must be added to the tuning script (M6).
  ([B2.3](#b23-tuning-region-and-the-selection-chain))
- **Waiting for the user:** the re-export of the sample tables (16 files with `dm_region` and `sig_bin`,
  WC-tight added, BCS everywhere).

## Big-picture tables

### Distance D between regions (%; both B decays, with c; current tables, D_M window not yet separable)

| Classes counted as "not followed by the model" | SR – CC-comb | CC-comb – WC-comb | SR – WC-comb |
|---|---|---|---|
| all classes | 7.12 | 16.30 | 16.70 |
| after floating N₁, N₂ (`no_N1N2`) | 2.33 | 14.79 | 14.90 |
| after the full model of step B1 (`no_model`: measured lines etc.) | 1.67 | 4.42 | 6.08 |
| same, e only / μ only | 1.17 / 3.67 | 4.17 / 4.54 | 5.13 / 8.06 |

The `no_model` remainder is almost only measured decay lines, whose σ_c the toys of M4/M5 cover. Full
table (per channel and view): `csv_output/bbbar_composition_distances.csv`.

### Which parameters move the transfers (first order; % per step of about one prior width)

| Parameter (step) | CC-comb → SR | CC-comb → WC-comb |
|---|---|---|
| r_broad+gap (× 1.86) | −2.72 | +6.26 |
| N₁ (+10 %) | −1.82 | 0.00 |
| ε (+0.2) | +1.74 | +6.58 |
| a (+0.1) | +0.30 | +0.32 |
| N₂ (+0.13) | +0.22 | −1.76 |
| θ (+0.35) | +0.20 | −1.14 |
| non-resonant ν (+1) | +0.18 | +0.49 |
| r_s (+0.25) | −0.13 | −0.13 |
| r_SL (+0.05) | −0.04 | +1.45 |
| gap D/D\* (+1), η/ππ (+1) | +0.02, +0.01 | −0.22, −0.24 |

N₁ does not change WC-comb / CC-comb: WC-comb cannot separate N₁ from an overall scale. The D₁ factor and
s_gap need the ntuples. Per channel: `csv_output/bbbar_composition_leverage.csv` (e.g. r_broad+gap
CC-comb → SR −2.2 % for e, −4.2 % for μ).

The class shares per region are the three tables of `docs/PLAN_B_BBBAR_MODEL.md`, section 3 (all
channels together); per channel and D_M region: `csv_output/bbbar_composition_shares.csv`.

## Points

| # | Point | Status | Decision | Details |
|---|---|---|---|---|
| B2.1 | Region names | AGREED, DONE (2026-12-01) | SR, CC-comb, WC-tight, WC-comb | [B2.1](#b21-region-names) |
| B2.2 | Columns instead of cuts | AGREED, DONE (2026-12-01) | `dm_region`, `sig_bin` in the sample tables; the rule holds for later steps | [B2.2](#b22-columns-instead-of-cuts) |
| B2.3 | Tuning region and selection chain | DECIDED (user, 2026-12-01); notebooks DONE | `lgb_comb` → BCS, no `common_cut`; SR `lgb_tight` → BCS; all trees without BCS, BCS applied after the cut in the notebooks; tuning script: M6 | [B2.3](#b23-tuning-region-and-the-selection-chain) |
| B2.4 | WC-tight | AGREED (2026-12-01) | MC exported and used; data blind until B9 | [B2.4](#b24-wc-tight) |
| B2.5 | e and μ | AGREED (2026-12-01) | all outputs per lepton channel | [B2.5](#b25-e-and-μ) |
| B2.6 | Definition of D | AGREED (2026-12-01) | fine classes, both B, with c, D_M window; three class sets now, fixed at B6 | [B2.6](#b26-the-distance-d) |
| B2.7 | Band next to the SR | AGREED (2026-12-01) | one band, from merged `sig_bin` bins | [B2.7](#b27-band-next-to-the-sr) |
| B2.8 | Missing inputs | OPEN | re-export (16 tables); joint D × ℓ table and p\* per class (proposal) | [B2.8](#b28-what-still-needs-the-ntuples) |

# Details

### B2.1 Region names

*Context.* Two kinds of control region exist: by BDT cut and by the charge of the reconstruction, so
"CR" alone was ambiguous (user, 2026-12-01). *Decision (2026-12-01):* one signal region and three
control regions: SR (correct charge, `lgb_tight`), CC-comb (correct charge, `lgb_comb`), WC-tight (wrong
charge, `lgb_tight`), WC-comb (wrong charge, `lgb_comb`); "comb" rather than "sideband" because the D_M
sidebands live in the same tables. *Implemented:* `pdg_match.REGIONS` and `_region` (old tags are still
read), the 8 control-region tables renamed (`bbbar_modes_<run>_<ch>_CC-comb.csv`, `..._WC-comb.csv`,
tag column updated), tests, notebooks (export tags; a WC-tight export added to the four WC notebooks),
all docs.

### B2.2 Columns instead of cuts

*Context.* Cutting the D_M sidebands away loses information that may be useful later (user,
2026-12-01). *Decision:* keep such information as a column; applies to future steps too.
*Implemented:* `utilities.export_bbbar_decay_mode_tables` splits every table by `dm_region` ('window'
1.855 < D_M < 1.885, 'sideband' D_M < 1.85 or > 1.9, 'gap' in between) and `sig_bin` (sig_prob < 0.1,
0.1–0.3, ≥ 0.3); `decay_mode_table` takes group columns; `bbbar_model.class_shares` and
`load_classified` take a `dm_region` filter. The 12 existing tables have neither column (read as
'all') until the re-export. Tests in `test_decay_table.py`.

### B2.3 Tuning region and the selection chain

*Decision (user, 2026-12-01):* the tuning region is `lgb_comb` → BCS (later the tuned comb cut → BCS);
`common_cut` is dropped (still in `5_BBbkg_weights_optuna_minuit.py`: to remove in M6). All sample tables
follow cut → BCS; the `MC_*_loose` trees of `Samples/4S_{run}_deimos_BDT_{ch}_3.root` were regenerated
without BCS (user, 2026-12-01; PLAN_A corrected), so the SR tables are `lgb_tight` → BCS.

*Question and answer (2026-12-01).* The CC-comb export (`Notebooks/Plotting/6_Plot_BBbkg_*`, cell 2–3) read
the `MC_*_comb` tree and applied no BCS itself, and the tuning script reads the same trees; the records said
these trees were "`lgb_comb`, then BCS". The user: **all trees were regenerated without BCS, the comb trees
included.** *Implemented (2026-12-01):* the CC-comb loading cell of the four `6_Plot_BBbkg_*` notebooks now
computes the derived variables and applies `util.apply_mva_bcs(..., lgb_comb, library=None)` (the cut on
the stored probabilities, then BCS on the minimum `B_D_ReChi2`) to MC and data. The existing CC-comb tables
may predate or postdate the regeneration; the re-export settles it. To do in M6: the same BCS step in
`scripts/5_BBbkg_weights_optuna_minuit.py` (together with dropping `common_cut` and the old fakeD
factors).

### B2.4 WC-tight

*Context.* The records listed the MC composition of WC with the SR cut under B2 but also called that
sample the blind check of B9. *Decision (2026-12-01):* its MC composition is exported and used like the
other regions; its data are not looked at before B9. *Implemented:* an MC-only export cell in the four
`5_Plot_WC_*` notebooks.

### B2.5 e and μ

*Facts (2026-12-01, 12 tables, with c).* D(e, μ) over all classes: 11.8 % (CC-comb), 10.6 % (SR), 9.2 %
(WC-comb). On the lepton side, r_SL is 23.0 % (e) against 43.7 % (μ) in CC-comb, 21.0 / 37.3 % in the SR,
51.3 / 68.9 % in WC-comb; hadB is 18.1 % (e) against 10.9 % (μ) of the CC-comb events. Likely reason: the
muon momentum threshold (0.6 against 0.3 GeV) removes soft cascade leptons. run1 against run2: D = 1.5 /
3.1 / 1.1 % (CC-comb / SR / WC-comb); largest single difference SR r_SL 15.0 against 17.4 % (e), cause
unknown (MC campaign, BDT response or PID weights). *Decision (2026-12-01):* every B2 output per lepton
channel (the tuning is per channel already); runs summed.

### B2.6 The distance D

*Context, in short.* The model only corrects differences between regions that its parameters follow (a
free N₁ follows a different PYTHIA single-charm fraction). Differences in classes that no parameter
follows can bias the prediction carried from CC-comb to the SR. D(X, Y) = √Σ (f_X,c − f_Y,c)² over those
classes summarizes them in one number; at B6 a cross-prediction between two regions measures the miss per
unit D (u), and the SR uncertainty is then u × D(CC-comb, SR) (docs/B_DESIGN_REVIEW.md, target of the CR
cut optimization). The user asked for this explanation on 2026-12-01.

*Decision (2026-12-01):* fractions over the whole comb + hadB yield of a region at the finest class level
(`bbbar_model.CLASSES`), both B decays of comb counted ('both' view), with the nominal c, in the D_M
window once the tables carry it, not renormalized inside a class set. Three class sets are reported now
(`CLASS_SETS`): `all`; `no_N1N2` (classes not scaled by N₁ or N₂); `no_model` (classes with no model
parameter: measured lines, charmless, X_uℓν, ...). The set is fixed at B6 together with the model. The
facts of 2026-12-01 used group-level sets (D(CC-comb, SR) 3.05 % for "after N₁, N₂"); the class-level set
gives 2.33 %.

### B2.7 Band next to the SR

*Facts.* The BDT probabilities sum to 1, so `combinatorial_prob > 0.5` (inside `lgb_comb`) forces
`sig_prob < 0.5`; a band that reaches the SR edge (0.52) would need a looser comb cut. *Decision
(2026-12-01):* one band only (few slices: statistics), chosen later by merging the coarse `sig_bin` bins
of the tables; a band touching the SR is a question for B7 (CC-comb cut optimization).

### B2.8 What still needs the ntuples

- The re-export of the 16 sample tables (4 regions × 2 channels × 2 runs) with `dm_region` and
  `sig_bin` (notebook cells ready, overwrite on).
- Proposal (not decided): a joint comb table (D-side class × lepton-side class, with the exact product
  weight) and p\*_ℓ / p\*_D per class, for the exact comb composition and the M3 slopes; a draft function
  exists in the session scratchpad (`b2/drafts/`).
- Correct statistical errors of D need Σw² per mode, not stored in the tables.
