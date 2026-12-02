# Step B2: composition study (review)

*Naming (2026-12-01): Part B steps renumbered (old B0–B9 = new B1–B10); regions renamed 2026-12-01: SR,
CC-comb (former comb CR), WC-tight (former WC with the SR cut), WC-comb (former WC); RS is now CC.*

**Main goal:** describe what the comb + hadB background is made of in the signal region and the three
control regions, in the model classes of step B1, so that the tuning (B5–B8) knows which differences its
parameters follow and which go into the transfer uncertainty u × D.

Status labels: OPEN, AGREED (decided, not implemented), DONE (implemented, tests pass). Last updated:
2026-12-02 (B2 rerun on the re-exported 16 tables, [B2.9](#b29-rerun-on-the-re-exported-tables-2026-12-02)). Before: 2026-12-01. MC only. "Yield" = PID-weighted comb + hadB
yield of the sample tables (e and μ, run1 and run2 summed unless stated), in the D_M window.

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
- **Distance D (AGREED):** fine classes, both B decays counted, with c, in the D_M window; three class
  sets reported now, the set is fixed at B6. **D(CC-comb, SR) = 7.07 % (all classes), 2.31 % (after N₁,
  N₂), 1.65 % (after the full model)** (2026-12-02, D_M window). ([B2.6](#b26-the-distance-d))
- **Band next to the SR (AGREED):** one band only, chosen later by merging `sig_bin` bins.
  ([B2.7](#b27-band-next-to-the-sr))
- **Code DONE:** `bbbar_model.composition`, `distance`, `leverage`, `write_composition_tables` →
  `csv_output/bbbar_composition_{shares,distances,leverage}.csv`; 16 tests.
- **All trees are without BCS** (user, 2026-12-01, including the `MC_*_comb` trees): BCS is applied in the
  notebooks (CC-comb export cells now do cut → BCS) and must be added to the tuning script (M6).
  ([B2.3](#b23-tuning-region-and-the-selection-chain))
- **Re-export DONE (user, 2026-12-02), B2 rerun DONE (2026-12-02).** 16 tables with `dm_region` and
  `sig_bin`. Every number of 2026-12-01 moved by at most 0.05 percentage points; the new results are the
  WC-tight columns. **WC-tight is close to WC-comb (D = 4.2 %) and far from the SR (D = 19.7 %; 8.2 %
  after the full model):** as a check of the SR its composition is that of a wrong-charge sample, not of
  the SR. ([B2.9](#b29-rerun-on-the-re-exported-tables-2026-12-02))
- **Two questions for the user (OPEN, 2026-12-02):** (1) no candidate of any table is in the D_M `gap`
  (1.85–1.855 and 1.885–1.9 GeV), while 0.8–1.0 % are in the sidebands; (2) after the BCS step was added
  to the CC-comb export cells, three of the four CC-comb tables are identical in yield to the old ones and
  only `run1_e_CC-comb` lost 1.25 % of its candidates. ([B2.9](#b29-rerun-on-the-re-exported-tables-2026-12-02))

## Big-picture tables

### Distance D between regions (%; both B decays, with c; D_M window; 16 tables of 2026-12-02)

| Classes counted as "not followed by the model" | SR – CC-comb | CC-comb – WC-comb | SR – WC-comb | SR – WC-tight | CC-comb – WC-tight | WC-tight – WC-comb |
|---|---|---|---|---|---|---|
| all classes | 7.07 | 16.28 | 16.70 | 19.65 | 19.49 | 4.25 |
| after floating N₁, N₂ (`no_N1N2`) | 2.31 | 14.78 | 14.90 | 18.36 | 18.33 | 4.20 |
| after the full model of step B1 (`no_model`: measured lines etc.) | 1.65 | 4.43 | 6.07 | 8.18 | 6.59 | 2.37 |
| same, e only / μ only | 1.14 / 3.67 | 4.19 / 4.53 | 5.12 / 8.05 | 7.25 / 10.10 | 6.45 / 6.47 | 2.46 / 2.21 |

The `no_model` remainder is almost only measured decay lines, whose σ_c the toys of M4/M5 cover. Full
table (per channel and view): `csv_output/bbbar_composition_distances.csv`. The values of 2026-12-01 (12
tables, all D_M together) are in [B2.9](#b29-rerun-on-the-re-exported-tables-2026-12-02).

### Which parameters move the transfers (first order; % per step of about one prior width; D_M window)

| Parameter (step) | CC-comb → SR | CC-comb → WC-comb | CC-comb → WC-tight |
|---|---|---|---|
| r_broad+gap (× 1.86) | −2.74 | +6.24 | +4.10 |
| N₁ (+10 %) | −1.81 | 0.00 | −0.17 |
| ε (+0.2) | +1.72 | +6.56 | +6.19 |
| a (+0.1) | +0.31 | +0.34 | +0.91 |
| N₂ (+0.13) | +0.22 | −1.75 | −1.59 |
| θ (+0.35) | +0.20 | −1.14 | −1.18 |
| non-resonant ν (+1) | +0.17 | +0.49 | +1.06 |
| r_s (+0.25) | −0.14 | −0.13 | −0.17 |
| r_SL (+0.05) | −0.04 | +1.45 | +1.89 |
| gap D/D\* (+1), η/ππ (+1) | +0.01, +0.02 | −0.22, −0.22 | +0.05, −0.60 |

N₁ does not change WC-comb / CC-comb: WC-comb cannot separate N₁ from an overall scale. The D₁ factor and
s_gap need the ntuples. Per channel: `csv_output/bbbar_composition_leverage.csv` (e.g. r_broad+gap
CC-comb → SR −2.2 % for e, −4.2 % for μ).

The class shares per region are the three tables of `docs/PLAN_B_BBBAR_MODEL.md`, section 3 (all
channels together, 12 tables of 2026-12-01; the CC-comb cells move by at most 0.1 with the new tables, and
WC-tight is not in them); per channel and D_M region: `csv_output/bbbar_composition_shares.csv`.

## Points

| # | Point | Status | Decision | Details |
|---|---|---|---|---|
| B2.1 | Region names | AGREED, DONE (2026-12-01) | SR, CC-comb, WC-tight, WC-comb | [B2.1](#b21-region-names) |
| B2.2 | Columns instead of cuts | AGREED, DONE (2026-12-01) | `dm_region`, `sig_bin` in the sample tables; the rule holds for later steps | [B2.2](#b22-columns-instead-of-cuts) |
| B2.3 | Tuning region and selection chain | DECIDED (user, 2026-12-01); notebooks DONE | `lgb_comb` → BCS, no `common_cut`; SR `lgb_tight` → BCS; all trees without BCS, BCS applied after the cut in the notebooks; tuning script: M6 | [B2.3](#b23-tuning-region-and-the-selection-chain) |
| B2.4 | WC-tight | AGREED (2026-12-01); MC exported (2026-12-02) | MC exported and used; data blind until B9 | [B2.4](#b24-wc-tight) |
| B2.5 | e and μ | AGREED (2026-12-01) | all outputs per lepton channel | [B2.5](#b25-e-and-μ) |
| B2.6 | Definition of D | AGREED (2026-12-01); in the D_M window since 2026-12-02 | fine classes, both B, with c, D_M window; three class sets now, fixed at B6 | [B2.6](#b26-the-distance-d) |
| B2.7 | Band next to the SR | AGREED (2026-12-01) | one band, from merged `sig_bin` bins | [B2.7](#b27-band-next-to-the-sr) |
| B2.8 | Missing inputs | re-export DONE (2026-12-02); rest OPEN | joint D × ℓ table and p\* per class (proposal); Σw² per mode | [B2.8](#b28-what-still-needs-the-ntuples) |
| B2.9 | Rerun on the re-exported tables | DONE (2026-12-02); two questions OPEN | numbers before/after; no `gap` candidates; BCS changed only `run1_e_CC-comb` | [B2.9](#b29-rerun-on-the-re-exported-tables-2026-12-02) |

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

- ~~The re-export of the 16 sample tables (4 regions × 2 channels × 2 runs) with `dm_region` and
  `sig_bin`~~: DONE by the user (commit of 2026-12-02), see [B2.9](#b29-rerun-on-the-re-exported-tables-2026-12-02).
- Proposal (not decided): a joint comb table (D-side class × lepton-side class, with the exact product
  weight) and p\*_ℓ / p\*_D per class, for the exact comb composition and the M3 slopes; a draft function
  exists in the session scratchpad (`b2/drafts/`).
- Correct statistical errors of D need Σw² per mode, not stored in the tables.

### B2.9 Rerun on the re-exported tables (2026-12-02)

*Context.* B2 was coded on the 12 old tables (no D_M split, no WC-tight). The user re-exported all 16
tables (4 regions × 2 channels × 2 runs) with `dm_region` and `sig_bin`, with every chain cut → BCS. This
point records what changed and what looks abnormal.

*What was run (2026-12-02).* `python3 scripts/tools/bbbar_model.py` (`write_composition_tables`: shares
for each `dm_region`, distances and leverage in the D_M window), then the three test suites. Tests:
38 / 15 / 16 pass after updating their data pins to the new tables: file count 12 → 16 and the region set
(WC-tight added) in `test_pdg_match.py` and `test_bbbar_model.py`; the run1 e CC-comb reference counts of
`test_decay_table.py` (exclusive candidates 17842 → 17676, 24149 → 23884, 56756 → 56188, 81145 → 80080,
6748 → 6684, 19272 → 19074; the wrong-order count 8 unchanged); the CC-comb shares of `test_share_table`
(measured hadronic comb D 23.8 → 23.9, N₁ PYTHIA same 39.7 → 39.6) and of `test_b2_composition`
(39.66 → 39.60; D(SR, CC-comb), all D_M, 0.0712 → 0.0709 and 0.0167 → 0.0166). No code changed.

*Facts.*

1. **Yields.** The 12 old tables have the same comb and hadB yields (candidates and Σw) in the new
   export, except `run1_e_CC-comb`: comb 171457 → 169314 candidates (−1.25 %), hadB 37762 → 37347
   (−1.10 %). The four WC-tight tables are new: comb + hadB Σw 73.2k (e) / 43.1k (μ) in the window.
2. **D_M regions.** 99.0–99.2 % of every table is in the window, 0.8–1.0 % in the sidebands, **none in
   the gap** (1.85 < D_M < 1.855 or 1.885 < D_M < 1.9). The code (`utilities.dm_region`) assigns 'gap'
   correctly, so the candidates in the gap seem to be removed before the export (by a D_M cut at ntuple or
   tree level?). Since the true-D peak is narrow, the gap strips, next to the window, should hold more
   candidates than the far sidebands. The window and the sideband compositions differ by D = 0.9–3.0 %
   (statistics of the sidebands are small).
3. **`sig_bin`.** SR and WC-tight are all in '≥ 0.3' (as `lgb_tight` requires); CC-comb (e, run1):
   64 % '< 0.1', 29 % '0.1–0.3', 7 % '≥ 0.3' of Σw.
4. **hadB fraction** (window): CC-comb 17.9 % (e) / 10.8 % (μ), SR 35.4 / 34.8 %, WC-comb 2.1 / 0.1 %,
   WC-tight 2.7 / 0.2 %.
5. **r_SL on the lepton side (with c, window):** WC-tight 56.0 % (e) / 74.0 % (μ), next to WC-comb 51.3 /
   68.9 %, CC-comb 23.0 / 43.7 %, SR 21.0 / 37.3 % (the 2026-12-01 values of B2.5 are unchanged).

*Before / after* (2026-12-01: 12 tables, all D_M together; 2026-12-02: 16 tables, D_M window; all
channels, 'both' view, with c):

| Quantity | 2026-12-01 | 2026-12-02 |
|---|---|---|
| D(SR, CC-comb): all / no_N1N2 / no_model | 7.12 / 2.33 / 1.67 % | 7.07 / 2.31 / 1.65 % |
| D(CC-comb, WC-comb): all / no_N1N2 / no_model | 16.30 / 14.79 / 4.42 % | 16.28 / 14.78 / 4.43 % |
| D(SR, WC-comb): all / no_N1N2 / no_model | 16.70 / 14.90 / 6.08 % | 16.70 / 14.90 / 6.07 % |
| D(SR, CC-comb) no_model, e / μ | 1.17 / 3.67 % | 1.14 / 3.67 % |
| CC-comb → SR: r_broad+gap, N₁, ε | −2.72, −1.82, +1.74 % | −2.74, −1.81, +1.72 % |
| CC-comb → WC-comb: r_broad+gap, ε, N₂ | +6.26, +6.58, −1.76 % | +6.24, +6.56, −1.75 % |
| CC-comb comb D share (raw): measured hadronic, N₁ PYTHIA same | 23.8, 39.7 % | 23.9, 39.6 % |

All other leverages moved by at most 0.02 percentage points. New: the WC-tight columns of the two
big-picture tables above.

*Reading.* The D_M window changes nothing visible (the sidebands are 1 % of the yield). WC-tight differs
from WC-comb mostly through the slope a (+0.57 % per 0.1), ν (+0.58 %) and r_broad+gap (−2.1 % per
step), i.e. through the multiplicity and the semileptonic gap modes; its distance to the SR (8.2 % after
the full model) is larger than that of CC-comb (1.65 %). For B9 this means: WC-tight tests the
extrapolation of the frozen model in the BDT (lgb_comb → lgb_tight) on wrong-charge events, not the SR
composition itself.

*Questions for the user (OPEN, 2026-12-02).*

1. **No D_M gap candidates.** Is there a D_M cut that removes 1.85–1.855 and 1.885–1.9 GeV before the
   export (reconstruction, tree production, or `offline_cut`; `offline_cut` in `utilities.py:85` has no
   D_M term)? If the gap is removed on purpose, `dm_region` only needs 'window' and 'sideband'; nothing in
   B2 changes.
2. **BCS in CC-comb.** The CC-comb export cells now apply `lgb_comb` → BCS (2026-12-01). If the
   `MC_*_comb` trees carry several candidates per event, every CC-comb table should have lost candidates;
   only `run1_e_CC-comb` did (−1.25 %), the three others are identical. Possible reasons: the other three
   old tables had been exported with BCS already, or only the run1 e tree was regenerated without BCS.
   This decides whether the BCS step in the tuning script (M6) changes anything for run1 μ and run2.

