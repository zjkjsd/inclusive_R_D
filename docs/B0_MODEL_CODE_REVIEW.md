# B0 model code: review record (M1–M6)

Coding of the BBbar background model decided in B0 piece 4 (`docs/B0_PIECE4_REVIEW.md`): the line lookup
and model classes, the parameterized weights, the gap-shape proxy, the source model and toys of the c, their
propagation into the SR prior, and the loader hook. Same conventions as the piece-3 and piece-4 records:
every point opens with a short *context* paragraph, then facts, options with a recommendation, and the
decision; a decision is entered only after it was discussed and agreed. Status labels: OPEN, AGREED
(decided, not implemented), DONE (implemented, tests pass).

Last updated: 2026-11-30 (M1 decided and implemented; the user's comments on the scope recorded in 3.1).

Line numbers refer to `Samples/dec/DECAY_BELLE2_rel08.DEC`. "Yield" means the PID-weighted comb + hadB
yield of the 12 sample tables `csv_output/bbbar_modes_*.csv` (e and μ, run1 and run2 summed), per region
(comb CR, SR = `lgb_tight`, WC = wrong charge with the comb cut) and table (comb D side, comb ℓ side, hadB).

## 1. Decisions

| # | Point | Status | Decision and current values |
|---|---|---|---|
| – | Order and code layout | AGREED (2026-11-28), section 3.0 | order M1 → M2 → M3 (decision, probably deferred) → B1 on the mode tables → M4 → M5 → M6; modules `scripts/tools/bbbar_model.py` (M1, M2, M3 hook, B1 composition) and `scripts/tools/bbbar_toys.py` (M4, M5); inputs and outputs in section 2; tests `scripts/tests/test_bbbar_model.py`, `test_bbbar_toys.py`; merged into `utilities.py` once B0 is complete (piece 5) |
| M1 | Line lookup and model class per B decay | AGREED (2026-11-30); DONE (2026-11-30, `scripts/tools/bbbar_model.py`, 9 tests), section 3.1 | **(a)** key = (signed flavor, `mode_key` of the stored order without trailing photons) into `b_mode_pdg_table.csv`, c from the decay's **own** row (anti-B rows included; not from the partner, not `dmID`); precedence veto → semileptonic → inclusive → measured (by `how`) → θ family → N₂ D_s class → N₂ → N₁ → charmless; flavor-unknown exclusive decays (same order in both blocks) take the BF-weighted mean of the B⁰ and B̄⁰ rows (changed from "the B⁰ row" on 2026-11-30; the rows agree for 509 of 515 such final states and all 57 in the samples); truncated 7-slot lists classified by stored content and flagged; ψ(3770) lines in N₂ (593/594 stay measured, isospin); b → u W(→ cs̄) lines in N₁ by content; B⁰ → D_sD_s in the D_s class; D_s(\*)Kℓν fixed PDG c, no parameter; X_uℓν, charmless τ and X_s weight 1, no parameter, not under the slope a. **(b)** the toys draw by class: measured hadronic (exact, product, nonres, isospin, external; node lines through their inputs), the r_SL lines (D, D\*, D₁, D₂\* ℓν), τ lines (R and partner as separate sources), charmless lines (1 ± 1 or limit/2 ± limit/2, truncated at 0); not drawn: N₁/N₂ lines (half_limit and limit ones included; nominal weight N × c), broad D\*\* and all gap lines (the PDG π⁺π⁻ lines included), X_uℓν; N₁/N₂ lines feeding a remainder keep the remainder at its nominal value (0.012 % of the yield); r_SL prior vs drawn σ_c overlap revisited at B3. **(c)** charmonium-only decays stay in N₂; the N₂ prior was fitted to ≥ 2 open charm only (mismatch 0.71 % of B decays, 0.027 % of the yield; recorded). **(d)** weights act on comb (product over its two B decays) and hadB (its B) only; subject to change: applying them to every component in the tuning regions (user's point, 2026-11-30), provided the same weights enter the SR templates (B9); the component scope is a parameter of the code |
| M2 | Parameterized weights: r_SL, r_broad+gap, 4.7 composition nuisances, ε (R from truth with the M1 rule), θ, D₁ table | OPEN | – |
| M3 | Gap-shape proxy (4.7 d) | OPEN | – |
| M4 | Source model of the c and toy generator (4.2) | OPEN | – |
| M5 | Propagation through the linearized tuning; eigen-NPs | OPEN | – |
| M6 | Loader hook (class codes at load time), adapter for `5_BBbkg_weights_optuna_minuit.py` | OPEN | – (to do there: drop the obsolete fakeD factors 0.87 / 1.0, user 2026-11-30) |

## 2. Input and output files

| File | Exists | Role |
|---|---|---|
| `Samples/dec/DECAY_BELLE2_rel08.DEC`, `evt_rel08.pdl` | yes | decay file and particle list (lines, daughters, BF_MC) |
| `Samples/dec/pdg_bf_B_2026.json`, `pdg_exceptions.json` | yes | cached PDG values and the 166 hand corrections; `pdg_match.py` turns them into the c |
| `csv_output/b_mode_pdg_table.csv` | yes | one row per (B flavor, final state): c, σ_c, class, PDG ids, decay-file lines; M1 looks every exclusive B decay up here |
| `csv_output/b_mode_pdg_nodes.csv`, `b_mode_isospin_check.csv`, `b_mode_pdg_review.csv` | yes | node totals and feeders (M4 remainders), isospin pairs, review list |
| `csv_output/bbbar_modes_*.csv` (12) | yes | yields per decay mode and side (comb CR, WC, SR); test data of M1–M5 and input of B1 |
| `Samples/mc_truth/truth_{mixed,charged}.root` | yes | generator truth of B decays (12 slots, no kinematics): R for ε, class tests |
| `Samples/dec/c_common_sources.json` | to create (M4) | hand-written common components of 4.2 (BaBar ≈ 6 %, φπ rescaling, D-species BFs, f₀₀/f₊₋, B⁰/B⁺ semileptonic correlation, D_s0\* 20 %, r_s with the externals), each with rows, size and source |
| `csv_output/b_mode_c_sources.csv` | to create (M4), written by `pdg_match.py` | each c as a sum of named sources (row, source, coefficient): e/μ, conjugates, shared PDG entries, isospin copies, node remainders, LHCb externals |
| `csv_output/bbbar_composition_*.csv` | to create (B1) | model-class fractions per region and the distances D(X, Y) |
| toy and eigen-NP output | to create (M5) | name and place fixed in M5 |

## 3. Discussion record

### 3.0 Order and code layout (2026-11-27, agreed 2026-11-28)

*Context.* Piece 4 decided the model; its weights, parameters and toys are still to be coded, and B1 (the
composition study) needs the class codes. This point fixes the order of the coding points and where the code
lives.

Facts that decided it: no lookup from an event to its decay-file row existed (the tuning keys on `dmID`), so
the class function comes first; the scratch source model of 4.2 (session scratchpad of 2026-11-24, `p42/`)
is gone and must be rebuilt as a committed file (targets in piece-4 section 2.3: every σ_c within 3 %,
transfers CR → SR 0.38 %, CR → WC 0.81 %, yield 1.26 / 1.34 / 1.66 %); the mode tables hold per-side
marginals only (the comb product weight is exact only on the ntuples); the truth files have no kinematics
and no D₁ decays; propagating the toys needs the B4 tuning, while drawing them does not.

**Decision (2026-11-28): the proposed order and layout, AGREED** (section 1). The same day
`Notebooks/Plotting/csv_output/` moved to `csv_output/` at the repository root (user's request; paths
updated everywhere, outputs unchanged), and `truth_b_decays_summary.csv` was refreshed with the current c
(it dated from 2026-11-20; lower-vertex D± X after c: B⁰ 45.35 → 46.64 %, B⁺ 7.35 → 6.67 %; the N₂/r_s fit
unchanged). First-order consequence for 4.3: the BaBar-matching ε becomes about 0.46 (B⁰, was 0.40) and 0.17
(B⁺, was 0.13) on the D± numbers; to be redone in M2.

### 3.1 M1: line lookup and model class per B decay (opened 2026-11-30)

*Context.* Every piece-4 weight acts on a class of B decays: a c on an exclusive line, N₁/N₂/r_s on the
unmeasured decays, ε/θ/D₁ inside them, r_SL and r_broad+gap on the semileptonic ones. M1 is the function
that turns one B decay of an event (side, b_abs, 7-slot daughter list) into its decay-file row, nominal c
and model class; the weights (M2), the toys (M4) and the B1 composition read its output. The current tuning
has none: it keys on `dmID` = |product of the daughter PDG codes|.

*Facts (2026-11-30; five agents, every BF and yield number recomputed by an independent script that agreed
to 0.1 point; scripts in the session scratchpad `m1/`).*

1. The lookup exists in pieces: `decay_table.classify_decays` decides exclusive or PYTHIA; the row is
   `mode_key` of the stored order (trailing photons removed) in `pdg_match.table_lookup`. Every exclusive
   decay of the 12 tables (932,590 of 1,547,040 weighted candidates) finds its row; the classifier's line is
   in the row's `dec_lines` for 100 % of the weight.
2. `dmID` cannot be the key: sign loss merges signed daughter sets that are different table rows for 19.6 %
   of the yield (e.g. 52790073 = D\*⁻K̄⁰D⁺ and D\*⁻K⁰D⁺); 28 rows overflow int64; one photon handled, ≥ 2
   photons on 1.9 % of the yield.
3. Anti-B rows: B⁻ line 5892 has c 0.194, its partner 4345 c 0.494, with the same BF × c; the B⁻ block swaps
   the two BFs (decay-file issue 1.3). `cp_transfer` gets this right in the table, so the c is read from the
   decay's own row.
4. Neutral B of unknown flavor: exclusive 0.33 % of the yield (57 modes, the B⁰ and B̄⁰ rows have the same c
   for all of them); PYTHIA neutral decays never have a flavor (42 % of the neutral yield), which ε does not
   need (for a neutral B "same" = D±/D\*± whatever the sign).
5. Truncated 7-slot lists: full or truncated 5.0 % of the yield, all PYTHIA (the longest exclusive line has
   6 daughters; in truth photons always come last). N₁ → N₂ changes in 2 of 20,503 truth decays when cut at
   7 slots; estimated class changes ≤ 0.055 % of any table's yield.
6. With the precedence of the decision every row with BF > 0 has exactly one class. Shares per class:
   B decays from generator truth (raw / with c), and yield per region and table (raw / with nominal c, %
   of the column; c of each side's own B, parameters at 1; the comb product weight needs the ntuples):

| Class | B⁰ decays, % (raw / c) | B⁺ decays, % (raw / c) | CR comb D | CR comb ℓ | CR hadB | SR comb D | SR comb ℓ | SR hadB | WC comb D | WC comb ℓ | WC hadB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| measured hadronic (exact, product, node, nonres, isospin, external) | 22.25 / 18.08 | 25.59 / 20.62 | 23.8 / 20.4 | 16.3 / 13.3 | 46.7 / 39.2 | 18.4 / 15.9 | 12.7 / 10.3 | 60.4 / 54.2 | 22.2 / 17.7 | 8.7 / 6.7 | 24.8 / 19.6 |
| N₁ exclusive | 0.80 / 0.80 | 0.90 / 0.61 | 0.5 / 0.4 | 0.4 / 0.4 | 0.1 / 0.1 | 0.1 / 0.1 | 0.2 / 0.2 | 0.1 / 0.1 | 0.8 / 0.7 | 0.1 / 0.1 | 0.8 / 0.7 |
| N₁ PYTHIA, ε "same" | 30.51 / 30.51 | 28.38 / 28.38 | 39.7 / 41.4 | 23.9 / 24.7 | 4.6 / 5.3 | 35.6 / 36.8 | 22.4 / 23.3 | 2.0 / 2.3 | 43.2 / 45.9 | 6.4 / 6.6 | 47.9 / 50.5 |
| N₁ PYTHIA, ε "other" | 5.24 / 5.24 | 3.95 / 3.95 | 3.1 / 3.2 | 2.4 / 2.5 | 0.4 / 0.5 | 3.0 / 3.1 | 2.4 / 2.5 | 0.2 / 0.2 | 7.3 / 7.7 | 0.8 / 0.8 | 3.9 / 4.1 |
| N₁ PYTHIA, rest (D_s, charm baryon) | 4.59 / 4.59 | 3.84 / 3.84 | 0.0 / 0.0 | 1.9 / 1.9 | 0.0 / 0.0 | 0.0 / 0.0 | 2.0 / 2.1 | 0.0 / 0.0 | 0.0 / 0.0 | 0.6 / 0.6 | 0.0 / 0.0 |
| N₂ exclusive, θ family (D(\*)D̄(\*)K\*) | 2.73 / 2.73 | 2.70 / 2.70 | 8.3 / 8.6 | 2.5 / 2.6 | 14.1 / 16.0 | 9.6 / 9.9 | 2.5 / 2.6 | 10.7 / 12.3 | 5.0 / 5.3 | 1.6 / 1.6 | 4.2 / 4.5 |
| N₂ exclusive, D_s class (D_s(\*)Dππ, D_sD_s) | 1.49 / 1.49 | 1.46 / 1.46 | 2.6 / 2.7 | 1.5 / 1.5 | 7.0 / 8.0 | 2.1 / 2.2 | 1.4 / 1.4 | 5.1 / 5.9 | 4.0 / 4.2 | 0.8 / 0.9 | 4.3 / 4.5 |
| N₂ exclusive, other (charmonium, ψ(3770), …) | 0.59 / 0.55 | 0.63 / 0.63 | 0.5 / 0.5 | 0.2 / 0.2 | 1.6 / 1.8 | 0.6 / 0.6 | 0.2 / 0.2 | 0.9 / 1.1 | 0.3 / 0.4 | 0.1 / 0.1 | 0.3 / 0.3 |
| N₂ PYTHIA (D_s class included) | 6.50 / 6.50 | 5.82 / 5.82 | 13.8 / 14.5 | 4.9 / 5.1 | 24.8 / 28.2 | 17.1 / 17.7 | 5.1 / 5.3 | 19.8 / 22.8 | 10.1 / 10.7 | 3.3 / 3.4 | 7.8 / 8.2 |
| r_SL: D, D\*, D₁, D₂\* ℓν | 16.61 / 15.79 | 17.89 / 17.01 | 3.6 / 3.6 | 34.3 / 33.7 | 0.1 / 0.1 | 6.7 / 6.7 | 38.5 / 38.1 | 0.1 / 0.1 | 3.0 / 3.0 | 60.3 / 58.5 | 0.5 / 0.5 |
| τ lines with r_SL partners | 2.27 / 1.97 | 2.44 / 2.14 | 2.3 / 2.1 | 3.5 / 3.1 | 0.2 / 0.2 | 4.3 / 4.0 | 5.3 / 4.9 | 0.3 / 0.3 | 2.1 / 1.8 | 3.6 / 3.2 | 2.9 / 2.5 |
| r_broad+gap: broad D\*\* ℓν and their τ | 1.87 / 0.70 | 1.96 / 0.73 | 0.8 / 0.2 | 3.3 / 1.3 | 0.1 / 0.0 | 1.3 / 0.3 | 3.0 / 1.1 | 0.1 / 0.0 | 1.0 / 0.2 | 5.4 / 2.3 | 1.0 / 0.2 |
| r_broad+gap: gap D(\*)η | 0.88 / 3.56 | 0.78 / 3.57 | 0.5 / 2.0 | 1.8 / 7.7 | 0.1 / 0.5 | 0.6 / 2.5 | 1.5 / 6.5 | 0.1 / 0.6 | 0.4 / 1.9 | 2.8 / 12.1 | 0.9 / 4.0 |
| r_broad+gap: gap D(\*)ππ | 0.57 / 0.52 | 0.62 / 0.59 | 0.2 / 0.2 | 1.0 / 1.0 | 0.0 / 0.0 | 0.2 / 0.2 | 0.8 / 0.8 | 0.0 / 0.0 | 0.3 / 0.3 | 1.7 / 1.6 | 0.5 / 0.4 |
| r_broad+gap: gap non-resonant D(\*)π (masked, c = 0) | 0.53 / 0.00 | 0.61 / 0.00 | 0.2 / 0.0 | 1.2 / 0.0 | 0.0 / 0.0 | 0.2 / 0.0 | 1.2 / 0.0 | 0.0 / 0.0 | 0.2 / 0.0 | 2.2 / 0.0 | 0.2 / 0.0 |
| other (charmless, X_uℓν, D_sKℓν, X_s, vetoed) | 2.58 / 2.31 | 2.42 / 2.31 | 0.1 / 0.1 | 1.0 / 1.0 | 0.0 / 0.0 | 0.1 / 0.1 | 0.9 / 0.9 | 0.0 / 0.0 | 0.1 / 0.1 | 1.5 / 1.5 | 0.0 / 0.0 |
| sum | | | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |

7. Points where the records were silent or contradicted each other: every unmeasured hadronic line has
   c = 1 ± 1 in the table (piece-3 3.6), while 4.1 does not draw the N₁/N₂ lines (they carry σ on 8.2 % of
   the yield, 212 rows; the charmless lines to be drawn are 0.005 %); which σ_c the toys draw (the 4.1 list
   predates `override` and `ratio`; the PDG-measured gap π⁺π⁻ lines 379/403, 383/407, 4011/4038, 4015/4042
   are `exact`/`node`; broad D\*\*ℓν has σ_c, e.g. D₀\* 0.221 ± 0.276, besides the 86 % r_broad+gap prior;
   half_limit N₁/N₂ lines 4319 D̄₁⁰ρ⁺ c 0.188, 523–526, 2090); N₁/N₂ lines feeding a total whose remainder
   was computed with them at c = 1 (449, 458, 459, 495, 737, 4080, 4108, …; 22 rows, 0.012 % of the yield);
   ψ(3770)K\* lines in N₂ by decision 3.3 but "keep c = 1 ± 1" in the 4.4 text (and 593/594 are measured,
   isospin c 0.503); the N₂ prior fitted to ≥ 2 open charm only (`truth_analysis.py`) while the class
   holds charmonium-only decays (0.71 % of B decays in truth, not the 0.45 % of piece-3 3.6; 0.027 % of the
   yield); no parameter stated for D_s(\*)Kℓν (B⁺ only, 0.03 %), X_uℓν (0.37 %), charmless τ and X_s (≈ 0).

*Options (presented 2026-11-30).* (M1-a) the lookup and class map as in the decision (no alternative
recommended); (M1-b) (i) draw by class as in the decision; (ii) also draw broad D\*\* σ_c (double counting
with r_broad+gap); (iii) do not draw the r_SL-class σ_c (loses the D/D\*/D\*\* composition in the
transfers, which matters for CR → WC); (M1-c) (i) keep charmonium-only decays in N₂ and record the
mismatch; (ii) move them to N₁ or to weight 1; (M1-d) (i) weights on comb and hadB only; (ii) the c on every
component now (double counting with the SR template normalizations before B9).

**Decision (2026-11-30): M1-a, M1-b (i), M1-c (i), M1-d (i), AGREED.** Reasons: the table key has none of
the `dmID` problems and reproduces every exclusive decay; drawing by class follows the records (4.1 point
(3), the 4.7 note, decision 3.3) and avoids drawing the same rate twice through a σ_c and a class parameter;
the remaining r_SL overlap disappears if B3 makes r_SL free and is listed otherwise; moving charmonium out of
N₂ would reopen 3.3 for a 0.027 % effect; comb and hadB are the components whose B decays the current tuning
already weights.

*User's note on M1-d (2026-11-30).* The tuning uses only control-region data and MC, so if the model is
right it should apply to every event there, not to some components, and the MC should then describe the data
better. Kept as a possible change; the condition (agreed in the discussion) is that the same weights enter the
SR templates at B9, so that CR, WC and SR MC are treated alike; only the candidate's own B can be weighted
for the non-comb components (their other B is not stored); fakeD, fakeL, fakeTracks and continuum have no
reliable B truth. The code takes the component scope as a parameter.

*User's comments on the scope (2026-11-30, after the decision).*
1. The same weights must reach the SR templates: agreed.
2. Truth of the other B outside comb: the reconstruction stores truth only for explicitly reconstructed
   particles; for comb the D and the lepton come from different B, so both daughter lists exist; for the
   other components the second B is fully inclusive and its truth is not stored. More variables can be added
   at the next reprocessing if needed. Question: does the inclusive second B need reweighting? *View given
   (not a decision):* (a) its decays are not selected (unlike the two B of comb, which must make the D and the
   lepton), so a weight there must change only the composition, not the rate: per B flavor the weights must
   average to 1 over all decays (Σ BF·w = 1 at generator level), otherwise a template's normalization moves for
   no physical reason; our model is not rate-conserving by construction (N₁ free, no unitarity rescaling, 4.1
   c1), so a normalized version would be needed; (b) what it changes is everything built from the rest of the
   event: the ROE variables (nROE in the tuning, `kinematic-2d-plus-roe`), the event-shape inputs of the BDTs
   (continuum suppression variables) and so the efficiency per tag-decay class; (c) the size can be estimated
   with comb, where the ℓ-side B plays the role of the inclusive B; a shape change of the ROE variables there
   is the expected effect for the other components; (d) if it matters, the daughter list of the second B for
   all components goes into `docs/NEXT_REPROCESSING.md`, and the normalized weights become part of the global
   weight set of B9 (like the 4.8 HAMMER weights, which also act on both B). *User (2026-11-30):* the second
   B enters only the ROE and the BDT efficiency, not the two fit variables directly, so the effect is minor:
   a **possible future improvement**, not an issue to solve now.
3. Ultimately one model for BBbar events and possibly a simpler one for continuum; generator truth for
   fakeD, fakeL and fakeTracks can be added if needed. *User (2026-11-30):* the focus is the BBbar
   background; continuum and the other components get a simple model or are taken as described by the MC.
4. The fakeD scale factors 0.87 (run1) and 1.0 (run2) are obsolete (old, inconsistent between the runs; one
   reason for Part A): not used any more; the fakeD normalization is to be re-measured with the tuned SR cut.
   Plan B.3 updated; the factors are still hard-coded in `5_BBbkg_weights_optuna_minuit.py` (to remove in M6).

*Implemented (2026-11-30).* `scripts/tools/bbbar_model.py`:
- `ModelTable`: reads `b_mode_pdg_table.csv` and gives every row its model class (`classify_table_rows`,
  precedence of the decision), the parameters that scale it (`m_param`) and the toy rule (`m_draw`: yes,
  inputs for node remainders, ratio for τ lines, no); lookup by (signed flavor, `mode_key`).
- `classify_lists(d, b_abs)`: exclusive or PYTHIA from `decay_table.classify_decays`; exclusive decays get
  their own row (key without trailing PHOTOS photons; flavor-unknown: the B⁰ row, with a warning if the
  B̄⁰ row has another c); PYTHIA decays get N₂ (≥ 2 open charm or a charmonium; D_s class if a D_s(\*)), N₁
  same / other (exactly one open-charm hadron and it is a D or D\*: charged D for a neutral B, neutral D for
  a charged B = same) / rest, or charmless.
- `classify_side` (ntuple columns), `classify_samples` (scope parameter, default comb both B and hadB its B),
  `classify_mode_tables`, `class_shares` (the share table, raw or with c).
- `scripts/tests/test_bbbar_model.py`, 9 tests: class counts of fact 6, the θ family and its direct/rest
  split against the line list of 4.4 (and the 24 conjugate rows), single lines of every class, the toy rules
  (N₁/N₂ rows carry σ but are not drawn; 4319 is N₁ × 0.188; gap π⁺π⁻ lines not drawn), the own-row c of
  5892, flavor-ambiguous decays, the ε rule on synthetic PYTHIA lists, the ntuple wrapper and the scope
  against the table path, and the share table (all 16 × 9 cells of fact 6, raw and with c, reproduced to the
  0.05 rounding; 10 cells in the test). 38 + 15 older tests pass.
- While implementing: the θ "direct" share first used D± or D\*±; 4.4 says D± (411) only (10 direct, 14
  rest rows), corrected before any result was recorded.

*Finding (2026-11-30): flavor-ambiguous final states with different c.* 515 neutral final states are listed
in the same daughter order in both blocks (truly flavor-ambiguous for the classifier); for 509 the two rows
have the same c, for 6 they differ: ρ⁻b₁⁺ / ρ⁺b₁⁻ (1810, 1811 and 3620, 3621: c 1 against 0.234, half_limit),
π∓K±K̄⁰ (1075, 1076 / 2885, 2886: node 3.11 against 1), K∓K\*⁰π± (1215, 1217 / 3025, 3027: node 0.641 against
1). All charmless, BF ~ 10⁻⁶, none in the 12 sample tables (the 57 ambiguous modes there have equal c, fact
4). The exact rule is the BF-weighted mean (BF_B·c_B + BF_B̄·c_B̄)/(BF_B + BF_B̄), the decay coming from either
flavor in proportion to its BF. **Decision (2026-11-30, user): switch to the BF-weighted mean, DONE**
(`bbbar_model._flavor_mean`, exact decay-file BFs; class and toy rule stay those of the B⁰ row; test on
ρ⁻b₁⁺: mean of 1 and 0.234; share table unchanged).

*Side findings for later points (2026-11-30).*
- ε (M2): the agreed charge rule, which includes the upper-vertex D of b̄ → ūcs̄ (2150, 5515), gives
  R = 5.82 (B⁰) / 7.19 (B⁺) from truth, not 6.0 / 7.5; with 6.0 / 7.5 and ε = 0.2 the PYTHIA single-charm rate
  rises by 0.19 / 0.25 % of B decays instead of being kept. Proposal for M2: compute R in the code from truth
  with the same rule.
- The ε sample shares of piece-4 3.3 (B⁰ "same" 52 / 37 / 49 % of CR / SR / WC) are not reproduced (now 29 /
  23 / 25 % of the region yield, 40 / 36 / 43 % of the comb D side); to be redone in M2 with the refreshed
  lower-vertex rates.
- The yield-by-class table of the plan (B.13) predates the piece-3 externals (about 3 % of the yield moved
  from "had. none" to "had. exact"), and an exact → node shift of 1–6 points is already in the repository's
  first commit; update when the plan is next revised.
