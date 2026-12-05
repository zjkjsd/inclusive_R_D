# Decisions log: inclusive tagged R(D+), Part B (BBbar background model)

Last updated: 2026-12-05 (created from the dated records of B1_PIECE1-4, B1_PIECE2_RECORD, B1_MODEL_CODE_REVIEW, B_DESIGN_REVIEW, B2_COMPOSITION_REVIEW, PLAN_B)

## How to read

- This file is the single dated record of the decisions of Part B: for every point it keeps **why** and **how** a
  decision was made, in condensed form. What *is* (current rules, values, code) lives in the reference files
  `BBBAR_MODEL.md`, `DECAY_TABLE_AND_PDG.md`, `BBBAR_FIT.md` and `PART_B_PLAN.md`; they point here as
  "DECISIONS_LOG.md, <point id>". The old record files are deleted once this log is in place; git history keeps
  them.
- One entry per point:
  `### <point id>: <title> (<status>, <date or date range>)`, then **Context** (the problem), **Facts** (numbers
  known then), **Options** (or "none, user decision"), **Decision** with **Reason**, **Later** (what changed
  afterwards; omitted if nothing), **Now in** (where the current state is written).
- Status labels as in README.md: **DONE** implemented and run; **AGREED** discussed and agreed, not implemented
  yet; **STATED** input or fact from the analyst; **PROPOSED** suggested, not yet discussed point by point;
  **OPEN** still to be settled. Records that are not decisions are labeled finding, record, review or traced.
- Sections are ordered by content, not by development history; entries inside a section are in time order.
  A point recorded twice in the old files is one entry here (the other record is named in the entry).
- Id clashes: piece-2 points M1-M4 are headed "piece-2 M1" … "piece-2 M4" (with "piece-2 M2b" for the isospin case
  of B⁰ → D₀\*⁻ℓν), and D1, I1, P1 of piece 2 carry "(piece 2)"; they are not the model-code points M1-M6, the
  design item I1 or the M4.3 draw options. Code comments that cite "M1 fact N" or old section numbers resolve to
  the entries M1-a … M4.1 (sections 6 and 7).
- Group ids: a parent id without a heading of its own (4.1, 4.6, 4.7, M4, M5) means the group of entries whose ids
  start with it (e.g. M4 = M4-plan, M4-facts, M4.1-M4.5, M4 implementation/choices/review; M5 = M5 plan, M5.1-M5.5,
  M5 implementation, M5-run1, M5-validate, M5-sgap-sigma). "M6 plan of 2026-12-04" = M6-plan2.
- Design-review sections (old `B_DESIGN_REVIEW.md`): sections 1-6 and 12 have entries "design review n"; the others
  map to: 7 (workflow) → design topic 6, I12; 8 (validation) → design topic 7, I11; 9 (diagnosing the generator) →
  design topic 4; 10 (still to discuss) → design topic 2, I1, I5; 11 (variables for later) → I13.
- Line numbers are those of `Samples/dec/DECAY_BELLE2_rel08.DEC`; S041.x / S042.x / S049.x are PDG entry ids;
  "c" is BF_PDG / BF_MC of a decay-file line.

## Summary

- **Design (section 1).** The BBbar background is tuned in the background control regions CC-comb, WC-comb and
  WC-tight and transferred to the SR; parameters are physics quantities with priors from measurements (design
  topics 1-7, items I1-I13); B2 fixed the region names, the selection chain cut → BCS and the composition study
  of the regions.
- **Decay table (sections 2-3).** Every first-generation B decay is classified exclusive or PYTHIA (piece 1) and
  every exclusive line gets c = BF_PDG/BF_MC with σ_c (piece 2): product before total (M1), remainders for direct
  lines with a 20 % interference allowance (G3/G4), 166 hand decisions in the exceptions file.
- **Unmeasured modes (section 4).** Classes N₁ (single charm, free) and N₂ (double charm, prior from inclusive
  rates) with r_s; LHCb externals for D\*\*D_s and D_sDπ; c = 1 ± 1 for the rest; D± over-produced by the MC (ε).
- **Priors (section 5).** c as nominal weights, σ_c by toys into SR eigen-NPs (4.1); correlated source model (4.2);
  ε, θ, D₁ weights; HFLAV D\*\*ℓν, SM R(D(\*)), xwiki gap rates, r_SL and r_bg; form factors global (4.8).
- **Code and fit (sections 6-8).** M1-M3 classes and weights; M4 linear source table (2377 sources); M5
  linearized propagation (expected σ(s_gap) 0.095 joint); M6 tuning script; first data run not usable, M6.6-M6.8
  made it robust.
- **Documentation (sections 9-10).** Reorganized by topic on 2026-12-05; nine number mismatches traced on the
  committed files (MM1-MM8).

## Index

| point id | title | status | date | topic section here | current home |
|---|---|---|---|---|---|
| design topic 1 | What a model and its parameters are | AGREED | ≤ 2026-11-27 | 1 Design | BBBAR_MODEL, 1.1, 1.3-1.5 |
| design topic 2 | Why the old parameters misbehave; regularization | discussed | ≤ 2026-11-27 | 1 Design | BBBAR_MODEL, 1.2, 10; BBBAR_FIT, 1.1 |
| design topic 3 | Priors: role, source of the numbers; improving the measured list | AGREED | ≤ 2026-11-27 | 1 Design | DECAY_TABLE_AND_PDG, 3-5; BBBAR_MODEL, 5.2 |
| design topic 4 | Where the generator might be wrong, how to test it, how CC and WC help | AGREED | ≤ 2026-11-27 | 1 Design | PART_B_PLAN, 5 |
| design topic 5 | The Fisher matrix for the tuning design and the cut optimization | AGREED | ≤ 2026-11-27 | 1 Design | BBBAR_FIT, 12; PART_B_PLAN, 6, 9 |
| B7 target | what the CC-comb cut is optimized for | AGREED / PROPOSED | ≤ 2026-11-27 | 1 Design | PART_B_PLAN, 9; BBBAR_FIT, 12; BBBAR_MODEL, 3.3 |
| design topic 6 | Order of work | AGREED | ≤ 2026-11-27 | 1 Design | PART_B_PLAN, big picture and 8, 10 |
| design topic 7 | Validation | AGREED | ≤ 2026-11-27 | 1 Design | PART_B_PLAN, 13 |
| design review 1 | Goal and use of CC-comb | AGREED / STATED / PROPOSED | ≤ 2026-11-27 | 1 Design | PART_B_PLAN, 1; BBBAR_FIT, 1.1 |
| design review 2 | Definitions of CC-comb | AGREED | ≤ 2026-11-27 | 1 Design | BBBAR_MODEL, 2.1, 2.2 |
| design review 3 | Contamination priors in the CC-comb fit | AGREED / superseded | ≤ 2026-11-27 to 2026-12-03 | 1 Design | BBBAR_FIT, 2.5, 2.6 |
| design review 4 | Inputs and baseline | STATED / PROPOSED / superseded | ≤ 2026-11-27 to 2026-12-01 | 1 Design | BBBAR_FIT, 1.1; BBBAR_MODEL, 1.2, 10 |
| design review 5 | The wrong-charge sample | AGREED | ≤ 2026-11-27 | 1 Design | BBBAR_MODEL, 2.5; PART_B_PLAN, 2, 13 |
| design review 6 | First-model parameter proposal | PROPOSED | ≤ 2026-11-27 | 1 Design | BBBAR_MODEL, 6 and "Parameters at a glance" |
| design review 12 | Reasoning behind the main choices | AGREED | ≤ 2026-11-27 | 1 Design | BBBAR_FIT, 1.1; BBBAR_MODEL, 1.1-1.2 |
| I1 | Which BDT-sideband definition is current | DECIDED | ≤ 2026-11-27 to 2026-12-01 | 1 Design | BBBAR_MODEL, 2.2, 2.3; PART_B_PLAN, 15 |
| I2 | Old fakeD scale factors | AGREED / DONE | 2026-11-30 to 2026-12-04 | 1 Design | BBBAR_FIT, 1.1, 2.5 |
| I3 | Do single and double charm share one slope a? | OPEN | ≤ 2026-11-27 | 1 Design | BBBAR_MODEL, 6.7, 10 |
| I4 | Which parameters the data can determine | OPEN | ≤ 2026-11-27 | 1 Design | PART_B_PLAN, 6; BBBAR_MODEL, 10 |
| I5 | BBbar_semileptonic prior | AGREED | 2026-11-26/27 | 1 Design | BBBAR_MODEL, 6.9, 6.10 |
| I6 | Cut directions; band next to the SR | PROPOSED | ≤ 2026-11-27 to 2026-12-01 | 1 Design | PART_B_PLAN, 9; BBBAR_MODEL, 2.2 |
| I7 | Priors as nuisances; Optuna then Minuit; Barlow-Beeston-lite | PROPOSED / superseded | ≤ 2026-11-27 to 2026-12-03/04 | 1 Design | BBBAR_FIT, 2.5, 3; "Decisions at a glance" |
| I8 | Optimization statistics; HESSE check with the trees' exact chain | PROPOSED | ≤ 2026-11-27 | 1 Design | PART_B_PLAN, 9 |
| I9 | WC-comb cut and BCS | PROPOSED | ≤ 2026-11-27 | 1 Design | PART_B_PLAN, 9; BBBAR_MODEL, 2.2 |
| I10 | Fit models and tuning variables | AGREED | ≤ 2026-11-27 | 1 Design | BBBAR_FIT, 2.2 |
| I11 | Origin of the nROE mismatch before the ROE term steers the model | AGREED | ≤ 2026-11-27 | 1 Design | PART_B_PLAN, 5 |
| I12 | File layout | AGREED | ≤ 2026-11-27 | 1 Design | PART_B_PLAN, 15 |
| I13 | Variables that may be needed later | record | ≤ 2026-11-27 | 1 Design | BBBAR_MODEL, 7; NEXT_REPROCESSING; PLAN_C_KL_CHECK (K_L variables) |
| B2.1 | Region names | AGREED / DONE | 2026-12-01 | 1 Design | BBBAR_MODEL, 2.2 |
| B2.2 | Columns instead of cuts | AGREED / DONE | 2026-12-01 | 1 Design | BBBAR_MODEL, 2.4; PART_B_PLAN, 2 |
| B2.3 | Tuning region and the selection chain | DECIDED / DONE | 2026-12-01 to 2026-12-04 | 1 Design | BBBAR_MODEL, 2.2, 2.4; BBBAR_FIT, 2.7 |
| B2.4 | WC-tight | AGREED | 2026-12-01 to 2026-12-02 | 1 Design | PART_B_PLAN, 2, 11, 15; BBBAR_MODEL, 1.3, 2.2 |
| B2.5 | e and μ | AGREED | 2026-12-01 | 1 Design | BBBAR_MODEL, 3.5 |
| B2.6 | The distance D | AGREED | 2026-12-01 to 2026-12-02 | 1 Design | BBBAR_MODEL, 3.3 |
| B2.7 | Band next to the SR | AGREED | 2026-12-01 | 1 Design | BBBAR_MODEL, 2.2; PART_B_PLAN, 9 |
| B2.8 | What still needs the ntuples | DONE / PROPOSED | 2026-12-02 | 1 Design | BBBAR_MODEL, 10; PART_B_PLAN, 4 |
| B2.9 | Rerun on the re-exported tables | DONE | 2026-12-02 | 1 Design | BBBAR_MODEL, 2.4, 3.3-3.5; rule in NEXT_SESSION (commit 860ae26) |
| 1.1 | Input of the parser: decay-mode tables from the samples | DONE | 2026-11-12 | 2 Piece 1 | DECAY_TABLE_AND_PDG, 3.3 |
| 1.2 | Signed or absolute PDG codes | DONE | 2026-11-12 | 2 Piece 1 | DECAY_TABLE_AND_PDG, 3.3 |
| 1.3 | Which daughter order identifies a mode | DONE | 2026-11-12 | 2 Piece 1 | DECAY_TABLE_AND_PDG, 3.3 |
| 1.4 | Daughter order as a PYTHIA tag | STATED / superseded | 2026-11-12 | 2 Piece 1 | DECAY_TABLE_AND_PDG, 3.1 |
| 1.5 | First findings in the run1 e CC-comb tables | DONE | 2026-11-12 | 2 Piece 1 | DECAY_TABLE_AND_PDG, 3.3 (condensed scouting facts) |
| 1.6 | Is the decay file the one of the production? | STATED | 2026-11-12 | 2 Piece 1 | DECAY_TABLE_AND_PDG, 2.1 (and 13, open item "externals version not traced") |
| 1.7 | Structure of the decay file | DONE | 2026-11-12 | 2 Piece 1 | DECAY_TABLE_AND_PDG, 2.2 |
| 1.8 | Name → PDG map | DONE | 2026-11-12 | 2 Piece 1 | DECAY_TABLE_AND_PDG, 2.1 |
| 1.9 | Exclusive vs PYTHIA | DONE | 2026-11-12 to 2026-11-18 | 2 Piece 1 | DECAY_TABLE_AND_PDG, 3.1 |
| 1.10 | Photons among the daughters | DONE | 2026-11-12 | 2 Piece 1 | DECAY_TABLE_AND_PDG, 3.2 |
| 1.11 | 7 daughter slots: truncation | DONE | 2026-11-12 | 2 Piece 1 | DECAY_TABLE_AND_PDG, 3.2; request in NEXT_REPROCESSING |
| 1.12 | B flavor of a neutral B | DONE | 2026-11-12 | 2 Piece 1 | DECAY_TABLE_AND_PDG, 3.2; request in NEXT_REPROCESSING |
| 1.13 | Can decay-file comments define "measured"? | DONE | 2026-11-12 | 2 Piece 1 | DECAY_TABLE_AND_PDG, 2.2 |
| 1.14 | Scouting of the PDG match | DONE | 2026-11-12 | 2 Piece 1 | DECAY_TABLE_AND_PDG, 4 (context) and 4.1 |
| 1.F1 | Scouting finding: D_s0*(2317) lines carry the D_s* BFs | finding | 2026-11-12 | 2 Piece 1 | DECAY_TABLE_AND_PDG, 5.2; DECAY_FILE_ISSUES_FOR_BELLE2, 2.1 |
| 1.F2 | Scouting finding: broad D** ℓν above PDG | finding | 2026-11-12 | 2 Piece 1 | current rates BBBAR_MODEL, 5.3; DECAY_TABLE_AND_PDG, 7.1 |
| 1.F3 | Scouting finding: width of the old r_meas prior | finding | 2026-11-12 | 2 Piece 1 | BBBAR_MODEL, 5.2; BBBAR_FIT, 8 |
| 1.15 | Parser and classifier code | DONE | 2026-11-12 | 2 Piece 1 | DECAY_TABLE_AND_PDG, 11 |
| 1.16 | Classification rules | DONE | 2026-11-12 | 2 Piece 1 | DECAY_TABLE_AND_PDG, 3.2 |
| 1.17 | Self-check on every sample | DONE | 2026-11-12 | 2 Piece 1 | DECAY_TABLE_AND_PDG, 3.2 |
| 1.18 | Flavor-ambiguous modes with different BFs in the two blocks | DONE / flagged | 2026-11-12 | 2 Piece 1 | DECAY_TABLE_AND_PDG, 3.2 |
| 1.19 | Tests and independent review | DONE | 2026-11-12 | 2 Piece 1 | DECAY_TABLE_AND_PDG, 11 |
| 1.20 | One tagged table per sample; the twelve tables | DONE | 2026-11-12 to 2026-11-13 | 2 Piece 1 | DECAY_TABLE_AND_PDG, 3.3; BBBAR_MODEL, 2.4 |
| 1.21 | Composition by generator and PDG class, first look | DONE / superseded | 2026-11-13 | 2 Piece 1 | BBBAR_MODEL, 3 (current shares); motivation sentence in DECAY_TABLE_AND_PDG, 4 context |
| 1.23 | Still missing sample tables | OPEN | 2026-11-13 to 2026-12-01/02 | 2 Piece 1 | BBBAR_MODEL, 2.2 and 2.4; DECAY_TABLE_AND_PDG, 3.3 |
| B1-P2-plan | design of piece 2, PDG comparison | PROPOSED | 2026-11-13 to 2026-11-16/17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 4 (context) and 4.1-4.5 |
| E1-E23 | the exceptions register of piece 2 | DONE | 2026-11-16 to 2026-11-19 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 6.1 (actions, growth) and 6.2 (register) |
| piece-2 M3 | which c may become weights | superseded | 2026-11-16 | 3 Piece 2 | BBBAR_MODEL, 5.2, 4.3 (m_draw); BBBAR_FIT, 8 |
| D3 (E4, E5) | B⁰ → D\*⁺D⁻ and D\*⁻D⁺ | DONE | 2026-11-16 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 6.2 (E4, E5); REFERENCES (ROHRKEN 2012) |
| piece-2 M1 | Order of the sources of c (product before total) | DONE | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 4.3 (rule), 7.1 (current D\*\*ℓν c) |
| piece-2 M1, implementation (record 2a) | the rule as coded | DONE | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 4.3, 4.4; 11 (tests) |
| piece-2 M1, consequence 1 | a direct line with an unusable remainder | superseded | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 4.4; 10.3 (flags) |
| piece-2 M1, consequence 2 | totals are not forced to close | DONE | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 4.6, 7.3 (current pulls); BBBAR_MODEL, 9 |
| piece-2 M2 (= G2) | non-resonant D(\*)πℓν lines | superseded | 2026-11-17 to 2026-11-26 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 7.3; BBBAR_MODEL, 5.3, 6.11 |
| piece-2 M2b | B⁰ D₀\*⁻ℓν by isospin | superseded | 2026-11-17 to 2026-11-26 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 7.1; BBBAR_MODEL, 5.3 |
| piece-2 M4 | no cached D-decay PDG table | AGREED | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 2.4, 13 (open item); PLAN_C_KL_CHECK |
| 2b | isospin-pair check of the B⁰ and B⁺ lines | finding | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 5.5, 10.2 |
| 2b | candidates for an isospin transfer | finding | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 5.5 |
| I1 (piece 2) | B⁰ → ψ(3770)K⁰ by isospin (E11) | DONE / superseded | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 5.5, 6.2 (E11), 6.4 |
| 2c | new exception actions `direct_line`, `extra_uncertainty`, `isospin` with lifetime ratio | DONE | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 6.1 |
| D1 (piece 2) (= G1, E9) | B⁰ → D⁻a₁⁺ | DONE | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 6.2 (E9), 5.3 |
| D2 (E10) | B → D(\*)D_s0\*(2317) | DONE | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 5.2, 6.2 (E10); DECAY_FILE_ISSUES_FOR_BELLE2, item 2.1 |
| E6 | B⁺ → ψ(2S)K₁(1270)⁺ against the ψ(2S)K⁺π⁺π⁻ total | DONE | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 5.3, 6.2 (E6); REFERENCES (LHCb 2407.12475) |
| E6 pattern search | direct line equal to the total with resonance lines on top | finding | 2026-11-17 | 3 Piece 2 | DECAY_FILE_ISSUES_FOR_BELLE2, 3; DECAY_TABLE_AND_PDG, 4.4 |
| Case-refs | case references by PDG entry | convention | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 6.8 |
| Cases | the case file and the grouping G1-G7 | finding | 2026-11-17/18 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 6.8 (case file) and big picture "Case groups and points at a glance" |
| G2 | non-resonant D(\*)πℓν totals | DONE | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 7.3 and 4.4 (last bullet) |
| G3/G4 | the direct line of a PDG total takes the remainder | DONE | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 4.4 and 6.3 |
| G3/G4 choice 1 | size of the interference allowance | DONE | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 4.4 ("Why 20 % of the subtracted part") |
| G3/G4 choice 2 | scope of the remainder rule | DONE | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 4.4 |
| G3/G4 choice 3 | M2 lines and the remainder rule | DONE | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 4.4 (last bullet) and 7.3 |
| G3 (choice 4) | B⁺ → D̄₁⁰ρ⁺ above its PDG limit, action `half_limit` | DONE | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 5.9 and 6.2 (E12); DECAY_FILE_ISSUES_FOR_BELLE2, 4.1 |
| Tag-mode notes | what the Belle II B-tag modelling notes did with the same pattern | finding | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 4.4; DECAY_FILE_ISSUES_FOR_BELLE2, 3; REFERENCES |
| Total-BF | total B branching fraction after all c | finding | 2026-11-17 | 3 Piece 2 | BBBAR_MODEL, 5.4 |
| R1 | first independent review of the remainder rule | review | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, big picture row R1-R4, 4.6 (R1.2 tolerance), 4.4 (order, order_dependent) |
| Amplitude | amplitude analyses against the remainders | finding | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 4.4 (fit-fraction sums) and 6.3 |
| P1 (piece 2) | B⁺ → ψ(3770)K⁺ (line 4162) and the D D̄ K totals | DONE | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 6.4, 6.2 (E13, E14), 5.5 (isospin image) |
| P1 (piece 2) sources | the three PDG ψ(3770)K⁺ entries traced | finding | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 6.4 (first bullet, condensed); REFERENCES (Chistov 2004 only) |
| G5 | ψ(3770) and the D D̄ K totals, and the Dππℓν direct lines | DONE | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 6.4 |
| G5-a | B⁰ → D⁰D̄⁰K⁺π⁻ (S042.609) stays flagged | DONE | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 6.4; BBBAR_MODEL, 9 and 10 |
| G5-b | Dππℓν direct lines keep the remainder | DONE / superseded | 2026-11-17 to 2026-11-26 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 6.4 (last bullet) and 7.3 |
| G6 | lines written with the wrong K⁰ / K\*⁰ flavor | AGREED / DONE | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 6.5, 4.5 (anti-B rows), 5.10 (veto), 6.2 (E15, E16) |
| R2 | second independent review of piece 2 | DONE | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, overview table row R1-R4 (one line); details only here |
| G7 | J/ψKπ, J/ψKππ, J/ψωK totals | AGREED | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 6.6; open item in DECAY_TABLE_AND_PDG 13 (totals above PDG kept by decision) |
| N2 | PDG reference on flagged lines, columns and node report | DONE | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 10.1 and 10.2 |
| B1-P2-headline | share of B decays by class and exclusive-rate loss | end of piece 2 | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, Big picture "Where the decay-file BF goes" (current shares); BBBAR_MODEL, 5.4 (loss) |
| B1-P2-yield | yield by class in the samples | end of piece 2 | 2026-11-17 | 3 Piece 2 | BBBAR_MODEL, 3.1 (current shares by model class) |
| B1-P2-open-totals | totals above PDG by decision | OPEN / recorded | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 13 |
| B1-P2-open-shapes | shapes of phase-space lines | OPEN / recorded | 2026-11-17 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 4.6, 13 |
| R3 | audit of the record file B1_PIECE2_RECORD.md | DONE | 2026-11-18 | 3 Piece 2 | DECAY_TABLE_AND_PDG overview row R1-R4; the corrected values are the ones in DECAY_TABLE_AND_PDG 4-6 |
| R4 | audit of the case file B1_PIECE2_CASES.md | DONE | 2026-11-18 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 6.8 |
| P2 | PDG measures the non-resonant part of some totals | AGREED / DONE | 2026-11-18 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 5.4, 6.2 (E17, E18), 13 (non-closing charmless totals) |
| P6 | narrow resonances inside PDG totals | AGREED / DONE | 2026-11-18 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 4.2 (folding), 6.2 (E22); current c in the overview list after "Case groups" |
| P3 | entries measured in a mass window | AGREED / DONE | 2026-11-18 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 6.7, 6.2 (E19) |
| P4 | LHCb 2023 B⁺ → (K_S⁰Kπ)K entries | AGREED / DONE | 2026-11-18 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 6.7, 6.2 (E20), 13 |
| P5 | B⁰ → D\*⁻ηπ⁺ and B⁺ → D̄⁰ηπ⁺ measured outside PDG | AGREED / DONE | 2026-11-18 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 5.6, 3.1 (patch), 6.2 (E21), 13 (shapes) |
| Finding 5464/818 | B⁺ → D⁺K⁺π⁻ line 5464 and B⁰ → Σ̄_c(2455)⁰pπ⁻ line 818 | checked | 2026-11-18 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 9; DECAY_FILE_ISSUES_FOR_BELLE2, 2.2 |
| P2-P5 run | implementation run of P2-P5 | DONE | 2026-11-18 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 6.1 (growth line), 11 |
| B1-P2-open-charmless | charmless totals that no longer close since P2/P6 | OPEN / recorded | 2026-11-18 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 13 |
| P7 | lines with the wrong charm flavor | DONE | 2026-11-19 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 5.10 and 6.2 (E23); BBBAR_MODEL, 4.1; DECAY_FILE_ISSUES_FOR_BELLE2, 1.1-1.2 |
| N1 | lines with no PDG entry anywhere | OPEN / DONE | 2026-11-20 | 3 Piece 2 | DECAY_TABLE_AND_PDG, 5.11; BBBAR_MODEL, 4.1 |
| Piece-3 proposal | starting proposal for the unmeasured exclusive lines | PROPOSED | 2026-11-18 | 4 Piece 3 | BBBAR_MODEL, 4.1 and 4.4; DECAY_TABLE_AND_PDG, 2.2 |
| X_sγ-note comparison | how BELLE2-NOTE-PH-2025-051 models the same background | finding | 2026-11-18 | 4 Piece 3 | DECAY_TABLE_AND_PDG, 9 (X_sγ note) and 5.6 (P5); BBBAR_MODEL, 9 (idea, not done); REFERENCES |
| Piece-3 facts audit | unmeasured lines, PYTHIA quark content, inclusive measurements vs decay file | finding | 2026-11-19 | 4 Piece 3 | BBBAR_MODEL, 4.4 and 6.2; DECAY_TABLE_AND_PDG, 9 (22-mode sum) |
| Piece-3 abnormal | abnormal findings of piece 3 | finding | 2026-11-19 | 4 Piece 3 | DECAY_TABLE_AND_PDG, 5.10; DECAY_FILE_ISSUES_FOR_BELLE2, items 1.4 and the stale-comments item |
| 3.1 | class structure of the unmeasured b → cc̄s decays | AGREED | 2026-11-19 | 4 Piece 3 | BBBAR_MODEL, 4.1 and 6.5 |
| 3.2 | priors for N₂ and r_s | AGREED | 2026-11-19 to 2026-11-20 | 4 Piece 3 | BBBAR_MODEL, 6.5 (and 6.2 evidence) |
| Generator truth | generator truth of the MC16rd generic samples | finding | 2026-11-20 | 4 Piece 3 | BBBAR_MODEL, 6.2 and 7 |
| 3.3 | lines kept individually ("N1") and final class definitions | DONE | 2026-11-20 | 4 Piece 3 | BBBAR_MODEL, 4.1 and 6.3; DECAY_TABLE_AND_PDG, 5.9 and 5.11 |
| 3.3-charmless | charmless decays in the model | AGREED | 2026-11-20 | 4 Piece 3 | BBBAR_MODEL, 4.1 (Charmless) |
| 3.4 | the large unmeasured double-charm lines | DONE | 2026-11-20 | 4 Piece 3 | DECAY_TABLE_AND_PDG, 8; BBBAR_MODEL, 4.4, 6.5, 6.6, 9 |
| 3.4-caveats | D₁ only through D\*π; three-body lines from fit fractions | user question | 2026-11-20 | 4 Piece 3 | DECAY_TABLE_AND_PDG, 8.1 and 8.2 (error model); BBBAR_MODEL, 10 (absolute B⁺ → D⁻D_s⁺π⁺ as a possible improvement) |
| 3.4-D₁ | D₁ → Dππ / D\*π measured; D₁(2420)D_s externals revised | DONE | 2026-11-20 | 4 Piece 3 | DECAY_TABLE_AND_PDG, 8.3; BBBAR_MODEL, 6.8 |
| 3.5 | D⁺/D⁰ composition of the MC, D± over-produced | AGREED | 2026-11-20 | 4 Piece 3 | BBBAR_MODEL, 4.4 and 6.4; DECAY_FILE_ISSUES_FOR_BELLE2 (PYTHIA L = 1 item) |
| 3.6 | upper-vertex Λ_c⁺ almost absent; ψ(2S), χ_c too low | AGREED | 2026-11-20 | 4 Piece 3 | BBBAR_MODEL, 6.2 (rates); DECAY_FILE_ISSUES_FOR_BELLE2, item 6c |
| 3.7 | the decay file's D₁(2420) table | OPEN / DECIDED / AGREED / DONE | 2026-11-20 to 2026-11-26 | 4 Piece 3 | BBBAR_MODEL, 6.8; DECAY_TABLE_AND_PDG, 2.4, 5.12, 8.3 |
| Piece-3 handover | items passed to piece 4 | record | 2026-11-20 | 4 Piece 3 | see the piece-4 entries (4.1-4.8) of this log; BBBAR_MODEL, 6 |
| Piece 4 | scope and order of the points | AGREED | 2026-11-22 to 2026-11-27 | 5 Piece 4 | PART_B_PLAN, 3 (step B1); BBBAR_MODEL, Parameters at a glance |
| Piece 4 background | Belle II internal notes read | finding | 2026-11-22 to 2026-11-23 | 5 Piece 4 | REFERENCES (rows for the four notes); BBBAR_MODEL, 5.2 (nominal c, "all four notes do"); PLAN_C_KL_CHECK / C_KL_CHECK_REVIEW (D-decay composition) |
| Piece 4 background | Belle II semileptonic recipe versions and the low B⁰ sum | finding | 2026-11-22 to 2026-11-27 | 5 Piece 4 | BBBAR_MODEL, 5.3 (table: decay file, 2022, HFLAV 2023, ours); DECAY_TABLE_AND_PDG, 7 (τ → ℓνν, normalization mode); REFERENCES (xwiki row) |
| 4.1-A (a1) | c applied as nominal event weights | AGREED / DONE | 2026-11-24 | 5 Piece 4 | BBBAR_MODEL, 5.2 |
| 4.1-B (b3) | σ_c propagated by toys into SR eigen-NPs, not fitted | AGREED / DONE | 2026-11-24 | 5 Piece 4 | BBBAR_MODEL, 5.5; BBBAR_FIT, 1.1, 8, 9 |
| 4.1-C (c1) | no unitarity rescaling, N₁ free | AGREED / DONE | 2026-11-24 | 5 Piece 4 | BBBAR_MODEL, 5.4, 6.3 |
| 4.1-D | N₂, r_s start at their prior centers | AGREED / DONE | 2026-11-24 | 5 Piece 4 | BBBAR_MODEL, 6.5 |
| 4.2 | correlations between the corrections, source model (b) | AGREED / DONE | 2026-11-25 to 2026-12-02 | 5 Piece 4 | BBBAR_FIT, 8.1-8.7; BBBAR_MODEL, 5.5 |
| 4.2 check 1 | three-body D_s Dπ externals × 1.081 | AGREED / DONE | 2026-11-25 | 5 Piece 4 | DECAY_TABLE_AND_PDG, 8.2, 8.3 |
| 4.2 check 2 | BaBar 2011 D(\*)D̄(\*)K normalized to PDG 2008 D BFs | recorded | 2026-11-25 | 5 Piece 4 | DECAY_TABLE_AND_PDG, 9 |
| 4.2 findings 3-4 | S042.266 double counting, LHCb vs BaBar ratios, LHCb R\* | flagged | 2026-11-24 | 5 Piece 4 | DECAY_TABLE_AND_PDG, 8.1, 9, 13 |
| 4.2 finding 5 | r_s anti-correlated with the LHCb externals | carried by the toys | 2026-11-25 | 5 Piece 4 | BBBAR_MODEL, 6.5; BBBAR_FIT, 9.4 |
| 4.3 | one common isospin parameter ε for PYTHIA single-charm decays | AGREED / DONE | 2026-11-25 to 2026-11-30 | 5 Piece 4 | BBBAR_MODEL, 6.4; 9 (per-flavor cross-check) |
| 4.4-a | composition nuisance θ of the D(\*)D̄(\*)K\* lines | AGREED / DONE | 2026-11-25 to 2026-11-30 | 5 Piece 4 | BBBAR_MODEL, 6.6 |
| 4.4-b | piece-3 D(\*)D̄(\*)K\* per-line values not reproduced | finding | 2026-11-25 | 5 Piece 4 | not in a reference file beyond BBBAR_MODEL, 6.6 (family 0.9-2.9 %) |
| 4.4-c (i) | S042.609 and PYTHIA-only channels as closure checks, not constraints | AGREED | 2026-11-25 | 5 Piece 4 | BBBAR_MODEL, 9; PART_B_PLAN, 13 (design topic 7) |
| 4.4-d | unmeasured ψ(3770)K\*, ψ(3770)Kπ lines | noted | 2026-11-25 to 2026-11-30 | 5 Piece 4 | BBBAR_MODEL, 4.4, 10 (open items) |
| 4.5 | the D₁(2420) decay table: event weight and corrected sub-decay in the c | AGREED / DONE | 2026-11-25 to 2026-11-26 | 5 Piece 4 | BBBAR_MODEL, 6.8; DECAY_TABLE_AND_PDG, 2.4, 5.12, 8.3 |
| 4.5-impl | `sub_decay` exception and the changed rows | DONE | 2026-11-26 | 5 Piece 4 | DECAY_TABLE_AND_PDG, 5.12, 6.1, 11 |
| 4.5-F1 | other excited charm decay tables against PDG | finding | 2026-11-26 | 5 Piece 4 | DECAY_TABLE_AND_PDG, 2.4; BBBAR_MODEL, 6.8 |
| 4.5-F2 | consequence of 4.5 for the PYTHIA isospin parameter ε | finding | 2026-11-26 | 5 Piece 4 | BBBAR_MODEL, 6.4 |
| 4.6-facts | sizes and transfers of the semileptonic components | finding | 2026-11-26 | 5 Piece 4 | BBBAR_MODEL, 3, 6.9 (residual numbers) |
| 4.6-a | one r_SL or a split | AGREED | 2026-11-26 | 5 Piece 4 | BBBAR_MODEL, 6.9, 6.10 |
| 4.6-b | τ modes: SM R(D(\*)), R(D\*\*) with LHCb for narrow states | AGREED | 2026-11-26 | 5 Piece 4 | BBBAR_MODEL, 5.3; DECAY_TABLE_AND_PDG, 2.3, 5.8, 7.2 |
| 4.6-rule | `bkg_model_only` for B → Dτν | STATED / AGREED | 2026-11-26 | 5 Piece 4 | BBBAR_MODEL, 5.3; DECAY_TABLE_AND_PDG, 5.8, 10.3; PART_B_PLAN, 12 item 4 |
| 4.6-c | D\*\*ℓν targets | AGREED | 2026-11-26 | 5 Piece 4 | BBBAR_MODEL, 5.3; DECAY_TABLE_AND_PDG, 7.1 |
| 4.6-d | normalization modes D(\*)ℓν | AGREED | 2026-11-26 | 5 Piece 4 | BBBAR_MODEL, 5.3, 5.5; DECAY_TABLE_AND_PDG, 7.1 |
| 4.6-impl | `override` and `tau_ratio` actions, changed rows | DONE | 2026-11-26 | 5 Piece 4 | DECAY_TABLE_AND_PDG, 5.7, 5.8, 7.1, 7.2 |
| 4.7-src | which gap recommendation | user decision | 2026-11-26 | 5 Piece 4 | BBBAR_MODEL, 5.3; REFERENCES |
| 4.7-facts | first scouting of the gap | finding | 2026-11-26 | 5 Piece 4 | BBBAR_MODEL, 6.10, 6.11 (residuals, hints); DECAY_TABLE_AND_PDG, 7.3 (variant A′) |
| 4.7-inputs | xwiki page, Prim slides, dedicated decay files | finding | 2026-11-26 | 5 Piece 4 | REFERENCES (xwiki, Prim slides); BBBAR_MODEL, 5.3, 6.12 (decay files) |
| 4.7-a | gap rates | AGREED / DONE | 2026-11-26 | 5 Piece 4 | BBBAR_MODEL, 5.3; DECAY_TABLE_AND_PDG, 7.3 |
| 4.7-b | r_broad+gap prior | AGREED | 2026-11-26 | 5 Piece 4 | BBBAR_MODEL, 6.10 |
| 4.7-c | gap composition nuisances, no τ gap | AGREED | 2026-11-26 | 5 Piece 4 | BBBAR_MODEL, 6.11 |
| 4.7-d | gap kinematics: rates only plus a shape nuisance | AGREED | 2026-11-26 | 5 Piece 4 | BBBAR_MODEL, 6.12; NEXT_REPROCESSING, "Added 2026-11-26" |
| 4.7-impl | gap overrides and changed rows | DONE | 2026-11-26 | 5 Piece 4 | DECAY_TABLE_AND_PDG, 6.1, 7.3; BBBAR_MODEL, 5.5 (not drawn) |
| 4.8-facts | form-factor scouting | finding | 2026-11-26 | 5 Piece 4 | DECAY_TABLE_AND_PDG, 2.3 (models); REFERENCES (targets); BBBAR_MODEL, 6.14 (size) |
| 4.8-F1 | HAMMER in practice: own B vs other B | finding | 2026-11-27 | 5 Piece 4 | BBBAR_MODEL, 6.14; PART_B_PLAN, 12 item 5 |
| 4.8-F2 | MCAmbulance masses and widths | finding | 2026-11-27 | 5 Piece 4 | PART_B_PLAN, 12 item 6; NEXT_REPROCESSING, "Added 2026-11-27"; REFERENCES |
| 4.8-F3 | `B0_mcDaughter_0_M` is not the D\*\* mass | finding | 2026-11-27 | 5 Piece 4 | NEXT_REPROCESSING, "Added 2026-11-27"; BBBAR_MODEL, 7 |
| 4.8-revised | reading of the four first-version "abnormal findings" | finding | 2026-11-27 | 5 Piece 4 | PART_B_PLAN, 12; NEXT_REPROCESSING |
| 4.8-Q | why HAMMER on the signal B and not on the other B | user question | 2026-11-27 | 5 Piece 4 | BBBAR_MODEL, 6.14 |
| 4.8 | form-factor and lineshape weights: global, not in the BBbar model now | AGREED | 2026-11-27 | 5 Piece 4 | BBBAR_MODEL, 6.14; PART_B_PLAN, 12 items 5-7; NEXT_REPROCESSING |
| 4.8-todo | SR to-do list from 4.8 | recorded | 2026-11-27 | 5 Piece 4 | PART_B_PLAN, 12 |
| 4.1-4.4 rows | decision-table values updated at the end of piece 4 | record | 2026-11-27 | 5 Piece 4 | BBBAR_MODEL, 5.2, 5.4, 6.4, 6.6, 9; BBBAR_FIT, 8 |
| Piece 4 finding | semileptonic gap-line totals not reconciled | finding | 2026-11-27 | 5 Piece 4 | BBBAR_MODEL, 5.3 (current Dππℓν 0.07) |
| 4.7-M3 | correction of the 4.7 kinematic quotes | finding | 2026-12-01 | 5 Piece 4 | BBBAR_MODEL, 6.12 |
| MC-csv | csv_output moved to the repository root; truth summary refreshed | DONE | 2026-11-28 | 6 M1-M3 | BBBAR_MODEL, 6.4 (ε evidence) and 7 (truth summary "refreshed 2026-11-28") |
| M1 | line lookup and model class per B decay (overview) | AGREED / DONE | 2026-11-30 | 6 M1-M3 | BBBAR_MODEL, 3.2 (share table), 4.2, 4.3, 5.5, 8 |
| M1-a | key of the lookup and precedence of the classes | AGREED / DONE | 2026-11-30 | 6 M1-M3 | BBBAR_MODEL, 4.2 (and 4.3 for PYTHIA decays) |
| M1-flavor | flavor-ambiguous final states with different c | DONE | 2026-11-30 | 6 M1-M3 | BBBAR_MODEL, 4.2 |
| M1-b | which σ_c the toys draw | AGREED / DONE | 2026-11-30 | 6 M1-M3 | BBBAR_MODEL, 5.5; BBBAR_FIT, 8.2 |
| M1-c | charmonium-only decays in N₂ | AGREED | 2026-11-30 | 6 M1-M3 | BBBAR_MODEL, 4.1 |
| M1-d | which components carry the weights | AGREED / superseded | 2026-11-30 to 2026-12-03 | 6 M1-M3 | BBBAR_MODEL, 1.3 |
| M1-scope2 | reweighting the inclusive second B | STATED | 2026-11-30 | 6 M1-M3 | BBBAR_MODEL, 1.4 and 10 |
| M1-focus | long-term scope of the model | STATED | 2026-11-30 | 6 M1-M3 | BBBAR_MODEL, 1.3 ("Long-term scope") |
| M1-side | side findings of M1 for later points | finding | 2026-11-30 | 6 M1-M3 | BBBAR_MODEL, 6.4 (R) and 3.1-3.2 (share tables) |
| M2 | parameterized weights (overview) | AGREED / DONE | 2026-11-30 | 6 M1-M3 | BBBAR_MODEL, "Parameters at a glance" and 6; sizes in 6.15 |
| M2-a | ε constant R and the D-side rule | AGREED / DONE | 2026-11-30 | 6 M1-M3 | BBBAR_MODEL, 4.3 and 6.4 |
| M2-b | θ ratio and start value | AGREED / DONE | 2026-11-30 | 6 M1-M3 | BBBAR_MODEL, 6.6 |
| M2-c | D₁(2420) event weights | AGREED / DONE | 2026-11-30 | 6 M1-M3 | BBBAR_MODEL, 6.8 |
| M2-d | r_SL and r_broad+gap priors | AGREED / DONE | 2026-11-30 | 6 M1-M3 | BBBAR_MODEL, 6.9 and 6.10 |
| M2-e | gap composition nuisances | AGREED / DONE | 2026-11-30 | 6 M1-M3 | BBBAR_MODEL, 6.11 |
| M2-f | PYTHIA multiplicity slope a | AGREED / DONE | 2026-11-30 | 6 M1-M3 | BBBAR_MODEL, 6.7 |
| M2-g | N₁ and the unitarity comparison | AGREED / DONE | 2026-11-30 | 6 M1-M3 | BBBAR_MODEL, 5.4 and 6.3 |
| M2-h | code of M2; tuning adapter left to M6 | AGREED / DONE | 2026-11-30 | 6 M1-M3 | BBBAR_MODEL, 8 |
| M2-SLME | SL/ME working-group reply on non-resonant D(\*)πℓν | checked / OPEN | 2026-11-30 | 6 M1-M3 | BBBAR_MODEL, 6.11 and 10; DECAY_TABLE_AND_PDG, 13 |
| M2-pythia | PYTHIA modes 43 vs 63/65 in conjugate blocks | finding / checked | 2026-11-30 | 6 M1-M3 | BBBAR_MODEL, 7 (pointer to issue 6e) |
| M2-slots | ntuple slot order | STATED | 2026-11-30 | 6 M1-M3 | BBBAR_MODEL, 7 |
| M3 | gap-shape proxy s_gap | AGREED / DONE | 2026-12-01 | 6 M1-M3 | BBBAR_MODEL, 6.12 |
| M3-check | resonant gap vs broad D\*\*ℓν | cross-check suggested by the user | 2026-12-01 | 6 M1-M3 | BBBAR_MODEL, 6.12 (one sentence; numbers only here) |
| M3-mix | mixing of the gap samples in the maps | user request | 2026-12-01 | 6 M1-M3 | BBBAR_MODEL, 6.12 (mixing only) |
| M3-limits | limits of the proxy | recorded | 2026-12-01 | 6 M1-M3 | BBBAR_MODEL, 6.12 and 8 |
| M4-plan | plan of the source model in five points | AGREED | 2026-12-02 | 7 M4-M5 | BBBAR_FIT, 8 |
| M4-facts | sizes, leading sources and common components | finding | 2026-12-02 | 7 M4-M5 | BBBAR_FIT, 1.1 (old tuning), 8.3 and 8.7 |
| M4.1 | How each c is written as a function of named sources | AGREED / DONE | 2026-12-02 | 7 M4-M5 | BBBAR_FIT, 8.2; DECAY_TABLE_AND_PDG, 10.2 (source columns), "Kinds of c at a glance" |
| M4.2 | The common components | AGREED / DONE | 2026-12-02 | 7 M4-M5 | BBBAR_FIT, 8.3 |
| M4.3 | How each source is drawn | AGREED / DONE | 2026-12-02 | 7 M4-M5 | BBBAR_FIT, 8.4 |
| M4.4 | Analytic covariance or toys | AGREED / DONE | 2026-12-02 | 7 M4-M5 | BBBAR_FIT, 8.5 |
| M4.5 | What M4 hands to M5 | AGREED / DONE | 2026-12-02 | 7 M4-M5 | BBBAR_FIT, 8.6 |
| M4 implementation | code, checks and sizes | DONE | 2026-12-02 | 7 M4-M5 | BBBAR_FIT, 8.2-8.7, 14; DECAY_TABLE_AND_PDG, 10.2 |
| M4 choices | implementation choices 1-8, made in the code for review | record | 2026-12-02 | 7 M4-M5 | BBBAR_FIT, 8.2-8.3 (partially: modes, trimmed 7 entries, pair 2.24 %, τ broad D\*\*); D-species counting rule (2) and the J/ψK⁺ +26 % example only here |
| M4 review | independent review by two readers | review | 2026-12-02 | 7 M4-M5 | BBBAR_FIT, 8.3 (one-line list) |
| M5 plan | propagation into the SR prior, context and five points | AGREED | 2026-12-02 | 7 M4-M5 | BBBAR_FIT, 1.1, 9 (context), 9.1; SR-fit to-dos in PART_B_PLAN, 12 |
| M5.1 | What is linearized | AGREED / DONE | 2026-12-02 | 7 M4-M5 | BBBAR_FIT, 9.2 (and 3, 4) |
| M5.2 | Yield or shape | AGREED / DONE | 2026-12-02 | 7 M4-M5 | BBBAR_FIT, 9.3 |
| M5.2 rule | data and MC are run by the analyst | STATED | 2026-12-02 | 7 M4-M5 | BBBAR_FIT, "Outputs at a glance"; PART_B_PLAN, 5 |
| M5.3 | Combination with the uncertainty of the tuned parameters | AGREED / DONE | 2026-12-02 | 7 M4-M5 | BBBAR_FIT, 9.4; BBBAR_MODEL, 6.5 |
| M5.4 | Truncation and split | AGREED / DONE | 2026-12-02 | 7 M4-M5 | BBBAR_FIT, 9.5 (results 10.2) |
| M5.5 | Output, code and tests | AGREED / DONE | 2026-12-02 | 7 M4-M5 | BBBAR_FIT, 9.6, 13, 14, "Outputs at a glance" |
| M5 implementation | code and first run | DONE | 2026-12-02 to 2026-12-04 | 7 M4-M5 | BBBAR_FIT, 3, 4, 9, 14 |
| M5 implementation facts | M_s reconciled, synthetic dry run | finding | 2026-12-02 | 7 M4-M5 | BBBAR_FIT, 9.4; BBBAR_MODEL, 6.5 (M_s). Dry-run numbers only here |
| M5 review | independent review by two readers | review | 2026-12-02 | 7 M4-M5 | BBBAR_FIT, 9.7 (truth fix only) |
| M5 Q1 | BCS in the SR fit notebook | answered | 2026-12-02 to 2026-12-03 | 7 M4-M5 | PART_B_PLAN, 12 item 8; BBBAR_FIT, 2.1 |
| M5 Q2 | SR fit weights, samples, D\* veto and SR bins | answered | 2026-12-02 to 2026-12-03 | 7 M4-M5 | BBBAR_FIT, 2.1, 2.2 (SR mask), 2.3; PART_B_PLAN, 12 items 2 and 8 |
| M5 Q3 | π⁰ efficiency correction | answered | 2026-12-02 to 2026-12-03 | 7 M4-M5 | BBBAR_FIT, 2.3; PART_B_PLAN, 12 item 8 |
| M5-run1 | first M5 run on the ntuples, per lepton channel | finding / checked | 2026-12-04 | 7 M4-M5 | BBBAR_FIT, 10.2-10.4 (current joint numbers; one "Was" line) |
| M5-validate | validation of the linearization; M5 DONE | finding | 2026-12-04 | 7 M4-M5 | BBBAR_FIT, 10.5 |
| M5-sgap-sigma | two expected σ of s_gap | finding / traced | 2026-12-04 | 7 M4-M5 | BBBAR_MODEL, 6.12 and "Parameters at a glance" |
| M5 addendum 1 | automatic binning of Part A | AGREED / DONE | 2026-12-03 | 8 Tuning fit | BBBAR_FIT, 2.2 |
| M5 addendum 2 | MC statistics by Barlow–Beeston-lite | AGREED / DONE | 2026-12-03 | 8 Tuning fit | BBBAR_FIT, 3.2, 3.3 |
| M5 addendum 3 | the other components in the control regions | AGREED / DONE | 2026-12-03 | 8 Tuning fit | BBBAR_MODEL, 1.3; BBBAR_FIT, 2.5 |
| M5 addendum 4 | daughter-slot columns and empty sides | STATED | 2026-12-03 | 8 Tuning fit | BBBAR_MODEL, 1.3 and "Model classes at a glance" |
| M5 addendum 5 | PID corrections in every region | AGREED | 2026-12-03 | 8 Tuning fit | BBBAR_FIT, 2.3, 15 |
| M5-addendum-review | implementation and independent review | finding | 2026-12-03 | 8 Tuning fit | BBBAR_FIT, 2.5, 2.6, 3.3 (current form only) |
| M5-continuum | continuum prior measured once from off-resonance | AGREED / DONE | 2026-12-03 | 8 Tuning fit | BBBAR_FIT, 2.6 |
| M6-context | the old tuning and what exists for the new one | facts | 2026-12-04 | 8 Tuning fit | BBBAR_FIT, 1 ("Previous tuning"); BBBAR_MODEL, 1.2 |
| M6.1 | script layout | AGREED / DONE | 2026-12-04 | 8 Tuning fit | BBBAR_FIT, 13, 14 |
| M6.2 | optimizer | AGREED / DONE | 2026-12-04 | 8 Tuning fit | BBBAR_FIT, 5.1 |
| M6.3 | configuration options and defaults | AGREED / DONE | 2026-12-04 | 8 Tuning fit | BBBAR_FIT, "Fit setup at a glance", 2.1, 2.2 |
| M6.4 | outputs and checks | AGREED / DONE | 2026-12-04 | 8 Tuning fit | BBBAR_FIT, 6.1, 7.1 |
| M6.5 | the old reweighting | AGREED / DONE | 2026-12-04 | 8 Tuning fit | BBBAR_FIT, 7.2; BBBAR_MODEL, 8; PART_B_PLAN, 15 |
| M6-impl | implementation choices and independent review | DONE | 2026-12-04 | 8 Tuning fit | BBBAR_FIT, 5, 6.1, 7, 14 |
| M6-WC-tight | WC-tight templates get the control-region scope | STATED / AGREED | 2026-12-04 | 8 Tuning fit | BBBAR_MODEL, 1.3; BBBAR_FIT, 7.2; PART_B_PLAN, 2 |
| M6-run1 | first tuning run on data | finding / checked | 2026-12-04 | 8 Tuning fit | BBBAR_FIT, 11 (11.1-11.4) |
| M6-run1-QA | analyst answers on the data/MC difference and request for diagnostics | STATED | 2026-12-04 | 8 Tuning fit | PART_B_PLAN, 5 (B3 diagnostics script); BBBAR_FIT, 11.4 |
| M6-plan2 | plan after the first run | AGREED | 2026-12-04 | 8 Tuning fit | BBBAR_FIT, 11.5; PART_B_PLAN, 3, 14, 15 |
| M6.6 | stable deviance | AGREED / DONE | 2026-12-04 | 8 Tuning fit | BBBAR_FIT, 3.3, 6.1, 11.2 |
| M6.7-QA | role of M6 vs steps B4-B8 | answer to the analyst | 2026-12-04 | 8 Tuning fit | PART_B_PLAN, 6-10; BBBAR_FIT, 11.5 |
| M6.7 | robustness of the fit, items a-f | AGREED / DONE | 2026-12-04 | 8 Tuning fit | BBBAR_FIT, 2.2, 5.1-5.3, 6.1; BBBAR_MODEL, "Parameters at a glance", 6.11 |
| M6.7-F1 | k_etapipi upper limit depends on ν_nonres | finding / AGREED | 2026-12-04 to 2026-12-05 | 8 Tuning fit | BBBAR_MODEL, 6.11; BBBAR_FIT, 5.2 |
| M6.7-F2 | s_gap range from the toy maps | finding / AGREED | 2026-12-04 to 2026-12-05 | 8 Tuning fit | BBBAR_MODEL, 6.12; BBBAR_FIT, 5.2, 6.2, 15 |
| M6.8 | outputs of the tuning, items a-f | AGREED / DONE | 2026-12-05 | 8 Tuning fit | BBBAR_FIT, 6.2, 7.1, 7.2 |
| 1.F4 | Piece-1 role in step B1 and the five pieces | record | 2026-11-12 to 2026-11-30 | 9 Docs/layout | PART_B_PLAN (step status; being written) |
| 1.22 / Piece 5 | code layout and committed inputs | AGREED / PROPOSED | 2026-11-12 to 2026-12-04 | 9 Docs/layout | BBBAR_MODEL, 8; DECAY_TABLE_AND_PDG, 2.1, 11, 13; PART_B_PLAN, 3, 15 |
| B1-P2-docs | structure of the piece-2 documentation | record | 2026-11-18 to 2026-12-01 | 9 Docs/layout | this log only |
| MC-order (= B1 coding order) | order of the coding points and code layout | AGREED | 2026-11-27 to 2026-11-28 | 9 Docs/layout | PART_B_PLAN, 3 ("Coding order (AGREED 2026-11-28)"); BBBAR_MODEL, 8 |
| naming 2026-12-01 | step numbers, design topics, plan split, region names | DONE | 2026-12-01 | 9 Docs/layout | README (naming); BBBAR_MODEL, 2.2 |
| MC-map | map from the old layout of the model-code record | recorded | 2026-12-01 | 9 Docs/layout | this log (citation key for old texts); PART_B_PLAN, "Big picture: steps B1-B10" |
| PLAN_B history | status updates of the Part B plan | record | 2026-12-01 to 2026-12-05 | 9 Docs/layout | PART_B_PLAN (status); BBBAR_MODEL, 6 (parameter table) |
| Reorg-2026-12-05 | documentation reorganized by topic; this log created | DONE | 2026-12-05 | 9 Docs/layout | this log; README (file list) |
| MM1 | B → D± X, 23.2 vs 23.3 % | traced | 2026-12-05 | 10 Checks | BBBAR_MODEL, 6.2 (once fixed); this log |
| MM2 | MC average D± X 29.8 vs 29.7 %, D⁰ X 67.5 vs 67.2 % | traced | 2026-12-05 | 10 Checks | BBBAR_MODEL, 6.2, 6.4 (once fixed); this log |
| MM3 | B2 rerun change "≤ 0.05 points" vs "CC-comb cells ≤ 0.1" | traced | 2026-12-05 | 10 Checks | BBBAR_MODEL, 3 (already right); this log |
| MM4 | expected σ of s_gap, 0.13 vs 0.095 | finding / traced | 2026-12-04 to 2026-12-05 | 10 Checks | BBBAR_MODEL, "Parameters at a glance", 6.12; BBBAR_FIT, 10 |
| MM5 | unmeasured single-charm exclusive share, 0.81 / 0.90 % vs 0.67 / 0.49 % | traced | 2026-12-05 | 10 Checks | BBBAR_MODEL, 4.1, 6.3; this log |
| MM6a | "σ on 8.2 % of the yield" of the N₁/N₂ lines | traced | 2026-12-05 | 10 Checks | this log (BBBAR_MODEL does not use the number) |
| MM6b | WC-comb ℓ-side semileptonic share, "70 %" vs 75.9 % | traced | 2026-11-24 to 2026-12-05 | 10 Checks | BBBAR_MODEL, 2.5, 3 (shares); not otherwise used |
| MM7 | are all 186 node rows drawn "through inputs"? | traced | 2026-12-05 | 10 Checks | BBBAR_MODEL, 5.5; DECAY_TABLE_AND_PDG, kinds of c |
| MM8 | B⁰ gap-line BFs, 0.057 vs 0.083 % and the "file BF" column | finding / traced | 2026-11-27 to 2026-12-05 | 10 Checks | BBBAR_MODEL, 5.3; DECAY_TABLE_AND_PDG, 7.3 (decay-file values) |
| DT-checks | numbers checked by the decay-table writer | record | 2026-12-05 | 10 Checks | DECAY_TABLE_AND_PDG, 5.7, 6.8, 7.1, 7.3, 8.2, 10.2, 13 |
| Writer-checks | what the BBBAR_MODEL and BBBAR_FIT writers verified and chose | record | 2026-12-05 | 10 Checks | BBBAR_MODEL; BBBAR_FIT, 10-15 |

## 1. Design of Part B

Design topics 1-7, the design-review sections, items I1-I13 (design) and the step-B2 points. "≤ 2026-11-27" means recorded in the old plan, whose last update was 2026-11-27. Q numbers are the analyst's question numbers of each topic.

### design topic 1: What a model and its parameters are (AGREED, ≤ 2026-11-27)
- **Context.** Q4. The old tuning used free class weights; what should a "model" of comb + hadB be, and how do its
  parameters combine?
- **Facts.** The generator multiplies the probabilities of each decay step. The ntuple stores the daughter lists
  of the ancestor B of the D and of the lepton (STATED): for comb these are the two B of the event; for other
  components the tag-side truth is not saved, so B-decay parameters cannot act on their tag side, while
  event-level quantities such as `nMC_K_L` can.
- **Options.** (a) class scale factors; (b) smooth functions, e.g. w = N·exp(a·(n − n̄)) in the number of
  daughters; (c) parameters defined by event-level properties shared by several steps (e.g. "has a true K_L"):
  only an approximation. Each parameter free, with a prior, or fixed.
- **Decision.** A model is a rule from an event's MC truth to a weight with a few parameters; tuning finds the
  values in CC-comb, WC-comb; prediction applies the same rule to the SR MC. Factors multiply (including
  overlapping factors); each parameter corrects its own property given the others (adding one can shift the
  others). Global effects are corrected globally: K_L moved to Part C. **Reason.** Parameters attached to decay
  steps multiply exactly and transfer between samples; K_L acts on every component through the ROE, so fitting it
  in CC-comb would make the comb parameters absorb a global effect.
- **Later.** Form factors and lineshapes also global (point 4.8, 2026-11-27); scope comb + hadB (M1-d, 2026-11-30),
  then every BB̄ event in the CRs (M5 addendum, 2026-12-03).
- **Now in:** BBBAR_MODEL.md, sections 1.1, 1.3-1.5.

### design topic 2: Why the old parameters misbehave; regularization (discussed, revisit if needed; ≤ 2026-11-27)
- **Context.** Q3.2. The existing tuning gives unphysical weights; why, and how to prevent it.
- **Facts.** Existing result (`best_bbbar_weights_kinematic-2d-plus-roe_alpha1_roetail14_run1run2_e_replaceFalse_minuit.json`,
  e): measured hadronic 2.10 ± 0.06, unmeasured 2-body 0.001 (lower limit), 3-body 0.69 ± 0.11, 4-body 0.001
  (lower limit), 5+-body 0.21 ± 0.04; correlations −0.77 (measured vs 3-body), −0.78 (3-body vs 5+); deviance 451
  for 173 2D bins and 262 for 15 ROE bins. Nominal settings (STATED): `kinematic-2d-plus-roe`, ROE strength α = 1,
  ROE tail ≥ 14, `cap_nbody=5`, `weight_ell_side=True` (weights on both sides of comb), no mode replacement,
  run1 + run2. Earlier experience (STATED): hadronic-B weights fitted in one of the BDT-sideband / WC samples did
  not transfer to the other.
- **Options.** (a) regularize the class weights (priors); (b) replace classes by smooth functions (e.g. a
  multiplicity slope); (c) attach parameters to decay steps with priors from PDG (topic 3).
- **Decision.** Diagnosis AGREED: the five weights behave like an unregularized unfolding (similar-shape classes
  trade against each other, parameters at the limits); they are not physics and do not transfer. The model
  missed a distinction (e.g. single vs double charm). Regularization vs smooth functions: OPEN. **Reason.**
  Degenerate shapes without priors are not identifiable.
- **Later.** Replaced by c + few parameters with priors (B1, 2026-11-20 to 11-27); one slope a (M2-f, 2026-11-30);
  2026-12-04: the old objective counts every event twice (2D + nROE term), so its HESSE is not a covariance; old
  script moved to `Old_scripts/` (M6.1), old reweighting deprecated (M6.5).
- **Now in:** BBBAR_MODEL.md, sections 1.2, 10; BBBAR_FIT.md, section 1.1.

### design topic 3: Priors: role, source of the numbers; improving the measured list (AGREED, ≤ 2026-11-27; carried out in B1)
- **Context.** Q3.1, Q2. Which modes count as measured, and where prior numbers come from.
- **Facts.** The old "measured list" was built from the daughter-PDG products of the ancestor B of the D and of the
  lepton in comb + hadB; the top ~150 by yield were compared with PDG by hand, so coverage was incomplete.
- **Options.** (a) extend the hand-made list; (b) decay-table parser + automatic PDG matching (PDG Python API).
- **Decision.** (b): classify every mode as exclusive measured / exclusive estimated / PYTHIA, get BF_MC and per-mode
  c_k ± σ_k; r_meas and r_SL priors as yield-weighted combinations (not chosen by hand). Scripts to be written
  together when coding starts (the decay-table format and the ancestor-daughter truth variables need care).
  **Reason.** Measured modes are known; letting them float turns them into shape knobs.
- **Later.** Became step B1 (pieces 1-4, 2026-11-12 to 2026-11-27); r_meas replaced by nominal per-line c (4.1,
  2026-11-24); the BBbar_semileptonic prior replaced by r_SL and r_broad+gap (4.6, 4.7; I5).
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 3-5; BBBAR_MODEL.md, section 5.2.

### design topic 4: Where the generator might be wrong, how to test it, how CC and WC help (AGREED, ≤ 2026-11-27)
- **Context.** Q3.3, Q5. Find the missing physics before adding fit parameters.
- **Facts.** Two physical readings of the old fit (AGREED): PYTHIA's unmeasured decays give too many, too soft
  particles; data have more D from double charm (b → cc̄s) than MC. CC and WC have different mixes (design review 5).
- **Options.** (a) add parameters and fit on data; (b) hypothesis → fingerprint → comparison with existing
  data/MC plots, no fit.
- **Decision.** (b). Hypotheses H1 PYTHIA multiplicity (trend in p\*_D and nROE, similar in CC and WC), H2
  double-charm rate (mainly normalization, larger in CC: all upper-vertex D), H3 cascade leptons (low-p\*_ℓ trend,
  mainly CC; may be covered by H1). Observables p\*_D and p\*_ℓ separately (their sum blurs H1 and H3), nROE,
  M²miss. Keep rule: a parameter stays only if it improves both CC-comb and WC-comb fits, the cross-predictions,
  and has a sensible value; what remains sets u. **Reason.** Comparing patterns identifies missing physics
  without tuning on data.
- **Later.** Step B3. First input 2026-12-04: pre-tuning data/MC 0.83-0.86 in the window, falling with MissM2,
  rising with p_D_l, present before `lgb_comb`, run1 ≈ run2 (user); diagnostics script requested (2026-12-04).
- **Now in:** PART_B_PLAN.md, section 5.

### design topic 5: The Fisher matrix for the tuning design and the cut optimization (AGREED, ≤ 2026-11-27)
- **Context.** Q6. How to know which parameters the data determine and which CC-comb cut is best, without fitting
  data.
- **Facts.** The expected covariance C = F⁻¹ from an Asimov fit on MC; the existing JSON has HESSE errors.
- **Options.** (a) separate tools for model design and cut optimization; (b) one tool, two uses.
- **Decision.** (b): Use A = model design with the cut fixed (B4); Use B = CC-comb cut optimization with the model
  fixed (B7); first validated against the existing HESSE errors. **Reason.** The same quantity serves both uses.
- **Later.** 2026-12-04: the old HESSE is not a covariance (events counted twice), so validation became the Asimov
  closure (first run ratios 0.905-1.000, noise; 1.0000 after M6.6 on synthetic data; real check = rerun). The fit
  is the joint CC-comb + WC-comb one (M6.3), not "the CC-comb fit". Inputs: 5b Fisher matrix, 22 × 22.
- **Now in:** BBBAR_FIT.md, section 12; PART_B_PLAN.md, sections 6, 9.

### B7 target: what the CC-comb cut is optimized for (AGREED in principle, details PROPOSED; ≤ 2026-11-27)
- **Context.** Design review section 3 (design topic 5). How to judge a candidate CC-comb cut.
- **Facts.** The SR needs a prior on comb + hadB; it replaces Part A's combinatorial placeholder. Composition
  differences the fit resolves cost precision, not bias; unresolved ones can bias.
- **Options.** The old plan chose "option 3" (Fisher uncertainty + transfer term); the other options are not
  recorded in the sources (purity alone is rejected in the reasons).
- **Decision.** Target = expected σ_B/B = √(gᵀ C g) / B_SR (C from the Fisher matrix of the fit on MC Asimov,
  contamination priors and MC statistics included; g = ∂ SR yield / ∂ parameter) plus σ_transfer = u × D(CC-comb,
  SR); D(X, Y) = √Σ_c (f_X,c − f_Y,c)² over classes the model does not float; u = Δ / D from a cross-prediction
  missing by Δ (same D definition, so arbitrary parts cancel). Only MC enters; data only through the fakeD and
  continuum CR measurements. **Reason.** CC-comb exists to predict the SR, so judge it by that, not by purity; not
  looking at CC-comb data keeps the later data fit unbiased.
- **Later.** D defined precisely in B2.6 (2026-12-01); 2026-12-05: linear vs quadrature combination of the two terms
  found unspecified (OPEN, decide at B7).
- **Now in:** PART_B_PLAN.md, section 9; BBBAR_FIT.md, section 12; BBBAR_MODEL.md, section 3.3.

### design topic 6: Order of work (AGREED, ≤ 2026-11-27)
- **Context.** Q1. The cut target needs a model and u; the model needs data in a CR: circular.
- **Facts.** Old plan B.7 workflow: MC only (class codes at load, composition, Fisher check) → tuning code → data
  (models simple → complex, freeze, blind WC-tight, u) → cut optimization → final tuning and SR prior.
- **Options.** (a) optimize the cut first; (b) pre-tune at the baseline CC-comb, then optimize, then final tuning.
- **Decision.** (b): pre-tuning at the baseline CC-comb (B6) → cut optimization on MC (B7) → final tuning in the new
  CC-comb (B8); if the B6 model fails there, one more iteration from B6. **Reason.** Breaks the circle with one
  iteration at most.
- **Now in:** PART_B_PLAN.md, big picture and sections 8, 10.

### design topic 7: Validation (AGREED, ≤ 2026-11-27)
- **Context.** Q7. When is a model good enough; role of WC-tight and of the tag side.
- **Facts.** Cross-predictions possible CC-comb ↔ its band, CC-comb ↔ WC-comb; WC-tight is the only comb-rich data
  sample in the SR BDT region without signal.
- **Options.** none recorded.
- **Decision.** Ladder V1-V5 with pass criteria fixed beforehand; the simplest physical model that passes; the
  remaining non-closure sets u = Δ / D; final blind check WC-tight (B9); tag-side variables only if the check in
  the normalization-rich regions matches the H1 fingerprint; nROE origin first (I11). **Reason.** Criteria fixed
  before looking avoid tuning the test.
- **Later.** Carried to this topic: closure checks S042.609, Λ_cΛ̄_cK, D_sD_sK (4.4), D(\*)πℓν node tension (4.7).
  2026-12-02 (B2.9): WC-tight is far from the SR, so B9 tests the BDT extrapolation, not the SR composition.
  2026-12-05: the rungs V1-V5 are written in no document (OPEN, define before B6).
- **Now in:** PART_B_PLAN.md, section 13.

### design review 1: Goal and use of CC-comb (AGREED / STATED / PROPOSED, ≤ 2026-11-27)
- **Context.** What CC-comb must do and how the SR uses it.
- **Facts.** STATED: comb + hadB have large MC mismodeling, mainly from poorly simulated hadronic B decays; a
  normsys prior alone is not enough.
- **Options.** (a) CC-comb as a simultaneous fit channel (if pure enough); (b) data/MC correction applied in the SR
  with its uncertainty as normsys prior.
- **Decision.** AGREED: replace `lgb_comb` by an optimized cut selecting comb + hadB and suppressing other
  backgrounds, signal, normalization; comb + hadB in CC-comb must have SR-like composition and 2D fit-variable
  distribution. PROPOSED: (a) and (b) equivalent for the expected uncertainty if the prior keeps correlations (one
  pyhf normsys per eigenvector, on all affected templates). **Reason.** Same information either way.
- **Later.** (b) chosen in practice: fit in the CRs, propagate as eigen-NPs (M5, 2026-12-02/04).
- **Now in:** PART_B_PLAN.md, section 1; BBBAR_FIT.md, section 1.1.

### design review 2: Definitions of CC-comb (AGREED, ≤ 2026-11-27)
- **Context.** What counts as target and contamination, and how the region is built.
- **Facts.** The SR has no `combinatorial_prob` cut, so CC-comb is in effect a `sig_prob` sideband; closer to 0.52
  is more SR-like but more contaminated.
- **Options.** none recorded.
- **Decision.** Target `bkg_combinatorial` + `bkg_hadronicB_secondaryL`; contamination Dτν, D\*τν, D\*\*τν, Dℓν,
  D\*ℓν, D\*\*ℓν + gap, fakeD, continuum, fakeL, fakeTracks (fakeL and fakeTracks come from other sources);
  SR reference `lgb_tight`; chain MVA cut → BCS → D_M window as in the SR; disjointness at candidate level
  (CC-comb cut and not SR cut), event-level overlap accepted but measured (MC and data), with an optional veto to
  show its cost; auto binning per region. **Reason.** Same chain as the SR so the transfer is like for like.
- **Later.** Binning = Part A automatic rule (M5 addendum, 2026-12-03); D_M window kept as a column (B2.2).
- **Now in:** BBBAR_MODEL.md, sections 2.1, 2.2.

### design review 3: Contamination priors in the CC-comb fit (AGREED ≤ 2026-11-27; superseded 2026-12-03)
- **Context.** Contaminations must not be absorbed into the BBbar weights.
- **Facts.** Central values from MC. Widths: fakeD measured in the D_M sidebands, continuum (+ qq̄ fake D)
  off-resonance at the CC-comb cut; Dℓν, D\*ℓν 5 %; D\*\*ℓν + gap 50 %; Dτν, D\*τν 15 %; D\*\*τν 30 %; fakeL,
  fakeTracks 20 %; BBbar_semileptonic (target, fixed at 1 in the old tuning) 10 % (5 % in the first-model proposal).
- **Options.** zero width (rejected: a mismodeled contamination is silently absorbed) vs priors.
- **Decision.** Priors with the widths above. **Reason.** As options.
- **Later.** 2026-12-03 (M5 addendum): the model weights the SL contaminations (no separate prior; r_SL, r_bg and c
  carry them); fakeD free per region and channel with sideband terms; every qq̄ event a normsys from off-resonance
  (5a); fakeTracks 20 %; fakeL none (misID systematic to do). BBbar_semileptonic → I5.
- **Now in:** BBBAR_FIT.md, sections 2.5, 2.6.

### design review 4: Inputs and baseline (STATED / PROPOSED, ≤ 2026-11-27; baseline superseded 2026-12-01)
- **Context.** Old plan B.4: the inputs of the tuning (luminosity, nominal settings, CC-comb chain) and the existing
  tuning result the new model replaces. Diagnosis in design topic 2.
- **Facts.** STATED: run1 ≈ 365/fb, run2 (partial) ≈ 125/fb, total ≈ 490/fb, generic MC 4 × data. Nominal tuning
  `kinematic-2d-plus-roe`, ROE strength 1, ROE tail ≥ 14, `cap_nbody=5`, `weight_ell_side=True`, no mode replacement,
  run1 + run2. CC-comb trees = `lgb_comb` then BCS; the tuning adds `common_cut` = 1.855 < D_M < 1.885 and
  fakeD_prob < 0.1 and sig_prob < 0.1. Existing result (e channel): measured hadronic 2.10 ± 0.06, 2-body and 4-body
  0.001 (lower limit), 3-body 0.69 ± 0.11, 5+-body 0.21 ± 0.04; correlations −0.77, −0.78; deviance 451 (173 2D bins)
  and 262 (15 ROE bins). Measured list built from daughter-PDG products, top ~150 by yield compared with PDG by hand.
- **Options.** BDT-sideband definition: the trees' chain vs ANALYSIS_CONTEXT / August slides
  (`combinatorial_prob>0.6, sig_prob<0.1, fakeD_prob<0.1, continuum_prob<0.4`): OPEN then, settled in I1.
- **Decision.** Baseline for comparisons (STATED) `lgb_comb` + `common_cut`, then BCS. PROPOSED: optimize on run2 MC
  scaled to 490/fb; HESSE check with the trees' exact chain (both I8). Diagnosis of the old weights AGREED (design
  topic 2), two physical readings (design topic 4); measured list replaced by the automatic PDG matching of B1
  (design topic 3). **Reason.** Records the starting point the new model is compared with.
- **Later.** 2026-12-01 (user, B2.3): all trees regenerated without BCS; baseline and tuning region `lgb_comb` → BCS
  without `common_cut`, D_M window kept as column `dm_region`. 2026-12-04: the old objective counts every event twice,
  its HESSE is no covariance (design topic 2); old deviance 713 = 451 + 262 treated as one fit (Writer-checks).
- **Now in:** BBBAR_FIT.md, section 1.1; BBBAR_MODEL.md, sections 1.2, 10; details here in design topic 2, I1, I8.

### design review 5: The wrong-charge sample (AGREED in principle, ≤ 2026-11-27)
- **Context.** A second sample with a different mix of the same physics.
- **Facts.** Trees `B0_wc_e`, `B0_wc_mu` (run1, run2), same paths and branches as CC. Same B: charm and lepton have
  opposite charge, so WC has essentially no signal, normalization or hadB. Different B: D from b → c of one B +
  primary lepton of the other is same-sign; it reaches CC only through B⁰ mixing (χ_d ≈ 0.19); CC comb comes from
  D + cascade lepton or upper-vertex D + primary lepton. So WC ℓ side mostly semileptonic, D side mostly single
  charm (confirmed by the share tables 2026-12-01: ℓ-side B 75 % SL in WC-comb).
- **Options.** none recorded.
- **Decision.** Roles: (1) test by cross-prediction (also CC-comb ↔ band); (2) size u = non-closure / composition
  difference; (3) constrain in a joint CC-comb + WC-comb fit. AGREED: WC-comb in the tuning; WC-tight blind
  verification once the model is frozen (B9). **Reason.** A model that works in one mix only fits the sample, not
  the physics.
- **Later.** Joint fit is the default (M6.3, 2026-12-04); single-region fits for cross-predictions via `--regions`.
- **Now in:** BBBAR_MODEL.md, section 2.5; PART_B_PLAN.md, sections 2, 13.

### design review 6: First-model parameter proposal (PROPOSED ≤ 2026-11-27; fixed by B1 pieces 3-4, M2)
- **Context.** First parameter list of design topics 2-4, updated in the old plan with the B1 decisions.
- **Facts / superseded values.** r_meas (one scale for measured lines) → replaced by nominal per-line c (4.1, 4.2).
  r_SL 1.00 ± 0.05. r_broad+gap written "1.0 ± 0.86 lognormal" → code median 1, σ_ln = ln 1.86 = 0.621 (same prior,
  other wording). Gap nuisances D/D\* ± 50 %, non-resonant 0 ↔ remainder, η/ππ ± 50 %, shape proxy. ε 0.2 ± 0.2
  with R = 5.850 (B⁰), 7.189 (B⁺) → code 5.8504 / 7.1885. θ −0.35 ± 0.35. w_D₁: D\*π × 1.073, Dππ × 0.891, nuisance
  ±0.046 / ±0.076 → code 1.07311 / 0.89075, σ(w₃) = 0.069 by rate conservation (0.076 superseded); now k_d1 0 ± 1.
  N₁ free, one for B⁰ and B⁺ (compare unitarity 1.134 / 1.170). N₂ 0.93 ± 0.13, r_s 1.00 ± 0.25, ρ −0.6. a free,
  exp(a n)/⟨exp(a n)⟩ per (|B|, PYTHIA cell), n = stored daughters without PHOTOS photons (7 slots). Charmless fixed
  (≤ 0.17 % of the yield). p\*_D slope later if needed. FF and broad-D\*\* lineshape not a BBbar parameter (4.8).
- **Options.** see the B1 points named.
- **Decision.** As now in the model. **Reason.** See the B1 points (3.x, 4.x, M2-x).
- **Later.** Status "weights, r_SL/r_broad+gap, nuisances, toys still to be coded (B5)" (2026-11-27) and "M3-M6 OPEN"
  superseded: M2 2026-11-30, M3 2026-12-01, M4 2026-12-02, M5 2026-12-04, M6 implemented 2026-12-04. Names
  r_broad+gap → r_bg, w_D₁ → k_d1 (PB table, 2026-12-05).
- **Now in:** BBBAR_MODEL.md, section 6 and "Parameters at a glance".

### design review 12: Reasoning behind the main choices (AGREED, ≤ 2026-11-27)
- **Context.** Old plan "Reasoning behind the main choices" (Part B, plus the Part C bullet on the comb model): the
  one-line reasons of the design, collected in one place.
- **Facts.** (1) Target = uncertainty of the SR comb prediction: CC-comb exists to predict the SR, judged by that,
  not by purity alone. (2) MC-only target: choosing the cut without CC-comb data keeps the later data fit unbiased.
  (3) Priors on contaminations: with zero width a mismodeled contamination is silently absorbed into the BBbar
  weights. (4) Wrong-charge sample: a different mix of the same physics adds equations; a model that works in one mix
  only fits the sample. (5) Parameters attached to decay steps: the generator multiplies the step probabilities, so
  such corrections multiply exactly and transfer. (6) Regularization: similar-shape classes are degenerate;
  unregularized weights trade against each other (the 2.1 and the zeros) and do not transfer. (7) Priors from the
  decay table and PDG: measured modes are known; floating them turns them into shape knobs. (8) Fingerprints before
  fits: predicted patterns vs existing data/MC plots identify the missing physics without tuning on data. (9) K_L
  outside the comb model (Part C): K_L acts on every component through the ROE; fitting it in CC-comb would make the
  comb parameters absorb a global effect.
- **Options.** see the points named below.
- **Decision.** Reasons of: (1), (2) B7 target; (3) design review 3; (4) design review 5; (5), (9) design topic 1;
  (6) design topic 2; (7) design topic 3 and 4.1-B (b3); (8) design topic 4. **Reason.** –
- **Now in:** BBBAR_FIT.md, section 1.1; BBBAR_MODEL.md, sections 1.1-1.2; full records under the points named.

### I1: Which BDT-sideband definition is current (DECIDED, ≤ 2026-11-27 to 2026-12-01)
- **Context.** Two definitions of the tuning region were in use.
- **Facts.** Tuning trees `MC/Data_{e,mu}_comb` = `lgb_comb` (then said to include BCS); the tuning adds
  `common_cut` = 1.855 < D_M < 1.885 and fakeD_prob < 0.1 and sig_prob < 0.1. `docs/ANALYSIS_CONTEXT.md` and the
  August slides: `combinatorial_prob>0.6, sig_prob<0.1, fakeD_prob<0.1, continuum_prob<0.4`. Old baseline for
  comparisons: `lgb_comb` + `common_cut`, then BCS.
- **Options.** (a) `lgb_comb` + `common_cut`; (b) the slide definition; (c) `lgb_comb` → BCS only.
- **Decision.** (c), user 2026-12-01; later the tuned B7 cut → BCS; the D_M window becomes the `dm_region` column.
  **Reason.** Keep information as columns, not cuts (B2.2); the region is redefined at B7 anyway.
- **Later.** `common_cut` only in `Old_scripts/5_BBbkg_weights_optuna_minuit.py` since M6 (2026-12-04);
  ANALYSIS_CONTEXT.md still to update.
- **Now in:** BBBAR_MODEL.md, sections 2.2, 2.3; PART_B_PLAN.md, section 15.

### I2: Old fakeD scale factors (AGREED, user 2026-11-30; DONE 2026-12-04)
- **Context.** `5_BBbkg_weights_optuna_minuit.py` hard-coded fakeD × 0.87 (run1) / 1.0 (run2). (User comment 4 on the scope, 2026-11-30; also recorded as M1-fakeD: 0.87 run1 / 1.0 run2 old and inconsistent between the runs, one reason for Part A.)
- **Facts.** The factors were measured with an older SR cut.
- **Options.** none, user decision.
- **Decision.** Obsolete; re-measure fakeD with the tuned SR cut (D_M sidebands), run1 and run2 alike; remove from
  the script in M6. **Reason.** Stale and run-asymmetric. The old plan B.3 was updated the same day.
- **Later.** 2026-12-03 (M5 addendum): fakeD a free normalization per region and channel, fixed by the sideband
  terms of the same fit; removed in M6 (2026-12-04).
- **Now in:** BBBAR_FIT.md, sections 1.1, 2.5.

### I3: Do single and double charm share one slope a? (OPEN, ≤ 2026-11-27)
- **Context.** Multiplicity slope of PYTHIA decays.
- **Facts.** H1 and H2 act on different classes.
- **Options.** (a) one a; (b) separate a for single and double charm.
- **Decision.** One a to start (M2-f, 2026-11-30); the B4 Fisher run decides. **Reason.** Fewest parameters until
  the data show they can separate them.
- **Now in:** BBBAR_MODEL.md, sections 6.7, 10.

### I4: Which parameters the data can determine (OPEN, ≤ 2026-11-27)
- **Context.** Free, prior, merged or fixed per parameter.
- **Facts.** Method AGREED in design topic 5.
- **Options.** none yet.
- **Decision.** Decided by the B4 Fisher run (Use A). **Reason.** —
- **Later.** 2026-12-04: Use A from the committed 5b Fisher matrix; questions carried: r_SL, r_bg, ε prior or free;
  comb FF size; r_SL prior vs drawn σ_c overlap.
- **Now in:** PART_B_PLAN.md, section 6; BBBAR_MODEL.md, section 10.

### I5: BBbar_semileptonic prior (AGREED in design topic 3; replaced 2026-11-26/27)
- **Context.** The semileptonic part of the target was fixed at 1 in the old tuning.
- **Facts.** Proposed width 10 % (5 % in the first-model proposal).
- **Options.** (a) a width chosen by hand; (b) a yield-weighted combination of the per-line c.
- **Decision.** (b) (design topic 3). **Reason.** Derived, not chosen by hand.
- **Later.** B1 piece 4 (4.6, 4.7): r_SL 1.00 ± 0.05 for D, D\*, narrow D\*\* ℓν (τ follow) and r_broad+gap
  (lognormal, median 1, factor 1.86 at 1σ).
- **Now in:** BBBAR_MODEL.md, sections 6.9, 6.10.

### I6: Cut directions; band next to the SR (PROPOSED, ≤ 2026-11-27; user 2026-12-01)
- **Context.** Which BDT outputs the B7 cut may use and in which direction.
- **Facts.** BDT probabilities sum to 1 (see B2.7).
- **Options.** several bands vs one.
- **Decision.** Directions `sig_prob <`, `fakeD_prob <`, `continuum_prob <`, `combinatorial_prob >`; optional lower
  bound on `sig_prob` for a band; user 2026-12-01: one band only, chosen later from the `sig_bin` column (< 0.1,
  0.1-0.3, ≥ 0.3). **Reason.** Few slices: statistics drop with each slice.
- **Now in:** PART_B_PLAN.md, section 9; BBBAR_MODEL.md, section 2.2.

### I7: Priors as nuisances; Optuna then Minuit; Barlow-Beeston-lite (PROPOSED ≤ 2026-11-27; superseded in part 2026-12-03/04)
- **Context.** How priors and MC statistics enter the tuning.
- **Facts.** MC = 4 × data: the MC term adds about 25 % to each bin variance (variance m + Σw²).
- **Options.** none recorded.
- **Decision (proposed).** One θ_k per constrained component, yield × (1 + width)^θ_k, penalty θ_k²; Optuna explores
  the model parameters at θ = 0, Minuit fits all; the HESSE block of the model parameters is the SR prior, widened by
  the contaminations. BB-lite: one γ per bin with Gaussian prior δ = √Σw² / m; closed form γ = ½[(1 − mδ²) +
  √((1 − mδ²)² + 4nδ²)], no extra Minuit parameter. **Reason.** Zero-width contaminations would be absorbed; MC
  statistics are not negligible.
- **Later.** BB-lite DONE (M5 addendum, 2026-12-03); normsys linear (1 + width·θ) in code, pyhf form to check at B10;
  Optuna dropped, Minuit only (M6.2, 2026-12-04); SR prior = M5 eigen-NPs, not a HESSE block.
- **Now in:** BBBAR_FIT.md, sections 2.5, 3; "Decisions at a glance".

### I8: Optimization statistics; HESSE check with the trees' exact chain (PROPOSED, ≤ 2026-11-27)
- **Context.** Which MC the B7 optimization uses; how to check the Fisher tool.
- **Facts.** run1 ≈ 365/fb, run2 (partial) ≈ 125/fb, total ≈ 490/fb; generic MC 4 × data (run2 MC ≈ 500/fb).
- **Options.** none recorded.
- **Decision (proposed).** Optimize on run2 MC scaled to 490/fb; the target models the template statistics of
  run1 + run2 MC. For the HESSE check, reproduce the trees' exact chain (`lgb_comb` → BCS → `common_cut`).
  **Reason.** Independent MC for the choice; like-for-like check.
- **Later.** HESSE part moot: old HESSE is not a covariance (2026-12-04), `common_cut` dropped (2026-12-01), trees
  without BCS; replaced by the Asimov closure.
- **Now in:** PART_B_PLAN.md, section 9.

### I9: WC-comb cut and BCS (PROPOSED, ≤ 2026-11-27)
- **Context.** How WC-comb follows CC-comb.
- **Facts.** none recorded.
- **Options.** none recorded.
- **Decision (proposed).** WC-comb gets the same cut as CC-comb and its own BCS. **Reason.** Same BDT region, other
  charge.
- **Later.** M6 (2026-12-04) applies `lgb_comb` → BCS to the WC trees (BDT evaluated at load).
- **Now in:** PART_B_PLAN.md, section 9; BBBAR_MODEL.md, section 2.2.

### I10: Fit models and tuning variables (AGREED, ≤ 2026-11-27)
- **Context.** Which histograms the tuning and the target use.
- **Facts.** none recorded.
- **Options.** `kinematic-2d`, `kinematic-2d-plus-roe`, `missm2-roe-2d`; SR fit variables or others.
- **Decision.** Keep all three as options in the tuning and the target; the tuning variables need not be the SR fit
  variables; p\*_D and p\*_ℓ separately are candidates. **Reason.** H1/H3 fingerprints need them separately.
- **Later.** 2026-12-04: `kinematic-2d` is the default; `kinematic-2d-plus-roe` is study only (every event enters
  twice: not a likelihood).
- **Now in:** BBBAR_FIT.md, section 2.2.

### I11: Origin of the nROE mismatch before the ROE term steers the model (AGREED, ≤ 2026-11-27; part of validation)
- **Context.** The ROE term pulls the old fit (deviance 262 for 15 nROE bins).
- **Facts.** none recorded.
- **Options.** none recorded.
- **Decision.** First find the origin: off-resonance data show detector and beam-background effects; a Dℓν-rich
  region adds one generic B. **Reason.** Otherwise the model absorbs a detector or global effect.
- **Now in:** PART_B_PLAN.md, section 5.

### I12: File layout (AGREED in principle, ≤ 2026-11-27)
- **Context.** Where the Part B steps run.
- **Facts.** none recorded.
- **Options.** none.
- **Decision.** One model definition and code base; notebook 8 (MC only, writes the CC-comb definition), the tuning
  script (data), a validation section or notebook 9; shared model in `utilities.py` (where the former
  `bbbar_reweighting.py` code went). **Reason.** Steps run separately, share one model.
- **Later.** The model lives in `scripts/tools/` (piece 5, merge or re-export at the end of B1); notebooks 8 and 9
  do not exist (2026-12-05). PLAN_B called it PROPOSED, DR "AGREED in principle".
- **Now in:** PART_B_PLAN.md, section 15.

### I13: Variables that may be needed later (record, ≤ 2026-11-27)
- **Context.** Old plan "Notes: variables that may be needed later".
- **Facts.** Already in the ntuples and kept at load: `nMC_K_L`, `B0_nROE_Tracks_my_mask`, `D_CMS_p`, `ell_CMS_p`,
  truth mother PDGs and daughter lists. Only if C1 shows K_L matters: K_L ancestry, momentum and polar angle, ROE
  cluster flag/energy. Next reprocessing: daughter count and 10 slots (7 non-photon daughters in 3.5-6.5 % of comb),
  signed ancestor-B PDG (flavor unknown for 0.3-1.9 %; 34 final states differ B⁰/B̄⁰), tag-side B daughters,
  four-vectors, MCAmbulance/HAMMER inputs, `mcDaughter(0, M)`.
- **Options.** none.
- **Decision.** All new reconstruction variables requested together in one reprocessing. **Reason.** Reprocessing
  is the expensive part.
- **Later.** Tag-side daughters covered by the event-level truth of both B (4.8).
- **Now in:** BBBAR_MODEL.md, section 7; NEXT_REPROCESSING.md; PLAN_C_KL_CHECK.md (K_L variables).

### B2.1: Region names (AGREED, DONE 2026-12-01)
- **Context.** Two kinds of CR (by BDT cut, by charge); "CR" alone ambiguous (user).
- **Facts.** none recorded.
- **Options.** "sideband" vs "comb" naming.
- **Decision.** SR (CC, `lgb_tight`), CC-comb (CC, `lgb_comb`), WC-tight (WC, `lgb_tight`), WC-comb (WC,
  `lgb_comb`). **Reason.** "comb", because the D_M sidebands live in the same tables.
- **Later.** Implemented: `pdg_match.REGIONS` and `_region` (old tags still read); 8 CR tables renamed
  (`bbbar_modes_<run>_<ch>_CC-comb.csv`, `..._WC-comb.csv`; former `_combCR`, `_wc_combCR`), tag column, tests,
  notebooks (WC-tight export added to the four `5_Plot_WC_*`), all docs.
- **Now in:** BBBAR_MODEL.md, section 2.2.

### B2.2: Columns instead of cuts (AGREED, DONE 2026-12-01)
- **Context.** Cutting the D_M sidebands away loses information (user).
- **Facts.** none recorded.
- **Options.** none.
- **Decision.** Keep such information as a column; rule for future steps too. `dm_region` ('window' 1.855-1.885,
  'sideband' < 1.85 or > 1.9, 'gap' between) and `sig_bin` (< 0.1, 0.1-0.3, ≥ 0.3). **Reason.** As context.
- **Later.** Code: `utilities.export_bbbar_decay_mode_tables` splits by both; `decay_mode_table` takes group columns;
  `bbbar_model.class_shares`, `load_classified` take a `dm_region` filter; old 12 tables read as 'all'; tests in
  `test_decay_table.py`. The 'gap' label is never filled (B2.9).
- **Now in:** BBBAR_MODEL.md, section 2.4; PART_B_PLAN.md, section 2.

### B2.3: Tuning region and the selection chain (DECIDED, user 2026-12-01; notebooks DONE; script DONE 2026-12-04)
- **Context.** Records said the `MC_*_comb` trees were "`lgb_comb`, then BCS"; the CC-comb export (cells 2-3 of
  `Notebooks/Plotting/6_Plot_BBbkg_*`) and the tuning script applied no BCS.
- **Facts.** User: all trees were regenerated without BCS, the comb trees included; `MC_*_loose` too (PLAN_A
  corrected).
- **Options.** none, user decision.
- **Decision.** Tuning region `lgb_comb` → BCS (later the tuned cut → BCS); `common_cut` dropped; all sample tables
  cut → BCS; SR tables `lgb_tight` → BCS. **Reason.** Same chain everywhere.
- **Later.** 2026-12-01: CC-comb loading cells use `util.apply_mva_bcs(..., lgb_comb, library=None)` (cut on stored
  probabilities, BCS on minimum `B_D_ReChi2`) on MC and data. 2026-12-04: same step in `bbbar_io.load_region` (M6),
  with `common_cut` and the fakeD factors removed.
- **Now in:** BBBAR_MODEL.md, sections 2.2, 2.4; BBBAR_FIT.md, section 2.7.

### B2.4: WC-tight (AGREED 2026-12-01; MC exported 2026-12-02)
- **Context.** The records listed WC-tight MC composition under B2 but also called it the blind check of B9.
- **Facts.** none recorded.
- **Options.** none.
- **Decision.** MC composition exported and used like the other regions; data not looked at before B9. **Reason.**
  Composition needs MC only; blindness protects the check.
- **Later.** MC-only export cell in the four `5_Plot_WC_*` notebooks. 2026-12-04 (user, M6): "a CR like the others
  (data can be unblinded), not in the tuning, only validates"; every BB̄ event weighted, normalizations stay 1.
  2026-12-05 (user, AGREED): data blind until B9, then unblinded like any other control region.
- **Now in:** PART_B_PLAN.md, sections 2, 11; BBBAR_MODEL.md, sections 1.3, 2.2.

### B2.5: e and μ (AGREED 2026-12-01)
- **Context.** Are the lepton channels and runs similar enough to sum?
- **Facts.** D(e, μ), all classes: 11.8 % (CC-comb), 10.6 % (SR), 9.2 % (WC-comb). ℓ-side r_SL e/μ: 23.0/43.7 %
  (CC-comb), 21.0/37.3 % (SR), 51.3/68.9 % (WC-comb); hadB 18.1 % (e) vs 10.9 % (μ) of CC-comb. Likely the muon
  momentum threshold (0.6 vs 0.3 GeV) removes soft cascade leptons. run1 vs run2: D = 1.5/3.1/1.1 % (CC-comb/SR/
  WC-comb); largest SR r_SL 15.0 vs 17.4 % (e), cause unknown.
- **Options.** sum channels vs per channel.
- **Decision.** Every B2 output per lepton channel; runs summed. **Reason.** Channels differ strongly; the tuning is
  per channel already.
- **Later.** The tuning became joint e + μ with shared physics parameters (M6.3, 2026-12-04).
- **Now in:** BBBAR_MODEL.md, section 3.5.

### B2.6: The distance D (AGREED 2026-12-01; D_M window since 2026-12-02)
- **Context.** User asked for an explanation (2026-12-01). The model corrects only differences its parameters follow;
  the rest may bias CC-comb → SR; D summarizes it, u × D enters the SR uncertainty.
- **Facts.** Group-level sets gave D(CC-comb, SR) "after N₁, N₂" 3.05 %; class-level 2.33 % (12 tables).
- **Options.** group-level vs finest class level; one B vs both B; raw vs with c; renormalized inside a set or not.
- **Decision.** Fractions over the whole comb + hadB yield at the finest class level (`bbbar_model.CLASSES`), both B
  of comb, nominal c, D_M window, not renormalized; three sets reported (`all`, `no_N1N2`, `no_model`); the set is
  fixed at B6 with the model. **Reason.** Finest classes do not hide differences; the set depends on the model.
- **Later.** 2026-12-02: 7.07 / 2.31 / 1.65 % (B2.9).
- **Now in:** BBBAR_MODEL.md, section 3.3.

### B2.7: Band next to the SR (AGREED 2026-12-01)
- **Context.** Whether and how the CC-comb band next to the SR (missing table of 1.23) is defined.
- **Facts.** BDT probabilities sum to 1, so `combinatorial_prob > 0.5` forces `sig_prob < 0.5`; a band reaching the
  SR edge (0.52) needs a looser comb cut.
- **Options.** several slices vs one band.
- **Decision.** One band, by merging the coarse `sig_bin` bins; a band touching the SR is a question for B7.
  **Reason.** Statistics drop with each slice.
- **Now in:** BBBAR_MODEL.md, section 2.2; PART_B_PLAN.md, section 9.

### B2.8: What still needs the ntuples (re-export DONE 2026-12-02; rest PROPOSED)
- **Context.** Inputs B2 could not compute from the mode tables.
- **Facts.** none recorded.
- **Options.** none.
- **Decision.** Re-export of the 16 tables (4 regions × 2 channels × 2 runs) with `dm_region`, `sig_bin`: DONE by the
  user (2026-12-02). Proposal, not decided: a joint comb table (D-side × ℓ-side class, exact product weight) and
  p\*_ℓ / p\*_D per class (exact comb composition, M3 slopes; a draft function was in the session scratchpad
  `b2/drafts/`, not committed). Correct statistical errors of D need Σw² per mode (not stored). **Reason.** —
- **Now in:** BBBAR_MODEL.md, section 10; PART_B_PLAN.md, section 4.

### B2.9: Rerun on the re-exported tables (DONE 2026-12-02)
- **Context.** B2 was coded on the 12 old tables (no D_M split, no WC-tight).
- **Facts.** Run `python3 scripts/tools/bbbar_model.py` (`write_composition_tables`), tests 38/15/16 pass after
  data-pin updates (file count 12 → 16, WC-tight region; run1 e CC-comb counts 17842 → 17676, 24149 → 23884,
  56756 → 56188, 81145 → 80080, 6748 → 6684, 19272 → 19074, wrong-order 8 unchanged; shares 23.8 → 23.9,
  39.7 → 39.6, 39.66 → 39.60; D 0.0712 → 0.0709, 0.0167 → 0.0166); no code changed. Yields unchanged except
  run1_e_CC-comb (comb 171457 → 169314, −1.25 %; hadB 37762 → 37347, −1.10 %). WC-tight comb + hadB Σw 73.2k (e) /
  43.1k (μ). 99.0-99.2 % in the window, none in the gap (reconstruction keeps only 1.79-1.82, 1.855-1.885,
  1.92-1.95 GeV, `Recon_scripts/2_Reconstruction.py:137`); window vs sideband D = 0.9-3.0 %. hadB (window):
  CC-comb 17.9/10.8 %, SR 35.4/34.8, WC-comb 2.1/0.1, WC-tight 2.7/0.2 (e/μ). ℓ-side r_SL WC-tight 56.0/74.0 %.
  Before/after: D(SR, CC-comb) 7.12/2.33/1.67 → 7.07/2.31/1.65 %; D(CC-comb, WC-comb) 16.30/14.79/4.42 →
  16.28/14.78/4.43 %; all other leverages within 0.02 points; distances ≤ 0.05, CC-comb shares ≤ 0.1
  (39.66 → 39.60), see MM3. WC-tight vs WC-comb mostly a (+0.57 % per 0.1), ν
  (+0.58 %), r_bg (−2.1 % per step).
- **Options.** none (record).
- **Decision.** Correction (user, 2026-12-02): the missing gap and unchanged CC-comb yields are not abnormal (a first
  version listed them as questions). Rule: read the reconstruction script and the notebooks before calling a file
  abnormal. Reading: WC-tight (D = 4.2 % to WC-comb, 19.7 % to SR; 8.2 % `no_model`) tests the BDT extrapolation
  `lgb_comb` → `lgb_tight` on wrong-charge events, not the SR composition. **Reason.** —
- **Now in:** BBBAR_MODEL.md, sections 2.4, 3.3-3.5; rule in NEXT_SESSION.md (commit 860ae26).

## 2. Decay file parsing (piece 1)

Step B1, piece 1: decay-file parser and generator classification (exclusive vs PYTHIA), scouting of the PDG match, the sample tables. Ids 1.1-1.23 are those of the piece-1 point table; 1.F1-1.F3 are dated scouting findings.

### 1.1: Input of the parser: decay-mode tables from the samples (DONE, 2026-11-12)
- **Context.** The parser and the whole of step B1 need, per sample, the stored first-generation B decays of the BBbar background, in a form that can be tested.
- **Facts.** `utilities.export_bbbar_decay_mode_tables` (with `utilities.decay_mode_table`) from the `classify_mc_dict` samples: comb {charged, neutral} B × {D side, ℓ side}, hadB {charged, neutral} (D side only: D and lepton share one B). One row per (canonical mode, raw order), signed PDG codes, count, `mode_total`, `n_orders`, `n_daughters` (photons included), `truncated`. First version wrote six fixed-name files (run1 e, `MC_e_comb`).
- **Options.** none, design choice.
- **Decision.** Six tables per sample as above; they are also the test data of the step. **Reason.** comb has two B decays per candidate (D side, ℓ side), hadB one.
- **Later.** 2026-11-12: one tagged file per sample (point 1.20). 2026-12-01: the six fixed-name files no longer in `csv_output`; tests read `bbbar_modes_run1_e_CC-comb.csv`, which reproduces them exactly.
- **Now in:** DECAY_TABLE_AND_PDG.md, section 3.3

### 1.2: Signed or absolute PDG codes (DONE, 2026-11-12)
- **Context.** Key of a mode in the decay-mode tables.
- **Facts.** `abs()` merges B⁺ → D⁻π⁺π⁺ with B⁺ → D⁺π⁻π⁺ and loses the B flavor needed to pick the block of the decay file.
- **Options.** (a) absolute codes: merges different decays, ruled out; (b) signed codes.
- **Decision.** Signed PDG codes. **Reason.** as in Facts.
- **Now in:** DECAY_TABLE_AND_PDG.md, section 3.3

### 1.3: Which daughter order identifies a mode (DONE, 2026-11-12)
- **Context.** The ntuple stores daughters in generator order; the same final state can appear in several orders.
- **Facts.** Canonical order = daughters sorted by |PDG|, particle before antiparticle, empty slots last. Raw order carries generator information (EvtGen writes the `.dec` line order).
- **Options.** (a) raw order as key: splits one mode into several rows; (b) canonical order as key, raw order kept.
- **Decision.** (b). **Reason.** canonical order identifies the physical mode; raw order is needed for the generator cross-check (1.4, 1.9).
- **Now in:** DECAY_TABLE_AND_PDG.md, section 3.3

### 1.4: Daughter order as a PYTHIA tag (STATED, superseded, 2026-11-12)
- **Context.** Design topic 3 (`B_DESIGN_REVIEW.md`, section 6, "Topic 3 decision in full") had an exclusive-vs-PYTHIA ambiguity: the same final state could come from either generator.
- **Facts.** STATED: EvtGen writes daughters in the `.dec` line order, PYTHIA does not. A mode seen in more than one order has PYTHIA contributions; candidates in `.dec` order are EvtGen or PYTHIA by chance (likely in 2-body modes). In the run1 e CC-comb tables up to 52 % of the comb neutral D-side candidates are in modes seen in > 1 order (1.5).
- **Options.** (a) order as tag, giving a lower bound on the PYTHIA share per mode; (b) mode lookup (became possible with 1.9).
- **Decision.** First (a) (STATED input), then superseded by (b) the same day. **Reason.** The scouting (1.9) showed exclusive and PYTHIA final states are disjoint, so the mode itself identifies the generator; the order is only a cross-check.
- **Later.** 2026-11-12 superseded by 1.9; source check 2026-11-18.
- **Now in:** DECAY_TABLE_AND_PDG.md, section 3.1

### 1.5: First findings in the run1 e CC-comb tables (DONE, 2026-11-12)
- **Context.** First look at the six tables before writing the parser (sample `MC_e_comb`, `lgb_comb` + BCS, no `common_cut`).
- **Facts.** Candidates / distinct modes / top-150 coverage / candidates in modes with > 1 order: comb charged D 32,745 / 4,479 / 62 % / 31 %; comb charged ℓ 32,745 / 5,332 / 66 % / 12 %; comb neutral D 138,712 / 13,321 / 45 % / 52 %; comb neutral ℓ 138,712 / 15,831 / 52 % / 32 %; hadB charged 10,827 / 1,138 / 80 % / 31 %; hadB neutral 26,935 / 2,014 / 79 % / 24 %. Checks passed: no quark/string codes, no −1 before a filled slot (−1 = empty slot); one ancestor-B list per candidate; comb D- and ℓ-side B both charged or both neutral; hadB D and lepton lists identical in 100 %. Photons among B daughters: 16-21 % of ℓ side (FSR in SL decays) vs 3-6 % of D side. 7th slot filled for 4-7 % of comb (< 1 % hadB).
- **Options.** (a) hand-made measured list: top 150 modes cover only 45-66 % of comb, ruled out; (b) automatic classification.
- **Decision.** Automate the classification (step B1); remove photons to identify a mode and keep a radiative flag (consistent with `measured_pdg_rad`); request more daughter slots. **Reason.** coverage numbers above; PYTHIA contributes widely; a hidden 8th daughter could be a second charm hadron.
- **Later.** 2026-12-01 (user): the trees were regenerated without BCS; the re-exported tables apply cut → BCS in the notebooks. The re-export of 2026-12-02 has about 1.2 % fewer candidates in run1 e CC-comb. 10 slots and daughter count requested (`NEXT_REPROCESSING.md`).
- **Now in:** DECAY_TABLE_AND_PDG.md, section 3.3 (condensed scouting facts)

### 1.6: Is the decay file the one of the production? (STATED, 2026-11-12)
- **Context.** All c are relative to the decay file; it must be the file MC16rd used.
- **Facts.** `Samples/dec/DECAY_BELLE2_rel08.DEC` is byte-identical to `decfiles/dec/DECAY_BELLE2.DEC` of basf2 release-08-00-10 and release-08-03-00, differs from release-08-00-00. STATED: MC16rd used release-08-00-08, -08-00-10, -08-01-10, -08-03-00. Externals version unknown. `validation_report` checks the veto and order convention but cannot tell whether hadronic lines or BFs are those of the production.
- **Options.** none, user decision.
- **Decision.** Use this file; release differences within MC16rd taken as negligible and not followed up; externals not traced (user, STATED). **Reason.** byte identity with two of the four releases used.
- **Now in:** DECAY_TABLE_AND_PDG.md, section 2.1 (and section 13, open item "externals version not traced")

### 1.7: Structure of the decay file (DONE, 2026-11-12)
- **Context.** What the parser must handle.
- **Facts.** Four explicit B blocks, one decay per line, no continuation lines. B0/anti-B0: 1381 lines, 20 PYTHIA (48.3 % BF), 1299 exclusive BF > 0 (51.7 %), 62 zero-BF; B+/B-: 1181, 16 (43.3 %), 1131 (56.7 %), 34. Conjugate blocks not mirrors: 34 neutral and 18 charged final states differ (e.g. K*S/K*L alias lines keep K*0 in the anti-B0 block). Alias lines (K*S, K*L, K*0T) share one final state.
- **Options.** (a) parse one block and conjugate: wrong for the 34 + 18 asymmetric states; (b) parse all four as written.
- **Decision.** (b); alias lines summed into one final state (BF_MC). **Reason.** asymmetries above.
- **Now in:** DECAY_TABLE_AND_PDG.md, section 2.2

### 1.8: Name → PDG map (DONE, 2026-11-12)
- **Context.** The decay file uses EvtGen names; the ntuples PDG codes.
- **Facts.** The `particle` package fails on 17 names (D'_1±, D(2S), D*(2S), Xu, Xsd, Xsu) and gives a wrong code for f'_0.
- **Options.** (a) `particle` package: failures above; (b) basf2 `evt.pdl`.
- **Decision.** (b), committed as `Samples/dec/evt_rel08.pdl` (STATED: release-08 EvtGen particle list). **Reason.** it is the list EvtGen used.
- **Later.** committed next to the decay file (1.22).
- **Now in:** DECAY_TABLE_AND_PDG.md, section 2.1

### 1.9: Exclusive vs PYTHIA (DONE, 2026-11-12; source check 2026-11-18)
- **Context.** For each stored B decay the model must know whether a decay-file line or PYTHIA generated it.
- **Facts.** After trailing photons are removed, a decay matches an exclusive line in that line's daughter order, or no line; exceptions 8 of about 390,000 candidates; none on a zero-BF line. Cause: Belle II patch `evtgen-02-00-01-avoid-double-counting.patch`; PYTHIA redecays when its final state equals a listed channel of the same B, zero-BF lines included. 2026-11-18, checked in belle2/externals (EvtGen R02-00-01): applied in `Makefile.targets` since 2021-03-17, `EvtDecayTable::inChannelList` compares first-generation daughters as a set with every non-PYTHIA/JETSET line, at most 1000 trials; a listed final state can still come from PYTHIA through a resonance among its daughters. Release 08 postdates the patch; MC16rd externals not traced. Generator share then (run1 e CC-comb, %, exclusive/PYTHIA): comb charged D 54.5/45.5, ℓ 73.8/26.2; comb neutral D 40.9/59.1, ℓ 58.5/41.5; hadB charged 62.3/37.7, neutral 71.6/28.5. All semileptonic decays exclusive; PYTHIA modes never contain a lepton; PYTHIA a long tail (top 40 modes cover 10-40 %).
- **Options.** (a) daughter order as tag (1.4): only a lower bound; (b) lookup of (B charge, daughter set).
- **Decision.** (b); order is a cross-check; PYTHIA treated by class (charm count, multiplicity), not per mode. **Reason.** disjointness above.
- **Later.** generator shares superseded by the model-class share tables (BBBAR_MODEL.md, section 3).
- **Now in:** DECAY_TABLE_AND_PDG.md, section 3.1

### 1.10: Photons among the daughters (DONE, 2026-11-12)
- **Context.** PHOTOS adds FSR photons after the listed daughters; some lines have a genuine photon.
- **Facts.** Photons are always last in the stored order. Genuine photon lines: K*γ, Xsdγ. FSR photons on 16-21 % of ℓ-side candidates.
- **Options.** (a) strip all photons first: reads ηK⁰γ as ηK⁰, wrong; (b) match full list first, then strip trailing photons one at a time.
- **Decision.** (b); genuine photons kept (K*γ + FSR stays K*γ). **Reason.** as in Options.
- **Now in:** DECAY_TABLE_AND_PDG.md, section 3.2

### 1.11: 7 daughter slots: truncation (DONE, 2026-11-12)
- **Context.** The ntuples store 7 daughter slots; some B decays have more daughters.
- **Facts.** 7 filled slots does not mean truncated: 484 candidates are an exclusive decay plus photons. Lists with 7 non-photon daughters (3.5-6.5 % of comb) are certainly PYTHIA with unknown true multiplicity and charm count.
- **Options.** none, design choice.
- **Decision.** Three list states: complete; full (7 slots, charge consistent, more daughters possible); truncated (charge inconsistent). Charm counts and multiplicity are lower bounds in the last two; 10 slots requested at the next reprocessing. **Reason.** a hidden 8th daughter could be a second charm hadron; harmless for n-body classes 5+.
- **Now in:** DECAY_TABLE_AND_PDG.md, section 3.2; request in NEXT_REPROCESSING.md

### 1.12: B flavor of a neutral B (DONE, 2026-11-12)
- **Context.** The ancestor-B flavor is not stored; BF_MC differs between the B0 and anti-B0 blocks for 34 asymmetric final states.
- **Facts.** For a neutral B the flavor cannot be recovered for 0.3-1.9 % of candidates; the class does not depend on it, BF_MC does.
- **Options.** none, design choice.
- **Decision.** Flavor from the charge (charged B) or from the block/order that matches when only one does; otherwise unknown and BF_MC = mean of the two blocks; signed ancestor-B PDG code requested. **Reason.** small fraction, class unaffected.
- **Now in:** DECAY_TABLE_AND_PDG.md, section 3.2; request in NEXT_REPROCESSING.md

### 1.13: Can decay-file comments define "measured"? (DONE, 2026-11-12)
- **Context.** A cheap way to know which lines are measured would be the comments of the decay file.
- **Facts.** About 85 % of the exclusive lines carry no marker; inline `Gamma_N` numbers are stale (0 of 42 correct in PDG 2026); some `#$ BF(...)` directives point to the wrong particle.
- **Options.** (a) comments: unreliable as above; (b) PDG match.
- **Decision.** (b): "measured" comes from the PDG match (piece 2). **Reason.** Facts.
- **Now in:** DECAY_TABLE_AND_PDG.md, section 2.2

### 1.14: Scouting of the PDG match (DONE, input to piece 2, 2026-11-12)
- **Context.** First look with the `pdg` package (2026 edition, offline) at how decay-file lines compare with PDG; set up piece 2, which replaced it.
- **Facts.** Exclusive lines, share of all B decays (B0 / B+): PDG measurement of the same final state 34.1 / 38.5 %; only a product of BFs (D**, D_s0*, D_s1) 5.8 / 7.0 %; only an upper limit 1.0 / 0.3 %; no PDG entry 10.4 / 10.6 %. "No PDG entry" is mostly double-charm placeholders (D(*)D(*)K*, D_s(*)D nπ: 6.7 % of B decays) and the SL gap and D**τν modes (about 2 %); 10-44 % of D-side candidates. Where PDG and the file agree on the meaning, c is 1 within 1σ for most modes; about half of the nodes have c = 1 exactly. Line-by-line fails for multi-body: J/ψK⁺π⁻ naive c = 3.8, 0.87 after adding the K* lines. The same summing shows real double counting (D̄⁰π⁺π⁻: c = 0.53).
- **Options.** (a) line by line: ruled out by J/ψK⁺π⁻; (b) per PDG final state, summing the lines that feed it.
- **Decision.** (b). **Reason.** PDG values include resonances that the file lists separately.
- **Later.** piece 2 (2026-11-13 design, DONE 2026-11-17) replaced the prototype classes; see piece-2 points M1, G1-G7.
- **Now in:** DECAY_TABLE_AND_PDG.md, section 4 (context) and 4.1

### 1.F1: Scouting finding: D_s0*(2317) lines carry the D_s* BFs (finding, 2026-11-12)
- **Context.** Found in the PDG scouting (1.14).
- **Facts.** The lines B → D(*) D_s0*(2317) carry the BFs of the D_s* modes. The review wrote "7-12 times the PDG product"; the correct range is 7-19 times (0.738/0.105, 1.769/0.150, 0.762/0.079, 1.706/0.090 %; DECAY_FILE_ISSUES 2.1). These decays are 2-8 % of the candidates. The old reweighting's `utilities.PDG_CORRECTIONS` already corrected exactly these four modes, without uncertainty.
- **Options.** none at this stage.
- **Decision.** Taken up in piece 2 (point D2: product c with 20 % extra). **Reason.** -
- **Now in:** DECAY_TABLE_AND_PDG.md, section 5.2; DECAY_FILE_ISSUES_FOR_BELLE2.md, 2.1

### 1.F2: Scouting finding: broad D** ℓν above PDG (finding, 2026-11-12)
- **Context.** PDG scouting (1.14), semileptonic lines.
- **Facts.** Broad D** ℓν (D_0*, D'_1) are 40-65 % above the PDG products; narrow states (D₁, D₂*) agree.
- **Options.** none at this stage.
- **Decision.** Taken up in points 4.6 / 4.7 (override to HFLAV 2023). **Reason.** -
- **Now in:** current rates BBBAR_MODEL.md, section 5.3; DECAY_TABLE_AND_PDG.md, section 7.1

### 1.F3: Scouting finding: width of the old r_meas prior (finding, 2026-11-12)
- **Context.** The first-model proposal (`B_DESIGN_REVIEW.md`, section 6, "The reweighting model") had one factor r_meas on all measured modes with a "~15 %" prior.
- **Facts.** Yield-weighted r_meas width 3-4 % if modes are uncorrelated, 14-19 % if fully correlated; the "~15 %" is the fully correlated case.
- **Options.** none at this stage.
- **Decision.** No decision here. **Reason.** -
- **Later.** r_meas replaced by per-line weights c (piece 4, points 4.1 and 4.2, 2026-11-24/25).
- **Now in:** BBBAR_MODEL.md, section 5.2; BBBAR_FIT.md, section 8

### 1.15: Parser and classifier code (DONE, 2026-11-12)
- **Context.** Repository code for piece 1 (scouting used throwaway prototypes, every number reproduced by a second independent script).
- **Facts.** `scripts/tools/decay_table.py`, numpy and pandas only: `load_pdl`, `parse_dec` (Alias, ChargeConj, CDecay, ModelAlias, PHOTOS; stops on unknown particle or model), `build_mode_table`, `classify_decays`, `classify_b_decays`, `validation_report`, `load_mode_tables`, `classify_mode_tables`.
- **Options.** none.
- **Decision.** Separate module, merged into `utilities.py` once B1 is complete (piece 5). **Reason.** develop and test apart.
- **Now in:** DECAY_TABLE_AND_PDG.md, section 11

### 1.16: Classification rules (DONE, 2026-11-12)
- **Context.** Exact rule for exclusive vs PYTHIA.
- **Facts.** Set listed but order not: 8 candidates in the six tables, PYTHIA decays of the flavor whose block lacks the line. Inclusive pseudo-particles (Xu, Xsd, Xsu) are exclusive lines.
- **Options.** none beyond 1.9.
- **Decision.** Exclusive = daughter set listed for an allowed flavor and stored in a line's order; otherwise PYTHIA. Xu/Xsd/Xsu flagged, not counted as charm. **Reason.** 1.9.
- **Later.** current wording (DECAY_TABLE_AND_PDG 3.2): exclusive if the set is listed in the block of the B flavor; order only confirms.
- **Now in:** DECAY_TABLE_AND_PDG.md, section 3.2

### 1.17: Self-check on every sample (DONE, 2026-11-12)
- **Context.** The mechanism (veto, order convention) must be tested on every sample, not assumed.
- **Facts.** `validation_report` expects: no decay on a zero-BF mode; set-not-order only for sets listed for the other flavor, at the 10⁻⁵ level; no PYTHIA decay that is semileptonic or has < 3 daughters. Blind to missing/extra hadronic lines with ≥ 3 daughters and to different BFs (a decay missing from the file is called PYTHIA).
- **Options.** none.
- **Decision.** Run it on every classified sample; warn on failure. **Reason.** decay-file identity cannot be fully checked (1.6).
- **Now in:** DECAY_TABLE_AND_PDG.md, section 3.2

### 1.18: Flavor-ambiguous modes with different BFs in the two blocks (DONE (flagged), 2026-11-12)
- **Context.** Some neutral final states are reachable from B0 and anti-B0 with different BF_MC.
- **Facts.** J/ψK*⁰ and 12 others. Where the file lists both XY and XYγ (ηK⁺, η′K⁺, φK⁺, Λ̄p), a decay XY with one PHOTOS photon is assigned to the radiative line: about 10⁻⁶ of B⁺ decays, class unaffected.
- **Options.** none at this stage.
- **Decision.** Flag `bf_blocks_differ`; piece 2 combines them per physical mode before forming a c. **Reason.** a c needs one physical BF.
- **Later.** in c only 6 neutral final states differ (DECAY_TABLE 3.2); model combination BBBAR_MODEL 4.2.
- **Now in:** DECAY_TABLE_AND_PDG.md, section 3.2

### 1.19: Tests and independent review (DONE, 2026-11-12)
- **Context.** Verification of the parser.
- **Facts.** `scripts/tests/test_decay_table.py` (15 tests on 2026-12-01): block sizes and sums, single lines, alias groups and B⁰/B̄⁰ asymmetry, CDecay, quark-content rules against every particle, photon rules, the six CSVs to the candidate, `validation_report` warnings on doctored samples, EvtGen rules for repeated blocks, the export. Independent review 2026-11-12: a second implementation written from the decay-file text agreed on every row of the six tables (88,605 rows) and on all 363 blocks; no wrong result; its robustness points implemented.
- **Options.** none.
- **Decision.** Accepted. **Reason.** full agreement.
- **Later.** tests read `bbbar_modes_run1_e_CC-comb.csv` instead of the six old files (2026-12-01).
- **Now in:** DECAY_TABLE_AND_PDG.md, section 11

### 1.20: One tagged table per sample; the twelve tables (DONE, 2026-11-12 / 2026-11-13)
- **Context.** Tables for all samples, not only run1 e CC-comb.
- **Facts.** `export_bbbar_decay_mode_tables(samples, tag, ...)` writes `bbbar_modes_<tag>.csv` with `tag`, `selection`, `component`, `side`, `b_abs`, mode columns, `n_candidates`, `sum_w` (PID weight); refuses to overwrite; accepts samples without hadB (wrong charge). Twelve files {run1, run2} × {e, μ} × {CC-comb, WC-comb, SR (`lgb_tight`)}; all 72 tables pass `validation_report`; `bbbar_modes_run1_e_CC-comb.csv` reproduces the six old files exactly and is the test reference.
- **Options.** none.
- **Decision.** As in Facts. **Reason.** input of the composition, the piece-2 yield tables and the model code.
- **Later.** 2026-12-01: tables carry `dm_region` and `sig_bin` columns instead of cutting on them (the twelve files read 'all' until re-export). 2026-12-02: re-export to 16 files (with WC-tight) = 96 tables; first export replaced; only run1_e_CC-comb changed (comb −1.25 %, hadB −1.10 %). The re-export was decided 2026-12-01 (WC-tight MC only, data blind); old and new tables exported with cut → BCS; all 72 first tables passed `validation_report`.
- **Now in:** DECAY_TABLE_AND_PDG.md, section 3.3; BBBAR_MODEL.md, section 2.4

### 1.21: Composition by generator and PDG class, first look (DONE (first look), superseded, 2026-11-13)
- **Context.** Which groups of B decays the later pieces must model. Percent of PID-weighted comb + hadB yield, e and μ, run1 + run2; prototype PDG classes, indicative only (known false negatives, e.g. J/ψK₁).
- **Facts.** Columns: excl. SL / excl. had. measured 2-body / measured ≥ 3-body / product only / no PDG entry / PYTHIA 1 charm / PYTHIA ≥ 2 charm. SR comb D 13.4/3.9/10.7/1.7/14.4/38.6/17.1; SR comb ℓ 51.0/5.2/3.9/1.9/5.9/26.8/5.0; SR hadB 0.8/25.4/16.4/9.1/25.9/2.2/19.8; CC-comb comb D 7.6/8.1/9.9/2.9/14.5/42.8/13.8; CC-comb comb ℓ 45.9/7.5/4.3/2.5/6.5/28.2/4.8; CC-comb hadB 0.6/14.4/16.2/6.7/31.8/5.1/24.8; WC-comb comb D 7.0/7.3/7.2/3.0/14.6/50.5/10.1; WC-comb comb ℓ 77.4/3.6/2.3/1.5/3.9/7.8/3.2; WC-comb hadB (from the piece-2 "yield by class" table, added later) 6.0/16.4 (2- and ≥ 3-body)/3.3/14.3/51.8/7.8, had. limit 0.3. In the SR PYTHIA is 56 % of the comb D side and 22 % of hadB; "no PDG entry" 14-32 % of comb D side and hadB. PYTHIA without charm and upper-limit modes < 0.5 % everywhere. Measured ≥ 3-body: 4-16 % of the yield. Modes needed to cover 95 % of the measured hadronic yield: 59-124 per table, 147 distinct over all regions/tables. Piece-2 classes differ slightly (SR comb ℓ excl. SL 50.5 vs 51.0).
- **Options.** none.
- **Decision.** PYTHIA and "no PDG entry" are what pieces 3-4 must model; measured ≥ 3-body must be matched per PDG final state; 147 modes is the scale of a hand-checked list. **Reason.** Facts.
- **Later.** superseded 2026-12-01 by the model-class share tables (N₁, N₂, r_SL, ...; point B2.4).
- **Now in:** BBBAR_MODEL.md, section 3 (current shares); motivation sentence in DECAY_TABLE_AND_PDG.md, section 4 context

### 1.23: Still missing sample tables (OPEN at piece 1, 2026-11-13; updated 2026-12-01/02)
- **Context.** Step B2 (composition study) needs more tables.
- **Facts.** Missing: the CC-comb band next to the SR (one `sig_prob` band, few slices for statistics, chosen later from the coarse `sig_bin` column); WC-tight (data blind until step B9).
- **Options.** none.
- **Decision.** Export WC-tight MC composition like the others from now on (2026-12-01); band chosen later. **Reason.** B2 cross-prediction; WC-tight blind check.
- **Later.** 2026-12-02: re-export with WC-tight, 16 files. Band: point B2.7 AGREED (a part of CC-comb, not a fifth region).
- **Now in:** BBBAR_MODEL.md, sections 2.2 and 2.4; DECAY_TABLE_AND_PDG.md, section 3.3

## 3. PDG comparison and per-line c (piece 2)

Step B1, piece 2: c = BF_PDG/BF_MC per decay-file line. Ids M1-M4, D1, I1, P1 of piece 2 clash with other ids (model-code M1-M6, design item I1, the M4.3 draw options) and carry "piece 2" in the title. E-numbers are entries of `Samples/dec/pdg_exceptions.json`; G1-G7 are the case groups of the case file; R1-R4 the reviews. Line numbers refer to `Samples/dec/DECAY_BELLE2_rel08.DEC`.

### B1-P2-plan: design of piece 2, PDG comparison (PROPOSED 2026-11-13, implemented 2026-11-16/17)
- **Context.** Piece 1 classified B decays as exclusive/PYTHIA; piece 2 must give every exclusive line a c =
  BF_PDG/BF_MC with σ_c and say whether it is "measured".
- **Facts.** Scouting of piece 1: the "measured, ≥ 3 bodies" class (where line-by-line matching fails) is 4-16 % of
  the yield; 147 distinct exclusive hadronic modes carry 95 % of that yield (B1_PIECE1_REVIEW).
- **Options.** none, plan proposed by Claude, to discuss before coding.
- **Decision.** Six items: (1) cache all B⁰/B⁺ PDG BFs (all levels) from the `pdg` package into one JSON, analysis
  code reads only that; parse each text into a daughter set or product chain; (2) unit of comparison = PDG node:
  BF_MC(node) = Σ lines reaching its final state through the file's own sub-decays, nested nodes from the most
  exclusive down, non-resonant line gets the remainder; product nodes vs BF(line) × BF(sub-decay); (3) classes
  measured / estimated (no node or only a limit, flagged); (4) automatic matching plus a hand-checked override
  file (one line of justification each) for the ~150 modes carrying 95 % of the yield in some region and every
  node with c > 3σ from 1; (5) conventions: factor 2 per K_S, multi-K_S flagged, PDG "ℓ" for e and μ fully
  correlated, asymmetric errors → mean, differing flavor blocks combined per physical mode first; (6) output: mode
  table per (B flavor, final state), tests on node sums, products and known cases (J/ψK⁺π⁻, D̄⁰π⁺π⁻, D_s0\*,
  D\*\*ℓν, J/ψK₁). Not in piece 2: weight vs prior, correlations, semileptonic BF source (→ piece 4).
  **Reason.** Line-by-line matching fails for multi-body states (scouting: J/ψK⁺π⁻ naive c = 3.8, 0.87 with the K\*
  lines).
- **Later.** Item 2 "non-resonant line gets the remainder" became G3/G4 (2026-11-17); "nodes first" reversed by M1
  (product first, resonance lines never from a total); item 5 "combine differing blocks first" replaced by the
  `cp_transfer` rule (G6); item 3 classes became exact/product/node/limit/none/inclusive.
- **Now in:** DECAY_TABLE_AND_PDG.md, section 4 (context) and 4.1-4.5.

### E1-E23: the exceptions register of piece 2 (DONE, 2026-11-16 to 2026-11-19)
- **Context.** Every hand decision of piece 2 is an entry of `Samples/dec/pdg_exceptions.json` with a one-line
  reason; the piece-2 record numbered them E1-E23. File size: 28 entries (2026-11-17) → 57 (P2-P5) → 75 (P6,
  2026-11-18) → 79 (P7, 2026-11-19) → 99 (3.4) → 100 (4.5) → 134 (4.6) → 166 (4.7, 2026-11-26).
- **Facts.** E1 S042.124 misprint D₂\*⁻ → "D⁰π⁻" (line 739, charm changed by two units; neighbors write D̄⁰π⁻):
  `rewrite` to D̄⁰π⁻, D₂\*⁻π⁺ c = 1.39 ± 0.09 (product). E2 S042.385 same misprint for D₀\*⁻π⁺ (738): rewrite, c =
  0.27 ± 0.03. E3 S042.100 D_sJ(2457)⁺D\*(2010) without charge (793): rewrite to D\*(2010)⁻ (charge conservation);
  only a `c_prod` cross-check for D\*⁻D_s1⁺, c stays exact 1.00 ± 0.24. E4, E5: point D3 (S042.511 as charge sum;
  S042.155 excluded, "its own sources not checked"). E6: own entry. E7: 8 `force_class` none for the non-resonant
  D(\*)πℓν lines (374, 376, 398, 400; 4006, 4008, 4033, 4035), point M2 (piece 2); after R1.1 / R2 applied before
  totals are split, entering remainders as 1 ± 1 even with an own limit. E8: 2 `isospin` for B⁰ → D₀\*⁻ℓν (369, 393)
  from B⁺ 4001/4028 (S041.503), c = 0.35 ± 0.21 (0.346 once the action transferred BF × 1.076), stays above the limit
  S042.418 (accepted). E9: point D1 (`direct_line` for S042.88, S042.93 excluded; c 1.06 ± 0.11, was 0.56 ± 0.30).
  E10: point D2 (`extra_uncertainty` 20 %). E11: point I1 (piece 2) (`isospin`; 0.84 ± 0.21, then 0.50 ± 0.35 after
  P1). E12: G3 choice 4 (`half_limit` for B⁺ → D̄₁⁰ρ⁺, file 2.7 × above S041.215; c 0.19 ± 0.19, was 1). E13, E14:
  point P1 (ψ(3770)K⁺ σ_c widened 65 %, 0.13 → 0.37, flag `measurement_conflict`; total S041.360 excluded; c 0.89 →
  0.53 from S041.361/362). E15: G6 (S042.314 as charge sum; 797, 798 0.13 ± 0.16, were 0.27 ± 0.32 / no c). E16: G6
  (`veto` of 4349, conjugate 5888 inherits; c 0, was 1). E17: P2 (11 `nonres_direct`: 816 0.530 ± 0.096, was 0.886
  ± 0.135; charmless 1068, 1070, 1078, 1159, 4517-4520 ≈ 1.0; 5022 0.525 ± 0.098; 4437 0.728 ± 0.046). E18: P2
  (S041.579 rewritten to plain product text, cross-check of 4318 only: c_prod 0.985 → 0.946; S041.443, whose LHCb
  input includes D₁ → D\*⁻π⁺, marked duplicate, not averaged; 4318 c stays 0.783 ± 0.328; after 4.5 c_prod 0.912 ±
  0.117, the hand value 0.69 of the record superseded). E19: P3 (12 `exclude_node` for window entries; 1140 none c
  = 1, was 0; 5026 none, was exact 1 ± 0.48 from S041.539). E20: P4 (S041.797-799 excluded; 4676 c = 1, was 29.5;
  4130 c = 1, was 6.8). E21: P5 (two `external`: 733 1.086 ± 0.131, 4269 1.425 ± 0.146, were 1). E22: P6 (18
  `fold`). E23: P7 (806, 1002: 2 rewrite of the PDG texts + 2 veto; were exact 1.00 ± 0.18 and 1.00 ± 0.28).
- **Options.** per entry, see the point named.
- **Decision.** Each entry as decided in its point. New actions introduced on the way: `direct_line`,
  `extra_uncertainty`, `isospin` with lifetime ratio (2c), `half_limit` (G3), `veto` and the `cp_transfer` anti-B
  rule (G6), `nonres_direct` (P2), `external` (P5), `fold` (P6); later `sub_decay` (4.5), `override`, `tau_ratio`
  (4.6). The loader refuses entries naming anti-B lines (G6). **Reason.** One reason per entry keeps every hand
  decision traceable and rerunnable.
- **Later.** E7 and E8 removed on 2026-11-26 (4.6/4.7: non-resonant lines masked by `override`, D₀\*ℓν by HFLAV
  override); only E11 remains of the `isospin` entries.
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 6.1 (actions, growth) and 6.2 (register).

### piece-2 M3: which c may become weights (superseded, 2026-11-16)
- **Context.** Not every c is trustworthy enough to be applied as an event weight.
- **Facts.** Flagged cases (case file) not yet discussed one by one.
- **Options.** none recorded.
- **Decision.** AGREED in principle (2026-11-16): c from exact and product matches, and from node matches without a
  warning flag, are weight candidates; flagged modes keep c = 1 with a wider prior; final rule in piece 4.
  **Reason.** Do not weight with numbers that rest on PDG inconsistencies until each flagged case is discussed.
- **Later.** Flagged cases resolved one by one in piece 2 (G1-G7, P1-P7). Point 4.1 (2026-11-24): every c is a
  nominal weight in every sample, unmeasured lines c = 1 ± 1, uncertainties through toys (`m_draw`).
- **Now in:** BBBAR_MODEL.md, sections 5.2, 4.3 (`m_draw`); BBBAR_FIT.md, section 8.

### D3 (E4, E5): B⁰ → D\*⁺D⁻ and D\*⁻D⁺ (DONE, 2026-11-16)
- **Context.** Two PDG entries for the two charge states; read literally one line would get c = 2.0 and the other
  none.
- **Facts.** Lines 613, 614: 0.0305 % each, 0.061 % together. S042.155 "D\*(2010)⁺D⁻" (6.12 ± 1.53)·10⁻⁴; S042.511
  "D±D\*∓ (CP-averaged)" (6.14 ± 0.58)·10⁻⁴. Both equal the sum of the two lines. Source of S042.511 checked
  (2026-11-16): Belle, Röhrken et al., arXiv:1203.6647, (6.14 ± 0.29 ± 0.50)·10⁻⁴; one yield 886.8 ± 39.3 events
  "in all reconstructed modes combined", D\*⁺D⁻ with charge conjugates, four flavor-charge configurations (its
  Eq. 2): the sum of both charge states, averaged over B⁰/B̄⁰; no explicit "sum" sentence, follows from the yield
  definition. S042.155 from older, unchecked measurements, 2.6 × less precise.
- **Options.** (a) literal reading (c = 2.0 for one line); (b) both entries as the sum.
- **Decision.** (b): both lines c = 1.01 ± 0.10 from S042.511 as the sum (E4, `rewrite`); S042.155 excluded (E5)
  (user, 2026-11-16). **Reason.** The paper measures both charge states together; S042.511 alone fixes both
  lines; if S042.155 were a single charge state it would be superseded by the more precise sum anyway.
- **Later.** Current 1.007 ± 0.095.
- **Now in:** DECAY_TABLE_AND_PDG.md, section 6.2 (E4, E5); REFERENCES.md (ROHRKEN 2012).

### piece-2 M1: Order of the sources of c (product before total) (DONE, 2026-11-17)
- **Context.** A D\*\* ℓν line appears both in its own product entry and as one contributor of a multi-body PDG
  entry ("node", total); one of the two has to set its c. The plan as written (old plan B.13) took the total first.
- **Facts.** Product entry example: B(B⁰ → D₁⁻ℓ⁺ν) × B(D₁⁻ → D̄\*⁰π⁻) = (2.85 ± 0.25)·10⁻³. Total example:
  B(B⁰ → D̄\*⁰π⁻ℓ⁺ν) = (5.44 ± 0.28)·10⁻³, includes D₁, D′₁, D₂\* and any non-resonant part. c of the B⁰ lines
  (2026-11-17): D₁ℓν (368/392) 0.96 ± 0.07 product-first vs 0.74 ± 0.04 total-first; D′₁ℓν (370/394) 0.93 ± 0.21
  vs 0.74; D₂\*ℓν (371/395) 0.84 ± 0.09 vs 0.74.
- **Options.** (a) total first: every D\*\* state gets the same c = 0.74 (ratio of the total to everything feeding
  it); (b) product first (as then coded, switch `PRODUCT_BEFORE_NODE`): each state its own c.
- **Decision.** (b), and more: a multi-body entry is an inclusive rate (sum over intermediate states) and is never
  used for a single resonance line; it is the right comparison only for the decay-file line that is itself that
  final state (user decision, 2026-11-17; "like with like"). Confirmed the same day that the rule applies
  everywhere: a resonance line without its own exact or product entry is `unmeasured` (class none, c = 1,
  σ_c = 1). **Reason.** Product entries are the more specific measurement and give each D\*\* state its own c;
  the user's reason (inclusive rate vs single line) is stronger than "order". Expected side benefit: settles G3
  (D′₁ρ⁺ c = 17, D′₁π⁺ c = 79), the resonance lines of G7 (J/ψK₂\*, J/ψK′₁) and most of the 33 small cases.
- **Later.** Implementation and its effects: entry "piece-2 M1, implementation (record 2a)". The D\*\*ℓν product c
  0.96 / 0.93 / 0.84 were replaced by HFLAV 2023 overrides in 4.6 (2026-11-26): 368 0.832 ± 0.061, 370 0.643 ±
  0.102, 371 0.853 ± 0.063.
- **Now in:** DECAY_TABLE_AND_PDG.md, section 4.3 (rule), 7.1 (current D\*\*ℓν c).

### piece-2 M1, implementation (record 2a): the rule as coded (DONE, 2026-11-17)
- **Context.** What changed in `pdg_match.py` when M1 and M2 were coded.
- **Facts.** Rule as coded: (1) exact or product entry → c (unchanged); (2) a total gives c only to its direct
  line, total minus everything else feeding it (line with c enters c ± σ, line without c 1 ± 1, line above its own
  PDG limit limit/2 ± limit/2); (3) a line reaching a total only through a resonance, no own entry →
  `unmeasured` (none, c = 1, σ_c = 1); (4) switch `PRODUCT_BEFORE_NODE` removed. 131 final states of the B⁰/B⁺
  blocks changed c or source: total → `unmeasured` 85 (16 with yield share > 0.05 %); total → class `limit` 20;
  direct line recomputed 24; limit → isospin 2 (D₀\*⁻ e, μ). Extremes gone: D′₁ρ⁺ (4321, was c = 17), D′₁⁻π⁺
  (737, was 79). `c_extreme` (c outside [1/3, 3]) remained on the four D_s0\* lines (D2), D₀\*⁻π⁺ (E2), D̄⁰π⁺π⁻
  (C12) and lines < 0.03 %. Composition: class "c from a total" shrinks, "no c" grows; at most 0.8 % of the yield
  moves (hadB CC-comb node class 9.3 → 8.5 %, hadB SR 10.1 → 9.6 %). Tests then: test_pdg_match.py 30 pass (one
  new for isospin; old-rule tests rewritten), test_decay_table.py 15 pass.
- **Options.** none, implementation of M1.
- **Decision.** As above; two consequences beyond the request confirmed by the user the same day (next two
  entries). **Reason.** Direct consequence of M1 applied everywhere.
- **Later.** Rule (2) extended by G3/G4 (2026-11-17: clamp at 0, 20 % interference term, `limit_capped` flag).
  Tests now 38 / 15 (2026-12-05).
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 4.3, 4.4; 11 (tests).

### piece-2 M1, consequence 1: a direct line with an unusable remainder (superseded, 2026-11-17)
- **Context.** Before M1, when "total minus the rest" was negative or > 100 % uncertain, all lines of the total
  were scaled by PDG/MC with the small PDG error.
- **Facts.** Scaling resonance lines is excluded by M1; scaling the direct line alone neither closes the total nor
  has a meaningful error (the user's objection for line 4108). 20 final states affected; largest: D⁺D⁻K⁺ (4216,
  2.4 % share, was 0.50), D⁻π⁺π⁺ (4301, 0.5 %, was 0.90), D\*⁻K⁰π⁺ (797, 0.1 %, was 0.58), D̄\*⁰K⁺K̄\*⁰ (4345,
  0.1 %, was 0.83), D̄\*⁰π⁺π⁻ (693, was 0.39), J/ψK⁰π⁺ (4070, was 0.50), J/ψK⁺π⁻ (440, was 0.65), J/ψK⁰π⁺π⁻ (453,
  was 0.22).
- **Options.** (a) keep the common scaling; (b) such a direct line gets no c.
- **Decision.** (b): `unmeasured` + flag `remainder_unstable` (user confirmed, 2026-11-17). **Reason.** No
  meaningful c or error exists for it.
- **Later.** Superseded the same day by G3/G4: the remainder is kept, clamped at 0, and the line keeps its c with
  the flag (current e.g. 4216 0.427 ± 0.481, 4301 0.289 ± 0.826, 797 0.134 ± 0.162, 4345 0.494 ± 0.594, 693
  0 ± 0.743 clamped, 4070 0.054 ± 1.638, 440 0.460 ± 0.886, 453 0 ± 1.228 clamped).
- **Now in:** DECAY_TABLE_AND_PDG.md, section 4.4; 10.3 (flags).

### piece-2 M1, consequence 2: totals are not forced to close (DONE, 2026-11-17)
- **Context.** With c = 1 on unmeasured lines the decay-file sum can stay away from the PDG total.
- **Facts.** D(\*)πℓν totals after M2 (2026-11-17): S042.311 B⁰ → D̄⁰π⁻ℓν PDG 0.364 ± 0.020 %, file after c
  0.292 %, −3.5σ; S042.312 D̄\*⁰π⁻ℓν 0.544 ± 0.028 % vs 0.689 %, +5.2σ; S041.418 B⁺ → D⁻π⁺ℓν 0.382 ± 0.020 % vs
  0.349 %, −1.6σ; S041.419 D\*⁻π⁺ℓν 0.542 ± 0.028 % vs 0.652 %, +3.9σ. D\*π totals exceeded by the D\*\* products
  plus the non-resonant line, Dπ totals undershot: the PDG inconsistency of M2, now visible instead of absorbed.
- **Options.** none, user decision (confirmed 2026-11-17).
- **Decision.** No forced closure; flag `node_not_closed` (|pull| > 3, column `unclosed_nodes`). **Reason.**
  Forcing closure would hide inconsistencies between PDG entries in lines that have no measurement; input for the
  gap-mode discussion.
- **Later.** Pulls after 4.5/4.6/4.7 (DECAY_TABLE write report, pull history): S042.311 / S041.418 now −9.4σ /
  −9.9σ (non-resonant lines masked in 4.7), S042.312 −1.5σ, S041.419 −0.1σ.
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 4.6, 7.3 (current pulls); BBBAR_MODEL.md, section 9.

### piece-2 M2 (= G2): non-resonant D(\*)πℓν lines (superseded, 2026-11-17; replaced 2026-11-26)
- **Context.** The decay file has non-resonant B → D(\*)πℓν lines; PDG has no measurement of the non-resonant
  part.
- **Facts.** Goity–Roberts lines, 0.092 % each (charged-pion modes) in B⁰, 0.100 % in B⁺; B⁰ 374-377 (e),
  398-401 (μ); B⁺ 4006-4009, 4033-4036. PDG D(\*)πℓν entries are totals including D\*\*, so c only by subtraction,
  which fails: D̄\*⁰π⁻ℓν (case C2) the three D\*\* products exceed the total, the code fell back to a crude
  c = 0.74; D̄⁰π⁻ℓν (C4) D₀\*ℓν held at c = 1 (5 × above PDG limit) gave the non-resonant line c = 2.45.
- **Options.** (1) non-resonant lines not measured (class none, c = 1), with the gap modes and a wide prior
  (piece 4); D\*\* lines keep their product c; (2) keep the subtraction results.
- **Decision.** (1), "AGREED for now" (user, 2026-11-17), to be revisited with the Belle II gap-mode treatment
  after the BB̄ study. Implemented 2026-11-17 as 8 `force_class` exceptions (E7). **Reason.** D\*\* resonances
  and non-resonant D(\*)πℓν must not be mixed (user statement); subtraction numbers only reflect inconsistencies
  between PDG entries.
- **Later.** Revisited in piece 4: since 4.7 (2026-11-26) the lines are `override` c = 0 ± 0 (masked, Belle II
  xwiki recipe; E7 removed); a non-resonant component returns only through ν_nonres (half-Gaussian on [0, 1]). Literal G3/G4 remainder would have given 1.78 ± 0.75 (B⁰ D̄⁰π⁻ℓν), 1.33 ± 0.77 (B⁺ D⁻π⁺ℓν), 0 (both D\*πℓν): not used, M2 kept (record 5a).
- **Now in:** DECAY_TABLE_AND_PDG.md, section 7.3; BBBAR_MODEL.md, sections 5.3, 6.11.

### piece-2 M2b: B⁰ D₀\*⁻ℓν by isospin (superseded, 2026-11-17; replaced 2026-11-26)
- **Context.** Question raised under M2: B⁰ → D₀\*⁻ℓ⁺ν (369, 393; B⁺ 4001, 4028) is far above PDG's B⁰ limit.
- **Facts.** File 0.362 % × B(D₀\* → D̄⁰π⁻) 0.667 = 0.241 %; PDG B⁰ product limit 0.044 % (S042.418); B⁺ product
  measured (0.090 ± 0.054) %, c = 0.35 ± 0.21.
- **Options.** (a) isospin: B⁰ takes the B⁺ c, 0.35 ± 0.21; (b) c = 1 with a wide prior; (c) scale to the limit.
- **Decision.** (a) (user, 2026-11-17), accepted that the B⁰ value stays above the limit. Implemented as 2
  `isospin` exceptions (E8; new action `isospin`). **Reason.** PDG is isospin-consistent within errors (record
  2b), so the B⁺ measurement is the best estimate. Known costs: B⁰ product 0.084 ± 0.051 % still above 0.044 %
  (0.8σ of the B⁺ error, flag `above_limit` kept); the D̄⁰π⁻ℓν total then misses from below (≈ 0.29 % vs
  0.364 ± 0.020 %, −3.5σ; the missing 0.07 % is where a larger non-resonant part would go).
- **Later.** 2c: isospin transfers the corrected BF with τ ratio 1.076 → c = 0.346. Replaced in 4.6 (2026-11-26)
  by HFLAV 2023 override, E8 removed: 369 c = 0.221 ± 0.276, 4001 0.206 ± 0.257 (D₀\* 0.08 ± 0.10 % since 4.7).
- **Now in:** DECAY_TABLE_AND_PDG.md, section 7.1; BBBAR_MODEL.md, section 5.3.

### piece-2 M4: no cached D-decay PDG table (AGREED, 2026-11-17; check still to do)
- **Context.** Should D-meson BFs be cached and compared like the B BFs? (Not the M4 source model of BBBAR_FIT.md.)
- **Facts.** The stored truth is the B's direct daughters, so the B-level comparison does not need D BFs. What D
  decays affect: D⁺ → K⁻π⁺π⁺ (file 9.38 %), common to all D⁺ components incl. signal and normalization, largely
  cancels in R(D); chains ending in D⁺ (D\*⁺ → D⁺π⁰/γ 32.3 % in the file, D\*\* → D(\*)π, D_s\*\* → DK), same on
  all B modes with that parent; inclusive D → K_L X, D → ℓX matter for Part C and cascade leptons, not B1.
- **Options.** (a) cache and compare a D table now; (b) not now, a short check of the few chain BFs (an hour, a
  table); build the D table for Part C (K1 needs inclusive D → K⁰X) with the same code (`build_pdg_table` needs
  a parent argument; parents fixed in `PDG_PARENTS`).
- **Decision.** (b) (user, 2026-11-17). **Reason.** No effect on the B-level c; the D chain BFs act as common
  factors per parent.
- **Later.** The short chain-BF check is still open (2026-12-05). D₁ chain later reweighted by `sub_decay` (4.5).
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 2.4, 13 (open item); PLAN_C_KL_CHECK.md.

### 2b: isospin-pair check of the B⁰ and B⁺ lines (finding, 2026-11-17)
- **Context.** Support for using isospin (M2 D₀\*ℓν) and search for other one-sided measurements.
- **Facts.** For isospin-conserving transitions B(B⁺)/B(B⁰) = τ(B⁺)/τ(B⁰) = 1.076: b → cℓν and b → cc̄s (two charm
  hadrons, or charmonium with D_s or kaon); not b → cūd (D\*\*π, Dρ), not paired. `isospin_report`,
  `b_mode_isospin_check.csv` (`r_pdg`, `r_mc` = ratio / 1.076). 154 pairs: both own c 53 (16 semileptonic), only
  B⁺ 9 (2: D₀\*ℓν e, μ), only B⁰ 6, neither 86 (24). χ² = 62 / 53 pairs (e/μ duplicate), none beyond 2.5σ;
  largest χ_c2K⁺π⁻ / χ_c2K⁰π⁺ 2.5σ, J/ψK (2.0σ, 1.06 ± 0.03 × 1.076), D₂\*ℓν (2.0σ, B⁺ 26 ± 16 % above),
  D⁻D\*⁺K⁰ / D̄⁰D\*⁰K⁺ 1.9σ, D⁻D⁰K⁺ / D̄⁰D⁺K⁰ 1.6σ, D′₁ℓν (B⁺ 36 % below, 1.2σ). Decay file: 53 of 154 pairs > 10 %
  from 1.076 (D̄\*⁰D\*⁰K⁺ / D\*⁻D\*⁺K⁰ 1.29 ×, D̄⁰D⁰K⁺ / D⁻D⁺K⁰ 1.80 ×), mostly because each line follows its own
  PDG value.
- **Options.** none, check.
- **Decision.** PDG is consistent with isospin at its errors: using it for D₀\*ℓν is supported. **Reason.** As
  the numbers show. R1.5: the common D2 20 % term is excluded from the check σ.
- **Later.** Rerun 2026-12-05 on the current table: 45 pairs with both c, χ² 46.5 / 45, largest χ_c2Kπ 2.4σ;
  decay-file count 53 unchanged. Since 4.6 the D\*\*ℓν c follow HFLAV isospin averages (PDG per flavor breaks
  isospin there).
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 5.5, 10.2.

### 2b: candidates for an isospin transfer (finding, 2026-11-17)
- **Context.** Lines whose isospin partner is measured while they are not.
- **Facts.** B⁰ → ψ(3770)K⁰ (592-594), share 0.8 %, limit c = 1 above its limit; partner ψ(3770)K⁺ (4162) exact
  0.89 ± 0.23 → 0.84. B⁺ → D⁺D⁻K⁺ (4216), 2.4 %, unmeasured; partner D⁰D̄⁰K⁰ (658) 0.77 ± 0.47 → 1.02. B⁰ →
  ψ(2S)K⁰π⁺π⁻ (492), 0.01 %; partner 4105 0.67 ± 0.35 → 1.36. η_c(2S)K⁰, χ_c0K\*⁺ and eight more charmonium lines
  < 0.01 %.
- **Options.** apply to all candidates, or only where share and partner justify it.
- **Decision.** Only ψ(3770)K⁰ (point I1). **Reason.** The only one with a visible share and a partner with an
  exact entry.
- **Later.** 4216 and 658 later take node c from their own totals (G5/P1).
- **Now in:** DECAY_TABLE_AND_PDG.md, section 5.5.

### I1 (piece 2): B⁰ → ψ(3770)K⁰ by isospin (E11) (DONE, 2026-11-17; value superseded by G5/P1)
- **Context.** ψ(3770)K⁰ (592-594) had only the product limits S042.393 / S042.394 and the file is above them.
- **Facts.** Partner B⁺ → ψ(3770)K⁺ (4162) exact 0.89 ± 0.23. Result 2026-11-17: c = 0.84 ± 0.21. Side effects:
  D⁻D⁺K⁰ (652, 3.4 % share) 0.94 → 0.78 ± 0.23 (ψ(3770)K⁰ was counted at half its limit before); D⁰D̄⁰K⁰ (658,
  0.05 %) 0.77 → `unmeasured` (ψ(3770)K⁰ takes most of S042.267, 0.027 ± 0.011 %, rest > 100 % uncertain).
  After correction the D⁰D̄⁰ product 2.1·10⁻⁴ is still above S042.393 (1.23·10⁻⁴), the D⁺D⁻ product 1.66·10⁻⁴ is
  below S042.394 (1.88·10⁻⁴) (corrected after review R1.7); flag `above_limit` kept.
- **Options.** limit c = 1 (as before) vs isospin from 4162.
- **Decision.** Isospin, exception E11 (2026-11-17). **Reason.** Visible share and a partner with an exact entry;
  PDG isospin-consistent (2b).
- **Later.** G5/P1 (2026-11-17) changed the partner to per-channel products with σ widened 65 %: 4162 c = 0.532 ±
  0.369, so 592 c = 0.503 ± 0.349 (flags above_limit, isospin, measurement_conflict); 652 now 0.868 ± 0.246, 658
  node 0.535 ± 0.533.
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 5.5, 6.2 (E11), 6.4.

### 2c: new exception actions `direct_line`, `extra_uncertainty`, `isospin` with lifetime ratio (DONE, 2026-11-17)
- **Context.** D1, D2 and I1 could not be expressed with the existing actions.
- **Facts.** `direct_line`: a resonance line that stands for the final state of a PDG total (needed for D1, since
  under M1 a resonance line takes nothing from a total). `extra_uncertainty`: relative σ added in quadrature to
  σ_c (D2). `isospin`: changed from copying c to transferring the corrected BF, BF(B⁺) = 1.076 × BF(B⁰); for
  D₀\*ℓν 0.35 → 0.346 (no visible change).
- **Options.** none, implementation.
- **Decision.** Add the three actions. **Reason.** Isospin relates BFs, not c, when the two files' BFs differ.
- **Later.** Exceptions file grew 28 → 75 (2026-11-18) → 166 (2026-11-26); the `isospin` entries of D₀\*ℓν (E8)
  removed in 4.6, only E11 left.
- **Now in:** DECAY_TABLE_AND_PDG.md, section 6.1.

### D1 (piece 2) (= G1, E9): B⁰ → D⁻a₁⁺ (DONE, 2026-11-17)
- **Context.** Case C1 (2026-11-16): the automatic rule took the old direct entry and left D⁻3π far below PDG.
- **Facts.** Line 697: 1.071 %, comment "Interpreting D3pi BF as fully (D- a1(->3pi)) decay" (LMH 06/2023); with
  B(a₁⁺ → π⁺π⁺π⁻) = 0.5175 → 0.554 % of D⁻π⁺π⁺π⁻; direct line 699 (and 698 D⁻ρ⁰π⁺) at BF 0. PDG: S042.88 total
  (0.598 ± 0.061) % (PDG fit); S042.89 non-resonant (0.39 ± 0.19) % old; S042.91 D⁻π⁺ρ⁰ (0.11 ± 0.10) % old;
  S042.93 D⁻a₁⁺ (0.60 ± 0.33) % old, 54 % error. Share up to 15 % of the exclusive yield in one table (now up to
  36 %).
- **Options.** (1) total S042.88, c = 1.06 ± 0.11; (2) direct entry S042.93, c = 0.56 ± 0.30 (file then 0.32 %
  of D⁻3π, 4.5σ below the total); (3) c = 1 with a wide prior.
- **Decision.** (1) (user, 2026-11-17); implemented as `direct_line` 697 for S042.88 and S042.93 excluded (E9).
  **Reason.** The measurement the decay-file authors used, and by far the most precise (5 ×).
- **Later.** The recommendation proposed excluding S042.91 and S042.93; only S042.93 was excluded. Side effect:
  D⁻K⁺K̄\*⁰ (795, share 0.43 %; file sends 5 % of a₁⁺ to K̄\*⁰K⁺, so D⁻a₁⁺ gives 0.053 % of it vs S042.218 total
  0.077 ± 0.006 %; direct line 0.058 %) c 0.81 → 0.35 ± 0.14 (estimate 0.40); now 0.345 ± 0.241. 697 now
  1.061 ± 0.111. Shape remark (file makes all D⁻3π via a₁, old PDG sub-entries suggest a sizeable non-resonant
  part): a `resonance_mismatch`-type shape question, not rate. Review R1.8: D⁻a₁⁺ at c = 1.06 alone gives 3.5·10⁻³ of D⁻π⁺ρ⁰ vs PDG (1.1 ± 1.0)·10⁻³ (S042.91), +2.4σ, unflagged; noted.
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 6.2 (E9), 5.3.

### D2 (E10): B → D(\*)D_s0\*(2317) (DONE, 2026-11-17)
- **Context.** Four D_s0\* lines with c ≈ 0.05-0.14 (`c_extreme`).
- **Facts.** File / PDG product with D_s0\* → D_sπ⁰ / c: 790 D⁻D_s0\*⁺ 0.738 % / (0.105 ± 0.016) % / 0.143 ± 0.022;
  791 D\*⁻D_s0\*⁺ 1.769 % / (0.150 ± 0.060) % / 0.085 ± 0.034; 4339 D̄⁰D_s0\*⁺ 0.762 % / (0.079 ± 0.014) % / 0.104 ±
  0.019; 4340 D̄\*⁰D_s0\*⁺ 1.706 % / (0.090 ± 0.070) % / 0.053 ± 0.041. The file values equal the PDG D_s\*⁺ modes to
  all digits (copied onto the wrong lines). File D_s0\* → D_sπ⁰ 100 % (DK commented out); PDG 100 +0/−20 %, so c
  could be up to 25 % larger (one-sided). Shares 0.8-10 % of the exclusive yield (B⁰ 7-10 %, B⁺ 0.8-1.8 %). The
  old `PDG_CORRECTIONS` already applied the same four ratios.
- **Options.** none beyond keeping the product c; how to treat the −20 %.
- **Decision.** Keep the four product c as weights with their errors, plus 20 % added in quadrature
  (`extra_uncertainty`, E10) (user, 2026-11-17). **Reason.** Clean measurements; the D⁺ in these events is the
  other D, so the correction is a pure rate change.
- **Later.** Values with 20 %: 790 0.143 ± 0.036, 791 0.085 ± 0.038, 4339 0.104 ± 0.028, 4340 0.053 ± 0.042
  (unchanged now). Reported to Belle II (copied BFs; fixed in light-2609-luna).
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 5.2, 6.2 (E10); DECAY_FILE_ISSUES_FOR_BELLE2.md, item 2.1.

### E6: B⁺ → ψ(2S)K₁(1270)⁺ against the ψ(2S)K⁺π⁺π⁻ total (DONE, 2026-11-17)
- **Context.** The user found double counting: line 4108 adds ψ(2S)K⁺π⁺π⁻ on top of a direct line that already
  equals the PDG total; exception E6 had excluded the K₁ entry.
- **Facts.** 4105 ψ(2S)K⁺π⁺π⁻ PHSP 4.341·10⁻⁴ = S041.144 (4.34 ± 0.54)·10⁻⁴ to all digits. 4108 ψ(2S)K₁⁺ PHSP
  4.0·10⁻⁴ (round, no comment); file K₁⁺ → K⁺π⁺π⁻ 35.7 % (ρ⁰K⁺ 14 %, K\*⁰π⁺ 10.67 % × 2/3, K⁺π⁺π⁻ 14.44 %, ωK⁺
  11 % × 1.5 %) → +1.43·10⁻⁴, sum 5.77·10⁻⁴ = 1.33 × PDG. The other 64.3 % (2.57·10⁻⁴) goes to ψ(2S)K⁰π⁺π⁰,
  K⁺π⁰π⁰, K⁺π⁺π⁻π⁰ (no PDG entry; direct lines 4107, 4106 at 1.0·10⁻⁴ each). PDG S041.858 ψ(2S)K₁(1270)⁺ ×
  B(K₁ → K⁺π⁺π⁻) = (3.30 ± 0.80)·10⁻⁵, next to P-wave 3.26·10⁻⁵, D-wave 2.96·10⁻⁵ and 17 more components
  (S041.852-857, .861-871). Paper checked (LHCb, JHEP 01 (2025) 054, arXiv:2407.12475, PDF from the user): table 1
  fit fractions 7.60 ± 0.85 ± 1.35 % (S), 7.52 ± 0.60 ± 1.08 % (P), 6.81 ± 0.45 ± 1.18 % (D) × 4.34·10⁻⁴ = the
  three PDG values; S041.858 is S-wave only. Whole K₁(1270)⁺ = 21.9 % + S-D interference 2.0 % (table 15) =
  22-24 %, (9.5-10.4)·10⁻⁵, ≈ 15 % uncertainty; no P-S, P-D term above 0.3 %. B⁰ analog: 492 (2.0·10⁻⁴) + 495
  ψ(2S)K₁⁰ (4.0·10⁻⁴) = 3.43·10⁻⁴ vs S042.615 2.8·10⁻⁴ (direct line not a copy). Max share 0.02 %.
- **Options.** (1) user proposal: 4108 c = 0, 4105 1.00 ± 0.12; removes also the 64 % not double counted and the
  K₁ the paper finds largest; (2) M1 on both lines with the three waves summed by hand: 4108 0.67-0.73, 4105
  0.76-0.78 (≈ 0.70 ± 0.15 / 0.77 ± 0.14), needs an exception carrying a non-PDG value; (3) as then coded: one
  common factor 0.75 ± 0.09 for both; S041.858 alone (4108 c = 0.23) ruled out by the paper.
- **Decision.** After the user's reply (c = 0 withdrawn; 0.75 ± 0.09 on 4108 not supported, its error being that
  of the total), the M1 rule result with E6 unchanged: 4108 `unmeasured` 1 ± 1; 4105 c = 0.67 ± 0.35 (total minus
  K₁ part (1.43 ± 1.43)·10⁻⁴); total closes exactly (user confirmed, 2026-11-17). **Reason.** 4108 has no own
  entry in use; the paper's ≈ 0.7 lies inside 1 ± 1; 4105 lies between the user's acceptable values 1 and 0.75; a
  hand-made value is not worth it for a 0.02 % mode. Assessment: both user findings hold (PHSP shape of 4105
  cannot describe the resonances; 4108 double counts); the file's K₁ share of K⁺π⁺π⁻ (25 %) agrees with the
  measured 22-24 %, only the sum is 33 % high.
- **Later.** Current 4105 0.673 ± 0.356 (with the 20 % interference term of G3/G4), 4108 unmeasured.
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 5.3, 6.2 (E6); REFERENCES.md (LHCb 2407.12475).

### E6 pattern search: direct line equal to the total with resonance lines on top (finding, 2026-11-17)
- **Context.** Where else does the E6 pattern occur?
- **Facts.** Criterion: direct line BF = PDG total within 5 %, resonance lines add ≥ 5 % on top: 24 PDG entries, 13
  with share ≥ 0.02 % (MC/PDG, share, resolution then): S041.339 D\*⁻D\*⁺K⁺ (4219; ψ(4160)K⁺ 0.12; 1.12; 24.4 %;
  direct 0.88), S042.264 D⁻D⁺K⁰ (652; ψ(3770)K⁰ 0.26; 1.26; 3.4 %; 0.94), S041.336 D⁻D⁺K⁺ (4216; ψ(3770)K⁺ 0.91 +
  ψ(4160)K⁺ 0.09; 2.00; 2.4 %; 0.50 unstable), S041.332 D̄⁰D⁰K⁺ (4210; 0.18; 1.19; 1.7 %; 0.83), S042.313 D⁻K⁰π⁺
  (799; D⁻K\*⁺ 0.61; 1.61; 0.30 %; 0.39), S042.239 D̄\*⁰π⁺π⁻ (693; four D\*\*/ρ lines 1.58; 2.58; 0.26 %; not
  resolved, 27 × after c), S042.314 D\*⁻K⁰π⁺ (797; 0.73; 1.73; 0.11 %; 0.58), S042.1 D̄⁰π⁺π⁻ (692; 0.88; 1.88;
  0.09 %; 0.28), S041.528 J/ψωK⁺ (4087; J/ψK₁⁺ 0.62; 1.67; 0.07 %; 0.36), S042.440 J/ψωK⁰ (464; 0.62; 1.69;
  0.06 %; 0.33), S042.211 J/ψK⁰π⁺π⁻ (453; 3.6; 4.63; 0.06 %; not resolved), S042.161 Λ̄_c⁻pπ⁺π⁻ (816; Σ̄_c\* 0.12;
  1.14; 0.05 %; 0.89), S041.144 (E6). Other 11 below 0.02 % (charmless, baryonic, χ_c2). In all but E6, S042.264
  and the two unresolved rows the resonance line has its own measurement and the direct line takes the remainder.
- **Options.** none, survey.
- **Decision.** No new action; handled by the remainder rule (G3/G4), P1, G6, G7. **Reason.** Same pattern as the
  Belle II tag-mode notes fixed.
- **Later.** Current direct-line c: 4219 0.882, 652 0.868, 4216 0.427, 4210 0.893, 799 0.394, 693 0 (clamped),
  797 0.134, 692 0.279.
- **Now in:** DECAY_FILE_ISSUES_FOR_BELLE2.md, section 3; DECAY_TABLE_AND_PDG.md, section 4.4.

### Case-refs: case references by PDG entry (convention, 2026-11-17)
- **Context.** The case file is regenerated after every change and its numbering follows the ranking.
- **Facts.** Case numbers C1-C18 of 2026-11-16 no longer apply after the 2026-11-17 changes.
- **Options.** none.
- **Decision.** Refer to cases by their PDG entry (S042.\* = B⁰, S041.\* = B⁺). **Reason.** Stable identifier.
- **Now in:** DECAY_TABLE_AND_PDG.md, section 6.8.

### Cases: the case file and the grouping G1-G7 (finding and decision, 2026-11-17/18)
- **Context.** After M1 and M2 the comparison left PDG entries where a line took its c with a warning
  (`c_extreme`, `remainder_unstable`, `remainder_clamped`, `node_ambiguous`) or a total did not close (> 3σ).
  These were written to `docs/B1_PIECE2_CASES.md` (generated by `scripts/tools/pdg_review_cases.py`, regenerated
  and renumbered after each change, so cases are named by PDG entry, not by the case numbers C1-C18 of 2026-11-16).
- **Facts.** State 2026-11-18 (after the case-file audit R4): 17 cases in full, 40 small ones (the table of
  section 5 also says "39 small cases"; the 40th is probably B⁰ → K⁰f₀(1500), S042.586, added by the R4
  selection fix); 5j later: 17 full, 28 small. Grouping by common cause: G1 S042.88 (697); G2 S041.419,
  S042.312, S042.311 (374, 376, 398, 400; 4006, 4008, 4033, 4035); G3 S042.239 (8), S041.215, S041.12, S042.19
  (4319, 4321, 4315; 736, 737, 739; 693, 779); G4 S041.14, S042.1 (4301, 4316, 4314; 692, 778, 738, 739); G5
  S041.336, S042.609, S042.556 (4216, 4162, 4171; 597-600, 602, 674; 379, 403, 4011, 4038); G6 S042.314,
  S041.289 (797, 798, 754; 4345, 4349, 5888, 5892); G7 S041.612, S041.19, S041.528, S042.211, S042.440, S042.4
  (4067-4087; 433-436, 440, 453, 457-459, 464, 468, 469), S042.212/.213 closed and dropped.
- **Options.** none, bookkeeping.
- **Decision.** Treat each group as one decision point (G1-G7, entries below); the small cases (each < 0.05 %
  of the yield) get no individual treatment: the M1 rule already removed every c that a resonance line had
  taken from a flagged total. **Reason.** Below 0.05 % (`MAIN_SHARE`) a case cannot move a visible share.
- **Later.** 2026-12-01: 17 full (S041.649, S042.390, S042.311, S041.418, S041.336, S042.609, S041.14,
  S042.239, S042.314, S041.289, S042.1, S041.612, S041.19, S041.528, S042.211, S042.440, S042.4), 28 small.
- **Now in:** DECAY_TABLE_AND_PDG.md, section 6.8 (case file) and big picture "Case groups and points at a glance".

### G2: non-resonant D(\*)πℓν totals (DONE as M2, 2026-11-17)
- **Context.** Cases S041.419, S042.312, S042.311 (lines 374, 376, 398, 400; 4006, 4008, 4033, 4035).
- **Facts.** Handled by M2 (lines kept as gap modes, c = 1, forced class); S042.311 then closes at −3.5σ, a
  consequence of M2 that survives the R1.1 fix.
- **Options.** see M2 and G3/G4 choice 3.
- **Decision.** The totals stay open (not closed) by decision. **Reason.** Gap modes to be set from the Belle II
  gap-mode recommendation, not from a remainder.
- **Later.** 2026-11-26 (4.7): lines masked (c = 0); closure −9.4σ (S042.311), −9.9σ (S041.418). Closure tension of the D(\*)πℓν totals still OPEN with the SL/ME group (DECAY_TABLE_AND_PDG.md, section 13).
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 7.3 and 4.4 (last bullet).

### G3/G4: the direct line of a PDG total takes the remainder (DONE, 2026-11-17)
- **Context.** G3: D\*\*ρ, D\*\*π lines had taken c = 17 (D̄′₁⁰ρ⁺, 4321) and 79 (D′₁⁻π⁺, 737) from "what was left
  of a total" (removed by M1, now 1 ± 1). G4: direct line plus resonance lines exceed the total (S041.14 D⁻π⁺π⁺,
  S042.1 D̄⁰π⁺π⁻). After M1 the open question was what c the direct (PHSP) line of a total gets.
- **Facts.** The direct line is in the decay file the "non-resonant" part; PDG measures the total inclusively; the
  non-resonant part is (in general) only a remainder (exception found 2026-11-18: P2). Correction of a number
  given the same day: B⁺ → D⁻π⁺π⁺ remainder is c = 0.29 ± 0.50, not negative (0.1073 % − 1.16 × 0.0553 % D̄₀\*⁰π⁺
  − 1.01 × 0.0340 % D̄₂\*⁰π⁺ = 0.0087 % against 0.030 % in the file). Remainders at proposal (share %, remainder,
  with 1b): 4216 D⁻D⁺K⁺ (2.4) 0.10 ± 0.38 → 0.10 ± 0.42; 4301 (0.53) 0.29 ± 0.50 → ± 0.83; 797 D\*⁻K⁰π⁺ (0.11)
  0.27 ± 0.29 → ± 0.32; 4345 D̄\*⁰K⁺K̄\*⁰ (0.10) 0.49 ± 0.50 → ± 0.59; 692 (0.04) 0.28 ± 0.06 → ± 0.16; 693 (0.04)
  −0.43 ± 0.68 → 0 ± 0.74; 658 D̄⁰D⁰K⁰ (0.05) 0.22 ± 0.46 → ± 0.48; 453 J/ψK⁰π⁺π⁻ (0.02) −1.83 ± 1.08 → 0 ± 1.23.
  99 direct final states take a c from a total (88 PHSP incl. the four Dππℓν lines; 9 BTOSLLBALL: 8 B → K(\*)ℓℓ
  and B⁺ → π⁺μ⁺μ⁻; D⁻a₁⁺ by exception; D\*∓D± as a sum); 21 had no usable remainder (14 σ > c, 7 negative).
- **Options.** (a) c = (total − Σ c·other lines) / BF(direct), clamped at 0, σ enlarged for interference (user
  proposal); (b) previous rule of 2a: unstable or negative remainder → "unmeasured" 1 ± 1 (dropped: 21 lines
  would lose a measured total). Sub-choices: G3/G4 choice 1-3, G3 (choice 4), below.
- **Decision.** (a), user proposal, AGREED and implemented 2026-11-17 with choices 1b, all direct lines, M2
  kept, D̄₁⁰ρ⁺ half_limit. **Reason.** Like with like: the total measures the sum, the PHSP line is what is
  left; it is the "∪" treatment of the Belle II tag-mode notes (entry "Tag-mode notes" below).
- **Later.** Implementation 2026-11-17: forced classes (M2) applied before the totals are split (R1.1); 24 final
  states change c, four M2 lines (D̄⁰π⁻eν/μν, D⁻π⁺eν/μν) keep c = 1 and only lose the total's PDG id; 7 lines
  clamped at 0 (all < 0.04 %), 25 with σ_c > c; tests 30 (pdg_match) and 15 (decay_table) pass. Values then:
  4216 0.10 ± 0.42 (→ 0.10 ± 0.77 under P1(c), → 0.43 ± 0.48 under P+), 4301 0.29 ± 0.83, 797 0.27 ± 0.32 (→
  0.13 ± 0.16 under G6), 4345 0.49 ± 0.59, 692 0.28 ± 0.16, 693 0 ± 0.74, 658 0.22 ± 0.48 (→ 0.54 ± 0.53 under
  P+). 2026-11-18: P2 adds measured non-resonant entries as a source (kind `nonres`). Current: 8 clamped rows, 38
  `remainder_unstable`.
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 4.4 and 6.3.

### G3/G4 choice 1: size of the interference allowance (DONE, 2026-11-17)
- **Context.** A total is not exactly the sum of its parts, so the remainder's σ needs an extra term.
- **Facts.** Scale from the LHCb ψ(2S)K⁺π⁺π⁻ amplitude analysis (arXiv:2407.12475): 25 fit fractions (Table 1)
  sum to 102.7 ± 8.6 %, single interference terms up to ± 8 % of the total. Later check (5c): fit-fraction sums
  106.6 % (D⁺D⁻K⁺), 115-118 % (D̄⁰π⁺π⁻), 115-116 % (D⁻π⁺π⁺), net interference 7-18 % of the total.
- **Options.** (a) 10 % of the PDG total ÷ BF(direct): also enlarges lines (almost) alone in their total (other
  lines 2 % and 12 % of the total): D⁻a₁⁺ 1.06 ± 0.11 → ± 0.15, D\*⁻D\*⁺K⁺ ± 0.15 → ± 0.18, with nothing to
  interfere with in the file; (b) 20 % of the subtracted part (other lines after c) ÷ BF(direct): zero for a lone
  line, large where the remainder is a small difference (D⁻π⁺π⁺ 0.50 → 0.83).
- **Decision.** (b), recommended and chosen (user decision 2026-11-17). **Reason.** Acts only where something can
  interfere; its size matches the amplitude analyses (for D⁻π⁺π⁺ it is 18 % of the total, 5c).
- **Now in:** DECAY_TABLE_AND_PDG.md, section 4.4 ("Why 20 % of the subtracted part").

### G3/G4 choice 2: scope of the remainder rule (DONE, 2026-11-17)
- **Context.** Apply the rule only to G3/G4 or to every direct line.
- **Facts.** Replaces consequence 1 of section 2a ("unstable → unmeasured").
- **Options.** (a) every direct line; (b) G3/G4 only.
- **Decision.** (a), recommended and chosen, with the exception of the semileptonic non-resonant D(\*)πℓν lines
  (choice 3). **Reason.** Same physics for every direct line; one rule instead of case-by-case.
- **Now in:** DECAY_TABLE_AND_PDG.md, section 4.4.

### G3/G4 choice 3: M2 lines and the remainder rule (DONE, 2026-11-17)
- **Context.** Read literally, the rule also applies to the non-resonant D(\*)πℓν lines kept as gap modes by M2.
- **Facts.** Literal rule: c = 1.78 ± 0.75 (B⁰ D̄⁰π⁻ℓν), 1.33 ± 0.77 (B⁺ D⁻π⁺ℓν) (± 0.60 and ± 0.58 without the
  interference term), 0 for both D\*πℓν (negative remainders).
- **Options.** (a) keep M2 (c = 1, forced class) until the gap-mode discussion; (b) apply the rule.
- **Decision.** (a), user decision (M2 decided as gap modes "for now"). **Reason.** Gap rates should come from the
  Belle II gap-mode recommendation, not from a difference of PDG entries.
- **Later.** 2026-11-26 (4.7): gap lines overridden to the Belle II xwiki table; non-resonant lines masked (c = 0).
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 4.4 (last bullet) and 7.3.

### G3 (choice 4): B⁺ → D̄₁⁰ρ⁺ above its PDG limit, action `half_limit` (DONE, 2026-11-17)
- **Context.** Line 4319 (share 3.0 % then) feeds the D̄\*⁰π⁺π⁰-type totals; it is in the file at 2 × D̄₁⁰π⁺.
- **Facts.** Decay file 0.372 % (the "D\*\*ρ = 2 × D\*\*π" prediction of the B⁺ tag-mode note, "NR 06/2023"),
  2.7 × PDG's upper limit 0.14 % (S041.215, CLEO); was class limit, c = 1, flag `above_limit`. Other D\*\*ρ lines:
  D̄₂\*⁰ρ⁺ 0.17 % vs < 0.47 % and D₂\*⁻ρ⁺ 0.085 % vs < 0.49 % within their limits; D₁⁻ρ⁺, D′₁ρ, D₀\*ρ have no PDG
  entry (B⁰ and B⁺).
- **Options.** (a) keep c = 1; (b) scale to the limit, c = 0.38; (c) limit/2 ± limit/2, c = 0.19 ± 0.19.
- **Decision.** (c), user decision, new action `half_limit` (exception E12). **Reason.** The convention already
  used for limit lines inside remainders; (a) keeps a rate excluded at 90 % CL, (b) puts it at the edge.
- **Later.** Value 0.188 ± 0.188 (share now 7.3 %); 2026-11-20 (3.3): same rule automatic for 17 more rows
  (`limit_auto`). Not drawn in the toys (M1-b). Reported to Belle II.
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 5.9 and 6.2 (E12); DECAY_FILE_ISSUES_FOR_BELLE2.md, 4.1.

### Tag-mode notes: what the Belle II B-tag modelling notes did with the same pattern (finding, 2026-11-17)
- **Context.** Check whether the remainder rule agrees with what Belle II already did for the tag modes.
- **Facts.** BELLE2-NOTE-PH-2022-046 (B⁰, M. Liu et al.; draft title page "2022-xxx", v0.x.x, 7 Oct 2022) and
  -2022-002 (B⁺, G. de Marino et al., v1.0.1, 16 Oct 2023). Most common error found: PDG inclusive total written
  as the non-resonant line with the resonances on top (partly from an automatic PDG parser). Their fix: NR line
  = 0 where data show resonances dominate (D(\*)3π → all D(\*)a₁; D(\*)ππ⁰ → all ρ) or the remainder "to fill the
  inclusive measurement" (marker ∪), e.g. B⁺ → D⁻π⁺π⁺ = 0.03 % (line 4301, "remaining after D\*\*pi BFs");
  interference ignored. Unmeasured lines set to 0 explicitly; the removed BF (about 4 %) given back to PYTHIA.
  D\*\*ρ = 2 × D\*\*π (prediction); NR D\*\*ππ⁰ = 0. Validation on a B → Dπ recoil sample with sPlot, no tuning.
  Our rel08 (MC16) file already has these changes ("LMH 06/2023", "NR 06/2023": 697-699, 710-711, 4252-4254,
  4280-4282, 4301, 4312; D\*\*ρ⁺ 4315, 4317, 4319, 4321); our comparison reproduces them (D⁻a₁⁺ closes after D1,
  D\*⁻a₁⁺ c = 1.01, D̄\*⁰a₁⁺ 1.04). Not fixed in rel08: 692, 693 (the B⁰ note's section 10 gives only PDG values and
  Belle/Belle II fractions, no change), 799, 797, 652, 658, 4210, 4216, 464, 4087, 453; B⁺ → J/ψK⁺π⁺π⁻ (4083) is
  already the remainder after K₁, K₂\* (formula on line 4082).
- **Options.** none, finding.
- **Decision.** Supports G3/G4: the user's rule is the notes' "∪" treatment. **Reason.** -
- **Now in:** DECAY_TABLE_AND_PDG.md, section 4.4; DECAY_FILE_ISSUES_FOR_BELLE2.md, section 3; REFERENCES.md.

### Total-BF: total B branching fraction after all c (finding, 2026-11-17)
- **Context.** With c applied the exclusive lines carry less rate; the generated B decays no longer sum to 100 %.
- **Facts.** First estimate: −3.4 % (B⁰), −3.7 % (B⁺) of all B decays (semileptonic 1.0 % and 0.55 %); after
  the G3/G4 implementation −3.5 / −4.1 %; after P1 and G6 −3.6 / −4.3 %. If the PYTHIA normalizations were fixed,
  B decays would sum to about 96.5 %. The tag-mode notes gave such a loss back to PYTHIA.
- **Options.** (a) let the free PYTHIA normalizations of the model absorb it (`B_DESIGN_REVIEW.md`, section 6);
  (b) rescale explicitly.
- **Decision.** (a), noted "to keep in mind for piece 4". **Reason.** The normalizations are free anyway.
- **Later.** Piece 4 (4.1 c1): no unitarity rescaling; loss now 4.75 % (B⁰) / 5.59 % (B⁺) after 4.5-4.7,
  N₁ = 1.134 / 1.170 would restore 100 %.
- **Now in:** BBBAR_MODEL.md, section 5.4.

### R1: first independent review of the remainder rule (review, 2026-11-17)
- **Context.** Review of the rule change, the new exceptions and the numbers. Four reviewers started, two
  finished (rule logic; recomputation of numbers), the rest and the verification stopped at a usage limit; all
  findings checked against the code by hand. None changes a number with a visible share.
- **Facts.** R1.1 `force_class` applied after the split: M2 lines kept the total's PDG id, bf_pdg, p_node → fixed
  (forced classes first, forced lines enter remainders with 1 ± 1); the −3.5σ closure of S042.311 is from M2 and
  stays. R1.2 limit equal to the file BF read as "above" through float rounding (8.2e-7 as 8.199999999999999e-7;
  p Λ̄π⁰, line 5021, c 0.77 instead of 0.68) → fixed, relative tolerance 1e-6. R1.3 a direct line rejected by
  one total could take c from a second → obsolete (no direct line is rejected any more). R1.4 node with a
  `direct_line` exception processed first, other direct lines would enter with 1 ± 1 (toy only; S042.88 subtracts
  only D₁⁻π⁺) → noted (later flag `order_dependent`, R2). R1.5 isospin check treated the common 20 % D2 term as
  independent for the B⁰ and B⁺ D_s0\* lines (pulls −0.95/−0.70 instead of −1.52/−0.75) → fixed. R1.6 bf_pdg of
  isospin rows is the transferred B⁰ value → documented. R1.7 ψ(3770)K⁰ exceeds only the D⁰D̄⁰ product limit
  (S042.393) → text of 2c corrected. R1.8 D⁻a₁⁺ at c = 1.06 alone gives 3.5·10⁻³ of D⁻π⁺ρ⁰ vs PDG (1.1 ± 1.0)·10⁻³
  (S042.91, old), +2.4σ, unflagged → none (side effect of D1, below threshold). R1.9 capping loop inside the
  remainder never fires and would flag a line below its limit → removed. R1.10 variance of a chained remainder
  counts one unmeasured line twice → none (slightly conservative, one charmless mode).
- **Options.** per finding: fix, document, or leave noted.
- **Decision.** Fixed R1.1, R1.2, R1.5, R1.9; documented R1.6; text corrected R1.7; R1.3 obsolete; R1.4, R1.8,
  R1.10 left as noted. **Reason.** Only R1.1, R1.2, R1.5 changed a value; none with visible share.
- **Now in:** DECAY_TABLE_AND_PDG.md, big picture row R1-R4, section 4.6 (R1.2 tolerance), section 4.4 (order,
  `order_dependent`).

### Amplitude: amplitude analyses against the remainders (finding, 2026-11-17)
- **Context.** Proposal of 5a ("idea beyond the remainder"): where an amplitude analysis exists its fit fractions
  measure the non-resonant (S-wave) part directly, whereas a remainder absorbs every inconsistency between PDG
  entries. Candidates: B⁰ → D̄⁰π⁺π⁻ (Belle 2007, LHCb 2015), B⁺ → D⁻π⁺π⁺ (Belle 2004, BaBar 2009, LHCb 2016),
  B⁺ → D⁺D⁻K⁺ (LHCb 2020), B⁰ → D̄⁰K⁺π⁻ (LHCb). Six papers read: LHCb 2009.00026, 1505.01710, 1608.01289; Belle
  hep-ex/0611054, hep-ex/0307021; BaBar 0901.1291.
- **Facts.** No nominal model has a flat phase-space term with a quoted fraction: "non-resonant" is an S-wave
  with running phase or form factor; virtual D\*_v / B\*_v tails (10 %, 3-5 %) are not phase space either; the
  D₀\* vs Dπ S-wave split is model dependent (BaBar f(D₀\*) 57-88 %). D̄⁰π⁺π⁻ (692): PDG products close to LHCb
  isobar values (D̄⁰ρ⁰ 3.21 vs 3.21, D₀\*⁻π⁺ 0.76 vs 0.77·10⁻⁴, D₂\*⁻π⁺ 2.38 vs 2.44·10⁻⁴); components without a
  line (ππ S-wave 16.4 %, f₂(1270) 10.3 %, D\*_v 9.2 %, ρ(1450), ρ(1700), ω, D₃\* 3.6 %) 39.5 % of the fit
  fractions, 34 % after dividing by their sum 114.9 %; remainder gives 28 ± 16 %: consistent. D⁻π⁺π⁺ (4301):
  with PDG's D₀\* (6.4·10⁻⁴, BW fits, 60 %) and D₂\* (33 %), 8 ± 23 % left; LHCb: full S-wave 49 %, D₂\* 31 %,
  D\*_v, B\*_v, D₁\*(2680), D₃\*, D₂\*(3000) about 20 %; with LHCb's numbers PHSP c ≈ 0.7, D̄₀\*⁰π⁺ c ≈ 1.0 instead
  of 1.16: within errors. D⁺D⁻K⁺ (4216): see P1. The D̄⁰K⁺π⁻ analysis was not read.
- **Options.** (a) keep the remainders; (b) take c from fit fractions where available.
- **Decision.** (a) for 692 and 4301, no change proposed; D⁺D⁻K⁺ went to P1. **Reason.** Both agree within the
  present uncertainties; the fit fractions are model dependent and give no absolute BF.
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 4.4 (fit-fraction sums) and 6.3.

### P1 (piece 2): B⁺ → ψ(3770)K⁺ (line 4162) and the D D̄ K totals (DONE, 2026-11-17)
- **Context.** In B⁺ → D⁺D⁻K⁺ (S041.336, (2.2 ± 0.7)·10⁻⁴; line 4216, share 2.4 %) PDG's ψ(3770)K⁺ seemed to
  contradict the LHCb amplitude analysis; ψ(3770)K⁺ also feeds D̄⁰D⁰K⁺ (4210) and, by isospin (I1), ψ(3770)K⁰.
- **Facts.** First reading (5c): PDG ψ(3770)K⁺ (S041.360) × the file's B(ψ → D⁺D⁻) = 81 % of the total (91 %
  before c); LHCb (2009.00026) ψ(3770) fit fraction 14.5 ± 1.4 %, ψ(4160) 6.6 %, components without a line
  (χ_c0,2(3930) 10.9 %, ψ(4040) 5.0 %, ψ(4415) 9.2 %, X₀,₁(2900) 36.2 %, D⁻K⁺ S-wave 24.2 %) about 80 % after
  normalisation; LHCb gives no absolute BF. Correction (5d): PDG lists ψ(3770)K⁺ three times: total S041.360
  (4.34 ± 1.10)·10⁻⁴ → c 0.89 ± 0.23 (used, exact match first); × B(ψ → D⁺D⁻) S041.362 (0.94 ± 0.35)·10⁻⁴ →
  0.47 ± 0.17; × B(ψ → D⁰D̄⁰) S041.361 (1.55 ± 0.49)·10⁻⁴ → 0.61 ± 0.19. The two products agree (combined 0.53 ±
  0.13, χ² 0.3) and disagree with the total. The "81 %" combined the total with the file's 41 %; PDG's own D⁺D⁻
  product is 43 % of the D⁺D⁻K⁺ total vs LHCb 14.5 % (0.32·10⁻⁴): 1.8σ in the product, not a factor 5.6; the main
  inconsistency is inside PDG. PDG's ψ(4040), ψ(4160), ψ(4415) → D⁺D⁻ products are LHCb fit fractions × the
  D⁺D⁻K⁺ total. Sources: see entry "P1 sources".
- **Options.** (a) keep total, c 0.89 ± 0.23 (large σ covers it); (b) LHCb fractions with PDG's total: PHSP 4216
  c ≈ 0.8 ± 0.3, ψ(3770)K⁺ c ≈ 0.16, against its own PDG value, moves 4210 and ψ(3770)K⁰ too; (c) as (a) with
  flag and wider σ: implemented first the same day, extra_uncertainty 80 %, flag `measurement_conflict`, 4162
  0.89 ± 0.75, 4216 0.10 ± 0.77, 4210 0.83 ± 0.26, ψ(3770)K⁰ 0.84 ± 0.71, 652 0.78 ± 0.30, 658 0.22 ± 0.79;
  (P) per-channel products, S041.360 excluded: 0.53 ± 0.13 / 0.43 ± 0.36 / 0.89 ± 0.23 / 0.50 ± 0.12 / 0.87 ±
  0.23 / 0.54 ± 0.44 (same column order); (P+) as P, σ widened (65 %) so that LHCb's c ≈ 0.16 lies about 1σ away:
  0.53 ± 0.37 / 0.43 ± 0.48 / 0.89 ± 0.24 / 0.50 ± 0.35 / 0.87 ± 0.25 / 0.54 ± 0.53.
- **Decision.** P+ (recommended; user decision 2026-11-17), implemented: exceptions E13 (extra_uncertainty 65 %,
  flag `measurement_conflict`) and E14 (exclude_node S041.360). **Reason.** The products are the like-for-like
  comparison for a line whose events are D D̄ K (M1) and agree with each other; the total carries a superseded
  measurement (entry "P1 sources"); the widened σ covers the tension with LHCb.
- **Later.** Current: 4162 0.532 ± 0.369, 4216 0.427 ± 0.481, 4210 0.893 ± 0.237, 652 0.868 ± 0.246, 658 0.535 ±
  0.533, 592-594 0.503 ± 0.349. 2026-11-18 (P2 check): components without a line 85.5 % of the raw D⁺D⁻K⁺ fit
  fractions (106.6 − 14.5 − 6.6), a different count from the "about 80 %" (normalised) of 5c.
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 6.4, 6.2 (E13, E14), 5.5 (isospin image).

### P1 (piece 2) sources: the three PDG ψ(3770)K⁺ entries traced (finding, 2026-11-17)
- **Context.** Before deciding P1, the inputs of the three PDG averages were read (pdgapi.lbl.gov listings and
  papers); all three averages reproduced exactly from the inputs marked as used.
- **Facts.** S041.360 (4.34 ± 1.10): used Belle 2004 (Chistov) 4.8 ± 1.3 and BaBar 2020 (Lees, recoil) 3.2 ± 2.1;
  listed not used BaBar 2006 (superseded by 2020) and Belle 2018 (Kato, recoil) < 2.3, central −0.2 ± 1.4.
  S041.361 (1.55 ± 0.49, S = 1.4): Belle 2008 (Brodzicka) 2.2 ± 0.6, BaBar 2015 (Dalitz, interference included)
  1.18 ± 0.44; superseded Belle 2004 3.4 ± 0.9, BaBar 2008 1.41 ± 0.37. S041.362 (0.94 ± 0.35): Belle 2004 1.4 ±
  0.8, BaBar 2008 0.84 ± 0.38. Belle 2004's total is the sum of its two products (0.34 + 0.14)·10⁻³ assuming
  D⁰D̄⁰ + D⁺D⁻ = 100 %; its D⁰D̄⁰ product is superseded by Belle 2008 (4.7 × the data) but still drives the total.
  Recoil measurements are independent of the D D̄ channels; BaBar 2020 cannot tell 4.34 from 2.6 (0.5σ, 0.3σ);
  Belle 2018 is 2.7σ below the then world average. Products ÷ PDG ψ(3770) → D⁰D̄⁰ 51.6 ± 4.7 %, → D⁺D⁻ 41.2 ±
  3.8 % give a total 2.6 ± 0.6; with BaBar 2020 and Belle 2018 2.2 ± 0.6. PDG lists LHCb's fraction as
  Γ(ψ(3770)K⁺)/Γ(D⁻D⁺K⁺) = 0.352 (14.5 % / 0.41), not in the average; with PDG's D⁺D⁻K⁺ total it means 0.8·10⁻⁴.
  The D⁺D⁻ product rests on < 10 signal events per experiment. PDG's ψ(3770) BFs equal the file's (0.52, 0.41):
  no c changes; for the weight the file's values are right by construction.
- **Options.** none, finding.
- **Decision.** Conclusion (written before the decision): the per-channel products are the better basis; P+
  stays the recommendation. **Reason.** -
- **Now in:** DECAY_TABLE_AND_PDG.md, section 6.4 (first bullet, condensed); REFERENCES.md (Chistov 2004 only).

### G5: ψ(3770) and the D D̄ K totals, and the Dππℓν direct lines (DONE, 2026-11-17)
- **Context.** Group G5: S041.336 D⁻D⁺K⁺, S042.609 D⁰D̄⁰K⁺π⁻, S042.556 D⁻π⁺π⁻ℓν (and S041.649 D̄⁰π⁺π⁻ℓν).
- **Facts.** D⁻D⁺K⁺ follows P1. The other two: entries G5-a and G5-b.
- **Options.** see P1, G5-a, G5-b.
- **Decision.** P1 option P+; B⁰ → D⁰D̄⁰K⁺π⁻ kept; Dππℓν direct lines keep the remainder. **Reason.** Per-channel
  ψ(3770)K⁺ entries follow the newer analyses; D⁰D̄⁰K⁺π⁻ has no direct line; the file built the Dππℓν lines as
  this remainder.
- **Now in:** DECAY_TABLE_AND_PDG.md, section 6.4.

### G5-a: B⁰ → D⁰D̄⁰K⁺π⁻ (S042.609) stays flagged (DONE, 2026-11-17)
- **Context.** The final state is 4.7σ above PDG but no line can take a c from the total.
- **Facts.** PDG (3.51 ± 0.47)·10⁻⁴; decay file 5.72·10⁻⁴, all through resonance lines without an own entry:
  ψ(3770)K\*⁰ (597-600, share 1.08 %), ψ(3770)K⁺π⁻ (602), D̄⁰K\*⁰D⁰ (674). No direct line, so under M1 nothing
  takes a c; all three stay unmeasured (1 ± 1).
- **Options.** (a) keep, total flagged; (b) scale the resonance lines to the total (breaks M1).
- **Decision.** (a), user decision 2026-11-17. **Reason.** M1: a line that reaches a total only through a
  resonance takes nothing from it. The PDG value travels with the flagged lines (`fed_nodes`, `node_info`, N2).
- **Later.** 2026-11-25 (4.4-c): with PYTHIA and N₂ = 0.93 the MC is 2.95 ± 0.40 × the measurement (LHCb
  2007.04280; file lines alone 1.6 ×); kept as a closure check, not a constraint; to design topic 7.
- **Now in:** DECAY_TABLE_AND_PDG.md, section 6.4; BBBAR_MODEL.md, sections 9 and 10.

### G5-b: Dππℓν direct lines keep the remainder (DONE, 2026-11-17; superseded 2026-11-26)
- **Context.** New case B⁰ → D⁻π⁺π⁻ℓν (S042.556) and B⁺ → D̄⁰π⁺π⁻ℓν (S041.649): direct lines 379, 403 (μ); 4011,
  4038 (μ) are non-resonant semileptonic gap modes like those of M2 but took the remainder under the new rule.
- **Facts.** Remainder c = 1.38 ± 1.6 (B⁰) and 2.38 ± 1.35 (B⁺), shares 0.13-0.19 %. The file comments the lines
  as "the measured rate not covered by B → D₁ℓν"; the D\*ππℓν lines already take measured c.
- **Options.** (a) keep the remainder; (b) treat as M2 (c = 1, forced class).
- **Decision.** (a), user decision, to be revisited with the Belle II gap-mode recommendation. **Reason.** The
  decay file built these lines as exactly this remainder.
- **Later.** After the 4.6 overrides the remainders changed: 379 2.636 ± 1.395 (node S042.556), 4011 3.328 ±
  1.217 (node S041.649); gap lines set by 4.7 (xwiki table).
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 6.4 (last bullet) and 7.3.

### G6: lines written with the wrong K⁰ / K\*⁰ flavor (AGREED and DONE, 2026-11-17)
- **Context.** `flavor_twin` flagged lines whose K⁰/K\*⁰ flavor looked wrong. Two cases have a visible share;
  the rest (< 0.02 %) are charm lines whose twins are limits (S042.351, S042.317) or charmless lines with no
  visible share (twins partly measured: S042.228, S042.402, S041.277; partly limits): no action.
- **Facts.** (1) B⁰ → D\*∓K⁰π± (797, 798; share 0.11 %): PDG S042.314 "D\*(2010)⁻K⁰π⁺" = 3.0 is one
  measurement, BaBar 2005 (hep-ex/0412040), (3.0 ± 0.7 ± 0.3)·10⁻⁴ with K_S, both charge combinations together
  (paper writes ∓/± throughout; its D\*∓K\*± = 3.2 is the resonant part). The decay file writes the sum on each
  combination (797 and 798 at 3.0 each), as in D3; D∓K⁰π± = 4.9 is written once (799). Before: 797 c = 0.27 ±
  0.32, 798 no c. (2) B± → D̄\*⁰K±K\* (4345, 4349; 5888, 5892; share 0.10 %): B⁺ → D̄\*⁰K⁺K̄\*⁰ is b̄ → c̄ud̄ + ss̄
  (allowed); B⁺ → D̄\*⁰K⁺K\*⁰ needs ΔS = 2 (forbidden). PDG S041.289 averages Belle 2002 (hep-ex/0207041,
  15.3) and Belle II 2024 (11.9). Per block one allowed and one forbidden line with BFs swapped: 4345 allowed
  5.9 (2021 update: total minus D̄\*⁰a₁⁺), c 0.49 ± 0.59; 4349 forbidden 15 (Belle 2002, K\*⁰ not flipped when
  conjugated); 5888 forbidden 5.9 (2021 update conjugated without flipping); 5892 allowed 15 (c = 1 because its
  BF differs from the B⁺ conjugate). The 2021 update did not remove the old Belle 2002 value.
- **Options.** For (1): rewrite S042.314 as the sum D\*⁻K⁰π⁺ + D\*⁺K⁰π⁻ (like E4), both lines share the
  remainder after D\*⁻K\*⁺ (754, exact 1.00) → 0.13 ± 0.16 each. For (2): (a) c = 0 on the forbidden lines (new
  action `veto`); (b) the allowed B⁻ line takes the corrected rate of its B⁺ conjugate by CP: 0.49 × 5.9/15 =
  0.19 ± 0.23, which changes the anti-B rule from "c = 1 if BF differs" to "transfer the corrected BF" (on the
  then table only this line affected). No alternatives proposed.
- **Decision.** Both proposals (user decision, 2026-11-17), implemented. `veto` (c = 0 ± 0, how `veto`), one entry
  for 4349 (E16); 5888 inherits (exceptions may name only B⁰/B⁺ lines; the loader now refuses anything else). E15
  rewrites S042.314. Anti-B rule now "transfer the corrected BF" (flag `cp_transfer`); four anti-B rows changed:
  5888 (0), 5892 (0.19 ± 0.23), 2607/2608 (follow 797/798, 0.13 ± 0.16). **Reason.** The PDG entry is the
  charge-sum measurement; a ΔS = 2 line cannot exist; CP symmetry fixes the B⁻ rate from the corrected B⁺ one.
- **Later.** `veto` reused by P7 (806, 1002; 2026-11-19). The design of 2026-11-13 ("combine differing blocks per
  physical mode first") replaced by the transfer rule. Current: 797/798 0.134 ± 0.162, 4345 0.494 ± 0.594, 5892
  0.194 ± 0.234.
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 6.5, 4.5 (anti-B rows), 5.10 (veto), 6.2 (E15, E16).

### R2: second independent review of piece 2 (DONE, 2026-11-17)
- **Context.** Second review of the piece-2 code and outputs after M1/M2, G3-G6.
- **Facts.** Three reviewers (logic; numbers recomputed from the files; documentation and tests), one verifier
  per finding: 16 findings, 14 confirmed, 2 refuted. No c with a visible share changed.
- **Options.** none (fix each confirmed finding).
- **Decision.** Fixed: (1) closure used c = 1 for a line without c that the file puts above its own limit, while
  its remainder used limit/2: closure now uses limit/2 (only K′\*⁺π⁻ 1659 and charmless total S042.84 change:
  pull +6.1 → about +1); (2) an extra uncertainty on a line whose c comes from a total is applied before larger
  totals subtract it (no such line today); (3) a forced line (M2) keeps its class and enters remainders as 1 ± 1
  even with an own limit; (4) the isospin target carries `extra_rel` of its source; an anti-B row whose c is not
  carried over loses `measurement_conflict` and `extra_rel` (later superseded by the G6 transfer rule); (5) the
  node report listed the BF = 0 K⁰ line for K⁰ final states, now every line with BF > 0 (ψ(3770)K⁰: 593, 594);
  (6) a total processed first because of `direct_line` flags `order_dependent` if a line it subtracted as 1 ± 1
  gets a c later (not on the real files); (7) wording of limit_capped, remainder_unstable, node report
  (final-state entries only: 591 rows for 561 entries, lepton entries once per flavor), P+ reason (LHCb about
  1σ away). Refuted: "limit lines below their limit should be flagged unmeasured" (intended; part of N1);
  "remainder_unstable should use the widened σ" (it describes the remainder). **Reason.** Correctness of
  closures and flags; no physics change.
- **Now in:** DECAY_TABLE_AND_PDG.md, overview table row R1-R4 (one line); details only here.

### G7: J/ψKπ, J/ψKππ, J/ψωK totals (AGREED, 2026-11-17)
- **Context.** Group of eight totals; after M1 and G3/G4 seven close. B⁰ → J/ψK⁰π⁺π⁻ (S042.211, 4.46 ± 0.40;
  LHCb 2014 as 0.493 × B(J/ψK⁰), CDF 2002) does not.
- **Facts.** Contributions (10⁻⁴, before → after c): 468 J/ψK⁰ρ⁰ 5.39 → 3.42 (0.63 ± 0.58 from S042.212, CDF
  2002 only, 5.4 ± 3.0); 469 J/ψK\*⁺π⁻ 5.13 → 3.24 (0.63 ± 0.58, S042.213, CDF only, 7.7 ± 4.3); 457 J/ψK₁(1270)⁰
  (36 % to K⁰π⁺π⁻) 4.62 → 4.62 (1.00 ± 0.36, S042.203, Belle 2001 only); 459, 458 J/ψK₂\*⁰, J/ψK₁′⁰ 1.13 (1 ± 1);
  453 direct line 4.35 → 0 (remainder −7.9 clamped, 0 ± 1.23). Sum 20.6 → 12.4: 2.8 × the total (+20σ). The two
  CDF sub-entries are each larger than the total, agree with CDF's own total (1.24 × B(J/ψK⁰)) which LHCb
  replaced at less than half. Isospin partner B⁺ → J/ψK⁺π⁺π⁻ = 8.1 ± 1.3 is 1.7 × the B⁰ total /1.076 (2.2σ):
  the B⁰ total may be low. Largest share 0.06 %.
- **Options.** (a) keep, flagged; (b) drop the CDF entries: 468, 469 become 1 ± 1, sum 16.3 (3.6 ×, worse);
  without the two lines at all, K₁⁰ + K₂\*⁰ + K₁′⁰ alone give 5.75 vs 4.46 (3σ); (c) scale all six lines by one
  factor (closes, but breaks M1 and overrides the J/ψK₁⁰ measurement); (d) use the isospin image of the B⁺ total
  (1.7 ×).
- **Decision.** (a), user decision 2026-11-17; the PDG value travels with the lines (`node_info`). **Reason.** No
  option within the M1 rules closes it; the direct line is already at 0; tiny share.
- **Now in:** DECAY_TABLE_AND_PDG.md, section 6.6; open item in DECAY_TABLE_AND_PDG.md section 13 (totals above PDG kept by decision).

### N2: PDG reference on flagged lines, columns and node report (DONE, 2026-11-17)
- **Context.** A flagged line (e.g. the G5-a lines) should carry the PDG value of the totals it feeds, so a user
  can see the size of a mismatch without the case file.
- **Facts.** New columns of `b_mode_pdg_table.csv`: `dec_lines` (decay-file lines of the final state, own block),
  `fed_nodes` (measured totals the line feeds with ≥ 10 % of its rate), `node_info` (per total "id: PDG value ±
  error, decay-file sum, after c (pull)"); lines flagged for the same total share its id. New file
  `b_mode_pdg_nodes.csv`: one row per PDG entry fed by B⁰/B⁺ lines (591 then: 561 entries, lepton entries once
  per flavor), with value, error, sums before/after c, closure pull, role and every feeding line with its lines,
  class and c.
- **Options.** none, implementation.
- **Decision.** Implemented. **Reason.** Totals are not forced to close (M1), so the reference must travel with
  the lines.
- **Later.** 576 rows after 5j; 574 now.
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 10.1 and 10.2.

### B1-P2-headline: share of B decays by class and exclusive-rate loss (end of piece 2, 2026-11-17)
- **Context.** Summary numbers at the end of piece 2.
- **Facts.** Exclusive lines, % of all B decays (B⁰ / B⁺): measured exact 30.5 / 35.0; node 3.4 / 3.4; product 5.7 /
  6.8; isospin 0.8 / –; limit 0.3 / 0.6; none or unmeasured 10.6 / 10.5; inclusive 0.4 / 0.4. Final states with a
  c: 242 / 221; |pull| < 1: 170 / 172; |pull| > 3: 22 / 17. Largest visible corrections: D(\*)D_s0\* 0.05-0.14,
  D⁺D⁻K⁺ 0.43 ± 0.48, ψ(3770)K⁺ 0.53 ± 0.37, D̄₁⁰ρ⁺ 0.19 ± 0.19, B⁺ D̄₀\*⁰ℓν 0.35 ± 0.21 (B⁰ by isospin).
  Exclusive loss with all c: 3.4 / 3.7 % (5a estimate) → 3.5 / 4.1 % (after G3/G4) → 3.6 / 4.3 % (after P1, G6;
  SL ≈ 1.0 / 0.6 %) → 5.5 / 6.0 % (piece-3 externals, 2026-11-24) → 4.75 / 5.59 % (after 4.6/4.7, 2026-11-27; SL
  0.23 / 0.18 %; k = 1.10 / 1.13). Belle II tag-mode notes gave the loss back to PYTHIA; with fixed PYTHIA the B
  decays would sum to ≈ 96.5 %.
- **Options.** none.
- **Decision.** Free PYTHIA normalizations absorb the loss (piece 4, 4.1: no rescaling, N₁ free).
- **Now in:** DECAY_TABLE_AND_PDG.md, Big picture "Where the decay-file BF goes" (current shares); BBBAR_MODEL.md, section 5.4 (loss).

### B1-P2-yield: yield by class in the samples (end of piece 2, 2026-11-17)
- **Context.** Which classes carry the yield after piece 2.
- **Facts.** % of PID-weighted yield (e+μ, run1+2, B⁰+B⁺); columns excl.SL / had.exact / node / product / isospin
  / limit / none / inclusive / PYTHIA 0c / 1c / ≥2c:
  SR comb-D 13.4/10.4/4.2/1.8/0.1/0.0/14.4/0.0/0.1/38.6/17.1; SR comb-ℓ 50.5/7.3/1.9/1.8/0.0/0.1/5.9/0.5/0.2/26.8/5.0;
  SR hadB 0.8/32.1/10.1/9.2/0.3/0.0/25.5/0.0/0.0/2.2/19.8; CC-comb comb-D 7.6/13.6/4.5/3.0/0.1/0.2/14.3/0.0/0.1/42.8/13.8;
  CC-comb comb-ℓ 45.3/9.6/2.2/2.5/0.0/0.1/6.4/0.6/0.2/28.2/4.8; CC-comb hadB 0.6/21.5/9.1/7.0/0.3/0.0/31.6/0.0/0.0/5.1/24.8;
  WC-comb comb-D 7.0/10.8/3.7/3.0/0.1/0.4/14.3/0.0/0.1/50.5/10.1; WC-comb comb-ℓ 76.4/5.0/1.0/1.5/0.0/0.0/3.9/1.1/0.1/7.8/3.2;
  WC-comb hadB 6.0/12.9/3.5/3.3/0.0/0.3/14.3/0.0/0.0/51.8/7.8.
  "had. none" 14-32 % → subject of piece 3 with the PYTHIA columns. Predates the piece-3 externals (≈ 3 % none →
  exact) and P6 (exact → node 1-6 points, already in the first commit; M1 side findings 2026-11-30).
- **Options.** none.
- **Decision.** Motivated piece 3 (N₁/N₂ classes).
- **Now in:** BBBAR_MODEL.md, section 3.1 (current shares by model class).

### B1-P2-open-totals: totals above PDG by decision (OPEN, recorded 2026-11-17)
- **Context.** Totals that piece 2 left above PDG on purpose rather than forcing them to close.
- **Facts.** B⁰ → J/ψK⁰π⁺π⁻ 2.8 × PDG (G7); B⁰ → D⁰D̄⁰K⁺π⁻ 1.6 × (G5-a); the D(\*)πℓν totals (piece-2 M2).
- **Options.** none (consequence of G5, G7 and M2).
- **Decision.** Flagged, not forced. **Reason.** Closing them would need numbers that only reflect PDG inconsistencies.
- **Now in:** DECAY_TABLE_AND_PDG.md, section 13.

### B1-P2-open-shapes: shapes of phase-space lines (OPEN, recorded 2026-11-17)
- **Context.** c corrects rates only; PHSP lines do not describe the measured resonance content.
- **Facts.** Amplitude analyses of D̄⁰π⁺π⁻, D⁻π⁺π⁺, D⁺D⁻K⁺, D\*DK, ψ(2S)K⁺π⁺π⁻, D(\*)ηπ; P5 binned maps (tables 3,
  4) could correct shapes later.
- **Options.** none yet.
- **Decision.** Open. **Reason.** Rates first; shapes need per-mode work.
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 4.6, 13.

### R3: audit of the record file B1_PIECE2_RECORD.md (DONE, 2026-11-18)
- **Context.** Audit of the review/record file against code, exceptions file, outputs, decay file and papers.
- **Facts.** Six auditors section by section, one verifier per finding (17 verifications stopped at a usage
  limit, checked by hand). 81 findings, 2 refuted.
- **Options.** none.
- **Decision.** Rewritten from the current state: header, section 0 (files, columns, `how` values, flags),
  section 1 (decision table), section 3 (register of all 28 entries), section 5 (case numbers, group decisions),
  section 6 (prompt moved to `docs/NEXT_SESSION.md`). Corrected in place: B⁺ non-resonant lines 0.100 % (M2);
  yield moved in 2a up to 0.8 %; isospin examples of 2b (ratios ÷ 1.076, largest pulls, count of one-sided
  pairs); D⁻a₁⁺ line 699 has BF 0 (2c); E6 has seventeen components, not ten; shares D⁻K⁺K̄\*⁰ 0.43 %, D_s0\* lines
  0.8-10 %; LHCb ψ(2S)K⁺π⁺π⁻ has 25 fit fractions; 5a direct-line counts (99 final states, 21 without usable
  remainder); four values of the 5a proposal table (implemented values); Belle II note references; PDG D₂\*⁻π⁺
  product 2.38 (PDG average); reading of BaBar 2020 in 5d; the twins of 5f; R1.7 in the status lists. Dates of
  entries made on 2026-11-17 that had been dated 2026-11-18 corrected. **Reason.** Record must match the code.
- **Now in:** DECAY_TABLE_AND_PDG.md overview row R1-R4; the corrected values are the ones in DECAY_TABLE_AND_PDG.md sections 4-6.

### R4: audit of the case file B1_PIECE2_CASES.md (DONE, 2026-11-18)
- **Context.** Two auditors (independent recomputation of every number; physicist's reading of every case
  against the decisions), one verifier per finding. Raised P2-P6.
- **Facts.** Every header and line of the then 20 full cases and all 39 table rows recomputed from the decay file
  and the PDG cache: agree (largest pull difference 4·10⁻⁵ σ). One share wrong: K⁰ final states took the share of
  the last K⁰/K_S/K_L row, not the largest (ψ(3770)K⁰ 0.83 %, not 0.00 %).
- **Options.** none for the generator fixes.
- **Decision.** Fixed in the generator (no c changes): (1) `node_not_closed` inherited from another total no longer
  makes a case (S042.212, S042.213 close exactly and only echoed S042.211); (2) upper-limit entries are not cases
  (S041.215 D̄₁⁰ρ⁺, half_limit E12, no longer shown as a total); (3) exact entries that do not close are cases:
  B⁰ → K⁰f₀(1500) S042.586 (1.29·10⁻⁶) disagrees with S042.503 (1.33·10⁻⁵) of the same final state, which gives
  line 1662 c = 3.9 (share 0); (4) the text states that only lines with P ≥ 10 % count for the ranking and how
  `limit_capped` lines enter the sums. **Reason.** Cases must be the entries where the comparison fails.
- **Later.** Case count: 40 → 17 full + 28 small after P2-P5 (5j).
- **Now in:** DECAY_TABLE_AND_PDG.md, section 6.8.

### P2: PDG measures the non-resonant part of some totals (AGREED 2026-11-18, DONE 2026-11-18)
- **Context.** Premise of G3/G4 (5a), "the non-resonant part is never measured, only a remainder", is not true in
  general; the cache stores `nonres` entries and the code never used them.
- **Facts.** First count 23 measured NR entries; the check found 37 (24 measured, incl. S042.90 D\*⁻3π NR = 0 ±
  0.25 % on BF-0 line 712; 13 limits). Concerned lines (NR entry → c; remainder c then; share): S041.765 D⁻D⁺K⁺
  NR 0.532 ± 0.178 (LHCb 24.2 % S-wave × PDG total) → 4216 0.24 ± 0.08 vs 0.43 ± 0.48 (2.4 %); S042.360 Λ̄_c⁻pπ⁺π⁻
  NR 5.4 ± 1.0 (BaBar 2013, Belle 2007) → 816 0.53 ± 0.10 vs 0.89 ± 0.13 (0.05 %); S041.723 pΛ̄π⁺π⁻ NR 0.059 →
  5022 0.52 vs 0.22; charmless S042.367, S041.59, S042.282, S041.228 (decay file copied "PDGLive => Nonresonant
  BF") → 1068, 4518, 1070, 4517 c 1.0 vs 0, 0, 3.0, 0.59; S042.89, S041.166 (old CLEO, 0.39 %, 0.51 %) → lines 699,
  4254 have BF 0 (D1). Check (independent recomputation; pdgapi; LHCb arXiv:2009.00026, 2406.03156; BaBar
  1302.0191, 1011.3929; Belle hep-ex/0608025): **D⁺D⁻K⁺ (4216):** LHCb Table 4 fit fractions ψ(3770) 14.5,
  χ_c0(3930) 3.7, χ_c2(3930) 7.2, ψ(4040) 5.0, ψ(4160) 6.6, ψ(4415) 9.2, X₀(2900) 5.6, X₁(2900) 30.6, NR 24.2 %
  (sum 106.6); PDG total S041.336 = BaBar 2011 alone; only ψ(3770)K⁺ (4162) and ψ(4160)K⁺ (4171) have lines;
  components without a line 85.5 %; after P1 ψ(3770)K⁺ supplies 1.07 (48 % of total vs LHCb 14.5 %), the remainder
  absorbs the excess; a fit-fraction rule (c 0.86 ± 0.29) would leave the total +1.3σ and contradict P1.
  **D\*∓D±K⁺ (4217, 4218; 2.84, 2.88 %), missed at first:** S041.830-833 = LHCb 2024's NR(1⁻⁻), NR(0⁻⁻), NR(1⁺⁺),
  NR(0⁻⁺), summed over charges 7.54 = 61 % of S041.337 + .338 = 12.3 (LHCb normalized to ≈ 6.8 per combination, PDG
  6.3); rest η_c(3945), h_c(4000), χ_c1(4010), h_c(4300), χ_c2(3930), ψ(4040), T_cs̄0(2870), T_cs̄1(2900), none
  with a line: NR entries would cut both lines 40 %, wrongly. **Λ̄_c⁻pπ⁺π⁻ (816):** "NR" in both papers = not
  through Σ_c(2455)/(2520) (contains Σ_c(2800), N\*, ρ); every measured Σ_c component has a line (817-819), so NR
  is like for like; the 0.886 remainder is too large because Σ_c(2455) is not folded (P6), folded 0.59 ± 0.15,
  consistent. Also: S042.579 η_cK⁺π⁻ NR → 0.40 vs remainder 2.14 ± 0.70 for 510 (file has only η_cK\*⁰ besides;
  LHCb paper not read); S042.446 ωK⁺π⁻ NR = 1159 (copied); S042.506, S041.230, .231 (1078, 4519, 4520, copied);
  S041.704 K⁺μ⁺μ⁻ (4437, 0.73 vs 0.746); S041.579 D̄₁⁰π⁺ × B(D̄₁⁰ → D̄⁰π⁺π⁻ NR) = 2.2 = like-for-like product of 4318
  × D₁ → D⁰π⁺π⁻ PHSP (0.172): c_prod 0.69 (4318 keeps exact 0.78 ± 0.33); S041.310 (K⁺π⁻)NR π⁺γ (line 4424
  commented out).
- **Options.** (a) a measured NR entry is the exact source of its direct line, the total becomes a closure check;
  (b) keep the remainder everywhere (the phase-space line stands for everything without its own line; for D⁺D⁻K⁺
  about 80 % of the total); (c) per line: (a) where the line is that NR measurement, (b) where it must carry
  components without lines. Recommendation (c); for Λ̄_c⁻pπ⁺π⁻ (a) 0.53 vs (b) 0.89.
- **Decision.** (c), AGREED 2026-11-18 (user decision). NR source (action `nonres_direct`, E17): 816 (0.53 ± 0.10),
  1068, 1070, 1078, 4517-4520, 1159 (≈ 1.0), 5022 (0.52), 4437 (0.73). Remainder kept: 4216 (0.43 ± 0.48), 4217,
  4218 (0.96), 510 (2.14 ± 0.70). S041.579 a product cross-check of 4318 only (E18). **Reason.** A measured NR part
  is the right source only where the decay file has a line for every other measured component; otherwise the
  phase-space line carries those components too. Visible effect only line 816 (0.048 %).
- **Later.** Implemented 2026-11-18 (5j): 816 0.886 ± 0.135 → 0.530 ± 0.096; 5022 0.217 ± 0.28 → 0.525 ± 0.098;
  4437 0.746 ± 0.059 → 0.728 ± 0.046; charmless 1068 0 ± 0.87 → 0.997 ± 0.16, 1070 3.04 ± 2.63 → 1.00 ± 0.23, 1078
  0.716 → 1.00 ± 0.31, 1159 none → 1.00 ± 0.19, 4517 0.585 → 1.00 ± 0.24, 4518 0 → 0.998 ± 0.11, 4519 2.73 → 1.00 ±
  0.16, 4520 1.29 → 0.998 ± 0.16. As expected under (c) the charmless totals stop closing: S042.80 +9.1σ, S042.81
  +8.9σ, S041.282 +6.6σ, S041.284 −6.8σ, S041.160 −4.9σ, S041.24 +2.6σ, S042.161 −2.7σ; about 40 charmless exact
  lines get `node_not_closed` (share 0). S041.443 (LHCb, includes D₁ → D\*⁻π⁺) vs S041.579: different quantities;
  de-duplication keeps the more precise S041.579 and marks S041.443 duplicate (not averaged). 4318 c_prod
  0.985 → 0.946 in 5j; now 0.912 ± 0.117 (after the 4.5 sub_decay; DECAY_TABLE_AND_PDG.md write report). The η_cK⁺π⁻ LHCb paper was
  never read (510 keeps 2.14, share 0).
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 5.4, 6.2 (E17, E18), 13 (non-closing charmless totals).

### P6: narrow resonances inside PDG totals (opened 2026-11-18 from the P2 check; AGREED and DONE 2026-11-18)
- **Context.** A line feeds a total only through broad resonances (width ≥ 10 MeV). Right where the measurement
  vetoes the narrow state (checked: D\* in Dππ, D̄⁰K⁺π⁻, Dππℓν; charmonium in K(\*)ℓℓ, J/ψ4π, J/ψηK, J/ψKππ), wrong
  where it includes it: then the direct line's remainder is too large.
- **Facts.** First list (hand estimates, σ approximate; share %, c now → folded): S042.265 D\*⁻D⁺K⁰ + D⁻D\*⁺K⁰
  (BaBar 2011 "including nonresonant and resonant modes") with D_s1(2536)⁺ → D\*⁺K⁰ (801): 653 + 654 (3.3 + 8.4)
  0.985 → 0.964; S041.335 D̄\*⁰D\*⁰K⁺ with D_s1 (4347): 4213 (1.0) 0.987 → 0.942; S041.334 D̄⁰D\*⁰K⁺ (4346): 4212
  (0.58) 0.996 → 0.964; S042.161 Λ̄_c⁻pπ⁺π⁻ with Σ_c(2455) (818, 819): 816 (0.048) 0.886 → 0.594; S042.214
  J/ψK\*⁰π⁺π⁻ (CDF 2002 counts ψ(2S) candidates) with ψ(2S) → J/ψππ (481-483): 472 (0.039) 0.965 → 0.66; ω → π⁺π⁻
  in J/ψπ⁺π⁻, π⁺π⁻π⁺, J/ψK⁺π⁺π⁻ (451, 4517, 4083; ≤ 0.005) −0.02 to −0.09; φ, χ_c0 in KKK, K\*KK, K⁺K⁻π⁰ (LEES
  2012O keeps them; 4520, 1078, 4668, 1222, 1080; share 0) −0.05 to −0.22. D_s1(2536) decays 100 % to D\*K (half
  D\*⁺K⁰, half D\*⁰K⁺). Full check: every B → D(\*)D_s1⁺ line (801 D⁻, 802 D\*⁻, 4346 D̄⁰, 4347 D̄\*⁰; product c 0.64,
  0.60, 0.88, 1.07) feeds two D(\*)D̄(\*)K final states: 8 totals, the P2 check had found 3. S042.266 also averages
  Belle 2007 (arXiv:0706.2045) and BaBar 2006 (hep-ex/0608016), read 2026-11-18: both take the BF from all
  candidates (BaBar quotes the D_s1(2536) fraction 0.092) and remove the D_s1 region only in their CP analyses,
  so they include it.
- **Options.** (a) a `fold` exception per total whose measurement includes the narrow state, measurement and reason
  in `reason`; (b) only the D_s1 entries; (c) fold every narrow state by default, `no_fold` where vetoed.
- **Decision.** (a), DONE 2026-11-18 (user decision): 18 `fold` entries (E22), test `test_narrow_folds_p6`.
  **Reason.** Whether a narrow state is inside a total is a property of each measurement, read from the paper.
- **Later.** Implementation (5k, exceptions 57 → 75; tests 34 + 15 pass; rerun reproduces itself; sum-node
  assertion of `test_real_misc` (S042.265) now subtracts the D_s1 line). Lines (before → after, share %): 4207
  exact → node 1.000 ± 0.134 → 0.945 ± 0.135 (14.73); 4205 exact → node 1.000 → 0.948 ± 0.103 (9.89); 655 exact →
  node 1.000 → 0.969 ± 0.081 (8.65); 654 0.985 → 0.964 ± 0.082 (8.43); 649 exact → node 1.000 → 0.976 ± 0.087
  (8.22); 653 0.985 → 0.964 (3.26); 647 exact → node 1.000 → 0.960 ± 0.120 (2.70); 4213 0.987 → 0.942 ± 0.118
  (1.04); 4212 0.996 → 0.964 ± 0.078 (0.58); 472 0.965 → 0.662 ± 0.342; 451 0.623 → 0.607; 1080 0.510 → 0.461;
  1222 0.391 → 0.172 (now c_extreme); 4083 1.050 → 0.962; 4668 0.689 → 0.501 (now remainder_unstable). Closure
  checks: S042.161 −2.7σ → −0.5σ; S041.160 −4.9σ → −1.2σ; S041.63 +1.6σ → +1.7σ; S042.81 +8.9σ → +13.5σ. Five
  formerly exact lines became direct lines (`node`): up to 5.5 points of yield move "had. exact" → "had. node"
  (SR hadB 32.1 → 26.6 and 10.1 → 15.6; class change only). BF by class: B⁰ exact 30.4 → 28.3 %, node 3.3 →
  5.5 %; B⁺ exact 35.0 → 33.8 %, node 3.4 → 4.7 %. First estimates of the table above (e.g. 816 0.594) were hand
  numbers; P2 then uses the NR entry for 816.
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 4.2 (folding), 6.2 (E22); current c in the overview list after "Case groups".

### P3: entries measured in a mass window (AGREED 2026-11-18, DONE 2026-11-18)
- **Context.** Some PDG entries are measured only in a window of an invariant mass and cannot be compared with the
  full final state.
- **Facts.** Footnote scan of all 615 PDG entries that lines use or feed (pdgapi listings; 5 did not parse):
  windows only in charmless, radiative, baryonic modes, ≤ 0.014 % of the yield. Re-read: S042.461 (Kyeong 2009,
  0.75 < M(K⁺π⁻) < 1.20 GeV), S042.231 (Nishida 2002, 1.25 < M(Kπ) < 1.6 GeV), S041.307, S041.308, S041.474,
  S042.310, S042.376 (BaBar 2016, 2007, Belle 2005, 2002; M(Kππ) < 1.8-2.4 GeV); every averaged input restricted.
  Effects then: line 1140 (ρ⁰K⁺π⁻) c = 0 (clamped remainder); false `node_not_closed` on 1139, 1173, 1180, 1666,
  1859, 1883 (S042.461), 871, 876, 877 (S042.231), 4415-4420, 874-877 (Kππγ). Largest share 0.014 % (4419). No
  charm mode affected.
- **Options.** (a) `exclude_node` for every entry whose averaged measurements are all window-restricted, window
  in `reason`; (b) keep them (false flags on exact lines). 
- **Decision.** (a), AGREED 2026-11-18 (user decision); line 1140 then class none, c = 1. **Reason.** A windowed
  rate cannot be compared with the full final state; its only effect is false flags.
- **Later.** Implementation (5j, E19) added the baryonic windows found by the scan (49 baryonic entries used):
  S041.356 (ΛΛ̄π⁺, a limit) and S041.539 (ΛΛ̄K\*⁺): M(ΛΛ̄) < 2.85 GeV; S041.744 (pp̄π⁺π⁰): M(π⁺π⁰) < 1.3 GeV; S042.32
  (pp̄π⁺π⁻), S042.571 (pp̄K⁺π⁻): M(pp̄) < 2.85 GeV; 12 entries in all. Not excluded (they veto charmonium, not a
  window): S041.357, S042.455, S042.456, S041.21, S041.313. 1140 0 ± 2.9 → 1 (none); 5026 ΛΛ̄K\*⁺ 1 ± 0.48 (exact,
  S041.539) → 1 (none).
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 6.7, 6.2 (E19).

### P4: LHCb 2023 B⁺ → (K_S⁰Kπ)K entries (AGREED 2026-11-18, DONE 2026-11-18)
- **Context.** AAIJ 2023AH (arXiv:2304.14891 v2, PRD 108, 032010), normalized to B⁺ → J/ψK⁺; each of the three
  PDG entries is this measurement alone. Values looked ten times too large next to related modes (K⁺K⁻K⁺, χ_c0K⁺ =
  1.5).
- **Facts.** S041.797 K⁰K⁺K⁻π⁺ = 3.4 gave direct line 4676 (0.1) c = 29.5 ± 3.9 (also fed by 4668, 4671, 4682,
  4684, 5083); S041.798 K⁰K⁺K⁺π⁻ has no direct line, feeders (4669, 4670, 4683, 4685, 4627, 5090) unmeasured,
  total −8.5σ (c 0.1); S041.799 χ_c0K⁰π⁺ = 14.5 gave 4130 (2.0) c = 6.8 ± 1.1 (4129, χ_c0K\*⁺ at its PDG limit,
  also feeds it). Shares: 4129 0.013 %, 4130 0.004 %, rest 0. Content: LHCb subtracts open charm only (D⁰, D_s peaks,
  Table 20); charmonium stays (η_c alone 24 % of K_SK⁺K⁻π⁺, Table 21; J/ψ, η_c(2S), χ_c0, χ_c1 about 12 % more);
  the code does not fold η_c, χ_c0 (`NO_FOLD_DEFAULT`) or J/ψ, so that part lands on 4676. With charmonium, φ, ω
  folded the file gives 1.10 (K⁰K⁺K⁻π⁺; then 0.60) and 0.63 (K⁰K⁺K⁺π⁻; then 0.27): still 3-4.5 × below PDG.
  Normalization (our reading, not confirmed; no erratum on INSPIRE): with B(X) = f₂ R₂(X) × 5.71·10⁻⁶ (eq. 35),
  charmonium modes have f₂ = 1 (η_cK⁺: 2.83 = 4.95 × 0.571, reproduce PDG), while K⁰K⁺K⁻π⁺ (34.01 = 2.89 × 20.6 ×
  0.571), K⁰K⁺K⁺π⁻ (28.01 = 2.89 × 17.0 × 0.571), χ_c0K⁰π⁺ (1.45·10⁻³ = 2.89 × 0.53 × 5.71·10⁻⁶ × 165) have f₂ =
  2.89 = 2/B(K_S → π⁺π⁻); expected net factor 1 (both sides K_S → π⁺π⁻; reference PDG M070.335 K_S⁰K±π∓); with f₂
  = 1: 1.18, 0.97, 5.0. Consistent: LHCb's own 2.6-3.2σ tension of χ_c2K⁰π⁺ with Belle; χ_c0K⁰π⁺ 14.5 vs BaBar
  B(χ_c0K\*⁺) < 2.1.
- **Options.** (a) `exclude_node` for S041.797-.799 (first proposal: "until the paper is read"); (b) fold
  charmonium only (4676 would still get c ≈ 23); (c) use the values ÷ 2.89 (our own unconfirmed re-derivation).
- **Decision.** (a), AGREED 2026-11-18 (user decision), both points in `reason` (E20). 4676 class none, c = 1;
  4130 no c from these; the `node_not_closed` flags of S041.798 go away. **Reason.** The totals contain charmonium
  the matching does not fold and their normalization is in doubt; effect ≤ 0.013 % of the yield.
- **Later.** Implemented 2026-11-18 (5j): 4130 6.78 ± 1.14 → 1 (none); 4676 29.5 ± 3.9 → 1 (none); test assertion
  c ≈ 6.8 replaced; isospin pair χ_c0Kπ only_bp → neither. Normalization reading still unconfirmed (DECAY_TABLE_AND_PDG.md, section 13).
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 6.7, 6.2 (E20), 13.

### P5: B⁰ → D\*⁻ηπ⁺ and B⁺ → D̄⁰ηπ⁺ measured outside PDG (AGREED 2026-11-18, DONE 2026-11-18)
- **Context.** Belle (711 fb⁻¹) + Belle II (365 fb⁻¹), BELLE2-PUB-PH-2025-024 v12 (JHEP draft, plots preliminary),
  provided by the user; ref. [22] of the B → X_sγ note. Not in PDG.
- **Facts.** (two independent readers; re-read in the PDF: abstract l. 16-17, results pp. 25, 27, veto l. 367-368,
  391-394) B(D\*⁻ηπ⁺) = 2.78 ± 0.24 ± 0.19, B(D̄⁰ηπ⁺) = 5.70 ± 0.26 ± 0.44; D_s⁺ → ηπ⁺ is not signal, band 1.90 <
  M(ηπ) < 2.05 GeV vetoed (totals = sums of nine (M, M(ηπ)) bins, tables 3, 4); interpolation adds about 4-6 %
  (phase space 6.8, 6.4 %). Structure: B⁰ about half D̄\*\*⁰η (D̄\*\*⁰ → D\*⁻π⁺: 1.46 ± 0.15), no D\*\*⁻/D′ → D\*⁻η
  (< 0.31); B⁺ mostly D̄⁰a₀(980)⁺/a₂(1320)⁺ (about 60 %, not separated) plus D̄\*\*⁰(→ D̄⁰η)π⁺ = 0.85 ± 0.25 (3.2σ).
  D⁻ηπ⁺, D̄\*⁰ηπ⁺ not measured. Decay file: one phase-space line each, 733 (2.56) and 4269 (4.0); partners 732, 4293
  unmeasured; no B → Da₀/a₂, B⁰ → D̄\*\*⁰η line, no D\*\* η channel; all four then class none. Max shares 732, 733
  0.26 %; 4269, 4293 0.03 %. Caveat raised: generic PYTHIA lines (e.g. B⁰ 2134-2158) could make these final
  states; in MC15 they were the only source (X_sγ note). Resolved: the Belle II patch
  `evtgen-02-00-01-avoid-double-counting.patch` (applied since 2021-03-17) re-decays a PYTHIA B whose
  first-generation daughter set matches any non-PYTHIA line (zero-BF included), so PYTHIA cannot make B → D(\*)ηπ
  as three daughters; via a resonance (D(\*)a₀⁺, D(\*)a₂⁺, D̄\*\*⁰η) it could, but no PYTHIA decay in the 12 sample
  files has such a list (count 2026-11-18); PYTHIA makes D(\*)ηπ⁺ + more particles (4-7 daughters, other final
  states). An earlier version argued from the sample count, which cannot prove it (corrected 2026-11-18). MC16rd
  externals version not traced. B → D(\*)D_s with D_s → ηπ reaches the same final state through the narrow D_s,
  not folded, as the paper excludes it (consistent with P6).
- **Options.** (a) leave the four lines at c = 1 (N1) until PDG lists the result; (b) new action `external`
  (mother, key, value, error, source; flag `external`) for 733, 4269; 732, 4293 stay 1 ± 1; (c) as (b) and give
  732, 4293 the partners' ratios (1.09, 1.43) with 100 % uncertainty, as the X_sγ note does. Sub-choice: totals as
  published, or + D_s-band estimate (+5 %) as extra uncertainty. Recommendation (b), published totals + 5 %; first
  proposal also sent the PYTHIA part to piece 3 (truth-level count), dropped after the patch finding.
- **Decision.** (b), AGREED 2026-11-18 (user decision): 733 c = 2.78/2.56 = 1.09 ± 0.13, 4269 c = 5.70/4.00 = 1.43 ±
  0.14 (stat, syst, 5 % band in quadrature); shapes stay phase space. **Reason.** The only measurement of these
  final states; the action is generic and can later carry the gap-mode recommendation.
- **Later.** Implemented (5j, E21): 733 1.086 ± 0.131, 4269 1.425 ± 0.146 (decision record had rounded 0.14; section
  1 corrected to 0.15). `external` reused by 3.4 (2026-11-20). The paper's binned maps (tables 3, 4) could correct
  the phase-space shapes later (open shape item).
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 5.6, 3.1 (patch), 6.2 (E21), 13 (shapes).

### Finding 5464/818: B⁺ → D⁺K⁺π⁻ line 5464 and B⁰ → Σ̄_c(2455)⁰pπ⁻ line 818 (checked, no action, 2026-11-18)
- **Context.** Large c found during the P2/P5 checks.
- **Facts.** 5464 c = 275: decay file 2·10⁻⁸ vs LHCb 5.6·10⁻⁶, a real correction, share 0. 818 set to 1·10⁻⁵ with
  comment "Gamma_506 UL<0.31e-4", the limit of the Σ_c(2520)⁰ mode; PDG measures the Σ_c(2455)⁰ mode at 1.08
  (S042.223), so c = 10.8 (share 0.005 %).
- **Options.** none.
- **Decision.** Noted, no action; 818 reported to Belle II. **Reason.** Share 0 / negligible.
- **Now in:** DECAY_TABLE_AND_PDG.md, section 9; `DECAY_FILE_ISSUES_FOR_BELLE2.md`, 2.2.

### P2-P5 run: implementation run of P2-P5 (DONE, 2026-11-18)
- **Context.** Code and outputs for P2 (`nonres_direct`), P3/P4 (`exclude_node`), P5 (`external`).
- **Facts.** `scripts/tools/pdg_match.py` (new actions `nonres_direct`, `external`, loader checks, docstring);
  `Samples/dec/pdg_exceptions.json` 28 → 57 entries (E17-E21); test `test_nonres_external_and_windows_nov18`; tests
  33 (pdg_match) + 15 (decay_table) pass. Outputs: `b_mode_pdg_review.csv` 462 → 531 rows (+ about 70: excluding
  an entry adds `exception_applied` to every feeding line, listed with why = flag, behavior unchanged),
  `b_mode_pdg_nodes.csv` 591 → 576, case file 40 → 17 full + 28 small. A rerun reproduces exactly. 16 lines that
  fed only excluded totals lose `unmeasured` (1 ± 1 → none, c = 1 without σ; left to N1): 1859, 1903, 1977, 1978,
  2011, 4627, 4669-4671, 4682-4685, 5090, 5312, 5355 (share 0). Unchanged by decision: 4216 0.427 ± 0.481, 4217
  0.959, 4218 0.957, 510 2.14, 732, 4293 (1), 4318 0.783 ± 0.328 (c_prod 0.985 → 0.946). BF by class: B⁰ node 3.42
  → 3.31 %, none 10.61 → 10.58 %, nonres 0.11 %, external 0.03 %; B⁺ node 3.38 → 3.35 %, none 10.45 → 10.43 %,
  nonres 0.006 %, external 0.04 %. Yield: ≤ 0.06 points from had_none to had_exact (WC-comb hadB), ≤ 0.03
  elsewhere (`nonres`, `external` count as had_exact).
- **Options.** none.
- **Decision.** As agreed in P2-P5. **Reason.** –
- **Later.** Exceptions 57 → 75 (P6) → 166 (2026-11-26); 16 none lines became 1 ± 1 with N1 (3.3, 2026-11-20).
  Current BF by class: DECAY_TABLE_AND_PDG.md big picture.
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 6.1 (growth line), 11.

### B1-P2-open-charmless: charmless totals that no longer close since P2/P6 (OPEN, recorded 2026-11-18)
- **Context.** Side effect of the `nonres_direct` entries of P2 on charmless totals.
- **Facts.** After P2: S042.80 +9.1σ, S042.81 +8.9σ, S041.282 +6.6σ, S041.284 −6.8σ, S041.160 −4.9σ, S041.24 +2.6σ,
  S042.161 −2.7σ; ≈ 40 charmless exact lines get `node_not_closed`, share 0; review CSV grew by ≈ 70 rows (flag
  `exception_applied`). After P6: S042.161 and S041.160 close; S042.81 +13.5σ.
- **Options.** none.
- **Decision.** Left open (charmless shares are 0 in the samples). **Reason.** No effect on the model.
- **Now in:** DECAY_TABLE_AND_PDG.md, section 13.

### P7: lines with the wrong charm flavor (DONE, 2026-11-19)
- **Context.** Piece-2 follow-up of the 806 finding: are there more lines with wrong-sign net charm?
- **Facts.** A scan of every B line for wrong-sign net charm finds, besides CKM-suppressed b̄ → ūW⁺(→ cs̄) lines (all ≤ 10⁻⁴) and cases already handled (798, G6; 4337/4338), two lines: 806 (2616) B⁰ → D\*⁰π⁺π⁺π⁻π⁻ 2.72·10⁻³, exact to S042.195 (c 1.00 ± 0.18), source CLEO 2002 "B̄⁰ → D\*⁰π⁺π⁺π⁻π⁻"; 1002 (2812) B⁰ → Λ̄ΛD⁰ 1.0·10⁻⁵, exact to S042.457 (c 1.00 ± 0.28), source BaBar 2014 arXiv:1401.5990 "B̄⁰ → D⁰ΛΛ̄". PDG texts lack the bar (like E1, E2), the decay file copied them; right-flavor states not in the B⁰ block. Effect: charge of cascade leptons from the D⁰ (CC/WC on the ℓ side); 0.27 % of B⁰ decays, max share 0.07 %.
- **Options.** (a) veto 806 and 1002 (c = 0, conjugates inherit), rewrite S042.195 and S042.457 to anti-charm; (b) keep c = 1, flag and record; (c) as (a) and report to the Belle II decay-file maintainers.
- **Decision.** Option (c) (user decision). **Reason.** Wrong-sign charm is exactly the composition piece 3 is about; the veto keeps it out of the CC/WC comparison; negligible cost. `docs/DECAY_FILE_ISSUES_FOR_BELLE2.md` created the same day to collect every decay-file problem of pieces 2-3.
- **Later.** Implemented 2026-11-19: exceptions 75 → 79 (register E23: 2 `rewrite`, 2 `veto`); only 806, 1002, 2616, 2812 changed; B⁰ BF by class exact 28.31 → 28.04 %, none 10.58 → 10.86 %; yield: only WC-comb comb ℓ side "had. exact" 4.0 → 3.9 %; new test `test_wrong_flavor_p7`, veto count in `test_real_coverage` 6; 35 + 15 tests pass.
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 5.10 and 6.2 (E23); BBBAR_MODEL.md, section 4.1; DECAY_FILE_ISSUES_FOR_BELLE2.md, sections 1.1-1.2.

### N1: lines with no PDG entry anywhere (OPEN in piece 2; DONE 2026-11-20 as point 3.3)
- **Context.** Piece 2 left `none` lines at c = 1 without σ.
- **Facts.** After P3/P4 16 more lines in this class (list in P3).
- **Options.** Proposed: the `unmeasured` convention, c = 1 ± 1 (refuted R2 finding "limit lines below their
  limit should be unmeasured" belongs here).
- **Decision.** Piece 3, 3.3: every hadronic line without c 1 ± 1; limit lines above their limit limit/2 ±
  limit/2 (`limit_auto`); model classes N₁/N₂. **Reason.** See point 3.3.
- **Now in:** DECAY_TABLE_AND_PDG.md, section 5.11; BBBAR_MODEL.md, section 4.1.

## 4. Unmeasured modes and inclusive constraints (piece 3)

Step B1, piece 3: classes N₁/N₂, r_s, the LHCb-based externals, the generator-truth comparison with inclusive measurements.

### Piece-3 proposal: starting proposal for the unmeasured exclusive lines (PROPOSED 2026-11-18; became 3.1-3.4)
- **Context.** After piece 2 the hadronic exclusive lines without a PDG measurement sat at c = 1 (mostly without σ) while the PYTHIA ≥ 2-charm decays had their own N₂; the open question was how the unmeasured lines enter the model.
- **Facts.** (from `b_mode_pdg_table.csv`, `b_mode_pdg_review.csv`) Unmeasured hadronic exclusive lines: B⁰ 8.2 % (of which `unmeasured` flag 0.3 %), B⁺ 8.0 % (0.2 %); two open-charm (D(\*)D̄(\*)K\*, D_s(\*)D(\*)π(π), D\*\*D_s(\*)) 6.7 / 6.7 %; one open charm 0.7 / 0.5 %; charmonium 0.5 / 0.5 %; no charm 0.3 / 0.2 %. In the samples 14-32 % of the yield ("had. none"), almost all double charm; the largest lines are among the 95 %-yield modes in 34-36 of 72 tables: 4221 B⁺ → D̄⁰D⁺K\*⁰ up to 49 % (small WC-comb table), 4189 D_s⁺D⁻π⁺ 19 %, 4222 12 %, 4191/4196 11 %, 4186 D̄₂\*⁰D_s⁺ 10 %, 669 B⁰ → D⁻D⁺K\*⁰ 8 %. No source in the decay file ("no comment on 1716 of 1729 lines"; re-check 2026-11-19: 1661 of 1733); round values 2.5·10⁻³, 5·10⁻³. They are the exclusive counterpart of PYTHIA ≥ 2 charm (both b → cc̄s).
- **Options.** Four proposal points: (1) one class / one scale factor for unmeasured b → cc̄s, exclusive and PYTHIA (→ 3.1); (2) constrain the class sum, not the lines, by inclusive measurements (BaBar 2011 DD̄KX 3.7 / 4.1 %, D_s X, DD̄X, n_c), plus a shape freedom such as exp(a(n − n̄)) or a DD̄K\* vs D_s Dπ(π) split (→ 3.2); (3) "N1": c = 1 ± 1 for lines kept individually (single charm, charmonium, charmless ≈ 1.5 % of B decays), symmetry where available (→ 3.3); (4) isospin/SU(3) and inclusive-total checks before deciding (→ 3.4 and the facts of 2026-11-19).
- **Decision.** Proposal only; each point became a review point (user and analyst discussed point by point). **Reason.** Otherwise N₂ measures only the PYTHIA part while an equally unknown, larger exclusive part is held fixed.
- **Later.** Numbers re-checked 2026-11-19: confirmed to rounding (B⁰ total 8.1 %, not 8.2 %; B⁺ charmonium 0.6 %, not 0.5 %; "1716 of 1729" not reproduced).
- **Now in:** BBBAR_MODEL.md, sections 4.1 and 4.4; DECAY_TABLE_AND_PDG.md, section 2.2.

### X_sγ-note comparison: how BELLE2-NOTE-PH-2025-051 models the same background (finding, 2026-11-18)
- **Context.** Read for the piece-3 proposal (B → X_sγ with hadronic tagging, MC15rd, v0.4, section 6.3, tables 18-19).
- **Facts.** Method: mode-by-mode correction to the latest measurement or to release-9 decay-file values ("Rel9/Rel6", 100 % uncertainty); non-resonant D(\*)nπ set to 0 (tag-mode notes, their refs. [20, 21]); everything unmatched scaled by one common factor (≈ 1.2) keeping the number of BB̄ events, its normalization free in the signal fit; one nuisance per corrected mode (+1σ template), 79 in all (35 B⁰, 44 B⁺); they checked that the unmatched uncertainty covers the shift to the release-6 model. Agreement where both use a measurement: B⁰ → DD_s0\* 0.142 (ours 0.143), B⁺ → D̄⁰ρ⁺ 0.698 (0.72), D\*⁻a₁⁺ 0.99 (1.01), D̄\*⁰a₁⁺ 0.96 (1.04); their Rel9/Rel6 factors reproduce our rel08 lines (D⁻a₁⁺ 1.786 × 0.6 % = 1.071 % = line 697; D₁⁻π⁺ 9.3 × 0.01 % = 0.093 % = line 736): our MC16 file already has the tag-mode updates. New input: B⁰ → D\*⁻ηπ⁺, B⁺ → D̄⁰ηπ⁺ (BELLE2-PUB-PH-2025-024 v12, provided by the user 2026-11-18); their weights 0.0899 / 0.15 (and 0.0821 D⁻ηπ⁺, 0.161 D̄\*⁰ηπ⁺ at 100 %) correct a PYTHIA rate of ≈ 3·10⁻³; our phase-space lines 732, 733 (2.56·10⁻⁴) and 4269, 4293 (4·10⁻⁴) are explicit.
- **Options.** none (reading; it informed 3.1 and the piece-4 question "c as weights or prior widths").
- **Decision.** Their "unmatched" class with a free normalization = our 3.1 idea; their per-mode nuisances = one answer to the piece-4 question (nominal weights + ±1σ templates). **Reason.** Independent Belle II practice for the same background.
- **Later.** *Correction 2026-11-18:* a first version said our ηπ lines were 6-12 × too high; wrong: with the paper, line 733 is 8 % low (c = 1.09 ± 0.12), 4269 30 % low (c = 1.43 ± 0.13) → P5 (piece 2). The paper also limits D\*\*/D′ → D(\*)η (B⁰ < 3.1·10⁻⁵ vs a naive (4-8)·10⁻⁴ needed for the gap): D(\*)ηℓν (lines 387, 388, 411, 412 at 2.17·10⁻³; 4022, 4023, 4049, 4050 at 2.01·10⁻³) unlikely to fill the SL gap; settled in piece 4, point 4.7. Proposed cheap validation (unmeasured-class uncertainty covers the change to the release-6 file) not done.
- **Now in:** DECAY_TABLE_AND_PDG.md, section 9 (X_sγ note) and 5.6 (P5); BBBAR_MODEL.md, section 9 (idea, not done); REFERENCES.md.

### Piece-3 facts audit: unmeasured lines, PYTHIA quark content, inclusive measurements vs decay file (finding, 2026-11-19)
- **Context.** Three independent checks (shares from the current tables; the decay file's own inclusive rates; inclusive measurements from PDG 2026 and papers) plus an adversarial cross-check that recomputed the key numbers; scripts in the session scratchpad, no repository change.
- **Facts.** Unmeasured lines: 59 double-charm lines, none with a comment (headers only "b → c (sc̄) → D D_s X Sum = 10 %", "D D̄ K X Sum = 8 %"); round values: 12 lines at 2.5·10⁻³, 4 at 5·10⁻³, 6 at 5·10⁻⁴. Largest shares (max over 72 tables, n_top95): 4221 49.1 % (36; a 7-candidate table; in tables ≥ 500 candidates max 11.5 %), 4189 18.9 % (35; 12.1 %), 4222 12.0 % (34), 4191/4196 11.1/11.3 %, 4186 9.6 %, 669 8.1 %; "had. none" is 93-97 % double charm in every table. PYTHIA (quark level): like for like b → cc̄s incl. charmonium, unmeasured exclusive 7.24 vs PYTHIA 7.19 % (B⁰), 7.30 vs 6.71 % (B⁺): about equal. Inclusive measurements collected: D_s X 10.6 ± 0.6 % (S = 1.7; Belle 2023 11.28 ± 0.43); BaBar 2007 per flavor D_s⁺/D_s⁻, upper-vertex D⁰, D⁺, wrong-sign D 10.4 ± 1.9 / 11.1 ± 0.9, N(c) 24.6 ± 3.1 / 23.4 +2.2 −1.8, n_c 1.19 / 1.20 ± 0.06, Λ̄_c X, Λ_c⁺ X; BaBar 2011 22 D(\*)D̄(\*)K modes 3.68 ± 0.26 / 4.05 ± 0.30 %; ALEPH 1998 D(\*)D̄(\*)K X 7.1 +2.7 −1.7 % (S049.51, at the Z, paper not read); CLEO 1998 b → cc̄s′ 22 ± 4 % (S049.31, derived); J/ψ X 1.094 ± 0.032, ψ(2S) 0.307, χ_c1 0.355 (with feed-down; corrected 2026-11-20, the direct value 0.309 had been given), χ_c1 direct 0.309, χ_c2 0.100 %. Decay file vs measurement: D_s X exclusive alone 12.07 % (9.80 after c) before any PYTHIA D_s; B⁺ D_s⁺ X 3.2σ high raw, 1.4σ after c; wrong-sign D exclusive 7.19 (B⁰, 0.27 of it line 806) / 7.43 % (B⁺ 4σ low without PYTHIA); N(c) 28.8 / 28.6 (+1.4σ, +2.4σ; on B⁺ the excess equals the PYTHIA c lines); correlated c̄X 96.9 / 97.3 vs 95 ± 5 / 97 ± 4; n_c 1.257 / 1.259 (+1σ); 22-mode sum 3.836 [3.662 after c] / 4.292 [4.062]: closes after piece 2; b → cc̄s′ ≈ 28.5 (+1.8σ); J/ψ X exclusive 0.88 (average) short unless PYTHIA forms charmonium; Λ̄_c/Λ_c must come from PYTHIA.
- **Options.** none (facts).
- **Decision.** Reading adopted for 3.1/3.2: upper-vertex charm is **wrongly composed, not uniformly too large** (too much D_s, too little non-strange D); a single scale cannot fix it; the 22-mode sum constrains only measured lines. PYTHIA hadron content needed for the priors → generator truth from official MC16rd mdst (done 2026-11-20). **Reason.** Basis of r_s.
- **Now in:** BBBAR_MODEL.md, sections 4.4 and 6.2; DECAY_TABLE_AND_PDG.md, section 9 (22-mode sum).

### Piece-3 abnormal: abnormal findings of piece 3 (finding, 2026-11-19)
- **Context.** Side findings of the 2026-11-19 facts audit.
- **Facts.** (1) Line 806 B⁰ → D\*⁰π⁺π⁺π⁻π⁻ (2.72·10⁻³; conjugate 2616) has the wrong charm flavor; matched exact to S042.195 (c = 1.00 ± 0.18), source CLEO 2002 (EDWARDS 2002) titled "B̄⁰ → D\*⁰π⁺π⁺π⁻π⁻"; no flag caught it; 0.27 % of B⁰ decays; max share 0.07 % (n_top95 = 5) → P7. (2) Stale PYTHIA headers: "Lam_c X / Sigma_c X 4.0 %" above diquark lines summing to 3.21 / 2.99 %; "Xi_c X 2.5 %" above 0.87 / 0.82 %. (3) PDG ⟨n_c⟩ (S049S24 = 1.10 ± 0.05) is CLEO 1997 with old D_s and Λ_c BFs; BaBar 2007's n_c is listed only as B → c/c̄ X (S042.300, S041.390). (4) B⁺ lines 4337 (D⁺K̄⁰), 4338 (D\*⁺K̄⁰) wrong strangeness (PDG D⁺K⁰), already flagged in piece 2, BF ~10⁻⁵.
- **Options.** none (findings).
- **Decision.** (1) became P7; (2), (4) reported to Belle II; (3) use BaBar 2007 n_c, not S049S24. **Reason.** S049S24 rests on outdated D_s/Λ_c normalizations.
- **Later.** 4337 got c = 0.091 ± 0.091 by `limit_auto` (3.3).
- **Now in:** DECAY_TABLE_AND_PDG.md, section 5.10; DECAY_FILE_ISSUES_FOR_BELLE2.md, items 1.4 and the stale-comments item.

### 3.1: class structure of the unmeasured b → cc̄s decays (AGREED, 2026-11-19)
- **Context.** Proposal point 1: should unmeasured exclusive b → cc̄s lines and PYTHIA ≥ 2-charm decays share one class and scale factor, given that the decay file's upper-vertex charm is wrongly composed (too much D_s, too little D)?
- **Facts.** User question: is there separation power / a control sample for D_s vs DD̄ content? Raw MC, 12 files, e + μ (D_s class / DD̄ class, % of table yield; ratio): CC-comb comb D side 6.6 / 20.9 (0.32); SR comb D side 5.5 / 25.3 (0.22); WC-comb comb D side 10.0 / 13.6 (0.73); comb ℓ side CC-comb / SR / WC-comb 4.7 / 4.3 / 2.9 vs 6.1 / 6.3 / 4.0 (0.76 / 0.68 / 0.73); hadB CC-comb / SR 18.2 / 15.9 vs 36.6 / 28.4 (0.50 / 0.56); WC-comb hadB not checked. PYTHIA ≥ 2 charm seldom has a D_s among the B daughters (1-2 % of the yield vs 3-23 % without). D side, ℓ side and hadB are not separate data samples; CC-comb vs WC-comb are (0.32 vs 0.73), because the DD̄ class gives upper-vertex D⁺ that pair with the other B's primary lepton into CC, while in the D_s class the D⁺ is lower-vertex. Kinematic separation unknown (Fisher matrix, design topic 5); the baseline tuning showed free class weights without separation trade off to their limits. Cost of not separating (truth D_s × 0.8, DD̄ × 1.2, one factor fitted in CC-comb): SR misses ≈ −0.8 % of comb D-side yield, +0.5 % of hadB.
- **Options.** (a) one class, one free N₂, composition from MC (error in the transfer term); (b) two content classes across generators (D_s / DD̄), each free: needs separation power not shown; (c) keep the generator split (unmeasured exclusive c = 1 ± 1, N₂ PYTHIA only); (d) as (b) with D(\*)D̄(\*)K\* split off; (e, revised) one free N₂ for all unmeasured b → cc̄s plus one constrained composition parameter (D_s-class fraction), prior from inclusive data.
- **Decision.** Option (e) (user decision after discussion). **Reason.** Keeps the proposal's point (exclusive and PYTHIA b → cc̄s equally unmeasured, one normalization), makes the known composition problem an explicit, priced uncertainty, and leaves sensitivity to the Fisher matrix instead of assuming it. Prior → 3.2.
- **Later.** The composition parameter became r_s (weight N₂·r_s on the D_s class); D_s class re-scoped by 3.4 (D\*\*D_s and three-body D_s Dπ left); class membership coded in M1/M2 (2026-11-30).
- **Now in:** BBBAR_MODEL.md, sections 4.1 and 6.5.

### 3.2: priors for N₂ and r_s (AGREED, 2026-11-19 to 2026-11-20; prior revised 2026-11-20 after 3.4)
- **Context.** Proposal point 2 / option (e) of 3.1 needs a prior for N₂ and the D_s-class scale r_s from inclusive measurements.
- **Facts.** Equations per flavor (BaBar 2007 upper-vertex rates): D_s⁺X = M_s + N₂ r_s (U_s + f_s P); (D⁰+D⁺)X = M_d + N₂ (U_d + f_d P); Λ_c⁺X = N₂ f_Λ P; f_s + f_d + f_Λ + f_ψ = 1; P = PYTHIA lines with an upper-vertex c (8.16 / 7.43 %). Inputs 2026-11-19 (%): B⁰ M_s 5.68, U_s 3.97, M_d 3.83 (806 removed), U_d 2.89; B⁺ 5.78, 3.96, 4.28, 2.91; f_ψ 0.04-0.12 (J/ψ deficit of exclusive lines); f_Λ from Λ_c⁺X (B⁺ 2.1 +0.9 −0.6; B⁰ 1.6 ± 0.9 paper). First scan in f_s (`scripts/mc_truth/p32_prior_scan.py`; median [68 %]): f_s = 0.0 → B⁰ N₂ 0.79 [0.59, 0.99], r_s 1.50 [0.86, 2.38]; B⁺ 0.92 [0.81, 1.05], 0.58 [0.22, 0.98]; f_s = 0.2 → B⁰ 0.93, 0.89; B⁺ 1.09, 0.36; f_s = 0.4 → B⁰ 1.15, 0.56; B⁺ 1.33, 0.23. N₂ ±15 % for given f_s but moves 40 % over f_s; r_s depends even more; B⁰ and B⁺ disagree (BaBar D_s⁺X 10.3 vs 7.9 %, file nearly equal); B⁺ r_s < 1 for any f_s → need PYTHIA fractions from generator truth (script `b_decay_truth_basf2.py` written 2026-11-19, run by the user 2026-11-20). Generator truth (2026-11-20): f per upper-vertex c, B⁰/B⁺: D_s 0.201/0.203, D⁰+D⁺ 0.685/0.672, Λ_c 0.012/0.011, Ξ_c+Ω_c 0.001, charmonium 0.101/0.114. First fit (five measurements: BaBar 2007 D_s⁺X and (D⁰+D⁺)X per flavor, Belle 2023 D_s X; piece-2 c, other classes fixed): N₂ = 0.94 [0.82, 1.06], r_s = 0.83 [0.71, 0.98], ρ −0.82, χ² 2.3/3. Leave one out: N₂ 0.85-0.96, r_s 0.61-0.91 (without Belle 0.61). Robustness (independent check): N₂ moves ≤ 0.08 (Υ(4S) weights, N₁ 0.8-1.2, D⁰/D⁺ separately, correlations); r_s 0.79 with BaBar's correlated D_s normalization (B(D_s → φπ)), 0.72 with modern D_s normalization or with the PDG average, 0.61 BaBar alone. Definition note: D_s class tests for a D_s-family meson among the daughters regardless of vertex; 0.16 % of B decays (PYTHIA lower-vertex D_s⁻ from ss̄ popping) in it without an upper-vertex D_s.
- **Options.** (a) correlated Gaussian N₂ = 0.94 ± 0.12, r_s = 0.80 ± 0.15, ρ −0.8; (b) the same, uncorrelated; (c) centered at the MC (N₂ = 1 ± 0.15, r_s = 1 ± 0.25). D_s-class alternative: "upper-vertex D_s" definition.
- **Decision.** Option (a) (user decision, 2026-11-20); D_s-class definition of 3.1 kept. **Reason.** The correlation is physical (D_s rates fix N₂·r_s, D rate fixes N₂) and well determined; the widened r_s covers D_s-normalization and Belle-vs-BaBar spread; the 0.16 % lower-vertex-only D_s is small and the ntuple truth classifies it the same way.
- **Later.** Superseded the same day after 3.4 (D\*\*D_s and three-body D_s Dπ lines measured; MC with N₂ = r_s = 1: D_s X 11.00 % average, D_s⁺X 9.62 / 9.65 %, wrong-sign D 11.48 / 11.37 %; D_s class 3.00 / 2.85 % of B decays). Refit: Belle input N₂ 0.93 ± 0.13, r_s 1.13 ± 0.21, ρ −0.75, χ² 2.1/3; PDG average 0.94 ± 0.13, 0.90 ± 0.22, −0.58, 1.5/3; PDG with scale factor 0.94 ± 0.13, 0.87 ± 0.29, −0.44; BaBar only 0.94 ± 0.13, 0.75 ± 0.45, −0.30, 1.3/2. **New prior (user decision): N₂ = 0.93 ± 0.13, r_s = 1.00 ± 0.25, ρ = −0.6.** Reason: N₂ stable; r_s now scales only D_s Dππ lines and PYTHIA D_s and depends on the D_s X input (0.75-1.13), which the width covers. The D₁D_s revision (0.399 → 0.429, same day) moves ≈ 0.02 % upper-vertex D_s, prior stands. Starting values: piece 4, point 4.1. r_s anti-correlation with the LHCb externals: M5.3 (2026-12-02).
- **Now in:** BBBAR_MODEL.md, section 6.5 (and 6.2 evidence).

### Generator truth: generator truth of the MC16rd generic samples (finding, 2026-11-20)
- **Context.** Needed for the 3.2 priors (PYTHIA hadron content is not in the decay file and the selected-candidate tables are biased).
- **Facts.** One official MC16rd file each of mixed and charged generic MC (exp 18; 259,945 / 204,379 events; 519,890 B⁰, 408,758 B⁺ decays), run by the user through `scripts/mc_truth/b_decay_truth_basf2.py` (light-2609-luna); analysis `truth_analysis.py`, summary `csv_output/truth_b_decays_summary.csv`. Exclusive = daughter set (PHOTOS photons removed) listed for the B's own flavor, exact thanks to the Belle II EvtGen double-counting patch; exclusive fraction 51.65 % (file 51.68 %) B⁰, 56.59 % (56.66 %) B⁺; every mode at its BF (χ² = 910 / 789 modes; largest pulls K\*S/K\*L CP lines 2316, 2334 whose K\* flavor is conjugated with the B: ≈ 70 decays, 0.013 % of B⁰, classified PYTHIA, no open charm); no decay on a zero-BF line; same-flavor fraction of B⁰ pairs 0.190 (χ_d ≈ 0.186) → stored B = flavor at decay. Classes (B⁰/B⁺): measured exclusive 40.23 / 45.24; unmeasured exclusive ≥ 2 charm 6.69 / 6.63; PYTHIA ≥ 2 charm 5.80 / 5.11; D_s class 5.45 / 5.32 (unmeasured 3.94 / 3.93, PYTHIA 1.51 / 1.39). PYTHIA upper-vertex charm present in 6.97 / 6.26 % (quark level 8.16 / 7.43 %). MC vs measurement (piece-2 c): D_s⁺X 11.08 / 11.04 (+0.4 / +2.2σ); D_s X avg 12.4 vs Belle 11.28 (+2.6σ); D⁰+D⁺ upper 11.48 / 11.37 (+0.6 / +0.3); D⁺ upper 3.27 / 3.49 (+0.9 / +2.0); B⁰ D⁻X lower 45.7 vs 36.9 ± 3.3 (+2.7); B⁰ D̄⁰X 39.9 vs 47.4 ± 2.8 (−2.7); D± X avg 29.8 vs 23.3 ± 1.2 (+5.4) / BaBar sum 25.4 ± 1.8 (+2.4); D⁰X 67.5 (stale, see MM2; 67.1 with f₀₀ = 0.4861) vs 66.63 ± 1.77; Λ_c⁺ upper 0.086 / 0.069 (−1.7 / −3.4); J/ψ X 1.08 (−0.4); ψ(2S)/χ_c1/χ_c2 0.24/0.23/0.06 (−3.2/−4.6/−2.5); n_c 1.18. Independent check: a reimplementation reproduced every number; code review found one bug (unmeasured exclusive lines given weight 1, undoing the P7 vetoes and the half_limit of 4319), fixed before the numbers above.
- **Options.** none (facts).
- **Decision.** Use as the truth input of 3.2, 3.5, 3.6 and the model norms. **Reason.** Only source of PYTHIA hadron content without new generation.
- **Later.** Summary CSV refreshed 2026-11-28 with current c (its "piece-2 c" column no longer reproduces the 2026-11-20 table; see mismatch tracing). D± X: 23.3 ± 1.2 is the PDG average S049.116 (CLEO 1997 alone 23.2 ± 1.3), see MM1. MC D± X 29.8 vs 29.7 and D⁰ X 67.5 vs 67.2: different Υ(4S) weights (f₀₀ = 0.4861 vs f₊₋ = 0.516), both
  with piece-2 c; 67.5 not reproducible; current 29.8 / 67.1 (MM2).
- **Now in:** BBBAR_MODEL.md, sections 6.2 and 7.

### 3.3: lines kept individually ("N1") and final class definitions (DONE, 2026-11-20)
- **Context.** Proposal point 3 and the "N1" item piece 2 left open (uncertainty of lines with no PDG entry; piece 2 proposed `unmeasured` c = 1 ± 1); also where charmonium, ψ(3770), single charm and charmless go.
- **Facts.** Unmeasured hadronic lines outside N₂ (after piece 2 and P7; B⁰ / B⁺ BF, lines, largest yield share): single charm (D\*\*ρ, D⁽\*⁾ηπ, ...) 0.81 / 0.90 %, 45 / 75, 0.80 % (WC-comb comb D side); charmonium 0.57 / 0.62 %, 44 / 38, 1.56 % (CC-comb hadB), of which ψ(3770)K(\*)(π) (597-607; 4163-4169) 0.13 / 0.17 %, 7 / 7, most of the charmonium yield; charmless 0.29 / 0.25 %, 902 / 743, 0.01 %. Conventions were mixed: most class none at c = 1 without σ; `unmeasured` 1 ± 1; limit lines c = 1 (or limit/2 ± limit/2 by exception, E12); 16 lines lost their 1 ± 1 when P3/P4 excluded their totals. ψ(3770) → DD̄ 93 % in the file (D⁰D̄⁰ 0.52, D⁺D⁻ 0.41): double open charm in practice; up to 0.31 % each (CC-comb hadB). Largest single-charm lines: 4317 B⁺ → D̄₀\*⁰ρ⁺ 1.66·10⁻³ 0.19 %; 4319 D̄₁⁰ρ⁺ half_limit c = 0.19, 0.17 %; 4315 D̄₂\*⁰ρ⁺ limit 0.15 %; 740 B⁰ → D₁⁻ρ⁺ 0.12 % (the "2 × D\*\*π" prediction of the tag-mode notes).
- **Options.** (a) per line c = 1 ± 1, uncorrelated, symmetry where available, limit lines above their limit limit/2 ± limit/2; (b) by physics as in 3.1: ψ(3770) lines to N₂, unmeasured single-charm exclusive lines to N₁, rest 1 ± 1 per line; (c) one common nuisance for all individually kept lines. User's definition (2026-11-20): N₂ = two open-charm hadrons or charmonium above threshold (ψ(3770) and heavier), N₁ = anything else with charm; differs from (b) only for charmonium below threshold (η_c, J/ψ, χ_c, h_c, η_c(2S), ψ(2S)), ≈ 0.45 % of B decays without open charm; only ψ(3770) (3.774 GeV, 18 lines) and ψ(4160) (one measured B⁺ line) are above the DD̄ threshold (3.730 GeV).
- **Decision.** Option (b) with classes by quark process (user decision, agreed variant of the user's definition): N₂ = unmeasured exclusive and PYTHIA decays with a cc̄ pair (two open-charm hadrons or charmonium of any mass); N₁ = single charm quark; measured lines keep c; charmless unmeasured 1 ± 1 per line, PYTHIA charmless weight 1; every hadronic line without c gets 1 ± 1; a limit line above its own limit limit/2 ± limit/2 (`limit_auto`). **Reason.** Same physics and same lack of measurement → same parameter; N₂ = unmeasured b → cc̄s and N₁ = unmeasured b → c + light quarks are what the 3.2 inclusive priors constrain; the quark-process rule keeps below-threshold charmonium with the PYTHIA lines that make N₂'s open charm (≈ 10 % of their upper-vertex charm ends in charmonium).
- **Later.** Implemented 2026-11-20 in `scripts/tools/pdg_match.py` (end of node pass; anti-B rows without a conjugate get the same): σ added on 3659 rows (1829 B⁰/B⁺), no c changed by it; c changed on 17 rows by `limit_auto`: 523-526 η_c(2S)K\*⁰ 0.295 (max share 0.015 %), 4337 D⁺K̄⁰ 0.091 (5880: 0.034 %), 1659 K′\*⁺π⁻ 0.473, 2090 J/ψD̄⁰ 0.096, 1181/1811/915/4573 0.39/0.23/0.40/0.17; no node closure moved; new test `test_n1_convention_33`, toy test of a limit line updated; 36 + 15 pass. Model-level membership coded in M1/M2. The charmonium-only decays stay in N₂ although the prior was fitted to ≥ 2 open charm (M1-c).
- **Now in:** BBBAR_MODEL.md, sections 4.1 and 6.3; DECAY_TABLE_AND_PDG.md, sections 5.9 and 5.11.

### 3.3-charmless: charmless decays in the model (AGREED, 2026-11-20)
- **Context.** User question during 3.3: do charmless B decays need their own parameter?
- **Facts.** Yield shares (all 12 sample files, e and μ, run1 + run2): measured charmless exclusive ≤ 0.003 %, unmeasured ≤ 0.013 %, PYTHIA charmless 0.09-0.16 % (comb, both sides) and ≤ 0.02 % (hadB); ≤ 0.17 % in any table. Our events need a D⁺, so a charmless B enters only as the other B. Generator: PYTHIA charmless 1.53 / 1.42 %, unmeasured exclusive 0.29 / 0.25 %.
- **Options.** none, user question; fallback considered: one loose normalization (e.g. ±50 %) on the charmless class if the Fisher matrix shows it matters.
- **Decision.** No parameter of their own: measured lines keep c, unmeasured c = 1 ± 1 per line, PYTHIA charmless weight 1 under the common slope a. **Reason.** ≤ 0.17 % of any table.
- **Now in:** BBBAR_MODEL.md, section 4.1 (Charmless).

### 3.4: the large unmeasured double-charm lines (DONE, 2026-11-20)
- **Context.** Proposal point 4: check the four large double-charm families (symmetry, measurements) before they enter N₂; they carry up to 19 % of a table's yield at c = 1 ± 1.
- **Facts.** One checker per family plus an adversarial cross-check (BFs, PDG values, shares, LHCb ratios, fit fractions, arithmetic, papers). **D\*\*D_s(\*)** (623-628; 4182-4187; 1.36 %): only PDG entry CLEO 2000 (S041.264, B⁺ → D_s(\*)⁺D̄\*\*⁰ = 2.73 ± 1.15 %, old B(D_s → φπ), assumed D\*\* composition); LHCb arXiv:2405.00098 (JHEP 08 (2024) 165, not in PDG): B(B⁺ → D\*⁻D_s⁺π⁺)/B(B⁰ → D\*⁻D_s⁺) = 0.173 ± 0.012, D_s\*/D_s 1.32 ± 0.16, fit fractions D₁(2420) 74.8, D₁(2430) 14.7, D₂\* 11.7 %; with S042.49 (8.17 ± 0.80)·10⁻³ → (1.41 ± 0.17)·10⁻³; per-line c: D₂\*D_s 0.15 ± 0.03 (share 9.6 %), D₂\*D_s\* 0.20 ± 0.08, D₁D_s 2.2 ± 0.4, D₁D_s\* 1.5 ± 0.5, D₁′D_s 0.52 ± 0.25, D₁′D_s\* 0.34 ± 0.18; family c ≈ 0.6 ± 0.1; hierarchy inverted (file D₁′:D₁:D₂\* ≈ 1:2:7, CLEO-like); D₂\* → D⁻π⁺ is the family's main direct D⁺ source. **Three-body D_s(\*)Dπ** (629-632; 4189-4192; 1.10 %): no PDG; LHCb amplitude analyses (arXiv:2212.02717, PRD 108 012017; 2212.02716) give fit fractions only (D₂\* 22 %, virtual D\* 15 %, Dπ S-wave 40-53 %), bridged through D₂\* (B(D₂\* → Dπ)/B(D\*π) = 1.50 of the file; PDG BaBar 2010 1.47 ± 0.16, M254R3): B(B⁺ → D⁻D_s⁺π⁺) = (1.11 ± 0.24)·10⁻³ total, (0.80 ± 0.19)·10⁻³ without D₂\*; file 3.6·10⁻³ on 4189 alone; c ≈ 0.20-0.22 ± 0.05, D_s\* lines 0.18-0.20 ± 0.10 (D_s\*/D_s = 0.9 ± 0.4); phase-space shape also wrong. **D_s(\*)Dππ** (633-638; 4193-4198; 1.48 %; shares 4196 11.3, 4193 10.7 %): no measurement (LHCb arXiv:2411.03399 only in the D_s1(2460) window); B⁰/B⁺ isospin mirror broken in the file (B⁰ D_s⁺D⁻π⁰π⁰ 2.2 vs B⁺ D_s⁺D̄⁰π⁰π⁰ 0.8·10⁻³; B⁰ D_s⁺D̄⁰π⁻π⁰ 2.2 vs B⁺ D_s⁺D⁻π⁺π⁰ 3.3·10⁻³), moving yield to B⁺ lines with a charged D. **D(\*)D̄(\*)K\*** (664-677; 4221-4234; 2.75 %): no PDG value or limit; unpublished LHCb thesis (H. Bernstein, Syracuse 2022, INSPIRE 2649734) with 11 D(\*)D̄(\*)K⁺π⁻ BFs, not readable; symmetry estimate B(K\* line) = R × B(K mode) × phase-space factor, R = 0.8 ± 0.4 (judgement): family 2.1 ± 1.1 % (B⁰), 2.3 ± 1.2 % (B⁺), c ≈ 0.8 ± 0.4; file's 1:1:1:2 pattern not supported (DD lines c ≈ 0.3-0.4: 669 0.28, 4221 0.40; D\*D 0.5-1.6); line 674 (D⁰D̄⁰K\*⁰, 5·10⁻⁴) at the bound of S042.609 (LHCb arXiv:2007.04280, 3.51 ± 0.47·10⁻⁴), MC total of that final state ≈ 10·10⁻⁴ (PYTHIA alone 5.2·10⁻⁴), ≈ 3 × measured; inclusive wrong-sign D cannot separate DD̄K\* from PYTHIA. Consequence for 3.2: with LHCb c on D\*\*D_s and three-body lines, MC D_s X 12.4 → 11.0 % (Belle 11.28 ± 0.43); remaining D_s class needs ≈ 1.1 ± 0.2 (Belle) or ≈ 0.85 (PDG average).
- **Options.** (a) LHCb measurements for D\*\*D_s and three-body D_s Dπ (out of N₂, `external` c); D(\*)D̄(\*)K\* and D_s Dππ stay in N₂; refit 3.2 prior; (b) keep all four families in N₂; (c) as (a) and rescale D(\*)D̄(\*)K\* to the symmetry estimates.
- **Decision.** Option (a) (user decision); D(\*)D̄(\*)K\* stays in N₂ with a composition nuisance (piece 4) and S042.609 as a closure check incl. PYTHIA; D_s Dππ stays in N₂·r_s. **Reason.** These are measurements, the lines carry up to 19 % of the yield, and they explain most of the D_s excess; (c) rejected because the symmetry estimate's absolute level is a judgement (R).
- **Later.** Implemented 2026-11-20: 20 `external` entries (exceptions 79 → 99, derivation in `reason`), B⁰ by isospin (÷ 1.076); extra error 40 % on the four D₁(2420) lines (unmeasured D₁ → Dππ) and 30 % on the eight three-body lines (bridge). First values (B⁰ / B⁺): 623 0.48 ± 0.23 / 4182 0.52 ± 0.25; 624 0.32 ± 0.17 / 0.34 ± 0.18; 625 2.05 ± 0.89 / 2.21 ± 0.95; 626 1.38 ± 0.74 / 1.46 ± 0.80; 627 0.136 ± 0.029 / 0.148 ± 0.029; 628 0.19 ± 0.07 / 0.21 ± 0.08; 630/629 0.20/0.21 ± 0.08 / 4189/4190 0.22 ± 0.09/0.22 ± 0.08; 632/631 0.18 ± 0.11 / 4191/4192 0.20 ± 0.11/0.20 ± 0.12. BF by class: measured_external 0.03 → 2.49 %; none 10.86 → 8.40 % (B⁰), 10.43 → 7.98 % (B⁺); "had. none" falls 1.9-8.8 points per table (SR hadB 25.5 → 16.8 %); new test `test_lhcb_ds_lines_34`, coverage bound on class none 7 %; 37 + 15 pass. Same day: D₁ lines revised (entry 3.4-D₁ below); 3.2 prior refit (entry 3.2). 2026-11-25 (piece 4, 4.2): non-D₂\* fraction 0.72 → 0.778, three-body c × 1.081 (without D₂\* 1.115 × 0.778 = 0.87·10⁻³). D(\*)D̄(\*)K\* composition → θ = −0.35 ± 0.35 (4.4).
- **Now in:** DECAY_TABLE_AND_PDG.md, section 8; BBBAR_MODEL.md, sections 4.4, 6.5, 6.6, 9.

### 3.4-caveats: D₁ only through D\*π; three-body lines from fit fractions (user question, 2026-11-20)
- **Context.** User asked about the two weak points of the 3.4 externals.
- **Facts.** (1) LHCb measures B → D₁(2420)D_s only through D₁ → D\*π; the line c divides by the file's B(D₁ → D\*⁺π⁻) = 0.399 (file: D\*π 60 %, Dππ 40 %; PDG has no absolute D₁ BFs). (2) Three-body lines rest on fit fractions only (arXiv:2212.02717), bridged to the absolute D\*⁻D_s⁺π⁺ rate through D₂\* with B(D₂\* → Dπ)/B(D\*π) = 1.50 (file), confirmed by PDG (BaBar 2010 1.47 ± 0.16; M254R3); D₂\* fraction stable (22.1 / 22.2 / 22.4 % across models); MC D_s X after the change 11.0 % agrees with Belle 11.28 ± 0.43.
- **Options.** none, user question.
- **Decision.** Keep the 30 % bridge error until an absolute B⁺ → D⁻D_s⁺π⁺ measurement exists; measure D₁ → Dππ/D\*π (next entry). **Reason.** Remaining uncertainty is the model dependence of the fit fractions.
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 8.1 and 8.2 (error model); BBBAR_MODEL.md, section 10 (absolute B⁺ → D⁻D_s⁺π⁺ as a possible improvement).

### 3.4-D₁: D₁ → Dππ / D\*π measured; D₁(2420)D_s externals revised (DONE, 2026-11-20)
- **Context.** Caveat (1) of 3.4: the four D₁(2420)D_s externals carried an extra 40 % for the unmeasured D₁ → Dππ.
- **Facts.** Same-paper ratios Dππ/D\*π relative to the file's D⁰π⁺π⁻/D\*⁺π⁻ = 0.430: Belle 2023 (arXiv:2211.09833, PRD 107 092003) B⁺ → D̄₁⁰ℓν 1.05 / 2.49·10⁻³ → 0.42 ± 0.07 (0.98 ± 0.17 of file); Belle 2023 B⁰ → D₁⁻ℓν 1.02 / 3.06 → 0.33 ± 0.08 (0.77 ± 0.19); LHCb 2011 (arXiv:1109.6831, PRD 84 092001) B⁺ → D̄₁⁰π⁺ 4.0 % / (9.3 %/0.677) → 0.29 ± 0.09 (0.68 ± 0.20); mean 0.83 ± 0.11 (χ² 1.5/2). PDG product averages agree (0.83, 0.86, 0.61 for lines 368, 4000, 4318). With the file's isospin pattern: B(D₁ → D\*⁺π⁻) = 0.429 ± 0.019 (file 0.399); c of a line measured through D\*π scales by 0.932 ± 0.042.
- **Options.** (a) divide by 0.429 with a 10 % extra error (fraction and unmeasured isospin pattern of D₁ → Dππ) instead of 40 %; (b) keep 0.399 and 40 % (implicit alternative).
- **Decision.** Option (a) (user decision): 625 2.05 ± 0.89 → 1.91 ± 0.38; 626 1.38 ± 0.74 → 1.28 ± 0.48; 4184 2.21 ± 0.95 → 2.06 ± 0.39; 4185 1.46 ± 0.80 → 1.36 ± 0.52 (conjugates follow); bridge 30 % kept. **Reason.** Measured ratio replaces an unmeasured guess. Tests: expected c of 4184 updated; 37 + 15 pass. Effect on 3.2: ≈ 0.02 % upper-vertex D_s, prior stands.
- **Later.** Opened point 3.7 (the D₁ table itself, for D₁ℓν, D₁π). The same ratio defines the `sub_decay` / k_d1 weights (4.5).
- **Now in:** DECAY_TABLE_AND_PDG.md, section 8.3; BBBAR_MODEL.md, section 6.8.

### 3.5: D⁺/D⁰ composition of the MC, D± over-produced (AGREED, 2026-11-20)
- **Context.** New finding of the generator-truth study: D± is over-produced, outside N₂ and r_s; our analysis reconstructs D⁺.
- **Facts.** (generator truth, piece-2 c; scratch scripts p35.py, p35b.py, logic as `truth_analysis.py`) Excess in the B⁰ lower vertex: D⁻X 45.7 vs 36.9 ± 3.3 (BaBar 2007), D̄⁰X 39.9 vs 47.4 ± 2.8, sum right (85.7 vs 84.3); B⁺ lower-vertex D⁻ slightly low (8.2 vs 9.9 ± 1.2), D̄⁰ right (77.2 vs 79 ± 4). Source of B⁰ lower-vertex D⁻ (% of B⁰ decays): PYTHIA 23.2 (first-generation D⁻ 18.3, D\*⁻ 4.9), measured exclusive 18.1 (D⁻ 10.6, D\*⁻ 6.7, D\*\*⁻ 0.8), unmeasured exclusive 4.3. PYTHIA single charm (≈ 35 / 31 % of B decays) has **no D\*\*** (the "Control of L=1 mesons" PARJ(14)-(17) = 0.05 lines 291-295 are "commented out by NB/WP", also in light-2609-luna) and V/(P+V) = 0.455 / 0.458; without D\*\* the lower-vertex charm keeps the spectator's isospin (a D\*\*⁻ would go to D̄⁽\*⁾⁰π⁻ in 2/3): direction of both deviations. Inclusive D\* (avg, MC vs PDG S049.111 / S049.35, old CLEO/ARGUS): D\*± X 25.7 vs 22.5 ± 1.5; D\*⁰ X 27.3 vs 26.0 ± 2.7. Yield: PYTHIA single charm with first-generation D± = comb D side SR 30.2 %, CC-comb 33.5 %, WC-comb 39.6 %; comb ℓ side (CC) 14-15 %; hadB (CC) 1.7-4.1 %; WC-comb hadB 41 %. A simple charge-exchange fraction ε needs 0.38 ± 0.14 (B⁰) and 0.08 ± 0.06 (B⁺): ≈ 2σ apart, so the mechanism explains the direction, not the full B⁰ size. Literature check (user question: newer than BaBar 2007?): per flavor BaBar 2007 (PRD 75 072002, 231·10⁶ BB̄, hadronic tag) is still the only measurement (supersedes BaBar 2004 hep-ex/0408113; PDG does not rescale to current D BFs); B average D⁰X has Belle 2023 (arXiv:2305.10098, 66.63 ± 1.77 %) besides CLEO 1997; D±X only CLEO 1997 and older (CLEO 1992, ARGUS 1991); D\*X only CLEO 1997 / ARGUS; Belle 2024 (arXiv:2411.14032, B_s → DX with hadronic tag, 571 fb⁻¹ Υ(4S)) measured B⁺/B⁰ → D_s, D⁰, D⁺ X as a check, numbers unpublished ("good agreement"); no Belle II measurement. BaBar D⁰+D̄⁰ average ≈ 71.6 ± 2.6 % is 1.6σ above Belle 2023 (MC 67.2 % agrees with Belle), so part of BaBar's high B⁰ → D̄⁰X may be BaBar's; the D± side (MC 29.7 vs BaBar ≈ 25.4 ± 1.8 and CLEO 23.2) points the same way in two experiments (values of 2026-11-20; current: PDG avg 23.3 ± 1.2, MC 29.8 / 67.1 with f₀₀ = 0.4861, see MM1, MM2).
- **Options.** (a) a constrained isospin parameter for PYTHIA single-charm decays, prior from BaBar 2007 per flavor; (b) no new parameter (N₁, slope a, transfer term); (c) (a) plus a report to Belle II that PYTHIA's generic B decays contain no D\*\*.
- **Decision.** Option (c) (user decision); definition and width in piece 4. **Reason.** Affected decays are 30-40 % of the comb D-side yield and the parameter acts directly on the D⁺ yield; the prior must be wide (one per-flavor measurement, partly in tension with Belle 2023 D⁰X).
- **Later.** Piece 4, point 4.3 (2026-11-25/27): one common ε = 0.2 ± 0.2, BaBar per-flavor values only as a validation cross-check; R = 5.8504 / 7.1885 in code (M2-a). Possible improvement: Belle's unpublished Υ(4S) B → D X numbers (arXiv:2411.14032).
- **Now in:** BBBAR_MODEL.md, sections 4.4 and 6.4; DECAY_FILE_ISSUES_FOR_BELLE2.md (PYTHIA L = 1 item).

### 3.6: upper-vertex Λ_c⁺ almost absent; ψ(2S), χ_c too low (AGREED, 2026-11-20)
- **Context.** Second new finding of the generator truth.
- **Facts.** MC upper-vertex Λ_c⁺X 0.09 % (B⁰) / 0.07 % (B⁺) vs BaBar 2007 1.6 ± 0.9 % (paper; PDG < 3.1 %) / 2.1 +0.9 −0.6 % (−3.4σ); lower-vertex Λ̄_c⁻X agrees. Measurements not fully consistent: CLEO 1997 upper-vertex fraction of Λ_c 0.19 ± 0.14 (limit Λ_c⁺X < 1.3 % for the B average) vs BaBar 2007 0.43 ± 0.07. Measured exclusive upper-vertex Λ_c⁺ modes (PDG 2026: B⁺ → Λ_c⁺Ξ̄_c⁰ 9.5·10⁻⁴ S041.721, Λ_c⁺Ξ̄_c(2790)⁰ 1.1·10⁻³ S041.734, Ξ_c(2930)Λ_c⁺ 1.7·10⁻⁴ S041.715) sum ≈ 0.2 %, far below 2.1 %. Charmonium: J/ψ X right (1.08 vs 1.094 ± 0.032), ψ(2S) −3.2σ, χ_c1 −4.6σ, χ_c2 −2.5σ, direct J/ψ +1.9σ. Yields: charmonium among the B daughters 0.20-0.24 % of the ℓ-side yield, 0 on the D side; charmed baryon 1.2 % of the CC ℓ side (mostly lower-vertex Λ̄_c from PYTHIA), ≤ 0.07 % on the D side.
- **Options.** (a) no new parameter, record, report to Belle II; (b) reweight the charmonium composition by event weights on the B daughters; (c) a dedicated class for the missing Λ_c⁺ (impossible by reweighting: events that do not exist cannot be weighted up).
- **Decision.** Option (a) (user decision). **Reason.** Charmonium ≤ 0.24 % of the ℓ-side yield; the Λ_c⁺ deficit cannot be reweighted, and its effect on the D and D_s rates is already inside the N₂ prior, which is fitted to them.
- **Later.** *Correction 2026-11-20:* the presentation said "the data suggest about 25 %" of PYTHIA's upper-vertex charm should become a Λ_c; that is not a BF or a measured fraction but BaBar's B⁺ → Λ_c⁺X (2.1 %) ÷ PYTHIA lines with an upper-vertex c (7.4 %), i.e. the share needed if PYTHIA were the only source; relative to all upper-vertex charm (23.4 % of B⁺ decays) 2.1 % is ≈ 9 % (MC 0.3 %). Reported to Belle II (item 6c).
- **Now in:** BBBAR_MODEL.md, section 6.2 (rates); DECAY_FILE_ISSUES_FOR_BELLE2.md, item 6c.

### 3.7: the decay file's D₁(2420) table (OPEN for piece 4 2026-11-20; decided in 4.5, AGREED 2026-11-25, DONE 2026-11-26)
- **Context.** Arose in 3.4: the file's D₁ → Dππ is too high relative to D\*π; this affects D₁ℓν (lines 368/392, 4000/4027; 0.70 / 0.76 % of B decays), D₁π and D₁D_s.
- **Facts.** Measured Dππ/D\*π = 0.83 ± 0.11 of the file's; B(D₁ → D\*⁺π⁻) = 0.429 ± 0.019 vs 0.399. In D₁ℓν the file gives ≈ 20 % too many D⁺ directly from D₁ (D₁ → D⁺π⁻π⁰); a line weight cannot correct a sub-decay, an event weight on the D's mother (`D_genMotherPDG` = D₁) can.
- **Options.** Passed to piece 4 (line c only vs event weight); see 4.5.
- **Decision.** Passed to piece 4 (2026-11-20); used meanwhile for the D₁D_s externals; reported to Belle II. **Reason.** Needs the event-weight machinery of the model (piece 4).
- **Later.** 4.5: line c D\*π × 1.073, Dππ × 0.891 (DONE 2026-11-26); event weight w_D₁ / nuisance k_d1 (M2-c). Related: three-body non-D₂\* fraction 0.72 → 0.778 (4.2, 2026-11-25).
- **Now in:** BBBAR_MODEL.md, section 6.8; DECAY_TABLE_AND_PDG.md, sections 2.4, 5.12, 8.3.

### Piece-3 handover: items passed to piece 4 (record, 2026-11-20)
- **Context.** End of piece 3: what was left for piece 4.
- **Facts.** Passed: c as weights or only as prior widths; correlations (e.g. the BaBar 2011 DD̄K modes share systematics); the 3.5 isospin parameter (definition, prior from BaBar 2007, wide); a composition nuisance for the D(\*)D̄(\*)K\* lines and B⁰ → D⁰D̄⁰K⁺π⁻ (S042.609) as closure check incl. PYTHIA; the D₁(2420) table (3.7: event weight on `D_genMotherPDG`); r_SL and its split; τ modes; the semileptonic gap modes (with the Belle II recommendation).
- **Options.** none.
- **Decision.** All decided in piece 4 (update 2026-11-27): starting values 4.1 (D); ε 4.3 (0.2 ± 0.2 common); θ 4.4 (−0.35 ± 0.35); D₁ table 4.5; three-body correction 4.2 (0.72 → 0.778, 2026-11-25). **Reason.** Belong to the model/toy design of piece 4.
- **Later.** Session scripts of piece 3: `p35.py`, `p35b.py` (scratch, not in the repository) and `scripts/mc_truth/p32_prior_scan.py` (first f_s scan of 3.2).
- **Now in:** see the piece-4 entries (4.1-4.8) of this log; BBBAR_MODEL.md, section 6.

## 5. Priors and how corrections enter (piece 4)

Step B1, piece 4: points 4.1-4.8 (nominal weights, toys, correlations, ε, θ, the D₁ table, semileptonic normalization, gap, form factors).

### Piece 4: scope and order of the points (AGREED, 2026-11-22 to 2026-11-27)
- **Context.** After pieces 2 and 3 (per-line c, classes N₁, N₂, r_s, semileptonic parameters) the question was how these enter the BBbar model: as event weights or prior widths, with which correlations, and which extra parameters the hadronic and semileptonic decays need.
- **Facts.** 45-77 % of the comb ℓ side is semileptonic (CC-comb 46.6, SR 52, WC-comb 77.5 % of the comb part), so the semileptonic points carry the larger yield. (Also recorded as "Piece 4 order", 2026-11-22; the shares are traced in MM6b.)
- **Options.** none, user decision.
- **Decision.** Order agreed 2026-11-22: 4.1 first (every later point is written in its terms), then 4.2, the hadronic points 4.3-4.5, then the semileptonic points 4.6-4.8 (they waited for the Belle II recommendation). Rule agreed 2026-11-25: every point opens with a short *context* paragraph (what problem, where it sits in the model). **Reason.** Later points reuse the 4.1 vocabulary (nominal weight vs prior, transfer); the SL points depended on the SLME recipe.
- **Later.** Piece 4 complete 2026-11-27 (all eight points AGREED); rate corrections of 4.5-4.7 DONE in `pdg_match.py` / `pdg_exceptions.json` (166 entries; tests 38 + 15); event weights (ε, θ, D₁), r_SL, r_broad+gap, composition nuisances and toys coded in M1-M6 (M1, M2 DONE 2026-11-30).
- **Now in:** PART_B_PLAN.md, section 3 (step B1); BBBAR_MODEL.md, Parameters at a glance.

### Piece 4 background: Belle II internal notes read (finding, 2026-11-22 to 2026-11-23)
- **Context.** Before deciding 4.1-4.8 the practice of four Belle II analyses was read (each by a reader, checked page by page by an independent checker; extractions kept in the session scratchpad only).
- **Facts.** PH-2026-035 v8 (D(\*)ηℓν, MC16rd, rel08, decay-file columns equal ours): nominal weights + SysVar eigen-NPs, PYTHIA at 1 ± 100 %; PDG D\* correlation matrix; Table 4.4 SLME D\*\* and gap values; dedicated MC16rd gap samples; HAMMER BLPRXP/BLR. PH-2025-031 v4.2 (R(D\*), P_τ, MC15rd): SysVar with 500 weight variations, PCA, normsys + histosys with ρ = 1 for BFs, 20 + 24 NPs for single/double-charm BFs; BBbar reweighting dropped after WG review question Q20 in favour of CR normalizations; τ via theory R(D\*\*), τ gap 0.32 %; gap prior 50 % vs 100 % (Q84). PH-2025-051 v0.4 (X_sγ, MC15rd): per-mode ±1σ templates, "unmatched" class rescaled to conserve the BB̄ count (≈ 1.2), free normalization + one shape NP, matched/unmatched normalizations ρ ≈ −0.8; its "79 NPs" does not match its tables (22 + 19 non-zero modes). PH-2023-037 v5.04 (R(X), MC14ri_a): gap via broad D\*\* (efficiency +40-80 % for D(\*)ππℓν vs phase space; M_X peak 2.15 vs 2.6 GeV; data pull the gap down); 2022 recipe (Table 6.2); secondary/fake leptons from a wrong-charge sideband, MC low by 7-31 %, p_ℓ dependent; inclusive D-decay composition (D⁺ → K⁻X 30.5 % vs PDG 25.7 ± 1.4; D⁰ → K⁰X 39.9 vs 47 ± 4).
- **Options.** none (reading).
- **Decision.** Used as precedent: all four notes apply nominal BF weights (supports 4.1 a1); SysVar/eigen-NP practice (4.1 b3); X_sγ unitarity rescaling k ≈ 1.2 considered and not adopted (4.1 c1). D-decay composition passed to Part C / H3 (raised 2026-11-23). **Reason.** Belle II practice for the same generic MC.
- **Now in:** REFERENCES.md (rows for the four notes); BBBAR_MODEL.md, section 5.2 (nominal c, "all four notes do"); PLAN_C_KL_CHECK.md / C_KL_CHECK_REVIEW.md (D-decay composition).

### Piece 4 background: Belle II semileptonic recipe versions and the low B⁰ sum (finding, 2026-11-22 to 2026-11-23; updates 2026-11-26, 2026-11-27)
- **Context.** The recipe "Correction of BF(B → X_cℓν) in generic MC" (F. Bernlochner; Confluence 2022 in the R(X) note, xwiki in the R(D\*) note) is the starting point of 4.6 and 4.7.
- **Facts.** B⁰ sums: decay file rel08 10.07; 2022 recipe 10.10; HFLAV-2023-based (R(D\*) note) 10.27; 2025/26 SLME (D(\*)ηℓν note) 10.27 (B⁺ 10.99); ours with PDG 2026 c 9.44 (B⁺ 10.28). 2025/26 column (not kept in the reference files): D₀\*ℓν 0.08 ± 0.04, D₁′ 0.26 ± 0.04, D₁ 0.59 ± 0.10, D₂\* 0.299 ± 0.027, non-resonant D(\*)πℓν 0, Dππ 0.07 ± 0.08, D\*ππ 0.20 ± 0.10, Dη + D\*η 1.76 (100 %); D ℓν, D\*ℓν quoted as PDG 2025 2.10 / 4.87. HFLAV-2023 column prints D₀\*ℓν 0.12 with error 0.26, a typo for ≈ 0.03. Dη and D\*η close the sum: (10.27 − 8.23 − 0.07 − 0.20)/2 = 0.885 each (note 2026-11-26: arithmetic of the printed sum 8.23, equal to the 2026 SLME/MC16rd 8.8·10⁻³; the R(D\*) note's own value 0.86 follows from the true row sum 8.279). HFLAV 2023 (arXiv:2411.18639) quotes B → X_cℓν 10.63 ± 0.15 % (eq. 106), no D(\*)ππℓν or D(\*)ηℓν average. PDG 2026 B⁰ → X_c eν 10.08 ± 0.37 % (S042.375), B⁺ 10.79 ± 0.37 % (S041.473).
- **Options.** none (finding; options in 4.6, 4.7).
- **Decision.** Flagged as abnormal: our B⁰ sum 9.44 % is 0.6 % below PDG because the D\*\* lines were lowered to PDG while the gap lines kept decay-file values; passed to 4.6/4.7. Also flagged for 4.6: D\*\* targets HFLAV isospin average vs PDG per flavor (largest B⁰ D₁′: PDG product 0.249 ± 0.055 % vs HFLAV 0.185 ± 0.029 %); τ: decay-file D\*\*τν 0.66 % (lines 420-423) vs 0.10-0.14 % in every recipe, no τ gap lines (recipes 0.12-0.32 %); τ → eνν, μνν (block from line 8046) 0.178175, 0.173937 = PDG, no correction; normalization mode B⁺ D̄\*⁰ℓν 5.53 ± 0.22 % (PDG 2026, HFLAV direct) vs 5.27 (R(D\*) note, B⁰ × lifetime ratio) vs 5.26 (D(\*)ηℓν note, PDG 2025). **Reason.** Inputs to 4.6/4.7.
- **Later.** 2026-11-26: after 4.5 B⁰ D₁ 0.666, Dππ 0.071, sums 9.45 / 10.28 %; the D₁′ comparison above compared a B⁰ product with a B⁻ one (HFLAV in B⁰ units 0.172 ± 0.027 %, difference 0.077 %, +1.3σ). 2026-11-27: after 4.6/4.7 the values are HFLAV 2023 / xwiki (non-resonant D(\*)πℓν masked), sums 10.26 / 11.04 % (xwiki 10.27 / 11.05): abnormal sum resolved.
- **Now in:** BBBAR_MODEL.md, section 5.3 (table: decay file, 2022, HFLAV 2023, ours); DECAY_TABLE_AND_PDG.md, section 7 (τ → ℓνν, normalization mode); REFERENCES.md (xwiki row).

### 4.1-A (a1): c applied as nominal event weights (AGREED and DONE, 2026-11-24)
- **Context.** Pieces 2-3 gave c ± σ_c per exclusive line and class parameters for the rest. Do the c change the MC, or only set allowed ranges? The model is tuned in CC-comb (and WC-comb) by a Poisson-deviance fit (Minuit, priors as normsys-like penalties, Barlow-Beeston-lite); its HESSE covariance becomes the SR prior (one normsys per eigenvector in pyhf).
- **Facts.** All c of pieces 2-3 applied (2026-11-24): yield −10.3 / −9.6 / −11.5 % (CC-comb / SR / WC-comb), of which hadronic measured −5.2 / −5.2 / −3.9, external −3.3 / −3.3 / −3.7, semileptonic −1.7 / −1.0 / −3.7 %; transfer CC-comb → SR +0.7 %, CC-comb → WC-comb −1.2 %, SR → WC-comb −1.9 %. All four Belle II notes apply nominal weights.
- **Options.** (a1) apply c as event weights in every sample; (a2) keep c = 1 and only widen the priors (ruled out: the nominal c move the yield by ≈ 10 % and the transfers by ≈ 1 %).
- **Decision.** (a1), user agreed 2026-11-24. c covers the exclusive lines (exact, product, node, isospin, external, the 1 ± 1 / limit conventions), semileptonic lines included; not the N₁/N₂ lines, PYTHIA, X_uℓν, D decays or resonance sub-decays. **Reason.** Size of the nominal shift; Belle II practice; nothing to implement (already how c are meant).
- **Now in:** BBBAR_MODEL.md, section 5.2.

### 4.1-B (b3): σ_c propagated by toys into SR eigen-NPs, not fitted (AGREED 2026-11-24; toys DONE in M4/M5)
- **Context.** Where do the σ_c go: into the tuning fit, or propagated separately into the SR prior?
- **Facts.** (2026-11-24, physical BFs independent, e/μ and conjugates merged) yield σ 1.3 / 1.3 / 1.7 %; transfer σ CC-comb → SR 0.4 %, CC-comb → WC-comb 0.8 %, SR → WC-comb 1.0 %; 326 / 359 / 316 physical BFs with a σ_c, 18 / 16 / 17 carry 90 % and 51 / 45 / 40 carry 99 % of the variance. LHCb externals fully correlated: external part 0.72 / 0.74 / 0.78 % instead of 0.17 % (0.17 % with B and anti-B rows independent, 0.23-0.25 % with conjugates merged; corrected 2026-11-24 in 4.2). Leading sources CC-comb → SR: B⁰ → D⁻τ⁺ν (1.13 ± 0.23), D_s\*⁺D⁻ (1.00 ± 0.21), D̄\*⁰π⁻ℓν (1 ± 1), D\*⁻a₁⁺, D⁺D⁻K⁰, D⁻a₁⁺; CC-comb → WC-comb: B⁰ → D\*⁻ℓν (0.959 ± 0.023), non-resonant D(\*)πℓν (1 ± 1), D₁′ℓν, D₀\*ℓν. Classes with a model parameter carry 60-80 % of the yield (PYTHIA single charm 43-60 %, unmeasured b → cc̄s 25-38 %); the N₂ prior alone is ≈ ± 4-5 % of the yield, several times the σ_c total.
- **Options.** (b1) not propagated, left to the data-calibrated transfer term u; (b2) the ~20-50 leading BFs as Gaussian NPs in the tuning, the rest lumped; (b3) c fixed in the tuning, toys of all c through the linearized tuning (Fisher gradients) into the SR prediction, covariance as eigen-NPs in the SR prior.
- **Decision.** (b3), user agreed 2026-11-24. **Reason.** σ_c add only 0.4-0.8 % to a transfer; keeping them out of the tuning stops measured BFs from acting as shape knobs; toys carry the 4.2 correlations and give eigen-NPs shareable with the SR physics templates (B10). Implementation deferred to the tuning code (B5), hand-over (B10), Fisher diagnostic (B4).
- **Later.** 2026-11-27: leading sources of 2026-11-24 superseded (B⁰ → D⁻τν now 0.976 ± 0.146, `bkg_model_only`; non-resonant D(\*)πℓν masked; gap σ_c carried by r_broad+gap and the composition nuisances); toy transfer σ to be recomputed: done in M4 (2026-12-02) and M5 (2026-12-04).
- **Now in:** BBBAR_MODEL.md, section 5.5; BBBAR_FIT.md, sections 1.1, 8, 9.

### 4.1-C (c1): no unitarity rescaling, N₁ free (AGREED and DONE, 2026-11-24)
- **Context.** Generic MC is a fixed number of BB̄ pairs; lowering measured lines without raising anything describes B mesons decaying into nothing. The rate must go to unmeasured decays (measured ones are pinned).
- **Facts.** All c applied, exclusive lines lose 5.5 % (B⁰) / 6.0 % (B⁺) of all B decays (semileptonic −1.0 / −0.6, LHCb externals −1.5 / −1.4); PYTHIA would need k = 1.114 / 1.138 (X_sγ note: ≈ 1.2). The N₂, r_s prior of piece 3 (3.2) is absolute: derived with measured lines after c and PYTHIA at weight 1.
- **Options.** (c1) no rescaling, free N₁ absorbs the rate; (c2) rescale PYTHIA by k before the fit (as the X_sγ note), N₂ prior re-expressed as 0.93/k; (c3, raised in the discussion) Σ BF = 1 per flavor as a constraint fixing N₁ from the other parameters.
- **Decision.** (c1), user agreed 2026-11-24. **Reason.** The N₂ prior was derived without rescaling, so c1 keeps it valid; the fitted N₁ against k is a physics check.
- **Later.** Loss history: 3.6 / 4.3 % (old plan B.13, before 3.4) → 5.5 / 6.0 % (2026-11-24; B.13 updated that day) → 4.75 / 5.59 % after 4.6/4.7, k = 1.10 / 1.13 (2026-11-27). Comparison value later redefined with the code classes: N₁ = 1.134 / 1.170 (total rate 94.48 / 93.73 %).
- **Now in:** BBBAR_MODEL.md, sections 5.4, 6.3.

### 4.1-D: N₂, r_s start at their prior centers (AGREED and DONE, 2026-11-24)
- **Context.** Starting values of the class parameters in the tuning.
- **Facts.** N₂ = 0.93 ± 0.13, r_s = 1.00 ± 0.25, ρ = −0.6 (piece 3, 3.2). The N₂ prior constrains the sum of unmeasured b → cc̄s through inclusive upper-vertex rates (BaBar 2007 D_s⁺X and wrong-sign D X per flavor, Belle 2023 D_s X) = measured lines after c + N₂ × (unmeasured exclusive + PYTHIA share); it does not constrain the split among unmeasured modes (→ 4.4).
- **Options.** none, user decision.
- **Decision.** Start at the prior centers. **Reason.** Costs nothing.
- **Now in:** BBBAR_MODEL.md, section 6.5.

### 4.2: correlations between the corrections, source model (b) (AGREED 2026-11-25; implemented as M4, DONE 2026-12-02)
- **Context.** The toys of 4.1 draw every c; c sharing a source (one PDG number for e and μ lines; 20 LHCb lines built on one BF; 22 BaBar modes with a common systematic) must move together, remainders (total − fed lines) oppositely. Independent draws give a too small absolute yield σ and a ratio σ wrong either way.
- **Facts.** (four readers, each checked by a second; 2026-11-24; scratch source model `p42/`, not kept). Baseline (e/μ and conjugates merged, BFs independent): transfer CC-comb → SR 0.38 %, CC-comb → WC-comb 0.81 %; yield 1.26 / 1.34 / 1.66 %. e/μ of one PDG entry (118 rows): 0.36 / 0.63 if independent. Conjugates: yield 0.89 / 0.95 / 1.17 if independent. Isospin copies: +0.013 on → WC-comb. Shared entries (46): < 0.001. Node remainders (89 nodes, ρ −0.37 (652), −0.61 (658), −0.70 (4216), −0.27 (4210)): −0.003 / −0.005. D_s0\* common one-sided 20 % (790, 791, 4339, 4340): group 0.12 → 0.15 %. LHCb externals: group 0.23 (indep.) → 0.44 (components) → 0.72 % (ρ = 1). All construction correlations: transfers 0.38 / 0.82, yield 1.34 / 1.41 / 1.74 %. Common components: BaBar 2011 (22 entries, 12.6 / 14.1 / 7.7 % of the yield; Table III columns (i), (j): 4.5-8.4 % per mode, ≈ 6 %; reproduces BaBar's summed systematic 24.9 / 28.7 vs 24 / 28 ·10⁻⁴): → WC-comb 0.85, group 0.44 → 0.81 %; PDG fit matrices (B⁰ 24, B⁺ 13 parameters; largest D\*ℓν-D\*τν 40 % / 33 %): < 0.01; B(D_s → φπ) 8.9 % rescaling: yield 1.36 / 1.47 / 1.70; D species normalizations (0.4-1.7 % each): yield 1.47 / 1.55 / 1.86; f₀₀/f₊₋ (+2.9 / −2.2 %, upper estimate): → WC-comb 0.85, yield +0.6-0.85; B⁰/B⁺ D(\*)ℓν shared inputs ρ 0.5-1: → WC-comb 0.85-0.98, WC-comb yield 1.8-2.1 %; D\*\*ℓν B⁰/B⁺: not computed. Result: correlations move the absolute yield σ 1.3 → up to ≈ 1.9 %, transfers hardly (→ SR 0.38-0.40 %, → WC-comb 0.81 → ≤ 0.98 %).
- **Options.** (a) construction correlations only; (b) (a) + documented common components, each c a sum of named sources drawn in the toys; (c) (a) + ρ = 1 inside each family (upper bound). Options presented 2026-11-24, context explained 2026-11-25 at the user's request.
- **Decision.** (b), user agreed 2026-11-25. Also agreed: abnormal findings 1 and 2 checked now (check 1, check 2 below); 3 and 4 stay flagged; 5 (r_s with externals) carried by the toys. B⁰/B⁺ SL correlation value left to 4.6. **Reason.** Right absolute yield σ and right transfers; most of it already existed as the readers' scratch model (reproduced every table σ_c within 3 %); sources that also act in the SR fit (f₀₀/f₊₋, D BFs, D(\*)ℓν) can share NPs at B10. Implementation: component file + toy generator with the tuning code (B5).
- **Later.** B⁰/B⁺ SL correlation set to 1 by 4.6 d2 (B⁺ = 1.076 × B⁰). The scratch model was lost and rebuilt as M4 (19 common components, `Samples/dec/c_common_sources.json`); current sizes are the M4 values, the 4.2 numbers above are design-time only.
- **Now in:** BBBAR_FIT.md, sections 8.1-8.7; BBBAR_MODEL.md, section 5.5.

### 4.2 check 1: three-body D_s Dπ externals × 1.081 (AGREED and DONE, 2026-11-25)
- **Context.** Abnormal finding of 4.2: the "non-D₂\* part" 0.72 used in piece 3 (3.4) for the three-body D_s Dπ externals was not reproduced.
- **Facts.** D₂\* part of B⁺ → D⁻D_s⁺π⁺ = B(B⁺ → D̄₂\*⁰D_s⁺) (line 4186 after c, 0.62·10⁻³) × B(D̄₂\*⁰ → D⁻π⁺) (decay file 0.3998) = 2.48·10⁻⁴; ÷ D₂\* fit fraction 22.2 % (arXiv:2212.02717 Table 6) = total 1.115·10⁻³. The phase-space line 4189 carries everything but D₂\* (virtual D\*⁰, Dπ S-wave, interference, small D\*\*/T_cs): 1.115 × 0.778 = 0.868·10⁻³. 0.72 not reproduced by any reading (0.736 without the small components; 0.766 normalized to the fit-fraction sum 94.7 %); derivation script of 2026-11-20 lost. First estimate "+0.2 % of the yield" corrected the same day to ≈ +0.05 % (lines are 2.8 % of the yield but carry c ≈ 0.2).
- **Options.** (a) keep 0.72; (b) rebuild from 0.778 (proposed).
- **Decision.** (b), approved by the user 2026-11-25. All eight externals (4189-4192, 629-632 and conjugates) rebuilt from 0.8675·10⁻³ (π⁰ lines × ½, D_s\* lines × 0.9, B⁰ ÷ 1.076), value and error scaled by 1.083-1.099 (old B⁰ values were rounded); e.g. c(4189) 0.222 ± 0.085 → 0.241 ± 0.092 (proposal had 0.240). **Reason.** 0.778 follows from the paper; 0.72 has no derivation.
- **Later.** Exactly 16 rows of `b_mode_pdg_table.csv` changed; yield CC-comb +0.049 %, SR +0.047 %, WC-comb +0.056 %; class shares unchanged; piece-3 prior unaffected (lines outside N₂); `test_lhcb_ds_lines_34` updated (37 + 15 tests then).
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 8.2, 8.3.

### 4.2 check 2: BaBar 2011 D(\*)D̄(\*)K normalized to PDG 2008 D BFs (recorded, no change, 2026-11-25)
- **Context.** Abnormal finding of 4.2: BaBar 2011 (arXiv:1011.3929, ref. [17] = PDG 2008) normalized to PDG 2008 D BFs; PDG 2026 quotes the BaBar values unrescaled. First estimate (2026-11-24): all 22 c move by −2 to −5 % (PDG 2008 not verified).
- **Facts.** PDG 2008 → 2026 (checked 2026-11-25): D⁰ → K⁻π⁺ +1.2 %, K⁻π⁺π⁰ +3.5 %, K⁻π⁺π⁻π⁺ +1.3 %, D⁺ → K⁻π⁺π⁺ +1.0 %, D\*⁰ → D⁰π⁰ +4.5 %, D⁰γ −7.3 %, D\*⁺ → D⁰π⁺ 0. BaBar values would move −1 to −5 % per mode (D⁰D̄⁰ most; D\*⁰ modes partly cancel). Exact per-mode factor needs the yield split over D sub-modes (not published). Size ≈ −0.4 % of the yield, transfers unchanged.
- **Options.** (a) rescale the 22 c; (b) no change, record.
- **Decision.** (b), proposed and accepted with 4.2. **Reason.** Below the ≈ 6 % common BaBar component the toys already carry; exact factors not computable.
- **Now in:** DECAY_TABLE_AND_PDG.md, section 9.

### 4.2 findings 3-4: S042.266 double counting, LHCb vs BaBar ratios, LHCb R\* (flagged, 2026-11-24)
- **Context.** Input oddities found by the 4.2 readers.
- **Facts.** S042.266 (B⁰ → D\*⁻D\*⁺K⁰) averages BaBar 2011 with BaBar 2006, a subset of the same data: c(655) 0.969 ± 0.081 vs 0.988 ± 0.099 with BaBar 2011 alone. LHCb ratios between D(\*)D̄(\*)K modes (listings, not in PDG averages) ≈ 2.3σ from BaBar's (e.g. lines 646/648). LHCb arXiv:2405.00098 prints R\* = 1.31 (abstract) and 1.32 ± 0.07 ± 0.14 (body).
- **Options.** none.
- **Decision.** Flagged, no change (1.32 used). **Reason.** Effects small against the σ_c and the BaBar common component.
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 8.1, 9, 13.

### 4.2 finding 5: r_s anti-correlated with the LHCb externals (carried by the toys, 2026-11-25)
- **Context.** The piece-3 (3.2) refit of N₂, r_s held the externals fixed; through the D_s X constraint r_s is anti-correlated with them.
- **Facts.** Estimated σ(r_s) ≈ 0.07 from the externals, ρ ≈ −0.3; refit not re-run.
- **Options.** (a) refit 3.2 with the externals floating; (b) carry it in the toys.
- **Decision.** (b), agreed with 4.2 on 2026-11-25. **Reason.** The toys already draw the externals.
- **Later.** Implemented as the r_s-LHCb term of M5.3 a (2026-12-02).
- **Now in:** BBBAR_MODEL.md, section 6.5; BBBAR_FIT.md, section 9.4.

### 4.3: one common isospin parameter ε for PYTHIA single-charm decays (AGREED 2026-11-25; coded M2-a, DONE 2026-11-30)
- **Context.** PYTHIA makes ≈ 40 % (B⁰) / 36 % (B⁺) of B decays as hadronic single-charm decays; with PYTHIA's orbitally excited mesons off (3.5) none gives a D\*\*, so the lower-vertex charm keeps the spectator's isospin. In nature D\*\* → D(\*)π swaps it in 2/3 of decays. These decays are 30-40 % of the comb D side of a D⁺ sample. 3.5 agreed one constrained parameter; 4.3 fixes definition, rate conservation and prior.
- **Facts.** Generator truth (5.2·10⁵ B⁰, 4.1·10⁵ B⁺): PYTHIA single charm 40.3 / 36.2 % of B decays; "same" 75.1 / 77.9 %, "other" 12.5 / 10.4 %, D\*\* 0; R = N_same/N_other 6.0 / 7.5. Lower-vertex D± X / D⁰ X: MC B⁰ 45.3 / 38.9, B⁺ 7.4 / 76.7 vs BaBar 2007 (hep-ex/0606026) 36.9 ± 3.3 / 47.4 ± 2.8, 9.9 ± 1.2 / 79 ± 4; matching ε B⁰ 0.40 ± 0.16 (D±), 0.40 ± 0.13 (D⁰), B⁺ 0.13 ± 0.06, −0.11 ± 0.19. Flavors ≈ 2σ apart (3.5: 0.38 ± 0.14 vs 0.08 ± 0.06); BaBar's D⁰ + D̄⁰ total 1.6σ above Belle 2023. Mechanism expectation ε ≈ 2/3 × D\*\* share (15-25 %) ≈ 0.1-0.17. In the samples: B⁰ "same" 52 / 37 / 49 % of CC-comb / SR / WC-comb, B⁺ "other" (B⁺ → D⁻X) 3.3 / 2.4 / 7.5 %. ε = 0.2 both: yield −4.2 / −2.7 / +1.9 %; after N₁ refit SR +0.29 %, WC-comb +5.9 %. (0.4, 0.1): after refit SR +0.27, WC-comb +1.8 %; (0.4, 0): +0.18 / −1.5 %; (0, 0.1): +0.10 / +3.3 %. ε_B⁰ is nearly degenerate with N₁ (SR moves ≤ 0.3 % after refit); ε_B⁺ gives ≈ +3 % of WC-comb per 0.1.
- **Options.** (a) one common ε, prior 0.2 ± 0.2; (b) ε_B⁰, ε_B⁺ with BaBar priors 0.40 ± 0.15, 0.13 ± 0.06; (c) two parameters, 0.2 ± 0.2 each. Definition presented with the options: PYTHIA hadronic decays (no lepton among the B daughters) with exactly one charm hadron, a D or D\* among the B daughters; w_same = 1 − ε, w_other = 1 + εR (rate kept, as 4.1 c1); read from the ancestor-B daughter lists; limitation: a weight cannot add the pion of a real D\*\* decay (left to the slope a and the transfer term); the few b̄ → ūcs̄ decays (0.39 / 0.36 %) classified by the same charge rule.
- **Decision.** (a) with the definition, user agreed 2026-11-25. **Reason.** The missing-D\*\* mechanism is isospin symmetric; a separate ε_B⁰ would be fixed by its prior alone (free N₁ absorbs it in a D⁺ sample), while a common ε is constrained by WC-comb (B⁺ → D⁻X, 7.5 %); BaBar's 2σ flavor difference, partly BaBar's own, is not imposed. Per-flavor fit is a validation cross-check (design topic 7).
- **Later.** M2 (2026-11-30): R computed in code with the 7-slot rule = 5.8504 / 7.1885 (the 6.0 / 7.5 counted first-generation lower-vertex charm only; would add +0.156 / +0.246 % of B decays at ε = 0.2). With the D₁ table of 4.5 the mechanism expectation became ≈ 0.08-0.15. Matching-ε values recomputed with current c (B⁰ 0.465 ± 0.158 / 0.45 ± 0.14, B⁺ 0.172 ± 0.064 / −0.07 ± 0.20).
- **Now in:** BBBAR_MODEL.md, section 6.4; section 9 (per-flavor cross-check).

### 4.4-a: composition nuisance θ of the D(\*)D̄(\*)K\* lines (AGREED 2026-11-25; coded M2-b, DONE 2026-11-30)
- **Context.** 12 D(\*)D̄(\*)K\* lines per flavor (B⁰ 664-677, B⁺ 4221-4234; 2.75 % of B decays per flavor), round BFs 2.5·10⁻³ (DD, D\*D, DD\*) and 5·10⁻³ (D\*D\*), one fifth for color-suppressed neutral pairs; nothing measured, in N₂ since 3.4. N₂ fixes their total, not their composition; for a D⁺ sample direct-D± lines matter most.
- **Facts.** (three readers, each checked; 2026-11-25) Symmetry estimate B(K\* line) = R × B(measured D(\*)D̄(\*)K, same D charges) × phase-space factor, R = 0.8 ± 0.4: with the factor (0.44 DD, 0.36-0.37 D\*D/DD\*, 0.26-0.27 D\*D\*) family 0.91 ± 0.45 / 0.98 ± 0.49 % (c 0.33 / 0.36); without 2.93 / 3.25 % (c 1.07 / 1.18): level uncertain by a factor 3. Two-body V/P ratios: J/ψK\*/J/ψK 1.4, DK\*/DK 1.5-2.2, D_s\*/D_s 0.8-2.4; LHCb arXiv:2007.04280 m(K⁺π⁻) suggests K\*⁰ fraction 20-32 %, R ≈ 1.3 ± 0.7. Pattern robust: measured modes ≈ 1:3:5:10 (DD : D\*D : DD\* : D\*D\*), so DD lines over-produced (c ≈ half the family average, D\*D\* ≈ 1.3×). Samples: family 11.3 / 11.6 / 6.5 %, direct-D± 8.0 / 8.4 / 4.5 %, D\*±-only 3.1 / 3.0 / 1.9 %, neutral 0.2 %; per unit BF direct-D± ≈ 3× a D\*±-only line, 28× a neutral line; largest 669 (1.8 % of CC-comb). Transfers (N₂ total fixed, N₁ refitted): family × 0.8 +0.02 / +0.31 %; per-line symmetry composition −0.3 to −0.4 / +1.1 to +1.5 %; 30 % DD → D\*D\* −0.10 / +0.41 %; 30 % of direct-D± rate moved −0.12 / +0.72 % (all σ_c of 4.2: 0.38 / 0.82 %). Family normalization nearly degenerate with N₂ (4.2 % of CC-comb per % of B decays vs 3.8 for the N₂ class).
- **Options.** (a) no parameter, left to the transfer term u; (b) one rate-conserving θ on the direct-D± share, prior −0.35 ± 0.35; (c) as (b) centered on the decay file, 0 ± 0.35; (d) per-line symmetry estimates as c, out of N₂.
- **Decision.** (b), user agreed 2026-11-25. **Reason.** The direction (DD over-produced vs D\*D\*) follows from every variant, the absolute level (factor 3) stays with N₂; θ acts on the only axis that moves our transfers (CC-comb → WC-comb up to ≈ 1.5 %); neutral and color-suppressed lines do not matter (0.2 %).
- **Later.** M2 (2026-11-30) defined θ exactly (w_direct = 1 + θ, w_rest = 1 − θ S_d/S_r, 10 direct rows, one θ for both flavors). The 4.4 transfer numbers for "30 % moved" (−0.12 / +0.72 %) are not reproduced by M2 (−0.15 / +0.86 % at θ = −0.30); M2 numbers are current.
- **Now in:** BBBAR_MODEL.md, section 6.6.

### 4.4-b: piece-3 D(\*)D̄(\*)K\* per-line values not reproduced (finding, 2026-11-25)
- **Context.** Piece 3 (3.4) had per-line values and a family total for these lines.
- **Facts.** Piece-3 per-line values (669: 0.28, 4221: 0.40) correspond to no phase-space factor; its family total 2.1 / 2.3 % not reproduced by either reading (2.9 % without, 0.9 % with the factor). Piece-3 per-table maxima (4221 49 %, 11.5 %) are shares of the exclusive part of a table (as in `review_report`); of the full table at most ≈ 6 % in large tables (29.5 % in a tiny WC-comb hadB table).
- **Options.** none.
- **Decision.** Recorded; no action (lines stay in N₂ with c = 1; composition via θ). **Reason.** The level is anyway uncertain by a factor 3.
- **Now in:** not in a reference file beyond BBBAR_MODEL.md, section 6.6 (family 0.9-2.9 %).

### 4.4-c (i): S042.609 and PYTHIA-only channels as closure checks, not constraints (AGREED 2026-11-25)
- **Context.** Piece 3 (3.4) named LHCb B⁰ → D⁰D̄⁰K⁺π⁻ (S042.609) as a closure check; it contains line 674 and PYTHIA decays.
- **Facts.** PDG 2026 (3.51 ± 0.47)·10⁻⁴ (= LHCb ratio 0.142 × S042.262); MC (piece-2 c, N₂ = 0.93) (10.35 ± 0.30)·10⁻⁴ = 2.95 ± 0.40 × measurement (PYTHIA direct 47 %, line 674 30 %, ψ(3770)K\*⁰ / K⁺π⁻ lines 600, 602 23 %); a common scale on 674 + PYTHIA would need 0.13-0.41 vs N₂ = 0.93. ≈ 0.09 % of B⁰ decays (≈ 1 % of N₂), no D⁺. Other PYTHIA-only channels (MC/PDG): Λ_c⁺Λ̄_c⁻K⁰ 0.61 ± 0.15, Λ_c⁺Λ̄_c⁻K⁺ 0.44 ± 0.08, D_s⁺D_s⁻K⁺ 3.3 ± 1.2: they pull in opposite directions.
- **Options.** (i) closure checks in the validation; (ii) S042.609 as a constraint on a PYTHIA-composition parameter.
- **Decision.** (i), user agreed 2026-11-25. **Reason.** No D⁺ in these states; PYTHIA's b → cc̄s composition is off by factors 2-3 channel by channel, which no single parameter fixes; reported, not fitted.
- **Now in:** BBBAR_MODEL.md, section 9; PART_B_PLAN.md, section 13 (design topic 7).

### 4.4-d: unmeasured ψ(3770)K\*, ψ(3770)Kπ lines (noted 2026-11-25; corrected 2026-11-30)
- **Context.** Side finding of the S042.609 check.
- **Facts.** B⁰ ψ(3770)K\*, ψ(3770)Kπ lines have c = 1 (unmeasured) while the B⁺ ψ(3770)K⁺ line has c = 0.53 (measured); different final states, so no isospin rule; S042.609 suggests they are high.
- **Options.** none.
- **Decision.** Keep c = 1 ± 1 with a note (2026-11-25, given as lines 593-607). **Reason.** No measurement.
- **Later.** 2026-11-30 (M1): the unmeasured lines are 597-607 (B⁰) and 4163-4169 (B⁺), in N₂ (3.3: charmonium of any mass), their 1 ± 1 is not drawn in the toys; 592-594 (ψ(3770)K⁰) are measured by isospin (c 0.503); 595-596 are blank/comment lines.
- **Now in:** BBBAR_MODEL.md, sections 4.4, 10 (open items).

### 4.5: the D₁(2420) decay table: event weight and corrected sub-decay in the c (AGREED 2026-11-25; line c DONE 2026-11-26)
- **Context.** A line c corrects how often a B decays to a set of daughters, not how a daughter resonance decays afterwards. D₁ → Dππ gives a D± directly, D₁ → D\*π only through D\*± → D±π⁰/γ; so the D⁺ yield from D₁ is off and the c of the D₁ lines (built in piece 2 from PDG products through both channels) absorbed the inconsistency. Raised in piece 3, point 3.7.
- **Facts.** Decay file D₁⁰ (line 9632; D₁⁺ 9621; comment 9617 "modes with neutral pions inferred assuming isospin"): D\*⁺π⁻ 0.3994, D\*⁰π⁰ 0.1997, D⁰π⁺π⁻ 0.1719, D⁰π⁰π⁰ 0.1145, D⁺π⁻π⁰ 0.1145 (D\*π 59.9 %, Dππ 40.1 %). Measured Dππ/D\*π = 0.83 ± 0.11 of the file's ratio (Belle 2023 arXiv:2211.09833 B⁺ 0.98 ± 0.17, B⁰ 0.77 ± 0.19; LHCb arXiv:1109.6831 0.68 ± 0.20) → B(D₁ → D\*π) 0.643 (D\*⁺π⁻ 0.429 ± 0.019), Dππ 0.357; w_D\*π = 1.074 ± 0.046, w_Dππ = 0.889 ± 0.076, one parameter, fully anti-correlated, total D₁ rate kept. D± per D₁ decay (file): D₁± 0.286 direct + 0.065 via D\*±, D₁⁰ 0.115 + 0.129; with the weights −7.7 % / −1.2 %. PDG products, c before → after dividing by w: S042.420 1.014 → 0.945, S042.623 0.843 → 0.948 (B⁰ D₁ℓν line c 0.959 ± 0.074, χ² 1.17); S041.257 0.939 → 0.875, S041.783 0.807 → 0.907 (B⁺ 0.909 ± 0.050, χ² 1.23); 736 (S042.331, Dππ only) 0.621 → 0.698; 4318 (exact S041.214) 0.783 unchanged. The four D₁D_s externals of 3.4 already divide by 0.429: without the event weight their D\*π branch is generated 7 % short. Size: D₁ decays ≈ 1 % of the D-side yield; event weight −0.07 % of comb + hadB in every region; ℓ-side D₁ℓν (1.5-4.5 %) unaffected; SR D\*\*ℓν template branch B⁰ → D₁⁻ℓν, D₁⁻ → D⁻ππ −11 % (outside the model). Truth: `D_genMotherPDG` = ±10413/±10423 (direct), or D\* with `D_genGMPDG` = D₁ (via D\*); both in the ntuples.
- **Options.** (a) event weight on every D₁(2420) decay (one nuisance) and the product c of the D₁ lines recomputed with the corrected table; (b) only the line c, no event weight (leaves the D⁺ yield of D₁ decays and the 3.4 externals' D\*π branch wrong); (c) no change.
- **Decision.** (a), AGREED (user, 2026-11-25). **Reason.** The only option consistent with the measured ratio, with the PDG products (the two products of each D₁ℓν line then agree: 0.945/0.948, 0.875/0.907) and with the 3.4 externals; one weight on two existing truth variables; the same weight belongs to the SR D\*\*ℓν template (B10). The weight's σ is not added to σ_c: one toy source shared by the event weight and the c (4.2).
- **Later.** 2026-11-26: implemented as weights {2: 1.0731, 3: 0.8907} (B(D₁ → D\*⁺π⁻) = 0.4286); the facts' 1.074/0.889 and the decision table's 1.073/0.891 are roundings. D₁ℓν line c 0.946 / 0.881 (product) replaced by the HFLAV override 0.832 in 4.6 (products kept as `c_prod`). Model code (M2-c): one nuisance k_d1, prior 0 ± 1; σ(w₃) = 0.069 by rate conservation (was 0.076 in this record).
- **Now in:** BBBAR_MODEL.md, section 6.8; DECAY_TABLE_AND_PDG.md, sections 2.4, 5.12, 8.3

### 4.5-impl: `sub_decay` exception and the changed rows (DONE, 2026-11-26)
- **Context.** Implementation of the 4.5 line-c part.
- **Facts.** New action `sub_decay` in `scripts/tools/pdg_match.py` (validated in `load_exceptions`; `DecayGraph.reweight` multiplies the lines of a resonance block with n daughters by weights[n] and renormalizes; applied before any product prediction or fold). `Samples/dec/pdg_exceptions.json` 99 → 100 entries (D_10, anti-D_10, D_1+, D_1−). Changed c: 368/392 B⁰ D₁ℓν 0.959 ± 0.074 → 0.946 ± 0.073 (χ²_prod 1.17 → 0.00); 4000/4027 0.909 ± 0.050 → 0.881 ± 0.049 (χ²_prod 1.23 → 0.06); 736 B⁰ → D₁⁻π⁺ 0.621 ± 0.140 → 0.697 ± 0.157; remainder lines 379/403 B⁰ → D⁻π⁺π⁻ℓν 1.38 ± 1.59 → 2.05 ± 1.48 and 4011/4038 2.38 ± 1.35 → 3.08 ± 1.24 (now `c_extreme`; less of the total through D₁ → Dππ); 693 B⁰ → D̄\*⁰π⁻π⁺ 0 ± 0.735 → 0 ± 0.743. Node pulls: S042.312 +5.2 → +5.7σ, S041.419 +3.9 → +4.3σ (totals already above PDG in piece-2 M2), S042.239 +1.2 → +1.4σ, S041.2 −0.85 → −0.66σ. Output diffs: review CSV 46 lines, nodes CSV 28, isospin check 8. Tests: new `test_d1_sub_decay_45`; `test_real_semileptonic`, `test_real_review_fixes` updated (B⁰ → D⁻a₁⁺ remainder unchanged because c(736) × B(D₁ → Dππ) is); 38 and 15 pass.
- **Options.** none (implementation)
- **Decision.** As above. **Reason.** 4.5 (a).
- **Later.** 379/403 → 2.64, 4011/4038 → 3.33 in 4.6; π⁰ partners filled in 4.7; D₁ℓν line c overridden in 4.6; the pulls moved again in 4.6/4.7 (see 4.6-impl, 4.7-impl).
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 5.12, 6.1, 11

### 4.5-F1: other excited charm decay tables against PDG (finding, 2026-11-26)
- **Context.** User follow-up: are other excited charm tables wrong like D₁(2420)?
- **Facts.** PDG 2026 (pdg 2026.0): D₂\*(2460) (9675-9694) Dπ/D\*π 1.498 vs 1.52 ± 0.14 (M254R3), consistent. D₁′(2430), D₀\*(2300): one channel each, fixed by J^P, PDG "seen"; their issue is the broad lineshape (4.7/4.8). D_s1(2536) (9714) D\*⁺K⁰ : D\*⁰K⁺ = 1 : 1 vs PDG 31 ± 7 : 36 ± 6 % (ratio 1.18 ± 0.16), D⁺π⁻K⁺ 1.0 ± 0.25 % and D_sππ "seen" missing: D⁺ per decay 0.162 → ≈ 0.16, negligible. D_s1(2460) (9724) D_s\*π⁰ 0.80, D_sγ 0.20 vs PDG 48 ± 11, 18 ± 4 %, D_sπ⁺π⁻ 4.3 %, D_s0\*γ 3.7 %: within errors, no D±. D_s0\*(2317) → D_sπ⁰ 100 % (σ = the 20 % of piece-2 D2). D_s2\*(2573) DK 0.9, D\*K 0.1 (PDG limits only). D\*(2010), D\*(2007) equal to PDG.
- **Options.** none (audit)
- **Decision.** No further sub-decay weights. **Reason.** D₁(2420) is the only excited state with a measured table inconsistency, and the one whose two channels give the D⁺ differently.
- **Now in:** DECAY_TABLE_AND_PDG.md, section 2.4; BBBAR_MODEL.md, section 6.8

### 4.5-F2: consequence of 4.5 for the PYTHIA isospin parameter ε (finding, 2026-11-26)
- **Context.** User follow-up: does the D₁ weight change ε (4.3)?
- **Facts.** PYTHIA decays have no D\*\* in truth, so the D₁ weight never acts on them and ε never acts on exclusive D\*\* lines. The 2/3 isospin swap holds for two-body D\*\* → D⁽\*⁾π; D₁ → Dππ swaps only in D⁺π⁻π⁰ / D⁰π⁺π⁰ (29 % of Dππ in the file): D₁ swaps in 0.643 × 2/3 + 0.357 × 0.29 = 0.53 of its decays. Expectation for ε moves from 0.10-0.17 to ≈ 0.08-0.15. Extra pions of a D\*\* are not added by ε; the slope a and the transfer term carry them.
- **Options.** none
- **Decision.** No change of the ε definition or prior (0.2 ± 0.2). **Reason.** No double counting; the shifted expectation is well inside the prior.
- **Now in:** BBBAR_MODEL.md, section 6.4

### 4.6-facts: sizes and transfers of the semileptonic components (finding, 2026-11-26)
- **Context.** Inputs for 4.6 (a)-(d); three readers, each checked by a second (scratchpad `p46/`, `p46code/`, not committed). c as of 2026-11-26, before 4.6/4.7.
- **Facts.** Share of comb + hadB (CC-comb / SR / WC-comb): all semileptonic 44.6 / 42.6 / 82.4 %; on the comb ℓ side 38.3 / 33.6 / 75.9 %; B⁰ Dℓν / D\*ℓν 6.5/14.8, 6.7/13.3, 11.0/32.8 %; B⁺ 1.7/5.6, 1.6/5.9, 2.8/9.5 %; narrow D\*\* 4.4 / 3.3 / 8.5; broad D\*\* 1.8 / 1.3 / 3.5; gap lines 4.4 / 3.2 / 8.0; Dτν + D\*τν 4.4 / 5.9 / 4.9; D\*\*τν file / R(D\*\*)-corrected 1.45/0.27, 1.63/0.30, 2.0/0.36 %. Transfers SR/CC-comb (WC-comb/CC-comb): light-lepton b → c 0.90 (1.95); B⁰ narrow D\*\* 0.70, broad 0.63, gap 0.71 (2.06, 2.06, 1.85); Dτν 1.40, D\*τν 1.31, D\*\*τν ≈ 1.13; N₁ 0.72 (0.97). Semileptonic sums with the c then: B⁰ 9.45 %, B⁺ 10.28 % vs PDG inclusive 10.08 ± 0.37 / 10.79 ± 0.37 (HFLAV 10.63 ± 0.15 split by lifetime 10.24 / 11.02); gap room 1.60-2.00 % (B⁰), 1.59-2.16 % (B⁺), gap lines held 0.97 / 1.08 %.
- **Options.** none
- **Decision.** Input to 4.6, 4.7. **Reason.** –
- **Later.** Mismatch trace 6b: the "70 %" WC-comb ℓ-side semileptonic share quoted in the 4.2 facts (2026-11-24) is the e channel; all channels ≈ 76 % raw / 78 % with c (75.9 % here). Current shares: BBBAR_MODEL.md section 3.
- **Now in:** BBBAR_MODEL.md, sections 3, 6.9 (residual numbers)

### 4.6-a: one r_SL or a split (AGREED, 2026-11-26)
- **Context.** The model had one r_SL for every decay with a lepton daughter (old plan B.6); is one enough?
- **Facts.** One common r_SL refitted in CC-comb, +1σ on each component leaves in the SR: B⁰ gap (100 %) −0.80 %, B⁰ broad D\*\* (50 %) −0.22 %, Dτν, D\*τν (10 %) +0.10 % each, the rest ≤ 0.08 % (quadrature 0.86 %, 0.27 % without the gap); CC-comb → WC-comb 0.39 % (Dτν −0.20, D\*τν −0.17, B⁰ D\*ℓν +0.16, B⁺ gap −0.15, B⁰ broad +0.14 %). With N₁ and one r_SL fitted to CC-comb + WC-comb, 0.89 % stays in the SR. D, D\*, narrow D\*\* move together; broad D\*\* and gap share a transfer (0.63, 0.71).
- **Options.** (a1) one r_SL (leaves 0.86 % in the SR); (a2) r_SL (D, D\*, narrow D\*\*) + r_broad+gap, τ tied to their partners; (a3) one parameter per component (parameters without separate transfer).
- **Decision.** (a2), AGREED (user, 2026-11-26). **Reason.** The only residual a single r_SL leaves is broad D\*\* + gap, which have the same transfer as each other and a different one from D, D\*, narrow D\*\*.
- **Later.** r_SL prior 1.00 ± 0.05, r_bg (r_broad+gap) prior set in 4.7-b; renamed r_bg in the model code (M2-d).
- **Now in:** BBBAR_MODEL.md, sections 6.9, 6.10

### 4.6-b: τ modes: SM R(D(\*)), R(D\*\*) with LHCb for narrow states (AGREED, 2026-11-26)
- **Context.** Decay-file τ rates come from theory ratios; correcting them with measured rates would put the R(D) anomaly our analysis tests into the background. D\*\*τν lines ≈ 6 × too high; user confirmed they must be corrected with R(D\*\*).
- **Facts.** File: D\*τν, Dτν (417, 418; 4055, 4056) at R(D\*) 0.258, R(D) 0.299 (HFLAV 2016, CLN/HQET3); D\*\*τν (420-423, 4058-4061) 0.13/0.13/0.20/0.20 % (D₁/D₀\*/D₁′/D₂\*; 0.66 % per flavor, implied R 0.17-0.58, inherited from MC14; their own LLSW parameters predict R ≈ 0.06-0.10). PDG τ entries gave c 1.126 / 1.139 (B⁰), 1.115 / 1.325 (B⁺), implied R 0.31-0.35; line 418 (our signal) is 1.7 % (CC-comb) / 2.4 % (SR) of comb. HFLAV 2023 SM R(D) 0.296 ± 0.004, R(D\*) 0.254 ± 0.005; measured 0.342 ± 0.026, 0.286 ± 0.012 (ρ −0.39; × 1.155, 1.126). SM R × our light-lepton BFs: c 0.981 (418), 0.944 (417), 0.947 (4056), 0.992 (4055). R(D\*\*) theory BLR 2018 (arXiv:1711.03110 eq. 38): D₀\* 0.08 ± 0.03, D₁′ 0.05 ± 0.02, D₁ 0.10 ± 0.02, D₂\* 0.07 ± 0.01 (BL 2017: 0.08 ± 0.04, 0.06 ± 0.02, 0.10, 0.07). Only measurement: LHCb arXiv:2501.14943 R(D\*\*⁰₁,₂) = 0.13 ± 0.04 vs SM 0.09 ± 0.02 (× 1.44 ± 0.52, 3.5σ); none for broad states or from Belle (II). Belle II R(D\*) assumes 0.085 ± 0.012 with 100 % on the BF; LHCb uses theory ± 50 %. D\*\*τν with theory R: total 0.116 % (B⁰) / 0.118 % (B⁺), ≈ 0.155 % with LHCb on narrow. All τ changes: yield −1.9 / −2.3 / −2.5 %, transfers −0.38 % (→ SR), −0.58 % (→ WC-comb); corrected B⁺ τ total 2.46 % with gap vs PDG B⁺ → τνX 2.51 ± 0.44 % (table then 3.4 %).
- **Options.** D(\*)τν: (b1) SM R × light-lepton c, 15 % prior; (b2) measured PDG values (puts the tested excess into the background, partly double-counts overlapping Belle (II) data). D\*\*τν: (b3) theory R per state, 50 %; (b4) LHCb measurement for the narrow states (× 1.44, 30 %), theory for broad (50 %).
- **Decision.** b1 + b4, AGREED; the user added and confirmed the same day that the D(\*)τν correction uses the **SM** R(D), not the measured value. **Reason.** Measured τ rates would put the tested R(D) excess into the background; LHCb's R(D\*\*⁰₁,₂) is the only measurement and covers only the narrow states.
- **Later.** R values in use: D₁ 0.144, D₂\* 0.101 (± 30 %), D₀\* 0.08, D₁′ 0.05 (± 50 %). τ gap estimates (top-down R(X_c) = 0.223 ± 0.005 × inclusive − exclusive τ: B⁰ 0.26 ± 0.11 %, B⁺ 0.23 ± 0.12 %; 0.30/0.28 with HFLAV inclusive; bottom-up 0.08-0.16 %) passed to 4.7 (no τ gap, 4.7-c).
- **Now in:** BBBAR_MODEL.md, section 5.3; DECAY_TABLE_AND_PDG.md, sections 2.3, 5.8, 7.2

### 4.6-rule: `bkg_model_only` for B → Dτν (STATED by the user, AGREED, 2026-11-26)
- **Context.** Line 418 (B⁰ → D⁻τ⁺ν) is our signal; 4056 (B⁺ → D̄⁰τ⁺ν) its isospin partner.
- **Facts.** Their c after 4.6: 0.976 ± 0.146 / 0.973 ± 0.146 (SM R).
- **Options.** none, user decision
- **Decision.** The correction of B → Dτν is applied only in the BBbar model (comb and hadB), never to the signal in the SR or the final signal fit, whose rate is the measured quantity; rows flagged `bkg_model_only`. At B10 decide whether the comb part of B⁰ → D⁻τν follows the fitted R(D⁺). **Reason.** The signal rate must not be fixed by a prior.
- **Now in:** BBBAR_MODEL.md, section 5.3; DECAY_TABLE_AND_PDG.md, sections 5.8, 10.3; PART_B_PLAN.md, section 12 item 4

### 4.6-c: D\*\*ℓν targets (AGREED, 2026-11-26)
- **Context.** Which values the D\*\*ℓν lines are corrected to.
- **Facts.** Per light lepton, % (ours = PDG per flavor; HFLAV; SLME recipe): B⁰ D₁ 0.666 ± 0.051 / 0.585 ± 0.041 / 0.59; D₂\* 0.292 / 0.299 / 0.299; D₁′ 0.374 ± 0.083 / 0.258 ± 0.040 / 0.26; D₀\* 0.125 ± 0.075 / 0.117 ± 0.029 / 0.08; sum 1.457 / 1.259 / 1.229. B⁺ D₁ 0.667 / 0.630 / 0.64; D₂\* 0.397 / 0.321 / 0.321; D₁′ 0.256 / 0.278 / 0.28; D₀\* 0.135 / 0.126 / 0.08; sum 1.455 / 1.355 / 1.321. HFLAV = B⁻ products (Tables 34-37) × 3/2 ÷ fraction of full width (D₁ 0.4286 after 4.5, D₂\* × 2.52), B⁰ = B⁻/1.076. PDG averages Belle 2008 (Liventsev, arXiv:0711.3252) with Belle 2023 (Meier, arXiv:2211.09833) from overlapping data; HFLAV drops Belle 2008, rescales BaBar, adds LEP/CLEO/D0 for narrow states, combines by isospin. Ours break isospin (B⁺/B⁰ 1.00 D₁, 1.36 D₂\*, 0.69 D₁′; expected 1.076); PDG B⁰ products give D₂\* Dπ/D\*π 2.13 ± 0.47 vs 1.52 ± 0.14. D₀\*: Belle B⁰ limit (S042.418 < 4.4·10⁻⁴ → < 0.066 %) conflicts with B⁺ and older B⁰ (HFLAV χ² 11/1, scale factor 3.3); SLME's 0.08 not reproducible from one source (the same note uses 0.12-0.13 in App. C). Yield of HFLAV vs ours −0.66 / −0.46 / −1.31 %; SLME −0.79 / −0.57 / −1.53 %.
- **Options.** (c1) PDG per flavor; (c2) HFLAV isospin averages; (c3) SLME recipe values.
- **Decision.** (c2), AGREED (2026-11-26). **Reason.** PDG per flavor averages overlapping Belle data and breaks isospin; HFLAV is reproducible and the basis of the Belle II recipes.
- **Later.** D₂\* implemented with the decay file's D\*⁺π⁻ fraction 0.2669 (B⁺ 0.318, B⁰ 0.296 %); D₀\* error × 3.3 (0.126 ± 0.104 %); D₀\* aligned to 0.08 ± 0.10 % in 4.7-a. Wording of the HFLAV chain corrected 2026-12-05 (DT-checks): value = B⁻ product ÷ fraction of the full width, B⁰ = B⁻/1.076; there is no "× 3/2" for D₁/D₂\*, and "× 2.52" is not reproducible (1/0.2669 = 3.75).
- **Now in:** BBBAR_MODEL.md, section 5.3; DECAY_TABLE_AND_PDG.md, section 7.1

### 4.6-d: normalization modes D(\*)ℓν (AGREED, 2026-11-26)
- **Context.** Same question for B → Dℓν, D\*ℓν.
- **Facts.** PDG 2026 B⁰ D\*ℓν 4.90 ± 0.12, Dℓν 2.12 ± 0.06 are HFLAV's; B⁺ D̄\*⁰ℓν 5.53 ± 0.22 rests on CLEO and two BaBar results only (χ² 7.0/2, CL 3 %, no Belle/Belle II); D̄⁰ℓν 2.21 ± 0.06. Isospin (B⁺ = 1.076 × B⁰, HFLAV ± 2 % Coulomb allowance): D\* 5.27, D 2.27 (c 0.960, 0.983 instead of 1.007, 0.957). Measured B⁺/B⁰: D\* 1.129 ± 0.053, D 1.042 ± 0.042, inclusive 1.070 ± 0.052. Yield −0.23 / −0.25 / −0.40 %.
- **Options.** (d1) PDG per flavor; (d2) isospin: B⁰ HFLAV, B⁺ = 1.076 × B⁰ ± 2 %.
- **Decision.** (d2), AGREED (2026-11-26). **Reason.** PDG's B⁺ D\*⁰ℓν rests on CLEO and BaBar only (CL 3 %); isospin makes B⁰ and B⁺ fully correlated, which settles the B⁰/B⁺ semileptonic correlation left open in 4.2 (ρ = 1).
- **Now in:** BBBAR_MODEL.md, sections 5.3, 5.5; DECAY_TABLE_AND_PDG.md, section 7.1

### 4.6-impl: `override` and `tau_ratio` actions, changed rows (DONE, 2026-11-26)
- **Context.** Implementation of 4.6 (b)-(d).
- **Facts.** New actions in `pdg_match.py`: `override` (external target replaces the PDG c; PDG result kept in `pdgids` / `c_prod`) and `tau_ratio` (c = R × c_partner × BF_MC(partner)/BF_MC(line), σ_c = relative × c, optional flag); both inside the block match before the node pass. Exceptions file 100 → 134 (+24 override, +12 tau_ratio; the two piece-2 (M2) `isospin` entries of B⁰ → D₀\*⁻ℓν removed). c before → after: 366/390 0.959 ± 0.023 → 0.959 ± 0.022; 367/391 0.991 → 0.986; 3998/4025 1.007 ± 0.040 → 0.960 ± 0.029; 3999/4026 0.957 → 0.983; D₁ℓν 0.946/0.881 → 0.832/0.832; D₀\*ℓν 0.346/0.346 → 0.324 ± 0.267; D₁′ℓν 0.932/0.595 → 0.643/0.644; D₂\*ℓν 0.842/1.066 → 0.853/0.854; Dτν 1.126/1.115 → 0.976/0.973; D\*τν 1.139/1.325 → 0.944/0.946; D₁τν 1 → 0.649/0.698; D₀\*τν → 0.072/0.078; D₁′τν → 0.065/0.069; D₂\*τν → 0.150/0.161; Dπ⁺π⁻ℓν remainders 2.05/3.08 → 2.64/3.33. D\*\*τν per flavor 0.66 → 0.135 / 0.144 %. Pulls: PDG τ entries S042.390 −3.1σ, S041.499 −2.6σ, Dτν −0.65/−0.39σ (expected, SM vs measured); S042.312 +5.7 → +1.8σ, S041.419 +4.3 → +3.5σ, S041.418 −1.6 → −3.5σ, S042.311 −3.5 → −3.7σ; S041.145 +1.0σ, S041.146 −1.2σ. Yield (first order): CC-comb −2.70 % (τ −1.86, D\*\*ℓν −0.67, D(\*)ℓν −0.23, gap remainders +0.05), SR −2.91 %, WC-comb −4.06 %; transfers → SR −0.21 %, → WC-comb −1.36 %. Light-lepton b → c sums B⁰ 9.25 %, B⁺ 9.98 %. Tests: `test_real_semileptonic` rewritten; `test_real_coverage`, `test_isospin`, `test_csv_round_trip`, `test_d1_sub_decay_45`, `test_real_review_fixes` updated; 38 and 15 pass.
- **Options.** none (implementation)
- **Decision.** As above. **Reason.** 4.6 (b)-(d).
- **Later.** 4.7: D₀\*ℓν → 0.221/0.206, D₀\*τν → 0.049/0.049, D₁′τν 0.064, D₂\*τν 0.149, D\*\*τν totals 0.133 / 0.143 %; pulls moved again (4.7-impl).
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 5.7, 5.8, 7.1, 7.2

### 4.7-src: which gap recommendation (user decision, 2026-11-26)
- **Context.** Inclusive B → X_cℓν exceeds the measured exclusive sum by ≈ 2 % of B decays per flavor (the gap); release 08 fills it with non-resonant D(\*)πℓν (Goity-Roberts), D(\*)ππℓν, D(\*)ηℓν (phase space): 4.5 / 3.3 / 8.1 % of comb + hadB, 80 % on the comb ℓ side. Belle II fills it with D(\*)ππ/D(\*)η through broad D\*\*.
- **Facts.** R(D\*) note (BELLE2-NOTE-PH-2025-031 v4.2, Sec. 3.2.3, Tables 5-7), per light lepton: B⁰ Dππ 0.07 ± 0.08, D\*ππ 0.20 ± 0.10, Dη 0.86 ± 0.19, D\*η 0.86 ± 0.19; B⁺ 0.07, 0.22, 0.90, 0.90; all via D₁′/D₀\*; non-resonant D(\*)π implied 0; its D/D\*/D\*\* equal our 4.6 values within 0.015 %. Later the xwiki table (4.7-inputs) became available.
- **Options.** none, user decision
- **Decision.** Until the xwiki page is available, take the R(D\*) note as the recommendation (2026-11-26). **Reason.** Official Belle II source at hand.
- **Later.** Superseded the same day by the Belle II xwiki table "Correction of BF(B to Xc l ν) in generic MC" (HFLAV 2023 by M. Prim, version 2026-11-17), which differs in D₀\* (0.08 vs 0.12) and hence D(\*)η (0.88 vs 0.86 %).
- **Now in:** BBBAR_MODEL.md, section 5.3; REFERENCES.md

### 4.7-facts: first scouting of the gap (finding, 2026-11-26)
- **Context.** Facts for the first 4.7 options (three readers, each checked; scratchpad `p47/`).
- **Facts.** Per category (B⁰ / B⁺; current BF → R(D\*)-note value, implied c): non-resonant D(\*)π 0.276 / 0.300 → 0; Dππ 0.083 → 0.07 (c 1.43) / 0.107 → 0.07 (1.32); D\*ππ 0.191 → 0.20 (0.82) / 0.220 → 0.22 (0.84); Dη 0.217 → 0.86 (3.96) / 0.201 → 0.90 (4.48); D\*η same; gap total 0.984 → 1.99 / 1.088 (incl. D_sK) → 2.15 ("current BF" includes the 4.6 π⁺π⁻ c; file Dππ 0.049 / 0.053). D_s(\*)Kℓν outside the gap, keeps PDG c. Variant A′ (π⁺π⁻ lines at PDG c, rest filled): ≤ 0.03 % yield change, D(\*)ππℓν closures at 0σ (common c: −1.1 to +1.5σ, −2.4σ B⁺ D̄⁰π⁺π⁻). Sums with recommendation 10.26 / 10.98 % vs PDG inclusive +0.5σ, +0.7σ. With D(\*)π non-resonant at 0: S042.311 (0.364 ± 0.021 %) MC 0.196 %, S041.418 0.211 %: −8σ (PDG errors), ≈ −2.4σ with D₀\* σ; D\*π totals −1.5σ, −0.1σ; closing Dπ via D₀\* needs 0.37 % = 5.6 × the Belle B⁰ limit; missing Dπℓν 0.25 %. Yield of the recommendation as c only: +4.9 / +3.6 / +8.1 % (D(\*)η × 4: +6.2/+4.6/+10.7; D(\*)π → 0: −1.2/−1.0/−2.5); transfers → SR −1.3 %, → WC-comb +3.1 %; gap leverage afterwards 8.9 / 6.6 / 14.9 %. A common gap change refitted in CC-comb leaves 0 in SR, ≤ 0.12 % in WC-comb; unconstrained, each 25 % moves CC-comb → SR by 0.57 %. Composition residuals (SR / WC-comb after CC refit): D vs D\* 50 % −0.17 / +0.58 %; non-resonant 0 → PDG remainder (≈ 0.3 %) +0.14 / +0.41 %; η vs ππ 50 % −0.07 / +0.24 %. τ gap (R(D\*) note Table 7): 0.322 ± 0.076 (B⁰), 0.334 ± 0.082 % (B⁺), cocktail 1/8 Dππ, 3/8 D\*ππ, 3/8 D\*η, 1/8 Dη (its f and luminosity columns contradict); carried by broad D\*\*τν lines (D₀\*τ 1/4, D₁′τ 3/4: c 421 0.072 → 0.692, 422 0.064 → 1.272, 4059 0.078 → 0.719, 4060 0.069 → 1.320) it adds +0.6 / +0.7 / +0.9 %, transfers +0.09 / +0.26 %; leaving it out leaves 0.23 % in the SR. Prior widths available: 0.22 (Table 6 errors, 22 % on D(\*)η), 0.43 (50 %, authors Q84), 0.86 (100 %, reviewer, SLME MC16rd 0.88 ± 0.88, 0.92 ± 0.92). Size hints: R(X) data pull the gap ≈ −10 %; R(D(\*)) fits see little D(\*)ηℓν; the D(\*)ηℓν analysis expects limits 7-8·10⁻⁴ per mode.
- **Options.** First options were based on the R(D\*) note; replaced by the revised options after the new inputs (4.7-a..d).
- **Decision.** Input only. **Reason.** –
- **Now in:** BBBAR_MODEL.md, sections 6.10, 6.11 (residuals, hints); DECAY_TABLE_AND_PDG.md, section 7.3 (variant A′)

### 4.7-inputs: xwiki page, Prim slides, dedicated decay files (finding, 2026-11-26)
- **Context.** New inputs from the user the same day.
- **Facts.** xwiki "Correction of BF(B to Xc l ν) in generic MC" (SLMissing / MC Samples WG1; last modified by R. van Tonder 2026-11-17; printed by the user), HFLAV 2023 by M. Prim, B± / B⁰ per light lepton: D 2.27/2.11, D\* 5.27/4.90, D₁ 0.64 ± 0.10 / 0.59 ± 0.10, D₀\* 0.08 ± 0.04 / 0.08 ± 0.03, D₁′ 0.28 / 0.26 ± 0.04, D₂\* 0.32 / 0.30 ± 0.03, Dππ 0.07 ± 0.09 / 0.07 ± 0.08, D\*ππ 0.22 / 0.20 ± 0.10, D_sK 0.030 ± 0.013, D_s\*K 0.029 ± 0.019, Dη = D\*η 0.92 ± 0.15 / 0.88 ± 0.14, X_c 11.05 ± 0.16 / 10.27 ± 0.15 % (= D(\*)ηℓν note Table 4.4, which quotes ± 100 % on D(\*)η). Text: non-resonant D(\*)πℓν "not much space … mask … fill the gap with … D(\*)η … purely a guess … 100 % uncertainty"; room quoted (0.03 ± 0.09) % Dπ, (−0.11 ± 0.11) % D\*π, computed with HFLAV 2018/2021 D₀\* (0.42/0.39 %); with HFLAV 2023 D₀\* (0.08 %) the same subtraction leaves ≈ 0.19 % (B⁰ → D̄⁰π⁻ℓν): the zero argument predates the D₀\* update. Prim slides (indico 12225, GapUpdate.pdf, preliminary): HFLAV 2021 → 2023 (B⁰ Dℓν 2.24 → 2.11, D\*ℓν 5.11 → 4.90, D₀\* product 0.280 → 0.084); Goity-Roberts to 0 ("epsilon BR absorbed into gap"); gap via `D_0*-gap → D⁻η`, `D'_1-gap → D\*⁻η` (LLSW), D(\*)ππ possibly via D(\*)(2S); 25/75 Dη : D\*η considered and taken out; not in release 08. Dedicated decay files (basf2 main `decfiles/dec`, commit 7bae88bf, checked 2026-11-26): 1196700001/02 (D₁′ → Dππ/D\*ππ), 1196700003/04 (D₀\*), 1196708000 (D₁′ → D\*⁻η), 1196708001 (D₀\* → D⁻η), B⁺ 12967000xx; LLSW 0.68 −0.2 0.3; e/μ 50/50; ππ charge split 3:2:2 as our file; one B gap mode, other generic (VSS_BMIX signal convention) → gap ⊗ generic, usable for comb in principle; τ-gap files 1196300001/04, 1196308000/01. MC16rd versions exist only as FEI-skimmed uDSTs (skim 11180500); no MC16rd τ-gap samples. D(\*)η final states cannot feed measured exclusive Dπℓν totals (extra η products).
- **Options.** none
- **Decision.** Adopt the xwiki table as the recommendation (see 4.7-a). **Reason.** Official, newer than the R(D\*) note.
- **Now in:** REFERENCES.md (xwiki, Prim slides); BBBAR_MODEL.md, sections 5.3, 6.12 (decay files)

### 4.7-a: gap rates (AGREED 2026-11-26; DONE 2026-11-26)
- **Context.** Rates of the gap lines.
- **Facts.** See 4.7-facts, 4.7-inputs. The only conflict of the recipe with measurements is the non-resonant D(\*)πℓν (the measured Dπℓν totals).
- **Options.** First version: R(D\*)-note values (D(\*)η 0.86/0.90 %, D₀\* 0.12). Revised (a): xwiki rates: non-resonant D(\*)π = 0 (masked), D(\*)η 0.88 / 0.92 %, D(\*)ππ to the totals keeping the PDG-measured π⁺π⁻ lines (variant A′), D_s(\*)Kℓν at PDG c, D₀\*ℓν aligned to 0.08 %.
- **Decision.** Revised (a), AGREED (user, 2026-11-26). **Reason.** Follows the official Belle II recommendation; the conflict with measured Dπℓν totals is covered by a nuisance (4.7-c) and raised with SLME by the user (`docs/SLME_NONRESONANT_DPILNU_NOTE.md`, added 2026-11-26).
- **Later.** D₀\*ℓν kept at ± 0.10 % (± 0.10 instead of the xwiki ± 0.03/0.04). SLME reply 2026-11-30 gave the HFLAV 2023 residuals used for the ν_nonres range (M2-e). Open with SLME: 0.08 or 0.126 % D₀\*.
- **Now in:** BBBAR_MODEL.md, section 5.3; DECAY_TABLE_AND_PDG.md, section 7.3

### 4.7-b: r_broad+gap prior (AGREED, 2026-11-26)
- **Context.** 4.6-a left the prior of r_broad+gap to 4.7.
- **Facts.** Implied by the gap width: 0.22 (R(D\*) note Table 6 errors), 0.43 (50 %, its authors, Q84), 0.86 (100 %, reviewer and SLME MC16rd; 0.86 = 100 % × gap/(broad + gap)).
- **Options.** 0.22; 0.43; 0.86 (lognormal).
- **Decision.** 1.0 ± 0.86 lognormal, AGREED. **Reason.** Follows the 100 % the xwiki text assigns to the gap modes; costs nothing if CC-comb and WC-comb constrain the parameter (checked by the Fisher run of B4).
- **Later.** Model code (M2-d): lognormal with median 1, σ_ln = ln 1.86 = 0.621 (a mean-1 reading would move the centre to 0.76).
- **Now in:** BBBAR_MODEL.md, section 6.10

### 4.7-c: gap composition nuisances, no τ gap (AGREED, 2026-11-26)
- **Context.** Composition changes that a common r_broad+gap does not absorb, and the τ gap.
- **Facts.** Residuals (SR / WC-comb): D vs D\* 50 % −0.17 / +0.58 %; non-resonant 0 → measured remainder +0.14 / +0.41 %; η vs ππ 50 % −0.07 / +0.24 %. τ gap via broad D\*\*τν carriers +0.6 / +0.7 / +0.9 % yield, 0.23 % left in the SR if omitted; carriers' D± content differs from the cocktail's.
- **Options.** First version included a τ gap (via D\*\*τν carriers or dedicated samples). Revised (c): rate-conserving nuisances D/D\* ± 50 %, non-resonant D(\*)π 0 ↔ measured remainder, η/ππ ± 50 %; no τ gap.
- **Decision.** Revised (c), AGREED. No τ gap: user, "a minor effect, absorbed by the other parameters; the simplest treatment first". **Reason.** The τ gap is small and broad.
- **Later.** Implemented as k_dds, ν_nonres, k_etapipi (M2-e); η/ππ as additive shift (multiplicative form rejected), D/D\* on all gap lines (η-pair-only rejected); k_etapipi range [0, 1.599] (M6.7, 2026-12-05).
- **Now in:** BBBAR_MODEL.md, section 6.11

### 4.7-d: gap kinematics: rates only plus a shape nuisance (AGREED, 2026-11-26)
- **Context.** Phase-space gap lines vs the D\*\*-mediated model.
- **Facts.** Release 08 has only phase-space gap lines (no η/ππ channel in the D₀\*, D₁′ tables). Resonant model: efficiencies +40-80 % (D(\*)ππ), +11-19 % (D(\*)η) at preselection (R(X) note Table 5.2); the D(\*)η resonant model lives in the broad BW tail (thresholds 2.41-2.56 GeV above the poles), so it depends on the lineshape. Ntuples identify gap B decays by truth but store no comb-B kinematics (`B0_mcMomTransfer2` is the own B only, 0 for comb); a proxy reweighting in reconstructed p\*_ℓ, p\*_D with generator-level maps is possible now. MC16rd dedicated samples only FEI-skimmed.
- **Options.** (d) rates only plus a shape nuisance from a proxy reweighting, with follow-ups (ask SLME for unskimmed MC16rd mdst; truth four-vectors at the next reprocessing).
- **Decision.** (d), AGREED. **Reason.** No usable dedicated samples and no comb truth kinematics now.
- **Later.** Implemented as s_gap with toy generator maps (M3, 2026-12-01; prior 0 ± 1); see 4.7-M3 for the corrected kinematic quotes.
- **Now in:** BBBAR_MODEL.md, section 6.12; NEXT_REPROCESSING.md, "Added 2026-11-26"

### 4.7-impl: gap overrides and changed rows (DONE, 2026-11-26)
- **Context.** Implementation of 4.7 (a).
- **Facts.** `override` accepts 0 (masking). Exceptions file 134 → 166 (+40 override: 16 non-resonant lines at 0, 8 D(\*)η, 16 D(\*)ππ π⁰; the 8 piece-2 (M2) `force_class` entries of the non-resonant lines removed; the two D₀\*ℓν overrides changed to 0.08 ± 0.10 %); each reason names the xwiki table. c: non-resonant 1 → 0; 387/388 → 4.055 ± 4.055; 4022/4023 → 4.577 ± 4.577; 380/381 → 0.523 ± 0.598; 384/385 → 1.064 ± 0.532; 4012/4013 → 0 ± 3.0 (π⁺π⁻ line already fills 0.07 %); 4016/4017 → 1.000 ± 0.455; D₀\*ℓν 0.324 → 0.221 / 0.206 (± 0.276 / 0.257); D₀\*τν 0.072/0.078 → 0.049/0.049. Sums B⁰ 10.26 %, B⁺ 11.04 % (xwiki 10.27, 11.05). Pulls (PDG errors only): S042.311 −3.7 → −9.4σ, S041.418 −3.5 → −9.9σ (the known tension), S042.312 +1.8 → −1.5σ, S041.419 +3.5 → −0.1σ. Yield (first order): CC-comb +4.6 % (D(\*)η +6.0, non-resonant −1.2, D₀\* −0.2), SR +3.3 %, WC-comb +7.5 %; transfers → SR −1.3 %, → WC-comb +2.9 %. Tests `test_real_semileptonic`, `test_real_coverage` updated; 38 and 15 pass. Toy note: gap σ_c are documented but not drawn (carried by r_bg and the composition nuisances).
- **Options.** none (implementation)
- **Decision.** As above. **Reason.** 4.7 (a).
- **Later.** Pull history of S042.311 / S041.418 over pieces: −1.6 (S041.418 before 4.6) → −3.5 → −9.9σ; S042.311 −3.5 → −3.7 → −9.4σ; ≈ −1.1σ with the D₀\* uncertainty included.
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 6.1, 7.3; BBBAR_MODEL.md, section 5.5 (not drawn)

### 4.8-facts: form-factor scouting (finding, 2026-11-26)
- **Context.** 4.1-4.7 change only rates; FF of the EvtGen models set q², p_ℓ, p_D spectra and thus the BDT-region and p_D_l shares. HAMMER weights keep each mode's rate (shape only). Three readers (scratchpad `p48/`).
- **Facts.** Generator models equal to Table 4.6 of the D(\*)ηℓν note. Targets: BLPRXP = arXiv:2206.11281 (not 2206.11282, the Λ_b paper), Table VII, 9 eigen-NPs, one set for D, D\*, ℓ, τ, R(D) 0.288(4), R(D\*) 0.249(1); BLR = arXiv:1711.03110 Table V: narrow 0.70 ± 0.07, −1.6 ± 0.2, −0.5 ± 0.3, 2.9 ± 1.4 (generator no central change); broad 0.70 ± 0.21, +0.2 ± 1.4, 0.6 ± 0.3 vs generator 0.68, −0.2, 0.3 (ζ′ changes sign, ζ₁ doubles). Practice: D(\*)ηℓν note HAMMER v1.4.1, NPs FF_BLPRXP_combined (9), FF_BLR_narrow_combined (4), FF_BLR_broad_bkg (3), FF_BLR_broad_signal (3), MCAmbulance without systematic; R(X) note ± 1.5σ for broad D\*\* and gap plus generator → BLPRXP difference. Sizes: R(D\*) note Table 44 D(\*) FF 0.14 %, D(\*\*) FF 1.3 % of R(D\*); D(\*)ηℓν note Table 6.6 b → c FF 0.21-0.45 %, signal D\*\* FF 5.3-7.2 %; R(X) Tab. 7.3 FF total 7.9 % (D\*ℓν model 4.6, broad 2.5, gap 1.8). HAMMER 1.4.1 in basf2 externals v02-04-01 (light-2609-luna), no basf2 module, not installed here. Our code: no FF reweighting; `fitting.py` has normfactor, normsys, staterror, no shape modifier. Truth: no true four-vectors; `B0_mcMomTransfer2` = true q² of own B (0 for comb); other B only unsigned daughter lists. Reweightable now: own-B Dℓν exactly from q²; Dτν, D\*ℓν/τν, narrow D\*\* only q² marginal; broad D\*\* not; comb and tag side not (only a proxy, as 4.7-d). Size for the BBbar model (helicity amplitudes, D\*ℓν in Υ(4S) frame; decay-file BGL h_A1(1) 0.86-0.91, R1(1) 1.18-1.29): CLN fits as BLPRXP proxy change the lepton fraction above p\*_ℓ 0.8-1.2 GeV by +0.5 to +1.4 % (HFLAV 2019) or +1 to +3 % (HFLAV 2016); Dℓν ≤ 0.25 %; yields 0.1-0.3 % (CC-comb, SR), 0.2-0.6 % (WC-comb); transfers ≈ 0.1-0.3 % / 0.2-0.6 % (up to ≈ 1 % if the HFLAV 2023 BGL fits are right; their convention could not be reproduced: factor 2-3 uncertainty until HAMMER is run). Broad D\*\*: ≈ −1 % lepton fraction, ± 1.5σ up to ≈ 10 %, × share 1.3-3.5 % → 0.05-0.2 %, mostly inside r_broad+gap. D(\*)τν CLN → BLPRXP < 0.1 %. FF effects subleading (cf. 4.6 0.2-1.4 %, 4.7 1.3-2.9 %).
- **Options.** First version (2026-11-26) listed four "abnormal findings" with options built on them; revised after the user's inputs (4.8-revised).
- **Decision.** Input. **Reason.** –
- **Now in:** DECAY_TABLE_AND_PDG.md, section 2.3 (models); REFERENCES.md (targets); BBBAR_MODEL.md, section 6.14 (size)

### 4.8-F1: HAMMER in practice: own B vs other B (finding, 2026-11-27)
- **Context.** User input 1: HAMMER is usually applied to signal; the WG asks for it on the SR signal templates after the BBbar/K_L study, which should hand over global weights.
- **Facts.** Signal: standard. Own-B normalization and backgrounds are reweighted with their own FF NPs everywhere: R(D\*) note Table 32 (D(\*)ℓν/τν → BLPRXP, all D\*\* → BLR, 4 NPs, 1.3 %); D(\*)ηℓν note (FF_BLR_broad_bkg, FF_BLR_narrow_combined for background D\*\*, decorrelated from signal D\*\*); R(X) note Table 6.4; Belle II 2401.02840, 2504.11220; Belle 1507.03233, 1904.08794 (ISGW → LLSW). Other B (comb, tag side): no Belle II note or paper applies HAMMER; generic BB̄ handled with free normalizations and empirical reweightings (R(X) "BB background reweighting" in (p_ℓ, M_X); R(D\*) sideband reweighting, later dropped). Softer precedents: Belle 1507.03233 applies D\*\* and D(\*)ℓν FF weights to the generic b → c "background MC"; the R(D\*) note's gap section notes truth changes to one B move the BB̄ template.
- **Options.** none
- **Decision.** The user's view holds for comb; own-B backgrounds are reweighted like the signal. **Reason.** As found.
- **Now in:** BBBAR_MODEL.md, section 6.14; PART_B_PLAN.md, section 12 item 5

### 4.8-F2: MCAmbulance masses and widths (finding, 2026-11-27)
- **Context.** User input 3: the WG recommends MCAmbulance for D\*\*ℓν; which widths and which variables does it need?
- **Facts.** github.com/Herren/MCAmbulance HEAD 70dd2da (2026-09-15), arXiv:2602.18378. README (line 9) says masses/widths are basf2 evt.pdl defaults and links `main`; `defaults.py` holds release-09 values (D₀\* 2349/221 and 2300/274 MeV, equal to rel08; D₁′ 2427/314), not `main` (D₀\* 2343/229, D₁′ 2412/314) and not rel08 (D₁′ 2427/384 MeV; `Samples/dec/evt_rel08.pdl` byte-identical to release-08-00-00). For the two-body channels in our file the lineshape cancels per event; mass and width enter a global constant (`semileptonic.py` 110-122): D₁′ℓν weights come out 0.960 (e, μ) / 0.981 (τ) × the right ones; D₀\* exact (1.00000). Correction is large: B⁰ D₁′eν ⟨m⟩ 2.567 → 2.447 GeV, fraction above 2.8 GeV 18 → 5 %, weights 2.05 at 2.2 GeV to 0.07 at 3.5 GeV (D₁′μ). Inputs per event: true D\*\* mass (MCParticle mass, not rebuilt, because of PHOTOS), B charge, D\*\* type, lepton flavor (τ for τ modes); no q², no FF parameters (LLSW defaults 0.68 −0.2 0.3 = lines 369/370). Not covered: narrow D₁, D₂\* (paper: 2-5 % q² effects, 10-20 % at low q² for τ), PHSP and Goity-Roberts lines; hadronic B → D\*\*X (623-624, 737-742, 4182-4183, 4316-4321) must not be reweighted (lepton sibling required). EvtGen mass range (cms-externals mirror): upper edge M + 15Γ, `max_Dm` sets only the lower edge, so our broad lineshapes are not truncated (earlier open question closed).
- **Options.** Renormalize the D₁′ℓν weights, or set `m_nom`/`g_nom` to rel08; question to the developer optional.
- **Decision.** Not a blocker; renormalize (or rel08 values) at B10. **Reason.** A constant −4 % / −2 % on D₁′ℓν only.
- **Now in:** PART_B_PLAN.md, section 12 item 6; NEXT_REPROCESSING.md, "Added 2026-11-27"; REFERENCES.md

### 4.8-F3: `B0_mcDaughter_0_M` is not the D\*\* mass (finding, user agreed 2026-11-27)
- **Context.** User input 4: is `B0_mcDaughter_0_M` equal to `mcDaughter(0, M)`?
- **Facts.** basf2 release-08-00-00 and 08-02-06 sources (identical): the alias is `daughterMCInvariantMass(0)`, the mass of the MC match of reconstructed daughter 0 (the D⁻); `mcDaughter(0, M)` is the generator mass of the first MC daughter of the B's match (the D\*\* in D\*\*ℓν, a B in comb). They agree for signal and D⁻ℓν only. The name misleads because siblings `mcDaughter_0_PDG`, `mcDaughter_1_PDG` do use MC daughters. `mcDaughter(0, M)` = `mcDaughter(0, InvM)` for MC-built particles.
- **Options.** none
- **Decision.** Add `mcDaughter(0, M)` at the next reprocessing; keep the present variable under a new name. **Reason.** MCAmbulance needs the D\*\* mass.
- **Now in:** NEXT_REPROCESSING.md, "Added 2026-11-27"; BBBAR_MODEL.md, section 7

### 4.8-revised: reading of the four first-version "abnormal findings" (finding, 2026-11-27)
- **Context.** User inputs 1-2 (HAMMER usually on signal; pyhf workspace preliminary, a missing modifier is a to-do).
- **Facts.** (1) Signal (CLN, 418) and normalization (BGL, 367/391) FF families differ; (2) workspace lacks modifiers; (3) MCAmbulance width (4.8-F2); (4) reprocessing list needed.
- **Options.** none
- **Decision.** (1) not an anomaly: removed by the planned HAMMER reweighting of the SR templates to BLPRXP; (2) to-do items; (3) constant −4 % / −2 % on D₁′ℓν, renormalize, not a blocker; (4) still needed, now with MCAmbulance inputs. **Reason.** User inputs.
- **Now in:** PART_B_PLAN.md, section 12; NEXT_REPROCESSING.md

### 4.8-Q: why HAMMER on the signal B and not on the other B (user question, 2026-11-27)
- **Context.** Both B feed comb.
- **Facts.** Analyses reweight the signal-side B because signal, normalization and own-B D\*\*ℓν templates are separated by FF-dependent shapes (first-order effect on R(D)). The other B is skipped for practical reasons: with hadronic FEI the tag is hadronic (no FF); a semileptonic other B appears only in misreconstructed background, diluted and absorbed by free normalizations; its truth tree is rarely stored. In our untagged analysis the second argument fails and the third only partly: the comb lepton comes from the other B's semileptonic decay in 38 / 34 / 76 % of comb (CC-comb / SR / WC-comb), and |p\*_ℓ| enters p_D_l. The effect is small now by size (0.5-1.4 % on the lepton fraction above 0.8-1.2 GeV).
- **Options.** none
- **Decision.** The consistent rule is to weight every semileptonic decay of the event. **Reason.** An FF weight is a property of the decay.
- **Now in:** BBBAR_MODEL.md, section 6.14

### 4.8: form-factor and lineshape weights: global, not in the BBbar model now (AGREED, 2026-11-27)
- **Context.** Is the FF correction a parameter or nominal weight of the BBbar model, a global correction for all semileptonic components, or deferred?
- **Facts.** 4.8-facts, 4.8-F1..F3, 4.8-Q. Comb FF effects 0.1-0.6 % on the transfers (possibly × 2-3), broad D\*\* mostly inside r_broad+gap.
- **Options.** All keep HAMMER and MCAmbulance on own-B components as the global SR step. (a) no comb FF or lineshape weights in the BBbar model now, covered by r_SL, r_broad+gap and the kinematic tuning, size checked in B4; store MCAmbulance inputs and four-vectors for both B at the next reprocessing; (b) as (a) plus explicit shape-only comb FF nuisances now (proxy maps in p\*_ℓ, p\*_D): adds parameters below the existing priors; (c) as (a) but own-B truth only at the next reprocessing.
- **Decision.** (a), sharpened, AGREED (2026-11-27): FF (HAMMER: BLPRXP for D(\*)ℓν/τν, BLR for D\*\*) and lineshape (MCAmbulance: D₀\*, D₁′) weights attach to decays, not to the candidate's role; once truth exists they apply to every semileptonic B decay of the event (event weight = product over the two B), in all regions, set up with the SR HAMMER step (B10). Nothing to implement in piece 4. **Reason.** No precedent for HAMMER on the other B; effect subleading next to 4.6/4.7 and inside the existing priors; (b) against the "simplest first" rule of 4.7; storing truth for both B is cheap and the MCAmbulance correction on broad D\*\* is large in m.
- **Later.** Follow-ups: B10 to-do list, reprocessing items (2026-11-27), B4 size check.
- **Now in:** BBBAR_MODEL.md, section 6.14; PART_B_PLAN.md, section 12 items 5-7; NEXT_REPROCESSING.md

### 4.8-todo: SR to-do list from 4.8 (recorded, 2026-11-27)
- **Context.** Development items for the SR fit (B10), not anomalies.
- **Facts.** HAMMER on signal and own-B templates: D⁻τν, D⁻ℓν, D\*τν, D\*ℓν → BLPRXP (9 eigen-NPs, one set for ℓ and τ); D\*\*ℓν/τν → BLR (narrow 4, broad 3 NPs); MCAmbulance on D₀\*/D₁′ ℓν/τν; same weights on own-B components in CC-comb and WC-comb and, once stored, on the other B. Workspace: normfactor or prior for D\*\*ℓν and the gap (then staterror only in μ, absent in e), FF eigen-NPs as histosys, BBbar eigen-NPs of 4.1, the `bkg_model_only` rule. Truth for own-B HAMMER on D\*, D\*\*, τ modes (angles, τ daughters).
- **Options.** none
- **Decision.** Carried to B10. **Reason.** –
- **Now in:** PART_B_PLAN.md, section 12

### 4.1-4.4 rows: decision-table values updated at the end of piece 4 (record, 2026-11-27)
- **Context.** Section 13 restates the 4.1-4.4 decisions (full records in sections 5-8, other extract).
- **Facts.** 4.1 (c1): unitarity comparison k = 1.10 (B⁰) / 1.13 (B⁺) with exclusive-line loss 4.75 / 5.59 % after 4.5-4.7 (2026-11-27); was 1.11 / 1.14 on 2026-11-24. 4.2: B⁰/B⁺ semileptonic correlation set in 4.6-d (ρ = 1); effect transfer → SR ≈ 0.38-0.40 %, → WC-comb ≈ 0.8-1.0 %, yield 1.3 → ≈ 1.9 %. 4.3: ε = 0.2 ± 0.2, R = 6.0 (B⁰) / 7.5 (B⁺). 4.4: θ = −0.35 ± 0.35; closure checks MC/measured 2.95 ± 0.40, 0.61 ± 0.15, 0.44 ± 0.08, 3.3 ± 1.2.
- **Options.** see the 4.1-4.4 entries
- **Decision.** see the 4.1-4.4 entries. **Reason.** –
- **Later.** BBBAR_MODEL 5.4 now quotes k = 1.10 / 1.13 (was 1.114 / 1.138 until 2026-11-27) and the unitarity N₁ = 1.134 / 1.170.
- **Now in:** BBBAR_MODEL.md, sections 5.2, 5.4, 6.4, 6.6, 9; BBBAR_FIT.md, section 8

### Piece 4 finding: semileptonic gap-line totals not reconciled (finding, 2026-11-27)
- **Context.** Two tables of the piece-4 record give different "current" B⁰ gap rates.
- **Facts.** Recipe table ("before" column) Dππℓν 0.057 %; 4.7 per-line table "current BF" 0.083 % (lines 379-381). D\*ππ 0.191 and Dη, D\*η 0.217 each agree.
- **Options.** none.
- **Decision.** Left unreconciled in the record (superseded: after 4.7 the Dππ total is the xwiki 0.07 %). **Reason.** Only the pre-4.7 "before" value differs; no effect on the current model.
- **Later.** Traced 2026-12-05 (MM8): the per-line values are BFs with the c then in place, not file BFs (file B⁰ Dππ 0.049, D\*ππ 0.245 %; B⁺ 0.053 / 0.263 %).
- **Now in:** BBBAR_MODEL.md, section 5.3 (current Dππℓν 0.07).

### 4.7-M3: correction of the 4.7 kinematic quotes (finding, 2026-12-01)
- **Context.** Model-code point M3 checked the 4.7 (d) kinematic statements taken from the notes.
- **Facts.** Generator-level toy (release-08 phase space vs dedicated files): true M_X median 2.54 / 2.76 GeV (resonant Dη / D\*η) and 2.42-2.46 GeV (resonant D(\*)ππ) vs 3.20 / 3.30 and 3.64-3.71 GeV phase space (shift 0.5-0.6 GeV η, 1.2 GeV ππ); the notes' "M_X peak 2.1-2.2 vs 2.6 GeV" must be reconstructed M_X or a mode mixture. q² > 4 GeV² fraction is larger in the resonant model (Dη 12 vs 9 %, D(\*)ππ 16-18 vs 2-3 %), so "3 % vs 15 %" can only mean phase space 3 % vs resonant 15 % (D(\*)ππ). The private notes could not be checked.
- **Options.** none
- **Decision.** Quotes corrected; conclusion of 4.7 unchanged. **Reason.** – Correction note added to point 4.7 of the piece-4 record (also recorded as M3-4.7fix).
- **Now in:** BBBAR_MODEL.md, section 6.12

## 6. Model code (M1-M3)

Coding points of step B1: line lookup and model classes (M1), parameterized weights (M2), the gap-shape proxy s_gap (M3). Code comments that cite "M1 fact N" or old section numbers refer to these entries (M1-a … M3-limits) and to M4.1 below.

### MC-csv: csv_output moved to the repository root; truth summary refreshed (DONE, 2026-11-28)
- **Context.** Housekeeping on the day the order was agreed.
- **Facts.** `Notebooks/Plotting/csv_output/` moved to `csv_output/` (user's request; paths updated, outputs
  unchanged). `truth_b_decays_summary.csv` (dated 2026-11-20) refreshed with the current c: lower-vertex D± X
  after c B⁰ 45.35 → 46.64 %, B⁺ 7.35 → 6.67 %; N₂/r_s fit unchanged. First-order consequence for 4.3: the
  BaBar-matching ε became about 0.46 (B⁰, was 0.40) and 0.17 (B⁺, was 0.13) on the D± numbers (redone in M2:
  0.465 ± 0.158 / 0.172 ± 0.064).
- **Options.** none, user decision.
- **Decision.** Move and refresh. **Reason.** User's request; the summary predated the current c.
- **Now in:** BBBAR_MODEL.md, sections 6.4 (ε evidence) and 7 (truth summary "refreshed 2026-11-28").

### M1: line lookup and model class per B decay (overview) (AGREED and DONE, 2026-11-30)
- **Context.** Every piece-4 weight acts on a class of B decays; M1 turns one B decay of an event (side, b_abs,
  7-slot daughter list) into its decay-file row, nominal c and class. The old tuning had none (key `dmID`).
- **Facts.** Five agents, every BF and yield number recomputed by an independent script (agreement 0.1 point;
  scratchpad `m1/`). Seven facts, recorded under M1-a ... M1-d below. Fact 6 gave the share table by class
  (B decays from truth, yield per region and table, raw / with nominal c).
- **Options.** M1-a (one option), M1-b (i)-(iii), M1-c (i)-(ii), M1-d (i)-(ii), presented 2026-11-30.
- **Decision.** M1-a, M1-b (i), M1-c (i), M1-d (i), AGREED 2026-11-30 (user). DONE the same day:
  `ModelTable` (`classify_table_rows`, `m_param`, `m_draw`), `classify_lists`, `classify_side`,
  `classify_samples` (scope parameter), `classify_mode_tables`, `class_shares`; 9 tests in
  `test_bbbar_model.py` (38 + 15 older tests pass); all 16 × 9 cells of the fact-6 table reproduced to the 0.05
  rounding.
- **Later.** 14 tests after M2, 15 after M3 (16 later).
- **Now in:** BBBAR_MODEL.md, sections 3.2 (share table), 4.2, 4.3, 5.5, 8.

### M1-a: key of the lookup and precedence of the classes (AGREED and DONE, 2026-11-30)
- **Context.** Which key finds the decay-file row of a B decay, and how a row gets exactly one class.
- **Facts.** (1) The pieces exist: `decay_table.classify_decays` (exclusive or PYTHIA), `mode_key` of the stored
  order without trailing photons in `pdg_match.table_lookup`; every exclusive decay of the 12 tables (932,590 of
  1,547,040 weighted candidates) finds its row, and the classifier's line is in the row's `dec_lines` for 100 % of
  the weight. (2) `dmID` cannot be the key: sign loss merges different signed daughter sets for 19.6 % of the
  yield (e.g. 52790073 = D\*⁻K̄⁰D⁺ and D\*⁻K⁰D⁺), 28 rows overflow int64, ≥ 2 photons on 1.9 % of the yield.
  (3) Anti-B rows: B⁻ line 5892 c 0.194, partner 4345 c 0.494, same BF × c, because the B⁻ block swaps the two BFs
  (decay-file issue 1.3); `cp_transfer` handles it, so the c must be read from the decay's own row. (5) Full or
  truncated 7-slot lists: 5.0 % of the yield, all PYTHIA (longest exclusive line has 6 daughters; photons always
  last in truth); N₁ → N₂ changes in 2 of 20,503 truth decays when cut at 7 slots; class changes ≤ 0.055 % of any
  table's yield. (6) With the precedence every row with BF > 0 has exactly one class.
- **Options.** only the proposed lookup and class map (no alternative recommended).
- **Decision.** Key (signed flavor, `mode_key`), c from the own row (not the partner, not `dmID`); precedence
  veto → semileptonic → inclusive → measured (by `how`) → θ family → N₂ D_s class → N₂ → N₁ → charmless;
  truncated lists classified by stored content and flagged; ψ(3770) lines in N₂ (593/594 stay measured, isospin
  c 0.503); b → u W(→ cs̄) lines in N₁ by content; B⁰ → D_sD_s in the D_s class; D_s(\*)Kℓν fixed PDG c, no
  parameter (B⁺ only, 0.03 % of the yield); X_uℓν (0.37 %), charmless τ and X_s (≈ 0) weight 1, no parameter,
  not under the slope a. User decision. **Reason.** The table key has none of the `dmID` problems and reproduces
  every exclusive decay.
- **Later.** While implementing, the θ "direct" share first used D± or D\*±; 4.4 says D± (411) only (10 direct,
  14 rest rows); corrected before any result was recorded (2026-11-30). Flavor-unknown rule changed the same day
  (M1-flavor).
- **Now in:** BBBAR_MODEL.md, section 4.2 (and 4.3 for PYTHIA decays).

### M1-flavor: flavor-ambiguous final states with different c (DONE, 2026-11-30)
- **Context.** A neutral exclusive B decay listed in the same daughter order in both blocks cannot be assigned a
  flavor by the classifier; the first implementation took the B⁰ row with a warning if the B̄⁰ row had another c.
- **Facts.** Fact 4: exclusive flavor-unknown decays are 0.33 % of the yield (57 modes, equal c in both rows);
  PYTHIA neutral decays never have a flavor (42 % of the neutral yield), which ε does not need. Finding: 515
  neutral final states are truly ambiguous; 509 have equal c, 6 differ: ρ⁻b₁⁺ / ρ⁺b₁⁻ (1810, 1811 / 3620, 3621:
  c 1 vs 0.234, half_limit), π∓K±K̄⁰ (1075, 1076 / 2885, 2886: node 3.11 vs 1), K∓K\*⁰π± (1215, 1217 / 3025, 3027:
  node 0.641 vs 1); all charmless, BF ~ 10⁻⁶, none in the 12 sample tables.
- **Options.** (a) B⁰ row with a warning (first implementation); (b) BF-weighted mean of the two rows.
- **Decision.** (b), user decision: c = (BF_B·c_B + BF_B̄·c_B̄)/(BF_B + BF_B̄) with exact decay-file BFs
  (`bbbar_model._flavor_mean`); class and toy rule those of the B⁰ row; test on ρ⁻b₁⁺ (mean of 1 and 0.234);
  share table unchanged. **Reason.** The decay comes from either flavor in proportion to its BF, so this is the
  exact rule.
- **Now in:** BBBAR_MODEL.md, section 4.2.

### M1-b: which σ_c the toys draw (AGREED and DONE, 2026-11-30)
- **Context.** Fact 7: the records were silent or contradicted each other on which σ_c the toys draw.
- **Facts.** Every unmeasured hadronic line has c = 1 ± 1 in the table (piece-3 point 3.3) while 4.1 does not
  draw the N₁/N₂ lines (they carry σ on 8.2 % of the yield, 212 rows; the charmless lines to draw are 0.005 %).
  The 4.1 list predates `override` and `ratio`; the PDG-measured gap π⁺π⁻ lines 379/403, 383/407, 4011/4038,
  4015/4042 are `exact`/`node`; broad D\*\*ℓν has σ_c (e.g. D₀\* 0.221 ± 0.276) besides the 86 % r_broad+gap
  prior; half_limit N₁/N₂ lines (4319 D̄₁⁰ρ⁺ c 0.188, 523-526, 2090); 22 N₁/N₂ rows (0.012 % of the yield; 449,
  458, 459, 495, 737, 4080, 4108, …) feed a node remainder computed with them at c = 1.
- **Options.** (i) draw by class as in the decision; (ii) also draw the broad D\*\* σ_c (double counting with
  r_broad+gap); (iii) do not draw the r_SL-class σ_c (loses the D/D\*/D\*\* composition in the transfers, which
  matters for CC-comb → WC-comb).
- **Decision.** (i), user decision: drawn = measured hadronic (exact, product, nonres, isospin, external; node
  lines through their inputs), r_SL lines, τ lines (R and partner separate), charmless lines (1 ± 1 or limit/2 ±
  limit/2, truncated at 0); not drawn = N₁/N₂ lines (half_limit and limit included; weight N × c), broad D\*\* and
  all gap lines (PDG π⁺π⁻ lines included), X_uℓν; N₁/N₂ feeders keep their remainder at nominal; the r_SL prior
  vs drawn σ_c overlap revisited at B4. **Reason.** Follows 4.1 point (3), the 4.7 note and piece-3 decision 3.3;
  avoids drawing the same rate twice through a σ_c and a class parameter; the r_SL overlap disappears if B4 makes
  r_SL free and is listed otherwise.
- **Now in:** BBBAR_MODEL.md, section 5.5; BBBAR_FIT.md, section 8.2.

### M1-c: charmonium-only decays in N₂ (AGREED, 2026-11-30)
- **Context.** ψ(3770)K\* lines are in N₂ by piece-3 decision 3.3 but "keep c = 1 ± 1" in the 4.4 text; the N₂
  prior was fitted to ≥ 2 open charm only (`truth_analysis.py`) while the class also holds charmonium-only decays.
- **Facts.** Charmonium-only decays: 0.71 % of B decays in truth (not the 0.45 % of piece-3 point 3.3), 0.027 % of
  the yield; 593/594 (ψ(3770)K) measured, isospin c 0.503.
- **Options.** (i) keep them in N₂ and record the mismatch; (ii) move them to N₁ or to weight 1.
- **Decision.** (i), user decision. **Reason.** (ii) would reopen piece-3 point 3.3 for a 0.027 % effect.
- **Now in:** BBBAR_MODEL.md, section 4.1.

### M1-d: which components carry the weights (AGREED 2026-11-30; superseded in the CRs 2026-12-03)
- **Context.** Whether the c and parameters act only on comb and hadB or on every component.
- **Facts.** comb and hadB are the components whose B decays the old tuning already weighted; the c on every
  component would double count with the SR template normalizations before B10; for non-comb components only the
  candidate's own B can be weighted (the other B is not stored); fakeD, fakeL, fakeTracks, continuum have no
  reliable B truth.
- **Options.** (i) weights on comb (both B) and hadB (its B) only; (ii) the c on every component now.
- **Decision.** (i), user decision; the component scope is a code parameter (`DEFAULT_SCOPE`). **Reason.** as
  in the facts.
- **Later.** User's note (2026-11-30): the tuning uses only CR data and MC, so a right model should apply to every
  event there and the MC should then describe data better; kept as a possible change under the condition (agreed
  in the discussion) that the same weights enter the SR templates at B10. Point table: STATED "possible future
  change, not an issue now". Superseded in the control regions by the M5 addendum (AGREED 2026-12-03): every BB̄
  event with known B decays weighted in the CRs, comb + hadB only in the SR; the M1-d condition "same weights in
  the SR templates" vs the addendum's SR rule is left open (BBBAR_MODEL section 10).
- **Now in:** BBBAR_MODEL.md, section 1.3.

### M1-scope2: reweighting the inclusive second B (STATED, user 2026-11-30: possible future improvement)
- **Context.** User's question after M1-d: does the inclusive second B of non-comb events need reweighting?
- **Facts.** The reconstruction stores truth only for explicitly reconstructed particles; for comb both daughter
  lists exist (D and ℓ from different B), for the other components the second B is fully inclusive and not
  stored; more variables can be added at the next reprocessing.
- **Options.** View given (not a decision): (a) its decays are not selected, so weights there may change only the
  composition (Σ BF·w = 1 per flavor at generator level); our model is not rate-conserving (N₁ free, no unitarity
  rescaling, 4.1 c1), so a normalized version would be needed; (b) it changes the ROE variables (nROE, the
  `kinematic-2d-plus-roe` model), the BDT event-shape inputs (continuum suppression) and so the efficiency per
  tag-decay class; (c) the size can be estimated on comb, whose ℓ-side B plays the inclusive B; (d) if it matters,
  the second-B daughter list goes to `docs/NEXT_REPROCESSING.md` and normalized weights join the B10 global weight
  set (like the 4.8 HAMMER weights).
- **Decision.** User: the second B enters only the ROE and the BDT efficiency, not the two fit variables
  directly, so the effect is minor; possible future improvement, not an issue now.
- **Now in:** BBBAR_MODEL.md, sections 1.4 and 10.

### M1-focus: long-term scope of the model (STATED, user 2026-11-30)
- **Context.** User's comment 3 on the scope.
- **Facts.** Ultimately one model for BB̄ events, possibly a simpler one for continuum; generator truth for
  fakeD, fakeL, fakeTracks can be added if needed.
- **Options.** none, user decision.
- **Decision.** Focus on the BB̄ background; continuum and the other components get a simple model or are taken
  as described by the MC.
- **Now in:** BBBAR_MODEL.md, section 1.3 ("Long-term scope").

### M1-side: side findings of M1 for later points (finding, 2026-11-30)
- **Context.** Found while doing M1, handed to M2 or to the plan.
- **Facts.** (1) ε: the agreed charge rule, which includes the upper-vertex D of b̄ → ūcs̄ (2150, 5515), gives
  R = 5.82 (B⁰) / 7.19 (B⁺) from truth, not 6.0 / 7.5; with 6.0 / 7.5 and ε = 0.2 the PYTHIA single-charm rate
  rises by 0.19 / 0.25 % of B decays. (2) The ε sample shares of 4.3 (B⁰ "same" 52 / 37 / 49 % of CC-comb / SR /
  WC-comb) seemed not reproduced (29 / 23 / 25 % of the region yield, 40 / 36 / 43 % of the comb D side).
  (3) The yield-by-class table of the old plan (B.13; later `docs/B1_PIECE2_REVIEW.md` section 2.2) predates the
  piece-3 externals (about 3 % of the yield moved from "had. none" to "had. exact"), and an exact → node shift of
  1-6 points is already in the repository's first commit.
- **Options.** none.
- **Decision.** (1) compute R in code from truth with the same rule (→ M2-a); (2) redo in M2; (3) update the
  table when the plan is next revised. **Reason.** Only the R of the code's own rule keeps the rate.
- **Later.** (1) M2 refined to 5.8504 / 7.1885 (7-slot rule; 5.8196 / 7.1897 with 12 slots) and +0.156 / +0.246 %.
  (2) Corrected 2026-11-30: a normalization mismatch, not a discrepancy; the 4.3 numbers reproduce exactly
  (52.11 / 36.97 / 48.76 %) with comb counted on both sides in the numerator and once in the denominator, i.e. a
  first-order sensitivity, not a yield share. (3) Superseded by the M1 share table and the B2 share tables.
- **Now in:** BBBAR_MODEL.md, sections 6.4 (R) and 3.1-3.2 (share tables).

### M2: parameterized weights (overview) (AGREED and DONE, 2026-11-30)
- **Context.** M2 turns the piece-4 parameters into weights on the M1 classes: N₁, N₂, r_s, ε, θ, slope a, r_SL,
  r_broad+gap, the three gap nuisances of 4.7, and the D₁ weight on the candidate D's chain. Per-B weight = c ×
  the parameters of its class; comb multiplies its two B, hadB has one; the D₁ factor multiplies the event once.
- **Facts.** Four agents, key numbers recomputed by an independent fifth (scratchpad `m2/`); per-parameter facts
  under M2-a ... M2-g.
- **Options.** M2-a ... M2-h, each with the alternatives listed in its entry.
- **Decision.** User (2026-11-30): M2-a to M2-h AGREED, conditional on the SLME reply being consistent with them;
  judged consistent (M2-SLME). **Reason.** Each weight keeps its rate where the decision says so (checked at
  generator level), the constants come from the same 7-slot classification the ntuples use, and the parameters
  start at their prior centres (4.1 D).
- **Later.** DONE 2026-11-30: `PARAMETERS`, `start_params`, `neutral_params`, `prior_penalty` (N₂, r_s bivariate),
  `d1_weights`, `ModelWeights` (`side_weight`, `d1_weight`, `event_weight`, `slope_norm`), `apply_d_side_rule`,
  `load_classified`, `first_order_change`; `scripts/mc_truth/model_norms.py` → `Samples/dec/bbbar_model_norms.json`
  (519,890 B⁰ and 408,758 B⁺ truth decays); 14 tests (first-order ε and θ effects reproduce −4.409 / −2.863 /
  +1.455 % and −2.075 / −2.247 / −1.069 %). The big-picture parameter table still said "σ_c through toys (M4,
  OPEN)" after M4 was done (stale).
- **Now in:** BBBAR_MODEL.md, "Parameters at a glance" and section 6; sizes in section 6.15.

### M2-a: ε constant R and the D-side rule (AGREED and DONE, 2026-11-30)
- **Context.** ε splits PYTHIA single charm into "same"/"other"; R = N_same/N_other keeps the rate.
- **Facts.** The record's R = 6.0 / 7.5 counts first-generation lower-vertex charm only (reproduced 6.0005 /
  7.4814); the agreed definition and the M1 code also classify the upper-vertex D of b → ucs̄ (2150, 5515; 0.19-0.21
  % of B decays) → R = 5.8504 / 7.1885 (7-slot rule; 5.8196 / 7.1897 with 12 slots); 6.0 / 7.5 adds +0.156 /
  +0.246 % of B decays at ε = 0.2. Lower-vertex D± X / D⁰ X with current c: B⁰ 46.64 / 38.39 %, B⁺ 6.67 / 77.64 %;
  BaBar-matching ε (4.3 method, slopes recomputed): B⁰ 0.465 ± 0.158 (D±), 0.45 ± 0.14 (D⁰); B⁺ 0.172 ± 0.064
  (D±), −0.07 ± 0.20 (D⁰). First order at ε = 0.2 (raw, code R): CC-comb −4.41 %, SR −2.86 %, WC-comb +1.46 %;
  after an N₁ refit in CC-comb: SR +0.26 %, WC-comb +5.72 %. The 4.3 table is reproduced with R = 6.0 / 7.5 (its
  after-refit column scales only the PYTHIA N₁ cells). Truncated lists: 669 B⁰ (0.129 %) and 221 B⁺ truth decays
  have their only charm beyond slot 7 and fall to charmless PYTHIA in the 7-slot code; 0.11-0.12 % of the comb
  D-side yield.
- **Options.** (a) R computed in code with the M1 7-slot rule; (b) R = 6.0 / 7.5 from the record (rate not kept).
- **Decision.** (a), prior 0.2 ± 0.2 kept; D-side rule: a D-side PYTHIA list (full or truncated) without stored
  charm → `n1_py_rest` (N₁ × a, no ε). User decision. **Reason.** Only the R of the same rule keeps the rate; on
  the D side a charmless stored list must have lost its charm beyond slot 7 (the candidate D exists).
- **Later.** D-side rule moved about 0.1 % of the comb D yield from "other" to "N₁ PYTHIA rest" in every region (no
  other cell > 0.05). The wording "7 filled slots" (fact-6 note) vs "full or truncated" (decision) differs; the code
  uses `list_state > 0`.
- **Now in:** BBBAR_MODEL.md, sections 4.3 and 6.4.

### M2-b: θ ratio and start value (AGREED and DONE, 2026-11-30)
- **Context.** θ moves rate between the direct-D± and the rest lines of the D(\*)D̄(\*)K\* family.
- **Facts.** S_direct/S_rest = 12.5/15.0 (B⁰), 6.5/21.0 (B⁺) ·10⁻³ (0.833 / 0.310); all 24 family rows c = 1 ± 1,
  not drawn; rate kept exactly. No starting value in the records. θ = −0.35 first order (raw): CC-comb −2.08 %,
  SR −2.25 %, WC-comb −1.07 %; transfers with a common normalization free −0.17 / +1.0 %, with N₂ free −0.09 /
  +0.36 %. The 4.4 row (−0.12 / +0.72 % for "30 % moved") is not reproduced (−0.15 / +0.86 % at θ = −0.30).
  Line 674 is a "rest" line: the prior centre raises the S042.609 closure from 2.95 to about 3.2 (estimate).
- **Options.** (a) start at the prior centre −0.35, constrained; (b) start at 0.
- **Decision.** (a), ratio Σ BF·c direct/rest per flavor from the table. User decision. **Reason.** Parameters
  start at their prior centres (4.1 D).
- **Later.** The θ transfer numbers of 4.4 are superseded by the M2 numbers.
- **Now in:** BBBAR_MODEL.md, section 6.6.

### M2-c: D₁(2420) event weights (AGREED and DONE, 2026-11-30)
- **Context.** Implement the 4.5 correction of the D₁ decay table as an event factor through the candidate D.
- **Facts.** Decay-file lines 9621-9627 (D₁⁺), 9632-9638 (D₁⁰), D\*⁺ 8113-8117 (B(D\*⁺ → D⁺X) = 0.323), D\*⁰ → D⁰
  only; `D_genGMPDG` = `genMotherPDG(1)` (`Recon_scripts/2_Reconstruction.py`:226, 249). D⁺ per D₁ decay: D₁⁺
  0.351 → 0.324, D₁⁰ 0.244 → 0.240. D₁ among the D-side B daughters: 1.1-1.5 % of the yield; effect −0.06 to
  −0.08 %, transfers ≈ 0.01 %. Product c of the D₁ lines use the corrected table (checked 368, 4000, 736); the
  HFLAV D₁ℓν override and the D₁D_s externals use 0.4286 / 0.429 hard-coded.
- **Options.** (a) exact weights from rate conservation; (b) rounded D₁ weights.
- **Decision.** (a): × w₃ if |D_genMotherPDG| ∈ {10413, 10423}; × w₂ if |D_genMotherPDG| = 413 and |D_genGMPDG|
  ∈ {10413, 10423}; w₂ = 0.6429/0.5991 = 1.07311 + 0.046 κ, w₃ = (1 − 0.5991 w₂)/0.4009 = 0.89075; candidate
  chain only; one toy source shared with the D₁-table c (M4). User decision. **Reason.** Rate exact.
- **Later.** σ(w₃) = 0.069 by conservation supersedes the 4.5 record's 0.076.
- **Now in:** BBBAR_MODEL.md, section 6.8.

### M2-d: r_SL and r_broad+gap priors (AGREED and DONE, 2026-11-30)
- **Context.** Form of the two semileptonic scale priors decided in 4.6/4.7.
- **Facts.** r_SL +0.05 (with c): CC-comb +1.83 %, SR +1.80 %, WC-comb +3.40 %. r_broad+gap 0.86 = 100 % ×
  gap/(broad + gap) (0.857); median-1 lognormal at +1σ (1.86): +9.2 / +6.8 / +16.1 %; a mean-1 reading would move
  the central value to 0.76.
- **Options.** (a) r_SL Gaussian 1.00 ± 0.05; r_broad+gap lognormal median 1, σ_ln = ln 1.86 = 0.621; (b) a
  mean-1 lognormal (central value 0.76).
- **Decision.** (a), both common to B⁰/B⁺. User decision. **Reason.** The nominal rate stays at the corrected c
  (median 1); mean-1 would shift the nominal.
- **Now in:** BBBAR_MODEL.md, sections 6.9 and 6.10.

### M2-e: gap composition nuisances (AGREED and DONE, 2026-11-30)
- **Context.** Implement the three gap nuisances of 4.7 (D/D\* split, non-resonant D(\*)π, η vs ππ).
- **Facts.** First order, with c (CC-comb / SR / WC-comb): D/D\* κ = 1 +0.58 / +0.61 / +0.40 %; non-resonant ν = 1
  −0.03 / +0.15 / +0.46 %; η/ππ κ = 1 −0.86 / −0.86 / −1.16 %. Node remainders (PDG − MC after c, per light
  lepton): S042.311 0.1924 %, S042.312 0.0422 %, S041.418 0.2012 %, S041.419 0.0016 %.
- **Options.** (a) rate-conserving forms per (flavor, lepton) as decided; alternatives shown: the D/D\* nuisance
  on the η pair only; the non-resonant rate not conserved, or taken from η + ππ; a multiplicative η/ππ form.
- **Decision.** (a): D/D\* κ: D-type gap lines × (1 + 0.5κ), D\*-type × (1 − 0.5κ S_D/S_D\*); ν ∈ [0, 1]
  half-Gaussian, nominal 0: masked lines get ν × the node remainder (charged pion; π⁰ half), rate taken from the
  D(\*)η lines; η/ππ κ: 0.5κ of the η rate moved to the ππ lines, spread by BF_MC. Combination g_D/D\* × (c + ν
  term + η/ππ term), each rate-conserving alone, the product to second order. User decision, conditional on the
  SLME reply (judged consistent). **Reason.** Each nuisance changes composition only; the gap rate stays with
  r_broad+gap.
- **Later.** k_etapipi upper limit 1.6 (M6.7 finding, 2026-12-05).
- **Now in:** BBBAR_MODEL.md, section 6.11.

### M2-f: PYTHIA multiplicity slope a (AGREED and DONE, 2026-11-30)
- **Context.** The old plan's reweighting model (B.6; `docs/B_DESIGN_REVIEW.md` section 6) defines neither n nor n̄.
- **Facts.** Truth mean n of PYTHIA 4.75 (exact), 4.68 (7 slots); n > 7 for 4.7 / 5.0 %. exp(a(n − n̄)) is not
  rate-conserving (+1.7 to +2.2 % of all B decays at |a| = 0.2) and with a per-flavor n̄ moves rate between cells
  (a = +0.2: N₂ −12 %, N₁ rest −18 %, N₁ other +15 %).
- **Options.** (a) w = exp(a n)/⟨exp(a n)⟩ per (|B|, PYTHIA cell); (b) exp(a(n − n̄)) with n̄ per flavor; (c) with n̄
  per class.
- **Decision.** (a), n = 7-slot n_body, one a, charmless PYTHIA under a. User decision. **Reason.** Rate kept per
  cell, so a changes only shapes and does not mix with N₁/N₂.
- **Now in:** BBBAR_MODEL.md, section 6.7.

### M2-g: N₁ and the unitarity comparison (AGREED and DONE, 2026-11-30)
- **Context.** N₁ is free; what to compare it with.
- **Facts.** At the starting values (code classes, generator level) the total B rate is 94.48 % (B⁰), 93.73 % (B⁺);
  the N₁ needed for unitarity is 1.134 / 1.170. The record's k = 1.10 / 1.13 rescales all PYTHIA instead.
- **Options.** (a) one N₁ (free, start 1) for B⁰ and B⁺; (b) two N₁, one per flavor.
- **Decision.** (a), compared with 1.134 / 1.170 (not with k); N₂, r_s as decided in piece 3. User decision.
  **Reason.** Start at the prior centre; a per-flavor N₁ is not determined separately (D⁺ sample).
- **Now in:** BBBAR_MODEL.md, sections 5.4 and 6.3.

### M2-h: code of M2; tuning adapter left to M6 (AGREED and DONE, 2026-11-30)
- **Context.** Where the weights live and what waits for M6.
- **Facts.** See M2 overview (functions, `bbbar_model_norms.json`, tests).
- **Options.** none, follows MC-order.
- **Decision.** Code as listed; the tuning adapter and the removal of the old fakeD factors in M6. **Reason.**
  Order of MC-order.
- **Later.** Done in M6.1 (2026-12-04).
- **Now in:** BBBAR_MODEL.md, section 8.

### M2-SLME: SL/ME working-group reply on non-resonant D(\*)πℓν (checked, 2026-11-30; two questions OPEN)
- **Context.** M2-e was agreed conditional on the reply to `docs/SLME_NONRESONANT_DPILNU_NOTE.md` (forwarded by
  the user).
- **Facts.** HFLAV 2023 (PRD 113, 012008, Tables 33-37), B⁰ → B⁺ with τ⁺/τ⁰ = 1.076, all pion charges (× 3/2):
  inclusive Dπℓν 0.577 ± 0.022 %, D\*πℓν 0.837 ± 0.031 %; resonant Dπ 0.320 ± 0.281 % (D₀\* 0.126 ± 0.285, D₂\*
  0.194 ± 0.023), D\*π 0.810 ± 0.027 %; residuals Dπ 0.26 ± 0.28 %, D\*π 0.03 ± 0.04 %, both compatible with 0.
  The D₀\* error is inflated (0.021 → 0.19 on the product) by the Belle/BaBar disagreement (χ² 11/1); with the
  HFLAV error the Dπ residual is 0.26 ± 0.04 (5.7σ). D₀\* is S-wave, near phase space; EvtGen PHSP misses V−A and
  Goity-Roberts gives a wrong lepton spectrum. Arithmetic checked (e.g. Dπ average 0.385 → 0.577). Our remainders
  × 3/2: Dπ 0.29 % (B⁰; 0.31 % in B⁺ normalization), 0.30 % (B⁺); D\*π 0.06 % (B⁰), 0.002 % (B⁺); ν = 1 ≈ 1σ of
  their residual. Their 0.26 vs our 0.30: the D₀\* rate (reply 0.126 % = HFLAV; xwiki table and our model since
  4.7: 0.08 %). Re-read on the 3/2 (user's question): 3/2 = 1/f_π, f_π = 2/3 (isospin CG, charged-pion modes
  only); it cancels in the difference (0.17 % per charged mode); 0.084 % is the HFLAV product B(B⁻ → D₀\*⁰ℓν) ×
  B(D₀\*⁰ → D⁺π⁻), 0.126 % the full rate; in the xwiki 2023 table D₁ (0.64), D₁′ (0.28), D₂\* (0.32) are full rates,
  older tables give D₀\* = 0.28 × 3/2 = 0.42 %, and the 2023 D₀\* entry 0.08 % equals the product without the 3/2.
  So the table's D₀\* is very likely the charged-pion product; full rate consistent with the reply 0.126 % (B⁺),
  0.117 % (B⁰).
- **Options.** none for the model; assessment only.
- **Decision.** Non-resonant D(\*)πℓν stays at zero; consistent with M2-e (nominal 0 on the masked lines,
  one-sided ν whose full range is the leftover). **Reason.** Both residuals compatible with zero.
- **Later.** Open for the user to raise with the group: (1) which D₀\* rate the generic-MC recommendation means
  (0.08 or 0.126 %; if 0.126: D₀\*ℓν +0.046 / +0.043 % (B⁺ / B⁰), the D(\*)η gap −0.023 % per mode to keep X_c
  closed, and our Dπ remainder becomes their 0.26 %); (2) whether the Dπ leftover is better carried by the D₀\*ℓν
  lines (S-wave, LLSW) than by the masked Goity-Roberts lines (a change of carrier of ν; not implemented).
- **Now in:** BBBAR_MODEL.md, sections 6.11 and 10; DECAY_TABLE_AND_PDG.md, section 13.

### M2-pythia: PYTHIA modes 43 vs 63/65 in conjugate blocks (finding, checked 2026-11-30; no action)
- **Context.** Open item 1 of M2.
- **Facts.** B⁰ and B̄⁰ PYTHIA blocks differ on two lines (2142-2143: mode 43; 3952-3953: 65 and 63; B⁺ 5509-5510
  and B⁻ 7052-7053: 43; B_s blocks 65 in both, 7449/7904). PYTHIA 8 manual (ParticleDecays, read from a GitHub
  mirror of the htmldoc; pythia.org redirects to pythia8.web.cern.ch, refused by the proxy): 43 = random
  multiplicity ≥ 3, 63/65 = fixed multiplicity 3/5. Generator truth: B⁰ and B̄⁰ single-charm PYTHIA multiplicity
  distributions agree within 0.5 point per bin.
- **Options.** none.
- **Decision.** No action for the model; listed in `docs/DECAY_FILE_ISSUES_FOR_BELLE2.md` (6e). **Reason.** No
  effect in truth.
- **Now in:** BBBAR_MODEL.md, section 7 (pointer to issue 6e).

### M2-slots: ntuple slot order (STATED, user 2026-11-30)
- **Context.** Open item 2 of M2: the code assumes the 7 stored daughters are the first 7 in generator order.
- **Facts.** In truth photons always come last; the longest exclusive line has 6 daughters.
- **Options.** none, user decision.
- **Decision.** Ntuple slot order = generator order (first 7 daughters), as instructed by the user.
- **Now in:** BBBAR_MODEL.md, section 7.

### M3: gap-shape proxy s_gap (AGREED and DONE, 2026-12-01)
- **Context.** 4.7 (d) corrects the gap modes (B → D(\*)ηℓν, D(\*)ππℓν) in rate only and keeps the release-08
  kinematics, "with a gap-model shape nuisance from a proxy reweighting". Release 08 generates them with flat phase
  space, the Belle II recommendation through broad D\*\* (harder lepton); the ntuples store no true comb-B
  kinematics, so only reconstructed momenta can be reweighted, with generator-level maps.
- **Facts.** Four agents, toy and source reading checked by a fifth (scratchpad `m3/`). Release 08 (byte-identical
  to basf2 release-08-01 to -03): gap lines 379-388, 403-412 (B⁰), 4011-4023, 4038-4050 (B⁺), all PHSP; no η or
  ππ channel in the D₀\*, D₁′ tables. Recommended model: decay files 1196708000/01, 1196700001-04 and
  1296708000/01, 1296700001-04 (basf2 `decfiles/dec`, identical at main, light-2609-luna, release-08-03): B →
  D₀\*/D₁′ ℓν with LLSW 0.68 −0.2 0.3, D\*\* → D(\*)η or D(\*)ππ by phase space; no "D₀\*-gap" aliases in basf2; the
  D(\*)η thresholds (2.42 / 2.56 GeV) lie above the D₀\*, D₁′ poles, so EvtGen (R02-00 code) draws the D\*\* mass
  from a non-relativistic Breit-Wigner tail cut at threshold; LLSW is a basf2 model
  (`generators/evtgen/models/src/EvtLLSWFF.cc`). Toy (e): mean p\*_ℓ Dη 0.88 → 1.06, D\*η 0.85 → 1.05, Dππ 0.74 →
  1.17, D\*ππ 0.71 → 1.15 GeV; leptons above 1.2 GeV 25 → 39, 21 → 40, 13 → 49, 11 → 47 %; p\*_D unchanged for η,
  +0.18 / +0.21 GeV for ππ; M_X median 3.20 / 3.30 → 2.54 / 2.76 GeV (η), 3.64-3.71 → 2.42-2.46 GeV (ππ). Size:
  the gap is about 9 / 7 / 16 % of the CC-comb / SR / WC-comb yield with c, 99 % on the comb ℓ side; at s_gap = 1
  without p\* selection +0.81 / +0.53 / +1.57 %; after r_broad+gap refit in CC-comb SR −0.07 %, WC-comb +0.17 %;
  if CC-comb and SR select differently in p\*_ℓ, CC-comb → SR moves by about 0.85-1.3 % × the difference of their
  efficiency slopes per GeV.
- **Options.** (a) implement the hook now with toy maps, s_gap nominal 0, prior 0 ± 1, replace the maps later;
  (b) defer, the shape uncertainty only in the transfer term u; (c) as (a) with nominal s_gap = 1. (The user asked
  for a simpler explanation first; given.)
- **Decision.** (a), user decision. No basf2 generator job (relatively minor effect); the analyst will provide the
  recommended gap signal MC, whose maps replace the toy's; correct the 4.7 statements. One s_gap common to η and ππ,
  B⁰ and B⁺, both sides; factor 1 + s_gap (w(p\*) − 1) on `ell_CMS_p` (primary lepton) / `D_CMS_p`; maps normalized
  over full phase space so the rate stays with r_broad+gap; non-resonant lines get no shape factor. **Reason.**
  Keeps the release-08 nominal as 4.7 d decided, makes the shape uncertainty a fit nuisance instead of a lump in u.
- **Later.** DONE 2026-12-01: `scripts/mc_truth/gap_shape_toy.py` → `Samples/dec/bbbar_gap_shape_maps.json`,
  `gap_shape_ratio`, `gap_shape_factor`, test `test_gap_shape` (15 tests). Range (−0.052, 1.145) and the expected σ
  exceeding the distance to the lower limit: kept and flagged (M6.7 finding, user 2026-12-05).
- **Now in:** BBBAR_MODEL.md, section 6.12.

### M3-check: resonant gap vs broad D\*\*ℓν (cross-check suggested by the user, 2026-12-01)
- **Context.** The resonant gap should look like broad D\*\*ℓν with a heavier D\*\*.
- **Facts.** Same toy, broad D₀\* → Dπ ℓν and D₁′ → D\*π ℓν: mean p\*_ℓ 1.15 / 1.20 GeV, M_X median 2.36 / 2.48
  GeV; resonant gap 1.06 / 1.06 GeV at 2.54 / 2.76 GeV; phase-space gap 0.89 / 0.85 GeV. The resonant gap sits just
  below broad D\*\*ℓν (heavier D\*\* by 0.18-0.28 GeV, lepton softer by 0.09-0.15 GeV).
- **Options.** none.
- **Decision.** Toy accepted as expected. **Reason.** Behaves as physics predicts.
- **Now in:** BBBAR_MODEL.md, section 6.12 (one sentence; numbers only here).

### M3-mix: mixing of the gap samples in the maps (user request, 2026-12-01)
- **Context.** Which mixture of the recommended gap samples the maps use.
- **Facts.** BELLE2-NOTE-PH-2025-031 v4.2 (R(D\*) note), section 3.2.3, Table 5, light leptons: Dππ = D₁′(Dππ)
  1196700001 f = 0.5 + D₀\*(Dππ) 1196700003 f = 0.5; D\*ππ = D₁′(D\*ππ) 1196700002 0.5 + D₀\*(D\*ππ) 1196700004
  0.5; D\*η = D₁′(D\*η) 1196708000 f = 1; Dη = D₀\*(Dη) 1196708001 f = 1 (B⁺: 12967xxxxx). Table 6 labels the light
  modes "Dππ (via D₁′)", "D\*ππ (via D₀\*)"; the text (lines 372-380) says the τ gap merges D(\*)ππ into one
  resonance because "the 50-50 split assumed for the light modes was arbitrary" (Table 7: τ cocktail 1/8
  D₁′(Dππ), 3/8 D₀\*(D\*ππ), 3/8 D₁′(D\*η), 1/8 D₀\*(Dη)); the τ gap is not in our model (4.7 c). Section 5.7
  (Table 30): replacing the phase-space gap by these samples raised its expected D\*\*ℓν yields by +28 / +44 /
  +77 % in three B⁰ modes (selection with a lower bound on the lepton momentum).
- **Options.** none, user decision.
- **Decision.** The maps use exactly the Table 5 mixing. **Reason.** Same recipe as the R(D\*) analysis.
- **Now in:** BBBAR_MODEL.md, section 6.12 (mixing only).

### M3-limits: limits of the proxy (recorded, 2026-12-01)
- **Context.** What the toy maps cannot do.
- **Facts.** Toy: numpy, 200,000 events per sample (about 5 minutes); 0.1 GeV bins merged until each holds ≥ 1000
  phase-space events; densities normalized over full phase space (Σ f_PHSP w = 1); committed means (e) Dη p\*_ℓ
  0.884 → 1.060, D\*η 0.848 → 1.054, Dππ 0.736 → 1.171, D\*ππ 0.708 → 1.150 GeV.
- **Options.** none.
- **Decision.** Accepted limits: true p\* stands for reconstructed p\*; no PHOTOS; D\* unpolarized; B⁺ uses the B⁰
  maps; no ROE or missing-mass effects of the η/π products (need event-level truth of the next reprocessing);
  without the map file the model runs and refuses s_gap ≠ 0; mode tables carry no momenta, so the factor exists
  only on the ntuples.
- **Now in:** BBBAR_MODEL.md, sections 6.12 and 8.

## 7. Uncertainty of c and propagation (M4, M5)

Source model of the c uncertainties and toys (M4), linearized propagation of the tuning into SR eigen-NPs (M5). Design-review labels used in BBBAR_FIT.md (section n, I2, I8, I11) are the entries of section 1 here.

### M4-plan: plan of the source model in five points (AGREED, 2026-12-02)
- **Context.** After 4.1 the c are fixed nominal weights and their σ_c are propagated by toys (or their linear
  equivalent) into the SR prediction (M5); after 4.2 (b) the σ_c must be drawn with correlations, each c written
  as a sum of named sources. Code `scripts/tools/bbbar_toys.py`, inputs `Samples/dec/c_common_sources.json` and
  `csv_output/b_mode_c_sources.csv`.
- **Facts.** First proposals per point: M4.1 freeze the table structure at nominal, `pdg_match.py` writes
  (row, source, coefficient) with a per-row step, full rebuild as a cross-check on about 20 toys; M4.2 the 4.2
  list with values checked 2026-12-02 plus the findings; M4.3 Gaussian by default, one-sided for D_s0\*,
  truncation at 0 where c ≥ 0, 1 ± 1 lines stay nominal (M1 b); M4.4 exact linear covariance A Σ Aᵀ as the result,
  about 1000 toys for the non-Gaussian parts; M4.5 ∂c/∂source for every row, leading sources kept apart, the rest
  lumped.
- **Options.** none, user decision.
- **Decision.** Five points, one at a time (user). **Reason.** Each point depends on the previous.
- **Later.** M4.5 chose (a), the full source model to M5 (not the lumped proposal).
- **Now in:** BBBAR_FIT.md, section 8.

### M4-facts: sizes, leading sources and common components (finding, 2026-12-02)
- **Context.** General facts of M4 (four readers, scratchpad `m4/`; `m4/numbers/c_leverage.py`).
- **Facts.** (1) Sizes on the 16 tables (D_M window, comb both B, first order, every physical BF independent;
  e/μ and conjugates merged): yields SR / CC-comb / WC-tight / WC-comb 1.40 / 1.25 / 1.32 / 1.25 %; transfers
  CC-comb → SR 0.37 % (e 0.35, μ 0.55), → WC-comb 0.60 %, → WC-tight 0.84 %. 350 physical BFs with σ_c in the
  samples; 13 / 48 carry 90 / 99 % of the CC-comb → SR variance (16 / 47 for → WC-comb). With B⁰/B⁺
  D(\*)/D\*\*ℓν fully correlated (4.6): 0.37 / 0.67 / 0.91 %. Against 2026-11-24 (0.38 / 0.81 %): CC-comb → SR
  agrees; → WC-comb lower because broad D\*\*ℓν and gap lines are no longer drawn (drawing broad D\*\* again
  gives 0.66 %) and the non-resonant lines are masked. (2) Leading sources CC-comb → SR: 621 B⁰ → D_s\*⁺D⁻
  (0.997 ± 0.215, exact) 20.5 %; 710 D\*⁻a₁⁺ (1.009 ± 0.212) 12.9 %; 652 D⁻D⁺K⁰ (0.868 ± 0.246, node) 9.9 %; 418
  D⁻τν (0.976 ± 0.146, ratio) 9.4 %; 697 D⁻a₁⁺ (1.061 ± 0.111, node) 9.2 %; 653/654 D\*⁻D⁺K⁰ 6.7 %; 417 D\*⁻τν
  5.9 %; 619 D⁻D_s⁺ 5.2 %. CC-comb → WC-comb: 366/390 D\*⁻ℓν (0.959 ± 0.022) 39.9 %, then 621, 4206, 368/392,
  792. By class: exact 49 %, node remainders 30 %, τ 16 % (CC-comb → SR); r_SL lines 52 % (→ WC-comb).
  (3) Common components checked: BaBar 2011 (arXiv:1011.3929, Table III (i), (j)) 4.5-8.4 % per mode, mean 6.0 %;
  φπ share 0.9-10.6 % (B(D_s → φπ⁺) = 4.5 ± 0.4 %, S034.6); D sub-decay BFs PDG 2026; f₊₋/f₀₀ = 1.052 ± 0.031
  (M047R10), +2.9 / −2.2 % on B⁰ / B⁺; D_s0\* → D_sπ⁰ = (100 +0 −20) % (M172.1); LHCb 2405.00098, 2212.02717
  reproduce the exception entries; PDG fit correlation matrices only in listing PDFs (B⁰ 24, B⁺ 13 parameters).
  Findings for M4.2: (i) D_s0\* term one-sided (0 to +25 %) but the table adds a symmetric 20 %; (ii) three LHCb
  components missing from the 4.2 list (assumed 30 % "D\*\* composition of the D_s\*⁺ mode" on 4183, 4185, 4187,
  624, 626, 628; D_s\*/D_s = 0.9 ± 0.4 without source on 4191, 4192, 631, 632; decay-file B(D₂\* → Dπ)/B(D₂\* → D\*π)
  = 1.50 in the bridge, not checked); (iii) S042.266 (655) and S041.332 (4210) average BaBar 2011 with Belle/BaBar
  older results, so their BaBar share is about 4 %, not 6 %; (iv) BaBar column (j) contains the D sub-decay errors,
  so a D-species term must not also act on those 22 rows; (v) 40 rows use PDG fit parameters, not 27.
  (4) For M5/M6: the old tuning fits 5 n-body class weights, no priors, no BCS; objective 2D deviance + α × nROE
  deviance whose HESSE is not a validated covariance (`5_BBbkg_weights_optuna_minuit.py:633-636`); its pre-cut
  lacks `ell_p < 4`; whether the tuning applies the D_M window was unsettled between `B_DESIGN_REVIEW.md` §2 and
  `PLAN_B_BBBAR_MODEL.md` §2.
- **Options.** none (facts for M4.2-M4.5, M5, M6).
- **Decision.** Findings (i)-(v) settled in M4.2 (A1 + L1). **Reason.** –
- **Later.** Final M4 result (all components): CC-comb → SR 0.384 %, → WC-comb 0.752 %, → WC-tight 1.057 %;
  yields 1.70-1.97 % (construction only 0.370 / 0.601 / 0.872 %).
- **Now in:** BBBAR_FIT.md, sections 1.1 (old tuning), 8.3 and 8.7.

### M4.1: How each c is written as a function of named sources (AGREED 2026-12-02, DONE 2026-12-02)
- **Context.** A toy (and the analytic covariance) needs every table row's c as a function of a small set of independent
  "sources" (one per physical PDG value, external/override entry, τ ratio R, common component), so rows sharing a
  source move together and a node remainder moves against the lines it subtracts.
- **Facts.** 5017-row `b_mode_pdg_table.csv`. Kinds (rows / physical BFs): exact 595/271, node 186/88, override 128/32,
  product 54/27, external 44/22 (20 LHCb, 2 Belle II), ratio 24/12 (six R), nonres 22/11, half_limit 19/9, isospin 6/1,
  veto 6/3; ≈ 3500 rows at 1 ± 1 not drawn (M1 b). PDG errors symmetrized (`pdg_match.py:722`); 82 of 404 ids > 5 %
  asymmetric. Node remainder c = max(0, (V − Σ c_k f_k)/Σ_free f), interference term 0.2 × subtracted sum
  (`F_INTERFERENCE`); 89 node entries, 302 feeders; 8 rows clamped at 0, 38 `remainder_unstable`. Node σ_c split:
  unweighted 65 % own PDG / 9 % measured feeders / 13 % 1 ± 1 feeders / 13 % interference; weighted by CC-comb → SR
  leverage 93 / 6 / 1 / 0 %. τ rows: σ_c = rel. error of R only (B⁰ → D⁻τν 15.0 %); as R × partner 15.2 %. A full
  rebuild (`build_mode_pdg_table` with in-memory inputs) takes 6.7-7.3 s (≈ 4 s preloaded): 1000 toys ≈ 1-2 h, and
  node order / product choice / cap tests depend on drawn values. Frozen at nominal, everything is linear except the
  clamp, τ rows (product) and the D₁ products (w₂ fixed at `pdg_match.py:1512`, nuisance is M2 κ). Missing for a source
  model: feeder coefficients (text only in `b_mode_pdg_nodes.csv`), τ-partner link, isospin partner key, D₁ dependence. Further from the first record: leading node rows 652, 697, 653/654, 655 (PDG error 85-99 % of their σ_c); → WC-comb leverage split 93 / 5 / 2 / 0 %; the table already held `pdgids`, `prod_pdgids`, source strings, `extra_rel`, `flags`, `dec_lines`. Counts rechecked 2026-12-05 (DT-checks): 3677 rows at 1 ± 1 plus 80 without σ; isospin 6 rows, 4 with BF_MC > 0.
- **Options.** (a) full rebuild per toy: exact beyond first order but 1-2 h/1000 toys, no analytic covariance, a toy can
  test a different construction; (b) linear source table frozen at nominal with a per-row step (clamp; × R), written by
  `pdg_match.py`, check by reproduction of every c and σ_c plus ≈ 20 full rebuilds; (c) one source per row with
  hand-added correlations: loses the node-feeder anti-correlation (6 % of node transfer variance) and the τ-partner link.
- **Decision.** (b), user decision; 1 ± 1 feeders as one `unset:<node>` source per node (0 % of transfer variance, kept to
  reproduce σ_c), τ rows as R × partner. **Reason.** Exact for the frozen construction, fast, gives the analytic
  covariance (M4.4) and the coefficients M5 needs; (a) can change the construction per toy, (c) loses links.
- **Later.** Implemented 2026-12-02 (M4 implementation). Independent review 2026-12-02 replaced the lumped `unset:<node>`
  source by one source per 1 ± 1 / limit line (`unm:`, `limit:`), so a node moves against its own feeders. Proposed
  source estimate "about 850" (M4.5) vs actual 2377 sources in `b_mode_c_source_list.csv`, 2164 acting on sample rows.
  Count correction (dt mismatch tracing): masked rows are 40 (32 at 0 ± 0 + 8 at 0 ± 3.0), not "20 at 0 ± 0" as M4.1
  fact 1 says; the physical-BF counts per kind were copied from M4.1, not recounted.
- **Now in:** BBBAR_FIT.md, section 8.2; DECAY_TABLE_AND_PDG.md, section 10.2 (source columns), "Kinds of c at a glance".

### M4.2: The common components (AGREED 2026-12-02, DONE 2026-12-02)
- **Context.** Decision 4.2 (b) adds, on top of the M4.1 construction correlations, documented common components (one
  experiment's systematic, a shared sub-decay normalization, B⁰/B⁺ production). Fix list, values, rows and how each
  enters a row's σ_c; output `Samples/dec/c_common_sources.json`.
- **Facts.** First-order sizing on 16 tables (scratchpad `m41/common_sizes.py`); baseline transfer σ (every BF
  independent) 0.37 / 0.60 / 0.84 % (CC-comb → SR / WC-comb / WC-tight). Eight candidates: (1) BaBar 2011 DDK common
  syst. √(i² + j²) 4.5-8.4 %, mean 6.0 % (arXiv:1011.3929; line 655 ≈ 4.2 %, 4210 ≈ 3.9 % as Belle-averaged), 44 rows,
  yield 0.66/0.63 %, T +0.03/−0.27/−0.29; (2) φπ rescaling, B(D_s → φπ) = 4.49 ± 0.40 % (S034.6), share 0.9-10.6 % per
  average, 64 rows, T +0.13/−0.17/−0.33; (3) D sub-decay normalizations per species (D⁺ 1.5 %, D⁰ 0.8-3.5 %, D\*⁺ 0.7 %,
  D\*⁰ 1.4/2.5 %, D_s 1.5 %), ρ = 1 an upper estimate, D⁺ T +0.04/−0.11/−0.16, others ≤ 0.04; (4) f₊₋/f₀₀ = 1.052 ±
  0.031 (M047R10), f₀₀ = 0.4861, ±1.5 % per σ, in no quoted error, T +0.01/−0.10/−0.17 (on all rows incl. SL
  −0.01/+0.20/+0.26); (5) D_s0\* → D_sπ⁰ (100 +0 −20) %, table has symmetric 20 %, T 0.00/−0.02/−0.04; (6) LHCb component
  model (S042.49 9.8 %, fit fractions, R\* 1.32 ± 0.16, 30 % composition, D₁ 10 %, bridge 30 %, D_s\*/D_s 0.9 ± 0.4), each
  ≤ 0.015/0.016/0.06; (7) PDG constrained-fit correlations (2026 listing PDFs, 40 rows; large ρ act on overrides / τ
  rows), < 0.01; (8) B⁰/B⁺ SL inputs B⁺ = 1.076 × B⁰ ± 2 %, with ρ = 1 T 0.37/0.67/0.91. Components 1, 2, 3, 6 already
  inside quoted errors; BaBar column (j) already has the D sub-decay errors of its 22 modes; r_s anti-correlated with
  the LHCb externals (ρ ≈ −0.3, from 4.2).
- **Options.** Entry: (A1) carve 1, 2, 3, 6 out of σ_c, add 4 on top, 5 replaces the symmetric 20 %; (A2) all on top
  (double counts). List: (L1) all eight; (L2) only those moving a transfer by ≥ 0.05 % (1, 2, 3 D⁺, 4).
- **Decision.** A1 + L1, user decision, with details: 1 per-mode shares; 2 one source with per-entry shares; 3 one
  source per species × number of such D, not on the 22 BaBar rows; 4 one source ±1.5 % B⁰/B⁺ anti-correlated on
  measured hadronic rows only (not overrides, not LHCb externals), nominal c unchanged; 5 one common one-sided source;
  6 one source per component in each entry's reason, B⁰ copies share B⁺ sources; 7 not included (< 0.01 %); 8 shared
  override source + 2 % ratio source; r_s-external correlation left to M5. **Reason.** Keeps quoted errors without
  double counting; the full list costs little once the M4.1 table exists.
- **Later.** Implemented 2026-12-02 as 19 components (carve / add / merge / pair); implementation choices 1-6 below
  (M4 implementation choices). Review 2026-12-02: f₊₋/f₀₀ had reached LHCb externals via S042.49 and 38 SL rows (fixed
  by row kind); overflow cap trimmed the 30 % composition on 4183/624 (fit fractions now carved last). r_s-LHCb taken up
  in M5.3. BBBAR_FIT quotes component 1 range as 3.9-8.4 % (incl. the two Belle-averaged modes) vs 4.5-8.4 % here; both
  consistent.
- **Now in:** BBBAR_FIT.md, section 8.3.

### M4.3: How each source is drawn (AGREED 2026-12-02, DONE 2026-12-02)
- **Context.** Distribution of each kind of source in toys and treatment of an unphysical c < 0 (under M4.4 these rules
  matter for the toys only).
- **Facts.** Transfer-variance share by σ_c/c (→ SR / WC-comb / WC-tight): ≤ 10 % 18/60/46; 10-30 % 79/32/45; 30-50 %
  1.1/6.3/8.4; 50-100 % 1.2/0.9/0.4; > 100 % 0.4/0.6/0.3. Rows ≤ 30 % (190 of 348 BFs; 348 is the count of this fact, 350 elsewhere in M4, see Writer-checks) carry 91-97 %, P(c < 0) < 0.04 %.
  120 BFs > 50 % are mostly charmless 1 ± 1 (85) and limits; largest in transfers: line 594 ψ(3770)K_L 0.50 ± 0.35, 4216
  D⁺D⁻K⁺ 0.43 ± 0.48, 4191 D_s\*⁺D⁻π⁺ 0.21 ± 0.12, 4162 ψ(3770)K⁺ 0.53 ± 0.37, each ≤ 0.03 % per σ. Ids with > 10 %
  asymmetry carry 0.1/0.3/0.4 % of the transfer variance, > 20 % none; leading rows (621, 710, 652, 697, 653/654, 619,
  730, 686, 655) symmetric. Existing conventions: node clamp at 0, M1 (b) truncation at 0, masked c = 0 ± 0. D_s0\* →
  D_sπ⁰ (100 +0 −19.8) % (M172.1): B = 1 − |N(0, 0.198)| gives mean factor ≈ 1.20.
- **Options.** Shape: (S1) Gaussian, symmetrized σ, except D_s0\*; (S2) bifurcated Gaussians; (S3) lognormal above 30 %.
  c < 0: (P1) clip each row at 0 after the map; (P2) redraw the toy (shifts the others' mean). D_s0\*: (D1) one-sided,
  nominal at the PDG central value; (D2) nominal moved to the mean (+20 %).
- **Decision.** S1, P1, D1, fixed seed, user decision. **Reason.** Shape and asymmetries change < 2 % of the transfer
  variance; clipping follows the table's conventions; PDG central value stays nominal as for every line.
- **Later.** Implementation: D_s0\* toys c / B with B = 1 − 0.2|z| clipped at 0.2; seed 20261202.
- **Now in:** BBBAR_FIT.md, section 8.4.

### M4.4: Analytic covariance or toys (AGREED 2026-12-02, DONE 2026-12-02)
- **Context.** Which of the linear covariance A Σ Aᵀ or toy spread is the result handed to M5, which the check, how many
  toys.
- **Facts.** Non-linear parts: clip and node clamp (rows with ≤ 1.6-2 % of the transfer variance), D_s0\* (0.08 % of the
  yield), τ rows (second order ≈ 15 % × 2.3 %), comb weight c_D × c_ℓ (small cross term). Toy precision 1/√(2N) on a σ
  (1000: 2.2 %, 500: 3.2 %), ≈ 1/√N on a correlation; small-eigenvalue eigenvectors noisy in toys. Toy cost with the
  M4.1 table: ms (≈ 5000 × ≈ 1000 sparse); full rebuild 4-7 s. Practice: Belle II R(D\*) note BELLE2-NOTE-PH-2025-031
  used 500 weight variations + PCA (SysVar) for BF systematics (`docs/B1_PIECE4_REVIEW.md` section 4). D_s0\* second
  moment about the nominal 0.198, about its own mean 0.198 √(1 − 2/π) = 0.119.
- **Options.** (a) analytic as result, 1000 toys as check (σ within ≈ 3 %, mean shift reported, larger differences
  investigated, not averaged); (b) toys (500-1000, PCA) as result, analytic as check: SysVar practice but toy noise in
  eigen-NPs; (c) analytic only: no check of the non-linear parts.
- **Decision.** (a), user decision; D_s0\* enters with its second moment about the nominal; the 20 full rebuilds of M4.1
  stay as structural check. **Reason.** Non-linear parts < 2 % of the variance; exact form gives noise-free eigen-NPs.
- **Later.** Review 2026-12-02: the D_s0\* analytic column was 0.2 c, corrected to the second moment for c ∝ 1/B,
  0.319 c. Check results: see "M4 implementation".
- **Now in:** BBBAR_FIT.md, section 8.5.

### M4.5: What M4 hands to M5 (AGREED 2026-12-02, DONE 2026-12-02)
- **Context.** Form and level (sources, rows, reduced) of the M4 output for M5, and where truncation happens.
- **Facts.** M5 needs ∂ν_i/∂s = Σ_row (∂ν_i/∂c_row) A_row,s per region and bin; ∂ν/∂c_row needs the ntuples (one
  weighted histogram per row via `m_row`); mode tables give totals only. Size: 614 rows (350 physical BFs) in the
  samples, ≈ 850 sources estimated (565 PDG ids, 32 override, 22 external, 6 R, 89 + 89 node sources, extra rel. errors,
  ≈ 40 components); dense matrix < 40 MB; `scipy` not installed. Sources independent, unit variance: Cov(c) = A Aᵀ.
  13 / 48 BFs carry 90 / 99 % of CC-comb → SR variance (totals). Shared NPs at B10 (f₊₋/f₀₀, D BFs, D(\*)ℓν) need named
  sources.
- **Options.** (a) full source model, truncation in M5 (`b_mode_c_sources.csv` + `bbbar_toys.SourceModel`); (b) truncate
  in M4 (leading K by totals, rest lumped): ranking by totals, lumped part loses correlations; (c) only the 614 × 614 row
  covariance: source names lost, nothing shareable at B10.
- **Decision.** (a), user decision. **Reason.** Exact, small, keeps the named sources for B10; every reduction made once,
  in M5, on the quantity entering the SR prior.
- **Later.** Same day the user asked what M5 means given that Part B fits only control regions; answered in the M5
  context (entry "M5 plan"). Implementation added a fingerprint (sha256 of names and A) checked by `load_np_outputs`.
- **Now in:** BBBAR_FIT.md, section 8.6.

### M4 implementation: code, checks and sizes (DONE 2026-12-02)
- **Context.** User: "implement M4" (2026-12-02).
- **Facts.** `pdg_match.py` sets beside every c its linear expression (`lin`, `a0`), sources `pdg:`, `ovr:`/`ext:<mother>:
  <key>`, `R:`, `erel:`, `limit:`, `unm:`, `interf:<node>`; table (`c`, `sigma_c`, `how`) unchanged; outputs
  `b_mode_c_sources.csv` (5735 entries), `b_mode_c_source_list.csv` (2377 sources). Linear σ = table σ_c except 24 τ rows
  (partner added, 15.0 → 15.2 %) and 4 node rows with shared inputs (453/2263, 4083/5626, ≤ 5 %). `bbbar_toys.py`:
  components, `write_common_json` (19 components), `SourceModel`, `sigma`, `covariance`, `delta_c`, `toys`,
  `yield_gradients`, `yield_sigmas`, `toy_check`, `rebuild_check`. Tests `test_bbbar_toys.py` 8 (≈ 1 min); other suites
  38 / 15 / 16. Checks: 1000 toys / analytic 0.962-1.001; 4000 toys, two seeds, 0.986-1.016; linear toys within 1.1 %;
  clips < 0.5 % on a transfer; toy mean shift +0.08 to +0.17 % (yields), ≤ 0.08 % (transfers). 20 rebuilds: exact for
  non-switching rows, τ rows median 0.014 σ_c (max 0.20); 0-6 rows per toy switch (K⁺ℓℓ / K\*⁺ℓℓ `node_ambiguous`,
  f₀(1500)K⁰), kept nominal by design. Sizes (independent → construction → with components): transfer → SR 0.37 → 0.370
  → 0.384 %; → WC-comb 0.60 → 0.601 → 0.752 %; → WC-tight 0.84 → 0.872 → 1.057 %; yields 1.78/1.97/1.70/1.76 % final.
- **Options.** none, implementation of M4.1-M4.5.
- **Decision.** Done as decided. **Reason.** –
- **Later.** Superseded design-time sizes: 0.4 / 0.8 % (4.1, 2026-11-24), 0.38 / 0.81-0.98 % (4.2, 2026-11-25).
- **Now in:** BBBAR_FIT.md, sections 8.2-8.7, 14; DECAY_TABLE_AND_PDG.md, section 10.2.

### M4 choices: implementation choices 1-8, made in the code for review (record, 2026-12-02)
- **Context.** Choices made while coding M4, not decided points.
- **Facts.** (1) BaBar 2011 (22) and φπ (12) shares applied to PDG ids (`BABAR_2011`, `PHI_PI`); 11 of 12 φπ ids used
  (S041.28 not). (2) D species per PDG value: rel. error × number of such D in the measured final state; a D\* counts
  also as a D⁰, a D₁/D₂\* as a D\*⁺; a parent decayed in the description replaced by the first alternative of its decay;
  D⁰ taken as 1.5 %. (3) LHCb chain from the exception reasons: S042.49 9.8 % linked to `pdg:S042.49` (inherits its φπ
  share), R\* 12.1 %, 30 % composition (D_s\*⁺ lines), D₁ 10 %, bridge (part of 4189 beyond 4186) on 8 three-body lines,
  D_s\*/D_s 44 %; fit fractions take the rest, trimmed in 7 entries (D₁′ and three-body π⁰ lines + B⁰ copies). (4)
  f₊₋/f₀₀ on non-SL rows of kinds exact, product, node, nonres, isospin, sign of the measured B (+1.51 % S042, −1.44 %
  S041), not on externals, overrides, τ rows; raises σ_c up to 26 % for precise modes (B⁺ → J/ψK⁺, σ_c 1.9 %). (5)
  D_s0\*: four 20 % extras merged into one one-sided source; analytic 0.319 c. (6) B⁰/B⁺ pairs (HFLAV overrides, LHCb
  B⁰ copies): common source with the smaller remaining rel. error, rest independent (D\*ℓν 2.24 % common, ρ 0.75). (7)
  τ line of a broad D\*\* state keeps its R only (partner under r_broad+gap, not drawn). (8) yield gradients per unit c
  (rows clamped at 0 keep a gradient).
- **Options.** none recorded.
- **Decision.** Implementer choices, not separately confirmed by the user. **Reason.** Follow the M4.2 decision text and
  the exception-entry reasons.
- **Now in:** BBBAR_FIT.md, sections 8.2-8.3 (partially: modes, trimmed 7 entries, pair 2.24 %, τ broad D\*\*); D-species
  counting rule (2) and the J/ψK⁺ +26 % example only here.

### M4 review: independent review by two readers (review, 2026-12-02)
- **Context.** Review of the M4 code before the record.
- **Facts.** Found and fixed: f₊₋/f₀₀ reached the LHCb externals via S042.49 (with the B⁰ sign on B⁺ lines) and 38 SL
  rows (now by row kind); 1 ± 1 / limit lines subtracted in a node were one lumped `unset:` source independent of their
  own rows (now own sources); overflow cap trimmed the 30 % composition on 4183/624 (fit fractions now carved last);
  D-species count missed the B-level D of descriptions with a sub-decay; D_s0\* analytic column 0.2 c instead of 0.319 c;
  rows clamped at 0 had no yield gradient; three tests could not fail on what they named (now strict).
- **Options.** none.
- **Decision.** All fixed. **Reason.** Effect ≤ 0.003 percentage points on the transfers.
- **Now in:** BBBAR_FIT.md, section 8.3 (one-line list).

### M5 plan: propagation into the SR prior, context and five points (AGREED 2026-12-02)
- **Context.** User asked (2026-12-02) what M5 means since every Part B fit is in the control regions. Answer: the
  parameters are fitted in CC-comb (+ WC-comb) with nominal c; the same weights go on the SR comb + hadB MC (B10); their
  inexactness becomes an SR prior of a few NPs. M5 computes the c part: c moves → CR prediction moves → tuning refits →
  SR changes directly and through the refit; what survives is the transfer (0.384 %, M4). MC only.
- **Facts.** Region totals (`m5/yield_level.py`), σ of SR comb + hadB yield (run1 e / run1 μ / run2 e / run2 μ): no
  tuning 1.90/2.14/1.96/2.13 %; free CC-comb normalization 0.34/0.67/0.40/0.51 %; N₁ refit alone 0.64/1.07/0.69/0.99 %
  (N₁ moves SR by 0.65-0.75 of its CC-comb change). Surviving change: run1-run2 ρ 0.96 (e) / 0.95 (μ), e-μ 0.42-0.72;
  4 × 4 eigenvalues 81.5/17.3/0.9/0.3 %. Fixed by documents: 4.1 b3, Fisher-gradient form of B_DESIGN_REVIEW section 3
  (σ_B/B = √(gᵀCg)/B_SR), M4.5, M4.2 r_s-LHCb, 4.2 shareable sources; the design review proposes one normsys per
  eigenvector. Not decided anywhere: which fit is linearized, free/constrained parameters (B4/B5), yield vs shape, the
  HESSE block, number/split of NPs, where u × D (B6) goes, output file. SR fit then (`fitting.py`, notebook 3): 2D MissM2
  × p_D_l, SR + D_M sideband channels, e/μ separate workspaces, runs merged, comb/hadB with staterror only, only
  normsys/staterror, bins below a threshold dropped; tuned and PID weights not on SR templates; `create_workspace` has
  no hook for extra modifiers. Per-bin derivatives need the ntuples.
- **Options.** Proposed plan M5.1 linearized objective via one shared function; M5.2 per-bin shape + yield as per-event
  weight variations; M5.3 two blocks + r_s-LHCb joint prior; M5.4 one eigen-decomposition, 99 %, rest lumped, shared
  sources named; M5.5 files per eigen-NP, code in `bbbar_toys.py`.
- **Decision.** Plan agreed by the user: the five points in that order, M5 before M6. **Reason.** –
- **Later.** Where u × D (B6) goes was not taken up in M5.1-M5.5 (open in this record).
- **Now in:** BBBAR_FIT.md, sections 1.1, 9 (context), 9.1; SR-fit to-dos in PART_B_PLAN.md, section 12.

### M5.1: What is linearized (AGREED 2026-12-02, DONE 2026-12-02)
- **Context.** Linearized tuning: δθ = H⁻¹ J_θᵀ V⁻¹ J_c δc, H = J_θᵀ V⁻¹ J_θ + prior precision, SR miss δY_SR = J_θ,SR δθ −
  J_c,SR δc, δc = A z; on Asimov MC; same J_θ and H give the parameter block. Question: which objective (regions, bins,
  parameters/priors, MC-stat and contamination terms).
- **Facts.** Totals demo (`m5/lin_demo.py`, e / μ): no tuning 1.92/2.13 %; free CC-comb normalization 0.36/0.62 %; N₁
  alone 0.66/1.04 %; all M2 parameters with priors (k_d1, s_gap need ntuples; a, ν fixed), CC-comb alone or + WC-comb
  0.66/1.03-1.04 %: only the free parameter moves on totals. Parameter block on totals 1.74/2.08 % > c block:
  constraining power must come from shapes. With totals N₁ and slope a degenerate (H singular); ν_nonres on the boundary
  of its half-Gaussian prior (no linear expansion). Old tuning: CC-comb only, per channel, 20 × 20 bins (MissM2 −4..10,
  p_D_l 0.2..4) with raw MC ≥ 1 mask, + α × nROE shape deviance (15 bins), 5 class weights, no priors, no MC-stat term,
  Optuna then Minuit. Left to B4/B5: joint CC + WC (agreed in principle), fit model (I10), θ_k and BB-lite (proposed),
  free/constrained. Per event ∂w/∂c_row = w / c_row exact; J_θ from `ModelWeights.event_weight`.
- **Options.** (a) one shared objective minimized by M6 and differentiated by M5; (b) frozen reference configuration in M5
  only, revisited at B5 (two codes to keep equal); (c) region totals only (fact 2: misses what matters).
- **Decision.** (a), user decision, with: linearization at start values on Asimov MC now, recomputed at the tuned point
  at B8; H in expected (Gauss-Newton) form; ν_nonres held fixed at its boundary; validation by a few full refits with
  shifted c; reference test configuration CC-comb + WC-comb, today's 2D bins, all M2 parameters with priors.
  **Reason.** Tuning and propagation cannot diverge; works for whatever B4/B5 choose.
- **Now in:** BBBAR_FIT.md, section 9.2 (and 3, 4).

### M5.2: Yield or shape (AGREED 2026-12-02, DONE 2026-12-02)
- **Context.** A c moves modes that sit in different places of MissM2 × p_D_l, so the SR miss can change shape; pyhf
  normsys (size) vs histosys (per-bin up/down).
- **Facts.** SR fit: MissM2 10 + 30 bins, p_D_l ≈ 50 bins, flattened over bins with total MC ≥ 10 (`bin_threshold`), bin
  list template-dependent and not returned; D_M sideband channel; e/μ separate, runs merged. Shape size unknown (no
  kinematics in mode tables); r_broad+gap, ε, r_SL move transfers by 1-7 % (B2), so shape plausible. Per event, NP k's
  relative weight change f_k = Σ_b (A_b u_k)/c_b + Σ_p (∂ ln w/∂θ_p) δθ_p,k; templates w (1 ± f_k), symmetric. Practice:
  R(D\*) note normsys + histosys from PCA of 500 variations.
- **Options.** (a) shape + yield via per-event weight factors (SR code fills its own up/down templates as histosys +
  normsys, plus a yield-only table per NP and SR channel); (b) per-bin arrays on a fixed bin list (tied to one binning
  and mask); (c) yield only (normsys): drops shape that cannot be shown small without the ntuples.
- **Decision.** (a), user decision; one NP name in every channel. User asked how the shape is evaluated: on the SR
  candidates, shape = bin ratio up / nominal; the refit term needs the same weighted histograms in the tuning regions.
  No new ntuple variables needed (daughter slots of both B, D_genMotherPDG, D_genGMPDG, D_CMS_p, ell_CMS_p,
  ell_genMotherPDG, fit variables, total_PIDweight, B_D_ReChi2 in `utilities.py`). **Reason.** Carries shape,
  independent of the SR binning; the yield table still gives normsys numbers if shape turns out negligible.
- **Now in:** BBBAR_FIT.md, section 9.3.

### M5.2 rule: data and MC are run by the analyst (STATED 2026-12-02)
- **Context.** Where the M5 code runs (M5.5 question).
- **Facts.** User: Belle II requires analysts to run data and MC themselves; they are not passed to agents. Toys and
  truth CSV tables are allowed.
- **Options.** none, user rule.
- **Decision.** M5 (and later scripts reading ntuples) written and tested here on mode tables, truth tables and
  synthetic samples; the user runs them. **Reason.** Collaboration rule.
- **Now in:** BBBAR_FIT.md, "Outputs at a glance"; PART_B_PLAN.md, section 5.

### M5.3: Combination with the uncertainty of the tuned parameters (AGREED 2026-12-02, DONE 2026-12-02)
- **Context.** SR prior = parameter block J_θ,SR C_θ J_θ,SRᵀ (C_θ = H⁻¹, the design review's "HESSE block") + c block.
- **Facts.** Independent by construction (c fixed in the tuning, 4.1 b3), except r_s-LHCb. Totals (upper values):
  parameter block 1.74/2.08 %, c block 0.66/1.04 % (e/μ). Parameter block on Asimov now, on the data fit at B8; c block
  always Asimov. r_s-LHCb: piece-3 refit of N₂, r_s held the 20 LHCb externals fixed; estimate σ(r_s) ≈ 0.07, ρ ≈ −0.3
  (refit not rerun; `scripts/mc_truth/p32_prior_scan.py`); LHCb parts ≤ 0.6 % of any transfer variance. pyhf
  constraints are independent unit Gaussians, so correlated parameters enter as eigenvectors. Tuning per lepton channel
  (B2.5) would make prior-dominated directions look independent between e and μ (a point for M5.4/B5).
  Addendum (same day): piece-3 constraint r_s = (D_s X − M_s)/(N₂ (U_s + f_s P)) (B⁰: M_s 5.68 %, U_s 3.97 %, P 8.16 %,
  f_s scanned 0-0.4), so β is analytic: δr_s = −δM_s/(N₂ (U_s + f_s P)); no refit needed.
- **Options.** (a) two blocks, each rotated to its own eigen-NPs (`bbbar_c_eig_k`, `bbbar_par_eig_k`), r_s-LHCb as a shift
  of the r_s prior centre (β from a piece-3 rerun or the 4.2 estimate); (b) one combined covariance and one NP set:
  fewest NPs, but mixes data- and c-driven directions, blocks no longer updatable separately; (c) as (a) with r_s-LHCb
  neglected (< 0.6 %).
- **Decision.** (a), user decision, β per source from the analytic relation, f_s at its piece-3 central value, range as a
  check. **Reason.** Keeps data-driven and c-driven directions apart; named c sources stay available for B10.
- **Later.** Open item e-μ correlation of the parameter block resolved by the joint e + μ tuning (M6.3). Implementation:
  M_s 6.650/6.815 % (B⁰/B⁺) with LHCb lines, σ(r_s) via β 0.092 at f_s = 0.2 (see "M5 implementation facts"). The
  proposed "joint prior" wording of the plan was replaced by the prior-centre shift.
- **Now in:** BBBAR_FIT.md, section 9.4; BBBAR_MODEL.md, section 6.5.

### M5.4: Truncation and split (AGREED 2026-12-02, DONE 2026-12-02)
- **Context.** The c block covers thousands of SR bins driven by ≈ 2000 sources; the SR fit needs a handful of NPs.
- **Facts.** Rank ≤ number of sources (≈ 2160), SVD of bins × sources gives NPs directly; parameter block ≤ 13
  directions. Totals: two eigenvalues 99 % (81.5, 17.3 %). What matters is size vs each bin's statistical precision (1 %
  on a 10 % bin irrelevant, on a 0.5 % bin not); raw covariance ranks by events. SR fit: e, μ separate workspaces (shared
  NP names correlate only in a combined fit). Sources also acting in the SR fit carry in the c block: f₊₋/f₀₀ 0.2 %, D
  species < 0.3 %, B⁰/B⁺ pairs 2.3 % of CC-comb → SR (46 % of CC-comb → WC-comb).
- **Options.** Metric (M1) whitened by expected SR bin statistics / (M2) raw events; number (K1) until 99 %, max 20 / (K2)
  fixed; rest (R1) yield as one normsys per SR channel, shape dropped and recorded / (R2) dropped / (R3) one extra NP;
  named (S1) fact-5 sources out of the rotation as `bbbar_c_src_<name>` / (S2) all rotated; split (P1) one decomposition
  over all SR channels / (P2) per lepton channel.
- **Decision.** M1, K1, R1, S1, P1, user decision; parameter block kept whole; truncation redone at B5 changes and at B8.
  **Reason.** Eigenvalues rank the effect on the fit; named sources can be tied to the SR fit's NPs at B10.
- **Later.** First real run (2026-12-04): the 20-NP cap binds (97.78 % kept, joint setup).
- **Now in:** BBBAR_FIT.md, section 9.5 (results 10.2).

### M5.5: Output, code and tests (AGREED 2026-12-02, DONE 2026-12-02)
- **Context.** Code location, outputs, and tests without the ntuples.
- **Facts.** Layout from 3.0: `bbbar_model.py` (M1-M3, B2), `bbbar_toys.py` (M4, M5); the shared objective is used by
  M6 too. The user's run needs classified candidates of the tuning regions and SR, the tuning configuration and the M4
  source model; only comb + hadB per event, other components as fixed histograms. Outputs aggregated only (H, C_θ, δθ,
  eigen-NPs, named NPs, yield table). Old tuning wrote `BBbkg_weights/*.json` (whitelisted). Testable here: synthetic
  candidates, full refit vs linearization, mode-table totals, eigen-decomposition, factors; scipy absent → numpy
  Gauss-Newton loop.
- **Options.** Code (C1) objective in new `bbbar_fit.py`, propagation in `bbbar_toys.py`, driver
  `scripts/5b_BBbkg_c_propagation.py`, loader shared with the tuning at M6 / (C2) everything in `bbbar_toys.py`, driver
  folded into the tuning (M6 work now). Outputs (O1) `BBbkg_weights/bbbar_c_nps_<config>.json` + `_yields.csv` / (O2)
  under `csv_output/`. Tests (T1) `test_bbbar_fit.py` + more in `test_bbbar_toys.py`.
- **Decision.** C1, O1, T1, user decision; to the question whether aggregated outputs may be committed and read by the
  agent: yes. **Reason.** Aggregated numbers like the sample tables; lets the agent check them and write the record.
- **Now in:** BBBAR_FIT.md, sections 9.6, 13, 14, "Outputs at a glance".

### M5 implementation: code and first run (DONE 2026-12-02; first run by the user 2026-12-04)
- **Context.** User: "implement M5" (2026-12-02).
- **Facts.** `bbbar_fit.py`: `Term`, `Part`, `Objective` (ν(θ, c), Poisson deviance + `prior_penalty`, `jac_theta` central
  differences, `jac_rows` exact per event incl. c² for the same row on both sides, expected Fisher F = Σ α Jᵀ V⁻¹ J + ½
  ∇² prior, Gauss-Newton `fit`); every M2 parameter fitted but ν_nonres; `ModelWeights.side_weights` (event weight
  unchanged to 1e-15). `bbbar_toys.py`: `propagate` (F, C, Δ = F⁻¹ (G + K B), r_s truth shift B, D = J_z − J_θ (Δ − B)),
  `rs_beta`, `eigen_nps` (whitening by √(total expected), named out, SVD, 99 % or 20, remainder per SR term, parameter
  block per channel), `np_yields`, `write_np_outputs`/`load_np_outputs` (fingerprint), `event_factors`, `validate_refits`.
  Driver per region as its notebook (CC-comb `MC_<ch>_comb`, `lgb_comb` → BCS on stored probabilities; WC-comb
  `B0_wc_<ch>`, BDT evaluated; SR `MC_<ch>_loose`, BDT evaluated, `lgb_tight` → BCS), PID weights everywhere, no π⁰,
  MC × 0.25, run1 + run2. Tests `test_bbbar_fit.py` 6 (≈ 2 min); bbbar_model 16, bbbar_toys 8.
- **Options.** none, implementation of M5.1-M5.5.
- **Decision.** Done as decided. **Reason.** –
- **Later.** First version of the driver followed the SR fit notebook (binning of the preliminary SR fit, D\* veto);
  changed 2026-12-03 (entry "M5 answers 2026-12-03, Q2"). Tests 6 → 9 with the M5 addendum. Per-channel first run and
  joint rerun 2026-12-04: separate section of the source.
- **Now in:** BBBAR_FIT.md, sections 3, 4, 9, 14.

### M5 implementation facts: M_s reconciled, synthetic dry run (finding, 2026-12-02)
- **Context.** Findings while coding M5.
- **Facts.** M_s from the upper-vertex D_s⁺, D_s\*⁺, D_s0\*⁺, D_s1(2460)⁺ of measured lines (not D_s1(2536)⁺, → D(\*)K):
  6.650 % (B⁰) / 6.815 % (B⁺); without the LHCb lines (moved into "measured" 2026-11-20) 5.683 / 5.779 %, matching the
  piece-3 inputs of 2026-11-19 (5.683 / 5.784). σ(r_s) from the c sources through β: 0.092 at f_s = 0.2 (JSON also
  f_s = 0, 0.4); largest single source the φπ rescaling. Synthetic dry run (not representative): SR c block 0.5-0.7 % of
  comb + hadB, parameter block ≈ 2.4 %, 20-NP cap binds, validation refits within 0.4 %.
- **Options.** none.
- **Decision.** Recorded findings. **Reason.** –
- **Later.** σ(r_s) at f_s = 0 / 0.2 / 0.4 is 0.128 / 0.092 / 0.072 (real run).
- **Now in:** BBBAR_FIT.md, section 9.4; BBBAR_MODEL.md, section 6.5 (M_s). Dry-run numbers only here.

### M5 review: independent review by two readers (review, 2026-12-02)
- **Context.** Review of the M5 code before the record.
- **Facts.** Fixed: validation refit built its truth at θ₀ instead of θ₀ + B z (36 % "disagreement" for β ≠ 0 sources,
  0.7 % after); `rs_beta` counted D_s1(2536) instead of D_s1(2460) (evt.pdl names); driver SR mask used raw counts
  instead of the fit's weighted rule; driver SR lacked the notebook's D\* veto; minor: warning when r_s not fitted,
  parameter-NP numbering per channel, reproducible test seeds, stricter assertions (r_s-LHCb path vs refit, SR miss in
  dry run). Checked correct: F = ½ Hessian of the deviance to 3·10⁻⁷, shape-term Jacobian, c derivatives to 5·10⁻¹³,
  `propagate` vs full refits, `eigen_nps` vs brute force, `side_weights` refactor.
- **Options.** none.
- **Decision.** All fixed. **Reason.** –
- **Later.** The "D\* veto added to the SR" and "SR mask as the fit's rule" fixes were reverted on 2026-12-03 (Q2 below):
  SR without D\* veto, M5's own ≥ 10 expected-events rule.
- **Now in:** BBBAR_FIT.md, section 9.7 (truth fix only).

### M5 Q1: BCS in the SR fit notebook (asked 2026-12-02, answered 2026-12-03)
- **Context.** `Notebooks/3_fitting_cabinetry_2d_SR.ipynb` (cell 5) selected the SR with `query(lgb_tight)` only; the
  `MC_*_loose` trees have no BCS since 2026-12-01, so templates had several candidates per event, unlike the decided
  chain `lgb_tight` → BCS (B2.3) and the exported SR tables.
- **Facts.** The driver followed the decided chain.
- **Options.** none, user answer.
- **Decision.** User (STATED): the notebook is outdated; the correct SR chain is `lgb_tight` → BCS. **Reason.** –
- **Now in:** PART_B_PLAN.md, section 12 item 8; BBBAR_FIT.md, section 2.1.

### M5 Q2: SR fit weights, samples, D\* veto and SR bins (asked 2026-12-02, answered and changed 2026-12-03)
- **Context.** The SR fit used neither PID nor π⁰ weights, scaled D\*\*ℓν broad × 1.435 and the gap × 0, and e and μ
  excluded different templates (e: D\*\*ℓν, D\*τν, D\*\*τν, gap; μ none). The driver approximated the fit's mask.
- **Facts.** User: the notebook is very preliminary (Asimov only, most systematics missing), an incomplete reference, not
  a template; the SR is blind and studied on MC only, so far without correction weights; the CR study compares data and
  MC and needs the corrections (as Part A).
- **Options.** Copy the notebook (D\* veto, its bins) vs follow Part A's SR definition.
- **Decision.** Driver changed: SR without D\* veto (as Part A `bdt_cut_optimization.load_candidates` and the SR sample
  tables); SR bins by M5's own rule (≥ 10 expected events, all MC, base weights); PID weights kept in every region incl.
  the SR so CR and SR carry the same MC weighting in the transfer (implementer choice, to revisit if the user prefers
  the SR without them). **Reason.** Notebook is not a template; consistent weighting across the transfer.
- **Later.** User confirmed PID in every region incl. SR (M5 addendum item 5, 2026-12-03); "whether the SR keeps PID
  weights" still listed to revisit at B10. B10 must use the SR fit's own mask (the driver approximates it as all generic MC × 0.25). (Q1-Q3 were also recorded together as M5-QA, 2026-12-03.)
- **Now in:** BBBAR_FIT.md, sections 2.1, 2.2 (SR mask), 2.3; PART_B_PLAN.md, section 12 items 2 and 8.

### M5 Q3: π⁰ efficiency correction (asked 2026-12-02, answered 2026-12-03)
- **Context.** π⁰ correction applied to SR MC (3_Plot_norm) but not to CC-comb or WC (6_Plot_BBbkg, 5_Plot_WC); the driver
  followed the notebooks; for M6/B5 the regions should be treated alike.
- **Facts.** User: π⁰ weights not ready, only needed for the D\* veto region, not part of this work.
- **Options.** none, user answer.
- **Decision.** No π⁰ weights in the driver (any region). **Reason.** Only relevant to the D\* veto region.
- **Now in:** BBBAR_FIT.md, section 2.3; PART_B_PLAN.md, section 12 item 8.

### M5-run1: first M5 run on the ntuples, per lepton channel (finding, user run 2026-12-04; checked 2026-12-04)
- **Context.** First real-sample run of `5a` and `5b` (reference configuration with the addendum, one setup per
  channel), before M6.3 made the setup joint.
- **Facts.** Committed `continuum_priors.json`, `bbbar_c_nps_kinematic-2d_CC+WC_run1+run2.json`; yields CSV first
  not committed because `.gitignore` did not whitelist CSV in `BBbkg_weights/` (line added 2026-12-04). 1018
  whitened SR bins; 20 c eigen-NPs (cap binds, 97.6 %; first three 67 / 13 / 8 %), 10 named NPs, 34 parameter NPs
  (17 per channel); remainder < 0.05 % SR window, 0.25–0.37 % sidebands. Expected σ (e / μ, prior): N₁ 0.037 / 0.045
  (free), ε 0.050 / 0.058 (0.2), a 0.040 / 0.044 (free), N₂ 0.080 / 0.089 (0.13), θ 0.21 / 0.24 (0.35), r_SL 0.013 /
  0.015 (0.05), r_broad+gap 0.056 / 0.078 (σ_ln 0.62), s_gap 0.13 (1), k_dds 0.26 / 0.28 (1), k_etapipi 0.23 / 0.27
  (1), r_s 0.21 / 0.22 (0.25), k_d1 1.0 (1, no power), fakeD 1.2–1.8 %. SR yield σ (c block / parameter block):
  window e 1.06 / 1.07 %, μ 1.46 / 1.53 %; sidebands e 1.19 / 1.32 %, μ 1.55 / 1.90 % (yields 19 719, 7 826, 176,
  78). Leading c NP = B⁰ → D(\*)D_s(\*) family (φπ rescaling, S042.103 ± 21 %, S042.254, S042.98, S042.49, D_s0\*
  source), +0.9 % (e) / +1.3 % (μ) of the SR window, SR hadB +3.0 %, comb −0.2 %; hadB is 35 % of SR comb + hadB
  but 18 % (e) / 11 % (μ) of CC-comb and no parameter acts on measured lines, hence c block > region-total
  estimate of M5.1 (0.66 / 1.04 % for an N₁ refit). Second NP (13 %) same family vs BaBar 2011 DD̄K common part;
  third (8 %) R(D\*), R(D).
- **Options.** none (result).
- **Decision.** Shapes constrain most parameters well beyond their priors (on the totals they stayed at the priors,
  M5.1 fact 2); statistical expectation on MC that assumes the model describes the shapes (validation, design
  topic 7, must test). **Reason.** –
- **Later.** Superseded by the joint e + μ setup (M6.3; rerun 2026-12-04, commit c2bb5c2): parameter block
  shrinks, μ c block grows, 22 parameter NPs, 97.8 %, first NP 70 %. s_gap expected σ: 0.13 here (per channel) vs 0.095 on the
  joint setup (M6.7 text); traced in MM4 (≈ 0.13/√2).
- **Now in:** BBBAR_FIT.md, sections 10.2-10.4 (current joint numbers; one "Was" line).

### M5-validate: validation of the linearization; M5 DONE (finding, 2026-12-04)
- **Context.** Whether the linearized propagation holds on the real samples.
- **Facts.** User rerun `--validate 3` (per channel): three full nonlinear refits with the c of one source shifted
  by 1σ (largest refit sources, two with r_s–LHCb β ≠ 0): largest parameter shift 0.033–0.052, refit − linear ≤
  0.0003 (< 1 %), SR miss differs 0.3–1.0 %; rerun reproduced JSON and yields CSV exactly. Joint setup later:
  Δθ 0.042–0.057, ≤ 0.0004, SR miss 0.74–1.09 %.
- **Options.** none.
- **Decision.** **M5 DONE** (2026-12-04). **Reason.** Linearization holds on the real samples.
- **Now in:** BBBAR_FIT.md, section 10.5.

### M5-sgap-sigma: two expected σ of s_gap (finding 2026-12-04; traced 2026-12-05, MM4)
- **Context.** The record quotes two expected σ for s_gap.
- **Facts.** 0.13 from the first M5 Asimov run (per channel, 2026-12-04); 0.095 "on the real samples" in M6.7's
  second finding (joint e + μ setup, committed outputs `expected_sigma`). Mismatch tracing attributes 0.095 to the
  joint fit (M6.3).
- **Options.** none.
- **Decision.** Both quoted with their source; current value is the joint one. **Reason.** Different setups.
- **Later.** Traced 2026-12-05 (MM4): 0.13 is per lepton channel, 0.095 the joint e + μ fit.
- **Now in:** BBBAR_MODEL.md, section 6.12 and "Parameters at a glance".

## 8. The tuning fit (M5 addendum, M6)

Control-region scope, MC statistics, continuum priors, the tuning script (M6.1-M6.8) and its first run on data.

### M5 addendum 1: automatic binning of Part A (AGREED and DONE, 2026-12-03)
- **Context.** After M5 was coded the user asked to use Part A's automatic binning; M5.1's reference
  configuration had its own binning.
- **Facts.** Part A rule `bdt_cut_optimization.auto_cr_bins`: BCS candidates of the region in the D_M window, data
  and MC together, unweighted; each axis from the 0.1 % to the 99.9 % quantile, rounded outward to 0.5 (MissM2) and
  0.1 (p_D_l); 20 bins per axis; overflow folded into the edge bins. Example (M5 run): CC-comb window e MissM2
  −11.0 … 9.5, p_D_l 0.4 … 4.1, 20 × 20.
- **Options.** none, user decision.
- **Decision.** (user) Part A rule for CC-comb and WC-comb; the same rule on MC only for the SR (blind); every
  binning written to the outputs. Implemented as `bbbar_fit.auto_edges` (reviewer checked: equals `auto_cr_bins`
  on the same samples; `bin_index` equals Part A's). **Reason.** One binning convention with Part A.
- **Now in:** BBBAR_FIT.md, section 2.2.

### M5 addendum 2: MC statistics by Barlow–Beeston-lite (AGREED and DONE, 2026-12-03)
- **Context.** The user asked why MC statistics were missing from the M5 objective.
- **Facts.** MC at 4 × data luminosity; the MC term adds about 25 % to each bin's variance.
- **Options.** none, user decision.
- **Decision.** (user) Barlow–Beeston-lite: bin variance ν + Σw² in the linearization; the closed-form factor per
  bin in the tuning fit (no extra parameters). **Reason.** MC statistics are a sizeable part of the bin variance.
- **Later.** Independent review 2026-12-03: deviance now includes the shape term in its per-bin factor (curvature
  = Fisher to 0.2 %); MC statistics scale with the group normalizations. Rewritten in numerically stable form in
  M6.6 (2026-12-04).
- **Now in:** BBBAR_FIT.md, sections 3.2, 3.3.

### M5 addendum 3: the other components in the control regions (AGREED and DONE, 2026-12-03)
- **Context.** In M5.1 every component other than comb and hadB was a fixed histogram; the user asked whether
  the BBbar model applies to them.
- **Facts.** The model applies to every BB̄ event whose B decays are known. Per component (CRs; SR stays comb +
  hadB): comb both B; hadB, signal and normalization modes (Dτν, D(\*)ℓν, D\*\*ℓν, gap, other signal) the B that
  made the D and lepton, no separate contamination prior (r_SL, r_broad+gap and the c carry it); fakeL the B of the
  D; fakeD from BB̄ (`B0_isContinuumEvent == 0`) the lepton's B if the lepton is real; fakeTracks none; every qq̄
  event (`B0_isContinuumEvent == 1`) none.
- **Options.** none, user decision.
- **Decision.** (user) Normalizations: signal/normalization modes by the model; "other TDTl" a check category that
  must be empty (driver stops otherwise); fakeL no extra prior, misID systematic later from the Belle II PID
  fake-rate uncertainty (to-do); fakeD free, one per region and channel, fitted with D_M-sideband histograms of each
  region in the same fit (as the SR fit); fakeTracks prior 20 %; qq̄ prior from off-resonance (Part A's partition
  by event origin). **Reason.** Model consistency across all BB̄ components; fakeD measured by sidebands rather
  than fixed factors.
- **Later.** Superseded the design-time contamination priors (5 % Dℓν/D\*ℓν, 15 % Dτν/D\*τν, 30 % D\*\*τν, 50 %
  D\*\*ℓν + gap, 20 % fakeL; design review section 3) and the fixed fakeD factors 0.87 / 1.0. Normsys made linear
  after review (1σ = width exactly; with (1 + w)^θ it was ln(1.2) = 18.2 % for 20 %).
- **Now in:** BBBAR_MODEL.md, section 1.3; BBBAR_FIT.md, section 2.5.

### M5 addendum 4: daughter-slot columns and empty sides (STATED, user 2026-12-03)
- **Context.** Whether the classification needs special cases for candidates without a B ancestor.
- **Facts.** (user) Daughter-slot columns are filled for every candidate whose D or lepton is real and comes from a
  B decay; empty for fakeTracks and for particles matched to the Υ(4S) or to Geant4 secondaries.
- **Options.** none, stated fact.
- **Decision.** An empty side gets class `no_b` and weight 1 in `bbbar_model`; no special case. **Reason.** Follows
  from the stated filling rule.
- **Now in:** BBBAR_MODEL.md, section 1.3 and "Model classes at a glance".

### M5 addendum 5: PID corrections in every region (AGREED, user 2026-12-03)
- **Context.** Which regions get PID weights.
- **Facts.** The user first asked for the control regions only, then corrected it the same day.
- **Options.** (a) CRs only (first request); (b) every region incl. SR.
- **Decision.** (b), user. **Reason.** CR and SR predictions carry the same MC weighting in the transfer (M5-QA).
- **Later.** Whether the SR keeps PID weights is listed again for B10.
- **Now in:** BBBAR_FIT.md, sections 2.3, 15.

### M5-addendum-review: implementation and independent review (finding, 2026-12-03)
- **Context.** Implementation of the addendum (`bbbar_fit.py` groups, `Norm` free / normsys with shape term,
  BB-lite, `auto_edges`; driver; `scripts/5a_continuum_priors.py`; tests `test_bbbar_fit.py` 9, bbbar_model 16,
  bbbar_toys 8) and its independent review.
- **Facts.** Findings fixed: Part A's cut parser only cuts `combinatorial_prob` from above, so `lgb_comb`
  (`combinatorial_prob > 0.5`) could not be passed: 5a applies the region cut itself and measures at the open cut
  (cut → BCS kept), driver compares selection strings directly; deviance includes the shape term (curvature = Fisher
  to 0.2 %); MC statistics scale with group normalizations; normsys linear (was (1 + w)^θ, 18.2 % for 20 %); weak
  test assertions made strict. Checked correct: `auto_edges` = `auto_cr_bins`, `bin_index` = Part A's, API calls and
  signatures, file paths and trees match the notebooks.
- **Options.** none, review fixes.
- **Decision.** All fixed the same day. **Reason.** Review findings.
- **Now in:** BBBAR_FIT.md, sections 2.5, 2.6, 3.3 (current form only).

### M5-continuum: continuum prior measured once from off-resonance (AGREED and DONE, user proposal 2026-12-03)
- **Context.** Rerunning the off-resonance sample in every fit is slow; the user proposed to measure it once and
  store it.
- **Facts.** Part A (`offres_cr` with beam-energy correction): off-resonance data/MC depends on the BDT output
  (1.10 → 1.56 across `continuum_prob` slices; R = 1.07 ± 0.03 at the SR cut), so the prior depends on each region's
  cut. Wrong-charge off-resonance trees exist but were never checked. First values (2026-12-04): CC-comb e 1.085 ±
  0.032, μ 0.909 ± 0.046; WC-comb e 1.095 ± 0.054 (577 data), μ 1.035 ± 0.087 (186 data; the record wrote 1.036,
  the JSON holds 1.03548); SR e 1.111 ± 0.042, μ 0.969 ± 0.052; WC-tight e 1.238 ± 0.081, μ 1.032 ± 0.099. WC-comb R_err
  5.4 / 8.7 %, none `low_stat`; μ shape term rests on 14 dof; off-resonance MissM2 extends to about −15.
- **Options.** (a) rerun off-resonance in every fit; (b) measure once per region cut and store (user proposal).
- **Decision.** (b), AGREED same day: `scripts/5a_continuum_priors.py` stores R, R_err, n = max(|R − 1|, R_err),
  δ with the selection in `BBbkg_weights/continuum_priors.json`; fits use n as prior width and δ as per-bin shape
  variance; an entry whose selection differs from the region's current cut stops the fit until 5a is rerun; entries
  with < 100 data candidates flagged. **Reason.** Fast fits; per-selection storage because R depends on the cut.
- **Later.** `lgb_comb` retune at B7 makes the entries stale (rerun 5a).
- **Now in:** BBBAR_FIT.md, section 2.6.

### M6-context: the old tuning and what exists for the new one (facts, 2026-12-04)
- **Context.** M6 is the last coding point of step B1: make the tuning fit the M2 model on data with the shared
  objective, so tuning (B5) and propagation (M5) are one function. Tuning configuration itself is decided at B4/B5;
  M6 builds the machinery with options.
- **Facts.** Old `scripts/5_BBbkg_weights_optuna_minuit.py` (1120 lines): CC-comb only, per lepton channel, run1 +
  run2 together; pre-cut without `ell_p < 4` (mode tables and M5 use `offline_cut` with it); no BCS (trees without BCS
  since 2026-12-01); `common_cut` = D_M window, `fakeD_prob < 0.1`, `sig_prob < 0.1`; fixed fakeD factors 0.87 (run1)
  / 1.0 (run2), obsolete; PID column `total_PID_weight` (notebooks and M5 use `total_PIDweight`); fit models
  kinematic-2d (20 × 20), kinematic-2d-plus-roe (α × nROE shape term), missm2-roe-2d; fixed bin mask raw MC ≥ 1;
  Optuna (TPE) then Minuit (MIGRAD, HESSE, MINOS), its HESSE of the composite deviance not a validated covariance
  (own comment); 6 output files `best_bbbar_weights_*.json`; baseline weights 2.097 / 0.001 / 0.690 / 0.001 / 0.212
  (two on the lower bound), deviance 713. Already existing: M5 driver loader, `bbbar_fit.Objective` (agreed
  configuration, `deviance` with curvature = Fisher, Gauss–Newton `fit`), `ModelWeights.event_weight`. M5 run:
  expected σ far below the priors for N₁, ε, r_SL, r_broad+gap (well conditioned on Asimov).
- **Options.** none (facts).
- **Decision.** Plan table M6.1-M6.5 proposed and AGREED (user, 2026-12-04). **Reason.** Old script fits the
  deprecated five-class model with a hand list of measured modes (`dmID`), no priors, CC-comb alone.
- **Now in:** BBBAR_FIT.md, section 1 ("Previous tuning"); BBBAR_MODEL.md, section 1.2.

### M6.1: script layout (AGREED and DONE, 2026-12-04)
- **Context.** Where the new tuning lives.
- **Facts.** The old script is outdated (fits the old model).
- **Options.** (a) rewrite in place, old version only in git history; (b) old script to `Old_scripts/` unchanged,
  new tuning written from scratch.
- **Decision.** (b) (user): old script moved to `Old_scripts/` unchanged; tuning rewritten on the shared objective
  (`scripts/5_BBbkg_tuning.py`); M5 driver loader moved to `scripts/tools/bbbar_io.py`, used by driver and tuning.
  **Reason.** One loader for propagation and tuning; old script fitted the deprecated model.
- **Now in:** BBBAR_FIT.md, sections 13, 14.

### M6.2: optimizer (AGREED and DONE, 2026-12-04)
- **Context.** How to minimize `Objective.deviance` (about 17 parameters per lepton channel: M2 parameters, fakeD
  normalizations, continuum and fakeTracks nuisances) and obtain the covariance.
- **Facts.** Old script used Optuna because its bounded class weights ran into bounds; new objective smooth, priors on
  every parameter but N₁, a and the fakeD norms, well conditioned at the start. Bounded: r_broad+gap > 0, fakeD norms
  > 0, ν_nonres in [0, 1] (half-Gaussian; held fixed in M5). Deviance profiles the BB-lite factor in closed form;
  curvature = Fisher (0.2 %), so HESSE and M5 covariance are the same quantity. iminuit 2.33.0 installed here for
  tests.
- **Options.** (a) Minuit only (MIGRAD strategy 1, 2 as retry, limits, HESSE, MINOS optional, Gauss–Newton restart);
  (b) Optuna then Minuit as before: slower, only useful with several minima, nothing indicates them; (c) Gauss–Newton
  only with its Fisher matrix: no dependency but no limits and no HESSE check.
- **Decision.** (a), user; ν_nonres fitted within [0, 1] (at B8 propagation uses its fitted value, or fixed if it
  stays at 0). **Reason.** Deviance smooth and regularized by the priors.
- **Later.** Chain hardened by M6.7 (b1, c1: best attempt kept, safe Gauss–Newton, SIMPLEX); ν_nonres in two stages
  (M6.7 f1).
- **Now in:** BBBAR_FIT.md, section 5.1.

### M6.3: configuration options and defaults (AGREED and DONE, 2026-12-04)
- **Context.** Settings decided at B4/B5; the code offers them as options with a default, recorded in the output.
- **Facts.** 2D + nROE form counts every event twice: deviance not a likelihood, HESSE not a covariance;
  missm2-roe-2d is one histogram. Joint CC-comb + WC-comb AGREED in principle (WC-comb separates N₂ from N₁,
  constrains r_SL). Physics parameters same for e and μ; separate fits make the SR see their uncertainties as
  independent (M5.3 fact 6). M5 expected σ: k_d1 1.0 (= prior, no power), s_gap 0.13, ε 0.05, r_SL 0.013; r_SL and ε
  "prior or free" open at B4. fakeD and continuum per region and channel, not per run.
- **Options.** Fit model: kinematic-2d / missm2-roe-2d / 2D + nROE (study only). Regions: CC-comb + WC-comb /
  CC-comb alone. Channels: joint e + μ with shared physics parameters / one fit per channel. Parameters: all M2 with
  priors, fix or drop prior per parameter. Runs: together / one.
- **Decision.** Recommended defaults (user): kinematic-2d; CC-comb + WC-comb; one joint e + μ fit with per-channel
  fakeD, continuum, fakeTracks nuisances (separate fits as cross-check); all M2 parameters with priors, ν_nonres in
  [0, 1]; run1 + run2 together. The M5 driver follows (one joint setup). **Reason.** Physics parameters are the same
  for e and μ; joint fit carries the e–μ correlation.
- **Later.** 5b rerun on the joint setup 2026-12-04 (see M5-run1 "Later").
- **Now in:** BBBAR_FIT.md, "Fit setup at a glance", sections 2.1, 2.2.

### M6.4: outputs and checks (AGREED and DONE, 2026-12-04)
- **Context.** What the tuning writes and how its result is checked before use (B5-B8, B10).
- **Facts.** Tuning runs on CR data (not blind); result is a few numbers the user allows to commit (M5.5). The
  repository is public on GitHub; plots of Belle II data need collaboration approval before public showing; MC-only
  plots already committed. On Asimov HESSE must reproduce M5's covariance. M5 validation refits took minutes per
  channel.
- **Options.** Outputs O1 JSON (config, binning, status, EDM, values, HESSE/MINOS, correlations, prior pulls,
  σ_post/σ_prior, deviance per term, expected σ) + terms CSV. Plots P1 outside the repo / ignored folder
  `BBbkg_weights/plots_local/`; P2 committed. Checks C1 Asimov closure first (start values, HESSE vs M5 within a few %)
  then data, optional `--toys N`; C2 Asimov only.
- **Decision.** O1, P2, C1 (user). Recommendation had been P1; the user chose P2 knowing the repository is public.
  **Reason.** Closure checks fit and M5 together; plots committed by user choice.
- **Now in:** BBBAR_FIT.md, sections 6.1, 7.1.

### M6.5: the old reweighting (AGREED and DONE, 2026-12-04)
- **Context.** Old `utilities.py` reweighting (class weights by `dmID`) obsolete with the new tuning.
- **Facts.** `measured_pdg_list` (utilities.py line 290), `prepare_bbbar_reweighting` (1648), `apply_bbbar_weights`
  (1697), `reweight_BBbar_background` (1744); used by the old tuning, a note in `fitting.py`, notebooks
  `6_Plot_BBbkg_{e,mu}_{run1,run2}` (2 cells each), `5_Plot_WC_e_run1` (2), `3_Plot_norm_e_run1` (1), plus two old
  scripts and an old notebook; new weight = `ModelWeights.event_weight` after `classify_samples`, on components in
  scope. Piece 5: merge into `utilities.py` at the end of B1.
- **Options.** (a) deprecate and replace with a helper `tuned_weights` (notebooks change one call; old functions warn
  until the notebooks switch, removed at the piece-5 merge); (b) remove now (notebooks without BBbar weights until
  the first tuning); (c) leave untouched.
- **Decision.** (a), user, with "please proceed" (M6 implemented next). **Reason.** No gap in the notebooks.
- **Later.** Implementation: `measured_pdg_list` is a list still used by the dmID classification, so no warning;
  the three functions warn (DeprecationWarning). Signature corrected (M6.8 fact 5): `tuned_weights(samples, tuning,
  region, channel, ...)`, four arguments, not three as first written; `allow_unusable` added by M6.8 f1.
- **Now in:** BBBAR_FIT.md, section 7.2; BBBAR_MODEL.md, section 8; PART_B_PLAN.md, section 15.

### M6-impl: implementation choices and independent review (DONE, 2026-12-04)
- **Context.** Writing `bbbar_io.py`, `5_BBbkg_tuning.py`, `minuit_fit`, `tuned_weights`, the 5b joint setup.
- **Facts.** Choices within the decisions: closure fixes ν_nonres at its start 0 (boundary; M5 linearizes without it,
  HESSE undefined on a limit), data fit floats it; closure criteria |θ̂ − θ₀| ≤ 0.05 σ_HESSE and |σ_HESSE/σ_exp − 1|
  ≤ 5 %; prior pulls Gaussian / lognormal ln(θ̂/median)/s / half-Gaussian θ̂/σ / N₂, r_s marginal / normsys θ̂;
  separate channels one JSON each; one US Letter page per term. Review findings, all fixed same day: (1) Gauss–Newton
  restart gave NaN with ν_nonres fitted (half-Gaussian prior infinite below 0), floated fixed parameters, ignored
  limits → GN without ν_nonres (`GN_EXCLUDED`), from last MIGRAD point, clipped; (2) `--no-prior` accepted any name
  and recorded a dropped Norm prior still applied → `check_options`; (3) 2D + nROE CSV/plots showed the nROE term
  unnormalized; (4) `--separate-channels --fix theta_fakeTracks_e` stopped at μ; (5) wrong setup label raised bare
  StopIteration → ValueError; (6) a test left `bbbar_io.SR_MIN_MC` changed. Tests: tuning 4, fit 9, toys 8, model
  16, pdg_match 38, decay_table 15; synthetic closure passes (23 parameters, 3184 bins); `tuned_weights` = fitted
  prediction to 10⁻⁹.
- **Options.** none (implementation).
- **Decision.** As listed. **Reason.** Within M6.1-M6.5.
- **Later.** Closure later runs without limits (M6.7); GN restart replaced by safe Gauss–Newton (M6.7 c1).
- **Now in:** BBBAR_FIT.md, sections 5, 6.1, 7, 14.

### M6-WC-tight: WC-tight templates get the control-region scope (STATED/AGREED, user 2026-12-04)
- **Context.** Which events `tuned_weights` weights in WC-tight.
- **Facts.** WC-tight is a control region whose data can be unblinded; not in the tuning, only validates it.
- **Options.** none, user decision.
- **Decision.** `tuned_weights(..., region='WC-tight')` weights every BB̄ event as in CC-comb / WC-comb (`cr_sides`);
  fakeD, continuum, fakeTracks normalizations stay 1 there. **Reason.** CR scope; no fitted normalizations exist.
- **Later.** "Blind until B9, then unblinded like any CR" still to confirm with the user (PART_B_PLAN 15).
- **Now in:** BBBAR_MODEL.md, section 1.3; BBBAR_FIT.md, section 7.2; PART_B_PLAN.md, section 2.

### M6-run1: first tuning run on data (finding, analyst 2026-12-04; checked 2026-12-04)
- **Context.** Analyst ran `5_BBbkg_tuning.py` (joint e + μ, CC-comb + WC-comb, kinematic-2d, 23 parameters, 1382
  bins) and `5b --validate 3` on the joint setup; commit c2bb5c2. Checked here by independent investigation plus
  adversarial verification (scratch code, no ntuples). 5b JSON date 2026-12-05 = analyst's local date (UTC+9).
- **Facts.** Closure valid, EDM 8.4·10⁻¹¹, start values to 10⁻⁹, but not passed: HESSE/expected 0.905 (r_s) …
  1.000 (k_d1); cause rounding noise of the deviance (HESSE steps 10⁻⁷-3·10⁻⁵ σ, deviance change 10⁻¹²-10⁻¹⁰;
  `bbbar_fit.py:350-360`; real bins up to 5386 events, synthetic ≤ 169; second HESSE moved r_s 0.995 → 0.941;
  finite-difference Hessian = Fisher to 10⁻⁴). Data fit not valid, EDM NaN, deviance ∞, nfcn 8000 (no call limit):
  unprotected GN restart jumped to θ = −1.42, direct-D± lines weight N₂(1 + θ) = −0.17 (`bbbar_model.py:712`), masked
  bin CC-comb_win_e 13 (0 data, 0.159 → −0.044) made the term ∞. Values there (not a minimum): N₁ 1.07, N₂ 0.40 (pull
  −4.1), r_s 1.58 (+2.3), ε −0.035 (−1.2), θ −1.42 (−3.1), a −1.74, r_SL 1.115 (+2.3), r_bg 0.109 (−3.6), k_etapipi
  1.60, s_gap 0.76, θ_qq CC-comb e +3.0, WC-comb e +5.1, fakeD 1.026-1.055, prior penalty 86.7. Outputs did not mark
  failure (`covariance_valid` true, "MC after tuning", NaN/Infinity tokens, closure did not stop, `tuned_weights`
  unchecked). Physical ranges existed only for r_bg, ν_nonres, norms (`bbbar_fit.py:466`). Data/MC before tuning:
  window 0.827-0.858, sidebands 0.954-0.978; mostly shape (free scale removes 7-35 % of Pearson χ²), falls with
  MissM2 and rises with p_D_l; not fakeD, not new (old tuning × 2.26 e / × 1.93 μ), not luminosity (Part A
  1.000 ± 0.004 in run2 sidebands; off-res 0.91-1.10). 8 plot pages US Letter.
- **Options.** none (finding).
- **Decision.** Tuned values must not be used; 5b (start values, independent of the data fit) is fine. **Reason.**
  Closure fail is numerical, not the model; data fit failed at an unphysical point.
- **Later.** M6.6-M6.8 fix the three causes; analyst rerun pending (2026-12-05).
- **Now in:** BBBAR_FIT.md, section 11 (11.1-11.4).

### M6-run1-QA: analyst answers on the data/MC difference and request for diagnostics (STATED, 2026-12-04)
- **Context.** Questions of fact 7 of the first run (origin of the data/MC shape difference).
- **Facts.** (analyst) (1) Window offset and slope already present before the `lgb_comb` cut, possibly slightly
  different; (2) run1 and run2 quite similar; all generic MC samples are 4 × data luminosity.
- **Options.** none, stated.
- **Decision.** Request (AGREED): code in the scripts that answers these questions directly from MC and CR data
  (window vs sidebands, before/after BDT cut, per run, per truth component and lepton origin), not by hand; part of
  B3. **Reason.** Reproducible diagnostics run by the analyst (ntuples not passed to agents).
- **Now in:** PART_B_PLAN.md, section 5 (B3 diagnostics script); BBBAR_FIT.md, section 11.4.

### M6-plan2: plan after the first run (AGREED, user 2026-12-04)
- **Context.** What to do before step B1 closes.
- **Facts.** Three separate defects (deviance noise, no physical limits / lost attempts / unsafe restart, unmarked
  outputs) and one physics question (data/MC difference).
- **Options.** none, plan agreed.
- **Decision.** M6 gets three more points, one at a time: M6.6 stable deviance; M6.7 robustness (limits, best
  attempt kept and every attempt recorded, safe GN restart, finite continuation for ν ≤ 0, fit mask); M6.8 outputs;
  then analyst rerun. Data/MC difference → B3 (fingerprints) with a user-run diagnostics script; data-fit values not
  read as physics until then. Piece 5 (recommended: keep modules, re-export from `utilities.py`, remove deprecated
  functions; decision on `Old_scripts/` needed) and notebook switch to `tuned_weights` after a valid tuning. Next: B4
  Use A from the 5b Fisher matrix; B3; C1 (first confirm `nMC_K_L` in the ntuples); B5/B6 after. **Reason.** Fix code
  before reading physics.
- **Later.** M6.6 and M6.7 DONE 2026-12-04, M6.8 DONE 2026-12-05; awaiting rerun.
- **Now in:** BBBAR_FIT.md, section 11.5; PART_B_PLAN.md, sections 3, 14, 15.

### M6.6: stable deviance (AGREED and DONE, 2026-12-04)
- **Context.** Deviance as coded carries ~10⁻¹² rounding noise at real statistics; HESSE's tiny steps pick it up,
  so the closure fails and every HESSE covariance is unreliable. Model, Fisher and M5 untouched.
- **Facts.** Losing precision per bin: Poisson part 2(μ − n + n ln(n/μ)) (size-n terms cancel to ~(μ − n)²/n) and
  γ = ½(b + √(b² + 4 n d²)), b = 1 − ν d². Rewrite: r = ν − n; g = γ − 1 = −2 r d² / (A + √(A² − 4 r d²)),
  A = 1 + ν d²; μ − n = r + g ν; penalty g²/d²; Poisson 2 n (x − log1p x), x = (μ − n)/n; 2 μ for n = 0; error scales
  with |μ − n|. Scratch test: same deviance (1.7·10⁻¹⁶), exactly 0 at Asimov, second differences 10⁻⁷-10⁻⁵ σ =
  Fisher, closure HESSE/expected 1.0000, stable on a second call. `m.precision = 1e-12/1e-10` fixed the synthetic case
  but not an independent toy with real-like statistics (second-call ratios 0.2-0.7). Old code set γ = 1 where d² ≤ 0;
  `extra = variance − ν` can be slightly negative → d² = max(d², 0). Bounded-transform error distortion: < 10⁻⁴ for
  r_bg on the real fit (σ 0.045), 0.983 synthetic (σ 0.62). Existing tests blind (bins too small).
- **Options.** (a) stable rewrite + test at ~100 × counts + HESSE diagnostics and closure deviance in JSON; (b) keep
  deviance, set `m.precision` (one line, not robust per the toy); (c) both (adds nothing, can hurt).
- **Decision.** (a), user, at once. Closure tolerance stays 5 %. **Reason.** Removes the noise at its source.
- **Later.** Implemented: `deviance_terms` stable form, ν ≤ 0 still ∞ (M6.7); HESSE flags in JSON; closure
  `deviance_at_start` (must be 0 to ~10⁻¹⁴); `test_stable_deviance` (5·10⁵ events per bin; old code fails with second
  difference / Fisher = 114 for the normalization). No committed number moves (M5 does not use the deviance).
- **Now in:** BBBAR_FIT.md, sections 3.3, 6.1, 11.2.

### M6.7-QA: role of M6 vs steps B4-B8 (answer to the analyst, 2026-12-04)
- **Context.** Analyst asked what M6 does relative to the later steps.
- **Facts.** M6 is the code that tunes N₁, N₂, ε, θ, a, r_SL … on CR data. B4 decides free/constrained/fixed from the
  Fisher matrix; B5 fixes the settings; B6 pre-tuning at the baseline CC-comb, model choice by cross-predictions
  (CC-comb ↔ WC-comb, ↔ the band); B7 CC-comb cut on MC; B8 final tuning in the new CC-comb, result = SR prior. The
  first run was a first B6-like fit with default settings.
- **Options.** none.
- **Decision.** Reading rule: a large data/MC difference is expected and is the reason for the tuning; a fit that
  cannot converge to a physical point is a code problem (M6.7); a fit converging only far outside the priors says the
  model misses something (B3). **Reason.** Separate code defects from physics.
- **Now in:** PART_B_PLAN.md, sections 6-10; BBBAR_FIT.md, section 11.5.

### M6.7: robustness of the fit, items a-f (AGREED and DONE, 2026-12-04)
- **Context.** First run ended at an unphysical point because parameters had no physical limits, `minuit_fit` kept
  only the last attempt, and the GN restart had no limits or line search. Model unchanged.
- **Facts.** (`bbbar_model.py:700-745`, `bbbar_fit.py:466-560`) Limits were only r_bg (10⁻³, ∞), ν_nonres [0, 1],
  free norms. Physical ranges (weights ≥ 0): θ (−1, 1.2) (direct × (1 + θ), rest × (1 − θ S_d/S_r), S_d/S_r 0.833 B⁰ /
  0.310 B⁺); ε (−0.139, 1) (R 5.85 / 7.19); k_dds (−2, 2.27); s_gap (−0.053, 1.146) (map ratios w 0.127 … 19.8 of
  `bbbar_gap_shape_maps.json`, extremes the ππ lepton-momentum maps); k_d1 (−23, 13); N₁, N₂, r_s, r_SL > 0; a
  none (exp(a n)/⟨exp(a n)⟩). k_etapipi: κ < 0 removes 0.5 κ S_η/ΣBF_MC(ππ) from every ππ gap row; eight c = 0 B⁺ rows
  (lines 4012, 4013, 4039, 4040, 5555, 5556, 5582, 5583; 362 candidates, ~0.02 % per region) go negative; η rows
  negative for κ > 2 − 0.4 ν_nonres → range [0, 2 − 0.4 ν_nonres), half of N(0, 1); first run +1.60. 170 of 1382
  fitted bins predict < 1 (mask ≥ 1 raw MC). ν_nonres started 10⁻⁶ inside its boundary and ended there.
- **Options.** a: (a1) Minuit limits from the ranges, a none; (a2) reparameterize θ and gap nuisances; (a3) penalty for
  negative weights. b: (b1) record every attempt, return the best, never start from ∞; (b2) as before. c: (c1) safe GN
  (halved steps, projected, convergence flag, only if better) then SIMPLEX → MIGRAD; (c2) replace GN by SIMPLEX (a
  change of M6.2). d: (d1) keep ∞ for ν ≤ 0 (unreachable inside limits except ν = 0) and name the bins; (d2) finite
  quadratic continuation. e: (e1) keep ≥ 1 raw MC; (e2) ≥ 10 or merge bins. f: (f1) two stages (ν_nonres fixed at 0,
  then freed); (f2) free from the start; (f3) fixed at 0. k_etapipi alternative noted: ππ rate ∝ c × BF for κ < 0
  (bound ≈ −0.16); not taken, prior stays, revisit at B4 if it matters.
- **Decision.** a1, b1, c1, d1, e1, f1 (user), at once. **Reason.** The fit must end at a physical point and say how
  it got there; the failure came from negative weights, not the mask.
- **Later.** Implementation: `physical_limits(W)` (open bounds 10⁻³ inside; k_etapipi first [0, 1.999]);
  closure runs without limits (with limits the dry run failed: k_etapipi starts on its bound 0; s_gap HESSE/expected
  1.13 near the narrow range); JSON `status.attempts`, `kept`, `limits`, `nonpositive_bins`; `test_fit_robustness`.
  Note: the plan of M6-plan2 had listed "finite continuation for ν ≤ 0", but d1 (keep ∞) was chosen. k_etapipi
  upper limit 1.999 → 1.599 (2026-12-05, M6.7-F1). Fit mask to revisit at B5.
- **Now in:** BBBAR_FIT.md, sections 2.2, 5.1-5.3, 6.1; BBBAR_MODEL.md, "Parameters at a glance", 6.11.

### M6.7-F1: k_etapipi upper limit depends on ν_nonres (finding 2026-12-04, AGREED 2026-12-05)
- **Context.** Found during the M6.7 implementation.
- **Facts.** η rows stay ≥ 0 for κ ≤ 2(1 − ν·moved/S_η), moved/S_η ≤ 0.200, so κ ≤ 1.60 at ν_nonres = 1; the box
  [0, 2) is exact only at ν_nonres = 0; first run had κ = 1.595 with ν_nonres = 0.
- **Options.** (a) upper limit 1.6, safe for every ν_nonres (recommended); (b) keep [0, 2) (corner κ > 1.6,
  ν_nonres > 0 gives negative η weights).
- **Decision.** (a), user 2026-12-05: limit 2(1 − max moved/S_η) − 10⁻³ = 1.599 (was 1.999), computed from the η
  rows. **Reason.** A box limit valid over the whole ν_nonres range.
- **Now in:** BBBAR_MODEL.md, section 6.11; BBBAR_FIT.md, section 5.2.

### M6.7-F2: s_gap range from the toy maps (finding 2026-12-04, AGREED 2026-12-05)
- **Context.** Found during the M6.7 implementation.
- **Facts.** Range (−0.052, 1.145) from the toy gap-shape maps (ππ lepton-momentum ratios 0.13 … 19.8 in the tails);
  expected σ of s_gap on the real samples 0.095 > distance 0.052 to the lower limit, so s_gap may end on its limit
  with a HESSE error of limited meaning.
- **Options.** (a) keep the computed range and flag a parameter on or near a limit (recommended); (b) other ranges
  (not developed).
- **Decision.** (a), user 2026-12-05, until the recommended gap MC (M3) replaces the toy maps. **Reason.** Range is
  physical for the maps in use; the flag makes the limitation visible.
- **Now in:** BBBAR_MODEL.md, section 6.12; BBBAR_FIT.md, sections 5.2, 6.2, 15.

### M6.8: outputs of the tuning, items a-f (AGREED and DONE, 2026-12-05)
- **Context.** First run showed that a failed fit is not marked; its numbers look like a result.
- **Facts.** `config.covariance_valid` set from the fit model alone (`5_BBbkg_tuning.py:283`), true while
  `status.valid` false; `json.dump(..., default=float)` (line 296) wrote 570 `NaN` and 2 `Infinity` tokens; plots
  labelled "MC after tuning" (line 213), page title only tag and date (line 301); failed closure only printed and
  recorded; `tuned_weights` (`bbbar_model.py:1000`) never checks `status`/`closure`, would have applied θ = −1.42;
  Minuit has `fmin.has_parameters_at_limit` but no per-parameter flag; HESSE distorted within ~1σ of a limit.
- **Options.** a: (a1) `status.usable` (valid, HESSE accurate, finite deviance, no ν ≤ 0 bin, closure passed) +
  `status.reasons`, `covariance_valid` = model allows and usable; (a2) only fix `covariance_valid`. b: (b1) per
  parameter `at_limit` (< 10⁻³ of the range or of 1) / `near_limit` (< 1 HESSE σ), named but not unusable; (b2) none.
  c: (c1) NaN/∞ → null, `allow_nan=False`; (c2) as now. d: (d1) status in page title, unusable curve labelled "MC at
  the last fit point (fit not usable)", limit list on page 1; (d2) as now. e: (e1) data fit still runs after a failed
  closure, unusable, warning; (e2) stop before the data fit. f: (f1) `tuned_weights` raises unless
  `allow_unusable=True` (warning), plain dict accepted; (f2) warn only.
- **Decision.** a1, b1, c1, d1, e1, f1 (user), with the two M6.7 findings. **Reason.** Outputs must state plainly
  whether the result may be used; a failed data fit is still informative.
- **Later.** Implemented 2026-12-05: one-sided limit uses max(1, |bound|); unusable curve red; older JSON without
  the flag counts as usable only if valid and closure passed; `tuned_weights` now refuses the committed first-run
  JSON; `meta.decisions` cites M6.1-M6.8; tests: tuning 7, fit 9, toys 8, model 16, pdg_match 38, decay_table 15.
- **Now in:** BBBAR_FIT.md, sections 6.2, 7.1, 7.2.

## 9. Documentation and code layout

Pieces of step B1, code layout (piece 5), renamings and the reorganization of 2026-12-05.

### 1.F4: Piece-1 role in step B1 and the five pieces (record, 2026-11-12 to 2026-11-30)
- **Context.** Step B1 (former B0, renamed 2026-12-01) was split into five pieces: 1 generator classification (DONE 2026-11-12/13); 2 PDG comparison (DONE 2026-11-17); 3 unmeasured exclusive modes (DONE 2026-11-20: N₁/N₂ by quark process, LHCb-based c for D**D_s and D_sDπ, c = 1 ± 1 for the rest, isospin parameter for PYTHIA single charm); 4 priors (AGREED 2026-11-27, 4.1-4.8; rate corrections 166 exceptions DONE; coding as M1-M6, order AGREED 2026-11-28, M1 and M2 DONE 2026-11-30); 5 code layout (1.22).
- **Facts.** -
- **Options.** none.
- **Decision.** -
- **Now in:** PART_B_PLAN.md (step status; being written)

### 1.22 / Piece 5: code layout and committed inputs (AGREED 2026-11-12; final form PROPOSED 2026-12-04)
- **Context.** Step B1 was split into five pieces (old plan B.13; entry 1.F4); piece 5 fixes where the B1 code lives
  and which inputs are committed: `decay_table.py`, then `pdg_match.py`, `bbbar_model.py`, `bbbar_toys.py` and later
  `bbbar_fit.py`, `bbbar_io.py`.
- **Facts.** `Samples/dec/DECAY_BELLE2_rel08.DEC` (STATED, 1.6); `Samples/dec/evt_rel08.pdl` (EvtGen particle list of
  release 08) is the only source of names, PDG codes and charges; the cached PDG table `Samples/dec/pdg_bf_B_2026.json`
  belongs to piece 2. `utilities.py` (now split into utilities, fitting and plotting files) is the shared library; the
  classification and weights of the former `bbbar_reweighting.py` were already merged into it.
- **Options.** none at the time (user decision). After the first tuning run (2026-12-04) the final form was proposed:
  keep the modules and re-export from `utilities.py`, remove the deprecated functions, decide about `Old_scripts/`.
- **Decision.** `evt_rel08.pdl` committed next to the decay file; develop and test in separate modules; merge into
  `utilities.py` at the end of B1 if it fits. **Reason.** Modules testable in isolation during development; one
  shared library at the end.
- **Later.** The model-code modules followed the same rule (MC-order, 2026-11-28; M5.5, M6.1). Final form deferred
  until after a usable tuning (M6-plan2, 2026-12-04).
- **Now in:** BBBAR_MODEL.md, section 8; DECAY_TABLE_AND_PDG.md, sections 2.1, 11, 13; PART_B_PLAN.md, sections 3, 15.

### B1-P2-docs: structure of the piece-2 documentation (record, 2026-11-18 and 2026-12-01)
- **Context.** Bookkeeping of where piece-2 decisions were written.
- **Facts.** Review and record split 2026-11-18 (record = old sections 2-5k plus E6 discussion, unchanged); review
  renumbered 2026-12-01 (old sections 0, 1, 2, 3, 4, 6 → 4, 5, 6, 8, 9, 11); step and region renaming 2026-12-01
  (old B0-B9 → B1-B10; comb CR → CC-comb, WC with SR cut → WC-tight, WC → WC-comb, RS → CC). Old plan section B.13
  merged into the review 2026-12-01. Prompt for the next session moved to docs/NEXT_SESSION.md (R3).
- **Options.** none.
- **Decision.** Bookkeeping only. **Reason.** Review = current state, record = dated reasons.
- **Later.** 2026-12-05: content moved to DECAY_TABLE_AND_PDG.md / BBBAR_MODEL.md / BBBAR_FIT.md and this log; old files to be deleted.
- **Now in:** this log only.

### MC-order (= B1 coding order): order of the coding points and code layout (AGREED, 2026-11-27 to 2026-11-28)
- **Context.** Piece 4 decided the model; weights, parameters and toys still had to be coded, and B2 (the
  composition study) needed the class codes.
- **Facts.** No lookup from an event to its decay-file row existed (the old tuning keys on `dmID`), so the class
  function comes first. The scratch source model of 4.2 (session scratchpad 2026-11-24, `p42/`) was gone and had
  to be rebuilt as a committed file; its targets (piece-4 facts for 4.2): every σ_c within 3 %, transfers CC-comb
  → SR 0.38 %, CC-comb → WC-comb 0.81 %, yields 1.26 / 1.34 / 1.66 %. The mode tables hold per-side marginals
  only (comb product weight exact only on the ntuples); the truth files have no kinematics and no D₁ decays;
  propagating toys needs the B5 tuning code, drawing them does not.
- **Options.** none presented beyond the proposal (order M1 → M2 → M3 → B2 → M4 → M5 → M6).
- **Decision.** Order M1 → M2 → M3 (decision, then "probably deferred") → B2 on the mode tables → M4 → M5 → M6;
  modules `scripts/tools/bbbar_model.py` (M1, M2, M3 hook, B2 composition) and `scripts/tools/bbbar_toys.py`
  (M4, M5); tests `scripts/tests/test_bbbar_model.py`, `test_bbbar_toys.py`; merge into `utilities.py` once step
  B1 is complete (piece 5). User decision. **Reason.** Dependencies as in the facts.
- **Later.** M3 was not deferred (decided and done 2026-12-01). M5/M6 code went to `bbbar_fit.py` and
  `bbbar_io.py` as well (M5.5, M6.1). M4 DONE 2026-12-02, M5 2026-12-04, M6 implemented 2026-12-04.
- **Now in:** PART_B_PLAN.md, section 3 ("Coding order (AGREED 2026-11-28)"); BBBAR_MODEL.md, section 8.

### naming 2026-12-01: step numbers, design topics, plan split, region names (DONE, 2026-12-01)
- **Context.** The old plan had steps B0-B9, "discussion pieces" and one file for Parts A-C; control regions were
  called "comb CR", "WC", "WC with the SR cut", and the regular reconstruction "RS". "CR" alone was ambiguous (B2.1).
- **Facts.** Old step B0 was the decay-table step (old plan B.11-B.13); old CC-comb aliases: "comb CR", "RS pure
  corner"; band next to the SR: "RS band"; also "combinatorial control regions" for the three CRs together. In the model-code record (MC-names, same day): old piece-3/piece-4 section numbers in citations replaced by point numbers (old piece-4 section 3.3 = point 4.3; old piece-3 section 3.6 = point 3.3); the record was restructured (summary, big-picture tables, point table in front; dated record unchanged apart from the names).
- **Options.** none, user decision.
- **Decision.** Steps renumbered B0-B9 → B1-B10 (B1 = decay table); discussion pieces → "design topics 1-7"; the old
  plan split into PLAN_A/B/C; regions SR, CC-comb, WC-comb, WC-tight; RS → CC (correct charge); "BBbar background
  control regions" = CC-comb + WC-comb + WC-tight (user, 2026-12-01). **Reason.** Name regions by charge × BDT cut;
  "comb" rather than "sideband" because the D_M sidebands live in the same tables.
- **Later.** 2026-12-05: PLAN_B_BBBAR_MODEL, B_DESIGN_REVIEW, B2_COMPOSITION_REVIEW merged into PART_B_PLAN.md and
  the reference files.
- **Now in:** README.md (naming); BBBAR_MODEL.md, section 2.2.

### MC-map: map from the old layout of the model-code record (recorded, 2026-12-01)
- **Context.** The record was restructured and renamed on 2026-12-01 (see MC-names).
- **Facts.** Title "B0 model code" → "Step B1 model code"; old section 1 Decisions → "Points dealt with" + details
  section 1; section 2 files (`bbbar_model_norms.json` row added from 3.2); 3.0-3.2 unchanged numbers (share table of
  fact 6 moved to the big-picture tables); old plan B.13 piece 5 → section 4; step names B1 (composition) → B2, B3
  (Fisher) → B4, B4 (tuning code) → B5, B9 (hand-over) → B10; "piece-4 3.3" → point 4.3; "piece-3 3.6" → piece-3
  point 3.3.
- **Options.** none.
- **Decision.** Use the new names. **Reason.** Steps numbered from B1.
- **Now in:** this log (citation key for old texts); PART_B_PLAN.md, "Big picture: steps B1-B10".

### PLAN_B history: status updates of the Part B plan (record, 2026-12-01 to 2026-12-05)
- **Context.** Dated history of `docs/PLAN_B_BBBAR_MODEL.md`, retired 2026-12-05.
- **Facts.** 2026-12-01: split from the old plan (last update 2026-11-27); status from `B1_MODEL_CODE_REVIEW.md`
  (M1, M2 DONE 2026-11-30); share tables of 2026-12-01 added; regions renamed; B2 decisions added. 2026-12-04: M6
  first run checked (not usable); plan M6.6-M6.8; first B3 input. 2026-12-05: parameter table rewritten with full
  definitions (names r_bg, k_d1, k_dds, ν_nonres, k_etapipi, s_gap; fit ranges).
- **Options.** none (record).
- **Decision.** — **Reason.** —
- **Now in:** PART_B_PLAN.md (status); BBBAR_MODEL.md, section 6 (parameter table).

### Reorg-2026-12-05: documentation reorganized by topic; this log created (DONE, 2026-12-05)
- **Context.** The Part B documentation had grown as dated records per development step (B1_PIECE1-4_REVIEW,
  B1_PIECE2_RECORD, B1_PIECE2_CASES, B1_MODEL_CODE_REVIEW, B_DESIGN_REVIEW, B2_COMPOSITION_REVIEW, PLAN_B_BBBAR_MODEL),
  so the current value of a rule had to be searched across several files.
- **Facts.** Reference files written 2026-12-05 (line counts at first write): `docs/BBBAR_MODEL.md` (1085 lines), `docs/DECAY_TABLE_AND_PDG.md`
  (≈ 990), `docs/BBBAR_FIT.md` (834), `docs/PART_B_PLAN.md` (being written); each writer recorded what it left out
  and where it should go (the writers' reports, session notes, not committed; their content is in DT-checks,
  Writer-checks and this entry) and applied a review (BBBAR_MODEL 27 issues, BBBAR_FIT 26,
  DECAY_TABLE 31, none skipped; partial applications noted). Number mismatches were traced on the committed CSV/JSON
  files (section 10). Conflicts resolved in favor of the current source: CR scope (M5 addendum over M1-d); R for ε
  5.8504 / 7.1885 over 6.0 / 7.5; σ(w₃) 0.069 over 0.076; unitarity N₁ 1.134 / 1.170 (k = 1.10 / 1.13 named); θ
  transfers from M2 over 4.4; k_etapipi limit 1.599 over 1.999; r_bg as lognormal σ_ln = ln 1.86; first-look data
  numbers kept in BBBAR_FIT 11.4 (PART_B_PLAN B3 only the diagnosis plan).
- **Options.** (a) keep the dated records as the documentation; (b) reference files by topic (what is) plus one dated
  log (why), old files deleted (git history keeps them).
- **Decision.** (b) (user, "continue with DECISIONS_LOG.md"). **Reason.** Reference files stay short and current;
  history and rejected options stay findable under stable point ids.
- **Later.** Open after the reorganization (from the write reports; not edited by the writers): `scripts/README.md`
  and `README.md` list `Old_scripts/5_BBbkg_weights_optuna_minuit.py` as current and lack `5_BBbkg_tuning.py`, 5a,
  5b, `bbbar_fit/io/toys` and their tests; `scripts/README.md` says test_bbbar_model reads "12 sample tables" (now 16);
  `ANALYSIS_CONTEXT.md` sections 2-3 still describe the old reweighting (`dmID`, n-body classes), the old fakeD ±3.5 % /
  continuum ±15 % priors and the old sideband definition; `5_BBbkg_tuning.py` docstring (minimizer chain, "M6.1-M6.5")
  and `bbbar_toys.propagate` docstring ("per lepton channel") stale; code comments cite "M1 fact N" / old section
  numbers (now entries M1-a … M4.1 here). Moves still to check in the target files: PART_B_PLAN (B7) the PROPOSED I8
  line (run2 MC scaled to 490/fb with run1 + run2 template statistics), WC-tight "blind until B9", WC-comb following
  the B7 cut (PROPOSED), the band reaching 0.52 needs a looser comb cut, MCAmbulance rel09 widths (D₁′ℓν weights
  0.960 / 0.981, renormalize at B10); DECAY_TABLE the kinds-of-c row counts and gap-line lists; BBBAR_FIT the M4
  sizes and leading sources (S042.103 15.8 %, φπ 11.8 %, S042.87 10.7 %, R(D) 10.4 %, R(D\*) 8.1 %); BBBAR_MODEL 5.3
  D\*\*τν sums 0.133 / 0.143 % (done: it now says 0.133 / 0.143); luminosities (run1 ≈ 365/fb, run2 ≈ 125/fb, MC = 4 × data),
  the Belle II rule that analysts run data and MC, and the R(X)-note secondary/fake-lepton facts to
  ANALYSIS_CONTEXT.md.
- **Now in:** this log; README.md (file list).

## 10. Number checks and traced mismatches (2026-12-05)

Mismatches between records traced on the committed CSV/JSON files, and the checks made by the writers of the reference files.

### MM1: B → D± X, 23.2 vs 23.3 % (traced, 2026-12-05)
- **Context.** Two values, both labeled "CLEO 1997, ± 1.2", in piece 3 (3.5 and the generator-truth table) and in the
  first draft of BBBAR_MODEL 6.2.
- **Facts.** pdgapi 2026: summary S049.116 OUR AVERAGE 23.3 ± 1.2 %; listing S049S17: GIBBONS 1997B (CLEO, PRD 56
  3783) 0.232 ± 0.012 ± 0.004 (23.2 ± 1.3 %), BORTOLETTO 1992 (CLEO) 0.243 ± 0.038, ALBRECHT 1991H (ARGUS) 0.224 ±
  0.052, all in the average (BORTOLETTO 1987 0.204 ± 0.048 not); all rescaled to B(D⁺ → K⁻2π⁺) = 9.31 %.
- **Options.** none.
- **Decision.** Use the PDG average **23.3 ± 1.2 % (S049.116; CLEO 1997 alone 23.2 ± 1.3 %)**. **Reason.** 23.3 is
  the average, 23.2 is CLEO 1997 alone with its statistical error only.
- **Later.** Applied 2026-12-05 (commit a748949): BBBAR_MODEL 6.2 table (source "PDG S049.116 (CLEO 1997, CLEO 1992,
  ARGUS 1991)") and DECAY_FILE_ISSUES item 6 (line 147); pulls move slightly (MM2).
- **Now in:** BBBAR_MODEL.md, section 6.2; this log.

### MM2: MC average D± X 29.8 vs 29.7 %, D⁰ X 67.5 vs 67.2 % (traced, 2026-12-05)
- **Context.** Piece 3 quoted the MC B-average rates twice with different values (independent check 4.6.2 vs
  literature check 4.9); `truth_analysis.py` prints only per-flavor rates, the averages were made by hand.
- **Facts.** `truth_b_decays_summary.csv` cannot settle it (its "piece-2 c" column was rewritten after 3.3/3.4: B⁰
  D_s⁺ upper 9.60 vs 11.08 in the table). Rebuilt from the per-flavor rows (piece-2 c): B⁰ D± 3.27 + 45.7 = 48.97, D⁰
  8.21 + 39.9 = 48.11; B⁺ D± 11.69, D⁰ 85.08. Weight f₊₋ = 0.516: D± 29.7, D⁰ 67.2 (= 4.9; raw D± 30.8); f₀₀ = 0.4861
  (PDG M047R12, used by the toys): D± 29.8, D⁰ 67.1, raw 30.9; equal weights 30.3 / 66.6. 67.5 needs f₊₋ = 0.525
  while D± needs 0.514: not reproducible. With current c (f₀₀ = 0.4861): D± 29.5, D⁰ 66.6.
- **Options.** keep 29.7 / 67.2 and name f₊₋ = 0.516, or recompute with f₀₀ = 0.4861.
- **Decision.** Recommended: **D± 29.8 (raw 30.9), D⁰ 67.1 with f₀₀ = 0.4861, piece-2 c**; pulls D± +5.4 (vs PDG
  23.3 ± 1.2) / +2.4 (vs BaBar 25.4 ± 1.8), D⁰ +0.3; 67.5 treated as stale. One weight everywhere. **Reason.**
  Project's f₀₀; self-consistent.
- **Later.** Applied 2026-12-05 (commit a748949): BBBAR_MODEL 6.2 table (29.8 (30.9) / 67.1, pulls +5.4 / +2.4 /
  +0.3) and 6.4 text ("MC 29.5 % with current c, 29.8 % with piece-2 c"); DECAY_FILE_ISSUES item 6 (29.8 %).
- **Now in:** BBBAR_MODEL.md, sections 6.2, 6.4; this log.

### MM3: B2 rerun change "≤ 0.05 points" vs "CC-comb cells ≤ 0.1" (traced, 2026-12-05)
- **Context.** B2_COMPOSITION_REVIEW and PLAN_B said every number of 2026-12-01 moved by ≤ 0.05 points in the rerun
  of 2026-12-02 (B2.9); BBBAR_MODEL says ≤ 0.05 (CC-comb cells ≤ 0.1).
- **Facts.** B2.9 before/after: distances and leverages ≤ 0.05 (D(SR, CC-comb) 7.12 → 7.07, 1.17 → 1.14; leverages ≤
  0.02); CC-comb shares up to 0.1 at one decimal (23.8 → 23.9, 39.7 → 39.6; pin 39.66 → 39.60 = 0.06). Cause:
  run1_e_CC-comb lost 1.25 % of its comb candidates in the re-export, and the window-only selection drops the 0.8-1.0 %
  sideband.
- **Options.** none.
- **Decision.** Correct statement: distances and leverages ≤ 0.05 points, CC-comb shares ≤ 0.1 (e.g. N₁ PYTHIA same
  39.66 → 39.60 %). **Reason.** As the record shows.
- **Now in:** BBBAR_MODEL.md, section 3 (already right); this log.

### MM4: expected σ of s_gap, 0.13 vs 0.095 (finding 2026-12-04; traced 2026-12-05)
- **Context.** The model-code record quotes 0.13 (first M5 run) and 0.095 "on the real samples" (M6.7 finding 2); the
  first BBBAR_MODEL draft called the difference "not yet traced".
- **Facts.** 0.13: first M5 run (2026-12-04), one setup per lepton channel, each with its own copy of the physics
  parameters (the e / μ pairs of M5-run1). 0.095: joint e + μ fit (M6.3); `BBbkg_weights/bbbar_tuning_kinematic-2d_
  CC+WC_run1+run2.json` `parameters.s_gap.expected_sigma` = 0.09465 (closure HESSE 0.0945) and the 5b JSON `setups[0]`
  ("e+mu") `sigma.s_gap` = 0.09465. 0.13/√2 = 0.092. Both: Asimov Fisher at s_gap = 0, kinematic-2d, CC-comb +
  WC-comb, run1 + run2, same toy maps; limits do not enter an expected σ; "real samples" = MC ntuples. Joint expected
  σ of all parameters: N₁ 0.031, ε 0.040, N₂ 0.068, r_s 0.19, θ 0.18, a 0.033, k_d1 0.99, r_SL 0.0096, r_bg 0.045,
  k_dds 0.19, k_etapipi 0.18, s_gap 0.095 (ν_nonres fixed).
- **Options.** none.
- **Decision.** Current value **0.095 (joint e + μ)**; 0.13 is per channel (≈ 0.13/√2 combined). **Reason.**
  Different setups, not limits or maps.
- **Later.** Applied 2026-12-05 (commit a748949): every "Exp. σ" cell of BBBAR_MODEL (parameter table and section 6)
  from the joint JSON; "not yet traced" deleted in 6.12.
- **Now in:** BBBAR_MODEL.md, "Parameters at a glance", section 6.12; BBBAR_FIT.md, section 10.

### MM5: unmeasured single-charm exclusive share, 0.81 / 0.90 % vs 0.67 / 0.49 % (traced, 2026-12-05)
- **Context.** Piece 3 gives both (proposal facts 2026-11-19 vs point 3.3, 2026-11-20).
- **Facts.** Reproduced from `b_mode_pdg_table.csv` (hadronic rows, one open-charm hadron, decay-file BF). 0.67 /
  0.49 = class none only: B⁰ 0.94 minus vetoed 806 (0.27) and 1002; B⁺ 0.487 including the vetoed line 4349 (0.15 %).
  0.81 / 0.90 = classes none + limit, vetoed lines out: B⁰ + 0.14 (limit lines 743, 779, …; 45 lines); B⁺ 0.49 − 0.15 +
  0.57 (limit lines, mainly 4319 0.37, 4315 0.17; 75 lines). With c (what N₁ scales): 0.81 / 0.60 % (4319 c 0.188).
- **Options.** none.
- **Decision.** Both correct for their definitions; 0.81 / 0.90 is current. **Reason.** Different classes and dates.
- **Later.** Applied 2026-12-05 (commit a748949) in BBBAR_MODEL 6.3 ("0.81 / 0.90 % at the decay-file BF … 0.81 /
  0.60 % with c"); the 4.1 table quotes no share.
- **Now in:** BBBAR_MODEL.md, sections 4.1, 6.3; this log.

### MM6a: "σ on 8.2 % of the yield" of the N₁/N₂ lines (traced, 2026-12-05)
- **Context.** M1-b says the N₁/N₂ lines "carry σ on 8.2 % of the yield, 212 rows"; easily confused with "8.2 % of all
  B decays" (class-none BF of B⁰, really 8.14) and "14-32 % of the yield".
- **Facts.** From `bbbar_composition_shares.csv`: unmeasured exclusive lines in N₁/N₂ classes (`n1_excl`, `n2_excl`,
  `n2_ds_excl`, `n2_theta_direct`, `n2_theta_rest`), comb (both sides) + hadB, raw, CC-comb + SR + WC-comb: 8.20 %
  (with WC-tight 7.93 %, with c 8.52 %, per region 6.4-10.2 %). 212 rows not verified (426 charm none/limit rows with
  σ_c > 0 over four blocks ≈ 213 per pair).
- **Options.** none.
- **Decision.** Number right; wording to name the classes and the denominator. **Reason.** –
- **Now in:** this log (BBBAR_MODEL does not use the number).

### MM6b: WC-comb ℓ-side semileptonic share, "70 %" vs 75.9 % (values 2026-11-24 / 2026-11-26; traced 2026-12-05)
- **Context.** The piece-4 record says WC-comb's ℓ side is "70 % semileptonic" (4.2 facts) and elsewhere 75.9 % (4.6
  facts) and "45-77 % of the comb ℓ side" (piece-4 order).
- **Facts.** Committed shares (16 tables, window, view `ell` = comb ℓ side + hadB, the denominator of 75.9): WC-comb SL
  share 76.4 % raw / 78.2 % with c; e 70.1 % raw (72.2 %), μ 87.4 % (88.5 %). 75.9 % = all channels at the c of
  2026-11-26; 45-77 % = the same divided by the comb fraction (CC-comb 46.6, SR 52, WC-comb 77.5).
- **Options.** none.
- **Decision.** Correct statement: about 76 % of the WC-comb yield has a semileptonic ℓ-side B (e ≈ 70 %, μ ≈ 87 %);
  the "70 %" matches the e channel or an earlier c state (p42 scripts not kept). **Reason.** Different channel, date
  and c.
- **Now in:** BBBAR_MODEL.md, sections 2.5, 3 (shares); not otherwise used.

### MM7: are all 186 node rows drawn "through inputs"? (traced, 2026-12-05)
- **Context.** BBBAR_MODEL 5.5 said node lines are drawn through their inputs.
- **Facts.** 186 rows with `how == 'node'`, all measured with σ_c > 0. `ModelTable` puts 178 in `meas_node` (`m_draw =
  'inputs'`, drawn like 'yes' through `b_mode_c_sources.csv`, 1-13 sources per row, median 4); the other 8 are the
  semileptonic Dπ⁺π⁻ℓν gap lines 379, 403, 4011, 4038 and conjugates 2189, 2213, 5554, 5581 (class `sl_gap_pipi`,
  `m_draw = 'no'`, coefficients present but zeroed, `bbbar_toys.py:290, :297`). BBBAR_MODEL's list "379/403, 383/407,
  4011/4038, 4015/4042" mixes kinds: the D\*ππ lines 383/407, 4015/4042 are `exact`.
- **Options.** none.
- **Decision.** 178 of 186, as intended (gap lines carried by r_bg and the gap nuisances); wording fix only.
  **Reason.** –
- **Now in:** BBBAR_MODEL.md, section 5.5; DECAY_TABLE_AND_PDG.md, kinds of c.

### MM8: B⁰ gap-line BFs, 0.057 vs 0.083 % and the "file BF" column (finding 2026-11-27; traced 2026-12-05)
- **Context.** Two tables of the piece-4 record give different "current" B⁰ gap rates, and the 4.7 per-line table
  labels its column "file BF".
- **Facts.** Recipe table ("before" column) Dππℓν 0.057 %; 4.7 per-line table "current BF" 0.083 % (lines 379-381);
  D\*ππ 0.191 and Dη, D\*η 0.217 each agree. Decay file (read 2026-12-05): B⁰ Dππ 0.049, D\*ππ 0.245 %; B⁺ 0.053 /
  0.263 %. The per-line values 0.083 / 0.191 (B⁰) and 0.107 / 0.220 (B⁺) are BFs with the c then in place (4.6 c on
  the π⁺π⁻ lines), not file BFs; the implied c 1.43 / 0.82 / 1.32 / 0.84 follow from the file values.
- **Options.** none.
- **Decision.** Left unreconciled in the record (2026-11-27); no effect on the current model (after 4.7 the Dππ total
  is the xwiki 0.07 %). Do not copy the "file BF" column. **Reason.** Only pre-4.7 values differ.
- **Now in:** BBBAR_MODEL.md, section 5.3; DECAY_TABLE_AND_PDG.md, section 7.3 (decay-file values).

### DT-checks: numbers checked by the decay-table writer (record, 2026-12-05)
- **Context.** While writing DECAY_TABLE_AND_PDG.md, record numbers were checked on the decay file, the committed CSVs
  and `pdg_match.py`.
- **Facts.** Corrections to the records: masked rows are 40 (32 at 0 ± 0 + 8 at 0 ± 3.0), not "20" (M4.1 fact 1);
  isospin 6 rows of which 4 with BF_MC > 0 (592, 2405 have BF_MC 0; K_S/K_L alias lines carry it), not "6 / 1";
  3677 unmeasured rows at 1 ± 1 + 80 without σ, not "about 3500"; the HFLAV D\*\*ℓν chain is B⁻ product ÷ fraction of
  the full width (D₁ 0.27 % ÷ 0.4286; D₂\* 0.085 % ÷ 0.2669 = 0.3185 %; D₁′, D₀\* ÷ 2/3), B⁰ = B⁻/1.076: no "× 3/2"
  for D₁/D₂\* (would give 0.878 %, not 0.585 %) and "× 2.52" not reproducible (1/0.2669 = 3.75), the same wording in
  BBBAR_MODEL and the piece-4 record is wrong; 4318 c_prod now 0.912 ± 0.117 (record 0.69 hand, 0.985 → 0.946);
  "89 totals" = node-role rows of `b_mode_pdg_nodes.csv` (87 PDG entries, 302 feeders, 84 distinct res_node among
  186 node rows; S042.18 res_node without role node); `duplicate` is a node role, not a flag; 871-877 → 871, 874-877;
  line 4188 is empty; current shares 697 36 %, 4319 7.3 %, 5880 0.037 %, 4108 0.022 %; 3.4 externals max shares
  4182 0.75, 624 0.59, 4184 3.41, 627 1.32, 4186 19.1, 4191 39.6 %; closure MC sums S042.311 / S041.418 0.172 /
  0.181 %; D\*\*τν sums 0.133 / 0.143 % after 4.7; isospin recheck 45 pairs χ² 46.5/45 (53 of 154 file pairs > 10 %
  unchanged); decay-line ranges B⁰ 366-2158, B̄⁰ 2176-3968, B⁺ 3998-5523, B⁻ 5541-7066. Not verified: physical-BF
  counts per kind (copied from M4.1), `pdg_bf_B_2026.json` 1273 = 584 + 689, node-σ split 65/9/13/13 %, S042.266
  averaging (combined from two notes), 4.80·10⁻⁴ K⁰ BF_MC of the isospin example (inferred), test_pdg_match run (38
  tests counted, run unfinished after 30 min; test_decay_table 15 passed). Case file regenerated 2026-12-01 (17 + 28)
  but review CSV refreshed 2026-12-02 (604 rows): counts may change; the generator still writes "72 sample tables"
  (now 96) and "no σ for limit and none lines" (open).
- **Options.** none.
- **Decision.** Current values used in DECAY_TABLE_AND_PDG.md; record values superseded as listed. **Reason.**
  Checked on the committed files.
- **Now in:** DECAY_TABLE_AND_PDG.md, sections 5.7, 6.8, 7.1, 7.3, 8.2, 10.2, 13.

### Writer-checks: what the BBBAR_MODEL and BBBAR_FIT writers verified and chose (record, 2026-12-05)
- **Context.** Unverified items and choices between sources listed by the two writers.
- **Facts.** Verified in code / decay file: PARAMETERS, MVN_PRIOR, CLASSES, DEFAULT_SCOPE, cr_sides/sr_sides,
  physical_limits (k_etapipi 1.6 rule), D₁ constants and lines 9621-9638, θ lines 664-677 / 4221-4234 and the 10
  direct lines, ψ(3770) lines 592-607 (595-596 blank/comment), L = 1 settings commented on lines 291-295; D_WINDOW/
  D_SIDEBANDS, CR_REGIONS, MC_SCALE, SR_MIN_MC, FAKE_TRACKS_WIDTH, AUTO_* constants, LIMIT_MARGIN, GN_EXCLUDED,
  TWO_STAGE, closure tolerances, KEEP_FRACTION/MAX_NPS, RS_FS/RS_N2, the stable deviance, minuit_fit chain,
  propagate formulas, CLI options of 5, 5a, 5b. Verified on committed outputs: data/MC before tuning per term (window
  0.842 / 0.858 / 0.827 / 0.840, sidebands 0.961 / 0.969 / 0.954 / 0.978), 1382 bins, 170 predicted < 1, 5b JSON kept
  0.97779, 20 c NPs, 10 named, 22 parameter NPs, 1018 bins, 2164 sources, fingerprint 366dc4b291269494. Not rechecked:
  M4 sizes and per-component shifts, toy/rebuild checks, validation-refit numbers, first-run closure ratios, continuum
  table, σ(r_s) 0.128 / 0.092 / 0.072, the SLME-reply arithmetic, the D₁ isospin-swap 0.53 → ε expectation 0.08-0.15,
  whether every `meas_node` row is drawn (MM7). Choices: 350 (not 348) physical BFs with σ_c; D_s0\* B = 1 − 0.2|z|
  as implemented (decision text 0.198); f₊₋/f₀₀ +1.51 / −1.44 % as implemented (decision ±1.5 %); component 1 range
  3.9-8.4 % (with the two Belle-averaged modes); old tuning deviance 713 = 451 + 262 treated as one fit; fakeL misID
  systematic left without a step owner; leading c NP effect (+3.0 % SR hadB) labeled per-channel; θ_qq expected σ < 1
  read as CR data constraining the continuum beyond off-resonance (writer's reading); pyhf exponential vs linear
  normsys listed as a B10 check. Review fix of BBBAR_FIT 10.3: sideband e c block 1.19 → 1.22 % (with remainder).
- **Options.** none.
- **Decision.** As listed. **Reason.** –
- **Now in:** BBBAR_MODEL.md; BBBAR_FIT.md, sections 10-15.
