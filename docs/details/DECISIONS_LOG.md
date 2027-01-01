# Decisions log: inclusive tagged R(D+), Part B (BBbar background model) and Part C (K_L check)

Last updated: 2026-12-30 (b10-nosplit). Created 2026-12-05 from the older record files; about five lines per entry.

## How to read

- This file is the single dated record of the decisions of Part B (and, in section 11, Part C): for every point it keeps **why** and **how** a
  decision was made, in condensed form. What *is* (current rules, values, code) lives in the reference files
  `BBBAR_MODEL.md`, `DECAY_TABLE_AND_PDG.md`, `BBBAR_FIT.md` and `PART_B_PLAN.md`; they point here as
  "DECISIONS_LOG.md, <point id>". The old record files are deleted once this log is in place; git history keeps
  them (including the long form of this log before 2026-12-05).
- One compact entry per point (about five lines):
  `### <point id>: <title> (<status>, <date or date range>)`, then **Context/facts.** (the problem and the numbers
  that decided it), **Options.** (omitted when the point was a user decision without options), **Decision.** with
  **Reason.**, **Later.** (only if a value changed since), **Now in:** (where the current state is written).
- Status labels as in README.md: **DONE** implemented and run; **AGREED** discussed and agreed, not implemented
  yet; **STATED** input or fact from the analyst; **PROPOSED** suggested, not yet discussed point by point;
  **OPEN** still to be settled. Records that are not decisions are labeled finding, record, review or traced.
- Sections are ordered by content, not by development history; entries inside a section are in time order.
  A point recorded twice in the old files is one entry here (the other record is named in the entry).
- Id clashes: piece-2 points M1-M4 are headed "piece-2 M1" … "piece-2 M4" (with "piece-2 M2b" for the isospin case
  of B⁰ → D₀\*⁻ℓν), and D1, I1, P1 of piece 2 carry "(piece 2)"; they are not the model-code points M1-M6, the
  design item I1 or the M4.3 draw options. Code comments that cite "M1 fact N" or old section numbers resolve to
  the entries M1-a … M4.1 (sections 6 and 7).
- Group ids: a parent id without a heading of its own (4.1, 4.4, 4.6, 4.7, M4, M5) means the group of entries whose
  ids start with it (e.g. 4.4 = 4.4-a … 4.4-d; M4 = M4-plan, M4-facts, M4.1-M4.5, M4 implementation/choices/review;
  M5 = M5 plan, M5.1-M5.5, M5 implementation, M5-run1, M5-validate, M5-sgap-sigma, M5 addendum 1-5,
  M5-addendum-review). "M5 addendum" alone = M5 addendum 1-5 and M5-addendum-review. "M6 plan of 2026-12-04" =
  M6-plan2. "G3" alone = G3 (choice 4); "G3/G4" = G3/G4 and G3/G4 choice 1-3. "Point M2" in the piece-2 context
  (DECAY_TABLE_AND_PDG.md on B⁰ → D₀\*⁻ℓν) = piece-2 M2b. The piece-2 record "2b" is split into 2b-check and 2b-transfer, the piece-4 background into 4-notes (internal notes) and 4-recipe (SL recipe versions); every id is unique.
- Design-review sections (old `B_DESIGN_REVIEW.md`): sections 1-6 and 12 have entries "design review n"; the others
  map to: 7 (workflow) → design topic 6, I12; 8 (validation) → design topic 7, I11; 9 (diagnosing the generator) →
  design topic 4; 10 (still to discuss) → design topic 2, I1, I5; 11 (variables for later) → I13.
- S041.x / S042.x / S049.x are PDG entry ids; "c" is BF_PDG / BF_MC of a decay-file line; line numbers, where
  kept, are those of `Samples/dec/DECAY_BELLE2_rel08.DEC`.

## Summary

- **Design (1).** BBbar tuned in CC-comb, WC-comb, WC-tight, transferred to the SR; physics parameters with priors
  from measurements; B2 fixed region names, the chain cut → BCS and the region composition. WC-tight data were blind
  until B9 and opened on 2026-12-26 (v5-window-run).
- **Decay table (2-3).** Each first-generation B decay exclusive or PYTHIA (piece 1); each exclusive line gets
  c = BF_PDG/BF_MC with σ_c (piece 2): product before total, 20 % interference allowance, 166 hand decisions.
- **Unmeasured modes (4).** N₁ (single charm, free), N₂ (double charm, inclusive prior) with r_s; LHCb externals
  for D\*\*D_s and D_sDπ; c = 1 ± 1 for the rest; D± over-produced by the MC (ε).
- **Priors (5).** c as nominal weights, σ_c by toys into SR eigen-NPs; correlated sources; ε, θ, D₁ weights;
  HFLAV D\*\*ℓν, SM R(D(\*)), gap rates, r_SL, r_bg; global form factors.
- **Code and fit (6-8).** M1-M3 classes and weights; M4 source table (2377 sources); M5 linear propagation
  (expected σ(s_gap) 0.095 joint); M6 tuning. Final model with 22 parameters (trim, minimal); WC-tight check passed (v5-window-run);
  Asimov fit of R(D⁺) and R(D\*) works (b10-fakeD-ratio), paused until the new ntuples exist (b10-pause); a cross-check fit without the ΔM split added as step 2 (b10-nosplit).
- **Documentation (9-10).** Reorganized by topic 2026-12-05; number mismatches traced (MM1-MM8).
- **Part C (11).** K_L is a global question, not a comb parameter; sensitivity C1 (MC only) first, data fit C2 only if
  it matters, output C3 as a global correction or systematic. C1: it matters (c1-run); C2: first run not usable (c2-run).

## Index

| id | title | status | date | section |
|---|---|---|---|---|
| design topic 1 | What a model and its parameters are | AGREED | ≤ 2026-11-27 | 1 Design |
| design topic 2 | Why the old parameters misbehave; regularization | discussed | revisit if needed; ≤ 2026-11-27 | 1 Design |
| design topic 3 | Priors: role, source of numbers; improving the measured list | AGREED | ≤ 2026-11-27; done in B1 | 1 Design |
| design topic 4 | Where the generator might be wrong; testing; role of CC and WC | AGREED | ≤ 2026-11-27 | 1 Design |
| design topic 5 | The Fisher matrix for tuning design and cut optimization | AGREED | ≤ 2026-11-27 | 1 Design |
| B7 target | what the CC-comb cut is optimized for | AGREED in principle | details PROPOSED; ≤ 2026-11-27 | 1 Design |
| design topic 6 | Order of work | AGREED | ≤ 2026-11-27 | 1 Design |
| design topic 7 | Validation | AGREED | ≤ 2026-11-27 | 1 Design |
| design review 1 | Goal and use of CC-comb | AGREED / STATED / PROPOSED | ≤ 2026-11-27 | 1 Design |
| design review 2 | Definitions of CC-comb | AGREED | ≤ 2026-11-27 | 1 Design |
| design review 3 | Contamination priors in the CC-comb fit | AGREED | ≤ 2026-11-27; superseded 2026-12-03 | 1 Design |
| design review 4 | Inputs and baseline | STATED / PROPOSED | ≤ 2026-11-27; baseline superseded 2026-12-01 | 1 Design |
| design review 5 | The wrong-charge sample | AGREED in principle | ≤ 2026-11-27 | 1 Design |
| design review 6 | First-model parameter proposal | PROPOSED | ≤ 2026-11-27; fixed by B1 pieces 3-4, M2 | 1 Design |
| design review 12 | Reasoning behind the main choices | AGREED | ≤ 2026-11-27 | 1 Design |
| I1 | Which BDT-sideband definition is current | DECIDED | ≤ 2026-11-27 to 2026-12-01 | 1 Design |
| I2 | Old fakeD scale factors | AGREED | user 2026-11-30; DONE 2026-12-04 | 1 Design |
| I3 | Do single and double charm share one slope a? | OPEN | ≤ 2026-11-27 | 1 Design |
| I4 | Which parameters the data can determine | OPEN | ≤ 2026-11-27 | 1 Design |
| I5 | BBbar_semileptonic prior | AGREED in design topic 3; replaced | 2026-11-26/27 | 1 Design |
| I6 | Cut directions; band next to the SR | PROPOSED | ≤ 2026-11-27; user 2026-12-01 | 1 Design |
| I7 | Priors as nuisances; Optuna then Minuit; BB-lite | PROPOSED | ≤ 2026-11-27; superseded in part 2026-12-03/04 | 1 Design |
| I8 | Optimization statistics; HESSE check with the trees' exact chain | PROPOSED | ≤ 2026-11-27 | 1 Design |
| I9 | WC-comb cut and BCS | PROPOSED | ≤ 2026-11-27 | 1 Design |
| I10 | Fit models and tuning variables | AGREED | ≤ 2026-11-27 | 1 Design |
| I11 | Origin of the nROE mismatch first | AGREED | ≤ 2026-11-27; part of validation | 1 Design |
| I12 | File layout | AGREED in principle | ≤ 2026-11-27 | 1 Design |
| I13 | Variables that may be needed later | record | ≤ 2026-11-27 | 1 Design |
| B2.1 | Region names | AGREED | DONE 2026-12-01 | 1 Design |
| B2.2 | Columns instead of cuts | AGREED | DONE 2026-12-01 | 1 Design |
| B2.3 | Tuning region and the selection chain | DECIDED | user 2026-12-01; notebooks DONE; script DONE 2026-12-04 | 1 Design |
| B2.4 | WC-tight | AGREED | 2026-12-01; MC exported 2026-12-02 | 1 Design |
| B2.5 | e and μ | AGREED | 2026-12-01 | 1 Design |
| B2.6 | The distance D | AGREED | 2026-12-01; D_M window since 2026-12-02 | 1 Design |
| B2.7 | Band next to the SR | AGREED | 2026-12-01 | 1 Design |
| B2.8 | What still needs the ntuples | re-export DONE | 2026-12-02; rest PROPOSED | 1 Design |
| B2.9 | Rerun on the re-exported tables | DONE | 2026-12-02 | 1 Design |
| 1.1 | Parser input: decay-mode tables from the samples | DONE | 2026-11-12 | 2 Decay-file parsing |
| 1.2 | Signed or absolute PDG codes | DONE | 2026-11-12 | 2 Decay-file parsing |
| 1.3 | Which daughter order identifies a mode | DONE | 2026-11-12 | 2 Decay-file parsing |
| 1.4 | Daughter order as a PYTHIA tag | STATED | superseded, 2026-11-12 | 2 Decay-file parsing |
| 1.5 | First findings in the run1 e CC-comb tables | DONE | 2026-11-12 | 2 Decay-file parsing |
| 1.6 | Is the decay file the one of the production? | STATED | 2026-11-12 | 2 Decay-file parsing |
| 1.7 | Structure of the decay file | DONE | 2026-11-12 | 2 Decay-file parsing |
| 1.8 | Name → PDG map | DONE | 2026-11-12 | 2 Decay-file parsing |
| 1.9 | Exclusive vs PYTHIA | DONE | 2026-11-12; source check 2026-11-18 | 2 Decay-file parsing |
| 1.10 | Photons among the daughters | DONE | 2026-11-12 | 2 Decay-file parsing |
| 1.11 | 7 daughter slots: truncation | DONE | 2026-11-12 | 2 Decay-file parsing |
| 1.12 | B flavor of a neutral B | DONE | 2026-11-12 | 2 Decay-file parsing |
| 1.13 | Can decay-file comments define "measured"? | DONE | 2026-11-12 | 2 Decay-file parsing |
| 1.14 | Scouting of the PDG match | DONE | input to piece 2, 2026-11-12 | 2 Decay-file parsing |
| 1.F1 | Scouting finding: D_s0*(2317) lines carry the D_s* BFs | finding | 2026-11-12 | 2 Decay-file parsing |
| 1.F2 | Scouting finding: broad D** ℓν above PDG | finding | 2026-11-12 | 2 Decay-file parsing |
| 1.F3 | Scouting finding: width of the old r_meas prior | finding | 2026-11-12 | 2 Decay-file parsing |
| 1.15 | Parser and classifier code | DONE | 2026-11-12 | 2 Decay-file parsing |
| 1.16 | Classification rules | DONE | 2026-11-12 | 2 Decay-file parsing |
| 1.17 | Self-check on every sample | DONE | 2026-11-12 | 2 Decay-file parsing |
| 1.18 | Flavor-ambiguous modes with different BFs in the two blocks | DONE (flagged) | 2026-11-12 | 2 Decay-file parsing |
| 1.19 | Tests and independent review | DONE | 2026-11-12 | 2 Decay-file parsing |
| 1.20 | One tagged table per sample; the twelve tables | DONE | 2026-11-12 / 2026-11-13 | 2 Decay-file parsing |
| 1.21 | Composition by generator and PDG class, first look | DONE (first look) | superseded, 2026-11-13 | 2 Decay-file parsing |
| 1.23 | Still missing sample tables | OPEN at piece 1 | 2026-11-13; updated 2026-12-01/02 | 2 Decay-file parsing |
| B1-P2-plan | design of piece 2 | PROPOSED | 2026-11-13, implemented 2026-11-16/17 | 3 PDG comparison, c |
| E1-E23 | the exceptions register of piece 2 | DONE | 2026-11-16 to 2026-11-19 | 3 PDG comparison, c |
| piece-2 M3 | which c may become weights | superseded | 2026-11-16 | 3 PDG comparison, c |
| D3 (E4, E5) | B⁰ → D\*⁺D⁻ and D\*⁻D⁺ | DONE | 2026-11-16 | 3 PDG comparison, c |
| piece-2 M1 | Order of the sources of c (product before total) | DONE | 2026-11-17 | 3 PDG comparison, c |
| piece-2 M1, implementation (record 2a) | the rule as coded | DONE | 2026-11-17 | 3 PDG comparison, c |
| piece-2 M1, consequence 1 | a direct line with an unusable remainder | superseded | 2026-11-17 | 3 PDG comparison, c |
| piece-2 M1, consequence 2 | totals are not forced to close | DONE | 2026-11-17 | 3 PDG comparison, c |
| piece-2 M2 (= G2) | non-resonant D(\*)πℓν lines | superseded | 2026-11-17; replaced 2026-11-26 | 3 PDG comparison, c |
| piece-2 M2b | B⁰ D₀\*⁻ℓν by isospin | superseded | 2026-11-17; replaced 2026-11-26 | 3 PDG comparison, c |
| piece-2 M4 | no cached D-decay PDG table | AGREED | 2026-11-17; check still to do | 3 PDG comparison, c |
| 2b-check | isospin-pair check of the B⁰ and B⁺ lines | finding | 2026-11-17 | 3 PDG comparison, c |
| 2b-transfer | candidates for an isospin transfer | finding | 2026-11-17 | 3 PDG comparison, c |
| I1 (piece 2) | B⁰ → ψ(3770)K⁰ by isospin (E11) | DONE | 2026-11-17; value superseded by G5/P1 | 3 PDG comparison, c |
| 2c | new exception actions `direct_line`, `extra_uncertainty`, `isospin` … | DONE | 2026-11-17 | 3 PDG comparison, c |
| D1 (piece 2) (= G1, E9) | B⁰ → D⁻a₁⁺ | DONE | 2026-11-17 | 3 PDG comparison, c |
| D2 (E10) | B → D(\*)D_s0\*(2317) | DONE | 2026-11-17 | 3 PDG comparison, c |
| E6 | B⁺ → ψ(2S)K₁(1270)⁺ against the ψ(2S)K⁺π⁺π⁻ total | DONE | 2026-11-17 | 3 PDG comparison, c |
| E6 pattern search | direct line equal to the total with resonance lines on top | finding | 2026-11-17 | 3 PDG comparison, c |
| Case-refs | case references by PDG entry | convention | 2026-11-17 | 3 PDG comparison, c |
| Cases | the case file and the grouping G1-G7 | finding and decision | 2026-11-17/18 | 3 PDG comparison, c |
| G2 | non-resonant D(\*)πℓν totals | DONE as M2 | 2026-11-17 | 3 PDG comparison, c |
| G3/G4 | the direct line of a PDG total takes the remainder | DONE | 2026-11-17 | 3 PDG comparison, c |
| G3/G4 choice 1 | size of the interference allowance | DONE | 2026-11-17 | 3 PDG comparison, c |
| G3/G4 choice 2 | scope of the remainder rule | DONE | 2026-11-17 | 3 PDG comparison, c |
| G3/G4 choice 3 | M2 lines and the remainder rule | DONE | 2026-11-17 | 3 PDG comparison, c |
| G3 (choice 4) | B⁺ → D̄₁⁰ρ⁺ above its PDG limit, action `half_limit` | DONE | 2026-11-17 | 3 PDG comparison, c |
| Tag-mode notes | what the Belle II B-tag modelling notes did with the same pattern | finding | 2026-11-17 | 3 PDG comparison, c |
| Total-BF | total B branching fraction after all c | finding | 2026-11-17 | 3 PDG comparison, c |
| R1 | first independent review of the remainder rule | review | 2026-11-17 | 3 PDG comparison, c |
| Amplitude | amplitude analyses against the remainders | finding | 2026-11-17 | 3 PDG comparison, c |
| P1 (piece 2) | B⁺ → ψ(3770)K⁺ (line 4162) and the D D̄ K totals | DONE | 2026-11-17 | 3 PDG comparison, c |
| P1 (piece 2) sources | the three PDG ψ(3770)K⁺ entries traced | finding | 2026-11-17 | 3 PDG comparison, c |
| G5 | ψ(3770) and the D D̄ K totals, and the Dππℓν direct lines | DONE | 2026-11-17 | 3 PDG comparison, c |
| G5-a | B⁰ → D⁰D̄⁰K⁺π⁻ (S042.609) stays flagged | DONE | 2026-11-17 | 3 PDG comparison, c |
| G5-b | Dππℓν direct lines keep the remainder | DONE | 2026-11-17; superseded 2026-11-26 | 3 PDG comparison, c |
| G6 | lines written with the wrong K⁰ / K\*⁰ flavor | AGREED and DONE | 2026-11-17 | 3 PDG comparison, c |
| R2 | second independent review of piece 2 | DONE | 2026-11-17 | 3 PDG comparison, c |
| G7 | J/ψKπ, J/ψKππ, J/ψωK totals | AGREED | 2026-11-17 | 3 PDG comparison, c |
| N2 | PDG reference on flagged lines, columns and node report | DONE | 2026-11-17 | 3 PDG comparison, c |
| B1-P2-headline | share of B decays by class and exclusive-rate loss | end of piece 2 | 2026-11-17 | 3 PDG comparison, c |
| B1-P2-yield | yield by class in the samples | end of piece 2 | 2026-11-17 | 3 PDG comparison, c |
| B1-P2-open-totals | totals above PDG by decision | OPEN | recorded 2026-11-17 | 3 PDG comparison, c |
| B1-P2-open-shapes | shapes of phase-space lines | OPEN | recorded 2026-11-17 | 3 PDG comparison, c |
| R3 | audit of the record file B1_PIECE2_RECORD.md | DONE | 2026-11-18 | 3 PDG comparison, c |
| R4 | audit of the case file B1_PIECE2_CASES.md | DONE | 2026-11-18 | 3 PDG comparison, c |
| P2 | PDG measures the non-resonant part of some totals | AGREED | 2026-11-18, DONE 2026-11-18 | 3 PDG comparison, c |
| P6 | narrow resonances inside PDG totals | opened | 2026-11-18 from the P2 check; AGREED and DONE 2026-11-18 | 3 PDG comparison, c |
| P3 | entries measured in a mass window | AGREED | 2026-11-18, DONE 2026-11-18 | 3 PDG comparison, c |
| P4 | LHCb 2023 B⁺ → (K_S⁰Kπ)K entries | AGREED | 2026-11-18, DONE 2026-11-18 | 3 PDG comparison, c |
| P5 | B⁰ → D\*⁻ηπ⁺ and B⁺ → D̄⁰ηπ⁺ measured outside PDG | AGREED | 2026-11-18, DONE 2026-11-18 | 3 PDG comparison, c |
| Finding 5464/818 | B⁺ → D⁺K⁺π⁻ line 5464 and B⁰ → Σ̄_c(2455)⁰pπ⁻ line 818 | checked | no action, 2026-11-18 | 3 PDG comparison, c |
| P2-P5 run | implementation run of P2-P5 | DONE | 2026-11-18 | 3 PDG comparison, c |
| B1-P2-open-charmless | charmless totals that no longer close since P2/P6 | OPEN | recorded 2026-11-18 | 3 PDG comparison, c |
| P7 | lines with the wrong charm flavor | DONE | 2026-11-19 | 3 PDG comparison, c |
| N1 | lines with no PDG entry anywhere | OPEN in piece 2; DONE | 2026-11-20 as point 3.3 | 3 PDG comparison, c |
| Piece-3 proposal | starting proposal for the unmeasured exclusive lines | PROPOSED | 2026-11-18; became 3.1-3.4 | 4 Unmeasured modes |
| X_sγ-note comparison | how BELLE2-NOTE-PH-2025-051 models the same background | finding | 2026-11-18 | 4 Unmeasured modes |
| Piece-3 facts audit | unmeasured lines, PYTHIA quark content, inclusive measurements vs … | finding | 2026-11-19 | 4 Unmeasured modes |
| Piece-3 abnormal | abnormal findings of piece 3 | finding | 2026-11-19 | 4 Unmeasured modes |
| 3.1 | class structure of the unmeasured b → cc̄s decays | AGREED | 2026-11-19 | 4 Unmeasured modes |
| 3.2 | priors for N₂ and r_s | AGREED | 2026-11-19 to 2026-11-20; prior revised 2026-11-20 after 3.4 | 4 Unmeasured modes |
| Generator truth | generator truth of the MC16rd generic samples | finding | 2026-11-20 | 4 Unmeasured modes |
| 3.3 | lines kept individually ("N1") and final class definitions | DONE | 2026-11-20 | 4 Unmeasured modes |
| 3.3-charmless | charmless decays in the model | AGREED | 2026-11-20 | 4 Unmeasured modes |
| 3.4 | the large unmeasured double-charm lines | DONE | 2026-11-20 | 4 Unmeasured modes |
| 3.4-caveats | D₁ only through D\*π; three-body lines from fit fractions | user question | 2026-11-20 | 4 Unmeasured modes |
| 3.4-D₁ | D₁ → Dππ / D\*π measured; D₁(2420)D_s externals revised | DONE | 2026-11-20 | 4 Unmeasured modes |
| 3.5 | D⁺/D⁰ composition of the MC, D± over-produced | AGREED | 2026-11-20 | 4 Unmeasured modes |
| 3.6 | upper-vertex Λ_c⁺ almost absent; ψ(2S), χ_c too low | AGREED | 2026-11-20 | 4 Unmeasured modes |
| 3.7 | file D₁(2420) table | OPEN for piece 4 | 2026-11-20; decided in 4.5, AGREED 2026-11-25, DONE 2026-11-26 | 4 Unmeasured modes |
| Piece-3 handover | items passed to piece 4 | record | 2026-11-20 | 4 Unmeasured modes |
| Piece 4 | scope and order of the points | AGREED | 2026-11-22 to 2026-11-27 | 5 Priors |
| 4-notes | Belle II internal notes read | finding | 2026-11-22 to 2026-11-23 | 5 Priors |
| 4-recipe | SL recipe versions, low B⁰ sum | finding | 2026-11-22 to 2026-11-23; updates 2026-11-26, 2026-11-27 | 5 Priors |
| 4.1-A (a1) | c applied as nominal event weights | AGREED and DONE | 2026-11-24 | 5 Priors |
| 4.1-B (b3) | σ_c propagated by toys into SR eigen-NPs, not fitted | AGREED | 2026-11-24; toys DONE in M4/M5 | 5 Priors |
| 4.1-C (c1) | no unitarity rescaling, N₁ free | AGREED and DONE | 2026-11-24 | 5 Priors |
| 4.1-D | N₂, r_s start at their prior centers | AGREED and DONE | 2026-11-24 | 5 Priors |
| 4.2 | correlations of the corrections, source model (b) | AGREED | 2026-11-25; implemented as M4, DONE 2026-12-02 | 5 Priors |
| 4.2 check 1 | three-body D_s Dπ externals × 1.081 | AGREED and DONE | 2026-11-25 | 5 Priors |
| 4.2 check 2 | BaBar 2011 D(\*)D̄(\*)K normalized to PDG 2008 D BFs | recorded | no change, 2026-11-25 | 5 Priors |
| 4.2 findings 3-4 | S042.266 double counting, LHCb vs BaBar ratios, LHCb R\* | flagged | 2026-11-24 | 5 Priors |
| 4.2 finding 5 | r_s anti-correlated with the LHCb externals | carried by the toys | 2026-11-25 | 5 Priors |
| 4.3 | one isospin ε for PYTHIA single charm | AGREED | 2026-11-25; coded M2-a, DONE 2026-11-30 | 5 Priors |
| 4.4-a | composition nuisance θ of the D(\*)D̄(\*)K\* lines | AGREED | 2026-11-25; coded M2-b, DONE 2026-11-30 | 5 Priors |
| 4.4-b | piece-3 D(\*)D̄(\*)K\* per-line values not reproduced | finding | 2026-11-25 | 5 Priors |
| 4.4-c (i) | S042.609 and PYTHIA-only channels as closure checks, not constraints | AGREED | 2026-11-25 | 5 Priors |
| 4.4-d | unmeasured ψ(3770)K\*, ψ(3770)Kπ lines | noted | 2026-11-25; corrected 2026-11-30 | 5 Priors |
| 4.5 | the D₁(2420) decay table: event weight and corrected sub-decay in the … | AGREED | 2026-11-25; line c DONE 2026-11-26 | 5 Priors |
| 4.5-impl | `sub_decay` exception and the changed rows | DONE | 2026-11-26 | 5 Priors |
| 4.5-F1 | other excited charm decay tables against PDG | finding | 2026-11-26 | 5 Priors |
| 4.5-F2 | consequence of 4.5 for the PYTHIA isospin parameter ε | finding | 2026-11-26 | 5 Priors |
| 4.6-facts | sizes and transfers of the semileptonic components | finding | 2026-11-26 | 5 Priors |
| 4.6-a | one r_SL or a split | AGREED | 2026-11-26 | 5 Priors |
| 4.6-b | τ modes: SM R(D(\*)), R(D\*\*) with LHCb for narrow states | AGREED | 2026-11-26 | 5 Priors |
| 4.6-rule | `bkg_model_only` for B → Dτν | STATED by the user | AGREED, 2026-11-26 | 5 Priors |
| 4.6-c | D\*\*ℓν targets | AGREED | 2026-11-26 | 5 Priors |
| 4.6-d | normalization modes D(\*)ℓν | AGREED | 2026-11-26 | 5 Priors |
| 4.6-impl | `override` and `tau_ratio` actions, changed rows | DONE | 2026-11-26 | 5 Priors |
| 4.7-src | which gap recommendation | user decision | 2026-11-26 | 5 Priors |
| 4.7-facts | first scouting of the gap | finding | 2026-11-26 | 5 Priors |
| 4.7-inputs | xwiki page, Prim slides, dedicated decay files | finding | 2026-11-26 | 5 Priors |
| 4.7-a | gap rates | AGREED | 2026-11-26; DONE 2026-11-26 | 5 Priors |
| 4.7-b | r_broad+gap prior | AGREED | 2026-11-26 | 5 Priors |
| 4.7-c | gap composition nuisances, no τ gap | AGREED | 2026-11-26 | 5 Priors |
| 4.7-d | gap kinematics: rates only plus a shape nuisance | AGREED | 2026-11-26 | 5 Priors |
| 4.7-impl | gap overrides and changed rows | DONE | 2026-11-26 | 5 Priors |
| 4.8-facts | form-factor scouting | finding | 2026-11-26 | 5 Priors |
| 4.8-F1 | HAMMER in practice: own B vs other B | finding | 2026-11-27 | 5 Priors |
| 4.8-F2 | MCAmbulance masses and widths | finding | 2026-11-27 | 5 Priors |
| 4.8-F3 | `B0_mcDaughter_0_M` is not the D\*\* mass | finding | user agreed 2026-11-27 | 5 Priors |
| 4.8-revised | reading of the four first-version "abnormal findings" | finding | 2026-11-27 | 5 Priors |
| 4.8-Q | why HAMMER on the signal B and not on the other B | user question | 2026-11-27 | 5 Priors |
| 4.8 | form-factor and lineshape weights: global, not in the BBbar model now | AGREED | 2026-11-27 | 5 Priors |
| 4.8-todo | SR to-do list from 4.8 | recorded | 2026-11-27 | 5 Priors |
| 4.1-4.4 rows | decision-table values updated at the end of piece 4 | record | 2026-11-27 | 5 Priors |
| Piece 4 finding | semileptonic gap-line totals not reconciled | finding | 2026-11-27 | 5 Priors |
| 4.7-M3 | correction of the 4.7 kinematic quotes | finding | 2026-12-01 | 5 Priors |
| MC-csv | csv_output moved to repository root; truth summary refreshed | DONE | 2026-11-28 | 6 Model code |
| M1 | line lookup and model class per B decay (overview) | AGREED and DONE | 2026-11-30 | 6 Model code |
| M1-a | lookup key and class precedence | AGREED and DONE | 2026-11-30 | 6 Model code |
| M1-flavor | flavor-ambiguous final states with different c | DONE | 2026-11-30 | 6 Model code |
| M1-b | which σ_c the toys draw | AGREED and DONE | 2026-11-30 | 6 Model code |
| M1-c | charmonium-only decays in N₂ | AGREED | 2026-11-30 | 6 Model code |
| M1-d | which components carry the weights | AGREED | 2026-11-30; superseded in the CRs 2026-12-03 | 6 Model code |
| M1-scope2 | reweighting the inclusive second B | STATED | user 2026-11-30: possible future improvement | 6 Model code |
| M1-focus | long-term scope of the model | STATED | user 2026-11-30 | 6 Model code |
| M1-side | side findings of M1 for later points | finding | 2026-11-30 | 6 Model code |
| M2 | parameterized weights (overview) | AGREED and DONE | 2026-11-30 | 6 Model code |
| M2-a | ε constant R and the D-side rule | AGREED and DONE | 2026-11-30 | 6 Model code |
| M2-b | θ ratio and start value | AGREED and DONE | 2026-11-30 | 6 Model code |
| M2-c | D₁(2420) event weights | AGREED and DONE | 2026-11-30 | 6 Model code |
| M2-d | r_SL and r_broad+gap priors | AGREED and DONE | 2026-11-30 | 6 Model code |
| M2-e | gap composition nuisances | AGREED and DONE | 2026-11-30 | 6 Model code |
| M2-f | PYTHIA multiplicity slope a | AGREED and DONE | 2026-11-30 | 6 Model code |
| M2-g | N₁ and the unitarity comparison | AGREED and DONE | 2026-11-30 | 6 Model code |
| M2-h | code of M2; tuning adapter left to M6 | AGREED and DONE | 2026-11-30 | 6 Model code |
| M2-SLME | SL/ME working-group reply on non-resonant D(\*)πℓν | checked | 2026-11-30; two questions OPEN | 6 Model code |
| M2-pythia | PYTHIA modes 43 vs 63/65 in conjugate blocks | finding | checked 2026-11-30; no action | 6 Model code |
| M2-slots | ntuple slot order | STATED | user 2026-11-30 | 6 Model code |
| M3 | gap-shape proxy s_gap | AGREED and DONE | 2026-12-01 | 6 Model code |
| M3-check | resonant gap vs broad D\*\*ℓν | cross-check suggested by the user | 2026-12-01 | 6 Model code |
| M3-mix | mixing of the gap samples in the maps | user request | 2026-12-01 | 6 Model code |
| M3-limits | limits of the proxy | recorded | 2026-12-01 | 6 Model code |
| M4-plan | plan of the source model in five points | AGREED | 2026-12-02 | 7 σ_c, propagation |
| M4-facts | sizes, leading sources and common components | finding | 2026-12-02 | 7 σ_c, propagation |
| M4.1 | How each c is written as a function of named sources | AGREED | 2026-12-02, DONE 2026-12-02 | 7 σ_c, propagation |
| M4.2 | The common components | AGREED | 2026-12-02, DONE 2026-12-02 | 7 σ_c, propagation |
| M4.3 | How each source is drawn | AGREED | 2026-12-02, DONE 2026-12-02 | 7 σ_c, propagation |
| M4.4 | Analytic covariance or toys | AGREED | 2026-12-02, DONE 2026-12-02 | 7 σ_c, propagation |
| M4.5 | What M4 hands to M5 | AGREED | 2026-12-02, DONE 2026-12-02 | 7 σ_c, propagation |
| M4 implementation | code, checks and sizes | DONE | 2026-12-02 | 7 σ_c, propagation |
| M4 choices | implementation choices 1-8, made in the code for review | record | 2026-12-02 | 7 σ_c, propagation |
| M4 review | independent review by two readers | review | 2026-12-02 | 7 σ_c, propagation |
| M5 plan | propagation into the SR prior, context and five points | AGREED | 2026-12-02 | 7 σ_c, propagation |
| M5.1 | What is linearized | AGREED | 2026-12-02, DONE 2026-12-02 | 7 σ_c, propagation |
| M5.2 | Yield or shape | AGREED | 2026-12-02, DONE 2026-12-02 | 7 σ_c, propagation |
| M5.2 rule | data and MC are run by the analyst | STATED | 2026-12-02 | 7 σ_c, propagation |
| M5.3 | Combination with the uncertainty of the tuned parameters | AGREED | 2026-12-02, DONE 2026-12-02 | 7 σ_c, propagation |
| M5.4 | Truncation and split | AGREED | 2026-12-02, DONE 2026-12-02 | 7 σ_c, propagation |
| M5.5 | Output, code and tests | AGREED | 2026-12-02, DONE 2026-12-02 | 7 σ_c, propagation |
| M5 implementation | code and first run | DONE | 2026-12-02; first run by the user 2026-12-04 | 7 σ_c, propagation |
| M5 implementation facts | M_s reconciled, synthetic dry run | finding | 2026-12-02 | 7 σ_c, propagation |
| M5 review | independent review by two readers | review | 2026-12-02 | 7 σ_c, propagation |
| M5 Q1 | BCS in the SR fit notebook | asked | 2026-12-02, answered 2026-12-03 | 7 σ_c, propagation |
| M5 Q2 | SR fit weights, samples, D\* veto and SR bins | asked | 2026-12-02, answered and changed 2026-12-03 | 7 σ_c, propagation |
| M5 Q3 | π⁰ efficiency correction | asked | 2026-12-02, answered 2026-12-03 | 7 σ_c, propagation |
| M5-run1 | first M5 run on the ntuples, per lepton channel | finding | user run 2026-12-04; checked 2026-12-04 | 7 σ_c, propagation |
| M5-validate | validation of the linearization; M5 DONE | finding | 2026-12-04 | 7 σ_c, propagation |
| M5-sgap-sigma | two expected σ of s_gap | finding | 2026-12-04; traced 2026-12-05, MM4 | 7 σ_c, propagation |
| M5 addendum 1 | automatic binning of Part A | AGREED and DONE | 2026-12-03 | 8 Tuning fit |
| M5 addendum 2 | MC statistics by Barlow–Beeston-lite | AGREED and DONE | 2026-12-03 | 8 Tuning fit |
| M5 addendum 3 | the other components in the control regions | AGREED and DONE | 2026-12-03 | 8 Tuning fit |
| M5 addendum 4 | daughter-slot columns and empty sides | STATED | user 2026-12-03 | 8 Tuning fit |
| M5 addendum 5 | PID corrections in every region | AGREED | user 2026-12-03 | 8 Tuning fit |
| M5-addendum-review | implementation and independent review | finding | 2026-12-03 | 8 Tuning fit |
| M5-continuum | continuum prior measured once from off-resonance | AGREED and DONE | user proposal 2026-12-03 | 8 Tuning fit |
| M6-context | the old tuning and what exists for the new one | facts | 2026-12-04 | 8 Tuning fit |
| M6.1 | script layout | AGREED and DONE | 2026-12-04 | 8 Tuning fit |
| M6.2 | optimizer | AGREED and DONE | 2026-12-04 | 8 Tuning fit |
| M6.3 | configuration options and defaults | AGREED and DONE | 2026-12-04 | 8 Tuning fit |
| M6.4 | outputs and checks | AGREED and DONE | 2026-12-04 | 8 Tuning fit |
| M6.5 | the old reweighting | AGREED and DONE | 2026-12-04 | 8 Tuning fit |
| M6-impl | implementation choices and independent review | DONE | 2026-12-04 | 8 Tuning fit |
| M6-WC-tight | WC-tight templates get the control-region scope | STATED/AGREED | user 2026-12-04 | 8 Tuning fit |
| M6-run1 | first tuning run on data | finding | analyst 2026-12-04; checked 2026-12-04 | 8 Tuning fit |
| M6-run1-QA | analyst answers on the data/MC difference and request for diagnostics | STATED | 2026-12-04 | 8 Tuning fit |
| M6-plan2 | plan after the first run | AGREED | user 2026-12-04 | 8 Tuning fit |
| M6.6 | stable deviance | AGREED and DONE | 2026-12-04 | 8 Tuning fit |
| M6.7-QA | role of M6 vs steps B4-B8 | answer to the analyst | 2026-12-04 | 8 Tuning fit |
| M6.7 | robustness of the fit, items a-f | AGREED and DONE | 2026-12-04 | 8 Tuning fit |
| M6.7-F1 | k_etapipi upper limit depends on ν_nonres | finding | 2026-12-04, AGREED 2026-12-05 | 8 Tuning fit |
| M6.7-F2 | s_gap range from the toy maps | finding | 2026-12-04, AGREED 2026-12-05 | 8 Tuning fit |
| M6.8 | outputs of the tuning, items a-f | AGREED and DONE | 2026-12-05 | 8 Tuning fit |
| M6-rerun | tuning rerun after M6.6-M6.8: usable, five parameters on a limit | finding | analyst 2026-12-05; checked 2026-12-06 | 8 Tuning fit |
| SR-blind | SR data never unblinded; WC-tight unblinded at B9 | STATED | user 2026-12-06 | 8 Tuning fit |
| B3-diag | design of the B3 diagnostics script | AGREED; coded 2026-12-06 | user 2026-12-06 | 8 Tuning fit |
| B3-run1 | first run of the B3 diagnostics | finding | analyst 2026-12-06; checked 2026-12-06 | 8 Tuning fit |
| B3-inputs | data/MC of the BDT inputs: composition vs modeling | AGREED | user 2026-12-06 | 8 Tuning fit |
| B3-inputs-run1 | first run of the BDT-input check | finding | analyst 2026-12-06; checked 2026-12-06 | 8 Tuning fit |
| B3-grid | 2D grid check of the window deficit (fakeD_prob × p\*_D, × nROE), per run | AGREED; coded 2026-12-06 | user 2026-12-06 | 8 Tuning fit |
| MERGE-20 | bins merged until the error of what is shown is ≤ 20 %, for every diagnostic | AGREED; applied 2026-12-06 | user 2026-12-06 | 8 Tuning fit |
| B3-grid-run1 | first run of the grid check: the comb + hadB deficit is a p\*_D shape | finding | analyst 2026-12-07; checked 2026-12-07 | 8 Tuning fit |
| B3-truth | D-parent truth breakdown of the soft D and a p\*_D × nROE grid | AGREED; coded 2026-12-07 | user 2026-12-07 | 8 Tuning fit |
| B3-truth-run1 | first truth run: no D parent isolates the soft D; nROE is a second, independent effect | finding | analyst 2026-12-07; checked 2026-12-07 | 8 Tuning fit |
| B3-modes | soft D split by the decay of the ancestor B (BBbar-model groups, multiplicity) | AGREED; coded 2026-12-07 | user 2026-12-07 | 8 Tuning fit |
| B3-modes-run1 | first mode run: the soft D come from many-body PYTHIA decays; no single mode | finding | analyst 2026-12-07; checked 2026-12-07 | 8 Tuning fit |
| B3-slope-a | can the PYTHIA multiplicity slope a (with N1/N2) make the soft-D shape? no | finding | user 2026-12-07 (option a); done 2026-12-07 | 8 Tuning fit |
| OUT-SLIM | script 6 writes only the necessary outputs; derived tables only on request | DONE | user 2026-12-07 | 8 Tuning fit |
| B3-cands | candidates per event and data/MC before the BCS: does candidate selection make the soft-D deficit? | AGREED; coded 2026-12-07 | user 2026-12-07 | 8 Tuning fit |
| B3-cands-run1 | first candidate run: neither the BCS nor the candidate count makes the soft-D deficit | finding | analyst 2026-12-07; checked 2026-12-07 | 8 Tuning fit |
| B3-cutflow | offline-cut flow vs p\*_D: does an offline-cut term make the soft-D deficit? | AGREED; coded 2026-12-07 | user 2026-12-07 | 8 Tuning fit |
| B3-speed | `--cutflow` too slow: PID weight and MC labels once per chunk, cached PID tables and model | AGREED; done 2026-12-08 | user 2026-12-08 | 8 Tuning fit |
| B3-cutflow-run1 | first cutflow run: the offline cut does not make the soft-D deficit | finding; checked 2026-12-08 | analyst 2026-12-08 (ef5fcd7) | 8 Tuning fit |
| B3-tracks | D daughters (track momenta, angles, D vertex χ²) at fixed p\*_D: a reconstruction effect? | AGREED; coded 2026-12-08 | user 2026-12-08 | 8 Tuning fit |
| B3-tracks-run1 | first daughter-track run: the soft-D deficit is not a reconstruction effect | finding; checked 2026-12-08 | analyst 2026-12-08 (c4bb53a) | 8 Tuning fit |
| B4-pD | p\*_D correction: a D-side parameter on the PYTHIA classes in reconstructed `D_CMS_p` (A′) | AGREED 2026-12-08; coded 2026-12-08 (B4-code) | user 2026-12-08 | 8 Tuning fit |
| B4-target | tuning target: 3D (p\*_D, p\*_ℓ, cosθ\*_Dℓ), coarse bins; MissM2 × p_D_l as check (T1) | AGREED 2026-12-08; coded 2026-12-08 (B4-code) | user 2026-12-08 | 8 Tuning fit |
| B4-binning | 3D target binning: fixed physics edges shared by all regions and intervals (B3) | AGREED 2026-12-08; coded 2026-12-08 (B4-code) | user 2026-12-08 | 8 Tuning fit |
| B4-pD-form | form of the p\*_D parameter: w = 1 − A exp(−p\*_D / p₀), normalized (F2); free bins as form cross-check | AGREED 2026-12-08; coded 2026-12-08 (B4-code) | user 2026-12-08 | 8 Tuning fit |
| B4-pD-norm | normalization of the p\*_D weight at generator level per (\|B\|, PYTHIA cell) (N1); truth job gets pCMS | AGREED 2026-12-08; truth rerun 2026-12-08, coded (B4-code) | user 2026-12-08 | 8 Tuning fit |
| B4-code | p\*_D parameter (pd_A fitted, pd_p0 fixed), generator-level normalization, `kinematic-3d` target with fixed edges and MissM2 × p_D_l check; truth script local only | DONE 2026-12-08 | user 2026-12-08 | 8 Tuning fit |
| B4-p0 | pd_p0 fixed at 0.4 GeV by default; only pd_A fitted in the first 3D run; p₀ freed only if A is clearly non-zero, with a p₀ scan as cross-check | AGREED 2026-12-08 | user 2026-12-08 | 8 Tuning fit |
| OUT-CLEAN | delete committed outputs no longer needed: superseded c-NP validation CSVs, then (user) old tuning JSONs, unused BDT models, old workspaces, unused PID tables | DONE 2026-12-08 | user 2026-12-08 | 8 Tuning fit |
| S1-speed | exact speed-up of the tuning fit: prepared arrays per Part, slim Parts and samples, cached Part histograms over Norm steps | DONE 2026-12-08 | user 2026-12-08 | 8 Tuning fit |
| B4-run1 | first 3D tuning run: valid and usable; the soft-D deficit is absorbed, pd_A at its limit (0.999) with p₀ fixed; MissM2 × p_D_l check good | finding; checked 2026-12-09 | analyst 2026-12-09 (c844b01) | 8 Tuning fit |
| B4-pA-start | with --free-pd-p0, pd_A starts at 0.5 (`--pd-a-start`): the closure at pd_A = 0 was singular | DONE 2026-12-09 | user 2026-12-09 | 8 Tuning fit |
| B4-run2 | 3D tuning with p₀ free: A stays at 1 and p₀ runs away (54 ± 28 GeV): the form degenerates to w ∝ p\*_D; deviance −169 | finding; checked 2026-12-09 | analyst 2026-12-09 (9166161) | 8 Tuning fit |
| B4-pD-bins | form check F3 coded: `--pd-form bins`, a free weight per p\*_D bin (target edges) of the D-side PYTHIA cells, 0.8-1.0 GeV fixed | DONE 2026-12-09 | user 2026-12-09 | 8 Tuning fit |
| B4-pD-shapes | form (a) p^k exp(−λp) coded (`--pd-form power`); several p\*_D forms in one run (none, exp, exp-free, bins, power) with a comparison table and overlay plot | AGREED and DONE 2026-12-09 | user 2026-12-09 | 8 Tuning fit |
| B4-run3 | five p\*_D forms in one run: free bins best (deviance −514, 7 more parameters), power −438 (2), exp-free −318 (2), exp −150 (1); factor rises ×0.12 → ×4 over p\*_D and trades with the slope a (corr up to 0.75) | finding; checked 2026-12-09 | analyst 2026-12-09 (53b5102) | 8 Tuning fit |
| B4-pD-mx | physics form p^kt exp(−β m_X²) of the D-side PYTHIA cells (m_X recoiling against the D, B at rest) as nominal candidate (`--pd-form mx`); free bins only as reference and systematic | AGREED and DONE 2026-12-09 | user 2026-12-09 | 8 Tuning fit |
| B4-run4 | physics form mx: deviance −460 (+2), between power (−438) and bins (−514, +7); kt 0.80 ± 0.08, β 0.164 ± 0.013 GeV⁻²; a still needed (fixing a = 0 costs +34.7) | finding; checked 2026-12-10 | analyst 2026-12-10 (de8e944) | 8 Tuning fit |
| B4-mx-nominal | the physics form mx (p^kt exp(−β m_X²), with a free) is the nominal p\*_D correction; the free bins give its systematic (bins − mx) | AGREED 2026-12-10 | user 2026-12-10 | 8 Tuning fit |
| B4-mx-default | mx is the default `--pd-form`; the bins − mx systematic: `<tag>_pdform_syst.csv` (CR) and `bbbar_model.pd_form_shift` (per candidate, one SR nuisance `bbbar_pd_form`) | DONE 2026-12-10 | user 2026-12-10 | 8 Tuning fit |
| SKELETON | validation checks and tests (toys, WC-tight, profile scans, cross-predictions) deferred; finish the skeleton of steps B5-B10 end to end first | AGREED 2026-12-10 | user 2026-12-10 | 0 Plan |
| 5b-align | the M5 propagation takes fit model, regions, channels, runs, CR binning, continuum priors and fitted parameters (kt, β included; ν_nonres held) from the nominal tuning JSON (`--tuning`) | AGREED and DONE 2026-12-10 | user 2026-12-10 | 8 Tuning fit |
| 5b-run-mx | nominal mx + bins run and 5b on it: tuning reproduces B4-run4; 5b fits 24 (kt, β included), 20 c eigen-NPs (97.3 %), validation within 1.5 %; SR yield σ c 1.0-1.5 %, parameters 0.7-1.1 %; bins − mx in the CR: ±0.2-0.3 % per term, −5 to −8 % at p\*_D < 0.2 GeV | finding; checked 2026-12-11 | analyst 2026-12-11 (2616fa9) | 8 Tuning fit |
| sr-templates | skeleton step 2: `7_BBbkg_sr_templates.py` writes the SR comb + hadB templates (tuned nominal, one Δ per 5b NP, `bbbar_pd_form`, remainder normsys) in the SR fit binning, and pyhf sample dicts | DONE 2026-12-11 | user 2026-12-10 | 8 Tuning fit |
| sr-templates-run | SR templates run: yield σ per block; bbbar_pd_form is the largest single NP on hadB (−3.7 to −4.5 %); applied-relative choice and npz uncommitted agreed | finding + AGREED 2026-12-12 | analyst 2026-12-12 (eda854f), user 2026-12-12 | 8 Tuning fit |
| wctight-check | skeleton step 3: `8_BBbkg_wc_tight_check.py` applies the frozen tuning to WC-tight; blind by default (MC only), `--unblind` for B9; no pass/fail yet | DONE 2026-12-12 | user 2026-12-12 | 8 Tuning fit |
| cutscan | skeleton step 4: `9_BBbkg_cut_scan.py` scans CC-comb cuts on MC: expected σ_B/B of the SR comb + hadB yield after the tuning (parameter and c blocks); u × D, new continuum priors and I8 scaling left out | DONE 2026-12-12 | user 2026-12-12 | 8 Tuning fit |
| cutscan-sig | the B7 grid covers all four BDT outputs: `--sig-max` / `--sig-min` with 'none' = no sig_prob cut, so the scan decides; default SR veto `and not (lgb_tight)` | DONE 2026-12-12 | user 2026-12-12 | 8 Tuning fit |
| b5-settings | skeleton step 5: provisional B5 settings in one file `scripts/tools/bbbar_settings.json` (fit model kinematic-3d, forms mx + bins, regions, channels, runs, tag, `comb_cut`); script 5 defaults and `bbbar_io.region_cut` read it; a custom cut reads CC-comb from the raw trees; 5b refuses a tuning at another cut | DONE 2026-12-12 | user 2026-12-12 | 8 Tuning fit |
| cutscan-run | check of the WC-tight (blind) and cut-scan runs (8c0c19e): scan clean; σ_tot 1.61-3.87 %, reference 1.66 %; sig_prob cuts never help; looser comb only −0.05 points and the scan lacks u × D; recommendation: keep lgb_comb, no sig_prob cut, for the skeleton | AGREED 2026-12-12 (keep lgb_comb, no sig_prob cut) | user 2026-12-12 | 8 Tuning fit |
| 5b-relin | 5b linearizes at the tuning's fitted values (Asimov there; `--linearize-at start` keeps the old point); validation refits against a reference refit at z = 0; templates then use w₀ = w_t | DONE 2026-12-12 | user 2026-12-12 | 8 Tuning fit |
| 5b-relin-run | check of the 5b and 7 rerun at the tuned values (dbe4d20): σ(kt) 0.082 vs HESSE 0.084; 5b and template uncertainty blocks agree; yields differ 2-4 % by the template range; validation SR miss 3-7 % (was ≤ 1.5 %) because the reference refit moves 1.5 units under the prior pull; proposed: prior centres at θ₀ in the validation | AGREED and DONE 2026-12-13 | user 2026-12-13 | 8 Tuning fit |
| template-binning | SR templates on the 5b NP file's SR edges (Part A's automatic rule, same round as the tuning), overflow folded (`--binning auto`, default); `--binning partA` keeps the fixed SR fit edges; the other SR templates must follow at B10 | AGREED and DONE 2026-12-13 | user 2026-12-13 | 8 Tuning fit |
| ladder | validation ladder V1-V5 with pass criteria: V1 technical closure (closure, 200 toys at the tuned point, pulls ±0.2, width 0.85-1.15, 5b miss ≤ 5 %), V2 in-sample fit quality, V3 variables not in the fit, V4 cross-predictions (u = Δ/D, fail if \|Δ\| > 2σ), V5 WC-tight at B9 | AGREED 2026-12-13 | user 2026-12-13 | 8 Tuning fit |
| v1-toys | `10_BBbkg_toys.py`: Poisson toys of the tuning objective at the tuned point, prior measurements drawn around it (Cholesky of the prior curvature), fitted like the data; parallel jobs (toy k fixed by its index) and a merge that evaluates V1 pulls and the V2 deviance reference | DONE 2026-12-13 | user 2026-12-13 | 8 Tuning fit |
| v1-toys-b2luigi | `10b_BBbkg_toys_b2luigi.py`: the toy jobs and the merge on KEKCC LSF in one command (b2luigi 1.3.0; slots per job for memory; results at fixed names, b2luigi's files under the ignored `b2luigi_work/`); `Fit_toys/FitToys_b2luigi.py` updated to b2luigi 1.3.0 | DONE 2026-12-13 | user 2026-12-13 | 8 Tuning fit |
| toys-per-job | toys per job n ≈ loading time / fit time per toy, measured by the probe job (prints the suggestion); 25 until then | answered 2026-12-13; superseded 2026-12-14 by per-job-hint | user 2026-12-13 | 8 Tuning fit |
| tuning-objective | toys, scans, 5b and the cut scan rebuild the tuning's objective at its start values (BB-lite Σw² frozen there), then move to the tuned point: deviance equal to the tuning's | FIXED 2026-12-13 (toys, scans); DONE 2026-12-13 (5b, cut scan) | user 2026-12-13 | 8 Tuning fit |
| scans | `11_BBbkg_profile_scans.py`: profile scans of every free tuning parameter (±0.25 … ±3 HESSE), one b2luigi job per parameter and side; V2 verdict: no lower minimum, monotone, Δ = 1 crossing within 1 ± 0.2 of HESSE | IMPLEMENTED 2026-12-13; thresholds AGREED 2026-12-13 | user 2026-12-13 | 8 Tuning fit |
| CLEAN-2 | remove old scripts (12 in `Old_scripts/`, 3 in `Recon_scripts/Old_scripts/`, MVA comparison), old notebooks (`Old_tests/`, 1D SR), duplicate tuning runs and the cut-scan quick test (56 files); script 11 replaces nothing; borderline files listed for the user | DONE 2026-12-13; asked items KEPT (user 2026-12-13) | user 2026-12-13 | 9 Docs/layout |
| slope-norm | PYTHIA slope ⟨exp(a n)⟩ and the p*_D power / mx forms normalized in log space: no NaN weights for extreme parameters in toy or scan fits, same values otherwise; deviance inf for non-finite predictions | DONE 2026-12-13 | user 2026-12-13 | 8 Tuning fit |
| rerun-1214 | reruns of 5b, 7, 8, 9 (07b119f) checked: changes as expected (σ up 1-4 %, pd_kt +13 %), 5b validation now passes (SR miss ≤ 0.97 %), cutscan-run conclusion holds | checked 2026-12-14 | analyst 2026-12-14 | 8 Tuning fit |
| toy-mem | the toy probe was killed at 4 GB (1 LSF slot) while loading samples; rerun with `--job-slots 4` (also for the scans) | FOUND 2026-12-14 | analyst 2026-12-14 | 8 Tuning fit |
| samples-cache | 10b and 11 load the samples once in a prepare job (4 slots) and pickle them to `b2luigi_work/cache/`; the toy and scan jobs read the pickle with 1 slot; the open BCS sample is no longer built where unused | IMPLEMENTED 2026-12-14 (probe to run) | user 2026-12-14 | 8 Tuning fit |
| probe-1214 | toy probe with the samples cache: loading job 19.4 GB (8 slots needed; default now 8), toy job 0.7 GB in 1 slot, 663 s per toy; the 2 toys' deviance far below the data's in every term | checked 2026-12-14 | analyst 2026-12-14 | 8 Tuning fit |
| toy-fluct | V1 toys fluctuate the templates: per bin a Gaussian of the fit's extra variance (MC Σw² + continuum shape δ), then Poisson; the old toys gave too low a deviance reference and too narrow pulls | IMPLEMENTED 2026-12-14 | user 2026-12-14 | 8 Tuning fit |
| per-job-hint | the toy job prints the toys per job for jobs of about 2 h (reading the cache takes ~1 s; the loading / fit rule of toys-per-job is retired) | DONE 2026-12-14 | user 2026-12-14 | 8 Tuning fit |
| toys-scans-1216 | checked the 200 V1 toys and the V2 scans (de9110b): numbers reproduce; scans pass except k_etapipi (at its limit); toy pull widths ≈ 1 but pull means −1.6 … +2.5 for 20 parameters; V2 deviance fails in WC-comb sb e / μ | checked 2026-12-15 | analyst 2026-12-15 | 8 Tuning fit |
| bb-bias | the tuning's deviance gives biased fits: the Barlow-Beeston-lite extra variance depends on the parameters and nothing pays for raising it; the data fit carries the same bias as the toys | FOUND 2026-12-15; fixed 2026-12-16 (bb-bias-fix) | user | 8 Tuning fit |
| bb-bias-fix | the tuning fits with a quasi-likelihood: Σ (n − ν)²/V with the bin variance V held at the previous result, iterated; on synthetic toys all pull means ≈ 0 (old deviance: N1 −12, r_SL −2.5); the goodness of fit stays the Barlow-Beeston-lite deviance; `--estimator` | IMPLEMENTED 2026-12-16 (analyst reruns 5, 5b, 7, 8, 9, toys, scans) | user 2026-12-16 | 8 Tuning fit |
| mc-template-bias | review of bb-bias-fix: ν and its derivatives come from the same weighted MC, so the MC statistics of the templates can still bias the fit (about −0.3 σ in a one-parameter model with ~10 MC events per bin); the V1 toys cannot see it (they fluctuate the data, not the templates) | FOUND 2026-12-16; to study | — | 8 Tuning fit |
| qlfix-run-1216 | checked the reruns after the quasi-likelihood fix (5a2ecd6): tuning converged and usable, values moved by about minus the old bias; V1 now fails 8 of 25 (was 22), the rest mostly through nu_nonres at its bound in the toys; scans all pass; V2 deviance fails WC-comb sb e / μ and CC-comb win μ | checked 2026-12-16 | analyst 2026-12-16 | 8 Tuning fit |
| nu-bound | V1 toys: a prior with a hard bound at the generating point (nu_nonres at 1) gets its tilt and draw from the inside of the bound, like the other priors; before, its half-Gaussian centred at 0 pulled every toy down (and r_bg, r_SL, norm_fakeD μ with it) | IMPLEMENTED 2026-12-16 (analyst reruns the toys) | user 2026-12-16 | 8 Tuning fit |
| lognormal-tilt | the toys tilt and draw a log-normal prior (r_bg) in ln x, not linearly in x: the linear tilt was unbounded as r_bg → ∞ in ~17 % of the real toys (runaway fits on the synthetic sample); toy rows record `log_priors`, 10's merge refuses older files | IMPLEMENTED 2026-12-16 | user 2026-12-16 | 8 Tuning fit |
| work-parallel | working rule: long jobs as tracked background tasks (no sleep-and-poll); big tasks split into small independent pieces run at the same time, with agents where possible; in order only what depends on an earlier result | AGREED 2026-12-16 | user 2026-12-16 | 9 Docs/layout |
| model-size | working rule: keep the BBbar model's parameters few, each with a good physics reason; add or tune parameters until the model works in both regions and most tests, then trim the unnecessary ones | AGREED 2026-12-21 | user 2026-12-21 | 9 Docs/layout |
| toys-1217 | checked the V1 toys after nu-bound and lognormal-tilt (9c8c0ac): merge reproduces; V1 20 of 25 pass (was 17); nu_nonres barely constrained by the data (toy spread 0.90, not the at-limit HESSE 0.153), and r_bg's bias comes only from toys with nu_nonres below 1; small left-overs: norm_fakeD −0.15 ± 0.06 (common), k_etapipi / s_gap above their limits; V2 sideband terms unchanged | checked 2026-12-17 | analyst 2026-12-17 | 8 Tuning fit |
| nu-np | nu_nonres (held at its bound 1 in 5b) gets its own parameter NP: linear sigma from the Fisher with nu_nonres (prior curvature from the inside), shift down by sigma with the other parameters refitted (C + v v^T = C_full); 5b --nu-sigma overrides; --validate adds a nonlinear check; the SR templates carry it | IMPLEMENTED 2026-12-17 | user 2026-12-17 | 8 Tuning fit |
| v1-limit-rule | V1: a parameter at or near a limit is reported, not judged, by its pull; instead the SR comb + hadB yield of each SR term (linear, from the 5b NP JSON with the nu_nonres NP) must pass the pull criteria in the toys; the other parameters as before; 10 --merge --nps | AGREED and IMPLEMENTED 2026-12-17 | user 2026-12-17 | 8 Tuning fit |
| v3-monitor | V3 as a standing monitor of every tuning: data / MC of MissM2, p_D_l (the SR fit variables, also in 2D), nROE and D_M in the control regions, before and after, chi2 with stat + MC + parameter uncertainty, p >= 0.01 and no worse than before; in 5 and standalone (12) | AGREED and IMPLEMENTED 2026-12-17 | user 2026-12-17 | 8 Tuning fit |
| v3-tolerance | V3 "no worse": chi2_after <= chi2_before + sqrt(2 ndf); nu_nonres enters the monitor's covariance with sigma 0.90 (its V1 toy spread) by default (12 --nu-sigma S, --nu-hesse) | AGREED and IMPLEMENTED 2026-12-17 | user 2026-12-17 | 8 Tuning fit |
| nu-run-1218 | checked the 5b rerun with the nu_nonres NP (3a16605) and the V1 merge under v1-limit-rule (run here): nu_nonres linear sigma 0.83 (toys 0.90), its NP moves the SR yields by <= 0.06 % (r_bg refit absorbs it); SR yield pulls pass in all 4 SR terms (means 0.01-0.05, widths 0.98-1.02); V1 still fails r_bg (via nu_nonres) and norm_fakeD_WC-comb_mu | checked 2026-12-18 | analyst 2026-12-18 | 8 Tuning fit |
| v1-leftovers | V1 rule extended: a parameter biased only through a parameter at a limit is reported, not judged (pull width passes, and pull mean passes in the toys with the at-limit parameters fitted at their limit); r_bg reported on that basis; norm_fakeD_WC-comb_mu accepted as a documented leftover of the nominal tuning (mc-template-bias); V1 of toys-1217 now PASSED | AGREED and IMPLEMENTED 2026-12-18 | user 2026-12-18 | 8 Tuning fit |
| v1-limit-err | v1-leftovers tightened: the pull mean in the at-limit toys must also be within 2 × its error of 0 (`LIMIT_MEAN_NSIGMA`); r_bg +0.03 ± 0.11 still reported; V1 of toys-1217 still PASSED | AGREED and IMPLEMENTED 2026-12-18 | user 2026-12-18 | 8 Tuning fit |
| v1-limit-diff | v1-leftovers tightened again: the at-limit and the other toys' pull means must differ by ≥ 2 combined errors, ≥ 20 toys each (`LIMIT_DIFF_NSIGMA`); r_bg 5.7σ, still reported; norm_fakeD_WC-comb_mu 0.05σ (bias unrelated to nu_nonres, stays an accepted leftover); V1 of toys-1217 still PASSED | AGREED and IMPLEMENTED 2026-12-18 | user 2026-12-18 | 8 Tuning fit |
| v3-run-1218 | checked the first V3 run (12) and the SR templates with the nu_nonres NP (7), analyst commit 393c97a: V3 31 of 40 pass; MissM2 and D_M all pass; fails: nROE 6 of 8 (known B3 mismatch), WC-comb sidebands in p_D_l (μ) and 2D (e, μ) as in V2; 7: only the nu_nonres NP rows added (≤ 0.06 % yield, ≤ 0.75 % shape per bin) | checked 2026-12-18 | analyst 2026-12-18 | 8 Tuning fit |
| wcsb-start | nROE mismatch in V3 reported and kept open under I11 (no change to the tuning); the WC-comb sideband study (V2, V3 2D) started, first step a diagnosis from the committed outputs | AGREED 2026-12-18 | user 2026-12-18 | 8 Tuning fit |
| wcsb-diag | WC-comb sideband misfit diagnosed from committed outputs: a shape residual (data/MC rising with p*_D, strongest at p*_ℓ 0.9-2.1 GeV), not normalization, noise or MC statistics; most likely cause: BB fake D (85-89 % of the sidebands) has no p*_D shape freedom; theta_qq_WC-comb_e (+4.05σ) likely absorbs it; options to the user | FOUND 2026-12-18 (options open) | analysis here 2026-12-18 | 8 Tuning fit |
| fixqq-run-1218 | option A checked (analyst commit d531cb4: theta_qq e fixed at the MC scale): fit worse by 182 (all four e terms), the p*_D tilt in the e sidebands grows (WC +0.117 → +0.167 /GeV, CC +0.052 → +0.088), V3 26 of 40: the theta_qq e pulls absorb a fake-D p*_D tilt; option B (fake-D p*_D tilt) AGREED | checked 2026-12-18 | user 2026-12-18 | 8 Tuning fit |
| wcsb-tilt | fake-D p\*_D tilt (option B): per-event factor 1 + t·(clip(p\*_D, 0, 2.6) − 1.0 GeV) on BB fake D, one free `tilt_fakeD_<region>_<ch>` per region and channel (4 parameters, bounds ±0.6, no prior); opt-in `--fakeD-tilt` in 5 (tag `_fdtilt`), followed by 5b, 7, 10, 11, 12 and `tuned_weights` through the tuning JSON | IMPLEMENTED 2026-12-18 (run by the analyst next) | user 2026-12-18 | 8 Tuning fit |
| tilt-run-1218 | first tilt run checked (analyst commit 8c1cede, `--fakeD-tilt --pd-form mx`): deviance 2077.5 → 1872.5 for 4 more parameters; tilts CC 0.068 / 0.082, WC 0.204 / 0.251 per GeV (e / μ), all > 4σ; both WC sidebands now within the nominal toys (z 4.9 → 1.4, 5.1 → 0.8); theta_qq WC e 4.05 → 2.07 (CC e still 3.07); pd_beta +2.7σ, pd_kt −1.6σ, a +1.3σ; V3 still 31 of 40 (WC sb μ fixed, WC win e MissM2 and 2D now fail); CC and WC tilts differ (no shared tilt); adopt-or-not to the user | checked 2026-12-18 (decision open) | analysis here 2026-12-18 | 8 Tuning fit |
| tilt-nominal | the fake-D p\*_D tilt is nominal: settings `fakeD_tilt: true`, tag `kinematic-3d_CC+WC_run1+run2_nominal_fdtilt`; `5_BBbkg_tuning.py --no-fakeD-tilt` gives the untilted fit (tag without `_fdtilt`) as a cross-check; full chain (5 with both forms, 5b, 7, toys, scans) to rerun | AGREED and IMPLEMENTED 2026-12-18 | user 2026-12-18 | 8 Tuning fit |
| tilt-chain-1219 | tilt-nominal chain checked (analyst commit f4d3b9c: 5 both forms, 5b, 11, 7; toys running): mx tuning identical to tilt-run-1218, bins valid and usable with the same tilts; 5b validation passes (SR miss ≤ 1.04 %), SR prior unchanged (total 1.57-2.48 %); SR yields +0.2 to +0.8 %, every systematic block same size or smaller (p\*_D form −10 to −30 %); scans 28 of 29 pass, k_etapipi fails at its limit 0 (σ_hi 0.68); V3 31 of 40 | checked 2026-12-19 | analysis here 2026-12-19 | 8 Tuning fit |
| scan-limit-rule | V2 scans: a parameter at a limit in the tuning whose profile fails only the width criterion is reported (`v2_limit_reported`), not judged; a lower minimum, a non-monotone side or an invalid fit still fail it; tilt-chain scans re-judged here from the committed points: V2 profiles PASSED, k_etapipi reported | AGREED and IMPLEMENTED 2026-12-19 | user 2026-12-19 | 8 Tuning fit |
| toy-jobs | 10b defaults: `--per-job 5` (about 1 h per job, 40 jobs for 200 toys; was 25, > 4 h) and `--queue s` (more jobs at once, higher priority, 150 min CPU limit; warning above 10 toys per job); the timing hint aims at 1 h; 11 stays on l | AGREED and IMPLEMENTED 2026-12-19; per-job default superseded by batch-jobs (same day) | user 2026-12-19 | 8 Tuning fit |
| batch-jobs | general rule for every b2luigi script: at least 100 jobs on queue s (800 jobs per user), each under 1 hour; work per job set automatically (`bbbar_b2luigi.per_job_for`): 10b 2 toys per job (100 jobs, about 27 min), 11 split into chunks of points per side (5 per job, 166 jobs for the tilt nominal); a rerun keeps the first submission's split, later chunks start from the HESSE prediction of the profile; legacy `Fit_toys/FitToys_b2luigi.py` on s; supersedes the toy-jobs defaults | AGREED and IMPLEMENTED 2026-12-19 | user 2026-12-19 | 8 Tuning fit |
| toys-tilt-1219 | checked the 200 V1 toys of the tilt nominal (analyst commit 00c0340; merge rerun here with `--nps`): 200 of 200 valid; V2 deviance passes in all 8 terms (lowest CC win μ p = 0.01); SR yield pulls pass in all 4 SR terms; V1 FAILED on r_bg only (−0.40 ± 0.07): the at-limit set is now nu_nonres and k_etapipi, only 43 toys have both at their limit (r_bg +0.22 ± 0.16 > 0.2); with nu_nonres alone 94 toys, +0.08 ± 0.10 vs −0.83 ± 0.09 in the others; k_etapipi does not split r_bg (−0.31 vs −0.49) | checked 2026-12-19 | analysis here 2026-12-19 | 8 Tuning fit |
| v1-limit-each | v1-leftovers with several parameters at a limit: each is tried on its own (its toys at the limit against the others), one split passing all checks is enough; before, all had to be at their limit at once; reported as `limit_parameter` and `v1_via_limit_parameter`; toys-tilt-1219: r_bg excused via nu_nonres (94 toys, +0.08 ± 0.10, 7.0σ), **V1 PASSED**; toys-1217 unchanged (PASSED); review: look-elsewhere inflation with the number K of at-limit parameters (small at K = 2), open | AGREED and IMPLEMENTED 2026-12-19 | user 2026-12-19 | 8 Tuning fit |
| v1-limit-bonf | v1-limit-each: the 2σ group difference is raised to its Bonferroni value for K parameters at a limit, Φ⁻¹(1 − Φ(−2)/K): 2.00 / 2.28 / 2.43 / 2.53σ for K = 1-4 (`limit_diff_nsigma`, column `diff_needed`, JSON `criteria.limit_diff_nsigma_used`); false-excuse rate of a uniformly biased parameter back near the K = 1 level (K = 4: 2.3-7.5 % → 0.9-2.8 %); tilt nominal: r_bg 7.0σ ≥ 2.28σ, **V1 PASSED**; toys-1217 (K = 1) unchanged | AGREED and IMPLEMENTED 2026-12-19 | user 2026-12-19 | 8 Tuning fit |
| v3-wce-diag | WC window e MissM2 (V3 fail on the tilt nominal, p 0.0015, χ² 44.0/20; untilted 32.4/20, p 0.039): from the committed V3 outputs: data wider than the tuned MC (pulls +1.5 to +3 for MissM2 < −4 GeV², +2 in the top two bins, about 0 in the peak); tuned total −1.2 % of data (untilted −0.9 %), its sideband +0.6 % (untilted 0.0 %): the tilt moved WC e prediction from the window to the sideband; window/sideband totals off by 1-3 % in opposite directions in every region (CC e +1.2 / −1.1 %, CC μ +1.8 / −0.9 %); per-bin and per-component numbers not in the outputs (continued: v3-bins, v3-wce-run) | DONE 2026-12-19 (v3-wce-run, v3-wce-accept) | analysis here 2026-12-19 | 8 Tuning fit |
| v3-bins | V3 monitor writes `bbbar_tuning_<tag>_v3_bins.csv`: per projection, term and bin the edges (overflow edge bins flagged), data, prediction before / after, variance, tuning band, pull, and the prediction per component before and after (model by sample component, fakeD, fakeD-tilt, qq, fakeTracks); the table adds data_over_pred and a shape-only χ² (reported, not judged); for v3-wce-diag; the analyst reruns 12 on both mx tunings | IMPLEMENTED 2026-12-19 | user 2026-12-19 | 8 Tuning fit |
| v3-wce-run | V3 rerun with the per-bin dump (analyst commit bb8221c; same χ² as before): WC win e MissM2 is a shape effect, not normalization (shape-only χ² 41.1 / 19, data / prediction 1.012); 2/3 of it in the low tail MissM2 < −3.8 GeV² (BB combinatorial 66-83 %, continuum 6-30 %): data 5 % above the tuned MC there (14-25 % in the first three bins); top two bins (fake D 52-55 %) +8 %; peak right. Already there without the tilt; the tilt worsens it (χ² +11.7): continuum −14 % (normalization, mostly in the peak) and the tilt's own slope lowers the top bins | checked 2026-12-19, verified; accepted, v3-wce-accept | analyst 2026-12-19 | 8 Tuning fit |
| v3-wce-accept | WC-comb window e MissM2 (V3) accepted as a documented leftover of the tilt nominal (the 2D MissM2 × p_D_l term of the same window with it); a MissM2 tail-width shape nuisance on the SR comb + hadB templates added to the B10 list (±5 % low tail, ±8 % high tail, peak fixed; form at B10) | AGREED 2026-12-19 | user 2026-12-19 | 8 Tuning fit |
| v3-wcsb2d | V3 2D MissM2 × p_D_l of WC-comb sideband e (234.0 / 156, p 0.0001; untilted 285.0): one bin (MissM2 −8.3 to −7.2 GeV², p_D_l 3.5-3.75 GeV) has 32 data vs 9.3 predicted (pull 6.9, χ² 47), on a dip of the fake-D template (also before tuning); its 3 × 3 neighborhood agrees (190 vs 199); most likely a data fluctuation (global chance 0.2-30 % for a smooth expectation of 12-16, about 1 % at 13); the rest is the low-MissM2, high-p_D_l corner (+13 %, the v3-wce-accept tails), one overflow edge bin and low-count bins; verified; accepted, v3-wcsb2d-accept | checked 2026-12-19 | analysis here 2026-12-19 | 8 Tuning fit |
| v3-wcsb2d-accept | the 2D MissM2 × p_D_l term of WC-comb sideband e (V3) accepted as a documented leftover of the tilt nominal: a one-bin spike (most likely a fluctuation on a fake-D template dip) plus the low-MissM2 corner covered by the B10 MissM2 tail nuisance; the V3 review of the tilt nominal is complete (remaining failures all documented) | AGREED 2026-12-19 | user 2026-12-19 | 8 Tuning fit |
| v4-xpred | V4 cross-predictions IMPLEMENTED: two single-region tunings (CC-comb alone, WC-comb alone); per direction the shared parameters (BBbar model, fakeTracks) held at the source tuning, the target's own nuisances (fake-D norm and tilt, continuum) refitted on the target window + sidebands; Δ = (data − prediction) / predicted comb + hadB in the target D_M window; σ_Δ = source covariance propagated with the refit + data and MC statistics + the nuisance priors; passed = |Δ| ≤ 2σ_Δ per channel; u = |Δ| / D for three class sets; review fixes the same day (prior term, comb + hadB denominator, fixed lists compared, at-limit nuisances flagged); `scripts/13_BBbkg_cross_prediction.py`, `scripts/tools/bbbar_v4.py` | IMPLEMENTED 2026-12-19 | user 2026-12-19 | 8 Tuning fit |
| v4-run | V4 of the tilt nominal FAILS in all four rows: CC → WC Δ +0.157 (e, 7.0σ), +0.155 (μ, 5.7σ); WC → CC −0.133 (e, 4.9σ), −0.210 (μ, 4.8σ); each region alone fits well, but the single-region tunings differ in N1 (4.2σ) and r_SL (4.7σ); u_all 0.8-1.5; next step open | checked 2026-12-19 | analysis here 2026-12-19 | 8 Tuning fit |
| v4-split | script 13 also writes the per-parameter split of Δ (linear per parameter, exact refits of N1 + r_SL, the p\*_D form and the rest) and a per-bin table, plus split and projection pages in the PDF; analyst reruns script 13 | IMPLEMENTED 2026-12-19 | user 2026-12-19 | 8 Tuning fit |
| v4-split-run | V4 rerun with split and bins (analyst commit a1bc591; Δ unchanged): N1 + r_SL carry the gap (exact group refit CC → WC +0.236 e / +0.269 μ, WC → CC −0.195 / −0.245 of comb + hadB), the rest offsets it (−0.136 / −0.131, +0.038 / +0.031; a, N2, k_dds); the gap is at p\*_D 0.4-1.7 GeV and p\*_ℓ ≥ 1.3 GeV (WC cross comb + hadB 0.75-0.80 of own), not at the p\*_D ends; r_SL anticorrelated with each region's fake-D norm (−0.76 to −0.83); var_cross very large in 16 CC p\*_D 1.7-3.0 bins (up to 17.7 × pred), to look at; verified; next step open | checked 2026-12-20, verified | analysis here 2026-12-20 | 8 Tuning fit |
| fdwin | study option `--fakeD-win` of script 5: a free factor win_fakeD_<region> (one per region, shared by e and μ, no prior) on the BB fake D of the D_M window terms only, i.e. a free fake-D window / sideband ratio per region; threaded through tuning_settings, V3, V4 (own nuisance of the target, setting must match), 5b, the pairing checks; tuned_weights refuses it in the control regions; analyst reruns the single-region and joint tunings with it and script 13 | IMPLEMENTED 2026-12-20 | user 2026-12-20 | 8 Tuning fit |
| v4-fdwin-run | fdwin study run (analyst commit fc03931): the window factor does NOT close the gap; single-region N1 0.569 / 0.801 and r_SL 1.046 / 1.207 unchanged (4.2σ, 4.4σ); own window factors CC 1.00 ± 0.05, WC 0.86 ± 0.06; V4 CC → WC passes (Δ +0.008 e, +0.017 μ) only because the WC window factor refits 0.86 → 1.31; WC → CC still fails (−0.046 e, −4.1σ; −0.078 μ, −4.6σ) with the CC factor at 0.75; window deviance still +137 to +208 over own; joint tuning parks the tension in win_fakeD_CC-comb 0.84 ± 0.04; fake-D window/sideband ratio ruled out as the cause; fdwin stays a diagnostic | checked 2026-12-20 | analysis here 2026-12-20 | 8 Tuning fit |
| b6-pairs | missing-physics check before any model change (user chose it over a per-region comb norm or accepting u): MC-only script 14 splits comb + hadB in CC-comb / WC-comb by B pair (B⁰ unmixed / mixed / flavour unknown, B⁺B⁻, hadB), D vertex (lower / upper) and lepton origin (primary, τ, cascade per charm species), in p\*_ℓ × p\*_D, at the nominal point and the joint, CC and WC tunings; first-order fingerprints (mixing, cascade rate per species, upper-vertex D, B⁺B⁻, τ, primary) with the δ that would close the V4 gap; `scripts/14_BBbkg_pair_truth.py`, `scripts/tools/bbbar_pairs.py` | IMPLEMENTED 2026-12-20 | user 2026-12-20 | 8 Tuning fit |
| b6-pairs-run | script 14 run (analyst commit d22bdbf) checked: CC above p\*_ℓ 1.3 GeV is half mixed B⁰, half upper-vertex D; no single hypothesis closes the gap at first order in total, but per (p\*_ℓ, p\*_D) bin upper-vertex D fits the shape best (δ −0.48 to −0.59; with a low-p\*_ℓ cascade-like term −0.42 to −0.51), mixing worse and excluded by χ_d; MC upper-vertex D⁺ X is above PDG (B⁺ 3.33 % at the start point vs 2.5 ± 0.54 %) while D⁰ X is not; first-order size 1.5-2σ beyond the measurement; options: upper-vertex D⁺ share parameter (recommended), per-region comb norm, carry u; user chose the D⁺ share parameter | checked 2026-12-21 | user 2026-12-21 | 8 Tuning fit |
| b6-dplus | design of the new parameter: k_pv, the pseudoscalar vs vector share of PYTHIA upper-vertex charm (`n2_py`), rate-conserving, weights N₂(1 + k_pv) for an upper D, N₂(1 − k_pv R) for an upper D\*; PYTHIA has upper P/V 1.36 vs BaBar 2007 0.23 +0.25 −0.19 (x/x\*); prior −0.7 ± 0.3; reach −15 to −27 % of upper-vertex D⁺; flag `--pv-up`, not nominal yet | AGREED 2026-12-21 | user 2026-12-21 | 8 Tuning fit |
| b6-dplus-code | k_pv implemented behind `--pv-up` (tag `_kpv`): label `upv` of `n2_py` decays, weights 1 + k (P), 1 − k R (V), R from the labels 1.405 (B⁰) / 1.339 (B⁺), range (−0.999, 0.711), slope and p\*_D norms over the k-weighted cell (rate exact on the truth), start −0.7 in every rebuild; norms rerun (old numbers unchanged); code review fix (`--fix k_pv` with `--pv-up` refused); independent design review: about 18 % of the V4 gap at first order, lower vertex has the same PYTHIA P excess, θ + k_pv merge candidate; rerun scope: k_pv plus the diagnostic b6-dplus-diag (user 2026-12-21) | IMPLEMENTED 2026-12-21 | analysis here 2026-12-21 | 8 Tuning fit |
| b6-dplus-diag | one-off diagnostic next to the k_pv rerun: free factor 1 + k_dpup on every BB̄ candidate whose D is a true upper-vertex D± (pair-truth label), no prior, any component with a D-side model weight; `--dplus-up` (tag `_dpup`), free only with CC-comb; shared in V4 (CC → WC uses it, WC → CC uses 0); never nominal, refused in 5b, the cut scan, the SR templates and SR weights | AGREED and IMPLEMENTED 2026-12-21 | user 2026-12-21 | 8 Tuning fit |
| b6-dplus-run | rerun checked (analyst commit b132bd2): k_pv CC −0.11 ± 0.19, WC −0.64 ± 0.21, joint −0.56 ± 0.16; N1 / r_SL tension unchanged (4.1σ / 4.4σ); V4 still fails (CC → WC +15 %, WC → CC −12 to −19 %); diagnostic k_dpup CC-only +0.45 ± 0.16 (wants more upper-vertex D⁺), joint −0.19 ± 0.06, CC → WC worse (+21 %): upper-vertex D⁺ ruled out as the cause of the V4 gap; k_pv improves the joint deviance by 13; decision: carry the gap as the transfer term u × D (u ≈ 0.8-1.5 from the nominal V4), nominal model unchanged, next B7 | CHECKED and AGREED 2026-12-21 | user 2026-12-21 | 8 Tuning fit |
| b7-transfer | B7 starts: the cut scan (script 9) now gives, per cut, D(CC-comb at the cut, SR) with its MC error, u × D, and the target as a linear sum and in quadrature; `--from-csv` ranks a finished scan for another u or combination without ntuples; D over all classes (the set of the b6-dplus-run numbers; user 2026-12-22); first look with the committed tables: `sig_prob` ≥ 0.1 lowers D(all) 7.1 → 5.5 %, but raises D(no_model) 1.7 → 2.7 %; u = 0.96, one number for e and μ (user 2026-12-22); σ_B/B and u × D combine in quadrature (user 2026-12-22) | code IMPLEMENTED 2026-12-21; target AGREED 2026-12-22 | user 2026-12-22 | 8 Tuning fit |
| b7-scan-run | the two B7 scans checked (analyst commit c3bdeec; 46 distinct cuts, 2 failed): D at today's cut equals the step B2 table; smallest target 5.31 % at `combinatorial_prob` > 0.4 and `sig_prob` > 0.05 (today's cut 7.00 %; e 6.73 → 4.47, μ 8.29 → 7.67), the same cut for the linear sum and for u 0.7-1.1; a plateau of three cuts within 0.1 points; the gain rests on D over all classes; choice of the cut: b7-cut | checked 2026-12-22 | analysis here 2026-12-22 | 8 Tuning fit |
| b7-cut | new control-region cut (CC-comb and WC-comb): `combinatorial_prob` > 0.4 and `sig_prob` > 0.05, `fakeD_prob` < 0.15, `continuum_prob` < 0.5, SR veto; in `bbbar_settings.json` with the tag `..._nominal_b7_fdtilt`; V4's D now comes from the loaded MC at the cut of the run; the binning's reference sample of CC-comb is the selected sample (the raw CC trees contain the SR); next: 5a, the joint, CC-only and WC-only tunings and V4 at the new cut, before any toys | AGREED and IMPLEMENTED 2026-12-22; analyst's reruns next | user 2026-12-22 (card) | 8 Tuning fit |
| b7-cut-run | the runs at the new cut checked (analyst commit a61ceda: 5a, CC-only, WC-only, V4; the joint tuning's files are missing): fits valid; V4 fails in the same direction with a larger gap (CC → WC +18 %, WC → CC −14 / −23 %); u (e + μ, CC → WC) 0.96 ± 0.14 → 1.11 ± 0.15, all four u up by 6-16 %; with it the target is 6.0 % (7.0 % at `lgb_comb`), e 5.1, μ 8.8; decision: keep the cut with u = 1.11 | checked and AGREED 2026-12-23 | user 2026-12-23 (card) | 8 Tuning fit |
| b7-joint-run | the joint tuning at the new cut checked (analyst commit 80a9119): both p\*_D forms valid and usable; N1 0.755, r_SL 1.113; V3 29 of 40 (was 31): new failures in MissM2 and MissM2 × p_D_l, mostly CC-comb μ, partly the r_SL tension (the joint r_SL overpredicts the D(\*)ℓν peak); k_dds now at its limit; B7 done, next B8 at the new cut (5b, toys, scans, templates) | checked 2026-12-23 | analysis here 2026-12-23 | 8 Tuning fit |
| b8-toys-scans-run | V1 toys and V2 scans at the new cut (analyst commit 44f58bb): SR yield pulls pass; r_bg fails (toys and scan, through ν_nonres and k_dds at their limits); **V2 deviance fails in the CC-comb μ window** (259 against 190 ± 19) | checked 2026-12-23; r_bg open | analysis here 2026-12-23 | 8 Tuning fit |
| mu-dip | in μ only, data / model is 0.943 ± 0.008 at p\*_ℓ 0.6-0.9 GeV, in all μ terms and at both cuts; the two muon ID efficiency tables (two-photon, used; radiative μμ) differ by 9 % at lab p 0.6-0.9 GeV and agree above 1.2 GeV; test: the tuning with the other table (`--mu-eff-table Radmumu`, tag `_muRad`) | AGREED 2026-12-23: test, after the PID tables are regenerated; test dropped 2026-12-25 (b8-pid2-run) | user 2026-12-23, 2026-12-25 | 8 Tuning fit |
| pid-tables | the PID correction tables are made by `scripts/1_create_PIDweights.py` (30 tables, the settings of the notebook but for pid-pi-bins, no J/ψ), to be run again because of bugs in the Belle II systematics framework; five pion tables will also change because the committed ones were made with more samples than the notebook's | IMPLEMENTED 2026-12-23; tables made 2026-12-24 (pid-tables-run) | user 2026-12-23 | 8 Tuning fit |
| pid-switch | lepton ID efficiency of true leptons from two control samples: two-photon up to 1.5 GeV lab momentum in the six inner cos θ bins, Bhabha (e) / radiative μμ (μ) above and at every momentum in the first and last cos θ bin, which the two-photon sample covers only in part (`utilities.LEPTON_EFF_TWOPHOTON`); all tunings made before are refused by the later scripts until 5a and 5 are rerun | AGREED (user 2026-12-23, region 2026-12-24), implemented 2026-12-24 | user 2026-12-23, 2026-12-24 | 8 Tuning fit |
| pid-tables-run | the 30 new PID tables checked (analyst commit 0c0515f, framework tag 20261119): complete, right settings; run 1 two-photon μ −10 % at lab p 0.6-0.9 GeV, now in agreement with radiative μμ on average, so the mu-dip should shrink; **pion tables (D\* only) are noise below 0.2 GeV at cos θ > 0.77**; the run 2 two-photon tables did not change (correct or not fixed?) | checked 2026-12-24; pion fix: pid-pi-bins; run 2 question answered 2026-12-26: the run 2 table is right (pid-answer) | analysis here 2026-12-24 | 8 Tuning fit |
| pid-pi-bins | the lowest momentum bins of the pion tables are merged: 0-0.4 GeV in `pi_efficiency`, 0.2-1.1 GeV in `pi_k_fake` (D\* sample only, as before): the D\* sample has almost no slow pions at forward angles; not chosen: D\*, K_S and Λ again; keep the noise bins | AGREED (user 2026-12-24), implemented and the four tables made and checked 2026-12-24 (analyst commit 6892575) | user 2026-12-24 | 8 Tuning fit |
| pid-answer | the experts' answer on the run 2 two-photon tables: the llXX bug touched only a part of run 1, so the unchanged run 2 tables are right; our momentum split follows their recommendation; nothing to rerun | CLOSED 2026-12-26 | after B8 | 8 Tuning fit |
| b10-comb-signal | does the comb part of B⁰ → D⁻τν follow the fitted R(D⁺)? Yes, and the same in hadB, fakeL and fakeD; the B → D\*τν parts follow R(D\*). Own pyhf samples with the same parameter; signal = Dℓν yield × R(D⁺); Dℓν inside the backgrounds stays at its tuned rate (switch) | AGREED and IMPLEMENTED 2026-12-26; run of script 7 checked | B10 | 8 Tuning fit |
| b10-dstveto | R(D\*) is fitted in the D\* veto region (0.135 < ΔM < 0.145 GeV), which leaves the SR; script 7 writes it as a region of its own | AGREED (user 2026-12-26), templates IMPLEMENTED, run of script 7 checked; fits: b10-joint-fit, b10-fit-script | B10 | 8 Tuning fit |
| b10-joint-fit | the final fit is one simultaneous fit of the SR and the D\* veto region; before it the D\* veto region is fitted alone, because the working group needs that result to give the permission for the final fit | AGREED (user 2026-12-26) | B10 | 8 Tuning fit |
| b10-fit-script | the script of both fits, `scripts/15_RD_fit.py`, on Asimov data; provisional sizes of six uncertainties | IMPLEMENTED 2026-12-26, first run checked 2026-12-27 (b10-fit-run); the sizes hardly matter | B10 | 8 Tuning fit |
| b10-fit-run | first Asimov run on the real templates: valid; R(D\*) ± 13.1 % (region alone), R(D⁺) ± 17.8 % and R(D\*) ± 12.9 % (together); but most of the R(D\*) precision comes from the assumed shape of the fake D | CHECKED 2026-12-27 | B10 | 8 Tuning fit |
| b10-fakeD-ratio | uncertainty of the ratio window / sidebands of the fake D, the only thing the fit still takes from the MC for it: four slope parameters with a wide prior of ± 10 %, which the fit measures itself | AGREED (user 2026-12-28, option A) and IMPLEMENTED 2026-12-28; rerun checked 2026-12-28, fine | B10 | 8 Tuning fit |
| b10-pause | when to do the remaining cross-checks of the R(D) fit: with the new ntuples; B10 pauses on the present ones | AGREED (user 2026-12-28) | B10 | 8 Tuning fit |
| b10-nosplit | cross-check fit of R(D⁺) without the split in ΔM (SR + D\* veto region as one window), R(D\*) constrained to the world average: new step 2 of script 15; the joint fit becomes step 3 | AGREED (user 2026-12-30) and IMPLEMENTED 2026-12-30; run checked 2026-12-30, fine: R(D⁺) ± 27.8 % | B10 | 8 Tuning fit |
| b10-stat | correction: most of the expected error of R(D⁺) is statistical; "data statistics 7.6 %" is only the part with everything else known | finding, 2027-01-01 | B10 | 8 Tuning fit |
| b10-linked-test | Asimov test with the Dℓν and D\*ℓν parts of the backgrounds linked to the fitted yields; D\*\*ℓν and gap parts of the backgrounds as templates of their own with the new ntuples | AGREED (user 2026-12-30); test run and checked 2026-12-30: no link needed (shifts below 1 %); split planned | B10 | 8 Tuning fit |
| b10-fakeD-shape | how the fit treats the shape of the fake D: free in every bin, taken from the D_M sidebands; script 7 uses the same bins in the window and the sidebands | AGREED (user 2026-12-27, option A) and IMPLEMENTED 2026-12-27; rerun checked 2026-12-28 (analyst commit 3be702a): R(D\*) ± 24.2 % alone, R(D⁺) ± 19.9 % and R(D\*) ± 20.9 % together | B10 | 8 Tuning fit |
| b10-dss-size | uncertainty of the size and shape of D\*\*ℓν + gap in the SR fit: 3 parameters (narrow 12 %, broad + gap with the factor 1.86 of the tuning, one shape term rates → tuned) | AGREED and IMPLEMENTED 2026-12-26 | B10 | 8 Tuning fit |
| reproc | all data and MC are processed again with `light-2611-makemake`, with one new script, `Recon_scripts/3_Reconstruction_2611.py`; BDT, corrections and BBbar tuning are redone | DECIDED (user 2026-12-26); script IMPLEMENTED 2026-12-27, not yet run with basf2; settings to confirm: `NEXT_REPROCESSING.md`, section 1 | user 2026-12-26 | 8 Tuning fit |
| gap-mc | the gap mode signal MC of the working group (BELLE2-NOTE-PH-2025-031): samples, run steps, plan for the SR fit | priority STATED (user 2026-12-26); processing DECIDED (reproc); SR plan PROPOSED | user 2026-12-26 | 8 Tuning fit |
| b10-weights | weights on the other SR templates (signal, D(\*)ℓν, D\*\*, gap, fakeL, fakeD): decay rates c on the decay templates and the tuned weights on fakeL and fakeD (recommended), the tuned weights on all, or none; with switches per group in the SR | option A AGREED and IMPLEMENTED 2026-12-26; rerun of script 7 checked | B10 | 8 Tuning fit |
| b10-nps | how many BBbar NPs the SR fit keeps: 16 of 57 (size ≥ 0.3 % of a window); the yield part of the dropped ones goes to the flat transfer NP (`select_nps`) | AGREED and IMPLEMENTED 2026-12-26 | B10 | 8 Tuning fit |
| b10-templates-run | SR templates with the transfer term and the MissM2 tails checked: complete, but the transfer scale is 2.16 instead of ≈ 0.75 (comb and hadB move in opposite directions and cancel in the yield); now: shape at its measured size plus a flat yield NP | CHECKED; scaling AGREED and IMPLEMENTED 2026-12-26; rerun checked, fine | B10 | 8 Tuning fit |
| b10-tails | form of the MissM2 tail NP in the SR: two NPs, `bbbar_missm2_low` (±5 %) and `bbbar_missm2_high` (±8 %), each shared by e and μ (script 7) | AGREED and IMPLEMENTED 2026-12-26; run of script 7 next | B10 | 8 Tuning fit |
| b10-transfer | how the transfer term u × D enters the SR fit: one NP `bbbar_transfer` with the shape of the CC-only / WC-only tuning difference, scaled to 4.8 % of the e + μ window yield (script 7); scaling replaced by b10-templates-run | AGREED and IMPLEMENTED 2026-12-26; scaling changed 2026-12-26 | B10 | 8 Tuning fit |
| b10-start | B10 (hand-over to the SR fit) started while B9 waits for the PID answer; open points sorted and ordered | AGREED 2026-12-26 | B10 | 8 Tuning fit |
| v5-window-run | WC-tight window opened once: **V5 PASSED**; yields +0.4 σ (e) and +0.3 σ (μ), MissM2 and p_D_l p = 0.31 to 0.62; also passed without the uncertainties added for the shapes; electrons at p\*_ℓ 0.2-0.4 GeV above the model | PASSED 2026-12-26; B9 complete | B9 | 8 Tuning fit |
| v5-sidebands-run | WC-tight sidebands opened: the fake-D fit is fine and needs no p\*_D slope; the fake-D shape in MissM2 and p_D_l is not perfect (e p = 1·10⁻⁴ and 4·10⁻⁴); one fake-D shape uncertainty added to the two shape tests before the window is opened | CHECKED 2026-12-26; the uncertainty AGREED and IMPLEMENTED 2026-12-26; window run and passed (v5-window-run) | B9 | 8 Tuning fit |
| v5-blind-run | blind run of the WC-tight check: σ_tot 4.5 % (e), 4.4 % (μ) of comb + hadB, D(WC-comb, WC-tight) 2.7 % at the current cut; limits fixed before any data are opened | CHECKED 2026-12-26 | B9 | 8 Tuning fit |
| v5-rule | how the WC-tight check (V5, B9) is judged, fixed before looking: fake D from the WC-tight sidebands, u × D(WC-comb, WC-tight) ≈ 3.9 %, σ_tot ≈ 5 % of comb + hadB, shapes with the agreed MissM2 tail uncertainty | AGREED and IMPLEMENTED 2026-12-26; blind run checked (v5-blind-run) | B9 | 8 Tuning fit |
| minimal | is the trimmed model minimal? Every remaining fix, merge or e = μ sharing tested on the new fit: the 10 physics parameters and the 4 continuum yields are minimal; of the 8 fake-D parameters only the two e / μ tilt pairs could still be shared (22 → 20, ΔD 4.5, SR ≤ 0.04 %) | AGREED 2026-12-26: keep 22; the trimmed model is final | whether the trimmed model is final | 8 Tuning fit |
| trim-run | rerun of the trimmed model checked (analyst commit 90a41e7): deviance +3.9 for 7 parameters, SR comb + hadB unchanged (+0.04 / −0.05 %), the r_bg bias is gone; u = 0.92, transfer term 4.8 %, target 5.1 %; three results just over their limits (one V1 pull, one V2 term, one V3 term) | checked 2026-12-26; leftovers accepted by the user 2026-12-26 | runs of the trimmed model | 8 Tuning fit |
| trim | trim stage before B9 (user 2026-12-26): from the existing fit, 7 of the 29 free parameters are fixed at their prior centers (k_d1, θ_fakeTracks e and μ, k_etapipi, θ, r_s, ν_nonres): deviance +4.5, SR comb + hadB +0.4 %, 0.46 % of uncertainty lost; reasons per parameter, also for the 22 that stay free; settings key `fix`, tag `..._b7_pid2_trim_fdtilt` | AGREED 2026-12-26 (trim, then B9; all seven), implemented; rerun next | user 2026-12-26 (card, message) | 8 Tuning fit |
| b8-pid2-v4 | V4 with the new PID tables (analyst commit dbf8c3d): fails as before (r_SL 1.01 against 1.19, 6σ), carried as u × D; **u = 1.05** (was 1.11), transfer term 5.5 % (5.8), target 5.7 % (6.0), same cut; the σ of CC → WC in the files is too large (HESSE of ε at its limit), recomputed 7.2σ; V3 of the joint tuning: 7 of the 10 failures are known, 3 CC-comb μ terms come from the same tension | checked 2026-12-26; V3 terms AGREED as leftovers, B8 complete | user 2026-12-26 (card) | 8 Tuning fit |
| b8-pid2-chain | 5b, SR templates, toys and scans with the new PID tables checked (analyst commit 96b031d): all complete; **V2 deviance passes in all 8 terms** (CC-comb μ window p = 0.04, was < 0.005); SR yield pulls pass; r_bg still fails its toy pull (−0.69) and the scan width (1.22), through ν_nonres and k_dds at their limits, worth 0.16 % of the SR yield; SR yield +0.9 % (win e), −0.5 % (win μ), uncertainty 1.64 / 2.26 % without u × D | checked 2026-12-25; r_bg AGREED as a leftover | user 2026-12-25 (card) | 8 Tuning fit |
| b8-pid2-run | the joint tuning with the new PID tables checked (analyst commit 46f27d1): fine; r_SL 1.113 → 1.088, V3 30 of 40 (29), CC-comb μ window deviance 259 → 233; the mu-dip shrinks from 0.943 to 0.962 ± 0.008; before the tuning μ / e is 0.979 ± 0.009 in run 1 (0.929) and 1.015 ± 0.015 in run 2; the test with the radiative μμ table would only change run 2, where there is no dip | checked 2026-12-25; AGREED: skip the test, go on with B8 | user 2026-12-25 (card) | 8 Tuning fit |
| b8-5b-sr-run | 5b and 7 at the new cut checked (analyst commit 275963b): fine; SR comb + hadB +1.4 % (win e), +1.0 % (win μ) against the old cut, mainly from θ, ε (corrects the +0.2 % of b7-joint-run); 5b uncertainty 1.55 / 2.01 %, with the p\*_D form 1.64 / 2.24 % (was 1.72 / 2.47 %) | checked 2026-12-23 | analysis here 2026-12-23 | 8 Tuning fit |
| chunk-load | the loading job of 10b and 11 reads the raw trees in chunks of 500,000 candidates and keeps only the selected ones (same candidates, about constant memory); at the new cut it failed with 8 slots, and KEKCC's queue s refuses 16 (at most 12 slots per job) | IMPLEMENTED 2026-12-23 | analyst's failed runs 2026-12-23 | 8 Tuning fit |
| 1.F4 | Piece-1 role in step B1 and the five pieces | record | 2026-11-12 to 2026-11-30 | 9 Docs/layout |
| 1.22 / Piece 5 | code layout and committed inputs | AGREED | 2026-11-12; final form PROPOSED 2026-12-04 | 9 Docs/layout |
| B1-P2-docs | structure of the piece-2 documentation | record | 2026-11-18 and 2026-12-01 | 9 Docs/layout |
| MC-order (= B1 coding order) | order of the coding points and code layout | AGREED | 2026-11-27 to 2026-11-28 | 9 Docs/layout |
| naming 2026-12-01 | step numbers, design topics, plan split, region names | DONE | 2026-12-01 | 9 Docs/layout |
| MC-map | map from the old layout of the model-code record | recorded | 2026-12-01 | 9 Docs/layout |
| PLAN_B history | status updates of the Part B plan | record | 2026-12-01 to 2026-12-05 | 9 Docs/layout |
| Reorg-2026-12-05 | documentation reorganized by topic; this log created | DONE | 2026-12-05 | 9 Docs/layout |
| docs-short | short pages in `docs/`, the complete technical versions in `docs/details/` | DONE (user) | 2026-12-28 | 9 Docs/layout |
| MM1 | B → D± X, 23.2 vs 23.3 % | traced | 2026-12-05 | 10 Checks |
| MM2 | MC average D± X 29.8 vs 29.7 %, D⁰ X 67.5 vs 67.2 % | traced | 2026-12-05 | 10 Checks |
| MM3 | B2 rerun change "≤ 0.05 points" vs "CC-comb cells ≤ 0.1" | traced | 2026-12-05 | 10 Checks |
| MM4 | expected σ of s_gap, 0.13 vs 0.095 | finding | 2026-12-04; traced 2026-12-05 | 10 Checks |
| MM5 | unmeasured single-charm exclusive share, 0.81 / 0.90 % vs 0.67 / 0.49 … | traced | 2026-12-05 | 10 Checks |
| MM6a | "σ on 8.2 % of the yield" of the N₁/N₂ lines | traced | 2026-12-05 | 10 Checks |
| MM6b | WC-comb ℓ-side semileptonic share, "70 %" vs 75.9 % | values | 2026-11-24 / 2026-11-26; traced 2026-12-05 | 10 Checks |
| MM7 | are all 186 node rows drawn "through inputs"? | traced | 2026-12-05 | 10 Checks |
| MM8 | B⁰ gap-line BFs, 0.057 vs 0.083 % and the "file BF" column | finding | 2026-11-27; traced 2026-12-05 | 10 Checks |
| DT-checks | numbers checked by the decay-table writer | record | 2026-12-05 | 10 Checks |
| Writer-checks | what the BBBAR_MODEL and BBBAR_FIT writers verified and chose | record | 2026-12-05 | 10 Checks |
| C-global | K_L is a global question, not a parameter of the comb model | AGREED | ≤ 2026-11-27 | 11 Part C |
| C-samples | off-resonance, q² < 3 and the D\* veto region to separate K_L from feed-down | AGREED | ≤ 2026-11-27 | 11 Part C |
| C1 (K1) | K_L sensitivity, MC only, first | DONE 2026-12-28, K_L matters (c1-run) | ≤ 2026-11-27; coded 2026-12-27 (c1-code) | 11 Part C |
| c1-code | method and script of C1: K_L classes, pseudo-data of the SR fit, response of the BBbar tuning (`scripts/16_KL_sensitivity.py`) | IMPLEMENTED 2026-12-27, run and checked 2026-12-28 (c1-run) | 2026-12-27 | 11 Part C |
| c1-size | size and sign of ε: B → K⁰ X −16 ± 5 %, D → K_S X −2 to +8 %, Belle II K⁺νν̄ +30 % | finding | 2026-12-27 | 11 Part C |
| c1-rerun | C1 with the four fake D slopes: shifts of R(D\*) half as big, still above the limit | CHECKED 2026-12-28 | 2026-12-28 | 11 Part C |
| c2-run | first run of the K_L fit to the control regions: +8.4 ± 3.3 %, but the parts of the data disagree, and M²miss was not in the fit | CHECKED 2026-12-28 | 2026-12-28 | 11 Part C |
| c3-provisional | what to do with the K_L result until the new ntuples: no correction, ε = ±10 % as uncertainty | AGREED, user | 2026-12-28 | 11 Part C |
| c2-run2 | second run of the K_L fit, in M²miss × p_D_ℓ: ε = +1.0 ± 4.1 %, both limits passed; shapes only, fake D and true D disagree | CHECKED 2026-12-28 | 2026-12-28 | 11 Part C |
| c2-missm2 | the same fit in M²miss × p_D_ℓ (`--variables missm2`) | IMPLEMENTED 2026-12-28, run and checked (c2-run2) | 2026-12-28 | 11 Part C |
| c2-first | C2 starts with a first try on the present ntuples (control regions and D_M sidebands); the final result comes from the new ntuples | AGREED, user | 2026-12-28 | 11 Part C |
| c2-code | method, limits and script of the first try (`scripts/17_KL_data_fit.py`) | IMPLEMENTED 2026-12-28, run and checked (c2-run) | 2026-12-28 | 11 Part C |
| c2-kshort | reconstructed K_S in the new ntuples, to measure the number of neutral kaons in data | AGREED, user | 2026-12-28 | 11 Part C |
| c1-run | result of C1: the K_L shift is above the agreed limit (R(D\*) up to 1.4, R(D⁺) up to 0.6 of the expected error); C2 is needed | CHECKED 2026-12-28 | 2026-12-28 | 11 Part C |
| c1-limit | what counts as a small K_L effect: the shift below one third of the expected total error, for ε from −20 to +30 % | AGREED (user 2026-12-27) | 2026-12-27 | 11 Part C |
| C2 (K2) | K_L data fit, only if C1 says it matters | AGREED | ≤ 2026-11-27; not started | 11 Part C |
| C3 (K3) | K_L output: global MC correction or systematic | AGREED | ≤ 2026-11-27; not started | 11 Part C |
| C-L1-L4 | limitations of `nMC_K_L`; new K_L ntuple variables only if C1 says K_L matters | STATED / known limitations | ≤ 2026-11-27 | 11 Part C |
| C-carried | inputs carried from Part B: cached D table, D-decay composition, global weights before HAMMER | record | 2026-11-17 to 2026-11-27 | 11 Part C |
| C-L5 | origin of the `nMC_K_L` branch; confirm it is in the ntuples before C1 | DONE, it is there (user 2026-12-26) | 2026-12-26 | 11 Part C |
| C-docs | Part C documentation: split 2026-12-01, merged into PART_C_KL.md | DONE | 2026-12-01, 2026-12-05 | 11 Part C |

## 1. Design of Part B

Design topics 1-7, design-review sections, items I1-I13 (design) and step-B2 points. "≤ 2026-11-27" = recorded in
the old plan (last update 2026-11-27). Q numbers are the analyst's question numbers of each topic.

### design topic 1: What a model and its parameters are (AGREED, ≤ 2026-11-27)
**Context/facts.** Q4. Old tuning used free class weights; the generator multiplies decay-step probabilities; the
ntuple stores daughters of the ancestor B of D and ℓ (STATED). **Options.** (a) class scale factors; (b) smooth
functions, e.g. exp(a·(n − n̄)); (c) event-level properties.
**Decision.** Model = rule from MC truth to a weight with few parameters, tuned in CC-comb + WC-comb, applied in
the SR; factors multiply; global effects (K_L → Part C) corrected globally. **Reason.** Step parameters transfer;
K_L fitted in CC-comb would be absorbed by comb parameters. **Later.** FF, lineshapes global (4.8, 2026-11-27);
scope comb + hadB (M1-d, 11-30), then every BB̄ event in the CRs (M5 addendum, 12-03). **Now in:** BBBAR_MODEL.md,
1.1, 1.3-1.5.

### design topic 2: Why the old parameters misbehave; regularization (discussed, revisit if needed; ≤ 2026-11-27)
**Context/facts.** Q3.2. Old nominal (STATED): `kinematic-2d-plus-roe`, α = 1, ROE tail ≥ 14, `cap_nbody=5`,
`weight_ell_side=True`, no replacement, run1 + run2. Result (e): measured 2.10 ± 0.06, 2-/4-body 0.001 (limit),
3-body 0.69 ± 0.11, 5+-body 0.21 ± 0.04 (corr. −0.77, −0.78); hadB weights did not transfer (STATED). **Options.**
(a) regularize class weights; (b) smooth functions; (c) decay-step parameters with PDG priors.
**Decision.** Diagnosis AGREED: unregularized unfolding (similar-shape classes trade off, limits); the model missed
a distinction (e.g. single vs double charm); not physics. Regularization vs smooth: OPEN. **Reason.** Degenerate
shapes without priors are unidentifiable.
**Later.** Replaced by c + few parameters with priors (B1); one slope a (M2-f, 11-30); 2026-12-04: old objective
counts events twice (M6.1, M6.5). **Now in:** BBBAR_MODEL.md, 1.2, 10; BBBAR_FIT.md, 1.1.

### design topic 3: Priors: role, source of numbers; improving the measured list (AGREED, ≤ 2026-11-27; done in B1)
**Context/facts.** Q3.1, Q2. Old measured list: top ~150 modes compared with PDG by hand (incomplete). **Options.**
(a) extend the list; (b) decay-table parser + automatic PDG matching.
**Decision.** (b): classify every mode (measured / estimated / PYTHIA), per-mode c_k ± σ_k; r_meas, r_SL priors as
yield-weighted combinations. **Reason.** Measured modes are known; floating them makes them shape knobs. **Later.**
Became B1 (11-12 to 11-27); r_meas → per-line c (4.1, 11-24); BBbar_semileptonic → r_SL, r_bg (4.6, 4.7; I5).
**Now in:** DECAY_TABLE_AND_PDG.md, 3-5; BBBAR_MODEL.md, 5.2.

### design topic 4: Where the generator might be wrong; testing; role of CC and WC (AGREED, ≤ 2026-11-27)
**Context/facts.** Q3.3, Q5. Two readings of the old fit (AGREED): PYTHIA unmeasured decays too many, too soft
particles; more double-charm D in data. **Options.** (a) add parameters, fit data; (b) hypothesis → fingerprint →
existing plots.
**Decision.** (b): H1 PYTHIA multiplicity, H2 double-charm rate, H3 cascade leptons; a parameter stays only if it
improves CC-comb, WC-comb and cross-predictions with a sensible value; the rest sets u. **Reason.** Patterns
identify missing physics without tuning on data. **Later.** 2026-12-04 (user): pre-tuning data/MC 0.83-0.86 in
window, falling with MissM2, rising with p_D_l; diagnostics script requested. **Now in:** PART_B_PLAN.md, 5.

### design topic 5: The Fisher matrix for tuning design and cut optimization (AGREED, ≤ 2026-11-27)
**Context/facts.** Q6. Which parameters the data fix and which cut is best, without data: C = F⁻¹ (Asimov).
**Decision.** One tool, two uses: A = model design, cut fixed (B4); B = cut optimization, model fixed (B7).
**Reason.** Same quantity serves both. **Later.** 2026-12-04: old HESSE not a covariance → Asimov closure (1.0000
after M6.6); joint CC-comb + WC-comb (M6.3); 5b Fisher 22 × 22. **Now in:** BBBAR_FIT.md, 12; PART_B_PLAN.md, 6, 9.

### B7 target: what the CC-comb cut is optimized for (AGREED in principle, details PROPOSED; ≤ 2026-11-27)
**Context/facts.** CC-comb replaces Part A's comb placeholder as SR prior. **Options.** Old plan's "option 3"
(Fisher + transfer term); purity alone rejected.
**Decision.** Target = √(gᵀ C g) / B_SR (Fisher, MC Asimov) plus σ_transfer = u × D(CC-comb, SR), u = Δ / D from a
cross-prediction; MC only. **Reason.** CC-comb exists to predict the SR; no data keeps it unbiased.
**Later.** D defined in B2.6 (2026-12-01); 2026-12-05: linear vs quadrature sum OPEN (B7). **Now in:**
PART_B_PLAN.md, 9; BBBAR_FIT.md, 12; BBBAR_MODEL.md, 3.3.

### design topic 6: Order of work (AGREED, ≤ 2026-11-27)
**Context/facts.** Q1. The cut target needs a model and u; the model needs data in a CR: circular. **Options.** (a)
optimize the cut first; (b) pre-tune at baseline CC-comb, optimize, final tuning.
**Decision.** (b): pre-tuning (B6) → cut optimization on MC (B7) → final tuning (B8); one more iteration if B6
fails. **Reason.** Breaks the circle. **Now in:** PART_B_PLAN.md, big picture, 8, 10.

### design topic 7: Validation (AGREED, ≤ 2026-11-27)
**Context/facts.** Q7. WC-tight is the only comb-rich, signal-free data sample in the SR BDT region.
**Decision.** Ladder V1-V5 with criteria fixed beforehand; simplest physical model that passes; non-closure sets u;
blind final check WC-tight (B9); nROE origin first (I11). **Reason.** Fixed criteria avoid tuning the test.
**Later.** 2026-12-02 (B2.9): B9 tests the BDT extrapolation; 2026-12-05: V1-V5 not written anywhere (OPEN, before
B6). **Now in:** PART_B_PLAN.md, section 13.

### design review 1: Goal and use of CC-comb (AGREED / STATED / PROPOSED, ≤ 2026-11-27)
**Context/facts.** STATED: comb + hadB strongly mismodeled; a normsys prior alone is not enough. **Options.** (a)
CC-comb as simultaneous fit channel; (b) data/MC correction in the SR with normsys prior.
**Decision.** AGREED: replace `lgb_comb` by an optimized cut with SR-like comb + hadB composition. PROPOSED: (a) ≡
(b) if correlations kept. **Reason.** Same information either way. **Later.** (b) in practice: CR fit, eigen-NPs
(M5, 12-02/04). **Now in:** PART_B_PLAN.md, 1; BBBAR_FIT.md, 1.1.

### design review 2: Definitions of CC-comb (AGREED, ≤ 2026-11-27)
**Context/facts.** SR has no `combinatorial_prob` cut, so CC-comb is in effect a `sig_prob` sideband.
**Decision.** Target `bkg_combinatorial` + `bkg_hadronicB_secondaryL`; SR reference `lgb_tight`; chain MVA cut →
BCS → D_M window as in SR; disjoint at candidate level. **Reason.** Same chain as SR: like-for-like transfer.
**Later.** Binning = Part A rule (M5 addendum, 12-03); D_M window as column (B2.2). **Now in:** BBBAR_MODEL.md,
2.1, 2.2.

### design review 3: Contamination priors in the CC-comb fit (AGREED ≤ 2026-11-27; superseded 2026-12-03)
**Context/facts.** Widths then: Dℓν, D\*ℓν 5 %; D\*\*ℓν + gap 50 %; Dτν, D\*τν 15 %; D\*\*τν 30 %; fakeL,
fakeTracks 20 %; BBbar_semileptonic 10 % (5 % in first-model proposal).
**Decision.** Priors with these widths, not zero width. **Reason.** Zero width absorbs mismodeled contamination.
**Later.** 2026-12-03 (M5 addendum): SL weighted by the model; fakeD free per region and channel; qq̄ from
off-resonance; fakeL none. **Now in:** BBBAR_FIT.md, 2.5, 2.6.

### design review 4: Inputs and baseline (STATED / PROPOSED, ≤ 2026-11-27; baseline superseded 2026-12-01)
**Context/facts.** STATED: run1 ≈ 365/fb, run2 ≈ 125/fb; MC 4 × data. Old baseline `lgb_comb` + `common_cut` (1.855
< D_M < 1.885, fakeD_prob < 0.1, sig_prob < 0.1), then BCS; nominal settings, result in design topic 2.
**Decision.** Baseline (STATED) as above; PROPOSED: optimize on run2 MC scaled to 490/fb, HESSE check (I8).
**Later.** 2026-12-01 (user, B2.3): `lgb_comb` → BCS, no `common_cut`; 12-04: old HESSE no covariance, deviance 713
= 451 + 262. **Now in:** BBBAR_FIT.md, 1.1; BBBAR_MODEL.md, 1.2, 10.

### design review 5: The wrong-charge sample (AGREED in principle, ≤ 2026-11-27)
**Context/facts.** WC: essentially no signal; CC comb reaches WC only via mixing (χ_d ≈ 0.19); WC ℓ side mostly SL
(75 % in WC-comb).
**Decision.** Roles: cross-prediction test, size u, constrain in joint CC-comb + WC-comb fit; WC-tight blind check
after freezing (B9). **Reason.** A model that works in one mix only fits the sample. **Later.** Joint fit default
(M6.3, 12-04). **Now in:** BBBAR_MODEL.md, 2.5; PART_B_PLAN.md, 2, 13.

### design review 6: First-model parameter proposal (PROPOSED ≤ 2026-11-27; fixed by B1 pieces 3-4, M2)
**Context/facts.** Superseded values: r_meas → per-line c (4.1); r_broad+gap "1.0 ± 0.86 lognormal" → σ_ln = ln
1.86; R = 5.850 / 7.189 → 5.8504 / 7.1885; w_D₁ 1.073 / 0.891 ± 0.046 / 0.076 → 1.07311 / 0.89075, σ(w₃) 0.069, now
k_d1 0 ± 1.
**Decision.** As now in the model (B1 points 3.x, 4.x, M2-x). **Later.** Renamed r_broad+gap → r_bg, w_D₁ → k_d1
(2026-12-05). **Now in:** BBBAR_MODEL.md, 6, "Parameters at a glance".

### design review 12: Reasoning behind the main choices (AGREED, ≤ 2026-11-27)
**Context/facts.** Old plan's one-line reasons (1)-(9). **Decision.** Kept under: (1), (2) B7 target; (3) design
review 3; (4) design review 5; (5), (9) design topic 1; (6) design topic 2; (7) design topic 3, 4.1-B (b3); (8)
design topic 4. **Now in:** BBBAR_FIT.md, 1.1; BBBAR_MODEL.md, 1.1-1.2.

### I1: Which BDT-sideband definition is current (DECIDED, ≤ 2026-11-27 to 2026-12-01)
**Context/facts.** Trees: `lgb_comb` + `common_cut`; ANALYSIS_CONTEXT / August slides: `combinatorial_prob>0.6,
sig_prob<0.1, fakeD_prob<0.1, continuum_prob<0.4`. **Options.** (a) trees; (b) slides; (c) `lgb_comb` → BCS only.
**Decision.** (c), user 2026-12-01; later tuned B7 cut → BCS; D_M window → `dm_region`. **Reason.** Columns, not
cuts (B2.2); region redefined at B7 anyway. **Later.** `common_cut` only in `Old_scripts/` since M6 (2026-12-04);
ANALYSIS_CONTEXT.md still to update. **Now in:** BBBAR_MODEL.md, sections 2.2, 2.3; PART_B_PLAN.md, section 15.

### I2: Old fakeD scale factors (AGREED, user 2026-11-30; DONE 2026-12-04)
**Context/facts.** Old script hard-coded fakeD × 0.87 (run1) / 1.0 (run2), from an older SR cut (also M1-fakeD).
**Decision.** User: obsolete; re-measure with tuned SR cut, runs alike. **Reason.** Stale, run-asymmetric.
**Later.** 2026-12-03: fakeD free per region and channel; removed 2026-12-04. **Now in:** BBBAR_FIT.md, 1.1, 2.5.

### I3: Do single and double charm share one slope a? (OPEN, ≤ 2026-11-27)
**Context/facts.** H1 and H2 act on different classes. **Options.** (a) one a; (b) separate a.
**Decision.** One a to start (M2-f, 2026-11-30); B4 Fisher run decides. **Reason.** Fewest parameters until data
separate them. **Now in:** BBBAR_MODEL.md, sections 6.7, 10.

### I4: Which parameters the data can determine (OPEN, ≤ 2026-11-27)
**Context/facts.** Free, prior, merged or fixed per parameter. **Decision.** B4 Fisher run (Use A) decides.
**Later.** 2026-12-04: Use A from 5b Fisher matrix; open: r_SL, r_bg, ε prior or free; comb FF size. **Now in:**
PART_B_PLAN.md, 6; BBBAR_MODEL.md, 10.

### I5: BBbar_semileptonic prior (AGREED in design topic 3; replaced 2026-11-26/27)
**Context/facts.** Fixed at 1 in the old tuning; proposed width 10 % (5 %). **Options.** (a) width by hand; (b)
yield-weighted combination of c. **Decision.** (b). **Reason.** Derived, not chosen.
**Later.** 4.6, 4.7: r_SL 1.00 ± 0.05, r_broad+gap lognormal ×1.86 at 1σ. **Now in:** BBBAR_MODEL.md, 6.9, 6.10.

### I6: Cut directions; band next to the SR (PROPOSED, ≤ 2026-11-27; user 2026-12-01)
**Context/facts.** Which BDT outputs the B7 cut may use. **Decision.** `sig_prob <`, `fakeD_prob <`,
`continuum_prob <`, `combinatorial_prob >`; user 2026-12-01: one band only, from `sig_bin` (not several).
**Reason.** Statistics drop with each slice. **Now in:** PART_B_PLAN.md, 9; BBBAR_MODEL.md, 2.2.

### I7: Priors as nuisances; Optuna then Minuit; BB-lite (PROPOSED ≤ 2026-11-27; superseded in part 2026-12-03/04)
**Context/facts.** MC = 4 × data: MC term adds ~25 % to each bin variance. **Decision (proposed).** One θ_k per
constrained component; Optuna, then Minuit; HESSE block = SR prior; BB-lite one γ per bin. **Reason.**
Contaminations otherwise absorbed; MC stats matter.
**Later.** BB-lite DONE (12-03); normsys linear (pyhf check at B10); Optuna dropped (M6.2, 12-04); SR prior = M5
eigen-NPs. **Now in:** BBBAR_FIT.md, 2.5, 3.

### I8: Optimization statistics; HESSE check with the trees' exact chain (PROPOSED, ≤ 2026-11-27)
**Decision (proposed).** Optimize on run2 MC (≈ 500/fb) scaled to 490/fb; HESSE check with `lgb_comb` → BCS →
`common_cut`. **Reason.** Independent MC; like-for-like check. **Later.** HESSE part moot (2026-12-01/04); replaced
by Asimov closure. **Now in:** PART_B_PLAN.md, 9.

### I9: WC-comb cut and BCS (PROPOSED, ≤ 2026-11-27)
**Decision (proposed).** WC-comb gets the CC-comb cut and its own BCS. **Reason.** Same BDT region, other charge.
**Later.** M6 (2026-12-04) applies `lgb_comb` → BCS to WC trees. **Now in:** PART_B_PLAN.md, 9; BBBAR_MODEL.md,
2.2.

### I10: Fit models and tuning variables (AGREED, ≤ 2026-11-27)
**Options.** `kinematic-2d`, `kinematic-2d-plus-roe`, `missm2-roe-2d`; SR fit variables or others.
**Decision.** Keep all three; tuning variables need not be SR fit variables; p\*_D, p\*_ℓ separately are
candidates. **Reason.** H1/H3 fingerprints need them separately. **Later.** 2026-12-04: `kinematic-2d` default;
`-plus-roe` study only (events enter twice). **Now in:** BBBAR_FIT.md, 2.2.

### I11: Origin of the nROE mismatch first (AGREED, ≤ 2026-11-27; part of validation)
**Context/facts.** The ROE term pulls the old fit (deviance 262 for 15 nROE bins).
**Decision.** Find the origin first: off-resonance data (detector, beam background); a Dℓν-rich region adds one
generic B. **Reason.** Otherwise the model absorbs a detector or global effect. **Now in:** PART_B_PLAN.md, section
5.

### I12: File layout (AGREED in principle, ≤ 2026-11-27)
**Decision.** One model and code base; notebook 8 (MC, CC-comb definition), tuning script (data), validation
(notebook 9); shared model in `utilities.py`. **Reason.** Steps run separately, share one model.
**Later.** Model lives in `scripts/tools/` (piece 5); notebooks 8 and 9 do not exist (2026-12-05). **Now in:**
PART_B_PLAN.md, section 15.

### I13: Variables that may be needed later (record, ≤ 2026-11-27)
**Context/facts.** Next reprocessing: 10 daughter slots (7 in 3.5-6.5 % of comb), signed ancestor-B PDG (flavor
unknown 0.3-1.9 %), tag-side daughters, four-vectors, HAMMER inputs. **Decision.** Request all together.
**Reason.** Reprocessing is the expensive part. **Now in:** BBBAR_MODEL.md, 7; NEXT_REPROCESSING.md.

### B2.1: Region names (AGREED, DONE 2026-12-01)
**Context/facts.** "CR" alone ambiguous (user). **Options.** "sideband" vs "comb" naming.
**Decision.** SR (CC, `lgb_tight`), CC-comb (CC, `lgb_comb`), WC-tight (WC, `lgb_tight`), WC-comb (WC, `lgb_comb`).
**Reason.** "comb", because D_M sidebands live in the same tables. **Later.** Implemented in code, tables (former
`_combCR`, `_wc_combCR`), notebooks, docs. **Now in:** BBBAR_MODEL.md, 2.2.

### B2.2: Columns instead of cuts (AGREED, DONE 2026-12-01)
**Context/facts.** Cutting the D_M sidebands away loses information (user).
**Decision.** Keep such information as columns (rule for future steps): `dm_region` (window 1.855-1.885, sideband <
1.85 or > 1.9, gap) and `sig_bin` (< 0.1, 0.1-0.3, ≥ 0.3). **Reason.** As context.
**Later.** Implemented 2026-12-01; 'gap' never filled (B2.9). **Now in:** BBBAR_MODEL.md, 2.4; PART_B_PLAN.md, 2.

### B2.3: Tuning region and the selection chain (DECIDED, user 2026-12-01; notebooks DONE; script DONE 2026-12-04)
**Context/facts.** Records said comb trees were "`lgb_comb`, then BCS", but no BCS was applied; trees regenerated
without BCS.
**Decision.** User: tuning region `lgb_comb` → BCS (later tuned cut → BCS); `common_cut` dropped; all sample tables
cut → BCS; SR tables `lgb_tight` → BCS. **Reason.** Same chain everywhere. **Later.** 2026-12-04
`bbbar_io.load_region` (M6). **Now in:** BBBAR_MODEL.md, 2.2, 2.4; BBBAR_FIT.md, 2.7.

### B2.4: WC-tight (AGREED 2026-12-01; MC exported 2026-12-02)
**Context/facts.** WC-tight MC composition listed under B2, but WC-tight is also the blind check of B9.
**Decision.** MC composition used like other regions; data not looked at before B9. **Reason.** Composition needs
MC only; blindness protects the check. **Later.** 2026-12-04 (user): a CR, not tuned, only validates; 2026-12-05
(user, AGREED): data blind until B9, then unblinded like any other control region. **Now in:** PART_B_PLAN.md, 2,
11; BBBAR_MODEL.md, 1.3, 2.2.

### B2.5: e and μ (AGREED 2026-12-01)
**Context/facts.** D(e, μ) 9.2-11.8 %; ℓ-side r_SL e/μ 23.0/43.7 % (CC-comb); hadB 18.1 % (e) vs 10.9 % (μ); run1
vs run2 D = 1.1-3.1 %. **Decision.** Every B2 output per lepton channel (not summed); runs summed. **Reason.**
Channels differ strongly. **Later.** Tuning joint e + μ (M6.3). **Now in:** BBBAR_MODEL.md, 3.5.

### B2.6: The distance D (AGREED 2026-12-01; D_M window since 2026-12-02)
**Context/facts.** D summarizes composition differences the model does not follow; u × D enters the SR uncertainty.
D(CC-comb, SR): group 3.05 %, class 2.33 %. **Options.** group vs class; one B vs both; raw vs with c; renormalized
or not.
**Decision.** Finest class, both B of comb, nominal c, D_M window, not renormalized; sets `all`, `no_N1N2`,
`no_model` (choice at B6). **Reason.** Finest classes hide nothing. **Later.** 2026-12-02: 7.07 / 2.31 / 1.65 %
(B2.9). **Now in:** BBBAR_MODEL.md, 3.3.

### B2.7: Band next to the SR (AGREED 2026-12-01)
**Context/facts.** BDT probabilities sum to 1: `combinatorial_prob > 0.5` forces `sig_prob < 0.5`; reaching the SR
edge (0.52) needs a looser comb cut. **Options.** several slices vs one band.
**Decision.** One band, merging coarse `sig_bin` bins; touching the SR is a B7 question. **Reason.** Statistics
drop with each slice. **Now in:** BBBAR_MODEL.md, section 2.2; PART_B_PLAN.md, section 9.

### B2.8: What still needs the ntuples (re-export DONE 2026-12-02; rest PROPOSED)
**Decision.** Re-export of 16 tables (4 regions × 2 channels × 2 runs) with `dm_region`, `sig_bin`: DONE (user,
2026-12-02). PROPOSED: joint comb table (D-side × ℓ-side class) and p\*_ℓ / p\*_D per class; statistical errors of
D need Σw² per mode (not stored). **Now in:** BBBAR_MODEL.md, section 10; PART_B_PLAN.md, section 4.

### B2.9: Rerun on the re-exported tables (DONE 2026-12-02)
**Context/facts.** Yields unchanged except run1_e_CC-comb (comb −1.25 %, hadB −1.10 %); none in the gap. D(SR,
CC-comb) 7.12/2.33/1.67 → 7.07/2.31/1.65 %; WC-tight: D 4.2 % to WC-comb, 19.7 % to SR.
**Decision.** User (2026-12-02): not abnormal; rule: read the reconstruction script and notebooks before calling a
file abnormal. WC-tight tests the BDT extrapolation `lgb_comb` → `lgb_tight`, not SR composition. **Now in:**
BBBAR_MODEL.md, 2.4, 3.3-3.5; rule in NEXT_SESSION.md.

## 2. Decay file parsing (piece 1)

Step B1, piece 1: decay-file parser, generator classification (exclusive vs PYTHIA), PDG-match scouting, sample
tables. Ids 1.1-1.23 are those of the piece-1 point table; 1.F1-1.F3 are dated scouting findings.

### 1.1: Parser input: decay-mode tables from the samples (DONE, 2026-11-12)
**Context/facts.** B1 needs, per sample, the stored first-generation BB̄ B decays in testable form.
**Decision.** Six tables per sample (comb {charged, neutral} × {D, ℓ side}, hadB {charged, neutral}). **Reason.**
comb has two B decays per candidate, hadB one. **Later.** One tagged file per sample (1.20); 2026-12-01 the six
files dropped, tests read `bbbar_modes_run1_e_CC-comb.csv`. **Now in:** DECAY_TABLE_AND_PDG.md, 3.3.

### 1.2: Signed or absolute PDG codes (DONE, 2026-11-12)
**Context/facts.** Key of a mode. `abs()` merges B⁺ → D⁻π⁺π⁺ with B⁺ → D⁺π⁻π⁺ and loses the B flavor needed to pick
the decay-file block. **Options.** (a) absolute codes (merges different decays, ruled out); (b) signed codes.
**Decision.** (b) signed PDG codes. **Reason.** as above. **Now in:** DECAY_TABLE_AND_PDG.md, section 3.3.

### 1.3: Which daughter order identifies a mode (DONE, 2026-11-12)
**Context/facts.** One final state can appear in several stored orders; raw order carries generator information.
**Options.** (a) raw order as key (splits modes); (b) canonical order as key, raw order kept.
**Decision.** (b) (sorted by |PDG|, particle first, empty slots last). **Reason.** Canonical identifies the mode;
raw order needed for the generator cross-check (1.4, 1.9). **Now in:** DECAY_TABLE_AND_PDG.md, 3.3.

### 1.4: Daughter order as a PYTHIA tag (STATED, superseded, 2026-11-12)
**Context/facts.** STATED: EvtGen writes the `.dec` order, PYTHIA does not; up to 52 % of comb neutral D-side
candidates are in modes with > 1 order. **Options.** (a) order as tag (lower bound on PYTHIA); (b) mode lookup
(1.9).
**Decision.** First (a) (STATED), superseded 2026-11-12 by (b). **Reason.** Exclusive and PYTHIA final states are
disjoint; order only a cross-check. **Now in:** DECAY_TABLE_AND_PDG.md, 3.1.

### 1.5: First findings in the run1 e CC-comb tables (DONE, 2026-11-12)
**Context/facts.** 4,479-15,831 distinct modes per comb table; top 150 cover only 45-66 % of comb (79-80 % hadB);
FSR photons on 16-21 % of ℓ side; 7th slot filled for 4-7 % of comb. **Options.** (a) hand-made list (coverage too
low); (b) automatic classification.
**Decision.** (b) (step B1); strip photons, keep a radiative flag; request more daughter slots. **Reason.**
Coverage; a hidden 8th daughter could be a 2nd charm. **Later.** 2026-12-02 re-export ~1.2 % fewer candidates (no
BCS in trees). **Now in:** DECAY_TABLE_AND_PDG.md, 3.3; NEXT_REPROCESSING.md.

### 1.6: Is the decay file the one of the production? (STATED, 2026-11-12)
**Context/facts.** `DECAY_BELLE2_rel08.DEC` is byte-identical to basf2 -08-00-10 and -08-03-00; STATED: MC16rd used
-08-00-08, -08-00-10, -08-01-10, -08-03-00; externals version unknown.
**Decision.** Use this file; release differences negligible; externals not traced (user, STATED). **Reason.** Byte
identity with two of four releases. **Now in:** DECAY_TABLE_AND_PDG.md, 2.1, 13.

### 1.7: Structure of the decay file (DONE, 2026-11-12)
**Context/facts.** B0/anti-B0: 1381 lines, 20 PYTHIA (48.3 % BF); B±: 1181, 16 PYTHIA (43.3 %); conjugate blocks
differ in 34 neutral, 18 charged final states. **Options.** (a) parse one block and conjugate; (b) all four as
written.
**Decision.** (b); alias lines (K*S, K*L, K*0T) summed into one final state. **Reason.** The asymmetries.
**Now in:** DECAY_TABLE_AND_PDG.md, 2.2.

### 1.8: Name → PDG map (DONE, 2026-11-12)
**Context/facts.** The `particle` package fails on 17 EvtGen names (D'_1±, D(2S), Xu, ...) and mis-codes f'_0.
**Options.** (a) `particle`; (b) basf2 `evt.pdl`. **Decision.** (b), committed as `Samples/dec/evt_rel08.pdl`
(STATED: release-08 list). **Reason.** It is the list EvtGen used. **Now in:** DECAY_TABLE_AND_PDG.md, 2.1.

### 1.9: Exclusive vs PYTHIA (DONE, 2026-11-12; source check 2026-11-18)
**Context/facts.** Without trailing photons a decay matches an exclusive line in its order, or none (8 exceptions
in ~390,000): patch `evtgen-02-00-01-avoid-double-counting` (PYTHIA redecays if its daughter set equals a listed
line, zero-BF included), confirmed in belle2/externals 2026-11-18. All SL decays exclusive. **Options.** (a) order
as tag (1.4); (b) lookup of (B charge, daughter set).
**Decision.** (b); order a cross-check; PYTHIA treated by class. **Reason.** Disjoint. **Now in:**
DECAY_TABLE_AND_PDG.md, 3.1; shares BBBAR_MODEL.md, 3.

### 1.10: Photons among the daughters (DONE, 2026-11-12)
**Context/facts.** PHOTOS adds FSR photons, always last in stored order; genuine photon lines exist (K*γ, Xsdγ).
**Options.** (a) strip all photons first (reads ηK⁰γ as ηK⁰, wrong); (b) match full list, then strip trailing ones.
**Decision.** (b); K*γ + FSR stays K*γ. **Reason.** as in Options. **Now in:** DECAY_TABLE_AND_PDG.md, section 3.2.

### 1.11: 7 daughter slots: truncation (DONE, 2026-11-12)
**Context/facts.** 7 filled slots is not truncation (484 exclusive + photons); 7 non-photon daughters (3.5-6.5 % of
comb) are PYTHIA with unknown multiplicity and charm count.
**Decision.** List states complete / full / truncated (charge inconsistent); charm count, multiplicity lower bounds
in the last two; 10 slots requested. **Reason.** A hidden 8th daughter could be a 2nd charm. **Now in:**
DECAY_TABLE_AND_PDG.md, 3.2.

### 1.12: B flavor of a neutral B (DONE, 2026-11-12)
**Context/facts.** Ancestor-B flavor not stored; unrecoverable for 0.3-1.9 % of neutral candidates; class does not
depend on it, BF_MC does (34 final states).
**Decision.** Flavor from charge or the only matching block/order; else unknown, BF_MC = mean of blocks; signed
code requested. **Reason.** Small, class unaffected. **Now in:** DECAY_TABLE_AND_PDG.md, 3.2.

### 1.13: Can decay-file comments define "measured"? (DONE, 2026-11-12)
**Context/facts.** ~85 % of exclusive lines carry no marker; inline `Gamma_N` stale (0 of 42 correct); some `#$
BF(...)` point to the wrong particle. **Decision.** "Measured" comes from the PDG match (piece 2), not comments.
**Reason.** Comments unreliable. **Now in:** DECAY_TABLE_AND_PDG.md, 2.2.

### 1.14: Scouting of the PDG match (DONE, input to piece 2, 2026-11-12)
**Context/facts.** Exclusive lines (B0 / B+): PDG measurement 34.1 / 38.5 %, product only 5.8 / 7.0 %, limit only
1.0 / 0.3 %, no entry 10.4 / 10.6 %. Line by line fails: J/ψK⁺π⁻ naive c = 3.8, 0.87 with the K* lines.
**Options.** (a) line by line; (b) per PDG final state, summing feeding lines.
**Decision.** (b). **Reason.** PDG values include resonances listed separately. **Later.** Piece 2 (2026-11-17)
replaced the prototype classes. **Now in:** DECAY_TABLE_AND_PDG.md, 4, 4.1.

### 1.F1: Scouting finding: D_s0*(2317) lines carry the D_s* BFs (finding, 2026-11-12)
**Context/facts.** B → D(*)D_s0*(2317) lines carry the D_s* BFs, 7-19 × the PDG product (review wrongly said 7-12);
2-8 % of candidates; old `PDG_CORRECTIONS` fixed four modes without uncertainty. **Decision.** Piece 2, point D2
(product c, 20 % extra). **Now in:** DECAY_TABLE_AND_PDG.md, 5.2.

### 1.F2: Scouting finding: broad D** ℓν above PDG (finding, 2026-11-12)
**Context/facts.** Broad D** ℓν (D_0*, D'_1) are 40-65 % above the PDG products; narrow (D₁, D₂*) agree.
**Decision.** Taken up in points 4.6 / 4.7 (override to HFLAV 2023).
**Now in:** current rates BBBAR_MODEL.md, section 5.3; DECAY_TABLE_AND_PDG.md, section 7.1.

### 1.F3: Scouting finding: width of the old r_meas prior (finding, 2026-11-12)
**Context/facts.** One r_meas, "~15 %" prior; yield-weighted width 3-4 % if modes uncorrelated, 14-19 % if fully
correlated. **Later.** Replaced by per-line c (4.1, 4.2, 2026-11-24/25). **Now in:** BBBAR_MODEL.md, 5.2;
BBBAR_FIT.md, 8.

### 1.15: Parser and classifier code (DONE, 2026-11-12)
**Context/facts.** `scripts/tools/decay_table.py`; scouting numbers reproduced by an independent script.
**Decision.** Separate module, merged once B1 is complete (piece 5). **Reason.** Develop and test apart.
**Now in:** DECAY_TABLE_AND_PDG.md, 11.

### 1.16: Classification rules (DONE, 2026-11-12)
**Context/facts.** Set listed but order not: 8 candidates (PYTHIA of the flavor whose block lacks the line).
**Decision.** Exclusive = set listed for an allowed flavor; else PYTHIA; Xu/Xsd/Xsu exclusive, flagged, no charm.
**Reason.** 1.9. **Now in:** DECAY_TABLE_AND_PDG.md, 3.2.

### 1.17: Self-check on every sample (DONE, 2026-11-12)
**Context/facts.** `validation_report` is blind to missing/extra hadronic lines with ≥ 3 daughters and to BF
differences. **Decision.** Run it on every classified sample; warn on failure. **Reason.** File identity not fully
checkable (1.6). **Now in:** DECAY_TABLE_AND_PDG.md, 3.2.

### 1.18: Flavor-ambiguous modes with different BFs in the two blocks (DONE (flagged), 2026-11-12)
**Context/facts.** J/ψK*⁰ and 12 other neutral final states reachable from both flavors with different BF_MC.
**Decision.** Flag `bf_blocks_differ`; piece 2 combines them per physical mode. **Reason.** A c needs one BF.
**Later.** In c only 6 differ. **Now in:** DECAY_TABLE_AND_PDG.md, 3.2; BBBAR_MODEL.md, 4.2.

### 1.19: Tests and independent review (DONE, 2026-11-12)
**Context/facts.** Independent second implementation agreed on all 88,605 rows of the six tables and all 363
blocks. **Decision.** Accepted; robustness points implemented. **Later.** 2026-12-01: tests read
`bbbar_modes_run1_e_CC-comb.csv`. **Now in:** DECAY_TABLE_AND_PDG.md, 11.

### 1.20: One tagged table per sample; the twelve tables (DONE, 2026-11-12 / 2026-11-13)
**Context/facts.** `export_bbbar_decay_mode_tables` writes `bbbar_modes_<tag>.csv`; twelve files {run1, run2} × {e,
μ} × {CC-comb, WC-comb, SR}. **Decision.** As above. **Reason.** Input of composition, piece 2, model code.
**Later.** 2026-12-02: 16 files with `dm_region`, `sig_bin`, WC-tight MC; only run1_e_CC-comb changed. **Now in:**
DECAY_TABLE_AND_PDG.md, 3.3; BBBAR_MODEL.md, 2.4.

### 1.21: Composition by generator and PDG class, first look (DONE (first look), superseded, 2026-11-13)
**Context/facts.** SR: PYTHIA 56 % of comb D side, 22 % of hadB; "no PDG entry" 14-32 %; 147 modes cover 95 % of
the measured hadronic yield. **Decision.** PYTHIA and "no entry" are what pieces 3-4 model. **Later.** Superseded
2026-12-01 by model-class share tables (B2.4). **Now in:** BBBAR_MODEL.md, 3.

### 1.23: Still missing sample tables (OPEN at piece 1, 2026-11-13; updated 2026-12-01/02)
**Context/facts.** B2 needs the CC-comb band next to the SR and WC-tight (data blind until B9, then unblinded like
the other control regions, user 2026-12-05). **Decision.** Export WC-tight MC like the others (2026-12-01); band
later. **Later.** 2026-12-02 re-export, 16 files; band = B2.7. **Now in:** BBBAR_MODEL.md, 2.2, 2.4.

## 3. PDG comparison and per-line c (piece 2)

Step B1, piece 2: c = BF_PDG/BF_MC per decay-file line. Ids M1-M4, D1, I1, P1 here carry "piece 2" (they clash with
other ids). E-numbers = entries of `Samples/dec/pdg_exceptions.json`; G1-G7 = case groups; R1-R4 = reviews. Plain
numbers are lines of `Samples/dec/DECAY_BELLE2_rel08.DEC`; S042.\* = B⁰, S041.\* = B⁺ PDG entries.

### B1-P2-plan: design of piece 2 (PROPOSED 2026-11-13, implemented 2026-11-16/17)
**Context/facts.** Every exclusive line needs c = BF_PDG/BF_MC with σ_c; line-by-line matching fails for multi-body
states (J/ψK⁺π⁻ naive c = 3.8, 0.87 with the K\* lines).
**Decision.** Cache all B⁰/B⁺ PDG BFs in one JSON; compare per PDG node; automatic matching plus a hand-checked
override file; conventions (2 per K_S, ℓ = e, μ correlated, asymmetric errors → mean). **Reason.** Multi-body
states cannot be matched line by line. **Later.** "Nodes first" reversed by M1; remainder → G3/G4; flavor blocks →
`cp_transfer` (G6). **Now in:** DECAY_TABLE_AND_PDG.md, 4, 4.1-4.5.

### E1-E23: the exceptions register of piece 2 (DONE, 2026-11-16 to 2026-11-19)
**Context/facts.** Every hand decision of piece 2 is an exceptions-file entry with a one-line reason. Size 28
(11-17) → 57 (P2-P5) → 75 (P6) → 79 (P7) → 99 (3.4) → 100 (4.5) → 134 (4.6) → 166 (4.7, 11-26). E1/E2 rewrite
misprinted D₂\*⁻/D₀\*⁻ texts (c 1.39 ± 0.09, 0.27 ± 0.03); E3 a charge.
**Decision.** Each entry as decided in its point (E4/E5 D3, E6, E7/E8 M2/M2b, E9 D1, E10 D2, E11 I1, E12 G3,
E13/E14 P1, E15/E16 G6, E17/E18 P2, E19 P3, E20 P4, E21 P5, E22 P6, E23 P7). **Later.** E7, E8 removed 2026-11-26.
**Now in:** DECAY_TABLE_AND_PDG.md, 6.1, 6.2.

### piece-2 M3: which c may become weights (superseded, 2026-11-16)
**Decision.** AGREED in principle (2026-11-16): exact, product and unflagged node c are weight candidates; flagged
modes c = 1 with wider prior. **Reason.** Do not weight with numbers resting on PDG inconsistencies. **Later.** 4.1
(2026-11-24): every c a nominal weight, unmeasured 1 ± 1, σ via toys. **Now in:** BBBAR_MODEL.md, 5.2, 4.3.

### D3 (E4, E5): B⁰ → D\*⁺D⁻ and D\*⁻D⁺ (DONE, 2026-11-16)
**Context/facts.** Lines 613, 614 (0.0305 % each); S042.155 (6.12 ± 1.53)·10⁻⁴ and S042.511 "D±D\*∓" (6.14 ±
0.58)·10⁻⁴ both equal the sum (Belle 2012). **Options.** (a) literal (c = 2.0); (b) both entries as the sum.
**Decision.** (b) (user, 2026-11-16): c = 1.01 ± 0.10 from S042.511 (E4); S042.155 excluded (E5, 2.6 × less
precise). **Later.** Now 1.007 ± 0.095. **Now in:** DECAY_TABLE_AND_PDG.md, 6.2.

### piece-2 M1: Order of the sources of c (product before total) (DONE, 2026-11-17)
**Context/facts.** B⁰ c product-first vs total-first: D₁ℓν 0.96 vs 0.74, D′₁ℓν 0.93 vs 0.74, D₂\*ℓν 0.84 vs 0.74.
**Options.** (a) total first; (b) product first.
**Decision.** (b), and (user, 2026-11-17, "like with like"): a multi-body total never gives c to a single resonance
line; such a line without own entry is `unmeasured` (1 ± 1). **Reason.** Products are more specific; settles D′₁ρ⁺
c = 17, D′₁π⁺ c = 79. **Later.** D\*\*ℓν now HFLAV (4.6): 368 0.832, 370 0.643, 371 0.853. **Now in:**
DECAY_TABLE_AND_PDG.md, 4.3, 7.1.

### piece-2 M1, implementation (record 2a): the rule as coded (DONE, 2026-11-17)
**Context/facts.** A total gives c only to its direct line (remainder; lines with c enter c ± σ, without 1 ± 1,
above own limit limit/2 ± limit/2); 131 final states changed (85 → unmeasured, 20 → limit), ≤ 0.8 % of yield moves
class. **Decision.** As above; two consequences confirmed by the user (next entries). **Later.** Extended by G3/G4.
**Now in:** DECAY_TABLE_AND_PDG.md, 4.3, 4.4.

### piece-2 M1, consequence 1: a direct line with an unusable remainder (superseded, 2026-11-17)
**Context/facts.** Remainder negative or > 100 % uncertain for 20 final states (largest 4216, 2.4 %); scaling the
direct line alone has no meaningful error (user, 4108). **Options.** (a) common scaling; (b) no c.
**Decision.** (b): `unmeasured` + `remainder_unstable` (user, 11-17). **Later.** Superseded the same day by G3/G4
(4216 now 0.427 ± 0.481). **Now in:** DECAY_TABLE_AND_PDG.md, 4.4, 10.3.

### piece-2 M1, consequence 2: totals are not forced to close (DONE, 2026-11-17)
**Context/facts.** With c = 1 on unmeasured lines sums miss totals: S042.311 −3.5σ, S042.312 +5.2σ, S041.418 −1.6σ,
S041.419 +3.9σ. **Decision.** No forced closure; flag `node_not_closed` (|pull| > 3) (user, 11-17). **Reason.**
Closure would hide PDG inconsistencies. **Later.** Now −9.4σ / −9.9σ (S042.311 / S041.418, 4.7 masking), −1.5σ,
−0.1σ. **Now in:** DECAY_TABLE_AND_PDG.md, 4.6, 7.3.

### piece-2 M2 (= G2): non-resonant D(\*)πℓν lines (superseded, 2026-11-17; replaced 2026-11-26)
**Context/facts.** Goity-Roberts lines (0.092 % B⁰, 0.100 % B⁺ each); subtraction of D\*\* from PDG totals fails
(D̄⁰π⁻ℓν non-resonant c = 2.45). **Options.** (1) not measured (c = 1, wide prior); (2) keep subtraction.
**Decision.** (1), "AGREED for now" (user, 2026-11-17), `force_class` (E7). **Reason.** D\*\* and non-resonant must
not be mixed (user). **Later.** 4.7 (2026-11-26): masked (c = 0), only via ν_nonres; E7 removed. **Now in:**
DECAY_TABLE_AND_PDG.md, 7.3; BBBAR_MODEL.md, 5.3, 6.11.

### piece-2 M2b: B⁰ D₀\*⁻ℓν by isospin (superseded, 2026-11-17; replaced 2026-11-26)
**Context/facts.** File 0.241 % vs PDG B⁰ limit 0.044 %; B⁺ c = 0.35 ± 0.21. **Options.** (a) isospin from B⁺; (b)
c = 1, wide; (c) scale to the limit.
**Decision.** (a) (user, 2026-11-17), E8 (B⁰ stays 0.8σ above the limit). **Reason.** PDG isospin-consistent (2b-check).
**Later.** 2c: c = 0.346; 4.6 (11-26) HFLAV override, E8 removed: 369 0.221 ± 0.276. **Now in:**
DECAY_TABLE_AND_PDG.md, 7.1.

### piece-2 M4: no cached D-decay PDG table (AGREED, 2026-11-17; check still to do)
**Context/facts.** Truth = the B's direct daughters; D chain BFs are common factors (cancel in R(D)); D → K_L X
matters for Part C. **Options.** (a) D table now; (b) short chain-BF check; D table for Part C.
**Decision.** (b) (user, 2026-11-17). **Reason.** No effect on B-level c. **Later.** Check still open (2026-12-05);
D₁ chain by `sub_decay` (4.5). **Now in:** DECAY_TABLE_AND_PDG.md, 2.4, 13.

### 2b-check: isospin-pair check of the B⁰ and B⁺ lines (finding, 2026-11-17)
**Context/facts.** Expected B⁺/B⁰ = τ ratio 1.076; 53 pairs with both c: χ² = 62 / 53, none beyond 2.5σ; decay
file: 53 pairs > 10 % off. **Decision.** PDG consistent with isospin: supports it for D₀\*ℓν. **Later.** Rerun
2026-12-05: χ² 46.5 / 45. **Now in:** DECAY_TABLE_AND_PDG.md, 5.5, 10.2.

### 2b-transfer: candidates for an isospin transfer (finding, 2026-11-17)
**Context/facts.** ψ(3770)K⁰ (592-594, 0.8 %; partner 4162 exact), D⁺D⁻K⁺ (4216, 2.4 %), others < 0.01 %.
**Decision.** Transfer only ψ(3770)K⁰ (I1). **Reason.** Only one with visible share and an exact partner.
**Later.** 4216, 658 from own totals (G5/P1). **Now in:** DECAY_TABLE_AND_PDG.md, 5.5.

### I1 (piece 2): B⁰ → ψ(3770)K⁰ by isospin (E11) (DONE, 2026-11-17; value superseded by G5/P1)
**Context/facts.** 592-594 had only product limits, file above them; partner 4162 0.89 ± 0.23. **Options.** limit c
= 1 vs isospin. **Decision.** Isospin, E11: c = 0.84 ± 0.21 (2026-11-17); `above_limit` kept. **Reason.** Visible
share, exact partner (2b-transfer). **Later.** After P+: 592 0.503 ± 0.349. **Now in:** DECAY_TABLE_AND_PDG.md, 5.5, 6.4.

### 2c: new exception actions `direct_line`, `extra_uncertainty`, `isospin` with lifetime ratio (DONE, 2026-11-17)
**Context/facts.** D1, D2, I1 not expressible; `isospin` transfers the corrected BF × 1.076 (D₀\*ℓν 0.35 → 0.346).
**Decision.** Add the three actions. **Reason.** Isospin relates BFs, not c. **Later.** E8 removed in 4.6; only E11
left. **Now in:** DECAY_TABLE_AND_PDG.md, 6.1.

### D1 (piece 2) (= G1, E9): B⁰ → D⁻a₁⁺ (DONE, 2026-11-17)
**Context/facts.** Line 697 (1.071 %) puts all D⁻3π into D⁻a₁⁺; PDG total S042.88 (0.598 ± 0.061) %, S042.93 D⁻a₁⁺
(0.60 ± 0.33) % old; share 15 % (now 36 %). **Options.** (1) total, c = 1.06 ± 0.11; (2) S042.93, 0.56 ± 0.30; (3)
c = 1.
**Decision.** (1) (user, 2026-11-17): `direct_line`, S042.93 excluded (E9). **Reason.** Value the file authors
used, 5 × more precise. **Later.** 697 now 1.061 ± 0.111; 795 0.81 → 0.345. **Now in:** DECAY_TABLE_AND_PDG.md,
6.2, 5.3.

### D2 (E10): B → D(\*)D_s0\*(2317) (DONE, 2026-11-17)
**Context/facts.** Lines 790, 791, 4339, 4340 carry the D_s\*⁺ values: c = 0.143, 0.085, 0.104, 0.053; B(D_s0\* →
D_sπ⁰) 100 +0/−20 %. **Decision.** Keep product c plus 20 % in quadrature (E10) (user, 2026-11-17). **Reason.**
Clean measurements; pure rate change. **Later.** Reported to Belle II. **Now in:** DECAY_TABLE_AND_PDG.md, 5.2,
6.2.

### E6: B⁺ → ψ(2S)K₁(1270)⁺ against the ψ(2S)K⁺π⁺π⁻ total (DONE, 2026-11-17)
**Context/facts.** User found double counting: 4105 PHSP = total S041.144 and 4108 adds 1.43·10⁻⁴; LHCb: K₁(1270)⁺
22-24 %; share 0.02 %. **Options.** (1) user: 4108 c = 0; (2) M1 with waves by hand (≈ 0.70); (3) common 0.75 ±
0.09.
**Decision.** User withdrew c = 0 (2026-11-17): M1 result, 4108 1 ± 1, 4105 0.67 ± 0.35. **Reason.** ≈ 0.7 inside 1
± 1; not worth it for 0.02 %. **Now in:** DECAY_TABLE_AND_PDG.md, 5.3, 6.2.

### E6 pattern search: direct line equal to the total with resonance lines on top (finding, 2026-11-17)
**Context/facts.** 24 entries, 13 with share ≥ 0.02 % (largest 4219 24.4 %, 652 3.4 %, 4216 2.4 %). **Decision.**
No new action: remainder rule (G3/G4), P1, G6, G7. **Later.** 4219 0.882, 652 0.868, 4216 0.427, 693 0. **Now in:**
DECAY_FILE_ISSUES_FOR_BELLE2.md, 3; DECAY_TABLE_AND_PDG.md, 4.4.

### Case-refs: case references by PDG entry (convention, 2026-11-17)
**Context/facts.** The case file is regenerated and renumbered after each change; C1-C18 of 2026-11-16 are
obsolete.
**Decision.** Refer to cases by PDG entry. **Reason.** Stable identifier. **Now in:** DECAY_TABLE_AND_PDG.md, 6.8.

### Cases: the case file and the grouping G1-G7 (finding and decision, 2026-11-17/18)
**Context/facts.** Flagged entries in a generated case file; 2026-11-18: 17 full + 40 small cases, grouped G1
(D⁻a₁⁺), G2 (D(\*)πℓν), G3/G4 (D\*\*ρ, D\*\*π, Dππ), G5 (ψ(3770), DD̄K), G6 (K⁰ flavor), G7 (J/ψK(π)π).
**Decision.** One decision per group; small cases (< 0.05 % = `MAIN_SHARE`) not treated singly. **Reason.** Cannot
move a visible share. **Later.** 2026-12-01: 17 + 28. **Now in:** DECAY_TABLE_AND_PDG.md, 6.8.

### G2: non-resonant D(\*)πℓν totals (DONE as M2, 2026-11-17)
**Decision.** S041.419, S042.312, S042.311 stay open (M2). **Reason.** Gap modes from the Belle II recommendation,
not a remainder. **Later.** 4.7: masked; −9.4σ / −9.9σ; tension OPEN with SL/ME. **Now in:**
DECAY_TABLE_AND_PDG.md, 7.3, 13.

### G3/G4: the direct line of a PDG total takes the remainder (DONE, 2026-11-17)
**Context/facts.** 99 direct final states take c from a total; 21 had no usable remainder (14 σ > c, 7 negative).
**Options.** (a) c = (total − Σ c·others)/BF(direct), clamped at 0, σ enlarged for interference (user); (b)
unmeasured (drops 21 totals).
**Decision.** (a), AGREED 2026-11-17 (choices 1-4). **Reason.** The total measures the sum, the PHSP line the rest
(the "∪" of the tag-mode notes). Correction the same day: B⁺ → D⁻π⁺π⁺ remainder 0.29 ± 0.50, not negative.
**Later.** Values then 4216 0.10 ± 0.42 (→ 0.10 ± 0.77 P1(c), → 0.43 ± 0.48 P+), 4301 0.29 ± 0.83, 797 0.27 ± 0.32
(→ 0.13 ± 0.16 G6); P2 `nonres` sources; now 8 clamped. **Now in:** DECAY_TABLE_AND_PDG.md, 4.4, 6.3.

### G3/G4 choice 1: size of the interference allowance (DONE, 2026-11-17)
**Context/facts.** LHCb ψ(2S)K⁺π⁺π⁻ fit fractions sum 102.7 ± 8.6 %; later (5c) net interference 7-18 %.
**Options.** (a) 10 % of the total (inflates lone lines); (b) 20 % of the subtracted part.
**Decision.** (b) (user, 2026-11-17). **Reason.** Acts only where something can interfere. **Now in:**
DECAY_TABLE_AND_PDG.md, 4.4.

### G3/G4 choice 2: scope of the remainder rule (DONE, 2026-11-17)
**Options.** (a) every direct line; (b) G3/G4 only. **Decision.** (a), except the M2 lines (choice 3); replaces
consequence 1. **Reason.** Same physics for every direct line. **Now in:** DECAY_TABLE_AND_PDG.md, section 4.4.

### G3/G4 choice 3: M2 lines and the remainder rule (DONE, 2026-11-17)
**Context/facts.** Literal rule: 1.78 ± 0.75 (D̄⁰π⁻ℓν), 1.33 ± 0.77 (D⁻π⁺ℓν), 0 for D\*πℓν. **Options.** (a) keep
M2; (b) apply. **Decision.** (a) (user). **Reason.** Gap rates from Belle II, not PDG differences. **Later.** 4.7:
masked. **Now in:** DECAY_TABLE_AND_PDG.md, 4.4, 7.3.

### G3 (choice 4): B⁺ → D̄₁⁰ρ⁺ above its PDG limit, action `half_limit` (DONE, 2026-11-17)
**Context/facts.** 4319 (share 3.0 % then) = 0.372 % ("D\*\*ρ = 2 × D\*\*π"), 2.7 × PDG limit 0.14 %. **Options.**
(a) c = 1; (b) scale to the limit, 0.38; (c) limit/2 ± limit/2.
**Decision.** (c) (user), action `half_limit` (E12). **Reason.** (a) keeps a rate excluded at 90 % CL, (b) puts it
at the edge. **Later.** 0.188 ± 0.188 (share 7.3 %); automatic since 3.3 (`limit_auto`); not drawn (M1-b).
**Now in:** DECAY_TABLE_AND_PDG.md, 5.9, 6.2.

### Tag-mode notes: what the Belle II B-tag modelling notes did with the same pattern (finding, 2026-11-17)
**Context/facts.** BELLE2-NOTE-PH-2022-046/-002: commonest error = total written as NR line with resonances on top;
fix NR = 0 or remainder ("∪"); rel08 has these fixes, not 692, 693, 797, 799, 652, 658, 4210, 4216, 453, 464, 4087.
**Decision.** Supports G3/G4. **Now in:** DECAY_TABLE_AND_PDG.md, 4.4.

### Total-BF: total B branching fraction after all c (finding, 2026-11-17)
**Context/facts.** Exclusive lines lose −3.4 / −3.7 % (B⁰ / B⁺), −3.6 / −4.3 % after P1, G6. **Options.** (a) free
PYTHIA normalizations absorb it; (b) rescale. **Decision.** (a). **Later.** 4.1 c1: no rescaling; loss 4.75 / 5.59
%. **Now in:** BBBAR_MODEL.md, 5.4.

### R1: first independent review of the remainder rule (review, 2026-11-17)
**Context/facts.** Ten findings; none changes a visible c. **Decision.** Fixed R1.1 (`force_class` after the
split), R1.2 (rounding), R1.5 (D2 20 % in isospin check), R1.9; R1.4, R1.8 (D⁻π⁺ρ⁰ +2.4σ), R1.10 noted. **Now in:**
DECAY_TABLE_AND_PDG.md, row R1-R4.

### Amplitude: amplitude analyses against the remainders (finding, 2026-11-17)
**Context/facts.** Six papers; "non-resonant" is a model-dependent S-wave. 692: 34 % vs remainder 28 ± 16 %; 4301:
LHCb PHSP c ≈ 0.7. **Options.** (a) keep remainders; (b) fit fractions. **Decision.** (a); D⁺D⁻K⁺ → P1. **Reason.**
Agreement; fractions model-dependent. **Now in:** DECAY_TABLE_AND_PDG.md, 4.4.

### P1 (piece 2): B⁺ → ψ(3770)K⁺ (line 4162) and the D D̄ K totals (DONE, 2026-11-17)
**Context/facts.** Total S041.360 → c 0.89 ± 0.23; products S041.362 → 0.47 ± 0.17, S041.361 → 0.61 ± 0.19 (agree,
0.53 ± 0.13); LHCb ≈ 0.16. Feeds 4216 (2.4 %), 4210, ψ(3770)K⁰. **Options.** (a) total; (b) LHCb; (c) total + 80 %
σ, flag; (P) products; (P+) P with σ +65 %.
**Decision.** P+ (user, 2026-11-17): E13 (extra 65 %, `measurement_conflict`), E14 (exclude S041.360). **Reason.**
Products like for like and agree; the total carries a superseded measurement. (c) was implemented first the same
day (4162 0.89 ± 0.75, 4216 0.10 ± 0.77), replaced by P+. **Later.** 4162 0.532 ± 0.369, 4216 0.427 ± 0.481, 4210
0.893 ± 0.237, 592-594 0.503 ± 0.349. **Now in:** DECAY_TABLE_AND_PDG.md, 6.4, 6.2.

### P1 (piece 2) sources: the three PDG ψ(3770)K⁺ entries traced (finding, 2026-11-17)
**Context/facts.** Belle 2004's total = sum of its products; its D⁰D̄⁰ product superseded by Belle 2008 but still
drives S041.360; recoil results favor a lower total. **Decision.** Products are the better basis; P+ stays.
**Now in:** DECAY_TABLE_AND_PDG.md, 6.4.

### G5: ψ(3770) and the D D̄ K totals, and the Dππℓν direct lines (DONE, 2026-11-17)
**Decision.** P1 option P+; D⁰D̄⁰K⁺π⁻ kept (G5-a); Dππℓν direct lines keep the remainder (G5-b). **Reason.** Newer
per-channel entries; no direct line; the file built Dππℓν as remainder. **Now in:** DECAY_TABLE_AND_PDG.md, 6.4.

### G5-a: B⁰ → D⁰D̄⁰K⁺π⁻ (S042.609) stays flagged (DONE, 2026-11-17)
**Context/facts.** PDG (3.51 ± 0.47)·10⁻⁴, file 5.72·10⁻⁴ (4.7σ), all via resonance lines. **Options.** (a) keep,
flagged; (b) scale resonance lines. **Decision.** (a) (user). **Reason.** M1. **Later.** 4.4-c: MC with PYTHIA 2.95
× measurement; closure check only. **Now in:** DECAY_TABLE_AND_PDG.md, 6.4; BBBAR_MODEL.md, 9.

### G5-b: Dππℓν direct lines keep the remainder (DONE, 2026-11-17; superseded 2026-11-26)
**Context/facts.** 379, 403, 4011, 4038 take remainders 1.38 ± 1.6 (B⁰), 2.38 ± 1.35 (B⁺); shares 0.13-0.19 %.
**Options.** (a) keep; (b) as M2. **Decision.** (a) (user). **Reason.** The file built them so. **Later.** After
4.6: 379 2.636, 4011 3.328; gap lines by 4.7. **Now in:** DECAY_TABLE_AND_PDG.md, 6.4, 7.3.

### G6: lines written with the wrong K⁰ / K\*⁰ flavor (AGREED and DONE, 2026-11-17)
**Context/facts.** (1) 797/798 D\*∓K⁰π± (0.11 %): S042.314 is the charge sum, written on each line. (2) D̄\*⁰K±K\*
(4345, 4349; 5888, 5892): one ΔS = 2 line per block, BFs swapped. **Options.** (1) rewrite as sum; (2a) veto; (2b)
anti-B lines take the B⁺ BF by CP.
**Decision.** Both (user, 2026-11-17): E15 (797/798 0.13 ± 0.16 each), E16 veto 4349; `cp_transfer`. **Reason.**
Charge-sum measurement; ΔS = 2 impossible. **Later.** 4345 0.494, 5892 0.194. **Now in:** DECAY_TABLE_AND_PDG.md,
6.5, 4.5.

### R2: second independent review of piece 2 (DONE, 2026-11-17)
**Context/facts.** 16 findings, 14 confirmed; no visible c changed. **Decision.** Fixed: closure uses limit/2 above
limit (S042.84 +6.1 → ≈ +1); extra σ before subtraction; forced lines 1 ± 1; node report; `order_dependent`.
**Now in:** DECAY_TABLE_AND_PDG.md, row R1-R4.

### G7: J/ψKπ, J/ψKππ, J/ψωK totals (AGREED, 2026-11-17)
**Context/facts.** S042.211 J/ψK⁰π⁺π⁻ does not close: 2.8 × (+20σ), old CDF sub-entries (468, 469); 453 clamped;
share 0.06 %. **Options.** (a) keep, flagged; (b) drop CDF (3.6 ×); (c) scale (breaks M1); (d) B⁺ image.
**Decision.** (a) (user, 2026-11-17). **Reason.** No M1-compatible option closes it; tiny share. **Now in:**
DECAY_TABLE_AND_PDG.md, 6.6, 13.

### N2: PDG reference on flagged lines, columns and node report (DONE, 2026-11-17)
**Decision.** Columns `dec_lines`, `fed_nodes`, `node_info`; file `b_mode_pdg_nodes.csv`. **Reason.** Totals not
forced to close (M1). **Now in:** DECAY_TABLE_AND_PDG.md, 10.1, 10.2.

### B1-P2-headline: share of B decays by class and exclusive-rate loss (end of piece 2, 2026-11-17)
**Context/facts.** B⁰ / B⁺: exact 30.5 / 35.0, node 3.4 / 3.4, product 5.7 / 6.8, none 10.6 / 10.5 %. Exclusive
loss 3.4 / 3.7 → 3.6 / 4.3 (P1, G6) → 5.5 / 6.0 (11-24) → 4.75 / 5.59 % (11-27). **Decision.** Free PYTHIA
normalizations absorb it (4.1). **Now in:** BBBAR_MODEL.md, 5.4.

### B1-P2-yield: yield by class in the samples (end of piece 2, 2026-11-17)
**Context/facts.** "Had. none" carried 14-32 % of the PID-weighted yield per region (per-region table dropped here;
predates piece-3 externals and P6).
**Decision.** Motivated piece 3 (N₁/N₂ classes). **Now in:** BBBAR_MODEL.md, section 3.1 (current shares).

### B1-P2-open-totals: totals above PDG by decision (OPEN, recorded 2026-11-17)
**Context/facts.** J/ψK⁰π⁺π⁻ 2.8 × PDG (G7); D⁰D̄⁰K⁺π⁻ 1.6 × (G5-a); D(\*)πℓν totals (M2).
**Decision.** Flagged, not forced. **Reason.** Closing needs numbers that reflect only PDG inconsistencies.
**Now in:** DECAY_TABLE_AND_PDG.md, section 13.

### B1-P2-open-shapes: shapes of phase-space lines (OPEN, recorded 2026-11-17)
**Context/facts.** c corrects rates only; amplitude analyses could correct shapes. **Decision.** Open. **Reason.**
Rates first. **Now in:** DECAY_TABLE_AND_PDG.md, 4.6, 13.

### R3: audit of the record file B1_PIECE2_RECORD.md (DONE, 2026-11-18)
**Context/facts.** Six auditors, 81 findings, 2 refuted. **Decision.** Record rewritten from the current state,
values and dates corrected. **Now in:** DECAY_TABLE_AND_PDG.md, row R1-R4.

### R4: audit of the case file B1_PIECE2_CASES.md (DONE, 2026-11-18)
**Context/facts.** Numbers agree; one share bug (ψ(3770)K⁰ 0.83 %, not 0.00 %); raised P2-P6. **Decision.**
Generator fixed (no c changes); cases = entries where the comparison fails. **Later.** 17 + 28 small. **Now in:**
DECAY_TABLE_AND_PDG.md, 6.8.

### P2: PDG measures the non-resonant part of some totals (AGREED 2026-11-18, DONE 2026-11-18)
**Context/facts.** 37 PDG `nonres` entries (24 measured). Λ̄_c⁻pπ⁺π⁻ NR → 816 0.53 vs remainder 0.89; D⁺D⁻K⁺ NR →
4216 0.24 vs 0.43, but 85.5 % of its fit fractions have no line. **Options.** (a) NR = exact source; (b) remainder
everywhere; (c) (a) where every other component has a line, else (b).
**Decision.** (c) (user, 2026-11-18): `nonres_direct` (E17) for 816, 1068, 1070, 1078, 1159, 4517-4520, 5022, 4437;
remainder for 4216-4218, 510; S041.579 cross-check only (E18). **Reason.** Else the PHSP line carries unlisted
components. **Later.** 816 → 0.530 ± 0.096. **Now in:** DECAY_TABLE_AND_PDG.md, 5.4, 6.2.

### P6: narrow resonances inside PDG totals (opened 2026-11-18 from the P2 check; AGREED and DONE 2026-11-18)
**Context/facts.** Some measurements include a narrow state (D_s1(2536), Σ_c, ψ(2S), ω, φ, χ_c0) whose line was not
folded; others veto it. **Options.** (a) `fold` per including total; (b) only D_s1; (c) fold by default.
**Decision.** (a) (user, 2026-11-18): 18 `fold` entries (E22). **Reason.** Inclusion is a property of each
measurement. **Later.** Up to 5.5 points move "had. exact" → "had. node"; S042.81 +13.5σ. **Now in:**
DECAY_TABLE_AND_PDG.md, 4.2, 6.2.

### P3: entries measured in a mass window (AGREED 2026-11-18, DONE 2026-11-18)
**Context/facts.** Windows only in charmless, radiative, baryonic modes (≤ 0.014 % of yield). **Options.** (a)
`exclude_node`; (b) keep (false flags). **Decision.** (a) (user), 12 entries (E19). **Reason.** A windowed rate is
not the full final state. **Now in:** DECAY_TABLE_AND_PDG.md, 6.7.

### P4: LHCb 2023 B⁺ → (K_S⁰Kπ)K entries (AGREED 2026-11-18, DONE 2026-11-18)
**Context/facts.** S041.797-.799 gave 4676 c = 29.5, 4130 c = 6.8 (unfolded charmonium, ×2.89 normalization?); ≤
0.013 %. **Options.** (a) `exclude_node`; (b) fold charmonium; (c) divide by 2.89. **Decision.** (a) (user), E20.
**Reason.** Doubtful normalization. **Now in:** DECAY_TABLE_AND_PDG.md, 6.7, 13.

### P5: B⁰ → D\*⁻ηπ⁺ and B⁺ → D̄⁰ηπ⁺ measured outside PDG (AGREED 2026-11-18, DONE 2026-11-18)
**Context/facts.** BELLE2-PUB-PH-2025-024 (from the user): 2.78 ± 0.24 ± 0.19, 5.70 ± 0.26 ± 0.44 (·10⁻⁴); file
733, 4269; max share 0.26 %. **Options.** (a) c = 1 until in PDG; (b) action `external`; (c) (b) plus partners by
ratio.
**Decision.** (b) (user, 2026-11-18): 733 1.09 ± 0.13, 4269 1.43 ± 0.14 (E21); shapes PHSP. **Reason.** Only
measurement. **Later.** `external` reused by 3.4. **Now in:** DECAY_TABLE_AND_PDG.md, 5.6, 6.2.

### Finding 5464/818: B⁺ → D⁺K⁺π⁻ line 5464 and B⁰ → Σ̄_c(2455)⁰pπ⁻ line 818 (checked, no action, 2026-11-18)
**Context/facts.** 5464 c = 275 (file 2·10⁻⁸ vs LHCb 5.6·10⁻⁶, share 0); 818 carries the Σ_c(2520) limit, c = 10.8
(share 0.005 %). **Decision.** No action; 818 reported to Belle II. **Reason.** Negligible share.
**Now in:** DECAY_TABLE_AND_PDG.md, section 9; DECAY_FILE_ISSUES_FOR_BELLE2.md, 2.2.

### P2-P5 run: implementation run of P2-P5 (DONE, 2026-11-18)
**Context/facts.** New actions `nonres_direct`, `external`; exceptions 28 → 57; case file 40 → 17 + 28 small; BF by
class moves ≤ 0.11 point (B⁰ node 3.42 → 3.31 %), yield ≤ 0.06 point. **Decision.** As agreed in P2-P5. **Now in:**
DECAY_TABLE_AND_PDG.md, 6.1, 11.

### B1-P2-open-charmless: charmless totals that no longer close since P2/P6 (OPEN, recorded 2026-11-18)
**Context/facts.** S042.80 +9.1σ, S042.81 +13.5σ (after P6), S041.282 +6.6σ, S041.284 −6.8σ. **Decision.** Left
open. **Reason.** Charmless shares 0. **Now in:** DECAY_TABLE_AND_PDG.md, 13.

### P7: lines with the wrong charm flavor (DONE, 2026-11-19)
**Context/facts.** 806 B⁰ → D\*⁰π⁺π⁺π⁻π⁻ and 1002 B⁰ → Λ̄ΛD⁰: PDG texts lack the bar; 0.27 % of B⁰, affects CC/WC.
**Options.** (a) veto + rewrite; (b) keep, flag; (c) (a) and report to Belle II. **Decision.** (c) (user).
**Reason.** Wrong-sign charm is what piece 3 studies. **Later.** E23; B⁰ exact 28.31 → 28.04 %. **Now in:**
DECAY_TABLE_AND_PDG.md, 5.10; DECAY_FILE_ISSUES_FOR_BELLE2.md, 1.

### N1: lines with no PDG entry anywhere (OPEN in piece 2; DONE 2026-11-20 as point 3.3)
**Context/facts.** `none` lines at c = 1 without σ. **Decision.** 3.3: c = 1 ± 1; limit lines above limit limit/2 ±
limit/2; classes N₁/N₂. **Now in:** DECAY_TABLE_AND_PDG.md, 5.11; BBBAR_MODEL.md, 4.1.

## 4. Unmeasured modes and inclusive constraints (piece 3)

Step B1, piece 3: classes N₁/N₂, r_s, the LHCb-based externals, the generator-truth comparison with inclusive
measurements.

### Piece-3 proposal: starting proposal for the unmeasured exclusive lines (PROPOSED 2026-11-18; became 3.1-3.4)
**Context/facts.** Unmeasured hadronic lines at c = 1 (mostly no σ): ≈ 8 % of B decays, 6.7 % double open charm,
14-32 % of the sample yield, single lines up to 49 % (4221). **Options.** (1) one class for unmeasured b → cc̄s (→
3.1); (2) inclusive constraint (→ 3.2); (3) c = 1 ± 1 per kept line (→ 3.3); (4) checks first (→ 3.4).
**Decision.** Proposal only. **Reason.** Else N₂ measures only the PYTHIA part while a larger exclusive part is
held fixed. **Later.** Re-check 2026-11-19: B⁰ 8.1 % (not 8.2). **Now in:** BBBAR_MODEL.md, 4.1, 4.4.

### X_sγ-note comparison: how BELLE2-NOTE-PH-2025-051 models the same background (finding, 2026-11-18)
**Context/facts.** The note corrects mode by mode (100 % error), scales unmatched decays by one free factor (≈
1.2), one nuisance per corrected mode (79); values agree with ours. **Decision.** Their "unmatched" class = our 3.1
idea. **Reason.** Independent Belle II practice. **Later.** *Correction 2026-11-18:* our ηπ lines are not 6-12 ×
too high (733 c = 1.09, 4269 c = 1.43, P5). **Now in:** DECAY_TABLE_AND_PDG.md, 9, 5.6.

### Piece-3 facts audit: unmeasured lines, PYTHIA content, inclusive data vs file (finding, 2026-11-19)
**Context/facts.** b → cc̄s unmeasured exclusive ≈ PYTHIA (7.24 vs 7.19 % B⁰). D_s X from exclusive lines alone
12.07 % (9.80 after c) vs 10.6 ± 0.6 %; wrong-sign D 7.19 / 7.43 % vs BaBar 10.4 ± 1.9 / 11.1 ± 0.9 %; χ_c1 X 0.355
% (corrected 2026-11-20 from 0.309).
**Decision.** Upper-vertex charm is **wrongly composed, not uniformly too large** (too much D_s, too little D): one
scale cannot fix it; generator truth needed. **Reason.** Basis of r_s. **Now in:** BBBAR_MODEL.md, 4.4, 6.2.

### Piece-3 abnormal: abnormal findings of piece 3 (finding, 2026-11-19)
**Context/facts.** (1) Line 806 wrong charm flavor; (2) stale PYTHIA headers (Λ_c "4.0 %" over 3.21 %); (3) PDG
⟨n_c⟩ S049S24 is CLEO 1997 with old BFs; (4) 4337, 4338 wrong strangeness. **Decision.** (1) → P7; (2), (4) to
Belle II; (3) use BaBar 2007 n_c. **Now in:** DECAY_FILE_ISSUES_FOR_BELLE2.md, 1.4.

### 3.1: class structure of the unmeasured b → cc̄s decays (AGREED, 2026-11-19)
**Context/facts.** Only CC-comb vs WC-comb D_s/DD̄ ratio separates (0.32 vs 0.73); free class weights ran to limits
in the baseline; not separating costs ≈ −0.8 % of SR comb D-side. **Options.** (a) one free N₂; (b) two free
classes; (c) generator split; (d) (b) with DD̄K\* apart; (e) one free N₂ plus a constrained D_s-fraction parameter.
**Decision.** (e) (user decision). **Reason.** Both parts equally unmeasured; the composition problem becomes a
priced uncertainty. **Later.** Parameter = r_s, re-scoped by 3.4; coded M1/M2. **Now in:** BBBAR_MODEL.md, 4.1,
6.5.

### 3.2: priors for N₂ and r_s (AGREED, 2026-11-19 to 2026-11-20; prior revised 2026-11-20 after 3.4)
**Context/facts.** Fit to BaBar 2007 and Belle 2023 with generator-truth fractions: N₂ = 0.94 [0.82, 1.06], r_s =
0.83 [0.71, 0.98], ρ −0.82. **Options.** (a) correlated N₂ = 0.94 ± 0.12, r_s = 0.80 ± 0.15, ρ −0.8; (b)
uncorrelated; (c) MC-centered. D_s class: 3.1 definition or "upper-vertex D_s" only.
**Decision.** (a) (user decision, 2026-11-20); D_s-class definition of 3.1 kept (0.16 % lower-vertex-only D_s
small, ntuple truth classifies it the same way). **Reason.** Correlation physical (D_s fixes N₂·r_s, D fixes N₂).
**Later.** After 3.4 (same day), **new prior (user decision): N₂ = 0.93 ± 0.13, r_s = 1.00 ± 0.25, ρ = −0.6**.
**Now in:** BBBAR_MODEL.md, 6.5, 6.2.

### Generator truth: generator truth of the MC16rd generic samples (finding, 2026-11-20)
**Context/facts.** One MC16rd mixed + charged file (519,890 B⁰, 408,758 B⁺), run by the user. MC vs data: D_s X
12.4 vs 11.28 (+2.6σ), D± X 29.8 vs 23.3 ± 1.2 (+5.4σ), upper Λ_c⁺ −3.4σ, ψ(2S)/χ_c1 −3.2/−4.6σ. **Decision.**
Truth input of 3.2, 3.5, 3.6. **Reason.** Only source of PYTHIA content. **Later.** CSV refreshed 2026-11-28 (MM1,
MM2). **Now in:** BBBAR_MODEL.md, 6.2, 7.

### 3.3: lines kept individually ("N1") and final class definitions (DONE, 2026-11-20)
**Context/facts.** Unmeasured lines outside N₂: single charm 0.81 / 0.90 %, charmonium 0.57 / 0.62 %, charmless
0.29 / 0.25 %. **Options.** (a) per line 1 ± 1; (b) by physics; (c) one common nuisance.
**Decision.** (b) by quark process (user decision, 2026-11-20): N₂ = unmeasured exclusive + PYTHIA with a cc̄ pair,
N₁ = single charm; lines without c 1 ± 1, above limit limit/2 ± limit/2 (`limit_auto`). **Reason.** Same physics,
same parameter; matches the 3.2 prior. **Later.** 17 rows by `limit_auto`; charmonium-only in N₂ (M1-c).
**Now in:** BBBAR_MODEL.md, 4.1, 6.3.

### 3.3-charmless: charmless decays in the model (AGREED, 2026-11-20)
**Context/facts.** User question; ≤ 0.17 % of any table's yield. **Decision.** No own parameter (fallback ±50 % if
the Fisher matrix needs it). **Reason.** Negligible. **Now in:** BBBAR_MODEL.md, 4.1.

### 3.4: the large unmeasured double-charm lines (DONE, 2026-11-20)
**Context/facts.** Up to 19 % of a table at 1 ± 1: D\*\*D_s(\*) (LHCb: c ≈ 0.6 ± 0.1), three-body D_s(\*)Dπ (c ≈
0.21 ± 0.05), D_sDππ and DD̄K\* unmeasured; with LHCb c, D_s X 12.4 → 11.0 % (Belle 11.28). **Options.** (a) LHCb
externals, rest in N₂; (b) all in N₂; (c) (a) plus rescaling DD̄K\*.
**Decision.** (a) (user decision); DD̄K\* in N₂ with nuisance θ and S042.609 check. **Reason.** Measurements
explain most of the D_s excess; (c) rests on the judgement R. **Later.** 20 `external` entries; non-D₂\* 0.72 →
0.778 (4.2); θ (4.4). **Now in:** DECAY_TABLE_AND_PDG.md, 8; BBBAR_MODEL.md, 4.4, 6.6.

### 3.4-caveats: D₁ only through D\*π; three-body lines from fit fractions (user question, 2026-11-20)
**Context/facts.** LHCb sees D₁D_s only via D\*π (file B = 0.399); three-body via D₂\* bridge (1.50 vs PDG 1.47 ±
0.16). **Decision.** Keep the 30 % bridge error; measure D₁ → Dππ/D\*π (3.4-D₁). **Now in:**
DECAY_TABLE_AND_PDG.md, 8.1, 8.2.

### 3.4-D₁: D₁ → Dππ / D\*π measured; D₁(2420)D_s externals revised (DONE, 2026-11-20)
**Context/facts.** Same-paper Dππ/D\*π: 0.83 ± 0.11 of the file's → B(D₁ → D\*⁺π⁻) = 0.429 ± 0.019 (file 0.399).
**Options.** (a) 0.429 with 10 %; (b) 0.399 and 40 %. **Decision.** (a) (user decision): 625 → 1.91 ± 0.38, 626 →
1.28 ± 0.48, 4184 → 2.06 ± 0.39, 4185 → 1.36 ± 0.52. **Reason.** Measured ratio replaces a guess. **Later.** Ratio
defines k_d1 (4.5). **Now in:** DECAY_TABLE_AND_PDG.md, 8.3.

### 3.5: D⁺/D⁰ composition of the MC, D± over-produced (AGREED, 2026-11-20)
**Context/facts.** B⁰ lower vertex D⁻X 45.7 vs 36.9 ± 3.3, D̄⁰X 39.9 vs 47.4 ± 2.8 (BaBar 2007); PYTHIA single
charm has **no D\*\***; 30-40 % of comb D-side. **Options.** (a) constrained isospin parameter; (b) none; (c) (a)
plus report. **Decision.** (c) (user decision). **Reason.** Acts directly on the D⁺ yield. **Later.** 4.3: ε = 0.2
± 0.2; D± X now PDG 23.3 ± 1.2 (MM1). **Now in:** BBBAR_MODEL.md, 4.4, 6.4.

### 3.6: upper-vertex Λ_c⁺ almost absent; ψ(2S), χ_c too low (AGREED, 2026-11-20)
**Context/facts.** MC upper Λ_c⁺X 0.09 / 0.07 % vs BaBar 1.6 ± 0.9 / 2.1 %; ψ(2S) −3.2σ, χ_c1 −4.6σ; charmonium ≤
0.24 % of ℓ side. **Options.** (a) record, report; (b) reweight charmonium; (c) Λ_c⁺ class. **Decision.** (a) (user
decision). **Reason.** Yields tiny; inside the N₂ prior. **Later.** *Correction 2026-11-20:* "about 25 %" to Λ_c
was 2.1 ÷ 7.4 %, not a measurement. **Now in:** BBBAR_MODEL.md, 6.2.

### 3.7: file D₁(2420) table (OPEN for piece 4 2026-11-20; decided in 4.5, AGREED 2026-11-25, DONE 2026-11-26)
**Context/facts.** File D₁ → Dππ too high; D₁ℓν gives ≈ 20 % too many direct D⁺; only an event weight on
`D_genMotherPDG` can fix a sub-decay. **Decision.** Passed to piece 4; reported to Belle II. **Later.** 4.5: D\*π ×
1.073, Dππ × 0.891; k_d1 (M2-c). **Now in:** BBBAR_MODEL.md, 6.8.

### Piece-3 handover: items passed to piece 4 (record, 2026-11-20)
**Context/facts.** c as weights or widths; correlations; 3.5 parameter; DD̄K\* nuisance; D₁ table; r_SL; τ and gap
modes. **Decision.** All decided in piece 4 (4.1-4.8, by 2026-11-27). **Now in:** BBBAR_MODEL.md, 6.

## 5. Priors and how corrections enter (piece 4)

Step B1, piece 4: points 4.1-4.8 (nominal weights, toys, correlations, ε, θ, the D₁ table, semileptonic
normalization, gap, form factors).

### Piece 4: scope and order of the points (AGREED, 2026-11-22 to 2026-11-27)
**Context/facts.** How piece-2/3 results enter the model (weights or priors, correlations, extra parameters); 45-77
% of the comb ℓ side is SL (MM6b). **Decision.** User order, 2026-11-22: 4.1, 4.2, hadronic 4.3-4.5, SL 4.6-4.8;
rule 2026-11-25: each point opens with a short context. **Reason.** Later points use the 4.1 vocabulary. **Later.**
All AGREED 2026-11-27; coded in `pdg_match.py` and M1-M6. **Now in:** PART_B_PLAN.md, section 3.

### 4-notes: Belle II internal notes read (finding, 2026-11-22 to 2026-11-23)
**Context/facts.** Four notes read (D(\*)ηℓν, R(D\*), X_sγ, R(X)): all apply nominal BF weights with eigen-NPs;
X_sγ rescales "unmatched" by k ≈ 1.2; R(D\*) gap prior 50 vs 100 %; R(X) finds D⁺ → K⁻X 30.5 vs PDG 25.7 ± 1.4 %.
**Decision.** Precedent for 4.1 a1 and b3; k ≈ 1.2 not adopted (4.1 c1); D-decay composition to Part C / H3.
**Reason.** Belle II practice for the same MC. **Now in:** REFERENCES.md; BBBAR_MODEL.md, 5.2.

### 4-recipe: SL recipe versions, low B⁰ sum (finding, 2026-11-22/23; updates 2026-11-26/27)
**Context/facts.** B⁰ SL sums: decay file 10.07, 2022 recipe 10.10, HFLAV-2023 and SLME 10.27, ours with PDG c 9.44
(B⁺ 10.28), vs PDG X_c eν 10.08 ± 0.37 (B⁺ 10.79) %. **Decision.** Flagged for 4.6/4.7 (D\*\* lowered to PDG, gap
at file values; file D\*\*τν 0.66 % vs 0.10-0.14 %).
**Later.** 2026-11-26: D₁′ comparison had mixed B⁰/B⁻ (+1.3σ); 2026-11-27: sums 10.26 / 11.04 % (xwiki 10.27 /
11.05), resolved. **Now in:** BBBAR_MODEL.md, 5.3; DECAY_TABLE_AND_PDG.md, 7.

### 4.1-A (a1): c applied as nominal event weights (AGREED and DONE, 2026-11-24)
**Context/facts.** Applying all c moves the yield −10.3 / −9.6 / −11.5 % (CC-comb / SR / WC-comb), transfers
0.7-1.9 %. **Options.** (a1) c as event weights; (a2) c = 1, wider priors only.
**Decision.** (a1), user 2026-11-24: all exclusive lines incl. SL, not N₁/N₂ lines, PYTHIA, X_uℓν or sub-decays.
**Reason.** Size of the shift; Belle II practice. **Now in:** BBBAR_MODEL.md, 5.2.

### 4.1-B (b3): σ_c propagated by toys into SR eigen-NPs, not fitted (AGREED 2026-11-24; toys DONE in M4/M5)
**Context/facts.** 2026-11-24: yield σ 1.3-1.7 %, transfer σ → SR 0.4, → WC-comb 0.8 %; N₂ prior alone ≈ ± 4-5 %.
LHCb externals at ρ = 1: 0.72-0.78 % instead of 0.17 % (corrected 2026-11-24 in 4.2). **Options.** (b1) left to u;
(b2) ~20-50 leading BFs as NPs in the tuning; (b3) c fixed, toys through the linearized tuning into SR eigen-NPs.
**Decision.** (b3), user 2026-11-24. **Reason.** σ_c add only 0.4-0.8 % to a transfer; keeps measured BFs from
acting as shape knobs. **Later.** 2026-11-27: leading B⁰ → D⁻τν 1.13 ± 0.23 → 0.976 ± 0.146; non-resonant D(\*)πℓν
masked; recomputed in M4, M5. **Now in:** BBBAR_MODEL.md, 5.5; BBBAR_FIT.md, 8, 9.

### 4.1-C (c1): no unitarity rescaling, N₁ free (AGREED and DONE, 2026-11-24)
**Context/facts.** Exclusive lines lose 5.5 / 6.0 % (B⁰ / B⁺); PYTHIA would need k = 1.114 / 1.138; the N₂ prior is
absolute (PYTHIA at 1). **Options.** (c1) no rescaling, free N₁; (c2) PYTHIA × k, N₂ → 0.93/k; (c3) Σ BF = 1 fixing
N₁.
**Decision.** (c1), user 2026-11-24. **Reason.** Keeps the N₂ prior valid; fitted N₁ vs k is a check. **Later.**
Loss → 4.75 / 5.59 % (k = 1.10 / 1.13, 11-27); with code classes N₁ = 1.134 / 1.170. **Now in:** BBBAR_MODEL.md,
5.4, 6.3.

### 4.1-D: N₂, r_s start at their prior centers (AGREED and DONE, 2026-11-24)
**Decision.** Start N₂ = 0.93, r_s = 1.00 at the prior centers (user decision); the prior fixes the cc̄s total, not
its split (→ 4.4). **Reason.** Costs nothing. **Now in:** BBBAR_MODEL.md, 6.5.

### 4.2: correlations of the corrections, source model (b) (AGREED 2026-11-25; implemented as M4, DONE 2026-12-02)
**Context/facts.** c sharing a source (e/μ, 20 LHCb lines, 22 BaBar modes) must move together; study: yield σ 1.3 →
≈ 1.9 %, transfers hardly. **Options.** (a) construction correlations only; (b) (a) + named common components; (c)
(a) + ρ = 1 per family.
**Decision.** (b), user 2026-11-25. **Reason.** Right absolute σ and transfers; sources can share NPs at B10.
**Later.** SL ρ = 1 by 4.6-d; scratch model lost, rebuilt as M4 (19 components). **Now in:** BBBAR_FIT.md, 8.1-8.7.

### 4.2 check 1: three-body D_s Dπ externals × 1.081 (AGREED and DONE, 2026-11-25)
**Context/facts.** Piece-3 non-D₂\* part 0.72 not reproducible; from the D₂\* fit fraction 22.2 % it is 0.778.
**Options.** (a) keep 0.72; (b) rebuild. **Decision.** (b), user 2026-11-25: eight externals × 1.083-1.099 (c(4189)
0.222 → 0.241). **Reason.** 0.72 has no derivation. **Now in:** DECAY_TABLE_AND_PDG.md, 8.2, 8.3.

### 4.2 check 2: BaBar 2011 D(\*)D̄(\*)K normalized to PDG 2008 D BFs (recorded, no change, 2026-11-25)
**Context/facts.** Update to current D BFs moves modes −1 to −5 % (≈ −0.4 % of yield). **Decision.** No change,
record. **Reason.** Below the ≈ 6 % BaBar common component in the toys. **Now in:** DECAY_TABLE_AND_PDG.md, 9.

### 4.2 findings 3-4: S042.266 double counting, LHCb vs BaBar ratios, LHCb R\* (flagged, 2026-11-24)
**Context/facts.** S042.266 averages BaBar 2011 with its 2006 subset; LHCb ratios ≈ 2.3σ from BaBar's; LHCb prints
R\* 1.31 and 1.32. **Decision.** Flagged, no change (1.32 used). **Reason.** Small. **Now in:**
DECAY_TABLE_AND_PDG.md, 8.1, 9, 13.

### 4.2 finding 5: r_s anti-correlated with the LHCb externals (carried by the toys, 2026-11-25)
**Context/facts.** 3.2 refit held externals fixed; σ(r_s) ≈ 0.07 from them, ρ ≈ −0.3. **Decision.** Carry it in the
toys, no refit. **Later.** M5.3 a term (2026-12-02). **Now in:** BBBAR_FIT.md, 9.4.

### 4.3: one isospin ε for PYTHIA single charm (AGREED 2026-11-25; coded M2-a, DONE 2026-11-30)
**Context/facts.** PYTHIA single charm (40 / 36 % of B decays) has no D\*\*; BaBar gives ε B⁰ 0.40 ± 0.16, B⁺ 0.13
± 0.06; ε_B⁰ ≈ degenerate with N₁. **Options.** (a) one ε, 0.2 ± 0.2; (b) per flavor with BaBar priors; (c) two,
0.2 ± 0.2 each.
**Decision.** (a), user 2026-11-25. **Reason.** Mechanism isospin symmetric; a common ε is constrained by WC-comb.
**Later.** M2: R = 5.8504 / 7.1885 (was 6.0 / 7.5); expectation ≈ 0.08-0.15. **Now in:** BBBAR_MODEL.md, 6.4.

### 4.4-a: composition nuisance θ of the D(\*)D̄(\*)K\* lines (AGREED 2026-11-25; coded M2-b, DONE 2026-11-30)
**Context/facts.** 12 unmeasured lines per flavor (2.75 %); level uncertain × 3, DD over-produced vs D\*D\* in
every variant. **Options.** (a) none; (b) rate-conserving θ on the direct-D± share, −0.35 ± 0.35; (c) 0 ± 0.35; (d)
per-line symmetry c.
**Decision.** (b), user 2026-11-25. **Reason.** Direction holds in every variant; θ acts on the axis that moves
transfers. **Later.** M2: w_direct = 1 + θ, one θ for both flavors. **Now in:** BBBAR_MODEL.md, 6.6.

### 4.4-b: piece-3 D(\*)D̄(\*)K\* per-line values not reproduced (finding, 2026-11-25)
**Context/facts.** Piece-3 values (669: 0.28, 4221: 0.40) match neither reading (family 0.9-2.9 %). **Decision.**
Recorded; c = 1 in N₂, composition via θ. **Now in:** BBBAR_MODEL.md, 6.6.

### 4.4-c (i): S042.609 and PYTHIA-only channels as closure checks, not constraints (AGREED 2026-11-25)
**Context/facts.** MC/measured S042.609 2.95 ± 0.40; other PYTHIA-only channels 0.61, 0.44, 3.3 (opposite pulls).
**Options.** (i) closure checks; (ii) S042.609 as a constraint. **Decision.** (i), user 2026-11-25. **Reason.** No
single parameter fixes a × 2-3 channel-by-channel error. **Now in:** BBBAR_MODEL.md, 9.

### 4.4-d: unmeasured ψ(3770)K\*, ψ(3770)Kπ lines (noted 2026-11-25; corrected 2026-11-30)
**Context/facts.** B⁰ lines c = 1 while B⁺ ψ(3770)K⁺ has 0.53; different final states. **Decision.** Keep 1 ± 1.
**Later.** 2026-11-30: lines 597-607, 4163-4169, in N₂, not drawn. **Now in:** BBBAR_MODEL.md, 4.4.

### 4.5: D₁(2420) decay table: event weight, sub-decay in c (AGREED 2026-11-25; line c DONE 2026-11-26)
**Context/facts.** Measured Dππ/D\*π = 0.83 ± 0.11 of the file's → w_D\*π 1.074, w_Dππ 0.889 (rate kept); −0.07 %
of comb + hadB. **Options.** (a) event weight on every D₁ decay (one nuisance) + product c recomputed; (b) line c
only; (c) none.
**Decision.** (a), user 2026-11-25. **Reason.** Only option consistent with the ratio, the products and 3.4.
**Later.** Weights 1.0731 / 0.8907; D₁ℓν HFLAV 0.832 (4.6); k_d1 0 ± 1, σ(w₃) = 0.069 (was 0.076). **Now in:**
BBBAR_MODEL.md, 6.8.

### 4.5-impl: `sub_decay` exception and the changed rows (DONE, 2026-11-26)
**Context/facts.** Exceptions 99 → 100; D₁ℓν c 0.959 → 0.946 (B⁰), 0.909 → 0.881 (B⁺); Dππℓν remainders 1.38 →
2.05, 2.38 → 3.08. **Later.** 2.64 / 3.33 and override in 4.6. **Now in:** DECAY_TABLE_AND_PDG.md, 5.12, 6.1.

### 4.5-F1: other excited charm decay tables against PDG (finding, 2026-11-26)
**Context/facts.** User follow-up: D₂\* Dπ/D\*π 1.498 vs 1.52 ± 0.14; others one channel or within errors.
**Decision.** No further sub-decay weights. **Reason.** D₁(2420) is the only measured inconsistency. **Now in:**
DECAY_TABLE_AND_PDG.md, 2.4.

### 4.5-F2: consequence of 4.5 for the PYTHIA isospin parameter ε (finding, 2026-11-26)
**Context/facts.** User follow-up: no overlap with ε (PYTHIA has no D\*\*); D₁ swaps isospin in 0.53 of decays → ε
≈ 0.08-0.15. **Decision.** ε prior 0.2 ± 0.2 unchanged. **Now in:** BBBAR_MODEL.md, 6.4.

### 4.6-facts: sizes and transfers of the semileptonic components (finding, 2026-11-26)
**Context/facts.** Before 4.6/4.7: all SL 44.6 / 42.6 / 82.4 % of comb + hadB; transfers SR/CC-comb
(WC-comb/CC-comb): light-lepton b → c 0.90 (1.95), narrow D\*\* 0.70 (2.06), broad 0.63 (2.06), gap 0.71 (1.85);
D\*\*τν file 1.45 vs 0.27 %; sums B⁰ 9.45, B⁺ 10.28 %.
**Decision.** Input to 4.6, 4.7. **Later.** WC-comb ℓ-side SL "70 %" is the e channel, all ≈ 76-78 % (MM6b).
**Now in:** BBBAR_MODEL.md, 3, 6.9.

### 4.6-a: one r_SL or a split (AGREED, 2026-11-26)
**Context/facts.** One r_SL refitted in CC-comb leaves 0.86 % in the SR (0.27 % without the B⁰ gap); with CC-comb +
WC-comb 0.89 %. **Options.** (a1) one r_SL; (a2) r_SL (D, D\*, narrow D\*\*) + r_broad+gap, τ tied; (a3) one per
component.
**Decision.** (a2), user 2026-11-26. **Reason.** The only residual is broad D\*\* + gap, which share a transfer
different from D, D\*, narrow D\*\*. **Later.** r_SL 1.00 ± 0.05; r_bg in 4.7-b, M2-d. **Now in:** BBBAR_MODEL.md,
6.9, 6.10.

### 4.6-b: τ modes: SM R(D(\*)), R(D\*\*) with LHCb for narrow states (AGREED, 2026-11-26)
**Context/facts.** File D\*\*τν 0.66 % per flavor ≈ 6 × too high (user confirmed); PDG τ c 1.1-1.3 would import the
R(D) excess we test; theory R(D\*\*) 0.05-0.10, LHCb narrow 0.13 ± 0.04. **Options.** D(\*)τν: (b1) SM R × light c,
15 %; (b2) PDG. D\*\*τν: (b3) theory, 50 %; (b4) LHCb narrow (× 1.44, 30 %), theory broad.
**Decision.** b1 + b4; the user added the same day that D(\*)τν uses the **SM** R(D). **Reason.** Measured τ rates
would put the tested excess into the background. **Later.** R: D₁ 0.144, D₂\* 0.101, D₀\* 0.08, D₁′ 0.05; no τ gap
(4.7). **Now in:** BBBAR_MODEL.md, 5.3; DECAY_TABLE_AND_PDG.md, 5.8, 7.2.

### 4.6-rule: `bkg_model_only` for B → Dτν (STATED by the user, AGREED, 2026-11-26)
**Context/facts.** Line 418 (B⁰ → D⁻τ⁺ν) is our signal, 4056 its partner; c 0.976 / 0.973 ± 0.146. **Decision.**
User: the correction applies only in the BB̄ model, never to the SR signal or final fit (`bkg_model_only`); B10
decides whether comb D⁻τν follows the fitted R(D⁺). **Reason.** The signal rate must not be fixed by a prior.
**Now in:** BBBAR_MODEL.md, 5.3; PART_B_PLAN.md, 12.

### 4.6-c: D\*\*ℓν targets (AGREED, 2026-11-26)
**Context/facts.** B⁰ D\*\*ℓν sums: PDG 1.457, HFLAV 1.259, SLME 1.229 %; PDG breaks isospin (D₂\* B⁺/B⁰ 1.36) and
has a D₀\* conflict (scale factor 3.3). **Options.** (c1) PDG per flavor; (c2) HFLAV isospin averages; (c3) SLME
values.
**Decision.** (c2), AGREED. **Reason.** Reproducible, basis of the Belle II recipes. **Later.** D₀\* 0.08 ± 0.10 %
(4.7-a); 2026-12-05: derivation wording corrected (DT-checks). **Now in:** BBBAR_MODEL.md, 5.3;
DECAY_TABLE_AND_PDG.md, 7.1.

### 4.6-d: normalization modes D(\*)ℓν (AGREED, 2026-11-26)
**Context/facts.** PDG B⁰ D\*ℓν 4.90, Dℓν 2.12 (HFLAV); B⁺ D̄\*⁰ℓν 5.53 ± 0.22 weak (CL 3 %); isospin gives 5.27,
2.27. **Options.** (d1) PDG per flavor; (d2) B⁰ HFLAV, B⁺ = 1.076 × B⁰ ± 2 %. **Decision.** (d2), AGREED.
**Reason.** Weak B⁺ input; settles the B⁰/B⁺ SL correlation (ρ = 1). **Now in:** BBBAR_MODEL.md, 5.3, 5.5.

### 4.6-impl: `override` and `tau_ratio` actions, changed rows (DONE, 2026-11-26)
**Context/facts.** Exceptions 100 → 134; D\*\*τν 0.66 → 0.135 / 0.144 %; yield −2.70 / −2.91 / −4.06 %; light b → c
sums 9.25 / 9.98 %. **Later.** 4.7: D₀\*ℓν 0.221 / 0.206, D\*\*τν 0.133 / 0.143 %. **Now in:**
DECAY_TABLE_AND_PDG.md, 5.7, 7.1, 7.2.

### 4.7-src: which gap recommendation (user decision, 2026-11-26)
**Context/facts.** Inclusive exceeds the exclusive sum by ≈ 2 % per flavor; rel08 fills it with non-resonant D(\*)π
and PHSP D(\*)ππ, D(\*)η; the R(D\*) note via broad D\*\* (Dη = D\*η 0.86 %). **Decision.** User: R(D\*) note until
the xwiki page is available. **Later.** Same day the xwiki table (HFLAV 2023, M. Prim): D₀\* 0.08 vs 0.12, D(\*)η
0.88 %. **Now in:** BBBAR_MODEL.md, 5.3.

### 4.7-facts: first scouting of the gap (finding, 2026-11-26)
**Context/facts.** Recommendation as c: yield +4.9 / +3.6 / +8.1 %, transfers → SR −1.3, → WC-comb +3.1 %; masking
puts S042.311, S041.418 at −8σ; composition residuals up to 0.58 %; τ gap 0.23 % in SR if omitted; widths 0.22,
0.43, 0.86. **Decision.** Input only. **Now in:** BBBAR_MODEL.md, 6.10, 6.11.

### 4.7-inputs: xwiki page, Prim slides, dedicated decay files (finding, 2026-11-26)
**Context/facts.** User inputs: xwiki (Dη = D\*η 0.88 ± 0.14 / 0.92 ± 0.15, D₀\* 0.08, X_c 10.27 / 11.05 %;
non-resonant masked, "100 %"); Prim slides: Goity-Roberts → 0; dedicated gap files exist, MC16rd only FEI-skimmed.
**Decision.** Adopt the xwiki table. **Reason.** Official, newer. **Now in:** REFERENCES.md; BBBAR_MODEL.md, 5.3.

### 4.7-a: gap rates (AGREED 2026-11-26; DONE 2026-11-26)
**Options.** First R(D\*)-note values; revised (a) xwiki: non-resonant D(\*)π = 0, D(\*)η 0.88 / 0.92 %, D(\*)ππ to
totals (variant A′), D_s(\*)Kℓν PDG c, D₀\*ℓν 0.08 %.
**Decision.** Revised (a), user 2026-11-26. **Reason.** Official; the Dπℓν conflict covered by a nuisance (4.7-c)
and raised with SLME. **Later.** D₀\*ℓν ± 0.10 %; SLME reply 2026-11-30 (M2-e); open: 0.08 or 0.126 %. **Now in:**
BBBAR_MODEL.md, 5.3; DECAY_TABLE_AND_PDG.md, 7.3.

### 4.7-b: r_broad+gap prior (AGREED, 2026-11-26)
**Options.** Widths 0.22, 0.43 (50 %), 0.86 (100 % × gap/(broad + gap)). **Decision.** 1.0 ± 0.86 lognormal.
**Reason.** Follows the xwiki 100 %; free if CRs constrain it. **Later.** M2-d: σ_ln = ln 1.86. **Now in:**
BBBAR_MODEL.md, 6.10.

### 4.7-c: gap composition nuisances, no τ gap (AGREED, 2026-11-26)
**Context/facts.** Residuals after r_bg (SR / WC-comb): D vs D\* −0.17 / +0.58 %, non-resonant +0.14 / +0.41 %, η
vs ππ −0.07 / +0.24 %; τ gap 0.23 %. **Options.** First with a τ gap; revised (c) three rate-conserving nuisances,
no τ gap.
**Decision.** Revised (c). User on the τ gap: "a minor effect, absorbed by the other parameters; the simplest
treatment first". **Later.** k_dds, ν_nonres, k_etapipi (M2-e); k_etapipi range [0, 1.599] (M6.7). **Now in:**
BBBAR_MODEL.md, 6.11.

### 4.7-d: gap kinematics: rates only plus a shape nuisance (AGREED, 2026-11-26)
**Context/facts.** Only PHSP gap lines in rel08; resonant model changes efficiencies +11-80 %; no comb-B truth
kinematics, no usable samples. **Decision.** (d) rates only + a shape nuisance from a proxy reweighting.
**Reason.** Nothing better now. **Later.** s_gap 0 ± 1 (M3); quotes corrected (4.7-M3). **Now in:** BBBAR_MODEL.md,
6.12.

### 4.7-impl: gap overrides and changed rows (DONE, 2026-11-26)
**Context/facts.** Exceptions 134 → 166; sums 10.26 / 11.04 %; yield +4.6 / +3.3 / +7.5 %; gap σ_c not drawn.
**Later.** Pulls S041.418 −1.6 → −9.9σ, S042.311 −3.5 → −9.4σ (≈ −1.1σ with D₀\* σ). **Now in:**
DECAY_TABLE_AND_PDG.md, 6.1, 7.3.

### 4.8-facts: form-factor scouting (finding, 2026-11-26)
**Context/facts.** HAMMER targets BLPRXP (9 NPs), BLR; no comb four-vectors, HAMMER not installed; comb FF effect
on transfers ≈ 0.1-0.6 % (× 2-3 uncertain): subleading to 4.6, 4.7. **Decision.** Input. **Now in:**
BBBAR_MODEL.md, 6.14.

### 4.8-F1: HAMMER in practice: own B vs other B (finding, 2026-11-27)
**Context/facts.** User input: HAMMER usually on signal; nobody applies it to the other B. **Decision.** Holds for
comb; own-B backgrounds like signal. **Now in:** BBBAR_MODEL.md, 6.14.

### 4.8-F2: MCAmbulance masses and widths (finding, 2026-11-27)
**Context/facts.** User input: WG recommends MCAmbulance; its rel09 widths (D₁′ 314 vs 384 MeV) give D₁′ℓν × 0.960
(e, μ) / 0.981 (τ); needs the true D\*\* mass. **Decision.** Not a blocker; renormalize or set rel08 values at B10.
**Reason.** Constant −4 / −2 % on D₁′ℓν. **Now in:** PART_B_PLAN.md, 12.

### 4.8-F3: `B0_mcDaughter_0_M` is not the D\*\* mass (finding, user agreed 2026-11-27)
**Context/facts.** Alias is `daughterMCInvariantMass(0)`, not `mcDaughter(0, M)`. **Decision.** Add `mcDaughter(0,
M)` at reprocessing; rename. **Now in:** NEXT_REPROCESSING.md; BBBAR_MODEL.md, 7.

### 4.8-revised: reading of the four first-version "abnormal findings" (finding, 2026-11-27)
**Context/facts.** (1) signal CLN vs normalization BGL; (2) workspace lacks modifiers; (3) MCAmbulance width; (4)
reprocessing list. **Decision.** (1) removed by HAMMER → BLPRXP; (2) to-dos; (3) not a blocker; (4) still needed.
**Now in:** PART_B_PLAN.md, 12.

### 4.8-Q: why HAMMER on the signal B and not on the other B (user question, 2026-11-27)
**Context/facts.** The comb lepton comes from the other B in 38 / 34 / 76 % of comb. **Decision.** Weight every SL
decay of the event. **Reason.** An FF weight is a property of the decay. **Now in:** BBBAR_MODEL.md, 6.14.

### 4.8: form-factor and lineshape weights: global, not in the BBbar model now (AGREED, 2026-11-27)
**Context/facts.** Comb FF effects 0.1-0.6 % on transfers. **Options.** (a) no comb FF weights now, store truth for
both B; (b) (a) + shape nuisances; (c) (a) with own-B truth only.
**Decision.** (a), AGREED 2026-11-27: HAMMER and MCAmbulance weights attach to decays, applied to every SL B decay
once truth exists, at B10. **Reason.** Subleading; (b) against "simplest first". **Now in:** BBBAR_MODEL.md, 6.14;
PART_B_PLAN.md, 12.

### 4.8-todo: SR to-do list from 4.8 (recorded, 2026-11-27)
**Decision.** Carried to B10: HAMMER and MCAmbulance on signal and own-B templates; workspace items; own-B truth.
**Now in:** PART_B_PLAN.md, 12.

### 4.1-4.4 rows: decision-table values updated at the end of piece 4 (record, 2026-11-27)
**Context/facts.** k = 1.10 / 1.13 with loss 4.75 / 5.59 % (was 1.11 / 1.14, 2026-11-24); yield σ 1.3 → ≈ 1.9 %; ε
0.2 ± 0.2; θ −0.35 ± 0.35. **Decision.** See 4.1-4.4. **Now in:** BBBAR_MODEL.md, 5.4; BBBAR_FIT.md, 8.

### Piece 4 finding: semileptonic gap-line totals not reconciled (finding, 2026-11-27)
**Context/facts.** B⁰ Dππℓν 0.057 % (recipe) vs 0.083 % (4.7 table). **Decision.** Left (now xwiki 0.07 %).
**Later.** MM8 (2026-12-05): per-line values include the c then in place. **Now in:** BBBAR_MODEL.md, 5.3.

### 4.7-M3: correction of the 4.7 kinematic quotes (finding, 2026-12-01)
**Context/facts.** True M_X median 2.54 / 2.76 GeV (Dη / D\*η), 2.42-2.46 (D(\*)ππ) vs 3.2-3.7 PHSP; "2.1-2.2 vs
2.6 GeV" must be reconstructed M_X. **Decision.** Quotes corrected; conclusion unchanged. **Now in:**
BBBAR_MODEL.md, 6.12.

## 6. Model code (M1-M3)

Coding points of step B1: line lookup and model classes (M1), parameterized weights (M2), the gap-shape proxy s_gap
(M3). Code comments that cite "M1 fact N" or old section numbers refer to these entries and to M4.1 below.

### MC-csv: csv_output moved to repository root; truth summary refreshed (DONE, 2026-11-28)
**Context/facts.** `csv_output/` moved to the root (user's request); the truth summary of 2026-11-20 predated the
current c (D± X B⁰ 45.35 → 46.64 %; ε 0.40 → 0.46, 0.13 → 0.17). **Decision.** Move and refresh (user). **Later.**
ε redone in M2: 0.465 ± 0.158 / 0.172 ± 0.064. **Now in:** BBBAR_MODEL.md, 6.4, 7.

### M1: line lookup and model class per B decay (overview) (AGREED and DONE, 2026-11-30)
**Context/facts.** M1 maps one B decay (side, b_abs, 7-slot daughter list) to its decay-file row, nominal c and
class; the old tuning had none (`dmID`). Five agents, numbers recomputed independently. **Decision.** M1-a, M1-b
(i), M1-c (i), M1-d (i), AGREED 2026-11-30 (user); DONE the same day (all 16 × 9 share cells reproduced).
**Now in:** BBBAR_MODEL.md, 3.2, 4.2, 4.3, 5.5, 8.

### M1-a: lookup key and class precedence (AGREED and DONE, 2026-11-30)
**Context/facts.** `mode_key` finds the row of every exclusive decay; `dmID` merges signed daughter sets for 19.6 %
of the yield; the B⁻ block swaps BFs vs its partner (0.194 vs 0.494), so c from the own row; truncated lists 5.0 %
of yield, all PYTHIA.
**Decision.** User: key (signed flavor, `mode_key`); precedence veto → SL → inclusive → measured → θ family → N₂
D_s → N₂ → N₁ → charmless; truncated lists by content, flagged; ψ(3770) lines in N₂ (593/594 stay measured, c
0.503); b → uW(→cs̄) in N₁ by content; B⁰ → D_sD_s in the D_s class; D_s(\*)Kℓν fixed PDG c (B⁺ only, 0.03 %);
X_uℓν (0.37 %), charmless τ, X_s weight 1. **Reason.** No `dmID` problems. **Later.** θ "direct" share corrected to
D± (411) only (2026-11-30); flavor rule M1-flavor. **Now in:** BBBAR_MODEL.md, 4.2, 4.3.

### M1-flavor: flavor-ambiguous final states with different c (DONE, 2026-11-30)
**Context/facts.** 515 ambiguous neutral final states, 6 with different c, all charmless, none in the tables; first
code took the B⁰ row. **Options.** (a) B⁰ row; (b) BF-weighted mean. **Decision.** (b), user: c = (BF_B·c_B +
BF_B̄·c_B̄)/(BF_B + BF_B̄). **Reason.** Exact. **Now in:** BBBAR_MODEL.md, 4.2.

### M1-b: which σ_c the toys draw (AGREED and DONE, 2026-11-30)
**Context/facts.** Records silent on drawn σ_c; 4.1 does not draw N₁/N₂ lines (8.2 % of yield); broad D\*\*ℓν has
σ_c besides r_bg. **Options.** (i) by class; (ii) also broad D\*\* (double counts r_bg); (iii) no r_SL-class σ_c
(loses composition).
**Decision.** (i), user: drawn = measured hadronic, r_SL, τ, charmless lines; not drawn = N₁/N₂, broad D\*\*, gap,
X_uℓν; r_SL overlap revisited at B4. **Reason.** Avoids drawing a rate twice. **Now in:** BBBAR_MODEL.md, 5.5;
BBBAR_FIT.md, 8.2.

### M1-c: charmonium-only decays in N₂ (AGREED, 2026-11-30)
**Context/facts.** In N₂ though the prior fit used ≥ 2 open charm; 0.027 % of the yield. **Options.** (i) keep,
record; (ii) move. **Decision.** (i), user. **Reason.** (ii) reopens 3.3 for 0.027 %. **Now in:** BBBAR_MODEL.md,
4.1.

### M1-d: which components carry the weights (AGREED 2026-11-30; superseded in the CRs 2026-12-03)
**Context/facts.** c on every component would double count with SR template normalizations; fakes and continuum
lack B truth. **Options.** (i) comb (both B) and hadB only; (ii) every component.
**Decision.** (i), user; `DEFAULT_SCOPE`. **Later.** User 2026-11-30 (STATED "possible future change"): CR-only
tuning should weight every event; M5 addendum (2026-12-03): every BB̄ event in the CRs, comb + hadB in the SR.
**Now in:** BBBAR_MODEL.md, 1.3, 10.

### M1-scope2: reweighting the inclusive second B (STATED, user 2026-11-30: possible future improvement)
**Context/facts.** User: does the untagged second B of non-comb events need weights? Truth not stored.
**Decision.** User: it enters only ROE and BDT efficiency, not the fit variables; minor, future improvement.
**Now in:** BBBAR_MODEL.md, 1.4, 10.

### M1-focus: long-term scope of the model (STATED, user 2026-11-30)
**Context/facts.** User's comment 3: ultimately one model for BB̄, maybe a simpler one for continuum; truth for
fakeD, fakeL, fakeTracks can be added if needed.
**Decision.** Focus on BB̄ background; other components get a simple model or are taken from MC. **Now in:**
BBBAR_MODEL.md, section 1.3 ("Long-term scope").

### M1-side: side findings of M1 for later points (finding, 2026-11-30)
**Context/facts.** (1) ε charge rule gives R = 5.82 / 7.19, not 6.0 / 7.5; (2) 4.3 ε shares seemed not reproduced;
(3) old yield-by-class table predates externals. **Decision.** (1) R from truth (M2-a); (2) redo; (3) update.
**Later.** (1) 5.8504 / 7.1885; (2) normalization mismatch, reproduces exactly; (3) superseded. **Now in:**
BBBAR_MODEL.md, 6.4, 3.

### M2: parameterized weights (overview) (AGREED and DONE, 2026-11-30)
**Context/facts.** Piece-4 parameters as weights on M1 classes; per-B weight = c × class parameters, comb
multiplies two B, D₁ factor once per event. **Decision.** User (2026-11-30): M2-a to M2-h AGREED, conditional on
the SLME reply (consistent). **Reason.** Rates kept, constants from the same 7-slot classification, start at prior
centers. **Later.** DONE (`bbbar_model_norms.json`). **Now in:** BBBAR_MODEL.md, 6.

### M2-a: ε constant R and the D-side rule (AGREED and DONE, 2026-11-30)
**Context/facts.** Code rule gives R = 5.8504 / 7.1885; record's 6.0 / 7.5 would add +0.156 / +0.246 % at ε = 0.2.
**Options.** (a) R from the 7-slot rule; (b) 6.0 / 7.5. **Decision.** (a), prior 0.2 ± 0.2; D-side PYTHIA list
without stored charm → `n1_py_rest`. User. **Reason.** Only the same rule keeps the rate. **Now in:**
BBBAR_MODEL.md, 4.3, 6.4.

### M2-b: θ ratio and start value (AGREED and DONE, 2026-11-30)
**Context/facts.** S_direct/S_rest = 0.833 (B⁰) / 0.310 (B⁺); no start value recorded. **Options.** (a) start at
prior center −0.35; (b) at 0. **Decision.** (a), user. **Reason.** Parameters start at prior centers (4.1 D).
**Later.** 4.4 θ transfers superseded. **Now in:** BBBAR_MODEL.md, 6.6.

### M2-c: D₁(2420) event weights (AGREED and DONE, 2026-11-30)
**Context/facts.** D₁ on the D side 1.1-1.5 % of yield, effect −0.06 to −0.08 %. **Options.** (a) exact weights;
(b) rounded. **Decision.** (a): w₂ = 1.07311 + 0.046 κ, w₃ = 0.89075; candidate chain only; toy source shared with
the D₁ c (M4). User. **Later.** σ(w₃) = 0.069 supersedes 0.076. **Now in:** BBBAR_MODEL.md, 6.8.

### M2-d: r_SL and r_broad+gap priors (AGREED and DONE, 2026-11-30)
**Options.** (a) r_SL 1.00 ± 0.05; r_broad+gap lognormal median 1, σ_ln = ln 1.86 = 0.621; (b) mean-1 lognormal
(center → 0.76). **Decision.** (a), common to B⁰/B⁺. User. **Reason.** Nominal stays at the corrected c.
**Now in:** BBBAR_MODEL.md, 6.9, 6.10.

### M2-e: gap composition nuisances (AGREED and DONE, 2026-11-30)
**Options.** (a) rate-conserving forms per (flavor, lepton); alternatives D/D\* on η only, non-resonant rate not
conserved, multiplicative η/ππ. **Decision.** (a): k_dds shifts D vs D\*; ν ∈ [0, 1] half-Gaussian on masked lines;
k_etapipi moves 0.5κ of η to ππ. User, conditional on SLME. **Reason.** Composition only. **Later.** k_etapipi
limit 1.6 (M6.7). **Now in:** BBBAR_MODEL.md, 6.11.

### M2-f: PYTHIA multiplicity slope a (AGREED and DONE, 2026-11-30)
**Context/facts.** exp(a(n − n̄)) is not rate-conserving (+1.7 to +2.2 % at |a| = 0.2). **Options.** (a) exp(a
n)/⟨exp(a n)⟩ per (|B|, PYTHIA cell); (b) n̄ per flavor; (c) per class. **Decision.** (a), n = 7-slot n_body, one
a. User. **Reason.** a changes only shapes. **Now in:** BBBAR_MODEL.md, 6.7.

### M2-g: N₁ and the unitarity comparison (AGREED and DONE, 2026-11-30)
**Context/facts.** At start the total B rate is 94.48 / 93.73 %; unitarity needs N₁ = 1.134 / 1.170. **Options.**
(a) one N₁; (b) per flavor. **Decision.** (a), compared with 1.134 / 1.170 (not k). User. **Reason.** Per-flavor N₁
not determined. **Now in:** BBBAR_MODEL.md, 5.4, 6.3.

### M2-h: code of M2; tuning adapter left to M6 (AGREED and DONE, 2026-11-30)
**Context/facts.** Where the weights live and what waits for M6. **Decision.** Code as in the M2 overview; tuning
adapter and removal of the old fakeD factors in M6. **Reason.** Order of MC-order. **Later.** Done in M6.1
(2026-12-04). **Now in:** BBBAR_MODEL.md, section 8.

### M2-SLME: SL/ME working-group reply on non-resonant D(\*)πℓν (checked, 2026-11-30; two questions OPEN)
**Context/facts.** HFLAV 2023 residuals: Dπ 0.26 ± 0.28 %, D\*π 0.03 ± 0.04 %, both compatible with 0; ours Dπ 0.30
%; difference is the D₀\* rate (reply 0.126 %, our table 0.08 %). **Decision.** Non-resonant stays zero; M2-e
consistent. **Later.** OPEN: which D₀\* rate; carry the Dπ leftover on D₀\*ℓν lines. **Now in:** BBBAR_MODEL.md,
6.11, 10.

### M2-pythia: PYTHIA modes 43 vs 63/65 in conjugate blocks (finding, checked 2026-11-30; no action)
**Context/facts.** Blocks differ, truth multiplicities agree within 0.5 point. **Decision.** No action; issue 6e
for Belle II. **Now in:** BBBAR_MODEL.md, 7.

### M2-slots: ntuple slot order (STATED, user 2026-11-30)
**Context/facts.** Code assumes the 7 stored daughters are the first 7 in generator order (photons last in truth;
longest exclusive line 6 daughters). **Decision.** Slot order = generator order, as instructed by the user.
**Now in:** BBBAR_MODEL.md, section 7.

### M3: gap-shape proxy s_gap (AGREED and DONE, 2026-12-01)
**Context/facts.** Recommendation gives harder leptons than rel08 PHSP (mean p\*_ℓ 0.71-0.88 → 1.05-1.17 GeV);
s_gap = 1: +0.81 / +0.53 / +1.57 %, after r_bg refit SR −0.07 %. **Options.** (a) hook now with toy maps, 0 ± 1;
(b) defer to u; (c) (a), nominal 1.
**Decision.** (a), user; analyst to provide gap MC for the maps; one s_gap, factor 1 + s_gap (w(p\*) − 1), rate
with r_bg. **Reason.** Shape becomes a nuisance instead of a lump in u. **Later.** Range (−0.052, 1.145), kept and
flagged (M6.7, 2026-12-05). **Now in:** BBBAR_MODEL.md, 6.12.

### M3-check: resonant gap vs broad D\*\*ℓν (cross-check suggested by the user, 2026-12-01)
**Context/facts.** Mean p\*_ℓ: broad D\*\* 1.15 / 1.20, resonant gap 1.06, PHSP gap 0.89 / 0.85 GeV. **Decision.**
Toy accepted (ordering as physics predicts). **Now in:** BBBAR_MODEL.md, 6.12.

### M3-mix: mixing of the gap samples in the maps (user request, 2026-12-01)
**Decision.** Maps use the R(D\*) note Table 5 mixing (user): Dππ, D\*ππ 50/50 D₁′ + D₀\*; D\*η = D₁′; Dη = D₀\*.
**Reason.** Same recipe as the R(D\*) analysis. **Now in:** BBBAR_MODEL.md, 6.12.

### M3-limits: limits of the proxy (recorded, 2026-12-01)
**Decision.** Accepted: true p\* for reconstructed; no PHOTOS; D\* unpolarized; B⁺ uses B⁰ maps; no ROE effects;
factor only on ntuples. **Now in:** BBBAR_MODEL.md, 6.12, 8.

## 7. Uncertainty of c and propagation (M4, M5)

Source model of the c uncertainties and toys (M4), linearized propagation of the tuning into SR eigen-NPs (M5).
Design-review labels used in BBBAR_FIT.md (section n, I2, I8, I11) are the entries of section 1 here.

### M4-plan: plan of the source model in five points (AGREED, 2026-12-02)
**Decision.** Five points M4.1-M4.5, one at a time (user). **Later.** M4.5 chose the full source model to M5 (not
"leading sources apart, rest lumped"). **Now in:** BBBAR_FIT.md, 8.

### M4-facts: sizes, leading sources and common components (finding, 2026-12-02)
**Context/facts.** Transfer σ, BFs independent: CC-comb → SR 0.37 %, → WC-comb 0.60 %, → WC-tight 0.84 % (vs 0.38 /
0.81 % of 2026-11-24); 13 / 48 of 350 BFs carry 90 / 99 % of the variance; leading 621 B⁰ → D_s\*⁺D⁻ 20.5 %.
Findings (i)-(v) for M4.2 (D_s0\* one-sided, missing LHCb components, BaBar share 4 % not 6 %, ...).
**Decision.** Settled in M4.2 (A1 + L1). **Later.** Final M4: → SR 0.384 %, → WC-comb 0.752 %, → WC-tight 1.057 %.
**Now in:** BBBAR_FIT.md, 1.1, 8.3, 8.7.

### M4.1: How each c is written as a function of named sources (AGREED 2026-12-02, DONE 2026-12-02)
**Context/facts.** Shared sources must move together, node remainders against their feeders; a full rebuild takes
~7 s per toy and its construction depends on drawn values. **Options.** (a) full rebuild per toy; (b) linear source
table frozen at nominal, checked by reproducing every c, σ_c plus ≈ 20 rebuilds; (c) one source per row plus hand
correlations.
**Decision.** (b), user; τ rows as R × partner. **Reason.** Exact for the frozen construction, fast, analytic
covariance; (a) slow, (c) loses node-feeder and τ-partner links. **Later.** Review: one source per 1 ± 1 / limit
line; 2377 sources (estimate ≈ 850); masked rows 40, not 20 (2026-12-05). **Now in:** BBBAR_FIT.md, 8.2;
DECAY_TABLE_AND_PDG.md, 10.2.

### M4.2: The common components (AGREED 2026-12-02, DONE 2026-12-02)
**Context/facts.** Eight candidate common components (BaBar 2011 DDK 4.5-8.4 %, φπ, D sub-decays, f₊₋/f₀₀ = 1.052 ±
0.031, D_s0\* one-sided, LHCb model, PDG fit correlations, B⁰/B⁺ SL pairs); 1, 2, 3, 6 already inside quoted
errors. **Options.** (A1) carve out of σ_c / (A2) on top (double counts); (L1) all / (L2) only those ≥ 0.05 %.
**Decision.** A1 + L1, user; 4 ±1.5 % anti-correlated on measured hadronic rows; 7 not included; r_s-external to
M5. **Reason.** No double counting. **Later.** 19 components; review fixed f₊₋/f₀₀ leaking to externals and SL
rows. **Now in:** BBBAR_FIT.md, 8.3.

### M4.3: How each source is drawn (AGREED 2026-12-02, DONE 2026-12-02)
**Context/facts.** Rows with σ_c/c ≤ 30 % carry 91-97 % of variance; P(c < 0) < 0.04 %; D_s0\* → D_sπ⁰ (100 +0
−19.8) %. **Options.** Shape S1 Gaussian / S2 bifurcated / S3 lognormal; c < 0 P1 clip / P2 redraw; D_s0\* D1
one-sided at PDG central / D2 at mean.
**Decision.** S1, P1, D1, fixed seed 20261202, user. **Reason.** Shape changes < 2 % of the variance. **Now in:**
BBBAR_FIT.md, 8.4.

### M4.4: Analytic covariance or toys (AGREED 2026-12-02, DONE 2026-12-02)
**Context/facts.** Non-linear parts ≤ 2 % of variance; toy precision 2.2 % on σ at 1000. **Options.** (a) analytic
A Σ Aᵀ, toys as check; (b) toys + PCA (noise in eigen-NPs); (c) analytic only.
**Decision.** (a), user. **Reason.** Noise-free eigen-NPs. **Later.** Review: D_s0\* column 0.2 c → 0.319 c.
**Now in:** BBBAR_FIT.md, 8.5.

### M4.5: What M4 hands to M5 (AGREED 2026-12-02, DONE 2026-12-02)
**Context/facts.** 614 rows (350 BFs) in the samples; shared NPs at B10 need named sources. **Options.** (a) full
source model; (b) truncate in M4, rest lumped; (c) row covariance only. **Decision.** (a), user. **Reason.** Exact,
small, one reduction in M5. **Later.** Fingerprint checked by `load_np_outputs`. **Now in:** BBBAR_FIT.md, 8.6.

### M4 implementation: code, checks and sizes (DONE 2026-12-02)
**Context/facts.** User: "implement M4". Toys / analytic 0.962-1.001; 20 rebuilds exact except switching rows.
Transfers (independent → construction → components): → SR 0.37 → 0.384 %, → WC-comb 0.60 → 0.752 %, → WC-tight 0.84
→ 1.057 %. **Later.** Superseded design sizes 0.4 / 0.8 % (11-24), 0.38 / 0.81-0.98 % (11-25). **Now in:**
BBBAR_FIT.md, 8.2-8.7.

### M4 choices: implementation choices 1-8, made in the code for review (record, 2026-12-02)
**Context/facts.** (2) D-species term = rel. error × number of such D (D\* counts as D⁰, D₁/D₂\* as D\*⁺; D⁰ 1.5
%); (4) f₊₋/f₀₀ only on non-SL exact/product/node rows, σ_c up to 26 % (B⁺ → J/ψK⁺ 1.9 %); (6) B⁰/B⁺ pairs share
the smaller error (D\*ℓν 2.24 %); (7) broad τ keeps R; (8) clamped rows keep a gradient. **Decision.** Implementer
choices, not confirmed by the user. **Now in:** BBBAR_FIT.md, 8.2-8.3; rule (2) only here.

### M4 review: independent review by two readers (review, 2026-12-02)
**Decision.** All fixed (f₊₋/f₀₀ leak, lumped `unset:` source, cap order, D-species count, D_s0\* 0.319 c, clamped
gradient); effect ≤ 0.003 points. **Now in:** BBBAR_FIT.md, 8.3.

### M5 plan: propagation into the SR prior, context and five points (AGREED 2026-12-02)
**Context/facts.** User asked what M5 means: weights tuned in the CRs go on SR comb + hadB (B10); M5 computes the c
part of the SR prior through the refit. SR σ no tuning 1.90-2.14 %, free CC-comb normalization 0.34-0.67 %.
**Decision.** Plan M5.1-M5.5 agreed, M5 before M6. **Later.** Where u × D (B6) goes stays open. **Now in:**
BBBAR_FIT.md, 9, 9.1.

### M5.1: What is linearized (AGREED 2026-12-02, DONE 2026-12-02)
**Context/facts.** δθ = H⁻¹ J_θᵀ V⁻¹ J_c δc; on totals only the free parameter moves; constraint must come from
shapes. **Options.** (a) one shared objective, minimized by M6, differentiated by M5; (b) frozen configuration in
M5 (two codes); (c) region totals only.
**Decision.** (a), user; start values on Asimov MC now, tuned point at B8; Gauss-Newton H; ν_nonres fixed.
**Reason.** Tuning and propagation cannot diverge. **Now in:** BBBAR_FIT.md, 9.2.

### M5.2: Yield or shape (AGREED 2026-12-02, DONE 2026-12-02)
**Options.** (a) shape + yield via per-event weight factors (histosys + normsys); (b) per-bin arrays on fixed bins;
(c) yield only. **Decision.** (a), user; one NP name in every channel. **Reason.** A c moves modes in MissM2 ×
p_D_l; independent of SR binning. **Now in:** BBBAR_FIT.md, 9.3.

### M5.2 rule: data and MC are run by the analyst (STATED 2026-12-02)
**Decision.** User: Belle II requires analysts to run data and MC themselves; scripts written and tested here on
mode, truth and synthetic tables; the user runs them. **Now in:** BBBAR_FIT.md, "Outputs at a glance";
PART_B_PLAN.md, 5.

### M5.3: Combination with the uncertainty of the tuned parameters (AGREED 2026-12-02, DONE 2026-12-02)
**Context/facts.** Parameter and c blocks independent except r_s-LHCb (≤ 0.6 %); β analytic. **Options.** (a) two
blocks, r_s-LHCb as shift of the r_s prior center; (b) one combined covariance; (c) (a) without r_s-LHCb.
**Decision.** (a), user, f_s at piece-3 central. **Reason.** Keeps data- and c-driven directions apart. **Later.**
e-μ via joint tuning (M6.3); σ(r_s) 0.092 at f_s = 0.2. **Now in:** BBBAR_FIT.md, 9.4.

### M5.4: Truncation and split (AGREED 2026-12-02, DONE 2026-12-02)
**Context/facts.** ≈ 2160 sources over thousands of SR bins; named sources act in the SR fit. **Options.** Metric
M1 whitened / M2 raw; K1 99 % max 20 / K2 fixed; rest R1 one normsys / R2 drop / R3 one NP; S1 named out / S2
rotated; P1 joint / P2 per lepton.
**Decision.** M1, K1, R1, S1, P1, user. **Reason.** Eigenvalues rank the fit effect. **Later.** 2026-12-04: the
20-NP cap binds (97.78 %). **Now in:** BBBAR_FIT.md, 9.5, 10.2.

### M5.5: Output, code and tests (AGREED 2026-12-02, DONE 2026-12-02)
**Options.** C1 objective in `bbbar_fit.py`, driver `5b_BBbkg_c_propagation.py` / C2 all in `bbbar_toys.py`; O1
`BBbkg_weights/` / O2 `csv_output/`. **Decision.** C1, O1, T1, user; aggregated outputs may be committed and read
by the agent. **Now in:** BBBAR_FIT.md, 9.6, 13, 14.

### M5 implementation: code and first run (DONE 2026-12-02; first run by the user 2026-12-04)
**Context/facts.** User: "implement M5". `bbbar_fit.py`, `bbbar_toys.py`; driver per region as its notebook, PID
weights, no π⁰, MC × 0.25. **Later.** SR binning, D\* veto changed 2026-12-03 (M5 Q2); joint rerun 2026-12-04.
**Now in:** BBBAR_FIT.md, 3, 4, 9, 14.

### M5 implementation facts: M_s reconciled, synthetic dry run (finding, 2026-12-02)
**Context/facts.** M_s = 6.650 / 6.815 % with LHCb lines, 5.683 / 5.779 % without (piece 3: 5.683 / 5.784); σ(r_s)
0.092 at f_s = 0.2. **Later.** Real run: σ(r_s) 0.128 / 0.092 / 0.072 at f_s = 0 / 0.2 / 0.4. **Now in:**
BBBAR_FIT.md, 9.4.

### M5 review: independent review by two readers (review, 2026-12-02)
**Decision.** Fixed: validation truth at θ₀ (36 % → 0.7 %); `rs_beta` D_s1 state; driver SR mask, D\* veto.
**Later.** Mask, veto fixes reverted 2026-12-03 (Q2). **Now in:** BBBAR_FIT.md, 9.7.

### M5 Q1: BCS in the SR fit notebook (asked 2026-12-02, answered 2026-12-03)
**Context/facts.** Notebook 3 selected SR with `lgb_tight` only (no BCS since 2026-12-01). **Decision.** User
(STATED): notebook outdated; SR chain `lgb_tight` → BCS. **Now in:** PART_B_PLAN.md, 12; BBBAR_FIT.md, 2.1.

### M5 Q2: SR fit weights, samples, D\* veto and SR bins (asked 2026-12-02, answered and changed 2026-12-03)
**Context/facts.** SR notebook used no PID/π⁰ weights, D\*\*ℓν broad × 1.435, gap × 0; user: notebook very
preliminary, SR blind, MC only. **Options.** Copy the notebook vs follow Part A.
**Decision.** SR without D\* veto (as Part A); SR bins ≥ 10 expected events; PID weights in every region.
**Reason.** Consistent weighting across the transfer. **Later.** User confirmed PID incl. SR (2026-12-03). 2026-12-26: the SR fit leaves out the D\* veto region (b10-dstveto).
**Now in:** BBBAR_FIT.md, 2.1-2.3; PART_B_PLAN.md, 12.

### M5 Q3: π⁰ efficiency correction (asked 2026-12-02, answered 2026-12-03)
**Decision.** User: π⁰ weights not ready, only for the D\* veto region: none in the driver. **Now in:**
BBBAR_FIT.md, 2.3.

### M5-run1: first M5 run on the ntuples, per lepton channel (finding, user run 2026-12-04; checked 2026-12-04)
**Context/facts.** 1018 SR bins; 20 c eigen-NPs (cap binds, 97.6 %), 34 parameter NPs; SR σ (c / parameter) e 1.06
/ 1.07 %, μ 1.46 / 1.53 %; hadB 35 % of SR vs 18 / 11 % of CC-comb. **Decision.** Shapes constrain most parameters;
validation must test the shapes. **Later.** Joint e + μ (M6.3): 22 parameter NPs, 97.8 %; s_gap σ 0.13 → 0.095.
**Now in:** BBBAR_FIT.md, 10.2-10.4.

### M5-validate: validation of the linearization; M5 DONE (finding, 2026-12-04)
**Context/facts.** Three full refits: refit − linear ≤ 0.0003; joint ≤ 0.0004. **Decision.** **M5 DONE**
(2026-12-04). **Now in:** BBBAR_FIT.md, 10.5.

### M5-sgap-sigma: two expected σ of s_gap (finding 2026-12-04; traced 2026-12-05, MM4)
**Context/facts.** 0.13 per lepton channel (first run) vs 0.095 joint (M6.7). **Decision.** Current value joint
(0.095 ≈ 0.13/√2, MM4). **Now in:** BBBAR_MODEL.md, 6.12.

## 8. The tuning fit (M5 addendum, M6)

Control-region scope, MC statistics, continuum priors, the tuning script (M6.1-M6.8) and its first run on data.

### M5 addendum 1: automatic binning of Part A (AGREED and DONE, 2026-12-03)
**Decision.** User: Part A `auto_cr_bins` (0.1-99.9 % quantiles, 20 bins per axis) for CC-comb and WC-comb, same
rule on MC for the SR; binnings written out. **Reason.** One convention. **Now in:** BBBAR_FIT.md, 2.2.

### M5 addendum 2: MC statistics by Barlow–Beeston-lite (AGREED and DONE, 2026-12-03)
**Context/facts.** User asked why MC statistics were missing (+25 % of bin variance). **Decision.** User: BB-lite,
ν + Σw² in the linearization, closed form in the tuning. **Later.** Shape term added in review; stable form M6.6.
**Now in:** BBBAR_FIT.md, 3.2, 3.3.

### M5 addendum 3: the other components in the control regions (AGREED and DONE, 2026-12-03)
**Context/facts.** M5.1 fixed all but comb and hadB; the model applies to every BB̄ event with known B decays.
**Decision.** User: signal/normalization by the model; "other TDTl" empty; fakeL no prior; fakeD free per region
and channel with D_M sidebands; fakeTracks 20 %; qq̄ from off-resonance; SR stays comb + hadB. **Later.**
Supersedes design priors and fakeD 0.87 / 1.0; normsys linear. **Now in:** BBBAR_MODEL.md, 1.3; BBBAR_FIT.md, 2.5.

### M5 addendum 4: daughter-slot columns and empty sides (STATED, user 2026-12-03)
**Context/facts.** User: slots empty for fakeTracks and particles from Υ(4S) or Geant4. **Decision.** Empty side →
`no_b`, weight 1. **Now in:** BBBAR_MODEL.md, 1.3.

### M5 addendum 5: PID corrections in every region (AGREED, user 2026-12-03)
**Options.** (a) CRs only (user's first answer); (b) every region incl. SR. **Decision.** (b), user, same day.
**Reason.** Same MC weighting across the transfer. **Now in:** BBBAR_FIT.md, 2.3, 15.

### M5-addendum-review: implementation and independent review (finding, 2026-12-03)
**Decision.** Fixed the same day: 5a applies `lgb_comb` itself; deviance shape term; MC stats scale with norms;
normsys linear. **Now in:** BBBAR_FIT.md, 2.5, 2.6, 3.3.

### M5-continuum: continuum prior measured once from off-resonance (AGREED and DONE, user proposal 2026-12-03)
**Context/facts.** Off-res data/MC depends on the cut (1.10 → 1.56 across `continuum_prob`); rerun per fit slow.
**Options.** (a) rerun every fit; (b) measure once per cut (user). **Decision.** (b): `5a_continuum_priors.py`
stores R, width max(|R − 1|, R_err); mismatch stops the fit. **Later.** First values 2026-12-04 (WC-comb μ 1.035,
record wrote 1.036); stale after B7. **Now in:** BBBAR_FIT.md, 2.6.

### M6-context: the old tuning and what exists for the new one (facts, 2026-12-04)
**Context/facts.** Old script: CC-comb only, five-class model by `dmID`, no priors, no BCS, obsolete fakeD factors,
Optuna + Minuit; baseline deviance 713, two weights on bounds. **Decision.** Plan M6.1-M6.5 AGREED (user,
2026-12-04): tuning of the M2 model on the shared objective. **Reason.** Old script fits the deprecated model.
**Now in:** BBBAR_FIT.md, 1; BBBAR_MODEL.md, 1.2.

### M6.1: script layout (AGREED and DONE, 2026-12-04)
**Options.** (a) rewrite in place; (b) old script to `Old_scripts/`, new from scratch. **Decision.** (b) (user):
`scripts/5_BBbkg_tuning.py`; loader in `scripts/tools/bbbar_io.py`. **Reason.** One loader; old model deprecated.
**Now in:** BBBAR_FIT.md, 13, 14.

### M6.2: optimizer (AGREED and DONE, 2026-12-04)
**Context/facts.** ~17 parameters per channel; deviance smooth, curvature = Fisher (0.2 %). **Options.** (a) Minuit
only; (b) Optuna then Minuit (only useful with several minima, none indicated); (c) Gauss–Newton only (no limits,
no HESSE). **Decision.** (a), user; ν_nonres in [0, 1]. **Reason.** Smooth, regularized by priors. **Later.**
Hardened by M6.7. **Now in:** BBBAR_FIT.md, 5.1.

### M6.3: configuration options and defaults (AGREED and DONE, 2026-12-04)
**Context/facts.** 2D + nROE counts events twice; separate e/μ fits would make the SR see shared physics as
independent. **Options.** fit model, regions, joint e+μ or per channel, priors, runs.
**Decision.** Defaults (user): kinematic-2d; CC-comb + WC-comb; joint e + μ with per-channel fakeD, continuum,
fakeTracks; all M2 with priors; run1 + run2. **Reason.** Joint fit carries the e–μ correlation. **Later.** 5b rerun
joint 2026-12-04. **Now in:** BBBAR_FIT.md, 2.1, 2.2.

### M6.4: outputs and checks (AGREED and DONE, 2026-12-04)
**Context/facts.** Repository public; data plots need collaboration approval. **Options.** plots P1 ignored folder
/ P2 committed; checks C1 Asimov closure then data / C2 Asimov. **Decision.** O1, P2, C1 (user); recommendation had
been P1, the user chose P2 knowing the repository is public. **Now in:** BBBAR_FIT.md, 6.1, 7.1.

### M6.5: the old reweighting (AGREED and DONE, 2026-12-04)
**Options.** (a) deprecate, replace by `tuned_weights`; (b) remove now; (c) leave. **Decision.** (a), user.
**Reason.** No gap in the notebooks. **Later.** Signature `tuned_weights(samples, tuning, region, channel, ...)`;
`allow_unusable` (M6.8). **Now in:** BBBAR_FIT.md, 7.2; BBBAR_MODEL.md, 8.

### M6-impl: implementation choices and independent review (DONE, 2026-12-04)
**Context/facts.** Closure fixes ν_nonres at 0; criteria |θ̂ − θ₀| ≤ 0.05 σ_HESSE, |σ_HESSE/σ_exp − 1| ≤ 5 %;
review fixed six findings. **Later.** Closure without limits, safe Gauss–Newton (M6.7). **Now in:** BBBAR_FIT.md,
5, 6.1.

### M6-WC-tight: WC-tight templates get the control-region scope (STATED/AGREED, user 2026-12-04)
**Decision.** `tuned_weights(..., region='WC-tight')` weights every BB̄ event as in the comb regions; fakeD,
continuum, fakeTracks norms 1; not tuned, only validates. **Later.** User 2026-12-05: blind until B9, then
unblinded like the other control regions. **Now in:** BBBAR_MODEL.md, 1.3; PART_B_PLAN.md, 2.

### M6-run1: first tuning run on data (finding, analyst 2026-12-04; checked 2026-12-04)
**Context/facts.** Joint, 23 parameters, 1382 bins. Closure failed (HESSE/expected 0.905-1.000) from deviance
noise; data fit invalid: unprotected GN restart to θ = −1.42 made weights negative; outputs did not mark it.
Data/MC before tuning: window 0.83-0.86, sidebands 0.95-0.98.
**Decision.** Tuned values must not be used; 5b fine. **Later.** M6.6-M6.8 fix the causes; rerun pending.
**Now in:** BBBAR_FIT.md, 11.1-11.4.

### M6-run1-QA: analyst answers on the data/MC difference and request for diagnostics (STATED, 2026-12-04)
**Context/facts.** Analyst: offset and slope present before `lgb_comb`; run1 ≈ run2. **Decision.** AGREED: a
diagnostics script (window vs sidebands, cut, run, component, lepton origin), part of B3. **Now in:**
PART_B_PLAN.md, 5.

### M6-plan2: plan after the first run (AGREED, user 2026-12-04)
**Decision.** M6.6 stable deviance, M6.7 robustness, M6.8 outputs, one at a time, then analyst rerun; data/MC → B3;
piece 5 after a valid tuning; then B4 Use A, B3, C1, B5/B6. **Reason.** Fix code before reading physics. **Later.**
M6.6, M6.7 DONE 2026-12-04, M6.8 2026-12-05. **Now in:** BBBAR_FIT.md, 11.5; PART_B_PLAN.md, 3, 14.

### M6.6: stable deviance (AGREED and DONE, 2026-12-04)
**Context/facts.** ~10⁻¹² rounding noise at real statistics; stable rewrite (r = ν − n, log1p) gives 0 at Asimov,
HESSE/expected 1.0000; `m.precision` failed a real-like toy (0.2-0.7). **Options.** (a) stable rewrite + tests; (b)
`m.precision` only; (c) both. **Decision.** (a), user; tolerance 5 %. **Now in:** BBBAR_FIT.md, 3.3, 6.1.

### M6.7-QA: role of M6 vs steps B4-B8 (answer to the analyst, 2026-12-04)
**Decision.** Reading rule: large data/MC difference expected; no convergence to a physical point = code;
convergence far outside priors = model misses something (B3). **Now in:** PART_B_PLAN.md, 6-10; BBBAR_FIT.md, 11.5.

### M6.7: robustness of the fit, items a-f (AGREED and DONE, 2026-12-04)
**Context/facts.** First run unphysical: no limits, only last attempt kept, GN restart unbounded. **Options.** a
limits / reparameterize / penalty; b keep best attempt; c safe GN then SIMPLEX; d keep ∞ for ν ≤ 0 / continuation;
e mask ≥ 1 / ≥ 10 raw MC; f ν_nonres two stages. k_etapipi alternative (ππ rate ∝ c × BF for κ < 0, bound ≈ −0.16)
not taken, revisit at B4.
**Decision.** a1, b1, c1, d1, e1, f1 (user). **Reason.** Failure came from negative weights, not the mask; d1
chosen over M6-plan2's continuation.
**Later.** Closure without limits (dry run failed: k_etapipi starts on its bound 0; s_gap HESSE/expected 1.13);
k_etapipi 1.999 → 1.599 (M6.7-F1). **Now in:** BBBAR_FIT.md, 5.1-5.3; BBBAR_MODEL.md, 6.11.

### M6.7-F1: k_etapipi upper limit depends on ν_nonres (finding 2026-12-04, AGREED 2026-12-05)
**Context/facts.** η rows ≥ 0 needs κ ≤ 1.60 at ν_nonres = 1; [0, 2) exact only at ν_nonres = 0. **Options.** (a)
1.6; (b) keep [0, 2). **Decision.** (a), user 2026-12-05: 1.599. **Reason.** Valid over the whole ν_nonres range.
**Now in:** BBBAR_MODEL.md, 6.11.

### M6.7-F2: s_gap range from the toy maps (finding 2026-12-04, AGREED 2026-12-05)
**Context/facts.** Range (−0.052, 1.145); σ(s_gap) 0.095 > 0.052. **Options.** (a) keep, flag limits; (b) other
ranges. **Decision.** (a), user 2026-12-05, until gap MC replaces the maps. **Now in:** BBBAR_MODEL.md, 6.12;
BBBAR_FIT.md, 5.2.

### M6.8: outputs of the tuning, items a-f (AGREED and DONE, 2026-12-05)
**Context/facts.** Failed fit not marked (`covariance_valid` true, NaN tokens, closure failure only printed,
`tuned_weights` unchecked). **Options.** a `status.usable`; b `at_limit` flags; c NaN → null; d status in plots; e
data fit after failed closure (unusable) / stop; f `tuned_weights` raises unless `allow_unusable` / warn.
**Decision.** a1-f1 (user). **Reason.** Outputs must state plainly whether usable. **Later.** `tuned_weights`
refuses the first-run JSON. **Now in:** BBBAR_FIT.md, 6.2, 7.1, 7.2.

### M6-rerun: tuning rerun after M6.6-M6.8 (finding, analyst 2026-12-05, commit 4ba2864; checked 2026-12-06)
**Context/facts.** Closure passed (HESSE/expected 0.99998-1.00001, `deviance_at_start` 0). Data fit usable: two
MIGRAD stages valid, stage 2 kept (deviance 1826.5 vs 1829.2), EDM 1·10⁻⁵, HESSE accurate, prior penalty 118.6. On a
limit: θ −0.999 (direct-D± lines of D(\*)D̄(\*)K\* at weight 0: a real pull, 3.6 expected σ from −0.35), k_dds −1.999,
ν_nonres 1.000, k_etapipi 0.000, s_gap 1.145. The four gap nuisances are multiplied by r_bg = 0.128, so the data
barely see the gap composition (data-only σ ≈ expected σ / r_bg ≈ 0.7-1.5, an estimate): flat minimum, corners;
stage 1 sat in another corner 2.7 deviance units higher. HESSE errors and correlations of parameters on a limit are
transform artifacts. Large pulls (N₂ −4.6, r_bg −3.3, r_s +2.5, r_SL +2.0, a = −1.70 free; θ_qq e +4.5/+6.7 vs μ
+1.0/+1.9) all remove soft-D / high-MissM2 components, the direction of the pre-tuning data/MC difference.
Deviance per bin 0.91-1.67, worst in the WC-comb windows; residual excess at p_D_l ≈ 3-3.5 GeV there. Stale
`meta.decisions` pointer to the deleted B1_MODEL_CODE_REVIEW.md. **Decision.** Technically usable, not physics
until B3 explains the data/MC difference; profile scans of θ and the gap nuisances proposed as a separate point.
**Now in:** BBBAR_FIT.md, 11.6.

### SR-blind: SR data never unblinded; WC-tight unblinded at B9 (STATED, user 2026-12-06)
**Context/facts.** Some files said "SR blind until B9". **Decision.** The SR data stay blind for the whole of this
work and are never unblinded here; WC-tight data stay blind until B9, then are unblinded like any control region
(SR-blind applies to every script and selection that could contain SR events). **Now in:** README.md, terms;
BBBAR_FIT.md, 2.7; PART_B_PLAN.md, 2, 5.

### B3-diag: design of the B3 diagnostics script (AGREED, user 2026-12-06)
**Context/facts.** Before the tuning, window data/MC is 0.83-0.86 (sidebands 0.95-0.98), falling with MissM2 and
rising with p_D_l; the tuning absorbs it with large pulls (M6-rerun). The analyst asked (M6-run1-QA) for code that
answers directly: window vs sidebands, before/after `lgb_comb`, per run, per truth component, per lepton origin.
Facts: no tree is BCS-applied; the CC-comb trees carry stored BDT outputs, the deimos_1 trees `B0_<ch>`,
`B0_wc_<ch>` need the BDT evaluated; CC data without a BDT cut contain the SR (never unblinded, SR-blind), WC data
without a cut contain WC-tight (blind until B9); run1 e MC was partly used in the BDT training (PART_A_SR_CUT.md,
3.1). **Options.** 1 form: a script with CSV + US Letter PDF + summary (a) / a notebook (b); 2 variables: p\*_D,
p\*_ℓ, p_D_l, MissM2, nROE (a) / plus the three BDT scores (b); 3 blinding at the no-cut level: remove events whose
BCS candidate passes `lgb_tight` (a) / remove `lgb_tight` candidates before BCS (b) / MC only (c); 4 MC weights:
before the tuning only (a) / also after (b); 5 a continuum-rich slice per channel (a) / none (b).
**Decision.** 1a, 2b, 3a, 4a, 5a (user). Implementation of 3a (stricter form, confirmed by the user 2026-12-06): an event is in the SR
(or WC-tight) if any of its candidates passes `lgb_tight`, so every such event is removed, data and MC alike, in
both D_M intervals, at every selection that is not an existing control region (no-cut level, continuum slice);
CC-comb and WC-comb are kept as tuned (`lgb_comb` and `lgb_tight` are disjoint). **Reason.** Answers the
analyst's questions from one place; the BDT scores show whether the mismatch is already in the BDT inputs; the
continuum slice tests the e/μ split of θ_qq; the SR stays blind. **Later.** Coded and tested 2026-12-06 (`scripts/6_BBbkg_diagnostics.py`, 6 tests); the analyst runs it. **Now in:** PART_B_PLAN.md, 5.

## 9. Documentation and code layout

Pieces of step B1, code layout (piece 5), renamings and the reorganization of 2026-12-05.

### B3-run1: first run of the B3 diagnostics (finding, analyst 2026-12-06, commit 483eba1; checked 2026-12-06)
**Context/facts.** `6_BBbkg_diagnostics.py`, all runs, channels, charges; MC = PID × 0.25 without the model's
nominal weights. Data counts of the comb level equal the tuning's (e.g. CC-comb window e 107 758); its MC is 7.7 %
(window) / 4.9 % (sidebands) above the tuning's start prediction, which carries the nominal c and N₂ weights on BB
events, fakeD from BB included (BBBAR_MODEL.md, 1.3); hence window data/MC 0.77-0.79 here vs 0.83-0.86 there.
(1) Without a BDT cut the sidebands agree (data/MC 1.006-1.012) and the window is 0.975 / 0.982 (CC e / μ), 0.941 /
0.929 (WC); with `lgb_comb` 0.77-0.79 (window) and 0.91-0.93 (sidebands, 97 % fakeD). (2) If everything but comb +
hadB had data/MC 1 at the no-cut level, comb + hadB would be at 0.74-0.77 in all four channel × charge cells (shares
7.5-28 %; an estimate). (3) In the no-cut sidebands (98 % fakeD) data/MC of combinatorial_prob falls from 1.05-1.07 to
0.83-0.86 and of continuum_prob is ≈ 1.06-1.11: the BDT scores are mis-modeled already for fake D, so `lgb_comb`
keeps ≈ 9 % less of the data than of the MC (0.914/1.009) and the continuum slice ≈ 8 % more. (4) p\*_D carries most of
the slope: in the no-cut sidebands data/MC rises from 0.85 to 1.14 (e CC), in the no-cut window from 0.51 to 1.26;
relative slopes at `lgb_comb` +0.36 to +0.70 /GeV (window; WC about twice CC), p\*_ℓ +0.07 to +0.20, MissM2 −0.05
/GeV², nROE −0.03 /track (data/MC falls above ≈ 10 ROE tracks at every level). (5) Continuum slice: 1.10-1.12 in the
window and 1.06-1.09 in the sidebands, e and μ alike (continuum alone ≈ 1.11 e, 1.13 μ, estimate): no e/μ difference
in the continuum rate. (6) run2 is 2-7 % above run1 at every level, also in the no-cut sidebands (0.995-1.010 vs
1.015-1.035). **Decision.** None yet; reading and next point with the user. **Now in:** PART_B_PLAN.md, 5.

### B3-inputs: data/MC of the BDT inputs, composition vs modeling (AGREED, user 2026-12-06)
**Context/facts.** B3-run1: with `lgb_comb` data/MC drops by ≈ 9 % even in the fake-D sidebands and p\*_D carries a
slope. User (2026-12-06): with and without a BDT cut the samples have very different composition, so a real
mis-modeling can be diluted without a cut; conclusions from the no-cut samples need care. Agreed reading: the
sideband fake D come from continuum and from BB events, which the BDT separates, so a wrong continuum share alone
(the continuum slice suggests ≈ +10 % in data) would make data/MC of the scores slope with perfectly modeled inputs;
the no-cut samples serve as contrast, not as the measurement. Inputs: 17 (`utilities.training_variables`: 10
continuum-suppression, 3 D, 4 B variables); `B0_isContinuumEvent` splits fake D; off-resonance data
(`Samples/Data/offres_<run>_luna_1.root`, MC `MC16rd/offres_<run>_luna_1/`) are pure continuum. **Options.** 1 fake D
split qq / BB (a) / not (b); 2 each input in three slices of continuum_prob and of combinatorial_prob (a) / 1D only
(b); 3 off-resonance data vs continuum MC as composition-free reference (a) / not (b); 4 window and sidebands,
no-cut and `lgb_comb`, both charges and channels, same blinding (a) / sidebands only (b); 5 an `--inputs` mode of
script 6 with a ranking by shape χ² (a) / a separate script (b). **Decision.** 1a-5a (user). **Reason.** Within a
slice the mix changes little, so a remaining shape is mis-modeling; off-resonance has no composition question.
**Later.** Coded and tested 2026-12-06 (`6_BBbkg_diagnostics.py --inputs`; slices taken from the no-cut BCS
candidate, no new BCS; quantile bins from the first data sample read; only the run sum and off-resonance written;
the default mode also splits fake D); p\*_D and nROE added with the default bins (user, 2026-12-06); the analyst runs it. **Now in:** PART_B_PLAN.md, 5.

### B3-inputs-run1: first run of the BDT-input check (finding, analyst 2026-12-06, commit e761c12; checked 2026-12-06)
**Context/facts.** Outputs `BBbkg_weights/bbbar_diagnostics_CC+WC_e+mu_run1+run2_inputs*`. Checked with a workflow:
five analysts, two independent re-computations per claim, one critic; claims below are as the re-computations left
them. Ratios are statistical errors only; MC × 0.25. (1) **Composition explains part, not most.** Rescaling MC to
data in each score slice cuts the summed shape χ² of the 19 inputs by 9-27 % in the sidebands and 23-46 % in the
window; one qq and one BB scale cannot fit the six slices (sideband χ² 2368/543/1124/204 for 4 ndf, eCC/eWC/μCC/μWC).
(2) **Continuum is mis-modeled in score, not only in rate.** Off-resonance (pure qq) data/MC 1.11-1.21 (e above μ by
0.04 CC, 0.08 WC; window = sidebands); it falls with combinatorial_prob (μCC 1.141 → 0.940, eCC 1.165 → 1.083).
With qq fixed per slice from off-resonance, the continuum-slice misfit mostly goes (χ² ÷ 5-14). (3) **BB fake D fall
with combinatorial_prob.** With qq fixed that way, the sideband BB data/MC goes comb_lo → comb_hi 0.993 → 0.894 (eCC),
0.958 → 0.908 (eWC), 0.994 → 0.908 (μCC), 0.984 → 0.914 (μWC); this is the ≈ 9 % sideband loss after `lgb_comb`.
(4) **Continuum cannot explain the post-cut deficit.** After `lgb_comb` qq is 2.4-11.4 % of MC; scaling it by the
off-resonance ratio moves the MC by −0.5 to +1.9 %; window stays 0.77-0.79. (5) **Window deficit = low p\*_D.**
After `lgb_comb` window data/MC rises from ≈ 0.25 at p\*_D ≈ 0 to 1.0-1.3 above 1.3-1.7 GeV; no deficit above
≈ 1.2 GeV; present at every nROE. Fake D move from sideband to window within 0-2 % (fakeD_prob > 0.8: window/sideband
1.023/1.011 eCC, 1.027/1.026 eWC, 1.017/1.000 μCC, 1.023/1.020 μWC; rechecked by hand). So a true-D BB background
(comb + hadB, maybe part of sig+norm) is over-predicted: estimated comb + hadB data/MC 0.46-0.56 CC, 0.69-0.71 WC at
the comb level (depends on fixing sig+norm at MC); in WC ≈ 0.97 for fakeD_prob < 0.05 and ≈ 0.66 above 0.15 (critic,
not re-verified). (6) **nROE:** worst input everywhere; BB events have too many high-multiplicity tails in MC
(data/MC 0.55-0.66 at nROE ≥ 14), continuum the opposite (off-resonance 1.8-2.8 at nROE ≥ 10; even nROE ≈ 10 %
below odd, continuum only). (7) **p\*_D slope in the sidebands** is tied to BB events (off-resonance below 2.5 GeV
flat); in the window true-D continuum also rises (off-resonance cont_hi +0.19/+0.21 per GeV, most of it a true-D vs
fake-D yield ratio). cosTBTO is fine off-resonance but bad on-resonance; cause open. (8) **Run2 above run1** by 3-5 %
after `lgb_comb` in window and sidebands (rechecked: e.g. eCC win 0.769/0.801, sb 0.905/0.942); the window/sideband
double ratio is about the same in both runs (≈ 0.85). **Abnormal, raised:** no τ-pair MC sample (judged unlikely to
matter: a few percent at most, and it would make the deficit worse); the off-resonance MC scale 0.25 is assumed,
not checked; the run1/run2 offset; e above μ off-resonance. **Reading (critic, ≈ 75 % confidence for (5)).** Two
BB-side effects: BB fake D pushed to high combinatorial_prob with too many ROE tracks, and a low-p\*_D true-D BB
background over-predicted by 25-50 %. A single comb + hadB scale will not do. **Decision.** Next point B3-grid
(user, 2026-12-06). **Later (user, 2026-12-06).** τ-pair MC is left out on purpose: it contributes almost nothing
after the reconstruction. The off-resonance MC is also 4 × the data luminosity (MC × 0.25 confirmed). Off-resonance
MC may be mis-modeled differently from on-resonance, since it has only continuum events. Cause of the run1/run2
offset unknown. **Now in:** PART_B_PLAN.md, 5.

### B3-truth: where do the soft D come from? (AGREED, user 2026-12-07)
**Context/facts.** B3-grid-run1: in WC the comb + hadB data/MC rises from ≈ 0.1-0.15 below p\*_D = 0.3 GeV to ≈ 1.4
above 1.8 GeV, independent of the BDT scores; a factor 7-10 at low p\*_D is abnormal. nROE and p\*_D are correlated,
so the nROE dependence is not yet separated. True D: `D_mcErrors == 0` (`utilities.TRUE_D`); the ntuples carry
`D_genMotherPDG` and `D_genGMPDG`. Ids from `Samples/dec/evt_rel08.pdl`: D\*+ 413; D\*\* 10411, 10421, 10413, 10423,
20413, 20423, 415, 425 and the 2S states 100411, 100421, 100413, 100423; D_s\*\* 10431, 20433, 10433, 435; ψ(3770)
30443. **Options.** (a) truth breakdown of comb + hadB by D parent in p\*_D bins, plus a p\*_D × nROE grid, one run;
(b) go straight to the H1 multiplicity reweighting; (c) the CC question first (sig+norm vs comb + hadB at mid p\*_D).
**Decision.** (a) (user). **Reason.** Physics (which decays) or technical cause before any correction is designed.
**Later.** Coded and tested 2026-12-07: `6_BBbkg_diagnostics.py --truth`; levels no cut and `lgb_comb` (blinding as
before), per run; the true-D groups (comb + hadB, sig+norm, continuum) split by D parent (B; D\*+ from a B; D\*+ not
from a B; D\*\*; D_s\*\*; ψ(3770); other; none) in p\*_D, nROE, p\*_ℓ; parent shares per merged p\*_D bin; the
mother / grandmother table of comb + hadB in the window in p\*_D ranges 0-0.3, 0.3-0.6, 0.6-1.2, 1.2-3 GeV
(`_truth_parents.csv`); grid p\*_D × nROE with R_cb / R_trueD (merged along nROE within each p\*_D row, MERGE-20).
Outputs `_truth.csv`, `_truth_summary.csv`, `_truth_grid.csv`, `_truth_grid_summary.csv`, `_truth_parents.csv`, `.json`,
US Letter PDF. The analyst runs it. **Now in:** PART_B_PLAN.md, 5.

### nu-run-1218: 5b with the nu_nonres NP, and V1 under v1-limit-rule (checked 2026-12-18; analyst commit 3a16605)
**5b** (`--validate 3`, run 2026-12-18). nu_nonres NP `bbbar_par_nu_nonres_e+mu`: linear σ 0.828 (from the Fisher;
the V1 toys gave 0.90, toys-1217, so `--nu-sigma` is not needed); shift −0.83, refit of the others in units of their
σ: r_bg −1.11, k_etapipi +0.28, k_dds +0.26, r_SL +0.20 (toys: r_bg −0.8 σ). Effect on the SR comb + hadB yields
0.005-0.060 % per term and component (the c block 0.6-4.2 %, the parameter block 1.1-2.3 %): the control regions fix
the gap + broad total, so the r_bg refit absorbs the nu_nonres move; the at-limit HESSE error did not hide a
sizable SR uncertainty. Nonlinear check (`_validation_nu_e+mu.csv`): parameters within 0.15 σ of the linear refit;
the summed SR yield change is a near cancellation (linear −6.3, full −2.8 events of ~21 000, 0.02 %). c-source
validation unchanged (SR miss ≤ 0.97 %).
**V1 merge with `--nps` (run here 2026-12-18; reads committed files only).** SR comb + hadB yield pulls (σ = the
propagated parameter uncertainty with the nu_nonres NP, 1.05-1.38 % of the yield):

| SR term | mean | width |
|---|---|---|
| SR_win_e | +0.010 ± 0.069 | 0.977 ± 0.049 |
| SR_sb_e | +0.006 ± 0.071 | 1.01 ± 0.05 |
| SR_win_mu | +0.019 ± 0.072 | 1.02 ± 0.05 |
| SR_sb_mu | +0.046 ± 0.072 | 1.01 ± 0.05 |

The SR prediction is unbiased and its propagated uncertainty matches the toys' spread. At or near a limit, reported
only: nu_nonres, k_dds, k_etapipi, s_gap. V1 under the rule: FAILED on r_bg (−0.38 ± 0.08; only through nu_nonres,
toys-1217: +0.03 ± 0.11 with nu_nonres at 1) and norm_fakeD_WC-comb_mu (−0.22 ± 0.07). V2 unchanged (WC-comb
sidebands). Open: how to treat r_bg and norm_fakeD_WC-comb_mu (asked 2026-12-18; answered: v1-leftovers below).

### v1-leftovers: V1 leftovers accepted, rule extended (AGREED and IMPLEMENTED 2026-12-18, user)
User 2026-12-18: "yes, accept the leftovers and add the sentence to the V1 rule". Added to v1-limit-rule: a
parameter biased only through a parameter at a limit is reported, not judged. Made testable in
`10_BBbkg_toys.py` (`limit_conditioned`): such a parameter (not at or near a limit, failing its pulls) is reported
when its pull width passes and its pull mean passes (|mean| ≤ 0.2) in the toys whose at-limit parameters
(`at_limit` in the tuning) were fitted at the tuned limit value, within 0.01 HESSE (`LIMIT_TOL`), with at least 20
such toys (`LIMIT_MIN_TOYS`). Accepted leftovers are listed per tuning tag in `V1_ACCEPTED` with their reason and
are reported, not judged; a new tuning starts with none. Caveat: the at-limit toys are a selection; a parameter
correlated with the at-limit one can shift in them (the synthetic test draws the selection independently).
Result on toys-1217 (merge rerun here 2026-12-18, `--nps`): r_bg mean −0.38 in all 200 toys, +0.03 ± 0.11 in the
99 with nu_nonres at 1 → reported (biased only through nu_nonres); norm_fakeD_WC-comb_mu −0.22 ± 0.07, also
−0.23 ± 0.11 at the limit → accepted leftover (tracked under mc-template-bias); the SR yield pulls pass. **V1
PASSED** (v1-limit-rule, v1-leftovers); reported only: nu_nonres, k_dds, k_etapipi, s_gap (at/near a limit),
r_bg (biased only through nu_nonres, the one at a limit; near-limit parameters select no toys), norm_fakeD_WC-comb_mu (accepted). JSON fields `v1_via_limit`, `v1_accepted`,
`v1_judged_failed`; `_pulls.csv` columns `n_at_limit`, `mean_at_limit`, `mean_at_limit_err`, `via_limit`,
`accepted`. `test_v1_limit_rule` extended. Like v1-limit-rule, decided after seeing the toys. V2 still fails on
the WC-comb sidebands (next: the WC-comb sideband study).

### v1-limit-err: at-limit pull mean within 2 × its error of 0 (AGREED and IMPLEMENTED 2026-12-18, user)
Review of v1-leftovers (workflow, 2026-12-18): the at-limit mean was compared with the fixed 0.2 only. User
2026-12-18: "yes, add the 2× error check to the rule". Now also |mean_at_limit| ≤ 2 × mean_at_limit_err
(`LIMIT_MEAN_NSIGMA = 2`; JSON `criteria.limit_mean_nsigma`; test case: at-limit mean 0.15 with error 0.05 is not
excused, with error 0.15 it is). toys-1217: r_bg +0.027 ± 0.109 (|m| ≤ 0.22) → still reported; V1 still PASSED.
Limit of this check (found while implementing it, told to the user): it rejects a small but significant at-limit
bias, but it does not stop a bias unrelated to the limit from being excused by chance when the at-limit toys are
few (the error is then large and 0.2 is the tighter cut): for a bias of −0.38 in all toys, width 1.07, the chance
to be excused is 22 % with 20 at-limit toys, 12 % with 50, 5 % with 99 (simulated). A test that the at-limit and
other toys differ was proposed to the user (answered: v1-limit-diff below).

### v1-limit-diff: the at-limit and other toys must differ (AGREED and IMPLEMENTED 2026-12-18, user)
User 2026-12-18: "yes, add the 2σ difference check to the rule!". A parameter is excused as biased only through a
parameter at a limit only if, in addition, its pull mean in the at-limit toys and in the other toys differ by at
least 2 combined errors, |m_at − m_other| ≥ 2 √(e_at² + e_other²), with at least 20 toys in each group
(`LIMIT_DIFF_NSIGMA = 2`; JSON `criteria.limit_diff_nsigma`; `_pulls.csv` columns `n_other`, `mean_other`,
`mean_other_err`, `diff_sigma`). A bias unrelated to the limit is the same in both groups and is no longer excused
by chance: for −0.38 in all 200 toys (width 1.07) the chance falls from 22 / 12 / 5 % to 2.1 / 2.1 / 1.1 % with
20 / 50 / 99 at-limit toys (simulated with sample errors as in the code; corrected after review, first written 1.5 % for 20). toys-1217: r_bg +0.03 ± 0.11 at the limit vs −0.78 ± 0.09 in the other
101 toys, 5.7σ → still reported; norm_fakeD_WC-comb_mu −0.23 ± 0.11 vs −0.22 ± 0.10, 0.05σ: its bias does not come
through nu_nonres, which is why it is an accepted leftover (v1-leftovers), not excused. V1 still PASSED.
`test_v1_limit_rule`: the same bias in both groups is not excused, a bias only in the other toys is.

### v3-run-1218: first V3 run and SR templates with the nu_nonres NP (checked 2026-12-18; analyst commit 393c97a)
**12** (ν_nonres σ 0.90, tolerance √(2 ndf)): 31 of 40 terms pass. Before the tuning 38 of 40 fail (D_M WC-comb sidebands p 0.40 / 0.045 pass; data/MC
0.83-0.98 per term); after, 0.98-1.01. MissM2 (SR fit variable) 8 of 8 (p 0.04-0.81); D_M 8 of 8; p_D_l 7 of 8
(WC-comb_sb_mu χ² 157.6 → 37.2 / 16, p 0.002); MissM2 × p_D_l 6 of 8 (WC-comb_sb_e 285.0 / 156, WC-comb_sb_mu
194.4 / 148, p 0.006): the WC-comb sideband problem of V2. nROE 2 of 8: χ² 69-1438 → 13-108 per 15 bins; the
remaining shape (in the window terms and CC-comb_sb_e: MC above data at 1-5 and 12-14 tracks, below at 7-9, the data
are narrower; CC-comb_sb_mu: MC above data mainly at 11-14) is the known nROE
mismatch of B3 (B3-inputs-run1, 2026-12-06, item 6), origin open (design review I11); nROE is not an SR fit variable. Proposal:
report nROE, keep it open with I11; no change to the tuning. **7**: the summary gained only the 8 rows of
`bbbar_par_nu_nonres_e+mu` (4 SR terms × comb, hadB): yield change ≤ 0.06 %, shape ≤ 0.75 % per bin (SR_sb_mu
comb); every other row unchanged, as expected.

### wcsb-start: nROE kept open; WC-comb sideband study started (AGREED 2026-12-18, user)
User 2026-12-18: "yes, keep nROE open and start the WC-comb sideband study". nROE: the V3 failures are reported, the
mismatch stays open under I11, no change to the tuning. WC-comb sidebands: V2 fails in both channels (z ≈ 5) and V3
2D in both, p_D_l in μ; MissM2 and D_M 1D pass. First step (here, no new runs): a diagnosis from the committed
tuning, toy and V3 outputs (where the misfit sits, which components and parameters act on the sidebands, what is
already known), with ranked hypotheses and the tests for each; results and options go to the user before any
change.

### wcsb-diag: diagnosis of the WC-comb sideband misfit (FOUND 2026-12-18, here; options open)
Committed outputs only (tuning `_terms.csv` and JSON, toys, V3, B3 diagnostics tables); a workflow of three readers,
a synthesis and a verifier (29 of 33 claims confirmed; the 4 corrections are applied below), plus checks of my own.
Scratch scripts in the session scratchpad (`wcsb/`), not committed.
1. **Not normalization, noise or MC statistics.** After the tuning data/MC is 1.000 (e) and 1.014 (μ) per term.
   The fit deviance is rebuilt exactly from `_terms.csv` (per-bin variance from the pull column): 328.0 / 223
   bins (toys 221.1 ± 21.7) and 286.3 / 192 (191.6 ± 18.5). 87 % (e) and 64 % (μ) of the excess sit in bins with
   prediction ≥ 100; bins below 5 give about 2 %. Only 3 bins per term have |pull| > 3; the pulls are coherent
   across neighbouring cells. The excess is in every 3D tuning since B4-run1 (e 320-350, μ 264-286), whatever
   the p*_D form or the estimator; the CC sidebands stay at 213-254.
2. **Shape.** Data/MC rises with p*_D: e 0.96, 0.90, 0.94, 1.01, 1.00, 1.04, 1.06, 1.04; μ 0.81, 0.90, 0.92,
   1.00, 1.04, 1.11, 1.10, 1.13 (p*_D bins 0-0.2 … ≥ 1.7 GeV). It concentrates at p*_ℓ 0.9-2.1 GeV: there the
   cells at p*_D 0.2-0.6 are low and those at ≥ 1.0 high (about 102 of the 107 excess units in e, 75 of 95 in
   μ). The e and μ residual maps correlate (0.68); the CC sidebands show the same pattern at about half the size,
   the WC window weakly, the CC window not. In-sample estimate: a smooth correction (1 + c0 + c1 p*_D + c2 p*_ℓ +
   c3 p*_D p*_ℓ) per term brings Σ pull² to 231 / 223 (e) and 196 / 192 (μ); a p*_D tilt alone removes 58 (e)
   and 82 (μ), slopes +12 % and +19 % per GeV; in the four windows the same terms remove 3-10.
3. **What fills the sidebands.** MC (B3, before the model's c weights): BB fake D 85-89 %, qq fake D 7-11 %,
   fakeTracks / fakeL about 2 %, true-D comb + hadB 1.2-1.4 %. BB fake D is weighted only on the lepton side
   (`bbbar_model.cr_sides`); the p*_D correction (mx) acts on true D only. Its only own handle is one flat
   `norm_fakeD` per region and channel, shared by window and sideband; it has no shape variance (only the qq
   group has one). The low and high sidebands are one term (composition and the p*_D slope agree across the four
   sub-ranges within noise; D_M 1D passes).
4. **The slope is old and comes from fake D.** B3 (B3-inputs-run1 (7)): the sideband p*_D slope comes from BB events;
   off-resonance is flat. Checked here from `_grid.csv` (comb_x_pD, sidebands, before the tuning): the slope is
   present at every combinatorial_prob level (no cut, prob 0-0.2: WC e 0.94 → 1.08 over p*_D) and steeper at high
   combinatorial_prob, which lgb_comb keeps (> 0.5: WC e 0.83-0.87 → 1.06-1.17; WC μ 0.79 → 1.09-1.24); CC alike.
5. **theta_qq.** theta_qq_WC-comb_e = 4.05 ± 0.50 (scale 1.385), against an off-resonance ratio of 1.095 ± 0.054
   (window, 5a) and 1.106 (sidebands at lgb_comb, 575 events). The qq share of the WC sideband rises with p*_D
   (e 7 % → 41 %, μ 4 % → 31 %), so scaling qq is the only way the model can tilt the sideband in p*_D. Reading:
   the pull is more likely the fit absorbing the fake-D tilt than a real continuum excess (inference;
   theta_qq_CC-comb_e +3.83, theta_qq_WC-comb_mu +1.60, theta_qq_CC-comb_mu −0.47).
6. **Why WC and not CC** (open): before the tuning the CC and WC sideband slopes are similar; after it only WC
   fails. The low-p*_D, high-p*_ℓ WC sideband cells got worse in the tuning (mean z −1.77 → −3.01 in e) while the
   windows' deficit of the same kind (mean z ≈ −19) was removed: the shared parameters are set by the windows.
   norm_fakeD_WC correlates with r_SL (−0.68 / −0.64), a (−0.58 / −0.52), r_bg (−0.41 / −0.37) and pd_kt
   (−0.38 / −0.33). Possible reason: the WC lepton side (about 75 % SL); untested. Also not ruled out: WC-comb is
   read from the raw wc trees with the BDT and the BCS evaluated on the fly, CC-comb from precomputed trees (I9).
7. **Relevance for the SR.** The V1 SR yield pulls pass and MissM2 1D passes in V3. But BB fake D is also 24-27 % of
   the WC window, and the shared parameters that shape the SR comb + hadB templates (r_SL +2.70σ, a, r_bg, pd_kt)
   correlate with the fake-D norms: part of their tuned values may compensate the missing fake-D shape. The shift
   of the SR p_D_l shape must be measured (refit, then 5b / 7), not assumed zero.
Corrections from the verifier: `--no-prior theta_qq_*` is refused by `check_options` (only `--fix` is available
for a normsys); the committed B3 tables have no lepton-origin split for fake D (a rerun of 6 would be needed);
PART_B_PLAN line 324 (B7 cut optimization) says nothing about Part A's fake-D template.
Not yet used: run1 / run2 split of the slope, the `_cutflow.csv` (roeMbc cut changes the high-p*_D ratio by about
8 %), the fakeD_x_nROE grid (WC sideband data/MC 0.55 at nROE ≥ 13.5: link to I11 possible).
Options proposed to the user (2026-12-18): (A) a diagnostic refit with theta_qq e fixed at the MC scale (existing
option), (B) a fake-D p*_D shape nuisance (new code), (C) more checks from committed tables first.

### fixqq-run-1218: option A, theta_qq e fixed (checked 2026-12-18; analyst commit d531cb4)
User 2026-12-18: "yes, please go ahead [with B] and I have committed the results from option A, but it took quite
some time to finish". The run used the default p*_D forms (mx and bins: two tunings); `--pd-form mx` halves the time
of such checks. `python3 scripts/5_BBbkg_tuning.py --fix theta_qq_WC-comb_e theta_qq_CC-comb_e --tag
kinematic-3d_CC+WC_run1+run2_fixqq-e`, mx form: usable; status deviance 2077.5 → 2259.6 (the nominal includes the
two θ² priors, about 31). Per term (nominal → fixed): CC win e 236.0 → 261.2, CC sb e 238.3 → 301.5, WC win e
245.6 → 264.6, WC sb e 328.0 → 387.0; μ terms +2 to +22. norm_fakeD e take over the rate (WC +3.4σ, CC +3.2σ),
N1 +2.6σ, theta_qq_CC-comb_mu −1.8σ. p*_D tilt of the residual (same in-sample estimate as wcsb-diag): WC sb e
slope +0.117 → +0.167 /GeV (Σ pull² drop 58 → 124; data/MC in the top p*_D bin 1.04 → 1.17), CC sb e +0.052 →
+0.088 (19 → 57); windows and μ unchanged. V3 31 → 26 of 40 (MissM2 now fails in WC win e, WC sb e, CC win μ).
Reading: the +4σ theta_qq e pulls are mostly the fit using the continuum (whose share rises with p*_D) to make a
p*_D tilt of the fake-D-dominated sidebands; fixing them moves the tilt into the residual. Supports wcsb-diag H1.
Option B AGREED (user 2026-12-18): a fake-D p*_D tilt, one per region and channel (4 parameters).

### wcsb-tilt: fake-D p*_D tilt, option B (IMPLEMENTED 2026-12-18, here)
User 2026-12-18: "yes, please go ahead". **What.** BB fake D gets a per-event factor 1 + t·x with
x = clip(D_CMS_p, 0, 2.6 GeV) − 1.0 GeV (pivot 1 GeV, so norm_fakeD stays the rate near the middle of the spectrum;
the clip keeps the factor bounded in the few events above 2.6 GeV). One parameter per region and channel:
`tilt_fakeD_CC-comb_e`, `_CC-comb_mu`, `_WC-comb_e`, `_WC-comb_mu`; free, start 0, bounds ±0.6 (the factor stays
positive for x in [−1, 1.6] when |t| < 0.625), no prior. The window and sideband of one region share the tilt, as
they share norm_fakeD. Size expected from wcsb-diag: +0.12 (e) and +0.19 (μ) per GeV in the WC sidebands.
**How.** In the fit each fake-D Part gets a twin Part with weight base·x in group `<fakeD group>|pDtilt`;
norm_fakeD scales both groups and the new Norm kind 'coef' (scale = t) the twin, so ν = s·(H₀ + t·H₁): exact in
any binning, no refill per iteration (the twin shares the base Part's prepared arrays and event weights).
`tuned_weights` applies the same factor per event in the control regions; 5b, 7, 10, 11 and 12 rebuild the
objective from the tuning JSON (`config.fakeD_tilt`; old JSONs read as off). In the SR the tuning does not weight
fake D (as for norm_fakeD), so the SR templates change only through the refitted shared parameters and 5b's NPs. Approximation: the twin is left out of the MC-statistics
variance (sumw2), i.e. the cross term of the tilt with the fake-D template statistics is ignored (|t·x| ≤ 0.4 in
practice, fake-D templates are large).
**Opt-in.** `python3 scripts/5_BBbkg_tuning.py --fakeD-tilt` (tag gets `_fdtilt`); the nominal stays untilted
until the user decides after the run. `check_options` accepts `--fix tilt_*` only with the flag.
**Review (workflow, 2026-12-18; 2 findings, both confirmed and fixed).** (1) `pd_form_shift` did not compare
`fakeD_tilt`, so a tilted mx and an untilted bins tuning could be paired into the p\*_D form systematic; (2) 5b's
NP JSON did not record `fakeD_tilt` and `bbbar_templates.check_inputs` did not compare it, so NPs of an untilted
tuning could be combined with a tilted nominal. Both now refuse a mismatch (absent = off). Fit math: no findings.
**Tests.** `test_fakeD_tilt` (exact match at t = 0, per-event reweighting at a tilted point, toys' shifted Parts,
Asimov recovery within 5 % of HESSE, config round trip, tuning objective, `tuned_weights`, V3 objectives, the two
mismatch guards). Suites 2026-12-18: all files with `-n 4`, 151 passed, 1 failed (`test_v1_toys_b2luigi`; it
passes alone, 7.8 min, so likely a clash between parallel workers; cause not found, to watch); after the review
fixes the four template / 5b / p\*_D form tests and `test_fakeD_tilt` pass. The
Asimov recovery tolerance was first 10⁻³ absolute and failed at 2·10⁻³ (minimizer tolerance on a correlated
direction with norm_fakeD and theta_qq); changed to 5 % of the HESSE error.
**Next (to the user).** Run 5 with the flag (mx only), then compare deviance and V2 per term, V3, theta_qq e,
the shared parameters (r_SL, a, r_bg, pd_kt) and the SR templates against the nominal; open: one tilt shared by
CC and WC (2 parameters) and whether the tilt becomes nominal.

### tilt-run-1218: first tuning with the fake-D p*_D tilt (checked 2026-12-18; analyst commit 8c1cede)
Run: `python3 scripts/5_BBbkg_tuning.py --fakeD-tilt --pd-form mx` → `bbbar_tuning_kinematic-3d_CC+WC_run1+run2_
nominal_fdtilt.json` (valid, usable, 29 free + constrained parameters fitted, was 25). Compared with the nominal mx
tuning (same data, same settings):
- **Fit.** status deviance 2077.5 → 1872.5 (−205 for 4 parameters); prior penalty 56.8 → 37.3.
- **Tilts** (per GeV, pivot 1 GeV): CC-comb e 0.068 ± 0.015, μ 0.082 ± 0.017; WC-comb e 0.204 ± 0.019, μ 0.251 ±
  0.024. None at a limit. Correlation with any other parameter ≤ |0.32| (theta_qq and norm_fakeD of the same region
  and channel). e and μ agree in each region (0.6σ, 1.5σ); CC and WC differ by about 5σ, so one tilt shared by CC
  and WC (design topic 4) does not describe the data. Matches the comb_x_pD grid (steeper slope at high
  combinatorial_prob, i.e. in WC-comb).
- **Per term** (data deviance, nominal → tilt; against the 200 toys of the nominal, toys-1217): WC sb e 328.0 →
  251.0 (z 4.9 → 1.4), WC sb μ 286.3 → 205.6 (z 5.1 → 0.8), CC sb e 238.3 → 220.4, CC sb μ 225.3 → 205.9; windows
  WC e 245.6 → 252.9, CC e 236.0 → 241.1, WC μ 225.1 → 219.6, CC μ 234.7 → 234.3 (p 0.010 as before). Caveat: the
  toys are of the untilted model; proper V2 needs toys of the tilted tuning.
- **Residual p\*_D slope** (data/prediction summed over p\*_ℓ and cos, prediction-weighted line in p\*_D − 1;
  a simpler estimate than wcsb-diag's): WC sb e +0.073 → −0.014 ± 0.010, WC sb μ +0.150 → −0.011 ± 0.015, CC sb e
  +0.033 → +0.005, CC sb μ +0.071 → +0.020; windows unchanged (|slope| ≤ 0.02). The low-p\*_D deficit in the WC
  windows (data/prediction 0.88-0.90 in the first bin) stays.
- **Continuum.** theta_qq WC e 4.05 → 2.07σ, CC e 3.83 → 3.07σ, WC μ 1.60 → −0.16, CC μ −0.47 → −1.09. CC e is
  still pulled by 3σ.
- **Shared parameters** (shift in units of the nominal HESSE error): pd_beta 0.179 → 0.215 (+2.7σ), pd_kt 0.876 →
  0.736 (−1.6σ), a −0.210 → −0.117 (+1.3σ), r_SL 1.135 → 1.144 (+0.6σ), N2 +0.6σ, N1 +0.5σ, r_bg +0.2σ;
  k_etapipi 0.047 → 0 (now at its limit); norm_fakeD WC e 1.026 → 1.079 (+3.2σ), WC μ 0.999 → 1.057 (+3.6σ) (the
  rate at the 1 GeV pivot; the fake-D mean p\*_D is not 1 GeV, so the norm and tilt trade); nu_nonres stays at its bound. pd_kt, pd_beta and a shape the comb p\*_D
  spectrum, so the SR templates will move; their size shows only after 5b and 7.
- **V3.** 31 of 40 in both. Fixed: p_D_l and MissM2 × p_D_l in WC sb μ. New failures: MissM2 WC win e (χ² after
  32.4 → 44.0, 20 bins; p 0.039 → 0.0015, limit 0.01 is χ² 37.6) and MissM2 × p_D_l WC win e (178.3 → 196.0, 147
  bins; p 0.040 → 0.0043, limit χ² 189.8).
  MissM2 × p_D_l WC sb e still fails (285.0 → 234.0, 156 bins). nROE 2 of 8 (I11).
Reading: the tilt removes the main V2 failure and most of the theta_qq e pulls with a well measured, region
dependent fake-D slope; the cost is a small worsening of the WC e window and a shift of the comb p\*_D shape
parameters. Numbers re-derived by an independent agent (workflow, 2026-12-18).
Options to the user (2026-12-18): (1) adopt the tilt as nominal and run the full chain on it (5 with both forms,
5b, 7, toys, scans); (2) keep it as a systematic variant only; (3) first look at the WC e window (separate window /
sideband tilts, or the continuum shape) before deciding.

### tilt-nominal: the fake-D p*_D tilt becomes nominal (AGREED and IMPLEMENTED 2026-12-18)
User 2026-12-18: "yes, adopt the tilt as nominal and give me the commands" (option 1 of tilt-run-1218; recommended:
the untilted fit fails V2 at z ≈ 5 and needs a +4σ continuum pull; the tilt is measured to ≥ 4σ and removes both).
**Implemented.** `scripts/tools/bbbar_settings.json`: `fakeD_tilt: true` (optional key, default false; must be a
bool) and tag `kinematic-3d_CC+WC_run1+run2_nominal_fdtilt`. `5_BBbkg_tuning.py`: `--fakeD-tilt` /
`--no-fakeD-tilt`, default from the settings; the tag ends in `_fdtilt` with the tilt and never without it (so
`--no-fakeD-tilt` writes the old `..._nominal_mx/_bins` names). 5b, 7, 8, 9, 10, 11 and 12 take `--tuning` and follow
the JSON. The old nominal outputs (`..._nominal_mx`, toys-1217, 5b and templates of nu-run-1218) stay as the
untilted reference. V1_ACCEPTED (v1-leftovers) is keyed by the old tag; the new toys are judged without accepted
leftovers until a decision. Test `test_b5_settings` covers the defaults, the flag in both directions and the tag; test_bbbar_tuning.py 26 of 26 passed (-n 4, 13.9 min).
**To watch** (from tilt-run-1218): the WC e window (MissM2 and MissM2 × p_D_l fail in V3), theta_qq CC e still
+3σ, the shifts of pd_beta, pd_kt and a in the SR templates, and k_etapipi at its limit.

### tilt-chain-1219: the chain on the tilt nominal (checked 2026-12-19; analyst commit f4d3b9c)
Analyst ran `5_BBbkg_tuning.py` (both forms), 5b `--validate 3`, 11 `--batch` and 7 on tag
`kinematic-3d_CC+WC_run1+run2_nominal_fdtilt`; 10b toys still running (8 jobs of 25 toys, > 4 h). Checked by a
workflow (4 checkers, each verified by an independent agent; one rounding slip corrected, nothing else wrong).
- **5.** `_fdtilt_mx.json` is byte-identical to tilt-run-1218's `_fdtilt.json` (deterministic rerun). bins: valid,
  usable, deviance 1824.6 (untilted bins 2024.8), tilts within 0.2σ of mx; EDM 9·10⁻⁵ (mx 3.7·10⁻⁶), HESSE
  accurate. At a limit in both forms: nu_nonres, k_etapipi (0). Prior pulls > 2σ: theta_qq CC e +3.07 (bins
  +2.87), N2 −2.67 (−2.95), r_SL +2.87 (+2.32), theta_qq WC e +2.07. V3 31 of 40 in both forms, the same 9
  failures (nROE 6, MissM2 and MissM2 × p_D_l WC win e, MissM2 × p_D_l WC sb e); MissM2 WC win e χ² 44.0 (mx),
  52.1 (bins, p 1.1·10⁻⁴) over 20 bins. p\*_D form systematic per CR term ≤ 0.23 % (as untilted).
- **5b.** `config.fakeD_tilt` true, 28 fitted (24 + 4 tilts), linearized at the tuned values. 59 NPs (20 c eigen,
  10 named, 28 parameter eigen, nu_nonres); kept fraction 0.977. nu_nonres NP σ 0.828 (0.828), SR effect ≤ 0.03 %.
  Validation: SR miss 1.04 / 0.81 / 0.49 % (untilted 0.97 / 0.84 / 0.42 %), linear vs refit ≤ 1.6 %; nu check
  0.154σ (as before): pass. SR prior (comb + hadB, all NPs) 1.57 / 2.03 / 1.70 / 2.48 % (win e, win μ, sb e,
  sb μ), within 0.02 points of untilted. k_etapipi at its bound but linearized as free (SR effect ≈ 0.07 %).
- **11 (V2 scans).** 651 points, all valid, reference = tuning deviance 1872.5295; 28 of 29 pass, the 4 tilts
  with σ 0.995-1.006 × HESSE. k_etapipi fails: tuned at its lower limit 0, one-sided, σ_hi 0.68 (< 0.8), the same
  at-limit pattern as toys-scans-1216 (it passed untilted at 0.047).
- **7.** Inputs consistent (tilted mx, bins, NPs). SR yields comb + hadB +0.47 % (win e), +0.49 % (win μ), +0.45 %
  (sb e), +0.56 % (sb μ), via N1, N2, r_SL, r_bg. Blocks (comb + hadB, quadrature): c unchanged, parameter NPs
  slightly smaller, p\*_D form 10-30 % smaller (mx moves towards bins through pd_kt, pd_beta, a), nu_nonres
  ≤ 0.06 %; all blocks together 1.79 → 1.72 % (win e), 2.63 → 2.47 % (win μ), 2.43 → 2.27 % (sb e), 3.37 → 3.13 %
  (sb μ). The nominal shape change bin by bin is not checkable here (npz not committed, sr-templates-run).
**Open (to the user, 2026-12-19):** k_etapipi at its limit fails the V2 scan rule (no at-limit rule for the
scans yet; proposed: report, not judge, as v1-limit-rule); toy speed: `--per-job` smaller (see the reply).

### scan-limit-rule: the at-limit rule for the V2 scans (AGREED and IMPLEMENTED 2026-12-19)
User 2026-12-19: "yes, add the at-limit rule to the scans!". **Rule.** A parameter AT a limit in the tuning (status
`at_limit`) whose profile fails only the width criterion (Δ = 1 crossing outside 1 ± 0.2 of HESSE) is reported
(`limit_reported` per parameter, `v2_limit_reported` in the verdict), not judged: at a bound HESSE is not the profile
width and only one side is open (as v1-limit-rule for the toys). A lower minimum, a non-monotone side or an invalid
fit still fail it; near a limit is not enough. Code: `bbbar_scans.evaluate` / `verdict` (`SCAN_LIMIT_RULE`), script
11 prints the reported parameters, the PDF labels them "reported (at limit)". Test: `test_profile_scans` (reported
when only too wide at a limit; a lower minimum at a limit and a too-wide profile near a limit still fail).
**Re-judged here** from the committed `_points.csv` (the summary recomputed identically apart from the new column):
tilt nominal (`..._nominal_fdtilt_mx`): V2 profiles PASSED, `v2_failed` [], k_etapipi reported (tuned at its lower
limit 0, σ_hi 0.68); JSON (`remerged` note), summary and PDF rewritten. The untilted scans are unchanged (PASSED,
nothing reported).

### toy-jobs: shorter toy jobs on the s queue (AGREED and IMPLEMENTED 2026-12-19)
User 2026-12-19: 25 toys per job took more than 4 hours (8 jobs); "set the per-job default to 5 toys per job" and use
the s queue, which runs more jobs at once. KEKCC limits (analyst, `bqueues -l`): s priority 120, CPU limit 150 min,
run limit 300 min, 800 jobs per user; l priority 100, CPU 1200 min, run 2400 min, 1200 jobs per user; both 4 GB.
**Changed** in `10b_BBbkg_toys_b2luigi.py`: `--per-job` default 5 (5 × about 11 min ≈ 1 h; 200 toys = 40 jobs),
`--queue` default s, a warning when `--per-job` > 10 on s (`S_QUEUE_MAX_PER_JOB`), the timing hint aims at 1 h
(`TARGET_JOB_HOURS`, was 2). The samples-cache job (loading 808 s in probe-1214) fits s too. Script 11 keeps l: its
jobs make up to 12 fits (about 2 h), too close to s's CPU limit. Job files are named by first-last toy, so a run
already started keeps its own `--per-job`. Tests 2026-12-19: `test_profile_scans` passes; test_bbbar_b2luigi.py 3 of 3
(including `test_v1_toys_b2luigi`, which failed once under `-n 4` on 2026-12-18).

### fdwin: free fake-D window / sideband factor per region (IMPLEMENTED 2026-12-20, user)
User 2026-12-20: "yes, add the free fake-D window/sideband factor per region" (option (a) after v4-split-run).
**Why**: V4 fails because the single-region tunings share comb + hadB vs fake D differently (r_SL against the
region's fake-D norm, about −0.8), and the gap sits in the mid-p\*_D window while the sidebands agree. If the fake-D
window / sideband ratio is wrong in a region, a free ratio should take it up and N1 / r_SL of the two single-region
tunings should come together.
**What** (`bbbar_io.build_cr_objective(fakeD_win=True)`; `5_BBbkg_tuning.py --fakeD-win`; `BBBAR_FIT.md`, sections
2.5 and 6.4): the BB fake D of the window terms goes in the group `<fakeD group>|win` (tilt twin
`<fakeD group>|win|pDtilt`), scaled by norm_fakeD_<region>_<ch> and the tilt as before and by one more free Norm
win_fakeD_<region> (start 1, > 10⁻³, no prior), shared by e and μ (the user asked for one per region). Not nominal:
off by default, tag suffix `_fdwin`, config `fakeD_win` and `fakeD_win_form`.
- Threaded: tuning_settings / tuning_objective (scripts 10, 11, 13), V3 (`component_label` now marks only the tilt
  suffix as fakeD-tilt, so the window group stays fakeD), V4 (`own_names` includes win_fakeD_<region>, so it is
  refitted in the target; `fakeD_win` in SAME_SETTINGS), 5b (passes and records it), `bbbar_templates.check_inputs`
  and `pd_form_shift` (refuse to mix).
- `tuned_weights` refuses an fdwin tuning in the control regions (per-candidate weights do not know the D_M
  interval); script 6 diagnostics therefore do not run on it. The SR is not affected (no fake-D norms there).
- Reading V4 with it: the window factor is a target nuisance, so it can take up part of the window gap; judge it
  by Δ, by whether the single-region N1 and r_SL now agree, and by the fitted factors (a factor far from 1 in one
  region, with N1 / r_SL then consistent, points at the fake-D model).
- Test `test_fakeD_win` (`scripts/tests/test_bbbar_tuning.py`): groups and Norms, exact reproduction at 1, exact
  scaling of the window fake D (tilt included) of one region and nothing else, Asimov fit recovers 1.25 / 0.85, the
  tag helper, config, tuning_objective deviance, the tuned_weights refusal, V3 labels and sums, V4 own nuisances,
  pairing checks.
- Review 2026-12-20 (workflow, adversarially verified): the cut scan (`bbbar_cutscan.evaluate`, script 9) rebuilt
  the objective without the window factor (fixed); the tuned_weights refusal was too wide (WC-tight and norms=False
  are not affected; now only the tuning's own regions with norms); V4 criteria and docstrings named only norm_fakeD,
  tilt_fakeD, theta_qq as refitted (fixed). Raised to the user, not changed: refitting win_fakeD_<target> in V4 lets
  the target window take up part of the gap, so V4 loses power with fdwin (by design of the study; read with the
  single-region N1 / r_SL).
- Full suite 2026-12-20 (pytest -n 4, before the review fixes): 156 passed, 2 failed (the two b2luigi tests, which
  start fresh subprocesses; they overlapped a 35 s mutation check of `bbbar_io.py`); both rerun on the committed
  code: 2 passed. `test_fakeD_win` rerun after the review fixes: passed; with the window group removed it fails.

### v4-fdwin-run: the fdwin study does not close the V4 gap (checked 2026-12-20)
Analyst commit fc03931 ran script 5 with `--fakeD-win` (CC-comb alone, WC-comb alone, joint) and script 13 on the
single-region pair (tags `..._nominal_fdtilt_fdwin`, `kinematic-3d_xpred_run1+run2_nominal_fdtilt_fdwin`). All
fits valid and usable; V3 unchanged (16 / 20 per single region, 31 / 40 joint).
- **Single-region tunings do not move:** N1 0.569 ± 0.037 (CC) vs 0.801 ± 0.040 (WC), r_SL 1.046 ± 0.028 vs
  1.207 ± 0.024: the same 4.2σ and 4.4σ split as v4-run. Own window factors: win_fakeD_CC-comb 0.999 ± 0.045,
  win_fakeD_WC-comb 0.863 ± 0.057.
- **V4 with fdwin:** CC → WC Δ +0.008 (e, 1.0σ), +0.017 (μ, 1.4σ), but only because the WC window factor refits
  0.86 → 1.31 (and the WC fake-D norms 1.00 → 1.20 / 0.98 → 1.17). WC → CC Δ −0.046 (e, −4.1σ), −0.078 (μ, −4.6σ)
  with the CC factor pulled 1.00 → 0.75. Window deviance against the own tuning still +208 / +137 (WC e / μ) and
  +149 / +138 (CC e / μ): the shape does not carry over either. σ_par fell (0.021 → 0.005 for CC → WC e) because the
  window factor takes up the parameter spread.
- **Joint tuning:** win_fakeD_CC-comb 0.841 ± 0.035, win_fakeD_WC-comb 0.915 ± 0.041; N2 0.58 → 0.83, r_s
  1.38 → 0.92: the joint fit parks the tension in the CC window factor.
- The reported deviance rises with the extra factor (WC 930.9 → 937.5, joint 1872.5 → 1877.6): expected, the fit
  minimizes the quasi-likelihood, not that deviance; not a fit failure.
**Reading:** the fake-D window / sideband ratio is not the cause; the tension is in the comb + hadB model (what sets
CC relative to WC). fdwin stays a diagnostic, never the nominal. Options put to the user: a per-region comb
normalization (b), a missing-physics check first (recommended), or accept and carry u (c). User 2026-12-20: the
missing-physics check (b6-pairs).

### b6-pairs: pair truth of comb + hadB in CC and WC (IMPLEMENTED 2026-12-20, user)
User 2026-12-20 chose "look for missing physics first" and approved the design ("Yes, your proposal sounds good").
**Why** (from the committed diagnostics and V4 bins, untuned and tuned): above p\*_ℓ ≈ 1.2 GeV 75-98 % of CC comb has
a primary lepton, which in CC needs a mixed B⁰ pair or an upper-vertex D; below, CC is mostly cascade leptons
(46-85 %). WC comb is mostly unmixed primary + lower-vertex D (80-99 % above 1.0 GeV). CC → WC: the CC tuning's WC
comb + hadB falls from 0.91 to 0.80 of WC's own with rising p\*_ℓ; WC → CC: a flat +8 %. The model has no knob for the
mixed / unmixed balance after selection, for D → ℓX branching fractions and spectra (c corrects B decay lines only),
and only ε for the D⁺ share from B⁰ vs B⁺.
**What** (`scripts/tools/bbbar_pairs.py`, driver `scripts/14_BBbkg_pair_truth.py`; a separate script rather than a
script 6 mode because it needs the tuning loader and `tuned_weights`): every comb and hadB candidate of CC-comb and
WC-comb (loaded as the tuning does) gets three labels:
- pair: B0B0_OF (unmixed), B0B0_SF (mixed), B0B0_unk, B+B-, hadB, other. Flavour of a side's B: the classification's
  b_flavor; else the D's (lepton's) generator mother or grandmother if it is a B of the classified |B|; else on the
  D side for `n1_*` classes (single charm, lower vertex) the D charge (B̄⁰ = −511 → D⁺).
- d_vertex: lower if sign(D PDG) · sign(B flavour) < 0, upper if > 0, else unk.
- l_origin: primary, tau, casc_D0, casc_D+, casc_Ds, casc_Lc, casc_other, charmonium, other.
Histograms in p\*_ℓ × p\*_D (the kinematic-3d edges), D_M window and sidebands (`bbbar_io.D_SIDEBANDS`; the band
between is dropped), per weight set: nominal (start point, c on) and the joint, CC-only and WC-only tilt-nominal
tunings (base weight × model weight, `tuned_weights(norms=False)`). Derived: fingerprints dY/Y of comb + hadB in the
window for δ = 10 % of each hypothesis (mixing rate-conserving: SF × (1 + δ), OF × (1 − δ χ/(1 − χ)), χ_d = 0.1858;
cascade per species and all; upper-vertex D; B⁺B⁻; τ; primary as an r_SL-like reference; hadB), per p\*_ℓ bin and
in total; verdict: d_CC, d_WC, d_WC − d_CC and needed δ = δ · g / (d_WC − d_CC) with the V4 gap
g = (Δ(CC → WC) − Δ(WC → CC)) / 2 from the tilt-nominal V4 table (e 0.145, μ 0.183). First order, no refit: a
hypothesis is a candidate only if its needed δ is plausible for what is known about that rate.
- Review 2026-12-20 (independent agent): sign conventions, mixing formula, gap sign and helper use confirmed; fixed:
  a generator mother contradicting the classified |B| blocked the grandmother and the n1 fallback; the sideband
  label included 1.85-1.855 and 1.885-1.9 GeV. Added: the share of B⁰ pairs with unknown flavour next to the mixing
  verdict (`unk_share_CC/WC`), since those pairs are not scaled by the mixing fingerprint. Caveat kept: V4's Δ is
  after the target-nuisance refit; the fingerprints are not.
- Test `scripts/tests/test_bbbar_pairs.py` (4): labels on hand-made candidates, fingerprint and verdict arithmetic
  and the V4 gap, weight sets and outputs on the synthetic samples (US Letter PDF, `--from-csv`), the driver's
  refusal of fdwin tunings and of tunings with different runs. Mutations caught: lower / upper sign flipped, mixing
  without the χ/(1 − χ) factor.
- Full suite 2026-12-20 (each test file in parallel, fresh container, after the review fixes): 161 passed, 1 failed:
  `test_bbbar_tuning.py::test_profile_scans` needs b2luigi, which would not install here (luigi wheel build fails;
  `test_bbbar_b2luigi.py` skips without it). Not related to this change; it passed on 2026-12-19 with b2luigi.
  Cause (2026-12-21): the container has Python 3.13 and luigi 3.8.1 (needs tenacity ≥ 9); b2luigi 1.3.0 pins
  tenacity < 9, so pip backtracks to an old luigi whose setup.py fails on Python 3.13. Installed instead with
  `pip install --no-deps "b2luigi>=1.3.0"` plus `parse colorama cachetools webdavclient3 typer shellingham xrootd`:
  `test_profile_scans` then passes (and `test_bbbar_b2luigi.py`, 3 of 3), so the suite is 162 of 162.

### b6-pairs-run: pair truth checked; too much upper-vertex D⁺ is the best first-order candidate (checked 2026-12-21)
Analyst commit d22bdbf ran `python3 scripts/14_BBbkg_pair_truth.py` (tag `kinematic-3d_run1+run2_nominal_fdtilt`;
weight sets nominal, joint, CC, WC; V4 gap g = 0.155 all, 0.145 e, 0.183 μ, reproduced from the V4 table). All
outputs present; PDF 3 pages, US Letter. Checked 2026-12-21 from the committed CSVs.
- **Shares** (D_M window, comb + hadB; nominal and joint alike): CC above p\*_ℓ 1.3 GeV is half mixed B⁰ (45-51 %)
  and half upper-vertex D (42-50 %: B⁺B⁻ 27-32 %, unmixed B⁰ 15-20 %), cascade ≤ 9 %; below 0.9 GeV CC is cascade
  54-63 % plus hadB 20-31 %. WC above 1.3 GeV is unmixed B⁰ 64-70 % and B⁺B⁻ 27-32 %, lower vertex, mixed ≤ 2 %;
  below 0.9 GeV cascade 38-59 %, τ / other 10-30 %. No primary lepton has an unknown B⁰ flavour; unknown-flavour B⁰
  pairs (cascade side) are 5-11 % of CC, 1-5 % of WC. The shares alone cannot tell mixing from upper-vertex D.
- **Verdict** (totals, first order): no single hypothesis has a plausible needed δ. Mixing −53 to −100 %,
  upper-vertex D −60 to −103 %, cascade (all) −33 to −57 %, D⁺ cascade −54 to −94 %, hadB −70 to −182 %, B⁺B⁻
  +165 % or more (sign unstable), τ ≥ +780 %; primary (r_SL-like reference) +34 to +56 %.
- **Shape** (added in this check, from `_fingerprints.csv`, the main table and the V4 `_bins.csv`): the gap rises
  with p\*_ℓ, g = 0.07-0.12 below 0.9 GeV and 0.17-0.23 above 0.9 GeV (window, e and μ). Per p\*_ℓ bin the needed δ is
  stable only for upper-vertex D (−0.29 to −0.57 at p\*_ℓ ≥ 1.3 GeV), mixing (−0.24 to −0.42 there) and, below
  0.9 GeV, cascade (all −0.20 to −0.29); each has the wrong sign or no lever elsewhere. Weighted least squares of g
  per (p\*_ℓ, p\*_D) window bin (97 bins, e + μ, σ from var_cross of both directions, bins taken as independent, so
  χ² is indicative) against (d_WC − d_CC) of each hypothesis: χ² 889 with none; upper-vertex D alone 276-301
  (δ −0.48 to −0.59 over the four weight sets), mixing alone 402-450 (−0.31 to −0.33); upper-vertex D + cascade
  (all) 156-169 (−0.42 to −0.51 and −0.27 / −0.28), mixing + cascade 245-304; with mixing and upper-vertex D both
  free, mixing goes to −0.08 to −0.10 and upper-vertex D stays at −0.40 to −0.48. So the p\*_D shape picks
  upper-vertex D over mixing. The second, low-p\*_ℓ term is not identified: cascade (all, D⁰ or D⁺) and primary
  (+0.31 to +0.33) fit equally well; it may be the tunings' N1 / r_SL response rather than a second effect. The
  split of upper-vertex D into its B⁺B⁻, B⁰ and hadB parts is not determined (shapes strongly correlated).
- **Against measurements** (PDG 2026 via the `pdg` API: B⁺ → D⁺X 2.5 ± 0.54 % S041.382, B⁰ → D⁺X < 3.9 % S042.292
  (BaBar 2007 2.3 ± 1.1), B⁺ → D⁰X 8.6 ± 0.7 % S041.380, B⁰ → D⁰X 8.1 ± 1.5 % S042.290; χ_d 0.1849 ± 0.0010
  S042CHD). Upper-vertex D⁺ X of the model from generator truth (`Samples/mc_truth`, the decomposition of
  `BBBAR_MODEL.md` section 6.5: measured lines + N₂ (unmeasured + PYTHIA, D_s class × r_s); θ and a not applied),
  B⁰ / B⁺: 3.26 / 3.50 % with c, 3.10 / 3.33 at the start point, 2.79 / 3.03 (CC tuning), 2.41 / 2.67 (WC), 2.31 /
  2.57 (joint); upper-vertex D⁰ X 7.88 / 7.58 at the start point, 6.24 / 6.11 joint (N₂ 0.58). The MC's D⁺ share of
  upper-vertex non-strange D is 0.28 / 0.31 against 0.22 ± 0.10 / 0.23 ± 0.05 measured. Halving upper-vertex D⁺ from
  the start point gives 1.7 % for B⁺ (1.5σ below PDG); from the joint point 1.3 % (2.2σ below). Mixing at −30 % is
  excluded (χ_d known to 0.5 %).
- **Reading**: the best candidate is too much upper-vertex D⁺ (W → c̄s → D⁻ from a B̄) in the MC: the right sign in
  every bin, the right p\*_ℓ and p\*_D shape, and the direction of the known MC excess in B⁺ → D⁺X (+2σ,
  `BBBAR_MODEL.md` section 6.2). N₂ cannot fix it: it scales upper-vertex D⁰ with D⁺ (the joint fit's N₂ 0.58,
  −2.7σ from its prior, brings D⁺ X near PDG but D⁰ X 3.5σ below). The first-order size (about −45 to −55 % of the
  tuned rate) is 1.5-2σ beyond the measurement, and V4's Δ is after the target-nuisance refit while the fingerprints
  are not; only a refit with the parameter can tell whether it closes V4.
- Raised, not changed: `bbbar_pairs.CHI_D` = 0.1858 (PDG 2024) vs 0.1849 ± 0.0010 in PDG 2026 (changes the mixing
  fingerprint by 0.7 %, immaterial); on page 1 of the PDF the legend covers the low-p\*_ℓ bars of CC-comb e.
**Options put to the user** (2026-12-21): (a) a new parameter for the D⁺ share of upper-vertex non-strange D,
rate-conserving against upper-vertex D⁰ (N₂ keeps the wrong-sign D total), prior from the PDG / BaBar D⁺X and D⁰X
rates, then rerun the single-region and joint tunings and V4 (recommended); (b) a per-region comb normalization;
(c) accept the gap and carry u. **Decision** (user 2026-12-21, decision card): (a). Next: the design of the
parameter, shown to the user before any code (b6-dplus).

### b6-dplus: P/V share of PYTHIA upper-vertex charm (k_pv), design (AGREED 2026-12-21, user)
**Context.** b6-pairs-run found too much upper-vertex D⁺ in the MC as the best first-order candidate for the V4 gap;
the user chose a new parameter for it (2026-12-21). It sits inside N₂ (b → cc̄s), next to r_s (D_s share) and θ
(direct-D± share of the unmeasured D(\*)D̄(\*)K\* lines).
**Facts** (generator truth `Samples/mc_truth`, piece-2 c; start point N₂ 0.93, θ −0.35; PDG 2026 via the `pdg` API;
BaBar 2007 = PRD 75, 072002, hep-ex/0606026, read from arXiv 2026-12-21):
- Upper-vertex D⁺ X of the MC (% of B decays, B⁰ / B⁺; c on, N₂ = 1, θ = 0; total 3.27 / 3.49): PYTHIA `n2_py`
  1.52 / 1.30 (direct D⁺ 1.23 / 1.05, via D\*⁺ 0.29 / 0.25), θ family 0.74 / 0.88, measured lines 0.74 / 1.05,
  rest 0.26 / 0.26.
- PYTHIA's upper-vertex charm (`n2_py`, from the b → cc̄s(d) quark lines "c anti-s anti-c d/u PYTHIA 43", decay-file
  lines 2147-2148 B⁰, 3957-3958 B̄⁰, 5512-5513 B⁺, 7055-7056 B⁻) is a pseudoscalar D 57 % of the time (D⁺ : D⁰ :
  D\*⁺ : D\*⁰ = 1.23 : 1.20 : 0.93 : 0.86 % of B⁰ decays); P/V = 1.36 (B⁰), 1.34 (B⁺). Charged : neutral is 1 : 1,
  so the D⁺ excess comes from P vs V, not from isospin.
- Measured: BaBar 2007 isospin analysis of the anticorrelated (upper-vertex) D, B_dir(B⁻ → D̄⁰ + D⁻ X) /
  B(B⁻ → D̄\*⁰ + D\*⁻ X) = 0.23 +0.25 −0.19 ± 0.09 (< 0.60 at 90 % CL; x\* = 9.1 ± 1.5 ± 0.6 %, x = 2.1 ± 1.7 ± 0.7 %).
  Three-body D(\*)D̄(\*)K (PDG S041.328-339, S042.260-269): upper P/V 0.25 (B⁺, 12 modes), 0.19 (B⁰, 8 modes
  with one charm-type assignment). Inclusive upper-vertex rates: B⁺ → D⁺X 2.5 ± 0.54 % (S041.382), D⁰X 8.6 ± 0.7 %
  (S041.380); B⁰ → D⁺X < 3.9 % (S042.292; BaBar 2007 Table IV 2.3 ± 1.1 ± 0.3), D⁰X 8.1 ± 1.5 % (S042.290).
  The model at the start point: upper P/V 0.63 / 0.61 (B⁰ / B⁺), D⁺X 2.96 / 3.15 %, D⁰X 8.01 / 7.74 %.
**Proposed design.**
- k_pv acts on `n2_py` only (PYTHIA b → cc̄s(d) without a D_s). Per decay, the upper-vertex non-strange charm
  meson among the 7 stored daughters is P (D⁺, D⁰) or V (D\*⁺, D\*⁰); upper = the charm of a B (b̄), the anticharm of
  a B̄. Weights: N₂ (1 + k_pv) for P, N₂ (1 − k_pv R_B) for V, N₂ for the rest (no upper non-strange D in the 7
  slots, or type undetermined); R_B = N_P / N_V at generator level, so the cell rate, the wrong-sign D total and
  N₂'s prior stay. θ, r_s, N₁, ε untouched.
- B flavour: B± from the daughter charge (99.9 %); for B⁰ PYTHIA lists (no flavour in the classification) the
  net strangeness of the 7 daughters (the W's s̄ goes with the upper c: S > 0 ↔ B⁰), else the common type of the two
  charm mesons. Truth check: 93 % (B⁰) / 95 % (B⁺) of `n2_py` decays with an upper D get a type, all of them right;
  the rest (true P : V ≈ 1 : 1) keep weight N₂.
- The slope a and the p\*_D form are normalized over the k_pv-weighted cell (n_body and p\*_D counts per type added
  to `Samples/dec/bbbar_model_norms.json` by `scripts/mc_truth/model_norms.py`, rerun here on the committed truth
  files), so the cell rate stays exact; at k_pv = 0 every weight is as now.
- Prior Gaussian −0.7 ± 0.3, range (−0.999, 0.73 = 1/R). From x/x\* alone: best at the bound −1, 1σ [−1.00, −0.30];
  from the inclusive D⁺ share (D⁺X and D⁰X; same BaBar analysis, so not independent): best −0.95, 1σ [−1.00, −0.40].
  Centre inside the range, not at the bound (the V1 toys had trouble with nu_nonres' prior at a bound). At −0.7:
  upper P/V 0.31 / 0.33, D⁺X 2.41 / 2.69 %, D⁰X 8.56 / 8.20 % (B⁰ / B⁺), all within 0.4σ of the measurements.
- Expected reach: upper-vertex D⁺ X falls by 15-19 % at −0.7 and 21-27 % at the bound; b6-pairs-run asked for
  −42 to −59 % of upper-vertex D in CC at first order, so k_pv likely closes part of the V4 gap, not all.
- Not nominal at first: tuning flag `--pv-up` (tag suffix `_kpv`), threaded through 5b, 7, 9, 10, 11, 12 and 13 as
  fdwin was; nominal only after its V4 is checked and the user agrees. The analyst then reruns the CC-only, WC-only
  and joint tunings and V4.
- Tests: type labels on hand-made lists (B⁺, B⁰ by strangeness, undetermined), exact cell-rate conservation on the
  truth, k_pv = 0 reproduces today's weights, Asimov recovery, prior and range, threading.
**Options put to the user** (2026-12-21): (1) as designed (recommended: the mechanism is measured directly and the
fix holds whatever V4 shows); (2) the same plus a free per-candidate upper-vertex D⁺ factor (no prior, off by
default) as a one-off diagnostic in the same rerun, to see whether a larger cut than the measurements allow would
close V4; (3) instead, only a per-candidate upper-vertex D⁺ scale with the PDG D⁺X prior (−0.21 ± 0.16): simpler,
no mechanism, can reach further. **Decision** (user 2026-12-21, decision card): (1), k_pv as designed. Implementation:
b6-dplus-code.
**Corrections** (2026-12-21, b6-dplus-code, from the implementation and an independent design review): R must come
from the labels the weights use, not from the true type: R = 1.405 (B⁰) / 1.339 (B⁺), so the upper end of the range is
1/1.405 − 0.001 = 0.711, not 0.73. The reach above is a rate change of upper-vertex D⁺, not of the V4 gap: at first
order k_pv = −0.7 moves CC − WC by about −2.8 % against g = 15.5 %, about 18 % of the gap (b6-dplus-code). The
start-point B⁺ upper D⁺X is 3.33 % without θ (b6-pairs-run) and 3.15 % with θ = −0.35 (this entry).

### b6-dplus-code: k_pv implemented behind --pv-up (IMPLEMENTED 2026-12-21)
**Code.** `bbbar_model.py`: `strangeness`, `upper_charm_type`, class column `upv` ('P', 'V', '' in `n2_py`, '' elsewhere;
in `classify_lists`, `classify_side`, the mode tables, `model_columns`, `SideArrays`); parameter `k_pv` (start 0 = off,
prior Gaussian −0.7 ± 0.3, `PV_START`); `prior_centre`; `prior_penalty` leaves k_pv's prior out while it is at 0 and not
fitted (`FIT_ONLY_PRIORS`; a k_pv held at a tuned value counts); `ModelWeights` reads the 'pv' norms and weights the cell
by 1 + k (P), 1 − k R (V), 1 (''), with the slope and every p\*_D form normalized over the k-weighted cell;
`tuned_weights` classifies again when the labels are missing and k_pv is on. `bbbar_fit.py`: k_pv not in
`DEFAULT_FITTED`, range (−0.999, 0.711). `bbbar_io.py`: `start_overrides`; `tuning_settings` gives `pv_up` and starts
k_pv at −0.7 in every rebuild of a --pv-up tuning (5b, V3, V4, toys, scans, cut scan: the BB-lite variance is built at
the start). `5_BBbkg_tuning.py`: `--pv-up` (tag suffix `_kpv`; config `pv_up`, `pv_form`); without it k_pv is in the
fixed list; `--no-prior k_pv` needs `--pv-up`; `--fix k_pv` with `--pv-up` is refused (code review: the held −0.7
would not reach the per-candidate weights). `pv_up` must match in V4 (`SAME_SETTINGS`; k_pv in the fixed list of a
plain tuning is no difference), the SR templates' input check and `pd_form_shift`; 5b records it; 12 and 13 print it.
`scripts/mc_truth/model_norms.py` writes per |B| a 'pv' entry (decays, n_body and D⁺ p\* counts per type, R).
**Norms rerun** (2026-12-21, committed truth files): every earlier number of `bbbar_model_norms.json` unchanged (only
`created`). `n2_py` labels B⁰: P 11906, V 8473, '' 5497 (R 1.4052); B⁺: P 8586, V 6411, '' 3121 (R 1.3393). On the
truth (7 slots): the labels are right wherever set (B⁰ coverage 93 %); the n2_py weights sum to N to 1e-12 for k_pv
−0.999 … 0.5 and a −0.4 … 0.3.
**Tests.** New: `test_pv_labels`, `test_pv_weights`, `test_pv_truth` (test_bbbar_model.py), `test_pv_up`
(test_bbbar_tuning.py: off by default, k_pv = 0 gives the old predictions, Asimov recovery −0.35, script outputs,
tuning objective reproduces the deviance, V4 and pairing checks). Code review by an agent: one bug (above, fixed),
two test gaps (B± charge cases, hand-built counts, k_pv = 0 with p\*_D forms on; added). Full suite: 166 of 166
pass on the final code (2026-12-21; the full run of test_bbbar_tuning.py started before the last edits of
check_options and test_pv_up, so test_tuning_dry_run and test_pv_up were rerun on the final code: 2 passed).
**Independent design review** (2026-12-21, project file `reviews/k_pv_design_2026-12-21/k_pv_review.md`, not in the
repo): prior correct; first-order yield change at k_pv = −0.7 (D_M window, raw MC, N₂ = 1): CC −3.9 %, WC −1.1 %,
SR −4.8 %, CC − WC −2.8 % (e −2.2, μ −4.0) against g = 15.5 %: about 18 % of the gap (25 % at the bound), less at the
tuned N₂; V4 will likely still fail, and in the WC-only fit k_pv has almost no lever (reproduced here with the
implemented weights, `first_order_change` on the mode tables, window: CC − WC −2.77 % raw, e −2.22, μ −3.99; −3.01 %
at the start point, c on and N₂ 0.93; −4.30 % at the bound −0.999). PYTHIA's lower-vertex P/V in the
same decays is 1.37 / 1.39 and the measured three-body modes are V-dominated at both vertices (lower P/V 0.53 B⁺,
0.24-0.34 B⁰); a both-meson form has the same CC − WC lever (−2.7 %), moves WC (−3.5 %) and SR (−7.4 %) more, needs
no B⁰ flavour rule and gives WC a lever. θ and k_pv are the same kind of physics (ρ(θ, N₂) −0.56): the natural merge at
the trim stage (model-size). Why the lower vertex is left for now: the agreed design, the measured prior (x/x\*) is
for the upper vertex, and the both-meson form does not move the V4 gap more.
**Rerun scope** (decided, user 2026-12-21 on the decision card: "Add the D⁺ diagnostic"): k_pv as built plus a
one-off free upper-vertex D⁺ factor, b6-dplus-diag.

### b6-dplus-diag: free upper-vertex D⁺ factor, a one-off diagnostic (AGREED 2026-12-21, user; IMPLEMENTED 2026-12-21)
**Decision** (user 2026-12-21, decision card: "Add the D⁺ diagnostic" over "Rerun k_pv as built" and "k_pv on
both charm mesons"): next to the k_pv rerun, fit a free factor on upper-vertex D⁺, to learn in the same rerun
whether too much upper-vertex D⁺ can close the V4 gap at all, and how large the change must be.
**Design.** Study factor `k_dpup`, not a model parameter (never in a nominal tuning, 5b or the SR templates;
model-size): every BB̄ candidate whose D is a true D± from the upper vertex of its B (the vertex label of the pair
truth, b6-pairs: |D_mcPDG| = 411 and sign(D_mcPDG) · sign(flavour of the D's B) > 0, flavour from
`bbbar_pairs.side_flavor`; 'unk' not scaled) is weighted by 1 + k_dpup, in every component whose D side carries
the model weight (comb, hadB, fakeL, ...) and any class. No prior, no rate conservation, start 0, range
(−0.999, 4). Flag `--dplus-up` (tag suffix `_dpup`): free only in a tuning with CC-comb (CC-only, joint); refused
without it (WC-comb alone has almost no upper-vertex D⁺ with a same-sign lepton: a flat direction).
**V4.** k_dpup is shared like a model parameter: CC → WC applies the CC-only value and its HESSE error to WC;
WC → CC uses 0 (a WC-only tuning never fits it). The flag is no `SAME_SETTINGS` item, so a `--dplus-up` CC-only
tuning pairs with the existing WC-only tuning (`pv_up` must still match).
**Expectation** (b6-pairs-run): the first-order pair-truth fit asked for −42 to −59 % of upper-vertex D⁺; the
measured D⁺ share of upper-vertex D (0.22 / 0.23 against the MC's 0.28 / 0.31) allows about −20 to −25 %; k_pv
gives −15 to −19 % at its prior centre (−21 to −27 % at its bound). A fitted k_dpup near −0.5 that closes V4 means
the effect is there but larger than the measurements allow; one that does not close V4 rules upper-vertex D⁺ out
as the main cause.
**Reruns** (the analyst; five tunings can run at the same time): k_pv: CC-only, WC-only, joint with `--pv-up`, then
V4 on the two `_kpv` tunings; diagnostic: CC-only and joint with `--dplus-up` (without `--pv-up`, so k_dpup
measures the whole change), then V4 of the `_dpup` CC-only tuning against the existing WC-only tuning
`..._WC_run1+run2_nominal_fdtilt` (2026-12-19).
**Code** (2026-12-21). `bbbar_model.py`: parameter `k_dpup` (start 0, prior 'free'), `DPUP_PARAM`, `DPUP_COLUMNS`
(D_mcPDG, D_b_flavor, added to `MODEL_TRUTH_COLUMNS`, so the slim tuning columns keep them), `DPUP_MIN/MAX`;
`dplus_upper_mask` (None without its columns, D_genMotherPDG / D_genGMPDG included: the only flavour of PYTHIA B⁰
decays); `prepare` keeps the mask, `side_weights_prepared` multiplies it into the candidate factor (with the D1
factor) and stops when k_dpup ≠ 0 and the columns are missing; `tuned_weights` classifies again without
D_b_flavor and refuses an SR weight of such a tuning; `pd_form_shift` refuses it. `bbbar_fit.py`: not in
`DEFAULT_FITTED`, range (−0.999, 4). `5_BBbkg_tuning.py`: `--dplus-up`, tag `_dpup`, `dpup_fixed`, `check_options`
(needs CC-comb, `--fix k_dpup` with it refused; options now checked before the loading too), config `dplus_up`,
`dplus_up_form`. `bbbar_io.tuning_settings`: `dplus_up`. `bbbar_v4.py`: k_dpup dropped from the `fixed` comparison,
`shared.setdefault(k_dpup, 0)`. 5b, 9 (cut scan) and the SR templates refuse such a tuning; 12 and 13 print it.
**Tests.** `test_dplus_upper_label` (test_bbbar_model.py: hand cases, agreement with `pair_labels` on 5000 random
candidates, the factor on event and side weights), `test_dplus_up` (test_bbbar_tuning.py: off = the old predictions
also without the columns, factor 1 + k only on labelled candidates of comb, hadB, fakeL, Asimov recovery −0.4, options,
tag, script outputs, rebuilt deviance, weights, refusals), `test_v4_dplus_up` (test_bbbar_v4.py: data with half the
upper-vertex D⁺, fitted k_dpup −0.58 ± 0.23; pairs with a plain and a 2026-12-19-style WC tuning; CC → WC carries
the value, WC → CC uses 0 and equals the plain CC target to 1e-3 σ). Independent code review (agent, 2026-12-21): no
serious bug; added the genMother columns to the label's required set, the refusals in 9 and for SR weights, and the
V4 value checks. Suite: 169 of 169 on the final code (2026-12-21; the full runs started before the review fixes, so
the three new tests were rerun after them: 3 passed; `test_v1_toys_b2luigi` failed once because an edit of
bbbar_model.py during the run changed the samples-cache key between its two runs, and passed alone afterwards;
test_pdg_match, test_decay_table and test_bdt_cut_optimization import none of the changed code: their 54 passes of
the same day stand).

### mu-dip: a dip at low muon momentum, and the muon ID tables (found 2026-12-23)
**Context.** The V2 deviance fails in the CC-comb μ window (b8-toys-scans-run). Data / fitted model per p\*_ℓ bin, all control-region terms of a channel
together (one factor per bin, errors as in the fit):

| p\*_ℓ (GeV) | 0.2-0.4 | 0.4-0.6 | 0.6-0.9 | 0.9-1.3 | 1.3-1.7 | 1.7-2.1 | > 2.1 |
|---|---|---|---|---|---|---|---|
| μ, new cut | – | 1.024 ± 0.020 | **0.943 ± 0.008** | 1.018 ± 0.007 | 1.005 ± 0.006 | 0.992 ± 0.009 | 0.935 ± 0.031 |
| e, new cut | 1.068 ± 0.010 | 0.969 ± 0.007 | 0.989 ± 0.007 | 1.014 ± 0.006 | 1.005 ± 0.006 | 0.990 ± 0.008 | 1.016 ± 0.027 |

- The μ dip is in every μ term (CC win 0.921 ± 0.012, CC sb 0.979 ± 0.016, WC win 0.943 ± 0.018, WC sb 0.944 ± 0.023), in the CC-only and WC-only fits, and at
  the old cut (0.948 ± 0.007). So it does not come from the new cut or from the CC / WC tension.
- With the factor of the other three μ terms (0.959 ± 0.011), χ² of the CC-comb μ window falls from 257 to 227 over 192 bins (5 of the 200 toys lie above); with
  the common factor to 220. So this dip is what pushes the term over the V2 limit.
- **Muon ID.** `apply_pid_corrections` uses the two-photon μμ efficiency table. The repository also has the radiative μμ table. Radiative / two-photon, mean over
  the table's cos θ (−0.68 to 0.88) and charge bins: 0.91 / 0.90 (run 1 / run 2) at lab p 0.6-0.9 GeV, 0.98 / 0.96 at 0.9-1.2 GeV, 1.00 / 0.99 at 1.2-1.5 GeV, then
  within 1 % up to 2.4 GeV. The systematic error in the tables is about 1 %. The other table would lower the prediction where the data are low, by about
  the right amount. Against it: the 0.4-0.6 GeV bin shows no dip, though its muons also have lab p above 0.6 GeV (the selection's cut).
- The tuning and 5b use the nominal PID weights only; no PID uncertainty is in the fit. Low-momentum muons are also where τ → μ sits, so the choice of table
  matters for the signal templates too.
- Seen on the way: the two-photon table of run 2 has data efficiency 0 in one bin (p 2.4-2.7 GeV, cos θ < −0.68, negative charge), so these MC candidates get
  weight 0.
**Test implemented.** `5_BBbkg_tuning.py --mu-eff-table Radmumu`: loads the MC with the other table; tag suffix `_muRad`, config `mu_eff_table`; the scripts
that load samples with the nominal table refuse such a tuning (`bbbar_io.check_mu_eff`). The continuum priors (5a) stay as they are. Test
`test_mu_eff_table`; the seven affected tests of `test_bbbar_tuning.py` and the six of `test_bbbar_v4.py` pass.
**Reading fixed before the run:** the table explains the dip if the common μ factor at 0.6-0.9 GeV agrees with 1 within 2σ, no other μ bin moves away from 1 by
more than 2σ, and the CC-comb μ window deviance is at most 240 (p ≥ 0.01 in the present toys).
**Proposed to the user (2026-12-23):** run this test first (one tuning, mx form). Alternatives: a muon ID nuisance parameter at once, or accept the misfit.
**Decision (user 2026-12-23):** test first, but **after the PID correction tables are regenerated** (bugs were found in the systematics framework). The lepton
corrections also change: the two-photon table at low and the Bhabha (e) or radiative μμ (μ) table at higher momentum, as Belle II recommends. This is done
separately (project thread "Update PID correction tables").
**What follows for the test:** at lab p 0.6-0.9 GeV the recommendation keeps the two-photon table, so the new nominal tables are looked at first: 5a (its MC has PID
weights too), then the joint tuning, then the p\*_ℓ table above again. The test with the radiative table at low momentum is only needed if the dip is still there.
**Since pid-switch (2026-12-23)** the study option means the radiative table at every momentum (for μ only), the nominal is both tables, and the check is
`bbbar_io.check_lepton_eff`. The empty two-photon bin of run 2 lies outside the region of the two-photon sample and is no longer used.

### pid-tables: a script for the PID correction tables (2026-12-23)
**Context.** The PID weights of the MC come from data/MC tables of the Belle II systematics framework (SF), made so far by hand in
`Notebooks/1_create_PIDweights.ipynb`. Bugs were found in the SF (uncertainties of the lepton samples; luminosity of the two-photon and radiative samples in its
sample database), so the tables must be made again. The user asked for the notebook as a script (2026-12-23); the J/ψ samples are not used.
**Implemented.** `scripts/1_create_PIDweights.py`: the notebook's 30 tables (15 per run) with exactly its settings (test
`test_settings_are_those_of_the_notebook` runs the notebook's cells against it) and the 30 heatmaps. A new table replaces the old one only when it is complete;
the script prints the change against the old table and writes `pid_tables_<run>.json` (date, SF version, settings), which the notebook never recorded. `--check`
needs no SF: it checks all tables, names the ones this script did not make (e.g. after a stopped run) and compares the two lepton samples
(`lepton_efficiency_samples.pdf`).
Not converted: the J/ψ cell and the displays of the signal density.
**To expect in the new tables:**
- The lepton-sample tables (14: `e_*`, `mu_*`) change because of the SF fixes.
- Five pion tables change for another reason: the committed `pi_e_fake_run2`, `pi_k_fake_run1` / `run2` and `pi_efficiency_run1` / `run2` have the central values of
  the version of 2026-09-11, when the notebook named no sample (the SF then takes all its pion samples), while the notebook has asked for the D\* sample only since
  2026-11-11. `pi_e_fake_run1` and `pi_mu_fake_run1` / `run2` were already made again with D\* only (`pi_e_fake_run1` changed by typically half). The script follows the
  notebook (D\* only).
- Seen on the way, not changed: bins without a usable measurement have ratio 0, so MC candidates there get weight 0, and some others have an error above 100 % and
  ratios up to 69. Worst is `K_e_fake` (84 bins): 19 with ratio 0 and 47 with an error above 100 % in run 1, 43 and 28 in run 2; also `k_pi_fake` (5 / 13 of 154 bins
  with ratio 0) and `pi_e_fake_run1` (24 of 40 above 100 %). The script prints both numbers per table. Coarser bins would be the remedy (OPEN).

### pid-switch: two control samples for the lepton ID efficiency (2026-12-23)
**Context.** Up to now a true lepton got its efficiency correction from the two-photon sample at every momentum. That table ends at 3 GeV; above it the weight was 1.
**Input (user 2026-12-23, a note from Belle II):** electrons: two-photon ee at low, Bhabha at higher momentum; muons: two-photon μμ at low, radiative μμ at higher
momentum; J/ψ not used. The note names no momentum. The two plots of the samples' phase space (tracks in lab p × cos θ; Belle II internal, not in the repository)
came on 2026-12-24. The first version (commit 955f9c2) switched at 1.5 GeV in every cos θ bin.
**What the plots show** (counts read off the color scale):
- The two-photon sample (panel eeℓℓ) peaks below 1 GeV, ends at about 3 GeV in the barrel (5 GeV forward) and **covers cos θ from about −0.72 to 0.92 only**. The
  ℓℓ(γ) sample (Bhabha, radiative μμ) covers all momenta and cos θ −0.92 to 0.96.
- So in our first cos θ bin (−0.866 to −0.682) the two-photon sample fills only the inner edge, and in the last one (0.883 to 0.956) about half. The tables
  confirm it: for run 2 muons at 0.9-1.2 GeV in the first bin the MC efficiency is 0.82 in the two-photon and 0.48 in the radiative table, while in the inner bins
  the two agree within a few % above 0.9 GeV. The two-photon ratio does not represent these two bins.
- Both samples have more than 10⁵ tracks per momentum bin of the table from 1.2 to 2.4 GeV (sum over the inner cos θ bins), so the counts do not fix the switch.
**Decision (user 2026-12-24, card):** switch at 1.5 GeV for e and μ in the six inner cos θ bins; **in the first and last cos θ bin
Bhabha (e) or radiative μμ (μ) at every momentum**. Alternatives offered: the same with 1.8 GeV; 1.5 GeV in every bin. The user calls 1.5 GeV negotiable.
**Implemented.** `utilities.LEPTON_EFF_TWOPHOTON` gives the region of the two-photon sample per channel (`p_max` 1.5 GeV, `cos` −0.682 to 0.8829);
`utilities.lepton_efficiency_table` takes its rows there and those of the other table everywhere else, and `apply_pid_corrections` uses the joined table
(`lepton_eff='both'`). p is the lab momentum of the track, the variable of the tables; an upper edge belongs to the bin below it. The function stops when a border
is not a bin edge of both tables, when their cos θ or charge bins, lowest momentum or PID cut differ, or when the joined table does not have every bin exactly once,
because `sysvar` would silently give weight 1 in a gap. The script that
makes the tables does not depend on the region. The fake rates of true leptons (e → K, e → π, μ → π) exist from the two-photon samples only and stay, also in the
outer cos θ bins. `sysvar` treats the joined table as one, so the systematic error of the two samples is fully correlated in its variations (the BBbar tuning uses the
nominal weight only).
**Why 1.5 GeV** (from the present tables; our choice, not a Belle II number):
- It is a bin edge of all eight tables.
- The two μ samples agree there: radiative / two-photon, mean over cos θ −0.68 to 0.88 and charge, is 0.996 / 0.988 (run 1 / run 2) in the bin below and
  1.003 / 0.996 in the bin above. At 0.6-0.9 GeV it is 0.91 / 0.90, at 2.7-3.0 GeV 1.04 / 1.03.
- The two e samples agree within about 0.5 % in run 1 and 1-2 % in run 2 (same mean) at every momentum up to 2.7 GeV, so for e the choice matters little.
- Any switch from 1.2 to 2.1 GeV gives the same mean weight within 1 % (toy: leptons emitted evenly in all directions in the CM frame).
**Effect of the outer bins** (same toy, against 1.5 GeV in every bin; each outer bin holds 6-7 % of the leptons above p\*_ℓ 0.9 GeV; for μ at 0.6-0.9 GeV 3 % backward, 7 % forward): the mean μ weight rises by 1.0 / 0.6 % (run 1 / run 2) at
p\*_ℓ 0.6-0.9 GeV, 2.0 / 1.4 % at 0.9-1.3, 1.3 / 0.8 % at 1.3-1.7, 0.5 / 0.2 % at 1.7-2.1; e changes by less than 0.4 %.
**Effect on the mu-dip:** the two-photon table stays for most muons at lab p 0.6-0.9 GeV. The outer bins raise the MC at p\*_ℓ 0.6-0.9 GeV by about 1 %, so by itself this
makes the dip slightly deeper, not smaller.
**Consequence.** Every tuning made so far used the two-photon tables only. `bbbar_io.check_lepton_eff` therefore stops 5b, 7, 8, 9 and 10b to 14 on them (also after
a later change of the region) until 5a and 5 are rerun. It compares the settings (config keys `mu_eff_table`, `lepton_twophoton`), not the content of the tables. Script 7 also
refuses an alternative tuning or a 5b file made with other lepton tables than the nominal tuning (5b now records them).
**New settings tag** `kinematic-3d_CC+WC_run1+run2_nominal_b7_pid2_fdtilt` (`bbbar_settings.json`; `_pid2` = second version of the PID corrections). With the old tag a
rerun would overwrite the b7 tunings, and 10b and 11 would find the toys and scans of the older tuning finished and run nothing.
**Checked.** With the Belle II `sysvar` code and 600 synthetic tracks per channel and run, every track gets the ratio of the expected row, up to 4.4 GeV, also at the
momentum border and at both cos θ borders. Tests: `test_pid_tables.py` (5), `test_mu_eff_table`, `test_old_tunings_refused`.
- First version (commit 955f9c2, 2026-12-23): suite 178 of 179 pass; `test_review_report` of `test_pdg_match.py` (code not changed) did not finish within 9 minutes in this
  container (slow with its pandas version). An independent review found four problems, all fixed: `--check` did not name tables that were not made again, the unchanged
  tag, the missing check in script 7, and the wrong message of script 9 on `--dplus-up` tunings.
- With the region (2026-12-24): all 141 tests of the other files pass (`test_pdg_match.py` does not use the changed code and was not run again). An independent review found no
  wrong weight with the present tables. It found that two tables with different momentum bins below 1.5 GeV, or with a missing bin, would have been joined without a
  message (now refused), and that no test covered the region in script 5b and in the two checks of script 7 (added).

### pid-tables-run: the new PID tables checked (2026-12-24)
**Context.** The analyst ran `scripts/1_create_PIDweights.py` for both runs (commit 0c0515f). Compared with the tables of commit 98a07aa; three independent rechecks.
**Fine:** 30 of 30 tables complete, all made on 2026-12-24 with framework tag 20261119 and the settings of the script. Unchanged, as expected: the central values of
the Bhabha tables and of the kaon, `k_pi_fake`, `K_*_fake`, `pi_mu_fake` and `pi_e_fake_run1` tables (all D\*).
**Lepton tables:**
- **Run 1 two-photon μμ:** −4 to −12 % at lab p 0.6-0.9 GeV in the inner cos θ bins, −9 % at 0.9-1.2 GeV and cos θ 0.77-0.88, at most 1.4 % above 1.5 GeV (means of the two charges). Radiative / two-photon, mean over the inner
  cos θ bins at 0.6-0.9 GeV: 0.911 before, 1.006 now (single bins 0.94 to 1.11). Only the data efficiency changed (background subtraction), as the framework's fix of the llXX luminosity says.
  Run 1 two-photon ee: at most 1 % where the table is used. The fakes from two-photon samples in run 1 (`mu_pi`, `e_k`, `e_pi`) rise, typically by 1 to 16 %, some bins far more.
- **Run 2 two-photon tables:** practically unchanged (μμ below 0.4 %, ee below 0.01 %), although made again. Radiative / two-photon μμ stays 0.907 at 0.6-0.9 GeV, with
  the cos θ pattern of the old run 1. Radiative μμ of run 2 rose by 0.4 %.
- **Open: is the run 2 two-photon table right?** *Against:* the old run 1 pattern; with the run 1 correction applied run 2 would agree too (1.001); the subtracted background per
  fb⁻¹, estimated from the systematic error, equals the old run 1; a negative e → π data efficiency (−0.002 at p 0.5-1.0 GeV, cos θ −0.42 to 0), as in the old run 1. *For:* our own data. With the old
  weights and before any tuning (`bbbar_diagnostics_CC+WC_e+mu_run1+run2.csv`, `lgb_comb`), (data / MC of μ) / (data / MC of e) at p\*_ℓ 0.6-0.9 GeV is
  0.929 ± 0.008 in run 1 and 1.017 ± 0.015 in run 2: the dip is in run 1 only. The tables cannot decide it. **Suggested to the user:** ask the framework's experts whether the llXX luminosity
  was also corrected for the `MC16rd_prompt` two-photon samples. If the tables change: `--runs run2 --tables 'e_*' 'mu_*'` again, then 5a, the tuning and the B8 steps after it.
  **Asked 2026-12-25** (email of the user to the two experts), **answered 2026-12-26: the run 2 tables are right** (pid-answer). Script 6 with the new tables (commit 46f27d1), same double ratio, relative to p\*_ℓ 0.9-2.1 GeV: 0.979 ± 0.008 in run 1 and
  1.015 ± 0.015 in run 2. So the run 1 fix removes most of the difference, and our data still favor the run 2 table as it is.
**Expected effect on the mu-dip** (toy: isotropic leptons, new tables with pid-switch against the old two-photon table everywhere; no fit): mean μ weight at p\*_ℓ 0.6-0.9 GeV −6.6 % in run 1,
+0.6 % in run 2, −4.8 % together, about −4 % when the fake leptons (unchanged tables) are counted; between −1 and +1.5 % above 0.9 GeV. Data / model there: 0.943 → 0.98 before a refit. It may still miss the
2σ rule of mu-dip. The bin 0.4-0.6 GeV gets a little worse (1.024 ± 0.020 → about 1.04). e: at most −0.6 %. To do after the tuning: the p\*_ℓ table also per run.
**Pion tables (D\* only since the notebook of 2026-11-11, the old ones used all pion samples):**
- `pi_efficiency`, p < 0.2 GeV and cos θ > 0.766: ratio 0.81 to 2.90 in run 1 and 0, 0.99, 0, 0.86 in run 2, with efficiencies above 1 or negative. D\* → D⁰(Kπ) gives almost no
  pions there. In a toy of D⁺ → Kππ, 0.1 to 1 % of the D candidates have such a pion (it depends on the tracking at low p_T); they get a weight from 0 to about 3.
- Above 0.2 GeV the table is fine, but the mean D weight rises by about 2 % (run 1) and 1 % (run 2) against the old tables: a difference between the control samples that the table errors do not cover.
- `pi_k_fake`: 10 of 70 bins in each run have ratio 0 or an error above 100 % (before: 2 and 1), mostly at 0.2-0.5 GeV (largest ratio 12.8 ± 36). `pi_e_fake_run2` now agrees with run 1.
**Seen on the way, not new:** `k_pi_fake_run2` has ratio 0 in 13 of 14 bins below 0.6 GeV; `K_e_fake` as in pid-tables.
**Next:** the four pion tables again (pid-pi-bins; done 2026-12-24), then 5a and the joint tuning.

### pid-pi-bins: the lowest momentum bins of the pion tables merged (2026-12-24)
**Context.** With the D\* sample only, the lowest bins of `pi_efficiency` (p < 0.2 GeV, cos θ > 0.766) and of `pi_k_fake` (0.2-0.5 GeV) are noise (pid-tables-run).
**Decision (user 2026-12-24, card, option A):** D\* sample only; `pi_efficiency` starts with one bin 0-0.4 GeV (was 0-0.2 and 0.2-0.4), `pi_k_fake` with one bin 0.2-1.1 GeV
(was 0.2-0.5 and 0.5-1.1). Not chosen: (B) D\*, K_S and Λ, which measures the slow pions but lowers the pion weights above 0.2 GeV by about 0.5-1.5 % again; (C) keep the bins.
**What it means.** For pions of 0.1-0.2 GeV (the analysis has p > 0.1 GeV; about 10 % of the D candidates have one before the BDT cut, 4 % at `lgb_comb`) the correction is taken from
0.2-0.4 GeV: ratio 0.97 to 1.00. In the bins with cos θ < 0.766, where the D\* sample does measure them, the two agree (difference 0.009 ± 0.007 in run 1, 0.004 ± 0.007 in run 2). The old
tables from all samples fall by 1 % (cos θ < 0.766) and 1-10 % (forward) towards the lowest bin; if that is real, the D yield is 0.1-0.3 % too high. The first edge stays 0, not 0.1 GeV:
the cut p > 0.1 GeV acts before the vertex fit updates the momentum, and `sysvar` would give weight 1 below the first edge. Two bins of run 1 and four of run 2 above 2 GeV at cos θ > 0.88
in `pi_k_fake` stay poor; they carry little weight.
**Implemented.** `TABLES` in `scripts/1_create_PIDweights.py`; test `test_settings_are_those_of_the_notebook` allows exactly these two differences from the notebook. Until the four tables are made
again, `--check` reports them as failed (other bins); the weights of the MC still use the noise bins, so 5a and the tuning wait. Tests: `test_pid_tables.py` 5 of 5.
**Run (analyst):** `python3 scripts/1_create_PIDweights.py --tables 'pi_efficiency*' 'pi_k_fake*'`, then `--check`, then commit.
**Tables checked 2026-12-24 (analyst commit 6892575): fine.** All 30 tables complete, only these four changed; their other bins are the same as in 0c0515f. `pi_efficiency`, 0-0.4 GeV:
ratio 0.973 to 1.004 in run 1 and 0.958 to 0.992 in run 2, errors 0.005 to 0.031. `pi_k_fake`: no bin with ratio 0; the error is above 100 % in two bins of run 1 and four of run 2, all above 2 GeV at cos θ > 0.88 (as expected above).
The mean D weight in the toy is 0.987 (run 1) and 0.985 (run 2), 2.3 and 1.3 % above the old tables (pid-tables-run). Test `test_pid_tables.py` 5 of 5.
**Next (analyst):** `5a_continuum_priors.py` for all four regions (without `--regions`: the SR and WC-tight entries are of 2026-12-04, with the old PID weights), then
the joint tuning; in parallel `6_BBbkg_diagnostics.py --tag CC+WC_e+mu_run1+run2_pid2`.

### pid-answer: the run 2 two-photon tables are right (CLOSED 2026-12-26)
**Context.** Open since pid-tables-run: the llXX fix changed the two-photon μμ table of run 1 but not of run 2. The user asked the experts of the framework on 2026-12-25; the answer came on 2026-12-26 (email to the user).
**Answer.** (1) The llXX luminosity was wrong only for chunks 1-2 and / or the off-resonance samples, a part of run 1. (2) Two-photon and radiative μμ are not expected to give the same data / MC correction; the agreement in run 1 is a coincidence. (3) Recommended: two-photon μμ at low momentum, radiative μμ for the rest.
**What it means here.**
- The unchanged run 2 tables are as they should be. This agrees with our own data (the muon dip was in run 1 only). **No new tables, no rerun; the tuning `..._b7_pid2_trim_fdtilt` stays final.**
- The arguments "against" in pid-tables-run that compare the two samples do not hold.
- **Momentum split checked in the code** (`utilities.LEPTON_EFF_TWOPHOTON`): two-photon up to 1.5 GeV lab momentum, radiative μμ (Bhabha for e) above: as recommended. One difference, decided by the user on 2026-12-24 (pid-switch): in the first and last cos θ bin the radiative / Bhabha table is used at every momentum, because the two-photon
  sample covers only a part of these bins. No Belle II number exists: neither the answer nor the recommendation page names a momentum; the two phase-space plots of pid-switch are all the collaboration gives (user 2026-12-26). 1.5 GeV stays our choice, for the reasons in pid-switch.
- **B9:** the first condition for opening the WC-tight sidebands is met. The second, the user's go-ahead, is still needed.

### b10-comb-signal: does the comb part of B⁰ → D⁻τν follow R(D⁺)? (AGREED and IMPLEMENTED 2026-12-26)
**Context.** Some comb candidates contain our signal decay: the D⁺ of B⁰ → D⁻τν is paired with a lepton of the other B, or the lepton of its τ with a D⁺ of the other B. In the BBbar model this decay has the SM rate, R(D) = 0.296 ± 15 % (rule 4.6-rule, `bkg_model_only`). The rule left open whether this part follows the R(D⁺) that the SR fit finds.
**Facts** (per-decay tables of the SR, D_M window, tuned weights, scaled to the tuned yields; the D and the lepton side added):

  | events in comb + hadB of the SR window | e | μ |
  |---|---|---|
  | B⁰ → D⁻τν (D⁺ from it / lepton from it / hadB) | 327 / 167 / 19 = 513 | 83 / 52 / 5 = 140 |
  | B⁺ → D̄⁰τν (same R(D) by isospin) | 41 | 14 |
  | B → D\*τν, all | 570 | 176 |
  | signal template Dτν, tuned weights, for comparison | 3399 | 1540 |

- So this part is 15 % (e) and 9 % (μ) of the signal, or 3.4 % and 2.3 % of comb + hadB.
- **Size of the effect.** If R(D⁺) is 15 % above the SM (0.34 instead of 0.296, about the world average), a fixed part is too small by 83 (e) and 23 (μ) events, 2.4 % and 1.5 % of the signal. Where the fit takes them for signal, R(D⁺) comes out too high: at most by these 2.4 % / 1.5 %, less because comb has another shape (upper limit, no fit done).
- In the control regions the part is smaller (CC-comb: 3.3 % (e) and 2.5 % (μ) of comb) and N₁ and r_SL absorb a change of it. The tuning is not touched.
**Options.**
- **A (recommended): it follows.** Script 7 writes the comb + hadB candidates with a B → Dτν decay (B⁰ and B⁺) as their own template, and the fit scales it with R(D⁺) / R(D)_SM, the same parameter as the signal. *For:* no assumption about the quantity we measure, no new parameter, the user's rule 4.6 ("the signal rate must not be fixed by a prior") holds for this part too. *Against:* one more template;
  one more run of script 7.
- **B: it stays at the SM rate**, with the 15 % error that is already in the c NPs of 5b. *For:* nothing to do. *Against:* the SM value of R(D) enters the measurement of R(D⁺), at the level of 1-2 % if R(D⁺) is 15 % off.
- **B → D\*τν** in comb is of the same size. With A it gets its own template in the same run, so that it can follow R(D\*) once the D\*τν component of the SR fit is settled; until then it stays at the SM rate.
**Note on the signal template.** b10-weights gives the signal the decay-rate weight c = 0.976 too. With a free signal strength this is only the reference point (strength 1 = R(D) 0.296), not a constraint, so 4.6-rule still holds for the signal.

**Decision (user 2026-12-26): option A.** The user asked whether the same holds for fake D and fake leptons when their lepton or D comes from B → Dτν, and wants the D\*τν part of every background to follow the fitted R(D\*) (b10-dstveto).
**It is the same idea.** The number of candidates with a B → Dτν decay behind the D or the lepton is proportional to R(D⁺), in whatever category they are:
- **fakeL:** the D is real and its B decays to Dτν; a hadron, for example the pion of the same τ, is taken as the lepton. No sideband fixes the yield, so all of the change counts, as in comb.
- **fakeD:** the lepton comes from B → Dτν. The D_M sidebands contain the same decays and fix the total, so only the shape changes; a smaller effect.
- The numbers for fakeL and fakeD are not known yet (the per-decay tables cover comb and hadB only); the next run of script 7 prints them.
**Rule.** In comb, hadB, fakeL and fakeD the candidates whose D or lepton comes from B → Dτν (B⁰ and B⁺, one R(D) by isospin) or from B → D\*τν are templates of their own (generator level). The B decays that count are those that carry the weights (`bbbar_model.cr_sides`): both for comb, the D's B for hadB and fakeL, the lepton's B for fakeD. With one on each side (rare) a decay to τ counts before one to e or μ, then the D's B decides.
The parts have the rate parameters of the signals, `mu_RD` = R(D⁺) / 0.296 and `mu_RDst` = R(D\*) / 0.254; no new parameter. D\*\*τν keeps its rate and its error.
**Questions of the user (2026-12-26): one pyhf sample for all Dτν, and the same for Dℓν, since R(D⁺) is a ratio?**
- **One parameter, several samples.** Samples with the same normfactor act as one template for R(D⁺). They stay separate because a pyhf factor acts on a whole sample and each part shares the other uncertainties of its category: the fake D yield of the sidebands, the fake rate, the NPs of the BB̄ model.
- **Ratio:** the correctly reconstructed Dℓν has the free yield `mu_Dlnu`, the signal `mu_Dlnu` × `mu_RD`; D\*ℓν and D\*τν the same with `mu_Dstlnu` and `mu_RDst`.
- **Dℓν inside the backgrounds is not linked to `mu_Dlnu`** (Claude's recommendation, told to the user; default, switchable). It is 15 % (e) and 17 % (μ) of comb in the SR window (1370 and 640 events, tuned weights; hadB: almost none), but its rate is known to 2.4 % (B⁰) and 3.1 % (B⁺) and the control regions have fitted it (r_SL); what is left moves comb by 0.1 %.
  And `mu_Dlnu` also absorbs data / MC differences of efficiency, luminosity and B(D⁺ → K⁻π⁺π⁺), which the tuned weights already contain, so the link would count them twice. In the τ parts of the backgrounds only the ratio enters for the same reason: r_SL scales D(\*)τν and D(\*)ℓν alike.
- **The user agrees, and wants R(D) as a free parameter of the final fit (2026-12-26):** the fit parameters are R(D⁺) and the Dℓν yield, not the Dτν and Dℓν yields with R(D⁺) computed afterwards; R(D\*) in the D\* veto region possibly the same way. `mu_Dlnu` × `mu_RD` does this: R(D⁺) = 0.296 × `mu_RD`, the efficiencies are in the templates, and the correlation with the Dℓν yield is in the fit error.
- For a test script 7 also writes the parts `Dlnu` and `Dstlnu`; `follow=tuple(PARTS)` links them.
**Implemented** (`bbbar_templates.decay_labels`, `pieces`; script 7): the arrays of the whole components are as before, those of the parts are added (`<component>_Dtaunu`, `_Dsttaunu`, `_Dlnu`, `_Dstlnu`), and the SR fit gets rest + parts, which add up to the whole when all factors are 1, in the nominal and in every NP. `follow=()` in `pyhf_samples` and `other_samples` keeps the τ parts at the SM rate, to study the effect.
**One consequence for the NPs:** the prior errors of R(D) and R(D\*) (15 %) are taken out of the direct effect of the c eigen-NPs in script 7 (`without_rate_sources`), because these rates are now parameters of the fit; else they would be counted twice. The sizes of some NPs shrink a little, so the rule of b10-nps (≥ 0.3 %) can keep a different number than 16.
**Not changed:** the tuning. In CC-comb the decays Dτν and D\*τν are 3.3 % and 3.8 % (e), 2.5 % and 2.9 % (μ) of comb and stay at the SM rate with their 15 % errors. If R(D⁺) is 15 % off, the tuned parameters move a little (N₁ by 0.004 with an error of 0.026, r_SL by 0.002 with 0.011); this part stays in the NPs.
**Tests:** `test_decay_parts` (labels and templates by hand, all weight modes, the factors, the switch), `test_sr_templates` (parts of NPs by hand, rest + parts = whole, a pyhf workspace where `mu_RD` scales exactly the signal and its parts and `mu_Dlnu` the signal and Dℓν).

**Run of script 7 checked 2026-12-26 (analyst commit 8fe2949): fine.** SR + D\* veto region give the yields of the last run exactly, in every component and weight mode. Candidates in the SR window (without the D\* veto region) whose D or lepton comes from the decay:

  | events, SR window | fake D | comb | fakeL | hadB | sum | own template |
  |---|---|---|---|---|---|---|
  | B → Dτν, e | 574 | 419 | 58 | 15 | 1066 | 2763 |
  | B → Dτν, μ | 246 | 113 | 82 | 4 | 446 | 1255 |
  | B → D\*τν, e | 919 | 309 | 15 | 5 | 1248 | 880 |
  | B → D\*τν, μ | 411 | 101 | 26 | 1 | 539 | 421 |

- The backgrounds hold 39 % (e) and 36 % (μ) as many Dτν decays as the signal template. If R(D⁺) is 15 % above the SM, comb + hadB rise by 65 (e) and 18 (μ) events, 2.4 % and 1.4 % of the signal, and fakeL by 9 and 12 (0.3 % and 1.0 %).
- Fake D has the most, but the share is the same in the window and in the D_M sidebands (1.60 against 1.49 % in e, 1.05 against 0.96 % in μ), so the sidebands absorb a change: 86 events (e), of which 80 follow from the sidebands. As expected.
- The direct count of comb + hadB in the SR and the D\* veto region together (502 (e), 139 (μ), B⁺ included) is up to 10 % below the numbers above from the per-decay tables (554 and 154), which had to assume that every candidate has a known decay.
- **NPs of the SR fit:** 18 instead of 16 (the flat transfer NP included): `bbbar_par_eig_e+mu_5` and `_9` now reach 0.30 %. The yield uncertainty of comb + hadB with all of them is 5.2 % (e), 5.4 % (μ), as before (5.1, 5.3).

### b10-nosplit: cross-check fit without the split in ΔM, the new step 2 (AGREED, user 2026-12-30; IMPLEMENTED 2026-12-30)
**Question (user, 2026-12-29):** the slow π⁰ is one of the largest uncertainties of the final fit. Can a step before it fit the whole SR (SR + D\* veto region, no cut on ΔM) and the sidebands, with R(D\*) held?
**Decision (user, 2026-12-30):** yes, as a cross-check; R(D\*) constrained to the world average with its error; Asimov test now, on the present ntuples. **Order of the steps:** 1 D\* veto region alone, 2 this fit, 3 SR and D\* veto region together (before: step 2), which stays the main result.
**On data only together with the final fit:** it uses the SR, so it needs the permission of the working group too.
**World average:** R(D\*) = 0.280 ± 0.011, R(D) = 0.359 ± 0.024, correlation −0.37 ([HFLAV, ICHEP 2026](https://hflav-eos.web.cern.ch/hflav-eos/semi/ichep26/html/RDsDsstar/RDRDs.html), checked 2026-12-30).
**Implemented** (stage `full`): `rd_fit.add_full` adds the templates of the SR and the D\* veto region of script 7 (yields, sumw2, variations; every candidate of the D_M window is in one of the two), so only script 15 has to run again. No `random_pi0` and `slow_pi0_eff`; two fake D slopes instead of four; `RDst_WA` (normsys) instead of `mu_RDst`.
- **Center of the constraint:** ± 0.011 around 0.254, the rate in the Asimov data; else the constraint itself would pull the fit. For the data the center has to be moved to 0.280 (not coded yet). The script also fits Asimov data with the true R(D\*) at 0.280 and the constraint left at 0.254: the bias of a wrong center.
- **Sidebands:** candidates with ΔM in the veto range are missing there (3.3 % of the fake D; script 7 does not write them). This leaves a very small dependence on the slow π⁰: 20 % more random π⁰ move R(D⁺) by 0.4 %. With the new ntuples script 7 should write them too.
**Expected with approximate templates** (read back from the maps of the last report; step 3 gets ± 23.8 % there, the real run gave 21.6 %): R(D⁺) ± 25 %, no slow π⁰ part, D\*\*ℓν + gap 21 % (step 3: 17.5 %), the constraint 2.3 %; a true R(D\*) of 0.280 with the constraint at 0.254 gives +5.5 %.
**Run checked (2026-12-30, analyst commit 384a934): fine.** All fits valid; the yields are the sums of the two regions; steps 1 and 3 are unchanged; 518 bins, 259 fake D factors. R(D⁺) = 0.296 ± 0.082:

  | error of R(D⁺) (%) | step 2 | step 3 |
  |---|---|---|
  | **total** | **27.8** | **21.6** |
  | D\*\*ℓν + gap | 23.1 | 13.3 |
  | fake D from the sidebands | 21.7 | 9.2 |
  | BB̄ transfer / model | 12.1 / 7.7 | 7.1 / 4.4 |
  | MC statistics | 11.2 | 9.6 |
  | the fake D slopes | 9.7 | 8.4 |
  | data statistics | 7.1 | 7.6 |
  | fake leptons, fake tracks, continuum | 6.5 | 3.8 |
  | R(D\*) at the world average | 2.4 | – |
  | D\*\*τν | 2.4 | 1.5 |
  | slow π⁰: random / efficiency | – | 12.8 / 5.7 |

  True R(D\*) at 0.280 with the constraint at 0.254: +5.7 % on R(D⁺). R(D⁺) 15 % higher comes back (1.150); with the τ parts of the backgrounds held 1.168.
**Why not more precise than step 3:** the veto removes 12 % of the signal but about 25 % of most backgrounds and half of D\*ℓν and D\*τν, so the two regions help the fit to tell D\*\*ℓν and gap modes from the signal. Without the split this is lost.
**Tested:** sum of the regions in every array, modifiers, constraint, injected R(D⁺) comes back; script 16 (K_L) keeps its two fits.

### b10-stat: how much of the error is statistical (finding, 2027-01-01)
**Correction.** The docs said "the data themselves are not the limit", because "data statistics" is only 7.6 % of 21.6 % (R(D⁺), step 3). That was misleading, as a question of the user on the MC statistics showed: 7.6 % is the error with all other parameters known. In the real fit the same data also determine the backgrounds (fake D per bin, gap size, rate of random slow π⁰ to 1.4 % from a prior of 20 %), and these errors shrink with more data too.
**Check:** without MC statistics √(21.59² − 9.60²) = 19.3 %; 21.6 / 19.3 = 1.12 = √1.25, the factor of a purely statistical error with 4× MC.
**Luminosity** (approximate templates; they give 23.8 % where the real ones give 21.6 %, so only the ratio counts):

  | data and MC | R(D⁺), step 2 | R(D⁺), step 3 | R(D\*), step 3 |
  |---|---|---|---|
  | × 1 | 25.4 | 23.8 | 24.4 |
  | × 2 | 20.4 | 18.2 (× 0.76) | 18.0 |
  | × 4 | 16.3 | 13.9 (× 0.58) | 13.3 |
  | × 2, the MC stays | 21.5 | 19.5 | 19.4 |

  Purely statistical would be × 0.71 and × 0.50. This assumes that the model describes the data; effects without a parameter (form factors, K_L, tracking, lepton ID) do not shrink and are not in it.

### b10-linked-test: Dℓν and D\*ℓν inside the backgrounds (AGREED, user 2026-12-30; test IMPLEMENTED 2026-12-30)
**Question (user, 2026-12-30):** should all semileptonic decays inside fake D, fake leptons and BB̄ background follow the fitted yields, not only the τ modes (b10-comb-signal)?
**1. Test, now:** script 15 fits every step a second time with the parts `Dlnu` and `Dstlnu` of comb, hadB, fake D and fake leptons linked to `mu_Dlnu` and `mu_Dstlnu` (`follow=tuple(PARTS)`), and fits Asimov data in which one of the decays is 5 % more frequent everywhere with the normal model (`linked_test`; last page of the report). The normal fit stays unlinked: the fitted yields also absorb differences of efficiency and luminosity, which the tuning has already (b10-comb-signal).
  **Run checked (2026-12-30, analyst commit 384a934): the link is not needed**, the normal fit stays as it is:

  | (%) | error, not linked | error, linked | shift if Dℓν + 5 % | shift if D\*ℓν + 5 % |
  |---|---|---|---|---|
  | step 1, R(D\*) | 29.38 | 29.25 | +0.62 | −0.53 |
  | step 2, R(D⁺) | 27.82 | 27.84 | +0.91 | +0.63 |
  | step 3, R(D⁺) | 21.59 | 21.57 | +0.37 | +0.51 |
  | step 3, R(D\*) | 25.38 | 25.38 | +0.71 | +0.56 |
**2. With the new ntuples:** script 7 gives the D\*\*ℓν (narrow, broad) and gap parts of the backgrounds templates of their own (`PARTS` has only D and D\*), so that they follow `dss_narrow_size` and `dss_broad_gap_size`. Reason: the same decay has two rates in one fit now, the tuned one in comb + hadB (gap and broad × 0.36) and the measured one in the SR templates. Goes with the cross-check "tuned weights on all components" (b10-pause, 3).

### b10-pause: remaining cross-checks of the R(D) fit with the new ntuples (AGREED, user 2026-12-28)
**Decision (user, card, 2026-12-28):** the cross-checks are done with the reprocessed ntuples, not now; B10 pauses on the present ntuples. **Why:** the present numbers are a rehearsal, the fit works from start to end, every check would have to be repeated, and Part C and the gap MC have priority.
**Cross-checks to do then:** (1) the fit without p\*_ℓ < 0.4 GeV (v5-window-run); (2) without the prior on the size of broad D\*\*ℓν + gap (b10-dss-size); (3) tuned weights instead of the decay rates c only (b10-weights). (2) and (3) need a switch in `scripts/15_RD_fit.py`, (1) a cut in script 7; not coded yet.

### b10-fakeD-ratio: how well the ratio window / sidebands of the fake D is known (AGREED, user 2026-12-28: option A; IMPLEMENTED 2026-12-28; rerun checked 2026-12-28)
**Decision (user, card, 2026-12-28): option A**, four slopes with a prior of ± 10 %.
**Implemented** (`rd_fit.ratio_slope`, `SLOPES`, `SIZES['fakeD_slope']`): pyhf histosys `fakeD_slope_missm2_SR`, `fakeD_slope_pDl_SR`, `fakeD_slope_missm2_DstVeto`, `fakeD_slope_pDl_DstVeto`, on the fake D (all parts) of the D_M windows, shared by e and μ. +1σ: −10 % at MissM2 = −4 GeV² (p_D_l = 1 GeV) to +10 % at 8 GeV² (4 GeV), linear between, constant outside. Only script 15 has to run again.
**Expected with approximate templates:** R(D\*) ± 26.6 % alone; R(D⁺) ± 20.4 %, R(D\*) ± 24.3 % together. The fit measures the slopes to 3 % (SR) and 5 to 6 % (D\* veto region). A slope of 5 % in the data then moves the results by at most 2.4 %; without the parameters by up to 16 %.
**Tested:** the size by hand; same result as pyhf's own fit; the errors equal those of the exact information matrix with every MC factor as a parameter (HESSE of cabinetry is up to 4 % off).
**Rerun checked (2026-12-28, analyst commit 85e1736): fine.** Same bins as before (412 and 618), both fits valid, values 15 % higher come back (1.150).

  | error of ... (%) | R(D\*), region alone | R(D⁺), together | R(D\*), together |
  |---|---|---|---|
  | total (without the slopes, 3be702a) | 29.4 (24.2) | 21.6 (19.9) | 25.4 (20.9) |
  | fake D from the sidebands | 26.5 | 9.2 | 21.4 |
  | the four slopes | 16.6 | 8.4 | 14.3 |
  | random slow π⁰ | 13.8 | 12.8 | 15.4 |
  | D\*\*ℓν + gap | 11.7 | 13.3 | 8.4 |
  | MC statistics | 12.8 | 9.6 | 11.1 |
  | data statistics | 8.6 | 7.6 | 9.3 |

  The parts are correlated and do not add up. Correlation of R(D⁺) and R(D\*) −0.18. Errors 1 to 3 % (absolute) above the estimate with approximate templates. The fit measures the slopes to 3.4 and 3.7 % (SR), 5.2 and 5.4 % (D\* veto region; 5.5 and 6.1 % when it is fitted alone).

*As proposed:*
**Context.** With b10-fakeD-shape the fit takes the fake D of every bin from the sidebands and multiplies it with the MC ratio window / sidebands of that bin. The model has no uncertainty on this ratio but its MC statistics.
**How much it matters** (approximate templates read back from the first report; fake D in the windows changed, sidebands not):

  | change of the ratio | R(D\*), region alone | R(D⁺), together | R(D\*), together |
  |---|---|---|---|
  | + 5 % in all bins | −4 % | +3 % | +6 % |
  | slope in MissM2, −5 % at −4 GeV² to +5 % at 8 GeV² | +16 % | +11 % | +14 % |
  | slope in p_D_l, −5 % at 1 GeV to +5 % at 4 GeV | −10 % | −5 % | −14 % |

  A common factor is harmless; a slope of a few percent is not.
**The ratio in the MC** (run 3be702a; relative to its mean). SR window: falls with MissM2, from +7 to +10 % at −4 to −2 GeV² to −3 (e) and −8 % (μ) above 6 GeV²; flat within ± 4 % in p_D_l from 1 GeV on. D\* veto region: falls with p_D_l, from +20 % at 1.0 to 1.5 GeV to −22 % above 3.5 GeV, and is 25 to 30 % low at MissM2 −4 to −2 GeV², because a random slow π⁰ is found more often in some events than in others.
**The fit can measure slopes itself** (approximate templates; four parameters: a slope in MissM2 and one in p_D_l, for the SR window and for the D\* veto region, each shared by e and μ; −s at the low and +s at the high end):

  | prior s | R(D\*), region alone | R(D⁺), together | R(D\*), together |
  |---|---|---|---|
  | no slopes (as now) | 23.1 % | 18.9 % | 20.6 % |
  | ± 3 % | 24.7 | 19.9 | 22.3 |
  | ± 5 % | 25.7 | 20.1 | 23.3 |
  | ± 10 % | 26.6 | 20.4 | 24.3 |
  | free | 27.2 | 20.6 | 24.8 |

**Options.**
- **A (recommended): the four slopes with a prior of ± 10 %.** *For:* the prior is as large as the slope of the MC itself in the SR, and the fit measures the slopes to 3 to 6 %; costs little; no new data. *Against:* four more parameters; only linear differences are covered.
- **B: measure the slopes** by comparing the lower with the upper D_M sideband in data and MC (CC-comb, WC-comb, WC-tight; those of the SR need the user's go-ahead), then a prior of about ± 2 to 3 %. *Against:* one more script and run; gains at most 0.5 to 2 % (absolute); has to be redone with the new ntuples.
- **C: no uncertainty.** Not recommended: 5 % in the MissM2 slope of the SR would move R(D⁺) by 16 %, more than half of its error, unseen.

### b10-fakeD-shape: the shape of the fake D in the fit (AGREED, user 2026-12-27: option A; IMPLEMENTED 2026-12-27)
**Decision (user, card, 2026-12-27): option A**, the shape from the sidebands.
**Implemented.**
- **Script 7:** the D_M sidebands get the bin edges of the window (`bbbar_templates.np_binning`; binning `auto`). One rerun is needed; the fit refuses older template files.
- **Fit** (`rd_fit.py`): pyhf `shapefactor` `shape_fakeD_e` and `shape_fakeD_mu`, one free factor per bin, on all parts of the fake D (the Dτν and D\*τν parts still follow R(D⁺) and R(D\*)), shared by the SR window, the D\* veto region and the sidebands. They replace `mu_fakeD_e`, `mu_fakeD_mu`.
- **Bins:** all regions of a channel have the same fit bins: neighbors joined until each has 10 expected events in every window and 10 expected fake D in the sidebands. About 95 per channel, some 190 factors. Finer bins (1 instead of 10 events) gain nothing (≤ 0.1 % on the errors).
- **Minimum:** Newton steps with the Fisher matrix instead of MIGRAD (195 free parameters); same values and errors as pyhf's own fit with MINUIT, the 191 factors included (tested). Tested too: a change of the fake D shape that is the same in window and sidebands does not move the results; toys give the expected errors.
- **Report:** one more page per stage (fake D in the sidebands, MC ratio window / sidebands, error of the factors), `_fakeD.csv`, and "fake D from the sidebands" in the list of errors.
**Rerun checked (2026-12-28, analyst commit 3be702a): fine.** All yields of script 7 unchanged, window and sidebands with the same bins; 106 (e) and 100 (μ) fit bins, 412 and 618 in all; both fits valid, values 15 % higher come back (1.150).

  | error of ... (%) | R(D\*), region alone | R(D⁺), together | R(D\*), together |
  |---|---|---|---|
  | total | 24.2 | 19.9 | 20.9 |
  | fake D from the sidebands | 21.0 | 8.8 | 16.9 |
  | random slow π⁰ | 12.4 | 12.4 | 12.9 |
  | MC statistics | 10.6 | 8.8 | 9.1 |
  | data statistics | 8.6 | 7.6 | 9.3 |
  | D\*\*ℓν and gap | 8.2 | 12.5 | 5.9 |
  | transfer CR → SR | 6.0 | 7.1 | 8.3 |
  | slow-π⁰ efficiency | not in it | 6.2 | 5.2 |

  Correlation of R(D⁺) and R(D\*) −0.17. The factors of the fake D are known to 2.4 to 25 % (median 5.5 %). MC ratio window / sidebands: b10-fakeD-ratio.
**Expected before, with approximate templates:** R(D\*) ± 23 % (region alone); R(D⁺) ± 19 % and R(D\*) ± 21 % (together), correlation −0.2 (was −0.6). **Left:** b10-fakeD-ratio.

*As proposed on 2026-12-27:*
**Context.** The first run (b10-fit-run) shows that the fit measures R(D\*) mostly with the fake D. The fake D holds decays B → D\*τν with a wrong D (1975 (e) and 863 (μ) events in the D_M sidebands, more than the 952 and 469 true D\*τν in the D\* veto region). They follow R(D\*) (b10-comb-signal), and they sit at higher MissM2 than the other fake D. The model has no uncertainty on the shape of the fake D, so the 120000 sideband events turn any small shape difference into a value of R(D\*).
**Why that is not acceptable:** the MC shape of the fake D is not that good. In the WC-tight sidebands MissM2 and p_D_l fail in e (p = 1·10⁻⁴ and 4·10⁻⁴; v5-sidebands-run).
**Expected errors** (Claude's estimate with templates read back from the plots of the report; it reproduces the run within about 6 % of the error):

  | shape of the fake D | R(D\*), region alone | R(D⁺), together | R(D\*), together |
  |---|---|---|---|
  | MC shape, no uncertainty (as now) | 12.6 % (run: 13.1) | 16.9 % (17.8) | 12.4 % (12.9) |
  | slopes and curvatures in MissM2 and p_D_l free, per channel | 17.5 % | 17.6 % | 16.1 % |
  | third order | 19.6 % | 17.7 % | 17.9 % |
  | free in every bin, per channel | 23.8 % | 18.8 % | 20.9 % |

**Options.**
- **A (recommended): free in every bin.** One free factor per bin and channel on the fake D, the same in the window and in the sidebands: the sideband data give the shape, the MC only the ratio window / sidebands per bin. *For:* no assumption on the MC shape; the D\*τν part of the fake D is right automatically; close to the user's older fits, which took the fake D template from the sidebands. *Against:* the largest error of R(D\*); script 7 needs the same bins in window and sidebands (one rerun).
- **B: a few smooth shape parameters** (slopes and curvatures). *For:* smaller error, no rerun of script 7. *Against:* part of the R(D\*) precision still comes from the assumed shape, and it depends on how many parameters one takes.
- **C: as now.** Not recommended.
**R(D⁺) hardly depends on the choice** (17 to 19 %).

### b10-fit-run: first Asimov run of the fit (CHECKED 2026-12-27, analyst commit 657e10e)
**Checked:** both fits valid; true values 15 % higher come back (1.150); 742 and 478 bins; yields equal those of script 7; MC statistics raise the error by 13 %, as expected for four times the data (√1.25 = 1.12).

  | error of ... (relative) | R(D\*), region alone | R(D⁺), together | R(D\*), together |
  |---|---|---|---|
  | total | 13.1 % (± 0.033) | 17.8 % (± 0.053) | 12.9 % (± 0.033) |
  | data statistics | 6.5 | 7.3 | 7.4 |
  | MC statistics | 5.4 | 8.3 | 6.0 |
  | random slow π⁰ | 4.3 | 13.1 | 8.4 |
  | D\*\*ℓν and gap | 2.3 | 10.8 | 2.2 |
  | slow-π⁰ efficiency | not in it | 6.1 | 3.4 |
  | transfer CR → SR | 1.8 | 4.6 | 1.9 |
  | other BBbar NPs | 1.2 | 2.8 | 1.9 |
  | fake leptons, fake tracks, continuum | 1.8 | 2.6 | 2.1 |
  | D\*\*τν | 0.6 | 1.2 | 0.3 |
  | R(D⁺) held at the SM value | 6.0 | free | free |

- **Correlation of R(D⁺) and R(D\*): −0.59.**
- **The provisional sizes do not matter:** the fit measures the random slow π⁰ to 1.3 % and the slow-π⁰ efficiency to 1.1 % by itself (priors 20 and 10 %); fake leptons and D\*\*τν contribute little. What costs precision is that the split of the fake D between the two regions is free; D_M sidebands for the veto variable (NEXT_REPROCESSING.md) would help.
- **Broad D\*\*ℓν + gap** is measured by the fit too (size to 15 %, shape to 17 % of its prior): it relies on the present gap template, which the gap mode signal MC will replace.
- **Abnormal:** with the Dτν and D\*τν parts of the backgrounds held at the SM rate the error of R(D\*) is 31 % instead of 13 %. So the parts carry most of the sensitivity, mainly those in the fake D: b10-fakeD-shape. The D\* veto region with its own D\*τν gives 20 to 30 %, as estimated before (b10-dstveto).
- **Why the random slow π⁰ matters for R(D⁺)** (user's question, 2026-12-27; the reconstruction of D⁺τν and D⁺ℓν needs no slow π⁰): for the signal and Dℓν it cancels; with the uncertainty only on these two its part is 0. It comes from the backgrounds, through the D\* veto: 22 to 30 % of every background without a true D\* → D⁺π⁰ leave the SR (D⁺τν 12 %, D⁺ℓν 9 %), about 21000 of 88000 events in e. The rate known to 1.3 % means ± 280 background events in the SR, 10 % of the 2760 D⁺τν. With the rate known exactly R(D⁺) would have ± 12.0 %.
  Without the veto this part is gone, but R(D⁺) gets worse (about ± 26 % with R(D\*) free; approximate templates), because D\*τν and D\*ℓν stay in the SR. The new ntuples have the veto variable for the D_M sidebands too (`DstVetoSB_massDiff_0`): the rate can be measured on the fake D there, R(D⁺) then about ± 16 % instead of 19 %, if the rate relative to the MC is the same for all backgrounds (to be tested).
- **For Part C:** the fit works and C1 can start. Its result for R(D⁺) has to be made with the final treatment of the fake D shape, because a K_L weight changes that shape too.
- **cabinetry (user 2026-12-27):** `cabinetry.model_utils.prediction` is not used, it needs too much memory; the band is computed in `rd_fit_plots.band`.

### b10-fit-script: the script of the two fits, Asimov data only (IMPLEMENTED 2026-12-26; the sizes below PROPOSED)
**Context.** b10-joint-fit needs a script for two fits with the same model. `scripts/15_RD_fit.py` (module `scripts/tools/rd_fit.py`; method: `BBBAR_FIT.md`, section 7.5) reads the template files of script 7, no ntuples and no data.
**Free parameters:** R(D⁺) (stage joint), R(D\*), the yields of Dℓν and D\*ℓν, the fake D yields of e and μ.
**Sizes taken from earlier decisions:** the 18 NPs of comb + hadB (b10-nps), D\*\*ℓν + gap (b10-dss-size), fake tracks ±20 % (user 2026-12-03), continuum yield 10.9 % (e) and 5.2 % (μ) from 5a at the SR cut, R(D⁺) ±15 % in the stage veto (the error of the SM value used in the BBbar model).
**Sizes chosen by Claude, not decided yet:**

  | parameter | size | why |
  |---|---|---|
  | how often a random slow π⁰ puts an event into the D\* veto region | ±20 %, one parameter for e and μ | wide on purpose; the comparison of the two regions measures it |
  | efficiency of the slow π⁰ of a real D\* (stage joint) | ±10 % | no correction yet (M5 Q3); also measured by the two regions |
  | fake leptons, per channel | ±20 % | until the PID fake-rate errors are propagated |
  | D\*\*τν | ±30 % | the error of R(D₁) and R(D₂\*) |

**Not in the model yet:** form factors, the shape of the fake D, lepton ID and tracking corrections, the momentum dependence of the slow-π⁰ efficiency.
**Tests** (`scripts/tests/test_rd_fit.py`, 8): same minimum, values and errors as pyhf's own fit with the staterror as parameters; same errors, correlations and band after the fit as cabinetry's own fit; injected R(D⁺) and R(D\*) come back; which parameter acts on what; the list of what the error is made of; the whole script. Numbers from made-up shapes say nothing about the real precision; the first run on the real templates is the user's.
**Report (user 2026-12-26):** before the first run the user asked for the setup and the results in the PDF. It now has 35 pages: regions, samples with yields, templates, the modifiers of every sample, the effect of every constrained parameter, fit result and tests, pulls and impacts, correlation matrix, projections with uncertainty bands (`scripts/tools/rd_fit_plots.py`). The user also wants the usual cabinetry figures: a second PDF, `rdfit_<tag>_cabinetry.pdf`, has `modifier_grid`, `data_mc`, `pulls` and `correlation_matrix` for both stages.
**Covariance (2026-12-26):** taken from the Fisher matrix at the minimum instead of HESSE. The comparison with the exact matrix of the full pyhf model showed that HESSE was off by up to 8 % in the error of a nuisance parameter and 0.09 in a correlation (R(D⁺), R(D\*): below 1 % of the error; realistic made-up templates).
**For Part C and the gap MC:** `--asimov-from BASE --tag NAME` fits Asimov data made from a second template file with the nominal model and gives the shift of R(D⁺) and R(D\*). The gap is one entry per term of the template file, so a new gap sample replaces only that.

### reproc: full reprocessing with `light-2611-makemake` and one script (DECIDED by the user 2026-12-26; script IMPLEMENTED 2026-12-27)
**Context.** The gap mode signal MC needs a processing. The present on-resonance ntuples are from `light-2505-deimos`, the off-resonance ones from
`light-2609-luna`; the truth variables for MCAmbulance and HAMMER are in none of them.
**Options shown.** A (recommended): only the gap samples, like the present ntuples. B: the new release for all data and MC.
**Decision (user 2026-12-26): B.** BDT, corrections and the BBbar tuning are redone. `2_Reconstruction.py` had been changed for this on 2026-12-27; **the user wants
the old file untouched and the changes in a new one** (2026-12-27), so that the two can be compared.
**Lepton PID cut (user 2026-12-27, card): 0.6.** Reason: 0.9 can be applied later, 0.6 not recovered; PID studies, fake lepton sideband. Not chosen: 0.9 (smaller files).
**Recommendations (user, output of `b2help-recommendation`, 2026-12-27):** global tag and photon bias table set in the script; timing cut of the ROE photons stays at the new variable.
**Additions (user 2026-12-27; `REPROCESSING_ADDITIONS.md`, items 1-3), IMPLEMENTED 2026-12-27.** Electron p > 0.3 GeV after the brems correction (0.2 before);
photon efficiency of the ROE in MC with a second ROE mask, `eff_mask`; fourth daughter of the D\*\*. Item 4 (generated decay as text, branch `__MCDecayString__`, MC only): on (`MC_DECAY_TEXT = True`; user 2026-12-27), because the size test gave 3.2 % of a 5000-event MC file.
**`eff_mask` stays as it is, MC only (user 2026-12-27).** Test on 5000 generic MC events: the mean weight of the true ROE photons is 0.988; the mask drops 1.6 % of them where 1.2 % would be
right, because weights above 1 (mostly at 0.05-0.2 GeV) cannot be applied. **Uncertainty:** templates with and without `eff_mask`. The overflow of the `photon_eff` histogram is photons below
30 MeV without a weight, which the ROE energy cut removes.
**Implemented (2026-12-27).** `Recon_scripts/3_Reconstruction_2611.py`, for data and every MC. Added: truth chains of both B (10 daughters each), ancestor-B variables, 10 daughter slots, `nMC_K_L`,
event counter, D\* veto pair of the D_M sidebands and its truth, PID outputs and φ of the leptons, momentum-scale variations, number of ROE photons, `isMC`, HLT flag. Wrong-charge
trees for every sample. Changed: tracks are corrected before the brems correction again; the undefined `my_path` (NameError) is `main_path`; `tagCurlTracks` removed (never
used); `B0_mcDaughter_0_M` is now `B0_mcRecoD_M`, the D\*\* mass is `B0_mcXc_M`. The selection is otherwise the one of the script of 2026-11-20.
**Checked.** Every module and variable compared between the two releases in the basf2 source; the script with stand-ins for basf2 (7 tests) and by an independent review
against the source. The review found: energy cuts of the ROE photons below 0.05 GeV would have had no effect; a wrong `--data_type` was not noticed for MC files; only 5 of the
10 daughters of each B were stored. All three are fixed. Not run with basf2.
**Open.** The settings and checks of `NEXT_REPROCESSING.md`, section 1. C1 runs first, on the present ntuples, because it decides about the extra K_L variables (C-L3).
**Now in:** `NEXT_REPROCESSING.md`; `GAP_MC.md`.

### reproc-review: independent review of the script before the first grid submission (DONE 2026-12-28; additions AGREED by the user and IMPLEMENTED 2026-12-28)
**Context.** The user asked for a last review by reviewers who had not worked on the script: selection, corrections, missing variables, sample types, grid. Six reviewers, then three others who tried to refute
the findings against the code and the basf2 source. **Result.** No mistake found that would force a new processing. One thing could not be seen from the source:
**Photon energy bias table, photons outside of it.** basf2 applies the out-of-range weight of the table without a check, and its example script for such tables uses −1. **Checked by the user 2026-12-28**
(`check_photon_bias.py`, in the git history; experiments 12-35 without 34, one run each): the out-of-range weight is **1** in all 16 tables, and the other weights are 0.986 to 1.023. Nothing to change.
**Added (user 2026-12-28).** Five background and injection variables of the recommendations; ΔM of the best D\* pair of the candidate's own D and the momentum of the D in the best pair of the event (the veto itself is
unchanged: best pair of the event); momenta of the two pions in `KS`; `L1Trigger`, `HighLevelTrigger`; a fixed random seed, so that a job that runs again gives the same `eff_mask`.
**Later.** The uncertainty of the photon energy correction needs a second pass over data with the tables `PhotonEnergyBiasCorrection_upper` and `_lower` (both are in the performance tag; setting `PHOTON_BIAS_TABLE`),
for example on off-resonance data. **Local test (user 2026-12-28, 2000 events each):** fine. Only errors: the recommended
`timeSinceLastInjectionMicroSeconds` needs the payload `TTDOffsets`, which is in none of our global tags; replaced by `timeSinceLastInjectionSignalMicroSeconds` (without the constant delay per ring). Details: `NEXT_REPROCESSING.md`, section 5. **Now in:** `NEXT_REPROCESSING.md`, 2, 5.

### reproc-grid: grid submission, and small test files removed from the repository (user 2026-12-28; submission script IMPLEMENTED, not run on the grid)
**Submission.** `Recon_scripts/submit_grid_2611.py`: 37 projects with the collections and MC luminosities given by the user, 7 small test projects first, off-resonance data with two files per job (user).
**Removed (user: remove minor and test files from the current version):** `collections.txt`, `check_local_test.txt`, `check_photon_bias.py`, `check_photon_weights.py`, `test_decay_text.py` in `Recon_scripts/`; their results are in
the docs. `.gitignore` keeps `Recon_scripts/*.txt` out from now on, because the repository is public. Kept: `check_local_test.py` (needed for the first grid files) and the older files that the user kept in CLEAN-2.
**Also removed (user 2026-12-28, card):** `docs/details/recommendation_2611.txt`, the internal performance recommendations; the docs point to the command `b2help-recommendation`.
**Now in:** `NEXT_REPROCESSING.md`, 4, 5.

### reproc-roe-gamma: photon energy cut of the rest of event per ECL region (DECIDED by the user 2026-12-28; IMPLEMENTED; comparison DONE, fine)
**Decision.** `ROE_GAMMA_E = (0.08, 0.05, 0.06)` GeV: forward endcap, barrel, backward endcap, for the working group review. Before: 0.05 GeV everywhere, as in the present ntuples. The performance recommendations
give no thresholds per region. **Consequences.** The cut also holds for `eff_mask` and for the K_L clusters (`nKLcl_ROE`, `E_KLcl_ROE`). Photons below the cuts cannot be brought back offline, and every ROE variable
differs from the present ntuples (the BDT is trained again anyway). **Check.** `check_local_test.py --compare` on the same events with the old and new cuts (user, 2026-12-28, 20000 events of MC and of off-resonance data): no candidate lost or new, about 2 % fewer photons, `roeEextra` 0.01 GeV lower.
The small grid test projects stay valid if they ran with the old cuts: they test the samples and the grid. **Now in:** `NEXT_REPROCESSING.md`, 1, 5.

### slow-pi0-photons: tighter photon cuts for the slow π⁰ of the D\* veto? (user 2026-12-29: save the columns; IMPLEMENTED, selection unchanged)
**Question (user).** A cut of 100 MeV on the photons of the slow π⁰ in the endcaps, in the reconstruction. **Facts.** Generator-level toy of B → D\*ℓν, D\*τν with D\*⁺ → D⁺π⁰ (HQET shape, 6 % energy resolution,
present photon energy cuts, no beam background, no photon MVA): 27-29 % of the real slow π⁰ have a photon in an endcap; median photon energy there 0.10 (forward) and 0.065-0.07 GeV (backward).

  | cut in both endcaps | real slow π⁰ kept | kept, if a photon is in an endcap |
  |---|---|---|
  | 50 MeV | 97 % | 89-90 % |
  | 60 MeV | 93-94 % | 75-78 % |
  | 100 MeV | 81-82 % | 29-36 % |

**Decision.** No cut in the reconstruction. The photons of the π⁰ of the best pair are saved, because the random slow π⁰ is the largest single part of the R(D⁺) error (b10-fit-run) and the columns cannot be added later
without a new processing. **Later, offline:** compare real and random π⁰ in MC (`pi0_isSignal`, `pi0_genMotherPDG`, `DstVeto_mcPDG`) for a few cuts; 50 MeV is a natural first value, because the photon MVAs were trained
above 50 MeV. The available π⁰ efficiency corrections hold only for the standard lists, so a new cut needs its own check in data. **Local run (user 2026-12-29, 5000 events each of MC and off-resonance data):** no error; the columns are
filled exactly where ΔM is, and their ranges are those of the cuts (mass 0.105-0.150 GeV, energy above 0.025 GeV, MVA outputs above 0.5 and 0.1). The two photons are ordered by position, not by energy: in this run
`gamma1` is never in the forward and `gamma2` never in the backward endcap, so a cut must always be applied to both. **Now in:** `NEXT_REPROCESSING.md`, 2.

### gap-mc: the gap mode signal MC for the SR templates (processing DECIDED 2026-12-26: reproc; SR plan PROPOSED)
**Context.** The SL/ME working group asks for the resonant gap samples (D₀\*, D₁′ → D(\*)ππ, D(\*)η; ℓ and τ) in place of the generic phase-space gap,
scaled to the BFs of BELLE2-NOTE-PH-2025-031. Order of the work (user, 2026-12-26): Part C, gap MC, MCAmbulance, HAMMER.
**Facts.** 12 semileptonic MC16rd samples exist, unskimmed, about 10⁷ events each; for τ no MC16rd sample is known. The B⁺ → D(\*)⁰η samples give no
true D⁺ from the signal B. The semileptonic luminosities of the note follow from 2 × N_leptons × N_Υ(4S) × f_xx × f × BF within 0.1 %; the τ ones do
not (3.3 and 30 times too large), so weights come from the formula. The η samples are only 1.2 times the data.
**First version (2026-12-26, removed 2026-12-27).** A script of its own, `Recon_scripts/3_Reconstruction_gapMC.py`: the selection of the present ntuples (three versions exist under the name deimos_1,
`--setup`; the user checks which one with `b2file-metadata-show -s`), plus the decay trees of both true B, the B of each particle, `nMC_K_L` and an event
counter. Test with stand-ins for basf2: `scripts/tests/test_gap_recon.py`, 5 tests, same reconstruction calls as the three old versions.
**Processing: the user chose the new release and a full reprocessing (reproc)**, against the recommendation to process like the present ntuples. The additions
of the gap script are now in `3_Reconstruction_2611.py`. **Proposed, to be decided by the user:** the use in the SR fit (`GAP_MC.md`, section 4): keep only the gap candidates with D and ℓ from one B, replace the
phase-space gap template, add a small τ gap template, no retuning of the BBbar model.
**Now in:** `GAP_MC.md`.

### b10-joint-fit: the D\* veto region and the SR in one fit, or one after the other? (AGREED 2026-12-26: option A, the region alone first)
**Decision (user 2026-12-26):** option A, one simultaneous fit, for the final fit. The fit of the D\* veto region alone comes first: its result is required material for the Belle II working group, which then gives the permission for the final fit. So it is a result of its own, not only a check. Script: b10-fit-script.
**Context.** R(D\*) comes from the D\* veto region (b10-dstveto). The run of script 7 shows how large the region is, and that the fake D of the two regions belong together.
**Facts** (D_M window, MC scaled to the data):

  | | leaves the SR, e | leaves the SR, μ |
  |---|---|---|
  | D\*τν, D\*ℓν | 52 % | 52 % |
  | fake D | 22 % (10176 events) | 22 % (6512) |
  | comb + hadB, fakeL, D\*\*, gap, qq̄ | 24 to 30 % | 24 to 30 % |
  | signal Dτν | 11.6 % (363) | 11.4 % (161) |
  | Dℓν | 9.3 % | 9.2 % |
  | fake D in the D_M sidebands | 3.3 % | 3.3 % |

- **For R(D⁺) the cut costs nothing by itself:** signal −12 %, everything else −26 %, so S / √B stays the same (+3 %).
- **R(D\*):** 1421 D\*τν events (e + μ) in the region, not the few hundred estimated from the old plots. Expected statistical error 7 % (all other templates fixed) to 20 % (comb, hadB and fake D free, without the help of the sidebands). D\*\*ℓν and the gap were fixed in both; their size there is uncertain too (2891 broad + gap events in e with a factor 1.86).
- **The fake D of the SR:** until now the sidebands fixed it with one MC ratio, window / sidebands = 0.64. The veto variable exists only for D candidates in the D_M window, so the cut removes 22 % of the fake D in the window and almost nothing in the sidebands; the ratio is now 0.50 and depends on how often the MC finds a random slow π⁰. If this is 10 % wrong, the fake D of the SR is wrong by 1018 (e) and 651 (μ) events; the signal has 2763 and 1255.
- The same random π⁰ move 9 to 12 % of Dℓν and Dτν and a quarter of the backgrounds out of the SR; real slow π⁰ of D\* decays move half of D\*ℓν and D\*τν. Both rates can be seen in the data only by comparing the two regions.
**Options.**
- **A (recommended): one simultaneous fit.** SR, D\* veto region and sidebands are separate channels; R(D⁺) and R(D\*) are free; the region stays out of the SR as decided. Two more parameters: how often a random slow π⁰ puts an event into the region (all components), and the slow-π⁰ efficiency for real D\*. *For:* the split of the fake D is measured, the common uncertainties (BB̄ model, D\*\*, fake D shape) and the correlation of R(D⁺) and R(D\*) are right automatically.
  *Against:* a larger fit. The fit of the D\* veto region alone is still done first, as a check.
- **B: one after the other.** R(D\*) from the region first, then a constraint in the SR fit. *For:* two small fits. *Against:* the shared uncertainties count twice or need a covariance by hand, and the fake D split must get an uncertainty from the MC.
**Asimov first in both cases**; the data of the D\* veto region only after the user's go-ahead, the SR stays blind.

### b10-dstveto: R(D\*) from the D\* veto region, which leaves the SR (AGREED 2026-12-26; the fits: b10-joint-fit)
**Context.** D\*τν is the largest background with a τ in the SR (1832 (e) and 890 (μ) events in the window with the decay rates, against 3126 and 1417 of the signal). Until now its rate was the SM value ± 15 %. The user has a region for it: 0.135 < ΔM < 0.145 GeV, ΔM = m(Dπ⁰) − m(D), with a slow π⁰ from the ROE.
**Decision (user 2026-12-26):** fit R(D\*) in the D\* veto region before the SR fit, remove the region from the SR, and let the D\*τν parts of the other backgrounds follow the fitted value (b10-comb-signal). This replaces "SR without D\* veto" of M5 Q2.
**Facts from the code and the older plots:**
- `DstVeto_massDiff_0` (`Recon_scripts/2_Reconstruction.py`) belongs to the **event**: the best pair of any good D⁺ and any slow π⁰, not strictly our signal D and a π⁰ of its ROE. Data and MC do the same. The order of the best-candidate selection and this cut does not matter for that reason.
- It uses only D⁺ inside the D_M window, so the region has **no D_M sidebands**: the fake D yield there has to come from the usual sidebands and the MC.
- Old MC yields of the plotting notebooks (cut close to the present one): D\*τν about 90 to 280 events per channel and run period in the region, at about 10 % of the total at high MissM2. That gives a rough 10 to 15 % on R(D\*), statistics only, similar to the 15 % assumed until now but from our data. (Replaced by the run of script 7: 1421 events, 7 to 20 %; b10-joint-fit.)
- The slow-π⁰ efficiency corrections are not ready (M5 Q3). They mostly cancel in R(D\*), measured against D\*ℓν in the same region, but they decide how many D\* events stay in the SR.
**Implemented (templates only, MC):** script 7 loads the SR selection once and splits it (`bbbar_io.split_dst_veto`): the SR terms are without the region, `DstVeto_win_e` and `DstVeto_win_mu` are new terms with all components, weight modes, NPs and parts, on the bin edges of the SR window. `_dstveto.csv` and the console show which part of every component leaves the SR, and the expected statistical error of R(D\*).
**Not rerun:** 5b and script 9. The NPs of 5b are changes per decay and hold for any selection; its bin edges and its small remainder (≤ 0.06 % in the window) are taken over. D(CC-comb, SR) of script 9 can change by at most the shift of the comb + hadB composition when the region is removed; script 7 prints that shift. If it is not small against D = 5 %, script 9 has to be repeated with the new SR.
**Result (run of script 7, 2026-12-26):** the composition moves by 1.5 %, so D(CC-comb, SR) is between 3.7 and 6.8 % (5.2 % before), about 5.5 % if the two shifts are independent; the transfer term would go from 4.8 to about 5.0 % (at most 6.2 %). Script 9 is repeated once, when the SR definition is final (after the re-check of the SR optimum); until then 4.8 % stays.
**Open:**
1. How the result enters the SR fit: decided, b10-joint-fit.
2. The data of this region are opened for the fit only after the user's go-ahead. (They were plotted before, with an older cut.)
3. Part A's cut optimum was found without the veto; item 9 of `PART_B_PLAN.md`, section 12, covers it.
**Tests:** `test_dst_veto_split` (complement of `utilities.Dst_veto_cut`, nothing lost), `test_sr_templates` (new terms).

### b10-dss-size: the size of D\*\*ℓν + gap in the SR fit (AGREED and IMPLEMENTED 2026-12-26)
**Context.** In the SR fit the D\*\*ℓν and gap templates carry the decay-rate weights c (b10-weights, option A). Their rates are partly badly known, and they look like the signal (missing particles, D⁺ from the same B), so their error goes directly into R(D⁺). The tuned rates (r_bg = 0.36, k_dds at its limit) are not used for them, but they are a hint.
**Facts** (script 7, window yields; rates per light lepton from BBBAR_MODEL.md, 5.3):

  | | rate with c, B⁰, % | known to | window e: c / tuned | window μ: c / tuned |
  |---|---|---|---|---|
  | narrow D\*\*ℓν (D₁, D₂\*) | 0.88 | 12 % (HFLAV 2023: 0.10 and 0.027) | 9278 / 10089 | 6921 / 7526 |
  | broad D\*\*ℓν (D₁′, D₀\*) | 0.34 | 32 % | 2436 / 872 | 1736 / 622 |
  | gap (D(\*)η, D(\*)ππ) | 2.03 | 100 % ("purely a guess") | 8696 / 1426 | 5458 / 901 |
  | signal Dτν, for comparison | | | 3126 / 3399 | 1417 / 1540 |

- Broad + gap: 11131 (e) and 7194 (μ) events, 3.6 and 5 times the signal. The control regions want 0.21 times that, which is −2.5 σ of the prior of r_bg (log-normal, factor 1.86 at 1σ). The narrow part moves by +9 % (0.7 σ).
- Between c and tuned the narrow and the broad templates change only in size; the gap changes its shape as well (16-17 % of the events move: D against D\* in the gap, and s_gap).
**Options.** All parameters shared by e and μ and independent of the NPs of comb + hadB.
- **A (recommended): three parameters.** (1) Size of narrow D\*\*ℓν, ±12 %. (2) Size of broad + gap, log-normal with the factor 1.86, the prior r_bg has in the tuning. (3) One shape term of broad + gap: the difference tuned − c at equal yield, 0 ± 1. *For:* the well-known part stays constrained, the guessed part is measured by the SR data, and the shape
  covers the open D / D\* split; three parameters for eight decays. *Against:* if the tuned size is right, the prior of (2) is pulled by 2.5 σ.
- **B: two parameters.** One free size for D\*\*ℓν + gap together and the shape term. *For:* simplest, no prior. *Against:* the narrow part (45-49 % of the sum, known to 12 %) is tied to the guessed gap, and what is known is thrown away.
- **C: one parameter per decay** (D₁, D₂\*, D₁′, D₀\*, Dη, D\*η, Dππ, D\*ππ), each with its measured error. *For:* complete. *Against:* eight parameters which the SR data cannot tell apart; script 7 would have to write each decay as its own template.
**Not known yet:** how well the SR data fix the size of broad + gap next to the signal; that needs the templates (Asimov fit of the new fit script, point f). In A two cross-checks are planned there: (2) without its prior, and tuned instead of c weights with the switch. If the SR data cannot fix it, the point is reopened.
**Decision (user 2026-12-26, card): option A, three parameters.**
**Implemented.** `bbbar_templates.dss_modifiers`, used by `other_samples`: `dss_narrow_size` (normsys ±12 %), `dss_broad_gap_size` (normsys 1.86 and 1/1.86), `dss_broad_gap_shape` (histosys on broad and gap: +1σ = tuned weights scaled to the same broad + gap yield of the term). The names are the same in e and μ, so pyhf shares them. With the decays switched to `tuned`
the shape term points back to the c weights. No new run of script 7 is needed for this. Test: `test_dss_modifiers`.
**Not part of this point:** D\*\*τν (247 / 111 events, 8 % of the signal), to be settled with the signal modes.

### b10-weights: weights on the other SR templates (AGREED and IMPLEMENTED 2026-12-26)
**Context.** In the control regions the tuning weights every BB̄ event; in the SR only comb + hadB (section 1.3 of BBBAR_MODEL.md). Open for the other templates since M1-d. There are two layers of weights: **c**, the correction of each decay rate to PDG / HFLAV / the Belle II recipe, and the **tuned parameters** on top (r_SL, r_bg, k_dds, ...).
**Where it matters.** Dτν, D\*τν, Dℓν and D\*ℓν are one decay line each per channel: the weight is one number and changes no shape. D\*\*ℓν + gap and D\*\*τν are mixtures of many lines, so the weights change their shape and size. Rates per light lepton (or τ), % of B decays, before the D\*\* → D⁺ step (from the PDG table and the final tuning; no ntuples):

  | B⁰ (B⁺ is within 10 %) | MC as it is | with c | with c and the tuned parameters |
  |---|---|---|---|
  | narrow D\*\*ℓν | 1.05 | 0.88 | 0.96 |
  | broad D\*\*ℓν | 0.76 | 0.34 | 0.12 |
  | gap with a D | 0.40 | 0.95 | **0.00** |
  | gap with a D\* | 0.60 | 1.08 | 0.73 |
  | sum D\*\*ℓν + gap | 2.82 | 3.25 | 1.81 |
  | D\*\*τν | 0.66 | 0.13 | 0.13 |

**Options.**
- **A (recommended).** c only on the decay templates (signal, normalization, D\*\*, gap); the full tuned weights, as in the control regions, on fakeL and on the fake D from BB̄. *For:* the MC as it is has D\*\*τν five times too high and a wrong D\*\* mixture, so c is needed. The tuned r_bg = 0.36 and k_dds = −2 (at its limit) are fitted in the control regions, where these decays are one part of the mixture; they also absorb other differences (V4 fails), and
  they would remove the D-type gap, the part that feeds D⁺ directly, from a background that looks like Dτν (missing particles). fakeL and fakeD are mixtures of all B decays, like comb, so the tuned model describes them. *Against:* the same D\*\* decay has another weight in comb than in its own template.
- **B.** The full tuned weights on every BB̄ template, as in the control regions. *For:* one model everywhere. *Against:* see A; R(D⁺) then rests on r_bg and k_dds.
- **C.** No weights, as now. Not advised: wrong D\*\* mixture and D\*\*τν rate.
**Question of the user (2026-12-26): do fakeL and fakeD need the tuned weights at all?** fakeL gets the Belle II PID tables, fakeD is fitted in the D_M sidebands.
- **fakeL: yes, both corrections.** The PID tables correct the probability that a hadron of given momentum and angle passes as a lepton. The tuned weights correct how often, and with which momenta, a B decay gives the D⁺ that goes with it. They do not overlap, and the control regions use both. In the CC-comb window the tuned weights change fakeL by −13 % (e) and −5 % (μ), and
  above MissM2 ≈ 5 GeV² by −36 % / −43 %, against the decay rates only; WC-tight, against the MC without weights: −22 / −18 %. fakeL is small for e, but not for μ: in the old SR notebook (older cut, no PID weights) it is 3 % (e) and 32 % (μ) of comb + hadB. No data test of fakeL alone exists (2-5 % of the control regions).
- **fakeD: the size needs none, the shape does.** The free normalization is set by the sidebands, so the mean weight drops out. The shape in MissM2 × p_D_l stays that of the MC. Test on the control-region sidebands (82-90 % fake D; 4 terms, free fake-D normalization, all other components as tuned), χ² of the data:

  | Projection (ndf) | fake D with the decay rates only | with the tuned weights | and with the p\*_D tilt |
  |---|---|---|---|
  | MissM2 (76) | 524 | 116 | 85 |
  | p_D_l (71) | 451 | 122 | 78 |
  | MissM2 × p_D_l (683) | 1348 | 803 | 739 |

  Not an independent test, because the tuning was fitted to these sidebands too (in p\*_D, p\*_ℓ, cos θ). The SR sidebands will be one. A fake-D shape taken from the sideband data would need no weights, but a correction from the sidebands to the window. The tilt is a point for the fit script.
**In A the size of D\*\*ℓν + gap needs its own uncertainty** in the SR fit (Part B plan, section 12, item 7): normalization free or with a prior, and the difference B − A as a shape variation. Proposed when the workspace is set up.
**Decision (user 2026-12-26, in the thread): option A, with switches,** so that the effect of the tuned weights can be studied in the SR fit. The user asked for more reasons first:
1. *Are the PID tables not enough for fakeL?* Fake leptons = (B decays with a D⁺ and a hadron) × (probability that the hadron passes as a lepton). The tables give the second factor, from control samples (D\*, ...). The first is what our MC gets wrong: with all PID corrections applied, the MC of the four control-region windows is 14 % above the data, with the tuned weights within 2 % (V3, MissM2).
2. *Do weights from the control regions hold in the SR?* A weight belongs to a decay and to the momentum of its D or lepton, not to a region; another mixture gives another mean weight by itself. **Independent test for fakeD** (V4 files): the weights tuned in one region only, against the D_M sidebands of the other one, which that tuning never saw (p\*_D × p\*_ℓ × cos θ, free fake-D normalization, the rest as in V4), χ²:

  | Sidebands (ndf) | decay rates only | weights of the other region | rates + own tilt | weights + own tilt |
  |---|---|---|---|---|
  | WC-comb e / μ (222 / 191) | 446 / 365 | 312 / 273 | 380 / 280 | 254 / 196 |
  | CC-comb e / μ (222 / 190) | 498 / 361 | 286 / 218 | 431 / 336 | 267 / 204 |

  The slope of data / prediction in p\*_ℓ (0.90 to 1.16) goes away, except in the lowest bin (0.2-0.4 GeV, 1.12). The slope in p\*_D stays, because the weights of fakeD act on the lepton's B only; **the tilt is needed too** (to be proposed for the SR with the fit script).
- **Not proven:** no direct test of fakeL. Expected error of the weights there: like the CC / WC mismatch of comb + hadB, about 5 %; without the weights the yield changes by about 20 % (WC-tight). A sample with inverted lepton ID would test it, but needs new ntuples. The next test for fakeD under the SR cuts are the WC-tight sidebands (B9).
**Implemented.** Script 7 fills all SR components on the same binning in three weight modes: `none` (PID weights only), `rates` (c) and `tuned` (c and the tuned parameters; the B decays of `cr_sides`, no fitted normalization). Agreed modes: `bbbar_templates.SR_WEIGHTS` = comb + hadB `tuned`, decays `rates`, fakeL `tuned`, fakeD `tuned`; continuum and fakeTracks never.
`sr_weights(fakeL='none')` switches one group; `other_samples` and `pyhf_samples` take it. All modes are in the `.npz` file, so switching needs no ntuples. New output `_weights.csv` (yields per mode, `moved` = fraction that changes bins between rates and tuned). Tests: `test_weight_modes` (new), `test_sr_templates`.
**Limits.** The generic MC only (a signal MC for the τ modes is a point of the fit script). With comb + hadB not on `tuned`, their NPs keep the absolute size (for studies only).
**Run checked (2026-12-26, analyst commit 144a816).** Complete; comb and hadB on `tuned` equal the nominal templates; `_summary.csv` did not change. Window yields, e / μ:

  | Template | none | rates | tuned | shape moved, rates → tuned |
  |---|---|---|---|---|
  | fakeD (yield from the sidebands in the fit) | 51383 / 32274 | 48507 / 30385 | 45979 / 30018 | 4.7 / 3.6 % |
  | fakeL | 1590 / 2418 | 1511 / 2233 | 1328 / 2133 | 15 / 13 % |
  | D\*\*ℓν + gap | 23650 / 16973 | 20409 / 14115 | 12388 / 9049 | gap alone 16 / 17 % |
  | Dτν | 3202 / 1451 | 3126 / 1417 | 3399 / 1540 | one line, none |
  | D\*\*τν | 1204 / 535 | 247 / 111 | 245 / 111 | |
  | comb + hadB, for comparison | 23881 / 9475 | 21785 / 8555 | 15246 / 6198 | |

- **What the switches will change:** fakeD, a few percent of shape at a yield set by the sidebands; fakeL, −12 % (e) and −4.5 % (μ) in yield plus shape, for μ −100 events against 1417 signal events. The large one is D\*\*ℓν + gap (rates or tuned: 20409 or 12388 in e): its size uncertainty is the next point.
- **Second independent test of the weights on fakeD, now under the SR BDT cuts:** the WC-tight sidebands (v5-sidebands-run). They improve MissM2 and p_D_l and are not perfect; **the tilt is not needed there.**

### b10-nps: how many BBbar NPs the SR fit keeps (AGREED and IMPLEMENTED 2026-12-26)
**Context.** The SR templates have 57 BBbar NPs (53 of 5b and the p\*_D form, two MissM2 tails, two for the transfer term) and 4 yield remainders of 5b. Most are very small. The user wants a small model (model-size). The sizes are those of b10-templates-run; the new scaling changes only the transfer term.
**Size used.** Σ|Δ| over the bins of the window, comb + hadB, in % of their yield, the larger of e and μ. With the transfer shape at its measured size (5.8 / 4.7 %) all NPs together have a shape size of 6.9 % (e) and 5.9 % (μ).
**Options.**
- **A (recommended).** Keep the NPs with size ≥ 0.3 %: 16 with the two of the transfer term. Kept: transfer (2), p\*_D form, c_eig 0-4, f₀₀/f₊₋, parameter eigen-NPs 6, 7, 8, 11, 17, 18, MissM2 high tail. The 41 dropped ones add up to 0.9 % in shape, so the total shrinks by about 1 % of itself; their yield part (0.6 %) is added in
  quadrature to the flat transfer NP, so no yield uncertainty is lost. The low MissM2 tail (0.09 %) and the remainders go too.
- **B.** Size ≥ 0.2 %: 24 NPs; dropped 0.6-0.7 % in shape.
- **C.** Keep all 57.
**Check later.** The final test is the effect on σ(R(D⁺)) in the Asimov fit, all NPs against the kept ones; the cut is set again if they differ by more than a few percent. The selection is applied when the workspace is built, so the templates keep all NPs and nothing has to be rerun.
**Decision (user 2026-12-26, card): option A, keep 16.**
**Implemented.** `bbbar_templates.select_nps(info, summary)`, cut `NP_MIN_SIZE` = 0.003; `pyhf_samples` takes its result. The size is Σ|Δ| of comb plus Σ|Δ| of hadB over the yield of the term; one window (e or μ) above the cut is enough. The signed yield changes of the dropped NPs and the 5b remainder are added in quadrature to
`bbbar_transfer_yield`, each term with its own number (still one NP). Script 7 prints the kept names and the flat part. Tests: `test_np_selection` (new) and `test_sr_templates` pass. On the last run of script 7, with the new scaling applied to its numbers, the function gives the 16 NPs above and:

  | Term | yield (comb + hadB) | dropped NPs: size | dropped yield part | flat NP | total size, all → kept |
  |---|---|---|---|---|---|
  | window e / μ | 15246 / 6198 | 0.89 / 0.93 % | 0.63 / 0.59 % | 4.32 / 4.31 % | 6.86 → 6.81 / 5.85 → 5.78 % |
  | D_M sidebands e / μ | 140 / 60 | 2.6 / 3.1 % | 0.74 / 1.00 % | 4.34 / 4.39 % | 8.74 → 8.34 / 9.38 → 8.83 % |

- **Sidebands** (not in the proposal): the dropped NPs are larger there (some c eigen-NPs up to 0.9 %), but comb + hadB has only 200 candidates in them, so they carry no weight in the fit. The windows alone decide.

### b10-templates-run: SR templates with the transfer term and the MissM2 tails (CHECKED; scaling AGREED and IMPLEMENTED 2026-12-26)
**Context.** First run of script 7 with b10-transfer and b10-tails (analyst commit b457773). Files complete: 56 NPs, nominal yields and the 53 old NPs identical to the last run, transfer term scaled to exactly 4.82 % of the e + μ window yield, inputs right.
**Not as expected: the transfer scale is 2.16, not ≈ 0.75.** Half the WC-only − CC-only difference moves the window yield by 2.2 % only; I had estimated 6.4 %.

  | Window, % | comb e / μ | hadB e / μ | comb + hadB e / μ |
  |---|---|---|---|
  | half the difference (measured size) | +6.8 / +5.6 | −4.1 / −3.3 | +2.3 / +2.1 |
  | × 2.16 = `bbbar_transfer` now | +14.7 / +12.1 | −8.9 / −7.1 | +5.0 / +4.4 |

- **Why the estimate was wrong.** It used the first-order change of the mode tables, which has no kinematics: the p\*_D shape (pd_kt, pd_beta), the D\*\* and gap shapes and k_dds are missing, and they compensate part of the yield change. It is too large in the control regions as well: WC-only over CC-only in WC-comb e 30 % (V4 with full weights 18 %), in CC-comb e 15 % (6 %).
  The same estimate was used in b7-transfer ("half the spread is 7.2 %, the size of u × D"); that sentence is not valid. u × D itself does not use it.
- **What is wrong with the rule.** comb and hadB move in opposite directions, so the sum is a poor measure of the size. Scaling the sum to 4.8 % makes 1σ of the shape 1.08 × the full difference of the two tunings (4.5 %), twice what is needed to span them. The NP then moves 12 % (e) of the candidates between bins or
  components; all other BBbar NPs together 3.7 %.
**Options.**
- **A (recommended).** Shape NP `bbbar_transfer` at its measured size (half the difference, s = 1) plus one flat yield NP on comb + hadB, shared by e and μ, of √(4.82² − 2.23²) = 4.3 %, so that the total yield uncertainty stays at the agreed 4.8 %. One more NP and one more run of script 7. The run also writes the CC-only and the WC-only shift
  separately: half the difference is a fair 1σ only if the joint tuning lies between the two, and N₂, r_bg and k_dds of the joint fit do not.
- **B.** Keep the rule as run: one NP, 1σ ≈ the full CC / WC difference. No new run; conservative, and the largest BBbar uncertainty by far.
**Decision (user 2026-12-26, card): option A.** It replaces the scaling of b10-transfer.
**Implemented.** `bbbar_templates.transfer_sizes`, script 7: `bbbar_transfer` = half the difference in every bin, no scale; `bbbar_transfer_yield`, one normsys of √((u × D)² − half²) for all SR terms and both components (left out if half the difference is already larger than u × D). The JSON key `transfer` has u, D, `half_difference`, `flat`
and `shifts`: the yield of the CC-only and of the WC-only tuning relative to the nominal one, per term and component; script 7 prints them. Tests: `test_sr_templates` and `test_transfer_inputs` adapted, both pass.
**Rerun checked 2026-12-26 (analyst commit e1fb2f5): fine.** Half difference 2.23 %, flat part 4.27 %, as expected; nominal yields and the 55 other NPs identical to the last run; `select_nps` keeps the expected 16. Window yields of the single-region tunings relative to the nominal (joint) one:

  | %, e / μ | CC-only | WC-only | 1σ of the kept NPs |
  |---|---|---|---|
  | comb | −8.8 / −4.4 | +4.8 / +6.8 | 8.2 / 7.1 |
  | hadB | +10.2 / +7.8 | +2.0 / +1.3 | 7.6 / 7.3 |
  | comb + hadB | −1.0 / +0.5 | +3.6 / +4.6 | – |

- **comb: the nominal lies between the two, as wanted. hadB: it does not**; both single-region tunings give more hadB (N₂ and r_bg of the joint fit are below both). Half the difference alone is therefore too small for hadB.
- **The kept NPs together do cover it:** the largest shift of one yield is 1.3σ, and the four yields (comb, hadB × e, μ) have χ² = 4.4 (CC-only) and 4.5 (WC-only) for 4 numbers. Without the two transfer NPs it would be 38 and 50, so they are needed. No change. The test uses yields only; the shapes inside the window are not in the committed files.
**MissM2 tails in the SR** (% of comb + hadB of the window, 1σ): low tail 0.05 (e) / 0.09 (μ), high tail 0.47 / 0.02. The low tail is negligible in the SR, the high one is an e effect, as expected.
**First look at point (c), number of NPs** (shape size = Σ|Δ| over the bins, window, larger of e and μ; the transfer term left out of the sums):

  | Keep NPs with shape size ≥ | NPs kept (with the transfer term) | dropped, in quadrature: shape e / μ | yield e / μ |
  |---|---|---|---|
  | 0.10 % | 43 | 0.21 / 0.26 % | 0.13 / 0.18 % |
  | 0.20 % | 23 | 0.60 / 0.69 % | 0.40 / 0.39 % |
  | 0.30 % | 15 | 0.89 / 0.93 % | 0.63 / 0.58 % |
  | 0.40 % | 9 | 1.14 / 1.21 % | 0.84 / 0.78 % |

  All of them together: shape 3.7 / 3.5 %, yield 1.7 / 2.3 %. Decision: b10-nps.

### b10-tails: form of the MissM2 tail NP in the SR (AGREED and IMPLEMENTED 2026-12-26)
**Context.** Agreed: a shape NP on the SR comb + hadB templates, 1 σ = ±5 % below −3.8 GeV² and ±8 % above 7.7 GeV², peak fixed (v3-wce-accept, 2026-12-19). Open: one parameter or separate tails, shared by e and μ or not.
**Facts** (final model, V3 MissM2 term, D_M window; data − prediction in % of all events and of comb + hadB, error with the model band fully correlated).

  | Window | below −3.8 GeV²: all / comb + hadB | above 7.7 GeV²: all / comb + hadB |
  |---|---|---|
  | CC-comb e | +6.1 / +15.9 ± 8.3 | +1.3 / +3.9 ± 8.0 |
  | CC-comb μ | +6.6 / +13.6 ± 5.8 | no bin there |
  | WC-comb e | +6.5 / +8.4 ± 2.2 | +8.9 / +35 ± 16 |
  | WC-comb μ | +0.6 / +0.7 ± 2.1 | no bin there |

- Low tail: mostly BB combinatorial in WC-comb, seen in three of four windows; weighted mean 5.2 % of comb + hadB, i.e. the agreed ±5 %. WC-comb μ does not show it (2.6σ from WC-comb e).
- High tail: mostly fake D, clear only in WC-comb e (2.1σ), not in CC-comb e. The μ templates end at 8 GeV², so it is almost an e effect.
- So the two tails have different content and do not appear together: no sign of one common widening.
**Options.**
- **A (recommended).** Two NPs, `bbbar_missm2_low` (±5 %) and `bbbar_missm2_high` (±8 %), each shared by e and μ. The low tail has no signal and many events, the SR data will fix it. With one common NP that would also fix the high tail, for which the low tail says nothing.
- **B.** One NP for both tails, shared by e and μ (one parameter less).
- Not on the card: separate NPs per channel (four). The low tail hardly touches the signal, so the e / μ difference is not worth two more parameters.
**Boundaries.** By the candidate's MissM2 (−3.8 and 7.7 GeV²), before binning, as in script 8 (`bbbar_v5.TAILS`); a template bin across a boundary moves in proportion to its events in the tail.
**Decision (user 2026-12-26, card): option A.**
**Implemented.** Script 7 / `bbbar_templates.py`: Δ = size × (template of the candidates beyond the boundary), comb and hadB together, window and sidebands; the rest of the template is fixed, so the yield moves with the tail. The boundaries and sizes are now `bbbar_model.MISSM2_TAILS`, used by script 7 and by the WC-tight check. The templates of the final
model get 56 NPs (53 + 2 tails + transfer) and the 4 remainders.
**Tests.** `test_sr_templates` (bin contents by hand), `test_transfer_inputs` (tail events of the overflow counted, nothing above the boundary moves).
**Next (analyst):** one run of script 7 (SR MC only), same command as before; it covers b10-transfer and b10-tails.

### b10-start: B10 starts while B9 waits (AGREED 2026-12-26)
**Decision (user 2026-12-26, card):** prepare B10 now, one point at a time; the WC-tight data stay closed. Reason: the design does not depend on the PID answer; if the run 2 tables change, only the numbers are made again.
**Done.** The B10 list is sorted into settled, to decide (in order) and later: `PART_B_PLAN.md`, section 12. The largest BBbar uncertainty, the transfer term, is not in the SR templates yet, so it comes first (b10-transfer).

### b10-transfer: how the transfer term u × D enters the SR fit (AGREED and IMPLEMENTED 2026-12-26)
**Context.** The V4 non-closure is carried as u × D(CC-comb, SR) = 0.92 × 5.2 % = 4.8 % of the SR comb + hadB yield (b6-dplus-run, b7-transfer, trim-run). It is defined as a yield uncertainty. The SR templates (script 7) do not contain it: they have the 5b NPs, the p\*_D form and the remainder.
**Question.** Does a flat yield NP describe it, or does the shape change too? If the shape changes, a flat NP is too optimistic: the SR fit pins the comb + hadB yield with its own data and the uncertainty mostly disappears, while the shape change under the signal stays.
**Facts** (committed files of the final model, no new fit).
1. The V4 gap is not flat. CC-comb → WC-comb, window, (data − prediction) / predicted comb + hadB: 28 % (e) and 24 % (μ) at p\*_D 0.4-0.6 GeV, 13 / 12 % at 1.3-1.7, 5 / 4 % above 1.7. In p\*_ℓ it runs from about −5 to 25 % (e).
2. Shift of the SR yield from the joint tuning to the CC-only and the WC-only tuning (first order, `bbbar_model.first_order_change` on the 16 mode tables, window, with c; the tables have the older CC-comb and WC-comb cuts, which does not matter for the SR):

  | SR, % | CC-only | WC-only | (WC-only − CC-only) / 2 |
  |---|---|---|---|
  | comb + hadB, e / μ | −3.5 / −1.4 | +9.4 / +11.1 | +6.4 / +6.2 |
  | comb + hadB, e + μ | −2.9 | +9.9 | +6.4 |
  | comb, e + μ | −8.4 | +14.0 | +11.2 |
  | hadB, e + μ | +7.5 | +2.2 | −2.6 |

  So the tension moves comb and hadB in opposite directions, and e and μ alike. Half the spread of the sum (6.4 %) is of the size of u × D (4.8 %). **Correction 2026-12-26 (b10-templates-run):** this estimate has no kinematics and is too large; with the full weights half the spread is
  comb +6.5, hadB −3.9, sum +2.2 %. The opposite signs stay, the size of the sum does not.
**Options.**
- **A (recommended).** One NP, shared by e and μ and by comb and hadB: Δ = s × (template with the WC-only tuning − template with the CC-only tuning) / 2 in every (MissM2, p_D_l) bin, with s chosen so that the e + μ window yield moves by u × D = 4.8 % (s ≈ 0.75). It has the physics of the disagreement (N₁, r_SL) and the agreed size.
  Needs a small extension of script 7 and one run of it (SR MC only).
- **B.** One flat yield NP of 4.8 % (normsys), shared by e and μ. Simple, no new run, but fact 1 and 2 say the shape is wrong, and the fit will pin it.
- Not on the card: two flat NPs, one for comb and one for hadB (covers fact 2 but not fact 1, one more parameter).
**Decision (user 2026-12-26, card): option A.**
**Implemented.** `scripts/tools/bbbar_templates.py` (`read_transfer`, `scale_transfer`), script 7: NP `bbbar_transfer`, Δ = s × base × (w(WC-only) − w(CC-only)) / 2 in every bin of the window and the sidebands, one s for all terms and both components, set on the e + μ window yield. u is read from the V4 file, D from the
B7 cut scan at the cut of the tuning (0.9195 × 5.240 % = 4.82 %). The three files are found by the name of the nominal tuning (`bbbar_io.companion_files`, now also used by script 8); script 7 stops if they do not belong together or if s would be above 3. `info['transfer']` in the JSON keeps u, D, s and the file names.
**Tests.** `test_sr_templates` extended (window yield moves by exactly u × D, bin contents by hand, pyhf modifier), new `test_transfer_inputs` (committed files of the final tuning, wrong combinations refused, the command itself with synthetic SR samples).
**Next (analyst):** one run of script 7, together with b10-tails. Expected s ≈ 0.75.
**Caveat.** The CC-only / WC-only difference also contains the statistical errors of the two tunings, mainly for hadB, which WC-comb hardly constrains; the scale to u × D limits this.

### v5-window-run: the WC-tight window (PASSED 2026-12-26; B9 complete)
**Context.** Last stage of the v5-rule, run once by the analyst after the user's go-ahead (commit ba7a557, `--open window`, code of 8e55455 with the fake-D shape uncertainty). The fake-D fit and the MC are identical to the sidebands stage.
**Verdict: PASSED, all six tests.**

  | | e | μ |
  |---|---|---|
  | Window data / prediction | 30209 / 30025 | 17616 / 17537 |
  | Difference, % of comb + hadB (σ_tot) | +1.6 (4.5) = +0.36 σ | +1.2 (4.4) = +0.27 σ |
  | MissM2, χ² / 20 bins, p | 20.2, 0.44 | 17.7, 0.61 |
  | p_D_l, χ² / 20 bins, p | 17.5, 0.62 | 22.6, 0.31 |

- Recomputed from the files: yields, σ_tot and limits agree.
- **The pass does not depend on the uncertainties of the shape tests.** With the statistics of data and MC alone (no systematic at all, so also without the fake-D shape term of v5-sidebands-run and without the MissM2 tails) the four p values are 0.05 (MissM2 e), 0.49, 0.39 and 0.26: all above 0.01.
- **The test can tell a wrong model.** The MC without weights has 38308 (e) and 22371 (μ) events in the window, 27 % above the data; its comb + hadB is 18583 / 10959, the tuned one 11395 / 6791, and the data minus everything else give 11579 / 6870.
- **What it shows:** the tuned model, fitted at `lgb_comb` in CC and WC, holds under the SR BDT cuts for wrong-charge events. It does not test the composition of the SR (right charge); for this the transfer term u × D(CC-comb, SR) stays in the SR fit.
**One thing left, outside the rule: electrons of low p\*_ℓ.** Window e, data / model: 1.29 at 0.2-0.3 GeV (769 / 595 events), 1.09 at 0.3-0.4, 1.05 at 0.4-0.5; the sidebands show the same (1.40, 1.06, 1.03), so it is at least partly a fake-D effect. μ has 1.07 to 1.11 in its two lowest bins (0.4-0.6 GeV) with 5 times fewer events. It is visible at the lowest p_D_l (1.14 at 0.6 GeV)
and within the uncertainties there. The signal has soft leptons too, so the SR fit should be repeated without p\*_ℓ < 0.4 GeV as a cross-check (noted for the fit script, PART_B_PLAN.md, section 12).
**Consequences.** B9 is complete; the model is final and no step goes back to B6. WC-tight is unblinded now like any other control region (user 2026-12-05); it is not added to the tuning. The SR stays blind. **Now in:** PART_B_PLAN.md, 11 and 12; BBBAR_FIT.md, 6.6; NEXT_SESSION.md.

### v5-sidebands-run: the WC-tight sidebands (CHECKED 2026-12-26; one uncertainty AGREED and IMPLEMENTED)
**Context.** Second stage of the v5-rule, after the user's go-ahead for the sidebands (2026-12-26): analyst commit 144a816, `--open sidebands` with the final tuning. The window was not read (`opened` = sidebands only).
**The fit is fine.** Valid, nothing at a limit.

  | | e | μ |
  |---|---|---|
  | fake-D yield, relative to the MC (WC-comb value of the tuning) | 1.116 ± 0.010 (1.073 ± 0.017) | 1.056 ± 0.011 (1.080 ± 0.018) |
  | fake-D p\*_D slope (WC-comb value) | −0.002 ± 0.020 (0.186 ± 0.023) | −0.022 ± 0.024 (0.254 ± 0.027) |
  | deviance / bins, p | 271.7 / 219, 0.007 | 218.2 / 186, 0.043 |
  | σ_tot, % of comb + hadB | 4.52 | 4.41 |
  | **Predicted window yield, final** (blind run) | **30025** (29326) | **17537** (17668) |
  | **Allowed window yield, final** (2 σ_tot) | **28995 to 31056** | **16938 to 18135** |

- **No p\*_D slope is needed under the SR BDT cuts.** The slope of WC-comb is a feature of the BDT-comb region (CC-comb needs 0.05-0.07). So the suggestion in b10-weights to give the SR fake D the same tilt is too strong: expected value in the SR ≈ 0.
- The fitted total is 1.1 / 0.9 % below the sideband data (MC statistics in the deviance). This is about 1 σ of the fake-D yield and at most 0.4 σ_tot in the window.
**Independent test of the tuned weights on fakeD** (b10-weights, point 2): WC-tight was in no tuning. Data against the MC in the sidebands (97 % fake D), free normalization, statistics of data and MC, no systematics; read back from the committed histograms of the PDF. χ² (ndf):

  | | e: MC without weights | e: c and tuned weights | μ: MC without weights | μ: c and tuned weights |
  |---|---|---|---|---|
  | MissM2 | 150 (27) | 63, p = 1·10⁻⁴ | 55 (24) | 37, p = 0.04 |
  | p_D_l | 88 (21) | 50, p = 4·10⁻⁴ | 43 (20) | 36, p = 0.02 |
  | p\*_D | 26 (27) | 35, p = 0.15 | 30 (27) | 29, p = 0.34 |
  | p\*_ℓ | 174 (22) | 113, p < 10⁻¹³ | 49 (19) | 49, p = 2·10⁻⁴ |

- **The weights help under the SR cuts too** (MissM2, p_D_l; p\*_ℓ in e) and hurt nowhere by much. They are not perfect.
- **What is left:** e, p\*_ℓ 0.2-0.3 GeV: 754 events, model 538 (+40 %; 0.3-0.4 GeV +6 %); in CC-comb and WC-comb the 0.2-0.4 GeV bin has the same sign (+12 %, b10-weights). Both channels: data 5-10 % low above p\*_ℓ ≈ 1.6 GeV. MissM2 in e: +20 % below −3.5 and above 9 GeV². p_D_l: data 5-35 % low above 3.4 GeV. Source not known.
**Consequence for the window.** The yield test is hardly touched (the yield comes from the sidebands; moving the measured mis-shape into the window changes it by less than 100 events). The shape tests are: half of the window is fake D, and the rule has only its yield and its p\*_D slope as uncertainties. With the sideband ratio data / model put on the window's fake D
(noise subtracted), χ² rises by 4 / 6 (e, MissM2 / p_D_l) and 2 / 3 (μ) for 20 bins. The chance that at least one of the four tests fails, with comb + hadB perfect, is about 19 % instead of 4 % (estimate).
**Proposal (before the window is opened):** one uncertainty per shape test and channel, fully correlated over the bins: the fake D of the window × (data / model in the sidebands − 1), with zero total. The yield test and its limits stay as they are.
- **Option 1 (recommended): add it.** *For:* a known, measured effect that has nothing to do with comb + hadB, the thing we test; the failure risk goes back to about 6 % (4 % if the fake D were perfect). *Against:* the rule of v5-rule changes after the sidebands are seen (but not the window); a true mis-shape of comb + hadB that looks the same is partly hidden.
- **Option 2: keep the rule.** *For:* nothing changes. *Against:* after a failure we would have to argue with the fake D afterwards, which convinces nobody.
**Decision (user 2026-12-26, card "Add it, then open the window"): option 1. This is also the go-ahead for `--open window`, once, with the new term in the code.** The window had not been opened when this was decided.
**Implemented (2026-12-26).** `bbbar_v5.fakeD_shape`: in each shape test the BB̄ fake D of the window × (data / prediction of the sidebands − 1), in the bins of the window, the sideband prediction scaled to the data, the sum over the bins removed; one more fully correlated column of the covariance. It is measured from the sideband data
of the same run, blind it is zero. The yield test, σ_tot and the limits are unchanged. `_v5_bins.csv` has the new columns `fakeD_shape`, `sb_data`, `sb_prediction`, so the sideband histograms are no longer only in the PDF.
**Tests.** `test_v5_fakeD_shape` (synthetic): no yield, follows a distortion put into the fake D of the data, lowers the MissM2 χ² (39 → 25 for 2 × 20 bins), leaves the yield test unchanged, and a wrong MissM2 shape of comb + hadB still fails (p < 0.01). All 9 tests of `test_bbbar_v5.py` pass (`test_v5_main` found the now committed sidebands stage; it looks in its own folder now).
**Window:** run once and passed (v5-window-run). **Now in:** PART_B_PLAN.md, 11; NEXT_SESSION.md.

### v5-blind-run: blind run of the WC-tight check (CHECKED 2026-12-26)
**Context.** First run of the coded v5-rule on the real MC (analyst commit a209914, stage blind, no WC-tight data read: the data columns are empty, `opened` is empty). Tuning, `_bins` form and V4 file are those of the final model.
**Facts.**

  | | e | μ |
  |---|---|---|
  | Predicted window yield (of it comb + hadB) | 29326 (11395) | 17668 (6791) |
  | σ_tot, % of comb + hadB | 4.51 | 4.41 |
  | u × D / parameters / continuum / c | 2.50 / 0.82 / 2.18 / 1.06 | 2.50 / 0.85 / 0.57 / 1.06 |
  | p\*_D form / fake-D fit / data statistics / MC statistics | 1.56 / 1.14 / 1.50 / 1.27 | 1.88 / 1.37 / 1.96 / 1.35 |
  | Allowed window yield (2 σ_tot) | 28297 to 30354 (±3.5 %) | 17068 to 18267 (±3.4 %) |

- Sums, quadrature and limits recomputed from the files: they agree. All 80 shape bins are usable. σ_tot is a bit below the 5 % estimated in v5-rule.
- **D(WC-comb, WC-tight) = 2.7 %, not 4.2 %.** The 4.2 % was for the old WC-comb cut (`lgb_comb`, B2.9), as v5-rule says; the B7 cut brought WC-comb closer to the BDT-tight region, as it did for CC-comb and the SR (7.1 → 5.2 %). So u × D is 2.5 % instead of 3.9 %. This follows the agreed rule (D at the current cut).
- **The p\*_D form is larger than estimated** (1.6 / 1.9 against 0.6-1.1 %), the MC statistics too (1.3 against below 1 %).
- **Correction to v5-rule, item 1:** the continuum is not below 1 % of the window. That is only its true-D part (`bkg_continuum`). All continuum events, mostly with a fake D, are 8.7 % of the window in e and 6.6 % in μ. The code treats them correctly (θ_qq scales all of them); their error is the second largest
  term in e and was missing in the list of item 3.
- **Expectation written down before the data are opened:** the rule keeps θ_qq = 0 (the MC rate) with its prior width. The off-resonance data in WC-tight e have R = 1.25 ± 0.08 times the MC, and the tuning found θ_qq = +1.0 ± 0.2 (e) and +0.6 ± 0.4 (μ) in WC-comb. If WC-tight behaves the same, the e window moves by about
  one σ of the continuum term, 2.2 % of comb + hadB or 0.5 σ_tot. That is covered; the rule is not changed.
**Tool.** The error list on the first page of `_v5.pdf` was cut off at the right edge; fixed (two lines). The numbers are not affected, no rerun needed.
**Next.** `--open sidebands` after the experts' answer on the run 2 PID tables and the user's go-ahead. **Now in:** PART_B_PLAN.md, 11; NEXT_SESSION.md.

### v5-rule: how the WC-tight check is judged (AGREED and IMPLEMENTED 2026-12-26)
**Context.** The model is final (minimal). The ladder (2026-12-13) fixes V5 as: frozen tuning + u, window yield within 2 σ_tot, MissM2 and p_D_l projections p ≥ 0.01. It does not say how the fake D is normalized, which D enters, and what σ_tot contains. This has to be
settled before the WC-tight data are opened.
**Proposal.**
1. **Fake D from the WC-tight sidebands.** One yield and one p\*_D slope per channel, fitted to the D_M sideband data of WC-tight (97 % fake D); the window is not in this fit, so it stays a pure prediction. (V4 refits the same nuisances, but on window and sidebands.) Reason: fake D is more
   than half of the window (first nominal tuning: 16.0k of 29.2k in e, 9.5k of 17.5k in μ). At the MC rate the 7-8 % seen in WC-comb would be worth 10-11 % of comb + hadB, twice σ_tot. The continuum (its true-D part is below 1 % of the window; all of it 7-9 %, v5-blind-run) stays at its 5a measurement with its error.
2. **Transfer term u × D(WC-comb, WC-tight).** WC-comb is the nearest region of the tuning, as CC-comb is for the SR. D = 4.2 % (e + μ, window; e 4.5, μ 3.8; at `lgb_comb`), so 0.92 × 4.2 = 3.9 %. The script computes D again at the current cut from the loaded MC.
3. **σ_tot,** in percent of the predicted comb + hadB, per channel: u × D 3.9; parameters of the tuning about 1.1; c about 1.1 (M4.2: 1.06 to WC-tight); p\*_D form (mx against bins) 0.6-1.1; statistics of the data 1.5 (e), 1.9 (μ), of the fake-D fit about 1, of the MC below 1.
   Together about 5 % (estimate). **Passed: |data − prediction| ≤ 2 σ_tot in e and in μ,** i.e. within about 10 % of comb + hadB or 4 % of all window events. For comparison: V4 misses by 14-16 %.
4. **Shapes:** χ² of MissM2 and p_D_l in the window, e and μ (4 tests), with the full covariance: everything of 3 plus the MissM2 tail uncertainty already agreed for the SR (v3-wce-accept, B10: ± 5 % below −3.8 GeV², ± 8 % above 7.7 GeV² on comb + hadB). **Passed: p ≥ 0.01 each.**
   Reason: the known tail excess of WC-comb e is likely in WC-tight too, and it is covered in the SR. Estimate from the committed bins of WC-comb e (diagonal model band): p 0.0003 → 0.03 with it (monitor: 0.0011).
5. **Order:** a blind run first (MC only) prints D, σ_tot and the limits; then the sidebands are opened and the fake-D fit is checked; then the window, once. A failure goes back to B6 (ladder).
**Known limit of the test.** The window / sideband ratio of the fake D is taken from the MC. A wrong ratio by 1 % moves the window by 1.4 % of comb + hadB. In the fdwin study the joint fit pulled it to 0.92 ± 0.04 in WC-comb, but together with N₁ (v4-fdwin-run). If the test fails, look here first.
**Decision (user 2026-12-26, card): this rule.** Not chosen: the same without the tail uncertainty in 4 (stricter; the MissM2 test in e would probably fail for a reason we already know).
**Implemented (2026-12-26).** `scripts/tools/bbbar_v5.py`, driver `scripts/8_BBbkg_wc_tight_check.py --tuning <mx JSON>`; u is read from the V4 file of the same tag, the p\*_D form from the `_bins` tuning. `--open none` (default, no data), `--open sidebands` (window
candidates are dropped right after loading), `--open window` (refused without the sidebands stage of the same tuning; replaces `--unblind`). Details the rule left open, chosen here:
- The sideband fit uses the tuning's 3D binning (WC-comb edges) and estimator. The shape tests use the automatic binning of the WC-tight MC alone, since the data are blind.
- The continuum (θ_qq = 0 ± 1, 5a entries of WC-tight of 2026-12-25) and the tuning parameters move the fake-D fit too; this is propagated. fakeTracks stay at the MC rate, as in the trimmed tuning.
- The blind stage uses the fake-D values of WC-comb from the tuning (yield 1.07 / 1.08, slope 0.19 / 0.25) as expected values, so its limits are close to the final ones; the sidebands stage gives the final limits, before the window is opened.
- The statistical part of the limit uses the predicted, not the observed, window yield.
**Tests.** `scripts/tests/test_bbbar_v5.py` (8, synthetic): no data in the blind outputs, σ_tot = sum of its parts in quadrature, the fit finds other fake-D values, data drawn from the model pass, 25 % more window events fail without changing the fake D, linear propagation
against refits, tail sizes, order of the stages, US Letter PDFs, and the command itself with the committed files of the final tuning (blind and sidebands stages, only the loading replaced). 300 toys (scratch): the spread of data − prediction from statistics is 7.2 / 7.3 % against 7.2 / 7.1 % estimated, no bias. `test_wc_tight_check` and `test_old_tunings_refused` pass.
**Blind run:** checked 2026-12-26 (v5-blind-run). **Sidebands:** checked 2026-12-26 (v5-sidebands-run). **Added before the window was opened (user 2026-12-26, v5-sidebands-run):** item 4 also contains a fake-D shape uncertainty measured in the sidebands. **Window: PASSED 2026-12-26 (v5-window-run).**
**Now in:** PART_B_PLAN.md, 11; NEXT_SESSION.md.

### minimal: is the trimmed model minimal? (AGREED 2026-12-26: keep the 22 parameters)
**Context.** User 2026-12-26, on the card of trim-run: "I would take option A if you think this is already the minimal or simplest model and no way to make it simpler while keeping the physics sense", and record why the model is minimal and why the
kept parameters are necessary. So the acceptance of the three leftovers depends on this answer. The reasons parameter by parameter: `BBBAR_MODEL.md`, "Why these 22 parameters".
**Method.** On the fit of the trimmed model (`..._b7_pid2_trim_fdtilt`), from the committed files, no new fit: each remaining simplification is put in as an exact constraint on the HESSE covariance (quadratic; k_dds held at its limit).
ΔD = rise of the fit deviance (with priors), SR = shift of the comb + hadB yield (win e / win μ). In brackets the bins form. In the scans of the same fit s_gap = 0 costs 3.9, ε = 0 about 5, a = 0 about 8.5, so the estimate is good enough here.
The estimate for the trim was 4.5, the rerun gave 3.9. Values far from the fit (ΔD above about 50) are extrapolations: read them as "excluded".
**Rule (from trim).** A simplification is allowed if ΔD < 4 per parameter removed, the SR yield moves by less than 0.5 %, and it has a physics reason of its own.

  | Simplification | Removes | ΔD | SR e / μ (%) | Verdict |
  |---|---|---|---|---|
  | s_gap = 0 (phase space, as in the MC) | 1 | 4.0 (3.9) | −0.5 / −0.4 | no: 0 is only what our MC has; the recommended model is 1, which costs 10.5. The data lie between. |
  | N₁ = N₂ | 1 | 4.2 (10.4) | +1.4 / +2.0 (+2.5 / +3.6) | no: different decays, no reason to be equal, and it moves the SR |
  | ε = 0 (PYTHIA as it is) | 1 | 4.7 (2.7) | +0.5 / +0.1 (+0.3 / −0.1) | no: PYTHIA has no D\*\*, so 0 is known to be wrong; at the prior center 0.2 ΔD is 12.4 (17.6) |
  | a = 0 | 1 | 7.1 (10.9) | −1.0 / −1.3 (−1.6 / −1.5) | no |
  | pd_kt = 1 | 1 | 18 | −0.3 / −0.2 | no (0: 87) |
  | r_SL, N₂, N₁, pd_beta, k_dds, r_bg at their start values; r_bg = r_SL | 1 each | 68, 66, 82, 218, > 100, > 100; > 100 | up to 8.6 | no |
  | θ_qq e = μ per region | 2 | 17.3 (18.4) | +0.4 / +0.2 | no: separate measurements |
  | θ_qq μ = 0 | 2 | 3.5 (3.3) | 0.0 / 0.0 | no: it drops a known measurement error, not a free choice of ours |
  | fake-D yields CC = WC | 2 | 12.1 (9.4) | −0.4 / −0.6 | no (p = 0.002) |
  | fake-D tilts CC = WC | 2 | 58 (60) | +1.0 / +1.1 | no |
  | fake-D tilts CC-comb = 0 | 2 | 24 (21) | −1.1 / −1.0 | no |
  | fake-D yields e = μ per region | 2 | 2.2 (2.2) | 0.0 / 0.0 | the data allow it (p = 0.34), the physics speaks against it: see below |
  | **fake-D tilts e = μ per region** | 2 | 4.5 (4.7), WC alone 3.9 (4.2) | 0.0 / 0.0 | **the only one left:** the data just allow it (p = 0.10), and there is no physics reason against it |
  | yields and tilts e = μ | 4 | 6.4 (6.8) | 0.0 / 0.0 | allowed by the data (p = 0.17); see the two rows above |

**Result.**
- **The 10 physics parameters and the 4 continuum yields are minimal.** Each simplification makes the fit clearly worse, or moves the SR, or sets a value that we know to be wrong.
- **Fake-D yields, e and μ: keep separate.** The fake-D sample (fake D, any lepton) also holds misidentified leptons: among the true-D BB̄ candidates of the windows 5 % in e, but 14 % (CC-comb) and 9 % (WC-comb) in μ, up to 32 % below 0.9 GeV (script 6, `_pid2.csv`,
  `lgb_comb`; the committed tables have no such split for fake D itself, but its lepton side is alike). No other parameter covers an error of the misID rate or of the lepton-ID correction: a misID rate wrong by 20 % makes e and μ differ by 1-2 %, as large as the errors
  of the yields (1.3-1.8 %). The run 2 muon table is still in question.
- **Fake-D tilts, e and μ: could be shared (22 → 20).** The tilt describes the momentum of the random Kππ combination, which does not know the lepton; cut and BDT are the same for e and μ. But the slopes in WC-comb differ by 2.0σ (0.186 ± 0.023 against
  0.254 ± 0.027), with the same sign in every tuning since 2026-12-18 (1.6-2.0σ, not independent samples).
**Options (card 2026-12-26):** (a) keep the 22 and accept the three leftovers of trim-run (recommended): sharing the tilts changes neither the SR yield nor its uncertainty, puts a 2σ mismatch into WC-comb, where one V3 term is already at its limit, and needs new code and
a rerun of the whole chain; (b) share the two tilts first, then rerun.
**Decision (user 2026-12-26, card): (a), keep the 22 and accept the leftovers.** The trimmed model `..._b7_pid2_trim_fdtilt_mx` is the final BB̄ model of Part B, unless the experts' answer changes the run 2 PID tables (then 5a and the whole chain
again, with the same 22 parameters). Not chosen: share the fake-D tilts first. Next: B9.
**Now in:** `BBBAR_MODEL.md`, "Why these 22 parameters"; PART_B_PLAN.md, 10; NEXT_SESSION.md.

### trim-run: the rerun of the trimmed model, u = 0.92 (checked 2026-12-26)
**Context.** Analyst commit 90a41e7: the whole chain of the trimmed model (trim), tag `..._b7_pid2_trim_fdtilt`: joint tuning (mx, bins), CC-only and WC-only tunings, 5b, toys, scans, SR templates, V4. All complete, inputs right:
the seven parameters fixed at their centers in all four tunings, same binning, cut and PID tables as the full model. Toys 200 of 200 valid, scans 513 of 513 points valid. Toy merge rerun here with the 5b file. In brackets: the full model (b8-pid2-run, -chain, -v4).
**The trim works as intended.**

  | | Expected (trim) | Found |
  |---|---|---|
  | Fit deviance, joint mx | +4.5 | +3.9 for 7 parameters (1847.4 against 1843.5); bins form +3.5 |
  | SR comb + hadB | +0.4 % | +0.04 % win e (15246), −0.05 % win μ (6198) |
  | N₂ | about +1σ | 0.595 → 0.641 ± 0.036, +1.0σ |
  | Others | within 1σ | yes, but r_bg: 0.409 → 0.358 ± 0.031, −1.4σ (its link to ν_nonres at the limit is not in the quadratic estimate; this also explains part of the smaller SR change) |

- **Fits:** all four valid, usable, HESSE accurate. At a limit only k_dds in the joint fits (before k_dds, k_etapipi, ν_nonres), ε in CC-only, none in WC-only. CC-only pays +10.7 for the seven (p = 0.15; mostly ν_nonres and θ), WC-only +2.6.
- **5b and templates:** no ν_nonres NP, 22 parameter NPs (29); validation SR miss at most 1.2 % (limit 5 %). SR uncertainty without u × D: 1.61 / 2.26 % (1.64 / 2.26).
- **Toys, V1:** the SR yield pulls pass (+0.15 / +0.09 / +0.14 / +0.15, widths 1.05-1.09). **r_bg passes now** (−0.18 ± 0.07, was −0.69): the leftover accepted at b8-pid2-chain is gone. All parameters together are closer to
  no bias, but not free of it (Hotelling T² 60 for 21 parameters, was 260 for 26; k_dds at its limit and the known small estimator bias).
- **Scans, V2:** all 22 pass (before, r_bg failed).

**V4: fails as before and as expected.** r_SL 1.032 ± 0.015 (CC) against 1.194 ± 0.024 (WC), 5.7σ (6.0σ); N₁ 0.568 against 0.764, 3.1σ (3.2σ).

  | Direction | Δ (%) | u |
  |---|---|---|
  | CC → WC e | +15.6 (+17.5) | 0.94 (1.06) |
  | CC → WC μ | +14.2 (+16.5) | 1.00 (1.16) |
  | CC → WC e + μ | +15.1 (+17.1) | **0.92 ± 0.15** (1.05 ± 0.15) |
  | WC → CC e | −13.7 (−15.2) | 0.83 (0.92) |
  | WC → CC μ | −21.3 (−23.9) | 1.51 (1.69) |
  | WC → CC e + μ | −15.9 (−17.7) | 0.97 ± 0.16 (1.08 ± 0.20) |

- The errors in the files are usable now (HESSE of ε at its limit in CC-only 0.17, was 0.78): 6.1σ for CC → WC e + μ.
- **u = 0.92** by the rule of b7-cut-run (CC → WC, e + μ, at the cut in use): **transfer term 4.8 %** of the SR comb + hadB (5.5), target 5.1 % (5.7). The cut stays the best one. With fewer free parameters the two regions have less room to
  move apart. The change is within the error of u.
- First-order check: the CC-only / WC-only parameters move the SR comb + hadB by −1.0 / +4.1 % (win e) and +0.6 / +5.1 % (win μ), the size of the transfer term.

**Three results are just over their limits** (accepted, see below):
- **V2, CC-comb μ window:** deviance 235.5 over 192 bins (233.4), but p = 0.005 (0.04), limit 0.01. The data hardly changed; the difference is the statistics of 200 toys (1 toy above against 6 for the same number). The toy distributions of the
  three tunings at this cut agree (means 190.0, 188.6, 190.2): together 9 of 600 toys are above, p = 0.015; a χ² with 190 degrees of freedom gives 0.014. In both models the window is at p = 0.01-0.02. In the CC-only fit it is fine (212).
  Same cause as the CC-comb μ V3 terms: the CC / WC tension.
- **V1, norm_fakeD_WC-comb_mu:** pull mean +0.25 ± 0.07, limit 0.2 (−0.01 in the full model; −0.22 in toys-1217, accepted then). It is 0.5 % of the WC-comb μ fake-D yield and has no term in the SR.
- **V3, WC-comb μ window, MissM2 × p_D_l:** p 0.0096 (0.011), limit 0.01; χ² 187.8 over 145 bins (186.5).
- **V3, the rest:** 11 of 40 fail (10): that term and the known ten (6 nROE, I11; WC-comb e MissM2, B10 tail nuisance; 3 CC-comb μ terms accepted 2026-12-26, p 0.005, 0.0005, 0.006). Bins form 13 (11): also MissM2 in the CC-comb μ window (p 0.005).
**Proposal (card 2026-12-26):** accept the three as documented leftovers, or 400 more toys first (`10b --toys 600 --remerge`).
**Decision (user 2026-12-26):** accepted, on the condition that the model is minimal; confirmed on the card of `minimal`. The V1 pull is in `V1_ACCEPTED` (script 10) for this tag; toys merged again: V1 PASSED, V2 still prints FAILED for the CC-comb μ window (known, accepted; no list for V2 in the code).
**Then:** B9: the pass / fail check in script 8 (V5); WC-tight data stay closed until the experts' answer on the run 2 tables.
**Now in:** PART_B_PLAN.md, 9 and 10; BBBAR_FIT.md, 2.8; NEXT_SESSION.md.

### trim: seven parameters of the BBbar tuning fixed at their prior centers (AGREED and implemented 2026-12-26)
**Context.** Decision (user 2026-12-26, card): trim the model first, then B9, because WC-tight is looked at only once and trimming afterwards would change the model it tested. Not chosen: B9 with the current model. The rule is
model-size (few parameters, each with a physics reason). The tuning `kinematic-3d_CC+WC_run1+run2_nominal_b7_pid2_fdtilt_mx` has 29 free parameters: 15 of the BBbar model and the p\*_D form, 14 of the other components.
**Method.** From the committed files, no new fit: a parameter is fixed at its start value (the prior center), the others follow by the HESSE covariance (quadratic). ΔD = rise of the fit deviance (with priors); SR = change of the
SR comb + hadB yield (win e / win μ, linear 5b response). Scans confirm ΔD where they reach the start value (θ 1.1, r_s 1.2, k_d1 0.3, s_gap 3.4; ν_nonres about 2.0, more than the 1.4 of the covariance, since it sits at a limit).
**Fix** if ΔD < 4 for the parameter, the whole set is well below its number of parameters in units of 2σ, the SR yield moves by less than 0.5 % (a tenth of the transfer term), and the prior center has a reason of its own.

  | Parameter | Fitted | Fixed at | ΔD | SR e / μ (%) | Why it can go |
  |---|---|---|---|---|---|
  | k_d1 | 0.56 ± 0.96 | 0 | 0.3 | 0.0 / 0.0 | the data do not see it (σ_post / σ_prior 0.96) |
  | θ_fakeTracks e, μ | 0.07 ± 0.94, −0.45 ± 0.94 | 0 | 0.0, 0.2 | 0.0 / 0.0 | same (0.94) |
  | k_etapipi | 0.00 ± 0.20 (limit) | 0 | 0.0 | 0.0 / 0.0 | sits at its prior center |
  | θ | −0.11 ± 0.24 | −0.35 | 1.1 | −0.1 / −0.1 | N₂ takes its place in the fit |
  | r_s | 1.21 ± 0.20 | 1 | 1.2 | +0.2 / +0.1 | mostly prior (0.79) |
  | ν_nonres | 1.00 (limit) | 0 | 2.0 | +0.3 / +0.3 | mostly prior; 0 is the recommendation for the generic MC ("no room"); part of the r_bg toy bias comes from it (−0.69 in all toys, −0.41 with ν_nonres at its limit) |

- **All seven together:** ΔD about 4.5 for 7 parameters, SR +0.4 / +0.35 %, the others move by at most 1σ (N₂ +1.0σ); 29 → 22 free parameters (15 → 10 of the model with the p\*_D form). Only the four without effect: ΔD 0.6, SR 0.0 %.
- **What is lost:** one prior σ of a fixed parameter moves the SR yield, after the refit, by 0.02 (k_d1), 0.14 / 0.05 (fakeTracks e / μ), 0.12 (θ), 0.23 (r_s), 0.31 % (ν_nonres), and one posterior σ of k_etapipi by 0.11 %: 0.46 % in quadrature, against 5.5 % of u × D.
- Not chosen: fix only the four parameters without effect; keep all 29.

**Decision (user 2026-12-26): fix all seven at their prior centers,** and record why these can be fixed, why at the prior centers, and why the others cannot. The numbers below are from the same committed fit.

**1. Why these seven can be fixed.** All four conditions hold for each of them: (a) the control-region data do not measure it, or agree with its center; (b) the fit hardly gets worse; (c) the SR comb + hadB yield hardly
moves; (d) there is a center from outside the fit. "Data alone" = the fit error with the prior taken out (quadratic estimate).

  | Parameter | Prior | Data alone | Reason |
  |---|---|---|---|
  | k_d1 (D₁ → D\*π against Dππ) | 0 ± 1 | ± 3.4 | The D₁(2420) decays are measured (Belle 2023, LHCb, PDG). The factor changes the transfer between the regions by only 0.01 % (`BBBAR_MODEL.md` 6.8), so the fit returns the prior. |
  | θ_fakeTracks e, μ (BB̄ fakeTracks yield, 20 % per unit) | 0 ± 1 | ± 2.7, ± 2.8 | A small component without a feature of its own in the fit variables: the data know its yield to 55 %, the prior to 20 %. |
  | k_etapipi (D(\*)η against D(\*)ππ in the gap) | 0 ± 1 | ± 0.20 | The data do measure it, and find 0.00, its center. Fixing it changes nothing. 0 is also its lower limit, where errors and toys misbehave. |
  | θ (direct D± in D(\*)D̄(\*)K\*) | −0.35 ± 0.35 | ± 0.32 | The data alone would give +0.1, 0.9σ from the center. It acts almost like N₂, which takes its place in the fit (+0.6σ): the data see mostly the two together. |
  | r_s (D_s part of N₂) | 1.00 ± 0.25, ρ(N₂, r_s) = −0.6 | ± 0.43 | The data alone would give 0.76, below 1. The fitted 1.21 comes from the prior: N₂ is fitted 2.6σ low, and the correlation then asks for r_s = 1.39 ± 0.20. It is not a measurement of r_s. |
  | ν_nonres (non-resonant D(\*)πℓν in the gap) | 0, half-Gaussian σ 1, on [0, 1] | no usable error (at its limit) | The data only prefer 1 to 0 by ΔD 2.0 (1.4σ). It moves about 0.3 % of the B decays (per lepton flavor) from D(\*)η to D(\*)π, and the refit absorbs most of it. Sitting at its limit, it adds to the r_bg bias in the toys. |

**2. Why at the prior centers and not at the fitted values.**
- The center is outside knowledge: the measured D₁ ratios (`BBBAR_MODEL.md` 6.8), the pattern of the measured D(\*)D̄(\*)K modes (θ, 6.6), the fit to the measured D_s X and D X rates (r_s, 6.5), the generic-MC recommendation "no room" for
  non-resonant Dπ (ν_nonres, 6.11), the MC rate (fakeTracks, `BBBAR_FIT.md` 2.5), the recipe's split of the gap (k_etapipi, 6.11; a judgment, but the data agree).
- The fitted values are mostly noise, a limit, or the pull of another parameter (r_s). They also move from fit to fit: CC-only / WC-only give θ −0.02 / −0.50, r_s 0.85 / 1.09, k_d1 0.01 / 0.05 against 0.56 in the joint fit.
- Fixing at a fitted value would use the data to choose a number and then not count it: the fit would look better than it is, with a parameter hidden and its uncertainty lost. At the center the fit pays the ΔD openly.
- The centers do not depend on the region, the cut or the PID tables, so the CC-only and WC-only fits (V4) and a later rerun use the same numbers. Fitted values would have to be chosen again each time.

**3. Why the other 22 cannot be fixed.** Each fails one of the conditions: no center from outside, or the data measure it and it moves the SR yield, or its center is not our best knowledge. ΔD and SR (e / μ) are for fixing it alone at the start value.

  | Parameter | ΔD | SR (%) | Why it stays |
  |---|---|---|---|
  | N₁ (unmeasured single-charm hadronic decays) | 74 | −2.9 / −5.7 | No measurement, so no center. The largest unknown of the model; fitted 0.76 ± 0.03, not 1. |
  | N₂ (unmeasured b → cc̄s(d)) | 52 | +4.4 / +5.6 | The data measure it three times better than the prior and want 0.60, 2.6σ below the center. |
  | ε (isospin split of PYTHIA single charm) | 13 | −0.7 / −0.1 | Measured by the data (error 0.18 of the prior). |
  | a (multiplicity slope of PYTHIA) | 6.2 | −0.9 / −1.2 | No prior, no outside value. It shapes the D and lepton momenta of the largest classes. |
  | r_SL (B → D, D\*, D₁, D₂\* ℓν) | 64 | +2.3 / +1.7 | Measured by the data (0.22 of the prior), and the parameter of the CC / WC tension (V4): fixed, it would hide it. |
  | r_bg (broad D\*\* and gap ℓν) | 268 | −4.6 / −3.5 | Its prior is a factor 1.86; the data give 0.41 ± 0.04. |
  | k_dds (D against D\* in the gap) | 136 | +0.9 / +0.9 | The data exclude the center 0. It sits at its limit −2 (no D-type gap), but that limit is not an outside number to fix it at. |
  | s_gap (gap shape: 0 phase space, 1 resonant) | 3.6 (11 at 1) | −0.4 / −0.4 (+0.8 / +0.7 at 1) | The closest call. 0 is only the shape in our MC; the recommended model is 1. The data choose between them (0.36 ± 0.19, prior ± 1), so neither end can be taken as known. |
  | pd_kt, pd_beta (p\*_D form) | 69, 203 | – | No prior. Without them PYTHIA has too many soft D, and the fit gets much worse. |
  | four fake-D norms (region × channel) | – | – | No prior: they set the fake-D yield from the D_M sidebands, 2-4σ away from the MC (1.03-1.08 ± 0.02). |
  | four fake-D tilts | 6-88 | – | No prior: the fake-D p\*_D shape is wrong in the MC, most of all in WC-comb (66, 88). |
  | four θ_qq (continuum yields) | 20, 22 (e); 0.7, 2.5 (μ) | – | Each has its own off-resonance measurement with a known error. The e ones are far from the center. The μ ones could go, but the four are the same measurement and are treated alike. |

- One fake-D tilt for e and μ per region: not now (ΔD 4.5 for 2; new code; WC-comb e and μ differ by 1.9σ). k_pv stays off, so there is nothing to merge θ with.

**Implementation.** Settings key `fix` (`scripts/tools/bbbar_settings.json`; default of script 5's `--fix`), new tag `kinematic-3d_CC+WC_run1+run2_nominal_b7_pid2_trim_fdtilt`; the files of the full model stay. The single-region
fits take the same list. `--fix NAMES` replaces the list for one run and `--fix` without names frees all; both need a `--tag` of their own, so they cannot overwrite the nominal files. The JSON records the values (`config.fixed_values`). Consequences:
- N₂'s prior is now the one for r_s = 1: 0.93 ± 0.104 (0.13 × √(1 − 0.6²)). Included in the estimates above; the summary table shows the pull against this width.
- 5b makes no NP for ν_nonres (before: `bbbar_par_nu_nonres_<setup>`), like for the other six. With r_s fixed it also leaves out the correlation of r_s with the LHCb lines (M5.3) and prints a warning: it moves r_s by 0.09, below 0.1 % of the SR yield.
- Tests: `test_trim_fixed` (tuning, per-candidate weights, toy / scan objective, 5b, SR templates with the list), `test_b5_settings` extended; V4, two toys and a scan point run once with the list on synthetic samples.

**Expected from the rerun:** deviance +4.5, SR yield +0.4 %, N₂ up by about 1σ, all others within 1σ, V4 and u about as before. A clearly larger change would mean that the quadratic estimate was wrong: look again before B9.
**Next (analyst):** the joint tuning (mx and bins) and the CC-only and WC-only ones, then 5b, toys, scans, templates and V4 (commands in NEXT_SESSION.md). If the experts' answer brings new PID tables, one round covers both.
**Now in:** `BBBAR_MODEL.md`, "Parameters at a glance"; `BBBAR_FIT.md`, 2.8; PART_B_PLAN.md, 10; NEXT_SESSION.md.

### b8-pid2-v4: V4 with the new PID tables, u = 1.05, and the V3 leftovers (checked 2026-12-26)
**Context.** Analyst commit dbf8c3d: the CC-only and WC-only tunings and script 13 with the tag `..._b7_pid2_fdtilt`. The user saw V3 and V4 FAILED in the terminal. In brackets: the old tables (b7-cut-run).
**Tunings: fine.** Valid, usable, HESSE accurate, new lepton tables used. Goodness of fit / bins: CC 863 / 830 (887), WC 870 / 831 (877). Limits as before: ν_nonres in both, ε in CC, k_etapipi in WC. The tension is
unchanged: r_SL 1.014 ± 0.017 (CC) against 1.190 ± 0.024 (WC), 6.0σ (6.1σ); N1 0.570 ± 0.043 against 0.773 ± 0.046, 3.2σ (3.5σ).
**V4: fails in all four channels, as before and as expected.** Its criterion (|Δ| ≤ 2σ) was not changed when the user decided (2026-12-21, b6-dplus-run) to carry the non-closure as u × D, so the script goes on printing FAILED.

  | Direction | Δ (%) | u |
  |---|---|---|
  | CC → WC e | +17.5 (+18.4) | 1.06 (1.11) |
  | CC → WC μ | +16.5 (+17.7) | 1.16 (1.24) |
  | CC → WC e + μ | +17.1 (+18.2) | **1.045 ± 0.145** (1.106 ± 0.148) |
  | WC → CC e | −15.2 (−14.4) | 0.92 (0.87) |
  | WC → CC μ | −23.9 (−23.2) | 1.69 (1.62) |
  | WC → CC e + μ | −17.7 (−17.0) | 1.08 ± 0.20 (1.04 ± 0.19) |

- **The errors of CC → WC in the files are wrong** (σ_Δ 5.6 / 8.2 %, u ± 0.40; μ looks like a 2.0σ failure). Cause: ε sits exactly at its limit −0.138 in the CC-only fit and HESSE gives it an error of 0.78 (0.12 with the old
  tables), four times its prior width 0.2: the bounded transform of Minuit distorts errors at a limit (`BBBAR_FIT.md`, on HESSE near a limit). Recomputed here from the split table with the ε row of the b7 fit: σ_Δ 2.3 / 2.8 / 2.4 % (e / μ / e + μ), i.e. 7.5σ / 5.9σ / 7.2σ
  (7.7 / 6.3 / 7.5). Central values, u itself and the joint tuning (ε not at a limit) are not affected. The BBbar error band in the CC-only V3 is too wide for the same reason. Not fixed in the code.
- **u:** by the rule of b7-cut-run (CC → WC, e + μ, measured at the cut in use) u = 1.05 replaces 1.11. **Transfer term 5.5 %** of the SR comb + hadB (5.8), target 5.7 % (6.0); D(CC-comb, SR) 5.24 % from the B7 scan (old PID
  weights; D(CC-comb, WC-comb) moved by less than 0.2 points with the new ones). The cut stays the best one. The change is far below the error of u.
- First-order check: with the 5b response the CC-only / WC-only parameters move the SR comb + hadB by −0.1 / +3.9 % (win e) and +1.3 / +4.6 % (win μ); 5.5 % covers this.
**V3.** Single-region fits: only nROE fails (CC 4 of 20, WC 2 of 20). Joint tuning (b8-pid2-run): 10 of 40 fail:
- 6 × nROE: known (I11). WC-comb e window MissM2 (p 0.001): too narrow tails, same as v3-wce-accept, covered by the MissM2 tail nuisance at B10.
- **3 CC-comb μ terms, not yet accepted for this tuning:** MissM2 in the window (p 0.008; 0.0005 with the old tables), MissM2 × p_D_l in the window (7e-4; 1e-5) and sidebands (0.006; 0.002). The largest pull is at the D(\*)ℓν peak
  (MissM2 −0.2 to 0.8 GeV²): data / model 0.945, −3.6σ; e has 0.965, −1.8σ. Cause as in b7-joint-run: the joint r_SL 1.09 is the compromise between CC (1.01) and WC (1.19). In the CC-only fit the window MissM2 term passes also with
  statistical errors only (χ² 32.8 / 20). So this is the V4 tension seen in another variable. For the SR: the tuning weights act there on comb + hadB only, D(\*)ℓν has its own templates, and the comb + hadB yield has the transfer term.
**Decision (user 2026-12-26, card):** the three CC-comb μ terms are accepted as documented V3 leftovers of this tuning (not excused in the code: the V3 files still list them as failed). Not chosen: go back to the
model to remove the CC / WC tension. **B8 is complete.**
**Now in:** PART_B_PLAN.md, 9 and 10; NEXT_SESSION.md.

### b8-pid2-chain: 5b, SR templates, toys and scans with the new PID tables (checked 2026-12-25)
**Context.** Analyst commit 96b031d: 5b `--validate 3`, 10b, 11 and 7 on `kinematic-3d_CC+WC_run1+run2_nominal_b7_pid2_fdtilt` (b8-pid2-run). All four complete, inputs right (7 reads the new mx, bins and
5b files; same c source model as before). Toys: 200 of 200 valid; scans: 648 of 648 points valid, reference = tuning deviance. Toy merge rerun here with the 5b file (`--nps`). In brackets: the b7 chain (old tables).
- **V2, deviance per term: passes, 8 of 8.** CC-comb μ window 233.4 against toys 190.0 ± 21.5, 8 of 200 toys above, p = 0.04 (was 259.4, p < 0.005). Lowest: WC-comb e window p = 0.03, CC-comb e window 0.035.
  Not a criterion: all terms together 1784 against 1654 ± 58, 4 of 200 toys above (was 0).
- **V1, SR yield pulls: pass** in all 4 terms: means +0.14 / +0.03 / +0.12 / +0.09 (win e, sb e, win μ, sb μ; errors 0.07), widths 0.93-0.99.
- **V1, parameters:** all pass but r_bg: mean −0.69 ± 0.07 (−0.50), width 0.96. Same reason as before: with ν_nonres and k_dds both at their limits 0.00 ± 0.15 (39 toys), the others −0.85 ± 0.07; no single limit explains it, so
  v1-limit-each does not excuse it. Reported (at a limit): ν_nonres, k_dds, k_etapipi.
- **V2, scans:** 26 of 29 pass; k_etapipi and ν_nonres are reported (at a limit). r_bg fails the width on the low side only, 1.22 × HESSE (1.23; at most 1.2), where ν_nonres leaves its limit.
- **What r_bg does to the SR:** 1σ of r_bg is 0.23 % of the SR comb + hadB yield (linear, 5b), so the toy bias is 0.16 %, against 1.6-2.3 % of 5b + p\*_D form and 5.8 % of u × D.
- **5b:** validation SR miss 1.6 / 1.0 / 1.2 % (limit 5 %); ν_nonres check 0.11σ; kept fraction 0.978.
- **SR yields** (comb + hadB, data luminosity): 15240 win e (+0.9 %), 6201 win μ (−0.5 %). The parameters give −0.6 / −1.0 % (mostly r_SL), the rest comes from the new PID weights of the MC.
- **SR uncertainty** (%): 5b 1.54 / 2.01, p\*_D form 0.55 / 1.04, together 1.64 / 2.26 (win e / μ; 1.64 / 2.25), without u × D.
**V3** was checked with the tuning (b8-pid2-run): 30 of 40; not yet accepted by the user for this tuning: the CC-comb μ MissM2 and MissM2 × p_D_l terms.
**Decision (user 2026-12-25, card):** r_bg is accepted as a leftover for this tuning, for the V1 pull and the V2 scan width: reported, not judged. Not chosen: hold ν_nonres and k_dds fixed at their limits and make the
tuning chain again. Implemented for V1 in `V1_ACCEPTED` (`scripts/10_BBbkg_toys.py`, this tuning only) and merged again here: **V1 PASSED**. Script 11 has no such list, so its JSON still says failed for r_bg; this entry is the
record that **V2 counts as passed**.
**Proposed next (analyst):** V4 with the new tables, i.e. the CC-only and WC-only tunings and script 13, because u = 1.11 (b7-cut-run) was measured with the old ones and u × D is the largest uncertainty. For B9: WC-tight is
looked at once, so unblind it only when the experts have answered on the run 2 two-photon tables (pid-tables-run); new tables would mean a new tuning.
**Now in:** PART_B_PLAN.md, 10; NEXT_SESSION.md.

### b8-pid2-run: the joint tuning with the new PID tables (checked 2026-12-25)
**Context.** Analyst commit 46f27d1: 5a (all four regions), the joint tuning (tag `..._nominal_b7_pid2_fdtilt`, mx and bins) and script 6 (tag
`CC+WC_e+mu_run1+run2_pid2`), all with the tables of pid-tables-run and pid-pi-bins. In brackets: the b7 tuning (old tables).
**Fit: fine.** Both forms valid and usable, HESSE accurate, closures passed, same cut, priors equal to the new 5a file. Fit deviance (mx) 1843.5 (1882.4); without the
priors 1807.5 (1843.3) over 1661 bins. At their limits as before: k_dds, k_etapipi, ν_nonres.
- **Priors (5a):** all shifts small (n of WC-comb e 0.247 → 0.262, the largest in the control regions; SR and WC-tight, before of 2026-12-04, by at most 0.017).
- **Parameters** (mx): r_SL 1.113 → 1.088 ± 0.011, the only clear change; N1 0.755 → 0.762, N2 0.594 → 0.595, θ −0.06 → −0.11, s_gap 0.47 → 0.36 (0.6σ), θ_qq CC-comb μ −0.82 → −0.32
  (1.4σ), fake-D norms +0.9 to +1.7 %. The difference of the two p\*_D forms is unchanged (at most 0.3 % per term).
- **V3:** 30 of 40 (29) in mx, 29 (29) in bins. The μ projections improve: MissM2 of the CC-comb μ window p 0.0005 → 0.008 (bins form 0.001 → 0.039, passes), its MissM2 × p_D_l
  1e-5 → 7e-4, WC-comb μ window 2D passes. Slightly worse: WC-comb e window, MissM2 p 0.009 → 0.001; in the bins form also its p_D_l (0.005) and 2D (0.004) fail. nROE fails in the same six terms.
- **Deviance per term** against the 200 toys of the b7 tuning (new toys decide): CC-comb μ window 233.4 (259.4), 2 toys above, so it is at the limit p = 0.01; WC-comb e window 265.2 (255.4), 5 toys above; the
  others are not critical. The sum fails as before.
**The mu-dip, by the reading fixed in mu-dip:** half-way. Data / fitted model, all terms of a channel together (mx; the bins form agrees within 0.002):

| p\*_ℓ (GeV) | 0.2-0.4 | 0.4-0.6 | 0.6-0.9 | 0.9-1.3 | 1.3-1.7 | 1.7-2.1 | > 2.1 |
|---|---|---|---|---|---|---|---|
| μ, new | – | 1.003 ± 0.020 | **0.962 ± 0.008** | 1.016 ± 0.007 | 1.000 ± 0.006 | 0.988 ± 0.009 | 0.923 ± 0.031 |
| μ, b7 | – | 1.024 | 0.943 | 1.018 | 1.005 | 0.992 | 0.935 |
| e, new | 1.073 ± 0.010 | 0.964 ± 0.007 | 0.985 ± 0.007 | 1.013 ± 0.006 | 1.008 ± 0.006 | 0.993 ± 0.008 | 1.020 ± 0.027 |

- Criterion 1 (agrees with 1 within 2σ): **no**, −4.6σ (was −7σ). Criterion 2 (no other μ bin moves away by more than 2σ): yes. Criterion 3 (deviance at most 240): yes.
- **Per run, before the tuning** (script 6, `comb`, all terms, each channel normalized at 0.9-2.1 GeV): (data / MC of μ) / (data / MC of e) at 0.6-0.9 GeV is 0.979 ± 0.009 in run 1 (0.929) and
  1.015 ± 0.015 in run 2 (1.017), together 0.988 ± 0.008. So the regenerated run 1 table removed most of the μ-only dip, and the two runs now agree within about 2σ.
- What is left after the tuning is partly common to e and μ: μ / e there is 0.977 ± 0.011. The model's p\*_ℓ shape is off by a similar size in e (7 % at 0.2-0.4, −4 % at 0.4-0.6 GeV; also in b7).
**Does the radiative-table test (`--mu-eff-table Radmumu`) still help?** Estimated from the committed tables (toy: isotropic leptons, boost, lab p > 0.6 GeV; no fit). Mean weight of true
muons at p\*_ℓ 0.6-0.9 GeV, radiative / nominal: 1.002 in run 1, 0.922 in run 2. So the test changes run 2 only: its μ / e ratio would go from 1.015 to about 1.08 ± 0.016, i.e. wrong by 5σ, while run 1,
where the rest of the dip is, stays. The common factor would rise to about 0.98 for the wrong reason. This also supports the run 2 two-photon table as it is (open question of pid-tables-run).
**Decision (user 2026-12-25, card):** skip that test and go on with B8 (5b, 10b, 11, then 7) with this tuning (not chosen: one more joint tuning with the radiative table first). The V2 deviance of the CC-comb μ window is judged by the new toys.
**Now in:** PART_B_PLAN.md, 10; NEXT_SESSION.md.

### b8-toys-scans-run: V1 toys and V2 scans at the new cut (checked 2026-12-23)
**Context.** B8 runs of the analyst (commit 44f58bb): 10b (200 toys, all valid) and 11 (650 points, all valid, reference = tuning deviance). Toy merge rerun here with
the 5b file, which the KEKCC merge does not read, so that the SR yield pulls are judged. In brackets: the old cut.
- **V1, SR yield pulls: pass** in all 4 terms: means −0.05 / −0.15 / −0.06 / −0.01 (win e, sb e, win μ, sb μ; errors 0.08), widths 1.06-1.10.
- **V1, parameters:** all pass but r_bg: mean −0.50 ± 0.07 (−0.40), width 1.00. Reported (at a limit): ν_nonres, k_dds, k_etapipi. v1-limit-each does not
  excuse r_bg, since no single limit explains it: with ν_nonres at its limit −0.20 ± 0.11 (89 toys), with k_dds −0.28 ± 0.10 (115). With both at their limits
  +0.04 ± 0.15 (50 toys), the others −0.68 ± 0.07 (4.4σ apart).
- **V2, scans:** 26 of 29 pass; k_etapipi and ν_nonres are reported (at a limit). r_bg fails the width on the low side only: 1.23 × HESSE (at most
  1.2). There ν_nonres leaves its limit 1, which HESSE does not see. 5b does include it: r_bg σ 0.063 there against 0.036 in the fit.
- **V2, deviance per term:** 7 of 8 pass (p 0.07-0.78). **CC-comb win μ fails:** 259.4, toys 190.2 ± 19.3, largest of the 200 toys 240.5 (old cut: 234.3, p = 0.01, just
  passing). Cause: mu-dip.
**Open (to the user):** mu-dip first; then whether r_bg is accepted as a leftover, for the tuning that B8 ends with.

### b8-5b-sr-run: 5b and the SR templates at the new cut (checked 2026-12-23)
**Context.** B8 runs of the analyst (commit 275963b): 5b `--validate 3` and 7 on `kinematic-3d_CC+WC_run1+run2_nominal_b7_fdtilt`. 10b and 11 failed in
their loading job (chunk-load). In brackets: the old cut (tilt-chain-1219).
- **Inputs.** 5b reads the new mx tuning, linearized at the tuned values; 7 reads the new mx, bins and 5b files. 59 NPs as before; kept fraction 0.977 (0.977).
- **5b validation.** SR miss, linear against full refit: 1.6 / 1.0 / 1.4 % (1.0 / 0.8 / 0.5; the three sources with the largest refit, not the same as
  before); parameters within 4 % of the linear shift (2 %). ν_nonres check: 0.10σ (0.15σ). The linear propagation holds.
- **SR yields** (templates of 7, comb + hadB; the MC is the same, only the weights changed): 15104 win e, 6232 win μ (data luminosity), i.e. +1.4 % and +1.0 %;
  sidebands +1.7 % and +0.7 %. By parameter (linear, 5b response, win e): θ +1.7, ε +0.8, N2 +0.7, a +0.6, r_SL −1.0, r_s −0.9, r_bg −0.3; the sum, +1.33 %,
  agrees with the templates. This is within the 5b uncertainty.
- **Correction.** b7-joint-run first gave +0.2 % from the decay-mode tables. That estimate leaves out the weight of the other B in comb and the momentum
  dependence (a, s_gap), so it is only a rough guide. Its −3.1 % / +9.0 % for the CC-only and WC-only tunings is as rough: the 5b response gives 0.0 / +3.4 %
  (win e) and +1.6 / +4.0 % (win μ), itself linear over large shifts.
- **SR uncertainty** (comb + hadB yield, %, quadrature):

  | | c | parameters | ν_nonres | 5b total | p\*_D form | all |
  |---|---|---|---|---|---|---|
  | win e | 1.08 (1.18) | 1.10 (1.03) | 0.09 (0.03) | 1.55 (1.57) | 0.55 (0.72) | 1.64 (1.72) |
  | win μ | 1.60 (1.67) | 1.20 (1.15) | 0.08 (0.01) | 2.01 (2.03) | 1.01 (1.42) | 2.24 (2.47) |
  | sb e | 1.06 (1.21) | 1.24 (1.13) | 0.08 (0.02) | 1.64 (1.66) | 0.91 (1.56) | 1.87 (2.27) |
  | sb μ | 1.92 (2.02) | 1.47 (1.37) | 0.10 (0.03) | 2.42 (2.44) | 1.38 (1.97) | 2.79 (3.13) |

  The transfer term u × D (5.8 %, b7-cut-run) comes on top and dominates.
- **k_dds** is at its limit but propagated as free: σ 0.30 in 5b, about 0.1 % of the SR yield.
**Next.** 10b and 11 (V1, V2). **Now in:** PART_B_PLAN.md, 10; NEXT_SESSION.md.

### chunk-load: the loading job reads the raw trees in chunks (IMPLEMENTED 2026-12-23)
**Context.** At the new cut (b7-cut) CC-comb is read from the raw `B0_<ch>` trees, so the loading job of 10b and 11 needs more memory than the 19.4 GB of
probe-1214. The analyst's runs failed with the default 8 slots (32 GB; reason in the job's log not seen here, memory assumed), and `--prepare-slots 16`
(recommended here) was refused by LSF: "Too many tasks requested". KEKCC's
[queue list](https://kekcc.kek.jp/service/kekcc/support/en/12/) (read 2026-12-23) gives at most 12 slots per job on s, l and h, i.e. 48 GB.
**Change.** `bbbar_io._load_selected`: raw trees are read 500,000 entries at a time (`CHUNK_ENTRIES`), BDT and cut run per chunk, only passing candidates
are kept, and the BCS runs once on all of them. Used when no open sample is asked for (`open_sample=False`: the loading job of 10b and 11, and
`load_tuning_samples` elsewhere). The tuning, 5a and 5b need the open sample for the binning and load as before.
**Checks.** `test_chunked_loading` (ROOT files, the real BDT, events split between chunks and files; data and MC, CC-comb and WC-comb): the same candidates
in the same order, all columns equal. Memory on a synthetic file of 1.5 million candidates with 132 branches: 6.2 GB before, 2.7 GB now; before it grew
with the sample, now it is set by the chunk size. The three tests of `test_bbbar_b2luigi.py` pass. The default stays 8 slots; the job's log prints its peak memory.
**Now in:** the docstrings of 10b and 11; NEXT_SESSION.md.

### b7-joint-run: the joint tuning at the new cut (checked 2026-12-23)
**Context.** The last run of b7-cut: `5_BBbkg_tuning.py` with the settings (mx and bins), analyst commit 80a9119.
**Checks.** New cut, new priors, binning edges as before; both forms valid and usable, HESSE accurate, closures passed. Deviance / bins (mx)
1843 / 1661 (was 1868); bins form 1821 (was 1819).
- **Parameters** (mx, old → new cut): N1 0.758 → 0.755 ± 0.028, N2 0.583 → 0.594 ± 0.046, r_SL 1.144 → 1.113 ± 0.011, r_bg 0.450 → 0.398 ± 0.036, ε 0.16 →
  0.07 ± 0.04, θ −0.38 → −0.06 ± 0.24. The CC-only and WC-only values stay on both sides (N1 0.55 / 0.77, r_SL 1.03 / 1.21).
- **Prior pulls:** θ_qq CC e +1.9 (was +3.1: the new prior is wider), r_SL +2.3 (was +2.9), N2 −2.6 (−2.7), k_dds −2.0 (was −1.8). At a limit: ν_nonres,
  k_etapipi (as before) and now k_dds (−1.999: no D-type gap lines). k_dds changes all regions almost alike (`BBBAR_MODEL.md`, 6.15).
- **SR prediction:** corrected in b8-5b-sr-run. The +0.2 % given here first (decay-mode tables) was too small; the templates give +1.0 to +1.7 %.
- **p\*_D form:** mx and bins differ by ≤ 0.29 % per control-region term (was ≤ 0.22 %).
- **V3:** 29 of 40 pass (31 at the old cut), the same 11 failures in both forms. As before: nROE (6), MissM2 WC win e. New: MissM2
  CC win μ (p 5e-4), MissM2 × p_D_l CC win μ (1e-5), CC sb μ (2e-3), WC win μ (5e-3). Passing now: MissM2 × p_D_l WC win e, WC sb e.
**Where the CC-comb μ misfit comes from.** (1) At the D(\*)ℓν peak (MissM2 −0.2 to 0.8 GeV²) the model is 6 % too high in μ (−3.6σ) and 4-6 % in e (about
−2σ in each of two bins): D(\*)ℓν is about half of these bins and the joint r_SL of 1.11 is the compromise with WC-comb; the CC-only fit (1.03) has −1.8σ
there. (2) At MissM2 < −3 GeV² and p_D_l > 3.8 GeV the data are 5-10 % above the model, in the CC-only fit too; few events.
**Quick check: does D(\*)ℓν hold the CC-comb r_SL near 1?** Linear template fit in p\*_ℓ × p\*_D at the old cut, with the committed V4 bins and pair-truth
tables (comb with a primary lepton, other comb + hadB, D(\*)ℓν scaled separately; first look, other parameters held). CC-comb alone, relative to the
CC-only tuning: primary-lepton comb 1.01 ± 0.03, D(\*)ℓν 1.03 ± 0.04. So the comb leptons themselves want a value near 1.0; WC-comb wants 1.22 ± 0.01
on the same scale. A separate scale for D(\*)ℓν would not close the V4 gap, and in the joint fit it would absorb the tension by going to
0.84: **not proposed**.
**Next.** B7 is done; B8 at the new cut: 5b, V1 toys, V2 scans, SR templates. To watch: the CC-comb μ shape in MissM2 × p_D_l (the SR fit variables), k_dds.
**Now in:** PART_B_PLAN.md, 9 and 10; NEXT_SESSION.md.

### b7-cut-run: 5a, the single-region tunings and V4 at the new cut (checked 2026-12-23; cut kept with u = 1.11, AGREED, user 2026-12-23)
**Context.** Analyst commit a61ceda ran the commands of b7-cut. The question set there: does u stay near 0.96 ± 0.14?
**Missing.** The commit names the joint tuning (`5_BBbkg_tuning.py`), but none of its `CC+WC ... b7_fdtilt` files are in it: the
server went down during that run (user 2026-12-23), and only it is rerun. Everything below is from the other runs, which do not read it
(checked: the single-region tunings read the ntuples, the settings and the 5a priors; V4 reads the two single-region tunings).
**Checks.** All files carry the new cut; the tunings use the new priors; binning edges as before; both fits valid, HESSE accurate,
closures passed; goodness of fit (deviance / bins) CC 887 / 830 (was 854), WC 877 / 831 (was 930). Limits: ν_nonres in both (as before),
k_etapipi in WC (as before), ε in CC (new, flagged at limit).
- **Continuum priors** (R = data / MC, off-resonance): CC e 1.09 → 1.12, CC μ 0.91 → 0.87, WC e 1.10 → 1.25, WC μ 1.04 → 1.22; widths
  n 0.09-0.10 → 0.12-0.25. The WC continuum MC is too low at the new cut; it is about 9 % (e) and 5 % (μ) of the WC-comb window.
- **V3:** CC 6 of 20 fail (was 4; new: MissM2 × p_D_l in μ, window p = 8e-4 and sidebands 5e-3, mostly few-event bins at
  p_D_l > 3.8 GeV), WC 3 of 20 (was 4). The others are nROE, as before.
**V4** (Δ in % of the predicted comb + hadB; u over all classes; D(CC-comb, WC-comb) 16.3 → 16.4 %):

  | Direction | Δ old cut | Δ new cut | u old cut | u new cut |
  |---|---|---|---|---|
  | CC → WC e | +15.7 | +18.4 | 0.97 ± 0.14 | 1.11 ± 0.14 |
  | CC → WC μ | +15.5 | +17.7 | 1.07 ± 0.19 | 1.24 ± 0.20 |
  | CC → WC e + μ | +15.7 | +18.2 | 0.96 ± 0.14 | **1.11 ± 0.15** |
  | WC → CC e | −13.3 | −14.5 | 0.82 ± 0.17 | 0.87 ± 0.17 |
  | WC → CC μ | −21.0 | −23.2 | 1.45 ± 0.30 | 1.62 ± 0.30 |
  | WC → CC e + μ | −15.4 | −17.0 | 0.95 ± 0.19 | 1.04 ± 0.19 |

- All four fail, as at the old cut. u moved by one error (0.145 against 0.143), just past the edge of the test. The two cuts share many
  events, so the shift is more significant than that comparison says: u is not a constant of the model.
- **Why.** The r_SL tension grows (CC 1.034 ± 0.017, WC 1.214 ± 0.024: 6.1σ, was 4.7σ); that of N1 falls (0.550 ± 0.043 against 0.770 ± 0.046:
  3.5σ, was 4.3σ). A guess that the D(\*)ℓν modes in CC-comb, which r_SL scales too, hold its r_SL near 1 was tested and is not supported
  (b7-joint-run).
**What it means for the target** (scan σ_B/B and D; u of the same cut, same rule: e + μ, CC → WC):

  | Cut | u | u × D | target | e / μ |
  |---|---|---|---|---|
  | `lgb_comb` | 0.96 | 6.79 | 7.00 | 6.73 / 8.29 |
  | B7 cut, u as planned | 0.96 | 5.03 | 5.31 | 4.47 / 7.67 |
  | **B7 cut, u measured there** | 1.11 | 5.80 | **6.04** | 5.07 / 8.76 |

  So 1.0 of the expected 1.7 points of gain stays; all of it is in e, μ gets 0.5 points worse. First-order check (decay-mode tables):
  the CC-only and WC-only tunings predict −3.0 and +9.3 % for the SR comb + hadB relative to the old joint tuning (−3.7 and +10.6 % at
  the old cut): half the spread 7.2 → 6.1 %, the same relative gain (15 %) as u × D (6.8 → 5.8 %).
**Raised.** Dτν + D\*τν are 1.1 % of the CC-comb windows (0.6 % at the old cut): the tuning now depends a little more on the assumed R(D(\*)).
**Options for the user** (card 2026-12-23). (a) Keep the cut and take u = 1.11 (recommended: still the smaller target, supported by the
first-order check). (b) First compute the change of SR / CC-comb between the CC-only and WC-only tunings on the SR MC (a small new script).
(c) Back to `lgb_comb`. **Decision** (user 2026-12-23, card): (a). The transfer term is
1.11 × D(CC-comb, SR) = 5.8 % of the SR comb + hadB (e + μ). The default `--u` of script 9 stays 0.96, the value the scan was ranked with;
with 1.11 the same cut is best. **Now in:** PART_B_PLAN.md, 9.

### b7-cut: the new control-region cut (AGREED, user 2026-12-22; code IMPLEMENTED 2026-12-22; reruns: b7-cut-run)
**Context.** The scan (b7-scan-run) puts the smallest target, 5.31 % against 7.00 % at `lgb_comb`, at `combinatorial_prob`
> 0.4 and `sig_prob` > 0.05. **Decision** (user 2026-12-22, card, option a): take it, then rerun 5a, the tunings and V4 at the
new cut before any toys. The full cut, for CC-comb and WC-comb alike (I9), as the scan wrote it:
`fakeD_prob<0.15 and continuum_prob<0.5 and combinatorial_prob>0.4 and sig_prob>0.05 and not (sig_prob>0.52 and
fakeD_prob<0.13 and continuum_prob<0.11)`. **Reason.** Stable against u and the way the two parts are combined; a finer
scan would gain less than the error of u; V4 at the new cut checks with data that u × D holds.
**Done.** `scripts/tools/bbbar_settings.json`: `comb_cut` = this string, `tag` = `kinematic-3d_CC+WC_run1+run2_nominal_b7_fdtilt`
(the files of the old cut stay). 5a, 5, 5b and 10-14 follow it: 5 refuses a
continuum prior, 5b and 10-14 a tuning, made at another cut.
**Two places still assumed `lgb_comb` (fixed).**
- *V4's D.* Script 13 read D(CC-comb, WC-comb) for u = |Δ| / D from `csv_output/bbbar_composition_distances.csv`, which is at
  `lgb_comb`; u at the new cut would have been wrong. It now computes D from the loaded MC (`bbbar_v4.sample_distances`: the
  b7-transfer code, equal to the step B2 definition to 1e-12) and writes the table with its MC error to the JSON;
  `--distances` still takes a CSV.
- *SR-blind.* The automatic binning takes its edges from a region's BCS candidates without a BDT cut, data included. For
  CC-comb these came from the `*_comb` trees, preselected with `lgb_comb`, so they were the selected candidates. At another
  cut CC-comb is read from the raw `B0_<ch>` trees, and the same line would have used CC data with the SR in them. Now the
  reference sample of CC-comb is the selected sample at any cut, as before. That path had never run on data.
**Raised; left as it is (AGREED, user 2026-12-22).** The WC-comb reference sample is all WC candidates, with the WC-tight data (blind until B9) in it, since
the first tuning. They only set bin edges (the lowest p\*_ℓ edge of the fit; the ranges of the V3 monitor); no WC-tight
distribution is shown or written.
**Tests.** `test_b5_settings` (now: the committed cut is a cut of the scan CSV; back to `lgb_comb` with `comb_cut` null),
`test_cc_comb_open_sample` (new), `test_bbbar_v4.py` (D from the samples against the B2 definition, u with it).
Two tests had `lgb_comb` as a hidden default and failed at the new cut (the prior check in `test_bbbar_fit.py`, the driver check
in `test_bbbar_pairs.py`); they now set the cut themselves and also check that priors and tunings of the old cut are refused. All
85 tests of the six files that use the changed modules pass (tuning, v4, b2luigi, fit, pairs, diagnostics; 2026-12-22); the
other five files do not use them and were not rerun.
**Still at `lgb_comb`, on purpose:** the decay-mode tables and composition tables of step B2 and `6_BBbkg_diagnostics.py`; to
redo at the new cut only if a later step needs them. **Back to the old cut:** `comb_cut` null, the old tag, and
`BBbkg_weights/continuum_priors.json` from git. **Now in:** PART_B_PLAN.md, 9; BBBAR_FIT.md, 2.1, 2.7, 6.4;
BBBAR_MODEL.md, 2.2 and 2.3; README.md.

### b7-scan-run: the B7 cut scan with u × D (checked 2026-12-22; the cut: b7-cut)
**Context.** Analyst commit c3bdeec ran script 9 twice (tags `b7_comb-sig`: `combinatorial_prob` 0.2-0.6 × `sig_prob` none,
0.05-0.3; `b7_fakeD-cont`: `fakeD_prob` 0.1-0.2 × `continuum_prob` 0.1-0.5 × `sig_prob` none, 0.1) at the nominal tilt tuning,
with u = 0.96, D over all classes, in quadrature (b7-transfer).
**Checks.** At today's cut D = 0.0682 (e), 0.0837 (μ), 0.0707 (e + μ), equal to the step B2 table; the 2 cuts that are in
both scans agree exactly; B_SR is the same for every cut; the target columns recomputed. Two of the 46 distinct
cuts failed (`combinatorial_prob` > 0.6 with `sig_prob` > 0.15 or > 0.3: Fisher of nu_nonres not finite, at its bound); their
neighbors rank low (≥ 5.9 %), so they were not chased.
**Result** (%, SR comb + hadB, MC only; all with `fakeD_prob` < 0.15 and `continuum_prob` < 0.5 unless given):

  | Cut | σ_B/B | D | u × D | target | target e / μ |
  |---|---|---|---|---|---|
  | `comb` > 0.5 (today) | 1.69 | 7.07 | 6.79 | 7.00 | 6.73 / 8.29 |
  | **`comb` > 0.4, `sig` > 0.05** | 1.70 | 5.24 | 5.03 | **5.31** | 4.47 / 7.67 |
  | `comb` > 0.5, `sig` > 0.1, `fakeD` < 0.2 | 1.85 | 5.26 | 5.05 | 5.38 | 4.48 / 7.84 |
  | `comb` > 0.3, `sig` > 0.05 | 1.68 | 5.34 | 5.13 | 5.39 | 4.58 / 7.57 |
  | `comb` > 0.5, `sig` > 0.05 | 1.76 | 5.44 | 5.23 | 5.52 | 4.75 / 7.83 |

- The MC error of D is 0.10-0.12 points, so the first cuts are a plateau. The best cut is the same for the linear sum
  (6.73, today 8.47), for one u from 0.7 to 1.1 and for the two per-channel options of b7-transfer.
- σ_B/B hardly moves; the gain is all D, and mostly in e (6.8 → 4.4; μ 8.4 → 7.7). A tighter `continuum_prob` raises D.
- The best cut keeps 69 % of today's CC-comb comb + hadB (window); its share of the window falls from 45 to 39 % (e) and
  from 37 to 31 % (μ).
**Limits.** (1) The gain rests on D over all classes: with `no_N1N2` (u 1.06) or `no_model` (u 3.5) the new cut is worse
than today's (4.3 vs 3.0 %, 7.9 vs 6.0 %). (2) The first-order check of b7-transfer suggests a smaller real gain. (3) The
continuum priors are those of today's cut. (4) `fakeD_prob` < 0.2 was scanned only at `comb` > 0.5 and is the edge of the
grid; at `sig` > 0.1 it gains 0.24 points over < 0.15. (5) At `comb` > 0.4 the SR veto removes candidates: it must stay in
the cut string.
**Options for the user** (card 2026-12-22). (a) Take `comb` > 0.4, `sig` > 0.05 (recommended: stable against u and the
combination; the finer scan would gain less than the ± 15 % error of u), then rerun 5a, the joint and single-region tunings
and V4 at the new cut before any toys: V4 gives u again, a check with data that u × D holds. (b) A finer scan around it
first. (c) Keep lgb_comb. **Decision:** (a), user 2026-12-22 (b7-cut). **Now in:** PART_B_PLAN.md, 9.

### b7-transfer: the transfer term u × D in the cut scan (IMPLEMENTED 2026-12-21; target AGREED 2026-12-22, user)
**Context.** B7 chooses the CC-comb cut that predicts the SR comb + hadB yield best. The scan tool (cutscan, 2026-12-12)
gave only σ_B/B (1.6-2.0 % over the grid of 2026-12-17), which rewards statistics. The V4 gap is carried as u × D
(b6-dplus-run, user 2026-12-21), 6-12 %, so D mostly decides the cut and must be known at every candidate cut.
**Facts** (from the committed files, 2026-12-21).
- **u.** The four per-channel V4 values (class set `all`) are 0.97 ± 0.14 / 1.07 ± 0.19 (CC → WC, e / μ) and 0.82 ± 0.17
  / 1.45 ± 0.30 (WC → CC); their weighted mean is 1.00 with χ² 3.5 for 3 (correlations ignored), so they agree with one
  number. e + μ: 0.96 ± 0.14 (CC → WC), 0.95 ± 0.19 (WC → CC).
- **D per `sig_prob` bin** (the 16 decay-mode tables, D_M window, %; the CC-comb candidates of today's cut and BCS, so
  only a first look; bootstrap error 0.1-0.3):

  | CC-comb candidates | all: e / μ / e + μ | no_N1N2: e + μ | no_model: e + μ |
  |---|---|---|---|
  | today's cut | 6.8 / 8.4 / 7.1 | 2.3 | 1.7 |
  | `sig_prob` ≥ 0.1 (37 % of the yield) | 4.6 / 8.1 / 5.5 | 4.2 | 2.7 |
  | `sig_prob` ≥ 0.3 (7 %) | 4.7 / 8.6 / 5.7 | 4.8 | 3.8 |

  So the class set decides the direction: `all` favors a cut closer to the SR (mostly in e), the other two sets do not.
- **Check of the class set.** Moving the shared parameters from the CC-only to the WC-only tuned values (first order,
  `bbbar_model.first_order_change`) changes the yield ratio SR / CC-comb by −5.1 % at today's cut, −4.5 % for `sig_prob`
  ≥ 0.1, −5.6 % for ≥ 0.3 and −5.5 % for < 0.1 (e + μ), and WC-comb / CC-comb by +13.1 %. The ratio of the two shifts (0.39) is close to
  that of the distances for `all` (7.1 / 16.3 = 0.43) and `no_model` (0.37), not `no_N1N2` (0.16); for `sig_prob`
  ≥ 0.1 the shift falls as D(all) does, but less (−12 % against −22 %), and for ≥ 0.3 it does not fall at all. The real
  gain of a `sig_prob` cut is therefore probably smaller than u × D says.
- Relative to the joint tuning, the CC-only and WC-only tunings predict −3.7 % and +10.6 % for the SR comb + hadB
  (first order, e + μ): half the spread is 7.2 %, the size of u × D (6.8 % with u = 0.96). [Not valid, 2026-12-26: the first-order
  estimate has no kinematics and is too large, b10-templates-run.]
**Raised.** PART_B_PLAN.md, section 9, defined D "over the classes the chosen model does not float", while the numbers of
b6-dplus-run use all classes. The V4 gap is N1 + r_SL (v4-split-run), which are floated, so a D without their classes does
not see it. The code and the plan now use `all`; the scan writes the other sets too. **Decision** (user 2026-12-22, "I
agree"): D over all classes.
**Done.** `scripts/tools/bbbar_cutscan.py`: `class_shares`, `distance`, `distance_columns` (the B2.6 definition computed
from the candidates at each cut, with its MC-statistics error `D_err` and `D_noise`, the D that statistics alone would
give), `add_target`, `best_cuts`. `scripts/9_BBbkg_cut_scan.py`: `--u` (one number or e μ), `--combine quadrature|linear`,
`--from-csv` (rank finished scans without samples; several parts of a grid allowed); at the current cut it prints D next
to the step B2 table as a check. σ_B/B is unchanged. **Tests.** `test_cut_scan_transfer` (new: equal to
`bbbar_model.distance` to 1e-12, D_err and D_noise against a bootstrap, both combinations, `--from-csv`), `test_cut_scan`
extended; the tests that import script 9 or its module pass (3); the rest of the suite does not use them and was not rerun.
**Options for u** (card 2026-12-21). (a) one number 0.96 (recommended); (b) per channel, CC → WC, 0.97 / 1.07; (c) per
channel, the larger, 0.97 / 1.45. **Decision** (user 2026-12-22): (a), u = 0.96 for e and μ. **Reason.** The four V4
values agree with one number within their errors, and both directions give 0.95-0.96 for e + μ. The error of u is not used
in B7 (it scales every cut alike).
**Options for the combination** (card 2026-12-22): σ_B/B and u × D in quadrature (recommended: separate causes, separate nuisances
in the SR fit; about 7.0 % at today's cut) or as a linear sum (more cautious, about 8.5 %; keeps more statistics). It
needs no new ntuple run. **Decision** (user 2026-12-22): in quadrature; the linear sum stays in the scan output as a
cross-check, shown to the user if it picks another cut. **Next:** the analyst's scan
(commands in NEXT_SESSION.md). **Now in:** PART_B_PLAN.md, 9 and 15; BBBAR_MODEL.md, 3.3.

### b6-dplus-run: k_pv and the upper-vertex D⁺ diagnostic rerun; upper-vertex D⁺ ruled out (checked 2026-12-21)
Analyst commit b132bd2 ran the five tunings (`--pv-up`: CC-only, WC-only, joint; `--dplus-up`: CC-only, joint) and
script 13 twice (k_pv pair; `_dpup` CC-only against the WC-only tuning of 2026-12-19). All outputs present; every
fit valid and usable, Asimov closures pass (k_pv and k_dpup HESSE / expected 1.000); at the limit as before
(nu_nonres; k_etapipi in WC and joint). Checked 2026-12-21 from the committed JSON and CSV files; Δ recomputed from
n_data, pred and pred_model (agree to 1e-15), region tensions from the fitted values and HESSE errors.
- **k_pv** (prior −0.7 ± 0.3): CC-only −0.11 ± 0.19 (2.0σ from the prior, σ_post / σ_prior 0.63), WC-only
  −0.64 ± 0.21 (0.71), joint −0.56 ± 0.16 (0.54); CC − WC 0.52 ± 0.28. The single-region tension is unchanged:
  N1 0.567 ± 0.037 vs 0.800 ± 0.042 (4.1σ; 4.3σ before), r_SL 1.046 ± 0.021 vs 1.188 ± 0.024 (4.4σ; 4.7σ before).
  The joint fit improves (Barlow-Beeston-lite deviance 1868.0 → 1855.1, mostly the WC window; N₂ 0.58 → 0.66, closer
  to its prior). V4: CC → WC +15.3 / +14.9 % (e / μ; was +15.7 / +15.5), WC → CC −11.9 / −18.9 % (was −13.3 /
  −21.0); 6.5 / 5.2 / −4.3 / −4.2σ: all four rows still fail. The independent review's first-order estimate (about
  18 % of the gap) was right in size; WC has more lever on k_pv than it expected.
- **k_dpup** (diagnostic, no prior): CC-only **+0.45 ± 0.16** (2.9σ above 0: CC wants *more* upper-vertex D⁺, not
  less; its deviance falls by 16 with N₂ 0.80 → 0.60, r_s 0.94 → 1.25, θ −0.18 → −0.45, a −0.23 → −0.04 moving with
  it); joint **−0.19 ± 0.06** (−2.9σ; about the −20 to −25 % the measured D⁺ share allows; deviance −4). CC-only vs
  WC-only (plain): N1 0.619 vs 0.808 (3.2σ), r_SL 1.011 vs 1.196 (5.4σ). V4: CC → WC +21.1 / +22.1 % (7.8 / 6.6σ,
  worse than +15.7 / +15.5); WC → CC unchanged (−13.3 / −21.0 %, k_dpup = 0 from the WC source, the `_dpup` CC
  target gives the nominal result to 1e-5, as designed).
- **V3** of the new fits: joint k_pv 9 of 40 terms fail (as nominal), joint k_dpup 8; single-region 4 of 20 each.
- **Reading.** Too much upper-vertex D⁺ in the MC is *not* what splits CC-comb and WC-comb: given the rest of the
  model, CC alone pulls the free upper-vertex D⁺ factor the other way, and the CC → WC prediction gets worse. The
  pair-truth lead (first order, b6-pairs-run) does not survive the refit, where N₂, r_s, θ and a respond. k_pv is a
  physics-motivated improvement of the joint fit (WC and joint agree with BaBar's x/x\*) but does nothing for V4.
  Three added freedoms (fdwin, k_pv, k_dpup) now leave the N1 / r_SL tension at about 4σ each.
**Options put to the user** (2026-12-21, decision card), how to go on with the failed V4:
(1) accept the gap as the planned transfer term (section 12 of PART_B_PLAN.md: u = Δ / D; from the nominal V4
u ≈ 0.8-1.0 (e) and 1.1-1.5 (μ) with D(CC-comb, WC-comb) 0.16 / 0.15, times D(CC-comb, SR) 0.068 / 0.084, about
6-7 % (e) and 9-12 % (μ) of the SR comb + hadB yield), keep the nominal model and go on to B7 / B8 (recommended: three
added freedoms did not move the tension, and the plan foresees this path); (2) one more one-off diagnostic, a free
factor on cascade leptons (the second, low-p\*_ℓ term of the pair truth), CC-only and joint, as k_dpup; (3) split N1
and r_SL per region (fits both, but two parameters without a physics reason, against model-size). k_pv stays behind
its flag (it does not help V4; whether its joint-fit gain earns it a place is a trim-stage question, model-size).
**Decision** (user 2026-12-21, decision card: "Carry the gap as an uncertainty"): option (1). V4 is recorded as
FAILED with its non-closure carried as the transfer term u × D: the nominal model stays (tilt nominal, no k_pv, no
k_dpup), u is calibrated from the nominal V4 (v4-run: |Δ| / D(CC-comb, WC-comb) = 0.97 / 0.82 e, 1.07 / 1.45 μ for
CC → WC / WC → CC, 0.96 / 0.95 e + μ), and σ_transfer = u × D(CC-comb, SR) enters the B7 target (PART_B_PLAN.md,
section 9). Open for B7 (to put to the user there): which u (per channel or e + μ; one direction, the larger or the
mean of both) and its error, and whether σ_B/B and u × D add linearly or in quadrature (already OPEN). The cascade
and per-region options are dropped; the diagnostics fdwin, k_dpup and k_pv stay in the code behind their flags.
**Next:** B7 (CC-comb cut optimization with u × D), in a new thread.

### v4-split-run: V4 rerun with the split and per-bin output (checked 2026-12-20, verified)
Analyst commit a1bc591 (2026-12-20 JST) reran script 13 with the v4-split output. The main CSV and `_terms.csv` are
unchanged; the JSON changed only in the date and the new own_shared_values. All numbers below were recomputed
independently from the committed files (workflow, 2026-12-20); all claims confirmed.

**Split of Δ** (shifts in units of the cross-predicted comb + hadB of the target window; Δ = gap_own + total, which
reproduces the main CSV exactly; all 114 exact refits valid):

| direction | ch | N1 + r_SL exact | rest exact | total | gap_own | Δ |
|---|---|---|---|---|---|---|
| CC → WC | e | +0.236 | −0.136 | +0.148 | +0.009 | +0.157 |
| CC → WC | μ | +0.269 | −0.131 | +0.184 | −0.028 | +0.155 |
| WC → CC | e | −0.195 | +0.038 | −0.123 | −0.011 | −0.133 |
| WC → CC | μ | −0.245 | +0.031 | −0.177 | −0.033 | −0.210 |

N1 + r_SL alone is larger than the total; the two groups together overshoot the total by 0.034-0.048 (nonlinear
interaction). Largest linear parts: CC → WC e N1 +0.170, r_SL +0.090, a −0.090, N2 −0.051; WC → CC μ r_SL −0.113,
N1 −0.109, k_dds −0.083, N2 +0.060, a +0.059. The p\*_D form pair is small (|exact| ≤ 0.016). gap_own is small
(≤ 0.033), so each region's own tuning describes its own window.

**Where** (window bins): CC → WC, comb + hadB cross / own is 0.846 (e), 0.820 (μ) overall; 0.75-0.79 at p\*_D
0.4-1.3 GeV, 0.86-0.87 at 1.3-1.7, about 1.0 at 1.7-3.0 and 0.92-0.96 at 0-0.2; 0.79-0.80 at p\*_ℓ ≥ 1.3 GeV and
0.89-0.93 below 0.9 GeV. Data / cross is 1.08-1.13 in the p\*_D 0.4-1.7 bins. Window pulls (cross prediction):
χ² 759 / 224 (e), 546 / 192 (μ); with the target's own prediction the pull rms is 1.03 / 1.05. Largest pull +7.3
(p\*_D 1.0-1.3, p\*_ℓ 1.3-1.7). WC → CC mirrors it (cross / own 1.084 e, 1.078 μ; 1.08-1.13 at p\*_D 0.6-1.7;
pull rms 1.41 / 1.46). Sidebands fine (pull rms 1.09-1.19).

**Why it can happen**: N1 has the same window leverage in CC and WC (+6.5 % per +10 %), r_SL more in WC (3.4 vs
2.0 % per +0.05). In each single-region tuning r_SL is anticorrelated with that region's fake-D norm (CC −0.83 /
−0.83, WC −0.78 / −0.76), N1 with N2 (−0.62, −0.72) and positively with a (+0.54, +0.72). CC alone takes low N1 /
r_SL with a high fake-D norm (1.10 / 1.08); WC alone takes high N1 / r_SL with a fake-D norm near 1.0. So the two
regions share comb + hadB vs fake D differently; in the cross refit the sidebands hold the fake-D norm, and the
difference shows in the mid-p\*_D window.

**Raised, not fixed**: var_cross is very large in 16 bins at p\*_D 1.7-3.0 (10 CC-comb window e, 5 CC-comb sideband
e, 1 window μ; WC → CC direction): var / pred up to 17.7 (median 1.53). These bins are 40-55 % continuum, so the
continuum-shape term probably dominates. It only damps pulls there and does not affect Δ; to look at.

Next step open (options given to the user 2026-12-20).

### v4-split: per-parameter split of Δ and per-bin output in script 13 (IMPLEMENTED 2026-12-19, user)
User 2026-12-19: "yes, add the per-parameter split and per-bin output" (option (a) after v4-run). **What it adds**
(`scripts/tools/bbbar_v4.py`: split_delta, bin_rows; script 13 writes them; `BBBAR_FIT.md`, section 6.4):
(1) `bbbar_v4_<tag>_split.csv`. With y the cross-predicted comb + hadB, Δ = (n − ν_own) / y + T, T = −(ν_cross −
ν_own) / y the shift from moving every shared parameter from the target's own tuned value to the source value (the
target nuisances refitted each time). Per shared parameter whose values differ: lin_own, lin_cross (the profiled
window gradient × the step, at the own and the cross point) and lin_mean; exact (that parameter alone moved, refit).
Exact moves of groups: N1 + r_SL, the p\*_D form (pd_kt + pd_beta) and all_but_N1+r_SL (every other differing
parameter together). Row 'total': T exact (the actual shift), the summed linear parts, the summed single exact parts.
Per channel and e + μ; the total row also gives gap_own = (n − ν_own) / y and delta = gap_own + T (the main CSV's
delta_own divides by the own comb + hadB instead, so delta_own + T is not exactly Δ). **Read the groups:** the
prediction is not linear in the parameters (interaction terms, also through the nuisance refit), so single exact moves
do not add up; and the linear parts of correlated parameters come in large opposite pairs (synthetic: pd_kt −0.018,
pd_beta +0.033; the pair exact +0.014, linear +0.015), so a single part means little without its partner. The plot
shows the linear parts for single parameters and the exact refits for the groups. `--no-one-at-a-time` skips the exact
refits (one per differing shared parameter plus three groups: 19 per direction for the nominal pair).
(2) `bbbar_v4_<tag>_bins.csv`, one row per target term and bin: variable, index and edges per axis (with the overflow
flags), in_fit, data, cross-prediction, own prediction, variance and pull at the cross-prediction, comb + hadB at both
points, the cross-prediction per component. MC and CR data histograms only.
(3) The PDF gains the split page and one page per target term with the p\*_D, p\*_ℓ and cosθ projections (data,
cross-prediction, own tuning, comb + hadB; data / cross and data / own).
**Tests** (`test_v4_split_and_bins`): the total equals (ν_own − ν_cross) / y and Δ = (n − ν_own) / y + total; N1 +
r_SL plus the rest gives the total up to their interaction, bounded by 20 % of the larger group + 0.001 (synthetic:
0.0009-0.0015 for CC → WC, 0.0024 for WC → CC, where the groups, about ±0.013, cancel to a total of 0.003); linear N1
within 10 % of exact;
linear pd_kt + pd_beta within 30 % of the exact pair; the bins add up to the summary rows, the components to the
cross-prediction; PDF 10 US Letter pages. **Review (2026-12-19, workflow with adversarial verification; fixed the
same day):** (a) the exact refits held a nuisance that the cross refit left at a limit at its own-tuning value, so the
groups did not decompose the total in that case (synthetic: the WC tilts; not the case in the real run, v4-run): every
nuisance is now free in the exact refits, as in the cross refit, and the linear parts leave out a nuisance at a limit
at that point; (b) the wording above (interactions, opposite pairs) and the additivity numbers corrected; (c) gap_own
and delta added to the total row; (d) the REST group only when both N1 and r_SL differ; theta0 restored after the
refits; outputs of an earlier run with the tag (JSON, split, bins, PDF) removed at the start; the split page and the
projection pages labeled per channel and axis, predictions drawn per bin. Full suite (on 052cab6, before these fixes): 157 passed, 27:25, the same 12 library warnings; the V4 tests after the fixes: 5 passed. **Next (analyst):** rerun only script 13.

### v4-run: V4 cross-predictions of the tilt nominal FAIL (checked 2026-12-19, analyst commit ce8d568, 2026-12-20 JST)
User 2026-12-19: "The V4 runs are done and committed, please check". **Inputs.** The single-region tunings
`bbbar_tuning_kinematic-3d_{CC,WC}_run1+run2_nominal_fdtilt.json` and `bbbar_v4_kinematic-3d_xpred_run1+run2_nominal_fdtilt.*`.
Every number below was recomputed independently from the files (workflow, all claims confirmed).
**The two tunings.** Both valid and usable; deviance CC 853.9 / 830 bins, WC 929.8 / 831 (sum 1783.6; the joint
tuning 1868.0 / 1661, so the joint fit costs about 84). V3: CC fails only the 4 nROE terms, WC 3 nROE terms and the
2D WC sideband e term (as the joint tuning). Shared parameters, CC-only vs WC-only ((CC − WC) / combined error):
N1 0.569 vs 0.808 (−4.2), r_SL 1.045 vs 1.196 (−4.7), k_dds −1.04 vs 1.00 (−2.6), pd_kt 0.632 vs 1.035 (−2.5),
pd_beta 0.309 vs 0.215 (+2.3), a −0.227 vs 0.134 (−2.1); the others within 1.7. r_SL's prior is 1.00 ± 0.05: WC-only
is 3.9 prior σ above it, the joint tuning (1.144) 2.9.
**V4: FAILED, all four judged rows.**

| direction | channel | Δ | σ_Δ (par / stat / prior) | Δ / σ_Δ | Δ at own tuning |
|---|---|---|---|---|---|
| CC → WC | e | +0.157 | 0.023 (0.021 / 0.009 / 0.001) | +7.0 | +0.008 |
| CC → WC | μ | +0.155 | 0.027 (0.025 / 0.011 / 0.002) | +5.7 | −0.023 |
| WC → CC | e | −0.133 | 0.027 (0.025 / 0.011 / 0.003) | −4.9 | −0.012 |
| WC → CC | μ | −0.210 | 0.044 (0.041 / 0.015 / 0.003) | −4.8 | −0.035 |

(e + μ rows, reported: +0.157 at 6.7σ, −0.154 at 5.1σ.) comb + hadB is 52-55 % of the WC window prediction and
30-37 % of the CC one. The refits are valid, no nuisance at a limit; the fake D absorbs part of the gap: CC → WC raises
the WC fake-D norms from 1.02 / 1.00 (own) to 1.26 / 1.22, WC → CC lowers the CC ones from 1.10 / 1.08 to 0.94 / 0.93.
So the window and the sidebands move apart: CC → WC data / prediction 1.08 in the WC windows and 0.95 in the WC
sidebands; WC → CC 0.94-0.95 in the CC windows and 1.04 in the CC sidebands. The cross-predicted window deviance is
about twice the own one (WC win e 710 vs 232, μ 514 vs 211; CC win e 454 vs 223, μ 428 vs 213; 191-224 bins).
In the joint tuning the same tension is shared out through the fake-D norms (CC e 1.019 vs 1.098 alone, WC e 1.079
vs 1.018 alone; μ alike). **Reading.** Each region alone is described well, but not with one set of shared
parameters: the CC data want less comb + hadB in WC than WC has (about 16 %), mainly through N1 and r_SL.
**u** (|Δ| / D; D(CC-comb, WC-comb) all 0.16, no_N1N2 0.15, no_model 0.04): all 0.82-1.45, no_N1N2 0.92-1.61,
no_model 3.2-4.6. If u were used for the SR (u of the e + μ rows × D(SR, CC-comb), all channels): about 6.8 % (all),
2.4 % (no_N1N2), 5.8 % (no_model) of the SR comb + hadB yield. Under the ladder a V4 failure means the model does not
yet pass; what to do is open (user to decide).

### v4-xpred: V4 cross-predictions with the target nuisances refitted (IMPLEMENTED 2026-12-19, user)
User 2026-12-19: "yes, start on the V4 cross-predictions", then "yes, implement it with the target nuisances refit".
**Rule (ladder, section 13 of PART_B_PLAN).** Fit CC-comb alone, predict WC-comb, and the reverse; the mismatch Δ sets
u = Δ / D; fail if |Δ| > 2 × the propagated BBbar uncertainty. **Implementation** (`scripts/tools/bbbar_v4.py`, driver
`scripts/13_BBbkg_cross_prediction.py`; `BBBAR_FIT.md`, section 6.4):
(1) Inputs: two single-region tunings of `5_BBbkg_tuning.py` (`--regions CC-comb`, `--regions WC-comb`), same fit
model, channels, runs, p\*_D form, fake-D tilt, estimator, alpha, CR cut and fixed parameters (checked; the run stops
otherwise; run order and an unset cut of older tunings do not count; kinematic-2d-plus-roe is refused).
(2) Per direction (source → target): the shared parameters, every BBbar model parameter (they set comb + hadB) and
theta_fakeTracks_<ch> (shared by the regions), are held at the source tuning's values; the target region's own
nuisances (norm_fakeD, tilt_fakeD, theta_qq per channel) are refitted on the target data, D_M window and sidebands
(the sidebands pin the fake D), with the target tuning's objective (its binning, priors and estimator).
(3) Δ = (data − prediction) / (predicted comb + hadB yield; not fakeL or the signal modes), summed over the D_M-window bins in the fit
mask, per channel and for e + μ.
(4) σ_Δ² = source part + statistics, over the model yield²: the source tuning's HESSE covariance over its free shared
parameters (ν_nonres with σ 0.90, its V1 toy spread, as V3) propagated linearly with the nuisances refitted (response
R = −F_ηη⁻¹ F_ηs from the Gauss-Newton Fisher information of the target objective, nuisance priors included); plus the
data and MC statistics (Poisson + MC Σw² + continuum shape) of every target bin with the refit's response to them;
plus the spread of the refitted nuisances from their priors (theta_qq), added after the review.
(5) passed per direction and channel (e, μ) = refit valid and |Δ| ≤ 2σ_Δ; V4 passed = all four. The e + μ row is
reported, not judged.
(6) u = |Δ| / D and u_err = σ_Δ / D for the class sets all, no_N1N2, no_model (D of the D_M window, view both, from
`csv_output/bbbar_composition_distances.csv`; the set used is fixed at B6). Also reported: Δ at the target's own
tuning (near 0 by construction) and per target term the Barlow-Beeston-lite deviance at the cross-prediction and at
the target's own tuning (the shape check).
**Outputs.** `BBbkg_weights/bbbar_v4_<tag>.csv` (per direction and channel), `_terms.csv`, `.json` (verdict) and
`Notebooks/Plotting/plots/bbbar_tuning/bbbar_v4_<tag>.pdf` (US Letter); <tag> = the CC tuning's tag with _CC_ →
_xpred_. **Tests** (`scripts/tests/test_bbbar_v4.py`, synthetic samples): both directions pass on data drawn from
the MC with valid refits and US Letter PDF; σ has both parts; the linear response agrees with refits within 15 %
(three shared parameters) and 20 % (+20 % sideband data, +10 % window data); a +30 % excess in the WC e window fails
CC → WC e only; mismatched or joint tunings are refused. **Review (2026-12-19, workflow with adversarial verification; fixed the same day).** (a) σ_Δ left out the spread of
the refitted nuisances from their priors (theta_qq): added, b^T P_ηη b with b = F_ηη⁻¹ g_η (column sigma_prior; on the
synthetic sample σ in events rose by about 15 %, e.g. 32.7 → 37.6 events for CC → WC e; the relative σ_Δ rose more
only because the denominator below became smaller); the data part and the
prior part together equal g_η F_ηη⁻¹ g_η (tested). (b) The denominator was the whole 'model' group, which in a control
region also holds fakeL and the signal and normalization modes: now comb + hadB only (bkg_combinatorial,
bkg_hadronicB_secondaryL), as the rule says; Δ / σ_Δ and the verdict did not change, Δ and u did. (c) Smaller: the
`fixed` lists of the two tunings are compared (a parameter fixed in one tuning would otherwise keep the target's
value); run order and an unset CR cut (older tunings) no longer count as differences (script 13 checks both tunings
against the current cut); the study model kinematic-2d-plus-roe is refused (events enter twice); a refitted nuisance
ending within 10⁻³ of a limit is flagged (`at_limit` in the JSON) and held there in the propagation (on the synthetic
sample both WC-comb tilts end at −0.6); the test of the single-region check now reaches that check, and script 13's
own region check is tested. A second review of the fixes (2026-12-19) found no error in the math; two tests passed for the wrong reason (the roe refusal and the unset-cut case never reached their checks): the refusal now runs before the settings are read, the tests reach both checks (checked by removing each guard: the test fails), and the checked settings are listed in item (1). Full suite (2026-12-19, first V4 commit): 156 passed (152 + the 4 V4 tests), 38:19, 12 warnings, none from V4 (b2luigi / luigi / pyhf deprecations, one older test returning a bool); the V4 tests rerun after each fix: 4 passed. **Synthetic sizes** (not physics, after the fixes): σ_Δ 0.095-0.101 per channel (source
parameters 0.042-0.046, statistics 0.069-0.074, nuisance priors 0.048-0.053); |Δ| / σ_Δ 0.03-0.96.
**Next (analyst).** The two single-region tunings (in parallel), then script 13.

### v3-wcsb2d-accept: 2D WC-comb sideband e accepted as a known V3 failure (AGREED 2026-12-19, user)
User 2026-12-19: "yes, record it as a known V3 failure" (option (a) of v3-wcsb2d). **Decision.** The 2D MissM2 ×
p_D_l term of WC-comb sideband e (234.0 / 156, p 0.0001) is a documented leftover of the tilt nominal: one bin (32 vs
9.3 at MissM2 −8.3 to −7.2 GeV², p_D_l 3.5-3.75 GeV), most likely a data fluctuation on an MC-statistics dip of the
fake-D template, plus the low-MissM2, high-p_D_l corner (+13 %) covered by the B10 MissM2 tail nuisance
(v3-wce-accept). Not excused in the code: the V3 JSON still lists it as failed. **V3 of the tilt nominal, complete:**
31 of 40 terms pass; the 9 failures are all documented: nROE 6 terms (the known B3 mismatch, I11), the WC-comb window e
MissM2 and its 2D term (v3-wce-accept), and this term. **If the SR fit later pulls the tail nuisance hard,** the
optional checks stay: the 32 events against their neighbors (analyst), the continuum MissM2 shape against
off-resonance data, and the monitor without folded overflow.

### v3-wcsb2d: the 2D MissM2 × p_D_l failure of WC-comb sideband e (checked 2026-12-19, user asked)
User 2026-12-19: "yes, look at the 2D WC sideband e failure". **Inputs.** `_v3.csv` and `_v3_bins.csv` of both mx
tunings (analyst commit bb8221c). **Facts (tilt nominal).** χ² 234.0 / 156 bins, p 0.0001 (untilted 285.0: the tilt
improved it); shape-only 237.7; data / prediction 0.994. The 1D projections of the same term pass (MissM2 33.3 / 20,
p_D_l 23.9 / 19).
(1) One bin dominates: MissM2 −8.275 to −7.2 GeV², p_D_l 3.5-3.75 GeV: 32 data, 9.3 predicted (fake D 8.1 of it with
the tilt's part, continuum 0.6, fake tracks 0.3, BB combinatorial 0.4), variance 11.0: pull 6.85, 47 of the χ².
Without it the term has 187.2 / 155, p 0.04 (a diagnostic only: the bin was picked after looking). The prediction
dips there (9.3 against 13-18 in its row); the dip is already in the template before tuning (6.5 against 10-14),
carried by fake D (5.4 against 7.5-8.5), about 3 MC σ: probably an MC-statistics hole in the fake-D template. The
data excess is larger than the dip: a smooth expectation is 11-16 depending on the method, so +16 to +21 events. The
8 neighbors are 2σ low together (158 vs 190) and the 3 × 3 block agrees (190 vs 199): it looks like a local up/down
fluctuation, not added events. The matching 1D bins show only +15 (MissM2) and +25 (p_D_l). No comparable spike in
the overlapping bins of the other 2D terms (the closest: CC sb μ, 16 vs 7.3 at −9.1 to −8.2 GeV², 3.5-3.68 GeV,
pull +3.0). Chance of a bin with ≥ 32 among the 1382 judged 2D bins (eight terms): 0.2 % / 0.9 % / 3.5 % / 12 % / 32 %
for a smooth expectation of 12 / 13 / 14 / 15 / 16; against the model's own 9.3 ± 1.3 it is 2.6·10⁻⁴.
(2) The low-MissM2, high-p_D_l corner (MissM2 < −7 GeV², p_D_l ≥ 3.25 GeV): 228 data vs 202 predicted (+13 %), 99 of
the χ² with the spike. The same corner is +10-18 % in most terms (CC win e 1.16, WC win e 1.16, CC sb e 1.13, WC sb μ
1.15), not in WC win μ (0.98): the same width deficit as v3-wce-run, already covered by the B10 MissM2 tail nuisance
(v3-wce-accept).
(3) Low-count bins: 51 bins with prediction < 5 give 63 of the χ² (about their number); the Gaussian χ² overstates
single low-count excesses (e.g. 4 vs 0.48: pull 4.5, χ² 20, Poisson P = 1.5·10⁻³, about 3σ). One edge bin that also
holds the MissM2 overflow and the p_D_l underflow (MissM2 > 8.9, p_D_l < 0.75): 346 vs 267, pull 3.0, χ² 9 (the
folded-edge question of v3-wce-run). The other 153 bins (|pull| < 3) give 157.9, about 1 per bin.
**Reading.** A one-bin spike plus the known tail-width deficit. The spike is most likely a data fluctuation on an
MC-statistics dip of the fake-D template; a narrow feature in the D_M sideband e data cannot be excluded from the
histograms alone.
**Verification (workflow 2026-12-19, independent recomputation).** All numbers confirmed. Corrected here: the number
of judged 2D bins (1382, first written ~1250), the global chance (a range, first a single 1 %), the low-count example
(P 1.5·10⁻³, first 1.3·10⁻³); added: the template dip before tuning, the overflow edge bin, the CC sb μ bin.
**Options (to the user).** (a) accept as a documented V3 leftover (the spike noted; the corner covered by the B10
tail nuisance); (b) the analyst looks at the 32 events (aggregated: D_M, run period, candidates per event, lepton
and D momenta against the neighboring bins) to rule out a narrow feature; (c) a rule change for the 2D terms
(Poisson likelihood or merging bins below 5 expected).

### v3-wce-accept: WC-comb window e MissM2 accepted, tail-width nuisance for B10 (AGREED 2026-12-19, user)
User 2026-12-19: "yes, record it and add the MissM2 tail nuisance to B10" (option (a) of v3-wce-run). **Decision.**
(1) The V3 failure of the WC-comb window e MissM2 term (χ² 44.0 / 20, p 0.0015) on the tilt nominal is a documented
leftover, with the 2D MissM2 × p_D_l term of the same window (196.0 / 147, p 0.0043), which fails for the same tails.
It is not excused in the code: the V3 JSON still lists the term as failed; the ladder records it as a known leftover,
like nROE (I11). Still open in V3 for the tilt nominal: the 2D term of the WC-comb sideband e (234.0 / 156) and nROE.
(2) B10 list (`PART_B_PLAN.md`, section 12, item 10; `BBBAR_FIT.md`, section 15): one shape nuisance (histosys) on the SR
comb + hadB templates that widens or narrows the MissM2 tails with the peak fixed, 1 σ = +5 % below −3.8 GeV²
(mostly BB combinatorial in WC-comb) and +8 % above 7.7 GeV² (mostly fake D), from v3-wce-run. Its form (one parameter
or separate low and high tails, shared by e and μ or per channel; the tail boundaries in the SR's MissM2 binning) is
settled at B10. **Reason.** The effect exists with and without the tilt, the peak is described, and the fit variables
do not constrain the tails, so the SR fit needs the freedom instead of a better CR tuning. **Not done.** The continuum
MissM2 shape against off-resonance data (option b) and the monitor without folded overflow (option c) stay possible
checks if the SR fit's pulls on this nuisance are large.

### v3-wce-run: V3 rerun with the per-bin output (checked 2026-12-19; analyst commit bb8221c)
**Run.** `12` on the tilted and untilted mx tunings with v3-bins (`_v3_bins.csv`, 1953 rows each). V3 χ² and verdicts
identical to the 2026-12-18 run (WC win e MissM2 44.04 / 32.38); still 9 of 40 failed in both.
**Normalization or shape.** Shape. Data / prediction 1.012 (tilt), 1.009 (untilted); the shape-only χ² (prediction
scaled to the data) 41.1 / 19 bins, p 0.0023 (untilted 30.6, p 0.045). The 2D MissM2 × p_D_l term: shape-only 193.6 /
146, p 0.005.
**Where (tilt, diagonal pulls; sum 46.3 against the judged 44.0).** MissM2 < −3.8 GeV² (8 bins, 8145 data
candidates): Σ pull² 30.1 (untilted 21.6); peak −3.8 to 7.7: 8.9 (7.5); top two bins 7.7-10: 7.3 (4.2). 2D term:
108 of 198 in the MissM2 tail; by p_D_l 66 at 3.1-3.9 GeV and 25 at 4.2-4.45 GeV.
**What is there.** Low tail: BB combinatorial (true D, lepton from either B) 66-83 % of the prediction, continuum
6-30 % (largest in the edge bin), fake D 4-18 %. Data above the tuned MC by 5 % in total (14-25 % in the first three
bins; a single scale on the tail takes its Σ pull² from 30 to 16.5). Before tuning the data were 22-70 % above the MC
there; the tuning raised the combinatorial by 1.16-1.55× (its p\*_D × p\*_ℓ × cos θ reweighting), not enough. The
residuals alternate bin to bin (+72, +4, +131, +3, +113; pulls 3.0, 0.1, 3.1, 0.1, 1.6): that is in the data and
consistent with statistics around a smooth excess (a quadratic in data / prediction over the first 10 bins leaves
χ² 9.2 / 7, p 0.24); the template before tuning is smooth. Top two bins: fake D 52-55 % (with the tilt's part, −6 to
−8 % of the prediction); data 8 % above. The two edge bins also hold the over- and underflow (beyond −13 and 10 GeV²)
and have the largest ratios (1.25, 1.15); without them Σ pull² drops by 7.5.
**What the tilt changed in this term.** Fitted totals (window e): continuum 6550 → 5661 (−14 %, the same factor 0.864 in
every bin: a normalization), fake D 19 482 → 20 181 (+3.6 %), combinatorial 36 342 → 36 330, fake tracks 876 → 927.
theta_qq_WC-comb_e 4.05σ → 2.07σ (tilt-run-1218): without the tilt an inflated continuum took over part of the fake-D
spectrum. Most of the trade is in the peak (continuum −738, fake D +643). In the low tail the prediction drops by 77
(continuum −93, combinatorial −82, fake D +95); in the top two bins by 49 (continuum −59, fake D −39 from the tilt's
own slope, combinatorial +35). Both tails were already under-predicted without the tilt (Σ pull² 21.6 and 4.2); the
tilt makes an existing width deficit worse (χ² +11.7), it does not create it.
**Other terms.** Low-tail data / prediction (first 8 bins, tilt): WC win e 1.051, others 0.97-1.03; top two bins:
WC win e 1.084 and WC sb e 1.084, others 0.92-1.05 (the terms' MissM2 ranges differ, so not like for like). The tail
excess is strongest in the WC e window.
**Reading.** The data's MissM2 distribution in the WC e window is a little wider than the tuned model: about 5 % more
in the low tail (mostly BB combinatorial) and 8 % more in the top bins (mostly fake D). The fit variables
(p\*_D, p\*_ℓ, cos θ) do not fix it. The peak, which carries most of the SR fit's information, is described.
**Verification (workflow 2026-12-19, independent recomputation from the CSVs).** Confirmed the χ² values, the shape-only
χ², the pull sums, the component totals and the tilt's effect. Corrected here: the low-tail candidate count (8145, first
written 10 900), the first-three-bin excess (14-25 %, not 17-25 %), the before-tuning deficit (22-70 %, not 30-60 %), the
combinatorial factor (1.16-1.55), the top-bin fake-D share (52-55 % with the tilt's part; 58-63 % was without it), the
2D p_D_l split, and the bin-to-bin alternation, first read as MC template structure: it is in the data and statistical.
**Options (to the user).** (a) accept as a documented V3 leftover and add a MissM2 width (tail) shape nuisance for the BB
background to the B10 list, sized from this term (about ±5 % low tail, ±8 % top bins); (b) check the continuum MissM2
shape against off-resonance data before deciding (analyst run), since the continuum dominates the edge bins and the
tilt-continuum trade is the change; (c) look at the tails without the folded overflow (the edge bins carry 7.5 of the
χ²): a change to the monitor's binning rule.

### v3-bins: per-bin and per-component output of the V3 monitor (IMPLEMENTED 2026-12-19, user)
User 2026-12-19: "yes, add the per-bin output to script 12" (option (a) of v3-wce-diag). **What.**
`scripts/tools/bbbar_v3.py` (used by `12_BBbkg_v3_projections.py` and at the end of `5_BBbkg_tuning.py`) also
writes `BBbkg_weights/bbbar_tuning_<tag>_v3_bins.csv`: one row per projection, term and bin (bins with no data and no
prediction dropped) with the bin index and edges per variable, `under<j>` / `over<j>` (the edge bin holds the
candidates beyond the edges, as the monitor folds the overflow), `ok` (judged), data, `pred_before`, `pred_after`,
`var_after` (Poisson + MC Σw² + continuum shape), `band_after` = √diag(J C Jᵀ), `pull_after` = (data −
pred_after) / √(var_after + band²) (diagonal; the judged χ² uses the band's full correlation, so the pulls do not
add up to it), and the prediction per component before and after the tuning (`comp_before_<label>`, `comp_<label>`;
labels `model:<sample component>`, `fakeD`, `fakeD-tilt` (the tilt's part; fakeD + fakeD-tilt is the tilted fake
D), `qq`, `fakeTracks`; they add up to the prediction). The V3 table adds `data_over_pred` and a shape-only χ²
(`chi2_shape_after`, `p_shape_after`, ndf − 1): the prediction scaled by k = data / prediction, variance k·ν +
k²·(var − ν). Reported, not judged; the V3 verdict is unchanged. Only binned MC and CR data histograms, as in the PDF.
**Review (workflow 2026-12-19, review and adversarial verify).** Confirmed and fixed: (1) the shape-only χ² first
scaled the whole variance by k, but the MC Σw² and shape parts scale as k²; (2) the CSV did not flag the overflow
edge bins (the MissM2 tails). Not defects, done anyway: components before the tuning, and the tilt's part under its
own label (first merged into fakeD). Noted: the per-bin pull is diagonal (now documented).
**Tests 2026-12-19.** `test_v3_monitor`: the dump adds up to the table per term (bins, data, prediction), the
components before and after add up to the predictions, the overflow flags, data_over_pred, finite shape χ², the
shape χ² formula (0 for a scaled prediction; the k / k² split), the labels; `test_fakeD_tilt`: with a nonzero
tilt the components add up and `fakeD-tilt` is filled. Both pass. Full suite (`-n 4`): 152 passed, 0 failed.
**Next.** The analyst reruns 12 on the tilted and untilted mx tunings (commands in the reply of 2026-12-19) and
commits the outputs; then v3-wce-diag continues here.

### v3-wce-diag: WC-comb window e MissM2 in V3 (IN PROGRESS 2026-12-19, user asked)
User 2026-12-19: "yes, start with the WC window e MissM2 diagnosis". **Inputs** (committed, analyst 2026-12-18):
`BBbkg_weights/bbbar_tuning_..._nominal{,_fdtilt}_mx_v3.{csv,json}` and the V3 PDFs (page 3). **Facts.**
(1) The term: χ² after 44.0 / 20 bins, p 0.0015 with the tilt; 32.4 / 20, p 0.039 without. Before tuning 2218.6.
The 2D MissM2 × p_D_l projection of the same term: 196.0 / 147 (p 0.0043) vs 178.3 / 147 (p 0.04). p_D_l alone
passes (23.1 / 19), D_M passes (19.0 / 20).
(2) Pull pattern (after tuning, read off the plots; both tunings, larger with the tilt): +1.5 to +3 in the low
tail (MissM2 < −4 GeV², bins with 100-3000 candidates), about 0 in the peak (−3 to +7), +2 in the top two bins
(8-10 GeV²). The data are a little wider than the tuned MC; the peak is right.
(3) Totals (sum over the V3 bins, data − pred over √data): WC win e −1.16 % (z −3.0; untilted −0.88 %, −2.3), WC sb e
+0.58 % (untilted −0.01 %). So the tilt moved WC e prediction from the window to the D_M sideband. The same
opposite window/sideband offsets appear in every region: CC win e +1.19 % / sb −1.07 %, CC win μ +1.79 % / sb −0.93 %,
WC win μ +0.71 % / sb −0.66 % (tilt). They pass V3 there because the tuning covariance band (J C Jᵀ) absorbs a
normalization, and their shapes match.
**Reading (not yet proven).** The failure is a small shape difference in the MissM2 tails plus a 1.2 % window
normalization, which the covariance band absorbs only in part. The tilt makes it a little worse (χ² +11.7), mostly
through the normalization. The cause of the tails is unknown: the outputs give neither the per-bin numbers nor the
prediction per component (true D by class, fake D, continuum).
**Next (to the user).** Options: (a) add a per-bin dump to the V3 monitor (data, prediction before / after, variance,
tuning band, the prediction per component group, and a shape-only χ² with the prediction scaled to the data), then
the analyst reruns 12 on both mx tunings (no fit); (b) accept the term as a documented V3 leftover.

### v1-limit-bonf: Bonferroni-corrected group difference (AGREED and IMPLEMENTED 2026-12-19, user)
User 2026-12-19: "yes, add the stricter threshold". **Rule.** With K parameters at a limit in the tuning, each
tried on its own (v1-limit-each), the at-limit and other toys must differ by at least
`limit_diff_nsigma(K)` = Φ⁻¹(1 − Φ(−2)/K) combined errors: the two-sided tail probability of the 2σ test
(`LIMIT_DIFF_NSIGMA`, 4.55 %) divided by K. K = 1: 2.00σ (unchanged), 2: 2.28σ, 3: 2.43σ, 4: 2.53σ. (Proposed first
as 2.29σ / 2.61σ, an arithmetic slip; the user was told the exact values.) K counts the at-limit parameters with a
`value_` column in the toys. Column `diff_needed` in `_pulls.csv`; `criteria.limit_diff_nsigma_used` in the merge JSON.
**Effect.** Simulation (here, 4000 sets of 200 toys, bias −0.4 in every toy, flags independent of the pulls), rate of
wrongly excusing, uncorrected → corrected: at-limit fraction 0.5: K = 2 1.5 → 1.0 %, K = 4 2.3 → 0.9 % (K = 1 0.7 %);
at-limit fraction 0.25: K = 2 4.0 → 2.2 %, K = 4 7.5 → 2.8 % (K = 1 1.7 %). Tilt nominal (K = 2): r_bg via nu_nonres
7.0σ ≥ 2.28σ, **V1 PASSED** (merge rerun, outputs committed). toys-1217 has K = 1: unchanged.
**Tests 2026-12-19.** `test_v1_limit_rule`: the threshold values for K = 0-4; a 2.1σ split excuses with K = 1 and not
with K = 2 (through `_limit_stats` and `limit_conditioned`); `diff_needed`; the JSON criterion.
**Review (workflow 2026-12-19).** No bug. K is the same in `limit_conditioned` and the JSON criterion; K = 0 and 1
reproduce the previous code exactly on 400 random inputs; the formula is the two-sided Bonferroni of the 2σ test.
Independent simulation (20000 sets): K = 2 4.3 → 2.5 % / 1.4 → 0.9 %, K = 4 7.8 → 2.5 % / 2.8 → 1.2 % (at-limit
fraction 0.25 / 0.5), about the K = 1 level. Note (not a defect): K counts every at-limit parameter with toy values,
also one rarely at its limit in the toys, so the rule is then a little stricter than needed; it never excuses more.
Full suite (`-n 4`) 2026-12-19: 152 passed, 0 failed (31 min).

### v1-limit-each: each parameter at a limit tried on its own (AGREED and IMPLEMENTED 2026-12-19, user)
User 2026-12-19: "Yes please" (option 1 of toys-tilt-1219). **Rule.** In v1-leftovers (`limit_conditioned` in
`scripts/10_BBbkg_toys.py`), with several parameters at a limit in the tuning, each one is tried on its own: the toys
with that parameter at its tuned (limit) value, within 1 % of HESSE, against the other toys. A failing parameter is
excused if one split passes all the existing checks (width 0.85-1.15, ≥ 20 toys in each group, |mean_at| ≤ 0.2 and
≤ 2 × its error, groups ≥ 2 combined errors apart). Before, a toy counted as at the limit only if all of them were at
their limit at once, which only thinned the sample when one of them is unrelated. The reported split
(`limit_parameter` column) is the first in tuning order that excuses, otherwise the one with the largest
diff_sigma (so a reported diff_sigma of a non-excused parameter is the largest of K tries). JSON:
`v1_via_limit_parameter` {parameter: at-limit parameter}; the printout says "r_bg (via nu_nonres)". With zero or
one parameter at a limit the result is the same as before (checked by the review on 200 random cases).
**Result.** toys-tilt-1219 merge rerun (`--nps`): r_bg excused via nu_nonres (94 toys, +0.078 ± 0.096; others
−0.831 ± 0.087; 7.0σ); **V1 PASSED** (V2 PASSED, SR yield pulls pass). toys-1217 (untilted, one parameter at a limit)
rerun in a scratch folder: unchanged, V1 PASSED (r_bg via nu_nonres, norm_fakeD_WC-comb_mu accepted).
**Review (workflow 2026-12-19, correctness and statistics with adversarial verify).** No code bug. Confirmed:
(1) look-elsewhere: trying K splits raises the chance of excusing a parameter biased in every toy for a reason
unrelated to any limit. Simulation (200 toys, flags independent of the pulls, bias −0.4): K = 1 0.8 % (unchanged);
K = 2 about 1.4-4 % (old 0.03-1.9 %, depending on how often the parameter is at its limit); K = 4 2.7-7.6 % (old ≈ 0,
because the joint sample starves, which is also why the old rule failed on r_bg). My own check: K = 4, half the toys
at the limit each, 3.2 % vs 0.2 %. The tilt nominal has K = 2. (2) In the real toys the k_etapipi split already
separates 9 of 24 passing parameters by ≥ 2σ (r_SL 4.4, norm_fakeD_* 3.4-3.8, a 3.4): whether k_etapipi lands at its limit
is correlated with many pulls through the fit, so a failing parameter correlated with it gets an extra chance.
r_bg's excuse comes from nu_nonres with 7σ, well beyond either effect. (3) Untested claims (tie-break,
fallback, JSON field): tests added.
**Tests 2026-12-19.** `test_v1_limit_rule`: two at-limit parameters (excused via nu_nonres; via k when the bias
follows k; not excused when biased everywhere, with the largest-diff_sigma split reported; tie → first in tuning order,
and the other order gives k); no parameter at a limit → nothing excused; the merge's `v1_via_limit_parameter` in the
verdict and JSON. Full suite (`-n 4`): 152 passed, 0 failed (30 min).
**Open (to the user).** Whether to correct for K, e.g. raise the 2σ group difference to the Bonferroni value
(first quoted as 2.29σ at K = 2, 2.61σ at K = 4; the exact values are 2.28σ and 2.53σ; r_bg passes either way;
answered: v1-limit-bonf below).

### toys-tilt-1219: the V1 toys of the tilt nominal (checked 2026-12-19; analyst commit 00c0340)
**Run.** 8 jobs of 25 toys (started 2026-12-18 with the old defaults), tag
`kinematic-3d_CC+WC_run1+run2_nominal_fdtilt_mx`; the KEKCC merge ran without `--nps`, so the SR yield pulls were not
judged; merge rerun here 2026-12-19 with `bbbar_c_nps_..._nominal_fdtilt_mx.json` (outputs committed: pulls, deviance,
`_sr_yield.csv`, JSON, PDF). 200 of 200 toys valid.
**V2 deviance: PASSED** in all 8 terms. p: CC win e 0.205, CC sb e 0.57, WC win e 0.04, WC sb e 0.09, CC win μ 0.01
(at the threshold), CC sb μ 0.22, WC win μ 0.035, WC sb μ 0.215. The WC sidebands, which failed before the tilt, pass.
**SR yield pulls (v1-limit-rule): PASSED** in all 4 SR terms: means +0.04 / +0.00 / +0.03 / +0.10 (errors 0.07), widths
0.98-1.01 (win e, sb e, win μ, sb μ).
**V1 pulls: FAILED on r_bg only.** Reported (at or near a limit): nu_nonres, k_dds, k_etapipi, s_gap. All other pulls
pass (largest: a +0.13, tilt_fakeD_WC-comb_mu +0.17, norm_fakeD_WC-comb_e −0.16). r_bg: mean −0.404 ± 0.072, width
1.02. v1-leftovers does not excuse it: the tuning now has two parameters at a limit (nu_nonres and k_etapipi, was
nu_nonres alone), and the rule selects the toys with all of them at their limit: 43 toys, r_bg +0.215 ± 0.164, just above
the 0.2 mean limit (other 157 toys −0.573 ± 0.075, 4.4σ apart).
**Split by each at-limit parameter (here, same 1 % × HESSE tolerance):** nu_nonres at its limit 94 toys, r_bg
+0.08 ± 0.10; others 106 toys, −0.83 ± 0.09 (about 7σ apart). k_etapipi at its limit 95 toys, −0.31 ± 0.10; others 105,
−0.49 ± 0.10 (1.3σ). Correlation of r_bg's pull with the fitted nu_nonres +0.50, with k_etapipi −0.22. So r_bg is biased
only through nu_nonres, as in toys-1217 (+0.03 ± 0.11 vs −0.78 ± 0.09); requiring k_etapipi at its limit too only
halves the toys. pd_beta: at-limit −0.38 vs other +0.14 (2.9σ), passes overall (+0.03).
**Open (to the user).** Whether the at-limit selection should be per parameter (r_bg excused when the toys with one
at-limit parameter at its limit pass all three checks), or r_bg accepted as a leftover of this tag (answered:
v1-limit-each below).

### batch-jobs: at least 100 short jobs on queue s for every b2luigi script (AGREED and IMPLEMENTED 2026-12-19)
User 2026-12-19: "please take advantage of the batch submission, if the s query allows 800 jobs running at the same
time, each b2luigi script should spawn at least 100 jobs and adjust --per-job accordingly, can possibly increase the
total number of toys if needed. Please make sure not to run longer than 1 hour if we have enough resources".
**Rule** (`scripts/tools/bbbar_b2luigi.py`): `DEFAULT_QUEUE` s, `MIN_JOBS` 100, `MAX_JOB_HOURS` 1;
`per_job_for(n, t)` = min(n // 100, (3600 s − 300 s) // t), at least 1 (300 s per job for start, cache read,
objective and reference fit: `JOB_OVERHEAD_SEC`); the submitting command prints the plan (`job_plan_message`: jobs,
minutes per job including the overhead, warnings below 100 jobs, above 1 h, or near s's 150 min CPU limit). A rerun
of the same command keeps the work per job its first submission recorded (`work/per_job.json`,
`remembered_per_job`), so a later change of the constants does not rename the job files; an explicit
`--per-job` / `--points-per-job` overrides it; `--dry-run` records nothing. Time
per item: a toy 665 s (`SEC_PER_TOY`, probe-1214); a scan point 600 s (`SEC_PER_SCAN_POINT`, ASSUMED, not measured:
the scan jobs print their time per fit; to be updated from the next scan logs).
**10b (toys):** `--per-job` default from the rule: 200 toys → 2 per job, 100 jobs of about 27 min (toy-jobs gave
5 per job, 40 jobs). The total stays 200 (the V1 criterion); more toys are possible (e.g. 300 → 100 jobs of 3,
about 33 min) but not needed for 100 jobs. The probe's timing hint uses the same rule.
**11 (scans):** each side is split into chunks of `--points-per-job` points (default from the rule, lowered until
there are ≥ 100 jobs): tilt nominal 651 points → 5 per job, 166 jobs of about 55 min (was 58 jobs of up to 12 fits, about
2 h); the untilted nominal 557 points → 5 per job, 142 jobs. Chunk 0 starts from the tuned values as before; a later chunk
starts from the HESSE prediction of the profile at its first point (`bbbar_scans.conditional_start`: θ_j = θ̂_j +
ρ_jp σ_j (x − p̂)/σ_p, clipped into the limits); inside a chunk each point starts from the previous fit. Exact for a
quadratic objective; on the synthetic tuning the second chunk's Δ agrees with the unsplit scan within 2·10⁻³. Job
files `parts/k<hash>_p<n>/..._<side>_c<chunk>.csv`; `--queue` default s.
**Legacy `Fit_toys/FitToys_b2luigi.py`** (old pyhf workspace): queue l → s; its wrapper already runs 1000 toys in
500 jobs of 2.
**Review (workflow 2026-12-19; 4 findings, all confirmed and fixed).** (1) A job planned at exactly 60 min of fits
ran over 1 h with no warning: `JOB_OVERHEAD_SEC` headroom (6 → 5 points per scan job). (2) A rerun after a change of
the constants would have renamed every job file and resubmitted all: `remembered_per_job`. (3) A tuning without
recorded limits lost the default-limit cut of the scan points: run_side cuts with `bbbar_fit.default_limits` as
scan_side did. (4) `ScanMergeTask(per_job=0)` divided by zero: 0 now means one job per side.
**Note for the running toys** (25 per job, started 2026-12-18 with the old code): their work folder has no
recorded value, so if they must be resubmitted, pass `--per-job 25` to keep their job files.
Tests 2026-12-19: `test_profile_scans` (split scan, HESSE start, plan arithmetic, remembered split) and
test_bbbar_b2luigi.py 3 of 3 pass (the scan run: 4 jobs of one point, the second chunk within 2·10⁻³ of the unsplit
scan).


### nu-np, v1-limit-rule, v3-monitor: next steps after toys-1217 (2026-12-17, user)
**Context.** toys-1217: V1 20 of 25. Only nu_nonres is at a limit (k_dds, k_etapipi, s_gap near one); the V1
failures nu_nonres, r_bg, k_etapipi, s_gap come from the limits (pulls truncated by construction; r_bg only through
nu_nonres), norm_fakeD_WC-comb_mu is a small left-over. The main open physics problem is V2 (WC-comb sidebands, z ~ 5).
**Order (user 2026-12-17: "yes, agree with the order and the V1 rule change").** (1) nu_nonres's real uncertainty in
5b and the SR templates (nu-np); (2) V1 rule for parameters at a limit (v1-limit-rule); (3) the WC-comb sideband
study (V2); (4) V3 in parallel.
**nu-np (user 2026-12-17: "yes, give nu_nonres its real uncertainty in 5b and SR templates").**
- `bbbar_toys.bound_block`: Fisher over the fitted parameters plus nu_nonres (data part as in `propagate`; the
  prior's curvature one-sided from the inside, as the toys), C_full its inverse. NP `bbbar_par_nu_nonres_<setup>`:
  nu_nonres moved by σ = √C_full[ν,ν] towards the inside (down), the others by C_full[:,ν]/C_full[ν,ν] × shift;
  with the fit's block C (nu_nonres held) C + v vᵀ = C_full, so nothing is counted twice. The c-source refits keep
  nu_nonres held (unchanged).
- `propagate(bound=('nu_nonres',), bound_sigma=None)`; per SR term the Jacobian Jb; `par_delta`, `np_yields`,
  `event_factors` (d w / d nu_nonres for this NP), JSON `setups[].held` (σ linear and used, direction, C_full) and
  `setups[].sr_yield` (SR comb + hadB yield gradient, for v1-limit-rule). 5b: `--nu-sigma S` replaces σ (e.g. 0.90
  from toys-1217); summary column `nu_nonres_np_pct`; `--validate` adds `validate_bound` (full nonlinear refit
  with nu_nonres moved, against the linear NP; shortened if the shift leaves the prior's support). 7: own block
  'nu_nonres' in the yield summary. The template is linear and symmetric like every NP; in truth nu_nonres only
  goes down.
- Tests: new `test_nu_nonres_np` on synthetic samples with D** gap rows (the default synthetic samples have none):
  σ_lin 0.32, r_bg refit +1.77 σ; decomposition exact; event factors reproduce the SR change; JSON round trip;
  --nu-sigma rescales; nonlinear refit within 0.16 σ of the linear one, SR yield change 30.6 vs 28.1 (9 %). Review
  (workflow, math and plumbing): no findings.
- For the analyst: rerun 5b (`--validate 3`) and 7. Compare the printed linear σ of nu_nonres with the toys' 0.90;
  if far apart, rerun 5b with `--nu-sigma 0.90`.
**v1-limit-rule (user 2026-12-17).** V1 judges a parameter flagged at or near a limit by the tuning (at_limit,
near_limit) no longer by its pull (reported only); instead, per SR term, the toys' SR comb + hadB yield shift
g·(θ̂ − θ_tuned) / √(gᵀ C_full g) (linear; g and C_full from the 5b NP JSON, nu_nonres included) must have
|mean| ≤ 0.2 and width 0.85-1.15; all other parameters keep the pull criteria. It also tests that the propagated
SR uncertainty matches the toys' spread. `10_BBbkg_toys.py --merge --nps <5b JSON>` (reads committed files only:
the merge can run here); output `_sr_yield.csv`, JSON `v1_passed`, `v1_limit_reported`, `v1_sr_failed`, `v1_rule`.
New `test_v1_limit_rule`. This changes a criterion fixed before looking (ladder, 2026-12-13): decided by the user
after seeing toys-1217, recorded here for that reason.
**v3-monitor (user 2026-12-17).** "Not only checking/monitoring the tuning variables, i.e. p_D, p_ell and
cosTheta(D,ell), but also the 2 SR fitting variables, i.e. missing mass squared M_miss^2, p_D + p_ell, making sure
their data/mc agreements are good." Taken as V3 made a standing monitor: on every tuning (5) and standalone (12),
the control-region projections of MissM2, p_D_l (also 2D), nROE and D_M, before and after, χ² with stat + MC
statistics + continuum shape (+ the tuned parameters' covariance after), pass if p ≥ 0.01 and no worse than before.
**Implemented (2026-12-17; written by a parallel agent, work-parallel, reviewed here).**
- `scripts/tools/bbbar_v3.py`; 1D monitor models `v3-missm2`, `v3-pdl`, `v3-roe`, `v3-dm` in `bbbar_io.MONITOR_MODELS`
  (not fit-model choices) and `kinematic-2d` (MissM2 × p_D_l): 5 × 2 regions × 2 D_M intervals × 2 channels = 40
  terms. Binning: Part A's rule per region and interval (D_M: 20 bins, step 0.005 GeV; nROE: the fixed 0-13 / ≥ 14
  bins); MissM2 and p_D_l edges equal those of kinematic-2d.
- Before: Poisson + MC Σw² + continuum shape at the start values (diagonal). After: the same at the tuned values plus
  J C Jᵀ, C = HESSE errors × correlations of the tuning's free parameters (25, nu_nonres included); χ² by the
  Woodbury identity; ndf = masked bins. Pass: p_after ≥ 0.01 and χ²_after ≤ χ²_before (strict, as specified; a
  tolerance is proposed, see below). The combined χ² per model is reported, not judged.
- Runs at the end of every `5_BBbkg_tuning.py` fit (`--no-v3` skips; an earlier tuning's `_v3` outputs of the same
  tag are removed first; a failure warns and does not stop the tuning) and standalone:
  `scripts/12_BBbkg_v3_projections.py --tuning <JSON> [--nu-sigma S]`. Outputs `bbbar_tuning_<tag>_v3.csv`,
  `_v3.json` (verdict, written last) and a US Letter PDF in Notebooks/Plotting/plots/bbbar_tuning/.
- Test `test_v3_monitor`: Asimov at the tuned point passes (χ² ≈ 0); Poisson data pass; data thinned along MissM2
  fail in all 8 MissM2 terms. Review (workflow, statistics and integration): no statistics error; one finding
  (a stale verdict could survive a skipped or failed monitor), fixed. Suites: 97 passed in 16.8 min (4 workers).
- Side effect: `bbbar_io.py` changed, so the samples caches of 10b / 11 are rebuilt once.
- v3-tolerance (user 2026-12-17: "yes, agree with the tolerance and 0.90 for nu_nonres!"): the strict "no worse"
  rule failed terms the tuning does not change on noise (synthetic: χ² 12.5 → 12.7 at p ≈ 0.9); now
  χ²_after ≤ χ²_before + √(2 ndf). nu_nonres enters C with σ 0.90 (`bbbar_v3.NU_SIGMA_DEFAULT`, toys-1217) in 5's
  monitor and in 12 (`--nu-sigma S` replaces it, `--nu-hesse` keeps HESSE 0.153).

### toys-1217: the V1 toys after nu-bound and lognormal-tilt (checked 2026-12-17; analyst commit 9c8c0ac)
**Run.** 10b, `--per-job 6`: 34 jobs, 200 toys, all valid; every row `bound_priors` and `log_priors`.
**Checked** (workflow 2026-12-17, two agents: independent recomputation, and a check that tried to refute the
interpretation). Every number of the pulls and deviance tables reproduces from the job files (to 10⁻⁹); toy indices
0-199 once each; the pulls use the committed tuning's values.
**V1: 20 of 25 pass (was 17).** r_SL, norm_fakeD_CC-comb_mu and theta_fakeTracks_mu now pass. Failing:
- nu_nonres: mean −0.44, width 0.58 (at its bound 1; 98 toys at 1, 25 at 0, 77 between). The toys show that the
  data barely constrain it: spread of the fitted values 0.90 (censored-Gaussian fit), close to its prior width 1, not
  the tuning's HESSE error 0.153 taken at the limit (that error would put no toy at 0). Where it ends is set mostly
  by the prior draw (corr 0.66). A pull criterion is not meaningful for it.
- r_bg: −0.38 ± 0.08. Toys with nu_nonres fitted at 1: +0.03 ± 0.11 (unchanged after correcting for the prior
  draws); toys below 1: −0.77 ± 0.09 (at 0: −1.46). Corr with the nu_nonres pull +0.44. So r_bg is unbiased when
  nu_nonres is at its bound, as in the data fit, but the tuning's r_bg error (0.039, with nu_nonres at its bound)
  does not contain the r_bg shift of about −0.8 σ when nu_nonres moves off 1: the open item "nu_nonres coupling
  missing from the tuning covariance" now measured.
- norm_fakeD_WC-comb_mu: −0.22 ± 0.07, not from nu_nonres (corr −0.03). All four norm_fakeD are negative (−0.15,
  −0.09, −0.16, −0.22), correlated in the toys (0.56-0.67): common mean −0.15 ± 0.06 (2.5 σ; χ² 10.4 / 4, p 0.035).
  Candidate: mc-template-bias.
- k_etapipi +0.45, s_gap +0.26 (near their lower limits; 60 and 35 toys at the limit). Truncation at the limit gives
  +0.29 and +0.12 (per-toy errors; HESSE errors the same); excess +0.17 ± 0.06 (3.0 σ) and +0.13 ± 0.07 (1.9 σ),
  not from the prior draws. Fewer toys at the limit than truncation predicts (79 and 42). The values above the limit
  are skewed, so an asymmetric likelihood is possible; telling it from a real bias needs scans or refits.
**V2 deviance.** The data deviances are the same as before in all 8 terms (same tuning). Fails WC-comb_sb_e (328.0
vs 221.1 ± 21.7; no toy above 301) and WC-comb_sb_mu (286.3 vs 191.6 ± 18.5; toy max 252). CC-comb_win_mu
p = 0.010 now passes exactly at the threshold (0.005 before): a statistical change, not from the fixes.
**Timing.** 6 toys per job as planned.
**Open (to decide):** how the real nu_nonres uncertainty enters 5b and the SR templates (the at-limit HESSE error
understates it); the norm_fakeD and k_etapipi / s_gap left-overs (mc-template-bias study); the V2 sideband terms.

### work-parallel: how long work is run (AGREED 2026-12-16, user)
**Context.** On 2026-12-16 test suites and toy studies ran for up to 4 hours; they were started with `nohup` and
checked with `sleep` + `tail`, which added up to 10 minutes per check and ran one long suite per process.
**Decision (user 2026-12-16).** "The long jobs should be tracked as background tasks and it would be nice to split
big tasks to multiple small tasks and spawn agents to run multiple tasks at the same time for best efficiency (if it
is possible and the work doesn't require to run tasks in order), we should not wait for hours to get results."
**Rule.** Long jobs run as tracked background tasks (the result is picked up when they end). Big tasks are split into
small independent pieces (one test file or test group per task, toys in batches) run at the same time, with agents
where the work allows; only what depends on an earlier result runs in order. The container has 4 CPU cores, so CPU
jobs beyond 4 at once queue rather than speed up. **Now in:** NEXT_SESSION.md (working rules; also the python3 rule).

### model-size: keep the model small (AGREED 2026-12-21, user)
**Decision (user 2026-12-21, in another thread of the project).** "I want to make sure our model doesn't grow too big,
i.e. try to keep the number of parameters small and only keep parameters for good physics reasons. We can add or tune
parameters until the model works for both regions and most of the tests and then try to trim down the unnecessary
parameters." **Rule.** A new parameter needs a physics reason; once the model passes V4 and most checks, a trim stage
removes or merges what the data do not need (first candidate: θ with k_pv, b6-dplus-code; test: σ_post / σ_prior).
**Now in:** NEXT_SESSION.md (working rules).

### lognormal-tilt: the toys' log-normal prior tilted in ln x (IMPLEMENTED 2026-12-16, user)
**Context.** Found during nu-bound (see the paragraph there): the toys shift each prior by a linear term
−(g + 2u)(x − x₀), exact for a Gaussian. r_bg's prior is log-normal, (ln x / σ)² with σ = ln 1.86, which grows more
slowly than any line; with g + 2u > 0 the toy objective falls without limit as r_bg → ∞ (16.5 % of the real toys).
**Decision (user 2026-12-16: "Yes, implement the r_bg log-space prior fix!").**
**What changed** (`scripts/tools/bbbar_fit.py`, toys only).
- `Objective.log_prior_names()`: fitted parameters with a 'lognormal' prior (now r_bg).
- `recentre_prior(..., log_priors=True)`, `prior_half_hessian(..., log_priors=True)` and
  `toy_prior_shift(..., log_priors=True)` step, tilt and draw those parameters in ln x: the toy prior is
  (ln x / σ)² − (g + 2u)(ln x − ln x₀), with g the gradient in ln x; its minimum is at x₀·exp(uσ²) and it grows
  as x → ∞ for every u. The prior measurement is drawn in log space, u ~ N(0, 1/σ²) from the half-Hessian in ln x.
- `toys_at(log_priors=True)` is the default; other callers (5b, scans) keep `log_priors=False` (no change). Toy rows
  record `log_priors`; 10's `load_parts` stops on toy files without it ("nu-bound / lognormal-tilt"); 10's JSON
  lists the decision.
**Tests (2026-12-16).**
- Mechanics: half-Hessian of r_bg in ln x 2.596626 = 1/σ²; other entries unchanged. 200 random draws: none with an
  unbounded prior, minimum at x₀·exp(uσ²) in all.
- New `test_log_prior_toys` (test_bbbar_fit): the same, the prior increasing at r_bg = 10², 10⁴, 10⁸ × x₀ for
  u = −1.5 … 2.5, the old linear tilt unbounded (shown), `toys_at` records `log_priors`. `test_merge_refuses_old_toys`
  extended to files without `log_priors`.
- Synthetic toys at nu_nonres = 1 with prior draws (40 each, 240 s limit, 4 jobs at once): log → 0 time-outs, 40
  valid, median 41 s, max 64 s per toy; linear → 12 time-outs, 27 valid. r_bg pull (log) mean −0.10, sd 1.34: as
  expected when the prior alone fixes r_bg (log-normal fitted value, error in x: mean −0.34, sd 1.34, median 0);
  in the real toys the data fix r_bg (error 0.039 against a prior width of ~0.6), so its pull is not affected.
- Review (workflow 2026-12-16; math and plumbing): no findings.
- Suites (pytest, 4 workers, work-parallel): fit 12, toys 8, tuning 23, model 20, diagnostics 28, b2luigi 3: 94
  passed in 24 min. test_v1_toys 461 s (was the slowest; ~2 h of the tuning suite before), test_v1_toys_b2luigi
  639 s (stopped after 3 h 50 min before): the b2luigi suite now completes.
**For the analyst.** The real toys must be rerun (old files are refused). Measured 1301 s per toy (quasi), so
`--per-job 6` gives jobs of ~2.2 h.
**Now in:** PART_B_PLAN.md section 14; scripts/README.md (tests, the parallel command).

### nu-bound: the toys' prior of a parameter at a hard bound (IMPLEMENTED 2026-12-16, user)
**Decision (user 2026-12-16: "yes, implement the proper nu_nonres prior at the limit").** Option (b) of
qlfix-run-1216 (option (a): nu_nonres fixed at 1 in the toys).
**What changed** (`bbbar_fit`, used by the toys only; 5b and `fisher` unchanged):
- `Objective._bound_side(at, n, step)`: whether the prior is finite on both sides of `at` or only on one.
- `recentre_prior(..., inside=True)`: a parameter on a hard prior bound gets the tilt from the one-sided
  (second-order) derivative from the inside, so its prior is centred at the generating point like every other.
- `prior_half_hessian(..., inside=True)` and `toy_prior_shift(..., inside=True)`: its curvature from one-sided
  differences, so it is drawn too (u ~ N(0, 1/σ²) for nu_nonres: the toy prior's minimum is at 1 + u, cut at 1).
- `toys_at(bound_priors=True)` (default) uses all three; `bound_priors=False` gives the old toys. 10's merge JSON
  records it (`priors`, decisions `nu-bound`).
- Adding nu_nonres to the draw changes every toy's prior draws (one more normal per toy): the new toys are not the
  same draws as before.
**Tests (2026-12-16).**
- New `test_bound_prior_inside` (test_bbbar_fit): one-sided half-Hessian 1 (σ = 1), no coupling, the other entries
  unchanged; draws mean 0, sd 1; the toy prior's minimum at 1 + u for u = 0, −0.4, +0.3 (1, 0.6, 1); without inside:
  no tilt, no draw, non-finite row as before.
- Synthetic toys generated with nu_nonres = 1 (50 each, no prior draws): new → nu_nonres fitted at 1 in all 50; old
  → at 0 in all 50 (pull −1.28). All 100 valid. The synthetic sample has no sensitivity to the nu_nonres coupling
  (r_bg, k_dds, s_gap return exactly to the generating values), so the effect on r_bg shows only in the real toys.
- With prior draws, 13 of 40 new and 4 of 35 old synthetic toys hit the 240 s limit: see lognormal-tilt.
- Review (workflow 2026-12-16): no error in the derivatives or the draw. Two gaps, fixed: (1) 10b skips jobs whose
  CSV exists, so the old toys would have been merged and labelled nu-bound: each toy row now records
  `bound_priors` and its prior draws `prior_u_<p>`, and 10's `load_parts` stops on files without `bound_priors`
  (new `test_merge_refuses_old_toys`); (2) a test that `toys_at` passes the setting on, and the lower bound
  (nu_nonres at 0: curvature 1, tilt 0, prior minimum at max(u, 0)).
- Suites (pytest): test_bbbar_tuning 23 passed (1 h 58 min; test_v1_toys slow, lognormal-tilt), test_bbbar_fit 11,
  test_bbbar_toys 8 passed; test_bbbar_b2luigi NOT COMPLETED: stopped after 3 h 50 min (its synthetic toy jobs hit the r_bg runaway, lognormal-tilt; one job ran 29 min for 2 toys); rerun after lognormal-tilt: passed (see there).
- The synthetic toy tests are slower now: adding nu_nonres to the draw changed the draws, and 4 of the first 5 toys
  of the test seed get an unbounded r_bg prior (2 of 5 before), see lognormal-tilt.
**lognormal-tilt (FOUND; IMPLEMENTED 2026-12-16, see its entry).** The toys randomize a prior by adding −(g + 2u)(x − x₀) to its penalty (exact for a
Gaussian). r_bg's prior is log-normal, (ln x / σ)², which grows more slowly than any line, so when g + 2u > 0 the
toy objective falls without limit as r_bg → ∞. Real tuning: g = −9.6, u sd 4.9, so 16.5 % of the toys. In the real
toys the data term (quadratic, r_bg error 0.039) keeps the fit at the local minimum (fitted r_bg 0.34-0.55 in all 200
toys). On the small synthetic sample r_bg is barely constrained: a traced toy ran r_bg to 1619 and the objective to
−10¹¹. This, not slow Minuit restarts, is the likely cause of the 9 time-outs in the bb-bias-fix synthetic study and
of the long synthetic test_v1_toys. Fix options: tilt and shift a log-normal prior in ln x (the measurement drawn in
log space; toys only); or an upper fit limit for r_bg.
**Now in:** PART_B_PLAN.md section 14; scripts/README.md (tests).

### qlfix-run-1216: the reruns after the quasi-likelihood fix (checked 2026-12-16; analyst commit 5a2ecd6)
**Checked** (independent recomputation, workflow, verified): every merged number reproduces from the job files and
point tables. The commit message omits 5b, but its outputs are new and match the new tuning (7 used them).
**Tuning (mx; bins the same pattern).**
- Estimator quasi; 4 rounds (shift 2.6 × 10⁻⁴); valid, usable, closure passed, one MIGRAD attempt.
- Goodness of fit (BB-lite deviance + prior) 2076.0 (old 2058.1); data part +36.3, prior −18.3. Expected: the old
  fit minimized this deviance.
- The values moved by about minus the old toy bias: N1 +1.31, a +2.24, r_SL +2.09, r_bg +1.24, theta_qq_CC-comb_e
  −2.08 (old σ); theta_qq_CC-comb_e 4.93 → 3.83 (predicted ≈ −1.3). χ² of the shift minus the prediction 1.7 for 23
  parameters (3.8 when the new toy biases are added).
- Errors 0.93-1.08 × old, except s_gap 0.87, k_etapipi 0.82, nu_nonres 1.13. Now near a limit: k_dds, k_etapipi,
  s_gap; nu_nonres still at its bound 1.
**Downstream.** 5b validation passes (SR miss ≤ 0.97 %); 5b σ / HESSE 0.93-1.15. SR nominal yields −0.28 % (e
window), −0.37 % (μ window); the p\*_D form NP shrank 7-21 % and is still the largest. Cut scan: same conclusion
(lgb_comb, no sig_prob cut; the analyst's grid had 20 cuts instead of 40). WC-tight: comb after / before 0.631 (e)
and 0.649 (μ) window. 5b, 7, 8, 9 do not record the tuning's estimator (only the file name).
**V1 toys.** 200 valid, all quasi (3-6 rounds, mean 3.3). 17 of 25 pass (old: 3). Failing:
- nu_nonres −0.85 (toy mean 0.36; 69 toys at 0, 18 at 1). Cause: the toys are generated at its hard bound 1, where
  `recentre_prior` gives no tilt and no draw, so its half-Gaussian prior (centre 0) pulls every toy down (expected
  ≈ 0.375 from the toy information).
- Through correlations (toy corr(r_bg, nu) = +0.40; the tuning's covariance has ≈ 0 because nu_nonres is at its
  limit): r_bg −0.81 (bias at nu = 1 from a fit against nu: −0.01 ± 0.13), r_SL +0.27 (−0.19 ± 0.16),
  norm_fakeD_WC-comb_mu −0.29 (−0.01 ± 0.16), norm_fakeD_CC-comb_mu −0.21 (−0.05 ± 0.15). r_bg's lognormal prior
  adds only ≈ −0.01 (simulated).
- Not from nu: theta_fakeTracks_mu +0.21 ± 0.07 (prior-dominated; possibly a fluctuation, the toys do not store the
  prior draws); k_etapipi +0.50 and s_gap +0.28 (58 and 27 toys at their lower limits; more than truncation gives).
- Correction to bb-bias: "same bias with nu_nonres at its bound or not" does not hold for r_bg (old toys at nu = 1:
  −0.83 against −1.31 overall).
**V2 deviance.** Fails WC-comb_sb_e (328.0 vs 221.0 ± 21.8, z 4.9), WC-comb_sb_mu (286.3 vs 191.6 ± 18.4, z 5.1)
and CC-comb_win_mu (p = 0.005, z 2.2 as before; old p = 0.010). The sideband tensions remain with the unbiased fit:
a model question, not the estimator. Summed toy data deviance 1656.6 (old 1635.7); the BB-lite deviance + prior per
toy is unchanged (1706.9 vs 1708.7): deviance moved from the prior to the data part, as in the data.
**V2 scans.** 557 points, all valid, reference = the tuning's 2077.4859; all 25 pass (σ 0.971-1.081 × HESSE);
k_etapipi now passes (σ_hi 0.995, old 0.54). nu_nonres one-sided and linear.
**Open (to decide):** the nu_nonres toy setup (tilt at the bound, or fix it in the toys); the nu_nonres coupling
missing from the tuning covariance (5b, SR templates); the V2 sideband terms; mc-template-bias.

### bb-bias-fix: the tuning fits with a quasi-likelihood (IMPLEMENTED 2026-12-16, user)
**Decision (user 2026-12-16: "yes, implement the quasi-likelihood fix and test it with toys").** Candidate (a) of
bb-bias.
**What changed.**
- `bbbar_fit.Objective` has an `estimator`: 'quasi' or 'deviance'.
  - `freeze_variance(p, data)` holds the bin variance V at p (V = ν + MC Σw² + continuum shape term, as in the
    deviance; the 'shape' terms scaled to the data total).
  - `quasi_terms` gives α Σ (n − ν)²/V with that held V. `objective` is what Minuit minimizes.
- `minuit_fit` with 'quasi':
  - holds V at the start, fits, holds V at the result, and repeats;
  - stops when no free parameter moves by more than `QL_TOL` = 10⁻³ of its HESSE error (at most `QL_MAX_ITER` = 20
    rounds; a round without finite HESSE errors does not count as converged);
  - the result then solves Σ Jᵀ (n − ν)/V(θ) = ½ ∇prior, whose data part has mean zero at the truth. 5b's
    Gauss-Newton step solves the same equation.
  - HESSE of the last round gives the covariance (Jᵀ V⁻¹ J plus the prior).
- The result records `estimator`, `ql_iterations`, `ql_shift`, `ql_converged` (valid needs it) and `gof_deviance`.
  `deviance` is the minimized sum; `gof_deviance` is the Barlow-Beeston-lite deviance at the result.
- `5_BBbkg_tuning.py`:
  - `--estimator quasi|deviance`; the default comes from `bbbar_settings.json` (`"estimator": "quasi"`).
  - The JSON records it in `config.estimator` and in the status fields above. A fit that did not converge is marked
    not usable.
  - The per-term `deviance_after` (V2's data value) stays the Barlow-Beeston-lite deviance.
  - The p\*_D form table and plot compare `gof_deviance` (review: the minimized sums hold different V per form, so
    they are not comparable).
- `bbbar_io.tuning_objective` reads the estimator back, so the toys (10, 10b) and the scans (11) fit as the tuning
  did. A tuning JSON without it (before 2026-12-16) reads as 'deviance'.
- Scans of a quasi tuning hold V at the tuned point and profile the quasi-likelihood sum; their reference is the
  tuning's `status.deviance`.
**Tests (2026-12-16).**
- New `test_quasi_likelihood` (synthetic tuning, 80 s):
  - the tuning converges in 2-20 rounds and is usable;
  - Gauss-Newton step at the result < 0.01 σ;
  - mean data score at the truth over 150 fluctuated toys, in units of its error: quasi 0.2, 1.3, 0.8, 1.1; old
    deviance 22, −4.3, −2.8, 8.7 (N1, norm_fakeD_CC-comb_e, theta_qq_CC-comb_e, a);
  - the 'deviance' estimator still runs one fit; no held V → error.
- Suites (2026-12-16, pytest): test_bbbar_tuning 22 passed (test_pd_shapes_one_run first failed: `run` passed the
  estimator as the last positional argument of `_run_form`, which the test's planted failure reads as the form
  name; now passed by keyword; rerun alone: passed); test_bbbar_fit 10, test_bbbar_model 20, test_bbbar_toys 8,
  test_bbbar_diagnostics 28 passed; test_bbbar_b2luigi 3 passed (1 h 20 min). Warnings: library deprecations only.
**Toy study (synthetic tuning, 2026-12-16).** The same 55 toys (fluctuated templates, prior draws) fitted with both
estimators. 9 toys hit the 240 s time limit in both (the same toys; slow Minuit restarts on this small synthetic
sample; the 200 real toys were all valid). 46 valid quasi toys, 45 valid in both:
- quasi, 5.2 rounds on average (4-8): pull means within ±0.27 for 19 of the 22 parameters not at a limit;
  theta_qq_CC-comb_mu +0.36 ± 0.14, theta_fakeTracks_mu −0.36 ± 0.14 (2.6 σ each, the largest of 22) and r_bg
  −0.43 ± 0.10 (identical with both estimators, width 0.66: set by its prior). Widths 0.85-1.18.
- old deviance on the same toys: N1 −12.3 (median −11.4), r_SL −2.5, norm_fakeD_CC-comb_e +2.2, theta_qq +0.5 …
  +1.5, and the norm_fakeD WC / μ pulls run away in some toys (HESSE errors collapse).
- Time per toy: 62 s (quasi) vs 59 s (old) on this sample.
- At their limits in both (pull not meaningful): nu_nonres, k_etapipi, s_gap.
**Review (workflow 2026-12-16).**
- Fixed: the p\*_D form comparison used the minimized sum; a round with NaN HESSE errors could count as converged.
- **mc-template-bias (FOUND, to study).** ν and J = ∂ν/∂θ come from the same weighted MC. For a normalization,
  E[J (n − ν)] = −s Σw² per bin, so the MC statistics of the templates bias the fit. The reviewer's one-parameter
  model (50 bins, ~10 MC events per bin, weight 4): quasi −0.3 σ, old deviance +0.8 σ. Our fit has MC 4 × data
  (weight 0.25), so it is likely smaller here. The V1 toys keep the templates fixed and cannot see it. A test would
  refit toys with resampled MC weights. To discuss after the reruns.
- Scans of a quasi tuning hold V fixed, so their width check tests the nonlinearity of ν(θ) only, not V(θ); the toys
  check the rest. Recorded as a limitation.
**Analyst: reruns needed.** Every tuning output changes. Order: 5; then 5b, 7, 8, 9; then the toys (10b) and the
scans (11). The samples cache fingerprint changes (bbbar_io changed), so the first prepare job runs again.
**Now in:** PART_B_PLAN.md section 14; scripts/README.md (5 `--estimator`).

### toys-scans-1216: the 200 V1 toys and the V2 profile scans (checked 2026-12-15; analyst commit de9110b)
**Checked** (independent recomputation, verified): every number in the toy and scan outputs reproduces from the
per-toy and per-point tables (≤ 4 × 10⁻¹⁶). Toys: 19 job files, 200 toys, all valid; summed toy deviance 1636 ±
55 = 1661 bins − 25 parameters, so the fluctuated reference is calibrated (toy-fluct works).
**V1** fails for 22 of 25 parameters, almost all on the pull mean: see bb-bias. Widths 0.84-1.04, except nu_nonres
0.51 and k_etapipi 0.44 (at their limits). k_d1 and theta_fakeTracks e / μ pass (their priors decide them).
**V2 deviance:** WC-comb_sb_e and WC-comb_sb_mu fail (data 5.0 and 4.3 toy σ above the toy mean, p = 0);
CC-comb_win_mu passes at the threshold (p = 0.010); the data deviance is above the toy mean in all 8 terms. To be
judged again after the bb-bias fix (the biased fit also changes the data deviance).
**V2 scans:** 564 points, all fits valid, reference deviance = the tuning's (2058.0663), no lower minimum, all
monotone; σ_lo / σ_hi 0.956-1.053 × HESSE for the 23 parameters inside their limits. Only k_etapipi fails (tuned at
its lower limit 0: no low side, σ_hi 0.54). nu_nonres passes but its profile is linear (at its upper limit 1), which
the crossing criterion cannot judge.
**Bus errors.** Several scan jobs died with SIGBUS (exit 135, 690 MB of 4 GB; analyst: no environment change). All
passed when resubmitted; nothing in the code maps files. Taken as transient.

### bb-bias: the tuning's deviance gives biased parameter estimates (FOUND 2026-12-15)
**Found** in the V1 toys (toys-scans-1216). The pull widths are about 1, but 20 parameters that are not at a limit
have pull means of −1.6 … +2.5. All normalizations that carry extra variance come out high: theta_qq +1.2 … +2.5,
norm_fakeD +0.4 … +0.85. The parameters that only move ν come out low: N1 −1.13, a −1.59, r_SL −1.15, r_bg −1.31,
pd_beta −0.96. Through correlations s_gap comes out at +1.03.
**Cause (shown twice, independently).** `Objective.deviance_terms` profiles one Barlow-Beeston-lite factor per bin with
relative width d² = e/ν², where e = variance − ν. The extra variance e = Σ s_g² Σw²_g + (δ ν_qq)² is computed at the
current parameters, and the profiled deviance has no term that pays for a larger e. At the generating point the
deviance gradient therefore does not average to zero over data sets. To leading order (verified by a one-bin Monte
Carlo) the mean gradient is Σ α [2 J e / V² − e′ / V], with V = ν + e and J = ∂ν/∂θ. So the fit raises the
normalizations whose groups carry e and pushes the ν-only parameters the other way.
- An Asimov refit has zero residuals, so its gradient is exactly zero for any e(θ). The 5b reference shift
  (3 × 10⁻¹¹) and the profile scans (parabolic, widths 0.96-1.05 × HESSE) cannot see this; only toys do.
- **Synthetic tuning, mean deviance gradient over 400 toy data sets at the generating point.** Predicted pull biases:
  N1 −3.0, norm_fakeD +0.4 … +1.9, theta_qq +0.3 … +0.8. Not changed by the prior draws, 80 % of it with plain
  Poisson toys, as large with data drawn as real data are.
- **Real toys.** A score on the 8 variance-carrying parameters, passed through the tuning's correlations, reproduces
  the observed biases (N1 −0.94 vs −1.13, a −1.51 vs −1.59, theta_qq_CC-comb_e +2.45 vs +2.47).
- **Ruled out:** the prior tilt and its draws, template fluctuation and its clipping (≤ 0.26 events per term), the
  pull definition, and the nu_nonres bound (same bias with nu_nonres at its bound or not).
**Consequence.** The data fit minimizes the same deviance, so the tuned values carry about the same bias in HESSE
units: theta_qq_CC-comb_e ≈ +1.3 of its +4.93, N1 ≈ −0.024, a ≈ −0.12. The errors and the covariance are about
right (pull widths ≈ 1; 5b σ ≈ HESSE). Everything after the tuning (5b, 7, 8, 9, toys, scans) follows the tuned
values.
**Candidate fixes (variants tested by the mean gradient on the synthetic tuning).**
- **(a) Quasi-likelihood.** Iterate the fit with the variance V held at the previous solution until it settles. The
  estimating equation is Σ Jᵀ (n − ν)/V + prior = 0, with mean exactly zero at the truth. 5b's Gauss-Newton step
  (`gn_step`) and `fisher` already use it.
- **(b) Relative width d² held at the generating point** (as HistFactory's staterror): about ≤ 0.27 σ left.
- **(c) Add Σ ln(V/ν)** (the normalization of the profiled factor): ≤ 0.22 σ left. The leading term is not fully
  removed (residual J e (ν − e)/(ν V²)).
- Holding the absolute extra variance fixed over-corrects (−0.3 … −0.5 σ).
- The V2 goodness-of-fit deviance stays as it is in every case.
**Secondary toy items** (toys-scans-1216):
- nu_nonres sits on its hard bound (1). Its half-Gaussian prior gets no tilt there, so the toy fits are pulled down
  (mean 0.49).
- In 12 toys the fit kept the first stage with nu_nonres fixed at 1; these toys count as valid.
- nu_nonres and k_etapipi are at their limits: their pull mean and width are not meaningful.

### toy-fluct: fluctuate the templates in the V1 toys (IMPLEMENTED 2026-12-14, user); per-job-hint; prepare slots 8
**Found** in the analyst's probe (probe-1214, below). In all eight terms the data's deviance (217-324, about the
number of bins, 191-224) lies far above the two toys' (124-135, spread 3-22). With 2 toys the pass/fail verdicts mean
nothing, but the gap has a cause in the design: the toys drew Poisson(ν(tuned)) from the smooth prediction ("The MC
templates are not fluctuated"), while the fit's Barlow-Beeston-lite deviance gives every bin an extra width
(MC Σw² and the continuum shape term δ). The data really scatter by that width, the toys did not. So V2 compared
the data with too low a reference, and V1's pull widths (the HESSE errors include the extra width) would come out
below 1. **Options given:** (a) fluctuate the templates in each toy; (b) keep the toys and use V2 only as a
relative check; (c) drop the toy V2. **Decision (user 2026-12-14: "Yes, implement fluctuating the templates").**
**What changed.** `bbbar_fit.toys_at(..., fluctuate_templates=True)`. Per toy and bin, μ = ν(tuned) + s z, with
z ~ N(0, 1) and s² = `Objective.variance` − ν (`toy_extra_sigma`). The data are then Poisson(max(μ, 0))
(`toy_data`). s² is the fit's whole extra variance: the MC statistics Σw² and the continuum shape terms δ (0.16-0.25
of the continuum per bin in the nominal tuning). I included δ although the proposal named only Σw²: the fit treats δ
as per-bin variance in the same way, and the toys must scatter as the fit's likelihood assumes. Toy k keeps its own
random numbers, whatever the job split. The merge JSON records `templates`. Toys made before 2026-12-14 (only the
probe's memtest toys) are not comparable.
**Check (synthetic tuning, `test_v1_toys`).** s² equals variance − ν. Without the fluctuation the draw is the old one.
The toy counts' variance is ν + s² within 3 %. At the true point, the mean deviance of fluctuated toys is about the
number of bins (185 → 190, 173 → 176). Plain Poisson toys give about 0.8 of it: the old, too low reference.
**Found by the strict test** (warnings as errors): with the fluctuated toys, Minuit tried an infinite value for a
free parameter in one synthetic toy fit. Its prior tilt is 0, and 0 × inf gave a NaN prior, so the fit saw NaN instead
of being pushed back (the deviance part was already guarded, slope-norm). `Objective.prior` now skips parameters
with zero tilt and returns inf for a non-finite value. Finite values are unchanged.
**Review and tests (2026-12-14).** Independent review: no statistical defect; two small items fixed (the per-job
hint names the 200 toys of V1; the toys-per-job row marked superseded). `test_v1_toys` with the RuntimeWarnings of
bbbar_fit and bbbar_model as errors: passed; `test_bbbar_b2luigi.py`: 3 passed. In the synthetic test, one valid toy
fit gave a pull of 2 × 10⁵ (a HESSE error near 0). One such toy breaks a parameter's pull mean and width: watch for it
in the real toys.
**per-job-hint (user 2026-12-14: "the per-job fix").** With the samples cache a toy job reads its samples in about 1 s,
so the toys-per-job rule n = loading / fit (2026-12-13) gave --per-job 1. The job now prints the n for jobs of about
2 h (`TARGET_JOB_HOURS`) and the number of jobs for 200 toys. At 663 s per toy: --per-job 11, 19 jobs.
**prepare slots (user 2026-12-14: "default 8 slots").** `--prepare-slots` now defaults to 8 (32 GB). The loading peaked
at 19.4 GB, so 4 slots (16 GB) failed.

### probe-1214: the toy probe with the samples cache (checked 2026-12-14, analyst)
`10b --toys 2 --per-job 2 --tag memtest --batch --prepare-slots 8` (4 slots failed). Loading job: Max Memory 19 391 MB
(script: peak 19.76 GB, ru_maxrss), loading 808 s, cache 0.27 GB. Toy job: Max Memory 675 MB (peak 0.71 GB), cache
read in 0.6 s, 1323 s for 2 toys (662 s per toy), both valid. The merge's verdicts (V1, V2 all FAILED) come from 2 toys
and mean nothing. Their deviance gap led to toy-fluct. The memtest outputs are not committed.

### samples-cache: load the samples once for the toy and scan jobs (IMPLEMENTED 2026-12-14, user)
**Question (user 2026-12-14).** Instead of 16 GB (4 slots) for every toy job: can the memory be reduced? **Options
given:** (a) 4 slots for every job; (b) slim the loading only; (c) prepare once: one job loads the samples, the light
jobs read a small file. **Decision (user 2026-12-14: "yes, implement the prepare-once cache for toys and scans").**
**What changed.** (1) New `scripts/tools/bbbar_b2luigi.py`: `PrepareSamplesTask` loads the tuning's samples (and the
CR data) as script 5 does, slims them to the model's columns and pickles them to
`b2luigi_work/cache/samples_<tuning tag>_<fingerprint>.pkl` (written to a temporary file, then renamed). It runs as
one LSF job with `--prepare-slots` (default 4 = 16 GB; 8 = 32 GB since probe-1214) and prints the loading time, the file size and its peak memory.
(2) Every toy part (10b) and scan side (11) requires it and reads the pickle; these jobs keep `--job-slots` (default
1). Toys and scans of the same tuning share one cache. (3) The fingerprint (16 hex digits of a sha256) covers the
tuning JSON, the loading code (`utilities.py`, `bbbar_io.py`, `bbbar_model.py`, `bbbar_settings.json`, `pdg_match.py`,
`decay_table.py`), the sample directories, and the name, size and modification time of every input ntuple and of the
other files the loading reads (the LightGBM model, the MC16 PID tables, `csv_output/b_mode_pdg_table.csv`, the decay
file and evt.pdl; the review added these and the last two code files): a change of any of them gives a new file name,
so a stale cache is not read (an input outside this list would not be noticed); each job checks the fingerprint again
and stops with a message if it differs. Old cache files are not deleted automatically (delete `b2luigi_work/cache/` by
hand). The cache is written under a temporary name unique per host and process and renamed; a failed write removes
it. Toys and scans started together for a new tuning each submit a prepare job (the second one skips the loading if
the first finished before it starts; otherwise both load, same content). `--no-cache` restores the old path (each
job loads the ntuples). (4) `bbbar_io.load_region` / `samples_of` gained `open_sample`: the tuning loaders no longer
build the open BCS sample, which they never used (same results, less memory in scripts 5, 5b, 9, 10, 11 too).
**Checks.** `test_bbbar_b2luigi.py` (stand-in LSF): one prepare job with its own slots, the light jobs with theirs, a
rerun submits nothing, `--remerge` reuses the cache; new `test_samples_cache`: round trip of the samples, the
fingerprint changes when an ntuple is touched or added, the tuning or the BDT model file changes, a wrong
fingerprint is refused, a failed write leaves no file, `utilities.py` still uses the hashed BDT and PID paths. An
independent review (2026-12-14, verified) found the missing inputs, the temporary name (only the process id) and the
leftover temporary file on a failed write; all three fixed. Test runs 2026-12-14: `test_bbbar_b2luigi.py` 3 passed (after a fix
of its stand-in `bsub`: a half-written exit code was read as a failed job, which intermittently skipped the merge;
the drivers were not affected); `test_bbbar_tuning.py` + `test_bbbar_diagnostics.py` 49 passed.
**Next (analyst).** The probe with the cache; its two logs give the prepare job's peak memory and the light job's.

### toy-mem: the toy probe exceeds 4 GB with one slot (FOUND 2026-12-14, analyst)
The first probe (`10b --toys 2 --per-job 2 --tag memtest --batch`, LSF job 71180877, queue l) was killed by LSF at
its memory limit (TERM_MEMLIMIT; 1 slot: rusage mem = 4000 MB, cgroup limit 4 GiB; Max Memory 4096 MB) after 71 s,
while loading the second of the four sample sets (e WC-comb, after e CC-comb with 841 381 candidates): the toy code
never ran. Next: the probe with `--job-slots 4`, which prints the peak memory; the profile scans (11) load the same
samples plus the CR data and take the same option.

### rerun-1214: reruns of 5b, 7, 8, 9 after tuning-objective and slope-norm (checked 2026-12-14; analyst commit 07b119f)
**Checked** against the previous outputs (07b119f~1), every number verified twice. The diff mixes three code changes:
tuning-objective (5b, 9), the 5b-relin-run prior recentring of the validation refits (4e31285; the previous 5b output
predates it) and template-binning (4e31285; the previous 7 output predates it); slope-norm changes no value at the
tuned point (8: 8 values differ by 1-2 ulp, ≤ 3.4 × 10⁻¹⁶ relative; 5b and 7 nominals identical).
**5b.** Tuned point, SR binning and SR nominal yields identical; 20 kept c eigen-NPs at 97.49 % (was 97.48 %). The
propagated parameter σ rise 0.1-4.6 % (21 of 24), pd_kt +13.4 % (0.0817 → 0.0926: Σw² now frozen where the mx
factor is 1), eps and pd_beta −2 %; ratio to HESSE 0.73-1.15 (pd_kt 1.11, N1 1.08; eps 1.15 and k_etapipi 0.73 as
before). SR σ_c (comb + hadB, % of the yield, win e / μ): 1.152 / 1.643 → 1.165 / 1.661; parameter block 1.037 /
1.130 → 1.075 / 1.170. **Validation now passes:** reference shift 1.52 → 3 × 10⁻¹¹ (target < 10⁻⁴), SR miss 5.8 /
7.0 / 3.4 % → 0.97 / 0.88 / 0.34 % (V1: ≤ 5 %); the 5b-relin-run validation item is closed (cause: the recentred
prior).
**7.** Parameter block of the templates equals 5b's (win e / μ 1.075 / 1.169 % vs 1.075 / 1.170 %), c block 1.094 /
1.598 vs 1.096 / 1.600 %; the template yields equal the 5b NP-file nominal (the 5b `_yields.csv` is up to 0.47 %
lower: it masks SR bins with < 10 expected events); the p*_D form NP on hadB stays the largest single BBbar NP
(−4.48 / −3.72 %). Individual eigen-NPs rotate or flip sign between runs (40 rows): compare only block sums.
**8.** Unchanged (only the date; rounding at 10⁻¹⁶).
**9.** Yields identical; σ_par +2.8 to +4.1 %, σ_c +0.1 to +1.7 %, σ_tot +1.7 to +3.6 % relative; reference cut
1.663 → 1.698 %. cutscan-run still holds: no sig_prob window lowers σ_tot; comb 0.5 → 0.3 gains 0.057 points (was
0.052); keep lgb_comb, no sig_prob cut. (Correction to cutscan-run: its σ_c range was 1.236-1.388 %, not 1.24-1.32 %.)
**To watch:** pd_kt's propagated σ is now 11 % above HESSE; compare with the profile scan and the toys.

### slope-norm: the PYTHIA slope normalization in log space (DONE, user 2026-12-13)
**Found** in the toy tests: `RuntimeWarning: invalid value encountered in multiply` at `bbbar_model.slope_norm`
(code of 2026-12-02). The slope `a` has no fit limit (weights stay positive); for a > ~118 `exp(a n)` overflowed
(n ≤ 6) and an empty generator slot gave 0 × inf = NaN, so the weights, the deviance and that fit point became NaN
(a fit trying such an `a` failed instead of being pushed back). **Fix (user 2026-12-13: "Yes").** New
`ModelWeights.slope_log_norm`: log ⟨exp(a n)⟩ over the filled slots with the maximum taken out; the weights use
exp(a n − log norm). Same values for ordinary `a` (checked a = −3 … 2: equal to 2 × 10⁻¹⁶), finite for any finite
`a`; `slope_norm` kept (exp of the log; inf instead of NaN for huge `a`). No rerun needed: outputs of fits that
never reached such an `a` are unchanged.
**Same issue in the p*_D forms** (found by rerunning the toy test with the warning as an error): the power form
p^k exp(−λp) and the physics form p^kt exp(−β m_X²) divided exp(…) by its cell average, inf / inf = NaN for extreme
parameters (`bbbar_model.py`, side weights). Same fix: `pd_power_factor`, `pd_mx_factor` = exp(log shape − log
norm) with the shared `_log_mean_exp`; script 5's shape plot uses them too. Checked against the old formulas: equal
to 7 × 10⁻¹⁶. The exp form 1 − A exp(−p/p0) cannot overflow (exponent ≤ 0) and is unchanged.
**Real overflow at extreme parameters.** With the warning as an error the toy test still failed: in the synthetic
test the toy fits ran along a nearly flat direction of the physics form, `pd_kt` ≈ 80-200 with `pd_beta` ≈ −105 (over
the narrow synthetic p*_D range kt ln p and β m_X² nearly cancel), where single event weights exceed the float range.
**Guard:** `Objective.deviance_terms` returns inf for a term with a non-finite ν or a non-finite result (variance, Barlow-Beeston width Σw²/ν² for ν ~ 10⁻¹⁵⁰, log1p of a rounded μ < 0 at such points), as for ν ≤ 0; finite terms are computed exactly as before, and the floating-point warnings of such points are not raised; the
Minuit wrapper never starts MIGRAD from an infinite deviance, so the fit is pushed back instead of seeing NaN.
No model change. On the real nominal tuning (pd_kt = 0.80 ± 0.08, pd_beta = 0.164 ± 0.013, `_nominal_mx.json`) the data constrain the form; the
toys and scans will show whether a toy runs off (the toy merge counts invalid fits).

### CLEAN-2: remove old scripts, notebooks and duplicate outputs (DONE; asked items kept, user 2026-12-13)
**Context.** User 2026-12-13: "Please also remove old, no longer needed files and scripts. Does the new script 11
replace any old script? if so, should we remove the old one?". Inventory of every tracked file: removed only what no
code, notebook or current doc reads and what a newer file replaces or duplicates; each candidate checked a second
time for a reason to keep it. Git history keeps everything.
**Script 11 replaces nothing.** There was no profile or likelihood scan before it. `9_BBbkg_cut_scan.py` is a BDT cut
scan, `scripts/mc_truth/p32_prior_scan.py` a prior scan of decay-file inputs, `5_BBbkg_tuning.py --minos` / `--toys`
other checks; `Fit_toys/FitToys_b2luigi.py` runs the SR pyhf toys (kept, v1-toys-b2luigi); the MINOS intervals of
`Old_scripts/5_BBbkg_weights_optuna_minuit.py` belong to the old model (replaced as a whole by script 5, M6.1).
**Removed (56 files).**
(1) `Old_scripts/`: 12 MC14ri-era or old-tuning scripts, none referenced, most broken (helpers gone from
`utilities.py`): `1_Apply_DecayHash`, `2_Prepare_Training_Samples`, `3_BDT_Grid_Search`, `4_AG_Training`,
`4_BDT_Training`, `5_XGBoost_Multiclass_Training`, `5_XGBoost_Multiclass_Tuner`, `6_Add_Labels_or_combine`,
`7_Split_Templates_Tests`, `8_Save_Templates_root`, `9_BBbkg_weights_optuna_MLE`, `9_BBbkg_weights_optuna_chi2`
(replaced by scripts 2-4, the training-set notebook, `fitting.create_templates_new` / script 7, script 5).
(2) `Recon_scripts/Old_scripts/` (3 files: separate wrong-charge e, μ, wrong-charge μ steering): `Recon_scripts/2_Reconstruction.py`
reconstructs all of them; only the stale `submit_local_jobs.sh` named them.
(3) `BDTs/MVA_performance_comparison.py` (MC14ri basf2_mva comparison; inputs not in the repo).
(4) `Notebooks/3_fitting_cabinetry_1d_SR.ipynb` (broken: `create_templates` gone; inputs missing; the 2D notebook
replaces it; README.md updated) and all 9 notebooks of `Notebooks/Old_tests/` (none referenced; inputs deleted in
OUT-CLEAN or missing; folder whitelist removed from `.gitignore`).
(5) Duplicate tuning runs (same parameters and deviance, byte-identical `_terms.csv`): `bbbar_tuning_kinematic-3d_CC+WC_run1+run2_<run>.json`,
`_terms.csv`, and the two PDFs in `plots/bbbar_tuning/` for run = `mx_mx` (= `_nominal_mx`), `mx_bins` and
`shapes_bins` (= `_nominal_bins`), `shapes_exp` (= the B4-run1 plain-tag file), `shapes_exp-free` (= `_freep0`,
B4-run2), `shapes_none` and `shapes_power` (= `_mx_none`, `_mx_power`: kept so the B4-run4 set stays whole). The
summaries `_shapes_shapes.*` (B4-run3) and `_mx_shapes.*` (B4-run4) stay.
(6) `BBbkg_weights/bbbar_cutscan_quicktest.csv`, `.json` (2-file test of script 9; the full scan replaces it; the
remark in cutscan-run stays as history).
**Kept on purpose.** `Old_scripts/5_BBbkg_weights_optuna_minuit.py` (docs cite it; "decide about Old_scripts/" waits
for piece 5); the 2D c-NP JSON, yields and validation CSV (BBBAR_FIT.md section 10 still cites them as current: drop
after that section moves to the 3D nominal run); `scripts/plot_soft_D_issue.py` (only generator of the kept
`soft_D_issue_overview.pdf`; runs).
**Asked (user's call).** `BDTs/XGBoost/BDT_multi:softprob.json` and `BDTs/LightGBM/eval_result_v1.json`, `_v2.json`
(kept in OUT-CLEAN as "not clearly tied to a deleted model"; v1/v2 are the training history of the deleted multiclass
v1/v2, the XGBoost model's training script is now removed: recommend removing);
`Recon_scripts/1_Reconstruction_test.py` and `submit_local_jobs.sh` (stale names and MC15ri paths; update or drop);
`csv_output/corr_table_sigMC_e.csv` (a live notebook rewrites it); `plots/bdt_cut_optimization/n_minus_1.pdf`,
`efficiency_candidate.pdf` (their save calls are commented out in the notebook); `MC16_sys_tables/slow_pi0/` (12
tables nothing reads; maybe for the pending π⁰ weights); `docs/NEXT_SESSION.md` (state 2026-12-05, out of date, but the
only home of the working rules: rewrite it).
**Decision (user 2026-12-13: "I would keep all 5 items in my call").** All five asked items stay as they are: the
XGBoost model and `eval_result_v1/v2.json`, `1_Reconstruction_test.py` and `submit_local_jobs.sh`, the corr table and
the two Part A PDFs, `MC16_sys_tables/slow_pi0/`, `docs/NEXT_SESSION.md`. CLEAN-2 closed.

### tuning-objective: toys, scans, 5b and the cut scan rebuild the tuning's exact objective (FOUND and DONE 2026-12-13)
**Found while testing the scans.** On the synthetic test tuning, the objective rebuilt from the tuning JSON gave
deviance 967.98 at the tuned point, the tuning 962.54 (data and prior identical; every term 0.2-1.6 higher). Cause: the
Barlow-Beeston-lite MC variance (Σw², `Objective._sumw2`) is computed once when the objective is built, with the model
weights at the start values; script 5 builds at the default starts (pd_A = config `pd_a_start`), the toys
(`10_BBbkg_toys.build_objective`, v1-toys) and the scans built with the tuned values as start. **Fixed** for the toys
and scans: `bbbar_io.tuning_objective` builds at the tuning's start values and then moves θ0 to the tuned values;
the rebuilt deviance now equals the tuning's to 10⁻⁹ (test `test_profile_scans`). Effect: the V2 deviance reference of
the toys now uses the objective the data fit minimized (before, the toys' deviances came from a slightly different
objective than the data deviance they are compared to). **Open question (not changed).** `5b_BBbkg_c_propagation.py`
(`--linearize-at tuned`, 5b-relin) and `bbbar_cutscan` also build with the tuned values as start, so their Σw² uses the
tuned model weights, not the tuning's start weights. For a linearization at the tuned point that may be the better
choice, but it is not the objective the tuning minimized; size on the real tuning unknown (θ_qq e moved to +4.9).
**Decision (user 2026-12-13: "Go with your recommendations!").** 5b and the cut scan use the tuning's exact objective
as well: `bbbar_io.tuning_settings` returns `start_over` (pd_A = config `pd_a_start`), `bbbar_io.move_to` moves a
built objective to the tuned values; 5b builds at `start_over` and moves to the tuned values with `--linearize-at
tuned` (with `start` it stays at the start values, now with the tuning's pd_A start), `bbbar_cutscan.evaluate`
builds at `start_over` and moves to the tuned values. Tests `test_5b_relinearize`, `test_5b_follows_tuning`,
`test_cut_scan`, `test_sr_templates` rerun. **Analyst reruns needed:** 5b → 7 → 8 in this order (the c-NP
uncertainties and the SR templates may change slightly); the cut scan (9) is independent and can run in parallel.

### scans: profile scans of the tuning's parameters, on LSF with b2luigi (IMPLEMENTED; thresholds AGREED, 2026-12-13)
**Context.** Deferred check (4); ladder V2 (AGREED 2026-12-13) asks for "profile scans with one minimum,
near-parabolic within ±1 σ" without numbers. User 2026-12-13: "I agree with your thoughts about using b2luigi in
other scripts like the profile scans, could you implement that?". **Done.** `scripts/tools/bbbar_scans.py` and the
driver `scripts/11_BBbkg_profile_scans.py` (analyst; CR MC and CR data, as the tuning; SR not read). Every free
parameter of the tuning (or `--params`) is held at tuned + k × HESSE, k = ±0.25 … ±3 (points outside the data fit's
limits dropped), the others refitted with `minuit_fit` (the data fit's procedure and limits); each side runs outward,
each point from the previous fit; Δ = deviance − deviance at the tuned point of the same objective (data, priors,
BB-lite). One b2luigi job per parameter and side (25 parameters: 50 jobs, up to 12 fits each), the merge on the
submitting machine; the same LSF options and file rules as 10b (`--queue`, `--job-slots`, `--dry-run`, `--batch`,
rerun, `--remerge`; job files and logs in the ignored `b2luigi_work/scan_<tag>/`). Outputs `bbbar_scan_<tag>_points.csv`,
`_summary.csv`, `.json` and a US Letter PDF in `Notebooks/Plotting/plots/bbbar_scans/` (whitelisted). The JSON checks
that the scan's objective gives the tuning's deviance at the tuned point (else the inputs or code changed).
**Thresholds (proposed with the tool, AGREED by the user 2026-12-13: "Go with your recommendations!").** Per parameter: no point below the tuned deviance by more than 0.01 (else a
lower minimum exists); Δ never falls by more than 0.01 going outward (one minimum); the Δ = 1 crossing on each side
(linear in √Δ, exact for a parabola) within 1 ± 0.2 of HESSE (near-parabolic); a side cut by a fit limit before Δ = 1
is flagged and not judged; every point's fit valid. Parameters at or near a limit are flagged, not exempted.
`--sigmas` sets other points (tag suffix `_k<hash>`; a parameter subset adds `_<name>` or `_<n>par<hash>`; the job
files sit in a folder named by the point set; a merge JSON of another subset or point set stops the run unless
`--remerge`). Review 2026-12-13 fixed: default points passed to the jobs as plain numbers (were unreadable
`np.float64(...)`), name collisions of subsets / point sets, a limit side that already showed |k| ≥ 1.2 with Δ < 1
is judged (fails) instead of exempted, no recorded limits → default limits. Tests: `test_profile_scans` (constructed profiles; a real side
scan reproduces the tuning's deviance), `test_profile_scans_b2luigi` (two jobs through stand-in LSF equal the scan run
in-process). **Not yet run** by the analyst.

### toys-per-job: number of toys per job from the measured times (2026-12-13)
**Context.** User 2026-12-13 asked whether 25 toys per job is best, suggesting that loading and fitting take similar
times in a job. **Answer.** A job lasts L + n f (L loading, f per toy). n ≈ L / f makes the two equal: each job takes
about 2L and the farm spends at most twice the fitting time; smaller n finishes sooner when slots are free but
repeats the loading (time and memory) more often; larger n wastes less but runs longer (queue run limit). L and f
are not known for the real samples: the probe job (now 2 toys) prints both and the n that balances them
(`10b`: "timing: loading L s, f s per toy -> --per-job n"); 25 stays the default until then. The toys do not depend
on n.

### v1-toys-b2luigi: toy jobs on LSF with b2luigi; the old pyhf toy script updated (DONE, user 2026-12-13)
**Context.** User 2026-12-13 pointed to the old `Fit_toys/FitToys_b2luigi.py` (b2luigi on the KEKCC batch system) and
asked whether the toys should use b2luigi (docs b2luigi.belle2.org, v1.3.0, read 2026-12-13); proposed: a thin wrapper,
user: "yes, write the wrapper and update the old script too", with two requirements: enough memory per job, and no
doubt about which of b2luigi's folders (parameter-named, some hashed) belong in git. **Done.**
`scripts/10b_BBbkg_toys_b2luigi.py` (analyst): `ToyPartTask` (one job: `10_BBbkg_toys.run_job` on toys
first .. first + n − 1) and `ToyMergeTask` (requires all jobs, runs `merge` on exactly their files, on the submitting
machine); `python3 scripts/10b_BBbkg_toys_b2luigi.py --tuning <json> --batch` (default 200 toys, 25 per job, queue
l); `--dry-run` lists the jobs; a rerun submits only missing jobs; `--remerge` redoes the merge. The toys are the
same as with script 10 (same functions; toy k fixed by its index). **Memory.** Every job loads the tuning's samples;
b2luigi's only LSF memory control is the slot count (`bsub -n`, `--job-slots`, default 1; on KEKCC more slots give
more memory, per the b2luigi docs); each job prints its peak memory and LSF writes Max Memory into the job log; a
one-toy probe under its own tag is the first step. No per-slot memory number is quoted here: `bqueues -l <queue>`
shows it on KEKCC. **Files.** Results at fixed names, as script 10 writes them (`BBbkg_weights/bbbar_toys_<tag>_*`,
`Notebooks/Plotting/plots/bbbar_toys/`, both whitelisted); b2luigi's `add_to_output` is not used. Everything of
b2luigi's own (logs, executable wrappers, hashed parameter folders) goes to `b2luigi_work/<tag>/`; `.gitignore`
names `b2luigi_work/`, `logs/`, `task_files/` explicitly (they were already ignored by the leading `*`); nothing there
needs unmasking. **Changes to script 10.** Job and merge files written under a temporary name and renamed when
complete (a killed job leaves no file that b2luigi would take as done; the merge JSON is written last as the
merge's completion mark); `--no-prior-draw` adds `_nopriordraw` to the default tag (such toys no longer share file
names with the nominal ones); `load_samples`, `part_path`, `merge_paths`, `merge(files=...)` factored out for the
wrapper. **Found while testing.** b2luigi builds log-folder names from the parameters and refuses a path with `/`:
the tuning path is a hashed parameter. A batch job restarts the script with `--batch-runner --task-id`; the options
that define the toys are passed on with b2luigi's `task_cmd_additional_args`. **Old script** (`Fit_toys/`, fit model
unchanged): b2luigi's files under `Fit_toys/b2luigi_work/` (were written into the current folder); `job_slots` set;
`pars_toFix` made significant (a different list reused old outputs); the merge task declared one PDF per norm
parameter including the fixed ones, so it never looked complete: now its JSON is the only declared output, plots in
the same folder; the workspace no longer loaded in `output()`; the linearity task stops with a clear message (it
passed `toy_pars` / `fit_inits`, which the part task no longer has); `--batch` etc. from the command line; defaults
of `pyhf_toys_wrapper` = the `__main__` values, so `b2luigi run pyhf_toys_wrapper -f FitToys_b2luigi.py --batch`
(new CLI) runs the same (the `workers` setting is set at module level: the CLI's default of one worker would submit
the 500 jobs one after another). Review 2026-12-13 also fixed: relative `--samples-dir` / `--wc-dir` made absolute
(the jobs start in `scripts/`); `--remerge` does nothing with `--dry-run` / `--show-output`; the merge JSON records
whether the priors were drawn. Tests: `scripts/tests/test_bbbar_b2luigi.py` (stand-in bsub / bjobs that run b2luigi's job
scripts here); the old script's dry run lists 500 jobs + merge, and a 2-toy run through the new CLI (`b2luigi run
pyhf_toy_fitTask`, 2 part jobs + merge, locally) finished: 7 pull PDFs (the 7 floating norms) and the JSON, all
under the ignored `Fit_toys/b2luigi_work/`.

### v1-toys: toys of the nominal tuning for V1 (DONE, user 2026-12-13)
**Context.** User 2026-12-13: "go ahead with the toys". The existing `--toys` of script 5 throws toys at the start
values with fixed prior centres, inside a full tuning run. **Done.** `scripts/10_BBbkg_toys.py` (analyst; MC only):
the tuning's objective (`tuning_settings`: fit model, regions, channels, runs, CR edges, continuum priors, no_prior;
the tuning's free parameters with nu_nonres) at the tuned point. Per toy k (`bbbar_fit.toys_at`, rng seeded with
(20261213, k), so any split into jobs gives the same toys): data Poisson(ν(tuned)); the prior measurements drawn
around the tuned values (`Objective.toy_prior_shift`: u ~ N(0, A), A = ½ ∇²prior, via its Cholesky factor;
`recentre_prior(shift=u)` moves a quadratic prior's minimum by A⁻¹u; parameters on a hard bound, nu_nonres at 1,
are not drawn; free parameters have none); fitted with `minuit_fit` from the tuned values. MC templates not
fluctuated. Jobs `--first K --n N` write `bbbar_toys_<tag>_<first>-<last>.csv` (valid, deviance, per-term data
deviance, value / error / pull per parameter); `--merge` checks for overlapping jobs, writes `_pulls.csv` (V1: mean
within ±0.2, width 0.85-1.15; at/near-limit parameters flagged, not exempted), `_deviance.csv` (V2: the tuning's
per-term data deviance against the toys, p = fraction of toys at or above it, pass p ≥ 0.01), `.json` and a US
Letter PDF (`Notebooks/Plotting/plots/bbbar_toys/`, whitelisted). **Found while testing.** The first prior draw used
an eigen basis of A: priors with the same curvature (the unit-width nuisances) make it non-unique, and 10⁻¹¹
rounding changed a toy's draw by up to 1.07 depending on the previous toy, i.e. on the job split; fixed with the
Cholesky factor (unique) and A computed once per job; the fits themselves were reproducible to the last digit.
Test `test_v1_toys`. **Expected.** One synthetic-toy fit ran into N1's lower limit (0.001); on the real objective
the merge flags such toys through the pull tails and validity.

### ladder: validation ladder V1-V5 with fixed criteria (AGREED, user 2026-12-13)
**Context.** Design topic 7 agreed a ladder V1-V5 with criteria fixed beforehand; the rungs were never written down
(OPEN since 2026-12-05). Proposal 2026-12-13; user: "yes, agree with V1–V5, go ahead with the toys". **Decision.**
V1 technical closure (MC): Asimov closure as now; 200 toys at the tuned point, every parameter mean pull within
±0.2 and width 0.85-1.15; 5b validation SR miss ≤ 5 %. V2 fit quality in the fitted variables (CR data): deviance per
term inside the toy distribution (p ≥ 0.01); profile scans with one minimum, near-parabolic within ±1 σ. V3
variables not in the fit (CR data): MissM2, p_D_l, nROE, D_M projections after the tuning within stat + BBbar
uncertainty (p ≥ 0.01) and no worse than before. V4 cross-predictions: CC-comb alone → WC-comb and the reverse;
Δ sets u = Δ / D; fail if |Δ| > 2 × the propagated BBbar uncertainty. V5 WC-tight at B9: frozen tuning + u, window
yield within 2 σ_tot, MissM2 and p_D_l projections p ≥ 0.01; a failure goes back to B6. In order; the simplest
physical model that passes all five is used; the model closure checks (BBBAR_MODEL section 9) stay reported.
The thresholds were proposed here (not from earlier records). **Now in:** PART_B_PLAN.md, section 13.

### template-binning: SR templates on the automatic binning of the round (AGREED and DONE, user 2026-12-13)
**Context.** User 2026-12-13: "feel free to use the auto method everywhere if applicable, instead of sticking with
MissM2 in [−2.5, 10] and p_D_l in [0.4, 4.8], but we need to make sure the binnings are consistent within each round
of tuning". The templates used Part A's fixed SR fit edges without overflow (2-4 % of comb + hadB outside,
5b-relin-run). **Done.** `bbbar_templates.build_templates(binning='auto')` (default; `7_BBbkg_sr_templates.py
--binning auto|partA`): per channel and D_M interval the SR edges of the 5b NP file (`np_binning`), which 5b made by
the automatic rule in the same round as the tuning's control-region edges; overflow folded into the edge bins as in
5b and the tuning (`_hist(fold=True)`), so every event is in and the template yields equal 5b's. The JSON records
`binning` and per term `fold_overflow`. Consistency within a round: tuning JSON (CR edges) → 5b (copies them, adds
the SR edges) → 7 (copies the SR edges). **Open for B10.** The other SR templates of the final fit (signal,
normalization, D\*\*, fakeD, continuum, ...; Part A's `create_templates_new`) must use the same edges; Part A's
fixed edges were chosen for the SR fit. Test `test_sr_templates` extended (edges from the NP file, nothing
dropped).

### 5b-relin-run: check of the 5b and 7 rerun at the tuned values (AGREED and DONE, user 2026-12-13)
**Context.** Analyst commit dbe4d20: 5b (`--validate 3`, linearized at the tuned values) and 7 rerun. **Facts.**
`linearize_at` tuned; 24 fitted; 20 c eigen-NPs at 97.48 % (was 97.32 %). σ from 5b now matches the data fit's
HESSE: pd_kt 0.0817 (HESSE 0.0837; was 0.026), pd_beta 0.0142 (0.0133), theta 0.230 (0.234; was 0.135), s_gap
0.185 (0.182; was 0.075), k_dds 0.266 (0.281), a 0.076 (0.075), N1 0.0224 (0.0215); exceptions eps 0.035 (0.030) and
k_etapipi 0.18 (0.26, at its boundary 0, HESSE not reliable there). SR comb + hadB, window e / μ: parameter block
5b 1.04 / 1.13 % = templates 1.04 / 1.13 % (before 0.73 / 0.88 vs 1.52 / 1.43 %); c eigen block 1.09 / 1.58 vs
1.11 / 1.64 %; sidebands alike. The mismatch of sr-templates-run is resolved. Yields: 5b 14853 / 6142, templates
14518 / 5897 (−2.3 / −4.0 %): the templates keep MissM2 in [−2.5, 10] and p_D_l in [0.4, 4.8] without overflow
(Part A's `MM2_bins_sr`, `p_D_l_bins_sr`), 5b folds the overflow (all events); expected, not a problem.
**Raised: validation.** max |Δθ_full − Δθ_lin| 0.004-0.006 against |Δθ_lin| 0.04-0.05 (10-14 %; was ≤ 1.5 %), SR
miss 3.4-7.0 % (was 1.2 %). `ref_max_shift` = 1.52: the refit of the unshifted Asimov data moves 1.5 units from θ₀
under the prior pull (the CSV does not name the parameter; the largest prior pulls of the tuning are θ_qq e ≈ +4.9 and k_dds −1.6), so the shifted refits are compared around a point far from
where the derivatives were taken. The propagation itself (F, C, Δ, D) does not use the prior centres. **Proposal.**
In the validation only, put the prior centres at θ₀ (then the reference refit returns θ₀ and the check tests the
linearization at θ₀ alone); no rerun needed now, it comes with the next 5b run. **Decision.** User 2026-12-13: "yes,
make the validation change". **Done.** `bbbar_fit.Objective.recentre_prior(at)`: the prior minus its tangent plane at
θ₀ (for every prior kind: gradient 0 at θ₀, Hessian unchanged; a centre shift for Gaussian priors);
`validate_refits` sets it for its refits and undoes it. Test `test_recentre_prior`; `test_5b_relinearize` checks
`ref_max_shift` < 10⁻⁴ at the tuned point.

### 5b-relin: the M5 propagation linearized at the tuned values (DONE, user 2026-12-12)
**Context.** First deferred check (user 2026-12-12: "yes, go ahead with the 5b relinearization"). 5b linearized at
the start values (kt = β = 0, where the mx factor is 1): σ(kt) 0.026 there vs 0.084 from the data fit
(5b-run-mx); the parameter block of the SR yield 0.7-1.1 % in 5b vs 1.4-1.7 % in the templates, whose nominal is
tuned (sr-templates-run). **Done.** `5b_BBbkg_c_propagation.py --linearize-at tuned` (default; `start` keeps the old
point, tag `<tag>_start`): `bbbar_io.tuning_settings` returns `tuned` (every parameter's fitted value) and
`build_cr_objective(start_over=tuned)` makes it θ₀: Asimov data, Jacobians, F, C and the SR objective there;
ν_nonres held at its tuned value (1.0, its boundary); priors keep their centres. `bbbar_toys.validate_refits`: a
reference refit of the unshifted Asimov data (it carries the prior pull away from θ₀ at the tuned point); shifted
refits and the SR miss are compared with it; column `ref_max_shift`. The NP config records `linearize_at`.
Templates (script 7) read θ₀ from the NP file, so w₀ = w_t now; no code change there. Test `test_5b_relinearize`.
**Expected on the rerun.** σ(kt), σ(β) close to the data fit's HESSE; the 5b SR comb + hadB yields equal the tuned
ones of the templates; the parameter blocks of 5b and the templates agree. **Run.** 5b, then 7 (7 needs the new NP
file); 5 and 8 need no rerun.

### cutscan-run: check of the WC-tight and cut-scan runs (AGREED, user 2026-12-12)
**Context.** Analyst commit 8c0c19e: `8_BBbkg_wc_tight_check.py` (blind) and `9_BBbkg_cut_scan.py` (quick test,
2 files per run; full grid fakeD 0.15, continuum 0.5, comb 0.3-0.7, sig_max none/0.2/0.4, sig_min none/0.05/0.2,
SR veto on). **Facts (scan).** 40 cuts × (e, μ, all), no errors; 24 fitted; B_SR = 21022 for every cut (the SR is
fixed). σ_tot (all channels): 1.61 % (comb > 0.3, no sig_prob cut) to 3.87 % (comb > 0.7, sig_prob > 0.2);
reference (0.5, no sig_prob cut) 1.66 % (σ_par 1.05 %, σ_c 1.29 %). σ_c is almost flat (1.24-1.32 %); the spread
comes from σ_par, i.e. from CR statistics. Every sig_prob > s raises σ_tot (s = 0.05: +0.05 to +0.2 points;
s = 0.2: +0.3 to +2.1); sig_prob < 0.4 changes almost nothing (+0.0 to +0.03) and < 0.2 a little (+0.01 to +0.12). Comb loosening
0.5 → 0.3: −0.05 points, with CC-comb e "other" +55 % and comb + hadB +25 % (purity 45 % → 40 %). Consistency: at
comb ≥ 0.6, sig_prob < 0.4 equals no cut (the outputs sum to 1); the quick test (σ_tot 5.6 %) is the same cut on
fewer MC files. **Raised.** The scan rewards only statistics: the transfer term u × D (how well a CR cut represents the
SR, the term that would penalize looser or less SR-like cuts) is left out, and other cuts use the nominal cut's
continuum priors. So the 0.05-point gain of a looser comb cut is not evidence for it. **Facts (WC-tight, blind,
norms 1).** Window comb after/before −38 % (e) / −36 % (μ), above the SR change (−26 % / −25 %, sr-templates-run);
fakeD −14 % / −9 %, hadB −17 % / −7 %; the after/before ratio falls to ≈ 0.5 at low p\*_D (mx form). Continuum e 244 vs
μ 14 expected candidates. No pass/fail (deferred). θ_qq e ≈ +4.9 σ in both CRs, as in the earlier runs (known,
diagnostics). **Recommendation.** For the skeleton keep `comb_cut` null (lgb_comb) and no sig_prob cut; redo B7 with
u × D and 5a at each cut before choosing. **Decision.** User 2026-12-12: "yes, keep lgb_comb and move on to the
deferred checks". `comb_cut` stays null; the skeleton is complete.

### b5-settings: provisional B5 settings in one place (DONE, user 2026-12-12)
**Context.** Skeleton step 5 (user 2026-12-12: "Please go ahead"). PART_B_PLAN section 7 listed "the CC-comb
definition read from a file"; until now the settings were spread over CLI defaults (script 5 still defaulted to
kinematic-2d) and `utilities.lgb_comb`. **Done.** `scripts/tools/bbbar_settings.json`: `fit_model` kinematic-3d,
`pd_forms` [mx, bins], `regions` CC-comb + WC-comb, `channels` e + μ, `runs` run1 + run2, `tag`
`kinematic-3d_CC+WC_run1+run2_nominal` (the nominal run's tag), `comb_cut` null (= `utilities.lgb_comb`).
`bbbar_io.read_settings`, `comb_cut`, `custom_comb_cut`; `region_cut` gives the settings' cut for CC-comb and
WC-comb (I9), so 5a, 5, 5b and B8 follow it; with a cut other than lgb_comb, `load_region` reads CC-comb from the raw
`B0_<ch>` trees (MC files of `--wc-dir`, data `Data/4S_<run>_deimos_1.root`) with the BDT evaluated, because the
BDT ntuple's `*_comb` trees are preselected with lgb_comb. Script 5: `--settings`; `--fit-model`, `--pd-form`,
`--regions`, `--channels`, `--runs` and the tag default to the file (`--free-pd-p0` alone keeps exp-free); the
tuning config records `comb_cut` and `settings`. `bbbar_io.check_comb_cut` (5b): refuses a tuning made at another cut
(older tunings count as lgb_comb). The stale-prior check of `read_continuum_priors` already compares the cut.
Test `test_b5_settings`. **Use.** After B7: copy the chosen `cut` string of the scan CSV into `comb_cut`, change
`tag`, rerun 5a, then 5 → 5b → 7 → 8. PROVISIONAL: every value is revisited at B8.

### cutscan-sig: the B7 grid over all four BDT outputs (DONE, user 2026-12-12)
**Context.** User 2026-12-12: "the tuning should explore all 4 bdt variables, including the signal_prob and let data
decide whether to use it or not". **Done.** `bbbar_cutscan.candidate_cuts(..., sig_max, sig_min, sr_veto)`;
`9_BBbkg_cut_scan.py --sig-max .. --sig-min ..` ('none' = no cut on that side; pairs with s ≥ S skipped); columns
`sig_min`, `sig_max`, `sr_veto`. **Decide note.** "Let data decide" is read as: the scan's expected σ decides
(agreed rule, cutscan: B7 chooses on MC only, CC-comb data are not looked at while the cut is chosen); listing
'none' in the grid makes "no sig_prob cut" one of the candidates. **Raised: SR veto.** The four outputs sum to 1,
so with `combinatorial_prob > K`, K ≥ 0.48, no candidate passes lgb_tight (sig_prob > 0.52); a looser K (or a
sig_prob band near the SR edge, PART_B_PLAN section 9 open question) lets SR candidates into CC-comb. Default now
`and not (lgb_tight)` (`--no-sr-veto` drops it): the CR and SR candidate sets stay disjoint (SR-blind at B8). Not
covered: the same event can still give a CR candidate and an SR candidate after the two separate BCS. Test
`test_cut_scan` extended (grid size, skipped pairs, veto removes nothing at K = 0.5 and exactly the tight
candidates at K = 0).

### cutscan: the B7 cut-scan tool (DONE, user 2026-12-12)
**Context.** Skeleton step 4 (user: yes). B7 chooses the CC-comb cut that predicts the SR comb + hadB yield best,
on MC only (target σ_B/B + u × D, PART_B_PLAN.md, 9). **Choices made (provisional).** (1) Candidates from the raw MC
trees B0_<ch> / B0_wc_<ch> (offline cut, BDT evaluated once, PID once), per cut the BCS; the same cut on CC-comb and
WC-comb (I9 proposal). (2) Per cut the tuning objective with the nominal tuning's settings (`tuning_settings`: fit
model, regions, fitted, no_prior, continuum widths) at the nominal tuned values (Asimov), automatic binning on MC
only; SR fixed. (3) σ_B/B from `bbbar_toys.propagate`: parameter block √(gᵀCg)/B and c block √Σ_k(Σ_bins D_k)²/B on
the SR window bins with ≥ SR_MIN_MC events, per channel and together; total in quadrature. (4) Left out: u × D
(u from the deferred cross-predictions), continuum priors at the new cut (5a), the I8 luminosity scaling. (5) The
grid: fakeD_prob < F, continuum_prob < C, combinatorial_prob > K (+ optional extra conjunction); the current cut
(0.15, 0.5, 0.5) to be in the grid as the reference (the raw-tree selection is meant to reproduce the BDT-file comb
tree: to be confirmed on the first run). **Done.** `scripts/tools/bbbar_cutscan.py` (`candidate_cuts`,
`sigma_sr`, `evaluate`, `scan`), driver `scripts/9_BBbkg_cut_scan.py`; a failing candidate is recorded and the scan
goes on. **Tests.** `test_cut_scan` (rows per channel and together, σ_tot = hypot, B_SR additive and independent of
the cut, MC yields fall with a tighter cut, failing candidate, `sigma_sr` against its formula). **Now in:**
PART_B_PLAN.md, 9; scripts/README.md.

### wctight-check: WC-tight plots of the frozen tuning, blind (DONE, user 2026-12-12)
**Context.** Skeleton step 3 (user: go ahead). WC-tight is the only comb-rich data sample next to the SR in the BDT;
it may be unblinded once at B9, with criteria fixed before (PART_B_PLAN.md, 11 and 13); the criteria are deferred
(SKELETON). **Choices made.** Blind by default: the script does not read WC-tight data unless `--unblind` (with a
warning and an `_unblinded` tag suffix); blind pages show MC before and after the tuning by component group (comb,
hadB, fakeD, continuum, other) and the after/before ratio. Projections MissM2, p_D_l, p\*_D, p\*_ℓ, fixed edges,
overflow in the edge bins; D_M window and sidebands per channel. Weights `tuned_weights(region='WC-tight')` (every BB
event, normalizations 1). **Done.** `scripts/8_BBbkg_wc_tight_check.py`; `bbbar_io.load_region` loads WC-tight from
the WC trees with `lgb_tight` (same BCS chain as WC-comb); `.gitignore` whitelists
`Notebooks/Plotting/plots/bbbar_wctight/`. **Tests.** `test_wc_tight_check` (blind outputs carry no data, yields =
base × tuned weight, the model acts on comb, data added only when given, US Letter). **Now in:** PART_B_PLAN.md,
11; scripts/README.md.

### sr-templates-run: the SR templates on the nominal (finding and agreement, 2026-12-12)
**Run.** Analyst 2026-12-12 (eda854f): `7_BBbkg_sr_templates.py` on the nominal mx / bins / 5b outputs; JSON and
summary committed, npz not (agreed). **Agreed** (user 2026-12-12): the 5b NPs applied relative to the 5b
linearization weight until B8; npz not committed. **Yield σ per block** (quadrature over the NPs; window; comb / hadB):
c eigen e 1.11 / 2.45 %, μ 0.88 / 3.53 %; named 0.48 / 0.69 %, 0.32 / 0.97 %; parameters 2.19 / 1.99 %,
1.83 / 1.68 %; bbbar_pd_form +1.64 / −4.48 % (e), −0.49 / −3.72 % (μ); shape part Σ|Δ|/yield of the form NP 3.8-4.6 %.
Nominal window yields comb 8362 (e), 3394 (μ), hadB 6156, 2503. **Raised.** (1) The p\*_D form NP is the largest
single BBbar NP on hadB: the bins and mx fits differ where hadB sits (soft D). (2) Parameter block on comb + hadB together: 1.52 / 1.43 % (win
e / μ), 1.35 / 1.73 % (sb) here, against 0.73 / 0.88 %, 0.91 / 1.13 % in the 5b yields table; nominal window yield
14518 / 5897 (tuned weights) against 19719 / 7826 in 5b (start values; 5b also keeps only its own SR bins with ≥ 10
expected events). The difference comes with the relative scaling w_t / w₀ at a point far from θ₀ (non-uniform over
the events); not traced further (checks deferred, SKELETON); it settles at B8 (relinearization at the tuned point).

### sr-templates: the SR templates with the BBbar NPs (DONE, user 2026-12-10/11)
**Context.** Skeleton step 2 (SKELETON; user: go ahead). The SR fit needs comb + hadB templates after the tuning and
one variation per BBbar nuisance; the M5 convention (BBBAR_FIT.md, 9.3) gives per candidate dw at the 5b
linearization point. **Choices made (provisional, raised in the report).** (1) The 5b NPs act relative to the 5b
linearization weight: Δ = base × w_t × dw / w₀ (w_t tuned, w₀ at the start values), since the nominal is now the
tuned weight while dw is linear at θ₀; at B8 (relinearized at the tuned point) w₀ = w_t and this equals the
documented base × (w ± dw). (2) Binning and histogramming as the SR fit code (`fitting.create_templates_new`:
np.histogram2d, no overflow folding, `MM2_bins_sr` × `p_D_l_bins_sr` in the window, the `_sb` edges in the
sidebands). (3) Outputs as npz + JSON + summary CSV; up/down not stored (symmetric). **Done.**
`scripts/tools/bbbar_templates.py` (`build_templates`, `check_inputs`, `write_templates`, `read_templates`,
`pyhf_samples`), driver `scripts/7_BBbkg_sr_templates.py` (`--tuning`, `--alternative`, `--nps`; channels and runs
from the tuning; SR MC only). **Tests.** `test_sr_templates` (nominal, p\*_D-form Δ and one parameter NP by hand,
files, summary size, input refusals, a valid pyhf workspace when pyhf is installed). **Now in:** BBBAR_FIT.md, 7.4;
scripts/README.md.

### 5b-run-mx: the nominal run and the propagation on it (finding, checked 2026-12-11)
**Runs.** Analyst 2026-12-11 (2616fa9): `5_BBbkg_tuning.py --fit-model kinematic-3d --pd-form mx bins --tag
kinematic-3d_CC+WC_run1+run2_nominal`; `5b_BBbkg_c_propagation.py --tuning .._nominal_mx.json --validate 3`.
**Tuning.** mx 2058.1 (25 free), bins 2004.8 (30): both valid, usable, closure passed, the same as B4-run4 (on
limits k_etapipi, nu_nonres). **p\*_D form systematic (CR, bins − mx):** per term ±0.15-0.26 % (the normalizations
absorb the yield); by p\*_D bin in the window −5.4 to −7.9 % at 0-0.2 GeV, −3.2 to −4.6 % at 0.2-0.4, +1.4 to
+3.4 % at 0.4-0.6, within ±2.2 % above. **5b.** Config fit model kinematic-3d, form mx, the tuning file recorded;
24 fitted (13 − ν_nonres + kt, β + 10 normalizations); 20 c eigen-NPs (cap binds), 97.32 % of the whitened
variance (2026-12-04: 97.78 %), 10 named, 24 parameter NPs; remainder 0.019 % (win e), 0.042 % (win μ), 0.25 %
(sb e), 0.35 % (sb μ). Validation (3 sources): refit − linear ≤ 1.5 % of the parameter shift, SR miss ≤ 1.3 %.
SR comb + hadB yield σ (quadrature, from `_yields.csv`): c eigen 1.01 / 1.34 % (win e / μ), 1.03 / 1.49 % (sb);
named 0.34 / 0.37 %; parameter block 0.74 / 0.88 % (win), 0.91 / 1.14 % (sb). **Raised.** σ(kt) at the
linearization point is 0.026, against 0.084 from the data fit (σ(β) 0.016 vs 0.013): the 5b point is kt = β = 0
on Asimov MC, where the factor is flat; the B8 relinearization at the tuned point is needed for the right size.

### 5b-align: the M5 propagation follows the nominal tuning (AGREED and DONE, user 2026-12-10)
**Context/facts.** Skeleton step 1 (SKELETON). 5b linearized the old setup (kinematic-2d, Part A's binning,
`DEFAULT_FITTED` without p\*_D parameters, continuum priors read again from the 5a file), while the nominal tuning is
3D with mx. **Decision.** Take the settings from the tuning JSON so the two cannot drift apart (user: go ahead).
**Done.** `bbbar_io.tuning_settings(tuning)`: fit model, regions, channels, runs, joint channels, alpha, no_prior,
continuum priors, CR edges from `binning` (checked: one entry per term, axes = fit model), fitted = the tuning's free
parameters but ν_nonres (order: `PARAMETERS`, then the Norms). `5b_BBbkg_c_propagation.py`: `--tuning` required;
`--channels`, `--runs`, `--priors`, `--continuum-placeholder` removed (from the tuning); default tag = tuning tag;
`run_pipeline(..., tuning=)` builds the CR objective with those settings, keeps the SR on Part A's binning, stops on a
missing channel or a joint/separate mismatch; the output config records tuning file, fit model, p\*_D form, the
tuning's fixed list. Linearization point unchanged (start values; tuned point at B8). Without a tuning the old
defaults stay (tests). **Tests.** `test_5b_follows_tuning` (3D mx tuning → 5b: same fitted list with kt, β, same CR
edges, SR 2D, parameter NPs, validation refit, mismatches stop). **Now in:** BBBAR_FIT.md, 7.3, 9.2;
scripts/README.md.

### SKELETON: skeleton first, checks later (AGREED, user 2026-12-10)
**Context.** After B4-mx-default I mentioned toys and the WC-tight check against degeneracies. User (2026-12-10):
reserve the checks and tests for later; finish the skeleton of the work first. **Decision.** Deferred: Poisson toys,
profile scans of θ and the gap nuisances, cross-predictions, the validation ladder, B9 as a pass/fail test. Next: a
complete chain from the tuning to the SR templates with provisional settings, each step kept simple and replaceable.

### B4-mx-default: mx as default and the bins − mx systematic (DONE, user 2026-12-10)
**Context.** B4-mx-nominal. User (2026-12-10): make mx the default and implement the bins − mx systematic; asked
whether many free parameters risk overfitting. **Done.** (1) `5_BBbkg_tuning.py`: `--pd-form` default mx
(`DEFAULT_PD_FORM`); `--free-pd-p0` without `--pd-form` still gives exp-free; `build`, `run`, `pd_fixed` take None
for the default. (2) A run with mx and bins writes `<tag>_pdform_syst.csv` (`write_pd_syst`): per term and p\*_D bin
(bins in the fit; 'all' = whole term) the fitted predictions of mx and bins, delta = bins − mx, rel. (3)
`bbbar_model.pd_form_shift(samples, nominal, alternative, region, channel)`: per candidate dw = w(bins) − w(mx)
(column `BB_dw_pd_form`), both by `tuned_weights` with each fit's own parameters (refit included); refuses tunings
of a different configuration (fit model, regions, channels, runs, D_M intervals, MC scale, binning) or of the same
form. Convention as the M5 NPs: one nuisance `bbbar_pd_form` (`PD_FORM_NP`), symmetric, base × (w_nom ± dw), +1σ =
bins. **Tests.** `test_pd_form_systematic` (default, CR table against the terms CSVs, per-candidate shift in CR and
SR, refusals); the dry-run and 3D tests follow the new default. 42 tests pass. **Open.** The M5 propagation
(`5b`, `DEFAULT_FITTED`) has no p\*_D parameter, so the kt, β uncertainty is not in the parameter NPs yet. **Now in:**
BBBAR_FIT.md, 2.2, 7.3; BBBAR_MODEL.md, 6.14; scripts/README.md.

### B4-mx-nominal: mx is the nominal p\*_D form (AGREED, user 2026-12-10)
**Context/facts.** B4-run4: mx −460 (+2) vs power −438 (+2) and bins −514 (+7); kt, β well measured (0.80 ± 0.08,
0.164 ± 0.013 GeV⁻²), nothing new on a limit; a still needed (+34.7 without). **Options.** (1) mx nominal with a
free, the bins − mx difference as systematic (recommended); (2) a third term for the 0.4-0.8 GeV gap (no clear
physics cause). **Decision.** (1) (user 2026-12-10). **To do.** Make `--pd-form mx` the default of
`5_BBbkg_tuning.py` and define how the bins − mx systematic is propagated (when the user says so).

### B4-run4: the physics p\*_D form in the 3D fit (finding, checked 2026-12-10)
**Runs.** Analyst 2026-12-10 (de8e944): `--fit-model kinematic-3d --pd-form none bins power mx` and `--pd-form mx
--fix a` (tag `_mx_noa`), CC+WC, run1+run2, 1661 bins. All fits valid, usable, closure passed; none, bins, power
reproduce B4-run3 exactly (same deviances). **Table** (deviance change vs none 2518.5, free parameters): bins −513.7
(30), mx −460.4 (25), power −438.1 (25), mx with a = 0 −425.7 (24). mx is 22.3 better than power at the same
number of parameters; bins still 53.3 better for 5 more. On limits (mx): k_etapipi, nu_nonres only. **mx
parameters:** kt = 0.80 ± 0.08, β = 0.164 ± 0.013 GeV⁻² (> 0: a lighter X than PYTHIA, 12σ); corr(kt, β) −0.27,
corr(kt, a) +0.56, corr(β, a) +0.37, |corr| with N1, N2 ≤ 0.25. My rough estimate from the B4-run3 bin factors
(kt 0.89, β 0.075) got kt right but β low by 2×: it ignored the bin correlations and the readjustment of a, N1, N2.
**Others (mx):** a −0.38 ± 0.08, N1 0.72, N2 0.58, theta −0.20 ± 0.23, k_dds −1.60 ± 0.28, r_SL 1.107, r_bg 0.40,
eps 0.15; continuum θ_qq CC e +4.9, WC e +4.9, WC μ +2.6 (as with bins and power). **Without a:** +34.7 for one
parameter (≈ 5.9σ): a is still needed; kt 1.08 ± 0.07, β 0.189 ± 0.012 take over part of it, corr(kt, β) −0.64.
**Shape:** the mx and power curves nearly coincide; both lie below the bins at 0.4-0.8 GeV (≈ 0.4 vs 0.59 at 0.5 GeV,
≈ 0.6 vs 0.75 at 0.7 GeV), which is the remaining gap to the bins. **Projections** (data/pred., in fit): p\*_D
0-0.2 GeV CC 0.94, WC 0.90; WC 0.2-0.4 GeV 0.92 (bins 0.93, 0.94); above 0.4 GeV 0.97-1.02. Σ pull² CC/WC: mx
913/1068, bins 913/1022, power 916/1085. **Check** (MissM2 × p_D_l, not fitted): after-tuning pulls small in CC and WC
e. **Next.** User decision on the nominal form.

### B4-pD-mx: physics-motivated p\*_D form (AGREED and DONE, user 2026-12-09)
**Context/facts.** B4-run3: free bins best (−514, +7), power −438 (+2). User (2026-12-09): 7 bin factors look like a
bin-by-bin correction that could catch noise and has no physics meaning; prefers a physics-motivated model. My
reading: not overfitting (each factor 3-8%; noise alone would gain ≈ 5 for 5 parameters, the bins gain 76 over
power), but the bins are a measurement, not a model. Physics: the D-side PYTHIA cells are B → D X with X a
fragmentation system; with the B at rest p\*_D fixes m_X² = m_B² + m_D² − 2 m_B E_D (slow D ↔ heavy X ≈ 3.4 GeV, fast
D ↔ light X ≈ 1.1 GeV). The bins say PYTHIA's X is too heavy, the same physics as the n_body slope a (hence their
correlation). Rough check on the B4-run3 bin factors (bin centers, bin correlations ignored): p^kt exp(−β m_X²)
χ² 6.4 / 8 bins (kt 0.89, β 0.075 GeV⁻²), p^k exp(−λp) 8.1, exp(−β m_X²) alone 121 (the threshold term is needed).
**Decision.** Implement the physics form as the nominal candidate; the bins stay the reference and give a
systematic (bins − physics form); check whether a is still needed next to β. **Done.** `pd_kt`, `pd_beta` (start 0,
no prior, no limits; not in `DEFAULT_FITTED`); factor exp(kt ln p − β (m_X² − m_X²(0))) / ⟨...⟩_cell over the
generated D± spectrum (p floored at 1 MeV, NaN → 1); m_B = 5.2795 GeV (mean B⁰, B⁺), m_D = 1.86966 GeV; B motion in
the CMS neglected; m_X² < 0 above the B-frame endpoint (≈ 2.31 GeV) is allowed (smooth). `--pd-form mx`, also in a
multi-form run. **Tests.** `test_pd_mx_factor` (m_X² at p = 0 and at the endpoint, rate per cell, β > 0 favors fast
D, per-event value, other classes and NaN); `test_pd_shapes_one_run` with six forms. **Now in:** BBBAR_MODEL.md,
6.14; BBBAR_FIT.md, 2.2; scripts/README.md.

### B4-run3: five p\*_D forms in one 3D run (finding, checked 2026-12-09)
**Run.** Analyst 2026-12-09 (53b5102): `--fit-model kinematic-3d --pd-form none exp exp-free bins power`, CC+WC,
run1+run2, 1661 bins. All five fits valid, usable, closure passed. **Table** (deviance, change vs none, free
parameters): none 2518.5 (23); exp −149.8 (+1, pd_A and theta on limits); exp-free −318.3 (+2, A on limit, p₀ =
54 ± 28 GeV); bins −513.7 (+7); power −438.1 (+2). Bins vs power: −75.6 for 5 more parameters. On limits for bins and
power: only k_etapipi and nu_nonres (theta and k_dds free again). **Bins** (0.8-1.0 GeV fixed at 1): 0.12 ± 0.03,
0.27 ± 0.03, 0.59 ± 0.04, 0.75 ± 0.03, 1, 1.30 ± 0.05, 2.07 ± 0.12, 4.07 ± 0.34. **Power:** k = 0.43 ± 0.10,
λ = −1.28 ± 0.12 (negative: grows exponentially at high p\*_D); below the bins at 0.4-0.8 GeV, close at 1-2.2 GeV.
**Other parameters:** a −1.65 (none) → −0.46 (bins), −0.37 (power); N1 0.96 → 0.77, 0.70; N2 0.42 → 0.54, 0.60.
The high bins correlate with a (f6, f7, f8: +0.57, +0.69, +0.75) and with each other (f7-f8 0.91); power k, λ with a
+0.30, −0.44. **Projections after the fit** (data/pred., in fit): p\*_D 0-0.2 GeV CC 0.91 (none) → 0.97 (bins), 0.94
(power); WC 0.84 → 0.93, 0.89; WC 0.2-0.4 GeV stays 0.92-0.94 in every form; p\*_ℓ unchanged (0.95-1.05). Σ pull²
CC/WC: none 1095/1302, bins 913/1022, power 916/1085. Continuum e pulls smaller but still large (bins θ_qq CC e
+4.6, WC e +4.7; WC μ +2.4). **Raised.** (1) The factor spans ×0.12 to ×4 (×35) over p\*_D: it reshapes the whole
D spectrum of the D-side PYTHIA cells, not only the soft end; a large part trades with the multiplicity slope a and
N1, N2 (with no p\*_D factor the p\*_D projection was already 0.96-1.05 above 0.2 GeV). (2) WC soft D (< 0.4 GeV)
still 6-8% low. (3) The e-channel continuum pulls remain. **Next.** User decision on the form to adopt.

### B4-pD-shapes: form (a) and several p\*_D forms in one run (AGREED and DONE, user 2026-12-09)
**Context/facts.** B4-run2 (exp form at its boundary, w ∝ p\*_D, which also enhances fast D strongly after the
per-cell normalization: ×2.25 at 2 GeV for B⁰ n1_py_same, ×3.6 for B⁰ n2_py, partly undone by N1 and a). User
(2026-12-09): a deviance drop of 169 with A still on its limit questions the worth of the extra parameter; look for
other 2-parameter forms. My reading: 169 for one parameter is large (≈ 13σ, ≈ 11σ after scaling by deviance / bin
≈ 1.3), but with A on the limit the gain comes from the change of shape (exp → ramp), not from p₀. Candidate forms:
(a) p^k exp(−λp); (b) (p/(p + p_c))^k; (c) 1 − exp(−(p/p₀)^k); (d) exp(b₁p + b₂p²). **Decision.** (a) as the leading
candidate, final choice after the free bins (user); several shapes in one run (user question; agreed). **Done.**
(1) `pd_k`, `pd_lam` (start 0, no prior, no limits): the D-side PYTHIA cells get exp(k ln p − λp) / ⟨...⟩_cell over
the generated D± spectrum (p floored at 1 MeV); k = λ = 0 = no correction (so it can start there: no singular start);
the ramp is k = 1, λ = 0; not in `DEFAULT_FITTED`. (2) `--pd-form` takes several of none, exp, exp-free (= exp with
`--free-pd-p0`), bins, power: the samples are loaded once, the forms fitted one after the other on the same samples
and binning, each with its outputs under `<tag>_<form>`; then `<tag>_shapes.csv` (per form: valid, usable, closure,
deviance and its change against none, free parameters, parameters on limits, a, N1, N2 and the form's parameters)
and `<tag>_shapes.pdf` (the fitted factor of every form for B⁰ n1_py_same, the free bins with HESSE errors; the cells
differ only by the normalization). A failing form is recorded in the table and the others go on. **Tests.**
`test_pd_power_factor` (rate per cell, the ramp, other classes), `test_pd_shapes_one_run` (five forms, table,
plot, a form in the run = the form alone, a failing form). **Now in:** BBBAR_MODEL.md, 6.14; BBBAR_FIT.md, 2.2;
scripts/README.md.

### B4-pD-bins: the free p\*_D bins (form check F3) in the code (DONE, user 2026-12-09)
**Context/facts.** B4-run2: with p₀ free the F2 form goes to its boundary (A = 1, p₀ → ∞, w ∝ p\*_D). User
(2026-12-09): implement the free bins (option 1); questions whether one more parameter for a deviance drop of 169,
with A still on its limit, is worth it; wants to discuss other 2-parameter forms. **Done.** Parameters pd_f1..pd_f8
(start 1, no prior, limit > 0) on the target's p\*_D edges (0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.3, 1.7, ∞ GeV): the D-side
PYTHIA cells get f_i / ⟨f⟩_cell, ⟨f⟩_cell = Σ_i (generated D± fraction of the cell in bin i) f_i (B4-pD-norm
spectra), so the generated D± yield per cell is kept; pd_f5 (0.8-1.0 GeV, the most populated bin) is fixed at 1
because the normalization removes the overall scale of f. `5_BBbkg_tuning.py --pd-form bins` frees pd_f1-4, 6-8 and
fixes pd_A, pd_p0 (default `--pd-form exp`: the bins fixed at 1, as before); `config.pd_form`, `pd_bin_edges` in the
output. The bins are not in `DEFAULT_FITTED` (the 5b pipeline is unchanged). **Tests.** `test_pd_bins_factor`
(rate per cell, bin assignment, NaN, other classes), `test_pd_bins_form` (fixed sets, a planted shape recovered from
an Asimov histogram, the run closes). **Now in:** BBBAR_MODEL.md, 6.14; BBBAR_FIT.md, 2.2; scripts/README.md.

### B4-run2: 3D tuning with p₀ free (finding, analyst 2026-12-09, commit 9166161; checked 2026-12-09)
**Context/facts.** `--fit-model kinematic-3d --free-pd-p0`, pd_A start 0.5 (B4-pA-start), tag `_freep0`. Valid,
usable, EDM 4e-4 (fixed-p₀ run: 3e-7), HESSE accurate; closure passed (pd_A, pd_p0 recovered; HESSE / expected 1.00).
Deviance 2369 → 2200 (terms 2252 → 2106, every window term better by 21-35) for one more parameter; pull RMS 1.17
→ 1.13. **Parameters** (free vs fixed p₀): **pd_A 0.999 (still on its limit), pd_p0 54 ± 28 GeV**; a −0.96 ± 0.07
(−1.49), N1 0.72 (0.84), N2 0.70 (0.62), eps 0.00 (−0.05), r_SL 1.10, r_bg 0.38, s_gap 0.35; on limits: theta, k_dds,
nu_nonres, k_etapipi; θ_qq CC-e +5.4σ, WC-e +5.6σ, WC-μ +3.0σ. Data/MC after the fit (window): p\*_D 0-0.2 GeV
0.99 / 1.04 / 0.92 / 0.93 (CC e, CC μ, WC e, WC μ), p\*_D > 1.7 GeV 0.96 / 1.00 / 1.04 / 1.09; p\*_ℓ 0.4-0.9 GeV CC
0.93-0.97 (as before). **Reading.** With A → 1 and p₀ ≫ the p\*_D range, 1 − exp(−p/p₀) ≈ p/p₀ and the normalization
removes p₀: the fitted factor is w ∝ p\*_D (linear ramp, zero at p\*_D = 0) on the whole range. The exponential form
is at its boundary and p₀ is again not determined (hence the large error and EDM): the data want a shape the F2 form
reaches only in this limit. Part of the multiplicity slope moved into the p\*_D factor (a −1.49 → −0.96;
corr(a, pd_p0) −0.24). **Next.** The agreed form cross-check (free p\*_D bins, F3) to see the shape directly; a
power form w ∝ p^k (contains the ramp, k = 0 = no correction) is a candidate. **Now in:** PART_B_PLAN.md, 5.

### B4-pA-start: start of pd_A when p₀ is free (DONE, user 2026-12-09)
**Context/facts.** Analyst run 2026-12-09 with `--free-pd-p0` (after B4-run1): `numpy.linalg.LinAlgError: Singular
matrix` in the Asimov closure (`expected_covariance`), right after loading. At the start values pd_A = 0, where the
factor 1 − A exp(−p\*_D/p₀) does not depend on p₀: its Fisher row is zero (the reason of B4-p0; the option was not
tested with a free p₀, an oversight). **Options.** (1) start pd_A at a non-zero value when p₀ is free; (2) two stages
as for ν_nonres (closure without p₀); (3) start from the fixed-p₀ result (A = 0.999, on the limit). **Decision.** (1)
(user). **Done.** `--pd-a-start` (default 0.5 with `--free-pd-p0`, else 0); `Objective(start_over=...)` and
`build_cr_objective(start_over=...)`; a free p₀ with a zero start stops with a message; `config.pd_a_start` and
`free_pd_p0` in the output. The BB-lite MC statistics use the start weights, so they move slightly with the start.
**Test.** `test_free_pd_p0_start` (the singular case reproduced; regular covariance at 0.5; the run closes and fits
p₀). **Now in:** BBBAR_FIT.md, 2.2; scripts/README.md.

### B4-run1: first run of the 3D tuning (finding, analyst 2026-12-09, commit c844b01; checked 2026-12-09)
**Context/facts.** `5_BBbkg_tuning.py --fit-model kinematic-3d`, CC-comb + WC-comb, e + μ joint, run1 + run2, pd_p0
fixed at 0.4 GeV (B4-p0). Outputs: `BBbkg_weights/bbbar_tuning_kinematic-3d_CC+WC_run1+run2{.json,_terms.csv}`, PDFs in
`Notebooks/Plotting/plots/bbbar_tuning/` (fit and `_check-kinematic-2d`). **Status.** Valid, usable, EDM 2.8e-7,
HESSE accurate; Asimov closure passed (deviance 0). 1661 in-fit bins, 24 free; deviance of the terms 23725 → 2252
(total with priors 2369; 2D run of 2026-12-06: 19109 → 1708 over 1382 bins); pull RMS per term 1.05-1.27, max
|pull| 5.3. Edges (B4-binning): p\*_ℓ lower edge 0.2 (e) / 0.4 (μ) as expected; 78 of 1661 in-fit bins have < 5
data, 12 have none: edges confirmed. **Parameters** (3D vs 2D): N1 0.84 ± 0.02 (1.08), N2 0.62 ± 0.05 (0.34), r_s 0.92
± 0.20 (1.62), eps −0.05 ± 0.02, a −1.49 ± 0.08 (−1.70), r_SL 1.12 ± 0.01, r_bg 0.35 ± 0.03 (0.13), s_gap 0.44 ± 0.18
(1.15); **pd_A = 0.999, on its physical limit** (A < 1; error and correlations meaningless there); also on a limit:
theta −0.999, k_dds −1.999, nu_nonres 1 (as in 2D); k_etapipi near a limit. **Data/MC after the fit** (window,
projections, statistical pulls only): p\*_D 0-0.2 GeV 1.00 / 1.04 (CC e / μ), 0.92 / 0.94 (WC e / μ), from 0.37 /
0.42 / 0.26 / 0.23 before; p\*_D > 1 GeV: CC 0.95-0.97, WC 1.03-1.11 (CC vs WC tension); p\*_ℓ 0.4-0.9 GeV CC 0.93-
0.96; cosθ\* within ± 4 %. MissM2 × p_D_l check (not fitted): data follow the tuned MC in every window term, pulls
around 0 (before: up to ±20). **Raised as abnormal.** (1) pd_A on its limit: with p₀ = 0.4 GeV fixed the data want
more suppression than the form allows (weight → 0 at p\*_D = 0); by B4-p0 the trigger to free p₀ is met. (2) a ≈ −1.5
(as in 2D: −1.7): a strong multiplicity slope (exp(a n): n = 7 vs 2 is ×5e-4), correlated with N2 (−0.65), N1 (0.5),
eps (−0.43). (3) Continuum pulled far beyond its priors in e: θ_qq CC-e +5.7σ, WC-e +6.4σ (continuum +48 %, +61 %;
widths 8.5-9.5 %), WC-μ +3.5σ (2D: +4.5σ, +6.7σ, +1.9σ): pre-existing, open. **Now in:** PART_B_PLAN.md, 5.

### S1-speed: exact speed-up of the tuning fit (DONE, user 2026-12-08)
**Context/facts.** User (2026-12-08): the 3D fit runs very long and the kernel died before it finished. Profile on
synthetic samples: each fit recomputes every MC candidate's weight at every step (≈ 920 evaluations for the Asimov
closure, ≈ 1850 for the data fit, plus HESSE); 0.07-0.12 s per 124 k candidates, ≈ 75 % of it pandas frame building
and string class comparisons; every Part kept a copy of all ~130 ntuple columns. With ≈ 1.5-2 M MC candidates in the
CRs: hours, and a large memory footprint. **Options.** (S1) exact: arrays once, slim columns, cache over Norm steps;
(S2) analytic sparse gradient for Minuit; (S3) option to skip the closure; (S4) Fisher errors instead of HESSE
(changes M6). **Decision.** (S1) (user). **Done.** `ModelWeights.prepare` / `SideArrays` / `event_weight_prepared`
(the same operations, class masks computed once); `Part.prepared` (cached), `make_part` keeps only
`bbbar_model.model_columns`; `Objective.part_hists` caches the Part histograms over the last 4 model-parameter points
(key: every parameter but the Norms); `bbbar_io.slim` / `tuning_columns` (used by `5_BBbkg_tuning.py`, not by 5b);
`bbbar_toys.event_factors` prepares once; `Objective.invalidate()` after an in-place change of a Part's frame (only a
test does that). **Before/after (synthetic).** Event weights bit-identical to the old code
(checked at two parameter points, both use_c); predictions equal to 1e-12; one evaluation 0.067 → 0.0036 s per 124 k
candidates (≈ 19×); closure 31 → 1 s, data fit 69 → 5 s, with the same number of evaluations (921 / 1848 vs 1852:
rounding-level path difference). **Next.** If the real run is still too slow: S2. **Now in:** BBBAR_FIT.md, 2.7.

### OUT-CLEAN: remove outputs no longer needed (DONE for the sure ones, user 2026-12-08)
**Context/facts.** User (2026-12-08): remove all output files (csv, pdf, json, ...) that are surely no longer needed.
Committed outputs checked against the code and the docs. **Done.** Deleted
`BBbkg_weights/bbbar_c_nps_kinematic-2d_CC+WC_run1+run2_validation_e.csv` and `_validation_mu.csv` (2026-12-04,
per-channel run of 5b, superseded by the joint `_validation_e+mu.csv` of 2026-12-05; open item in BBBAR_FIT.md, 13).
**Kept** (still the evidence of recorded findings or current baselines): every `bbbar_diagnostics_*` table and PDF,
the kinematic-2d tuning JSON/CSV/PDF, the c-NP JSON and yields, continuum priors, `soft_D_issue_overview.pdf`.
**Not sure, left for the user:** the six old `best_bbbar_weights_*.json` (kept as record by an earlier decision,
BBBAR_FIT.md, 1.2), files not made by the Part B scripts (old BDT models and plots, `Notebooks/Old_tests/*.json`, old
fit workspaces in `Fit_toys/`, PID tables not read by the code).
**Second step (user 2026-12-08: delete them).** Deleted: the six `best_bbbar_weights_*.json`; XGBoost
`RF_multi:softprob` and `BRF_multi:softprob` (model + 2 plots each); LightGBM `lgbm_multiclass_v1/v2` (model + 2 plots
each); `Notebooks/Old_tests/R_D_2d_workspace_{noFakeD,test_1,test_2}.json`; `Fit_toys/2dws_SB_e_MC16rd_fakeD.json`,
`2dws_SR_e_MC16rd_fakeD.json`, `2dws_SR_e_MC16rd_normsys.json`; PID tables `pi_e_fake_run{1,2}_08.csv`,
`pi_e_fake_run1_2.csv/.png`. **Kept on purpose:** `Fit_toys/2dws_SR_e_MC16rd_fakeD_cont.json`, the default input of
`Fit_toys/FitToys_b2luigi.py`; `lgbm_binary_v1`, `lgbm_multiclass_v3`, `BDT_multi:softprob.json` and the
`eval_result_v*.json` (read by code or not clearly tied to a deleted model). All remain in the git history.

### B4-p0: p₀ of the p\*_D parameter fixed for the first run (AGREED, user 2026-12-08)
**Context/facts.** At A = 0 the factor 1 − A exp(−p\*_D/p₀) does not depend on p₀, so p₀ cannot be fitted from the
start (singular Fisher matrix, B4-code). Fixed parameters are not written to the output's `parameters`; the tuned
weights then use the start value 0.4 GeV. **Options.** (a) p₀ fixed at 0.4 GeV, only A fitted; (b) both free from the
start. **Decision.** (a) for the first 3D run (user). p₀ is freed (`--free-pd-p0`) only if A comes out clearly
non-zero, with a scan of p₀ as a cross-check. **Now in:** PART_B_PLAN.md, 5; code default since B4-code.

### B4-code: the p\*_D parameter and the 3D target in the code (DONE, user 2026-12-08)
**Context/facts.** User (2026-12-08): go ahead; the two truth files with `pCMS` are committed; the truth script runs
only on the local MC16rd sample, never on the grid (the grid usage is removed: it was only text in the script's
docstring and `scripts/README.md`, no separate script). Truth (`model_norms.py`, rerun 2026-12-08): the B content is
identical to the old JSON; every D± is matched to its ancestor B decay; generated D± per D-side PYTHIA cell: B⁰
n1_py_same 109573 (mean p 0.89 GeV), n1_py_other 1, n1_py_rest 277, n2_py 17602 (0.55 GeV; 3914 decays with two D±),
n2_ds_py 2398; B⁺ n1_py_same 0, n1_py_other 11176 (0.75 GeV), n1_py_rest 17, n2_py 9586 (0.54 GeV; 1827 with two D±),
n2_ds_py 1100. **Done.** (1) The exact generator-level normalization (N1) instead of the provisional one, since the
truth files arrived: per (|B|, cell) over the generated D± spectrum; cells with < 200 D± pooled over |B|, then over
all cells. (2) `pd_A` (start 0, no prior, limit < 1) fitted; `pd_p0` (start 0.4 GeV, limit > 0) fixed by default,
because at A = 0 it has no effect and the Fisher matrix would be singular (`--free-pd-p0` frees it; open point for the
user). (3) `--fit-model kinematic-3d` (B4-target, B4-binning), with the per-channel p\*_ℓ lower edge, the bin
counts printed, and the MissM2 × p_D_l check PDF. **Caveats.** The per-decay rate in decays with two D± is conserved
only on average; the slope and p\*_D factors are normalized separately. **Tests.** `test_pd_factor` (rate per cell,
fallback, weights, limits, old norms file), `test_kinematic_3d_target` (edges, overflow, Asimov recovery of pd_A,
run outputs). **Now in:** BBBAR_MODEL.md, 6.14; BBBAR_FIT.md, 2.2; PART_B_PLAN.md, 5; scripts/README.md.

### B4-pD-norm: normalization of the p\*_D weight (AGREED, user 2026-12-08)
**Context/facts.** B4-pD-form: w = 1 − A exp(−p\*_D / p₀) divided by ⟨w⟩, so that each PYTHIA cell keeps its rate and
A, p₀ do not trade with N₁, N₂. a, ε (and s_gap) are normalized at generator level (`Samples/mc_truth/truth_{mixed,
charged}.root` from `scripts/mc_truth/b_decay_truth_basf2.py`, `scripts/mc_truth/model_norms.py`); the truth
files hold every generated D⁺ with its ancestor B (`charm_Dplus`, 50 293 entries in the charged file) but no momentum.
The reconstruction and selection efficiency depends strongly on p\*_D and differs between CC, WC and the SR.
**Options.** (N1) generator level per (|B|, PYTHIA cell), with the D⁺ CMS momentum added to the truth job; (N2) over
selected reconstructed events (efficiency-biased, region-dependent: breaks the transfer); (N3) none (A, p₀ degenerate
with N₁, N₂). **Decision.** (N1) (user); a provisional normalization over all reconstructed true-D MC without a BDT
cut, flagged, until the new truth files exist. **Done 2026-12-08:** `b_decay_truth_basf2.py` writes `pCMS` =
`useCMSFrame(p)` in every charm tree; `check_truth_file.py` prints its range. Caveat: in B decays with two D⁺
(double charm only) the weight follows the reconstructed D⁺ while the normalization counts both; to be quantified.
After the rerun: `model_norms.py` must reproduce the present JSON (B trees unchanged), then the p\*_D normalization is
added to it. Not run here (no basf2; the checker also needs awkward-pandas, absent in the agent container).
**Now in:** PART_B_PLAN.md, 5; BBBAR_MODEL.md, 6.14.

### B4-pD-form: functional form of the p\*_D parameter (AGREED, user 2026-12-08)
**Context/facts.** B4-pD (A′). Data/MC (`lgb_comb`, WC, all components) rises from 0.22 at p\*_D 0-0.1 GeV to ≈ 1 at
1.1-1.3 GeV and above 1 beyond; R_cb (comb+hadB alone) ≈ 0.1 below 0.3 GeV (B3-truth-run1). The parameter acts on
the B that made the D, PYTHIA cells only (`n1_py_*`, `n2_py`, `n2_ds_py`; not the ℓ-side B, unlike a). Design rule:
few smooth parameters, not free bins (BBBAR_MODEL.md, 1.5). **Options.** (F1) exp(b p\*_D), normalized (one
parameter; cannot both suppress the soft region by 3-10 and stay flat above ≈ 1 GeV); (F2) w = 1 − A exp(−p\*_D / p₀),
normalized (A amplitude, 0 = no change, < 1 keeps w > 0; p₀ scale, expected ≈ 0.3-0.6 GeV); (F3) free weights in the
8 p\*_D target bins (7 after normalization). **Decision.** (F2) nominal, (F3) as the cross-check for the systematic
of the form (user). **Reason.** Matches "PYTHIA makes too many soft D": acts at low p\*_D, constant above; the
normalization gives the rise above 1 at high p\*_D. Normalization: next point. **Now in:** PART_B_PLAN.md, 5;
BBBAR_MODEL.md, 6.14.

### B4-binning: binning of the 3D tuning target (AGREED, user 2026-12-08)
**Context/facts** (committed tables, `lgb_comb`, run1 + run2, data). Region sizes (D_M window): e CC 108 k, e WC 67 k,
μ CC 50 k, μ WC 37 k (sidebands 18-68 k). p\*_D 0-0.2 GeV holds 285-860 events per region and interval (≈ 1 %),
where data/MC changes fastest (0.22 → 0.28 → 0.39 in 0.1 GeV steps, e WC). p\*_ℓ: electrons from ≈ 0.2 GeV (median
0.7), muons from ≈ 0.4 GeV (median 1.1), both to ≈ 2.3 GeV. cosθ\*: without a BDT cut 60 % below −0.4; with `lgb_comb`
quartiles ≈ −0.3, 0.2, 0.7. Current rule: equal-width bins between quantile edges, per region and interval. The
likelihood is Poisson with BB-lite (MC 4 × data); mask: raw MC ≥ 1. **Options.** (B1) current rule in 3D; (B2)
equal-population bins per axis and region; (B3) fixed physics edges shared by all regions and intervals; (B4)
adaptive (k-d tree) cells. **Decision.** (B3) (user). **Edges.** p\*_D: 0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.3, 1.7, ∞ (8);
p\*_ℓ: lower edge per channel from the 0.1 % quantile rule (≈ 0.2 e, ≈ 0.4 μ), then 0.6, 0.9, 1.3, 1.7, 2.1, ∞, with an
extra edge at 0.4 for e (≈ 6 bins); cosθ\*: −1, −0.3, 0.2, 0.6, 1 (4); overflow folded; ≈ 190 bins per region and
interval, ≈ 1500 in 8 terms. Mask unchanged, no merging (rectangular grid). **Reason.** Resolution where the deficit
varies (≥ ≈ 285 events per p\*_D bin and region); the same edges make CC, WC and WC-tight comparable and let the p\*_D
parameter share the p\*_D edges. Edges to be confirmed on the first coded run (counts per bin printed). **Now in:**
PART_B_PLAN.md, 5; BBBAR_FIT.md, 2.2 when coded.

### B4-target: the tuning target (AGREED, user 2026-12-08)
**Context/facts.** B4-pD; the model sees the data only through the target (user). With the B at rest in the CMS,
E_B = Ecms / 2 and the reconstructed D_M, MissM2 = (E_B − E\*_D − E\*_ℓ)² − (p\*_D² + p\*_ℓ² + 2 p\*_D p\*_ℓ cosθ\*) and
p_D_l = p\*_D + p\*_ℓ: both are functions of (p\*_D, p\*_ℓ, cosθ\*_Dℓ = `B0_CMS_cos_angle_0_1`), and lose information
(p_D_l cannot tell a slow D with a fast lepton from the reverse). Current target: `kinematic-2d` (MissM2 × p_D_l,
20 × 20 automatic bins, 142-202 in-fit bins per term). `B0_CMS_cos_angle_0_1` is one of the 17 BDT inputs
(p\*_D, p\*_ℓ, MissM2 are not). **Options.** (T1) 3D (p\*_D, p\*_ℓ, cosθ\*), coarse bins (e.g. 8 × 6 × 4); (T2) 3D
(MissM2, p_D_l, p\*_D), same information on SR-aligned axes; (T3) 2D p\*_D × p\*_ℓ (no angle); (T4) `kinematic-2d`
plus a p\*_D shape term (events twice, not a likelihood). **Decision.** (T1) (user). **Reason.** Complete D-ℓ
information; each axis matches a group of parameters (D side, ℓ side, comb vs hadB / SL); a coarse angle axis limits
the BDT sculpting it carries. MissM2 × p_D_l is the check in the CRs and WC-tight; the SR templates stay MissM2 ×
p_D_l. Binning (automatic rule in 3D): next point. **Now in:** PART_B_PLAN.md, 5; BBBAR_FIT.md, 2.2 when coded.

### B4-pD: where the soft-D correction lives in the model (AGREED, user 2026-12-08)
**Context/facts.** B3 (cutflow, cands, tracks): the soft-D deficit (data/MC 0.22-0.32 at p\*_D < 0.1 GeV with
`lgb_comb`) is not a reconstruction, offline-cut, BCS or candidate-count effect; ≈ 95 % of the slow comb+hadB D come
from PYTHIA B decays (B3-modes-run1); neither the slope a nor the normalizations describe it (B3-slope-a). User
(2026-12-08): the model sees the data only through the tuning target, so the target must be the most sensitive one;
events are D, lepton and ROE; MissM2 = (P_B − P_D − P_ℓ)² with the B at rest in the CMS, E_B = Ecms / 2, the
reconstructed D_M, no ROE information; so (MissM2, p_D_l) are functions of p\*_D, p\*_ℓ and the D-ℓ angle in the CMS
(`B0_CMS_cos_angle_0_1`, in the ntuples, within [−1, 1]). New branches would need a re-reconstruction (avoid).
**Options.** (A) a D-side parameter on the PYTHIA classes in the true D momentum in the B frame (needs a new branch);
(A′) the same, in the reconstructed `D_CMS_p` (true D only, resolution a few MeV; the CMS differs from the B frame by
the B motion, ≈ 0.34 GeV); (B) a data-driven weight in reconstructed p\*_D; (C) no parameter, p\*_D only in the
target. **Decision.** (A′) (user). **Reason.** Tied to the truth class of one decay step (transfers to the SR), fitted
with the other parameters (no double counting), no new branch. Normalization within a class: open (correction
2026-12-08: a is normalized at generator level, `Samples/dec/bbbar_model_norms.json`, not over selected events as
first written here; a p\*_D spectrum per cell at generator level does not exist yet). A lepton-side analogue in `ell_CMS_p` only if the
tuning needs it (p\*_ℓ slope +0.07 to +0.20 /GeV vs p\*_D +0.36 to +0.70, B3-run1). Functional form and binning:
with the tuning target (next point). **Now in:** PART_B_PLAN.md, 5; BBBAR_MODEL.md, 6.14.

### B3-tracks-run1: first run of the daughter-track check (finding, analyst 2026-12-08, commit c4bb53a; checked 2026-12-08)
**Context/facts.** Run of B3-tracks, run1 + run2, all MC files; summary redone here (not committed). Consistency:
raw data/MC of `lgb_comb` e WC at p\*_D 0-0.1 / 0.1-0.2 / 0.2-0.3 GeV = 0.218 / 0.279 / 0.391, as before.
**Findings** (`lgb_comb`, window, data / MC reweighted in p\*_D). (1) *Slowest D (p\*_D 0-0.3 GeV), where data/MC is
0.32-0.46:* every daughter variable is flat within errors: K p slope −0.13 to +0.06 /GeV (± 0.11-0.17), first bin
(0.3-0.4 GeV) 0.98-1.01 ± 0.03-0.05; faster π flat; slower π: candidates below 0.2 GeV are 4-5 % of the slice, with
data/MC 0.78-0.93 ± 0.09-0.14 there, i.e. ≤ 1 % of the yield; no dip at the K or π momentum cuts. (2) *Effects at all
p\*_D (not soft-D specific; abnormal, raised):* (a) at fixed p\*_D the K momentum spectrum is harder in data (slope
+0.11 to +0.23 /GeV for p\*_D > 0.3 GeV, χ²/ndf up to 125/7) and the faster π softer (first bin 1.1-1.27): the
momentum sharing among the D daughters differs (D⁺ → K⁻π⁺π⁺ Dalitz model in MC, or a momentum-dependent tracking /
PID correction); (b) the D vertex χ² shape differs (data/MC 1.10-1.17 in the first bin 0-0.5 for p\*_D > 0.6 GeV,
χ²/ndf ≈ 100-300/15); (c) slow pions (0.1-0.2 GeV) are 3-15 % low in data in every slice. None of these changes the
yield by more than a few %. **Conclusion.** The soft-D deficit (factor 3-4) is not made by the reconstruction of the
D daughters, nor by the offline cut, the BCS or the candidate count: it is in the events, i.e. in the physics model
of the soft D (PYTHIA high-multiplicity B decays, B3-modes-run1). **Now in:** PART_B_PLAN.md, 5.

### B3-tracks: does the reconstruction of the D daughters make the soft-D deficit? (AGREED, user 2026-12-08)
**Context/facts.** B3-cutflow-run1: the offline cut does not make the deficit; left are the reconstruction cuts
(`Recon_scripts/2_Reconstruction.py`: K p > 0.3 GeV and kaonIDNN > 0.9, π p > 0.1 GeV and pionIDNN > 0.1, D
`vtxReChi2` < 13) and the physics model. Slow D have slow daughters. **Options.** (a) data/MC of the daughters (lab
momenta, polar angles, D vertex χ²) for slow D; (b) a data-driven p\*_D correction of PYTHIA comb+hadB in the tuning;
(c) the BDT inputs for slow D. **Decision.** (a) (user). **Reason.** A tracking, PID or vertexing effect near a cut
would need a different correction than the B-decay model. **Coded and tested 2026-12-08:**
`6_BBbkg_diagnostics.py --tracks`; levels no cut and `lgb_comb` (BCS, offline cut, blinding as before), D_M window;
2D tables p\*_D (0.1 GeV to 1.2, then 1.2-1.6-2.0-3.0) × variable for K p, slower and faster π p, cosθ of K and
of the slower π, D vtxReChi2; MC as one total (`_tracks.csv`, ≈ 65 k rows). At derivation the MC is scaled to the
data in every p\*_D row and data / reweighted MC is shown vs the variable in p\*_D slices 0-0.3, 0.3-0.6, 0.6-1.2,
1.2-3 GeV: a pure p\*_D deficit is flat at 1; a reconstruction effect shows near its cut (dashed). Per curve: slope,
χ²/ndf, first bin (`_tracks_summary.csv` with `--summaries`; errors statistical, row weights taken as exact). Toy
check: a 50 % data loss of slow pions below 0.2 GeV at p\*_D < 0.3 shows as a dip to ≈ 0.6 in the first bins, the
other variables stay at 1. PID variables (kaonIDNN, pionIDNN) are not read by the loader and are not included.
Also: the `--cutflow` PDF now shows each term's efficiency and its data/MC ratio in separate panels (one y-axis
each; PDF redone from the committed table). 28 tests pass. The analyst runs it. **Now in:** PART_B_PLAN.md, 5.

### B3-cutflow-run1: first run of the offline-cut flow (finding, analyst 2026-12-08, commit ef5fcd7; checked 2026-12-08)
**Context/facts.** Run of B3-cutflow (after B3-speed), run1 + run2, all MC files; derived `_cutflow_eff.csv` redone
here (`--from-csv --summaries`, not committed). Consistency: the full-cut level reproduces the earlier runs
(`lgb_comb` e WC window, p\*_D 0-0.1 GeV: data/MC 0.218 ± 0.026, as B3-cands-run1). **Findings.** (1) *The deficit is
there without the offline cut.* `lgb_comb`, window, p\*_D 0-0.1 GeV, data/MC without → with the offline cut: e WC
0.240 → 0.218, e CC 0.293 → 0.273, μ WC 0.265 → 0.238, μ CC 0.316 → 0.293; no BDT cut: e WC 0.465 → 0.393, μ WC
0.427 → 0.364, e CC 0.553 → 0.509, μ CC 0.582 → 0.561. (2) *Per term* (data/MC of the term efficiency, N-1):
`roeDeltae > -4`, `B0_dr < 0.1`, `ell_p < 4` are 1.00 within ≈ 0.5 % at all p\*_D; `roeMbc > 5` is 0.96-0.99, flat
in p\*_D; `roeDeltae < 1` is the only p\*_D-dependent term: 0.83-0.89 at p\*_D < 0.2 GeV in WC (e and μ, both bases),
0.92-0.99 in CC, 1.00 above ≈ 0.6 GeV. It adds ≈ 10-15 % to the WC deficit at the lowest p\*_D, not the factor 4.
(3) *Cut variables.* For slow D (`lgb_comb`, no offline cut, e WC, p\*_D 0-0.6 GeV) data/MC is ≈ 0.52-0.59 in every
roeΔE bin from −3 to 2 GeV (0.65 at 2-3 GeV) and 0.53-0.59 in every roeMbc bin from 4.6 to 5.3 GeV: the deficit is
not in any corner of the cut variables. **Conclusion.** The offline cut is ruled out as the cause; the soft-D deficit
is in the events as reconstructed. Remaining technical suspects: the reconstruction cuts (D vertex, track PID and
momentum: slow D have slow daughters). The PDF (17 pages) shows the term efficiency and its data/MC ratio on two
y-axes; to be split into two panels at the next PDF change. **Now in:** PART_B_PLAN.md, 5.

### B3-speed: `--cutflow` ran past the time limit; PID weight and MC labels once per chunk (AGREED, user 2026-12-08)
**Context/facts.** The analyst's `--cutflow` run (from a terminal) was stopped by the time limit. Per chunk of
candidates the mode has 20 levels (2 bases × no cut, full cut, 5 N-1, 3 p\*_D slices), and for MC each level called
`apply_pid_corrections` (13 PID tables read from disk, 4 `sysvar` calls) and `classify_mc_dict` again; reading
without the offline cut also gives more chunks. A candidate's PID weight and MC labels do not depend on the level.
**Options.** (a) PID weight and labels once per chunk for the union of the selected candidates, reused at every
level (same numbers); (b) split the job per run / channel / charge plus a merge step; (c) fewer levels. **Decision.**
(a) (user), "also other places that you think applicable". **Reason.** Exact, no loss of information. **Done
2026-12-08.** `6_BBbkg_diagnostics.py`: `mc_labels` / `attach_labels` in `_process_frame` (every mode: PID calls
per chunk 20 → 1 in `--cutflow`, 3 → 1 by default, 2 → 1 in `--cands`); level columns such as `n_cand` stay those of
the level. `utilities.py`: PID tables read once per process (`_pid_table`, a copy is returned) and the LightGBM model
loaded once (`_booster`, in `apply_mva_bcs`). `bbbar_io.load_region`: nominal PID weight only (`n_variations=1`; the
100 default toys were never used). New test: histograms with one PID call per chunk equal the per-level way
(`--cutflow`, `--cands`, rtol 1e-12). Not timed here (no `sysvar` or ntuples in the agent container). If a run is
still too long: option (b). **Now in:** PART_B_PLAN.md, 5.

### B3-cutflow: does an offline-cut term make the soft-D deficit? (AGREED, user 2026-12-07)
**Context/facts.** B3-cands-run1: the deficit is in the event yield, not in the BCS or the candidate count. The
ntuples are read with `utilities.offline_cut` = `(5<B0_roeMbc_my_mask) & (-4<B0_roeDeltae_my_mask) &
(B0_roeDeltae_my_mask<1) & (B0_dr<0.1) & (ell_p<4)` (`bbbar_io._load`); the ROE quantities depend on the extra
tracks and photons, as does the deficit. **Options.** (a) cut flow: read without the offline cut, data/MC vs p\*_D
with and without each term, and the cut variables in p\*_D slices; (b) the BDT inputs for soft D only (why `lgb_comb`
doubles the effect); (c) a data-driven p\*_D correction in the tuning. **Decision.** (a) (user). **Reason.** Rule out
a technical cause before any correction. **Later.** Coded and tested 2026-12-07: `6_BBbkg_diagnostics.py --cutflow`;
files read in chunks of whole events without the offline cut; bases no cut and `lgb_comb`, each level → BCS:
no offline cut, full cut, and the cut without each of its five terms (N-1); the efficiency of each term = full / N-1
in data and MC vs p\*_D and nROE, and its data/MC ratio; the four cut variables (data vs MC shapes, no offline cut) in
p\*_D slices 0-0.6, 0.6-1.2, 1.2-3 GeV. Blinding stricter than the other modes: an event is removed if any candidate
passes `lgb_tight`, with or without the offline cut. Caveats: the BDT uses roeMbc and roeDeltaE, so for `lgb_comb`
without the offline cut it extrapolates; the D vertex cut (`vtxReChi2 < 13`) is applied at reconstruction and cannot
be tested; per bin the BCS can move a candidate once a term is applied (≈ 1.1 candidates per event), so a bin
efficiency can exceed 1 slightly. Outputs `_cutflow.csv`, `.json`, US Letter PDF; derived `_cutflow_eff.csv` (with
`--summaries`). Reading without the offline cut takes more time and memory than the other modes. 25 tests pass.
The analyst runs it. **Now in:** PART_B_PLAN.md, 5.

### B3-cands-run1: first run of the candidate check (finding, analyst 2026-12-07, commit 4da1f45; checked 2026-12-07)
**Context/facts.** Run of B3-cands, run1 + run2; derived tables redone here (`--from-csv --summaries`, not
committed). BCS totals equal the earlier runs (e.g. `lgb_comb` e CC window 107758 / 138727.4). **Findings.**
(1) *Few extra candidates.* With `lgb_comb` an event has on average 1.01-1.06 candidates (all candidates / BCS ≈ 1.02
in the window), without a BDT cut 1.03-1.31 (≈ 1.12). (2) *BCS is not the cause.* Data/MC of all candidates equals
that of the BCS candidate in every p\*_D and nROE bin: double ratio 1.00 within ≈ 1-3 % (e.g. `lgb_comb` e WC,
p\*_D 0-0.1 GeV: 0.218 ± 0.026 BCS, 0.221 ± 0.026 all; 0.1-0.2: 0.279 / 0.279). (3) *Candidate count agrees.* The
mean number of candidates per event in data equals MC to ≤ 1 % at every p\*_D and nROE (e.g. 0.992-1.003 in
p\*_D for `lgb_comb` e CC; worst 0.94 ± 0.01 in the last nROE bin, μ WC, `lgb_comb`). **Conclusion.** The soft-D
deficit is in the event yield after the reconstruction and the offline cut, not in the candidate count or the BCS.
It is milder without a BDT cut (data/MC 0.36-0.56 at p\*_D 0-0.1 GeV) than with `lgb_comb` (0.22-0.29). Remaining
technical suspects: the offline cut (`B0_roeMbc_my_mask` > 5, − 4 < `B0_roeDeltae_my_mask` < 1, `B0_dr` < 0.1,
`ell_p` < 4; `utilities.offline_cut`) and the reconstruction cuts (D vertex `vtxReChi2` < 13, track PID and momentum
cuts, `Recon_scripts/2_Reconstruction.py`). **Now in:** PART_B_PLAN.md, 5.

### B3-cands: does the candidate selection make the soft-D deficit? (AGREED, user 2026-12-07)
**Context/facts.** B3-slope-a: a factor ≈ 10 in p\*_D inside the PYTHIA soft D cannot come from the multiplicity
slope; a technical cause should be ruled out first. The BCS keeps the candidate with minimum `B_D_ReChi2` per event
among all candidates of the level, both D_M intervals (`best_candidates`); R_cb falls to ≈ 0 at low p\*_D and high
nROE (B3-truth-run1), where events have many tracks and so many D⁺ → K⁻π⁺π⁺ combinations. **Options.** (a) compare
data and MC in the number of candidates per event (vs p\*_D and nROE) and in the distributions before the BCS;
(b) accept it as physics and give the tuning a p\*_D-dependent PYTHIA weight; (c) go to the tuning fit with p\*_D as
an observable. **Decision.** (a) (user). **Reason.** A candidate-count or BCS effect would make a correction of the
B decays wrong. **Later.** Coded and tested 2026-12-07: `6_BBbkg_diagnostics.py --cands`; levels no cut and
`lgb_comb` (blinding as before), per run; '<level>' (BCS candidate) and '<level>/all' (every candidate passing the
level) in p\*_D, nROE, p\*_ℓ and n_cand (candidates per event at the level); mean n_cand per p\*_D and nROE bin in
data and MC (and per MC group). Derived (with `--summaries`): `_cands_ratios.csv` (data/MC of BCS and of all
candidates on common MERGE-20 bins, double ratio), `_cands_means.csv`. Outputs `_cands.csv`, `_cands_counts.csv`,
`.json`, US Letter PDF. Reading: if data/MC of all candidates is flat where the BCS one falls, the BCS is
involved; if both fall alike, the deficit is in the events. Errors of all-candidate histograms treat candidates as
independent. 22 tests pass. The analyst runs it. **Now in:** PART_B_PLAN.md, 5.

### OUT-SLIM: fewer output files of script 6 (DONE, user 2026-12-07)
**Context/facts.** The first `--modes` run wrote a 130 MB cell table (above GitHub's 100 MB limit); every mode
also wrote derived tables (summaries, ranking, transfer) that are redone from the histogram table in seconds, and
each histogram table repeated the run sum 'all' (= run1 + run2). **Request (user).** Reduce the output files of
script 6 when they are large and unnecessary, keep only the necessary ones, remove those no longer needed.
**Done.** (1) Histogram tables no longer store run 'all' (recomputed on reading; `--inputs` keeps 'all' and
'offres' as before): about − 1/3 in size. (2) Derived tables (`_summary`, `_ranking`, `_transfer`,
`_grid_summary`, `_truth_summary`, `_truth_grid_summary`, `_modes_summary`, `_modes_mult_summary`) are written only
with `--summaries` (also with `--from-csv`), and are no longer committed. (3) `--modes`: one table `_modes.csv`
(column `split`: group / mult) instead of two, and `_modes_cells.csv` holds only the group totals and the 25 leading
final states per cell, run sum (≈ 0.7 MB instead of 130 MB); the gzip variant of 2026-12-07 is dropped. Kept per
mode: histogram table(s), `_truth_parents.csv`, `_modes_cells.csv`, `.json`, PDF. (4) The committed outputs were
converted; every derived table rebuilt from the slim tables equals the old one (all rows and numbers), and the
PDFs were regenerated from them. Other `BBbkg_weights/` files (tuning, c propagation, priors, old
`best_bbbar_weights_*`) belong to other scripts and were not touched. 20 tests pass. **Now in:**
`scripts/README.md`, docstring of `6_BBbkg_diagnostics.py`.

### B3-slope-a: can the PYTHIA multiplicity slope make the soft-D shape? (finding, user 2026-12-07 option (a); done 2026-12-07)
**Context/facts.** B3-modes-run1: soft D come from many-body PYTHIA decays; group normalizations alone do not fit.
The BBbar model has the slope a: each PYTHIA decay weighted exp(a n) / ⟨exp(a n)⟩, n = stored daughters
(BBBAR_MODEL.md, 6.7). **Options** (2026-12-07): (a) quick fit here from the committed tables; (b) a joint
PYTHIA × multiplicity label and a rerun; (c) the tuning fit with a free and p\*_D as an observable. **Decision.**
(a) (user). **Method (approximate).** Per selection, fit data in p\*_D bins (window, run sum, MERGE-20 bins) with
R × (MC not comb + hadB) + comb + hadB, where the PYTHIA part of comb + hadB (share N1 + N2 PYTHIA per bin) is spread
over n = 3, 4, 5, 6, 7 (7+ = full list) with the multiplicity shares of that bin (PYTHIA assumed to have the same
n distribution as all ≥ 3-body decays of the bin) and weighted N exp(a n)/⟨exp(a n)⟩; exclusive and semileptonic
decays at MC. Free: a, N, R; statistical errors only. **Result.** Unconstrained, the fit runs off to unphysical values
(N < 0, |a| ≈ 20). With bounds (a in [− 2, 2], N in [0, 3], R in [0.8, 1.3]) every fit ends on a bound (a = − 2,
N → 0 or R at its limit), χ²/ndf 6-300 (`lgb_comb` WC: 1194/27 e, 799/25 μ, from 2084/28 and 1593/26 at a = 0; no gain at all in CC or without a BDT
cut). **Conclusion.** A multiplicity slope cannot make the shape: the multiplicity mix changes slowly with p\*_D
(share of ≥ 5 bodies 75 % → 47 % from 0 to 0.7 GeV) while data/MC changes by × 3, and below 0.3 GeV the other
groups alone already fill the data, so the PYTHIA soft D would need a factor ≈ 0.1 there but ≈ 1 at 1 GeV. That is
a strong p\*_D dependence inside the PYTHIA decays (their D spectrum), or a non-physics (reconstruction /
candidate-selection) cause. The approximation (PYTHIA n shares) does not change this: the failure comes from the
p\*_D lever, not from the n split. **Raised as abnormal.** A factor ≈ 10 in the soft-D yield of generic B decays
is large for generator mis-modeling alone; a technical cause should be ruled out first. **Now in:** PART_B_PLAN.md, 5.

### B3-modes-run1: first run of the B-decay-mode check (finding, analyst 2026-12-07, commit bcf4b98; checked 2026-12-07)
**Context/facts.** Run of B3-modes, run1 + run2; `_modes_cells.csv` (130 MB) not committed, the checks below use the
summaries (`_modes_summary.csv`, `_modes_mult_summary.csv`, `_modes_cells_summary.csv`). **Findings** (`lgb_comb`,
window, comb + hadB). (1) *Model groups.* Below p\*_D = 0.3 GeV ≈ 95 % of comb + hadB are PYTHIA decays (WC: N1 PYTHIA
≈ 60-64 %, N2 PYTHIA ≈ 28-32 %; CC: ≈ 42-47 % each); measured exclusive decays are ≤ 3 %. With rising p\*_D the
measured hadronic share grows (≈ 17 % at 1 GeV, ≈ 55 % above 1.6 GeV; leading modes B → D D_s(\*), D D_s0\*) and the
PYTHIA share falls; data/MC follows the same trend. Semileptonic ≤ 2 % below 0.6 GeV. (2) *Multiplicity.* Below
0.3 GeV ≈ 75 % of the D come from B decays with ≥ 5 daughters (≈ 30-37 % with a full 7-slot list) and ≤ 1 % from
2-body decays; above 1.5 GeV ≈ 45-60 % are 2-body. (3) *No single mode.* The 25 leading final states hold only
≈ 5 % of comb + hadB below 0.3 GeV (≈ 9 % at 0.3-0.6, 33 % at 1.2-3 GeV): the soft D come from a very wide set of
many-body PYTHIA decays (e.g. D D̄ K(\*) + light mesons, Λ_c pairs). (4) *Normalizations alone do not fit.* A rough
check (scale factors per group, or per multiplicity class, fitted to data/MC in p\*_D; other groups free in one
factor; statistical errors only) gives χ²/ndf ≈ 3-15 and pins every PYTHIA scale at 0, which is unphysical: the
mismatch is a shape (the p\*_D spectrum or the multiplicity of PYTHIA decays), not a rate. The model already has a
shape parameter for this, the PYTHIA multiplicity slope a (exp(a n), BBBAR_MODEL.md, 6.7). **Interpretation
(not shown).** MC makes too many many-body B → D X decays with a soft D, or makes their D too soft; this would also
give the nROE dependence of B3-truth-run1. **Now in:** PART_B_PLAN.md, 5.

### B3-modes: which B decays make the soft D? (AGREED, user 2026-12-07)
**Context/facts.** B3-truth-run1: no D parent carries the soft-D excess, and at fixed p\*_D R_cb depends on nROE.
Size of the effect (user question, 2026-12-07; `_truth_summary.csv`, run sum, window, all MC): the deficit is not
in one or two bins. In `lgb_comb` WC it spans p\*_D 0-1.0 GeV, falling smoothly from data/MC 0.22 (0-0.1 GeV) to
0.76 (0.9-1.0 GeV); every 0.1 GeV bin has ≥ 49 data events (≥ 461 above 0.1 GeV) and a statistical error ≤ 3 % on
data/MC, far below the 20 % of MERGE-20. With MC normalized to the data total, the bins below 0.6 GeV are 16-39 σ
low (statistical only). Below 0.6 GeV are ≈ 23-25 % of the MC in WC (≈ 19-21 % in CC): e WC 10140 data vs 19793 MC,
μ WC 5614 vs 11668; without a BDT cut 0.72-0.84. The 7-10 × factor applies to comb + hadB alone after the other groups
are subtracted, and only below 0.3 GeV. Systematics (e.g. slow-track efficiency) are not included. The ntuples store
the daughters of the ancestor B of the D (`D_<511|521>_<i>_daughterPDG`, 7 slots, `Recon_scripts/2_Reconstruction.py`)
and `scripts/tools/bbbar_model.py` already sorts them into the classes of the BBbar model. **Options.** (a) split
comb + hadB by the decay of the ancestor B of the D in p\*_D and nROE (model groups, multiplicity, leading final
states with enrichment); (b) a data-driven p\*_D × nROE weight without looking for the cause; (c) the CC
question first (sig+norm scale fitted with comb + hadB at 1.2-2.0 GeV). **Decision.** (a) (user). **Reason.** Know
which decays MC overproduces before a correction is designed; the model groups map onto the tuning parameters.
**Later.** Coded and tested 2026-12-07: `6_BBbkg_diagnostics.py --modes`; levels no cut and `lgb_comb` (blinding as
before), per run; comb + hadB split (1) by the groups of `bbbar_model.CLASSES` merged into meas. hadronic, N1 excl.,
N1 PYTHIA, N2 excl., N2 PYTHIA, SL r_SL, SL broad+gap, other, no B, and (2) by multiplicity (SL; hadronic 2-, 3-,
4-, 5-, 6-body; 7+ = list full; PHOTOS photons not counted), in p\*_D, nROE, p\*_ℓ; final-state table of the window
comb + hadB in p\*_D (0-0.3, 0.3-0.6, 0.6-1.2, 1.2-3 GeV) × nROE (0-6, 7-9, ≥ 10, all) with share, MC error and
enrichment against p\*_D 1.2-3 GeV (top 25 per cell). Outputs `_modes.csv`, `_modes_mult.csv`, `_modes_cells.csv` (since 2026-12-07 `_modes_cells.csv.gz`: the plain file of the first run was 130 MB, above GitHub's 100 MB),
`_modes_summary.csv`, `_modes_mult_summary.csv`, `_modes_cells_summary.csv`, `.json`, US Letter PDF. 20 tests pass.
The analyst runs it. **Now in:** PART_B_PLAN.md, 5.

### B3-truth-run1: first run of the truth check (finding, analyst 2026-12-07, commit 7fd45fe; checked 2026-12-07)
**Context/facts.** Run of B3-truth, levels no cut and `lgb_comb`, run1 + run2; counts equal the grid run
(e.g. `lgb_comb` e CC window data/MC 107758 / 138727.4 = 0.777). Numbers below: run sum, window, MERGE-20 bins.
**Findings.** (1) *D parent.* The comb + hadB parent mix hardly moves with p\*_D: below 1.2 GeV ≈ 70-78 % D directly
from a B (mother B⁰ or B⁺, grandmother Υ(4S)) and ≈ 21-28 % D\*+ from a B; D\*\* 0-9 % (rising with p\*_D); ψ(3770)
≤ 3 %; D\*+ not from a B ≤ 3 %; D_s\*\* and none 0. At 1.2-1.6 GeV the D\*+ share rises to ≈ 30-35 %; above 2.2 GeV
almost all D come directly from a B. Data/MC meanwhile goes from ≈ 0.22 to ≈ 1.3. So no parent category carries the
soft excess; "D directly from a B" does not say which B decay. Same in e and μ, WC and CC, with and without `lgb_comb`.
(2) *p\*_D × nROE* (`lgb_comb`, R_cb). nROE is a second effect, not only a proxy for p\*_D, and its sign flips with
p\*_D. Below 0.6 GeV R_cb falls with nROE (e WC: 0.39 ± 0.10 → 0.08 ± 0.02 from nROE 0-3 to 7-9 at p\*_D < 0.3;
0.47 → 0.11 at 0.3-0.6 GeV) and reaches ≈ 0 above nROE 10, i.e. the window data there are already filled by fake D,
continuum and the rest. Above 1.2 GeV R_cb rises with nROE (μ WC 1.8-2.1 GeV: 1.35 ± 0.11 → 2.11 ± 0.16; e WC
weaker: 1.41 → 1.62). Same pattern without `lgb_comb`. (3) *CC.* sig+norm is ≈ 1-5 % of the window MC below 0.6 GeV
but 20-29 % at 1.2-2.0 GeV (e and μ), exactly where CC data/MC (≈ 0.84-0.92) stays below WC (≈ 0.92-1.4).
sig+norm there is ≈ 30-50 % D directly from a B, 25-35 % D\*+ from a B, ≈ 20-25 % D\*\*. A too-high sig+norm
(e.g. D\*\*ℓν) is one possible cause, not shown. (4) Highest p\*_D bin (2.5-3 GeV): R_cb undefined (comb + hadB MC
≈ 0), flagged low_stat; ignore. **Raised as abnormal.** The low-p\*_D, high-nROE corner: MC comb + hadB with almost
no data counterpart. Together with (2) this looks like a multiplicity / soft-track effect in generic B decays, not a
single D source. **Now in:** PART_B_PLAN.md, 5.

### B3-grid-run1: first run of the grid check (finding, analyst 2026-12-07, commit a505e14; checked 2026-12-07)
**Context/facts.** Outputs `BBbkg_weights/bbbar_diagnostics_CC+WC_e+mu_run1+run2_grid*` (rule MERGE-20 applied by the
script). Window and sideband counts equal those of the default run in every cell; sub-ranges sum to the sidebands.
(1) **Fake-D transfer holds.** No cut, fakeD_prob > 0.8 (window 94-95 % fake D): window/sideband data/MC 1.023/1.011
(e CC), 1.027/1.026 (e WC), 1.017/1.000 (μ CC), 1.023/1.020 (μ WC). Inside the sidebands data/MC rises from low to
high D_M by ≈ 1-6 % (e.g. e CC no cut, fakeD_prob < 0.05: 1.02-1.03 in sbL, 1.09 in sbH; after `lgb_comb` 0.89-0.92
vs 0.92-0.99); the sidebands are symmetric about the window, so a linear trend averages out. (2) **The fakeD_prob
dependence is the p\*_D effect.** WC (no sig+norm; comb + hadB 50-85 % of the window): at fixed p\*_D, R_cb is the same
in every fakeD_prob row and every combinatorial_prob row within ≈ 0.05 (e WC no cut, p\*_D 0.9-1.2 GeV: 0.80/0.78/
0.79/0.78/0.84/0.77 for fakeD_prob 0-0.05 … 0.5-0.8), and nearly the same with and without `lgb_comb` (comb level ≈ 5 %
lower). (3) **R_cb rises steeply with p\*_D**, the same in e and μ WC (comb level, fakeD_prob < 0.05): 0.14/0.10 (p\*_D
< 0.3 GeV), 0.38/0.36 (0.3-0.6), 0.56/0.51, 0.73/0.72, 0.95/0.98 (1.2-1.5), 1.13/1.16, 1.39/1.46 (1.8-2.1), 1.33/1.32
(> 2.1); errors 0.02-0.11. So the MC comb + hadB p\*_D spectrum is much softer than the data: about 7-10 × too many D
below 0.3 GeV, 25-35 % too few above 1.5 GeV. In the WC window the MC mix hardly changes with p\*_D (comb + hadB
≈ 0.68-0.74 of the MC below 1.5 GeV), so it is a shape, not a composition effect. (4) **CC:** R_cb is lower than in WC
at 0.6-1.8 GeV (e 0.42-0.85 vs 0.56-1.13), where sig+norm is 15-44 % of the true D; R_trueD (one factor for all true
D) is 0.22 → 1.10 (e), 0.25 → 1.07 (μ). Either sig+norm is also over-predicted at mid p\*_D, or CC comb + hadB (with
its charm-origin leptons) differs from WC; these tables cannot tell. (5) **nROE:** R_cb falls with nROE (e WC no cut,
fakeD_prob < 0.05: 1.05 at 0-3 tracks → 0.43 ± 0.18 at ≥ 14) and still depends on fakeD_prob at fixed nROE; nROE and
p\*_D are correlated (soft D come with busier events), so these tables cannot say whether nROE is a separate effect.
(6) **Runs:** run2 − run1 ≈ +0.02-0.03 in window data/MC and R_fD, no shape difference in R_cb (mean pull < 1): the
run offset is a normalization. (7) 'other' (fake ℓ, fake tracks, other) is 4-6 % of the window MC, 2 % of the
sidebands: too small to matter. **Abnormal, raised:** a factor 7-10 over-prediction of soft D (p\*_D < 0.3 GeV) in
the comb + hadB background is far beyond a usual generator tuning; a technical cause (truth matching, a soft-track
or vertexing difference, MC weights) is not excluded. The ntuples carry `D_genMotherPDG` and `D_genGMPDG`, so the
soft D can be traced to their parents. **Decision.** None yet; next point with the user. **Now in:** PART_B_PLAN.md, 5.

### MERGE-20: merge bins until the error is at most 20 % (AGREED, user 2026-12-06; standing rule)
**Context/facts.** User (2026-12-06): when error bars exceed about 20 %, bins should be wider; otherwise the noise is
too large for conclusions. A 20 % data error is about 25 events. Merging driven by the data/MC values could create or
hide a trend; fine bins can be merged later, merged ones cannot be split. **Options.** (a) merge in the summary and
plots, the CSV keeps the fine bins; cells still above 20 % greyed out and flagged; (b) grey out and flag only; (c)
coarser fixed bins. **Decision.** (a), for every diagnostic, the existing ones and future ones (user). **Reason.**
Conclusions only from bins known to 20 %, without losing the fine information. **Rule.** Adjacent bins are merged, left
to right, until the statistical error (data and MC) of the quantity shown is ≤ 0.2 (relative for data/MC; absolute for
the R estimates of the grid, which are ratios near 1); the decision uses the errors (counts), never the values; the
run sum decides and run1 / run2 use the same edges; curves shown together share edges (a curve empty in a bin does not
block it); a failing last group joins the one before; merged points sit at the MC-weighted centre; whatever stays above
0.2 is drawn hollow / hatched and flagged (`low_stat`, `lowstat_bins_<var>`). **Later.** Coded 2026-12-06 in
`6_BBbkg_diagnostics.py` (`merge_groups`, `group_centers`; summary slopes and χ², ratio and stack pages, grid cells
along y, transfer table along fakeD_prob); `--from-csv` redoes summaries and PDFs from a committed table without
ntuples. Applied to the committed outputs of B3-run1 and B3-inputs-run1 (summaries, ranking, PDFs, JSON note; tables
unchanged): overall ratios unchanged; on-resonance slopes moved by ≤ 1.1σ (default mode ≤ 1.0σ); top-3 of the input
ranking changed in 1 of 64 on-resonance selections (nROE and KSFWV5 swapped in μ WC comb_hi window) and in 22 of 64
small off-resonance ones (order among nROE, roeDeltaE and the KSFW moments, and off-resonance `lgb_comb`, ≈ 1.5k
events, merged to 3-10 bins); the conclusions of B3-run1 and B3-inputs-run1 stand. One number changed: off-resonance
normalized nROE data/MC at ≥ 13 tracks "up to 4.9 ± 1.2" becomes 4.2-4.4 ± 0.6-0.9 (e sidebands); 2.3-2.9 ± 0.2-0.5
at ≥ 12 elsewhere. **Now in:** PART_B_PLAN.md, 5; NEXT_SESSION.md (working rules).

### B3-grid: 2D grid check of the window deficit (AGREED, user 2026-12-06)
**Context/facts.** B3-inputs-run1: after `lgb_comb` the window deficit sits at p\*_D < 1.2 GeV; fake D move from
sideband to window within 2 % at fakeD_prob > 0.8; the estimated comb + hadB data/MC depends on fakeD_prob (critic);
run2 is 3-5 % above run1. Open: is the fakeD_prob dependence the low-p\*_D deficit seen another way (low-p\* D look
fake-like), or a separate D-reconstruction effect? Does the fake-D transfer hold at fakeD_prob < 0.5? The ntuples
keep D_M in 1.79-1.82, 1.855-1.885 and 1.92-1.95 (`Recon_scripts/2_Reconstruction.py`, DMcut2). **Options.** (a) a
small extra diagnostic mode (2D tables, sideband sub-ranges, per-run split); (b) go straight to the fingerprint
tests (H1 multiplicity, low-p\* comb + hadB); (c) pause B3. **Decision.** (a) (user). **Reason.** Says which variable a
correction must depend on before one is designed. **Later.** Coded and tested 2026-12-06: `6_BBbkg_diagnostics.py
--grid`; grids fakeD_prob × p\*_D, fakeD_prob × nROE and combinatorial_prob × p\*_D (the last one added: the
deficit also tracks combinatorial_prob); MC in the `--inputs` groups; levels no cut and `lgb_comb` (blinding as
before); run1, run2 and their sum; D_M window, sidebands and sub-ranges sbL_out (< 1.805), sbL_in, sbH_in, sbH_out
(≥ 1.935); per cell R_fD (sideband fake-D data/MC, other groups at MC), R_cb (comb + hadB; continuum, sig+norm,
other at MC), R_cb with continuum × 1.15, R_trueD (one factor for all true-D groups); statistical errors only;
outputs `_grid.csv`, `_grid_summary.csv`, `_grid_transfer.csv`, `.json`, US Letter PDF; no off-resonance samples in
this mode. Independent review 2026-12-06 (three reviewers, two verifiers per finding; the design-finding verifiers
stopped at a usage limit, so those findings were checked here): fixed: a cell with no fake D in the sidebands gave
NaN even with none in the window; error 'nan' for zero data; infinite values and weights in the 2D fill; crash on an
empty table; the run1 e BDT-training note; the transfer page now names the fake-D share per interval and says that
only the sideband sub-ranges test the transfer; grey empty cells, colorbar, scale 0.6-1.4; the continuum × 1.15
labelled a sensitivity variation; exact error formulas tested. Kept: R_fD holds the true-D sideband groups at MC
(second order, pulls R toward 1; both verifiers). Open for the first run: `bkg_fakeTracks` sits in 'other' at MC; its
size is in `other_sb` / `other_win`. With MERGE-20 the summary has two merge schemes per cell ('Rcb' for R_cb,
R_trueD; 'ratio' for data/MC and R_fD). The analyst runs it. **Now in:** PART_B_PLAN.md, 5.

### 1.F4: Piece-1 role in step B1 and the five pieces (record, 2026-11-12 to 2026-11-30)
**Context/facts.** B1 (former B0): 1 classification (2026-11-12/13); 2 PDG (11-17); 3 unmeasured (11-20); 4 priors
(11-27, coded as M1-M6); 5 code layout (1.22). **Now in:** PART_B_PLAN.md.

### 1.22 / Piece 5: code layout and committed inputs (AGREED 2026-11-12; final form PROPOSED 2026-12-04)
**Context/facts.** `Samples/dec/evt_rel08.pdl` the only source of names and codes; `utilities.py` the shared
library. **Options.** none (user decision); final form proposed 2026-12-04 (keep modules, re-export, remove
deprecated).
**Decision.** Commit `evt_rel08.pdl` next to the decay file; separate modules, merge at end of B1. **Reason.**
Testable now. **Later.** Final form deferred until a usable tuning (M6-plan2). **Now in:** BBBAR_MODEL.md, 8;
PART_B_PLAN.md, 3, 15.

### B1-P2-docs: structure of the piece-2 documentation (record, 2026-11-18 and 2026-12-01)
**Context/facts.** Review/record split 11-18; review renumbered 12-01 (0, 1, 2, 3, 4, 6 → 4, 5, 6, 8, 9, 11).
**Later.** 2026-12-05: moved to reference files and this log. **Now in:** this log.

### MC-order (= B1 coding order): order of the coding points and code layout (AGREED, 2026-11-27 to 2026-11-28)
**Context/facts.** No event → row lookup existed, so the class function first; the 4.2 source model was lost.
**Decision.** M1 → M2 → M3 → B2 → M4 → M5 → M6; modules `bbbar_model.py`, `bbbar_toys.py` with tests (user).
**Reason.** Dependencies. **Later.** M4 DONE 12-02, M5 12-04, M6 12-04; also `bbbar_fit.py`, `bbbar_io.py`.
**Now in:** PART_B_PLAN.md, 3; BBBAR_MODEL.md, 8.

### naming 2026-12-01: step numbers, design topics, plan split, region names (DONE, 2026-12-01)
**Context/facts.** Old steps B0-B9; regions "comb CR", "WC", "RS band"; "CR" ambiguous. **Decision.** Steps →
B1-B10; "design topics 1-7"; PLAN_A/B/C; regions SR, CC-comb, WC-comb, WC-tight; RS → CC (user). **Reason.** Name
by charge × BDT cut. **Later.** 2026-12-05: merged into PART_B_PLAN.md. **Now in:** README.md; BBBAR_MODEL.md, 2.2.

### MC-map: map from the old layout of the model-code record (recorded, 2026-12-01)
**Context/facts.** "B0 model code" → "Step B1 model code"; old steps B1 → B2, B3 → B4, B4 → B5, B9 → B10; "piece-4
3.3" → 4.3; "piece-3 3.6" → 3.3. **Now in:** this log; PART_B_PLAN.md.

### PLAN_B history: status updates of the Part B plan (record, 2026-12-01 to 2026-12-05)
**Context/facts.** `PLAN_B_BBBAR_MODEL.md` (retired 2026-12-05): split 12-01; 12-04 M6 run not usable; 12-05
parameter table rewritten. **Now in:** PART_B_PLAN.md; BBBAR_MODEL.md, 6.

### Reorg-2026-12-05: documentation reorganized by topic; this log created (DONE, 2026-12-05)
**Context/facts.** Dated per-step records made current values hard to find; conflicts resolved for the current
source (M5 addendum over M1-d; R 5.8504 / 7.1885; σ(w₃) 0.069; N₁ 1.134 / 1.170; θ from M2; k_etapipi 1.599; r_bg
ln 1.86). **Options.** (a) keep dated records; (b) reference files by topic plus one dated log.
**Decision.** (b) (user, "continue with DECISIONS_LOG.md"). **Reason.** Reference files short and current; history
findable under stable ids. **Later.** Open: README file lists; `scripts/README.md` "12 sample tables" (now 16);
ANALYSIS_CONTEXT 2-3 old reweighting; stale docstrings (`5_BBbkg_tuning.py`, `bbbar_toys.propagate` "per lepton
channel"), "M1 fact N" comments. To check: PART_B_PLAN I8 line, WC-tight blind until B9 then unblinded like the
other CRs (user, 2026-12-05), WC-comb following B7, band to 0.52, rel09 D₁′ℓν weights 0.960 / 0.981; DECAY_TABLE
kinds-of-c row counts and gap-line lists; BBBAR_FIT M4 leading sources (S042.103 15.8 %, φπ 11.8 %, S042.87 10.7 %,
R(D) 10.4 %, R(D\*) 8.1 %); to ANALYSIS_CONTEXT.md: luminosities, the Belle II data/MC rule, R(X)-note
secondary/fake-lepton facts. **Now in:** this log; README.md.

### docs-short: short pages for reading, technical versions apart (DONE, user 2026-12-28)
**Context/facts.** The user asked that all documents are up to date, match the physics done, and are "human readable, readability friendly and pedagogical, not too much details and focus on the
physics and the main goal". The files in `docs/` had 1,000 to 105,000 words, mixed the physics with the run history, and several summaries described the state of early December. **Decision.** `docs/` holds twelve short pages, each on one question, written
new. The long files moved unchanged in structure and section numbers to `docs/details/`; their outdated summaries, status columns and open-item lists were corrected, the long lists of dates at their tops removed (git history). `SR_FIT.md` is a new page.
**Rule from now on.** Short pages: physics, result, next step, no run history. `details/`: methods, numbers, code. This log: every decision.
**Old references.** Code and inputs now cite `docs/details/`. Outputs, notebooks and `Recon_scripts/2_Reconstruction.py` were not touched; "docs/X.md, section N" there means `docs/details/X.md`. **Now in:** docs/README.md, docs/details/README.md.

## 10. Number checks and traced mismatches (2026-12-05)

Mismatches between records traced on the committed CSV/JSON files, and the checks made by the writers of the
reference files.

### MM1: B → D± X, 23.2 vs 23.3 % (traced, 2026-12-05)
**Context/facts.** PDG S049.116 average 23.3 ± 1.2 %; CLEO 1997 alone 23.2 ± 1.3 %. **Decision.** Use **23.3 ± 1.2
%**. **Reason.** 23.3 is the average. **Later.** Applied 2026-12-05 (a748949). **Now in:** BBBAR_MODEL.md, 6.2.

### MM2: MC average D± X 29.8 vs 29.7 %, D⁰ X 67.5 vs 67.2 % (traced, 2026-12-05)
**Context/facts.** f₊₋ = 0.516 gives D± 29.7, D⁰ 67.2; f₀₀ = 0.4861 (used by the toys) gives 29.8 (raw 30.9), 67.1;
67.5 not reproducible. **Options.** (a) keep naming f₊₋ = 0.516; (b) recompute with f₀₀. **Decision.** (b): **D±
29.8, D⁰ 67.1**; pulls +5.4 (PDG) / +2.4 (BaBar). **Reason.** Project's f₀₀. **Now in:** BBBAR_MODEL.md, 6.2, 6.4.

### MM3: B2 rerun change "≤ 0.05 points" vs "CC-comb cells ≤ 0.1" (traced, 2026-12-05)
**Context/facts.** Distances ≤ 0.05, CC-comb shares up to 0.1 (N₁ PYTHIA 39.66 → 39.60 %; run1_e_CC-comb
re-export). **Decision.** Both bounds, as the record shows. **Now in:** BBBAR_MODEL.md, 3.

### MM4: expected σ of s_gap, 0.13 vs 0.095 (finding 2026-12-04; traced 2026-12-05)
**Context/facts.** 0.13 per lepton channel (first M5 run); 0.095 joint (M6.3); 0.13/√2 = 0.092. **Decision.**
Current **0.095 (joint)**. **Reason.** Different setups, not limits or maps. **Later.** Applied 2026-12-05
(a748949). **Now in:** BBBAR_MODEL.md, 6.12; BBBAR_FIT.md, 10.

### MM5: unmeasured single-charm exclusive share, 0.81 / 0.90 % vs 0.67 / 0.49 % (traced, 2026-12-05)
**Context/facts.** 0.67 / 0.49 = class none only (B⁺ incl. vetoed 4349); 0.81 / 0.90 = none + limit. **Decision.**
Both right; 0.81 / 0.90 current. **Now in:** BBBAR_MODEL.md, 4.1, 6.3.

### MM6a: "σ on 8.2 % of the yield" of the N₁/N₂ lines (traced, 2026-12-05)
**Context/facts.** 8.20 % = unmeasured N₁/N₂-class lines, comb + hadB, raw, three regions; confusable with 8.14 %
(B⁰ class-none BF). **Decision.** Number right; wording must name classes and denominator. **Now in:** this log.

### MM6b: WC-comb ℓ-side semileptonic share, "70 %" vs 75.9 % (values 2026-11-24 / 2026-11-26; traced 2026-12-05)
**Context/facts.** Committed: 76.4 % raw / 78.2 % with c; e 70.1 %, μ 87.4 %. **Decision.** About 76 % (e ≈ 70, μ ≈
87 %); "70 %" is the e channel or an earlier c. **Now in:** BBBAR_MODEL.md, 2.5, 3.

### MM7: are all 186 node rows drawn "through inputs"? (traced, 2026-12-05)
**Context/facts.** 178 `meas_node` rows drawn; 8 Dπ⁺π⁻ℓν gap lines not drawn. **Decision.** As intended; wording
fix only. **Now in:** BBBAR_MODEL.md, 5.5.

### MM8: B⁰ gap-line BFs, 0.057 vs 0.083 % and the "file BF" column (finding 2026-11-27; traced 2026-12-05)
**Context/facts.** File B⁰ Dππ 0.049, D\*ππ 0.245 %; the 4.7 "file BF" column holds BFs with c in place.
**Decision.** Left unreconciled; no model effect; do not copy that column. **Now in:** BBBAR_MODEL.md, 5.3.

### DT-checks: numbers checked by the decay-table writer (record, 2026-12-05)
**Context/facts.** Superseded record values: masked rows 40 (not 20); isospin 6 rows, 4 with BF_MC > 0; 3677 at 1 ±
1 + 80 without σ; HFLAV D\*\*ℓν = B⁻ product ÷ fraction of full width, B⁰ = B⁻/1.076: no "× 3/2" (would give 0.878
%, not 0.585 %), "× 2.52" not reproducible (1/0.2669 = 3.75), wording wrong also in BBBAR_MODEL and the piece-4
record; 4318 c_prod 0.912 ± 0.117. Current: shares 697 36 %, 4319 7.3 %; closure sums S042.311 / S041.418 0.172 /
0.181 %; D\*\*τν 0.133 / 0.143 %.
**Decision.** Current values in DECAY_TABLE_AND_PDG.md. **Now in:** DECAY_TABLE_AND_PDG.md, 5.7, 7.1, 7.3, 10.2,
13.

### Writer-checks: what the BBBAR_MODEL and BBBAR_FIT writers verified and chose (record, 2026-12-05)
**Context/facts.** Verified constants and outputs (1382 bins, 5b JSON 0.97779, fingerprint 366dc4b291269494).
Choices: 350 (not 348) BFs with σ_c; D_s0\* B = 1 − 0.2|z| (text 0.198); f₊₋/f₀₀ +1.51 / −1.44 %; component 1 range
3.9-8.4 % (with the two Belle-averaged modes); deviance 713 as one fit; fakeL systematic without owner; leading c
NP (+3.0 % SR hadB) labeled per-channel; θ_qq expected σ < 1 read as CR data constraining the continuum beyond
off-resonance (writer's reading); pyhf normsys a B10 check.
**Decision.** As listed; fix BBBAR_FIT 10.3 sideband e 1.19 → 1.22 %. **Now in:** BBBAR_MODEL.md; BBBAR_FIT.md,
10-15.

## 11. Part C (K_L check)

Records of Part C (the global K_L check, steps C1-C3 = points K1-K3 of the former review file). "≤ 2026-11-27" =
recorded in the old plan `BDT_OPTIMIZATION_AND_BBBAR_PLAN.md` (last update 2026-11-27); nothing was decided or run
for Part C after that. Ids carry the prefix C to avoid clashes (the check "M6.4 C1" of the tuning fit is a
different item). Current state: `PART_C_KL.md`.

### C-global: K_L is a global question, not a parameter of the comb model (AGREED, ≤ 2026-11-27)
**Context/facts.** An escaping K_L adds M²miss (a Dℓν event with a tag-side K_L moves toward Dτν); K_L come from D
decays, fragmentation and B decays, so every component is affected (signal, normalization, fakeD, continuum, comb,
hadB, fakeL, fakeTracks). **Decision.** Correct K_L globally in Part C, not in the BBbar model (Part B design topic
1). **Reason.** Fitted in CC-comb, the comb parameters would absorb a global effect. **Now in:** PART_C_KL.md, 1;
BBBAR_MODEL.md, 1.1, 1.4.

### C-samples: off-resonance, q² < 3 and the D\* veto region to separate K_L from feed-down (AGREED, ≤ 2026-11-27)
**Context/facts.** In q² < 3 MC overshoots data at M²miss > 0 (August slides), attributed to D\*/D\*\*ℓν feed-down;
too many K_L would look the same; no direct K_L observable (`B0_nROE_NeutralHadrons_my_mask` dropped as
mismodeled); off-resonance lacks only the B-decay-specific K_L sources. **Decision.** Combine off-resonance, q² < 3
and the D\* veto region (different mixtures, same tag side). **Reason.** q² < 3 alone can't separate the two.
**Now in:** PART_C_KL.md, 2.

### C1 (K1): K_L sensitivity, MC only, first (AGREED, ≤ 2026-11-27; coded 2026-12-27, c1-code)
**Context/facts.** `nMC_K_L` counts all K_L per event. **Decision.** Reweight MC by (1 + ε)^`nMC_K_L`, ε = 10-20 %
(size from generator vs PDG inclusive D → K⁰ X); compare M²miss in SR, q² < 3, D\* veto region, off-resonance and
the Asimov R(D) shift; small → systematic, stop; run before B6; B1-B4 and C1 in parallel. **Reason.** Decides
cheaply whether a data study and new ntuple variables are worth doing; B6 fits must not absorb a K_L effect.
**Now in:** PART_C_KL.md, 3; PART_B_PLAN.md, 14, 16.

### c1-code: method and script of C1 (IMPLEMENTED 2026-12-27, not run)
**Context/facts.** C1 needs the shift of the R(D) fit when nature has another number of K_L than the MC. The weight (1 + ε)^`nMC_K_L` is the same for all events
with the same number of K_L, so templates split by that number, filled once, give every ε and every variant without the ntuples. **Implemented.**
`scripts/16_KL_sensitivity.py` with `scripts/tools/kl_sensitivity.py` and `kl_sensitivity_plots.py`: weighted MC as pseudo-data for the model of script 15; the BBbar
tuning follows the same weight in the control regions (linear response, checked by two full fits); script 7 and script 15 are unchanged. Main choices (Claude's; the
alternatives are computed too): the BB events get one common factor that keeps the Dℓν yield of the SR selection, because this yield is free in the fit and a common factor
of signal and Dℓν cancels in R(D⁺); all continuum events keep their own yield, known from off-resonance data; the tuning is fitted again, because in nature the control
regions have the same K_L; the fake D shape as in the fit, since b10-fakeD-shape free per bin from the sidebands (the earlier estimate of this case is no longer run). **Reviewed** by four
independent reviewers (method, code, running, size of ε) on made-up samples: the main result agrees with a full recalculation; fixed after the review: the continuum part of
the fake D now keeps the continuum yield, the check of the linear response uses the main variant, files from an older tuning are refused, a fit without a minimum is marked,
ε = +45 % added. **Not tested by C1:** the detector response to a K_L, K_S, the K_L momentum, different changes per
K_L source. **Now in:** PART_C_KL.md, 3.

### c1-size: how large ε can be (finding, 2026-12-27)
**Context/facts.** C1 was planned with ε = 10-20 % from the old comparison D⁰ → K⁰X 39.9 % (MC) with 47 ± 4 % (PDG). **Found.** (1) BESIII 2023 replaced the old values: D⁰ →
K_S X 20.75 ± 0.23 % (MC 21.1 %), D⁺ → K_S X 33.1 ± 0.4 % (MC 31.2 %); the D decays of the MC are right within −2 to +8 %. (2) B → K⁰/K̄⁰ X: PDG 0.64 ± 0.04 per B, MC 0.75, so ε =
−16 ± 5 %; most of the excess comes from the D⁺ and D_s yields of the MC. (3) Belle II B⁺ → K⁺νν̄ (arXiv:2311.14647) weights B → D → K_L X up by 30 ± 10 % from control samples; compared
with (1) this cannot be a D branching fraction, so it is probably an effective factor. (4) The same paper finds 17 ± 9 % fewer calorimeter deposits of K_L in data. **Consequence.**
Both signs are tested, ε = ±10, ±20, ±30 % and +45 % (the 30 % read as a rate). One factor for all K_L is a test, not a correction. **Now in:** PART_C_KL.md, 8.

### c1-limit: what counts as a small K_L effect (AGREED, user 2026-12-27)
**Context/facts.** C1 needs a limit that is fixed before the result is seen. Expected total errors with the fake D shape from the sidebands (b10-fakeD-shape; estimates, to be confirmed by script 15): R(D⁺) 19 %, R(D\*) 21 % (before: 17.8 and 12.9 %, b10-fit-run). **Options.** (a) shift of the main variant below
one third of the expected total error for ε = −20 % and +30 % (about 6 % for R(D⁺), 7 % for R(D\*)): such a systematic raises the total error by at most 5 %; (b) one fifth (raises it by
2 %); (c) half (12 %). **Decision (user 2026-12-27, before any result was seen):** (a), as recommended; the errors are those that script 15 gives with the same templates. **Now in:** PART_C_KL.md, 3.

### c1-run: result of C1 (CHECKED 2026-12-28, analyst commit 3be702a)
**Context/facts.** Script 16 on the templates of the rerun of script 7 (fake D free per bin); all 105 fits valid; expected errors equal to those of script 15. Shifts of the main
variant, in brackets divided by the expected error; the agreed limit (c1-limit) is 0.33:

| ε | R(D⁺) (error 19.9 %) | R(D\*) (20.9 %) | R(D\*), D\* veto region alone (24.2 %) |
|---|---|---|---|
| −20 % | −6.3 % (−0.32) | −15.7 % (−0.75) | −18.0 % (−0.74) |
| +30 % | +12.0 % (+0.60) | +28.9 % (+1.38) | +32.5 % (+1.34) |

**Result: not small.** R(D\*) is above the limit at both ends and already at ±10 % (0.4); R(D⁺) is at the limit at −20 % and above it at +30 %. The finite MC gives ± 1.4 to 3 %. With the tuning
fixed and only shapes changing the picture is the same (R(D⁺) −0.37 / +0.53, R(D\*) −0.87 / +1.19), so it does not rest on the normalization.
- **Cause:** comb + hadB, with 0.91 K_L per event against 0.37 in Dℓν: +34 % on R(D⁺) and +52 % on R(D\*) at ε = +30 % to first order. The new tuning takes back −29 % and −35 %. Without it the
  shifts would be 41 % and 61 %. The K_L of the signal and of Dℓν themselves matter little (at most 2.3 %).
- **Limits of the numbers:** the tuned parameters move far (norm_fakeD 7σ, N₂ 5σ at +30 %). The linear response agrees with a full fit within 0.4σ at −30 % and 1.2σ at +45 %, but the templates also change
  only to first order. As two large terms cancel, the +30 and +45 % numbers can be off by several percent of R(D); this does not change the conclusion for R(D\*).
- **For C2:** ε = +30 % raises the high end of M²miss by about 20 % in the SR and the D\* veto region and by about 10 % in the sidebands (shape only). In q² < 3 GeV² the shape hardly changes (0.37 K_L per event, little comb), so q² < 3 is a weak handle on K_L.
**Decision (rule C-L3).** The K_L variables go into the new ntuples: `KL_DETAILS = True`. C2 follows. **Now in:** PART_C_KL.md, 3, 4.

### c1-rerun: C1 with the four fake D slopes (CHECKED 2026-12-28, analyst commit 85e1736)
**Context/facts.** The fit got four slopes for the fake D ratio window / sidebands (b10-fakeD-ratio). Script 16 was run on this fit: its expected errors (21.6 % R(D⁺), 25.4 % R(D\*), 29.4 % R(D\*) alone) are those of the new run of script 15. All 105 fits
valid. **Result.** Shift / error at ε = −20 % and +30 %: R(D⁺) −0.40 / +0.70 (was −0.32 / +0.60), R(D\*) −0.35 / +0.59 (was −0.75 / +1.38), R(D\*) alone −0.38 / +0.61. Still above 0.33 at both ends, so c1-run stays: C2 is needed. The error of ε
that keeps every shift below one third is now 16 % (from R(D⁺)); it was 8 %. **Now in:** PART_C_KL.md, 3.

### c2-run: first run of script 17 (CHECKED 2026-12-28, analyst commit 85e1736)
**Context/facts.** All fits valid; linear and full fits agree (+8.4 ± 3.3 and +8.2 ± 3.3 %; shapes only +10.2 and +10.0 ± 3.3 %); χ² falls by 6.0 (9.1). The script used the limit of 8 %, from script 16 before the four slopes; with the new 16 % the
verdict is the same. **Limits.** (1) Precise enough: yes, 3.3 %. (2) One K_L factor: no; all four splits fail (p from 0.003 to 4 × 10⁻⁸). Fake D wants +22.7 ± 4.7 %, true D from BB −9.8 ± 4.7 %. **Mistake in the design (Claude's).** The fit
uses the histograms of the BBbar tuning (p\*_D, p\*_ℓ, angle; B4-target). M²miss is not among them, so ε is not tied to missing energy; it takes up leftover differences in the momenta. The run is therefore no measurement of K_L, in either direction.
**Consequence.** No K_L factor from this run; c2-missm2. **Now in:** PART_C_KL.md, 4.

### c2-missm2: the K_L fit in M²miss × p_D_ℓ (IMPLEMENTED 2026-12-28, not run)
**Context/facts.** c2-run. **Implemented.** `scripts/17_KL_data_fit.py --variables missm2` (default): histograms M²miss × p_D_ℓ (fit model `kinematic-2d`, automatic bins from the candidates of the control regions), the tuning parameters fitted again to them with their
priors, then ε with everything free; limits as in c2-code. The BBbar tuning itself does not change. **Tested** on made-up samples: ε = 0.10 comes back within 0.02; pseudo-data drawn with +15 % give +13.3 ± 1.2 %. **Now in:** PART_C_KL.md, 4.

### c2-run2: second run of script 17 (CHECKED 2026-12-28, analyst commit 66314f4)
**Context/facts.** `--variables missm2`; all fits valid. ε = +1.0 ± 4.1 % (main), −2.1 ± 4.0 % (shapes only). **Limits.** (1) Error 4.1 %, limit 16 %: passed. (2) Main variant: p = 0.032, 0.021, 0.023, 0.038 for region, D_M, lepton, origin; all ≥ 0.01: passed,
but all low. Shapes only: D_M 0.006 and origin 0.0001 (fake D +13 ± 6 %, true D −26 ± 7 %) are below 0.01. χ² = 1723 for 1466 degrees of freedom (p = 3 × 10⁻⁶): the fit does not describe everything. **Consequence.** One common change of −20 or +30 % is excluded; no sign that
one common K_L correction is needed. Differences between sources stay open; the new ntuples (source of each K_L, K_S) have to answer them. **Now in:** PART_C_KL.md, 4.

### c3-provisional: the K_L result until the new ntuples (AGREED, user 2026-12-28)
**Options.** (a) no correction, ε = ±10 % on all templates as uncertainty: about ±5 % on R(D⁺) and R(D\*), 0.2 of the expected error, raises the total error by about 2 %; (b) ±16 %, the deviation of the PDG rate of B → K⁰X: about ±7-8 %, raises it by about 5 %; (c) nothing
until the new ntuples. **Decision (user 2026-12-28, card):** (a), as recommended. The numbers of step C1 at ε = ±10 % are added in quadrature: R(D⁺) 21.6 → 22.1 %, R(D\*) 25.4 → 25.8 %, R(D\*) alone 29.4 → 30.0 %. It is not yet a parameter of the fit of
script 15 (B10 pauses, b10-pause); it becomes one with the new ntuples, with the size that K_S and the K_L sources give. **Now in:** PART_C_KL.md, 4, 5; NEXT_REPROCESSING.md, 6.

### c2-first: when C2 starts (AGREED, user 2026-12-28)
**Context/facts.** C1 says that K_L matters (c1-run); everything will be reprocessed. **Options.** (a) a first try on the present ntuples, on data that are open (control regions, D_M sidebands), final result from the new
ntuples; (b) C2 only on the new ntuples: no double work, but it is known late whether our data can measure K_L. **Decision (user 2026-12-28, card):** (a), as recommended. **Now in:** PART_C_KL.md, 4.

### c2-code: the first try of C2 (IMPLEMENTED 2026-12-28, not run)
**Context/facts.** The BBbar tuning has absorbed more than half of a K_L change (c1-run), so ε cannot be read off the tuned MC: it has to be fitted together with the tuning. **Implemented.** `scripts/17_KL_data_fit.py`, `scripts/tools/kl_fit.py`,
`kl_fit_plots.py`: the tuning (CC-comb, WC-comb, window and sidebands) with ε as one more free parameter without a prior; a linear fit with one ε or one per part of the data, and full fits at seven fixed values of ε. The bin
variance is held at the tuned point; parameters at a limit stay there. **Limits (Claude's, from c1-limit, written before the run):** the error of ε has to move R(D⁺) and R(D\*) by less than one third of their expected
errors (8 % in ε with the C1 numbers of 2026-12-28); one factor only if the parts agree with p ≥ 0.01. **Tested** on made-up samples: ε = 0.05 in the expected bins comes back in both variants and all splits; pseudo-data drawn with
+15 % give +17 ± 4 %; a change in one region only is found in that region. **Not in it:** SR sidebands, off-resonance and q² < 3 (the plan of C-samples stays for the new ntuples), D\* veto region data. **Now in:** PART_C_KL.md, 4.

### c2-kshort: K_S in the new ntuples (AGREED, user 2026-12-28)
**Context/facts.** The only sign of a K_L in our data is the shape of M²miss, which other effects change too. K_S and K_L are produced equally often, and K_S → π⁺π⁻ is reconstructed. The reconstruction script has no K_S so far. **Proposal.** A small
tree with one row per K_S candidate of the events with a candidate, data and MC (mass, momentum, flight distance, daughter tracks). Data / MC of the K_S yield is then the rate of neutral kaons per region and momentum. It does not
test the detector response to a K_L. **Decision (user 2026-12-28, card):** yes; it goes into `Recon_scripts/3_Reconstruction_2611.py` before the local tests. **IMPLEMENTED 2026-12-28** (tree `KS`, tested with stand-ins only). **Now in:** PART_C_KL.md, 4; NEXT_REPROCESSING.md, 2.

### C2 (K2): K_L data fit, only if C1 says it matters (AGREED, ≤ 2026-11-27; first try 2026-12-28, c2-first)
**Context/facts.** As in C-samples. **Decision.** Joint fit of off-resonance, q² < 3 and the D\* veto region with
one K_L factor and one D\*/D\*\* feed-down factor; same factor everywhere = global, on/off-resonance difference =
B-decay specific. **Reason.** Also tells how much of the q² < 3 overshoot is K_L. **Now in:** PART_C_KL.md, 4.

### C3 (K3): K_L output: global MC correction or systematic (AGREED, ≤ 2026-11-27; not started)
**Options.** (a) global MC correction registered next to PID, applied to all components wherever MC is loaded;
(b) systematic variation on all templates. **Decision.** One of (a), (b), chosen by C1/C2; fixed input to B6 and
B8 like PID; with a correction, Part A redoes the D_M-sideband and off-resonance measurements (A-6). **Now in:**
PART_C_KL.md, 5, 6; PART_A_SR_CUT.md, leftover A-6.

### C-L1-L4: limitations of `nMC_K_L`; new K_L ntuple variables only if C1 says K_L matters (STATED / known limitations, ≤ 2026-11-27)
**Context/facts.** L1: reweighting changes the number of K_L, not the detector response (probed only through its
overall effect off-resonance); L2 (STATED): `nMC_K_L` counts all K_L regardless of acceptance, enough for C1; L4:
truth E or p alone adds little. **Decision.** L3 (STATED): K_L ancestry, momentum and polar angle, calorimeter
cluster in the ROE (if feasible) only if C1 shows K_L matters, all in one ntuple production. **Reason.**
Reprocessing is the expensive part (as I13). **Now in:** PART_C_KL.md, 7; NEXT_REPROCESSING.md.

### C-carried: inputs carried from Part B (record, 2026-11-17 to 2026-11-27)
**Context/facts.** (1) piece-2 M4 (AGREED 2026-11-17): no cached D-decay PDG table for B1, but one with Part C for
the inclusive D → K⁰ X rates (`build_pdg_table` needs a parent argument; parents fixed in `PDG_PARENTS`). (2)
2026-11-23 (4-notes): BELLE2-NOTE-PH-2023-037 v5.04, D⁺ → K⁻X 30.5 % MC vs PDG 25.7 ± 1.4; D⁰ → K⁰X
39.9 vs 47 ± 4; also for H3. (3) User 2026-11-27 (4.8-F1, 4.8-Q): HAMMER on SR signal templates after the BBbar/K_L
study, which hands over global weights. **Decision.** Carried to C1 / C3. **Now in:** PART_C_KL.md, 6, 8.

### C-L5: origin of the `nMC_K_L` branch; confirm it is in the ntuples before C1 (DONE 2026-12-26: it is there)
**Context/facts.** Kept at load time in `utilities.analysis_variables` (`scripts/tools/utilities.py`), but in
`Recon_scripts/2_Reconstruction.py` it appears only in commented-out lines. **Decision.** Confirm where the branch
of the current ntuples comes from, and keep it; to do before C1. **Found 2026-12-26 (git history):** the reconstruction wrote the branch from
2026-03-11 (54d70b7) until 2026-10-21 (b6fcaaa, new basf2 version, the lines were commented out). Ntuples made before that day should have it. The
loaders skip a missing branch without an error, so only a look into the files tells. **Checked by the user 2026-12-26: the branch is in all 8 MC trees of the present ntuples** (`MC_e_loose`,
`MC_e_comb`, `MC_mu_loose`, `MC_mu_comb`, run 1 and run 2), so C1 can use it. **Now in:** PART_C_KL.md, 8;
NEXT_REPROCESSING.md, "To check while there"; PART_B_PLAN.md, 15.

### C-docs: Part C documentation: split 2026-12-01, merged into PART_C_KL.md (DONE, 2026-12-01, 2026-12-05)
**Context/facts.** 2026-12-01: Part C of the old plan split into PLAN_C_KL_CHECK.md (brief plan) and
C_KL_CHECK_REVIEW.md (old sections C.1-C.6, points K1-K3, L1-L5). **Decision.** 2026-12-05: merged into
PART_C_KL.md (steps called C1-C3), dated records here. **Reason.** Documentation reorganized by topic, each
content once (Reorg-2026-12-05). **Now in:** PART_C_KL.md.
