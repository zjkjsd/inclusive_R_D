# The decay table and the comparison with PDG (step B1, pieces 1-2)

> **Complete technical version.** Start with the short page: [../DECAY_TABLE_AND_PDG.md](../DECAY_TABLE_AND_PDG.md).

Last updated: 2026-12-28. Earlier changes: git history of this file and `DECISIONS_LOG.md`.

**How to read this file.** It says *how the decay file is read and how every exclusive decay-file line gets its
correction c = BF_PDG / BF_MC with uncertainty σ_c*: the decay file, the exclusive/PYTHIA classification (piece 1),
the matching rules (piece 2), every kind of c with one worked example, the exceptions file, the case groups, the
semileptonic, τ and LHCb lines, the committed files, code, tests and open items. Big-picture tables first, then
numbered sections by topic, details last in each section. Terms are defined in section 1. Status labels (DONE,
AGREED, STATED, PROPOSED, OPEN) as in `docs/details/README.md`. Point ids (1.13, M1, G5, P2, E12, 3.3, 4.6, ...) label the
dated record of each decision in `DECISIONS_LOG.md`. Elsewhere: how c enters the model, the model classes and the
parameters → `BBBAR_MODEL.md`; σ_c propagation (source model, toys, eigen-NPs) → `BBBAR_FIT.md`; steps and status of
Part B → `PART_B_PLAN.md`; errors of the decay file written up for Belle II → `DECAY_FILE_ISSUES_FOR_BELLE2.md`;
papers and notes → `REFERENCES.md`; the generated list of PDG entries to check by hand → `B1_PIECE2_CASES.md`.
Decay-file line numbers refer to `Samples/dec/DECAY_BELLE2_rel08.DEC` (decay lines of the blocks: B⁰ 366-2158, B̄⁰
2176-3968, B⁺ 3998-5523, B⁻ 5541-7066; anti-B lines are named only where a decision concerns them). PDG entries:
S042.n = a B⁰ entry, S041.n = a B⁺ entry (PDG 2026, permanent ids). Rates in % of the decays of one B flavor;
semileptonic rates per light lepton.

## Summary

- **Problem.** The generic MC generates B decays from an EvtGen decay file whose branching fractions are partly
  out of date, partly wrong, partly guesses. The BBbar model (`BBBAR_MODEL.md`) needs, for every B decay in the
  samples, (1) whether it came from an explicit decay-file line or from PYTHIA, and (2) for every explicit line a
  correction to the measured rate with an uncertainty.
- **Piece 1 (DONE 2026-11-12).** A parser (`scripts/tools/decay_table.py`) reads the decay file. A stored B
  decay is *exclusive* if its daughter set is a line of the file, otherwise *PYTHIA*: a Belle II EvtGen patch
  makes the two disjoint, so a lookup is enough.
- **Piece 2 (DONE 2026-11-17; follow-ups P2-P7 2026-11-18/19).** `scripts/tools/pdg_match.py` compares the file
  with the cached PDG 2026 listings **per PDG final state, not per line**: the decay file's own sub-decays are
  followed until every line that ends in a PDG final state is summed. Each line then takes its c from, in this
  order, an exact entry, a product entry, or (only for the direct phase-space line of a measured total) the
  remainder of the total. A line that reaches a total only through a resonance takes nothing from it.
- **Hand decisions** live in one file, `Samples/dec/pdg_exceptions.json` (166 entries, each with its reason).
  They fix PDG misprints, exclude entries that cannot be compared, and bring in measurements outside PDG
  (LHCb, Belle II), the HFLAV / Belle II semileptonic recipe, τ ratios and the D₁(2420) decay table.
- **Result.** `csv_output/b_mode_pdg_table.csv`: 5017 rows (every exclusive final state of the four B blocks).
  Of all B decays, 45.1 % (B⁰) / 50.1 % (B⁺) are exclusive lines with a measured c (of the 51.7 / 56.7 % that
  are exclusive; about half of it semileptonic overrides and τ ratios); 6.2 % / 6.2 % are lines of class none or
  limit (mostly hadronic lines at c = 1 ± 1, section 5.11; vetoed lines included).
- **Status.** Pieces 1, 2 DONE; per-line additions of pieces 3-4 DONE (2026-11-20 to 2026-11-26); linear source
  expressions of every c DONE (M4.1, 2026-12-02). Open: section 13.

## Big picture

### Kinds of c at a glance

Rows = rows of `b_mode_pdg_table.csv` with BF_MC > 0 (all four blocks, e and μ separately); physical = distinct
physical BFs (e/μ and conjugates merged). Counts checked on the committed table, 2026-12-05.

| Kind (`how`) | c is | Rows / physical | Example (section 5) | Decided | Section |
|---|---|---|---|---|---|
| exact | PDG value of exactly this final state / BF_MC | 595 / 271 | B⁺ → D̄₁⁰π⁺ (4318) 0.783 ± 0.328 | piece 2, M1 | 5.1 |
| product | PDG B(B → XY) × B(X → …) / (BF_line × BF_sub) | 54 / 27 | B⁰ → D⁻D_s0\*⁺ (790) 0.143 ± 0.036 | piece 2, M1 | 5.2 |
| node | remainder of a measured total, for its direct line only | 186 / 88 (8 rows: semileptonic Dπ⁺π⁻ℓν gap lines) | B⁺ → ψ(2S)K⁺π⁺π⁻ (4105) 0.673 ± 0.356 | M1, G3/G4 | 5.3 |
| nonres | PDG non-resonant entry of the total / BF of the direct line | 22 / 11 | B⁰ → Λ̄_c⁻pπ⁺π⁻ (816) 0.530 ± 0.096 | P2 | 5.4 |
| isospin | corrected BF of the isospin partner × lifetime ratio | 4 (6 incl. the two BF_MC = 0 K⁰ rows) / 1 | B⁰ → ψ(3770)K⁰ (592-594) 0.503 ± 0.349 | I1, G5 | 5.5 |
| external | measurement outside PDG / BF_MC | 44 / 22 (20 LHCb-based, 2 Belle II) | B⁺ → D̄₂\*⁰D_s⁺ (4186) 0.148 ± 0.029 | P5, 3.4 | 5.6 |
| override | an external target (HFLAV 2023, Belle II xwiki) replaces the PDG c | 128 / 32 (40 rows masked, c = 0) | B⁰ → D₁⁻ℓν (368) 0.832 ± 0.061 | 4.6, 4.7 | 5.7, 7 |
| ratio (τ) | R × corrected light-lepton partner | 24 / 12 | B⁰ → D⁻τν (418) 0.976 ± 0.146 | 4.6 | 5.8, 7 |
| half_limit | limit/2 ± limit/2 for a line above its own PDG limit | 19 / 9 (17 rows automatic, `limit_auto`) | B⁺ → D̄₁⁰ρ⁺ (4319) 0.188 ± 0.188 | G3, 3.3 | 5.9 |
| veto | 0 ± 0 for a line that must not exist | 6 / 3 | B⁺ → D̄\*⁰K⁺K\*⁰ (4349) | G6, P7 | 5.10 |
| (empty) unmeasured | hadronic line without measurement: 1 ± 1 | 3677 rows | B⁺ → ψ(2S)K₁⁺ (4108) | N1, 3.3 | 5.11 |
| (empty) no σ | semileptonic or inclusive line without measurement: c = 1 | 80 rows | B⁺ → π⁰τ⁺ν (4386) | piece 2 | 5.11 |

### Where the decay-file BF goes (decay-file BF by class, % of all B decays)

Recomputed 2026-12-05 from the committed table (`pdg_match.class_shares`; decay-file BF, not × c; veto lines
in "none").

| Class | B⁰ | B⁺ |
|---|---|---|
| measured: exact / product / node / nonres | 11.58 / 2.82 / 5.53 / 0.11 | 16.04 / 2.89 / 4.65 / 0.01 |
| measured: isospin / external | 0.05 / 2.49 | – / 2.49 |
| measured: override (semileptonic) / ratio (τ) | 19.88 / 2.62 | 21.26 / 2.77 |
| limit / none / inclusive | 0.26 / 5.98 / 0.37 | 0.64 / 5.55 / 0.36 |
| **all exclusive lines** | **51.7** | **56.7** |
| PYTHIA lines (no c; `BBBAR_MODEL.md`, section 4.4) | 48.3 | 43.3 |

With every c applied the exclusive lines lose rate; how much and what the model does about it: `BBBAR_MODEL.md`,
section 5.4.

### Case groups and points at a glance

All DONE. "Record" = point id in `DECISIONS_LOG.md`.

| Point | Topic (lines) | Outcome | Date | Section |
|---|---|---|---|---|
| M1 | where a c may come from | exact → product → node (direct line only); resonance lines never take a c from a total | 2026-11-17 | 4.3 |
| G1 = D1 | B⁰ → D⁻a₁⁺ vs the D⁻π⁺π⁺π⁻ total (697) | c from the total S042.88: 1.061 ± 0.111 | 2026-11-17 | 6.2 |
| D2 | B → D(\*)D_s0\*(2317) (790, 791, 4339, 4340) | product c with 20 % extra: 0.143, 0.085, 0.104, 0.053 | 2026-11-17 | 5.2 |
| D3 | B⁰ → D\*±D∓ (613, 614) | both lines from the charge sum S042.511: 1.007 ± 0.095 | 2026-11-16 | 6.2 |
| G2 = M2 | non-resonant D(\*)πℓν (374-377, 4006-4009 and μ) | piece 2: unmeasured; since 4.7 masked (c = 0) | 2026-11-17 / 11-26 | 7.3 |
| G3, G4 | direct lines of D(\*\*)π(π) totals (692, 693, 4301, 4319, ...) | remainder clamped at 0, σ + 20 % of the subtracted part; D̄₁⁰ρ⁺ half_limit | 2026-11-17 | 4.4, 6.3 |
| G5, P1 | ψ(3770)K and DD̄K totals (4162, 4216, 4210, 652, 658, 592-594) | per-channel products, total S041.360 excluded, σ widened 65 % | 2026-11-17 | 6.4 |
| G6 | wrong K⁰/K\*⁰ flavor (797, 798, 4349, 5888, 5892) | charge sum; ΔS = 2 line vetoed; CP transfer of the corrected BF | 2026-11-17 | 6.5 |
| G7 | J/ψKπ(π), J/ψωK totals | rules as agreed; J/ψK⁰π⁺π⁻ stays 2.8 × PDG, flagged | 2026-11-17 | 6.6 |
| E6 | B⁺ → ψ(2S)K₁(1270)⁺ (4108) | S-wave entry excluded; 4108 unmeasured, 4105 node 0.673 | 2026-11-17 | 5.3 |
| I1 | B⁰ → ψ(3770)K⁰ by isospin | from B⁺ → ψ(3770)K⁺ | 2026-11-17 | 5.5 |
| P2 | measured non-resonant entries | NR entry as source where every other component has a line | 2026-11-18 | 5.4 |
| P3 | entries measured in a mass window | excluded (`exclude_node`) | 2026-11-18 | 6.7 |
| P4 | LHCb 2023 B⁺ → (K_SKπ)K entries | excluded | 2026-11-18 | 6.7 |
| P5 | B⁰ → D\*⁻ηπ⁺, B⁺ → D̄⁰ηπ⁺ (not in PDG) | `external` from BELLE2-PUB-PH-2025-024 | 2026-11-18 | 5.6 |
| P6 | narrow resonances inside totals | `fold` per total whose measurement includes them (18 entries) | 2026-11-18 | 4.2 |
| P7 | wrong charm flavor (806, 1002) | vetoed, PDG texts rewritten, reported | 2026-11-19 | 5.10 |
| N1 = 3.3 | lines without any PDG entry | hadronic 1 ± 1; limit lines above their limit limit/2 ± limit/2 | 2026-11-20 | 5.11 |
| N2 | PDG reference on flagged lines | columns `dec_lines`, `fed_nodes`, `node_info`; node report | 2026-11-17 | 10.1, 10.2 |
| 3.4 | D\*\*D_s(\*) and D_s(\*)Dπ lines (623-632, 4182-4192) | LHCb-based `external` c | 2026-11-20 (× 1.081 on 2026-11-25) | 8 |
| 4.5 | D₁(2420) decay table | `sub_decay` weights {2: 1.0731, 3: 0.8907} | 2026-11-26 | 5.12 |
| 4.6, 4.7 | D(\*)ℓν, D\*\*ℓν, τ lines, gap lines | `override`, `tau_ratio` | 2026-11-26 | 7 |
| piece-2 M4 | D-decay BFs not compared (not the M4 source model of `BBBAR_FIT.md`) | not now; short chain-BF check to do | 2026-11-17 | 13 |
| R1-R4 | four independent reviews / audits of code, numbers, record and case file | all findings fixed or noted; no c of a line with a visible share changed | 2026-11-17/18 | – |

### Files at a glance

| File | Role | State |
|---|---|---|
| `Samples/dec/DECAY_BELLE2_rel08.DEC` | decay file (input) | STATED |
| `Samples/dec/evt_rel08.pdl` | EvtGen particle list: names → PDG codes, charges | STATED |
| `Samples/dec/pdg_bf_B_2026.json` | cached PDG 2026 BF entries of B⁰ (584) and B⁺ (689) | DONE |
| `Samples/dec/pdg_exceptions.json` | hand decisions, 166 entries | DONE |
| `scripts/tools/decay_table.py` | piece 1: parser and exclusive/PYTHIA classification | DONE |
| `scripts/tools/pdg_match.py` | pieces 2-4: PDG comparison, c, σ_c, linear source expressions | DONE |
| `scripts/tools/pdg_review_cases.py` | writes `docs/details/B1_PIECE2_CASES.md` | DONE |
| `csv_output/bbbar_modes_*.csv` | 16 sample decay-mode tables (input of the shares) | DONE (re-exported 2026-12-02) |
| `csv_output/b_mode_pdg_table.csv` | the result: one row per (B flavor, final state) | DONE (5017 rows) |
| `csv_output/b_mode_pdg_nodes.csv`, `b_mode_pdg_review.csv`, `b_mode_isospin_check.csv` | node report, hand-check list, isospin pairs | DONE (574, 604, 154 rows) |
| `csv_output/b_mode_c_sources.csv`, `b_mode_c_source_list.csv` | c as linear expressions in named sources (M4.1) | DONE (5735 entries, 2377 sources) |
| `scripts/tests/test_decay_table.py`, `test_pdg_match.py` | 15 and 38 tests | pass |

## 1. Terms

*Context.* The words below are used with one meaning throughout. General terms (comb, hadB, regions, c, N₁,
N₂) are in `docs/details/README.md`, "Terms used everywhere"; model terms (classes, gap, transfer) in `BBBAR_MODEL.md`,
section 2.1.

| Term | Meaning |
|---|---|
| step B1, pieces | step B1 = the decay-table step of Part B; its pieces: 1 parser and exclusive/PYTHIA classification, 2 PDG comparison, 3 unmeasured modes, 4 priors and semileptonic lines, 5 code layout (status: `PART_B_PLAN.md`) |
| point id | label of one decision (1.13, M1, D1, N1, G5, P2, E12, 3.3, 4.6, ...) in `DECISIONS_LOG.md`; a label, not a particle or a class: point D1 is not the D₁ meson, points N1/N2 are not the model classes N₁/N₂, and the piece-2 points M1, M2, M4 are not the points M1-M4 of the model code (written "M4.1" etc.) |
| decay file | `Samples/dec/DECAY_BELLE2_rel08.DEC`, the EvtGen master decay file of the MC16rd generic production |
| line | one decay of one B in the decay file: daughters, BF, decay model |
| block | the list of lines of one B flavor (B⁰, B̄⁰, B⁺, B⁻) |
| final state, mode | the set of B daughters (final-state-radiation photons removed) |
| exclusive / PYTHIA decay | generated from an explicit line / by PYTHIA from the quark-level lines (section 3) |
| measured / unmeasured line | exclusive line whose row has / has no measured c (PDG class `measured` vs `none`, `limit`) |
| canonical order, raw order | daughters sorted by \|PDG code\|, particle before antiparticle, empty slots last / the order stored in the ntuple |
| `mode_key` | tuple of signed PDG codes of the daughters in canonical order: the lookup key of a final state |
| BF_MC | BF of a final state in the decay file (alias lines summed) |
| PDG entry, node | one BF entry of the PDG listing (S042.n, S041.n). In the code every entry is a "node" |
| total | PDG entry for a multi-body final state, whatever produced it; several lines can feed it, directly or through resonances |
| direct line | the line whose daughters are exactly the final state of a total: in the decay file a phase-space line meant as the non-resonant part |
| product entry | PDG entry of a decay chain, B(B → X Y) × B(X → …) |
| folding | replacing a daughter by its decays (from the decay file's own tables) to find the final states a line reaches |
| P (of a line, for a total) | fraction of the line's rate that ends in the total's final state (1 for the direct line) |
| remainder | total minus everything else that feeds it, given to the direct line (section 4.4) |
| isospin pair | the B⁰ and B⁺ lines related by swapping the spectator quark (u ↔ d); for b → cℓν and b → cc̄s, BF(B⁺) = 1.076 × BF(B⁰) (lifetime ratio) |
| c, σ_c | correction of one exclusive line, c = BF_PDG / BF_MC, σ_c absolute; c = 1 means no correction |
| pull | (c − 1)/σ_c of a line; for a total, (decay-file sum after c − PDG)/σ_PDG (closure pull) |
| kind of c | the `how` column: where the c comes from (big picture, section 5) |
| class (PDG class) | `measured` (a PDG value or a substitute gives c), `limit` (only an upper limit), `none` (no entry, unmeasured, or vetoed), `inclusive` (X_u, X_s lines) |
| flag | a warning in the `flags` column (section 10.3) |
| exception | an entry of `pdg_exceptions.json` (section 6); E1-E23 = register of piece 2 |
| case | a PDG entry whose comparison needs a look, listed in `B1_PIECE2_CASES.md` (described in section 6.8) |
| PHOTOS | the final-state-radiation package; its photons follow the listed daughters |
| share (of a line) | largest share of the line in the exclusive yield of any sample table; a "visible share" is ≥ 0.05 % (`MAIN_SHARE` of the case file) |
| NR | non-resonant (a PDG entry or a decay-file line without an intermediate resonance) |

## 2. The decay file

*Context.* Everything starts from the decay file used by the production. This section states which file it is,
how it is built, and the facts about it that the rules below rely on. Its errors, written up for Belle II:
`DECAY_FILE_ISSUES_FOR_BELLE2.md`.

### 2.1 Which file (STATED)

- `Samples/dec/DECAY_BELLE2_rel08.DEC` is byte-identical to `decfiles/dec/DECAY_BELLE2.DEC` of basf2
  release-08-00-10 and release-08-03-00 (it differs from release-08-00-00). MC16rd used release-08-00-08,
  -08-00-10, -08-01-10 and -08-03-00; the differences are taken as negligible and not followed up.
- `Samples/dec/evt_rel08.pdl` is the release-08 particle list (byte-identical to basf2 release-08-00-00), the only
  source of names, codes and charges. The `particle` Python package fails on 17 names (D′₁±, D(2S), D\*(2S), X_u,
  X_sd, X_su) and gives a wrong code for f′₀ (checked in `test_pdl`: D′₁⁺ 20413, X_u⁰ 43, X_u⁺ 44, X_sd 30343,
  f′₀ 30221, D(2S)⁺ 100411).
- The EvtGen externals version of MC16rd is not known (not traced). `validation_report` checks on every sample
  that the daughter-order convention and the veto (section 3.1) hold; it cannot tell whether the BFs are those
  of the production.

### 2.2 Structure (scouting 2026-11-12)

- Four explicit B blocks, one decay per line, no continuation lines; 363 decay blocks in the whole file.

| Block | Lines | PYTHIA lines (BF) | Exclusive lines with BF > 0 (BF) | Zero-BF lines |
|---|---|---|---|---|
| B⁰ / B̄⁰ | 1381 | 20 (48.3 %) | 1299 (51.7 %) | 62 |
| B⁺ / B⁻ | 1181 | 16 (43.3 %) | 1131 (56.7 %) | 34 |

- PYTHIA lines are quark-level (B⁰ 2134-2158, B⁺ 5503-5523; content: `BBBAR_MODEL.md`, section 4.4).
- **Zero-BF lines** are kept on purpose: the PYTHIA veto (section 3.1) also covers them, so a zero-BF line stops
  PYTHIA from making that final state (e.g. B⁰ → D⁻ρ⁰π⁺ 698 and D⁻π⁻π⁺π⁺ 699, "put to zero to avoid PYTHIA").
- **Conjugate blocks are not exact mirrors:** 34 neutral and 18 charged final states differ (e.g. the K\*_S / K\*_L
  alias lines keep K\*⁰ in the B̄⁰ block; the B⁻ block swaps two BFs of the B⁺ block, section 6.5). All four
  blocks are parsed as written.
- **Aliases** (K\*S, K\*L, K\*0T, ...) give several lines one final state; their BFs are summed (B⁰ → J/ψK\*⁰ =
  a zero-BF line + three alias lines 433-436, BF_MC = 1.270·10⁻³).
- **Comments cannot define "measured":** about 85 % of the exclusive lines carry no source; inline `Gamma_N`
  numbers are stale (0 of 42 right in PDG 2026); some `#$ BF(...)` directives point to the wrong particle (point
  1.13). "Measured" comes only from the PDG match. Of the 1733 hadronic class-none lines, 1661 have no comment;
  the double-charm lines have round values (12 at 2.5·10⁻³, 4 at 5·10⁻³, 6 at 5·10⁻⁴) under headers such as
  "b → c (sc̄) → D D_s X Sum = 10 %".
- The B⁺/B⁰ tag-mode updates of the Belle II notes (lines tagged "LMH 06/2023", "NR 06/2023", e.g. 697-699,
  710-711, 4252-4254, 4280-4282, 4301, 4312, D\*\*ρ⁺ lines 4315-4321) are already in this file (section 6.3).

### 2.3 Generator models of the semileptonic lines (STATED)

Equal string for string to Table 4.6 of the D(\*)ηℓν note; anti-B blocks identical. Form-factor and lineshape
corrections are not part of c (`BBBAR_MODEL.md`, section 6.14).

| Lines B⁰ / B⁺ (e, μ, τ) | Mode | Model |
|---|---|---|
| 367, 391 / 3999, 4026 | Dℓν | BGL 0.0126 −0.094 0.34 −0.1 / 0.0115 −0.057 0.12 0.4 (Glattauer, arXiv:1510.03657) |
| 366, 390 / 3998, 4025 | D\*ℓν | BGL 0.02596 −0.06049 0.01311 0.01713 0.00753 −0.09346 (arXiv:2008.09341) |
| 418, 417 / 4056, 4055 | Dτν, D\*τν | HQET3 (= CLN), HFLAV 2016: 1.0541 1.128 1.0; 0.912 1.205 1.15 1.404 0.854 |
| 368, 371, 392, 395, 420, 423 / 4000, 4003, 4027, 4030, 4058, 4061 | D₁, D₂\* ℓν, τν | LLSW 0.71 −1.6 −0.5 2.9 (BL 2017 approx. C) |
| 369, 370, 393, 394, 421, 422 / 4001, 4002, 4028, 4029, 4059, 4060 | D₀\*, D₁′ ℓν, τν | LLSW 0.68 −0.2 0.3 |
| 374-377, 398-401 / 4006-4009, 4033-4036 | non-resonant D(\*)πℓν | GOITY_ROBERTS (masked since 4.7) |
| 379-388, 403-412 / 4011-4023, 4038-4050 | D(\*)ππ, D(\*)η, D_s(\*)K ℓν | PHSP |

- τ → eνν, μνν (block from line 8046): 0.178175, 0.173937, equal to PDG; no correction.
- The D(\*)τν lines are set to R(D\*) = 0.258, R(D) = 0.299 of the light-lepton lines (HFLAV 2016 theory); the
  D\*\*τν lines (420-423, 4058-4061) at 0.13 / 0.13 / 0.20 / 0.20 % (D₁ / D₀\* / D₁′ / D₂\*) are inherited from
  MC14. No τ gap lines. Release 08 has only phase-space gap lines (the D₀\*, D₁′ tables have no η or ππ channel).

### 2.4 Excited charm tables (4.5 follow-up, 2026-11-26)

- D₁(2420) (D₁⁺ 9621-9627, D₁⁰ 9632-9638): D\*⁺π⁻ 0.3994, D\*⁰π⁰ 0.1997, D⁰π⁺π⁻ 0.1719, D⁰π⁰π⁰ 0.1145, D⁺π⁻π⁰
  0.1145 ("modes with neutral pions inferred assuming isospin"): D\*π 59.9 %, Dππ 40.1 %. The measured Dππ/D\*π
  disagrees (evidence: section 8.3); corrected by `sub_decay` (section 5.12; event weight: `BBBAR_MODEL.md`,
  section 6.8).
- D₂\*(2460) (9675-9694): Dπ/D\*π 1.498 vs PDG 1.52 ± 0.14 (M254R3), consistent. D₁′(2430), D₀\*(2300): one
  channel each (D\*π, Dπ), PDG "seen". D_s1(2536) (9714): D\*⁺K⁰ : D\*⁰K⁺ = 1 : 1 (PDG 31 ± 7 % : 36 ± 6 %; PDG's
  D⁺π⁻K⁺ 1.0 % and D_sππ not in the file; negligible). D_s1(2460) (9724): D_s\*π⁰ 0.80, D_sγ 0.20, within PDG errors.
  D_s0\*(2317) → D_sπ⁰ 100 % (PDG 100 +0 −20 %: the 20 % of D2, section 5.2). D_s2\*(2573): DK 0.9, D\*K 0.1 (PDG
  limits only). D\*(2010), D\*(2007): equal to PDG. D\*⁺ table 8113-8117: B(D\*⁺ → D⁺X) = 0.323.
- D-meson BFs themselves are not compared (piece-2 M4, section 13).

## 3. Piece 1: exclusive or PYTHIA

*Context.* The ntuples store, for each ancestor B, its first 7 daughters. The model must know for each stored decay
whether a decay-file line generated it (then it has a c) or PYTHIA did (then it is treated by model class,
`BBBAR_MODEL.md`, section 4.3). This section gives the rule, why it is exact, and the inputs it runs on (point 1.x
records; DONE 2026-11-12, sample tables 2026-11-13, re-exported 2026-12-02).

### 3.1 Why a lookup of the daughter set is enough (DONE; checked in the EvtGen source 2026-11-18)

- The Belle II patch `evtgen-02-00-01-avoid-double-counting.patch` (belle2/externals, applied in
  `Makefile.targets` since 2021-03-17): after each PYTHIA decay of a B, `EvtDecayTable::inChannelList`
  compares the first-generation daughters, as a set, with every non-PYTHIA line of that B's table (zero-BF lines
  included) and decays the B again on a match (up to 1000 trials). So **a listed final state never comes from
  PYTHIA as first-generation daughters**; PYTHIA can still reach it through a resonance among its daughters
  (different daughter list). Release 08 postdates the patch.
- Check on the samples: after trailing photons are removed, a stored decay either matches a line, in that
  line's daughter order, or matches none; exceptions 8 of about 390,000 candidates (set listed, order not:
  PYTHIA decays of the flavor whose block lacks the line). No candidate sits on a zero-BF line.
- Consequences: generator class = lookup of the daughter set in the block of the B flavor (rule: section 3.2);
  the daughter order only confirms it (it was first meant as a PYTHIA tag, point 1.4, superseded by this
  finding). All semileptonic decays are exclusive; PYTHIA modes never contain a lepton. PYTHIA modes are a long
  tail (top 40 modes cover 10-40 %), so PYTHIA is treated by model class (`BBBAR_MODEL.md`, section 4.3), not
  per mode.

### 3.2 Classification rules (DONE; points 1.10-1.12, 1.16-1.18)

- **Exclusive** if the daughter set is listed in the block of the B flavor; otherwise PYTHIA. A neutral-B set
  listed only in the other flavor's block, with a stored order that matches no line of this B, is PYTHIA (the 8
  set-but-not-order candidates of section 3.1); otherwise the order only confirms the lookup.
- **Photons.** The full list is tried first, then trailing photons are removed one at a time: K\*γ + FSR stays
  K\*γ, ηK⁰γ is not read as ηK⁰. Lines with a genuine photon: K\*γ, X_sdγ. Where the file lists both XY and XYγ
  (ηK⁺, η′K⁺, φK⁺, Λ̄p), a decay XY with one PHOTOS photon goes to the radiative line (≈ 10⁻⁶ of B⁺ decays).
- **B flavor.** Charged B from the charge; neutral B from the block (or order) that matches when only one does,
  otherwise unknown and BF_MC = mean of the two blocks (0.3-1.9 % of candidates; the class does not depend on
  it). The 34 asymmetric neutral final states and the 13 flavor-ambiguous modes whose two blocks give different
  BF_MC (J/ψK\*⁰ and 12 others) are flagged `bf_blocks_differ` (a count of BF_MC; in c only
  6 neutral final states differ); how the model combines them: `BBBAR_MODEL.md`, section 4.2.
- **7-slot lists.** States complete / full (7 slots, charge consistent, more daughters possible) / truncated
  (charge inconsistent, daughters certainly missing); charm counts and multiplicity are then lower bounds. 484
  candidates with 7 filled slots are an exclusive decay plus photons; lists with 7 non-photon daughters
  (3.5-6.5 % of comb) are certainly PYTHIA (the longest exclusive line has 6 daughters). Use in the model:
  `BBBAR_MODEL.md`, section 4.3.
- **Inclusive pseudo-particles** (X_u, X_sd, X_su) are exclusive lines with a flag, not counted as charm.
- **`validation_report`** expects: no decay on a zero-BF mode; set-but-not-order matches only for sets listed
  for the other flavor (10⁻⁵ level); no PYTHIA decay that is semileptonic or has < 3 daughters. It is blind to
  missing or extra hadronic lines with ≥ 3 daughters and to different BFs (a decay missing from the file is
  simply PYTHIA).

### 3.3 Sample decay-mode tables (DONE 2026-11-13; re-exported 2026-12-02)

- Written by `utilities.export_bbbar_decay_mode_tables` (with `utilities.decay_mode_table`) from the
  `classify_mc_dict` samples: one file `csv_output/bbbar_modes_<tag>.csv` per sample, six tables each (comb
  {charged, neutral} × {D side, ℓ side}, hadB {charged, neutral}); one row per (canonical mode, raw order) with
  signed PDG codes, `n_candidates`, `sum_w`, `mode_total`, `n_orders`, `n_daughters`, `truncated`, `dm_region`,
  `sig_bin`. The writer refuses to overwrite. Current: 16 files {run1, run2} × {e, μ} × {SR, CC-comb, WC-comb,
  WC-tight} = 96 tables, all pass `validation_report` (the first export, 12 files / 72 tables, is replaced;
  trees and columns: `BBBAR_MODEL.md`, section 2.4).
- **Signed codes** (abs() would merge B⁺ → D⁻π⁺π⁺ with B⁺ → D⁺π⁻π⁺ and lose the flavor; point 1.2);
  **canonical order** identifies the mode, raw order is kept (point 1.3).
- Scouting facts (run1 e CC-comb, export of 2026-11-12): 4,479-15,831 distinct modes per comb table, the top 150
  cover only 45-66 % of comb (79-80 % of hadB) → classification must be automatic; photons among the B daughters
  on 16-21 % of the ℓ side (FSR in semileptonic decays) vs 3-6 % of the D side; 7th slot filled for 4-7 % of
  comb. Generator share then: exclusive 41-74 %, PYTHIA 26-59 % per table (comb charged D side 54.5 / 45.5,
  neutral D side 40.9 / 59.1). Current shares by model class: `BBBAR_MODEL.md`, section 3.
- Reference for the tests: `bbbar_modes_run1_e_CC-comb.csv` (re-export: about 1.2 % fewer candidates than the
  2026-11-12 export; 8 set-but-not-order candidates).

## 4. Piece 2: matching rules

*Context.* PDG quotes many BFs for a whole final state, whatever resonances made it; the decay file makes the
same final state through several lines. Comparing line by line is therefore wrong for multi-body states. The
composition first look (scouting, 2026-11-13) showed why matching must be automatic and per final state: 147
distinct exclusive hadronic modes carry 95 % of the measured hadronic yield, and the measured modes with ≥ 3
bodies, where line-by-line matching fails, are 4-16 % of the yield. The scouting of 2026-11-12 showed the
failure: B⁰ → J/ψK⁺π⁻ gave a naive c = 3.8 and 0.87 once the K\* lines were added, and
the same summing revealed real double counting (D̄⁰π⁺π⁻: 0.53). This section gives the rules of the comparison
(point 1.14 and piece 2; module docstring of `pdg_match.py`). The design of 2026-11-13 (cached table, per-entry
unit, product entries, conventions, hand-checked exception file) is in `DECISIONS_LOG.md`.

### 4.1 The unit is the PDG entry

- BF_MC(entry) = Σ over exclusive lines of BF_line × P(line → final state of the entry), following the decay
  file's own sub-decay tables (`DecayGraph`, at most 4 nested levels).
- The PDG listing is cached once (`build_pdg_table`: all 1273 BF entries of B⁰ and B⁺, every level, with value,
  errors, limit flag, edition 2026); everything else reads the cache. `parse_description` turns each PDG text into
  a kind: plain, product, sum, nonres, unkeyed (generic, inclusive, charge-summed or unknown names; nothing is
  guessed). PDG spells one particle several ways (`Dbar_2^*(2460)-`, `D^*_2()-`); the name table `PDG_NAMES` maps
  all to one evt.pdl particle (checked entry by entry).
- Asymmetric PDG errors are symmetrized, (err⁺ + err⁻)/2 (82 of the 404 PDG ids used are more than 5 % asymmetric).

### 4.2 Folding, kaons, leptons

- **Folding.** A daughter is replaced by its decays if it is broad (evt.pdl width ≥ 10 MeV, lifetime 0) and not
  named in the entry. Narrow states (D\*, D_s\*, D_s0\*, J/ψ, ψ(2S), η, ω, φ, Σ_c(2455), D_s1(2536), K_S⁰, ...) and
  η_c, η_c(2S), χ_c0 (`NO_FOLD_DEFAULT`) are not folded. Reason: right where the measurement vetoes them (D\* in
  Dππ, D̄⁰K⁺π⁻, Dππℓν; charmonium in K(\*)ℓℓ, J/ψ4π, J/ψηK, J/ψKππ). Where the measurement *includes* a narrow
  state, a `fold` exception adds it for that entry only (P6, 2026-11-18, 18 entries; reason: per measurement, as
  read from the paper): D_s1(2536)⁺ in the D(\*)D̄(\*)K totals S042.261, .263, .265, .266, S041.330, .331, .334,
  .335 (BaBar 2011 "including resonant modes"; Belle 2007 and BaBar 2006 of S042.266 also include it);
  Σ̄_c(2455) in S042.161; ψ(2S) in S042.214 (CDF 2002 counts ψ(2S) candidates); φ, χ_c0 and ω in charmless
  totals. A `no_fold` action exists, unused.
- **Neutral kaons:** K⁰, K̄⁰, K_S⁰, K_L⁰ are one symbol; an entry with one K_S⁰ (K_L⁰) is multiplied by 2; entries
  with two or more are flagged `multi_ks` and give no c.
- **Leptons:** a PDG "ℓ" entry is compared with the e and with the μ final state, each with the full value
  (fully correlated).

### 4.3 Where a c may come from: M1 (AGREED and DONE 2026-11-17)

1. **exact**: a measured entry of exactly this final state, fed by no other line.
2. **product**: product entries of the line's chain, B(B → XY) × B(X → …) vs BF_line × BF_sub of the decay
   file; independent product entries are combined with inverse-variance weights (χ² kept, `chi2_prod`);
   product entries that repeat one measurement are dropped before the mean (of entries with the same sub-decays
   the most precise is kept; a component of a PDG sum entry is dropped for the sum).
3. **node**: only for the **direct line** of a measured total (section 4.4).

- A line that reaches a total **only through a resonance never takes a c from it**: the total measures a sum,
  not this line (like with like). Without an exact or product entry of its own such a line is `unmeasured`
  (class none, c = 1 ± 1). Example: the B⁰ D\*\*ℓν lines: the product-first rule gives each D\*\* state its own c,
  not one common c from the D̄\*⁰π⁻ℓν total (since 4.6 these lines are `override`, section 7; the rejected
  node-first option: `DECISIONS_LOG.md`, point piece-2 M1).
- The product result is always stored (`c_prod`, `prod_pdgids`), whatever was used for c.
- **Lines with < 10 % of their rate in a total** (P < 0.10, `P_MIN`) take no c from it and do not count for
  its ranking.

### 4.4 The remainder rule for direct lines: G3/G4 (AGREED and DONE 2026-11-17)

- The direct line of a total is, in the decay file, a phase-space line meant as the non-resonant part; PDG
  measures the total. So the direct line takes what the total leaves:

      c = max(0, (V − Σ_k c_k f_k) / Σ_direct f),   f = BF_MC × P

  where V is the PDG total, Σ_direct f runs over the total's direct lines (one line in most cases; two where two
  lines share one total, e.g. 797/798, section 6.5) and Σ_k over the other lines feeding it: a line with a c enters
  with c_k ± σ_k, a line without c with 1 ± 1, a line the decay file puts above its own PDG limit with limit/2 ±
  limit/2 (flag `limit_capped`). σ_c adds in quadrature F_INTERFERENCE = 20 % of the subtracted part ÷ Σ_direct f.
- **Why 20 % of the subtracted part.** A total is not exactly the sum of its parts: fit-fraction sums of the
  amplitude analyses are 103-118 % (LHCb ψ(2S)K⁺π⁺π⁻ 102.7 ± 8.6 %, single terms up to ± 8 %; D⁺D⁻K⁺ 106.6 %;
  D̄⁰π⁺π⁻ 115-118 %; D⁻π⁺π⁺ 115-116 %). The allowance is zero for a line alone in its total and large where the
  remainder is a small difference (for D⁻π⁺π⁺ it is 18 % of the total). The rejected alternatives:
  `DECISIONS_LOG.md`, points G3/G4.
- **Clamp at 0** (flag `remainder_clamped`, 8 rows) where the other lines exceed the total; flag
  `remainder_unstable` (38 rows) where the remainder's σ exceeds it. Both keep their c (until 2026-11-17 an
  unusable remainder gave "unmeasured").
- **Order.** Totals with a `direct_line` exception first, then from the fewest bodies up (then smaller relative
  PDG error), so a remainder can use the c of another node row; flag `order_dependent` if a line subtracted as
  1 ± 1 gets a c later (never on the real file). A line that takes its c from a total gets its
  extra_uncertainty at once, before larger totals subtract it.
- The same pattern ("∪", remainder "to fill the inclusive measurement") is what the Belle II tag-mode notes
  (BELLE2-NOTE-PH-2022-046, -2022-002) applied to the B → D(\*)nπ modes; our comparison reproduces their numbers
  (D⁻a₁⁺ closes after point D1, D\*⁻a₁⁺ c = 1.01, D̄\*⁰a₁⁺ 1.04). Totals they did not fix (692, 693, 797, 799, 652,
  658, 4210, 4216, 464, 4087, 453): `DECAY_FILE_ISSUES_FOR_BELLE2.md`, section 3.
- Today 89 rows of `b_mode_pdg_nodes.csv` have role `node` (87 PDG entries; a lepton entry counts once for e and
  once for μ) with 302 feeding lines; the 186 node rows of the table (big picture) name 84 distinct totals in
  `res_node`. Make-up of the node σ_c, averaged over the 89: 65 % the total's own PDG error, 9 % measured feeders,
  13 % 1 ± 1 feeders, 13 % interference term.
- Exception for the semileptonic non-resonant D(\*)πℓν lines: no remainder (piece-2 point M2, then 4.7 masking;
  section 7.3).

### 4.5 Anti-B rows

- Only the B⁰ and B⁺ blocks are matched; B̄⁰ and B⁻ rows take the result of their charge conjugate.
- Where the conjugate is not listed, the neutral-kaon and K\*⁰ flavor is ignored and `block_asymmetric` is set.
- Where the conjugate is listed with another BF, the **corrected BF** is transferred: c = c(conj) × BF(conj) /
  BF(own) (flag `cp_transfer`; G6, 2026-11-17; not for a c from a PDG sum entry). Example: B⁻ line 5892 takes
  0.494 × 5.9·10⁻⁴ / 1.5·10⁻³ = 0.194 ± 0.234 from 4345 (section 6.5). The design of 2026-11-13 ("combine
  differing blocks per physical mode first") is replaced by this rule.
- An exception can name only a B⁰ or B⁺ line (the loader refuses others); anti-B rows follow.

### 4.6 Checks (flags only; nothing is forced)

- **Closure:** after all c, every measured final-state total is compared with the sum of c × BF × P; |pull| > 3
  sets `node_not_closed` on its feeding lines (column `unclosed_nodes`). The PDG value travels with every
  feeding line (`node_info`). Totals are not forced to close (M1).
- **Limits:** `above_limit` compares max(1, c) × BF_MC with every own limit of a line (relative tolerance 10⁻⁶,
  R1.2).
- Further checks, flags only (c unchanged): `resonance_mismatch`, `flavor_twin`, `measurement_conflict`,
  `c_extreme`, `node_ambiguous`. Meanings: section 10.3.
- **c corrects rates only, not shapes** (section 13).

## 5. Kinds of c, with one worked example each

*Context.* Each kind answers "what measurement stands behind this line's c?". The examples use current values of
`b_mode_pdg_table.csv`; numbers ×10⁻⁴ unless marked. How the model uses c (nominal weights, which σ_c are
drawn): `BBBAR_MODEL.md`, sections 5.2 and 4.3.

### 5.1 exact

The PDG entry has exactly the line's final state and no other line feeds it. **Example:** B⁺ → D̄₁⁰π⁺ (4318),
PDG S041.214 = 14.6 ± 6.1, decay file 18.6 → c = 0.783 ± 0.328. Its product entries (S041.350, S041.579, after the
D₁ table correction) give `c_prod` 0.912 ± 0.117, kept as a cross-check.

### 5.2 product

The PDG entry is a chain. **Example (D2, 2026-11-17):** B⁰ → D⁻D_s0\*(2317)⁺ (790): PDG S042.253 = B(B⁰ → D⁻D_s0\*⁺)
× B(D_s0\*⁺ → D_s⁺π⁰) = 10.5 ± 1.6; decay file 73.8 × 1.00 → c = 0.143 ± 0.022; with 20 % added in quadrature (E10:
PDG gives B(D_s0\* → D_sπ⁰) = 100 +0 −20 %, so the true c can be up to 25 % larger) σ_c = 0.036. The four D_s0\*
lines: 790 0.143 ± 0.036 (S042.253), 791 0.085 ± 0.038 (S042.97), 4339 0.104 ± 0.028 (S041.321), 4340 0.053 ± 0.042
(S041.26), 0.8-10 % of the exclusive yield. The decay file carries the D_s\* mode values on these lines
(`DECAY_FILE_ISSUES_FOR_BELLE2.md`, 2.1: 7-19 × the PDG products; fixed in the later basf2 decay file of
light-2609-luna). The old reweighting's `utilities.PDG_CORRECTIONS` applied the same four ratios without
uncertainty.

### 5.3 node

The direct line takes the remainder of its total (section 4.4). **Example (E6, 2026-11-17):** B⁺ → ψ(2S)K⁺π⁺π⁻,
PDG S041.144 = 4.34 ± 0.54; feeders: the direct line 4105 (4.34, a copy of the PDG total) and ψ(2S)K₁(1270)⁺ (4108,
4.0 × B(K₁ → K⁺π⁺π⁻) 0.357 = 1.43, unmeasured, 1 ± 1). c(4105) = (4.34 − 1.43)/4.34 = 0.673; σ_c =
√(0.54² + 1.43² + (0.2 × 1.43)²)/4.34 = 0.356. The total closes. The S-wave entry S041.858 (ψ(2S)K₁ × B(K₁ →
K⁺π⁺π⁻) = 0.33, one of three K₁ waves of the LHCb amplitude analysis) is excluded; using it would have given
4108 c = 0.23. Reason: no usable own entry; the paper's ≈ 0.7 lies inside 1 ± 1; 4108 has 0.022 % share.
Other node lines with a visible share: 697 D⁻a₁⁺ 1.061 ± 0.111 (G1), 613/614 D\*∓D± 1.007 ± 0.095 (D3), the
D(\*)D̄(\*)K lines (section 6.4 and 4.2: 655 0.969 ± 0.081, 654/653 0.964 ± 0.082, 649 0.976 ± 0.087, 647
0.960 ± 0.120, 4207 0.945 ± 0.135, 4205 0.948 ± 0.103, 4213 0.942 ± 0.118, 4212 0.964 ± 0.078, 4217 0.959 ± 0.173,
4218 0.957 ± 0.215), 795 D⁻K⁺K̄\*⁰ 0.345 ± 0.241 (side effect of point D1).

### 5.4 nonres (P2, AGREED 2026-11-18, DONE)

PDG has 37 non-resonant entries (24 measured, 13 limits). Where the decay file has a line for **every other**
measured component of the total, the NR entry is the like-for-like source of the direct line (`nonres_direct`
exception, flag `nonres_source`) and the total becomes a closure check only; otherwise the phase-space line also
carries components without a line and keeps the remainder. **Example:** B⁰ → Λ̄_c⁻pπ⁺π⁻ (816): S042.360
(non-resonant = not through Σ_c(2455)/(2520), whose components all have lines 817-819) = 5.4 ± 1.0, decay file
10.19 → c = 0.530 ± 0.096 (was 0.886 from the unfolded remainder). 11 entries: lines 816, 1068, 1070, 1078, 1159,
4517-4520 (charmless, c ≈ 1.0, the decay file copied PDG's NR values), 5022 (0.525 ± 0.098), 4437 (B⁺ → K⁺μ⁺μ⁻,
0.728 ± 0.046). Remainder kept: 4216 (B⁺ → D⁺D⁻K⁺: components without a line are 85.5 % of the LHCb fit
fractions; the NR entry would give 0.24), 4217, 4218 (B⁺ → D\*∓D±K⁺: the four LHCb NR waves are 61 % of the totals;
the NR entries would cut both lines by 40 %), 510 (η_cK⁺π⁻, 2.14 ± 0.70). S041.579 (D̄₁⁰π⁺ × B(D̄₁⁰ → D̄⁰π⁺π⁻
NR)) is used only as a product cross-check of 4318.

### 5.5 isospin (I1, 2026-11-17; value from G5)

A line takes the corrected BF of its isospin partner, scaled by the lifetime ratio 1.076 (section 1; `TAU_RATIO`,
± 0.004); the partner must have an exact or product c. **Example:** B⁰ → ψ(3770)K⁰ (592-594; only PDG limits of
products in B⁰, exceeded by the file): partner B⁺ → ψ(3770)K⁺ (4162) has c = 0.532 on BF_MC 4.88 → corrected
2.60; for B⁰ 2.60 / 1.076 = 2.41 against the K⁰ final state's 4.80 → c = 0.503 ± 0.349 (σ and the
`measurement_conflict` flag carried from the partner).
- **Why isospin is allowed here:** the isospin check (`isospin_report`, `b_mode_isospin_check.csv`, 154 pairs of b →
  cℓν and b → cc̄s lines; committed file, checked 2026-12-05): 45 pairs with both c, χ² = 46.5 / 45 (e and μ rows
  duplicate), no pair beyond 2.5σ (largest χ_c2Kπ 2.4σ, J/ψK 2.0σ). b → cūd modes (D\*\*π, Dρ) are not paired. The
  decay file itself breaks isospin in 53 of 154 pairs by > 10 % (e.g. D̄⁰D⁰K⁺ / D⁻D⁺K⁰ = 1.80 × 1.076): mostly each
  line follows its own PDG value.
- The other candidates of 2026-11-17 (D⁺D⁻K⁺, ψ(2S)K⁰π⁺π⁻, η_c(2S)K⁰, ...) were not applied (later measured or
  < 0.01 %). The piece-2 isospin c of B⁰ → D₀\*⁻ℓν was replaced by an override in 4.6 (history: `DECISIONS_LOG.md`,
  point piece-2 M2b).

### 5.6 external (P5 2026-11-18; 3.4 2026-11-20)

A measurement not (yet) in PDG: c = value / BF_MC, σ_c = error / BF_MC; `pdgids` = `external:<source>`. The table
refuses to build once PDG has an exact or product entry for that final state, so the exception is revisited.
- **Belle + Belle II (P5):** BELLE2-PUB-PH-2025-024 v12 measures B⁰ → D\*⁻ηπ⁺ = 2.78 ± 0.24 ± 0.19 and B⁺ → D̄⁰ηπ⁺ =
  5.70 ± 0.26 ± 0.44 with the D_s band (1.90 < M(ηπ) < 2.05 GeV) vetoed. **Example:** line 733 (decay file 2.56): c
  = 2.78 / 2.56 = 1.086, σ_c = √(0.24² + 0.19² + (0.05 × 2.78)²)/2.56 = 0.131 (5 % for the vetoed band); 4269
  (4.00): 1.425 ± 0.146. Their partners 732 (D⁻ηπ⁺), 4293 (D̄\*⁰ηπ⁺) are unmeasured (1 ± 1). Shapes stay phase
  space. PYTHIA cannot make these final states as first-generation daughters (section 3.1); through a resonance
  among its daughters (D(\*)a₀⁺, D(\*)a₂⁺, D̄\*\*⁰η) it could, but in the 12 sample files of 2026-11-18 no PYTHIA
  decay has such a daughter list. The paper also argues that D(\*)ηℓν is not the gap; the gap lines follow the
  recipe (section 7.3).
- **LHCb-based (3.4):** the 20 D\*\*D_s(\*) and three-body D_s(\*)Dπ lines; derivation and values in section 8.
  **Example:** B⁺ → D̄₂\*⁰D_s⁺ (4186): B(B⁺ → D\*⁻D_s⁺π⁺) = 0.173 × 8.17·10⁻³ (S042.49) = 1.41·10⁻³; D₂\* fit
  fraction 11.7 % → 1.65·10⁻⁴ through D₂\* → D\*⁻π⁺; ÷ the decay file's B(D̄₂\*⁰ → D\*⁻π⁺) 0.2669 → 6.2 ± 1.2;
  decay file 42 → c = 0.148 ± 0.029.

### 5.7 override (4.6, 4.7; DONE 2026-11-26)

An external target replaces the PDG c; the PDG result stays visible (exact entries appended to `pdgids`,
products in `c_prod`); applied inside the block match before the node pass, so remainders and closures use it.
Value 0 masks a line (since 4.7). Used for the semileptonic rates only. **Example:** B⁰ → D₁⁻ℓν (368): HFLAV 2023
(arXiv:2411.18639, Table 34) B⁻ product B(B⁻ → D₁⁰ℓν) × B(D₁⁰ → D\*⁺π⁻) = 0.27 ± 0.015 % ÷ B(D₁ → D\*⁺π⁻) 0.4286
(after 4.5) ÷ 1.076 = 0.585 ± 0.043 %;
decay file 0.704 % → c = 0.832 ± 0.061 (the PDG products give `c_prod` 0.945 ± 0.073). All override values:
section 7.

### 5.8 ratio (τ lines; 4.6, DONE 2026-11-26)

c = R × c_partner × BF_MC(partner) / BF_MC(line), σ_c = relative × c (R's error only; the partner's σ enters the
toys as a separate source, `BBBAR_FIT.md`). **Example:** B⁰ → D⁻τν (418): R(D) = 0.296 (SM, HFLAV 2023), partner
367 D⁻ℓν c = 0.986 on 2.14 %; c = 0.296 × 0.986 × 2.14 / 0.640 = 0.976, σ_c = 15 % → 0.146. Flag `bkg_model_only`
on B → Dτν rows (rule: `BBBAR_MODEL.md`, section 5.3). All τ values: section 7.2.

### 5.9 half_limit and limit_auto (G3 2026-11-17; 3.3 2026-11-20)

A line the decay file puts above its own PDG upper limit gets c = limit/2 ± limit/2 (class `limit`): the
convention already used inside remainders. **Example (E12):** B⁺ → D̄₁⁰ρ⁺ (4319, share 7.3 %): decay file 37.2
(= 2 × D̄₁⁰π⁺, the "D\*\*ρ = 2 D\*\*π" prediction of the tag-mode notes), limit < 14 (S041.215, CLEO) → c = 7 / 37.2 =
0.188 ± 0.188 (rejected options: `DECISIONS_LOG.md`, point G3). Since 3.3 the same rule applies automatically
(flag `limit_auto`) to 17 rows: 523-526 (B⁰ → η_c(2S)K\*⁰, S042.436) 0.295; 4337 (B⁺ → D⁺K̄⁰, wrong strangeness,
S041.398) 0.091; 1659 (K′\*⁺π⁻) 0.473; 2090 (J/ψD̄⁰) 0.096; 1181, 1811, 915, 4573 (b₁K⁰, ρ⁺b₁⁻, ηf₀, b₁⁺π⁰) 0.391,
0.234, 0.400, 0.165; and their conjugates. Largest share 0.037 % (5880). A limit line below its limit keeps c =
1 ± 1.

### 5.10 veto (G6 2026-11-17; P7 2026-11-19)

c = 0 ± 0 (class none) for a line that must not exist; the anti-B conjugate inherits. Three entries:
- **4349** B⁺ → D̄\*⁰K⁺K\*⁰ (ΔS = 2; conjugate 5888): section 6.5.
- **806** B⁰ → D\*⁰π⁺π⁺π⁻π⁻ (2.72·10⁻³; conjugate 2616) and **1002** B⁰ → Λ̄ΛD⁰ (1.0·10⁻⁵; 2812): wrong charm
  flavor. The scan of every B line for net charm of the wrong sign (2026-11-19) found only these two besides the
  CKM-suppressed b̄ → ūW⁺(→ cs̄) lines (all ≤ 10⁻⁴) and lines already handled (798, 4337/4338). They had matched
  exact (c 1.00 ± 0.18, 1.00 ± 0.28) to S042.195 and S042.457, whose texts lack the bar (CLEO 2002 "B̄⁰ →
  D\*⁰π⁺π⁺π⁻π⁻"; BaBar 2014 "B̄⁰ → D⁰ΛΛ̄"); the right-flavor states are not in the B⁰ block. 0.27 % of B⁰ decays
  had a wrong-sign D⁰ (max share 0.07 %); no flag had caught it. Decision (c): veto, rewrite S042.195 and S042.457
  to anti-charm form, report to Belle II (`DECAY_FILE_ISSUES_FOR_BELLE2.md`, 1.1-1.2). Reason: wrong-sign charm is
  the composition the model is about; the veto keeps it out of the CC/WC comparison at negligible cost.

### 5.11 Lines without a measurement: 1 ± 1 (N1 = point 3.3, DONE 2026-11-20)

- Every **hadronic** line without a c has c = 1 ± 1 (σ_c 100 %): lines with no PDG entry, lines that feed a
  measured total only through a resonance (flag `unmeasured`, M1), limit lines below their limit. Lines above
  their limit: section 5.9. Semileptonic and inclusive lines without a measurement keep c = 1 without σ.
- Reason: closes point N1, which piece 2 left open; same lack of measurement → same convention; in the model
  these lines belong to the model classes N₁/N₂, whose rate is the class parameter (`BBBAR_MODEL.md`, section
  4.1). Rejected options: `DECISIONS_LOG.md`, point 3.3.
- Implemented at the end of the node pass; σ added on 3659 rows, no c changed by it.
- 22 N₁/N₂ rows (0.012 % of the yield; 449, 458, 459, 495, 737, 4080, 4108, ...) feed a total whose remainder was
  computed with them at 1 ± 1 (the remainder rule, section 4.4); how the toys treat them: `BBBAR_FIT.md`.

### 5.12 The D₁(2420) table: `sub_decay` (4.5, DONE 2026-11-26)

Not a kind of c, but it changes every product and fold through a D₁. `DecayGraph.reweight` multiplies the lines
of a resonance's decay block with n daughters by weights[n] and normalizes the block again, before any product
prediction or fold. One entry: D₁⁰, D̄₁⁰, D₁⁺, D₁⁻, weights {2: 1.0731, 3: 0.8907}, i.e. B(D₁ → D\*⁺π⁻) = 0.4286
(derivation: section 8.3). Effect on the D₁ lines (current): 736 B⁰ → D₁⁻π⁺ product S042.331 0.621 → 0.697 ±
0.157; the two products of each D₁ℓν line now agree (B⁰ S042.420 → D̄\*⁰π⁻ and S042.623 → D⁻π⁺π⁻: 1.014 / 0.843
→ 0.945 / 0.948; B⁺ S041.257 / S041.783: 0.939 / 0.807 → 0.875 / 0.907; χ²_prod 1.17 → 0.00 and 1.23 → 0.06), kept
as `c_prod` under the HFLAV override; 4318 (exact) unchanged. D₁τν (420, 4058) and D₁ρ (740, 4319) have no
product. The weight's uncertainty is not added to σ_c: it is one source shared with the event weight
(`BBBAR_MODEL.md`, section 6.8; `BBBAR_FIT.md`). The HFLAV override of D₁ℓν and the D₁D_s externals use 0.4286 /
0.429 directly.

## 6. The exceptions file and the case groups

*Context.* The automatic rules cannot know that a PDG text has a misprint, that a measurement was made in a mass
window, or that a newer measurement exists outside PDG. Every such hand decision is one entry of
`Samples/dec/pdg_exceptions.json`, with a `reason` that quotes the PDG text where a PDG entry is concerned. The
file is read every time the table is built; without an entry the automatic rule applies.

### 6.1 Actions and current content (verified 2026-12-05: 166 entries)

| Action | What it does | Entries |
|---|---|---|
| `override` | external target replaces c (value 0 masks) | 64 |
| `external` | measurement outside PDG gives c | 22 |
| `exclude_node` | PDG entry not used | 19 |
| `fold` | add a narrow state to the resonances counted in one entry (P6) | 18 |
| `tau_ratio` | τ line = R × light-lepton partner | 12 |
| `nonres_direct` | PDG NR entry is the source of the direct line (P2) | 11 |
| `rewrite` | PDG text replaced by `description` before parsing (misprints, charge sums); value unchanged | 8 |
| `extra_uncertainty` | relative σ added in quadrature (optional flag, e.g. `measurement_conflict`) | 5 |
| `veto` | c = 0 ± 0 | 3 |
| `direct_line` | a line reaching a total through a resonance is treated as its direct line | 1 |
| `isospin` | corrected BF of the isospin partner | 1 |
| `half_limit` | c = limit/2 ± limit/2 | 1 |
| `sub_decay` | reweight a resonance's decay table | 1 |
| `force_class`, `no_fold` | set a class by hand (applied before totals are split) / remove a fold | 0 (exist in the code) |

- An entry names a PDG entry (`pdgid`) or a decay-file final state (`mother`, `key`, B⁰ or B⁺ block only).
- Growth: 28 (until 2026-11-18) → 75 (P2-P6, 2026-11-18) → 79 (P7, 2026-11-19) → 99 (3.4, +20 external,
  2026-11-20) → 100 (4.5, +1 sub_decay) → 134 (4.6, +24 override, +12 tau_ratio, −2 isospin E8) → 166 (4.7, +40
  override, −8 force_class E7; 2026-11-26).

### 6.2 Register E1-E23 (piece 2 and P7)

Current values; E7, E8 removed in piece 4.

| # | Entry / lines | Action | Result and reason |
|---|---|---|---|
| E1 | S042.124 D₂\*⁻π⁺, D₂\*⁻ → "D⁰π⁻"; 739 | rewrite to D̄⁰π⁻ | misprint (D₂\*⁻ = c̄d); c 1.39 ± 0.09 from the product |
| E2 | S042.385 D₀\*⁻π⁺, D₀\*⁻ → "D⁰π⁻"; 738 | rewrite to D̄⁰π⁻ | misprint; c 0.27 ± 0.03 |
| E3 | S042.100 D_sJ(2457)⁺D\*(2010); 793 | rewrite D\*(2010)⁻ | charge conservation; cross-check of D\*⁻D_s1⁺ (c stays 1.00 ± 0.24) |
| E4 | S042.511 D±D\*∓ (CP-averaged); 613, 614 | rewrite as sum D\*⁺D⁻ + D\*⁻D⁺ | D3: Belle arXiv:1203.6647 measured one yield of both charge states; both c 1.007 ± 0.095 |
| E5 | S042.155 D\*(2010)⁺D⁻; 614 | exclude_node | D3: S042.511 fixes both, 2.6 × more precise; avoids c = 2 for one charge state |
| E6 | S041.858 ψ(2S)K₁(1270)⁺; 4108 | exclude_node | S-wave only of three waves (section 5.3) |
| E9 | S042.93 D⁻a₁⁺ excluded; `direct_line` 697 for S042.88 | exclude_node + direct_line | D1: the file makes all D⁻3π through a₁ ("LMH 06/2023"); the total (PDG fit 0.598 ± 0.061 %) is the measurement its authors used and 5 × more precise than S042.93 (0.60 ± 0.33 %, old); c 1.061 ± 0.111 (would be 0.56 ± 0.30); share up to 36 % of the exclusive yield in one table |
| E10 | 790, 791, 4339, 4340 | extra_uncertainty 20 % | D2 (section 5.2) |
| E11 | ψ(3770)K⁰ 592-594 from 4162 | isospin | I1 (section 5.5) |
| E12 | S041.215 D̄₁⁰ρ⁺; 4319 | half_limit | G3 (section 5.9) |
| E13 | ψ(3770)K⁺ 4162 | extra_uncertainty 65 %, flag measurement_conflict | P1 (section 6.4) |
| E14 | S041.360 ψ(3770)K⁺ total | exclude_node | P1: its average still carries Belle 2004 |
| E15 | S042.314 D\*⁻K⁰π⁺; 797, 798 | rewrite as charge sum | G6 (section 6.5) |
| E16 | B⁺ → D̄\*⁰K⁺K\*⁰; 4349 | veto | G6 |
| E17 | S042.360, .367, .282, .506, .446, S041.228, .59, .230, .231, .723, .704 | nonres_direct (11) | P2 (section 5.4) |
| E18 | S041.579 D̄₁⁰π⁺ × B(D̄₁⁰ → D̄⁰π⁺π⁻ NR); 4318 | rewrite to plain product text | P2: product cross-check of 4318 only; S041.443 (same sub-decay, includes D₁ → D\*⁻π⁺) marked duplicate |
| E19 | 12 window entries (section 6.7) | exclude_node | P3 |
| E20 | S041.797, .798, .799 | exclude_node | P4 (section 6.7) |
| E21 | 733, 4269 | external | P5 (section 5.6) |
| E22 | 18 entries (section 4.2) | fold | P6 |
| E23 | S042.195, S042.457 rewrite; 806, 1002 veto | rewrite (2), veto (2) | P7 (section 5.10) |

Later entries (no E number): 20 `external` of 3.4 (section 8), 1 `sub_decay` (4.5), 64 `override` and 12
`tau_ratio` (4.6, 4.7; section 7). Removed: E7 (8 `force_class` of the non-resonant D(\*)πℓν lines, M2) and E8 (2
`isospin` for B⁰ → D₀\*⁻ℓν), replaced by overrides.

### 6.3 G3, G4: direct lines of D(\*\*)π(π) totals (2026-11-17)

Lines that had taken c = 17 (D̄′₁⁰ρ⁺, 4321) and 79 (D′₁⁻π⁺, 737) from "what was left of a total" before M1 are
now unmeasured (1 ± 1). With the remainder rule (current): B⁺ → D⁻π⁺π⁺ (4301, share 0.53 %) 0.289 ± 0.826 (total
S041.14 10.73 minus D̄₀\*⁰π⁺ and D̄₂\*⁰π⁺); B⁰ → D̄⁰π⁺π⁻ (692) 0.279 ± 0.157; B⁰ → D̄\*⁰π⁺π⁻ (693) 0 ± 0.743
(clamped); D̄₁⁰ρ⁺ (4319) half_limit (section 5.9). Amplitude analyses agree within errors: for 692 the components
without a line (ππ S-wave, f₂(1270), D\*_v, ρ(1450), ρ(1700), ω, D₃\*) are 34 % of the normalized LHCb fit fractions,
the remainder gives the phase-space line 28 ± 16 %; for 4301 LHCb's S-wave would give c ≈ 0.7 and D̄₀\*⁰π⁺ c ≈ 1.0
instead of 1.16: no change.

### 6.4 G5 and P1: ψ(3770) and the DD̄K totals (2026-11-17)

- PDG lists B⁺ → ψ(3770)K⁺ three times: total S041.360 = 4.34 ± 1.10 (c = 0.89 ± 0.23), × B(ψ → D⁺D⁻) S041.362 =
  0.94 ± 0.35 (c 0.47), × B(ψ → D⁰D̄⁰) S041.361 = 1.55 ± 0.49 (c 0.61); the per-channel c combine to 0.53 ± 0.13
  (χ² 0.3) and disagree with the total. The total S041.360 averages Belle 2004 (4.8 ± 1.3, itself the sum of its
  two products, its D⁰D̄⁰ product superseded by Belle 2008 with 4.7 × the data) and BaBar 2020 (recoil, 3.2 ± 2.1);
  Belle 2018 (recoil, < 2.3) is listed, not used. Products / PDG ψ(3770) BFs give 2.6 ± 0.6; with the recoil
  measurements 2.2 ± 0.6. LHCb's fit fraction (14.5 % of D⁺D⁻K⁺) would give c ≈ 0.16. PDG ψ(3770) BFs equal the
  decay file's (0.52, 0.41).
- **Decision P+ (2026-11-17):** per-channel products for 4162, S041.360 excluded (E14), σ widened by 65 % (E13) so
  that LHCb's 0.16 lies about 1σ away. Reason: the products are like for like for a line whose events are DD̄K
  (M1) and agree with each other; the total carries a superseded measurement. Rejected options:
  `DECISIONS_LOG.md`, points G5, P1.
- Current c: 4162 0.532 ± 0.369; 4216 (D⁺D⁻K⁺, share 2.4 %) 0.427 ± 0.481; 4210 (D̄⁰D⁰K⁺) 0.893 ± 0.237; 652
  (D⁻D⁺K⁰) 0.868 ± 0.246; 658 (D̄⁰D⁰K⁰) 0.535 ± 0.533; 592-594 (ψ(3770)K⁰) 0.503 ± 0.349.
- B⁰ → D⁰D̄⁰K⁺π⁻ (S042.609, 3.51 ± 0.47): the decay file gives 5.72 (1.6 ×, 4.7σ), all through lines without an
  entry (ψ(3770)K\*⁰ 597-600, ψ(3770)K⁺π⁻ 602, D̄⁰K\*⁰D⁰ 674) and no direct line: all stay 1 ± 1, total flagged
  (kept by decision). Model-level check: `BBBAR_MODEL.md`, section 9.
- B → Dππℓν direct lines keep the remainder: the decay file built them as "the measured rate not covered by
  B → D₁ℓν" (current values: section 7.3).

### 6.5 G6: lines written with the wrong K⁰ / K\*⁰ flavor (2026-11-17)

- B⁰ → D\*∓K⁰π± (797, 798; share 0.11 %): S042.314 "B⁰ → D\*⁻K⁰π⁺" = 3.0 is BaBar 2005 (hep-ex/0412040), which
  measured both charge combinations together; the decay file puts 3.0 on each. E15 rewrites S042.314 as the
  charge sum; both lines share the remainder after D\*⁻K\*⁺ (754): c = 0.134 ± 0.162 each. Conjugates 2607,
  2608 follow.
- B± → D̄\*⁰K±K\* (4345, 4349; 5888, 5892; share 0.10 %): B⁺ → D̄\*⁰K⁺K\*⁰ needs two s̄ (ΔS = 2) and is forbidden;
  each block has one allowed and one forbidden line with the BFs swapped (Belle 2002 value conjugated without
  flipping the K\*⁰; the 2021 update did not remove it). 4349 vetoed (E16), 5888 inherits; 4345 node 0.494 ±
  0.594; 5892 0.194 ± 0.234 by CP transfer (section 4.5).
- Other `flavor_twin` lines (< 0.02 %; twins are limits or charmless): no action.

### 6.6 G7: J/ψKπ, J/ψKππ, J/ψωK (2026-11-17)

Seven of eight totals close after M1 and G3/G4. B⁰ → J/ψK⁰π⁺π⁻ (S042.211, 4.46 ± 0.40; LHCb 2014, CDF 2002) does
not: its feeders are J/ψK⁰ρ⁰ (468) and J/ψK\*⁺π⁻ (469), each 0.63 ± 0.58 from CDF-only entries that are each larger
than the total, J/ψK₁⁰ (457, 1.00 ± 0.36), J/ψK₂\*⁰, J/ψK₁′⁰ (459, 458, 1 ± 1) and the direct line 453 (clamped, 0 ±
1.228); after c 12.4 vs 4.46 (2.8 ×, flagged). No option within the rules closes it (options: `DECISIONS_LOG.md`,
point G7). Kept, flagged; largest share 0.06 %.

### 6.7 Entries excluded because they cannot be compared (P3, P4; 2026-11-18)

- **P3, mass windows:** a footnote scan of the 615 PDG entries the lines use or feed found windows only in
  charmless, radiative and baryonic modes (≤ 0.014 % of the yield). Entries whose averaged measurements are all
  window-restricted are excluded, the window in `reason`: S042.461 (ρ⁰K⁺π⁻, 0.75 < M(K⁺π⁻) < 1.20 GeV), S042.231,
  S041.307, S041.308, S041.474, S042.310, S042.376 (Kπ(π)γ), S041.356, S041.539, S041.744, S042.32, S042.571
  (p p̄, ΛΛ̄). Line 1140 and 5026 become class none; false `node_not_closed` flags on 871, 874-877, 1139, 1173, 1180,
  1666, 1859, 1883, 4415-4420 disappear.
- **P4, LHCb 2023 B⁺ → (K_SKπ)K (arXiv:2304.14891):** S041.797 (K⁰K⁺K⁻π⁺, gave line 4676 c = 29.5), S041.798,
  S041.799 (χ_c0K⁰π⁺, gave 4130 c = 6.8) are excluded. Reasons: LHCb subtracts only open charm, so charmonium
  (η_c alone 24 % of K_SK⁺K⁻π⁺) sits inside the totals and the matching does not fold it; and the normalization
  looks 2.89 = 2/B(K_S → π⁺π⁻) too large next to the paper's own ratios (our reading, not confirmed, no erratum).
  Effect ≤ 0.013 % of the yield; 4676, 4130 now 1 ± 1.

### 6.8 The case file (`B1_PIECE2_CASES.md`)

- A **case** is a PDG entry where the comparison does not work out: a line took its c from it with a warning
  (`c_extreme`, `remainder_unstable`, `remainder_clamped`, `node_ambiguous`), or after all c the sum still misses
  the PDG value by > 3σ ("not closed"). Upper-limit entries and entries that close are not cases.
- Ranked by the largest exclusive-yield share, in any sample table, of a line feeding the entry with P ≥ 0.1;
  cases ≥ 0.05 % are written in full (17 on 2026-12-05, 96 sample tables), the rest in one table (28). Case numbers change at every
  regeneration: refer to a case by its PDG entry. The 17 full cases: S041.649, S042.390, S042.311, S041.418,
  S041.336, S042.609, S041.14, S042.1, S042.239, S042.314, S041.289, S041.612, S041.19, S041.528, S042.211,
  S042.440, S042.4.
- **How to read a case.** Header: PDG (value ± error of the entry), MC sum (Σ BF × P over the feeding lines of
  the decay file), after c (the same sum with every line × its c; after c / PDG should be 1). Line table: the line
  by its daughters; dec line (B⁰ or B⁺ block, e mode for a lepton entry; for K⁰ final states all K⁰, K_S⁰, K_L⁰
  lines, BF = 0 ones included); BF; P; class; how; PDG id; c ± σ_c; "this entry" (yes if the line's c comes from
  this entry); flags (section 10.3); share. A `limit_capped` line enters every sum except "MC sum" with limit/2,
  not with the c = 1 of its row. The file is generated; do not edit it by hand. The generator points to sections 4, 5, 6, 6.8 and 10.3 of
  this file (regenerated 2026-12-05).
- An audit of the case file (R4, 2026-11-18) recomputed every header and line from the decay file and the PDG
  cache (largest pull difference 4·10⁻⁵ σ) and fixed the selection rules.

## 7. Semileptonic and τ lines

*Context.* For B → X_cℓν the analysis follows the Belle II recipe instead of PDG per flavor; the reasons and the
class rates are in `BBBAR_MODEL.md`, section 5.3. This section gives how that becomes per-line c. All values
current (`b_mode_pdg_table.csv`); μ lines and anti-B rows have the same c.

### 7.1 D(\*)ℓν and D\*\*ℓν: `override` to HFLAV 2023 (4.6 c2, d2; DONE 2026-11-26)

Targets per light lepton: B⁰ D\*ℓν 4.90 ± 0.11 %, Dℓν 2.11 ± 0.05 %; B⁺ = 1.076 × B⁰ ± 2 % (D̄\*⁰ℓν 5.272 ± 0.159,
D̄⁰ℓν 2.270 ± 0.070); D\*\*: HFLAV B⁻ product of each state (Tables 34-37; B(B⁻ → D\*\*⁰ℓν) × B(D\*\*⁰ → D(\*)⁺π⁻))
÷ the fraction of the full width that this sub-decay has: D₁ 0.4286 (D\*⁺π⁻, after 4.5), D₂\* 0.2669 (D\*⁺π⁻, the
decay file's fraction; e.g. 0.085 % ÷ 0.2669 = 0.3185 % for B⁺), D₁′ 2/3 (D\*⁺π⁻), D₀\* 2/3 (D⁺π⁻); B⁰ = B⁻ / 1.076;
D₀\* error × 3.3 (HFLAV scale factor), value 0.08 ± 0.10 % since 4.7. Reasons for these targets: `BBBAR_MODEL.md`,
section 5.3.

| Lines B⁰ (B⁺) | Mode | c B⁰ | c B⁺ | was (piece 2-4.5) |
|---|---|---|---|---|
| 366 (3998) | D\*ℓν | 0.959 ± 0.022 | 0.960 ± 0.029 | 0.959 / 1.007 (exact) |
| 367 (3999) | Dℓν | 0.986 ± 0.023 | 0.983 ± 0.030 | 0.991 / 0.957 |
| 368 (4000) | D₁ℓν | 0.832 ± 0.061 | 0.832 ± 0.059 | 0.946 / 0.881 (product) |
| 369 (4001) | D₀\*ℓν | 0.221 ± 0.276 | 0.206 ± 0.257 | 0.346 (isospin) / 0.346 |
| 370 (4002) | D₁′ℓν | 0.643 ± 0.102 | 0.644 ± 0.101 | 0.932 / 0.595 |
| 371 (4003) | D₂\*ℓν | 0.853 ± 0.063 | 0.854 ± 0.060 | 0.842 / 1.066 |

Node pulls of the PDG totals after 4.6: S041.145 +1.0σ, S041.146 −1.2σ.

### 7.2 τ lines: `tau_ratio` (4.6 b1, b4; DONE 2026-11-26)

c = R × corrected light-lepton partner (section 5.8); the R values and their priors (R(D) 0.296, R(D\*) 0.254 ±
15 %; D₁, D₂\* ± 30 %; D₀\*, D₁′ ± 50 %) and the reasons: `BBBAR_MODEL.md`, section 5.3. Before 4.6 the PDG τ
entries gave c 1.13-1.33 (implied R 0.31-0.35).

| Line B⁰ / B⁺ | Mode | c B⁰ | c B⁺ |
|---|---|---|---|
| 418 / 4056 | Dτν (flag `bkg_model_only`) | 0.976 ± 0.146 | 0.973 ± 0.146 |
| 417 / 4055 | D\*τν | 0.944 ± 0.142 | 0.945 ± 0.142 |
| 420 / 4058 | D₁τν | 0.649 ± 0.195 | 0.698 ± 0.209 |
| 421 / 4059 | D₀\*τν | 0.049 ± 0.025 | 0.049 ± 0.025 |
| 422 / 4060 | D₁′τν | 0.064 ± 0.032 | 0.069 ± 0.035 |
| 423 / 4061 | D₂\*τν | 0.149 ± 0.045 | 0.161 ± 0.048 |

D\*\*τν per flavor: 0.66 % in the file → 0.133 % (B⁰), 0.143 % (B⁺) after 4.7 (sum of the four lines' c × BF_MC).
Node pulls of the PDG τ entries: S042.390 (B⁰ D\*τν) −3.1σ, S041.499 −2.6σ, Dτν −0.65σ / −0.39σ (expected: SM vs
measured).

### 7.3 Gap lines: `override` to the Belle II xwiki table (4.7 a; DONE 2026-11-26)

Recipe: xwiki "Correction of BF(B to Xc l nu) in generic MC" (HFLAV 2023 table by M. Prim, version
2026-11-17). Variant A′: the PDG-measured π⁺π⁻ lines keep their PDG c and only the rest of each category is filled
(changes yields by ≤ 0.03 % and keeps every D(\*)ππℓν closure at 0σ; a common c per category would pull −1.1 to
+1.5σ, −2.4σ for B⁺ D̄⁰π⁺π⁻). Decay-file BF per light lepton (verified in the file).

| Category | Lines B⁰ e (μ) | File B⁰ | Target | Lines B⁺ e (μ) | File B⁺ | Target | c per line (B⁰; B⁺) |
|---|---|---|---|---|---|---|---|
| non-resonant D(\*)π | 374-377 (398-401) | 0.276 | 0 | 4006-4009 (4033-4036) | 0.300 | 0 | 0 ± 0 (masked) |
| Dππ | 379-381 (403-405) | 0.049 | 0.07 | 4011-4013 (4038-4040) | 0.053 | 0.07 | π⁺π⁻: 379 2.636 ± 1.395 (node S042.556); 4011 3.328 ± 1.217 (node S041.649). π⁰: 380, 381 0.523 ± 0.598; 4012, 4013 0 ± 3.0 (the π⁺π⁻ line already fills 0.077) |
| D\*ππ | 383-385 (407-409) | 0.245 | 0.20 | 4015-4017 (4042-4044) | 0.263 | 0.22 | π⁺π⁻: 383 0.486 ± 0.218 (exact S042.557); 4015 0.619 ± 0.150 (exact S041.650). π⁰: 384, 385 1.064 ± 0.532; 4016, 4017 1.000 ± 0.455 |
| Dη, D\*η | 387, 388 (411, 412) | 0.217 each | 0.88 each | 4022, 4023 (4049, 4050) | 0.201 each | 0.92 each | 4.055 ± 4.055; 4.577 ± 4.577 (100 %) |

- The Dπ⁺π⁻ℓν remainders changed with the 4.6 overrides (earlier values: `DECISIONS_LOG.md`, points G5, 4.5, 4.6).
- 40 rows have c = 0: 32 non-resonant rows at 0 ± 0 (16 lines × B and anti-B) and 8 B⁺ ππ π⁰ rows at 0 ± 3.0.
- Semileptonic b → c sums and the D(\*)η "purely a guess" reason: `BBBAR_MODEL.md`, section 5.3. Which gap σ_c are
  drawn (none; r_bg and the gap nuisances carry them): `BBBAR_MODEL.md`, section 5.5.
- **Closure after 4.7** (PDG errors only): B⁰ → D̄⁰π⁻ℓν (S042.311, PDG 0.364 ± 0.021 %, MC after c 0.172 %) −9.4σ,
  B⁺ → D⁻π⁺ℓν (S041.418, PDG 0.382 ± 0.020 %, MC after c 0.181 %) −9.9σ (≈ −1.1σ with the D₀\* uncertainty
  included); D̄\*⁰π⁻ℓν (S042.312) −1.5σ; D\*⁻π⁺ℓν (S041.419) −0.1σ. Closing Dπ through D₀\* would need 0.37 %, 5.6 ×
  the Belle B⁰ limit. Pull history: `DECISIONS_LOG.md`. Follow-up with SLME: `BBBAR_MODEL.md`, section 10;
  `SLME_NONRESONANT_DPILNU_NOTE.md`.

## 8. LHCb-based c for the D\*\*D_s(\*) and D_s(\*)Dπ lines (3.4)

*Context.* These 20 lines (1.36 % + 1.10 % of B decays per flavor) carried up to 19 % of a table's yield at
c = 1 ± 1 inside N₂, with no PDG entry. LHCb measured them relative to PDG modes. Decision (3.4, 2026-11-20, option
a): they leave N₂ and take `external` c (B⁰ lines as isospin copies of B⁺, ÷ 1.076). Reason: these are
measurements, the lines are large, and they explain most of the D_s excess (MC D_s X 12.4 → 11.0 %, Belle 2023
11.28 ± 0.43 %). The rest of the family (D(\*)D̄(\*)K\*, D_s Dππ) stays in N₂: `BBBAR_MODEL.md`, sections 6.5-6.6.

### 8.1 Inputs

- **D\*\*D_s(\*)** (623-628, 4182-4187): LHCb JHEP 08 (2024) 165, arXiv:2405.00098 (not in PDG 2026):
  B(B⁺ → D\*⁻D_s⁺π⁺)/B(B⁰ → D\*⁻D_s⁺) = 0.173 ± 0.012; R\* = B(D\*⁻D_s\*⁺π⁺)/B(D\*⁻D_s⁺π⁺) = 1.32 ± 0.16 (body 1.32 ±
  0.07 ± 0.14; the abstract says 1.31; 1.32 used); fit fractions D₁(2420) 74.8 %, D₁(2430) 14.7 %, D₂\*(2460) 11.7 %;
  with S042.49 B⁰ → D\*⁻D_s⁺ = (8.17 ± 0.80)·10⁻³ → B(B⁺ → D\*⁻D_s⁺π⁺) = (1.41 ± 0.17)·10⁻³. Per line: product c
  with the decay-file sub-BF D\*\* → D\*⁻π⁺. The file's D₁′ : D₁ : D₂\* ≈ 1 : 2 : 7 (CLEO-like) is inverted by LHCb.
  The D_s\* lines assume the D\*\* composition of the D_s mode (± 30 %). The only PDG entry, CLEO 2000 (S041.264), is
  old.
- **Three-body D_s(\*)Dπ** (629-632, 4189-4192): LHCb amplitude analyses of B⁰ → D̄⁰D_s⁺π⁻ and B⁺ → D⁻D_s⁺π⁺
  (arXiv:2212.02717, PRD 108 012017; arXiv:2212.02716): fit fractions only (D₂\* 22.2 %, virtual D\* 15 %, Dπ S-wave
  40-53 %). Bridge to an absolute rate through D₂\*: the D₂\* part of B⁺ → D⁻D_s⁺π⁺ = B(B⁺ → D̄₂\*⁰D_s⁺) after its c
  (0.62·10⁻³) × B(D̄₂\*⁰ → D⁻π⁺) of the file (0.3998) = 2.48·10⁻⁴; ÷ 22.2 % → total 1.115·10⁻³; the phase-space
  line 4189 carries everything but D₂\*: 1.115 × 0.778 = 0.868·10⁻³. D_s\*/D_s = 0.9 ± 0.4 for the D_s\* lines; π⁰
  lines × ½. The decay file has 3.6·10⁻³ on 4189 alone; its phase-space shape is also wrong (S-wave and virtual
  D\* dominate).

### 8.2 Values (current; anti-B conjugates follow)

| B⁰ line | B⁺ line | Mode | c B⁰ | c B⁺ | Max share B⁰ / B⁺ |
|---|---|---|---|---|---|
| 623 | 4182 | D₁′D_s⁺ | 0.483 ± 0.233 | 0.517 ± 0.250 | 0.26 / 0.75 % |
| 624 | 4183 | D₁′D_s\*⁺ | 0.317 ± 0.167 | 0.342 ± 0.183 | 0.59 / 1.38 % |
| 625 | 4184 | D₁D_s⁺ | 1.911 ± 0.378 | 2.058 ± 0.392 | 0.52 / 3.41 % |
| 626 | 4185 | D₁D_s\*⁺ | 1.282 ± 0.483 | 1.359 ± 0.523 | 0.79 / 2.12 % |
| 627 | 4186 | D₂\*D_s⁺ | 0.136 ± 0.029 | 0.148 ± 0.029 | 1.32 / 19.1 % |
| 628 | 4187 | D₂\*D_s\*⁺ | 0.190 ± 0.072 | 0.205 ± 0.077 | 3.14 / 6.61 % |
| 630 / 629 | 4189 / 4190 | D_s⁺Dπ (charged π / π⁰) | 0.218 ± 0.082 / 0.224 ± 0.086 | 0.241 ± 0.092 / 0.241 ± 0.090 | 0.37, 3.05 / 18.9, 0.20 % |
| 632 / 631 | 4191 / 4192 | D_s\*⁺Dπ | 0.196 ± 0.116 / 0.202 ± 0.120 | 0.211 ± 0.123 / 0.217 ± 0.126 | 0.36, 6.69 / 39.6, 0.23 % |

- **Error model** (in each entry's `reason`; used by the toys): S042.49 9.8 % (all 20 lines, shared with line 620
  D\*⁻D_s⁺); R_LHCb 6.7 %; D\*\* fit fraction per state; R\* 12 % and the D_s\* composition ± 30 % (6 D_s\* lines); D₁
  sub-decay 10 % (4 D₁ lines); bridge 30 % (8 three-body lines); D_s\*/D_s 44 % (4 lines). Where an entry's quoted
  error is smaller than its parts in quadrature, the fit fraction is trimmed (7 entries).
- 633-638, 4193-4198 (D_s(\*)Dππ) stay at 1 ± 1.

### 8.3 Revisions

- **D₁ through D\*π only (2026-11-20, same day).** LHCb sees B → D₁D_s only through D₁ → D\*π, so the c divides by
  B(D₁ → D\*⁺π⁻). Same-paper ratios Dππ/D\*π relative to the file's 0.430: Belle 2023 B⁺ → D̄₁⁰ℓν 0.98 ± 0.17, Belle
  2023 B⁰ → D₁⁻ℓν 0.77 ± 0.19, LHCb 2011 B⁺ → D̄₁⁰π⁺ 0.68 ± 0.20; mean 0.83 ± 0.11 (χ² 1.5/2); PDG product
  averages agree (0.83, 0.86, 0.61 for lines 368, 4000, 4318). With the file's isospin pattern B(D₁ → D\*⁺π⁻) =
  0.429 ± 0.019 instead of 0.399; the extra σ of the D₁ lines went from 40 % to 10 %. This ratio also defines the
  `sub_decay` weights (section 5.12).
- **Check 1 (4.2, 2026-11-25): × 1.081 on the eight three-body lines.** The "non-D₂\* part" 0.72 of piece 3 is not
  reproduced by any reading of arXiv:2212.02717 Table 6 (1 − 0.222 = 0.778; 0.736 without the small D\*\*/T_cs
  components; 0.766 normalized to the fit-fraction sum 94.7 %); the derivation script was lost. With 0.778 all
  eight values and errors scale by 0.778 / 0.72 = 1.081 (approved 2026-11-25; 16 table rows changed; comb + hadB
  yield +0.05 % in every region).

## 9. Checks of the inputs against other sources

*Context.* Cross-checks that did not change a nominal c but are recorded, with what was flagged.

- **Check 2 (4.2, 2026-11-25): BaBar 2011 D(\*)D̄(\*)K normalization.** The 22 BaBar 2011 modes (arXiv:1011.3929;
  lines 646-661, 4204-4219; 12.6 / 14.1 / 7.7 % of the CC-comb / SR / WC-comb yield) are normalized to PDG 2008 D
  BFs. PDG 2008 → 2026: D⁰ → K⁻π⁺ +1.2 %, K⁻π⁺π⁰ +3.5 %, K⁻π⁺π⁻π⁺ +1.3 %, D⁺ → K⁻π⁺π⁺ +1.0 %, D\*⁰ → D⁰π⁰ +4.5 %, D⁰γ
  −7.3 %, D\*⁺ → D⁰π⁺ 0; the BaBar values would move by −1 to −5 % per mode; PDG 2026 quotes them unrescaled; the
  exact factor needs the yield split per D sub-mode (not published). No change; inside the ≈ 6 % common BaBar
  component of the toys (≈ −0.4 % of the yield). The 22-mode sum closes: 3.68 ± 0.26 % (B⁰) / 4.05 ± 0.30 % (B⁺)
  vs MC after c 3.662 / 4.062.
- **S042.266 (B⁰ → D\*⁻D\*⁺K⁰)** averages BaBar 2011 with BaBar 2006, a subset of the same data (and Belle 2007):
  c(655) 0.969 ± 0.081 vs 0.988 ± 0.099 with BaBar 2011 alone. Flagged, not changed.
- **LHCb ratios between D(\*)D̄(\*)K modes** (in the listings, not in the PDG averages) are ≈ 2.3σ from BaBar's own
  (e.g. lines 646 / 648). Flagged.
- **B → X_sγ note** (BELLE2-NOTE-PH-2025-051 v0.4, tables 18-19, read 2026-11-18): where both use a measurement
  the weights agree (B⁰ → DD_s0\* 0.142 vs our 0.143; D̄⁰ρ⁺ 0.698 vs 0.72; D\*⁻a₁⁺ 0.99 vs 1.01; D̄\*⁰a₁⁺ 0.96 vs
  1.04); their release-9/release-6 factors reproduce our rel08 values for the modes the tag-mode notes changed
  (D⁻a₁⁺ 1.071 % = line 697; D₁⁻π⁺ 0.093 % = line 736). Their D(\*)ηπ weights correct a PYTHIA rate, not our lines.
- Also checked: B⁺ → D⁺K⁺π⁻ (5464) c = 275 is real (file 2·10⁻⁸ vs LHCb 5.6·10⁻⁶; share 0). Line 818 (B⁰ →
  Σ̄_c(2455)⁰pπ⁻, set to the limit of the Σ_c(2520) mode) would need c = 10.8; no action (share 0.005 %;
  `DECAY_FILE_ISSUES_FOR_BELLE2.md`, 2.2).

## 10. Outputs: columns, flags, source expressions

*Context.* What the committed CSV files contain, so that a row can be read without the code.

### 10.1 `b_mode_pdg_table.csv` (one row per (B flavor, final state); read with `pdg_match.read_table`)

| Column | Meaning |
|---|---|
| `mother_pdg`, `key`, `names` | B flavor, `mode_key`, daughter names |
| `n_daughters`, `is_sl`, `tau`, `n_charm` | properties of the final state |
| `dec_lines` | decay-file line numbers of the final state in its own block (N2) |
| `bf_mc` | decay-file BF of the final state |
| `pdg_class`, `how` | class and kind of c |
| `pdgids`, `bf_pdg`, `bf_pdg_err` | PDG entries used and the value behind c (for isospin rows the transferred value) |
| `c`, `sigma_c`, `pull` | the correction and (c − 1)/σ_c |
| `f_res_mc`, `f_res_pdg` | fraction the decay file makes through resonances (1 − direct/total) / sum of PDG's resonant sub-entries over the total (a lower bound); f_res_pdg ≫ f_res_mc means the decay file puts resonant rate into a phase-space line |
| `res_node`, `p_node`, `bf_mc_sum` | total used for a node c, the line's P in it, decay-file sum of the total |
| `c_prod`, `sigma_c_prod`, `chi2_prod`, `n_prod`, `prod_pdgids` | product result, always stored |
| `extra_rel` | relative uncertainty added by `extra_uncertainty` |
| `flags` | warnings (section 10.3) |
| `alt_pdgids`, `unclosed_nodes`, `twin_pdgids` | with `node_ambiguous`, `node_not_closed`, `flavor_twin` |
| `fed_nodes`, `node_info` | measured totals the line feeds with ≥ 10 % of its rate; per total "id: PDG value ± error, decay-file sum, after c (pull)" (N2) |

### 10.2 The other outputs

- `b_mode_pdg_nodes.csv` (574 rows): one row per PDG final-state entry fed by B⁰/B⁺ lines (lepton entries once
  for e, once for μ): value, error, decay-file sum before/after c, closure pull, role (`exact`, `node`, `limit`,
  `covered`, `multi_ks`, `product`, `duplicate` = product entry dropped as a repeat of another measurement), every
  feeding line with its
  lines, class and c.
- `b_mode_pdg_review.csv` (604 rows): every mode worth a look by hand, with `max_share` (largest share of the
  exclusive yield in any sample table), `max_share_table`, `n_top95` (in how many tables the mode is among those
  covering 95 % of the exclusive hadronic yield) and `why` (`top95`, `pull` > 3σ, `flag`); also the yield by class
  per region.
- `b_mode_isospin_check.csv` (154 rows): B⁰/B⁺ pairs (section 5.5): `r_mc` = BF_MC(B⁺)/BF_MC(B⁰)/1.076, `r_pdg`
  (after c), pull, status.
- **Linear source expressions (M4.1, DONE 2026-12-02).** Wherever a c is set, its linear expression in named
  sources is set too: `b_mode_c_sources.csv` (5735 entries: row, mother_pdg, key, a0 = c before the clamp of a
  remainder, source, coefficient per 1σ) and `b_mode_c_source_list.csv` (2377 sources: name, kind ∈ pdg, ovr,
  ext, R, erel, limit, unm, interf; value, relative uncertainty, info). Names: `pdg:<id>`, `ovr:`/`ext:<mother>:<key>`
  (e and μ share them), `R:<source>` (B⁰ and B⁺ share it), `erel:`, `limit:`, `unm:`, `interf:<node>`; a node
  subtracts every line with that line's own sources; τ rows = R × partner; isospin copies and CP transfers scale
  their source's expression. The linear σ equals σ_c on every row except the 24 τ rows (partner added: 15.0 →
  15.2 % for B⁰ → D⁻τν) and 4 node rows whose inputs share a source (453/2263, 4083/5626; up to 5 %). Non-linear
  parts: the clamp at 0, τ rows, products through D₁. Use of the sources (toys, eigen-NPs): `BBBAR_FIT.md`.

### 10.3 Flags

| Flag | Meaning |
|---|---|
| `unmeasured` | feeds a measured total only through a resonance, no own entry: c = 1 ± 1 |
| `remainder_clamped` / `remainder_unstable` | remainder negative, c = 0 / σ of the remainder > c |
| `node_not_closed` | a total this line feeds misses PDG by > 3σ after c (`unclosed_nodes`) |
| `node_ambiguous` | another total of the same size could have given the c (`alt_pdgids`) |
| `order_dependent` | see section 4.4 (never set on the real file) |
| `limit_capped` | line without c above its own limit: limit/2 ± limit/2 in remainders and closures |
| `above_limit` | decay file or c × BF above a PDG limit of the line |
| `limit_auto` | half_limit set by the 3.3 rule |
| `c_extreme` | c outside [1/3, 3] (not set for vetoed lines) |
| `measurement_conflict` | c rests on measurements in tension; σ_c widened (P1) |
| `isospin`, `cp_transfer` | c from the isospin partner / corrected BF of the conjugate transferred |
| `block_asymmetric` | B and anti-B blocks differ for this final state |
| `flavor_twin` | equals a measured or limit state if K⁰/K\*⁰ flavor or charge is ignored (`twin_pdgids`) |
| `resonance_mismatch` | PDG resonant fraction exceeds the decay file's by > 0.3 |
| `multi_ks` | several K_S in the PDG entry: no c |
| `nonres_source`, `external`, `override`, `ratio` | c from that kind of source |
| `bkg_model_only` | c of B → Dτν rows: BBbar model only, never the signal (`BBBAR_MODEL.md`, 5.3) |
| `exception_applied`, `tau`, `zero_bf` | an exception touched the row / τ final state / BF_MC = 0 |

## 11. Code and tests

*Context.* Where pieces 1-2 live and how they are tested. Analysis code needs numpy and pandas only; the `pdg`
package is imported only inside `build_pdg_table`.

- **`scripts/tools/decay_table.py`** (piece 1): `load_pdl` (class `ParticleTable`); `parse_dec` (one row per
  line: BF, daughters with aliases resolved and order kept, model, comment, `#$` directive; handles Alias,
  ChargeConj, CDecay, ModelAlias, PHOTOS; stops on an unknown token, since a token that is not a known model
  (`KNOWN_MODELS`) is most likely a missing particle); `build_mode_table` (class `ModeTable`: exclusive final states
  per B flavor, summed BF, lines, orders, zero-BF flag; PYTHIA lines apart); `classify_decays` (per stored list:
  exclusive/PYTHIA, semileptonic and lepton, open charm, charmonia, baryons, multiplicity without PHOTOS photons,
  flavor, BF_MC, line, list state); `classify_b_decays` (same on ntuple columns
  `<side>_<511|521>_<i>_daughterPDG`); `validation_report`; `load_mode_tables`, `classify_mode_tables`; helpers
  `canonical_order`, `mode_key`, `is_open_charm`, `is_charmonium`, `is_baryon`, `decay_properties`. Constants:
  `N_SLOTS` 7, `EMPTY` −1, `GEN_EXCLUSIVE` 1, `GEN_PYTHIA` 2, `LIST_COMPLETE/FULL/TRUNCATED` 0/1/2,
  `INCLUSIVE_NAMES`.
- **`scripts/tools/pdg_match.py`** (pieces 2-4): `build_pdg_table`, `load_pdg_table`, `load_exceptions` (validates
  every action), `parse_description`, `make_nodes`, `DecayGraph` (folding, `reweight`), `build_mode_pdg_table`
  (also takes its inputs in memory for full rebuilds, 4-7 s, used by `bbbar_toys.rebuild_check`), `c_source_tables`,
  `node_report`, `isospin_report`, `review_report`, `class_shares`, `table_lookup` / `pdg_info` (row lookup used by
  the model). Constants: `BROAD_WIDTH` 10 MeV, `MAX_DEPTH` 4, `P_MIN` 0.10, `UNMEASURED_SIGMA` 1.0, `F_INTERFERENCE`
  0.2, `RES_MISMATCH` 0.30, `C_EXTREME` 3.0, `TAU_RATIO` 1.076, `NO_FOLD_DEFAULT`, `PDG_NAMES`. The rules are also
  in the module docstring.
- **`scripts/tools/pdg_review_cases.py`** writes `docs/details/B1_PIECE2_CASES.md` (`MAIN_SHARE` 5·10⁻⁴).
- **Layout (piece 5, AGREED):** separate modules now; merged into `utilities.py` at the end of B1 if it fits.
- **Tests** (use only committed files, no network):
  - `scripts/tests/test_decay_table.py`, 15 tests (pass 2026-12-05): block sizes and BF sums (1381/1181, sum 1
    within 10⁻⁷), single lines, alias groups and B⁰/B̄⁰ asymmetry, other files (363 mothers), unknown tokens stop
    the parser, quark-content rules against every particle of the list, canonical order vs the CSV, photon rules,
    the reference CSV, every sample table, warnings on doctored samples, EvtGen's rules for repeated blocks, the
    export and long format, ntuple columns. Independent check (2026-11-12): a second implementation from the
    decay-file text agreed on every row of the six first tables (88,605 rows) and all 363 blocks.
  - `scripts/tests/test_pdg_match.py`, 38 tests: PDG cache and name table, parser, toy graphs for every rule
    (exact, lepton, node and remainder, unstable remainder, product, kaons and limits, conjugate blocks, every
    exception action, limit caps, P_MIN and closure, independent products, twins), the real table (coverage incl.
    veto count 6 and c = 0 from overrides, semileptonic incl. masking and the ππ split, J/ψ, double counting, D_s0\*,
    review fixes), isospin, node columns, CSV round trip, review report, and one test per later point
    (`test_nonres_external_and_windows_nov18`, `test_narrow_folds_p6`, `test_wrong_flavor_p7`,
    `test_n1_convention_33`, `test_lhcb_ds_lines_34`, `test_d1_sub_decay_45`).

## 12. How to rerun

From the repository root:

    python3 scripts/tools/pdg_match.py              # all b_mode_*.csv in csv_output/ (cached PDG table)
    python3 scripts/tools/pdg_match.py --rebuild-pdg  # first re-dump the PDG table (needs the pdg package)
    python3 scripts/tools/pdg_review_cases.py       # regenerate docs/details/B1_PIECE2_CASES.md
    python3 scripts/tests/test_decay_table.py
    python3 scripts/tests/test_pdg_match.py

`pdg_match.py` prints the BF by class, the PDG entries by kind and the review summary. The sample decay-mode
tables are written by `utilities.export_bbbar_decay_mode_tables` (they refuse to overwrite). After any change of
the exceptions file: rerun both scripts, then the model outputs (`BBBAR_MODEL.md`, section 8) and the toys
(`BBBAR_FIT.md`).

## 13. Open items

| Item | Status | Where |
|---|---|---|
| Short check of the D-chain BFs (D⁺ → K⁻π⁺π⁺ 9.38 % in the file, D\*⁺ → D⁺X 32.3 %, D\*\* → D(\*)π, D_s\*\* → DK) against PDG, a table (piece-2 M4); a cached D-decay table with Part C (needs a parent argument in `build_pdg_table`) | AGREED, to do | `PART_B_PLAN.md`; `PART_C_KL.md` |
| Totals above PDG kept by decision: B⁰ → J/ψK⁰π⁺π⁻ 2.8 × (G7), B⁰ → D⁰D̄⁰K⁺π⁻ 1.6 × (G5); unmeasured ψ(3770)K\*, ψ(3770)Kπ lines probably high | recorded | `BBBAR_MODEL.md`, sections 9-10 |
| Charmless totals that no longer close since P2/P6 (share 0): S042.80 +9.1σ, S041.282 +6.6σ, S041.284 −6.8σ, S041.24 +2.6σ, S042.81 +13.5σ | recorded | – |
| Shapes: phase-space lines do not describe measured resonance content (D̄⁰π⁺π⁻, D⁻π⁺π⁺, D⁺D⁻K⁺, D\*DK, ψ(2S)K⁺π⁺π⁻, D(\*)ηπ, D_sDπ); c corrects rates only | OPEN | – |
| D(\*)πℓν closure tension with the non-resonant lines masked; D₀\*ℓν rate 0.08 or 0.126 % | OPEN, with SLME | `BBBAR_MODEL.md`, section 10 |
| Absolute B⁺ → D⁻D_s⁺π⁺ would remove the 30 % bridge of the three-body externals | possible improvement | `BBBAR_MODEL.md`, section 10 |
| S042.266 double counting; LHCb vs BaBar D(\*)D̄(\*)K ratios; LHCb R\* 1.31 vs 1.32; P4 normalization reading (2.89) unconfirmed | flagged | section 9, 6.7 |
| Case file and code text out of date (sample-table count, σ of lines without a c, pointers to the retired piece-2 and piece-4 review files) | DONE 2026-12-05 (generator text and `pdg_match.py` docstring retargeted to this file; case file regenerated) | `scripts/tools/pdg_review_cases.py`, `pdg_match.py` |
| MC16rd EvtGen externals version not traced | STATED, not followed up | – |
| Signed ancestor-B PDG code (neutral flavor) and 10 daughter slots in the ntuples | in the script for the full reprocessing (2026-12-27) | `NEXT_REPROCESSING.md`, section 2 |
| Merge `decay_table.py`, `pdg_match.py` into `utilities.py` | AGREED (piece 5) | `PART_B_PLAN.md` |
| Counting: "82 of the 404 PDG ids used" (asymmetric errors) vs "565 PDG ids in the table" (M4.5) use different definitions | not reconciled | – |
