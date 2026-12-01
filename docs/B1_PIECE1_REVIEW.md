# Step B1, piece 1: decay-file parser and generator classification (review)

*Naming (2026-12-01): Part B steps renumbered (old B0–B9 = new B1–B10; step B1 is the former B0, the decay-table step); the Part B design pieces are now "design topics"; the old plan was split into PLAN_A/B/C. Regions renamed 2026-12-01: SR, CC-comb (former comb CR), WC-tight (former WC with the SR cut), WC-comb (former WC); RS is now CC.*

**Main goal of piece 1:** read the MC16rd decay file and tell, for every B decay stored in our samples,
whether EvtGen generated it from an explicit line of the decay file ("exclusive") or PYTHIA generated it
("PYTHIA"), together with its decay-file line, its MC branching fraction BF_MC and its charm content.

Status: **DONE** (scouting 2026-11-12, code and independent review 2026-11-12, sample tables
2026-11-13). Last updated: 2026-12-01 (split from sections B.11, B.12 and B.13 of the old plan
`BDT_OPTIMIZATION_AND_BBBAR_PLAN.md`, last updated 2026-11-27; content unchanged apart from names).

**How to read this file.** Read the Summary (section 1) and the big-picture tables (section 2: the five pieces of step B1, then tables 1–3) first. The table of points
says what was decided on each question and links to its details. The details (sections 4–8) keep the
facts, the reasons and the dated findings. The big picture of Part B is in
[`docs/PLAN_B_BBBAR_MODEL.md`](PLAN_B_BBBAR_MODEL.md); the design of the model in [`docs/B_DESIGN_REVIEW.md`](B_DESIGN_REVIEW.md).

**Status labels** (as in all Part B files)

| Label | Meaning |
|---|---|
| **DONE** | implemented and run (tests pass) |
| **AGREED** | discussed and agreed, not implemented yet |
| **STATED** | an input or fact provided by the analyst |
| **PROPOSED** | suggested, not yet discussed point by point |
| **OPEN** | still to be settled |

**Terms used in this file**

| Term | Meaning |
|---|---|
| comb | `bkg_combinatorial`: true D and true ℓ from *different* B mesons of the same BB̄ event. Two B decays per candidate: the "D side" (the B that made the D) and the "ℓ side" (the B that made the lepton) |
| hadB | `bkg_hadronicB_secondaryL`: true D and true ℓ from *one* hadronic B decay, the ℓ from a secondary charm decay. One B decay per candidate (D side only, since D and lepton share one B) |
| SR | signal region, `lgb_tight` = `sig_prob>0.52 and fakeD_prob<0.13 and continuum_prob<0.11` ([`docs/PLAN_A_SR_BDT_CUT.md`](PLAN_A_SR_BDT_CUT.md)) |
| CC-comb | correct-charge combinatorial control region (the tuning region, former "comb CR"); today `lgb_comb` (`fakeD_prob<0.15 and continuum_prob<0.5 and combinatorial_prob>0.5`), then BCS |
| WC-tight / WC-comb | wrong-charge control regions with the SR cut `lgb_tight` (data blind until step B9) / with the comb cut `lgb_comb` |
| CC / WC | correct-charge reconstruction (D and ℓ of opposite charge, as for signal; former "RS") / wrong-charge (same-sign) reconstruction |
| BCS | best-candidate selection (one candidate per event) |
| decay file | `Samples/dec/DECAY_BELLE2_rel08.DEC`, the EvtGen master decay file of the MC16rd generic production |
| line | one decay of a B in the decay file (B → daughters, with a BF and a decay model) |
| exclusive / PYTHIA | a B decay generated from an explicit line of the decay file / by PYTHIA (the inclusive "rest") |
| block | the list of lines of one B flavor in the decay file (B0, anti-B0, B+, B-) |
| mode, final state | the set of daughters of the B (photons from final-state radiation removed) |
| canonical order | daughters sorted by \|PDG\|, particle before antiparticle, empty slots last |
| raw order | the daughter order as stored in the ntuple |
| BF_MC | branching fraction of a final state in the decay file (alias lines summed) |
| c | correction of one exclusive decay line, c = BF_PDG / BF_MC (piece 2) |
| PHOTOS | the final-state-radiation package; its photons are added after the listed daughters |

## 1. Summary

What piece 1 found and decided, in the order it happened:

- **Decay-mode tables (DONE).** `utilities.export_bbbar_decay_mode_tables` writes, per sample, the B
  decays of comb (D side and ℓ side) and hadB as tables with signed PDG codes, in canonical and raw
  order. These tables are the input of the parser and the test data of the whole step (section 4).
- **The decay file is the production's (STATED).** `DECAY_BELLE2_rel08.DEC` is byte-identical to the
  file of basf2 release-08-00-10 and release-08-03-00; release differences within MC16rd are taken as
  negligible (section 4.4).
- **Exclusive and PYTHIA final states are disjoint (DONE, checked in the source 2026-11-18).** A Belle II
  patch of EvtGen makes PYTHIA redecay whenever it produces a final state that the decay file lists. So
  the generator of a B decay is a lookup of (B charge, daughter set); the daughter order is only a
  cross-check. This replaced the first idea of using the daughter order as a PYTHIA tag (section 5.2).
- **All semileptonic decays are exclusive; PYTHIA is a long tail.** PYTHIA can only be treated by class
  (charm count, multiplicity), not mode by mode (section 5.2).
- **The name → PDG map comes from basf2's `evt.pdl`** (committed as `Samples/dec/evt_rel08.pdl`); the
  `particle` package fails on 17 names. Decay-file comments can't define "measured" (section 5.1).
- **PDG matching must be done per PDG final state, not line by line** (scouting finding that set up
  piece 2, section 5.3).
- **Parser and classifier DONE** in `scripts/tools/decay_table.py`, with a `validation_report` that
  tests the mechanism on every sample, a test file, and an independent second implementation that
  agreed on every row (sections 6 and 7).
- **Twelve sample tables (DONE, 2026-11-13):** {run1, run2} × {e, μ} × {CC-comb, WC-comb,
  SR}; all 72 tables pass `validation_report` (section 8).
- **First look at the composition:** in the SR, PYTHIA makes 56 % of the comb D side and 22 % of hadB;
  the exclusive hadronic modes with no PDG entry make 14–32 % of the comb D side and of hadB. These two groups are what the later
  pieces had to model (big-picture table 2).

## 2. Big-picture tables

**Table 0: the five pieces of step B1**

Step B1 (the former B0) turns the decay file and the PDG listings into a classification of every B
decay and into the per-line corrections c ± σ_c that the model of Part B needs. It needs no data. It
was split into five pieces:

| # | Piece | Status | Details |
|---|---|---|---|
| 1 | Generator classification: parser + lookup of the final state | AGREED and **DONE** (2026-11-12; sample tables 2026-11-13) | this file |
| 2 | PDG comparison: the unit (PDG final state, not decay-file line), the definition of "measured", product-of-BF modes, K⁰ vs K_S, upper limits | DONE (2026-11-17): all review points decided and implemented | [`docs/B1_PIECE2_REVIEW.md`](B1_PIECE2_REVIEW.md); dated record [`docs/B1_PIECE2_RECORD.md`](B1_PIECE2_RECORD.md); cases [`docs/B1_PIECE2_CASES.md`](B1_PIECE2_CASES.md) |
| 3 | Exclusive modes without a measurement: how they enter the model | DONE (2026-11-20): classes N₁/N₂ by quark process with priors, LHCb-based c for the D\*\*D_s and D_s Dπ lines, c = 1 ± 1 for the rest, isospin parameter for PYTHIA single charm | [`docs/B1_PIECE3_REVIEW.md`](B1_PIECE3_REVIEW.md) |
| 4 | Priors: c_k as weights or as widths; correlations; r_SL split; τ modes | AGREED (2026-11-27), all points 4.1–4.8; rate corrections of 4.5–4.7 DONE (166 exceptions); the event weights (ε, θ, D₁), r_SL/r_broad+gap, the composition nuisances and the toys of 4.1/4.2 are to be coded (step B5), as points M1–M6 (order and layout AGREED 2026-11-28; M1, line lookup and model classes, DONE 2026-11-30 in `scripts/tools/bbbar_model.py`; M2, parameterized weights, DONE 2026-11-30: `bbbar_model.ModelWeights`, generator constants in `Samples/dec/bbbar_model_norms.json`) | [`docs/B1_PIECE4_REVIEW.md`](B1_PIECE4_REVIEW.md); coding in [`docs/B1_MODEL_CODE_REVIEW.md`](B1_MODEL_CODE_REVIEW.md) |
| 5 | Code layout and committed inputs | AGREED: develop and test in separate modules; merge into `utilities.py` at the end if it fits. `evt_rel08.pdl` is committed next to the decay file. Cached PDG table: with piece 2 | [`docs/B1_MODEL_CODE_REVIEW.md`](B1_MODEL_CODE_REVIEW.md); for piece 1, section 8 here |

N₁ and N₂ are the scale factors of the unmeasured hadronic B decays with one charm quark (b → c + light
quarks) and with a cc̄ pair (b → cc̄s(d)); they are defined in piece 3.

**Table 1: generator share per table** (run1 e CC-comb sample `MC_e_comb`, `lgb_comb` + BCS, no
`common_cut`; percent of candidates; scouting of 2026-11-12)

| Table | Exclusive | PYTHIA |
|---|---|---|
| comb charged, D side | 54.5 % | 45.5 % |
| comb charged, ℓ side | 73.8 % | 26.2 % |
| comb neutral, D side | 40.9 % | 59.1 % |
| comb neutral, ℓ side | 58.5 % | 41.5 % |
| hadB charged | 62.3 % | 37.7 % |
| hadB neutral | 71.6 % | 28.5 % |

**Table 2: composition by generator and PDG class (first look, 2026-11-13).** Percent of the
PID-weighted comb + hadB yield, e and μ, run1 and run2 summed. Piece-1 classes, with the PDG classes of
the scouting prototype (indicative only; known false negatives, e.g. J/ψ K₁). "excl." = exclusive,
"had." = hadronic, "SL" = semileptonic.

| Region | Table | excl. SL | excl. had., PDG measured, 2-body | excl. had., PDG measured, ≥ 3 bodies | excl. had., PDG product only | excl. had., no PDG entry | PYTHIA, 1 charm | PYTHIA, ≥ 2 charm |
|---|---|---|---|---|---|---|---|---|
| SR | comb, D side | 13.4 | 3.9 | 10.7 | 1.7 | 14.4 | 38.6 | 17.1 |
| SR | comb, ℓ side | 51.0 | 5.2 | 3.9 | 1.9 | 5.9 | 26.8 | 5.0 |
| SR | hadB | 0.8 | 25.4 | 16.4 | 9.1 | 25.9 | 2.2 | 19.8 |
| CC-comb | comb, D side | 7.6 | 8.1 | 9.9 | 2.9 | 14.5 | 42.8 | 13.8 |
| CC-comb | comb, ℓ side | 45.9 | 7.5 | 4.3 | 2.5 | 6.5 | 28.2 | 4.8 |
| CC-comb | hadB | 0.6 | 14.4 | 16.2 | 6.7 | 31.8 | 5.1 | 24.8 |
| WC-comb | comb, D side | 7.0 | 7.3 | 7.2 | 3.0 | 14.6 | 50.5 | 10.1 |
| WC-comb | comb, ℓ side | 77.4 | 3.6 | 2.3 | 1.5 | 3.9 | 7.8 | 3.2 |
| WC-comb | hadB | *6.0* | *16.4 (2- and ≥ 3-body together)* | | *3.3* | *14.3* | *51.8* | *7.8* |

- The WC-comb hadB row was not part of the first look. Its values (in italics) are taken from the piece-2 table "yield by class"
  ([`docs/B1_PIECE2_REVIEW.md`](B1_PIECE2_REVIEW.md)): "measured" = exact 12.9 + node 3.5 + isospin 0.0, "no PDG entry" =
  "had. none"; the piece-2 classes differ slightly from the first-look classes (e.g. SR comb ℓ side
  excl. SL 50.5 there vs 51.0 here). Piece 2 also gives WC-comb hadB "had. limit" 0.3.
- PYTHIA without charm and exclusive modes with only an upper limit are below 0.5 % everywhere.
- The "measured, ≥ 3 bodies" column is where line-by-line matching fails (resonances, section 5.3):
  4–16 % of the yield. Piece 2 must treat it per PDG final state.
- Exclusive hadronic modes needed to cover 95 % of that yield: 59–124 per table; 147 distinct modes
  over all regions and tables. That is the scale of a hand-checked list.
- The model-class share tables of 2026-12-01 (N₁, N₂, r_SL, …) that replace this first look are in
  [`docs/PLAN_B_BBBAR_MODEL.md`](PLAN_B_BBBAR_MODEL.md), section 3.

**Table 3: the decay file in numbers** (scouting, 2026-11-12)

| Block | Lines | PYTHIA lines (BF) | Exclusive lines with BF > 0 (BF) | Zero-BF lines |
|---|---|---|---|---|
| B0 / anti-B0 | 1381 | 20 (48.3 %) | 1299 (51.7 %) | 62 |
| B+ / B- | 1181 | 16 (43.3 %) | 1131 (56.7 %) | 34 |

## 3. Points dealt with in piece 1

| # | Point | Status | Decision in one line | Details |
|---|---|---|---|---|
| 1.1 | Input: decay-mode tables from the samples | DONE | `export_bbbar_decay_mode_tables`: comb {charged, neutral} × {D, ℓ side}, hadB {charged, neutral} | 4.1 |
| 1.2 | Signed or absolute PDG codes | DONE | signed: `abs()` merges different decays and loses the B flavor | 4.2 |
| 1.3 | Which daughter order identifies a mode | DONE | canonical order identifies the mode; raw order kept (generator information) | 4.2 |
| 1.4 | Daughter order as a PYTHIA tag | STATED, superseded | superseded: the mode itself identifies the generator (1.9); order only a cross-check | 4.2, 5.2 |
| 1.5 | First findings in the run1 e CC-comb tables | DONE | top 150 modes cover 45–66 % only: automate the classification; PYTHIA contributes widely | 4.3 |
| 1.6 | Is the decay file the one of the production? | STATED | byte-identical to release-08-00-10 and -08-03-00; release differences negligible; externals not traced | 4.4 |
| 1.7 | Structure of the decay file (blocks, asymmetries, aliases) | DONE | parse all four B blocks as written; alias lines share a final state, BFs summed | 5.1 |
| 1.8 | Name → PDG map | DONE | from basf2's `evt.pdl` (`evt_rel08.pdl`), not the `particle` package | 5.1 |
| 1.9 | Exclusive vs PYTHIA | DONE | disjoint final states (EvtGen double-counting patch, checked in the source 2026-11-18): generator = lookup of (B charge, daughter set) | 5.2 |
| 1.10 | Photons among the daughters | DONE | match the full list first, then strip trailing photons; keep genuine photons (K\*γ) | 4.3, 5.2, 6.2 |
| 1.11 | 7 daughter slots: truncation | DONE | three list states (complete, full, truncated); counts are lower bounds in the last two; 10 slots requested at the next reprocessing | 4.3, 5.2, 6.2 |
| 1.12 | B flavor of a neutral B | DONE | from the matching block when unique; else unknown, BF_MC = mean of the two blocks; signed ancestor-B PDG requested | 5.2, 6.2 |
| 1.13 | Can decay-file comments define "measured"? | DONE | no: about 85 % carry no marker, `Gamma_N` numbers stale; "measured" comes from the PDG match (piece 2) | 5.1 |
| 1.14 | Scouting of the PDG match | DONE (input to piece 2) | compare per PDG final state, summing the lines that feed it | 5.3 |
| 1.15 | Parser and classifier code | DONE | `scripts/tools/decay_table.py`, numpy and pandas only | 6.1 |
| 1.16 | Classification rules | DONE | exclusive = set listed for an allowed flavor and stored in a line's order; otherwise PYTHIA | 6.2 |
| 1.17 | Self-check on every sample | DONE | `validation_report`: no decay on a zero-BF mode, set-not-order at the 10⁻⁵ level, no semileptonic or < 3-body PYTHIA | 6.2 |
| 1.18 | Flavor-ambiguous modes with different BFs in the two blocks | DONE (flagged) | `bf_blocks_differ`; piece 2 combines them per physical mode before forming a c | 6.2 |
| 1.19 | Tests and independent review | DONE | `scripts/tests/test_decay_table.py`; a second implementation agreed on all 88,605 rows and 363 blocks | 7 |
| 1.20 | One tagged table per sample; the twelve tables | DONE (2026-11-13) | `bbbar_modes_<tag>.csv`; all 72 tables pass `validation_report` | 8.1, 8.2 |
| 1.21 | Composition by generator and PDG class | DONE (first look) | PYTHIA and "no PDG entry" dominate the unknowns; 147 modes carry 95 % of the measured hadronic yield | section 2, table 2 |
| 1.22 | Committed inputs (piece 5) | AGREED | `evt_rel08.pdl` committed next to the decay file; the cached PDG table belongs to piece 2 | 8.3 |
| 1.23 | Still missing sample tables | OPEN | CC-comb band next to the SR (for step B2; one `sig_prob` band, chosen later from the `sig_bin` column); WC-tight (MC composition exported like the others from now on; data blind until step B9) | 8.2 |

---

# Details

## 4. Decay-mode tables: the input of the parser (old plan B.11)

### 4.1 Code (DONE)

`utilities.export_bbbar_decay_mode_tables` (with `utilities.decay_mode_table`) writes the decay-mode
tables from the `classify_mc_dict` samples: comb {charged, neutral} B × {D side, ℓ side}, and hadB
{charged, neutral} (D side only, since D and lepton share one B). One row per (canonical mode, raw
daughter order), with signed PDG codes, the candidate count, `mode_total`, `n_orders`, `n_daughters`
(photons included) and `truncated`. It first wrote six files with fixed names (the run1 e files used in
section 4.3); since 2026-11-12 it writes one tagged file per sample (section 8.1).

### 4.2 Design choices

- **Signed PDG codes:** `abs()` merges different decays (B⁺ → D⁻π⁺π⁺ vs B⁺ → D⁺π⁻π⁺) and loses the B
  flavor needed to match the right block of the decay table.
- **Canonical order** (by |PDG|, particle before antiparticle, empty slots last) identifies the mode; the
  raw order is kept because it carries generator information.
- **Daughter order as a PYTHIA tag (STATED):** EvtGen writes the daughters in the order of the `.dec`
  line, PYTHIA does not. A mode seen in more than one order has PYTHIA contributions; candidates in
  the `.dec` order are EvtGen or PYTHIA by chance (likely in 2-body modes). This gives at least a
  lower bound on the PYTHIA share per mode and helps with the exclusive-vs-PYTHIA ambiguity of design
  topic 3 ([`docs/B_DESIGN_REVIEW.md`](B_DESIGN_REVIEW.md), table "Design topics and other items" and section 6,
  "Topic 3 decision in full").
  **Superseded by the scouting (section 5.2):** exclusive and PYTHIA final states turn out to be
  disjoint, so the mode itself identifies the generator and the order is only a cross-check.

### 4.3 Findings from the run1 e CC-comb sample

Sample: `MC_e_comb`, `lgb_comb` + BCS, no `common_cut` (the BCS as the tree was then described; the trees were
regenerated without BCS, user 2026-12-01, and the re-exported tables apply cut → BCS in the notebooks).

| Table | Candidates | Distinct modes | Top 150 modes cover | Candidates in modes seen in > 1 order |
|---|---|---|---|---|
| comb charged, D side | 32,745 | 4,479 | 62 % | 31 % |
| comb charged, ℓ side | 32,745 | 5,332 | 66 % | 12 % |
| comb neutral, D side | 138,712 | 13,321 | 45 % | 52 % |
| comb neutral, ℓ side | 138,712 | 15,831 | 52 % | 32 % |
| hadB charged | 10,827 | 1,138 | 80 % | 31 % |
| hadB neutral | 26,935 | 2,014 | 79 % | 24 % |

- Checks passed: no quark or string codes and no −1 before a filled slot, so −1 always means an empty
  slot; every candidate has exactly one ancestor-B list; for comb the D- and ℓ-side B's are both
  charged or both neutral (B⁺B⁻ or B⁰B̄⁰ pairs); for hadB the D and lepton lists are identical in
  100 % of candidates.
- The top 150 modes cover only 45–66 % of the comb candidates, so a hand-made measured list can't be
  complete: automate the classification (step B1).
- Many modes appear in several daughter orders (up to 52 % of the comb neutral D-side candidates):
  PYTHIA contributes widely.
- Photons among the B daughters: 16–21 % of ℓ-side candidates (final-state radiation in semileptonic
  decays) vs 3–6 % on the D side. The parser should remove photons to identify the mode and keep a
  radiative flag, consistent with `measured_pdg_rad`.
- The 7th daughter slot is filled for 4–7 % of comb candidates (< 1 % of hadB); such decays may have
  more than 7 daughters. Harmless for the n-body classes (5+), but a hidden 8th daughter could be a
  second charm hadron. See the variable notes in [`docs/B_DESIGN_REVIEW.md`](B_DESIGN_REVIEW.md) (section 11, "Variables that
  may be needed later"; the old plan's "Notes") and [`docs/NEXT_REPROCESSING.md`](NEXT_REPROCESSING.md) (number of daughters of the ancestor B, 10
  slots instead of 7).

### 4.4 The decay table (STATED)

- `Samples/dec/DECAY_BELLE2_rel08.DEC` is the master decay file of the MC16rd generic production. It is
  byte-identical to `decfiles/dec/DECAY_BELLE2.DEC` of basf2 release-08-00-10 and release-08-03-00,
  and differs from release-08-00-00.
- STATED: MC16rd used release-08-00-08, -08-00-10, -08-01-10 and -08-03-00; their differences are taken
  as negligible here and are not followed up.
- The externals version is not known and is not traced.
- `validation_report` tests on every classified sample that the veto and the daughter-order convention
  hold (section 6.2); it can't tell whether the hadronic lines or the BFs of the file are those of the
  production.
- `Samples/dec/evt_rel08.pdl` is the EvtGen particle list of release 08 (names → PDG codes, charges);
  STATED.

## 5. Scouting: the decay file, the CSVs and the PDG API (old plan B.12, 2026-11-12)

Throwaway prototypes only, no repository code at that time. Every number was reproduced by a second,
independent script. Sample: the six CSVs (run1 e, `MC_e_comb`) of section 4.3.

### 5.1 The decay file

- Four explicit B blocks (B0, anti-B0, B+, B-), one decay per line, no continuation lines. Line counts
  and BF shares: table 3 in section 2.
- The conjugate blocks are not exact mirrors: 34 (neutral) and 18 (charged) final states differ, e.g.
  the K\*S / K\*L alias lines keep K\*0 in the anti-B0 block. All four blocks must be parsed as written.
- Alias lines (K\*S, K\*L, K\*0T) share one final state; their BFs are summed.
- The `particle` package fails on 17 names (D'_1±, D(2S), D\*(2S), Xu, Xsd, Xsu) and gives a wrong code
  for f'_0. The name → PDG-code map must come from basf2's `evt.pdl`.
- Comments can't define "measured": about 85 % of the exclusive lines carry no marker, the inline
  `Gamma_N` numbers are stale (0 of 42 correct in PDG 2026), and some `#$ BF(...)` directives point to
  the wrong particle.

### 5.2 Exclusive vs PYTHIA (changes section 4.2)

- After removing the trailing photons, a decay either matches an exclusive line, and is then stored in
  that line's daughter order, or matches no line. Exceptions: 8 of about 390,000 candidates. No
  candidate sits on a zero-BF line.
- Reason: a Belle II patch of EvtGen (`evtgen-02-00-01-avoid-double-counting.patch` in the externals)
  makes PYTHIA retry when its final state equals any listed channel of the same B, including zero-BF
  lines. That the MC16rd externals contain this patch is not confirmed, but the data behave so.
  *Checked 2026-11-18 in the source (belle2/externals; EvtGen R02-00-01):* the patch is applied in
  `Makefile.targets` since 2021-03-17. After each PYTHIA decay it calls `EvtDecayTable::inChannelList`,
  which compares the first-generation daughters as a set (order ignored) with every line of the
  parent's table except PYTHIA/JETSET lines, and redecays on a match (at most 1000 trials). So a
  listed final state (zero-BF lines included) never comes from PYTHIA as first-generation daughters;
  it can still come from PYTHIA through a resonance among the daughters (a different daughter list).
  The externals version of MC16rd itself is still not traced; release-08 postdates the patch.
- So the generator class is a lookup of (B charge, daughter set). The daughter order is a cross-check.
  The resulting shares per table are table 1 in section 2.
- All semileptonic decays are exclusive; PYTHIA modes never contain a lepton.
- PYTHIA modes are a long tail (the top 40 cover 10–40 %), so PYTHIA can only be treated by class
  (charm count, multiplicity), not per mode.
- Photons are always last in the stored order. A few lines have a genuine photon (K\* γ, Xsd γ): match
  the full list first, then strip.
- 7 filled slots does not mean truncated: 484 candidates are an exclusive decay plus photons; the lists
  with 7 non-photon daughters (3.5–6.5 % of comb) are certainly PYTHIA, with unknown true multiplicity
  and charm count.
- The B flavor is not stored. For neutral B it can't be recovered for 0.3–1.9 % of candidates; the
  class does not depend on it, BF_MC does for the 34 asymmetric final states.

### 5.3 PDG matching, first look (pdg package, 2026 edition, works offline)

This scouting set up piece 2 ([`docs/B1_PIECE2_REVIEW.md`](B1_PIECE2_REVIEW.md)), which replaced it.

| Exclusive lines, share of all B decays | B0 | B+ |
|---|---|---|
| PDG measurement of the same final state | 34.1 % | 38.5 % |
| only a product of BFs measured (D\*\*, D_s0\*, D_s1) | 5.8 % | 7.0 % |
| only an upper limit | 1.0 % | 0.3 % |
| no PDG entry | 10.4 % | 10.6 % |

- "No PDG entry" is mostly double-charm placeholders (D(\*)D(\*)K\*, D_s(\*)D nπ: 6.7 % of B decays) and
  the semileptonic gap and D\*\*τν modes (about 2 %). In the tables it is 10–44 % of the D-side
  candidates.
- Where PDG and the decay file agree on the meaning of a mode, c = BF_PDG/BF_MC is 1 within 1σ for
  most modes; about half of the nodes have c = 1 exactly.
- Matching line by line is wrong for multi-body final states: the PDG value includes the resonances
  that the decay file lists separately (J/ψ K⁺π⁻: naive c = 3.8, 0.87 after adding the K\* lines). The
  comparison must be made per PDG final state, summing the lines that feed it.
- The same summing shows real double counting in the decay file (D̄⁰π⁺π⁻: c = 0.53).
- D_s0\*(2317): the lines B → D(\*) D_s0\* carry the D_s\* BFs, 7–12 times the PDG product. These decays
  are 2–8 % of the candidates. `PDG_CORRECTIONS` already corrects exactly these four modes, without
  uncertainty.
- Broad D\*\* ℓν (D_0\*, D'_1) are 40–65 % above the PDG products; the narrow states agree.
- The yield-weighted r_meas width is 3–4 % if the modes are uncorrelated and 14–19 % if fully
  correlated. The "~15 %" prior on r_meas of the first-model proposal ([`docs/B_DESIGN_REVIEW.md`](B_DESIGN_REVIEW.md),
  section 6, "The reweighting model") is the fully correlated case. (r_meas was later replaced by per-line
  weights, piece 4, points 4.1 and 4.2.)

## 6. The code: `scripts/tools/decay_table.py` (DONE)

### 6.1 Functions

Needs numpy and pandas only. To be merged into `utilities.py` once step B1 is complete (piece 5).

| Function | What it does |
|---|---|
| `load_pdl` | names, PDG codes and charges from `evt_rel08.pdl` |
| `parse_dec` | one row per decay line: BF, daughters (aliases resolved, order kept), model, comment, `#$` directive. Handles Alias, ChargeConj, CDecay, ModelAlias and the PHOTOS keyword; stops on an unknown particle or model |
| `build_mode_table` | exclusive final states per B flavor: summed BF (alias lines share a final state), line numbers, daughter orders, zero-BF flag; PYTHIA lines kept apart |
| `classify_decays` | per stored daughter list: exclusive or PYTHIA, semileptonic flag and lepton, numbers of open-charm hadrons, charmonia and baryons, number of daughters without PHOTOS photons, B flavor where known, BF_MC, decay-file line, state of the list |
| `classify_b_decays` | the same on ntuple columns (`<side>_<511|521>_<i>_daughterPDG`) |
| `validation_report` | tests the mechanism on a classified sample; warns if it fails |
| `load_mode_tables`, `classify_mode_tables` | read a `bbbar_modes_<tag>.csv` file and classify its tables |

### 6.2 Rules of the classification

- A decay is **exclusive** if its daughter set is listed for an allowed B flavor and its stored order
  is the order of a decay-file line. Otherwise it is **PYTHIA**.
- A genuine photon is kept: the full list is tried first, then trailing photons are removed one at a
  time (K\*γ + FSR stays K\*γ; ηK⁰γ is not read as ηK⁰).
- Set listed, order not: PYTHIA. These are PYTHIA decays of the flavor whose block lacks the line (8
  candidates in the six tables).
- B flavor: from the charge for a charged B; for a neutral B from the block (or the order) that
  matches, when only one does. Otherwise unknown, and BF_MC is the mean of the two blocks.
- The 7-slot list has three states: complete; full (7 slots, charge consistent, more daughters
  possible); truncated (charge inconsistent, daughters certainly missing). Charm counts and the number
  of daughters are lower bounds in the last two.
- Inclusive pseudo-particles (Xu, Xsd, Xsu) are exclusive lines with a flag; they are not counted as
  charm.
- `validation_report` expects: no decay on a zero-BF mode; set-but-not-order matches only for sets
  listed for the other flavor, at the 10⁻⁵ level; no PYTHIA decay that is semileptonic or has fewer
  than 3 daughters. It is blind to missing or extra hadronic lines with 3 or more daughters and to
  different BFs: a decay missing from the file is simply called PYTHIA.
- Flavor-ambiguous modes whose two blocks give different BFs (J/ψ K\*⁰ and 12 others) are flagged
  (`bf_blocks_differ`); piece 2 must combine them per physical mode before forming a c_k.
- Where the file lists both X Y and X Y γ (ηK⁺, η′K⁺, φK⁺, Λ̄p), a decay X Y with one PHOTOS photon is
  assigned to the radiative line. About 10⁻⁶ of B⁺ decays; the class is unaffected.

## 7. Tests and independent review (DONE)

- **Tests** (`scripts/tests/test_decay_table.py`; 15 tests on 2026-12-01): block sizes and sums, single
  lines, alias groups and the B⁰/B̄⁰ asymmetry, CDecay, the quark-content rules against every particle
  of the list, the photon rules, the six CSVs (reference yields of the scouting, section 5, to the
  candidate; today read from `bbbar_modes_run1_e_CC-comb.csv`, which reproduces them), the warnings of `validation_report` on doctored samples, EvtGen's rules for repeated
  blocks, and the export function with its long format.
- **Independent review (2026-11-12):** a second implementation written from the decay-file text agreed
  on every row of the six tables (88,605 rows) and on all 363 blocks of the decay file. It found no
  wrong result; its robustness points are implemented.

## 8. Sample tables and committed inputs

### 8.1 Decay-mode tables per sample (DONE)

`export_bbbar_decay_mode_tables(samples, tag, ...)` writes one file `bbbar_modes_<tag>.csv` per sample,
with the columns `tag`, `selection`, `component`, `side`, `b_abs`, the mode columns, `n_candidates` and
`sum_w` (optional weights). It refuses to overwrite an existing file and accepts samples without
hadronicB_secondaryL (wrong-charge). The six older files (run1 e) stay as test inputs. (Note 2026-12-01:
the six older files are no longer in `csv_output`; the tests now use `bbbar_modes_run1_e_CC-comb.csv`,
which reproduces them exactly, see section 8.2.)

### 8.2 The twelve tables (DONE, 2026-11-13)

- Twelve files in `csv_output/`: {run1, run2} × {e, μ} × {CC-comb, WC-comb, SR
  (`lgb_tight`)}, with the PID weight in `sum_w`.
- All 72 tables pass `validation_report`.
- `bbbar_modes_run1_e_CC-comb.csv` reproduces the six older run1 e files exactly and is the test
  reference.
- They are the input of the composition (section 2, table 2), of the PDG yield tables of piece 2 and of
  the model code ([`docs/B1_MODEL_CODE_REVIEW.md`](B1_MODEL_CODE_REVIEW.md)).
- **Still missing (OPEN)** for step B2 (composition study): the CC-comb band next to the SR (one `sig_prob` band only, few slices for statistics; chosen later from the coarse
  `sig_bin` column of the sample tables). WC-tight (wrong charge with the SR cut): its data stay blind until
  step B9, its MC composition is now exported like the others. (Note 2026-12-01: the sample tables now carry the
  columns `dm_region` and `sig_bin` instead of cutting on them; the twelve existing files predate this and read as
  'all' until the re-export, which with WC-tight gives 16 files.)

### 8.3 Committed inputs (piece 5, AGREED)

- `Samples/dec/DECAY_BELLE2_rel08.DEC`: the decay file (STATED, section 4.4).
- `Samples/dec/evt_rel08.pdl`: committed next to the decay file; the only source of names, PDG codes and
  charges.
- The cached PDG table (`Samples/dec/pdg_bf_B_2026.json`) belongs to piece 2.
- Code layout: develop and test in separate modules (`decay_table.py`, then `pdg_match.py`,
  `bbbar_model.py`); merge into `utilities.py` at the end if it fits ([`docs/B1_MODEL_CODE_REVIEW.md`](B1_MODEL_CODE_REVIEW.md)).

### 8.4 Files of piece 1

| File | Role | Status |
|---|---|---|
| `scripts/tools/decay_table.py` | decay-file parser, final-state table, generator classification | DONE |
| `scripts/tests/test_decay_table.py` | tests of the module | DONE (pass) |
| `utilities.decay_mode_table`, `utilities.export_bbbar_decay_mode_tables` | decay-mode tables (CSV) of the BBbar background; one tagged file per sample since 2026-11-12 | DONE |
| `csv_output/bbbar_modes_*.csv` | the twelve sample tables; `bbbar_modes_run1_e_CC-comb.csv` is the test reference (it reproduces the six older run1 e files, which are no longer in `csv_output` on 2026-12-01) | DONE |
| `Samples/dec/DECAY_BELLE2_rel08.DEC` | decay file of MC16rd (release 08) | STATED |
| `Samples/dec/evt_rel08.pdl` | EvtGen particle list of release 08 | STATED |
