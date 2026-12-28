# Part B plan: BBbar background control regions and the BBbar background model

Last updated: 2026-12-26 (B9 complete, V5 passed, section 11; v5-window-run); 2026-12-26 (WC-tight sidebands checked, section 11; v5-sidebands-run); 2026-12-26 (B10 started, section 12; b10-start); 2026-12-26 (blind run of the WC-tight check, section 11; v5-blind-run); 2026-12-26 (WC-tight rule agreed and coded, section 11; v5-rule); 2026-12-26 (is the model minimal, section 10; minimal); 2026-12-26 (rerun of the trimmed model checked, u 0.92, transfer term 4.8 %, sections 9 and 10; trim-run); 2026-12-26 (seven parameters fixed, section 10; trim); 2026-12-26 (V4 with the new PID tables checked, u 1.05, transfer term 5.5 %, sections 9 and 10; b8-pid2-v4); 2026-12-25 (5b, SR templates, toys and scans with the new PID tables checked, section 10; b8-pid2-chain); 2026-12-25 (joint tuning with the new PID tables checked, section 10; b8-pid2-run); 2026-12-23 (toys and scans at the new cut checked, section 10; b8-toys-scans-run, mu-dip); 2026-12-23 (5b and SR templates at the new cut checked, section 10; b8-5b-sr-run); 2026-12-23 (joint tuning at the new cut checked, B7 done, section 10; b7-joint-run); 2026-12-23 (runs at the new cut checked, u 1.11, section 9; b7-cut-run); 2026-12-22 (new control-region cut chosen and set, section 9; b7-cut); 2026-12-22 (B7 scan checked, section 9; b7-scan-run); 2026-12-22 (B7 target settled: u = 0.96 for e and μ, σ_B/B and u × D in quadrature, user; b7-transfer); 2026-12-21 (B7 started: section 9 target, D over all classes, u × D in the scan tool; section 15;
b7-transfer); 2026-12-21 (summary, B6 row, V4 row, section 15 and history: V4 non-closure carried as u × D, user
decision, b6-dplus-run; next B7); 2026-12-21 (k_pv and diagnostic rerun checked, upper-vertex D⁺ ruled out,
b6-dplus-run); 2026-12-21 (free upper-vertex D⁺ diagnostic k_dpup behind `--dplus-up`, b6-dplus-diag); 2026-12-21 (summary, V4 row and history: k_pv coded behind `--pv-up`, b6-dplus-code; model-size rule);
2026-12-21 (summary and V4 row: pair-truth result b6-pairs-run); 2026-12-20 (summary, big picture and V4 brought up to date: fdwin ruled out, pair-truth check b6-pairs); 2026-12-06 (rerun checked, B3 diagnostics designed, SR never unblinded); 2026-12-05 (created from the old plan and review files listed in `docs/README.md`, "Reorganized 2026-12-05")

**How to read this file.** It is the *plan* of Part B: why the part exists, which steps (B1-B10) lead to
the goal, what each step needs and produces, where each step stands, and what comes next. It holds no
reference details: what the model is → `BBBAR_MODEL.md`; how every per-line correction c is derived →
`DECAY_TABLE_AND_PDG.md`; how the model is fitted and its uncertainty propagated → `BBBAR_FIT.md`; the
physics and MC categories → `ANALYSIS_CONTEXT.md`. General terms (comb, hadB, CC/WC, BCS, c, N₁, N₂) are
defined in `docs/README.md`, "Terms used everywhere"; model terms (transfer term u × D, ...) in `BBBAR_MODEL.md`, section 2.1; status labels (DONE, AGREED, STATED, PROPOSED, OPEN) and the
naming of steps, pieces and regions are in `docs/README.md`. Progress words (IMPLEMENTED = coded, not yet run
cleanly; next; to do; not started; revisit = decided for now, to reopen at the step named) are used alongside
these five labels and are not labels themselves. A decision appears once here, with its point id;
the dated record (facts, options, reasons) is in `DECISIONS_LOG.md` under that id. Design-topic numbers (1-7)
and item ids I1-I13 refer to the design-time review; their records are in `DECISIONS_LOG.md` too.

## Summary

- **Goal.** Predict the comb + hadB background in the signal region (SR) from control regions, with a
  physics-based correction of the generator and an uncertainty the SR fit can use. The generator models this
  background badly (mainly hadronic B decays with wrong or missing branching fractions and the PYTHIA "rest"),
  so a single normalization uncertainty is not enough.
- **How.** A model of the background by decay class (step B1) is tuned on data in two control regions
  (CC-comb and WC-comb), checked in a third (WC-tight), and handed over to the SR fit as weights plus nuisance
  parameters (B10). The CC-comb cut itself is re-optimized (B7) so that the region predicts the SR best.
- **Where we are (2026-12-21).** The skeleton chain (tuning → 5b propagation → SR templates, WC-tight plots, cut
  scan, settings) is complete; the nominal tuning is the fake-D-tilt one (`..._nominal_fdtilt`, mx p\*_D form,
  quasi-likelihood). Validation ladder: **V1 PASSED**, **V2 passed** (deviance in the toys, scans with k_etapipi
  reported at its limit), **V3 31 of 40, all 9 failures documented**, **V4 FAILS**: CC-comb alone and WC-comb alone
  want N1 0.57 vs 0.80 and r_SL 1.05 vs 1.21 (4-5σ), so each predicts the other region's comb + hadB 13-21 % wrong.
  A free fake-D window / sideband factor per region does not close it (v4-fdwin-run, 2026-12-20): the tension is in
  the comb + hadB model. The pair-truth check (b6-pairs-run, 2026-12-21, MC truth, first order) points at too much
  upper-vertex D⁺ in the MC: it fits the gap's p\*_ℓ and p\*_D shape best (−42 to −59 %), mixing is excluded, and
  PDG's B⁺ → D⁺X is below the MC while N₂ moves D⁰ and D⁺ together; the size is 1.5-2σ beyond the measurement.
  The user chose a new parameter (B6): k_pv, the P/V share of PYTHIA upper-vertex charm (b6-dplus, prior −0.7 ± 0.3
  from BaBar 2007), coded and tested behind `--pv-up` on 2026-12-21 (b6-dplus-code). An independent design review
  expects it to close only about 18 % of the V4 gap at first order, so the user added a one-off free upper-vertex D⁺
  factor (k_dpup behind `--dplus-up`, no prior, never nominal; b6-dplus-diag, 2026-12-21) to learn whether upper-vertex
  D⁺ can close the gap at all. The rerun (b6-dplus-run, 2026-12-21) rules upper-vertex D⁺ out: CC alone pulls the
  free factor up (+0.45 ± 0.16) and CC → WC gets worse; k_pv improves the joint fit but leaves the N1 / r_SL tension
  (4.1σ / 4.4σ) and V4 fails as before. **Decision** (user 2026-12-21): carry the V4 gap as the planned transfer
  term u × D (u ≈ 0.8-1.0 e, 1.1-1.5 μ from the nominal V4; with D(CC-comb, SR) 0.068 / 0.084 about 6-7 % e,
  9-12 % μ of the SR comb + hadB) and keep the nominal model. **Next:** B7, the CC-comb cut optimization with
  σ_B/B + u × D (section 9); the target is settled (u = 0.96 for e and μ, in quadrature; user 2026-12-22) and the scan is
  checked (b7-scan-run): best at `combinatorial_prob` > 0.4 and `sig_prob` > 0.05, 5.3 % against 7.0 % at
  `lgb_comb`. The user took this cut (b7-cut, 2026-12-22); at it V4 gives u = 1.11 ± 0.15 (1.05 ± 0.15 with the new PID tables, b8-pid2-v4; 0.92 ± 0.15 with the trimmed model, trim-run), so the
  target is 6.0 % (b7-cut-run, 2026-12-23); the user keeps the cut with this u; the joint tuning is
  checked (b7-joint-run), so B7 is done and B8 starts. Model size (user, 2026-12-21): parameters only with a
  physics reason; once the model works in both regions, trim (first candidate: θ with k_pv). The SR data are never
  unblinded (`DECISIONS_LOG.md`, SR-blind).
- **State 2026-12-26.** B1 to B9 are complete, the model is final and passed the WC-tight check (v5-window-run). B10, the hand-over to the SR fit, is
  in progress (section 12).

## Big picture: steps B1-B10

Order (AGREED, design topic 6): B1-B4 and C1 can run in parallel; then B5 → B6 (pre-tuning at the baseline
CC-comb) → B7 (cut, MC only) → B8 (final tuning) → B9 → B10. If the model chosen at B6 fails in the new CC-comb
at B8, one more iteration from B6. Step contents are PROPOSED unless marked.

| Step | What it does | Needs | Produces | Status | Details |
|---|---|---|---|---|---|
| B1 | decay table, PDG comparison, model code: every B decay in a class, c ± σ_c, class weights, toys, propagation, tuning code | decay file, PDG; no data | `decay_table.py`, `pdg_match.py`, `bbbar_model.py`, `bbbar_toys.py`, `bbbar_fit.py`, `5_BBbkg_tuning.py` | pieces 1-4 DONE / AGREED; M1-M5 DONE; M6 IMPLEMENTED, fixes DONE 2026-12-05; open: analyst's rerun, piece 5 | section 3 |
| B2 | composition: model-class shares in SR, CC-comb, its band, WC-comb, WC-tight; distances D(X, Y) | MC only (mode tables) | `bbbar_composition_{shares,distances,leverage}.csv` | DONE (rerun on 16 tables 2026-12-02); missing inputs PROPOSED | section 4 |
| B3 | fingerprints of generator weaknesses H1-H3; diagnostics of the data/MC difference | MC + CR data (analyst runs) | diagnosis; candidate parameters | method AGREED; first input 2026-12-04; diagnostics script coded and tested 2026-12-06 (B3-diag), analyst run next | section 5 |
| B4 | Fisher model design (Use A): which parameters free, with prior, merged or fixed | MC only; committed 5b Fisher matrix | parameter list | method AGREED; next | section 6 |
| B5 | settings of the tuning (fit model, regions, free/constrained/fixed, mask) | B4; tuning code | settings | code DONE (M6); settings to decide | section 7 |
| B6 | pre-tuning at the baseline CC-comb: models simple → complex, cross-predictions, choice of model, u | MC + data; C1 done | chosen model, u, class set of D | model: the tilt nominal (V1, V2 passed, V3 31 of 40 documented, V4 FAILED); the V4 non-closure carried as u × D, u ≈ 0.8-1.5 (user 2026-12-21, b6-dplus-run); exact u at B7 | section 8 |
| B7 | CC-comb cut optimization (Use B): the cut that best predicts SR comb + hadB | MC only (+ fakeD, continuum measurements) | new CC-comb cut | target AGREED 2026-12-22 (u = 0.96, in quadrature; b7-transfer); cut AGREED 2026-12-22 (b7-cut): `comb` > 0.4, `sig` > 0.05, set in the settings; V4 at it checked 2026-12-23 (b7-cut-run): u = 1.11, target 6.0 %; cut kept with u = 1.11 (user 2026-12-23), 1.05 with the new PID tables (b8-pid2-v4); joint tuning checked (b7-joint-run): DONE | section 9 |
| B8 | final tuning in the new CC-comb | MC + data | weights + covariance = SR prior | started 2026-12-23: tuning, 5b, SR templates, toys, scans checked; V2 fails in CC-comb win μ (mu-dip); tuning with the new PID tables checked 2026-12-25 (b8-pid2-run), 5b, toys, scans and templates too (b8-pid2-chain): V1 and V2 pass, with r_bg as an accepted leftover (user 2026-12-25); V4 with the new tables checked, u = 1.05 (b8-pid2-v4); three CC-comb μ V3 terms accepted (user 2026-12-26): DONE | section 10 |
| B9 | WC-tight check of the frozen model | MC + data | pass / fail | **COMPLETE, PASSED 2026-12-26 (v5-window-run)**; the model is final (trim-run, minimal); the pass / fail rule is agreed and coded (v5-rule), the blind run is checked (v5-blind-run: σ_tot 4.5 / 4.4 %); sidebands opened and checked (v5-sidebands-run: fake-D fit fine, its MissM2 and p_D_l shape not perfect in e, one more uncertainty agreed and coded); window run once: yields +0.4 / +0.3 σ, shapes p ≥ 0.31 | section 11 |
| B10 | hand-over to the SR: replace Part A's comb placeholder, NPs in pyhf, re-check the SR optimum | B8 output; SR fit | SR templates and NPs | started 2026-12-26 (b10-start): open points ordered; transfer term and MissM2 tails agreed and coded (b10-transfer, b10-tails); scaling of the transfer term changed (b10-templates-run), rerun of script 7 checked; 16 of the 57 NPs kept (b10-nps); weights on the other SR templates agreed and coded, with switches (b10-weights), rerun of script 7 checked; size of D\*\*ℓν + gap: three parameters (b10-dss-size); D(\*)τν inside the backgrounds follows the fit (b10-comb-signal); R(D\*) from the D\* veto region (b10-dstveto), run of script 7 checked; the region is fitted alone first, then with the SR (b10-joint-fit); fit script coded (b10-fit-script), first Asimov run checked 2026-12-27 (b10-fit-run: R(D⁺) ± 18 %); fake D shape from the sidebands, free per bin: agreed and coded 2026-12-27 (b10-fakeD-shape), rerun checked 2026-12-28 (R(D⁺) ± 20 %, R(D\*) ± 21 %) | section 12 |

Part C steps C1-C3 (K_L) belong to `PART_C_KL.md`; C1 runs before B6 (section 16).

## 1. Goal and why

*Context.* Part A fixed the SR cut with a placeholder for the combinatorial background. Part B replaces that
placeholder with a prediction that has a physical basis and an honest uncertainty.

- **What the CC-comb region is for** (AGREED; `DECISIONS_LOG.md`, design topic 1): a BDT region rich in comb +
  hadB, with other backgrounds, signal and normalization suppressed, whose comb + hadB comes from physics
  sources similar to the SR (similar decay-class composition and a similar 2D distribution of the fit
  variables). The cut was `lgb_comb` until B7 and is the B7 cut since 2026-12-22 (section 9; b7-cut), → BCS.
- **How the SR uses it** (STATED; PROPOSED equivalence): if CC-comb is pure enough, it is a channel of a
  simultaneous fit; otherwise a data/MC correction measured there is applied in the SR, with its uncertainty
  as prior. Both give the same expected uncertainty if the prior keeps the correlations: one normsys per
  eigenvector of the covariance, on all affected templates. The eigen-NPs exist (M5); the fit's role:
  `BBBAR_FIT.md`, section 1.1.
- **Plan-level reasons** (model-level reasons: `BBBAR_MODEL.md`, section 1.5):
  - Judge CC-comb by the uncertainty of the SR prediction, not by its purity alone: it exists to predict the SR.
  - Choose the cut on MC only: not looking at CC-comb data while choosing keeps the later data fit unbiased.
  - Wrong-charge regions add equations: a model that works in one mix only fits the sample.
  - Fingerprints before fits: test a hypothesis by its pattern in the data before adding a parameter.
- **Design status:** design topics 1 and 3-7 AGREED; topic 2 (why the old parameters misbehaved,
  regularization) discussed, to revisit if needed (`BBBAR_MODEL.md`, section 1.2).

## 2. Samples and regions in brief

*Context.* All definitions live in `BBBAR_MODEL.md`, section 2 (regions, key cuts, trees, sample tables) and
section 2.5 (why WC differs). Only what the plan needs:

- **Regions:** SR (`lgb_tight`), CC-comb (the B7 cut, until 2026-12-22 `lgb_comb`; tuning), WC-comb (wrong charge, same cut as CC-comb,
  tuning), WC-tight (wrong charge, `lgb_tight`, validation only). Each: cut → BCS; the SR uses the D_M window; the tuning uses
  the window and the D_M sidebands (which fix the free fakeD normalizations); e and μ jointly, run1 + run2 summed.
- **The band next to the SR:** a part of CC-comb with a lower bound on `sig_prob`, used for a cross-prediction;
  one band only, chosen later from the `sig_bin` column (AGREED; `DECISIONS_LOG.md`, B2.7).
- **WC-tight** (AGREED; `DECISIONS_LOG.md`, B2.4; user 2026-12-04): not in the tuning; it only validates it. Its
  MC is exported and used. Its data stay **blind until B9, then are unblinded like any other control region**
  (AGREED, user 2026-12-05; this joins the STATED of 2026-12-04, "a control region like the others", and B2.4,
  "blind check of the frozen model"; `DECISIONS_LOG.md`, B2.4).
- **SR data** are never unblinded in this work (STATED, user 2026-12-06; `DECISIONS_LOG.md`, SR-blind): no script
  loads them, and any selection that could contain SR events removes them.
- **Working rule** (AGREED 2026-12-01, for all later steps; `DECISIONS_LOG.md`, B2.2): keep a selection as a
  column rather than cut on it (`dm_region`, `sig_bin`).
- **Luminosities** (STATED): run1 ≈ 365/fb, run2 (partial) ≈ 125/fb, total ≈ 490/fb; generic MC = 4 × data
  (`BBBAR_FIT.md`, section 2.3).

## 3. Step B1: decay table and model code

*Context.* B1 builds everything the later steps use: the classification of every generated B decay, the
per-line corrections c with uncertainties, the parameterized weights, the σ_c propagation and the tuning
code. It closes when the tuning runs cleanly and piece 5 (code layout) is decided.

Coding order (AGREED 2026-11-28): M1 → M2 → M3 → B2 on the mode tables → M4 → M5 → M6.

| Item | What | Status | Details |
|---|---|---|---|
| piece 1 | decay-file parser, generator classification (exclusive vs PYTHIA) | DONE 2026-11-12 | `DECAY_TABLE_AND_PDG.md`, section 3 |
| piece 2 | PDG comparison per final state; per-line c ± σ_c; exceptions file (166 entries) | DONE 2026-11-17 | `DECAY_TABLE_AND_PDG.md`, sections 4-7 |
| piece 3 | decays without a measurement: N₁, N₂, r_s; LHCb-based c; c = 1 ± 1 | DONE 2026-11-20 | `BBBAR_MODEL.md`, sections 6.3, 6.5; `DECAY_TABLE_AND_PDG.md`, section 8 |
| piece 4 | priors and how the corrections enter (4.1-4.8) | AGREED 2026-11-27; rates DONE 2026-11-26 | `BBBAR_MODEL.md`, sections 5-6 |
| piece 5 | code layout | AGREED: separate modules, merged into or re-exported from `utilities.py` at the end of B1; final form PROPOSED (section 15) | `BBBAR_MODEL.md`, section 8 |
| M1, M2 | class per B decay; parameterized weights | DONE 2026-11-30 | `BBBAR_MODEL.md`, sections 4, 6 |
| M3 | gap-shape proxy (toy maps, to be replaced by gap MC) | DONE 2026-12-01 | `BBBAR_MODEL.md`, section 6.12 |
| M4 | source model of the c and toys | DONE 2026-12-02 | `BBBAR_FIT.md`, section 8 |
| M5 | propagation through the linearized tuning; eigen-NPs | DONE, validated 2026-12-04 (joint e + μ) | `BBBAR_FIT.md`, sections 9-10 |
| M6 | tuning rewritten on the model (`5_BBbkg_tuning.py`, `bbbar_io.py`); old script to `Old_scripts/`; free fakeD | IMPLEMENTED 2026-12-04; first run not usable; M6.6-M6.7 DONE 2026-12-04, M6.8 DONE 2026-12-05; **analyst's rerun next** | `BBBAR_FIT.md`, sections 5-7, 11 |

Also to do in B1 (AGREED): a short check of the D-chain branching fractions (D⁺ → K⁻π⁺π⁺, D\*⁺ → D⁺X, D\*\* →
D(\*)π, D_s\*\* → DK) against PDG, as a table, with a cached D-decay table shared with Part C
(`DECAY_TABLE_AND_PDG.md`, section 13).

## 4. Step B2: composition

*Context.* B2 describes what comb + hadB is made of in each region, in the model classes of B1, so that the
tuning knows which differences its parameters follow and which go into the transfer term u × D.

- **DONE** (decisions 2026-12-01, `DECISIONS_LOG.md`, B2.1-B2.9; rerun on the 16 re-exported tables
  2026-12-02). Results: `BBBAR_MODEL.md`, section 3. Headline: the B that makes the D is over 90 % hadronic
  everywhere; the B that makes the lepton is 61-67 % hadronic in CC-comb and the SR, 75 % semileptonic in
  WC-comb; WC-tight resembles WC-comb (D = 4.2 %), not the SR (D = 19.7 %).
- **Left** (PROPOSED, not decided; `BBBAR_MODEL.md`, section 10): a joint comb table (D-side × lepton-side
  class), p\*_ℓ and p\*_D per class, Σw² per mode for the errors of D; the run1 vs run2 SR r_SL difference
  (cause unknown). The class set of D is fixed at B6 with the model.

## 5. Step B3: fingerprints and diagnostics

*Context.* Before the tuning, data and MC differ in both control regions by more than the model parameters
can absorb within their priors (≈ 10 % of the yield at first order; `BBBAR_MODEL.md`, section 6.15) (window data/MC 0.83-0.86, mostly a shape in MissM2 and p_D_l; numbers:
`BBBAR_FIT.md`, section 11.4). B3 asks which generator weakness causes it. It only looks; it fits nothing.
Until B3 has an answer, no data-fit value is read as physics.

- **Method** (AGREED, design topic 4; `DECISIONS_LOG.md`, design topic 4): hypothesis → fingerprint →
  comparison. Reweight the MC events a hypothesis affects (selected by truth) by a trial amount, record how
  each histogram changes in each sample, and compare with the observed data/MC ratios.
- **Hypotheses:**
  - H1, PYTHIA multiplicity: too many, too soft particles → a trend in p\*_D and nROE, similar in CC and WC.
  - H2, double-charm rate (b → cc̄s): mainly a normalization, larger in CC than in WC.
  - H3, cascade leptons: a trend at low p\*_ℓ, mainly in CC; may be covered by H1.
- **Observables:** p\*_D and p\*_ℓ separately (their sum blurs H1 and H3), nROE, M²_miss.
- **Keep rule:** a parameter stays only if it improves the fit in both CC-comb and WC-comb, improves the
  cross-predictions and has a physically sensible value. What remains after the last useful parameter sets u.
- **Diagnostics script** (STATED request of the analyst 2026-12-04; design AGREED 2026-12-06,
  `DECISIONS_LOG.md`, B3-diag): `scripts/6_BBbkg_diagnostics.py` answers the questions directly from MC and
  control-region data, rather than by hand:
  - D_M window vs D_M sidebands;
  - two selection levels, no BDT cut and `lgb_comb` (each → BCS), plus a continuum-rich slice per channel
    (`continuum_prob > 0.5`, for the e/μ split of θ_qq);
  - per run (run1, run2) and lepton channel;
  - per truth component, and for comb + hadB per lepton origin (B, τ, charm hadron, charmonium, other);
  - variables p\*_D, p\*_ℓ, p_D_l, MissM2, nROE and the three BDT scores;
  - MC before the tuning only (PID × 0.25).
  Blinding: every event with a candidate passing `lgb_tight` (the SR in CC, WC-tight in WC) is removed, data and
  MC, at every selection that is not an existing control region; CC-comb and WC-comb are unchanged. Caveat: run1 e
  MC was partly used in the BDT training. Outputs: one CSV of 1D histograms, a summary (data/MC level and slope per
  variable) and a US Letter PDF. Written and tested here; the analyst runs it (Belle II rule: ntuples are not passed
  to agents) and commits only aggregated outputs. Facts it starts from (STATED 2026-12-04): offset and slope already there before
  `lgb_comb`; run1 ≈ run2.
- **First run (analyst 2026-12-06; `DECISIONS_LOG.md`, B3-run1).** Outputs `BBbkg_weights/bbbar_diagnostics_CC+WC_e+mu_run1+run2*`,
  PDF in `Notebooks/Plotting/plots/bbbar_diagnostics/`. Main facts: no BDT cut → sidebands agree (1.01), window
  0.93-0.98; with `lgb_comb` window 0.77-0.79, sidebands 0.91-0.93; the BDT scores are mis-modeled already for fake
  D (combinatorial_prob data/MC 1.07 → 0.83 in the no-cut sidebands); p\*_D carries most of the slope, also for fake
  D; nROE falls above ≈ 10 tracks; continuum slice 1.10 in e and μ alike; run2 2-7 % above run1. Reading: open;
  caution (user): the no-cut samples have a very different composition, so they serve as contrast, not as the
  measurement; a wrong continuum share alone can make the score ratios slope.
- **BDT-input check** (AGREED 2026-12-06, `DECISIONS_LOG.md`, B3-inputs; coded and tested, analyst run next):
  `python3 scripts/6_BBbkg_diagnostics.py --inputs`: the 17 BDT inputs plus p\*_D and nROE (user, 2026-12-06), fake D split into continuum and BB events,
  the no-cut events in slices of continuum_prob and combinatorial_prob, off-resonance data vs MC as reference, a
  ranking of the inputs by shape χ²/ndf (`BBbkg_weights/bbbar_diagnostics_<tag>_inputs_ranking.csv`).
- **BDT-input check, first run** (analyst 2026-12-06; `DECISIONS_LOG.md`, B3-inputs-run1). Composition explains
  part of the slopes, not most. Continuum: off-resonance data/MC 1.11-1.21, falling with combinatorial_prob; it moves
  the post-cut MC by ≤ 2 %, so it is not the cause. BB fake D: sideband data/MC 0.99 → 0.89-0.91 from low to high
  combinatorial_prob (the ≈ 9 % sideband loss). Window: the deficit sits at p\*_D < 1.2 GeV; fake D move from sideband
  to window within 2 %, so a low-p\*_D true-D BB background (comb + hadB, maybe sig+norm) is over-predicted by
  ≈ 25-50 %. nROE: BB tails too high in MC, continuum too low. Run2 3-5 % above run1 at the comb level. No τ-pair
  MC (left out on purpose, user: almost nothing after reconstruction); off-resonance MC is 4 × data luminosity
  (user, 2026-12-06). A single comb + hadB scale will not fit.
- **Grid check** (AGREED 2026-12-06, `DECISIONS_LOG.md`, B3-grid; coded and tested, analyst run next):
  `python3 scripts/6_BBbkg_diagnostics.py --grid`: 2D tables fakeD_prob × p\*_D, fakeD_prob × nROE and
  combinatorial_prob × p\*_D per MC group, per run, in the D_M window, sidebands and four sideband sub-ranges; per cell
  the sideband fake-D data/MC (R_fD) and the window estimates R_cb (comb + hadB) and R_trueD (all true D). Question:
  is the window deficit one low-p\*_D effect, or also a D-reconstruction effect in fakeD_prob?
- **Binning rule MERGE-20** (AGREED 2026-12-06, every diagnostic, now and later; `DECISIONS_LOG.md`, MERGE-20): bins
  are merged until the error of what is shown is ≤ 20 %, decided from the errors on the run sum, the CSV keeps the fine
  bins, what stays above 20 % is flagged. The committed B3 outputs were re-derived under it (`--from-csv`); the
  conclusions stand.
- **Grid check, first run** (analyst 2026-12-07; `DECISIONS_LOG.md`, B3-grid-run1). Fake D transfer from sidebands to
  window within 0-2 %. The comb + hadB deficit is a p\*_D shape: in WC, R_cb at fixed p\*_D does not depend on
  fakeD_prob or combinatorial_prob and rises from ≈ 0.1-0.15 below 0.3 GeV to ≈ 1.0 at 1.2-1.5 GeV and 1.3-1.5 above
  1.8 GeV, in e and μ alike, with and without `lgb_comb`. The size (7-10 × too many soft D in MC) is raised as
  abnormal. CC also needs a lower sig+norm or a different comb + hadB at mid p\*_D. nROE vs p\*_D not separated yet.
  run2 vs run1: normalization only.
- **Truth check** (AGREED 2026-12-07, `DECISIONS_LOG.md`, B3-truth; coded and tested, analyst run next):
  `python3 scripts/6_BBbkg_diagnostics.py --truth`: comb + hadB (and sig+norm, continuum) true D split by the D parent
  (B, D\*+, D\*\*, D_s\*\*, ψ(3770), other) in p\*_D, nROE, p\*_ℓ; mother / grandmother table of the window comb + hadB in
  p\*_D ranges; grid p\*_D × nROE (does R_cb depend on nROE at fixed p\*_D?).
- **Truth check, first run** (analyst 2026-12-07; `DECISIONS_LOG.md`, B3-truth-run1). No D parent carries the soft
  excess: comb + hadB is ≈ 75 % D directly from a B and ≈ 24 % D\*+ from a B at all p\*_D, D\*\* and ψ(3770) small.
  At fixed p\*_D, R_cb depends on nROE: it falls with nROE below 0.6 GeV (to ≈ 0 above nROE 10) and rises with nROE
  above 1.2 GeV. CC: sig+norm is 20-29 % of the window MC at 1.2-2.0 GeV, where CC data/MC lags WC.
- **B-decay-mode check** (AGREED 2026-12-07, `DECISIONS_LOG.md`, B3-modes; coded and tested, analyst run next):
  `python3 scripts/6_BBbkg_diagnostics.py --modes`: comb + hadB split by the decay of the ancestor B of the D
  (BBbar-model groups; multiplicity) in p\*_D, nROE, p\*_ℓ; leading final states per p\*_D × nROE cell with their
  enrichment against p\*_D 1.2-3 GeV. The deficit itself spans p\*_D 0-1.0 GeV, every 0.1 GeV bin known to ≤ 3 %.
- **B-decay-mode check, first run** (analyst 2026-12-07; `DECISIONS_LOG.md`, B3-modes-run1). Below p\*_D = 0.3 GeV
  ≈ 95 % of comb + hadB are PYTHIA decays and ≈ 75 % have ≥ 5 daughters; no final state carries more than 0.3 %.
  Class normalizations alone do not fit the p\*_D shape; the PYTHIA multiplicity slope a is the model's handle.
- **Slope a check** (2026-12-07; `DECISIONS_LOG.md`, B3-slope-a). The PYTHIA multiplicity slope a (with N1/N2 rates)
  cannot make the soft-D shape (fits end on their bounds, χ²/ndf 6-300): a factor ≈ 10 in p\*_D inside the PYTHIA
  decays, or a technical cause. Script 6 outputs slimmed (OUT-SLIM): derived tables only with `--summaries`.
- **Candidate check** (AGREED 2026-12-07, `DECISIONS_LOG.md`, B3-cands; coded and tested, analyst run next):
  `python3 scripts/6_BBbkg_diagnostics.py --cands`: candidates per event (data vs MC, vs p\*_D and nROE) and data/MC of
  all candidates before the BCS against the BCS candidate.
- **Candidate check, first run** (analyst 2026-12-07; `DECISIONS_LOG.md`, B3-cands-run1). Neither the BCS nor the
  candidate count makes the soft-D deficit: data/MC is the same before and after the BCS (double ratio 1.00), and
  data and MC have the same candidates per event (≤ 1 %). The deficit is in the event yield.
- **Offline-cut flow** (AGREED 2026-12-07, `DECISIONS_LOG.md`, B3-cutflow; coded and tested, analyst run next):
  `python3 scripts/6_BBbkg_diagnostics.py --cutflow`: read without the offline cut; per term the data and MC
  efficiency vs p\*_D and nROE (N-1), and the cut variables in p\*_D slices.
  First run stopped by the time limit; sped up 2026-12-08 (B3-speed: PID weight and MC labels once per chunk,
  PID tables and BDT model cached). Run 2026-12-08 (B3-cutflow-run1): the offline cut does not make the deficit
  (data/MC 0.24 without vs 0.22 with it, `lgb_comb` e WC, p\*_D < 0.1 GeV); only `roeDeltae < 1` adds ≈ 10-15 % in WC.
- **Daughter-track check** (AGREED 2026-12-08, `DECISIONS_LOG.md`, B3-tracks; coded and tested, analyst run next):
  `python3 scripts/6_BBbkg_diagnostics.py --tracks`: K and π momenta, angles and D vertex χ² at fixed p\*_D (MC
  reweighted in p\*_D); flat at 1 = physics, a dip near a reconstruction cut = tracking / PID / vertexing.
  Run 2026-12-08 (B3-tracks-run1): flat for the slowest D; the deficit is not a reconstruction effect. Raised: at
  every p\*_D the K spectrum is harder in data, the faster π softer and the D vertex χ² shape differs (few % on yields).
- **p\*_D correction** (AGREED 2026-12-08, B4-pD): D-side parameter on the PYTHIA classes in reconstructed `D_CMS_p`
  (A′).
- **Tuning target** (AGREED 2026-12-08, B4-target): 3D (p\*_D, p\*_ℓ, `B0_CMS_cos_angle_0_1`), coarse bins; MissM2 ×
  p_D_l as check. Open for the next processing: the angle as a BDT input (`NEXT_REPROCESSING.md`, 2026-12-08).
- **Target binning** (AGREED 2026-12-08, B4-binning): fixed edges shared by all regions and intervals (p\*_D 8, p\*_ℓ ≈ 6,
  cosθ\* 4).
- **p\*_D form** (AGREED 2026-12-08, B4-pD-form): 1 − A exp(−p\*_D / p₀), normalized; free bins as cross-check.
- **p\*_D normalization** (AGREED 2026-12-08, B4-pD-norm): generator level; truth job writes `pCMS` (local mdst sample
  only, never on the grid, user 2026-12-08); truth files rerun and committed by the analyst; spectra per cell in
  `Samples/dec/bbbar_model_norms.json`.
- **B4 coded** (2026-12-08, B4-code): `pd_A` (fitted), `pd_p0` (fixed 0.4 GeV by default) and `--fit-model
  kinematic-3d` with the fixed edges and the MissM2 × p_D_l check. Next: the analyst's first 3D run (edges confirmed
  on the printed counts), then the F3 free-bins cross-check.
- **First 3D run** (2026-12-09, B4-run1): valid, usable; soft-D deficit absorbed (p\*_D < 0.2 GeV data/MC 0.92-1.04
  after, 0.23-0.42 before); MissM2 × p_D_l check good; pd_A on its limit (0.999) with p₀ fixed → free p₀ next;
  a ≈ −1.5 and the e-channel continuum pulls (+5.7σ, +6.4σ) raised.
- **3D run, p₀ free** (2026-12-09, B4-run2): A = 1, p₀ → 54 ± 28 GeV, i.e. w ∝ p\*_D; deviance −169; a −1.49 →
  −0.96. The F2 form is at its boundary: next the free-bins check (F3).
- **Nominal p\*_D form** (2026-12-10, B4-mx-nominal, B4-mx-default): mx with a free is the default; bins − mx
  systematic coded (`<tag>_pdform_syst.csv`, `bbbar_model.pd_form_shift`, SR nuisance `bbbar_pd_form`); open: p\*_D
  parameters in the M5 propagation (5b).
- **Physics form run** (2026-12-10, B4-run4): mx −460 (+2 par.) vs power −438, bins −514 (+7); kt 0.80 ± 0.08,
  β 0.164 ± 0.013 GeV⁻²; a still needed (+34.7 without); mx and power both below the bins at 0.4-0.8 GeV; nominal
  form pending (user).
- **Physics p\*_D form** (2026-12-09, B4-pD-mx): p^kt exp(−β m_X²), m_X recoiling against the D (B at rest), coded
  as the nominal candidate (`--pd-form mx`); bins kept as reference and systematic; run by the analyst next.
- **Five p\*_D forms** (2026-12-09, B4-run3): all usable; bins −514 (+7 par.), power −438 (+2), exp-free −318, exp −150;
  the factor rises ×0.12 → ×4 over p\*_D and trades with a (−1.65 → −0.46), N1, N2; form choice pending (user).
- **p\*_D forms** (2026-12-09, B4-pD-bins, B4-pD-shapes): free bins and the power form p^k exp(−λp) coded; all forms
  in one run with a comparison table; the final form is chosen from that run (power the leading candidate).
- **Fit speed** (DONE 2026-12-08, S1-speed): exact speed-up (arrays once, slim columns, cache over Norm steps); ≈ 19× per
  evaluation on synthetic samples; first 3D run to be redone by the analyst.
- **p₀ fixed** (AGREED 2026-12-08, B4-p0): 0.4 GeV in the first 3D run, only A fitted; p₀ freed only if A is clearly
  non-zero, with a p₀ scan as cross-check.
- **nROE** (AGREED condition, I11): the ROE term may steer the model only after the origin of the nROE mismatch
  is known: off-resonance data show detector and beam-background effects; a Dℓν-rich region adds one generic B.
- **Tag-side variables** only if the check in normalization-rich regions matches the H1 fingerprint (design topic 7).

## 6. Step B4: Fisher model design (Use A)

*Context.* With the CC-comb cut fixed, the expected covariance of the fit tells which parameters the data can
determine. Tool and inputs: `BBBAR_FIT.md`, section 12 (AGREED, design topic 5).

- **Next** (plan 2026-12-04): Use A from the committed 5b Fisher matrix (`setups[0].fisher`, 22 × 22). No
  dedicated B4 script exists yet.
- **Questions B4 answers:** which parameters are free, constrained, merged or fixed (I4); the question list is in
  `BBBAR_MODEL.md`, section 10; the diagnostic in `BBBAR_FIT.md`, section 12.

## 7. Step B5: settings of the tuning

*Context.* The tuning code exists (M6: Minuit, joint CC-comb + WC-comb, joint e + μ, Barlow-Beeston-lite,
priors; defaults in `BBBAR_FIT.md`, "Fit setup at a glance"). B5 fixes the settings with the B4 result.

- To decide: fit model; which parameters free, constrained or fixed; the bin mask (≥ 1 raw MC event today, vs
  ≥ 10 or merged bins; Part A's rule merges low-count bins rather than dropping them).
- **Provisional settings in one file** (b5-settings, DONE 2026-12-12): `scripts/tools/bbbar_settings.json` (fit
  model kinematic-3d, p\*_D forms mx + bins, regions, channels, runs, nominal tag, `comb_cut`). Script 5 takes its
  defaults from it; `bbbar_io.region_cut` takes the CR cut from it (null = `lgb_comb`; a B7 cut reads CC-comb from
  the raw `B0_<ch>` trees), so 5a, 5, 5b and B8 follow; 5b refuses a tuning made at another cut.

## 8. Step B6: pre-tuning at the baseline CC-comb

*Context.* The model is chosen on data before the cut is optimized, because the cut target needs a model and
u, and the model needs data in a control region. The first fit of 2026-12-04 was a first B6-like fit with
default settings (answer to the analyst's question of 2026-12-04, recorded with M6.7; `DECISIONS_LOG.md`, M6.7).

- Fit models from simple to complex; cross-predictions CC-comb ↔ WC-comb and CC-comb ↔ its band; choose the
  simplest physical model that passes (section 13); u from the remaining non-closure; fix the class set of D.
- Needs C1 first (so B6 fits do not absorb a K_L effect) and a usable tuning.
- Reading of a fit (same answer, M6.7, 2026-12-04): a large data/MC difference is expected (it is why we tune); a fit that
  cannot reach a valid physical minimum is a code problem; one that converges only far outside the priors means
  the model misses something (→ B3).

## 9. Step B7: CC-comb cut optimization (Use B)

*Context.* With the model fixed, choose the CC-comb cut that predicts the SR comb + hadB yield best. Its
result replaces the combinatorial placeholder of Part A.

- **Target** (AGREED, user 2026-12-22; `DECISIONS_LOG.md`, b7-transfer, B7 target, design topic 5): minimize
  √((σ_B/B)² + (u × D)²), with σ_B/B the parameter block √(gᵀCg)/B_SR and the c block in quadrature. The linear sum is
  written too, as a cross-check. The first part is the expected SR uncertainty from the fit on MC (formula
  and inputs: `BBBAR_FIT.md`, section 12; the fit is the joint CC-comb + WC-comb one). The transfer term is
  σ_transfer = u × D(CC-comb, SR), D over all classes (AGREED, user 2026-12-22; set `all`, the one of the u of b6-dplus-run; until 2026-12-21
  this text said "the classes the chosen model does not float", but the V4 gap is N1 + r_SL, which are floated;
  b7-transfer; `BBBAR_MODEL.md`, section 3.3). u is calibrated at B6: a cross-prediction that misses by Δ gives u = Δ / D,
  with the same D definition, so its arbitrary parts cancel.
- **u** (AGREED, user 2026-12-22, b7-transfer; at the new cut 1.11, user 2026-12-23, b7-cut-run; 1.05 with the new PID tables, b8-pid2-v4; now 0.92 with the trimmed model, trim-run): one number for e and μ, for the scan 0.96 (V4, e + μ, CC → WC; its error ± 0.14 is
  not used in the choice of the cut: it scales every cut alike).
- **MC only** (AGREED): data enter only through the fakeD (D_M sidebands) and continuum (off-resonance)
  measurements at the candidate cut; CC-comb data are not looked at while the cut is chosen.
- **Statistics** (PROPOSED, I8): optimize on run2 MC scaled to 490/fb, with the template statistics of
  run1 + run2.
- **Cut directions** (PROPOSED, I6): `sig_prob <`, `fakeD_prob <`, `continuum_prob <`, `combinatorial_prob >`;
  optionally a lower bound on `sig_prob` for the band. Closer to the SR edge is more SR-like but more contaminated.
- **Open question:** the BDT probabilities sum to 1, so `combinatorial_prob > 0.5` forces `sig_prob < 0.5`; a
  band reaching the SR edge (0.52) needs a looser comb cut.
- **WC-comb** follows the B7 cut, with its own BCS (PROPOSED, I9).
- **Tool** (cutscan, DONE 2026-12-12, provisional): `python3 scripts/9_BBbkg_cut_scan.py --tuning <nominal JSON>
  --fakeD .. --continuum .. --comb ..` (module `scripts/tools/bbbar_cutscan.py`). MC only: the raw CC and WC trees,
  BDT once, PID once; per grid cut (CC-comb and WC-comb alike, I9) BCS, classification, the tuning objective with the
  nominal settings at the nominal tuned values (Asimov), automatic binning on MC, the SR objective, `propagate`:
  σ_B/B of the SR window comb + hadB yield, parameter block √(gᵀCg)/B and c block, per channel and together. Left
  out: new continuum priors (5a at the chosen cut), the I8 luminosity scaling. Outputs
  `BBbkg_weights/bbbar_cutscan_<tag>.csv`, `.json`.
- **All four BDT outputs** (cutscan-sig, DONE 2026-12-12): `--sig-max` / `--sig-min` add `sig_prob < S` /
  `sig_prob > s`, 'none' = no cut, so the scan decides whether a sig_prob cut helps (on the expected σ, MC only).
  Default SR veto `and not (lgb_tight)`: removes nothing for K ≥ 0.48, keeps SR candidates out of the CR for a
  looser comb cut or a band near the SR edge.
- **Transfer term in the tool** (b7-transfer, IMPLEMENTED 2026-12-21): per cut D(CC-comb at the cut, SR) with its MC
  error, u × D, and the target as a linear sum and in quadrature; `--u`, `--combine`. `--from-csv <scan CSVs>` ranks a
  finished scan again for another u or combination, without ntuples. First look from the committed tables: D falls
  from 7.1 to 5.5 % for `sig_prob` ≥ 0.1 (e 6.8 → 4.6, μ 8.4 → 8.1), so the scan of 2026-12-12 ("no sig_prob cut
  helps", σ_B/B only) has to be redone.
- **Scan result** (b7-scan-run, checked 2026-12-22): smallest target 5.31 % at `fakeD_prob` < 0.15, `continuum_prob` < 0.5,
  `combinatorial_prob` > 0.4, `sig_prob` > 0.05 with the SR veto (`lgb_comb` 7.00 %); all of the gain is in D, mostly
  in e.
- **The new cut** (AGREED, user 2026-12-22; b7-cut): this one, for CC-comb and WC-comb. It is `comb_cut` of
  `scripts/tools/bbbar_settings.json`, tag `kinematic-3d_CC+WC_run1+run2_nominal_b7_fdtilt`.
- **After the cut** (analyst, before any toys): (1) `5a_continuum_priors.py --regions CC-comb WC-comb` (the priors are
  stale otherwise); (2) the joint, the CC-only and the WC-only tuning; (3) V4 (script 13; its D is computed at the cut
  of the run). fakeD needs no separate step (free in the fit).
- **Result at the new cut** (b7-cut-run, checked 2026-12-23): the fits are valid and V4 fails in the same direction, with a larger gap. u
  (e + μ, CC → WC) is 1.11 ± 0.15 instead of 0.96 ± 0.14, so the target is 6.0 % (e 5.1, μ 8.8) instead of the 5.3 % of the scan, against 7.0 %
  (6.7 / 8.3) at `lgb_comb`. **The cut is kept, with u = 1.11** (AGREED, user 2026-12-23): transfer term 5.8 % of the SR comb + hadB. With the new PID tables u = 1.05 and 5.5 % (b8-pid2-v4, 2026-12-26), with the trimmed model **u = 0.92 and 4.8 %** (trim-run, 2026-12-26). The joint
  tuning is checked too (b7-joint-run). **B7 is done.**
- Superseded: the design-time "HESSE check with the trees' exact old chain" (I8 part); `common_cut` is dropped
  and the Fisher tool is checked by the Asimov closure instead (`BBBAR_FIT.md`, section 12).

## 10. Step B8: final tuning

*Context.* The model chosen at B6 is tuned again in the optimized CC-comb (with WC-comb); its weights and
covariance are the SR prior.

- **Tuning at the new cut** (b7-joint-run, checked 2026-12-23): `kinematic-3d_CC+WC_run1+run2_nominal_b7_fdtilt_mx` is valid; N1 0.755 ± 0.028, r_SL 1.113 ±
  0.011; V3 29 of 40 (31 at `lgb_comb`), new failures mostly in the CC-comb μ MissM2 shape. 5b and
  the SR templates are checked (b8-5b-sr-run): SR comb + hadB +1.4 % (win e), +1.0 % (win μ) against `lgb_comb`; uncertainty 1.64 / 2.24 % without
  the transfer term. V1 toys and V2 scans (b8-toys-scans-run): the SR yield pulls pass, r_bg fails through
  parameters at their limits, and the **V2 deviance fails in the CC-comb μ window**. Cause: a 6 % dip at p\*_ℓ 0.6-0.9 GeV in all μ terms, where the two muon ID
  efficiency tables differ by 9 % (mu-dip). The user regenerates the PID tables first
  (2026-12-23) with `scripts/1_create_PIDweights.py` (pid-tables); the MC then gets both lepton tables, two-photon at low and Bhabha / radiative μμ at
  higher lab momentum (pid-switch; switch at 1.5 GeV, the first and last cos θ bin from Bhabha / radiative μμ at every momentum). The new tables are checked (2026-12-24, pid-tables-run): the lowest momentum bins of the pion tables are merged (pid-pi-bins, made and checked 2026-12-24), and the run 2 two-photon tables are an open question to the
  framework's experts (asked by the user 2026-12-25). The tunings made before
  pid-switch are refused by the later scripts; the settings have the new tag `kinematic-3d_CC+WC_run1+run2_nominal_b7_pid2_fdtilt`.
- **Tuning with the new PID tables** (b8-pid2-run, checked 2026-12-25): `kinematic-3d_CC+WC_run1+run2_nominal_b7_pid2_fdtilt_mx` is valid; N1 0.762 ± 0.028, r_SL 1.088 ± 0.011; V3 30 of 40. The
  dip shrinks from 0.943 to 0.962 ± 0.008, and the CC-comb μ window deviance from 259 to 233 (at the V2 limit in the older toys). The test with the radiative μμ table would only change run 2, where there is no
  dip, so it is skipped (user 2026-12-25). 5b, toys, scans and
  templates of this tuning are checked (b8-pid2-chain): the V2 deviance passes in all terms (CC-comb μ window p = 0.04), the SR yield pulls pass, r_bg fails through ν_nonres and k_dds at their limits
  (0.16 % of the SR yield) and is accepted as a leftover (user 2026-12-25), so V1 and V2 pass. SR comb + hadB 15240 (win e), 6201 (win μ), uncertainty 1.64 / 2.26 % without u × D. V4 with the new tables
  (b8-pid2-v4, 2026-12-26) fails as before and gives **u = 1.05, transfer term 5.5 %**. V3: 10 of 40 terms fail, 7 of them known; the 3 CC-comb μ terms in MissM2 come from the same CC / WC tension and are accepted as leftovers (user 2026-12-26). **B8 is complete**.
- **Trim stage** (user 2026-12-26: before B9, since WC-tight is looked at only once): 7 of the 29 free parameters are fixed at their prior centers (k_d1, θ_fakeTracks e and μ, k_etapipi, θ, r_s, ν_nonres; user 2026-12-26),
  with the reasons for these and for the 22 that stay in the log (trim). Settings key `fix`, tag `..._b7_pid2_trim_fdtilt`. Rerun checked 2026-12-26 (trim-run): deviance +3.9, SR yield unchanged (15246 / 6198, uncertainty 1.61 / 2.26 % without u × D),
  the r_bg bias is gone, **u = 0.92, transfer term 4.8 %, target 5.1 %**. Accepted leftovers (user 2026-12-26): V2 CC-comb μ window p 0.005 (0.015 with 600 toys); one V1 pull +0.25; one V3 term p 0.0096.
  **The 22 parameters are final (user 2026-12-26, minimal):** the physics parameters and the continuum yields are minimal; one fake-D tilt for e and μ per region would be possible (22 → 20) but brings nothing for the SR. Only new PID tables would mean another round.
- If the model fails in the new CC-comb: one more iteration from B6 (design topic 6).
- Redo at the tuned point (`BBBAR_FIT.md`, section 15): linearization and truncation of M5, ν_nonres at its
  fitted value, parameter block from the data fit.

## 11. Step B9: WC-tight check

*Context.* WC-tight is the only comb-rich data sample in the SR's BDT region without signal. B2 showed it is
close to WC-comb and far from the SR (`BBBAR_MODEL.md`, section 3.5).

- Tests the extrapolation of the frozen model in the BDT (`lgb_comb` → `lgb_tight`) on wrong-charge events,
  not the SR composition itself. Looked at once, after B8, with pass criteria fixed beforehand (section 13).
- **Tool** (wctight-check, DONE 2026-12-12): `python3 scripts/8_BBbkg_wc_tight_check.py --tuning <nominal JSON>`;
  blind by default (WC-tight data not read). Outputs `BBbkg_weights/bbbar_wctight_<tag>_v5.json`, `_v5.csv`, `_v5_bins.csv` (limits, fake-D fit, tests), `_yields.csv`, `.json` (MC before and after the tuning by component, data of the
  opened intervals) and `Notebooks/Plotting/plots/bbbar_wctight/bbbar_wctight_<tag>.pdf`, `_v5.pdf`; <tag> gets `_sidebands` or `_window` in these stages.
- Template scope and normalizations: `BBBAR_MODEL.md`, section 1.3.
- **Pass / fail rule (v5-rule, AGREED and IMPLEMENTED 2026-12-26; `scripts/tools/bbbar_v5.py`).** Fake-D yield and slope from the WC-tight sidebands, the window a pure prediction; transfer term u × D(WC-comb, WC-tight) = 0.92 × 2.7 % = 2.5 %; σ_tot = 4.5 % (e), 4.4 % (μ) of comb + hadB;
  passed if the window yield is within 2 σ_tot in e and μ and MissM2 and p_D_l have p ≥ 0.01, with the agreed MissM2 tail uncertainty in the covariance.
- **Order:** (1) blind run, `--open none` (default): DONE, checked 2026-12-26 (v5-blind-run); allowed window yields 28297 to 30354 (e), 17068 to 18267 (μ), final after step 2. (2) `--open sidebands` (go-ahead of the user 2026-12-26): DONE, checked 2026-12-26 (v5-sidebands-run); **final allowed window yields 28995 to 31056 (e), 16938 to 18135 (μ)**; fake-D yield 1.116 / 1.056, slope 0. (3) `--open window`: the verdict, once (go-ahead of the user 2026-12-26): **DONE, PASSED (v5-window-run)**: 30209 events for 30025 predicted (e, +0.36 σ), 17616 for 17537 (μ, +0.27 σ); MissM2 and p_D_l p = 0.31 to 0.62.
- **Added before the window is opened (v5-sidebands-run, AGREED and IMPLEMENTED 2026-12-26):** one fake-D shape uncertainty, measured in the sidebands, in the MissM2 and p_D_l tests; the yield test is unchanged.

## 12. Step B10: hand-over to the SR

*Context.* B10 puts the Part B result into the SR fit and closes the loop with Part A. Its to-do list is
collected here; fit-side details are in `BBBAR_FIT.md`, section 15.

**State 2026-12-26 (b10-start, user): started while B9 waited for the PID answer (in since 2026-12-26, pid-answer; the user gave the go-ahead for the WC-tight sidebands the same day).** The numbers refer to the list below.
- **Settled:** the SR templates of comb + hadB exist (script 7: tuned nominal, 53 NPs with the p\*_D form, a yield remainder per term), on the automatic binning with overflow folded (template-binning); the SR keeps PID weights (item 2); the MissM2 tail NP and its size (item 10); selection chain
  `lgb_tight` → BCS.
- **To decide, in this order:** (a) how the transfer term u × D = 4.8 % enters: DONE, one NP with a shape (b10-transfer, script 7); (b) form of the MissM2 tail NP (item 10): DONE, two NPs, low and high tail (b10-tails, script 7); run of script 7 checked, then the transfer term changed to its measured shape plus a flat yield NP (b10-templates-run), rerun checked, fine; (c) how many of the 57 NPs to keep: DONE, 16, now 18 without the D\* veto region (b10-nps, `select_nps`); (d) which weights the other SR templates get (item 3): DONE, decay rates on the decay templates, tuned weights on fakeL and fakeD, switchable (b10-weights), rerun checked; size uncertainty of D\*\*ℓν + gap (item 7): DONE, three parameters (b10-dss-size, `dss_modifiers`);
  (e) whether the comb part of B⁰ → D⁻τν follows R(D⁺) (item 4): DONE, yes, and the same in hadB, fakeL and fakeD (b10-comb-signal, coded in script 7); R(D\*) from the D\* veto region, which leaves the SR (item 11): templates coded (b10-dstveto), run of script 7 checked; the final fit takes both regions together, before it the D\* veto region is fitted alone for the working group: AGREED (b10-joint-fit); (f) the fit script for e + μ, Asimov only: CODED and tested (b10-fit-script, `scripts/15_RD_fit.py`), R(D⁺) and R(D\*) are free parameters; first run checked 2026-12-27 (b10-fit-run); the shape of the fake D comes from the sidebands, one free factor per bin: AGREED and CODED 2026-12-27 (b10-fakeD-shape), rerun checked 2026-12-28; uncertainty of its ratio window / sidebands: four slopes with a prior of ± 10 %, AGREED and CODED 2026-12-28 (b10-fakeD-ratio), rerun checked 2026-12-28, fine. **B10 pauses here until the new ntuples (user 2026-12-28, b10-pause), the three cross-checks of the fit included.**
- **Later, other input needed:** form-factor and lineshape weights (items 5, 6), re-check of the SR optimum after the full Asimov fit (item 9).

1. Replace Part A's combinatorial placeholder; its `applies_to` must cover hadB too (Part A, A-3). Whether
   the control regions then enter the SR tuning: reconsider, most likely not (STATED 2026-12-01).
2. SR templates, NPs (one normsys per eigenvector; named NPs f₊₋/f₀₀, D BFs, B⁰/B⁺ D(\*)ℓν), tuned and PID
   weights, pyhf normsys convention: `BBBAR_FIT.md`, section 15 (B10 row). Whether the SR keeps PID weights:
   STATED 2026-12-03 yes, to revisit.
3. Weights on the other SR templates: DONE (b10-weights): c on the decay templates, the tuned weights on fakeL and fakeD, switchable.
4. `bkg_model_only`: DONE (b10-comb-signal): the B → Dτν part of comb, hadB, fakeL and fakeD follows the fitted R(D⁺), the B → D\*τν part R(D\*).
5. Before it: the gap mode signal MC of the working group (gap-mc; samples, run steps, plan: `GAP_MC.md`), which replaces the phase-space gap
   template. Global semileptonic weights (AGREED, point 4.8; `BBBAR_MODEL.md`, section 6.14): HAMMER form factors and
   MCAmbulance lineshapes on the signal and own-B templates and the same weights in CC-comb and WC-comb; on
   every semileptonic decay of the other B with the truth variables of the full reprocessing (`NEXT_REPROCESSING.md`, section 2). Carry the PDG c
   and the D₁ correction into the SR templates. HAMMER 1.4.1 is in the basf2 externals but has no basf2 module
   (offline reweighting); not installed here.
6. MCAmbulance uses release-09 masses and widths: its D₁′ℓν weights are 0.960 (e, μ) / 0.981 (τ) of the
   right ones. Renormalize, or set the release-08 values (`m_nom`, `g_nom`); optional question to the developer.
7. Workspace: D\*\*ℓν and the gap: DONE, three parameters (b10-dss-size); FF eigen-NPs as histosys;
   BBbar eigen-NPs.
8. SR fit notebook (STATED 2026-12-03): `Notebooks/3_fitting_cabinetry_2d_SR.ipynb` is a preliminary reference,
   not a template (Asimov only, most systematics missing; `query(lgb_tight)` without BCS, while the chain is
   `lgb_tight` → BCS, without the D\* veto region since 2026-12-26 (b10-dstveto); no PID or π⁰ weights; D\*\*ℓν broad × 1.435, gap × 0; e and μ exclude
   different templates; low-count bins dropped). π⁰ weights exist only for the D\* veto region.
9. Re-check the SR optimum (Part A, A-5). Cross-check of the SR fit without p\*_ℓ < 0.4 GeV: electrons there are above the model in WC-tight, by 29 % at 0.2-0.3 GeV and 9 % at 0.3-0.4 GeV (v5-window-run).
10. MissM2 tail-width nuisance for the BB background (AGREED 2026-12-19, v3-wce-accept; from the V3 WC-comb window e
   MissM2 failure, v3-wce-run): the data's MissM2 tails are wider than the tuned model, about +5 % below −3.8 GeV²
   (mostly BB combinatorial) and +8 % in the top bins above 7.7 GeV² (mostly fake D). One shape nuisance (histosys) on the
   SR comb + hadB templates that widens or narrows the MissM2 tails with the peak fixed; size from that term (±5 % low tail,
   ±8 % high tail at 1 σ); form (one shared or separate low and high tails, per channel or shared) to settle at B10.
11. R(D\*) from the D\* veto region (b10-dstveto, user 2026-12-26): 0.135 < ΔM < 0.145 GeV leaves the SR and becomes a region of its own (script 7: terms `DstVeto_win_e`, `DstVeto_win_mu`). Run of script 7: 52 % of D\*τν and D\*ℓν, 22 % of the fake D and 12 % of the signal leave the SR. The region is fitted alone first (required by the working group), then together with the SR (b10-joint-fit). Open: script 9 again once the SR definition is final (transfer term); the user's go-ahead before the data are used.

## 13. Validation ladder (design topic 7)

*Context.* How we decide that a model is good enough (AGREED; `DECISIONS_LOG.md`, design topic 7).

- **Cross-predictions:** fit one sample, predict the other: CC-comb ↔ WC-comb (B6), CC-comb ↔ its band (B6);
  the final check is WC-tight (B9). The cross-predictions need single-region fits (`--regions`, a B5 setting);
  the joint CC-comb + WC-comb fit is the default (M6.3) and is used for the final model.
- **Choice:** the simplest physical model that passes; the remaining non-closure sets u = Δ / D.
- **Ladder V1-V5** with pass criteria fixed before looking (AGREED 2026-12-13, ladder; `DECISIONS_LOG.md`, ladder).
  In order; the simplest physical model that passes all five is used.

  | Rung | Tests | Sample | Pass criteria |
  |---|---|---|---|
  | V1 technical closure | the fit returns what it should | MC only | Asimov closure (each parameter within 0.05 σ, HESSE / expected within 5 %); 200 toys at the tuned point: every parameter mean pull within ±0.2 and pull width 0.85-1.15 (a parameter at or near a limit is reported, not judged, and the SR comb + hadB yield pulls are judged instead, v1-limit-rule 2026-12-17; a parameter biased only through one at a limit (each parameter at a limit tried on its own, v1-limit-each, with the 2σ group difference Bonferroni-corrected for their number, v1-limit-bonf 2026-12-19), and leftovers the user accepted for a tuning, are reported, not judged, v1-leftovers 2026-12-18); 5b validation SR miss ≤ 5 % |
  | V2 fit quality in the fitted variables | the model describes the data it was fitted to | CR data | deviance per term inside the toy distribution (p ≥ 0.01); profile scans with one minimum, near-parabolic within ±1 σ (thresholds AGREED 2026-12-13, scans: no point 0.01 below the minimum, Δ never falls by > 0.01 outward, Δ = 1 crossings within 1 ± 0.2 of HESSE); a parameter at a limit failing only the width is reported, not judged (scan-limit-rule, 2026-12-19) |
  | V3 variables not in the fit | shapes the fit never saw, the SR fit variables included | CR data | after the tuning the MissM2, p_D_l, nROE and D_M projections agree within stat + BBbar uncertainty (p ≥ 0.01) and are no worse than before within √(2 ndf) (v3-tolerance 2026-12-17); documented V3 leftovers: nROE (known B3 mismatch, I11) the WC-comb window e MissM2 tails, covered by a MissM2 tail-width nuisance at B10 (v3-wce-accept 2026-12-19), and the 2D WC-comb sideband e term (one-bin spike, v3-wcsb2d-accept 2026-12-19); V3 monitor IMPLEMENTED 2026-12-17, v3-monitor (every term by itself, also MissM2 × p_D_l; at the end of every tuning and `scripts/12_BBbkg_v3_projections.py`; `BBBAR_FIT.md`, section 6.3) |
  | V4 cross-predictions | the tuning carries over to another sample | CR data | fit CC-comb alone, predict WC-comb, and the reverse; the mismatch Δ sets u = Δ / D; fail if \|Δ\| > 2 × the propagated BBbar uncertainty; IMPLEMENTED 2026-12-19, v4-xpred: shared parameters (BBbar model, fakeTracks) at the source tuning, the target's own nuisances (fake-D norm and tilt, continuum) refitted on the target window + sidebands, Δ over the predicted comb + hadB of the target D_M window, σ_Δ = source covariance with the refit + data and MC statistics + the nuisance priors, judged per channel; tilt nominal FAILS, v4-run 2026-12-19; split and per-bin rerun checked 2026-12-20, v4-split-run: N1 + r_SL carry it (exact +0.24 / +0.27 and −0.20 / −0.25 of comb + hadB), partly offset by a, N2, k_dds; the gap sits at mid p\*_D 0.4-1.7 GeV and higher p\*_ℓ, where the cross comb + hadB is 21-25 % below the own one in WC; fdwin study IMPLEMENTED 2026-12-20, fdwin: a free fake-D window / sideband factor per region (`--fakeD-win`); run checked 2026-12-20, v4-fdwin-run: single-region N1 / r_SL unchanged (4.2σ / 4.4σ), CC → WC passes only through the WC window factor 0.86 → 1.31, WC → CC still fails (−4.1σ / −4.6σ), window shapes still far off: fake-D window ratio ruled out, the tension is in comb + hadB; pair-truth check IMPLEMENTED 2026-12-20, b6-pairs (`scripts/14_BBbkg_pair_truth.py`): comb + hadB split by B pair (mixed / unmixed / B⁺B⁻), D vertex and lepton origin, with first-order fingerprints and the δ each hypothesis needs to close the gap; run checked 2026-12-21, b6-pairs-run: upper-vertex D fits the gap shape best (−42 to −59 %), mixing excluded, MC upper-vertex D⁺ X above PDG; the user chose a new parameter, k_pv (b6-dplus AGREED 2026-12-21), coded behind `--pv-up` (b6-dplus-code IMPLEMENTED 2026-12-21; expected about 18 % of the gap at first order); with a one-off free upper-vertex D⁺ factor k_dpup behind `--dplus-up` (b6-dplus-diag AGREED and IMPLEMENTED 2026-12-21, user); rerun checked 2026-12-21, b6-dplus-run: k_pv leaves V4 failing (CC → WC +15 %, WC → CC −12 / −19 %), k_dpup CC-only +0.45 ± 0.16 (the wrong way), CC → WC worse: upper-vertex D⁺ ruled out; **V4 FAILED, its non-closure carried as u × D** (user 2026-12-21; u ≈ 0.8-1.0 e, 1.1-1.5 μ; exact u at B7) (`scripts/13_BBbkg_cross_prediction.py`; `BBBAR_FIT.md`, section 6.4) |
  | V5 WC-tight (B9) | the tuning carries over to the SR BDT region | WC-tight data, unblinded at B9 only | frozen tuning + u: window yield within 2 σ_tot; MissM2 and p_D_l projections p ≥ 0.01; exact rule: section 11 and `BBBAR_FIT.md`, section 6.6; a failure goes back to B6 |

  The model closure checks of `BBBAR_MODEL.md`, section 9, stay reported, not rungs.
- **Model closure checks** carried to this topic (S042.609, Λ_cΛ̄_cK, D_sD_sK, D(\*)πℓν nodes, per-flavor ε):
  `BBBAR_MODEL.md`, section 9. The M5 propagation assumes the model describes the shapes, which this ladder must test.
- nROE and tag-side conditions: section 5.

## 14. Order of work and next actions

*Context.* The plan of 2026-12-04 (AGREED, each point with the user's agreement; `DECISIONS_LOG.md`, M6-plan2; `BBBAR_FIT.md`, section 11.5).

0. **Skeleton first** (AGREED 2026-12-10, SKELETON): the chain tuning → propagation → SR templates end to end with
   provisional settings; checks (toys, scans, cross-predictions, ladder, WC-tight pass/fail) deferred.
   Skeleton steps: (1) 5b follows the nominal tuning (DONE 2026-12-10, 5b-align; run checked 2026-12-11,
   5b-run-mx); (2) SR template export (DONE 2026-12-11, sr-templates; run 2026-12-11); (3) WC-tight plots (DONE
   2026-12-12, wctight-check, blind); (4) B7 cut-scan tool (DONE 2026-12-12, cutscan; all four BDT outputs, cutscan-sig); (5) provisional B5
   settings in one place (DONE 2026-12-12, b5-settings: `scripts/tools/bbbar_settings.json`). Runs of 8 and 9
   checked 2026-12-12 (cutscan-run): no sig_prob cut helps; a looser comb cut gains 0.05 points only, without u × D;
   kept lgb_comb, no sig_prob cut (AGREED 2026-12-12). **Skeleton complete**; next: the deferred checks.
   Deferred checks, order proposed 2026-12-12: (1) 5b at the tuned values (DONE 2026-12-12, 5b-relin; run checked
   2026-12-13, 5b-relin-run; validation with the prior recentred at θ₀; SR templates on the 5b automatic SR binning,
   template-binning); (2) validation ladder V1-V5 written down (AGREED 2026-12-13, ladder, section 13); (3) toys of the nominal tuning (tool DONE 2026-12-13, v1-toys: `scripts/10_BBbkg_toys.py`; on LSF in one command with `scripts/10b_BBbkg_toys_b2luigi.py`, v1-toys-b2luigi; first probe killed at 4 GB, toy-mem; samples loaded once by a prepare job and read by the light toy and scan jobs, samples-cache IMPLEMENTED 2026-12-14; probe run 2026-12-14, probe-1214: 19.4 GB to load, 0.7 GB per toy job, 663 s per toy; the toys now fluctuate the templates, toy-fluct IMPLEMENTED 2026-12-14; 200 toys run 2026-12-15, toys-scans-1216: V1 fails on biased pull means, cause found in the tuning's deviance, bb-bias FOUND 2026-12-15; fixed by the quasi-likelihood estimator, bb-bias-fix IMPLEMENTED 2026-12-16: synthetic toys unbiased; reruns checked 2026-12-16, qlfix-run-1216: V1 fails 8 of 25 (was 22), mostly via nu_nonres at its bound in the toys, scans all pass, V2 sideband terms still fail; toys' prior at a hard bound from the inside, nu-bound IMPLEMENTED 2026-12-16, toys to rerun; log-normal prior tilted in ln x in the toys, lognormal-tilt IMPLEMENTED 2026-12-16 (synthetic toys: no time-outs; suites 94 passed); toys rerun and checked 2026-12-17, toys-1217: V1 20 of 25 pass, nu_nonres barely constrained (spread 0.90, not HESSE 0.153) and r_bg's bias only from toys with nu_nonres below 1, small norm_fakeD and k_etapipi / s_gap left-overs, V2 sideband terms unchanged; MC template statistics bias, mc-template-bias, to study; nu_nonres NP in 5b, nu-np IMPLEMENTED 2026-12-17, and V1 judged on the SR yields with limits reported, v1-limit-rule IMPLEMENTED 2026-12-17; 5b run and V1 merge checked 2026-12-18, nu-run-1218: nu_nonres NP σ 0.83, ≤ 0.06 % of the SR yields, SR yield pulls pass in all 4 SR terms, V1 still fails r_bg (via nu_nonres) and norm_fakeD_WC-comb_mu; r_bg reported as biased only through nu_nonres, norm_fakeD_WC-comb_mu accepted as a leftover, v1-leftovers AGREED and IMPLEMENTED 2026-12-18, at-limit mean also within 2 × its error, v1-limit-err, and 2σ away from the other toys, v1-limit-diff 2026-12-18: **V1 PASSED**; WC-comb sideband study (V2): diagnosed 2026-12-18, wcsb-diag (fake D has no p\*_D freedom; theta_qq e absorbs it), option A checked, fixqq-run-1218, fake-D p\*_D tilt IMPLEMENTED 2026-12-18, wcsb-tilt; first run checked 2026-12-18, tilt-run-1218: both WC sidebands within the toys, theta_qq WC e 4.1σ → 2.1σ, WC e window slightly worse, V3 31 of 40; tilt nominal, tilt-nominal AGREED 2026-12-18; chain checked 2026-12-19, tilt-chain-1219: 5b, 7 fine, scans pass with k_etapipi reported at its limit (scan-limit-rule 2026-12-19), toys running; every b2luigi script now runs ≥ 100 jobs of < 1 h on queue s, batch-jobs 2026-12-19; toys checked 2026-12-19, toys-tilt-1219: V2 deviance passes in all 8 terms, SR yield pulls pass, V1 failed on r_bg only (biased through nu_nonres; the at-limit rule needed nu_nonres and k_etapipi both at their limit, 43 toys); each parameter at a limit now tried on its own, v1-limit-each, Bonferroni-corrected, v1-limit-bonf 2026-12-19: r_bg via nu_nonres, **V1 PASSED** on the tilt nominal; V3 WC window e MissM2 diagnosis started 2026-12-19, v3-wce-diag: tails a little wider in data, window total −1.2 %; per-bin and per-component V3 output IMPLEMENTED 2026-12-19, v3-bins; rerun checked 2026-12-19, v3-wce-run: a shape effect in the MissM2 tails (data 5 % above in the low tail, mostly BB combinatorial; 8 % in the top bins, mostly fake D), present without the tilt and made worse by it; verified; accepted as a documented V3 leftover with a MissM2 tail-width nuisance at B10, v3-wce-accept 2026-12-19; 2D WC-comb sideband e checked 2026-12-19, v3-wcsb2d: one-bin spike (32 vs 9.3) on a fake-D template dip plus the same tails; accepted as a known V3 failure, v3-wcsb2d-accept 2026-12-19: V3 review of the tilt nominal complete, 31 of 40 pass, the 9 failures documented; V4 cross-predictions IMPLEMENTED 2026-12-19, v4-xpred: two single-region tunings and `scripts/13_BBbkg_cross_prediction.py`; run checked 2026-12-19, v4-run: **V4 FAILS** in all four rows, CC → WC +16 %, WC → CC −13 to −21 % of comb + hadB at 4.8-7.0σ, the single-region tunings differ in N1 and r_SL; diagnosis first, per-parameter split and per-bin output IMPLEMENTED 2026-12-19, v4-split; rerun checked 2026-12-20, v4-split-run: the gap is N1 + r_SL, at mid p\*_D and higher p\*_ℓ; free fake-D window / sideband factor per region IMPLEMENTED 2026-12-20 as a study, fdwin; run checked 2026-12-20, v4-fdwin-run: does not close the gap; missing-physics check b6-pairs IMPLEMENTED 2026-12-20; run checked 2026-12-21, b6-pairs-run: too much upper-vertex D⁺ is the leading candidate; new parameter k_pv, b6-dplus AGREED 2026-12-21, coded behind `--pv-up`, b6-dplus-code IMPLEMENTED 2026-12-21, with a free upper-vertex D⁺ diagnostic k_dpup behind `--dplus-up`, b6-dplus-diag IMPLEMENTED 2026-12-21; rerun checked 2026-12-21, b6-dplus-run: upper-vertex D⁺ ruled out, V4 still fails; the user chose to carry the V4 gap as u × D and keep the nominal model, next B7); (4) profile scans of θ and the
   gap nuisances (tool IMPLEMENTED 2026-12-13 for every free parameter, scans: `scripts/11_BBbkg_profile_scans.py`, b2luigi; V2 thresholds AGREED 2026-12-13; run 2026-12-15: all pass except k_etapipi at its limit, toys-scans-1216); 5b and the cut scan now build the tuning's exact objective (DONE 2026-12-13, tuning-objective; reruns of 5b, 7, 8, 9 checked 2026-12-14, rerun-1214: as expected, 5b validation passes); V3 monitor IMPLEMENTED 2026-12-17, v3-monitor (`scripts/12_BBbkg_v3_projections.py`, and at the end of every tuning; the SR fit variables watched on every tuning; tolerance √(2 ndf) and nu_nonres σ 0.90, v3-tolerance 2026-12-17; first run checked 2026-12-18, v3-run-1218: 31 of 40 pass, MissM2 and D_M all pass, nROE fails (known B3 mismatch, I11), WC-comb sidebands as in V2); (5) cross-predictions (u); (6) WC-tight pass/fail criteria before B9.
   Cleanup 2026-12-13 (CLEAN-2): 56 old scripts, notebooks and duplicate outputs removed; script 11 replaces nothing; the five borderline items KEPT (user 2026-12-13). Slope and p*_D power / mx normalizations in log space (DONE 2026-12-13, slope-norm: no NaN weights for extreme parameters in toys and scans).
1. **Analyst's rerun** of `python3 scripts/5_BBbkg_tuning.py`: DONE 2026-12-05, checked 2026-12-06 (usable;
   `BBBAR_FIT.md`, section 11.6).
2. In parallel: **B3** with the diagnostics script (designed 2026-12-06; coded and tested here, then run by the
   analyst: `python3 scripts/6_BBbkg_diagnostics.py`, coded and tested 2026-12-06; `--inputs` run and checked 2026-12-06; `--grid` run and checked 2026-12-07; `--truth` next); profile scans of θ and the gap nuisances (proposed); **B4** Use A from the 5b Fisher matrix; **C1**
   after confirming that `nMC_K_L` is in the ntuples.
3. After a usable tuning: piece 5 decision and the notebook switch to `tuned_weights` (section 15).
4. Then B5 and B6; B7 → B8 → B9 → B10 as in the big-picture table.

Independent of this list: Part A leftovers (sculpting check, PID weights regeneration).

## 15. Open issues and items carried forward

Model-level open items: `BBBAR_MODEL.md`, section 10; fit-level: `BBBAR_FIT.md`, section 15; decay-table:
`DECAY_TABLE_AND_PDG.md`, section 13. Plan-level items:

Items already in a step section (rerun, B3 script, B4 Use A, B7 I6/I8/I9 and the band, bin mask, D-chain BF
check, B10 list) are kept there; this table lists only those with no step-section home.

| Item | Status | Step |
|---|---|---|
| C1: confirm `nMC_K_L` (used by `utilities.analysis_variables`, but only in commented-out lines of `Recon_scripts/2_Reconstruction.py`) | DONE 2026-12-26: it is in the present ntuples | C1 |
| Piece 5: AGREED: separate modules, merged into or re-exported from `utilities.py` at the end of B1 (`decay_table.py` and `pdg_match.py` included). Final form: keep the modules and re-export, remove the deprecated functions (`BBBAR_MODEL.md`, section 8), decide about `Old_scripts/` | final form PROPOSED, decision after a usable tuning | B1 |
| Notebooks to `tuned_weights` (`6_Plot_BBbkg_{e,mu}_{run1,run2}`, `5_Plot_WC_e_run1`, `3_Plot_norm_e_run1` still plot the old `BB_weight`) | after a usable tuning | B1 |
| Validation ladder V1-V5 | AGREED 2026-12-13 (section 13) | before B6 |
| B7 target: σ_B/B and u × D combined linearly or in quadrature (section 9) | AGREED 2026-12-22: in quadrature (b7-transfer) | B7 |
| u from V4 (b6-dplus-run decision, 2026-12-21): per channel or e + μ, CC → WC, WC → CC, the larger or the mean, and its error | AGREED 2026-12-22: one number for e and μ, 0.96 (e + μ, CC → WC; b7-transfer); at the new cut 1.11 (2026-12-23, b7-cut-run) | B7 |
| `ANALYSIS_CONTEXT.md` (and the August slides) still define the old BDT sideband (`combinatorial_prob>0.6, ...`) | to update | – |
| File layout of the design (I12): notebook 8 (MC only, writes the CC-comb definition), the tuning script, a validation notebook 9 | AGREED in principle; notebooks 8 and 9 do not exist; the model lives in `scripts/tools/` (piece 5) | B5-B9 |

## 16. Connections to Parts A and C

- **Part A** (`PART_A_SR_CUT.md`): defines the SR cut `lgb_tight`; uses no BBbar background control region
  (STATED 2026-12-01). Part B's result replaces its combinatorial placeholder at B10 (A-3) and B10 re-checks
  its optimum (A-5). Part B reuses Part A tools: the automatic binning rule, the off-resonance method of the
  continuum priors; its low-count merge rule is a B5 option (section 7). The old fakeD factors 0.87 / 1.0 are obsolete; fakeD is a free
  normalization in the new tuning.
- **Part C** (`PART_C_KL.md`): K_L is a global effect, not a parameter of the BBbar model (design topic 1;
  `BBBAR_MODEL.md`, section 1.4). C1 runs before B6; a C3 correction is a fixed input of B6, B8 and the SR fit.
  A C3 correction also means redoing the D_M-sideband and off-resonance inputs (5a continuum priors; Part A,
  A-6); C2 runs only if C1 says K_L matters. Carried to Part C: the inclusive D-decay composition (also relevant for H3), the cached D-decay table, the
  `nMC_K_L` check.
- **New ntuple variables** for Part B (signed ancestor-B PDG, daughter count and slots, truth of both B for
  HAMMER and MCAmbulance): `NEXT_REPROCESSING.md`.

## 17. Files

Current files by step; full lists, content and tests: `DECAY_TABLE_AND_PDG.md`, section 11; `BBBAR_MODEL.md`,
section 8; `BBBAR_FIT.md`, sections 13-14.

| Step | Files | Details |
|---|---|---|
| B1 pieces 1-2 | `scripts/tools/decay_table.py`, `pdg_match.py`, `pdg_review_cases.py`; `Samples/dec/DECAY_BELLE2_rel08.DEC`, `evt_rel08.pdl`, `pdg_bf_B_2026.json`, `pdg_exceptions.json`; `csv_output/b_mode_pdg_table.csv` (+ nodes, isospin, review) | `DECAY_TABLE_AND_PDG.md`, section 11 |
| B1 M1-M3, B2 | `scripts/tools/bbbar_model.py`, `plot_bbbar_composition_pies.py`; `Samples/dec/bbbar_model_norms.json`, `bbbar_gap_shape_maps.json`; `scripts/mc_truth/*.py`; `Samples/mc_truth/truth_{mixed,charged}.root`; `csv_output/bbbar_modes_*.csv` (16), `bbbar_composition_*.csv`; `Notebooks/Plotting/plots/bbbar_composition/` | `BBBAR_MODEL.md`, section 8 |
| B1 M4-M6, B4, B5-B8 | `scripts/tools/bbbar_toys.py`, `bbbar_fit.py`, `bbbar_io.py`; drivers `scripts/5_BBbkg_tuning.py`, `5a_continuum_priors.py`, `5b_BBbkg_c_propagation.py`; `Samples/dec/c_common_sources.json`; `csv_output/b_mode_c_sources.csv`, `b_mode_c_source_list.csv`; `Notebooks/Plotting/plots/bbbar_tuning/` (tuning PDF); `BBbkg_weights/` (tuning JSON of the failed first run, to be replaced; c-NP JSON; continuum priors) | `BBBAR_FIT.md`, sections 13-14 |
| tests | `scripts/tests/test_bbbar_{model,toys,fit,tuning}.py`, `test_pdg_match.py`, `test_decay_table.py` (16 / 8 / 9 / 7 / 38 / 15 tests, all pass 2026-12-05) | reference files above |
| B3 | `scripts/6_BBbkg_diagnostics.py` (coded and tested 2026-12-06, `scripts/tests/test_bbbar_diagnostics.py`; to be run by the analyst); outputs `BBbkg_weights/bbbar_diagnostics_<tag>*`, `Notebooks/Plotting/plots/bbbar_diagnostics/` | section 5 |
| shared, old | `scripts/tools/utilities.py` (shared library; deprecated reweighting functions until piece 5); `Old_scripts/5_BBbkg_weights_optuna_minuit.py` (old tuning, the only place with `common_cut`); old `BBbkg_weights/best_bbbar_weights_*.json` (6, deleted 2026-12-08, OUT-CLEAN) | `BBBAR_MODEL.md`, sections 1.2, 8 |
| notebooks | `Notebooks/Plotting/6_Plot_BBbkg_*` (CC-comb export), `5_Plot_WC_*` (WC exports), `Notebooks/3_fitting_cabinetry_2d_SR.ipynb` (SR fit, B10) | sections 12, 15 |

Documents of Part B: this plan; `BBBAR_MODEL.md`, `DECAY_TABLE_AND_PDG.md`, `BBBAR_FIT.md` (reference);
`DECISIONS_LOG.md` (dated record); `NEXT_SESSION.md` (where to start a session; working rules);
`NEXT_REPROCESSING.md`, `DECAY_FILE_ISSUES_FOR_BELLE2.md`, `SLME_NONRESONANT_DPILNU_NOTE.md`, `REFERENCES.md`.
