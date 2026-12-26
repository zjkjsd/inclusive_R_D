# Variables to add at the next ntuple reprocessing

*Naming: parts, steps, pieces, regions and point ids as in `docs/README.md` (documentation reorganized 2026-12-05).*

**Read this before submitting the next reconstruction** (the move to `light-2607-kasei`, or any
earlier rerun of `Recon_scripts/2_Reconstruction.py`). Reprocessing is the expensive step, so all
new variables go in together. Add to this list whenever an analysis step finds a missing variable.

The same list is flagged in `Recon_scripts/2_Reconstruction.py`, next to the `Ancestor_info`
block, so it is seen when the script is edited.

Last updated: 2026-12-26 (section "Added 2026-12-26"); 2026-12-08 (section "Added 2026-12-08").

## To add, unconditionally

| Variable | For which particles | Suggested basf2 expression (check the name in the release used) | Why |
|---|---|---|---|
| signed PDG code of the ancestor B | D and lepton, CC and WC lists | `varForFirstMCAncestorOfType(511, PDG)` and the same with `521` | The B flavor is not stored. For a neutral B it can't be recovered from the daughters for 0.3–1.9 % of the candidates, and 34 final states have different BFs in the B⁰ and B̄⁰ blocks of the decay file. It also tells directly whether the stored B is the one after mixing. |
| number of daughters of the ancestor B | D and lepton, CC and WC lists | `varForFirstMCAncestorOfType(511, nMCDaughters)` and the same with `521` | Only 7 daughters are stored. Lists with 7 non-photon daughters are 3.5–6.5 % of the combinatorial candidates; their true multiplicity is unknown, and a hidden 8th daughter could be a second charm hadron (it decides between the single- and double-charm classes). |
| more daughter slots: 10 instead of 7 | D and lepton, CC and WC lists | `range(7)` → `range(10)` in the `Ancestor_info` loop | Same reason; with the number of daughters stored, 10 slots cover nearly all decays. |

## To add only if a study asks for it

| Variable | Condition | Why |
|---|---|---|
| K_L ancestry (mother and grandmother PDG) | C1 shows that K_L matters | attribute each K_L to its source and correct the right decay step |
| K_L momentum and polar angle | C1 shows that K_L matters | K_L spectrum and detector response |
| calorimeter cluster from the K_L entering the ROE (flag, energy) | C1 shows that K_L matters; if feasible | K_L detector response |
| daughter list of the tag-side (ROE) B ancestor | superseded 2026-11-27: the event-level truth of both B (section "Added 2026-11-27", decision 4.8) covers the tag side | apply B-decay parameters to the tag side of all components |

## To check while there

- `nMC_K_L` is used by the analysis (`utilities.analysis_variables`), but in
  `2_Reconstruction.py` it appears only in commented-out lines. Confirm where the branch of the
  current ntuples comes from, and keep it. (2026-12-26: it was written until 2026-10-21, commit b6fcaaa;
  put the lines back before the next production.)
- The daughter codes are written with `useFloat=True` (float32). This is exact below 2²⁴ ≈ 1.7·10⁷,
  which covers every code seen so far (largest: 9010443). Codes above that (nuclei) would be rounded.

Background: `docs/DECAY_TABLE_AND_PDG.md`, section 2.2 (scouting of 2026-11-12; record `docs/DECISIONS_LOG.md`,
1.14), and `docs/DECISIONS_LOG.md`, I13 ("Variables that may be needed later").

## Added 2026-11-26 (step B1 piece 4, point 4.7)

Status: to add unconditionally (decisions 4.7, 4.8). For HAMMER the table of 2026-11-27 below replaces this item.

- True four-vectors (or at least p\*, M_X, q²) of the daughters of the ancestor B of the D candidate and of
  the lepton candidate (comb included), and the daughter list of a D\*\* among them: needed to reweight the
  phase-space gap modes of the generic MC to the D\*\*-mediated model (and for an MCAmbulance-type lineshape
  correction of the broad D\*\*). `B0_mcMomTransfer2` is only the candidate's own B and is 0 for comb.

## Added 2026-11-27 (step B1 piece 4, point 4.8): MCAmbulance and HAMMER inputs

The working group recommends MCAmbulance (github.com/Herren/MCAmbulance) for B → D\*\*ℓν and HAMMER for the
signal and own-B semileptonic templates; decision 4.8 (2026-11-27) applies both to every semileptonic B decay of
the event (own B and other B, event weight = product over the two B). Status: to add unconditionally. Their
per-event inputs are not in the current ntuples.

| Variable | For which particles | Suggested basf2 expression (check the name in the release used) | Why |
|---|---|---|---|
| true mass of the B's first MC daughter | B candidate (own B) | `vm.addAlias('mcDaughter_0_M', 'mcDaughter(0, M)')`; keep the present `daughterMCInvariantMass(0)` under a new name, e.g. `mcRecoD_M` | MCAmbulance input (the D\*\* mass, generator value incl. its rel08 lineshape); the present `mcDaughter_0_M` is the mass of the matched reconstructed D, not of the D\*\* (checked in the release-08 source, 2026-11-27) |
| for both B mesons of the event (i = 0, 1): signed PDG, PDG and mass of daughter 0, PDG of daughters 1 and 2, number of daughters | event level (covers the own B, the other B and the tag side) | `genUpsilon4S(mcDaughter(i, PDG))`, `genUpsilon4S(mcDaughter(i, mcDaughter(0, PDG)))`, `genUpsilon4S(mcDaughter(i, mcDaughter(0, M)))`, `genUpsilon4S(mcDaughter(i, mcDaughter(1, PDG)))`, `genUpsilon4S(mcDaughter(i, mcDaughter(2, PDG)))`, `genUpsilon4S(mcDaughter(i, nMCDaughters))` | MCAmbulance for comb D\*\*ℓν: per B the D\*\* mass, the B charge, the D\*\* type (D₀\* or D₁′) and the lepton flavor (the τ itself for τ modes); the event weight is the product over the two B. Do not rely on the daughter order: find the D\*\* and the lepton by PDG. Only semileptonic D\*\* decays are reweighted (a lepton sibling is required); hadronic B → D\*\*X is not |
| true four-vectors (E, p_x, p_y, p_z) of the B, its daughters, the X_c daughters (D\* → Dπ/γ, D\*\* → D(\*)π) and the τ daughters | both B mesons of the event: the own B and the other B (planned input, decision 4.8 of 2026-11-27: FF weights attach to every semileptonic decay of the event, event weight = product over the two B) | `mcDaughter(i, E)` etc. on the B candidate (or uncomment `cms_mc_kinematics` in `2_Reconstruction.py:52`), nested `mcDaughter(i, mcDaughter(j, ...))`; for both B `genUpsilon4S(mcDaughter(i, ...))` (event level) | HAMMER needs the full decay chain for D\*, D\*\* and τ modes (helicity angles, τ kinematics); q² alone (`B0_mcMomTransfer2`) suffices only for D ℓν. A lighter alternative: store the ancestor-B MC index per candidate and write the B decay trees with `scripts/mc_truth/b_decay_truth_basf2.py`, joined by (exp, run, event, index) |

Notes: MCAmbulance's default D₁′ width is 314 MeV (basf2 release-09); our MC16rd was generated with the
release-08 384 MeV. For our two-body D\*\* lines this only scales the D₁′ℓν weights by 0.960 (e, μ) / 0.981 (τ);
renormalize them or set `m_nom`/`g_nom` to the rel08 values (`docs/DECISIONS_LOG.md`, 4.8-F2). Narrow D₁, D₂\*
are not covered by MCAmbulance. The upper item of 2026-11-26 ("at least p\*, M_X, q²") is not enough for
HAMMER on D\*, D\*\* and τ; the table above replaces it for that purpose.

## Added 2026-12-08 (steps B3 / B4): the D-ℓ angle as a BDT input; truth D momentum in the B frame

Status: recommendation (agent, 2026-12-08), not a decision; nothing changes before the next processing (user,
2026-12-08). Record: `docs/DECISIONS_LOG.md`, B4-target.

**1. `B0_CMS_cos_angle_0_1` in the BDT (recommendation: lean toward removing or decorrelating it; decide on the
final R(D) precision, not on the AUC).**
- Facts. It is one of the 17 BDT inputs (`utilities.training_variables`); p\*_D, p\*_ℓ and MissM2 are not. With the
  B at rest in the CMS, MissM2 = (E_B − E\*_D − E\*_ℓ)² − (p\*_D² + p\*_ℓ² + 2 p\*_D p\*_ℓ cosθ\*), linear in cosθ\* at
  fixed momenta: the yield extraction already uses the angle through MissM2.
- Why it matters. A cut on the angle shapes the SR MissM2 templates through the BDT modeling, a systematic the fit
  cannot tell from physics; the AUC gain of the angle overstates its gain in the final measurement, because part of
  it is information the fit gets from MissM2 anyway. Shaping itself is not a problem where MC models the angle and
  its correlations.
- How well it is modeled now (`--inputs` table, run1 + run2, data/MC shape normalized to the total): no BDT cut,
  fake-D sidebands within ± 4 %; D_M window ± 7 % (CC, tilt from back-to-back to aligned) and ± 3 % (WC), possibly
  composition; with `lgb_comb` the back-to-back half is 10-13 % low in e WC (window), elsewhere within ≈ ± 5 %.
- To do at the next processing: (a) train a BDT without the angle and compare the expected R(D) precision with
  the main systematics (Asimov or toys) with and without it; drop it if the gain is small; (b) middle way: keep it
  with a decorrelation penalty against MissM2 (a decorrelated BDT); (c) before deciding, check the angle's data/MC
  in samples without a BDT cut (fake-D sidebands, off-resonance data).
- Until then: the tuning target uses a coarse angle axis (B4-target) and MissM2 × p_D_l in WC-tight shows any
  leakage.

**2. True D momentum in the rest frame of its ancestor B (to add only if a study asks for it).**
- The p\*_D correction of the BBbar model uses the reconstructed `D_CMS_p` (B4-pD, A′): exact for the true D up to
  the B motion in the CMS (≈ 0.34 GeV). If the tuning shows that this smearing matters at low p\*_D, add the true D
  momentum in the ancestor-B frame (e.g. from the true four-vectors of the B and its daughters, already listed in
  the section of 2026-11-27).

## Added 2026-12-26 (R(D\*) from the D\* veto region, b10-dstveto, b10-fit-script)

Status: proposal (Claude), to confirm before the next processing.

- **`DstVeto_massDiff_0` for D⁺ in the D_M sidebands too.** It exists only for D⁺ in the D_M window now, so the D\* veto region has no
  sidebands and its fake D (20 % of the region) depends on how often the MC finds a random slow π⁰ (parameter `random_pi0`). With sidebands the data
  measure it.
- **Truth of the slow π⁰ of the veto pair** (MC): is it a real π⁰ and does it come from the D\* of our D (e.g. `isSignal` of the D\* and the mother PDG of
  the π⁰). It separates real from random slow π⁰, which the fit treats by component now.
- Keep `pi0_p` and `pi0_cosTheta` of the pair: the slow-π⁰ efficiency corrections need them.
- WC-tight was opened in B9 (2026-12-26): the V5 check of a later tuning is not blind any more.

## Added 2026-12-26 (gap mode signal MC, `GAP_MC.md`): the code exists; notes on the new release

- **Most of the list above is written and can be copied** from `Recon_scripts/3_Reconstruction_gapMC.py` (lines marked "gap MC"): the
  decay trees of both true B (`mcB1_*`, `mcB2_*`, for MCAmbulance and HAMMER), the B each particle comes from, signed PDG code and number
  of daughters of the ancestor B, 10 daughter slots, `nMC_K_L`, and an event counter filled before any cut (N_generated).
  Only `mcDaughter_0_M` keeps its old meaning there; the D\*\* mass is `mcXc_M`.
- **`2_Reconstruction.py` stops as it is now**: `stdPhotons.stdPhotons(..., path=my_path)`, but `my_path` is not defined (NameError);
  presumably `main_path`. Reported to the user, not changed.
- **The ROE track mask of the present ntuples** very likely misses the outer brackets (fixed in the script 2026-09-05): above p_T 0.15 GeV
  the cut pValue ≥ 0.0005 was not applied, in data and MC alike. To be confirmed with `b2file-metadata-show` (`GAP_MC.md`, section 3).
- **`light-2611-makemake`** (2026-12-19) changes the photon part of TreeFitter fits, the default of `vertexDistanceOfDaughter` and the
  building of the rest of event for particles that already have one. Data and all MC have to be processed with one release.
