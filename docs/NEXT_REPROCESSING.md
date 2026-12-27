# The full reprocessing with `light-2611-makemake`

*Naming: parts, steps, pieces, regions and point ids as in `docs/README.md`.*

Last updated: 2026-12-27 (rewritten: one script, settings, variables, samples, steps). Record: `DECISIONS_LOG.md`, reproc. The earlier
versions of this file, a list of missing variables, are in its git history.

## Summary

- **Decision (user, 2026-12-26):** all data and all MC are processed again with `light-2611-makemake`. BDT, corrections and the BBbar tuning are
  redone. Ntuples of different releases are not mixed.
- **One script** for data, generic MC, signal MC and the gap modes, on- and off-resonance: `Recon_scripts/2_Reconstruction.py`. It has every
  variable that was asked for (section 2).
- **Tested only with stand-ins for basf2** (`scripts/tests/test_reconstruction.py`). The local test with basf2 (section 5) comes first.
- **Do not submit yet:** section 1 says what has to be settled before, in order.
- **Afterwards:** section 6 is the list of steps to redo, with commands.

## 1. To settle before the first big submission, in order

The settings are constants at the top of the script. Their present values keep the selection as it was.

| # | What | Who | How | Setting |
|---|---|---|---|---|
| 1 | The current recommendations of the performance group (they changed on 2026-09-01, 2026-11-05 and about 2026-11-20) | user | `b2setup light-2611-makemake`, then `b2help-recommendation > recommendation.txt`; send the file | `PERFORMANCE_GT`, `PHOTON_BIAS_TABLE`, `ROE_GAMMA_E` |
| 2 | The content of the global tags | user | commands below the table | |
| 3 | K_L check C1 on the present ntuples: does K_L matter? | Part C | `PART_C_KL.md`; if yes, the script also writes the K_L tree and the K_L clusters | `KL_DETAILS` |
| 4 | Lepton PID cut 0.9 or 0.6 | user | 0.6 keeps looser leptons, for PID studies and as a sideband (0.6-0.9) that tests the fake leptons in data; with 0.9 neither is possible later. The selection with 0.9 comes back offline: `PIDNN > 0.9` and `nTightLep == 1` before the BCS, in every loader. Price: larger ntuples (compare one file with both values) | `LEPTON_PID_CUT` |
| 5 | Timing cut of the ROE photons: `clusterTimeNorm90` or the old 2 σ cut | user | the performance group recommends the new variable, but little experience with it exists in analyses | `ROE_GAMMA_TIME` |
| 6 | Energy cut of the ROE photons per ECL region (promised to the working group) | user | thresholds from item 1 | `ROE_GAMMA_E` |
| 7 | Latest versions of the collections, their luminosities, and the exp 18 off-resonance MC | user | section 4 | |
| 8 | Local tests on one file of each kind | user | section 5 | |

Also to confirm with item 1: the order "track corrections first, then brems correction" (section 3), and whether a newer photon MVA
weight than `MC16rd` or newer PID tables exist.

Commands for item 2 (experiments 12, 18 off-resonance and 33 as examples; the first should list the momentum scale, energy loss and cluster time
payloads, the second should list nothing, because the PID network must come from `pid_nn_release08_v1`):

```bash
TAG=<performance tag of item 1>
for r in "12 1000" "18 1000" "33 500"; do
  b2conditionsdb iov $TAG --run $r | grep -E "tracking_MomentumScaling_(data|MC)|tracking_EnergyLoss_(data|MC)|ECLTimingNormalization"
done
b2conditionsdb iov $TAG | grep -iE "pid.?n|neural"
```

## 2. What the ntuples contain in addition to the present ones

Trees `B0_e`, `B0_mu`, `B0_wc_e`, `B0_wc_mu` in every file, now also off-resonance. About 420 variables in MC and 240 in data (177 in the script
before). Join event-level information on `__experiment__, __run__, __event__, __production__`.

**Truth, MC only, the same for all candidates of an event**

| Variables | What | For |
|---|---|---|
| `mcB1_*`, `mcB2_*` (172) | decay trees of both true B: PDG codes (10 daughters of the B), number of daughters, four-vectors (lab, generator values), mass of the first daughter (`mcB1_0_M`) | MCAmbulance, HAMMER, gap templates (decisions 4.7, 4.8) |
| `nMC_K_L`, `nMC_K_L_gen` | number of K_L in the event: all, and only those of the generator (the first also counts K_L made in the detector) | Part C |
| `DstVeto_mcPDG`, `pi0_isSignal`, `pi0_genMotherPDG`, and the same with `SB` | truth of the best D\*-veto pair: is it a D\*, is the π⁰ real, what is its mother | real and random slow π⁰ (b10-dstveto) |

Names of the decay trees: `mcB1` and `mcB2` are the two B of the event. Each further number is a daughter: `mcB1_0_*` is the first daughter of B 1,
`mcB1_0_1_*` the second daughter of that particle. `_PDG`, `_nDau`, `_index` are −1 and `_E`, `_px`, `_py`, `_pz`, `_M` NaN where the particle does not
exist. **Which number is the lepton depends on the decay; always check the PDG codes:**

| Decay | X_c | ℓ | ν | photons |
|---|---|---|---|---|
| D, D\*, D\*\* ℓν (also the gap modes) | 0 | 1 | 2 | 3, 4 |
| D(\*)πℓν, D(\*)ηℓν | 0 | 2 | 3 | 4 |
| D(\*)ππℓν | 0 | 3 | 4 | (from p_B minus the sum) |

**Truth of each candidate** (in data the same columns, empty)

| Variables | What |
|---|---|
| `D_`, `ell_` + `511_PDG`, `521_PDG` | signed PDG code of the B that the particle comes from |
| `D_`, `ell_` + `511_nDaughters`, `521_nDaughters` | its number of daughters |
| `D_`, `ell_` + `511_<0..9>_daughterPDG`, `521_…` | 10 daughter slots instead of 7 |
| `D_ancestorB_index`, `ell_ancestorB_index` | which of the two B it is: compare with `mcB1_index`, `mcB2_index` |
| `D_mcP_Bframe`, `ell_mcP_Bframe` | true momentum in the rest frame of that B |
| `B0_mcXc_M` | mass of the first daughter of the matched B, `mcDaughter(0, M)`: the D\*\* mass |
| `B0_mcRecoD_M` | mass of the matched D, `daughterMCInvariantMass(0)`; it was called `B0_mcDaughter_0_M`, which is gone (4.8-F3) |

**Reconstruction, data and MC**

| Variables | What | For |
|---|---|---|
| `DstVetoSB_massDiff_0`, `pi0SB_p`, `pi0SB_cosTheta` | the D\* veto pair for D⁺ in the D_M sidebands. Not for the veto itself: `DstVeto_massDiff_0` is unchanged and exists only for the window | fake D of the D\* veto region from data |
| `electronIDNN`, `muonIDNN`, `phi` of the lepton (`ell_BFbrems_*` for e, `ell_*` for μ), `phi` of K and π | | PID studies, known φ dependence of the muon ID in data |
| `nLooseLep`, `nTightLep` | leptons above the cut of the script, and above 0.9 | selection with 0.9 if the script uses 0.6 |
| `central_`, `total_down_`, `total_up_` + `momScale`, `Ecorrection` of ℓ, K, π | track momentum scale and energy loss corrections, and their variations | systematics |
| `B0_nROE_Photons_my_mask` | number of photons of the ROE (`B0_nROE_Tracks_my_mask` exists already) | photon efficiency |
| `isMC`, `HLT_hadron` | event is MC; HLT hadron flag (the data collections contain only events with it, the MC is not skimmed) | checks |
| `ell_BFbrems_isCloneTrack` | replaces `ell_isCloneTrack` in the electron trees, which was always 0 | |

`event_counter/expNum` is a histogram with the number of processed events per experiment, filled before any cut (N_generated of the signal and gap weights).

**With `KL_DETAILS = True`** (only if C1 shows that K_L matters, C-L3): tree `MC_KL` with one row per generated K_L (momentum, angles, mother, charm and B
ancestor, seen in ECL or KLM, decay vertex) and `nKLcl_ROE`, `E_KLcl_ROE` (calorimeter clusters of K_L that pass the photon cuts of the ROE). About 20 bytes
per event.

## 3. What changes in the selection

| Item | Present on-resonance ntuples | New | Decided |
|---|---|---|---|
| K, π momentum | probably no cut (which script version made them was not checked) | p > 0.3, 0.1 GeV | user, 2026-08-13 |
| ROE track mask | for p_T > 0.15 GeV only the dr-dz cut, because the outer brackets were missing | all cuts applied (pValue ≥ 0.0005, CDC acceptance) | user, 2026-09-05 |
| ROE photons, time | \|t\| < 2 σ_t | \|`clusterTimeNorm90`\| < 3 | user, 2026-11-20; item 5 above |
| Bremsstrahlung | `correctBremsBelle`, angle 0.15, all photons | `correctBrems`, one photon | user, 2026-10-21 |
| Slow π⁰ of the D\* veto | no momentum cut | p\* < 0.25 GeV (a π⁰ of a D\* from a B decay has at most about 0.22 GeV) | user, 2026-10-21 |
| Track corrections | old tag, applied first | performance tag, applied first | order: see below |
| Photon energy bias (data) | none | applied when the table name is set | promised to the working group |
| Wrong-charge trees off-resonance | in the present files | always written (the option `--Energy` is gone) | 5a needs them |

Unchanged: track cuts, PID cuts (0.9, 0.9, 0.9, 0.1), lepton momentum cuts, D_M window and sidebands, vertex cuts, ROE variables, KSFW, BCS inputs.

- **Order of the track corrections.** The script of October applied them after the brems correction. Then the electron inside the B vertex fit, the event
  kinematics and `ell_BFbrems_p` stay uncorrected (10⁻³ effects). The script now corrects the tracks first, as for the present on-resonance ntuples.
- **TreeFitter uses the momentum scale but not the energy loss correction** (in both releases): D_M and D_p have only the scale. For the
  electron in the B fit (`B0_recMissM2`, `B0_Mbc`, `B0_deltaE`) it depends on the brems photon: with one, both corrections; without one, none (as in the script version taken
  as the source of the present ntuples). Estimated effect on MissM2: 0.01 GeV² for a scale of 10⁻³. If it matters, compute MissM2 offline from `D_CMS_*`, `ell_CMS_*`, `Ecms`. Compare the
  peaks of `D_M` and `D_BFM` in data and MC in the test files.
- The photon energy bias correction does not act on `clusterE` (energy cuts of the ROE photons) and `B0_roeEextra`.
- The scale is applied to our own lists only, so most ROE tracks are not scaled (as before).
- `tagCurlTracks` is gone: its result was never used.
- `light-2611-makemake` itself changes the B vertex fit of electrons with a brems photon (a bug in the photon covariance was fixed). The other changes of
  the release do not touch our variables. The bug fix in the building of the rest of event concerns particles that already have one, which
  ours never do.
- stdPhotons and stdPi0s print that lists are deprecated and go at the end of 2026: no effect in this release.

## 4. Samples

Take the highest version of each collection and note name, version and luminosity here:

```bash
gb2_ds_search collection --list_all_collections '/belle/collection/MC/MC16rd_proc16*' | grep -v S16_
gb2_ds_search collection --list_all_collections '/belle/collection/MC/MC16rd_prompt*' | grep -v S16_
gb2_ds_search collection --list_all_collections '/belle/collection/Data/*'
gb2_ds_search collection --get_metadata <collection>
```

| Sample | Collection used so far | Remark |
|---|---|---|
| Data run 1, run 2 | `/belle/collection/Data/proc16_4S_had_v1`, `exp30_to_exp35_had_4S_v1` | HLT hadron flag |
| Data off-resonance | `proc16_offres_had_v1`, `exp30_to_exp35_had_4Soffres_v1` | |
| Generic MC run 1 | `/belle/collection/MC/MC16rd_proc16_<type>_Run1_4S_v2` | type = mixed, charged, uubar, ddbar, ssbar, ccbar |
| Generic MC run 2 | `MC16rd_prompt_<type>_Run2_4S_v1` | |
| Off-resonance MC run 1 | `MC16rd_proc16_<type>_Run1_4S_offres_v2` | **may be older than the fix of December 2025** (exp 18 files made with 4S payloads): look for a newer version or ask |
| Off-resonance MC run 2 | `MC16rd_prompt_<type>_Run2_4S_offres_v1` | |
| Signal: Dτν, D\*τν, D\*\*τν | `MC16rd_signal_Signal_1163340001_v1`, `1163342000`, `1163344000` | 3·10⁷ events each; their metadata were missing in May 2026: then use `--input_dslist` |
| Gap modes, e and μ | `MC16rd_signal_Signal_<event type>_v2` | `GAP_MC.md`, section 1 |
| Gap modes, τ | not known for MC16rd | `GAP_MC.md`, section 1 |
| τ pairs | exist (`<type>` = taupair) | left out (user, 2026-12-06) |

**Luminosity factor.** Our scripts use 0.25 for all generic MC. The official MC luminosities (first versions) divided by four are 357.3 and 129.3 fb⁻¹, not
365 and 125 fb⁻¹. Take data and MC luminosities from the metadata and replace the common 0.25 by one factor per run and energy.

## 5. Test and submission (user, KEKCC and grid)

**Local tests**, one file each of data on- and off-resonance, generic MC run 1 and run 2, off-resonance MC, signal MC, gap MC:

```bash
b2setup light-2611-makemake
cd /home/belle/zhangboy/inclusive_R_D/Recon_scripts
time basf2 2_Reconstruction.py -i <MC file> -o test_mixed_run1.root -n 5000
time basf2 2_Reconstruction.py -i <data file> -o test_data_run1.root -n 5000 -- --data_type Data
```

Check:
- no ERROR or FATAL in the log; memory below 2 GB;
- the four trees and `event_counter/expNum` with 5000 entries; `isMC` = 1 (0 in data), `HLT_hadron` = 1 in data and not NaN in MC;
- `B0_roeEextra_my_mask`, `B0_nROE_Photons_my_mask` not zero, and similar to the present ntuples (if `clusterTimeNorm90` or the photon MVA is missing, all ROE photons
  are lost without an error);
- `ell_BFbrems_central_momScale` near 1 and not NaN;
- in signal and gap MC `mcB1_0_PDG` or `mcB2_0_PDG` is the generated D, D\* or D\*\*.

**Submission.** One collection per project, project names never used before. The CPU time has to be given: `--evtpersec` = events / (20 × seconds of the local
test on KEKCC).

```bash
gbasf2 2_Reconstruction.py -p <new name> -s light-2611-makemake -i <collection> --evtpersec <value>
```

- **Data:** set `DATA_TYPE = 'Data'` at the top of the script before submitting (how gbasf2 passes options to the script is not tested). A job whose files do not agree with the setting
  stops at once (test this locally too: a data file without the option must stop).
- One small project of each kind first, then the rest.
- Keep for the note: `recommendation.txt` with its date, the commit of the script, the collection names, and `b2file-metadata-show -a -s <one file per project>` before merging.

## 6. What has to be redone afterwards, in order

T=BBbkg_weights/bbbar, TAG = the new tag. Everything that reads ntuples is run by the user.

| # | Step | Command | Before it |
|---|---|---|---|
| 0 | Check the files: trees, columns, processed events; one data file per run | | |
| 1 | Names: sample folders and files, BDT version, `tag`, new truth columns | code changes, can be prepared now | **see below** |
| 2 | PID tables | `python3 scripts/1_create_PIDweights.py --runs run1` and `run2` (in parallel), then `--check` | only if the PID cuts change or new tables are recommended |
| 3 | Data / MC of the BDT inputs, choice of the inputs | `python3 scripts/6_BBbkg_diagnostics.py --inputs` | |
| 4 | BDT training sample | `Notebooks/2_create_BDTtrainingSet.ipynb` | |
| 5 | BDT training | `python3 scripts/4_LightGBM_Multiclass_Training.py -o multiclass` | new version name, or it overwrites the present BDT |
| 6 | Ntuples with BDT | `Notebooks/Plotting/1_Plot_BFBDT_sigMC.ipynb` | |
| 7 | SR cut (Part A) | `Notebooks/7_bdt_cut_optimization.ipynb` | |
| 8 | Decay-mode tables | notebooks `3_Plot_norm_*`, `5_Plot_WC_*`, `6_Plot_BBbkg_*`; then `scripts/tools/pdg_match.py`, `bbbar_model.py`, `plot_bbbar_composition_pies.py` | |
| 9 | Continuum priors | `python3 scripts/5a_continuum_priors.py` with a new `--cache` | |
| 10 | Tunings, in parallel | `python3 scripts/5_BBbkg_tuning.py` (joint), and with `--regions CC-comb`, `--regions WC-comb` | |
| 11 | Control-region cut | `python3 scripts/9_BBbkg_cut_scan.py`; if the cut changes, repeat 9 and 10 | |
| 12 | In parallel | `5b_BBbkg_c_propagation.py`, `10b_BBbkg_toys_b2luigi.py` (then `10_BBbkg_toys.py --merge`), `11_BBbkg_profile_scans.py`, `13_BBbkg_cross_prediction.py` | |
| 13 | SR and D\* veto templates | `python3 scripts/7_BBbkg_sr_templates.py --tuning ${T}_tuning_${TAG}_mx.json --alternative ${T}_tuning_${TAG}_bins.json --nps ${T}_c_nps_${TAG}_mx.json` | |
| 14 | WC-tight check | `python3 scripts/8_BBbkg_wc_tight_check.py --tuning <JSON>` | user decision, see below |
| 15 | Asimov fit | `python3 scripts/15_RD_fit.py --templates ${T}_sr_templates_${TAG}_mx` | |
| 16 | Gap templates, MCAmbulance, HAMMER | not coded yet | |

The truth files, the scripts in `scripts/mc_truth` and the PDG tables do not read the ntuples and stay.

**Code changes of step 1** (not done yet):
- the names `deimos` and `luna` are written into `bbbar_io.py`, `5a_continuum_priors.py` and `6_BBbkg_diagnostics.py`, and into the defaults of ten more scripts: one place
  in `bbbar_settings.json` instead. Nothing notices a mix of old and new files today;
- the BDT version `v3` and its 15 trees are fixed in `utilities.py`, `bbbar_io.py` and script 4: new version `v4`;
- a new `tag`, so that no old prior, tuning or toy is taken over;
- `utilities.all_relevant_variables` needs the new truth columns before step 6, otherwise they are dropped there;
- keep 7 daughter slots in the model in the first pass; 10 slots are a separate, tested change.

**Decided on data: keep or decide again?** To be agreed before the new files are looked at.

| Result | Proposal |
|---|---|
| WC-tight was opened (V5 passed, 2026-12-26): the check is not blind any more | user decision: repeat it with the same rule as a check of the new processing, not as a blind test |
| Control-region cut, SR cut, BDT inputs | repeat with the same recipes |
| The 22 free and 7 fixed parameters, fake-D tilt as nominal | keep |
| Accepted leftovers (V2, V3, one pull) | belong to the old tuning: judge again |
| MissM2 tails, excess of slow electrons | measure again: the brems treatment changes |
| u (V4) | comes out again, same definition |

## 7. Notes for the weights

- **MCAmbulance:** its default D₁′ width is 314 MeV (basf2 release-09); our MC was made with 384 MeV (release-08). For our two-body D\*\* lines this scales the
  D₁′ℓν weights by 0.960 (e, μ) and 0.981 (τ): renormalize, or set `m_nom`, `g_nom` (4.8-F2). Only semileptonic D\*\* decays are weighted: a lepton must be next to the
  D\*\*. The narrow D₁ and D₂\* are not covered. Decision 4.8: weights on every semileptonic decay of the event, event weight = product over the two B.
- **HAMMER:** no amplitudes for τ → ρν and τ → π2π⁰ν, D₁ → Dππ, D₁′ → D\*π, D₀\* → Dπ and the gap D\*\*: stop the decay tree there. Recompute the energy of light particles from
  the momentum and the PDG mass. q² alone (`B0_mcMomTransfer2`) is enough only for Dℓν, and it exists only for the matched B (0 for comb).
- Daughter codes are stored as float32: exact below 2²⁴ ≈ 1.7·10⁷, which covers every code seen (largest: 9010443).
- Why the ancestor-B variables: for 0.3-1.9 % of the neutral B candidates the flavor cannot be recovered from the daughters, and 34 final states have different BFs in the
  B⁰ and B̄⁰ blocks of the decay file; 3.5-6.5 % of the comb candidates have 7 non-photon daughters, so an eighth one could be hidden (`DECAY_TABLE_AND_PDG.md`,
  section 2.2; `DECISIONS_LOG.md`, 1.14, I13).

## 8. The D-ℓ angle as a BDT input (recommendation, 2026-12-08; to decide at step 3)

Record: `DECISIONS_LOG.md`, B4-target. Recommendation: lean toward removing `B0_CMS_cos_angle_0_1` or decorrelating it; decide on the final R(D) precision, not on the AUC.

- **Facts.** It is one of the 17 BDT inputs (`utilities.training_variables`); p\*_D, p\*_ℓ and MissM2 are not. With the B at rest in the CMS,
  MissM2 = (E_B − E\*_D − E\*_ℓ)² − (p\*_D² + p\*_ℓ² + 2 p\*_D p\*_ℓ cosθ\*), linear in cosθ\* at fixed momenta: the yield extraction already uses the angle through MissM2.
- **Why it matters.** A cut on the angle shapes the SR MissM2 templates through the BDT modeling, a systematic the fit cannot tell from physics. The AUC gain of
  the angle overstates its gain in the final measurement, because part of it is information the fit gets from MissM2 anyway. Shaping itself is not a problem
  where MC models the angle and its correlations.
- **How well it is modeled in the present ntuples** (`--inputs` table, run1 + run2, data / MC shape normalized to the total): no BDT cut, fake-D sidebands within ± 4 %; D_M window ± 7 % (CC, tilt from
  back-to-back to aligned) and ± 3 % (WC), possibly composition; with `lgb_comb` the back-to-back half is 10-13 % low in e WC (window), elsewhere within ≈ ± 5 %.
- **To do:** (a) train a BDT without the angle and compare the expected R(D) precision with the main systematics (Asimov or toys) with and without it; drop it if
  the gain is small; (b) middle way: keep it with a decorrelation penalty against MissM2; (c) before deciding, check the angle's data / MC in samples without a BDT cut
  (fake-D sidebands, off-resonance data).
