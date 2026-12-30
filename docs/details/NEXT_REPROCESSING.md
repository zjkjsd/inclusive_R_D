# The full reprocessing with `light-2611-makemake`

> **Complete technical version.** Start with the short page: [../NEXT_REPROCESSING.md](../NEXT_REPROCESSING.md).

*Naming: parts, steps, pieces, regions and point ids as in `docs/details/README.md`.*

Last updated: 2026-12-28. Earlier changes: git history of this file and `DECISIONS_LOG.md`.

## Summary

- **Decision (user, 2026-12-26):** all data and all MC are processed again with `light-2611-makemake`. BDT, corrections and the BBbar tuning are
  redone. Ntuples of different releases are not mixed.
- **One script** for data, generic MC, signal MC and the gap modes, on- and off-resonance: `Recon_scripts/3_Reconstruction_2611.py`, a new file; `2_Reconstruction.py`
  stays as it was, to compare (user, 2026-12-27; `diff Recon_scripts/2_Reconstruction.py Recon_scripts/3_Reconstruction_2611.py`). It has every
  variable that was asked for (section 2).
- **Tested only with stand-ins for basf2** (`scripts/tests/test_reconstruction.py`). The local test with basf2 (section 5) comes first.
- **Do not submit yet:** section 1 says what has to be settled before, in order.
- **Afterwards:** section 6 is the list of steps to redo, with commands.

## 1. To settle before the first big submission, in order

The settings are constants at the top of the script. Settled on 2026-12-27: item 1 (`b2help-recommendation`, 2026-12-27), item 4 (0.6), item 5 (keep the new variable). The ROE photons are
above 0.08 / 0.05 / 0.06 GeV (forward / barrel / backward) since 2026-12-28, item 6. Compared with the present on-resonance ntuples, the timing cut of the ROE photons is already the new one (section 3).

| # | What | Who | How | Setting |
|---|---|---|---|---|
| 1 | **DONE 2026-12-27.** The current recommendations: global tag `performance_release08_20261126`, photon bias table `PhotonEnergyBiasCorrection`, both set | user | `b2setup light-2611-makemake`, then `b2help-recommendation -r 8 -t all -f rst --no-pager > recommendation.txt` (8 = MC16rd and its data); check that the file is not empty, then send it | `PERFORMANCE_GT`, `PHOTON_BIAS_TABLE`, `ROE_GAMMA_E` |
| 2 | **DONE 2026-12-27.** The content of the global tags | user | commands below the table; result: all six track and cluster time payloads cover experiments 12-26 and 30-35, the photon bias table 12, 14, 16-18, 20-22, 24-26, 30-33, 35 (**not 34**: check that the data collections have no exp 34), photon MVAs in the analysis tag, no PID network in the performance tag | |
| 3 | K_L check C1 on the present ntuples: does K_L matter? | Part C | DONE 2026-12-28: yes, it matters (`PART_C_KL.md`, section 3); so the script also writes the K_L tree and the K_L clusters | `KL_DETAILS` |
| 4 | **DECIDED: 0.6** (user, 2026-12-27). Lepton PID cut 0.9 or 0.6 | user | 0.6 keeps looser leptons, for PID studies and as a sideband (0.6-0.9) that tests the fake leptons in data; with 0.9 neither is possible later. The selection with 0.9 comes back offline: `ell_BFbrems_electronIDNN > 0.9` (e trees) or `ell_muonIDNN > 0.9` (μ trees), and `nTightLep == 1`, before the BCS, in every loader. Price: larger ntuples (compare one file with both values) | `LEPTON_PID_CUT` |
| 5 | Timing cut of the ROE photons: `clusterTimeNorm90` or the old cut \|t\| < 2 · `clusterErrorTiming` (the brems photons use the new variable in both cases) | user | **keep the user's choice of 2026-11-20**: \|`clusterTimeNorm90`\| < 3 (or 4) is the recommended cut; marked preliminary, "not extensively tested", so compare data and MC in the test files | `ROE_GAMMA_TIME` |
| 6 | **DECIDED 2026-12-28: 0.08 / 0.05 / 0.06 GeV** (forward / barrel / backward). Energy cut of the ROE photons per ECL region (for the working group review) | user | the recommendations give no thresholds per region; before: 0.05 GeV everywhere. The clusters between barrel and endcaps have the barrel cut. Local comparison with the old cuts (2026-12-28): fine, section 5 | `ROE_GAMMA_E` |
| 7 | Latest versions of the collections, their luminosities, and the exp 18 off-resonance MC | user | section 4 | |
| 8 | **DONE 2026-12-28.** Local tests: generic MC and off-resonance data; the other kinds are skipped (user), their first small grid project is the test | user | section 5 | |

What the recommendations (output of `b2help-recommendation` of 2026-12-27; not in this public repository, to see them run the command of item 1) say on the other points:
- Photon MVA weights `MC16rd`, brems correction and mandatory photon selection: as in the script.
- PID: a new network tag `pid_nn_release08_v2` exists, but its systematics samples are not ready; stay with v1. PID tables from framework tag 20261119 (ours). The PIDNN and
  the kinematics for the PID tables have to be taken before other corrections: the PIDNN is; the stored momenta include the track corrections (10⁻³), which can be undone
  with the stored `central_*` values.
- The order of track and brems corrections is not mentioned; the script keeps "tracks first" (section 3).
- Photon efficiency correction: in the script as a second ROE mask, `eff_mask` (user, 2026-12-27; `REPROCESSING_ADDITIONS.md`, item 2). The tag
  has the table for experiments 12-26 and 30-35 (checked 2026-12-28). An empty answer of `b2conditionsdb` can be a server error (503): look at its
  messages too

**Analysis global tag.** Every job looks it up again when it starts. So its name from the log of the local
test is fixed in `ANALYSIS_GT` (`analysis_tools_light-2611-makemake`, 2026-12-28), so that all projects use the same photon MVAs, also if a new tag appears during the production.

Commands for item 2, in a basf2 shell:

```bash
TAG=performance_release08_20261126
ATAG=analysis_tools_light-2611-makemake
# 1. must show all six payloads (tracking_MomentumScaling, tracking_EnergyLoss, ECLTimingNormalization, each _data and _MC), together covering
#    experiments 12 to 35 (a version with --run-range and grep printed nothing on KEKCC, reason not known)
b2conditionsdb iov $TAG | grep -v Photon
# 2. photon bias table and photon MVAs: each in at least one of the two tags; the performance tag wins
for t in $TAG $ATAG; do
  echo "== $t"; b2conditionsdb iov $t | grep -E "PhotonEnergyBiasCorrection|BeamBackgroundMVA_MC16rd|FakePhotonMVA_MC16rd"
done
# 3. must show nothing: the PID network has to come from pid_nn_release08_v1
b2conditionsdb iov $TAG | grep -iE "pid.?n|neural"
```

## 2. What the ntuples contain in addition to the present ones

Trees `B0_e`, `B0_mu`, `B0_wc_e`, `B0_wc_mu` in every file, on- and off-resonance. About 460 variables in MC and 240 in data (177 in the script
before). Join event-level information on `__experiment__, __run__, __event__, __production__`.

**Truth, MC only, the same for all candidates of an event**

| Variables | What | For |
|---|---|---|
| `mcB1_*`, `mcB2_*` (182) | decay trees of both true B: PDG codes (10 daughters of the B), number of daughters, four-vectors (lab, generator values), mass of the first daughter (`mcB1_0_M`) | MCAmbulance, HAMMER, gap templates (decisions 4.7, 4.8) |
| `nMC_K_L`, `nMC_K_L_gen` | number of K_L in the event: all (exists already in the on-resonance ntuples; also counts K_L made in the detector), and only those of the generator | Part C |
| `__MCDecayString__` | the full generated decay of the event as text (`MC_DECAY_TEXT`), in the four trees, MC only (`KS`, `MC_KL`: first level only) | user, 2026-12-27; about 3 % of the file |
| `DstVeto_mcPDG`, `pi0_isSignal`, `pi0_genMotherPDG`, and the same with `SB` | truth of the best D\*-veto pair: is it a D\*, is the π⁰ real, what is its mother | real and random slow π⁰ (b10-dstveto) |

Names of the decay trees: `mcB1` and `mcB2` are the two B of the event. Each further number is a daughter: `mcB1_0_*` is the first daughter of B 1,
`mcB1_0_1_*` the second daughter of that particle. `_PDG`, `_nDau`, `_index` are −1 and `_E`, `_px`, `_py`, `_pz`, `_M` NaN where the particle does not
exist. `mcB1_1_0_*` to `mcB1_1_3_*` are τ daughters only if |`mcB1_1_PDG`| = 15 (for e and μ they are particles made in the detector). Four-vectors exist for
the B, its daughters 0-4, `0_0` to `0_3`, `1_0` to `1_3`, `0_0_0` and `0_0_1`; the daughters 5-9 of the B have only the PDG code.
**Which number is the lepton depends on the decay; always check the PDG codes:**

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
| `B0_mcXc_M` | mass of the first daughter of the matched B, `mcDaughter(0, M)`: the D\*\* mass. Only if \|`B0_mcPDG`\| is 511 or 521 (comb is matched to the Υ(4S), its first daughter is a B) |
| `B0_mcRecoD_M` | mass of the matched D, `daughterMCInvariantMass(0)`; it was called `B0_mcDaughter_0_M`, which is gone (4.8-F3) |

**Reconstruction, data and MC**

| Variables | What | For |
|---|---|---|
| `DstVetoSB_massDiff_0`, `pi0SB_p`, `pi0SB_cosTheta` | the D\* veto pair for D⁺ in the D_M sidebands. Not for the veto itself: `DstVeto_massDiff_0` is unchanged and exists only for the window | fake D of the D\* veto region from data; the rate of random slow π⁰ that the D\* veto takes for real ones, the largest single part of the R(D⁺) error (b10-fit-run) |
| `D_ownDstVeto_massDiff_0`; `DstVeto_D_p`, `DstVetoSB_D_p` | ΔM of the best D\* pair of the candidate's **own** D (window or sideband; −1: no slow π⁰), and the momentum of the D in the best pair of the event (equal to `D_p` if it is the same D). `DstVeto_massDiff_0` is the best pair of the event, also with another D, and stays the veto | how often the veto takes another D of the event (reproc-review) |
| `nECLOutOfTimeCrystals`, `nExtraCDCHits`, `nExtraCDCHitsPostCleaning`, `timeSinceLastInjectionSignalMicroSeconds`, `injectionInHER` | beam background and time since the last injection. The injection variables can be NaN: no cut, no `dropna`. The recommended `timeSinceLastInjectionMicroSeconds` needs the payload `TTDOffsets`, which is in none of our global tags; the `Signal` version is the same time without the constant delay per ring | run 1 / run 2 comparison, asked for in the recommendations |
| `pi0_InvM`; `pi0_gamma1_*`, `pi0_gamma2_*` with `E`, `clusterReg`, `beamBackgroundSuppression`, `fakePhotonSuppression` (MC also `mcPDG`; −1: no truth match, for example beam background); the same with `pi0SB` | the slow π⁰ of the best D\* pair: mass before the mass fit, and its two photons. `clusterReg`: 1 forward, 2 barrel, 3 backward. Only the best pair is saved: if a cut rejects it, a second pair of the event is not known | tighter π⁰ cuts, tested offline (slow-pi0-photons) |
| `L1Trigger`, `HighLevelTrigger` | event passes any L1 trigger bit / the HLT filter. Always 1 in data, expected (almost) always 1 in MC | trigger efficiency of signal and MC for the note |
| `electronIDNN`, `muonIDNN`, `phi` of the lepton (`ell_BFbrems_*` for e, `ell_*` for μ), `phi` of K and π | | PID studies, known φ dependence of the muon ID in data |
| `nLooseLep`, `nTightLep` | leptons above the cut of the script, and above 0.9 | selection with 0.9 if the script uses 0.6 |
| `central_`, `total_down_`, `total_up_` + `momScale`, `Ecorrection` of ℓ, K, π | track momentum scale and energy loss corrections, and their variations | systematics |
| `B0_nROE_Photons_my_mask` | number of photons of the ROE (`B0_nROE_Tracks_my_mask` exists already) | photon efficiency |
| `B0_..._eff_mask` (27, MC only) | KSFW moments, `R2`, `thrustOm`, `cosTBTO` and the ROE quantities with the photon efficiency of data: true ROE photons are dropped at random with probability 1 − data / MC. Offline, MC uses these for the BDT inputs and the two ROE cuts, data keep `my_mask` | photon efficiency |
| `isMC`, `HLT_hadron` | event is MC; HLT hadron flag: 1 accepted, −1 rejected, 0 no result, so select with `== 1` (the data collections contain only accepted events, the MC is not skimmed) | checks |
| `ell_BFbrems_isCloneTrack` | replaces `ell_isCloneTrack` in the electron trees, which was always 0 | |

`event_counter/expNum` is a histogram with the number of processed events per experiment, filled before any cut (N_generated of the signal and gap weights).

**K_L (`KL_DETAILS = True`, on since 2026-12-28, c1-run), all MC, also off-resonance:** tree `MC_KL` with one row per generated K_L of the events with a candidate (momentum, angles, mother, charm and B
ancestor, seen in ECL or KLM, decay vertex) and `nKLcl_ROE`, `E_KLcl_ROE` (calorimeter clusters of K_L that pass the photon cuts of the ROE). About 20 bytes
per event.

**K_S (`KSHORT_TREE = True`; c2-kshort, user 2026-12-28), data and all MC:** tree `KS` with one row per K_S → π⁺π⁻ candidate of the events with a candidate. Standard list
`stdV0s.stdKshorts` (`K_S0:merged`: V0s and pairs of tracks, vertex fit, 0.45 < M < 0.55 GeV, no track cuts), made after the four trees are written, so ROE and trees do not change.
- Columns `KS_...`: `M`, `p`, `CMS_p`, `cosTheta`, `phi`, `distance` and `distanceSig` (vertex to IP), `dr`, `cosPointing` (momentum against flight direction), `chiProb`, `goodBelle` (old Belle selection),
  `pi1_mdstIndex`, `pi2_mdstIndex`, `pi1_p`, `pi2_p` (tracking correction for K_S that decay within 0.5 cm); MC also `isSignal`, `index`, `motherPDG`, `GMPDG` (the mother of a K_S is mostly a K⁰, so the source is the grandmother), charm and B ancestor as in `MC_KL`.
- A K_S that shares a track with the B candidate: compare with `K_mdstIndex`, `pi1_mdstIndex`, `pi2_mdstIndex` and `ell_mdstIndex` (e trees: `ell_BFbrems_mdstIndex`), new in the four trees.
- Joined by `__experiment__`, `__run__`, `__event__` (MC also `__production__`). `KSHORT_CUT` can add a loose cut if the files get too big.
- The momentum corrections are only in pions that are also in `pi+:mypi`: leave the K_S mass free in the fit. Data / MC of the yield also contains the efficiency for displaced tracks.

## 3. What changes in the selection

The script version of the present ntuples was never checked. `b2file-metadata-show -s <one old file> | grep -n "IDNN > 0\|pt<0.15"` shows it; needed only to
understand differences between old and new files.

| Item | Present on-resonance ntuples | New | Decided |
|---|---|---|---|
| K, π momentum | no cut (script until 2026-08-04), K p > 0.2 GeV (from 2026-08-05), or p > 0.3, 0.1 GeV (from 2026-08-13) | p > 0.3, 0.1 GeV | user, 2026-08-13 |
| ROE track mask | pValue ≥ 0.0005 only for p_T < 0.15 GeV, because the outer brackets were missing (`[[pt<0.15` = fixed) | pValue ≥ 0.0005 for all tracks | user, 2026-09-05 |
| ROE photons, time | \|t\| < 2 · `clusterErrorTiming` (the 99 % width, not a σ) | \|`clusterTimeNorm90`\| < 3 | user, 2026-11-20; item 5 above |
| Bremsstrahlung | `correctBremsBelle`, angle 0.15, all photons with 0.05 < clusterE < 2.5 GeV and beam-background MVA > 0.2 | `correctBrems`, one photon, 0.02 < E < 1.5 GeV, clusterNHits ≥ 1.5, \|t\| < 200 ns, \|`clusterTimeNorm90`\| < 3, no MVA cut | user, 2026-10-21 |
| Slow π⁰ of the D\* veto | no momentum cut | p\* < 0.25 GeV (a π⁰ of a D\* from a B decay has at most about 0.23 GeV); `nPi0`, `pi0_*` and `DstVeto_massDiff_0` use only these π⁰ | user, 2026-10-21 |
| Electron momentum | p > 0.3 GeV before the brems correction | p > 0.2 GeV before, p > 0.3 GeV after it | user, 2026-12-27 |
| Track corrections | old tag, applied first | performance tag, applied first | order: see below |
| Photon energy bias (data) | none | applied when the table name is set | promised to the working group |

Unchanged: track cuts, PID cuts (0.9, 0.9, 0.9, 0.1), muon momentum cut, D_M window and sidebands, vertex cuts, ROE variables, BCS inputs, KSFW (`B0_KSFWV1` is not
written any more; it is not a BDT input).

- **Order of the track corrections.** The script of October applied them after the brems correction. Then the event kinematics (`B0_missingMomentumOfEvent_theta`) and
  `ell_BFbrems_p` stay uncorrected, and the brems photon is scaled together with the track (10⁻³ effects). The script now corrects the tracks first, as for the present
  on-resonance ntuples. The price: an electron without a brems photon enters the B vertex fit without any correction (next point).
- **TreeFitter uses the momentum scale but not the energy loss correction** (in both releases): D_M and D_p have only the scale. For the
  electron in the B fit (`B0_recMissM2`, `B0_Mbc`, `B0_deltaE`) it depends on the brems photon: with one, both corrections; without one, none (as in the script version taken
  as the source of the present ntuples). Estimated effect on MissM2: 0.01 GeV² for a scale of 10⁻³. If it matters, compute MissM2 offline from `D_CMS_*`, `ell_CMS_*`, `Ecms`. Compare the
  peaks of `D_M` and `D_BFM` in data and MC in the test files.
- The photon energy bias correction does not act on `clusterE` (energy cuts of the ROE photons) and `B0_roeEextra`.
- The track corrections act on our own lists. basf2 lists share their particles, so ROE tracks that pass the cuts of these lists are corrected too, the other ROE
  tracks are not (as before).
- `tagCurlTracks` is gone: its result was never used.
- `light-2611-makemake` itself changes the B vertex fit of electrons with a brems photon (a bug in the photon covariance was fixed). The other changes of
  the release do not touch our variables. The bug fix in the building of the rest of event concerns particles that already have one, which
  ours never do.
- stdPhotons and stdPi0s print that lists are deprecated and go at the end of 2026: no effect in this release.

## 4. Samples

All `gb2_...` and `gbasf2` commands need **a new login shell in which `b2setup` was not run**: `source /cvmfs/belle.kek.jp/grid/gbasf2/pro/bashrc`
(the proxy is valid for 24 h, renew it with `gb2_proxy_init -g belle`). `gb2_check_release` must list `light-2611-makemake`.

To look for newer versions (only the number at the end may change):

```bash
# --list_all_collections takes only '/belle/collection/MC/*', '/belle/collection/Data/*' and a few more, no other patterns: select with grep
gb2_ds_search collection --list_all_collections '/belle/collection/MC/*' | grep MC16rd | grep -v S16_ \
  | grep -E "_(mixed|charged|uubar|ddbar|ssbar|ccbar)_|Signal_(116334(0001|2000|4000)|1[12]967|1[12]963)" | sort
gb2_ds_search collection --list_all_collections '/belle/collection/Data/*' | grep -E "proc16_(4S|offres)_had|exp30_to_exp35_had" | sort
gb2_ds_search collection --get_metadata <collection>
```

**Checked 2026-12-28:** the four data collections are still the only versions (`_v1`); the MC collections of the table are those of the user's list. The metadata have the luminosity, but not the
experiments: these are in the paths of `gb2_ds_search collection --list_datasets <collection>` (`/e0034/`).

| Sample | Collection used so far | Remark |
|---|---|---|
| Data run 1, run 2 | `/belle/collection/Data/proc16_4S_had_v1`, `exp30_to_exp35_had_4S_v1` | HLT hadron flag. Not `proc16_4S_had_10601300_v1` (a skim for systematics), not `prompt_rel9_*` |
| Data off-resonance | `proc16_offres_had_v1`, `exp30_to_exp35_had_4Soffres_v1` | |
| Generic MC run 1 | `/belle/collection/MC/MC16rd_proc16_<type>_Run1_4S_v2` | type = mixed, charged, uubar, ddbar, ssbar, ccbar |
| Generic MC run 2 | `MC16rd_prompt_<type>_Run2_4S_v1` | |
| Off-resonance MC run 1 | `MC16rd_proc16_<type>_Run1_4S_offres_v2` | only uubar, ddbar, ssbar, ccbar. **May be older than the fix of December 2025** (exp 18 files made with 4S payloads): look for a newer version or ask |
| Off-resonance MC run 2 | `MC16rd_prompt_<type>_Run2_4S_offres_v1` | only uubar, ddbar, ssbar, ccbar |
| Signal: Dτν, D\*τν, D\*\*τν | `MC16rd_signal_Signal_1163340001_v1`, `1163342000`, `1163344000` | 3·10⁷ events each; their metadata were missing in May 2026: then use `--input_dslist` |
| Gap modes, e and μ | `MC16rd_signal_Signal_<event type>_v2` | `GAP_MC.md`, section 1 |
| Gap modes, τ | not known for MC16rd | `GAP_MC.md`, section 1 |
| τ pairs | exist (`<type>` = taupair) | left out (user, 2026-12-06) |

**Luminosity factors, data / MC** (MC: metadata of the collections, 2026-12-28; data: `b2help-recommendation`, 2026-12-27, run 2 preliminary). They replace the common 0.25 of our scripts:

| | Data [fb⁻¹] | MC [fb⁻¹] | Factor |
|---|---|---|---|
| on-resonance, run 1 | 359.45 ± 1.67 | 1428.98 (mixed, charged), 1429.23 (qq̄) | 0.2515 |
| on-resonance, run 2 | 132.90 ± 0.80 | 517.11 (all types) | 0.2570 |
| off-resonance, run 1 | 41.93 ± 0.20 | 168.48 (all types) | 0.2489 |
| off-resonance, run 2 | 18.08 ± 0.11 | 71.50 (all types) | 0.2529 |

**Check of the collections (user, 2026-12-28, `submit_grid_2611.py --check`):** all data, generic and signal collections exist. Data have experiments 12, 14, 16-18, 20, 22, 24, 26, 30, 33, 35 (4S) and 12, 18, 25,
31, 32 (off-resonance): **no 34**, and the photon bias table covers all of them; the MC has the same experiments. The metadata of the data collections give 358.27, 129.45, 41.75 and 17.68 fb⁻¹, less than the
recommended values (run 2: 2.6 % on- and 2.2 % off-resonance). The recommended ones, measured offline, are used; to confirm for run 2 with the processed events when N_Υ(4S) is used.

## 5. Test and submission (user, KEKCC and grid)

**Local tests**, in a basf2 shell, one file each of data on- and off-resonance, generic MC run 1 and run 2, off-resonance MC, signal MC, gap MC:

```bash
b2setup light-2611-makemake
cd /home/belle/zhangboy/inclusive_R_D/Recon_scripts
/usr/bin/time -v basf2 3_Reconstruction_2611.py -i <MC file> -o test_mixed_run1.root -n 5000
/usr/bin/time -v basf2 3_Reconstruction_2611.py -i <data file> -o test_data_run1.root -n 5000 -- --data_type Data
```

**First real run of the current script (user, 2026-12-28), 20000 events each:** generic mixed MC of exp 18 and off-resonance data of exp 18 end without ERROR or FATAL, 1.03 GB of memory, 101 s (MC) and 56 s
(data). The tree `KS` is 16 % of the MC file and 8 % of the data file: no `KSHORT_CUT` needed. The content was checked with the script below and is fine:
- 20000 events in `event_counter`; no missing column; ROE filled (MC: 8.8 photons, 7.4 tracks, 3.0 GeV of extra energy per candidate); momentum scale 0.9998-1.0002 in MC, 0.995-1.001 in data;
- `eff_mask` never has more photons than `my_mask`, 1.4-2.1 % fewer on average; `B0_KSFWV3` is equal in both, as it should be (`hso00`, charged particles only);
- `MC_KL` has the number of rows of `nMC_K_L_gen` in all 808 events. `nMC_K_L` has the same mean as `nMC_K_L_gen`: K_L made in the detector hardly exist in these files;
- **`KL_seenInKLM` is 0 for every K_L, also for those that end outside r = 2 m: do not use it.** `KL_endRho` and `KL_endZ` tell where the K_L ended; `KL_seenInECL` works (76 %);
- `KS`: clear K_S peak in MC (173 of 234 `goodBelle` candidates in 0.49-0.50 GeV) and data (16 of 19). `KS_distanceSig` > 3 keeps 238 of 247 true K_S and drops 61 % of the rows: a good first cut offline.
  Half of the candidates share a track with a B candidate, so the comparison of the `mdstIndex` is needed.

**Test after the independent review (user, 2026-12-28, 2000 events each):** the new columns are filled, and all checks of `check_local_test.py` give 0 where they must. In MC the best D\* pair of the event has another D for
15 of 108 candidates with a pair (off-resonance data: 0 of 10). `L1Trigger`, `HighLevelTrigger` and `HLT_hadron` are 1 for all 128 MC candidates. The only errors in the logs were the missing payload `TTDOffsets`, fixed
afterwards with the `Signal` variable (section 2).

**Comparison of the photon cuts of the rest of event (DONE 2026-12-28, fine).** The same events with 0.05 GeV everywhere and with 0.08 / 0.05 / 0.06 GeV; off-resonance data. The four jobs
run in parallel. `--compare` matches the candidates and prints how many are lost or new, and the means of the number of photons, `roeEextra`, `roeMbc` and the K_L clusters:

```bash
mkdir -p ~/roe_test && cd ~/roe_test
S=/home/belle/zhangboy/inclusive_R_D/Recon_scripts
sed 's/^ROE_GAMMA_E = .*/ROE_GAMMA_E = (0.05, 0.05, 0.05)/' $S/3_Reconstruction_2611.py > old_cuts.py
basf2 old_cuts.py -i <MC file> -o mc_old.root -n 20000 > mc_old.log 2>&1 &
basf2 $S/3_Reconstruction_2611.py -i <MC file> -o mc_new.root -n 20000 > mc_new.log 2>&1 &
basf2 old_cuts.py -i <data file> -o data_old.root -n 20000 -- --data_type Data > data_old.log 2>&1 &
basf2 $S/3_Reconstruction_2611.py -i <data file> -o data_new.root -n 20000 -- --data_type Data > data_new.log 2>&1 &
wait
python3 $S/check_local_test.py --compare mc_old.root mc_new.root > compare.txt
python3 $S/check_local_test.py --compare data_old.root data_new.root >> compare.txt
```

Result (20000 events each): all 1105 MC and 173 data candidates are in both files, none lost or new. 14-19 % of the MC candidates and 10-21 % of the data candidates lose at least one photon. On average
0.18 of 8.8 photons are removed in MC and 0.14 of 7.6 in off-resonance data; `roeEextra` drops by 0.01 of 3 GeV. No candidate has more photons, and the number of tracks is the same. K_L clusters: 1-3 % fewer.

Check (`python3 check_local_test.py <files>` in `Recon_scripts` prints the numbers for most of these points):
- no ERROR or FATAL in the log; memory (`Maximum resident set size`) below 2 GB;
- the four trees and `event_counter/expNum` with 5000 entries; `isMC` = 1 (0 in data), `HLT_hadron` = 1 in data and not NaN in MC;
- `B0_roeEextra_my_mask`, `B0_nROE_Photons_my_mask` not zero, and similar to the present ntuples (a missing
  payload gives FATAL or ERROR, but in a file without `EventLevelClusteringInfo` all ROE photons are lost without an error);
- `ell_BFbrems_central_momScale` near 1 and not NaN;
- MC: the histogram in `photon_eff` is filled, not only at one value, with (almost) nothing in the underflow (the overflow is photons below 30 MeV without a weight, not in the ROE); entries above 1 are photons that the method cannot correct;
- MC: `B0_KSFWV3`, `B0_cosTBTO` and the other `my_mask` columns are not NaN, and equal those of a run with `PHOTON_EFF_TABLE = ''`; `B0_nROE_Photons_eff_mask` is never
  larger than `B0_nROE_Photons_my_mask`; compare time and file size of the two runs;
- tree `KS` is there in data and MC, with a K_S peak in `KS_M`, and `isSignal` = 1 in the peak (MC); share of the file size from the command below;
- MC: tree `MC_KL` is there, and `nKLcl_ROE`, `E_KLcl_ROE` are not NaN. Size of each tree, and of the K_L, `eff_mask` and decay text columns:
  `python3 -c "import ROOT as R; f=R.TFile('test_mixed_run1.root'); [print(t.GetName(), t.GetEntries(), 'entries', t.GetZipBytes(), 'bytes', sum(b.GetZipBytes() for b in t.GetListOfBranches() if 'KLcl' in b.GetName()), 'K_L', sum(b.GetZipBytes() for b in t.GetListOfBranches() if 'eff_mask' in b.GetName()), 'eff_mask', sum(b.GetZipBytes() for b in t.GetListOfBranches() if 'MCDecayString' in b.GetName()), 'text') for t in (f.Get(k.GetName()) for k in f.GetListOfKeys()) if t.InheritsFrom('TTree')]"`
- in signal and gap MC `mcB1_0_PDG` or `mcB2_0_PDG` is the generated D, D\* or D\*\*.

**Submission**, in the gbasf2 shell (section 4), with `Recon_scripts/submit_grid_2611.py`. It has the list of the 37 projects (names, collections, options) and submits one project per collection:

```bash
cd /home/belle/zhangboy/inclusive_R_D/Recon_scripts
python3 submit_grid_2611.py --check                 # do all collections exist, which experiments (34 in data?), luminosities
python3 submit_grid_2611.py test                    # only prints the commands of 7 small projects (one job each)
python3 submit_grid_2611.py test --submit           # gbasf2 shows a summary and asks before each project
python3 submit_grid_2611.py data --submit           # later: data, generic_run1, generic_run2, offres, signal, gap
```

- **The test projects take single files.** Most datasets are a whole experiment (`r00000`), so a project of one dataset would already be large.
- Names: `lm2611_v1_<sample>`, test projects `lm2611_t1_<sample>`. A name can be used only once, also after deleting the project: `--version v2` for the next try.
- **Data:** the script submits a copy with `DATA_TYPE = 'Data'` (folder `grid_2611/`, not in git; keep it, it is exactly what was submitted). A job whose files do not agree with the setting stops at once.
- **CPU time:** `--evtpersec` = events / (20 × seconds on KEKCC). From the test of 2026-12-28 (user time): 20000 / (20 × 101 s) = 9.9 for generic MC, 17.8 for off-resonance data. The script uses about half of it
  as a reserve for slower computers. On-resonance data, signal and gap MC are guesses: correct `EVTPERSEC` after the test projects. gbasf2 takes the average number of events per input **file**, not per job, so
  with two files per job (off-resonance data, `-n 2`, user) the value is halved once more.
- `--input_grouping size` keeps files of different campaigns in different jobs (the gbasf2 manual: jobs fail otherwise).
- The test project of the off-resonance MC takes a run of experiment 18: `Ecms` in the output must be 10.52 GeV, not 10.58 (section 4, fix of December 2025).
- The two B⁺ → D(\*)⁰η gap samples have no signal D⁺ and are not in the list.
- One small project of each kind first, then the rest.
- **Quota:** check `gb2_ds_quota` before each round (size of a test output × number of files). With a full quota jobs fail at the end and new projects are refused.
- **Download** with `gb2_ds_get <project>` as soon as a project is done, and check that all files arrived: the output on the grid can be deleted 3 months after the project
  ends. Then `gb2_ds_rm <project>`.
- Keep for the note: `recommendation.txt` with its date, the commit of the script, the collection names, and `b2file-metadata-show -a -s <one file per project>` before merging.

## 6. What has to be redone afterwards, in order

Everything that reads ntuples is run by the user. `T=BBbkg_weights/bbbar`; `TAG` = the new `tag` of `bbbar_settings.json`. It must contain `_CC+WC_` and end in `_fdtilt`, for
example `TAG=kinematic-3d_CC+WC_run1+run2_nominal_<new>_fdtilt`; then `TAG_CC=${TAG/_CC+WC_/_CC_}` and `TAG_WC=${TAG/_CC+WC_/_WC_}`. Scripts 7 and 8 find the other
files by these names.

| # | Step | Command | Before it, to watch |
|---|---|---|---|
| 0 | Files: trees, columns, processed events | layout below the table | one data file per run |
| 1 | Code changes | below, can be prepared now | |
| 2 | PID tables | `python3 scripts/1_create_PIDweights.py --runs run1` and `--runs run2` (in parallel), then `--check` | only if the PID cuts change or new tables are recommended. Is the slow-π⁰ table (`pi0_eff50_corr.csv`) valid for the new release and π⁰ selection? |
| 3 | Data / MC of the BDT inputs, choice of the inputs | `python3 scripts/6_BBbkg_diagnostics.py --inputs --tag CC+WC_e+mu_run1+run2_<new>` | without `--tag` the table of the old ntuples is overwritten. It shows the 17 present inputs, p\*_D and nROE: add other candidates to `utilities.training_variables` and `all_relevant_variables` first |
| 4 | BDT training sample | `Notebooks/2_create_BDTtrainingSet.ipynb` | |
| 5 | BDT training | `python3 scripts/4_LightGBM_Multiclass_Training.py -o multiclass` | new version name, or it overwrites the present BDT |
| 6 | Ntuples with BDT | `Notebooks/Plotting/1_Plot_BFBDT_sigMC.ipynb` | `utilities.py` and `bbbar_io.py` on the new BDT |
| 7 | SR cut (Part A) | `Notebooks/7_bdt_cut_optimization.ipynb` | set a new `CACHE` folder: the notebook reads old pickle files if they exist |
| 8 | Decay-mode tables | notebooks `3_Plot_norm_*`, `5_Plot_WC_*`, `6_Plot_BBbkg_*`: only the loading cells and the cell with `export_bbbar_decay_mode_tables`; then `scripts/tools/pdg_match.py`, `bbbar_model.py`, `plot_bbbar_composition_pies.py` | **do not run the section "D\* veto" of `3_Plot_norm_*`**: it plots data that stay closed until the user's go-ahead. `b_mode_pdg_table.csv` and the c files must come out the same |
| 9 | Continuum priors | `python3 scripts/5a_continuum_priors.py --cache <new file>` | the new SR cut is in `utilities.lgb_tight` **and** in the veto at the end of `comb_cut` (`bbbar_settings.json`), the same in both; it lies inside `utilities.lgb_loose` (else widen that and repeat step 6) |
| 10 | Tunings, in parallel | `python3 scripts/5_BBbkg_tuning.py`; `python3 scripts/5_BBbkg_tuning.py --regions CC-comb --pd-form mx --tag ${TAG_CC}`; the same with `WC-comb` and `${TAG_WC}` | |
| 11 | Control-region cut | in parallel: script 13 (`python3 scripts/13_BBbkg_cross_prediction.py --cc ${T}_tuning_${TAG_CC}.json --wc ${T}_tuning_${TAG_WC}.json`), which gives u, and the scans `python3 scripts/9_BBbkg_cut_scan.py --tuning ${T}_tuning_${TAG}_mx.json --comb 0.2 0.3 0.4 0.5 0.6 --sig-min none 0.05 0.1 0.15 0.2 0.3`, `python3 scripts/9_BBbkg_cut_scan.py --tuning ${T}_tuning_${TAG}_mx.json --fakeD 0.1 0.15 0.2 --continuum 0.1 0.2 0.5 --comb 0.5 --sig-min none 0.1 --tag ${TAG}_fakeD-cont`. Then the ranking: `python3 scripts/9_BBbkg_cut_scan.py --from-csv ${T}_cutscan_${TAG}_mx.csv ${T}_cutscan_${TAG}_fakeD-cont.csv --u <new u>` | the SR of the scan without the D\* veto region (code change). If the cut changes: new `comb_cut`, new `tag`, repeat 9, 10 and script 13 |
| 12 | In parallel | `python3 scripts/5b_BBbkg_c_propagation.py --tuning ${T}_tuning_${TAG}_mx.json`; `python3 scripts/10b_BBbkg_toys_b2luigi.py --tuning ${T}_tuning_${TAG}_mx.json --batch`; `python3 scripts/11_BBbkg_profile_scans.py --tuning ${T}_tuning_${TAG}_mx.json --batch`. After 5b and 10b: `python3 scripts/10_BBbkg_toys.py --merge --tuning ${T}_tuning_${TAG}_mx.json --nps ${T}_c_nps_${TAG}_mx.json` | accepted toy leftovers (`V1_ACCEPTED`) belong to the old tag |
| 13 | SR and D\* veto templates | `python3 scripts/7_BBbkg_sr_templates.py --tuning ${T}_tuning_${TAG}_mx.json --alternative ${T}_tuning_${TAG}_bins.json --nps ${T}_c_nps_${TAG}_mx.json --scan ${T}_cutscan_${TAG}_mx.csv` | **without `--scan` it takes the scan of the old ntuples**. Code changes before: templates of their own for the D\*\*ℓν (narrow, broad) and gap parts of comb, hadB, fake D and fake leptons, which then follow the D\*\*ℓν and gap parameters of the fit (b10-linked-test); the sideband candidates with ΔM in the D\* veto range, for step 2 of the fit (b10-nosplit) |
| 14 | WC-tight check | `python3 scripts/8_BBbkg_wc_tight_check.py --tuning ${T}_tuning_${TAG}_mx.json` (no data); then with `--open sidebands`, then `--open window` | the two openings only after a user decision, see below |
| 15 | Asimov fit (three steps, b10-nosplit) | `python3 scripts/15_RD_fit.py --templates ${T}_sr_templates_${TAG}_mx` | for data: center of the R(D\*) constraint of step 2 at the world average (not coded). Then the three cross-checks of b10-pause (log): without p\*_ℓ < 0.4 GeV, without the prior on broad + gap, tuned weights instead of c; to be coded. The K_L uncertainty becomes a parameter of the fit (now ε = ±10 %, added by hand; c3-provisional), its size from K_S and `MC_KL` |
| 16 | Gap templates, MCAmbulance, HAMMER | not coded yet | |

The truth files and the scripts in `scripts/mc_truth` do not read the ntuples and stay.

**File layout** (`<name>` = the new version name): data `Samples/Data/4S_<run>_<name>.root` and `offres_<run>_<name>.root`, one file per run; generic MC
`Samples/MC16rd/4S_<run>_<name>/*.root`, **only the six generic types** (every file in the folder is counted as generic MC, so never signal or gap files);
`Samples/MC16rd/offres_<run>_<name>/*.root`; signal MC `Samples/MC16rd/signal*_<name>.root`; gap samples in a folder of their own.

**Code changes of step 1** (not done yet):
- **Sample names.** `deimos` and `luna` are written into `bbbar_io.py`, scripts 5a and 6, and the defaults of eleven more scripts (5, 5b, 7-14, 10b): one place in
  `bbbar_settings.json` instead. They are also in the notebooks of steps 4, 6, 7, 8 (and `Plotting/2_`, `4_`, `3_fitting_cabinetry_2d_SR`), as input **and output** names: otherwise the
  new BDT is trained on the old ntuples and step 6 overwrites the present BDT files. Nothing notices a mix of old and new files today;
- **BDT version.** `v3` is fixed in script 4, `utilities.py` and `bbbar_io.py`, its 15 trees in `utilities.py`. Script 4 gets `v4` at once, the other two only after step 5, with the
  number of trees of the new model (step 3 still needs `v3`);
- **a new `tag`**, so that no old prior, tuning or toy is taken over;
- **luminosity factor** 0.25: fixed in `bbbar_io.py`, scripts 5a and 6, `utilities.py`, notebook 7 and the plotting notebooks; one value per run (section 4);
- **script 9** has to take the SR without the D\* veto region, like script 7 (`bbbar_io.split_dst_veto`);
- **truth columns:** a list of their own in `utilities.py`, read in step 6 and where the weights are computed. Without it step 6 drops them; in `all_relevant_variables`
  every script would load them;
- **PID tables:** the electron tables start at 0.3 GeV (`P_E` in `1_create_PIDweights.py`): an extra bin 0.2-0.3 GeV, before step 2;
- **photon efficiency:** MC reads the `_eff_mask` columns for the BDT inputs and the two ROE cuts; uncertainty from templates with and without `eff_mask` (user, 2026-12-27);
- **lepton ID (`LEPTON_PID_CUT` is 0.6):** every loader applies the lepton ID cut 0.9 and `nTightLep == 1` before the BCS (item 4 of section 1); both variables are not loaded today;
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
- **HAMMER:** τ amplitudes only for τ → ℓνν, πν and π⁻π⁻π⁺ν: for every other τ decay (ρν, π2π⁰ν, kaons, more pions) stop the decay tree at the τ. No amplitudes for
  D₁ → Dππ, D₁′ → D\*π, D₀\* → Dπ and the gap D\*\*: stop there too. Recompute the energy of light particles from
  the momentum and the PDG mass. q² alone (`B0_mcMomTransfer2`) is enough only for Dℓν, and it exists only for the matched B (0 for comb).
- Daughter codes are stored as float32: exact below 2²⁴ ≈ 1.7·10⁷, which covers every code in the B lines of the decay file (largest: 9030221).
- Why the ancestor-B variables: for 0.3-1.9 % of the neutral B candidates the flavor cannot be recovered from the daughters, and 34 final states have different BFs in the
  B⁰ and B̄⁰ blocks of the decay file; 3.5-6.5 % of the comb candidates have 7 non-photon daughters, so an eighth one could be hidden (`DECAY_TABLE_AND_PDG.md`,
  sections 2.2 and 3.2; `DECISIONS_LOG.md`, 1.11, 1.12, I13).

## 8. The D-ℓ angle as a BDT input (recommendation, 2026-12-08; data / MC check at step 3, decision after two trainings at step 5)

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
