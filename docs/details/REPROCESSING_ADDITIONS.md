# Additions to the new reconstruction script

Last updated: 2026-12-27. Status: **items 1-4 are in the script (2026-12-27)**. Written against `Recon_scripts/3_Reconstruction_2611.py` of commit
340a0fb. Tested with the stand-ins for basf2 only, nothing was run with basf2.

| # | Change | Status |
|---|---|---|
| 1 | Electron momentum cut after the brems correction | AGREED (user, 2026-12-27), IMPLEMENTED |
| 2 | Photon efficiency correction of the ROE | AGREED (user, 2026-12-27), IMPLEMENTED, tested on 5000 MC events and kept as it is; one addition: a weight ≤ 0 (possible outside the range of the table) leaves the photon in |
| 3 | Fourth daughter of the D\*\* | AGREED (user, 2026-12-27), IMPLEMENTED |
| 4 | Full generated decay as text | AGREED (user, 2026-12-27) after the size test (3.2 % of the file), IMPLEMENTED (`MC_DECAY_TEXT = True`) |

## 1. Electron momentum cut after the brems correction

In the `e+:uncorrected` list, change `[p>0.3]` to `[p>0.2]`. Directly after `ma.correctBrems(...)`, add:

```python
    ma.applyCuts('e+:goode', 'p > 0.3', path=main_path)
```

The PID tables start at 0.3 GeV: `P_E` needs an extra bin 0.2-0.3 GeV. Compare the output size of one file with both cuts.

## 2. Photon efficiency correction of the ROE (MC only): a second ROE mask, `eff_mask`

The correction belongs to each single ROE photon. It is not an event weight: a lost ROE photon keeps the event and shifts `roeMbc`,
`roeDeltae`, `cosTBTO` and the KSFW moments. So a true ROE photon is dropped at random with probability 1 - data/MC efficiency, and these
variables are computed a second time. `my_mask` does not change. Offline, MC uses the `_eff_mask` columns for the BDT inputs and the two ROE
cuts; data keep `my_mask`, which already has the photon energy bias correction.

a) With the settings at the top, add:

```python
# photon efficiency correction of the ROE, MC only: second ROE mask eff_mask, '' = off
PHOTON_EFF_TABLE = 'PhotonEfficiencyDataMCRatio'
```

b) Directly after `stdPhotons.stdPhotons(...)`, before `gamma_cut`, add:

```python
    use_eff = is_mc and PHOTON_EFF_TABLE != ''
    if use_eff:
        eff_w = f'extraInfo({PHOTON_EFF_TABLE}_Weight)'
        ma.addPhotonEfficiencyRatioVariables(['gamma:base'], PHOTON_EFF_TABLE, path=main_path)
        ma.variablesToExtraInfo('gamma:base', {'random': 'effRandom'}, path=main_path)
        ma.variablesToHistogram('gamma:base', [(eff_w, 200, 0.8, 1.2)], filename=output_file, directory='photon_eff', path=main_path)
```

c) Replace the line `roe_mask1 = ('my_mask',  loose_track, loose_gamma)` with:

```python
    roe_masks = [('my_mask',  loose_track, loose_gamma)]
    roe_tight = {'my_mask': tight_gamma}
    if use_eff:
        # only photons matched to a true photon; a weight above 1 cannot be applied this way and leaves the photon in
        roe_masks.append(('eff_mask', loose_track, loose_gamma))
        roe_tight['eff_mask'] = tight_gamma + f' and [[ifNANgiveX(mcPDG, 0) != 22] or \
                    [ifNANgiveX(extraInfo(effRandom), 0) < ifNANgiveX({eff_w}, 1)]]'
```

d) For all four lists (`B0:De`, `B0:Dmu`, `B0:wc_De`, `B0:wc_Dmu`), use every mask:

- `appendROEMasks`: `[roe_mask1]` becomes `roe_masks`
- `updateROEUsingV0Lists`: `mask_names='my_mask'` becomes `mask_names=list(roe_tight)`
- `updateROEMask` and `buildContinuumSuppression` become loops, for example:

```python
    for mask, gamma_selection in roe_tight.items():
        ma.updateROEMask("B0:De", mask, tight_track, gamma_selection, path=main_path)
    for mask in roe_tight:
        ma.buildContinuumSuppression(list_name="B0:De", roe_mask=mask, path=main_path)
```

`TagV` and the `applyCuts` after it stay on `my_mask`.

e) With two masks, basf2 needs the mask name in every continuum suppression variable, otherwise it returns NaN.

- In the 17 KSFW aliases, add `my_mask`: `KSFWVariables(mm2)` becomes `KSFWVariables(mm2, my_mask)`, and so on.
- Take `R2`, `thrustBm`, `thrustOm`, `cosTBTO` and `cosTBz` out of `CSVariables`. After that list, add (the branch names stay the same):

```python
    CS_named = []
    for name in ('R2', 'thrustBm', 'thrustOm', 'cosTBTO', 'cosTBz'):
        vm.addAlias(f'B0_{name}', f'{name}(my_mask)')
        CS_named.append(f'B0_{name}')
    # the same ROE quantities with the photon efficiency correction, branches B0_..._eff_mask
    eff_vars = []
    if use_eff:
        ksfw = {i + 2: name for i, name in enumerate(['mm2', 'hso00', 'hso01', 'hso02', 'hso03', 'hso04', 'hso10', 'hso12', 'hso14',
                                                      'hso20', 'hso22', 'hso24', 'hoo0', 'hoo1', 'hoo2', 'hoo3', 'hoo4'])}
        eff = {f'KSFWV{i}': f'KSFWVariables({name}, eff_mask)' for i, name in ksfw.items()}
        eff.update({name: f'{name}(eff_mask)' for name in ('R2', 'thrustOm', 'cosTBTO', 'roeMbc', 'roeM', 'roeDeltae', 'roeEextra', 'nROE_Photons')})
        eff.update({f'CMS_{name}': f'useCMSFrame({name}(eff_mask))' for name in ('roeE', 'roeP')})
        for name, var in eff.items():
            vm.addAlias(f'B0_{name}_eff_mask', var)
            eff_vars.append(f'B0_{name}_eff_mask')
```

- In the four `candidate_..._vars`, `event_vars +` becomes `event_vars + CS_named + eff_vars +`.

Check first that the global tag has the table, for experiments 12-26 and 30-35:

```bash
b2conditionsdb iov performance_release08_20261126 | grep PhotonEfficiencyDataMCRatio
```

In the local test on MC:

- the histogram in `photon_eff` is filled, and not only at one value; entries above 1 are photons that this method cannot correct
- `B0_KSFWV3`, `B0_cosTBTO` and the other `my_mask` columns are not NaN and equal those of a run with `PHOTON_EFF_TABLE = ''`
- `B0_nROE_Photons_eff_mask` is never larger than `B0_nROE_Photons_my_mask`
- compare the running time and the output size with and without the second mask (27 more columns per tree)

**Result of the test (user, 2026-12-27; 5000 generic MC events): `eff_mask` stays as it is, MC only.**

- The mean weight of the true ROE photons is 0.988. The mask drops 1.6 % of them where 1.2 % would be right, because weights above 1 (mostly at 0.05-0.2 GeV) cannot be applied.
- Uncertainty: templates with and without `eff_mask`.
- The overflow of the `photon_eff` histogram is photons below 30 MeV without a weight. The ROE energy cut removes them.

## 3. Fourth daughter of the D\*\*

In `TRUTH_TREE`, after the line `((0, 2), ('PDG', 'p4'))`, add (10 more columns):

```python
    ((0, 3),    ('PDG', 'p4')),                  # photon of D** -> D(*) pi pi gamma (PHOTOS)
```

## 4. The full generated decay as text

Branch `__MCDecayString__` in the four candidate trees. In the script behind the setting `MC_DECAY_TEXT` (on), in the block `if is_mc:` that fills `K_L0:mc`, before the decay trees:

```python
        ma.printMCParticles(onlyPrimaries=True, maxLevel=-1, suppressPrint=True, storeCompact=True, path=main_path)
```

**Size test (user, 2026-12-27):** the text is 3.2 % of the output of a 5000-event MC file, so it is on. The text is stored once per candidate.
In the first test with the tree `KS` it was 8.9 %, most of it in `KS` and `MC_KL`; there it is now cut to one level (2026-12-28), because these trees can be joined by event. Do not use `--printMCDecayTree`: it replaces the short text by the long one.

## Tests, `scripts/tests/test_reconstruction.py`

- `test_data_and_mc`: 172 becomes 182 (item 3)
- `recon_calls`: `settings.setdefault('PHOTON_EFF_TABLE', '')` before the file is opened (item 2); add a test with the table on: every
  `B0_..._eff_mask` branch is in the four MC trees and in no data tree
- `test_settings`: with `MC_DECAY_TEXT` on there is exactly one more call, in MC only (item 4)
