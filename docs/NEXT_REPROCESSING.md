# The full reprocessing with `light-2611-makemake`

*Status: the script is ready for the local tests. Last updated: 2026-12-28. Technical version (all variables, samples, commands): [details/NEXT_REPROCESSING](details/NEXT_REPROCESSING.md).*

## 1. Why

- The new release brings better corrections for tracks and photons, and our lists of variables had gaps.
- The gap samples ([GAP_MC](GAP_MC.md)) have to be processed anyway, and ntuples of different releases must not be mixed.
- So all data and all MC are processed once more, **with one script and the same settings**: `Recon_scripts/3_Reconstruction_2611.py`.

## 2. What is new in the ntuples

| New | What it is for |
|---|---|
| looser lepton identification (0.6 instead of 0.9) | the events between 0.6 and 0.9 test the fake leptons in data |
| truth of both B decays, and the whole decay as text | gap modes, form factors, D\*\* mass shapes |
| K_L information and reconstructed K_S | Part C ([PART_C_KL](PART_C_KL.md)) |
| correction of the photon efficiency in the rest of event | the MC finds slightly more photons than the data |
| D\* veto region and its sidebands in ΔM; the best D\* pair of the candidate's own D | rate of random slow π⁰; how often the veto takes another D of the event |
| beam background, time since injection, trigger flags | comparison of run 1 and run 2, trigger efficiency |

## 3. What is still open

1. One short local test of the final version: columns were added after the independent review of 2026-12-28, which found no mistake in the script.
2. The latest versions of the data and MC collections.
3. One small grid project of each kind of sample. The local tests with generic MC and off-resonance data are fine; the other kinds are tested this way.
4. Energy cuts for photons per detector region: there is no recommendation, so the cut stays at 0.05 GeV everywhere unless decided otherwise.

## 4. Samples

Data on- and off-resonance, generic MC, off-resonance MC, signal MC and gap MC. The table of the collections and the setup of the grid are in
[details/NEXT_REPROCESSING](details/NEXT_REPROCESSING.md), section 4.

## 5. Test and submission

**Local tests**, in a basf2 shell on KEKCC (done 2026-12-28 for generic MC and off-resonance data; repeat them after a change of the script):

```bash
b2setup light-2611-makemake
cd <repository>/Recon_scripts
/usr/bin/time -v basf2 3_Reconstruction_2611.py -i <MC file> -o test_mixed_run1.root -n 5000
/usr/bin/time -v basf2 3_Reconstruction_2611.py -i <data file> -o test_data_run1.root -n 5000 -- --data_type Data
```

`python3 check_local_test.py test_mixed_run1.root test_data_run1.root` prints a summary for the checks. The most important ones (the full list is in [details/NEXT_REPROCESSING](details/NEXT_REPROCESSING.md), section 5):

- no ERROR or FATAL in the log, and memory below 2 GB;
- the energy and the number of photons in the rest of event are not zero and look like those of the present ntuples;
- the tree `KS` shows a K_S peak, and in the MC the trees and columns of the K_L are there;
- a data file without the option `--data_type Data` must stop at once.

**Submission**, in a gbasf2 shell, one project per collection, first one small project of each kind:

```bash
gbasf2 3_Reconstruction_2611.py -p <new name> -s light-2611-makemake -i <collection> --evtpersec <value>
```

- For data, set `DATA_TYPE = 'Data'` at the top of the script first.
- For signal and gap collections, add `--input_grouping size`.
- `--evtpersec` = events / (20 × seconds on KEKCC), measured with one whole file.

## 6. Afterwards

The whole analysis is repeated in this order. Commands and warnings for each step: [details/NEXT_REPROCESSING](details/NEXT_REPROCESSING.md), section 6.

1. Adapt the code: sample names, luminosities, new cuts.
2. Particle-identification tables, if the recommendations change.
3. BDT: choose the inputs, train, apply.
4. Signal region ([PART_A_SR_CUT](PART_A_SR_CUT.md)).
5. BB̄ model: decay table, control-region cut, fit, tests ([PART_B_PLAN](PART_B_PLAN.md)). The number of K_L comes before the fit ([PART_C_KL](PART_C_KL.md)).
6. Final fit with the MC expectation and its cross-checks ([SR_FIT](SR_FIT.md)).
7. Gap samples, D\*\* mass shapes and form factors.
