# Correcting the B decay rates to the measured ones

*Status: done; the table is run again with the new ntuples. Last updated: 2026-12-28. Technical version: [details/DECAY_TABLE_AND_PDG](details/DECAY_TABLE_AND_PDG.md).*

## 1. The problem

The MC generates B decays from a text file with several thousand lines, the *decay file*. Each line is one decay with its rate. Many rates are old, some are guesses and a few are wrong. We compared the
whole file with the world averages of the Particle Data Group (PDG 2026) and gave every line a correction:

> **c = measured rate / rate in the MC**, with the uncertainty of the measurement.

The decays that the file does not list are made by PYTHIA. They have no measured rate, so they get no c. The [model](BBBAR_MODEL.md) describes them with fitted parameters.

| Share of all B decays in the MC | B⁰ | B⁺ |
|---|---|---|
| in the file and corrected with a measurement | 45 % | 50 % |
| in the file, no usable measurement (c = 1, with a large uncertainty for hadronic decays) | 7 % | 7 % |
| made by PYTHIA | 48 % | 43 % |

## 2. Why it is not a simple division

The PDG and the decay file do not count in the same way. Three examples show the main rules.

1. **Direct match.** The PDG has exactly this decay. Then c is the ratio. Example: B⁺ → D̄₁⁰π⁺ has c = 0.78 ± 0.33.
2. **A measured total.** The PDG gives the rate of B⁺ → ψ(2S)K⁺π⁺π⁻, which includes the K⁺π⁺π⁻ from resonances. The file has separate lines for the resonances and one line for the rest.
   We subtract the resonances from the total, and only the remaining line gets the correction, here c = 0.67 ± 0.36. Otherwise the same decays would be counted twice.
3. **A product.** The PDG often gives only the rate of B → X Y times the rate of X → something. We divide by the rate of X in the file.

Special cases, such as misprints or measurements in a limited mass range, are decided by hand. Each one is listed with its reason in `Samples/dec/pdg_exceptions.json`.

## 3. Semileptonic and τ decays

These matter most, because they make the normalization, the signal and many backgrounds.

- **D, D\*, D\*\* with ℓν:** averages of the HFLAV group (2023).
- **τ decays:** measured or predicted ratio R times the corrected rate of the light-lepton decay.
- **Gap decays:** the values recommended by the Belle II semileptonic group ([GAP_MC](GAP_MC.md)).
- **Decays to two charm mesons, such as D\*\*D_s:** from LHCb results.

## 4. How the uncertainties are used

The corrections are fixed in the fit. Their uncertainties are varied together where they have a common origin: for example, one measurement can fix several lines. The result is a small set of nuisance
parameters for the final fit ([SR_FIT](SR_FIT.md)).

## 5. A by-product for Belle II

The comparison found lines that are wrong in the official decay file, such as decays with the wrong charm flavor or rates that are counted twice.
They are written up for the collaboration: [details/DECAY_FILE_ISSUES_FOR_BELLE2](details/DECAY_FILE_ISSUES_FOR_BELLE2.md).
A second note asks the semileptonic group about non-resonant B → Dπℓν: [details/SLME_NONRESONANT_DPILNU_NOTE](details/SLME_NONRESONANT_DPILNU_NOTE.md).
