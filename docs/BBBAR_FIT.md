# Fitting the BB̄ model to data, and testing it

*Status: final on the present ntuples. Last updated: 2026-12-28. Technical version (likelihood, code, all runs): [details/BBBAR_FIT](details/BBBAR_FIT.md).
What the parameters mean: [BBBAR_MODEL](BBBAR_MODEL.md).*

## 1. The fit

We compare data and weighted MC in the two control regions, CC-comb and WC-comb, and change the 22 parameters until they agree.

- **Variables:** momentum of the D, momentum of the lepton, and the angle between them. M²miss and p_D_ℓ, the variables of the final fit, are left out on purpose, so they can serve as a test.
- **Samples:** e and μ, D_M window and D_M sidebands, all fitted together. The sidebands fix the fake D, and off-resonance data fix the continuum.
- **Outside knowledge** enters as a soft constraint (a prior), for example the 5 % uncertainty of the semileptonic rates.
- **The limited MC statistics** are part of the likelihood.

## 2. What the data taught us

The MC has far too many slow D from PYTHIA decays. Before this was understood, the fit tried to repair it with wrong decay rates. A smooth correction of the D momentum in PYTHIA decays (two parameters)
solves it. Similarly, the fake D needs a small slope in its momentum.

## 3. The tests

Five tests, from easy to hard. Their limits were fixed before looking at the result.

| Test | Question | Result |
|---|---|---|
| V1 | Does the fit give back the input when it is run on toy data? | passed |
| V2 | Does the model describe the distributions it was fitted to? | passed in 7 of 8 samples. One is just below the limit (muons in the CC-comb window, p = 0.005) and was accepted |
| V3 | Does it describe variables that were not in the fit? | 30 of 40. The failures are understood or small, and were accepted one by one |
| V4 | Does one control region predict the other one? | **no**, about 15 % off |
| V5 | Does it predict WC-tight, a region never used before, with the BDT cut of the signal region? | **passed**, within 0.4 σ |

**What V4 means.** CC-comb alone wants fewer unmeasured hadronic decays than WC-comb. Both regions are described when they are fitted together, but something small is missing in the model. We tested three
explanations (the fake D, D⁺ from a second charm quark, B⁰ mixing), and none works. So the disagreement becomes an uncertainty.

## 4. From the control regions to the signal region

The signal region contains nearly the same mixture of decays as CC-comb, so most errors of the model cancel. What can remain:

| Uncertainty of the BB̄ background in the signal region | Size (e / μ) |
|---|---|
| fitted parameters and measured decay rates | 1.6 % / 2.3 % |
| transfer from the control regions (from V4) | 4.8 % |
| tails of M²miss | 5 % at low, 8 % at high values |

The transfer uncertainty is the disagreement found in V4, scaled down: the signal region is much more similar to CC-comb than WC-comb is.

## 5. What is left

- Electrons with very low momentum (0.2-0.4 GeV) are more frequent in data than in the model. The final fit will be repeated without them as a check.
- With the new ntuples the fit and all tests are run again.
