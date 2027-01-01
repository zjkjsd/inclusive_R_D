# The final fit: R(D⁺) and R(D\*)

*Status: works on the MC expectation (Asimov); no data have been used. Paused until the new ntuples exist. Last updated: 2027-01-01.
Technical version: [details/BBBAR_FIT](details/BBBAR_FIT.md), sections 7.4 and 7.5. Code: `scripts/15_RD_fit.py`.*

## 1. What is fitted

The number of events in bins of M²miss and p_D_ℓ, for e and μ, in three regions at the same time:

| Region | What it gives |
|---|---|
| **signal region** | R(D⁺) |
| **D\* veto region** (the D and a slow π⁰ form a D\*) | R(D\*) |
| **D_M sidebands** | size and shape of the fake D |

R(D⁺) and R(D\*) are free parameters of the fit, so they come out directly with their errors. The number of signal events in the fit is

> signal = (fitted number of Dℓν) × R(D⁺) × (ratio of the efficiencies from the MC).

**Why R(D\*) has to be in the fit.** B → D\*τν with a missed slow pion looks almost like the signal. Its size cannot be guessed, but the D\* veto region measures it.

**Why τ decays inside the backgrounds matter.** Some fake D, comb and hadB events also contain a B → Dτν or D\*τν decay. If R(D⁺) is larger in nature, these events are more frequent too.
So they follow the fitted R(D⁺) and R(D\*). For the Dℓν and D\*ℓν decays inside the backgrounds this is not needed: if they are 5 % more frequent, the results move by less than 1 % (tested).

### The three steps

| Step | What is fitted (always with the sidebands) | Result | Why |
|---|---|---|---|
| 1 | D\* veto region alone | R(D\*) | the working group needs it before the final fit |
| 2 | signal region + D\* veto region **as one region** | R(D⁺) | cross-check: the slow π⁰ is not used |
| 3 | all regions, each on its own | **R(D⁺) and R(D\*)** | the main result |

Without the split, step 2 cannot measure R(D\*). It takes the world average, 0.280 ± 0.011 ([HFLAV 2026](https://hflav-eos.web.cern.ch/hflav-eos/semi/ichep26/html/RDsDsstar/RDRDs.html)).
If steps 2 and 3 agree, the treatment of the slow π⁰ can be trusted. Step 2 uses the signal region, so on data it can only run together with step 3.

## 2. Expected events in the signal region

| Component | Events | Share |
|---|---|---|
| Dℓν (normalization) | 93,400 | 38 % |
| fake D | 59,300 | 24 % |
| D\*ℓν | 36,500 | 15 % |
| D\*\*ℓν and gap modes | 25,600 | 11 % |
| comb + hadB | 15,400 | 6 % |
| continuum, fake leptons, fake tracks | 8,100 | 3 % |
| **Dτν (signal)** | **4,000** | **1.6 %** |
| D\*τν, D\*\*τν | 1,600 | 0.6 % |

## 3. Main choices

- **Fake D from data.** Each bin has its own free factor, fixed by the sidebands. The MC gives only the ratio between window and sidebands, with an uncertainty of 10 % on its slope.
- **D\*\*ℓν and gap modes** have three parameters: the size of the narrow states (12 %), the size of the broad states and the gap (a factor of 1.9), and a shape.
- **BB̄ background** from the tuned model, with the 18 uncertainties that matter.
- **Random slow π⁰:** a wrong π⁰ can move an event into the D\* veto region. The fit may move events between the two regions with their sum fixed.

## 4. Expected precision (MC only)

| Fit | R(D⁺) | R(D\*) |
|---|---|---|
| Step 1: D\* veto region alone | fixed | ± 29 % |
| Step 2: no split in ΔM | ± 28 % | world average |
| Step 3: all regions together | **± 22 %** | ± 25 % |

Step 2 has no uncertainty from the slow π⁰, but it is less precise: without the split, the D\*\*ℓν and gap modes (23 %) and the fake D (22 %) are harder to tell from the signal.

What limits step 3, each part in %. A part is what the total error loses, in quadrature, when its source is known perfectly. "Data statistics" is different: it is the error that is left when **all** systematic parameters and the MC are known perfectly. The parts are correlated and do not add up.

| Source | R(D⁺) | R(D\*) |
|---|---|---|
| D\*\*ℓν and gap modes | 13 | 8 |
| random slow π⁰ | 13 | 15 |
| MC statistics | 10 | 11 |
| fake D: statistics of the sidebands | 9 | 21 |
| fake D: slope of the ratio window / sidebands | 8 | 14 |
| data statistics | 8 | 9 |
| BB̄ background: transfer | 7 | 7 |
| efficiency of the slow π⁰ | 6 | 5 |
| BB̄ background: model | 4 | 6 |
| fake leptons, fake tracks, continuum | 4 | 5 |
| D\*\*τν | 1.5 | 1.4 |

**The message:** most of the error is statistical. It is much larger than 8 % because the same data must also determine the backgrounds: the fake D in every bin, the size of the gap modes, the rate of random slow π⁰.
With twice the data and twice the MC the error on R(D⁺) would fall from 22 % to about 16 %, with four times to about 13 % (estimate).

More data, more MC, and outside knowledge of the gap modes (new MC samples) and of the random slow π⁰ (its rate in the new ntuples) all help.

Not included yet: form factors, corrections for lepton identification and tracking, and K_L.

## 5. What is next

1. Repeat the fit with the new ntuples, and three cross-checks: without electrons and muons below 0.4 GeV, without outside knowledge of the gap size, and with the tuned weights on all components.
   The D\*\*ℓν and gap decays inside the backgrounds then get templates of their own, so that the same decay has the same rate everywhere.
2. Fit the **data of the D\* veto region alone**, after an explicit go-ahead. The working group needs this result to permit the final fit.
3. The final fit of all regions, with step 2 as a cross-check.
