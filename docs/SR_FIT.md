# The final fit: R(D⁺) and R(D\*)

*Status: works on the MC expectation (Asimov); no data have been used. Paused until the new ntuples exist. Last updated: 2026-12-28.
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
So they follow the fitted R(D⁺) and R(D\*).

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
| D\* veto region alone | fixed | ± 29 % |
| all regions together | **± 22 %** | ± 25 % |

What limits R(D⁺), each part in % (they add in quadrature only approximately):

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

**The message:** the data themselves are not the limit. The largest gains can come from the gap modes (new MC samples), from the random slow π⁰ (its rate can be measured with the new ntuples), and from more MC.

Not included yet: form factors, corrections for lepton identification and tracking, and K_L.

## 5. What is next

1. Repeat the fit with the new ntuples, and three cross-checks: without electrons and muons below 0.4 GeV, without outside knowledge of the gap size, and with the tuned weights on all components.
2. Fit the **data of the D\* veto region alone**, after an explicit go-ahead. The working group needs this result to permit the final fit.
3. The final fit of all regions.
