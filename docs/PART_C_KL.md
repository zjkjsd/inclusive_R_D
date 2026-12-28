# Part C: is the number of K_L in the MC right?

*Status: step C1 done, step C2 done on the present ntuples. Last updated: 2026-12-28. Technical version: [details/PART_C_KL](details/PART_C_KL.md).*

## 1. The problem

A K_L is a neutral kaon that lives long and usually leaves the detector without being seen. To us it looks like a neutrino: it adds missing mass. So a Dℓν event with a K_L in the other B moves toward the signal region of
M²miss. If the MC has too few or too many K_L, R(D⁺) comes out wrong.

There are hints that the MC is not right. Belle II needed about 30 % more K_L from hadronic B decays in its B → Kνν̄ analysis. The measured rate of neutral kaons in B decays points the other way: 16 ± 5 % fewer than in
the MC. So we test both directions.

K_L come from every component of the sample, not only from the BB̄ background. So a correction has to apply to the whole MC.

## 2. The three steps

| Step | Question | Status |
|---|---|---|
| **C1** | Would a plausible error of the K_L number matter for R(D⁺)? | done: **yes** |
| **C2** | What do the data say about the number of K_L? | first answer: right on average, ε = +1 ± 4 %; final answer with the new ntuples |
| **C3** | Correct the MC, or assign an uncertainty | for now: ±10 % on the number of K_L, no correction |

## 3. C1: it matters

We changed the number of K_L in the MC by a fraction ε, repeated the tuning of the BB̄ model, and fitted R(D⁺) and R(D\*).

| Change of the K_L number | Shift of R(D⁺) | Shift of R(D\*) |
|---|---|---|
| −20 % | −8.5 % | −8.9 % |
| +30 % | +15 % | +15 % |
| *expected total error, for comparison* | *22 %* | *25 %* |

We had agreed before that a shift above one third of the total error is too large to ignore. Both changes are above it. The shift comes mostly from comb and hadB, which contain more K_L than the other components.

**The goal for C2 follows from this:** knowing the number of K_L to 16 % is enough.

## 4. C2: what do the data say?

**First run (2026-12-28).** We added ε as one more parameter to the BB̄ fit in the control regions. The result is ε = +8 ± 3 %, but it cannot be used: different parts of the data want different values
(fake D +23 ± 5 %, real D from BB̄ −10 ± 5 %). A real K_L effect would be the same everywhere. The likely reason is that this fit did not contain M²miss, the variable in which a K_L is visible.

**Second run (2026-12-28).** The same fit in M²miss and p_D_ℓ, the variables of the final fit: **ε = +1 ± 4 %**. On average, the MC has the right number of K_L. A common change of −20 % or +30 % is excluded.

One question stays open. The parts of the data agree only barely, and if we use only the shapes, fake D wants more K_L (+13 ± 6 %) and real D from BB̄ fewer (−26 ± 7 %). So the number may be right on average but wrong for single sources.
The present ntuples cannot tell, because they do not store where a K_L comes from.

**What it means for R(D).** Until the new ntuples are ready we use an uncertainty of ±10 % on the number of K_L and no correction. It moves R(D⁺) and R(D\*) by about 5 %, one fifth of their expected errors.

**With the new ntuples** there is a more direct way. A neutral kaon becomes a K_S or a K_L with equal probability, and K_S → π⁺π⁻ can be seen. Counting K_S in data and MC gives the number
of K_L. The new reconstruction script stores the K_S for this purpose.

## 5. C3: how the result is used

Either one correction for all MC, applied before the BB̄ tuning like the particle-identification weights, or an uncertainty on all templates of the final fit.
What the K_L does in the calorimeter is a separate question. The new ntuples store the needed information.
