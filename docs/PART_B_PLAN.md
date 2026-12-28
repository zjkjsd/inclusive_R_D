# Part B: the BB̄ background

*Status: the model is final on the present ntuples; the work pauses until the new ntuples exist. Last updated: 2026-12-28.
Technical version (every step with its numbers and files): [details/PART_B_PLAN](details/PART_B_PLAN.md).*

## 1. The problem

In many selected events both the D and the lepton are real, but they do not come from one semileptonic decay:

- **comb:** the D comes from one B and the lepton from the other B;
- **hadB:** one B decays to two charm hadrons; one gives the D, the other one the lepton.

Together they are about 15,000 events in the signal region, against about 4,000 signal events. Their M²miss is broad and positive, like the signal.
An error in this background therefore goes straight into R(D⁺).

Other backgrounds have a data sample that shows them alone. This one does not. And its MC is not reliable: nearly half of all B decays in the MC do not come from the list of known decays, but are
filled in by the PYTHIA generator.

## 2. The idea

Correct the MC **decay by decay** instead of bin by bin. If the B decays are right, the background is right everywhere, also in the signal region that we may not look at.

1. **What is measured, we take from measurements.** Every B decay with a known rate is corrected to it ([DECAY_TABLE_AND_PDG](DECAY_TABLE_AND_PDG.md)).
2. **What is not measured, we fit.** A few physical parameters describe the rest, for example "how often does a B decay to charm in unknown ways" ([BBBAR_MODEL](BBBAR_MODEL.md)).
3. **Data fix the parameters** in two control regions ([BBBAR_FIT](BBBAR_FIT.md)).
4. **The tuned model predicts** the background in the signal region, with its uncertainty ([SR_FIT](SR_FIT.md)).

## 3. The regions

| Region | Charge | BDT cut | Use |
|---|---|---|---|
| CC-comb | correct | comb-like, outside the signal region | fit |
| WC-comb | wrong | the same | fit |
| WC-tight | wrong | that of the signal region | test only: opened once, at the end |
| signal region | correct | [Part A](PART_A_SR_CUT.md) | prediction, no data |

Wrong charge means that D and lepton have the same charge. Signal cannot do that, so these events are safe to look at.

## 4. The steps

| Step | What | Result |
|---|---|---|
| B1 | decay rates, model and fit code | done |
| B2 | which decays make the background? | mostly hadronic decays of the B that gives the D |
| B3 | what does the MC get wrong before tuning? | too many slow D, a sign of the PYTHIA decays |
| B4, B5 | which parameters, which fit variables? | p\*_D, p\*_ℓ and the angle between them |
| B6 | make the model describe the data | works; one tension between CC and WC remains |
| B7 | best cut for the control regions | comb probability > 0.4, signal probability > 0.05 |
| B8 | final fit, toys, uncertainties | 22 parameters |
| B9 | test in WC-tight | **passed** |
| B10 | hand the background to the final fit | works; pauses until the new ntuples exist |

## 5. How good is it?

- **The blind test passed.** In WC-tight the model predicted 30,025 (e) and 17,537 (μ) events. The data show 30,209 and 17,616, which is within 0.4 σ. The shapes agree too.
- **One weakness is known.** Fitted alone, each control region predicts the other one about 15 % wrong. We looked for the reason
  (fake D, D⁺ from a second charm quark, B⁰ mixing) and could exclude all three. So we carry it as an uncertainty of 4.8 % on the BB̄ background.
- **Effect on the result:** the uncertainty of the BB̄ background is one of the smaller parts of the error of R(D⁺) ([SR_FIT](SR_FIT.md)).

## 6. What is next

Nothing to run on the present ntuples. With the new ones the same recipe is repeated: decay table, fit, toys, WC-tight, final fit. The order and the commands are in
[details/NEXT_REPROCESSING](details/NEXT_REPROCESSING.md), section 6.
