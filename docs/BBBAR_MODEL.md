# The model of the BB̄ background

*Status: final on the present ntuples. Last updated: 2026-12-28. Technical version (every class, prior and formula): [details/BBBAR_MODEL](details/BBBAR_MODEL.md).
Why we need this model: [PART_B_PLAN](PART_B_PLAN.md).*

## 1. The idea

Every simulated BB̄ event contains two B decays. We know from the MC truth which ones they are. Each decay gets a weight that corrects how often the MC makes it,
and the event gets the product:

> **weight of the event = weight of the first B decay × weight of the second B decay**

The weight follows the decay, not the region or the bin. So the same correction works in the control regions and in the signal region.

## 2. Three kinds of B decay

| Kind | Example | Its weight |
|---|---|---|
| **measured** | B⁰ → D⁻π⁺ | measured rate / rate in the MC. Not fitted ([DECAY_TABLE_AND_PDG](DECAY_TABLE_AND_PDG.md)) |
| **semileptonic** | B → D\*ℓν, B → D\*\*ℓν | measured rate / rate in the MC, times one common factor for the well-known decays and one for the poorly known ones |
| **unmeasured hadronic** | B → D + several pions | a few fitted parameters. These decays come mostly from PYTHIA |

What makes the background: the B that gives the D decays hadronically in more than 90 % of the cases. The B that gives the lepton decays hadronically in about two thirds of the cases in the
signal region and in CC-comb (the lepton then comes from a charm decay). In WC-comb it is mostly semileptonic. This is why the two control regions together
can separate the hadronic from the semileptonic decays.

## 3. The parameters

The fit has 22 free parameters. Ten describe the B decays:

| Parameter | Physics question | Data say |
|---|---|---|
| N₁ | How often does a B decay to one charm hadron in unmeasured ways? | 0.76 ± 0.03 of the MC |
| N₂ | The same for decays with two charm quarks | 0.64 ± 0.04 of the MC |
| ε | How often does the "other" D appear, D⁰ instead of D⁺? PYTHIA alone never does this | 0.08 ± 0.04 |
| a | How many particles are in a PYTHIA decay? | fewer: −0.18 ± 0.07 |
| pd_kt, pd_beta | How fast is the D in a PYTHIA decay? | faster: PYTHIA makes far too many slow D |
| r_SL | Rate of the well-known semileptonic decays | 1.09 ± 0.01 |
| r_bg | Rate of the broad D\*\* and gap decays | 0.36 ± 0.03 |
| k_dds | Do the gap decays contain a D or a D\*? | almost only D\* |
| s_gap | Is the momentum in gap decays spread evenly or through a resonance? | in between: 0.38 ± 0.19 |

The other twelve describe what else is in the control regions: four sizes of the continuum, and four sizes and four momentum slopes of the fake D.

These are effective numbers. For example, r_bg = 0.36 does not mean that the gap decays are three times rarer in nature: it also absorbs what is wrong
in the way the MC simulates them. The new gap samples ([GAP_MC](GAP_MC.md)) will change it.

## 4. Why 22, and not more or fewer

- **One number for everything.** A parameter is the same for e and μ, for B⁰ and B⁺, for both runs and for both control regions.
- **Not fewer:** each parameter was removed once as a test. The description of the data then gets clearly worse or the prediction for the signal region moves. The one close case is s_gap.
- **Not more:** seven other parameters could not be measured with our data and did not change the signal region. They are fixed at their best outside value.

The full table with the reason for each parameter: [details/BBBAR_MODEL](details/BBBAR_MODEL.md), "Why these 22 parameters".

## 5. What the model does not do

- It does not change the detector simulation. A wrong number of K_L is the subject of [PART_C_KL](PART_C_KL.md).
- It does not contain form factors or the mass shapes of the D\*\*. These come later as event weights (HAMMER and MCAmbulance).
- With tuned weights the known decays do not add up to exactly 100 % of all B decays. This is accepted, because only the rates of the decays in our sample matter.
