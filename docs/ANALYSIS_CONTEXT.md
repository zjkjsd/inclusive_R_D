# The measurement: R(D⁺) with inclusive tagging

*Last updated: 2026-12-28. Technical version (exact definitions, repository map, conventions): [details/ANALYSIS_CONTEXT](details/ANALYSIS_CONTEXT.md).*

## 1. What we measure and why

R(D) = BF(B → Dτν) / BF(B → Dℓν), with ℓ = e or μ. In the Standard Model the weak force couples to all leptons equally, so R(D) is
fixed by the masses and is known well: about 0.30. Several experiments measure R(D) and R(D\*) a little higher. A clear excess would be a sign of new physics.

We measure it with B⁰ → D⁻τν, where D⁺ → K⁻π⁺π⁺ and the τ decays to e or μ and two neutrinos. Many uncertainties cancel, because the signal Dτν and the normalization Dℓν have
the same visible particles: one D and one lepton.

## 2. Inclusive tagging

At Belle II the collision e⁺e⁻ → Υ(4S) makes exactly two B mesons. Most analyses reconstruct the second B completely, which works in less than 1 % of the events.
We do not. We take everything that is left in the event as the second B.

- **Gain:** a much higher efficiency.
- **Price:** the kinematics are less precise, and there are more backgrounds. We may combine a D and a lepton that do not belong together.

## 3. How to tell signal from normalization

The two decays differ only in the number of neutrinos: three in the signal, one in the normalization.

| Variable | Normalization Dℓν | Signal Dτν |
|---|---|---|
| **M²miss**, missing mass squared | near 0 (one neutrino has no mass) | broad and positive |
| **p_D_ℓ** = \|p\*_D\| + \|p\*_ℓ\| | high | lower, because the lepton comes from the τ |

The final fit uses the two-dimensional distribution of these variables ([SR_FIT](SR_FIT.md)).

## 4. What else is in the sample

| Component | What it is | How we control it |
|---|---|---|
| D\*ℓν, D\*τν | the D comes from a D\* whose slow pion or photon was missed | D\* veto region, where the slow π⁰ was found |
| D\*\*ℓν and gap modes | heavier charm states; part of them never measured | uncertainties in the fit, new MC samples ([GAP_MC](GAP_MC.md)) |
| fake D | a random Kππ combination; the largest background | D_M sidebands |
| continuum | e⁺e⁻ → qq̄, no B at all | data taken just below the Υ(4S) ("off-resonance") |
| **comb and hadB** | real D and real lepton, but not from one semileptonic B decay | **no clean sample exists: Part B builds a model** |
| fake leptons, fake tracks | a hadron identified as a lepton, a wrong track | Belle II particle-identification tables |

## 5. The steps

1. **Reconstruction** of D and lepton on the grid, with loose cuts.
2. **BDT** with four classes: signal, fake D, continuum, comb. One candidate per event is kept, the one with the best B vertex.
3. **Signal region:** a cut on the BDT outputs ([PART_A_SR_CUT](PART_A_SR_CUT.md)).
4. **Corrections of the MC:** first those of Belle II (track momenta, photons, particle identification), then our model of the BB̄ background
   ([PART_B_PLAN](PART_B_PLAN.md)), and one for K_L if it is needed ([PART_C_KL](PART_C_KL.md)).
5. **Fit** of R(D\*) in the D\* veto region, then of R(D⁺) and R(D\*) together ([SR_FIT](SR_FIT.md)).

## 6. Data

About 490 fb⁻¹: run 1 with 365 fb⁻¹ and a part of run 2 with 125 fb⁻¹. The generic MC (MC16rd) is four times larger. Everything will be processed
again with the release `light-2611-makemake` ([NEXT_REPROCESSING](NEXT_REPROCESSING.md)).

## 7. Blinding

- The data of the signal region are not looked at. All fits there use the MC expectation.
- The data of the D\* veto region are opened only after an explicit decision. The working group wants to see this fit first, before it permits the final one.
- The control regions and the D_M sidebands of the control regions are open.
