# The gap modes

*Status: semileptonic samples ready, to be processed with the new release; τ samples do not exist yet. Last updated: 2026-12-28.
Technical version (sample list, weights, plan): [details/GAP_MC](details/GAP_MC.md).*

## 1. What is the gap?

The total rate of B → X_c ℓν is measured well. When we add up all known decays (D, D\*, D\*\*), something is missing. This missing part is called the *gap*. Nobody knows what
these decays are; the best guess is B → D(\*)ηℓν and D(\*)ππℓν.

They matter to us because the unseen η or pions add missing mass, so gap decays look like the signal. Together with the D\*\*ℓν decays they are the largest uncertainty of R(D⁺), 13 % ([SR_FIT](SR_FIT.md)).

## 2. What changes

| | Present MC | New samples |
|---|---|---|
| how the gap decays | particles spread evenly over the phase space | through a broad D\*\* resonance |
| gap with a τ | missing completely | included |
| rates | rough guess | recommended by the Belle II semileptonic group |

The working group asks for the new samples in the final analysis.

## 3. Where we are

- **ℓ = e, μ:** 12 samples exist with 10 million events each. They are processed together with all other MC ([NEXT_REPROCESSING](NEXT_REPROCESSING.md)). The four samples B⁺ → D(\*)⁰ηℓν give no D⁺ and can wait.
- **τ:** no samples for the present MC campaign are known. We have to ask the data-production contact of the working group.
- The working group is still updating the rates. They enter only as weights, so this does not delay the processing. The list is `Recon_scripts/gap_samples.json`.

## 4. How they will be used (proposal, not decided yet)

1. In the final fit the new samples replace the present gap template, and a new small template is added for the gap with a τ.
2. We compare the shape of the present and the new samples. The BB̄ model is not fitted again unless the difference is larger than the uncertainty that the model already has.
3. The mass shapes of the D\*\* (MCAmbulance) and the form factors (HAMMER) follow later as event weights.
