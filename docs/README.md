# Documentation: start here

This folder explains the measurement of R(D⁺) with inclusive tagging at Belle II: the physics idea of each part, what we found, and what is next.
Every page here is short. The complete technical record is in [details/](details/README.md).

*Last updated: 2026-12-28.*

## The analysis in one minute

We measure how often a B⁰ decays to D⁻τν compared with D⁻ℓν (ℓ = e, μ). This ratio, R(D⁺), tests whether the weak force treats the τ like the lighter leptons.
We see only the D (as K⁻π⁺π⁺) and the lepton. The other B of the event is not reconstructed. This gives many events, but also large backgrounds, and most
of the work goes into knowing these backgrounds well enough.

```mermaid
flowchart LR
    A["<b>Part A</b><br/>choose the signal region<br/>DONE"] --> B["<b>Part B</b><br/>model of the BB̄ background<br/>model DONE"]
    B --> F["<b>Fit</b><br/>R(D⁺) and R(D*)<br/>tested on MC"]
    C["<b>Part C</b><br/>are K_L simulated well enough?<br/>IN PROGRESS"] --> F
    G["<b>Gap modes</b><br/>unmeasured semileptonic decays<br/>samples ready"] --> F
    R["<b>Reprocessing</b><br/>new release for all data and MC<br/>NEXT"] --> A
```

**Where we are.** The whole chain works once from start to end on the present ntuples. All data and MC will now be processed again with a new Belle II
release, and the chain is repeated on them. So the numbers in these pages are a rehearsal: they show that the method works, they are not results.

## What to read

| Page | Question it answers |
|---|---|
| [ANALYSIS_CONTEXT](ANALYSIS_CONTEXT.md) | What do we measure, how, and what are the backgrounds? **Read this first.** |
| [PART_A_SR_CUT](PART_A_SR_CUT.md) | How is the signal region chosen? |
| [PART_B_PLAN](PART_B_PLAN.md) | Why does the BB̄ background need its own model, and how do we know it works? |
| [BBBAR_MODEL](BBBAR_MODEL.md) | What is in the model, and what does each of its parameters mean? |
| [DECAY_TABLE_AND_PDG](DECAY_TABLE_AND_PDG.md) | How are the B decay rates of the MC corrected to the measured ones? |
| [BBBAR_FIT](BBBAR_FIT.md) | How is the model fitted to data, and how is it tested? |
| [SR_FIT](SR_FIT.md) | How does the final fit give R(D⁺), and what limits its precision? |
| [PART_C_KL](PART_C_KL.md) | Does a wrong number of K_L in the MC bias R(D⁺)? |
| [GAP_MC](GAP_MC.md) | What are the gap modes, and which samples replace the guess in the MC? |
| [NEXT_REPROCESSING](NEXT_REPROCESSING.md) | What changes with the new release, and what has to be run? |
| [NEXT_SESSION](NEXT_SESSION.md) | Where does the work stand today, and what are the working rules? |

For more on any topic, open the file of the same name in [details/](details/README.md). Why something was decided: [details/DECISIONS_LOG](details/DECISIONS_LOG.md).

## Words used on every page

| Word | Meaning |
|---|---|
| SR | signal region, the events used to measure R(D⁺). Its data are not looked at |
| D\* veto region | events in which the D and a slow π⁰ form a D\* (0.135 < ΔM < 0.145 GeV). Kept apart from the SR and used to measure R(D\*) |
| control region | a selection with little signal, where data may be compared with the MC |
| comb | background: the D and the lepton are real, but come from the two different B |
| hadB | background: both come from one B that decayed hadronically; the lepton is from a second charm decay |
| BB̄ background | comb + hadB, the subject of Part B |
| fake D | the Kππ combination is not a real D |
| D_M window, sidebands | Kππ mass at the D peak (1.855-1.885 GeV), and beside it (below 1.85 or above 1.9 GeV), where only fake D are left |
| M²miss | missing mass squared: the mass of what was not seen, in our events mainly neutrinos |
| p_D_ℓ | momentum of the D plus momentum of the lepton, in the center-of-mass frame |
| rest of event | all tracks and photons that are not part of the D and the lepton |
| CC, WC | correct charge (D and lepton of opposite charge, as in the signal) and wrong charge |
| nuisance parameter | a parameter of the fit that stands for a systematic uncertainty |
| Asimov fit | a fit to the MC expectation itself. It gives the expected precision without looking at data |

**A note on old references.** Files written before 2026-12-28 (JSON outputs, notebooks, the log) may say "`docs/X.md`, section N". That text is now in `docs/details/X.md`, with the same section number.
