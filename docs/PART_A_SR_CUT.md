# Part A: choosing the signal region

*Status: done on the present ntuples, to be repeated on the new ones. Last updated: 2026-12-28. Technical version: [details/PART_A_SR_CUT](details/PART_A_SR_CUT.md).*

## Goal

The BDT gives every candidate four probabilities: signal, fake D, continuum and comb. Part A decides where to cut on them. A tight cut
removes background but also signal; a loose cut keeps signal but lets in background that we do not know perfectly.

## The idea

The best cut is not the one with the best statistics alone. A background that the MC describes badly hurts more than its number of events says. So the quantity
we minimize is the expected relative error of the signal yield, and it includes three parts:

1. the **statistical** error;
2. the uncertainty of the **size** of each background, measured as data / MC in control regions;
3. the uncertainty of its **shape**, measured in the same way.

The control regions are the D_M sidebands for fake D and the off-resonance data for continuum. To avoid choosing a lucky fluctuation, the cut is optimized on one half of the
MC and checked on the other half.

## Result

> `sig_prob > 0.52` and `fakeD_prob < 0.13` and `continuum_prob < 0.11`

No cut on the comb probability is needed. In the code this cut is `lgb_tight`.

| | |
|---|---|
| Signal compared with the old cut | 22 % more |
| Expected error of the signal yield | 15.7 % (statistics 11.8, size 9.8, shape 3.1) |
| data / MC in the D_M sidebands at this cut | 1.000 ± 0.004 |
| data / MC off-resonance at this cut | 1.07 ± 0.03 |

The 15.7 % is a simple estimate used to compare cuts. It is not the precision of R(D⁺); that comes from the full fit ([SR_FIT](SR_FIT.md)).

Since 2026-12-26 the D\* veto region (0.135 < ΔM < 0.145 GeV) is no longer part of the signal region. It is fitted as a region of its own.

## What is left

- Repeat the choice with the new BDT and the new ntuples.
- Check that the BDT cut does not create a false peak in the background, and that data / MC does not change with the BDT output.
- Now that the full fit exists, use the expected error of R(D⁺) itself as the final criterion.
