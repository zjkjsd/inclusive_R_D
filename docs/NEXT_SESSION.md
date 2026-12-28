# Prompt for the next session

*Naming: parts, steps, pieces, regions and point ids as in `docs/README.md` (documentation reorganized 2026-12-05).*

Last updated: 2026-12-28 (**Part C, C2: first run checked, second run in M²miss × p_D_ℓ next**; c2-run, c2-missm2). 2026-12-28 (**Part C, C2: first try coded, waiting for the user's run of scripts 16 and 17**; c2-first, c2-code). 2026-12-28 (**Part C, step C1 checked: K_L matters, C2 is needed, `KL_DETAILS` on**; c1-run). 2026-12-27 (**Part C, step C1 coded, waiting for the user's run of script 16**; c1-code, c1-size). 2026-12-27 (**full reprocessing with `light-2611-makemake`: one script ready for the local test; reproc**). 2026-12-26 (**B9 complete: V5 passed**; v5-window-run). 2026-12-26 (WC-tight sidebands and script 7 with the weight modes checked; v5-sidebands-run, b10-weights). 2026-12-26 (the 22 parameters are final, minimal; rule for WC-tight agreed and coded, v5-rule; blind run checked, v5-blind-run; B10 started, b10-start). 2026-12-26 (rerun of the trimmed model checked, u 0.92; trim-run). 2026-12-26 (trim: seven parameters fixed). 2026-12-26 (V4 with the new PID tables checked, u 1.05; b8-pid2-v4). 2026-12-25 (5b, SR templates, toys and scans with the new PID tables checked; b8-pid2-chain). 2026-12-25 (joint tuning with the new PID tables checked; b8-pid2-run). 2026-12-24 (new PID tables complete and checked, 5a and the joint tuning are next; pid-tables-run, pid-pi-bins). 2026-12-24 (both lepton tables: the outer cos θ bins get Bhabha / radiative μμ at every momentum; pid-switch). 2026-12-23 (script for the PID tables and both lepton tables in the MC weights; pid-tables, pid-switch). 2026-12-23 (toys and scans checked, V2 fails in CC-comb win μ; b8-toys-scans-run, mu-dip). 2026-12-23 (5b and SR templates checked, loading job of 10b and 11 fixed; b8-5b-sr-run, chunk-load). 2026-12-23 (joint tuning at the new cut checked, B7 done; b7-joint-run). 2026-12-23 (runs at the new cut checked, u 1.11; b7-cut-run). 2026-12-22 (new control-region cut chosen and set; b7-cut). 2026-12-22 (B7 scan checked; b7-scan-run). 2026-12-22 (B7 target settled: u = 0.96 for e and μ, in quadrature, user; b7-transfer). 2026-12-21 (B7 started: u × D in the cut scan,
b7-transfer; the analyst's scan is next). Earlier on 2026-12-21 (the user chose to carry the V4 gap as the transfer term u × D and keep the nominal model,
b6-dplus-run; next B7). Earlier on 2026-12-21: rerun of k_pv and the upper-vertex D⁺ diagnostic checked
(b6-dplus-run: upper-vertex D⁺ ruled out, V4 still fails). Earlier on 2026-12-21: diagnostic k_dpup implemented
behind `--dplus-up` (b6-dplus-diag); k_pv implemented behind `--pv-up`
(b6-dplus-code), independent design review (small reach), model-size rule; pair-truth outputs checked
(b6-pairs-run), design b6-dplus agreed. 2026-12-20: V4 fails, fdwin ruled out, b6-pairs written; the work runs in
a claude.ai project with threads, see "Where to work". Earlier prompts are in the git history of this file;
`docs/DECISIONS_LOG.md` keeps the dated record of the decisions. Replace this file when the work moves on.

## Where to work: claude.ai project (recommended) or Claude Code

Since 2026-12-20 the work runs in a claude.ai **project** ("Inclusive R D", repository attached) instead of one
long Claude Code session. Recommendation (2026-12-20): **stay in the project**, for these reasons:
- The loop of this analysis is asynchronous: Claude writes and tests code, the analyst runs it on KEKCC and commits
  "upload results from script ...", then asks for a check. A thread waits for that message at no cost, and the
  analyst can send it from the phone; the app shows a checklist and notifies on replies.
- Option choices go on **decision cards** (one tap; the choice is recorded), which suits "one point at a time,
  show the options, wait for my decision".
- **Project memory** survives every thread: working preferences, the branch, the current state. A new thread starts
  from it plus this file, without copying a prompt.
- **Threads per topic** keep context small and focused (e.g. "V4: find the missing physics", "Part C: K_L check",
  "piece 5 cleanup"); independent topics can run at the same time, and the project chat gives one overview.
- **Project files** (`/mnt/project-files/`) hold things that must outlive a thread but do not belong in git.
What to keep in mind in the project:
- Threads cannot read earlier Claude Code sessions; the repository docs (this file, `PART_B_PLAN.md`,
  `DECISIONS_LOG.md`) stay the authoritative record, so they must be kept current at the end of every step.
- Each thread is given its own default push branch. All Part B work stays on **`claude/tender-meitner-g5nvri`**
  (user, 2026-12-20: "you can push to the branch that this work has been using"); tell a new thread so if it
  asks.
- Each thread runs in a fresh container: `pip install iminuit uproot lightgbm matplotlib scipy pytest uncertainties`
  before the tests; for the b2luigi tests also `pip install --no-deps "b2luigi>=1.3.0"` and
  `pip install parse colorama cachetools webdavclient3 typer shellingham xrootd luigi` (a plain `pip install b2luigi`
  fails on Python 3.13: its tenacity pin pulls an old luigi that does not build; luigi 3.8.1 alone installs fine).
  `pip install pdg` gives the PDG 2026 database offline.
How to use it: one thread per step of the plan; start a thread with "continue Part B, read docs/NEXT_SESSION.md";
results and questions come back in that thread; ask the coordinator (project chat) for a new thread when the topic
changes. If you go back to Claude Code, this file works unchanged as its opening prompt (copy the block below).

**State when this prompt was written (2026-12-21).** All work is on `claude/tender-meitner-g5nvri` (no PR).
The nominal tuning is the fake-D-tilt one, `BBbkg_weights/bbbar_tuning_kinematic-3d_CC+WC_run1+run2_nominal_fdtilt.json`
(mx p\*_D form, quasi-likelihood). Ladder: V1 PASSED, V2 passed, V3 31 of 40 with every failure documented,
**V4 FAILS**: CC-comb alone and WC-comb alone want N1 0.57 vs 0.80 and r_SL 1.05 vs 1.21 (4-5σ), each predicting the
other region's comb + hadB 13-21 % wrong (v4-run, v4-split-run); a free fake-D window factor does not close it
(v4-fdwin-run). The pair-truth check (`scripts/14_BBbkg_pair_truth.py`, analyst commit d22bdbf) was checked on
2026-12-21 (b6-pairs-run): CC above p\*_ℓ 1.3 GeV is half mixed B⁰, half upper-vertex D; the V4 gap rises with
p\*_ℓ; fitted per (p\*_ℓ, p\*_D) bin, **too much upper-vertex D⁺ in the MC** matches the gap's shape best (−42 to
−59 % at first order, plus a smaller low-p\*_ℓ cascade-like term), mixing is worse and excluded by χ_d. The MC's D⁺
share of upper-vertex non-strange D is 0.28 / 0.31 (B⁰ / B⁺) against 0.22 ± 0.10 / 0.23 ± 0.05 measured (PDG 2026
B⁺ → D⁺X 2.5 ± 0.54 %), and N₂ moves D⁰ and D⁺ together; the first-order size is 1.5-2σ beyond the measurement.
The user chose a new parameter and agreed its design (2026-12-21, b6-dplus): k_pv, the pseudoscalar vs vector share
of PYTHIA's upper-vertex charm (`n2_py`): PYTHIA makes an upper D 57 % of the time (P/V 1.36) where BaBar 2007
measures P/V 0.23 +0.25 −0.19; rate-conserving inside N₂; prior −0.7 ± 0.3, range (−0.999, 0.711). It is
**implemented and tested behind `--pv-up`** (tag `_kpv`; b6-dplus-code; norms regenerated, old numbers unchanged).
An independent design review (2026-12-21) finds it closes only about 18 % of the V4 gap at first order (CC − WC
−2.8 % vs g = 15.5 %), so V4 will likely still fail; PYTHIA's lower-vertex D has the same P excess; θ and k_pv are the
natural merge at the trim stage. So the user chose (2026-12-21, b6-dplus-diag) to add a one-off diagnostic to the
rerun: a free factor 1 + k_dpup on every candidate whose D is a true upper-vertex D± (no prior, never nominal,
**implemented and tested behind `--dplus-up`**, tag `_dpup`, only with CC-comb; shared in V4, WC → CC uses 0). It
tells whether upper-vertex D⁺ can close the V4 gap at all and how large the change must be (first order asked for
−42 to −59 %; the measurements allow about −20 to −25 %).
**Rerun checked 2026-12-21 (b6-dplus-run, analyst commit b132bd2): upper-vertex D⁺ is ruled out.** CC alone pulls
the free factor the other way (k_dpup +0.45 ± 0.16; joint −0.19 ± 0.06) and its CC → WC prediction gets worse
(+21 % instead of +16 %). k_pv: CC −0.11 ± 0.19, WC −0.64 ± 0.21, joint −0.56 ± 0.16 (joint deviance −13), but the
N1 / r_SL tension stays at 4.1σ / 4.4σ and all four V4 rows still fail (CC → WC +15 %, WC → CC −12 / −19 %).
**Decision (user 2026-12-21, b6-dplus-run): V4 FAILED, its non-closure is carried as the transfer term u × D**, the
nominal model stays (tilt nominal; k_pv and k_dpup off behind their flags). u from the nominal V4: 0.97 / 0.82 (e),
1.07 / 1.45 (μ), CC → WC / WC → CC; with D(CC-comb, SR) 0.068 / 0.084 that is about 6-7 % (e) and 9-12 % (μ) of the
SR comb + hadB. Next: B7.
**B7 started 2026-12-21 (b7-transfer).** The cut scan (script 9) now gives D(CC-comb at the cut, SR), u × D and the
target (linear sum and quadrature) per cut; `--from-csv` ranks a finished scan for another u or combination without
ntuples. D is over all classes (user 2026-12-22), as in the u of b6-dplus-run (the other class sets would favor the opposite cut).
u = 0.96, one number for e and μ (user 2026-12-22). σ_B/B and u × D combine in quadrature (user 2026-12-22).
**Scan checked 2026-12-22 (b7-scan-run, analyst commit c3bdeec):** D at today's cut equals the step B2 table; the
smallest target is 5.31 % at `combinatorial_prob` > 0.4 and `sig_prob` > 0.05 (rest as lgb_comb, SR veto on) against 7.00 %
at lgb_comb (e 6.73 → 4.47, μ 8.29 → 7.67). Rank again without ntuples: `python3 scripts/9_BBbkg_cut_scan.py --from-csv
BBbkg_weights/bbbar_cutscan_b7_comb-sig.csv BBbkg_weights/bbbar_cutscan_b7_fakeD-cont.csv --u 0.96 --combine quadrature`.
**New cut taken 2026-12-22 (b7-cut, user).** It is `comb_cut` of `scripts/tools/bbbar_settings.json` (CC-comb and WC-comb),
tag `kinematic-3d_CC+WC_run1+run2_nominal_b7_fdtilt`; the files of the old cut stay.
**Runs at the new cut checked 2026-12-23 (b7-cut-run, analyst commit a61ceda).** 5a, the CC-only and WC-only tunings and V4 are fine. V4 fails as
before with a larger gap: u (e + μ, CC → WC) 1.11 ± 0.15 (0.96 ± 0.14 at lgb_comb), target 6.0 % (7.0 % at lgb_comb; e 5.1, μ 8.8). **Decision
(user 2026-12-23, card): keep the cut, with u = 1.11** (transfer term 5.8 % of the SR comb + hadB).
**Joint tuning checked 2026-12-23 (b7-joint-run, analyst commit 80a9119): fine, B7 is done.** V3 29 of 40 (was 31); the new failures are mostly the CC-comb μ
MissM2 shape (to watch in the SR fit variables), k_dds is at its limit. **B8 started.** 5b and 7 at the new cut are
checked and fine (b8-5b-sr-run). Toys and scans are
checked (b8-toys-scans-run): the SR yield pulls pass; r_bg fails through parameters at their limits (open: accept it for the final tuning?); the
**V2 deviance fails in the CC-comb μ window**. Cause (mu-dip): in μ only, data / model is 0.943 ± 0.008 at p\*_ℓ 0.6-0.9 GeV, where the two muon ID
efficiency tables differ by 9 %. **Decision (user 2026-12-23): test the
muon table, but first regenerate the PID correction tables** and use the two-photon table at low and the Bhabha / radiative μμ table at higher momentum
(separate project thread "Update PID correction tables"). **Code ready 2026-12-23:** `scripts/1_create_PIDweights.py` makes the 30 tables (pid-tables) and the MC gets
both lepton tables (pid-switch, decided by the user 2026-12-24: two-photon up to 1.5 GeV lab momentum in the six inner cos θ bins, Bhabha /
radiative μμ above and at every momentum in the first and last cos θ bin, which the two-photon sample covers only in part; `utilities.LEPTON_EFF_TWOPHOTON`). **New tables checked 2026-12-24 (pid-tables-run, analyst commit 0c0515f):** complete; the run 1 two-photon μ table is 10 % lower at 0.6-0.9 GeV, so the dip should shrink (rough
estimate 0.943 → 0.98). The pion tables with merged lowest bins (pid-pi-bins, user 2026-12-24) are in and checked too (analyst commit 6892575).
The run 2 two-photon tables did not change, and that is right: the experts answered on 2026-12-26 that the llXX bug touched only a part of run 1 (pid-answer). Our momentum split follows their recommendation; no new tables, no rerun. **5a and the joint tuning with the
new tables checked 2026-12-25 (b8-pid2-run, analyst commit 46f27d1): fine.** Tag `kinematic-3d_CC+WC_run1+run2_nominal_b7_pid2_fdtilt` (the b7 files stay; scripts 5b and 7 to 14 refuse the older tunings). r_SL 1.113 → 1.088, V3 30 of
40, CC-comb μ window deviance 259 → 233. The dip shrinks from 0.943 to 0.962 ± 0.008; before the tuning μ / e is 0.979 ± 0.009 in run 1 (was 0.929) and 1.015 ± 0.015 in run 2. The test
with the radiative table (`--mu-eff-table Radmumu`) would only change run 2, where there is no dip. **Decision (user 2026-12-25, card):** skip that test and go on with B8. **5b, 7, 10b and 11 with this tuning
checked 2026-12-25 (b8-pid2-chain, analyst commit 96b031d):** the V2 deviance passes in all 8 terms (CC-comb μ window p = 0.04), the SR yield pulls pass, SR uncertainty 1.64 / 2.26 % (win e / μ) without u × D. r_bg still fails
(toy pull −0.69, scan width 1.22) through ν_nonres and k_dds at their limits; it is worth 0.16 % of the SR yield. **Decision (user 2026-12-25, card):** r_bg is
accepted as a leftover of this tuning (`V1_ACCEPTED` in `scripts/10_BBbkg_toys.py`), so V1 and V2 pass. **V4 with the new tables checked 2026-12-26
(b8-pid2-v4, analyst commit dbf8c3d):** fails as before, carried as u × D; **u = 1.05 (was 1.11), transfer term 5.5 %, target 5.7 %**. The CC → WC errors in the V4 files are too large (HESSE of ε at its limit); recomputed: 7.2σ. V3 of the joint
tuning: 10 of 40 fail, 7 known; the 3 CC-comb μ terms (MissM2, MissM2 × p_D_l) come from the same CC / WC tension and are accepted
as leftovers (user 2026-12-26). **B8 is complete.** **Decision (user 2026-12-26, card): trim the model first, then B9**, since
WC-tight is looked at only once. **Decision (user 2026-12-26): seven parameters are fixed at their prior centers** (k_d1,
k_etapipi, θ_fakeTracks e and μ, θ, r_s, ν_nonres; 29 → 22 fitted). Why these, why at the centers and why not the others: log entry trim. The list is the settings key `fix`, the new tag is
`kinematic-3d_CC+WC_run1+run2_nominal_b7_pid2_trim_fdtilt`. **Rerun of the whole chain checked 2026-12-26 (trim-run, analyst commit 90a41e7): as expected.** Deviance +3.9 for 7 parameters, SR yield unchanged
(15246 win e, 6198 win μ; 1.61 / 2.26 % without u × D), r_bg passes the toys and the scans now. V4 fails as before, carried as u × D: **u = 0.92 (was 1.05), transfer term 4.8 %, target 5.1 %**. **Decision (user 2026-12-26, trim-run and minimal): the 22 parameters are
final** and three results just over their limits are accepted: the V2 deviance of the CC-comb μ window (p 0.005 in 200 toys, 0.015 in 600; it still prints FAILED), the toy pull of norm_fakeD_WC-comb_mu (+0.25 ± 0.07, in `V1_ACCEPTED`), the V3 term WC-comb μ
MissM2 × p_D_l (p 0.0096). Why each parameter is needed: `BBBAR_MODEL.md`, "Why these 22 parameters". **B9:** the pass / fail check (V5) in
script 8; the WC-tight data are opened only after the user's go-ahead (sidebands and window: both opened and checked 2026-12-26). **The exact rule is agreed and coded (user 2026-12-26, v5-rule).** **The blind run is checked (v5-blind-run, analyst commit a209914):** σ_tot 4.5 % (e) and 4.4 % (μ) of comb + hadB, D 2.7 % at the current cut, limits ±9 % of comb + hadB (±3.5 % of the window). **The
sidebands are checked (v5-sidebands-run, analyst commit 144a816):** fake-D yield 1.116 (e), 1.056 (μ), no p\*_D slope needed; final allowed window yields 28995 to 31056 (e), 16938 to 18135 (μ). The fake-D shape in MissM2 and p_D_l is not perfect in e (p = 1·10⁻⁴ and 4·10⁻⁴), so
one fake-D shape uncertainty, measured in the sidebands, was added to the two shape tests before the window was opened (user 2026-12-26). **The window was opened once and V5 PASSED (v5-window-run, analyst commit ba7a557):** 30209 events for 30025 predicted (e, +0.36 σ), 17616 for 17537 (μ, +0.27 σ), MissM2 and p_D_l p = 0.31 to 0.62;
it also passes without any systematic uncertainty in the shape tests. **B9 is complete, the model is final.** Left over: electrons at p\*_ℓ 0.2-0.4 GeV are above the model (29 % and 9 %); cross-check of the SR fit without them.

**Now B10 (started 2026-12-26, b10-start)**, the hand-over to the SR fit; its design does not depend on the PID answer. Open points in order: `PART_B_PLAN.md`, section 12. **Transfer term: agreed and coded** (b10-transfer: NP `bbbar_transfer` in script 7). **MissM2 tails: agreed and coded** (b10-tails: NPs `bbbar_missm2_low`, `bbbar_missm2_high`). **Run of script 7 checked (b10-templates-run, analyst commit b457773):** complete, but the transfer scale is 2.16 instead of ≈ 0.75, because comb and hadB cancel in the yield. **Decision (user 2026-12-26): shape at its measured size (half the CC / WC difference, `bbbar_transfer`) plus a flat 4.3 % yield NP (`bbbar_transfer_yield`)**, coded. **Rerun checked (analyst commit e1fb2f5): fine**; the kept NPs cover the shifts of the CC-only and the WC-only tuning (largest 1.3σ, hadB). **NPs of the SR fit: agreed and coded (user 2026-12-26, b10-nps):** 16 of the 57 (size ≥ 0.3 % of a window; `bbbar_templates.select_nps`); script 7 prints them. **Weights on the other SR templates: agreed and coded (user 2026-12-26, b10-weights):** decay rates c on the signal, D(\*)ℓν, D\*\* and gap templates, the tuned weights on fakeL and the fake D from BB̄; script 7 writes every component in the modes none / rates / tuned, so the SR fit can switch them (`bbbar_templates.sr_weights`). **Rerun of script 7 with all modes checked (analyst commit 144a816): fine**, yields per mode in the log.

**Next in B10:** the size uncertainty of D\*\*ℓν + gap (20409 events with the decay rates, 12388 with the tuned weights, in the e window): **three parameters, agreed and coded (user 2026-12-26, b10-dss-size; `bbbar_templates.dss_modifiers`).** **(e) agreed and coded (user 2026-12-26, b10-comb-signal):** in comb, hadB, fakeL and fakeD the candidates with a B → Dτν decay follow the fitted R(D⁺), those with B → D\*τν the fitted R(D\*); own pyhf samples with the same parameter. The signal is the Dℓν yield × R(D⁺); Dℓν inside the backgrounds stays at its tuned rate, with a switch (`follow`). **R(D\*) from the D\* veto region (user 2026-12-26, b10-dstveto):** 0.135 < ΔM < 0.145 GeV leaves the SR and is a region of its own in script 7.
**Run of script 7 checked (analyst commit 8fe2949): fine** (SR + region = the old SR exactly). The backgrounds hold 39 % (e) and 36 % (μ) as many Dτν decays as the signal template (fake D most, which the sidebands absorb). 52 % of D\*τν and D\*ℓν, 22 % of the fake D and 12 % of the signal leave the SR; 1421 D\*τν events in the region, expected statistical error of R(D\*) 7 to 20 %; 18 NPs kept (was 16); the comb + hadB mix moves by 1.5 %, so script 9 is repeated once when the SR definition is final.
**Form of the fit: agreed (user 2026-12-26, b10-joint-fit):** the final fit takes the SR and the D\* veto region together, with R(D⁺) and R(D\*) free; before it the D\* veto region is fitted alone, because the working group needs that result to permit the final fit. **(f) The fit script is coded and tested (b10-fit-script): `scripts/15_RD_fit.py`, Asimov only.** **First run checked 2026-12-27 (b10-fit-run, analyst commit 657e10e): valid;** R(D\*) ± 13.1 % from the region alone, R(D⁺) ± 17.8 % and R(D\*) ± 12.9 % together. But most of the R(D\*) precision comes from the D\*τν part of the fake D and its assumed MC shape. **Fake D shape: from the sidebands, one free factor per bin and channel (user 2026-12-27, b10-fakeD-shape), coded and tested.** Expected with approximate templates: R(D\*) ± 23 % alone, R(D⁺) ± 19 % and R(D\*) ± 21 % together. **Rerun of scripts 7 and 15 checked (2026-12-28, analyst commit 3be702a): fine**; R(D\*) ± 24.2 % alone, R(D⁺) ± 19.9 % and R(D\*) ± 20.9 % together. **Ratio window / sidebands of the fake D: four slopes with a prior of ± 10 % (user 2026-12-28, b10-fakeD-ratio), rerun checked 2026-12-28, fine:** R(D\*) ± 29.4 % alone, R(D⁺) ± 21.6 % and R(D\*) ± 25.4 % together. **B10 pauses on the present ntuples (user 2026-12-28, b10-pause): nothing to run for Part B until the reprocessing is done;** the three cross-checks of the fit follow with the new ntuples (`NEXT_REPROCESSING.md`, section 6, step 15). **Part C, step C1, is DONE (2026-12-28, c1-run; `PART_C_KL.md`, section 3)**: `scripts/16_KL_sensitivity.py` (reads the SR MC and the control-region MC once, no data). Limit for a small effect (user 2026-12-27): one third of the expected total error at ε = −20 % and +30 % (c1-limit). Result: above the limit (R(D\*) up to 1.4, R(D⁺) up to 0.6 of the expected error), so step C2 is needed; `KL_DETAILS` is `True` in the full reprocessing. **C2, first try on the present ntuples (user 2026-12-28, c2-first), is coded and tested: `scripts/17_KL_data_fit.py`** (ε as one more parameter of the BBbar tuning, control-region data; `PART_C_KL.md`, section 4). **First run checked (c1-rerun, c2-run):** with the four slopes the K_L shift is still above the limit; the K_L fit gives +8.4 ± 3.3 %, but the parts of the data disagree, and M²miss was not in the fit (design mistake), so it is no K_L measurement. **Next (user):** `python3 scripts/17_KL_data_fit.py --tuning BBbkg_weights/bbbar_tuning_<tag>.json --variables missm2` (c2-missm2; section 4 there). K_S candidates go into the new ntuples too (user 2026-12-28, c2-kshort). The PDF of script 15 is a full report (setup, samples, templates, modifiers, results, fake D shape, correlation matrix, projections), a second PDF has the cabinetry figures. The four provisional sizes (random slow π⁰, slow-π⁰ efficiency, fake leptons, D\*\*τν) hardly matter. **Order of the work after that (user 2026-12-26):** Part C (K_L; C1 needs the checked Asimov fit), the gap mode signal MC, MCAmbulance, HAMMER; Part C and the gap MC have threads of their own on the same branch. **Gap MC (gap-mc, `GAP_MC.md`):** sample list ready; processed with everything else in the full reprocessing; the τ samples have to be asked for. **Full reprocessing (user 2026-12-26, reproc): all data and MC with `light-2611-makemake`** and one new script, `Recon_scripts/3_Reconstruction_2611.py` (`2_Reconstruction.py` stays unchanged; user 2026-12-27), tested with stand-ins for basf2 only. Next: the points of `NEXT_REPROCESSING.md`, section 1, in order (the recommendations are in, `recommendation_2611.txt`; the global tags are checked; next the local tests), then the local tests, then the grid; afterwards section 6 is the list of steps to redo. The Asimov fit and step C1 still run on the present ntuples, because C1 decides about the K_L variables. Its fake-D tilt has the expected value 0 (v5-sidebands-run). The templates (`.npz`) are only on the user's machine: the fit script is written and tested here on synthetic templates, the user runs it. The data of the D\* veto region need the user's go-ahead.
Merge the toys here with `--nps` after each 10b run (10b does not read the 5b file).
The WC-comb binning sample contains WC-tight data (opened in B9, 2026-12-26); they set bin edges only, and it stays so (user 2026-12-22, b7-cut).

---

> I'm continuing the inclusive tagged R(D+) analysis (Belle II; D⁺ → K⁻π⁺π⁺, signal B⁰ → D⁻τν, not
> FEI-tagged, MC16rd, decay file `Samples/dec/DECAY_BELLE2_rel08.DEC`), Part B (BBbar background model), on branch
> `claude/tender-meitner-g5nvri`. The model, the tuning (`scripts/5_BBbkg_tuning.py`), the σ_c propagation (5b),
> the SR templates (7), the toys (10, 10b), scans (11), V3 (12) and V4 (13) are done at the old control-region cut
> (`lgb_comb`); that nominal tuning is `..._nominal_fdtilt`, the one at the new cut `..._nominal_b7_fdtilt` (with the new PID tables: `..._nominal_b7_pid2_fdtilt`). V4 fails (CC-comb and WC-comb want different N1 and r_SL); a free fake-D window factor did
> not explain it. The pair-truth check (script 14, b6-pairs-run) points at too much upper-vertex D⁺ in the MC
> (W → c̄s → D⁻ from a B̄): it fits the gap's p\*_ℓ × p\*_D shape best; mixing is excluded. The parameter k_pv
> (P/V share of PYTHIA upper-vertex charm) is implemented behind `--pv-up` (b6-dplus-code); its expected reach is
> small (about 18 % of the V4 gap). A one-off free upper-vertex D⁺ factor k_dpup (`--dplus-up`, b6-dplus-diag)
> was run next to it; the rerun (b6-dplus-run) rules upper-vertex D⁺ out and V4 still fails. I chose to carry the
> V4 non-closure as the transfer term u × D (u ≈ 0.8-1.5) and keep the nominal model.
>
> Read first: `docs/README.md`; `docs/PART_B_PLAN.md` (Summary, section 9 B7, section 13 validation ladder, V4 row;
> sections 14 and 15);
> `docs/BBBAR_FIT.md` sections 6.4 (V4) and 6.5 (pair truth); `docs/BBBAR_MODEL.md` sections 2.5 (why WC has a
> different mix), 6.2, 6.5, 6.6, 6.16, 6.17 and 10; `docs/DECISIONS_LOG.md` entries v4-run, v4-split-run, fdwin,
> v4-fdwin-run, b6-pairs, b6-pairs-run, b6-dplus, b6-dplus-code, b6-dplus-diag, b6-dplus-run, b7-transfer, b7-scan-run, b7-cut, b7-cut-run, b7-joint-run, b8-5b-sr-run, chunk-load, b8-toys-scans-run, mu-dip, pid-tables, pid-switch, pid-tables-run, pid-pi-bins, b8-pid2-run, b8-pid2-chain, b8-pid2-v4, trim, trim-run, minimal, v5-rule, model-size.
>
> Step B7, the CC-comb cut optimization, is done (PART_B_PLAN.md section 9; DECISIONS_LOG b7-transfer); next is B8. The cut scan
> (`scripts/9_BBbkg_cut_scan.py`) computes σ_B/B, D(CC-comb, SR) and u × D per cut. The scan is
> checked (b7-scan-run): best at `combinatorial_prob` > 0.4 and `sig_prob` > 0.05, 5.3 % against 7.0 % at `lgb_comb`. I took
> this cut (b7-cut) and it is set in the settings file. 5a, the CC-only and WC-only tunings and
> V4 at it are checked (b7-cut-run): u = 1.11, target 6.0 %. I keep the cut (u is 1.05 with the new PID tables, see below). The joint
> tuning is checked too (b7-joint-run). 5b and the templates are checked (b8-5b-sr-run). The toys and the scans are checked (b8-toys-scans-run); the CC-comb μ window fails V2 (mu-dip). The PID tables are regenerated and checked (`scripts/1_create_PIDweights.py`; the MC now gets two lepton tables, pid-switch); 5a and
> the joint tuning with them are checked (b8-pid2-run). 5b, the toys, the scans and the templates of
> this tuning are checked (b8-pid2-chain). V4 with the new
> tables is checked: u = 1.05, transfer term 5.5 % (b8-pid2-v4). B8 is complete. I trimmed the model: seven parameters are
> fixed at their prior centers (trim); the rerun with the tag `..._b7_pid2_trim_fdtilt` is
> checked (trim-run): u = 0.92, transfer term 4.8 %. B9 passed (v5-window-run). Next is B10 (PART_B_PLAN.md section 12).
> k_pv stays off behind `--pv-up`.
>
> Tests (169 passing 2026-12-21, then `test_cut_scan_transfer`, `test_cc_comb_open_sample`, `test_chunked_loading`, `test_mu_eff_table`, `test_old_tunings_refused`, `test_trim_fixed` and `test_pid_tables.py` (5) and `test_bbbar_v5.py` (9), `test_transfer_inputs`, `test_np_selection`, `test_weight_modes`, `test_dss_modifiers`, `test_decay_parts`, `test_dst_veto_split` and `test_rd_fit.py` (11, about a minute; one needs cabinetry) and `test_reconstruction.py` (9, seconds) and `test_kl_sensitivity.py` (7, ~5 min) added: 222; run each file as its own background task, they take up to ~1 h):
> `scripts/tests/test_bbbar_tuning.py` (~1 h), `test_bbbar_fit.py`, `test_bbbar_toys.py`, `test_bbbar_model.py`,
> `test_pid_tables.py` (seconds), `test_bbbar_v4.py`, `test_bbbar_pairs.py` (4, ~40 s), `test_bbbar_diagnostics.py`, `test_bbbar_b2luigi.py`,
> `test_pdg_match.py`, `test_decay_table.py`, `test_bdt_cut_optimization.py`; a fresh container needs
> `pip install iminuit uproot lightgbm matplotlib scipy pytest uncertainties`.
>
> How I want to work:
> - Explain in plain words first and keep messages short; give details when I ask.
> - Model size (user, 2026-12-21; DECISIONS_LOG model-size): keep the number of model parameters small and keep only
>   parameters with a good physics reason. Add or tune parameters until the model works for both regions and most
>   of the tests, then trim the unnecessary ones.
> - PDF files made for me use the US Letter page size.
> - Histograms and diagnostics (rule MERGE-20, 2026-12-06): merge adjacent bins until the statistical error of what is
>   shown is at most 20 %; decide from the errors (counts), never from the values; keep the fine bins in the CSV;
>   flag and grey out what stays above 20 %; no conclusions from such bins.
> - Before the options of each point, explain the context briefly: what problem the point solves and
>   where it sits in the model (also as a short context paragraph in the record).
> - One point at a time. For each point, show me the facts (with decay-file line numbers and PDG
>   ids, and the source papers when a number matters) and the options with your recommendation, and
>   wait for my decision.
> - After each decision, record it: the dated entry (context/facts, options, decision, reason) in
>   `docs/DECISIONS_LOG.md`, and the current state (status, values) in the reference or plan file of the topic. Implement only when I say so, rerun
>   the scripts and the tests, and tell me what changed (before/after for every value that moved).
> - Belle II rule (user, 2026-12-02): analysts run data and MC themselves; ntuples are not passed to agents.
>   Toys and truth CSV tables are allowed. Code that needs the ntuples is written and tested here, the user runs it.
> - The SR fit notebook `Notebooks/3_fitting_cabinetry_2d_SR.ipynb` is preliminary (Asimov only): a reference, not a
>   template (user, 2026-12-03). The SR chain is lgb_tight -> BCS; SR studies are MC only so far; control-region
>   studies need the data/MC corrections. pi0 weights: not ready, only for the D* veto region.
> - Before calling a file or a number abnormal, read the reconstruction script (`Recon_scripts/2_Reconstruction.py`)
>   and the notebooks that produced it (user, 2026-12-02).
> - Raise anything abnormal instead of fixing it silently. The pyhf workspace and the SR fit are
>   preliminary: a missing systematic or modifier there is a to-do item to list, not an anomaly.
>   Add decay-file problems to `docs/DECAY_FILE_ISSUES_FOR_BELLE2.md` and critical references to
>   `docs/REFERENCES.md`. Belle II internal documents (PDFs) are never committed.
> - Check numbers against their source (decay file, PDG via pdgapi.lbl.gov, the papers on
>   arXiv/INSPIRE, the basf2 source on GitHub: belle2/basf2, tag light-2609-luna or release-08) rather
>   than from memory, and say so when you could not check something.
> - Dates: write the actual date of the day the work is done; check it.
> - Commands for me run with `python3`, never `python` (user, 2026-12-14). Give exact commands, and say which can run
>   in parallel and which must run in order.
> - Long work (user, 2026-12-16): run long jobs (test suites, toy studies) as tracked background tasks, so the
>   result is picked up when they end, never with sleep-and-poll. Split big tasks into small independent pieces
>   (one test file or test group per task, toys in batches) and run them at the same time, with agents where the
>   work allows (reviews, checks, independent analyses); run in order only what depends on an earlier result. Do
>   not wait hours for a result that parallel pieces would give sooner.
> - If a web site you need is blocked, tell me the host and I will allow it (gitlab.cern.ch was not
>   reachable). New directories with files to commit may need a whitelist line in `.gitignore` (it
>   ignores everything by default).
