"""B3 diagnostics of the data/MC difference before the tuning (docs/details/PART_B_PLAN.md, section 5;
decision B3-diag, docs/details/DECISIONS_LOG.md, user 2026-12-06).

Question: before any tuning, the D_M-window data are 14-17 % below the MC in CC-comb and WC-comb, with a slope in
MissM2 and p_D_l (docs/details/BBBAR_FIT.md, section 11.4). Where does it come from? This script only looks; it fits
nothing. It answers directly from MC and control-region data:
  * D_M window vs D_M sidebands;
  * two selection levels, each followed by the BCS (minimum B_D_ReChi2): 'nocut' (no BDT cut) and 'comb'
    (util.lgb_comb, the CC-comb / WC-comb cut), plus the continuum-rich slice 'qq' (continuum_prob > 0.5);
  * per run (run1, run2, and their sum 'all') and lepton channel (e, mu);
  * correct charge (CC, trees B0_<ch>) and wrong charge (WC, trees B0_wc_<ch>) of the deimos_1 ntuples, the BDT
    evaluated on every candidate (lgbm multiclass, as bbbar_io.load_region does for WC-comb);
  * MC per truth component (util.classify_mc_dict) and, for comb and hadB, per lepton origin
    (lepton_origin: B, tau, charm hadron, charmonium, other);
  * variables p*_D, p*_l, p_D_l, MissM2, nROE and the three background BDT scores (plus sig_prob).
MC weights: before the tuning only, PID weight x 0.25 (MC = 4 x data luminosity).

Blinding (SR-blind, user 2026-12-06: the SR data are never unblinded; WC-tight data stay blind until B9): an event
with any candidate passing util.lgb_tight is in the SR (CC) or in WC-tight (WC). Every such event is removed, data
and MC alike and in both D_M intervals, from every selection that is not an existing control region ('nocut' and
'qq'). 'comb' is the tuning region itself and is kept as tuned (lgb_comb and lgb_tight are disjoint). The number
of removed data events is never computed or written (it would be an SR yield); only the MC one is.

--inputs mode (decision B3-inputs, user 2026-12-06): are the BDT inputs mis-modeled, or is the event mix wrong?
  * the 17 BDT inputs (util.training_variables), about 20 quantile bins each from the first data sample read, and
    p*_D and nROE with the default bins (does the p*_D slope survive at fixed composition?);
  * levels 'nocut' and 'comb', and the no-cut events in slices of the score of their BCS candidate:
    'nocut/cont_<lo|mid|hi>' (continuum_prob in [0, 0.2), [0.2, 0.5), [0.5, 1]) and 'nocut/comb_<...>'
    (combinatorial_prob); within a slice the mix changes little, so a remaining data/MC shape is mis-modeling;
  * MC in groups: fake D from continuum events ('fakeD|qq') and from BB events ('fakeD|BB'), comb+hadB, continuum,
    sig+norm, other (the default mode also splits fake D this way);
  * off-resonance data vs MC (run label 'offres'; pure continuum, a reference free of the composition question),
    the ROE Mbc and DeltaE recomputed at 10.58 GeV before the offline cut and the BDT, as 5a_continuum_priors.py;
  * only the run sum 'all' and 'offres' are written; derived <tag>_ranking.csv (inputs by shape chi2/ndf).

--grid mode (decision B3-grid, user 2026-12-06): is the window deficit the low-p*_D one seen through fakeD_prob, or
a separate effect? 2D tables per truth group (the --inputs groups), levels 'nocut' and 'comb' (each -> BCS, blinding as
above), per run (run1, run2, 'all'):
  * fakeD_prob x p*_D, fakeD_prob x nROE, combinatorial_prob x p*_D (GRIDS);
  * D_M window, sidebands, and four sideband sub-ranges (GRID_INTERVALS; the ntuples keep 1.79-1.82 and 1.92-1.95,
    Recon_scripts/2_Reconstruction.py, DMcut2), to test whether fake D carry the same data/MC in the window;
  * per cell: data/MC in window and sidebands, R_fD = sideband data/MC of fake D (other groups at MC), and with it the
    window estimates R_cb (comb+hadB; continuum, sig+norm, other at MC) and R_trueD (one factor for comb+hadB,
    sig+norm and continuum; other at MC); R_cb also with continuum x 1.15 (off-resonance no-cut 1.11-1.21);
  * outputs <tag>_grid.csv (2D histograms), .json and a US Letter PDF; derived <tag>_grid_summary.csv (per cell),
    <tag>_grid_transfer.csv (data/MC per D_M interval in fakeD_prob bins).

--truth mode (decision B3-truth, user 2026-12-07): where do the soft D of the comb+hadB background come from? Levels
'nocut' and 'comb', per run: the true-D groups (comb+hadB, sig+norm, continuum) split by the parent of the D
(d_parent: B, D*+ from a B or not, D**, Ds**, psi(3770), other, none) in p*_D, nROE and p*_l; the mother / grandmother
table of comb+hadB in the window (<tag>_truth_parents.csv); the grid p*_D x nROE with R_cb and R_trueD (does R_cb
depend on nROE at fixed p*_D?). Outputs <tag>_truth.csv, _truth_grid.csv, _truth_parents.csv, .json, PDF; derived
_truth_summary.csv, _truth_grid_summary.csv.

--modes mode (decision B3-modes, user 2026-12-07): which B decays make the soft D? Levels 'nocut' and 'comb', per run:
the comb+hadB true D split by the decay of the ancestor B of the D (D_<511|521>_<i>_daughterPDG), (1) in the classes of
the BBbar model (bbbar_model.classify_side, side 'D', merged into MODE_GROUPS) and (2) in multiplicity classes
(MULT_CLASSES), in p*_D, nROE and p*_l; the table of final states of comb+hadB in the window per p*_D x nROE cell, with
the enrichment against p*_D 1.2-3 GeV. Outputs <tag>_modes.csv (both splits, column 'split'), _modes_cells.csv (group
totals and the 25 leading final states per cell, run sum), .json, PDF; derived _modes_summary.csv, _modes_mult_summary.csv.

--cands mode (decision B3-cands, user 2026-12-07): is the soft-D deficit made by the best-candidate selection (BCS,
minimum B_D_ReChi2) or by the candidate count? Levels 'nocut' and 'comb', per run: '<level>' (BCS candidate) and
'<level>/all' (every candidate passing the level, no BCS) in p*_D, nROE, p*_l and n_cand (candidates per event passing
the level, both D_M intervals); mean n_cand in data and MC per p*_D and nROE bin (and per MC group). Outputs
<tag>_cands.csv, _cands_counts.csv, .json, PDF; derived _cands_ratios.csv (data/MC BCS vs all, double ratio),
_cands_means.csv.

--cutflow mode (decision B3-cutflow, user 2026-12-07): does an offline-cut term make the soft-D deficit? Candidates
read without the offline cut (util.offline_cut; chunks of whole events), bases 'nocut' and 'comb', each level -> BCS:
no offline cut, the full cut, and the cut without each one of its terms (N-1); per term the efficiency in data and
MC vs p*_D and nROE; the offline-cut variables in p*_D slices without the offline cut. Blinding: events with any
candidate passing lgb_tight are removed, with or without the offline cut. Outputs <tag>_cutflow.csv, .json, PDF;
derived _cutflow_eff.csv.

Caveat: run1 e MC was partly used in the BDT training (docs/details/PART_A_SR_CUT.md, section 3.1), so its distributions
after a BDT cut can be biased; the summary marks it.

Outputs (aggregated only; Belle II rule: ntuples are not passed to agents; user 2026-12-07: keep only the necessary
files):
  BBbkg_weights/bbbar_diagnostics_<tag>.csv          histograms, one row per bin and sample, per run (run1, run2; the
                                                     sum 'all' is recomputed on reading)
  BBbkg_weights/bbbar_diagnostics_<tag>.json         settings, MC removed by the blinding veto, file list
  Notebooks/Plotting/plots/bbbar_diagnostics/bbbar_diagnostics_<tag>.pdf   US Letter pages
Derived tables (<tag>_summary.csv: per selection data, MC, data/MC, slopes and shape chi2 of data/MC; and the
ranking / transfer / grid-summary tables of the modes) are written only with --summaries; they are redone in seconds
from the histogram table: python3 scripts/6_BBbkg_diagnostics.py --from-csv <tag>.csv --summaries [--no-plots]

Run (analyst):  python3 scripts/6_BBbkg_diagnostics.py [--runs run1 run2] [--channels e mu] [--max-files N]
                python3 scripts/6_BBbkg_diagnostics.py --inputs [--no-offres]
                python3 scripts/6_BBbkg_diagnostics.py --grid
                python3 scripts/6_BBbkg_diagnostics.py --truth
                python3 scripts/6_BBbkg_diagnostics.py --modes
                python3 scripts/6_BBbkg_diagnostics.py --cands
                python3 scripts/6_BBbkg_diagnostics.py --cutflow
Test (no ntuples): python3 scripts/tests/test_bbbar_diagnostics.py
"""
import argparse
import datetime
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, 'tools'))

MC_SCALE = 0.25
PID_COL = 'total_PIDweight'
W_COL = 'diag_weight'
GROUP_COLS = ['__experiment__', '__run__', '__event__', '__production__']
BCS_COL = 'B_D_ReChi2'
D_INTERVALS = (('win', '1.855 < D_M < 1.885'), ('sb', '(D_M < 1.85) or (1.9 < D_M)'))
CONTINUUM_SLICE = 'continuum_prob > 0.5'
# util.lgb_tight / util.lgb_comb at the time of writing; main() takes them from utilities
LGB_TIGHT = 'sig_prob>0.52 and fakeD_prob<0.13 and continuum_prob<0.11'
LGB_COMB = 'fakeD_prob<0.15 and continuum_prob<0.5 and combinatorial_prob>0.5'
PROB_COLS = ('sig_prob', 'fakeD_prob', 'continuum_prob', 'combinatorial_prob')
# variable: (bin edges (overflow folded into the edge bins), axis label)
VARIABLES = {
    'D_CMS_p': (np.round(np.arange(0.0, 3.0001, 0.1), 6), r'$p^*_D$ [GeV]'),
    'ell_CMS_p': (np.round(np.arange(0.0, 3.0001, 0.1), 6), r'$p^*_\ell$ [GeV]'),
    'p_D_l': (np.round(np.arange(0.0, 6.0001, 0.2), 6), r'$p_{D\ell} = |p^*_D| + |p^*_\ell|$ [GeV]'),
    'B0_recMissM2': (np.arange(-12.0, 10.0001, 1.0), r'$M^2_{miss}$ [GeV$^2$]'),
    'B0_nROE_Tracks_my_mask': (np.arange(-0.5, 14.5001, 1.0), r'nROE tracks (last bin $\geq$ 14)'),
    'sig_prob': (np.round(np.linspace(0, 1, 21), 6), 'sig_prob'),
    'fakeD_prob': (np.round(np.linspace(0, 1, 21), 6), 'fakeD_prob'),
    'continuum_prob': (np.round(np.linspace(0, 1, 21), 6), 'continuum_prob'),
    'combinatorial_prob': (np.round(np.linspace(0, 1, 21), 6), 'combinatorial_prob'),
    'n_cand': (np.arange(0.5, 15.5001, 1.0), r'candidates per event at this level (last bin $\geq$ 15)'),
}
SPLIT_BY_ORIGIN = ('bkg_combinatorial', 'bkg_hadronicB_secondaryL')
ORIGINS = ('B', 'tau', 'charm', 'charmonium', 'other')
CHARM_HADRONS = (411, 421, 431, 4122, 4132, 4232, 4332)
CHARMONIA = (443, 100443, 20443, 445, 10441)
# --inputs mode (B3-inputs, user 2026-12-06): the BDT inputs, quantile bins from the first data sample read,
# no-cut events in slices of the BDT scores (taken from the no-cut BCS candidate), MC in a few groups
INPUT_SLICES = (('cont', 'continuum_prob'), ('comb', 'combinatorial_prob'))
SLICE_EDGES = ((0.0, 0.2, 'lo'), (0.2, 0.5, 'mid'), (0.5, 1.0001, 'hi'))
N_INPUT_BINS = 20
INPUT_GROUPS = ('fakeD|qq', 'fakeD|BB', 'comb+hadB', 'continuum', 'sig+norm', 'other')
# also histogrammed in the --inputs mode, with the default mode's fixed bins (user, 2026-12-06): does the p*_D slope
# survive at fixed composition?
EXTRA_INPUT_VARS = ('D_CMS_p', 'B0_nROE_Tracks_my_mask')
# --grid mode (B3-grid, user 2026-12-06): 2D tables, D_M sideband sub-ranges, per-cell estimates
FAKED_EDGES = np.array([0.0, 0.05, 0.10, 0.15, 0.30, 0.50, 0.80, 1.0])
PD_EDGES = np.array([0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.5, 3.0])
NROE_EDGES = np.array([-0.5, 3.5, 6.5, 9.5, 11.5, 13.5, 14.5])           # 0-3, 4-6, 7-9, 10-11, 12-13, >= 14
COMB_EDGES = np.array([0.0, 0.2, 0.5, 0.7, 0.85, 1.0])
GRIDS = {                                                                # name: (x, x edges, y, y edges)
    'fakeD_x_pD': ('fakeD_prob', FAKED_EDGES, 'D_CMS_p', PD_EDGES),
    'fakeD_x_nROE': ('fakeD_prob', FAKED_EDGES, 'B0_nROE_Tracks_my_mask', NROE_EDGES),
    'comb_x_pD': ('combinatorial_prob', COMB_EDGES, 'D_CMS_p', PD_EDGES),
}
# the ntuples keep D_M in 1.79-1.82, 1.855-1.885 and 1.92-1.95 (Recon_scripts/2_Reconstruction.py, DMcut2)
GRID_INTERVALS = D_INTERVALS + (('sbL_out', 'D_M < 1.805'), ('sbL_in', '1.805 <= D_M < 1.85'),
                                ('sbH_in', '1.9 < D_M < 1.935'), ('sbH_out', '1.935 <= D_M'))
FAKE_GROUPS = ('fakeD|qq', 'fakeD|BB')
# --truth mode (B3-truth, user 2026-12-07): parent of the reconstructed D+ (D_genMotherPDG, D_genGMPDG) for the true-D
# groups; ids from Samples/dec/evt_rel08.pdl
TRUE_D_GROUPS = ('comb+hadB', 'sig+norm', 'continuum')
D_STAR_PLUS = 413
D_STARSTAR = (10411, 10421, 10413, 10423, 20413, 20423, 415, 425, 100411, 100421, 100413, 100423)
DS_STARSTAR = (10431, 20433, 10433, 435)
B_MESONS = (511, 521)
D_PARENTS = ('B', 'D*+<-B', 'D*+<-other', 'D**', 'Ds**', 'psi(3770)', 'other', 'none')
TRUTH_GRIDS = {'pD_x_nROE': ('D_CMS_p', PD_EDGES, 'B0_nROE_Tracks_my_mask', NROE_EDGES)}
TRUTH_VARS = ('D_CMS_p', 'B0_nROE_Tracks_my_mask', 'ell_CMS_p')
PARENT_PD_EDGES = (0.0, 0.3, 0.6, 1.2, 3.0)
CONT_SCALE_ALT = 1.15
# --modes mode (B3-modes, user 2026-12-07): decay of the ancestor B of the true D of comb+hadB, in the classes of the
# BBbar model (bbbar_model.classify_side, side 'D'; groups of bbbar_model.CLASSES, merged into MODE_GROUPS) and in
# multiplicity classes (MULT_CLASSES: semileptonic, or hadronic with n daughters, PHOTOS photons not counted)
MODE_GROUP_MAP = {'measured hadronic': 'meas. hadronic', 'N1 exclusive': 'N1 excl.', 'N1 PYTHIA same': 'N1 PYTHIA',
                  'N1 PYTHIA other': 'N1 PYTHIA', 'N1 PYTHIA rest': 'N1 PYTHIA', 'N2 exclusive theta': 'N2 excl.',
                  'N2 exclusive D_s': 'N2 excl.', 'N2 exclusive other': 'N2 excl.', 'N2 PYTHIA': 'N2 PYTHIA',
                  'r_SL': 'SL r_SL', 'tau r_SL': 'SL r_SL', 'broad D** and tau': 'SL broad+gap',
                  'gap eta': 'SL broad+gap', 'gap pipi': 'SL broad+gap', 'gap non-resonant': 'SL broad+gap',
                  'other': 'other', 'no ancestor B': 'no B'}
MODE_GROUPS = ('meas. hadronic', 'N1 excl.', 'N1 PYTHIA', 'N2 excl.', 'N2 PYTHIA', 'SL r_SL', 'SL broad+gap', 'other',
               'no B')
MULT_CLASSES = ('SL', 'had 2-body', 'had 3-body', 'had 4-body', 'had 5-body', 'had 6-body', 'had 7+ (list full)',
                'no B')
MODE_PD_EDGES = PARENT_PD_EDGES                                          # p*_D 0-0.3, 0.3-0.6, 0.6-1.2, 1.2-3
MODE_NROE_EDGES = (-0.5, 6.5, 9.5, 14.5)                                  # nROE 0-6, 7-9, >= 10
MODE_REF_CELL = ('1.2-3', 'all')                                          # reference cell of the enrichment
MODE_TOP = 25                                                             # modes kept per cell in the summary
# --cands mode (B3-cands, user 2026-12-07): candidates per event and the distributions before the BCS
CAND_VARS = ('D_CMS_p', 'B0_nROE_Tracks_my_mask', 'ell_CMS_p', 'n_cand')
CAND_COUNT_VARS = {'D_CMS_p': PD_EDGES, 'B0_nROE_Tracks_my_mask': NROE_EDGES}
ALL_SUFFIX = '/all'                                                       # level of all candidates (no BCS)
# --cutflow mode (B3-cutflow, user 2026-12-07): data/MC vs p*_D after each term of the offline cut
CUTFLOW_VARS = {
    'B0_roeMbc_my_mask': (np.round(np.arange(4.0, 5.3001, 0.05), 6), r'ROE $M_{bc}$ [GeV] (my_mask)'),
    'B0_roeDeltae_my_mask': (np.round(np.arange(-6.0, 3.0001, 0.25), 6), r'ROE $\Delta E$ [GeV] (my_mask)'),
    'B0_dr': (np.round(np.arange(0.0, 0.3001, 0.01), 6), r'$d_r$ of the B vertex [cm]'),
    'ell_p': (np.round(np.arange(0.0, 5.0001, 0.1), 6), r'$p_\ell$ [GeV]'),
}
CUTFLOW_HIST_VARS = ('D_CMS_p', 'B0_nROE_Tracks_my_mask')
CUTFLOW_PD_SLICES = ((0.0, 0.6), (0.6, 1.2), (1.2, 3.0))                 # p*_D slices of the cut-variable plots
CUTFLOW_STEP = 500000                                                    # entries read per chunk (memory)
GRID_KEY = ['run', 'channel', 'charge', 'level', 'grid']
# --tracks mode (B3-tracks, user 2026-12-08): data/MC of the D daughters (lab momenta, polar angle, D vertex chi2)
# at fixed p*_D: 2D tables p*_D x variable (D_M window, levels nocut and comb); at derivation the MC is reweighted
# to the data in every p*_D row, so what is left vs the variable is not the p*_D deficit itself. Reconstruction
# cuts (Recon_scripts/2_Reconstruction.py): K p > 0.3 GeV, kaonIDNN > 0.9; pi p > 0.1 GeV, pionIDNN > 0.1; D vtxReChi2 < 13
TRACK_PD_EDGES = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.6, 2.0, 3.0])
TRACK_PD_SLICES = ((0.0, 0.3), (0.3, 0.6), (0.6, 1.2), (1.2, 3.0))
TRACK_VARS = {                                                           # name: (edges, label, reconstruction cut)
    'K_p': (np.round(np.arange(0.3, 2.5001, 0.1), 6), r'$p_K$ (lab) [GeV]', 0.3),
    'pi_slow_p': (np.round(np.arange(0.1, 1.3001, 0.05), 6), r'$p$ of the slower $\pi$ (lab) [GeV]', 0.1),
    'pi_fast_p': (np.round(np.arange(0.1, 2.5001, 0.1), 6), r'$p$ of the faster $\pi$ (lab) [GeV]', 0.1),
    'K_cosTheta': (np.round(np.linspace(-1, 1, 21), 6), r'$\cos\theta_K$ (lab)', None),
    'pi_slow_cosTheta': (np.round(np.linspace(-1, 1, 21), 6), r'$\cos\theta$ of the slower $\pi$ (lab)', None),
    'D_vtxReChi2': (np.round(np.arange(0.0, 13.0001, 0.5), 6), r'D vertex $\chi^2$/ndf (vtxReChi2)', 13.0),
}
TRACK_GRIDS = {f'pD_x_{v}': ('D_CMS_p', TRACK_PD_EDGES, v, e) for v, (e, _, _) in TRACK_VARS.items()}
TRACK_INTERVALS = (D_INTERVALS[0],)                                      # true D: the window only
TRACK_COLORS = ('#257de0', '#f47230', '#00b894', '#6a4ce2')              # one per p*_D slice, fixed order
ALL_GRIDS = {**GRIDS, **TRUTH_GRIDS}
# rule MERGE-20 (user, 2026-12-06, for every diagnostic): adjacent bins are merged until the statistical error of the
# quantity shown is <= 20 %; the merge is decided from the errors (counts), never from the values; the CSV keeps the
# fine bins; the run sum decides and run1 / run2 use the same edges; curves shown side by side share the edges; what
# stays above 20 % is greyed out and flagged (low_stat)
MAX_REL_ERR = 0.20
MERGE_RULE = ('MERGE-20 (user 2026-12-06): adjacent bins merged until the statistical error of the quantity shown '
              'is <= 0.2, decided on the run sum from the errors, never the values; same edges for run1/run2 and for '
              'curves shown together; the CSV keeps the fine bins; what stays above 0.2 is flagged low_stat')


def levels(lgb_comb=LGB_COMB, inputs=False):
    """(name, MVA cut or None, blinding veto applied)."""
    if inputs:
        return (('nocut', None, True), ('comb', lgb_comb, False))
    return (('nocut', None, True), ('comb', lgb_comb, False), ('qq', CONTINUUM_SLICE, True))


# ------------------------------------------------------------------------------------------------
# selection (testable on synthetic frames)
# ------------------------------------------------------------------------------------------------
def blind_event_mask(df, tight_cut=LGB_TIGHT):
    """True for candidates of events with no candidate passing tight_cut (the SR in CC, WC-tight in WC)."""
    tight = df.eval(tight_cut).to_numpy(dtype=bool)
    if not tight.any():
        return np.ones(len(df), dtype=bool)
    key = pd.MultiIndex.from_frame(df[GROUP_COLS])
    bad = pd.MultiIndex.from_frame(df.loc[tight, GROUP_COLS]).unique()
    return ~key.isin(bad)


def best_candidates(df, cut=None):
    """cut -> BCS (minimum B_D_ReChi2 per event), as util.apply_mva_bcs(bcs='vtx')."""
    d = df if cut is None else df.query(cut)
    if d.empty:
        return d
    return d.loc[d.groupby(GROUP_COLS)[BCS_COL].idxmin()]


def select_levels(df, tight_cut=LGB_TIGHT, lgb_comb=LGB_COMB, inputs=False):
    """{level: best candidates}; also the blinding mask (for the MC bookkeeping). With inputs, the no-cut events
    also in slices 'nocut/<cont|comb>_<lo|mid|hi>' of the score of their BCS candidate (no new BCS)."""
    keep = blind_event_mask(df, tight_cut)
    out = {}
    for name, cut, veto in levels(lgb_comb, inputs):
        out[name] = best_candidates(df[keep] if veto else df, cut)
    if inputs:
        base = out['nocut']
        for tag, var in INPUT_SLICES:
            v = base[var].to_numpy(dtype=float)
            for lo, hi, nm in SLICE_EDGES:
                out[f'nocut/{tag}_{nm}'] = base[(v >= lo) & (v < hi)]
    return out, keep


def select_levels_cands(df, tight_cut=LGB_TIGHT, lgb_comb=LGB_COMB):
    """--cands: for the levels 'nocut' and 'comb' the candidates passing the level (blinding as select_levels) with
    n_cand = number of such candidates in the event (both D_M intervals: the BCS chooses among all of them), as
    '<level>/all' (every candidate, no BCS) and '<level>' (the BCS candidate, carrying its event's n_cand)."""
    keep = blind_event_mask(df, tight_cut)
    out = {}
    for name, cut, veto in levels(lgb_comb):
        if name not in ('nocut', 'comb'):
            continue
        d = df[keep] if veto else df
        d = d if cut is None else d.query(cut)
        d = d.assign(n_cand=d.groupby(GROUP_COLS)[BCS_COL].transform('size').to_numpy(dtype=float)) if len(d) else \
            d.assign(n_cand=np.zeros(0))
        out[name + ALL_SUFFIX] = d
        out[name] = best_candidates(d)
    return out, keep


def track_columns(df):
    """--tracks: the slower and the faster pion of the D (lab momentum) and the polar angle of the slower one."""
    p1, p2 = df['pi1_p'].to_numpy(dtype=float), df['pi2_p'].to_numpy(dtype=float)
    slow1 = p1 <= p2
    return df.assign(pi_slow_p=np.where(slow1, p1, p2), pi_fast_p=np.where(slow1, p2, p1),
                     pi_slow_cosTheta=np.where(slow1, df['pi1_cosTheta'].to_numpy(dtype=float),
                                               df['pi2_cosTheta'].to_numpy(dtype=float)))


def tracks_reweighted(t, slices=TRACK_PD_SLICES):
    """--tracks: per (run, channel, charge, level, variable) and p*_D slice, data/MC vs the variable with the MC
    reweighted to the data in every p*_D row of the slice (w = data / MC of the row, summed over the variable):
    a pure p*_D deficit gives 1 everywhere. MERGE-20 bins common to the slices of a variable (decided on the run sum
    with the reweighted MC). Columns: ratio (reweighted), ratio_raw (no reweighting), errors (statistical; the row
    weights are taken as exact), per curve slope (relative change per unit), chi2 / ndf of data vs the reweighted MC,
    the slice's raw data/MC, low_stat. Rows of the grid with data or MC empty keep their raw MC (w = 1)."""
    rows = []
    if t.empty:
        return pd.DataFrame()
    t = t[t['interval'] == 'win']
    runs = set(t['run'])
    for key, g in t.groupby(['run', 'channel', 'charge', 'level', 'grid'], sort=False):
        if key[4] not in TRACK_GRIDS:
            continue
        var = TRACK_GRIDS[key[4]][2]
        ye = TRACK_GRIDS[key[4]][3]

        def mats(gg):
            nx, ny = len(TRACK_PD_EDGES) - 1, len(ye) - 1
            d, m, m2 = (np.zeros((nx, ny)) for _ in range(3))
            dd = gg[gg['sample'] == 'data']
            d[dd['ix'].to_numpy(int), dd['iy'].to_numpy(int)] = dd['sumw'].to_numpy()
            mm = gg[gg['sample'] != 'data'].groupby(['ix', 'iy'], as_index=False)[['sumw', 'sumw2']].sum()
            m[mm['ix'].to_numpy(int), mm['iy'].to_numpy(int)] = mm['sumw'].to_numpy()
            m2[mm['ix'].to_numpy(int), mm['iy'].to_numpy(int)] = mm['sumw2'].to_numpy()
            return d, m, m2

        def curves(d, m, m2):
            out = []
            xlo = TRACK_PD_EDGES[:-1]
            for lo, hi in slices:
                rr = (xlo >= lo - 1e-9) & (xlo < hi - 1e-9)
                dr, mr = d[rr].sum(1), m[rr].sum(1)
                w = np.where((dr > 0) & (mr > 0), dr / np.where(mr > 0, mr, 1), 1.0)
                out.append((d[rr].sum(0), (w[:, None] * m[rr]).sum(0), (w[:, None] ** 2 * m2[rr]).sum(0),
                            m[rr].sum(0), m2[rr].sum(0)))
            return out

        cur = curves(*mats(g))
        ref_run = _ref_run(key[0], runs)
        gref = g if ref_run == key[0] else t[(t['run'] == ref_run) & (t['channel'] == key[1]) &
                                             (t['charge'] == key[2]) & (t['level'] == key[3]) & (t['grid'] == key[4])]
        ref = curves(*mats(gref))
        grp = merge_groups([(c[0], c[1], c[2]) for c in ref])
        e = group_edges(np.asarray(ye, dtype=float), grp)
        xc_f = 0.5 * (np.asarray(ye[1:]) + np.asarray(ye[:-1]))
        for (lo, hi), (d, mw, mw2, m, m2), rc in zip(slices, cur, ref):
            D, MW, MW2, M, M2 = (apply_groups(a, grp) for a in (d, mw, mw2, m, m2))
            xc = group_centers(xc_f, rc[1], grp)
            r, er = _ratio_err(D, MW, MW2)
            rr, err = _ratio_err(D, M, M2)
            sl, dsl = ratio_slope(xc, D, MW, MW2)
            c2, ndf = shape_chi2(D, MW, MW2)
            tot = D.sum() / M.sum() if M.sum() > 0 else np.nan
            low = rel_err(*(apply_groups(a, grp) for a in rc[:3])) > MAX_REL_ERR
            for i in range(len(D)):
                rows.append(dict(run=key[0], channel=key[1], charge=key[2], level=key[3], variable=var,
                                 pd_lo=lo, pd_hi=hi, lo=e[i], hi=e[i + 1], x=xc[i], data=D[i], mc_rw=MW[i], mc=M[i],
                                 ratio=r[i], ratio_err=er[i], ratio_raw=rr[i], ratio_raw_err=err[i],
                                 slice_ratio_raw=tot, slope=sl, slope_err=dsl, chi2=c2, ndf=ndf,
                                 low_stat=bool(low[i])))
    return pd.DataFrame(rows)


def track_lines(s, level='comb'):
    """Text summary of tracks_reweighted: slope and chi2 / ndf per variable and p*_D slice (run sum)."""
    q = s[(s['run'] == 'all') & (s['level'] == level)] if not s.empty else s
    lines = [f'level {level}, D_M window, run1 + run2: data / reweighted MC vs the variable; slope = relative change',
             'per unit of the variable (sigma); chi2/ndf of data vs reweighted MC; raw = data/MC of the slice',
             f'{"ch":3s}{"chg":4s}{"variable":18s}{"p*_D":>9s}{"raw":>7s}{"slope":>16s}{"chi2/ndf":>12s}  first bin']
    for (ch, chg, var, lo, hi), h in q.groupby(['channel', 'charge', 'variable', 'pd_lo', 'pd_hi'], sort=True):
        h = h[h['ratio'].notna()].sort_values('lo')
        if h.empty:
            continue
        f = h.iloc[0]
        lines.append(f'{ch:3s}{chg:4s}{var:18s}{lo:4.1f}-{hi:3.1f}{f.slice_ratio_raw:7.3f}{f.slope:+8.3f}'
                     f'({f.slope_err:.3f}){f.chi2:7.1f}/{int(f.ndf):<4d}  {f.ratio:.3f}±{f.ratio_err:.3f}'
                     f' [{f.lo:g}-{f.hi:g}]')
    return lines


def cut_terms(cut):
    """Terms of an '&'-joined cut string: [(name, term)], name = 't<i>_<variable>' (B0_ and _my_mask dropped)."""
    import re
    out = []
    for i, term in enumerate(s.strip() for s in cut.split('&')):
        term = term.strip()
        while term.startswith('(') and term.endswith(')'):
            term = term[1:-1].strip()
        var = next((v for v in re.findall(r'[A-Za-z_][A-Za-z0-9_]*', term)), f'term{i}')
        out.append((f't{i}_' + var.replace('B0_', '').replace('_my_mask', ''), term))
    return out


def cut_variables(cut):
    """Branch names used by a cut string."""
    import re
    return sorted(set(re.findall(r'[A-Za-z_][A-Za-z0-9_]*', cut)))


def select_levels_cutflow(df, terms, tight_cut=LGB_TIGHT, lgb_comb=LGB_COMB):
    """--cutflow selections on candidates read without the offline cut; each level -> BCS, for the bases 'nocut'
    (no BDT cut, blinding veto) and 'comb' (lgb_comb): '<base>/none' (no offline-cut term), '<base>/full' (all terms,
    = the usual level), '<base>/nm1_<term>' (all terms but one: the efficiency of that term is full / nm1), and
    the no-offline-cut events in p*_D slices
    of their BCS candidate, '<base>/none|pD<lo>-<hi>' (cut-variable plots). Blinding: an event is removed if any of
    its candidates passes lgb_tight, with or without the offline cut (stricter than the other modes)."""
    keep = blind_event_mask(df, tight_cut)
    masks = {name: df.eval(term).to_numpy(dtype=bool) for name, term in terms}
    allm = np.logical_and.reduce(list(masks.values())) if masks else np.ones(len(df), dtype=bool)
    out = {}
    for base, cut, veto in (('nocut', None, True), ('comb', lgb_comb, False)):
        b = (keep if veto else np.ones(len(df), dtype=bool)) & \
            (df.eval(cut).to_numpy(dtype=bool) if cut else np.ones(len(df), dtype=bool))
        out[f'{base}/none'] = best_candidates(df[b])
        out[f'{base}/full'] = best_candidates(df[b & allm])
        for name, _ in terms:
            others = np.logical_and.reduce([masks[n] for n, _ in terms if n != name]) if len(terms) > 1 else \
                np.ones(len(df), dtype=bool)
            out[f'{base}/nm1_{name}'] = best_candidates(df[b & others])
        none = out[f'{base}/none']
        p = none['D_CMS_p'].to_numpy(dtype=float) if len(none) else np.zeros(0)
        for lo, hi in CUTFLOW_PD_SLICES:
            out[f'{base}/none|pD{lo:g}-{hi:g}'] = none[(p >= lo) & (p < hi)]
    return out, keep


def lepton_origin(df):
    """Origin of the reconstructed lepton from its generator mother and grandmother."""
    m = np.abs(df['ell_genMotherPDG'].to_numpy())
    out = np.full(len(df), 'other', dtype=object)
    out[np.isin(m, CHARMONIA)] = 'charmonium'
    out[np.isin(m, CHARM_HADRONS)] = 'charm'
    out[m == 15] = 'tau'
    out[np.isin(m, (511, 521))] = 'B'
    return out


def sample_labels(samples):
    """{component: frame} (util.classify_mc_dict) -> one frame with a 'sample' column; comb and hadB split by origin."""
    parts = []
    for comp, d in samples.items():
        if d is None or d.empty:
            continue
        d = d.copy()
        if comp in SPLIT_BY_ORIGIN:
            d['sample'] = [f'{comp}|{o}' for o in lepton_origin(d)]
        elif comp == 'bkg_fakeD' and 'B0_isContinuumEvent' in d:      # B3-inputs 1a: continuum vs BB events
            d['sample'] = np.where(d['B0_isContinuumEvent'].to_numpy() == 1, 'bkg_fakeD|qq', 'bkg_fakeD|BB')
        else:
            d['sample'] = comp
        parts.append(d)
    return pd.concat(parts) if parts else pd.DataFrame(columns=['sample'])


def input_group(sample):
    """MC groups of the --inputs mode."""
    if sample.startswith('bkg_fakeD|'):
        return 'fakeD|' + sample.split('|')[1]
    if sample == 'bkg_fakeD':
        return 'fakeD|BB'
    if sample.startswith('bkg_combinatorial') or sample.startswith('bkg_hadronicB_secondaryL'):
        return 'comb+hadB'
    if sample == 'bkg_continuum':
        return 'continuum'
    if sample.startswith('$') or sample == 'bkg_other_signal':
        return 'sig+norm'
    return 'other'


def d_parent(df):
    """Parent category of the reconstructed D+ from its generator mother and grandmother (D_PARENTS)."""
    m = np.abs(np.nan_to_num(df['D_genMotherPDG'].to_numpy(dtype=float))).astype(int)
    gm = np.abs(np.nan_to_num(df['D_genGMPDG'].to_numpy(dtype=float))).astype(int)
    out = np.full(len(df), 'other', dtype=object)
    out[m == 0] = 'none'
    out[m == 30443] = 'psi(3770)'
    out[np.isin(m, DS_STARSTAR)] = 'Ds**'
    out[np.isin(m, D_STARSTAR)] = 'D**'
    out[(m == D_STAR_PLUS) & ~np.isin(gm, B_MESONS)] = 'D*+<-other'
    out[(m == D_STAR_PLUS) & np.isin(gm, B_MESONS)] = 'D*+<-B'
    out[np.isin(m, B_MESONS)] = 'B'
    return out


def truth_labels(frame):
    """--truth labels: the --inputs group, with the D parent appended for the true-D groups ('comb+hadB|D**')."""
    g = frame['sample'].map(input_group).to_numpy(dtype=object)
    if 'D_genMotherPDG' not in frame or 'D_genGMPDG' not in frame:
        return g
    par = d_parent(frame)
    true = np.isin(g, TRUE_D_GROUPS)
    out = g.copy()
    out[true] = [f'{a}|{b}' for a, b in zip(g[true], par[true])]
    return out


def quantile_edges(df, variables, n=N_INPUT_BINS):
    """{variable: (edges, label)} with about n quantile bins of df (duplicates merged)."""
    out = {}
    for v in variables:
        x = df[v].to_numpy(dtype=float) if v in df else np.array([])
        x = x[np.isfinite(x)]
        if len(x) == 0:
            continue
        e = np.unique(np.quantile(x, np.linspace(0, 1, n + 1)))
        if len(e) < 3:
            e = np.linspace(x.min() - 0.5, x.max() + 0.5, 3)
        out[v] = (e, v)
    return out


# ------------------------------------------------------------------------------------------------
# histograms and summary (testable)
# ------------------------------------------------------------------------------------------------
def fold_hist(x, w, edges):
    x = np.clip(np.asarray(x, dtype=float), edges[0], np.nextafter(edges[-1], -np.inf))
    ok = np.isfinite(x)
    sw, _ = np.histogram(x[ok], edges, weights=w[ok])
    sw2, _ = np.histogram(x[ok], edges, weights=w[ok] ** 2)
    return sw, sw2


class Accumulator:
    """Sums of weights and squared weights per (run, channel, charge, level, interval, variable, sample)."""

    def __init__(self, variables=VARIABLES, input_vars=None, relabel=None, fixed=None):
        """variables None: quantile edges of input_vars from the first frame added (the first data sample), plus
        the fixed {variable: (edges, label)}."""
        self.variables = variables
        self.input_vars = input_vars
        self.fixed = fixed or {}
        self.relabel = relabel
        self.h = {}

    def add(self, df, keys, weight=None, sample='data'):
        if df is None or len(df) == 0:
            return
        if self.variables is None:
            self.variables = quantile_edges(df, self.input_vars)
            self.variables.update(self.fixed)
        if self.relabel is not None and sample != 'data' and 'sample' in df:
            df = df.assign(sample=df['sample'].map(self.relabel))
        for iv, sel in D_INTERVALS:
            d = df.query(sel)
            if d.empty:
                continue
            groups = [(sample, d)] if 'sample' not in d or sample == 'data' else list(d.groupby('sample'))
            for lab, g in groups:
                w = np.ones(len(g)) if weight is None else g[weight].to_numpy(dtype=float)
                for var, (edges, _) in self._vars_for(keys).items():
                    if var not in g:
                        continue
                    sw, sw2 = fold_hist(g[var].to_numpy(), w, edges)
                    k = tuple(keys) + (iv, var, lab)
                    if k in self.h:
                        self.h[k][0] += sw
                        self.h[k][1] += sw2
                    else:
                        self.h[k] = [sw, sw2]

    def _vars_for(self, keys):
        """Variables histogrammed for one selection (all by default)."""
        return self.variables

    def table(self):
        rows = []
        for (run, ch, charge, level, iv, var, lab), (sw, sw2) in self.h.items():
            e = self.variables[var][0]
            for i in range(len(sw)):
                rows.append((run, ch, charge, level, iv, var, lab, i, e[i], e[i + 1], sw[i], sw2[i]))
        t = pd.DataFrame(rows, columns=['run', 'channel', 'charge', 'level', 'interval', 'variable', 'sample', 'bin',
                                        'lo', 'hi', 'sumw', 'sumw2'])
        return add_run_sum(t)


KEY = ['run', 'channel', 'charge', 'level', 'interval']


def add_run_sum(t):
    """Append run 'all' = sum of run1 and run2 (other labels, e.g. 'offres', are not summed)."""
    r = t[t['run'].isin(['run1', 'run2'])] if not t.empty else t
    if r.empty:                         # nothing to sum (e.g. --inputs tables: 'all' and 'offres' only): unchanged
        return t
    t = t[t['run'] != 'all']
    s = r.groupby(['channel', 'charge', 'level', 'interval', 'variable', 'sample', 'bin', 'lo', 'hi'],
                  as_index=False)[['sumw', 'sumw2']].sum()
    s.insert(0, 'run', 'all')
    return pd.concat([t, s[t.columns]], ignore_index=True)


def table_edges(q):
    """Bin edges of the rows q of one variable."""
    b = q.groupby('bin')[['lo', 'hi']].first().sort_index()
    if b.empty:
        return np.array([0.0, 1.0])
    return np.append(b['lo'].to_numpy(dtype=float), b['hi'].to_numpy(dtype=float)[-1])


def data_mc(t, key, var):
    """Per-bin (centres, data, MC, MC sumw2) of one selection (key None: t holds one selection) and variable."""
    q = t[(t['variable'] == var)]
    if key is not None:
        for k, v in zip(KEY, key):
            q = q[q[k] == v]
    dat = q[q['sample'] == 'data'].sort_values('bin')
    mc = q[q['sample'] != 'data'].groupby('bin')[['sumw', 'sumw2']].sum()
    edges = table_edges(q)
    n = len(edges) - 1
    d = np.zeros(n)
    d[dat['bin'].to_numpy(dtype=int)] = dat['sumw'].to_numpy()
    m = np.zeros(n)
    m2 = np.zeros(n)
    m[mc.index.to_numpy(dtype=int)] = mc['sumw'].to_numpy()
    m2[mc.index.to_numpy(dtype=int)] = mc['sumw2'].to_numpy()
    return 0.5 * (edges[1:] + edges[:-1]), d, m, m2


def ratio_slope(x, d, m, m2):
    """Weighted straight-line fit r = r0 (1 + s (x - xbar)) of r = data/MC; xbar = MC-weighted mean of x.
    Returns (s, sigma_s) in units of 1/[x] (relative change of data/MC per unit of x)."""
    ok = (m > 0) & (d > 0)
    if ok.sum() < 3:
        return np.nan, np.nan
    x, d, m, m2 = x[ok], d[ok], m[ok], m2[ok]
    r = d / m
    var = d / m ** 2 + d ** 2 * m2 / m ** 4
    w = 1.0 / var
    xbar = np.sum(m * x) / np.sum(m)
    A = np.vstack([np.ones_like(x), x - xbar]).T
    cov = np.linalg.inv(A.T @ (A * w[:, None]))
    b = cov @ (A.T @ (w * r))
    r0, b1 = b
    s = b1 / r0
    ds = np.sqrt(cov[1, 1] / r0 ** 2 + b1 ** 2 * cov[0, 0] / r0 ** 4 - 2 * b1 * cov[0, 1] / r0 ** 3)
    return s, ds


def shape_chi2(d, m, m2):
    """chi2 of the data shape against the MC shape (MC scaled to the data total), bins with MC > 0; and ndf."""
    ok = m > 0
    if ok.sum() < 2 or d[ok].sum() <= 0:
        return np.nan, 0
    k = d[ok].sum() / m[ok].sum()
    var = np.maximum(d[ok], 1.0) + k ** 2 * m2[ok]
    return float(np.sum((d[ok] - k * m[ok]) ** 2 / var)), int(ok.sum() - 1)


def rel_err(d, m, m2):
    """Relative statistical error of data/MC (data Poisson, MC sumw2); inf where data or MC is empty."""
    d, m, m2 = (np.asarray(v, dtype=float) for v in (d, m, m2))
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where((d > 0) & (m > 0), np.sqrt(1.0 / np.where(d > 0, d, 1) + m2 / np.where(m > 0, m, 1) ** 2),
                        np.inf)


def merge_groups(curves, max_rel=MAX_REL_ERR):
    """Rule MERGE-20. curves: [(d, m, m2)] on the same bins. Contiguous groups [(start, stop)], built left to right:
    a group closes as soon as every curve with entries in it has rel_err <= max_rel (a curve with no data and no MC
    there shows no point and does not block); a last group that fails joins the one before. Decided from counts
    only."""
    curves = [tuple(np.asarray(a, dtype=float) for a in c) for c in curves]
    n = len(curves[0][0]) if curves else 0
    active = [c for c in curves if c[0].sum() > 0 and c[1].sum() > 0]
    if n == 0:
        return []
    if not active:
        return [(i, i + 1) for i in range(n)]
    groups, start = [], 0
    acc = np.zeros((len(active), 3))
    for i in range(n):
        acc += [(c[0][i], c[1][i], c[2][i]) for c in active]
        filled = [a for a in acc if a[0] > 0 or a[1] > 0]       # a curve empty here shows no point: no say
        if filled and all(rel_err(*a) <= max_rel for a in filled):
            groups.append((start, i + 1))
            start = i + 1
            acc[:] = 0
    if start < n:
        if groups:
            groups[-1] = (groups[-1][0], n)
        else:
            groups = [(0, n)]
    return groups


def apply_groups(a, groups):
    a = np.asarray(a, dtype=float)
    return np.array([a[i:j].sum() for i, j in groups])


def group_edges(edges, groups):
    return np.array([edges[i] for i, _ in groups] + [edges[groups[-1][1]]]) if groups else np.asarray(edges)


def group_centers(x, m, groups):
    """MC-weighted mean of the fine-bin centres x in each group (geometric mean of the centres where the MC is
    empty), so that empty bins merged into a group do not move its position."""
    x, m = np.asarray(x, dtype=float), np.asarray(m, dtype=float)
    out = []
    for i, j in groups:
        w = np.clip(m[i:j], 0, None)
        out.append(np.sum(w * x[i:j]) / w.sum() if w.sum() > 0 else x[i:j].mean())
    return np.array(out)


def _ref_run(run, runs):
    """Run whose counts decide the merge: the run sum for run1 / run2 (rule MERGE-20), else the run itself."""
    return 'all' if run in ('run1', 'run2') and 'all' in runs else run


def summarize(t):
    """Per selection: data, MC, data/MC; per variable the slope and shape chi2 on bins merged by rule MERGE-20
    (decided on the run sum for run1 / run2), the number of merged bins and the bins still above 20 %."""
    rows = []
    if t.empty:
        return pd.DataFrame()
    runs = set(t['run'])
    by_key = {k: g for k, g in t.groupby(KEY)}
    for key, q in t.groupby(KEY):
        vs = set(q['variable'])
        v0 = 'p_D_l' if 'p_D_l' in vs else sorted(vs)[0]      # no NaN in p_D_l; every event in one bin
        x, d, m, m2 = data_mc(q, None, v0)
        D, M, M2 = d.sum(), m.sum(), m2.sum()
        r = D / M if M > 0 else np.nan
        dr = r * np.sqrt(1.0 / D + M2 / M ** 2) if D > 0 and M > 0 else np.nan
        row = dict(zip(KEY, key), data=D, mc=M, ratio=r, ratio_err=dr,
                   low_stat=bool(not np.isfinite(dr) or dr > MAX_REL_ERR * r),
                   note='run1 e MC partly used in the BDT training' if key[0] == 'run1' and key[1] == 'e' else '')
        ref = by_key.get((_ref_run(key[0], runs),) + tuple(key[1:]), q)
        for var in [v for v in VARIABLES if v in vs] + sorted(vs - set(VARIABLES)):
            x, d, m, m2 = data_mc(q, None, var)
            _, dr_, mr, m2r = data_mc(ref, None, var)
            g = merge_groups([(dr_, mr, m2r)])
            x = group_centers(x, mr, g)
            d, m, m2 = apply_groups(d, g), apply_groups(m, g), apply_groups(m2, g)
            s, ds = ratio_slope(x, d, m, m2)
            c2, ndf = shape_chi2(d, m, m2)
            row[f'slope_{var}'] = s
            row[f'slope_err_{var}'] = ds
            row[f'shape_chi2_{var}'] = c2
            row[f'ndf_{var}'] = ndf
            row[f'nbins_{var}'] = len(g)
            row[f'lowstat_bins_{var}'] = int((rel_err(d, m, m2) > MAX_REL_ERR).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def input_ranking(s):
    """Long table: per selection and variable the shape chi2 / ndf of data vs MC, worst first per selection."""
    rows = []
    for _, r in s.iterrows():
        for c in r.index:
            if c.startswith('shape_chi2_'):
                v = c[len('shape_chi2_'):]
                ndf = r.get(f'ndf_{v}', 0)
                rows.append(dict({k: r[k] for k in KEY}, variable=v, shape_chi2=r[c], ndf=ndf,
                                 chi2_ndf=r[c] / ndf if ndf else np.nan, ratio=r['ratio']))
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(KEY + ['chi2_ndf'], ascending=[True] * len(KEY) + [False]).reset_index(drop=True)


# ------------------------------------------------------------------------------------------------
# --grid mode (testable)
# ------------------------------------------------------------------------------------------------
def fold_hist2d(x, y, w, xe, ye):
    """2D sums of w and w^2, finite overflow folded into the edge bins; entries with a non-finite x, y or w dropped."""
    x, y, w = (np.asarray(v, dtype=float) for v in (x, y, w))
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(w)
    x = np.clip(x, xe[0], np.nextafter(xe[-1], -np.inf))
    y = np.clip(y, ye[0], np.nextafter(ye[-1], -np.inf))
    sw, _, _ = np.histogram2d(x[ok], y[ok], [xe, ye], weights=w[ok])
    sw2, _, _ = np.histogram2d(x[ok], y[ok], [xe, ye], weights=w[ok] ** 2)
    return sw, sw2


class GridAccumulator:
    """2D sums per (run, channel, charge, level, interval, grid, sample); same add() interface as Accumulator."""

    def __init__(self, grids=GRIDS, intervals=GRID_INTERVALS, relabel=input_group):
        self.grids, self.intervals, self.relabel = grids, intervals, relabel
        self.h = {}

    def add(self, df, keys, weight=None, sample='data'):
        if df is None or len(df) == 0:
            return
        if self.relabel is not None and sample != 'data' and 'sample' in df:
            df = df.assign(sample=df['sample'].map(self.relabel))
        for iv, sel in self.intervals:
            d = df.query(sel)
            if d.empty:
                continue
            groups = [(sample, d)] if 'sample' not in d or sample == 'data' else list(d.groupby('sample'))
            for lab, g in groups:
                w = np.ones(len(g)) if weight is None else g[weight].to_numpy(dtype=float)
                for name, (xv, xe, yv, ye) in self.grids.items():
                    if xv not in g or yv not in g:
                        continue
                    sw, sw2 = fold_hist2d(g[xv].to_numpy(), g[yv].to_numpy(), w, xe, ye)
                    k = tuple(keys) + (iv, name, lab)
                    if k in self.h:
                        self.h[k][0] += sw
                        self.h[k][1] += sw2
                    else:
                        self.h[k] = [sw, sw2]

    def table(self):
        cols = ['run', 'channel', 'charge', 'level', 'interval', 'grid', 'sample', 'ix', 'iy', 'xlo', 'xhi', 'ylo',
                'yhi', 'sumw', 'sumw2']
        parts = []
        for (run, ch, charge, level, iv, name, lab), (sw, sw2) in self.h.items():
            _, xe, _, ye = self.grids[name]
            ix, iy = np.meshgrid(np.arange(len(xe) - 1), np.arange(len(ye) - 1), indexing='ij')
            ix, iy = ix.ravel(), iy.ravel()
            parts.append(pd.DataFrame(dict(run=run, channel=ch, charge=charge, level=level, interval=iv, grid=name,
                                           sample=lab, ix=ix, iy=iy, xlo=xe[ix], xhi=xe[ix + 1], ylo=ye[iy],
                                           yhi=ye[iy + 1], sumw=sw.ravel(), sumw2=sw2.ravel())))
        t = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)
        return add_grid_run_sum(t[cols])


def add_grid_run_sum(t):
    """Append run 'all' = run1 + run2."""
    r = t[t['run'].isin(['run1', 'run2'])] if not t.empty else t
    if r.empty:                         # nothing to sum (e.g. --inputs tables: 'all' and 'offres' only): unchanged
        return t
    t = t[t['run'] != 'all']
    s = r.groupby(['channel', 'charge', 'level', 'interval', 'grid', 'sample', 'ix', 'iy', 'xlo', 'xhi', 'ylo', 'yhi'],
                  as_index=False)[['sumw', 'sumw2']].sum()
    s.insert(0, 'run', 'all')
    return pd.concat([t, s[t.columns]], ignore_index=True)


class TruthAccumulator(Accumulator):
    """1D histograms with the labels of column col of the MC frames ('truth_sample': --truth; 'mode_sample',
    'mult_sample': --modes)."""

    def __init__(self, col='truth_sample', **kw):
        super().__init__(**kw)
        self.col = col

    def add(self, df, keys, weight=None, sample='data'):
        if df is not None and len(df) and sample != 'data' and self.col in df:
            df = df.assign(sample=df[self.col])
        super().add(df, keys, weight, sample)


class ParentCounter:
    """MC weight of comb+hadB true D in the D_M window per (run, channel, charge, level, p*_D range, |mother|,
    |grandmother|): which decays make the soft D."""

    def __init__(self, edges=PARENT_PD_EDGES):
        self.edges = np.asarray(edges, dtype=float)
        self.h = {}

    def add(self, df, keys, weight=None, sample='data'):
        if sample == 'data' or df is None or len(df) == 0 or 'truth_sample' not in df:
            return
        d = df[df['truth_sample'].str.startswith('comb+hadB|')].query(D_INTERVALS[0][1])
        if d.empty:
            return
        p = np.clip(d['D_CMS_p'].to_numpy(dtype=float), self.edges[0], np.nextafter(self.edges[-1], -np.inf))
        k = np.searchsorted(self.edges, p, side='right') - 1
        w = d[weight].to_numpy(dtype=float) if weight else np.ones(len(d))
        m = np.abs(np.nan_to_num(d['D_genMotherPDG'].to_numpy(dtype=float))).astype(int)
        gm = np.abs(np.nan_to_num(d['D_genGMPDG'].to_numpy(dtype=float))).astype(int)
        for kk, mm, gg, ww in zip(k, m, gm, w):
            key = tuple(keys) + (f'{self.edges[kk]:g}-{self.edges[kk + 1]:g}', int(mm), int(gg))
            self.h[key] = self.h.get(key, 0.0) + ww

    def table(self):
        cols = ['run', 'channel', 'charge', 'level', 'pD_range', 'mother', 'grandmother', 'mc']
        t = pd.DataFrame([k + (v,) for k, v in self.h.items()], columns=cols)
        if t.empty:
            return t
        r = t[t['run'].isin(['run1', 'run2'])].groupby(cols[1:-1], as_index=False)['mc'].sum()
        r.insert(0, 'run', 'all')
        t = pd.concat([t, r[cols]], ignore_index=True)
        tot = t.groupby(['run', 'channel', 'charge', 'level', 'pD_range'])['mc'].transform('sum')
        t['share'] = t['mc'] / tot
        return t.sort_values(['run', 'channel', 'charge', 'level', 'pD_range', 'mc'],
                             ascending=[True] * 5 + [False]).reset_index(drop=True)


_MODEL = {}


def _model_table():
    """bbbar_model.ModelTable, built once per process (decay file and PDG table of the repository)."""
    if 'm' not in _MODEL:
        import bbbar_model as bm
        _MODEL['m'] = bm.ModelTable()
    return _MODEL['m']


def mode_labels(frame, model=None):
    """--modes labels of an MC frame with column 'sample': (mode_sample, mult_sample, mode_key). For comb+hadB the
    decay of the ancestor B of the D (bbbar_model.classify_side, side 'D'): 'comb+hadB|<MODE_GROUPS entry>',
    'comb+hadB|<MULT_CLASSES entry>' and the final state as EvtGen names in canonical order (photons left out: PHOTOS
    adds them; ' ...' when the 7 stored slots are full, so daughters may be missing). Other rows: the --inputs group
    and an empty key."""
    import bbbar_model as bm
    import decay_table as dt
    g = frame['sample'].map(input_group).to_numpy(dtype=object)
    mode, mult = g.copy(), g.copy()
    key = np.full(len(frame), '', dtype=object)
    cb = np.flatnonzero(g == 'comb+hadB')
    if not len(cb):
        return mode, mult, key
    model = model or _model_table()
    dcols = [f'D_{b}_{i}_daughterPDG' for b in (511, 521) for i in range(dt.N_SLOTS)]
    sub = frame.iloc[cb].reset_index(drop=True)
    sub[dcols] = sub[dcols].fillna(dt.EMPTY)
    res = bm.classify_side(sub, 'D', model, prefix='')
    cls_ = res['m_class'].to_numpy(dtype=object)
    grp = np.array([MODE_GROUP_MAP[bm.CLASSES[c][2]] for c in cls_], dtype=object)
    sl = np.array([c.startswith('sl_') or c in ('py_sl', 'xu_lnu') for c in cls_])
    nb = res['n_body'].to_numpy(dtype=int)
    full = res['list_state'].to_numpy(dtype=int) > 0
    mu = np.where(sl, 'SL', np.where(full | (nb >= 7), 'had 7+ (list full)',
                                     np.char.add(np.char.add('had ', np.clip(nb, 2, 6).astype(str)), '-body')))
    mu = mu.astype(object)
    mu[cls_ == 'no_b'] = 'no B'
    b_abs = res['b_abs'].to_numpy(dtype=int)
    arr = np.full((len(sub), dt.N_SLOTS), dt.EMPTY, dtype=np.int64)
    for b in (511, 521):
        m = b_abs == b
        if m.any():
            arr[m] = sub.loc[:, [f'D_{b}_{i}_daughterPDG' for i in range(dt.N_SLOTS)]].to_numpy()[m].astype(np.int64)
    arr[arr == dt.PHOTON] = dt.EMPTY
    arr = dt.canonical_order(arr)
    pdl = model.modes.pdl
    uniq, inv = np.unique(np.column_stack([arr, full.astype(np.int64)]), axis=0, return_inverse=True)
    names = np.array([(pdl.names(u[:-1]) or '(no B)') + (' ...' if u[-1] else '') for u in uniq], dtype=object)
    mode[cb] = 'comb+hadB|' + grp
    mult[cb] = 'comb+hadB|' + mu
    key[cb] = names[np.ravel(inv)]
    return mode, mult, key


def _range_labels(x, edges):
    e = np.asarray(edges, dtype=float)
    k = np.searchsorted(e, np.clip(x, e[0], np.nextafter(e[-1], -np.inf)), side='right') - 1
    labs = np.array([f'{e[i]:g}-{e[i + 1]:g}' for i in range(len(e) - 1)], dtype=object)
    return labs[k]


class ModeCounter:
    """MC weight (and squared weight) of comb+hadB in the D_M window per (run, channel, charge, level, p*_D range,
    nROE range, model group, final state of the ancestor B of the D): which B decays make the soft D."""

    COLS = ['run', 'channel', 'charge', 'level', 'pD_range', 'nroe_range', 'group', 'mode', 'mc', 'mc2']

    def __init__(self, pd_edges=MODE_PD_EDGES, nroe_edges=MODE_NROE_EDGES):
        self.pd_edges, self.nroe_edges = pd_edges, nroe_edges
        self.parts = []

    def add(self, df, keys, weight=None, sample='data'):
        if sample == 'data' or df is None or len(df) == 0 or 'mode_key' not in df:
            return
        d = df[df['mode_sample'].str.startswith('comb+hadB|')].query(D_INTERVALS[0][1])
        if d.empty:
            return
        w = d[weight].to_numpy(dtype=float) if weight else np.ones(len(d))
        f = pd.DataFrame({'pD_range': _range_labels(d['D_CMS_p'].to_numpy(dtype=float), self.pd_edges),
                          'nroe_range': _range_labels(d['B0_nROE_Tracks_my_mask'].to_numpy(dtype=float),
                                                      self.nroe_edges),
                          'group': d['mode_sample'].str.split('|', n=1).str[1].to_numpy(),
                          'mode': d['mode_key'].to_numpy(), 'mc': w, 'mc2': w * w})
        f = f.groupby(['pD_range', 'nroe_range', 'group', 'mode'], as_index=False)[['mc', 'mc2']].sum()
        for k_, v_ in zip(self.COLS[:4], keys):
            f[k_] = v_
        self.parts.append(f[self.COLS])

    def table(self):
        if not self.parts:
            return pd.DataFrame(columns=self.COLS)
        t = pd.concat(self.parts, ignore_index=True)
        t = t.groupby(self.COLS[:-2], as_index=False)[['mc', 'mc2']].sum()
        r = t[t['run'].isin(['run1', 'run2'])].groupby(self.COLS[1:-2], as_index=False)[['mc', 'mc2']].sum()
        r.insert(0, 'run', 'all')
        return pd.concat([t, r[self.COLS]], ignore_index=True)


def mode_cells(tab, top=MODE_TOP, ref=MODE_REF_CELL):
    """Summary of the ModeCounter table: per selection and cell (p*_D range x nROE range, plus nROE 'all') the share of
    each model group and of the leading final states in comb+hadB, their MC error, and the enrichment = share in the
    cell / share in the reference cell (p*_D 1.2-3 GeV, all nROE). Rows with mode '<group>' are group totals; the
    final states are the top `top` per cell by MC weight."""
    cols = ['run', 'channel', 'charge', 'level']
    if tab.empty:
        return pd.DataFrame()
    t = tab.copy()
    alln = t.groupby(cols + ['pD_range', 'group', 'mode'], as_index=False)[['mc', 'mc2']].sum()
    alln['nroe_range'] = 'all'
    t = pd.concat([t, alln[t.columns]], ignore_index=True)
    grp = t.groupby(cols + ['pD_range', 'nroe_range', 'group'], as_index=False)[['mc', 'mc2']].sum()
    grp['mode'] = '<group>'
    out = []
    for key, g in pd.concat([grp[t.columns], t], ignore_index=True).groupby(cols):
        tot = g[g['mode'] == '<group>'].groupby(['pD_range', 'nroe_range'])['mc'].sum()
        g = g.assign(cell_mc=g.set_index(['pD_range', 'nroe_range']).index.map(tot).to_numpy(dtype=float))
        g['share'] = g['mc'] / g['cell_mc']
        g['share_err'] = np.sqrt(g['mc2']) / g['cell_mc']
        r = g[(g['pD_range'] == ref[0]) & (g['nroe_range'] == ref[1])].set_index(['group', 'mode'])['share']
        g['ref_share'] = g.set_index(['group', 'mode']).index.map(r).to_numpy(dtype=float)
        g['enrichment'] = g['share'] / g['ref_share']
        g['is_group'] = g['mode'] == '<group>'
        g = g.sort_values(['pD_range', 'nroe_range', 'is_group', 'mc'], ascending=[True, True, False, False])
        out.append(pd.concat([g[g['is_group']],
                              g[~g['is_group']].groupby(['pD_range', 'nroe_range']).head(top)]))
    s = pd.concat(out, ignore_index=True)
    s = s.sort_values(cols + ['pD_range', 'nroe_range', 'is_group', 'mc'],
                      ascending=[True] * 6 + [False, False]).reset_index(drop=True)
    return s.drop(columns='is_group')


class CandCounter:
    """Sums of w, w*n_cand, w*n_cand^2 and w^2 of the BCS candidates per (run, channel, charge, level, interval,
    variable, sample, bin) in p*_D and nROE (CAND_COUNT_VARS): the mean number of candidates per event, data vs MC.
    Levels with ALL_SUFFIX are skipped (there n_cand is counted once per candidate)."""

    COLS = ['run', 'channel', 'charge', 'level', 'interval', 'variable', 'sample', 'bin', 'lo', 'hi', 'sumw', 'sumwn',
            'sumwn2', 'sumw2']

    def __init__(self, variables=None):
        self.variables = variables or CAND_COUNT_VARS
        self.h = {}

    def add(self, df, keys, weight=None, sample='data'):
        if df is None or len(df) == 0 or str(keys[-1]).endswith(ALL_SUFFIX) or 'n_cand' not in df:
            return
        if sample != 'data' and 'sample' in df:
            df = df.assign(sample=df['sample'].map(input_group))
        for iv, sel in D_INTERVALS:
            d = df.query(sel)
            if d.empty:
                continue
            groups = [(sample, d)] if sample == 'data' or 'sample' not in d else list(d.groupby('sample'))
            for lab, g in groups:
                w = np.ones(len(g)) if weight is None else g[weight].to_numpy(dtype=float)
                n = g['n_cand'].to_numpy(dtype=float)
                for var, edges in self.variables.items():
                    sums = [fold_hist(g[var].to_numpy(), w * f, edges)[0] for f in (np.ones_like(n), n, n * n)]
                    sw2 = fold_hist(g[var].to_numpy(), w, edges)[1]
                    k = tuple(keys) + (iv, var, lab)
                    cur = self.h.setdefault(k, [np.zeros(len(edges) - 1) for _ in range(4)])
                    for i, a_ in enumerate(sums + [sw2]):
                        cur[i] += a_

    def table(self):
        rows = []
        for (run, ch, chg, lv, iv, var, lab), (sw, swn, swn2, sw2) in self.h.items():
            e = self.variables[var]
            for i in range(len(sw)):
                rows.append((run, ch, chg, lv, iv, var, lab, i, e[i], e[i + 1], sw[i], swn[i], swn2[i], sw2[i]))
        return add_count_run_sum(pd.DataFrame(rows, columns=self.COLS))


def add_count_run_sum(t):
    """Append run 'all' = run1 + run2 to a CandCounter table (unchanged if there is nothing to sum)."""
    r = t[t['run'].isin(['run1', 'run2'])] if not t.empty else t
    if r.empty:
        return t
    t = t[t['run'] != 'all']
    s = r.groupby(CandCounter.COLS[1:10], as_index=False)[['sumw', 'sumwn', 'sumwn2', 'sumw2']].sum()
    s.insert(0, 'run', 'all')
    return pd.concat([t, s[t.columns]], ignore_index=True)


def cand_means(tc):
    """Per selection, interval, variable and bin: mean number of candidates per event in data and in MC (all groups,
    and per group), their ratio and errors. Error of a mean: sqrt(variance / N_eff), N_eff = (sum w)^2 / sum w^2
    (data: N). low_stat: fewer than 25 data events (MERGE-20 on the count: 1/sqrt(25) = 20 %)."""
    rows = []
    if tc.empty:
        return pd.DataFrame()
    key = ['run', 'channel', 'charge', 'level', 'interval', 'variable', 'bin', 'lo', 'hi']
    for k, g in tc.groupby(key):
        dat = g[g['sample'] == 'data']
        mc = g[g['sample'] != 'data']

        def mean(sw, swn, swn2, sw2):
            if sw <= 0:
                return np.nan, np.nan
            mu = swn / sw
            var = max(swn2 / sw - mu * mu, 0.0)
            neff = sw * sw / sw2 if sw2 > 0 else 0.0
            return mu, np.sqrt(var / neff) if neff > 0 else np.nan
        dsum = dat[['sumw', 'sumwn', 'sumwn2']].sum()
        md, ed = mean(dsum['sumw'], dsum['sumwn'], dsum['sumwn2'], dsum['sumw'])
        msum = mc[['sumw', 'sumwn', 'sumwn2', 'sumw2']].sum()
        mm, em = mean(*msum.to_numpy())
        row = dict(zip(key, k), data=dsum['sumw'], mc=msum['sumw'], mean_data=md, mean_data_err=ed, mean_mc=mm,
                   mean_mc_err=em, mean_ratio=md / mm if mm and np.isfinite(mm) else np.nan,
                   low_stat=bool(dsum['sumw'] < 25))
        row['mean_ratio_err'] = row['mean_ratio'] * np.sqrt((ed / md) ** 2 + (em / mm) ** 2) if md and mm else np.nan
        for lab, h in mc.groupby('sample'):
            row[f'mean_mc_{lab}'] = mean(*h[['sumw', 'sumwn', 'sumwn2', 'sumw2']].sum().to_numpy())[0]
            row[f'frac_mc_{lab}'] = h['sumw'].sum() / msum['sumw'] if msum['sumw'] > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def cand_ratios(t, var):
    """Per selection pair (BCS level, same level before the BCS) and interval: data/MC on common MERGE-20 bins for the
    BCS candidates and for all candidates, and the double ratio (all / BCS). If the soft-D deficit is made by the
    BCS, data/MC of all candidates is flat where the BCS one falls."""
    rows = []
    q = t[(t['variable'] == var) & ~t['level'].str.endswith(ALL_SUFFIX)]
    have = set(map(tuple, t[KEY].drop_duplicates().to_numpy()))
    for key in sorted(set(map(tuple, q[KEY].drop_duplicates().to_numpy()))):
        kall = key[:3] + (key[3] + ALL_SUFFIX,) + key[4:]
        if kall not in have:
            continue
        e, xc, [(d1, m1, s1), (d2, m2, s2)] = _merged_curves(t, [key, kall], var)
        r1, e1 = _ratio_err(d1, m1, s1)
        r2, e2 = _ratio_err(d2, m2, s2)
        for j in range(len(e) - 1):
            rows.append(dict(zip(KEY, key), variable=var, lo=e[j], hi=e[j + 1], x=xc[j], data_bcs=d1[j], mc_bcs=m1[j],
                             ratio_bcs=r1[j], ratio_bcs_err=e1[j], data_all=d2[j], mc_all=m2[j], ratio_all=r2[j],
                             ratio_all_err=e2[j], double_ratio=r2[j] / r1[j] if r1[j] else np.nan,
                             low_stat=bool(max(rel_err(d1[j], m1[j], s1[j]), rel_err(d2[j], m2[j], s2[j])) > MAX_REL_ERR)))
    return pd.DataFrame(rows)


class CutflowAccumulator(Accumulator):
    """--cutflow histograms: p*_D and nROE for every level but the p*_D slices; the offline-cut variables only for
    '<base>/none' and its p*_D slices (keeps the table small)."""

    def __init__(self):
        v = {k: VARIABLES[k] for k in CUTFLOW_HIST_VARS}
        v.update(CUTFLOW_VARS)
        super().__init__(variables=v, relabel=input_group)

    def _vars_for(self, keys):
        lv = str(keys[-1])
        if '|' in lv:
            return {k: self.variables[k] for k in CUTFLOW_VARS}
        if lv.endswith('/none'):
            return self.variables
        return {k: self.variables[k] for k in CUTFLOW_HIST_VARS}


def _eff_err(a, b, a2, b2):
    """Efficiency a/b of a subset (sums of weights a <= b, squared weights a2 <= b2) and its error: the passing and
    failing parts are independent, var = ((1 - e)^2 a2 + e^2 (b2 - a2)) / b^2 (data: a2 = a, b2 = b)."""
    with np.errstate(divide='ignore', invalid='ignore'):
        e = np.where(b > 0, a / b, np.nan)
        v = ((1 - e) ** 2 * a2 + e ** 2 * np.maximum(b2 - a2, 0)) / b ** 2
    return e, np.sqrt(np.where(b > 0, v, np.nan))


def cutflow_eff(t, var='D_CMS_p'):
    """Per selection base (nocut, comb), offline-cut term and interval: the efficiency of the term (full / nm1) in data
    and MC on MERGE-20 bins (decided on the nm1 curves), their ratio, and data/MC before (none) and after (full) the
    offline cut. A term whose data/MC efficiency ratio falls at low p*_D makes (part of) the soft-D deficit.
    Per event, full is a subset of nm1; per bin it is almost one: the BCS may pick another candidate (another bin)
    (or another D_M interval) once the term is applied, so a bin efficiency can exceed 1 slightly (≈ 1.1 candidates per event, B3-cands-run1)
    and the binomial error is then approximate."""
    rows = []
    q = t[t['variable'] == var]
    have = set(map(tuple, q[KEY].drop_duplicates().to_numpy()))
    for key in sorted(k for k in have if k[3].endswith('/full')):
        base = key[3][:-len('/full')]
        terms = sorted({k[3].split('/nm1_', 1)[1] for k in have if k[:3] == key[:3] and k[4] == key[4]
                        and k[3].startswith(base + '/nm1_')})
        for term in terms:
            knm1 = key[:3] + (f'{base}/nm1_{term}',) + key[4:]
            knone = key[:3] + (f'{base}/none',) + key[4:]
            e, xc, [(dn, mn, sn), (df_, mf, sf), (d0, m0, s0)] = _merged_curves(t, [knm1, key, knone], var)
            ed, eed = _eff_err(df_, dn, df_, dn)
            em, eem = _eff_err(mf, mn, sf, sn)
            with np.errstate(divide='ignore', invalid='ignore'):
                er = ed / em
                err = er * np.sqrt((eed / ed) ** 2 + (eem / em) ** 2)
            r0, e0 = _ratio_err(d0, m0, s0)
            rf, ef = _ratio_err(df_, mf, sf)
            for j in range(len(e) - 1):
                rows.append(dict(zip(KEY, key[:3]), base=base, interval=key[4], term=term, variable=var, lo=e[j],
                                 hi=e[j + 1], x=xc[j], data_nm1=dn[j], mc_nm1=mn[j], eff_data=ed[j],
                                 eff_data_err=eed[j], eff_mc=em[j], eff_mc_err=eem[j], eff_ratio=er[j],
                                 eff_ratio_err=err[j], ratio_none=r0[j], ratio_none_err=e0[j], ratio_full=rf[j],
                                 ratio_full_err=ef[j],
                                 low_stat=bool(rel_err(dn[j], mn[j], sn[j]) > MAX_REL_ERR)))
    return pd.DataFrame(rows)


class MultiAccumulator:
    """Forwards add() to several accumulators."""

    def __init__(self, **accs):
        self.accs = accs

    def add(self, df, keys, weight=None, sample='data'):
        for a in self.accs.values():
            a.add(df, keys, weight=weight, sample=sample)


def truth_shares(t, var='D_CMS_p', cats=D_PARENTS):
    """Per selection and bin of var merged by rule MERGE-20 (data vs all MC, on the run sum): data/MC, the share of
    comb+hadB in the MC, and the share of each category (D parent; --modes: model group or multiplicity class) in
    comb+hadB (and in sig+norm)."""
    rows = []
    q = t[t['variable'] == var]
    runs = set(q['run'])
    for key, g in q.groupby(KEY):
        ref = q
        for k_, v_ in zip(KEY, (_ref_run(key[0], runs),) + tuple(key[1:])):
            ref = ref[ref[k_] == v_]
        _, dr, mr, m2r = data_mc(ref, None, var)
        grp = merge_groups([(dr, mr, m2r)])
        x, d, m, m2 = data_mc(g, None, var)
        e = group_edges(table_edges(g), grp)
        D, M, M2 = (apply_groups(a, grp) for a in (d, m, m2))
        r, er = _ratio_err(D, M, M2)
        n = len(e) - 1
        mc = g[g['sample'] != 'data']

        def by(prefix):
            out = {}
            for lab, h in mc[mc['sample'].str.startswith(prefix + '|')].groupby('sample'):
                y = np.zeros(len(x))
                hh = h.groupby('bin')['sumw'].sum()
                y[hh.index.to_numpy(int)] = hh.to_numpy()
                out[lab.split('|', 1)[1]] = apply_groups(y, grp)
            return out
        cb, sn = by('comb+hadB'), by('sig+norm')
        CB = sum(cb.values()) if cb else np.zeros(n)
        SN = sum(sn.values()) if sn else np.zeros(n)
        for j in range(n):
            row = dict(zip(KEY, key), variable=var, lo=e[j], hi=e[j + 1], data=D[j], mc=M[j], ratio=r[j],
                       ratio_err=er[j], low_stat=bool(rel_err(D[j], M[j], M2[j]) > MAX_REL_ERR),
                       cb_frac=CB[j] / M[j] if M[j] > 0 else np.nan, sn_frac=SN[j] / M[j] if M[j] > 0 else np.nan)
            for par in cats:
                row[f'cb_{par}'] = cb[par][j] / CB[j] if par in cb and CB[j] > 0 else 0.0
                row[f'sn_{par}'] = sn[par][j] / SN[j] if par in sn and SN[j] > 0 else 0.0
            rows.append(row)
    return pd.DataFrame(rows)


def _ratio_err(d, m, m2):
    """data/MC and its statistical error (data and MC); for d = 0 the data error of one event, 1/m."""
    with np.errstate(divide='ignore', invalid='ignore'):
        r = np.where(m > 0, d / m, np.nan)
        e = np.sqrt(np.maximum(d, 1.0) / m ** 2 + r ** 2 * m2 / m ** 2)
        e = np.where(m > 0, e, np.nan)
    return r, e


def _grid_pivot(t):
    """Window and sideband sums per cell: (cells frame, matrix W, column list [(value, interval, sample)])."""
    q = t[t['interval'].isin(['win', 'sb'])]
    cell = GRID_KEY + ['ix', 'iy', 'xlo', 'xhi', 'ylo', 'yhi']
    long = pd.concat([q.assign(value='sumw', v=q['sumw']), q.assign(value='sumw2', v=q['sumw2'])])
    w = long.pivot_table(index=cell, columns=['value', 'interval', 'sample'], values='v', aggfunc='sum',
                         fill_value=0.0)
    return w.index.to_frame(index=False), w.to_numpy(dtype=float), list(w.columns)


def _estimates(W, cols, cont_alt=CONT_SCALE_ALT):
    """Per row of W (sums per (value, interval, sample)): data, MC per group, data/MC, R_fD, R_cb, R_cb with
    continuum x cont_alt, R_trueD and their statistical errors (data and MC), as a dict of arrays."""
    W = np.atleast_2d(W)
    idx = {c: k for k, c in enumerate(cols)}

    def get(v, iv, labs):
        tot = np.zeros(len(W))
        for lab in labs:
            k = idx.get((v, iv, lab))
            if k is not None:
                tot = tot + W[:, k]
        return tot

    out = {}
    groups = list(INPUT_GROUPS)
    for iv in ('win', 'sb'):
        out[f'data_{iv}'] = get('sumw', iv, ['data'])
        out[f'mc_{iv}'] = get('sumw', iv, groups)
        for g in groups:
            out[f'{g}_{iv}'] = get('sumw', iv, [g])
        out[f'ratio_{iv}'], out[f'ratio_err_{iv}'] = _ratio_err(out[f'data_{iv}'], out[f'mc_{iv}'],
                                                                get('sumw2', iv, groups))
        out[f'rel_err_{iv}'] = rel_err(out[f'data_{iv}'], out[f'mc_{iv}'], get('sumw2', iv, groups))
    nonfake = [g for g in groups if g not in FAKE_GROUPS]
    with np.errstate(divide='ignore', invalid='ignore'):
        Ds, F, V_F = get('sumw', 'sb', ['data']), get('sumw', 'sb', FAKE_GROUPS), get('sumw2', 'sb', FAKE_GROUPS)
        N, V_N = get('sumw', 'sb', nonfake), get('sumw2', 'sb', nonfake)
        rf = np.where(F > 0, (Ds - N) / F, np.nan)
        v_rf = (Ds + V_N) / F ** 2 + rf ** 2 * V_F / F ** 2
        out['R_fD'], out['R_fD_err'] = rf, np.sqrt(v_rf)
        Dw = get('sumw', 'win', ['data'])
        Fw, V_Fw = get('sumw', 'win', FAKE_GROUPS), get('sumw2', 'win', FAKE_GROUPS)
        fake_w = np.where(Fw > 0, rf * Fw, 0.0)                 # no fake D in the window: nothing to subtract
        v_fake_w = np.where(Fw > 0, rf ** 2 * V_Fw + Fw ** 2 * v_rf, 0.0)

        def estimate(num_groups, fixed, fixed_scale=None):
            fixed_scale = fixed_scale or {}
            S, V_S = get('sumw', 'win', num_groups), get('sumw2', 'win', num_groups)
            fx = np.zeros(len(W))
            v_fx = np.zeros(len(W))
            for g in fixed:
                fx = fx + fixed_scale.get(g, 1.0) * get('sumw', 'win', [g])
                v_fx = v_fx + fixed_scale.get(g, 1.0) ** 2 * get('sumw2', 'win', [g])
            R = np.where(S > 0, (Dw - fake_w - fx) / S, np.nan)
            return R, np.sqrt((Dw + v_fake_w + v_fx) / S ** 2 + R ** 2 * V_S / S ** 2)

        out['R_cb'], out['R_cb_err'] = estimate(['comb+hadB'], ['continuum', 'sig+norm', 'other'])
        out['R_cb_cont_alt'], out['R_cb_cont_alt_err'] = estimate(['comb+hadB'], ['continuum', 'sig+norm', 'other'],
                                                                  {'continuum': cont_alt})
        out['R_trueD'], out['R_trueD_err'] = estimate(['comb+hadB', 'sig+norm', 'continuum'], ['other'])
        mw = out['mc_win']
        out['cb_frac_win'] = np.where(mw > 0, out['comb+hadB_win'] / mw, np.nan)
        out['fake_frac_win'] = np.where(mw > 0, Fw / mw, np.nan)
    return out


def _passes(est, scheme, active):
    """Rule MERGE-20 criterion of one merged cell. 'Rcb': error of R_cb <= 0.2 (absolute, R_cb is a ratio near 1);
    'ratio': relative error of window and sideband data/MC <= 0.2 (intervals empty in the whole row ignored)."""
    if scheme == 'Rcb':
        return bool(np.all(est['R_cb_err'] <= MAX_REL_ERR))
    return all(bool(np.all(est[f'rel_err_{iv}'] <= MAX_REL_ERR)) for iv in active)


def grid_summary_cells(t, cont_alt=CONT_SCALE_ALT):
    """Per cell of t (no merging): the estimates of _estimates."""
    if t.empty:
        return pd.DataFrame()
    cells, W, cols = _grid_pivot(t)
    est = _estimates(W, cols, cont_alt)
    out = pd.concat([cells, pd.DataFrame(est)], axis=1)
    out['cont_alt'] = cont_alt
    out['note'] = np.where((out['run'] == 'run1') & (out['channel'] == 'e'),
                           'run1 e MC partly used in the BDT training', '')
    return out


def grid_merge_map(t, scheme):
    """Rule MERGE-20 along y in each row (channel, charge, level, grid, ix): groups of iy decided on the run sum
    ('all'; the run itself when there is no run sum) and used for every run. {row key: [(iy start, iy stop)]}."""
    cells, W, cols = _grid_pivot(t)
    runs = set(cells['run'])
    ref = 'all' if 'all' in runs else None
    out = {}
    for key, g in cells.groupby(['run', 'channel', 'charge', 'level', 'grid', 'ix']):
        if ref is not None and key[0] != ref:
            continue
        rk = key[1:]
        g = g.sort_values('iy')
        n = len(ALL_GRIDS[rk[3]][3]) - 1
        M = np.zeros((n, W.shape[1]))
        M[g['iy'].to_numpy(int)] = W[g.index.to_numpy()]
        tot = _estimates(M.sum(axis=0), cols)
        active = [iv for iv in ('win', 'sb') if tot[f'data_{iv}'][0] > 0 and tot[f'mc_{iv}'][0] > 0]
        groups, start, acc = [], 0, np.zeros(W.shape[1])
        for i in range(n):
            acc = acc + M[i]
            if _passes(_estimates(acc, cols), scheme, active):
                groups.append((start, i + 1))
                start, acc = i + 1, np.zeros(W.shape[1])
        if start < n:
            groups = groups[:-1] + [(groups[-1][0], n)] if groups else [(0, n)]
        out[rk] = groups
    return out


def merge_grid_table(t, gmap):
    """t with the iy bins of each row merged by gmap (rows without an entry: unchanged)."""
    t = t.copy()
    new_iy = t['iy'].to_numpy().copy()
    ylo, yhi = t['ylo'].to_numpy(dtype=float).copy(), t['yhi'].to_numpy(dtype=float).copy()
    for rk, idx in t.groupby(['channel', 'charge', 'level', 'grid', 'ix']).indices.items():
        groups = gmap.get(rk)
        if not groups:
            continue
        ye = ALL_GRIDS[rk[3]][3]
        lut = np.empty(len(ye) - 1, dtype=int)
        for k, (a, b) in enumerate(groups):
            lut[a:b] = k
        iy = t['iy'].to_numpy()[idx]
        new_iy[idx] = lut[iy]
        ylo[idx] = [ye[groups[k][0]] for k in lut[iy]]
        yhi[idx] = [ye[groups[k][1]] for k in lut[iy]]
    t['iy'], t['ylo'], t['yhi'] = new_iy, ylo, yhi
    k = ['run', 'channel', 'charge', 'level', 'interval', 'grid', 'sample', 'ix', 'iy', 'xlo', 'xhi', 'ylo', 'yhi']
    return t.groupby(k, as_index=False)[['sumw', 'sumw2']].sum()


def grid_summary(t, cont_alt=CONT_SCALE_ALT):
    """Per merged cell, two merge schemes (column 'merge'; rule MERGE-20): 'Rcb' (bins merged until the error of
    R_cb is <= 0.2; read R_cb, R_cb_cont_alt, R_trueD from these rows) and 'ratio' (until the window and sideband
    data/MC are known to 20 %; read ratio_win, ratio_sb, R_fD from these). low_stat: still above 20 %."""
    if t.empty:
        return pd.DataFrame()
    parts = []
    for scheme in ('Rcb', 'ratio'):
        s = grid_summary_cells(merge_grid_table(t, grid_merge_map(t, scheme)), cont_alt)
        s.insert(5, 'merge', scheme)
        if scheme == 'Rcb':
            s['low_stat'] = ~(s['R_cb_err'] <= MAX_REL_ERR)
        else:
            s['low_stat'] = ~((s['rel_err_win'] <= MAX_REL_ERR)
                              & ((s['rel_err_sb'] <= MAX_REL_ERR) | (s['data_sb'] + s['mc_sb'] == 0)))
        parts.append(s)
    return pd.concat(parts, ignore_index=True)


def grid_transfer(t, grid='fakeD_x_pD'):
    """Fake-D transfer test: per (run, channel, charge, level), in x bins of grid (summed over y) merged by rule
    MERGE-20 with edges common to all D_M intervals (decided on the run sum), data/MC and the fake-D share of the MC
    in each D_M interval."""
    if t.empty:
        return pd.DataFrame()
    q = t[t['grid'] == grid]
    xe = GRIDS[grid][1]
    n = len(xe) - 1
    ivs = [iv for iv, _ in GRID_INTERVALS]

    def arrays(g):
        out = {}
        for iv in ivs:
            h = g[g['interval'] == iv]
            d, m, m2, f = (np.zeros(n) for _ in range(4))
            hd = h[h['sample'] == 'data'].groupby('ix')['sumw'].sum()
            hm = h[h['sample'] != 'data'].groupby('ix')[['sumw', 'sumw2']].sum()
            hf = h[h['sample'].isin(FAKE_GROUPS)].groupby('ix')['sumw'].sum()
            d[hd.index.to_numpy(int)] = hd.to_numpy()
            m[hm.index.to_numpy(int)] = hm['sumw'].to_numpy()
            m2[hm.index.to_numpy(int)] = hm['sumw2'].to_numpy()
            f[hf.index.to_numpy(int)] = hf.to_numpy()
            out[iv] = (d, m, m2, f)
        return out

    by = {k: arrays(g) for k, g in q.groupby(['run', 'channel', 'charge', 'level'])}
    runs = {k[0] for k in by}
    rows = []
    for k, a in by.items():
        ref = by.get((_ref_run(k[0], runs),) + k[1:], a)
        groups = merge_groups([ref[iv][:3] for iv in ivs])
        for iv in ivs:
            d, m, m2, f = (apply_groups(v, groups) for v in a[iv])
            r, e = _ratio_err(d, m, m2)
            for j, (lo, hi) in enumerate(groups):
                if d[j] == 0 and m[j] == 0:
                    continue
                rows.append(dict(run=k[0], channel=k[1], charge=k[2], level=k[3], grid=grid, ix=j, xlo=xe[lo],
                                 xhi=xe[hi], interval=iv, data=d[j], mc=m[j], fake=f[j], ratio=r[j], ratio_err=e[j],
                                 fake_frac=f[j] / m[j] if m[j] > 0 else np.nan,
                                 low_stat=bool(rel_err(d[j], m[j], m2[j]) > MAX_REL_ERR)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------
# plots (US Letter)
# ------------------------------------------------------------------------------------------------
LETTER = (8.5, 11.0)
PLOT_GROUPS = (('signal + norm. (B→D(*)(*)ℓν/τν)', lambda s: s.startswith('$') or s == 'bkg_other_signal'),
               ('comb', lambda s: s.startswith('bkg_combinatorial')),
               ('hadB', lambda s: s.startswith('bkg_hadronicB_secondaryL')),
               ('continuum', lambda s: s == 'bkg_continuum'),
               ('fakeD (continuum events)', lambda s: s == 'bkg_fakeD|qq'),
               ('fakeD (BB events)', lambda s: s in ('bkg_fakeD|BB', 'bkg_fakeD')),
               ('fakeL', lambda s: s == 'bkg_fakeL'),
               ('fakeTracks', lambda s: s == 'bkg_fakeTracks'),
               ('other TDTl', lambda s: s == 'bkg_other_TDTl'))


def plot_group(sample):
    for name, f in PLOT_GROUPS:
        if f(sample):
            return name
    return 'other'


def _sel(t, **kw):
    q = t
    for k, v in kw.items():
        q = q[q[k] == v]
    return q


def _grid(fig, title):
    fig.suptitle(title, fontsize=9)
    return fig.subplots(3, 3).ravel()


def _var_labels(variables):
    return [(v, lab) for v, (_, lab) in (variables or VARIABLES).items()]


def _merged_curves(t, keys, var):
    """Rule MERGE-20 for curves shown together: common groups decided on the reference runs of all curves.
    Returns (edges, MC-weighted centres, [(d, m, m2)]) on the merged bins."""
    runs = set(t['run'])
    full = [data_mc(t, k, var) for k in keys]
    refs = [data_mc(t, (_ref_run(k[0], runs),) + tuple(k[1:]), var) for k in keys]
    g = merge_groups([(d, m, m2) for _, d, m, m2 in refs])
    q = t[t['variable'] == var]
    for k, v in zip(KEY, keys[0]):
        q = q[q[k] == v]
    e = group_edges(table_edges(q), g)
    xc = group_centers(refs[0][0], np.sum([r[2] for r in refs], axis=0), g)
    return e, xc, [(apply_groups(d, g), apply_groups(m, g), apply_groups(m2, g)) for _, d, m, m2 in full]


def _ratio_page(pdf, plt, t, curves, title, variables=None):
    """curves: [(label, key tuple)]; 3 x 3 panels of data/MC per variable (variables: [(name, label)], <= 9).
    Bins merged by rule MERGE-20 with edges common to the curves of a panel; points still above 20 % hollow."""
    fig = plt.figure(figsize=LETTER)
    axes = _grid(fig, title)
    for ax in axes[len(variables or _var_labels(None)):]:
        ax.axis('off')
    for ax, (var, lab) in zip(axes, variables or _var_labels(None)):
        if not curves:
            continue
        edges, x, arrs = _merged_curves(t, [k for _, k in curves], var)
        hw = np.vstack([x - edges[:-1], edges[1:] - x])           # bar spans the merged bin
        for (cl, key), (d, m, m2) in zip(curves, arrs):
            ok = m > 0
            if not ok.any():
                continue
            r, e = _ratio_err(d, m, m2)
            low = rel_err(d, m, m2) > MAX_REL_ERR
            h = ax.errorbar(x[~low], r[~low], xerr=hw[:, ~low], yerr=e[~low], fmt='.', ms=3, lw=0.7, label=cl)
            if low.any():
                ax.errorbar(x[low], r[low], xerr=hw[:, low], yerr=e[low], fmt='o', ms=3, lw=0.5, mfc='none',
                            color=h[0].get_color(), alpha=0.5)
        ax.axhline(1, color='grey', lw=0.5)
        ax.set_xlabel(lab, fontsize=7)
        ax.set_ylabel('data / MC', fontsize=7)
        ax.set_ylim(0.0, 2.0)
        ax.tick_params(labelsize=6)
    axes[0].legend(fontsize=5)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    pdf.savefig(fig)
    plt.close(fig)


def _stack_page(pdf, plt, t, key, title, by_origin=False, variables=None, groups=None):
    fig = plt.figure(figsize=LETTER)
    axes = _grid(fig, title)
    variables = variables or _var_labels(None)
    for ax in axes[len(variables):]:
        ax.axis('off')
    q0 = _sel(t, **dict(zip(KEY, key)))
    for ax, (var, lab) in zip(axes, variables):
        q = q0[q0['variable'] == var]
        edges, _, [(dm, mm, mm2)] = _merged_curves(t, [key], var)       # rule MERGE-20: data vs all MC
        fine = table_edges(q)
        g = [(int(np.searchsorted(fine, a)), int(np.searchsorted(fine, b))) for a, b in zip(edges[:-1], edges[1:])]
        width = np.diff(edges)
        mc = q[q['sample'] != 'data'].copy()
        if groups is not None:
            mc['group'] = mc['sample']
            order = list(groups)
        elif by_origin:
            mc = mc[mc['sample'].str.contains('|', regex=False)]
            mc['group'] = mc['sample'].str.split('|').str[1]
            order = list(ORIGINS)
        else:
            mc['group'] = mc['sample'].map(plot_group)
            order = [g for g, _ in PLOT_GROUPS] + ['other']
        nf = len(fine) - 1
        bottom = np.zeros(len(width))
        for grp in order:
            y = np.zeros(nf)
            gg = mc[mc['group'] == grp].groupby('bin')['sumw'].sum()
            y[gg.index.to_numpy(dtype=int)] = gg.to_numpy()
            if y.sum() <= 0:
                continue
            y = apply_groups(y, g) / width
            ax.bar(edges[:-1], y, width=width, bottom=bottom, align='edge', label=grp, lw=0)
            bottom += y
        if not by_origin:
            ax.errorbar(0.5 * (edges[1:] + edges[:-1]), dm / width, xerr=0.5 * width, yerr=np.sqrt(dm) / width,
                        fmt='k.', ms=3, lw=0.7, label='data')
        ax.set_ylabel('entries / bin width', fontsize=6)
        ax.set_xlabel(lab, fontsize=7)
        ax.tick_params(labelsize=6)
    axes[0].legend(fontsize=5)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    pdf.savefig(fig)
    plt.close(fig)


def _text_pages(pdf, plt, lines, title, per_page=70):
    for i in range(0, max(len(lines), 1), per_page):
        fig = plt.figure(figsize=LETTER)
        fig.text(0.05, 0.97, title, fontsize=9, va='top')
        fig.text(0.05, 0.94, '\n'.join(lines[i:i + per_page]), fontsize=5.6, family='monospace', va='top')
        pdf.savefig(fig)
        plt.close(fig)


def summary_lines(s):
    lines = [f'{"run":5s}{"ch":3s}{"chg":4s}{"level":6s}{"int":4s}{"data":>9s}{"MC":>10s}{"data/MC":>13s}  '
             'relative slope of data/MC per unit [x] (sigma): p*_D, p*_l, p_D_l, MissM2, nROE']
    for _, r in s.iterrows():
        sl = '  '.join(f'{r.get("slope_" + v, np.nan):+.3f}({r.get("slope_err_" + v, np.nan):.3f})'
                       for v in ('D_CMS_p', 'ell_CMS_p', 'p_D_l', 'B0_recMissM2', 'B0_nROE_Tracks_my_mask'))
        lines.append(f'{r["run"]:5s}{r["channel"]:3s}{r["charge"]:4s}{r["level"]:6s}{r["interval"]:4s}'
                     f'{r["data"]:9.0f}{r["mc"]:10.1f}{r["ratio"]:8.3f}±{r["ratio_err"]:.3f}  {sl}'
                     + ('  *' if r.get('note') else ''))
    lines.append('* run1 e MC was partly used in the BDT training: after a BDT cut its MC can be biased.')
    return lines


def make_pdf(t, s, path, meta):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    os.makedirs(os.path.dirname(path), exist_ok=True)
    chans = sorted(set(t['channel']))
    charges = [c for c in ('CC', 'WC') if c in set(t['charge'])]
    have = set(map(tuple, t[KEY].drop_duplicates().to_numpy()))
    with PdfPages(path) as pdf:
        head = [f'B3 diagnostics ({meta["date"]}), MC before the tuning (PID x {MC_SCALE})',
                f'levels: nocut (no BDT cut), comb ({meta["lgb_comb"]}), qq ({CONTINUUM_SLICE}); each -> BCS',
                f'blinding: events with a candidate passing {meta["lgb_tight"]} removed from nocut and qq',
                '(SR never unblinded; WC-tight blind until B9); data counts of removed events are not computed.',
                'rule MERGE-20: adjacent bins merged until data/MC is known to 20 % (decided on the run sum, shared by the '
                'curves of a panel); hollow points: still above 20 %; slopes and chi2 on the merged bins', '']
        _text_pages(pdf, plt, head + summary_lines(s), 'Summary: data/MC per selection')
        for ch in chans:
            for chg in charges:
                curves = [(f'{lv} {iv}', ('all', ch, chg, lv, iv)) for lv in ('nocut', 'comb') for iv in ('win', 'sb')
                          if ('all', ch, chg, lv, iv) in have]
                _ratio_page(pdf, plt, t, curves, f'{ch} {chg}: data/MC, window vs sidebands, before vs after lgb_comb')
                curves = [(f'{run} {lv} win', (run, ch, chg, lv, 'win')) for lv in ('nocut', 'comb')
                          for run in ('run1', 'run2') if (run, ch, chg, lv, 'win') in have]
                _ratio_page(pdf, plt, t, curves, f'{ch} {chg}: data/MC per run (D_M window)')
                curves = [(f'qq {iv}', ('all', ch, chg, 'qq', iv)) for iv in ('win', 'sb')
                          if ('all', ch, chg, 'qq', iv) in have]
                _ratio_page(pdf, plt, t, curves, f'{ch} {chg}: data/MC in the continuum slice ({CONTINUUM_SLICE})')
                for lv in ('nocut', 'comb'):
                    if ('all', ch, chg, lv, 'win') in have:
                        _stack_page(pdf, plt, t, ('all', ch, chg, lv, 'win'),
                                    f'{ch} {chg} {lv}, D_M window: MC by truth component, data')
                if ('all', ch, chg, 'comb', 'win') in have:
                    _stack_page(pdf, plt, t, ('all', ch, chg, 'comb', 'win'),
                                f'{ch} {chg} comb, D_M window: comb + hadB by lepton origin', by_origin=True)


def make_pdf_inputs(t, rank, path, meta):
    """Pages of the --inputs mode."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    os.makedirs(os.path.dirname(path), exist_ok=True)
    chans = sorted(set(t['channel']))
    charges = [c for c in ('CC', 'WC') if c in set(t['charge'])]
    have = set(map(tuple, t[KEY].drop_duplicates().to_numpy()))
    names = [v for v in meta['inputs'] if v in set(t['variable'])]
    chunks = [[(v, v) for v in names[i:i + 9]] for i in range(0, len(names), 9)]
    with PdfPages(path) as pdf:
        head = [f'B3 BDT-input diagnostics ({meta["date"]}), MC before the tuning (PID x {MC_SCALE}); '
                'decision B3-inputs',
                f'levels: nocut (no BDT cut), comb ({meta["lgb_comb"]}); slices of the no-cut BCS candidate: '
                'cont/comb = continuum_prob/combinatorial_prob in [0, 0.2), [0.2, 0.5), [0.5, 1]',
                'offres: off-resonance data vs MC (pure continuum; ROE Mbc/DeltaE corrected to 10.58 GeV as in 5a)',
                f'blinding: events with a candidate passing {meta["lgb_tight"]} removed from nocut and its slices',
                'rule MERGE-20: adjacent bins merged until data/MC is known to 20 % (decided on the run sum, shared by the '
                'curves of a panel); hollow points: still above 20 %; slopes and chi2 on the merged bins', '',
                'Inputs ranked by shape chi2/ndf of data vs MC (MC scaled to the data), 5 worst per selection:', '']
        lines = []
        for key, g in rank.groupby(KEY, sort=False):
            if key[0] not in ('all', 'offres'):
                continue
            worst = ', '.join(f'{r.variable} {r.chi2_ndf:.1f}' for r in g.head(5).itertuples())
            lines.append(f'{key[0]:6s} {key[1]:2s} {key[2]} {key[3]:14s} {key[4]:3s} data/MC {g.ratio.iloc[0]:.3f}: {worst}')
        _text_pages(pdf, plt, head + lines, 'Summary: BDT inputs, data vs MC')
        for ch in chans:
            for chg in charges:
                cands = [('nocut sb', 'all', 'nocut', 'sb'), ('nocut win', 'all', 'nocut', 'win'),
                         ('comb sb', 'all', 'comb', 'sb'), ('comb win', 'all', 'comb', 'win'),
                         ('offres nocut sb', 'offres', 'nocut', 'sb'), ('offres nocut win', 'offres', 'nocut', 'win')]
                curves = [(lab, (run, ch, chg, lv, iv)) for lab, run, lv, iv in cands if (run, ch, chg, lv, iv) in have]
                for i, vs in enumerate(chunks):
                    _ratio_page(pdf, plt, t, curves, f'{ch} {chg}: BDT inputs, data/MC ({i + 1}/{len(chunks)})', vs)
                for tag, var in INPUT_SLICES:
                    curves = [(f'{var} {nm} sb', ('all', ch, chg, f'nocut/{tag}_{nm}', 'sb')) for _, _, nm in SLICE_EDGES
                              if ('all', ch, chg, f'nocut/{tag}_{nm}', 'sb') in have]
                    for i, vs in enumerate(chunks):
                        _ratio_page(pdf, plt, t, curves, f'{ch} {chg}: no-cut sidebands in slices of {var} '
                                    f'({i + 1}/{len(chunks)})', vs)
                if ('all', ch, chg, 'nocut', 'sb') in have:
                    for i, vs in enumerate(chunks):
                        _stack_page(pdf, plt, t, ('all', ch, chg, 'nocut', 'sb'),
                                    f'{ch} {chg} nocut, D_M sidebands: MC by group, data ({i + 1}/{len(chunks)})',
                                    variables=vs, groups=INPUT_GROUPS)


GRID_LABELS = {'fakeD_prob': 'fakeD_prob', 'combinatorial_prob': 'combinatorial_prob', 'D_CMS_p': 'p*_D [GeV]',
               'B0_nROE_Tracks_my_mask': 'nROE tracks'}


def _heatmap(ax, cells, col, err_col, grid, title, vmin=0.6, vmax=1.4):
    """One grid as colored merged cells of col (centered at 1; value and error written in each cell). Rows at
    fakeD_prob / combinatorial_prob with no entry are cropped; grey = empty; hatched = still above 20 %
    (rule MERGE-20). Returns the color mapping for a colorbar."""
    import matplotlib
    from matplotlib.patches import Rectangle
    xv, xe, yv, ye = ALL_GRIDS[grid]
    cmap = matplotlib.colormaps['RdBu_r']
    norm = matplotlib.colors.Normalize(vmin, vmax)
    ax.set_facecolor('lightgrey')
    rows = []
    for c in cells.itertuples(index=False):
        v, e = getattr(c, col), getattr(c, err_col)
        if not np.isfinite(v):
            continue
        x0, x1 = np.searchsorted(xe, c.xlo), np.searchsorted(xe, c.xhi)
        y0, y1 = np.searchsorted(ye, c.ylo), np.searchsorted(ye, c.yhi)
        low = bool(getattr(c, 'low_stat', False))
        ax.add_patch(Rectangle((y0, x0), y1 - y0, x1 - x0, facecolor='white' if low else cmap(norm(v)),
                               edgecolor='k', lw=0.3, hatch='////' if low else None))
        ax.text(0.5 * (y0 + y1), 0.5 * (x0 + x1), f'{v:.2f}\n±{e:.2f}', ha='center', va='center', fontsize=4.5,
                color='grey' if low else 'k')
        rows += [x0, x1]
    lo, hi = (min(rows), max(rows)) if rows else (0, len(xe) - 1)
    ax.set_xlim(0, len(ye) - 1)
    ax.set_ylim(lo, hi)
    ax.set_xticks(np.arange(len(ye)))
    ax.set_xticklabels([f'{v:g}' for v in ye], fontsize=4.5)
    ax.set_yticks(np.arange(lo, hi + 1))
    ax.set_yticklabels([f'{v:g}' for v in xe[lo:hi + 1]], fontsize=4.5)
    ax.set_xlabel(GRID_LABELS.get(yv, yv), fontsize=6)
    ax.set_ylabel(GRID_LABELS.get(xv, xv), fontsize=6)
    ax.set_title(title, fontsize=6)
    return matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)


def _heat_page(pdf, plt, panels, title, run1e=False):
    """panels: [(cells, col, err_col, grid, panel title)], up to 9, with one colorbar."""
    fig = plt.figure(figsize=LETTER)
    axes = _grid(fig, title + ('   * run1 e MC partly used in the BDT training' if run1e else ''))
    sm = None
    for ax, p in zip(axes, panels):
        sm = _heatmap(ax, *p)
    for ax in axes[len(panels):]:
        ax.axis('off')
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    if sm is not None:
        cax = fig.add_axes((0.3, 0.015, 0.4, 0.008))
        fig.colorbar(sm, cax=cax, orientation='horizontal').ax.tick_params(labelsize=5)
    pdf.savefig(fig)
    plt.close(fig)


def make_pdf_grid(s, tr, path, meta):
    """Pages of the --grid mode, per channel x charge x level: R_cb, R_trueD, R_cb (continuum x 1.15) on the 'Rcb'
    merge; window data/MC, sideband data/MC, R_fD on the 'ratio' merge (run sum); R_cb per run; the fake-D
    transfer test."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    os.makedirs(os.path.dirname(path), exist_ok=True)
    grids = [g for g in GRIDS if g in set(s['grid'])][:3]
    with PdfPages(path) as pdf:
        head = [f'B3 grid diagnostics ({meta["date"]}), MC before the tuning (PID x {MC_SCALE}); decision B3-grid',
                f'levels: nocut (no BDT cut), comb ({meta["lgb_comb"]}); each -> BCS; blinding as the default mode',
                'R_fD: sideband data/MC of fake D (other groups at MC), per cell',
                'R_cb: window (data - R_fD fakeD - continuum - sig+norm - other) / comb+hadB',
                f'R_cb (cont x {CONT_SCALE_ALT}): the same with continuum x {CONT_SCALE_ALT} (off-resonance no-cut '
                'data/MC 1.11-1.21; a sensitivity variation, not measured at the comb level)',
                'R_trueD: window (data - R_fD fakeD - other) / (comb+hadB + sig+norm + continuum)',
                'errors: statistical (data and MC) only; colors 0.6 (blue) to 1.4 (red), clipped; grey = empty',
                'rule MERGE-20: along the x axis of each panel, adjacent cells merged until the error is <= 0.2,',
                '  decided on the run sum (R_cb error for the R pages, window and sideband data/MC for the ratio pages),',
                '  run1 / run2 on the same cells; hatched = still above 0.2 (do not read)',
                'R_cb is unstable where comb+hadB is a small share of the window (see cb_frac_win in _grid_summary.csv)',
                'run1 e MC was partly used in the BDT training: after a BDT cut its MC can be biased (pages marked *)',
                'transfer page: data/MC over all MC per D_M interval; win also holds true D, so only the sideband',
                'sub-ranges test the fake-D transfer directly; fake_frac per interval in _grid_transfer.csv',
                'D_M intervals: win 1.855-1.885; sb = sbL (1.79-1.82) + sbH (1.92-1.95); sbL_out < 1.805, '
                'sbH_out >= 1.935']
        _text_pages(pdf, plt, head, 'B3 grid diagnostics')
        combos = s[['channel', 'charge', 'level']].drop_duplicates().sort_values(['level', 'charge', 'channel'],
                                                                                 ascending=[False, False, True])
        for ch, chg, lv in combos.itertuples(index=False):
            sel = s[(s['channel'] == ch) & (s['charge'] == chg) & (s['level'] == lv)]

            def cells(run, merge, g):
                return sel[(sel['run'] == run) & (sel['merge'] == merge) & (sel['grid'] == g)]
            panels = [(cells('all', 'Rcb', g), col, col + '_err', g, f'{col}: {g}')
                      for col in ('R_cb', 'R_trueD', 'R_cb_cont_alt') for g in grids]
            _heat_page(pdf, plt, panels, f'{ch} {chg} {lv}, run1 + run2: R_cb, R_trueD, R_cb (cont x {CONT_SCALE_ALT})')
            panels = [(cells('all', 'ratio', g), col, err, g, f'{lab}: {g}')
                      for col, err, lab in (('ratio_win', 'ratio_err_win', 'data/MC win'),
                                            ('ratio_sb', 'ratio_err_sb', 'data/MC sb'), ('R_fD', 'R_fD_err', 'R_fD'))
                      for g in grids]
            _heat_page(pdf, plt, panels, f'{ch} {chg} {lv}, run1 + run2: data/MC window, sidebands, R_fD')
            panels = [(cells(run, 'Rcb', g), 'R_cb', 'R_cb_err', g, f'R_cb {run}: {g}')
                      for run in ('run1', 'run2') for g in grids]
            _heat_page(pdf, plt, panels, f'{ch} {chg} {lv}: R_cb per run (cells of the run sum)', run1e=ch == 'e')
        if tr is not None and not tr.empty:
            for lv in [l for l in ('comb', 'nocut') if l in set(tr['level'])]:
                fig = plt.figure(figsize=LETTER)
                cc = tr[['channel', 'charge']].drop_duplicates().sort_values(['charge', 'channel']).to_numpy()
                axes = fig.subplots(3, 2).ravel()
                fig.suptitle(f'{lv}, run1 + run2: data/MC per D_M interval in fakeD_prob bins (fake-D transfer test)',
                             fontsize=9)
                for ax, (ch, chg) in zip(axes, cc):
                    q = tr[(tr['run'] == 'all') & (tr['level'] == lv) & (tr['channel'] == ch) & (tr['charge'] == chg)]
                    for k, (iv, _) in enumerate(GRID_INTERVALS):
                        g = q[q['interval'] == iv].sort_values('ix')
                        if g.empty:
                            continue
                        x = 0.5 * (g['xlo'] + g['xhi']).to_numpy() + 0.004 * (k - 2.5)
                        ok = ~g['low_stat'].to_numpy(bool)
                        h = ax.errorbar(x[ok], g['ratio'].to_numpy()[ok], yerr=g['ratio_err'].to_numpy()[ok],
                                        fmt='.', ms=3, lw=0.7, label=f'{iv} (fake {g["fake_frac"].mean():.0%})')
                        if (~ok).any():
                            ax.errorbar(x[~ok], g['ratio'].to_numpy()[~ok], yerr=g['ratio_err'].to_numpy()[~ok],
                                        fmt='o', ms=3, lw=0.5, mfc='none', color=h[0].get_color(), alpha=0.5)
                    edges = np.unique(np.concatenate([q['xlo'].to_numpy(), q['xhi'].to_numpy()])) if len(q) else FAKED_EDGES
                    for e_ in edges:
                        ax.axvline(e_, color='lightgrey', lw=0.4)
                    ax.axhline(1, color='grey', lw=0.5)
                    ax.set_xlabel('fakeD_prob (merged bins: grey lines)', fontsize=7)
                    ax.set_ylabel('data / MC', fontsize=7)
                    ax.set_title(f'{ch} {chg}', fontsize=7)
                    ax.tick_params(labelsize=6)
                    ax.legend(fontsize=4.5)
                for ax in axes[len(cc):]:
                    ax.axis('off')
                fig.tight_layout(rect=(0, 0, 1, 0.97))
                pdf.savefig(fig)
                plt.close(fig)


PARENT_COLORS = dict(zip(D_PARENTS, ('#1f77b4', '#ff7f0e', '#ffbb78', '#2ca02c', '#9467bd', '#8c564b', '#7f7f7f',
                                     '#c7c7c7')))


def make_pdf_truth(t, sh, sg, path, meta):
    """Pages of the --truth mode: per channel x charge x level (run sum, D_M window) the MC by group with comb+hadB
    split by D parent, against the data (p*_D, nROE, p*_l), the parent shares of comb+hadB vs p*_D, and heatmaps of
    R_cb, R_trueD and window data/MC in p*_D x nROE."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    os.makedirs(os.path.dirname(path), exist_ok=True)
    have = set(map(tuple, t[KEY].drop_duplicates().to_numpy()))
    groups = [f'comb+hadB|{p}' for p in D_PARENTS] + ['sig+norm|' + p for p in D_PARENTS] + \
        [f'continuum|{p}' for p in D_PARENTS] + ['fakeD|qq', 'fakeD|BB', 'other']
    vs = [(v, VARIABLES[v][1]) for v in TRUTH_VARS]
    with PdfPages(path) as pdf:
        head = [f'B3 truth diagnostics ({meta["date"]}), MC before the tuning (PID x {MC_SCALE}); decision B3-truth',
                f'levels: nocut (no BDT cut), comb ({meta["lgb_comb"]}); each -> BCS; blinding as the default mode',
                'D parent of true D (D_mcErrors == 0) from D_genMotherPDG / D_genGMPDG (ids: Samples/dec/evt_rel08.pdl):',
                '  B: B0 or B+ directly; D*+<-B / D*+<-other: from a D*+ whose mother is / is not a B; D**: D_0*, D_1,',
                "  D'_1, D_2*, 2S states; Ds**: D_s0*, D_s1, D'_s1, D_s2*; psi(3770); other; none (no generator mother)",
                'rule MERGE-20: bins merged until data/MC is known to 20 % (run sum); hatched / hollow: still above',
                'grid p*_D x nROE: merged along nROE within each p*_D row; R_cb, R_trueD as in the --grid mode',
                'mother / grandmother table of comb+hadB in the window: _truth_parents.csv']
        _text_pages(pdf, plt, head, 'B3 truth diagnostics')
        for lv in ('comb', 'nocut'):
            for chg in ('WC', 'CC'):
                for ch in ('e', 'mu'):
                    key = ('all', ch, chg, lv, 'win')
                    if key not in have:
                        continue
                    fig = plt.figure(figsize=LETTER)
                    axes = _grid(fig, f'{ch} {chg} {lv}, D_M window, run1 + run2: comb+hadB by D parent; parent shares')
                    q0 = _sel(t, **dict(zip(KEY, key)))
                    for ax, (var, lab) in zip(axes[:3], vs):
                        edges, xc, [(dm, mm, mm2)] = _merged_curves(t, [key], var)
                        q = q0[q0['variable'] == var]
                        fine = table_edges(q)
                        g = [(int(np.searchsorted(fine, a_)), int(np.searchsorted(fine, b_)))
                             for a_, b_ in zip(edges[:-1], edges[1:])]
                        width = np.diff(edges)
                        bottom = np.zeros(len(width))
                        mc = q[q['sample'] != 'data']
                        for grp in groups:
                            y = np.zeros(len(fine) - 1)
                            hh = mc[mc['sample'] == grp].groupby('bin')['sumw'].sum()
                            y[hh.index.to_numpy(int)] = hh.to_numpy()
                            if y.sum() <= 0:
                                continue
                            y = apply_groups(y, g) / width
                            par = grp.split('|', 1)[1] if grp.startswith('comb+hadB|') else None
                            ax.bar(edges[:-1], y, width=width, bottom=bottom, align='edge', lw=0,
                                   color=PARENT_COLORS.get(par) if par else
                                   {'sig+norm': '#d62728', 'continuum': '#e377c2', 'fakeD': '#17becf'}.get(
                                       grp.split('|')[0], '#bcbd22'),
                                   alpha=1.0 if par else 0.35, label=f'cb: {par}' if par else grp.split('|')[0])
                            bottom += y
                        ax.errorbar(0.5 * (edges[1:] + edges[:-1]), dm / width, xerr=0.5 * width,
                                    yerr=np.sqrt(dm) / width, fmt='k.', ms=3, lw=0.7, label='data')
                        ax.set_xlabel(lab, fontsize=7)
                        ax.set_ylabel('entries / bin width', fontsize=6)
                        ax.tick_params(labelsize=6)
                        hs, ls = ax.get_legend_handles_labels()
                        uniq = dict(zip(ls, hs))
                        if var == 'D_CMS_p':
                            ax.legend(uniq.values(), uniq.keys(), fontsize=4)
                    r = sh[(sh['run'] == 'all') & (sh['channel'] == ch) & (sh['charge'] == chg) &
                           (sh['level'] == lv) & (sh['interval'] == 'win')]
                    ax = axes[3]
                    xs = 0.5 * (r['lo'] + r['hi']).to_numpy()
                    for par in D_PARENTS:
                        if r[f'cb_{par}'].max() > 0.01:
                            ax.plot(xs, r[f'cb_{par}'], '.-', color=PARENT_COLORS[par], lw=0.8, ms=3, label=par)
                    ax.set_xlabel('p*_D [GeV]', fontsize=7)
                    ax.set_ylabel('share of comb+hadB (MC)', fontsize=6)
                    ax.legend(fontsize=4.5)
                    ax.tick_params(labelsize=6)
                    ax = axes[4]
                    ax.errorbar(xs, r['ratio'], xerr=0.5 * (r['hi'] - r['lo']).to_numpy(), yerr=r['ratio_err'], fmt='k.',
                                ms=3, lw=0.7, label='data/MC')
                    ax.plot(xs, r['cb_frac'], 'b.-', lw=0.8, ms=3, label='comb+hadB share of MC')
                    ax.plot(xs, r['sn_frac'], 'r.-', lw=0.8, ms=3, label='sig+norm share of MC')
                    ax.axhline(1, color='grey', lw=0.5)
                    ax.set_xlabel('p*_D [GeV]', fontsize=7)
                    ax.legend(fontsize=4.5)
                    ax.tick_params(labelsize=6)
                    for ax in axes[5:]:
                        ax.axis('off')
                    fig.tight_layout(rect=(0, 0, 1, 0.97))
                    pdf.savefig(fig)
                    plt.close(fig)
        if sg is not None and not sg.empty:
            for lv in ('comb', 'nocut'):
                panels = []
                for chg in ('WC', 'CC'):
                    for ch in ('e', 'mu'):
                        c = sg[(sg['run'] == 'all') & (sg['channel'] == ch) & (sg['charge'] == chg) & (sg['level'] == lv)
                               & (sg['merge'] == 'Rcb')]
                        if not c.empty:
                            panels.append((c, 'R_cb', 'R_cb_err', 'pD_x_nROE', f'R_cb {ch} {chg}'))
                if panels:
                    _heat_page(pdf, plt, panels[:9], f'{lv}, run1 + run2: R_cb in p*_D (rows) x nROE (columns)')
                panels = []
                for chg in ('WC', 'CC'):
                    for ch in ('e', 'mu'):
                        c = sg[(sg['run'] == 'all') & (sg['channel'] == ch) & (sg['charge'] == chg) & (sg['level'] == lv)]
                        if not c.empty:
                            panels.append((c[c['merge'] == 'ratio'], 'ratio_win', 'ratio_err_win', 'pD_x_nROE',
                                           f'data/MC win {ch} {chg}'))
                            if chg == 'CC':
                                panels.append((c[c['merge'] == 'Rcb'], 'R_trueD', 'R_trueD_err', 'pD_x_nROE',
                                               f'R_trueD {ch} {chg}'))
                if panels:
                    _heat_page(pdf, plt, panels[:9], f'{lv}, run1 + run2: window data/MC and R_trueD in p*_D x nROE')


MODE_COLORS = dict(zip(MODE_GROUPS, ('#1f77b4', '#aec7e8', '#ff7f0e', '#2ca02c', '#98df8a', '#9467bd', '#c5b0d5',
                                     '#8c564b', '#c7c7c7')))
MULT_COLORS = dict(zip(MULT_CLASSES, ('#9467bd', '#08306b', '#2171b5', '#6baed6', '#fdae6b', '#e6550d', '#a63603',
                                      '#c7c7c7')))
OTHER_COLORS = {'sig+norm': '#d62728', 'continuum': '#e377c2', 'fakeD': '#17becf'}


def _label_stack(ax, t, key, var, lab, cats, colors):
    """Stacked MC of one --modes table (comb+hadB split into cats, the other groups pale) vs data, MERGE-20 bins."""
    edges, _, [(dm, _, _)] = _merged_curves(t, [key], var)
    q = _sel(t, **dict(zip(KEY, key)))
    q = q[q['variable'] == var]
    fine = table_edges(q)
    g = [(int(np.searchsorted(fine, a_)), int(np.searchsorted(fine, b_))) for a_, b_ in zip(edges[:-1], edges[1:])]
    width = np.diff(edges)
    bottom = np.zeros(len(width))
    mc = q[q['sample'] != 'data']
    groups = [f'comb+hadB|{c}' for c in cats] + sorted(s for s in set(mc['sample']) if not s.startswith('comb+hadB|'))
    for grp in groups:
        y = np.zeros(len(fine) - 1)
        hh = mc[mc['sample'] == grp].groupby('bin')['sumw'].sum()
        y[hh.index.to_numpy(int)] = hh.to_numpy()
        if y.sum() <= 0:
            continue
        y = apply_groups(y, g) / width
        cat = grp.split('|', 1)[1] if grp.startswith('comb+hadB|') else None
        ax.bar(edges[:-1], y, width=width, bottom=bottom, align='edge', lw=0,
               color=colors.get(cat, '#bcbd22') if cat else OTHER_COLORS.get(grp.split('|')[0], '#bcbd22'),
               alpha=1.0 if cat else 0.35, label=f'cb: {cat}' if cat else grp.split('|')[0])
        bottom += y
    ax.errorbar(0.5 * (edges[1:] + edges[:-1]), dm / width, xerr=0.5 * width, yerr=np.sqrt(dm) / width, fmt='k.',
                ms=3, lw=0.7, label='data')
    ax.set_xlabel(lab, fontsize=7)
    ax.set_ylabel('entries / bin width', fontsize=6)
    ax.tick_params(labelsize=6)
    hs, ls = ax.get_legend_handles_labels()
    uniq = dict(zip(ls, hs))
    ax.legend(uniq.values(), uniq.keys(), fontsize=4)


def _share_panel(ax, sh, key, var, lab, cats, colors, ylabel):
    r = sh[(sh['variable'] == var)]
    for k_, v_ in zip(KEY, key):
        r = r[r[k_] == v_]
    if r.empty:
        ax.axis('off')
        return
    xs = 0.5 * (r['lo'] + r['hi']).to_numpy()
    for c in cats:
        if f'cb_{c}' in r and r[f'cb_{c}'].max() > 0.01:
            ax.plot(xs, r[f'cb_{c}'], '.-', color=colors[c], lw=0.8, ms=3, label=c)
    ax2 = ax.twinx()
    ax2.errorbar(xs, r['ratio'], xerr=0.5 * (r['hi'] - r['lo']).to_numpy(), yerr=r['ratio_err'], fmt='k.', ms=2,
                 lw=0.5, label='data/MC (right)')
    ax2.tick_params(labelsize=5)
    ax2.set_ylabel('data/MC', fontsize=6)
    ax.set_xlabel(lab, fontsize=7)
    ax.set_ylabel(ylabel, fontsize=6)
    ax.set_ylim(0, None)
    ax.legend(fontsize=4.5, loc='upper left')
    ax2.legend(fontsize=4.5, loc='upper right')
    ax.tick_params(labelsize=6)


def mode_lines(cells, level='comb', cells_shown=(('0-0.3', 'all'), ('0.3-0.6', 'all'), ('0-0.3', '9.5-14.5'),
                                                 ('0.3-0.6', '9.5-14.5'), ('1.2-3', 'all')), top=10):
    """Text of the leading B decays of comb+hadB per cell (run sum)."""
    lines = []
    if cells is None or cells.empty:
        return lines
    c0 = cells[(cells['run'] == 'all') & (cells['level'] == level)]
    for (ch, chg), g in c0.groupby(['channel', 'charge']):
        for pr, nr in cells_shown:
            h = g[(g['pD_range'] == pr) & (g['nroe_range'] == nr)]
            if h.empty:
                continue
            lines.append(f'{ch} {chg} {level}: p*_D {pr} GeV, nROE {nr.replace("9.5-14.5", ">= 10")}: '
                         f'comb+hadB MC {h["cell_mc"].iloc[0]:.0f}   (share, share in p*_D 1.2-3, enrichment)')
            gg = h[h['mode'] == '<group>']
            lines.append('   groups: ' + ', '.join(f'{a} {s:.2f} (x{e:.1f})' for a, s, e in
                                                   zip(gg['group'], gg['share'], gg['enrichment'].fillna(np.inf))))
            for _, r in h[h['mode'] != '<group>'].head(top).iterrows():
                lines.append(f'   {r["share"]:.3f} ± {r["share_err"]:.3f}  ref {r["ref_share"]:.3f}  '
                             f'x{r["enrichment"]:.1f}  [{r["group"]}] {r["mode"]}')
    return lines


def make_pdf_modes(tm, tu, shm, shu, cells, path, meta):
    """Pages of the --modes mode: per channel x charge x level (run sum, D_M window) the MC with comb+hadB split by the
    model group and by the multiplicity of the decay of the ancestor B of the D, against the data, the shares vs p*_D
    and nROE, and the leading B decays in the soft-D cells."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    os.makedirs(os.path.dirname(path), exist_ok=True)
    have = set(map(tuple, tm[KEY].drop_duplicates().to_numpy()))
    lab = {v: VARIABLES[v][1] for v in TRUTH_VARS}
    with PdfPages(path) as pdf:
        head = [f'B3 B-decay-mode diagnostics ({meta["date"]}), MC before the tuning (PID x {MC_SCALE}); decision B3-modes',
                f'levels: nocut (no BDT cut), comb ({meta["lgb_comb"]}); each -> BCS; blinding as the default mode',
                'comb+hadB true D: decay of the ancestor B of the D (D_<511|521>_<i>_daughterPDG, 7 slots) in the classes',
                '  of the BBbar model (bbbar_model.classify_side, side D) merged into: ' + ', '.join(MODE_GROUPS),
                '  and in multiplicity classes: SL, or hadronic with n daughters (PHOTOS photons not counted; 7+ = list full)',
                'rule MERGE-20: bins merged until data/MC is known to 20 % (run sum)',
                'enrichment = share of a decay in a cell / its share at p*_D 1.2-3 GeV (all nROE)',
                'full tables: _modes_summary.csv, _modes_mult_summary.csv, _modes_cells_summary.csv', '']
        head += mode_lines(cells, 'comb') + [''] + mode_lines(cells, 'nocut')
        _text_pages(pdf, plt, head, 'B3 B-decay-mode diagnostics')
        for lv in ('comb', 'nocut'):
            for chg in ('WC', 'CC'):
                for ch in ('e', 'mu'):
                    key = ('all', ch, chg, lv, 'win')
                    if key not in have:
                        continue
                    fig = plt.figure(figsize=LETTER)
                    axes = _grid(fig, f'{ch} {chg} {lv}, D_M window, run1 + run2: comb+hadB by decay of the B of the D')
                    _label_stack(axes[0], tm, key, 'D_CMS_p', lab['D_CMS_p'], MODE_GROUPS, MODE_COLORS)
                    _label_stack(axes[1], tm, key, 'B0_nROE_Tracks_my_mask', lab['B0_nROE_Tracks_my_mask'],
                                 MODE_GROUPS, MODE_COLORS)
                    _share_panel(axes[2], shm, key, 'D_CMS_p', lab['D_CMS_p'], MODE_GROUPS, MODE_COLORS,
                                 'share of comb+hadB (MC)')
                    _share_panel(axes[3], shm, key, 'B0_nROE_Tracks_my_mask', lab['B0_nROE_Tracks_my_mask'],
                                 MODE_GROUPS, MODE_COLORS, 'share of comb+hadB (MC)')
                    _label_stack(axes[4], tu, key, 'D_CMS_p', lab['D_CMS_p'], MULT_CLASSES, MULT_COLORS)
                    _share_panel(axes[5], shu, key, 'D_CMS_p', lab['D_CMS_p'], MULT_CLASSES, MULT_COLORS,
                                 'share of comb+hadB (MC)')
                    if len(axes) > 6:
                        _share_panel(axes[6], shu, key, 'B0_nROE_Tracks_my_mask', lab['B0_nROE_Tracks_my_mask'],
                                     MULT_CLASSES, MULT_COLORS, 'share of comb+hadB (MC)')
                        for ax in axes[7:]:
                            ax.axis('off')
                    fig.tight_layout(rect=(0, 0, 1, 0.97))
                    pdf.savefig(fig)
                    plt.close(fig)


def make_pdf_cands(t, rat, means, path, meta):
    """Pages of the --cands mode, per channel x charge x level (run sum, D_M window): data/MC of the BCS candidates and of
    all candidates in p*_D and nROE; the n_cand distribution; the mean n_cand in data and MC vs p*_D and nROE."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    os.makedirs(os.path.dirname(path), exist_ok=True)
    have = set(map(tuple, t[KEY].drop_duplicates().to_numpy()))
    lab = {v: VARIABLES[v][1] for v in CAND_VARS}
    with PdfPages(path) as pdf:
        head = [f'B3 candidate-multiplicity diagnostics ({meta["date"]}), MC before the tuning (PID x {MC_SCALE}); '
                'decision B3-cands',
                f'levels: nocut (no BDT cut), comb ({meta["lgb_comb"]}); blinding as the default mode',
                "'<level>': the BCS candidate (minimum B_D_ReChi2 per event); '<level>/all': every candidate passing the level",
                'n_cand: candidates per event passing the level, both D_M intervals (the BCS chooses among them)',
                'question: does the BCS (or the candidate count) make the soft-D deficit? If data/MC of all candidates is flat',
                'where the BCS one falls, the BCS is involved; if both fall alike, the deficit is in the events themselves.',
                'all-candidate errors treat candidates as independent (they are not: several per event); MERGE-20 bins',
                'derived tables (with --summaries): _cands_ratios.csv, _cands_means.csv']
        _text_pages(pdf, plt, head, 'B3 candidate diagnostics')
        for lv in ('comb', 'nocut'):
            for chg in ('WC', 'CC'):
                for ch in ('e', 'mu'):
                    key = ('all', ch, chg, lv, 'win')
                    if key not in have:
                        continue
                    fig = plt.figure(figsize=LETTER)
                    axes = _grid(fig, f'{ch} {chg} {lv}, D_M window, run1 + run2: BCS vs all candidates; candidates per event')
                    for ax, var in zip(axes[:2], ('D_CMS_p', 'B0_nROE_Tracks_my_mask')):
                        r = _sel(rat, run='all', channel=ch, charge=chg, level=lv, interval='win', variable=var)
                        if r.empty:
                            ax.axis('off')
                            continue
                        xe = [r['x'] - r['lo'], r['hi'] - r['x']]
                        for col, c, lab_ in (('bcs', 'k', 'BCS candidate'), ('all', 'tab:red', 'all candidates')):
                            ax.errorbar(r['x'], r[f'ratio_{col}'], xerr=xe, yerr=r[f'ratio_{col}_err'], fmt='.', color=c,
                                        ms=3, lw=0.7, label=lab_)
                        ax.axhline(1, color='grey', lw=0.5)
                        ax.set_xlabel(lab[var], fontsize=7)
                        ax.set_ylabel('data / MC', fontsize=6)
                        ax.legend(fontsize=5)
                        ax.tick_params(labelsize=6)
                    ax = axes[2]
                    q = _sel(t, run='all', channel=ch, charge=chg, level=lv, interval='win', variable='n_cand')
                    e = table_edges(q) if len(q) else None
                    if e is not None:
                        _, d, m, _ = data_mc(q, None, 'n_cand')
                        xc = 0.5 * (e[1:] + e[:-1])
                        ax.step(xc, m / max(m.sum(), 1e-12), where='mid', color='tab:blue', lw=0.8, label='MC (shape)')
                        ax.errorbar(xc, d / max(d.sum(), 1), yerr=np.sqrt(d) / max(d.sum(), 1), fmt='k.', ms=3, lw=0.7,
                                    label='data (shape)')
                        ax.set_yscale('log')
                        ax.set_xlabel(lab['n_cand'], fontsize=6)
                        ax.legend(fontsize=5)
                        ax.tick_params(labelsize=6)
                    for ax, var in zip(axes[3:5], ('D_CMS_p', 'B0_nROE_Tracks_my_mask')):
                        r = _sel(means, run='all', channel=ch, charge=chg, level=lv, interval='win', variable=var)
                        if r.empty:
                            ax.axis('off')
                            continue
                        x = 0.5 * (r['lo'] + r['hi'])
                        ax.errorbar(x, r['mean_data'], yerr=r['mean_data_err'], fmt='k.', ms=3, lw=0.7, label='data')
                        ax.errorbar(x, r['mean_mc'], yerr=r['mean_mc_err'], fmt='s', color='tab:blue', ms=2, lw=0.7,
                                    label='MC')
                        for c in [c for c in r.columns if c.startswith('mean_mc_') and c != 'mean_mc_err']:
                            ax.plot(x, r[c], '-', lw=0.6, label='MC ' + c[len('mean_mc_'):])
                        ax.set_xlabel(lab[var], fontsize=7)
                        ax.set_ylabel('mean candidates per event', fontsize=6)
                        ax.legend(fontsize=4)
                        ax.tick_params(labelsize=6)
                    ax = axes[5]
                    for var, c in (('D_CMS_p', 'k'), ('B0_nROE_Tracks_my_mask', 'tab:red')):
                        r = _sel(means, run='all', channel=ch, charge=chg, level=lv, interval='win', variable=var)
                        if not r.empty:
                            x = (0.5 * (r['lo'] + r['hi'])) / (3.0 if var == 'D_CMS_p' else 14.5)
                            ax.errorbar(x, r['mean_ratio'], yerr=r['mean_ratio_err'], fmt='.-', color=c, ms=3, lw=0.7,
                                        label='vs p*_D / 3 GeV' if var == 'D_CMS_p' else 'vs nROE / 14.5')
                    ax.axhline(1, color='grey', lw=0.5)
                    ax.set_xlabel('scaled variable', fontsize=7)
                    ax.set_ylabel('mean n_cand: data / MC', fontsize=6)
                    ax.legend(fontsize=5)
                    ax.tick_params(labelsize=6)
                    for ax in axes[6:]:
                        ax.axis('off')
                    fig.tight_layout(rect=(0, 0, 1, 0.97))
                    pdf.savefig(fig)
                    plt.close(fig)


def make_pdf_cutflow(t, eff, path, meta):
    """Pages of the --cutflow mode, per base x charge x channel (run sum, D_M window): data/MC vs p*_D with and without
    the offline cut, and the data/MC efficiency of each offline-cut term vs p*_D; then the offline-cut variables
    (data vs MC shapes, no offline cut) in p*_D slices."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    os.makedirs(os.path.dirname(path), exist_ok=True)
    have = set(map(tuple, t[KEY].drop_duplicates().to_numpy()))
    with PdfPages(path) as pdf:
        head = [f'B3 offline-cut flow ({meta["date"]}), MC before the tuning (PID x {MC_SCALE}); decision B3-cutflow',
                f'candidates read without the offline cut: {meta.get("offline_cut", "")}',
                f"bases: nocut (no BDT cut, blinding veto), comb ({meta['lgb_comb']}; the BDT uses roeMbc and roeDeltaE,",
                '  so without the offline cut it extrapolates); each level -> BCS',
                "'<base>/none': no offline-cut term; '/full': all terms (the usual selection); '/nm1_<term>': all but one",
                'efficiency of a term = full / nm1, in data and MC; their ratio falling at low p*_D = the term makes the deficit',
                'blinding: events with any candidate passing lgb_tight are removed (with or without the offline cut)',
                'MERGE-20 bins; derived table (with --summaries): _cutflow_eff.csv']
        _text_pages(pdf, plt, head, 'B3 offline-cut flow')
        for base in ('comb', 'nocut'):
            for chg in ('WC', 'CC'):
                for ch in ('e', 'mu'):
                    r = _sel(eff, run='all', channel=ch, charge=chg, base=base, interval='win')
                    if r.empty:
                        continue
                    fig = plt.figure(figsize=LETTER)
                    fig.suptitle(f'{ch} {chg} {base}, D_M window, run1 + run2: offline-cut flow in p*_D', fontsize=9)
                    axes = fig.subplots(4, 3).ravel()
                    terms = sorted(set(r['term']))
                    ax = axes[0]
                    h = r[r['term'] == terms[0]]
                    xe = [h['x'] - h['lo'], h['hi'] - h['x']]
                    ax.errorbar(h['x'], h['ratio_none'], xerr=xe, yerr=h['ratio_none_err'], fmt='.', color='#ec4647',
                                ms=3, lw=0.7, label='no offline cut')
                    ax.errorbar(h['x'], h['ratio_full'], xerr=xe, yerr=h['ratio_full_err'], fmt='.', color='#191919',
                                ms=3, lw=0.7, label='offline cut')
                    ax.axhline(1, color='#9c9c9c', lw=0.5)
                    ax.set_xlabel(VARIABLES['D_CMS_p'][1], fontsize=7)
                    ax.set_ylabel('data / MC', fontsize=6)
                    ax.legend(fontsize=5, frameon=False)
                    ax.tick_params(labelsize=6)
                    # one y-axis per panel: the efficiencies, then their data/MC ratio in the next panel
                    for k, term in enumerate(terms):
                        ax, axr = axes[1 + 2 * k], axes[2 + 2 * k]
                        h = r[r['term'] == term]
                        xe = [h['x'] - h['lo'], h['hi'] - h['x']]
                        ax.errorbar(h['x'], h['eff_data'], xerr=xe, yerr=h['eff_data_err'], fmt='.', color='#191919',
                                    ms=3, lw=0.7, label='data')
                        ax.errorbar(h['x'], h['eff_mc'], xerr=xe, yerr=h['eff_mc_err'], fmt='s', color='#257de0',
                                    ms=2, lw=0.7, label='MC')
                        ax.set_title(f'{term}: efficiency', fontsize=7)
                        ax.set_ylabel('efficiency of the term', fontsize=6)
                        ax.legend(fontsize=5, frameon=False, loc='lower left')
                        axr.errorbar(h['x'], h['eff_ratio'], xerr=xe, yerr=h['eff_ratio_err'], fmt='.',
                                     color='#191919', ms=3, lw=0.7)
                        axr.axhline(1, color='#9c9c9c', lw=0.5)
                        axr.set_title(f'{term}: data / MC of the efficiency', fontsize=7)
                        axr.set_ylabel('data / MC', fontsize=6)
                        for x_ in (ax, axr):
                            x_.set_xlabel(VARIABLES['D_CMS_p'][1], fontsize=7)
                            x_.ticklabel_format(axis='y', useOffset=False)
                            x_.tick_params(labelsize=6)
                    for ax in axes[1 + 2 * len(terms):]:
                        ax.axis('off')
                    fig.tight_layout(rect=(0, 0, 1, 0.97))
                    pdf.savefig(fig)
                    plt.close(fig)
                    # cut variables in p*_D slices, no offline cut
                    fig, axs = plt.subplots(len(CUTFLOW_VARS), len(CUTFLOW_PD_SLICES), figsize=LETTER)
                    fig.suptitle(f'{ch} {chg} {base}, D_M window, run1 + run2, no offline cut: cut variables in p*_D '
                                 'slices (shapes)', fontsize=9)
                    cut = dict(cut_terms(meta.get('offline_cut', '')))
                    for i, (var, (_, lab)) in enumerate(CUTFLOW_VARS.items()):
                        for j, (lo, hi) in enumerate(CUTFLOW_PD_SLICES):
                            ax = axs[i, j]
                            key = ('all', ch, chg, f'{base}/none|pD{lo:g}-{hi:g}', 'win')
                            if key not in have:
                                ax.axis('off')
                                continue
                            q = _sel(t, **dict(zip(KEY, key)))
                            q = q[q['variable'] == var]
                            if q.empty:
                                ax.axis('off')
                                continue
                            e = table_edges(q)
                            _, d, m, _ = data_mc(q, None, var)
                            xc = 0.5 * (e[1:] + e[:-1])
                            ax.step(xc, m / max(m.sum(), 1e-12), where='mid', color='tab:blue', lw=0.8, label='MC')
                            ax.errorbar(xc, d / max(d.sum(), 1), yerr=np.sqrt(d) / max(d.sum(), 1), fmt='k.', ms=2,
                                        lw=0.6, label='data')
                            for name, term in cut.items():
                                if var in term:
                                    num = __import__('re').sub(r'[A-Za-z_][A-Za-z0-9_]*', ' ', term)
                                    for x in [float(s) for s in __import__('re').findall(r'-?\d+\.?\d*', num)]:
                                        ax.axvline(x, color='tab:red', lw=0.6, ls='--')
                            ax.set_title(f'p*_D {lo:g}-{hi:g} GeV', fontsize=6)
                            ax.set_xlabel(lab, fontsize=6)
                            ax.tick_params(labelsize=5)
                            if i == 0 and j == 0:
                                ax.legend(fontsize=5)
                    fig.tight_layout(rect=(0, 0, 1, 0.97))
                    pdf.savefig(fig)
                    plt.close(fig)


def make_pdf_tracks(t, rw, path, meta):
    """Pages of the --tracks mode, per level x charge x channel (run sum, D_M window): data/MC vs p*_D (raw), then per
    daughter variable data / MC with the MC reweighted to the data in every p*_D row, one curve per p*_D slice (a pure
    p*_D deficit is flat at 1; a reconstruction effect shows near its cut, dashed). MERGE-20 bins; hollow = low_stat."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with PdfPages(path) as pdf:
        head = [f'B3 daughter-track check ({meta["date"]}), MC before the tuning (PID x {MC_SCALE}); decision B3-tracks',
                'levels: nocut (no BDT cut, blinding veto) and comb (' + meta['lgb_comb'] + '), BCS, offline cut, D_M window',
                'per p*_D row the MC is scaled to the data (summed over the variable); then data / reweighted MC vs the',
                'variable in p*_D slices: flat at 1 = only the p*_D deficit; a dip near a reconstruction cut (dashed:',
                'K p > 0.3 GeV, pi p > 0.1 GeV, D vtxReChi2 < 13) = low-momentum tracking / PID or vertexing',
                'errors statistical, the row weights taken as exact; MERGE-20 bins common to the slices; hollow = low_stat',
                'derived table (with --summaries): _tracks_summary.csv', '']
        _text_pages(pdf, plt, head + track_lines(rw, 'comb') + [''] + track_lines(rw, 'nocut'),
                    'B3 daughter-track check')
        for level in ('comb', 'nocut'):
            for chg in ('WC', 'CC'):
                for ch in ('e', 'mu'):
                    r = _sel(rw, run='all', channel=ch, charge=chg, level=level)
                    if r.empty:
                        continue
                    fig = plt.figure(figsize=LETTER)
                    axes = _grid(fig, f'{ch} {chg} {level}, D_M window, run1 + run2: daughters at fixed p*_D '
                                      '(data / MC reweighted in p*_D)')
                    ax = axes[0]
                    q = _sel(t, run='all', channel=ch, charge=chg, level=level, interval='win')
                    q = q[q['grid'] == next(iter(TRACK_GRIDS))]
                    dd = q[q['sample'] == 'data'].groupby('ix')['sumw'].sum()
                    mm = q[q['sample'] != 'data'].groupby('ix')[['sumw', 'sumw2']].sum()
                    n = len(TRACK_PD_EDGES) - 1
                    d, m, m2 = np.zeros(n), np.zeros(n), np.zeros(n)
                    d[dd.index.to_numpy(int)] = dd.to_numpy()
                    m[mm.index.to_numpy(int)] = mm['sumw'].to_numpy()
                    m2[mm.index.to_numpy(int)] = mm['sumw2'].to_numpy()
                    rr, er = _ratio_err(d, m, m2)
                    xc = 0.5 * (TRACK_PD_EDGES[1:] + TRACK_PD_EDGES[:-1])
                    ax.errorbar(xc, rr, xerr=[xc - TRACK_PD_EDGES[:-1], TRACK_PD_EDGES[1:] - xc], yerr=er, fmt='o',
                                color='#191919', ms=2.5, lw=0.7)
                    for k, (lo, hi) in enumerate(TRACK_PD_SLICES):
                        ax.axvspan(lo, hi, color=TRACK_COLORS[k], alpha=0.12, lw=0)
                    ax.axhline(1, color='#9c9c9c', lw=0.5)
                    ax.set_xlabel(VARIABLES['D_CMS_p'][1], fontsize=7)
                    ax.set_ylabel('data / MC (raw)', fontsize=6)
                    ax.set_title('p*_D slices (shaded)', fontsize=7)
                    ax.tick_params(labelsize=6)
                    for ax, (var, (_, lab, cut)) in zip(axes[1:], TRACK_VARS.items()):
                        h = r[r['variable'] == var]
                        for k, (lo, hi) in enumerate(TRACK_PD_SLICES):
                            c = h[(h['pd_lo'] == lo) & (h['pd_hi'] == hi) & h['ratio'].notna()]
                            if c.empty:
                                continue
                            dx = 0.12 * (k - 1.5) * float((c['hi'] - c['lo']).min())
                            col = TRACK_COLORS[k]
                            for low, mfc in ((False, col), (True, 'white')):
                                cc = c[c['low_stat'] == low]
                                if cc.empty:
                                    continue
                                ax.errorbar(cc['x'] + dx, cc['ratio'], yerr=cc['ratio_err'], fmt='o', ms=2.5,
                                            lw=0.7, color=col, mfc=mfc,
                                            label=None if low else f'p*_D {lo:g}-{hi:g}')
                        if cut is not None:
                            ax.axvline(cut, color='#ec4647', lw=0.6, ls='--')
                        ax.axhline(1, color='#9c9c9c', lw=0.5)
                        ax.set_ylim(0.3, 1.7)
                        ax.set_xlabel(lab, fontsize=7)
                        ax.set_ylabel('data / MC (reweighted in p*_D)', fontsize=6)
                        ax.tick_params(labelsize=6)
                    axes[1].legend(fontsize=5, frameon=False)
                    for ax in axes[1 + len(TRACK_VARS):]:
                        ax.axis('off')
                    fig.tight_layout(rect=(0, 0, 1, 0.97))
                    pdf.savefig(fig)
                    plt.close(fig)


# ------------------------------------------------------------------------------------------------
# loading (on the analyst's machine)
# ------------------------------------------------------------------------------------------------
def _load_offres(path, tree, util, uproot):
    """Off-resonance candidates as 5a loads them: offline cut without the beam-energy terms at reading, ROE Mbc and
    DeltaE recomputed at 10.58 GeV (bdt_cut_optimization.correct_beam_energy), then the full offline cut."""
    import bdt_cut_optimization as bco
    read_cut, post_cut = bco._split_cut(util.offline_cut, bco.BEAM_ENERGY_VARS)
    branches = set(util.all_relevant_variables) | set(bco._BEAM_ENERGY_BRANCHES) | set(bco.BEAM_ENERGY_VARS)
    df = uproot.concatenate([f'{path}:{tree}'], library='pd', cut=read_cut, filter_branch=lambda b: b.name in branches)
    df = df.reset_index(drop=True)
    bco.correct_beam_energy(df, bco.ONRES_ECMS)
    return df.query(post_cut).reset_index(drop=True)


# ------------------------------------------------------------------------------------------------
# loading (on the analyst's machine)
# ------------------------------------------------------------------------------------------------
def process_file(path, tree, run, ch, charge, is_data, acc, util, uproot, veto_mc, inputs=False, offres=False,
                 pid_run=None, grid=False, truth=False, modes=False, cands=False, tracks=False):
    """One file: load, BDT on every candidate, selections, histograms. run is the label ('offres' for the
    off-resonance samples), pid_run the run of the PID tables (default run); grid: levels 'nocut' and 'comb' only."""
    import bbbar_io as bio
    df = _load_offres(path, tree, util, uproot) if offres else bio._load([path], tree, util, uproot)
    _process_frame(df, run, ch, charge, is_data, acc, util, veto_mc, inputs=inputs, pid_run=pid_run, grid=grid,
                   truth=truth, modes=modes, cands=cands, tracks=tracks)


def _iter_nocut(path, tree, util, uproot, step=CUTFLOW_STEP):
    """Candidates of one file without the offline cut, in chunks of whole events (the last event of a chunk is
    carried over to the next, so that no event is split)."""
    branches = set(util.all_relevant_variables) | set(cut_variables(util.offline_cut)) | set(GROUP_COLS)
    carry = None
    for df in uproot.iterate([f'{path}:{tree}'], library='pd', step_size=step,
                             filter_name=lambda n: n in branches):
        df = df.reset_index(drop=True)
        if carry is not None:
            df = pd.concat([carry, df], ignore_index=True)
        if len(df) == 0:
            continue
        last = df[GROUP_COLS].iloc[-1]
        tail = (df[GROUP_COLS] == last).all(axis=1).to_numpy()
        carry = df[tail]
        if (~tail).any():
            yield df[~tail].reset_index(drop=True)
    if carry is not None and len(carry):
        yield carry.reset_index(drop=True)


def process_file_cutflow(path, tree, run, ch, charge, is_data, acc, util, uproot, veto_mc):
    """--cutflow: one file read without the offline cut, chunk by chunk."""
    for df in _iter_nocut(path, tree, util, uproot):
        _process_frame(df, run, ch, charge, is_data, acc, util, veto_mc, cutflow=True)


def mc_labels(frames, df, run, ch, util, truth=False, modes=False):
    """PID weight, MC sample and truth labels of every candidate selected at any level, computed once per frame of
    candidates (user, 2026-12-08: --cutflow ran past the time limit with one PID call per level; a candidate's weight
    and labels do not depend on the level). Indexed by the candidate index of df; None if nothing is selected."""
    idx = [f.index for f in frames if f is not None and len(f)]
    if not idx:
        return None
    idx = idx[0].append(idx[1:]).unique() if len(idx) > 1 else idx[0].unique()
    # n_variations=1, not 0: with 0, sysvar writes no per-particle weight columns and apply_pid_corrections
    # fails (KeyError, analyst run 2026-12-06); the nominal weight does not depend on the number of variations
    d = util.apply_pid_corrections(df=df.loc[idx].copy(), run=run, channel=ch, corr_col_name=PID_COL,
                                   n_variations=1)
    d = d.drop(columns=[c for c in d.columns if c.startswith(PID_COL + '_')])
    d[W_COL] = d[PID_COL].to_numpy(dtype=float) * MC_SCALE
    frame = sample_labels(util.classify_mc_dict(d, ch, template=False))
    if truth:
        frame['truth_sample'] = truth_labels(frame)
    if modes:
        frame['mode_sample'], frame['mult_sample'], frame['mode_key'] = mode_labels(frame)
    if frame.index.has_duplicates:
        raise ValueError('mc_labels: a candidate is classified twice (classify_mc_dict is not a partition)')
    return frame


def attach_labels(d, lab):
    """The selected candidates d (their own columns, e.g. n_cand, win) with the columns of mc_labels that d lacks;
    candidates that classify_mc_dict left unclassified are dropped, as before."""
    extra = [c for c in lab.columns if c not in d.columns]
    d = d[d.index.isin(lab.index)]
    return d.join(lab[extra])


def _process_frame(df, run, ch, charge, is_data, acc, util, veto_mc, inputs=False, pid_run=None, grid=False,
                   truth=False, modes=False, cands=False, cutflow=False, tracks=False):
    """BDT on every candidate, selections, histograms of one frame of candidates."""
    if len(df) == 0:
        return
    df = df.reset_index(drop=True)
    util.add_derived_variables([df])
    df = util.apply_mva_bcs(df, util.training_variables, 'ell_p>0', library='lgbm', model='multiclass', bcs=None)
    df = df.reset_index(drop=True)
    if tracks:
        df = track_columns(df)
    if cutflow:
        sel, keep = select_levels_cutflow(df, cut_terms(util.offline_cut), util.lgb_tight, util.lgb_comb)
    elif cands:
        sel, keep = select_levels_cands(df, util.lgb_tight, util.lgb_comb)
    else:
        sel, keep = select_levels(df, util.lgb_tight, util.lgb_comb, inputs=inputs)
    if grid or truth or modes or tracks:
        sel = {k: v for k, v in sel.items() if k in ('nocut', 'comb')}
    lab = None if is_data else mc_labels(sel.values(), df, pid_run or run, ch, util, truth=truth, modes=modes)
    for lv, d in sel.items():
        keys = (run, ch, charge, lv)
        if is_data:
            acc.add(d, keys)
            continue
        if d.empty:
            continue
        acc.add(attach_labels(d, lab), keys, weight=W_COL, sample='mc')
    if not is_data:                       # MC bookkeeping of the veto (raw candidates); never for data
        k = f'{run}|{ch}|{charge}'
        veto_mc[k] = veto_mc.get(k, 0) + int((~keep).sum())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--channels', nargs='+', default=['e', 'mu'])
    ap.add_argument('--runs', nargs='+', default=['run1', 'run2'])
    ap.add_argument('--charges', nargs='+', default=['CC', 'WC'], choices=['CC', 'WC'])
    ap.add_argument('--samples-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples')
    ap.add_argument('--mc-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples/MC16rd/4S_{run}_deimos_1')
    ap.add_argument('--max-files', type=int, default=None, help='MC files per run (quick test; MC then undercounted)')
    ap.add_argument('--tag', default=None)
    ap.add_argument('--no-plots', action='store_true')
    ap.add_argument('--inputs', action='store_true', help='BDT-input mode (decision B3-inputs)')
    ap.add_argument('--offres-mc-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples/MC16rd/offres_{run}_luna_1')
    ap.add_argument('--no-offres', action='store_true', help='--inputs without the off-resonance samples')
    ap.add_argument('--grid', action='store_true', help='2D grid mode (decision B3-grid)')
    ap.add_argument('--truth', action='store_true', help='D-parent truth mode and p*_D x nROE grid (decision B3-truth)')
    ap.add_argument('--summaries', action='store_true',
                    help='also write the derived tables (_summary, _ranking, _transfer, ...); by default only the '
                         'histogram tables, the JSON and the PDF are written (user, 2026-12-07)')
    ap.add_argument('--cutflow', action='store_true', help='offline-cut flow vs p*_D, read without the offline cut '
                                                            '(decision B3-cutflow)')
    ap.add_argument('--cands', action='store_true', help='candidates per event and distributions before the BCS '
                                                          '(decision B3-cands)')
    ap.add_argument('--modes', action='store_true', help='B-decay-mode truth mode (decision B3-modes)')
    ap.add_argument('--tracks', action='store_true', help='D daughters (track momenta, angles, D vertex chi2) at fixed '
                                                          'p*_D (decision B3-tracks)')
    ap.add_argument('--from-csv', default=None, metavar='TABLE.csv',
                    help='redo summary, ranking / transfer and PDF from a table CSV of this script (rule MERGE-20); '
                         'reads no ntuples')
    a = ap.parse_args(argv)
    if a.from_csv:
        return rederive(a.from_csv, a.no_plots, a.summaries)
    if sum(map(bool, (a.grid, a.inputs, a.truth, a.modes, a.cands, a.cutflow, a.tracks))) > 1:
        ap.error('--grid, --inputs, --truth, --modes, --cands, --cutflow and --tracks are separate modes')
    import uproot
    import utilities as util

    tag = a.tag or f'{"+".join(a.charges)}_{"+".join(a.channels)}_{"+".join(a.runs)}'
    if a.tracks:
        tag += '_tracks'
        acc = GridAccumulator(grids=TRACK_GRIDS, intervals=TRACK_INTERVALS, relabel=lambda x: 'mc')
    elif a.cutflow:
        tag += '_cutflow'
        acc = CutflowAccumulator()
    elif a.cands:
        tag += '_cands'
        acc = MultiAccumulator(hist=Accumulator(variables={v: VARIABLES[v] for v in CAND_VARS}, relabel=input_group),
                               counts=CandCounter())
    elif a.modes:
        tag += '_modes'
        hv = {v: VARIABLES[v] for v in TRUTH_VARS}
        acc = MultiAccumulator(hist=TruthAccumulator(col='mode_sample', variables=hv),
                               mult=TruthAccumulator(col='mult_sample', variables=hv), cells=ModeCounter())
    elif a.truth:
        tag += '_truth'
        acc = MultiAccumulator(hist=TruthAccumulator(variables={v: VARIABLES[v] for v in TRUTH_VARS}),
                               grid=GridAccumulator(grids=TRUTH_GRIDS), parents=ParentCounter())
    elif a.grid:
        tag += '_grid'
        acc = GridAccumulator()
    elif a.inputs:
        tag += '_inputs'
        acc = Accumulator(variables=None, input_vars=list(util.training_variables), relabel=input_group,
                          fixed={v: VARIABLES[v] for v in EXTRA_INPUT_VARS})
    else:
        acc = Accumulator()
    veto_mc, files = {}, {}
    for run in a.runs:
        mc_files = sorted(glob.glob(os.path.join(a.mc_dir.format(run=run), '*.root')))[:a.max_files]
        data_file = os.path.join(a.samples_dir, 'Data', f'4S_{run}_deimos_1.root')
        files[run] = dict(data=data_file, mc=mc_files)
        for ch in a.channels:
            for charge in a.charges:
                tree = f'B0_{ch}' if charge == 'CC' else f'B0_wc_{ch}'
                print(f'[{run} {ch} {charge}] data {data_file}:{tree}')
                if a.cutflow:
                    process_file_cutflow(data_file, tree, run, ch, charge, True, acc, util, uproot, veto_mc)
                    for i, p in enumerate(mc_files):
                        print(f'[{run} {ch} {charge}] MC {i + 1}/{len(mc_files)} {os.path.basename(p)}')
                        process_file_cutflow(p, tree, run, ch, charge, False, acc, util, uproot, veto_mc)
                    continue
                process_file(data_file, tree, run, ch, charge, True, acc, util, uproot, veto_mc, inputs=a.inputs,
                             grid=a.grid, truth=a.truth, modes=a.modes, cands=a.cands, tracks=a.tracks)
                for i, p in enumerate(mc_files):
                    print(f'[{run} {ch} {charge}] MC {i + 1}/{len(mc_files)} {os.path.basename(p)}')
                    process_file(p, tree, run, ch, charge, False, acc, util, uproot, veto_mc, inputs=a.inputs,
                                 grid=a.grid, truth=a.truth, modes=a.modes, cands=a.cands, tracks=a.tracks)
    if a.inputs and not a.no_offres:
        for run in a.runs:
            od = os.path.join(a.samples_dir, 'Data', f'offres_{run}_luna_1.root')
            om = sorted(glob.glob(os.path.join(a.offres_mc_dir.format(run=run), '*.root')))[:a.max_files]
            files[f'offres_{run}'] = dict(data=od, mc=om)
            for ch in a.channels:
                for charge in a.charges:
                    tree = f'B0_{ch}' if charge == 'CC' else f'B0_wc_{ch}'
                    print(f'[offres {run} {ch} {charge}] data {od}:{tree}')
                    process_file(od, tree, 'offres', ch, charge, True, acc, util, uproot, veto_mc, inputs=True,
                                 offres=True, pid_run=run)
                    for i, p in enumerate(om):
                        print(f'[offres {run} {ch} {charge}] MC {i + 1}/{len(om)} {os.path.basename(p)}')
                        process_file(p, tree, 'offres', ch, charge, False, acc, util, uproot, veto_mc, inputs=True,
                                     offres=True, pid_run=run)
    if a.truth:
        return _write_truth(acc, tag, a, util, veto_mc, files)
    if a.modes:
        return _write_modes(acc, tag, a, util, veto_mc, files)
    if a.cands:
        return _write_cands(acc, tag, a, util, veto_mc, files)
    if a.cutflow:
        return _write_cutflow(acc, tag, a, util, veto_mc, files)
    if a.tracks:
        return _write_tracks(acc, tag, a, util, veto_mc, files)
    t = acc.table()
    if a.grid:
        return _write_grid(t, tag, a, util, veto_mc, files)
    if a.inputs:                              # per-run tables are not kept in this mode (file size)
        t = t[t['run'].isin(['all', 'offres'])].reset_index(drop=True)
    out = os.path.join(ROOT, 'BBbkg_weights', f'bbbar_diagnostics_{tag}')
    _save_table(t, out + '.csv')
    meta = dict(written_by='scripts/6_BBbkg_diagnostics.py', date=datetime.date.today().isoformat(),
                decisions='docs/details/DECISIONS_LOG.md, B3-diag, B3-inputs and SR-blind', mode='inputs' if a.inputs else 'default',
                inputs=list(util.training_variables) + list(EXTRA_INPUT_VARS) if a.inputs else None, lgb_tight=util.lgb_tight,
                lgb_comb=util.lgb_comb, continuum_slice=CONTINUUM_SLICE, mc_scale=MC_SCALE,
                d_intervals=dict(D_INTERVALS), max_files=a.max_files,
                mc_candidates_removed_by_blinding_veto=veto_mc, files=files,
                variables={v: list(map(float, e)) for v, (e, _) in (acc.variables or {}).items()},
                merge_rule=MERGE_RULE)
    with open(out + '.json', 'w') as f:
        json.dump(meta, f, indent=1, allow_nan=False)
    s, _ = _derive_1d(t, out, tag, meta, a.no_plots, a.summaries)
    return t, s


def _save_table(t, path):
    """Write a histogram table without the run sum 'all' when run1 / run2 are present (it is recomputed on reading:
    add_run_sum, add_grid_run_sum); the --inputs tables keep only 'all' and 'offres' and are written as they are."""
    if 'run' in t and t['run'].isin(['run1', 'run2']).any():
        t = t[t['run'] != 'all']
    t.to_csv(path, index=False)


def _write_csv(df, path, summaries):
    """Derived tables (summaries, ranking, transfer) are written only with --summaries: they are redone from the
    histogram table in seconds (--from-csv), so they are not kept by default (user, 2026-12-07)."""
    if summaries:
        df.to_csv(path, index=False)


def _write_grid(t, tag, a, util, veto_mc, files):
    """Outputs of the --grid mode."""
    out = os.path.join(ROOT, 'BBbkg_weights', f'bbbar_diagnostics_{tag}')
    _save_table(t, out + '.csv')
    meta = dict(written_by='scripts/6_BBbkg_diagnostics.py', date=datetime.date.today().isoformat(),
                decisions='docs/details/DECISIONS_LOG.md, B3-diag, B3-grid and SR-blind', mode='grid',
                lgb_tight=util.lgb_tight, lgb_comb=util.lgb_comb, mc_scale=MC_SCALE, cont_scale_alt=CONT_SCALE_ALT,
                d_intervals=dict(GRID_INTERVALS), max_files=a.max_files,
                grids={k: dict(x=x, x_edges=list(map(float, xe)), y=y, y_edges=list(map(float, ye)))
                       for k, (x, xe, y, ye) in GRIDS.items()},
                mc_candidates_removed_by_blinding_veto=veto_mc, files=files, merge_rule=MERGE_RULE)
    with open(out + '.json', 'w') as f:
        json.dump(meta, f, indent=1, allow_nan=False)
    s, tr = _derive_grid(t, out, tag, meta, a.no_plots, a.summaries)
    return t, s, tr


def _write_truth(acc, tag, a, util, veto_mc, files):
    """Outputs of the --truth mode: 1D tables with D parents, the p*_D x nROE grid, the mother / grandmother table."""
    out = os.path.join(ROOT, 'BBbkg_weights', f'bbbar_diagnostics_{tag}')
    t = acc.accs['hist'].table()
    tg = acc.accs['grid'].table()
    par = acc.accs['parents'].table()
    _save_table(t, out + '.csv')
    _save_table(tg, out + '_grid.csv')
    par.to_csv(out + '_parents.csv', index=False)
    meta = dict(written_by='scripts/6_BBbkg_diagnostics.py', date=datetime.date.today().isoformat(),
                decisions='docs/details/DECISIONS_LOG.md, B3-truth, B3-grid, MERGE-20 and SR-blind', mode='truth',
                lgb_tight=util.lgb_tight, lgb_comb=util.lgb_comb, mc_scale=MC_SCALE, d_parents=list(D_PARENTS),
                parent_ids=dict(D_star_plus=D_STAR_PLUS, D_starstar=list(D_STARSTAR), Ds_starstar=list(DS_STARSTAR),
                                psi3770=30443, B=list(B_MESONS)),
                grids={k: dict(x=x, x_edges=list(map(float, xe)), y=y, y_edges=list(map(float, ye)))
                       for k, (x, xe, y, ye) in TRUTH_GRIDS.items()},
                d_intervals=dict(GRID_INTERVALS), max_files=a.max_files, merge_rule=MERGE_RULE,
                mc_candidates_removed_by_blinding_veto=veto_mc, files=files)
    with open(out + '.json', 'w') as f:
        json.dump(meta, f, indent=1, allow_nan=False)
    res = _derive_truth(t, tg, out, tag, meta, a.no_plots, a.summaries)
    return (t, tg, par) + res


def _derive_truth(t, tg, out, tag, meta, no_plots, summaries=False):
    """Summaries and PDF of the --truth mode."""
    t, tg = add_run_sum(t), add_grid_run_sum(tg)
    sh = truth_shares(t)
    sg = grid_summary(tg)
    _write_csv(sh, out + '_summary.csv', summaries)
    _write_csv(sg, out + '_grid_summary.csv', summaries)
    if not no_plots and not sh.empty:
        make_pdf_truth(t, sh, sg, os.path.join(ROOT, 'Notebooks', 'Plotting', 'plots', 'bbbar_diagnostics',
                                               f'bbbar_diagnostics_{tag}.pdf'), meta)
    if not sh.empty:
        q = sh[(sh['run'] == 'all') & (sh['interval'] == 'win')]
        cols = ['level', 'channel', 'charge', 'lo', 'hi', 'ratio', 'cb_frac'] + [f'cb_{p}' for p in D_PARENTS[:6]]
        print(q[cols].round(3).to_string(index=False))
    return sh, sg


def _write_modes(acc, tag, a, util, veto_mc, files):
    """Outputs of the --modes mode: one 1D table (model-group split and multiplicity split, column 'split') and the
    cell table of B decays (group totals and the leading final states per cell; the full list of final states is
    not written: 130 MB in the first run)."""
    out = os.path.join(ROOT, 'BBbkg_weights', f'bbbar_diagnostics_{tag}')
    tm = acc.accs['hist'].table()
    tu = acc.accs['mult'].table()
    cells = mode_cells(acc.accs['cells'].table())
    cells = cells[cells['run'] == 'all'].reset_index(drop=True)        # run sum only (runs differ in normalization)
    _save_table(join_mode_tables(tm, tu), out + '.csv')
    cells.to_csv(out + '_cells.csv', index=False)
    meta = dict(written_by='scripts/6_BBbkg_diagnostics.py', date=datetime.date.today().isoformat(),
                decisions='docs/details/DECISIONS_LOG.md, B3-modes, B3-truth, MERGE-20 and SR-blind', mode='modes',
                lgb_tight=util.lgb_tight, lgb_comb=util.lgb_comb, mc_scale=MC_SCALE, mode_groups=list(MODE_GROUPS),
                mode_group_map=MODE_GROUP_MAP, mult_classes=list(MULT_CLASSES),
                pd_edges=list(MODE_PD_EDGES), nroe_edges=list(MODE_NROE_EDGES), ref_cell=list(MODE_REF_CELL),
                d_intervals=dict(D_INTERVALS), max_files=a.max_files, merge_rule=MERGE_RULE,
                mc_candidates_removed_by_blinding_veto=veto_mc, files=files)
    with open(out + '.json', 'w') as f:
        json.dump(meta, f, indent=1, allow_nan=False)
    res = _derive_modes(tm, tu, cells, out, tag, meta, a.no_plots, a.summaries)
    return (tm, tu, cells) + res


def _write_cands(acc, tag, a, util, veto_mc, files):
    """Outputs of the --cands mode: 1D histograms (BCS and all candidates) and the candidate-count table."""
    out = os.path.join(ROOT, 'BBbkg_weights', f'bbbar_diagnostics_{tag}')
    t = acc.accs['hist'].table()
    tc = acc.accs['counts'].table()
    _save_table(t, out + '.csv')
    _save_table(tc, out + '_counts.csv')
    meta = dict(written_by='scripts/6_BBbkg_diagnostics.py', date=datetime.date.today().isoformat(),
                decisions='docs/details/DECISIONS_LOG.md, B3-cands, MERGE-20 and SR-blind', mode='cands',
                lgb_tight=util.lgb_tight, lgb_comb=util.lgb_comb, mc_scale=MC_SCALE, bcs=BCS_COL,
                count_vars={k: list(map(float, v)) for k, v in CAND_COUNT_VARS.items()}, d_intervals=dict(D_INTERVALS),
                max_files=a.max_files, merge_rule=MERGE_RULE, mc_candidates_removed_by_blinding_veto=veto_mc,
                files=files)
    with open(out + '.json', 'w') as f:
        json.dump(meta, f, indent=1, allow_nan=False)
    return (t, tc) + _derive_cands(t, tc, out, tag, meta, a.no_plots, a.summaries)


def _derive_cands(t, tc, out, tag, meta, no_plots, summaries=False):
    """Summaries and PDF of the --cands mode."""
    t, tc = add_run_sum(t), add_count_run_sum(tc)
    rat = pd.concat([cand_ratios(t, v) for v in ('D_CMS_p', 'B0_nROE_Tracks_my_mask')], ignore_index=True)
    means = cand_means(tc)
    _write_csv(rat, out + '_ratios.csv', summaries)
    _write_csv(means, out + '_means.csv', summaries)
    if not no_plots and not rat.empty:
        make_pdf_cands(t, rat, means, os.path.join(ROOT, 'Notebooks', 'Plotting', 'plots', 'bbbar_diagnostics',
                                                   f'bbbar_diagnostics_{tag}.pdf'), meta)
    if not rat.empty:
        q = rat[(rat['run'] == 'all') & (rat['interval'] == 'win') & (rat['variable'] == 'D_CMS_p')]
        print(q[['level', 'channel', 'charge', 'lo', 'hi', 'ratio_bcs', 'ratio_all', 'double_ratio']].round(3)
              .to_string(index=False))
    return rat, means


def _write_cutflow(acc, tag, a, util, veto_mc, files):
    """Outputs of the --cutflow mode: one histogram table, JSON, PDF."""
    out = os.path.join(ROOT, 'BBbkg_weights', f'bbbar_diagnostics_{tag}')
    t = acc.table()
    _save_table(t, out + '.csv')
    meta = dict(written_by='scripts/6_BBbkg_diagnostics.py', date=datetime.date.today().isoformat(),
                decisions='docs/details/DECISIONS_LOG.md, B3-cutflow, MERGE-20 and SR-blind', mode='cutflow',
                lgb_tight=util.lgb_tight, lgb_comb=util.lgb_comb, offline_cut=util.offline_cut,
                terms=dict(cut_terms(util.offline_cut)), mc_scale=MC_SCALE, d_intervals=dict(D_INTERVALS),
                pd_slices=[list(s) for s in CUTFLOW_PD_SLICES], max_files=a.max_files, merge_rule=MERGE_RULE,
                mc_candidates_removed_by_blinding_veto=veto_mc, files=files)
    with open(out + '.json', 'w') as f:
        json.dump(meta, f, indent=1, allow_nan=False)
    return (t,) + _derive_cutflow(t, out, tag, meta, a.no_plots, a.summaries)


def _derive_cutflow(t, out, tag, meta, no_plots, summaries=False):
    """Summary and PDF of the --cutflow mode."""
    t = add_run_sum(t)
    eff = pd.concat([cutflow_eff(t, v) for v in CUTFLOW_HIST_VARS], ignore_index=True)
    _write_csv(eff, out + '_eff.csv', summaries)
    if not no_plots and not eff.empty:
        make_pdf_cutflow(t, eff[eff['variable'] == 'D_CMS_p'], os.path.join(
            ROOT, 'Notebooks', 'Plotting', 'plots', 'bbbar_diagnostics', f'bbbar_diagnostics_{tag}.pdf'), meta)
    if not eff.empty:
        q = eff[(eff['run'] == 'all') & (eff['interval'] == 'win') & (eff['variable'] == 'D_CMS_p')]
        print(q[['base', 'channel', 'charge', 'term', 'lo', 'hi', 'eff_data', 'eff_mc', 'eff_ratio']].round(3)
              .to_string(index=False))
    return (eff,)


def _write_tracks(acc, tag, a, util, veto_mc, files):
    """Outputs of the --tracks mode: the 2D table (p*_D x daughter variable), JSON, PDF."""
    out = os.path.join(ROOT, 'BBbkg_weights', f'bbbar_diagnostics_{tag}')
    t = acc.table()
    _save_table(t, out + '.csv')
    meta = dict(written_by='scripts/6_BBbkg_diagnostics.py', date=datetime.date.today().isoformat(),
                decisions='docs/details/DECISIONS_LOG.md, B3-tracks, MERGE-20 and SR-blind', mode='tracks',
                lgb_tight=util.lgb_tight, lgb_comb=util.lgb_comb, offline_cut=util.offline_cut, mc_scale=MC_SCALE,
                d_intervals=dict(TRACK_INTERVALS), pd_edges=list(map(float, TRACK_PD_EDGES)),
                pd_slices=[list(x) for x in TRACK_PD_SLICES],
                variables={v: dict(edges=list(map(float, e)), cut=c) for v, (e, _, c) in TRACK_VARS.items()},
                max_files=a.max_files, merge_rule=MERGE_RULE, mc_candidates_removed_by_blinding_veto=veto_mc,
                files=files)
    with open(out + '.json', 'w') as f:
        json.dump(meta, f, indent=1, allow_nan=False)
    return (t,) + _derive_tracks(t, out, tag, meta, a.no_plots, a.summaries)


def _derive_tracks(t, out, tag, meta, no_plots, summaries=False):
    """Summary and PDF of the --tracks mode."""
    t = add_grid_run_sum(t)
    rw = tracks_reweighted(t)
    _write_csv(rw, out + '_summary.csv', summaries)
    if not no_plots and not rw.empty:
        make_pdf_tracks(t, rw, os.path.join(ROOT, 'Notebooks', 'Plotting', 'plots', 'bbbar_diagnostics',
                                            f'bbbar_diagnostics_{tag}.pdf'), meta)
    if not rw.empty:
        print('\n'.join(track_lines(rw, 'comb')))
    return (rw,)


def join_mode_tables(tm, tu):
    """One --modes table: the model-group split (split 'group', all rows) and the comb+hadB rows of the multiplicity
    split (split 'mult'; data and the other groups are the same in both)."""
    return pd.concat([tm.assign(split='group'),
                      tu[tu['sample'].str.startswith('comb+hadB|')].assign(split='mult')], ignore_index=True)


def split_mode_table(t):
    """Inverse of join_mode_tables: (group table, multiplicity table)."""
    g = t[t['split'] == 'group'].drop(columns='split')
    m = pd.concat([g[~g['sample'].str.startswith('comb+hadB|')], t[t['split'] == 'mult'].drop(columns='split')],
                  ignore_index=True)
    return g.reset_index(drop=True), m


def _derive_modes(tm, tu, cells, out, tag, meta, no_plots, summaries=False):
    """Summaries and PDF of the --modes mode (cells: output of mode_cells)."""
    tm, tu = add_run_sum(tm), add_run_sum(tu)
    shm = pd.concat([truth_shares(tm, v, MODE_GROUPS) for v in ('D_CMS_p', 'B0_nROE_Tracks_my_mask')],
                    ignore_index=True)
    shu = pd.concat([truth_shares(tu, v, MULT_CLASSES) for v in ('D_CMS_p', 'B0_nROE_Tracks_my_mask')],
                    ignore_index=True)
    _write_csv(shm, out + '_summary.csv', summaries)
    _write_csv(shu, out + '_mult_summary.csv', summaries)
    if not no_plots and not shm.empty:
        make_pdf_modes(tm, tu, shm, shu, cells, os.path.join(ROOT, 'Notebooks', 'Plotting', 'plots',
                                                             'bbbar_diagnostics', f'bbbar_diagnostics_{tag}.pdf'), meta)
    print('\n'.join(mode_lines(cells, 'comb')))
    return shm, shu, cells


def _derive_grid(t, out, tag, meta, no_plots, summaries=False):
    """Summary, transfer table and PDF of the --grid mode from its table t."""
    t = add_grid_run_sum(t)
    s = grid_summary(t)
    tr = grid_transfer(t)
    _write_csv(s, out + '_summary.csv', summaries)
    _write_csv(tr, out + '_transfer.csv', summaries)
    if s.empty:
        print('no entries: nothing to summarize')
        return s, tr
    if not no_plots:
        make_pdf_grid(s, tr, os.path.join(ROOT, 'Notebooks', 'Plotting', 'plots', 'bbbar_diagnostics',
                                          f'bbbar_diagnostics_{tag}.pdf'), meta)
    q = s[(s['run'] == 'all') & (s['grid'] == 'fakeD_x_pD') & (s['merge'] == 'ratio')]
    print(q.groupby(['channel', 'charge', 'level', 'ix'])[['data_win', 'mc_win']].sum().assign(
        ratio=lambda x: x.data_win / x.mc_win).to_string())
    return s, tr


def _derive_1d(t, out, tag, meta, no_plots, summaries=False):
    """Summary (and for --inputs the ranking) and PDF of the default and --inputs modes from their table t."""
    inputs = meta.get('mode') == 'inputs'
    t = add_run_sum(t)
    s = summarize(t)
    _write_csv(s, out + '_summary.csv', summaries)
    rank = input_ranking(s) if inputs else None
    if inputs:
        _write_csv(rank, out + '_ranking.csv', summaries)
    pdf = os.path.join(ROOT, 'Notebooks', 'Plotting', 'plots', 'bbbar_diagnostics', f'bbbar_diagnostics_{tag}.pdf')
    if not no_plots:
        if inputs:
            make_pdf_inputs(t, rank, pdf, meta)
        else:
            make_pdf(t, s, pdf, meta)
    if inputs:
        print(rank.groupby(KEY, sort=False).head(3).to_string(index=False))
    else:
        print('\n'.join(summary_lines(s)))
    return s, rank


def rederive(path, no_plots=False, summaries=False):
    """--from-csv: summaries and PDF again from a table CSV written by this script (rule MERGE-20 applied); the
    table itself is not changed; the JSON next to it gets the rule and the date of the re-derivation."""
    out = path[:-4] if path.endswith('.csv') else path
    tag = os.path.basename(out)[len('bbbar_diagnostics_'):]
    with open(out + '.json') as f:
        meta = json.load(f)
    meta.setdefault('mode', 'grid' if tag.endswith('_grid') else 'inputs' if tag.endswith('_inputs') else
                    'truth' if tag.endswith('_truth') else 'modes' if tag.endswith('_modes') else
                    'cands' if tag.endswith('_cands') else 'cutflow' if tag.endswith('_cutflow') else
                    'tracks' if tag.endswith('_tracks') else 'default')
    if meta['mode'] == 'inputs' and not meta.get('inputs'):
        meta['inputs'] = list(meta.get('variables', {}))
    meta['rederived'] = datetime.date.today().isoformat()
    meta['merge_rule'] = MERGE_RULE
    meta.setdefault('date', meta['rederived'])
    t = pd.read_csv(out + '.csv', keep_default_na=False, na_values=[''])
    for c in ('run', 'channel', 'charge', 'level', 'interval', 'sample'):
        t[c] = t[c].astype(str)
    if meta['mode'] == 'tracks':
        t['grid'] = t['grid'].astype(str)
        res = _derive_tracks(t, out, tag, meta, no_plots, summaries)
    elif meta['mode'] == 'cutflow':
        res = _derive_cutflow(t, out, tag, meta, no_plots, summaries)
    elif meta['mode'] == 'cands':
        tc = pd.read_csv(out + '_counts.csv', keep_default_na=False, na_values=[''])
        for c in ('run', 'channel', 'charge', 'level', 'interval', 'variable', 'sample'):
            tc[c] = tc[c].astype(str)
        res = _derive_cands(t, tc, out, tag, meta, no_plots, summaries)
    elif meta['mode'] == 'modes':
        tm, tu = split_mode_table(t)
        cells = pd.read_csv(out + '_cells.csv', keep_default_na=False, na_values=[''])
        for c in ('run', 'channel', 'charge', 'level', 'pD_range', 'nroe_range', 'group', 'mode'):
            cells[c] = cells[c].astype(str)
        res = _derive_modes(tm, tu, cells, out, tag, meta, no_plots, summaries)
    elif meta['mode'] == 'truth':
        tg = pd.read_csv(out + '_grid.csv', keep_default_na=False, na_values=[''])
        for c in ('run', 'channel', 'charge', 'level', 'interval', 'sample', 'grid'):
            tg[c] = tg[c].astype(str)
        res = _derive_truth(t, tg, out, tag, meta, no_plots, summaries)
    elif meta['mode'] == 'grid':
        res = _derive_grid(t, out, tag, meta, no_plots, summaries)
    else:
        res = _derive_1d(t, out, tag, meta, no_plots, summaries)
    with open(out + '.json', 'w') as f:
        json.dump(meta, f, indent=1, allow_nan=False)
    return res


if __name__ == '__main__':
    main()
