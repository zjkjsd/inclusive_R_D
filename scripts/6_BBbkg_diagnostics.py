"""B3 diagnostics of the data/MC difference before the tuning (docs/PART_B_PLAN.md, section 5;
decision B3-diag, docs/DECISIONS_LOG.md, user 2026-12-06).

Question: before any tuning, the D_M-window data are 14-17 % below the MC in CC-comb and WC-comb, with a slope in
MissM2 and p_D_l (docs/BBBAR_FIT.md, section 11.4). Where does it come from? This script only looks; it fits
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
  * only the run sum 'all' and 'offres' are written; extra output <tag>_ranking.csv (inputs by shape chi2/ndf).

--grid mode (decision B3-grid, user 2026-12-06): is the window deficit the low-p*_D one seen through fakeD_prob, or
a separate effect? 2D tables per truth group (the --inputs groups), levels 'nocut' and 'comb' (each -> BCS, blinding as
above), per run (run1, run2, 'all'):
  * fakeD_prob x p*_D, fakeD_prob x nROE, combinatorial_prob x p*_D (GRIDS);
  * D_M window, sidebands, and four sideband sub-ranges (GRID_INTERVALS; the ntuples keep 1.79-1.82 and 1.92-1.95,
    Recon_scripts/2_Reconstruction.py, DMcut2), to test whether fake D carry the same data/MC in the window;
  * per cell: data/MC in window and sidebands, R_fD = sideband data/MC of fake D (other groups at MC), and with it the
    window estimates R_cb (comb+hadB; continuum, sig+norm, other at MC) and R_trueD (one factor for comb+hadB,
    sig+norm and continuum; other at MC); R_cb also with continuum x 1.15 (off-resonance no-cut 1.11-1.21);
  * outputs <tag>_grid.csv (2D histograms), <tag>_grid_summary.csv (per cell), <tag>_grid_transfer.csv (data/MC
    per D_M interval in fakeD_prob bins), .json and a US Letter PDF.

Caveat: run1 e MC was partly used in the BDT training (docs/PART_A_SR_CUT.md, section 3.1), so its distributions
after a BDT cut can be biased; the summary marks it.

Outputs (aggregated only; Belle II rule: ntuples are not passed to agents):
  BBbkg_weights/bbbar_diagnostics_<tag>.csv          1D histograms, one row per bin and sample
  BBbkg_weights/bbbar_diagnostics_<tag>_summary.csv  per selection: data, MC, data/MC; per variable the relative
                                                     slope of data/MC and the shape chi2 of data vs MC
  BBbkg_weights/bbbar_diagnostics_<tag>.json         settings, MC removed by the blinding veto, file list
  Notebooks/Plotting/plots/bbbar_diagnostics/bbbar_diagnostics_<tag>.pdf   US Letter pages

Run (analyst):  python3 scripts/6_BBbkg_diagnostics.py [--runs run1 run2] [--channels e mu] [--max-files N]
                python3 scripts/6_BBbkg_diagnostics.py --inputs [--no-offres]
                python3 scripts/6_BBbkg_diagnostics.py --grid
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
CONT_SCALE_ALT = 1.15
GRID_KEY = ['run', 'channel', 'charge', 'level', 'grid']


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
                for var, (edges, _) in self.variables.items():
                    if var not in g:
                        continue
                    sw, sw2 = fold_hist(g[var].to_numpy(), w, edges)
                    k = tuple(keys) + (iv, var, lab)
                    if k in self.h:
                        self.h[k][0] += sw
                        self.h[k][1] += sw2
                    else:
                        self.h[k] = [sw, sw2]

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
    if t.empty:
        return t
    t = t[t['run'] != 'all']
    r = t[t['run'].isin(['run1', 'run2'])]
    if r.empty:
        return t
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


def summarize(t):
    rows = []
    if t.empty:
        return pd.DataFrame()
    for key, q in t.groupby(KEY):
        vs = set(q['variable'])
        v0 = 'p_D_l' if 'p_D_l' in vs else sorted(vs)[0]      # no NaN in p_D_l; every event in one bin
        x, d, m, m2 = data_mc(q, None, v0)
        D, M, M2 = d.sum(), m.sum(), m2.sum()
        r = D / M if M > 0 else np.nan
        dr = r * np.sqrt(1.0 / D + M2 / M ** 2) if D > 0 and M > 0 else np.nan
        row = dict(zip(KEY, key), data=D, mc=M, ratio=r, ratio_err=dr,
                   note='run1 e MC partly used in the BDT training' if key[0] == 'run1' and key[1] == 'e' else '')
        for var in [v for v in VARIABLES if v in vs] + sorted(vs - set(VARIABLES)):
            x, d, m, m2 = data_mc(q, None, var)
            s, ds = ratio_slope(x, d, m, m2)
            c2, ndf = shape_chi2(d, m, m2)
            row[f'slope_{var}'] = s
            row[f'slope_err_{var}'] = ds
            row[f'shape_chi2_{var}'] = c2
            row[f'ndf_{var}'] = ndf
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
    """2D sums of w and w^2, overflow folded into the edge bins; entries with a non-finite x or y dropped."""
    x = np.clip(np.asarray(x, dtype=float), xe[0], np.nextafter(xe[-1], -np.inf))
    y = np.clip(np.asarray(y, dtype=float), ye[0], np.nextafter(ye[-1], -np.inf))
    w = np.asarray(w, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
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
    if t.empty:
        return t
    t = t[t['run'] != 'all']
    r = t[t['run'].isin(['run1', 'run2'])]
    if r.empty:
        return t
    s = r.groupby(['channel', 'charge', 'level', 'interval', 'grid', 'sample', 'ix', 'iy', 'xlo', 'xhi', 'ylo', 'yhi'],
                  as_index=False)[['sumw', 'sumw2']].sum()
    s.insert(0, 'run', 'all')
    return pd.concat([t, s[t.columns]], ignore_index=True)


def _ratio_err(d, m, m2):
    with np.errstate(divide='ignore', invalid='ignore'):
        r = np.where(m > 0, d / m, np.nan)
        e = r * np.sqrt(np.where(d > 0, 1.0 / d, np.nan) + np.where(m > 0, m2 / m ** 2, np.nan))
    return r, e


def grid_summary(t, cont_alt=CONT_SCALE_ALT):
    """Per cell (run, channel, charge, level, grid, ix, iy): data, MC per group in the window and sidebands, data/MC,
    R_fD, R_cb, R_cb with continuum x cont_alt, and R_trueD, each with its statistical error (data and MC)."""
    if t.empty:
        return pd.DataFrame()
    q = t[t['interval'].isin(['win', 'sb'])]
    cell = GRID_KEY + ['ix', 'iy', 'xlo', 'xhi', 'ylo', 'yhi']
    w = q.pivot_table(index=cell, columns=['interval', 'sample'], values=['sumw', 'sumw2'], aggfunc='sum',
                      fill_value=0.0)
    out = w.index.to_frame(index=False)

    def get(v, iv, labs):
        tot = np.zeros(len(w))
        for lab in labs:
            if (v, iv, lab) in w.columns:
                tot = tot + w[(v, iv, lab)].to_numpy(dtype=float)
        return tot

    groups = list(INPUT_GROUPS)
    for iv in ('win', 'sb'):
        out[f'data_{iv}'] = get('sumw', iv, ['data'])
        out[f'mc_{iv}'] = get('sumw', iv, groups)
        for g in groups:
            out[f'{g}_{iv}'] = get('sumw', iv, [g])
        r, e = _ratio_err(out[f'data_{iv}'].to_numpy(), out[f'mc_{iv}'].to_numpy(), get('sumw2', iv, groups))
        out[f'ratio_{iv}'], out[f'ratio_err_{iv}'] = r, e
    nonfake = [g for g in groups if g not in FAKE_GROUPS]
    with np.errstate(divide='ignore', invalid='ignore'):
        Ds, F, V_F = get('sumw', 'sb', ['data']), get('sumw', 'sb', FAKE_GROUPS), get('sumw2', 'sb', FAKE_GROUPS)
        N, V_N = get('sumw', 'sb', nonfake), get('sumw2', 'sb', nonfake)
        rf = np.where(F > 0, (Ds - N) / F, np.nan)
        v_rf = (Ds + V_N) / F ** 2 + rf ** 2 * V_F / F ** 2
        out['R_fD'], out['R_fD_err'] = rf, np.sqrt(v_rf)
        Dw = get('sumw', 'win', ['data'])
        Fw, V_Fw = get('sumw', 'win', FAKE_GROUPS), get('sumw2', 'win', FAKE_GROUPS)
        fake_w = rf * Fw
        v_fake_w = rf ** 2 * V_Fw + Fw ** 2 * v_rf

        def estimate(num_groups, fixed, fixed_scale=None):
            fixed_scale = fixed_scale or {}
            S = get('sumw', 'win', num_groups)
            V_S = get('sumw2', 'win', num_groups)
            fx = sum(fixed_scale.get(g, 1.0) * get('sumw', 'win', [g]) for g in fixed)
            v_fx = sum(fixed_scale.get(g, 1.0) ** 2 * get('sumw2', 'win', [g]) for g in fixed)
            R = np.where(S > 0, (Dw - fake_w - fx) / S, np.nan)
            return R, np.sqrt((Dw + v_fake_w + v_fx) / S ** 2 + R ** 2 * V_S / S ** 2)

        out['R_cb'], out['R_cb_err'] = estimate(['comb+hadB'], ['continuum', 'sig+norm', 'other'])
        out['R_cb_cont_alt'], out['R_cb_cont_alt_err'] = estimate(['comb+hadB'], ['continuum', 'sig+norm', 'other'],
                                                                  {'continuum': cont_alt})
        out['R_trueD'], out['R_trueD_err'] = estimate(['comb+hadB', 'sig+norm', 'continuum'], ['other'])
        mw = out['mc_win'].to_numpy()
        out['cb_frac_win'] = np.where(mw > 0, out['comb+hadB_win'] / mw, np.nan)
        out['fake_frac_win'] = np.where(mw > 0, Fw / mw, np.nan)
    out['cont_alt'] = cont_alt
    return out


def grid_transfer(t, grid='fakeD_x_pD'):
    """Fake-D transfer test: per (run, channel, charge, level) and x bin of grid (summed over y), data/MC and the
    fake-D share of the MC in each D_M interval."""
    if t.empty:
        return pd.DataFrame()
    q = t[t['grid'] == grid]
    k = ['run', 'channel', 'charge', 'level', 'ix', 'xlo', 'xhi', 'interval']
    dat = q[q['sample'] == 'data'].groupby(k)['sumw'].sum().rename('data')
    mc = q[q['sample'] != 'data'].groupby(k)[['sumw', 'sumw2']].sum().rename(columns=dict(sumw='mc', sumw2='mc2'))
    fk = q[q['sample'].isin(FAKE_GROUPS)].groupby(k)['sumw'].sum().rename('fake')
    out = pd.concat([dat, mc, fk], axis=1).fillna(0.0).reset_index()
    out['ratio'], out['ratio_err'] = _ratio_err(out['data'].to_numpy(), out['mc'].to_numpy(), out['mc2'].to_numpy())
    with np.errstate(divide='ignore', invalid='ignore'):
        out['fake_frac'] = np.where(out['mc'] > 0, out['fake'] / out['mc'], np.nan)
    out.insert(4, 'grid', grid)
    return out.drop(columns=['mc2'])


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


def _ratio_page(pdf, plt, t, curves, title, variables=None):
    """curves: [(label, key tuple)]; 3 x 3 panels of data/MC per variable (variables: [(name, label)], <= 9)."""
    fig = plt.figure(figsize=LETTER)
    axes = _grid(fig, title)
    for ax in axes[len(variables or _var_labels(None)):]:
        ax.axis('off')
    for ax, (var, lab) in zip(axes, variables or _var_labels(None)):
        for cl, key in curves:
            x, d, m, m2 = data_mc(t, key, var)
            ok = m > 0
            if not ok.any():
                continue
            r = np.where(ok, d / np.where(ok, m, 1), np.nan)
            e = np.where(ok, np.sqrt(np.maximum(d, 1)) / np.where(ok, m, 1), np.nan)
            ax.errorbar(x, r, yerr=e, fmt='.', ms=3, lw=0.7, label=cl)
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
        edges = table_edges(q)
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
        n = len(edges) - 1
        bottom = np.zeros(n)
        for g in order:
            y = np.zeros(n)
            gg = mc[mc['group'] == g].groupby('bin')['sumw'].sum()
            y[gg.index.to_numpy(dtype=int)] = gg.to_numpy()
            if y.sum() <= 0:
                continue
            ax.bar(edges[:-1], y, width=np.diff(edges), bottom=bottom, align='edge', label=g, lw=0)
            bottom += y
        if not by_origin:
            x, d, m, m2 = data_mc(q, None, var)
            ax.errorbar(x, d, yerr=np.sqrt(d), fmt='k.', ms=3, lw=0.7, label='data')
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
                '(SR never unblinded; WC-tight blind until B9); data counts of removed events are not computed.', '']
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
                f'blinding: events with a candidate passing {meta["lgb_tight"]} removed from nocut and its slices', '',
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


def _heatmap(ax, cells, col, err_col, grid, title, vmin=0.4, vmax=1.6):
    """One grid as a colored table of col (centered at 1), value and error written in each cell."""
    xv, xe, yv, ye = GRIDS[grid]
    z = np.full((len(xe) - 1, len(ye) - 1), np.nan)
    e = np.full_like(z, np.nan)
    if not cells.empty:
        z[cells['ix'].to_numpy(int), cells['iy'].to_numpy(int)] = cells[col].to_numpy(float)
        e[cells['ix'].to_numpy(int), cells['iy'].to_numpy(int)] = cells[err_col].to_numpy(float)
    ax.pcolormesh(np.arange(len(ye)), np.arange(len(xe)), np.ma.masked_invalid(z), cmap='RdBu_r', vmin=vmin,
                  vmax=vmax, shading='flat')
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            if np.isfinite(z[i, j]):
                ax.text(j + 0.5, i + 0.5, f'{z[i, j]:.2f}\n±{e[i, j]:.2f}', ha='center', va='center', fontsize=3.6)
    ax.set_xticks(np.arange(len(ye)))
    ax.set_xticklabels([f'{v:g}' for v in ye], fontsize=4.5)
    ax.set_yticks(np.arange(len(xe)))
    ax.set_yticklabels([f'{v:g}' for v in xe], fontsize=4.5)
    ax.set_xlabel(GRID_LABELS.get(yv, yv), fontsize=6)
    ax.set_ylabel(GRID_LABELS.get(xv, xv), fontsize=6)
    ax.set_title(title, fontsize=6)


def make_pdf_grid(s, tr, path, meta):
    """Pages of the --grid mode: per channel x charge x level, heatmaps of R_cb, R_trueD and window data/MC (run sum),
    R_cb per run, and the fake-D transfer test."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    os.makedirs(os.path.dirname(path), exist_ok=True)
    grids = [g for g in GRIDS if g in set(s['grid'])]
    with PdfPages(path) as pdf:
        head = [f'B3 grid diagnostics ({meta["date"]}), MC before the tuning (PID x {MC_SCALE}); decision B3-grid',
                f'levels: nocut (no BDT cut), comb ({meta["lgb_comb"]}); each -> BCS; blinding as the default mode',
                'R_fD: sideband data/MC of fake D (other groups at MC), per cell',
                'R_cb: window (data - R_fD fakeD - continuum - sig+norm - other) / comb+hadB',
                f'R_cb (cont x {CONT_SCALE_ALT}): the same with continuum x {CONT_SCALE_ALT}',
                'R_trueD: window (data - R_fD fakeD - other) / (comb+hadB + sig+norm + continuum)',
                'errors: statistical (data and MC) only; colors 0.4 (blue) to 1.6 (red)',
                'D_M intervals: win 1.855-1.885; sb = sbL (1.79-1.82) + sbH (1.92-1.95); sbL_out < 1.805, '
                'sbH_out >= 1.935']
        _text_pages(pdf, plt, head, 'B3 grid diagnostics')
        combos = s[['channel', 'charge', 'level']].drop_duplicates().sort_values(['level', 'charge', 'channel'],
                                                                                 ascending=[False, False, True])
        for ch, chg, lv in combos.itertuples(index=False):
            sel = s[(s['channel'] == ch) & (s['charge'] == chg) & (s['level'] == lv)]
            fig = plt.figure(figsize=LETTER)
            axes = _grid(fig, f'{ch} {chg} {lv}, run1 + run2: R_cb, R_trueD, window data/MC per cell')
            for row, (col, lab) in enumerate((('R_cb', 'R_cb'), ('R_trueD', 'R_trueD'), ('ratio_win', 'data/MC win'))):
                for k, g in enumerate(grids[:3]):
                    _heatmap(axes[3 * row + k], sel[(sel['run'] == 'all') & (sel['grid'] == g)], col,
                             col + '_err' if col != 'ratio_win' else 'ratio_err_win', g, f'{lab}: {g}')
            fig.tight_layout(rect=(0, 0, 1, 0.97))
            pdf.savefig(fig)
            plt.close(fig)
            fig = plt.figure(figsize=LETTER)
            axes = _grid(fig, f'{ch} {chg} {lv}: R_cb per run, and with continuum x {CONT_SCALE_ALT} (run sum)')
            for row, (run, col) in enumerate((('run1', 'R_cb'), ('run2', 'R_cb'), ('all', 'R_cb_cont_alt'))):
                for k, g in enumerate(grids[:3]):
                    _heatmap(axes[3 * row + k], sel[(sel['run'] == run) & (sel['grid'] == g)], col, col + '_err', g,
                             f'{col} {run}: {g}')
            fig.tight_layout(rect=(0, 0, 1, 0.97))
            pdf.savefig(fig)
            plt.close(fig)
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
                        ax.errorbar(g['ix'] + 0.5 + 0.06 * (k - 2.5), g['ratio'], yerr=g['ratio_err'], fmt='.', ms=3,
                                    lw=0.7, label=iv)
                    ax.set_xticks(np.arange(len(FAKED_EDGES)))
                    ax.set_xticklabels([f'{v:g}' for v in FAKED_EDGES], fontsize=5)
                    ax.axhline(1, color='grey', lw=0.5)
                    ax.set_xlabel('fakeD_prob', fontsize=7)
                    ax.set_ylabel('data / MC', fontsize=7)
                    ax.set_title(f'{ch} {chg}', fontsize=7)
                    ax.tick_params(labelsize=6)
                    ax.legend(fontsize=5)
                for ax in axes[len(cc):]:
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
                 pid_run=None, grid=False):
    """One file: load, BDT on every candidate, selections, histograms. run is the label ('offres' for the
    off-resonance samples), pid_run the run of the PID tables (default run); grid: levels 'nocut' and 'comb' only."""
    import bbbar_io as bio
    df = _load_offres(path, tree, util, uproot) if offres else bio._load([path], tree, util, uproot)
    if len(df) == 0:
        return
    df = df.reset_index(drop=True)
    util.add_derived_variables([df])
    df = util.apply_mva_bcs(df, util.training_variables, 'ell_p>0', library='lgbm', model='multiclass', bcs=None)
    df = df.reset_index(drop=True)
    sel, keep = select_levels(df, util.lgb_tight, util.lgb_comb, inputs=inputs)
    if grid:
        sel = {k: v for k, v in sel.items() if k in ('nocut', 'comb')}
    for lv, d in sel.items():
        keys = (run, ch, charge, lv)
        if is_data:
            acc.add(d, keys)
            continue
        if d.empty:
            continue
        # n_variations=1, not 0: with 0, sysvar writes no per-particle weight columns and apply_pid_corrections
        # fails (KeyError, analyst run 2026-12-06); the nominal weight does not depend on the number of variations
        d = util.apply_pid_corrections(df=d.copy(), run=pid_run or run, channel=ch, corr_col_name=PID_COL,
                                       n_variations=1)
        d = d.drop(columns=[c for c in d.columns if c.startswith(PID_COL + '_')])
        d[W_COL] = d[PID_COL].to_numpy(dtype=float) * MC_SCALE
        acc.add(sample_labels(util.classify_mc_dict(d, ch, template=False)), keys, weight=W_COL, sample='mc')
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
    a = ap.parse_args(argv)
    if a.grid and a.inputs:
        ap.error('--grid and --inputs are separate modes')
    import uproot
    import utilities as util

    tag = a.tag or f'{"+".join(a.charges)}_{"+".join(a.channels)}_{"+".join(a.runs)}'
    if a.grid:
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
                process_file(data_file, tree, run, ch, charge, True, acc, util, uproot, veto_mc, inputs=a.inputs,
                             grid=a.grid)
                for i, p in enumerate(mc_files):
                    print(f'[{run} {ch} {charge}] MC {i + 1}/{len(mc_files)} {os.path.basename(p)}')
                    process_file(p, tree, run, ch, charge, False, acc, util, uproot, veto_mc, inputs=a.inputs,
                                 grid=a.grid)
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
    t = acc.table()
    if a.grid:
        return _write_grid(t, tag, a, util, veto_mc, files)
    if a.inputs:                              # per-run tables are not kept in this mode (file size)
        t = t[t['run'].isin(['all', 'offres'])].reset_index(drop=True)
    s = summarize(t)
    out = os.path.join(ROOT, 'BBbkg_weights', f'bbbar_diagnostics_{tag}')
    t.to_csv(out + '.csv', index=False)
    s.to_csv(out + '_summary.csv', index=False)
    rank = input_ranking(s) if a.inputs else None
    if a.inputs:
        rank.to_csv(out + '_ranking.csv', index=False)
    meta = dict(written_by='scripts/6_BBbkg_diagnostics.py', date=datetime.date.today().isoformat(),
                decisions='docs/DECISIONS_LOG.md, B3-diag, B3-inputs and SR-blind', mode='inputs' if a.inputs else 'default',
                inputs=list(util.training_variables) + list(EXTRA_INPUT_VARS) if a.inputs else None, lgb_tight=util.lgb_tight,
                lgb_comb=util.lgb_comb, continuum_slice=CONTINUUM_SLICE, mc_scale=MC_SCALE,
                d_intervals=dict(D_INTERVALS), max_files=a.max_files,
                mc_candidates_removed_by_blinding_veto=veto_mc, files=files,
                variables={v: list(map(float, e)) for v, (e, _) in (acc.variables or {}).items()})
    with open(out + '.json', 'w') as f:
        json.dump(meta, f, indent=1, allow_nan=False)
    pdf = os.path.join(ROOT, 'Notebooks', 'Plotting', 'plots', 'bbbar_diagnostics', f'bbbar_diagnostics_{tag}.pdf')
    if not a.no_plots:
        if a.inputs:
            make_pdf_inputs(t, rank, pdf, meta)
        else:
            make_pdf(t, s, pdf, meta)
    if a.inputs:
        print(rank.groupby(KEY, sort=False).head(3).to_string(index=False))
    else:
        print('\n'.join(summary_lines(s)))
    return t, s


def _write_grid(t, tag, a, util, veto_mc, files):
    """Outputs of the --grid mode."""
    s = grid_summary(t)
    tr = grid_transfer(t)
    out = os.path.join(ROOT, 'BBbkg_weights', f'bbbar_diagnostics_{tag}')
    t.to_csv(out + '.csv', index=False)
    s.to_csv(out + '_summary.csv', index=False)
    tr.to_csv(out + '_transfer.csv', index=False)
    meta = dict(written_by='scripts/6_BBbkg_diagnostics.py', date=datetime.date.today().isoformat(),
                decisions='docs/DECISIONS_LOG.md, B3-diag, B3-grid and SR-blind', mode='grid',
                lgb_tight=util.lgb_tight, lgb_comb=util.lgb_comb, mc_scale=MC_SCALE, cont_scale_alt=CONT_SCALE_ALT,
                d_intervals=dict(GRID_INTERVALS), max_files=a.max_files,
                grids={k: dict(x=x, x_edges=list(map(float, xe)), y=y, y_edges=list(map(float, ye)))
                       for k, (x, xe, y, ye) in GRIDS.items()},
                mc_candidates_removed_by_blinding_veto=veto_mc, files=files)
    with open(out + '.json', 'w') as f:
        json.dump(meta, f, indent=1, allow_nan=False)
    if not a.no_plots:
        make_pdf_grid(s, tr, os.path.join(ROOT, 'Notebooks', 'Plotting', 'plots', 'bbbar_diagnostics',
                                          f'bbbar_diagnostics_{tag}.pdf'), meta)
    q = s[(s['run'] == 'all') & (s['grid'] == 'fakeD_x_pD')]
    print(q.groupby(['channel', 'charge', 'level', 'ix'])[['data_win', 'mc_win']].sum().assign(
        ratio=lambda x: x.data_win / x.mc_win).to_string())
    return t, s, tr


if __name__ == '__main__':
    main()
