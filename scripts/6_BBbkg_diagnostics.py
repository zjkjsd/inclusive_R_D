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

Caveat: run1 e MC was partly used in the BDT training (docs/PART_A_SR_CUT.md, section 3.1), so its distributions
after a BDT cut can be biased; the summary marks it.

Outputs (aggregated only; Belle II rule: ntuples are not passed to agents):
  BBbkg_weights/bbbar_diagnostics_<tag>.csv          1D histograms, one row per bin and sample
  BBbkg_weights/bbbar_diagnostics_<tag>_summary.csv  per selection: data, MC, data/MC; per variable the relative
                                                     slope of data/MC and the shape chi2 of data vs MC
  BBbkg_weights/bbbar_diagnostics_<tag>.json         settings, MC removed by the blinding veto, file list
  Notebooks/Plotting/plots/bbbar_diagnostics/bbbar_diagnostics_<tag>.pdf   US Letter pages

Run (analyst):  python3 scripts/6_BBbkg_diagnostics.py [--runs run1 run2] [--channels e mu] [--max-files N]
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


def levels(lgb_comb=LGB_COMB):
    """(name, MVA cut or None, blinding veto applied)."""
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


def select_levels(df, tight_cut=LGB_TIGHT, lgb_comb=LGB_COMB):
    """{level: best candidates}; also the blinding mask (for the MC bookkeeping)."""
    keep = blind_event_mask(df, tight_cut)
    out = {}
    for name, cut, veto in levels(lgb_comb):
        out[name] = best_candidates(df[keep] if veto else df, cut)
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
        else:
            d['sample'] = comp
        parts.append(d)
    return pd.concat(parts) if parts else pd.DataFrame(columns=['sample'])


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

    def __init__(self, variables=VARIABLES):
        self.variables = variables
        self.h = {}

    def add(self, df, keys, weight=None, sample='data'):
        if df is None or len(df) == 0:
            return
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
    """Append run 'all' = sum over the runs present."""
    if t.empty:
        return t
    t = t[t['run'] != 'all']
    s = t.groupby(['channel', 'charge', 'level', 'interval', 'variable', 'sample', 'bin', 'lo', 'hi'],
                  as_index=False)[['sumw', 'sumw2']].sum()
    s.insert(0, 'run', 'all')
    return pd.concat([t, s[t.columns]], ignore_index=True)


def data_mc(t, key, var):
    """Per-bin (centres, data, MC, MC sumw2) of one selection and variable."""
    q = t[(t['variable'] == var)]
    for k, v in zip(KEY, key):
        q = q[q[k] == v]
    dat = q[q['sample'] == 'data'].sort_values('bin')
    mc = q[q['sample'] != 'data'].groupby('bin')[['sumw', 'sumw2', 'lo', 'hi']].agg(
        {'sumw': 'sum', 'sumw2': 'sum', 'lo': 'first', 'hi': 'first'})
    edges = VARIABLES[var][0]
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
        x, d, m, m2 = data_mc(t, key, v0)
        D, M, M2 = d.sum(), m.sum(), m2.sum()
        r = D / M if M > 0 else np.nan
        dr = r * np.sqrt(1.0 / D + M2 / M ** 2) if D > 0 and M > 0 else np.nan
        row = dict(zip(KEY, key), data=D, mc=M, ratio=r, ratio_err=dr,
                   note='run1 e MC partly used in the BDT training' if key[0] == 'run1' and key[1] == 'e' else '')
        for var in VARIABLES:
            if var not in set(q['variable']):
                continue
            x, d, m, m2 = data_mc(t, key, var)
            s, ds = ratio_slope(x, d, m, m2)
            c2, ndf = shape_chi2(d, m, m2)
            row[f'slope_{var}'] = s
            row[f'slope_err_{var}'] = ds
            row[f'shape_chi2_{var}'] = c2
            row[f'ndf_{var}'] = ndf
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------
# plots (US Letter)
# ------------------------------------------------------------------------------------------------
LETTER = (8.5, 11.0)
PLOT_GROUPS = (('signal + norm. (B→D(*)(*)ℓν/τν)', lambda s: s.startswith('$') or s == 'bkg_other_signal'),
               ('comb', lambda s: s.startswith('bkg_combinatorial')),
               ('hadB', lambda s: s.startswith('bkg_hadronicB_secondaryL')),
               ('continuum', lambda s: s == 'bkg_continuum'),
               ('fakeD', lambda s: s == 'bkg_fakeD'),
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


def _ratio_page(pdf, plt, t, curves, title):
    """curves: [(label, key tuple)]; 3 x 3 panels of data/MC per variable."""
    fig = plt.figure(figsize=LETTER)
    axes = _grid(fig, title)
    for ax, (var, (edges, lab)) in zip(axes, VARIABLES.items()):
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


def _stack_page(pdf, plt, t, key, title, by_origin=False):
    fig = plt.figure(figsize=LETTER)
    axes = _grid(fig, title)
    q0 = _sel(t, **dict(zip(KEY, key)))
    for ax, (var, (edges, lab)) in zip(axes, VARIABLES.items()):
        q = q0[q0['variable'] == var]
        mc = q[q['sample'] != 'data'].copy()
        if by_origin:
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
            x, d, m, m2 = data_mc(t, key, var)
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


# ------------------------------------------------------------------------------------------------
# loading (on the analyst's machine)
# ------------------------------------------------------------------------------------------------
def process_file(path, tree, run, ch, charge, is_data, acc, util, uproot, veto_mc):
    import bbbar_io as bio
    df = bio._load([path], tree, util, uproot)
    if len(df) == 0:
        return
    df = df.reset_index(drop=True)
    util.add_derived_variables([df])
    df = util.apply_mva_bcs(df, util.training_variables, 'ell_p>0', library='lgbm', model='multiclass', bcs=None)
    df = df.reset_index(drop=True)
    sel, keep = select_levels(df, util.lgb_tight, util.lgb_comb)
    for lv, d in sel.items():
        keys = (run, ch, charge, lv)
        if is_data:
            acc.add(d, keys)
            continue
        if d.empty:
            continue
        # n_variations=1, not 0: with 0, sysvar writes no per-particle weight columns and apply_pid_corrections
        # fails (KeyError, analyst run 2026-12-06); the nominal weight does not depend on the number of variations
        d = util.apply_pid_corrections(df=d.copy(), run=run, channel=ch, corr_col_name=PID_COL, n_variations=1)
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
    a = ap.parse_args(argv)
    import uproot
    import utilities as util

    tag = a.tag or f'{"+".join(a.charges)}_{"+".join(a.channels)}_{"+".join(a.runs)}'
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
                process_file(data_file, tree, run, ch, charge, True, acc, util, uproot, veto_mc)
                for i, p in enumerate(mc_files):
                    print(f'[{run} {ch} {charge}] MC {i + 1}/{len(mc_files)} {os.path.basename(p)}')
                    process_file(p, tree, run, ch, charge, False, acc, util, uproot, veto_mc)
    t = acc.table()
    s = summarize(t)
    out = os.path.join(ROOT, 'BBbkg_weights', f'bbbar_diagnostics_{tag}')
    t.to_csv(out + '.csv', index=False)
    s.to_csv(out + '_summary.csv', index=False)
    meta = dict(written_by='scripts/6_BBbkg_diagnostics.py', date=datetime.date.today().isoformat(),
                decisions='docs/DECISIONS_LOG.md, B3-diag and SR-blind', lgb_tight=util.lgb_tight,
                lgb_comb=util.lgb_comb, continuum_slice=CONTINUUM_SLICE, mc_scale=MC_SCALE,
                d_intervals=dict(D_INTERVALS), max_files=a.max_files,
                mc_candidates_removed_by_blinding_veto=veto_mc, files=files,
                variables={v: list(map(float, e)) for v, (e, _) in VARIABLES.items()})
    with open(out + '.json', 'w') as f:
        json.dump(meta, f, indent=1, allow_nan=False)
    if not a.no_plots:
        make_pdf(t, s, os.path.join(ROOT, 'Notebooks', 'Plotting', 'plots', 'bbbar_diagnostics',
                                    f'bbbar_diagnostics_{tag}.pdf'), meta)
    print('\n'.join(summary_lines(s)))
    return t, s


if __name__ == '__main__':
    main()
