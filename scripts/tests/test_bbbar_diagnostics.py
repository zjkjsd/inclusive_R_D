"""Tests of the B3 diagnostics script (scripts/6_BBbkg_diagnostics.py; decision B3-diag, docs/details/DECISIONS_LOG.md):
selection levels and BCS, the blinding veto (SR-blind), lepton origin, histograms, slope and shape estimators,
the per-file pipeline with a stand-in for utilities, the US Letter PDF, the --inputs mode (B3-inputs), the --grid
mode (B3-grid), the --truth mode (B3-truth) and the binning rule MERGE-20. No ntuples are read (Belle II rule).

Run: python3 scripts/tests/test_bbbar_diagnostics.py   (a few seconds)
"""
import importlib.util
import os
import sys
import tempfile
import types

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'tools'))


def _diag():
    spec = importlib.util.spec_from_file_location('diag', os.path.join(ROOT, 'scripts', '6_BBbkg_diagnostics.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


D = _diag()
TIGHT = dict(sig_prob=0.9, fakeD_prob=0.03, continuum_prob=0.03, combinatorial_prob=0.04)
COMB = dict(sig_prob=0.1, fakeD_prob=0.05, continuum_prob=0.05, combinatorial_prob=0.8)
QQ = dict(sig_prob=0.1, fakeD_prob=0.1, continuum_prob=0.7, combinatorial_prob=0.1)


def _cand(ev, chi2, probs, dcms=1.0, dm=1.87, mother=511, **kw):
    r = {'__experiment__': 26, '__run__': 1, '__event__': ev, '__production__': 1, 'B_D_ReChi2': chi2,
         'D_M': dm, 'D_CMS_p': dcms, 'ell_CMS_p': 1.2, 'p_D_l': dcms + 1.2, 'B0_recMissM2': 0.5,
         'B0_nROE_Tracks_my_mask': 5, 'ell_genMotherPDG': mother, 'ell_p': 1.5}
    r.update(probs)
    r.update(kw)
    return r


def _frame(rows):
    return pd.DataFrame(rows).reset_index(drop=True)


def test_blind_mask_and_levels():
    df = _frame([
        _cand(1, 1.0, COMB), _cand(1, 2.0, TIGHT, dcms=2.95),         # event 1 is an SR event
        _cand(2, 3.0, COMB), _cand(2, 0.5, QQ),                       # event 2: BCS without cut picks the qq one
        _cand(3, 1.0, TIGHT, dcms=2.95),                              # event 3: SR only
    ])
    keep = D.blind_event_mask(df)
    assert list(keep) == [False, False, True, True, False]
    sel, _ = D.select_levels(df)
    assert set(sel['nocut']['__event__']) == {2} and sel['nocut']['B_D_ReChi2'].iloc[0] == 0.5
    # comb is the tuning region: event 1 keeps its comb candidate, unchanged by the veto
    assert sorted(sel['comb']['__event__']) == [1, 2]
    assert set(sel['qq']['__event__']) == {2}
    for lv in ('nocut', 'qq'):
        assert (sel[lv]['D_CMS_p'] < 2.9).all()
    # no SR candidate is ever selected anywhere (lgb_comb and lgb_tight are disjoint)
    for d in sel.values():
        assert not d.eval(D.LGB_TIGHT).any()


def test_lepton_origin_and_labels():
    df = _frame([_cand(i, 1.0, COMB, mother=m) for i, m in enumerate((511, -521, 15, 411, -4122, 443, 211, 22))])
    assert list(D.lepton_origin(df)) == ['B', 'B', 'tau', 'charm', 'charm', 'charmonium', 'other', 'other']
    lab = D.sample_labels({'bkg_combinatorial': df.iloc[:4], 'bkg_fakeD': df.iloc[4:], 'bkg_continuum': df.iloc[:0]})
    assert len(lab) == len(df)
    assert set(lab['sample']) == {'bkg_combinatorial|B', 'bkg_combinatorial|tau', 'bkg_combinatorial|charm',
                                  'bkg_fakeD'}


def test_fold_hist():
    e = np.array([0.0, 1.0, 2.0])
    sw, sw2 = D.fold_hist(np.array([-5, 0.5, 1.5, 2.0, 9, np.nan]), np.array([1, 2, 3, 4, 5, 6.0]), e)
    assert list(sw) == [3, 12] and list(sw2) == [5, 9 + 16 + 25]


def test_slope_and_shape():
    x = np.linspace(0.05, 2.95, 30)
    m = np.full(30, 1e6)
    m2 = np.full(30, 1e6)
    xbar = np.sum(m * x) / np.sum(m)
    d = 0.85 * m * (1 + 0.2 * (x - xbar))
    s, ds = D.ratio_slope(x, d, m, m2)
    assert abs(s - 0.2) < 1e-9 and 0 < ds < 0.01
    c2, ndf = D.shape_chi2(0.85 * m, m, m2)
    assert c2 < 1e-12 and ndf == 29
    c2b, _ = D.shape_chi2(d, m, m2)
    assert c2b > 100


def _fake_util(rng):
    u = types.SimpleNamespace()
    u.lgb_tight, u.lgb_comb = D.LGB_TIGHT, D.LGB_COMB
    u.training_variables = []
    u.add_derived_variables = lambda dfs: None
    u.apply_mva_bcs = lambda df, feats, cut, **kw: df.query(cut)
    u.calls = []

    def pid(df, run, channel, corr_col_name, n_variations):
        u.calls.append(n_variations)
        df[corr_col_name] = 1.0
        return df
    u.apply_pid_corrections = pid
    u.classify_mc_dict = lambda df, ch, template=False: {
        'bkg_combinatorial': df[df['truth'] == 0], 'bkg_hadronicB_secondaryL': df[df['truth'] == 1],
        'bkg_fakeD': df[df['truth'] == 2], r'$D\ell\nu$': df[df['truth'] == 3]}
    return u


def _events(rng, n, is_data):
    rows = []
    for ev in range(n):
        for k in range(rng.integers(1, 4)):
            p = rng.dirichlet([1, 1, 1, 1])
            probs = dict(zip(D.PROB_COLS, p))
            tight = ev % 7 == 0 and k == 0
            if tight:
                probs = TIGHT
            x = rng.uniform(0.2, 2.6)
            rows.append(_cand(ev, rng.uniform(0, 10), probs, dcms=2.95 if tight else x,
                              dm=rng.choice([1.87, 1.80, 1.93]), mother=rng.choice([511, 411, 15]),
                              B0_recMissM2=rng.normal(1 - 0.5 * is_data, 3), truth=rng.integers(0, 4)))
    return _frame(rows)


def test_pipeline_and_pdf():
    rng = np.random.default_rng(7)
    util = _fake_util(rng)
    frames = {'data': _events(rng, 400, True), 'mc': _events(rng, 1600, False)}
    bio = importlib.import_module('bbbar_io')
    old = bio._load
    bio._load = lambda paths, tree, u, up: frames[paths[0]].copy()
    try:
        acc, veto = D.Accumulator(), {}
        for run in ('run1', 'run2'):
            D.process_file('data', 'B0_e', run, 'e', 'CC', True, acc, util, None, veto)
            D.process_file('mc', 'B0_e', run, 'e', 'CC', False, acc, util, None, veto)
    finally:
        bio._load = old
    assert set(util.calls) == {1}                                   # one PID variation (0 fails in sysvar)
    assert set(veto) == {'run1|e|CC', 'run2|e|CC'} and all(v > 0 for v in veto.values())   # MC only
    t = acc.table()
    assert set(t['run']) == {'run1', 'run2', 'all'}
    assert set(t['level']) == {'nocut', 'comb', 'qq'} and set(t['interval']) == {'win', 'sb'}
    # blinding: the SR candidates (p*_D = 2.95, last bin) never reach nocut or qq, data or MC
    last = t[(t['variable'] == 'D_CMS_p') & (t['bin'] == 29) & t['level'].isin(['nocut', 'qq'])]
    assert last['sumw'].sum() == 0
    # every selected event in exactly one bin of each variable; MC weight 0.25
    sel, _ = D.select_levels(frames['mc'])
    n_comb_win = len(sel['comb'].query(D.D_INTERVALS[0][1]))
    q = t[(t['run'] == 'run1') & (t['level'] == 'comb') & (t['interval'] == 'win') & (t['variable'] == 'p_D_l')
          & (t['sample'] != 'data')]
    assert abs(q['sumw'].sum() - 0.25 * n_comb_win) < 1e-9
    assert {'bkg_combinatorial|B', 'bkg_hadronicB_secondaryL|tau', 'bkg_fakeD'} <= set(t['sample'])
    s = D.summarize(t)
    assert len(s) == 3 * 3 * 2
    r = s[(s['run'] == 'all') & (s['level'] == 'comb') & (s['interval'] == 'win')].iloc[0]
    assert abs(r['ratio'] - r['data'] / r['mc']) < 1e-12
    assert s[(s['run'] == 'run1')]['note'].str.contains('BDT training').all()
    # slopes on the bins merged by rule MERGE-20: defined where at least 3 merged bins remain
    many = s['nbins_B0_recMissM2'] >= 3
    assert many.any() and np.isfinite(s.loc[many, 'slope_B0_recMissM2']).all()
    assert (s['nbins_B0_recMissM2'] <= len(D.VARIABLES['B0_recMissM2'][0]) - 1).all()
    from pypdf import PdfReader
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'x', 'diag.pdf')
        D.make_pdf(t, s, path, dict(date='2026-12-06', lgb_comb=D.LGB_COMB, lgb_tight=D.LGB_TIGHT))
        pages = PdfReader(path).pages
        assert len(pages) == 1 + 3 + 2 + 1
        for p in pages:
            assert (round(float(p.mediabox.width)), round(float(p.mediabox.height))) == (612, 792)


INPUTS = ['B0_cosTBTO', 'B0_KSFWV3', 'D_A1FflightDistanceSig_IP']


def _with_inputs(df, rng):
    df = df.copy()
    df['B0_cosTBTO'] = rng.uniform(0, 1, len(df))
    df['B0_KSFWV3'] = rng.normal(0, 1, len(df))
    df['D_A1FflightDistanceSig_IP'] = rng.exponential(2, len(df))
    df['B0_isContinuumEvent'] = (df['truth'] == 2) & (rng.uniform(size=len(df)) < 0.5)
    df['B0_isContinuumEvent'] = df['B0_isContinuumEvent'].astype(int)
    return df


def test_inputs_helpers():
    assert D.input_group('bkg_fakeD|qq') == 'fakeD|qq' and D.input_group('bkg_fakeD') == 'fakeD|BB'
    assert D.input_group('bkg_combinatorial|tau') == 'comb+hadB' and D.input_group('bkg_hadronicB_secondaryL|B') == 'comb+hadB'
    assert D.input_group(r'$D\ell\nu$') == 'sig+norm' and D.input_group('bkg_fakeTracks') == 'other'
    df = _frame([_cand(i, 1.0, COMB, truth=2) for i in range(4)])
    df['B0_isContinuumEvent'] = [1, 0, 1, 0]
    lab = D.sample_labels({'bkg_fakeD': df})
    assert list(lab['sample']) == ['bkg_fakeD|qq', 'bkg_fakeD|BB'] * 2
    e = D.quantile_edges(pd.DataFrame({'x': np.arange(1000.0), 'c': np.ones(1000)}), ['x', 'c', 'missing'], n=10)
    assert len(e['x'][0]) == 11 and e['x'][0][0] == 0 and e['x'][0][-1] == 999 and len(e['c'][0]) == 3
    assert 'missing' not in e
    t = pd.DataFrame(dict(run=['run1', 'run2', 'offres'], channel='e', charge='CC', level='nocut', interval='sb',
                          variable='x', sample='data', bin=0, lo=0.0, hi=1.0, sumw=[1.0, 2.0, 5.0], sumw2=[1.0, 2.0, 5.0]))
    a = D.add_run_sum(t)
    assert a[a.run == 'all'].sumw.sum() == 3.0 and a[a.run == 'offres'].sumw.sum() == 5.0


def test_inputs_slices():
    df = _frame([_cand(1, 1.0, dict(COMB, continuum_prob=0.1)), _cand(2, 1.0, dict(QQ, continuum_prob=0.3)),
                 _cand(3, 1.0, dict(QQ, continuum_prob=0.7)), _cand(4, 1.0, TIGHT)])
    sel, _ = D.select_levels(df, inputs=True)
    assert set(sel) == {'nocut', 'comb'} | {f'nocut/{t}_{n}' for t in ('cont', 'comb') for n in ('lo', 'mid', 'hi')}
    assert list(sel['nocut/cont_lo']['__event__']) == [1] and list(sel['nocut/cont_mid']['__event__']) == [2]
    assert list(sel['nocut/cont_hi']['__event__']) == [3]
    for t in ('cont', 'comb'):                                    # the slices partition the no-cut events
        assert sum(len(sel[f'nocut/{t}_{n}']) for n in ('lo', 'mid', 'hi')) == len(sel['nocut']) == 3


def test_inputs_pipeline_and_pdf():
    rng = np.random.default_rng(11)
    util = _fake_util(rng)
    frames = {'data': _with_inputs(_events(rng, 500, True), rng), 'mc': _with_inputs(_events(rng, 2000, False), rng)}
    bio = importlib.import_module('bbbar_io')
    old, old_off = bio._load, D._load_offres
    bio._load = lambda paths, tree, u, up: frames[paths[0]].copy()
    D._load_offres = lambda path, tree, u, up: frames[path].copy()
    try:
        acc, veto = D.Accumulator(variables=None, input_vars=INPUTS, relabel=D.input_group,
                                  fixed={v: D.VARIABLES[v] for v in D.EXTRA_INPUT_VARS}), {}
        for run in ('run1', 'run2'):
            D.process_file('data', 'B0_e', run, 'e', 'CC', True, acc, util, None, veto, inputs=True)
            D.process_file('mc', 'B0_e', run, 'e', 'CC', False, acc, util, None, veto, inputs=True)
            D.process_file('data', 'B0_e', 'offres', 'e', 'CC', True, acc, util, None, veto, inputs=True, offres=True,
                           pid_run=run)
            D.process_file('mc', 'B0_e', 'offres', 'e', 'CC', False, acc, util, None, veto, inputs=True, offres=True,
                           pid_run=run)
    finally:
        bio._load, D._load_offres = old, old_off
    assert set(acc.variables) == set(INPUTS) | set(D.EXTRA_INPUT_VARS)
    assert np.array_equal(acc.variables['D_CMS_p'][0], D.VARIABLES['D_CMS_p'][0])      # fixed bins, not quantiles
    t = acc.table()
    assert set(t['variable']) == set(INPUTS) | set(D.EXTRA_INPUT_VARS)
    assert set(t['sample']) <= set(D.INPUT_GROUPS) | {'data'} and {'fakeD|qq', 'fakeD|BB'} <= set(t['sample'])
    assert set(t['run']) == {'run1', 'run2', 'all', 'offres'}
    # 'all' is run1 + run2 only; offres (here the same frames twice) is not added to it
    q = t[(t.variable == 'B0_KSFWV3') & (t.level == 'nocut') & (t.interval == 'sb') & (t['sample'] == 'data')]
    assert abs(q[q.run == 'all'].sumw.sum() - q[q.run.isin(['run1', 'run2'])].sumw.sum()) < 1e-9
    assert abs(q[q.run == 'offres'].sumw.sum() - q[q.run == 'all'].sumw.sum()) < 1e-9
    t = t[t['run'].isin(['all', 'offres'])].reset_index(drop=True)
    s = D.summarize(t)
    rank = D.input_ranking(s)
    assert len(rank) == len(s) * (len(INPUTS) + len(D.EXTRA_INPUT_VARS))
    g = rank[(rank.run == 'all') & (rank.level == 'nocut') & (rank.interval == 'sb')]
    c = g.chi2_ndf.to_numpy()
    fin = np.isfinite(c)
    assert list(c[fin]) == sorted(c[fin], reverse=True) and not fin[:fin.sum()].__contains__(False)   # NaN last
    from pypdf import PdfReader
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'inputs.pdf')
        D.make_pdf_inputs(t, rank, path, dict(date='2026-12-06', lgb_comb=D.LGB_COMB, lgb_tight=D.LGB_TIGHT,
                                              inputs=INPUTS + list(D.EXTRA_INPUT_VARS)))
        pages = PdfReader(path).pages
        assert len(pages) == 1 + 1 + 2 + 1                      # summary, inputs, two slice pages, stack
        assert all((round(float(p.mediabox.width)), round(float(p.mediabox.height))) == (612, 792) for p in pages)


def test_load_offres():
    """Beam-energy correction before the offline cut, as 5a: the read cut leaves out the ROE Mbc / DeltaE terms."""
    txt = open(os.path.join(ROOT, 'scripts', 'tools', 'utilities.py')).read()
    offline = txt.split("offline_cut = '")[1].split("'")[0]
    seen = {}
    ecms = 10.52
    frame = pd.DataFrame({'Ecms': [ecms] * 3, 'B0_CMS_roeP_my_mask': [0.3, 0.3, 0.3],
                          'B0_CMS_roeE_my_mask': [ecms / 2 - 0.2, ecms / 2 + 0.5, ecms / 2 - 6.0],
                          'B0_dr': [0.01] * 3, 'ell_p': [1.5] * 3})
    frame['B0_roeMbc_my_mask'] = np.sqrt((ecms / 2) ** 2 - 0.3 ** 2)
    frame['B0_roeDeltae_my_mask'] = frame['B0_CMS_roeE_my_mask'] - ecms / 2

    def concatenate(paths, library, cut, filter_branch):
        seen['cut'] = cut
        return frame.copy()
    up = types.SimpleNamespace(concatenate=concatenate)
    util = types.SimpleNamespace(offline_cut=offline, all_relevant_variables=list(frame.columns))
    df = D._load_offres('f.root', 'B0_e', util, up)
    assert 'roeMbc' not in seen['cut'] and 'roeDeltae' not in seen['cut'] and 'B0_dr' in seen['cut']
    k = 10.58 / ecms
    assert len(df) == 2                                          # DeltaE of the third < -4 after the correction
    assert np.allclose(df['B0_roeDeltae_my_mask'], frame['B0_CMS_roeE_my_mask'][:2] * k - 10.58 / 2)


def test_grid_hist_and_run_sum():
    xe, ye = np.array([0.0, 0.5, 1.0]), np.array([0.0, 1.0, 2.0, 3.0])
    sw, sw2 = D.fold_hist2d(np.array([0.1, 0.7, 2.0, -1, np.nan]), np.array([0.5, 2.5, 9.0, 1.5, 1.0]),
                            np.array([1.0, 2.0, 3.0, 4.0, 5.0]), xe, ye)
    assert sw.shape == (2, 3) and sw.sum() == 10 and sw[0, 0] == 1 and sw[1, 2] == 5 and sw[0, 1] == 4
    assert sw2[1, 2] == 4 + 9
    # the D_M sub-ranges partition the sidebands of the ntuples (1.79-1.82, 1.92-1.95)
    dm = pd.DataFrame({'D_M': np.linspace(1.79, 1.95, 1601)})
    dm = dm[(dm.D_M < 1.82) | (dm.D_M > 1.92)]
    iv = dict(D.GRID_INTERVALS)
    n_sub = sum(len(dm.query(iv[k])) for k in ('sbL_out', 'sbL_in', 'sbH_in', 'sbH_out'))
    assert n_sub == len(dm.query(iv['sb'])) == len(dm)


def _grid_table(r_fake=1.1, r_cb=0.7, r_sn=1.0):
    """One cell, window and sidebands, with MC per group and data = r x MC per group (no fluctuation)."""
    mc = {'win': {'fakeD|qq': 100.0, 'fakeD|BB': 300.0, 'comb+hadB': 500.0, 'continuum': 50.0, 'sig+norm': 200.0,
                  'other': 20.0},
          'sb': {'fakeD|qq': 250.0, 'fakeD|BB': 700.0, 'comb+hadB': 10.0, 'continuum': 5.0, 'sig+norm': 3.0,
                 'other': 8.0}}
    scale = {'fakeD|qq': r_fake, 'fakeD|BB': r_fake, 'comb+hadB': r_cb, 'sig+norm': r_sn}
    rows = []
    for iv, groups in mc.items():
        for g, m in groups.items():
            rows.append(dict(run='all', channel='e', charge='WC', level='comb', interval=iv, grid='fakeD_x_pD',
                             sample=g, ix=1, iy=2, xlo=0.05, xhi=0.1, ylo=0.6, yhi=0.9, sumw=m, sumw2=m * D.MC_SCALE))
        rows.append(dict(rows[-1], sample='data', sumw=sum(scale.get(g, 1.0) * m for g, m in groups.items()),
                         sumw2=sum(scale.get(g, 1.0) * m for g, m in groups.items())))
    return pd.DataFrame(rows), mc


def test_grid_estimates():
    t, mc = _grid_table()
    s = D.grid_summary_cells(t)
    assert len(s) == 1
    r = s.iloc[0]
    W, S = mc['win'], mc['sb']
    # R_fD holds the non-fake sideband groups at MC: the sideband comb+hadB deficit (0.3 x 10) is put on fake D
    rf = 1.1 - 0.3 * S['comb+hadB'] / 950
    assert abs(r.R_fD - rf) < 1e-12
    d_w = 1.1 * 400 + 0.7 * 500 + 50 + 200 + 20
    assert abs(r.R_cb - (d_w - rf * 400 - 270) / 500) < 1e-12 and abs(r.R_cb - 0.7) < 0.01
    true = W['comb+hadB'] + W['sig+norm'] + W['continuum']
    assert abs(r.R_trueD - (d_w - rf * 400 - 20) / true) < 1e-12
    # continuum x 1.15: the 15 % of continuum comes out of comb+hadB
    assert abs(r.R_cb_cont_alt - (r.R_cb - 0.15 * W['continuum'] / W['comb+hadB'])) < 1e-12
    assert abs(r.ratio_win - r.data_win / r.mc_win) < 1e-12 and abs(r.cb_frac_win - 500 / 1170) < 1e-12
    # errors: closed forms (data Poisson, MC sumw2 = 0.25 x sumw), independent data in window and sidebands
    w2 = D.MC_SCALE
    Ds = 1.1 * 950 + 0.7 * 10 + 16
    F, N = 950.0, 26.0
    v_rf = (Ds + w2 * N) / F ** 2 + rf ** 2 * w2 * F / F ** 2
    assert abs(r.R_fD_err - np.sqrt(v_rf)) < 1e-12
    v_fw = rf ** 2 * w2 * 400 + 400 ** 2 * v_rf

    def err(R, S, fixed_var):
        return np.sqrt((d_w + v_fw + fixed_var) / S ** 2 + R ** 2 * w2 * S / S ** 2)
    assert abs(r.R_cb_err - err(r.R_cb, 500, w2 * 270)) < 1e-12
    assert abs(r.R_cb_cont_alt_err - err(r.R_cb_cont_alt, 500, w2 * (1.15 ** 2 * 50 + 220))) < 1e-12
    assert abs(r.R_trueD_err - err(r.R_trueD, 750, w2 * 20)) < 1e-12
    assert abs(r.ratio_err_win - np.sqrt(d_w / 1170 ** 2 + r.ratio_win ** 2 * w2 / 1170)) < 1e-12
    # no fake D anywhere in a cell: R_cb still defined (nothing to subtract), R_fD NaN
    t0 = t[~t['sample'].isin(D.FAKE_GROUPS)].copy()
    t0.loc[t0['sample'] == 'data', 'sumw'] = [0.7 * 500 + 270, 0.7 * 10 + 16]
    r0 = D.grid_summary_cells(t0).iloc[0]
    assert np.isnan(r0.R_fD) and abs(r0.R_cb - 0.7) < 1e-12
    # sig+norm sharing the deficit: R_cb absorbs it, R_trueD is then the common factor
    r2 = D.grid_summary_cells(_grid_table(r_sn=0.7)[0]).iloc[0]
    assert abs(r2.R_trueD - (0.7 * (500 + 200) + 50) / 750) < 0.01 and r2.R_cb < 0.7 - 0.05
    tr = D.grid_transfer(t)
    assert set(tr['interval']) == {'win', 'sb'}
    w = tr[tr.interval == 'sb'].iloc[0]
    assert abs(w.fake_frac - 950 / 976) < 1e-12 and abs(w.ratio - w.data / w.mc) < 1e-12


def test_merge_rule():
    """Rule MERGE-20 (user 2026-12-06): contiguous groups, decided from counts, every group within 20 % if possible."""
    d = np.array([5, 10, 40, 0, 3, 100, 2, 1.0])
    m = d * 1.0
    g = D.merge_groups([(d, m, 0.25 * m)])
    assert g[0][0] == 0 and g[-1][1] == len(d) and all(a[1] == b[0] for a, b in zip(g, g[1:]))
    assert all(D.rel_err(d[i:j].sum(), m[i:j].sum(), 0.25 * m[i:j].sum()) <= 0.2 for i, j in g[:-1])
    # needs 1.25 / d <= 0.04, i.e. d >= 31.25: (5, 10, 40), then (0, 3, 100), and the failing tail (2, 1) joins it
    assert g == [(0, 3), (3, 8)]
    # the ratio value does not enter: MC scaled by any factor (same MC counts, m2 x k^2) gives the same groups
    for k in (0.5, 1.3, 2.0):
        assert D.merge_groups([(d, k * m, k ** 2 * 0.25 * m)]) == g
    # two curves shown together share edges: each group satisfies both
    d2 = d[::-1].copy()
    g2 = D.merge_groups([(d, m, 0.25 * m), (d2, d2, 0.25 * d2)])
    for i, j in g2[:-1]:
        assert D.rel_err(d[i:j].sum(), m[i:j].sum(), 0.25 * m[i:j].sum()) <= 0.2
        assert D.rel_err(d2[i:j].sum(), d2[i:j].sum(), 0.25 * d2[i:j].sum()) <= 0.2
    assert D.merge_groups([(np.zeros(3), np.zeros(3), np.zeros(3))]) == [(0, 1), (1, 2), (2, 3)]
    # a curve empty in part of the range (e.g. after lgb_comb, fakeD_prob > 0.15) does not merge the other curves there
    full = np.full(6, 400.0)
    part = np.array([400, 400, 0, 0, 0, 0.0])
    assert D.merge_groups([(full, full, 0.25 * full), (part, part, 0.25 * part)]) == [(i, i + 1) for i in range(6)]
    assert D.merge_groups([(np.ones(4), np.ones(4), np.ones(4))]) == [(0, 4)]          # never enough: one bin
    # empty bins merged into a group do not move its position (MC-weighted centre)
    x = np.array([0.025, 0.075, 0.125, 0.2, 0.4])
    assert np.allclose(D.group_centers(x, np.array([10, 20, 30, 0, 0.0]), [(0, 1), (1, 5)]), [0.025, (1.5 + 3.75) / 50])


def test_grid_merge():
    """Rule MERGE-20 in the grid: along y per row, decided on the run sum, the same cells for run1 / run2."""
    xe, ye = D.GRIDS['fakeD_x_pD'][1], D.GRIDS['fakeD_x_pD'][3]
    rows = []
    rng = np.random.default_rng(1)
    for run in ('run1', 'run2'):
        for iy in range(len(ye) - 1):
            n = 400.0 if iy < 4 else 6.0                        # sparse above p*_D = 1.2 GeV
            for iv in ('win', 'sb'):
                for g, f in (('comb+hadB', 0.6), ('fakeD|BB', 0.3), ('sig+norm', 0.1)):
                    rows.append(dict(run=run, channel='e', charge='WC', level='comb', interval=iv, grid='fakeD_x_pD',
                                     sample=g, ix=0, iy=iy, xlo=xe[0], xhi=xe[1], ylo=ye[iy], yhi=ye[iy + 1],
                                     sumw=f * n * 4 * 0.25, sumw2=f * n * 4 * 0.25 ** 2))
                rows.append(dict(rows[-1], sample='data', sumw=float(rng.poisson(n)), sumw2=0.0))
    t = D.add_grid_run_sum(pd.DataFrame(rows))
    gm = D.grid_merge_map(t, 'ratio')
    groups = gm[('e', 'WC', 'comb', 'fakeD_x_pD', 0)]
    assert groups[:4] == [(0, 1), (1, 2), (2, 3), (3, 4)] and len(groups) < len(ye) - 1
    s = D.grid_summary(t)
    assert set(s['merge']) == {'Rcb', 'ratio'}
    a = s[(s['merge'] == 'ratio') & (s['run'] == 'all')]
    assert not a['low_stat'].any() and (a['rel_err_win'] <= 0.2).all()
    for run in ('run1', 'run2'):                                  # per run: the cells of the run sum
        r = s[(s['merge'] == 'ratio') & (s['run'] == run)]
        assert list(r.sort_values('iy')['ylo']) == list(a.sort_values('iy')['ylo'])
    # totals conserved by the merge
    m = D.merge_grid_table(t, gm)
    assert abs(m['sumw'].sum() - t['sumw'].sum()) < 1e-9


def test_grid_pipeline_and_pdf():
    rng = np.random.default_rng(5)
    util = _fake_util(rng)
    frames = {}
    for k, n in (('data', 500), ('mc', 2000)):
        f = _with_inputs(_events(rng, n, k == 'data'), rng)
        f['D_M'] = rng.choice([1.87, 1.80, 1.81, 1.93, 1.94], len(f))
        frames[k] = f
    bio = importlib.import_module('bbbar_io')
    old = bio._load
    bio._load = lambda paths, tree, u, up: frames[paths[0]].copy()
    try:
        acc, veto = D.GridAccumulator(), {}
        for run in ('run1', 'run2'):
            D.process_file('data', 'B0_wc_e', run, 'e', 'WC', True, acc, util, None, veto, grid=True)
            D.process_file('mc', 'B0_wc_e', run, 'e', 'WC', False, acc, util, None, veto, grid=True)
    finally:
        bio._load = old
    t = acc.table()
    assert set(t['run']) == {'run1', 'run2', 'all'} and set(t['level']) == {'nocut', 'comb'}
    assert set(t['interval']) == {k for k, _ in D.GRID_INTERVALS} and set(t['grid']) == set(D.GRIDS)
    assert set(t['sample']) <= set(D.INPUT_GROUPS) | {'data'}
    # blinding: the nocut data are exactly the vetoed no-cut BCS candidates (no SR candidate, p*_D = 2.95)
    sel_d, _ = D.select_levels(frames['data'])
    assert (sel_d['nocut']['D_CMS_p'] < 2.9).all()
    q = t[(t.grid == 'fakeD_x_pD') & (t.level == 'nocut') & (t.run == 'run1') & (t['sample'] == 'data')
          & (t.interval == 'win')]
    assert q['sumw'].sum() == len(sel_d['nocut'].query(D.D_INTERVALS[0][1]))
    # sub-ranges add up to the sidebands; every selected MC candidate counted once per grid, weight 0.25
    for grid in D.GRIDS:
        g = t[(t.grid == grid) & (t.run == 'run1') & (t.level == 'comb')]
        sb = g[g.interval == 'sb'].sumw.sum()
        assert abs(sb - g[g.interval.isin(['sbL_out', 'sbL_in', 'sbH_in', 'sbH_out'])].sumw.sum()) < 1e-9
    sel, _ = D.select_levels(frames['mc'])
    n = len(sel['comb'].query(D.D_INTERVALS[0][1]))
    g = t[(t.grid == 'fakeD_x_nROE') & (t.run == 'run1') & (t.level == 'comb') & (t.interval == 'win')
          & (t['sample'] != 'data')]
    assert abs(g.sumw.sum() - 0.25 * n) < 1e-9
    a = t[(t.run == 'all') & (t['sample'] == 'data')].sumw.sum()
    assert abs(a - t[t.run.isin(['run1', 'run2']) & (t['sample'] == 'data')].sumw.sum()) < 1e-9
    s = D.grid_summary(t)
    cells = sum((len(xe) - 1) * (len(ye) - 1) for _, xe, _, ye in D.GRIDS.values())
    assert len(s) <= 3 * 2 * cells and {'R_cb', 'R_trueD', 'R_fD', 'R_cb_cont_alt'} <= set(s.columns)
    tr = D.grid_transfer(t)
    assert set(tr['interval']) == {k for k, _ in D.GRID_INTERVALS}
    from pypdf import PdfReader
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'grid.pdf')
        D.make_pdf_grid(s, tr, path, dict(date='2026-12-06', lgb_comb=D.LGB_COMB))
        pages = PdfReader(path).pages
        assert len(pages) == 1 + 3 * 2 + 2                   # text, 3 pages per level (e WC), transfer per level
        assert all((round(float(p.mediabox.width)), round(float(p.mediabox.height))) == (612, 792) for p in pages)


def test_rederive_from_csv():
    """--from-csv: summary (and ranking / transfer) again from a committed table, the table unchanged."""
    import json
    rng = np.random.default_rng(2)
    acc = D.Accumulator()
    for run in ('run1', 'run2'):
        for lab, n in (('data', 300), ('mc', 1200)):
            f = _events(rng, n, lab == 'data')
            sel, _ = D.select_levels(f)
            for lv, dd in sel.items():
                if lab == 'data':
                    acc.add(dd, (run, 'e', 'CC', lv))
                else:
                    dd = dd.assign(sample='bkg_fakeD', w=0.25)
                    acc.add(dd, (run, 'e', 'CC', lv), weight='w', sample='mc')
    t = acc.table()
    with tempfile.TemporaryDirectory() as tmp:
        base = os.path.join(tmp, 'bbbar_diagnostics_X')
        t.to_csv(base + '.csv', index=False)
        with open(base + '.json', 'w') as fh:
            json.dump(dict(mode='default', date='2026-12-06', lgb_comb=D.LGB_COMB, lgb_tight=D.LGB_TIGHT), fh)
        before = open(base + '.csv').read()
        s, _ = D.rederive(base + '.csv', no_plots=True, summaries=True)
        assert open(base + '.csv').read() == before
        s2 = pd.read_csv(base + '_summary.csv')
        # a table written without the run sum gives the same summary
        D._save_table(t, base + '.csv')
        assert 'all' not in set(pd.read_csv(base + '.csv')['run'])
        s3, _ = D.rederive(base + '.csv', no_plots=True)
        assert len(s3) == len(s) and np.allclose(s3['mc'], s['mc'])
        only_all = D.add_run_sum(t)[lambda x: x['run'] == 'all']        # a table with only the sum stays as it is
        assert len(D.add_run_sum(only_all)) == len(only_all)
        assert len(s2) == len(s) == len(D.summarize(t)) and 'nbins_D_CMS_p' in s2 and 'low_stat' in s2
        meta = json.load(open(base + '.json'))
        assert meta['merge_rule'].startswith('MERGE-20') and meta['rederived']
    # the grid mode with no entries writes empty tables and stops
    assert D.grid_summary(D.GridAccumulator().table()).empty


def test_truth_parents():
    df = pd.DataFrame({'D_genMotherPDG': [511, -521, 413, -413, 10413, 415, 20433, 30443, 0, 211, np.nan],
                       'D_genGMPDG': [300553, 300553, -511, 10423, 511, 521, 521, 300553, 0, 3, np.nan]})
    assert list(D.d_parent(df)) == ['B', 'B', 'D*+<-B', 'D*+<-other', 'D**', 'D**', 'Ds**', 'psi(3770)', 'none',
                                    'other', 'none']
    f = pd.concat([df.iloc[:4]] * 1, ignore_index=True)
    f['sample'] = ['bkg_combinatorial|B', 'bkg_fakeD|qq', r'$D\ell\nu$', 'bkg_continuum']
    assert list(D.truth_labels(f)) == ['comb+hadB|B', 'fakeD|qq', 'sig+norm|D*+<-B', 'continuum|D*+<-other']


def test_truth_pipeline_and_pdf():
    import json
    rng = np.random.default_rng(9)
    util = _fake_util(rng)
    frames = {}
    for k, n in (('data', 600), ('mc', 2400)):
        f = _with_inputs(_events(rng, n, k == 'data'), rng)
        f['D_genMotherPDG'] = rng.choice([511, 413, 10413, 0, 211], len(f))
        f['D_genGMPDG'] = np.where(f['D_genMotherPDG'] == 413, rng.choice([511, 10423], len(f)), 300553)
        f['B0_nROE_Tracks_my_mask'] = rng.poisson(6, len(f))
        frames[k] = f
    bio = importlib.import_module('bbbar_io')
    old = bio._load
    bio._load = lambda paths, tree, u, up: frames[paths[0]].copy()
    try:
        acc = D.MultiAccumulator(hist=D.TruthAccumulator(variables={v: D.VARIABLES[v] for v in D.TRUTH_VARS}),
                                 grid=D.GridAccumulator(grids=D.TRUTH_GRIDS), parents=D.ParentCounter())
        veto = {}
        for run in ('run1', 'run2'):
            for chg, tree in (('CC', 'B0_e'), ('WC', 'B0_wc_e')):
                D.process_file('data', tree, run, 'e', chg, True, acc, util, None, veto, truth=True)
                D.process_file('mc', tree, run, 'e', chg, False, acc, util, None, veto, truth=True)
    finally:
        bio._load = old
    t = acc.accs['hist'].table()
    assert set(t['level']) == {'nocut', 'comb'} and set(t['variable']) == set(D.TRUTH_VARS)
    labs = set(t['sample']) - {'data'}
    assert {'comb+hadB|B', 'comb+hadB|D*+<-B', 'comb+hadB|D**', 'sig+norm|B'} <= labs
    assert not any(l.startswith('fakeD|') and l.count('|') > 1 for l in labs)
    # the truth split keeps every MC entry: same MC total as the plain groups
    tg = acc.accs['grid'].table()
    a = t[(t.variable == 'D_CMS_p') & (t.interval == 'win') & (t['sample'] != 'data')].sumw.sum()
    b = tg[(tg.interval == 'win') & (tg['sample'] != 'data')].sumw.sum()
    assert abs(a - b) < 1e-9
    sh = D.truth_shares(t)
    cb = sh[[f'cb_{p}' for p in D.D_PARENTS]].sum(axis=1)
    assert np.allclose(cb[sh['cb_frac'] > 0], 1.0)
    par = acc.accs['parents'].table()
    assert np.allclose(par.groupby(['run', 'channel', 'charge', 'level', 'pD_range'])['share'].sum(), 1.0)
    assert set(par['run']) == {'run1', 'run2', 'all'}
    sg = D.grid_summary(tg)
    assert set(sg['grid']) == {'pD_x_nROE'} and {'R_cb', 'R_trueD'} <= set(sg.columns)
    from pypdf import PdfReader
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'truth.pdf')
        D.make_pdf_truth(t, sh, sg, path, dict(date='2026-12-07', lgb_comb=D.LGB_COMB))
        pages = PdfReader(path).pages
        assert len(pages) == 1 + 2 * 2 + 2 * 2                 # text, (CC, WC) x level, 2 heat pages per level
        assert all((round(float(p.mediabox.width)), round(float(p.mediabox.height))) == (612, 792) for p in pages)
        base = os.path.join(tmp, 'bbbar_diagnostics_X_truth')
        t.to_csv(base + '.csv', index=False)
        tg.to_csv(base + '_grid.csv', index=False)
        with open(base + '.json', 'w') as fh:
            json.dump(dict(mode='truth', date='2026-12-07', lgb_comb=D.LGB_COMB), fh)
        sh2, sg2 = D.rederive(base + '.csv', no_plots=True)
        assert len(sh2) == len(sh) and len(sg2) == len(sg)


# ancestor-B daughter lists of the D side (slots 0-6, -1 empty): (b_abs, list, expected group, expected mult class)
_B_LISTS = [
    (511, [-411, 211], 'meas. hadronic', 'had 2-body'),                       # B0 -> D- pi+
    (511, [-411, -11, 12, 22], 'SL r_SL', 'SL'),                              # B0 -> D- e+ nu (+ PHOTOS photon)
    (511, [-411, 211, 211, -211, 111, 111, 211], 'N1 PYTHIA', 'had 7+ (list full)'),
    (521, [-411, 211, 211, 111], None, 'had 4-body'),                         # B+ -> D- pi+ pi+ pi0
    (0, [], 'no B', 'no B'),
]


def _with_b_lists(f, rng):
    k = rng.integers(0, len(_B_LISTS), len(f))
    for b in (511, 521):
        for i in range(7):
            f[f'D_{b}_{i}_daughterPDG'] = -1
    for j, (b, lst, _, _) in enumerate(_B_LISTS):
        m = k == j
        for i, x in enumerate(lst):
            f.loc[m, f'D_{b}_{i}_daughterPDG'] = x
    f['B0_nROE_Tracks_my_mask'] = rng.poisson(6, len(f))
    return f, k


def test_mode_labels():
    rng = np.random.default_rng(3)
    f = pd.DataFrame(index=range(len(_B_LISTS) + 2))
    f, _ = _with_b_lists(f, rng)
    for b in (511, 521):
        for i in range(7):
            f[f'D_{b}_{i}_daughterPDG'] = -1
    for j, (b, lst, _, _) in enumerate(_B_LISTS):
        for i, x in enumerate(lst):
            f.loc[j, f'D_{b}_{i}_daughterPDG'] = x
    f.loc[len(_B_LISTS), 'D_511_0_daughterPDG'] = np.nan          # NaN slot: treated as empty
    f['sample'] = ['bkg_combinatorial|B'] * len(_B_LISTS) + ['bkg_hadronicB_secondaryL|B', 'bkg_fakeD|qq']
    mode, mult, key = D.mode_labels(f)
    n = len(_B_LISTS)
    for j, (_, _, g, m) in enumerate(_B_LISTS):
        assert mult[j] == f'comb+hadB|{m}', (j, mult[j])
        if g is not None:
            assert mode[j] == f'comb+hadB|{g}', (j, mode[j])
        assert mode[j].split('|')[1] in D.MODE_GROUPS and mult[j].split('|')[1] in D.MULT_CLASSES
    assert key[0] == 'pi+ D-' and key[1] == 'e+ nu_e D-' and key[2].endswith(' ...') and key[4] == '(no B)'
    assert mode[n] == 'comb+hadB|no B' and key[n] == '(no B)'
    assert mode[n + 1] == mult[n + 1] == 'fakeD|qq' and key[n + 1] == ''
    assert set(D.MODE_GROUP_MAP.values()) == set(D.MODE_GROUPS)


def test_modes_pipeline_and_pdf():
    import json
    rng = np.random.default_rng(11)
    util = _fake_util(rng)
    frames = {}
    for k, n in (('data', 600), ('mc', 2400)):
        f = _with_inputs(_events(rng, n, k == 'data'), rng)
        frames[k], _ = _with_b_lists(f, rng)
    bio = importlib.import_module('bbbar_io')
    old = bio._load
    bio._load = lambda paths, tree, u, up: frames[paths[0]].copy()
    try:
        hv = {v: D.VARIABLES[v] for v in D.TRUTH_VARS}
        acc = D.MultiAccumulator(hist=D.TruthAccumulator(col='mode_sample', variables=hv),
                                 mult=D.TruthAccumulator(col='mult_sample', variables=hv), cells=D.ModeCounter())
        veto = {}
        for run in ('run1', 'run2'):
            for chg, tree in (('CC', 'B0_e'), ('WC', 'B0_wc_e')):
                D.process_file('data', tree, run, 'e', chg, True, acc, util, None, veto, modes=True)
                D.process_file('mc', tree, run, 'e', chg, False, acc, util, None, veto, modes=True)
    finally:
        bio._load = old
    tm, tu, tc = acc.accs['hist'].table(), acc.accs['mult'].table(), acc.accs['cells'].table()
    assert set(tm['level']) == {'nocut', 'comb'}
    assert {'comb+hadB|meas. hadronic', 'comb+hadB|SL r_SL', 'comb+hadB|no B'} <= set(tm['sample'])
    assert {'comb+hadB|SL', 'comb+hadB|had 2-body', 'comb+hadB|had 7+ (list full)'} <= set(tu['sample'])
    # both splits keep every MC entry
    sel = lambda q: q[(q.variable == 'D_CMS_p') & (q.interval == 'win') & (q['sample'] != 'data')]
    assert abs(sel(tm).sumw.sum() - sel(tu).sumw.sum()) < 1e-9
    cbw = sel(tm)[sel(tm)['sample'].str.startswith('comb+hadB|')]
    assert abs(cbw.sumw.sum() - tc.mc.sum()) < 1e-9                # cells: comb+hadB, window, all runs (+ 'all')
    assert set(tc['run']) == {'run1', 'run2', 'all'}
    shm = D.truth_shares(tm, 'D_CMS_p', D.MODE_GROUPS)
    assert np.allclose(shm[[f'cb_{g}' for g in D.MODE_GROUPS]].sum(axis=1)[shm['cb_frac'] > 0], 1.0)
    cells = D.mode_cells(tc)
    grp = cells[cells['mode'] == '<group>']
    assert np.allclose(grp.groupby(['run', 'channel', 'charge', 'level', 'pD_range', 'nroe_range'])['share'].sum(), 1)
    ref = grp[(grp.pD_range == '1.2-3') & (grp.nroe_range == 'all')]
    assert np.allclose(ref['enrichment'], 1.0)
    assert (cells[cells['mode'] != '<group>'].groupby(['run', 'channel', 'charge', 'level', 'pD_range',
                                                       'nroe_range']).size() <= D.MODE_TOP).all()
    assert any('pi+ D-' in l for l in D.mode_lines(cells, 'comb'))
    from pypdf import PdfReader
    with tempfile.TemporaryDirectory() as tmp:
        base = os.path.join(tmp, 'bbbar_diagnostics_X_modes')
        D._save_table(D.join_mode_tables(tm, tu), base + '.csv')
        cells.to_csv(base + '_cells.csv', index=False)
        tm2, tu2 = D.split_mode_table(pd.read_csv(base + '.csv'))
        for a_, b_ in ((tm, tm2), (tu, tu2)):                          # round trip, the run sum recomputed
            a_, b_ = D.add_run_sum(a_), D.add_run_sum(b_)
            k = ['run', 'channel', 'charge', 'level', 'interval', 'variable', 'sample', 'bin']
            m_ = a_.merge(b_, on=k, suffixes=('', '_2'))
            assert len(m_) == len(a_) == len(b_) and np.allclose(m_['sumw'], m_['sumw_2'])
        with open(base + '.json', 'w') as fh:
            json.dump(dict(mode='modes', date='2026-12-07', lgb_comb=D.LGB_COMB), fh)
        old_root = D.ROOT
        D.ROOT = tmp
        try:
            shm2, shu2, cells2 = D.rederive(base + '.csv', no_plots=False)
            assert not os.path.exists(base + '_summary.csv')             # derived tables only with summaries=True
            D.rederive(base + '.csv', no_plots=True, summaries=True)
            assert os.path.exists(base + '_summary.csv') and os.path.exists(base + '_mult_summary.csv')
        finally:
            D.ROOT = old_root
        assert len(cells2) == len(cells)
        pdfp = os.path.join(tmp, 'Notebooks', 'Plotting', 'plots', 'bbbar_diagnostics', 'bbbar_diagnostics_X_modes.pdf')
        pages = PdfReader(pdfp).pages
        assert len(pages) >= 1 + 2 * 2                                  # text, (CC, WC) x level
        assert all((round(float(p.mediabox.width)), round(float(p.mediabox.height))) == (612, 792) for p in pages)


def test_cands_selection_and_means():
    df = _frame([
        _cand(1, 1.0, COMB), _cand(1, 2.0, TIGHT, dcms=2.95),         # SR event: out of nocut, comb keeps 1 candidate
        _cand(2, 3.0, COMB, dm=1.80), _cand(2, 0.5, QQ), _cand(2, 0.7, COMB),   # 3 candidates, 2 of them comb
        _cand(4, 1.0, QQ),
    ])
    sel, keep = D.select_levels_cands(df)
    assert set(sel) == {'nocut', 'nocut/all', 'comb', 'comb/all'}
    assert sorted(sel['nocut/all']['__event__']) == [2, 2, 2, 4]
    assert list(sel['nocut/all']['n_cand']) == [3, 3, 3, 1]
    n = sel['nocut'].set_index('__event__')
    assert n.loc[2, 'B_D_ReChi2'] == 0.5 and n.loc[2, 'n_cand'] == 3 and n.loc[4, 'n_cand'] == 1
    c = sel['comb'].set_index('__event__')
    assert c.loc[1, 'n_cand'] == 1 and c.loc[2, 'n_cand'] == 2 and c.loc[2, 'B_D_ReChi2'] == 0.7
    # same BCS candidates as the plain selection
    plain, _ = D.select_levels(df)
    for lv in ('nocut', 'comb'):
        assert sorted(plain[lv]['B_D_ReChi2']) == sorted(sel[lv]['B_D_ReChi2'])
    # mean candidates per event: data 1, 3 -> 2; MC weights 0.5, 0.5 on n = 2, 4 -> 3 (N_eff 2)
    cc = D.CandCounter()
    d = sel['nocut'].assign(D_M=1.87)
    cc.add(d, ('run1', 'e', 'CC', 'nocut'))
    m = d.assign(sample='bkg_combinatorial|B', w=0.5, n_cand=[2.0, 4.0])
    cc.add(m, ('run1', 'e', 'CC', 'nocut'), weight='w', sample='mc')
    cc.add(sel['nocut/all'], ('run1', 'e', 'CC', 'nocut/all'))           # all-candidate levels are skipped
    tc = cc.table()
    assert set(tc['level']) == {'nocut'} and set(tc['run']) == {'run1', 'all'}
    mm = D.cand_means(tc)
    r = mm[(mm.run == 'all') & (mm.variable == 'D_CMS_p') & (mm.data > 0)].iloc[0]
    assert np.isclose(r.mean_data, 2.0) and np.isclose(r.mean_mc, 3.0) and np.isclose(r.mean_ratio, 2 / 3)
    assert np.isclose(r.mean_data_err, 1 / np.sqrt(2)) and np.isclose(r.mean_mc_err, 1 / np.sqrt(2))
    assert np.isclose(r['mean_mc_comb+hadB'], 3.0) and r.low_stat


def test_cands_pipeline_and_pdf():
    import json
    rng = np.random.default_rng(13)
    util = _fake_util(rng)
    frames = {}
    for k, n in (('data', 600), ('mc', 2400)):
        f = _with_inputs(_events(rng, n, k == 'data'), rng)
        f['B0_nROE_Tracks_my_mask'] = rng.poisson(6, len(f))
        frames[k] = f
    bio = importlib.import_module('bbbar_io')
    old = bio._load
    bio._load = lambda paths, tree, u, up: frames[paths[0]].copy()
    try:
        acc = D.MultiAccumulator(hist=D.Accumulator(variables={v: D.VARIABLES[v] for v in D.CAND_VARS},
                                                    relabel=D.input_group), counts=D.CandCounter())
        veto = {}
        for run in ('run1', 'run2'):
            for chg, tree in (('CC', 'B0_e'), ('WC', 'B0_wc_e')):
                D.process_file('data', tree, run, 'e', chg, True, acc, util, None, veto, cands=True)
                D.process_file('mc', tree, run, 'e', chg, False, acc, util, None, veto, cands=True)
    finally:
        bio._load = old
    t, tc = acc.accs['hist'].table(), acc.accs['counts'].table()
    assert set(t['level']) == {'nocut', 'nocut/all', 'comb', 'comb/all'}
    assert set(tc['level']) == {'nocut', 'comb'}
    # every event has one BCS candidate: the BCS histogram of n_cand counts events, sum n_cand x events = candidates
    for lv in ('nocut', 'comb'):
        q = t[(t.run == 'all') & (t['sample'] == 'data') & (t.variable == 'n_cand')]
        ev = q[q.level == lv].groupby('bin').sumw.sum()
        ncand = (ev * (ev.index + 1)).sum()
        allc = t[(t.run == 'all') & (t['sample'] == 'data') & (t.variable == 'D_CMS_p') & (t.level == lv + '/all')]
        assert np.isclose(ncand, allc.sumw.sum())
    rat = D.cand_ratios(t, 'D_CMS_p')
    assert not rat.empty and set(rat['level']) == {'nocut', 'comb'}
    g = rat[(rat.run == 'all') & (rat.interval == 'win')].groupby(['charge', 'level'])
    assert all(np.isclose(h.data_bcs.sum(), t[(t.run == 'all') & (t['sample'] == 'data') & (t.variable == 'D_CMS_p') &
                                             (t.level == lv) & (t.charge == chg) & (t.interval == 'win')].sumw.sum())
               for (chg, lv), h in g)
    means = D.cand_means(tc)
    assert (means['mean_data'].dropna() >= 1).all() and (means['mean_mc'].dropna() >= 1).all()
    from pypdf import PdfReader
    with tempfile.TemporaryDirectory() as tmp:
        base = os.path.join(tmp, 'bbbar_diagnostics_X_cands')
        D._save_table(t, base + '.csv')
        D._save_table(tc, base + '_counts.csv')
        with open(base + '.json', 'w') as fh:
            json.dump(dict(mode='cands', date='2026-12-07', lgb_comb=D.LGB_COMB), fh)
        old_root = D.ROOT
        D.ROOT = tmp
        try:
            rat2, means2 = D.rederive(base + '.csv', no_plots=False, summaries=True)
        finally:
            D.ROOT = old_root
        assert len(rat2) == len(D.pd.concat([D.cand_ratios(t, v) for v in ('D_CMS_p', 'B0_nROE_Tracks_my_mask')]))
        assert len(means2) == len(means) and os.path.exists(base + '_ratios.csv') and os.path.exists(base + '_means.csv')
        pages = PdfReader(os.path.join(tmp, 'Notebooks', 'Plotting', 'plots', 'bbbar_diagnostics',
                                       'bbbar_diagnostics_X_cands.pdf')).pages
        assert len(pages) == 1 + 2 * 2                                  # text, (CC, WC) x level
        assert all((round(float(p.mediabox.width)), round(float(p.mediabox.height))) == (612, 792) for p in pages)


OFFLINE = '(5<B0_roeMbc_my_mask) & (-4<B0_roeDeltae_my_mask) & (B0_roeDeltae_my_mask<1) & (B0_dr<0.1) & (ell_p<4)'


def test_cut_terms_and_iter_chunks():
    terms = D.cut_terms(OFFLINE)
    assert [n for n, _ in terms] == ['t0_roeMbc', 't1_roeDeltae', 't2_roeDeltae', 't3_dr', 't4_ell_p']
    assert terms[0][1] == '5<B0_roeMbc_my_mask' and terms[4][1] == 'ell_p<4'
    assert D.cut_variables(OFFLINE) == ['B0_dr', 'B0_roeDeltae_my_mask', 'B0_roeMbc_my_mask', 'ell_p']
    # chunks of whole events: an event split by the reader is put back together
    ev = [1, 1, 2, 2, 2, 3, 4, 4]
    full = pd.DataFrame({'__experiment__': 26, '__run__': 1, '__event__': ev, '__production__': 1, 'x': range(8)})

    class FakeUproot:
        @staticmethod
        def iterate(files, library, step_size, filter_name):
            assert filter_name('ell_p') and filter_name('__event__') and not filter_name('nonsense')
            for a in range(0, len(full), step_size):
                yield full.iloc[a:a + step_size]
    util = types.SimpleNamespace(all_relevant_variables=['x', 'ell_p'], offline_cut=OFFLINE)
    for step in (1, 2, 3, 4, 8):
        chunks = list(D._iter_nocut('f', 't', util, FakeUproot, step=step))
        assert sum(len(c) for c in chunks) == len(full)
        seen = [set(c['__event__']) for c in chunks]
        assert all(not (a & b) for i, a in enumerate(seen) for b in seen[i + 1:]), (step, seen)


def test_cutflow_selection_and_eff():
    df = _frame([
        _cand(1, 1.0, COMB, B0_roeMbc_my_mask=5.2, B0_roeDeltae_my_mask=0.0, B0_dr=0.01),     # passes everything
        _cand(1, 0.5, COMB, B0_roeMbc_my_mask=4.5, B0_roeDeltae_my_mask=0.0, B0_dr=0.01),     # fails roeMbc, lower chi2
        _cand(2, 1.0, COMB, B0_roeMbc_my_mask=5.2, B0_roeDeltae_my_mask=0.0, B0_dr=0.5),      # fails dr
        _cand(3, 1.0, TIGHT, dcms=2.95, B0_roeMbc_my_mask=4.0, B0_roeDeltae_my_mask=0.0, B0_dr=0.01),  # SR-like, fails
        _cand(3, 2.0, QQ, B0_roeMbc_my_mask=5.2, B0_roeDeltae_my_mask=0.0, B0_dr=0.01),
    ])
    terms = D.cut_terms(OFFLINE)
    sel, keep = D.select_levels_cutflow(df, terms)
    # event 3 is vetoed although its tight candidate fails the offline cut (stricter blinding)
    assert list(keep) == [True, True, True, False, False]
    assert sorted(sel['nocut/none']['__event__']) == [1, 2]
    assert sel['nocut/none'].set_index('__event__').loc[1, 'B_D_ReChi2'] == 0.5     # BCS before the cut
    assert list(sel['nocut/full']['__event__']) == [1] and sel['nocut/full']['B_D_ReChi2'].iloc[0] == 1.0
    assert sorted(sel['nocut/nm1_t3_dr']['__event__']) == [1, 2]
    assert list(sel['nocut/nm1_t0_roeMbc']['__event__']) == [1]
    assert sel['nocut/nm1_t0_roeMbc']['B_D_ReChi2'].iloc[0] == 0.5
    assert set(sel) >= {'comb/none', 'comb/full', 'nocut/none|pD0-0.6', 'nocut/none|pD0.6-1.2', 'nocut/none|pD1.2-3'}
    assert not any('cum' in k for k in sel)
    # efficiency errors: data binomial, MC with weights
    e, s = D._eff_err(np.array([3.0]), np.array([4.0]), np.array([3.0]), np.array([4.0]))
    assert np.isclose(e[0], 0.75) and np.isclose(s[0], np.sqrt(0.75 * 0.25 / 4))


def test_cutflow_pipeline_and_pdf():
    import json
    rng = np.random.default_rng(17)
    util = _fake_util(rng)
    util.offline_cut = OFFLINE
    frames = {}
    for k, n in (('data', 800), ('mc', 3200)):
        f = _with_inputs(_events(rng, n, k == 'data'), rng)
        f['B0_nROE_Tracks_my_mask'] = rng.poisson(6, len(f))
        f['B0_roeMbc_my_mask'] = rng.normal(5.15 if k == 'mc' else 5.1, 0.15, len(f))
        f['B0_roeDeltae_my_mask'] = rng.normal(-0.5, 1.0, len(f))
        f['B0_dr'] = np.abs(rng.normal(0, 0.05, len(f)))
        frames[k] = f
    old = D._iter_nocut
    D._iter_nocut = lambda path, tree, u, up, step=None: iter([frames[path].iloc[:len(frames[path]) // 2],
                                                               frames[path].iloc[len(frames[path]) // 2:]])
    try:
        acc = D.CutflowAccumulator()
        veto = {}
        for run in ('run1', 'run2'):
            for chg, tree in (('CC', 'B0_e'), ('WC', 'B0_wc_e')):
                D.process_file_cutflow('data', tree, run, 'e', chg, True, acc, util, None, veto)
                D.process_file_cutflow('mc', tree, run, 'e', chg, False, acc, util, None, veto)
    finally:
        D._iter_nocut = old
    t = acc.table()
    lv = set(t['level'])
    assert {'nocut/none', 'nocut/full', 'comb/none', 'comb/full', 'nocut/nm1_t3_dr'} <= lv
    # cut variables only where needed
    cv = set(D.CUTFLOW_VARS)
    assert set(t[t.level == 'nocut/full']['variable']) == set(D.CUTFLOW_HIST_VARS)
    assert set(t[t.level == 'nocut/none|pD0-0.6']['variable']) == cv
    assert set(t[t.level == 'nocut/none']['variable']) == cv | set(D.CUTFLOW_HIST_VARS)
    eff = D.cutflow_eff(t)
    assert set(eff['term']) == {n for n, _ in D.cut_terms(OFFLINE)} and set(eff['base']) == {'nocut', 'comb'}
    # per event full is a subset of nm1: the efficiency summed over bins is <= 1 (per bin the BCS may move a candidate)
    tot = eff.assign(nd=eff.eff_data * eff.data_nm1, nm=eff.eff_mc * eff.mc_nm1).groupby(
        ['run', 'channel', 'charge', 'base', 'term'])[['nd', 'data_nm1', 'nm', 'mc_nm1']].sum()   # BCS may also move
    # between the D_M intervals: only the sum over both is a subset
    assert (tot.nd <= tot.data_nm1 + 1e-9).all() and (tot.nm <= tot.mc_nm1 + 1e-9).all()
    assert (eff.eff_data.dropna() >= 0).all()
    # the roeMbc term is the one that differs between data and MC here (data has a lower roeMbc)
    w = eff[(eff.run == 'all') & (eff.interval == 'win') & (eff.base == 'nocut')]
    r = w.groupby('term').apply(lambda h: (h.eff_data * h.data_nm1).sum() / (h.eff_mc * h.mc_nm1).sum() *
                                h.mc_nm1.sum() / h.data_nm1.sum())
    assert r['t0_roeMbc'] < 0.95 and abs(r['t4_ell_p'] - 1) < 0.05
    from pypdf import PdfReader
    with tempfile.TemporaryDirectory() as tmp:
        base = os.path.join(tmp, 'bbbar_diagnostics_X_cutflow')
        D._save_table(t, base + '.csv')
        with open(base + '.json', 'w') as fh:
            json.dump(dict(mode='cutflow', date='2026-12-07', lgb_comb=D.LGB_COMB, offline_cut=OFFLINE), fh)
        old_root = D.ROOT
        D.ROOT = tmp
        try:
            (eff2,) = D.rederive(base + '.csv', no_plots=False, summaries=True)
        finally:
            D.ROOT = old_root
        assert os.path.exists(base + '_eff.csv') and len(eff2) >= len(eff)
        pages = PdfReader(os.path.join(tmp, 'Notebooks', 'Plotting', 'plots', 'bbbar_diagnostics',
                                       'bbbar_diagnostics_X_cutflow.pdf')).pages
        assert len(pages) == 1 + 2 * 2 * 2                              # text, (base x charge) x (flow, variables)
        assert all((round(float(p.mediabox.width)), round(float(p.mediabox.height))) == (612, 792) for p in pages)


def _track_frame(rng, n):
    pd_ = rng.uniform(0, 2.0, n)
    f = pd.DataFrame({'D_CMS_p': pd_, 'D_M': 1.87,
                      'K_p': 0.3 + 0.8 * pd_ + rng.uniform(0, 0.6, n), 'pi1_p': 0.1 + 0.4 * pd_ + rng.uniform(0, 0.5, n),
                      'pi2_p': 0.1 + 0.5 * pd_ + rng.uniform(0, 0.5, n), 'K_cosTheta': rng.uniform(-1, 1, n),
                      'pi1_cosTheta': rng.uniform(-1, 1, n), 'pi2_cosTheta': rng.uniform(-1, 1, n),
                      'D_vtxReChi2': rng.exponential(2, n)})
    return D.track_columns(f)


def test_track_columns_and_reweighting():
    f = D.track_columns(pd.DataFrame({'pi1_p': [0.2, 0.9], 'pi2_p': [0.5, 0.3], 'pi1_cosTheta': [0.1, 0.2],
                                      'pi2_cosTheta': [-0.1, -0.2]}))
    assert list(f.pi_slow_p) == [0.2, 0.3] and list(f.pi_fast_p) == [0.5, 0.9]
    assert list(f.pi_slow_cosTheta) == [0.1, -0.2]
    rng = np.random.default_rng(31)
    mc = _track_frame(rng, 200000)
    r = 0.3 + 0.5 * np.minimum(mc.D_CMS_p.to_numpy(), 1.4)              # data/MC falls at low p*_D only
    data = mc[rng.uniform(size=len(mc)) < r]
    mc = mc.assign(sample='x', w=1.0)
    for planted in (False, True):
        d = data
        if planted:                                                     # a slow-pion loss in data, p*_D < 0.3
            drop = (d.pi_slow_p < 0.2) & (d.D_CMS_p < 0.3) & (rng.uniform(size=len(d)) < 0.5)
            d = d[~drop]
        acc = D.GridAccumulator(grids=D.TRACK_GRIDS, intervals=D.TRACK_INTERVALS, relabel=lambda x: 'mc')
        for run in ('run1', 'run2'):
            acc.add(d, (run, 'e', 'WC', 'comb'))
            acc.add(mc, (run, 'e', 'WC', 'comb'), weight='w', sample='mc')
        rw = D.tracks_reweighted(acc.table())
        a = rw[(rw.run == 'all') & ~rw.low_stat]
        assert set(a.variable) == set(D.TRACK_VARS) and set(zip(a.pd_lo, a.pd_hi)) == set(D.TRACK_PD_SLICES)
        k = a[(a.variable == 'K_p') & (a.pd_lo == 0.0)]
        pull = (k.ratio - 1) / k.ratio_err
        assert abs(pull.mean()) < 1 and (k.slice_ratio_raw < 0.5).all()  # flat at 1 although the raw ratio is ~0.4
        assert (k.ratio_raw < 0.6).all()
        s = a[(a.variable == 'pi_slow_p') & (a.pd_lo == 0.0)].sort_values('lo')
        if planted:
            assert s.ratio.iloc[0] < 0.85 and s.slope.iloc[0] > 0           # the dip shows near the cut
        else:
            assert abs(s.ratio.iloc[0] - 1) < 3 * s.ratio_err.iloc[0]
    lines = D.track_lines(rw)
    assert any('pi_slow_p' in x for x in lines)


def test_tracks_pipeline_and_pdf():
    import json
    rng = np.random.default_rng(37)
    util = _fake_util(rng)
    frames = {}
    for k, n in (('data', 600), ('mc', 2400)):
        f = _events(rng, n, k == 'data')
        f['D_M'] = 1.87
        f['K_p'] = rng.uniform(0.3, 2.0, len(f))
        for c in ('pi1_p', 'pi2_p'):
            f[c] = rng.uniform(0.1, 1.5, len(f))
        for c in ('K_cosTheta', 'pi1_cosTheta', 'pi2_cosTheta'):
            f[c] = rng.uniform(-1, 1, len(f))
        f['D_vtxReChi2'] = rng.exponential(2, len(f))
        frames[k] = f
    bio = importlib.import_module('bbbar_io')
    old = bio._load
    bio._load = lambda paths, tree, u, up: frames[paths[0]].copy()
    try:
        acc, veto = D.GridAccumulator(grids=D.TRACK_GRIDS, intervals=D.TRACK_INTERVALS, relabel=lambda x: 'mc'), {}
        for run in ('run1', 'run2'):
            for chg, tree in (('CC', 'B0_e'), ('WC', 'B0_wc_e')):
                D.process_file('data', tree, run, 'e', chg, True, acc, util, None, veto, tracks=True)
                D.process_file('mc', tree, run, 'e', chg, False, acc, util, None, veto, tracks=True)
    finally:
        bio._load = old
    t = acc.table()
    assert set(t['level']) == {'nocut', 'comb'} and set(t['grid']) == set(D.TRACK_GRIDS)
    assert set(t['sample']) == {'data', 'mc'} and set(t['interval']) == {'win'}
    # every selected MC candidate counted once per grid with weight 0.25
    sel, _ = D.select_levels(frames['mc'])
    n = len(sel['comb'].query(D.D_INTERVALS[0][1]))
    g = t[(t.grid == 'pD_x_K_p') & (t.run == 'run1') & (t.level == 'comb') & (t.charge == 'WC') & (t['sample'] == 'mc')]
    assert abs(g.sumw.sum() - 0.25 * n) < 1e-9
    from pypdf import PdfReader
    with tempfile.TemporaryDirectory() as tmp:
        base = os.path.join(tmp, 'bbbar_diagnostics_X_tracks')
        D._save_table(t, base + '.csv')
        with open(base + '.json', 'w') as fh:
            json.dump(dict(mode='tracks', date='2026-12-08', lgb_comb=D.LGB_COMB), fh)
        old_root = D.ROOT
        D.ROOT = tmp
        try:
            (rw,) = D.rederive(base + '.csv', no_plots=False, summaries=True)
        finally:
            D.ROOT = old_root
        assert os.path.exists(base + '_summary.csv') and not rw.empty
        pages = PdfReader(os.path.join(tmp, 'Notebooks', 'Plotting', 'plots', 'bbbar_diagnostics',
                                       'bbbar_diagnostics_X_tracks.pdf')).pages
        assert len(pages) >= 1 + 2 * 2                                  # text, level x charge (e only)
        assert all((round(float(p.mediabox.width)), round(float(p.mediabox.height))) == (612, 792) for p in pages)


def _old_per_level(sel, run, ch, charge, acc, util):
    """The per-level PID / labels of _process_frame before 2026-12-08 (reference)."""
    for lv, d in sel.items():
        if d.empty:
            continue
        d = util.apply_pid_corrections(df=d.copy(), run=run, channel=ch, corr_col_name=D.PID_COL, n_variations=1)
        d[D.W_COL] = d[D.PID_COL].to_numpy(dtype=float) * D.MC_SCALE
        acc.add(D.sample_labels(util.classify_mc_dict(d, ch, template=False)), (run, ch, charge, lv),
                weight=D.W_COL, sample='mc')


def test_mc_labels_once_per_chunk_equals_per_level():
    rng = np.random.default_rng(23)
    util = _fake_util(rng)
    util.offline_cut = OFFLINE

    def pid(df, run, channel, corr_col_name, n_variations):          # a weight that differs between candidates
        util.calls.append(n_variations)
        df[corr_col_name] = 1.0 + 0.1 * df['truth'].to_numpy() + 0.01 * df[D.BCS_COL].to_numpy()
        return df
    util.apply_pid_corrections = pid
    f = _with_inputs(_events(rng, 1500, False), rng)
    f['B0_nROE_Tracks_my_mask'] = rng.poisson(6, len(f))
    f['B0_roeMbc_my_mask'] = rng.normal(5.15, 0.15, len(f))
    f['B0_roeDeltae_my_mask'] = rng.normal(-0.5, 1.0, len(f))
    f['B0_dr'] = np.abs(rng.normal(0, 0.05, len(f)))
    for mode, make in (('cutflow', D.CutflowAccumulator),
                       ('cands', lambda: D.Accumulator(variables={v: D.VARIABLES[v] for v in D.CAND_VARS},
                                                       relabel=D.input_group))):
        new, ref = make(), make()
        util.calls.clear()
        D._process_frame(f.copy(), 'run1', 'e', 'WC', False, new, util, {}, **{mode: True})
        assert len(util.calls) == 1                                     # one PID call per frame of candidates
        df = f.copy().reset_index(drop=True)
        if mode == 'cutflow':
            sel, _ = D.select_levels_cutflow(df, D.cut_terms(OFFLINE), util.lgb_tight, util.lgb_comb)
        else:
            sel, _ = D.select_levels_cands(df, util.lgb_tight, util.lgb_comb)
        _old_per_level(sel, 'run1', 'e', 'WC', ref, util)
        a, b = new.table(), ref.table()
        k = [c for c in a.columns if c not in ('sumw', 'sumw2')]
        m = a.merge(b, on=k, how='outer', suffixes=('', '_ref'), indicator=True)
        assert (m['_merge'] == 'both').all() and len(m) == len(a) == len(b) and len(a) > 0
        assert np.allclose(m.sumw, m.sumw_ref, rtol=1e-12, atol=0) and np.allclose(m.sumw2, m.sumw2_ref, rtol=1e-12)


def test_constants_match_utilities():
    """The fallback cut strings equal those of utilities.py (read as text: importing it needs the analysis env)."""
    txt = open(os.path.join(ROOT, 'scripts', 'tools', 'utilities.py')).read()
    assert f"lgb_tight = '{D.LGB_TIGHT}'" in txt and f"lgb_comb = '{D.LGB_COMB}'" in txt


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for f in tests:
        f()
        print('ok', f.__name__)
    print(f'{len(tests)} tests passed')
