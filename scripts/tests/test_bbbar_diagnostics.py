"""Tests of the B3 diagnostics script (scripts/6_BBbkg_diagnostics.py; decision B3-diag, docs/DECISIONS_LOG.md):
selection levels and BCS, the blinding veto (SR-blind), lepton origin, histograms, slope and shape estimators,
the per-file pipeline with a stand-in for utilities, and the US Letter PDF. No ntuples are read (Belle II rule).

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
    assert np.isfinite(s['slope_B0_recMissM2']).all()
    from pypdf import PdfReader
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'x', 'diag.pdf')
        D.make_pdf(t, s, path, dict(date='2026-12-06', lgb_comb=D.LGB_COMB, lgb_tight=D.LGB_TIGHT))
        pages = PdfReader(path).pages
        assert len(pages) == 1 + 3 + 2 + 1
        for p in pages:
            assert (round(float(p.mediabox.width)), round(float(p.mediabox.height))) == (612, 792)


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
