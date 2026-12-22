"""Tests of the shared objective (scripts/tools/bbbar_fit.py) and of the M5 propagation (bbbar_toys.propagate,
eigen_nps, event_factors) on synthetic samples (step B1 model code, M5; decisions of 2026-12-02).

The synthetic samples draw B decays from the rows of the PDG table by model class (with the real c), give
each class its own distribution in the fit variables, and mix the classes differently per region, so that
the regions differ in composition and shape as the real ones do. No ntuples are read (Belle II rule: the
user runs the driver on data and MC).

Run: python3 scripts/tests/test_bbbar_fit.py   (about 3 minutes)
"""
import contextlib
import json
import os
import sys
import tempfile
import zlib

import numpy as np
import pandas as pd

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'tools'))
import bbbar_fit as bf            # noqa: E402
import bbbar_model as bm          # noqa: E402
import bbbar_toys as bt           # noqa: E402
import bbbar_io as bio            # noqa: E402



@contextlib.contextmanager
def comb_cut_setting(cut):
    """The committed settings with another control-region cut (None = utilities.lgb_comb, the cut before b7-cut)."""
    old = bio.SETTINGS_JSON
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'settings.json')
        with open(path, 'w') as f:
            json.dump(dict(bio.read_settings(), comb_cut=cut), f)
        bio.SETTINGS_JSON = path
        try:
            yield
        finally:
            bio.SETTINGS_JSON = old


_C = {}
MM2 = np.linspace(-4.0, 10.0, 11)
PDL = np.linspace(0.2, 4.0, 11)
# class pools of the synthetic B decays, and the centre of each class in (MissM2, p_D_l)
D_POOLS = {'meas': (2.0, 2.4), 'n2': (3.5, 1.8), 'n1_py_same': (4.5, 2.0), 'n1_py_other': (5.0, 1.9),
           'n2_py': (3.0, 1.6)}
L_POOLS = {'sl_rsl': (1.0, 2.8), 'meas': (3.0, 2.2), 'n1_py_same': (4.0, 2.1)}
# region mixtures (fractions of the pools); SR also has its own binning
MIX = {'CC-comb': ({'meas': .25, 'n2': .15, 'n1_py_same': .35, 'n1_py_other': .05, 'n2_py': .2},
                   {'sl_rsl': .35, 'meas': .3, 'n1_py_same': .35}),
       'WC-comb': ({'meas': .2, 'n2': .07, 'n1_py_same': .45, 'n1_py_other': .1, 'n2_py': .18},
                   {'sl_rsl': .65, 'meas': .15, 'n1_py_same': .2}),
       'SR': ({'meas': .3, 'n2': .18, 'n1_py_same': .28, 'n1_py_other': .04, 'n2_py': .2},
              {'sl_rsl': .4, 'meas': .3, 'n1_py_same': .3})}


def ctx():
    if not _C:
        mt = bm.ModelTable()
        _C['mt'] = mt
        _C['W'] = bm.ModelWeights(mt)
        _C['model'] = bt.SourceModel(None, None, mt, components_json=bt.COMMON_JSON)
    return _C


def _pool_rows(t, pool):
    cls = t['m_class'].astype(str)
    sel = (t['mother_pdg'].abs().isin([511, 521])) & (t['bf_mc'] > 0) & (t['mother_pdg'] > 0)
    if pool == 'meas':
        sel &= cls.str.startswith('meas') & (t['c'] > 0)
    elif pool == 'n2':
        sel &= cls.isin(['n2_theta_direct', 'n2_theta_rest', 'n2_ds_excl', 'n2_excl'])
    elif pool == 'sl_rsl':
        sel &= cls.isin(['sl_rsl', 'sl_tau_rsl'])
    else:
        return None                                            # PYTHIA: no table row
    return np.flatnonzero(sel.to_numpy())


def _side(rng, t, pool, n, prefix):
    rows = _pool_rows(t, pool)
    out = {}
    if rows is None:
        out[f'{prefix}_m_class'] = np.full(n, pool)
        out[f'{prefix}_m_row'] = np.full(n, -1)
        out[f'{prefix}_m_c'] = np.ones(n)
        out[f'{prefix}_n_body'] = rng.integers(3, 8, n)
        out[f'{prefix}_b_abs'] = rng.choice([511, 521], n)
    else:
        p = t['bf_mc'].to_numpy()[rows]
        r = rng.choice(rows, n, p=p / p.sum())
        out[f'{prefix}_m_class'] = t['m_class'].to_numpy()[r]
        out[f'{prefix}_m_row'] = r
        out[f'{prefix}_m_c'] = t['c'].to_numpy()[r]
        out[f'{prefix}_n_body'] = t['n_daughters'].to_numpy()[r]
        out[f'{prefix}_b_abs'] = np.abs(t['mother_pdg'].to_numpy()[r])
    # upper-vertex P/V label of the cell n2_py (b6-dplus, 2026-12-21), from its own generator so that the samples
    # stay those of before; roughly the generator shares P : V : undetermined = 0.46 : 0.33 : 0.21
    out[f'{prefix}_upv'] = (np.array(['P', 'V', ''], dtype=object)[np.random.default_rng(1000 + n).choice(
        3, n, p=[0.46, 0.33, 0.21])] if pool == bm.PV_CELL else np.full(n, '', dtype=object))
    return pd.DataFrame(out)


def synthetic(region, n_comb=12000, n_hadb=3000, seed=1):
    """{component: DataFrame} with the M1 class columns, the fit variables and a base weight w0."""
    rng = np.random.default_rng(seed + zlib.crc32(region.encode()) % 1000)   # reproducible across processes
    t = ctx()['mt'].table
    mix_d, mix_l = MIX[region]
    frames = []
    for pool, f in mix_d.items():
        k = int(n_comb * f)
        d = _side(rng, t, pool, k, 'D')
        lp = rng.choice(list(mix_l), k, p=np.array(list(mix_l.values())))
        parts = []
        for lpool in mix_l:
            sel = lp == lpool
            parts.append(_side(rng, t, lpool, int(sel.sum()), 'ell'))
        ell = pd.concat(parts, ignore_index=True)
        cm, cp = D_POOLS[pool]
        lcm = np.concatenate([np.full(int((lp == q).sum()), L_POOLS[q][0]) for q in mix_l])
        lcp = np.concatenate([np.full(int((lp == q).sum()), L_POOLS[q][1]) for q in mix_l])
        df = pd.concat([d, ell], axis=1)
        df['B0_recMissM2'] = rng.normal(0.5 * (cm + lcm), 1.5)
        df['p_D_l'] = rng.normal(0.5 * (cp + lcp), 0.5)
        frames.append(df)
    comb = pd.concat(frames, ignore_index=True)
    hd = []
    for pool, f in mix_d.items():
        k = int(n_hadb * f)
        d = _side(rng, t, pool, k, 'D')
        d['B0_recMissM2'] = rng.normal(D_POOLS[pool][0], 1.5, k)
        d['p_D_l'] = rng.normal(D_POOLS[pool][1], 0.5, k)
        hd.append(d)
    hadb = pd.concat(hd, ignore_index=True)
    other = pd.DataFrame({'B0_recMissM2': rng.uniform(-4, 10, 8000), 'p_D_l': rng.uniform(0.2, 4, 8000)})
    for df in (comb, hadb, other):
        df['w0'] = 1.0
    # reconstructed p*_D (part of p_D_l, as in the events; separate stream): the p*_D parameter pd_A (B4-code) needs it
    rng2 = np.random.default_rng(seed + 7)
    for df in (comb, hadb):
        df['D_CMS_p'] = np.clip(rng2.uniform(0.05, 0.6, len(df)) * np.clip(df['p_D_l'].to_numpy(), 0.3, 4.0), 0.0, 2.4)
    return {'bkg_combinatorial': comb, 'bkg_hadronicB_secondaryL': hadb, 'bkg_continuum': other}


def objective(regions, fitted=None, seed=1, samples=None):
    W = ctx()['W']
    terms, parts, fixed, raw = [], {}, {}, {}
    for r in regions:
        t = bf.Term(name=r, region=r, variables=('B0_recMissM2', 'p_D_l'), edges=(MM2, PDL))
        s = samples[r] if samples is not None else synthetic(r, seed=seed)
        parts[r] = bf.make_parts(t, s, 'w0')
        fixed[r], raw[r] = bf.fixed_histogram(t, s, 'w0')
        for p in parts[r]:
            np.add.at(raw[r], p.bins, 1.0)
        terms.append(t)
    return bf.Objective(terms, parts, fixed, W, raw_mc=raw, fitted=fitted)


FITTED = ['N1', 'N2', 'r_s', 'eps', 'theta', 'a', 'r_SL', 'r_bg']


def shifted_samples(samples, model, z):
    """The same candidates with every c moved by the source vector z (the truth of the M5 question)."""
    dc = model.A @ z
    out = {}
    for comp, df in samples.items():
        df = df.copy()
        for s_ in ('D', 'ell'):
            if f'{s_}_m_row' in df:
                r = df[f'{s_}_m_row'].to_numpy()
                ok = r >= 0
                c = df[f'{s_}_m_c'].to_numpy(dtype=float).copy()
                c[ok] = c[ok] + dc[r[ok]]
                df[f'{s_}_m_c'] = c
        out[comp] = df
    return out


# ------------------------------------------------------------------------------------------------
def test_derivatives():
    """d nu/d theta and d nu/d c against direct changes of the parameters and of one row's c."""
    o = objective(['CC-comb'], fitted=FITTED)
    p0 = o.theta0
    Jt = o.jac_theta(p0)['CC-comb']
    for j, n in enumerate(FITTED):
        # central difference with a 10x larger step (a comb event with two PYTHIA B decays is quadratic in eps)
        up, dn = dict(p0), dict(p0)
        up[n] += 0.01
        dn[n] -= 0.01
        d = (o.nu(up)['CC-comb'] - o.nu(dn)['CC-comb']) / 0.02
        assert np.allclose(d, Jt[:, j], rtol=5e-3, atol=1e-5 * np.abs(Jt).max()), n   # a: exp(a n), O(h^2 n^2)
    Jr = o.jac_rows(p0)['CC-comb']
    part = o.parts['CC-comb'][0]
    row = int(pd.Series(part.df['D_m_row'][part.df['D_m_row'] >= 0]).mode()[0])
    # central difference: exact also where one event has the row on both sides (weight ~ c^2)

    def shift(h):
        for p_ in o.parts['CC-comb']:
            for s_ in p_.sides:
                m = p_.df[f'{s_}_m_row'].to_numpy() == row
                p_.df.loc[m, f'{s_}_m_c'] = p_.df.loc[m, f'{s_}_m_c'] + h
        o.invalidate()                               # the frames changed in place: drop the cached arrays (S1)
    shift(0.1)
    nu1 = o.nu(p0)['CC-comb']
    shift(-0.2)
    nu2 = o.nu(p0)['CC-comb']
    shift(0.1)
    assert np.allclose((nu1 - nu2) / 0.2, Jr[:, row], rtol=1e-9, atol=1e-9)


def test_fit_recovers_truth():
    """Gauss-Newton refit: Asimov data made at shifted parameters are fitted back (priors weak against the
    data where the parameters are free)."""
    o = objective(['CC-comb', 'WC-comb'], fitted=['N1', 'eps', 'a'])
    truth = dict(o.theta0, N1=1.06, eps=0.26, a=0.05)
    data = o.nu(truth)
    fit = o.fit(data)
    assert abs(fit['N1'] - 1.06) < 0.01 and abs(fit['a'] - 0.05) < 0.01, fit
    assert o.deviance(fit, data) <= o.deviance(truth, data) + 1e-6


def test_linearization_against_full_refit():
    """M5.1: the linear refit Delta z and the SR miss agree with a full nonlinear refit for a few sources."""
    m = ctx()['model']
    s_tune = {r: synthetic(r, seed=3) for r in ('CC-comb', 'WC-comb')}
    s_sr = {'SR': synthetic('SR', seed=4)}
    tune = objective(['CC-comb', 'WC-comb'], fitted=FITTED, samples=s_tune)
    sr = objective(['SR'], fitted=FITTED, samples=s_sr)
    prop = bt.propagate([dict(channel='x', tune=tune, sr=sr)], m, use_rs_beta=False)
    st = prop['setups'][0]
    # the sources with the largest effect on the tuning data
    G = np.abs(st['Delta']).sum(axis=0)
    for k in np.argsort(-G)[:3]:
        z = np.zeros(len(m.names))
        z[k] = 1.0
        data = {}
        for r in ('CC-comb', 'WC-comb'):
            o_true = objective([r], fitted=FITTED, samples={r: shifted_samples(s_tune[r], m, z)})
            data[r] = o_true.nu()[r]
        fit = tune.fit(data)
        lin = st['Delta'] @ z
        full = np.array([fit[n] - tune.theta0[n] for n in FITTED])
        scale = np.abs(lin).max()
        assert np.abs(full - lin).max() < 0.1 * scale + 1e-6, (m.names[k], full, lin)
        # SR miss: truth - prediction
        sr_true = objective(['SR'], fitted=FITTED, samples={'SR': shifted_samples(s_sr['SR'], m, z)})
        miss_full = sr_true.nu()['SR'] - sr.nu(fit)['SR']
        D = sum(d['D'] for (tn, _), d in st['terms'].items() if tn == 'SR') @ z
        assert np.abs(miss_full - D).sum() < 0.1 * np.abs(D).sum() + 1e-6, m.names[k]
    # with the r_s - LHCb term (M5.3): a source with beta != 0, truth at theta0 + B z, through validate_refits
    prop_b = bt.propagate([dict(channel='x', tune=tune, sr=sr)], m, use_rs_beta=True)
    v = bt.validate_refits(prop_b, [dict(channel='x', tune=tune, sr=sr)], m, sources=['phi_pi_rescaling', 'pdg:S042.49'])
    assert (v['beta'] != 0).all()
    assert (v['max_dtheta_diff'] < 0.05 * v['max_dtheta_lin']).all() and (v['sr_miss_rel_diff'] < 0.05).all(), v


def test_eigen_nps_and_event_factors(tmp=None):
    """M5.4: orthonormal NPs, kept fraction, named sources out of the rotation; M5.2: the per-event factors
    summed into the SR bins reproduce the NP's template change; the JSON round trip."""
    m = ctx()['model']
    s_tune = {r: synthetic(r, seed=5) for r in ('CC-comb', 'WC-comb')}
    s_sr = {'SR': synthetic('SR', seed=6)}
    tune = objective(['CC-comb', 'WC-comb'], fitted=FITTED, samples=s_tune)
    sr = objective(['SR'], fitted=FITTED, samples=s_sr)
    prop = bt.propagate([dict(channel='x', tune=tune, sr=sr)], m)
    nps = bt.eigen_nps(prop, m)
    U = np.array([d['u'] for d in nps['c_nps']])
    assert np.allclose(U @ U.T, np.eye(len(U)), atol=1e-10)
    assert nps['kept_fraction'] >= bt.KEEP_FRACTION or len(U) == bt.MAX_NPS
    named = [m.names.index(d['source']) for d in nps['named_nps']]
    assert len(named) > 0 and np.abs(U[:, named]).max() == 0
    assert {d['source'] for d in nps['named_nps']} >= {'f00_fpm', 'D_Kpipi'}
    # JSON round trip and event factors
    path = os.path.join(ROOT, 'csv_output', '_test_m5.json')
    try:
        bt.write_np_outputs(prop, nps, m, path, path.replace('.json', '.csv'), config={'test': True})
        doc = bt.load_np_outputs(path, m)
    finally:
        for f in (path, path.replace('.json', '.csv')):
            if os.path.exists(f):
                os.remove(f)
    st = prop['setups'][0]
    t = sr.terms[0]
    for comp in bf.COMPONENT_SIDES:
        part = [p_ for p_ in sr.parts['SR'] if p_.component == comp][0]
        f = bt.event_factors(part.df, comp, 'x', doc, m, ctx()['W'])
        for npd in (doc['c_nps'][0], doc['named_nps'][0], doc['par_nps'][0]):
            h = np.zeros(t.n_bins)
            np.add.at(h, part.bins, part.base * f[f'dw_{npd["name"]}'].to_numpy())
            d = st['terms'][('SR', comp)]
            ref = d['D'] @ npd['u'] if 'u' in npd else d['Jp'] @ np.array([npd['dtheta'][n] for n in st['fitted']])
            assert np.allclose(h, ref, rtol=1e-3, atol=1e-6 * (np.abs(ref).max() + 1e-12)), (comp, npd['name'])
    y = bt.np_yields(prop, nps)
    assert set(y['component']) == set(bf.COMPONENT_SIDES) and np.isfinite(y['rel']).all()


def _with_gap(sample, frac=0.25, seed=1):
    """The synthetic sample with a fraction of the combinatorial lepton sides moved to D** gap rows (nu_nonres,
    r_bg, k_dds act there; the default synthetic samples have none) and a separate p_D_l shape."""
    rng = np.random.default_rng(seed)
    t = ctx()['mt'].table
    W = ctx()['W']
    cls = t['m_class'].astype(str).to_numpy()
    rows = np.flatnonzero(np.isin(cls, bm.GAP_CLASSES) & (W.gap_add_nonres != 0) & (t['mother_pdg'].to_numpy() > 0))
    out = dict(sample)
    df = sample['bkg_combinatorial'].copy()
    sel = np.flatnonzero(rng.uniform(size=len(df)) < frac)
    r = rng.choice(rows, len(sel))
    for col, val in (('ell_m_class', cls[r]), ('ell_m_row', r), ('ell_m_c', t['c'].to_numpy()[r]),
                     ('ell_n_body', t['n_daughters'].to_numpy()[r]),
                     ('ell_b_abs', np.abs(t['mother_pdg'].to_numpy()[r]))):
        df.loc[df.index[sel], col] = val
    df.loc[df.index[sel], 'p_D_l'] = rng.normal(1.4, 0.4, len(sel))
    out['bkg_combinatorial'] = df
    return out


def test_nu_nonres_np():
    """nu-np (user 2026-12-17): nu_nonres, held at its bound 1 in M5, gets one parameter NP: its linear sigma from the
    Fisher with nu_nonres included (prior curvature from the inside), the shift towards the inside (down), the other
    parameters refitted; C (nu held) + v v^T = the marginal covariance; the per-event factors reproduce its SR
    change; the JSON keeps it; --nu-sigma rescales it; the full nonlinear refit agrees with the linear one."""
    m = ctx()['model']
    s_tune = {r: _with_gap(synthetic(r, seed=5), seed=11) for r in ('CC-comb', 'WC-comb')}
    s_sr = {'SR': _with_gap(synthetic('SR', seed=6), seed=12)}
    tune = objective(['CC-comb', 'WC-comb'], fitted=FITTED, samples=s_tune)
    sr = objective(['SR'], fitted=FITTED, samples=s_sr)
    tune.theta0['nu_nonres'] = sr.theta0['nu_nonres'] = 1.0 - 1e-7          # as the data tuning
    setups = [dict(channel='x', tune=tune, sr=sr)]
    prop = bt.propagate(setups, m)
    st = prop['setups'][0]
    b = st['bound']
    assert b['names'] == ['nu_nonres'] and b['side']['nu_nonres'] == -1
    v = b['dtheta']['nu_nonres']
    s_lin = b['sigma_linear']['nu_nonres']
    assert 0 < s_lin and abs(v['nu_nonres'] + s_lin) < 1e-12               # down from the bound by its sigma
    assert s_lin < 0.999 and abs(v['r_bg']) > 1e-3 * np.sqrt(st['C'][FITTED.index('r_bg'), FITTED.index('r_bg')])
    k = len(FITTED)
    vf = np.array([v[n] for n in b['full']])
    assert np.allclose(b['C_full'][:k, :k], st['C'] + np.outer(vf[:k], vf[:k]), rtol=1e-6, atol=1e-12)
    assert np.allclose(b['C_full'][:, k] / b['C_full'][k, k] * (-s_lin), vf, rtol=1e-9, atol=1e-15)
    nps = bt.eigen_nps(prop, m)
    nu_np = [d for d in nps['par_nps'] if d.get('held') == 'nu_nonres']
    assert len(nu_np) == 1 and nu_np[0]['name'] == 'bbbar_par_nu_nonres_x'
    assert len(nps['par_nps']) == len(FITTED) + 1
    path = os.path.join(ROOT, 'csv_output', '_test_nu_np.json')
    try:
        bt.write_np_outputs(prop, nps, m, path, path.replace('.json', '.csv'), config={'test': True})
        doc = bt.load_np_outputs(path, m)
        y = pd.read_csv(path.replace('.json', '.csv'))
    finally:
        for f in (path, path.replace('.json', '.csv')):
            if os.path.exists(f):
                os.remove(f)
    assert doc['setups'][0]['held']['sigma']['nu_nonres'] == s_lin
    sy = doc['setups'][0]['sr_yield']['SR']                                  # v1-limit-rule input
    msk = st['mask']['SR']
    assert np.isclose(sy['nominal'], sum(d['nominal'][msk].sum() for d in st['terms'].values()))
    assert np.isclose(sy['gradient']['nu_nonres'], sum(d['Jb'][msk, 0].sum() for d in st['terms'].values()))
    assert set(sy['gradient']) == set(FITTED) | {'nu_nonres'}
    assert 'bbbar_par_nu_nonres_x' in set(y.np)
    t = sr.terms[0]
    npd = next(d for d in doc['par_nps'] if d['name'] == 'bbbar_par_nu_nonres_x')
    for comp in bf.COMPONENT_SIDES:
        part = [p_ for p_ in sr.parts['SR'] if p_.component == comp][0]
        f = bt.event_factors(part.df, comp, 'x', doc, m, ctx()['W'])
        h = np.zeros(t.n_bins)
        np.add.at(h, part.bins, part.base * f['dw_bbbar_par_nu_nonres_x'].to_numpy())
        ref = bt.par_delta(st['terms'][('SR', comp)], st, npd)
        assert np.abs(ref).max() > 0, comp
        assert np.allclose(h, ref, rtol=1e-3, atol=1e-6 * np.abs(ref).max()), comp
    # a given sigma rescales the NP, direction kept
    b2 = bt.propagate(setups, m, bound_sigma={'nu_nonres': 0.5})['setups'][0]['bound']
    assert b2['sigma']['nu_nonres'] == 0.5 and np.isclose(b2['sigma_linear']['nu_nonres'], s_lin)
    assert all(np.isclose(b2['dtheta']['nu_nonres'][n], v[n] * 0.5 / s_lin) for n in v)
    # full nonlinear refit with nu_nonres moved (Asimov at theta0)
    vb = bt.validate_bound(prop, setups)
    assert len(vb) == 1 and vb.held.iloc[0] == 'nu_nonres', vb
    assert vb.fraction.iloc[0] == 1.0 and vb.max_dtheta_lin_over_sigma.iloc[0] > 0.05, vb
    assert vb.max_dtheta_diff_over_sigma.iloc[0] < 0.2 * vb.max_dtheta_lin_over_sigma.iloc[0], vb
    assert abs(vb.sr_yield_full.iloc[0] / vb.sr_yield_lin.iloc[0] - 1) < 0.2, vb
    assert getattr(tune, '_prior_tilt', None) is None and tune.theta0['nu_nonres'] == 1.0 - 1e-7
    # nothing held: no bound block, no extra NP (as before)
    p0 = bt.propagate(setups, m, bound=())
    assert 'bound' not in p0['setups'][0] and len(bt.eigen_nps(p0, m)['par_nps']) == len(FITTED)


def test_rs_beta():
    """M5.3: the r_s - LHCb term: negative for the LHCb normalization (more measured D_s -> lower r_s), zero for
    sources without D_s lines."""
    m = ctx()['model']
    beta, ms = bt.rs_beta(m)
    # M_s minus the LHCb lines (added 2026-11-20) is the piece-3 input of 2026-11-19 (p32_prior_scan.py: 5.683, 5.784)
    t = m.table
    for b, ref in ((511, 5.683), (521, 5.784)):
        sel = (t['mother_pdg'].to_numpy() == b) & (m.m_class == 'meas_external')
        ext = 100 * float((m.c * t['bf_mc'].to_numpy() * t['names'].map(bt._n_ds).to_numpy() * sel).sum())
        assert abs(ms[b] - ext - ref) < 0.01, (b, ms[b], ext)
    assert bt._n_ds('D_s1+ D-') == 1 and bt._n_ds("D'_s1+ D-") == 0 and bt._n_ds('D_s- D+') == 0
    assert beta[m.col['pdg:S042.49']] < 0
    # the B0 / B+ D* l nu input (after the isospin pairing its common part is iso:ovr:...): no D_s lines
    k = [i for i, n in enumerate(m.names) if n.startswith(('ovr:511:-413', 'iso:ovr:511:-413'))]
    assert k and np.allclose(beta[k], 0.0)


def _driver():
    import importlib.util
    spec = importlib.util.spec_from_file_location('drv', os.path.join(ROOT, 'scripts', '5b_BBbkg_c_propagation.py'))
    drv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(drv)
    return drv


def _cr_samples(drv, region, seed, n_comb=8000, n_hadb=2000):
    """Synthetic samples of a control region with every kind of component of the addendum (2026-12-03)."""
    s = synthetic(region, n_comb=n_comb, n_hadb=n_hadb, seed=seed)
    rng = np.random.default_rng(seed)
    comb = s['bkg_combinatorial']
    k = len(comb) // 10
    s['$D\\ell\\nu$'] = comb.iloc[:k][[c for c in comb if not c.startswith('ell_')]].copy()       # one B (D side)
    s['bkg_fakeD'] = comb.iloc[k:2 * k].copy()                                                     # lepton's B
    s['bkg_fakeL'] = comb.iloc[2 * k:3 * k][[c for c in comb if not c.startswith('ell_')]].copy()  # the D's B
    s['bkg_fakeTracks'] = s['bkg_continuum'].iloc[:2000].copy()
    for name, df in s.items():
        df['B0_isContinuumEvent'] = 1 if name == 'bkg_continuum' else 0
        df[bio.BASE_COL] = 0.25
        df['D_M'] = np.where(rng.random(len(df)) < (0.3 if name == 'bkg_fakeD' else 0.8), 1.87, 1.80)
        df['p_D_l'] = np.clip(df['p_D_l'], 0.41, 4.79)
    return s


def test_cr_assignment_and_auto_edges():
    """Addendum 3: the B decay each component gives the model, and the groups; addendum 1: Part A's binning rule."""
    drv = _driver()
    s = _cr_samples(drv, 'CC-comb', 21)
    got = {comp: [(sides, g) for _, sides, g in bm.cr_sides(comp, df)] for comp, df in s.items()}
    assert got['bkg_combinatorial'] == [(('D', 'ell'), 'model')]
    assert got['bkg_hadronicB_secondaryL'] == [(('D',), 'model')]
    assert got['$D\\ell\\nu$'] == [(('D',), 'model')]
    assert got['bkg_fakeD'] == [(('ell',), 'fakeD')] and got['bkg_fakeL'] == [(('D',), 'model')]
    assert got['bkg_fakeTracks'] == [(None, 'fakeTracks')] and got['bkg_continuum'] == [(None, 'qq')]
    # qq events inside any component go to the continuum group
    o = s['bkg_combinatorial'].iloc[:10].copy()
    o.loc[o.index[-3:], 'B0_isContinuumEvent'] = 1
    a = bm.cr_sides('bkg_combinatorial', o)
    assert [(int(x.sum()), sides, g) for x, sides, g in a] == [(3, None, 'qq'), (7, ('D', 'ell'), 'model')]
    # bkg_other_TDTl is a check category that must be empty (user, 2026-12-03): the pipeline stops otherwise
    bad = {ch: {r: dict(_cr_samples(drv, r, 22, n_comb=400, n_hadb=100)) for r in ('CC-comb', 'WC-comb', 'SR')}
           for ch in ('e',)}
    bad['e']['CC-comb']['bkg_other_TDTl'] = o.iloc[:2]
    try:
        drv.run_pipeline(bad, 'x', model_table=ctx()['mt'])
    except SystemExit as err:
        assert 'bkg_other_TDTl' in str(err)
    else:
        raise AssertionError('a non-empty bkg_other_TDTl did not stop the pipeline')
    # priors: read with the real lgb_comb string (combinatorial_prob > 0.5), a stale cut stops the fit
    import types
    util = types.SimpleNamespace(lgb_comb='fakeD_prob<0.15 and continuum_prob<0.5 and combinatorial_prob>0.5',
                                 lgb_tight='sig_prob>0.52 and fakeD_prob<0.13 and continuum_prob<0.11')
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'p.json')
        json.dump({'entries': {'CC-comb|e': dict(selection='fakeD_prob<0.15  and continuum_prob<0.5 and combinatorial_prob>0.5',
                                                 n=0.07, delta=0.02),
                               'WC-comb|e': dict(selection='fakeD_prob<0.2 and combinatorial_prob>0.5', n=0.1, delta=0)}},
                  open(path, 'w'))
        with comb_cut_setting(None):
            pr = bio.read_continuum_priors(path, util, ['e'], placeholder=0.15)
            assert pr[('CC-comb', 'e')]['n'] == 0.07 and pr[('WC-comb', 'e')].get('placeholder')
        # at the cut of b7-cut the CC-comb prior made at lgb_comb is stale too
        with comb_cut_setting('fakeD_prob<0.15 and continuum_prob<0.5 and combinatorial_prob>0.4 and sig_prob>0.05'):
            pr = bio.read_continuum_priors(path, util, ['e'], placeholder=0.15)
            assert all(pr[(r, 'e')].get('placeholder') for r in bio.CR_REGIONS)
        for cut in (None, 'combinatorial_prob>0.4'):
            try:
                with comb_cut_setting(cut):
                    bio.read_continuum_priors(path, util, ['e'])
            except SystemExit:
                pass
            else:
                raise AssertionError('a stale continuum prior did not stop the fit')
    x = np.random.default_rng(1).normal(2.0, 1.5, 50000)
    e = bf.auto_edges([pd.DataFrame({'a': x, 'b': x / 10})], ('a', 'b'))
    lo, hi = np.quantile(x, (0.001, 0.999))
    assert len(e[0]) == 21 and abs(e[0][0] - np.floor(lo / 0.5) * 0.5) < 1e-9 and abs(e[0][-1] - np.ceil(hi / 0.5) * 0.5) < 1e-9
    assert abs(e[1][0] - np.floor(np.quantile(x / 10, 0.001) / 0.1) * 0.1) < 1e-9
    # small samples: at least 5 candidates beyond each edge
    y = np.arange(100.0)
    ey = bf.auto_edges([pd.DataFrame({'a': y, 'b': y})], ('a', 'b'))[0]
    assert (y < ey[0]).sum() >= 5 and (y > ey[-1]).sum() >= 5


def test_mc_statistics_widen():
    """Addendum 2: Barlow-Beeston-lite adds sum w^2 to the bin variance, so the parameters are less constrained."""
    s = {'CC-comb': synthetic('CC-comb', seed=31)}
    for df in s['CC-comb'].values():
        df['w0'] = 1.0
    o_on = objective(['CC-comb'], fitted=FITTED, samples=s)
    o_off = bf.Objective(o_on.terms, o_on.parts, {t.name: o_on.fixed[t.name] for t in o_on.terms}, o_on.W,
                         fitted=FITTED, mc_stat=False)
    o_off.mask = o_on.mask
    c_on, c_off = np.diag(np.linalg.inv(o_on.fisher())), np.diag(np.linalg.inv(o_off.fisher()))
    assert (c_on >= c_off * (1 - 1e-9)).all() and (c_on > c_off * 1.01).any()


def test_deviance_curvature_is_the_fisher():
    """The tuning minimizes `deviance`, M5 uses `fisher`: at Asimov data 1/2 of the deviance's Hessian must equal the
    Fisher information, with MC statistics and a Norm with a shape term (review of 2026-12-03)."""
    t = bf.Term('t', 'r', ('x',), (np.linspace(0, 5, 6),))
    fixed = {'t': {'a': np.array([50., 80., 120., 90., 40.]), 'q': np.array([30., 20., 25., 35., 30.])}}
    fixed_w2 = {'t': {'a': np.array([20., 30., 40., 30., 10.]), 'q': np.array([5., 4., 6., 7., 5.])}}
    norms = [bf.Norm('s_a', ('a',), 'free'), bf.Norm('th_q', ('q',), 'normsys', width=0.2, shape=0.3)]
    o = bf.Objective([t], {}, fixed, ctx()['W'], fitted=['s_a', 'th_q'], norms=norms, fixed_w2=fixed_w2)
    p0 = o.theta0
    data = o.nu(p0)
    h, x0 = 1e-3, o.vector(p0)
    H = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            def f(di, dj):
                x = x0.copy(); x[i] += di; x[j] += dj
                return o.deviance(o.params(x), data)
            H[i, j] = (f(h, h) - f(h, -h) - f(-h, h) + f(-h, -h)) / (4 * h * h)
    assert np.allclose(0.5 * H, o.fisher(), rtol=2e-3), (0.5 * H, o.fisher())
    # linear normsys: 1 sigma is exactly the width
    assert abs(norms[1].scale(1.0) - 1.2) < 1e-12 and abs(norms[1].scale(-1.0) - 0.8) < 1e-12


def test_driver_pipeline_dry_run():
    """The driver (scripts/5b_BBbkg_c_propagation.py) from step 2 on, with synthetic samples in place of the
    ntuples: automatic binning, the control-region objective with every component (model on the BB events, the
    fakeD normalizations with the D_M sidebands, the continuum and fakeTracks priors, MC statistics), the SR
    terms, propagation, decomposition, outputs and validation, end to end."""
    import tempfile
    drv = _driver()
    old_min, bio.SR_MIN_MC = bio.SR_MIN_MC, 2     # the synthetic samples are small: a lower threshold
    samples = {ch: {r: _cr_samples(drv, r, seed) for r in ('CC-comb', 'WC-comb', 'SR')}
               for ch, seed in (('e', 11), ('mu', 12))}
    priors = {(r, ch): dict(n=0.07, delta=0.05) for r in bio.CR_REGIONS for ch in samples}
    with tempfile.TemporaryDirectory() as d:
        prop, nps, summ = drv.run_pipeline(samples, 'dryrun', validate=2, model_table=ctx()['mt'], out_dir=d,
                                           priors=priors)
        doc = json.load(open(os.path.join(d, 'bbbar_c_nps_dryrun.json')))
        val = pd.read_csv(os.path.join(d, 'bbbar_c_nps_dryrun_validation_e+mu.csv'))
    bio.SR_MIN_MC = old_min
    # one joint e + mu setup (M6.3): shared physics parameters, per-channel nuisances
    assert len(prop['setups']) == 1 and prop['setups'][0]['channel'] == 'e+mu'
    st = prop['setups'][0]
    for ch in ('e', 'mu'):
        for n in (f'norm_fakeD_CC-comb_{ch}', f'norm_fakeD_WC-comb_{ch}', f'theta_qq_CC-comb_{ch}', f'theta_fakeTracks_{ch}'):
            assert n in st['fitted']
    assert sum(n == 'N1' for n in st['fitted']) == 1 and 'nu_nonres' not in st['fitted']
    sig = dict(zip(st['fitted'], np.sqrt(np.diag(st['C']))))
    assert sig['theta_fakeTracks_e'] < 0.999 and sig['norm_fakeD_CC-comb_e'] < 0.5
    assert set(doc['meta']['config']['binning']['e']) == {f'{r}_{k}' for r in ('CC-comb', 'WC-comb', 'SR')
                                                           for k in ('win', 'sb')}
    assert set(summ['term']) == {f'SR_{k}_{c}' for k in ('win', 'sb') for c in ('e', 'mu')}
    assert (summ['n_bins'] > 0).all(), summ
    assert (summ['c_block_pct'] > 0).all() and (summ['parameter_block_pct'] > 0).all()
    assert (val['max_dtheta_diff'] <= 0.05 * val['max_dtheta_lin'] + 1e-9).all(), val
    assert (val['sr_miss_rel_diff'] < 0.05).all(), val


TESTS = [test_derivatives, test_cr_assignment_and_auto_edges, test_mc_statistics_widen, test_deviance_curvature_is_the_fisher, test_fit_recovers_truth, test_linearization_against_full_refit,
         test_eigen_nps_and_event_factors, test_rs_beta,
         test_driver_pipeline_dry_run]


def main():
    for t in TESTS:
        t()
        print(f'ok  {t.__name__}')
    print(f'{len(TESTS)} tests passed')


if __name__ == '__main__':
    main()


def test_recentre_prior():
    """5b-relin-run (2026-12-13): recentre_prior tilts the prior so its gradient vanishes at a point away from the
    prior centres, keeps its Hessian (so F and C of the propagation are unchanged), makes the Asimov refit there
    return that point, and is undone with at=False; validate_refits uses it and leaves the objective as it was."""
    m = ctx()['model']
    s_tune = {r: synthetic(r, seed=3) for r in ('CC-comb', 'WC-comb')}
    s_sr = {'SR': synthetic('SR', seed=4)}
    base = objective(['CC-comb', 'WC-comb'], fitted=FITTED, samples=s_tune)
    point = dict(base.theta0)
    for n in FITTED:
        point[n] = point[n] + (0.3 if bm.PARAMETERS.get(n, {}).get('prior', ('free',))[0] != 'free' else 0.05)
    o = objective(['CC-comb', 'WC-comb'], fitted=FITTED, samples=s_tune)
    o.theta0 = dict(point)
    data = o.nu(point)
    off = o.fit(data)
    moved = max(abs(off[n] - point[n]) for n in FITTED)
    assert moved > 1e-3, 'the prior should pull the plain refit away from the point'
    H0 = o.prior_half_hessian(point)
    p0 = o.prior(point)
    o.recentre_prior()
    assert abs(o.prior(point) - p0) < 1e-12
    for n in FITTED:
        up, dn = dict(point), dict(point)
        up[n] += 1e-4
        dn[n] -= 1e-4
        assert abs(o.prior(up) - o.prior(dn)) / 2e-4 < 1e-5, n
    assert np.allclose(o.prior_half_hessian(point), H0, atol=1e-6 * max(1.0, np.abs(H0).max()))
    back = o.fit(data)
    assert max(abs(back[n] - point[n]) for n in FITTED) < 1e-5
    o.recentre_prior(False)
    assert abs(o.prior(dict(point, **{FITTED[0]: point[FITTED[0]] + 0.1})) -
               base.prior(dict(point, **{FITTED[0]: point[FITTED[0]] + 0.1}))) < 1e-12
    # validate_refits at that point: the reference refit returns it; the objective is restored afterwards
    sr = objective(['SR'], fitted=FITTED, samples=s_sr)
    sr.theta0 = dict(point)
    prop = bt.propagate([dict(channel='x', tune=o, sr=sr)], m, use_rs_beta=False)
    v = bt.validate_refits(prop, [dict(channel='x', tune=o, sr=sr)], m, n_sources=2)
    assert (v['ref_max_shift'] < 1e-5).all(), v
    assert (v['max_dtheta_diff'] < 0.1 * v['max_dtheta_lin'] + 1e-6).all() and (v['sr_miss_rel_diff'] < 0.1).all(), v
    assert getattr(o, '_prior_tilt', None) is None


def test_bound_prior_inside():
    """nu-bound (user 2026-12-16): a parameter on a hard prior bound (nu_nonres at its upper bound 1, half-Gauss of
    width 1) gets, with inside=True, the one-sided curvature (1/2 Hessian 1/sigma^2, no coupling to the others), the
    tilt that centres its prior at the bound, and a draw: the prior's minimum then sits at 1 + u (cut at 1) for a
    shift u. Without inside nothing changes (non-finite row, no tilt, no draw: 5b and fisher as before)."""
    fitted = list(FITTED) + (['nu_nonres'] if 'nu_nonres' not in FITTED else [])
    o = objective(['CC-comb', 'WC-comb'], fitted=fitted, samples={r: synthetic(r, seed=3) for r in ('CC-comb', 'WC-comb')})
    at = dict(o.theta0)
    at['nu_nonres'] = 1.0 - 1e-7
    i = fitted.index('nu_nonres')
    keep = [j for j in range(len(fitted)) if j != i]
    H0 = o.prior_half_hessian(at)
    H1 = o.prior_half_hessian(at, inside=True)
    assert not np.isfinite(H0[i, i])
    assert abs(H1[i, i] - 1.0) < 1e-6 and np.abs(H1[i, keep]).max() < 1e-6
    assert np.array_equal(H1[np.ix_(keep, keep)], H0[np.ix_(keep, keep)])
    assert o.toy_prior_shift(np.random.default_rng(1), at, H=H0)['nu_nonres'] == 0.0
    u = np.array([o.toy_prior_shift(np.random.default_rng([2, k]), at, H=H1, inside=True)['nu_nonres']
                  for k in range(2000)])
    assert abs(u.mean()) < 0.08 and abs(u.std() - 1.0) < 0.05
    o.recentre_prior(at)
    assert 'nu_nonres' not in o._prior_tilt[1]
    xs = np.linspace(0.0, 1.0, 1001)
    for shift, expect in ((0.0, 1.0), (-0.4, 0.6), (0.3, 1.0)):
        o.recentre_prior(at, shift={'nu_nonres': shift}, inside=True)
        f = [o.prior(dict(at, nu_nonres=x)) for x in xs]
        assert abs(xs[int(np.argmin(f))] - expect) < 2e-3, (shift, xs[int(np.argmin(f))])
    o.recentre_prior(False)
    assert getattr(o, '_prior_tilt', None) is None
    # the lower bound (nu_nonres at 0, as in the synthetic tuning): curvature 1, tilt 0, prior minimum at max(u, 0)
    lo = dict(at, nu_nonres=0.0)
    H2 = o.prior_half_hessian(lo, inside=True)
    assert abs(H2[i, i] - 1.0) < 1e-6
    for shift, expect in ((0.0, 0.0), (0.4, 0.4), (-0.3, 0.0)):
        o.recentre_prior(lo, shift={'nu_nonres': shift}, inside=True)
        f = [o.prior(dict(lo, nu_nonres=x)) for x in xs]
        assert abs(xs[int(np.argmin(f))] - expect) < 2e-3, (shift, xs[int(np.argmin(f))])
    o.recentre_prior(False)
    # toys_at passes it on (review 2026-12-16): tilt and draw from the inside, recorded per toy
    calls = []
    orig = o.recentre_prior

    def spy(*args, **kw):
        calls.append(kw.get('inside'))
        return orig(*args, **kw)
    o.recentre_prior = spy
    tab = bf.toys_at(o, [0, 1], at=at, fluctuate_templates=False)
    assert tab.bound_priors.all() and 'prior_u_nu_nonres' in tab and tab.prior_u_nu_nonres.abs().gt(0).all()
    assert True in calls and getattr(o, '_prior_tilt', None) is None
    old = bf.toys_at(o, [0], at=at, fluctuate_templates=False, bound_priors=False)
    assert not old.bound_priors.any() and 'prior_u_nu_nonres' not in old
    assert tab.log_priors.all()


def test_log_prior_toys():
    """lognormal-tilt (user 2026-12-16): with log_priors the toys tilt and draw r_bg's log-normal prior in ln x: the
    half-Hessian in ln x is 1/sigma^2, the other entries are unchanged, and for any draw the toy prior has its
    minimum at r_bg = at exp(u sigma^2) and grows as r_bg -> infinity. The linear tilt (log_priors=False, as 5b uses
    it) falls without limit there when its slope is positive (the defect found 2026-12-16)."""
    o = objective(['CC-comb', 'WC-comb'], fitted=FITTED, samples={r: synthetic(r, seed=3) for r in ('CC-comb', 'WC-comb')})
    assert o.log_prior_names() == {'r_bg'}
    sig = bm.PARAMETERS['r_bg']['prior'][2]
    at = dict(o.theta0, r_bg=0.44)                    # as the data tuning (prior gradient in x: -9.6)
    i = FITTED.index('r_bg')
    keep = [j for j in range(len(FITTED)) if j != i]
    H0, H1 = o.prior_half_hessian(at), o.prior_half_hessian(at, log_priors=True)
    assert abs(H1[i, i] - 1 / sig ** 2) < 1e-4 / sig ** 2
    assert np.allclose(H1[np.ix_(keep, keep)], H0[np.ix_(keep, keep)], rtol=0, atol=1e-12)
    xs = at['r_bg'] * np.exp(np.linspace(-3, 3, 6001))
    for u in (-1.5, 0.0, 0.8, 2.5):
        o.recentre_prior(at, shift={'r_bg': u}, log_priors=True)
        f = np.array([o.prior(dict(at, r_bg=x)) for x in xs])
        assert abs(np.log(xs[int(np.argmin(f))] / (at['r_bg'] * np.exp(u * sig ** 2)))) < 2e-3, u
        big = [o.prior(dict(at, r_bg=at['r_bg'] * k)) for k in (1e2, 1e4, 1e8)]
        assert big[0] < big[1] < big[2], (u, big)
    o.recentre_prior(at, shift={'r_bg': 6.0})       # linear tilt with slope -9.6 + 12 > 0: unbounded
    assert o.prior(dict(at, r_bg=1e6)) < o.prior(at) - 1e5
    o.recentre_prior(False)
    tab = bf.toys_at(o, [0], at=at, fluctuate_templates=False)
    assert tab.log_priors.all() and tab.bound_priors.all() and 'prior_u_r_bg' in tab
    assert getattr(o, '_prior_tilt', None) is None
