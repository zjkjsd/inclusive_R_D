"""Tests of the BBbar tuning (step B1 model code, M6; docs/details/BBBAR_FIT.md, section 14): the Minuit fit
(bbbar_fit.minuit_fit), the joint e + mu objective and the loaders' binning (scripts/tools/bbbar_io.py), the tuning
script (scripts/5_BBbkg_tuning.py) end to end on synthetic samples, and the weight helper
bbbar_model.tuned_weights against the objective. No ntuples are read (Belle II rule).

Run: python3 scripts/tests/test_bbbar_tuning.py   (a few minutes)
"""
import importlib.util
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'tools'))
sys.path.insert(0, HERE)
import bbbar_fit as bf            # noqa: E402
import bbbar_io as bio            # noqa: E402
import bbbar_model as bm          # noqa: E402
import test_bbbar_fit as tf       # noqa: E402  (synthetic samples)


def _tuning():
    spec = importlib.util.spec_from_file_location('tun', os.path.join(ROOT, 'scripts', '5_BBbkg_tuning.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _samples(n_comb=3000, n_hadb=800):
    s = {ch: {r: tf._cr_samples(None, r, seed, n_comb=n_comb, n_hadb=n_hadb) for r in bio.CR_REGIONS}
         for ch, seed in (('e', 41), ('mu', 42))}
    for ch in s:
        for r in s[ch]:
            for df in s[ch][r].values():
                rng = np.random.default_rng(len(df))
                df[bio.ROE] = rng.poisson(8, len(df))
                # 3D-target axes (B4-target): p*_D + p*_l = p_D_l, an angle; muons from ~0.4 GeV, electrons ~0.2
                pdl = np.clip(df[bio.PDL].to_numpy(dtype=float), 0.5, 4.0)
                df[bio.PD3] = np.clip(rng.uniform(0.02, 0.6, len(df)) * pdl, 0.0, 2.4)
                df[bio.PL3] = np.clip(pdl - df[bio.PD3], 0.25 if ch == 'e' else 0.45, 2.45)
                df[bio.COS3] = np.clip(rng.normal(0.1, 0.6, len(df)), -1, 1)
    return s


def _data(samples, seed=5):
    """Data candidates: every MC candidate kept with probability = its base weight (0.25)."""
    rng = np.random.default_rng(seed)
    out = {}
    for ch, by_r in samples.items():
        out[ch] = {}
        for r, s in by_r.items():
            fr = [df[[c for c in bio.LOAD_COLUMNS if c in df]] for df in s.values() if df is not None and len(df)]
            d = pd.concat(fr, ignore_index=True)
            out[ch][r] = d[rng.random(len(d)) < 0.25].reset_index(drop=True)
    return out


PRIORS = {(r, ch): dict(n=0.07, delta=0.05) for r in bio.CR_REGIONS for ch in ('e', 'mu')}


def _deviance_reference(o, p, data):
    """The deviance in the form used before M6.6 (2 (mu - n + n ln(n/mu)) and the gamma root as a sum): the same
    mathematics, kept here to check that the stable form gives the same values away from the Asimov point."""
    tot = 0.0
    nus = o.nu(p)
    for t in o.terms:
        m = o.mask[t.name]
        n = np.asarray(data[t.name], dtype=float)[m]
        nu = nus[t.name][m]
        d2 = np.maximum((o.variance(t, nus[t.name], p) - nus[t.name])[m], 0.0) / nu ** 2
        b = 1.0 - nu * d2
        gamma = np.where(d2 > 0, 0.5 * (b + np.sqrt(b * b + 4.0 * n * d2)), 1.0)
        pen = np.where(d2 > 0, (gamma - 1.0) ** 2 / np.where(d2 > 0, d2, 1.0), 0.0)
        mu = gamma * nu
        with np.errstate(divide='ignore', invalid='ignore'):
            ln = np.where(n > 0, n * np.log(np.where(n > 0, n, 1.0) / mu), 0.0)
        tot += t.alpha * float((2.0 * (mu - n + ln) + pen).sum())
    return tot + o.prior(p)


def test_stable_deviance():
    """M6.6: at the statistics of the real samples (here ~5e5 events per bin) the deviance is free of rounding noise:
    exactly 0 at the Asimov point (without the priors), its second difference at 1e-6 sigma equals the Fisher
    information, Minuit's HESSE equals the inverse Fisher matrix (also on a second call), and away from the Asimov
    point it equals the old form."""
    t = bf.Term('t', 'r', ('x',), (np.linspace(0, 5, 6),))
    k = 1e4
    fixed = {'t': {'a': k * np.array([50., 80., 120., 90., 40.]), 'q': k * np.array([30., 20., 25., 35., 30.])}}
    fixed_w2 = {'t': {'a': k * np.array([20., 30., 40., 30., 10.]), 'q': k * np.array([5., 4., 6., 7., 5.])}}
    norms = [bf.Norm('s_a', ('a',), 'free'), bf.Norm('th_q', ('q',), 'normsys', width=0.2, shape=0.3)]
    o = bf.Objective([t], {}, fixed, tf.ctx()['W'], fitted=['s_a', 'th_q'], norms=norms, fixed_w2=fixed_w2)
    asimov = o.nu(o.theta0)
    assert o.deviance(o.theta0, asimov) - o.prior(o.theta0) == 0.0
    F = o.fisher()
    sd = np.sqrt(np.diag(np.linalg.inv(F)))
    x0 = o.vector()
    for i in range(len(x0)):
        h = 1e-6 * sd[i]
        up, dn = x0.copy(), x0.copy()
        up[i] += h
        dn[i] -= h
        f2 = (o.deviance(o.params(up), asimov) + o.deviance(o.params(dn), asimov)
              - 2 * o.deviance(o.params(x0), asimov)) / h ** 2
        assert abs(0.5 * f2 / F[i, i] - 1) < 1e-3, (o.fitted[i], 0.5 * f2 / F[i, i])
    r = bf.minuit_fit(o, asimov, limits={})
    assert r['valid'] and not r['hesse']['failed']
    assert np.allclose([r['errors'][n] for n in o.fitted], sd, rtol=1e-3), (r['errors'], sd)
    # pseudo-data away from the Asimov point (one bin with n = 0): the same value as the old form
    data = {'t': np.round(o.nu(dict(o.theta0, s_a=1.1, th_q=0.5))['t'] * np.array([1.0, 0.98, 1.03, 1.0, 0.0]))}
    for p in (o.theta0, dict(o.theta0, s_a=0.9, th_q=-0.4)):
        a, b = o.deviance(p, data), _deviance_reference(o, p, data)
        assert abs(a - b) <= 1e-9 * abs(b), (a, b)


def test_fit_robustness():
    """M6.7: the physical limits keep every event weight >= 0 (all rows of the PDG table, each parameter at both
    bounds); a start where the deviance is infinite is not used for MIGRAD and with the default limits the fit still
    converges; the safe Gauss-Newton stays inside the limits and lowers the deviance; every attempt is recorded and
    the best kept; nu_nonres is fitted in two stages; bins with nu <= 0 are named."""
    W = tf.ctx()['W']
    lim = bf.physical_limits(W)
    assert abs(lim['theta'][0] + 1) < 2e-3 and abs(lim['eps'][0] + 1 / W.R[521]) < 2e-3
    assert lim['k_etapipi'][0] == 0.0 and 'a' not in lim
    t = W.model.table
    cls = pd.DataFrame(dict(m_class=t['m_class'].to_numpy(), m_row=np.arange(len(t)),
                            m_c=np.nan_to_num(t['c'].to_numpy(dtype=float), nan=1.0), n_body=3))
    b_abs = np.abs(t['mother_pdg'].to_numpy())
    for n in ('theta', 'eps', 'k_dds', 'k_etapipi', 'k_d1', 'N1', 'N2', 'r_s', 'r_SL', 'r_bg'):
        for v in lim[n]:
            if v is None:
                continue
            p = bm.start_params(**{n: v})
            w = W.side_weight(cls, b_abs, p)
            assert (w >= -1e-12).all(), (n, v, w.min())
            if n == 'k_d1':
                assert min(bm.d1_weights(v)) >= 0, (v, bm.d1_weights(v))
    # k_etapipi: upper limit 2 (1 - max moved/S_eta) = 1.6 (decided 2026-12-05), physical for every nu_nonres
    assert abs(lim['k_etapipi'][1] - 1.599) < 0.01
    assert (W.side_weight(cls, b_abs, bm.start_params(k_etapipi=lim['k_etapipi'][1], nu_nonres=1.0)) >= -1e-12).all()
    assert (W.side_weight(cls, b_abs, bm.start_params(k_etapipi=1.7, nu_nonres=1.0)) < 0).any()
    ratios = np.concatenate([np.asarray(m[v]['ratio']) for m in W.gap_maps.values() for v in m
                             if isinstance(m[v], dict) and 'ratio' in m[v]])
    for v in lim['s_gap']:
        assert (1 + v * (ratios - 1) >= 0).all()
    # one term with a free normalization: a start with nu < 0 (no limits) is skipped, nothing finite remains
    term = bf.Term('t', 'r', ('x',), (np.linspace(0, 5, 6),))
    fixed = {'t': {'a': np.array([50., 80., 120., 90., 40.]), 'q': np.array([30., 20., 25., 35., 30.])}}
    norms = [bf.Norm('s_a', ('a',), 'free'), bf.Norm('th_q', ('q',), 'normsys', width=0.2)]
    o = bf.Objective([term], {}, fixed, W, fitted=['s_a', 'th_q'], norms=norms)
    data = {'t': np.round(o.nu(dict(o.theta0, s_a=1.2))['t'])}
    bad = dict(o.theta0, s_a=-1.0)
    assert o.nonpositive_bins(bad) == {'t': [0, 1, 2, 3, 4]}
    r = bf.minuit_fit(o, data, limits={}, start=bad)
    assert not r['valid'] and r['attempts'][0]['name'].startswith('migrad (start not finite')
    assert all(not np.isfinite(a['deviance']) for a in r['attempts'])
    # with the default limits the same start is moved inside and the fit converges
    r = bf.minuit_fit(o, data, start=bad)
    assert r['valid'] and abs(r['values']['s_a'] - 1.2) < 0.05 and r['limits']['s_a'][0] > 0, r
    assert r['attempts'][r['kept']]['valid'] and r['attempts'][r['kept']]['deviance'] == r['deviance']
    # safe Gauss-Newton: stays inside a tight limit, deviance not above the start
    p1, f1, conv = bf.safe_gauss_newton(o, data, o.theta0, ['s_a', 'th_q'], {'s_a': (0.9, 1.1)})
    assert 0.9 <= p1['s_a'] <= 1.1 and np.isfinite(f1) and f1 <= o.deviance(o.theta0, data)
    # joint objective on synthetic samples: nu_nonres in two stages, every attempt in [lo, hi]
    tun = _tuning()
    s = _samples(n_comb=1500, n_hadb=400)
    e = bio.all_edges(s, regions=bio.CR_REGIONS)
    oj = tun.build(s, e, PRIORS, W, bio.CR_REGIONS, 'kinematic-2d', 1.0, (), ())
    dj = bio.data_histograms(oj, _data(s))
    rj = bf.minuit_fit(oj, dj)
    stages = {a['stage'] for a in rj['attempts']}
    assert stages == {1, 2}, rj['attempts']
    assert all(a['values']['nu_nonres'] == oj.theta0['nu_nonres'] or a['stage'] == 2 for a in rj['attempts'])
    for a in rj['attempts']:
        for n, (lo, hi) in rj['limits'].items():
            v = a['values'][n]
            assert (lo is None or v >= lo - 1e-9) and (hi is None or v <= hi + 1e-9), (a['name'], n, v)
    assert rj['valid'], rj['attempts']


def test_output_flags():
    """M6.8: parameters on / near a limit, the usable flag and its reasons, strict JSON, the plots of an unusable fit,
    and tuned_weights refusing an unusable tuning (the committed first run of 2026-12-04 included)."""
    import warnings
    tun = _tuning()
    lims = {'x': (0.0, 1.0), 'y': (0.001, None), 'z': (-1.0, 1.0)}
    at, near = tun.limit_flags({'x': 0.0, 'y': 0.0012, 'z': 0.5, 'w': 3.0}, {'x': 0.1, 'y': 0.1, 'z': 0.6, 'w': 1.0},
                               lims, ['x', 'y', 'z', 'w'])
    assert at == ['x', 'y'] and near == ['z'], (at, near)
    st = dict(valid=True, hesse=dict(accurate=True), deviance=10.0, nonpositive_bins={})
    assert tun.usability(st, dict(passed=True)) == (True, [])
    ok, why = tun.usability(dict(st, valid=False, deviance=np.inf), dict(passed=False))
    assert not ok and why == ['fit not valid', 'deviance not finite', 'Asimov closure failed'], why
    j = tun.strict_json({'a': np.nan, 'b': [np.inf, np.float64(1.5), np.int64(2)], 'c': np.array([1.0, np.nan]),
                         'd': np.bool_(True)})
    assert j == {'a': None, 'b': [None, 1.5, 2], 'c': [1.0, None], 'd': True}
    json.dumps(j, allow_nan=False)
    # plots of an unusable fit: run and stay US Letter
    s = _samples(n_comb=600, n_hadb=200)
    W = tf.ctx()['W']
    e = bio.all_edges(s, regions=bio.CR_REGIONS)
    o = tun.build(s, e, PRIORS, W, bio.CR_REGIONS, 'kinematic-2d', 1.0, (), ())
    data = bio.data_histograms(o, _data(s))
    import re
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'x.pdf')
        tun.plot_terms(o, data, o.theta0, o.theta0, path, title='t',
                       status=dict(usable=False, reasons=['fit not valid'], at_limit=['s_gap'], near_limit=['theta']))
        pdf = open(path, 'rb').read()
    boxes = re.findall(rb'/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]', pdf)
    assert boxes and all(abs(float(w) - 612) < 1 and abs(float(h) - 792) < 1 for w, h in boxes)
    # tuned_weights: a fit in the first-run format (2026-12-04; no usable flag, fit not valid) is refused, and one
    # marked unusable too. Built from the committed JSON, which since 2026-12-05 holds the usable rerun.
    first = os.path.join(ROOT, 'BBbkg_weights', 'bbbar_tuning_kinematic-2d_CC+WC_run1+run2.json')
    smp = {k: v.copy() for k, v in s['e']['CC-comb'].items()}
    if os.path.exists(first):
        j = json.load(open(first))
        old = json.loads(json.dumps(j))
        old['status'].pop('usable', None)
        old['status']['valid'] = False
        bad = json.loads(json.dumps(j))
        bad['status']['usable'] = False
        bad['status']['reasons'] = ['fit not valid']
        for variant in (old, bad):
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, 'tuning.json')
                json.dump(variant, open(path, 'w'))
                try:
                    bm.tuned_weights(smp, path, 'CC-comb', 'e', model=tf.ctx()['mt'])
                except ValueError as err:
                    assert 'not usable' in str(err)
                else:
                    raise AssertionError('an unusable fit was accepted')
    doc = dict(status=dict(usable=False, reasons=['fit not valid']), parameters={'N1': dict(value=1.1)}, norms={})
    try:
        bm.tuned_weights(smp, doc, 'CC-comb', 'e', model=tf.ctx()['mt'])
    except ValueError:
        pass
    else:
        raise AssertionError('an unusable tuning was accepted')
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        bm.tuned_weights(smp, doc, 'CC-comb', 'e', model=tf.ctx()['mt'], allow_unusable=True)
    assert any('not usable' in str(w.message) for w in wl)
    bm.tuned_weights(smp, {'N1': 1.1}, 'CC-comb', 'e', model=tf.ctx()['mt'])       # a parameter dict: as before


# ------------------------------------------------------------------------------------------------
def test_minuit_closure_small():
    """minuit_fit on Asimov data returns the start values and its HESSE errors equal the inverse Fisher
    information (the deviance's curvature), with MC statistics and a shaped normsys; a shifted truth is found."""
    t = bf.Term('t', 'r', ('x',), (np.linspace(0, 5, 6),))
    fixed = {'t': {'a': np.array([50., 80., 120., 90., 40.]), 'q': np.array([30., 20., 25., 35., 30.])}}
    fixed_w2 = {'t': {'a': np.array([20., 30., 40., 30., 10.]), 'q': np.array([5., 4., 6., 7., 5.])}}
    norms = [bf.Norm('s_a', ('a',), 'free'), bf.Norm('th_q', ('q',), 'normsys', width=0.2, shape=0.3)]
    o = bf.Objective([t], {}, fixed, tf.ctx()['W'], fitted=['s_a', 'th_q'], norms=norms, fixed_w2=fixed_w2)
    r = bf.minuit_fit(o, o.nu(o.theta0))
    assert r['valid'] and abs(r['values']['s_a'] - 1) < 1e-4 and abs(r['values']['th_q']) < 1e-3, r['values']
    sd = np.sqrt(np.diag(np.linalg.inv(o.fisher())))
    assert np.allclose([r['errors']['s_a'], r['errors']['th_q']], sd, rtol=0.02), (r['errors'], sd)
    truth = dict(o.theta0, s_a=1.3, th_q=0.0)
    r2 = bf.minuit_fit(o, o.nu(truth))
    assert abs(r2['values']['s_a'] - 1.3) < 0.02, r2['values']
    # a fixed parameter stays at its start value; a start on a limit is moved inside and the fit still works
    r3 = bf.minuit_fit(o, o.nu(truth), fixed=('th_q',))
    assert r3['values']['th_q'] == 0.0 and r3['free'] == ['s_a']


def test_joint_objective_and_options():
    """The joint e + mu objective: shared physics parameters, per-channel norms and groups; data histograms by
    channel; --fix and --no-prior; the nROE axis (fixed bins, >= 14 folded into the last)."""
    tun = _tuning()
    s = _samples(n_comb=1500, n_hadb=400)
    W = tf.ctx()['W']
    e = bio.all_edges(s, regions=bio.CR_REGIONS)
    o = tun.build(s, e, PRIORS, W, bio.CR_REGIONS, 'kinematic-2d', 1.0, fix=('k_d1',), no_prior=('N2',))
    assert {t.name for t in o.terms} == {f'{r}_{k}_{c}' for r in bio.CR_REGIONS for k in ('win', 'sb')
                                         for c in ('e', 'mu')}
    assert 'k_d1' not in o.fitted and 'nu_nonres' in o.fitted and o.fitted.count('N1') == 1
    for ch in ('e', 'mu'):
        assert {f'norm_fakeD_CC-comb_{ch}', f'theta_qq_WC-comb_{ch}', f'theta_fakeTracks_{ch}'} <= set(o.fitted)
    groups = {p.group for ps in o.parts.values() for p in ps} | {g for f in o.fixed.values() for g in f}
    assert {'model', 'fakeD_CC-comb_e', 'fakeD_WC-comb_mu', 'qq_CC-comb_e', 'fakeTracks_mu'} <= groups, groups
    # a mu term holds no e group
    assert not [g for g in o.fixed['CC-comb_win_mu'] if g.endswith('_e')]
    # no_prior: N2 and r_s together (one bivariate prior)
    assert o.no_prior == {'N2', 'r_s'}
    p = dict(o.theta0, N2=2.0, r_s=0.1)
    assert abs(o.prior(p) - o.prior(o.theta0)) < 1e-12
    # data histograms per channel
    data = _data(s)
    h = bio.data_histograms(o, data)
    n_win_e = int(((data['e']['CC-comb']['D_M'] > 1.855) & (data['e']['CC-comb']['D_M'] < 1.885)).sum())
    assert h['CC-comb_win_e'].sum() == n_win_e
    # nROE axis
    e2 = bio.region_edges([s['e']['CC-comb']['bkg_combinatorial']], 'missm2-roe-2d')
    assert np.array_equal(e2[('win', '')][1], bio.ROE_EDGES)
    t = bf.Term('x', 'CC-comb', (bio.ROE,), (bio.ROE_EDGES,), fold_overflow=True)
    assert list(t.bin_index(pd.DataFrame({bio.ROE: [0, 13, 14, 25]}))) == [0, 13, 14, 14]


def test_tuning_dry_run():
    """scripts/5_BBbkg_tuning.py after the loading, on synthetic samples and pseudo-data: the closure passes,
    the data fit is valid, the outputs are complete, and bbbar_model.tuned_weights reproduces the fitted
    prediction of every control-region term (the helper the notebooks use, M6.5)."""
    tun = _tuning()
    s = _samples()
    data = _data(s)
    with tempfile.TemporaryDirectory() as d:
        docs = tun.run(s, data, PRIORS, 'dry', out_dir=d, plot_dir=d, model_table=tf.ctx()['mt'])
        doc = json.load(open(os.path.join(d, 'bbbar_tuning_dry.json')),
                        parse_constant=lambda c: (_ for _ in ()).throw(AssertionError(f'non-strict JSON token {c}')))
        tab = pd.read_csv(os.path.join(d, 'bbbar_tuning_dry_terms.csv'))
        pdf = open(os.path.join(d, 'bbbar_tuning_dry.pdf'), 'rb').read()
    assert len(docs) == 1
    assert doc['closure']['passed'], json.dumps(doc['closure'], indent=1)
    assert doc['status']['valid'], doc['status']
    assert doc['status']['attempts'] and doc['status']['attempts'][doc['status']['kept']]['valid']
    assert doc['status']['limits']['theta'][0] > -1 and doc['status']['nonpositive_bins'] == {}
    assert abs(doc['closure']['deviance_at_start']) < 1e-12
    assert doc['status']['usable'] and doc['status']['reasons'] == [] and doc['config']['covariance_valid']
    assert 'at_limit' in doc['parameters']['theta'] and isinstance(doc['status']['at_limit'], list)
    # the default p*_D form is mx (B4-mx-nominal): the other p*_D forms' parameters are fixed
    assert doc['config']['pd_form'] == 'mx'
    assert set(doc['parameters']) == (set(bm.PARAMETERS) - {'pd_A', 'pd_p0'} - set(bm.PD_BIN_PARAMS)
                                      - set(bm.PD_POWER_PARAMS) - {'k_pv', 'k_dpup'} | set(doc['norms']))
    # k_pv: --pv-up only; k_dpup: --dplus-up only (b6-dplus-diag)
    assert doc['config']['joint_channels'] and doc['config']['channels'] == ['e', 'mu']
    for n in ('r_SL', 'theta_qq_CC-comb_e', 'theta_fakeTracks_mu'):
        v = doc['parameters'][n]
        assert v['prior_sigma'] and v['sigma_post_over_prior'] is not None and v['expected_sigma'] > 0
    assert doc['parameters']['N1']['prior_sigma'] is None
    assert set(doc['terms']) == set(tab['term'])
    tot_before = sum(v['deviance_before'] for v in doc['terms'].values())
    tot_after = sum(v['deviance_after'] for v in doc['terms'].values())
    assert tot_after < tot_before
    import re
    boxes = re.findall(rb'/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]', pdf)
    assert boxes and all(abs(float(w) - 612) < 1 and abs(float(h) - 792) < 1 for w, h in boxes), boxes   # US Letter
    # the helper against the objective
    W = tf.ctx()['W']
    e = bio.all_edges(s, regions=bio.CR_REGIONS)
    o = tun.build(s, e, PRIORS, W, bio.CR_REGIONS, 'kinematic-2d', 1.0, (), ())
    p = dict(o.theta0)
    p.update({k: v['value'] for k, v in doc['parameters'].items()})
    nu = o.nu(p)
    for ch in ('e', 'mu'):
        for region in bio.CR_REGIONS:
            smp = {k: v.copy() for k, v in s[ch][region].items()}
            bm.tuned_weights(smp, doc, region, ch, model=tf.ctx()['mt'])
            for kind, cut in bio.D_INTERVALS:
                t = next(x for x in o.terms if x.name == bio.term_name(region, kind, ch))
                h = np.zeros(t.n_bins)
                for df in smp.values():
                    sub = df.query(cut)
                    b = t.bin_index(sub)
                    np.add.at(h, b[b >= 0], (sub[bio.BASE_COL] * sub['BB_weight']).to_numpy()[b >= 0])
                assert np.allclose(h, nu[t.name], rtol=1e-9, atol=1e-9), (t.name, np.abs(h - nu[t.name]).max())


def test_review_fixes():
    """Review of 2026-12-04: option checks (--fix of another channel's norm with separate fits, unknown and
    non-prior names in --no-prior), the Gauss-Newton restart with nu_nonres fitted (finite, inside the limits),
    the shape-term prediction as the deviance sees it, a clear error for a wrong setup label in event_factors."""
    import copy
    tun = _tuning()
    tun.check_options(['e', 'mu'], bio.CR_REGIONS, ['theta_fakeTracks_e', 'norm_fakeD_WC-comb_mu', 'k_d1'], ['r_SL'])
    for fix, nop in ((['rbg'], []), ([], ['rbg']), ([], ['theta_qq_CC-comb_e']), ([], ['N1'])):
        try:
            tun.check_options(['e', 'mu'], bio.CR_REGIONS, fix, nop)
        except SystemExit:
            pass
        else:
            raise AssertionError((fix, nop))
    s = _samples(n_comb=1500, n_hadb=400)
    W = tf.ctx()['W']
    e = bio.all_edges(s, regions=bio.CR_REGIONS)
    o = tun.build(s, e, PRIORS, W, bio.CR_REGIONS, 'kinematic-2d', 1.0, (), ())
    assert 'nu_nonres' in o.fitted
    sub = copy.copy(o)
    sub.fitted = [n for n in o.fitted if n not in bf.GN_EXCLUDED]
    truth = dict(o.theta0, N1=1.1)                 # N1 has no prior: the Asimov fit returns it exactly
    gn = sub.fit(o.nu(truth))
    assert all(np.isfinite(v) for v in gn.values()) and abs(gn['N1'] - 1.1) < 1e-3 and gn['nu_nonres'] == 0.0
    # the separate-channel fits accept a --fix of the other channel's norm
    o_mu = tun.build({'mu': s['mu']}, e, PRIORS, W, bio.CR_REGIONS, 'kinematic-2d', 1.0, ('theta_fakeTracks_e',), ())
    assert 'theta_fakeTracks_mu' in o_mu.fitted
    # shape terms: the per-bin table shows the prediction normalized to the data, as in the deviance
    e2 = bio.all_edges(s, regions=bio.CR_REGIONS, fit_model='kinematic-2d-plus-roe')
    o2 = tun.build(s, e2, PRIORS, W, bio.CR_REGIONS, 'kinematic-2d-plus-roe', 0.5, (), ())
    data = bio.data_histograms(o2, _data(s))
    tab = tun.per_bin_table(o2, data, o2.theta0, o2.theta0)
    for t in o2.terms:
        r = tab[(tab['term'] == t.name) & tab['in_fit']]
        if t.kind == 'shape':
            assert abs(r['pred_after'].sum() - r['data'].sum()) < 1e-6 * r['data'].sum()
            assert t.alpha == 0.5
    # event_factors: a wrong setup label names the setups
    import bbbar_toys as bt
    try:
        bt.event_factors(s['e']['CC-comb']['bkg_combinatorial'].iloc[:5], 'bkg_combinatorial', 'e',
                         dict(setups=[dict(channel='e+mu')]), None, W)
    except ValueError as err:
        assert 'e+mu' in str(err)
    else:
        raise AssertionError('no error for a wrong setup label')


TESTS = [test_stable_deviance, test_fit_robustness, test_output_flags, test_minuit_closure_small, test_joint_objective_and_options, test_review_fixes, test_tuning_dry_run]


def main():
    for t in TESTS:
        t()
        print(f'ok  {t.__name__}')
    print(f'{len(TESTS)} tests passed')


if __name__ == '__main__':
    main()


def test_kinematic_3d_target():
    """B4-target / B4-binning (2026-12-08): the 3D fit model's fixed edges (p*_D, p*_l with the per-channel lower
    edge from the 0.1 % quantile rule, cos theta*), the same in every region and D_M interval; the SR keeps
    kinematic-2d; the p*_D parameter pd_A is recovered from an Asimov 3D histogram; the run writes the fit and the
    MissM2 x p_D_l check (not fitted), pd_p0 fixed by default."""
    tun = _tuning()
    s = _samples(n_comb=1500, n_hadb=400)
    W = tf.ctx()['W']
    e = bio.all_edges(s, regions=bio.CR_REGIONS, fit_model='kinematic-3d')
    for ch, lo in (('e', 0.2), ('mu', 0.4)):
        keys = [k for k in e[ch] if k[0] in bio.CR_REGIONS]
        assert len(keys) == 4
        for k in keys:
            pdx, plx, cx = e[ch][k]
            assert np.array_equal(pdx, bio.PD3_EDGES) and np.array_equal(cx, bio.COS3_EDGES)
            assert np.array_equal(plx, e[ch][keys[0]][1])                 # one p*_l binning per channel
        plx = e[ch][keys[0]][1]
        assert abs(plx[0] - lo) < 1e-9, (ch, plx)
        assert (0.4 in plx[1:]) == (ch == 'e') and np.all(np.diff(plx) > 0) and plx[-1] == 3.0
        assert len(bio.pl3_edges(lo)) - 1 == (7 if ch == 'e' else 6)
    # the SR stays on the SR variables
    e_sr = bio.all_edges({'e': {'CC-comb': s['e']['CC-comb'], 'SR': s['e']['CC-comb']}}, regions=('CC-comb', 'SR'),
                         fit_model='kinematic-3d')
    assert len(e_sr['e'][('SR', 'win', '')]) == 2 and len(e_sr['e'][('CC-comb', 'win', '')]) == 3
    # overflow folded: p*_D beyond 3 GeV and p*_l below the lower edge go to the edge bins
    t = bf.Term('x', 'CC-comb', bio.KIN3D_AXES, e['e'][('CC-comb', 'win', '')], fold_overflow=True)
    b = t.bin_index(pd.DataFrame({bio.PD3: [5.0, 0.05], bio.PL3: [0.1, 9.0], bio.COS3: [-1.0, 1.0]}))
    shape = [len(x) - 1 for x in t.edges]
    assert [tuple(np.unravel_index(i, shape)) for i in b] == [(7, 0, 0), (0, shape[1] - 1, 3)]
    # Asimov: pd_A recovered (pd_p0 fixed), the other parameters fixed at the truth
    o = tun.build(s, e, PRIORS, W, bio.CR_REGIONS, 'kinematic-3d', 1.0, (), (), pd_form='exp')
    assert len(o.terms) == 8 and all(t.variables == bio.KIN3D_AXES for t in o.terms)
    truth = dict(o.theta0, pd_A=0.5)
    nu0, nu1 = o.nu(o.theta0), o.nu(truth)
    assert any(not np.allclose(nu0[k], nu1[k]) for k in nu0)
    import copy
    sub = copy.copy(o)
    sub.fitted = ['pd_A', 'N1']
    fit = sub.fit(nu1)
    assert abs(fit['pd_A'] - 0.5) < 1e-3 and abs(fit['N1'] - 1.0) < 1e-3, fit
    # the run: 3D fit outputs and the kinematic-2d check PDF; pd_p0 fixed
    data = _data(s)
    with tempfile.TemporaryDirectory() as d:
        docs = tun.run(s, data, PRIORS, 'k3', regions=bio.CR_REGIONS, fit_model='kinematic-3d', out_dir=d, plot_dir=d,
                       model_table=tf.ctx()['mt'], pd_form='exp')
        assert os.path.exists(os.path.join(d, 'bbbar_tuning_k3_check-kinematic-2d.pdf'))
        assert os.path.exists(os.path.join(d, 'bbbar_tuning_k3.pdf'))
    doc = docs[0]
    # fixed parameters are not in 'parameters'; tuned_weights then takes the start value (0.4 GeV)
    assert 'pd_p0' in doc['config']['fixed'] and 'pd_p0' not in doc['parameters'] and 'pd_A' in doc['parameters']
    assert len(doc['binning']) == 8 and all(len(v) == 3 for v in doc['binning'].values())
    assert doc['closure']['passed'], doc['closure']


def test_s1_speedup_exact():
    """S1 (2026-12-08): prepared arrays, slim Parts and the Part-histogram cache give the prediction of the direct
    formula (fixed + sum of group scale x base x event weight from the candidate frame) at every point, including
    Norm-only steps served from the cache and returns to earlier points; the slim sample keeps the tuning columns."""
    tun = _tuning()
    s = _samples(n_comb=800, n_hadb=200)
    W = tf.ctx()['W']
    e = bio.all_edges(s, regions=bio.CR_REGIONS, fit_model='kinematic-3d')
    o = tun.build(s, e, PRIORS, W, bio.CR_REGIONS, 'kinematic-3d', 1.0, (), ())

    def direct(p):
        out = {}
        for t in o.terms:
            h = np.zeros(t.n_bins)
            for g, f in o.fixed[t.name].items():
                h += o.group_scale(g, p) * f
            for part in o.parts[t.name]:
                np.add.at(h, part.bins, o.group_scale(part.group, p) * part.base *
                          W.event_weight(part.df, p, sides=part.sides))
            out[t.name] = h
        return out

    p0 = dict(o.theta0)
    p1 = dict(p0, pd_A=0.4, s_gap=0.5, a=0.1, theta=-0.1, k_d1=0.5)
    norm = next(nm.name for nm in o.norms if nm.kind == 'free')
    seq = [p0, dict(p0, **{norm: 1.3}), p1, dict(p1, **{norm: 0.7}), p0, dict(p1, N1=1.05), p1]
    for p in seq:
        got, ref = o.nu(p), direct(p)
        for k in ref:
            assert np.allclose(got[k], ref[k], rtol=1e-12, atol=1e-12), k
    assert len(o._cache) <= bf.MODEL_CACHE
    # a Part keeps only the model columns
    part = next(pt for ps in o.parts.values() for pt in ps if pt.sides == ('D', 'ell'))
    assert set(part.df.columns) <= set(bm.model_columns()) and 'D_m_class' in part.df and bio.PDL not in part.df
    # the slim sample keeps what the tuning reads: the same objective
    s2 = {ch: {r: bio.slim(s[ch][r]) for r in s[ch]} for ch in s}
    assert all(set(df.columns) <= set(bio.tuning_columns()) for ch in s2 for r in s2[ch] for df in s2[ch][r].values())
    o2 = tun.build(s2, e, PRIORS, W, bio.CR_REGIONS, 'kinematic-3d', 1.0, (), ())
    a, b = o.nu(p1), o2.nu(p1)
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_free_pd_p0_start():
    """B4-pA-start (user 2026-12-09): with --free-pd-p0, pd_A starts at 0.5, so the closure's expected covariance is
    regular (at pd_A = 0 it was singular: analyst run 2026-12-09) and the run fits pd_p0; a zero start stops."""
    tun = _tuning()
    s = _samples(n_comb=1500, n_hadb=400)
    W = tf.ctx()['W']
    e = bio.all_edges(s, regions=bio.CR_REGIONS, fit_model='kinematic-3d')
    o0 = tun.build(s, e, PRIORS, W, bio.CR_REGIONS, 'kinematic-3d', 1.0, ('pd_p0',), ())
    o0.fitted = o0.fitted + ['pd_p0']                       # the failing setup: pd_A = 0 and pd_p0 free
    try:
        tun.expected_covariance(o0)
    except np.linalg.LinAlgError:
        pass
    else:
        raise AssertionError('expected a singular covariance at pd_A = 0 with pd_p0 free')
    o = tun.build(s, e, PRIORS, W, bio.CR_REGIONS, 'kinematic-3d', 1.0, (), (), free_pd_p0=True)
    assert o.theta0['pd_A'] == tun.PD_A_START_FREE_P0 and 'pd_p0' in o.fitted
    names, C = tun.expected_covariance(o)
    assert np.all(np.isfinite(C)) and C[names.index('pd_p0'), names.index('pd_p0')] > 0
    try:
        tun.build(s, e, PRIORS, W, bio.CR_REGIONS, 'kinematic-3d', 1.0, (), (), free_pd_p0=True, pd_a_start=0.0)
    except SystemExit as err:
        assert 'pd_A' in str(err)
    else:
        raise AssertionError('a zero pd_A start with a free pd_p0 did not stop')
    assert tun.build(s, e, PRIORS, W, bio.CR_REGIONS, 'kinematic-3d', 1.0, (), ()).theta0['pd_A'] == 0.0
    with tempfile.TemporaryDirectory() as d:
        doc = tun.run(s, _data(s), PRIORS, 'fp0', regions=bio.CR_REGIONS, fit_model='kinematic-3d', out_dir=d,
                      plot_dir=d, model_table=tf.ctx()['mt'], plots=False, free_pd_p0=True)[0]
    assert doc['closure']['passed'], doc['closure']
    assert 'pd_p0' in doc['parameters'] and 'pd_p0' not in doc['config']['fixed']
    assert doc['config']['pd_a_start'] == 0.5 and doc['parameters']['pd_A']['start'] == 0.5


def test_pd_bins_form():
    """B4-pD-bins (F3, user 2026-12-09): --pd-form bins frees pd_f1..8 but the reference bin, fixes pd_A and pd_p0;
    a planted p*_D shape is recovered from an Asimov 3D histogram; the run closes; wrong combinations stop."""
    tun = _tuning()
    pw = set(bm.PD_POWER_PARAMS) | set(bm.PD_MX_PARAMS)   # power (B4-pD-power), mx (B4-pD-mx): fixed in other forms
    assert set(tun.pd_fixed((), False, 'bins')) == {'pd_A', 'pd_p0', bm.PD_BIN_REF} | pw
    assert set(tun.pd_fixed((), False, 'exp')) == set(bm.PD_BIN_PARAMS) | {'pd_p0'} | pw
    assert set(tun.pd_fixed((), True, 'exp')) == set(bm.PD_BIN_PARAMS) | pw
    for args in ((True, 'bins'), (False, 'other')):
        try:
            tun.pd_fixed((), *args)
        except SystemExit:
            pass
        else:
            raise AssertionError(args)
    s = _samples(n_comb=1500, n_hadb=400)
    W = tf.ctx()['W']
    e = bio.all_edges(s, regions=bio.CR_REGIONS, fit_model='kinematic-3d')
    o = tun.build(s, e, PRIORS, W, bio.CR_REGIONS, 'kinematic-3d', 1.0, (), (), pd_form='bins')
    free_bins = [n for n in bm.PD_BIN_PARAMS if n != bm.PD_BIN_REF]
    assert set(free_bins) <= set(o.fitted) and not {'pd_A', 'pd_p0', bm.PD_BIN_REF} & set(o.fitted)
    names, C = tun.expected_covariance(o)                     # regular at the start (f = 1)
    assert np.all(np.isfinite(C))
    truth = dict(o.theta0, pd_f1=0.3, pd_f2=0.5, pd_f3=0.8, pd_f7=1.2)
    import copy
    sub = copy.copy(o)
    sub.fitted = free_bins + ['N1']
    fit = sub.fit(o.nu(truth))
    for n in free_bins + ['N1']:
        assert abs(fit[n] - truth[n]) < 2e-3, (n, fit[n], truth[n])
    with tempfile.TemporaryDirectory() as d:
        doc = tun.run(s, _data(s), PRIORS, 'bins', regions=bio.CR_REGIONS, fit_model='kinematic-3d', out_dir=d,
                      plot_dir=d, model_table=tf.ctx()['mt'], plots=False, pd_form='bins')[0]
    assert doc['closure']['passed'], doc['closure']
    assert doc['config']['pd_form'] == 'bins' and set(free_bins) <= set(doc['parameters'])
    assert bm.PD_BIN_REF in doc['config']['fixed'] and 'pd_A' in doc['config']['fixed']


def test_pd_shapes_one_run():
    """B4-pD-shapes (user 2026-12-09): several p*_D forms in one run on the same samples: per form the outputs under
    <tag>_<form>, the comparison table (deviance change against 'none') and the overlay plot; a form gives the same
    fit as alone; a failing form is recorded and the others go on."""
    tun = _tuning()
    assert set(tun.pd_fixed((), False, 'power')) == set(tun.PD_ALL) - set(bm.PD_POWER_PARAMS)
    assert set(tun.pd_fixed((), False, 'none')) == set(tun.PD_ALL)
    assert set(tun.pd_fixed((), False, 'mx')) == set(tun.PD_ALL) - set(bm.PD_MX_PARAMS)
    assert tun.pd_form_name('exp', True) == 'exp-free'
    s = _samples(n_comb=1500, n_hadb=400)
    data = _data(s)
    kw = dict(regions=bio.CR_REGIONS, fit_model='kinematic-3d', model_table=tf.ctx()['mt'])
    import pandas as pd_
    with tempfile.TemporaryDirectory() as d:
        docs = tun.run(s, data, PRIORS, 'sh', out_dir=d, plot_dir=d, pd_form=['none', 'exp', 'exp-free', 'bins',
                                                                              'power', 'mx'], **kw)
        tab = pd_.read_csv(os.path.join(d, 'bbbar_tuning_sh_shapes.csv'))
        assert os.path.exists(os.path.join(d, 'bbbar_tuning_sh_shapes.pdf'))
        for f in ('none', 'exp', 'exp-free', 'bins', 'power', 'mx'):
            assert os.path.exists(os.path.join(d, f'bbbar_tuning_sh_{f}.json'))
            assert os.path.exists(os.path.join(d, f'bbbar_tuning_sh_{f}_check-kinematic-2d.pdf'))
        alone = tun.run(s, data, PRIORS, 'one', out_dir=d, plot_dir=d, pd_form='power', plots=False, **kw)[0]
    assert [x['config']['pd_form'] for x in docs] == ['none', 'exp', 'exp-free', 'bins', 'power', 'mx']
    assert list(tab['form']) == ['none', 'exp', 'exp-free', 'bins', 'power', 'mx']
    assert tab.loc[tab.form == 'none', 'delta_deviance'].iloc[0] == 0
    assert (tab['delta_deviance'] <= 1e-6).all() and tab['closure_passed'].all(), tab
    assert list(tab.loc[tab.form == 'bins', 'delta_n_free']) == [7] and list(tab.loc[tab.form == 'power', 'delta_n_free']) == [2]
    assert list(tab.loc[tab.form == 'mx', 'delta_n_free']) == [2] and 'pd_beta' in tab
    power = docs[-2]
    for n in ('pd_k', 'pd_lam', 'a', 'N1'):
        assert abs(power['parameters'][n]['value'] - alone['parameters'][n]['value']) < 1e-9, n
    assert 'pd_k' in tab and 'pd_A' in tab
    # a failing form: recorded, the others go on
    orig = tun._run_form

    def flaky(*a, **k):
        if a[-1] == 'exp':
            raise np.linalg.LinAlgError('planted')
        return orig(*a, **k)
    tun._run_form = flaky
    try:
        with tempfile.TemporaryDirectory() as d:
            out = tun.run(s, data, PRIORS, 'fl', out_dir=d, plot_dir=d, pd_form=['none', 'exp'], plots=False, **kw)
            t2 = pd_.read_csv(os.path.join(d, 'bbbar_tuning_fl_shapes.csv'))
    finally:
        tun._run_form = orig
    assert len(out) == 1 and 'planted' in t2.loc[t2.form == 'exp', 'error'].iloc[0]


def test_pd_form_systematic():
    """B4-mx-nominal (user 2026-12-10): mx is the default form; a run with mx and bins writes the control-region
    systematic <tag>_pdform_syst.csv (bins - mx per term and p*_D bin, from the two fits); bbbar_model.pd_form_shift
    gives per candidate w(bins) - w(mx) in the CR and the SR and refuses tunings that are not comparable."""
    tun = _tuning()
    assert tun.pd_form_name(None) == 'mx' and tun.pd_form_name(None, True) == 'exp-free'
    assert set(tun.pd_fixed(())) == set(tun.PD_ALL) - set(bm.PD_MX_PARAMS)
    s = _samples(n_comb=1500, n_hadb=400)
    data = _data(s)
    kw = dict(regions=bio.CR_REGIONS, fit_model='kinematic-3d', model_table=tf.ctx()['mt'], plots=False)
    import pandas as pd_
    with tempfile.TemporaryDirectory() as d:
        docs = tun.run(s, data, PRIORS, 'ps', out_dir=d, plot_dir=d, pd_form=['mx', 'bins'], **kw)
        syst = pd_.read_csv(os.path.join(d, 'bbbar_tuning_ps_pdform_syst.csv'), dtype={'pd_bin': str})
        tm = pd_.read_csv(os.path.join(d, 'bbbar_tuning_ps_mx_terms.csv'))
        tb = pd_.read_csv(os.path.join(d, 'bbbar_tuning_ps_bins_terms.csv'))
        alone = tun.run(s, data, PRIORS, 'one', out_dir=d, plot_dir=d, **kw)[0]
        assert not os.path.exists(os.path.join(d, 'bbbar_tuning_one_pdform_syst.csv'))
    nom, alt = docs
    assert nom['config']['pd_form'] == 'mx' and alt['config']['pd_form'] == 'bins'
    assert alone['config']['pd_form'] == 'mx'
    for n in ('pd_kt', 'pd_beta', 'N1'):
        assert abs(alone['parameters'][n]['value'] - nom['parameters'][n]['value']) < 1e-9, n
    # the CR table against the terms CSVs
    for term in tm['term'].unique():
        r = syst[(syst.term == term) & (syst.pd_bin == 'all')].iloc[0]
        m = tm[(tm.term == term) & tm.in_fit]['pred_after'].sum()
        b = tb[(tb.term == term) & tb.in_fit]['pred_after'].sum()
        assert abs(r.nominal - m) < 1e-6 * m and abs(r.alternative - b) < 1e-6 * b
        assert abs(r.delta - (b - m)) < 1e-6 * m and abs(r.rel - (b - m) / m) < 1e-9
        per = syst[(syst.term == term) & (syst.pd_bin != 'all')]
        assert len(per) == len(bio.PD3_EDGES) - 1 and abs(per.nominal.sum() - m) < 1e-6 * m
    # per candidate, CR and SR
    for region in ('CC-comb', 'SR'):
        smp = {k: v.copy() for k, v in s['e']['CC-comb'].items()}
        ref = {k: v.copy() for k, v in smp.items()}
        bm.pd_form_shift(smp, nom, alt, region, 'e', model=tf.ctx()['mt'])
        bm.tuned_weights(ref, nom, region, 'e', model=tf.ctx()['mt'], column='w_nom')
        bm.tuned_weights(ref, alt, region, 'e', model=tf.ctx()['mt'], column='w_alt')
        moved = 0
        for k in smp:
            if not len(smp[k]):
                continue
            dw = smp[k]['BB_dw_pd_form'].to_numpy()
            assert np.allclose(dw, ref[k]['w_alt'] - ref[k]['w_nom'], rtol=0, atol=1e-12), (region, k)
            assert '__pd_form_shift_w' not in smp[k]
            moved += int((np.abs(dw) > 1e-9).sum())
        assert moved > 0, region
    # not comparable: same form, other fit model, other binning
    for bad, msg in ((nom, 'both'), (dict(alt, config=dict(alt['config'], fit_model='kinematic-2d')), 'fit_model'),
                     (dict(alt, binning={}), 'binning')):
        try:
            bm.pd_form_shift({k: v.copy() for k, v in s['e']['CC-comb'].items()}, nom, bad, 'CC-comb', 'e',
                             model=tf.ctx()['mt'])
        except ValueError as err:
            assert msg in str(err), err
        else:
            raise AssertionError(msg)


def test_5b_follows_tuning():
    """5b-align (user 2026-12-10): with the nominal tuning JSON, the M5 propagation (5b_BBbkg_c_propagation.py)
    linearizes the tuning's objective: its fit model (3D), control-region binning, continuum priors and free
    parameters (the mx p*_D parameters included, nu_nonres held); mismatches stop."""
    tun = _tuning()
    s = _samples(n_comb=1500, n_hadb=400)
    data = _data(s)
    with tempfile.TemporaryDirectory() as d:
        doc = tun.run(s, data, PRIORS, 'al', regions=bio.CR_REGIONS, fit_model='kinematic-3d', out_dir=d,
                      plot_dir=d, model_table=tf.ctx()['mt'], plots=False)[0]
    assert doc['config']['pd_form'] == 'mx'
    ts = bio.tuning_settings(doc)
    assert ts['fit_model'] == 'kinematic-3d' and 'pd_kt' in ts['fitted'] and 'pd_beta' in ts['fitted']
    assert 'nu_nonres' not in ts['fitted'] and set(ts['fitted']) == set(doc['parameters']) - {'nu_nonres'}
    # SR samples with the 3D columns (the SR itself stays on the SR variables)
    for ch, seed in (('e', 43), ('mu', 44)):
        sr = tf._cr_samples(None, 'SR', seed, n_comb=1500, n_hadb=400)
        for df in sr.values():
            rng = np.random.default_rng(len(df) + 1)
            pdl = np.clip(df[bio.PDL].to_numpy(dtype=float), 0.5, 4.0)
            df[bio.PD3] = np.clip(rng.uniform(0.02, 0.6, len(df)) * pdl, 0.0, 2.4)
            df[bio.PL3] = np.clip(pdl - df[bio.PD3], 0.25, 2.45)
            df[bio.COS3] = np.clip(rng.normal(0.1, 0.6, len(df)), -1, 1)
        s[ch]['SR'] = sr
    spec = importlib.util.spec_from_file_location('drv5b', os.path.join(ROOT, 'scripts', '5b_BBbkg_c_propagation.py'))
    drv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(drv)
    old_min, bio.SR_MIN_MC = bio.SR_MIN_MC, 2
    try:
        with tempfile.TemporaryDirectory() as d:
            prop, nps, summ = drv.run_pipeline(s, 'al', validate=1, model_table=tf.ctx()['mt'], out_dir=d,
                                               tuning=doc)
            np_doc = json.load(open(os.path.join(d, 'bbbar_c_nps_al.json')))
        st = prop['setups'][0]
        assert st['channel'] == 'e+mu' and st['fitted'] == ts['fitted']
        sig = dict(zip(st['fitted'], np.sqrt(np.diag(st['C']))))
        assert np.isfinite(sig['pd_kt']) and np.isfinite(sig['pd_beta'])
        cfg = np_doc['meta']['config']
        assert cfg['fit_model'] == 'kinematic-3d' and cfg['pd_form'] == 'mx'
        for ch in ('e', 'mu'):
            for r in bio.CR_REGIONS:
                for k in ('win', 'sb'):
                    assert cfg['binning'][ch][f'{r}_{k}'] == doc['binning'][f'{r}_{k}_{ch}']
            assert len(cfg['binning'][ch]['SR_win']) == 2                     # SR on MissM2 x p_D_l
        par = {p['name'] for p in np_doc['par_nps']} if np_doc['par_nps'] and 'name' in np_doc['par_nps'][0] else None
        assert len(np_doc['par_nps']) >= 1, par
        assert (summ['parameter_block_pct'] > 0).all()
        # mismatches
        for kw, msg in ((dict(separate_channels=True), 'separate_channels'),):
            try:
                drv.run_pipeline(s, 'x', model_table=tf.ctx()['mt'], tuning=doc, **kw)
            except ValueError as err:
                assert msg in str(err), err
            else:
                raise AssertionError(msg)
        bad = dict(doc, config=dict(doc['config'], channels=['e']))
        try:
            drv.run_pipeline(s, 'x', model_table=tf.ctx()['mt'], tuning=bad)
        except (ValueError, KeyError) as err:
            assert 'channel' in str(err) or 'mu' in str(err), err
        else:
            raise AssertionError('a tuning without the mu channel was accepted')
    finally:
        bio.SR_MIN_MC = old_min


def test_trim_fixed():
    """trim (user 2026-12-26): a tuning with the settings list 'fix' holds these parameters at their prior centers;
    they are not in the JSON's parameters, and every later step uses the same fixed values: the per-candidate weights,
    the toy / scan objective, 5b (no nu_nonres NP), the V1 yield rule and the SR templates; N2's prior is the one given r_s."""
    import types
    fix = bio.read_settings()['fix']
    centres = dict(k_d1=0.0, k_etapipi=0.0, theta=-0.35, r_s=1.0, nu_nonres=0.0)
    for n, v in centres.items():
        assert n in fix and bm.PARAMETERS[n]['start'] == v == bm.prior_centre(n)
    tun = _tuning()
    s = _samples(n_comb=1500, n_hadb=400)
    data = _data(s)
    mt, W = tf.ctx()['mt'], tf.ctx()['W']
    mods = {}
    for name, f in (('s5b', '5b_BBbkg_c_propagation.py'), ('s7', '7_BBbkg_sr_templates.py'), ('s10', '10_BBbkg_toys.py')):
        spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, 'scripts', f))
        mods[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mods[name])
    old_min, bio.SR_MIN_MC = bio.SR_MIN_MC, 2
    try:
        with tempfile.TemporaryDirectory() as d:
            nom, alt = tun.run(s, data, PRIORS, 'tr', regions=bio.CR_REGIONS, fit_model='kinematic-3d', out_dir=d,
                               plot_dir=d, model_table=mt, plots=False, pd_form=['mx', 'bins'], fix=tuple(fix))
            sr = {ch: tf._cr_samples(None, 'SR', seed, n_comb=1500, n_hadb=400) for ch, seed in (('e', 43), ('mu', 44))}
            for df in (x for v in sr.values() for x in v.values()):
                df['D_M'] = np.random.default_rng(len(df)).uniform(1.80, 1.95, len(df))
            s5 = {ch: dict(s[ch], SR=sr[ch]) for ch in s}
            mods['s5b'].run_pipeline(s5, 'tr_mx', validate=0, model_table=mt, out_dir=d, tuning=nom)
            nps = json.load(open(os.path.join(d, 'bbbar_c_nps_tr_mx.json')))
            util = types.SimpleNamespace(MM2_bins_sr=np.linspace(-2.5, 10, 11), p_D_l_bins_sr=np.linspace(0.4, 4.8, 9),
                                         MM2_bins_sb=np.linspace(-2.5, 10, 6), p_D_l_bins_sb=np.linspace(0.4, 4.8, 5))
            _, info, _ = mods['s7'].run(sr, nom, alt, os.path.join(d, 'bbbar_c_nps_tr_mx.json'), util, 'tr_mx',
                                        out_dir=d, model_table=mt)
            try:
                mods['s5b'].run_pipeline(s5, 'x', model_table=mt, out_dir=d, tuning=nom, nu_sigma=0.9)
                raise AssertionError('5b accepted --nu-sigma with nu_nonres fixed')
            except ValueError as err:
                assert 'nu_nonres is fixed' in str(err), err
    finally:
        bio.SR_MIN_MC = old_min
    for doc in (nom, alt):
        assert doc['status']['valid'] and doc['closure']['passed'] and not set(fix) & set(doc['parameters'])
        assert set(fix) <= set(doc['config']['fixed'])
        fv = doc['config']['fixed_values']
        assert all(fv[n] == v for n, v in centres.items()) and fv['theta_fakeTracks_e'] == fv['theta_fakeTracks_mu'] == 0.0
    # the prior of N2 with r_s fixed at its center: the same center, width sigma sqrt(1 - rho^2)
    p = nom['parameters']['N2']
    assert abs(p['prior_centre'] - 0.93) < 1e-12 and abs(p['prior_sigma'] - 0.13 * 0.8) < 1e-12
    # the toy / scan objective: the same free parameters, the fixed ones at their centers, the tuning's deviance
    obj = bio.tuning_objective(s, nom, W)
    assert obj.fitted == [n for n in bio.tuning_settings(nom)['fitted']] and not set(fix) & set(obj.fitted)
    assert all(obj.theta0[n] == v for n, v in nom['config']['fixed_values'].items())
    dev = obj.deviance_terms(obj.theta0, bio.data_histograms(obj, data))
    nu = obj.nu(obj.theta0)
    for t in obj.terms:
        assert abs(dev[t.name] - nom['terms'][t.name]['deviance_after']) < 1e-6 * max(1, dev[t.name]), t.name
        ch = bio.term_channel(t)                             # ... and the per-candidate weights give its prediction
        h = np.zeros(t.n_bins)
        smp = {k: v.copy() for k, v in s[ch][t.region].items()}
        bm.tuned_weights(smp, nom, t.region, ch, model=mt)
        for df in smp.values():
            sub = df.query(t.cut)
            b = t.bin_index(sub)
            np.add.at(h, b[b >= 0], (sub[bio.BASE_COL] * sub['BB_weight']).to_numpy()[b >= 0])
        assert np.allclose(h, nu[t.name], rtol=1e-9, atol=1e-9), t.name
    # 5b: linearized with the fixed values, no NP of nu_nonres; the V1 yield rule takes the fit covariance
    st = nps['setups'][0]
    assert not st.get('held') and not set(fix) & set(st['fitted']) and nps['meta']['config']['nu_nonres_np'] is None
    assert not [q for q in nps['par_nps'] if 'nu_nonres' in q['name']] and not [q for q in info['nps'] if 'nu_nonres' in q]
    assert all(st['theta0'][n] == v for n, v in centres.items())
    C = np.asarray(st['covariance'])
    x = np.random.default_rng(1).multivariate_normal(np.zeros(len(C)), C, 400)
    tab = pd.DataFrame({f'value_{n}': nom['parameters'][n]['value'] + x[:, i] for i, n in enumerate(st['fitted'])})
    y = mods['s10'].sr_yield_pulls(tab.assign(valid=True), nom, nps)
    assert (abs(y['width'] - 1) < 0.15).all() and (y['mean'].abs() < 0.2).all()


def test_weight_modes():
    """b10-weights: every SR component in the modes none, rates and tuned, against weights by hand (decays and fakeL: the D's
    B, fakeD: the lepton's B, continuum and fakeTracks: none; no fitted normalization in the SR); the agreed modes are
    the default and each group switches alone."""
    import bbbar_templates as btp
    import pytest
    mt = tf.ctx()['mt']
    W = bm.ModelWeights(mt)
    sr = {'e': tf._cr_samples(None, 'SR', 45, n_comb=3000, n_hadb=800)}
    mix = sr['e']['bkg_combinatorial'].sample(400, random_state=1)                    # decays of every class
    sr['e']['$D\\ell\\nu$'] = mix[[c for c in mix if not c.startswith('ell_')]].copy()
    par = dict(bm.start_params(), N1=0.7, r_SL=1.2, r_bg=0.4, k_dds=-1.0)
    norms = {'norm_fakeD': dict(groups=['fakeD_SR_e'], kind='free', width=None)}
    tuning = dict(parameters=dict(par, norm_fakeD=5.0), norms=norms)
    edges = [np.linspace(-4, 10, 8), np.linspace(0.4, 4.8, 5)]
    terms = {bio.term_name('SR', k, 'e'): dict(channel='e', interval=k, cut=cut, edges=[e.tolist() for e in edges],
                                               fold_overflow=True) for k, cut in btp.SR_CUTS.items()}
    arrays, table = btp.weight_mode_templates(sr, tuning, dict(terms=terms), mt)
    sides = {'bkg_combinatorial': ('D', 'ell'), 'bkg_hadronicB_secondaryL': ('D',), 'bkg_fakeD': ('ell',), 'bkg_fakeL': ('D',),
             '$D\\ell\\nu$': ('D',), 'bkg_continuum': None, 'bkg_fakeTracks': None}
    assert set(table.component) == set(sides) and len(table) == 2 * len(sides)
    for t, term in terms.items():
        for comp, sd in sides.items():
            x = {comp: sr['e'][comp].query(term['cut']).copy()}
            row = table[(table.term == t) & (table.component == comp)].iloc[0]
            base = x[comp][bio.BASE_COL]
            assert abs(row['none'] - base.sum()) < 1e-9 and row['n_mc'] == len(base)
            if sd is None:
                assert np.isnan(row['tuned']) and row['used'] == 'none' and f'{t}|{comp}|weights|tuned' not in arrays
                continue
            assert all(f'{s_}_m_class' in x[comp] for s_ in sd)                                    # classified samples
            for mode, p in (('rates', bm.neutral_params()), ('tuned', par)):
                w = base * W.event_weight(x[comp], p, sides=sd)
                assert abs(row[mode] - w.sum()) < 1e-9 * w.sum(), (comp, mode)
                if comp in btp.COMPONENTS and mode == 'tuned':
                    assert f'{t}|{comp}|weights|tuned' not in arrays                # build_templates' nominal
                    arrays[f'{t}|{comp}|nominal'], arrays[f'{t}|{comp}|sumw2'] = (btp._hist(x[comp], v, edges, True)
                                                                                  for v in (w, w ** 2))
                else:
                    assert np.allclose(arrays[f'{t}|{comp}|weights|{mode}'], btp._hist(x[comp], w, edges, True))
                    assert np.allclose(arrays[f'{t}|{comp}|weights_sumw2|{mode}'], btp._hist(x[comp], w ** 2, edges, True))
    # the modes in the sample dicts: agreed ones by default, each group switched alone; the names survive the npz file
    info = dict(terms=terms, nps=[], normsys={}, components=list(btp.COMPONENTS), other_components=[c for c in sides if c not in btp.COMPONENTS],
                parts=list(btp.PARTS))
    with tempfile.TemporaryDirectory() as d:
        base = btp.write_templates(arrays, info, pd.DataFrame(), 'w', d, {})
        arr, info = btp.read_templates(base)
    t = next(iter(terms))
    total = lambda **sw: {s['name']: sum(s['data']) for s in btp.other_samples(arr, info, t, btp.sr_weights(**sw), follow=()) +
                          btp.pyhf_samples(arr, info, t, weights=btp.sr_weights(**sw), follow=())}
    y = table[table.term == t].set_index('component')
    agreed = total()
    assert set(agreed) == set(sides) and all(abs(agreed[c] - y.loc[c, y.loc[c, 'used']]) < 1e-9 for c in sides)
    assert y.used['$D\\ell\\nu$'] == 'rates' and y.used['bkg_fakeL'] == y.used['bkg_fakeD'] == y.used['bkg_combinatorial'] == 'tuned'
    for sw, changed in ((dict(fakeL='none'), {'bkg_fakeL'}), (dict(fakeD='rates'), {'bkg_fakeD'}), (dict(decays='tuned'), {'$D\\ell\\nu$'}),
                        (dict(comb_hadB='rates'), set(btp.COMPONENTS))):
        new = total(**sw)
        assert {c for c in sides if abs(new[c] - agreed[c]) > 1e-6} == changed
        assert all(abs(new[c] - y.loc[c, next(iter(sw.values()))]) < 1e-9 for c in changed)
    for bad in (dict(fakel='none'), dict(fakeL='off')):
        with pytest.raises(ValueError):
            btp.sr_weights(**bad)


def test_decay_parts():
    """b10-comb-signal: which candidates of comb, hadB, fakeL and fakeD come from B -> D(*) tau nu or D(*) l nu (the D's B; for
    comb and fakeD the lepton's B; tau before e and mu, the D's B first), against labels by hand; the pieces add up to the
    whole component in every weight mode; the factors that make R(D+) and R(D*) ratios; which parts follow the fit."""
    import bbbar_templates as btp
    import pytest
    mt = tf.ctx()['mt']
    s = tf._cr_samples(None, 'SR', 46, n_comb=6000, n_hadb=1500)
    # the rows of the decays in the table; other rows (D** tau nu too) get no label
    names, el = mt.table['names'], [('e+ nu_e', 'e- anti-nu_e'), ('mu+ nu_mu', 'mu- anti-nu_mu')]
    rows = {part: mt.table.index[names.isin([f'{d} {x}' for lp, lm in lep for d, x in ((dm, lp), (dp, lm), (d0b, lp), (d0, lm))])]
            for part, (dm, dp, d0b, d0), lep in (
                ('Dtaunu', ('D-', 'D+', 'anti-D0', 'D0'), [('tau+ nu_tau', 'tau- anti-nu_tau')]),
                ('Dsttaunu', ('D*-', 'D*+', 'anti-D*0', 'D*0'), [('tau+ nu_tau', 'tau- anti-nu_tau')]),
                ('Dlnu', ('D-', 'D+', 'anti-D0', 'D0'), el), ('Dstlnu', ('D*-', 'D*+', 'anti-D*0', 'D*0'), el))}
    assert list(rows) == list(btp.PARTS) and [len(r) for r in rows.values()] == [4, 4, 8, 8]
    dss = int(mt.table.index[names == 'D_1- tau+ nu_tau'][0])
    sides = dict(bkg_combinatorial=('D', 'ell'), bkg_hadronicB_secondaryL=('D',), bkg_fakeL=('D',), bkg_fakeD=('ell',))
    assert set(btp.SPLIT) == set(sides)
    rng, want = np.random.default_rng(3), {}
    for comp, sd in sides.items():
        df = s[comp] = s[comp].reset_index(drop=True)
        for s_ in ('D', 'ell'):
            if f'{s_}_m_row' not in df:
                continue
            df.loc[np.isin(df[f'{s_}_m_row'], np.concatenate(list(rows.values()))), f'{s_}_m_row'] = dss
            pick = rng.random(len(df))
            for i, p in enumerate(rows):                                          # 10 % of the candidates each, on every side
                m = (pick >= 0.1 * i) & (pick < 0.1 * (i + 1))
                df.loc[m, f'{s_}_m_row'] = rng.choice(rows[p], int(m.sum()))
        lab = np.full(len(df), '', dtype=object)
        for k, r in df[[f'{s_}_m_row' for s_ in sd]].iterrows():                    # first match in the order of precedence
            hits = [p for group in (('Dtaunu', 'Dsttaunu'), ('Dlnu', 'Dstlnu')) for x in r for p in group if x in rows[p]]
            lab[k] = hits[0] if hits else ''
        want[comp] = lab
        assert (btp.decay_labels(df.copy(), comp, mt) == lab).all() and set(lab) == {'', *rows}
    both = s['bkg_combinatorial']
    assert (both['D_m_row'].isin(rows['Dlnu']) & both['ell_m_row'].isin(rows['Dsttaunu'])).any()
    qq = both.assign(B0_isContinuumEvent=1)
    assert not btp.decay_labels(qq, 'bkg_combinatorial', mt).any() and not btp.decay_labels(both, '$D\\ell\\nu$', mt).any()
    # templates: every piece by hand in every mode
    edges = [np.linspace(-4, 10, 8), np.linspace(0.4, 4.8, 5)]
    t = 'SR_win_e'
    info = dict(terms={t: dict(region='SR', channel='e', interval='win', cut=btp.SR_CUTS['win'], edges=[e.tolist() for e in edges],
                               fold_overflow=True)}, nps=[], normsys={}, components=list(btp.COMPONENTS), parts=list(btp.PARTS))
    par = dict(bm.start_params(), N1=0.7, r_SL=1.2)
    for c in ('$D\\tau\\nu$', '$D^\\ast\\tau\\nu$', '$D^\\ast\\ell\\nu$'):
        s[c] = s['$D\\ell\\nu$'].copy()
    arrays, table = btp.weight_mode_templates({'e': s}, dict(parameters=par), info, mt)
    info['other_components'] = [c for c in table.component if c not in btp.COMPONENTS]
    W, table = bm.ModelWeights(mt), table.set_index('component')
    for comp, sd in sides.items():
        x = s[comp].query(btp.SR_CUTS['win'])
        lab = want[comp][x.index]
        for mode, p in (('none', None), ('rates', bm.neutral_params()), ('tuned', par)):
            w = x[bio.BASE_COL] * (1.0 if p is None else W.event_weight(x, p, sides=sd))
            hist = lambda m, k=1: btp._hist(x[m], w[m] ** k, edges, True)
            if mode == 'tuned' and comp in btp.COMPONENTS:                             # as build_templates fills it
                for part in ('', *btp.PARTS):
                    m = np.ones(len(x), bool) if not part else lab == part
                    key = f'{t}|{comp}' + (f'_{part}' if part else '')
                    arrays[f'{key}|nominal'], arrays[f'{key}|sumw2'] = hist(m), hist(m, 2)
            sw = btp.sr_weights(**{btp.weight_group(comp): mode})
            for follow, factors in ((btp.FOLLOW, [['mu_RD'], ['mu_RDst']]), (('Dtaunu',), [['mu_RD']]), ((), []),
                                    (tuple(btp.PARTS), [['mu_Dlnu', 'mu_RD'], ['mu_Dstlnu', 'mu_RDst'], ['mu_Dlnu'], ['mu_Dstlnu']])):
                got = btp.pieces(arrays, info, t, comp, sw, follow=follow)
                assert [g[0] for g in got] == [comp] + [f'{comp}_{q}' for q in follow]
                assert [[f['name'] for f in g[3]] for g in got] == [[]] + factors
                for (_, nom, var, _), m in zip(got, [~np.isin(lab, follow)] + [lab == q for q in follow]):
                    assert np.allclose(nom, hist(m), atol=1e-10) and np.allclose(var, hist(m, 2), atol=1e-10)
                    assert (nom >= 0).all() and (var >= 0).all()
            if mode == btp.SR_WEIGHTS[btp.weight_group(comp)]:
                assert all(abs(table.loc[comp, q] - w[lab == q].sum()) < 1e-9 for q in btp.PARTS)
    assert btp.FOLLOW == ('Dtaunu', 'Dsttaunu') and np.isnan(table.loc['$D\\ell\\nu$', 'Dtaunu'])
    # the signals are the D(*)lnu yield times the ratio; the parts of the backgrounds follow the ratio only
    mods = {x['name']: [m['name'] for m in x['modifiers']][1:] for x in btp.other_samples(arrays, info, t)}
    assert mods['$D\\tau\\nu$'] == ['mu_Dlnu', 'mu_RD'] and mods['$D\\ell\\nu$'] == ['mu_Dlnu']
    assert mods['$D^\\ast\\tau\\nu$'] == ['mu_Dstlnu', 'mu_RDst'] and mods['$D^\\ast\\ell\\nu$'] == ['mu_Dstlnu']
    assert mods['bkg_fakeD_Dtaunu'] == ['mu_RD'] and mods['bkg_fakeL_Dsttaunu'] == ['mu_RDst']
    assert mods['bkg_fakeD'] == mods['bkg_fakeTracks'] == [] and 'bkg_fakeD_Dlnu' not in mods
    old = {k: v for k, v in info.items() if k != 'parts'}
    with pytest.raises(ValueError):
        btp.pieces(arrays, old, t, 'bkg_fakeL')
    # the precision of a ratio: counting experiments, one bin for D* tau nu + fake D, one for D* l nu, one for fake D
    n = {'$D^\\ast\\tau\\nu$': [30., 0., 0.], 'bkg_fakeTracks': [0., 0., 0.], 'bkg_fakeD': [70., 0., 50.],
         '$D^\\ast\\ell\\nu$': [0., 400., 0.]}
    a2 = {f'{t}|{c}|{q}|{m}': np.array([v]) for c, v in n.items() for q in ('weights', 'weights_sumw2') for m in btp.WEIGHT_MODES}
    i2 = dict(components=[], other_components=list(n), parts=list(btp.PARTS))
    assert abs(btp.rate_precision(a2, i2, [t]) - np.hypot(10. / 30., 0.05)) < 1e-12
    free = np.sqrt((10. / 30.) ** 2 + 0.05 ** 2 + (70. / np.sqrt(50.) / 30.) ** 2)
    assert abs(btp.rate_precision(a2, i2, [t], free=('bkg_fakeD',)) - free) < 1e-12
    assert np.isnan(btp.rate_precision(a2, i2, [t], params=('mu_RD', 'mu_Dlnu')))


def test_dst_veto_split():
    """b10-dstveto: the region is the complement of utilities.Dst_veto_cut, without a D* (-1) or a value a candidate stays in the SR,
    and nothing is lost or counted twice."""
    import re
    import pytest
    src = open(os.path.join(ROOT, 'scripts', 'tools', 'utilities.py')).read()
    cut = re.search(r"^Dst_veto_cut = '(.*)'", src, re.M).group(1)
    x = np.array([-1.0, 0.1349, 0.135, 0.14, 0.145, 0.1451, 0.16])
    df = pd.DataFrame({bio.DST_VETO: x, 'n': range(len(x))})
    out, inside = bio.split_dst_veto(dict(a=df, b=df.iloc[:1], c=None))
    assert out['a'].equals(df.query(cut)) and list(inside['a'].n) == [2, 3, 4] and set(out) == {'a', 'b'}
    assert not len(inside['b']) and len(out['b']) == 1
    out, inside = bio.split_dst_veto(dict(a=df.assign(**{bio.DST_VETO: np.nan})))
    assert len(out['a']) == len(df) and not len(inside['a'])
    with pytest.raises(ValueError):
        bio.split_dst_veto(dict(a=df[['n']]))


def test_dss_modifiers():
    """b10-dss-size: the three parameters of D**lnu and the gap: which component gets which, one name for e and mu, the shape
    term without yield and equal to the tuned mixture at +1 sigma, the switch to tuned decays, the bin mask."""
    import bbbar_templates as btp
    rng, arrays = np.random.default_rng(4), {}
    comps = [btp.DSS_NARROW, btp.DSS_BROAD, btp.GAP, '$D\\tau\\nu$', 'bkg_continuum']
    for t in ('SR_win_e', 'SR_win_mu'):
        for c in comps:
            for mode, y in (('none', 90.), ('rates', 100.), ('tuned', 20. if c == btp.GAP else 40.)):
                h = rng.uniform(0.5, 1.5, (4, 3))
                arrays[f'{t}|{c}|weights|{mode}'] = y * h / h.sum()
                arrays[f'{t}|{c}|weights_sumw2|{mode}'] = y * h / h.sum()
    info = dict(other_components=comps)
    mods = lambda t, **kw: {s['name']: {m['name']: m for m in s['modifiers'] if m['type'] != 'staterror'}
                            for s in btp.other_samples(arrays, info, t, **kw)}
    narrow, size, shape = btp.DSS_NPS
    for t in ('SR_win_e', 'SR_win_mu'):
        m = mods(t)
        assert {c: set(v) for c, v in m.items()} == {btp.DSS_NARROW: {narrow}, btp.DSS_BROAD: {size, shape}, btp.GAP: {size, shape},
                                                     '$D\\tau\\nu$': {'mu_Dlnu', 'mu_RD'}, 'bkg_continuum': set()}
        assert m[btp.DSS_NARROW][narrow]['data'] == dict(hi=1.12, lo=0.88)
        assert m[btp.GAP][size] == m[btp.DSS_BROAD][size] and abs(m[btp.GAP][size]['data']['hi'] * m[btp.GAP][size]['data']['lo'] - 1) < 1e-12
        hi, lo, nom = {}, {}, {}
        for c in (btp.DSS_BROAD, btp.GAP):
            hi[c], lo[c] = (np.reshape(m[c][shape]['data'][k], (4, 3)) for k in ('hi_data', 'lo_data'))
            nom[c] = arrays[f'{t}|{c}|weights|rates']
            assert np.allclose(hi[c] + lo[c], 2 * nom[c])
            assert np.allclose(hi[c], arrays[f'{t}|{c}|weights|tuned'] * 200. / 60.)
        assert abs(sum(h.sum() for h in hi.values()) - 200.) < 1e-9 and abs(hi[btp.GAP].sum() - 200. / 3) < 1e-9
        sw = mods(t, weights=btp.sr_weights(decays='tuned'))
        assert np.allclose(sw[btp.GAP][shape]['data']['hi_data'], (arrays[f'{t}|{btp.GAP}|weights|rates'] * 60. / 200.).ravel())
        mask = np.zeros((4, 3), bool)
        mask[1:3] = True
        assert np.allclose(mods(t, mask=mask)[btp.GAP][shape]['data']['hi_data'], hi[btp.GAP][mask])


def test_np_selection():
    """b10-nps: the size of an NP is the summed |delta| of comb and hadB over the yield of the term; one large window (e
    or mu) is enough to keep it, a large sideband is not; dropped yields and remainders go to the flat NP."""
    import bbbar_templates as btp
    import pytest
    terms = {f'SR_{k}_{ch}': dict(interval=k) for k in ('win', 'sb') for ch in ('e', 'mu')}
    # NP: {term: (comb delta, hadB delta)} on yields 600 and 400; cancels in the yield, only mu, only sideband, small
    d = dict(a={'SR_win_e': (2, -2)}, b={'SR_win_mu': (3, 0)}, c={'SR_sb_e': (50, 0)}, s={'SR_win_e': (1, 1)})
    rows = [dict(np=n, term=term, component=c, nominal=y, delta=x, shape_rel=abs(x) / y) for n, v in d.items()
            for term in terms for c, y, x in zip(btp.COMPONENTS, (600., 400.), v.get(term, (0, 0)))]
    info = dict(terms=terms, nps=list(d), normsys={btp.TRANSFER_YIELD_NP: dict.fromkeys(terms, 0.04),
                                                   'rem_e': {'SR_win_e': 0.001}})
    fit = btp.select_nps(info, pd.DataFrame(rows))
    assert fit['nps'] == ['a', 'b'] and fit['selection']['dropped'] == ['c', 's']
    flat = fit['normsys'].pop(btp.TRANSFER_YIELD_NP)
    assert fit['normsys'] == {} and info['nps'] == list(d) and len(info['normsys']) == 2
    want = {'SR_win_e': (0.04, 0.002, 0.001), 'SR_win_mu': (0.04,), 'SR_sb_e': (0.04, 0.05), 'SR_sb_mu': (0.04,)}
    assert all(abs(flat[k] - np.sqrt(sum(x * x for x in v))) < 1e-12 for k, v in want.items())
    with pytest.raises(ValueError):
        btp.select_nps(dict(info, nps=['a']), pd.DataFrame(rows))


def test_sr_templates():
    """sr-templates (skeleton step 2, 2026-12-11): from the nominal (mx) and alternative (bins) tunings and the 5b NP
    JSON, 7_BBbkg_sr_templates.py writes the SR comb + hadB templates: nominal = base x tuned weight, the p*_D form
    delta = base x (w_bins - w_mx), the 5b NP deltas = base x w_t x dw / w_0; files and summary complete; pyhf sample
    dicts give a valid workspace; inputs that do not belong together stop."""
    import types
    tun = _tuning()
    s = _samples(n_comb=1500, n_hadb=400)
    data = _data(s)
    sr = {}
    for ch, seed in (('e', 43), ('mu', 44)):
        sr[ch] = tf._cr_samples(None, 'SR', seed, n_comb=3000, n_hadb=800)
        for df in sr[ch].values():
            df['D_M'] = np.random.default_rng(len(df)).uniform(1.80, 1.95, len(df))   # window and sidebands
    util = types.SimpleNamespace(MM2_bins_sr=np.linspace(-2.5, 10, 11), p_D_l_bins_sr=np.linspace(0.4, 4.8, 9),
                                 MM2_bins_sb=np.linspace(-2.5, 10, 6), p_D_l_bins_sb=np.linspace(0.4, 4.8, 5))
    spec = importlib.util.spec_from_file_location('drv5b', os.path.join(ROOT, 'scripts', '5b_BBbkg_c_propagation.py'))
    drv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(drv)
    spec = importlib.util.spec_from_file_location('s7', os.path.join(ROOT, 'scripts', '7_BBbkg_sr_templates.py'))
    s7 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s7)
    import bbbar_templates as btp
    import pytest
    import bbbar_toys as bt
    mt = tf.ctx()['mt']
    old_min, bio.SR_MIN_MC = bio.SR_MIN_MC, 2
    try:
        with tempfile.TemporaryDirectory() as d:
            nom, alt = tun.run(s, data, PRIORS, 'tp', regions=bio.CR_REGIONS, fit_model='kinematic-3d', out_dir=d,
                               plot_dir=d, model_table=mt, plots=False, pd_form=['mx', 'bins'])
            s5 = {ch: dict(s[ch], SR=sr[ch]) for ch in s}
            drv.run_pipeline(s5, 'tp_mx', validate=0, model_table=mt, out_dir=d, tuning=nom)
            nps = os.path.join(d, 'bbbar_c_nps_tp_mx.json')
            arrays, info, summ = s7.run(sr, nom, alt, nps, util, 'tp_mx', out_dir=d, model_table=mt,
                                        binning='partA')
            # template-binning (2026-12-13): the default 'auto' takes the 5b SR edges, overflow folded; with the transfer
            # NP (b10-transfer), from two tunings around the nominal one
            def moved(**dp):
                par = {k: dict(v, value=v['value'] + dp.get(k, 0.0)) for k, v in nom['parameters'].items()}
                return dict(nom, parameters=par)
            tr = dict(cc=moved(N1=-0.2, N2=0.1), wc=moved(r_SL=0.2), u=2.0, D=0.05, size=0.1)
            sr0 = list(sr['e'])
            # with a D* veto region (b10-dstveto): other candidates, D*lnu and both signals added
            veto = {ch: tf._cr_samples(None, 'SR', seed, n_comb=1000, n_hadb=300) for ch, seed in (('e', 53), ('mu', 54))}
            for ch in veto:
                for i, c in enumerate(('$D\\tau\\nu$', '$D^\\ast\\tau\\nu$', '$D^\\ast\\ell\\nu$')):
                    veto[ch][c] = veto[ch]['$D\\ell\\nu$'].assign(B0_recMissM2=lambda x: x.B0_recMissM2 + 3 * i)
                    sr[ch][c] = sr[ch]['$D\\ell\\nu$']
            arr_a, info_a, summ_a = s7.run(sr, nom, alt, nps, util, 'tp_auto', out_dir=d, model_table=mt, transfer=tr,
                                           veto_samples=veto)
            vcsv = pd.read_csv(os.path.join(d, 'bbbar_sr_templates_tp_auto_dstveto.csv'))
            arr2, info2 = btp.read_templates(os.path.join(d, 'bbbar_sr_templates_tp_mx'))
            csv = pd.read_csv(os.path.join(d, 'bbbar_sr_templates_tp_mx_summary.csv'))
            npdoc = bt.load_np_outputs(nps, bt.SourceModel(None, None, mt, components_json=bt.COMMON_JSON))
            for bad, msg in ((dict(nom, config=dict(nom['config'], pd_form='bins')), 'not mx'),
                             (dict(alt, config=dict(alt['config'], pd_form='mx')), 'same p*_D form')):
                try:
                    s7.run(sr, bad, alt if msg == 'not mx' else bad, nps, util, 'bad', out_dir=d, model_table=mt)
                except ValueError as err:
                    assert msg in str(err) or 'fit model' in str(err), err
                else:
                    raise AssertionError(msg)
    finally:
        bio.SR_MIN_MC = old_min
    source = bt.SourceModel(None, None, mt, components_json=bt.COMMON_JSON)
    assert set(arr2) == set(arrays) and info2['nps'] == info['nps'] and bm.PD_FORM_NP in info['nps']
    assert set(info['other_components']) == set(sr0) - set(btp.COMPONENTS)             # b10-weights: test_weight_modes
    n_np = len(info['nps'])
    assert len(csv) == len(summ) and len(summ) == 2 * 2 * 2 * n_np          # channels x intervals x components x NPs
    W = bm.ModelWeights(mt)
    edges = btp.sr_binning(util)
    for ch in ('e', 'mu'):
        for kind, cut in btp.SR_CUTS.items():
            term = bio.term_name('SR', kind, ch)
            assert info['terms'][term]['edges'][0] == edges[kind][0].tolist()
            for comp in btp.COMPONENTS:
                key = f'{term}|{comp}'
                sub = {comp: sr[ch][comp].query(cut).copy()}
                bm.tuned_weights(sub, nom, 'SR', ch, model=mt, column='wn')
                bm.tuned_weights(sub, alt, 'SR', ch, model=mt, column='wa')
                x = sub[comp]
                base = x[bio.BASE_COL].to_numpy()
                h = lambda w: np.histogram2d(x['B0_recMissM2'], x['p_D_l'], bins=edges[kind], weights=w)[0]
                assert np.allclose(arrays[f'{key}|nominal'], h(base * x['wn']), rtol=1e-12, atol=1e-9)
                assert arrays[f'{key}|nominal'].shape == (len(edges[kind][0]) - 1, len(edges[kind][1]) - 1)
                assert np.allclose(arrays[f'{key}|delta|{bm.PD_FORM_NP}'], h(base * (x['wa'] - x['wn'])), atol=1e-9)
                # the MissM2 tails by hand (b10-tails): a fixed fraction of the candidates beyond each boundary
                for name, sel, size in (('bbbar_missm2_low', x['B0_recMissM2'] < -3.8, 0.05),
                                        ('bbbar_missm2_high', x['B0_recMissM2'] > 7.7, 0.08)):
                    assert np.allclose(arrays[f'{key}|delta|{name}'], size * h(base * x['wn'] * sel), atol=1e-9)
                # one parameter NP by hand
                st = npdoc['setups'][0]
                pn = npdoc['par_nps'][0]['name']
                f = bt.event_factors(x, comp, st['channel'], npdoc, source, W)
                w0 = W.event_weight(x, st['theta0'], sides=bm.sr_sides(comp))
                ref = h(base * x['wn'] / w0 * f[f'dw_{pn}'])
                assert np.allclose(arrays[f'{key}|delta|{pn}'], ref, atol=1e-9)
    # auto binning: the edges of the NP file, every event in (overflow folded), the same yields per event as partA
    assert info_a['binning'] == 'auto' and info['binning'] == 'partA'
    for ch in ('e', 'mu'):
        eb = btp.np_binning(npdoc, ch)
        for kind, cut in btp.SR_CUTS.items():
            term = bio.term_name('SR', kind, ch)
            assert info_a['terms'][term]['edges'] == [x.tolist() for x in eb]        # window and sidebands (b10-fakeD-shape)
            assert info_a['terms'][term]['fold_overflow'] and not info['terms'][term]['fold_overflow']
            for comp in btp.COMPONENTS:
                key = f'{term}|{comp}'
                sub = {comp: sr[ch][comp].query(cut).copy()}
                bm.tuned_weights(sub, nom, 'SR', ch, model=mt, column='wn')
                x = sub[comp]
                tot = float((x[bio.BASE_COL] * x['wn']).sum())
                assert abs(arr_a[f'{key}|nominal'].sum() - tot) < 1e-9 * tot           # nothing dropped
                assert arr_a[f'{key}|nominal'].shape == (len(eb[0]) - 1, len(eb[1]) - 1)
                assert arr_a[f'{key}|nominal'].sum() >= arrays[f'{key}|nominal'].sum() - 1e-9
    # the tau parts of comb and hadB (b10-comb-signal): nominal and every variation by hand, R(D) and R(D*) without prior error
    cleared = btp.without_rate_sources(npdoc, source)
    hf = [i for i, n in enumerate(source.names) if n.startswith('R:HFLAV')]
    assert len(hf) == 2 and all((c['u_direct'][hf] == 0).all() for c in cleared['c_nps'])
    assert any((c['u'][hf] != 0).any() for c in npdoc['c_nps'])                         # the file itself is not changed
    lost = [i for i in range(len(source.names)) if i not in hf]
    assert all((a['u_direct'][lost] == b['u'][lost]).all() and (a['u'] == b['u']).all() and 'u_direct' not in b
               for a, b in zip(cleared['c_nps'], npdoc['c_nps']))
    # only the candidates with a D(*) tau nu decay on a side lose the direct effect: c0 x sigma(R) / R x their weight; the refit stays
    x = sr['e']['bkg_combinatorial'].copy()
    full, cut = (bt.event_factors(x, 'bkg_combinatorial', npdoc['setups'][0]['channel'], q, source, W) for q in (npdoc, cleared))
    npn, lab = max(npdoc['c_nps'], key=lambda c: np.abs(c['u'][hf]).max())['name'], btp.decay_labels(x, 'bkg_combinatorial', mt)
    gone, has = (full - cut)[f'dw_{npn}'].to_numpy(), np.isin(lab, btp.FOLLOW)
    assert has.any() and np.abs(gone[~has]).max() < 1e-15 and (np.abs(gone[has]) > 0).any()
    for region, smp in (('SR', sr), ('DstVeto', veto)):
        for ch in ('e', 'mu'):
            term = bio.term_name(region, 'win', ch)
            assert info_a['terms'][term]['edges'] == info_a['terms'][bio.term_name('SR', 'win', ch)]['edges']
            for comp in btp.COMPONENTS:
                x = smp[ch][comp].query(btp.SR_CUTS['win']).copy()
                bm.tuned_weights({comp: x}, nom, 'SR', ch, model=mt, column='wn')
                lab, st = btp.decay_labels(x, comp, mt), npdoc['setups'][0]
                f = bt.event_factors(x, comp, st['channel'], cleared, source, W)
                w0 = W.event_weight(x, st['theta0'], sides=bm.sr_sides(comp))
                e = [np.asarray(v) for v in info_a['terms'][term]['edges']]
                for part in btp.PARTS:
                    if not (lab == part).any():
                        continue
                    y, m = x[lab == part], lab == part
                    key = f'{term}|{comp}_{part}'
                    assert np.allclose(arr_a[f'{key}|nominal'], btp._hist(y, (x[bio.BASE_COL] * x.wn)[m], e, True), atol=1e-10)
                    for npn in (npdoc['c_nps'][0]['name'], npdoc['named_nps'][0]['name'], npdoc['par_nps'][0]['name']):
                        w = (x[bio.BASE_COL] * x.wn / w0 * f[f'dw_{npn}'])[m]
                        assert np.allclose(arr_a[f'{key}|delta|{npn}'], btp._hist(y, w, e, True), atol=1e-10)
    # the pieces share the NPs: with all factors at 1 they add up to the unsplit component, nominal and up and down
    assert any(k.startswith('SR_win_e|bkg_combinatorial_Dtaunu') for k in arr_a)
    fit = btp.select_nps(info_a, summ_a)
    for term in info_a['terms']:
        one = {x['name']: x for x in btp.pyhf_samples(arr_a, fit, term, follow=())}
        add = {}
        for x in btp.pyhf_samples(arr_a, fit, term, follow=tuple(btp.PARTS)):
            name = btp.base_component(x['name'])
            for k, v in [('data', x['data'])] + [(m['name'] + q, m['data'][q]) for m in x['modifiers'] if m['type'] == 'histosys'
                                                 for q in ('hi_data', 'lo_data')]:
                add[(name, k)] = add.get((name, k), 0.0) + np.array(v)
        for name, x in one.items():
            assert np.allclose(add[(name, 'data')], x['data'], atol=1e-9)
            for m in x['modifiers']:
                if m['type'] == 'histosys':
                    assert np.allclose(add[(name, m['name'] + 'hi_data')], m['data']['hi_data'], atol=1e-9)
                    assert np.allclose(add[(name, m['name'] + 'lo_data')], m['data']['lo_data'], atol=1e-9)
    # the D* veto region: D_M window only, no effect on the SR terms, the numbers of the summary
    assert [t for t in info_a['terms'] if t.startswith('DstVeto')] == ['DstVeto_win_e', 'DstVeto_win_mu']
    assert not any(t.startswith('DstVeto') for t in info['terms']) and 'dst_veto' not in info
    v = vcsv.set_index(['channel', 'component'])
    for ch in ('e', 'mu'):
        y = [arr_a[f'{r}_win_{ch}|bkg_combinatorial|nominal'].sum() for r in ('SR', 'DstVeto')]
        assert np.allclose(v.loc[(ch, 'bkg_combinatorial'), ['SR', 'veto', 'veto_fraction']].astype(float), y + [y[1] / sum(y)])
        p = info_a['dst_veto']['precision']
        assert 0 < p['e+mu']['fixed'] < p[ch]['fixed'] <= p[ch]['free'] and 0 < info_a['dst_veto']['sideband_fraction'][ch] < 1
    # the transfer term: absent without its inputs; half the difference of the two tunings by hand, and a flat part that
    # completes the e + mu window yield to u x D in quadrature
    TN = btp.TRANSFER_NP
    assert TN not in info['nps'] and 'transfer' not in info and TN in info_a['nps']
    win = [f'{bio.term_name("SR", "win", ch)}|{comp}' for ch in ('e', 'mu') for comp in btp.COMPONENTS]
    y0, dy = (sum(arr_a[f'{k}|{x}'].sum() for k in win) for x in ('nominal', f'delta|{TN}'))
    t, YN = info_a['transfer'], btp.TRANSFER_YIELD_NP
    assert abs(dy / y0 - t['half_difference']) < 1e-12 and YN not in info['normsys']
    assert set(info_a['normsys'][YN]) == set(info_a['terms']) and set(info_a['normsys'][YN].values()) == {t['flat']}
    assert abs(np.hypot(t['half_difference'], t['flat']) - 0.1) < 1e-12 and t['flat'] > 0
    for k in win:
        term, comp = k.split('|')
        sub = {comp: sr[term.split('_')[-1]][comp].query(btp.SR_CUTS['win']).copy()}
        for col in ('cc', 'wc'):
            bm.tuned_weights(sub, tr[col], 'SR', term.split('_')[-1], model=mt, column=col)
        x = sub[comp]
        half = 0.5 * float((x[bio.BASE_COL] * (x['wc'] - x['cc'])).sum())
        assert abs(arr_a[f'{k}|delta|{TN}'].sum() - half) < 1e-9 * y0
        yk = arr_a[f'{k}|nominal'].sum()
        assert abs(0.5 * (t['shifts'][k]['wc'] - t['shifts'][k]['cc']) - half / yk) < 1e-9
    row = summ_a[(summ_a.np == TN) & (summ_a.term + '|' + summ_a.component == win[0])]
    assert len(row) == 1 and len(summ_a) == (2 * 2 + 2) * 2 * len(info_a['nps'])         # SR window and sidebands, veto window
    assert TN in [m['name'] for m in btp.pyhf_samples(arr_a, info_a, win[0].split('|')[0])[0]['modifiers']]
    one = {win[0]: (0 * arr_a[f'{win[0]}|nominal'], 0.06 * arr_a[f'{win[0]}|nominal'])}
    assert np.allclose(btp.transfer_sizes(one, arr_a, info_a['terms'], 0.05)[:2], (0.03, 0.04))
    assert np.allclose(btp.transfer_sizes(one, arr_a, info_a['terms'], 0.02)[:2], (0.03, 0.0))    # no flat part needed
    try:
        btp.np_binning(dict(meta=dict(config=dict(binning={}))), 'e')
        raise AssertionError('np_binning accepted a file without SR binning')
    except ValueError:
        pass
    # the NPs of the SR fit (b10-nps) on the full tables: a cut between two sizes splits them; what is dropped goes to the flat NP
    size, shift = btp.np_sizes(summ_a)
    largest = size[[k for k in size if '_win_' in k]].max(axis=1).sort_values()
    cut = float(largest.iloc[len(largest) // 2])
    fit = btp.select_nps(info_a, summ_a, min_size=cut)
    assert set(fit['nps']) == set(largest.index[largest >= cut]) and list(fit['normsys']) == [YN]
    assert len(info_a['nps']) == len(largest) and info_a['normsys'][YN] and 'selection' not in info_a       # input unchanged
    for term, f in fit['normsys'][YN].items():
        want = t['flat'] ** 2 + sum(shift.loc[n, term] ** 2 for n in largest.index[largest < cut])
        want += sum(per.get(term, 0.0) ** 2 for name, per in info_a['normsys'].items() if name != YN)
        assert abs(f ** 2 - want) < 1e-12
        names = [m['name'] for m in btp.pyhf_samples(arr_a, fit, term)[0]['modifiers']]
        assert names == [f'staterror_{term}'] + fit['nps'] + [YN]
    # pyhf (if installed): the samples of every term in one valid workspace (a toy signal for the POI)
    try:
        import pyhf
    except ImportError:
        return
    chans, obs = [], []
    fit = btp.select_nps(info_a, summ_a)
    for term in info_a['terms']:
        smp = btp.pyhf_samples(arr_a, fit, term, min_rel=1e-6) + btp.other_samples(arr_a, fit, term)
        tot = np.sum([x['data'] for x in smp], axis=0)
        smp.append(dict(name='floor', data=np.ones_like(tot).tolist(), modifiers=[]))          # no empty bins
        chans.append(dict(name=term, samples=smp))
        obs.append(dict(name=term, data=np.round(tot + 1).tolist()))
    ws = pyhf.Workspace(dict(channels=chans, observations=obs, version='1.0.0',
                             measurements=[dict(name='m', config=dict(poi='mu_RD', parameters=[]))]))
    model = ws.model()
    # the two ratios scale the signals and the parts of the backgrounds, everything else stays
    init, i = np.array(model.config.suggested_init()), model.config.par_slice('mu_RD').start
    up = init.copy()
    up[i] = 1.5
    moved_by = np.sum(model.expected_actualdata(up)) - np.sum(model.expected_actualdata(init))
    sig = sum(np.sum(x['data']) for c in chans for x in c['samples'] if x['name'] == '$D\\tau\\nu$' or x['name'].endswith('_Dtaunu'))
    assert abs(moved_by - 0.5 * sig) < 1e-6 * sig
    assert {'mu_RD', 'mu_RDst', 'mu_Dlnu', 'mu_Dstlnu'} <= set(model.config.parameters) and model.config.npars > 20
    # the yield of D l nu: the correctly reconstructed D l nu and signal, not the backgrounds
    up = init.copy()
    up[model.config.par_slice('mu_Dlnu').start] = 1.2
    own = sum(np.sum(x['data']) for c in chans for x in c['samples'] if x['name'] in ('$D\\tau\\nu$', '$D\\ell\\nu$'))
    assert abs(np.sum(model.expected_actualdata(up)) - np.sum(model.expected_actualdata(init)) - 0.2 * own) < 1e-6 * own
    assert np.isfinite(model.logpdf(model.config.suggested_init(), ws.data(model))).all()


def test_transfer_inputs():
    """b10-transfer: script 7 finds the files of the transfer term by the name of the nominal tuning and checks that they
    belong together; the command itself runs with the committed files of the final tuning (only the loading and the output
    directory are replaced)."""
    import pytest
    pytest.importorskip('uproot')
    import bbbar_templates as btp
    import utilities as util
    W = os.path.join(ROOT, 'BBbkg_weights')
    tag = 'kinematic-3d_CC+WC_run1+run2_nominal_b7_pid2_trim_fdtilt_mx'
    mx, nps = os.path.join(W, f'bbbar_tuning_{tag}.json'), os.path.join(W, f'bbbar_c_nps_{tag}.json')
    if not (os.path.exists(mx) and os.path.exists(nps)):
        pytest.skip('final tuning not committed')
    spec = importlib.util.spec_from_file_location('s7', os.path.join(ROOT, 'scripts', '7_BBbkg_sr_templates.py'))
    s7 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s7)
    files = bio.companion_files(mx)
    alt = files.pop('alternative')
    tr = btp.read_transfer(mx, scan=s7.SCAN, **files)
    assert abs(tr['u'] - 0.92) < 0.005 and abs(tr['D'] - 0.0524) < 1e-4 and tr['size'] == tr['u'] * tr['D']
    for bad, msg in ((dict(files, cc=files['wc'], wc=files['cc']), 'CC-comb-only tuning first'),
                     (dict(files, cc=mx), 'single-region'),
                     (dict(files, v4=files['v4'].replace('_pid2_trim', '_pid2')), 'was made with')):
        with pytest.raises(ValueError, match=msg):
            btp.read_transfer(mx, scan=s7.SCAN, **bad)
    with pytest.raises(ValueError, match='0 rows'):
        btp.scan_distance(s7.SCAN, 'comb > 0.99')
    assert bio.companion_files('other.json') == {}
    sr = {}
    for ch, seed in (('e', 43), ('mu', 44)):
        sr[ch] = tf._cr_samples(None, 'SR', seed, n_comb=1500, n_hadb=600)
        for df in sr[ch].values():
            df['D_M'] = np.random.default_rng(len(df)).uniform(1.80, 1.95, len(df))
            df['B0_recMissM2'] = 2.5 * df['B0_recMissM2'] - 6.0           # the synthetic MissM2 has no low tail
    saved, run = bio.samples_of, s7.run
    out = {}
    try:
        bio.samples_of = lambda region, ch, *a, **kw: (sr[ch] if region == 'SR' else None, None, None)
        with tempfile.TemporaryDirectory() as d:
            s7.run = lambda *a, **kw: out.update(zip(('arrays', 'info', 'summ'), run(*a, out_dir=d, **kw)))
            s7.main(['--tuning', mx, '--alternative', alt, '--nps', nps])
            doc = json.load(open(os.path.join(d, f'bbbar_sr_templates_{tag}.json')))
    finally:
        bio.samples_of, s7.run = saved, run
    t = doc['transfer']
    assert t['size'] == tr['size'] and t['files']['v4'] == os.path.basename(files['v4']) and np.isclose(np.hypot(t['half_difference'], t['flat']), max(t['size'], abs(t['half_difference'])))
    assert doc['nps'][-1] == btp.TRANSFER_NP and len(doc['nps']) == 56
    # the MissM2 tails (b10-tails): every event of the tail counts, overflow included, and only the tail moves
    seen = {}
    for ch in sr:
        for comp in btp.COMPONENTS:
            x = {comp: sr[ch][comp].query(btp.SR_CUTS['win']).copy()}
            bm.tuned_weights(x, mx, 'SR', ch, model=bm.ModelTable(), column='w')
            x, key = x[comp], f'{bio.term_name("SR", "win", ch)}|{comp}'
            w = x[bio.BASE_COL] * x['w']
            for name, sel, size in (('bbbar_missm2_low', x['B0_recMissM2'] < -3.8, 0.05),
                                    ('bbbar_missm2_high', x['B0_recMissM2'] > 7.7, 0.08)):
                d = out['arrays'][f'{key}|delta|{name}']
                seen[name] = seen.get(name, 0) + int(sel.sum())
                assert np.isclose(d.sum(), size * w[sel].sum()) and (d >= 0).all()
            low = out['arrays'][f'{key}|delta|bbbar_missm2_low'].sum(axis=1)
            edges = np.array(doc['terms'][key.split('|')[0]]['edges'][0])
            assert np.all(low[edges[:-1] >= -3.8] == 0)
    assert len(seen) == 2 and min(seen.values()) > 20


def test_wc_tight_check():
    """wctight-check (skeleton step 3, 2026-12-12): 8_BBbkg_wc_tight_check.py applies the frozen tuning to WC-tight
    (every BB event weighted, normalizations 1); blind by default (no data anywhere in the outputs); with data
    (B9) the data yields and projections are added; yields equal base x tuned weight; US Letter PDF."""
    spec = importlib.util.spec_from_file_location('s8', os.path.join(ROOT, 'scripts', '8_BBbkg_wc_tight_check.py'))
    s8 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s8)
    mt = tf.ctx()['mt']
    par = {'N1': 1.1, 'a': -0.3, 'pd_kt': 0.8, 'pd_beta': 0.16}
    samples = {}
    for ch, seed in (('e', 51), ('mu', 52)):
        samples[ch] = tf._cr_samples(None, 'WC-comb', seed, n_comb=1500, n_hadb=400)
        for df in samples[ch].values():
            df['ell_CMS_p'] = np.random.default_rng(len(df)).uniform(0.3, 2.4, len(df))
    with tempfile.TemporaryDirectory() as d:
        y, h = s8.run({ch: {k: v.copy() for k, v in s.items()} for ch, s in samples.items()}, par, 'bl', out_dir=d,
                      plot_dir=d, model_table=mt)
        meta = json.load(open(os.path.join(d, 'bbbar_wctight_bl.json')))
        pdf = open(os.path.join(d, 'bbbar_wctight_bl.pdf'), 'rb').read()
        data = {ch: pd.concat([v for v in s.values() if v is not None and len(v)]).sample(frac=0.25, random_state=1)
                for ch, s in samples.items()}
        yu, hu = s8.run({ch: {k: v.copy() for k, v in s.items()} for ch, s in samples.items()}, par, 'ub', data=data,
                        out_dir=d, plot_dir=d, model_table=mt)
    assert meta['blind'] is True and 'data' not in set(y['component'])
    assert all(v['data'] is None for v in h.values())
    import re
    boxes = re.findall(rb'/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]', pdf)
    assert boxes and all(abs(float(w) - 612) < 1 and abs(float(hh) - 792) < 1 for w, hh in boxes)
    # yields: base x tuned weight of the WC-tight rules (the norms of the tuning do not apply)
    for ch in ('e', 'mu'):
        ref = {k: v.copy() for k, v in samples[ch].items()}
        bm.tuned_weights(ref, par, 'WC-tight', ch, model=mt, column='w')
        for kind, cut in bio.D_INTERVALS:
            for comp, df in ref.items():
                if df is None or not len(df):
                    continue
                x = df.query(cut)
                r = y[(y.channel == ch) & (y.interval == kind) & (y.component == comp)].iloc[0]
                assert abs(r.after - float((x[bio.BASE_COL] * x['w']).sum())) < 1e-9 * max(1.0, r.after)
                assert abs(r.before - float(x[bio.BASE_COL].sum())) < 1e-9 * max(1.0, r.before)
        comb = y[(y.channel == ch) & (y.component == 'bkg_combinatorial')]
        assert (comb.after != comb.before).all()                       # the model acts
    assert set(yu['component']) >= {'data'}
    k = ('e', 'win', 'B0_recMissM2')
    assert hu[k]['data'] is not None and hu[k]['data'].sum() == len(data['e'].query(bio.D_WINDOW))


def test_cut_scan():
    """cutscan (skeleton step 4, 2026-12-12): 9_BBbkg_cut_scan.py evaluates candidate CC-comb cuts on MC: per cut the
    tuning objective with the nominal settings at the tuned point, the SR objective and the propagation give
    sigma_B / B (parameter and c blocks) per channel and together; sigma_sr follows its formula; a failing candidate
    is recorded and the scan goes on."""
    import bbbar_cutscan as bcs
    tun = _tuning()
    s = _samples(n_comb=1500, n_hadb=400)
    with tempfile.TemporaryDirectory() as d:
        nom = tun.run(s, _data(s), PRIORS, 'cs', regions=bio.CR_REGIONS, fit_model='kinematic-3d', out_dir=d,
                      plot_dir=d, model_table=tf.ctx()['mt'], plots=False)[0]
    sr = {}
    for ch, seed in (('e', 61), ('mu', 62)):
        sr[ch] = tf._cr_samples(None, 'SR', seed, n_comb=3000, n_hadb=800)
    for ch in s:
        for r in s[ch]:
            for df in s[ch][r].values():
                rng = np.random.default_rng(len(df) + 3)
                df['combinatorial_prob'] = rng.uniform(0, 1, len(df))
                df['sig_prob'] = (1 - df['combinatorial_prob']) * rng.uniform(0, 1, len(df))
                df['fakeD_prob'] = 0.0
                df['continuum_prob'] = 0.0

    def select(cut):
        return {ch: {r: {k: v.query(cut) for k, v in s[ch][r].items()} for r in s[ch]} for ch in s}
    tight = 'sig_prob>0.52 and fakeD_prob<0.13 and continuum_prob<0.11'
    # cutscan-sig: the grid over all four outputs; None = no sig_prob cut; s >= S skipped; the SR veto appended
    grid = bcs.candidate_cuts([0.15], [0.5], [0.0, 0.5], sig_max=[None, 0.3], sig_min=[None, 0.05, 0.4],
                              sr_veto=tight)
    assert len(grid) == 2 * (2 * 3 - 1)                                # (0.4, 0.3) skipped
    labs = [lab for lab, _ in grid]
    assert sum(lab['sig_max'] is None and lab['sig_min'] is None for lab in labs) == 2
    for lab, cut in grid:
        assert cut.endswith(f'and not ({tight})') and lab['sr_veto']
        assert ('sig_prob<' in cut) == (lab['sig_max'] is not None)
        assert ('sig_prob>0.05' in cut or 'sig_prob>0.4' in cut) == (lab['sig_min'] is not None)
    df0 = s['e']['CC-comb']['bkg_combinatorial']
    for lab, cut in grid:
        q = df0.query(cut)
        assert not q.eval(tight).any()                                   # no SR candidate in a CR
        if lab['sig_max'] is not None:
            assert (q.sig_prob < lab['sig_max']).all()
        if lab['sig_min'] is not None:
            assert (q.sig_prob > lab['sig_min']).all()
    loose_nov = df0.query(bcs.candidate_cuts([0.15], [0.5], [0.0])[0][1])
    loose_v = df0.query(bcs.candidate_cuts([0.15], [0.5], [0.0], sr_veto=tight)[0][1])
    assert len(loose_v) < len(loose_nov) and len(loose_nov) - len(loose_v) == int(loose_nov.eval(tight).sum())
    hi_nov = df0.query(bcs.candidate_cuts([0.15], [0.5], [0.5])[0][1])
    hi_v = df0.query(bcs.candidate_cuts([0.15], [0.5], [0.5], sr_veto=tight)[0][1])
    assert len(hi_v) == len(hi_nov)                                    # K >= 0.48: the veto removes nothing
    cuts = (bcs.candidate_cuts([0.15], [0.5], [0.0, 0.5])
            + bcs.candidate_cuts([0.15], [0.5], [0.0], sig_max=[0.3], sr_veto=tight)
            + [(dict(fakeD_max=0, continuum_max=0, comb_min=2, extra=''), 'combinatorial_prob>2')])
    spec = importlib.util.spec_from_file_location('s9', os.path.join(ROOT, 'scripts', '9_BBbkg_cut_scan.py'))
    s9 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s9)
    old_min, bio.SR_MIN_MC = bio.SR_MIN_MC, 2
    try:
        with tempfile.TemporaryDirectory() as d:
            tab = s9.run(select, cuts, sr, nom, 'cs', out_dir=d, model_table=tf.ctx()['mt'])
            disk = pd.read_csv(os.path.join(d, 'bbbar_cutscan_cs.csv'))
            meta = json.load(open(os.path.join(d, 'bbbar_cutscan_cs.json')))
    finally:
        bio.SR_MIN_MC = old_min
    assert len(disk) == len(tab) and meta['fit_model'] == 'kinematic-3d' and len(meta['cuts']) == 4
    ok = tab[tab.error.fillna('') == '']
    assert set(ok.channel) == {'e', 'mu', 'all'} and len(ok) == 9
    sig = ok[(ok.channel == 'all') & (ok.sig_max == 0.3)].iloc[0]
    ref = ok[(ok.channel == 'all') & (ok.comb_min == 0.0) & ok.sig_max.isna()].iloc[0]
    assert sig['mc_CC-comb_e_combhadB'] < ref['mc_CC-comb_e_combhadB'] and sig['B_SR'] == ref['B_SR']
    assert (ok.sigma_par > 0).all() and (ok.sigma_c > 0).all()
    assert np.allclose(ok.sigma_tot, np.hypot(ok.sigma_par, ok.sigma_c))
    for cut in ok.cut.unique():
        r = ok[ok.cut == cut].set_index('channel')
        assert abs(r.loc['all', 'B_SR'] - r.loc['e', 'B_SR'] - r.loc['mu', 'B_SR']) < 1e-6 * r.loc['all', 'B_SR']
        assert r.loc['all', 'n_fitted'] == len(bio.tuning_settings(nom)['fitted'])
    loose, tighter = (ok[(ok.channel == 'all') & (ok.comb_min == v) & ok.sig_max.isna()].iloc[0]
                      for v in (0.0, 0.5))
    assert loose['mc_CC-comb_e_combhadB'] > tighter['mc_CC-comb_e_combhadB']
    assert loose['B_SR'] == tighter['B_SR']                                     # the SR does not depend on the cut
    bad = tab[tab.cut == 'combinatorial_prob>2']
    assert len(bad) == 1 and bad.error.iloc[0]
    # b7-transfer: D(CC-comb at the cut, SR) and the target in the output, u from the driver's default
    shares = bcs.sr_class_shares(sr)
    want = bcs.distance_columns(select(cuts[0][1]), shares)
    for ch in ('e', 'mu', 'all'):
        r = ok[(ok.cut == cuts[0][1]) & (ok.channel == ch)].iloc[0]
        assert abs(r['D_all'] - want[ch]['D_all']) < 1e-12 and abs(r['transfer'] - s9.U * r['D_all']) < 1e-12
    assert np.allclose(ok.target_linear, ok.sigma_tot + ok.transfer)
    assert np.allclose(ok.target_quadrature, np.hypot(ok.sigma_tot, ok.transfer))
    assert meta['transfer']['u'] == s9.U and meta['transfer']['class_set'] == 'all' and 'u x D' not in meta['left_out']
    # sigma_sr against its formula on a hand-made propagation result
    rng = np.random.default_rng(3)
    C = np.diag([0.04, 0.09])
    terms, mask = {}, {}
    for ch in ('e', 'mu'):
        t = bio.term_name('SR', 'win', ch)
        mask[t] = np.array([True, True, False])
        terms[(t, 'bkg_combinatorial')] = dict(nominal=np.array([10.0, 20.0, 5.0]), Jp=rng.normal(size=(3, 2)),
                                               D=rng.normal(size=(3, 4)))
    prop = dict(setups=[dict(fitted=['N1', 'a'], C=C, terms=terms, mask=mask)])
    rows = {r['channel']: r for r in bcs.sigma_sr(prop, ['e', 'mu'])}
    d = terms[(bio.term_name('SR', 'win', 'e'), 'bkg_combinatorial')]
    g = d['Jp'][:2].sum(axis=0)
    assert abs(rows['e']['sigma_par'] - np.sqrt(g @ C @ g) / 30.0) < 1e-12
    assert abs(rows['e']['sigma_c'] - np.sqrt((d['D'][:2].sum(axis=0) ** 2).sum()) / 30.0) < 1e-12
    assert abs(rows['e+mu']['B_SR'] - 60.0) < 1e-12


def _as_tables(cr, channels, region):
    """Candidates as the classified decay-mode tables of step B2 (bbbar_model.load_classified): the reference
    definition of D (bbbar_model.composition, distance)."""
    out = {}
    for ch in channels:
        for comp, lab, sides in (('bkg_combinatorial', 'comb', ('D', 'ell')), ('bkg_hadronicB_secondaryL', 'hadB', ('D',))):
            df = cr[ch][comp].query(bio.D_WINDOW)
            for side in sides:
                t = pd.DataFrame(dict(sum_w=df[bio.BASE_COL], m_c=df[f'{side}_m_c'], m_class=df[f'{side}_m_class']))
                out[(region, lab, side, 0, f'run1_{ch}_{region}')] = t[t.m_class != 'no_b']
    return out


def test_cut_scan_transfer():
    """b7-transfer (2026-12-21): D(CC-comb at a cut, SR) computed from the candidates equals the step B2 definition
    (bbbar_model.composition + distance) for every class set and channel, sides without an ancestor B left out; its
    MC error and the noise level agree with a bootstrap; the target adds u x D linearly and in quadrature, with one u
    or one per channel; the driver ranks finished CSVs without samples."""
    import contextlib
    import io
    import pytest
    import bbbar_cutscan as bcs
    s = _samples(n_comb=3000, n_hadb=800)
    cr = {ch: {'CC-comb': s[ch]['CC-comb']} for ch in s}
    sr = {ch: tf._cr_samples(None, 'SR', seed, n_comb=2500, n_hadb=900) for ch, seed in (('e', 61), ('mu', 62))}
    rng = np.random.default_rng(7)
    for by in [cr[ch]['CC-comb'] for ch in cr] + [sr[ch] for ch in sr]:
        for comp in ('bkg_combinatorial', 'bkg_hadronicB_secondaryL'):
            df = by[comp]
            df[bio.BASE_COL] = 0.25 * rng.uniform(0.7, 1.3, len(df))                 # PID-like weights
        df = by['bkg_combinatorial']
        df.loc[df.index[::50], 'ell_m_class'] = 'no_b'                               # not in the B2 tables
    got = bcs.distance_columns(cr, bcs.sr_class_shares(sr))
    comp = bm.composition({**_as_tables({ch: cr[ch]['CC-comb'] for ch in cr}, cr, 'CC-comb'),
                           **_as_tables(sr, sr, 'SR')})
    for ch in ('e', 'mu', 'all'):
        for cs in bm.CLASS_SETS:
            assert abs(got[ch][f'D_{cs}'] - bm.distance(comp, 'CC-comb', 'SR', cs, ch)) < 1e-12
        assert got[ch]['D_all'] >= got[ch]['D_no_model'] > 0
    # the MC error of D and its noise level against a bootstrap of the candidates
    base = {'x': cr['e']['CC-comb'], 'y': sr['e']}
    f0 = {k: bcs.class_shares([v])[0] for k, v in base.items()}
    ds, d2 = [], []
    keys = ('bkg_combinatorial', 'bkg_hadronicB_secondaryL')
    for _ in range(300):
        f = {}
        for k, v in base.items():
            f[k] = bcs.class_shares([{c: v[c].iloc[rng.integers(0, len(v[c]), len(v[c]))] for c in keys}])[0]
        ds.append(np.sqrt(((f['x'] - f['y']) ** 2).sum()))
        d2.append((((f['x'] - f0['x']) - (f['y'] - f0['y'])) ** 2).sum())
    assert abs(np.std(ds) / got['e']['D_err_all'] - 1) < 0.2
    assert abs(np.sqrt(np.mean(d2)) / got['e']['D_noise_all'] - 1) < 0.1
    # an unknown class is an error, not a silent zero
    broken = dict(cr['e']['CC-comb'], bkg_combinatorial=cr['e']['CC-comb']['bkg_combinatorial'].assign(D_m_class='xx'))
    with pytest.raises(ValueError, match='unknown model classes'):
        bcs.class_shares([broken])
    # the target: one u, or one per channel (the 'all' row is then the B_SR-weighted sum)
    tab = pd.DataFrame([dict(cut=c, channel=ch, B_SR=b, sigma_tot=sig, D_all=d, D_err_all=0.001, fakeD_max=0.15,
                             continuum_max=0.5, comb_min=0.5, sig_min=lo, sig_max=np.nan, error='')
                        for c, lo, sig, ds_ in (('A', np.nan, 0.010, (0.08, 0.10, 0.085)), ('B', 0.1, 0.030, (0.06, 0.09, 0.07)))
                        for ch, b, d in zip(('e', 'mu', 'all'), (300.0, 100.0, 400.0), ds_)]
                       + [dict(cut='C', channel='all', error='ValueError: x')])
    one = bcs.add_target(tab, 0.5).set_index(['cut', 'channel'])
    assert abs(one.loc[('A', 'all'), 'target_linear'] - (0.010 + 0.5 * 0.085)) < 1e-12
    assert abs(one.loc[('B', 'mu'), 'target_quadrature'] - np.hypot(0.030, 0.045)) < 1e-12
    two = bcs.add_target(tab, dict(e=1.0, mu=2.0)).set_index(['cut', 'channel'])
    assert abs(two.loc[('A', 'mu'), 'transfer'] - 0.20) < 1e-12
    assert abs(two.loc[('A', 'all'), 'transfer'] - (300 * 0.08 + 100 * 0.20) / 400) < 1e-12
    assert np.isnan(two.loc[('C', 'all'), 'transfer']) and 'transfer' not in tab
    with pytest.raises(ValueError, match='u is missing'):
        bcs.add_target(tab, dict(e=1.0))
    with pytest.raises(ValueError, match='rerun script 9'):
        bcs.add_target(tab.drop(columns='D_all'), 1.0)
    best = {k: r['cut'] for k, r in bcs.best_cuts(bcs.add_target(tab, 1.0)).items()}
    assert best == dict(sigma_tot='A', target_quadrature='B', target_linear='A')     # the combination can matter
    # the driver on finished CSVs: parts of a grid, one with a repeated cut
    spec = importlib.util.spec_from_file_location('s9t', os.path.join(ROOT, 'scripts', '9_BBbkg_cut_scan.py'))
    s9 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s9)
    with tempfile.TemporaryDirectory() as d:
        a, b = os.path.join(d, 'a.csv'), os.path.join(d, 'b.csv')
        tab.to_csv(a, index=False)
        tab[tab.cut == 'A'].to_csv(b, index=False)
        for u, combine, first in (('1', 'quadrature', 'B'), ('1', 'linear', 'A')):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                s9.main(['--from-csv', a, b, '--u', u, '--combine', combine])
            out = buf.getvalue()
            assert f'sorted by target_{combine}' in out and f'smallest target_{combine}' in out
            assert out.split(f'smallest target_{combine}')[1].splitlines()[0].endswith(f'at {first}')
            assert out.count('check at the current cut') == 3
        assert sorted(os.listdir(d)) == ['a.csv', 'b.csv']                          # writes nothing
        with pytest.raises(SystemExit):
            s9.main(['--from-csv', a, '--u', '1', '2', '3'])
    assert s9.u_of([1.0, 2.0], ['e', 'mu']) == dict(e=1.0, mu=2.0) and s9.u_of([1.0], ['e', 'mu']) == 1.0
    with pytest.raises(SystemExit):
        s9.main([])


def test_b5_settings():
    """b5-settings (skeleton step 5, 2026-12-12): one settings file (scripts/tools/bbbar_settings.json) gives the
    defaults of 5_BBbkg_tuning.py and the control-region cut of bbbar_io.region_cut; a tuning records its cut and 5b
    refuses a tuning made at another cut; a custom cut reads CC-comb from the raw B0_<ch> trees."""
    import types
    st = bio.read_settings()
    assert st['fit_model'] == 'kinematic-3d' and st['pd_forms'] == ['mx', 'bins']
    assert tuple(st['regions']) == bio.CR_REGIONS and st['channels'] == ['e', 'mu'] and st['runs'] == ['run1', 'run2']
    assert st['fakeD_tilt'] is True and st['tag'].endswith('_fdtilt')      # tilt-nominal (user 2026-12-18)
    with tempfile.TemporaryDirectory() as d:                                  # optional key: absent = off; bool only
        path = os.path.join(d, 'settings.json')
        json.dump({k: x for k, x in st.items() if k != 'fakeD_tilt'}, open(path, 'w'))
        assert bio.read_settings(path)['fakeD_tilt'] is False
        json.dump(dict(st, fakeD_tilt='yes'), open(path, 'w'))
        try:
            bio.read_settings(path)
            raise AssertionError('read_settings accepted fakeD_tilt "yes"')
        except ValueError:
            pass
    region = {'p_max': 1.5, 'cos': [-0.682, 0.8829]}                                          # pid-switch
    lep = dict(mu_eff_table=bio.MU_EFF_TABLE, lepton_twophoton={'e': region, 'mu': region})
    util = types.SimpleNamespace(lgb_comb='fakeD_prob<0.15 and continuum_prob<0.5 and combinatorial_prob>0.5',
                                 lgb_tight='sig_prob>0.52 and fakeD_prob<0.13 and continuum_prob<0.11',
                                 LEPTON_EFF_TWOPHOTON=lep['lepton_twophoton'])
    # the committed cut is the one chosen at B7 (b7-cut, user 2026-12-22), as the scan wrote it (SR veto included)
    new = ('fakeD_prob<0.15 and continuum_prob<0.5 and combinatorial_prob>0.4 and sig_prob>0.05 and not (%s)'
           % util.lgb_tight)
    assert st['comb_cut'] == new and '_b7_pid2' in st['tag']            # a new tag with pid-switch (toys, scans)
    assert bio.region_cut('CC-comb', util) == new and bio.region_cut('SR', util) == util.lgb_tight
    scan = pd.read_csv(os.path.join(ROOT, 'BBbkg_weights', 'bbbar_cutscan_b7_comb-sig.csv'))
    assert new in set(scan['cut'])
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'settings.json')
        json.dump(dict(st, comb_cut=new), open(path, 'w'))
        path0 = os.path.join(d, 'settings_lgb_comb.json')          # the cut before B7: null = utilities.lgb_comb
        json.dump(dict(st, comb_cut=None), open(path0, 'w'))
        old = bio.SETTINGS_JSON
        bio.SETTINGS_JSON = path
        try:
            assert bio.region_cut('CC-comb', util) == new and bio.region_cut('WC-comb', util) == new
            assert bio.region_cut('WC-tight', util) == util.lgb_tight and bio.custom_comb_cut(util)
            bio.check_comb_cut(dict(comb_cut=new, **lep), util)
            for then in (None, util.lgb_comb):                  # an old tuning (lgb_comb) at the new cut: refused
                try:
                    bio.check_comb_cut(dict(comb_cut=then, **lep), util)
                    raise AssertionError('check_comb_cut accepted a tuning at another cut')
                except ValueError:
                    pass
            # CC-comb at a custom cut: the raw B0_<ch> trees with the BDT evaluated (not the *_comb trees)
            seen = {}
            orig = bio._load

            def fake_load(paths, tree, u, uproot):
                seen['tree'], seen['paths'] = tree, paths
                raise RuntimeError('stop')
            bio._load = fake_load
            try:
                for data, want in ((False, 'B0_e'), (True, 'B0_e')):
                    try:
                        bio.load_region('CC-comb', 'run1', 'e', d, os.path.join(d, 'mc_{run}'), util, None, data=data)
                    except RuntimeError:
                        pass
                    assert seen['tree'] == want
                assert seen['paths'][0].endswith(os.path.join('Data', '4S_run1_deimos_1.root'))
            finally:
                bio._load = orig
            bio.SETTINGS_JSON = path0                            # back at lgb_comb
            assert not bio.custom_comb_cut(util) and bio.region_cut('CC-comb', util) == util.lgb_comb
            bio.check_comb_cut(dict(comb_cut=None, **lep), util)
            try:
                bio.check_comb_cut(dict(comb_cut=new, **lep), util)
                raise AssertionError('check_comb_cut accepted a tuning at another cut')
            except ValueError:
                pass
        finally:
            bio.SETTINGS_JSON = old
    # trim (user 2026-12-26): the parameters fixed at their prior centers; a new tag with them
    trim = ['k_d1', 'k_etapipi', 'theta_fakeTracks_e', 'theta_fakeTracks_mu', 'theta', 'r_s', 'nu_nonres']
    assert st['fix'] == trim and '_trim' in st['tag']
    with tempfile.TemporaryDirectory() as d:                                  # optional key: absent = none; a list of names
        path = os.path.join(d, 'settings.json')
        json.dump({k: x for k, x in st.items() if k != 'fix'}, open(path, 'w'))
        assert bio.read_settings(path)['fix'] == []
        for wrong in ('theta', ['theta', 'theta'], [1]):
            json.dump(dict(st, fix=wrong), open(path, 'w'))
            try:
                bio.read_settings(path)
                raise AssertionError(f'read_settings accepted fix {wrong!r}')
            except ValueError:
                pass
    # 5_BBbkg_tuning.py: the CLI defaults come from the settings (stopped before the loading)
    tun = _tuning()
    got = {}

    class Stop(Exception):
        pass

    def fake_load_all(args, model_table, with_data=False):
        got.update(vars(args))
        raise Stop
    drv = types.SimpleNamespace(load_all=fake_load_all)
    tun._driver_5b = lambda: drv
    base = st['tag'][:-len('_fdtilt')]
    for argv, tag, tilt in (([], st['tag'], True), (['--fit-model', 'kinematic-2d'], 'kinematic-2d_CC+WC_run1+run2_fdtilt', True),
                            (['--no-fakeD-tilt'], base, False), (['--fakeD-tilt'], st['tag'], True),
                            (['--no-fakeD-tilt', '--fit-model', 'kinematic-2d'], 'kinematic-2d_CC+WC_run1+run2', False)):
        got.clear()
        try:
            tun.main(argv + ['--no-plots'])
        except Stop:
            pass
        assert got['channels'] == st['channels'] and list(got['regions']) == st['regions']
        assert got['pd_form'] == st['pd_forms'] and got['runs'] == st['runs']
        assert got['fit_model'] == ('kinematic-2d' if 'kinematic-2d' in argv else st['fit_model'])
        assert got['fakeD_tilt'] is tilt and got['tag'] == tag, (argv, got['fakeD_tilt'], got['tag'])
    for argv, want in (([], trim), (['--channels', 'e'], [n for n in trim if n != 'theta_fakeTracks_mu']),
                       (['--regions', 'CC-comb'], trim), (['--fix'] + trim[::-1], trim[::-1]),
                       (['--fix', '--tag', 'full'], []), (['--fix', 'theta', '--tag', 'th'], ['theta'])):
        got.clear()
        try:
            tun.main(argv)
        except Stop:
            pass
        assert got['fix'] == want, (argv, got['fix'])
    for argv, msg in ((['--fix'], '--tag'), (['--fix', 'theta'], '--tag'), (['--fix', 'nix', '--tag', 'x'], 'unknown')):
        got.clear()
        try:
            tun.main(argv)
            raise AssertionError(f'{argv} accepted')
        except SystemExit as err:
            assert msg in str(err) and not got, (argv, err)
    got.clear()
    try:
        tun.main(['--free-pd-p0'])
    except Stop:
        pass
    assert got['pd_form'] is None                              # exp-free with --free-pd-p0 (unchanged)


def test_cc_comb_open_sample():
    """b7-cut (2026-12-22): at a cut other than lgb_comb CC-comb is read from the raw B0_<ch> trees, which contain
    the SR; the binning's reference sample (the open candidates) is then the selected candidates, for data and MC, so
    no CC data outside the control region are used (SR-blind). WC-comb keeps its open sample."""
    import types
    rng = np.random.default_rng(5)
    n = 4000
    raw = pd.DataFrame(rng.dirichlet((1.0, 0.3, 0.5, 1.0), n),
                       columns=['sig_prob', 'fakeD_prob', 'continuum_prob', 'combinatorial_prob'])
    for v in bio.LOAD_COLUMNS:
        raw[v] = rng.uniform(0.2, 1.0, n)
    raw['evt'], raw['chi2'], raw['ell_p'] = rng.integers(0, n // 2, n), rng.uniform(0, 1, n), 1.0

    def bcs(df, features, cut, library=None, **kw):
        d = df.query(cut)
        return d.loc[d.groupby('evt')['chi2'].idxmin()]
    util = types.SimpleNamespace(
        lgb_comb='fakeD_prob<0.15 and continuum_prob<0.5 and combinatorial_prob>0.5', training_variables=[],
        lgb_tight='sig_prob>0.52 and fakeD_prob<0.13 and continuum_prob<0.11', apply_mva_bcs=bcs,
        add_derived_variables=lambda dfs: None,
        apply_pid_corrections=lambda df, run, channel, corr_col_name, n_variations: df.assign(**{corr_col_name: 1.0}))
    orig = bio._load, bio._chunks
    bio._load = lambda paths, tree, u, uproot: raw.copy()
    bio._chunks = lambda paths, tree, u, uproot: (raw.iloc[i:i + 1500].copy() for i in range(0, n, 1500))
    try:
        assert bio.custom_comb_cut(util)
        for data in (False, True):
            sel, opn = bio.load_region('CC-comb', 'run1', 'e', '', '{run}', util, None, data=data)
            assert 0 < len(sel) < len(raw) and not len(sel.query(util.lgb_tight))
            assert list(opn.index) == list(sel.index) and set(opn) == set(bio.LOAD_COLUMNS)
            assert not raw.loc[opn.index].eval(util.lgb_tight).any()
            assert len(bio.load_region('WC-comb', 'run1', 'e', '', '{run}', util, None, data=data)[1]) == raw.evt.nunique()
            assert bio.load_region('CC-comb', 'run1', 'e', '', '{run}', util, None, data=data, open_sample=False)[1] is None
        assert bio.load_region('SR', 'run1', 'e', '', '{run}', util, None, data=True) == (None, None)
    finally:
        bio._load, bio._chunks = orig


def test_chunked_loading():
    """chunk-load (2026-12-23): with open_sample=False the raw trees are read in chunks. On ROOT files with the real
    BDT the selected candidates equal those of the full loading, also when an event is split between two chunks or two
    files, for data and MC, CC-comb and WC-comb."""
    import uproot
    import utilities as util
    rng = np.random.default_rng(12)
    names = list(dict.fromkeys(util.training_variables + list(bio.LOAD_COLUMNS) + [
        'B0_vtxReChi2', 'D_vtxReChi2', 'ell_CMS_p', 'ell_p', 'B0_dr']))
    names = [v for v in names if v != 'p_D_l']                          # derived

    def tree(n, first):
        """n candidates, about 3 per event in consecutive rows; the first event number is `first`."""
        t = {v: rng.normal(0.0, 1.0, n) for v in names}
        t.update(__experiment__=np.full(n, 26, np.int32), __run__=np.ones(n, np.int32),
                 __event__=(first + np.arange(n) // 3).astype(np.int64), __production__=np.ones(n, np.int32),
                 B0_roeMbc_my_mask=rng.uniform(4.9, 5.29, n), B0_roeDeltae_my_mask=rng.uniform(-4.5, 1.5, n),
                 B0_dr=rng.uniform(0.0, 0.11, n), ell_p=rng.uniform(0.3, 4.2, n), B0_vtxReChi2=rng.uniform(0, 5, n),
                 D_vtxReChi2=rng.uniform(0, 5, n), not_used=np.zeros(n))
        return t

    def write(path, first):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with uproot.recreate(path) as f:                                # TTrees, as the ntuples
            for name in ('B0_e', 'B0_wc_e'):
                t = tree(4000, first)
                f.mktree(name, {b: v.dtype for b, v in t.items()})
                f[name].extend(t)

    model = os.path.join(ROOT, 'BDTs', 'LightGBM', 'lgbm_multiclass_v3.txt')
    saved = util._booster, util.apply_pid_corrections, bio.CHUNK_ENTRIES
    booster = saved[0](model)
    util._booster = lambda path: booster
    util.apply_pid_corrections = lambda df, run, channel, corr_col_name, n_variations: df.assign(**{corr_col_name: 1.0})
    # a loose cut on the real BDT outputs, so that several candidates per event pass and the BCS has work to do
    settings, loose = bio.region_cut, 'combinatorial_prob>0.1 and sig_prob>0.01'
    bio.region_cut = lambda region, u, settings=None: loose
    seen = []
    chunks = bio._chunks

    def counted(*args, **kw):
        for df in chunks(*args, **kw):
            seen.append(len(df))
            yield df
    bio._chunks = counted
    try:
        with tempfile.TemporaryDirectory() as d:
            # 4000 candidates per file in groups of 3: the last event of the first MC file goes on in the second one
            write(os.path.join(d, 'mc_run1', 'a.root'), 0)
            write(os.path.join(d, 'mc_run1', 'b.root'), 4000 // 3)
            write(os.path.join(d, 'Data', '4S_run1_deimos_1.root'), 0)
            for region in bio.CR_REGIONS:
                for data in (False, True):
                    args = (region, 'run1', 'e', d, os.path.join(d, 'mc_{run}'), util, uproot)
                    want = bio.load_region(*args, data=data)[0].reset_index(drop=True)
                    for entries in (700, 10 ** 6):
                        bio.CHUNK_ENTRIES = entries
                        seen.clear()
                        got, opn = bio.load_region(*args, data=data, open_sample=False)
                        assert opn is None and len(seen) == ((6 if entries == 700 else 1) * (1 if data else 2)), seen
                        assert 100 < len(got) < 0.6 * sum(seen), (len(got), sum(seen))
                        assert not got.duplicated(['__experiment__', '__run__', '__event__', '__production__']).any()
                        pd.testing.assert_frame_equal(got.reset_index(drop=True), want, rtol=1e-12, atol=0)
                        assert 'not_used' not in got
    finally:
        util._booster, util.apply_pid_corrections, bio.CHUNK_ENTRIES = saved
        bio.region_cut, bio._chunks = settings, chunks


def test_mu_eff_table():
    """pid-switch and mu-dip (2026-12-23): the MC is loaded with both lepton efficiency tables (two-photon at low
    momentum in the inner cos(theta) bins, the other one elsewhere); 5_BBbkg_tuning.py --mu-eff-table Radmumu loads the
    muons with the radiative one everywhere and marks the tag and the config; a tuning made with other lepton tables is refused."""
    import types
    import utilities as util
    tun = _tuning()
    st, seen = bio.read_settings(), {}
    nominal, study = bio.MU_EFF_TABLES
    assert bio.MU_EFF_TABLE == nominal == 'both' and study == util.LEPTON_EFF_SAMPLES['mu'][1]

    class Stop(Exception):
        pass

    def fake_load_all(args, model_table, with_data=False):
        seen.update(tag=args.tag, table=bio.MU_EFF_TABLE)
        raise Stop
    tun._driver_5b = lambda: types.SimpleNamespace(load_all=fake_load_all)
    raw = pd.DataFrame({v: np.linspace(0.2, 1.0, 5) for v in bio.LOAD_COLUMNS})
    u = types.SimpleNamespace(
        lgb_comb='D_M>0', lgb_tight='D_M>0', training_variables=[], add_derived_variables=lambda dfs: None,
        LEPTON_EFF_TWOPHOTON=util.LEPTON_EFF_TWOPHOTON, apply_mva_bcs=lambda df, features, cut, **kw: df,
        apply_pid_corrections=lambda df, corr_col_name, **kw: seen.update(pid=kw) or df.assign(**{corr_col_name: 1.0}))
    # utilities.apply_pid_corrections with a stand-in sysvar: which tables the lepton gets
    tables, saved = {}, (sys.modules.get('sysvar'), util._pid_table, bio._load)

    def add_weights(prefix, df, custom_tables=None, **kw):
        tables[prefix] = custom_tables
        df[f'{prefix}_Weight'] = 1.0
    sys.modules['sysvar'] = types.SimpleNamespace(add_weights_to_dataframe=add_weights, _derive_seed=None)
    local = os.path.join(ROOT, 'MC16_sys_tables', 'MC16_pid_tables')
    util._pid_table = lambda path: pd.read_csv(os.path.join(local, os.path.basename(path))).assign(
        file=os.path.basename(path))
    bio._load = lambda paths, tree, ut, uproot: raw.copy()

    def used(ch):
        """{file: momentum range in the inner cos(theta) bins} of the lepton's efficiency table, and the files of its
        fake-rate tables; in the two outer cos(theta) bins it has to be the second sample alone"""
        util.apply_pid_corrections(raw.copy(), run='run2', channel=ch, n_variations=0, **(
            {k: v for k, v in seen['pid'].items() if k == 'lepton_eff'}))
        lep = tables.pop('ell_BFbrems' if ch == 'e' else 'ell')
        eff = lep.pop((11, 11) if ch == 'e' else (13, 13))
        assert not eff.duplicated(['p_min', 'cosTheta_min', 'charge_min']).any()
        outer = (eff['cosTheta_min'] < -0.7) | (eff['cosTheta_max'] > 0.9)
        assert list(eff[outer]['file'].unique()) == [f"{ch}_efficiency_run2_{util.LEPTON_EFF_SAMPLES[ch][1]}.csv"]
        eff = eff[~outer]
        return ({f: (g['p_min'].min(), g['p_max'].max()) for f, g in eff.groupby('file')},
                sorted(t['file'].iloc[0] for t in lep.values()))
    try:
        for argv, table, tag in (([], nominal, st['tag']), (['--mu-eff-table', study], study, st['tag'] + '_muRad'),
                                 (['--tag', 'x_muRad'], nominal, 'x_fdtilt')):
            try:
                tun.main(argv + ['--no-plots'])
            except Stop:
                pass
            assert seen['tag'] == tag and seen['table'] == table, (argv, seen)
            bio.load_region('WC-comb', 'run1', 'mu', '', '{run}', u, None)
            assert seen['pid'].get('lepton_eff', nominal) == table and ('lepton_eff' in seen['pid']) == (table == study)
            want = ({'mu_efficiency_run2_TwophotonMumu.csv': (0.6, 1.5), 'mu_efficiency_run2_Radmumu.csv': (1.5, 4.5)}
                    if table == nominal else {'mu_efficiency_run2_Radmumu.csv': (0.6, 4.5)})
            assert used('mu') == (want, ['K_mu_fake_run2.csv', 'pi_mu_fake_run2.csv'])
            bio.load_region('WC-comb', 'run1', 'e', '', '{run}', u, None)       # the study changes the muons only
            assert 'lepton_eff' not in seen['pid']
            assert used('e') == ({'e_efficiency_run2_TwophotonEe.csv': (0.3, 1.5),
                                  'e_efficiency_run2_Bhabha.csv': (1.5, 4.5)}, ['K_e_fake_run2.csv', 'pi_e_fake_run2.csv'])
            region = json.loads(json.dumps(util.LEPTON_EFF_TWOPHOTON))
            other = [dict(region, mu=dict(region['mu'], **x)) for x in ({'p_max': 1.8}, {'cos': [-0.866, 0.9563]})]
            for made, at, word in ((nominal, region, 'study'), (study, region, 'study'), (None, None, 'rerun'),
                                   ('TwophotonMumu', None, 'rerun'), (nominal, other[0], 'rerun'),
                                   (nominal, other[1], 'rerun')):
                ts = dict(comb_cut=st['comb_cut'], mu_eff_table=made, lepton_twophoton=at)
                try:
                    bio.check_comb_cut(ts, u)
                    assert (made, at) == (table, region), (made, at)
                except ValueError as err:
                    assert (made, at) != (table, region) and word in str(err), (made, at, err)
    finally:
        bio.MU_EFF_TABLE = nominal
        bio._load, util._pid_table = saved[2], saved[1]
        if saved[0] is None:
            sys.modules.pop('sysvar', None)
        else:
            sys.modules['sysvar'] = saved[0]


def test_old_tunings_refused():
    """pid-switch (2026-12-23): 5_BBbkg_tuning.py records the lepton ID tables in the config; tunings made before (the
    committed ones of b7-cut) are refused by the scripts that load samples, before the loading; script 7 refuses an
    alternative tuning or a 5b NP file made with other lepton ID tables than the nominal tuning."""
    import types
    import pytest
    pytest.importorskip('uproot')
    import bbbar_templates as btp
    import utilities as util

    def script(name):
        spec = importlib.util.spec_from_file_location('drv_' + name[:2].strip('_'), os.path.join(ROOT, 'scripts', name))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    tun, seen = _tuning(), {}
    tun._driver_5b = lambda: types.SimpleNamespace(load_all=lambda args, mt, with_data: ({}, {}, {}, util))
    tun.run = lambda *a, extra_config, **kw: seen.update(json.loads(json.dumps(extra_config)))
    saved = bio.read_continuum_priors
    bio.read_continuum_priors = lambda *a, **kw: {}
    try:
        for argv, ok in (([], True), (['--mu-eff-table', 'Radmumu'], False)):
            tun.main(argv)
            assert seen['mu_eff_table'] == ('both' if ok else 'Radmumu')
            assert seen['lepton_twophoton'] == util.LEPTON_EFF_TWOPHOTON
            bio.MU_EFF_TABLE = bio.MU_EFF_TABLES[0]                  # a later script loads the nominal tables
            if ok:
                bio.check_comb_cut(seen, util)
                new = dict(seen)
            else:
                with pytest.raises(ValueError, match='study'):
                    bio.check_comb_cut(seen, util)
    finally:
        bio.read_continuum_priors, bio.MU_EFF_TABLE = saved, bio.MU_EFF_TABLES[0]
    base = os.path.join(ROOT, 'BBbkg_weights', 'bbbar_{}_kinematic-3d_{}_run1+run2_nominal_b7_fdtilt{}.json')
    mx, bins = (base.format('tuning', 'CC+WC', f) for f in ('_mx', '_bins'))
    nps = base.format('c_nps', 'CC+WC', '_mx')
    if not all(os.path.exists(p) for p in (mx, bins, nps)):
        return
    for name, argv in (('5b_BBbkg_c_propagation.py', ['--tuning', mx]), ('8_BBbkg_wc_tight_check.py', ['--tuning', mx]),
                       ('7_BBbkg_sr_templates.py', ['--tuning', mx, '--alternative', bins, '--nps', nps]),
                       ('9_BBbkg_cut_scan.py', ['--tuning', mx]), ('12_BBbkg_v3_projections.py', ['--tuning', mx]),
                       ('13_BBbkg_cross_prediction.py', ['--cc', base.format('tuning', 'CC', ''),
                                                         '--wc', base.format('tuning', 'WC', '')])):
        with pytest.raises(ValueError, match='pid-switch'):
            script(name).main(argv)
    doc = {k: json.load(open(p)) for k, p in (('mx', mx), ('bins', bins), ('nps', nps))}
    lep = {k: new[k] for k in ('mu_eff_table', 'lepton_twophoton')}

    def now(d):
        return dict(d, config=dict(d['config'], **lep))
    btp.check_inputs(doc['mx'], doc['bins'], doc['nps'])
    with pytest.raises(ValueError, match='mu_eff_table .*rerun 5b'):
        btp.check_inputs(now(doc['mx']), now(doc['bins']), doc['nps'])
    btp.check_inputs(now(doc['mx']), now(doc['bins']), dict(doc['nps'], meta=now(doc['nps']['meta'])))
    with pytest.raises(ValueError, match='mu_eff_table'):
        bm.pd_form_shift({}, now(doc['mx']), doc['bins'], 'SR', 'e')
    # the same muon table, another region of the two-photon sample: refused as well
    other = {'lepton_twophoton': dict(lep['lepton_twophoton'], mu={'p_max': 1.5, 'cos': [-0.866, 0.9563]})}
    with pytest.raises(ValueError, match='lepton_twophoton .*rerun 5b'):
        btp.check_inputs(now(doc['mx']), now(doc['bins']), dict(doc['nps'], meta=dict(
            doc['nps']['meta'], config=dict(now(doc['nps']['meta'])['config'], **other))))
    with pytest.raises(ValueError, match='lepton_twophoton'):
        bm.pd_form_shift({}, now(doc['mx']), dict(doc['bins'], config=dict(now(doc['bins'])['config'], **other)), 'SR', 'e')
    # 5b on a tuning made now writes the tables of the tuning into the NP file
    c5b, made = script('5b_BBbkg_c_propagation.py'), {}
    c5b.load_all = lambda args, model_table: ({}, {}, {}, util)
    c5b.run_pipeline = lambda *a, extra_config, **kw: made.update(extra_config)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'bbbar_tuning_now.json')
        json.dump(dict(doc['mx'], config=dict(now(doc['mx'])['config'], comb_cut=new['comb_cut'])), open(path, 'w'))
        c5b.main(['--tuning', path])
    assert {k: made[k] for k in lep} == lep


def test_5b_relinearize():
    """5b-relin (user 2026-12-12): 5b linearizes at the tuning's fitted values by default (theta0 = tuned, nu_nonres
    included, held), at the start values with linearize_at='start'; the priors keep their centres; the validation
    refits are compared with a reference refit at z = 0, so they close at a point that is not the prior centre."""
    tun = _tuning()
    s = _samples(n_comb=1500, n_hadb=400)
    data = _data(s)
    with tempfile.TemporaryDirectory() as d:
        doc = tun.run(s, data, PRIORS, 'rl', regions=bio.CR_REGIONS, fit_model='kinematic-3d', out_dir=d,
                      plot_dir=d, model_table=tf.ctx()['mt'], plots=False)[0]
    ts = bio.tuning_settings(doc)
    tuned = ts['tuned']
    assert set(tuned) == set(doc['parameters']) and 'nu_nonres' in tuned and 'nu_nonres' not in ts['fitted']
    moved = [n for n in ts['fitted'] if abs(tuned[n] - bm.PARAMETERS.get(n, {'start': tuned[n]})['start']) > 1e-3]
    assert moved, 'the synthetic tuning moved no parameter'
    for ch, seed in (('e', 47), ('mu', 48)):
        s[ch]['SR'] = tf._cr_samples(None, 'SR', seed, n_comb=1500, n_hadb=400)
    spec = importlib.util.spec_from_file_location('drv5b', os.path.join(ROOT, 'scripts', '5b_BBbkg_c_propagation.py'))
    drv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(drv)
    old_min, bio.SR_MIN_MC = bio.SR_MIN_MC, 2
    out = {}
    try:
        for at in ('tuned', 'start'):
            with tempfile.TemporaryDirectory() as d:
                prop, nps, summ = drv.run_pipeline(s, 'rl', validate=2, model_table=tf.ctx()['mt'], out_dir=d,
                                                   tuning=doc, linearize_at=at)
                np_doc = json.load(open(os.path.join(d, 'bbbar_c_nps_rl.json')))
                val = pd.read_csv(os.path.join(d, 'bbbar_c_nps_rl_validation_e+mu.csv'))
            out[at] = (prop, np_doc, summ, val)
        try:
            drv.run_pipeline(s, 'x', model_table=tf.ctx()['mt'], tuning=doc, linearize_at='elsewhere')
            raise AssertionError('linearize_at accepted an unknown point')
        except ValueError:
            pass
    finally:
        bio.SR_MIN_MC = old_min
    th_t = out['tuned'][0]['setups'][0]['theta0']
    th_s = out['start'][0]['setups'][0]['theta0']
    for n, v in tuned.items():
        assert abs(th_t[n] - v) < 1e-12, n
    for n in moved:
        assert abs(th_s[n] - bm.PARAMETERS[n]['start']) < 1e-12, n
    assert out['tuned'][1]['meta']['config']['linearize_at'] == 'tuned'
    assert out['start'][1]['meta']['config']['linearize_at'] == 'start'
    # the SR nominal is the model at the linearization point: it differs between the two
    y_t = out['tuned'][2].set_index('term')['comb_hadB_yield']
    y_s = out['start'][2].set_index('term')['comb_hadB_yield']
    assert (abs(y_t / y_s - 1) > 1e-4).any()
    # validation closes at the tuned point (reference refit at z = 0)
    v = out['tuned'][3]
    assert len(v) == 2 and (v['max_dtheta_diff'] <= 0.2 * v['max_dtheta_lin'] + 1e-6).all(), v
    assert (v['sr_miss_rel_diff'] < 0.2).all(), v
    vs = out['start'][3]
    assert (vs['ref_max_shift'] < 1e-6).all(), vs                     # at the prior centre the reference is theta0
    # 5b-relin-run: the validation recentres the prior at theta0, so the reference refit returns the tuned point too
    assert (v['ref_max_shift'] < 1e-4).all(), v


def test_v1_toys():
    """v1-toys (ladder V1, user 2026-12-13): 10_BBbkg_toys.py fits Poisson toys of the tuning objective at the tuned
    point with the prior measurements drawn around it; toy k is the same whatever the job split; the merge checks
    for overlapping jobs and evaluates the V1 pull and V2 deviance criteria; the prior draws have the prior's
    covariance and move a quadratic prior's minimum by A^-1 u; the template fluctuation (toy-fluct) has the fit's
    extra variance and gives a deviance reference of about the number of bins."""
    spec = importlib.util.spec_from_file_location('s10', os.path.join(ROOT, 'scripts', '10_BBbkg_toys.py'))
    s10 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s10)
    tun = _tuning()
    s = _samples(n_comb=1500, n_hadb=400)
    data = _data(s)
    with tempfile.TemporaryDirectory() as d:
        doc = tun.run(s, data, PRIORS, 'ty', regions=bio.CR_REGIONS, fit_model='kinematic-3d', out_dir=d,
                      plot_dir=d, model_table=tf.ctx()['mt'], plots=False)[0]
    mt = tf.ctx()['mt']
    obj = s10.build_objective(s, doc, bm.ModelWeights(mt))
    ts = bio.tuning_settings(doc)
    assert obj.fitted[0] == 'nu_nonres' and obj.fitted[1:] == ts['fitted']
    for n, v in ts['tuned'].items():
        assert abs(obj.theta0[n] - v) < 1e-12
    # prior draws: covariance A (prior half-Hessian) over the prior-constrained parameters, none for free ones
    rng = np.random.default_rng(5)
    at = dict(obj.theta0)
    A = obj.prior_half_hessian(at)
    U = []
    for _ in range(3000):
        u = obj.toy_prior_shift(rng, at)
        U.append([u[n] for n in obj.fitted])
    U = np.array(U)
    for i, n in enumerate(obj.fitted):
        if not np.isfinite(A[i, i]) or A[i, i] == 0:
            assert np.all(U[:, i] == 0), n
        else:
            assert abs(U[:, i].var() / A[i, i] - 1) < 0.1, (n, U[:, i].var(), A[i, i])
    # the draw of a toy does not depend on an earlier toy's tilt (Cholesky factor, not an eigen basis)
    ua = obj.toy_prior_shift(np.random.default_rng([1, 1]), at)
    obj.recentre_prior(at, shift=obj.toy_prior_shift(np.random.default_rng([1, 0]), at))
    ub = obj.toy_prior_shift(np.random.default_rng([1, 1]), at)
    obj.recentre_prior(False)
    assert max(abs(ua[n] - ub[n]) for n in ua) == 0.0
    # a drawn tilt moves the minimum of the prior alone by A^-1 u (quadratic priors: theta_qq, k_d1)
    u = obj.toy_prior_shift(np.random.default_rng(9), at)
    obj.recentre_prior(at, shift=u)
    for n in ('k_d1', 's_gap') + tuple(x for x in obj.fitted if x.startswith('theta_qq')):
        if n not in obj.fitted:
            continue
        i = obj.fitted.index(n)
        grid = at[n] + np.linspace(-5, 5, 20001) / np.sqrt(A[i, i])
        vals = [obj.prior(dict(at, **{n: g})) for g in grid]
        best = grid[int(np.argmin(vals))]
        assert abs(best - (at[n] + u[n] / A[i, i])) < 2e-3 / np.sqrt(A[i, i]) + 1e-9, n   # diagonal A for these
    obj.recentre_prior(False)
    # toy-fluct (user 2026-12-14): the template fluctuation has the fit's extra variance; without it the draw is the
    # old Poisson one; at the true point the mean deviance of fluctuated toys is about the number of bins (the
    # Barlow-Beeston-lite deviance is then a chi2), of plain Poisson toys clearly less (the old, too low reference)
    nu0, sig = obj.nu(at), bf.toy_extra_sigma(obj, at)
    for t in obj.terms:
        v = obj.variance(t, nu0[t.name], at) - nu0[t.name]
        assert np.allclose(sig[t.name] ** 2, np.maximum(v, 0), rtol=1e-12, atol=1e-12) and sig[t.name].max() > 0
    r_old = np.random.default_rng([3, 0])
    old = {t: r_old.poisson(np.clip(v, 0, None)).astype(float) for t, v in nu0.items()}
    new = bf.toy_data(nu0, np.random.default_rng([3, 0]))
    assert all(np.array_equal(old[t], new[t]) for t in old)
    t0 = obj.terms[0].name
    m = obj.mask[t0] & (nu0[t0] > 5)
    cnt = np.array([bf.toy_data({t0: nu0[t0]}, np.random.default_rng([4, k]), sig)[t0] for k in range(4000)])
    ratio = cnt[:, m].var(axis=0).sum() / (nu0[t0][m] + sig[t0][m] ** 2).sum()
    assert abs(ratio - 1) < 0.03, ratio
    mean_dev = {}
    for fl in (False, True):
        devs = [obj.deviance_terms(at, bf.toy_data(nu0, np.random.default_rng([6, k]), sig if fl else None))
                for k in range(300)]
        mean_dev[fl] = {t.name: np.mean([x[t.name] for x in devs]) / obj.mask[t.name].sum() for t in obj.terms}
    for t in obj.terms:
        assert 0.95 < mean_dev[True][t.name] < 1.15 and mean_dev[False][t.name] < 0.9, (t.name, mean_dev)
    with tempfile.TemporaryDirectory() as d:
        t1 = s10.run_job(s, doc, 0, 3, tag='ty', out_dir=d, model_table=mt)
        t2 = s10.run_job(s, doc, 3, 2, tag='ty', out_dir=d, model_table=mt)
        t_one = s10.run_job(s, doc, 1, 1, tag='single', out_dir=d, model_table=mt)
        r1 = t1[t1.toy == 1].iloc[0]
        r_one = t_one.iloc[0]
        for c in [c for c in t1.columns if c.startswith('value_')]:
            assert abs(r1[c] - r_one[c]) < 1e-6 * max(1.0, abs(r1[c])), c        # same toy whatever the split
        assert len(set(t1.toy) | set(t2.toy)) == 5
        pulls, dev, verdict = s10.merge(doc, tag='ty', out_dir=d, plot_dir=d, plots=True)
        assert os.path.exists(os.path.join(d, 'bbbar_toys_ty.pdf'))
        meta = json.load(open(os.path.join(d, 'bbbar_toys_ty.json')))
        assert meta['n_toys'] == 5 and meta['missing_indices'] == []
        assert meta['templates'].startswith('fluctuated') and 'toy-fluct' in meta['decisions']
        assert set(pulls.parameter) == set(obj.fitted) and (pulls.n <= 5).all()
        assert set(dev.term) == {t.name for t in obj.terms}
        assert dev.p_value.between(0, 1).all()
        r = pulls.set_index('parameter')
        for n in obj.fitted:
            x = pd.concat([t1, t2])
            x = x[x.valid.astype(bool)][f'pull_{n}'].dropna()
            if len(x) > 1:
                assert abs(r.loc[n, 'mean'] - x.mean()) < 1e-12 * max(1.0, abs(x.mean())) and \
                    abs(r.loc[n, 'width'] - x.std(ddof=1)) < 1e-12 * max(1.0, x.std(ddof=1))
        # an overlapping job stops the merge
        s10.run_job(s, doc, 4, 1, tag='ty', out_dir=d, model_table=mt)
        try:
            s10.merge(doc, tag='ty', out_dir=d, plot_dir=d, plots=False)
            raise AssertionError('merge accepted overlapping jobs')
        except ValueError as err:
            assert 'twice' in str(err)
    assert getattr(obj, '_prior_tilt', None) is None


def test_profile_scans():
    """scans (ladder V2, 2026-12-13): bbbar_scans.evaluate on constructed profiles (parabola passes with sigma 1;
    a wider one, a second lower minimum, a non-monotone side fail; a side cut by a limit is flagged, not judged),
    and scan_side on the synthetic tuning: the objective reproduces the tuning's deviance at the tuned point, the
    scanned parameter is held, Delta >= 0 near the minimum."""
    import bbbar_scans as bsc
    ks = np.array(bsc.SCAN_SIGMAS)

    def prof(name, f, sides=('lo', 'hi'), n_lo=None):
        rows = []
        for side in sides:
            kk = -ks if side == 'lo' else ks
            if side == 'lo' and n_lo is not None:
                kk = kk[:n_lo]
            rows += [dict(parameter=name, side=side, k=k, x=k, deviance=f(k), delta=f(k), valid=True) for k in kk]
        return rows
    pts = pd.DataFrame(prof('par', lambda k: k ** 2) + prof('wide', lambda k: (k / 1.5) ** 2)
                       + prof('twomin', lambda k: k ** 2 - 5.0 * np.exp(-((k - 2.0) / 0.3) ** 2))
                       + prof('limit', lambda k: k ** 2 if k > 0 else 0.1 * k ** 2, n_lo=2)
                       + prof('farlimit', lambda k: k ** 2 if k > 0 else 0.1 * k ** 2, n_lo=7))
    doc = dict(parameters={n: dict(value=0.0, error=1.0) for n in ('par', 'wide', 'twomin', 'limit', 'farlimit')},
               status=dict(limits={}))
    s = bsc.evaluate(pts, doc).set_index('parameter')
    assert s.loc['par', 'passed'] and abs(s.loc['par', 'sigma_lo'] - 1) < 1e-9 and abs(s.loc['par', 'sigma_hi'] - 1) < 1e-9
    assert not s.loc['wide', 'passed'] and abs(s.loc['wide', 'sigma_hi'] - 1.5) < 1e-9
    assert not s.loc['twomin', 'passed'] and s.loc['twomin', 'lower_minimum'] and not s.loc['twomin', 'monotone']
    assert s.loc['limit', 'limit_lo'] and not s.loc['limit', 'limit_hi'] and s.loc['limit', 'passed']
    v = bsc.verdict(s.reset_index())
    # a limit side that got past 1 + tol with Delta < 1 is already too wide: judged, fails
    assert not s.loc['farlimit', 'limit_lo'] and not s.loc['farlimit', 'passed']
    assert set(v['v2_failed']) == {'wide', 'twomin', 'farlimit'} and v['lower_minimum'] == ['twomin']
    assert v['v2_limit_reported'] == [] and not s.loc['wide', 'limit_reported']
    # scan-limit-rule (user 2026-12-19): at a limit in the tuning, failing only the width -> reported, not judged;
    # a lower minimum at a limit still fails; near a limit is not enough
    doc2 = dict(doc, parameters=dict(doc['parameters'], wide=dict(value=0.0, error=1.0, at_limit=True),
                                     twomin=dict(value=0.0, error=1.0, at_limit=True),
                                     farlimit=dict(value=0.0, error=1.0, near_limit=True)))
    s2 = bsc.evaluate(pts, doc2).set_index('parameter')
    assert s2.loc['wide', 'limit_reported'] and not s2.loc['wide', 'passed']
    assert not s2.loc['twomin', 'limit_reported'] and not s2.loc['farlimit', 'limit_reported']
    v2 = bsc.verdict(s2.reset_index())
    assert v2['v2_limit_reported'] == ['wide'] and set(v2['v2_failed']) == {'twomin', 'farlimit'}
    assert not v2['v2_profiles_passed'] and v2['v2_failed_at_limit'] == ['twomin', 'farlimit']
    s3 = bsc.evaluate(pts[pts.parameter.isin(['par', 'wide', 'limit'])], doc2)
    v3 = bsc.verdict(s3)
    assert v3['v2_profiles_passed'] and v3['v2_failed'] == [] and v3['v2_limit_reported'] == ['wide']
    assert bsc.scan_points(1.0, 0.5, 'lo', (0.2, None)) == [(-0.25, 0.875), (-0.5, 0.75), (-0.75, 0.625),
                                                          (-1.0, 0.5), (-1.25, 0.375), (-1.5, 0.25)]
    # a real side scan on the synthetic tuning
    tun = _tuning()
    smp = _samples(n_comb=1500, n_hadb=400)
    data = _data(smp)
    mt = tf.ctx()['mt']
    with tempfile.TemporaryDirectory() as d:
        doc = tun.run(smp, data, PRIORS, 'ty', regions=bio.CR_REGIONS, fit_model='kinematic-3d', out_dir=d,
                      plot_dir=d, model_table=mt, plots=False)[0]
    obj = bio.tuning_objective(smp, doc, bm.ModelWeights(mt))
    dat = bsc.data_hists(obj, data)
    ref = bsc.reference_deviance(obj, dat)
    # the tuning's own objective: BB-lite sum w^2 frozen at the tuning's start values (tuning-objective)
    assert abs(ref - doc['status']['deviance']) < 1e-9 * abs(ref), (ref, doc['status']['deviance'])
    p = doc['parameters']['theta']
    tab = bsc.scan_side(obj, dat, 'theta', 'hi', p['value'], p['error'], limits=bsc.tuning_limits(doc), ref=ref,
                        sigmas=(0.5, 1.0))
    assert list(tab.k) == [0.5, 1.0] and np.allclose(tab.value_theta, tab.x)
    assert (tab.delta > -bsc.LOWER_MIN_TOL).all() and tab.delta.iloc[1] > tab.delta.iloc[0]
    # batch-jobs rule (user 2026-12-19): a side split into chunks; a later chunk starts from the HESSE prediction
    import bbbar_b2luigi as bbl
    assert bbl.per_job_for(200, bbl.SEC_PER_TOY) == 2 and bbl.per_job_for(1000, 665) == 4      # jobs, then time
    assert bbl.per_job_for(50, 665) == 1 and bbl.per_job_for(651, bbl.SEC_PER_SCAN_POINT) == 5  # 1 h incl. overhead
    assert 'WARNING' not in bbl.job_plan_message(130, 5, bbl.SEC_PER_SCAN_POINT, 's', 'scan point')
    assert 'longer than 1 h' in bbl.job_plan_message(112, 6, bbl.SEC_PER_SCAN_POINT, 's', 'scan point')
    with tempfile.TemporaryDirectory() as w:      # a rerun keeps the first submission's value; --dry-run records nothing
        assert bbl.remembered_per_job(w, None, lambda: 7, looking=True) == 7 and not os.listdir(w)
        assert bbl.remembered_per_job(w, None, lambda: 5) == 5
        assert bbl.remembered_per_job(w, None, lambda: 9) == 5 and bbl.remembered_per_job(w, 3, lambda: 9) == 3
        assert bbl.remembered_per_job(w, None, lambda: 9) == 3
    assert 'WARNING' not in bbl.job_plan_message(100, 2, bbl.SEC_PER_TOY, 's', 'toy')
    assert 'fewer than 100' in bbl.job_plan_message(40, 5, bbl.SEC_PER_TOY, 's', 'toy')
    assert 'longer than 1 h' in bbl.job_plan_message(8, 25, bbl.SEC_PER_TOY, 's', 'toy')
    assert 'CPU limit' in bbl.job_plan_message(8, 25, bbl.SEC_PER_TOY, 's', 'toy')
    lims = bsc.tuning_limits(doc)
    pts = bsc.scan_points(p['value'], p['error'], 'hi', lims.get('theta'), (0.5, 1.0, 1.5))
    full = bsc.scan_side(obj, dat, 'theta', 'hi', p['value'], p['error'], limits=lims, ref=ref, points=pts)
    assert bsc.n_chunks(3, 2) == 2 and bsc.chunk_points(pts, 2, 1) == pts[2:]
    c0 = bsc.scan_side(obj, dat, 'theta', 'hi', p['value'], p['error'], limits=lims, ref=ref,
                       points=bsc.chunk_points(pts, 2, 0))
    st = bsc.conditional_start(doc, 'theta', pts[2][1], obj.fitted, lims)
    c1 = bsc.scan_side(obj, dat, 'theta', 'hi', p['value'], p['error'], limits=lims, ref=ref,
                       points=bsc.chunk_points(pts, 2, 1), start=st)
    got = pd.concat([c0, c1], ignore_index=True)
    assert list(got.k) == list(full.k) and np.allclose(got.delta.iloc[:2], full.delta.iloc[:2], atol=1e-9)
    assert abs(got.delta.iloc[2] - full.delta.iloc[2]) < 2e-3, (got.delta, full.delta)
    # the prediction: theta^_j + rho_jp sigma_j z, the scanned parameter at x, inside the limits
    names = doc['correlation']['names']
    z = (pts[2][1] - p['value']) / p['error']
    for j in obj.fitted:
        if j == 'theta' or j not in names:
            continue
        want = doc['parameters'][j]['value'] + doc['correlation']['matrix'][names.index(j)][names.index('theta')] * \
            doc['parameters'][j]['error'] * z
        lo, hi = lims.get(j, (None, None))
        want = min(max(want, lo if lo is not None else -np.inf), hi if hi is not None else np.inf)
        assert abs(st[j] - want) < 1e-12, j
    assert st['theta'] == pts[2][1]


def test_quasi_likelihood():
    """bb-bias / quasi-likelihood (user 2026-12-16): the synthetic tuning fits with estimator 'quasi' by default
    (settings), the iteration converges and is recorded (status, config; tuning_objective reads it back, a tuning
    JSON without it reads as 'deviance'); at the result the Gauss-Newton step (sum J (n - nu) / V(theta)) is zero;
    at the true parameters the mean data score over fluctuated toys is zero for the quasi-likelihood sum and not
    for the profiled Barlow-Beeston-lite deviance (the bias found 2026-12-15); the 'deviance' estimator still runs
    the single fit; quasi_terms and minuit_fit(ql_iterate=False) refuse to run without a held variance."""
    import copy
    assert bio.read_settings()['estimator'] == 'quasi'
    tun = _tuning()
    smp = _samples(n_comb=1500, n_hadb=400)
    data = _data(smp)
    mt = tf.ctx()['mt']
    with tempfile.TemporaryDirectory() as d:
        doc = tun.run(smp, data, PRIORS, 'ty', regions=bio.CR_REGIONS, fit_model='kinematic-3d', out_dir=d,
                      plot_dir=d, model_table=mt, plots=False)[0]
    st = doc['status']
    assert doc['config']['estimator'] == 'quasi' and st['estimator'] == 'quasi'
    assert st['ql_converged'] and 2 <= st['ql_iterations'] <= bf.QL_MAX_ITER and st['ql_shift'] < bf.QL_TOL, st
    assert st['valid'] and st['usable'], st['reasons']
    # the goodness of fit is the Barlow-Beeston-lite deviance: the per-term values plus the prior
    dev_terms = sum(v['deviance_after'] for v in doc['terms'].values())
    assert abs(dev_terms + st['prior_penalty'] - st['gof_deviance']) < 1e-6 * st['gof_deviance']
    assert abs(st['gof_deviance'] - st['deviance']) > 1.0          # the quasi sum is a different number
    obj = bio.tuning_objective(smp, doc, bm.ModelWeights(mt))
    assert obj.estimator == 'quasi'
    old = copy.deepcopy(doc)
    old['config'].pop('estimator')
    assert bio.tuning_settings(old)['estimator'] == 'deviance'
    dat = bio.data_histograms(obj, data)
    # the Gauss-Newton step at the result (the parameters not on a limit)
    lims = bf.default_limits(obj)

    def on_limit(n):
        v, e = doc['parameters'][n]['value'], doc['parameters'][n]['error']
        return any(b is not None and abs(v - b) < 0.01 * max(e, 1e-12) for b in lims.get(n, (None, None)))
    sub = copy.copy(obj)
    sub.fitted = [n for n in obj.fitted if not on_limit(n) and not doc['parameters'][n]['fixed']]
    dx = sub.gn_step(sub.vector(obj.theta0), dat)
    sd = np.sqrt(np.diag(np.linalg.inv(sub.fisher(obj.theta0))))
    assert np.abs(dx / sd).max() < 0.01, dict(zip(sub.fitted, np.round(dx / sd, 4)))
    # mean data score at the truth (the tuned point) over toys with fluctuated templates
    at = dict(obj.theta0)
    nu0 = obj.nu(at)
    sig = bf.toy_extra_sigma(obj, at)
    names = ['N1', 'norm_fakeD_CC-comb_e', 'theta_qq_CC-comb_e', 'a']

    def data_part(est, p, dd):
        return sum((obj.quasi_terms(p, dd) if est == 'quasi' else obj.deviance_terms(p, dd)).values())
    G = {'quasi': [], 'deviance': []}
    for k in range(150):
        dd = bf.toy_data(nu0, np.random.default_rng([31, k]), sig)
        obj.freeze_variance(at, dd)
        for est in G:
            g = []
            for n in names:
                h = 1e-4 * max(1.0, abs(at[n]))
                hi, lo = dict(at), dict(at)
                hi[n] += h
                lo[n] -= h
                g.append((data_part(est, hi, dd) - data_part(est, lo, dd)) / (2 * h))
            G[est].append(g)
    z = {est: np.array(g).mean(0) / (np.array(g).std(0) / np.sqrt(len(g))) for est, g in G.items()}
    assert np.abs(z['quasi']).max() < 4, z            # 2026-12-16: 0.2, 1.3, 0.8, 1.1
    assert np.abs(z['deviance']).max() > 10, z        # 2026-12-16: 22, -4.3, -2.8, 8.7
    # the 'deviance' estimator: one fit, nothing iterated, the goodness of fit is the minimized value
    obj.estimator = 'deviance'
    r = bf.minuit_fit(obj, dat, start=at)
    p_fit = obj.params(np.array([r['values'][n] for n in obj.fitted]))
    assert r['estimator'] == 'deviance' and r['ql_iterations'] == 0 and r['deviance'] == r['gof_deviance']
    assert abs(r['deviance'] - obj.deviance(p_fit, dat)) < 1e-9 * r['deviance']
    # no held variance: refused
    o2 = bio.tuning_objective(smp, doc, bm.ModelWeights(mt))
    for f in (lambda: o2.quasi_terms(o2.theta0, dat), lambda: bf.minuit_fit(o2, dat, ql_iterate=False)):
        try:
            f()
        except ValueError:
            continue
        raise AssertionError('expected ValueError without freeze_variance')


def test_merge_refuses_old_toys():
    """nu-bound review (2026-12-16): toy job files made before nu-bound (no bound_priors column) stop the merge, so
    old toys are not merged with or relabelled as the new ones."""
    spec = importlib.util.spec_from_file_location('s10', os.path.join(ROOT, 'scripts', '10_BBbkg_toys.py'))
    s10 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s10)
    with tempfile.TemporaryDirectory() as d:
        pd.DataFrame(dict(toy=[0, 1], valid=True, bound_priors=True, log_priors=True)).to_csv(os.path.join(d, 'bbbar_toys_t_0000-0001.csv'), index=False)
        tab, files = s10.load_parts('t', out_dir=d)
        assert len(tab) == 2 and len(files) == 1
        pd.DataFrame(dict(toy=[2], valid=True)).to_csv(os.path.join(d, 'bbbar_toys_t_0002-0002.csv'), index=False)
        try:
            s10.load_parts('t', out_dir=d)
            raise AssertionError('merged a toy file made before nu-bound')
        except ValueError as err:
            assert 'nu-bound' in str(err) and 'bbbar_toys_t_0002-0002.csv' in str(err)
        pd.DataFrame(dict(toy=[2], valid=True, bound_priors=True)).to_csv(os.path.join(d, 'bbbar_toys_t_0002-0002.csv'),
                                                                          index=False)
        try:
            s10.load_parts('t', out_dir=d)
            raise AssertionError('merged a toy file made before lognormal-tilt')
        except ValueError as err:
            assert 'lognormal-tilt' in str(err)


def test_v1_limit_rule():
    """v1-limit-rule (user 2026-12-17): with the 5b NP JSON the merge judges the SR comb + hadB yield of each SR term
    (linear: g . (value - tuned) over sqrt(g C g), C with the nu_nonres NP) instead of the pulls of parameters at or
    near a limit, which are reported only; every other parameter keeps its pull criteria; an NP JSON without SR
    yield gradients, or linearized elsewhere, stops. v1-leftovers (user 2026-12-18): a parameter biased only in
    the toys with nu_nonres below its limit is reported, not judged; accepted leftovers per tag; the at-limit mean within 2 x its error
    of 0 (v1-limit-err) and 2 combined errors away from the other toys' mean (v1-limit-diff)."""
    spec = importlib.util.spec_from_file_location('s10', os.path.join(ROOT, 'scripts', '10_BBbkg_toys.py'))
    s10 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s10)
    rng = np.random.default_rng(3)
    names = ['a', 'r_bg', 'nu_nonres']
    tuned = dict(a=0.2, r_bg=0.44, nu_nonres=1.0)
    C = np.array([[0.04, 0.0, 0.0], [0.0, 0.0016, 0.012], [0.0, 0.012, 0.81]])
    n = 400
    x = rng.multivariate_normal(np.zeros(3), C, n)
    tab = pd.DataFrame(dict(toy=np.arange(n), valid=True, bound_priors=True, log_priors=True))
    for j, nm in enumerate(names):
        tab[f'value_{nm}'] = tuned[nm] + x[:, j]
        err = np.sqrt(C[j, j])
        # nu_nonres: pulls truncated as at its bound (fails the pull rule); the others pass
        tab[f'pull_{nm}'] = np.minimum(x[:, j] / err, 0) if nm == 'nu_nonres' else x[:, j] / err
    doc = dict(config=dict(fit_model='kinematic-3d', pd_form='mx'), parameters={nm: dict(value=tuned[nm], error=float(np.sqrt(C[j, j])), at_limit=nm == 'nu_nonres',
                                    near_limit=False) for j, nm in enumerate(names)}, terms={})
    grad = {'SR_win_e': dict(a=10.0, r_bg=300.0, nu_nonres=20.0), 'SR_sb_e': dict(a=-5.0, r_bg=100.0)}
    nps = dict(setups=[dict(fitted=['a', 'r_bg'], theta0=dict(tuned),
                            held=dict(parameters=names, covariance_full=C.tolist()),
                            sr_yield={t: dict(nominal=1000.0, gradient=g) for t, g in grad.items()})])
    with tempfile.TemporaryDirectory() as d:
        tab.to_csv(os.path.join(d, 'bbbar_toys_t_0000-0399.csv'), index=False)
        pulls, dev, v0 = s10.merge(doc, 't', out_dir=d, plot_dir=d, plots=False)
        assert v0['v1_passed'] is None and not v0['v1_pulls_passed'] and v0['v1_limit_reported'] == ['nu_nonres']
        pulls, dev, v = s10.merge(doc, 't', out_dir=d, plot_dir=d, plots=False, nps=nps)
        sry = pd.read_csv(os.path.join(d, 'bbbar_toys_t_sr_yield.csv'))
        assert v['v1_passed'] is True and v['v1_sr_failed'] == [] and not v['v1_pulls_passed'], v
        g = np.array([10.0, 300.0, 20.0])
        assert np.isclose(sry.set_index('term').sigma['SR_win_e'], np.sqrt(g @ C @ g))
        assert (sry['mean'].abs() < 0.2).all() and ((sry.width > 0.85) & (sry.width < 1.15)).all(), sry
        meta = json.load(open(os.path.join(d, 'bbbar_toys_t.json')))
        assert meta['v1_passed'] is True and 'v1-limit-rule' in meta['decisions']
        # toys whose SR yield scatters more than the propagated uncertainty (nu_nonres spread x 2) fail
        bad = tab.copy()
        bad['value_nu_nonres'] = tuned['nu_nonres'] + 2 * x[:, 2]
        bad.to_csv(os.path.join(d, 'bbbar_toys_t_0000-0399.csv'), index=False)
        _, _, vb = s10.merge(doc, 't', out_dir=d, plot_dir=d, plots=False, nps=nps)
        assert vb['v1_passed'] is False and 'SR_win_e' in vb['v1_sr_failed'] and 'SR_sb_e' not in vb['v1_sr_failed']
        # a parameter not at a limit failing its pulls still fails V1
        bad = tab.copy()
        bad['pull_a'] = bad['pull_a'] + 0.5
        bad.to_csv(os.path.join(d, 'bbbar_toys_t_0000-0399.csv'), index=False)
        _, _, va = s10.merge(doc, 't', out_dir=d, plot_dir=d, plots=False, nps=nps)
        assert va['v1_passed'] is False and va['v1_judged_failed'] == ['a'] and va['v1_via_limit'] == []
        # v1-leftovers (user 2026-12-18): nu_nonres fitted at its limit in half the toys; r_bg biased only in the
        # toys below the limit is reported, not judged; biased in all toys it is judged; an accepted leftover of
        # this tag is reported, not judged
        lim = tab.copy()
        below = rng.random(n) < 0.5                 # independent of the toys' r_bg (no selection bias here)
        lim['value_nu_nonres'] = np.where(below, tuned['nu_nonres'] - np.abs(x[:, 2]) - 0.1, tuned['nu_nonres'])
        lim['pull_r_bg'] = lim['pull_r_bg'] + np.where(below, -0.5, 0.0)
        lim.to_csv(os.path.join(d, 'bbbar_toys_t_0000-0399.csv'), index=False)
        # the SR yields here without the nu_nonres gradient (its toy values are truncated, not Gaussian)
        nps = dict(setups=[dict(nps['setups'][0], sr_yield={t: dict(nominal=1000.0, gradient={k: v for k, v in g.items()
                                                                                             if k != 'nu_nonres'})
                                                            for t, g in grad.items()})])
        pl, _, vl = s10.merge(doc, 't', out_dir=d, plot_dir=d, plots=False, nps=nps)
        r = pl.set_index('parameter').loc['r_bg']
        assert not r.passed and r.via_limit and r.n_at_limit == int((~below).sum()) and abs(r.mean_at_limit) < 0.2
        assert vl['v1_via_limit'] == ['r_bg'] and vl['v1_judged_failed'] == [] and vl['v1_passed'] is True, vl
        assert vl['v1_via_limit_parameter'] == {'r_bg': 'nu_nonres'} and r.limit_parameter == 'nu_nonres', vl
        mj = json.load(open(os.path.join(d, 'bbbar_toys_t.json')))
        assert mj['v1_via_limit_parameter'] == {'r_bg': 'nu_nonres'} and mj['criteria']['limit_diff_nsigma_used'] == 2.0
        lim['pull_r_bg'] = lim['pull_r_bg'] + np.where(below, 0.0, -0.5)
        lim.to_csv(os.path.join(d, 'bbbar_toys_t_0000-0399.csv'), index=False)
        _, _, vl = s10.merge(doc, 't', out_dir=d, plot_dir=d, plots=False, nps=nps)
        assert vl['v1_via_limit'] == [] and vl['v1_judged_failed'] == ['r_bg'] and vl['v1_passed'] is False
        # v1-limit-err (user 2026-12-18): the at-limit mean must also be within 2 x its error of 0
        m = 200
        t2 = pd.DataFrame(dict(valid=True, value_nu_nonres=np.where(np.arange(m) < 100, 1.0, 0.5)))
        p2 = pd.DataFrame(dict(parameter=['q'], at_limit=[False], near_limit=[False], passed=[False], width=[1.0]))
        z = rng.standard_normal(m)
        z = (z - z.mean()) / z.std(ddof=1)
        zs = np.concatenate([(z[:100] - z[:100].mean()) / z[:100].std(ddof=1),
                             (z[100:] - z[100:].mean()) / z[100:].std(ddof=1)])
        at = np.arange(m) < 100
        # at-limit mean 0.15 with error 0.05 (3 sigma: not excused) or 0.15 (1 sigma), the other toys at -0.8 (excused)
        for sd, via in ((0.5, False), (1.5, True)):
            t2['pull_q'] = np.where(at, 0.15 + sd * zs, -0.8 + zs)
            c2 = s10.limit_conditioned(t2, p2, doc).iloc[0]
            assert c2.n_at_limit == 100 and np.isclose(c2.mean_at_limit, 0.15) and c2.via_limit == via, c2
        # v1-limit-diff (user 2026-12-18): a bias unrelated to the limit (the same -0.15 in both groups, at-limit
        # mean within 0.2 and 2 errors) is not excused; with the other toys at -0.8 it is
        for other, via in ((-0.15, False), (-0.8, True)):
            t2['pull_q'] = np.where(at, -0.15 + 1.5 * zs, other + zs)
            c2 = s10.limit_conditioned(t2, p2, doc).iloc[0]
            assert np.isclose(c2.mean_other, other) and c2.n_other == 100 and c2.via_limit == via, c2
            assert np.isclose(c2.diff_sigma, abs(-0.15 - other) / np.hypot(0.15, 0.1)), c2
        # v1-limit-each (user 2026-12-19): a second parameter at a limit (k), unrelated to q, in a random half of the
        # toys; requiring both at their limit thins and mixes the sample, each on its own excuses q through nu_nonres
        doc2 = dict(doc, parameters=dict(doc['parameters'], k=dict(value=0.0, error=0.5, at_limit=True,
                                                                     near_limit=False)))
        assert doc2['parameters']['nu_nonres']['at_limit'] and doc2['parameters']['nu_nonres']['value'] == 1.0
        t2['value_k'] = np.where(rng.random(m) < 0.5, 0.0, 0.3)
        t2['pull_q'] = np.where(at, 0.05 + 1.5 * zs, -0.8 + zs)
        c3 = s10.limit_conditioned(t2, p2, doc2).iloc[0]
        assert c3.via_limit and c3.limit_parameter == 'nu_nonres' and c3.n_at_limit == 100, c3
        # with q biased in every toy neither split excuses it; the larger diff_sigma split is reported
        t2['pull_q'] = -0.5 + zs
        c3 = s10.limit_conditioned(t2, p2, doc2).iloc[0]
        assert not c3.via_limit, c3
        r2 = p2.iloc[0].to_dict()
        ds = {n: s10._limit_stats(t2[t2.valid], 'pull_q', msk, r2)['diff_sigma']
              for n, msk in (('nu_nonres', at), ('k', t2.value_k.to_numpy() == 0.0))}
        assert c3.limit_parameter == max(ds, key=ds.get) and np.isclose(c3.diff_sigma, max(ds.values())), (c3, ds)
        # both splits excuse (k at its limit in the same toys as nu_nonres): the first in tuning order is reported
        tk = t2.assign(value_k=np.where(at, 0.0, 0.3), pull_q=np.where(at, 0.05 + 1.5 * zs, -0.8 + zs))
        c3 = s10.limit_conditioned(tk, p2, doc2).iloc[0]
        assert c3.via_limit and c3.limit_parameter == 'nu_nonres', c3
        doc2r = dict(doc2, parameters=dict(k=doc2['parameters']['k'], **{n: q for n, q in doc2['parameters'].items()
                                                                          if n != 'k'}))
        assert s10.limit_conditioned(tk, p2, doc2r).iloc[0].limit_parameter == 'k'
        # q biased only where k is off its limit: excused through k
        offk = t2.value_k.to_numpy() != 0.0
        t2['pull_q'] = np.where(offk, -0.8, 0.0) + z
        c3 = s10.limit_conditioned(t2, p2, doc2).iloc[0]
        assert c3.via_limit and c3.limit_parameter == 'k' and c3.n_at_limit == int((~offk).sum()), c3
        # v1-limit-bonf (user 2026-12-19): the group difference threshold is Bonferroni-corrected for K at-limit
        # parameters (2.00 / 2.28 / 2.43 / 2.53 sigma); a 2.1 sigma split excuses with K = 1 but not with K = 2
        assert [round(s10.limit_diff_nsigma(k), 2) for k in (0, 1, 2, 3, 4)] == [2.0, 2.0, 2.28, 2.43, 2.53]
        assert c3.diff_needed == s10.limit_diff_nsigma(2)
        r2 = dict(p2.iloc[0].to_dict())
        # at-limit mean 0 (error 0.15), others 2.1 combined errors below (error 0.1)
        okq = t2[t2.valid].assign(pull_q=np.where(at, 1.5 * zs, zs - 2.1 * np.hypot(0.15, 0.1)))
        st1 = s10._limit_stats(okq, 'pull_q', at, r2, s10.limit_diff_nsigma(1))
        st2 = s10._limit_stats(okq, 'pull_q', at, r2, s10.limit_diff_nsigma(2))
        assert np.isclose(st1['diff_sigma'], 2.1) and st1['via_limit'] and not st2['via_limit'], (st1, st2)
        c1 = s10.limit_conditioned(okq, p2, doc).iloc[0]
        c2b = s10.limit_conditioned(okq, p2, doc2).iloc[0]
        assert c1.via_limit and c1.diff_needed == 2.0 and not c2b.via_limit, (c1, c2b)
        # no parameter at a limit: nothing excused
        doc0 = dict(doc, parameters={n: dict(q, at_limit=False) for n, q in doc['parameters'].items()})
        c0 = s10.limit_conditioned(t2, p2, doc0).iloc[0]
        assert not c0.via_limit and c0.n_at_limit == 0 and c0.limit_parameter is None, c0
        saved = dict(s10.V1_ACCEPTED)
        try:
            s10.V1_ACCEPTED[('t', 'r_bg')] = 'test'
            _, _, vl = s10.merge(doc, 't', out_dir=d, plot_dir=d, plots=False, nps=nps)
            assert vl['v1_accepted'] == {'r_bg': 'test'} and vl['v1_judged_failed'] == [] and vl['v1_passed'] is True
            _, _, vo = s10.merge(doc, 'other', out_dir=d, plot_dir=d, plots=False, nps=nps,
                                 files=[os.path.join(d, 'bbbar_toys_t_0000-0399.csv')])
            assert vo['v1_accepted'] == {} and vo['v1_passed'] is False      # accepted for its tag only
        finally:
            s10.V1_ACCEPTED.clear()
            s10.V1_ACCEPTED.update(saved)
        tab.to_csv(os.path.join(d, 'bbbar_toys_t_0000-0399.csv'), index=False)
        for broken, msg in ((dict(setups=[dict(nps['setups'][0], sr_yield=None)]), 'rerun 5b'),
                            (dict(setups=[dict(nps['setups'][0], theta0=dict(tuned, r_bg=0.5))]), 'another point')):
            if broken['setups'][0]['sr_yield'] is None:
                del broken['setups'][0]['sr_yield']
            try:
                s10.merge(doc, 't', out_dir=d, plot_dir=d, plots=False, nps=broken)
                raise AssertionError(msg)
            except ValueError as err:
                assert msg in str(err), err


def test_v3_monitor():
    """v3-monitor (user 2026-12-17): the V3 monitor at the end of a tuning (scripts/tools/bbbar_v3.py) writes the
    table, the verdict and the US Letter PDF; one row per projection (MissM2, p_D_l, nROE, D_M, MissM2 x p_D_l) x region
    x D_M interval x channel with finite chi2 and p, passed = p_after >= 0.01 and chi2_after <= chi2_before + sqrt(2 ndf); the 1D
    MissM2 edges are the kinematic-2d ones; the prediction at the tuned point passes (Asimov: chi2 0; Poisson data:
    p >= 0.01), data with a distorted MissM2 shape fail in the MissM2 terms; the low-rank chi2 and the covariance of
    the tuning JSON (with a replaced nu_nonres sigma)."""
    import bbbar_v3 as bv3
    tun = _tuning()
    s = _samples(n_comb=1500, n_hadb=400)
    for ch in s:                                      # D_M spread over the window and the lower sideband
        for r in s[ch]:
            for df in s[ch][r].values():
                rng = np.random.default_rng(len(df) + 7)
                win = df['D_M'].to_numpy() > 1.855
                df['D_M'] = np.where(win, rng.uniform(1.856, 1.884, len(df)), rng.uniform(1.76, 1.849, len(df)))
    data = _data(s)
    mt = tf.ctx()['mt']
    with tempfile.TemporaryDirectory() as d:
        doc = tun.run(s, data, PRIORS, 'v3', regions=bio.CR_REGIONS, fit_model='kinematic-3d', out_dir=d, plot_dir=d,
                      model_table=mt)[0]
        tab = pd.read_csv(os.path.join(d, 'bbbar_tuning_v3_v3.csv'))
        bins = pd.read_csv(os.path.join(d, 'bbbar_tuning_v3_v3_bins.csv'))
        ver = json.load(open(os.path.join(d, 'bbbar_tuning_v3_v3.json')))
        pdf = open(os.path.join(d, 'bbbar_tuning_v3_v3.pdf'), 'rb').read()
    import re
    boxes = re.findall(rb'/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]', pdf)
    assert boxes and all(abs(float(w) - 612) < 1 and abs(float(h) - 792) < 1 for w, h in boxes), boxes   # US Letter
    assert 'error' not in doc['v3'] and doc['v3']['n_terms'] == 40, doc['v3']
    # nu_nonres enters with its toy spread 0.90 by default (user 2026-12-17)
    assert ver['sigma_override'] == bv3.default_sigma(doc) == {'nu_nonres': bv3.NU_SIGMA_DEFAULT}, ver['sigma_override']
    assert 'sqrt(2 ndf)' in ver['criteria']['no_worse']
    cols = ['model', 'variable', 'term', 'region', 'channel', 'interval', 'n_bins', 'chi2_before', 'p_before',
            'chi2_after', 'p_after', 'passed']
    assert all(c in tab for c in cols), list(tab)
    assert len(tab) == 40 and set(tab.model) == set(bv3.V3_MODELS)
    assert len(tab.groupby(['model', 'region', 'interval', 'channel'])) == 40
    assert set(tab.interval) == {'win', 'sb'} and set(tab.channel) == {'e', 'mu'}
    assert set(tab.variable) == {bio.MISSM2, bio.PDL, bio.ROE, bio.DM, f'{bio.MISSM2} x {bio.PDL}'}
    assert (tab.n_bins > 0).all()
    assert np.isfinite(tab[['chi2_before', 'p_before', 'chi2_after', 'p_after']].to_numpy()).all()
    assert (tab.passed == ((tab.p_after >= bv3.P_MIN) & (tab.chi2_after <= tab.chi2_before + np.sqrt(2 * tab.n_bins)))).all()
    assert ver['v3_passed'] == bool(tab.passed.all()) and ver['n_failed'] == int((~tab.passed).sum())
    assert ver['meta']['decision'] == bv3.DECISION and ver['criteria']['p_min'] == 0.01
    assert set(ver['per_model_not_judged']) == set(bv3.V3_MODELS)
    for t in ver['binning']['v3-missm2']:
        assert ver['binning']['v3-missm2'][t][0] == ver['binning']['kinematic-2d'][t][0]
        e_dm = ver['binning']['v3-dm'][t][0]
        if '_win_' in t:
            assert 1.85 <= e_dm[0] and e_dm[-1] <= 1.89, e_dm
    # the prediction at the tuned point passes: Asimov (chi2 = 0) and Poisson data
    W = bm.ModelWeights(mt)
    objs = bv3.build_v3_objectives(s, doc, W)
    asimov = {m: o.nu(bv3.points(o, doc)[1]) for m, o in objs.items()}
    ta = bv3.v3_evaluate(objs, asimov, doc)[0]
    assert ta.passed.all() and (ta.chi2_after.abs() < 1e-6).all() and (ta.chi2_before > 0).all(), ta
    rng = np.random.default_rng(17)
    poisson = {m: {k: rng.poisson(np.clip(v, 0, None)).astype(float) for k, v in h.items()} for m, h in asimov.items()}
    tp = bv3.v3_evaluate(objs, poisson, doc)[0]
    assert (tp.p_after >= bv3.P_MIN).all(), tp[tp.p_after < bv3.P_MIN]
    # a distorted MissM2 shape (candidates kept with a probability rising from 0.4 to 1 over MissM2): those fail
    dist = {}
    for ch, by_r in data.items():
        dist[ch] = {}
        for r, df in by_r.items():
            x = df[bio.MISSM2].to_numpy(dtype=float)
            keep = np.clip(0.4 + 0.6 * (x - np.quantile(x, 0.05)) / np.ptp(np.quantile(x, [0.05, 0.95])), 0.4, 1.0)
            dist[ch][r] = df[rng.random(len(df)) < keep].reset_index(drop=True)
    hd = {m: bio.data_histograms(o, dist) for m, o in objs.items()}
    td, _, per_model, _ = bv3.v3_evaluate(objs, hd, doc)
    mm = td[td.model == 'v3-missm2']
    assert len(mm) == 8 and (~mm.passed).all() and (mm.p_after < bv3.P_MIN).all(), mm
    assert per_model['v3-missm2']['p_after'] < 1e-6
    # v3-bins (user 2026-12-19): the per-bin dump adds up to the table, its components to the prediction; the
    # shape-only chi2 is 0 for a prediction scaled to the data and the scale is data / prediction
    comp = [c for c in bins if c.startswith('comp_') and not c.startswith('comp_before_')]
    compb = [c for c in bins if c.startswith('comp_before_')]
    assert comp and any(c.startswith('comp_model:') for c in comp) and 'comp_fakeD' in comp, comp
    assert np.allclose(bins[comp].sum(axis=1), bins.pred_after, rtol=1e-9, atol=1e-9)
    assert sorted(c[len('comp_before_'):] for c in compb) == sorted(c[len('comp_'):] for c in comp)
    assert np.allclose(bins[compb].sum(axis=1), bins.pred_before, rtol=1e-9, atol=1e-9)
    # the edge bins of every axis are flagged as holding the overflow (monitor terms fold it)
    for (m, tn), g in bins.groupby(['model', 'term']):
        assert (g.under0 == (g.i0 == 0)).all() and (g.over0 == (g.i0 == g.i0.max())).all() or g.i0.max() < 1, (m, tn)
    judged = bins[bins.ok].groupby(['model', 'term'])
    tt = tab.set_index(['model', 'term'])
    assert len(judged) == len(tab) and (judged.size() == tt.n_bins.loc[judged.size().index]).all()
    assert np.allclose(judged.data.sum(), tt.data.loc[judged.data.sum().index])
    assert np.allclose(judged.pred_after.sum(), tt.pred_after.loc[judged.pred_after.sum().index])
    assert (bins.band_after >= 0).all() and np.isfinite(bins.loc[bins.ok, 'pull_after']).all()
    one = bins[bins.variable == bio.MISSM2]
    assert (one.lo0 < one.hi0).all() and 'lo1' in bins and bins.loc[bins.variable.str.contains(' x '), 'lo1'].notna().all()
    assert np.allclose(tab.data_over_pred, tab.data / tab.pred_after)
    assert np.isfinite(tab[['chi2_shape_after', 'p_shape_after']].to_numpy()).all()
    c0, k0 = bv3.shape_chi2([10.0, 20.0, 30.0], [2.0, 4.0, 6.0], [3.0, 5.0, 7.0])
    assert c0 < 1e-12 and k0 == 5.0
    c1, _ = bv3.shape_chi2([12.0, 20.0, 28.0], [10.0, 20.0, 30.0], [10.0, 20.0, 30.0])
    assert abs(c1 - (4 / 10 + 0 + 4 / 30)) < 1e-12
    # review 2026-12-19: the MC sum w^2 / shape part (var - nu) scales as k^2, the Poisson part as k
    c2, k2 = bv3.shape_chi2([30.0, 10.0], [10.0, 10.0], [14.0, 14.0])
    assert k2 == 2.0 and abs(c2 - (10.0 ** 2 / (20 + 16) + 10.0 ** 2 / 36)) < 1e-12
    assert bv3.component_label('fakeD_WC-comb_e|pDtilt') == 'fakeD-tilt' and bv3.component_label('qq_CC-comb_mu') == 'qq'
    assert bv3.component_label('model', 'bkg_hadB') == 'model:bkg_hadB' and bv3.component_label('fakeTracks_e') == 'fakeTracks'
    for m, o in objs.items():                          # components sum to the prediction, also with a tilt twin
        pa = bv3.points(o, doc)[1]
        for t in o.terms:
            assert np.allclose(sum(bv3.component_hists(o, t, pa).values()), o.nu_term(t, pa))
    # the low-rank chi2 against the direct solve; the covariance with a replaced sigma
    r_, d_, U_ = rng.normal(size=12), rng.uniform(1, 3, 12), rng.normal(size=(12, 3))
    direct = r_ @ np.linalg.solve(np.diag(d_) + U_ @ U_.T, r_)
    assert abs(bv3.chi2_lowrank(r_, d_, U_) - direct) < 1e-9 * direct
    names, C, _ = bv3.tuning_covariance(doc)
    assert names == doc['correlation']['names'] and 'nu_nonres' in names
    i = names.index('nu_nonres')
    assert abs(np.sqrt(C[i, i]) - doc['parameters']['nu_nonres']['error']) < 1e-12
    _, C2, src = bv3.tuning_covariance(doc, {'nu_nonres': 0.9})
    assert abs(C2[i, i] - 0.81) < 1e-12 and 'nu_nonres' in src
    j = names.index('N1')
    assert abs(C2[i, j] - C[i, j] * 0.9 / doc['parameters']['nu_nonres']['error']) < 1e-12


def test_fakeD_tilt():
    """wcsb-tilt (user 2026-12-18): the fake-D p*_D tilt. With fakeD_tilt the objective gets one 'coef' Norm
    tilt_fakeD_<region>_<ch> per region and channel (start 0, bounded +-TILT_BOUND, no prior) and a twin of every BB
    fake-D Part; at t = 0 it reproduces the objective without the tilt exactly (prediction, MC statistics, mask);
    at t != 0 the prediction equals the fake-D candidates reweighted by 1 + t (clip(p*_D) - 1) one by one; a fit to
    Asimov data with a true tilt finds it; c-shifted Parts keep the twins; the tuning script writes the tilt
    (config, norms, tag) and the tuning's objective (tuning_settings / tuning_objective), bbbar_model.tuned_weights
    and the V3 objectives follow it."""
    tun = _tuning()
    s = _samples(n_comb=1500, n_hadb=400)
    W = tf.ctx()['W']
    e = bio.all_edges(s, regions=bio.CR_REGIONS)
    o0 = bio.build_cr_objective(s, e, PRIORS, W)
    o1 = bio.build_cr_objective(s, e, PRIORS, W, fakeD_tilt=True)
    tilts = [nm for nm in o1.norms if nm.kind == 'coef']
    assert sorted(nm.name for nm in tilts) == sorted(f'tilt_fakeD_{r}_{c}' for r in bio.CR_REGIONS for c in ('e', 'mu'))
    assert all(nm.name in o1.fitted and o1.theta0[nm.name] == 0.0 for nm in tilts)
    lim = bf.default_limits(o1)
    assert all(lim[nm.name] == (-bf.TILT_BOUND, bf.TILT_BOUND) for nm in tilts)
    assert o1.prior(dict(o1.theta0, **{nm.name: 0.5 for nm in tilts})) == o1.prior(o1.theta0)   # no prior
    n0, n1 = o0.nu(), o1.nu()
    for t in o0.terms:
        assert np.array_equal(n0[t.name], n1[t.name]), t.name
        assert np.array_equal(o0.sumw2(t), o1.sumw2(t)) and np.array_equal(o0.mask[t.name], o1.mask[t.name])
    # at a tilted point: the candidates reweighted one by one (independent of the twin construction)
    p = dict(o1.theta0, **{'tilt_fakeD_WC-comb_e': 0.3, 'tilt_fakeD_CC-comb_mu': -0.25,
                           'norm_fakeD_WC-comb_e': 1.1, 'r_SL': 1.05})
    p0 = {k: v for k, v in p.items() if not k.startswith('tilt_')}
    nu1 = o1.nu(p)
    changed = 0
    for t in o0.terms:
        ref = np.zeros(t.n_bins)
        for g, f in o0.fixed[t.name].items():
            ref += o0.group_scale(g, p0) * f
        for part in o0.parts[t.name]:
            w = part.base * o0.event_weights(part, p0) * o0.group_scale(part.group, p0)
            tn = 'tilt_' + part.group if part.group.startswith('fakeD_') else None
            if tn in p:
                w = w * (1.0 + p[tn] * (np.clip(part.df['D_CMS_p'].to_numpy(float), 0, bf.TILT_X_MAX) - bf.TILT_P0))
            np.add.at(ref, part.bins, w)
        assert np.allclose(nu1[t.name], ref, rtol=1e-12, atol=1e-10), t.name
        changed += not np.allclose(nu1[t.name], n0[t.name])
    assert changed >= 4                                # the WC-comb e and CC-comb mu terms
    # c-shifted Parts (5b truth): the twins follow their base Part
    import bbbar_toys as bt
    class _M:                                          # noqa: N801  (a source model with no shift)
        A = np.zeros((len(tf.ctx()['mt'].table), 1))
    sh = bt._shift_parts(o1.parts[o1.terms[0].name], _M(), np.zeros(1))
    assert [q.twin is not None for q in sh] == [q.twin is not None for q in o1.parts[o1.terms[0].name]]
    assert all(q.twin is None or q.twin in sh for q in sh)
    # a fit (tilt and normalizations only) to Asimov data with a true tilt finds it
    o1.fitted = [nm.name for nm in o1.norms]
    truth = dict(o1.theta0, **{'tilt_fakeD_WC-comb_e': 0.25, 'tilt_fakeD_WC-comb_mu': -0.15})
    r = bf.minuit_fit(o1, o1.nu(truth))
    assert r['valid'], r
    for n, v in (('tilt_fakeD_WC-comb_e', 0.25), ('tilt_fakeD_WC-comb_mu', -0.15)):
        # within 5 % of its HESSE error (Asimov: the minimum is the truth up to the minimizer's tolerance)
        assert abs(r['values'][n] - v) < 0.05 * r['errors'][n], (n, r['values'][n], r['errors'][n])
    # the tuning script: config, norms, tag-free run; the tuning's objective and the helpers follow
    data = _data(s)
    with tempfile.TemporaryDirectory() as d:
        try:
            tun.check_options(['e'], bio.CR_REGIONS, ['tilt_fakeD_WC-comb_e'], ())
            raise AssertionError('--fix tilt_* without --fakeD-tilt must be refused')
        except SystemExit:
            pass
        tun.check_options(['e'], bio.CR_REGIONS, ['tilt_fakeD_WC-comb_e'], (), fakeD_tilt=True)
        tun.run(s, data, PRIORS, 'tilt', out_dir=d, plot_dir=d, model_table=tf.ctx()['mt'], plots=False,
                v3=False, fakeD_tilt=True)
        doc = json.load(open(os.path.join(d, 'bbbar_tuning_tilt.json')))
    assert doc['config']['fakeD_tilt'] is True and 'clip(D_CMS_p' in doc['config']['fakeD_tilt_form']
    assert doc['norms']['tilt_fakeD_WC-comb_e'] == dict(groups=['fakeD_WC-comb_e|pDtilt'], kind='coef', width=0.0,
                                                        shape=0.0)
    assert 'fakeD_WC-comb_e|pDtilt' in doc['norms']['norm_fakeD_WC-comb_e']['groups']
    v = doc['parameters']['tilt_fakeD_WC-comb_e']
    assert v['prior_sigma'] is None and v['error'] > 0 and abs(v['value']) < bf.TILT_BOUND
    ts = bio.tuning_settings(doc)
    assert ts['fakeD_tilt'] is True and 'tilt_fakeD_WC-comb_e' in ts['fitted']
    assert bio.tuning_settings(dict(doc, config={k: x for k, x in doc['config'].items() if k != 'fakeD_tilt'}))[
        'fakeD_tilt'] is False                        # tunings before wcsb-tilt
    ot = bio.tuning_objective(s, doc, W)
    assert 'tilt_fakeD_WC-comb_e' in ot.fitted
    dev = ot.deviance_terms(ot.theta0, bio.data_histograms(ot, data))
    for tn, x in dev.items():
        assert abs(x - doc['terms'][tn]['deviance_after']) < 1e-6 * max(1.0, x), (tn, x, doc['terms'][tn])
    # tuned_weights (the notebooks' helper) reproduces the tuned prediction with the tilt
    nu = ot.nu(ot.theta0)
    for ch in ('e', 'mu'):
        for region in bio.CR_REGIONS:
            smp = {k: x.copy() for k, x in s[ch][region].items()}
            bm.tuned_weights(smp, doc, region, ch, model=tf.ctx()['mt'])
            for kind, cut in bio.D_INTERVALS:
                t = next(x for x in ot.terms if x.name == bio.term_name(region, kind, ch))
                h = np.zeros(t.n_bins)
                for df in smp.values():
                    sub = df.query(cut)
                    b = t.bin_index(sub)
                    np.add.at(h, b[b >= 0], (sub[bio.BASE_COL] * sub['BB_weight']).to_numpy()[b >= 0])
                assert np.allclose(h, nu[t.name], rtol=1e-9, atol=1e-9), (t.name, np.abs(h - nu[t.name]).max())
    # the V3 monitor objectives (other variables) carry the tilt as well
    import bbbar_v3 as bv3
    objs = bv3.build_v3_objectives(s, doc, W, priors=PRIORS)
    assert all(any(nm.kind == 'coef' for nm in o.norms) for o in objs.values())
    # v3-bins: the per-component prediction sums to the total with the tilt twins at a nonzero tilt, the twin's
    # contribution under its own label fakeD-tilt
    pt = dict(bv3.points(next(iter(objs.values())), doc)[1])
    for o in objs.values():
        q = dict(pt, **{nm.name: 0.3 for nm in o.norms if nm.kind == 'coef'})
        for t in o.terms:
            ch = bv3.component_hists(o, t, q)
            assert np.allclose(sum(ch.values()), o.nu_term(t, q)) and not any('|' in k for k in ch), t.name
            assert 'fakeD-tilt' in ch and 'fakeD' in ch and np.abs(ch['fakeD-tilt']).sum() > 0, (t.name, list(ch))
    # review 2026-12-18: tilted and untilted tunings or NP files cannot be paired (pd_form_shift, check_inputs)
    import bbbar_templates as btp
    import pytest
    alt = dict(doc, config=dict(doc['config'], pd_form='bins', fakeD_tilt=False))
    with pytest.raises(ValueError, match='fakeD_tilt'):
        bm.pd_form_shift({}, doc, alt, 'CC-comb', 'e')
    nomx = dict(doc, config=dict(doc['config'], pd_form='mx'))
    npd = dict(meta=dict(config=dict(fit_model=doc['config']['fit_model'], pd_form='mx')), setups=['e+mu'])
    with pytest.raises(ValueError, match='fakeD_tilt'):
        btp.check_inputs(nomx, alt, npd)                # NP file from an untilted tuning (key absent = off)
    btp.check_inputs(nomx, alt, dict(npd, meta=dict(config=dict(npd['meta']['config'], fakeD_tilt=True))))


def test_fakeD_win():
    """fdwin study (user 2026-12-20): a free fake-D window / sideband factor per region. With fakeD_win the BB fake
    D of the D_M window terms (and its tilt twin) is in the group <fakeD group>|win, scaled by norm_fakeD and the
    tilt as before and also by one 'free' Norm win_fakeD_<region> shared by e and mu; at 1 it reproduces the
    objective without it exactly; at another value it scales that region's window fake D (tilt included) and
    nothing else; a fit to Asimov data finds it; the tuning script writes it (config, norms, tag) and the tuning's
    objective, V3 labels, V4 own nuisances and the pairing checks follow it; per-candidate CR weights refuse it."""
    import pytest
    tun = _tuning()
    s = _samples(n_comb=1500, n_hadb=400)
    W = tf.ctx()['W']
    e = bio.all_edges(s, regions=bio.CR_REGIONS)
    o0 = bio.build_cr_objective(s, e, PRIORS, W, fakeD_tilt=True)
    o1 = bio.build_cr_objective(s, e, PRIORS, W, fakeD_tilt=True, fakeD_win=True)
    wins = [nm for nm in o1.norms if nm.name.startswith('win_fakeD_')]
    assert sorted(nm.name for nm in wins) == sorted(bm.WIN_NORM.format(region=r) for r in bio.CR_REGIONS)
    for nm in wins:
        r = nm.name[len('win_fakeD_'):]
        assert nm.kind == 'free' and o1.theta0[nm.name] == 1.0 and nm.name in o1.fitted
        assert sorted(nm.groups) == sorted(f'fakeD_{r}_{c}|win{x}' for c in ('e', 'mu') for x in ('', '|pDtilt'))
    assert bf.default_limits(o1)[wins[0].name] == (bf.LIMIT_MARGIN, None)
    assert o1.prior(dict(o1.theta0, **{nm.name: 1.4 for nm in wins})) == o1.prior(o1.theta0)   # no prior
    for c in ('e', 'mu'):                              # norm_fakeD and the tilt still reach the window groups
        ng = {nm.name: set(nm.groups) for nm in o1.norms}
        assert {f'fakeD_WC-comb_{c}|win', f'fakeD_WC-comb_{c}|win|pDtilt'} <= ng[f'norm_fakeD_WC-comb_{c}']
        assert f'fakeD_WC-comb_{c}|win|pDtilt' in ng[f'tilt_fakeD_WC-comb_{c}']
    for t in o1.terms:                                 # window fake D in the |win groups only, sidebands never
        gs = {pt.group for pt in o1.parts[t.name] if pt.group.startswith('fakeD_')}
        assert gs and all(('|win' in g) == t.name.split('_')[1].startswith('win') for g in gs), (t.name, gs)
    n0, n1 = o0.nu(), o1.nu()
    for t in o0.terms:
        assert np.array_equal(n0[t.name], n1[t.name]), t.name
        assert np.array_equal(o0.sumw2(t), o1.sumw2(t)) and np.array_equal(o0.mask[t.name], o1.mask[t.name])
    p0 = dict(o0.theta0, **{'tilt_fakeD_WC-comb_e': 0.3, 'norm_fakeD_WC-comb_e': 1.1, 'r_SL': 1.05})
    p1 = dict(o1.theta0, **p0, **{'win_fakeD_WC-comb': 1.3})
    nu0, nu1 = o0.nu(p0), o1.nu(p1)
    for t in o0.terms:
        ref = nu0[t.name]
        if t.region == 'WC-comb' and '_win_' in t.name:
            fd = tuple(f'fakeD_WC-comb_{c}{x}' for c in ('e', 'mu') for x in ('', '|pDtilt'))
            ref = ref + 0.3 * o0.nu_group(t, p0, fd)
            assert o0.nu_group(t, p0, fd).sum() > 0, t.name
        assert np.allclose(nu1[t.name], ref, rtol=1e-12, atol=1e-10), t.name
    # a fit (normalizations only) to Asimov data with a true window factor finds it
    o1.fitted = [nm.name for nm in o1.norms]
    truth = dict(o1.theta0, **{'win_fakeD_WC-comb': 1.25, 'win_fakeD_CC-comb': 0.85})
    r = bf.minuit_fit(o1, o1.nu(truth))
    assert r['valid'], r
    for n, v in (('win_fakeD_WC-comb', 1.25), ('win_fakeD_CC-comb', 0.85)):
        assert abs(r['values'][n] - v) < 0.05 * r['errors'][n], (n, r['values'][n], r['errors'][n])
    # options and tag
    with pytest.raises(SystemExit):
        tun.check_options(['e'], bio.CR_REGIONS, ['win_fakeD_WC-comb'], (), fakeD_tilt=True)
    tun.check_options(['e'], bio.CR_REGIONS, ['win_fakeD_WC-comb'], (), fakeD_tilt=True, fakeD_win=True)
    assert tun.fake_d_tag('a', True, True) == 'a_fdtilt_fdwin'
    assert tun.fake_d_tag('a_fdtilt_fdwin', True, True) == 'a_fdtilt_fdwin'
    assert tun.fake_d_tag('a_fdtilt_fdwin', True, False) == 'a_fdtilt'
    assert tun.fake_d_tag('a_fdtilt', False, True) == 'a_fdwin'
    assert tun.fake_d_tag('a', False, False) == 'a'
    # the tuning script: config and norms; the tuning's objective reproduces its deviance
    data = _data(s)
    with tempfile.TemporaryDirectory() as d:
        tun.run(s, data, PRIORS, 'win', out_dir=d, plot_dir=d, model_table=tf.ctx()['mt'], plots=False,
                v3=False, fakeD_tilt=True, fakeD_win=True)
        doc = json.load(open(os.path.join(d, 'bbbar_tuning_win.json')))
    assert doc['config']['fakeD_win'] is True and 'win_fakeD_' in doc['config']['fakeD_win_form']
    assert doc['norms']['win_fakeD_WC-comb']['kind'] == 'free'
    v = doc['parameters']['win_fakeD_WC-comb']
    assert v['prior_sigma'] is None and v['error'] > 0 and v['value'] > 0
    ts = bio.tuning_settings(doc)
    assert ts['fakeD_win'] is True and 'win_fakeD_WC-comb' in ts['fitted']
    assert bio.tuning_settings(dict(doc, config={k: x for k, x in doc['config'].items() if k != 'fakeD_win'}))[
        'fakeD_win'] is False                         # tunings before fdwin
    ot = bio.tuning_objective(s, doc, W)
    assert 'win_fakeD_WC-comb' in ot.fitted
    dev = ot.deviance_terms(ot.theta0, bio.data_histograms(ot, data))
    for tn, x in dev.items():
        assert abs(x - doc['terms'][tn]['deviance_after']) < 1e-6 * max(1.0, x), (tn, x, doc['terms'][tn])
    # per-candidate CR weights do not know the D_M interval: refused (the SR is not affected)
    with pytest.raises(ValueError, match='fakeD_win'):
        bm.tuned_weights({k: x.copy() for k, x in s['e']['WC-comb'].items()}, doc, 'WC-comb', 'e',
                         model=tf.ctx()['mt'])
    for reg, nrm in (('WC-tight', True), ('WC-comb', False)):   # no window factor applies there: allowed
        bm.tuned_weights({k: x.copy() for k, x in s['e']['WC-comb'].items()}, doc, reg, 'e',
                         model=tf.ctx()['mt'], norms=nrm)
    # the cut scan rebuilds the tuning objective with the window factor
    import inspect
    import bbbar_cutscan as bcs
    assert "fakeD_win=settings.get('fakeD_win'" in inspect.getsource(bcs)
    # V3: the window groups are labelled fakeD (not fakeD-tilt); the components sum to the total
    import bbbar_v3 as bv3
    assert bv3.component_label('fakeD_WC-comb_e|win') == 'fakeD'
    assert bv3.component_label('fakeD_WC-comb_e|win|pDtilt') == 'fakeD-tilt'
    assert bv3.component_label('fakeD_WC-comb_e|pDtilt') == 'fakeD-tilt'
    objs = bv3.build_v3_objectives(s, doc, W, priors=PRIORS)
    assert all(any(nm.name == 'win_fakeD_WC-comb' for nm in o.norms) for o in objs.values())
    q = dict(ot.theta0, **{'win_fakeD_WC-comb': 1.3})
    for o in objs.values():
        for t in o.terms:
            ch = bv3.component_hists(o, t, q)
            assert np.allclose(sum(ch.values()), o.nu_term(t, q)) and not any('|' in k for k in ch), t.name
    # V4: the window factor is the region's own nuisance and the setting must match
    import bbbar_v4 as bv4
    assert bv4.own_names(['win_fakeD_WC-comb', 'win_fakeD_CC-comb', 'norm_fakeD_WC-comb_e', 'N1'], 'WC-comb') == \
        ['win_fakeD_WC-comb', 'norm_fakeD_WC-comb_e']
    assert 'fakeD_win' in bv4.SAME_SETTINGS
    # pairing checks: fdwin and plain tunings or NP files cannot be paired
    import bbbar_templates as btp
    alt = dict(doc, config=dict(doc['config'], pd_form='bins', fakeD_win=False))
    with pytest.raises(ValueError, match='fakeD_win'):
        bm.pd_form_shift({}, doc, alt, 'CC-comb', 'e')
    nomx = dict(doc, config=dict(doc['config'], pd_form='mx'))
    npd = dict(meta=dict(config=dict(fit_model=doc['config']['fit_model'], pd_form='mx', fakeD_tilt=True)),
               setups=['e+mu'])
    with pytest.raises(ValueError, match='fakeD_win'):
        btp.check_inputs(nomx, alt, npd)


def test_pv_up():
    """b6-dplus (user 2026-12-21): k_pv, the upper-vertex P/V share of PYTHIA b -> c cbar s(d), behind --pv-up. Off by
    default: fixed at 0, its prior not counted, the objective as before. With pv_up it is fitted from its prior
    centre -0.7 (the Barlow-Beeston-lite variance built there), within its physical range; Asimov data with another
    k_pv give it back; the tuning script writes it (config, parameters, closure, tag _kpv) and the tuning's objective,
    5b, V4 and the pairing checks follow it."""
    import pytest
    tun = _tuning()
    s = _samples(n_comb=1500, n_hadb=400)
    for by_r in s.values():                         # synthetic labels with kinematics, so that k_pv is identifiable
        for comps in by_r.values():                 # here: P = the faster half of the n2_py D, V = the slower one
            for df in comps.values():
                if 'D_upv' in df:
                    cell = df['D_m_class'].to_numpy() == bm.PV_CELL
                    df['D_upv'] = np.where(cell, np.where(df[bio.PD3].to_numpy() > 0.45, 'P', 'V'), '').astype(object)
    W = tf.ctx()['W']
    e = bio.all_edges(s, regions=bio.CR_REGIONS)
    args = (s, e, PRIORS, W, bio.CR_REGIONS, 'kinematic-2d', 1.0, (), ())
    o_off = tun.build(*args, fakeD_tilt=True)
    o_on = tun.build(*args, fakeD_tilt=True, pv_up=True)
    assert 'k_pv' not in o_off.fitted and o_off.theta0['k_pv'] == 0.0 and 'k_pv' not in bio.build_cr_objective(
        s, e, PRIORS, W).fitted
    assert 'k_pv' in o_on.fitted and o_on.theta0['k_pv'] == bm.PV_START == -0.7
    assert o_off.prior(o_off.theta0) == o_on.prior(o_on.theta0)          # off: no prior; on at its centre: 0
    assert abs(o_on.prior(dict(o_on.theta0, k_pv=-0.4)) - o_on.prior(o_on.theta0) - 1) < 1e-9
    lim = bf.default_limits(o_on)['k_pv']
    assert lim[0] == -1 + bf.LIMIT_MARGIN and abs(lim[1] - 1 / max(W.pv_R.values()) + bf.LIMIT_MARGIN) < 1e-12
    n_off, n_on0 = o_off.nu(), o_on.nu(dict(o_on.theta0, k_pv=0.0))
    for t in o_off.terms:                            # k_pv = 0: the predictions of before
        assert np.allclose(n_off[t.name], n_on0[t.name], rtol=1e-12, atol=1e-12), t.name
    n_on = o_on.nu()
    assert any(not np.allclose(n_off[t.name], n_on[t.name]) for t in o_off.terms)
    # Asimov data with another k_pv give it back (prior dropped, so the fit sees the data only)
    o = tun.build(*args[:-1], ('k_pv',), fakeD_tilt=True, pv_up=True)
    o.fitted = ['k_pv', 'N1', 'N2']
    truth = dict(o.theta0, k_pv=-0.35)
    r = bf.minuit_fit(o, o.nu(truth))
    assert r['valid'] and abs(r['values']['k_pv'] + 0.35) < 0.05 * r['errors']['k_pv'], (r['values'], r['errors'])
    # options and tag
    assert tun.fake_d_tag('a', True, False, True) == 'a_fdtilt_kpv'
    assert tun.fake_d_tag('a_fdtilt_kpv', True, False, True) == 'a_fdtilt_kpv'
    assert tun.fake_d_tag('a_fdtilt_kpv', True, False) == 'a_fdtilt'
    assert tun.fake_d_tag('a_kpv', True, True, True) == 'a_fdtilt_fdwin_kpv'
    assert tun.fake_d_tag('a_fdtilt_fdwin_kpv', False, False) == 'a'
    assert tun.pv_fixed((), False) == ('k_pv',) and tun.pv_fixed(('N1',), True) == ('N1',)
    with pytest.raises(SystemExit):
        tun.check_options(['e'], bio.CR_REGIONS, (), ['k_pv'])
    tun.check_options(['e'], bio.CR_REGIONS, (), ['k_pv'], pv_up=True)
    tun.check_options(['e'], bio.CR_REGIONS, ['k_pv'], ())             # redundant without --pv-up: allowed
    with pytest.raises(SystemExit):                                      # held at -0.7, not recorded: refused
        tun.check_options(['e'], bio.CR_REGIONS, ['k_pv'], (), pv_up=True)
    # the tuning script
    data = _data(s)
    with tempfile.TemporaryDirectory() as d:
        tun.run(s, data, PRIORS, 'kpv', out_dir=d, plot_dir=d, model_table=tf.ctx()['mt'], plots=False, v3=False,
                fakeD_tilt=True, pv_up=True)
        doc = json.load(open(os.path.join(d, 'bbbar_tuning_kpv.json')))
    cfg = doc['config']
    assert cfg['pv_up'] is True and 'R_pv' in cfg['pv_form'] and 'k_pv' not in cfg['fixed']
    v = doc['parameters']['k_pv']
    assert v['start'] == -0.7 and v['prior_centre'] == -0.7 and v['prior_sigma'] == 0.3 and v['error'] > 0
    assert lim[0] <= v['value'] <= lim[1]
    cl = doc['closure']['parameters']['k_pv']
    assert cl['start'] == -0.7 and abs(cl['shift_over_error']) < 0.1, cl
    ts = bio.tuning_settings(doc)
    assert ts['pv_up'] is True and ts['start_over'] == {'pd_A': 0.0, 'k_pv': -0.7} and 'k_pv' in ts['fitted']
    old = dict(doc, config={k: x for k, x in cfg.items() if k != 'pv_up'})
    assert bio.tuning_settings(old)['pv_up'] is False and 'k_pv' not in bio.tuning_settings(old)['start_over']
    ot = bio.tuning_objective(s, doc, W)
    assert 'k_pv' in ot.fitted and ot.theta0['k_pv'] == v['value']
    dev = ot.deviance_terms(ot.theta0, bio.data_histograms(ot, data))
    for tn, x in dev.items():                        # rebuilt at the start values: the tuning's deviance
        assert abs(x - doc['terms'][tn]['deviance_after']) < 1e-6 * max(1.0, x), (tn, x, doc['terms'][tn])
    # per-candidate weights follow the tuned k_pv; without labels they classify again (here: no daughter lists)
    w = bm.tuned_weights({k: x.copy() for k, x in s['e']['CC-comb'].items()}, doc, 'CC-comb', 'e',
                         model=tf.ctx()['mt'])
    assert all('BB_weight' in x for x in w.values())
    nolab = {k: x.drop(columns=[c for c in x if c.endswith('_upv')]) for k, x in s['e']['CC-comb'].items()}
    with pytest.raises(KeyError):
        bm.tuned_weights(nolab, doc, 'CC-comb', 'e', model=tf.ctx()['mt'])
    # 5b records it; V4 needs it equal in both tunings (k_pv in the fixed list alone is no difference)
    src5b = open(os.path.join(ROOT, 'scripts', '5b_BBbkg_c_propagation.py')).read()
    assert "pv_up=bool(ts['pv_up'])" in src5b
    import bbbar_v4 as bv4
    assert 'pv_up' in bv4.SAME_SETTINGS
    cc_bins = {k: b for k, b in doc['binning'].items() if 'CC-comb' in k}
    cc = dict(doc, config=dict(cfg, regions=['CC-comb']), binning=cc_bins)
    wc = dict(doc, config=dict(cfg, regions=['WC-comb']),
              binning={k.replace('CC-comb', 'WC-comb'): b for k, b in cc_bins.items()})
    assert bv4.check_pair(cc, wc) == ('CC-comb', 'WC-comb')
    wc_off = dict(wc, config=dict(wc['config'], pv_up=False, fixed=wc['config']['fixed'] + ['k_pv']))
    with pytest.raises(ValueError, match='pv_up'):
        bv4.check_pair(cc, wc_off)
    cc_off = dict(cc, config=dict(cc['config'], pv_up=False))      # an older plain tuning: k_pv not in its fixed list
    bv4.check_pair(cc_off, wc_off)
    wc_fix = dict(wc, config=dict(wc['config'], fixed=wc['config']['fixed'] + ['k_pv']))   # both pv_up: k_pv counts
    with pytest.raises(ValueError, match='fixed'):
        bv4.check_pair(cc, wc_fix)
    # pairing checks of the SR templates
    import bbbar_templates as btp
    alt = dict(doc, config=dict(cfg, pd_form='bins', pv_up=False))
    with pytest.raises(ValueError, match='pv_up'):
        bm.pd_form_shift({}, doc, alt, 'CC-comb', 'e')
    nomx = dict(doc, config=dict(cfg, pd_form='mx'))
    npd = dict(meta=dict(config=dict(fit_model=cfg['fit_model'], pd_form='mx', fakeD_tilt=True)), setups=['e+mu'])
    with pytest.raises(ValueError, match='pv_up'):
        btp.check_inputs(nomx, alt, npd)


def _dpup_labels(s, seed=17):
    """Synthetic truth for the upper-vertex D+- label of b6-dplus-diag, in place on every frame with a classified D
    side (own generator: the samples stay those of before): D_mcPDG +-411 (85 %) or +-421, D_b_flavor +-D_b_abs; the
    D is from the upper vertex for 60 % of the candidates with p*_l > 1.2 GeV and 10 % of the others (a shape of its
    own, so that k_dpup is identifiable here)."""
    for by_r in s.values():
        for comps in by_r.values():
            for df in comps.values():
                if df is None or 'D_m_class' not in df or 'D_b_abs' not in df:
                    continue
                rng = np.random.default_rng(seed + len(df))
                n = len(df)
                sign = rng.choice([-1, 1], n)
                d = sign * np.where(rng.random(n) < 0.85, 411, 421)
                fast = df[bio.PL3].to_numpy(dtype=float) > 1.2 if bio.PL3 in df else np.zeros(n, dtype=bool)
                upper = rng.random(n) < np.where(fast, 0.6, 0.1)
                df['D_mcPDG'] = d
                df['D_b_flavor'] = np.where(upper, sign, -sign) * df['D_b_abs'].to_numpy(dtype=np.int64)
                for c in ('D_genMotherPDG', 'D_genGMPDG'):          # no generator chain (no D1: factor 1)
                    if c not in df:
                        df[c] = 0
    return s


def test_dplus_up():
    """b6-dplus-diag (user 2026-12-21): the study factor k_dpup on the true upper-vertex D+- behind --dplus-up. Off
    by default (fixed at 0, the objective as before, also without the label columns); with dplus_up it is fitted
    with no prior in its range, weights the labelled candidates of every component with a D-side model weight by
    1 + k_dpup and nothing else, and Asimov data with another k_dpup give it back; refused without CC-comb; the
    tuning script writes it (config, parameters, tag _dpup), the tuning's objective follows it, per-candidate weights
    need its columns, and 5b, the SR templates and pd_form_shift refuse such a tuning."""
    import pytest
    tun = _tuning()
    s = _dpup_labels(_samples(n_comb=1500, n_hadb=400))
    W = tf.ctx()['W']
    e = bio.all_edges(s, regions=bio.CR_REGIONS)
    args = (s, e, PRIORS, W, bio.CR_REGIONS, 'kinematic-2d', 1.0, (), ())
    o_off = tun.build(*args, fakeD_tilt=True)
    o_on = tun.build(*args, fakeD_tilt=True, dplus_up=True)
    assert 'k_dpup' not in o_off.fitted and o_off.theta0['k_dpup'] == 0.0
    assert 'k_dpup' not in bio.build_cr_objective(s, e, PRIORS, W).fitted
    assert 'k_dpup' in o_on.fitted and o_on.theta0['k_dpup'] == 0.0
    assert o_on.prior(dict(o_on.theta0, k_dpup=-0.5)) == o_on.prior(o_on.theta0)       # no prior
    assert bf.default_limits(o_on)['k_dpup'] == (bm.DPUP_MIN, bm.DPUP_MAX) == (-0.999, 4.0)
    # k_dpup = 0: the predictions of before, also on samples without the label columns
    nolab = {ch: {r: {k: (x.drop(columns=['D_mcPDG', 'D_b_flavor', 'D_genMotherPDG', 'D_genGMPDG'],
                                 errors='ignore') if x is not None else None)
                      for k, x in comps.items()} for r, comps in by_r.items()} for ch, by_r in s.items()}
    o_nl = tun.build(nolab, *args[1:], fakeD_tilt=True)
    n_off, n_nl = o_off.nu(), o_nl.nu()
    for t in o_off.terms:
        assert np.allclose(n_off[t.name], n_nl[t.name], rtol=1e-12, atol=1e-12), t.name
    with pytest.raises(ValueError, match='k_dpup'):                   # on without its columns: refused
        o_nl.nu(dict(o_nl.theta0, k_dpup=0.2))
    # the factor: 1 + k on the labelled candidates of the parts with a D side, nothing on the others
    p0, p1 = dict(o_on.theta0), dict(o_on.theta0, k_dpup=0.3)
    seen = set()
    for t in o_on.terms:
        for part in o_on.parts[t.name]:
            r = o_on.event_weights(part, p1) / o_on.event_weights(part, p0)
            lab = bm.dplus_upper_mask(part.df) if 'D' in part.sides else None
            if lab is None:
                assert np.allclose(r, 1.0, rtol=1e-12), (t.name, part.component)
            else:
                assert np.allclose(r[lab], 1.3, rtol=1e-12) and np.allclose(r[~lab], 1.0, rtol=1e-12)
                if lab.any():
                    seen.add(part.component)
    assert {'bkg_combinatorial', 'bkg_hadronicB_secondaryL', 'bkg_fakeL'} <= seen, seen
    # Asimov data with another k_dpup give it back
    o = tun.build(*args, fakeD_tilt=True, dplus_up=True)
    o.fitted = ['k_dpup', 'N1', 'N2']
    r = bf.minuit_fit(o, o.nu(dict(o.theta0, k_dpup=-0.4)))
    assert r['valid'] and abs(r['values']['k_dpup'] + 0.4) < 0.05 * r['errors']['k_dpup'], (r['values'], r['errors'])
    # options and tag
    assert tun.fake_d_tag('a', True, False, False, True) == 'a_fdtilt_dpup'
    assert tun.fake_d_tag('a', True, False, True, True) == 'a_fdtilt_kpv_dpup'
    assert tun.fake_d_tag('a_fdtilt_kpv_dpup', True, False, True) == 'a_fdtilt_kpv'
    assert tun.fake_d_tag('a_fdtilt_kpv_dpup', False, False) == 'a'
    assert tun.dpup_fixed((), False) == ('k_dpup',) and tun.dpup_fixed(('N1',), True) == ('N1',)
    tun.check_options(['e'], ('CC-comb',), (), (), dplus_up=True)
    tun.check_options(['e'], bio.CR_REGIONS, (), (), dplus_up=True)
    with pytest.raises(SystemExit, match='flat'):
        tun.check_options(['e'], ('WC-comb',), (), (), dplus_up=True)
    with pytest.raises(SystemExit):
        tun.check_options(['e'], bio.CR_REGIONS, ['k_dpup'], (), dplus_up=True)
    with pytest.raises(SystemExit):                                   # no prior to drop
        tun.check_options(['e'], bio.CR_REGIONS, (), ['k_dpup'], dplus_up=True)
    # the tuning script
    data = _data(s)
    with tempfile.TemporaryDirectory() as d:
        tun.run(s, data, PRIORS, 'dpup', out_dir=d, plot_dir=d, model_table=tf.ctx()['mt'], plots=False, v3=False,
                fakeD_tilt=True, dplus_up=True)
        doc = json.load(open(os.path.join(d, 'bbbar_tuning_dpup.json')))
    cfg = doc['config']
    assert cfg['dplus_up'] is True and 'upper vertex' in cfg['dplus_up_form'] and 'k_dpup' not in cfg['fixed']
    assert cfg['pv_up'] is False and 'k_pv' in cfg['fixed']
    v = doc['parameters']['k_dpup']
    assert v['start'] == 0.0 and v['prior_sigma'] is None and v['error'] > 0
    assert bm.DPUP_MIN <= v['value'] <= bm.DPUP_MAX
    ts = bio.tuning_settings(doc)
    assert ts['dplus_up'] is True and 'k_dpup' in ts['fitted'] and ts['start_over'] == {'pd_A': 0.0}
    assert bio.tuning_settings(dict(doc, config={k: x for k, x in cfg.items() if k != 'dplus_up'}))['dplus_up'] is False
    ot = bio.tuning_objective(s, doc, W)
    assert 'k_dpup' in ot.fitted and ot.theta0['k_dpup'] == v['value']
    dev = ot.deviance_terms(ot.theta0, bio.data_histograms(ot, data))
    for tn, x in dev.items():                        # rebuilt at the start values: the tuning's deviance
        assert abs(x - doc['terms'][tn]['deviance_after']) < 1e-6 * max(1.0, x), (tn, x, doc['terms'][tn])
    # per-candidate weights follow the tuned k_dpup; they need its columns (without the B flavour: classified again,
    # here no daughter lists; without D_mcPDG: refused)
    w = bm.tuned_weights({k: x.copy() for k, x in s['e']['CC-comb'].items()}, doc, 'CC-comb', 'e',
                         model=tf.ctx()['mt'])
    assert all('BB_weight' in x for x in w.values())
    with pytest.raises(KeyError):
        bm.tuned_weights({k: x.drop(columns=['D_b_flavor'], errors='ignore') for k, x in s['e']['CC-comb'].items()},
                         doc, 'CC-comb', 'e', model=tf.ctx()['mt'])
    with pytest.raises(ValueError, match='k_dpup'):
        bm.tuned_weights({k: x.drop(columns=['D_mcPDG'], errors='ignore') for k, x in s['e']['CC-comb'].items()},
                         doc, 'CC-comb', 'e', model=tf.ctx()['mt'])
    # not for 5b, the SR templates or the p*_D form systematic
    spec = importlib.util.spec_from_file_location('p5b', os.path.join(ROOT, 'scripts', '5b_BBbkg_c_propagation.py'))
    p5b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p5b)
    with pytest.raises(ValueError, match='k_dpup'):
        p5b.run_pipeline({ch: s[ch] for ch in s}, 'x', model_table=tf.ctx()['mt'], tuning=doc)
    import bbbar_templates as btp
    alt = dict(doc, config=dict(cfg, pd_form='bins'))
    with pytest.raises(ValueError, match='k_dpup'):
        bm.pd_form_shift({}, doc, alt, 'CC-comb', 'e')
    npd = dict(meta=dict(config=dict(fit_model=cfg['fit_model'], pd_form='mx', fakeD_tilt=True)), setups=['e+mu'])
    with pytest.raises(ValueError, match='k_dpup'):
        btp.check_inputs(dict(doc, config=dict(cfg, pd_form='mx')), alt, npd)
    with pytest.raises(ValueError, match='k_dpup'):                   # nor for SR weights or the cut scan (review)
        bm.tuned_weights({}, doc, 'SR', 'e')
    spec = importlib.util.spec_from_file_location('p9', os.path.join(ROOT, 'scripts', '9_BBbkg_cut_scan.py'))
    p9 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p9)
    with pytest.raises(ValueError, match='k_dpup'):
        p9.run(None, [], {}, doc, 'x', model_table=tf.ctx()['mt'])
    with tempfile.TemporaryDirectory() as d:                          # 5b and 9 stop before the loading
        path = os.path.join(d, 'bbbar_tuning_dpup.json')
        json.dump(doc, open(path, 'w'))
        for mod in (p5b, p9):
            with pytest.raises(SystemExit, match='k_dpup'):
                mod.main(['--tuning', path])
