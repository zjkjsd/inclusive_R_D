"""Tests of the V4 cross-predictions (v4-xpred, user 2026-12-19): scripts/tools/bbbar_v4.py and
scripts/13_BBbkg_cross_prediction.py, on the synthetic samples of test_bbbar_tuning."""
import copy
import importlib.util
import json
import os
import re
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'tools'))
sys.path.insert(0, HERE)
import bbbar_io as bio            # noqa: E402
import bbbar_model as bm          # noqa: E402
import bbbar_v4 as bv4            # noqa: E402
import test_bbbar_tuning as tt    # noqa: E402  (synthetic samples, priors)

_CACHE = {}


def _setup():
    """Synthetic samples and data, and the two single-region tunings (fake-D tilt on, the nominal)."""
    if not _CACHE:
        tun = tt._tuning()
        s = tt._samples(n_comb=1500, n_hadb=400)
        data = tt._data(s)
        mt = tt.tf.ctx()['mt']
        docs = {}
        with tempfile.TemporaryDirectory() as d:
            for r in bio.CR_REGIONS:
                docs[r] = tun.run(s, data, tt.PRIORS, r[:2], regions=(r,), fit_model='kinematic-3d', out_dir=d,
                                  plot_dir=d, model_table=mt, plots=False, v3=False, fakeD_tilt=True)[0]
        _CACHE.update(s=s, data=data, docs=docs, W=bm.ModelWeights(mt), mt=mt, tun=tun)
    return _CACHE


def _distances():
    rows = []
    for cs, D in (('all', 0.16), ('no_N1N2', 0.145), ('no_model', 0.042)):
        for ch in ('e', 'mu'):
            # stored as WC-comb vs CC-comb: the lookup takes either order
            rows.append(dict(dm_region='window', channel=ch, view='both', class_set=cs, x='WC-comb', y='CC-comb', D=D))
            rows.append(dict(dm_region='sideband', channel=ch, view='both', class_set=cs, x='WC-comb', y='CC-comb',
                             D=9.0))
    return pd.DataFrame(rows)


def test_v4_outputs_and_pass():
    """Both directions on data drawn from the MC: every judged row passes, the refit is valid, the outputs are
    written (US Letter PDF), u = |Delta| / D, sigma has both parts, Delta at the target's own tuning is small."""
    c = _setup()
    with tempfile.TemporaryDirectory() as d:
        tab, terms, ver = bv4.run_v4(c['s'], c['data'], c['docs'], c['W'], 't', d, d, dist=_distances())
        csv = pd.read_csv(os.path.join(d, 'bbbar_v4_t.csv'))
        tcsv = pd.read_csv(os.path.join(d, 'bbbar_v4_t_terms.csv'))
        js = json.load(open(os.path.join(d, 'bbbar_v4_t.json')))
        pdf = open(os.path.join(d, 'bbbar_v4_t.pdf'), 'rb').read()
    boxes = re.findall(rb'/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]', pdf)
    assert boxes and all(abs(float(w) - 612) < 1 and abs(float(h) - 792) < 1 for w, h in boxes), boxes
    assert len(csv) == 6 and len(tcsv) == 8
    assert set(zip(csv.source, csv.target)) == {('CC-comb', 'WC-comb'), ('WC-comb', 'CC-comb')}
    assert sorted(csv.channel.unique()) == ['all', 'e', 'mu']
    assert js['v4_passed'] is True and ver['v4_passed'] and js['failed'] == []
    judged = csv[csv.judged]
    assert len(judged) == 4 and judged.passed.astype(bool).all() and csv.refit_valid.all()
    assert csv[~csv.judged].passed.isna().all()
    assert (csv.sigma_par > 0).all() and (csv.sigma_stat > 0).all() and (csv.sigma_prior > 0).all()
    assert np.allclose(csv.sigma ** 2, csv.sigma_par ** 2 + csv.sigma_stat ** 2 + csv.sigma_prior ** 2)
    assert np.allclose(csv.delta, (csv.n_data - csv.pred) / csv.pred_model)
    assert (csv.delta_own.abs() < 2 * csv.sigma_stat).all()
    # e + mu row = sums of the channel rows
    for (a, b), g in csv.groupby(['source', 'target']):
        ch = g.set_index('channel')
        for col in ('n_data', 'pred', 'pred_model'):
            assert np.isclose(ch.loc['all', col], ch.loc['e', col] + ch.loc['mu', col])
    for cs, D in (('all', 0.16), ('no_N1N2', 0.145), ('no_model', 0.042)):
        jj = csv[csv.channel != 'all']
        assert np.allclose(jj[f'D_{cs}'], D)
        assert np.allclose(jj[f'u_{cs}'], jj.delta.abs() / D)
        assert np.allclose(jj[f'u_err_{cs}'], jj.sigma / D)
    assert csv[csv.channel == 'all']['u_all'].isna().all()          # no e + mu distance in the table
    # the shared parameters: model parameters and fakeTracks, no region nuisance; the refit: the target's own six
    for info in js['directions']:
        assert all(bv4.is_shared(n) for n in info['shared_free'])
        assert {'theta_fakeTracks_e', 'theta_fakeTracks_mu', 'N1', 'r_bg'} <= set(info['shared_free'])
        assert len(info['refitted']) == 6 and all(f'_{info["target"]}_' in n for n in info['refitted'])
        assert info['sigma_override'] == {'nu_nonres': 0.9}
        assert info['refit']['valid'] and set(info['at_limit']) <= set(info['refitted'])
        for nm in info['at_limit']:                 # flagged = within 1e-3 of a limit (synthetic WC tilts at -0.6)
            assert min(abs(info['refit']['values'][nm] - b) for b in (-0.6, 0.6, 1e-3)) <= bv4.AT_LIMIT_TOL
    at = {i['target']: i['at_limit'] for i in js['directions']}
    assert at['WC-comb'] == ['tilt_fakeD_WC-comb_e', 'tilt_fakeD_WC-comb_mu'], at
    # the term table: deviance at the cross-prediction and own tuning
    assert np.allclose(tcsv.delta_deviance, tcsv.deviance - tcsv.deviance_own)
    assert set(tcsv.interval) == {'win', 'sb'} and (tcsv.n_bins > 0).all()


def _direction(c, src='CC-comb', tgt='WC-comb'):
    obj = bv4.target_objective(c['s'], c['docs'][tgt], c['W'])
    dat = bio.data_histograms(obj, c['data'])
    names, C, _ = bv4.bv3.tuning_covariance(c['docs'][src], {'nu_nonres': 0.9})
    s_names = [n for n in names if bv4.is_shared(n)]
    eta = bv4.own_names(obj.fitted, tgt)
    shared = {n: v for n, v in bio.tuning_settings(c['docs'][src])['tuned'].items() if bv4.is_shared(n)}
    p, res = bv4.refit(obj, dat, shared, eta)
    return obj, dat, s_names, eta, shared, p


def test_v4_linear_response():
    """The linear propagation agrees with refits: a step in a shared parameter (nuisances refitted) moves the window
    prediction by g_s' step; a change of sideband data moves (data - prediction) in the window by sum a_i dn_i."""
    c = _setup()
    obj, dat, s_names, eta, shared, p = _direction(c)
    lin = bv4.linear_response(obj, p, s_names, eta)
    terms = bv4.window_terms(obj, ['e'])
    gs, b = bv4.window_gradient(obj, lin, s_names, eta, terms)
    _, nu0, _ = bv4.sums(obj, p, dat, terms)
    for name, step in (('a', 0.03), ('theta_fakeTracks_e', 0.3), ('N1', 0.03)):
        q, _ = bv4.refit(obj, dat, dict(shared, **{name: shared[name] + step}), eta)
        _, nu1, _ = bv4.sums(obj, q, dat, terms)
        lin_change = gs[s_names.index(name)] * step
        assert abs((nu1 - nu0) - lin_change) <= 0.15 * abs(lin_change) + 0.5, (name, nu1 - nu0, lin_change)
    # without the refit the response differs (the refit matters): the direct gradient alone
    g_direct = sum(lin[0][t.name][obj.mask[t.name]].sum(axis=0) for t in terms)[:len(s_names)]
    assert not np.allclose(g_direct, gs, rtol=0.05)
    # statistics: +20 % data in the e sideband term
    a = bv4.stat_coefficients(obj, lin, s_names, b, terms)
    sb = 'WC-comb_sb_e'
    m = obj.mask[sb]
    dn = np.zeros_like(dat[sb], dtype=float)
    dn[m] = 0.2 * np.asarray(dat[sb], dtype=float)[m]
    dat2 = dict(dat, **{sb: np.asarray(dat[sb], dtype=float) + dn})
    q, _ = bv4.refit(obj, dat2, shared, eta)
    n0, nu0, _ = bv4.sums(obj, p, dat, terms)
    n2, nu2, _ = bv4.sums(obj, q, dat2, terms)
    pred = float(a[sb] @ dn[m])
    assert n2 == n0 and pred < 0
    assert abs(((n2 - nu2) - (n0 - nu0)) - pred) <= 0.2 * abs(pred), ((n2 - nu2) - (n0 - nu0), pred)
    # +10 % data in the e window term: (data - prediction) moves by sum a_i dn_i, less than the data change
    w = 'WC-comb_win_e'
    m = obj.mask[w]
    dn = np.zeros_like(dat[w], dtype=float)
    dn[m] = 0.1 * np.asarray(dat[w], dtype=float)[m]
    dat3 = dict(dat, **{w: np.asarray(dat[w], dtype=float) + dn})
    q, _ = bv4.refit(obj, dat3, shared, eta)
    n3, nu3, _ = bv4.sums(obj, q, dat3, terms)
    pred = float(a[w] @ dn[m])
    assert np.isclose(n3 - n0, dn.sum()) and 0 < pred < dn.sum()
    # the nuisance part of sigma (statistics outside the window term's direct part + priors) adds up to
    # g_eta F_ee^-1 g_eta: sum_i (J_eta,i b)^2 / V_i + b^T P_ee b = b^T F_ee b (alpha = 1)
    Fee, Pee = lin[3], lin[5]
    ns = len(s_names)
    kb = sum(float(((obj._shape_jac(t, lin[1][t.name], lin[0][t.name])[obj.mask[t.name]][:, ns:] @ b) ** 2
                    / lin[2][t.name][obj.mask[t.name]]).sum()) for t in obj.terms)
    assert np.isclose(kb + b @ Pee @ b, b @ Fee @ b, rtol=1e-6) and b @ Pee @ b > 0
    # the model yield of Delta: comb + hadB only, below the whole 'model' group
    for t in terms:
        ch = bv4.comb_hadb(obj, t, p)
        grp = obj.nu_group(t, p, {bv4.MODEL_GROUP})
        comps = {pt.component for pt in obj.parts[t.name] if pt.group == bv4.MODEL_GROUP}
        assert set(bv4.COMB_HADB) <= comps
        assert (ch <= grp + 1e-9).all() and ch.sum() > 0
        if comps - set(bv4.COMB_HADB):
            assert ch.sum() < grp.sum()
    assert abs(((n3 - nu3) - (n0 - nu0)) - pred) <= 0.2 * abs(pred), ((n3 - nu3) - (n0 - nu0), pred)


def test_v4_fails_on_window_excess():
    """30 % more data in the e window of WC-comb: the CC -> WC e row fails, the other rows are unchanged in kind."""
    c = _setup()
    data = copy.deepcopy(c['data'])
    df = data['e']['WC-comb']
    win = df.query(bio.D_WINDOW)
    extra = win.sample(frac=0.3, random_state=3)
    data['e']['WC-comb'] = pd.concat([df, extra], ignore_index=True)
    rows, _, info, _, _ = bv4.cross_predict(c['s'], data, c['docs']['CC-comb'], c['docs']['WC-comb'], c['W'],
                                            one_at_a_time=False)
    r = {x['channel']: x for x in rows}
    assert not r['e']['passed'] and r['e']['delta'] > 2 * r['e']['sigma'], r['e']
    assert r['mu']['passed']
    with tempfile.TemporaryDirectory() as d:
        _, _, ver = bv4.run_v4(c['s'], data, c['docs'], c['W'], 'f', d, d, plots=False, one_at_a_time=False)
        assert not os.path.exists(os.path.join(d, 'bbbar_v4_f.pdf'))
    assert not ver['v4_passed'] and 'CC-comb->WC-comb e' in ver['failed']


def test_v4_checks():
    """Single-region tunings with the same settings only; the distance lookup; the default tag of script 13."""
    c = _setup()
    cc, wc = c['docs']['CC-comb'], c['docs']['WC-comb']
    assert bv4.check_pair(cc, wc) == ('CC-comb', 'WC-comb')
    with pytest.raises(ValueError, match='same region'):
        bv4.check_pair(cc, cc)
    joint = copy.deepcopy(cc)
    joint['config']['regions'] = list(bio.CR_REGIONS)
    joint['binning'].update(wc['binning'])         # a complete joint tuning: refused for being joint
    with pytest.raises(ValueError, match='single-region'):
        bv4.check_pair(joint, wc)
    swapped = copy.deepcopy(wc)                    # run order and an unset cut do not matter
    swapped['config']['runs'] = ['run1', 'run2']
    cc2 = copy.deepcopy(cc)
    cc2['config']['runs'] = ['run2', 'run1']
    swapped['config']['comb_cut'] = None
    cc2['config']['comb_cut'] = 'lgb_comb  > 0.5'        # set in one, unset in the other: not a difference
    assert bv4.check_pair(cc2, swapped) == ('CC-comb', 'WC-comb')
    other_cut = copy.deepcopy(swapped)
    other_cut['config']['comb_cut'] = 'lgb_comb > 0.7'
    with pytest.raises(ValueError, match='comb_cut'):
        bv4.check_pair(cc2, other_cut)
    same_cut = copy.deepcopy(swapped)
    same_cut['config']['comb_cut'] = 'lgb_comb > 0.5'      # equal after whitespace normalization
    assert bv4.check_pair(cc2, same_cut) == ('CC-comb', 'WC-comb')
    fixed = copy.deepcopy(wc)
    fixed['config']['fixed'] = ['k_d1']
    with pytest.raises(ValueError, match='fixed'):
        bv4.check_pair(cc, fixed)
    roe = [copy.deepcopy(cc), copy.deepcopy(wc)]
    for r in roe:
        r['config']['fit_model'] = 'kinematic-2d-plus-roe'
    with pytest.raises(ValueError, match='study model'):
        bv4.check_pair(*roe)
    other = copy.deepcopy(wc)
    other['config']['fakeD_tilt'] = False
    with pytest.raises(ValueError, match='fakeD_tilt'):
        bv4.check_pair(cc, other)
    dist = _distances()
    assert bv4.distance(dist, 'CC-comb', 'WC-comb', 'no_model', 'e') == 0.042
    assert bv4.distance(dist, 'WC-comb', 'CC-comb', 'all', 'mu') == 0.16
    assert np.isnan(bv4.distance(dist, 'CC-comb', 'WC-comb', 'all', 'all'))
    assert np.isnan(bv4.distance(None, 'CC-comb', 'WC-comb', 'all', 'e'))
    # b7-cut (2026-12-22): by default D comes from the loaded samples, so it is at the cut of the run; same numbers
    # as the step B2 definition (bbbar_model.composition + distance) on the same candidates
    D = bv4.sample_distances(c['s'])
    comp = bm.composition({k: v for r in bio.CR_REGIONS
                           for k, v in tt._as_tables({ch: c['s'][ch][r] for ch in c['s']}, c['s'], r).items()})
    for ch in ('e', 'mu', 'all'):
        for cs in bv4.CLASS_SETS:
            want = bm.distance(comp, 'CC-comb', 'WC-comb', cs, ch)
            assert want > 0 and abs(bv4.distance(D, 'WC-comb', 'CC-comb', cs, ch) - want) < 1e-12
    spec = importlib.util.spec_from_file_location('s13', os.path.join(ROOT, 'scripts', '13_BBbkg_cross_prediction.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    with tempfile.TemporaryDirectory() as d:          # script 13 refuses the tunings given the wrong way round
        for r, doc in c['docs'].items():
            json.dump(doc, open(os.path.join(d, f'{r}.json'), 'w'))
        with pytest.raises(SystemExit, match='not CC-comb alone'):
            m.main(['--cc', os.path.join(d, 'WC-comb.json'), '--wc', os.path.join(d, 'CC-comb.json')])
    assert m.tag_of('BBbkg_weights/bbbar_tuning_kinematic-3d_CC_run1+run2_nominal_fdtilt.json') == \
        'kinematic-3d_xpred_run1+run2_nominal_fdtilt'


def test_v4_split_and_bins():
    """v4-split and v4-bins (user 2026-12-19): the split's total is the actual shift of Delta between the target's own
    tuning and the cross-prediction; N1 + r_SL and the rest add up to it (synthetic: small interaction); the linear
    split agrees with the exact moves of N1 and of the p*_D form pair; the per-bin table adds up to the summary; the
    PDF has the summary, the split and one projection page per target term (US Letter)."""
    c = _setup()
    with tempfile.TemporaryDirectory() as d:
        tab, _, _ = bv4.run_v4(c['s'], c['data'], c['docs'], c['W'], 'sb', d, d)
        ver = json.load(open(os.path.join(d, 'bbbar_v4_sb.json')))
        sp = pd.read_csv(os.path.join(d, 'bbbar_v4_sb_split.csv'))
        bins = pd.read_csv(os.path.join(d, 'bbbar_v4_sb_bins.csv'))
        pdf = open(os.path.join(d, 'bbbar_v4_sb.pdf'), 'rb').read()
    boxes = re.findall(rb'/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]', pdf)
    D = bv4.sample_distances(c['s'])                       # no table given: D of the samples, written to the JSON
    assert 'samples' in ver['meta']['distances'] and len(ver['distances']) == len(D) == 9
    for r in tab.itertuples():
        want = bv4.distance(D, r.source, r.target, 'all', r.channel)
        assert r.D_all == want and np.isclose(r.u_all, abs(r.delta) / want)
    assert len(boxes) == 2 + 8 and all(abs(float(w) - 612) < 1 and abs(float(h) - 792) < 1 for w, h in boxes)
    for r in tab.itertuples():
        g = sp[(sp.source == r.source) & (sp.target == r.target) & (sp.channel == r.channel)].set_index('parameter')
        tot = g.loc['total', 'exact']
        assert np.isclose(tot, (r.pred_own - r.pred) / r.pred_model, rtol=1e-9, atol=1e-12)
        assert np.isclose(r.delta, (r.n_data - r.pred_own) / r.pred_model + tot)
        assert np.isclose(g.loc['total', 'delta'], r.delta) and np.isclose(g.loc['total', 'gap_own'],
                                                                         (r.n_data - r.pred_own) / r.pred_model)
        # the two groups add up to the total up to their interaction (synthetic: 0.001-0.0024 against groups of
        # about 0.013 that partly cancel)
        a1, a2 = g.loc['N1+r_SL', 'exact'], g.loc[bv4.REST, 'exact']
        assert abs(a1 + a2 - tot) <= 0.2 * max(abs(a1), abs(a2)) + 0.001, (r.source, r.channel, a1, a2, tot)
        assert abs(g.loc['N1', 'lin_mean'] - g.loc['N1', 'exact']) <= 0.1 * abs(g.loc['N1', 'exact']) + 0.001
        pdl = g.loc['pd_kt', 'lin_mean'] + g.loc['pd_beta', 'lin_mean']
        assert abs(pdl - g.loc['pD_form', 'exact']) <= 0.3 * abs(g.loc['pD_form', 'exact']) + 0.003
        assert g['exact_valid'].dropna().astype(bool).all()
        assert np.isclose(g.loc['total', 'lin_mean'], g.drop(['total', 'N1+r_SL', 'pD_form', bv4.REST])['lin_mean'].sum())
        assert not any(n.startswith(('norm_fakeD', 'tilt_fakeD', 'theta_qq')) for n in g.index)
    # per bin: the in-fit window bins add up to the summary rows; components add up to the cross-prediction
    for r in tab.itertuples():
        chs = ['e', 'mu'] if r.channel == 'all' else [r.channel]
        b = bins[(bins.source == r.source) & (bins.target == r.target) & bins.channel.isin(chs)
                 & (bins.interval == 'win') & bins.in_fit]
        assert np.isclose(b.data.sum(), r.n_data) and np.isclose(b.pred_cross.sum(), r.pred)
        assert np.isclose(b.pred_own.sum(), r.pred_own) and np.isclose(b.comb_hadb_cross.sum(), r.pred_model)
    comp = [col for col in bins if col.startswith('comp_')]
    assert np.allclose(bins[comp].sum(axis=1), bins.pred_cross)
    assert {'comp_fakeD', 'comp_fakeD-tilt', 'comp_qq', 'comp_model:bkg_combinatorial'} <= set(comp)
    ok = bins.var_cross > 0
    assert np.allclose(bins.pull_cross[ok], (bins.data - bins.pred_cross)[ok] / np.sqrt(bins.var_cross[ok]))
    assert {'var0', 'var1', 'var2', 'lo0', 'hi2', 'under0', 'over2'} <= set(bins)
    assert set(bins.var0) == {bio.PD3} and (bins.hi0 > bins.lo0).all()
    # without the one-at-a-time refits: linear parts only, the total still exact
    with tempfile.TemporaryDirectory() as d:
        bv4.run_v4(c['s'], c['data'], c['docs'], c['W'], 'nl', d, d, plots=False, one_at_a_time=False)
        sp2 = pd.read_csv(os.path.join(d, 'bbbar_v4_nl_split.csv'))
    assert 'N1+r_SL' not in set(sp2.parameter) and sp2[sp2.parameter == 'total'].exact.notna().all()
    # the exact refits free every nuisance (as the cross refit), also those the cross refit left at a limit
    # (synthetic: both WC-comb tilts): the CC -> WC total equals the one with the exact refits
    t1 = sp[(sp.parameter == 'total')].set_index(['source', 'channel']).exact
    t2 = sp2[(sp2.parameter == 'total')].set_index(['source', 'channel']).exact
    assert np.allclose(t1, t2.loc[t1.index])
    assert sp2[sp2.parameter == 'N1'].lin_mean.notna().all()


def test_v4_dplus_up():
    """b6-dplus-diag (2026-12-21): a --dplus-up CC-only tuning pairs with a plain WC-only one; CC -> WC carries the
    fitted k_dpup (and its error) to WC; WC -> CC predicts with k_dpup = 0, so a --dplus-up CC target gives the
    same Delta as the plain CC target."""
    c = _setup()
    s = tt._dpup_labels(copy.deepcopy(c['s']))
    rng = np.random.default_rng(23)                # data with half the upper-vertex D+ of the MC: k_dpup near -0.5
    data = {}
    for ch, by_r in s.items():
        data[ch] = {}
        for r, comps in by_r.items():
            fr = []
            for df in comps.values():
                if df is None or not len(df):
                    continue
                lab = bm.dplus_upper_mask(df)
                keep = 0.25 * (np.where(lab, 0.5, 1.0) if lab is not None else 1.0)
                fr.append(df.loc[rng.random(len(df)) < keep, [x for x in bio.LOAD_COLUMNS if x in df]])
            data[ch][r] = pd.concat(fr, ignore_index=True)
    with tempfile.TemporaryDirectory() as d:
        cc_d = c['tun'].run(s, data, tt.PRIORS, 'CCd', regions=('CC-comb',), fit_model='kinematic-3d', out_dir=d,
                            plot_dir=d, model_table=c['mt'], plots=False, v3=False, fakeD_tilt=True,
                            dplus_up=True)[0]
    cc, wc = c['docs']['CC-comb'], c['docs']['WC-comb']
    k = cc_d['parameters']['k_dpup']
    assert -0.9 < k['value'] < -0.25 and k['error'] < 0.35, k      # -0.58 +- 0.23 (truth -0.5)
    assert bv4.check_pair(cc_d, wc) == ('CC-comb', 'WC-comb')
    old_wc = copy.deepcopy(wc)                     # the WC tuning of 2026-12-19: neither k_pv nor k_dpup in its list
    old_wc['config']['fixed'] = [n for n in old_wc['config']['fixed'] if n not in ('k_pv', 'k_dpup')]
    old_wc['config'].pop('pv_up', None)
    old_wc['config'].pop('dplus_up', None)
    assert bv4.check_pair(cc_d, old_wc) == ('CC-comb', 'WC-comb')
    assert bv4.check_pair(wc, cc_d) == ('WC-comb', 'CC-comb')
    _, _, info, _, _ = bv4.cross_predict(s, data, cc_d, wc, c['W'], one_at_a_time=False)
    assert 'k_dpup' in info['shared_free'] and info['refit']['valid']
    assert info['shared_values']['k_dpup'] == k['value']                # CC -> WC: the fitted value
    rows_d, _, info_d, _, _ = bv4.cross_predict(s, data, wc, cc_d, c['W'], one_at_a_time=False)
    assert info_d['shared_values']['k_dpup'] == 0.0 and info_d['own_shared_values']['k_dpup'] == k['value']
    rows_p, _, _, _, _ = bv4.cross_predict(s, data, wc, cc, c['W'], one_at_a_time=False)
    assert 'k_dpup' not in info_d['shared_free']
    for a, b in zip(rows_d, rows_p):
        assert a['channel'] == b['channel'] and abs(a['delta'] - b['delta']) < 1e-3 * a['sigma'], (a, b)
