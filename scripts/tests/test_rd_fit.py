"""Tests of the fit of R(D*) and R(D+) (step B10 f; scripts/tools/rd_fit.py, scripts/15_RD_fit.py) on made-up templates: no
ntuples, no Belle II data."""
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'tools'))
import bbbar_templates as btp     # noqa: E402
import rd_fit as rf               # noqa: E402
import rd_fit_plots as rp         # noqa: E402

DTAU, DSTTAU, DL, DSTL = btp.SIGNAL_PARTS
# component: (yield in the SR window, center in MissM2 and p_D_l on a 0-1 scale, share in the D* veto region)
TRUE = {DTAU: (900, .7, .3, .12), DSTTAU: (500, .8, .3, 1.1), DL: (3000, .1, .7, .1), DSTL: (4000, .3, .7, 1.1),
        btp.DSS_NARROW: (900, .5, .5, .4), btp.DSS_BROAD: (300, .6, .5, .4), btp.GAP: (500, .6, .4, .4), rf.DSSTAU: (100, .9, .2, .4),
        'bkg_fakeD': (9000, .5, .5, .3), 'bkg_fakeL': (500, .7, .4, .4), 'bkg_fakeTracks': (500, .4, .6, .4),
        'bkg_continuum': (800, .4, .7, .4), btp.COMPONENTS[0]: (3000, .7, .4, .4), btp.COMPONENTS[1]: (2000, .9, .3, .4)}
NPS = ['bbbar_c_eig_0', 'bbbar_transfer']
QQ = {'e': 0.11, 'mu': 0.05}


def _templates(shape=(4, 3)):
    """(arrays, info) in the format of script 7's files, the NPs already selected."""
    x = [(np.arange(n) + 0.5) / n for n in shape]
    arrays, terms = {}, {}
    for region, kind in rf.STAGES['joint']:
        for ch, f in (('e', 1.0), ('mu', 0.6)):
            t = f'{region}_{kind}_{ch}'
            terms[t] = dict(channel=ch, region=region, interval=kind, edges=[np.linspace(*r, n + 1).tolist() for r, n in zip(((-4, 8), (1, 4)), shape)])
            for c, (y, a, b, veto) in TRUE.items():
                y = f * y * (veto if region == btp.VETO else 1) * (1 if kind == 'win' else 2 if c == 'bkg_fakeD' else 0.05)
                h = np.outer(np.exp(-((x[0] - a) / .35) ** 2), np.exp(-((x[1] - b) / .4) ** 2))
                h *= y / h.sum()
                tilt = h * (x[0][:, None] - 0.5)
                pieces = {c: (h, tilt)}
                if c in btp.SPLIT:
                    pieces.update({f'{c}_{p}': (s * h, s * tilt) for p, s in dict(Dtaunu=.08, Dsttaunu=.05, Dlnu=.1, Dstlnu=.1).items()})
                for name, (nom, d) in pieces.items():
                    for mode, w in (('none', 1.0), ('rates', 1.0), ('tuned', 1 + 0.3 * (x[1] - 0.5))):
                        nominal = mode == 'tuned' and c in btp.COMPONENTS
                        arrays[f'{t}|{name}|' + ('nominal' if nominal else f'weights|{mode}')] = nom * w
                        arrays[f'{t}|{name}|' + ('sumw2' if nominal else f'weights_sumw2|{mode}')] = nom * w / 4
                    if c in btp.COMPONENTS:
                        arrays[f'{t}|{name}|delta|{NPS[0]}'] = 0.1 * d
                        arrays[f'{t}|{name}|delta|{NPS[1]}'] = -0.2 * d + 0.02 * nom
    info = dict(terms=terms, nps=list(NPS), components=list(btp.COMPONENTS), parts=list(btp.PARTS),
                other_components=[c for c in TRUE if c not in btp.COMPONENTS], normsys={btp.TRANSFER_YIELD_NP: dict.fromkeys(terms, 0.045)})
    return arrays, info


def _mods(channels):
    return {(c['name'], s['name']): {m['name']: m for m in s['modifiers']} for c in channels for s in c['samples']}


def test_merge_groups():
    """Every fit bin has the minimum in every region, is a rectangle of neighboring bins, and the yields add up; the regions of a
    channel get the same bins and must have the same edges."""
    rng = np.random.default_rng(1)
    hs = [f * rng.exponential(1.0, (20, 20)) * np.exp(-((np.arange(20) - x) / 4.0) ** 2)[:, None] * 40 for f, x in ((1, 9), (3, 12))]
    g = rf.merge_groups(hs)
    for h in hs:
        n = np.bincount(g.ravel(), h.ravel())
        assert n.min() >= rf.MIN_EVENTS and abs(n.sum() - h.sum()) < 1e-9 and set(g.ravel()) == set(range(len(n)))
    for k in range(len(n)):
        i, j = np.where(g == k)
        assert len(i) == (np.ptp(i) + 1) * (np.ptp(j) + 1)
    assert (rf.merge_groups([np.full((3, 2), 50.0)]) == np.arange(6).reshape(3, 2)).all()
    assert (rf.merge_groups([np.full((3, 2), 50.0), np.full((3, 2), 0.1)]) == 0).all()
    e = lambda x: [np.linspace(0, x, 21).tolist(), np.linspace(0, 1, 21).tolist()]
    info = dict(terms=dict(a=dict(channel='e', edges=e(1)), b=dict(channel='e', edges=e(1)), c=dict(channel='mu', edges=e(2))))
    out = rf.common_groups(dict(a=hs[0], b=hs[1], c=hs[0]), info)
    assert (out['a'] == g).all() and (out['b'] == g).all() and (out['c'] == rf.merge_groups(hs[:1])).all()
    info['terms']['c']['channel'] = 'e'
    with pytest.raises(ValueError, match='rerun script 7'):
        rf.common_groups(dict(a=hs[0], b=hs[1], c=hs[0]), info)


def test_spec():
    """Which parameter acts on what in the two stages."""
    arrays, info = _templates()
    ch, _ = rf.build_spec(arrays, info, 'joint', QQ)
    assert [c['name'] for c in ch] == ['SR_win_e', 'SR_win_mu', 'DstVeto_win_e', 'DstVeto_win_mu', 'SR_sb_e', 'SR_sb_mu']
    m = _mods(ch)
    free = lambda key: {n for n, v in m[key].items() if v['type'] == 'normfactor'}
    for t in ('SR_win_e', 'DstVeto_win_e'):
        assert free((t, DTAU)) == {'mu_Dlnu', 'mu_RD'} and free((t, DL)) == {'mu_Dlnu'}
        assert free((t, DSTTAU)) == {'mu_Dstlnu', 'mu_RDst'} and free((t, DSTL)) == {'mu_Dstlnu'}
        assert free((t, 'bkg_combinatorial_Dtaunu')) == {'mu_RD'} and free((t, 'bkg_fakeD_Dsttaunu')) == {'mu_RDst'}
        assert 'slow_pi0_eff' in m[t, DSTL] and 'random_pi0' not in m[t, DSTL] and 'random_pi0' in m[t, 'bkg_fakeD']
    assert not free(('SR_sb_mu', 'bkg_fakeD')) and 'random_pi0' not in m['SR_sb_mu', 'bkg_fakeD']
    for (t, s), x in m.items():                                 # one set of factors per channel, on all of the fake D and nothing else
        assert [n for n, v in x.items() if v['type'] == 'shapefactor'] == ([f'shape_fakeD_{t.split("_")[-1]}'] if s.startswith('bkg_fakeD') else [])
    y = {(c['name'], s['name']): sum(s['data']) for c in ch for s in c['samples']}
    for ch_ in ('e', 'mu'):                                     # moving events between the two regions keeps their sum
        for s, n in (('bkg_fakeD', 'random_pi0'), (DTAU, 'random_pi0'), (DSTL, 'slow_pi0_eff')):
            up = [y[f'{r}_win_{ch_}', s] * (m[f'{r}_win_{ch_}', s][n]['data']['hi'] - 1) for r in ('SR', btp.VETO)]
            assert up[1] > 0 and abs(sum(up)) < 1e-9 * y[f'SR_win_{ch_}', s]
    assert m['SR_win_e', 'bkg_continuum']['qq_e']['data']['hi'] == 1.11 and 'fakeL_size_mu' in m['SR_win_mu', 'bkg_fakeL_Dtaunu']
    v = _mods(rf.build_spec(arrays, info, 'veto', QQ)[0])
    names = {n for mods in v.values() for n in mods}
    assert not any(t == 'SR_win_e' or t == 'SR_win_mu' for t, _ in v)
    assert 'mu_RD' not in names and 'slow_pi0_eff' not in names and {'RD_SM', 'mu_RDst', 'random_pi0'} <= names
    assert v['DstVeto_win_e', DTAU]['RD_SM']['data']['hi'] == 1.15
    fixed = _mods(rf.build_spec(arrays, info, 'joint', QQ, follow=())[0])
    assert 'mu_RD' in fixed['SR_win_e', DTAU] and not any('mu_RD' in x for (t, s), x in fixed.items() if s.startswith('bkg'))
    with pytest.raises(ValueError, match='rerun script 7'):
        rf.build_spec(arrays, dict(info, terms={t: d for t, d in info['terms'].items() if d['region'] == 'SR'}), 'veto', QQ)


def test_full_window():
    """Stage full: the window is the sum of the SR and the D* veto region, nothing in it depends on the slow pi0, R(D*) is constrained to the
    error of the world average, and the injected R(D+) comes back."""
    arrays, info = _templates()
    info['normsys'][btp.TRANSFER_YIELD_NP]['DstVeto_win_e'] = 0.09
    del arrays['SR_win_mu|bkg_continuum|weights|none'], arrays['SR_win_mu|bkg_continuum|weights_sumw2|none']     # only in one of the two
    a, i = rf.add_full(arrays, info)
    assert set(i['terms']) - set(info['terms']) == {'Full_win_e', 'Full_win_mu'} and 'Full_win_e' not in info['terms']
    for k in (k for k in a if k.startswith('Full_')):
        assert np.allclose(a[k], sum(arrays.get(k.replace('Full', r), 0.0) for r in ('SR', btp.VETO)))
    assert set(a) - set(arrays) == {k.replace('SR_win', 'Full_win') for k in arrays if k.startswith('SR_win')} | {
        k.replace('DstVeto_win', 'Full_win') for k in arrays if k.startswith('DstVeto_win')}
    y = [sum(arrays[f'{r}_win_e|{c}|nominal'].sum() for c in btp.COMPONENTS) for r in ('SR', btp.VETO)]
    assert np.isclose(i['normsys'][btp.TRANSFER_YIELD_NP]['Full_win_e'], (0.045 * y[0] + 0.09 * y[1]) / sum(y))
    again = rf.add_full(a, i)
    assert again[1] == i and all((again[0][k] == a[k]).all() for k in a) and set(rf.add_full(arrays, i)[0]) == set(a)
    channels, groups = rf.build_spec(arrays, info, 'full', QQ)
    m, model = _mods(channels), rf.Model(channels)
    assert [c['name'] for c in channels] == ['Full_win_e', 'Full_win_mu', 'SR_sb_e', 'SR_sb_mu']
    names = {n for x in m.values() for n in x}
    assert not names & {'random_pi0', 'slow_pi0_eff', 'mu_RDst', 'RD_SM'}
    assert {n for n in names if n.startswith('fakeD_slope')} == {'fakeD_slope_missm2_Full', 'fakeD_slope_pDl_Full'}
    for s in (DSTTAU, 'bkg_fakeD_Dsttaunu', 'bkg_combinatorial_Dsttaunu'):
        assert np.isclose((m['Full_win_e', s]['RDst_WA']['data']['hi'] - 1) * rf.R_SM['mu_RDst'], rf.RDST_WA[1])
    both = rf.Model(rf.build_spec(arrays, info, 'joint', QQ, min_events=0)[0])
    one, _ = rf.build_spec(arrays, info, 'full', QQ, min_events=0)
    one = rf.Model(one)
    p, q = both.expected(both.point(mu_RD=1.3)), one.expected(one.point(mu_RD=1.3))
    assert np.allclose(q[one.slices['Full_win_e']], p[both.slices['SR_win_e']] + p[both.slices['DstVeto_win_e']])
    p, q = both.expected(both.point(mu_RDst=rf.RDST_WA[0] / rf.R_SM['mu_RDst'])), one.expected(one.point(RDst_WA=rf.wa_point()))
    assert np.allclose(q[one.slices['Full_win_e']], p[both.slices['SR_win_e']] + p[both.slices['DstVeto_win_e']])
    r = model.fit(model.expected(model.point(mu_RD=1.3)))
    assert r['valid'] and abs(r['value'][model.index('mu_RD')] - 1.3) < 1e-3 and abs(r['value'][model.index('RDst_WA')]) < 1e-3
    assert np.allclose(rf.data_from(arrays, info, groups, model), model.expected(model.start))
    broken = dict(info, terms={t: dict(d, edges=[d['edges'][0], [1, 2, 3, 5]]) if t == 'DstVeto_win_e' else d for t, d in info['terms'].items()})
    with pytest.raises(ValueError, match='rerun script 7'):
        rf.build_spec(arrays, broken, 'full', QQ)


def test_bins_without_fakeD():
    """Template bins without fake D in the sidebands join their neighbors: every factor of the fake D is measured."""
    arrays, info = _templates()
    for k in arrays:
        if k.startswith('SR_sb_e|bkg_fakeD'):
            arrays[k] = arrays[k].copy()
            arrays[k][1] = 0.0
            arrays[k][3, 2] = 0.0
    channels, groups = rf.build_spec(arrays, info, 'joint', QQ)
    fake = np.bincount(groups['SR_win_e'].ravel(), btp.template(arrays, 'SR_sb_e', 'bkg_fakeD')[0].ravel())
    model = rf.Model(channels)
    assert fake.min() >= rf.MIN_EVENTS and len(fake) < groups['SR_win_mu'].max() + 1
    err = np.sqrt(np.diag(model.expected_cov()))[model.shape]
    assert err.max() < 0.5 and model.fit(model.expected(model.start))['valid']


def test_ratio_slopes():
    """Four slopes of the fake D ratio window / sidebands: their size by hand (the parts add up to the whole fake D), none in the
    sidebands; an injected slope is found by the fit and would bias the results without them."""
    arrays, info = _templates()
    channels, groups = rf.build_spec(arrays, info, 'joint', QQ)
    m, slopes = _mods(channels), [f'fakeD_slope_{v}_{r}' for v in rf.SLOPES for r in ('SR', btp.VETO)]
    has = {k: {n for n in x if n in slopes} for k, x in m.items()}
    for (t, s), x in has.items():
        assert x == ({f'fakeD_slope_{v}_{info["terms"][t]["region"]}' for v in rf.SLOPES} if s.startswith('bkg_fakeD') and '_win_' in t else set())
    t = 'SR_win_e'
    u = 0.1 * np.array([-0.75, -0.25, 0.25, 0.75])[:, None] * np.ones((1, 3))
    want = np.bincount(groups[t].ravel(), (btp.template(arrays, t, 'bkg_fakeD')[0] * u).ravel())
    data = {s['name']: np.array(s['data']) for c in channels if c['name'] == t for s in c['samples']}
    got = sum(np.array(m[t, s]['fakeD_slope_missm2_SR']['data']['hi_data']) - data[s] for s in data if s.startswith('bkg_fakeD'))
    assert np.allclose(got, want)
    model = rf.Model(channels)
    y = model.expected(model.point(fakeD_slope_missm2_SR=0.8))
    r = model.fit(y)
    k = [model.index(n) for n in slopes]
    assert r['valid'] and (r['error'][k] < 1).all() and 0 < r['value'][k[0]] < 0.8 + 1e-6 and r['nll'] < 0.5 * 0.8 ** 2 + 1e-6
    held = np.sqrt(np.diag(model.expected_cov(fixed=slopes)))
    assert all(r['error'][model.index(n)] > held[model.index(n)] for n in rf.RESULT['joint'])


def test_against_pyhf():
    """The same minimum, values and errors as pyhf's own fit of the full workspace (staterror as parameters), on fluctuated
    data; the expected errors agree with those of the fit of Asimov data."""
    import pyhf
    arrays, info = _templates()
    channels, _ = rf.build_spec(arrays, info, 'joint', QQ)
    model = rf.Model(channels)
    truth = model.point(mu_RD=1.3, mu_RDst=0.8, random_pi0=0.5, bbbar_transfer=-0.7)
    data = np.random.default_rng(3).poisson(model.expected(truth)).astype(float)
    mine = model.fit(data)
    assert mine['valid']
    ws = pyhf.Workspace(rf.workspace(channels, {c: data[model.slices[c]] for c in model.order}, 'joint'))
    full = ws.model(modifier_settings=dict(normsys=dict(interpcode='code4'), histosys=dict(interpcode='code4p')))
    aux = np.asarray(full.config.auxdata)
    obs = np.concatenate([data, aux])
    pyhf.set_backend('numpy', pyhf.optimize.minuit_optimizer(tolerance=0.01, maxiter=1000000))
    par, twice = pyhf.infer.mle.fit(obs, full, return_uncertainties=True, return_fitted_val=True)
    par = np.asarray(par)
    for n in rf.RESULT['joint'] + ('mu_Dlnu', 'random_pi0', 'bbbar_transfer', 'fakeD_slope_missm2_SR'):
        v, e = par[full.config.par_slice(n)][0]
        i = model.index(n)
        assert abs(mine['value'][i] - v) < 0.03 * e and abs(mine['error'][i] / e - 1) < 0.03, (n, mine['value'][i], v, mine['error'][i], e)
    where = [full.config.par_names.index(n) for n in model.names]
    k = np.flatnonzero(model.shape)
    theirs = par[where][k]
    assert np.abs((mine['value'][k] - theirs[:, 0]) / theirs[:, 1]).max() < 0.05 and np.allclose(mine['error'][k] / theirs[:, 1], 1, atol=0.05)
    mine_at_pyhf = par[where, 0]
    assert model.nll(mine['value'], data) <= model.nll(mine_at_pyhf, data) + 1e-3
    best = lambda p: float(-full.logpdf(p, obs)[0])             # the profiled factors put into pyhf's own likelihood
    p = par[:, 0].copy()
    lam = model.expected(mine['value'])
    g = rf._gamma(lam, data, model.delta)
    p[where] = mine['value']
    for c in model.order:
        p[full.config.par_slice(f'staterror_{c}')] = g[model.slices[c]]
    assert best(p) <= best(par[:, 0]) + 1e-3
    # the errors against the information matrix of the full model, every MC factor a parameter
    x0 = np.array(full.config.suggested_init())
    at = lambda i, d: np.asarray(full.expected_actualdata(x0 + d * (np.arange(len(x0)) == i)))
    J = np.array([(at(i, 1e-3) - at(i, -1e-3)) / 2e-3 for i in range(len(x0))])
    prior = np.zeros(len(x0))
    for n in full.config.par_order:
        q = full.config.param_set(n)
        if q.constrained:
            prior[full.config.par_slice(n)] = 1 / np.square(getattr(q, 'sigmas', np.ones(q.n_parameters)))
    exact = np.linalg.inv((J / full.expected_actualdata(x0)) @ J.T + np.diag(prior))[np.ix_(where, where)]
    assert np.allclose(model.expected_cov(), exact, atol=1e-3 * np.abs(exact).max())
    asimov = model.fit(model.expected(model.start))
    assert np.allclose(asimov['value'], model.start, atol=2e-3)
    err = np.sqrt(np.diag(model.expected_cov()))
    for n in rf.RESULT['joint']:
        assert abs(asimov['error'][model.index(n)] / err[model.index(n)] - 1) < 0.05


def test_error_budget():
    """Every constrained parameter has a group; no part is larger than the total; a held group lowers the error."""
    arrays, info = _templates()
    for stage, names in rf.RESULT.items():
        model = rf.Model(rf.build_spec(arrays, info, stage, QQ)[0])
        for n, b in rf.error_budget(model, names).items():
            assert 0 < b['data statistics'] < b['total'] and all(0 <= v < b['total'] for k, v in b.items() if k != 'total')
            assert ('R(D+) at the SM value' in b) == (stage == 'veto') and ('R(D*) at the world average' in b) == (stage == 'full')
            assert b['random slow pi0'] > 0 if stage != 'full' else not {'random slow pi0', 'slow pi0 efficiency'} & set(b)
    bad = [dict(c, samples=[dict(s, modifiers=s['modifiers'] + [rf._normsys('unknown', 1.1)]) for s in c['samples']])
           for c in rf.build_spec(arrays, info, 'veto', QQ)[0]]
    with pytest.raises(ValueError, match='without a group'):
        rf.error_budget(rf.Model(bad), rf.RESULT['veto'])


def test_data_from():
    """Asimov data from other templates: the same templates give the nominal expectation; a fifth more D tau nu everywhere
    (signal and parts) comes back as R(D+) x 1.2."""
    arrays, info = _templates()
    channels, groups = rf.build_spec(arrays, info, 'joint', QQ)
    model = rf.Model(channels)
    assert np.allclose(rf.data_from(arrays, info, groups, model), model.expected(model.start))
    more = dict(arrays)
    for t in info['terms']:
        for c in TRUE:
            for k in [k for k in arrays if k.split('|')[:2] == [t, c] and '|delta|' not in k and 'sumw2' not in k]:
                part = arrays.get(k.replace(f'|{c}|', f'|{c}_Dtaunu|'), arrays[k] if c == DTAU else 0.0)
                more[k] = arrays[k] + 0.2 * part
    r = model.fit(rf.data_from(more, info, groups, model))
    assert abs(r['value'][model.index('mu_RD')] - 1.2) < 0.005 and abs(r['value'][model.index('mu_RDst')] - 1) < 0.005
    with pytest.raises(ValueError, match='other terms or bins'):
        rf.data_from({k: v[:-1] for k, v in arrays.items()}, info, groups, model)


def test_report_numbers():
    """The numbers behind the plots: the sample table, the bands (prefit from the modifiers by hand, postfit below it and equal to
    the error of the yield in the fit), the impacts against a fit with the parameter held."""
    arrays, info = _templates()
    channels, groups = rf.build_spec(arrays, info, 'joint', QQ)
    model = rf.Model(channels)
    cov = model.expected_cov()
    st = rp.stage_info(arrays, info, 'joint', QQ, channels, groups, model, dict(cov=cov, value=model.start, valid=True, nll=0.0))
    tab = st['samples'].set_index(['region', 'sample', 'modifier'])
    assert abs(tab.loc[('SR_win_e', 'bkg_continuum', 'qq_e'), 'up'] - 0.11) < 1e-12
    assert abs(tab.loc[('SR_win_e', btp.GAP, 'dss_broad_gap_size'), 'down'] + 0.86 / 1.86) < 1e-9
    y = st['samples'].drop_duplicates(['region', 'sample']).groupby('region')['yield'].sum()
    for t in model.order:
        lam, pre, post = rp.band(st, t, np.ones((1, 12)))
        assert abs(lam[0] - y[t]) < 1e-6 * y[t] and abs(st['data'][t].sum() - y[t]) < 1e-6 * y[t] and 0 < post[0]
    t = 'SR_sb_e'                                                     # few parameters act here
    lam, pre, post = rp.band(st, t, np.ones((1, 12)))
    s = st['samples'][(st['samples'].region == t) & ~st['samples'].type.isin(['normfactor', 'shapefactor'])]
    total = (0.5 * (s.up - s.down) * s['yield']).groupby(s.modifier).sum()
    mc = sum(np.sum(np.square(m['data'])) for c in channels if c['name'] == t for x in c['samples'] for m in x['modifiers'] if m['type'] == 'staterror')
    assert abs(pre[0] / np.sqrt((total ** 2).sum() + mc) - 1) < 0.02
    assert 0.95 < post[0] / np.sqrt(lam[0]) < 1.001                   # the fitted sideband yield is as good as its counts
    for poi in rf.RESULT['joint']:
        imp, k, F = rp.impacts(st, poi), model.index(poi), np.linalg.inv(cov)
        for n in ('bbbar_transfer', 'random_pi0', 'mu_Dlnu'):
            i = model.index(n)
            rest = [j for j in range(len(cov)) if j != i]
            shift = -np.linalg.solve(F[np.ix_(rest, rest)], F[rest, i]) * np.sqrt(cov[i, i])
            assert abs(shift[rest.index(k)] - imp[i]) < 1e-8


def test_fakeD_from_sidebands():
    """Any shape and yield of the fake D that the window and the sidebands share leaves the results alone, also when it looks like
    D* tau nu; a held shape (as before b10-fakeD-shape) gives a bias. The expected errors hold in toys."""
    arrays, info = _templates()
    channels, groups = rf.build_spec(arrays, info, 'joint', QQ)
    model = rf.Model(channels)
    names, lam = rf.RESULT['joint'], model.expected(model.start)
    fake = model.jacobian(model.start)[model.shape].sum(axis=0)              # the expected fake D per bin
    k = {t: model.shape_bins[t] for t in model.order}
    assert all((k[t] == k[f'SR_sb_{t.split("_")[-1]}']).all() for t in k) and model.shape.sum() == sum(len(k[f'SR_sb_{c}']) for c in ('e', 'mu'))
    data = lam.copy()
    for t in model.order:
        x = np.bincount(groups[t].ravel(), np.repeat(np.linspace(-1, 1, 4), 3)) / np.bincount(groups[t].ravel())
        data[model.slices[t]] += (0.1 * x - 0.05) * fake[model.slices[t]]
    r = model.fit(data)
    assert r['valid'] and all(abs(r['value'][model.index(n)] - 1) < 1e-3 for n in names) and abs(r['nll']) < 1e-4
    held = model.expected_cov(fixed={n for n, s in zip(model.names, model.shape) if s or n.startswith('fakeD_slope')})
    J = model.jacobian(model.start)
    bias = (held @ (J / (lam + (lam * model.delta) ** 2)) @ (data - lam))[model.index('mu_RDst')]
    assert abs(bias) > 0.05
    rng, fits = np.random.default_rng(5), []
    for _ in range(100):                                                     # data, MC statistics and the constrained parameters vary
        truth = np.where(model.free, 1.0, rng.standard_normal(len(model.names)))
        toy = rng.poisson(model.expected(truth) * np.clip(1 + model.delta * rng.standard_normal(len(lam)), 0, None)).astype(float)
        f = model.fit(toy)
        assert f['valid']
        fits.append([f['value'][model.index(n)] for n in names])
    err = np.sqrt(np.diag(model.expected_cov()))[[model.index(n) for n in names]]
    pull = (np.array(fits) - 1) / err
    assert np.abs(pull.mean(axis=0)).max() < 0.35 and np.abs(pull.std(axis=0) - 1).max() < 0.25


def test_against_cabinetry():
    """cabinetry's own fit of the full workspace (Asimov data) and its prediction after the fit: same errors, correlations and band
    (with the MC statistics) as the figures use."""
    cabinetry = pytest.importorskip('cabinetry')
    arrays, info = _templates()
    channels, groups = rf.build_spec(arrays, info, 'joint', QQ)
    model = rf.Model(channels)
    lam = model.expected(model.start)
    full, data = cabinetry.model_utils.model_and_data(rf.workspace(channels, {c: lam[model.slices[c]] for c in model.order}, 'joint'))
    theirs = cabinetry.fit.fit(full, data)
    st = rp.stage_info(arrays, info, 'joint', QQ, channels, groups, model, model.fit(lam))
    mine = rp.cabinetry_results(st)
    i = [list(theirs.labels).index(n) for n in mine.labels]
    assert np.allclose(theirs.bestfit[i], mine.bestfit, atol=0.01) and np.allclose(theirs.uncertainty[i] / mine.uncertainty, 1, atol=0.05)      # HESSE; exact: test_against_pyhf
    assert np.allclose(theirs.corr_mat[np.ix_(i, i)], mine.corr_mat, atol=0.05)
    a = cabinetry.model_utils.prediction(full, fit_results=theirs)
    b, d = rp.cabinetry_prediction(st)
    assert a.model.config.channels == b.model.config.channels and np.allclose(d, data[:len(d)])
    for k in range(len(model.order)):
        assert np.allclose(np.sum(a.model_yields[k], axis=0), np.sum(b.model_yields[k], axis=0))
        assert np.allclose(np.array(a.total_stdev_model_bins[k][-1]) / b.total_stdev_model_bins[k][-1], 1, atol=0.03)
        assert abs(a.total_stdev_model_channels[k][-1] / b.total_stdev_model_channels[k][-1] - 1) < 0.03


def test_script(tmp_path, capsys):
    """Script 15 from the template files to its outputs: the injected rates come back, and are biased when the D(*)taunu parts
    of the backgrounds do not follow them."""
    arrays, info = _templates()
    base = str(tmp_path / 'bbbar_sr_templates_toy')
    np.savez(base + '.npz', **arrays)
    json.dump(info, open(base + '.json', 'w'))
    rows = [dict(np=n, term=t, component=c, nominal=a.sum(), delta=d.sum(), shape_rel=np.abs(d).sum() / a.sum())
            for t in info['terms'] for c in btp.COMPONENTS for n in NPS
            for a, d in [(arrays[f'{t}|{c}|nominal'], arrays[f'{t}|{c}|delta|{n}'])]]
    pd.DataFrame(rows).to_csv(base + '_summary.csv', index=False)
    spec = importlib.util.spec_from_file_location('s15', os.path.join(ROOT, 'scripts', '15_RD_fit.py'))
    s15 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s15)
    s15.OUT_DIR, s15.PLOT_DIR = str(tmp_path), str(tmp_path / 'plots')
    s15.main(['--templates', base + '.npz', '--workspace', str(tmp_path / 'ws')])
    doc = json.load(open(tmp_path / 'rdfit_toy.json'))
    assert doc['meta']['data'] == 'Asimov only' and list(doc['stages']) == ['veto', 'full', 'joint']
    for stage, res in doc['stages'].items():
        for r in res['shifted']:
            assert r['valid']
            if r['shifted'] == 'RDst_WA':                        # more D* tau nu than the constraint wants: counted as D tau nu
                assert stage == 'full' and r['value'] > 1.002
            elif r['model'] == 'nominal':
                assert abs(r['value'] - r['truth']) < 0.02 * r['error']
            elif r['shifted'] == r['parameter']:
                assert r['value'] > r['truth'] + 0.002
        assert ('RDst_WA' in {r['shifted'] for r in res['shifted']}) == (stage == 'full')
        assert res['linked']['valid'] and set(res['linked']['error']) == set(rf.RESULT[stage])
        for y, d in res['linked']['shift'].items():              # the parts are 5 % more frequent, the nominal fit does not know it
            assert abs(d[y] - 0.05) < 0.02 and all(1e-6 < abs(d[n]) < 0.05 for n in rf.RESULT[stage])
        assert os.path.getsize(tmp_path / 'ws' / f'rdfit_{stage}_workspace.json') > 1000
    tab = pd.read_csv(tmp_path / 'rdfit_toy_parameters.csv')
    assert set(tab.stage) == {'veto', 'full', 'joint'} and (tab[~tab.free].error <= 1.0001).all()
    text = capsys.readouterr().out
    assert os.path.getsize(tmp_path / 'plots' / 'rdfit_toy.pdf') > 1000 and 'made of' in text and '(50 pages)' in text
    assert 'cabinetry is not installed' in text or (os.path.getsize(tmp_path / 'plots' / 'rdfit_toy_cabinetry.pdf') > 1000 and '(34 pages' in text)
    c = pd.read_csv(tmp_path / 'rdfit_toy_correlation_joint.csv', index_col=0)
    assert list(c.index) == list(c.columns) and np.allclose(np.diag(c), 1) and np.allclose(c, c.T) and 'mu_RD' in c
    assert not any(n.startswith('shape_') for n in c) and not tab.parameter.str.startswith('shape_').any()
    fake = pd.read_csv(tmp_path / 'rdfit_toy_fakeD.csv')
    fake = fake[(fake.stage == 'joint') & (fake.channel == 'e')]
    assert abs(fake.fakeD_SR_sb.sum() / arrays['SR_sb_e|bkg_fakeD|weights|tuned'].sum() - 1) < 1e-4 and (fake.error > 0).all()
    assert (fake.error > 0.99 / np.sqrt(fake.all_SR_sb + fake.all_SR_win + fake.all_DstVeto_win)).all()
    samples = pd.read_csv(tmp_path / 'rdfit_toy_samples.csv')
    assert set(samples.stage) == {'veto', 'full', 'joint'} and {'normfactor', 'shapefactor', 'normsys', 'histosys', 'staterror'} == set(samples.type)
    with pytest.raises(SystemExit, match='needs --tag'):
        s15.main(['--templates', base, '--asimov-from', base])
    s15.main(['--templates', base, '--stages', 'veto', '--asimov-from', base, '--tag', 'same'])
    same = json.load(open(tmp_path / 'rdfit_same.json'))['stages']['veto']['asimov_from']
    assert same['valid'] and abs(same['mu_RDst']['shift']) < 1e-3
