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
            terms[t] = dict(channel=ch, region=region, interval=kind, edges=[np.linspace(0, 1, n + 1).tolist() for n in shape])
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
    """Every fit bin has the minimum, is a rectangle of neighboring bins, and the yields add up."""
    rng = np.random.default_rng(1)
    h = rng.exponential(1.0, (20, 20)) * np.exp(-((np.arange(20) - 9) / 4.0) ** 2)[:, None] * 40
    g = rf.merge_groups(h)
    n = np.bincount(g.ravel(), h.ravel())
    assert n.min() >= rf.MIN_EVENTS and abs(n.sum() - h.sum()) < 1e-9 and set(g.ravel()) == set(range(len(n)))
    for k in range(len(n)):
        i, j = np.where(g == k)
        assert len(i) == (np.ptp(i) + 1) * (np.ptp(j) + 1)
    assert (rf.merge_groups(np.full((3, 2), 50.0)) == np.arange(6).reshape(3, 2)).all()
    assert (rf.merge_groups(np.full((3, 2), 0.1)) == 0).all()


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
        assert free((t, 'bkg_combinatorial_Dtaunu')) == {'mu_RD'} and free((t, 'bkg_fakeD_Dsttaunu')) == {'mu_RDst', 'mu_fakeD_e'}
        assert 'slow_pi0_eff' in m[t, DSTL] and 'random_pi0' not in m[t, DSTL] and 'random_pi0' in m[t, 'bkg_fakeD']
    assert free(('SR_sb_mu', 'bkg_fakeD')) == {'mu_fakeD_mu'} and 'random_pi0' not in m['SR_sb_mu', 'bkg_fakeD']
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
    for n in rf.RESULT['joint'] + ('mu_Dlnu', 'mu_fakeD_e', 'random_pi0', 'bbbar_transfer'):
        v, e = par[full.config.par_slice(n)][0]
        i = model.index(n)
        assert abs(mine['value'][i] - v) < 0.03 * e and abs(mine['error'][i] / e - 1) < 0.03, (n, mine['value'][i], v, mine['error'][i], e)
    mine_at_pyhf = np.array([par[full.config.par_slice(n)][0][0] for n in model.names])
    assert model.nll(mine['value'], data) <= model.nll(mine_at_pyhf, data) + 1e-3
    best = lambda p: float(-full.logpdf(p, obs)[0])             # the profiled factors put into pyhf's own likelihood
    p = par[:, 0].copy()
    lam = model.expected(mine['value'])
    g = rf._gamma(lam, data, model.delta)
    for n, v in zip(model.names, mine['value']):
        p[full.config.par_slice(n)] = v
    for c in model.order:
        p[full.config.par_slice(f'staterror_{c}')] = g[model.slices[c]]
    assert best(p) <= best(par[:, 0]) + 1e-3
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
            assert ('R(D+) at the SM value' in b) == (stage == 'veto') and b['random slow pi0'] > 0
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
    channels, _ = rf.build_spec(arrays, info, 'joint', QQ)
    model = rf.Model(channels)
    cov = model.expected_cov()
    st = rp.stage_info(arrays, info, 'joint', QQ, channels, model, dict(cov=cov, value=model.start, valid=True, nll=0.0))
    tab = st['samples'].set_index(['region', 'sample', 'modifier'])
    assert abs(tab.loc[('SR_win_e', 'bkg_continuum', 'qq_e'), 'up'] - 0.11) < 1e-12
    assert abs(tab.loc[('SR_win_e', btp.GAP, 'dss_broad_gap_size'), 'down'] + 0.86 / 1.86) < 1e-9
    y = st['samples'].drop_duplicates(['region', 'sample']).groupby('region')['yield'].sum()
    for t in model.order:
        lam, pre, post = rp.band(st, t, np.ones((1, 12)))
        assert abs(lam[0] - y[t]) < 1e-6 * y[t] and abs(st['data'][t].sum() - y[t]) < 1e-6 * y[t] and 0 < post[0]
    t = 'SR_sb_e'                                                     # few parameters act here
    lam, pre, post = rp.band(st, t, np.ones((1, 12)))
    s = st['samples'][(st['samples'].region == t) & (st['samples'].type != 'normfactor')]
    total = (0.5 * (s.up - s.down) * s['yield']).groupby(s.modifier).sum()
    mc = sum(np.sum(np.square(m['data'])) for c in channels if c['name'] == t for x in c['samples'] for m in x['modifiers'] if m['type'] == 'staterror')
    assert abs(pre[0] / np.sqrt((total ** 2).sum() + mc) - 1) < 0.02
    assert 0.95 < post[0] / np.sqrt(lam[0]) < 1.001                   # the fitted sideband yield is as good as its counts
    for poi in rf.RESULT['joint']:
        imp, k, F = rp.impacts(st, poi), model.index(poi), np.linalg.inv(cov)
        for n in ('bbbar_transfer', 'random_pi0', 'mu_fakeD_e'):
            i = model.index(n)
            rest = [j for j in range(len(cov)) if j != i]
            shift = -np.linalg.solve(F[np.ix_(rest, rest)], F[rest, i]) * np.sqrt(cov[i, i])
            assert abs(shift[rest.index(k)] - imp[i]) < 1e-8


def test_against_cabinetry():
    """cabinetry's own fit of the full workspace (Asimov data) and its prediction after the fit: same errors, correlations and band
    (with the MC statistics) as the figures use."""
    cabinetry = pytest.importorskip('cabinetry')
    arrays, info = _templates()
    channels, _ = rf.build_spec(arrays, info, 'joint', QQ)
    model = rf.Model(channels)
    lam = model.expected(model.start)
    full, data = cabinetry.model_utils.model_and_data(rf.workspace(channels, {c: lam[model.slices[c]] for c in model.order}, 'joint'))
    theirs = cabinetry.fit.fit(full, data)
    st = rp.stage_info(arrays, info, 'joint', QQ, channels, model, model.fit(lam))
    mine = rp.cabinetry_results(st)
    i = [list(theirs.labels).index(n) for n in mine.labels]
    assert np.allclose(theirs.bestfit[i], mine.bestfit, atol=0.01) and np.allclose(theirs.uncertainty[i] / mine.uncertainty, 1, atol=0.02)
    assert np.allclose(theirs.corr_mat[np.ix_(i, i)], mine.corr_mat, atol=0.02)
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
    assert doc['meta']['data'] == 'Asimov only' and set(doc['stages']) == {'veto', 'joint'}
    for stage, res in doc['stages'].items():
        for r in res['shifted']:
            assert r['valid']
            if r['model'] == 'nominal':
                assert abs(r['value'] - r['truth']) < 0.02 * r['error']
            elif r['shifted'] == r['parameter']:
                assert r['value'] > r['truth'] + 0.002
        assert os.path.getsize(tmp_path / 'ws' / f'rdfit_{stage}_workspace.json') > 1000
    tab = pd.read_csv(tmp_path / 'rdfit_toy_parameters.csv')
    assert set(tab.stage) == {'veto', 'joint'} and (tab[~tab.free].error <= 1.0001).all()
    text = capsys.readouterr().out
    assert os.path.getsize(tmp_path / 'plots' / 'rdfit_toy.pdf') > 1000 and 'made of' in text and '(35 pages)' in text
    assert 'cabinetry is not installed' in text or (os.path.getsize(tmp_path / 'plots' / 'rdfit_toy_cabinetry.pdf') > 1000 and '(24 pages' in text)
    c = pd.read_csv(tmp_path / 'rdfit_toy_correlation_joint.csv', index_col=0)
    assert list(c.index) == list(c.columns) and np.allclose(np.diag(c), 1) and np.allclose(c, c.T) and 'mu_RD' in c
    samples = pd.read_csv(tmp_path / 'rdfit_toy_samples.csv')
    assert set(samples.stage) == {'veto', 'joint'} and {'normfactor', 'normsys', 'histosys', 'staterror'} == set(samples.type)
    with pytest.raises(SystemExit, match='needs --tag'):
        s15.main(['--templates', base, '--asimov-from', base])
    s15.main(['--templates', base, '--stages', 'veto', '--asimov-from', base, '--tag', 'same'])
    same = json.load(open(tmp_path / 'rdfit_same.json'))['stages']['veto']['asimov_from']
    assert same['valid'] and abs(same['mu_RDst']['shift']) < 1e-3
