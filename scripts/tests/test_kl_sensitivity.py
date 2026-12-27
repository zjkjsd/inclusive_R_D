"""Tests of the K_L sensitivity test (Part C, step C1; scripts/tools/kl_sensitivity.py, scripts/16_KL_sensitivity.py) on made-up
templates and samples: no ntuples, no Belle II data."""
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for d in ('tools', 'tests'):
    sys.path.insert(0, os.path.join(ROOT, 'scripts', d))
import bbbar_io as bio            # noqa: E402
import bbbar_model as bm          # noqa: E402
import bbbar_templates as btp     # noqa: E402
import kl_sensitivity as ks       # noqa: E402
import rd_fit as rf               # noqa: E402
import test_rd_fit as tr          # noqa: E402

K = np.arange(ks.KMAX + 1)


def _script(name):
    spec = importlib.util.spec_from_file_location('s' + name.split('_')[0], os.path.join(ROOT, 'scripts', name))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _poisson(mean):
    from scipy.stats import poisson
    p = poisson.pmf(K, np.asarray(mean)[..., None])
    p[..., -1] += 1 - p.sum(axis=-1)
    return np.moveaxis(p, -1, 0)


def _sr(arrays, info, mean):
    """K_L classes of the made-up templates of test_rd_fit; mean(component, MissM2 on a 0-1 scale, term) = mean number of K_L."""
    sr = {}
    x = (np.arange(4) + 0.5)[:, None] / 4 * np.ones((1, 3))
    for t in info['terms']:
        for c in info['components'] + info['other_components']:
            h, w2 = btp.template(arrays, t, c)
            p = _poisson(mean(c, x, t))
            sr.update({f'{t}|{c}|n': h * p, f'{t}|{c}|w2': w2 * p})
            if btp.SR_WEIGHTS.get(btp.weight_group(c)) == 'tuned':
                sr[f'{t}|{c}|d|N1'] = h * (x - 0.4)
    for ch in ('e', 'mu'):                                     # the same bins in the window and the sidebands here
        for what in ('n', 'w2', 'd|N1'):
            sr[f'{ks.SB_ON_WIN}_sb_{ch}|{ks.FAKED}|{what}'] = sr[f'SR_sb_{ch}|{ks.FAKED}|{what}']
            if what != 'd|N1':
                for c in info['components'] + info['other_components']:
                    sr[f'{ks.LOWQ2}_win_{ch}|{c}|{what}'] = 0.3 * sr[f'SR_win_{ch}|{c}|{what}']
    return sr


def _cr():
    """A control region with one term, two parameters and one bin each."""
    bb, qq = np.array([[60., 30.], [30., 30.], [10., 20.]] + [[0., 0.]] * (ks.KMAX - 2)), np.zeros((ks.KMAX + 1, 2))
    qq[:2] = [[5., 5.], [5., 5.]]
    meta = dict(fitted=['N1', 'norm'], held=[], sigma=dict(refit=[0.1, 0.1], refit_free=[0.1, 0.1]), terms={'CC_win_e': dict(region='CC', channel='e')},
                checks=[dict(eps=0.2, full=dict(N1=0.01, norm=0.02), linear=dict(N1=0.012, norm=0.02))])
    R = np.array([[0.01, -0.01], [0.002, 0.003]])
    return {'CC_win_e|bb': bb, 'CC_win_e|qq': qq, 'CC_win_e|refit': R, 'CC_win_e|refit_free': 2 * R}, meta


def test_weights():
    y = np.array([50., 30., 15., 5.] + [0.] * (ks.KMAX - 3))
    a = ks.relative(0.2, y)
    assert abs(a @ y) < 1e-12 and np.allclose((1 + a) / (1 + a[0]), 1.2 ** K) and np.allclose(ks.relative(0.2), 1.2 ** K - 1)
    df = pd.DataFrame({ks.KL: [0, 2, 40]})
    assert list(ks.classes(df)) == [0, 2, ks.KMAX]
    for bad in (pd.DataFrame({'x': [1]}), pd.DataFrame({ks.KL: [1, np.nan]}), pd.DataFrame({ks.KL: [-1]})):
        with pytest.raises(ValueError, match=ks.KL):
            ks.classes(bad)


def test_no_shift():
    """The same number of K_L in every component and bin: the normalized weight changes nothing, the raw one scales everything."""
    arrays, info = tr._templates()
    s = ks.Shifts(arrays, info, tr.QQ, 'joint', _sr(arrays, info, lambda c, x, t: 0.7 + 0 * x))
    for norm in ('Dlnu', 'own'):
        assert np.allclose([r['shift'] for r in s.shift(0.2, norm=norm, tuning='fixed', fakeD='mc')], 0, atol=1e-9)
    parts, _ = s.delta(0.2, norm='raw')
    raw = (1.2 ** K) @ _poisson(0.7)
    assert np.allclose(sum(parts.values()), (raw - 1) * s.lam)


def test_shift():
    """Pseudo-data and shifts against templates that are weighted by hand; linear shift against the full fit; the sum of the parts."""
    arrays, info = tr._templates()
    mean = lambda c, x, t: (0.4 if c == ks.QQ else 0.7) * (0.6 + 0.8 * x) * (1.1 if c in btp.COMPONENTS else 1)
    sr = _sr(arrays, info, mean)
    s = ks.Shifts(arrays, info, tr.QQ, 'joint', sr)
    for eps in (0.2, -0.2):
        N = (1 + eps) ** K @ s.yields(ks.DL) / s.yields(ks.DL).sum()
        other = {}
        for k, a in arrays.items():
            t, c = k.split('|')[:2]
            if c not in s.comps or '|delta|' in k or 'sumw2' in k:
                other[k] = a
                continue
            w = np.tensordot((1 + eps) ** K, sr[f'{t}|{c}|n'], 1) / np.where(sr[f'{t}|{c}|n'].sum(axis=0) > 0, sr[f'{t}|{c}|n'].sum(axis=0), 1)
            y = s.yields(c, info['terms'][t]['channel'])
            other[k] = a * w / (N if c != ks.QQ else (1 + eps) ** K @ y / y.sum())
        data = rf.data_from(other, info, s.groups, s.model)
        parts, var = s.delta(eps)
        assert np.allclose(s.lam + sum(parts.values()), data) and (var >= 0).all() and var.max() > 0
        full = s.model.fit(data)
        for r in s.shift(eps, norm='Dlnu', tuning='fixed', fakeD='mc'):                     # against MIGRAD
            assert r['valid'] and full['valid'] and abs(r['shift'] - (full['value'][s.model.index(r['parameter'])] - 1)) < 0.02 * r['error']
            assert abs(sum(v for k, v in r.items() if k.startswith('from ')) - r['linear']) < 1e-9 and 0 < r['mc_error'] < r['error']
        value, ok = s.fit(data)
        assert ok and full['nll'] - 1e-3 < s.model.nll(value, data) <= full['nll'] + 1e-6
    small = s.shift(0.01, norm='Dlnu', tuning='fixed', fakeD='mc')[0]
    assert abs(small['shift'] - small['linear']) < 0.02 * abs(small['linear']) and small['linear'] > 0.01
    broken = dict(sr, **{f'SR_win_e|{ks.DL}|n': 1.01 * sr[f'SR_win_e|{ks.DL}|n']})
    with pytest.raises(ValueError, match='--refill'):
        ks.Shifts(arrays, info, tr.QQ, 'joint', broken)


def test_variants():
    """The moved tuning and the fake D from the sidebands, by hand."""
    arrays, info = tr._templates()
    cr, meta = _cr()
    sr = _sr(arrays, info, lambda c, x, t: 0.5 + 0.5 * x)
    s = ks.Shifts(arrays, info, tr.QQ, 'joint', sr, cr, meta)
    a, qq = ks.relative(0.2, s.yields(ks.DL)), ks.relative(0.2, cr['CC_win_e|qq'].sum(axis=1))
    d = cr['CC_win_e|refit'] @ (a @ cr['CC_win_e|bb'] + qq @ cr['CC_win_e|qq'])
    got = s.tuned_shift(0.2, 'Dlnu', 'refit')
    assert np.allclose([got['N1'], got['norm']], d) and np.allclose(list(s.tuned_shift(0.2, 'Dlnu', 'refit_free').values()), 2 * d)
    raw = ks.relative(0.2)
    assert np.allclose(list(s.tuned_shift(0.2, 'raw', 'refit').values()), cr['CC_win_e|refit'] @ (raw @ (cr['CC_win_e|bb'] + cr['CC_win_e|qq'])))
    fixed, moved = s.delta(0.2)[0], s.delta(0.2, tuning='refit')[0]
    want = [np.bincount(s.groups[t].ravel(), sum(-d[0] * sr[f'{t}|{c}|d|N1'] for c in btp.COMPONENTS + ('bkg_fakeL', ks.FAKED)).ravel()) for t in s.model.order]
    assert np.allclose(moved[ks.TUNED], np.concatenate(want)) and not fixed[ks.TUNED].any() and np.allclose(fixed['fake D'], moved['fake D'])
    # fake D with the same K_L number per bin in the window and the sidebands: nothing is left; with more in the window: the difference
    assert np.allclose(s.delta(0.2, fakeD='sidebands')[0]['fake D'], 0, atol=1e-9) and np.abs(fixed['fake D']).max() > 1
    more = ks.Shifts(arrays, info, tr.QQ, 'joint', _sr(arrays, info, lambda c, x, t: 0.5 + 0.5 * x + 0.3 * (t != 'SR_sb_e')), cr, meta)
    left = more.delta(0.2, fakeD='sidebands')[0]['fake D']
    win, sb = (np.concatenate([np.full(more.model.slices[t].stop - more.model.slices[t].start, t.startswith(p)) for t in more.model.order]) for p in ('SR_win_e', 'SR_sb'))
    assert (left[win] > 0).all() and not left[sb].any()
    with pytest.raises(ValueError, match='fit regions only'):
        s.tuned_shift(0.2, 'own', 'refit')
    nkl = ks.mean_kl(sr, info).set_index(['region', 'component'])
    assert abs(nkl.loc[('SR_win', 'all'), [c for c in nkl if c.startswith('n')]].sum() - 1) < 1e-9
    assert nkl.loc[('SR_win', 'all'), 'mean'] < ks.mean_kl(sr, info, 0.2).set_index(['region', 'component']).loc[('SR_win', 'all'), 'mean']


def test_continuum_part():
    """The continuum events among the fake D keep the yield of the continuum, also in the sidebands of the fake D variant."""
    arrays, info = tr._templates()
    sr = _sr(arrays, info, lambda c, x, t: (0.3 if c == ks.QQ else 0.7) * (0.8 + 0.4 * x))
    plain = ks.Shifts(arrays, info, tr.QQ, 'joint', sr)
    for t in list(info['terms']) + [f'{ks.SB_ON_WIN}_sb_e', f'{ks.SB_ON_WIN}_sb_mu']:
        for k in ('n', 'w2'):
            sr[f'{t}|{ks.FAKED}|{k}_qq'] = 0.25 * sr[f'{t}|{ks.FAKED}|{k}']
    s = ks.Shifts(arrays, info, tr.QQ, 'joint', sr)
    for ch in ('e', 'mu'):
        bb, qq = s.change(0.2, 'Dlnu', ks.FAKED, ch)
        total = sum(s.yields(c, ch, k) for c, k in ((ks.QQ, 'n'), (ks.FAKED, 'n_qq')))
        assert abs(qq @ total) < 1e-9 * total.sum() and np.allclose(s.change(0.2, 'Dlnu', ks.QQ, ch)[1], qq)
        assert np.allclose(bb, ks.relative(0.2, s.yields(ks.DL)))
    t = 'SR_win_e'
    bb, qq = s.change(0.2, 'Dlnu', ks.FAKED, 'e')
    n = sr[f'{t}|{ks.FAKED}|n']
    kl, _, v = s._parts(t, ks.FAKED, (bb, qq), {})
    assert np.allclose(kl, np.tensordot(0.75 * bb + 0.25 * qq, n, 1)) and np.allclose(v, np.tensordot(0.75 * bb ** 2 + 0.25 * qq ** 2, sr[f'{t}|{ks.FAKED}|w2'], 1))
    for norm in ('raw', 'own'):                                # one factor for all events of the component
        assert np.allclose(sum(s.delta(0.2, norm=norm)[0].values()), sum(plain.delta(0.2, norm=norm)[0].values()))
    a, b = (x.delta(0.2, fakeD='sidebands')[0]['fake D'] for x in (s, plain))
    assert np.allclose(a, 0, atol=1e-9) and np.allclose(b, 0, atol=1e-9)
    nkl = ks.mean_kl(sr, info).set_index(['region', 'component'])
    want = sum(sr[f'SR_win_{ch}|{ks.QQ}|n'].sum() + 0.25 * sr[f'SR_win_{ch}|{ks.FAKED}|n'].sum() for ch in ('e', 'mu'))
    assert abs(nkl.loc[('SR_win', ks.ALL_QQ), 'events'] - want) < 1e-6 * want


def test_files(tmp_path):
    """A tuning with another content has another hash; a file is written completely or not at all; a tree without the K_L branch."""
    doc = dict(meta=dict(date='2026-12-27'), parameters=dict(N1=dict(value=0.76)))
    h = ks.tuning_hash(doc)
    assert h == ks.tuning_hash(dict(doc, meta=dict(date='2026-12-28'))) and h != ks.tuning_hash(dict(doc, parameters=dict(N1=dict(value=0.77))))
    path = str(tmp_path / 'x.npz')
    ks.write(path, {'a|n': np.arange(3)}, dict(tuning_hash=h))
    with pytest.raises(TypeError):
        ks.write(path, {'a|n': np.zeros(3)}, dict(bad=object()))
    arrays, meta = ks.read(path)
    assert list(arrays['a|n']) == [0, 1, 2] and meta == dict(tuning_hash=h) and os.listdir(tmp_path) == ['x.npz']
    uproot = pytest.importorskip('uproot')
    s16 = _script('16_KL_sensitivity.py')
    sdir, wdir = tmp_path / 's', tmp_path / 'wc_run1'
    sdir.mkdir(), wdir.mkdir()
    good, bad = {ks.KL: np.zeros(2), 'x': np.zeros(2)}, {'x': np.zeros(2)}
    with uproot.recreate(str(sdir / '4S_run1_deimos_BDT_e_3.root')) as f:
        f['MC_e_loose'], f['MC_e_comb'] = good, good
    with uproot.recreate(str(wdir / 'a.root')) as f:
        f['B0_e'], f['B0_wc_e'] = good, bad

    class Args:
        samples_dir, wc_dir = str(sdir), str(tmp_path / 'wc_{run}')
    import utilities as util
    ts = dict(runs=['run1'], channels=['e'], regions=['CC-comb'])
    s16.check_branch(['sr', 'cr'], ts, Args, util)
    with pytest.raises(SystemExit, match='B0_wc_e'):
        s16.check_branch(['cr'], dict(ts, regions=['CC-comb', 'WC-comb']), Args, util)


def test_from_samples(tmp_path, monkeypatch, capsys):
    """Made-up candidates through scripts 5, 5b, 7 and 16: the K_L classes against templates of weighted candidates, the derivatives and the
    linear response against full calculations, and all outputs of the script."""
    import test_bbbar_fit as tf
    import test_bbbar_tuning as tt
    mt, out = tf.ctx()['mt'], str(tmp_path)
    monkeypatch.setattr(bio, 'SR_MIN_MC', 2)
    rng = np.random.default_rng(7)
    cr = tt._samples(n_comb=1500, n_hadb=400)
    sr = {ch: tf._cr_samples(None, 'SR', seed, n_comb=3000, n_hadb=800) for ch, seed in (('e', 43), ('mu', 44))}
    for s in list(sr.values()):
        for i, c in enumerate((r'$D\tau\nu$', r'$D^\ast\tau\nu$', r'$D^\ast\ell\nu$')):
            s[c] = s[ks.DL].assign(B0_recMissM2=lambda x: x.B0_recMissM2 + 2 * i, p_D_l=lambda x: x.p_D_l * (1 - 0.1 * i))
        for df in s.values():
            df['D_M'] = rng.uniform(1.80, 1.95, len(df))
            df[bio.DST_VETO] = np.where(rng.random(len(df)) < 0.2, 0.14, -1.0)
            df[ks.Q2] = rng.uniform(0, 10, len(df))
        s[ks.FAKED][bm.QQ_COL] = np.where(rng.random(len(s[ks.FAKED])) < 0.2, 1, 0)      # continuum with a fake D
    for s in list(sr.values()) + [x for by in cr.values() for x in by.values()]:
        for df in s.values():
            df[ks.KL] = rng.poisson(np.clip(0.5 + 0.1 * df[bio.MISSM2], 0.05, 1.5))
    nom, alt = tt._tuning().run(cr, tt._data(cr), tt.PRIORS, 'toy', regions=bio.CR_REGIONS, fit_model='kinematic-3d', out_dir=out, plot_dir=out,
                                model_table=mt, plots=False, pd_form=['mx', 'bins'])
    split = {ch: bio.split_dst_veto(s) for ch, s in sr.items()}
    inside, veto = {ch: s[0] for ch, s in split.items()}, {ch: s[1] for ch, s in split.items()}
    _script('5b_BBbkg_c_propagation.py').run_pipeline({ch: dict(cr[ch], SR=inside[ch]) for ch in cr}, 'toy_mx', validate=0, model_table=mt, out_dir=out, tuning=nom)
    tuning = os.path.join(out, 'bbbar_tuning_toy_mx.json')
    if not os.path.exists(tuning):
        json.dump(nom, open(tuning, 'w'))
    tr_ = dict(cc=nom, wc=nom, u=1.0, D=0.05, size=0.05)
    arrays, info, summ = _script('7_BBbkg_sr_templates.py').run(inside, tuning, alt, os.path.join(out, 'bbbar_c_nps_toy_mx.json'), None, 'toy_mx', out_dir=out,
                                                               model_table=mt, transfer=tr_, veto_samples=veto)
    arrays, info = btp.read_templates(os.path.join(out, 'bbbar_sr_templates_toy_mx'))
    f = {}
    for ch in sr:
        f.update(ks.fill_sr(inside[ch], veto[ch], ch, info, nom, mt))
    for t in info['terms']:
        for c in info['components'] + info['other_components']:
            assert np.allclose(f[f'{t}|{c}|n'].sum(axis=0), btp.template(arrays, t, c)[0]) and np.allclose(f[f'{t}|{c}|w2'].sum(axis=0), btp.template(arrays, t, c)[1])
    part = f[f'SR_win_e|{ks.FAKED}|n_qq'].sum() / f[f'SR_win_e|{ks.FAKED}|n'].sum()
    assert 0.1 < part < 0.3 and f'SR_win_e|{ks.DL}|n_qq' not in f and f[f'{ks.SB_ON_WIN}_sb_e|{ks.FAKED}|n_qq'].sum() > 0
    # weights per candidate, one component of each kind
    weighted = {c: df.assign(**{bio.BASE_COL: df[bio.BASE_COL] * 1.2 ** np.minimum(df[ks.KL], ks.KMAX)}) for c, df in inside['e'].items()}
    g = ks.fill_sr(weighted, {}, 'e', dict(info, terms={t: d for t, d in info['terms'].items() if d['region'] == 'SR'}), nom, mt)
    for c in (ks.DL, ks.FAKED, btp.COMPONENTS[0], ks.QQ):
        assert np.allclose(g[f'SR_win_e|{c}|n'].sum(axis=0), np.tensordot(1.2 ** K, f[f'SR_win_e|{c}|n'], 1))
    # the derivatives of the templates
    par = {k: v['value'] for k, v in nom['parameters'].items()}
    h = {}
    for s in (-0.01, 0.01):
        p = {k: dict(v, value=v['value'] + (s if k == 'N1' else 0)) for k, v in nom['parameters'].items()}
        h[s] = ks.fill_sr(inside['e'], veto['e'], 'e', info, dict(nom, parameters=p), mt)
    for c in btp.COMPONENTS + ('bkg_fakeL', ks.FAKED):
        k = f'SR_win_e|{c}'
        d = (h[0.01][f'{k}|n'] - h[-0.01][f'{k}|n']).sum(axis=0)
        assert np.allclose(d, 0.02 * f[f'{k}|d|N1'], atol=1e-3 * np.abs(d).max() + 1e-9)
    # q^2 < 3 GeV^2 and the sidebands in the bins of the window
    both = pd.concat([inside['e'][ks.DL], veto['e'][ks.DL]])
    assert abs(f[f'{ks.LOWQ2}_win_e|{ks.DL}|raw'].sum() - len(both.query(f'1.855 < D_M < 1.885 and {ks.Q2} < 3'))) < 1e-9
    assert abs(f[f'{ks.SB_ON_WIN}_sb_e|{ks.FAKED}|n'].sum() / f[f'SR_sb_e|{ks.FAKED}|n'].sum() - 1) < 1e-9
    # the control regions
    slim = {ch: {r: ks.slim(s) for r, s in by.items()} for ch, by in cr.items()}
    W = bm.ModelWeights(mt)
    c_arr, meta = ks.cr_inputs(slim, nom, W, ks.class_yields(f, info, ks.DL), refits=(-0.2, 0.2))
    size = dict(zip(meta['fitted'], meta['sigma']['refit']))
    for x in meta['checks']:
        d = {n: abs(x['full'][n] - x['linear'][n]) / size[n] for n in x['full']}
        print('largest difference between the full fit and the linear response', max(d, key=d.get), max(d.values()), 'moves', {n: round(v / size[n], 2) for n, v in x['linear'].items()})
        assert max(d.values()) < 0.3 and max(abs(v / size[n]) for n, v in x['linear'].items()) > 0.1
    obj = bio.tuning_objective(slim, nom, W)
    J = obj.jac_theta()
    keep = [n for n in meta['fitted'] if n not in meta['held']]
    step = {n: 0.1 * size[n] for n in keep}
    prior = ks.response(c_arr, meta, {t: J[t] @ np.array([step.get(n, 0.0) for n in meta['fitted']]) for t in J}, 'refit')
    free = [n for n in keep if n not in bm.PARAMETERS and not n.startswith('theta_')]
    assert all(0 <= prior[n] / step[n] < 1.3 for n in free) and all(prior[n] == 0 for n in meta['held'])
    # the whole script, the loading replaced by the made-up samples
    s16 = _script('16_KL_sensitivity.py')
    monkeypatch.setattr(s16, 'OUT_DIR', out)
    monkeypatch.setattr(s16, 'PLOT_DIR', out)
    monkeypatch.setattr(ks, 'EPS', (-0.2, 0.3))                # fewer fits
    monkeypatch.setattr(s16, 'load', lambda region, ch, ts, args, table: sr[ch] if region == 'SR' else cr[ch][region])
    monkeypatch.setattr(bio, 'check_comb_cut', lambda *a: None)
    monkeypatch.setattr(s16, 'check_branch', lambda *a: None)
    monkeypatch.setitem(sys.modules, 'utilities', sys)
    entries = {f'SR|{ch}': dict(n=0.1) for ch in sr}
    json.dump(dict(entries=entries), open(os.path.join(out, 'priors.json'), 'w'))
    args = ['--templates', os.path.join(out, 'bbbar_sr_templates_toy_mx'), '--priors', os.path.join(out, 'priors.json'), '--tuning', tuning]
    s16.main(args)
    text = capsys.readouterr().out
    assert text.count('do not commit') == 2 and '(7 pages)' in text
    s16.main(args)                                             # from the files
    assert 'do not commit' not in capsys.readouterr().out
    base = os.path.join(out, 'kl_sensitivity_toy_mx')
    tab, doc = pd.read_csv(base + '_shifts.csv'), json.load(open(base + '.json'))
    assert set(tab.stage) == {'veto', 'joint'} and len(tab) == 3 * len(ks.EPS) * len(s16.VARIANTS) and tab.valid.all()
    assert doc['meta']['data'] == 'MC only' and len(doc['main']) == 3 * len(ks.EPS) and doc['meta']['kl_change']['0.3'] > 0.05 and all(r['valid'] for r in doc['main'])
    assert all(os.path.getsize(base + x) > 100 for x in ('_nkl.csv', '_tuning.csv', '.pdf'))
    # another tuning under the same name: the script names what to refill
    json.dump(dict(json.load(open(tuning)), config=dict(nom['config'], alpha=0.5)), open(tuning, 'w'))
    with pytest.raises(SystemExit, match='--refill sr cr'):
        s16.main(args)
