"""Tests of the K_L fit to the control regions (Part C, step C2; scripts/tools/kl_fit.py, scripts/17_KL_data_fit.py) on made-up samples: no
ntuples, no Belle II data."""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for d in ('tools', 'tests'):
    sys.path.insert(0, os.path.join(ROOT, 'scripts', d))
import bbbar_io as bio            # noqa: E402
import bbbar_model as bm          # noqa: E402
import kl_fit as kf               # noqa: E402
import kl_sensitivity as ks       # noqa: E402
from test_kl_sensitivity import _script   # noqa: E402

DLNU = np.array([60., 28., 9., 2.5, 0.5, 0., 0.])
C1 = dict(main=[dict(stage=s, parameter=p, eps=e, shift=k * e, error=err) for s, p, k, err in
                (('veto', 'mu_RDst', 0.95, 0.24), ('joint', 'mu_RD', 0.35, 0.20), ('joint', 'mu_RDst', 0.85, 0.21)) for e in ks.EPS])


@pytest.fixture(scope='module')
def toy(tmp_path_factory):
    import test_bbbar_fit as tf
    import test_bbbar_tuning as tt
    out, mt = str(tmp_path_factory.mktemp('t')), tf.ctx()['mt']
    cr = tt._samples(n_comb=1500, n_hadb=400)
    rng = np.random.default_rng(3)
    for by in cr.values():
        for s in by.values():
            for df in s.values():
                df[ks.KL] = rng.poisson(np.clip(0.6 + 0.25 * df[bio.MISSM2], 0.05, 2.5))
            fd = s[ks.FAKED]
            fd[bm.QQ_COL] = np.where(rng.random(len(fd)) < 0.2, 1, 0)
    nom = tt._tuning().run(cr, tt._data(cr), tt.PRIORS, 'toy', regions=bio.CR_REGIONS, fit_model='kinematic-3d', out_dir=out, plot_dir=out,
                           model_table=mt, plots=False, pd_form=['mx'])
    nom = nom[0] if isinstance(nom, (list, tuple)) else nom
    slim = {ch: {r: ks.slim(s) for r, s in by.items()} for ch, by in cr.items()}
    return dict(cr=slim, raw=cr, nom=nom, W=bm.ModelWeights(mt), fit=kf.KLFit(slim, nom, bm.ModelWeights(mt), DLNU))


def test_weighted(toy):
    """The weights by hand: one factor for the BB events, the continuum yield of a region kept, 'own' keeps every yield."""
    s = toy['cr']['e']['CC-comb']
    for eps in (0.2, -0.3):
        w = kf.weighted(toy['cr'], eps, 'Dlnu', DLNU)['e']['CC-comb']
        N = (1 + eps) ** np.arange(ks.KMAX + 1) @ DLNU / DLNU.sum()
        qq0 = qq1 = 0
        for c, df in s.items():
            a = kf.atom(c, df)
            r = w[c][bio.BASE_COL].to_numpy() / df[bio.BASE_COL].to_numpy()
            assert np.allclose(r[a != 2], ((1 + eps) ** ks.classes(df) / N)[a != 2])
            qq0, qq1 = qq0 + df[bio.BASE_COL].to_numpy()[a == 2].sum(), qq1 + w[c][bio.BASE_COL].to_numpy()[a == 2].sum()
        assert qq0 > 0 and abs(qq1 / qq0 - 1) < 1e-9
        own = kf.weighted(toy['cr'], eps, 'own', DLNU)['e']['CC-comb']
        assert all(abs(own[c][bio.BASE_COL].sum() / df[bio.BASE_COL].sum() - 1) < 1e-9 for c, df in s.items())
        part = kf.weighted(toy['cr'], eps, 'Dlnu', DLNU, atoms=(2,))['e']['CC-comb']
        assert all(np.allclose(part[c][bio.BASE_COL], np.where(kf.atom(c, df) == 2, w[c][bio.BASE_COL], df[bio.BASE_COL])) for c, df in s.items())


def test_finds_eps(toy):
    """MC with a known eps as data, on top of the tuned prediction: the full fits and the linear fit return it; nothing at eps = 0."""
    f = toy['fit']
    f.obj.recentre_prior(f.p0)                                # the tuned point is then the minimum of the unchanged MC
    try:
        for norm in kf.NORMS:
            zero = f.linear(f.nu0, norm)
            assert abs(zero['value'][0]) < 1e-3 * zero['error'][0] and np.isclose(zero['error'][0], f.linear(None, norm)['error'][0])
            data = f.objective(kf.weighted(f.samples, 0.05, norm, f.dlnu)).nu(f.p0)
            r = f.linear(data, norm)
            print(norm, r['value'], r['error'], r['corr'])
            assert abs(r['value'][0] - 0.05) < 0.1 * r['error'][0] + 0.005
            for g in ('region', 'D_M', 'lepton', 'source'):
                q = f.linear(data, norm, g)
                assert np.allclose(q['value'], 0.05, atol=0.25 * q['error'].max() + 0.01) and q['p'] > 0.5 and (q['error'] >= r['error'][0] * 0.999).all()
        # an eps in one region only: the regions disagree
        d = f.derivatives('own')
        region = f.obj.terms[0].region
        data = {t.name: f.nu0[t.name] + (d[t.name].sum(axis=1) * 0.3 if t.region == region else 0) for t in f.obj.terms}
        q = f.linear(data, 'own', 'region')
        assert abs(q['value'][0] - 0.3) < 1e-6 and abs(q['value'][1]) < 1e-6 and q['p'] < 0.5
    finally:
        f.obj.recentre_prior(at=False)


def test_missm2(toy):
    """The fit in MissM2 x p_D_l: the parameters are fitted again, then a known eps is found again."""
    raw = {ch: {r: tt_concat(s) for r, s in by.items()} for ch, by in toy['raw'].items()}
    f = kf.KLFit(toy['cr'], kf.with_variables(toy['nom'], 'missm2', toy['cr'], raw), toy['W'], DLNU)
    assert all(t.variables == (bio.MISSM2, bio.PDL) for t in f.obj.terms) and set(kf.with_variables(toy['nom'], 'tuning', None, None)) == set(toy['nom'])
    f.obj.recentre_prior(f.p0)
    data = {t: x.copy() for t, x in f.objective(kf.weighted(f.samples, 0.1, 'Dlnu', f.dlnu)).nu(f.p0).items()}
    assert f.refit(data)                                       # absorbs a part of the change
    s = f.scan(data, 'Dlnu', points=(-0.1, 0.0, 0.1, 0.2))
    x = kf.profile(s.eps_KL, s.chi2)[0]
    r = f.linear(data, 'Dlnu')
    print('missm2', x, r['value'], r['error'])
    assert s.valid.all() and abs(x - 0.1) < 0.02 and abs(r['value'][0] - 0.1) < 0.03 and s.chi2.idxmin() == 2


def tt_concat(s):
    import pandas as pd
    return pd.concat([df[[c for c in bio.LOAD_COLUMNS if c in df]] for df in s.values()], ignore_index=True)


def test_profile_and_limits():
    x = np.linspace(-0.3, 0.3, 7)
    m, lo, hi, c = kf.profile(x, 100 + ((x - 0.07) / 0.04) ** 2)
    assert abs(m - 0.07) < 2e-4 and abs(lo - 0.04) < 3e-4 and abs(hi - 0.04) < 3e-4 and abs(c - 100) < 1e-6
    assert np.isnan(kf.profile(x, x)[0])
    lim = {(r['stage'], r['parameter']): r['eps_max'] for r in kf.limits(C1)}
    assert np.isclose(lim['joint', 'mu_RDst'], 0.07 / 0.85) and np.isclose(lim['joint', 'mu_RD'], 0.2 / 3 / 0.35)
    assert np.isclose(kf.moved(C1, 'joint', 'mu_RD', 0.15), 0.35 * 0.15) and np.isnan(kf.moved(C1, 'joint', 'mu_RD', 0.6))


def test_script(toy, tmp_path, monkeypatch, capsys):
    """The whole script on pseudo-data that were drawn with more K_L."""
    import test_bbbar_tuning as tt
    out = str(tmp_path)
    s17 = _script('17_KL_data_fit.py')
    more = kf.weighted(toy['raw'], 0.15, 'Dlnu', DLNU)
    rng, data = np.random.default_rng(11), {}
    for ch, by in more.items():
        data[ch] = {}
        for r, s in by.items():
            data[ch][r] = tt.pd.concat([df[[c for c in bio.LOAD_COLUMNS if c in df]][rng.random(len(df)) < df[bio.BASE_COL]] for df in s.values()], ignore_index=True)
    tuning = os.path.join(out, 'bbbar_tuning_toy_mx.json')
    json.dump(toy['nom'], open(tuning, 'w'), default=float)
    json.dump(C1, open(os.path.join(out, 'kl_sensitivity_toy_mx.json'), 'w'))
    sr = {f'SR_win_e|{ks.DL}|n': DLNU[:, None, None], f'{ks.LOWQ2}_win_e|{ks.DL}|n': DLNU[:, None, None]}
    h = ks.tuning_hash(json.load(open(tuning)))
    ks.write(os.path.join(out, 'kl_sr_toy_mx.npz'), sr, dict(tuning_hash=h))
    assert np.allclose(s17.dlnu_classes(os.path.join(out, 'kl_sr_toy_mx.npz'), json.load(open(tuning))), DLNU)
    monkeypatch.setattr(s17, 'OUT_DIR', out)
    monkeypatch.setattr(s17, 'PLOT_DIR', out)
    monkeypatch.setattr(s17, 'load', lambda ts, args, table: (toy['cr'], data))
    monkeypatch.setattr(bio, 'check_comb_cut', lambda *a: None)
    monkeypatch.setitem(sys.modules, 'utilities', sys)
    s17.main(['--tuning', tuning, '--variables', 'tuning'])
    text = capsys.readouterr().out
    print(text)
    doc = json.load(open(os.path.join(out, 'kl_fit_toy_mx.json')))
    scan = tt.pd.read_csv(os.path.join(out, 'kl_fit_toy_mx_scan.csv'))
    assert '(3 pages)' in text and scan.valid.all() and len(scan) == 2 * len(kf.SCAN) and doc['verdict']['valid']
    assert abs(scan[scan.eps_KL == 0].chi2.iloc[0] - scan[scan.eps_KL == 0].chi2.iloc[1]) < 1e-3
    for n in kf.NORMS:
        a, b = doc['linear'][n], doc['profile'][n]
        assert b['eps'] is None or abs(a['value'] - b['eps']) < 1.0 * a['error']
    s17.main(['--tuning', tuning])                            # MissM2, compared with the first one
    text = capsys.readouterr().out
    print(text)
    new = json.load(open(os.path.join(out, 'kl_fit_toy_mx_missm2.json')))
    assert 'For comparison' in text and new['meta']['variables'] == 'missm2' and new['verdict']['valid'] and abs(new['profile']['Dlnu']['eps'] - 0.15) < 4 * new['linear']['Dlnu']['error']
    ks.write(os.path.join(out, 'kl_sr_toy_mx.npz'), sr, dict(tuning_hash='other'))
    with pytest.raises(SystemExit, match='another tuning'):
        s17.main(['--tuning', tuning])
    if os.environ.get('KL_KEEP'):
        import shutil
        shutil.copy(os.path.join(out, 'kl_fit_toy_mx.pdf'), os.environ['KL_KEEP'])
