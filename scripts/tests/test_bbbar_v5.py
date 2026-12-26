"""Tests of the WC-tight check V5 (v5-rule, user 2026-12-26; scripts/tools/bbbar_v5.py, scripts/8_BBbkg_wc_tight_check.py) on
synthetic samples: no ntuples, no Belle II data."""
import functools
import importlib.util
import json
import os
import re
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'tools'))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'tests'))
import bbbar_io as bio            # noqa: E402
import bbbar_model as bm          # noqa: E402
import bbbar_v4 as bv4            # noqa: E402
import bbbar_v5 as bv5            # noqa: E402
import test_bbbar_fit as tf       # noqa: E402
import test_bbbar_tuning as tt    # noqa: E402

CHS = ('e', 'mu')
PRIORS = {('WC-tight', ch): dict(n=0.07, delta=0.05) for ch in CHS}
TRUE_FAKED = {'norm_fakeD_WC-tight_e': 1.12, 'tilt_fakeD_WC-tight_e': 0.25,
              'norm_fakeD_WC-tight_mu': 0.94, 'tilt_fakeD_WC-tight_mu': 0.10}
U, D = 0.92, 0.042
FINAL = os.path.join(ROOT, 'BBbkg_weights',
                     'bbbar_tuning_kinematic-3d_CC+WC_run1+run2_nominal_b7_pid2_trim_fdtilt_mx.json')


def _script8():
    spec = importlib.util.spec_from_file_location('s8', os.path.join(ROOT, 'scripts', '8_BBbkg_wc_tight_check.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _wc_tight(seed0):
    """WC-tight samples: the synthetic WC-comb ones of another seed with the 3D-target axes."""
    s = {}
    for ch, seed in zip(CHS, (seed0, seed0 + 1)):
        s[ch] = tf._cr_samples(None, 'WC-comb', seed, n_comb=4000, n_hadb=600)
        s[ch]['bkg_fakeD'] = pd.concat([s[ch]['bkg_fakeD']] * 6, ignore_index=True)
        for df in s[ch].values():
            rng = np.random.default_rng(len(df))
            df['D_M'] = np.where(rng.random(len(df)) < 0.5, 1.87, 1.80) if df is s[ch]['bkg_fakeD'] else df['D_M']
            pdl = np.clip(df[bio.PDL].to_numpy(dtype=float), 0.5, 4.0)
            df[bio.PD3] = np.clip(rng.uniform(0.02, 0.6, len(df)) * pdl, 0.0, 2.4)
            df[bio.PL3] = np.clip(pdl - df[bio.PD3], 0.25 if ch == 'e' else 0.45, 2.45)
            df[bio.COS3] = np.clip(rng.normal(0.1, 0.6, len(df)), -1, 1)
            df[bio.ROE] = rng.poisson(8, len(df))
    return s


@functools.lru_cache(None)
def _setup():
    """The two forms of a joint tuning with the settings' fixed parameters, WC-tight samples and data drawn from the
    tuned prediction with the fake-D yields and slopes TRUE_FAKED."""
    tun = tt._tuning()
    s = tt._samples(n_comb=1500, n_hadb=400)
    mt = tf.ctx()['mt']
    with tempfile.TemporaryDirectory() as d:
        nom, alt = tun.run(s, tt._data(s), tt.PRIORS, 'v5', regions=bio.CR_REGIONS, fit_model='kinematic-3d', out_dir=d,
                           plot_dir=d, model_table=mt, plots=False, pd_form=['mx', 'bins'],
                           fix=tuple(bio.read_settings()['fix']), fakeD_tilt=True)
    tight = _wc_tight(71)
    samples = {ch: {'WC-tight': tight[ch], 'WC-comb': s[ch]['WC-comb']} for ch in CHS}
    s8 = _script8()
    rng = np.random.default_rng(3)
    data = {}
    for ch in CHS:
        w = s8.weigh({k: v.copy() for k, v in tight[ch].items()}, nom, ch, mt, fakeD=TRUE_FAKED)
        fr = [df[rng.random(len(df)) < df['w_after'].to_numpy()] for df in w.values() if len(df)]
        data[ch] = pd.concat([f[[c for c in bio.LOAD_COLUMNS if c in f]] for f in fr], ignore_index=True)
    return dict(docs=dict(nominal=nom, alternative=alt), samples=samples, data=data, W=tf.ctx()['W'], mt=mt, s8=s8)


def _sidebands(data):
    return {ch: d.query(bio.D_SIDEBANDS) for ch, d in data.items()}


@functools.lru_cache(None)
def _result(stage):
    c = _setup()
    data = {'blind': None, 'sidebands': _sidebands(c['data']), 'window': c['data']}[stage]
    return bv5.evaluate(c['samples'], data, c['docs'], PRIORS, c['W'], U, D, stage=stage)


def test_v5_blind():
    """Without data: limits per channel, sigma_tot = the quadrature of its parts, the fake D at the WC-comb values of
    the tuning, no data and no verdict anywhere."""
    c = _setup()
    table, bins, info = _result('blind')
    y = table[table.test == 'yield'].set_index('channel')
    assert list(y.index) == list(CHS) and table['data'].isna().all() and bins['data'].isna().all()
    assert info['passed'] is None and all(x is None for x in table['passed'])
    tuned = {k: v['value'] for k, v in c['docs']['nominal']['parameters'].items()}
    for n, v in info['fakeD_expected'].items():
        assert v == tuned[n.replace('WC-tight', 'WC-comb')]
        assert abs(info['fakeD_fit']['nominal']['values'][n] - v) < 1e-3       # Asimov sidebands: nothing moves
    parts = np.sqrt(sum(y[f'sigma_{k}'].astype(float) ** 2 for k in bv5.PARTS))
    assert np.allclose(parts, y.sigma_tot.astype(float)) and np.allclose(y.sigma_u_x_D.astype(float), U * D)
    assert (y[[f'sigma_{k}' for k in bv5.PARTS]].astype(float) > 0).all().all()
    assert np.allclose((y.allowed_high - y.prediction).astype(float),
                       2 * (y.sigma_tot * y.comb_hadB).astype(float))


def test_v5_closure():
    """Data drawn from the tuned model with other fake-D yields and slopes: the sideband fit finds them, the yields and
    shapes pass; the sidebands stage gives the same fake D and limits and does not judge."""
    table, _, info = _result('window')
    fit = info['fakeD_fit']['nominal']
    assert fit['valid'] and not fit['at_limit']
    for n, v in TRUE_FAKED.items():
        assert abs(fit['values'][n] - v) < 3.5 * fit['errors'][n], (n, fit['values'][n], fit['errors'][n])
    assert info['passed'] is True and info['failed'] == [] and len(table) == 6, table
    tsb, _, isb = _result('sidebands')
    assert isb['passed'] is None and tsb['data'].isna().all()
    assert isb['fakeD_fit'] == info['fakeD_fit']
    assert np.allclose(tsb[tsb.test == 'yield'].allowed_low.astype(float),
                       table[table.test == 'yield'].allowed_low.astype(float))


def test_v5_window_not_in_fit_and_fails():
    """25 % more window candidates in e: the fake-D fit is unchanged, the e yield fails and mu is as before."""
    c = _setup()
    win = c['data']['e'].query(bio.D_WINDOW)
    data = dict(c['data'], e=pd.concat([c['data']['e'], win.sample(frac=0.25, random_state=2)], ignore_index=True))
    table, _, info = bv5.evaluate(c['samples'], data, c['docs'], PRIORS, c['W'], U, D, stage='window')
    ref, _, iref = _result('window')
    assert info['fakeD_fit'] == iref['fakeD_fit']
    assert info['passed'] is False and 'yield:e' in info['failed'] and 'yield:mu' not in info['failed']
    k = (table.test == 'yield') & (table.channel == 'mu')
    assert np.allclose(table[k].delta.astype(float), ref[k].delta.astype(float))


def test_v5_propagation():
    """The response of the window yield to a tuning parameter, with the fake D refitted to the same sidebands, agrees
    with the linear propagation; so does the response to more sideband data (statistics of the fake-D fit)."""
    c = _setup()
    nom = c['docs']['nominal']
    edges = bv5.all_v5_edges(c['samples'], nom)
    obj = bv5.build(c['samples'], nom, PRIORS, c['W'], {'kinematic-3d': edges['kinematic-3d']})['kinematic-3d']
    sb, win = bv5.part_of(obj, 'sb'), bv5.part_of(obj, 'win')
    dat = bv5.histograms(sb, _sidebands(c['data']))
    p, _ = bv5.fit_fakeD(sb, dat)
    prop = bv5.propagation(sb, p, nom, CHS)
    win.fitted = list(prop['names'])
    J = win.jac_theta(p)
    tot = {t.name: float(win.nu_term(t, p).sum()) for t in win.terms}
    moved = 0
    for name, step in (('N1', 0.05), ('r_SL', 0.03), ('theta_qq_WC-tight_e', 1.0)):
        i = prop['names'].index(name)
        sb2 = bv5.part_of(obj, 'sb')
        sb2.theta0 = dict(obj.theta0, **{name: obj.theta0[name] + step})
        q, _ = bv5.fit_fakeD(sb2, dat, start={n: p[n] for n in prop['eta']})
        for t in win.terms:
            g = J[t.name].sum(axis=0)
            lin = step * (g[i] + g[prop['n_s']:] @ prop['R'][:, i])
            got = float(win.nu_term(t, q).sum()) - tot[t.name]
            assert abs(got - lin) < 0.1 * abs(lin) + 0.3, (name, t.name, got, lin)
            moved += abs(got) > 1
    assert moved >= 4
    # 10 % more sideband data in e: the yield goes up by 10 % x the data / the fake-D share of the sidebands
    q, _ = bv5.fit_fakeD(sb, {k: v * (1.1 if k.endswith('_e') else 1.0) for k, v in dat.items()})
    assert q['norm_fakeD_WC-tight_e'] > p['norm_fakeD_WC-tight_e'] * 1.05
    assert abs(q['norm_fakeD_WC-tight_mu'] - p['norm_fakeD_WC-tight_mu']) < 1e-3


def test_v5_tails():
    """The tail vectors: 5 % of the comb + hadB below -3.8 GeV^2 and 8 % above 7.7 GeV^2, in both shape variables."""
    c = _setup()
    nom = c['docs']['nominal']
    # the synthetic MissM2 has no low tail: stretch it
    tight = {k: v.assign(**{bio.MISSM2: 2.5 * v[bio.MISSM2]}) for k, v in c['samples']['e']['WC-tight'].items()}
    samples = dict(c['samples'], e={'WC-tight': tight})
    objs = bv5.build(samples, nom, PRIORS, c['W'], bv5.all_v5_edges(samples, nom))
    ref = {k: v.copy() for k, v in tight.items()}
    bm.tuned_weights(ref, nom, 'WC-tight', 'e', model=c['mt'], column='w')
    want = {k: 0.0 for k, *_ in bv5.TAILS}
    for comp in bv4.COMB_HADB:
        df = ref[comp].query(bio.D_WINDOW)
        df = df[df['B0_isContinuumEvent'] == 0]
        w, x = (df['w'] * df[bio.BASE_COL]).to_numpy(), df[bio.MISSM2].to_numpy()
        for k, lo, hi, size in bv5.TAILS:
            want[k] += size * w[(x > lo) & (x < hi)].sum()
    for m in bv5.SHAPE_MODELS:
        o = bv5.part_of(objs[m], 'win')
        t = next(t for t in o.terms if t.name.endswith('_e'))
        got = bv5.tail_vectors(tight, t, o.theta0, c['W'])
        assert all(np.isclose(got[k].sum(), want[k]) for k in want) and min(want.values()) > 0


def test_v5_fakeD_shape(monkeypatch):
    """A fake D whose MissM2 shape is wrong in the data, alike in the sidebands and the window (v5-sidebands-run): the
    shape uncertainty has no yield, follows the distortion, lowers the chi2 of the window's MissM2 test and leaves the
    yield test alone; blind it is zero. A wrong comb + hadB still fails."""
    c = _setup()
    blind = _result('blind')[1]
    assert (blind.fakeD_shape == 0).all() and blind.sb_data.isna().all() and (blind.sb_prediction >= 0).all()
    size = {'bkg_fakeD': lambda x: 1.0 + 0.6 * np.tanh(2.0 * (x - 2.5))}

    def data_with(size, seed=5):
        rng, out = np.random.default_rng(seed), {}
        for ch in CHS:
            s = {k: v.copy() for k, v in c['samples'][ch]['WC-tight'].items()}
            w = c['s8'].weigh(s, c['docs']['nominal'], ch, c['mt'], fakeD=TRUE_FAKED)
            fr = []
            for comp, df in w.items():
                if len(df):
                    f = size[comp](df[bio.MISSM2].to_numpy()) if comp in size else 1.0
                    fr.append(df[rng.random(len(df)) < df['w_after'].to_numpy() * f])
            out[ch] = pd.concat([x[[k for k in bio.LOAD_COLUMNS if k in x]] for x in fr], ignore_index=True)
        return out

    def evaluate(data):
        return bv5.evaluate(c['samples'], data, c['docs'], PRIORS, c['W'], U, D, stage='window')

    data = data_with(size)
    table, bins, _ = evaluate(data)
    for (var, ch), b in bins.groupby(['variable', 'channel']):
        assert abs(b.fakeD_shape.sum()) < 1e-6 * b.prediction.sum()
        assert b.sb_data.sum() == len(data[ch].query(bio.D_SIDEBANDS))
        if var == bio.MISSM2:
            f = b.comp_fakeD + b.get('comp_fakeD-tilt', 0.0)
            want = f * size['bkg_fakeD'](0.5 * (b.lo + b.hi))
            want = want * f.sum() / want.sum() - f
            assert np.corrcoef(want, b.fakeD_shape)[0, 1] > 0.8, ch
    with monkeypatch.context() as m:
        m.setattr(bv5, 'fakeD_shape', lambda win, t, *a: np.zeros(t.n_bins))
        old = evaluate(data)[0]
    new_c2, old_c2 = (t[t.test == bio.MISSM2].chi2.astype(float).to_numpy() for t in (table, old))
    assert (new_c2 < old_c2).all() and new_c2.sum() < 0.8 * old_c2.sum(), (new_c2, old_c2)
    cols = ['prediction', 'sigma_tot', 'delta']
    a, b = (t[t.test == 'yield'][cols].astype(float).to_numpy() for t in (table, old))
    assert np.array_equal(a, b)
    wrong = evaluate(data_with({k: (lambda x: 1.0 + 0.9 * np.tanh(2.0 * (x - 2.5))) for k in bv4.COMB_HADB}))[0]
    assert (wrong[wrong.test == bio.MISSM2].p.astype(float) < 0.01).all()


def test_v5_stages_and_outputs(capsys):
    """Script 8's check(): the three stages write their files (US Letter PDFs); the sidebands stage refuses window
    candidates and shows sideband data only; the window needs the sidebands stage of the same tuning."""
    c = _setup()
    s8 = c['s8']
    fresh = {ch: {r: {k: v.copy() for k, v in x.items()} for r, x in s.items()} for ch, s in c['samples'].items()}
    with pytest.raises(ValueError, match='window candidates'):
        bv5.evaluate(c['samples'], c['data'], c['docs'], PRIORS, c['W'], U, D, stage='sidebands')
    with tempfile.TemporaryDirectory() as d:
        with pytest.raises(SystemExit, match='run --open sidebands'):
            s8.check_order('window', 't', 'x/t_mx.json', d)
        kw = dict(out_dir=d, plot_dir=d, meta=dict(tuning='t_mx.json'))
        s8.check(fresh, None, c['docs'], PRIORS, U, 't', 'blind', c['mt'], **kw)
        out = capsys.readouterr().out
        assert 'not judged' in out and 'allowed' in out
        assert 'data' not in set(pd.read_csv(os.path.join(d, 'bbbar_wctight_t_yields.csv'))['component'])
        s8.check(fresh, _sidebands(c['data']), c['docs'], PRIORS, U, 't', 'sidebands', c['mt'], **kw)
        y = pd.read_csv(os.path.join(d, 'bbbar_wctight_t_sidebands_yields.csv'))
        assert set(y[y.component == 'data'].interval) == {'sb'}
        s8.check_order('window', 't', 'x/t_mx.json', d)
        with pytest.raises(SystemExit, match='another tuning'):
            s8.check_order('window', 't', 'x/other_mx.json', d)
        doc = s8.check(fresh, c['data'], c['docs'], PRIORS, U, 't', 'window', c['mt'], **kw)
        js = json.load(open(os.path.join(d, 'bbbar_wctight_t_window_v5.json')))
        for f in ('t', 't_sidebands', 't_window', 't_v5', 't_sidebands_v5', 't_window_v5'):
            pdf = open(os.path.join(d, f'bbbar_wctight_{f}.pdf'), 'rb').read()
            boxes = re.findall(rb'/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]', pdf)
            assert boxes and all(abs(float(w) - 612) < 1 and abs(float(h) - 792) < 1 for w, h in boxes)
        y = pd.read_csv(os.path.join(d, 'bbbar_wctight_t_window_yields.csv'))
    assert js['passed'] == doc['passed'] and js['stage'] == 'window' and js['criteria']['c_sigma'] == 0.0106
    # the component pages (scaled with the fitted fake D) and the check give the same window prediction
    for r in js['rows'][:2]:
        x = y[(y.channel == r['channel']) & (y.interval == 'win')]
        assert np.isclose(x[x.component != 'data'].after.sum(), r['prediction'], rtol=1e-6)
        assert x[x.component == 'data'].after.iloc[0] == r['data']


def test_v5_main(monkeypatch, capsys):
    """The command itself with the committed files of the final tuning (settings, cuts, continuum priors, u of V4 and the
    p*_D forms found by name); only the loading is replaced, by slimmed synthetic samples. The sidebands stage drops
    the window candidates before anything else sees them; data are asked for in WC-tight only, and never when blind."""
    if not os.path.exists(FINAL):
        pytest.skip('tuning not committed')
    s8 = _script8()
    mc = dict(zip(('WC-tight', 'WC-comb'), (_wc_tight(71), _wc_tight(81))))
    asked, seen = [], []

    def samples_of(region, ch, runs, *a, with_data=False, **kw):
        assert kw['slim_columns'] and not kw['open_sample'] and not kw['data_binning']
        asked.append((region, with_data))
        s = {k: v.copy() for k, v in mc[region][ch].items()}
        fr = [v[[c for c in bio.LOAD_COLUMNS if c in v]].sample(frac=0.25, random_state=1) for v in s.values()]
        return bio.slim(s), None, (pd.concat(fr, ignore_index=True) if with_data else None)

    evaluate = bv5.evaluate
    monkeypatch.setattr(bio, 'samples_of', samples_of)
    monkeypatch.setattr(bv5, 'evaluate', lambda s, data, *a, **kw: (seen.append(data), evaluate(s, data, *a, **kw))[1])
    with tempfile.TemporaryDirectory() as d:
        monkeypatch.setattr(s8, 'check', functools.partial(s8.check, out_dir=d, plot_dir=d, plots=False))
        monkeypatch.setattr(s8, 'OUT_DIR', d)          # the real sidebands stage is committed: do not find it
        doc = s8.main(['--tuning', FINAL])
        assert doc['stage'] == 'blind' and seen == [None] and not any(w for _, w in asked)
        assert abs(doc['u'] - 0.92) < 0.005 and 0 < doc['D'] < 0.2 and doc['meta']['tuning'] == os.path.basename(FINAL)
        with pytest.raises(SystemExit, match='run --open sidebands'):
            s8.main(['--tuning', FINAL, '--open', 'window'])
        asked.clear()
        doc = s8.main(['--tuning', FINAL, '--open', 'sidebands'])
        assert doc['stage'] == 'sidebands' and doc['passed'] is None
        assert {r for r, w in asked if w} == {'WC-tight'}
        assert all(len(x) and not len(x.query(bio.D_WINDOW)) for x in seen[-1].values())
    assert 'WC-tight DATA will be read' in capsys.readouterr().out


def test_v5_committed_inputs():
    """The committed files of the final tuning are found and accepted: the two forms, u of V4."""
    path = FINAL
    if not os.path.exists(path):
        pytest.skip('tuning not committed')
    alt, v4 = (bio.companion_files(path)[k] for k in ('alternative', 'v4'))
    bv5.check_docs(json.load(open(path)), json.load(open(alt)))
    u, err = bv4.read_u(v4)
    assert abs(u - 0.92) < 0.005 and 0.1 < err < 0.2
    with pytest.raises(ValueError, match='p\\*_D form'):
        bv5.check_docs(json.load(open(path)), json.load(open(path)))
