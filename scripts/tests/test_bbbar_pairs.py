"""Tests of the pair truth (b6-pairs, user 2026-12-20): scripts/tools/bbbar_pairs.py and
scripts/14_BBbkg_pair_truth.py (no ntuples: hand-made candidates and the synthetic samples of test_bbbar_tuning)."""
import json
import os
import re
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'tools'))
sys.path.insert(0, HERE)
import bbbar_io as bio            # noqa: E402
import bbbar_model as bm          # noqa: E402
import bbbar_pairs as bp          # noqa: E402
import test_bbbar_fit as tf        # noqa: E402  (comb_cut_setting)


def _cands(rows):
    cols = ['D_b_abs', 'D_b_flavor', 'D_m_class', 'D_mcPDG', 'D_genMotherPDG', 'D_genGMPDG',
            'ell_b_abs', 'ell_b_flavor', 'ell_mcPDG', 'ell_genMotherPDG', 'ell_genGMPDG']
    return pd.DataFrame([dict(zip(cols, r)) for r in rows])


def test_labels():
    """Flavour, vertex, pair and lepton origin of hand-made comb candidates (B-bar0 = -511 contains b: b -> c -> D+;
    its primary lepton is l-, PDG +11)."""
    df = _cands([
        # D side: B-bar0 exclusive (flavour known) -> D+; l side: B0 -> e+ primary: opposite flavour = unmixed
        (511, -511, 'meas_exact', 411, -511, 0, 511, 511, -11, 511, 0),
        # the same, l side B-bar0 -> e- primary: same flavour = mixed
        (511, -511, 'meas_exact', 411, -511, 0, 511, -511, 11, -511, 0),
        # D side PYTHIA single charm, flavour unknown, D from a D*: flavour from the D charge (lower vertex);
        # l side flavour from the lepton's mother B
        (511, 0, 'n1_py_same', 411, 413, 0, 511, 0, -11, 511, 0),
        # D side B0 (b-bar) -> D+: upper vertex; l side cascade from a D0 whose mother is a B-bar0
        (511, 511, 'n2_excl', 411, 511, 0, 511, 0, -11, 421, -511),
        # B+B-: D side B- -> D+ (lower), l side tau from a B+
        (521, -521, 'n1_py_other', 411, 413, -521, 521, 521, -13, -15, 521),
        # D side N2 PYTHIA neutral, flavour unknown: vertex and pair unknown; l side from D+
        (511, 0, 'n2_py', -411, 10413, 0, 511, 0, 11, 411, 0),
        # a flavour contradicting the classified |B| is not used: vertex unknown
        (511, 0, 'n2_py', 411, 521, 0, 511, 0, 11, 4122, 0),
        # a contradicting mother does not block the grandmother: D from a D* whose mother is the B-bar0
        (511, 0, 'n2_py', 411, 521, -511, 511, 0, -11, 511, 0),
    ])
    lab = bp.pair_labels(df, 'bkg_combinatorial')
    assert lab['pair'].tolist() == ['B0B0_OF', 'B0B0_SF', 'B0B0_OF', 'B0B0_OF', 'B+B-', 'B0B0_unk', 'B0B0_unk', 'B0B0_OF']
    assert lab['d_vertex'].tolist() == ['lower', 'lower', 'lower', 'upper', 'lower', 'unk', 'unk', 'lower']
    assert lab['l_origin'].tolist() == ['primary', 'primary', 'primary', 'casc_D0', 'tau', 'casc_D+', 'casc_Lc', 'primary']
    h = bp.pair_labels(df.iloc[:2], 'bkg_hadronicB_secondaryL')
    assert h['pair'].tolist() == ['hadB', 'hadB']


def _table(rows):
    """Histogram-table rows (weights, region, channel, interval, pair, d_vertex, l_origin, il, sumw)."""
    t = pd.DataFrame(rows, columns=['weights', 'region', 'channel', 'interval', 'pair', 'd_vertex', 'l_origin', 'il',
                                    'sumw'])
    t['ipd'], t['sumw2'], t['component'] = 0, t['sumw'], 'bkg_combinatorial'
    return t


def test_fingerprints_and_verdict():
    """Mixing is rate conserving (no change on B0 pairs in the generator ratio); a label scale gives delta x share; the
    verdict's needed delta closes the gap at first order; the V4 gap from the committed V4 table."""
    chi = bp.CHI_D
    rows = []
    for reg, sf, casc in (('CC-comb', 100 * chi, 50.0), ('WC-comb', 20.0, 10.0)):
        rows += [('nominal', reg, 'e', 'win', 'B0B0_SF', 'lower', 'primary', 5, sf),
                 ('nominal', reg, 'e', 'win', 'B0B0_OF', 'lower', 'primary', 5, 100 * (1 - chi)),
                 ('nominal', reg, 'e', 'win', 'B+B-', 'lower', 'casc_D0', 2, casc),
                 ('nominal', reg, 'e', 'sb', 'B+B-', 'lower', 'casc_D0', 2, 999.0)]   # sidebands not counted
    fp = bp.fingerprints(_table(rows))
    f = fp[(fp.pl == 'all') & (fp.channel == 'e')].set_index(['region', 'hypothesis'])['d']
    assert abs(f[('CC-comb', 'mixing')]) < 1e-12                                   # generator ratio: no change
    k = chi / (1 - chi)
    assert np.isclose(f[('WC-comb', 'mixing')], 0.1 * (20.0 - k * 100 * (1 - chi)) / (20.0 + 100 * (1 - chi) + 10.0))
    assert np.isclose(f[('CC-comb', 'casc_D0')], 0.1 * 50.0 / 150.0)
    assert np.isclose(f[('CC-comb', 'casc_all')], f[('CC-comb', 'casc_D0')])
    assert np.isclose(f[('WC-comb', 'charged_pairs')], 0.1 * 10.0 / (20.0 + 100 * (1 - chi) + 10.0))
    assert f[('CC-comb', 'upper_D')] == 0.0 and f[('CC-comb', 'b0_unknown_share')] == 0.0
    # D_M between window and sidebands is neither (bbbar_io.D_SIDEBANDS)
    iv = bp.interval_of(pd.DataFrame({'D_M': [1.87, 1.852, 1.895, 1.84, 1.91]}))
    assert iv.tolist() == ['win', 'gap', 'gap', 'sb', 'sb']
    # e + mu row equals the e row here (no mu); per-bin rows exist
    assert np.isclose(fp[(fp.pl == 'all') & (fp.channel == 'all') & (fp.region == 'CC-comb') &
                         (fp.hypothesis == 'casc_D0')]['d'].iloc[0], f[('CC-comb', 'casc_D0')])
    assert set(fp[fp.pl != 'all']['pl']) == {bp.pl_label(2), bp.pl_label(5)}
    gap = {'e': 0.15}
    v = bp.verdict(fp, gap).set_index(['channel', 'hypothesis'])
    r = v.loc[('e', 'casc_D0')]
    assert np.isclose(r['d_WC_minus_CC'], r['d_WC'] - r['d_CC'])
    # first order: scaling cascades by needed_delta moves (WC - CC) by exactly the gap
    assert np.isclose(r['needed_delta'] / 0.1 * r['d_WC_minus_CC'], 0.15)
    assert r['needed_delta'] < 0          # CC has the larger cascade share: fewer cascades raise WC relative to CC
    v4 = os.path.join(ROOT, 'BBbkg_weights', 'bbbar_v4_kinematic-3d_xpred_run1+run2_nominal_fdtilt.csv')
    if os.path.exists(v4):
        g = bp.v4_gap(v4)
        assert np.isclose(g['e'], 0.5 * (0.15727878976491882 + 0.13326390715637748))
        assert g['mu'] > 0 and g['all'] > 0


def _synthetic():
    import test_bbbar_tuning as tt
    s = tt._samples(n_comb=600, n_hadb=150)
    rng = np.random.default_rng(3)
    for ch in s:
        for r in s[ch]:
            for comp in bp.COMPONENTS:
                df = s[ch][r][comp]
                n = len(df)
                df['D_b_flavor'] = 0
                df['ell_b_flavor'] = 0
                df['D_mcPDG'] = rng.choice([411, -411], n)
                b = df['D_b_abs'].to_numpy()
                df['D_genMotherPDG'] = np.where(rng.random(n) < 0.5, rng.choice([-1, 1], n) * b, 413)
                df['D_genGMPDG'] = 0
                df['ell_mcPDG'] = rng.choice([11, -11], n)
                if 'ell_b_abs' in df:
                    lb = df['ell_b_abs'].to_numpy()
                    df['ell_genMotherPDG'] = np.where(rng.random(n) < 0.6, rng.choice([-1, 1], n) * lb,
                                                      rng.choice([421, 411, 431, 15], n))
                else:
                    df['ell_genMotherPDG'] = rng.choice([421, 411], n)
                df['ell_genGMPDG'] = 0
    return s


def test_table_weights_and_outputs():
    """On the synthetic samples: the nominal weight set is base x the model weight at the start point; a tuning with
    a larger N1 gives more comb + hadB; the table conserves the total; the outputs (and a re-derivation from the CSV)
    are written, the PDF is US Letter."""
    s = _synthetic()
    mt = bm.ModelTable()
    up = dict(bm.start_params(), N1=1.3)
    tabs = []
    for ch in ('e', 'mu'):
        for r in bio.CR_REGIONS:
            tabs.append(bp.pair_table(s[ch][r], {'up': up}, r, ch, bio.BASE_COL, model=mt))
    t = pd.concat(tabs, ignore_index=True)
    W = bm.ModelWeights(mt)
    for comp in bp.COMPONENTS:
        df = s['e']['CC-comb'][comp]
        sides = ('D', 'ell') if comp == 'bkg_combinatorial' else ('D',)
        ref = float((df[bio.BASE_COL] * W.event_weight(df, bm.start_params(), sides=sides)).sum())
        got = t[(t.weights == 'nominal') & (t.region == 'CC-comb') & (t.channel == 'e') & (t.component == comp)]
        assert np.isclose(got['sumw'].sum(), ref), (comp, got['sumw'].sum(), ref)
    tot = t.groupby('weights')['sumw'].sum()
    assert tot['up'] > tot['nominal']
    assert set(t['pair']) <= set(bp.PAIRS) and set(t['l_origin']) <= set(bp.L_ORIGINS)
    assert set(t['d_vertex']) <= set(bp.D_VERTICES)
    with tempfile.TemporaryDirectory() as d:
        fp, ver = bp.write_outputs(t, 't', d, d, {'runs': ['run1']}, v4_csv=None, plots=True)
        for suf in ('.csv', '_fingerprints.csv', '_verdict.csv', '_shares.csv', '.json'):
            assert os.path.exists(os.path.join(d, f'bbbar_pairs_t{suf}')), suf
        pdf = open(os.path.join(d, 'bbbar_pairs_t.pdf'), 'rb').read()
        boxes = re.findall(rb'/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]', pdf)
        assert boxes and all(abs(float(w) - 612) < 1 and abs(float(h) - 792) < 1 for w, h in boxes), boxes
        assert json.load(open(os.path.join(d, 'bbbar_pairs_t.json')))['delta'] == bp.DELTA
        # the driver's --from-csv re-derives the same verdict
        import importlib.util
        spec = importlib.util.spec_from_file_location('drv14', os.path.join(ROOT, 'scripts', '14_BBbkg_pair_truth.py'))
        drv = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(drv)
        out2 = os.path.join(d, 'again')
        fp2, ver2 = drv.main(['--from-csv', os.path.join(d, 'bbbar_pairs_t.csv'), '--out-dir', out2, '--plot-dir', out2,
                              '--no-plots', '--v4', ''])
        pd.testing.assert_frame_equal(ver.reset_index(drop=True), ver2.reset_index(drop=True), check_dtype=False)
    # shares of each weight set, region and channel add up to 1 per p*_l bin
    sg = bp.share_groups(t)
    a = sg[sg.d_vertex == 'all'].groupby(['weights', 'region', 'channel', 'il'])['share'].sum()
    assert np.allclose(a, 1.0)
    v = ver[(ver.weights == 'nominal')]
    assert {'d_CC', 'd_WC', 'd_WC_minus_CC'} <= set(v.columns) and len(v) == 3 * len(bp.hypotheses())


def test_driver_refuses_fdwin_and_mixed_runs():
    """Script 14 at the cut of its tunings (lgb_comb): fdwin tunings and mixed runs are refused; at another
    control-region cut the tunings themselves are refused (b7-cut)."""
    with tf.comb_cut_setting(None):
        _driver_refuses()


def _driver_refuses():
    import importlib.util
    import types
    spec = importlib.util.spec_from_file_location('drv14', os.path.join(ROOT, 'scripts', '14_BBbkg_pair_truth.py'))
    drv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(drv)
    base = os.path.join(ROOT, 'BBbkg_weights', 'bbbar_tuning_kinematic-3d_{}_run1+run2_nominal_{}.json')
    if not os.path.exists(base.format('CC', 'fdtilt_fdwin')):
        return
    region = {ch: {'p_max': 1.5, 'cos': [-0.682, 0.8829]} for ch in ('e', 'mu')}
    util = types.SimpleNamespace(lgb_comb='fakeD_prob<0.15 and continuum_prob<0.5 and combinatorial_prob>0.5',
                                 LEPTON_EFF_TWOPHOTON=region)

    def tuning(kind):
        doc = json.load(open(base.format('CC', kind)))
        try:                                             # a tuning made with the old lepton ID tables: refused (pid-switch)
            drv.check_tunings({'CC': doc}, util)
        except ValueError as e:
            assert 'pid-switch' in str(e)
        else:
            raise AssertionError('a tuning made with the old lepton ID tables was accepted')
        doc['config'].update(mu_eff_table='both', lepton_twophoton=region)
        return doc
    ok = {'CC': tuning('fdtilt')}
    assert drv.check_tunings(ok, util)['runs']
    with tf.comb_cut_setting('combinatorial_prob>0.4'):
        try:
            drv.check_tunings(ok, util)
        except ValueError as e:
            assert 'control-region cut' in str(e)
        else:
            raise AssertionError('a tuning at another control-region cut was accepted')
    bad = dict(ok, F=tuning('fdtilt_fdwin'))
    try:
        drv.check_tunings(bad, util)
    except SystemExit as e:
        assert 'fdwin' in str(e)
    else:
        raise AssertionError('an fdwin tuning was accepted')
    other = json.loads(json.dumps(ok['CC']))
    other['config']['runs'] = ['run1']
    try:
        drv.check_tunings(dict(ok, R=other), util)
    except SystemExit as e:
        assert 'runs' in str(e)
    else:
        raise AssertionError('tunings with different runs were accepted')
