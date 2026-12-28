"""Tests of scripts/tools/bbbar_model.py (B1 model code, point M1: line lookup and model classes).

Run: python3 scripts/tests/test_bbbar_model.py. Needs numpy and pandas; reads the decay file, the PDG
comparison table and the sample tables in csv_output (no ntuples, no network). The share test classifies
all 12 sample tables and takes a few minutes.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'tools'))
import bbbar_model as bm          # noqa: E402
import decay_table as dt          # noqa: E402

CSV_DIR = os.path.join(ROOT, 'csv_output')
_MODEL = None


def model():
    global _MODEL
    if _MODEL is None:
        _MODEL = bm.ModelTable()
    return _MODEL


def rows(lines=None, mothers=(511, 521)):
    t = model().table
    t = t[t['mother_pdg'].isin(mothers)]
    if lines is None:
        return t
    want = {str(x) for x in lines}
    return t[[bool(want & set(str(s).split())) for s in t['dec_lines']]]


def classes_of(lines, mothers=(511, 521)):
    r = rows(lines, mothers)
    return {int(s.split()[0]): c for s, c in zip(r['dec_lines'], r['m_class'])}


def lst(*codes):
    """One 7-slot daughter list."""
    return np.array([list(codes) + [-1] * (7 - len(codes))])


# --------------------------------------------------------------------------------------------
def test_every_row_has_a_class():
    t = model().table
    assert t['m_class'].isin(bm.CLASSES).all()
    pos = rows()
    pos = pos[pos['bf_mc'] > 0]
    counts = pos['m_class'].value_counts()
    # numbers of M1 fact 6 (docs/details/BBBAR_MODEL.md, section 3.2, 2026-11-30)
    expect = {'meas_exact': 272, 'meas_product': 27, 'meas_node': 89, 'meas_nonres': 11, 'meas_isospin': 2,
              'meas_external': 22, 'n1_excl': 78, 'n2_excl': 92, 'n2_ds_excl': 16, 'n2_theta_direct': 10,
              'n2_theta_rest': 14, 'charmless_excl': 1637, 'veto': 3, 'xu_lnu': 4, 'sl_rsl': 16,
              'sl_tau_rsl': 8, 'sl_broad': 8, 'sl_tau_broad': 4, 'sl_gap_eta': 8, 'sl_gap_pipi': 24,
              'sl_gap_nonres': 16, 'sl_dsk': 4, 'sl_charmless': 37, 'inclusive_other': 14}
    for k, v in expect.items():
        assert counts.get(k, 0) == v, (k, counts.get(k, 0), v)
    assert counts.sum() == sum(expect.values()), counts[~counts.index.isin(expect)]


def test_theta_family():
    # piece 4, 4.4: lines 664-677 (B0) and 4221-4234 (B+); direct = a D+- among the daughters
    direct = {664, 666, 669, 670, 671, 4221, 4222, 4231, 4232, 4233}
    rest = {665, 667, 672, 674, 675, 676, 677, 4223, 4224, 4226, 4227, 4228, 4229, 4234}
    got = {l: c for l, c in classes_of(range(660, 680)).items()} | classes_of(range(4218, 4238))
    for l in direct:
        assert got[l] == 'n2_theta_direct', (l, got[l])
    for l in rest:
        assert got[l] == 'n2_theta_rest', (l, got[l])
    theta = {l for l, c in got.items() if c.startswith('n2_theta')}
    assert theta == direct | rest, theta ^ (direct | rest)
    # conjugate rows follow by content (B0bar 2474-2487, B- 5764-5777)
    conj = rows(None, (-511, -521))
    assert conj['m_class'].str.startswith('n2_theta').sum() == 24


def test_class_rules_on_lines():
    c = classes_of([366, 367, 368, 371, 369, 370, 374, 380, 387, 417, 418, 421, 597, 598, 593, 594, 633,
                    2121, 740, 4319, 863, 806, 842, 4019, 830, 736, 623, 4189])
    expect = {366: 'sl_rsl', 367: 'sl_rsl', 368: 'sl_rsl', 371: 'sl_rsl', 369: 'sl_broad', 370: 'sl_broad',
              374: 'sl_gap_nonres', 380: 'sl_gap_pipi', 387: 'sl_gap_eta', 417: 'sl_tau_rsl',
              418: 'sl_tau_rsl', 421: 'sl_tau_broad', 597: 'n2_excl', 593: 'meas_isospin',
              594: 'meas_isospin', 633: 'n2_ds_excl', 2121: 'n2_ds_excl', 740: 'n1_excl', 4319: 'n1_excl',
              863: 'n1_excl', 806: 'veto', 842: 'xu_lnu', 4019: 'sl_dsk', 830: 'sl_charmless',
              736: 'meas_product', 623: 'meas_external', 4189: 'meas_external'}
    for l, v in expect.items():
        assert c[l] == v, (l, c[l], v)


def test_draw_rules():
    t = rows()
    t = t[t['bf_mc'] > 0]
    # N1/N2 lines carry sigma_c = 1 (or limit/2) in the table but are not drawn (M1-b)
    n12 = t[t['m_class'].str.match(r'n[12]_')]
    assert (n12['sigma_c'] > 0).all() and (n12['m_draw'] == 'no').all()
    # half_limit N1 line 4319: nominal weight N1 x c, c = 0.188
    r = rows([4319]).iloc[0]
    assert r['m_class'] == 'n1_excl' and r['m_param'] == 'N1' and abs(r['c'] - 0.188) < 0.002
    # charmless lines drawn (1 +- 1); gap and broad lines not; r_SL drawn; nodes by inputs; tau by ratio
    assert (t.loc[t['m_class'] == 'charmless_excl', 'm_draw'] == 'yes').all()
    for cls_ in ('sl_gap_eta', 'sl_gap_pipi', 'sl_gap_nonres', 'sl_broad', 'xu_lnu'):
        assert (t.loc[t['m_class'] == cls_, 'm_draw'] == 'no').all(), cls_
    assert (t.loc[t['m_class'] == 'sl_rsl', 'm_draw'] == 'yes').all()
    assert (t.loc[t['m_class'] == 'meas_node', 'm_draw'] == 'inputs').all()
    assert t.loc[t['m_class'].str.startswith('sl_tau'), 'm_draw'].eq('ratio').all()
    # the PDG-measured gap pi+pi- lines (exact/node) are gap lines: not drawn
    g = rows([379, 383, 4011, 4015])
    assert set(g['m_class']) == {'sl_gap_pipi'} and (g['m_draw'] == 'no').all()


def test_own_row_c_for_anti_b():
    """B- line 5892 (D*0 K- K*0) has its own c (0.194), not the one of its partner 4345 (0.494)."""
    m = model()
    t = m.table
    key = dt.mode_key([423, -321, 313])
    pos = m.row(-521, key)
    assert pos >= 0 and abs(t['c'].iat[pos] - 0.194) < 0.002
    partner = m.row(521, dt.mode_key([-423, 321, -313]))
    assert abs(t['c'].iat[partner] - 0.494) < 0.002
    # through classify_lists, in the decay-file order of line 5892
    res = bm.classify_lists(lst(423, -321, 313), 521, m)
    assert res['m_row'].iat[0] == pos and abs(res['m_c'].iat[0] - 0.194) < 0.002


def test_flavor_ambiguous_same_c():
    """Neutral exclusive decays listed in the same order in both blocks: the c of the two rows agree
    except for six charmless modes, where the BF-weighted mean is used (M1 follow-up, 2026-11-30)."""
    m = model()
    t = m.table
    modes = m.modes.modes
    orders = {(int(mo), k): set(o) for mo, k, o in zip(modes['mother_pdg'], modes['key'], modes['orders'])}
    n_amb = n_diff = 0
    for key in set(t.loc[t['mother_pdg'] == 511, 'key']):
        p, q = m.row(511, key), m.row(-511, key)
        # flavor ambiguous = the same daughter order listed in both blocks (other common keys are
        # different physical modes, e.g. rho- b1+ in B0 vs the conjugate of rho+ b1- in anti-B0)
        if p >= 0 and q >= 0 and orders.get((511, key), set()) & orders.get((-511, key), set()):
            n_amb += 1
            cp, cq = t['c'].iat[p], t['c'].iat[q]
            if not (np.isclose(cp, cq) or (np.isnan(cp) and np.isnan(cq))):
                # known exceptions (2026-11-30): six charmless final states at BF ~ 1e-6, absent from
                # the sample tables (lines 1810/1811, 1075/1076, 1215/1217 and their B0bar partners)
                assert t['n_charm'].iat[p] == 0 and t['bf_mc'].iat[p] < 1e-5, (key, cp, cq)
                n_diff += 1
    assert n_amb == 515 and n_diff == 6, (n_amb, n_diff)   # 57 of the 515 occur in the sample tables
    res = bm.classify_lists(lst(-411, 411), 511, m)          # D- D+ (order of lines 611 / 2421)
    assert res['flavor_ambiguous'].iat[0] and res['m_row'].iat[0] >= 0
    # rows with different c: the BF-weighted mean (rho- b1+: line 1810, c 1, and the anti-B0 row 3620,
    # the conjugate of the half_limit line 1811, c 0.234; equal BFs 3e-6)
    res = bm.classify_lists(lst(-213, 10213), 511, m)
    key = dt.mode_key([-213, 10213])
    cp, cq = t['c'].iat[m.row(511, key)], t['c'].iat[m.row(-511, key)]
    assert res['flavor_ambiguous'].iat[0] and abs(cp - cq) > 0.5
    assert abs(res['m_c'].iat[0] - 0.5 * (cp + cq)) < 1e-9, (res['m_c'].iat[0], cp, cq)


def test_pythia_eps_rule():
    m = model()
    cases = [((511, (-411, 211, 111, 111)), 'n1_py_same'),     # B0 -> D- X: charged D, same
             ((511, (-413, 211, 211, -211)), 'n1_py_same'),
             ((511, (-421, 211, 211, -211)), 'n1_py_other'),   # neutral D from a neutral B: other
             ((521, (-421, 211, 211, -211)), 'n1_py_same'),    # B+ -> anti-D0 X: same
             ((521, (-411, 211, 211, 211, -211)), 'n1_py_other'),
             ((521, (-431, 211, 211, -211, 321)), 'n1_py_rest'),   # D_s: rest
             ((511, (-4122, 2212, 211, -211, 111, 111)), 'n1_py_rest'),   # Lambda_c: rest
             ((511, (-411, 431, 211, -211)), 'n2_ds_py'),
             ((511, (-411, 421, 211, -211, 111)), 'n2_py'),
             ((521, (443, 321, 211, -211, 111, 111, 111)), 'n2_py'),   # charmonium only: N2 (M1-c)
             ((511, (211, -211, 211, -211, 111, 111, 111)), 'charmless_py')]
    for (b, d), want in cases:
        r = bm.classify_lists(lst(*d), b, m)
        assert r['gen_class'].iat[0] == dt.GEN_PYTHIA, d
        assert r['m_class'].iat[0] == want, (b, d, r['m_class'].iat[0], want)
        assert r['m_row'].iat[0] == -1 and r['m_c'].iat[0] == 1.0


def test_classify_side_and_samples():
    """The ntuple wrapper gives the same classes as the table path, and respects the scope."""
    m = model()
    tabs = dt.load_mode_tables(os.path.join(CSV_DIR, 'bbbar_modes_run1_e_CC-comb.csv'))
    parts, want = [], []
    for (comp, side, b), t in tabs.items():
        if comp != 'comb':
            continue
        t = t.head(300)
        res = bm.classify_lists(t[dt.RAW_COLUMNS].to_numpy(), b, m)
        df = pd.DataFrame(-1, index=range(len(t)),
                          columns=[f'{s}_{bb}_{i}_daughterPDG' for s in ('D', 'ell') for bb in (511, 521)
                                   for i in range(7)])
        df[[f'{side}_{b}_{i}_daughterPDG' for i in range(7)]] = t[dt.RAW_COLUMNS].to_numpy()
        df['_side'] = side
        parts.append(df)
        want.append(res['m_class'].to_numpy())
    df = pd.concat(parts, ignore_index=True)
    want = np.concatenate(want)
    got = np.where(df['_side'] == 'D', bm.classify_side(df, 'D', m)['D_m_class'],
                   bm.classify_side(df, 'ell', m)['ell_m_class'])
    assert (got == want).all()
    # the other side of each row is empty: class no_b
    assert (bm.classify_side(df[df['_side'] == 'D'], 'ell', m)['ell_m_class'] == 'no_b').all()
    samples = {'bkg_combinatorial': df.copy(), 'bkg_hadronicB_secondaryL': df.copy(),
               'sig_Dtaunu': df.copy()}
    bm.classify_samples(samples, m)
    assert 'D_m_class' in samples['bkg_combinatorial'] and 'ell_m_class' in samples['bkg_combinatorial']
    assert 'D_m_class' in samples['bkg_hadronicB_secondaryL']
    assert 'ell_m_class' not in samples['bkg_hadronicB_secondaryL']
    assert 'D_m_class' not in samples['sig_Dtaunu']
    s2 = {'sig_Dtaunu': df.copy()}
    bm.classify_samples(s2, m, scope={'sig_Dtaunu': ('D',)})
    assert 'D_m_class' in s2['sig_Dtaunu']


def test_share_table():
    """Reproduces the M1 share table of docs/details/BBBAR_MODEL.md, section 3.2 (raw shares, 0.1 % rounding)."""
    paths = sorted(glob.glob(os.path.join(CSV_DIR, 'bbbar_modes_*.csv')))
    assert len(paths) == 16                                   # 4 regions x 2 channels x 2 runs (2026-12-02)
    s = bm.class_shares(paths, model())
    assert np.allclose(s.sum(), 100)
    # CC-comb values of the re-export of 2026-12-02 (before: 23.8 and 39.7)
    ref = {('measured hadronic', 'CC-comb', 'comb D'): 23.9, ('N1 PYTHIA same', 'CC-comb', 'comb D'): 39.6,
           ('N1 PYTHIA other', 'WC-comb', 'comb D'): 7.3, ('N2 exclusive theta', 'CC-comb', 'hadB'): 14.1,
           ('N2 PYTHIA', 'SR', 'comb D'): 17.1, ('r_SL', 'WC-comb', 'comb ell'): 60.3,
           ('gap eta', 'WC-comb', 'comb ell'): 2.8, ('measured hadronic', 'SR', 'hadB'): 60.4,
           ('N2 exclusive D_s', 'WC-comb', 'hadB'): 4.3, ('broad D** and tau', 'WC-comb', 'comb ell'): 5.4}
    for (g, r, tb), v in ref.items():
        assert abs(s.loc[g, (r, tb)] - v) < 0.051, (g, r, tb, s.loc[g, (r, tb)], v)
    assert s.loc['no ancestor B'].abs().max() == 0


# --------------------------------------------------------------------------------------------
# M2: parameterized weights
# --------------------------------------------------------------------------------------------
_W = None
_CLS = None


def weights():
    global _W
    if _W is None:
        _W = bm.ModelWeights(model())
    return _W


def classified():
    global _CLS
    if _CLS is None:
        _CLS = bm.load_classified(sorted(glob.glob(os.path.join(CSV_DIR, 'bbbar_modes_*.csv'))), model())
    return _CLS


def table_as_classes(sel):
    """Rows of the PDG table as B decays (m_row = their position), for rate checks."""
    t = model().table
    pos = np.flatnonzero(sel)
    return pd.DataFrame({'m_class': t['m_class'].to_numpy()[pos], 'm_row': pos,
                         'm_c': np.nan_to_num(t['c'].to_numpy()[pos], nan=1.0), 'n_body': 0}), pos


def test_d1_weights():
    w2, w3 = bm.d1_weights()
    assert abs(w2 - 1.0731) < 5e-5 and abs(w3 - 0.8907) < 5e-5          # pdg_exceptions.json values
    for k in (-2, -1, 0, 1, 2):
        a, b = bm.d1_weights(k)
        assert abs(bm.D1_BF_2BODY * a + bm.D1_BF_3BODY * b - 1) < 1e-12
    w = weights().d1_weight([10413, -10423, -413, 413, 411, 413], [511, 521, -10413, 423, 10413, 10423],
                            bm.start_params())
    assert np.allclose(w, [w3, w3, w2, 1, 1, w2])


def test_norms_and_eps_rate():
    W = weights()
    assert abs(W.R[511] - 5.8504) < 1e-3 and abs(W.R[521] - 7.1885) < 1e-3
    for b in ('511', '521'):
        cr = W.norms['per_b'][b]['class_rates']
        r = W.R[int(b)]
        for eps in (-0.2, 0.2, 0.6):
            new = cr['n1_py_same'] * (1 - eps) + cr['n1_py_other'] * (1 + eps * r)
            assert abs(new - cr['n1_py_same'] - cr['n1_py_other']) < 1e-12
        # the slope keeps every PYTHIA cell's rate at generator level
        for cell, cnt in W.norms['per_b'][b]['n_body_counts'].items():
            cnt = np.asarray(cnt, float)
            if cnt.sum() == 0:
                continue
            for a in (-0.3, 0.2):
                n = np.arange(len(cnt))
                assert abs((cnt * np.exp(a * n)).sum() / W.slope_norm(int(b), cell, a) - cnt.sum()) < 1e-6 * cnt.sum()


def test_rate_conservation_table():
    """theta and the three gap nuisances keep the rate per (B flavor[, lepton]) (M2-b, M2-e)."""
    W = weights()
    t = model().table
    bf = t['bf_mc'].to_numpy()
    for cls_set, over in (((('n2_theta_direct', 'n2_theta_rest')), dict(theta=-0.35)),
                          (bm.GAP_CLASSES, dict(k_dds=1.0)), (bm.GAP_CLASSES, dict(nu_nonres=1.0)),
                          (bm.GAP_CLASSES, dict(k_etapipi=1.0)), (bm.GAP_CLASSES, dict(k_etapipi=-0.7))):
        for mo in (511, -511, 521, -521):
            sel = t['m_class'].isin(cls_set).to_numpy() & (t['mother_pdg'].to_numpy() == mo)
            cl, pos = table_as_classes(sel)
            w0 = W.side_weight(cl, abs(mo), bm.neutral_params())
            w1 = W.side_weight(cl, abs(mo), bm.neutral_params(**over))
            assert abs((bf[pos] * (w1 - w0)).sum()) < 1e-12, (cls_set, over, mo)
            assert (w1 >= 0).all() or over.get('k_etapipi', 0) < 0, (over, mo)
    # the moved non-resonant rate equals the node remainders x 3/2 per flavor and lepton
    sel = (t['m_class'] == 'sl_gap_nonres').to_numpy() & (t['mother_pdg'].to_numpy() == 511)
    cl, pos = table_as_classes(sel)
    moved = (bf[pos] * W.side_weight(cl, 511, bm.neutral_params(nu_nonres=1.0))).sum()
    rem = W.nonres_remainder
    assert abs(moved - 2 * 1.5 * (rem[(511, 'D')] + rem[(511, 'Dst')])) < 1e-12        # e and mu
    assert abs(rem[(511, 'D')] - 0.001924) < 2e-6                                       # S042.311


def test_side_weight_rules():
    W = weights()
    p = bm.start_params(N1=1.2, N2=0.9, r_s=1.1, eps=0.2, a=0.0)
    cl = pd.DataFrame({'m_class': ['veto', 'n1_excl', 'n2_ds_excl', 'n1_py_same', 'n1_py_other', 'xu_lnu',
                                   'sl_rsl', 'meas_exact'],
                       'm_row': [0, 1, 2, -1, -1, 3, 4, 5], 'm_c': [0.0, 0.5, 1.0, 1.0, 1.0, 1.0, 0.95, 0.8],
                       'n_body': 4})
    w = W.side_weight(cl, 511, p)
    assert np.allclose(w, [0, 0.6, 0.99, 1.2 * 0.8, 1.2 * (1 + 0.2 * W.R[511]), 1.0, 0.95, 0.8])
    assert (W.side_weight(cl, 0, p) == 1).all()
    assert bm.prior_penalty(bm.start_params()) < 1e-12
    assert abs(bm.prior_penalty(bm.start_params(r_bg=1.86)) - 1) < 1e-12
    assert abs(bm.prior_penalty(bm.start_params(eps=0.4)) - 1) < 1e-12
    assert bm.prior_penalty(bm.start_params(nu_nonres=1.5)) == np.inf
    # D-side rule: a full 7-slot PYTHIA list without stored charm is N1 'rest' on the D side only
    d = lst(211, -211, 211, -211, 111, 111, 111)
    r = bm.classify_lists(d, 511, model())
    assert r['m_class'].iat[0] == 'charmless_py' and r['list_state'].iat[0] > 0
    assert bm.apply_d_side_rule(r.copy())['m_class'].iat[0] == 'n1_py_rest'


def test_first_order_effects():
    """eps and theta reproduce the M2 facts (raw MC, comb both sides; docs/details/BBBAR_MODEL.md, sections 6.4, 6.6)."""
    W = weights()
    e = bm.first_order_change(classified(), W, bm.neutral_params(eps=0.2))
    assert abs(e['CC-comb'] + 4.409) < 0.01 and abs(e['SR'] + 2.863) < 0.01 and abs(e['WC-comb'] - 1.455) < 0.01, e
    e = bm.first_order_change(classified(), W, bm.neutral_params(theta=-0.35))
    assert abs(e['CC-comb'] + 2.075) < 0.01 and abs(e['SR'] + 2.247) < 0.01 and abs(e['WC-comb'] + 1.069) < 0.01, e
    e = bm.first_order_change(classified(), W, bm.neutral_params(a=0.1))   # slope: changes shapes and selection only
    assert all(abs(v) < 3 for v in e.values()), e


def test_gap_shape():
    """M3: the gap-shape maps keep the rate (sum f_PHSP w = 1), make the lepton harder, and enter the
    event weight only for eta / pi pi gap decays with a primary lepton (ell side) or the D (D side)."""
    W = weights()
    for key, mp in W.gap_maps.items():
        for var in ('pl', 'pD'):
            f = np.asarray(mp[var]['f_phsp'])
            r = np.asarray(mp[var]['ratio'])
            assert abs((f * r).sum() - 1) < 1e-9 and abs(f.sum() - 1) < 1e-9, (key, var)
        assert mp['mean_pl'][1] > mp['mean_pl'][0] + 0.05, key        # resonant lepton harder
    assert len(W.gap_maps) == 8
    t = model().table
    sel = ((t['m_class'] == 'sl_gap_eta') & (t['mother_pdg'] == 511)).to_numpy()
    eta_e = [i for i in np.flatnonzero(sel) if 11 in np.abs(t['key'].iat[i]) and 411 in np.abs(t['key'].iat[i])]
    assert len(eta_e) == 1 and W.gap_shape_key[eta_e[0]] == 'D_eta|e'
    i = eta_e[0]
    r15 = W.gap_shape_ratio('D_eta|e', 'pl', [1.5])[0]
    assert r15 > 1.2
    g = W.gap_shape_factor([i, i, i, 0, -1], [1.5, 0.3, np.nan, 1.5, 1.5], 'pl', 1.0)
    assert abs(g[0] - r15) < 1e-12 and g[1] < 1 and g[2] == 1 and g[3] == 1 and g[4] == 1
    assert (W.gap_shape_factor([i], [1.5], 'pl', 0.0) == 1).all()
    # event weight: lepton side, primary vs secondary lepton
    df = pd.DataFrame({'ell_m_class': ['sl_gap_eta'] * 2, 'ell_m_row': [i, i], 'ell_m_c': [t['c'].iat[i]] * 2,
                       'ell_n_body': [4, 4], 'ell_b_abs': [511, 511], 'ell_CMS_p': [1.5, 1.5],
                       'ell_genMotherPDG': [-511, 421]})
    w0 = W.event_weight(df, bm.start_params(), sides=('ell',))
    w1 = W.event_weight(df, bm.start_params(s_gap=1.0), sides=('ell',))
    assert abs(w1[0] / w0[0] - r15) < 1e-12 and w1[1] == w0[1]


def test_b2_composition():
    """Step B2: shares add to 1 per column and agree with class_shares; distances are symmetric, zero on
    the diagonal, and shrink as the class set loses the parameterized classes."""
    comp = bm.composition(classified(), with_c=False, level='group')
    tot = comp.groupby(['region', 'channel', 'view'])['share'].sum()
    assert np.allclose(tot, 1)
    assert set(comp['region']) == {'SR', 'CC-comb', 'WC-tight', 'WC-comb'}
    # the 'D' view of the old M1 table: comb D side + hadB is not one of its columns; check 'both' against
    # the per-table class_shares by recombining yields
    s = bm.class_shares(sorted(glob.glob(os.path.join(CSV_DIR, 'bbbar_modes_*.csv'))), model())
    assert abs(s.loc['N1 PYTHIA same', ('CC-comb', 'comb D')] - 39.60) < 0.05     # 39.66 before 2026-12-02
    cc = bm.composition(classified(), with_c=True, level='class')
    for cs in bm.CLASS_SETS:
        assert bm.distance(cc, 'SR', 'SR', cs) == 0
        assert abs(bm.distance(cc, 'SR', 'CC-comb', cs) - bm.distance(cc, 'CC-comb', 'SR', cs)) < 1e-15
    d = [bm.distance(cc, 'SR', 'CC-comb', cs) for cs in ('all', 'no_N1N2', 'no_model')]
    assert d[0] > d[1] > d[2] > 0
    # all D_M regions together (the docs quote the D_M window: 7.07 %, 1.65 %); before 2026-12-02: 0.0712, 0.0167
    assert abs(d[0] - 0.0709) < 0.001 and abs(d[2] - 0.0166) < 0.001
    assert set(bm.CLASS_SETS['no_model']) < set(bm.CLASS_SETS['no_N1N2']) < set(bm.CLASS_SETS['all'])


TESTS = [test_every_row_has_a_class, test_theta_family, test_class_rules_on_lines, test_draw_rules,
         test_own_row_c_for_anti_b, test_flavor_ambiguous_same_c, test_pythia_eps_rule,
         test_classify_side_and_samples, test_share_table, test_d1_weights, test_norms_and_eps_rate,
         test_rate_conservation_table, test_side_weight_rules, test_first_order_effects,
         test_gap_shape, test_b2_composition]


def main():
    for t in TESTS:
        t()
        print(f'ok  {t.__name__}')
    print(f'{len(TESTS)} tests passed')


if __name__ == '__main__':
    main()


def test_pd_factor():
    """B4-pD / B4-pD-form / B4-pD-norm (2026-12-08): the p*_D factor (1 - A exp(-p/p0)) / <...>_cell of the D-side
    PYTHIA cells keeps the generated D+- yield of every cell; sparse cells use the pooled spectrum; only the D side's
    PYTHIA cells change; NaN momenta and A = 0 give 1; no pd_counts and A != 0 stops."""
    import json
    import tempfile
    W = weights()
    assert set(W.pd_spectra) == {(b, c) for b in (511, 521) for c in bm.PD_CELLS}
    per = W.norms['per_b']
    for (b, c), (x, cnt) in W.pd_spectra.items():
        assert cnt.sum() >= bm.PD_MIN_COUNTS
        own = np.asarray(per[str(b)]['pd_counts'][c], float)
        if own.sum() >= bm.PD_MIN_COUNTS:
            assert np.array_equal(cnt, own)
        for A, p0 in ((0.6, 0.4), (-0.5, 0.2), (0.95, 0.8)):
            assert abs((cnt * W.pd_shape(x, A, p0) / W.pd_norm(b, c, A, p0)).sum() - cnt.sum()) < 1e-9 * cnt.sum()
    # the sparse cells of the committed truth: B+ has no D+ in n1_py_same, B0 one in n1_py_other -> pooled over |B|
    pooled = np.asarray(per['511']['pd_counts']['n1_py_same'], float) + np.asarray(per['521']['pd_counts']['n1_py_same'], float)
    assert np.array_equal(W.pd_spectra[(521, 'n1_py_same')][1], pooled)
    # weights per row
    cls_ = ['n1_py_same', 'n2_py', 'n2_ds_py', 'n1_py_rest', 'charmless_py', 'n2_excl', 'n1_py_other', 'n2_py']
    cl = pd.DataFrame(dict(m_class=cls_, m_row=-1, m_c=1.0, n_body=3))
    b = np.array([511, 521, 511, 511, 521, 511, 521, 511])
    p = np.array([0.1, 0.3, 1.5, 0.05, 0.2, 0.1, 0.7, np.nan])
    par = bm.start_params(pd_A=0.6, pd_p0=0.4)
    w0 = W.side_weight(cl, b, bm.start_params(), pstar=p, var='pD')
    w1 = W.side_weight(cl, b, par, pstar=p, var='pD')
    for i, (c, bb, x) in enumerate(zip(cls_, b, p)):
        if c in bm.PD_CELLS and np.isfinite(x):
            exp = (1 - 0.6 * np.exp(-x / 0.4)) / W.pd_norm(int(bb), c, 0.6, 0.4)
            assert abs(w1[i] / w0[i] - exp) < 1e-12, (c, w1[i] / w0[i], exp)
        else:
            assert w1[i] == w0[i], c
    assert w1[0] < w0[0] and w1[2] > w0[2]                # soft D suppressed, fast D enhanced
    assert np.array_equal(W.side_weight(cl, b, par, pstar=p, var='pl'), W.side_weight(cl, b, bm.start_params(),
                                                                                       pstar=p, var='pl'))
    assert np.array_equal(W.side_weight(cl, b, par), W.side_weight(cl, b, bm.start_params()))     # no momenta
    # physical limits: 1 - A exp(-p/p0) >= 0 for every p >= 0 needs A <= 1; p0 > 0
    import bbbar_fit as bf
    lim = bf.physical_limits(W)
    assert lim['pd_A'][0] is None and 0.99 < lim['pd_A'][1] < 1 and lim['pd_p0'][0] > 0
    assert 'pd_p0' not in bf.DEFAULT_FITTED and 'pd_A' in bf.DEFAULT_FITTED
    # a norms file without pd_counts (before 2026-12-08): A = 0 works, A != 0 stops
    with tempfile.TemporaryDirectory() as d:
        old = {k: v for k, v in W.norms.items() if k != 'pd_edges'}
        old['per_b'] = {bb: {k: v for k, v in pb.items() if k not in ('pd_counts', 'n_two_dplus', 'n_dplus_unmatched')}
                        for bb, pb in W.norms['per_b'].items()}
        path = os.path.join(d, 'norms.json')
        json.dump(old, open(path, 'w'))
        W2 = bm.ModelWeights(model(), norms_json=path)
        assert np.array_equal(W2.side_weight(cl, b, bm.start_params(), pstar=p, var='pD'), w0)
        try:
            W2.side_weight(cl, b, par, pstar=p, var='pD')
        except LookupError as err:
            assert 'pd_counts' in str(err)
        else:
            raise AssertionError('no error without pd_counts')


def test_pd_bins_factor():
    """B4-pD-bins (F3, 2026-12-09): the free p*_D bin factor f_i / <f>_cell of the D-side PYTHIA cells keeps the
    generated D+- yield per cell, follows the target's p*_D edges, is 1 at f = 1, and leaves other classes alone."""
    W = weights()
    f = {n: v for n, v in zip(bm.PD_BIN_PARAMS, (0.1, 0.3, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0))}
    for (b, c) in W.pd_spectra:
        fr = W.pd_bin_fractions(b, c)
        assert abs(fr.sum() - 1) < 1e-12 and len(fr) == 8
        fv = np.array(list(f.values()))
        assert abs((fr * fv / (fr @ fv)).sum() - 1) < 1e-12               # rate per cell
    cls_ = ['n1_py_same', 'n2_py', 'n1_py_other', 'n2_excl', 'n2_ds_py', 'n1_py_same']
    cl = pd.DataFrame(dict(m_class=cls_, m_row=-1, m_c=1.0, n_body=3))
    b = np.array([511, 511, 521, 511, 521, 521])
    p = np.array([0.05, 0.9, 1.25, 0.1, 5.0, np.nan])
    w0 = W.side_weight(cl, b, bm.start_params(), pstar=p, var='pD')
    w1 = W.side_weight(cl, b, bm.start_params(**f), pstar=p, var='pD')
    expect_bin = [0, 4, 5, None, 7, None]
    fv = np.array(list(f.values()))
    for i, (c, bb, k) in enumerate(zip(cls_, b, expect_bin)):
        if k is None:
            assert w1[i] == w0[i], c
        else:
            assert abs(w1[i] / w0[i] - fv[k] / (W.pd_bin_fractions(int(bb), c) @ fv)) < 1e-12, c
    assert np.array_equal(W.side_weight(cl, b, bm.start_params(**f), pstar=p, var='pl'), w0 * 0 + W.side_weight(
        cl, b, bm.start_params(), pstar=p, var='pl'))
    import bbbar_fit as bf
    assert not set(bm.PD_BIN_PARAMS) & set(bf.DEFAULT_FITTED)
    assert all(bf.physical_limits(W)[n][0] > 0 for n in bm.PD_BIN_PARAMS)


def test_pd_power_factor():
    """B4-pD-power (2026-12-09): p^k exp(-lam p) / <...>_cell of the D-side PYTHIA cells keeps the generated D+-
    yield per cell, is 1 at k = lam = 0, contains the ramp (k = 1, lam = 0), leaves other classes and NaN alone."""
    W = weights()
    for (b, c), (x, cnt) in W.pd_spectra.items():
        for k, lam in ((1.0, 0.0), (0.7, 0.8), (-0.3, -0.5)):
            g = W.pd_power_shape(x, k, lam) / W.pd_power_norm(b, c, k, lam)
            assert abs((cnt * g).sum() - cnt.sum()) < 1e-9 * cnt.sum()
    x, cnt = W.pd_spectra[(511, 'n1_py_same')]
    assert np.allclose(W.pd_power_shape(x, 1.0, 0.0) / W.pd_power_norm(511, 'n1_py_same', 1.0, 0.0),
                       x / ((cnt * x).sum() / cnt.sum()))                  # the ramp of B4-run2
    cls_ = ['n1_py_same', 'n2_py', 'n2_excl', 'n1_py_other']
    cl = pd.DataFrame(dict(m_class=cls_, m_row=-1, m_c=1.0, n_body=3))
    b = np.array([511, 511, 511, 521])
    p = np.array([0.3, 1.2, 0.3, np.nan])
    w0 = W.side_weight(cl, b, bm.start_params(), pstar=p, var='pD')
    w1 = W.side_weight(cl, b, bm.start_params(pd_k=0.8, pd_lam=0.5), pstar=p, var='pD')
    for i in (0, 1):
        exp = 0.3 ** 0.8 * np.exp(-0.5 * 0.3) if i == 0 else 1.2 ** 0.8 * np.exp(-0.5 * 1.2)
        assert abs(w1[i] / w0[i] - exp / W.pd_power_norm(511, cls_[i], 0.8, 0.5)) < 1e-12
    assert w1[2] == w0[2] and w1[3] == w0[3]
    import bbbar_fit as bf
    assert not set(bm.PD_POWER_PARAMS) & set(bf.DEFAULT_FITTED)


def test_pd_mx_factor():
    """B4-pD-mx (user 2026-12-09): p^kt exp(-beta m_X^2) / <...>_cell, m_X^2 = m_B^2 + m_D^2 - 2 m_B E_D, keeps the
    generated D+- yield per cell, is 1 at kt = beta = 0, beta > 0 favors a light X (fast D), leaves other classes
    and NaN alone."""
    W = weights()
    mB, mD = bm.PD_MX_MB, bm.PD_MX_MD
    assert abs(bm.ModelWeights.pd_mx2(0.0) - (mB - mD) ** 2) < 1e-12       # D at rest: X takes the rest
    pe = (mB ** 2 - mD ** 2) / (2 * mB)                                   # two-body endpoint (m_X = 0)
    assert abs(bm.ModelWeights.pd_mx2(pe)) < 1e-9
    for (b, c), (x, cnt) in W.pd_spectra.items():
        for kt, beta in ((0.9, 0.075), (0.5, -0.1), (0.0, 0.2)):
            g = W.pd_mx_shape(x, kt, beta) / W.pd_mx_norm(b, c, kt, beta)
            assert abs((cnt * g).sum() - cnt.sum()) < 1e-9 * cnt.sum()
    x = np.array([0.5, 1.0, 2.0])
    g = W.pd_mx_shape(x, 0.0, 0.1)
    assert g[0] < g[1] < g[2]                                             # lighter X preferred
    assert np.allclose(W.pd_mx_shape(x, 0.0, 0.0), 1.0)
    cls_ = ['n1_py_same', 'n2_py', 'n2_excl', 'n1_py_other']
    cl = pd.DataFrame(dict(m_class=cls_, m_row=-1, m_c=1.0, n_body=3))
    b = np.array([511, 511, 511, 521])
    p = np.array([0.3, 1.2, 0.3, np.nan])
    w0 = W.side_weight(cl, b, bm.start_params(), pstar=p, var='pD')
    w1 = W.side_weight(cl, b, bm.start_params(pd_kt=0.9, pd_beta=0.075), pstar=p, var='pD')
    for i in (0, 1):
        m2 = mB ** 2 + mD ** 2 - 2 * mB * np.sqrt(mD ** 2 + p[i] ** 2)
        exp = p[i] ** 0.9 * np.exp(-0.075 * (m2 - (mB - mD) ** 2))
        assert abs(w1[i] / w0[i] - exp / W.pd_mx_norm(511, cls_[i], 0.9, 0.075)) < 1e-12
    assert w1[2] == w0[2] and w1[3] == w0[3]
    import bbbar_fit as bf
    assert not set(bm.PD_MX_PARAMS) & set(bf.DEFAULT_FITTED)


def test_pv_labels():
    """b6-dplus (user 2026-12-21): the upper-vertex P/V label of PYTHIA b -> c cbar s(d) decays (cell n2_py) from
    the 7 stored daughters: B+- by the daughter charge, B0 by the sign of the net strangeness, else the common type of
    the two charm mesons; '' outside the cell and where undetermined."""
    for code, s in ((321, 1), (-321, -1), (311, 1), (310, 0), (130, 0), (431, 1), (-431, -1), (10431, 1), (333, 0),
                    (221, 0), (3122, -1), (-3122, 1), (4232, -1), (4332, -2), (531, -1), (211, 0), (22, 0), (11, 0)):
        assert bm.strangeness(code) == s, code
    cases = [(521, (411, -423, 311, 211, -211), 'P'),           # B+: upper = the positive charm
             (521, (-413, 421, -311, 111, 111), 'V'),           # B-: the negative one
             (521, (-421, 421, 211, 111), 'P'),
             (521, (411, -423, 111), 'P'),                      # B+ by the charge, S = 0 and mixed types
             (521, (411, -423, -321, 211, 111), 'P'),           # the charge wins over the strangeness (S < 0)
             (511, (413, -411, -321, 211, 111), 'P'),           # S < 0: anti-B0, upper = D-
             (511, (413, -411, 321, -211, 111), 'V'),           # S > 0: B0, upper = D*+
             (511, (421, -423, 211, -211, 111), ''),            # S = 0, types differ: undetermined
             (511, (421, -421, 211, -211, 111, 111), 'P'),      # S = 0, both D: P either way
             (511, (413, -411, 310, 111, 211, -211), '')]       # K0S carries no strangeness
    for b, codes, lab in cases:
        r = bm.classify_lists(lst(*codes), b, model())
        assert r['m_class'].iat[0] == bm.PV_CELL and r['upv'].iat[0] == lab, (b, codes, r[['m_class', 'upv']])
    r = bm.classify_lists(np.vstack([lst(-411, 411), lst(431, -411, 211, 111), lst(411, 211, -211, 111)]), 511,
                          model())                     # exclusive D+ D-, PYTHIA with a D_s, PYTHIA single charm
    assert r['m_row'].iat[0] >= 0 and r['m_class'].tolist()[1:] == ['n2_ds_py', 'n1_py_same']
    assert (r['upv'] == '').all()
    out = bm.classify_side(pd.DataFrame({f'D_{b}_{i}_daughterPDG': -1 for b in (511, 521) for i in range(7)},
                                        index=[0]), 'D', model())
    assert out['D_upv'].iat[0] == '' and 'D_upv' in bm.model_columns()


def test_pv_weights():
    """b6-dplus: k_pv weights the cell n2_py by 1 + k (P), 1 - k R_pv (V), 1 (''), R_pv = N_P / N_V of the generator
    labels; the cell's generator-level rate stays exact for any k_pv and slope a (slope and p*_D forms normalized over
    the k_pv-weighted cell); k_pv = 0 is today's weight; its prior counts only when it is fitted or held away from 0;
    its range keeps every weight positive; without labels or norms a non-zero k_pv stops."""
    import json
    import tempfile
    import bbbar_fit as bf
    W = weights()
    for b in (511, 521):
        pv = W.norms['per_b'][str(b)]['pv']
        n = pv['n_decays']
        assert abs(W.pv_R[b] - n['P'] / n['V']) < 1e-12
        cell = np.asarray(W.norms['per_b'][str(b)]['n_body_counts'][bm.PV_CELL], float)
        assert np.array_equal(sum(W.pv_n_counts[(b, t)] for t in bm.PV_TYPES), cell)
        assert sum(n.values()) == cell.sum()
        pdc = np.asarray(W.norms['per_b'][str(b)]['pd_counts'][bm.PV_CELL], float)
        assert np.array_equal(sum(W.pv_pd_counts[(b, t)] for t in bm.PV_TYPES), pdc)
        x, _ = W.pd_spectra[(b, bm.PV_CELL)]
        for k in (-0.999, -0.7, 0.3):
            g = W.pv_factors(b, k)
            assert abs(sum(g[t] * n[t] for t in bm.PV_TYPES) - cell.sum()) < 1e-9 * cell.sum()
            nn = np.arange(len(cell))
            for a in (-0.3, 0.0, 0.4):            # sum over decays of g exp(a n) / <g exp(a n)> = N
                tot = sum(g[t] * (W.pv_n_counts[(b, t)] * np.exp(a * nn)).sum() for t in bm.PV_TYPES)
                assert abs(tot / W.slope_norm(b, bm.PV_CELL, a, k) - cell.sum()) < 1e-9 * cell.sum()
            cw = W.pv_counts(W.pv_pd_counts, b, k)  # the D+- yield of the cell after k_pv, kept by every p*_D form
            hand = sum({'P': 1 + k, 'V': 1 - k * n['P'] / n['V'], '': 1.0}[t] * np.asarray(pv['pd_counts'][t], float)
                       for t in bm.PV_TYPES)        # the same from the norms file by hand
            assert np.allclose(cw, hand, rtol=1e-12)
            for f in (W.pd_shape(x, 0.6, 0.4) / W.pd_norm(b, bm.PV_CELL, 0.6, 0.4, k),
                      W.pd_mx_factor(x, b, bm.PV_CELL, 0.9, 0.075, k),
                      W.pd_power_factor(x, b, bm.PV_CELL, 0.5, 0.3, k)):
                assert abs((cw * f).sum() - cw.sum()) < 1e-9 * cw.sum()
            fb = np.array([0.8, 1.1, 1.0, 0.9, 1.0, 1.2, 1.0, 0.7])
            assert abs(W.pd_bin_fractions(b, bm.PV_CELL, k).sum() - 1) < 1e-12
            assert W.pd_bin_fractions(b, bm.PV_CELL, k) @ fb != W.pd_bin_fractions(b, bm.PV_CELL) @ fb
    # per row
    cl = pd.DataFrame(dict(m_class=['n2_py', 'n2_py', 'n2_py', 'n2_ds_py', 'n2_excl', 'n1_py_same'], m_row=[-1] * 4 + [0, -1],
                           m_c=1.0, n_body=[4, 5, 3, 4, 3, 4], upv=['P', 'V', '', '', '', '']))
    b = np.array([511, 521, 511, 511, 511, 521])
    w0 = W.side_weight(cl, b, bm.start_params())
    assert np.array_equal(w0, W.side_weight(cl.drop(columns='upv'), b, bm.start_params()))
    w1 = W.side_weight(cl, b, bm.start_params(k_pv=-0.7))
    assert np.allclose(w1 / w0, [0.3, 1 + 0.7 * W.pv_R[521], 1, 1, 1, 1], rtol=1e-12)
    p = bm.start_params(k_pv=-0.7, a=0.3)
    w2 = W.side_weight(cl, b, p)
    w2a = W.side_weight(cl, b, bm.start_params(a=0.3))
    for i in (0, 1, 2):                          # the slope norm of the cell changes with k_pv, the class factor not
        bb, lab = int(b[i]), cl['upv'].iat[i]
        exp = W.pv_factors(bb, -0.7)[lab] * np.exp(0.3 * cl['n_body'].iat[i] - W.slope_log_norm(bb, 'n2_py', 0.3, -0.7))
        assert abs(w2[i] / p['N2'] - exp) < 1e-12
    assert np.array_equal(w2[3:], w2a[3:])
    ps = np.array([0.3, 1.1, 0.7, 0.5, 0.4, 0.9])      # k_pv = 0 with a p*_D form on: the weights of before
    for over in (dict(pd_kt=0.9, pd_beta=0.075), dict(pd_A=0.5), dict(pd_f2=1.3, pd_f6=0.8)):
        assert np.array_equal(W.side_weight(cl, b, bm.start_params(**over), pstar=ps, var='pD'),
                              W.side_weight(cl.drop(columns='upv'), b, bm.start_params(**over), pstar=ps, var='pD'))
    try:                                         # labels missing: stop
        W.side_weight(cl.drop(columns='upv'), b, bm.start_params(k_pv=-0.7))
    except ValueError as err:
        assert 'upv' in str(err)
    else:
        raise AssertionError('k_pv without labels did not stop')
    W.side_weight(cl.drop(columns='upv').iloc[3:], b[3:], bm.start_params(k_pv=-0.7))   # no n2_py: fine
    # prior and range
    assert bm.prior_centre('k_pv') == bm.PV_START == -0.7 and bm.PARAMETERS['k_pv']['start'] == 0.0
    assert all(bm.prior_centre(n) == v['start'] for n, v in bm.PARAMETERS.items() if n != 'k_pv')
    assert bm.prior_penalty(bm.start_params()) == 0.0                          # off: no prior
    assert abs(bm.prior_penalty(bm.start_params(), free=['k_pv']) - (0.7 / 0.3) ** 2) < 1e-12
    assert abs(bm.prior_penalty(bm.start_params(k_pv=-0.4)) - 1) < 1e-12        # held at a tuned value: counts
    assert 'k_pv' not in bf.DEFAULT_FITTED
    lo, hi = bf.physical_limits(W)['k_pv']
    assert abs(lo + 1 - bf.LIMIT_MARGIN) < 1e-12 and abs(hi - 1 / max(W.pv_R.values()) + bf.LIMIT_MARGIN) < 1e-12
    for k in (lo, hi):
        assert (W.side_weight(cl, b, bm.start_params(k_pv=k)) > 0).all()
    # a norms file without the pv entries (before 2026-12-21): k_pv = 0 works, k_pv != 0 stops
    with tempfile.TemporaryDirectory() as d:
        old = dict(W.norms, per_b={bb: {k: v for k, v in pb.items() if k != 'pv'} for bb, pb in W.norms['per_b'].items()})
        path = os.path.join(d, 'norms.json')
        json.dump(old, open(path, 'w'))
        W2 = bm.ModelWeights(model(), norms_json=path)
        assert np.array_equal(W2.side_weight(cl, b, bm.start_params()), w0) and not W2.pv_R
        assert 'k_pv' not in bf.physical_limits(W2)
        try:
            W2.side_weight(cl, b, bm.start_params(k_pv=-0.7))
        except LookupError as err:
            assert 'pv' in str(err)
        else:
            raise AssertionError('k_pv without pv norms did not stop')


def test_pv_truth():
    """b6-dplus on the generator truth (Samples/mc_truth, 7 stored slots as in the ntuples): the labels give the
    counts of the norms file, are right wherever determined (true upper vertex from the signed B code), and the
    k_pv weights keep the cell's rate exactly. Needs uproot (skipped without it)."""
    import pytest
    uproot = pytest.importorskip('uproot')
    W = weights()
    for b_abs, (fname, tree) in {511: ('truth_mixed.root', 'B0'), 521: ('truth_charged.root', 'Bplus')}.items():
        a = uproot.open(os.path.join(ROOT, 'Samples', 'mc_truth', fname))[tree].arrays(
            ['PDG'] + [f'd{i}_PDG' for i in range(dt.N_SLOTS)], library='np')
        d7 = np.stack([a[f'd{i}_PDG'] for i in range(dt.N_SLOTS)], axis=1).astype(np.int64)
        res = bm.classify_lists(d7, b_abs, model())
        cell = (res['m_class'] == bm.PV_CELL).to_numpy()
        lab = res['upv'].to_numpy()
        assert (lab[~cell] == '').all()
        n = W.norms['per_b'][str(b_abs)]['pv']['n_decays']
        assert {t: int((lab[cell] == t).sum()) for t in bm.PV_TYPES} == n
        # truth: the upper-vertex charm has the sign of the B code
        sgn = np.sign(a['PDG'][cell]).astype(int)[:, None]
        dd = d7[cell]
        up = (np.sign(dd) == sgn) & np.isin(np.abs(dd), list(bm.PV_P | bm.PV_V))
        has_p = (up & np.isin(np.abs(dd), list(bm.PV_P))).any(axis=1)
        has_v = (up & np.isin(np.abs(dd), list(bm.PV_V))).any(axis=1)
        true = np.where(has_p & ~has_v, 'P', np.where(has_v & ~has_p, 'V', ''))
        det = lab[cell] != ''
        assert (lab[cell][det] == true[det]).mean() > 0.999
        assert ((true != '') & det).sum() > 0.9 * (true != '').sum()
        sub = res[cell].reset_index(drop=True)
        for k, aa in ((-0.7, 0.0), (-0.999, 0.25), (0.5, -0.3)):
            w = W.side_weight(sub, b_abs, bm.start_params(k_pv=k, a=aa, N2=1.0), use_c=False)
            assert abs(w.sum() - len(sub)) < 1e-9 * len(sub), (b_abs, k, aa, w.sum(), len(sub))


def test_dplus_upper_label():
    """b6-dplus-diag (2026-12-21): the label of the study factor k_dpup is the pair truth's upper vertex restricted to
    D+- (bbbar_pairs.pair_labels): hand cases (B flavour from D_b_flavor, then the generator mother, the n1 rule, a
    flavour against |B| not used), agreement with pair_labels on random candidates, None without its columns; k_dpup
    off is no factor, k_dpup on multiplies the labelled candidates only (event and side weights)."""
    import bbbar_pairs as bp
    df = pd.DataFrame({
        'D_mcPDG':        [411, -411, 411, 421, 411, -411, 411, 411, 411],
        'D_b_flavor':     [521, 521, -511, 521, 0, 0, 0, 511, 0],
        'D_b_abs':        [521, 521, 511, 521, 511, 521, 521, 521, 0],
        'D_m_class':      ['n2_py', 'n2_py', 'n2_py', 'n2_py', 'n2_py', 'n1_py_same', 'meas', 'n2_py', ''],
        'D_genMotherPDG': [0, 0, 0, 0, 511, 0, 0, 0, 0],
        'D_genGMPDG':     [0, 0, 0, 0, 0, 0, 0, 0, 0]})
    # D+ from B+: upper; D- from B+: lower; D+ from B0bar: lower; D0: not a D+; flavour from the mother B0: upper;
    # n1 single charm: lower; no flavour: not upper; B0 flavour against |B| 521: not used; no B: not upper
    assert bm.dplus_upper_mask(df).tolist() == [True, False, False, False, True, False, False, False, False]
    assert bm.dplus_upper_mask(df.drop(columns=['D_b_flavor'])) is None
    assert bm.dplus_upper_mask(df.drop(columns=['D_mcPDG'])) is None
    assert bm.dplus_upper_mask(df.drop(columns=['D_genMotherPDG'])) is None     # the B0 flavour of PYTHIA decays
    rng = np.random.default_rng(3)
    n = 5000
    b = rng.choice([511, 521], n)
    r = pd.DataFrame({'D_mcPDG': rng.choice([411, -411, 421, -421, 413], n),
                      'D_b_flavor': np.where(rng.random(n) < 0.8, rng.choice([-1, 1], n) * b, 0),
                      'D_b_abs': np.where(rng.random(n) < 0.95, b, 0),
                      'D_m_class': rng.choice(['n2_py', 'n1_py_same', 'meas', 'n2'], n),
                      'D_genMotherPDG': rng.choice([0, 511, -511, 521, -521, 413], n),
                      'D_genGMPDG': rng.choice([0, 511, -521], n)})
    ref = (bp.pair_labels(r, 'bkg_hadronicB_secondaryL')['d_vertex'].to_numpy() == 'upper') & \
        (np.abs(r['D_mcPDG'].to_numpy()) == 411)
    got = bm.dplus_upper_mask(r)
    assert (got == ref).all() and 0.05 < got.mean() < 0.4, got.mean()
    # the factor on the event and side weights (a measured-class D side, so the side weights are simple)
    W = weights()
    t = W.model.table
    row = int(np.flatnonzero(t['m_class'].to_numpy() == 'meas_exact')[0])
    ev = df.iloc[:4].assign(D_m_row=row, D_m_c=1.0, D_n_body=3, D_m_class='meas_exact')
    ev['D_b_abs'] = int(abs(t['mother_pdg'].to_numpy()[row]))
    ev['D_b_flavor'] = np.where(np.arange(4) == 0, 1, -1) * ev['D_b_abs'] * np.sign(ev['D_mcPDG'])
    lab = bm.dplus_upper_mask(ev)
    assert lab.tolist() == [True, False, False, False]
    p0 = bm.start_params()
    w0 = W.event_weight(ev, p0, sides=('D',))
    w1 = W.event_weight(ev, dict(p0, k_dpup=-0.4), sides=('D',))
    assert np.allclose(w1 / w0, np.where(lab, 0.6, 1.0), rtol=1e-12)
    sw, cand = W.side_weights(ev, dict(p0, k_dpup=-0.4), sides=('D',))
    assert np.allclose(sw['D'], W.side_weights(ev, p0, sides=('D',))[0]['D']) and np.allclose(cand, w1 / sw['D'])
    assert np.allclose(W.event_weight(ev.drop(columns=['D_mcPDG']), p0, sides=('D',)), w0)   # off: no columns needed
    try:
        W.event_weight(ev.drop(columns=['D_mcPDG']), dict(p0, k_dpup=0.1), sides=('D',))
        raise AssertionError('k_dpup on without D_mcPDG must stop')
    except ValueError as err:
        assert 'k_dpup' in str(err)
    assert np.allclose(W.event_weight(ev.rename(columns=lambda c: c.replace('D_', 'ell_')), dict(p0, k_dpup=0.5),
                                      sides=('ell',)),
                       W.event_weight(ev.rename(columns=lambda c: c.replace('D_', 'ell_')), p0, sides=('ell',)))
    assert 'k_dpup' not in bm.DEFAULT_SCOPE and set(bm.DPUP_COLUMNS) <= set(bm.model_columns())
