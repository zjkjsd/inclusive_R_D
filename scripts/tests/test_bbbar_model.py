"""Tests of scripts/tools/bbbar_model.py (B0 model code, point M1: line lookup and model classes).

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
    # numbers of M1 fact 6 (docs/B0_MODEL_CODE_REVIEW.md, 2026-11-30)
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
    tabs = dt.load_mode_tables(os.path.join(CSV_DIR, 'bbbar_modes_run1_e_combCR.csv'))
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
    """Reproduces the M1 share table of docs/B0_MODEL_CODE_REVIEW.md (raw shares, 0.1 % rounding)."""
    paths = sorted(glob.glob(os.path.join(CSV_DIR, 'bbbar_modes_*.csv')))
    assert len(paths) == 12
    s = bm.class_shares(paths, model())
    assert np.allclose(s.sum(), 100)
    ref = {('measured hadronic', 'combCR', 'comb D'): 23.8, ('N1 PYTHIA same', 'combCR', 'comb D'): 39.7,
           ('N1 PYTHIA other', 'WC', 'comb D'): 7.3, ('N2 exclusive theta', 'combCR', 'hadB'): 14.1,
           ('N2 PYTHIA', 'SR', 'comb D'): 17.1, ('r_SL', 'WC', 'comb ell'): 60.3,
           ('gap eta', 'WC', 'comb ell'): 2.8, ('measured hadronic', 'SR', 'hadB'): 60.4,
           ('N2 exclusive D_s', 'WC', 'hadB'): 4.3, ('broad D** and tau', 'WC', 'comb ell'): 5.4}
    for (g, r, tb), v in ref.items():
        assert abs(s.loc[g, (r, tb)] - v) < 0.051, (g, r, tb, s.loc[g, (r, tb)], v)
    assert s.loc['no ancestor B'].abs().max() == 0


TESTS = [test_every_row_has_a_class, test_theta_family, test_class_rules_on_lines, test_draw_rules,
         test_own_row_c_for_anti_b, test_flavor_ambiguous_same_c, test_pythia_eps_rule,
         test_classify_side_and_samples, test_share_table]


def main():
    for t in TESTS:
        t()
        print(f'ok  {t.__name__}')
    print(f'{len(TESTS)} tests passed')


if __name__ == '__main__':
    main()
