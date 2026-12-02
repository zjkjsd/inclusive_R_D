"""Tests of the source model of the c (scripts/tools/bbbar_toys.py and the linear expressions of
scripts/tools/pdg_match.py; step B1 model code, point M4, decisions of 2026-12-02).

Run: python3 scripts/tests/test_bbbar_toys.py. Needs numpy and pandas; reads the decay file and the cached
PDG table (no ntuples, no network). About 2 minutes (six full rebuilds of the PDG table).
"""
import os
import sys

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'tools'))
import bbbar_toys as bt           # noqa: E402
import pdg_match as pm            # noqa: E402

_T = None
_M = {}


def table():
    global _T
    if _T is None:
        _T = pm.build_mode_pdg_table()
    return _T


def model(name='full'):
    if name not in _M:
        t = table()
        e, s = pm.c_source_tables(t)
        comps = bt.build_common_components(e, s, t)
        if name == 'none':
            comps = []
        elif name == 'no_f00':
            comps = [c for c in comps if c['name'] != 'f00_fpm']
        elif name == 'f00_only':
            comps = [c for c in comps if c['name'] == 'f00_fpm']
        _M[name] = bt.SourceModel(table=t, components=comps)
    return _M[name]


def model_components():
    t = table()
    e, s = pm.c_source_tables(t)
    return bt.build_common_components(e, s, t)


def rows_of(line):
    t = table()
    return [i for i, d in enumerate(t['dec_lines']) if str(line) in d.split()]


def lin_sigma(i):
    return np.sqrt(sum(v * v for v in table().attrs['c_lin'][i].values()))


def test_linear_expression_reproduces_table():
    """M4.1: a0 (clipped) is the c of every row; sqrt(sum coef^2) is sigma_c except for the tau rows (the
    partner added, as decided) and nodes whose inputs share a source."""
    t = table()
    c, s, a0 = t['c'].to_numpy(), t['sigma_c'].to_numpy(), np.array(t.attrs['c_a0'])
    fin = np.isfinite(c)
    assert np.allclose(np.maximum(a0, 0.0)[fin], c[fin])
    has = np.array([bool(d) for d in t.attrs['c_lin']])
    ok = np.isfinite(s) & (s > 0)
    assert not (ok & ~has).any() and not (has & ~ok).any()
    ls = np.array([lin_sigma(i) for i in range(len(t))])
    diff = ok & (np.abs(ls / np.where(ok, s, 1) - 1) > 1e-6)
    assert set(t.loc[diff, 'how']) <= {'ratio', 'node'}
    assert (t.loc[diff, 'how'] == 'node').sum() <= 4
    # B0 -> D- tau nu: 15.0 % (R) and the partner's 2.37 % in quadrature
    i = rows_of(418)[0]
    assert abs(s[i] / c[i] - 0.15) < 1e-9 and abs(ls[i] / c[i] - np.hypot(0.15, 0.0005 / 0.0211)) < 1e-4
    # the table itself is what pdg_match wrote
    disk = pm.read_table(pm.DEFAULT_TABLE_CSV)
    assert np.allclose(disk['c'], t['c'], rtol=1e-5, equal_nan=True)


def test_shared_sources():
    """e/mu lines of one PDG (or override) entry and the charge conjugates share their sources."""
    t = table()
    lin = t.attrs['c_lin']
    e_, mu_ = rows_of(366)[0], rows_of(390)[0]            # B0 -> D*- e nu, D*- mu nu (one HFLAV entry)
    assert set(lin[e_]) == set(lin[mu_]) == {'ovr:511:-413_-11_12'}
    a, b = rows_of(621)[0], rows_of(2431)[0]               # B0 -> D_s*+ D-, and its conjugate
    assert lin[a] == lin[b]
    # a node remainder moves against what it subtracts: 647 (D- D*0 K+) subtracts pdg:S042.489
    i = rows_of(647)[0]
    assert lin[i]['pdg:S042.261'] > 0 and lin[i]['pdg:S042.489'] < 0
    # ... also the lines it subtracts as 1 +- 1 or limit/2 +- limit/2, through their own source
    # (a few positive: a node that subtracts another remainder of the same line, minus times minus)
    signs = [v < 0 for i, d in enumerate(lin) if t['how'].iat[i] == 'node'
             for name, v in d.items() if name.startswith(('unm:', 'limit:'))]
    assert len(signs) > 50 and np.mean(signs) > 0.95
    assert not any(n.startswith('unset:') for d in lin for n in d)
    # the tau row carries the partner's source with the factor R x BF_MC(partner) / BF_MC
    k = rows_of(418)[0]
    assert 'ovr:511:-411_-11_12' in lin[k] and any(n.startswith('R:HFLAV 2023 SM R(D)') for n in lin[k])


def test_drawn_rows():
    """M1 (b): only the drawn classes move; a broad-D** tau row keeps its R only."""
    m = model('none')
    assert (np.abs(m.A[~m.drawn]).sum(axis=1) == 0).all()
    tb = np.flatnonzero(m.m_class == 'sl_tau_broad')
    assert len(tb) > 0
    for i in tb:
        assert all(m.names[j].startswith('R:') for j in np.flatnonzero(m.A[i]))
    # gap and broad D** lines and N1/N2 lines are not drawn
    for cls in ('sl_gap_eta', 'sl_broad', 'n1_excl', 'n2_excl'):
        sel = m.m_class == cls
        assert sel.any() and (np.abs(m.A[sel]).sum() == 0)


def test_carve_keeps_sigma():
    """M4.2 A1: a component taken out of a quoted error leaves the sigma of a one-source row unchanged
    (f00 excluded; except the few LHCb lines whose parts exceed their quoted error)."""
    m, m0 = model('no_f00'), model('none')
    s, s0 = m.sigma(), m0.sigma()
    over = {x[1] for x in m.carve_overflow}
    t = table()
    lin = t.attrs['c_lin']
    for i in np.flatnonzero(m.drawn & (s0 > 0)):
        # rows with one source only: with several, shared components correlate them (physics, not loss)
        if len(lin[i]) != 1 or any(n in over for n in lin[i]):
            continue
        assert abs(s[i] / s0[i] - 1) < 1e-9, (t['names'].iat[i], s[i], s0[i])
    # BaBar 2011: two BaBar modes are now correlated with rho = q1 q2 (lines 646 and 648)
    C = m.covariance()
    i, j = rows_of(646)[0], rows_of(648)[0]
    rho = C[i, j] / np.sqrt(C[i, i] * C[j, j])
    q1 = 0.054 / (t['sigma_c'].iat[i] / t['c'].iat[i])
    q2 = 0.062 / (t['sigma_c'].iat[j] / t['c'].iat[j])
    assert abs(rho - q1 * q2) < 0.02, (rho, q1 * q2)
    # B0 / B+ D* l nu: the common part 2.24 % of 3.0 %
    i, j = rows_of(366)[0], rows_of(3998)[0]
    assert abs(C[i, j] / np.sqrt(C[i, i] * C[j, j]) - (0.0011 / 0.049) / (0.001585 / 0.052724)) < 1e-6
    # the LHCb lines follow S042.49 (line 620, B0 -> D*- D_s+): rho = 0.098 / (sigma_c/c of 4184 and 620)
    i, j = rows_of(620)[0], rows_of(4184)[0]
    rho = C[i, j] / np.sqrt(C[i, i] * C[j, j])
    q = 0.098 / (t['sigma_c'].iat[j] / t['c'].iat[j])
    assert abs(rho - q) < 1e-6, (rho, q)
    # the 30 % composition of the D_s*+ mode is the same on the B+ line and its B0 copy
    jc = m.col['LHCb_Dsstar_composition']
    for line in (4183, 624, 4185, 626, 4187, 628):
        r = rows_of(line)[0]
        assert abs(m.A[r, jc] / t['c'].iat[r] - 0.30) < 1e-9, line


def test_f00_added():
    """M4.2: f+-/f00 is added on top of the measured hadronic rows only: sigma^2 grows by (f c)^2, with
    the sign + on B0 and - on B+ measurements; nothing on externals, overrides, tau ratios, semileptonic."""
    m, m0 = model('f00_only'), model('none')
    t = table()
    j = m.col['f00_fpm']
    i = rows_of(4065)[0]                                   # B+ -> J/psi K+, exact
    c = t['c'].iat[i]
    assert abs(m.sigma()[i] ** 2 - m0.sigma()[i] ** 2 - (bt.F00['B+'] * c) ** 2) < 1e-12
    assert abs(m.A[i, j] - bt.F00['B+'] * c) < 1e-12 and m.A[i, j] < 0
    k = rows_of(428)[0]                                    # B0 -> J/psi K0, exact: positive
    assert abs(m.A[k, j] - bt.F00['B0'] * t['c'].iat[k]) < 1e-12 and m.A[k, j] > 0
    hit = np.flatnonzero(m.A[:, j])
    assert set(t['how'].iloc[hit]) <= set(bt.F00_HOW)
    assert not t['is_sl'].iloc[hit].astype(bool).any()
    # in the full model too: not on the LHCb externals (they share pdg:S042.49) nor on the overrides
    mf = model('full')
    jf = mf.col['f00_fpm']
    for line in (4184, 4183, 624, 366, 3998, 4019):
        for r in rows_of(line):
            assert mf.A[r, jf] == 0, line


def test_ds0_one_sided():
    """M4.3 D1 / M4.4: the four D_s0* lines share one one-sided source, c / B with B = 1 - 0.2 |z|; the
    analytic column is the second moment of c about the nominal (0.319 c); the toys reproduce it and only
    raise these lines through it."""
    m = model('full')
    j = m.col['Ds0star_to_Dspi0']
    assert m.kind['Ds0star_to_Dspi0'] == 'one_sided'
    rows = np.flatnonzero(m.A[:, j])
    assert len(rows) == 8                                  # 4 lines and their conjugates
    assert abs(bt.DS0_RMS * 0.2 - 0.319) < 0.002
    assert np.allclose(m.A[rows, j], bt.DS0_RMS * 0.2 * m.c[rows])
    # toys of this source alone: c >= nominal, rms about the nominal = the analytic coefficient
    only = bt.SourceModel(table=table(), components=[c for c in model_components() if c['name'] == 'Ds0star_to_Dspi0'])
    only.A[:, [k for k, n in enumerate(only.names) if n != 'Ds0star_to_Dspi0']] = 0.0
    c = only.toys(20000)[:, rows]
    assert (c >= only.c[rows] - 1e-12).all()
    rms = np.sqrt(((c - only.c[rows]) ** 2).mean(axis=0))
    assert np.allclose(rms / only.A[rows, only.col['Ds0star_to_Dspi0']], 1, atol=0.03), rms


def test_toys_match_analytic():
    """M4.4: toy sigma of every drawn row with sigma_c/c < 0.3 within 5 % of the analytic one."""
    m = model('full')
    c = m.toys(4000)
    s = m.sigma()
    sel = m.drawn & (s > 0) & (s < 0.3 * m.c)
    st = c[:, sel].std(axis=0, ddof=1)
    r = st / s[sel]
    assert np.quantile(np.abs(r - 1), 0.99) < 0.06 and np.median(np.abs(r - 1)) < 0.02, np.quantile(r, [0, .5, 1])
    # same seed, same toys
    assert np.array_equal(m.toys(5)[:, sel], m.toys(5)[:, sel])


def test_rebuild_check():
    """M4.1 check: full rebuilds of the table with drawn inputs agree with the frozen linear model."""
    m = model('none')
    tau = np.isin(m.m_class, ['sl_tau_rsl', 'sl_tau_broad'])
    # every drawn row but the tau rows is exactly linear in the inputs (construction frozen, both clipped)
    res = bt.rebuild_check(n=3, seed=11, table=table(), drawn_rows=m.drawn & ~tau)
    assert 'error' not in res or res['error'].isna().all(), res
    assert (res['max_dev'] < 1e-6).all(), res
    # tau rows: R x partner, second order only (the broad-D** ones draw their R alone in the toys)
    res = bt.rebuild_check(n=3, seed=11, table=table(), drawn_rows=m.drawn & (m.m_class == 'sl_tau_rsl'))
    assert (res['max_dev'] < 0.5).all() and (res['median_dev'] < 0.1).all(), res


TESTS = [test_linear_expression_reproduces_table, test_shared_sources, test_drawn_rows, test_carve_keeps_sigma,
         test_f00_added, test_ds0_one_sided, test_toys_match_analytic, test_rebuild_check]


def main():
    for t in TESTS:
        t()
        print(f'ok  {t.__name__}')
    print(f'{len(TESTS)} tests passed')


if __name__ == '__main__':
    main()
