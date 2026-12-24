"""Tests of the PID correction tables: scripts/1_create_PIDweights.py (pid-tables) with a stand-in for the Belle II
Systematics Framework, and utilities.lepton_efficiency_table (pid-switch). No ntuples and no framework are needed; with
sysvar installed (basf2) test_weights_with_sysvar also checks the weights of single tracks.

Run: python3 scripts/tests/test_pid_tables.py   (about a minute)
"""
import contextlib
import importlib.util
import io
import itertools
import json
import os
import shutil
import sys
import tempfile
import types
import unittest

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'tools'))
import utilities as util          # noqa: E402

TABLES = os.path.join(ROOT, 'MC16_sys_tables', 'MC16_pid_tables')
KEYS = ['p_min', 'p_max', 'cosTheta_min', 'cosTheta_max', 'charge_min', 'charge_max']
MERGED = {'pi_efficiency': 0.2, 'pi_k_fake': 0.5}      # pid-pi-bins: the notebook's momentum edge the script leaves out


def _script():
    spec = importlib.util.spec_from_file_location('pidw', os.path.join(ROOT, 'scripts', '1_create_PIDweights.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@contextlib.contextmanager
def repo_tables():
    """utilities reads the PID tables of this repository instead of the KEKCC path."""
    saved = util._pid_table
    util._pid_table = lambda path: pd.read_csv(os.path.join(TABLES, os.path.basename(path)))
    try:
        yield
    finally:
        util._pid_table = saved


def raises(error, text, f, *args, **kw):
    try:
        f(*args, **kw)
    except error as e:
        assert text in str(e), f'{text!r} not in {e}'
    else:
        raise AssertionError(f'no {error.__name__} ({text})')


def test_settings_are_those_of_the_notebook():
    """The script asks the framework for exactly the 30 tables of the notebook, with the same settings (the code cells
    that call the framework are executed here with a stand-in), but for the merged lowest pion bins (pid-pi-bins)."""
    s, want = _script(), {}

    def produce(output, **cfg):
        want[os.path.basename(output)[:-len('.csv')]] = cfg
    cells = json.load(open(os.path.join(ROOT, 'Notebooks', '1_create_PIDweights.ipynb')))['cells']
    space = {'os': types.SimpleNamespace(makedirs=lambda *a, **kw: None),
             'wm': types.SimpleNamespace(produce_data_mc_ratio=produce)}
    for cell in cells:
        src = ''.join(cell['source'])
        if cell['cell_type'] == 'code' and 'produce_data_mc_ratio(' in src:
            exec(src, space)
    got = s.table_configs()
    assert len(want) == 30 and set(got) == set(want)
    # the notebook gives no sample for this table; the framework's own choice for kaons is the D* sample
    assert 'model_names' not in want['k_efficiency_run1']
    want['k_efficiency_run1']['model_names'] = ['Dst']
    notebook = {name: json.loads(json.dumps(cfg)) for name, cfg in want.items()}
    for name in want:
        edge = MERGED.get(name[:-len('_run1')])
        if edge is not None:
            want[name]['binning'][0].remove(edge)
        assert got[name] == want[name], name
    assert got['pi_efficiency_run1']['binning'][0][:3] == [0, 0.4, 0.6]
    assert got['pi_k_fake_run2']['binning'][0][:3] == [0.2, 1.1, 1.4]
    # the committed tables have these bins; the lepton samples' tables are the ones '--tables e_* mu_*' selects
    for name, cfg in got.items():
        table = pd.read_csv(os.path.join(TABLES, name + '.csv'))
        s.check_table(table, notebook[name] if _old_bins(name, table) else cfg)
    lepton = s.table_configs(patterns=['e_*', 'mu_*'])
    assert set(lepton) == {n for n, c in got.items() if c['model_names'] != ['Dst']} and len(lepton) == 14
    assert set(s.table_configs(['run2'], ['mu_eff*'])) == {f'mu_efficiency_run2_{x}' for x in ('TwophotonMumu', 'Radmumu')}


def _old_bins(name, table):
    """True for a pion table still made with the notebook's bins (before the analyst's run after pid-pi-bins)."""
    return MERGED.get(name[:-len('_run1')]) in set(table['p_min'])


def _copy_tables(s, out_dir):
    """The committed tables; one that still has the notebook's bins is replaced by a stand-in with the script's."""
    for name, cfg in s.table_configs().items():
        shutil.copy(os.path.join(TABLES, name + '.csv'), out_dir)
        path = os.path.join(out_dir, name + '.csv')
        if _old_bins(name, pd.read_csv(path)):
            _framework()[0].produce_data_mc_ratio(**cfg, output=path[:-len('.csv')] + '_new.csv')
            os.replace(path[:-len('.csv')] + '_new.csv', path)


def _framework(bad=()):
    """A stand-in for weight_table: the table of the asked binning, every ratio 0.9 (bad: {name: what goes wrong})."""
    calls = []

    def produce(output, cut, binning, **cfg):
        name = os.path.basename(output)[:-len('_new.csv')]
        calls.append(name)
        if bad and bad.get(name) == 'crash':
            raise RuntimeError('no such collection')
        if bad and bad.get(name) == 'silent':
            return
        rows = [dict(zip(KEYS, [e for pair in b for e in pair])) for b in
                itertools.product(*(list(zip(x, x[1:])) for x in binning))]
        t = pd.DataFrame(rows).assign(variable=cut.split(' > ')[0], threshold=float(cut.split(' > ')[1]), data_MC_ratio=0.9)
        for kind in ('stat_up', 'stat_dn', 'sys_up', 'sys_dn'):
            t[f'data_MC_uncertainty_{kind}'] = 0.01
        if bad and bad.get(name) == 'short':
            t = t.iloc[:-1]
        if bad and bad.get(name) == 'nan':
            t.loc[3, 'data_MC_ratio'] = np.nan
        t.to_csv(output, index=False)
    return types.SimpleNamespace(produce_data_mc_ratio=produce), calls


def _run(s, argv, framework=None):
    """(what main printed, its exit message or None)"""
    out, saved, path = io.StringIO(), sys.modules.get('weight_table'), list(sys.path)
    if framework is not None:
        sys.modules['weight_table'] = framework
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            s.main(argv)
        code = None
    except SystemExit as e:
        code = str(e)
    finally:
        sys.path[:] = path
        sys.modules.pop('weight_table', None)
        if saved is not None:
            sys.modules['weight_table'] = saved
    return out.getvalue(), code


def test_script_replaces_only_complete_tables():
    s = _script()
    s.heatmap = lambda name, cfg, out_dir: plotted.append(name)
    names = ['e_efficiency_run2_Bhabha', 'mu_efficiency_run2_Radmumu', 'pi_e_fake_run2', 'K_mu_fake_run2',
             'mu_efficiency_run2_TwophotonMumu']
    with tempfile.TemporaryDirectory() as d:
        for n in names:
            shutil.copy(os.path.join(TABLES, n + '.csv'), d)
        old = {n: open(os.path.join(d, n + '.csv')).read() for n in names}
        plotted = []
        open(os.path.join(d, names[4] + '_new.csv'), 'w').write(old[names[4]])       # left over from a stopped run
        fw, calls = _framework({names[1]: 'crash', names[2]: 'short', names[3]: 'nan', names[4]: 'silent'})
        out, code = _run(s, ['--runs', 'run2', '--out-dir', d, '--tables'] + names, fw)
        assert sorted(calls) == sorted(names) and plotted == names[:1]
        assert 'FAILED (old files kept)' in code and all(n in code for n in names[1:]) and names[0] not in code
        for n in names:
            assert (open(os.path.join(d, n + '.csv')).read() == old[n]) == (n != names[0]), n
        assert '1 of 5 tables made' in out and 'ratio new / old - 1: median' in out
        log = json.load(open(os.path.join(d, 'pid_tables_run2.json')))
        assert list(log) == names[:1] and log[names[0]]['settings']['model_names'] == ['Bhabha']
        assert log[names[0]]['sf_version'] == 'unknown'
        # a second call with the failed tables only: added to the record; no old table for one of them
        os.remove(os.path.join(d, names[2] + '.csv'))
        fw, calls = _framework()
        out, code = _run(s, ['--runs', 'run2', '--out-dir', d, '--tables'] + names[1:], fw)
        assert code is None and sorted(calls) == sorted(names[1:]) and 'no old table' in out and '4 of 4' in out
        assert set(json.load(open(os.path.join(d, 'pid_tables_run2.json')))) == set(names)
        assert not [f for f in os.listdir(d) if '_new' in f or f.endswith('.new')]
        # a heatmap that fails does not count as a failed table
        s.heatmap = lambda name, cfg, out_dir: 1 / 0
        out, code = _run(s, ['--runs', 'run2', '--out-dir', d, '--tables', names[0]], _framework()[0])
        assert code is None and 'NO HEATMAP' in out
        assert 'no table matches' in _run(s, ['--tables', 'nothing'])[1]
        # a record that cannot be written: said so, the table and its heatmap are made
        plotted = []
        s.heatmap = lambda name, cfg, out_dir: plotted.append(name)
        open(os.path.join(d, 'pid_tables_run2.json'), 'w').write('<<<<<<< HEAD')
        out, code = _run(s, ['--runs', 'run2', '--out-dir', d, '--tables', names[0]], _framework()[0])
        assert code is None and 'NOT RECORDED' in out and '1 of 1 tables made' in out and plotted == names[:1]


def test_check_and_sample_comparison():
    """--check on the committed tables: no framework, every table complete, the comparison of the two lepton samples."""
    s = _script()
    s.heatmap = lambda *a: None
    with tempfile.TemporaryDirectory() as d:
        _copy_tables(s, d)
        out, code = _run(s, ['--check', '--out-dir', d])
        assert code is None and '30 of 30 tables are complete' in out
        assert open(os.path.join(d, 'lepton_efficiency_samples.pdf'), 'rb').read(5) == b'%PDF-'
        assert out.count('data/MC of Radmumu / data/MC of TwophotonMumu') == 2
        assert out.count('NOT made by this script') == 30 and 'WARNING: 30 tables were not made by this script' in out
        # one printed number by hand: mu, run 2, the lowest momentum and cos(theta) bin, mean of the two charges
        both = [pd.read_csv(os.path.join(TABLES, f'mu_efficiency_run2_{x}.csv')).query('p_min == 0.6 and cosTheta_max < -0.6')
                for x in ('Radmumu', 'TwophotonMumu')]
        assert [len(t) for t in both] == [2, 2]
        line = out.split('mu efficiency, run2')[1].splitlines()[3].split()
        assert line[:2] == ['0.6', '0.9'] and abs(float(line[2]) - both[0].data_MC_ratio.mean() / both[1].data_MC_ratio.mean()) < 6e-4
        # both runs in one call: every table is recorded in the file of its run, --check then names the rest
        made = ['mu_efficiency_run1_Radmumu', 'mu_efficiency_run2_Radmumu']
        assert _run(s, ['--out-dir', d, '--tables', 'mu_eff*Radmumu'], _framework()[0])[1] is None
        assert [list(json.load(open(os.path.join(d, f'pid_tables_{r}.json')))) for r in ('run1', 'run2')] == [made[:1], made[1:]]
        out, code = _run(s, ['--check', '--out-dir', d])
        assert code is None and 'WARNING: 28 tables' in out and not any(n in out.split('WARNING')[1] for n in made)
        rec = json.load(open(os.path.join(d, 'pid_tables_run2.json')))
        rec[made[1]]['sf_version'] = '20261119'
        json.dump(rec, open(os.path.join(d, 'pid_tables_run2.json'), 'w'))
        assert 'different framework versions: 20261119, unknown' in _run(s, ['--check', '--out-dir', d])[0]
        os.remove(os.path.join(d, 'k_pi_fake_run1.csv'))
        assert 'k_pi_fake_run1' in _run(s, ['--check', '--out-dir', d, '--runs', 'run1'])[1]


def test_lepton_efficiency_table():
    """pid-switch: the rows of the two-photon table in its region (low momentum, inner cos(theta) bins), of the other
    sample everywhere else, every momentum once from the lowest to the highest edge in every cos(theta) and charge bin;
    tables that do not fit together are refused."""
    with repo_tables():
        for ch, run in itertools.product(('e', 'mu'), ('run1', 'run2')):
            low, high = (util.lepton_efficiency_table(ch, run, sample=x) for x in util.LEPTON_EFF_SAMPLES[ch])
            for region in (None, {'p_max': 1.2, 'cos': [-0.682, 0.8829]}, {'p_max': 2.1, 'cos': [-0.866, 0.9563]}):
                t = util.lepton_efficiency_table(ch, run, twophoton=region)
                at, (c0, c1) = (1.5, (-0.682, 0.8829)) if region is None else region.values()
                n = {}
                for name, x in (('low', low), ('high', high), ('both', t)):
                    two = (x.p_max <= at) & (x.cosTheta_min >= c0) & (x.cosTheta_max <= c1)
                    n[name] = x[two].reset_index(drop=True), x[~two].reset_index(drop=True)
                pd.testing.assert_frame_equal(n['both'][0], n['low'][0])
                pd.testing.assert_frame_equal(n['both'][1], n['high'][1])
                assert n['low'][0].cosTheta_min.nunique() == (6 if c0 == -0.682 else 8)
                for _, g in t.groupby(['cosTheta_min', 'charge_min']):
                    g = g.sort_values('p_min')
                    assert (g.p_min.to_numpy()[1:] == g.p_max.to_numpy()[:-1]).all() and g.p_max.max() == 4.5
                    assert g.p_min.min() == low.p_min.min()
                assert len(t) == t[['cosTheta_min', 'charge_min']].drop_duplicates().shape[0] * t.p_min.nunique()
            for p, cos, word in ((1.6, [-0.682, 0.8829], '1.6 is not a p edge'), (4, [-0.682, 0.8829], '4 is not a p edge'),
                                 (1.5, [-0.7, 0.8829], '-0.7 is not a cosTheta edge'),
                                 (1.5, [-0.682, 0.92], '0.92 is not a cosTheta edge')):
                raises(ValueError, word, util.lepton_efficiency_table, ch, run, twophoton={'p_max': p, 'cos': cos})
            raises(ValueError, 'is not', util.lepton_efficiency_table, ch, run, sample='Jpsi')
        read = util._pid_table
        # sysvar cuts all tracks in one set of edges: other momentum bins below 1.5 GeV or a missing bin are refused
        broken = {'other momentum bins': ('Radmumu', lambda t: t.replace({'p_min': {0.9: 1.0}, 'p_max': {0.9: 1.0}})),
                  'wide bin': ('Radmumu', lambda t: t[t.p_min != 1.2].replace({'p_max': {1.2: 1.5}})),
                  'hole': ('Twophoton', lambda t: t[~((t.p_max < 1.6) & (t.cosTheta_min == 0.225))]),
                  'one bin': ('Radmumu', lambda t: t.drop(index=t.index[-1])),
                  'double': ('Radmumu', lambda t: pd.concat([t, t.tail(1)]))}
        for name, (sample, change) in broken.items():
            util._pid_table = lambda path: change(read(path)) if sample in path else read(path)
            try:
                raises(ValueError, 'do not fit together', util.lepton_efficiency_table, 'mu')
            finally:
                util._pid_table = read
        for col, change in (('cosTheta_max', 0.95), ('threshold', 0.8), ('variable', 'muonID'), ('p_min', 0.7)):
            def other(path):
                t = read(path)
                old = {0.6: change} if col == 'p_min' else {0.9563: change, 0.9: change, 'muonIDNN': change}
                return t.replace({col: old}) if 'Radmumu' in path else t
            util._pid_table = other
            try:
                raises(ValueError, 'differ', util.lepton_efficiency_table, 'mu')
            finally:
                util._pid_table = read


def test_weights_with_sysvar():
    """apply_pid_corrections with the real sysvar (skipped without it): every true lepton gets the ratio of the
    two-photon table up to 1.5 GeV (included) in cos(theta) -0.682 to 0.8829, of Bhabha / radiative mu mu elsewhere."""
    if importlib.util.find_spec('sysvar') is None:
        raise unittest.SkipTest('sysvar is not installed')
    rng, n = np.random.default_rng(5), 600
    with repo_tables():
        for ch, run in itertools.product(('e', 'mu'), ('run1', 'run2')):
            pre, code, var = ('ell_BFbrems', 11, 'electronIDNN') if ch == 'e' else ('ell', 13, 'muonIDNN')
            switch, (c0, c1) = 1.5, (-0.682, 0.8829)
            df = pd.DataFrame({'__weight__': np.ones(n)})
            for name, pdg, v in ((pre, code, var), ('K', 321, 'kaonIDNN'), ('pi1', 211, 'pionIDNN'), ('pi2', 211, 'pionIDNN')):
                q = rng.choice([-1, 1], n)
                df[f'{name}_p'] = rng.uniform(0.65, 4.4, n)
                df[f'{name}_cosTheta'] = rng.uniform(-0.86, 0.95, n)
                df[f'{name}_charge'], df[f'{name}_{v}'] = q, 0.95
                df[f'{name}_PDG'] = df[f'{name}_mcPDG'] = -q * pdg if name == pre else q * pdg
            df.loc[:1, f'{pre}_p'], df.loc[:1, f'{pre}_cosTheta'] = [switch, np.nextafter(switch, 9)], 0.1
            df.loc[2:5, f'{pre}_p'] = 1.0                       # the borders in cos(theta); bins are closed on the right
            df.loc[2:5, f'{pre}_cosTheta'] = [c0, np.nextafter(c0, 9), c1, np.nextafter(c1, 9)]
            p, c, q = (df[f'{pre}_{x}'].to_numpy() for x in ('p', 'cosTheta', 'charge'))

            def ratio(sample):
                """the ratio of every track in one table (1 outside its bins), looked up row by row"""
                out, found = np.ones(n), np.zeros(n, dtype=int)
                for t in util.lepton_efficiency_table(ch, run, sample=sample).itertuples():
                    m = ((t.p_min < p) & (p <= t.p_max) & (t.cosTheta_min < c) & (c <= t.cosTheta_max)
                         & (t.charge_min < q) & (q <= t.charge_max))
                    out[m], found[m] = t.data_MC_ratio, found[m] + 1
                assert found.max() == 1
                return out, found == 1
            (low, in_low), (high, in_high) = (ratio(x) for x in util.LEPTON_EFF_SAMPLES[ch])
            assert (in_low == (p <= 3)).all() and in_high.all() and (low != high)[in_low].all()
            two = (p <= switch) & (c > c0) & (c <= c1)
            assert list(two[:6]) == [True, False, False, True, True, False] and ((p <= switch) & ~two).sum() > 10
            for sample, want in zip(('both',) + util.LEPTON_EFF_SAMPLES[ch], (np.where(two, low, high), low, high)):
                got = util.apply_pid_corrections(df.copy(), run=run, channel=ch, n_variations=1, lepton_eff=sample)
                assert np.allclose(got[f'{pre}_Weight'], want, rtol=0, atol=1e-9), (ch, run, sample)


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_') and callable(f):
            try:
                f()
                print('ok', name)
            except unittest.SkipTest as e:
                print('SKIPPED', name, e)
