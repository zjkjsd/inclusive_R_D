"""Tests of Recon_scripts/3_Reconstruction_gapMC.py and Recon_scripts/gap_samples.json, without basf2.

The steering script runs with stand-ins for the basf2 modules that record every call. Checked:
* the recorded reconstruction is the one of the three versions of 2_Reconstruction.py that the option --setup stands for
  (read from git; skipped without the history), up to the additions marked "gap MC";
* the truth variables point to the right particles: their basf2 expressions are evaluated on toy decay trees;
* the sample list has the 20 samples of the note, and its numbers reproduce the note's luminosities.
What only basf2 can tell (that the release accepts the script) is step 2 of docs/GAP_MC.md.

Run: python3 scripts/tests/test_gap_recon.py   (seconds)
"""
import json
import math
import os
import re
import subprocess
import sys
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
SCRIPT = os.path.join(ROOT, 'Recon_scripts', '3_Reconstruction_gapMC.py')
SAMPLES = os.path.join(ROOT, 'Recon_scripts', 'gap_samples.json')
COMMITS = {'apr2026': '242d67c', 'aug2026': 'dd56577', 'sep2026': '2fdba34'}


class Recorder:
    """Module stand-in: every function call is written to `calls` as (module.function, args, kwargs)."""

    def __init__(self, name, calls):
        self._name, self._calls = name, calls

    def __getattr__(self, attr):
        if attr.startswith('__'):
            raise AttributeError(attr)

        def call(*args, **kwargs):
            self._calls.append((f'{self._name}.{attr}', args, {k: v for k, v in kwargs.items() if k != 'path'}))
        return call


def run_steering(source, argv=()):
    """Execute a steering script with the stand-ins; returns the recorded calls."""
    calls = []
    b2 = Recorder('b2', calls)
    b2.Path = lambda: 'path'
    b2.B2INFO = lambda *a: None
    b2.conditions = Recorder('conditions', calls)
    ma, vx, photons, pi0s = (Recorder(n, calls) for n in ('ma', 'vx', 'stdPhotons', 'stdPi0s'))
    ma.getAnalysisGlobaltag = lambda: 'GT'
    vm = Recorder('vm', calls)
    collections = types.SimpleNamespace(**{c: [f'<{c}>'] for c in ('kinematics', 'mc_kinematics', 'deltae_mbc', 'inv_mass',
                                                                  'dalitz_3body', 'momentum_uncertainty')})
    utils = types.SimpleNamespace(
        create_aliases=lambda variables, wrapper, prefix: [f'{prefix}_{v}' for v in variables],
        create_aliases_for_selected=lambda list_of_variables, decay_string, prefix:
            [f'{p}_{v}' for p in prefix for v in list_of_variables])
    package = types.ModuleType('variables')
    package.variables, package.collections, package.utils = vm, collections, utils
    fake = {'basf2': b2, 'modularAnalysis': ma, 'variables': package, 'variables.collections': collections,
            'variables.utils': utils, 'vertex': vx, 'stdPhotons': photons, 'stdPi0s': pi0s}
    saved = {k: sys.modules.get(k) for k in fake}
    argv_saved, stdout = sys.argv, sys.stdout
    try:
        sys.modules.update(fake)
        sys.argv = ['steering.py', *argv]
        with open(os.devnull, 'w') as sys.stdout:
            exec(compile(source, 'steering.py', 'exec'), {'__name__': '__main__', '__doc__': None})
    finally:
        sys.argv, sys.stdout = argv_saved, stdout
        for k, v in saved.items():
            if v is None:
                del sys.modules[k]
            else:
                sys.modules[k] = v
    return calls


def aliases(calls):
    return {a[0]: a[1] for name, a, _ in calls if name == 'vm.addAlias'}


def trees(calls):
    return {k['treename']: list(a[1]) for name, a, k in calls if name == 'ma.variablesToNtuple'}


def squeeze(x):
    """Same call up to white space inside the cut strings."""
    return re.sub(r'\s+', ' ', repr(x).replace('\\n', ' '))


def gap_calls(argv=()):
    with open(SCRIPT) as f:
        return run_steering(f.read(), argv)


class Particle:
    """Generated particle of a toy decay tree."""
    count = 0

    def __init__(self, pdg, *daughters, m=0.):
        Particle.count += 1
        self.index, self.pdg, self.daughters, self.m = Particle.count, pdg, daughters, m
        self.p4 = tuple(100. * self.index + i for i in range(4))


SIMPLE = {'PDG': lambda p: p.pdg, 'nMCDaughters': lambda p: len(p.daughters), 'genParticleID': lambda p: p.index,
          'M': lambda p: p.m, 'mcE': lambda p: p.p4[0], 'mcPX': lambda p: p.p4[1], 'mcPY': lambda p: p.p4[2],
          'mcPZ': lambda p: p.p4[3]}


def evaluate(expression, particle, upsilon):
    """The few basf2 variables of the truth block (meaning as in MetaVariables.cc of light-2505-deimos)."""
    expression = expression.strip()
    if expression in SIMPLE:
        return float(SIMPLE[expression](particle))
    name, _, rest = expression.partition('(')
    assert rest.endswith(')'), expression
    arguments, depth, start = [], 0, 0
    for i, c in enumerate(rest[:-1]):
        depth += (c == '(') - (c == ')')
        if c == ',' and depth == 0:
            arguments.append(rest[start:i])
            start = i + 1
    arguments.append(rest[start:-1])
    if name == 'genUpsilon4S':
        return evaluate(arguments[0], upsilon, upsilon)
    if name == 'mcDaughter':
        i = int(arguments[0])
        return evaluate(arguments[1], particle.daughters[i], upsilon) if i < len(particle.daughters) else math.nan
    if name == 'ifNANgiveX':
        value = evaluate(arguments[0], particle, upsilon)
        return float(arguments[1]) if math.isnan(value) else value
    raise AssertionError(f'unknown variable {name}')


def test_same_reconstruction_as_the_ntuples():
    """Each setup gives the calls of its version of 2_Reconstruction.py; only aliases, tree variables and the event
    counter are added."""
    for setup, commit in COMMITS.items():
        old = subprocess.run(['git', '-C', ROOT, 'show', f'{commit}:Recon_scripts/2_Reconstruction.py'],
                             capture_output=True, text=True)
        if old.returncode:
            raise unittest.SkipTest(f'commit {commit} not in this clone')
        ref, new = run_steering(old.stdout), gap_calls(['--setup', setup])

        def steps(calls):
            return [squeeze(c) for c in calls if c[0] not in ('vm.addAlias', 'ma.variablesToNtuple', 'ma.inputMdstList',
                                                              'ma.variablesToHistogram')]
        assert steps(new) == steps(ref), setup
        a_ref, a_new = aliases(ref), aliases(new)
        assert all(a_new[k] == v for k, v in a_ref.items()), setup
        t_ref, t_new = trees(ref), trees(new)
        assert list(t_new) == list(t_ref) == ['B0_e', 'B0_mu', 'B0_wc_e', 'B0_wc_mu']
        for tree, variables in t_ref.items():
            assert not set(variables) - set(t_new[tree]), (setup, tree)


def test_event_counter_comes_first():
    """The counter is filled before the first cut, and written to the ntuple file."""
    calls = gap_calls()
    names = [c[0] for c in calls if c[0].startswith('ma.')]
    assert names[:2] == ['ma.inputMdstList', 'ma.variablesToHistogram']
    files = {c[2]['filename'] for c in calls if c[0] in ('ma.variablesToHistogram', 'ma.variablesToNtuple')}
    assert files == {'gap_MC.root'}


def test_truth_variables_in_every_tree():
    calls = gap_calls()
    known = aliases(calls)
    for tree, variables in trees(calls).items():
        assert len(variables) - len(set(variables)) <= 7, tree      # pid_vars of the muon repeat, as in the ntuples
        for v in ('nMC_K_L', 'B0_mcXc_M', 'D_511_PDG', 'ell_521_nDaughters', 'D_511_9_daughterPDG', 'ell_ancestorB_index',
                  'mcB1_0_M', 'mcB2_1_3_pz'):
            assert v in variables, (tree, v)
        for v in variables:
            assert not v.startswith('mcB') or v in known, v
    data = trees(gap_calls(['--data_type', 'Data']))
    assert not any(v.startswith('mcB') for v in data['B0_e'])


def test_truth_chain_on_toy_decays():
    """B0 -> D1'- (-> D*- (-> D- pi0) eta) e+ nu and anti-B0 -> D*+ tau- anti-nu gamma, tau- -> mu- anti-nu nu."""
    dst = Particle(-413, Particle(-411), Particle(111))
    xc = Particle(-20413, dst, Particle(221), m=2.61)
    b1 = Particle(511, xc, Particle(-11), Particle(12))
    tau = Particle(15, Particle(13), Particle(-14), Particle(16))
    b2 = Particle(-511, Particle(413, Particle(421), Particle(211), m=2.01), tau, Particle(-16), Particle(22))
    upsilon = Particle(300553, b1, b2)
    calls = gap_calls()
    known = aliases(calls)
    value = {k: evaluate(v, None, upsilon) for k, v in known.items() if k.startswith('mcB')}
    codes = {'mcB1_PDG': 511, 'mcB1_nDau': 3, 'mcB1_index': b1.index, 'mcB1_0_PDG': -20413, 'mcB1_0_nDau': 2,
             'mcB1_0_M': 2.61, 'mcB1_1_PDG': -11, 'mcB1_1_nDau': 0, 'mcB1_2_PDG': 12, 'mcB1_3_PDG': -1, 'mcB1_0_0_PDG': -413,
             'mcB1_0_1_PDG': 221, 'mcB1_0_2_PDG': -1, 'mcB1_0_0_nDau': 2, 'mcB1_0_0_0_PDG': -411, 'mcB1_0_0_1_PDG': 111,
             'mcB1_1_0_PDG': -1, 'mcB2_PDG': -511, 'mcB2_nDau': 4, 'mcB2_0_M': 2.01, 'mcB2_1_PDG': 15, 'mcB2_1_nDau': 3,
             'mcB2_3_PDG': 22, 'mcB2_4_PDG': -1, 'mcB2_1_0_PDG': 13, 'mcB2_1_1_PDG': -14, 'mcB2_1_2_PDG': 16,
             'mcB2_1_3_PDG': -1}
    for k, v in codes.items():
        assert value[k] == v, (k, value[k], v)
    for name, p in (('mcB1', b1), ('mcB1_0', xc), ('mcB1_0_0', dst), ('mcB1_0_0_1', dst.daughters[1]), ('mcB2_1', tau),
                    ('mcB2_1_2', tau.daughters[2]), ('mcB2_3', b2.daughters[3])):
        assert tuple(value[f'{name}_{c}'] for c in ('E', 'px', 'py', 'pz')) == p.p4, name
    assert math.isnan(value['mcB1_1_0_E']) and math.isnan(value['mcB1_3_px'])
    # no Upsilon(4S) daughters at all (continuum MC): codes -1, no crash
    empty = Particle(300553)
    assert evaluate(known['mcB1_0_PDG'], None, empty) == -1


def test_sample_list():
    """20 samples; for the semileptonic ones N / (2 N_lep f_xx f BF sigma) gives the luminosities printed in the note."""
    with open(SAMPLES) as f:
        table = json.load(f)
    samples = table['samples']
    assert len(samples) == 20 and len({s['event_type'] for s in samples}) == 20
    sigma = table['constants']['sigma_BB_nb'] * 1e6                               # 1/fb
    f_xx = {'B0': table['constants']['f00_MC'], 'B+': table['constants']['fpm_MC']}
    for s in samples:
        code = str(s['event_type'])
        assert s['B'] == {'11': 'B0', '12': 'B+'}[code[:2]] and s['lepton'] == {'7': 'e,mu', '3': 'tau'}[code[4]], code
        assert s['n_leptons'] == {'e,mu': 2, 'tau': 1}[s['lepton']]
        assert (s['collection'] is None) == (s['lepton'] == 'tau'), code
        if s['collection']:
            assert code in s['collection']
        assert s['gives_Dplus'] == (not (s['B'] == 'B+' and 'eta' in s['decay'])), code
        if s['lepton'] == 'e,mu':
            lumi = table['MC15rd']['n_generated_SL'] / (2 * s['n_leptons'] * f_xx[s['B']] * s['f'] * s['BF_percent'] / 100 * sigma)
            assert abs(lumi / s['note_luminosity_fb'] - 1) < 2e-3, (code, lumi)


if __name__ == '__main__':
    for name, func in list(globals().items()):
        if name.startswith('test_'):
            try:
                func()
                print(f'{name}: ok')
            except unittest.SkipTest as reason:
                print(f'{name}: skipped ({reason})')
