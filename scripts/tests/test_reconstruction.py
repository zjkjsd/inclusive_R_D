"""Tests of Recon_scripts/3_Reconstruction_2611.py and Recon_scripts/gap_samples.json, without basf2.

The steering script runs with stand-ins for the basf2 modules that record every call. Checked:
* data and MC get the same selection, and trees that differ only in the event-level truth;
* the trees have every variable that the analysis reads (utilities.all_relevant_variables);
* the order of the steps that depend on each other, and what the settings at the top of the script change;
* the job stops if the option --data_type does not agree with the input file;
* the truth variables point to the right particles: their basf2 expressions are evaluated on toy decay trees;
* the gap mode sample list has the 20 samples of the note, and its numbers reproduce the note's luminosities.
What only basf2 can tell (that the release accepts the script) is the local test in docs/details/NEXT_REPROCESSING.md.

Run: python3 scripts/tests/test_reconstruction.py   (seconds)
"""
import json
import math
import os
import re
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
SCRIPT = os.path.join(ROOT, 'Recon_scripts', '3_Reconstruction_2611.py')
SAMPLES = os.path.join(ROOT, 'Recon_scripts', 'gap_samples.json')
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'tools'))
TREES = ['B0_e', 'B0_mu', 'B0_wc_e', 'B0_wc_mu']
# variables/collections.py of light-2611-makemake, the ones used
COLLECTIONS = {'kinematics': ['px', 'py', 'pz', 'pt', 'p', 'E'],
               'mc_kinematics': ['mcE', 'mcP', 'mcPT', 'mcPX', 'mcPY', 'mcPZ', 'mcPhi'],
               'deltae_mbc': ['Mbc', 'deltaE'], 'inv_mass': ['M', 'ErrM', 'SigM', 'InvM'],
               'dalitz_3body': ['daughterInvM(0, 1)', 'daughterInvM(0, 2)', 'daughterInvM(1, 2)'],
               'momentum_uncertainty': ['E_uncertainty', 'pxErr', 'pyErr', 'pzErr']}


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
    b2.Module = object
    b2.Path = lambda: types.SimpleNamespace(add_module=lambda module: calls.append(('path.add_module', (module,), {})))
    b2.B2INFO = lambda *a: None
    b2.conditions = Recorder('conditions', calls)
    ma, vx, photons, pi0s, v0s = (Recorder(n, calls) for n in ('ma', 'vx', 'stdPhotons', 'stdPi0s', 'stdV0s'))
    ma.getAnalysisGlobaltag = lambda: 'GT'
    vm = Recorder('vm', calls)
    collections = types.SimpleNamespace(**COLLECTIONS)
    utils = types.SimpleNamespace(
        create_aliases=lambda variables, wrapper, prefix: [f'{prefix}_{v}' for v in variables],
        create_aliases_for_selected=lambda list_of_variables, decay_string, prefix:
            [f'{p}_{v}' for p in prefix for v in list_of_variables])
    package = types.ModuleType('variables')
    package.variables, package.collections, package.utils = vm, collections, utils
    fake = {'basf2': b2, 'modularAnalysis': ma, 'variables': package, 'variables.collections': collections,
            'variables.utils': utils, 'vertex': vx, 'stdPhotons': photons, 'stdPi0s': pi0s, 'stdV0s': v0s}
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
    """Tree -> its branches (names as basf2 writes them)."""
    return {k['treename']: [re.sub(r'\W+', '_', v).strip('_') for v in a[1]] for name, a, k in calls
            if name == 'ma.variablesToNtuple'}


def squeeze(x):
    """Same call up to white space inside the cut strings."""
    return re.sub(r'\s+', ' ', repr(x).replace('\\n', ' '))


def recon_calls(*argv, **settings):
    """Calls of 3_Reconstruction_2611.py; settings replace the constants at the top of the script. The second ROE mask,
    the kaon trees and the decay text are off unless asked for, so that data and MC have the same steps."""
    settings.setdefault('PHOTON_EFF_TABLE', '')
    settings.setdefault('KL_DETAILS', False)
    settings.setdefault('KSHORT_TREE', False)
    settings.setdefault('MC_DECAY_TEXT', False)
    with open(SCRIPT) as f:
        source = f.read()
    for name, value in settings.items():
        source, n = re.subn(rf'^{name} = .*$', lambda _: f'{name} = {value!r}', source, flags=re.M)
        assert n == 1, name
    return run_steering(source, argv)


def steps(calls):
    """The reconstruction: everything but the names of variables, the trees and the truth."""
    return [squeeze(c) for c in calls if c[0] not in ('vm.addAlias', 'ma.variablesToNtuple', 'ma.matchMCTruth', 'path.add_module',
                                                      'ma.fillParticleListFromMC', 'ma.variablesToEventExtraInfo')]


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


def is_event_truth(variable):
    return variable.startswith(('mcB1', 'mcB2', 'nMC_K_L', 'DstVeto', 'pi0'))


def test_data_and_mc():
    """Same selection for data and MC; the trees differ only in the event-level truth; the photon energy bias correction is
    applied to data only."""
    mc, data = recon_calls(), recon_calls('--data_type', 'Data')
    differ = [(a, b) for a, b in zip(steps(mc), steps(data), strict=True) if a != b]
    assert len(differ) == 1 and 'stdPhotons.stdPhotons' in differ[0][0]
    t_mc, t_data = trees(mc), trees(data)
    assert list(t_mc) == list(t_data) == TREES
    for tree in TREES:
        assert not set(t_data[tree]) - set(t_mc[tree]), tree
        extra = set(t_mc[tree]) - set(t_data[tree])
        assert len(extra) == 182 + 2 + 10 and all(is_event_truth(v) for v in extra), (tree, len(extra))
        assert len(t_mc[tree]) - len(set(t_mc[tree])) <= 2, tree            # p and mcPDG of the muon, as before
        assert {'isMC', 'nTightLep', 'DstVeto_massDiff_0', 'DstVetoSB_massDiff_0', 'DstVeto_D_p', 'DstVetoSB_D_p',
                'D_ownDstVeto_massDiff_0', 'L1Trigger', 'HighLevelTrigger', 'nECLOutOfTimeCrystals', 'nExtraCDCHits',
                'nExtraCDCHitsPostCleaning', 'timeSinceLastInjectionSignalMicroSeconds', 'injectionInHER'} <= set(t_data[tree]), tree
    assert not [c for c in data if c[0] == 'ma.fillParticleListFromMC']
    for argv, table in (((), ''), (('--data_type', 'Data'), 'TABLE')):
        photons = [c[2] for c in recon_calls(*argv, PHOTON_BIAS_TABLE='TABLE') if c[0] == 'stdPhotons.stdPhotons']
        assert [p['biasCorrectionTable'] for p in photons] == [table]


def test_the_analysis_finds_its_variables():
    """Every branch of utilities.all_relevant_variables is written, up to the ones computed after the reconstruction."""
    import utilities as util
    later = {'__weight__', '__experiment__', '__run__', '__event__', '__production__', 'experiment', 'run', 'event', 'production',
             'mode', 'p_D_l', 'B_D_ReChi2', 'B0_D_ReChi2', 'sig_prob', 'fakeD_prob', 'fakeB_prob', 'continuum_prob',
             'combinatorial_prob'}
    for tree, branches in trees(recon_calls()).items():
        missing = set(util.all_relevant_variables) - set(branches) - later
        # the lepton track is ell in the muon trees and ell_BFbrems (before the brems correction) in the electron trees
        if tree.endswith('mu'):
            track = 'ell'
            assert all(v.startswith('ell_BFbrems_') for v in missing), (tree, missing)
        else:
            track = 'ell_BFbrems'
            assert missing == {'ell_cosTheta', 'ell_theta', 'ell_charge', 'ell_PDG'}, (tree, missing)
        for v in ('p', 'cosTheta', 'theta', 'phi', 'charge', 'PDG', 'mcPDG', 'electronIDNN', 'muonIDNN', 'total_up_momScale'):
            assert f'{track}_{v}' in branches, (tree, v)
        for v in ('B0_mcXc_M', 'D_511_PDG', 'ell_521_nDaughters', 'D_511_9_daughterPDG', 'ell_ancestorB_index', 'mcB1_0_M',
                  'mcB2_1_3_pz', 'mcB2_4_E', 'nMC_K_L'):
            assert v in branches, (tree, v)


def test_order_of_the_steps():
    """Counter before the first cut; track and photon corrections before the brems correction and everything built from them."""
    calls = recon_calls()
    names = [c[0] for c in calls if c[0].split('.')[0] in ('ma', 'stdPhotons', 'stdPi0s')]
    assert names[:2] == ['ma.inputMdstList', 'ma.variablesToHistogram']
    order = [names.index(n) for n in ('ma.scaleTrackMomenta', 'ma.correctTrackEnergy', 'stdPhotons.stdPhotons', 'ma.correctBrems',
                                      'ma.applyEventCuts', 'ma.buildEventKinematics', 'stdPi0s.stdPi0s', 'ma.buildRestOfEvent')]
    assert order == sorted(order)
    lists = [(c[0], str(c[1]) + str(c[2])) for c in calls]
    cut = next(i for i, c in enumerate(lists) if c[0] == 'ma.applyCuts' and 'e+:goode' in c[1])
    assert [c[0] for c in lists].index('ma.correctBrems') < cut and 'p > 0.3' in lists[cut][1]
    scaled = next(c[2]['inputListNames'] for c in calls if c[0] == 'ma.scaleTrackMomenta')
    assert 'e+:uncorrected' in scaled and 'e+:goode' not in scaled
    files = {c[2]['filename'] for c in calls if c[0] in ('ma.variablesToHistogram', 'ma.variablesToNtuple')}
    assert len(files) == 1


def test_dstar_veto_pairs():
    """The best pair of each D is written to the D (worst pair first, overwritten by better ones) before only the best pair of the
    event is kept, and before the B is built; the seed is set before the path."""
    calls = recon_calls('--data_type', 'Data')
    assert calls.index(('b2.set_random_seed', ('inclusive_R_D',), {})) < [c[0] for c in calls].index('ma.inputMdstList')
    built = next(i for i, c in enumerate(calls) if c[0] == 'ma.reconstructDecay' and c[1][0].startswith('B0:De'))
    for sb, D in (('', 'D+:good'), ('SB', 'D+:sideband')):
        mine = [(i, c) for i, c in enumerate(calls) if c[1] and c[1][0] == f'D*+:veto{sb}']
        assert [c[0] for _, c in mine] == ['ma.rankByHighest', 'ma.variablesToDaughterExtraInfo', 'ma.rankByLowest',
                                           'ma.variablesToEventExtraInfo']
        assert mine[0][1][1][1] == mine[2][1][1][1] == 'dis_massDiff_0' and mine[2][1][2] == {'numBest': 1}
        assert 'numBest' not in mine[0][1][2]                                     # all pairs are still there
        assert mine[1][1][1][1:] == (f'D*+:veto{sb} -> ^{D} pi0:slow', {'massDiff_0': 'ownDst_massDiff_0'}) and mine[1][1][2] == {'option': 2}
        assert mine[-1][0] < built
        for data_type, n in (('Data', 4), ('MC', 5)):                             # photons of the pi0 of the best pair, truth in MC only
            saved = next(c[1][1] for c in recon_calls('--data_type', data_type) if c[0] == 'ma.variablesToEventExtraInfo'
                         and c[1][0] == f'D*+:veto{sb}')
            assert saved['daughter(1,InvM)'] == f'pi0{sb}_InvM' and saved['daughter(1,daughter(1,E))'] == f'pi0{sb}_gamma2_E'
            assert sum('_gamma' in v for v in saved.values()) == 2 * n and len(set(saved.values())) == len(saved)
            for tree in TREES:
                assert set(saved.values()) <= set(trees(recon_calls('--data_type', data_type))[tree])


def test_settings():
    """What the settings at the top change: only the cuts they stand for."""
    base = recon_calls()

    def changed(**settings):
        new = recon_calls(**settings)
        a, b = steps(base), steps(new)
        assert len(a) == len(b)
        return [y for x, y in zip(a, b) if x != y]
    lepton = changed(LEPTON_PID_CUT=0.9)
    assert len(lepton) == 2 and 'electronIDNN>0.9' in lepton[0] and 'muonIDNN>0.9' in lepton[1]
    masks = changed(ROE_GAMMA_E=(0.06, 0.07, 0.08))
    assert len(masks) == 4 and all('clusterReg==1 and clusterE>0.06' in m and 'clusterReg==3 and clusterE>0.08' in m
                                   and 'clusterReg!=1 and clusterReg!=3 and clusterE>0.07' in m for m in masks)
    low = changed(ROE_GAMMA_E=(0.05, 0.03, 0.06))                                 # the first mask must let them through
    assert len(low) == 8 and sum("'0.03< clusterE < 5.5'" in m for m in low) == 4
    assert trees(recon_calls(DATA_TYPE='Data')) == trees(recon_calls('--data_type', 'Data')) != trees(base)
    with open(SCRIPT) as f:                                                       # switched on by the result of step C1
        assert re.search(r'^KL_DETAILS = True$', f.read(), flags=re.M)
    kl = recon_calls(KL_DETAILS=True)
    assert list(trees(kl)) == TREES + ['MC_KL']
    assert [c[0] for c in kl if c[0] != 'vm.addAlias'][-3:] == ['ma.applyEventCuts', 'ma.variablesToNtuple', 'b2.process']
    assert set(trees(kl)['B0_e']) - set(trees(base)['B0_e']) == {'nKLcl_ROE', 'E_KLcl_ROE'}
    assert trees(recon_calls('--data_type', 'Data', KL_DETAILS=True)) == trees(recon_calls('--data_type', 'Data'))
    with open(SCRIPT) as f:                                                       # switched on by the size test
        assert re.search(r'^MC_DECAY_TEXT = True$', f.read(), flags=re.M)
    text = recon_calls(MC_DECAY_TEXT=True)                                        # one more call, before the trees; not in data
    names = [c[0] for c in text]
    assert names.count('ma.printMCParticles') == 1 and len(text) == len(base) + 1 and trees(text) == trees(base)
    assert names.index('ma.printMCParticles') < names.index('ma.variablesToNtuple')
    levels = [c[2]['maxLevel'] for c in recon_calls(MC_DECAY_TEXT=True, KSHORT_TREE=True, KL_DETAILS=True) if c[0] == 'ma.printMCParticles']
    assert levels == [-1, 1]                                                      # full text for the four trees only
    assert 'ma.printMCParticles' not in [c[0] for c in base + recon_calls('--data_type', 'Data', MC_DECAY_TEXT=True)]


def test_kshort_tree():
    """K_S candidates in data and MC, after everything else; the four candidate trees stay the same and have the track indices."""
    with open(SCRIPT) as f:
        assert re.search(r'^KSHORT_TREE = True$', f.read(), flags=re.M)
    truth = {'KS_isSignal', 'KS_index', 'KS_motherPDG', 'KS_GMPDG', 'KS_levelDplus', 'KS_levelD0', 'KS_levelDs', 'KS_ancestorB_index'}
    columns = {}
    for argv in ((), ('--data_type', 'Data')):
        off, on = recon_calls(*argv), recon_calls(*argv, KSHORT_TREE=True)
        t = trees(on)
        columns[argv] = set(t['KS'])
        assert list(t) == TREES + ['KS'] and {k: t[k] for k in TREES} == trees(off)
        modules = [c for c in on if c[0] != 'vm.addAlias']
        last = max(i for i, c in enumerate(modules) if c[0] == 'ma.variablesToNtuple' and c[2]['treename'] in TREES)
        first = next(i for i, c in enumerate(modules) if c[0] == 'stdV0s.stdKshorts')
        assert modules[last + 1][0] == 'ma.applyEventCuts' and first == last + 2     # nothing before the last candidate tree changes
        assert set(t['KS']) <= set(aliases(on)), set(t['KS']) - set(aliases(on))
        for tree in TREES:
            ell = 'ell' if tree.endswith('mu') else 'ell_BFbrems'
            assert {f'{x}_mdstIndex' for x in ('K', 'pi1', 'pi2', ell)} <= set(t[tree]), tree
    assert {'KS_pi1_p', 'KS_pi2_p'} <= columns[('--data_type', 'Data')]
    assert columns[()] - columns[('--data_type', 'Data')] == truth and columns[('--data_type', 'Data')] < columns[()]
    cut = [c for c in recon_calls(KSHORT_TREE=True, KSHORT_CUT='CUT') if c[0] == 'ma.applyCuts' and c[1][0] == 'K_S0:merged']
    assert [c[1][1] for c in cut] == ['CUT']
    assert list(trees(recon_calls(KSHORT_TREE=True, KL_DETAILS=True))) == TREES + ['KS', 'MC_KL']


def test_photon_efficiency_mask():
    """The second ROE mask: in MC only, and my_mask and everything built from it stay the same."""
    off, on = recon_calls(), recon_calls(PHOTON_EFF_TABLE='TABLE')
    data = recon_calls('--data_type', 'Data', PHOTON_EFF_TABLE='TABLE')
    assert steps(data) == steps(recon_calls('--data_type', 'Data')) and trees(data) == trees(recon_calls('--data_type', 'Data'))
    for tree in TREES:
        assert set(trees(off)[tree]) <= set(trees(on)[tree]), tree
        extra = set(trees(on)[tree]) - set(trees(off)[tree])
        assert len(extra) == 27 and all(v.startswith('B0_') and v.endswith('_eff_mask') for v in extra), (tree, extra)
        assert not [v for v in trees(data)[tree] if 'eff_mask' in v]
    known = aliases(on)
    for name in ('KSFWV3', 'R2', 'cosTBTO', 'roeMbc', 'CMS_roeE'):            # same quantity, other mask
        nominal = known.get(f'B0_{name}') or known.get(name) or f'{name}(my_mask)'
        if name != 'CMS_roeE':
            assert known[f'B0_{name}_eff_mask'] == nominal.replace('my_mask', 'eff_mask'), name
    assert all('_mask)' in v for v in known.values() if v.startswith('KSFWVariables('))
    for step, count in (('ma.updateROEMask', 4), ('ma.buildContinuumSuppression', 4)):
        a, b = ([squeeze(c) for c in calls if c[0] == step] for calls in (off, on))
        assert len(a) == count and len(b) == 2 * count and [c for c in b if 'eff_mask' not in c] == a, step
    names = [c[0] for c in on]
    assert names.index('stdPhotons.stdPhotons') < names.index('ma.addPhotonEfficiencyRatioVariables') < names.index('ma.buildRestOfEvent')


def test_wrong_data_type_stops():
    """The job stops in initialize() if --data_type does not agree with the file, and only then."""
    for data_type in ('MC', 'Data'):
        for file_is_mc in (True, False):
            calls = recon_calls('--data_type', data_type)
            names = [c[0] for c in calls]
            position = names.index('path.add_module')
            assert names.count('path.add_module') == 1 and position == names.index('ma.inputMdstList') + 1
            environment = types.SimpleNamespace(isMC=lambda: file_is_mc)
            belle2 = types.SimpleNamespace(Environment=types.SimpleNamespace(Instance=lambda: environment))
            saved = sys.modules.get('ROOT')
            sys.modules['ROOT'] = types.SimpleNamespace(Belle2=belle2)
            try:
                calls[position][1][0].initialize()
            finally:
                sys.modules.pop('ROOT')
                if saved is not None:
                    sys.modules['ROOT'] = saved
            assert ([c[0] for c in calls][-1] == 'b2.B2FATAL') == ((data_type == 'MC') != file_is_mc)


def test_truth_chain_on_toy_decays():
    """B0 -> D1'- (-> D*- (-> D- pi0) eta) e+ nu and anti-B0 -> D*+ tau- anti-nu gamma, tau- -> mu- anti-nu nu."""
    dst = Particle(-413, Particle(-411), Particle(111))
    xc = Particle(-20413, dst, Particle(221), m=2.61)
    b1 = Particle(511, xc, Particle(-11), Particle(12))
    tau = Particle(15, Particle(13), Particle(-14), Particle(16))
    b2 = Particle(-511, Particle(413, Particle(421), Particle(211), m=2.01), tau, Particle(-16), Particle(22))
    upsilon = Particle(300553, b1, b2)
    known = aliases(recon_calls())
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
    # three-body D* pi l nu: the lepton is daughter 2, the neutrino 3
    b3 = Particle(521, Particle(-413), Particle(211), Particle(-13), Particle(14))
    four = Particle(300553, b3, Particle(-521))
    assert [evaluate(known[f'mcB1_{i}_PDG'], None, four) for i in range(5)] == [-413, 211, -13, 14, -1]
    assert evaluate(known['mcB1_3_E'], None, four) == b3.daughters[3].p4[0]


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
            func()
            print(f'{name}: ok')
