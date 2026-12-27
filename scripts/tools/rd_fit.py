"""The fit of R(D*) and R(D+) (step B10 f; b10-joint-fit, user 2026-12-26): the pyhf model from the templates of script 7,
the fit and its expected errors. Driver: scripts/15_RD_fit.py; docs/BBBAR_FIT.md, section 7.5.

Two stages with the same model:
  veto   the D* veto region (D_M window) and the D_M sidebands of the SR selection: R(D*); no SR window, R(D+) held at
         0.296 +- 15 %. This is the result shown to the working group before the final fit.
  joint  the SR window too: R(D+) and R(D*) free. SR blind: Asimov data only.

Free factors (pyhf normfactors): mu_Dlnu, mu_Dstlnu (yields of D l nu and D* l nu), mu_RD = R(D+) / 0.296 (joint), mu_RDst =
R(D*) / 0.254, mu_fakeD_e and mu_fakeD_mu (yields of the fake D, mostly from the sidebands). Signal = mu_Dlnu x mu_RD x MC yield; the
D(*) tau nu parts of the backgrounds follow mu_RD and mu_RDst (bbbar_templates.pieces; b10-comb-signal).

Constrained parameters (mean 0, width 1): the BBbar NPs and the flat transfer NP of select_nps, the three of D**lnu + gap
(dss_modifiers) and those of SIZES below. PROVISIONAL (not decided with the user): the widths of SIZES marked so.

Swapping a sample: every component is one entry of the template file ('<term>|<component>|weights|<mode>' and '|weights_sumw2|'), so
a new gap sample only has to replace the arrays of bbbar_templates.GAP; data_from tests other templates as pseudo-data.

Bins: neighboring template bins are merged until each has at least MIN_EVENTS expected events (merge_groups).

MC statistics: one factor per bin, as pyhf's staterror; for a given set of the other parameters its best value has a closed
form (_gamma), so the fit does not vary hundreds of parameters. The likelihood is the same as pyhf's.

Not in the model yet: form factors, shape and p*_D tilt of the fake D, lepton ID and tracking corrections, the momentum dependence of the
slow pi0 efficiency.
"""
import json

import numpy as np

import bbbar_io as bio
import bbbar_templates as btp

R_SM = {'mu_RD': 0.296, 'mu_RDst': 0.254}                       # the rates behind the templates (HFLAV 2023 SM)
RESULT = {'veto': ('mu_RDst',), 'joint': ('mu_RD', 'mu_RDst')}
STAGES = {'veto': (('DstVeto', 'win'), ('SR', 'sb')), 'joint': (('SR', 'win'), ('DstVeto', 'win'), ('SR', 'sb'))}
MIN_EVENTS = 10                                                 # expected events per fit bin
DST = (r'$D^\ast\tau\nu$', r'$D^\ast\ell\nu$')
DSSTAU = r'$D^{\ast\ast}\tau\nu$'
SIZES = {
    'RD_SM': 0.15,           # R(D+) in stage veto: the error used in the BBbar model
    'Dsstaunu_size': 0.30,   # D** tau nu: the error of R(D1), R(D2*) (PROVISIONAL for the sum)
    'fakeL_size': 0.20,      # fake leptons, per channel: PROVISIONAL (the PID fake-rate errors are a to-do)
    'fakeTracks_size': bio.FAKE_TRACKS_WIDTH,                   # as in the tuning (user 2026-12-03), per channel
    'random_pi0': 0.20,      # how often a random slow pi0 puts an event into the D* veto region: PROVISIONAL, wide on purpose
    'slow_pi0_eff': 0.10,    # efficiency of the slow pi0 of a real D*: PROVISIONAL, stage joint only
}
GROUPS = {                                                      # for the list of what the error is made of
    'BBbar model': lambda n: n.startswith('bbbar_') and not n.startswith('bbbar_transfer'),
    'BBbar transfer CR to SR': lambda n: n.startswith('bbbar_transfer'),
    'D**lnu and gap': lambda n: n.startswith('dss_'),
    'D** tau nu': lambda n: n == 'Dsstaunu_size',
    'R(D+) at the SM value': lambda n: n == 'RD_SM',
    'fake leptons, fake tracks, continuum': lambda n: n.startswith(('fakeL', 'fakeTracks', 'qq_')),
    'random slow pi0': lambda n: n == 'random_pi0',
    'slow pi0 efficiency': lambda n: n == 'slow_pi0_eff',
}


# ------------------------------------------------------------------------------------------------
# bins
# ------------------------------------------------------------------------------------------------
def _runs(x, min_events):
    """Lists of consecutive indices of x, each with a sum of at least min_events; what is left at the end joins the last."""
    out, cur = [], []
    for i in range(len(x)):
        cur.append(i)
        if x[cur].sum() >= min_events:
            out.append(cur)
            cur = []
    if cur:
        out = out[:-1] + [out[-1] + cur] if out else [cur]
    return out


def merge_groups(total, min_events=MIN_EVENTS):
    """Index of the fit bin of every template bin (same shape as total, MissM2 x p_D_l): rows of MissM2 are joined until they
    have min_events together, then in every such block the neighboring p_D_l bins."""
    out, k = np.zeros(total.shape, int), 0
    for rows in _runs(total.sum(axis=1), min_events):
        for cols in _runs(total[rows].sum(axis=0), min_events):
            out[np.ix_(rows, cols)] = k
            k += 1
    return out


def merged(arrays, terms, groups):
    """The arrays of the listed terms on the fit bins (yields, sumw2 and variations add up)."""
    out = {}
    for key, a in arrays.items():
        t = key.split('|')[0]
        if t in terms:
            g = groups[t].ravel()
            out[key] = np.bincount(g, np.asarray(a, float).ravel(), g.max() + 1)
    return out


# ------------------------------------------------------------------------------------------------
# the pyhf model
# ------------------------------------------------------------------------------------------------
def _normsys(name, hi, lo=None):
    return dict(name=name, type='normsys', data=dict(hi=hi, lo=2 - hi if lo is None else lo))


def term_names(stage, channels):
    return [bio.term_name(region, kind, ch) for region, kind in STAGES[stage] for ch in channels]


def build_spec(arrays, info, stage, qq_width, weights=None, follow=btp.FOLLOW, min_events=MIN_EVENTS):
    """(channels of a pyhf spec, {term: fit-bin index}) of a stage. info: select_nps' result; qq_width {channel: relative error
    of the continuum yield} (5a at the SR cut); weights, follow: the switches of bbbar_templates."""
    chs = list(dict.fromkeys(d['channel'] for d in info['terms'].values()))
    terms = term_names(stage, chs)
    lost = [t for t in terms if t not in info['terms']]
    if lost:
        raise ValueError(f'the template file has no {", ".join(lost)}: rerun script 7')
    comps = info['components'] + info['other_components']
    total = {t: sum(btp.template(arrays, t, c, weights)[0] for c in comps if f'{t}|{c}|weights|none' in arrays) for t in terms}
    groups = {t: merge_groups(total[t], min_events) for t in terms}
    fit = merged(arrays, terms, groups)
    samples = {t: btp.pyhf_samples(fit, info, t, weights=weights, follow=follow) +
               btp.other_samples(fit, info, t, weights=weights, follow=follow) for t in terms}
    yields = {t: {s['name']: sum(s['data']) for s in samples[t]} for t in terms}
    out = []
    for t in terms:
        ch, region = info['terms'][t]['channel'], info['terms'][t]['region']
        keep = []
        for s in samples[t]:
            if yields[t][s['name']] <= 0:
                continue
            comp, mods = btp.base_component(s['name']), list(s['modifiers'])
            if stage == 'veto':                                 # R(D+) is not measured here
                mods = [_normsys('RD_SM', 1 + SIZES['RD_SM']) if m['name'] == 'mu_RD' else m for m in mods]
            if comp == 'bkg_fakeD':
                mods.append(dict(name=f'mu_fakeD_{ch}', type='normfactor', data=None))
            if comp in ('bkg_fakeL', 'bkg_fakeTracks'):
                n = comp[len('bkg_'):] + '_size'
                mods.append(_normsys(f'{n}_{ch}', 1 + SIZES[n]))
            if comp == 'bkg_continuum':
                mods.append(_normsys(f'qq_{ch}', 1 + qq_width[ch]))
            if comp == DSSTAU:
                mods.append(_normsys('Dsstaunu_size', 1 + SIZES['Dsstaunu_size']))
            if info['terms'][t]['interval'] == 'win':           # events that move between the D* veto region and the SR
                n = 'slow_pi0_eff' if comp in DST else 'random_pi0'
                if region == btp.VETO:
                    size = SIZES[n]
                else:                                           # the same events, relative to the SR yield
                    size = -SIZES[n] * yields[bio.term_name(btp.VETO, 'win', ch)].get(s['name'], 0.0) / yields[t][s['name']]
                if not (n == 'slow_pi0_eff' and stage == 'veto'):       # there it is part of mu_Dstlnu
                    mods.append(_normsys(n, 1 + size))
            keep.append(dict(name=s['name'], data=s['data'], modifiers=mods))
        out.append(dict(name=t, samples=keep))
    return out, groups


def data_from(arrays, info, groups, model, weights=None):
    """Asimov data of `model` from other templates: the expected events of `arrays` (a second template file with the same terms
    and bins, e.g. all MC with the K_L weight of Part C, or a new gap sample) in the fit bins `groups` of build_spec."""
    out = []
    for t in model.order:
        comps = [c for c in info['components'] + info['other_components'] if f'{t}|{c}|weights|none' in arrays]
        h = sum(np.asarray(btp.template(arrays, t, c, weights)[0], float) for c in comps) if comps else None
        if h is None or h.shape != groups[t].shape:
            raise ValueError(f'{t}: the second template file has other terms or bins')
        out.append(np.bincount(groups[t].ravel(), h.ravel(), groups[t].max() + 1))
    return np.concatenate(out)


def workspace(channels, data, stage):
    """The full pyhf workspace (staterror included) with observations data {term: counts}."""
    names = {m['name'] for c in channels for s in c['samples'] for m in s['modifiers'] if m['type'] == 'normfactor'}
    par = [dict(name=n, inits=[1.0], bounds=[[0.0, 10.0]]) for n in sorted(names)]
    return dict(channels=channels, observations=[dict(name=c['name'], data=np.asarray(data[c['name']]).tolist()) for c in channels],
                measurements=[dict(name='RD', config=dict(poi=RESULT[stage][0], parameters=par))], version='1.0.0')


# ------------------------------------------------------------------------------------------------
# the fit
# ------------------------------------------------------------------------------------------------
def _gamma(lam, n, delta):
    """The best MC-statistics factor of every bin for the expectation lam and the data n: the maximum of Poisson(n | g lam) x
    Gauss(g | 1, delta)."""
    b = 1.0 - lam * delta ** 2
    return np.where(delta > 0, 0.5 * (b + np.sqrt(b ** 2 + 4.0 * n * delta ** 2)), 1.0)


class Model:
    """The likelihood of a spec (build_spec) with the MC-statistics factors at their best values."""

    def __init__(self, channels):
        import pyhf
        bare = [dict(c, samples=[dict(s, modifiers=[m for m in s['modifiers'] if m['type'] != 'staterror']) for s in c['samples']])
                for c in channels]
        poi = next(m['name'] for c in bare for s in c['samples'] for m in s['modifiers'] if m['type'] == 'normfactor')
        self.model = pyhf.Model(dict(channels=bare), poi_name=poi)
        self.order = list(self.model.config.channels)
        self.names = [n for n in self.model.config.par_order]
        self.free = np.array([self.model.config.param_set(n).constrained is False for n in self.names])
        self.slices = {c: self.model.config.channel_slices[c] for c in self.order}
        d = {}
        for c in channels:
            var = sum(np.array(m['data']) ** 2 for s in c['samples'] for m in s['modifiers'] if m['type'] == 'staterror')
            tot = sum(np.array(s['data']) for s in c['samples'])
            d[c['name']] = np.divide(np.sqrt(var), tot, out=np.zeros_like(tot), where=tot > 0)
        self.delta = np.concatenate([d[c] for c in self.order])
        self.start = np.where(self.free, 1.0, 0.0)

    def index(self, name):
        return self.names.index(name)

    def expected(self, par):
        return np.clip(np.asarray(self.model.expected_actualdata(np.asarray(par, float))), 1e-9, None)

    def point(self, **values):
        """The start values with some parameters changed."""
        p = self.start.copy()
        for n, v in values.items():
            p[self.index(n)] = v
        return p

    def nll(self, par, data, mc_stat=True):
        """-ln L up to a constant that depends only on the data (0 for a perfect fit without pulls)."""
        lam = self.expected(par)
        g = _gamma(lam, data, self.delta) if mc_stat else np.ones_like(lam)
        mu = np.clip(g * lam, 1e-12, None)
        with np.errstate(divide='ignore', invalid='ignore'):
            v = mu - data + np.where(data > 0, data * np.log(data / mu), 0.0)
            pull = np.where(self.delta > 0, (g - 1) / self.delta, 0.0)
        return float(v.sum() + 0.5 * (pull ** 2).sum() + 0.5 * (np.asarray(par)[~self.free] ** 2).sum())

    def fit(self, data, start=None, mc_stat=True):
        """Minimum of nll with iminuit (MIGRAD): dict of values, errors, covariance (arrays in the order of names). The covariance is
        expected_cov at the minimum: exact for Asimov data, while the numerical second derivatives of HESSE are only good to a few
        percent here."""
        import iminuit
        m = iminuit.Minuit(lambda p: self.nll(p, data, mc_stat), self.start if start is None else start, name=self.names)
        m.errordef = 0.5
        m.errors = np.where(self.free, 0.02, 0.5)
        m.limits = [(0, 10) if f else (-6, 6) for f in self.free]
        m.migrad(ncall=100000)
        value = np.array(m.values)
        cov = self.expected_cov(value, mc_stat=mc_stat)
        return dict(valid=bool(m.valid), nll=float(m.fval), value=value, error=np.sqrt(np.diag(cov)), cov=cov)

    def jacobian(self, par, step=1e-3):
        out = []
        for i in range(len(self.names)):
            up, dn = np.array(par, float), np.array(par, float)
            up[i] += step
            dn[i] -= step
            out.append((self.expected(up) - self.expected(dn)) / (2 * step))
        return np.array(out)

    def expected_cov(self, par=None, fixed=(), mc_stat=True, jac=None):
        """Covariance expected for Asimov data at par (default: the start values), from the Fisher information; the parameters
        in `fixed` are held (rows and columns 0)."""
        par = self.start if par is None else par
        J, lam = self.jacobian(par) if jac is None else jac, self.expected(par)
        F = (J / (lam + (lam * self.delta) ** 2 if mc_stat else lam)) @ J.T + np.diag(np.where(self.free, 0.0, 1.0))
        k = np.array([n not in fixed for n in self.names])
        cov = np.zeros_like(F)
        cov[np.ix_(k, k)] = np.linalg.inv(F[np.ix_(k, k)])
        return cov


def error_budget(model, names):
    """{name: {part: relative error}} of the listed factors for Asimov data at the nominal point. total: everything; data
    statistics: all constrained parameters and the MC factors held, the free yields not; every other part: what the total
    loses in quadrature when the part is held (the parts are correlated, so they do not add up exactly)."""
    J, out = model.jacobian(model.start), {}
    err = lambda **kw: np.sqrt(np.diag(model.expected_cov(jac=J, **kw)))
    nps = [n for n, f in zip(model.names, model.free) if not f]
    total = err()
    parts = {'data statistics': err(fixed=nps, mc_stat=False)}
    lost = lambda e: np.sqrt(np.clip(total ** 2 - e ** 2, 0.0, None))
    parts['MC statistics'] = lost(err(mc_stat=False))
    for g, member in GROUPS.items():
        held = [n for n in nps if member(n)]
        if held:
            parts[g] = lost(err(fixed=held))
    left = [n for n in nps if not any(member(n) for member in GROUPS.values())]
    if left:
        raise ValueError(f'parameters without a group: {left}')
    for n in names:
        i = model.index(n)
        out[n] = dict(total=float(total[i]), **{k: float(v[i]) for k, v in parts.items()})
    return out


def read_inputs(base, priors_path):
    """(arrays, info with the NPs of the SR fit, {channel: relative error of the continuum}) from script 7's files (base: path
    without extension) and the continuum priors of 5a."""
    import pandas as pd
    arrays, info = btp.read_templates(base)
    info = btp.select_nps(info, pd.read_csv(base + '_summary.csv'))
    entries = json.load(open(priors_path))['entries']
    chs = dict.fromkeys(d['channel'] for d in info['terms'].values())
    return arrays, info, {ch: float(entries[f'SR|{ch}']['n']) for ch in chs}
