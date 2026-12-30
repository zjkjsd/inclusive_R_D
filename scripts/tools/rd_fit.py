"""The fit of R(D*) and R(D+) (step B10 f; b10-joint-fit, user 2026-12-26): the pyhf model from the templates of script 7,
the fit and its expected errors. Driver: scripts/15_RD_fit.py; docs/details/BBBAR_FIT.md, section 7.5.

Three stages with the same model:
  veto   the D* veto region (D_M window) and the D_M sidebands of the SR selection: R(D*); no SR window, R(D+) held at
         0.296 +- 15 %. This is the result shown to the working group before the final fit.
  full   cross-check (b10-nosplit, user 2026-12-30): the SR and the D* veto region added up to one window (no cut on deltaM, so the slow pi0
         plays no role) and the sidebands: R(D+); R(D*) constrained to the world average (RDST_WA). SR blind: Asimov data only.
  joint  the main result: the SR window too, R(D+) and R(D*) free. SR blind: Asimov data only.

Free factors (pyhf normfactors): mu_Dlnu, mu_Dstlnu (yields of D l nu and D* l nu), mu_RD = R(D+) / 0.296 (full, joint), mu_RDst =
R(D*) / 0.254 (veto, joint). Signal = mu_Dlnu x mu_RD x MC yield; the D(*) tau nu parts of the backgrounds follow mu_RD and mu_RDst
(bbbar_templates.pieces; b10-comb-signal).

Fake D (b10-fakeD-shape, user 2026-12-27): one free factor per bin and channel (pyhf shapefactor shape_fakeD_<ch>), the same in the D_M
windows and in the sidebands. The sideband data so give its yield and shape; the MC gives only the ratio window / sidebands in every
bin, and the part of the fake D that follows R(D+) and R(D*). Four constrained slopes of this ratio (b10-fakeD-ratio, user 2026-12-28):
in MissM2 and in p_D_l, for the SR window and for the D* veto region, shared by e and mu (ratio_slope); in stage full two.

Constrained parameters (mean 0, width 1): the BBbar NPs and the flat transfer NP of select_nps, the three of D**lnu + gap
(dss_modifiers) and those of SIZES below. PROVISIONAL (not decided with the user): the widths of SIZES marked so.

Swapping a sample: every component is one entry of the template file ('<term>|<component>|weights|<mode>' and '|weights_sumw2|'), so
a new gap sample only has to replace the arrays of bbbar_templates.GAP; data_from tests other templates as pseudo-data.

Bins: the regions of a channel have the same bins. Neighboring template bins are merged until each has at least MIN_EVENTS expected
events in every D_M window and MIN_EVENTS expected fake D in the sidebands, which measure its factor (merge_groups).

MC statistics: one factor per bin, as pyhf's staterror; for a given set of the other parameters its best value has a closed
form (_gamma), so the fit does not vary hundreds of parameters. The likelihood is the same as pyhf's.

Not in the model yet: form factors, lepton ID and tracking corrections, the momentum dependence of the slow pi0 efficiency.
"""
import json

import numpy as np

import bbbar_io as bio
import bbbar_templates as btp

R_SM = {'mu_RD': 0.296, 'mu_RDst': 0.254}                       # the rates behind the templates (HFLAV 2023 SM)
RDST_WA = (0.280, 0.011)                                         # world average of R(D*), HFLAV ICHEP 2026
RESULT = {'veto': ('mu_RDst',), 'full': ('mu_RD',), 'joint': ('mu_RD', 'mu_RDst')}
FULL = 'Full'                                                   # region: SR + D* veto region (add_full)
STAGES = {'veto': (('DstVeto', 'win'), ('SR', 'sb')), 'full': ((FULL, 'win'), ('SR', 'sb')),
          'joint': (('SR', 'win'), ('DstVeto', 'win'), ('SR', 'sb'))}      # the window of the result first; in the order of the steps
STEP = {stage: k + 1 for k, stage in enumerate(STAGES)}
MIN_EVENTS = 10                                                 # expected events per fit bin (in the sidebands: fake D)
SHAPE = 'shape_fakeD_'                                          # + channel: the free factors of the fake D, one per fit bin
DST = (r'$D^\ast\tau\nu$', r'$D^\ast\ell\nu$')
DSSTAU = r'$D^{\ast\ast}\tau\nu$'
SIZES = {
    'RD_SM': 0.15,           # R(D+) in stage veto: the error used in the BBbar model
    'RDst_WA': RDST_WA[1] / R_SM['mu_RDst'],                    # R(D*) in stage full: the error of the world average, +- 0.011; centered
                                                                # at the rate of the templates (= of the Asimov data), see wa_point
    'Dsstaunu_size': 0.30,   # D** tau nu: the error of R(D1), R(D2*) (PROVISIONAL for the sum)
    'fakeL_size': 0.20,      # fake leptons, per channel: PROVISIONAL (the PID fake-rate errors are a to-do)
    'fakeTracks_size': bio.FAKE_TRACKS_WIDTH,                   # as in the tuning (user 2026-12-03), per channel
    'fakeD_slope': 0.10,     # fake D, ratio window / sidebands: change at the two ends of SLOPES (user 2026-12-28)
    'random_pi0': 0.20,      # how often a random slow pi0 puts an event into the D* veto region: PROVISIONAL, wide on purpose
    'slow_pi0_eff': 0.10,    # efficiency of the slow pi0 of a real D*: PROVISIONAL, stage joint only
}
SLOPES = {'missm2': (0, -4.0, 8.0), 'pDl': (1, 1.0, 4.0)}        # axis, range over which the ratio goes from -size to +size
GROUPS = {                                                      # for the list of what the error is made of
    'BBbar model': lambda n: n.startswith('bbbar_') and not n.startswith('bbbar_transfer'),
    'BBbar transfer CR to SR': lambda n: n.startswith('bbbar_transfer'),
    'D**lnu and gap': lambda n: n.startswith('dss_'),
    'D** tau nu': lambda n: n == 'Dsstaunu_size',
    'R(D+) at the SM value': lambda n: n == 'RD_SM',
    'R(D*) at the world average': lambda n: n == 'RDst_WA',
    'fake leptons, fake tracks, continuum': lambda n: n.startswith(('fakeL', 'fakeTracks', 'qq_')),
    'fake D, slopes of window / sidebands': lambda n: n.startswith('fakeD_slope_'),
    'random slow pi0': lambda n: n == 'random_pi0',
    'slow pi0 efficiency': lambda n: n == 'slow_pi0_eff',
}


# ------------------------------------------------------------------------------------------------
# bins
# ------------------------------------------------------------------------------------------------
def _runs(x, min_events):
    """Lists of consecutive bins of x (regions x bins), each with at least min_events in every region; what is left at the end joins
    the last."""
    out, cur = [], []
    for i in range(x.shape[1]):
        cur.append(i)
        if (x[:, cur].sum(axis=1) >= min_events).all():
            out.append(cur)
            cur = []
    if cur:
        out = out[:-1] + [out[-1] + cur] if out else [cur]
    return out


def merge_groups(totals, min_events=MIN_EVENTS):
    """Index of the fit bin of every template bin (MissM2 x p_D_l), the same for all regions. totals: the events that count, per region
    (regions x MissM2 x p_D_l). Rows of MissM2 are joined until every region has min_events in them, then in every such
    block the neighboring p_D_l bins."""
    totals = np.asarray(totals, float)
    out, k = np.zeros(totals.shape[1:], int), 0
    for rows in _runs(totals.sum(axis=2), min_events):
        for cols in _runs(totals[:, rows].sum(axis=1), min_events):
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
def add_full(arrays, info):
    """(arrays, info) with the terms Full_win_<ch>: the SR and the D* veto region added up (yields, sumw2, variations). Every candidate of
    the D_M window is in one of the two regions (bbbar_io.split_dst_veto), so the sum is the SR selection without a cut on deltaM. A flat
    uncertainty of comb + hadB is the same parameter in both regions: its size in the sum is the mean weighted by their yields.
    Nothing happens where the arrays have the terms already or a region is missing."""
    arrays, info = dict(arrays), dict(info, terms=dict(info['terms']), normsys={n: dict(p) for n, p in info.get('normsys', {}).items()})
    for ch in dict.fromkeys(d['channel'] for d in info['terms'].values()):
        both, new = [bio.term_name(r, 'win', ch) for r in ('SR', btp.VETO)], bio.term_name(FULL, 'win', ch)
        if any(k.startswith(f'{new}|') for k in arrays) or not set(both) <= set(info['terms']):
            continue
        a, b = (info['terms'][t]['edges'] for t in both)
        if any(len(x) != len(y) or not np.allclose(x, y) for x, y in zip(a, b)):
            raise ValueError(f'channel {ch}: the SR and the D* veto region have different bins: rerun script 7')
        info['terms'][new] = dict(info['terms'][both[0]], region=FULL)
        for t in both:
            for key in [k for k in arrays if k.split('|')[0] == t]:
                k = new + key[len(t):]
                arrays[k] = arrays.get(k, 0.0) + np.asarray(arrays[key], float)
        y = [sum(float(np.sum(arrays.get(f'{t}|{c}|nominal', 0.0))) for c in btp.COMPONENTS) for t in both]
        for per in info['normsys'].values():
            if set(both) & set(per):
                per[new] = sum(per.get(t, 0.0) * v for t, v in zip(both, y)) / sum(y)
    return arrays, info


def _normsys(name, hi, lo=None):
    return dict(name=name, type='normsys', data=dict(hi=hi, lo=2 - hi if lo is None else lo))


def common_groups(total, info, min_events=MIN_EVENTS):
    """{term: index of the fit bins} from {term: events that count}: merge_groups over the terms of each channel."""
    out = {}
    for ch in dict.fromkeys(info['terms'][t]['channel'] for t in total):
        terms = [t for t in total if info['terms'][t]['channel'] == ch]
        edges = [info['terms'][t]['edges'] for t in terms]
        if any(len(a) != len(b) or not np.allclose(a, b) for e in edges[1:] for a, b in zip(edges[0], e)):
            raise ValueError(f'channel {ch}: the D_M window and the sidebands have different bins, but the fake D needs the same '
                             '(b10-fakeD-shape): rerun script 7')
        out.update(dict.fromkeys(terms, merge_groups([total[t] for t in terms], min_events)))
    return out


def ratio_slope(arrays, info, term, name, var, groups, weights=None, follow=btp.FOLLOW):
    """Change of a fake D sample (the rest or a part, see bbbar_templates.pieces) in the fit bins of a D_M window at +1 sigma of a slope of
    the ratio window / sidebands: from -size at the low to +size at the high end of the range of SLOPES[var], constant outside."""
    axis, lo, hi = SLOPES[var]
    e = np.asarray(info['terms'][term]['edges'][axis], float)
    u = np.clip((e[1:] + e[:-1] - lo - hi) / (hi - lo), -1, 1)
    h = next(nom for n, nom, *_ in btp.pieces(arrays, info, term, 'bkg_fakeD', weights, follow) if n == name)
    change = SIZES['fakeD_slope'] * h * (u[:, None] if axis == 0 else u)
    return np.bincount(groups.ravel(), change.ravel(), groups.max() + 1)


def term_names(stage, channels):
    return [bio.term_name(region, kind, ch) for region, kind in STAGES[stage] for ch in channels]


def build_spec(arrays, info, stage, qq_width, weights=None, follow=btp.FOLLOW, min_events=MIN_EVENTS):
    """(channels of a pyhf spec, {term: fit-bin index}) of a stage. info: select_nps' result; qq_width {channel: relative error
    of the continuum yield} (5a at the SR cut); weights, follow: the switches of bbbar_templates."""
    if any(region == FULL for region, _ in STAGES[stage]):
        arrays, info = add_full(arrays, info)
    chs = list(dict.fromkeys(d['channel'] for d in info['terms'].values()))
    terms = term_names(stage, chs)
    lost = [t for t in terms if t not in info['terms']]
    if lost:
        raise ValueError(f'the template file has no {", ".join(lost)}: rerun script 7')
    comps = info['components'] + info['other_components']
    counts = {'win': comps, 'sb': ['bkg_fakeD']}                # the sidebands have to measure the fake D of every bin
    total = {t: sum(btp.template(arrays, t, c, weights)[0] for c in counts[info['terms'][t]['interval']] if f'{t}|{c}|weights|none' in arrays)
             for t in terms}
    groups = common_groups(total, info, min_events)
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
            if stage == 'full':                                 # nor R(D*) here
                mods = [_normsys('RDst_WA', 1 + SIZES['RDst_WA']) if m['name'] == 'mu_RDst' else m for m in mods]
            if comp == 'bkg_fakeD':
                mods.append(dict(name=SHAPE + ch, type='shapefactor', data=None))
                if info['terms'][t]['interval'] == 'win':
                    for var in SLOPES:
                        n, d = np.array(s['data']), ratio_slope(arrays, info, t, s['name'], var, groups[t], weights, follow)
                        mods.append(dict(name=f'fakeD_slope_{var}_{region}', type='histosys',
                                         data=dict(hi_data=(n + d).tolist(), lo_data=(n - d).tolist())))
            if comp in ('bkg_fakeL', 'bkg_fakeTracks'):
                n = comp[len('bkg_'):] + '_size'
                mods.append(_normsys(f'{n}_{ch}', 1 + SIZES[n]))
            if comp == 'bkg_continuum':
                mods.append(_normsys(f'qq_{ch}', 1 + qq_width[ch]))
            if comp == DSSTAU:
                mods.append(_normsys('Dsstaunu_size', 1 + SIZES['Dsstaunu_size']))
            if info['terms'][t]['interval'] == 'win' and region != FULL:   # events that move between the D* veto region and the SR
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


def wa_point():
    """Value of the parameter RDst_WA at which R(D*) is the world average (pyhf's normsys is exponential above 1)."""
    return float(np.log(RDST_WA[0] / R_SM['mu_RDst']) / np.log(1 + SIZES['RDst_WA']))


def data_from(arrays, info, groups, model, weights=None):
    """Asimov data of `model` from other templates: the expected events of `arrays` (a second template file with the same terms
    and bins, e.g. all MC with the K_L weight of Part C, or a new gap sample) in the fit bins `groups` of build_spec."""
    arrays, out = add_full(arrays, info)[0], []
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
        cfg = self.model.config
        self.names = list(cfg.par_names)                        # those of the fake D: 'shape_fakeD_e[0]', ...
        self.free = np.concatenate([np.full(cfg.param_set(n).n_parameters, not cfg.param_set(n).constrained) for n in cfg.par_order])
        self.slices = {c: cfg.channel_slices[c] for c in self.order}
        self.shape = np.array([n.startswith(SHAPE) for n in self.names])
        self.shape_bins = {}                                    # {channel of the spec: indices of its bins' fake-D factors}
        for c in channels:
            name = next((m['name'] for s in c['samples'] for m in s['modifiers'] if m['type'] == 'shapefactor'), None)
            if name:
                self.shape_bins[c['name']] = np.arange(cfg.par_slice(name).start, cfg.par_slice(name).stop)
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

    def fit(self, data, start=None, mc_stat=True, iters=100, tol=1e-6):
        """Minimum of nll: dict of values, errors, covariance (arrays in the order of names). Newton steps with the Fisher matrix, each
        halved until nll goes down; free factors stay at or above 0. valid: the expected distance to the minimum is below tol / 2.
        The covariance is expected_cov at the minimum: exact for Asimov data."""
        p = (self.start if start is None else np.asarray(start, float)).copy()
        f, valid = self.nll(p, data, mc_stat), False
        for _ in range(iters):
            lam, J = self.expected(p), self.jacobian(p)
            g = _gamma(lam, data, self.delta) if mc_stat else 1.0
            grad = J @ (g - data / lam) + np.where(self.free, 0.0, p)
            at_zero = {n for n, free, x, y in zip(self.names, self.free, p, grad) if free and x <= 0 and y > 0}
            step = -self.expected_cov(p, fixed=at_zero, mc_stat=mc_stat, jac=J) @ grad
            valid = bool(-step @ grad < tol)
            if valid:
                break
            for _half in range(20):
                q = np.where(self.free, np.clip(p + step, 0.0, None), p + step)
                new = self.nll(q, data, mc_stat)
                if new <= f:
                    break
                step = step / 2
            else:
                break                                           # no step goes down: not a minimum, valid stays False
            p, f = q, new
        cov = self.expected_cov(p, mc_stat=mc_stat)
        return dict(valid=valid, nll=f, value=p, error=np.sqrt(np.diag(cov)), cov=cov)

    def jacobian(self, par, step=1e-3):
        """Derivative of the expected events (columns) by every parameter (rows)."""
        par, out = np.asarray(par, float), np.zeros((len(self.names), len(self.delta)))

        def change(which):
            up, dn = par.copy(), par.copy()
            up[which] += step
            dn[which] -= step
            return (self.expected(up) - self.expected(dn)) / (2 * step)
        for i in np.flatnonzero(~self.shape):
            out[i] = change(i)
        if self.shape.any():                                    # all at once: a bin depends on one factor only
            d = change(self.shape)
            for c, k in self.shape_bins.items():
                out[k, np.arange(len(d))[self.slices[c]]] = d[self.slices[c]]
        return out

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
    statistics: all constrained parameters and the MC factors held, the free yields and the fake D not; every other part: what the
    total loses in quadrature when the part is held (the parts are correlated, so they do not add up exactly)."""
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
    if model.shape.any():
        parts['fake D from the sidebands'] = lost(err(fixed={n for n, s in zip(model.names, model.shape) if s}))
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
