"""Part C, step C1: how far a wrong number of K_L in the MC moves R(D+) and R(D*). MC only. Driver: scripts/16_KL_sensitivity.py;
docs/PART_C_KL.md, section 3.

The question: nature has another K_L rate than the MC. Every MC event gets the weight (1 + eps)^n, n = nMC_K_L (all K_L of the event);
the weighted MC is the "data", the unweighted MC the model, and the fit of R(D+) and R(D*) (rd_fit.py) gives the shift.

Two steps, so that every eps and every variant needs the ntuples only once:
  fill_sr, cr_inputs   (ntuples, MC only) the templates of the SR fit and the bins of the BBbar tuning split by n (classes 0, 1, ...,
                       KMAX or more). The weight is the same for all events of a class, so the weighted templates of any eps are a sum over
                       the classes.
  Shifts               (no ntuples) the pseudo-data of a variant and the shift of the fit.

What a variant is (Shifts.delta):
  norm    The weight also changes the number of events; in nature the number of B mesons does not depend on the K_L rate. 'Dlnu' (main): one
          common factor for all BB events that keeps the D l nu yield of the SR selection (this yield is free in the fit, so a common factor
          of signal and D l nu cancels in R(D+)); all qq events, those with a fake D included, keep their own yield (known from off-resonance
          data). 'own': every component keeps its yield, only the shapes change (fit regions only). 'raw': the weight as it is, which also
          changes the number of B mesons: not a physical case, it shows what the normalization does.
  tuning  'fixed': the BBbar tuning stays. 'refit': the K_L weight is in the control-region data too, and the tuned parameters
          move with them (linear response of the tuning, good for 'Dlnu', approximate for the large yield changes of 'raw'; parameters at a
          limit stay there; 'refit_free': they move too). The templates of
          the model then change by T(theta + d theta) - T(theta), which is taken off the pseudo-data: to first order the same shift.
  fakeD   'mc': the shape of the fake D in the D_M window from the MC, as in the present fit. 'sidebands': from the D_M sidebands of
          the data (b10-fakeD-shape, open): only the K_L effect that the window has and the sidebands do not have is left. The errors
          and correlations are still those of the present fit, so this one is an estimate.
"""
import copy
import hashlib
import json
import os

import numpy as np
import pandas as pd

import bbbar_fit as bf
import bbbar_io as bio
import bbbar_model as bm
import bbbar_templates as btp
import rd_fit as rf

KL, Q2 = 'nMC_K_L', 'B0_recQ2BhSimple'
KMAX = 6                                                     # the last class holds n >= KMAX
EPS = (-0.3, -0.2, -0.1, 0.1, 0.2, 0.3, 0.45)                # why this range: docs/PART_C_KL.md, section 8
DL, QQ, FAKED = r'$D\ell\nu$', 'bkg_continuum', 'bkg_fakeD'
NORMS, TUNING, FAKE_D = ('Dlnu', 'raw', 'own'), ('fixed', 'refit', 'refit_free'), ('mc', 'sidebands')
Q2_MAX = 3.0                                                 # GeV^2: below m_tau^2, no D tau nu (the plots of the analysis)
# terms that are not in the fit: the fake D of the sidebands in the bins of the window, and q^2 < 3 GeV^2 (SR and D* veto region)
SB_ON_WIN, LOWQ2 = 'SBonWin', 'LowQ2'
GROUPS = {'D τν, D*τν': (r'$D\tau\nu$', r'$D^\ast\tau\nu$'), 'D ℓν, D*ℓν': (DL, r'$D^\ast\ell\nu$'),
          'D**ℓν, gap, D**τν': (btp.DSS_NARROW, btp.DSS_BROAD, btp.GAP, rf.DSSTAU), 'comb + hadB': btp.COMPONENTS, 'fake D': (FAKED,),
          'fake lepton, fake tracks': ('bkg_fakeL', 'bkg_fakeTracks'), 'continuum (true D, ℓ)': (QQ,)}
ALL_QQ = 'all continuum events'                              # those with a fake D or a fake lepton too, as in off-resonance data
TUNED = 'BBbar tuning'


def classes(df):
    """The K_L class (0 ... KMAX) of every candidate."""
    if KL not in df:
        raise ValueError(f'no column {KL} in the MC sample')
    n = df[KL].to_numpy(float)
    if not np.isfinite(n).all() or (n < 0).any():
        raise ValueError(f'{KL} has values that are not a number of K_L')
    return np.minimum(n.astype(int), KMAX)


def tuning_hash(tuning):
    """16 hex digits that change with the content of a tuning JSON (not with its date)."""
    doc = {k: v for k, v in btp._doc(tuning).items() if k != 'meta'}
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()[:16]


def class_yields(sr, info, comp, channel=None, what='n'):
    """Events per class of a component in the terms of the template file (of one channel)."""
    keys = [f'{t}|{comp}|{what}' for t, d in info['terms'].items() if channel in (None, d['channel'])]
    return sum((sr[k].sum(axis=(1, 2)) for k in keys if k in sr), np.zeros(KMAX + 1))


def _per_class(n, fill):
    return np.array([fill(n == k) for k in range(KMAX + 1)])


# ------------------------------------------------------------------------------------------------
# from the ntuples: the SR selection
# ------------------------------------------------------------------------------------------------
def term_list(info, channel):
    """[(term, region, cut, edges)] of a channel: those of the template file and the two extra ones."""
    out = [(t, d['region'], d['cut'], d['edges']) for t, d in info['terms'].items() if d['channel'] == channel]
    win = info['terms'][bio.term_name('SR', 'win', channel)]
    sb = info['terms'][bio.term_name('SR', 'sb', channel)]
    return out + [(bio.term_name(SB_ON_WIN, 'sb', channel), 'SR', sb['cut'], win['edges']),
                  (bio.term_name(LOWQ2, 'win', channel), 'all', f'({win["cut"]}) and {Q2} < {Q2_MAX}', win['edges'])]


def fill_sr(samples, veto, channel, info, tuning, model_table):
    """{key: array} of one channel. samples, veto: {component: DataFrame} of the SR and of the D* veto region (bbbar_io.split_dst_veto);
    info: the template file's; tuning: the nominal tuning JSON. With the weights of the SR fit (bbbar_templates.SR_WEIGHTS):
    '<term>|<component>|n' (class, MissM2, p_D_l), '|w2' the same with squared weights, '|n_qq' and '|w2_qq' their part from continuum
    events (fake D, fake leptons, fake tracks), '|raw' the number of MC candidates per class, and for the components with tuned weights
    '|d|<parameter>', the derivative of the template."""
    tuning = btp._doc(tuning)
    tuned = {k: float(v['value']) for k, v in tuning['parameters'].items()}
    physics = [n for n in bio.tuning_free_parameters(tuning) if n in bm.PARAMETERS]
    fold = info['terms'][bio.term_name('SR', 'win', channel)].get('fold_overflow', True)
    out = {}
    for term, region, cut, edges in term_list(info, channel):
        edges = [np.asarray(e, float) for e in edges]
        for comp in dict.fromkeys(list(samples) + list(veto)):
            if term.startswith(SB_ON_WIN) and comp != FAKED:
                continue
            frames = [s.get(comp) for s in dict(SR=(samples,), all=(samples, veto)).get(region, (veto,))]
            frames = [df for df in frames if df is not None and len(df)]
            sub = pd.concat(frames).query(cut).copy() if frames else ()
            if not len(sub):
                continue
            group = btp.weight_group(comp)
            mode = btp.SR_WEIGHTS.get(group, 'none')
            btp.decay_labels(sub, comp, model_table)                                 # adds the class columns once

            def weight(par):
                if mode == 'none':
                    return np.ones(len(sub))
                bm.tuned_weights({comp: sub}, par, 'SR', channel, model=model_table, column='w_kl', sr_all=comp not in btp.COMPONENTS)
                return sub['w_kl'].to_numpy(float)
            base, n, key = sub[bio.BASE_COL].to_numpy(float), classes(sub), f'{term}|{comp}'
            axes = sub[list(btp.AXES)]
            w = base * weight(bm.neutral_params() if mode == 'rates' else tuning)
            out[f'{key}|n'] = _per_class(n, lambda m: btp._hist(axes[m], w[m], edges, fold))
            out[f'{key}|w2'] = _per_class(n, lambda m: btp._hist(axes[m], w[m] ** 2, edges, fold))
            out[f'{key}|raw'] = np.bincount(n, minlength=KMAX + 1).astype(float)
            qq = (sub[bm.QQ_COL].to_numpy() == 1) if bm.QQ_COL in sub else np.zeros(len(sub), bool)
            if comp != QQ and qq.any():
                out[f'{key}|n_qq'] = _per_class(n, lambda m: btp._hist(axes[m & qq], w[m & qq], edges, fold))
                out[f'{key}|w2_qq'] = _per_class(n, lambda m: btp._hist(axes[m & qq], w[m & qq] ** 2, edges, fold))
            if mode == 'tuned':
                for p in physics:
                    up, dn = (weight({**tuned, p: tuned[p] + s * bf.FD_STEP}) for s in (1, -1))
                    out[f'{key}|d|{p}'] = btp._hist(axes, base * (up - dn) / (2 * bf.FD_STEP), edges, fold)
    return out


# ------------------------------------------------------------------------------------------------
# from the ntuples: the control regions of the BBbar tuning
# ------------------------------------------------------------------------------------------------
def slim(samples):
    """bbbar_io.slim that keeps the number of K_L."""
    keep = bio.tuning_columns() + [KL]
    return {k: (None if df is None else df[[c for c in keep if c in df]]) for k, df in samples.items()}


def held_parameters(tuning):
    """The free parameters of a tuning that ended at a limit: a small change of the data leaves them there."""
    return [n for n in bio.tuning_free_parameters(tuning) if tuning['parameters'][n].get('at_limit')]


def _inverse(F, keep):
    out = np.zeros_like(F)
    out[np.ix_(keep, keep)] = np.linalg.inv(F[np.ix_(keep, keep)])
    return out


def cr_inputs(samples, tuning, W, dlnu, refits=(-0.3, 0.45)):
    """(arrays, meta) of the control regions. samples {channel: {region: {component: DataFrame}}} with the K_L column.
    '<term>|bb' and '<term>|qq': the prediction of the tuning's bins per class (class, bin), BB and continuum events; '<term>|refit' and
    '|refit_free': the linear response of the fitted parameters to a change of the data (parameter, bin), without and with the
    parameters at a limit. dlnu: the D l nu yield per class in the fit regions (class_yields), the normalization of the main variant. meta:
    fitted, held, sigma (error per response) and checks: for every eps of `refits` the parameters of a full fit of the main variant
    against the linear response."""
    tuning = btp._doc(tuning)
    obj = bio.tuning_objective(samples, tuning, W)
    if any(t.kind != 'poisson' for t in obj.terms):
        raise ValueError('only for tunings with Poisson terms')
    p0, fitted = dict(obj.theta0), list(obj.fitted)
    nus, J = obj.nu(p0), obj.jac_theta(p0)
    F = obj.fisher(p0, J, nus)
    held = held_parameters(tuning)
    # a parameter on a hard bound of its prior has no second derivative there: it cannot be freed
    finite = np.isfinite(np.diag(F))
    keep = {'refit': [i for i, n in enumerate(fitted) if n not in held and finite[i]], 'refit_free': list(np.flatnonzero(finite))}
    out, inv = {}, {k: _inverse(F, i) for k, i in keep.items()}
    for t in obj.terms:
        var = np.where(obj.mask[t.name], obj.variance(t, nus[t.name], p0), np.inf)
        jv = t.alpha * J[t.name].T / var
        out.update({f'{t.name}|{k}': C @ jv for k, C in inv.items()})
        out.update({f'{t.name}|{s}': np.zeros((KMAX + 1, t.n_bins)) for s in ('bb', 'qq')})
    for k in range(KMAX + 1):
        part = {ch: {r: {c: df[classes(df) == k] for c, df in s.items() if df is not None and len(df)} for r, s in by.items()}
                for ch, by in samples.items()}
        o = bio.tuning_objective(part, tuning, W)
        for t in o.terms:
            qq = o.nu_group(t, p0, (bm.group_name('qq', t.region, bio.term_channel(t)),))
            out[f'{t.name}|qq'][k], out[f'{t.name}|bb'][k] = qq, o.nu_term(t, p0) - qq
        del part, o
    for t in obj.terms:
        if not np.allclose((out[f'{t.name}|bb'] + out[f'{t.name}|qq']).sum(axis=0), nus[t.name], rtol=1e-6, atol=1e-6):
            raise ValueError(f'{t.name}: the K_L classes do not add up to the prediction of the tuning')
    held = [n for i, n in enumerate(fitted) if i not in keep['refit']]
    meta = dict(fitted=fitted, held=held, sigma={k: np.sqrt(np.diag(C)).tolist() for k, C in inv.items()},
                terms={t.name: dict(region=t.region, channel=bio.term_channel(t)) for t in obj.terms}, checks=[])
    fit = copy.copy(obj)
    fit.fitted = [fitted[i] for i in keep['refit']]
    fit.recentre_prior(p0)                                   # the fit of the unchanged MC returns the tuned values
    for eps in refits:
        d = cr_change(out, meta, eps, 'Dlnu', relative(eps, dlnu))
        full = fit.fit({t: nus[t] + x for t, x in d.items()}, p0, iters=25, tol=1e-6)
        lin = response(out, meta, d, 'refit')
        meta['checks'].append(dict(eps=eps, full={n: full[n] - p0[n] for n in fit.fitted}, linear={n: lin[n] for n in fit.fitted}))
    return out, meta


def cr_change(cr, meta, eps, norm, bb):
    """{term: change of the control-region bins}. bb: the change per class of the BB events (Shifts.change); continuum: its own yield per
    region and channel is kept, except with norm 'raw'."""
    out, raw = {}, relative(eps)
    for t, d in meta['terms'].items():
        qq = raw
        if norm != 'raw':
            same = [u for u, e in meta['terms'].items() if (e['region'], e['channel']) == (d['region'], d['channel'])]
            qq = relative(eps, sum(cr[f'{u}|qq'].sum(axis=1) for u in same))
        out[t] = (raw if norm == 'raw' else bb) @ cr[f'{t}|bb'] + qq @ cr[f'{t}|qq']
    return out


def response(cr, meta, change, tuning):
    """{fitted parameter: shift} of the tuning for a change of its data (cr_change)."""
    return dict(zip(meta['fitted'], sum(cr[f'{t}|{tuning}'] @ x for t, x in change.items())))


# ------------------------------------------------------------------------------------------------
# the shift of the fit
# ------------------------------------------------------------------------------------------------
def relative(eps, yields=None):
    """(1 + eps)^n / N - 1 per class; N keeps the sum of `yields` (per class), 1 without them."""
    w = (1.0 + eps) ** np.arange(KMAX + 1)
    return w / ((w @ yields) / yields.sum() if yields is not None and yields.sum() > 0 else 1.0) - 1.0


class Shifts:
    """The shifts of one stage of the fit. arrays, info: the template file with the NPs of the fit (rd_fit.read_inputs); sr: fill_sr of
    all channels; cr, meta: cr_inputs (None: only tuning 'fixed')."""

    def __init__(self, arrays, info, qq_width, stage, sr, cr=None, meta=None):
        self.sr, self.cr, self.meta, self.stage, self.info = sr, cr, meta, stage, info
        self.channels, self.groups = rf.build_spec(arrays, info, stage, qq_width)
        self.model = rf.Model(self.channels)
        self.names = rf.RESULT[stage]
        self.lam = self.model.expected(self.model.start)
        J = self.model.jacobian(self.model.start)
        self.cov = self.model.expected_cov(jac=J)
        self.influence = self.cov @ (J / (self.lam + (self.lam * self.model.delta) ** 2))      # d parameter / d data
        self.error = np.sqrt(np.diag(self.cov))
        self.comps = info['components'] + info['other_components']
        self.fit_terms = list(info['terms'])
        self.check(arrays)

    def check(self, arrays):
        """The K_L classes add up to the templates of the fit (same samples, weights and bins)."""
        for t in self.fit_terms:
            for c in self.comps:
                if f'{t}|{c}|weights|none' not in arrays:
                    continue
                h, mine = btp.template(arrays, t, c)[0], self.sr.get(f'{t}|{c}|n')
                if mine is None or mine.shape[1:] != h.shape or not np.allclose(mine.sum(axis=0), h, rtol=1e-6, atol=1e-6 * h.max()):
                    raise ValueError(f'{t}, {c}: the K_L classes do not add up to the template file, which was made with other bins or samples than '
                                     f'the K_L file. Run script 16 with --refill sr (other bins) or --refill sr cr (other ntuples)')

    def yields(self, comp, channel=None, what='n'):
        return class_yields(self.sr, self.info, comp, channel, what)

    def change(self, eps, norm, comp, channel):
        """(BB events, qq events): relative change of the weight per class."""
        if norm == 'raw':
            return (relative(eps),) * 2
        if norm == 'own':
            return (relative(eps, self.yields(comp, channel)),) * 2
        qq = self.yields(QQ, channel) + sum(self.yields(c, channel, 'n_qq') for c in self.comps)
        return relative(eps, self.yields(DL)), relative(eps, qq)

    def tuned_shift(self, eps, norm, tuning):
        """{fitted parameter of the tuning: shift}."""
        if tuning == 'fixed':
            return {}
        if norm == 'own':
            raise ValueError("norm 'own' is for the fit regions only: use tuning 'fixed'")
        return response(self.cr, self.meta, cr_change(self.cr, self.meta, eps, norm, self.change(eps, norm, DL, None)[0]), tuning)

    def _parts(self, term, comp, a, dtheta):
        """(change by the K_L weight, change by the moved tuning, MC variance of the first) of a template; a: Shifts.change."""
        key = f'{term}|{comp}'
        n, w2 = self.sr[f'{key}|n'], self.sr[f'{key}|w2']
        n_qq, w2_qq = (n, w2) if comp == QQ else (self.sr.get(f'{key}|{k}', np.zeros(n.shape)) for k in ('n_qq', 'w2_qq'))
        kl = np.tensordot(a[0], n - n_qq, 1) + np.tensordot(a[1], n_qq, 1)
        tun = sum((-d * self.sr[f'{key}|d|{p}'] for p, d in dtheta.items() if f'{key}|d|{p}' in self.sr), np.zeros(kl.shape))
        return kl, tun, np.tensordot(a[0] ** 2, w2 - w2_qq, 1) + np.tensordot(a[1] ** 2, w2_qq, 1)

    def delta(self, eps, norm='Dlnu', tuning='fixed', fakeD='mc'):
        """({group: change of the pseudo-data in the bins of the fit}, their MC variance). Groups: GROUPS and TUNED."""
        dtheta = self.tuned_shift(eps, norm, tuning)
        out = {g: [] for g in list(GROUPS) + [TUNED]}
        var = []
        for t in self.model.order:
            ch, win = self.info['terms'][t]['channel'], self.info['terms'][t]['interval'] == 'win'
            g = self.groups[t].ravel()
            sums = lambda h: np.bincount(g, np.asarray(h, float).ravel(), g.max() + 1)
            tun, v = np.zeros(g.max() + 1), np.zeros(g.max() + 1)
            for name, comps in GROUPS.items():
                tot = np.zeros(g.max() + 1)
                for c in comps:
                    if f'{t}|{c}|n' not in self.sr:
                        continue
                    a = self.change(eps, norm, c, ch)
                    kl, dt, s2 = self._parts(t, c, a, dtheta)
                    if c == FAKED and fakeD == 'sidebands':
                        kl, dt = (self._minus_sidebands(t, ch, x, y) if win else np.zeros(kl.shape)
                                  for x, y in zip((kl, dt), self._parts(bio.term_name(SB_ON_WIN, 'sb', ch), c, a, dtheta)[:2]))
                        s2 = s2 if win else np.zeros(kl.shape)
                    tot, tun, v = tot + sums(kl), tun + sums(dt), v + sums(s2)
                out[name].append(tot)
            out[TUNED].append(tun)
            var.append(v)
        return {k: np.concatenate(x) for k, x in out.items()}, np.concatenate(var)

    def _minus_sidebands(self, term, channel, change, sideband):
        """The change of the fake D of a window minus the relative change that the sidebands have in the same bin."""
        total = self.sr[f'{term}|{FAKED}|n'].sum(axis=0)
        below = self.sr[f'{bio.term_name(SB_ON_WIN, "sb", channel)}|{FAKED}|n'].sum(axis=0)
        return change - total * np.divide(sideband, below, out=np.zeros_like(below), where=below > 0)

    def fit(self, data, iters=60, tol=1e-6):
        """(values, converged) of the fit of data: the minimum of rd_fit.Model.nll by steps with the Fisher matrix, each halved until nll
        goes down. The same minimum as Model.fit (MIGRAD), within seconds."""
        m, p = self.model, self.model.start.copy()
        f = m.nll(p, data)
        for _ in range(iters):
            lam, J = m.expected(p), m.jacobian(p)
            grad = J @ (rf._gamma(lam, data, m.delta) - data / lam) + np.where(m.free, 0.0, p)
            at_zero = [n for n, f0, x, y in zip(m.names, m.free, p, grad) if f0 and x <= 0 and y > 0]      # a yield or rate held at 0
            step = -m.expected_cov(p, jac=J, fixed=at_zero) @ grad
            if -step @ grad < tol:                                               # twice the expected distance to the minimum
                return p, True
            for _half in range(20):
                q = np.where(m.free, np.clip(p + step, 0.0, None), p + step)
                g = m.nll(q, data)
                if g <= f:
                    break
                step = step / 2
            else:
                return p, False
            p, f = q, g
        return p, False

    def shift(self, eps, **variant):
        """[{parameter, shift, mc_error, error, linear, from ...}]: relative shifts of the results (1 = 100 %) from a full fit. mc_error: from
        the finite MC of the K_L classes; error: the expected total error of the result; linear: the shift to first order, the sum of the
        'from <group>', the shares of the components."""
        parts, var = self.delta(eps, **variant)
        d = sum(parts.values())
        value, ok = self.fit(np.clip(self.lam + d, 0.0, None))
        rows = []
        for n in self.names:
            i = self.model.index(n)
            rows.append(dict(stage=self.stage, eps=eps, **variant, parameter=n, shift=float(value[i] - 1), valid=ok,
                             mc_error=float(np.sqrt(self.influence[i] ** 2 @ var)), error=float(self.error[i]),
                             linear=float(self.influence[i] @ d), **{f'from {k}': float(self.influence[i] @ x) for k, x in parts.items()}))
        return rows


def mean_kl(sr, info, eps=0.0):
    """Table: per region and component (and their groups) the events, the mean number of K_L and the fraction of events per class, e and mu
    together, with the MC weighted by (1 + eps)^n."""
    rows, w = [], (1.0 + eps) ** np.arange(KMAX + 1)
    terms, qq = {}, {}
    for key in sr:
        t, c, what = key.split('|')[:3]
        region = t.rsplit('_', 1)[0]
        if what == 'n' and not t.startswith(SB_ON_WIN):
            terms.setdefault(region, {}).setdefault(c, []).append(sr[key].sum(axis=(1, 2)))
        if (what == 'n' and c == QQ) or what == 'n_qq':
            qq.setdefault(region, []).append(sr[key].sum(axis=(1, 2)))
    for region, comps in terms.items():
        y = {c: sum(v) * w for c, v in comps.items()}
        y.update({g: sum(y[c] for c in cs if c in y) for g, cs in GROUPS.items() if any(c in y for c in cs)})
        y['all'] = sum(sum(v) * w for v in comps.values())
        if region in qq:
            y[ALL_QQ] = sum(qq[region]) * w
        for c, v in y.items():
            if v.sum() > 0:
                rows.append(dict(region=region, component=c, events=float(v.sum()), mean=float(v @ np.arange(KMAX + 1) / v.sum()),
                                 **{f'n={k}' if k < KMAX else f'n>={k}': float(v[k] / v.sum()) for k in range(KMAX + 1)}))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------
# files
# ------------------------------------------------------------------------------------------------
def write(path, arrays, meta):
    """To a temporary file first, then renamed: an interrupted run leaves no half-written file."""
    tmp = f'{path}.tmp.{os.getpid()}'
    try:
        with open(tmp, 'wb') as f:
            np.savez_compressed(f, meta=np.array(json.dumps(meta)), **arrays)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def read(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files if k != 'meta'}, json.loads(str(z['meta']))
