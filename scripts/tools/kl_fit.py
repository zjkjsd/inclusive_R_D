"""Part C, step C2, first try on the present ntuples: how many K_L do the control-region data want? Driver: scripts/17_KL_data_fit.py;
docs/details/PART_C_KL.md, section 4.

The model is the BBbar tuning (CC-comb and WC-comb, D_M window and sidebands) with one more parameter: every MC event gets the weight
(1 + eps)^nMC_K_L as in step C1 (kl_sensitivity.py). All free parameters of the tuning are fitted together with eps, without a prior on it (eps is the K_L change here; the tuning has another
parameter of that name, the outputs call this one eps_KL).

  derivatives   d(bins)/d(eps) at the tuned point, separately for the events of ATOMS (fake D, true D of BB events, continuum)
  linear        one Gauss-Newton step from the tuned point: eps with one value for everything or one value per part of the data
                (GROUPINGS). It gives the expected error (from the MC alone), the value in data and the agreement of the parts.
  scan          full fits at fixed eps: the profile of eps, a check of the linear result.

Variables of the fit (VARIABLES): 'tuning' = those of the BBbar tuning, p*_D, p*_l and the angle between them; MissM2 is not among them, so eps
is then seen only through these kinematics and the yields. 'missm2' = MissM2 x p_D_l, the variables of the SR fit, where an escaping K_L
leaves its mark; the tuning parameters are then fitted again to these histograms, with their priors, before anything else (refit).

The bin variance (Poisson, MC statistics, shape terms) is held at the tuned point, where the quasi-likelihood of the tuning has it too. Parameters of
the tuning at a limit stay there.
norm: 'Dlnu' (main) and 'own', as in step C1. With 'own' every component keeps its yield in a region and channel (base weights): only shapes count.
"""
import copy

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.stats import chi2

import bbbar_fit as bf
import bbbar_io as bio
import bbbar_model as bm
import kl_sensitivity as ks

ATOMS = ('fake D', 'true D, BB events', 'continuum')
NORMS = ('Dlnu', 'own')
STEP = 0.05                                                  # for the derivative
SCAN = (-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3)
VARIABLES = {'tuning': None, 'missm2': 'kinematic-2d'}        # fit model of bbbar_io.FIT_MODELS; None: the tuning's own
P_MIN = 0.01                                                 # parts of the data agree if p >= P_MIN (as in the validation ladder)


def atom(comp, df):
    """Index in ATOMS of every candidate. A fake D or a fake lepton from a continuum event belongs to the continuum."""
    qq = np.full(len(df), comp == ks.QQ)
    if bm.QQ_COL in df:
        qq |= df[bm.QQ_COL].to_numpy() == 1
    return np.where(qq, 2, 0 if comp == ks.FAKED else 1)


def weighted(samples, eps, norm, dlnu, atoms=(0, 1, 2)):
    """The samples with the K_L weight in BASE_COL, for the candidates of `atoms` only. dlnu: D l nu yield per class in the SR selection."""
    out = {}
    for ch, by in samples.items():
        out[ch] = {}
        for region, s in by.items():
            s = {c: df for c, df in s.items() if df is not None and len(df)}
            info = {c: (ks.classes(df), atom(c, df), df[bio.BASE_COL].to_numpy(float)) for c, df in s.items()}
            y = lambda k, a, w, sel: np.bincount(k[sel], w[sel], ks.KMAX + 1)
            qq_all = sum((y(k, a, w, a == 2) for k, a, w in info.values()), np.zeros(ks.KMAX + 1))
            out[ch][region] = {}
            for c, df in s.items():
                k, a, w = info[c]
                rel = np.zeros(len(df))
                for i in atoms:
                    sel = a == i
                    if sel.any():
                        keep = y(k, a, w, sel) if norm == 'own' else (qq_all if i == 2 else dlnu)
                        rel[sel] = ks.relative(eps, keep)[k[sel]]
                out[ch][region][c] = df.assign(**{bio.BASE_COL: w * (1.0 + rel)})
    return out


def with_variables(tuning, variables, samples, data):
    """The tuning JSON with the histograms of `variables`; bins from the selected MC and data candidates of the control regions with the
    automatic rule of the tuning (bbbar_io.region_edges). data {channel: {region: DataFrame}}."""
    model = VARIABLES[variables]
    if model is None:
        return tuning
    doc = dict(tuning, config=dict(tuning['config'], fit_model=model), binning={})
    for ch, by in samples.items():
        for region, s in by.items():
            frames = [df for df in s.values() if df is not None and len(df)] + [data[ch][region]]
            for (kind, suffix), e in bio.region_edges(frames, model).items():
                doc['binning'][bio.term_name(region, kind, ch, suffix)] = [np.asarray(x, float).tolist() for x in e]
    return doc


class KLFit:
    """samples {channel: {region: {component: DataFrame}}} with the K_L column; tuning: its JSON; W: ModelWeights."""

    def __init__(self, samples, tuning, W, dlnu):
        self.samples, self.tuning, self.W, self.dlnu = samples, tuning, W, np.asarray(dlnu, float)
        self.obj = self.objective(samples)
        self.fitted = list(self.obj.fitted)
        self.expand(dict(self.obj.theta0), ks.held_parameters(tuning))

    def expand(self, p0, held):
        """Prediction, derivatives and bin variance at p0; `held`: parameters that stay there."""
        self.p0, self.held = dict(p0), list(held)
        self.obj.fitted = list(self.fitted)
        self.nu0, self.J = self.obj.nu(self.p0), self.obj.jac_theta(self.p0)
        self.V = {t.name: np.asarray(self.obj.variance(t, self.nu0[t.name], self.p0), float) for t in self.obj.terms}
        H = self.obj.prior_half_hessian(self.p0)
        keep = [i for i, n in enumerate(self.fitted) if n not in held and np.isfinite(H[i, i])]
        self.free, self.H = [self.fitted[i] for i in keep], H[np.ix_(keep, keep)]
        self.J = {t: j[:, keep] for t, j in self.J.items()}
        self.D = {}

    def refit(self, data, rounds=8, tol=0.02):
        """Fits the tuning parameters (eps = 0) to the histograms `data` and expands there; the bin variance follows until the parameters stay
        within tol of their errors. Returns whether it converged."""
        for _ in range(rounds):
            o, old = copy.copy(self.obj), self.p0
            o.variance = lambda t, nu, p=None: self.V[t.name]
            p, at, ok = self.fit(o, data, old)
            size = dict(zip(self.free, self.errors()))
            step = max(abs(p[n] - old[n]) / size[n] for n in self.free)
            self.expand(p, self.held + at)
            if ok and step < tol:
                return True
        return False

    def objective(self, samples):
        obj = bio.tuning_objective(samples, self.tuning, self.W)
        if any(t.kind != 'poisson' for t in obj.terms):
            raise ValueError('only for tunings with Poisson terms')
        return obj

    def derivatives(self, norm):
        """{term: d nu / d eps (bin, atom)}."""
        if norm not in self.D:
            col = []
            for i in range(len(ATOMS)):
                up, dn = (self.objective(weighted(self.samples, e, norm, self.dlnu, (i,))).nu(self.p0) for e in (STEP, -STEP))
                col.append({t: (up[t] - dn[t]) / (2 * STEP) for t in up})
            self.D[norm] = {t: np.stack([c[t] for c in col], axis=1) for t in self.nu0}
        return self.D[norm]

    def groupings(self):
        """{name: [(label, function(term) -> weight per atom)]}. Every eps acts on its part only."""
        one = np.ones(len(ATOMS))
        on = lambda cond: (lambda t: one * bool(cond(t)))
        win = lambda t: t.name.startswith(f'{t.region}_win')
        out = {'all': [('all', on(lambda t: True))],
               'region': [(r, on(lambda t, r=r: t.region == r)) for r in dict.fromkeys(t.region for t in self.obj.terms)],
               'D_M': [('window', on(win)), ('sidebands', on(lambda t: not win(t)))],
               'lepton': [(c, on(lambda t, c=c: bio.term_channel(t) == c)) for c in dict.fromkeys(bio.term_channel(t) for t in self.obj.terms)],
               'source': [(a, lambda t, i=i: np.eye(len(ATOMS))[i]) for i, a in enumerate(ATOMS)]}
        return {k: v for k, v in out.items() if k == 'all' or len(v) > 1}

    def linear(self, data, norm, grouping='all'):
        """dict(label, value, error, cov, chi2, ndf, p, corr). data None: expected errors only (values 0)."""
        parts = self.groupings()[grouping]
        D, n, m = self.derivatives(norm), len(self.free), len(parts)
        F, g = np.zeros((n + m,) * 2), np.zeros(n + m)
        F[:n, :n] = self.H
        for t in self.obj.terms:
            b = self.obj.mask[t.name]
            A = np.column_stack([self.J[t.name]] + [D[t.name] @ f(t) for _, f in parts])[b]
            F += t.alpha * A.T @ (A / self.V[t.name][b][:, None])
            if data is not None:
                g += t.alpha * A.T @ ((data[t.name] - self.nu0[t.name])[b] / self.V[t.name][b])
        if data is not None:
            g[:n] -= self.half_prior_gradient()
        C = np.linalg.inv(F)
        x, S = (C @ g)[n:], C[n:, n:]
        err = np.sqrt(np.diag(S))
        out = dict(grouping=grouping, label=[p[0] for p in parts], value=x, error=err, cov=S, chi2=0.0, ndf=m - 1, p=1.0,
                   corr={k: float(C[i, n] / np.sqrt(C[i, i] * C[n, n])) for i, k in enumerate(self.free)} if m == 1 else {})
        if m > 1:                                            # are they all equal?
            T = np.eye(m)[1:] - np.eye(m)[:1]
            out['chi2'] = float(T @ x @ np.linalg.solve(T @ S @ T.T, T @ x))
            out['p'] = float(chi2.sf(out['chi2'], m - 1))
        return out

    def half_prior_gradient(self, h=1e-4):
        q = lambda k, d: self.obj.prior({**self.p0, k: self.p0[k] + d})
        return np.array([(q(k, h) - q(k, -h)) / (4 * h) for k in self.free])

    def scan(self, data, norm, points=SCAN):
        """DataFrame, one row per eps_KL (the tuning has a parameter eps too): chi2 (with the priors), parameters ('par <name>'), chi2 per
        histogram ('term <name>'), parameters held at a limit."""
        rows = {}
        for sign in (1, -1):                                 # outward from 0, each fit from the previous one
            p = dict(self.p0)
            for e in sorted((e for e in points if (e >= 0 if sign > 0 else e < 0)), key=abs):
                o = self.objective(weighted(self.samples, e, norm, self.dlnu)) if e else copy.copy(self.obj)
                o.mask = self.obj.mask                       # the same bins at every eps
                o.variance = lambda t, nu, p=None: self.V[t.name]
                p, at, ok = self.fit(o, data, p)
                terms = self.chi2_terms(o, p, data)
                rows[e] = {'norm': norm, 'eps_KL': e, 'chi2': sum(terms.values()) + o.prior(p), 'valid': ok, 'at_limit': ' '.join(at),
                           **{f'par {n}': p[n] for n in self.free}, **{f'term {t}': v for t, v in terms.items()}}
        return pd.DataFrame([rows[e] for e in sorted(rows)])

    def fit(self, o, data, start, iters=40, tol=1e-3):
        """Gauss-Newton; a parameter that leaves its physical range is held at the limit. (parameters, held, converged)"""
        lim = bf.default_limits(o)
        size, p, at = dict(zip(self.free, self.errors())), dict(start), []
        for _ in range(len(self.free)):
            o.fitted = [n for n in self.free if n not in at]
            x, ok = o.vector(p), False
            for _ in range(iters):
                dx = o.gn_step(x, data)
                x = x + dx
                if not np.isfinite(dx).all():
                    break
                if max(abs(d) / size[n] for d, n in zip(dx, o.fitted)) < tol:
                    ok = True
                    break
            q, out = o.params(x), []
            for n in o.fitted:
                lo, hi = (lim.get(n) or (None, None))
                if lo is not None and q[n] < lo or hi is not None and q[n] > hi:
                    q[n], out = (lo if lo is not None and q[n] < lo else hi), out + [n]
            p = q
            if not ok or not out:
                return p, at, ok
            at += out
        return p, at, False

    def errors(self):
        F = self.H.copy()
        for t in self.obj.terms:
            b = self.obj.mask[t.name]
            F += t.alpha * self.J[t.name][b].T @ (self.J[t.name][b] / self.V[t.name][b][:, None])
        return np.sqrt(np.diag(np.linalg.inv(F)))

    def chi2_terms(self, o, p, data):
        nus = o.nu(p)
        at = lambda x, t: x[t.name][self.obj.mask[t.name]]
        return {t.name: float(t.alpha * ((at(data, t) - at(nus, t)) ** 2 / at(self.V, t)).sum()) for t in o.terms}


def profile(eps, chi2_values):
    """(minimum, error below, error above, smallest chi2) of a profile; an error is nan when chi2 + 1 is outside the scan, the minimum is nan
    when it is at an end of the scan."""
    eps, y = np.asarray(eps, float), np.asarray(chi2_values, float)
    x = np.linspace(eps.min(), eps.max(), 6001)
    f = CubicSpline(eps, y)(x)
    i = int(f.argmin())
    if i in (0, len(x) - 1):
        return np.nan, np.nan, np.nan, float(f[i])
    below, above = np.flatnonzero(f[:i] > f[i] + 1), np.flatnonzero(f[i:] > f[i] + 1)
    return (float(x[i]), float(x[i] - x[below[-1]]) if len(below) else np.nan, float(x[i + above[0]] - x[i]) if len(above) else np.nan, float(f[i]))


def limits(c1):
    """[{stage, parameter, slope, error, eps_max}] from the main result of step C1 (kl_sensitivity_<tag>.json): the uncertainty of eps that
    moves a result by one third of its expected error (limit of the user for a small effect, 2026-12-27), with the slope at eps = 0."""
    rows = pd.DataFrame(c1['main'])
    out = []
    for (stage, par), q in rows.groupby(['stage', 'parameter'], sort=False):
        s = q.set_index('eps')['shift']
        slope = (s[0.1] - s[-0.1]) / 0.2
        err = float(q.error.iloc[0])
        out.append(dict(stage=stage, parameter=par, slope=float(slope), error=err, eps_max=err / 3 / abs(slope)))
    return out


def moved(c1, stage, parameter, eps):
    """Shift of a result when nature has eps (interpolated between the points of step C1); nan outside."""
    q = [(r['eps'], r['shift']) for r in c1['main'] if r['stage'] == stage and r['parameter'] == parameter] + [(0.0, 0.0)]
    x, y = np.array(sorted(q)).T
    return float(CubicSpline(x, y)(eps)) if x[0] <= eps <= x[-1] else np.nan
