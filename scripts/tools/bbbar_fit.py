"""The objective of the BBbar tuning, shared by the tuning (M6) and the propagation of the c (M5).

Decision M5.1 (a) of docs/B1_MODEL_CODE_REVIEW.md, section 3.5 (2026-12-02): one function builds the predicted
histograms nu(theta, c) of the tuning regions and the deviance; the tuning minimizes it, M5 differentiates the
same function. Addendum of 2026-12-03 (user): the automatic binning of Part A (`auto_edges`), Barlow-Beeston-lite
MC statistics, the BBbar model on every BB event of the control regions, and normalization parameters for the
components the model does not describe (free: fakeD per region and channel, fitted with the D_M sidebands;
normsys-like with a prior: continuum from the off-resonance sample, fakeTracks 20 %), with an optional shape
term delta per component (a per-bin variance, as Part A's control regions).

A configuration is a list of `Term`s (one histogram each: a region, one or two variables with bin edges, a cut,
a kind 'poisson' or 'shape' (normalized to the data total, as the nROE term of the tuning script) and a weight
alpha), the fitted parameter names, and `Norm`s. The inputs of a term are `Part`s (candidates whose B decays the
model weights, each with its sides and a group label) and fixed histograms per group (components without model
weights). A `Norm` scales every Part and fixed histogram of its groups.

Units: every weight already includes the base weight of the candidate (PID weights and the MC-to-data scale),
so nu is in expected data events. Bin variance (Asimov at the linearization point): nu + sum w^2 (MC statistics,
Barlow-Beeston-lite) + sum over norms (delta nu_norm)^2.
"""
import os
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bbbar_model as bm          # noqa: E402

COMPONENT_SIDES = {'bkg_combinatorial': ('D', 'ell'), 'bkg_hadronicB_secondaryL': ('D',)}
# parameters fitted by default (M5.1): every M2 parameter except nu_nonres, which sits on the boundary of its
# half-Gaussian prior at the start value (a linear expansion is not defined there)
DEFAULT_FITTED = tuple(n for n in bm.PARAMETERS if n != 'nu_nonres')
FD_STEP = 1e-3                     # finite-difference step of the parameter derivatives (absolute)
# Part A's automatic binning (bdt_cut_optimization.auto_cr_bins): quantiles, rounding steps, bins per axis,
# minimum events beyond each edge
AUTO_QUANTILES, AUTO_STEPS, AUTO_NBINS, AUTO_MIN_TAIL = (0.001, 0.999), (0.5, 0.1), (20, 20), 5


@dataclass
class Term:
    name: str                      # e.g. 'CC-comb_e'
    region: str
    variables: tuple               # one or two column names
    edges: tuple                   # matching bin edges
    kind: str = 'poisson'          # 'poisson' or 'shape'
    alpha: float = 1.0             # weight of the term in the deviance
    cut: str = ''                  # optional query applied to the candidates of this term
    fold_overflow: bool = False    # True: values beyond the edges go to the edge bins (Part A's control regions)

    @property
    def n_bins(self):
        n = 1
        for e in self.edges:
            n *= len(e) - 1
        return n

    def bin_index(self, df):
        """Flat bin index of every candidate (-1 outside the edges, unless fold_overflow)."""
        idx = np.zeros(len(df), dtype=np.int64)
        ok = np.ones(len(df), dtype=bool)
        for v, e in zip(self.variables, self.edges):
            e = np.asarray(e, dtype=float)
            x = df[v].to_numpy(dtype=float)
            i = np.searchsorted(e, x, side='right') - 1
            i[x == e[-1]] = len(e) - 2
            if self.fold_overflow:
                i = np.clip(i, 0, len(e) - 2)
            ok &= (i >= 0) & (i < len(e) - 1) & np.isfinite(x)
            idx = idx * (len(e) - 1) + np.clip(i, 0, len(e) - 2)
        return np.where(ok, idx, -1)


@dataclass
class Part:
    """Candidates of one term whose B decays the model weights: classified frame, sides, base weight, bins."""
    component: str
    df: pd.DataFrame
    base: np.ndarray
    bins: np.ndarray
    sides: tuple = field(default=('D', 'ell'))
    group: str = 'model'


@dataclass
class Norm:
    """A normalization parameter of the groups it names: 'free' (value = scale, start 1, no prior) or 'normsys'
    (value theta, start 0, prior theta^2, scale 1 + width theta: linear, so 1 sigma is exactly the width);
    shape = relative per-bin shape uncertainty delta of these groups (added to the bin variance)."""
    name: str
    groups: tuple
    kind: str = 'free'
    width: float = 0.0
    shape: float = 0.0

    @property
    def start(self):
        return 1.0 if self.kind == 'free' else 0.0

    def scale(self, x):
        return x if self.kind == 'free' else max(1.0 + self.width * x, 1e-6)


def auto_edges(frames, variables, quantiles=AUTO_QUANTILES, steps=AUTO_STEPS, n=AUTO_NBINS, min_tail=AUTO_MIN_TAIL):
    """Part A's automatic binning (bdt_cut_optimization.auto_cr_bins) on one reference sample: the candidates of
    `frames` (data and MC together, unweighted; already BCS-selected and in the D_M interval), per axis from the
    `quantiles` (moved inward until at least `min_tail` candidates lie beyond each edge), rounded outward to
    `steps`, `n` bins. Values beyond the edges belong in the edge bins (Term.fold_overflow)."""
    edges = []
    for k, (v, step, nb) in enumerate(zip(variables, steps, n)):
        x = np.concatenate([np.asarray(f[v], dtype=float) for f in frames if len(f)])
        x = x[np.isfinite(x)]
        nv = len(x)
        if nv == 0:
            raise ValueError(f'auto_edges: no candidates for {v}')
        q_lo = max(quantiles[0], min(min_tail / nv, 0.5))
        q_hi = min(quantiles[1], max(1.0 - min_tail / nv, 0.5))
        lo, hi = np.quantile(x, (q_lo, q_hi))
        lo, hi = np.floor(lo / step) * step, np.ceil(hi / step) * step
        if hi <= lo:
            hi = lo + step
        edges.append(np.round(np.linspace(lo, hi, nb + 1), 10))
    return tuple(edges)


def make_part(term, df, base_col, component, sides, group='model', scale=1.0):
    """One Part of a term (the candidates of `df` that pass the term's cut and fall in its binning)."""
    if term.cut:
        df = df.query(term.cut)
    base = df[base_col].to_numpy(dtype=float) * scale if base_col else np.full(len(df), scale)
    b = term.bin_index(df)
    keep = b >= 0
    return Part(component, df[keep].reset_index(drop=True), base[keep], b[keep], tuple(sides), group)


def histogram(term, df, base_col, scale=1.0):
    """(sum w, sum w^2, raw count) per bin of a term for the candidates of df (a fixed component)."""
    h, w2, raw = np.zeros(term.n_bins), np.zeros(term.n_bins), np.zeros(term.n_bins)
    if df is None or not len(df):
        return h, w2, raw
    if term.cut:
        df = df.query(term.cut)
    b = term.bin_index(df)
    ok = b >= 0
    w = df[base_col].to_numpy(dtype=float)[ok] * scale if base_col else np.full(ok.sum(), scale)
    np.add.at(h, b[ok], w)
    np.add.at(w2, b[ok], w * w)
    np.add.at(raw, b[ok], 1.0)
    return h, w2, raw


def make_parts(term, samples, base_col, scale=1.0):
    """Parts of a term for comb and hadB (the SR scope of the model) from classified samples."""
    return [make_part(term, samples[comp], base_col, comp, sides, scale=scale)
            for comp, sides in COMPONENT_SIDES.items() if samples.get(comp) is not None and len(samples[comp])]


def fixed_histogram(term, samples, base_col, scale=1.0, exclude=tuple(COMPONENT_SIDES)):
    """Sum of every other MC component of a term (fixed), and its raw count."""
    h, raw = np.zeros(term.n_bins), np.zeros(term.n_bins)
    for comp, df in samples.items():
        if comp in exclude:
            continue
        hh, _, rr = histogram(term, df, base_col, scale)
        h += hh
        raw += rr
    return h, raw


def jac_rows_term(parts, weights, t, p, n_rows, group_scale=None):
    """d nu / d c_row of one term (bins x table rows) from its parts (see Objective.jac_rows)."""
    J = np.zeros((t.n_bins, n_rows))
    for part in parts:
        g = 1.0 if group_scale is None else group_scale(part.group, p)
        sw, d1 = weights.side_weights(part.df, p, part.sides, use_c=True)
        sw1, _ = weights.side_weights(part.df, p, part.sides, use_c=False)
        for s_ in part.sides:
            other = d1.copy()
            for s2 in part.sides:
                if s2 != s_:
                    other = other * sw[s2]
            dw = g * part.base * other * sw1[s_]
            rows = part.df[f'{s_}_m_row'].to_numpy(dtype=np.int64)
            ok = rows >= 0
            np.add.at(J, (part.bins[ok], rows[ok]), dw[ok])
    return J


class Objective:
    """nu(theta, c), the deviance and its derivatives for one configuration.

    terms : list of Term; parts : {term name: [Part]}; fixed : {term name: histogram} or {term name: {group:
    histogram}}; fixed_w2 : the same with sum w^2 (MC statistics of the fixed components); raw_mc : {term name:
    raw MC counts of all components (for the fit mask)}; weights : bbbar_model.ModelWeights; fitted : names of the
    fitted parameters (default DEFAULT_FITTED plus every Norm); min_mc : a bin enters the fit if its raw MC count is
    at least this (the tuning script uses 1); theta0 : start values (default bbbar_model.start_params plus the
    Norm starts); norms : list of Norm; mc_stat : Barlow-Beeston-lite (True: bin variance nu + sum w^2).
    """

    def __init__(self, terms, parts, fixed, weights, raw_mc=None, fitted=None, min_mc=1, theta0=None, norms=None,
                 fixed_w2=None, mc_stat=True, no_prior=()):
        self.terms = list(terms)
        self.parts = parts
        self.norms = list(norms or [])
        self.fixed, self.fixed_w2 = {}, {}
        for t in self.terms:
            f = fixed.get(t.name, np.zeros(t.n_bins)) if fixed else np.zeros(t.n_bins)
            self.fixed[t.name] = {k: np.asarray(v, dtype=float) for k, v in f.items()} if isinstance(f, dict) \
                else {'fixed': np.asarray(f, dtype=float)}
            fw = (fixed_w2 or {}).get(t.name, {})
            self.fixed_w2[t.name] = {k: np.asarray(v, dtype=float) for k, v in fw.items()} if isinstance(fw, dict) \
                else {'fixed': np.asarray(fw, dtype=float)}
        self.W = weights
        start = dict(bm.start_params())
        for nm in self.norms:
            start[nm.name] = nm.start
        self.theta0 = dict(start if theta0 is None else theta0)
        self.fitted = list((list(DEFAULT_FITTED) + [nm.name for nm in self.norms]) if fitted is None else fitted)
        self.mc_stat = bool(mc_stat)
        # parameters whose prior is dropped (B4 option; N2 and r_s share one bivariate prior: both or neither)
        self.no_prior = set(no_prior)
        if self.no_prior & set(bm.MVN_PRIOR['names']):
            self.no_prior |= set(bm.MVN_PRIOR['names'])
        self.mask = {}
        for t in self.terms:
            if raw_mc is not None and t.name in raw_mc:
                self.mask[t.name] = np.asarray(raw_mc[t.name]) >= min_mc
            else:
                self.mask[t.name] = self.nu_term(t, self.theta0) > 0
        self.sumw2_groups = {t.name: self._sumw2(t) for t in self.terms}

    # ---------------------------------------------------------------------------------------------
    def params(self, x=None):
        """Parameter dict from a vector of the fitted parameters (None: the start values)."""
        p = dict(self.theta0)
        if x is not None:
            for n, v in zip(self.fitted, x):
                p[n] = float(v)
        return p

    def vector(self, p=None):
        p = self.theta0 if p is None else p
        return np.array([p[n] for n in self.fitted], dtype=float)

    def group_scale(self, group, p):
        s = 1.0
        for nm in self.norms:
            if group in nm.groups:
                s *= nm.scale(p.get(nm.name, nm.start))
        return s

    def event_weights(self, part, p, use_c=True):
        return self.W.event_weight(part.df, p, sides=part.sides, use_c=use_c)

    def nu_group(self, t, p, groups):
        """Prediction of the given groups only."""
        h = np.zeros(t.n_bins)
        for g, f in self.fixed[t.name].items():
            if g in groups:
                h += self.group_scale(g, p) * f
        for part in self.parts.get(t.name, ()):
            if part.group in groups:
                np.add.at(h, part.bins, self.group_scale(part.group, p) * part.base * self.event_weights(part, p))
        return h

    def nu_term(self, t, p):
        h = np.zeros(t.n_bins)
        for g, f in self.fixed[t.name].items():
            h += self.group_scale(g, p) * f
        for part in self.parts.get(t.name, ()):
            np.add.at(h, part.bins, self.group_scale(part.group, p) * part.base * self.event_weights(part, p))
        return h

    def nu(self, p=None):
        """{term: predicted histogram} at the parameters p (dict; default the start values)."""
        p = self.theta0 if p is None else p
        return {t.name: self.nu_term(t, p) for t in self.terms}

    def _sumw2(self, t):
        """MC statistics of a term per group at the start values: sum over candidates of (base x model weight)^2
        (the model weights are frozen at the start values; the group's normalization scales it, see sumw2)."""
        s = {g: np.asarray(f, dtype=float).copy() for g, f in self.fixed_w2[t.name].items()}
        for part in self.parts.get(t.name, ()):
            w = part.base * self.event_weights(part, self.theta0)
            s.setdefault(part.group, np.zeros(t.n_bins))
            np.add.at(s[part.group], part.bins, w * w)
        return s

    def sumw2(self, t, p=None):
        """MC statistics of a term at p: sum over groups of scale^2 x their sum w^2 (start-value model weights)."""
        p = self.theta0 if p is None else p
        s = np.zeros(t.n_bins)
        for g, v in self.sumw2_groups[t.name].items():
            s += self.group_scale(g, p) ** 2 * v
        return s

    def variance(self, t, nu, p=None):
        """Bin variance: nu (Poisson) + sum w^2 (MC statistics, if mc_stat) + (delta nu_norm)^2 per shaped Norm."""
        v = np.asarray(nu, dtype=float).copy()
        p = self.theta0 if p is None else p
        if self.mc_stat:
            v = v + self.sumw2(t, p)
        for nm in self.norms:
            if nm.shape > 0:
                v = v + (nm.shape * self.nu_group(t, p, nm.groups)) ** 2
        return v

    def prior(self, p):
        """-2 ln prior: the M2 priors (without those in no_prior) plus theta^2 per normsys Norm."""
        if self.no_prior:
            p = dict(p)
            for n in self.no_prior:
                if n in bm.PARAMETERS:
                    p[n] = bm.PARAMETERS[n]['start']                 # the prior centre: no penalty
        pen = bm.prior_penalty(p)
        for nm in self.norms:
            if nm.kind == 'normsys':
                pen += p.get(nm.name, 0.0) ** 2
        return pen

    # ---------------------------------------------------------------------------------------------
    def _effective(self, t, nu, data_total=None):
        """nu as entering the deviance: a 'shape' term is scaled to the data total over its mask."""
        if t.kind == 'shape':
            m = self.mask[t.name]
            tot = nu[m].sum()
            target = tot if data_total is None else data_total
            return nu * (target / tot)
        return nu

    def deviance(self, p, data):
        """Poisson deviance over the masked bins of every term (alpha-weighted), with one factor per bin profiled
        in closed form (Barlow-Beeston-lite) whose prior width is the extra variance of `variance` (MC statistics if
        mc_stat, and the Norm shape terms), so that its curvature equals the Fisher information; plus the priors."""
        terms = self.deviance_terms(p, data)
        return sum(terms.values()) + self.prior(p)

    def deviance_terms(self, p, data):
        """{term: alpha x its deviance} (without the priors); inf where a masked bin has nu <= 0."""
        out = {}
        nus = self.nu(p)
        for t in self.terms:
            m = self.mask[t.name]
            n = np.asarray(data[t.name], dtype=float)[m]
            nu = self._effective(t, nus[t.name], n.sum())[m]
            if (nu <= 0).any():
                out[t.name] = np.inf
                continue
            # M6.6 (2026-12-04): written without subtracting numbers of size n, so that the rounding error scales
            # with |mu - n| and not with n (the old form left a noise of ~1e-12 that Minuit's HESSE picked up).
            # g = gamma - 1 is the small root of g^2 + g (1 + nu d2) + (nu - n) d2 = 0 (the profiled
            # Barlow-Beeston-lite factor), mu - n = (nu - n) + g nu, and the Poisson part
            # 2 (mu - n + n ln(n / mu)) = 2 n (x - ln(1 + x)) with x = (mu - n) / n (2 mu for n = 0).
            extra = (self.variance(t, nus[t.name], p) - nus[t.name])[m]   # MC statistics + shape terms
            d2 = np.maximum(extra, 0.0) / nu ** 2                           # >= 0 (rounding can give -0)
            r = nu - n
            A = 1.0 + nu * d2
            g = -2.0 * r * d2 / (A + np.sqrt(np.maximum(A * A - 4.0 * r * d2, 0.0)))
            dm = r + g * nu
            pen = np.where(d2 > 0, g * g / np.where(d2 > 0, d2, 1.0), 0.0)
            pos = n > 0
            x = np.where(pos, dm / np.where(pos, n, 1.0), 0.0)
            pois = np.where(pos, 2.0 * n * (x - np.log1p(x)), 2.0 * (n + dm))
            out[t.name] = t.alpha * float((pois + pen).sum())
        return out

    # ---------------------------------------------------------------------------------------------
    def jac_theta(self, p=None, step=FD_STEP):
        """{term: d nu / d theta} (bins x fitted parameters), central differences."""
        p = self.theta0 if p is None else p
        out = {t.name: np.zeros((t.n_bins, len(self.fitted))) for t in self.terms}
        for j, n in enumerate(self.fitted):
            up, dn = dict(p), dict(p)
            up[n] = up.get(n, 0.0) + step
            dn[n] = dn.get(n, 0.0) - step
            for t in self.terms:
                out[t.name][:, j] = (self.nu_term(t, up) - self.nu_term(t, dn)) / (2 * step)
        return out

    def jac_rows(self, p=None, n_rows=None):
        """{term: d nu / d c_row} (bins x table rows): an event's weight is linear in the c of each of its B
        decays, d w / d c_row = (product of the other sides' weights) x (this side's weight per unit c) x D1."""
        p = self.theta0 if p is None else p
        n_rows = n_rows or len(self.W.model.table)
        return {t.name: jac_rows_term(self.parts.get(t.name, ()), self.W, t, p, n_rows, self.group_scale)
                for t in self.terms}

    def _shape_jac(self, t, nu, J):
        """Jacobian of a 'shape' term (scaled to a fixed total over its mask)."""
        if t.kind != 'shape':
            return J
        m = self.mask[t.name]
        tot = nu[m].sum()
        return J - np.outer(nu, J[m].sum(axis=0)) / tot

    def prior_half_hessian(self, p=None, step=1e-3):
        """1/2 of the Hessian of the prior penalty over the fitted parameters (central differences)."""
        p = self.theta0 if p is None else p
        k = len(self.fitted)
        H = np.zeros((k, k))
        f0 = self.prior(p)

        def at(**d):
            q = dict(p)
            for a, v in d.items():
                q[a] = q.get(a, 0.0) + v
            return self.prior(q)
        for i, a in enumerate(self.fitted):
            for j, b in enumerate(self.fitted[i:], start=i):
                if i == j:
                    H[i, i] = (at(**{a: step}) - 2 * f0 + at(**{a: -step})) / step ** 2
                else:
                    H[i, j] = H[j, i] = (at(**{a: step, b: step}) - at(**{a: step, b: -step})
                                         - at(**{a: -step, b: step}) + at(**{a: -step, b: -step})) / (4 * step ** 2)
        return 0.5 * H

    def fisher_parts(self, p=None, Jt=None, nus=None):
        """Data part of the expected Fisher information, sum_terms alpha J^T V^-1 J over the masked bins
        (Gauss-Newton, Asimov; V = `variance`)."""
        p = self.theta0 if p is None else p
        Jt = self.jac_theta(p) if Jt is None else Jt
        nus = self.nu(p) if nus is None else nus
        K = np.zeros((len(self.fitted), len(self.fitted)))
        for t in self.terms:
            m = self.mask[t.name]
            J = self._shape_jac(t, nus[t.name], Jt[t.name])[m]
            K += t.alpha * J.T @ (J / self.variance(t, nus[t.name], p)[m][:, None])
        return K

    def fisher(self, p=None, Jt=None, nus=None):
        """Expected Fisher information of the fitted parameters: data part + 1/2 Hessian of the priors (the
        covariance of the tuned parameters is its inverse)."""
        return self.fisher_parts(p, Jt, nus) + self.prior_half_hessian(p)

    def fit(self, data, p=None, iters=30, tol=1e-10):
        """Minimize the deviance by Gauss-Newton steps with the bin variance of `variance` (used by the tests and
        the validation refits; the M6 tuning minimizes `deviance` with Minuit)."""
        p = dict(self.theta0 if p is None else p)
        x = self.vector(p)
        for _ in range(iters):
            pp = self.params(x)
            nus = self.nu(pp)
            Jt = self.jac_theta(pp)
            g = np.zeros(len(x))
            for t in self.terms:
                m = self.mask[t.name]
                n = np.asarray(data[t.name], dtype=float)
                nu = self._effective(t, nus[t.name], n[m].sum())
                J = self._shape_jac(t, nus[t.name], Jt[t.name]) * (nu / nus[t.name])[:, None] \
                    if t.kind == 'shape' else Jt[t.name]
                v = self.variance(t, nu, pp)
                g += t.alpha * (J[m].T @ ((n[m] - nu[m]) / v[m]))
            gp = np.zeros(len(x))
            for i, nme in enumerate(self.fitted):
                up, dn = dict(pp), dict(pp)
                up[nme] += 1e-4
                dn[nme] -= 1e-4
                gp[i] = 0.5 * (self.prior(up) - self.prior(dn)) / 2e-4
            F = self.fisher(pp, Jt, nus)
            dx = np.linalg.solve(F, g - gp)
            x = x + dx
            if np.abs(dx).max() < tol:
                break
        return self.params(x)


# ------------------------------------------------------------------------------------------------
# Minuit (M6.2: MIGRAD from the start values, limits, HESSE, MINOS optional; Gauss-Newton restart)
# ------------------------------------------------------------------------------------------------
DEFAULT_LIMITS = {'r_bg': (1e-3, None), 'nu_nonres': (0.0, 1.0)}
GN_EXCLUDED = ('nu_nonres',)       # parameters left at their value in the Gauss-Newton restart


def default_limits(obj):
    lim = {n: DEFAULT_LIMITS[n] for n in obj.fitted if n in DEFAULT_LIMITS}
    for nm in obj.norms:
        if nm.kind == 'free' and nm.name in obj.fitted:
            lim[nm.name] = (1e-3, None)
    return lim


def minuit_fit(obj, data, fixed=(), limits=None, strategy=1, minos=False, start=None):
    """Minimize obj.deviance(p, data) with iminuit (errordef 1: the deviance is -2 ln L). Returns a dict: values,
    errors (HESSE), covariance and correlation (over the free parameters, in obj.fitted order of the free ones), valid,
    edm, deviance, nfcn, minos ({name: (lower, upper)}), restarts, hesse (Minuit's covariance flags: accurate,
    made_posdef, failed)."""
    from iminuit import Minuit
    names = list(obj.fitted)
    p0 = dict(obj.theta0 if start is None else start)
    x0 = [p0[n] for n in names]

    def fcn(*x):
        return obj.deviance(obj.params(np.asarray(x)), data)

    lims = {n: v for n, v in (default_limits(obj) if limits is None else limits).items() if n in names}
    for i, n in enumerate(names):                 # a start on a limit: one step inside (the bounded transform of
        if n in lims and n not in fixed:          # Minuit has no gradient on the limit itself)
            lo, hi = lims[n]
            span = (hi - lo) if (lo is not None and hi is not None) else max(abs(x0[i]), 1.0)
            if lo is not None and x0[i] <= lo:
                x0[i] = lo + 1e-3 * span
            if hi is not None and x0[i] >= hi:
                x0[i] = hi - 1e-3 * span

    def run(x_start, strat):
        m = Minuit(fcn, *x_start, name=names)
        m.errordef = 1.0
        m.strategy = strat
        for n, (lo, hi) in lims.items():
            m.limits[n] = (lo, hi)
        for n in fixed:
            m.fixed[n] = True
        m.migrad()
        return m

    for i, n in enumerate(names):
        if n in fixed:
            x0[i] = p0[n]
    restarts = []
    m = run(x0, strategy)
    if not m.valid:
        restarts.append('strategy 2')
        m = run(list(m.values), 2)
    if not m.valid:
        # Gauss-Newton on the free parameters without those whose prior ends at their value (nu_nonres: the
        # prior's derivatives are infinite there), clipped into the limits; skipped if it does not converge
        import copy as _copy
        sub = _copy.copy(obj)
        sub.fitted = [n for n in names if n not in fixed and n not in GN_EXCLUDED]
        try:
            gn = sub.fit(data, p=obj.params(np.asarray(list(m.values))))
        except (np.linalg.LinAlgError, ValueError):
            gn = None
        if gn is not None and all(np.isfinite(gn[n]) for n in names):
            restarts.append('Gauss-Newton start')
            x1 = []
            for n in names:
                v = p0[n] if n in fixed else gn[n]
                lo, hi = lims.get(n, (None, None))
                if lo is not None:
                    v = max(v, lo + 1e-6)
                if hi is not None:
                    v = min(v, hi - 1e-6)
                x1.append(v)
            m = run(x1, 2)
        else:
            restarts.append('Gauss-Newton start skipped (not finite)')
    m.hesse()
    free = [n for n in names if not m.fixed[n]]
    cov = np.array([[m.covariance[a, b] for b in free] for a in free]) if m.covariance is not None else None
    sd = np.sqrt(np.diag(cov)) if cov is not None else None
    out = dict(values={n: float(m.values[n]) for n in names}, errors={n: float(m.errors[n]) for n in names},
               free=free, covariance=cov, correlation=(cov / np.outer(sd, sd)) if cov is not None else None,
               valid=bool(m.valid), edm=float(m.fmin.edm), deviance=float(m.fval), nfcn=int(m.nfcn),
               minos={}, restarts=restarts,
               hesse=dict(accurate=bool(m.fmin.has_accurate_covar), made_posdef=bool(m.fmin.has_made_posdef_covar),
                          failed=bool(m.fmin.hesse_failed)))
    if minos:
        m.minos()
        out['minos'] = {n: (float(m.merrors[n].lower), float(m.merrors[n].upper)) for n in free if n in m.merrors}
    return out


def poisson_toys(obj, n, seed=20261204, **kw):
    """M6.4: n Poisson toys of the Asimov data set (the prediction at the start values), each fitted with
    minuit_fit; returns a DataFrame of the pulls (value - start) / HESSE error per toy and parameter."""
    rng = np.random.default_rng(seed)
    nu0 = obj.nu(obj.theta0)
    rows = []
    for k in range(n):
        data = {t: rng.poisson(np.clip(v, 0, None)).astype(float) for t, v in nu0.items()}
        r = minuit_fit(obj, data, **kw)
        rows.append(dict(toy=k, valid=r['valid'], **{f'pull_{p}': (r['values'][p] - obj.theta0[p]) / r['errors'][p]
                                                     for p in r['free'] if r['errors'][p] > 0}))
    return pd.DataFrame(rows)

