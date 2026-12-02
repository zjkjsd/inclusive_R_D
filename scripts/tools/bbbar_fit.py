"""The objective of the BBbar tuning, shared by the tuning (M6) and the propagation of the c (M5).

Decision M5.1 (a) of docs/B1_MODEL_CODE_REVIEW.md, section 3.5 (2026-12-02): one function builds the predicted
histograms nu(theta, c) of the tuning regions and the deviance (Poisson, plus the prior penalty of
bbbar_model.prior_penalty); the tuning minimizes it, M5 differentiates the same function.

A configuration is a list of `Term`s (one histogram each: a region, one or two variables with bin edges, a
kind 'poisson' or 'shape' (normalized to the data total, as the nROE term of the tuning script) and a weight
alpha), the fitted parameter names and the parameters held fixed. The inputs of a term are the comb and hadB
candidates (per event: the model acts on them) and the sum of every other MC component as a fixed histogram
(neither the c nor the model parameters act on them).

Units: every weight already includes the base weight of the candidate (PID weights and the MC-to-data scale),
so nu is in expected data events and the Poisson variance is nu (Asimov at the linearization point).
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


@dataclass
class Term:
    name: str                      # e.g. 'CC-comb_e'
    region: str
    variables: tuple               # one or two column names
    edges: tuple                   # matching bin edges
    kind: str = 'poisson'          # 'poisson' or 'shape'
    alpha: float = 1.0             # weight of the term in the deviance
    cut: str = ''                  # optional query applied to the candidates of this term

    @property
    def n_bins(self):
        n = 1
        for e in self.edges:
            n *= len(e) - 1
        return n

    def bin_index(self, df):
        """Flat bin index of every candidate (-1 outside the edges)."""
        idx = np.zeros(len(df), dtype=np.int64)
        ok = np.ones(len(df), dtype=bool)
        for v, e in zip(self.variables, self.edges):
            x = df[v].to_numpy(dtype=float)
            i = np.searchsorted(np.asarray(e, dtype=float), x, side='right') - 1
            ok &= (i >= 0) & (i < len(e) - 1) & np.isfinite(x)
            idx = idx * (len(e) - 1) + np.clip(i, 0, len(e) - 2)
        return np.where(ok, idx, -1)


@dataclass
class Part:
    """The comb or hadB candidates of one term: classified frame, its sides, base weight, bin index."""
    component: str
    df: pd.DataFrame
    base: np.ndarray
    bins: np.ndarray
    sides: tuple = field(default=('D', 'ell'))


def make_parts(term, samples, base_col, scale=1.0):
    """Parts of a term from classified samples {component: DataFrame} (bbbar_model.classify_samples)."""
    parts = []
    for comp, sides in COMPONENT_SIDES.items():
        df = samples.get(comp)
        if df is None or not len(df):
            continue
        if term.cut:
            df = df.query(term.cut)
        base = df[base_col].to_numpy(dtype=float) * scale if base_col else np.full(len(df), scale)
        b = term.bin_index(df)
        keep = b >= 0
        parts.append(Part(comp, df[keep].reset_index(drop=True), base[keep], b[keep], sides))
    return parts


def fixed_histogram(term, samples, base_col, scale=1.0, exclude=tuple(COMPONENT_SIDES)):
    """Sum of every other MC component of a term (fixed in the tuning)."""
    h = np.zeros(term.n_bins)
    raw = np.zeros(term.n_bins)
    for comp, df in samples.items():
        if comp in exclude or df is None or not len(df):
            continue
        if term.cut:
            df = df.query(term.cut)
        b = term.bin_index(df)
        ok = b >= 0
        w = df[base_col].to_numpy(dtype=float)[ok] * scale if base_col else np.full(ok.sum(), scale)
        np.add.at(h, b[ok], w)
        np.add.at(raw, b[ok], 1.0)
    return h, raw


def jac_rows_term(parts, weights, t, p, n_rows):
    """d nu / d c_row of one term (bins x table rows) from its parts (see Objective.jac_rows)."""
    J = np.zeros((t.n_bins, n_rows))
    for part in parts:
        sw, d1 = weights.side_weights(part.df, p, part.sides, use_c=True)
        sw1, _ = weights.side_weights(part.df, p, part.sides, use_c=False)
        for s_ in part.sides:
            other = d1.copy()
            for s2 in part.sides:
                if s2 != s_:
                    other = other * sw[s2]
            dw = part.base * other * sw1[s_]
            rows = part.df[f'{s_}_m_row'].to_numpy(dtype=np.int64)
            ok = rows >= 0
            np.add.at(J, (part.bins[ok], rows[ok]), dw[ok])
    return J


class Objective:
    """nu(theta, c), the deviance and its derivatives for one configuration.

    terms : list of Term; parts : {term name: [Part]}; fixed : {term name: histogram}; raw_mc : {term name:
    raw MC counts of all components (for the fit mask)}; weights : bbbar_model.ModelWeights; fitted : names
    of the fitted parameters (default DEFAULT_FITTED); min_mc : a bin enters the fit if its raw MC count is
    at least this (the tuning script uses 1); theta0 : the start values (bbbar_model.start_params).
    """

    def __init__(self, terms, parts, fixed, weights, raw_mc=None, fitted=None, min_mc=1, theta0=None):
        self.terms = list(terms)
        self.parts = parts
        self.fixed = {t.name: np.asarray(fixed.get(t.name, np.zeros(t.n_bins)), dtype=float) for t in self.terms}
        self.W = weights
        self.fitted = list(DEFAULT_FITTED if fitted is None else fitted)
        self.theta0 = dict(bm.start_params() if theta0 is None else theta0)
        self.mask = {}
        for t in self.terms:
            if raw_mc is not None and t.name in raw_mc:
                self.mask[t.name] = np.asarray(raw_mc[t.name]) >= min_mc
            else:
                self.mask[t.name] = self.nu_term(t, self.theta0) > 0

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

    def event_weights(self, part, p, use_c=True):
        return self.W.event_weight(part.df, p, sides=part.sides, use_c=use_c)

    def nu_term(self, t, p):
        h = self.fixed[t.name].copy()
        for part in self.parts.get(t.name, ()):
            np.add.at(h, part.bins, part.base * self.event_weights(part, p))
        return h

    def nu(self, p=None):
        """{term: predicted histogram} at the parameters p (dict; default the start values)."""
        p = self.theta0 if p is None else p
        return {t.name: self.nu_term(t, p) for t in self.terms}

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
        """Poisson deviance over the masked bins of every term (alpha-weighted) plus the prior penalty."""
        d = 0.0
        nus = self.nu(p)
        for t in self.terms:
            m = self.mask[t.name]
            n = np.asarray(data[t.name], dtype=float)[m]
            nu = self._effective(t, nus[t.name], n.sum())[m]
            if (nu <= 0).any():
                return np.inf
            with np.errstate(divide='ignore', invalid='ignore'):
                ln = np.where(n > 0, n * np.log(n / nu), 0.0)
            d += t.alpha * 2.0 * float((nu - n + ln).sum())
        return d + bm.prior_penalty(p)

    # ---------------------------------------------------------------------------------------------
    def jac_theta(self, p=None, step=FD_STEP):
        """{term: d nu / d theta} (bins x fitted parameters), central differences on the event weights."""
        p = self.theta0 if p is None else p
        out = {t.name: np.zeros((t.n_bins, len(self.fitted))) for t in self.terms}
        for j, n in enumerate(self.fitted):
            up, dn = dict(p), dict(p)
            up[n] += step
            dn[n] -= step
            for t in self.terms:
                out[t.name][:, j] = (self.nu_term(t, up) - self.nu_term(t, dn)) / (2 * step)
        return out

    def jac_rows(self, p=None, n_rows=None):
        """{term: d nu / d c_row} (bins x table rows): an event's weight is linear in the c of each of its B
        decays, d w / d c_row = (product of the other sides' weights) x (this side's weight per unit c) x D1."""
        p = self.theta0 if p is None else p
        n_rows = n_rows or len(self.W.model.table)
        return {t.name: jac_rows_term(self.parts.get(t.name, ()), self.W, t, p, n_rows) for t in self.terms}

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
        f0 = bm.prior_penalty(p)
        for i, a in enumerate(self.fitted):
            for j, b in enumerate(self.fitted[i:], start=i):
                if i == j:
                    up, dn = dict(p), dict(p)
                    up[a] += step
                    dn[a] -= step
                    H[i, i] = (bm.prior_penalty(up) - 2 * f0 + bm.prior_penalty(dn)) / step ** 2
                else:
                    pp, pm_, mp, mm = dict(p), dict(p), dict(p), dict(p)
                    pp[a] += step; pp[b] += step
                    pm_[a] += step; pm_[b] -= step
                    mp[a] -= step; mp[b] += step
                    mm[a] -= step; mm[b] -= step
                    H[i, j] = H[j, i] = (bm.prior_penalty(pp) - bm.prior_penalty(pm_) - bm.prior_penalty(mp)
                                         + bm.prior_penalty(mm)) / (4 * step ** 2)
        return 0.5 * H

    def fisher_parts(self, p=None, Jt=None, nus=None):
        """Data part of the expected Fisher information, sum_terms alpha J^T V^-1 J over the masked bins
        (Gauss-Newton; V = nu, Asimov), and the per-term pieces needed by M5."""
        p = self.theta0 if p is None else p
        Jt = self.jac_theta(p) if Jt is None else Jt
        nus = self.nu(p) if nus is None else nus
        K = np.zeros((len(self.fitted), len(self.fitted)))
        for t in self.terms:
            m = self.mask[t.name]
            J = self._shape_jac(t, nus[t.name], Jt[t.name])[m]
            K += t.alpha * J.T @ (J / nus[t.name][m][:, None])
        return K

    def fisher(self, p=None, Jt=None, nus=None):
        """Expected Fisher information of the fitted parameters: data part + 1/2 Hessian of the prior penalty
        (the covariance of the tuned parameters is its inverse)."""
        return self.fisher_parts(p, Jt, nus) + self.prior_half_hessian(p)

    def fit(self, data, p=None, iters=30, tol=1e-10):
        """Minimize the deviance by Gauss-Newton steps (used by the tests and the validation refits)."""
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
                g += t.alpha * (J[m].T @ ((n[m] - nu[m]) / nu[m]))
            # prior gradient (1/2 of the penalty's)
            gp = np.zeros(len(x))
            for i, nme in enumerate(self.fitted):
                up, dn = dict(pp), dict(pp)
                up[nme] += 1e-4
                dn[nme] -= 1e-4
                gp[i] = 0.5 * (bm.prior_penalty(up) - bm.prior_penalty(dn)) / 2e-4
            F = self.fisher(pp, Jt, nus)
            dx = np.linalg.solve(F, g - gp)
            x = x + dx
            if np.abs(dx).max() < tol:
                break
        return self.params(x)
