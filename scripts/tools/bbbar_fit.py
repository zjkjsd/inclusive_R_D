"""The objective of the BBbar tuning, shared by the tuning (M6) and the propagation of the c (M5).

Decision M5.1 (a) (docs/details/BBBAR_FIT.md, section 9.2; record: docs/details/DECISIONS_LOG.md, M5.1, 2026-12-02): one function builds the predicted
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
# nu_nonres and pd_p0 fixed by default (pd_p0 is not identifiable at pd_A = 0; B4-pD-form, 2026-12-08); the free
# p*_D bins only with the tuning's --pd-form bins (B4-pD-bins, 2026-12-09)
# and the power form only with --pd-form power (B4-pD-power, 2026-12-09), the physics form only with --pd-form mx
# (B4-pD-mx, 2026-12-09); k_pv only with the tuning's --pv-up (b6-dplus, 2026-12-21)
DEFAULT_FITTED = tuple(n for n in bm.PARAMETERS
                       if n not in ('nu_nonres', 'pd_p0') + bm.PD_BIN_PARAMS + bm.PD_POWER_PARAMS + bm.PD_MX_PARAMS +
                       (bm.PV_PARAM, bm.DPUP_PARAM))
MODEL_CACHE = 4                    # model-parameter points whose Part histograms are kept (Objective.part_hists)
FD_STEP = 1e-3                     # finite-difference step of the parameter derivatives (absolute)
# fake-D p*_D tilt (wcsb-tilt, user 2026-12-18): an optional linear p*_D factor 1 + t (x - TILT_P0) on the BB fake D
# of each region and channel, x = D_CMS_p clipped to [0, TILT_X_MAX]; t is a free 'coef' Norm bounded to
# +-TILT_BOUND (the factor stays >= 0.04 over the clipped range). Built as a twin Part of each fake-D Part with
# base x (x - TILT_P0) in the group <fakeD group> + TILT_SUFFIX: nu = s (H0 + t H1), exact per event in any binning.
TILT_COL, TILT_P0, TILT_X_MAX, TILT_BOUND, TILT_SUFFIX = (bm.TILT_COL, bm.TILT_P0, bm.TILT_X_MAX, bm.TILT_BOUND,
                                                         bm.TILT_SUFFIX)
WIN_SUFFIX = bm.WIN_SUFFIX       # fdwin study (user 2026-12-20): window-only fake-D group suffix (bbbar_io)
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
    _prep: object = field(default=None, repr=False, compare=False)
    twin: object = field(default=None, repr=False, compare=False)   # tilt Part: shares the base Part's arrays

    def prepared(self, weights):
        """The model-weight arrays of the candidates (ModelWeights.prepare), built once (S1 speed-up, 2026-12-08)."""
        if self.twin is not None:
            return self.twin.prepared(weights)
        if self._prep is None or self._prep[0] is not weights:
            self._prep = (weights, weights.prepare(self.df, self.sides))
        return self._prep[1]


tilt_x = bm.tilt_x


def tilt_part(part):
    """The tilt twin of a fake-D Part: same candidates, base x (x - TILT_P0), group + TILT_SUFFIX (wcsb-tilt)."""
    return Part(part.component, part.df, part.base * tilt_x(part.df), part.bins, part.sides,
                part.group + TILT_SUFFIX, twin=part)


@dataclass
class Norm:
    """A normalization parameter of the groups it names: 'free' (value = scale, start 1, no prior), 'normsys'
    (value theta, start 0, prior theta^2, scale 1 + width theta: linear, so 1 sigma is exactly the width) or 'coef'
    (value t, start 0, no prior, scale t: the coefficient of a tilt group, wcsb-tilt 2026-12-18);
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
        if self.kind in ('free', 'coef'):
            return x
        return max(1.0 + self.width * x, 1e-6)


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
    # only the columns the model weights read (S1, 2026-12-08: a Part no longer copies every ntuple column)
    cols = [c for c in bm.model_columns(sides) if c in df]
    return Part(component, df.loc[keep, cols].reset_index(drop=True), base[keep], b[keep], tuple(sides), group)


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
        prep = part.prepared(weights)
        sw, d1 = weights.side_weights_prepared(prep, p, use_c=True)
        sw1, _ = weights.side_weights_prepared(prep, p, use_c=False)
        for s_ in part.sides:
            other = d1.copy()
            for s2 in part.sides:
                if s2 != s_:
                    other = other * sw[s2]
            dw = g * part.base * other * sw1[s_]
            rows = prep.side[s_].row.astype(np.int64)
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
    Norm starts); start_over : start values replacing the defaults (ignored with theta0); norms : list of Norm; mc_stat : Barlow-Beeston-lite (True: bin variance nu + sum w^2).
    """

    def __init__(self, terms, parts, fixed, weights, raw_mc=None, fitted=None, min_mc=1, theta0=None, norms=None,
                 fixed_w2=None, mc_stat=True, no_prior=(), start_over=None):
        self.terms = list(terms)
        self.parts = parts
        self.norms = list(norms or [])
        self._norm_names = frozenset(nm.name for nm in self.norms)
        self._cache = {}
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
        start.update(start_over or {})                  # e.g. pd_A != 0 when pd_p0 is free (B4-pA-start, 2026-12-09)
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
        # the estimator minuit_fit minimizes (bb-bias / quasi-likelihood, user 2026-12-16): 'deviance' (the profiled
        # Barlow-Beeston-lite deviance, the tunings before 2026-12-16) or 'quasi' (sum (n - nu)^2 / V with the bin
        # variance V held at a point, iterated; see quasi_terms); the tuning JSON records it (config 'estimator')
        self.estimator = 'deviance'
        self._qv = None                                  # {term: V} held by freeze_variance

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
        return self.W.event_weight_prepared(part.prepared(self.W), p, use_c=use_c)

    def invalidate(self):
        """Forget the cached Part arrays and histograms: needed after a Part's candidate frame is changed in place
        (the M5 code copies Parts instead, bbbar_toys._shift_parts)."""
        self._cache.clear()
        for ps in self.parts.values():
            for part in ps:
                part._prep = None

    def _model_key(self, p):
        """The parameters the model weights depend on (every parameter but the Norms)."""
        norms = self._norm_names
        return tuple(sorted((k, float(v)) for k, v in p.items() if k not in norms))

    def part_hists(self, t, p):
        """[sum of base x model weight per bin] of every Part of term t at p, without the group scales. Cached over
        the last MODEL_CACHE model-parameter points: a step in a Norm only rescales these (S1 speed-up, 2026-12-08:
        16 of the ~40 free parameters of the tuning are Norms, and Minuit's gradient steps them one by one)."""
        key = self._model_key(p)
        hit = self._cache.get(key)
        if hit is None:
            hit = {}
            if len(self._cache) >= MODEL_CACHE:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = hit
        else:
            self._cache[key] = self._cache.pop(key)          # most recently used last
        if t.name not in hit:
            ew = {}                                   # a tilt twin reuses its base Part's event weights (wcsb-tilt)
            out = []
            for part in self.parts.get(t.name, ()):
                key = id(part.twin if part.twin is not None else part)
                if key not in ew:
                    ew[key] = self.event_weights(part, p)
                out.append(np.bincount(part.bins, weights=part.base * ew[key], minlength=t.n_bins))
            hit[t.name] = out
        return hit[t.name]

    def nu_group(self, t, p, groups):
        """Prediction of the given groups only."""
        h = np.zeros(t.n_bins)
        for g, f in self.fixed[t.name].items():
            if g in groups:
                h += self.group_scale(g, p) * f
        for part, hp in zip(self.parts.get(t.name, ()), self.part_hists(t, p)):
            if part.group in groups:
                h += self.group_scale(part.group, p) * hp
        return h

    def nu_term(self, t, p):
        h = np.zeros(t.n_bins)
        for g, f in self.fixed[t.name].items():
            h += self.group_scale(g, p) * f
        for part, hp in zip(self.parts.get(t.name, ()), self.part_hists(t, p)):
            h += self.group_scale(part.group, p) * hp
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
            if part.twin is not None:                 # a tilt twin: MC statistics from its base Part only (wcsb-tilt)
                continue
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

    def _bound_side(self, at, n, step):
        """0 if the prior is finite at `at` +- step in n; -1 / +1 if only the side below / above is (a hard prior
        bound just above / below, e.g. nu_nonres at its upper bound 1); None if neither (or not finite at `at`)."""
        def f(d):
            q = dict(at)
            q[n] += d
            return self.prior(q)
        fin = [np.isfinite(f(d)) for d in (-2 * step, -step, 0.0, step, 2 * step)]
        if not fin[2]:
            return None
        if fin[1] and fin[3]:
            return 0
        if fin[0] and fin[1]:
            return -1
        if fin[3] and fin[4]:
            return 1
        return None

    def log_prior_names(self):
        """The fitted parameters with a log-normal prior (r_bg): the toys tilt and draw their prior in ln x
        (lognormal-tilt, user 2026-12-16)."""
        return {n for n in self.fitted if bm.PARAMETERS.get(n, {}).get('prior', ('free',))[0] == 'lognormal'
                and n not in self.no_prior}

    @staticmethod
    def _move(q, n, d, logs):
        """q with parameter n moved by d: x + d, or x exp(d) for n in logs (a step in ln x)."""
        q = dict(q)
        q[n] = q[n] * np.exp(d) if n in logs else q[n] + d
        return q

    def recentre_prior(self, at=None, step=1e-4, shift=None, inside=False, log_priors=False):
        """Tilt the prior so that its gradient over the fitted parameters vanishes at `at` (default theta0): the
        penalty minus its tangent plane there. For a Gaussian prior this moves the centre to `at`; the Hessian is
        unchanged for every prior kind. Used by the M5 validation refits at the tuned point (5b-relin-run,
        2026-12-13), so that the Asimov refit returns `at`. shift {name: u}: an extra linear term -2 u (p - at),
        which moves the minimum of a quadratic prior by A^-1 u (A = prior_half_hessian); the toys draw u ~ N(0, A)
        to randomize the prior measurements (V1 toys, 2026-12-13). Parameters on a hard prior bound (a one-sided
        difference is infinite, e.g. nu_nonres at its limit) get no tilt, unless inside: then the derivative from
        the inside of the bound (one-sided, second order) is used, so the toys' prior of nu_nonres at its bound 1 is
        centred on the truth like every other prior (nu-bound, user 2026-12-16; without it the half-Gaussian centred
        at 0 pulled every toy down, qlfix-run-1216). log_priors (the toys; lognormal-tilt, user 2026-12-16): a
        log-normal prior (r_bg) is tilted and shifted in ln x, -(g + 2 u)(ln p - ln at) with g its gradient in ln x,
        so the toy prior stays a log-normal (its measurement drawn in log space) and is bounded; a line in x is
        not: (ln x)^2 grows more slowly than any line, and the toy fit could run r_bg to infinity. The default
        (linear in x) is unchanged for 5b. Call with at=False to undo."""
        self._prior_tilt = None
        if at is False:
            return
        at = dict(self.theta0 if at is None else at)
        logs = self.log_prior_names() if log_priors else set()
        g = {}
        for n in self.fitted:
            up, dn = self._move(at, n, step, logs), self._move(at, n, -step, logs)
            fu, fd = self.prior(up), self.prior(dn)
            if np.isfinite(fu) and np.isfinite(fd):
                g[n] = (fu - fd) / (2 * step)
            elif inside and self._bound_side(at, n, step) in (-1, 1):
                sd = self._bound_side(at, n, step)
                q1, q2 = dict(at), dict(at)
                q1[n] += sd * step
                q2[n] += 2 * sd * step
                g[n] = sd * (-3 * self.prior(at) + 4 * self.prior(q1) - self.prior(q2)) / (2 * step)
            else:
                continue
            g[n] += 2.0 * float((shift or {}).get(n, 0.0))
        self._prior_tilt = (at, g, logs)

    def toy_prior_shift(self, rng, at=None, H=None, inside=False, log_priors=False):
        """{name: u} with u ~ N(0, A), A = prior_half_hessian at `at` over the fitted parameters with a finite,
        non-zero prior curvature (free parameters and those on a hard bound get 0): for recentre_prior(shift=...).
        u = L z with L the Cholesky factor of A (unique, so a toy's draw does not depend on rounding in A; an eigen
        basis is not unique where priors share a curvature). H: a precomputed prior_half_hessian(at) (toys_at
        computes it once, without a tilt). inside: a parameter on a hard prior bound is drawn too, with the
        curvature from the inside (prior_half_hessian(inside=True); nu-bound, 2026-12-16). log_priors: u of a
        log-normal prior is in ln x (prior_half_hessian(log_priors=True); lognormal-tilt, 2026-12-16)."""
        at = dict(self.theta0 if at is None else at)
        if H is None:
            tilt, self._prior_tilt = getattr(self, '_prior_tilt', None), None
            try:
                H = self.prior_half_hessian(at, inside=inside, log_priors=log_priors)
            finally:
                self._prior_tilt = tilt
        d = np.diag(H)
        idx = np.where(np.isfinite(d) & (np.abs(d) > 0))[0]
        if len(idx) and not np.isfinite(H[np.ix_(idx, idx)]).all():
            raise ValueError('toy_prior_shift: non-finite prior curvature between finite parameters')
        u = np.zeros(len(self.fitted))
        if len(idx):
            A = 0.5 * (H[np.ix_(idx, idx)] + H[np.ix_(idx, idx)].T)
            A = np.round(A, 9)                       # finite-difference noise (1e-11) out: the same A every call
            z = rng.standard_normal(len(idx))
            try:
                u[idx] = np.linalg.cholesky(A) @ z
            except np.linalg.LinAlgError:
                raise ValueError('toy_prior_shift: the prior curvature is not positive definite over the '
                                 f'constrained parameters {[self.fitted[i] for i in idx]}')
        return {n: float(u[i]) for i, n in enumerate(self.fitted)}

    def prior(self, p):
        """-2 ln prior: the M2 priors (without those in no_prior) plus theta^2 per normsys Norm (minus the tangent
        plane of recentre_prior, if set). A parameter with zero tilt adds nothing; a non-finite value (Minuit trying
        an infinite parameter in a toy fit) gives inf, so the fit is pushed back instead of seeing NaN (as
        deviance_terms; toy-fluct, 2026-12-14)."""
        tilt = getattr(self, '_prior_tilt', None)
        with np.errstate(all='ignore'):                  # non-finite results are caught below
            val = self._prior_raw(p)
            if tilt is not None:
                at, g, logs = tilt
                val = val - sum(gn * ((np.log(p[n]) - np.log(at[n])) if n in logs else (p[n] - at[n]))
                                for n, gn in g.items() if gn != 0)
        return val if np.isfinite(val) else np.inf

    def _prior_raw(self, p):
        if self.no_prior:
            p = dict(p)
            for n in self.no_prior:
                if n in bm.PARAMETERS:
                    p[n] = bm.prior_centre(n)                        # the prior centre: no penalty
        pen = bm.prior_penalty(p, free=self.fitted)      # k_pv held off (at 0) adds no prior (FIT_ONLY_PRIORS)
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

    def freeze_variance(self, p, data):
        """Hold the bin variance V = `variance` at p (the prediction of a 'shape' term scaled to the data total, as in
        gn_step) for quasi_terms; returns {term: V}."""
        nus = self.nu(p)
        qv = {}
        with np.errstate(all='ignore'):
            for t in self.terms:
                m = self.mask[t.name]
                n = np.asarray(data[t.name], dtype=float)
                nu = self._effective(t, nus[t.name], n[m].sum())
                v = np.asarray(self.variance(t, nu, p), dtype=float)
                qv[t.name] = np.where(np.isfinite(v) & (v > 0), v, np.inf)   # a bin without variance adds nothing
        self._qv = qv
        return qv

    def quasi_terms(self, p, data):
        """{term: alpha x sum over the masked bins of (n - nu)^2 / V} with V held by freeze_variance (bb-bias,
        quasi-likelihood, user 2026-12-16). Its gradient is -2 alpha sum J (n - nu) / V: at the point where V is
        held equal to V(theta) (minuit_fit iterates to it) the fitted parameters solve sum J (n - nu) / V(theta) =
        1/2 prior gradient, whose data part has mean zero at the true parameters for any V(theta) when the
        templates are exact (MC statistical fluctuation of the templates themselves, which enters nu and J together,
        is not removed: mc-template-bias, review 2026-12-16; the V1 toys do not fluctuate nu and J) (the profiled
        deviance's gradient does not: the fit then raises the normalizations that carry extra variance, bb-bias,
        2026-12-15). inf where a masked bin has nu <= 0 or the value is not finite, as deviance_terms."""
        if self._qv is None:
            raise ValueError('quasi_terms: call freeze_variance first')
        out = {}
        with np.errstate(all='ignore'):
            nus = self.nu(p)
            for t in self.terms:
                m = self.mask[t.name]
                n = np.asarray(data[t.name], dtype=float)[m]
                nu = self._effective(t, nus[t.name], n.sum())[m]
                if (nu <= 0).any() or not np.isfinite(nu).all():
                    out[t.name] = np.inf
                    continue
                val = t.alpha * float(((n - nu) ** 2 / self._qv[t.name][m]).sum())
                out[t.name] = val if np.isfinite(val) else np.inf
        return out

    def objective(self, p, data):
        """What minuit_fit minimizes: the deviance (estimator 'deviance') or the quasi-likelihood sum (estimator
        'quasi', V held by freeze_variance), plus the priors."""
        if self.estimator == 'quasi':
            return sum(self.quasi_terms(p, data).values()) + self.prior(p)
        return self.deviance(p, data)

    def deviance_terms(self, p, data):
        """{term: alpha x its deviance} (without the priors); inf where a masked bin has nu <= 0 or where the term
        is not finite (weights, variance or Barlow-Beeston width over/underflowed at extreme parameters: the fit is
        pushed back instead of seeing NaN; the floating-point warnings of such points are not raised; slope-norm,
        2026-12-13). Finite terms are computed exactly as before."""
        out = {}
        with np.errstate(all='ignore'):                  # non-finite results are caught below
            nus = self.nu(p)
            for t in self.terms:
                m = self.mask[t.name]
                n = np.asarray(data[t.name], dtype=float)[m]
                nu = self._effective(t, nus[t.name], n.sum())[m]
                if (nu <= 0).any() or not np.isfinite(nu).all():
                    out[t.name] = np.inf
                    continue
                extra = (self.variance(t, nus[t.name], p) - nus[t.name])[m]   # MC statistics + shape terms
                # M6.6 (2026-12-04): written without subtracting numbers of size n, so that the rounding error
                # scales with |mu - n| and not with n (the old form left a noise of ~1e-12 that Minuit's HESSE
                # picked up). g = gamma - 1 is the small root of g^2 + g (1 + nu d2) + (nu - n) d2 = 0 (the
                # profiled Barlow-Beeston-lite factor), mu - n = (nu - n) + g nu, and the Poisson part
                # 2 (mu - n + n ln(n / mu)) = 2 n (x - ln(1 + x)) with x = (mu - n) / n (2 mu for n = 0).
                d2 = np.maximum(extra, 0.0) / nu ** 2                       # >= 0 (rounding can give -0)
                r = nu - n
                A = 1.0 + nu * d2
                g = -2.0 * r * d2 / (A + np.sqrt(np.maximum(A * A - 4.0 * r * d2, 0.0)))
                dm = r + g * nu
                pen = np.where(d2 > 0, g * g / np.where(d2 > 0, d2, 1.0), 0.0)
                pos = n > 0
                x = np.where(pos, dm / np.where(pos, n, 1.0), 0.0)
                pois = np.where(pos, 2.0 * n * (x - np.log1p(x)), 2.0 * (n + dm))
                val = t.alpha * float((pois + pen).sum())
                out[t.name] = val if np.isfinite(val) else np.inf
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

    def prior_half_hessian(self, p=None, step=1e-3, inside=False, log_priors=False):
        """1/2 of the Hessian of the prior penalty over the fitted parameters (central differences). A parameter on
        a hard bound of its prior (e.g. nu_nonres = 0, half-Gauss) gets a non-finite row on purpose (inf - inf, no
        warning): toy_prior_shift leaves it out of the draw. inside (the toys only; nu-bound, 2026-12-16): such a
        parameter gets one-sided differences from the inside of its bound instead, so it is drawn like the others.
        log_priors (the toys; lognormal-tilt, 2026-12-16): the rows of a log-normal prior are in ln x. The
        default stays as it was (5b, fisher)."""
        p = self.theta0 if p is None else p
        k = len(self.fitted)
        H = np.zeros((k, k))
        f0 = self.prior(p)
        side = {}
        if inside:
            side = {a: sd for a in self.fitted if (sd := self._bound_side(p, a, step)) in (-1, 1)}

        logs = self.log_prior_names() if log_priors else set()

        def at(**d):
            q = dict(p)
            for a, v in d.items():
                q = self._move(q, a, v, logs)
            return self.prior(q)
        with np.errstate(invalid='ignore', over='ignore'):
            for i, a in enumerate(self.fitted):
                for j, b in enumerate(self.fitted[i:], start=i):
                    if a in side or b in side:
                        H[i, j] = H[j, i] = self._one_sided_second(at, a, b, side, step, f0)
                        continue
                    if i == j:
                        H[i, i] = (at(**{a: step}) - 2 * f0 + at(**{a: -step})) / step ** 2
                    else:
                        H[i, j] = H[j, i] = (at(**{a: step, b: step}) - at(**{a: step, b: -step})
                                             - at(**{a: -step, b: step}) + at(**{a: -step, b: -step})) / (4 * step ** 2)
        return 0.5 * H

    @staticmethod
    def _one_sided_second(at, a, b, side, h, f0):
        """d2 f / da db with one-sided (inside) differences along a parameter in `side` (its sign) and central ones
        along the others (prior_half_hessian(inside=True)); `at` evaluates the prior at offsets."""
        if a == b:
            s = side[a]
            return (f0 - 2 * at(**{a: s * h}) + at(**{a: 2 * s * h})) / h ** 2
        if a in side and b in side:
            sa, sb = side[a], side[b]
            return (at(**{a: sa * h, b: sb * h}) - at(**{a: sa * h}) - at(**{b: sb * h}) + f0) / (sa * sb * h ** 2)
        if b in side:
            a, b = b, a
        s = side[a]
        return ((at(**{a: s * h, b: h}) - at(**{a: s * h, b: -h})) - (at(**{b: h}) - at(**{b: -h}))) / (s * h * 2 * h)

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

    def gn_step(self, x, data):
        """One Gauss-Newton step dx at the fitted-parameter vector x (bin variance of `variance`, priors included)."""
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
        return np.linalg.solve(F, g - gp)

    def fit(self, data, p=None, iters=30, tol=1e-10):
        """Minimize the deviance by Gauss-Newton steps with the bin variance of `variance` (used by the tests and
        the validation refits; the M6 tuning minimizes `deviance` with Minuit)."""
        p = dict(self.theta0 if p is None else p)
        x = self.vector(p)
        for _ in range(iters):
            dx = self.gn_step(x, data)
            x = x + dx
            if np.abs(dx).max() < tol:
                break
        return self.params(x)

    def nonpositive_bins(self, p):
        """{term: [bin indices]} of the fitted bins whose prediction is <= 0 at p (M6.7 d1: such a bin makes its
        term's deviance infinite)."""
        nus = self.nu(p)
        out = {}
        for t in self.terms:
            b = np.flatnonzero(self.mask[t.name] & (nus[t.name] <= 0))
            if len(b):
                out[t.name] = [int(i) for i in b]
        return out


# ------------------------------------------------------------------------------------------------
# Minuit (M6.2: MIGRAD from the start values, limits, HESSE, MINOS optional; Gauss-Newton restart)
# M6.7 (2026-12-04): physical limits (a1), every attempt recorded and the best kept (b1), a safe Gauss-Newton restart
# and SIMPLEX -> MIGRAD as the last try (c1), bins with nu <= 0 named (d1), nu_nonres in two stages (f1)
# ------------------------------------------------------------------------------------------------
GN_EXCLUDED = ('nu_nonres',)       # parameters left at their value in the Gauss-Newton restart
TWO_STAGE = ('nu_nonres',)         # M6.7 f1: fitted first fixed at the start value (its boundary), then freed
LIMIT_MARGIN = 1e-3                # an open physical bound is moved this far inside (absolute)
POSITIVE = ('N1', 'N2', 'r_s', 'r_SL', 'r_bg')


def physical_limits(W, margin=LIMIT_MARGIN):
    """M6.7 a1: the parameter ranges in which every event weight of the model is >= 0, from the constants of the
    ModelWeights W (docs/details/BBBAR_FIT.md, section 5.2; record: docs/details/DECISIONS_LOG.md, M6.7); open bounds are moved `margin` inside.
    theta: direct lines x (1 + theta), the rest x (1 - theta S_d/S_r); eps: 1 - eps and 1 + eps R; k_dds: gap D lines
    x (1 + 0.5 k), D* lines x (1 - k S_D/(2 S_D*)); s_gap: 1 + s (w - 1) over the gap-shape maps; k_d1: w2 >= 0 and
    w3 >= 0; k_etapipi: [0, 1.6), the c = 0 B+ pi pi gap rows go negative for any k < 0 and the eta rows for
    k > 2 (1 - 0.200 nu_nonres), so 1.6 keeps them >= 0 for every nu_nonres (decided 2026-12-05); a: no bound (weights stay
    positive); N1, N2, r_s, r_SL, r_bg > 0; nu_nonres [0, 1] (its prior's support); pd_A < 1, pd_p0 > 0, pd_f_i > 0;
    k_pv (-1, 1/max R_pv) (b6-dplus); the study factor k_dpup (bm.DPUP_MIN, bm.DPUP_MAX) (b6-dplus-diag)."""
    lim = {n: (margin, None) for n in POSITIVE}
    tr = np.asarray(W.theta_ratio, dtype=float)
    lim['theta'] = (-1.0 + margin, (1.0 / tr.max() - margin) if (tr > 0).any() else None)
    lim['eps'] = (-1.0 / max(W.R.values()) + margin, 1.0 - margin)
    gap = np.isin(W.model.table['m_class'].to_numpy(), bm.GAP_CLASSES)
    dd = np.asarray(W.gap_dd, dtype=float)[gap]
    lim['k_dds'] = (-1.0 / dd[dd > 0].max() + margin if (dd > 0).any() else None,
                    1.0 / (-dd[dd < 0]).max() - margin if (dd < 0).any() else None)
    ratios = np.concatenate([np.asarray(m[v]['ratio'], dtype=float) for m in W.gap_maps.values() for v in m
                             if isinstance(m[v], dict) and 'ratio' in m[v]]) \
        if W.gap_maps else np.array([1.0])
    lim['s_gap'] = (-1.0 / (ratios.max() - 1.0) + margin if ratios.max() > 1 else None,
                    1.0 / (1.0 - ratios.min()) - margin if ratios.min() < 1 else None)
    a2, b2 = bm.D1_BF_2BODY_TARGET / bm.D1_BF_2BODY, bm.D1_SIGMA_2BODY     # w2 = a2 + b2 k; w3 >= 0: w2 <= 1/BF2
    lim['k_d1'] = (-a2 / b2 + margin, (1.0 / bm.D1_BF_2BODY - a2) / b2 - margin)
    # k_etapipi: eta rows c (1 - k/2) - nu c moved/S_eta >= 0 for every nu_nonres in [0, 1]: k <= 2 (1 - max moved/S_eta)
    # (M6.7 finding, decided 2026-12-05: 1.6 instead of 2)
    t = W.model.table
    eta = t['m_class'].to_numpy() == 'sl_gap_eta'
    c = np.nan_to_num(t['c'].to_numpy(dtype=float), nan=1.0)
    ok = eta & (c > 0)
    moved = float((-np.asarray(W.gap_add_nonres)[ok] / c[ok]).max()) if ok.any() else 0.0
    lim['k_etapipi'] = (0.0, 2.0 * (1.0 - max(moved, 0.0)) - margin)
    lim['nu_nonres'] = (0.0, 1.0)
    # p*_D factor 1 - A exp(-p/p0) >= 0 for every p >= 0: A <= 1 (no lower bound); p0 > 0 (B4-pD-form)
    lim['pd_A'] = (None, 1.0 - margin)
    lim['pd_p0'] = (margin, None)
    for n in bm.PD_BIN_PARAMS:                                   # free p*_D bins: f_i > 0
        lim[n] = (margin, None)
    # k_pv (b6-dplus, 2026-12-21): P decays x (1 + k) > 0, V decays x (1 - k R_pv) > 0 for both |B|
    if getattr(W, 'pv_R', None):
        lim[bm.PV_PARAM] = (-1.0 + margin, 1.0 / max(W.pv_R.values()) - margin)
    lim[bm.DPUP_PARAM] = (bm.DPUP_MIN, bm.DPUP_MAX)
    return lim


def default_limits(obj):
    """Physical limits of the fitted model parameters (M6.7 a1) and > 0 for the free normalizations."""
    phys = physical_limits(obj.W)
    lim = {n: phys[n] for n in obj.fitted if n in phys}
    for nm in obj.norms:
        if nm.kind == 'free' and nm.name in obj.fitted:
            lim[nm.name] = (LIMIT_MARGIN, None)
        if nm.kind == 'coef' and nm.name in obj.fitted:
            lim[nm.name] = (-TILT_BOUND, TILT_BOUND)
    return lim


def _clip(v, lo, hi, step):
    if lo is not None and v <= lo:
        v = lo + step
    if hi is not None and v >= hi:
        v = hi - step
    return v


def safe_gauss_newton(obj, data, p, names, limits, iters=30, tol=1e-8, halvings=20):
    """M6.7 c1: Gauss-Newton on `names` from p, each step halved until the objective (obj.objective: the deviance or
    the quasi-likelihood sum) is finite and lower, every point projected into the limits. Returns (params, value,
    converged)."""
    sub = __import__('copy').copy(obj)
    sub.fitted = list(names)
    x = sub.vector(p)
    lo = np.array([(limits.get(n, (None, None))[0] if limits.get(n, (None, None))[0] is not None else -np.inf)
                   for n in names])
    hi = np.array([(limits.get(n, (None, None))[1] if limits.get(n, (None, None))[1] is not None else np.inf)
                   for n in names])
    x = np.clip(x, lo, hi)
    f = obj.objective(sub.params(x), data)
    if not np.isfinite(f):
        return sub.params(x), f, False
    for _ in range(iters):
        try:
            dx = sub.gn_step(x, data)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            return sub.params(x), f, False
        if not np.all(np.isfinite(dx)):
            return sub.params(x), f, False
        lam, moved = 1.0, False
        for _h in range(halvings):
            xn = np.clip(x + lam * dx, lo, hi)
            fn = obj.objective(sub.params(xn), data)
            if np.isfinite(fn) and fn <= f:
                moved = True
                break
            lam *= 0.5
        if not moved:
            return sub.params(x), f, False
        step = np.abs(xn - x).max()
        x, f_old, f = xn, f, fn
        if step < tol or abs(f_old - f) < 1e-9 * max(1.0, abs(f)):
            return sub.params(x), f, True
    return sub.params(x), f, False


QL_MAX_ITER = 20          # quasi-likelihood iterations of minuit_fit (bb-bias, 2026-12-16)
QL_TOL = 1e-3             # converged when no free parameter moves by more than QL_TOL x its HESSE error


def minuit_fit(obj, data, fixed=(), limits=None, strategy=1, minos=False, start=None, two_stage=TWO_STAGE,
               ql_iterate=True):
    """Minimize obj.objective with iminuit (_minuit_fit_once). With obj.estimator 'quasi' (bb-bias,
    quasi-likelihood, user 2026-12-16) and ql_iterate: the bin variance is held at the start point
    (freeze_variance), the quasi-likelihood sum minimized, the variance held at the result, and so on until no free
    parameter moves by more than QL_TOL x its HESSE error (at most QL_MAX_ITER rounds; later rounds start at the
    previous result and do not hold nu_nonres first); the variance is then held at the result, whose objective
    value is returned as 'deviance' (so a profile scan holding V there starts at the same value). Without
    ql_iterate the variance held now is used as it is (profile scans). Adds to the result: estimator,
    ql_iterations, ql_shift (the last round's largest move in HESSE errors), ql_converged (valid requires it) and
    gof_deviance (the Barlow-Beeston-lite deviance at the result, the goodness of fit of either estimator)."""
    if getattr(obj, 'estimator', 'deviance') != 'quasi':
        r = _minuit_fit_once(obj, data, fixed, limits, strategy, minos, start, two_stage)
        r.update(estimator='deviance', ql_iterations=0, ql_shift=np.nan, ql_converged=True,
                 gof_deviance=r['deviance'])
        return r
    p = dict(obj.theta0 if start is None else start)
    if not ql_iterate:
        if obj._qv is None:
            raise ValueError('minuit_fit(ql_iterate=False): call obj.freeze_variance first')
        r = _minuit_fit_once(obj, data, fixed, limits, strategy, minos, p, two_stage)
        r.update(estimator='quasi', ql_iterations=1, ql_shift=np.nan, ql_converged=True,
                 gof_deviance=float(obj.deviance(obj.params(np.array([r['values'][n] for n in obj.fitted])), data)))
        return r
    shift, converged, k = np.inf, False, 0
    for k in range(1, QL_MAX_ITER + 1):
        obj.freeze_variance(p, data)
        r = _minuit_fit_once(obj, data, fixed, limits, strategy, False, p,
                             two_stage if k == 1 else ())
        new = obj.params(np.array([r['values'][n] for n in obj.fitted]))
        errs = [r['errors'][n] for n in r['free']]
        # a round without finite HESSE errors cannot show convergence (review 2026-12-16): shift inf
        shift = (np.inf if not all(np.isfinite(e) for e in errs) else
                 max([abs(new[n] - p[n]) / e for n, e in zip(r['free'], errs) if e > 0] or [0.0]))
        p = new
        if shift < QL_TOL:
            converged = True
            break
    obj.freeze_variance(p, data)
    if minos:                       # MINOS once, with the variance held at the result
        r = _minuit_fit_once(obj, data, fixed, limits, strategy, True, p, ())
        p = obj.params(np.array([r['values'][n] for n in obj.fitted]))
    r.update(estimator='quasi', ql_iterations=k, ql_shift=float(shift), ql_converged=converged,
             deviance=float(obj.objective(p, data)), gof_deviance=float(obj.deviance(p, data)))
    r['valid'] = bool(r['valid'] and converged)
    return r


def _minuit_fit_once(obj, data, fixed=(), limits=None, strategy=1, minos=False, start=None, two_stage=TWO_STAGE):
    """Minimize obj.objective(p, data) with iminuit (errordef 1: the deviance and the quasi-likelihood sum are
    -2 ln L-like).

    M6.2 / M6.7: in each stage, MIGRAD (strategy `strategy`), then MIGRAD strategy 2, then MIGRAD from a safe
    Gauss-Newton point, then SIMPLEX -> MIGRAD, stopping at the first valid one; a MIGRAD is never started from a
    point where the deviance is infinite. The parameters in `two_stage` (nu_nonres, which starts on its boundary)
    are first held at their start value, then freed from the best point of the first stage; of all attempts the
    best is kept (valid first, then the lowest deviance) and HESSE is run on it.

    Returns a dict: values, errors (HESSE), covariance and correlation (over the free parameters of the kept attempt,
    in obj.fitted order), free, valid, edm, deviance, nfcn, minos ({name: (lower, upper)}), restarts (names of the
    attempts after the first), attempts (every attempt: stage, name, start_deviance, deviance, valid, edm, nfcn,
    values), kept (index into attempts), limits, hesse (Minuit's covariance flags: accurate, made_posdef, failed)."""
    from iminuit import Minuit
    names = list(obj.fitted)
    p0 = dict(obj.theta0 if start is None else start)
    lims = {n: v for n, v in (default_limits(obj) if limits is None else limits).items() if n in names}

    def fcn(*x):
        return obj.objective(obj.params(np.asarray(x)), data)

    def inside(x):
        """A start on a limit is moved one step inside (Minuit's bounded transform has no gradient there)."""
        x = list(x)
        for i, n in enumerate(names):
            if n in lims and n not in fixed_now:
                lo, hi = lims[n]
                span = (hi - lo) if (lo is not None and hi is not None) else max(abs(x[i]), 1.0)
                x[i] = _clip(x[i], lo, hi, 1e-3 * span)
        return x

    attempts, minuits = [], []

    def record(stage, name, x_start, m):
        f0 = float(fcn(*x_start))
        if m is None:
            attempts.append(dict(stage=stage, name=name, start_deviance=f0, deviance=np.inf, valid=False,
                                 edm=np.nan, nfcn=0, values=dict(zip(names, map(float, x_start)))))
        else:
            attempts.append(dict(stage=stage, name=name, start_deviance=f0, deviance=float(m.fval),
                                 valid=bool(m.valid), edm=float(m.fmin.edm), nfcn=int(m.nfcn),
                                 values={n: float(m.values[n]) for n in names}))
        minuits.append(m)
        return attempts[-1]

    def run(x_start, strat, simplex=False):
        m = Minuit(fcn, *x_start, name=names)
        m.errordef = 1.0
        m.strategy = strat
        for n, (lo, hi) in lims.items():
            m.limits[n] = (lo, hi)
        for n in fixed_now:
            m.fixed[n] = True
        if simplex:
            m.simplex()
        m.migrad()
        return m

    def best_finite():
        ok = [i for i, a in enumerate(attempts) if np.isfinite(a['deviance'])]
        return min(ok, key=lambda i: (not attempts[i]['valid'], attempts[i]['deviance'])) if ok else None

    def chain(stage, x_start):
        x_start = inside(x_start)
        if np.isfinite(fcn(*x_start)):
            a = record(stage, 'migrad', x_start, run(x_start, strategy))
        else:
            a = record(stage, 'migrad (start not finite: skipped)', x_start, None)
        if a['valid']:
            return
        i = best_finite()
        x = inside([attempts[i]['values'][n] for n in names]) if i is not None else x_start
        if np.isfinite(fcn(*x)):
            a = record(stage, 'migrad strategy 2', x, run(x, 2))
            if a['valid']:
                return
        i = best_finite()
        if i is not None:
            pb = obj.params(np.array([attempts[i]['values'][n] for n in names]))
            gn_names = [n for n in names if n not in fixed_now and n not in GN_EXCLUDED]
            pg, fg, conv = safe_gauss_newton(obj, data, pb, gn_names, lims)
            if conv and np.isfinite(fg) and fg < attempts[i]['deviance']:
                x = inside([pg[n] for n in names])
                a = record(stage, 'migrad from Gauss-Newton', x, run(x, 2))
                if a['valid']:
                    return
            else:
                attempts.append(dict(stage=stage, name='Gauss-Newton (not used: ' +
                                     ('not converged' if not conv else 'not better') + ')', start_deviance=np.nan,
                                     deviance=np.inf, valid=False, edm=np.nan, nfcn=0,
                                     values={n: float(pg[n]) for n in names}))
                minuits.append(None)
        i = best_finite()
        x = inside([attempts[i]['values'][n] for n in names]) if i is not None else x_start
        if np.isfinite(fcn(*x)):
            record(stage, 'simplex then migrad', x, run(x, 2, simplex=True))

    x0 = [p0[n] for n in names]
    staged = [n for n in two_stage if n in names and n not in fixed]
    if staged:
        fixed_now = set(fixed) | set(staged)
        chain(1, x0)
        i = best_finite()
        if i is not None:
            fixed_now = set(fixed)
            chain(2, [attempts[i]['values'][n] for n in names])
    else:
        fixed_now = set(fixed)
        chain(1, x0)

    k = best_finite()
    if k is None:
        k = len(attempts) - 1
    m = minuits[k]
    if m is None:           # nothing finite at all: a Minuit object at the start for the error fields
        fixed_now = set(fixed)
        m = Minuit(fcn, *inside(x0), name=names)
        m.errordef = 1.0
        for n in fixed:
            m.fixed[n] = True
    else:
        m.hesse()
    free = [n for n in names if not m.fixed[n]]
    cov = np.array([[m.covariance[a, b] for b in free] for a in free]) if m.covariance is not None else None
    sd = np.sqrt(np.diag(cov)) if cov is not None else None
    fval = float(m.fval) if m.fmin is not None else float(fcn(*inside(x0)))
    out = dict(values={n: float(m.values[n]) for n in names}, errors={n: float(m.errors[n]) for n in names},
               free=free, covariance=cov, correlation=(cov / np.outer(sd, sd)) if cov is not None else None,
               valid=bool(m.valid) if m.fmin is not None else False,
               edm=float(m.fmin.edm) if m.fmin is not None else np.nan, deviance=fval,
               nfcn=int(sum(a['nfcn'] for a in attempts)), minos={},
               restarts=[a['name'] for a in attempts[1:]], attempts=attempts, kept=int(k),
               limits={n: list(v) for n, v in lims.items()},
               hesse=dict(accurate=bool(m.fmin.has_accurate_covar), made_posdef=bool(m.fmin.has_made_posdef_covar),
                          failed=bool(m.fmin.hesse_failed)) if m.fmin is not None else
               dict(accurate=False, made_posdef=False, failed=True))
    if minos and m.fmin is not None:
        m.minos()
        out['minos'] = {n: (float(m.merrors[n].lower), float(m.merrors[n].upper)) for n in free if n in m.merrors}
    return out


def toy_extra_sigma(obj, at):
    """{term: per-bin standard deviation of the fit's extra variance at `at`}: Objective.variance minus nu, i.e. the
    MC statistics (sum w^2, if mc_stat) and the continuum shape terms (delta), the per-bin widths the Barlow-Beeston-
    lite deviance allows between the data and the prediction (toy-fluct, 2026-12-14)."""
    nus = obj.nu(at)
    return {t.name: np.sqrt(np.maximum(obj.variance(t, nus[t.name], at) - nus[t.name], 0.0)) for t in obj.terms}


def toy_data(nu0, rng, extra_sigma=None):
    """One toy data set: per term and bin Poisson(max(nu0 + s z, 0)) with z ~ N(0, 1) and s = extra_sigma (the
    template fluctuation, toy-fluct, 2026-12-14; without extra_sigma plain Poisson(nu0) as before)."""
    out = {}
    for t, v in nu0.items():
        mu = np.asarray(v, dtype=float)
        if extra_sigma is not None:
            mu = mu + extra_sigma[t] * rng.standard_normal(mu.shape)
        out[t] = rng.poisson(np.clip(mu, 0, None)).astype(float)
    return out


def toys_at(obj, indices, seed=20261213, randomize_priors=True, at=None, fluctuate_templates=True, bound_priors=True,
            log_priors=True, **kw):
    """V1 toys (ladder, 2026-12-13) at the point `at` (default obj.theta0, the tuned values): per toy index k (rng
    seeded with (seed, k), so jobs can split the indices freely) the data and, with randomize_priors, the prior
    measurements drawn around `at` (Objective.toy_prior_shift / recentre_prior); each toy fitted with minuit_fit.
    The data (toy_data): with fluctuate_templates (default, toy-fluct, user 2026-12-14) each bin's prediction is
    first shifted by a Gaussian of the fit's extra variance (toy_extra_sigma: MC statistics and continuum shape
    terms), then Poisson; so the toys scatter as the fit's likelihood assumes the data do (V1 pull widths, V2
    deviance reference). Without it Poisson(obj.nu(at)) (the toys before 2026-12-14). Returns a DataFrame per toy:
    toy, valid, deviance (total, data part per term 'dev_<term>' at the fit, without the prior), value_<p>,
    error_<p>, pull_<p> = (value - at) / error, prior_u_<p> (the prior draw, where non-zero), bound_priors. The
    objective's prior tilt is undone afterwards. bound_priors
    (default; nu-bound, user 2026-12-16): a parameter whose prior has a hard bound at `at` (nu_nonres at 1) gets its
    prior tilt and draw from the inside of the bound, like every other prior; False: no tilt and no draw for it
    (the toys before 2026-12-16, which pulled nu_nonres down, qlfix-run-1216). log_priors (default;
    lognormal-tilt, user 2026-12-16): a log-normal prior (r_bg) is tilted and drawn in ln x (its prior_u_ is then in
    ln x); False: linear in x as before (unbounded below for r_bg in some toys). Both are recorded per toy."""
    at = dict(obj.theta0 if at is None else at)
    nu0 = obj.nu(at)
    extra = toy_extra_sigma(obj, at) if fluctuate_templates else None
    obj.recentre_prior(False)
    H = obj.prior_half_hessian(at, inside=bound_priors, log_priors=log_priors) if randomize_priors else None
    rows = []
    try:
        for k in indices:
            rng = np.random.default_rng([int(seed), int(k)])
            data = toy_data(nu0, rng, extra)
            u = obj.toy_prior_shift(rng, at, H=H, inside=bound_priors, log_priors=log_priors) if randomize_priors else {}
            obj.recentre_prior(at, shift=u or None, inside=bound_priors, log_priors=log_priors)
            r = minuit_fit(obj, data, start=at, **kw)
            p_fit = obj.params(np.array([r['values'][n] for n in obj.fitted]))
            dev = obj.deviance_terms(p_fit, data)
            row = dict(toy=int(k), valid=bool(r['valid']), deviance=float(r['deviance']),
                       gof_deviance=float(r['gof_deviance']), ql_iterations=int(r['ql_iterations']),
                       bound_priors=bool(bound_priors), log_priors=bool(log_priors),
                       **{f'dev_{t}': float(v) for t, v in dev.items()})
            for n in obj.fitted:
                v, e = r['values'][n], r['errors'][n]
                row[f'value_{n}'] = float(v)
                row[f'error_{n}'] = float(e)
                row[f'pull_{n}'] = float((v - at[n]) / e) if n in r['free'] and e > 0 else np.nan
                if u.get(n):
                    row[f'prior_u_{n}'] = float(u[n])      # the prior draw (review 2026-12-16: to trace a pull)
            rows.append(row)
    finally:
        obj.recentre_prior(False)
    return pd.DataFrame(rows)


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

