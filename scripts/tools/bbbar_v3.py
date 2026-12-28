"""The V3 monitor of the BBbar tuning (validation ladder rung V3, "variables not in the fit"; v3-monitor, user
2026-12-17; docs/details/PART_B_PLAN.md section 13, docs/details/BBBAR_FIT.md).

V3 criterion: after the tuning the MissM2, p_D_l, nROE and D_M projections of the control regions agree with the data
within stat + BBbar uncertainty (p >= P_MIN) and are no worse than before the tuning. The user added (2026-12-17):
the SR fit variables M_miss^2 and p_D + p_l are monitored on EVERY tuning, not only the tuning variables. So this runs
at the end of every scripts/5_BBbkg_tuning.py run and standalone with scripts/12_BBbkg_v3_projections.py.

Per monitor model (V3_MODELS: the 1D models of bbbar_io.MONITOR_MODELS and kinematic-2d = MissM2 x p_D_l) the
control-region objective is built with the tuning's settings (regions, channels, alpha, no_prior, continuum priors,
start values; bbbar_io.tuning_settings) on Part A's automatic binning per region and D_M interval (bbbar_io.all_edges;
D_M with a 0.005 GeV step, nROE the fixed bins). Per term (region x D_M interval x channel) over its fit mask (bins
with raw MC >= 1 and a positive variance):
  * before: prediction nu at the tuning's start values, V = diag(Objective.variance) there (Poisson + MC statistics
    sum w^2 + continuum shape), chi2 = r^T V^-1 r;
  * after: nu at the tuned values (every parameter of the tuning JSON, nu_nonres included; the others at their start
    values), V = diag(Objective.variance) + J C J^T, J = d nu / d theta at the tuned values over the tuning's free
    parameters (doc['correlation']['names']), C_ij = error_i error_j rho_ij from the tuning JSON (HESSE);
  * ndf = the number of bins, p = chi2 survival function; passed = p_after >= P_MIN and chi2_after <= chi2_before +
    sqrt(2 ndf) (no worse within one standard deviation of chi2; v3-tolerance, user 2026-12-17).
nu_nonres (at its bound) enters C with sigma NU_SIGMA_DEFAULT = 0.90, its spread in the V1 toys (toys-1217; user
2026-12-17), not its at-limit HESSE error; sigma_override replaces it, {} keeps HESSE.
The terms are not independent (they share the candidates and, after, the parameters); each is judged by itself. The
combined chi2 per model (block covariance over all its terms, after) is reported, not judged.
"""
import datetime
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bbbar_io as bio            # noqa: E402
import bbbar_model as bm          # noqa: E402

V3_MODELS = ('v3-missm2', 'v3-pdl', 'v3-roe', 'v3-dm', 'kinematic-2d')
P_MIN = 0.01
NU_SIGMA_DEFAULT = 0.90          # nu_nonres spread in the V1 toys of 2026-12-17 (toys-1217; user 2026-12-17)
DECISION = 'v3-monitor, v3-tolerance (user 2026-12-17)'
CRITERIA = dict(p_min=P_MIN, no_worse='chi2_after <= chi2_before + sqrt(2 ndf)',
                uncertainty_before='diag(Poisson + MC sum w^2 + continuum shape) at the start values',
                uncertainty_after='diag(Poisson + MC sum w^2 + continuum shape) at the tuned values + J C J^T '
                                  '(tuning HESSE covariance over its free parameters, nu_nonres included)',
                ndf='bins in the term mask (raw MC >= 1, variance > 0)',
                judged='every term (model x region x D_M interval x channel) by itself',
                shape_only='reported, not judged (v3-bins 2026-12-19): chi2_shape_after with the prediction scaled '
                           'to the data total (data_over_pred), diagonal variance only, ndf - 1')
BINNING_RULE = ("Part A's automatic rule per region and D_M interval (0.1 / 99.9 % quantiles, 20 bins, rounded "
                'outward to 0.5 GeV^2 (MissM2), 0.1 GeV (p_D_l), 0.005 GeV (D_M)), the reference candidates of the '
                'tuning (open-cut BCS data and MC; without them the classified MC); nROE: bins 0..13 and >= 14; '
                'overflow folded into the edge bins')


# ------------------------------------------------------------------------------------------------
# covariance of the tuning
# ------------------------------------------------------------------------------------------------
def tuning_covariance(doc, sigma_override=None):
    """(names, C, source) of a tuning JSON: the free parameters (doc['correlation']['names']) and C_ij = error_i
    error_j rho_ij. sigma_override {name: sigma} replaces a parameter's error (its correlations kept), e.g. the
    toy spread of nu_nonres on its bound (nu-np, 2026-12-17). Without a correlation matrix (HESSE failed) the
    diagonal; a missing (null) error counts as 0 and is named in `source`."""
    par = doc['parameters']
    cor = doc.get('correlation') or {}
    names = list(cor.get('names') or [n for n, v in par.items() if not v.get('fixed', False)])
    err = np.array([np.nan if par[n].get('error') is None else float(par[n]['error']) for n in names])
    for n, s in (sigma_override or {}).items():
        if n not in names:
            raise ValueError(f'sigma_override: {n} is not a free parameter of the tuning ({names})')
        err[names.index(n)] = float(s)
    source = 'HESSE errors and correlations of the tuning JSON'
    bad = [n for n, e in zip(names, err) if not np.isfinite(e)]
    if bad:
        source += f'; no error for {bad} (taken as 0)'
        err = np.where(np.isfinite(err), err, 0.0)
    if cor.get('matrix') is not None:
        R = np.asarray(cor['matrix'], dtype=float)
        if R.shape != (len(names), len(names)):
            raise ValueError(f'tuning correlation matrix {R.shape} does not match {len(names)} free parameters')
        R = np.where(np.isfinite(R), R, 0.0)
    else:
        R = np.eye(len(names))
        source += '; no correlation matrix: diagonal'
    if sigma_override:
        source += f'; sigma replaced: {dict(sigma_override)}'
    C = R * np.outer(err, err)
    return names, 0.5 * (C + C.T), source


def _root(C):
    """L with L L^T = C (eigen-decomposition; negative eigenvalues of rounding set to 0)."""
    if C.size == 0:
        return np.zeros((0, 0))
    w, Q = np.linalg.eigh(C)
    return Q * np.sqrt(np.clip(w, 0.0, None))


def chi2_lowrank(r, d, U=None):
    """r^T (diag(d) + U U^T)^-1 r by the Woodbury identity (d > 0)."""
    x = r / d
    c = float(r @ x)
    if U is None or U.shape[1] == 0 or len(r) == 0:
        return c
    M = np.eye(U.shape[1]) + U.T @ (U / d[:, None])
    y = U.T @ x
    return c - float(y @ np.linalg.solve(M, y))


# ------------------------------------------------------------------------------------------------
# objectives and evaluation
# ------------------------------------------------------------------------------------------------
def build_v3_objectives(samples, doc, W, priors=None, open_samples=None, models=V3_MODELS):
    """{model: Objective} of the monitor on samples {channel: {region: {component: DataFrame}}}: the tuning's
    channels, regions, alpha, no_prior and start values (tuning_settings), the continuum priors (`priors`
    {(region, channel): entry}, default the tuning JSON's), Part A's automatic edges from open_samples {channel:
    {region: DataFrame}} (or the samples). Built at the start values, as the tuning (its MC sum w^2 is frozen there);
    fitted = the tuning's free parameters."""
    ts = bio.tuning_settings(doc)
    chs = list(ts['channels'])
    missing = set(chs) - set(samples)
    if missing:
        raise ValueError(f'v3: the samples lack the tuning channels {sorted(missing)}')
    sub = {ch: {r: samples[ch][r] for r in ts['regions']} for ch in chs}
    opens = None if open_samples is None else {ch: (open_samples.get(ch) or {}) for ch in chs}
    pr = ts['priors'] if priors is None else priors
    names, _, _ = tuning_covariance(doc)
    objs = {}
    for m in models:
        e = bio.all_edges(sub, opens, regions=ts['regions'], fit_model=m)
        obj = bio.build_cr_objective(sub, e, pr, W, regions=ts['regions'], fit_model=m, alpha=ts['alpha'],
                                     no_prior=ts['no_prior'], start_over=ts['start_over'],
                                     fakeD_tilt=ts['fakeD_tilt'], fakeD_win=ts['fakeD_win'])
        known = set(bm.PARAMETERS) | {nm.name for nm in obj.norms}
        unknown = [n for n in names + list(ts['tuned']) if n not in known]
        if unknown:
            raise ValueError(f'v3: the tuning has parameters the monitor objective lacks: {unknown}')
        obj.fitted = list(names)
        objs[m] = obj
    return objs


def points(obj, doc):
    """(start values, tuned values) of an objective built by build_v3_objectives."""
    tuned = bio.tuning_settings(doc)['tuned']
    return dict(obj.theta0), dict(obj.theta0, **tuned)


def _jacobian(obj, p):
    key = tuple(sorted(p.items())) + tuple(obj.fitted)
    cache = getattr(obj, '_v3_jac', None)
    if cache is None or cache[0] != key:
        obj._v3_jac = (key, obj.jac_theta(p))
    return obj._v3_jac[1]


def interval_of(t):
    return t.name[len(f'{t.region}_'):].split('_')[0]


def v3_evaluate(objs, hists, doc, sigma_override=None):
    """The V3 table and details from the monitor objectives and the data histograms {model: {term: histogram}}.
    Returns (table, details {(model, term): arrays for the plots}, per_model {model: combined chi2, not judged},
    covariance source)."""
    names, C, source = tuning_covariance(doc, sigma_override)
    L = _root(C)
    rows, details, per_model = [], {}, {}
    for m, obj in objs.items():
        if list(obj.fitted) != names:
            raise ValueError(f'v3: objective {m} fits {obj.fitted}, the tuning {names}')
        pb, pa = points(obj, doc)
        nb, na = obj.nu(pb), obj.nu(pa)
        J = _jacobian(obj, pa)
        R_a, D_a, U_a, chi_b, nbin = [], [], [], 0.0, 0
        for t in obj.terms:
            n = np.asarray(hists[m][t.name], dtype=float)
            vb = np.asarray(obj.variance(t, nb[t.name], pb), dtype=float)
            va = np.asarray(obj.variance(t, na[t.name], pa), dtype=float)
            ok = obj.mask[t.name] & np.isfinite(vb) & (vb > 0) & np.isfinite(va) & (va > 0)
            U = J[t.name] @ L
            rb, ra = (n - nb[t.name])[ok], (n - na[t.name])[ok]
            k = int(ok.sum())
            c_b = float((rb ** 2 / vb[ok]).sum()) if k else np.nan
            c_a = chi2_lowrank(ra, va[ok], U[ok]) if k else np.nan
            p_b = float(stats.chi2.sf(c_b, k)) if k else np.nan
            p_a = float(stats.chi2.sf(c_a, k)) if k else np.nan
            passed = bool(k == 0 or (p_a >= P_MIN and c_a <= c_b + np.sqrt(2.0 * k)))
            c_s, k_s = shape_chi2(n[ok], na[t.name][ok], va[ok]) if k else (np.nan, np.nan)
            rows.append(dict(model=m, variable=' x '.join(t.variables), term=t.name, region=t.region,
                             channel=bio.term_channel(t), interval=interval_of(t), n_bins=k,
                             data=float(n[ok].sum()), pred_before=float(nb[t.name][ok].sum()),
                             pred_after=float(na[t.name][ok].sum()), chi2_before=c_b, p_before=p_b,
                             chi2_after=c_a, p_after=p_a, passed=passed, data_over_pred=k_s,
                             chi2_shape_after=c_s, p_shape_after=float(stats.chi2.sf(c_s, k - 1)) if k > 1 else np.nan))
            details[(m, t.name)] = dict(ok=ok, data=n, nu_before=nb[t.name], nu_after=na[t.name], var_before=vb,
                                        var_after=va, U=U)
            if k:
                R_a.append(ra)
                D_a.append(va[ok])
                U_a.append(U[ok])
                chi_b += c_b
                nbin += k
        if nbin:
            c_a = chi2_lowrank(np.concatenate(R_a), np.concatenate(D_a), np.vstack(U_a))
            per_model[m] = dict(n_bins=nbin, chi2_before=chi_b, p_before=float(stats.chi2.sf(chi_b, nbin)),
                                chi2_after=c_a, p_after=float(stats.chi2.sf(c_a, nbin)))
    return pd.DataFrame(rows), details, per_model, source


def component_label(group, component=None):
    """Short label of a prediction component for the per-bin dump (v3-bins, 2026-12-19): the group kind without
    region and channel ('fakeD', 'qq', 'fakeTracks'), 'fakeD-tilt' for the fake-D tilt twin (wcsb-tilt: the tilt's
    contribution, so fakeD + fakeD-tilt is the tilted fake D), and for the model group 'model:<component>' (the
    sample component, e.g. bkg_combinatorial, bkg_hadB)."""
    g = str(group)
    kind = g.split('|')[0].split('_')[0]
    if g.endswith(bm.TILT_SUFFIX):             # the window group (fdwin) is still the fake D itself
        return f'{kind}-tilt'
    return f'{kind}:{component}' if kind == 'model' and component else kind


def component_hists(obj, t, p):
    """{label: predicted histogram} of term t at p, per component_label; sums to obj.nu_term(t, p)."""
    out = {}
    for g, f in obj.fixed[t.name].items():
        lab = component_label(g)
        out[lab] = out.get(lab, 0) + obj.group_scale(g, p) * np.asarray(f, dtype=float)
    for part, hp in zip(obj.parts.get(t.name, ()), obj.part_hists(t, p)):
        lab = component_label(part.group, part.component)
        out[lab] = out.get(lab, 0) + obj.group_scale(part.group, p) * hp
    return out


def shape_chi2(n, nu, var):
    """v3-bins: shape-only chi2 of a term: the prediction scaled to the data total k = sum n / sum nu, with the
    diagonal variance of the scaled prediction (no tuning band): var = nu (Poisson) + the MC sum w^2 and continuum
    shape parts (var - nu), which scale as k and k^2 (review 2026-12-19). Returns (chi2, k)."""
    n, nu, var = (np.asarray(x, dtype=float) for x in (n, nu, var))
    if not len(n) or nu.sum() <= 0:
        return np.nan, np.nan
    k = n.sum() / nu.sum()
    v = k * nu + k * k * (var - nu)
    return float(((n - k * nu) ** 2 / v).sum()), float(k)


def bin_table(objs, details, doc):
    """v3-bins (user 2026-12-19): one row per (model, term, bin) of the monitor: the bin's index per variable and
    its edges (under<j> / over<j>: the edge bin also holds the candidates below / above the edges, fold_overflow),
    whether it is judged (ok), data, prediction before and after the tuning, the variance after (Poisson + MC sum
    w^2 + continuum shape), the tuning band sqrt(diag(J C J^T)), the pull after over sqrt(variance + band^2) (a
    per-bin pull with the band's diagonal only: the judged chi2 uses its full correlation, so the pulls do not add
    up to it), and the prediction per component before and after the tuning (comp_before_<label>,
    comp_<label>; component_hists). Bins with no data and no prediction are dropped."""
    rows = []
    for m, obj in objs.items():
        pb, pa = points(obj, doc)
        for t in obj.terms:
            d = details.get((m, t.name))
            if d is None:
                continue
            comps = component_hists(obj, t, pa)
            comps_b = component_hists(obj, t, pb)
            shape = [len(e) - 1 for e in t.edges]
            band = np.sqrt((np.asarray(d['U'], dtype=float) ** 2).sum(axis=1)) if np.ndim(d['U']) == 2 \
                else np.zeros(t.n_bins)
            for b in range(t.n_bins):
                if d['data'][b] == 0 and d['nu_after'][b] == 0 and d['nu_before'][b] == 0:
                    continue
                idx = np.unravel_index(b, shape)
                r = dict(model=m, term=t.name, variable=' x '.join(t.variables), bin=b, ok=bool(d['ok'][b]))
                for j, (v, e) in enumerate(zip(t.variables, t.edges)):
                    r[f'i{j}'], r[f'lo{j}'], r[f'hi{j}'] = int(idx[j]), float(e[idx[j]]), float(e[idx[j] + 1])
                    r[f'under{j}'] = bool(t.fold_overflow and idx[j] == 0)
                    r[f'over{j}'] = bool(t.fold_overflow and idx[j] == len(e) - 2)
                va = float(d['var_after'][b])
                tot = va + band[b] ** 2
                r.update(data=float(d['data'][b]), pred_before=float(d['nu_before'][b]),
                         pred_after=float(d['nu_after'][b]), var_after=va, band_after=float(band[b]),
                         pull_after=float((d['data'][b] - d['nu_after'][b]) / np.sqrt(tot)) if tot > 0 else np.nan)
                for lab, h in comps_b.items():
                    r[f'comp_before_{lab}'] = float(h[b])
                for lab, h in comps.items():
                    r[f'comp_{lab}'] = float(h[b])
                rows.append(r)
    out = pd.DataFrame(rows)
    comp_cols = sorted(c for c in out.columns if c.startswith('comp_'))
    if comp_cols:
        out[comp_cols] = out[comp_cols].fillna(0.0)
    return out


def default_sigma(doc):
    """{'nu_nonres': NU_SIGMA_DEFAULT} when nu_nonres is a free parameter of the tuning (its at-limit HESSE error
    understates it, toys-1217), else {}."""
    return {'nu_nonres': NU_SIGMA_DEFAULT} if 'nu_nonres' in (doc.get('correlation') or {}).get('names', []) else {}


def v3_projections(samples, data, doc, W, priors=None, open_samples=None, models=V3_MODELS, sigma_override=None):
    """The V3 monitor of a tuning (doc: its JSON as a dict) on samples and the selected data candidates {channel:
    {region: DataFrame}}: (table, objectives, data histograms, details, per_model, covariance source)."""
    if sigma_override is None:
        sigma_override = default_sigma(doc)
    objs = build_v3_objectives(samples, doc, W, priors=priors, open_samples=open_samples, models=models)
    hists = {m: bio.data_histograms(o, data) for m, o in objs.items()}
    table, details, per_model, source = v3_evaluate(objs, hists, doc, sigma_override=sigma_override)
    return table, objs, hists, details, per_model, source


# ------------------------------------------------------------------------------------------------
# outputs
# ------------------------------------------------------------------------------------------------
def _plain(o):
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return _plain(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    return o


def verdict(table, per_model, source, tuning=None, sigma_override=None, objs=None):
    failed = [f'{r.model}:{r.term}' for r in table.itertuples() if not r.passed]
    out = dict(meta=dict(written_by='scripts/tools/bbbar_v3.py (5_BBbkg_tuning.py / 12_BBbkg_v3_projections.py)',
                         date=datetime.date.today().isoformat(), decision=DECISION,
                         tuning=tuning if isinstance(tuning, str) else '(dict)'),
               v3_passed=not failed, failed_terms=failed, n_terms=int(len(table)), n_failed=len(failed),
               criteria=CRITERIA, models=list(dict.fromkeys(table['model'])) if len(table) else [],
               binning_rule=BINNING_RULE, covariance=source, sigma_override=dict(sigma_override or {}),
               per_model_not_judged=per_model)
    if objs is not None:
        out['binning'] = {m: {t.name: [np.asarray(e).tolist() for e in t.edges] for t in o.terms}
                          for m, o in objs.items()}
    return out


def print_table(table, per_model=None):
    with pd.option_context('display.width', 220, 'display.max_rows', 500, 'display.float_format', '{:.4g}'.format):
        cols = ['model', 'term', 'n_bins', 'chi2_before', 'p_before', 'chi2_after', 'p_after', 'passed',
                'data_over_pred', 'chi2_shape_after', 'p_shape_after']
        print(table[cols].to_string(index=False))
    for m, v in (per_model or {}).items():
        print(f'  {m} combined (not judged): chi2 before {v["chi2_before"]:.1f}, after {v["chi2_after"]:.1f} '
              f'over {v["n_bins"]} bins (p {v["p_before"]:.3g} -> {v["p_after"]:.3g})')


def _projection(t, ok, x, k):
    shape = [len(e) - 1 for e in t.edges]
    idx = np.unravel_index(np.arange(t.n_bins), shape)[k]
    nb = shape[k]
    if x.ndim == 1:
        return np.bincount(idx[ok], weights=x[ok], minlength=nb)
    return np.stack([np.bincount(idx[ok], weights=x[ok, j], minlength=nb) for j in range(x.shape[1])], axis=1) \
        if x.shape[1] else np.zeros((nb, 0))


def plot_v3(objs, table, details, path, title=''):
    """US Letter PDF: a summary page, then per model, channel and region one page with the D_M window and sidebands:
    data, the prediction before (dashed) and after (with the band of MC statistics, continuum shape and tuning
    covariance), and the pulls (data - prediction) / sqrt(V) before and after."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    row = {(r.model, r.term): r for r in table.itertuples()}
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(8.5, 11))
        n_f = int((~table['passed']).sum())
        head = (f'{title}\nV3 monitor ({DECISION}): {"PASSED" if n_f == 0 else f"FAILED ({n_f} of {len(table)} terms)"}'
                f'\npassed = p_after >= {P_MIN} and chi2_after <= chi2_before + sqrt(2 ndf)')
        fig.text(0.05, 0.97, head, fontsize=9, va='top', color='k' if n_f == 0 else 'C3')
        lines = [f'{"model":<13}{"term":<20}{"bins":>5}{"chi2 bef":>10}{"p bef":>9}{"chi2 aft":>10}{"p aft":>9}  ok']
        for r in table.itertuples():
            lines.append(f'{r.model:<13}{r.term:<20}{r.n_bins:>5}{r.chi2_before:>10.1f}{r.p_before:>9.2g}'
                         f'{r.chi2_after:>10.1f}{r.p_after:>9.2g}  {"yes" if r.passed else "NO"}')
        fig.text(0.05, 0.90, '\n'.join(lines), fontsize=6, va='top', family='monospace')
        pdf.savefig(fig)
        plt.close(fig)
        for m, obj in objs.items():
            groups = {}
            for t in obj.terms:
                groups.setdefault((bio.term_channel(t), t.region), []).append(t)
            for (ch, region), terms in groups.items():
                panels = [(t, k) for t in terms for k in range(len(t.variables))]
                fig, axes = plt.subplots(2 * len(panels), 1, figsize=(8.5, 11),
                                         gridspec_kw=dict(height_ratios=[3, 1] * len(panels)))
                for i, (t, k) in enumerate(panels):
                    d = details[(m, t.name)]
                    r = row[(m, t.name)]
                    ok = d['ok']
                    e = np.asarray(t.edges[k], dtype=float)
                    c = 0.5 * (e[1:] + e[:-1])
                    dat = _projection(t, ok, d['data'], k)
                    b = _projection(t, ok, d['nu_before'], k)
                    a = _projection(t, ok, d['nu_after'], k)
                    vb = _projection(t, ok, d['var_before'], k)
                    va_stat = _projection(t, ok, d['var_after'], k)
                    va_par = (_projection(t, ok, d['U'], k) ** 2).sum(axis=1)
                    band = np.sqrt(np.clip(va_stat - a + va_par, 0, None))
                    ax, axp = axes[2 * i], axes[2 * i + 1]
                    ax.stairs(b, e, color='0.55', linestyle='--', label='MC before tuning')
                    ax.stairs(a, e, color='C0', label='MC after tuning')
                    ax.stairs(a + band, e, baseline=a - band, fill=True, color='C0', alpha=0.25,
                              label='MC stat. + continuum shape + tuning cov.')
                    ax.errorbar(c, dat, yerr=np.sqrt(np.clip(dat, 0, None)), fmt='o', ms=3, color='k', label='data')
                    ax.set_ylabel('candidates / bin')
                    ax.set_title(f'{m}: {t.name}, {t.variables[k]} (edge bins include overflow): chi2/ndf before '
                                 f'{r.chi2_before:.1f}/{r.n_bins} (p {r.p_before:.2g}), after {r.chi2_after:.1f}/'
                                 f'{r.n_bins} (p {r.p_after:.2g}) {"passed" if r.passed else "FAILED"}', fontsize=7,
                                 color='k' if r.passed else 'C3')
                    ax.legend(fontsize=6)
                    axp.axhline(0, color='0.5', lw=0.8)
                    axp.plot(c, (dat - a) / np.sqrt(np.clip(va_stat + va_par, 1e-12, None)), 'o', ms=3, color='C0',
                             label='after')
                    axp.plot(c, (dat - b) / np.sqrt(np.clip(vb, 1e-12, None)), 'x', ms=3, color='0.55', label='before')
                    axp.set_ylabel('pull')
                    axp.set_xlabel(t.variables[k])
                    axp.legend(fontsize=6, ncol=2)
                fig.suptitle(f'{title}: V3 monitor {m}, {region} {ch}', fontsize=9)
                fig.tight_layout(rect=(0, 0, 1, 0.98))
                pdf.savefig(fig)
                plt.close(fig)


def run_v3(samples, data, doc, W, tag, out_dir, plot_dir, priors=None, open_samples=None, plots=True,
           tuning=None, sigma_override=None, models=V3_MODELS):
    """The monitor with its outputs: <out_dir>/bbbar_tuning_<tag>_v3.csv (the table, with the shape-only chi2),
    _v3_bins.csv (per bin and component, v3-bins 2026-12-19) and _v3.json (the verdict),
    <plot_dir>/bbbar_tuning_<tag>_v3.pdf (with plots); prints the table. Returns (table, verdict dict)."""
    if sigma_override is None:
        sigma_override = default_sigma(doc)
    table, objs, hists, details, per_model, source = v3_projections(
        samples, data, doc, W, priors=priors, open_samples=open_samples, models=models, sigma_override=sigma_override)
    ver = verdict(table, per_model, source, tuning=tuning, sigma_override=sigma_override, objs=objs)
    os.makedirs(out_dir, exist_ok=True)
    csv = os.path.join(out_dir, f'bbbar_tuning_{tag}_v3.csv')
    js = os.path.join(out_dir, f'bbbar_tuning_{tag}_v3.json')
    table.to_csv(csv, index=False)
    bins_csv = os.path.join(out_dir, f'bbbar_tuning_{tag}_v3_bins.csv')
    bin_table(objs, details, doc).to_csv(bins_csv, index=False)          # v3-bins (user 2026-12-19)
    print(f'V3 monitor ({DECISION}), tuning {tag}:')
    print_table(table, per_model)
    print(f"V3: {'PASSED' if ver['v3_passed'] else 'FAILED ' + str(ver['failed_terms'])}")
    if plots:
        pdf = os.path.join(plot_dir, f'bbbar_tuning_{tag}_v3.pdf')
        plot_v3(objs, table, details, pdf, title=f'BBbar tuning {tag} ({ver["meta"]["date"]})')
        print(f'wrote {pdf}')
    with open(js, 'w') as f:                      # the verdict last: it exists only when the monitor completed
        json.dump(_plain(ver), f, indent=1, allow_nan=False)
    print(f'wrote {csv}, {bins_csv} and {js}')
    return table, ver
