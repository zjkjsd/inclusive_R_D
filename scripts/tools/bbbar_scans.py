"""Profile scans of the tuning's parameters (ladder V2, AGREED 2026-12-13: "profile scans single-minimum and
near-parabolic within +-1 sigma"; scans, 2026-12-13; docs/details/PART_B_PLAN.md, section 13).

For a parameter p with tuned value p^ and HESSE error s: p is held at p^ + k s for k = +-0.25, +-0.5, ..., +-3 (points
outside the fit's limits are dropped) and every other free parameter of the tuning is refitted (bbbar_fit.minuit_fit,
the data fit's procedure and limits). Each side is scanned outward from p^, each point starting from the previous
point's fit. Delta(k) = deviance(k) - deviance at the tuned point (the same objective: data, priors, Barlow-Beeston-
lite). A parabola gives Delta = k^2.

Per parameter (evaluate):
  - lower_minimum: some point has Delta < -LOWER_MIN_TOL (the tuning did not end at the minimum);
  - monotone: on each side Delta never falls by more than MONOTONE_TOL going outward (one minimum);
  - sigma_lo / sigma_hi: where Delta crosses 1 on each side (linear in sqrt(Delta), exact for a parabola), divided by
    s; near_parabolic: both within 1 +- PROFILE_SIGMA_TOL; a side that reaches the fit's limit before Delta = 1 and
    before |k| = 1 + PROFILE_SIGMA_TOL is reported (limit_lo / limit_hi) and not judged (a side that got further
    with Delta < 1 is already too wide and fails);
  - passed: no lower minimum, monotone, near-parabolic on the judged sides, every point's fit valid.
Parameters near a limit in the tuning are flagged, not exempted. scan-limit-rule (user 2026-12-19, as v1-limit-rule
for the toys): a parameter AT a limit in the tuning (status at_limit) whose profile fails only the width criterion
(near_parabolic) is reported (limit_reported), not judged: at a bound HESSE is not the profile width and the open
side is one-sided. A lower minimum, a non-monotone side or an invalid fit still fail it.

The thresholds PROFILE_SIGMA_TOL, MONOTONE_TOL and LOWER_MIN_TOL were proposed with the tool and AGREED by the user
2026-12-13 (scans); the ladder fixed only the wording.
"""
import numpy as np
import pandas as pd

import bbbar_fit as bf
import bbbar_io as bio

SCAN_SIGMAS = tuple(float(k) for k in np.round(np.arange(1, 13) * 0.25, 2))   # 0.25 .. 3 in HESSE units
SIDES = ('lo', 'hi')
PROFILE_SIGMA_TOL = 0.2          # |sigma_profile / sigma_HESSE - 1| on each side
MONOTONE_TOL = 0.01              # deviance units
LOWER_MIN_TOL = 0.01             # deviance units


def tuning_limits(doc):
    """The data fit's limits {name: (lo, hi)} recorded in the tuning (None = open); None if the tuning recorded none
    (scan_side then uses bbbar_fit.default_limits)."""
    if 'limits' not in doc.get('status', {}):
        return None
    return {n: (v[0], v[1]) for n, v in doc['status']['limits'].items()}


def scan_points(xhat, sigma, side, limits=None, sigmas=SCAN_SIGMAS):
    """[(k, x)] of one side (k signed, in units of sigma), outward; points outside the limits are dropped."""
    sign = -1.0 if side == 'lo' else 1.0
    lo, hi = limits if limits is not None else (None, None)
    out = []
    for k in sigmas:
        x = xhat + sign * k * sigma
        if (lo is not None and x < lo) or (hi is not None and x > hi):
            break
        out.append((sign * float(k), float(x)))
    return out


def conditional_start(doc, name, x, fitted, limits=None):
    """Start values of the other fitted parameters for the scan point name = x, from the tuning's HESSE covariance
    (the profile's linear prediction, exact for a quadratic objective): theta_j = theta^_j + rho_jp sigma_j (x - p^)
    / sigma_p, clipped into the limits; the tuned value where the tuning has no correlation for j (batch-jobs rule,
    2026-12-19: a later chunk of one side starts here instead of from the previous point's fit)."""
    par = doc['parameters']
    corr = doc.get('correlation') or {}
    names = list(corr.get('names', []))
    mat = np.asarray(corr.get('matrix', []), float)
    p = par[name]
    z = (x - p['value']) / p['error'] if p.get('error') else 0.0
    out = {}
    for j in fitted:
        v = float(par[j]['value'])
        if j != name and name in names and j in names and par[j].get('error'):
            v += mat[names.index(j), names.index(name)] * float(par[j]['error']) * z
        lo, hi = (limits or {}).get(j, (None, None))
        if lo is not None:
            v = max(v, lo)
        if hi is not None:
            v = min(v, hi)
        out[j] = v
    out[name] = float(x)
    return out


def chunk_points(points, per_job, chunk):
    """The points of one job: points[chunk * per_job:(chunk + 1) * per_job] (outward order kept)."""
    return points[chunk * per_job:(chunk + 1) * per_job]


def n_chunks(n_points, per_job):
    return -(-n_points // per_job) if n_points else 1


def reference_deviance(obj, data):
    """The objective at the tuned point (obj.theta0): the deviance, or for a quasi-likelihood tuning (bb-bias,
    2026-12-16) the quasi-likelihood sum with the bin variance held at the tuned point (as the tuning's last round)."""
    if getattr(obj, 'estimator', 'deviance') == 'quasi':
        obj.freeze_variance(obj.theta0, data)
    return float(obj.objective(obj.theta0, data))


def scan_side(obj, data, name, side, xhat, sigma, limits=None, sigmas=SCAN_SIGMAS, ref=None, fit_kw=None,
              points=None, start=None):
    """One side of the profile of `name`: a DataFrame, one row per point (parameter, side, k, x, deviance, delta,
    valid, edm, restarts, value_<p> of every fitted parameter). The fit's limits are the tuning's (limits =
    {name: (lo, hi)} for every parameter, or None for bbbar_fit.default_limits). points: the [(k, x)] to scan (a
    chunk of scan_points; default all of them); start: the first point's start values (default the tuned values);
    each later point starts from the previous point's fit."""
    if name not in obj.fitted:
        raise ValueError(f'{name} is not a fitted parameter of this objective')
    ref = reference_deviance(obj, data) if ref is None else ref
    quasi = getattr(obj, 'estimator', 'deviance') == 'quasi'
    if quasi:                       # the profile of the quasi-likelihood sum with V held at the tuned point
        obj.freeze_variance(obj.theta0, data)
    lims = limits if limits is not None else bf.default_limits(obj)
    start = dict(obj.theta0) if start is None else {**obj.theta0, **start}
    rows = []
    for k, x in (points if points is not None else scan_points(xhat, sigma, side, lims.get(name), sigmas)):
        st = dict(start)
        st[name] = x
        r = bf.minuit_fit(obj, data, fixed=(name,), start=st, limits=lims,
                          **dict(dict(ql_iterate=False) if quasi else {}, **(fit_kw or {})))
        row = dict(parameter=name, side=side, k=k, x=x, deviance=r['deviance'], delta=r['deviance'] - ref,
                   valid=bool(r['valid']), edm=r['edm'], restarts=len(r['restarts']))
        row.update({f'value_{n}': r['values'][n] for n in obj.fitted})
        rows.append(row)
        print(f'  {name} {side} k={k:+.2f}: delta {row["delta"]:.3f} (valid {row["valid"]})')
        if np.isfinite(r['deviance']):
            start = {**start, **r['values']}
    return pd.DataFrame(rows)


def _crossing(ks, deltas):
    """|k| where Delta first reaches 1 going outward from (0, 0) (linear in sqrt(Delta)); nan if it does not."""
    k_prev, s_prev = 0.0, 0.0
    for k, d in zip(ks, deltas):
        s = np.sqrt(max(d, 0.0))
        if s >= 1.0:
            return abs(k_prev) + (1.0 - s_prev) / (s - s_prev) * (abs(k) - abs(k_prev)) if s > s_prev else abs(k)
        k_prev, s_prev = k, s
    return np.nan


def evaluate(points, doc, sigmas=SCAN_SIGMAS):
    """Per parameter of `points` (rows of scan_side, scanned at `sigmas`): the V2 profile verdict, a DataFrame."""
    par = doc['parameters']
    rows = []
    for name, g in points.groupby('parameter', sort=False):
        p = par.get(name, {})
        row = dict(parameter=name, tuned=p.get('value'), hesse=p.get('error'),
                   at_limit=bool(p.get('at_limit', False)), near_limit=bool(p.get('near_limit', False)),
                   n_points=int(len(g)), n_invalid=int((~g.valid.astype(bool)).sum()),
                   min_delta=float(g.delta.min()) if len(g) else np.nan)
        monotone, judged_ok = True, True
        for side in SIDES:
            s = g[g.side == side].sort_values('k', key=abs)
            ks, ds = s.k.to_numpy(float), s.delta.to_numpy(float)
            steps = np.diff(np.concatenate([[0.0], ds]))
            monotone &= bool(np.all(steps >= -MONOTONE_TOL)) if len(ds) else True
            ratio = _crossing(ks, ds)
            n_planned = len(sigmas)
            # stopped by the fit's limit before Delta = 1, and before the profile could be judged too wide: a side
            # that reached |k| >= 1 + tol with Delta < 1 is already wider than allowed and is judged (fails)
            reach = float(np.max(np.abs(ks))) if len(ks) else 0.0
            limit = len(ks) < n_planned and np.isnan(ratio) and reach < 1.0 + PROFILE_SIGMA_TOL
            row[f'sigma_{side}'] = ratio
            row[f'reach_{side}'] = reach
            row[f'limit_{side}'] = bool(limit) or (len(ks) == 0)
            if not row[f'limit_{side}']:
                judged_ok &= bool(np.isfinite(ratio) and abs(ratio - 1.0) <= PROFILE_SIGMA_TOL)
        row['lower_minimum'] = bool(len(g) and row['min_delta'] < -LOWER_MIN_TOL)
        row['monotone'] = bool(monotone)
        row['near_parabolic'] = bool(judged_ok)
        row['passed'] = bool(not row['lower_minimum'] and row['monotone'] and row['near_parabolic']
                             and row['n_invalid'] == 0)
        # scan-limit-rule: at a limit and failing only the width criterion -> reported, not judged
        row['limit_reported'] = bool(not row['passed'] and row['at_limit'] and not row['lower_minimum']
                                     and row['monotone'] and row['n_invalid'] == 0)
        rows.append(row)
    return pd.DataFrame(rows)


SCAN_LIMIT_RULE = ('scan-limit-rule (user 2026-12-19): a parameter at a limit in the tuning whose profile fails '
                   'only the width criterion is reported (v2_limit_reported), not judged; a lower minimum, a '
                   'non-monotone side or an invalid fit still fail it')


def verdict(summary, sigmas=SCAN_SIGMAS):
    if len(summary) and 'limit_reported' not in summary:
        summary = summary.assign(limit_reported=False)
    judged_bad = (~summary.passed & ~summary.limit_reported) if len(summary) else None
    ok = bool(len(summary) and not judged_bad.any())
    bad = summary.loc[judged_bad, 'parameter'].tolist() if len(summary) else []
    rep = summary.loc[summary.limit_reported, 'parameter'].tolist() if len(summary) else []
    lim = summary.loc[judged_bad & (summary.at_limit | summary.near_limit), 'parameter'].tolist() \
        if len(summary) else []
    return dict(v2_profiles_passed=ok, v2_failed=bad, v2_failed_at_limit=lim, v2_limit_reported=rep,
                scan_rule=SCAN_LIMIT_RULE,
                lower_minimum=summary.loc[summary.lower_minimum, 'parameter'].tolist() if len(summary) else [],
                criteria=dict(scan_sigmas=[float(k) for k in sigmas], profile_sigma_tol=PROFILE_SIGMA_TOL,
                              monotone_tol=MONOTONE_TOL, lower_min_tol=LOWER_MIN_TOL))


def plot(points, summary, path, title):
    """US Letter PDF: Delta against k per parameter, with the parabola k^2."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    recs = summary.to_dict('records')
    kk = np.linspace(-3, 3, 200)
    with PdfPages(path) as pdf:
        for i0 in range(0, max(len(recs), 1), 12):
            fig, axes = plt.subplots(4, 3, figsize=(8.5, 11))
            fig.suptitle(f'{title}: profile scans, Delta deviance vs (p - tuned) / HESSE\n'
                         f'V2: one minimum, crossing of Delta = 1 within {PROFILE_SIGMA_TOL:.0%} of HESSE', fontsize=9)
            for ax, r in zip(axes.flat, recs[i0:i0 + 12]):
                g = points[points.parameter == r['parameter']]
                ax.plot(kk, kk ** 2, color='0.6', lw=1, label='parabola')
                for side in SIDES:
                    s = g[g.side == side].sort_values('k', key=abs)
                    ks = np.concatenate([[0.0], s.k.to_numpy(float)])
                    ds = np.concatenate([[0.0], s.delta.to_numpy(float)])
                    ax.plot(ks, ds, 'o-', color='C0', ms=2.5, lw=1)
                    bad = ~s.valid.astype(bool)
                    ax.plot(s.k[bad], s.delta[bad], 'x', color='C3', ms=5)
                ax.axhline(1.0, color='k', lw=0.5, ls=':')
                ax.set_ylim(min(-0.5, float(g.delta.min()) if len(g) else 0), 10)
                lim = ' (at/near limit)' if r['at_limit'] or r['near_limit'] else ''
                ax.set_title(f"{r['parameter']}{lim}\nsigma lo {r['sigma_lo']:.2f}, hi {r['sigma_hi']:.2f}: "
                             f"{'pass' if r['passed'] else 'reported (at limit)' if r.get('limit_reported') else 'FAIL'}",
                             fontsize=7, color='k' if r['passed'] or r.get('limit_reported') else 'C3')
                ax.tick_params(labelsize=6)
            for ax in list(axes.flat)[len(recs[i0:i0 + 12]):]:
                ax.axis('off')
            fig.tight_layout(rect=(0, 0, 1, 0.95))
            pdf.savefig(fig)
            plt.close(fig)


def data_hists(obj, data):
    """{term: data histogram} from data candidates {channel: {region: DataFrame}} (bbbar_io.data_histograms)."""
    return bio.data_histograms(obj, data)
