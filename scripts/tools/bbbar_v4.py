"""The V4 cross-predictions of the BBbar tuning (validation ladder rung V4; v4-xpred, user 2026-12-19;
docs/PART_B_PLAN.md section 13, docs/BBBAR_FIT.md).

V4 rule (PART_B_PLAN section 13): fit CC-comb alone, predict WC-comb, and the reverse; the mismatch Delta sets
u = |Delta| / D (D the composition distance of the two regions, BBBAR_MODEL section 3.3); fail if |Delta| > 2 x its
propagated uncertainty. Design (user 2026-12-19, "implement it with the target nuisances refit"):

  * inputs: two single-region tunings of scripts/5_BBbkg_tuning.py (--regions CC-comb, --regions WC-comb) with the
    same settings (fit model, channels, runs, p*_D form, fake-D tilt, estimator, alpha, CR cut, fixed parameters;
    run order and an unset cut of older tunings do not count; kinematic-2d-plus-roe refused);
  * per direction (source -> target): the shared parameters (every BBbar model parameter of bbbar_model.PARAMETERS,
    which set the comb + hadB prediction, and theta_fakeTracks_<ch>, shared by the regions) are held at the source
    tuning's values; the target region's own nuisances (norm_fakeD, tilt_fakeD, theta_qq per channel: the fake D
    and the continuum, which a region tuning always fits) are refitted on the target data, D_M window and sidebands
    (the sidebands pin the fake D), with the target tuning's objective (binning, priors, estimator);
  * Delta = (data - prediction) / (predicted BBbar model yield, comb + hadB) summed over the target's D_M-window
    bins in the fit mask, per channel and for e + mu (comb + hadB = bkg_combinatorial and bkg_hadronicB_secondaryL;
    the 'model' group also holds fakeL and the signal and normalization modes, review 2026-12-19);
  * sigma_Delta^2 = (g_s + g_eta R) C_s (g_s + g_eta R)^T + sum_i a_i^2 V_i + b^T P_ee b, over the comb + hadB
    yield^2 (a nuisance ending its refit at a limit is held there: flagged, left out of R and b):
      - the first term: the source tuning's HESSE covariance C_s over its free shared parameters (nu_nonres with its
        V1 toy spread 0.90, as V3), propagated to the window yield with the target nuisances refitted (linear:
        R = -F_ee^-1 F_es, F the Gauss-Newton Fisher information of the target objective, data part J^T V^-1 J plus
        the priors of the nuisances; g = d (window yield) / d theta);
      - the second: data and MC statistics (V = Poisson + MC sum w^2 + continuum shape, bbbar_fit.Objective.variance)
        of every target bin, with the nuisance refit's response to them, a_i = [i in window] - alpha_t g_eta
        F_ee^-1 J_eta,i / V_i;
      - the third: the priors of the refitted nuisances (theta_qq), b^T P_ee b, b = F_ee^-1 g_eta, P_ee their prior
        half-Hessian (review 2026-12-19);
  * passed (per channel e, mu) = refit valid and |Delta| <= 2 sigma_Delta; V4 passed = both directions, both
    channels. The e + mu row is reported, not judged;
  * u = |Delta| / D and u_err = sigma_Delta / D for the class sets all, no_N1N2, no_model (D of the D_M window, view
    both, from csv_output/bbbar_composition_distances.csv; the set used is fixed at B6);
  * also reported: Delta at the target's own tuning (Delta_own, near 0 by construction), and per target term the
    Barlow-Beeston-lite deviance at the cross-prediction and at the target's own tuning (the shape check).
"""
import datetime
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bbbar_fit as bf            # noqa: E402
import bbbar_io as bio            # noqa: E402
import bbbar_model as bm          # noqa: E402
import bbbar_v3 as bv3            # noqa: E402

N_SIGMA = 2.0
CLASS_SETS = ('all', 'no_N1N2', 'no_model')
MODEL_GROUP = 'model'
# the denominator of Delta: comb + hadB only (the 'model' group also holds fakeL, signal and normalization modes,
# other signal; review 2026-12-19)
COMB_HADB = tuple(bf.COMPONENT_SIDES)
AT_LIMIT_TOL = 1e-3            # a refitted nuisance within this of a limit is held there in the propagation
DECISION = 'v4-xpred (user 2026-12-19)'
DISTANCES_CSV = os.path.join(bio.ROOT, 'csv_output', 'bbbar_composition_distances.csv')
SAME_SETTINGS = ('fit_model', 'channels', 'runs', 'joint_channels', 'pd_form', 'fakeD_tilt', 'estimator', 'alpha',
                 'comb_cut', 'fixed')
NOT_FOR_V4 = ('kinematic-2d-plus-roe',)   # study model: every event enters twice (M6.3)
CRITERIA = dict(
    n_sigma=N_SIGMA,
    passed='per direction and channel (e, mu): target refit valid and |Delta| <= 2 sigma_Delta; e + mu reported',
    delta='(data - prediction) / predicted BBbar model (comb + hadB) yield, D_M-window bins in the fit mask',
    shared='bbbar_model.PARAMETERS and theta_fakeTracks_<ch> at the source tuning values',
    refit="the target region's norm_fakeD, tilt_fakeD, theta_qq per channel on the target window + sidebands",
    sigma_parameters='source HESSE covariance over its free shared parameters (nu_nonres sigma 0.90), linear, '
                     'with the target nuisances refitted (R = -F_ee^-1 F_es)',
    sigma_statistics='Poisson + MC sum w^2 + continuum shape of every target bin, with the refit response',
    sigma_prior='the priors of the refitted nuisances (theta_qq), b^T P b with b = F_ee^-1 g_eta (review 2026-12-19)',
    at_limit='a refitted nuisance ending within 1e-3 of a limit is held there in the propagation (flagged)',
    model_yield='comb + hadB (bkg_combinatorial, bkg_hadronicB_secondaryL) only',
    u='|Delta| / D, D = composition distance of the D_M window (view both) per class set and channel')


def is_shared(name):
    """A parameter shared by the regions: a BBbar model parameter or the per-channel fakeTracks normalization."""
    return name in bm.PARAMETERS or name.startswith('theta_fakeTracks_')


def own_names(names, region):
    """The region's own nuisances among names (norm_fakeD_<region>_<ch>, tilt_fakeD_..., theta_qq_...)."""
    return [n for n in names if f'_{region}_' in n and not is_shared(n)]


def check_pair(source_doc, target_doc):
    """(source region, target region) of two single-region tunings with the same settings; raises otherwise."""
    for doc in (source_doc, target_doc):           # before tuning_settings, which may fail first on such a tuning
        fm = (doc.get('config') or {}).get('fit_model')
        if fm in NOT_FOR_V4:
            raise ValueError(f'v4: fit model {fm} is a study model (events enter twice): not for V4')
    s, t = bio.tuning_settings(source_doc), bio.tuning_settings(target_doc)
    for lab, ts in (('source', s), ('target', t)):
        if len(ts['regions']) != 1:
            raise ValueError(f'v4: the {lab} tuning fits {list(ts["regions"])}: a single-region tuning is needed '
                             f'(5_BBbkg_tuning.py --regions CC-comb or --regions WC-comb)')
    if s['regions'] == t['regions']:
        raise ValueError(f'v4: source and target are the same region {s["regions"][0]}')

    def norm(ts, k):
        v = ts.get(k)
        if k in ('runs', 'fixed', 'channels'):
            return sorted(v or [])
        if k == 'comb_cut':                      # None (tunings before b5-settings) = lgb_comb: script 13 checks both
            return None if v is None else bio.normalize_cut(v)   # against the current cut (check_comb_cut)
        return v
    diff = [k for k in SAME_SETTINGS if norm(s, k) != norm(t, k)
            and not (k == 'comb_cut' and None in (norm(s, k), norm(t, k)))]
    if diff:
        raise ValueError('v4: the two tunings differ in ' +
                         ', '.join(f'{k} ({s.get(k)!r} vs {t.get(k)!r})' for k in diff))
    return s['regions'][0], t['regions'][0]


def read_distances(path=DISTANCES_CSV):
    """The composition distances table (bbbar_model.composition_distances output), or None if absent."""
    return pd.read_csv(path) if path and os.path.exists(path) else None


def distance(dist, a, b, class_set, channel):
    """D of the D_M window, view both, between regions a and b (either order); nan if absent."""
    if dist is None:
        return np.nan
    sel = dist[(dist['dm_region'] == 'window') & (dist['view'] == 'both') & (dist['class_set'] == class_set)
               & (dist['channel'] == channel)
               & (((dist['x'] == a) & (dist['y'] == b)) | ((dist['x'] == b) & (dist['y'] == a)))]
    return float(sel['D'].iloc[0]) if len(sel) else np.nan


# ------------------------------------------------------------------------------------------------
# one direction
# ------------------------------------------------------------------------------------------------
def target_objective(samples, target_doc, W):
    """The target tuning's objective (bbbar_io.tuning_objective: its binning, priors, estimator) and data."""
    return bio.tuning_objective(samples, target_doc, W)


def refit(obj, dat, shared, eta):
    """Refit the nuisances eta with the shared parameters held at `shared` (minuit_fit, the target's estimator).
    Returns (point, minuit result)."""
    bio.move_to(obj, shared)
    obj.fitted = list(eta)
    res = bf.minuit_fit(obj, dat, two_stage=())
    p = obj.params(np.array([res['values'][n] for n in eta]))
    return p, res


def window_terms(obj, channels):
    return [t for t in obj.terms if bv3.interval_of(t) == 'win' and bio.term_channel(t) in channels]


def linear_response(obj, p, s_names, eta):
    """Gauss-Newton pieces at p over s_names + eta: (Jt, nus, V, Fee, R, Pee): Pee the nuisances' prior
    half-Hessian; R = -Fee^-1 Fes the response of the refitted
    nuisances to the shared parameters; Fee includes the nuisances' priors."""
    keep = list(obj.fitted)
    try:
        obj.fitted = list(s_names) + list(eta)
        Jt = obj.jac_theta(p)
        nus = obj.nu(p)
        K = obj.fisher_parts(p, Jt, nus)
        obj.fitted = list(eta)
        Pee = obj.prior_half_hessian(p)
    finally:
        obj.fitted = keep
    ns = len(s_names)
    Fee = K[ns:, ns:] + Pee
    Fes = K[ns:, :ns]
    R = -np.linalg.solve(Fee, Fes) if len(eta) else np.zeros((0, ns))
    V = {t.name: np.asarray(obj.variance(t, nus[t.name], p), dtype=float) for t in obj.terms}
    return Jt, nus, V, Fee, R, Pee


def window_gradient(obj, lin, s_names, eta, terms):
    """(g_s + g_eta R, b = Fee^-1 g_eta): the profiled gradient of the summed window prediction over `terms` with
    respect to the shared parameters, and the nuisance part used by stat_coefficients."""
    Jt, nus, V, Fee, R = lin[:5]
    ns = len(s_names)
    g = np.zeros(ns + len(eta))
    for t in terms:
        g += Jt[t.name][obj.mask[t.name]].sum(axis=0)
    gs = g[:ns] + (g[ns:] @ R if len(eta) else 0.0)
    b = np.linalg.solve(Fee, g[ns:]) if len(eta) else np.zeros(0)
    return gs, b


def stat_coefficients(obj, lin, s_names, b, terms):
    """{term: a over its masked bins}: d (window data - window prediction) / d n_i with the nuisances refitted,
    a_i = [i in window] - alpha_t J_eta,i b / V_i."""
    Jt, nus, V, Fee, R = lin[:5]
    ns = len(s_names)
    names = {t.name for t in terms}
    out = {}
    for t in obj.terms:
        m = obj.mask[t.name]
        Je = obj._shape_jac(t, nus[t.name], Jt[t.name])[m][:, ns:]
        out[t.name] = (1.0 if t.name in names else 0.0) - t.alpha * (Je @ b) / V[t.name][m]
    return out


def window_sigma(obj, lin, s_names, eta, C_s, terms):
    """(var_parameters, var_statistics, var_prior) of the summed window prediction over `terms` (module docstring):
    var_prior = b^T P_ee b, the spread of the refitted nuisances from their priors (theta_qq; the data part of their
    spread is in var_statistics; review 2026-12-19)."""
    V = lin[2]
    gs, b = window_gradient(obj, lin, s_names, eta, terms)
    var_par = float(gs @ C_s @ gs)
    var_prior = float(b @ lin[5] @ b) if len(eta) else 0.0
    var_stat = 0.0
    for name, a in stat_coefficients(obj, lin, s_names, b, terms).items():
        v = V[name][obj.mask[name]]
        ok = np.isfinite(v) & (v > 0)
        var_stat += float((a[ok] ** 2 * v[ok]).sum())
    return var_par, var_stat, var_prior


def comb_hadb(obj, t, p):
    """The predicted comb + hadB histogram of term t at p (the model-group Parts of those two components)."""
    h = np.zeros(t.n_bins)
    for part, hp in zip(obj.parts.get(t.name, ()), obj.part_hists(t, p)):
        if part.group == MODEL_GROUP and part.component in COMB_HADB:
            h += obj.group_scale(part.group, p) * hp
    return h


def sums(obj, p, dat, terms):
    """(data, prediction, comb + hadB prediction) summed over the masked bins of `terms` at p."""
    n = nu = y = 0.0
    for t in terms:
        m = obj.mask[t.name]
        n += float(np.asarray(dat[t.name], dtype=float)[m].sum())
        nu += float(obj.nu_term(t, p)[m].sum())
        y += float(comb_hadb(obj, t, p)[m].sum())
    return n, nu, y


def cross_predict(samples, data, source_doc, target_doc, W, sigma_override=None, dist=None):
    """One direction: (rows per channel, rows per target term, info dict). samples / data {channel: {region: ...}}
    must hold the target region."""
    src_reg, tgt_reg = check_pair(source_doc, target_doc)
    if sigma_override is None:
        sigma_override = bv3.default_sigma(source_doc)
    names, C, source = bv3.tuning_covariance(source_doc, sigma_override)
    s_names = [n for n in names if is_shared(n)]
    idx = [names.index(n) for n in s_names]
    C_s = C[np.ix_(idx, idx)]
    obj = target_objective(samples, target_doc, W)
    dat = bio.data_histograms(obj, data)
    p_own = dict(obj.theta0)                      # tuning_objective moved it to the target's tuned values
    eta = own_names(obj.fitted, tgt_reg)
    missing = [n for n in own_names([nm.name for nm in obj.norms], tgt_reg) if n not in eta]
    shared = {n: v for n, v in bio.tuning_settings(source_doc)['tuned'].items() if is_shared(n)}
    unknown = [n for n in list(shared) + s_names if n not in obj.theta0]
    if unknown:
        raise ValueError(f'v4: the target objective lacks the shared parameters {unknown}')
    p, res = refit(obj, dat, shared, eta)
    lims = res.get('limits') or {}
    at_limit = [n for n in eta if any(b is not None and abs(p[n] - b) <= AT_LIMIT_TOL for b in lims.get(n, ()))]
    eta_lin = [n for n in eta if n not in at_limit]       # held at their limit in the propagation
    lin = linear_response(obj, p, s_names, eta_lin)
    channels = list(bio.tuning_settings(target_doc)['channels'])
    rows = []
    for ch in channels + (['all'] if len(channels) > 1 else []):
        chs = channels if ch == 'all' else [ch]
        terms = window_terms(obj, chs)
        n, nu, y = sums(obj, p, dat, terms)
        _, nu_own, y_own = sums(obj, p_own, dat, terms)
        vp, vs, vq = window_sigma(obj, lin, s_names, eta_lin, C_s, terms)
        d = (n - nu) / y
        sig = np.sqrt(vp + vs + vq) / y
        r = dict(source=src_reg, target=tgt_reg, channel=ch, n_data=n, pred=nu, pred_model=y,
                 model_fraction=y / nu, delta=d, sigma_par=np.sqrt(vp) / y, sigma_stat=np.sqrt(vs) / y,
                 sigma_prior=np.sqrt(vq) / y, sigma=sig,
                 delta_over_sigma=d / sig, delta_own=(n - nu_own) / y_own, pred_own=nu_own,
                 judged=ch != 'all', refit_valid=bool(res['valid']),
                 passed=bool(res['valid'] and abs(d) <= N_SIGMA * sig) if ch != 'all' else np.nan)
        for cs in CLASS_SETS:
            D = distance(dist, src_reg, tgt_reg, cs, ch)
            r[f'D_{cs}'] = D
            r[f'u_{cs}'] = abs(d) / D if D > 0 else np.nan
            r[f'u_err_{cs}'] = sig / D if D > 0 else np.nan
        rows.append(r)
    dev_x = obj.deviance_terms(p, dat)
    dev_o = obj.deviance_terms(p_own, dat)
    trows = []
    for t in obj.terms:
        m = obj.mask[t.name]
        k = int(m.sum())
        trows.append(dict(source=src_reg, target=tgt_reg, term=t.name, channel=bio.term_channel(t),
                          interval=bv3.interval_of(t), n_bins=k,
                          n_data=float(np.asarray(dat[t.name], dtype=float)[m].sum()),
                          pred=float(obj.nu_term(t, p)[m].sum()), pred_own=float(obj.nu_term(t, p_own)[m].sum()),
                          deviance=dev_x[t.name], p_deviance=float(stats.chi2.sf(dev_x[t.name], k)),
                          deviance_own=dev_o[t.name], delta_deviance=dev_x[t.name] - dev_o[t.name]))
    info = dict(source=src_reg, target=tgt_reg, shared_free=s_names, covariance_source=source,
                sigma_override=dict(sigma_override), refitted=eta, not_refitted=missing, at_limit=at_limit,
                refit=dict(valid=bool(res['valid']), estimator=res.get('estimator'),
                           values={n: res['values'][n] for n in eta}, errors={n: res['errors'][n] for n in eta},
                           own={n: p_own[n] for n in eta}),
                shared_values=shared)
    return rows, trows, info


# ------------------------------------------------------------------------------------------------
# both directions and outputs
# ------------------------------------------------------------------------------------------------
def _plain(o):
    return bv3._plain(o)


def run_v4(samples, data, docs, W, tag, out_dir, plot_dir, sigma_override=None, dist=None, plots=True,
           tunings=None):
    """Both directions of docs {region: single-region tuning dict}: writes <out_dir>/bbbar_v4_<tag>.csv (per
    direction and channel), _terms.csv (per target term), .json (verdict) and with plots
    <plot_dir>/bbbar_v4_<tag>.pdf (US Letter). Returns (table, term table, verdict)."""
    regs = list(docs)
    if len(regs) != 2:
        raise ValueError(f'v4: two single-region tunings are needed, got {regs}')
    rows, trows, infos = [], [], []
    for a, b in ((regs[0], regs[1]), (regs[1], regs[0])):
        r, tr, info = cross_predict(samples, data, docs[a], docs[b], W, sigma_override=sigma_override, dist=dist)
        rows += r
        trows += tr
        infos.append(info)
    table, terms = pd.DataFrame(rows), pd.DataFrame(trows)
    judged = table[table['judged']]
    failed = [f'{x.source}->{x.target} {x.channel}' for x in judged.itertuples() if not x.passed]
    ver = dict(meta=dict(written_by='scripts/13_BBbkg_cross_prediction.py (scripts/tools/bbbar_v4.py)',
                         date=datetime.date.today().isoformat(), decisions=DECISION,
                         tunings=tunings or {}, distances=dist is not None),
               v4_passed=not failed, failed=failed, criteria=CRITERIA, directions=infos,
               rows=table.to_dict(orient='records'))
    os.makedirs(out_dir, exist_ok=True)
    csv = os.path.join(out_dir, f'bbbar_v4_{tag}.csv')
    tcsv = os.path.join(out_dir, f'bbbar_v4_{tag}_terms.csv')
    js = os.path.join(out_dir, f'bbbar_v4_{tag}.json')
    table.to_csv(csv, index=False)
    terms.to_csv(tcsv, index=False)
    print_table(table)
    print(f"V4: {'PASSED' if not failed else 'FAILED ' + str(failed)}")
    if plots:
        pdf = os.path.join(plot_dir, f'bbbar_v4_{tag}.pdf')
        plot_v4(table, pdf, title=f'BBbar V4 cross-predictions {tag} ({ver["meta"]["date"]})')
        print(f'wrote {pdf}')
    with open(js, 'w') as f:                       # the verdict last: it exists only when V4 completed
        json.dump(_plain(ver), f, indent=1, allow_nan=False)
    print(f'wrote {csv}, {tcsv} and {js}')
    return table, terms, ver


def print_table(table):
    cols = ['source', 'target', 'channel', 'n_data', 'pred', 'model_fraction', 'delta', 'sigma_par', 'sigma_stat',
            'sigma_prior', 'sigma', 'delta_over_sigma', 'delta_own', 'passed', 'u_all', 'u_no_N1N2', 'u_no_model']
    with pd.option_context('display.width', 250, 'display.float_format', '{:.4g}'.format):
        print(table[[c for c in cols if c in table]].to_string(index=False))


def plot_v4(table, path, title=''):
    """One US Letter page: Delta with +-sigma and the +-2 sigma limit per direction and channel."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 11))
    ax.set_position([0.3, 0.45, 0.62, 0.45])
    lab = [f'{r.source} -> {r.target}, {r.channel}' for r in table.itertuples()]
    y = np.arange(len(table))[::-1]
    d, s = table['delta'].to_numpy(dtype=float), table['sigma'].to_numpy(dtype=float)
    ax.barh(y, 2 * N_SIGMA * s, left=-N_SIGMA * s, color='0.88', height=0.6, label=f'+-{N_SIGMA:g} sigma (limit)')
    col = ['C0' if not j else ('C2' if ok else 'C3') for j, ok in zip(table['judged'], table['passed'])]
    for yi, di, si, c in zip(y, d, s, col):
        ax.errorbar(di, yi, xerr=si, fmt='o', color=c, ms=5)
    ax.axvline(0, color='k', lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(lab, fontsize=9)
    ax.set_xlabel('Delta = (data - prediction) / predicted comb + hadB, D_M window')
    ax.set_title(title, fontsize=10)
    ax.legend(loc='lower right', fontsize=8)
    txt = ('green: passed, red: failed (|Delta| > 2 sigma), blue: e + mu (reported)\n'
           'sigma = source tuning covariance (target nuisances refitted) + data and MC statistics')
    fig.text(0.08, 0.36, txt, fontsize=8, va='top')
    fig.savefig(path)
    plt.close(fig)
