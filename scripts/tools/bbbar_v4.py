"""The V4 cross-predictions of the BBbar tuning (validation ladder rung V4; v4-xpred, user 2026-12-19;
docs/details/PART_B_PLAN.md section 13, docs/details/BBBAR_FIT.md).

V4 rule (PART_B_PLAN section 13): fit CC-comb alone, predict WC-comb, and the reverse; the mismatch Delta sets
u = |Delta| / D (D the composition distance of the two regions, BBBAR_MODEL section 3.3); fail if |Delta| > 2 x its
propagated uncertainty. Design (user 2026-12-19, "implement it with the target nuisances refit"):

  * inputs: two single-region tunings of scripts/5_BBbkg_tuning.py (--regions CC-comb, --regions WC-comb) with the
    same settings (fit model, channels, runs, p*_D form, fake-D tilt and window factor, estimator, alpha, CR cut,
    fixed parameters;
    run order and an unset cut of older tunings do not count; kinematic-2d-plus-roe refused; the study factor k_dpup
    of b6-dplus-diag may differ: a --dplus-up CC-only tuning pairs with a plain WC-only one);
  * per direction (source -> target): the shared parameters (every BBbar model parameter of bbbar_model.PARAMETERS,
    which set the comb + hadB prediction, and theta_fakeTracks_<ch>, shared by the regions) are held at the source
    tuning's values (k_dpup, b6-dplus-diag: the source's value if it fitted it, else 0, also when the target fitted
    it); the target region's own nuisances (norm_fakeD, tilt_fakeD, theta_qq per channel: the fake D
    and the continuum, which a region tuning always fits; with the fdwin study also win_fakeD_<region>, shared by e
    and mu) are refitted on the target data, D_M window and sidebands (the sidebands pin the fake D; with fdwin the
    window fake D is free, which can take up part of a window gap), with the target tuning's objective (binning,
    priors, estimator);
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
    both, nominal c; B7 uses the set all, user 2026-12-22). D is computed from the loaded MC samples
    (sample_distances), so it belongs to the control-region cut of the run (b7-cut, 2026-12-22; until then it was
    read from csv_output/bbbar_composition_distances.csv, which holds D at lgb_comb only);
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
import bbbar_cutscan as bcs       # noqa: E402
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
SAME_SETTINGS = ('fit_model', 'channels', 'runs', 'joint_channels', 'pd_form', 'fakeD_tilt', 'fakeD_win', 'pv_up',
                 'estimator', 'alpha', 'comb_cut', 'fixed')
NOT_FOR_V4 = ('kinematic-2d-plus-roe',)   # study model: every event enters twice (M6.3)
CRITERIA = dict(
    n_sigma=N_SIGMA,
    passed='per direction and channel (e, mu): target refit valid and |Delta| <= 2 sigma_Delta; e + mu reported',
    delta='(data - prediction) / predicted BBbar model (comb + hadB) yield, D_M-window bins in the fit mask',
    shared='bbbar_model.PARAMETERS and theta_fakeTracks_<ch> at the source tuning values (the study factor k_dpup, '
           'b6-dplus-diag: 0 when the source did not fit it)',
    refit="the target region's norm_fakeD, tilt_fakeD, theta_qq per channel (and with the fdwin study its "
          "win_fakeD_<region>, shared by e and mu) on the target window + sidebands",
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
    """The region's own nuisances among names (norm_fakeD_<region>_<ch>, tilt_fakeD_..., theta_qq_..., and the
    fdwin window factor win_fakeD_<region>)."""
    return [n for n in names if (f'_{region}_' in n or n == bm.WIN_NORM.format(region=region)) and not is_shared(n)]


def setting_differences(s, t):
    """The names in SAME_SETTINGS that differ between two tunings (bbbar_io.tuning_settings of each)."""
    def norm(ts, k):
        v = ts.get(k)
        if k == 'fixed':                         # k_pv off is in the fixed list of plain tunings from 2026-12-21 on
            return sorted(n for n in (v or []) if (n != bm.PV_PARAM or ts.get('pv_up'))   # (b6-dplus)
                          and n != bm.DPUP_PARAM)       # the study factor may differ (b6-dplus-diag)
        if k in ('runs', 'channels'):
            return sorted(v or [])
        if k == 'comb_cut':                      # None (tunings before b5-settings) = lgb_comb: script 13 checks both
            return None if v is None else bio.normalize_cut(v)   # against the current cut (check_comb_cut)
        return v
    return [k for k in SAME_SETTINGS if norm(s, k) != norm(t, k)
            and not (k == 'comb_cut' and None in (norm(s, k), norm(t, k)))]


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

    diff = setting_differences(s, t)
    if diff:
        raise ValueError('v4: the two tunings differ in ' +
                         ', '.join(f'{k} ({s.get(k)!r} vs {t.get(k)!r})' for k in diff))
    return s['regions'][0], t['regions'][0]


def read_u(v4):
    """(u, u_err) of a V4 verdict JSON of scripts/13 (path or dict): CC-comb -> WC-comb, e + mu, class set all."""
    doc = json.load(open(v4)) if isinstance(v4, str) else v4
    for r in doc['rows']:
        if r['source'] == 'CC-comb' and r['target'] == 'WC-comb' and r['channel'] == 'all':
            return float(r['u_all']), float(r['u_err_all'])
    raise ValueError('the V4 file has no CC-comb -> WC-comb row of e + mu')


def sample_distances(samples, a='CC-comb', b='WC-comb'):
    """D(a, b) of the MC samples {channel: {region: {component: DataFrame}}} themselves, per channel and for all
    channels together, for every class set: the columns of bbbar_model.composition_distances (D_M window, view both)
    plus D_err and D_noise (MC statistics, bbbar_cutscan.distance)."""
    chs, rows = list(samples), []
    for lab in chs + (['all'] if len(chs) > 1 else []):
        x, y = (bcs.class_shares([samples[ch][r] for ch in (chs if lab == 'all' else [lab])]) for r in (a, b))
        for cs in CLASS_SETS:
            D, err, noise = bcs.distance(x, y, cs)
            rows.append(dict(dm_region='window', channel=lab, view='both', class_set=cs, x=a, y=b, D=D, D_err=err,
                             D_noise=noise))
    return pd.DataFrame(rows)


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


# moved together as well (v4-split, user 2026-12-19): single parameters do not add up (pd_kt and pd_beta compensate)
SPLIT_GROUPS = {'N1+r_SL': ('N1', 'r_SL'), 'pD_form': ('pd_kt', 'pd_beta')}
REST = 'all_but_N1+r_SL'                        # every differing shared parameter except N1 and r_SL, moved together
STEP_MIN = 1e-6                                 # a parameter whose two values differ by less (relative) is skipped


def window_preds(obj, p, channel_sets):
    """{channel label: summed window prediction over the masked bins} at p."""
    out = {}
    for ch, chs in channel_sets.items():
        out[ch] = sum(float(obj.nu_term(t, p)[obj.mask[t.name]].sum()) for t in window_terms(obj, chs))
    return out


def at_limit_names(p, eta, lims):
    """The nuisances of eta within AT_LIMIT_TOL of one of their limits ({name: (lo, hi)}) at p."""
    return [n for n in eta if any(b is not None and abs(p[n] - b) <= AT_LIMIT_TOL for b in lims.get(n, ()))]


def split_delta(obj, dat, p_own, p_x, own_shared, src_shared, s_names, eta, channel_sets, one_at_a_time=True,
                lims=None, n_data=None):
    """The per-parameter split of Delta (v4-split, user 2026-12-19). Delta = (n - nu_x) / y_x and, with the same
    y_x, (n - nu_own) / y_x + T, T = -(nu_x - nu_own) / y_x the shift from moving every shared parameter from the
    target's own tuned value to the source value (the nuisances refitted each time). Per shared parameter k whose
    two values differ, its part of T:
      * lin_own, lin_cross: -g'_k (theta_src,k - theta_own,k) / y_x with g' the profiled window gradient
        (window_gradient: nuisances refitted, linear) at the own and at the cross point; lin_mean their mean
        (trapezoid);
      * exact (one_at_a_time): -(nu(k moved alone, nuisances refitted) - nu_own) / y_x;
    and the groups of SPLIT_GROUPS and REST (every differing parameter but N1 and r_SL) moved together (exact; the
    single parts need not add up: parameters compensate each other, e.g. the p*_D form's pd_kt and pd_beta). Rows per
    channel label of channel_sets, plus 'total' (T exact = the actual shift; lin_* = the sums of the linear parts,
    sum_exact_single = the sum of the single exact parts; gap_own = (n - nu_own) / y_x and delta = gap_own + T, so the
    identity can be read off; n_data {channel label: window data}). Parameters whose values differ by less than
    STEP_MIN (relative) are left out. The exact refits free every nuisance of eta within its limits, as the cross
    refit; the linear parts leave out a nuisance at a limit at that point (lims {name: (lo, hi)}; review 2026-12-19).
    obj.theta0 is restored at the end. Returns a DataFrame."""
    lims = lims or {}
    theta0 = dict(obj.theta0)
    diff = [n for n in src_shared if n in own_shared
            and abs(src_shared[n] - own_shared[n]) > STEP_MIN * max(1.0, abs(own_shared[n]))]
    sx = window_preds(obj, p_x, channel_sets)
    so = window_preds(obj, p_own, channel_sets)
    ys = {ch: sum(float(comb_hadb(obj, t, p_x)[obj.mask[t.name]].sum()) for t in window_terms(obj, chs))
          for ch, chs in channel_sets.items()}
    lin_names = [n for n in s_names if n in diff]
    grads = {}
    for lab, pt in (('own', p_own), ('cross', p_x)):
        e = [n for n in eta if n not in at_limit_names(pt, eta, lims)]
        lin = linear_response(obj, pt, lin_names, e)
        grads[lab] = {ch: window_gradient(obj, lin, lin_names, e, window_terms(obj, chs))[0]
                      for ch, chs in channel_sets.items()}
    exact = {}
    if one_at_a_time:
        moves = [(n, (n,)) for n in diff] + [(g, ns) for g, ns in SPLIT_GROUPS.items() if all(n in diff for n in ns)]
        rest = tuple(n for n in diff if n not in SPLIT_GROUPS['N1+r_SL'])
        if rest and all(n in diff for n in SPLIT_GROUPS['N1+r_SL']):
            moves.append((REST, rest))
        for lab, ns in moves:
            q, res = refit(obj, dat, dict(own_shared, **{n: src_shared[n] for n in ns}), eta)
            exact[lab] = (window_preds(obj, q, channel_sets), bool(res['valid']))
    bio.move_to(obj, theta0)                     # theta0 as on entry (the refits moved the shared values)
    rows = []
    for ch in channel_sets:
        y = ys[ch]
        tot = -(sx[ch] - so[ch]) / y
        lsum = {'own': 0.0, 'cross': 0.0}
        esum = 0.0
        for n in diff:
            d = src_shared[n] - own_shared[n]
            r = dict(channel=ch, parameter=n, source_value=src_shared[n], own_value=own_shared[n], step=d)
            for lab in ('own', 'cross'):
                v = -float(grads[lab][ch][lin_names.index(n)]) * d / y if n in lin_names else np.nan
                r[f'lin_{lab}'] = v
                lsum[lab] += 0.0 if np.isnan(v) else v
            r['lin_mean'] = 0.5 * (r['lin_own'] + r['lin_cross'])
            if n in exact:
                r['exact'] = -(exact[n][0][ch] - so[ch]) / y
                r['exact_valid'] = exact[n][1]
                esum += r['exact']
            rows.append(r)
        for g in list(SPLIT_GROUPS) + [REST]:
            if g in exact:
                rows.append(dict(channel=ch, parameter=g, exact=-(exact[g][0][ch] - so[ch]) / y,
                                 exact_valid=exact[g][1]))
        gap = (n_data[ch] - so[ch]) / y if n_data else np.nan
        rows.append(dict(channel=ch, parameter='total', exact=tot, lin_own=lsum['own'], lin_cross=lsum['cross'],
                         lin_mean=0.5 * (lsum['own'] + lsum['cross']), sum_exact_single=esum if exact else np.nan,
                         gap_own=gap, delta=gap + tot))
    return pd.DataFrame(rows)


def bin_rows(obj, dat, p_own, p_x):
    """v4-bins (user 2026-12-19): one row per target term and bin (bins with no data and no prediction dropped):
    the bin's index and edges per axis (under<j> / over<j>: the edge bin holds the candidates beyond, fold_overflow),
    in_fit (the fit mask), data, the cross-prediction and the target's own prediction, the variance at the
    cross-prediction (Poisson + MC sum w^2 + continuum shape), the pull (data - cross) / sqrt(variance), comb + hadB
    at both points, and the cross-prediction per component (comp_<label>, bbbar_v3.component_label)."""
    rows = []
    for t in obj.terms:
        n = np.asarray(dat[t.name], dtype=float)
        nx, no = obj.nu_term(t, p_x), obj.nu_term(t, p_own)
        v = np.asarray(obj.variance(t, nx, p_x), dtype=float)
        cx, co = comb_hadb(obj, t, p_x), comb_hadb(obj, t, p_own)
        comps = bv3.component_hists(obj, t, p_x)
        shape = [len(e) - 1 for e in t.edges]
        for b in range(t.n_bins):
            if n[b] == 0 and nx[b] == 0 and no[b] == 0:
                continue
            idx = np.unravel_index(b, shape)
            r = dict(term=t.name, channel=bio.term_channel(t), interval=bv3.interval_of(t), bin=b,
                     in_fit=bool(obj.mask[t.name][b]))
            for j, e in enumerate(t.edges):
                r[f'var{j}'] = t.variables[j]
                r[f'i{j}'], r[f'lo{j}'], r[f'hi{j}'] = int(idx[j]), float(e[idx[j]]), float(e[idx[j] + 1])
                r[f'under{j}'] = bool(t.fold_overflow and idx[j] == 0)
                r[f'over{j}'] = bool(t.fold_overflow and idx[j] == len(e) - 2)
            r.update(data=float(n[b]), pred_cross=float(nx[b]), pred_own=float(no[b]), var_cross=float(v[b]),
                     pull_cross=float((n[b] - nx[b]) / np.sqrt(v[b])) if v[b] > 0 else np.nan,
                     comb_hadb_cross=float(cx[b]), comb_hadb_own=float(co[b]))
            for lab, h in comps.items():
                r[f'comp_{lab}'] = float(h[b])
            rows.append(r)
    out = pd.DataFrame(rows)
    cc = sorted(c for c in out.columns if c.startswith('comp_'))
    if cc:
        out[cc] = out[cc].fillna(0.0)
    return out


def cross_predict(samples, data, source_doc, target_doc, W, sigma_override=None, dist=None, one_at_a_time=True):
    """One direction: (rows per channel, rows per target term, info dict, split DataFrame, bins DataFrame).
    samples / data {channel: {region: ...}} must hold the target region. one_at_a_time: the exact per-parameter
    refits of split_delta (one refit per differing shared parameter)."""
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
    # b6-dplus-diag: a source that did not fit the study factor predicts with it off, whatever the target fitted
    shared.setdefault(bm.DPUP_PARAM, bm.PARAMETERS[bm.DPUP_PARAM]['start'])
    unknown = [n for n in list(shared) + s_names if n not in obj.theta0]
    if unknown:
        raise ValueError(f'v4: the target objective lacks the shared parameters {unknown}')
    p, res = refit(obj, dat, shared, eta)
    lims = res.get('limits') or {}
    at_limit = at_limit_names(p, eta, lims)
    eta_lin = [n for n in eta if n not in at_limit]       # held at their limit in the propagation
    lin = linear_response(obj, p, s_names, eta_lin)
    channels = list(bio.tuning_settings(target_doc)['channels'])
    own_shared = {n: p_own[n] for n in shared}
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
    sets = {ch: [ch] for ch in channels}
    if len(channels) > 1:
        sets['all'] = channels
    split = split_delta(obj, dat, p_own, p, own_shared, shared, s_names, eta, sets, one_at_a_time=one_at_a_time,
                        lims=lims, n_data={r['channel']: r['n_data'] for r in rows})
    split.insert(0, 'target', tgt_reg)
    split.insert(0, 'source', src_reg)
    bins = bin_rows(obj, dat, p_own, p)
    bins.insert(0, 'target', tgt_reg)
    bins.insert(0, 'source', src_reg)
    info = dict(source=src_reg, target=tgt_reg, shared_free=s_names, covariance_source=source,
                sigma_override=dict(sigma_override), refitted=eta, not_refitted=missing, at_limit=at_limit,
                refit=dict(valid=bool(res['valid']), estimator=res.get('estimator'),
                           values={n: res['values'][n] for n in eta}, errors={n: res['errors'][n] for n in eta},
                           own={n: p_own[n] for n in eta}),
                shared_values=shared, own_shared_values=own_shared)
    return rows, trows, info, split, bins


# ------------------------------------------------------------------------------------------------
# both directions and outputs
# ------------------------------------------------------------------------------------------------
def _plain(o):
    return bv3._plain(o)


def run_v4(samples, data, docs, W, tag, out_dir, plot_dir, sigma_override=None, dist=None, plots=True,
           tunings=None, one_at_a_time=True):
    """Both directions of docs {region: single-region tuning dict}: writes <out_dir>/bbbar_v4_<tag>.csv (per
    direction and channel), _terms.csv (per target term), _split.csv (the per-parameter split of Delta,
    split_delta), _bins.csv (per target term and bin, bin_rows), .json (verdict) and with plots
    <plot_dir>/bbbar_v4_<tag>.pdf (US Letter: the summary, the split, the projections of every target term).
    dist: a distances table for u = |Delta| / D; default: computed from the samples (sample_distances).
    Returns (table, term table, verdict)."""
    regs = list(docs)
    if len(regs) != 2:
        raise ValueError(f'v4: two single-region tunings are needed, got {regs}')
    source_D = 'given table' if dist is not None else 'the MC samples of this run (sample_distances)'
    if dist is None:
        dist = sample_distances(samples, *regs)
    stale = [os.path.join(out_dir, f'bbbar_v4_{tag}{x}') for x in ('.json', '_split.csv', '_bins.csv')] + \
        [os.path.join(plot_dir, f'bbbar_v4_{tag}.pdf')]
    for f in stale:                                # nothing of an earlier run with this tag survives a failed one
        if os.path.exists(f):
            os.remove(f)
    rows, trows, infos, splits, binss = [], [], [], [], []
    for a, b in ((regs[0], regs[1]), (regs[1], regs[0])):
        r, tr, info, sp, bn = cross_predict(samples, data, docs[a], docs[b], W, sigma_override=sigma_override,
                                            dist=dist, one_at_a_time=one_at_a_time)
        rows += r
        trows += tr
        infos.append(info)
        splits.append(sp)
        binss.append(bn)
    table, terms = pd.DataFrame(rows), pd.DataFrame(trows)
    split, bins = pd.concat(splits, ignore_index=True), pd.concat(binss, ignore_index=True)
    cc = sorted(c for c in bins.columns if c.startswith('comp_'))
    if cc:
        bins[cc] = bins[cc].fillna(0.0)
    judged = table[table['judged']]
    failed = [f'{x.source}->{x.target} {x.channel}' for x in judged.itertuples() if not x.passed]
    ver = dict(meta=dict(written_by='scripts/13_BBbkg_cross_prediction.py (scripts/tools/bbbar_v4.py)',
                         date=datetime.date.today().isoformat(), decisions=DECISION,
                         tunings=tunings or {}, distances=source_D,
                         comb_cut=bio.tuning_settings(docs[regs[0]]).get('comb_cut')),
               v4_passed=not failed, failed=failed, criteria=CRITERIA, distances=dist.to_dict(orient='records'),
               directions=infos,
               rows=table.to_dict(orient='records'))
    os.makedirs(out_dir, exist_ok=True)
    csv = os.path.join(out_dir, f'bbbar_v4_{tag}.csv')
    tcsv = os.path.join(out_dir, f'bbbar_v4_{tag}_terms.csv')
    js = os.path.join(out_dir, f'bbbar_v4_{tag}.json')
    scsv = os.path.join(out_dir, f'bbbar_v4_{tag}_split.csv')
    bcsv = os.path.join(out_dir, f'bbbar_v4_{tag}_bins.csv')
    table.to_csv(csv, index=False)
    terms.to_csv(tcsv, index=False)
    split.to_csv(scsv, index=False)
    bins.to_csv(bcsv, index=False)
    print_table(table)
    print_split(split)
    print(f"V4: {'PASSED' if not failed else 'FAILED ' + str(failed)}")
    if plots:
        pdf = os.path.join(plot_dir, f'bbbar_v4_{tag}.pdf')
        plot_v4(table, pdf, title=f'BBbar V4 cross-predictions {tag} ({ver["meta"]["date"]})', split=split,
                bins=bins)
        print(f'wrote {pdf}')
    with open(js, 'w') as f:                       # the verdict last: it exists only when V4 completed
        json.dump(_plain(ver), f, indent=1, allow_nan=False)
    print(f'wrote {csv}, {tcsv}, {scsv}, {bcsv} and {js}')
    return table, terms, ver


def print_table(table):
    cols = ['source', 'target', 'channel', 'n_data', 'pred', 'model_fraction', 'delta', 'sigma_par', 'sigma_stat',
            'sigma_prior', 'sigma', 'delta_over_sigma', 'delta_own', 'passed', 'u_all', 'u_no_N1N2', 'u_no_model']
    with pd.option_context('display.width', 250, 'display.float_format', '{:.4g}'.format):
        print(table[[c for c in cols if c in table]].to_string(index=False))


def print_split(split):
    cols = ['source', 'target', 'channel', 'parameter', 'source_value', 'own_value', 'lin_own', 'lin_cross',
            'lin_mean', 'exact']
    sel = split[split['channel'] != 'all']
    with pd.option_context('display.width', 250, 'display.float_format', '{:.4g}'.format):
        print('per-parameter split of Delta (shift of Delta when the parameter moves from the target\'s own value '
              'to the source value, nuisances refitted):')
        print(sel[[c for c in cols if c in sel]].to_string(index=False))


def _proj(bins, term, k):
    """Projection of the in-fit bins of a term onto axis k: (lo, hi, data, cross, own) arrays."""
    b = bins[(bins['term'] == term) & bins['in_fit']]
    g = b.groupby(f'i{k}').agg(lo=(f'lo{k}', 'first'), hi=(f'hi{k}', 'first'), data=('data', 'sum'),
                               cross=('pred_cross', 'sum'), own=('pred_own', 'sum'),
                               ch_x=('comb_hadb_cross', 'sum'), ch_o=('comb_hadb_own', 'sum')).sort_index()
    return g


def plot_v4(table, path, title='', split=None, bins=None, edges=None):
    """US Letter pages: Delta with +-sigma and the +-2 sigma limit per direction and channel; the per-parameter
    split (single parameters: the linear mean, groups: the exact refits); per direction and target term the projections on each axis
    (data / cross-prediction and data / own tuning)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with PdfPages(path) as pdf:
        fig = _summary_page(table, title, plt)
        pdf.savefig(fig)
        plt.close(fig)
        if split is not None and len(split):
            fig = _split_page(split, plt)
            pdf.savefig(fig)
            plt.close(fig)
        if bins is not None and len(bins):
            for (src, tgt, term), _ in bins.groupby(['source', 'target', 'term'], sort=False):
                fig = _projection_page(bins[(bins['source'] == src) & (bins['target'] == tgt)], src, tgt, term, plt)
                pdf.savefig(fig)
                plt.close(fig)


def _split_page(split, plt):
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 11))
    for ax, ((src, tgt), g) in zip(axes, split[split['channel'] != 'all'].groupby(['source', 'target'], sort=False)):
        g = g[~g['parameter'].isin(['total'])]
        labels = list(dict.fromkeys(g['parameter']))
        y = np.arange(len(labels))[::-1]
        chans = list(dict.fromkeys(g['channel']))
        hw = 0.8 / max(len(chans), 1)
        for k, ch in enumerate(chans):
            c = f'C{k}'
            gg = g[g['channel'] == ch].set_index('parameter')
            grp = set(SPLIT_GROUPS) | {REST}
            val = [gg['exact'].get(n, np.nan) if n in grp else gg['lin_mean'].get(n, np.nan) for n in labels]
            ax.barh(y + 0.4 - hw * (k + 0.5), val, height=hw * 0.95, color=c, label=ch)
        ax.axvline(0, color='k', lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=7)
        tot = split[(split['source'] == src) & (split['parameter'] == 'total')].set_index('channel')['exact']
        has_groups = bool(set(g['parameter']) & (set(SPLIT_GROUPS) | {REST}))
        ax.set_title(f'{src} -> {tgt}: shift of Delta when a shared parameter moves to the source value\n(total '
                     + ', '.join(f'{ch} {tot[ch]:+.3f}' for ch in chans if ch in tot)
                     + '; single parameters: linear, mean of own and cross point'
                     + ('; groups: exact refits)' if has_groups else '; no exact refits)'), fontsize=8)
        ax.set_xlabel('shift of Delta (fraction of the cross-predicted comb + hadB)', fontsize=7)
        ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


def _projection_page(bins, src, tgt, term, plt):
    tb = bins[bins['term'] == term]
    nax = len([c for c in tb.columns if c.startswith('lo') and c[2:].isdigit() and tb[c].notna().any()])
    fig, axes = plt.subplots(nax, 2, figsize=(8.5, 11), squeeze=False)
    for k in range(nax):
        g = _proj(bins, term, k)
        if not len(g):
            continue
        x = 0.5 * (g['lo'] + g['hi']).to_numpy()
        w = 0.5 * (g['hi'] - g['lo']).to_numpy()
        a = axes[k, 0]
        a.errorbar(x, g['data'], yerr=np.sqrt(g['data']), xerr=w, fmt='ko', ms=3, label='data')
        a.hlines(g['cross'], g['lo'], g['hi'], color='C3', label='cross-prediction')   # per bin: no line
        a.hlines(g['own'], g['lo'], g['hi'], color='C0', ls='--', label='own tuning')     # across empty bins
        a.hlines(g['ch_x'], g['lo'], g['hi'], color='C3', ls=':', label='comb + hadB (cross)')
        a.set_ylabel('candidates per bin (in-fit bins)', fontsize=7)
        vn = bins.loc[bins['term'] == term, f'var{k}'].iloc[0]
        a.set_xlabel(f'{vn} (range {g["lo"].iloc[0]:g} to {g["hi"].iloc[-1]:g}; the edge bins hold the overflow)',
                     fontsize=7)
        a.legend(fontsize=6)
        r = axes[k, 1]
        with np.errstate(all='ignore'):
            r.errorbar(x, g['data'] / g['cross'], yerr=np.sqrt(g['data']) / g['cross'], xerr=w, fmt='o', color='C3',
                       ms=3, label='data / cross')
            r.errorbar(x, g['data'] / g['own'], yerr=np.sqrt(g['data']) / g['own'], xerr=w, fmt='s', color='C0',
                       ms=3, mfc='none', label='data / own')
        r.axhline(1, color='k', lw=0.8)
        r.set_xlabel(vn, fontsize=7)
        r.set_ylabel('data / prediction', fontsize=7)
        r.legend(fontsize=6)
    fig.suptitle(f'{src} -> {tgt}: {term} (in-fit bins)', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


def _summary_page(table, title, plt):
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
    return fig
