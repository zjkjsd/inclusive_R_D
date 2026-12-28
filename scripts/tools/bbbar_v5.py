"""V5, the WC-tight check of the frozen BBbar tuning (validation ladder rung V5, step B9; rule v5-rule, user 2026-12-26;
docs/details/PART_B_PLAN.md sections 11 and 13). Driver: scripts/8_BBbkg_wc_tight_check.py.

The rule, fixed before the WC-tight data are opened:
  1. Fake D: one yield and one p*_D slope per channel, fitted to the D_M sideband data of WC-tight with every BBbar
     model parameter held at the tuning (the tuning's fit model, its WC-comb edges and estimator). The window is not in
     this fit: it is a pure prediction. The continuum stays at its 5a prior (theta_qq = 0 +- 1), fakeTracks at the MC.
  2. Transfer term u x D(WC-comb, WC-tight): u of V4 (CC-comb -> WC-comb, e + mu), D of the D_M window, class set
     'all', e + mu, from the loaded MC at the current cuts.
  3. Yield, per channel: delta = (data - prediction) / predicted comb + hadB, passed if |delta| <= 2 sigma_tot.
     sigma_tot = quadrature of: tuning parameters (HESSE covariance) and continuum prior, both with the fake-D fit
     following; statistics of the fake-D fit; Poisson and MC statistics of the window; c (C_SIGMA of comb + hadB);
     p*_D form (bins - mx, each with its own fake-D fit); u x D.
  4. Shapes, per channel: chi2 of MissM2 and p_D_l in the window (Part A's automatic binning from the MC alone) with the
     full covariance of 3 (c and u x D as normalizations of comb + hadB) plus the MissM2 tail uncertainty agreed for
     the SR (TAILS; v3-wce-accept, B10) and the fake-D shape uncertainty (v5-sidebands-run): the window's fake D x
     (data / prediction of the sidebands - 1), one per variable and channel, without a yield; passed if p >= 0.01.
  5. Stages: 'blind' (no data: sigma_tot and the limits, with the fake D at the WC-comb values of the tuning),
     'sidebands' (the fake-D fit, the same limits), 'window' (the verdict).
"""
import copy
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
import bbbar_v4 as bv4            # noqa: E402

REGION, NEAREST = 'WC-tight', 'WC-comb'
STAGES = ('blind', 'sidebands', 'window')
SHAPE_MODELS = ('v3-missm2', 'v3-pdl')
N_SIGMA, P_MIN = 2.0, 0.01
C_SIGMA = 0.0106                  # c of the decay table, transfer to WC-tight (M4.2: 1.057 % of comb + hadB)
TAILS = bm.MISSM2_TAILS
DECISION = 'v5-rule (user 2026-12-26)'
PARTS = ('u_x_D', 'parameters', 'continuum', 'c', 'pD_form', 'fakeD_fit', 'data_stat', 'mc_stat')


def fakeD_names(channels, region=REGION):
    return [f'{k}_{region}_{ch}' for ch in channels for k in ('norm_fakeD', 'tilt_fakeD')]


def check_docs(nominal, alternative):
    """The two tunings are the two p*_D forms of one run and nominal ones (no study options)."""
    cn, ca = nominal['config'], alternative['config']
    diff = [k for k in bm.PD_FORM_SAME_CONFIG + ('fakeD_tilt', 'estimator', 'comb_cut') if cn.get(k) != ca.get(k)]
    # each form fixes the pd_ parameters of the other one
    fixed = [{n: v for n, v in (c.get('fixed_values') or dict.fromkeys(c.get('fixed') or [])).items()
              if not n.startswith('pd_')} for c in (cn, ca)]
    if fixed[0] != fixed[1]:
        diff.append('fixed')
    if nominal.get('binning') != alternative.get('binning'):
        diff.append('binning')
    if diff:
        raise ValueError(f'v5: the nominal and the alternative tuning differ in {diff}: not two forms of one run')
    if cn.get('pd_form') == ca.get('pd_form'):
        raise ValueError(f'v5: both tunings have the p*_D form {cn.get("pd_form")}')
    for c in (cn, ca):
        if c.get('fakeD_win') or c.get('dplus_up') or not c.get('fakeD_tilt'):
            raise ValueError('v5: a nominal tuning with the fake-D tilt is needed, without study options')
        if NEAREST not in c['regions']:
            raise ValueError(f'v5: the tuning does not fit {NEAREST}')


# ------------------------------------------------------------------------------------------------
# objectives
# ------------------------------------------------------------------------------------------------
def region_samples(samples):
    return {ch: {REGION: s[REGION]} for ch, s in samples.items()}


def all_v5_edges(samples, doc):
    """{model: edges} of the tuning's fit model (its WC-comb edges) and of the shape tests (automatic binning from the
    WC-tight MC alone: the data are blind)."""
    ts = bio.tuning_settings(doc)
    fit = {ch: {(REGION, k, s): e for (r, k, s), e in ts['cr_edges'][ch].items() if r == NEAREST}
           for ch in ts['channels']}
    out = {ts['fit_model']: fit}
    for m in SHAPE_MODELS:
        out[m] = bio.all_edges(region_samples(samples), None, regions=(REGION,), fit_model=m)
        for e in out[m].values():                      # the sidebands in the bins of the window (fakeD_shape)
            for r, k, s in [key for key in e if key[1] == 'win']:
                e[(r, 'sb', s)] = e[(r, k, s)]
    return out


def build(samples, doc, priors, W, edges):
    """{model: Objective} of WC-tight at a tuning's values, built at its start values (as the tuning)."""
    ts = bio.tuning_settings(doc)
    shared = {n: v for n, v in ts['tuned'].items() if bv4.is_shared(n)}
    objs = {}
    for m, e in edges.items():
        obj = bio.build_cr_objective(region_samples(samples), e, priors, W, regions=(REGION,), fit_model=m,
                                     alpha=ts['alpha'], no_prior=ts['no_prior'], start_over=ts['start_over'],
                                     fakeD_tilt=True)
        bio.move_to(obj, shared)
        obj.estimator = ts['estimator']
        objs[m] = obj
    return objs


def part_of(obj, kind):
    """A view of an objective with the terms of one D_M interval only."""
    o = copy.copy(obj)
    o.terms = [t for t in obj.terms if bv3.interval_of(t) == kind]
    o._cache, o._qv, o.fitted = {}, None, list(obj.fitted)
    return o


def histograms(obj, data):
    """{term: data histogram} of the objective's own terms, data {channel: DataFrame}."""
    return bio.data_histograms(obj, {ch: {REGION: d} for ch, d in data.items()})


def expected_fakeD(doc):
    """The fake-D yields and slopes expected before the data are seen: the WC-comb values of the tuning."""
    ts = bio.tuning_settings(doc)
    return {n: ts['tuned'][n.replace(REGION, NEAREST)] for n in fakeD_names(ts['channels'])}


def fit_fakeD(obj, dat, start=None):
    """Fit the fake-D yields and slopes to sideband histograms, everything else held. obj: part_of(.., 'sb').
    Returns (point, info)."""
    eta = fakeD_names([bio.term_channel(t) for t in obj.terms])
    obj.fitted = list(eta)
    p0 = dict(obj.theta0, **(start or {}))
    res = bf.minuit_fit(obj, dat, two_stage=(), start=p0)
    p = dict(p0, **{n: float(res['values'][n]) for n in eta})
    dev = obj.deviance_terms(p, dat)
    terms = {}
    for t in obj.terms:
        k = int(obj.mask[t.name].sum())
        terms[t.name] = dict(n_bins=k, n_data=float(np.sum(dat[t.name])), deviance=float(dev[t.name]),
                             p_chi2=float(stats.chi2.sf(dev[t.name], max(k - 2, 1))))
    lims = res.get('limits') or {}
    info = dict(valid=bool(res['valid']), values={n: p[n] for n in eta},
                errors={n: float(res['errors'][n]) for n in eta}, at_limit=bv4.at_limit_names(p, eta, lims),
                terms=terms)
    return p, info


# ------------------------------------------------------------------------------------------------
# propagation
# ------------------------------------------------------------------------------------------------
def propagation(sb, p, doc, channels):
    """The covariances and the fake-D response at p: s_names (tuning parameters, then the continuum priors), their
    covariance roots, R = d eta / d s of the fake-D fit and the root of its statistical covariance."""
    names, C, source = bv3.tuning_covariance(doc, bv3.default_sigma(doc))
    phys = [n for n in names if bv4.is_shared(n)]
    idx = [names.index(n) for n in phys]
    qq = [f'theta_qq_{REGION}_{ch}' for ch in channels]
    eta = fakeD_names(channels)
    o = copy.copy(sb)
    o._cache, o.fitted = {}, phys + qq + eta
    K = o.fisher_parts(p)
    ns = len(phys) + len(qq)
    Fee = K[ns:, ns:]                                  # the fake-D parameters have no prior
    R = -np.linalg.solve(Fee, K[ns:, :ns])
    return dict(names=phys + qq + eta, n_phys=len(phys), n_s=ns, L_phys=bv3._root(C[np.ix_(idx, idx)]), R=R,
                L_eta=bv3._root(np.linalg.inv(Fee)), eta=eta, source=source)


def responses(obj, p, prop):
    """{term: {part: matrix}}: d nu x covariance root of the tuning parameters, the continuum priors and the fake-D fit
    statistics for the terms of obj (part_of(.., 'win'))."""
    o = copy.copy(obj)
    o._cache, o.fitted = {}, list(prop['names'])
    J = o.jac_theta(p)
    a, s = prop['n_phys'], prop['n_s']
    out = {}
    for t in o.terms:
        Je = J[t.name][:, s:]
        Js = J[t.name][:, :s] + Je @ prop['R']
        out[t.name] = dict(parameters=Js[:, :a] @ prop['L_phys'], continuum=Js[:, a:], fakeD_fit=Je @ prop['L_eta'])
    return out


def tail_vectors(samples, t, p, W):
    """{tail: extra comb + hadB per bin of term t} for +1 sigma of each MissM2 tail (TAILS). samples {component:
    DataFrame} of the term's channel (a Part does not keep the MissM2 column)."""
    out = {k: np.zeros(t.n_bins) for k, *_ in TAILS}
    for comp in bv4.COMB_HADB:
        df = samples.get(comp)
        df = None if df is None else df.query(t.cut)
        if df is None or not len(df):
            continue
        for rows, sides, group in bm.cr_sides(comp, df):
            if group != bv4.MODEL_GROUP:
                continue
            sub = df[rows]
            w = sub[bio.BASE_COL].to_numpy(dtype=float) * W.event_weight(sub, p, sides=sides)
            x, b = sub[bio.MISSM2].to_numpy(dtype=float), t.bin_index(sub)
            for k, lo, hi, size in TAILS:
                sel = (x > lo) & (x < hi) & (b >= 0)
                out[k] += size * np.bincount(b[sel], weights=w[sel], minlength=t.n_bins)
    return out


def fakeD_shape(win, t_win, p, sb, t_sb, n_sb):
    """The fake-D shape uncertainty of a window term (v5-sidebands-run): its BB fake D x (data / prediction of the
    sidebands - 1), the sideband prediction scaled to the data, the sum over the bins removed (the yield belongs to the
    fake-D fit). n_sb: sideband data in the bins of the window term; None (blind): zero."""
    if n_sb is None:
        return np.zeros(t_win.n_bins)
    comps = bv3.component_hists(win, t_win, p)
    f = sum(np.asarray(v, dtype=float) for k, v in comps.items() if k in ('fakeD', 'fakeD-tilt'))
    m, n = np.asarray(sb.nu_term(t_sb, p), dtype=float), np.asarray(n_sb, dtype=float)
    use = sb.mask[t_sb.name] & (m > 0)
    ratio = np.ones(len(m))
    ratio[use] = n[use] / m[use] * m[use].sum() / n[use].sum()
    v = f * (ratio - 1.0)
    return v - f * v.sum() / f.sum()


# ------------------------------------------------------------------------------------------------
# the check
# ------------------------------------------------------------------------------------------------
def evaluate(samples, data, docs, priors, W, u, D, stage='blind'):
    """The V5 result. samples {channel: {region: {component: DataFrame}}} with WC-tight; data {channel: DataFrame} of
    the opened WC-tight candidates (stage 'sidebands': sideband candidates only; None when blind); docs {'nominal',
    'alternative'}; u, D numbers. Returns (table DataFrame, bins DataFrame, info dict)."""
    if stage not in STAGES or (stage == 'blind') != (data is None):
        raise ValueError(f'v5: stage {stage} with{"out" if data is None else ""} data')
    nom, alt = docs['nominal'], docs['alternative']
    check_docs(nom, alt)
    channels = list(bio.tuning_settings(nom)['channels'])
    fm = bio.tuning_settings(nom)['fit_model']
    if stage == 'sidebands':
        inside = {ch: len(d.query(bio.D_WINDOW)) for ch, d in data.items()}
        if any(inside.values()):
            raise ValueError(f'v5: stage sidebands, but the data hold D_M window candidates {inside}')
    edges = all_v5_edges(samples, nom)
    expected = expected_fakeD(nom)
    points, objs, fits, dat_sb = {}, {}, {}, None
    for lab, doc in (('nominal', nom), ('alternative', alt)):
        objs[lab] = build(samples, doc, priors, W, edges)
        sb = part_of(objs[lab][fm], 'sb')
        if dat_sb is None:                             # blind: the nominal prediction with the expected fake D
            dat_sb = sb.nu(dict(sb.theta0, **expected)) if data is None else histograms(sb, data)
        points[lab], fits[lab] = fit_fakeD(sb, dat_sb, start=expected)
        if lab == 'nominal':
            prop = propagation(sb, points[lab], doc, channels)
    p, q = points['nominal'], points['alternative']
    ud = float(u) * float(D)
    rows, brows = [], []

    def windows(m):
        w, a = part_of(objs['nominal'][m], 'win'), part_of(objs['alternative'][m], 'win')
        return w, a, responses(w, p, prop), (histograms(w, data) if stage == 'window' else None)

    w, a, resp, dat = windows(fm)
    alt_terms = {t.name: t for t in a.terms}
    for t in w.terms:                                  # the yields
        nu, r = w.nu_term(t, p), resp[t.name]
        pred, y = float(nu.sum()), float(bv4.comb_hadb(w, t, p).sum())
        s = dict(u_x_D=ud, c=C_SIGMA, pD_form=abs(float(a.nu_term(alt_terms[t.name], q).sum()) - pred) / y,
                 data_stat=np.sqrt(pred) / y,
                 mc_stat=np.sqrt(max(float(w.variance(t, nu, p).sum()) - pred, 0.0)) / y,
                 **{k: float(np.linalg.norm(r[k].sum(axis=0))) / y for k in ('parameters', 'continuum', 'fakeD_fit')})
        tot = float(np.sqrt(sum(s[k] ** 2 for k in PARTS)))
        n = float(dat[t.name].sum()) if dat is not None else np.nan
        delta = (n - pred) / y
        rows.append(dict(test='yield', channel=bio.term_channel(t), prediction=pred, comb_hadB=y, data=n, delta=delta,
                         sigma_tot=tot, limit=N_SIGMA * tot, allowed_low=pred - N_SIGMA * tot * y,
                         allowed_high=pred + N_SIGMA * tot * y, **{f'sigma_{k}': float(s[k]) for k in PARTS},
                         passed=bool(abs(delta) <= N_SIGMA * tot) if dat is not None else None))
    for m in SHAPE_MODELS:                             # the shapes
        w, a, resp, dat = windows(m)
        alt_terms = {t.name: t for t in a.terms}
        side = part_of(objs['nominal'][m], 'sb')
        side_terms = {bio.term_channel(t): t for t in side.terms}
        dat_side = histograms(side, data) if data is not None else {}
        for t in w.terms:
            nu, h, r = w.nu_term(t, p), bv4.comb_hadb(w, t, p), resp[t.name]
            var = np.asarray(w.variance(t, nu, p), dtype=float)
            ok = w.mask[t.name] & np.isfinite(var) & (var > 0)
            tails = tail_vectors(samples[bio.term_channel(t)][REGION], t, p, W)
            ts = side_terms[bio.term_channel(t)]
            n_sb = dat_side.get(ts.name)
            shape = fakeD_shape(w, t, p, side, ts, n_sb)
            U = np.column_stack([r['parameters'], r['continuum'], r['fakeD_fit'], C_SIGMA * h, ud * h,
                                 a.nu_term(alt_terms[t.name], q) - nu, shape] + [tails[k] for k, *_ in TAILS])
            n = dat[t.name] if dat is not None else None
            k = int(ok.sum())
            c2 = bv3.chi2_lowrank((n - nu)[ok], var[ok], U[ok]) if n is not None else np.nan
            pval = float(stats.chi2.sf(c2, k)) if n is not None else np.nan
            rows.append(dict(test=t.variables[0], channel=bio.term_channel(t), prediction=float(nu.sum()),
                             comb_hadB=float(h.sum()), data=float(n.sum()) if n is not None else np.nan, n_bins=k,
                             chi2=c2, p=pval, passed=bool(pval >= P_MIN) if n is not None else None))
            comps, m_sb = bv3.component_hists(w, t, p), side.nu_term(ts, p)
            for b in range(t.n_bins):
                brows.append(dict(variable=t.variables[0], channel=bio.term_channel(t), bin=b,
                                  lo=float(t.edges[0][b]), hi=float(t.edges[0][b + 1]), ok=bool(ok[b]),
                                  data=float(n[b]) if n is not None else np.nan, prediction=float(nu[b]),
                                  comb_hadB=float(h[b]), stat=float(np.sqrt(max(var[b], 0.0))),
                                  syst=float(np.linalg.norm(U[b])), fakeD_shape=float(shape[b]),
                                  sb_data=float(n_sb[b]) if n_sb is not None else np.nan,
                                  sb_prediction=float(m_sb[b]),
                                  **{f'comp_{c}': float(v[b]) for c, v in comps.items()}))
    table = pd.DataFrame(rows)
    fits_ok = all(f['valid'] for f in fits.values())
    passed = bool(fits_ok and all(bool(x) for x in table['passed'])) if stage == 'window' else None
    info = dict(stage=stage, passed=passed,
                failed=[f'{r.test}:{r.channel}' for r in table.itertuples() if r.passed is not None and not r.passed]
                if stage == 'window' else [],
                u=float(u), D=float(D), u_x_D=ud, fakeD_expected=expected, fakeD_fit=fits,
                fakeD_from='the WC-tight sideband data' if data is not None else 'WC-comb values of the tuning (blind)',
                covariance=prop['source'])
    return table, pd.DataFrame(brows).fillna({c: 0.0 for c in brows[0] if c.startswith('comp_')}), info


# ------------------------------------------------------------------------------------------------
# outputs
# ------------------------------------------------------------------------------------------------
CRITERIA = dict(decision=DECISION, yield_test=f'|data - prediction| <= {N_SIGMA:g} sigma_tot in e and in mu',
                shape_test=f'p >= {P_MIN} for MissM2 and p_D_l in e and in mu', c_sigma=C_SIGMA,
                fakeD_shape='fake D of the window x (sideband data / prediction - 1), zero sum, per shape test',
                missm2_tails=[dict(name=k, above=lo if np.isfinite(lo) else None, below=hi if np.isfinite(hi) else None,
                                   size=s) for k, lo, hi, s in TAILS])


def print_result(table, info):
    y = table[table.test == 'yield']
    print(f'V5 WC-tight check ({DECISION}), stage {info["stage"]}: u {info["u"]:.3f} x D(WC-comb, WC-tight) '
          f'{100 * info["D"]:.2f} % = {100 * info["u_x_D"]:.2f} %; fake D from {info["fakeD_from"]}')
    fit = info['fakeD_fit']['nominal']
    for n, v in fit['values'].items():
        print(f'  {n:<26} {v:7.3f} +- {fit["errors"][n]:.3f}   (expected from WC-comb {info["fakeD_expected"][n]:.3f})')
    if info['stage'] != 'blind':
        for n, v in fit['terms'].items():
            print(f'  sideband fit {n}: deviance {v["deviance"]:.1f} / {v["n_bins"]} bins (chi2 p {v["p_chi2"]:.3g}), '
                  f'{v["n_data"]:.0f} candidates, fit valid {fit["valid"]}')
    print('Yield of the D_M window (uncertainties in % of the predicted comb + hadB):')
    for r in y.itertuples():
        parts = ', '.join(f'{k} {100 * getattr(r, "sigma_" + k):.2f}' for k in PARTS)
        print(f'  {r.channel:<3} prediction {r.prediction:.0f} (comb + hadB {r.comb_hadB:.0f}); sigma_tot '
              f'{100 * r.sigma_tot:.2f} % ({parts}); allowed {r.allowed_low:.0f} to {r.allowed_high:.0f}')
        if r.passed is not None:
            print(f'      data {r.data:.0f}: delta {100 * r.delta:+.2f} % = {r.delta / r.sigma_tot:+.2f} sigma: '
                  f'{"passed" if r.passed else "FAILED"}')
    for r in table[table.test != 'yield'].itertuples():
        if r.passed is not None:
            print(f'  {r.test} {r.channel}: chi2 {r.chi2:.1f} / {int(r.n_bins)} bins, p {r.p:.3g}: '
                  f'{"passed" if r.passed else "FAILED"}')
    if info['stage'] == 'window':
        print(f'V5: {"PASSED" if info["passed"] else "FAILED " + str(info["failed"])}')
    else:
        print('V5: not judged at this stage (no window data read)')


def plot(table, bins, info, path, title=''):
    """US Letter PDF: a summary page and one page per channel with the two shape tests."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    groups = (('comb + hadB', 'C0', ('model:bkg_combinatorial', 'model:bkg_hadronicB_secondaryL')),
              ('fake D', 'C2', ('fakeD', 'fakeD-tilt')), ('continuum', 'C3', ('qq',)))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(8.5, 11))
        state = {True: 'PASSED', False: 'FAILED', None: 'not judged'}[info['passed']]
        lines = [title, f'V5 WC-tight check ({DECISION}), stage {info["stage"]}: {state}', '',
                 f'u x D = {info["u"]:.3f} x {100 * info["D"]:.2f} % = {100 * info["u_x_D"]:.2f} % of comb + hadB', '',
                 'Yield of the D_M window (sigma in % of comb + hadB)']
        for r in table[table.test == 'yield'].itertuples():
            lines.append(f'  {r.channel:<3} prediction {r.prediction:9.0f}   allowed {r.allowed_low:.0f} to '
                         f'{r.allowed_high:.0f}' + ('' if r.passed is None else
                                                   f'   data {r.data:.0f}  ({r.delta / r.sigma_tot:+.2f} sigma)'))
            parts = [f'{k} {100 * getattr(r, "sigma_" + k):.2f}' for k in PARTS]
            lines += [f'      total {100 * r.sigma_tot:.2f}: ' + ', '.join(parts[:4]) + ',',
                      '                  ' + ', '.join(parts[4:])]
        fit = info['fakeD_fit']['nominal']
        lines += ['', f'Fake D from {info["fakeD_from"]}'] + \
                 [f'  {n:<26} {v:7.3f} +- {fit["errors"][n]:.3f}' for n, v in fit['values'].items()]
        lines += [''] + [f'{r.test} {r.channel}: chi2 {r.chi2:.1f} / {int(r.n_bins)}, p {r.p:.3g}'
                         for r in table[table.test != 'yield'].itertuples() if r.passed is not None]
        fig.text(0.06, 0.95, '\n'.join(lines), fontsize=7.5, va='top', family='monospace')
        pdf.savefig(fig)
        plt.close(fig)
        for ch in dict.fromkeys(bins['channel']):
            fig, axes = plt.subplots(4, 1, figsize=(8.5, 11), gridspec_kw=dict(height_ratios=[3, 1, 3, 1]))
            for i, var in enumerate(dict.fromkeys(bins['variable'])):
                b = bins[(bins.channel == ch) & (bins.variable == var)].sort_values('bin')
                e = np.append(b['lo'].to_numpy(), b['hi'].iloc[-1])
                c = 0.5 * (e[1:] + e[:-1])
                ax, rx = axes[2 * i], axes[2 * i + 1]
                rx.set_xlim(e[0], e[-1])
                ax.set_xlim(e[0], e[-1])
                base = np.zeros(len(b))
                for lab, col, comps in groups:
                    h = sum((b[f'comp_{k}'].to_numpy() for k in comps if f'comp_{k}' in b), np.zeros(len(b)))
                    ax.stairs(base + h, e, baseline=base, fill=True, color=col, alpha=0.5, label=lab)
                    base = base + h
                nu, syst, stat = (b[k].to_numpy() for k in ('prediction', 'syst', 'stat'))
                ax.stairs(nu, e, baseline=base, fill=True, color='0.6', alpha=0.5, label='other')
                ax.stairs(nu + syst, e, baseline=nu - syst, fill=True, color='k', alpha=0.2, label='systematic band')
                ax.set_ylabel('candidates / bin')
                ax.set_title(f'WC-tight, {ch}, D_M window (edge bins include overflow)', fontsize=8)
                rx.axhline(0, color='0.5', lw=0.8)
                rx.set_ylabel('pull')
                rx.set_ylim(-4, 4)
                rx.set_xlabel(var)
                if b['data'].notna().all():
                    n = b['data'].to_numpy()
                    ax.errorbar(c, n, yerr=np.sqrt(n), fmt='o', ms=3, color='k', label='data')
                    rx.plot(c, (n - nu) / np.sqrt(np.clip(stat ** 2 + syst ** 2, 1e-12, None)), 'o', ms=3, color='k')
                ax.legend(fontsize=7)
            fig.suptitle(f'{title}, stage {info["stage"]}', fontsize=9)
            fig.tight_layout(rect=(0, 0, 1, 0.98))
            pdf.savefig(fig)
            plt.close(fig)


def write(table, bins, info, tag, out_dir, plot_dir, meta=None, plots=True):
    """<out_dir>/bbbar_wctight_<tag>_v5.csv, _v5_bins.csv, _v5.json (last) and <plot_dir>/bbbar_wctight_<tag>_v5.pdf."""
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, f'bbbar_wctight_{tag}_v5')
    table.to_csv(base + '.csv', index=False)
    bins.to_csv(base + '_bins.csv', index=False)
    if plots:
        plot(table, bins, info, os.path.join(plot_dir, f'bbbar_wctight_{tag}_v5.pdf'), title=tag)
    doc = dict(meta=dict(written_by='scripts/8_BBbkg_wc_tight_check.py (tools/bbbar_v5.py)',
                         date=datetime.date.today().isoformat(), **(meta or {})),
               criteria=CRITERIA, **info, rows=table.astype(object).where(table.notna(), None).to_dict('records'))
    with open(base + '.json', 'w') as f:
        json.dump(bv3._plain(doc), f, indent=1, allow_nan=False)
    print(f'wrote {base}.csv, _bins.csv and .json')
    return doc
