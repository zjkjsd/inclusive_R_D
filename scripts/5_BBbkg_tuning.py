"""BBbar tuning on the control regions (step B1 model code, point M6; docs/details/BBBAR_FIT.md; records:
docs/details/DECISIONS_LOG.md, M6.1-M6.8, 2026-12-04/05). Replaces Old_scripts/5_BBbkg_weights_optuna_minuit.py.

Run by the analyst (control-region data and MC; Belle II rule: data and MC are not passed to agents):

    python3 scripts/5a_continuum_priors.py              # once per region cut (stored, reused)
    python3 scripts/5_BBbkg_tuning.py                   # defaults: kinematic-2d, CC-comb + WC-comb, joint e + mu
    python3 scripts/5_BBbkg_tuning.py --toys 50         # plus 50 Poisson toys of the Asimov data (pulls)

What it does:
  1. loads CC-comb and WC-comb (MC and data) per channel with scripts/tools/bbbar_io.py (as the M5 driver: PID
     corrections, MC x 0.25, run1 + run2, Part A's automatic binning per region and D_M interval);
  2. builds the objective of bbbar_fit (the same function M5 differentiates): one joint e + mu fit with shared
     physics parameters and per channel the fakeD normalization of each region (free, with the D_M sidebands), the
     continuum prior of each region (5a) and the fakeTracks prior (20 %); Barlow-Beeston-lite MC statistics; all M2
     parameters with their priors (nu_nonres within [0, 1]), but the ones of the settings list 'fix', which are held
     at their start values = prior centers (trim, user 2026-12-26; docs/details/DECISIONS_LOG.md; --fix replaces the list);
  3. closure (M6.4 C1): fits its own Asimov data set (the prediction at the start values) with Minuit; the fit must
     return the start values and HESSE must match the expected covariance (the inverse Fisher information that M5
     uses) within CLOSURE_SIGMA_TOL; nu_nonres starts on its boundary and is fixed there in the closure (as in M5);
  4. fits the data with Minuit (MIGRAD strategy 1, then 2, then from the Gauss-Newton solution; HESSE; MINOS with
     --minos);
  5. writes BBbkg_weights/bbbar_tuning_<tag>.json (configuration, binning, status, parameters with errors, prior
     pulls, sigma_post / sigma_prior, the expected sigma, correlations, deviance per term, the norms for
     bbbar_model.tuned_weights) and <tag>_terms.csv (per term and bin: data, prediction before and after, pull),
     and the data / MC plots (PDF, US Letter) to Notebooks/Plotting/plots/bbbar_tuning/ (committed, M6.4 P2);
  6. the V3 monitor (v3-monitor, user 2026-12-17; scripts/tools/bbbar_v3.py): the MissM2, p_D_l, nROE, D_M and
     MissM2 x p_D_l projections of every term before / after the tuning against the data (chi2 with stat + MC
     statistics + continuum shape, after also the tuning covariance; passed = p_after >= 0.01 and chi2_after <=
     chi2_before + sqrt(2 ndf), v3-tolerance; nu_nonres with sigma 0.90): <tag>_v3.csv, <tag>_v3.json (verdict) and <tag>_v3.pdf; --no-v3 skips it (standalone:
     scripts/12_BBbkg_v3_projections.py).

Options (M6.3): --fit-model missm2-roe-2d | kinematic-2d-plus-roe (study only: every event enters twice, the HESSE
errors are not a covariance), --regions CC-comb, --separate-channels (one fit per channel, a cross-check), --fix
NAME (fixed at its start value), --no-prior NAME (prior dropped; N2 and r_s together), --runs run1.

Needs: uproot, numpy, pandas, lightgbm, iminuit, matplotlib.
"""
import argparse
import copy
import datetime
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'tools'))
import bbbar_fit as bf            # noqa: E402
import bbbar_io as bio            # noqa: E402
import bbbar_model as bm          # noqa: E402
import bbbar_v3 as bv3            # noqa: E402

OUT_DIR = os.path.join(ROOT, 'BBbkg_weights')
PLOT_DIR = os.path.join(ROOT, 'Notebooks', 'Plotting', 'plots', 'bbbar_tuning')
CLOSURE_VALUE_TOL = 0.05          # |fitted - start| / HESSE error on the Asimov data
CLOSURE_SIGMA_TOL = 0.05          # |HESSE / expected - 1| on the Asimov data ("within a few %", M6.4)
NOT_COMPARED = ('nu_nonres',)     # on its boundary at the start value: no HESSE comparison


# ------------------------------------------------------------------------------------------------
# priors (for the pulls and the ratio sigma_post / sigma_prior)
# ------------------------------------------------------------------------------------------------
def prior_info(obj, name, value):
    """(prior centre, prior sigma, pull) of a fitted parameter; None where it has no prior (free, or dropped)."""
    for nm in obj.norms:
        if nm.name == name:
            return (0.0, 1.0, value) if nm.kind == 'normsys' else (None, None, None)
    if name in obj.no_prior or name not in bm.PARAMETERS:
        return None, None, None
    pr = bm.PARAMETERS[name]['prior']
    if pr[0] == 'gauss':
        return pr[1], pr[2], (value - pr[1]) / pr[2]
    if pr[0] == 'lognormal':        # sigma in the parameter: median x s_ln (the width at the median)
        return pr[1], pr[1] * pr[2], float(np.log(max(value, 1e-12) / pr[1]) / pr[2])
    if pr[0] == 'halfgauss':
        return 0.0, pr[1], value / pr[1]
    if pr[0] == 'mvn':
        k = bm.MVN_PRIOR['names'].index(name)
        mu, sg = bm.MVN_PRIOR['mu'][k], bm.MVN_PRIOR['sigma'][k]
        other = bm.MVN_PRIOR['names'][1 - k]
        if other not in obj.fitted:                  # N2 with r_s fixed (trim): the prior given the fixed value
            rho = bm.MVN_PRIOR['rho']
            mu += rho * sg * (obj.theta0[other] - bm.MVN_PRIOR['mu'][1 - k]) / bm.MVN_PRIOR['sigma'][1 - k]
            sg *= float(np.sqrt(1 - rho ** 2))
        return mu, sg, (value - mu) / sg
    return None, None, None


def expected_covariance(obj):
    """Inverse Fisher information at the start values (what M5 propagates), over the fitted parameters but those
    in NOT_COMPARED; returns (names, covariance)."""
    sub = copy.copy(obj)
    sub.fitted = [n for n in obj.fitted if n not in NOT_COMPARED]
    return sub.fitted, np.linalg.inv(sub.fisher())


# ------------------------------------------------------------------------------------------------
# one tuning (testable on synthetic samples)
# ------------------------------------------------------------------------------------------------
def closure(obj, fixed=(), minos=False):
    """M6.4 C1: Minuit on the Asimov data; returns (fit result, report dict)."""
    asimov = obj.nu(obj.theta0)
    # the parameters on their boundary (nu_nonres) stay fixed, as in M5's linearization
    # no limits in the closure (M6.7): the Asimov minimum is the start, inside every physical range, and Minuit's
    # error transform near a limit would distort HESSE (k_etapipi starts on its lower bound 0; the s_gap range
    # (-0.052, 1.145) is narrow against its sigma); the data fit uses the physical limits
    r = bf.minuit_fit(obj, asimov, fixed=tuple(set(fixed) | (set(NOT_COMPARED) & set(obj.fitted))), minos=minos,
                      limits={})
    names, C = expected_covariance(obj)
    exp_sd = dict(zip(names, np.sqrt(np.diag(C))))
    rows, ok = {}, bool(r['valid'])
    for n in r['free']:
        d = (r['values'][n] - obj.theta0[n]) / r['errors'][n] if r['errors'][n] > 0 else np.inf
        row = dict(start=obj.theta0[n], value=r['values'][n], hesse=r['errors'][n], shift_over_error=float(d))
        if n in exp_sd:
            row['expected'] = float(exp_sd[n])
            row['hesse_over_expected'] = float(r['errors'][n] / exp_sd[n])
            ok &= abs(row['hesse_over_expected'] - 1) <= CLOSURE_SIGMA_TOL
        ok &= abs(d) <= CLOSURE_VALUE_TOL
        rows[n] = row
    # the deviance of the Asimov data at the start values, without the priors: 0 up to rounding (M6.6: about 1e-12
    # before the stable form, which HESSE picked up)
    d_start = float(obj.deviance(obj.theta0, asimov) - obj.prior(obj.theta0))
    return r, dict(passed=bool(ok), valid=r['valid'], edm=r['edm'], deviance=r['deviance'], restarts=r['restarts'],
                   deviance_at_start=d_start, hesse=r['hesse'],
                   value_tol=CLOSURE_VALUE_TOL, sigma_tol=CLOSURE_SIGMA_TOL, not_compared=list(NOT_COMPARED),
                   parameters=rows)


def per_bin_table(obj, data, p_before, p_after):
    rows = []
    nb, na = obj.nu(p_before), obj.nu(p_after)
    for t in obj.terms:
        nb[t.name], na[t.name] = _shown(obj, t, nb[t.name], data), _shown(obj, t, na[t.name], data)
        var = obj.variance(t, na[t.name], p_after)
        shape = [len(e) - 1 for e in t.edges]
        for b in range(t.n_bins):
            idx = np.unravel_index(b, shape)
            row = dict(term=t.name, region=t.region, channel=bio.term_channel(t), bin=b, in_fit=bool(obj.mask[t.name][b]))
            for k, (v, e) in enumerate(zip(t.variables, t.edges)):
                row[f'{v}_lo'], row[f'{v}_hi'] = float(e[idx[k]]), float(e[idx[k] + 1])
            row.update(data=float(data[t.name][b]), pred_before=float(nb[t.name][b]), pred_after=float(na[t.name][b]),
                       pull=float((data[t.name][b] - na[t.name][b]) / np.sqrt(var[b])) if var[b] > 0 else np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


def limit_flags(values, errors, limits, free):
    """M6.8 b1: the free parameters on a limit (distance < 1e-3 of the range, or of max(1, |bound|) for a one-sided
    limit) and near a limit (distance < 1 HESSE sigma: the error is distorted by Minuit's bounded transform there)."""
    at, near = [], []
    for n in free:
        lo, hi = (limits.get(n) or (None, None))
        v, e = values[n], errors.get(n, np.nan)
        for b in (lo, hi):
            if b is None:
                continue
            scale = (hi - lo) if (lo is not None and hi is not None) else max(1.0, abs(b))
            d = abs(v - b)
            if d < 1e-3 * scale:
                at.append(n)
            elif np.isfinite(e) and d < e:
                near.append(n)
    return sorted(set(at)), sorted(set(near) - set(at))


def usability(st, clo):
    """M6.8 a1: (usable, reasons) of a data fit: valid, HESSE accurate, finite deviance, no bin with nu <= 0, closure
    passed. A parameter on a limit is reported but does not make the fit unusable."""
    reasons = []
    if not st['valid']:
        reasons.append('fit not valid')
    if not st.get('ql_converged', True):
        reasons.append('quasi-likelihood iteration not converged')
    if not st['hesse'].get('accurate', False):
        reasons.append('HESSE covariance not accurate')
    if not np.isfinite(st['deviance']):
        reasons.append('deviance not finite')
    if st['nonpositive_bins']:
        reasons.append('bins with a prediction <= 0')
    if not clo['passed']:
        reasons.append('Asimov closure failed')
    return not reasons, reasons


def strict_json(o):
    """M6.8 c1: NaN and infinities as null, numpy scalars and arrays as plain JSON values."""
    if isinstance(o, dict):
        return {str(k): strict_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [strict_json(v) for v in o]
    if isinstance(o, np.ndarray):
        return strict_json(o.tolist())
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    return o


def run_tuning(obj, data, minos=False, toys=0, label=''):
    """Closure, the data fit and the result dict of one objective (the parts of the output JSON)."""
    print(f'[{label}] Asimov closure ({len(obj.fitted)} parameters, {sum(int(m.sum()) for m in obj.mask.values())} bins)')
    _, clo = closure(obj)
    print(f'[{label}]   closure {"PASSED" if clo["passed"] else "FAILED"} (valid {clo["valid"]}, restarts '
          f'{clo["restarts"]})')
    if not clo['passed']:
        print(f'[{label}] WARNING: the Asimov closure failed; the data fit is run but will be marked not usable')
    print(f'[{label}] data fit')
    r = bf.minuit_fit(obj, data, minos=minos)
    p_fit = obj.params(np.array([r['values'][n] for n in obj.fitted]))
    params = {}
    exp = clo['parameters']
    for n in obj.fitted:
        v, e = r['values'][n], r['errors'][n]
        mu, sg, pull = prior_info(obj, n, v)
        params[n] = dict(value=v, error=e, start=obj.theta0[n], fixed=n not in r['free'],
                         minos=list(r['minos'][n]) if n in r['minos'] else None,
                         prior_centre=mu, prior_sigma=sg, prior_pull=pull,
                         sigma_post_over_prior=(e / sg) if sg else None,
                         expected_sigma=exp.get(n, {}).get('expected', exp.get(n, {}).get('hesse')))
    dev_before = obj.deviance_terms(obj.theta0, data)
    dev_after = obj.deviance_terms(p_fit, data)
    terms = {t.name: dict(region=t.region, channel=bio.term_channel(t), kind=t.kind, alpha=t.alpha,
                          variables=list(t.variables), n_bins=int(obj.mask[t.name].sum()),
                          deviance_before=dev_before[t.name], deviance_after=dev_after[t.name],
                          data=float(np.asarray(data[t.name])[obj.mask[t.name]].sum()))
             for t in obj.terms}
    out = dict(status=dict(valid=r['valid'], edm=r['edm'], deviance=r['deviance'], nfcn=r['nfcn'],
                           estimator=r['estimator'], ql_iterations=r['ql_iterations'], ql_shift=r['ql_shift'],
                           ql_converged=r['ql_converged'], gof_deviance=r['gof_deviance'],
                           restarts=r['restarts'], hesse=r['hesse'], attempts=r['attempts'], kept=r['kept'],
                           limits=r['limits'], nonpositive_bins=obj.nonpositive_bins(p_fit), prior_penalty=float(obj.prior(p_fit)),
                           n_bins=int(sum(v['n_bins'] for v in terms.values())), n_free=len(r['free'])),
               parameters=params, correlation=dict(names=r['free'], matrix=np.asarray(r['correlation']).tolist()
                                                   if r['correlation'] is not None else None),
               terms=terms, closure=clo,
               norms={nm.name: dict(groups=list(nm.groups), kind=nm.kind, width=nm.width, shape=nm.shape)
                      for nm in obj.norms},
               no_prior=sorted(obj.no_prior))
    st = out['status']
    st['at_limit'], st['near_limit'] = limit_flags(r['values'], r['errors'], r['limits'], r['free'])
    for n in obj.fitted:
        params[n]['at_limit'] = n in st['at_limit']
        params[n]['near_limit'] = n in st['near_limit']
    st['usable'], st['reasons'] = usability(st, clo)
    if not st['usable']:
        print(f'[{label}] WARNING: the data fit is NOT usable: {"; ".join(st["reasons"])}')
    if toys:
        print(f'[{label}] {toys} toys')
        tp = bf.poisson_toys(obj, toys)
        out['toys'] = dict(n=int(toys), n_valid=int(tp['valid'].sum()),
                           pulls={c[5:]: dict(mean=float(tp[c].mean()), width=float(tp[c].std(ddof=1)))
                                  for c in tp if c.startswith('pull_')})
    return out, per_bin_table(obj, data, obj.theta0, p_fit), p_fit


def plot_terms(obj, data, p_before, p_after, path, title='', status=None):
    """Data / MC per term: the projections on each axis before and after the tuning, with pulls; US Letter.
    M6.8 d1: every page title carries the fit status; an unusable fit is labelled as such; the parameters on or near a
    limit are listed on the first page."""
    usable = bool(status.get('usable', False)) if status else True
    if status:
        title = f"{title}: fit {'usable' if usable else 'NOT USABLE (' + '; '.join(status.get('reasons', [])) + ')'}"
    after_label = 'MC after tuning' if usable else 'MC at the last fit point (fit not usable)'
    limit_note = ''
    if status and (status.get('at_limit') or status.get('near_limit')):
        limit_note = (f"on a limit: {', '.join(status.get('at_limit', [])) or '-'}; "
                      f"within 1 sigma of a limit: {', '.join(status.get('near_limit', [])) or '-'}")
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    nb, na = obj.nu(p_before), obj.nu(p_after)
    for t in obj.terms:
        nb[t.name], na[t.name] = _shown(obj, t, nb[t.name], data), _shown(obj, t, na[t.name], data)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with PdfPages(path) as pdf:
        for t in obj.terms:
            shape = [len(e) - 1 for e in t.edges]
            fig, axes = plt.subplots(2 * len(t.variables), 1, figsize=(8.5, 11),
                                     gridspec_kw=dict(height_ratios=[3, 1] * len(t.variables)))
            m = obj.mask[t.name].reshape(shape)
            d_h = np.where(m, np.asarray(data[t.name]).reshape(shape), 0.0)
            b_h = np.where(m, nb[t.name].reshape(shape), 0.0)
            a_h = np.where(m, na[t.name].reshape(shape), 0.0)
            v_h = np.where(m, obj.variance(t, na[t.name], p_after).reshape(shape) - na[t.name].reshape(shape), 0.0)
            for k, (v, e) in enumerate(zip(t.variables, t.edges)):
                other = tuple(j for j in range(len(shape)) if j != k)
                d, b, a = (h.sum(axis=other) if other else h for h in (d_h, b_h, a_h))
                extra = v_h.sum(axis=other) if other else v_h
                e = np.asarray(e, dtype=float)
                c = 0.5 * (e[1:] + e[:-1])
                ax, axp = axes[2 * k], axes[2 * k + 1]
                ax.stairs(b, e, label='MC before tuning', color='0.55', linestyle='--')
                ax.stairs(a, e, label=after_label, color='C0' if usable else 'C3')
                ax.errorbar(c, d, yerr=np.sqrt(np.clip(d, 0, None)), fmt='o', ms=3, color='k', label='data')
                ax.set_ylabel('candidates / bin')
                ax.set_title(f'{t.name} ({t.kind}): {v}' + (' (edge bins include overflow)' if t.fold_overflow else ''),
                             fontsize=9)
                ax.legend(fontsize=8)
                sd = np.sqrt(np.clip(a + extra, 1e-12, None))
                axp.axhline(0, color='0.5', lw=0.8)
                axp.plot(c, (d - a) / sd, 'o', ms=3, color='C0', label='after')
                axp.plot(c, (d - b) / np.sqrt(np.clip(b + extra, 1e-12, None)), 'x', ms=3, color='0.55', label='before')
                axp.set_ylabel('pull')
                axp.set_xlabel(v)
                axp.legend(fontsize=7, ncol=2)
            fig.suptitle(title, fontsize=9, color='k' if usable else 'C3')
            if limit_note and t is obj.terms[0]:
                fig.text(0.5, 0.005, limit_note, ha='center', fontsize=7)
            fig.tight_layout(rect=(0, 0.015, 1, 1))
            pdf.savefig(fig)
            plt.close(fig)


PV_SUFFIX = '_kpv'             # tag suffix of a --pv-up tuning (b6-dplus, user 2026-12-21)
DPUP_SUFFIX = '_dpup'          # tag suffix of a --dplus-up tuning (b6-dplus-diag, user 2026-12-21)
MU_EFF_SUFFIX = '_muRad'       # tag suffix of a tuning with the radiative mu mu table at every momentum (mu-dip, 2026-12-23)
DPUP_REGION = 'CC-comb'        # k_dpup is fitted only in a tuning with this region (flat in WC-comb alone)


def fake_d_tag(tag, fakeD_tilt, fakeD_win, pv_up=False, dplus_up=False):
    """The tag with the option suffixes: <...>[_fdtilt][_fdwin][_kpv][_dpup], each present exactly when its option is
    on (wcsb-tilt; fdwin study, user 2026-12-20; k_pv, b6-dplus 2026-12-21; k_dpup, b6-dplus-diag 2026-12-21)."""
    if tag.endswith(DPUP_SUFFIX):
        tag = tag[:-len(DPUP_SUFFIX)]
    if tag.endswith(PV_SUFFIX):
        tag = tag[:-len(PV_SUFFIX)]
    if tag.endswith('_fdwin'):
        tag = tag[:-len('_fdwin')]
    if fakeD_tilt and not tag.endswith('_fdtilt'):
        tag += '_fdtilt'
    elif not fakeD_tilt and tag.endswith('_fdtilt'):
        tag = tag[:-len('_fdtilt')]
    tag = tag + '_fdwin' if fakeD_win else tag
    tag = tag + PV_SUFFIX if pv_up else tag
    return tag + DPUP_SUFFIX if dplus_up else tag


def pv_fixed(fix, pv_up=False):
    """`fix` plus k_pv unless pv_up (b6-dplus, 2026-12-21: k_pv is off, at 0, unless the tuning runs with --pv-up)."""
    return tuple(dict.fromkeys(tuple(fix) + (() if pv_up else (bm.PV_PARAM,))))


def dpup_fixed(fix, dplus_up=False):
    """`fix` plus k_dpup unless dplus_up (b6-dplus-diag, 2026-12-21: the study factor is off, at 0, unless the tuning
    runs with --dplus-up)."""
    return tuple(dict.fromkeys(tuple(fix) + (() if dplus_up else (bm.DPUP_PARAM,))))


def norm_names(channels, regions, fakeD_tilt=False, fakeD_win=False):
    """The names of the Norms of a tuning of these channels and regions."""
    return {f'{k}_{r}_{c}' for r in regions for c in channels for k in ('norm_fakeD', 'theta_qq')} | \
        {f'theta_fakeTracks_{c}' for c in channels} | \
        ({f'tilt_fakeD_{r}_{c}' for r in regions for c in channels} if fakeD_tilt else set()) | \
        ({bm.WIN_NORM.format(region=r) for r in regions} if fakeD_win else set())


def settings_fix(fix, channels, regions, fakeD_tilt=False, fakeD_win=False):
    """The settings' list of fixed parameters ('fix'; trim, user 2026-12-26) for a tuning of these channels and
    regions: Norms of other channels or regions are left out, an unknown name stops."""
    unknown = set(fix) - set(bm.PARAMETERS) - norm_names(('e', 'mu'), bio.CR_REGIONS, True, True)
    if unknown:
        raise SystemExit(f'settings key fix: unknown parameters {sorted(unknown)}')
    known = set(bm.PARAMETERS) | norm_names(channels, regions, fakeD_tilt, fakeD_win)
    return [n for n in fix if n in known]


def check_options(channels, regions, fix, no_prior, fakeD_tilt=False, fakeD_win=False, pv_up=False, dplus_up=False):
    """--fix: an M2 parameter or a Norm of any of the channels; --no-prior: an M2 parameter with a prior (the
    normsys priors are the continuum and fakeTracks measurements and stay); k_pv's prior only with --pv-up;
    --dplus-up only with CC-comb among the regions."""
    norms = norm_names(channels, regions, fakeD_tilt, fakeD_win)
    bad = set(fix) - set(bm.PARAMETERS) - norms
    if bad:
        raise SystemExit(f'--fix: unknown parameters {sorted(bad)}')
    with_prior = {n for n, v in bm.PARAMETERS.items() if v['prior'][0] != 'free'}
    bad = set(no_prior) - with_prior
    if bad:
        raise SystemExit(f'--no-prior: {sorted(bad)} are not M2 parameters with a prior (choices {sorted(with_prior)})')
    if bm.PV_PARAM in set(no_prior) and not pv_up:
        raise SystemExit(f'--no-prior {bm.PV_PARAM}: {bm.PV_PARAM} is off (fixed at 0) without --pv-up')
    if bm.PV_PARAM in set(fix) and pv_up:            # held at its start -0.7, it would not be in the tuning's
        raise SystemExit(f'--fix {bm.PV_PARAM} with --pv-up: not supported (the held value would not reach the '
                         'per-candidate weights); without --pv-up it is fixed at 0')   # parameters (review 2026-12-21)
    if dplus_up and DPUP_REGION not in regions:
        raise SystemExit(f'--dplus-up needs {DPUP_REGION} among the regions: in {list(regions)} alone the upper-vertex '
                         f'D+ factor {bm.DPUP_PARAM} is a flat direction (b6-dplus-diag)')
    if dplus_up and bm.DPUP_PARAM in set(fix):
        raise SystemExit(f'--fix {bm.DPUP_PARAM} with --dplus-up: drop --dplus-up (without it {bm.DPUP_PARAM} is fixed '
                         'at 0)')


def _shown(obj, t, nu, data):
    """The prediction as the deviance sees it: a 'shape' term scaled to the data total over its mask."""
    return obj._effective(t, nu, float(np.asarray(data[t.name])[obj.mask[t.name]].sum()))


PD_A_START_FREE_P0 = 0.5      # start of pd_A when pd_p0 is free (B4-pA-start, user 2026-12-09)


def pd_a_start_value(free_pd_p0, pd_a_start=None):
    """Start of pd_A: as given, else PD_A_START_FREE_P0 when pd_p0 is free (at pd_A = 0 the p*_D factor does not
    depend on pd_p0, so the closure's expected covariance is singular), else the default 0."""
    if pd_a_start is not None:
        return float(pd_a_start)
    return PD_A_START_FREE_P0 if free_pd_p0 else bm.PARAMETERS['pd_A']['start']


PD_FORMS = ('none', 'exp', 'exp-free', 'bins', 'power', 'mx')
PD_FORM_PARAMS = {'none': (), 'exp': ('pd_A',), 'exp-free': ('pd_A', 'pd_p0'),
                  'bins': tuple(n for n in bm.PD_BIN_PARAMS if n != bm.PD_BIN_REF), 'power': bm.PD_POWER_PARAMS,
                  'mx': bm.PD_MX_PARAMS}
PD_ALL = ('pd_A', 'pd_p0') + bm.PD_BIN_PARAMS + bm.PD_POWER_PARAMS + bm.PD_MX_PARAMS


DEFAULT_PD_FORM = 'mx'        # nominal p*_D form (B4-mx-nominal, user 2026-12-10)
PD_SYST_NOMINAL, PD_SYST_ALT = 'mx', 'bins'   # the p*_D form systematic: bins - mx (B4-mx-nominal)


def pd_form_name(pd_form, free_pd_p0=False):
    """The form after the older option: 'exp' with --free-pd-p0 is 'exp-free'; None = the default (DEFAULT_PD_FORM,
    or 'exp-free' with --free-pd-p0)."""
    if pd_form is None:
        return 'exp-free' if free_pd_p0 else DEFAULT_PD_FORM
    if pd_form not in PD_FORMS:
        raise SystemExit(f'--pd-form {pd_form}: choices {PD_FORMS}')
    if free_pd_p0:
        if pd_form not in ('exp', 'exp-free'):
            raise SystemExit('--free-pd-p0 belongs to --pd-form exp (or use exp-free)')
        return 'exp-free'
    return pd_form


def pd_fixed(fix, free_pd_p0=False, pd_form=None):
    """`fix` plus every p*_D parameter the form does not fit (PD_FORM_PARAMS): none (no correction), exp (B4-pD-form,
    pd_p0 fixed), exp-free (pd_p0 free; B4-pA-start), bins (F3, B4-pD-bins; PD_BIN_REF fixed), power (B4-pD-power), mx (B4-pD-mx)."""
    form = pd_form_name(pd_form, free_pd_p0)
    return tuple(dict.fromkeys(tuple(fix) + tuple(n for n in PD_ALL if n not in PD_FORM_PARAMS[form])))


def build(samples, edges, priors, W, regions, fit_model, alpha, fix, no_prior, free_pd_p0=False, pd_a_start=None,
          pd_form=None, fakeD_tilt=False, fakeD_win=False, pv_up=False, dplus_up=False):
    """The objective of one fit (options checked by check_options over all channels; names in `fix` that belong to
    another fit's channels are ignored); the p*_D parameters fixed by pd_fixed (form 'exp': pd_p0 fixed unless
    free_pd_p0, since it is not identifiable at pd_A = 0; form 'bins': the free bins); pd_A starts at
    pd_a_start_value(free_pd_p0, pd_a_start) (0 with the bins). k_pv fixed at 0 unless pv_up; with pv_up it starts at
    its prior centre bm.PV_START (b6-dplus). The study factor k_dpup fixed at 0 unless dplus_up (b6-dplus-diag)."""
    form = pd_form_name(pd_form, free_pd_p0)
    free_pd_p0 = form == 'exp-free'
    fix = dpup_fixed(pv_fixed(pd_fixed(fix, free_pd_p0, form), pv_up), dplus_up)
    a0 = pd_a_start_value(free_pd_p0, pd_a_start) if form in ('exp', 'exp-free') else 0.0
    if free_pd_p0 and a0 == 0.0:
        raise SystemExit('--free-pd-p0 needs a non-zero pd_A start (at pd_A = 0 the fit cannot determine pd_p0)')
    obj = bio.build_cr_objective(samples, edges, priors, W, regions=regions, fit_model=fit_model, alpha=alpha,
                                 no_prior=no_prior, start_over=bio.start_overrides(a0, pv_up), fakeD_tilt=fakeD_tilt,
                                 fakeD_win=fakeD_win)
    names = list(bm.PARAMETERS) + [nm.name for nm in obj.norms]          # every M2 parameter, nu_nonres included
    obj.fitted = [n for n in names if n not in set(fix)]              # (pd_p0 is in fix unless --free-pd-p0)
    return obj


def run(samples, data, priors, tag, edges=None, open_samples=None, regions=bio.CR_REGIONS, fit_model='kinematic-2d',
        alpha=1.0, separate_channels=False, fix=(), no_prior=(), minos=False, toys=0, model_table=None,
        out_dir=OUT_DIR, plot_dir=PLOT_DIR, extra_config=None, plots=True, free_pd_p0=False, pd_a_start=None,
        pd_form=None, estimator='quasi', v3=True, fakeD_tilt=False, fakeD_win=False, pv_up=False, dplus_up=False):
    """Everything after the loading: samples / data {channel: {region: ...}}; writes the outputs, returns the
    result dicts per fit. pd_form: one p*_D form or a list of them (B4-pD-shapes, 2026-12-09): the forms are fitted
    one after the other on the same samples and binning, each with its outputs under <tag>_<form>, plus a comparison
    table <tag>_shapes.csv and the overlay plot <tag>_shapes.pdf; a form whose fit fails is recorded and skipped.
    v3: run the V3 monitor after every fit (v3-monitor, user 2026-12-17; its result is in doc['v3'], not in the
    tuning JSON). fakeD_tilt: the fake-D p*_D tilt per region and channel (wcsb-tilt, user 2026-12-18; config
    'fakeD_tilt'). fakeD_win: a free fake-D window / sideband factor per region (fdwin study, user 2026-12-20;
    config 'fakeD_win'). pv_up: fit k_pv, the upper-vertex P/V share of PYTHIA b -> c cbar s(d) (b6-dplus, user
    2026-12-21; config 'pv_up'); else k_pv is fixed at 0. dplus_up: fit the study factor k_dpup on the true
    upper-vertex D+- (b6-dplus-diag, user 2026-12-21; config 'dplus_up'; only with CC-comb); else fixed at 0."""
    forms = [pd_form] if pd_form is None or isinstance(pd_form, str) else list(pd_form)
    forms = list(dict.fromkeys(pd_form_name(f, free_pd_p0) for f in forms))
    multi = len(forms) > 1
    bio.check_other_tdtl(samples)
    model_table = model_table or bm.ModelTable()
    W = bm.ModelWeights(model_table)
    regions = tuple(regions)
    e_all = edges or bio.all_edges(samples, open_samples, regions=regions, fit_model=fit_model)
    groups = [[ch] for ch in samples] if separate_channels else [list(samples)]
    check_options(list(samples), regions, fix, no_prior, fakeD_tilt, fakeD_win, pv_up, dplus_up)
    results = []
    os.makedirs(out_dir, exist_ok=True)
    for chs in groups:
        label = '+'.join(chs)
        gtag = tag if len(groups) == 1 else f'{tag}_{label}'
        rows, docs = [], {}
        for form in forms:
            ftag = f'{gtag}_{form}' if multi else gtag
            try:
                doc = _run_form(samples, data, priors, chs, label, ftag, e_all, open_samples, regions, fit_model,
                                alpha, fix, no_prior, minos, toys, W, out_dir, plot_dir, extra_config, plots,
                                pd_a_start, form, estimator=estimator, v3=v3, fakeD_tilt=fakeD_tilt,
                                fakeD_win=fakeD_win, pv_up=pv_up, dplus_up=dplus_up)
            except Exception as err:                 # noqa: BLE001  (one failing form must not stop the others)
                if not multi:
                    raise
                print(f'[{label}] form {form} FAILED: {type(err).__name__}: {err}')
                rows.append(dict(form=form, error=f'{type(err).__name__}: {err}'))
                continue
            docs[form] = doc
            rows.append(shape_row(form, doc))
            results.append(doc)
        if multi:
            write_shapes(rows, docs, W, gtag, out_dir, plot_dir, plots)
            if PD_SYST_NOMINAL in docs and PD_SYST_ALT in docs:
                write_pd_syst(gtag, out_dir)
    return results


def write_pd_syst(tag, out_dir, nominal=PD_SYST_NOMINAL, alt=PD_SYST_ALT):
    """The p*_D form systematic in the control regions (B4-mx-nominal, 2026-12-10): per term and per p*_D bin, the
    fitted prediction of the alternative form (bins) against the nominal (mx), each with all its parameters refit,
    from the two terms CSVs of a multi-form run; bins in the fit only. <tag>_pdform_syst.csv: term, region, channel,
    p*_D bin ('all' = the whole term), nominal, alternative, delta = alt - nom, rel = delta / nom. The SR templates take
    the same difference per candidate from bbbar_model.pd_form_shift."""
    tabs = {}
    for f in (nominal, alt):
        t = pd.read_csv(os.path.join(out_dir, f'bbbar_tuning_{tag}_{f}_terms.csv'))
        tabs[f] = t[t['in_fit'].astype(bool)]
    a, b = tabs[nominal], tabs[alt]
    if len(a) != len(b) or not (a['term'].to_numpy() == b['term'].to_numpy()).all() or \
            not (a['bin'].to_numpy() == b['bin'].to_numpy()).all():
        raise ValueError(f'write_pd_syst: {nominal} and {alt} have different bins (not one run on the same binning)')
    df = a[['term', 'region', 'channel', 'bin']].copy()
    df['pd_bin'] = a['D_CMS_p_lo'].map('{:.1f}'.format) if 'D_CMS_p_lo' in a else 'all'
    df['nominal'], df['alternative'] = a['pred_after'].to_numpy(), b['pred_after'].to_numpy()
    rows = []
    for (term, reg, ch), g in df.groupby(['term', 'region', 'channel'], sort=False):
        parts = [('all', g)] + ([(k, x) for k, x in g.groupby('pd_bin', sort=True)] if 'D_CMS_p_lo' in a else [])
        for k, x in parts:
            n, m = float(x['nominal'].sum()), float(x['alternative'].sum())
            rows.append(dict(term=term, region=reg, channel=ch, pd_bin=k, nominal=n, alternative=m, delta=m - n,
                             rel=(m - n) / n if n else np.nan))
    out = pd.DataFrame(rows)
    path = os.path.join(out_dir, f'bbbar_tuning_{tag}_pdform_syst.csv')
    out.to_csv(path, index=False)
    print(f'wrote {path} (p*_D form systematic, {alt} - {nominal})')
    with pd.option_context('display.width', 200, 'display.float_format', '{:.4g}'.format):
        print(out[out.pd_bin == 'all'].to_string(index=False))
    return out


def _run_form(samples, data, priors, chs, label, ftag, e_all, open_samples, regions, fit_model, alpha, fix, no_prior,
              minos, toys, W, out_dir, plot_dir, extra_config, plots, pd_a_start, form, estimator='quasi', v3=True,
              fakeD_tilt=False, fakeD_win=False, pv_up=False, dplus_up=False):
    """One tuning of the channels chs with the p*_D form `form`: fit, outputs, plots; returns the result dict."""
    free_pd_p0 = form == 'exp-free'
    fix = dpup_fixed(pv_fixed(pd_fixed(fix, free_pd_p0, form), pv_up), dplus_up)
    sub = {ch: samples[ch] for ch in chs}
    obj = build(sub, e_all, priors, W, regions, fit_model, alpha, fix, no_prior, free_pd_p0, pd_a_start, form,
                fakeD_tilt=fakeD_tilt, fakeD_win=fakeD_win, pv_up=pv_up, dplus_up=dplus_up)
    obj.estimator = estimator                        # bb-bias (user 2026-12-16): 'quasi' unless asked otherwise
    dat = bio.data_histograms(obj, data)
    print(f'[{label}] p*_D form {form}: fitted p*_D parameters {[n for n in obj.fitted if n in PD_ALL]}')
    if pv_up:
        print(f'[{label}] k_pv (b6-dplus): fitted {bm.PV_PARAM in obj.fitted}, start {obj.theta0[bm.PV_PARAM]}, '
              f'R_pv {W.pv_R}')
    if dplus_up:
        print(f'[{label}] k_dpup (b6-dplus-diag, study): fitted {bm.DPUP_PARAM in obj.fitted}, start '
              f'{obj.theta0[bm.DPUP_PARAM]}, range {bf.physical_limits(W)[bm.DPUP_PARAM]}')
    res, table, p_fit = run_tuning(obj, dat, minos=minos, toys=toys, label=label)
    config = dict(channels=chs, joint_channels=len(chs) > 1, regions=list(regions), fit_model=fit_model,
                  alpha=alpha if fit_model == 'kinematic-2d-plus-roe' else None,
                  covariance_valid=(fit_model != 'kinematic-2d-plus-roe') and bool(res['status']['usable']),
                  fixed=list(fix), fixed_values={n: float(obj.theta0[n]) for n in fix if n in obj.theta0},
                  no_prior=list(no_prior),
                  pd_a_start=obj.theta0['pd_A'], free_pd_p0=bool(free_pd_p0),
                  fakeD_tilt=bool(fakeD_tilt),
                  fakeD_tilt_form=(f'1 + t (clip({bf.TILT_COL}, 0, {bf.TILT_X_MAX}) - {bf.TILT_P0}) on BB fake D, '
                                   f't = tilt_fakeD_<region>_<ch> in [-{bf.TILT_BOUND}, {bf.TILT_BOUND}]')
                  if fakeD_tilt else None,
                  fakeD_win=bool(fakeD_win),
                  fakeD_win_form=(f'BB fake D of the D_M window terms x {bm.WIN_NORM} (free, shared by the channels; '
                                  'sidebands not scaled)') if fakeD_win else None,
                  pv_up=bool(pv_up),
                  pv_form=(f'{bm.PV_CELL}: x (1 + {bm.PV_PARAM}) for an upper-vertex D+/D0, x (1 - {bm.PV_PARAM} R_pv) '
                           f'for an upper-vertex D*+/D*0, R_pv = N_P / N_V = '
                           + ', '.join(f'{v:.4f} (|B| {b})' for b, v in sorted(W.pv_R.items()))
                           + f'; start {bm.PV_START}, prior {bm.PARAMETERS[bm.PV_PARAM]["prior"]}') if pv_up else None,
                  dplus_up=bool(dplus_up),
                  dplus_up_form=(f'study factor (b6-dplus-diag): x (1 + {bm.DPUP_PARAM}) on every candidate whose D is '
                                 'a true D+- from the upper vertex of its B (bbbar_model.dplus_upper_mask), any '
                                 f'component with a D-side model weight; no prior; start 0; range ({bm.DPUP_MIN}, '
                                 f'{bm.DPUP_MAX})') if dplus_up else None,
                  pd_form=form, pd_bin_edges=[float(x) for x in bm.PD_BIN_EDGES[:-1]] + ['inf'],
                  d_window=bio.D_WINDOW, d_sidebands=bio.D_SIDEBANDS, mc_scale=bio.MC_SCALE,
                  mc_statistics='Barlow-Beeston-lite', fake_tracks_width=bio.FAKE_TRACKS_WIDTH,
                  estimator=estimator,
                  continuum_priors={f'{r}|{c}': priors[(r, c)] for r in regions for c in chs},
                  minimizer='iminuit MIGRAD (strategy 1, then 2, then from a safe Gauss-Newton point, then SIMPLEX + MIGRAD; '
                            'best attempt kept; nu_nonres first fixed, then freed; physical limits), HESSE'
                            + ('; quasi-likelihood: sum (n - nu)^2 / V with V held at the previous result, iterated '
                               'until no parameter moves by 1e-3 of its error (bb-bias); status deviance = that sum, '
                               'terms deviance_* = the Barlow-Beeston-lite deviance (goodness of fit)'
                               if estimator == 'quasi' else '')
                            + (', MINOS' if minos else ''), **(extra_config or {}))
    binning = {t.name: [np.asarray(e).tolist() for e in t.edges] for t in obj.terms}
    doc = dict(meta=dict(written_by='scripts/5_BBbkg_tuning.py', date=datetime.date.today().isoformat(),
                         decisions='docs/details/BBBAR_FIT.md; record: docs/details/DECISIONS_LOG.md, M6.1-M6.8'),
               config=config, binning=binning, **res)
    path = os.path.join(out_dir, f'bbbar_tuning_{ftag}.json')
    with open(path, 'w') as f:
        json.dump(strict_json(doc), f, indent=1, allow_nan=False)
    table.to_csv(path.replace('.json', '_terms.csv'), index=False)
    print(f'wrote {path} and {path.replace(".json", "_terms.csv")}')
    print_bin_counts(obj, dat)
    if plots:
        pdf = os.path.join(plot_dir, f'bbbar_tuning_{ftag}.pdf')
        plot_terms(obj, dat, obj.theta0, p_fit, pdf, title=f'BBbar tuning {ftag} ({doc["meta"]["date"]})',
                   status=res['status'])
        print(f'wrote {pdf}')
        check = bio.CHECK_MODELS.get(fit_model)
        if check:
            # B4-target: the SR variables MissM2 x p_D_l as a check (not fitted) at the fitted parameters
            e_chk = bio.all_edges(sub, open_samples, regions=regions, fit_model=check)
            chk = build(sub, e_chk, priors, W, regions, check, alpha, fix, no_prior, free_pd_p0, pd_a_start, form,
                        pv_up=pv_up, dplus_up=dplus_up)
            pdf = os.path.join(plot_dir, f'bbbar_tuning_{ftag}_check-{check}.pdf')
            plot_terms(chk, bio.data_histograms(chk, data), chk.theta0, p_fit, pdf,
                       title=f'BBbar tuning {ftag}: check in {check}, not fitted ({doc["meta"]["date"]})',
                       status=res['status'])
            print(f'wrote {pdf}')
    summary(doc)
    # a V3 verdict of an earlier tuning with this tag must not survive a skipped or failed monitor (review 2026-12-17)
    for old in (os.path.join(out_dir, f'bbbar_tuning_{ftag}_v3.csv'), os.path.join(out_dir, f'bbbar_tuning_{ftag}_v3.json'),
                os.path.join(plot_dir, f'bbbar_tuning_{ftag}_v3.pdf')):
        if os.path.exists(old):
            os.remove(old)
            print(f'removed the V3 output of an earlier tuning: {old}')
    if v3:
        run_v3(sub, data, doc, W, ftag, out_dir, plot_dir, priors, open_samples, plots, label)
    return doc


def run_v3(samples, data, doc, W, tag, out_dir, plot_dir, priors, open_samples, plots, label=''):
    """The V3 monitor after a tuning (v3-monitor, user 2026-12-17): the tuning outputs are written before, so a
    failure of the monitor is reported (doc['v3'] = {'error': ...}) and does not stop the run."""
    try:
        _, ver = bv3.run_v3(samples, data, doc, W, tag, out_dir, plot_dir, priors=priors, open_samples=open_samples,
                            plots=plots, tuning=os.path.join(out_dir, f'bbbar_tuning_{tag}.json'))
        doc['v3'] = dict(passed=ver['v3_passed'], failed_terms=ver['failed_terms'], n_terms=ver['n_terms'])
    except Exception as err:                 # noqa: BLE001  (the tuning itself is already written)
        print(f'[{label}] WARNING: the V3 monitor FAILED: {type(err).__name__}: {err}')
        doc['v3'] = dict(error=f'{type(err).__name__}: {err}')


SHAPE_REF_CELL = (511, 'n1_py_same')     # the overlay is normalized on this cell (the largest D-side PYTHIA cell)


def shape_row(form, doc):
    """One row of the shape comparison (B4-pD-shapes)."""
    st, par = doc['status'], doc['parameters']
    r = dict(form=form, valid=st['valid'], usable=st['usable'], closure_passed=doc['closure']['passed'],
             # the Barlow-Beeston-lite deviance (goodness of fit; for a quasi-likelihood fit the minimized sum is
             # fit_objective, which is not comparable between forms: each holds its own variance; bb-bias 2026-12-16)
             deviance=st.get('gof_deviance', st['deviance']), fit_objective=st['deviance'],
             estimator=st.get('estimator', 'deviance'), n_bins=st['n_bins'], n_free=st['n_free'],
             at_limit=' '.join(st['at_limit']), near_limit=' '.join(st['near_limit']), error='')
    for n in ('a', 'N1', 'N2') + PD_FORM_PARAMS[form]:
        if n in par:
            r[n], r[f'{n}_err'] = par[n]['value'], par[n]['error']
    return r


def pd_factor_curve(W, form, values, x, cell=SHAPE_REF_CELL):
    """The p*_D factor of a form at the momenta x for one cell (the forms differ between cells only by the
    normalization), from its fitted parameter values (missing: start values)."""
    p = bm.start_params()
    p.update({n: v for n, v in values.items() if n in p})
    b, c = cell
    kc = p[bm.PV_PARAM] if c == bm.PV_CELL else 0.0        # the cell n2_py is normalized after its k_pv weights
    if form in ('exp', 'exp-free'):
        return W.pd_shape(x, p['pd_A'], p['pd_p0']) / W.pd_norm(b, c, p['pd_A'], p['pd_p0'], kc)
    if form == 'power':
        return W.pd_power_factor(x, b, c, p['pd_k'], p['pd_lam'], kc)
    if form == 'mx':
        return W.pd_mx_factor(x, b, c, p['pd_kt'], p['pd_beta'], kc)
    if form == 'bins':
        f = np.array([p[n] for n in bm.PD_BIN_PARAMS])
        i = np.clip(np.searchsorted(np.asarray(bm.PD_BIN_EDGES), x, side='right') - 1, 0, len(f) - 1)
        return f[i] / float(W.pd_bin_fractions(b, c, kc) @ f)
    return np.ones_like(np.asarray(x, dtype=float))


def write_shapes(rows, docs, W, tag, out_dir, plot_dir, plots=True):
    """The comparison table of the forms (deviance change against 'none' when it ran) and the overlay plot."""
    tab = pd.DataFrame(rows)
    if 'none' in docs and 'deviance' in tab:
        st0 = docs['none']['status']
        d0, n0 = st0.get('gof_deviance', st0['deviance']), st0['n_free']
        tab['delta_deviance'] = tab['deviance'] - d0
        tab['delta_n_free'] = tab['n_free'] - n0
    path = os.path.join(out_dir, f'bbbar_tuning_{tag}_shapes.csv')
    tab.to_csv(path, index=False)
    print(f'wrote {path}')
    with pd.option_context('display.width', 220, 'display.float_format', '{:.4g}'.format):
        cols = [c for c in ('form', 'valid', 'usable', 'closure_passed', 'deviance', 'delta_deviance', 'n_free',
                            'delta_n_free', 'at_limit', 'error') if c in tab]
        print(tab[cols].to_string(index=False))
    if not plots or not docs:
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x = np.linspace(0.005, 2.6, 400)
    fig, ax = plt.subplots(figsize=(8.5, 11))
    ax.set_position([0.12, 0.45, 0.8, 0.45])
    styles = {'none': ('0.5', ':'), 'exp': ('C1', '--'), 'exp-free': ('C2', '-.'), 'power': ('C0', '-'),
              'mx': ('C3', '-'), 'bins': ('k', '-')}
    for form, doc in docs.items():
        vals = {n: v['value'] for n, v in doc['parameters'].items()}
        col, ls = styles.get(form, ('C3', '-'))
        st_ = doc['status']
        lab = f"{form}: deviance {st_.get('gof_deviance', st_['deviance']):.1f}, {st_['n_free']} free"
        if form == 'bins':
            e = np.array(bm.PD_BIN_EDGES[:-1] + (2.6,))
            c = 0.5 * (e[1:] + e[:-1])
            y = pd_factor_curve(W, form, vals, c)
            norm = y / np.array([vals.get(n, 1.0) for n in bm.PD_BIN_PARAMS])
            err = np.array([doc['parameters'][n]['error'] if n in doc['parameters'] else 0.0
                            for n in bm.PD_BIN_PARAMS]) * norm
            ax.errorbar(c, y, yerr=err, xerr=0.5 * np.diff(e), fmt='o', color=col, ms=4, label=lab + ' (HESSE errors)')
        else:
            ax.plot(x, pd_factor_curve(W, form, vals, x), color=col, ls=ls, label=lab)
    ax.axhline(1.0, color='0.8', lw=0.8)
    # y range from the curves above 50 MeV and the bins, at most 5 (a form on a limit can spike at p -> 0)
    top = [1.0]
    for form, doc in docs.items():
        vals = {n: v['value'] for n, v in doc['parameters'].items()}
        top.append(float(np.max(pd_factor_curve(W, form, vals, x[x >= 0.05]))))
    ymax = min(5.0, 1.15 * max(top))
    ax.set_ylim(0.0, ymax)
    if max(top) > ymax:
        ax.text(0.02, 0.97, f'y axis cut at {ymax:.1f}', transform=ax.transAxes, fontsize=8, va='top')
    ax.set_xlabel('p*_D (GeV, CMS)')
    ax.set_ylabel('p*_D factor of the D-side PYTHIA cells')
    ax.set_title(f'p*_D forms, {tag}: factor for |B| = {SHAPE_REF_CELL[0]} {SHAPE_REF_CELL[1]}\n'
                 '(the other cells differ only by the normalization over their generated D spectrum)', fontsize=9)
    ax.legend(fontsize=8)
    lines = [f"{r['form']}: " + (r['error'] if r.get('error') else
             f"usable {r['usable']}, closure {r['closure_passed']}, on a limit: {r['at_limit'] or '-'}") for r in rows]
    fig.text(0.08, 0.38, '\n'.join(lines), fontsize=8, va='top', family='monospace')
    pdf = os.path.join(plot_dir, f'bbbar_tuning_{tag}_shapes.pdf')
    os.makedirs(plot_dir, exist_ok=True)
    fig.savefig(pdf)
    plt.close(fig)
    print(f'wrote {pdf}')


def print_bin_counts(obj, data):
    """Data candidates per bin of every axis (projections) and the in-fit bins with few data candidates: the check of
    the fixed 3D edges on the first run (B4-binning)."""
    for t in obj.terms:
        shape = [len(e) - 1 for e in t.edges]
        d = np.asarray(data[t.name]).reshape(shape)
        m = obj.mask[t.name]
        print(f'{t.name}: {int(m.sum())}/{t.n_bins} bins in the fit, data {d.sum():.0f}, '
              f'in-fit bins with < 5 / < 1 data: {int(((np.asarray(data[t.name]) < 5) & m).sum())} / '
              f'{int(((np.asarray(data[t.name]) < 1) & m).sum())}')
        if len(shape) > 2:
            for k, (v, e) in enumerate(zip(t.variables, t.edges)):
                proj = d.sum(axis=tuple(j for j in range(len(shape)) if j != k))
                print(f'    {v}: edges {np.round(np.asarray(e, dtype=float), 3).tolist()}; data {proj.astype(int).tolist()}')


def summary(doc):
    st = doc['status']
    quasi = st.get('estimator') == 'quasi'
    print(f'status: valid {st["valid"]}, EDM {st["edm"]:.2g}, deviance {st.get("gof_deviance", st["deviance"]):.1f} '
          f'over {st["n_bins"]} bins'
          + (f' (quasi-likelihood: minimized sum {st["deviance"]:.1f}, {st["ql_iterations"]} iterations, '
             f'{"converged" if st["ql_converged"] else "NOT converged"})' if quasi else '') + ' '
          f'({st["n_free"]} free parameters), restarts {st["restarts"]}; closure '
          f'{"PASSED" if doc["closure"]["passed"] else "FAILED"}; '
          f'{"USABLE" if st["usable"] else "NOT USABLE: " + "; ".join(st["reasons"])}; on a limit {st["at_limit"]}, '
          f'near a limit {st["near_limit"]}')
    rows = [dict(parameter=n, value=v['value'], error=v['error'], expected=v['expected_sigma'],
                 prior_pull=v['prior_pull'], post_over_prior=v['sigma_post_over_prior'])
            for n, v in doc['parameters'].items()]
    with pd.option_context('display.width', 200, 'display.float_format', '{:.4g}'.format):
        print(pd.DataFrame(rows).to_string(index=False))
        print(pd.DataFrame([dict(term=k, n_bins=v['n_bins'], before=v['deviance_before'], after=v['deviance_after'])
                            for k, v in doc['terms'].items()]).to_string(index=False))


def _driver_5b():
    spec = importlib.util.spec_from_file_location('drv5b', os.path.join(ROOT, 'scripts', '5b_BBbkg_c_propagation.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main(argv=None):
    st = bio.read_settings()                        # provisional B5 settings (b5-settings, 2026-12-12)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--settings', default=None, help=f'settings JSON (default {bio.SETTINGS_JSON}); its values are '
                                                     'the defaults of the options below')
    ap.add_argument('--channels', nargs='+', default=None, help=f'default from the settings ({st["channels"]})')
    ap.add_argument('--runs', nargs='+', default=None, help=f'default from the settings ({st["runs"]})')
    ap.add_argument('--regions', nargs='+', default=None, choices=list(bio.CR_REGIONS),
                    help=f'default from the settings ({st["regions"]})')
    ap.add_argument('--fit-model', default=None, choices=list(bio.FIT_MODELS),
                    help=f'default from the settings ({st["fit_model"]})')
    ap.add_argument('--alpha', type=float, default=1.0, help='weight of the nROE shape term (kinematic-2d-plus-roe)')
    ap.add_argument('--separate-channels', action='store_true', help='one fit per channel (cross-check)')
    ap.add_argument('--fix', nargs='*', default=None,
                    help=f'parameters fixed at their start values, instead of the settings list ({st["fix"]}; trim, '
                         'user 2026-12-26); --fix without names: none of them. Another list than the settings one needs '
                         '--tag')
    ap.add_argument('--no-prior', nargs='*', default=[], help='parameters whose prior is dropped')
    ap.add_argument('--free-pd-p0', action='store_true',
                    help='fit pd_p0 too (default fixed at 0.4 GeV: not identifiable at pd_A = 0; B4-pD-form)')
    ap.add_argument('--pd-form', nargs='+', default=None, choices=PD_FORMS,
                    help='p*_D correction of the PYTHIA cells, one or several (fitted one after the other on the same '
                         'samples, plus a comparison table and plot; with mx and bins also the p*_D form systematic '
                         '<tag>_pdform_syst.csv): none; exp = 1 - A exp(-p/p0), p0 fixed; exp-free = the same with p0 free; bins = free weight per p*_D bin of the 3D '
                         'target (pd_f5, 0.8-1.0 GeV, fixed at 1); power = p^k exp(-lam p); mx = p^kt exp(-beta m_X^2), '
                         'm_X the mass recoiling against the D in B -> D X (B at rest; the default, B4-mx-nominal; '
                         'exp-free with --free-pd-p0)')
    ap.add_argument('--pd-a-start', type=float, default=None,
                    help=f'start of pd_A (default {PD_A_START_FREE_P0} with --free-pd-p0, else 0)')
    ap.add_argument('--estimator', default=None, choices=list(bio.ESTIMATORS),
                    help=f'the fit\'s estimator (default from the settings, {st["estimator"]}): quasi = quasi-'
                         'likelihood, removes the bias of the deviance (bb-bias, 2026-12-16); deviance = the profiled Barlow-Beeston-lite '
                         'deviance of the tunings before 2026-12-16 (biased; for comparison)')
    ap.add_argument('--minos', action='store_true')
    ap.add_argument('--toys', type=int, default=0, help='Poisson toys of the Asimov data (pulls)')
    ap.add_argument('--samples-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples')
    ap.add_argument('--wc-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples/MC16rd/4S_{run}_deimos_1')
    ap.add_argument('--priors', default=bio.PRIORS_JSON, help='continuum priors of 5a_continuum_priors.py')
    ap.add_argument('--continuum-placeholder', type=float, default=None)
    ap.add_argument('--no-data-binning', action='store_true', help='automatic binning from MC only')
    ap.add_argument('--no-plots', action='store_true')
    ap.add_argument('--fakeD-tilt', action=argparse.BooleanOptionalAction, default=None,
                    help='fit a linear p*_D tilt of the BB fake D per region and channel (wcsb-tilt, user 2026-12-18); '
                         'default: the settings (fakeD_tilt, nominal since tilt-nominal 2026-12-18); the tag ends in '
                         '_fdtilt with the tilt and never without it')
    ap.add_argument('--fakeD-win', action='store_true',
                    help='study (fdwin, user 2026-12-20): a free factor win_fakeD_<region> on the BB fake D of the D_M '
                         'window only, per region and shared by e and mu (a free fake-D window / sideband ratio); '
                         'the tag ends in _fdwin with it and never without it')
    ap.add_argument('--pv-up', action='store_true',
                    help='fit k_pv (b6-dplus, user 2026-12-21): the pseudoscalar / vector share of the upper-vertex D '
                         'of PYTHIA b -> c cbar s(d) (cell n2_py: x (1 + k_pv) for an upper-vertex D, x (1 - k_pv R_pv) '
                         f'for a D*; prior Gaussian {bm.PV_START} +- 0.3, start at its centre); off (k_pv = 0) without '
                         'it; the tag ends in _kpv with it and never without it')
    ap.add_argument('--dplus-up', action='store_true',
                    help='study (b6-dplus-diag, user 2026-12-21): fit a free factor 1 + k_dpup on every candidate whose '
                         'D is a true D+- from the upper vertex of its B (no prior; needs CC-comb among the regions); '
                         'off (k_dpup = 0) without it; the tag ends in _dpup with it and never without it')
    ap.add_argument('--mu-eff-table', default=bio.MU_EFF_TABLES[0], choices=list(bio.MU_EFF_TABLES),
                    help='study (mu-dip, 2026-12-23): the control sample of the muon ID efficiency correction: both = the '
                         'nominal (two-photon at low momentum, radiative mu mu elsewhere; pid-switch), Radmumu = the '
                         f'radiative one everywhere; the tag ends in {MU_EFF_SUFFIX} with it and never without it')
    ap.add_argument('--no-v3', action='store_true', help='skip the V3 monitor after the fit (v3-monitor; standalone: '
                                                          'scripts/12_BBbkg_v3_projections.py)')
    ap.add_argument('--tag', default=None, help='default: the settings tag when fit model, regions, channels and '
                                                'runs are the settings ones, else <fit-model>_<regions>_<runs>[_sep]')
    args = ap.parse_args(argv)
    if args.settings:
        st = bio.read_settings(args.settings)
        bio.SETTINGS_JSON = os.path.abspath(args.settings)          # region_cut follows the same file
    user_tag = args.tag is not None
    from_settings = all(getattr(args, k) is None for k in ('channels', 'runs', 'regions', 'fit_model'))
    args.channels = args.channels or list(st['channels'])
    args.runs = args.runs or list(st['runs'])
    args.regions = args.regions or list(st['regions'])
    args.fit_model = args.fit_model or st['fit_model']
    args.estimator = args.estimator or st['estimator']
    if args.pd_form is None and not args.free_pd_p0:
        args.pd_form = list(st['pd_forms'])
    if args.fit_model == 'kinematic-2d-plus-roe':
        print('WARNING: kinematic-2d-plus-roe is a study option: every event enters twice, the HESSE errors are not '
              'a covariance (M6.3)')
    reg = '+'.join(r.split('-')[0] for r in args.regions)
    tag = args.tag or (st['tag'] if from_settings and not args.separate_channels else
                       f'{args.fit_model}_{reg}_{"+".join(args.runs)}{"_sep" if args.separate_channels else ""}')
    if args.fakeD_tilt is None:
        args.fakeD_tilt = bool(st['fakeD_tilt'])
    tag = tag[:-len(MU_EFF_SUFFIX)] if tag.endswith(MU_EFF_SUFFIX) else tag
    tag = fake_d_tag(tag, args.fakeD_tilt, args.fakeD_win, args.pv_up, args.dplus_up)
    bio.MU_EFF_TABLE = args.mu_eff_table            # read by bio.load_region
    tag += MU_EFF_SUFFIX if args.mu_eff_table != bio.MU_EFF_TABLES[0] else ''
    args.tag = tag                                  # the tag used (recorded in args for the loaders and tests)
    nominal_fix = settings_fix(st['fix'], args.channels, args.regions, args.fakeD_tilt, args.fakeD_win)
    if args.fix is None:
        args.fix = nominal_fix
    elif set(args.fix) != set(nominal_fix) and not user_tag:   # else it would overwrite the nominal files
        raise SystemExit(f'--fix {args.fix} is not the settings list {nominal_fix}: give a --tag of its own')
    print(f'fixed at their start values: {args.fix or "none"}')
    args.regions = tuple(args.regions)
    args.with_sr = False
    args.slim_columns = True                        # only the columns the tuning reads (memory; S1, 2026-12-08)
    # the options before the (long) loading; run() checks them again on the loaded channels
    check_options(args.channels, args.regions, args.fix, args.no_prior, args.fakeD_tilt, args.fakeD_win, args.pv_up,
                  args.dplus_up)
    model_table = bm.ModelTable()
    samples, opens, data, util = _driver_5b().load_all(args, model_table, with_data=True)
    priors = bio.read_continuum_priors(args.priors, util, args.channels, regions=args.regions,
                                       placeholder=args.continuum_placeholder)
    run(samples, data, priors, tag, open_samples=opens, regions=args.regions, fit_model=args.fit_model,
        alpha=args.alpha, separate_channels=args.separate_channels, fix=args.fix, no_prior=args.no_prior,
        minos=args.minos, toys=args.toys, model_table=model_table,
        extra_config=dict(runs=args.runs, mu_eff_table=args.mu_eff_table, lepton_twophoton=util.LEPTON_EFF_TWOPHOTON,
                          comb_cut=bio.normalize_cut(bio.comb_cut(util)),
                          settings=os.path.relpath(bio.SETTINGS_JSON, bio.ROOT)),
        plots=not args.no_plots, free_pd_p0=args.free_pd_p0, pd_a_start=args.pd_a_start,
        pd_form=args.pd_form, estimator=args.estimator, v3=not args.no_v3, fakeD_tilt=args.fakeD_tilt,
        fakeD_win=args.fakeD_win, pv_up=args.pv_up, dplus_up=args.dplus_up)


if __name__ == '__main__':
    main()
