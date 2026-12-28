"""V1 toys of the nominal tuning (ladder, AGREED 2026-12-13; docs/details/PART_B_PLAN.md, section 13): Poisson toys of the
tuning objective at the tuned point, each fitted like the data, for the V1 pull criteria and the V2 deviance
reference.

Run by the analyst (Belle II rule: MC is not passed to agents; no data is read). The toys are independent: split
them over parallel jobs with --first / --n (toy k always gets the same random numbers, whatever the split), then
merge once all jobs are done:

    python3 scripts/10_BBbkg_toys.py --tuning BBbkg_weights/bbbar_tuning_<tag>_mx.json --first 0 --n 25
    python3 scripts/10_BBbkg_toys.py --tuning BBbkg_weights/bbbar_tuning_<tag>_mx.json --first 25 --n 25
    ...                                                                         (up to --first 175 for 200 toys)
    python3 scripts/10_BBbkg_toys.py --tuning BBbkg_weights/bbbar_tuning_<tag>_mx.json --merge

The same jobs and the merge can be submitted to the KEKCC LSF batch system in one command with
scripts/10b_BBbkg_toys_b2luigi.py (same functions, same output files). With --no-prior-draw the tag gets the suffix
_nopriordraw, so those toys never mix with the nominal ones.

Per toy (bbbar_fit.toys_at): the objective of the tuning (bbbar_io.tuning_settings: fit model, regions, channels,
runs, control-region edges, continuum priors, no_prior; the tuning's free parameters, nu_nonres included) with the
start at the tuned values; data = Poisson(nu(tuned)); the prior measurements drawn around the tuned values (each
prior's curvature; parameters on a hard bound such as nu_nonres at its limit are not drawn); fitted with
bbbar_fit.minuit_fit as the data. Template fluctuation (toy-fluct, user 2026-12-14): before the Poisson draw each
bin's prediction is shifted by a Gaussian with the fit's extra variance (MC statistics sum w^2 and the continuum
shape terms delta, as in the Barlow-Beeston-lite deviance), so the toys scatter as the fit assumes the data do;
the toys before 2026-12-14 drew Poisson(nu(tuned)) only and gave too low a deviance reference.

Outputs (each file is written under a temporary name and renamed when complete, so a killed job leaves no partial
file): job: BBbkg_weights/bbbar_toys_<tag>_<first>-<last>.csv (one row per toy: valid, deviance, per-term data
deviance dev_<term>, value / error / pull per parameter). Merge: BBbkg_weights/bbbar_toys_<tag>_pulls.csv (per
parameter: n, mean pull and width with errors, V1 pass), _deviance.csv (per term: data deviance of the tuning,
toy mean and spread, p-value = fraction of toys at or above the data: V2), .json (meta, verdicts) and a US Letter
PDF in Notebooks/Plotting/plots/bbbar_toys/.

Needs: uproot, numpy, pandas, lightgbm, iminuit, matplotlib.
"""
import argparse
import datetime
import glob
import json
import os
import re
import resource
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'tools'))
import bbbar_fit as bf            # noqa: E402
import bbbar_io as bio            # noqa: E402
import bbbar_model as bm          # noqa: E402

OUT_DIR = os.path.join(ROOT, 'BBbkg_weights')
PLOT_DIR = os.path.join(ROOT, 'Notebooks', 'Plotting', 'plots', 'bbbar_toys')
SEED = 20261213
# V1 criteria (ladder, AGREED 2026-12-13)
PULL_MEAN_MAX = 0.2
PULL_WIDTH = (0.85, 1.15)
# V2: a term passes if the fraction of toys with a deviance at or above the data's is at least this
DEV_P_MIN = 0.01
V1_RULE = ('v1-limit-rule (user 2026-12-17): a parameter at or near a limit of the tuning is reported, not judged, '
           'by its pull (truncated at the limit by construction); instead the SR comb + hadB yield of every SR term '
           '(linear, from the 5b NP JSON: gradient and the parameter covariance with the nu_nonres NP) must pass the '
           'same pull criteria in the toys; every other parameter is judged by its pull as before. '
           'v1-leftovers (user 2026-12-18): a parameter biased only through a parameter at a limit is reported, not '
           'judged: its pull width passes and, in the toys whose at-limit parameters were fitted at the same limit, its '
           'pull mean passes and is consistent with 0 within 2 x its error (v1-limit-err, user 2026-12-18), and it differs from the pull mean of the '
           'other toys by at least 2 combined errors (v1-limit-diff, user 2026-12-18); with several parameters at a limit, each is tried on its own and one passing is enough (v1-limit-each, user 2026-12-19), with the 2-error difference raised to its Bonferroni value for the number of at-limit parameters (v1-limit-bonf, user 2026-12-19); leftovers the user accepted for a tuning (V1_ACCEPTED) are reported, not judged')
# v1-leftovers: a toy counts as fitted at the limit when the at-limit parameter is within this fraction of its HESSE
# error of the tuned (limit) value; at least LIMIT_MIN_TOYS such toys are needed to excuse a parameter
LIMIT_TOL = 0.01
LIMIT_MIN_TOYS = 20
# v1-limit-err (user 2026-12-18): the at-limit pull mean must also be within this many of its errors of 0
LIMIT_MEAN_NSIGMA = 2.0
# v1-limit-diff (user 2026-12-18): the at-limit and the other toys' pull means must differ by this many combined errors
LIMIT_DIFF_NSIGMA = 2.0
# v1-limit-bonf (user 2026-12-19): with K parameters at a limit, each tried on its own (v1-limit-each), the group
# difference must pass the Bonferroni-corrected threshold: the same two-sided tail probability as LIMIT_DIFF_NSIGMA,
# divided by K (2.00 / 2.28 / 2.43 / 2.53 sigma for K = 1 / 2 / 3 / 4)


def limit_diff_nsigma(k):
    """v1-limit-bonf: the group-difference threshold in sigma for k at-limit parameters tried (k <= 1: unchanged)."""
    from scipy.stats import norm
    k = max(int(k), 1)
    return float(LIMIT_DIFF_NSIGMA) if k == 1 else float(norm.isf(norm.sf(LIMIT_DIFF_NSIGMA) / k))
# leftovers the user accepted, per tuning tag and parameter (reason); reported, not judged
V1_ACCEPTED = {
    ('kinematic-3d_CC+WC_run1+run2_nominal_mx', 'norm_fakeD_WC-comb_mu'):
        'v1-leftovers (user 2026-12-18): pull mean -0.22 +- 0.07 in toys-1217, also with nu_nonres at its limit; '
        'the SR yield pulls pass; tracked under mc-template-bias',
    ('kinematic-3d_CC+WC_run1+run2_nominal_b7_pid2_fdtilt_mx', 'r_bg'):
        'b8-pid2-chain (user 2026-12-25): pull mean -0.69 +- 0.07, 0.00 +- 0.15 with nu_nonres and k_dds both at '
        'their limits; worth 0.16 % of the SR comb + hadB yield; the SR yield pulls pass',
    ('kinematic-3d_CC+WC_run1+run2_nominal_b7_pid2_trim_fdtilt_mx', 'norm_fakeD_WC-comb_mu'):
        'trim-run (user 2026-12-26): pull mean +0.25 +- 0.07 (-0.01 in the full model); 0.5 % of the WC-comb mu '
        'fake-D yield, no term in the SR; the SR yield pulls pass',
}


def _limit_stats(ok, col, m, r, diff_nsigma=LIMIT_DIFF_NSIGMA):
    """v1-leftovers statistics of one pull column for the toy selection m (at the limit) against ~m."""
    x = ok.loc[m, col].dropna().to_numpy(float)
    y = ok.loc[~m, col].dropna().to_numpy(float)
    n, no = len(x), len(y)
    mean = float(x.mean()) if n else np.nan
    err = float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
    mo = float(y.mean()) if no else np.nan
    eo = float(y.std(ddof=1) / np.sqrt(no)) if no > 1 else np.nan
    ds = abs(mean - mo) / np.hypot(err, eo) if n > 1 and no > 1 and np.hypot(err, eo) > 0 else np.nan
    width_ok = bool(PULL_WIDTH[0] <= r['width'] <= PULL_WIDTH[1])
    via = bool(not r['passed'] and width_ok and n >= LIMIT_MIN_TOYS and no >= LIMIT_MIN_TOYS
               and abs(mean) <= PULL_MEAN_MAX and abs(mean) <= LIMIT_MEAN_NSIGMA * err and ds >= diff_nsigma)
    return dict(n_at_limit=n, mean_at_limit=mean, mean_at_limit_err=err, n_other=no, mean_other=mo,
                mean_other_err=eo, diff_sigma=float(ds), diff_needed=float(diff_nsigma), via_limit=via)


def limit_conditioned(tab, pulls, doc):
    """v1-leftovers (2026-12-18): per parameter not at or near a limit, the pull mean and its error over the valid
    toys whose at-limit parameter (at_limit in the tuning) was fitted at the tuned (limit) value, within LIMIT_TOL x
    HESSE. v1-limit-each (user 2026-12-19): with several parameters at a limit, each is tried on its own (the toys
    with that one at its limit against the others), and a parameter is excused if one of them passes; before, the
    toys needed all of them at their limit at once, which only thinned the sample when one of them is unrelated.
    Returns (DataFrame parameter, limit_parameter, n_at_limit, mean_at_limit, mean_at_limit_err, n_other, mean_other,
    mean_other_err, diff_sigma, via_limit), via_limit = the parameter fails, its pull width passes, and its at-limit
    mean passes (|mean| <= PULL_MEAN_MAX, >= LIMIT_MIN_TOYS toys, and |mean| <= LIMIT_MEAN_NSIGMA x its error,
    v1-limit-err 2026-12-18), and the at-limit and the other toys differ, |mean_at_limit - mean_other| >=
    LIMIT_DIFF_NSIGMA x their combined error, with >= LIMIT_MIN_TOYS other toys (v1-limit-diff 2026-12-18: a bias
    unrelated to the limit is the same in both groups); with K at-limit parameters tried the difference must reach
    limit_diff_nsigma(K), the Bonferroni-corrected threshold (v1-limit-bonf 2026-12-19; diff_needed). limit_parameter is the at-limit parameter whose split is
    reported: the first (tuning order) that excuses the parameter, else the one with the largest diff_sigma."""
    par = doc['parameters']
    lim_names = [n for n, p in par.items() if p.get('at_limit') and f'value_{n}' in tab]
    ok = tab[tab.valid.astype(bool)]
    masks = {}
    for n in lim_names:
        tol = LIMIT_TOL * max(float(par[n].get('error') or 0.0), 1e-6)
        masks[n] = np.abs(ok[f'value_{n}'].to_numpy(float) - float(par[n]['value'])) <= tol
    cols = ['parameter', 'limit_parameter', 'n_at_limit', 'mean_at_limit', 'mean_at_limit_err', 'n_other',
            'mean_other', 'mean_other_err', 'diff_sigma', 'diff_needed', 'via_limit']
    need = limit_diff_nsigma(len(lim_names))
    rows = []
    for r in pulls.to_dict('records'):
        if r['at_limit'] or r['near_limit']:
            continue
        col = f"pull_{r['parameter']}"
        if not lim_names:
            rows.append(dict(parameter=r['parameter'], limit_parameter=None, n_at_limit=0, mean_at_limit=np.nan,
                             mean_at_limit_err=np.nan, n_other=0, mean_other=np.nan, mean_other_err=np.nan,
                             diff_sigma=np.nan, diff_needed=need, via_limit=False))
            continue
        tries = [dict(limit_parameter=n, **_limit_stats(ok, col, masks[n], r, need)) for n in lim_names]
        best = next((t for t in tries if t['via_limit']), None)
        if best is None:
            best = max(tries, key=lambda t: -1.0 if np.isnan(t['diff_sigma']) else t['diff_sigma'])
        rows.append(dict(parameter=r['parameter'], **best))
    return pd.DataFrame(rows, columns=cols)


def sr_yield_pulls(tab, doc, nps):
    """V1 rule for parameters at a limit (v1-limit-rule, 2026-12-17): per SR term of the 5b NP JSON `nps` (path or
    dict), the toy's linear SR comb + hadB yield shift g . (value - tuned) over its propagated uncertainty
    sqrt(g C g), C = the 5b parameter covariance with nu_nonres (held block + its NP: covariance_full; without a
    held parameter: the fit covariance). Returns a DataFrame (one row per term)."""
    nps = json.load(open(nps)) if isinstance(nps, str) else nps
    if len(nps['setups']) != 1:
        raise ValueError('one joint tuning setup expected in the NP JSON')
    st = nps['setups'][0]
    if 'sr_yield' not in st:
        raise ValueError('the NP JSON has no SR yield gradients: rerun 5b_BBbkg_c_propagation.py (nu-np, 2026-12-17)')
    if st.get('held'):
        names, C = st['held']['parameters'], np.asarray(st['held']['covariance_full'], dtype=float)
    else:
        names, C = st['fitted'], np.asarray(st['covariance'], dtype=float)
    par = doc['parameters']
    miss = [n for n in names if f'value_{n}' not in tab or n not in par]
    if miss:
        raise ValueError(f'the toys or the tuning lack parameters of the NP JSON: {miss}')
    tuned = {n: float(par[n]['value']) for n in names}
    th0 = st.get('theta0', {})
    off = [n for n in names if n in th0 and abs(th0[n] - tuned[n]) > 1e-6 * max(1.0, abs(tuned[n]))]
    if off:
        raise ValueError(f'the NP JSON was linearized at another point than this tuning ({off[:5]}): rerun 5b')
    ok = tab[tab.valid.astype(bool)]
    dx = np.column_stack([ok[f'value_{n}'].to_numpy(float) - tuned[n] for n in names])
    rows = []
    for term, e in st['sr_yield'].items():
        g = np.array([e['gradient'].get(n, 0.0) for n in names])
        sig = float(np.sqrt(g @ C @ g))
        x = dx @ g / sig if sig > 0 else np.full(len(dx), np.nan)
        x = x[np.isfinite(x)]
        n = len(x)
        mean = float(x.mean()) if n else np.nan
        width = float(x.std(ddof=1)) if n > 1 else np.nan
        rows.append(dict(term=term, nominal=e['nominal'], sigma=sig, sigma_rel=sig / e['nominal'] if e['nominal'] else np.nan,
                         n=n, mean=mean, mean_err=width / np.sqrt(n) if n > 1 else np.nan, width=width,
                         width_err=width / np.sqrt(2 * (n - 1)) if n > 1 else np.nan,
                         passed=bool(n > 1 and abs(mean) <= PULL_MEAN_MAX and PULL_WIDTH[0] <= width <= PULL_WIDTH[1])))
    return pd.DataFrame(rows)


def tag_of(tuning):
    base = os.path.basename(tuning)
    return base[len('bbbar_tuning_'):-len('.json')] if base.startswith('bbbar_tuning_') else os.path.splitext(base)[0]


def default_tag(tuning, randomize_priors=True):
    """The tuning tag, with _nopriordraw when the prior measurements are not drawn."""
    return tag_of(tuning) + ('' if randomize_priors else '_nopriordraw')


def part_path(tag, first, n, out_dir=OUT_DIR):
    """The job table of toys first .. first + n - 1."""
    return os.path.join(out_dir, f'bbbar_toys_{tag}_{first:04d}-{first + n - 1:04d}.csv')


def merge_paths(tag, out_dir=OUT_DIR, plot_dir=PLOT_DIR):
    """The merge outputs: pulls and deviance tables, the meta JSON (written last) and the PDF."""
    base = os.path.join(out_dir, f'bbbar_toys_{tag}')
    return dict(pulls=base + '_pulls.csv', deviance=base + '_deviance.csv', sr_yield=base + '_sr_yield.csv',
                json=base + '.json',
                pdf=os.path.join(plot_dir, f'bbbar_toys_{tag}.pdf'))


def _atomic(path, write):
    """write(tmp_path), then rename to path: a reader never sees a partial file."""
    tmp = f'{path}.tmp{os.getpid()}'
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def peak_memory_gb():
    """Peak resident memory of this process so far (Linux reports kB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def load_samples(tuning, samples_dir, wc_dir):
    """(samples {channel: {region: {component: DataFrame}}}, ModelTable) of the tuning's channels, regions and runs;
    prints the loading time (for the choice of toys per job)."""
    t0 = time.time()
    samples, model_table, _ = bio.load_tuning_samples(tuning, samples_dir, wc_dir)
    print(f'samples loaded in {time.time() - t0:.0f} s; peak memory {peak_memory_gb():.2f} GB')
    return samples, model_table


def toy_fitted(doc):
    """The tuning's free parameters (bbbar_io.tuning_free_parameters)."""
    return bio.tuning_free_parameters(doc)


def build_objective(samples, doc, W):
    """The tuning's objective at the tuned values (bbbar_io.tuning_objective)."""
    return bio.tuning_objective(samples, doc, W)


def run_job(samples, tuning, first, n, tag=None, out_dir=OUT_DIR, model_table=None, seed=SEED,
            randomize_priors=True, **fit_kw):
    """Toys first .. first + n - 1; writes and returns the per-toy table."""
    doc = json.load(open(tuning)) if isinstance(tuning, str) else tuning
    tag = tag or (tag_of(tuning) if isinstance(tuning, str) else 'toys')
    W = bm.ModelWeights(model_table or bm.ModelTable())
    obj = build_objective(samples, doc, W)
    print(f'toys {first}-{first + n - 1}: {len(obj.fitted)} fitted, '
          f'{sum(int(m.sum()) for m in obj.mask.values())} bins')
    t0 = time.time()
    tab = bf.toys_at(obj, range(first, first + n), seed=seed, randomize_priors=randomize_priors, **fit_kw)
    print(f'{n} toy fits in {time.time() - t0:.0f} s ({(time.time() - t0) / n:.0f} s per toy)')
    os.makedirs(out_dir, exist_ok=True)
    path = part_path(tag, first, n, out_dir)
    _atomic(path, lambda t: tab.to_csv(t, index=False))
    print(f'wrote {path} ({int(tab.valid.sum())} of {len(tab)} valid); peak memory {peak_memory_gb():.2f} GB')
    return tab


def load_parts(tag, out_dir=OUT_DIR, files=None):
    """The job tables of a tag (all in out_dir, or the given files), concatenated; duplicate toy indices stop
    the merge."""
    if files is None:
        pat = re.compile(re.escape(f'bbbar_toys_{tag}_') + r'\d{4}-\d{4}\.csv$')
        files = sorted(f for f in glob.glob(os.path.join(out_dir, f'bbbar_toys_{tag}_*.csv'))
                       if pat.search(os.path.basename(f)))
    else:
        files = sorted(files)
    if not files:
        raise FileNotFoundError(f'no toy job files bbbar_toys_{tag}_<first>-<last>.csv in {out_dir}')
    parts = [pd.read_csv(f) for f in files]
    # toys made before nu-bound (2026-12-16) gave a prior at a hard bound (nu_nonres at 1) no tilt and no draw;
    # their files carry no bound_priors column and must not be merged with, or relabelled as, the new toys (review)
    # and before lognormal-tilt (2026-12-16): r_bg's prior tilted linearly (no log_priors column)
    old = [os.path.basename(f) for f, t in zip(files, parts)
           if any(c not in t or not t[c].astype(bool).all() for c in ('bound_priors', 'log_priors'))]
    if old:
        raise ValueError(f'{len(old)} toy job files were made before nu-bound / lognormal-tilt (2026-12-16; no '
                         f'bound_priors or log_priors column), e.g. {old[:3]}: delete them (git rm) and rerun the toys')
    tab = pd.concat(parts, ignore_index=True)
    dup = tab.toy[tab.toy.duplicated()].tolist()
    if dup:
        raise ValueError(f'toy indices appear twice (overlapping jobs): {dup[:10]}')
    return tab.sort_values('toy').reset_index(drop=True), files


def summarize(tab, doc):
    """(pulls DataFrame, deviance DataFrame, verdict dict) of the valid toys against the V1 / V2 criteria."""
    ok = tab[tab.valid.astype(bool)]
    par = doc['parameters']
    rows = []
    for c in [c for c in tab.columns if c.startswith('pull_')]:
        name = c[len('pull_'):]
        x = ok[c].dropna().to_numpy(float)
        n = len(x)
        mean = float(x.mean()) if n else np.nan
        width = float(x.std(ddof=1)) if n > 1 else np.nan
        p = par.get(name, {})
        rows.append(dict(parameter=name, n=n, mean=mean, mean_err=width / np.sqrt(n) if n > 1 else np.nan,
                         width=width, width_err=width / np.sqrt(2 * (n - 1)) if n > 1 else np.nan,
                         tuned=p.get('value'), hesse=p.get('error'),
                         at_limit=bool(p.get('at_limit', False)), near_limit=bool(p.get('near_limit', False)),
                         passed=bool(n > 1 and abs(mean) <= PULL_MEAN_MAX and PULL_WIDTH[0] <= width <= PULL_WIDTH[1])))
    pulls = pd.DataFrame(rows)
    drows = []
    for c in [c for c in tab.columns if c.startswith('dev_')]:
        term = c[len('dev_'):]
        x = ok[c].to_numpy(float)
        data_dev = doc.get('terms', {}).get(term, {}).get('deviance_after')
        nb = doc.get('terms', {}).get(term, {}).get('n_bins')
        pval = float(np.mean(x >= data_dev)) if data_dev is not None and len(x) else np.nan
        drows.append(dict(term=term, n_bins=nb, data_deviance=data_dev, toy_mean=float(np.mean(x)) if len(x) else np.nan,
                          toy_std=float(np.std(x, ddof=1)) if len(x) > 1 else np.nan, p_value=pval,
                          passed=bool(np.isfinite(pval) and pval >= DEV_P_MIN)))
    dev = pd.DataFrame(drows)
    verdict = dict(n_toys=int(len(tab)), n_valid=int(len(ok)),
                   v1_pulls_passed=bool(len(pulls) and pulls.passed.all()),
                   v1_failed=pulls.loc[~pulls.passed, 'parameter'].tolist() if len(pulls) else [],
                   v1_failed_at_limit=pulls.loc[~pulls.passed & (pulls.at_limit | pulls.near_limit),
                                                'parameter'].tolist() if len(pulls) else [],
                   v2_deviance_passed=bool(len(dev) and dev.passed.all()),
                   v2_failed=dev.loc[~dev.passed, 'term'].tolist() if len(dev) else [],
                   criteria=dict(pull_mean_max=PULL_MEAN_MAX, pull_width=list(PULL_WIDTH), deviance_p_min=DEV_P_MIN))
    return pulls, dev, verdict


def plot(tab, pulls, dev, path, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    ok = tab[tab.valid.astype(bool)]
    xs = np.linspace(-4, 4, 200)
    with PdfPages(path) as pdf:
        per_page = 12
        recs = pulls.to_dict('records')
        for i0 in range(0, len(recs), per_page):
            fig, axes = plt.subplots(4, 3, figsize=(8.5, 11))
            fig.suptitle(f'{title}: pulls (value - tuned) / HESSE, valid toys {len(ok)} of {len(tab)}\n'
                         f'V1: |mean| <= {PULL_MEAN_MAX}, width {PULL_WIDTH[0]}-{PULL_WIDTH[1]}', fontsize=9)
            for ax, r in zip(axes.flat, recs[i0:i0 + per_page]):
                x = ok[f"pull_{r['parameter']}"].dropna()
                ax.hist(x.clip(-4, 4), bins=24, range=(-4, 4), color='C0', alpha=0.7)
                if len(x):
                    ax.plot(xs, len(x) * (8 / 24) * np.exp(-0.5 * xs ** 2) / np.sqrt(2 * np.pi), color='k', lw=1)
                flag = 'pass' if r['passed'] else 'FAIL'
                lim = (' (at/near limit)' if r['at_limit'] or r['near_limit'] else
                       ' (biased via a limit)' if r.get('via_limit') else ' (accepted)' if r.get('accepted') else '')
                ax.set_title(f"{r['parameter']}{lim}\nmean {r['mean']:.2f}, width {r['width']:.2f}: {flag}",
                             fontsize=7, color='k' if r['passed'] else 'C3')
                ax.tick_params(labelsize=6)
            for ax in list(axes.flat)[len(recs[i0:i0 + per_page]):]:
                ax.axis('off')
            fig.tight_layout(rect=(0, 0, 1, 0.95))
            pdf.savefig(fig)
            plt.close(fig)
        if len(dev):
            recs = dev.to_dict('records')
            fig, axes = plt.subplots(4, 3, figsize=(8.5, 11))
            fig.suptitle(f'{title}: data part of the deviance per term, toys vs the data fit (V2: p >= {DEV_P_MIN})',
                         fontsize=9)
            for ax, r in zip(axes.flat, recs):
                x = ok[f"dev_{r['term']}"]
                ax.hist(x, bins=25, color='C0', alpha=0.7)
                if r['data_deviance'] is not None:
                    ax.axvline(r['data_deviance'], color='C3', lw=1.5)
                ax.set_title(f"{r['term']} ({r['n_bins']} bins)\ndata {r['data_deviance']:.1f}, p = {r['p_value']:.3f}",
                             fontsize=7, color='k' if r['passed'] else 'C3')
                ax.tick_params(labelsize=6)
            for ax in list(axes.flat)[len(recs):]:
                ax.axis('off')
            fig.tight_layout(rect=(0, 0, 1, 0.95))
            pdf.savefig(fig)
            plt.close(fig)


def merge(tuning, tag=None, out_dir=OUT_DIR, plot_dir=PLOT_DIR, plots=True, files=None,
          written_by='scripts/10_BBbkg_toys.py', randomize_priors=True, nps=None):
    """Merge the job tables (all of the tag in out_dir, or the given files) and evaluate V1 / V2. The meta JSON is
    written last: when it exists, the merge finished. nps: the 5b NP JSON of this tuning (v1-limit-rule): the SR
    yield pulls (_sr_yield.csv) and the V1 verdict of the rule; without it v1_passed is None."""
    doc = json.load(open(tuning)) if isinstance(tuning, str) else tuning
    tag = tag or (tag_of(tuning) if isinstance(tuning, str) else 'toys')
    tab, files = load_parts(tag, out_dir, files)
    pulls, dev, verdict = summarize(tab, doc)
    lim = (pulls.at_limit | pulls.near_limit) if len(pulls) else pd.Series(dtype=bool)
    # v1-leftovers (2026-12-18): parameters biased only through an at-limit parameter, and accepted leftovers
    if len(pulls):
        pulls = pulls.merge(limit_conditioned(tab, pulls, doc), on='parameter', how='left')
        pulls['via_limit'] = pulls['via_limit'].fillna(False).astype(bool)
        pulls['accepted'] = [bool(not ok and (tag, n) in V1_ACCEPTED) for n, ok in zip(pulls.parameter, pulls.passed)]
        judged_fail = ~lim & ~pulls.passed & ~pulls.via_limit & ~pulls.accepted
    else:
        judged_fail = pd.Series(dtype=bool)
    verdict.update(v1_rule=V1_RULE, v1_limit_reported=pulls.loc[lim, 'parameter'].tolist() if len(pulls) else [],
                   v1_via_limit=pulls.loc[~lim & pulls.via_limit, 'parameter'].tolist() if len(pulls) else [],
                   v1_via_limit_parameter={r.parameter: r.limit_parameter for r in pulls.loc[~lim & pulls.via_limit].itertuples()}
                   if len(pulls) else {},
                   v1_accepted={n: V1_ACCEPTED[(tag, n)] for n in pulls.loc[pulls.accepted, 'parameter']}
                   if len(pulls) else {},
                   v1_judged_failed=pulls.loc[judged_fail, 'parameter'].tolist() if len(pulls) else [],
                   criteria=dict(verdict['criteria'], limit_tol_hesse=LIMIT_TOL, limit_min_toys=LIMIT_MIN_TOYS,
                                 limit_mean_nsigma=LIMIT_MEAN_NSIGMA, limit_diff_nsigma=LIMIT_DIFF_NSIGMA,
                                 limit_diff_nsigma_used=limit_diff_nsigma(sum(1 for n, q in doc['parameters'].items()
                                                                           if q.get('at_limit') and f'value_{n}' in tab))),
                   v1_passed=None, v1_sr_failed=None, nps=None)
    sry = None
    if nps is not None:
        sry = sr_yield_pulls(tab, doc, nps)
        verdict.update(nps=nps if isinstance(nps, str) else '(dict)',
                       v1_sr_failed=sry.loc[~sry.passed, 'term'].tolist(),
                       v1_passed=bool(len(sry) and sry.passed.all() and not judged_fail.any()))
    paths = merge_paths(tag, out_dir, plot_dir)
    base = os.path.join(out_dir, f'bbbar_toys_{tag}')
    _atomic(paths['pulls'], lambda t: pulls.to_csv(t, index=False))
    _atomic(paths['deviance'], lambda t: dev.to_csv(t, index=False))
    if sry is not None:
        _atomic(paths['sr_yield'], lambda t: sry.to_csv(t, index=False))
    missing = sorted(set(range(int(tab.toy.max()) + 1)) - set(tab.toy.astype(int)))
    meta = dict(written_by=written_by, date=datetime.date.today().isoformat(),
                tuning=tuning if isinstance(tuning, str) else '(dict)', decisions='docs/details/DECISIONS_LOG.md, ladder, v1-toys, toy-fluct, nu-bound, lognormal-tilt, v1-limit-rule, v1-leftovers, v1-limit-err, v1-limit-diff, v1-limit-each, v1-limit-bonf',
                fit_model=doc['config'].get('fit_model'), pd_form=doc['config'].get('pd_form'), seed=SEED,
                job_files=[os.path.basename(f) for f in files], missing_indices=missing[:50],
                point='tuned values',
                templates='fluctuated: Gaussian of the fit extra variance (MC sum w^2 + continuum shape) per bin, '
                          'then Poisson (toy-fluct, 2026-12-14)',
                priors='measurements drawn around the tuned values, a parameter on a hard prior bound (nu_nonres at 1) from '
                       'the inside of the bound (nu-bound), a log-normal prior (r_bg) in ln x (lognormal-tilt, '
                       '2026-12-16)' if randomize_priors
                else 'measurements fixed at the tuned values, bound priors centred from the inside (--no-prior-draw)', **verdict)
    if plots:
        os.makedirs(plot_dir, exist_ok=True)
        _atomic(paths['pdf'], lambda t: plot(tab, pulls, dev, t, f'BBbar tuning toys {tag}'))

    def _dump(t):
        with open(t, 'w') as f:
            json.dump(meta, f, indent=1)
    _atomic(paths['json'], _dump)
    with pd.option_context('display.width', 200, 'display.float_format', '{:.3g}'.format):
        print(pulls.to_string(index=False))
        print(dev.to_string(index=False))
        if sry is not None:
            print('SR comb + hadB yield pulls (v1-limit-rule):')
            print(sry.to_string(index=False))
    print(f"V1 pulls: {'PASSED' if verdict['v1_pulls_passed'] else 'FAILED ' + str(verdict['v1_failed'])}; "
          f"V2 deviance: {'PASSED' if verdict['v2_deviance_passed'] else 'FAILED ' + str(verdict['v2_failed'])}; "
          f"{verdict['n_valid']} of {verdict['n_toys']} toys valid" + (f'; missing toys {missing[:10]}' if missing else ''))
    v1 = verdict['v1_passed']
    if len(pulls):
        with pd.option_context('display.width', 200, 'display.float_format', '{:.3g}'.format):
            print('pulls in the toys with one at-limit parameter (limit_parameter) fitted at its limit (v1-leftovers, v1-limit-each):')
            print(pulls.loc[~lim, ['parameter', 'mean', 'limit_parameter', 'n_at_limit', 'mean_at_limit', 'mean_at_limit_err',
                                   'mean_other', 'mean_other_err', 'diff_sigma', 'diff_needed', 'via_limit', 'accepted',
                                   'passed']].to_string(index=False))
    print('V1 (v1-limit-rule, v1-leftovers; reported only: at/near a limit ' + ', '.join(verdict['v1_limit_reported'])
          + '; biased only through a parameter at a limit: '
          + (', '.join(f'{n} (via {q})' for n, q in verdict['v1_via_limit_parameter'].items()) or 'none')
          + '; accepted ' + (', '.join(verdict['v1_accepted']) or 'none') + '): '
          + ('not evaluated (no --nps)' if v1 is None else 'PASSED' if v1 else
             'FAILED ' + str(verdict['v1_judged_failed'] + verdict['v1_sr_failed'])))
    print(f'wrote {base}_pulls.csv, _deviance.csv' + (', _sr_yield.csv' if sry is not None else '') + ', .json')
    return pulls, dev, verdict


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tuning', required=True, help='nominal tuning JSON')
    ap.add_argument('--first', type=int, default=0, help='first toy index of this job')
    ap.add_argument('--n', type=int, default=25, help='toys in this job')
    ap.add_argument('--merge', action='store_true', help='merge the job files and evaluate V1 / V2 (no loading)')
    ap.add_argument('--nps', default=None, help='with --merge: the 5b NP JSON of this tuning, for the V1 rule of '
                                                'parameters at a limit (SR yield pulls; v1-limit-rule)')
    ap.add_argument('--no-prior-draw', action='store_true', help='keep the prior measurements at the tuned values')
    ap.add_argument('--samples-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples')
    ap.add_argument('--wc-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples/MC16rd/4S_{run}_deimos_1')
    ap.add_argument('--tag', default=None, help='default: the tuning tag (+ _nopriordraw with --no-prior-draw)')
    args = ap.parse_args(argv)
    tag = args.tag or default_tag(args.tuning, not args.no_prior_draw)
    if args.merge:
        merge(args.tuning, tag, randomize_priors=not args.no_prior_draw, nps=args.nps)
        return
    samples, model_table = load_samples(args.tuning, args.samples_dir, args.wc_dir)
    run_job(samples, args.tuning, args.first, args.n, tag=tag, model_table=model_table,
            randomize_priors=not args.no_prior_draw)


if __name__ == '__main__':
    main()
