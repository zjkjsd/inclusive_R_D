"""Part C, step C2, first try on the present ntuples: how many K_L do the control-region data want, and is it the same number everywhere?
Method: scripts/tools/kl_fit.py and docs/details/PART_C_KL.md, section 4.

Run by the analyst after script 16 (it needs BBbkg_weights/kl_sensitivity_<tag>.json and kl_sr_<tag>.npz of that script):

    python3 scripts/17_KL_data_fit.py --tuning BBbkg_weights/bbbar_tuning_<tag>.json --variables missm2

Reads the MC and the data of the control regions of the tuning (CC-comb and WC-comb, D_M window and sidebands), the same candidates as script 5. No SR
data, no data of the D* veto region. The BBbar tuning gets one more parameter, eps: every MC event has the weight (1 + eps)^nMC_K_L.

--variables missm2 (default): the histograms are MissM2 x p_D_l, where an escaping K_L leaves its mark. --variables tuning: those of the BBbar
tuning (p*_D, p*_l, angle), the run of 2026-12-28; MissM2 is not in it, so it says little about K_L by itself.

The limits were fixed before the first run (docs/details/PART_C_KL.md, section 4):
  precise enough   the error of eps moves R(D+) and R(D*) by less than one third of their expected errors (slopes and errors of step C1)
  one K_L factor   (each split of the data) control regions, D_M intervals, leptons and origins each agree on one eps (p >= 0.01)

Time and memory (estimates, not measured): 1-2 hours, 5-8 GB (a batch job needs 3 slots of 4 GB).

Outputs (<tag> ends with _missm2 for these variables): BBbkg_weights/kl_fit_<tag>.json (settings, results), _parts.csv (eps per part of the data), _scan.csv (full fits at fixed eps) and the report
Notebooks/Plotting/plots/rd_fit/kl_fit_<tag>.pdf.

Needs: uproot, lightgbm, sysvar, numpy, scipy, pandas, iminuit, matplotlib.
"""
import argparse
import datetime
import gc
import json
import os
import resource
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'tools'))
import bbbar_io as bio                     # noqa: E402
import bbbar_model as bm                   # noqa: E402
import kl_fit as kf                        # noqa: E402
import kl_fit_plots as kp                  # noqa: E402
import kl_sensitivity as ks                # noqa: E402

OUT_DIR = os.path.join(ROOT, 'BBbkg_weights')
PLOT_DIR = os.path.join(ROOT, 'Notebooks', 'Plotting', 'plots', 'rd_fit')


def load(ts, args, model_table):
    """(MC samples, data) of the control regions, {channel: {region: ...}}."""
    import uproot
    import utilities as util
    samples, data = {}, {}
    for ch in ts['channels']:
        samples[ch], data[ch] = {}, {}
        for r in ts['regions']:
            if r not in bio.CR_REGIONS:
                raise SystemExit(f'{r} is not a control region of the tuning')
            print(f'channel {ch}: loading {r}, MC and data ({"+".join(ts["runs"])})', flush=True)
            s, _, data[ch][r] = bio.samples_of(r, ch, ts['runs'], args.samples_dir, args.wc_dir, util, uproot, model_table, data_binning=False,
                                               with_data=True, open_sample=False)
            samples[ch][r] = ks.slim(s)
            del s
            gc.collect()
    return samples, data


def dlnu_classes(path, tuning):
    """D l nu yield per K_L class in the SR selection (MC), from the file of script 16."""
    if not os.path.exists(path):
        raise SystemExit(f'{path} not found: run script 16 first')
    sr, meta = ks.read(path)
    if meta['tuning_hash'] != ks.tuning_hash(tuning):
        raise SystemExit(f'{path} was made with another tuning: run script 16 with --refill sr cr')
    keys = [k for k in sr if k.endswith(f'|{ks.DL}|n') and not k.startswith((ks.SB_ON_WIN, ks.LOWQ2))]
    return sum(sr[k].sum(axis=(1, 2)) for k in keys)


def run(samples, data, tuning, W, dlnu, c1, tag, out_dir=None, plot_dir=None, name='?', points=kf.SCAN, variables='tuning', other=None):
    """Everything after the ntuples (tested on made-up samples)."""
    t0 = time.time()
    fit = kf.KLFit(samples, kf.with_variables(tuning, variables, samples, data), W, dlnu)
    hist = bio.data_histograms(fit.obj, data)
    start, converged = dict(fit.p0), True
    if kf.VARIABLES[variables]:
        converged = fit.refit(hist)
        print(f'tuning parameters fitted to the new histograms after {time.time() - t0:.0f} s' + ('' if converged else '; WARNING: not converged'), flush=True)
    lim = kf.limits(c1)
    eps_max = min(r['eps_max'] for r in lim)
    pct = lambda x: 'outside the scan' if not np.isfinite(x) else f'{100 * x:+.1f} %'
    lines = ['Limits, fixed before the run: the error of eps that moves a result by one third of its expected error (step C1)']
    lines += [f'  {kp.RESULT.get((r["stage"], r["parameter"]), r["parameter"]):<26s} expected error {100 * r["error"]:4.1f} %, moves by {r["slope"]:+.2f} % per 1 % of eps: '
              f'error of eps below {100 * r["eps_max"]:.1f} %' for r in lim]
    expected = {n: fit.linear(None, n)['error'][0] for n in kf.NORMS}
    lines += ['', f'Variables: {kp.VARIABLES[variables]}', 'Expected error of eps (from the prediction, not from the value in data): ' + ', '.join(f'{kp.NAME[n]} {100 * e:.1f} %' for n, e in expected.items())]
    print('\n'.join(lines), flush=True)
    rows, tests, res = [], {}, {}
    for norm in kf.NORMS:
        for g in fit.groupings():
            r = res[norm, g] = fit.linear(hist, norm, g)
            rows += [dict(norm=norm, grouping=g, label=lab, value=v, error=e, chi2=r['chi2'], ndf=r['ndf'], p=r['p'])
                     for lab, v, e in zip(r['label'], r['value'], r['error'])]
            if g != 'all':
                tests[f'{norm}|{g}'] = r['p']
    parts = pd.DataFrame(rows)
    print(f'derivatives and linear fits done after {time.time() - t0:.0f} s; full fits at eps = ' + ', '.join(f'{100 * e:+.0f} %' for e in points), flush=True)
    scans, prof = [], {}
    for norm in kf.NORMS:
        s = fit.scan(hist, norm, points)
        scans.append(s)
        prof[norm] = kf.profile(s.eps_KL, s.chi2)
        print(f'{kp.NAME[norm]}: {len(s)} fits done after {time.time() - t0:.0f} s' + ('' if s.valid.all() else f'; WARNING: no convergence at eps = {list(s.eps_KL[~s.valid])}'), flush=True)
    scan = pd.concat(scans, ignore_index=True)

    out = ['', 'eps in data, all tuning parameters free:']
    for norm in kf.NORMS:
        r, (x, lo, hi, _) = res[norm, 'all'], prof[norm]
        out.append(f'  {kp.NAME[norm]:<26s} linear {100 * r["value"][0]:+.1f} +- {100 * r["error"][0]:.1f} %;  full fits {pct(x)} (- {100 * lo:.1f} + {100 * hi:.1f})')
    out += ['', 'One eps per part of the data (linear, main variant; p: they are all equal):']
    for g in list(fit.groupings())[1:]:
        r = res['Dlnu', g]
        out.append(f'  {kp.GROUP[g]:<24s}' + ', '.join(f'{lab} {100 * v:+.1f} +- {100 * e:.1f} %' for lab, v, e in zip(r['label'], r['value'], r['error'])) + f';  p = {r["p"]:.3g}')
    out += ['  shapes only: p = ' + ', '.join(f'{tests["own|" + g]:.3g} ({g})' for g in list(fit.groupings())[1:])]
    bins = sum(int(fit.obj.mask[t.name].sum()) for t in fit.obj.terms)
    chi0 = {n: float(s[s.eps_KL == 0].chi2.iloc[0]) for n, s in zip(kf.NORMS, scans)}
    out += ['', f'Fit without a K_L change: chi2 {chi0["Dlnu"]:.0f} for {bins} bins and {len(fit.free)} parameters; with eps free it falls by {chi0["Dlnu"] - prof["Dlnu"][3]:.1f}']
    if kf.VARIABLES[variables]:
        size = dict(zip(fit.free, fit.errors()))
        far = sorted(((k, (fit.p0[k] - start[k]) / size[k]) for k in fit.free), key=lambda kv: -abs(kv[1]))[:5]
        out += ['Tuning parameters that moved most against the tuning, in units of their error here: ' + ', '.join(f'{k} {v:+.1f}' for k, v in far)]
    if other:
        out += [f'For comparison, the fit in {kp.VARIABLES["tuning"]}: eps {100 * other["linear"]["Dlnu"]["value"]:+.1f} +- {100 * other["linear"]["Dlnu"]["error"]:.1f} % (same candidates)']
    corr = sorted(res['Dlnu', 'all']['corr'].items(), key=lambda kv: -abs(kv[1]))[:4]
    out += ['', 'Largest correlations of eps with the tuning: ' + ', '.join(f'{k} {v:+.2f}' for k, v in corr)]
    e, x = res['Dlnu', 'all']['error'][0], prof['Dlnu'][0]
    e_full = np.nanmax([e, *prof['Dlnu'][1:3]])
    differ = [g for g in list(fit.groupings())[1:] if tests[f'Dlnu|{g}'] < kf.P_MIN]
    verdict = dict(precise=bool(e_full <= eps_max), one_factor=not differ, differ=differ, valid=bool(scan.valid.all() and converged))
    out += ['', f'Precise enough: {"YES" if verdict["precise"] else "NO"} (error {100 * e_full:.1f} %, limit {100 * eps_max:.1f} %)',
            f'One K_L factor: {"YES, all parts agree" if not differ else "NO, different values " + ", ".join(kp.GROUP[g] for g in differ)} (limit p >= {kf.P_MIN})', '',
            'If nature had this eps' + ('' if not differ else ' (only for orientation: the parts do not agree on it)') + ', the fit with the present MC would shift by:']
    shift = {}
    for r in lim:
        key = r['stage'], r['parameter']
        shift['|'.join(key)] = s = kf.moved(c1, *key, x) if np.isfinite(x) else np.nan
        out.append(f'  {kp.RESULT.get(key, key[1]):<26s} {pct(s)} ({s / r["error"]:+.2f} of the expected error)' if np.isfinite(s) else f'  {key[1]}: eps outside the scan')
    out += ['', 'A number, not a proof: anything else that is wrong at high MissM2 in all regions (photons, clusters of the rest of the event) would look like K_L too.']
    print('\n'.join(out))

    base = os.path.join(out_dir or OUT_DIR, f'kl_fit_{tag}')
    meta = dict(written_by='scripts/17_KL_data_fit.py', date=datetime.date.today().isoformat(), tuning=name, tuning_hash=ks.tuning_hash(tuning),
                data='control regions ' + ', '.join(dict.fromkeys(t.region for t in fit.obj.terms)) + ' (no SR data)', variables=variables, p0=fit.p0, weight='(1 + eps)^nMC_K_L')
    clean = lambda v: None if isinstance(v, float) and not np.isfinite(v) else v
    doc = dict(meta=meta, limits=lim, eps_max=eps_max, expected_error=expected, verdict=verdict, shift={k: clean(v) for k, v in shift.items()},
               linear={n: dict(value=float(res[n, 'all']['value'][0]), error=float(res[n, 'all']['error'][0]), corr=res[n, 'all']['corr']) for n in kf.NORMS},
               profile={n: dict(zip(('eps', 'below', 'above', 'chi2'), map(clean, prof[n]))) for n in kf.NORMS}, p_equal=tests)
    with open(base + '.json', 'w') as f:
        json.dump(doc, f, indent=1)
    parts.to_csv(base + '_parts.csv', index=False, float_format='%.5g')
    scan.to_csv(base + '_scan.csv', index=False, float_format='%.7g')
    pdf = os.path.join(plot_dir or PLOT_DIR, f'kl_fit_{tag}.pdf')
    n = kp.write_report(pdf, '\n'.join(lines + out), meta, parts, scan, prof)
    print(f'\nwrote {base}.json, _parts.csv, _scan.csv and the report {pdf} ({n} pages); {time.time() - t0:.0f} s')
    return doc, parts, scan


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tuning', required=True, help='nominal tuning JSON of script 5')
    ap.add_argument('--samples-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples')
    ap.add_argument('--wc-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples/MC16rd/4S_{run}_deimos_1')
    ap.add_argument('--variables', default='missm2', choices=list(kf.VARIABLES), help='variables of the histograms')
    args = ap.parse_args(argv)
    tag = os.path.basename(args.tuning)[:-len('.json')].replace('bbbar_tuning_', '')
    with open(args.tuning) as f:
        tuning = json.load(f)
    c1_path = os.path.join(OUT_DIR, f'kl_sensitivity_{tag}.json')
    if not os.path.exists(c1_path):
        raise SystemExit(f'{c1_path} not found: run script 16 first')
    with open(c1_path) as f:
        c1 = json.load(f)
    dlnu = dlnu_classes(os.path.join(OUT_DIR, f'kl_sr_{tag}.npz'), tuning)
    import utilities as util
    ts, model_table = bio.tuning_settings(tuning), bm.ModelTable()
    bio.check_comb_cut(ts, util)
    samples, data = load(ts, args, model_table)
    other, first = None, os.path.join(OUT_DIR, f'kl_fit_{tag}.json')
    if args.variables != 'tuning' and os.path.exists(first):
        with open(first) as f:
            other = json.load(f)
        other = other if other['meta']['tuning_hash'] == ks.tuning_hash(tuning) else None
    run(samples, data, tuning, bm.ModelWeights(model_table), dlnu, c1, tag + ('' if args.variables == 'tuning' else f'_{args.variables}'),
        name=os.path.basename(args.tuning), variables=args.variables, other=other)
    print(f'peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2:.1f} GB')


if __name__ == '__main__':
    main()
