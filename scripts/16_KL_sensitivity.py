"""Part C, step C1: does a wrong number of K_L in the MC matter for R(D+) and R(D*)? MC only, no data. Method: scripts/tools/kl_sensitivity.py
and docs/PART_C_KL.md, section 3.

Run by the analyst after script 7 (it needs the template files of script 7, .npz included):

    python3 scripts/16_KL_sensitivity.py --templates BBbkg_weights/bbbar_sr_templates_<tag>

Every MC event gets the weight (1 + eps)^nMC_K_L with eps = +-10, +-20, +-30, +45 %. The weighted MC is fitted as pseudo-data with the unweighted
model of script 15, and the script prints how far R(D+) and R(D*) move, with and without a new BBbar tuning, with other
normalizations of the weight, and which component causes the shift.

The first run reads the ntuples, as scripts 7 and 5 do (the SR MC and the control-region MC, one after the other), and keeps what it needs in
BBbkg_weights/kl_sr_<tag>.npz and kl_cr_<tag>.npz (do not commit). Estimates: 0.5-1 hour and 5-8 GB of memory (a batch job needs 3 slots of
4 GB). Later runs start from these two files: about 10 minutes, below 1 GB.
--refill sr, --refill cr or --refill sr cr: read the ntuples again. After a rerun of script 7 with the same tuning only 'sr' is needed, after
a new tuning both. The script stops when the files do not belong together and says what to refill.

Outputs: BBbkg_weights/kl_sensitivity_<tag>.json (settings, main result), _shifts.csv (all variants), _nkl.csv (number of K_L per component and
region), _tuning.csv (shifts of the tuned parameters), and the report Notebooks/Plotting/plots/rd_fit/kl_sensitivity_<tag>.pdf.

Needs: uproot, lightgbm, sysvar (ntuples only), numpy, pandas, pyhf, iminuit, matplotlib.
"""
import argparse
import datetime
import gc
import glob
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
import bbbar_templates as btp              # noqa: E402
import kl_sensitivity as ks                # noqa: E402
import kl_sensitivity_plots as kp          # noqa: E402
import rd_fit as rf                        # noqa: E402

OUT_DIR = os.path.join(ROOT, 'BBbkg_weights')
PLOT_DIR = os.path.join(ROOT, 'Notebooks', 'Plotting', 'plots', 'rd_fit')
MAIN = dict(norm='Dlnu', tuning='refit', fakeD='mc')
VARIANTS = (MAIN, dict(MAIN, tuning='fixed'), dict(MAIN, tuning='refit_free'), dict(MAIN, fakeD='sidebands'), dict(MAIN, tuning='fixed', fakeD='sidebands'),
            dict(MAIN, norm='own', tuning='fixed'), dict(MAIN, norm='raw'))


def load(region, ch, ts, args, model_table):
    """{component: DataFrame} of the MC of a region, classified."""
    import uproot
    import utilities as util
    print(f'channel {ch}: loading the {region} MC ({"+".join(ts["runs"])})', flush=True)
    return bio.samples_of(region, ch, ts['runs'], args.samples_dir, args.wc_dir, util, uproot, model_table, data_binning=False,
                          open_sample=False)[0]


def check_branch(todo, ts, args, util):
    """Stops before the long loading when a tree has no nMC_K_L (first file of every folder)."""
    import uproot
    trees = {}
    for run in ts['runs']:
        raw = sorted(glob.glob(os.path.join(args.wc_dir.format(run=run), '*.root')))[:1]
        for ch in ts['channels']:
            bdt = [os.path.join(args.samples_dir, f'4S_{run}_deimos_BDT_{ch}_3.root')]
            where = {'SR': (bdt, f'MC_{ch}_loose'), 'WC-comb': (raw, f'B0_wc_{ch}'),
                     'CC-comb': (raw, f'B0_{ch}') if bio.custom_comb_cut(util) else (bdt, f'MC_{ch}_comb')}
            for r in (['SR'] if 'sr' in todo else []) + (list(ts['regions']) if 'cr' in todo else []):
                trees.update({(f, where[r][1]): None for f in where[r][0]})
    bad = []
    for f, t in trees:
        with uproot.open(f) as x:
            if ks.KL not in x[t].keys():
                bad.append(f'{f}:{t}')
    if bad:
        raise SystemExit(f'no branch {ks.KL} in ' + ', '.join(bad))


def peak_memory_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def fill_sr_file(path, info, tuning, args):
    ts, model_table, out = bio.tuning_settings(tuning), bm.ModelTable(), {}
    for ch in ts['channels']:
        sr, veto = bio.split_dst_veto(load('SR', ch, ts, args, model_table))
        out.update(ks.fill_sr(sr, veto, ch, info, tuning, model_table))
        del sr, veto
        gc.collect()
    ks.write(path, out, dict(tuning=os.path.basename(tuning), tuning_hash=ks.tuning_hash(tuning), date=datetime.date.today().isoformat()))
    print(f'wrote {path} (do not commit)', flush=True)


def fill_cr_file(path, info, sr_path, tuning, args):
    dlnu = ks.class_yields(ks.read(sr_path)[0], info, ks.DL)
    ts, model_table, samples = bio.tuning_settings(tuning), bm.ModelTable(), {}
    for ch in ts['channels']:
        samples[ch] = {}
        for r in ts['regions']:
            samples[ch][r] = ks.slim(load(r, ch, ts, args, model_table))
            gc.collect()
    print('control regions: response of the BBbar tuning, then two full fits as a check', flush=True)
    out, meta = ks.cr_inputs(samples, tuning, bm.ModelWeights(model_table), dlnu)
    ks.write(path, out, dict(meta, tuning=os.path.basename(tuning), tuning_hash=ks.tuning_hash(tuning), date=datetime.date.today().isoformat()))
    print(f'wrote {path} (do not commit)', flush=True)


def run(arrays, info, qq_width, sr, cr, meta_cr, tag, out_dir=None, plot_dir=None, templates='?'):
    """Everything after the ntuples (tested on made-up samples)."""
    eps = ks.EPS
    rows, stages = [], {}
    for stage in rf.STAGES:
        s = stages[stage] = ks.Shifts(arrays, info, qq_width, stage, sr, cr, meta_cr)
        for v in VARIANTS:
            t0, new = time.time(), []
            for e in eps:
                new += s.shift(e, **v)
            rows += new
            bad = sorted({r['eps'] for r in new if not r['valid']})
            print(f'{stage}, {kp.label(tuple(v.values()))}: {len(eps)} fits in {time.time() - t0:.0f} s'
                  + (f'; WARNING: no minimum found at eps = {bad}, marked with "!"' if bad else ''), flush=True)
    tab = pd.DataFrame(rows)
    s = stages['joint']
    bb = sum(s.yields(c) - s.yields(c, what='n_qq') for c in s.comps if c != ks.QQ)
    k = np.arange(ks.KMAX + 1)
    mean = lambda e: ((1 + e) ** k * k) @ bb / ((1 + e) ** k @ bb)
    kl_change = {format(e, 'g'): float(mean(e) / mean(0) - 1) for e in eps}
    dl = s.yields(ks.DL)
    factor = {format(e, 'g'): float(((1 + e) ** k @ dl) / dl.sum()) for e in eps}
    nkl = ks.mean_kl(sr, info)
    size = dict(zip(meta_cr['fitted'], meta_cr['sigma']['refit']))
    moved = pd.DataFrame({'parameter': [n for n in meta_cr['fitted'] if n not in meta_cr['held']]})
    for e in (kp.HIGH, kp.LOW):
        d = s.tuned_shift(e, 'Dlnu', 'refit')
        moved[f'eps = {100 * e:+.0f} %'] = [d[n] / size[n] for n in moved.parameter]

    pd.set_option('display.width', 220)
    print('\nmean number of K_L per event: ' + ', '.join(f'{r.region} {r["mean"]:.2f}' for _, r in nkl[nkl.component == 'all'].iterrows()))
    print('mean weight of the D l nu events, taken out of all BB events: ' + ', '.join(f'{100 * e:+.0f} % {factor[format(e, "g")]:.3f}' for e in eps))
    print('shifts in % of the result (in brackets: divided by the expected total error):')
    for stage, par in kp.shown(tab):
        q = tab[(tab.stage == stage) & (tab.parameter == par)]
        name = {'mu_RD': 'R(D+)', 'mu_RDst': 'R(D*)'}[par]
        print(f'\n{name}, {"D* veto region alone" if stage == "veto" else "SR and D* veto region"}, expected error {100 * q.error.iloc[0]:.1f} %')
        t = q.assign(cell=[f'{100 * r["shift"]:+.1f} ({r["shift"] / r.error:+.2f})' + ('' if r.valid else '!') for _, r in q.iterrows()])
        t = t.pivot_table(index=['norm', 'tuning', 'fakeD'], columns='eps', values='cell', aggfunc='first', sort=False)
        t.columns = [f'{100 * e:+.0f} %' for e in t.columns]
        print(t.to_string())
        m = kp.rows_of(tab, stage, par, tuple(MAIN.values()))
        print('main, error of the shift from the MC statistics: ' + ', '.join(f'{100 * x:.1f}' for x in m.mc_error))
        fixed, own = (kp.rows_of(tab, stage, par, (n, 'fixed', 'mc'))['shift'].to_numpy() for n in ('Dlnu', 'own'))
        print('tuning fixed, part that comes from changed yields (Dlnu minus own): ' + ', '.join(f'{100 * x:+.1f}' for x in fixed - own))
        r = m.set_index('eps').loc[kp.HIGH]
        print(f'main, eps = {100 * kp.HIGH:+.0f} %, by component (first order, sum {100 * r["linear"]:+.1f}): ' + ', '.join(f'{c[5:]} {100 * r[c]:+.1f}' for c in tab if c.startswith('from ')))
    print('\nBBbar tuning, shifts of the parameters divided by their errors (main variant):')
    print(moved.round(2).to_string(index=False))
    for c in meta_cr['checks']:
        print(f'check of the linear response of the tuning (main variant), eps {100 * c["eps"]:+.0f} %: largest difference to a full fit '
              f'{max(abs(c["full"][n] - c["linear"][n]) / size[n] for n in c["full"]):.2f} of the error')

    base = os.path.join(out_dir or OUT_DIR, f'kl_sensitivity_{tag}')
    meta = dict(written_by='scripts/16_KL_sensitivity.py', date=datetime.date.today().isoformat(), data='MC only', templates=templates,
                weight='(1 + eps)^nMC_K_L', main=MAIN, kl_change=kl_change, dlnu_factor=factor, last_class=ks.KMAX)
    main_rows = tab[(tab[list(MAIN)] == pd.Series(MAIN)).all(axis=1)]
    with open(base + '.json', 'w') as f:
        json.dump(dict(meta=meta, tuning={k: meta_cr[k] for k in ('held', 'checks')},
                       main=main_rows[['stage', 'parameter', 'eps', 'shift', 'mc_error', 'error', 'valid']].to_dict('records')), f, indent=1)
    tab.to_csv(base + '_shifts.csv', index=False, float_format='%.5g')
    nkl.to_csv(base + '_nkl.csv', index=False, float_format='%.5g')
    moved.to_csv(base + '_tuning.csv', index=False, float_format='%.5g')
    pdf = os.path.join(plot_dir or PLOT_DIR, f'kl_sensitivity_{tag}.pdf')
    n = kp.write_report(pdf, tab, nkl, moved, sr, info, meta_cr, meta, tuple(MAIN.values()))
    print(f'\nwrote {base}.json, _shifts.csv, _nkl.csv, _tuning.csv and the report {pdf} ({n} pages)')
    return tab, nkl, moved


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--templates', required=True, help="script 7's template files, path without extension (or the .npz file)")
    ap.add_argument('--tuning', default=None, help='nominal tuning JSON (default: the one named in the template file)')
    ap.add_argument('--priors', default=bio.PRIORS_JSON, help='continuum priors of 5a')
    ap.add_argument('--refill', nargs='+', default=[], choices=('sr', 'cr'), help='read these ntuples again')
    ap.add_argument('--samples-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples')
    ap.add_argument('--wc-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples/MC16rd/4S_{run}_deimos_1')
    args = ap.parse_args(argv)
    base = args.templates[:-len('.npz')] if args.templates.endswith('.npz') else args.templates
    if not os.path.exists(base + '.npz'):
        raise SystemExit(f'{base}.npz not found: run script 7 first')
    arrays, info, qq_width = rf.read_inputs(base, args.priors)
    named = info['meta']['inputs']['tuning']
    tuning = args.tuning or (named if os.path.exists(named) else os.path.join(OUT_DIR, os.path.basename(named)))
    name = os.path.basename(base)
    tag = name[len('bbbar_sr_templates_'):] if name.startswith('bbbar_sr_templates_') else name
    files = {k: os.path.join(OUT_DIR, f'kl_{k}_{tag}.npz') for k in ('sr', 'cr')}
    todo = [k for k in files if k in args.refill or not os.path.exists(files[k])]
    if todo:
        import utilities as util
        bio.check_comb_cut(bio.tuning_settings(tuning), util)                 # also the lepton ID tables
        check_branch(todo, bio.tuning_settings(tuning), args, util)
    if 'sr' in todo:
        fill_sr_file(files['sr'], info, tuning, args)
    if 'cr' in todo:
        fill_cr_file(files['cr'], info, files['sr'], tuning, args)
    (sr, meta_sr), (cr, meta_cr) = (ks.read(files[k]) for k in ('sr', 'cr'))
    old = [k for k, m in (('sr', meta_sr), ('cr', meta_cr)) if m['tuning_hash'] != ks.tuning_hash(tuning)]
    if old:
        raise SystemExit(f'{", ".join(files[k] for k in old)}: made with another tuning than the present content of {os.path.basename(tuning)}. '
                         f'Run again with --refill {" ".join(old)}')
    run(arrays, info, qq_width, sr, cr, meta_cr, tag, templates=name)
    print(f'peak memory {peak_memory_gb():.1f} GB')


if __name__ == '__main__':
    main()
