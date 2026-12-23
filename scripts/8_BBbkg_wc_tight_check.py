"""Skeleton step 3 (wctight-check, 2026-12-12): the frozen BBbar tuning applied to WC-tight (wrong-charge candidates
after lgb_tight -> BCS), the comb-rich region next to the SR in the BDT (step B9; docs/PART_B_PLAN.md, section 11).

BLIND by default: WC-tight data are not read (they may be unblinded once, at B9, with pass criteria fixed before;
the SR is never unblinded). Without --unblind the script shows MC only: per channel and D_M interval the MC before
and after the tuning, by component, and the after / before ratio. With --unblind (B9 only, after the user's
decision) it adds the data, data / MC and a chi2 per projection; no pass/fail is applied (criteria: validation
ladder, deferred, SKELETON).

Run by the analyst (Belle II rule: data and MC are not passed to agents):

    python3 scripts/8_BBbkg_wc_tight_check.py --tuning BBbkg_weights/bbbar_tuning_<tag>_mx.json

Channels and runs come from the tuning. Weights: bbbar_model.tuned_weights(region='WC-tight'): every BB event
weighted, the fitted normalizations stay 1 (the tuning has none for WC-tight). Outputs: BBbkg_weights/
bbbar_wctight_<tag>_yields.csv (per channel, interval, component: MC before and after; data only unblinded),
bbbar_wctight_<tag>.json (meta, blind flag, binning), Notebooks/Plotting/plots/bbbar_wctight/bbbar_wctight_<tag>.pdf
(US Letter, one page per channel and interval).

Needs: uproot, numpy, pandas, lightgbm, matplotlib.
"""
import argparse
import datetime
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'tools'))
import bbbar_io as bio            # noqa: E402
import bbbar_model as bm          # noqa: E402

OUT_DIR = os.path.join(ROOT, 'BBbkg_weights')
PLOT_DIR = os.path.join(ROOT, 'Notebooks', 'Plotting', 'plots', 'bbbar_wctight')
REGION = 'WC-tight'
# projections: (column, label, edges); values outside are put in the edge bins
PROJECTIONS = (('B0_recMissM2', 'MissM2 (GeV^2)', np.linspace(-4.0, 10.0, 29)),
               ('p_D_l', 'p_D_l (GeV)', np.linspace(0.4, 4.8, 23)),
               ('D_CMS_p', 'p*_D (GeV)', np.linspace(0.0, 3.0, 31)),
               ('ell_CMS_p', 'p*_l (GeV)', np.linspace(0.0, 3.0, 31)))
GROUPS = (('comb', ('bkg_combinatorial',)), ('hadB', ('bkg_hadronicB_secondaryL',)), ('fakeD', ('bkg_fakeD',)),
          ('continuum', ('bkg_continuum',)))          # the rest: 'other'


def group_of(comp):
    for g, comps in GROUPS:
        if comp in comps:
            return g
    return 'other'


def _fill(x, w, edges):
    x = np.clip(np.asarray(x, float), edges[0], np.nextafter(edges[-1], edges[0]))
    return np.histogram(x, bins=edges, weights=w)[0]


def weigh(samples, tuning, ch, model_table):
    """{component: DataFrame} with columns w_before (base) and w_after (base x tuned weight), in place."""
    bm.tuned_weights(samples, tuning, REGION, ch, model=model_table, column='BB_weight')
    for df in samples.values():
        if df is None or not len(df):
            continue
        df['w_before'] = df[bio.BASE_COL].to_numpy(float)
        df['w_after'] = df['w_before'] * df['BB_weight'].to_numpy(float)
    return samples


def tables(samples, data, ch):
    """Yields per interval and component, and the projection histograms {(interval, column): {...}}."""
    rows, hists = [], {}
    for kind, cut in bio.D_INTERVALS:
        d = None if data is None else data.query(cut)
        for col, _, edges in PROJECTIONS:
            h = dict(before=np.zeros(len(edges) - 1), after={g: np.zeros(len(edges) - 1) for g, _ in GROUPS},
                     data=None if d is None or col not in d else _fill(d[col], None, edges))
            h['after']['other'] = np.zeros(len(edges) - 1)
            hists[(kind, col)] = h
        for comp, df in samples.items():
            if df is None or not len(df):
                continue
            sub = df.query(cut)
            rows.append(dict(channel=ch, interval=kind, component=comp, group=group_of(comp), n_mc=len(sub),
                             before=float(sub['w_before'].sum()), after=float(sub['w_after'].sum())))
            for col, _, edges in PROJECTIONS:
                if col not in sub:
                    continue
                hists[(kind, col)]['before'] += _fill(sub[col], sub['w_before'], edges)
                hists[(kind, col)]['after'][group_of(comp)] += _fill(sub[col], sub['w_after'], edges)
        if d is not None:
            rows.append(dict(channel=ch, interval=kind, component='data', group='data', n_mc=0,
                             before=float(len(d)), after=float(len(d))))
    return rows, hists


def chi2(data, mc):
    m = mc > 0
    return float((((data - mc) ** 2)[m] / np.maximum(mc[m], 1e-9)).sum()), int(m.sum())


def plot(pages, path, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    colors = {'comb': 'C0', 'hadB': 'C1', 'fakeD': 'C2', 'continuum': 'C3', 'other': '0.6'}
    with PdfPages(path) as pdf:
        for (ch, kind), hists in pages:
            fig = plt.figure(figsize=(8.5, 11))
            fig.suptitle(f'{title}\nWC-tight, {ch}, D_M {kind}', fontsize=9)
            gs = fig.add_gridspec(4, 2, height_ratios=[3, 1, 3, 1], hspace=0.35, wspace=0.3,
                                  left=0.09, right=0.97, top=0.92, bottom=0.06)
            for i, (col, lab, edges) in enumerate(PROJECTIONS):
                r, c = 2 * (i // 2), i % 2
                ax, rx = fig.add_subplot(gs[r, c]), fig.add_subplot(gs[r + 1, c])
                h = hists[(kind, col)]
                bottom = np.zeros(len(edges) - 1)
                for g in list(dict(GROUPS)) + ['other']:
                    ax.stairs(bottom + h['after'][g], edges, baseline=bottom, fill=True, color=colors[g], alpha=0.6,
                              label=g)
                    bottom = bottom + h['after'][g]
                ax.stairs(h['before'], edges, color='k', ls='--', lw=0.8, label='MC before tuning')
                if h['data'] is not None:
                    cen = 0.5 * (edges[1:] + edges[:-1])
                    ax.errorbar(cen, h['data'], yerr=np.sqrt(h['data']), fmt='o', color='k', ms=2.5, label='data')
                    with np.errstate(divide='ignore', invalid='ignore'):
                        rx.errorbar(cen, h['data'] / bottom, yerr=np.sqrt(h['data']) / bottom, fmt='o', color='k',
                                    ms=2)
                    x2, n = chi2(h['data'], bottom)
                    ax.text(0.02, 0.95, f'chi2/n = {x2:.1f}/{n}', transform=ax.transAxes, fontsize=7, va='top')
                    rx.set_ylabel('data / MC', fontsize=7)
                else:
                    with np.errstate(divide='ignore', invalid='ignore'):
                        rx.stairs(bottom / h['before'], edges, color='C0')
                    rx.set_ylabel('after / before', fontsize=7)
                rx.axhline(1.0, color='0.7', lw=0.8)
                rx.set_ylim(0.5, 1.5)
                rx.set_xlabel(lab + ' (edge bins include overflow)', fontsize=7)
                ax.set_ylabel('candidates / bin', fontsize=7)
                ax.tick_params(labelsize=7)
                rx.tick_params(labelsize=7)
                if i == 0:
                    ax.legend(fontsize=6)
            pdf.savefig(fig)
            plt.close(fig)


def run(samples, tuning, tag, data=None, out_dir=OUT_DIR, plot_dir=PLOT_DIR, model_table=None, plots=True):
    """samples {channel: {component: DataFrame}} (classified, BASE_COL); data {channel: DataFrame} or None (blind).
    Returns (yields DataFrame, {(channel, interval, column): histograms})."""
    model_table = model_table or bm.ModelTable()
    doc = json.load(open(tuning)) if isinstance(tuning, str) else tuning
    blind = data is None
    rows, pages, allh = [], [], {}
    for ch, s in samples.items():
        weigh(s, doc, ch, model_table)
        r, h = tables(s, None if blind else data.get(ch), ch)
        rows += r
        for kind, _ in bio.D_INTERVALS:
            pages.append(((ch, kind), h))
        allh.update({(ch,) + k: v for k, v in h.items()})
    yields = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, f'bbbar_wctight_{tag}')
    yields.to_csv(base + '_yields.csv', index=False)
    meta = dict(written_by='scripts/8_BBbkg_wc_tight_check.py', date=datetime.date.today().isoformat(),
                tuning=tuning if isinstance(tuning, str) else '(dict)', blind=blind, region=REGION,
                channels=list(samples), pd_form=doc.get('config', {}).get('pd_form'),
                projections={c: e.tolist() for c, _, e in PROJECTIONS},
                note='no pass/fail applied (criteria deferred, SKELETON); normalizations 1 in WC-tight')
    with open(base + '.json', 'w') as f:
        json.dump(meta, f, indent=1)
    print(f'wrote {base}_yields.csv and .json ({"blind: MC only" if blind else "UNBLINDED: data included"})')
    if plots:
        os.makedirs(plot_dir, exist_ok=True)
        pdf = os.path.join(plot_dir, f'bbbar_wctight_{tag}.pdf')
        plot(pages, pdf, f'BBbar tuning {tag} on WC-tight ({meta["date"]}; '
                         f'{"blind, MC only" if blind else "unblinded"})')
        print(f'wrote {pdf}')
    with pd.option_context('display.width', 200, 'display.float_format', '{:.4g}'.format):
        t = yields.groupby(['channel', 'interval', 'group'])[['before', 'after']].sum()
        t['after/before'] = t['after'] / t['before']
        print(t.to_string())
    return yields, allh


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tuning', required=True, help='nominal tuning JSON (frozen model)')
    ap.add_argument('--samples-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples')
    ap.add_argument('--wc-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples/MC16rd/4S_{run}_deimos_1')
    ap.add_argument('--tag', default=None, help='default: the tuning tag')
    ap.add_argument('--unblind', action='store_true',
                    help='read WC-tight data (B9 only, after the decision to unblind it; default: blind, MC only)')
    args = ap.parse_args(argv)
    import uproot
    import utilities as util
    ts = bio.tuning_settings(args.tuning)
    bio.check_lepton_eff(ts, util)
    base = os.path.basename(args.tuning)
    tag = args.tag or (base[len('bbbar_tuning_'):-len('.json')] if base.startswith('bbbar_tuning_') else
                       os.path.splitext(base)[0])
    if args.unblind:
        print('*** --unblind: WC-tight DATA will be read (B9). Stop now (Ctrl-C) unless this was decided. ***')
    model_table = bm.ModelTable()
    samples, data = {}, ({} if args.unblind else None)
    for ch in ts['channels']:
        print(f'channel {ch}: loading WC-tight ({"+".join(ts["runs"])})')
        samples[ch], _, d = bio.samples_of(REGION, ch, ts['runs'], args.samples_dir, args.wc_dir, util, uproot,
                                           model_table, data_binning=False, with_data=args.unblind)
        if args.unblind:
            data[ch] = d
    run(samples, args.tuning, tag + ('' if not args.unblind else '_unblinded'), data=data, model_table=model_table)


if __name__ == '__main__':
    main()
