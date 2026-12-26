"""Skeleton step 3 (wctight-check, 2026-12-12): the frozen BBbar tuning applied to WC-tight (wrong-charge candidates
after lgb_tight -> BCS), the comb-rich region next to the SR in the BDT (step B9; docs/PART_B_PLAN.md, section 11).

The pass / fail rule (V5, v5-rule, user 2026-12-26) is in scripts/tools/bbbar_v5.py: fake-D yield and p*_D slope from the
WC-tight D_M sidebands, the window a pure prediction; window yield within 2 sigma_tot per channel; MissM2 and p_D_l shapes
with p >= 0.01. The data are opened in stages, and only as decided by the user (the SR is never unblinded):

    --open none        (default) no WC-tight data are read: MC before / after the tuning, sigma_tot and the limits
    --open sidebands   the D_M sideband data: the fake-D fit (window candidates are dropped right after loading)
    --open window      the window as well: the verdict. Refused without the sidebands stage of the same tuning.

Run by the analyst (Belle II rule: data and MC are not passed to agents):

    python3 scripts/8_BBbkg_wc_tight_check.py --tuning BBbkg_weights/bbbar_tuning_<tag>_mx.json

--alternative (default: the _bins tuning of the same run) gives the p*_D form uncertainty, --v4 (default: the V4 JSON of the
same tag, _CC+WC_ -> _xpred_) the u of the transfer term. Channels and runs come from the tuning. Weights of the
component pages: bbbar_model.tuned_weights(region='WC-tight') (every BB event weighted), the fake D scaled with its
WC-tight fit (stage none: with the WC-comb values of the tuning).

Outputs (<tag> gets _sidebands or _window in these stages): BBbkg_weights/bbbar_wctight_<tag>_yields.csv (per channel,
interval, component: MC before and after; data of the opened intervals), bbbar_wctight_<tag>.json (meta, binning),
bbbar_wctight_<tag>_v5.json (limits, fake-D fit, verdict), _v5.csv (one row per test), _v5_bins.csv (shape tests per bin);
Notebooks/Plotting/plots/bbbar_wctight/bbbar_wctight_<tag>.pdf and _v5.pdf (US Letter).

Needs: uproot, numpy, pandas, scipy, iminuit, lightgbm, matplotlib.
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
import bbbar_v4 as bv4            # noqa: E402
import bbbar_v5 as bv5            # noqa: E402

OUT_DIR = os.path.join(ROOT, 'BBbkg_weights')
PLOT_DIR = os.path.join(ROOT, 'Notebooks', 'Plotting', 'plots', 'bbbar_wctight')
REGION = bv5.REGION
OPEN = {'none': 'blind', 'sidebands': 'sidebands', 'window': 'window'}      # --open -> stage of bbbar_v5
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


def weigh(samples, tuning, ch, model_table, fakeD=None):
    """{component: DataFrame} with columns w_before (base) and w_after (base x tuned weight), in place. fakeD
    {norm_fakeD_WC-tight_<ch>, tilt_fakeD_WC-tight_<ch>}: scale the BB fake D with them (default: not scaled)."""
    bm.tuned_weights(samples, tuning, REGION, ch, model=model_table, column='BB_weight')
    for comp, df in samples.items():
        if df is None or not len(df):
            continue
        df['w_before'] = df[bio.BASE_COL].to_numpy(float)
        w = df['w_before'].to_numpy() * df['BB_weight'].to_numpy(float)
        if fakeD:
            for rows, _, group in bm.cr_sides(comp, df):
                if group == 'fakeD':
                    norm, tilt = (fakeD[f'{k}_{REGION}_{ch}'] for k in ('norm_fakeD', 'tilt_fakeD'))
                    w[rows] *= norm * (1.0 + tilt * bm.tilt_x(df[rows]))
        df['w_after'] = w
    return samples


def tables(samples, data, ch, opened=('win', 'sb')):
    """Yields per interval and component, and the projection histograms {(interval, column): {...}}; data only in the
    opened D_M intervals."""
    rows, hists = [], {}
    for kind, cut in bio.D_INTERVALS:
        d = None if data is None or kind not in opened else data.query(cut)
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


def run(samples, tuning, tag, data=None, out_dir=OUT_DIR, plot_dir=PLOT_DIR, model_table=None, plots=True, fakeD=None,
        opened=('win', 'sb')):
    """The component tables and pages. samples {channel: {component: DataFrame}} (classified, BASE_COL); data {channel:
    DataFrame} or None (blind), shown in the opened D_M intervals; fakeD: see weigh.
    Returns (yields DataFrame, {(channel, interval, column): histograms})."""
    model_table = model_table or bm.ModelTable()
    doc = json.load(open(tuning)) if isinstance(tuning, str) else tuning
    blind = data is None
    rows, pages, allh = [], [], {}
    for ch, s in samples.items():
        weigh(s, doc, ch, model_table, fakeD=fakeD)
        r, h = tables(s, None if blind else data.get(ch), ch, opened=opened)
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
                fakeD=fakeD, opened=[] if blind else list(opened),
                note='component pages; the pass / fail check is in the _v5 files (v5-rule)')
    with open(base + '.json', 'w') as f:
        json.dump(meta, f, indent=1)
    print(f'wrote {base}_yields.csv and .json ({"blind: MC only" if blind else "data of " + " and ".join(opened)})')
    if plots:
        os.makedirs(plot_dir, exist_ok=True)
        pdf = os.path.join(plot_dir, f'bbbar_wctight_{tag}.pdf')
        plot(pages, pdf, f'BBbar tuning {tag} on WC-tight ({meta["date"]}; '
                         f'{"blind, MC only" if blind else "data: " + " and ".join(opened)})')
        print(f'wrote {pdf}')
    with pd.option_context('display.width', 200, 'display.float_format', '{:.4g}'.format):
        t = yields.groupby(['channel', 'interval', 'group'])[['before', 'after']].sum()
        t['after/before'] = t['after'] / t['before']
        print(t.to_string())
    return yields, allh


def default_paths(tuning):
    """(alternative, V4 JSON) next to a nominal tuning bbbar_tuning_<tag>_mx.json."""
    folder, base = os.path.split(tuning)
    if not (base.startswith('bbbar_tuning_') and base.endswith('_mx.json') and '_CC+WC_' in base):
        return None, None
    tag = base[len('bbbar_tuning_'):-len('_mx.json')]
    return (os.path.join(folder, f'bbbar_tuning_{tag}_bins.json'),
            os.path.join(folder, f'bbbar_v4_{tag.replace("_CC+WC_", "_xpred_")}.json'))


def check_order(stage, tag, tuning, out_dir):
    """The window is opened only after the sidebands stage of the same tuning with a valid fake-D fit."""
    if stage != 'window':
        return
    path = os.path.join(out_dir, f'bbbar_wctight_{tag}_sidebands_v5.json')
    doc = json.load(open(path)) if os.path.exists(path) else None
    if doc is None or doc['meta'].get('tuning') != os.path.basename(tuning) or \
            not all(f['valid'] for f in doc['fakeD_fit'].values()):
        raise SystemExit(f'--open window: run --open sidebands with this tuning first and check its fake-D fit ({path} '
                         'is missing, belongs to another tuning or has no valid fit)')


def check(samples, data, docs, priors, u, tag, stage, model_table, out_dir=OUT_DIR, plot_dir=PLOT_DIR, plots=True, meta=None):
    """The V5 check and the component pages. samples {channel: {region: {component: DataFrame}}} with WC-tight and
    WC-comb (for D); data {channel: DataFrame} of the opened candidates or None. Returns the V5 document."""
    chs = list(samples)
    D = bv4.distance(bv4.sample_distances(samples, bv5.NEAREST, REGION), bv5.NEAREST, REGION, 'all',
                     'all' if len(chs) > 1 else chs[0])
    table, bins, info = bv5.evaluate(samples, data, docs, priors, bm.ModelWeights(model_table), u, D, stage=stage)
    bv5.print_result(table, info)
    out = tag if stage == 'blind' else f'{tag}_{stage}'
    doc = bv5.write(table, bins, info, out, out_dir, plot_dir, meta=meta, plots=plots)
    run({ch: s[REGION] for ch, s in samples.items()}, docs['nominal'], out, data=data, out_dir=out_dir, plot_dir=plot_dir,
        model_table=model_table, plots=plots, fakeD=info['fakeD_fit']['nominal']['values'],
        opened={'blind': (), 'sidebands': ('sb',), 'window': ('win', 'sb')}[stage])
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tuning', required=True, help='nominal tuning JSON (frozen model)')
    ap.add_argument('--alternative', default=None, help='the other p*_D form of the same run (default: ..._bins.json)')
    ap.add_argument('--v4', default=None, help='V4 verdict JSON of script 13 for u (default: the one of the same tag)')
    ap.add_argument('--priors', default=bio.PRIORS_JSON, help='continuum priors of 5a_continuum_priors.py')
    ap.add_argument('--samples-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples')
    ap.add_argument('--wc-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples/MC16rd/4S_{run}_deimos_1')
    ap.add_argument('--tag', default=None, help='default: the tuning tag')
    ap.add_argument('--open', choices=list(OPEN), default='none',
                    help='WC-tight data to read (B9 only, as decided by the user; default none: MC only)')
    args = ap.parse_args(argv)
    import uproot
    import utilities as util
    ts = bio.tuning_settings(args.tuning)
    bio.check_comb_cut(ts, util)
    alternative, v4 = default_paths(args.tuning)
    alternative, v4 = args.alternative or alternative, args.v4 or v4
    for name, path in (('--alternative', alternative), ('--v4', v4)):
        if path is None or not os.path.exists(path):
            raise SystemExit(f'{name}: {path} not found')
    docs = {'nominal': json.load(open(args.tuning)), 'alternative': json.load(open(alternative))}
    bv5.check_docs(docs['nominal'], docs['alternative'])
    u, u_err = bv5.read_u(v4)
    base = os.path.basename(args.tuning)
    tag = args.tag or (base[len('bbbar_tuning_'):-len('.json')] if base.startswith('bbbar_tuning_') else
                       os.path.splitext(base)[0])
    stage = OPEN[args.open]
    check_order(stage, tag, args.tuning, OUT_DIR)
    if stage != 'blind':
        print(f'*** --open {args.open}: WC-tight DATA will be read (B9). Stop now (Ctrl-C) unless this was decided. ***')
    priors = bio.read_continuum_priors(args.priors, util, ts['channels'], regions=(REGION,))
    model_table = bm.ModelTable()
    samples, data = {}, (None if stage == 'blind' else {})
    for ch in ts['channels']:
        samples[ch] = {}
        for region in (REGION, bv5.NEAREST):
            with_data = stage != 'blind' and region == REGION
            print(f'channel {ch}: loading {region} ({"+".join(ts["runs"])})' + (' with data' if with_data else ''))
            samples[ch][region], _, d = bio.samples_of(region, ch, ts['runs'], args.samples_dir, args.wc_dir, util, uproot,
                                                       model_table, data_binning=False, with_data=with_data,
                                                       slim_columns=True, open_sample=False)
            if with_data:
                data[ch] = d.query(bio.D_SIDEBANDS) if stage == 'sidebands' else d
    bio.check_other_tdtl(samples)
    return check(samples, data, docs, priors, u, tag, stage, model_table,
                 meta=dict(tuning=base, alternative=os.path.basename(alternative), v4=os.path.basename(v4), u_err=u_err))


if __name__ == '__main__':
    main()
