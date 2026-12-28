"""Pair truth of the comb + hadB background in CC-comb and WC-comb (b6-pairs, user 2026-12-20; method:
scripts/tools/bbbar_pairs.py; docs/details/PART_B_PLAN.md, section 13).

Why: V4 fails (CC-comb and WC-comb want N1 and r_SL 4-5 sigma apart) and a free fake-D window / sideband factor per
region does not close it (v4-fdwin-run). This MC-only script asks which physics sets CC relative to WC: it splits
comb + hadB by B pair (B0 unmixed / mixed / flavour unknown, B+B-, hadB), by the vertex of the D (lower / upper) and
by the origin of the lepton (primary, tau, cascade from D0, D+, D_s, Lambda_c, other), in p*_l x p*_D, at the
model's nominal point and at the given tunings, and gives first-order fingerprints of the hypotheses (mixing,
cascade rate per charm species, upper-vertex rate, B+B- rate, tau, primary) with the delta each would need to close
the V4 gap.

Run by the analyst from the repository top directory (MC of the control regions only, no data; Belle II rule: MC is
not passed to agents):

    python3 scripts/14_BBbkg_pair_truth.py

Defaults: the joint tilt-nominal tuning (settings: regions, channels, runs, cut) and the two single-region tunings,
BBbkg_weights/bbbar_tuning_kinematic-3d_{CC+WC,CC,WC}_run1+run2_nominal_fdtilt.json, and the V4 table of that pair.

Outputs (commit these; aggregated MC histograms only):
  BBbkg_weights/bbbar_pairs_<tag>.csv               histograms: weights, region, channel, interval, component, pair,
                                                    d_vertex, l_origin, p*_l bin, p*_D bin, sumw, sumw2
  BBbkg_weights/bbbar_pairs_<tag>_fingerprints.csv  dY/Y per hypothesis, weight set, region, channel, p*_l bin
  BBbkg_weights/bbbar_pairs_<tag>_verdict.csv       d_CC, d_WC, difference, V4 gap, delta needed
  BBbkg_weights/bbbar_pairs_<tag>_shares.csv        shares of the plotted groups
  BBbkg_weights/bbbar_pairs_<tag>.json              settings
  Notebooks/Plotting/plots/bbbar_tuning/bbbar_pairs_<tag>.pdf  (US Letter)
Re-derive the derived tables and the PDF in seconds: python3 scripts/14_BBbkg_pair_truth.py --from-csv <table.csv>

Needs: uproot, numpy, pandas, lightgbm, matplotlib.
"""
import argparse
import datetime
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'tools'))
import bbbar_io as bio            # noqa: E402
import bbbar_model as bm          # noqa: E402
import bbbar_pairs as bp          # noqa: E402

OUT_DIR = os.path.join(ROOT, 'BBbkg_weights')
PLOT_DIR = os.path.join(ROOT, 'Notebooks', 'Plotting', 'plots', 'bbbar_tuning')
TUN = os.path.join(OUT_DIR, 'bbbar_tuning_kinematic-3d_{}_run1+run2_nominal_fdtilt.json')
DEFAULT_TUNINGS = ['joint=' + TUN.format('CC+WC'), 'CC=' + TUN.format('CC'), 'WC=' + TUN.format('WC')]
DEFAULT_V4 = os.path.join(OUT_DIR, 'bbbar_v4_kinematic-3d_xpred_run1+run2_nominal_fdtilt.csv')


def parse_tunings(items):
    out = {}
    for it in items:
        if '=' not in it:
            raise SystemExit(f'--tunings: expected name=path, got {it!r}')
        name, path = it.split('=', 1)
        if name == 'nominal':
            raise SystemExit("--tunings: 'nominal' is reserved for the model's start point")
        out[name] = json.load(open(path))
    return out


def check_tunings(docs, util):
    """Every tuning at the current control-region cut, with the same runs, and not an fdwin tuning (its window
    factor acts on fake D only, but keep the study's inputs plain). Returns the settings of the first."""
    sets = {n: bio.tuning_settings(d) for n, d in docs.items()}
    for n, s in sets.items():
        bio.check_comb_cut(s, util)
        if s['fakeD_win']:
            raise SystemExit(f'--tunings {n}: an fdwin tuning; use the plain tilt-nominal tunings')
    runs = {tuple(sorted(s['runs'])) for s in sets.values()}
    if len(runs) > 1:
        raise SystemExit(f'--tunings: the tunings use different runs {sorted(runs)}')
    return next(iter(sets.values()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tunings', nargs='+', default=DEFAULT_TUNINGS, metavar='NAME=JSON',
                    help='weight sets besides the nominal model point (default: joint, CC and WC tilt-nominal)')
    ap.add_argument('--v4', default=DEFAULT_V4, help='V4 table whose gap the verdict compares with ("" for none)')
    ap.add_argument('--channels', nargs='+', default=None, help='default: the first tuning\'s channels')
    ap.add_argument('--settings', default=None, help=f'settings JSON of the control-region cut (default {bio.SETTINGS_JSON})')
    ap.add_argument('--samples-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples')
    ap.add_argument('--wc-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples/MC16rd/4S_{run}_deimos_1')
    ap.add_argument('--tag', default='kinematic-3d_run1+run2_nominal_fdtilt')
    ap.add_argument('--out-dir', default=OUT_DIR)
    ap.add_argument('--plot-dir', default=PLOT_DIR)
    ap.add_argument('--no-plots', action='store_true')
    ap.add_argument('--from-csv', default=None, metavar='TABLE.csv', help='re-derive from a histogram table')
    args = ap.parse_args(argv)
    v4 = args.v4 if args.v4 and os.path.exists(args.v4) else None
    if args.from_csv:
        t = pd.read_csv(args.from_csv)
        tag = os.path.basename(args.from_csv)[len('bbbar_pairs_'):-len('.csv')]
        meta = json.load(open(args.from_csv[:-4] + '.json')) if os.path.exists(args.from_csv[:-4] + '.json') else {}
        return bp.write_outputs(t, tag, args.out_dir, args.plot_dir, meta, v4_csv=v4, plots=not args.no_plots)
    if args.settings:
        bio.SETTINGS_JSON = os.path.abspath(args.settings)
    import uproot
    import utilities as util
    docs = parse_tunings(args.tunings)
    ts = check_tunings(docs, util)
    channels = args.channels or ts['channels']
    model = bm.ModelTable()
    tables = []
    for ch in channels:
        for region in bio.CR_REGIONS:
            print(f'pair truth: {region} {ch}, runs {ts["runs"]}')
            samples, _, _ = bio.samples_of(region, ch, ts['runs'], args.samples_dir, args.wc_dir, util, uproot, model,
                                           data_binning=False, with_data=False, slim_columns=False, open_sample=False)
            keep = set(bio.tuning_columns()) | set(bp.TRUTH_COLUMNS) | {'D_b_flavor', 'ell_b_flavor'}
            samples = {c: samples[c][[k for k in samples[c].columns if k in keep]]
                       for c in bp.COMPONENTS if c in samples and samples[c] is not None}
            tables.append(bp.pair_table(samples, docs, region, ch, bio.BASE_COL, model=model))
            del samples
    t = pd.concat(tables, ignore_index=True)
    meta = dict(script='14_BBbkg_pair_truth.py', date=datetime.date.today().isoformat(), runs=ts['runs'],
                channels=channels, tunings={n: p.split('=', 1)[1] for n, p in zip(docs, args.tunings)}, v4=v4,
                comb_cut=bio.comb_cut(util))
    return bp.write_outputs(t, args.tag, args.out_dir, args.plot_dir, meta, v4_csv=v4, plots=not args.no_plots)


if __name__ == '__main__':
    main()
