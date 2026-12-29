#!/usr/bin/env python3
"""Composition of the BBbar background (comb + hadB) at the current control-region cut.

Run by the analyst on the ntuples (KEKCC). Three steps:
  1. decay-mode tables of the 16 samples ({run1, run2} x {e, mu} x {CC-comb, WC-comb, WC-tight, SR}) with the
     selection of the tuning: bbbar_io.load_region, i.e. 'comb_cut' of scripts/tools/bbbar_settings.json for CC-comb
     and WC-comb, utilities.lgb_tight for WC-tight and SR, best candidate, current PID weights. MC only, no data is
     read. A table that exists already is kept (so a stopped run can go on), unless --overwrite.
  2. the pie charts and their shares (plot_bbbar_composition_pies).
  3. the composition distances D(X, Y) (bbbar_model.write_composition_tables).

The committed tables in csv_output (made at utilities.lgb_comb, used by the tests and by script 13) are not touched.
Everything goes to csv_output/composition_<label>/; the shares and the distances are also copied to
csv_output/bbbar_composition_{pie_shares,distances}_<label>.csv, which git does not ignore.

Run from the repository root:
    python3 scripts/tools/export_bbbar_composition.py
    python3 scripts/tools/export_bbbar_composition.py --plots-only     (steps 2 and 3 on finished tables)
"""
import argparse
import gc
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bbbar_io as bio                          # noqa: E402
import bbbar_model as bm                        # noqa: E402
import plot_bbbar_composition_pies as pies      # noqa: E402

CSV_DIR = os.path.join(bio.ROOT, 'csv_output')
SAMPLES = '/home/belle/zhangboy/inclusive_R_D/Samples'
RUNS, CHANNELS, REGIONS = ('run1', 'run2'), ('e', 'mu'), ('CC-comb', 'WC-comb', 'WC-tight', 'SR')


def table_path(out_dir, run, ch, region):
    return os.path.join(out_dir, f'bbbar_modes_{run}_{ch}_{region}.csv')


def check_same_cut(path, cut):
    """Stop if a table that is kept was made with another cut."""
    with open(path) as fh:
        if f'{cut} -> BCS' not in fh.read(20000):
            raise SystemExit(f'{path} was made with another cut than\n  {cut}\nUse --overwrite or another --label.')


def export_tables(out_dir, samples_dir, mc_dir, overwrite=False):
    import uproot
    import utilities as util
    for run in RUNS:
        for ch in CHANNELS:
            for region in REGIONS:
                path = table_path(out_dir, run, ch, region)
                cut = bio.normalize_cut(bio.region_cut(region, util))
                if os.path.exists(path) and not overwrite:
                    check_same_cut(path, cut)
                    print(f'keep {path}')
                    continue
                print(f'\n=== {run} {ch} {region}: {cut}', flush=True)
                df, _ = bio.load_region(region, run, ch, samples_dir, mc_dir, util, uproot, data=False,
                                        open_sample=False)
                samples = util.classify_mc_dict(df, ch, template=False)
                # written to a temporary folder first, so that a stopped run never leaves half a table behind
                with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
                    util.export_bbbar_decay_mode_tables(samples, tag=f'{run}_{ch}_{region}', out_dir=tmp,
                                                        selection=f'{cut} -> BCS + offline_cut',
                                                        weight_col=bio.PID_COL)
                    os.replace(table_path(tmp, run, ch, region), path)
                del df, samples
                gc.collect()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--label', default='b7', help='name of this cut in the output names (default b7)')
    ap.add_argument('--samples-dir', default=SAMPLES)
    ap.add_argument('--mc-dir', default=os.path.join(SAMPLES, 'MC16rd', '4S_{run}_deimos_1'),
                    help='raw MC ntuples; {run} is replaced by run1 or run2')
    ap.add_argument('--overwrite', action='store_true', help='export the tables again even if they exist')
    ap.add_argument('--plots-only', action='store_true', help='do not read the ntuples, use the finished tables')
    args = ap.parse_args()

    out_dir = os.path.join(CSV_DIR, f'composition_{args.label}')
    os.makedirs(out_dir, exist_ok=True)
    if not args.plots_only:
        export_tables(out_dir, args.samples_dir, args.mc_dir, args.overwrite)

    paths = [table_path(out_dir, run, ch, region) for run in RUNS for ch in CHANNELS for region in REGIONS]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise SystemExit('missing tables:\n  ' + '\n  '.join(missing))

    model = bm.ModelTable()
    shares = pies.shares(paths, model)
    shares_csv = os.path.join(out_dir, 'bbbar_composition_pie_shares.csv')
    shares.to_csv(shares_csv, index=False, float_format='%.6g')
    pies.REGION_NOTE.update({'CC-comb': 'correct charge, tuning region', 'WC-comb': 'wrong charge, tuning region'})
    pdf, pngs = pies.plot(shares, out_dir)

    _, dist, _ = bm.write_composition_tables(paths, out_dir, model)
    for name in ('pie_shares', 'distances'):
        shutil.copyfile(os.path.join(out_dir, f'bbbar_composition_{name}.csv'),
                        os.path.join(CSV_DIR, f'bbbar_composition_{name}_{args.label}.csv'))

    print('\nDistances D(X, Y), e + mu, both B decays (all: every class; no_model: after the full model)')
    d = dist[(dist['channel'] == 'all') & (dist['view'] == 'both') & dist['class_set'].isin(['all', 'no_model'])]
    print(d[['class_set', 'x', 'y', 'D']].to_string(index=False))
    print('\nwrote ' + '\n      '.join([pdf, *pngs] + [
        os.path.join(CSV_DIR, f'bbbar_composition_{n}_{args.label}.csv') for n in ('pie_shares', 'distances')]))


if __name__ == '__main__':
    main()
