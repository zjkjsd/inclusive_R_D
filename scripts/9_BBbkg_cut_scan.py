"""Skeleton step 4 (cutscan, 2026-12-12): scan candidate CC-comb cuts (step B7, Use B) on MC only: per cut the
expected sigma_B / B of the SR comb + hadB window yield after the tuning (parameter block and c block; method and
what is left out: scripts/tools/bbbar_cutscan.py; docs/PART_B_PLAN.md, section 9).

Run by the analyst (Belle II rule: MC is not passed to agents; no data is read):

    python3 scripts/9_BBbkg_cut_scan.py --tuning BBbkg_weights/bbbar_tuning_<tag>_mx.json \\
        --fakeD 0.15 --continuum 0.5 --comb 0.3 0.4 0.5 0.6 0.7

Every grid point is a cut 'fakeD_prob<F and continuum_prob<C and combinatorial_prob>K' (optionally 'and <--extra>'),
applied to CC-comb and WC-comb alike, each followed by the BCS. The CC candidates are read from the raw MC trees
B0_<ch> (as WC-comb reads B0_wc_<ch>), the BDT is evaluated once, the PID corrections are applied once; the SR is
fixed (lgb_tight -> BCS). Channels and runs come from the tuning. Include the current cut (0.15, 0.5, 0.5) in the grid
as the reference. Outputs: BBbkg_weights/bbbar_cutscan_<tag>.csv (per cut and channel: thresholds, B_SR, sigma_par,
sigma_c, sigma_tot, CR bins, MC yields) and .json (meta).

Needs: uproot, numpy, pandas, lightgbm.
"""
import argparse
import datetime
import glob
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'tools'))
import bbbar_cutscan as bcs       # noqa: E402
import bbbar_io as bio            # noqa: E402
import bbbar_model as bm          # noqa: E402
import bbbar_toys as bt           # noqa: E402

OUT_DIR = os.path.join(ROOT, 'BBbkg_weights')
TREES = {'CC-comb': 'B0_{ch}', 'WC-comb': 'B0_wc_{ch}'}


def load_candidates(region, ch, runs, mc_dir, util, uproot, max_files=None):
    """All MC candidates of a region's charge (offline cut), with the BDT probabilities and the base weight, no BDT
    cut and no BCS yet."""
    out = []
    for run in runs:
        paths = sorted(glob.glob(os.path.join(mc_dir.format(run=run), '*.root')))[:max_files]
        df = bio._load(paths, TREES[region].format(ch=ch), util, uproot)
        util.add_derived_variables([df])
        df = util.apply_mva_bcs(df.reset_index(drop=True), util.training_variables, 'ell_p>0', library='lgbm',
                                model='multiclass', bcs=None)
        df = util.apply_pid_corrections(df=df, run=run, channel=ch, corr_col_name=bio.PID_COL, n_variations=1)
        df = df.drop(columns=[c for c in df.columns if c.startswith(bio.PID_COL + '_')])
        df[bio.BASE_COL] = df[bio.PID_COL].to_numpy(dtype=float) * bio.MC_SCALE
        out.append(df)
    return pd.concat(out, ignore_index=True)


def make_selector(cands, util, model_table):
    """cut -> {channel: {region: classified samples}} from the preloaded candidates {channel: {region: df}}."""
    def select(cut):
        res = {}
        for ch, by_r in cands.items():
            res[ch] = {}
            for region, df in by_r.items():
                sel = util.apply_mva_bcs(df, util.training_variables, cut, library=None)
                s = util.classify_mc_dict(sel, ch, template=False)
                bm.classify_samples(s, model_table, scope={c: ('D', 'ell') for c in s if c != 'bkg_continuum'})
                res[ch][region] = bio.slim(s)
        return res
    return select


def run(make_cr_samples, cuts, sr_samples, tuning, tag, out_dir=OUT_DIR, model_table=None, extra_meta=None):
    """Everything after the loading (tested on synthetic samples)."""
    model_table = model_table or bm.ModelTable()
    doc = json.load(open(tuning)) if isinstance(tuning, str) else tuning
    settings = bio.tuning_settings(doc)
    tuned = {k: v['value'] for k, v in doc['parameters'].items()}
    source = bt.SourceModel(None, None, model_table, components_json=bt.COMMON_JSON)
    tab = bcs.scan(make_cr_samples, cuts, sr_samples, settings, tuned, model_table, source)
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, f'bbbar_cutscan_{tag}')
    tab.to_csv(base + '.csv', index=False)
    meta = dict(written_by='scripts/9_BBbkg_cut_scan.py', date=datetime.date.today().isoformat(),
                tuning=tuning if isinstance(tuning, str) else '(dict)', fit_model=settings['fit_model'],
                pd_form=settings['pd_form'], regions=list(settings['regions']), cut_template=bcs.CUT_TEMPLATE,
                asimov_point='nominal tuned values', binning='automatic rule on MC only, per cut',
                left_out='transfer term u x D (u deferred); continuum priors of the nominal tuning (rerun 5a at the '
                         'chosen cut); luminosity scaling (I8)',
                cuts=[c for _, c in cuts], **(extra_meta or {}))
    with open(base + '.json', 'w') as f:
        json.dump(meta, f, indent=1)
    print(f'wrote {base}.csv and .json')
    if len(tab) and 'sigma_tot' in tab:
        cols = [c for c in ('fakeD_max', 'continuum_max', 'comb_min', 'channel', 'B_SR', 'sigma_par', 'sigma_c',
                            'sigma_tot', 'n_cr_bins', 'error') if c in tab]
        with pd.option_context('display.width', 200, 'display.float_format', '{:.4g}'.format):
            print(tab[cols].to_string(index=False))
            ok = tab[(tab.channel == 'all') & tab['sigma_tot'].notna()]
            if len(ok):
                best = ok.loc[ok['sigma_tot'].idxmin()]
                print(f"smallest sigma_tot (all channels): {best['sigma_tot']:.4g} at {best['cut']}")
    return tab


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tuning', required=True, help='nominal tuning JSON (settings and Asimov point)')
    ap.add_argument('--fakeD', nargs='+', type=float, default=[0.15], help='fakeD_prob < values')
    ap.add_argument('--continuum', nargs='+', type=float, default=[0.5], help='continuum_prob < values')
    ap.add_argument('--comb', nargs='+', type=float, default=[0.3, 0.4, 0.5, 0.6, 0.7],
                    help='combinatorial_prob > values')
    ap.add_argument('--extra', default='', help="optional extra conjunction, e.g. 'sig_prob>0.1'")
    ap.add_argument('--samples-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples')
    ap.add_argument('--mc-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples/MC16rd/4S_{run}_deimos_1')
    ap.add_argument('--max-files', type=int, default=None, help='MC files per run (quick test)')
    ap.add_argument('--tag', default=None, help='default: the tuning tag')
    args = ap.parse_args(argv)
    import uproot
    import utilities as util
    ts = bio.tuning_settings(args.tuning)
    base = os.path.basename(args.tuning)
    tag = args.tag or (base[len('bbbar_tuning_'):-len('.json')] if base.startswith('bbbar_tuning_') else
                       os.path.splitext(base)[0])
    model_table = bm.ModelTable()
    cands, sr = {}, {}
    for ch in ts['channels']:
        cands[ch] = {}
        for region in ts['regions']:
            print(f'channel {ch}: loading the {region} MC candidates ({"+".join(ts["runs"])})')
            cands[ch][region] = load_candidates(region, ch, ts['runs'], args.mc_dir, util, uproot, args.max_files)
        print(f'channel {ch}: loading the SR MC')
        sr[ch], _, _ = bio.samples_of('SR', ch, ts['runs'], args.samples_dir, args.mc_dir, util, uproot, model_table,
                                      data_binning=False)
    cuts = bcs.candidate_cuts(args.fakeD, args.continuum, args.comb, args.extra)
    run(make_selector(cands, util, model_table), cuts, sr, args.tuning, tag, model_table=model_table,
        extra_meta=dict(runs=ts['runs'], max_files=args.max_files))


if __name__ == '__main__':
    main()
