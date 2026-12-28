"""Continuum (qq) priors from the off-resonance sample, measured once per region cut and stored for fast use
(proposal of the user, 2026-12-03; docs/details/BBBAR_FIT.md, section 2.6; record: docs/details/DECISIONS_LOG.md, M5-continuum).

For every region (charge x BDT cut) and lepton channel it compares off-resonance data with off-resonance MC with
Part A's machinery (bdt_cut_optimization: load_candidates with the beam-energy correction to the Y(4S) energy,
PID weights on MC, MC x 0.25; offres_cr(...).measure(cut): cut -> BCS, D_M window, its automatic binning) and
stores R, R_err, the normalization width n = max(|R - 1|, R_err) and the shape term delta (Part A's definitions),
with the selection, the inputs and the date, in BBbkg_weights/continuum_priors.json. The fits read the entry whose
selection equals the region's current cut; a retuned cut (e.g. lgb_comb at step B7) makes the entry stale, and the
fit stops until this script is rerun.

Run by the analyst (off-resonance data and MC):

    python3 scripts/5a_continuum_priors.py                                   # CC-comb, WC-comb, SR, WC-tight
    python3 scripts/5a_continuum_priors.py --regions CC-comb --cut "fakeD_prob<0.15 and ..."   # a new cut

The wrong-charge off-resonance trees (B0_wc_<ch>) have not been checked yet: the script prints the data and MC
counts of every entry and flags entries with fewer than MIN_DATA data candidates ('low_stat').
"""
import argparse
import datetime
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'tools'))
import bbbar_io as bio            # noqa: E402

OUT = os.path.join(ROOT, 'BBbkg_weights', 'continuum_priors.json')
LUMI_SCALE = 0.25                 # L_data / L_MC for all generic MC (on- and off-resonance), as Part A
MIN_DATA = 100                    # entries with fewer off-resonance data candidates are flagged 'low_stat'
REGIONS = {'CC-comb': ('CC', 'lgb_comb'), 'WC-comb': ('WC', 'lgb_comb'), 'SR': ('CC', 'lgb_tight'),
           'WC-tight': ('WC', 'lgb_tight')}


def normalize_cut(cut):
    """The selection string as stored and compared (whitespace normalized)."""
    return ' '.join(str(cut).split())


def load(bco, files, ch, tree, is_data, run=None, cache=None, tag=''):
    path = os.path.join(cache, f'{tag}_{tree}.pkl') if cache else None
    if path and os.path.exists(path):
        return pd.read_pickle(path)
    df = bco.load_candidates(files, ch, tree=tree, is_data=is_data, run=run,
                             corrections=[] if is_data else ['pid'], ecms_target=bco.ONRES_ECMS)
    if path:
        df.to_pickle(path)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--regions', nargs='+', default=list(REGIONS))
    ap.add_argument('--channels', nargs='+', default=['e', 'mu'])
    ap.add_argument('--cut', default=None, help='use this cut instead of the region default (one region only)')
    ap.add_argument('--samples-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples')
    ap.add_argument('--cache', default=None, help='directory for the loaded candidates (pickles)')
    ap.add_argument('--out', default=OUT)
    args = ap.parse_args(argv)
    if args.cut and len(args.regions) != 1:
        raise SystemExit('--cut needs exactly one region')
    import utilities as util
    import bdt_cut_optimization as bco
    data_files = [os.path.join(args.samples_dir, 'Data', f'offres_{run}_luna_1.root') for run in ('run1', 'run2')]
    mc_files = {run: sorted(glob.glob(os.path.join(args.samples_dir, 'MC16rd', f'offres_{run}_luna_1', '*.root')))
                for run in ('run1', 'run2')}
    if args.cache:
        os.makedirs(args.cache, exist_ok=True)
    doc = json.load(open(args.out)) if os.path.exists(args.out) else dict(entries={})
    doc['meta'] = dict(written_by='scripts/5a_continuum_priors.py', definitions='bdt_cut_optimization.ControlRegion'
                       '.measure: R = data/MC, n = max(|R - 1|, R_err), delta = shape (excess variance)',
                       lumi_scale=LUMI_SCALE, data_files=data_files, mc_files={r: len(f) for r, f in mc_files.items()})
    loaded = {}
    rows = []
    for region in args.regions:
        charge, cut_name = REGIONS[region]
        # the region's current cut (bbbar_io.region_cut: the CRs follow scripts/tools/bbbar_settings.json, b5-settings)
        cut = args.cut or bio.region_cut(region, util)
        for ch in args.channels:
            tree = f'B0_{ch}' if charge == 'CC' else f'B0_wc_{ch}'
            if tree not in loaded:
                d = load(bco, data_files, ch, tree, True, cache=args.cache, tag='data_offres')
                m = pd.concat([load(bco, f, ch, tree, False, run=run, cache=args.cache, tag=f'mc_offres_{run}')
                               for run, f in mc_files.items()], ignore_index=True)
                loaded[tree] = (d, m)
            d_all, m_all = loaded[tree]
            # the region cut is applied here (Part A's cut parser only cuts combinatorial_prob from above, lgb_comb
            # needs combinatorial_prob > 0.5); measure() at the open cut then does BCS on the surviving candidates,
            # i.e. cut -> BCS, the D_M window and Part A's automatic binning of the region
            data_in = bco.FOMInput({ch: d_all.query(cut).reset_index(drop=True)})
            mc_in = bco.FOMInput({ch: m_all.query(cut).reset_index(drop=True)}, weight_col=bco.MC_WEIGHT,
                                 lumi_scale=LUMI_SCALE)
            cr = bco.offres_cr(data_in, mc_in)
            r = cr.measure(bco.OPEN_CUT)
            entry = dict(region=region, charge=charge, channel=ch, selection=normalize_cut(cut),
                         R=float(r['R']), R_err=float(r['R_err']), n=float(r['n']), delta=float(r['delta']),
                         shape_dim=r.get('shape_dim'), chi2=float(r.get('chi2', np.nan)), ndf=int(r.get('ndf', 0)),
                         n_data=float(r['n_data']), n_mc=float(r['n_mc']),
                         bins=[np.asarray(b).tolist() for b in cr.bins],
                         low_stat=bool(r['n_data'] < MIN_DATA), date=datetime.date.today().isoformat())
            doc['entries'][f'{region}|{ch}'] = entry
            rows.append({k: entry[k] for k in ('region', 'channel', 'R', 'R_err', 'n', 'delta', 'shape_dim',
                                               'n_data', 'n_mc', 'low_stat')})
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(doc, f, indent=1)
    with pd.option_context('display.width', 200, 'display.float_format', '{:.4g}'.format):
        print(pd.DataFrame(rows).to_string(index=False))
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
