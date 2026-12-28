"""The V4 cross-predictions of the BBbar tuning (validation ladder rung V4; v4-xpred, user 2026-12-19; method and
criteria: scripts/tools/bbbar_v4.py, docs/details/PART_B_PLAN.md section 13).

Fit CC-comb alone, predict WC-comb, and the reverse. Needs two single-region tunings of 5_BBbkg_tuning.py with the
nominal settings, e.g. (they can run at the same time):

    python3 scripts/5_BBbkg_tuning.py --regions CC-comb --pd-form mx --tag kinematic-3d_CC_run1+run2_nominal_b7_pid2_fdtilt
    python3 scripts/5_BBbkg_tuning.py --regions WC-comb --pd-form mx --tag kinematic-3d_WC_run1+run2_nominal_b7_pid2_fdtilt

then, from the repository top directory:

    python3 scripts/13_BBbkg_cross_prediction.py \
        --cc BBbkg_weights/bbbar_tuning_kinematic-3d_CC_run1+run2_nominal_b7_pid2_fdtilt.json \
        --wc BBbkg_weights/bbbar_tuning_kinematic-3d_WC_run1+run2_nominal_b7_pid2_fdtilt.json

Run by the analyst (control-region data and MC; Belle II rule: data and MC are not passed to agents; the SR is not
read). Per direction the shared parameters (BBbar model, fakeTracks) are held at the source tuning's values and the
target region's own nuisances (fake-D normalization and tilt, continuum; with --fakeD-win tunings also the fake-D
window factor) refitted on the target data; Delta = (data -
prediction) / predicted comb + hadB in the target D_M window, per channel; passed = |Delta| <= 2 sigma_Delta (source
covariance with the refit, plus data and MC statistics); u = |Delta| / D, D = the composition distance of the two
regions in the loaded MC (at the current control-region cut).

Outputs (commit these): BBbkg_weights/bbbar_v4_<tag>.csv (per direction and channel), _terms.csv (per target term:
deviance at the cross-prediction and at the target's own tuning), _split.csv (v4-split, user 2026-12-19: how much of
Delta each shared parameter carries, linear and by exact one-at-a-time refits, and N1 + r_SL together), _bins.csv
(v4-bins: per target term and bin the data, cross-prediction, own prediction, comb + hadB and the components; MC and
CR data histograms only), .json (verdict) and
Notebooks/Plotting/plots/bbbar_tuning/bbbar_v4_<tag>.pdf (US Letter). <tag> = the CC tuning's tag with _CC_ replaced
by _xpred_ unless --tag.

Needs: uproot, numpy, pandas, scipy, lightgbm, matplotlib, iminuit.
"""
import argparse
import importlib.util
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'tools'))
import bbbar_io as bio            # noqa: E402
import bbbar_model as bm          # noqa: E402
import bbbar_v3 as bv3            # noqa: E402
import bbbar_v4 as bv4            # noqa: E402

OUT_DIR = os.path.join(ROOT, 'BBbkg_weights')
PLOT_DIR = os.path.join(ROOT, 'Notebooks', 'Plotting', 'plots', 'bbbar_tuning')


def tag_of(tuning):
    base = os.path.basename(tuning)
    t = base[len('bbbar_tuning_'):-len('.json')] if base.startswith('bbbar_tuning_') else os.path.splitext(base)[0]
    return t.replace('_CC_', '_xpred_', 1) if '_CC_' in t else f'xpred_{t}'


def _driver_5b():
    spec = importlib.util.spec_from_file_location('drv5b', os.path.join(ROOT, 'scripts', '5b_BBbkg_c_propagation.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cc', required=True, help='the CC-comb-only tuning JSON (5_BBbkg_tuning.py --regions CC-comb)')
    ap.add_argument('--wc', required=True, help='the WC-comb-only tuning JSON (5_BBbkg_tuning.py --regions WC-comb)')
    ap.add_argument('--distances', default=None,
                    help='composition distances CSV for u = |Delta| / D (default: D is computed from the loaded MC, at the '
                         'current control-region cut; csv_output/bbbar_composition_distances.csv is at lgb_comb only)')
    ap.add_argument('--settings', default=None, help=f'settings JSON of the control-region cut (default {bio.SETTINGS_JSON})')
    ap.add_argument('--samples-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples')
    ap.add_argument('--wc-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples/MC16rd/4S_{run}_deimos_1')
    ap.add_argument('--no-data-binning', action='store_true',
                    help='automatic binning from MC only (use it if the tunings were run with it)')
    ap.add_argument('--nu-sigma', type=float, default=None,
                    help=f'sigma of nu_nonres in the source covariance (default {bv3.NU_SIGMA_DEFAULT}, its V1 toy spread)')
    ap.add_argument('--nu-hesse', action='store_true', help="keep nu_nonres' at-limit HESSE error instead")
    ap.add_argument('--no-one-at-a-time', action='store_true',
                    help='skip the exact refits of the per-parameter split (one per differing shared parameter plus three '
                         'groups: 19 per direction for the nominal pair); the linear split is always given')
    ap.add_argument('--tag', default=None, help='default: the CC tuning tag with _CC_ -> _xpred_')
    ap.add_argument('--out-dir', default=OUT_DIR)
    ap.add_argument('--plot-dir', default=PLOT_DIR)
    ap.add_argument('--no-plots', action='store_true')
    args = ap.parse_args(argv)
    if args.settings:
        bio.SETTINGS_JSON = os.path.abspath(args.settings)          # region_cut follows the same file
    docs = {'CC-comb': json.load(open(args.cc)), 'WC-comb': json.load(open(args.wc))}
    for reg, doc in docs.items():
        if list(bio.tuning_settings(doc)['regions']) != [reg]:
            raise SystemExit(f'--{reg[:2].lower()}: the tuning fits {bio.tuning_settings(doc)["regions"]}, not {reg} alone')
    bv4.check_pair(docs['CC-comb'], docs['WC-comb'])
    sigma = {} if args.nu_hesse else None
    if args.nu_sigma is not None:
        sigma = {'nu_nonres': args.nu_sigma}
    ts = bio.tuning_settings(docs['CC-comb'])
    tag = args.tag or tag_of(args.cc)
    print(f'V4 cross-predictions: fit model {ts["fit_model"]}, p*_D form {ts["pd_form"]}, channels {ts["channels"]}, '
          f'runs {ts["runs"]}, fake-D tilt {ts["fakeD_tilt"]}, fake-D window factor {ts["fakeD_win"]}, '
          f'k_pv fitted {ts["pv_up"]}, k_dpup fitted {ts["dplus_up"]} (study), estimator {ts["estimator"]}')
    import utilities as util
    for doc in docs.values():
        bio.check_comb_cut(bio.tuning_settings(doc), util)
    args.channels, args.runs, args.regions = ts['channels'], ts['runs'], tuple(bio.CR_REGIONS)
    args.with_sr = False
    args.slim_columns = True                        # as 5_BBbkg_tuning.py
    model_table = bm.ModelTable()
    samples, _, data, util = _driver_5b().load_all(args, model_table, with_data=True)
    bio.check_other_tdtl(samples)
    _, _, ver = bv4.run_v4(samples, data, docs, bm.ModelWeights(model_table), tag, args.out_dir, args.plot_dir,
                           sigma_override=sigma, dist=pd.read_csv(args.distances) if args.distances else None,
                           plots=not args.no_plots,
                           tunings={'CC-comb': args.cc, 'WC-comb': args.wc},
                           one_at_a_time=not args.no_one_at_a_time)
    return ver


if __name__ == '__main__':
    main()
