"""The V3 monitor of a finished BBbar tuning (validation ladder rung V3, "variables not in the fit"; v3-monitor, user
2026-12-17; method and criteria: scripts/tools/bbbar_v3.py). 5_BBbkg_tuning.py runs the same monitor at the end of
every tuning; this script runs it on an existing tuning JSON.

Run by the analyst (control-region data and MC; Belle II rule: data and MC are not passed to agents; the SR is not
read). From the repository top directory:

    python3 scripts/12_BBbkg_v3_projections.py --tuning BBbkg_weights/bbbar_tuning_kinematic-3d_CC+WC_run1+run2_nominal_mx.json

nu_nonres (on its bound) enters with sigma 0.90, its V1 toy spread (toys-1217; user 2026-12-17); --nu-sigma S
replaces it, --nu-hesse keeps its at-limit HESSE error.

What it does: loads the tuning's channels, regions and runs (MC and data, as 5_BBbkg_tuning.py: the open-cut
reference candidates give Part A's automatic binning); checks that the control-region cut is still the tuning's; per
monitor projection (MissM2, p_D_l, nROE, D_M, MissM2 x p_D_l) and term (region x D_M interval x channel) compares the
data with the prediction before (start values) and after the tuning (tuned values): chi2 with V = Poisson + MC sum w^2
+ continuum shape, after plus J C J^T (the tuning's HESSE covariance); passed = p_after >= 0.01 and chi2_after <=
chi2_before + sqrt(2 ndf) (v3-tolerance, user 2026-12-17).

Outputs (commit these): BBbkg_weights/bbbar_tuning_<tag>_v3.csv (the table, with a shape-only chi2, reported),
_v3_bins.csv (v3-bins, user 2026-12-19: per term and bin the data, the predictions, variance, tuning band, pull and the
tuned prediction per component; MC and CR data histograms only, no candidates), _v3.json (verdict: v3_passed, the
failed terms, the criteria, the binning) and Notebooks/Plotting/plots/bbbar_tuning/bbbar_tuning_<tag>_v3.pdf (US
Letter). <tag> = the tuning's (bbbar_tuning_<tag>.json) unless --tag.

Needs: uproot, numpy, pandas, scipy, lightgbm, matplotlib.
"""
import argparse
import importlib.util
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'tools'))
import bbbar_io as bio            # noqa: E402
import bbbar_model as bm          # noqa: E402
import bbbar_v3 as bv3            # noqa: E402

OUT_DIR = os.path.join(ROOT, 'BBbkg_weights')
PLOT_DIR = os.path.join(ROOT, 'Notebooks', 'Plotting', 'plots', 'bbbar_tuning')


def tag_of(tuning):
    base = os.path.basename(tuning)
    return base[len('bbbar_tuning_'):-len('.json')] if base.startswith('bbbar_tuning_') else os.path.splitext(base)[0]


def _driver_5b():
    spec = importlib.util.spec_from_file_location('drv5b', os.path.join(ROOT, 'scripts', '5b_BBbkg_c_propagation.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tuning', required=True, help='a tuning JSON of 5_BBbkg_tuning.py (BBbkg_weights/bbbar_tuning_<tag>.json)')
    ap.add_argument('--settings', default=None, help=f'settings JSON of the control-region cut (default {bio.SETTINGS_JSON})')
    ap.add_argument('--samples-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples')
    ap.add_argument('--wc-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples/MC16rd/4S_{run}_deimos_1')
    ap.add_argument('--no-data-binning', action='store_true',
                    help='automatic binning from MC only (use it if the tuning was run with it)')
    ap.add_argument('--nu-sigma', type=float, default=None,
                    help=f'sigma of nu_nonres in the tuning covariance (default {bv3.NU_SIGMA_DEFAULT}: its V1 toy '
                         'spread of 2026-12-17)')
    ap.add_argument('--nu-hesse', action='store_true', help="keep nu_nonres' at-limit HESSE error instead")
    ap.add_argument('--tag', default=None, help='default: the tuning tag')
    ap.add_argument('--out-dir', default=OUT_DIR)
    ap.add_argument('--plot-dir', default=PLOT_DIR)
    ap.add_argument('--no-plots', action='store_true')
    args = ap.parse_args(argv)
    if args.settings:
        bio.SETTINGS_JSON = os.path.abspath(args.settings)          # region_cut follows the same file
    doc = json.load(open(args.tuning))
    ts = bio.tuning_settings(doc)
    sigma = {} if args.nu_hesse else None
    if args.nu_sigma is not None:
        if 'nu_nonres' not in (doc.get('correlation') or {}).get('names', []):
            raise SystemExit('--nu-sigma: nu_nonres is not a free parameter of this tuning')
        sigma = {'nu_nonres': args.nu_sigma}
    tag = args.tag or tag_of(args.tuning)
    print(f'tuning {args.tuning}: fit model {ts["fit_model"]}, p*_D form {ts["pd_form"]}, regions {ts["regions"]}, '
          f'channels {ts["channels"]}, runs {ts["runs"]}, k_pv fitted {ts["pv_up"]}, k_dpup fitted {ts["dplus_up"]}; V3 monitor {list(bv3.V3_MODELS)}')
    import utilities as util
    bio.check_comb_cut(ts, util)                    # the CRs are loaded at the current cut (b5-settings)
    args.channels, args.runs, args.regions = ts['channels'], ts['runs'], tuple(ts['regions'])
    args.with_sr = False
    args.slim_columns = True                        # as 5_BBbkg_tuning.py
    model_table = bm.ModelTable()
    samples, opens, data, util = _driver_5b().load_all(args, model_table, with_data=True)
    bio.check_other_tdtl(samples)
    _, ver = bv3.run_v3(samples, data, doc, bm.ModelWeights(model_table), tag, args.out_dir, args.plot_dir,
                        open_samples=opens, plots=not args.no_plots, tuning=args.tuning, sigma_override=sigma)
    return ver


if __name__ == '__main__':
    main()
