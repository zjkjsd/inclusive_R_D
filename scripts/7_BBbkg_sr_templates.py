"""Skeleton step 2 (sr-templates, 2026-12-11): SR templates of comb + hadB after the BBbar tuning, with one up/down
variation per BBbar nuisance, for the SR fit (step B10). Method and conventions: scripts/tools/bbbar_templates.py and
docs/BBBAR_FIT.md, section 7.4.

Run by the analyst on the ntuples (Belle II rule: MC is not passed to agents), after the nominal tuning and 5b:

    python3 scripts/5_BBbkg_tuning.py      # settings from scripts/tools/bbbar_settings.json (b5-settings)
    python3 scripts/5b_BBbkg_c_propagation.py --tuning BBbkg_weights/bbbar_tuning_<tag>_mx.json --validate 3
    python3 scripts/7_BBbkg_sr_templates.py --tuning BBbkg_weights/bbbar_tuning_<tag>_mx.json \\
        --alternative BBbkg_weights/bbbar_tuning_<tag>_bins.json --nps BBbkg_weights/bbbar_c_nps_<tag>_mx.json

The MissM2 tails of comb + hadB are two nuisances, bbbar_missm2_low and bbbar_missm2_high (b10-tails, user 2026-12-26).

The transfer term u x D (b10-transfer, user 2026-12-26) has two nuisances: bbbar_transfer, half the difference of
the WC-comb-only and the CC-comb-only tuning in every bin, and bbbar_transfer_yield, a flat yield part that completes the
total to u (V4 file of script 13) x D(CC-comb, SR) (cut scan of script 9). These files are found by the name of the nominal tuning; --cc, --wc, --v4 and --scan choose others.

The files hold all nuisances; the SR fit keeps those of at least 0.3 % (b10-nps, user 2026-12-26;
bbbar_templates.select_nps), and the script prints which.

Channels and runs come from the tuning. SR MC only (no data is read). Outputs in BBbkg_weights/:
bbbar_sr_templates_<tag>.npz (histograms), .json (meta, binning, NP list, normsys), _summary.csv (yields per NP),
_weights.csv (yields of every SR component in the weight modes none, rates and tuned; b10-weights, user 2026-12-26). The
modes are all in the .npz file, so the SR fit can switch them per group without the ntuples.

Needs: uproot, numpy, pandas, lightgbm.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'tools'))
import bbbar_io as bio            # noqa: E402
import bbbar_model as bm          # noqa: E402
import bbbar_templates as btp     # noqa: E402
import bbbar_toys as bt           # noqa: E402

OUT_DIR = os.path.join(ROOT, 'BBbkg_weights')
SCAN = os.path.join(OUT_DIR, 'bbbar_cutscan_b7_comb-sig.csv')


def run(sr_samples, tuning, alternative, nps_path, util, tag, out_dir=OUT_DIR, model_table=None, binning='auto',
        transfer=None):
    """Everything after the loading (tested on synthetic samples): build, write, print the summary."""
    model_table = model_table or bm.ModelTable()
    source = bt.SourceModel(None, None, model_table, components_json=bt.COMMON_JSON)
    np_doc = bt.load_np_outputs(nps_path, source) if isinstance(nps_path, str) else nps_path
    arrays, info, summ = btp.build_templates(sr_samples, tuning, alternative, np_doc, model_table, source, util,
                                             binning=binning, transfer=transfer)
    modes, table = btp.weight_mode_templates(sr_samples, tuning, info, model_table)
    arrays.update(modes)
    info['other_components'] = [c for c in dict.fromkeys(table['component']) if c not in btp.COMPONENTS]
    inputs = dict(tuning=tuning if isinstance(tuning, str) else '(dict)',
                  alternative=alternative if isinstance(alternative, str) else '(dict)',
                  nps=nps_path if isinstance(nps_path, str) else '(dict)')
    base = btp.write_templates(arrays, info, summ, tag, out_dir, inputs)
    table.to_csv(base + '_weights.csv', index=False)
    print(f'wrote {base}.npz, .json, _summary.csv, _weights.csv')
    print('yields per weight mode (none: PID weights only, rates: decay rates c, tuned: c and the tuned parameters); used: the '
          'mode agreed for the SR fit; moved: fraction of candidates that changes bins between rates and tuned:')
    print(table[table['term'].str.startswith('SR_win')].round(3).to_string(index=False))
    if len(summ):
        blk = np.where(summ.np.str.startswith('bbbar_par_nu_nonres'), 'nu_nonres',
                       np.where(summ.np.str.startswith('bbbar_par'), 'parameter',
                       np.where(summ.np.str.startswith('bbbar_c_src'), 'named c',
                                np.where(summ.np == bm.PD_FORM_NP, 'p*_D form',
                       np.where(summ.np == btp.TRANSFER_NP, 'transfer',
                       np.where(summ.np.isin(list(btp.TAIL_NPS.values())), 'MissM2 tails', 'c eigen'))))))
        tab = summ.assign(block=blk).groupby(['term', 'component', 'block']).agg(
            nominal=('nominal', 'first'), rel=('rel', lambda r: float(np.sqrt((r ** 2).sum()))))
        with pd.option_context('display.width', 200, 'display.float_format', '{:.4g}'.format):
            print('yield uncertainty per block (relative, quadrature over the NPs of the block):')
            print(tab.reset_index().pivot_table(index=['term', 'component', 'nominal'], columns='block',
                                                values='rel').to_string())
    if transfer is not None:
        t = info['transfer']
        print(f'transfer term: u x D = {t["u"]:.3f} x {100 * t["D"]:.2f} % = {100 * t["size"]:.2f} % of the window yield, '
              f'e + mu: half the WC-only - CC-only difference {100 * t["half_difference"]:.2f} %, flat part {100 * t["flat"]:.2f} %')
        print('yield of the CC-only and the WC-only tuning relative to the nominal one (%; the nominal should lie between):')
        print((100 * pd.DataFrame(t['shifts']).T).round(2).to_string())
        fit = btp.select_nps(info, summ)
        sel, flat = fit['selection'], fit['normsys'][btp.TRANSFER_YIELD_NP]
        print(f'the SR fit keeps {len(fit["nps"]) + 1} of {len(info["nps"]) + 1} NPs (size of at least {100 * sel["min_size"]:.1f} % '
              f'in a D_M window; the files hold all): {", ".join(fit["nps"])}, {btp.TRANSFER_YIELD_NP}')
        print('dropped NPs in quadrature and the flat transfer part with their yield change (%):')
        print((100 * pd.DataFrame(dict(size=sel['dropped_size'], yield_change=sel['dropped_yield'], flat=flat))).round(2).to_string())
    return arrays, info, summ


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tuning', required=True, help='nominal tuning JSON (p*_D form mx)')
    ap.add_argument('--alternative', required=True, help='tuning JSON of the alternative p*_D form (bins), same run')
    ap.add_argument('--nps', required=True, help='5b NP JSON made with --tuning <nominal>')
    ap.add_argument('--cc', default=None, help='CC-comb-only tuning JSON (default: by the name of --tuning)')
    ap.add_argument('--wc', default=None, help='WC-comb-only tuning JSON (default: by the name of --tuning)')
    ap.add_argument('--v4', default=None, help='V4 verdict JSON of script 13, for u (default: by the name of --tuning)')
    ap.add_argument('--scan', default=SCAN, help='cut-scan CSV of script 9, for D(CC-comb, SR)')
    ap.add_argument('--samples-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples')
    ap.add_argument('--wc-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples/MC16rd/4S_{run}_deimos_1')
    ap.add_argument('--binning', default='auto', choices=btp.BINNINGS,
                    help="auto: the 5b NP file's SR edges (Part A's automatic rule, same round), overflow folded "
                         "(default, template-binning); partA: utilities' fixed SR fit edges, no overflow")
    ap.add_argument('--tag', default=None, help='default: the nominal tuning tag')
    args = ap.parse_args(argv)
    import uproot
    import utilities as util
    ts = bio.tuning_settings(args.tuning)
    bio.check_lepton_eff(ts, util)
    files = {k: getattr(args, k) or bio.companion_files(args.tuning).get(k) for k in ('cc', 'wc', 'v4')}
    for k, path in dict(files, scan=args.scan).items():
        if path is None or not os.path.exists(path):
            raise SystemExit(f'--{k}: {path} not found (needed for the transfer term)')
    transfer = btp.read_transfer(args.tuning, scan=args.scan, **files)
    base = os.path.basename(args.tuning)
    tag = args.tag or (base[len('bbbar_tuning_'):-len('.json')] if base.startswith('bbbar_tuning_') else
                       os.path.splitext(base)[0])
    model_table = bm.ModelTable()
    sr = {}
    for ch in ts['channels']:
        print(f'channel {ch}: loading the SR MC ({"+".join(ts["runs"])})')
        sr[ch], _, _ = bio.samples_of('SR', ch, ts['runs'], args.samples_dir, args.wc_dir, util, uproot, model_table,
                                      data_binning=False)
    run(sr, args.tuning, args.alternative, args.nps, util, tag, model_table=model_table, binning=args.binning,
        transfer=transfer)


if __name__ == '__main__':
    main()
