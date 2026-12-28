"""Skeleton step 2 (sr-templates, 2026-12-11): SR templates of comb + hadB after the BBbar tuning, with one up/down
variation per BBbar nuisance, for the SR fit (step B10). Method and conventions: scripts/tools/bbbar_templates.py and
docs/details/BBBAR_FIT.md, section 7.4.

Run by the analyst on the ntuples (Belle II rule: MC is not passed to agents), after the nominal tuning and 5b:

    python3 scripts/5_BBbkg_tuning.py      # settings from scripts/tools/bbbar_settings.json (b5-settings)
    python3 scripts/5b_BBbkg_c_propagation.py --tuning BBbkg_weights/bbbar_tuning_<tag>_mx.json --validate 3
    python3 scripts/7_BBbkg_sr_templates.py --tuning BBbkg_weights/bbbar_tuning_<tag>_mx.json \\
        --alternative BBbkg_weights/bbbar_tuning_<tag>_bins.json --nps BBbkg_weights/bbbar_c_nps_<tag>_mx.json

The D_M sidebands have the bins of the window: the fit (script 15) takes the fake D from them bin by bin (b10-fakeD-shape, user
2026-12-27).

The MissM2 tails of comb + hadB are two nuisances, bbbar_missm2_low and bbbar_missm2_high (b10-tails, user 2026-12-26).

The transfer term u x D (b10-transfer, user 2026-12-26) has two nuisances: bbbar_transfer, half the difference of
the WC-comb-only and the CC-comb-only tuning in every bin, and bbbar_transfer_yield, a flat yield part that completes the
total to u (V4 file of script 13) x D(CC-comb, SR) (cut scan of script 9). These files are found by the name of the nominal tuning; --cc, --wc, --v4 and --scan choose others.

The files hold all nuisances; the SR fit keeps those of at least 0.3 % (b10-nps, user 2026-12-26;
bbbar_templates.select_nps), and the script prints which.

The D* veto region (0.135 < m(D pi0) - m(D) < 0.145 GeV) is not in the SR; it gets terms of its own, DstVeto_win_e and
DstVeto_win_mu, for the fit of R(D*) (b10-dstveto, user 2026-12-26). In comb, hadB, fakeL and fakeD the candidates with a
B -> D tau nu or B -> D* tau nu decay behind their D or lepton are templates of their own that follow the fitted R(D+) or
R(D*) (b10-comb-signal, user 2026-12-26); those with B -> D(*) l nu are written too, for a study. The script prints the yields
of both, and the statistical precision of R(D*) to expect.

Channels and runs come from the tuning. SR MC only (no data is read). Outputs in BBbkg_weights/:
bbbar_sr_templates_<tag>.npz (histograms), .json (meta, binning, NP list, normsys), _summary.csv (yields per NP),
_weights.csv (yields of every component in the weight modes none, rates and tuned; b10-weights, user 2026-12-26; and of the
parts), _dstveto.csv (the D_M window: yields in the SR and in the D* veto region). The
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
import bbbar_cutscan as bcs       # noqa: E402
import bbbar_io as bio            # noqa: E402
import bbbar_model as bm          # noqa: E402
import bbbar_templates as btp     # noqa: E402
import bbbar_toys as bt           # noqa: E402

OUT_DIR = os.path.join(ROOT, 'BBbkg_weights')
SCAN = os.path.join(OUT_DIR, 'bbbar_cutscan_b7_comb-sig.csv')


def veto_summary(sr_samples, veto_samples, arrays, info, table):
    """(yields, numbers) of the D* veto region against the SR, D_M window: yields per channel and component in the weight mode
    used; numbers: the fraction of the D_M-sideband candidates in the veto region, how far its removal moves the composition of
    comb + hadB (the distance of script 9: D(CC-comb, SR) changes by at most this), and rate_precision of R(D*), with the
    backgrounds fixed and with comb, hadB and fakeD free."""
    rows, num = [], dict(sideband_fraction={}, precision={})
    y = table.assign(value=[r[r['used']] for _, r in table.iterrows()]).set_index(['term', 'component'])['value']
    veto_terms = [t for t, d in info['terms'].items() if d['region'] == btp.VETO]
    for t in veto_terms:
        ch = info['terms'][t]['channel']
        a, b = (y[x] if x in y.index.get_level_values(0) else pd.Series(dtype=float) for x in (bio.term_name('SR', 'win', ch), t))
        d = pd.DataFrame(dict(SR=a, veto=b)).reindex(a.index.union(b.index, sort=False)).fillna(0.0)
        d.loc['all'] = d.sum()
        rows.append(d.assign(channel=ch, veto_fraction=d.veto / (d.SR + d.veto)).rename_axis('component').reset_index())
        n = [sum(df.query(bio.D_SIDEBANDS)[bio.BASE_COL].sum() for df in s[ch].values() if df is not None and len(df))
             for s in (sr_samples, veto_samples)]
        num['sideband_fraction'][ch] = float(n[1] / sum(n)) if sum(n) else 0.0
    whole = {ch: {c: pd.concat([s[ch][c] for s in (sr_samples, veto_samples) if s[ch].get(c) is not None])
                  for c in btp.COMPONENTS} for ch in sr_samples}
    D = bcs.distance(bcs.class_shares(list(sr_samples.values())), bcs.class_shares(list(whole.values())), 'all')
    num['composition_shift'] = D[0]
    for lab, terms in [(info['terms'][t]['channel'], [t]) for t in veto_terms] + [('e+mu', veto_terms)]:
        num['precision'][lab] = {k: btp.rate_precision(arrays, info, terms, free=free) for k, free in
                                 (('fixed', ()), ('free', btp.COMPONENTS + ('bkg_fakeD',)))}
    return pd.concat(rows, ignore_index=True)[['channel', 'component', 'SR', 'veto', 'veto_fraction']], num


def run(sr_samples, tuning, alternative, nps_path, util, tag, out_dir=OUT_DIR, model_table=None, binning='auto',
        transfer=None, veto_samples=None):
    """Everything after the loading (tested on synthetic samples): build, write, print the summary."""
    model_table = model_table or bm.ModelTable()
    source = bt.SourceModel(None, None, model_table, components_json=bt.COMMON_JSON)
    np_doc = bt.load_np_outputs(nps_path, source) if isinstance(nps_path, str) else nps_path
    arrays, info, summ = btp.build_templates(sr_samples, tuning, alternative, np_doc, model_table, source, util,
                                             binning=binning, transfer=transfer, veto_samples=veto_samples)
    modes, table = btp.weight_mode_templates(sr_samples, tuning, info, model_table, veto_samples=veto_samples)
    arrays.update(modes)
    info['other_components'] = [c for c in dict.fromkeys(table['component']) if c not in btp.COMPONENTS]
    if veto_samples:
        veto, info['dst_veto'] = veto_summary(sr_samples, veto_samples, arrays, info, table)
    inputs = dict(tuning=tuning if isinstance(tuning, str) else '(dict)',
                  alternative=alternative if isinstance(alternative, str) else '(dict)',
                  nps=nps_path if isinstance(nps_path, str) else '(dict)')
    base = btp.write_templates(arrays, info, summ, tag, out_dir, inputs)
    table.to_csv(base + '_weights.csv', index=False)
    if veto_samples:
        veto.to_csv(base + '_dstveto.csv', index=False)
    print(f'wrote {base}.npz, .json, _summary.csv, _weights.csv' + (', _dstveto.csv' if veto_samples else ''))
    print('yields per weight mode (none: PID weights only, rates: decay rates c, tuned: c and the tuned parameters); used: the '
          'mode agreed for the SR fit; moved: fraction of candidates that changes bins between rates and tuned:')
    print(table[table['term'].str.startswith('SR_win')].drop(columns=list(btp.PARTS)).round(3).to_string(index=False))
    split = table[table['component'].isin(btp.SPLIT) & table['term'].str.contains('_win_')]
    print('candidates with one of these B decays behind their D or lepton, in the mode used (Dtaunu and Dsttaunu follow the '
          'fitted R(D+) and R(D*), Dlnu and Dstlnu stay at the tuned rate):')
    print(split.assign(whole=[r[r['used']] for _, r in split.iterrows()])[['term', 'component', 'whole', *btp.PARTS]]
          .round(1).to_string(index=False))
    if veto_samples:
        num = info['dst_veto']
        print('D* veto region and SR, D_M window (veto_fraction: the part of the events that leaves the SR):')
        print(veto.round(3).to_string(index=False))
        print('D_M sideband candidates in the veto region: ' +
              ', '.join(f'{ch} {100 * f:.2f} %' for ch, f in num['sideband_fraction'].items()))
        print(f'the composition of comb + hadB in the SR moves by {100 * num["composition_shift"]:.2f} % without the veto region: '
              'D(CC-comb, SR) of script 9 changes by at most this')
        print('expected statistical error of R(D*) from the veto region (D*lnu free; no MC statistics, no systematics), with the '
              'other templates fixed / with comb, hadB and fakeD free: ' +
              ', '.join(f'{lab} {100 * p["fixed"]:.0f} / {100 * p["free"]:.0f} %' for lab, p in num['precision'].items()))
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
                    help="auto: the edges of the SR window in the 5b NP file (Part A's automatic rule, same round) for the D_M "
                         "window and the sidebands, overflow folded (default, template-binning, b10-fakeD-shape); partA: "
                         "utilities' fixed SR fit edges, no overflow (not for script 15: other bins in the sidebands)")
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
    sr, veto = {}, {}
    for ch in ts['channels']:
        print(f'channel {ch}: loading the SR MC ({"+".join(ts["runs"])})')
        both, _, _ = bio.samples_of('SR', ch, ts['runs'], args.samples_dir, args.wc_dir, util, uproot, model_table,
                                    data_binning=False)
        sr[ch], veto[ch] = bio.split_dst_veto(both)
    run(sr, args.tuning, args.alternative, args.nps, util, tag, model_table=model_table, binning=args.binning,
        transfer=transfer, veto_samples=veto)


if __name__ == '__main__':
    main()
