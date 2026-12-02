"""M5 driver: propagate the uncertainties of the decay-line corrections c through the linearized BBbar tuning
into eigen-NPs for the SR comb + hadB templates (step B1 model code, point M5; docs/B1_MODEL_CODE_REVIEW.md,
section 3.5, decisions M5.1-M5.5 of 2026-12-02).

Run by the analyst on the ntuples (Belle II rule: data and MC are not passed to agents):

    python3 scripts/5b_BBbkg_c_propagation.py --channels e mu --runs run1 run2

What it does, per lepton channel (one tuning fit each, as today):
  1. loads MC of CC-comb (MC_<ch>_comb tree, lgb_comb -> BCS), WC-comb (B0_wc_<ch> tree, lgb_comb -> BCS) and the
     SR (MC_<ch>_loose tree, lgb_tight -> BCS), each exactly as its plotting notebook does
     (Notebooks/Plotting/6_Plot_BBbkg_*, 5_Plot_WC_*, 3_Plot_norm_*), run1 and run2 together;
  2. classifies every comb and hadB B decay with bbbar_model (M1) and keeps every other MC component as a fixed
     histogram;
  3. builds the shared objective (bbbar_fit) of the reference configuration of M5.1: CC-comb + WC-comb,
     B0_recMissM2 (20 bins, -4..10) x p_D_l (20 bins, 0.2..4), D_M window, all M2 parameters but nu_nonres, the
     M2 priors; and the SR terms: D_M window and D_M sidebands with the binning of the SR fit notebook, the SR
     with the D* veto of the fit notebook, the bins the fit keeps (sum of templates x 0.25 >= 10);
  4. linearizes at the start values (Asimov), propagates every M4 source (bbbar_toys.propagate), decomposes
     (eigen_nps), and writes BBbkg_weights/bbbar_c_nps_<tag>.json and <tag>_yields.csv (aggregated numbers
     only; may be committed);
  5. with --validate N, does N full nonlinear refits with shifted c per channel (the agreed validation).

Needs: uproot, numpy, pandas, lightgbm (the WC and SR notebooks evaluate the BDT); the paths of the notebooks
are the defaults (--samples-dir, --wc-dir).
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
import bbbar_fit as bf            # noqa: E402
import bbbar_model as bm          # noqa: E402
import bbbar_toys as bt           # noqa: E402

MC_SCALE = 0.25                   # MC luminosity is 4x data (5_BBbkg_weights_optuna_minuit.py LUMINOSITY_SCALE)
PID_COL = 'total_PIDweight'
BASE_COL = 'm5_base_weight'
D_WINDOW = '1.855 < D_M < 1.885'
D_SIDEBANDS = '(D_M < 1.85) or (1.9 < D_M)'
TUNE_BINS = (np.linspace(-4.0, 10.0, 21), np.linspace(0.2, 4.0, 21))
# the SR fit binning (Notebooks/3_fitting_cabinetry_2d_SR.ipynb, Notebooks/Plotting/3_Plot_norm_*)
SR_MM2 = np.concatenate((np.linspace(-2.5, 2.5, 11), np.linspace(2.8, 10, 31)))
SR_PDL = np.concatenate(([0.4, 0.6, 0.8], np.linspace(1, 3, 41), [3.1, 3.2, 3.3, 3.4, 3.6, 3.8, 4, 4.2, 4.4, 4.6, 4.8]))
SB_MM2 = np.linspace(-2.5, 10, 21)
SB_PDL = np.linspace(0.4, 4.8, 21)
SR_MIN_MC = 10                    # fitting.create_templates_new(bin_threshold=10) in the SR notebook: a bin enters
                                  # when the sum of all templates (MC x 0.25, no PID weight) is at least 10
SR_MASK_EXCLUDE = ('bkg_other_TDTl', 'bkg_other_signal')   # create_templates_new's default sample_to_exclude


def _load(paths, tree, util, uproot, extra_cut=None):
    cut = util.offline_cut if not extra_cut else f'{util.offline_cut} & {extra_cut}'
    return uproot.concatenate([f'{p}:{tree}' for p in paths], library='pd', cut=cut,
                              filter_branch=lambda b: b.name in util.all_relevant_variables)


def load_region(region, run, ch, args, util, uproot):
    """MC of one region, run and channel, as the plotting notebooks load and select it (cut -> BCS)."""
    bdt_file = os.path.join(args.samples_dir, f'4S_{run}_deimos_BDT_{ch}_3.root')
    if region == 'CC-comb':                                   # 6_Plot_BBbkg_*: stored probabilities
        df = _load([bdt_file], f'MC_{ch}_comb', util, uproot)
        util.add_derived_variables([df])
        df = util.apply_mva_bcs(df, util.training_variables, util.lgb_comb, library=None)
    elif region == 'WC-comb':                                 # 5_Plot_WC_*: BDT evaluated on the WC tree
        paths = sorted(glob.glob(os.path.join(args.wc_dir.format(run=run), '*.root')))
        df = _load(paths, f'B0_wc_{ch}', util, uproot)
        util.add_derived_variables([df])
        df = util.apply_mva_bcs(df, util.training_variables, util.lgb_comb, library='lgbm', model='multiclass')
    elif region == 'SR':                                      # 3_Plot_norm_*: BDT evaluated, pi0 correction;
        # the D* veto of the SR fit notebook (3_fitting_cabinetry_2d_SR, cell 4); no extra derived variables
        df = _load([bdt_file], f'MC_{ch}_loose', util, uproot, extra_cut=util.Dst_veto_cut)
        df = util.apply_mva_bcs(df, util.training_variables, util.lgb_tight, library='lgbm', model='multiclass')
        if args.pi0_table:
            df = util.apply_pi0_eff_correction(df, args.pi0_table)
    else:
        raise ValueError(region)
    df = util.apply_pid_corrections(df=df, run=run, channel=ch, corr_col_name=PID_COL)
    w = df[PID_COL].to_numpy(dtype=float)
    if 'pi0_eff_weight' in df:
        w = w * df['pi0_eff_weight'].to_numpy(dtype=float)
    df[BASE_COL] = w * MC_SCALE
    return df


def samples_of(region, ch, args, util, uproot, model):
    frames = [load_region(region, run, ch, args, util, uproot) for run in args.runs]
    df = pd.concat(frames, ignore_index=True)
    samples = util.classify_mc_dict(df, ch, template=False)
    bm.classify_samples(samples, model)
    return samples


def build_objective(terms_samples, W, min_mc):
    terms, parts, fixed, raw = [], {}, {}, {}
    for term, samples in terms_samples:
        parts[term.name] = bf.make_parts(term, samples, BASE_COL)
        fixed[term.name], raw[term.name] = bf.fixed_histogram(term, samples, BASE_COL)
        for p in parts[term.name]:
            np.add.at(raw[term.name], p.bins, 1.0)
        terms.append(term)
    return bf.Objective(terms, parts, fixed, W, raw_mc=raw, min_mc=min_mc), raw


def sr_fit_mask(term, samples):
    """The bins the SR fit keeps: sum of all templates at the fit's weight (MC x 0.25, no PID) >= SR_MIN_MC,
    without SR_MASK_EXCLUDE (fitting.create_templates_new). Approximate where the fit replaces samples by the
    signal MC or excludes more (the e notebook excludes D** l nu, D* tau nu, D** tau nu, D l nu gap)."""
    h = np.zeros(term.n_bins)
    for comp, df in samples.items():
        if comp in SR_MASK_EXCLUDE or df is None or not len(df):
            continue
        d = df.query(term.cut) if term.cut else df
        b = term.bin_index(d)
        np.add.at(h, b[b >= 0], MC_SCALE)
    return h >= SR_MIN_MC


def summary(prop, nps):
    out = []
    for st in prop['setups']:
        for tname in st['stat']:
            m = st['mask'][tname]
            D = sum(d['D'] for (tn, _), d in st['terms'].items() if tn == tname)[m]
            Jp = sum(d['Jp'] for (tn, _), d in st['terms'].items() if tn == tname)[m]
            nom = sum(d['nominal'] for (tn, _), d in st['terms'].items() if tn == tname)[m].sum()
            if not m.any() or nom <= 0:
                out.append(dict(channel=st['channel'], term=tname, comb_hadB_yield=0.0, c_block_pct=np.nan,
                                parameter_block_pct=np.nan, n_bins=0))
                continue
            c_block = np.sqrt((D.sum(axis=0) ** 2).sum()) / nom
            g = Jp.sum(axis=0)
            par_block = np.sqrt(g @ st['C'] @ g) / nom
            out.append(dict(channel=st['channel'], term=tname, comb_hadB_yield=nom, c_block_pct=100 * c_block,
                            parameter_block_pct=100 * par_block, n_bins=int(m.sum())))
    return pd.DataFrame(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--channels', nargs='+', default=['e', 'mu'])
    ap.add_argument('--runs', nargs='+', default=['run1', 'run2'])
    ap.add_argument('--samples-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples')
    ap.add_argument('--wc-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples/MC16rd/4S_{run}_deimos_1')
    ap.add_argument('--pi0-table', default='/home/belle/zhangboy/inclusive_R_D/MC16_sys_tables/pi0_eff50_corr.csv',
                    help='pi0 efficiency table, applied to the SR MC as in 3_Plot_norm_* (empty string: off)')
    ap.add_argument('--tag', default='kinematic-2d_CC+WC_run1+run2')
    ap.add_argument('--validate', type=int, default=3, help='full nonlinear refits per channel (0: none)')
    args = ap.parse_args(argv)
    import uproot
    import utilities as util

    model_table = bm.ModelTable()
    samples = {}
    for ch in args.channels:
        print(f'channel {ch}: loading')
        samples[ch] = {r: samples_of(r, ch, args, util, uproot, model_table) for r in ('CC-comb', 'WC-comb', 'SR')}
    run_pipeline(samples, args.tag, args.validate, model_table,
                 extra_config=dict(runs=args.runs, pi0_table=args.pi0_table or None))


def run_pipeline(samples, tag, validate=0, model_table=None, out_dir=None, extra_config=None):
    """Steps 3-5 on classified samples {channel: {region: {component: DataFrame}}} (the DataFrames carry
    BASE_COL, D_M and the fit variables). Separate from the loading so that it is tested on synthetic samples."""
    model_table = model_table or bm.ModelTable()
    W = bm.ModelWeights(model_table)
    model = bt.SourceModel(None, None, model_table, components_json=bt.COMMON_JSON)
    setups = []
    for ch, s in samples.items():
        tune_terms = [(bf.Term(f'{r}_{ch}', r, ('B0_recMissM2', 'p_D_l'), TUNE_BINS, cut=D_WINDOW), s[r])
                      for r in ('CC-comb', 'WC-comb')]
        sr_terms = [(bf.Term(f'SR_{ch}', 'SR', ('B0_recMissM2', 'p_D_l'), (SR_MM2, SR_PDL), cut=D_WINDOW), s['SR']),
                    (bf.Term(f'SB_{ch}', 'SR', ('B0_recMissM2', 'p_D_l'), (SB_MM2, SB_PDL), cut=D_SIDEBANDS), s['SR'])]
        tune, _ = build_objective(tune_terms, W, min_mc=1)
        sr, _ = build_objective(sr_terms, W, min_mc=0)
        sr_mask = {t.name: sr_fit_mask(t, samp) for t, samp in sr_terms}
        setups.append(dict(channel=ch, tune=tune, sr=sr, sr_mask=sr_mask))
        print(f'  {ch}: tuning bins in the fit {[int(m.sum()) for m in tune.mask.values()]}; SR bins '
              f'{[int(m.sum()) for m in sr_mask.values()]}')
    print('propagating')
    prop = bt.propagate(setups, model)
    nps = bt.eigen_nps(prop, model)
    out_dir = out_dir or os.path.join(ROOT, 'BBbkg_weights')
    out_json = os.path.join(out_dir, f'bbbar_c_nps_{tag}.json')
    out_csv = out_json.replace('.json', '_yields.csv')
    config = dict(channels=list(samples), tuning_regions=['CC-comb', 'WC-comb'],
                  tuning_variables=['B0_recMissM2', 'p_D_l'], tuning_bins=[b.tolist() for b in TUNE_BINS],
                  d_window=D_WINDOW, sr_terms=['SR (D_M window)', 'SB (D_M sidebands)'],
                  sr_mask=f'sum of templates x {MC_SCALE} >= {SR_MIN_MC} (without {list(SR_MASK_EXCLUDE)})',
                  sr_selection='offline_cut & D* veto, lgb_tight -> BCS',
                  fitted=list(bf.DEFAULT_FITTED), mc_scale=MC_SCALE, **(extra_config or {}))
    bt.write_np_outputs(prop, nps, model, out_json, out_csv, config=config, date=datetime.date.today().isoformat())
    print(f'wrote {out_json} and {out_csv}')
    summ = summary(prop, nps)
    with pd.option_context('display.width', 200, 'display.float_format', '{:.4g}'.format):
        print(summ.to_string(index=False))
        print(f'c eigen-NPs kept: {len(nps["c_nps"])} ({100 * nps["kept_fraction"]:.2f} % of the whitened variance); '
              f'named NPs: {len(nps["named_nps"])}; parameter NPs: {len(nps["par_nps"])}')
        print('remainder (yield, relative):', json.dumps({k: round(v['sigma_rel'], 6) for k, v in nps['remainder'].items()}))
        for i in range(len(setups)) if validate else ():
            v = bt.validate_refits(prop, setups, model, n_sources=validate, setup_index=i)
            print(f'validation, channel {setups[i]["channel"]}:')
            print(v.to_string(index=False))
            v.to_csv(out_json.replace('.json', f'_validation_{setups[i]["channel"]}.csv'), index=False)
    return prop, nps, summ


if __name__ == '__main__':
    main()
