"""M5 driver: propagate the uncertainties of the decay-line corrections c through the linearized BBbar tuning
into eigen-NPs for the SR comb + hadB templates (step B1 model code, point M5; docs/details/BBBAR_FIT.md,
sections 9-10; records: docs/details/DECISIONS_LOG.md, M5.1-M5.5 of 2026-12-02, M5 addendum 1-5 of 2026-12-03, and
M6.3: one joint e + mu tuning).

Run by the analyst on the ntuples (Belle II rule: data and MC are not passed to agents):

    python3 scripts/5a_continuum_priors.py                      # once per region cut (stored, reused)
    python3 scripts/5b_BBbkg_c_propagation.py --tuning BBbkg_weights/bbbar_tuning_<tag>.json --validate 3

The settings (fit model, regions, channels, runs, control-region binning, continuum priors, free parameters but
nu_nonres) come from the nominal tuning JSON (5b-align, 2026-12-10), so the propagation linearizes the objective
the tuning fitted.

Steps (loading and objectives in scripts/tools/bbbar_io.py, shared with the tuning scripts/5_BBbkg_tuning.py):
  1. loads CC-comb, WC-comb and the SR (MC only) per channel, as the plotting notebooks do; PID corrections in every
     region; MC x 0.25; run1 + run2;
  2. binning: Part A's automatic rule per region and D_M interval (bbbar_io.all_edges), data and MC together;
  3. the tuning objective (bbbar_io.build_cr_objective): one joint e + mu objective (M6.3; --separate-channels:
     one per channel, the cross-check) with shared physics parameters and per channel the fakeD normalizations,
     the continuum priors and the fakeTracks prior; all M2 parameters but nu_nonres; in the SR the model acts on
     comb + hadB only;
  4. linearizes at the tuning's fitted values (Asimov there; 5b-relin, 2026-12-12; --linearize-at start: the start
     values, as before), propagates every M4 source, decomposes, writes
     BBbkg_weights/bbbar_c_nps_<tag>.json and <tag>_yields.csv (aggregated numbers only; may be committed);
  5. with --validate N: N full nonlinear refits with shifted c per setup, and one with nu_nonres moved by its NP.

nu_nonres (nu-np, user 2026-12-17): held at its bound 1 in the refits above, it gets its own parameter NP
bbbar_par_nu_nonres_<setup>: its linear uncertainty from the tuning's Fisher with nu_nonres included (its prior's
curvature from the inside of the bound), and the refit of the other parameters when it moves (r_bg most). The V1
toys of 2026-12-17 found a spread of 0.90 where the tuning's at-limit HESSE error is 0.153 (toys-1217).
--nu-sigma S replaces the linear sigma.
With nu_nonres fixed in the tuning (trim, user 2026-12-26) it has no NP; with r_s fixed the r_s - LHCb correlation
(M5.3) is left out and a warning says so (it moves r_s by 0.09, against its prior width of 0.25: below 0.1 % of the
SR yield).

The setup label of the joint fit is 'e+mu' (bbbar_toys.event_factors takes it as `channel`).

Needs: uproot, numpy, pandas, lightgbm.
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
import bbbar_toys as bt           # noqa: E402


def joint_label(channels):
    return '+'.join(channels)


def run_pipeline(samples, tag, validate=0, model_table=None, out_dir=None, extra_config=None, edges=None,
                 priors=None, open_samples=None, separate_channels=False, tuning=None, linearize_at='tuned',
                 nu_sigma=None):
    """Steps 2-5 on classified samples {channel: {region: {component: DataFrame}}} (with BASE_COL, D_M and the fit
    variables). edges: {channel: {(region, 'win'|'sb', ''): edges}}; default: Part A's rule on open_samples
    {channel: {region: DataFrame}} or, without them, on the samples themselves. priors: {(region, channel):
    {'n', 'delta', ...}}; default a placeholder width 0.15. One joint setup over all channels (M6.3), or one per
    channel with separate_channels. Separate from the loading so that it is tested.
    tuning: the nominal tuning JSON of 5_BBbkg_tuning.py (path or dict; 5b-align, 2026-12-10): its fit model,
    regions, control-region binning, continuum priors, no_prior and free parameters (but nu_nonres) are used, so the
    propagation linearizes the same objective as the tuning; without it the old defaults (kinematic-2d, Part A's
    binning, DEFAULT_FITTED) stay (tests).
    linearize_at (with a tuning; 5b-relin, 2026-12-12): 'tuned' (default) linearizes and builds the Asimov data at
    the tuning's fitted values (every parameter of its JSON, nu_nonres at its tuned value, held); 'start' at the
    start values (the skeleton runs before 5b-relin). The priors keep their centres either way.
    nu_sigma (nu-np, 2026-12-17): replaces the linear sigma of the nu_nonres parameter NP (None: linear)."""
    bio.check_other_tdtl(samples)
    model_table = model_table or bm.ModelTable()
    W = bm.ModelWeights(model_table)
    model = bt.SourceModel(None, None, model_table, components_json=bt.COMMON_JSON)
    ts = None
    if tuning is not None:
        ts = bio.tuning_settings(tuning)
        if ts['dplus_up']:
            raise ValueError(f'the tuning fits the study factor {bm.DPUP_PARAM} (--dplus-up, b6-dplus-diag): not for '
                             'the M5 propagation')
        missing = set(samples) - set(ts['channels'])
        if missing:
            raise ValueError(f'the tuning has no channel {sorted(missing)} (its channels: {ts["channels"]})')
        if ts['joint_channels'] == bool(separate_channels):
            raise ValueError('separate_channels does not match the tuning (joint_channels '
                             f'{ts["joint_channels"]})')
        e_all = {ch: dict(ts['cr_edges'][ch]) for ch in samples}
        sr_e = (edges or bio.all_edges(samples, open_samples, regions=('SR',)))
        for ch in samples:
            e_all[ch].update({k: v for k, v in sr_e.get(ch, {}).items() if k[0] == 'SR'})
        pr = ts['priors']
        regions, fit_model, alpha = ts['regions'], ts['fit_model'], ts['alpha']
        if linearize_at not in ('tuned', 'start'):
            raise ValueError(f'linearize_at must be tuned or start, not {linearize_at!r}')
        # built at the tuning's start values (its BB-lite sum w^2), then moved to the tuned values (tuning-objective)
        start_over = ts['start_over']
        move = dict(ts['tuned']) if linearize_at == 'tuned' else None
    else:
        e_all = edges or bio.all_edges(samples, open_samples)
        pr = priors or {(r, ch): dict(n=0.15, delta=0.0, placeholder=True) for r in bio.CR_REGIONS for ch in samples}
        regions, fit_model, alpha = bio.CR_REGIONS, 'kinematic-2d', 1.0
    groups = [[ch] for ch in samples] if separate_channels else [list(samples)]
    setups = []
    for chs in groups:
        sub = {ch: samples[ch] for ch in chs}
        if ts is None:
            tune = bio.build_cr_objective(sub, e_all, pr, W)
        else:
            tune = bio.build_cr_objective(sub, e_all, pr, W, regions=regions, fit_model=fit_model, alpha=alpha,
                                          no_prior=ts['no_prior'], start_over=start_over,
                                          fakeD_tilt=ts['fakeD_tilt'], fakeD_win=ts['fakeD_win'])
            if move:
                bio.move_to(tune, move)
            names = set(bm.PARAMETERS) | {nm.name for nm in tune.norms}
            tune.fitted = [n for n in ts['fitted'] if n in names]
            unknown = [n for n in ts['fitted'] if n not in names]
            if unknown and not separate_channels:
                raise ValueError(f'the tuning fitted parameters this objective does not have: {unknown}')
        sr, masks = bio.build_sr_objective({ch: samples[ch]['SR'] for ch in chs}, e_all, tune, W)
        setups.append(dict(channel=joint_label(chs), tune=tune, sr=sr, sr_mask=masks))
        print(f'  {joint_label(chs)}: tuning bins in the fit {[int(m.sum()) for m in tune.mask.values()]}; SR bins '
              f'{[int(m.sum()) for m in masks.values()]}')
    print('propagating')
    # nu_nonres gets its NP when the tuning fitted it; fixed in the tuning (trim, user 2026-12-26) it has none
    bound = bt.BOUND_PARAMS if ts is None or 'nu_nonres' in ts['tuned'] else ()
    if nu_sigma is not None and not bound:
        raise ValueError('nu_sigma: nu_nonres is fixed in this tuning, it has no NP')
    prop = bt.propagate(setups, model, bound=bound,
                        bound_sigma=None if nu_sigma is None else {'nu_nonres': float(nu_sigma)})
    nps = bt.eigen_nps(prop, model)
    out_dir = out_dir or os.path.join(ROOT, 'BBbkg_weights')
    out_json = os.path.join(out_dir, f'bbbar_c_nps_{tag}.json')
    out_csv = out_json.replace('.json', '_yields.csv')
    binning = {ch: {f'{r}_{k}{x}': [np.asarray(v).tolist() for v in e] for (r, k, x), e in es.items()}
               for ch, es in e_all.items()}
    tinfo = {}
    if ts is not None:
        tinfo = dict(tuning=tuning if isinstance(tuning, str) else '(dict)', fit_model=fit_model,
                     pd_form=ts['pd_form'], tuning_fixed=ts['fixed'], linearize_at=linearize_at,
                     fakeD_tilt=bool(ts['fakeD_tilt']), fakeD_win=bool(ts['fakeD_win']), pv_up=bool(ts['pv_up']))
    config = dict(channels=list(samples), setups=[st['channel'] for st in setups],
                  joint_channels=not separate_channels, tuning_regions=list(regions),
                  variables=list(bio.VARIABLES), binning=binning,
                  binning_rule=('control regions: the tuning JSON binning; SR: ' if ts is not None else '') +
                               'Part A auto_cr_bins (quantiles 0.1-99.9 %, steps 0.5 / 0.1, 20 x 20, overflow '
                               'folded), open-cut BCS candidates', **tinfo,
                  d_window=bio.D_WINDOW, d_sidebands=bio.D_SIDEBANDS, sr_min_expected=bio.SR_MIN_MC,
                  fitted=list(setups[0]['tune'].fitted) if setups else [], mc_scale=bio.MC_SCALE,
                  mc_statistics='Barlow-Beeston-lite', fake_tracks_width=bio.FAKE_TRACKS_WIDTH,
                  continuum_priors={f'{r}|{c}': v for (r, c), v in pr.items()},
                  nu_nonres_np=dict(decision='nu-np (2026-12-17)',
                                    sigma_from='--nu-sigma' if nu_sigma is not None else 'linear Fisher')
                  if bound else None,
                  **(extra_config or {}))
    bt.write_np_outputs(prop, nps, model, out_json, out_csv, config=config, date=datetime.date.today().isoformat())
    print(f'wrote {out_json} and {out_csv}')
    summ = summary(prop, nps)
    with pd.option_context('display.width', 200, 'display.float_format', '{:.4g}'.format):
        print(summ.to_string(index=False))
        print(f'c eigen-NPs kept: {len(nps["c_nps"])} ({100 * nps["kept_fraction"]:.2f} % of the whitened variance); '
              f'named NPs: {len(nps["named_nps"])}; parameter NPs: {len(nps["par_nps"])}')
        print('remainder (yield, relative):', json.dumps({k: round(v['sigma_rel'], 6) for k, v in nps['remainder'].items()}))
        for st in prop['setups']:
            print(f'tuned-parameter sigma ({st["channel"]}):',
                  {n: round(float(np.sqrt(st['C'][i, i])), 4) for i, n in enumerate(st['fitted'])})
            b = st.get('bound')
            for n in (b['names'] if b else ()):
                big = sorted(((m, x / np.sqrt(st['C'][st['fitted'].index(m), st['fitted'].index(m)]))
                              for m, x in b['dtheta'][n].items() if m in st['fitted']), key=lambda q: -abs(q[1]))[:4]
                print(f'{n} NP ({st["channel"]}): linear sigma {b["sigma_linear"][n]:.3f}, used {b["sigma"][n]:.3f} '
                      f'(shift {b["dtheta"][n][n]:+.3f}); largest refits in units of their sigma: '
                      + ', '.join(f'{m} {x:+.2f}' for m, x in big))
            if b and validate:
                vb = bt.validate_bound(prop, setups, setup_index=prop['setups'].index(st))
                print(f'{", ".join(b["names"])} NP validation (full refit vs linear), setup {st["channel"]}:')
                print(vb.to_string(index=False))
                vb.to_csv(out_json.replace('.json', f'_validation_nu_{st["channel"]}.csv'), index=False)
        for i in range(len(setups)) if validate else ():
            v = bt.validate_refits(prop, setups, model, n_sources=validate, setup_index=i)
            print(f'validation, setup {setups[i]["channel"]}:')
            print(v.to_string(index=False))
            v.to_csv(out_json.replace('.json', f'_validation_{setups[i]["channel"]}.csv'), index=False)
    return prop, nps, summ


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
                                parameter_block_pct=np.nan, nu_nonres_np_pct=np.nan, n_bins=0))
                continue
            c_block = np.sqrt((D.sum(axis=0) ** 2).sum()) / nom
            g = Jp.sum(axis=0)
            par_block = np.sqrt(g @ st['C'] @ g) / nom
            nu_np = 0.0
            for npd in nps['par_nps']:
                if npd['channel'] == st['channel'] and npd.get('held'):
                    nu_np = np.hypot(nu_np, sum(bt.par_delta(d, st, npd)[m].sum()
                                                for (tn, _), d in st['terms'].items() if tn == tname) / nom)
            out.append(dict(channel=st['channel'], term=tname, comb_hadB_yield=nom, c_block_pct=100 * c_block,
                            parameter_block_pct=100 * par_block, nu_nonres_np_pct=100 * nu_np, n_bins=int(m.sum())))
    return pd.DataFrame(out)


def load_all(args, model_table, with_data=False):
    """Loads every region of every channel: (samples, open samples, data) {channel: {region: ...}}."""
    import uproot
    import utilities as util
    samples, opens, data = {}, {}, {}
    for ch in args.channels:
        print(f'channel {ch}: loading')
        samples[ch], opens[ch], data[ch] = {}, {}, {}
        for r in getattr(args, 'regions', bio.CR_REGIONS) + (('SR',) if getattr(args, 'with_sr', True) else ()):
            samples[ch][r], opens[ch][r], data[ch][r] = bio.samples_of(
                r, ch, args.runs, args.samples_dir, args.wc_dir, util, uproot, model_table,
                data_binning=not args.no_data_binning, with_data=with_data,
                slim_columns=getattr(args, 'slim_columns', False))
    return samples, opens, data, util


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tuning', required=True,
                    help='the nominal tuning JSON of 5_BBbkg_tuning.py (BBbkg_weights/bbbar_tuning_<tag>.json): '
                         'fit model, regions, channels, runs, control-region binning, continuum priors and free '
                         'parameters are taken from it (5b-align)')
    ap.add_argument('--samples-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples')
    ap.add_argument('--wc-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples/MC16rd/4S_{run}_deimos_1')
    ap.add_argument('--no-data-binning', action='store_true', help='automatic binning from MC only')
    ap.add_argument('--tag', default=None, help='default: the tuning tag (bbbar_tuning_<tag>.json)')
    ap.add_argument('--validate', type=int, default=3, help='full nonlinear refits per setup (0: none)')
    ap.add_argument('--linearize-at', default='tuned', choices=('tuned', 'start'),
                    help="linearization point: the tuning's fitted values (default, 5b-relin) or the start values")
    ap.add_argument('--nu-sigma', type=float, default=None,
                    help='sigma of the nu_nonres parameter NP (default: linear, from the Fisher with nu_nonres; '
                         'nu-np): e.g. 0.90, the spread in the V1 toys of 2026-12-17')
    args = ap.parse_args(argv)
    ts = bio.tuning_settings(args.tuning)
    if ts['dplus_up']:                               # before the loading (b6-dplus-diag: a study tuning)
        raise SystemExit(f'{args.tuning} fits the study factor {bm.DPUP_PARAM} (--dplus-up): not for the M5 '
                         'propagation')
    args.channels, args.runs, args.regions = ts['channels'], ts['runs'], ts['regions']
    args.separate_channels = not ts['joint_channels']
    base = os.path.basename(args.tuning)
    tag = args.tag or (base[len('bbbar_tuning_'):-len('.json')] if base.startswith('bbbar_tuning_') else
                       os.path.splitext(base)[0]) + ('_start' if args.linearize_at == 'start' and not args.tag else '')
    print(f'tuning {args.tuning}: fit model {ts["fit_model"]}, p*_D form {ts["pd_form"]}, regions {ts["regions"]}, '
          f'channels {ts["channels"]}, runs {ts["runs"]}, {len(ts["fitted"])} fitted'
          + (' (nu_nonres held, own NP)' if 'nu_nonres' in ts['tuned'] else ' (nu_nonres fixed in the tuning, no NP)'))
    import utilities as util
    bio.check_comb_cut(ts, util)                    # the CRs are loaded at the current cut (b5-settings)
    model_table = bm.ModelTable()
    samples, opens, _, util = load_all(args, model_table)
    run_pipeline(samples, tag, args.validate, model_table, extra_config=dict(
                     runs=args.runs, mu_eff_table=ts['mu_eff_table'], lepton_twophoton=ts['lepton_twophoton']),
                 open_samples=opens, separate_channels=args.separate_channels, tuning=args.tuning,
                 linearize_at=args.linearize_at, nu_sigma=args.nu_sigma)


if __name__ == '__main__':
    main()
