"""M5 driver: propagate the uncertainties of the decay-line corrections c through the linearized BBbar tuning
into eigen-NPs for the SR comb + hadB templates (step B1 model code, point M5; docs/B1_MODEL_CODE_REVIEW.md,
section 3.5: decisions M5.1-M5.5 of 2026-12-02 and the addendum of 2026-12-03).

Run by the analyst on the ntuples (Belle II rule: data and MC are not passed to agents):

    python3 scripts/5a_continuum_priors.py                      # once per region cut (stored, reused)
    python3 scripts/5b_BBbkg_c_propagation.py --channels e mu --runs run1 run2 --validate 0

Per lepton channel (one tuning fit each, as today):
  1. loads CC-comb (MC_<ch>_comb / Data_<ch>_comb, lgb_comb -> BCS on the stored probabilities), WC-comb
     (B0_wc_<ch>, BDT evaluated, lgb_comb -> BCS) and the SR (MC_<ch>_loose, BDT evaluated, lgb_tight -> BCS, MC
     only), as the plotting notebooks do; PID corrections in every region (user, 2026-12-03); MC x 0.25;
     run1 + run2;
  2. binning (addendum 1): Part A's automatic rule (bbbar_fit.auto_edges) per region from the BCS candidates of
     its tree without a BDT cut, data and MC together (SR: MC only), D_M window and D_M sidebands separately;
     events beyond the edges in the edge bins. The binning is written to the outputs;
  3. the tuning objective (addendum 3): in CC-comb and WC-comb the BBbar model weights every BB event whose B
     decays are known (comb: both B; hadB, signal and normalization modes, other signal: their one B; fakeL: the
     D's B; fakeD: the lepton's B; bkg_other_TDTl must be empty, a classification check), all qq events (B0_isContinuumEvent == 1) get the
     continuum prior of their region (from 5a_continuum_priors.py), BB fakeTracks a 20 % prior, BB fakeD a free
     normalization per region fitted with the region's D_M sidebands; Barlow-Beeston-lite MC statistics
     (addendum 2); all M2 parameters but nu_nonres; in the SR the model acts on comb + hadB only;
  4. linearizes at the start values (Asimov), propagates every M4 source, decomposes, writes
     BBbkg_weights/bbbar_c_nps_<tag>.json and <tag>_yields.csv (aggregated numbers only; may be committed);
  5. with --validate N: N full nonlinear refits with shifted c per channel.

Needs: uproot, numpy, pandas, lightgbm.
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

MC_SCALE = 0.25                   # MC luminosity is 4x data
PID_COL = 'total_PIDweight'
BASE_COL = 'm5_base_weight'
D_WINDOW = '1.855 < D_M < 1.885'
D_SIDEBANDS = '(D_M < 1.85) or (1.9 < D_M)'
VARIABLES = ('B0_recMissM2', 'p_D_l')
SR_MIN_MC = 10                    # M5's SR bin rule: total expected events (all MC, base weights) >= 10
CR_REGIONS = ('CC-comb', 'WC-comb')
CHARGE = {'CC-comb': 'CC', 'WC-comb': 'WC', 'SR': 'CC', 'WC-tight': 'WC'}
FAKE_TRACKS_WIDTH = 0.20          # addendum 3 (user, 2026-12-03)
PRIORS_JSON = os.path.join(ROOT, 'BBbkg_weights', 'continuum_priors.json')
QQ_COL = 'B0_isContinuumEvent'


# ------------------------------------------------------------------------------------------------
# loading (on the analyst's machine)
# ------------------------------------------------------------------------------------------------
def _load(paths, tree, util, uproot):
    return uproot.concatenate([f'{p}:{tree}' for p in paths], library='pd', cut=util.offline_cut,
                              filter_branch=lambda b: b.name in util.all_relevant_variables)


def region_cut(region, util):
    return util.lgb_tight if region in ('SR', 'WC-tight') else util.lgb_comb


def load_region(region, run, ch, args, util, uproot, data=False):
    """(selected, open) candidates of one region, run and channel: the region's cut -> BCS, and BCS without a
    BDT cut (the reference sample of the automatic binning). MC gets BASE_COL; data None for the SR."""
    bdt_file = os.path.join(args.samples_dir, f'4S_{run}_deimos_BDT_{ch}_3.root')
    if region == 'CC-comb':
        df = _load([bdt_file], f'{"Data" if data else "MC"}_{ch}_comb', util, uproot)
        util.add_derived_variables([df])
        lib, kw = None, {}
    elif region == 'WC-comb':
        paths = ([os.path.join(args.samples_dir, 'Data', f'4S_{run}_deimos_1.root')] if data else
                 sorted(glob.glob(os.path.join(args.wc_dir.format(run=run), '*.root'))))
        df = _load(paths, f'B0_wc_{ch}', util, uproot)
        util.add_derived_variables([df])
        lib, kw = 'lgbm', dict(model='multiclass')
    elif region == 'SR':
        if data:
            return None, None                                  # blind
        df = _load([bdt_file], f'MC_{ch}_loose', util, uproot)
        lib, kw = 'lgbm', dict(model='multiclass')
    else:
        raise ValueError(region)
    sel = util.apply_mva_bcs(df, util.training_variables, region_cut(region, util), library=lib, **kw)
    opn = util.apply_mva_bcs(df, util.training_variables, 'ell_p>0', library=None)
    if not data:                                               # the open sample stays unweighted (binning only)
        # PID corrections in every region, the SR included (user, 2026-12-03)
        sel = util.apply_pid_corrections(df=sel, run=run, channel=ch, corr_col_name=PID_COL)
        sel[BASE_COL] = sel[PID_COL].to_numpy(dtype=float) * MC_SCALE
    return sel, opn


def samples_of(region, ch, args, util, uproot, model):
    """Classified MC samples {component: DataFrame} of a region (every component classified with both sides) and
    the open reference candidates (MC and, outside the SR, data) for the binning."""
    mc, opn = [], []
    for run in args.runs:
        s, o = load_region(region, run, ch, args, util, uproot)
        mc.append(s)
        opn.append(o[list(VARIABLES) + ['D_M']])
        if region != 'SR' and not args.no_data_binning:
            _, od = load_region(region, run, ch, args, util, uproot, data=True)
            opn.append(od[list(VARIABLES) + ['D_M']])
    df = pd.concat(mc, ignore_index=True)
    samples = util.classify_mc_dict(df, ch, template=False)
    scope = {comp: ('D', 'ell') for comp in samples if comp != 'bkg_continuum'} if region != 'SR' else None
    bm.classify_samples(samples, model, scope=scope)
    return samples, pd.concat(opn, ignore_index=True)


def read_continuum_priors(path, util, channels, regions=CR_REGIONS, placeholder=None):
    """{(region, channel): entry} from 5a_continuum_priors.py, checked against the regions' current cuts."""
    doc = json.load(open(path)) if os.path.exists(path) else {'entries': {}}
    out = {}
    for region in regions:
        cut = ' '.join(str(region_cut(region, util)).split())
        for ch in channels:
            e = doc['entries'].get(f'{region}|{ch}')
            if e is not None and ' '.join(str(e['selection']).split()) == cut:
                out[(region, ch)] = e
            elif placeholder is not None:
                print(f'WARNING: no continuum prior for {region} {ch} at the cut {cut}: placeholder width {placeholder}')
                out[(region, ch)] = dict(n=placeholder, delta=0.0, selection=cut, placeholder=True)
            else:
                raise SystemExit(f'no continuum prior for {region} {ch} at the current cut {cut} in {path}: run '
                                 f'scripts/5a_continuum_priors.py (or pass --continuum-placeholder WIDTH)')
    return out


# ------------------------------------------------------------------------------------------------
# objectives (testable without the ntuples)
# ------------------------------------------------------------------------------------------------
def cr_assignment(comp, df):
    """[(sub-frame, sides, group)] of one component of a control region (addendum 3); sides None = fixed."""
    qq = df[QQ_COL].to_numpy() == 1 if QQ_COL in df else np.full(len(df), comp == 'bkg_continuum')
    out = []
    if qq.any():
        out.append((df[qq], None, 'qq'))
    bb = df[~qq]
    if not len(bb):
        return out
    if comp == 'bkg_fakeTracks':
        out.append((bb, None, 'fakeTracks'))
    elif comp == 'bkg_combinatorial':
        out.append((bb, ('D', 'ell'), 'model'))
    elif comp == 'bkg_fakeD':
        out.append((bb, ('ell',), 'fakeD'))
    elif comp == 'bkg_fakeL':
        out.append((bb, ('D',), 'model'))
    elif comp == 'bkg_other_TDTl':
        # a check category that must be empty (user, 2026-12-03); run_pipeline stops before this is reached
        raise ValueError(f'bkg_other_TDTl has {len(df)} candidates: the truth classification is incomplete')
    else:                                                       # hadB, signal and normalization modes, other signal
        out.append((bb, ('D',), 'model'))
    return out


def build_cr_objective(ch, samples_by_region, edges, priors, W):
    """The tuning objective of one channel: per CC-comb / WC-comb a D_M-window and a D_M-sideband term."""
    terms, parts, fixed, fixed_w2, raw, norms = [], {}, {}, {}, {}, []
    for region in CR_REGIONS:
        s = samples_by_region[region]
        for kind, cut in (('win', D_WINDOW), ('sb', D_SIDEBANDS)):
            t = bf.Term(f'{region}_{kind}_{ch}', region, VARIABLES, edges[(region, kind)], cut=cut, fold_overflow=True)
            parts[t.name], fixed[t.name], fixed_w2[t.name], raw[t.name] = [], {}, {}, np.zeros(t.n_bins)
            for comp, df in s.items():
                if df is None or not len(df):
                    continue
                for sub, sides, group in cr_assignment(comp, df):
                    g = f'{group}_{region}' if group in ('qq', 'fakeD') else group
                    if sides is None or any(f'{x}_m_class' not in sub for x in sides):
                        h, w2, rr = bf.histogram(t, sub, BASE_COL)
                        fixed[t.name][g] = fixed[t.name].get(g, 0) + h
                        fixed_w2[t.name][g] = fixed_w2[t.name].get(g, 0) + w2
                    else:
                        p = bf.make_part(t, sub, BASE_COL, comp, sides, g)
                        parts[t.name].append(p)
                        rr = np.bincount(p.bins, minlength=t.n_bins).astype(float)
                    raw[t.name] += rr
            terms.append(t)
        pr = priors[(region, ch)]
        norms.append(bf.Norm(f'norm_fakeD_{region}_{ch}', (f'fakeD_{region}',), 'free'))
        norms.append(bf.Norm(f'theta_qq_{region}_{ch}', (f'qq_{region}',), 'normsys', width=float(pr['n']),
                             shape=float(pr.get('delta', 0.0) or 0.0)))
    norms.append(bf.Norm(f'theta_fakeTracks_{ch}', ('fakeTracks',), 'normsys', width=FAKE_TRACKS_WIDTH))
    return bf.Objective(terms, parts, fixed, W, raw_mc=raw, min_mc=1, norms=norms, fixed_w2=fixed_w2)


def build_sr_objective(ch, sr_samples, edges, tune, W):
    """The SR terms (D_M window and sidebands): the model on comb + hadB only; the rest fixed (statistics)."""
    terms, parts, fixed, masks = [], {}, {}, {}
    for kind, cut in (('win', D_WINDOW), ('sb', D_SIDEBANDS)):
        t = bf.Term(f'SR_{kind}_{ch}', 'SR', VARIABLES, edges[('SR', kind)], cut=cut, fold_overflow=True)
        parts[t.name] = bf.make_parts(t, sr_samples, BASE_COL)
        fixed[t.name], _ = bf.fixed_histogram(t, sr_samples, BASE_COL)
        total = fixed[t.name].copy()
        for p in parts[t.name]:
            np.add.at(total, p.bins, p.base)
        masks[t.name] = total >= SR_MIN_MC
        terms.append(t)
    sr = bf.Objective(terms, parts, fixed, W, min_mc=0, fitted=tune.fitted, theta0=tune.theta0, mc_stat=False)
    return sr, masks


def run_pipeline(samples, tag, validate=0, model_table=None, out_dir=None, extra_config=None, edges=None,
                 priors=None, open_samples=None):
    """Steps 2-5 on classified samples {channel: {region: {component: DataFrame}}} (with BASE_COL, D_M and the fit
    variables). edges: {channel: {(region, 'win'|'sb'): edges}}; default: Part A's rule on open_samples
    {channel: {region: DataFrame}} or, without them, on the samples themselves. priors: {(region, channel):
    {'n', 'delta', ...}}; default a placeholder width 0.15. Separate from the loading so that it is tested."""
    bad = {(ch, r): len(s[r]['bkg_other_TDTl']) for ch, s in samples.items() for r in s
           if s[r].get('bkg_other_TDTl') is not None and len(s[r]['bkg_other_TDTl'])}
    if bad:                                    # must be empty: a check of the classification (user, 2026-12-03)
        raise SystemExit(f'bkg_other_TDTl is not empty {bad}: the truth classification misses some candidates; '
                         f'fix utilities.classify_mc_dict before running M5')
    model_table = model_table or bm.ModelTable()
    W = bm.ModelWeights(model_table)
    model = bt.SourceModel(None, None, model_table, components_json=bt.COMMON_JSON)
    setups, all_edges = [], {}
    for ch, s in samples.items():
        e = (edges or {}).get(ch)
        if e is None:
            e = {}
            for region in CR_REGIONS + ('SR',):
                ref = (open_samples or {}).get(ch, {}).get(region)
                frames = [ref] if ref is not None else [d for d in s[region].values() if d is not None and len(d)]
                for kind, cut in (('win', D_WINDOW), ('sb', D_SIDEBANDS)):
                    e[(region, kind)] = bf.auto_edges([f.query(cut) for f in frames], VARIABLES)
        all_edges[ch] = e
        pr = priors or {(r, ch): dict(n=0.15, delta=0.0, placeholder=True) for r in CR_REGIONS}
        tune = build_cr_objective(ch, s, e, pr, W)
        sr, masks = build_sr_objective(ch, s['SR'], e, tune, W)
        setups.append(dict(channel=ch, tune=tune, sr=sr, sr_mask=masks))
        print(f'  {ch}: tuning bins in the fit {[int(m.sum()) for m in tune.mask.values()]}; SR bins '
              f'{[int(m.sum()) for m in masks.values()]}')
    print('propagating')
    prop = bt.propagate(setups, model)
    nps = bt.eigen_nps(prop, model)
    out_dir = out_dir or os.path.join(ROOT, 'BBbkg_weights')
    out_json = os.path.join(out_dir, f'bbbar_c_nps_{tag}.json')
    out_csv = out_json.replace('.json', '_yields.csv')
    binning = {ch: {f'{r}_{k}': [np.asarray(x).tolist() for x in v] for (r, k), v in e.items()}
               for ch, e in all_edges.items()}
    config = dict(channels=list(samples), tuning_regions=list(CR_REGIONS), variables=list(VARIABLES),
                  binning=binning, binning_rule='Part A auto_cr_bins (quantiles 0.1-99.9 %, steps 0.5 / 0.1, '
                                               '20 x 20, overflow folded), open-cut BCS candidates',
                  d_window=D_WINDOW, d_sidebands=D_SIDEBANDS, sr_min_expected=SR_MIN_MC,
                  fitted=list(setups[0]['tune'].fitted) if setups else [], mc_scale=MC_SCALE,
                  mc_statistics='Barlow-Beeston-lite', fake_tracks_width=FAKE_TRACKS_WIDTH,
                  continuum_priors={f'{r}|{c}': v for (r, c), v in (priors or {}).items()},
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
        for i in range(len(setups)) if validate else ():
            v = bt.validate_refits(prop, setups, model, n_sources=validate, setup_index=i)
            print(f'validation, channel {setups[i]["channel"]}:')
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
    ap.add_argument('--priors', default=PRIORS_JSON, help='continuum priors of 5a_continuum_priors.py')
    ap.add_argument('--continuum-placeholder', type=float, default=None,
                    help='use this width where no stored continuum prior matches the cut (otherwise stop)')
    ap.add_argument('--no-data-binning', action='store_true', help='automatic binning from MC only')
    ap.add_argument('--tag', default='kinematic-2d_CC+WC_run1+run2')
    ap.add_argument('--validate', type=int, default=3, help='full nonlinear refits per channel (0: none)')
    args = ap.parse_args(argv)
    import uproot
    import utilities as util

    model_table = bm.ModelTable()
    priors = read_continuum_priors(args.priors, util, args.channels, placeholder=args.continuum_placeholder)
    samples, opens = {}, {}
    for ch in args.channels:
        print(f'channel {ch}: loading')
        samples[ch], opens[ch] = {}, {}
        for r in CR_REGIONS + ('SR',):
            samples[ch][r], opens[ch][r] = samples_of(r, ch, args, util, uproot, model_table)
    run_pipeline(samples, args.tag, args.validate, model_table, extra_config=dict(runs=args.runs),
                 priors=priors, open_samples=opens)


if __name__ == '__main__':
    main()
