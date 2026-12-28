"""Step B7 (cutscan, 2026-12-12; transfer term b7-transfer, 2026-12-21): scan candidate CC-comb cuts (Use B) on MC
only: per cut the expected sigma_B / B of the SR comb + hadB window yield after the tuning (parameter block and c
block), the composition distance D(CC-comb at the cut, SR) and the transfer term u x D (method and what is left out:
scripts/tools/bbbar_cutscan.py; docs/details/PART_B_PLAN.md, section 9).

Run by the analyst (Belle II rule: MC is not passed to agents; no data is read):

    python3 scripts/9_BBbkg_cut_scan.py --tuning BBbkg_weights/bbbar_tuning_<tag>_mx.json \\
        --fakeD 0.15 --continuum 0.5 --comb 0.3 0.4 0.5 0.6 0.7 --sig-max none 0.3 --sig-min none 0.05

Every grid point is a cut over the four BDT outputs, 'fakeD_prob<F and continuum_prob<C and combinatorial_prob>K'
plus optionally 'sig_prob>s' and / or 'sig_prob<S' ('none' in --sig-min / --sig-max = no cut on that side; list it
with the values, so the scan decides whether a sig_prob cut helps; cutscan-sig, 2026-12-12), plus by default the SR
veto 'and not (lgb_tight)' (a candidate that passes the SR cut never enters a CR; removes nothing for K >= 0.48;
--no-sr-veto drops it). The cut is applied to CC-comb and WC-comb alike, each followed by the BCS. The CC candidates
are read from the raw MC trees B0_<ch> (as WC-comb reads B0_wc_<ch>), the BDT is evaluated once, the PID corrections
are applied once; the SR is fixed (lgb_tight -> BCS). Channels and runs come from the tuning. Include the current cut
(0.15, 0.5, 0.5, no sig_prob cut) in the grid as the reference: there the scan's D must agree with
csv_output/bbbar_composition_distances.csv (printed). The choice is made on MC only (the expected sigma;
CC-comb data are not looked at, AGREED). Outputs: BBbkg_weights/bbbar_cutscan_<tag>.csv (per cut and channel:
thresholds, the full cut string, B_SR, sigma_par, sigma_c, sigma_tot, D with its MC error per class set, transfer =
u x D, target_linear, target_quadrature, CR bins, MC yields) and .json (meta).

u and the combination only enter after the scan: another choice needs no ntuples,

    python3 scripts/9_BBbkg_cut_scan.py --from-csv BBbkg_weights/bbbar_cutscan_<tag>.csv [more parts] --u 0.96 \\
        --combine quadrature

(prints the ranking, writes nothing; several files = parts of one grid, run in parallel with --tag). The chosen
cut string goes into scripts/tools/bbbar_settings.json ('comb_cut'; step 5, b5-settings).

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
REFERENCE_D = os.path.join(ROOT, 'csv_output', 'bbbar_composition_distances.csv')
U = 0.96                    # u of V4, e + mu, CC-comb -> WC-comb (0.96 +- 0.14; user 2026-12-22, b7-transfer)
TREES = {'CC-comb': 'B0_{ch}', 'WC-comb': 'B0_wc_{ch}'}


def _opt_float(v):
    return None if str(v).lower() in ('none', 'no', '-') else float(v)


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


def u_of(values, channels):
    """--u: one number for all channels, or one per channel in the tuning's order (e mu)."""
    if len(values) == 1:
        return float(values[0])
    if len(values) != len(channels):
        raise SystemExit(f'--u: give one number or one per channel {list(channels)}')
    return dict(zip(channels, map(float, values)))


def report(tab, u, combine, class_set=bcs.CLASS_SET, reference=None):
    """Print the ranking of the cuts (all channels) and the best cut per criterion; reference: the distances table
    to compare D at the current cut (0.15, 0.5, 0.5) with."""
    ok = tab[(tab['channel'] == 'all') & tab['sigma_tot'].notna()]
    if not len(ok):
        print('no cut could be evaluated')
        return
    target = f'target_{combine}'
    labs = [c for c in ('fakeD_max', 'continuum_max', 'comb_min', 'sig_min', 'sig_max') if c in ok]
    cols = labs + ['sigma_tot', f'D_{class_set}', f'D_err_{class_set}', 'transfer', 'target_quadrature', 'target_linear']
    with pd.option_context('display.width', 200, 'display.float_format', '{:.4g}'.format, 'display.max_rows', None):
        print(f'all channels, sorted by {target} (u = {u}, D over the class set {class_set}):')
        print(ok.sort_values(target)[cols].to_string(index=False))
        for name, r in bcs.best_cuts(tab).items():
            print(f"smallest {name}: {r[name]:.4g} at {r['cut']}")
        if reference is None or not os.path.exists(reference):
            return
        ref = pd.read_csv(reference)
        at = tab['sigma_tot'].notna()
        for c, v in (('fakeD_max', 0.15), ('continuum_max', 0.5), ('comb_min', 0.5)):
            at &= tab[c] == v
        at &= tab['sig_min'].isna() & tab['sig_max'].isna()
        for _, r in tab[at].iterrows():
            q = ref[(ref['view'] == 'both') & (ref['class_set'] == class_set) & (ref['channel'] == r['channel'])
                    & (ref['x'] == 'SR') & (ref['y'] == 'CC-comb')]
            if len(q):
                print(f"check at the current cut, {r['channel']}: D = {r[f'D_{class_set}']:.4f} +- "
                      f"{r[f'D_err_{class_set}']:.4f}, step B2 table {q['D'].iloc[0]:.4f}")


def run(make_cr_samples, cuts, sr_samples, tuning, tag, out_dir=OUT_DIR, model_table=None, extra_meta=None, u=U,
        combine='quadrature'):
    """Everything after the loading (tested on synthetic samples)."""
    model_table = model_table or bm.ModelTable()
    doc = json.load(open(tuning)) if isinstance(tuning, str) else tuning
    settings = bio.tuning_settings(doc)
    if settings['dplus_up']:                         # b6-dplus-diag: a study tuning, not for the M5 / SR use (review)
        raise ValueError(f'the tuning fits the study factor {bm.DPUP_PARAM} (--dplus-up): not for the cut scan')
    tuned = {k: v['value'] for k, v in doc['parameters'].items()}
    source = bt.SourceModel(None, None, model_table, components_json=bt.COMMON_JSON)
    tab = bcs.scan(make_cr_samples, cuts, sr_samples, settings, tuned, model_table, source)
    if 'sigma_tot' in tab and tab['sigma_tot'].notna().any():
        tab = bcs.add_target(tab, u)
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, f'bbbar_cutscan_{tag}')
    tab.to_csv(base + '.csv', index=False)
    meta = dict(written_by='scripts/9_BBbkg_cut_scan.py', date=datetime.date.today().isoformat(),
                tuning=tuning if isinstance(tuning, str) else '(dict)', fit_model=settings['fit_model'],
                pd_form=settings['pd_form'], regions=list(settings['regions']), cut_template=bcs.CUT_TEMPLATE,
                sig_templates=[bcs.SIG_MIN_TEMPLATE, bcs.SIG_MAX_TEMPLATE], sr_veto=bcs.SR_VETO_TEMPLATE,
                asimov_point='nominal tuned values', binning='automatic rule on MC only, per cut',
                transfer=dict(u=u, class_set=bcs.CLASS_SET, combine=combine, decision='b7-transfer, b6-dplus-run '
                              '(user 2026-12-21)', D='bbbar_model.distance definition (B2.6) at every cut'),
                left_out='continuum priors of the nominal tuning (rerun 5a at the chosen cut); luminosity scaling (I8)',
                cuts=[c for _, c in cuts], **(extra_meta or {}))
    with open(base + '.json', 'w') as f:
        json.dump(meta, f, indent=1)
    print(f'wrote {base}.csv and .json')
    if 'target_linear' in tab:
        report(tab, u, combine, reference=REFERENCE_D)
    bad = tab[tab['error'].fillna('') != ''] if 'error' in tab else tab.iloc[:0]
    for _, r in bad.iterrows():
        print(f"FAILED {r['cut']}: {r['error']}")
    return tab


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tuning', help='nominal tuning JSON (settings and Asimov point); needed for a scan')
    ap.add_argument('--from-csv', nargs='+', help='no scan: rank the cuts of finished scan CSVs with --u, --combine')
    ap.add_argument('--u', nargs='+', type=float, default=[U],
                    help='transfer coefficient, sigma_transfer = u x D: one number, or one per channel (e mu)')
    ap.add_argument('--combine', choices=bcs.COMBINE, default='quadrature',
                    help='how sigma_B/B and u x D combine for the ranking (both are written)')
    ap.add_argument('--fakeD', nargs='+', type=float, default=[0.15], help='fakeD_prob < values')
    ap.add_argument('--continuum', nargs='+', type=float, default=[0.5], help='continuum_prob < values')
    ap.add_argument('--comb', nargs='+', type=float, default=[0.3, 0.4, 0.5, 0.6, 0.7],
                    help='combinatorial_prob > values')
    ap.add_argument('--sig-max', nargs='+', type=_opt_float, default=[None],
                    help="sig_prob < values; 'none' = no upper sig_prob cut (cutscan-sig: list 'none' with the "
                         "values so the scan says whether the cut helps)")
    ap.add_argument('--sig-min', nargs='+', type=_opt_float, default=[None],
                    help="sig_prob > values; 'none' = no lower sig_prob cut")
    ap.add_argument('--no-sr-veto', action='store_true',
                    help="drop the default 'and not (lgb_tight)' (the SR candidates never enter a CR)")
    ap.add_argument('--extra', default='', help="optional extra conjunction")
    ap.add_argument('--samples-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples')
    ap.add_argument('--mc-dir', default='/home/belle/zhangboy/inclusive_R_D/Samples/MC16rd/4S_{run}_deimos_1')
    ap.add_argument('--max-files', type=int, default=None, help='MC files per run (quick test)')
    ap.add_argument('--tag', default=None, help='default: the tuning tag')
    args = ap.parse_args(argv)
    if args.from_csv:
        tab = pd.concat([pd.read_csv(p) for p in args.from_csv], ignore_index=True)
        tab = tab.drop_duplicates(['cut', 'channel'], ignore_index=True)
        u = u_of(args.u, [c for c in ('e', 'mu') if c in set(tab['channel'])])
        report(bcs.add_target(tab, u), u, args.combine, reference=REFERENCE_D)
        return
    if not args.tuning:
        ap.error('--tuning is needed for a scan (or --from-csv)')
    import uproot
    import utilities as util
    ts = bio.tuning_settings(args.tuning)
    if ts['dplus_up']:                               # before the loading (b6-dplus-diag)
        raise SystemExit(f'{args.tuning} fits the study factor {bm.DPUP_PARAM} (--dplus-up): not for the cut scan')
    bio.check_lepton_eff(ts, util)
    u = u_of(args.u, ts['channels'])                  # before the loading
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
    cuts = bcs.candidate_cuts(args.fakeD, args.continuum, args.comb, args.extra, sig_max=args.sig_max,
                              sig_min=args.sig_min, sr_veto=None if args.no_sr_veto else util.lgb_tight)
    print(f'{len(cuts)} candidate cuts')
    run(make_selector(cands, util, model_table), cuts, sr, args.tuning, tag, model_table=model_table,
        extra_meta=dict(runs=ts['runs'], max_files=args.max_files), u=u, combine=args.combine)


if __name__ == '__main__':
    main()
