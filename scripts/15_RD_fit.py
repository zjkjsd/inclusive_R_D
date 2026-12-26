"""Step B10 f (b10-joint-fit, user 2026-12-26): the fit of R(D*) in the D* veto region and of R(D+) and R(D*) in the SR and the
D* veto region together, on Asimov data. Model and method: scripts/tools/rd_fit.py and docs/BBBAR_FIT.md, section 7.5.

Run by the analyst after script 7, on its template files (no ntuples; a few minutes):

    python3 scripts/15_RD_fit.py --templates BBbkg_weights/bbbar_sr_templates_<tag>

Stage veto: D* veto region + D_M sidebands, R(D*) (the result for the working group). Stage joint: SR + D* veto region + sidebands,
R(D+) and R(D*). Default: both. ONLY ASIMOV DATA: the script reads no data, neither of the SR nor of the D* veto region.

For every stage it prints and writes
  * the expected errors of R(D*) (and R(D+)) and what they are made of, and the correlations;
  * the other parameters: expected error, for the constrained ones relative to their prior (small = measured by this fit);
  * tests with other true values: Asimov data with R(D+) and R(D*) 15 % above the nominal values, fitted with the same model
    (must return them), and with the D(*) tau nu parts of the backgrounds held at the nominal rates (the bias this would give).

--asimov-from BASE --tag NAME: also fits Asimov data made from a second template file of script 7 with the nominal model and gives
the shift of R(D+) and R(D*), e.g. templates with every MC event weighted by (1 + eps)^nMC_K_L (Part C, step C1).

Outputs: BBbkg_weights/rdfit_<tag>.json, _parameters.csv, Notebooks/Plotting/plots/rd_fit/rdfit_<tag>.pdf (expected MissM2 and
p_D_l per region). --workspace DIR also writes the pyhf workspaces (large, do not commit).

Needs: numpy, pandas, pyhf, iminuit, matplotlib.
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
import bbbar_templates as btp     # noqa: E402
import rd_fit as rf               # noqa: E402

OUT_DIR = os.path.join(ROOT, 'BBbkg_weights')
PLOT_DIR = os.path.join(ROOT, 'Notebooks', 'Plotting', 'plots', 'rd_fit')
SHIFT = 1.15                                      # true values of the tests, relative to the nominal ones


def shifted_fits(arrays, info, stage, qq_width, model):
    """[{truth, model, value, error, valid}]: fits of Asimov data with the rates at SHIFT, with the nominal model and with the
    D(*) tau nu parts of the backgrounds held at the nominal rates."""
    rows = []
    names = rf.RESULT[stage]
    fixed = rf.Model(rf.build_spec(arrays, info, stage, qq_width, follow=())[0])
    for n in names:
        data = model.expected(model.point(**{n: SHIFT}))
        for lab, m in (('nominal', model), ('parts at the nominal rates', fixed)):
            r = m.fit(data)
            for q in names:
                i = m.index(q)
                rows.append(dict(shifted=n, model=lab, parameter=q, truth=SHIFT if q == n else 1.0, value=float(r['value'][i]),
                                 error=float(r['error'][i]), valid=r['valid']))
    return rows


def alternative_fit(arrays, info, groups, model, names):
    """{name: value, error, shift from 1 (all relative to the nominal rate)} of the fit of Asimov data made from other templates."""
    r = model.fit(rf.data_from(arrays, info, groups, model))
    out = {n: dict(value=float(r['value'][model.index(n)]), error=float(r['error'][model.index(n)])) for n in names}
    for n, d in out.items():
        d['shift'] = d['value'] - 1
    return dict(out, valid=r['valid'], nll=r['nll'])


def run_stage(arrays, info, stage, qq_width, workspace_dir=None, alternative=None):
    """(result dict, parameter table) of a stage on Asimov data. alternative: arrays of a second template file (--asimov-from)."""
    channels, groups = rf.build_spec(arrays, info, stage, qq_width)
    model = rf.Model(channels)
    names = rf.RESULT[stage]
    print(f'\n=== stage {stage}: {", ".join(model.order)}; {len(model.delta)} bins, {len(model.names)} parameters '
          f'({int(model.free.sum())} free)')
    budget = rf.error_budget(model, names)
    cov = model.expected_cov()
    err = np.sqrt(np.diag(cov))
    corr = cov / np.outer(err, err)
    tab = pd.DataFrame(dict(stage=stage, parameter=model.names, free=model.free, error=err,
                            **{f'corr_{n}': corr[model.index(n)] for n in names}))
    for n in names:
        lab = {'mu_RD': 'R(D+)', 'mu_RDst': 'R(D*)'}[n]
        b = budget[n]
        print(f'{lab} = {rf.R_SM[n]:.3f} +- {rf.R_SM[n] * b["total"]:.4f} (expected, {100 * b["total"]:.1f} %), made of:')
        for k, v in b.items():
            if k != 'total':
                print(f'    {k:40s} {100 * v:5.1f} %')
    if len(names) == 2:
        print(f'correlation of R(D+) and R(D*): {corr[model.index(names[0]), model.index(names[1])]:+.2f}')
    print('parameters (error: relative for the free yields, in units of the prior width for the others):')
    print(tab.drop(columns='stage').round(3).to_string(index=False))
    shifts = shifted_fits(arrays, info, stage, qq_width, model)
    print(f'Asimov data with one rate at {SHIFT} x its nominal value:')
    print(pd.DataFrame(shifts).round(4).to_string(index=False))
    other = alternative_fit(alternative, info, groups, model, names) if alternative is not None else None
    if other:
        print('Asimov data from the other templates (relative to the nominal rates): '
              + ', '.join(f'{n} {100 * other[n]["shift"]:+.1f} % (error {100 * other[n]["error"]:.1f} %)' for n in names)
              + ('' if other['valid'] else '  FIT NOT VALID'))
    if workspace_dir:
        os.makedirs(workspace_dir, exist_ok=True)
        lam = model.expected(model.start)
        path = os.path.join(workspace_dir, f'rdfit_{stage}_workspace.json')
        with open(path, 'w') as f:
            json.dump(rf.workspace(channels, {c: lam[model.slices[c]] for c in model.order}, stage), f)
        print(f'wrote {path} (do not commit)')
    res = dict(channels=model.order, bins=len(model.delta), budget=budget, shifted=shifts,
               expected={n: dict(value=rf.R_SM[n], error=rf.R_SM[n] * budget[n]['total']) for n in names})
    if other:
        res['asimov_from'] = other
    if len(names) == 2:
        res['correlation'] = float(corr[model.index(names[0]), model.index(names[1])])
    return res, tab


def make_plots(arrays, info, path):
    """Expected MissM2 and p_D_l of every region, stacked by component (the template bins, before the fit bins are merged)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    show = [('comb + hadB', btp.COMPONENTS), ('fake D', ('bkg_fakeD',)),
            ('fake lepton, fake tracks, continuum', ('bkg_fakeL', 'bkg_fakeTracks', 'bkg_continuum')),
            (r'$D^{\ast\ast}\ell\nu$, gap, $D^{\ast\ast}\tau\nu$', (btp.DSS_NARROW, btp.DSS_BROAD, btp.GAP, rf.DSSTAU)),
            (r'$D\ell\nu$', (r'$D\ell\nu$',)), (r'$D^\ast\ell\nu$', (r'$D^\ast\ell\nu$',)),
            (r'$D^\ast\tau\nu$', (r'$D^\ast\tau\nu$',)), (r'$D\tau\nu$', (r'$D\tau\nu$',))]
    colors = ['#8c8c8c', '#c9b458', '#7fb3a8', '#9b7fb8', '#6fa3d8', '#2f5f9e', '#e08a3c', '#c0392b']
    title = {btp.VETO: r'$D^\ast$ veto region', 'SR': 'SR'}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with PdfPages(path) as pdf:
        for region, kind in rf.STAGES['joint']:
            terms = [t for t, d in info['terms'].items() if d['region'] == region and d['interval'] == kind]
            fig, axes = plt.subplots(len(terms), 2, figsize=(11, 8.5), squeeze=False)
            for row, t in zip(axes, terms):
                edges = info['terms'][t]['edges']
                for ax, k, lab in zip(row, (0, 1), (r'$M^2_{miss}$ [GeV$^2$]', r'$|p^\ast_D| + |p^\ast_\ell|$ [GeV]')):
                    e = np.asarray(edges[k])
                    bottom = np.zeros(len(e) - 1)
                    for (name, comps), color in zip(show, colors):
                        h = sum((btp.template(arrays, t, c)[0].sum(axis=1 - k) for c in comps
                                 if f'{t}|{c}|weights|none' in arrays), np.zeros(len(e) - 1))
                        ax.bar(e[:-1], h, np.diff(e), bottom=bottom, align='edge', color=color, label=name)
                        bottom = bottom + h
                    ax.set_xlabel(lab)
                    ax.set_ylabel('expected events per bin')
                    ax.set_xlim(e[0], e[-1])
                    ax.set_title(f'{title[region]}, {r"$D_M$ window" if kind == "win" else r"$D_M$ sidebands"}, '
                                 f'{"e" if t.endswith("_e") else chr(956)}', fontsize=10)
            h, l = axes[0][0].get_legend_handles_labels()
            fig.legend(h[::-1], l[::-1], loc='lower center', ncol=4, fontsize=9, frameon=False)
            fig.suptitle('Expected from MC, no data', fontsize=11)
            fig.tight_layout(rect=(0, 0.07, 1, 0.98))
            pdf.savefig(fig)
            plt.close(fig)


def run(arrays, info, qq_width, tag, stages=tuple(rf.STAGES), out_dir=None, plot_dir=None, inputs=None, workspace_dir=None,
        alternative=None):
    """Everything after the loading (tested on synthetic templates)."""
    print(f'BBbar NPs in the fit: {len(info["nps"]) + 1}; continuum yield errors: '
          + ', '.join(f'{ch} {100 * w:.1f} %' for ch, w in qq_width.items()))
    res, tabs = {}, []
    for stage in stages:
        res[stage], tab = run_stage(arrays, info, stage, qq_width, workspace_dir, alternative)
        tabs.append(tab)
    base = os.path.join(out_dir or OUT_DIR, f'rdfit_{tag}')
    doc = dict(meta=dict(written_by='scripts/15_RD_fit.py', date=datetime.date.today().isoformat(), data='Asimov only', inputs=inputs or {},
                         sizes=rf.SIZES, qq_width=qq_width, min_events=rf.MIN_EVENTS, nps=info['nps']), stages=res)
    with open(base + '.json', 'w') as f:
        json.dump(doc, f, indent=1)
    pd.concat(tabs, ignore_index=True).to_csv(base + '_parameters.csv', index=False)
    plots = os.path.join(plot_dir or PLOT_DIR, f'rdfit_{tag}.pdf')
    make_plots(arrays, info, plots)
    print(f'\nwrote {base}.json, _parameters.csv and {plots}')
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--templates', required=True, help="script 7's template files, path without extension (or the .npz file)")
    ap.add_argument('--stages', nargs='+', default=list(rf.STAGES), choices=list(rf.STAGES))
    ap.add_argument('--priors', default=bio.PRIORS_JSON, help='continuum priors of 5a')
    ap.add_argument('--tag', default=None, help='default: the tag of the template files')
    ap.add_argument('--asimov-from', default=None, metavar='BASE', help='a second template file of script 7: also fit Asimov data '
                    'made from it with the nominal model and give the shift of the results (use --tag)')
    ap.add_argument('--workspace', default=None, metavar='DIR', help='also write the pyhf workspaces there (large)')
    args = ap.parse_args(argv)
    strip = lambda p: p[:-len('.npz')] if p.endswith('.npz') else p
    base = strip(args.templates)
    second = strip(args.asimov_from) if args.asimov_from else None
    for b in filter(None, (base, second)):
        if not os.path.exists(b + '.npz'):
            raise SystemExit(f'{b}.npz not found: run script 7 first')
    if second and not args.tag:
        raise SystemExit('--asimov-from needs --tag, so that the nominal result is not overwritten')
    arrays, info, qq_width = rf.read_inputs(base, args.priors)
    name = os.path.basename(base)
    tag = args.tag or (name[len('bbbar_sr_templates_'):] if name.startswith('bbbar_sr_templates_') else name)
    run(arrays, info, qq_width, tag, stages=args.stages, inputs=dict(templates=name, priors=os.path.basename(args.priors),
        asimov_from=second and os.path.basename(second)), workspace_dir=args.workspace,
        alternative=btp.read_templates(second)[0] if second else None)


if __name__ == '__main__':
    main()
