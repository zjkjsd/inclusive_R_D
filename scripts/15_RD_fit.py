"""Step B10 f (b10-joint-fit, user 2026-12-26; b10-nosplit, user 2026-12-30): the fit of R(D*) and R(D+) in three steps, on Asimov data. Model and method: scripts/tools/rd_fit.py and docs/details/BBBAR_FIT.md, section 7.5.

Run by the analyst after script 7, on its template files (no ntuples; a few minutes):

    python3 scripts/15_RD_fit.py --templates BBbkg_weights/bbbar_sr_templates_<tag>

Step 1, stage veto: D* veto region + D_M sidebands, R(D*) (the result for the working group). Step 2, stage full: SR and D* veto region
without the cut on deltaM between them + sidebands, R(D+), with R(D*) constrained to the world average: a cross-check that does not use the
slow pi0. Step 3, stage joint: SR + D* veto region + sidebands, R(D+) and R(D*), the main result. Default: all. The shape and yield of the fake D come from the sidebands, bin by bin (b10-fakeD-shape, user 2026-12-27); this
needs template files with the same bins in the window and the sidebands (script 7 since 2026-12-27). ONLY ASIMOV DATA: the script
reads no data, neither of the SR nor of the D* veto region.

For every stage it prints and writes
  * the expected errors of R(D*) (and R(D+)) and what they are made of, and the correlations;
  * the other parameters: expected error, for the constrained ones relative to their prior (small = measured by this fit);
  * tests with other true values: Asimov data with R(D+) and R(D*) 15 % above the nominal values, fitted with the same model
    (must return them), and with the D(*) tau nu parts of the backgrounds held at the nominal rates (the bias this would give);
    step 2 also with the true R(D*) at the world average while the constraint stays at the nominal value;
  * the D l nu and D* l nu decays inside comb, hadB, fake D and fake leptons (b10-linked-test, user 2026-12-30): the errors if these
    parts follow the fitted yields mu_Dlnu and mu_Dstlnu, and the bias of the nominal fit, where they do not, if one of these decays is
    5 % more frequent everywhere.

--asimov-from BASE --tag NAME: also fits Asimov data made from a second template file of script 7 with the nominal model and gives
the shift of R(D+) and R(D*), e.g. templates with every MC event weighted by (1 + eps)^nMC_K_L (Part C, step C1).

Outputs: BBbkg_weights/rdfit_<tag>.json, _parameters.csv, _samples.csv (every sample with its modifiers), _correlation_<stage>.csv,
_fakeD.csv (the free factors of the fake D, one per bin; they are not in the other tables),
and the report Notebooks/Plotting/plots/rd_fit/rdfit_<tag>.pdf (setup, samples, templates, modifiers, results, pulls and impacts,
correlation matrix, projections; scripts/tools/rd_fit_plots.py); rdfit_<tag>_cabinetry.pdf: the standard figures of cabinetry. --workspace DIR also writes the pyhf workspaces (large, do not commit).

Needs: numpy, pandas, pyhf, matplotlib; cabinetry for its figures.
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
import rd_fit_plots as rp         # noqa: E402

OUT_DIR = os.path.join(ROOT, 'BBbkg_weights')
PLOT_DIR = os.path.join(ROOT, 'Notebooks', 'Plotting', 'plots', 'rd_fit')
SHIFT = 1.15                                      # true values of the tests, relative to the nominal ones
LINKED_SHIFT = 1.05                               # true rate of D l nu or D* l nu in linked_test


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
    if 'RDst_WA' in model.names:                  # the true R(D*) is the world average, the constraint stays at the nominal value
        r, i = model.fit(model.expected(model.point(RDst_WA=rf.wa_point()))), model.index('mu_RD')
        rows.append(dict(shifted='RDst_WA', model='nominal', parameter='mu_RD', truth=1.0, value=float(r['value'][i]), error=float(r['error'][i]),
                         valid=r['valid']))
    return rows


def linked_test(arrays, info, stage, qq_width, model):
    """The D l nu and D* l nu parts of the backgrounds linked to the fitted yields (they are not in the nominal fit): {error: {result: error
    of the linked fit}, shift: {yield: {result: shift of the nominal fit when the decay is LINKED_SHIFT more frequent everywhere}}, valid}."""
    linked, names = rf.Model(rf.build_spec(arrays, info, stage, qq_width, follow=tuple(btp.PARTS))[0]), rf.RESULT[stage]
    err = np.sqrt(np.diag(linked.expected_cov()))
    out = dict(truth=LINKED_SHIFT, error={n: float(err[linked.index(n)]) for n in names}, shift={}, valid=True)
    for y in ('mu_Dlnu', 'mu_Dstlnu'):
        r = model.fit(linked.expected(linked.point(**{y: LINKED_SHIFT})))
        out['shift'][y] = {n: float(r['value'][model.index(n)] - 1) for n in names + (y,)}
        out['valid'] &= r['valid']
    return out


def alternative_fit(arrays, info, groups, model, names):
    """{name: value, error, shift from 1 (all relative to the nominal rate)} of the fit of Asimov data made from other templates."""
    r = model.fit(rf.data_from(arrays, info, groups, model))
    out = {n: dict(value=float(r['value'][model.index(n)]), error=float(r['error'][model.index(n)])) for n in names}
    for n, d in out.items():
        d['shift'] = d['value'] - 1
    return dict(out, valid=r['valid'], nll=r['nll'])


def run_stage(arrays, info, stage, qq_width, workspace_dir=None, alternative=None):
    """(result dict, parameter table, rd_fit_plots.stage_info) of a stage on Asimov data. alternative: arrays of a second template
    file (--asimov-from)."""
    channels, groups = rf.build_spec(arrays, info, stage, qq_width)
    model = rf.Model(channels)
    names = rf.RESULT[stage]
    print(f'\n=== step {rf.STEP[stage]}, stage {stage}: {", ".join(model.order)}; {len(model.delta)} bins, {len(model.names)} parameters '
          f'({int(model.free.sum())} free, {int(model.shape.sum())} of them the fake D per bin)')
    budget = rf.error_budget(model, names)
    fit = model.fit(model.expected(model.start))
    st = rp.stage_info(arrays, info, stage, qq_width, channels, groups, model, fit)
    err, corr = st['err'], st['corr']
    tab = pd.DataFrame(dict(stage=stage, parameter=model.names, free=model.free, value=fit['value'], error=err,
                            **{f'corr_{n}': corr[model.index(n)] for n in names},
                            **{f'impact_{n}': rp.impacts(st, n) for n in names}))[~model.shape]
    if not fit['valid']:
        print('WARNING: the fit of the Asimov data is not valid')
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
    if stage == 'full':
        print(f'RDst_WA: the true R(D*) is the world average {rf.RDST_WA[0]:.3f}, the constraint stays at {rf.R_SM["mu_RDst"]} +- {rf.RDST_WA[1]}')
    linked = linked_test(arrays, info, stage, qq_width, model)
    print('D l nu and D* l nu in the backgrounds linked to the fitted yields:' + ('' if linked['valid'] else '  FIT NOT VALID'))
    for n in names:
        print(f'    {n}: error {100 * budget[n]["total"]:.2f} % not linked (nominal), {100 * linked["error"][n]:.2f} % linked; shift of the nominal fit if '
              + ', '.join(f'{y} is {100 * (LINKED_SHIFT - 1):.0f} % higher everywhere {100 * d[n]:+.2f} %' for y, d in linked['shift'].items()))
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
    res = dict(channels=model.order, bins=len(model.delta), fit=dict(valid=fit['valid'], nll=fit['nll']), budget=budget, shifted=shifts, linked=linked,
               expected={n: dict(value=rf.R_SM[n], error=rf.R_SM[n] * budget[n]['total']) for n in names})
    if other:
        res['asimov_from'] = other
    if len(names) == 2:
        res['correlation'] = float(corr[model.index(names[0]), model.index(names[1])])
    return res, tab, st


def run(arrays, info, qq_width, tag, stages=tuple(rf.STAGES), out_dir=None, plot_dir=None, inputs=None, workspace_dir=None,
        alternative=None):
    """Everything after the loading (tested on synthetic templates)."""
    alternative = rf.add_full(alternative, info)[0] if alternative is not None else None
    arrays, info = rf.add_full(arrays, info)
    print(f'BBbar NPs in the fit: {len(info["nps"]) + 1}; continuum yield errors: '
          + ', '.join(f'{ch} {100 * w:.1f} %' for ch, w in qq_width.items()))
    res, tabs, info_ = {}, [], {}
    for stage in stages:
        res[stage], tab, info_[stage] = run_stage(arrays, info, stage, qq_width, workspace_dir, alternative)
        tabs.append(tab)
    base = os.path.join(out_dir or OUT_DIR, f'rdfit_{tag}')
    doc = dict(meta=dict(written_by='scripts/15_RD_fit.py', date=datetime.date.today().isoformat(), data='Asimov only', inputs=inputs or {},
                         sizes=rf.SIZES, world_average_RDst=rf.RDST_WA, qq_width=qq_width, min_events=rf.MIN_EVENTS, nps=info['nps']), stages=res)
    with open(base + '.json', 'w') as f:
        json.dump(doc, f, indent=1)
    pd.concat(tabs, ignore_index=True).to_csv(base + '_parameters.csv', index=False)
    for stage, st in info_.items():
        k = [n for n, shape in zip(st['model'].names, st['model'].shape) if not shape]
        pd.DataFrame(st['corr'], st['model'].names, st['model'].names).loc[k, k].round(4).to_csv(f'{base}_correlation_{stage}.csv')
    pd.concat([rp.shape_table(arrays, info, st).assign(stage=stage) for stage, st in info_.items()]).to_csv(base + '_fakeD.csv', index=False, float_format='%.6g')
    pd.concat([st['samples'].assign(stage=stage) for stage, st in info_.items()]).to_csv(base + '_samples.csv', index=False, float_format='%.6g')
    plots = os.path.join(plot_dir or PLOT_DIR, f'rdfit_{tag}.pdf')
    contents = rp.write_report(plots, arrays, info, info_, res, dict(doc['meta'], templates=(inputs or {}).get('templates', '?')))
    print(f'\nwrote {base}.json, _parameters.csv, _samples.csv, _correlation_<stage>.csv, _fakeD.csv and the report {plots} ({len(contents) + 1} pages)')
    try:
        import cabinetry  # noqa: F401
    except ImportError:
        print('cabinetry is not installed here: its figures are not made')
    else:
        extra = plots[:-len('.pdf')] + '_cabinetry.pdf'
        print(f'wrote {extra} ({rp.write_cabinetry(extra, info_)} pages: modifier_grid, data_mc, pulls, correlation_matrix)')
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
