"""Skeleton step 2 (SKELETON, sr-templates, 2026-12-11): the SR templates of comb + hadB after the BBbar tuning, with
one up/down variation per BBbar nuisance, for the SR fit (step B10; docs/BBBAR_FIT.md, section 7.4).

Inputs (all made by the analyst's runs):
  * the nominal tuning JSON (5_BBbkg_tuning.py, p*_D form mx) and the alternative one (form bins, same run);
  * the M5 NP JSON of 5b_BBbkg_c_propagation.py made with --tuning <nominal>;
  * the SR MC candidates per channel, classified (bbbar_io.samples_of), with bbbar_io.BASE_COL.

Templates (per channel, D_M interval, component):
  * nominal  = histogram of base x w_t, w_t the tuned weight (bbbar_model.tuned_weights, SR: comb + hadB);
  * c eigen-NPs, named NPs, parameter NPs (5b): dw from bbbar_toys.event_factors is linear at the 5b linearization
    point theta_0; it is applied relative to that point's weight w_0: delta = base x w_t x dw / w_0. Since 5b-relin
    (2026-12-12) theta_0 is the tuned point, w_0 = w_t and delta = base x dw; NP files made with --linearize-at start
    keep the relative form;
  * bbbar_pd_form: delta = base x (w(bins) - w(mx)) (bbbar_model.pd_form_shift);
  * the 5b remainder per SR term as one yield normsys (both components).
All variations linear and symmetric: up = nominal + delta, down = nominal - delta (M5 convention).

Binning and conventions as the SR fit code (scripts/tools/fitting.py, create_templates_new): np.histogram2d over
(B0_recMissM2, p_D_l), no overflow folding; window 1.855 < D_M < 1.885 on utilities.MM2_bins_sr x p_D_l_bins_sr,
sidebands D_M < 1.85 or 1.9 < D_M on MM2_bins_sb x p_D_l_bins_sb; arrays of shape (n_MissM2, n_p_D_l).

Outputs: <out>/bbbar_sr_templates_<tag>.npz (arrays: '<term>|<component>|nominal', '|sumw2', '|delta|<np>'),
<tag>.json (meta, inputs, binning, NP list, normsys) and <tag>_summary.csv (per term, component, NP: nominal yield,
delta yield, rel). `pyhf_samples` builds pyhf sample dicts from them.
"""
import datetime
import json
import os

import numpy as np
import pandas as pd

import bbbar_io as bio
import bbbar_model as bm
import bbbar_toys as bt

COMPONENTS = ('bkg_combinatorial', 'bkg_hadronicB_secondaryL')
SR_CUTS = {'win': '1.855 < D_M < 1.885', 'sb': 'D_M < 1.85 or 1.9 < D_M'}   # as fitting.create_templates_new
AXES = ('B0_recMissM2', 'p_D_l')


def sr_binning(util):
    """{'win': (MissM2 edges, p_D_l edges), 'sb': (...)} of the SR fit (utilities)."""
    return {'win': (np.asarray(util.MM2_bins_sr, float), np.asarray(util.p_D_l_bins_sr, float)),
            'sb': (np.asarray(util.MM2_bins_sb, float), np.asarray(util.p_D_l_bins_sb, float))}


def _hist(df, w, edges):
    h, _, _ = np.histogram2d(df[AXES[0]].to_numpy(float), df[AXES[1]].to_numpy(float), bins=edges, weights=w)
    return h


def _doc(x):
    return json.load(open(x)) if isinstance(x, str) else x


def check_inputs(nominal, alternative, np_doc):
    """The three inputs belong together: the NP JSON was made from the nominal tuning (same fit model, p*_D form and
    file name), the nominal is form mx and the alternative another form of the same run (pd_form_shift checks the
    rest)."""
    cn = nominal['config']
    meta = np_doc['meta']['config']
    if meta.get('fit_model') != cn.get('fit_model') or meta.get('pd_form') != cn.get('pd_form'):
        raise ValueError(f"the NP JSON was made with fit model {meta.get('fit_model')}, form {meta.get('pd_form')}; "
                         f"the nominal tuning has {cn.get('fit_model')}, {cn.get('pd_form')} (rerun 5b --tuning)")
    if cn.get('pd_form') != 'mx':
        raise ValueError(f"the nominal tuning has p*_D form {cn.get('pd_form')}, not mx (B4-mx-nominal)")
    if alternative['config'].get('pd_form') == cn.get('pd_form'):
        raise ValueError('the alternative tuning has the same p*_D form as the nominal')
    if len(np_doc['setups']) != 1:
        raise ValueError('one joint tuning setup expected in the NP JSON (M6.3)')


def build_templates(sr_samples, nominal, alternative, np_doc, model_table, source_model, util):
    """sr_samples {channel: {component: DataFrame}} (classified, BASE_COL). nominal / alternative: tuning JSONs (path
    or dict); np_doc: bbbar_toys.load_np_outputs result (loaded with source_model, the bbbar_toys.SourceModel);
    model_table: bbbar_model.ModelTable. Returns (arrays {key: ndarray}, info dict, summary DataFrame)."""
    nominal, alternative = _doc(nominal), _doc(alternative)
    check_inputs(nominal, alternative, np_doc)
    W = bm.ModelWeights(model_table)
    st = np_doc['setups'][0]
    label, theta0 = st['channel'], st['theta0']
    np_names = [n['name'] for n in np_doc['named_nps'] + np_doc['c_nps'] + np_doc['par_nps']]
    all_nps = np_names + [bm.PD_FORM_NP]
    edges = sr_binning(util)
    arrays, rows, normsys, terms = {}, [], {}, {}
    for ch, comps in sr_samples.items():
        for kind, cut in SR_CUTS.items():
            term = bio.term_name('SR', kind, ch)
            terms[term] = dict(channel=ch, interval=kind, cut=cut, edges=[e.tolist() for e in edges[kind]])
            rem = np_doc['remainder'].get(f'{label}:{term}')
            if rem is not None:
                normsys.setdefault('bbbar_c_remainder_' + term, {})[term] = float(rem['sigma_rel'])
            for comp in COMPONENTS:
                df = comps.get(comp)
                key = f'{term}|{comp}'
                if df is None or not len(df):
                    continue
                sub = df.query(cut)
                if not len(sub):
                    continue
                one = {comp: sub.copy()}
                bm.tuned_weights(one, nominal, 'SR', ch, model=model_table, column='w_t')
                bm.pd_form_shift(one, nominal, alternative, 'SR', ch, model=model_table)
                s1 = one[comp]
                base = s1[bio.BASE_COL].to_numpy(float)
                wt = s1['w_t'].to_numpy(float)
                w0 = W.event_weight(s1, theta0, sides=bm.sr_sides(comp))
                rel_scale = np.divide(wt, w0, out=np.zeros_like(wt), where=w0 > 0)
                nom = _hist(s1, base * wt, edges[kind])
                arrays[f'{key}|nominal'] = nom
                arrays[f'{key}|sumw2'] = _hist(s1, (base * wt) ** 2, edges[kind])
                f = bt.event_factors(s1, comp, label, np_doc, source_model, W)
                for n in np_names:
                    d = _hist(s1, base * rel_scale * f[f'dw_{n}'].to_numpy(float), edges[kind])
                    arrays[f'{key}|delta|{n}'] = d
                arrays[f'{key}|delta|{bm.PD_FORM_NP}'] = _hist(s1, base * s1['BB_dw_pd_form'].to_numpy(float),
                                                               edges[kind])
                y = float(nom.sum())
                for n in all_nps:
                    dy = float(arrays[f'{key}|delta|{n}'].sum())
                    rows.append(dict(term=term, component=comp, np=n, nominal=y, delta=dy,
                                     rel=dy / y if y else np.nan,
                                     shape_rel=float(np.abs(arrays[f'{key}|delta|{n}']).sum()) / y if y else np.nan))
    info = dict(terms=terms, nps=all_nps, normsys=normsys, components=list(COMPONENTS), setup=label,
                axes=list(AXES))
    return arrays, info, pd.DataFrame(rows)


def write_templates(arrays, info, summary, tag, out_dir, inputs):
    """npz + JSON + summary CSV (see the module docstring)."""
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, f'bbbar_sr_templates_{tag}')
    np.savez_compressed(base + '.npz', **{k: v.astype(np.float64) for k, v in arrays.items()})
    meta = dict(written_by='scripts/7_BBbkg_sr_templates.py', date=datetime.date.today().isoformat(),
                decisions='docs/BBBAR_FIT.md, section 7.4; docs/DECISIONS_LOG.md, sr-templates',
                convention='up = nominal + delta, down = nominal - delta (linear, symmetric); arrays (n_MissM2, '
                           'n_p_D_l) as np.histogram2d, no overflow; 5b NPs applied relative to the 5b '
                           'linearization weight (= the tuned weight since 5b-relin)',
                inputs=inputs)
    with open(base + '.json', 'w') as f:
        json.dump(dict(meta=meta, **info), f, indent=1)
    summary.to_csv(base + '_summary.csv', index=False)
    return base


def read_templates(base):
    """(arrays, info) from write_templates' files (base path without extension)."""
    with np.load(base + '.npz') as z:
        arrays = {k: z[k] for k in z.files}
    return arrays, json.load(open(base + '.json'))


def pyhf_samples(arrays, info, term, mask=None, min_rel=0.0):
    """pyhf sample dicts of comb + hadB in one SR term: data = nominal, a staterror from sumw2, one histosys per NP
    (hi = nominal + delta, lo = nominal - delta; NPs whose |delta| sum is below min_rel of the yield are left out)
    and the remainder normsys. mask: bool array of the term's shape (the SR fit's bin selection), default all."""
    out = []
    for comp in info['components']:
        key = f'{term}|{comp}'
        if f'{key}|nominal' not in arrays:
            continue
        nom = arrays[f'{key}|nominal']
        m = np.ones(nom.shape, bool) if mask is None else np.asarray(mask, bool)
        n = nom[m]
        mods = [dict(name=f'staterror_{term}', type='staterror', data=np.sqrt(arrays[f'{key}|sumw2'][m]).tolist())]
        y = n.sum()
        for npn in info['nps']:
            d = arrays[f'{key}|delta|{npn}'][m]
            if y > 0 and np.abs(d).sum() < min_rel * y:
                continue
            mods.append(dict(name=npn, type='histosys',
                             data=dict(hi_data=(n + d).tolist(), lo_data=(n - d).tolist())))
        for name, per in info['normsys'].items():
            if term in per:
                mods.append(dict(name=name, type='normsys', data=dict(hi=1 + per[term], lo=1 - per[term])))
        out.append(dict(name=comp, data=n.tolist(), modifiers=mods))
    return out
