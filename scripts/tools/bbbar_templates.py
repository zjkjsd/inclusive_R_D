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
  * the 5b remainder per SR term as one yield normsys (both components);
  * bbbar_missm2_low, bbbar_missm2_high (b10-tails, user 2026-12-26): +5 % of the candidates below -3.8 GeV^2, +8 % of
    those above 7.7 GeV^2 (bbbar_model.MISSM2_TAILS), rest fixed; two NPs, each shared by e and mu and by comb and hadB;
  * the V4 non-closure u x D(CC-comb, SR) (b10-transfer, b10-templates-run, user 2026-12-26) in two parts:
    bbbar_transfer, delta = base x (w(WC-only tuning) - w(CC-only tuning)) / 2, the measured disagreement (comb and hadB
    move in opposite directions), and bbbar_transfer_yield, one normsys for all terms and both components that completes
    the comb + hadB yield uncertainty of the D_M window, e + mu, to u x D in quadrature.
All variations linear and symmetric: up = nominal + delta, down = nominal - delta (M5 convention).

Binning (template-binning, user 2026-12-13: the automatic rule wherever it applies, the same binning within one
round of tuning): by default ('auto') the SR edges of the 5b NP file (Part A's automatic rule, made by 5b in the same
round as the tuning's control-region edges), per channel and D_M interval, overflow folded into the edge bins as in
5b and the tuning; 'partA' keeps the SR fit code's fixed edges (scripts/tools/fitting.py, create_templates_new:
utilities.MM2_bins_sr x p_D_l_bins_sr, MM2_bins_sb x p_D_l_bins_sb, no overflow). Axes (B0_recMissM2, p_D_l);
window 1.855 < D_M < 1.885, sidebands D_M < 1.85 or 1.9 < D_M; arrays of shape (n_MissM2, n_p_D_l).

The other SR components (signal, normalization, D**, gap, fakeL, fakeD, fakeTracks, continuum; b10-weights, user
2026-12-26) are filled on the same binning with every weight mode of WEIGHT_MODES: none (PID weights only), rates (the
decay-rate corrections c) and tuned (c and the tuned parameters; per component the B decays of bbbar_model.cr_sides).
comb and hadB get none and rates too, for comparison. SR_WEIGHTS is the agreed mode per group; the SR fit can switch it
without the ntuples (`template`, `sr_weights`). D**lnu and the gap get three parameters in the SR fit (`dss_modifiers`;
b10-dss-size, user 2026-12-26).

Outputs: <out>/bbbar_sr_templates_<tag>.npz (arrays: '<term>|<component>|nominal', '|sumw2', '|delta|<np>'; weight modes
'<term>|<component>|weights|<mode>', '|weights_sumw2|<mode>'), <tag>_weights.csv (yields per component and mode),
<tag>.json (meta, inputs, binning, NP list, normsys) and <tag>_summary.csv (per term, component, NP: nominal yield,
delta yield, rel). The files hold all NPs. For the SR fit, `select_nps` keeps the large ones (b10-nps, user 2026-12-26) and
`pyhf_samples` builds pyhf sample dicts.
"""
import datetime
import json
import os

import numpy as np
import pandas as pd

import bbbar_io as bio
import bbbar_model as bm
import bbbar_toys as bt
import bbbar_v4 as bv4

COMPONENTS = ('bkg_combinatorial', 'bkg_hadronicB_secondaryL')
SR_CUTS = {'win': '1.855 < D_M < 1.885', 'sb': 'D_M < 1.85 or 1.9 < D_M'}   # as fitting.create_templates_new
AXES = ('B0_recMissM2', 'p_D_l')


BINNINGS = ('auto', 'partA')
TRANSFER_NP, TRANSFER_YIELD_NP = 'bbbar_transfer', 'bbbar_transfer_yield'
NP_MIN_SIZE = 0.003      # b10-nps (user 2026-12-26): the SR fit keeps the NPs that move at least 0.3 % of a D_M window
TAIL_NPS = {'tail_low': 'bbbar_missm2_low', 'tail_high': 'bbbar_missm2_high'}     # of bbbar_model.MISSM2_TAILS


WEIGHT_MODES = ('none', 'rates', 'tuned')
# b10-weights (user 2026-12-26): the weight mode of each group of SR templates
SR_WEIGHTS = {'comb_hadB': 'tuned', 'decays': 'rates', 'fakeL': 'tuned', 'fakeD': 'tuned'}
UNWEIGHTED = ('bkg_continuum', 'bkg_fakeTracks')         # no model weight in any mode
# b10-dss-size (user 2026-12-26): the uncertainties of D**lnu and the gap in the SR fit, shared by e and mu
DSS_NARROW, DSS_BROAD, GAP = r'$D^{\ast\ast}\ell\nu$_narrow', r'$D^{\ast\ast}\ell\nu$_broad', r'$D\ell\nu$_gap'
DSS_NPS = ('dss_narrow_size', 'dss_broad_gap_size', 'dss_broad_gap_shape')
DSS_NARROW_SIZE, BROAD_GAP_FACTOR = 0.12, 1.86           # HFLAV 2023 (D1, D2*); the prior of r_bg


def weight_group(comp):
    """The group of SR_WEIGHTS of a component; None: never weighted."""
    if comp in COMPONENTS:
        return 'comb_hadB'
    if comp in UNWEIGHTED:
        return None
    return {'bkg_fakeL': 'fakeL', 'bkg_fakeD': 'fakeD'}.get(comp, 'decays')


def sr_weights(**over):
    """SR_WEIGHTS with some groups switched, e.g. sr_weights(fakeL='none', fakeD='rates')."""
    bad = [f'{k}={v}' for k, v in over.items() if k not in SR_WEIGHTS or v not in WEIGHT_MODES]
    if bad:
        raise ValueError(f'unknown SR weights {", ".join(bad)}: groups {list(SR_WEIGHTS)}, modes {list(WEIGHT_MODES)}')
    return dict(SR_WEIGHTS, **over)


def sr_binning(util):
    """{'win': (MissM2 edges, p_D_l edges), 'sb': (...)} of the SR fit (utilities; binning 'partA')."""
    return {'win': (np.asarray(util.MM2_bins_sr, float), np.asarray(util.p_D_l_bins_sr, float)),
            'sb': (np.asarray(util.MM2_bins_sb, float), np.asarray(util.p_D_l_bins_sb, float))}


def np_binning(np_doc, ch):
    """{'win': edges, 'sb': edges} of channel ch from the 5b NP file (binning 'auto'): the SR edges 5b propagated on."""
    b = np_doc['meta']['config']['binning'].get(ch)
    if b is None or 'SR_win' not in b or 'SR_sb' not in b:
        raise ValueError(f'the NP file has no SR binning for channel {ch}')
    out = {}
    for kind in ('win', 'sb'):
        e = b[f'SR_{kind}']
        if len(e) != len(AXES):
            raise ValueError(f'the NP file SR_{kind} binning of {ch} has {len(e)} axes, not {len(AXES)}')
        out[kind] = tuple(np.asarray(x, float) for x in e)
    return out


def _hist(df, w, edges, fold=False):
    """2D histogram over AXES; fold: values outside the edges go to the edge bins (as bbbar_fit.Term with
    fold_overflow), else they are dropped (np.histogram2d)."""
    if not fold:
        h, _, _ = np.histogram2d(df[AXES[0]].to_numpy(float), df[AXES[1]].to_numpy(float), bins=edges, weights=w)
        return h
    idx, ok = [], np.ones(len(df), dtype=bool)
    for v, e in zip(AXES, edges):
        x = df[v].to_numpy(float)
        i = np.searchsorted(e, x, side='right') - 1
        i[x == e[-1]] = len(e) - 2
        idx.append(np.clip(i, 0, len(e) - 2))
        ok &= np.isfinite(x)
    h = np.zeros((len(edges[0]) - 1, len(edges[1]) - 1))
    np.add.at(h, (idx[0][ok], idx[1][ok]), np.asarray(w, float)[ok])
    return h


def _doc(x):
    return json.load(open(x)) if isinstance(x, str) else x


def check_inputs(nominal, alternative, np_doc):
    """The three inputs belong together: the NP JSON was made from the nominal tuning (same fit model, p*_D form and
    fake-D tilt), the nominal is form mx and the alternative another form of the same run (pd_form_shift checks the
    rest)."""
    cn = nominal['config']
    for lab, doc in (('nominal', nominal), ('alternative', alternative)):
        if doc['config'].get('dplus_up'):
            raise ValueError(f'the {lab} tuning fits the study factor {bm.DPUP_PARAM} (--dplus-up, b6-dplus-diag): '
                             'not for the SR templates')
    meta = np_doc['meta']['config']
    if meta.get('fit_model') != cn.get('fit_model') or meta.get('pd_form') != cn.get('pd_form'):
        raise ValueError(f"the NP JSON was made with fit model {meta.get('fit_model')}, form {meta.get('pd_form')}; "
                         f"the nominal tuning has {cn.get('fit_model')}, {cn.get('pd_form')} (rerun 5b --tuning)")
    for k in ('fakeD_tilt', 'fakeD_win', 'pv_up'):         # wcsb-tilt, fdwin, b6-dplus k_pv (absent = off)
        if bool(meta.get(k, False)) != bool(cn.get(k, False)):
            raise ValueError(f"the NP JSON was made with {k} {bool(meta.get(k, False))}, the nominal "
                             f"tuning has {bool(cn.get(k, False))} (rerun 5b --tuning)")
    for k in ('mu_eff_table', 'lepton_twophoton'):          # the lepton ID tables of the MC weights (pid-switch)
        if meta.get(k) != cn.get(k):
            raise ValueError(f'the NP JSON was made with {k} {meta.get(k)}, the nominal tuning has {cn.get(k)} '
                             f'(rerun 5b --tuning)')
    if cn.get('pd_form') != 'mx':
        raise ValueError(f"the nominal tuning has p*_D form {cn.get('pd_form')}, not mx (B4-mx-nominal)")
    if alternative['config'].get('pd_form') == cn.get('pd_form'):
        raise ValueError('the alternative tuning has the same p*_D form as the nominal')
    if len(np_doc['setups']) != 1:
        raise ValueError('one joint tuning setup expected in the NP JSON (M6.3)')


def scan_distance(scan, cut):
    """D(CC-comb, SR), e + mu, all decay classes, of the CC-comb cut `cut` in a cut-scan CSV of script 9."""
    tab = pd.read_csv(scan)
    tab = tab[(tab['channel'] == 'all') & (tab['cut'].map(bio.normalize_cut) == bio.normalize_cut(cut))]
    if len(tab) != 1:
        raise ValueError(f'transfer term: {len(tab)} rows of e + mu with the cut of the tuning in {scan}')
    return float(tab['D_all'].iloc[0])


def read_transfer(nominal, cc, wc, v4, scan):
    """Inputs of the transfer NP (b10-transfer): the CC-only and WC-only tunings (paths; same settings as the nominal joint
    one), u from the V4 verdict made with them, D(CC-comb, SR) from the cut scan. Returns {cc, wc, u, D, size, files}."""
    ts, docs = bio.tuning_settings(_doc(nominal)), (_doc(cc), _doc(wc))
    if bv4.check_pair(*docs) != ('CC-comb', 'WC-comb'):
        raise ValueError('transfer term: the CC-comb-only tuning first, then the WC-comb-only one')
    diff = bv4.setting_differences(ts, bio.tuning_settings(docs[0]))
    if diff:
        raise ValueError(f'transfer term: the nominal tuning and the single-region ones differ in {", ".join(diff)}')
    verdict = _doc(v4)
    used = {r: os.path.basename(f) for r, f in verdict['meta']['tunings'].items()}
    if used != {'CC-comb': os.path.basename(cc), 'WC-comb': os.path.basename(wc)}:
        raise ValueError(f'transfer term: {v4} was made with {used}')
    u, D = bv4.read_u(verdict)[0], scan_distance(scan, ts['comb_cut'])
    return dict(cc=docs[0], wc=docs[1], u=u, D=D, size=u * D,
                files={k: os.path.basename(f) for k, f in (('cc', cc), ('wc', wc), ('v4', v4), ('scan', scan))})


def transfer_sizes(shifts, arrays, terms, size):
    """(half, flat, table) of the transfer term. shifts {'<term>|<component>': (delta CC-only, delta WC-only)}, each
    tuning minus the nominal one. half: relative change of the comb + hadB yield of the window, all channels, for half
    the WC-only - CC-only difference; flat: the yield part that completes it to `size` in quadrature; table: relative
    yield shifts per term, component and tuning (the nominal should lie between the two)."""
    y = {k: float(arrays[f'{k}|nominal'].sum()) for k in shifts}
    win = [k for k in shifts if terms[k.split('|')[0]]['interval'] == 'win']
    half = float(sum(0.5 * (shifts[k][1] - shifts[k][0]).sum() for k in win) / sum(y[k] for k in win))
    table = {k: dict(cc=float(c.sum()) / y[k], wc=float(w.sum()) / y[k]) for k, (c, w) in shifts.items()}
    return half, float(np.sqrt(max(size ** 2 - half ** 2, 0.0))), table


def build_templates(sr_samples, nominal, alternative, np_doc, model_table, source_model, util, binning='auto',
                    transfer=None):
    """binning: 'auto' (the 5b NP file's SR edges, overflow folded; default) or 'partA' (utilities' fixed edges, no
    overflow). sr_samples {channel: {component: DataFrame}} (classified, BASE_COL). nominal / alternative: tuning JSONs (path
    or dict); np_doc: bbbar_toys.load_np_outputs result (loaded with source_model, the bbbar_toys.SourceModel);
    model_table: bbbar_model.ModelTable; transfer: read_transfer's result or None (no transfer NP). Returns (arrays {key: ndarray}, info dict, summary DataFrame)."""
    nominal, alternative = _doc(nominal), _doc(alternative)
    check_inputs(nominal, alternative, np_doc)
    W = bm.ModelWeights(model_table)
    st = np_doc['setups'][0]
    label, theta0 = st['channel'], st['theta0']
    np_names = [n['name'] for n in np_doc['named_nps'] + np_doc['c_nps'] + np_doc['par_nps']]
    all_nps = np_names + [bm.PD_FORM_NP] + [TAIL_NPS[k] for k, *_ in bm.MISSM2_TAILS]
    if binning not in BINNINGS:
        raise ValueError(f'binning must be one of {BINNINGS}, not {binning!r}')
    fold = binning == 'auto'
    arrays, rows, normsys, terms, shifts = {}, [], {}, {}, {}

    def add_rows(key, names):
        (term, comp), nom = key.split('|'), arrays[f'{key}|nominal']
        y = float(nom.sum())
        for n in names:
            d = arrays[f'{key}|delta|{n}']
            rows.append(dict(term=term, component=comp, np=n, nominal=y, delta=float(d.sum()),
                             rel=float(d.sum()) / y if y else np.nan,
                             shape_rel=float(np.abs(d).sum()) / y if y else np.nan))
    for ch, comps in sr_samples.items():
        edges = np_binning(np_doc, ch) if binning == 'auto' else sr_binning(util)
        for kind, cut in SR_CUTS.items():
            term = bio.term_name('SR', kind, ch)
            terms[term] = dict(channel=ch, interval=kind, cut=cut, edges=[e.tolist() for e in edges[kind]],
                               fold_overflow=fold)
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
                nom = _hist(s1, base * wt, edges[kind], fold)
                arrays[f'{key}|nominal'] = nom
                arrays[f'{key}|sumw2'] = _hist(s1, (base * wt) ** 2, edges[kind], fold)
                f = bt.event_factors(s1, comp, label, np_doc, source_model, W)
                for n in np_names:
                    d = _hist(s1, base * rel_scale * f[f'dw_{n}'].to_numpy(float), edges[kind], fold)
                    arrays[f'{key}|delta|{n}'] = d
                arrays[f'{key}|delta|{bm.PD_FORM_NP}'] = _hist(s1, base * s1['BB_dw_pd_form'].to_numpy(float),
                                                               edges[kind], fold)
                m2 = s1[bio.MISSM2].to_numpy(float)
                for k, lo, hi, size in bm.MISSM2_TAILS:
                    arrays[f'{key}|delta|{TAIL_NPS[k]}'] = _hist(s1, size * base * wt * ((m2 > lo) & (m2 < hi)),
                                                                 edges[kind], fold)
                add_rows(key, all_nps)
                if transfer is not None:
                    for k in ('cc', 'wc'):
                        bm.tuned_weights(one, transfer[k], 'SR', ch, model=model_table, column=f'w_{k}')
                    shifts[key] = tuple(_hist(s1, base * (s1[f'w_{k}'].to_numpy(float) - wt), edges[kind], fold)
                                        for k in ('cc', 'wc'))
    info = dict(terms=terms, nps=all_nps, normsys=normsys, components=list(COMPONENTS), setup=label,
                axes=list(AXES), binning=binning)
    if transfer is not None:
        half, flat, table = transfer_sizes(shifts, arrays, terms, transfer['size'])
        for key, (cc, wc) in shifts.items():
            arrays[f'{key}|delta|{TRANSFER_NP}'] = 0.5 * (wc - cc)
            add_rows(key, [TRANSFER_NP])
        if flat > 0:
            normsys[TRANSFER_YIELD_NP] = dict.fromkeys(terms, flat)
        info['nps'] = all_nps + [TRANSFER_NP]
        info['transfer'] = dict({k: transfer[k] for k in ('u', 'D', 'size', 'files') if k in transfer}, half_difference=half,
                                flat=flat, shifts=table)
    return arrays, info, pd.DataFrame(rows)


def weight_mode_templates(sr_samples, nominal, info, model_table):
    """The SR templates of every component in the weight modes (b10-weights): ({key: ndarray}, table). sr_samples as in
    build_templates; info: its result (terms and edges). comb and hadB in mode tuned are the '|nominal' arrays of
    build_templates. table: one row per term and component with the yield of each mode and moved = the fraction of the
    candidates that changes bins between rates and tuned (half the summed shape difference)."""
    nominal, arrays, rows = _doc(nominal), {}, []
    params = {'rates': bm.neutral_params(), 'tuned': nominal}
    for term, t in info['terms'].items():
        ch, edges = t['channel'], [np.asarray(e, float) for e in t['edges']]
        for comp, df in sr_samples[ch].items():
            sub = df.query(t['cut']).copy() if df is not None and len(df) else None
            if sub is None or not len(sub):
                continue
            base, group, y, shapes = sub[bio.BASE_COL].to_numpy(float), weight_group(comp), {}, {}
            for mode in WEIGHT_MODES if group else ('none',):
                w = base
                if mode != 'none':
                    bm.tuned_weights({comp: sub}, params[mode], 'SR', ch, model=model_table, column='w_mode', sr_all=True)
                    w = base * sub['w_mode'].to_numpy(float)
                h = _hist(sub, w, edges, t['fold_overflow'])
                y[mode], shapes[mode] = float(h.sum()), h / h.sum() if h.sum() else h
                if not (mode == 'tuned' and comp in COMPONENTS):
                    arrays[f'{term}|{comp}|weights|{mode}'] = h
                    arrays[f'{term}|{comp}|weights_sumw2|{mode}'] = _hist(sub, w ** 2, edges, t['fold_overflow'])
            rows.append(dict(term=term, component=comp, group=group or '', n_mc=len(sub), used=SR_WEIGHTS.get(group, 'none'),
                             **{m: y.get(m, np.nan) for m in WEIGHT_MODES},
                             moved=0.5 * float(np.abs(shapes['tuned'] - shapes['rates']).sum()) if group else 0.0))
    return arrays, pd.DataFrame(rows)


def template(arrays, term, comp, weights=None):
    """(nominal, sumw2) of a component in a term in the weight mode of its group; weights: sr_weights(...), default
    SR_WEIGHTS."""
    mode = (weights or SR_WEIGHTS).get(weight_group(comp), 'none')
    if comp in COMPONENTS and mode == 'tuned':
        return arrays[f'{term}|{comp}|nominal'], arrays[f'{term}|{comp}|sumw2']
    return arrays[f'{term}|{comp}|weights|{mode}'], arrays[f'{term}|{comp}|weights_sumw2|{mode}']


def write_templates(arrays, info, summary, tag, out_dir, inputs):
    """npz + JSON + summary CSV (see the module docstring)."""
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, f'bbbar_sr_templates_{tag}')
    np.savez_compressed(base + '.npz', **{k: v.astype(np.float64) for k, v in arrays.items()})
    meta = dict(written_by='scripts/7_BBbkg_sr_templates.py', date=datetime.date.today().isoformat(),
                decisions='docs/BBBAR_FIT.md, section 7.4; docs/DECISIONS_LOG.md, sr-templates, b10-transfer, b10-tails',
                convention='up = nominal + delta, down = nominal - delta (linear, symmetric); arrays (n_MissM2, '
                           'n_p_D_l); binning auto = the 5b SR edges with overflow folded, partA = utilities edges without '
                           'overflow (see binning); 5b NPs applied relative to the 5b '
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


def np_sizes(summary):
    """(size, shift) of every NP per term, relative to the comb + hadB yield of the term; DataFrames NP x term. size:
    sum of |delta| over the bins and both components; shift: signed yield change. summary: build_templates' table (or
    its CSV)."""
    s = summary.assign(size=summary['shape_rel'] * summary['nominal'])
    g = s.groupby(['np', 'term'])[['nominal', 'delta', 'size']].sum()
    return (g['size'] / g['nominal']).unstack('term'), (g['delta'] / g['nominal']).unstack('term')


def select_nps(info, summary, min_size=NP_MIN_SIZE):
    """info for the SR fit with the small NPs left out (b10-nps, user 2026-12-26). Kept: the NPs whose size (np_sizes) in the
    D_M window of e or mu is at least min_size. The yield changes of the dropped ones and the 5b remainders are added in
    quadrature, term by term, to the flat transfer NP. The new key 'selection' has min_size, the dropped NPs and, per
    term, their size and yield change in quadrature."""
    size, shift = np_sizes(summary)
    if set(size.index) != set(info['nps']):
        raise ValueError('the summary and the template file have different NPs')
    win = [t for t, d in info['terms'].items() if d['interval'] == 'win' and t in size]
    largest = size[win].max(axis=1)
    dropped = [n for n in info['nps'] if largest[n] < min_size]
    rem = {t: v for name, per in info['normsys'].items() if name != TRANSFER_YIELD_NP for t, v in per.items()}
    flat = info['normsys'].get(TRANSFER_YIELD_NP, {})
    lost = {t: float(np.sqrt((shift.loc[dropped, t] ** 2).sum() + rem.get(t, 0.0) ** 2)) for t in size}
    return dict(info, nps=[n for n in info['nps'] if n not in dropped],
                normsys={TRANSFER_YIELD_NP: {t: float(np.hypot(flat.get(t, 0.0), lost[t])) for t in size}},
                selection=dict(min_size=min_size, dropped=dropped, dropped_yield=lost,
                               dropped_size={t: float(np.sqrt((size.loc[dropped, t] ** 2).sum())) for t in size}))


def dss_modifiers(arrays, term, comp, weights=None, mask=None):
    """The pyhf modifiers of the size and shape of D**lnu and the gap (b10-dss-size), [] for other components:
    dss_narrow_size, +-12 % on narrow D**lnu; dss_broad_gap_size, one log-normal factor 1.86 on broad D**lnu and the gap;
    dss_broad_gap_shape, +1 sigma = broad + gap with the tuned weights (rates, when the decays are switched to tuned),
    scaled to the same broad + gap yield of the term: their mixture and the shape of the gap, no yield."""
    if comp == DSS_NARROW:
        return [dict(name=DSS_NPS[0], type='normsys', data=dict(hi=1 + DSS_NARROW_SIZE, lo=1 - DSS_NARROW_SIZE))]
    if comp not in (DSS_BROAD, GAP):
        return []
    weights = dict(weights or SR_WEIGHTS)
    other = dict(weights, decays='rates' if weights['decays'] == 'tuned' else 'tuned')
    pair = [c for c in (DSS_BROAD, GAP) if f'{term}|{c}|weights|none' in arrays]
    nom, alt = ({c: template(arrays, term, c, w)[0] for c in pair} for w in (weights, other))
    total = sum(h.sum() for h in alt.values())
    scale = sum(h.sum() for h in nom.values()) / total if total else 0.0
    d = alt[comp] * scale - nom[comp] if total else np.zeros(nom[comp].shape)
    m = np.ones(d.shape, bool) if mask is None else np.asarray(mask, bool)
    return [dict(name=DSS_NPS[1], type='normsys', data=dict(hi=BROAD_GAP_FACTOR, lo=1 / BROAD_GAP_FACTOR)),
            dict(name=DSS_NPS[2], type='histosys', data=dict(hi_data=(nom[comp] + d)[m].tolist(),
                                                             lo_data=(nom[comp] - d)[m].tolist()))]


def other_samples(arrays, info, term, weights=None, mask=None):
    """pyhf sample dicts of the other components (all but comb and hadB) in one SR term: data and staterror in the weight
    mode of their group (`template`), and the three D**lnu + gap parameters (`dss_modifiers`). The other normalizations
    and systematics of the SR fit are not in them."""
    out = []
    for comp in info['other_components']:
        if f'{term}|{comp}|weights|none' not in arrays:
            continue
        nom, var = template(arrays, term, comp, weights)
        m = np.ones(nom.shape, bool) if mask is None else np.asarray(mask, bool)
        out.append(dict(name=comp, data=nom[m].tolist(),
                        modifiers=[dict(name=f'staterror_{term}', type='staterror', data=np.sqrt(var[m]).tolist())] +
                        dss_modifiers(arrays, term, comp, weights, mask)))
    return out


def pyhf_samples(arrays, info, term, mask=None, min_rel=0.0, weights=None):
    """pyhf sample dicts of comb + hadB in one SR term: data = nominal, a staterror from sumw2, one histosys per NP
    (hi = nominal + delta, lo = nominal - delta; NPs whose |delta| sum is below min_rel of the yield are left out)
    and the normsys. info: of the template file, or select_nps' result for the SR fit. mask: bool array of the term's shape (the SR fit's bin selection), default all.
    weights: sr_weights(...); with comb_hadB not tuned (a study) the NPs keep their absolute size."""
    out = []
    for comp in info['components']:
        key = f'{term}|{comp}'
        if f'{key}|nominal' not in arrays:
            continue
        nom, var = template(arrays, term, comp, weights)
        m = np.ones(nom.shape, bool) if mask is None else np.asarray(mask, bool)
        n = nom[m]
        mods = [dict(name=f'staterror_{term}', type='staterror', data=np.sqrt(var[m]).tolist())]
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
