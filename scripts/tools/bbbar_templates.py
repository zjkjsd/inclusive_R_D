"""Skeleton step 2 (SKELETON, sr-templates, 2026-12-11): the SR templates of comb + hadB after the BBbar tuning, with
one up/down variation per BBbar nuisance, for the SR fit (step B10; docs/details/BBBAR_FIT.md, section 7.4).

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
round of tuning): by default ('auto') the edges of the SR window in the 5b NP file (Part A's automatic rule, made by 5b in the same
round as the tuning's control-region edges), per channel, the same for the D_M window and the sidebands (b10-fakeD-shape, user
2026-12-27: the SR fit takes the fake D from the sidebands bin by bin), overflow folded into the edge bins as in 5b and the tuning;
'partA' keeps the SR fit code's fixed edges (scripts/tools/fitting.py, create_templates_new:
utilities.MM2_bins_sr x p_D_l_bins_sr, MM2_bins_sb x p_D_l_bins_sb, no overflow). Axes (B0_recMissM2, p_D_l);
window 1.855 < D_M < 1.885, sidebands D_M < 1.85 or 1.9 < D_M; arrays of shape (n_MissM2, n_p_D_l).

The other SR components (signal, normalization, D**, gap, fakeL, fakeD, fakeTracks, continuum; b10-weights, user
2026-12-26) are filled on the same binning with every weight mode of WEIGHT_MODES: none (PID weights only), rates (the
decay-rate corrections c) and tuned (c and the tuned parameters; per component the B decays of bbbar_model.cr_sides).
comb and hadB get none and rates too, for comparison. SR_WEIGHTS is the agreed mode per group; the SR fit can switch it
without the ntuples (`template`, `sr_weights`). In comb, hadB, fakeL and fakeD the candidates with a B -> D(*) tau nu or
D(*) l nu decay behind their D or lepton have arrays of their own too (PARTS; b10-comb-signal, user 2026-12-26); `pieces` gives
a component to the SR fit as the rest and the parts that follow the fitted R(D+) and R(D*). The D* veto region is a region of
its own (terms DstVeto_win_<ch>; b10-dstveto, user 2026-12-26). D**lnu and the gap get three parameters in the SR fit (`dss_modifiers`;
b10-dss-size, user 2026-12-26).

Outputs: <out>/bbbar_sr_templates_<tag>.npz (arrays: '<term>|<component>|nominal', '|sumw2', '|delta|<np>'; weight modes
'<term>|<component>|weights|<mode>', '|weights_sumw2|<mode>'; parts: '<component>_<part>'), <tag>_weights.csv (yields per component and mode),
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
# b10-comb-signal (user 2026-12-26): in these components the candidates whose D or lepton comes from one of these B decays
# (class in the decay table, charm mesons) have templates of their own, '<component>_<part>'
SPLIT = COMPONENTS + ('bkg_fakeL', 'bkg_fakeD')
PARTS = {'Dtaunu': ('sl_tau_rsl', (411, 421)), 'Dsttaunu': ('sl_tau_rsl', (413, 423)),
         'Dlnu': ('sl_rsl', (411, 421)), 'Dstlnu': ('sl_rsl', (413, 423))}
# the parts that follow the SR fit: the fitted R(D+) and R(D*). The D(*)lnu parts stay at the tuned rate (their yields are
# known and the control regions have fitted them); a study can add them
FOLLOW = ('Dtaunu', 'Dsttaunu')
SIGNAL_PARTS = {r'$D\tau\nu$': 'Dtaunu', r'$D^\ast\tau\nu$': 'Dsttaunu', r'$D\ell\nu$': 'Dlnu', r'$D^\ast\ell\nu$': 'Dstlnu'}
# factors of the SR fit: yield of D(*)lnu relative to the prediction, R(D+) / 0.296 and R(D*) / 0.254 (the rates behind c)
FACTORS = {'Dlnu': ('mu_Dlnu',), 'Dstlnu': ('mu_Dstlnu',), 'Dtaunu': ('mu_Dlnu', 'mu_RD'), 'Dsttaunu': ('mu_Dstlnu', 'mu_RDst')}
RATE_SOURCES = ('R:HFLAV 2023 SM R(D) =', 'R:HFLAV 2023 SM R(D*) =')      # their prior errors, not in the c NPs here
# b10-dstveto (user 2026-12-26): the D* veto region is not in the SR and has templates of its own (D_M window only)
VETO = 'DstVeto'
REGION_CUTS = {'SR': SR_CUTS, VETO: {'win': SR_CUTS['win']}}


def base_component(name):
    """The component of a template name: 'bkg_fakeL_Dtaunu' -> 'bkg_fakeL'."""
    return next((name[:-len(p) - 1] for p in PARTS if name.endswith(f'_{p}')), name)


def decay_labels(df, comp, model_table):
    """Per candidate the key of PARTS of the B decay behind its D or lepton (the sides of bbbar_model.cr_sides), or ''. With
    one on each side a decay to tau counts before one to e or mu, then the D's B before the lepton's. Adds the class columns
    to df where they are missing."""
    out, tab = np.full(len(df), '', dtype=object), model_table.table
    if comp not in SPLIT:
        return out
    cls, three = tab['m_class'].to_numpy(), tab['n_daughters'].to_numpy() == 3
    rows = {p: np.flatnonzero(three & (cls == c) & np.array([any(abs(x) in ids for x in k) for k in tab['key']]))
            for p, (c, ids) in PARTS.items()}
    for mask, sides, _ in bm.cr_sides(comp, df):
        for s_ in sides or ():
            if f'{s_}_m_row' not in df:
                bm.classify_samples({comp: df}, model_table, scope={comp: (s_,)})
        for group in (('Dlnu', 'Dstlnu'), ('Dtaunu', 'Dsttaunu')):                      # the later one counts
            for s_ in reversed(sides or ()):
                for p in group:
                    out[mask & np.isin(df[f'{s_}_m_row'].to_numpy(), rows[p])] = p
    return out


def without_rate_sources(np_doc, source_model):
    """np_doc with the prior errors of R(D) and R(D*) (RATE_SOURCES) taken out of the direct effect of the c NPs: in the SR fit
    these two rates are parameters of their own. The small shift of the tuned parameters that another rate would have caused in
    the control regions stays in the NPs."""
    idx = [i for i, n in enumerate(source_model.names) if n.startswith(RATE_SOURCES)]
    if len(idx) != len(RATE_SOURCES):
        raise ValueError(f'{len(idx)} sources of the rates R(D) and R(D*) in the model, not {len(RATE_SOURCES)}')

    def cleared(npd):
        u = np.array(npd['u'], float)
        u[idx] = 0.0
        return dict(npd, u_direct=u)
    return dict(np_doc, c_nps=[cleared(n) for n in np_doc['c_nps']])


def weight_group(comp):
    """The group of SR_WEIGHTS of a component (or of a part); None: never weighted."""
    comp = base_component(comp)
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
    """The edges of channel ch (binning 'auto'): those of the SR window in the 5b NP file. The D_M sidebands get them too, because
    the SR fit takes the shape of the fake D from the sidebands bin by bin (b10-fakeD-shape, user 2026-12-27)."""
    e = np_doc['meta']['config']['binning'].get(ch, {}).get('SR_win')
    if e is None:
        raise ValueError(f'the NP file has no SR binning for channel {ch}')
    if len(e) != len(AXES):
        raise ValueError(f'the NP file SR_win binning of {ch} has {len(e)} axes, not {len(AXES)}')
    return tuple(np.asarray(x, float) for x in e)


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


def _filler(arrays, key, df, labels, edges, fold):
    """fill(what, w): the histogram of all candidates to arrays['<key>|<what>'] and that of every part (decay_labels) to
    arrays['<key>_<part>|<what>']; w: one weight per candidate."""
    groups = {key: np.ones(len(df), bool), **{f'{key}_{p}': labels == p for p in PARTS if (labels == p).any()}}
    axes = {k: df.loc[m, list(AXES)] for k, m in groups.items()}

    def fill(what, w):
        for k, m in groups.items():
            arrays[f'{k}|{what}'] = _hist(axes[k], np.asarray(w, float)[m], edges, fold)
    return fill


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


def _sr_window(term):
    return term['interval'] == 'win' and term.get('region', 'SR') == 'SR'


def transfer_sizes(shifts, arrays, terms, size):
    """(half, flat, table) of the transfer term. shifts {'<term>|<component>': (delta CC-only, delta WC-only)}, each
    tuning minus the nominal one. half: relative change of the comb + hadB yield of the window, all channels, for half
    the WC-only - CC-only difference; flat: the yield part that completes it to `size` in quadrature; table: relative
    yield shifts per term, component and tuning (the nominal should lie between the two)."""
    y = {k: float(arrays[f'{k}|nominal'].sum()) for k in shifts}
    win = [k for k in shifts if _sr_window(terms[k.split('|')[0]])]
    half = float(sum(0.5 * (shifts[k][1] - shifts[k][0]).sum() for k in win) / sum(y[k] for k in win))
    table = {k: dict(cc=float(c.sum()) / y[k], wc=float(w.sum()) / y[k]) for k, (c, w) in shifts.items()}
    return half, float(np.sqrt(max(size ** 2 - half ** 2, 0.0))), table


def build_templates(sr_samples, nominal, alternative, np_doc, model_table, source_model, util, binning='auto',
                    transfer=None, veto_samples=None):
    """binning: 'auto' (np_binning, overflow folded; default) or 'partA' (utilities' fixed edges, no
    overflow). sr_samples {channel: {component: DataFrame}} (classified, BASE_COL). nominal / alternative: tuning JSONs (path
    or dict); np_doc: bbbar_toys.load_np_outputs result (loaded with source_model, the bbbar_toys.SourceModel);
    model_table: bbbar_model.ModelTable; transfer: read_transfer's result or None (no transfer NP). veto_samples: the
    D* veto region, as sr_samples (b10-dstveto); its terms get the binning and the 5b remainder of the SR window. Every array of
    a component of SPLIT is there for its parts too (_filler); the summary and the NP sizes are those of the
    whole component. Returns (arrays {key: ndarray}, info dict, summary DataFrame)."""
    nominal, alternative = _doc(nominal), _doc(alternative)
    check_inputs(nominal, alternative, np_doc)
    np_doc = without_rate_sources(np_doc, source_model)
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
    todo = [(region, ch, kind, cut) for region, samples in (('SR', sr_samples), (VETO, veto_samples or {}))
            for ch in samples for kind, cut in REGION_CUTS[region].items()]
    for region, ch, kind, cut in todo:
        comps = (sr_samples if region == 'SR' else veto_samples)[ch]
        edges = np_binning(np_doc, ch) if binning == 'auto' else sr_binning(util)[kind]
        term = bio.term_name(region, kind, ch)
        terms[term] = dict(region=region, channel=ch, interval=kind, cut=cut, edges=[e.tolist() for e in edges],
                           fold_overflow=fold)
        rem = np_doc['remainder'].get(f'{label}:{bio.term_name("SR", kind, ch)}')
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
            fill = _filler(arrays, key, s1, decay_labels(s1, comp, model_table), edges, fold)
            base = s1[bio.BASE_COL].to_numpy(float)
            wt = s1['w_t'].to_numpy(float)
            w0 = W.event_weight(s1, theta0, sides=bm.sr_sides(comp))
            rel_scale = np.divide(wt, w0, out=np.zeros_like(wt), where=w0 > 0)
            fill('nominal', base * wt)
            fill('sumw2', (base * wt) ** 2)
            f = bt.event_factors(s1, comp, label, np_doc, source_model, W)
            for n in np_names:
                fill(f'delta|{n}', base * rel_scale * f[f'dw_{n}'].to_numpy(float))
            fill(f'delta|{bm.PD_FORM_NP}', base * s1['BB_dw_pd_form'].to_numpy(float))
            m2 = s1[bio.MISSM2].to_numpy(float)
            for k, lo, hi, size in bm.MISSM2_TAILS:
                fill(f'delta|{TAIL_NPS[k]}', size * base * wt * ((m2 > lo) & (m2 < hi)))
            add_rows(key, all_nps)
            if transfer is not None:
                for k in ('cc', 'wc'):
                    bm.tuned_weights(one, transfer[k], 'SR', ch, model=model_table, column=f'w_{k}')
                cc, wc = (s1[f'w_{k}'].to_numpy(float) for k in ('cc', 'wc'))
                shifts[key] = tuple(_hist(s1, base * (w - wt), edges, fold) for w in (cc, wc))
                fill(f'delta|{TRANSFER_NP}', 0.5 * base * (wc - cc))
    info = dict(terms=terms, nps=all_nps, normsys=normsys, components=list(COMPONENTS), setup=label,
                axes=list(AXES), binning=binning, parts=list(PARTS))
    if transfer is not None:
        half, flat, table = transfer_sizes(shifts, arrays, terms, transfer['size'])
        for key in shifts:
            add_rows(key, [TRANSFER_NP])
        if flat > 0:
            normsys[TRANSFER_YIELD_NP] = dict.fromkeys(terms, flat)
        info['nps'] = all_nps + [TRANSFER_NP]
        info['transfer'] = dict({k: transfer[k] for k in ('u', 'D', 'size', 'files') if k in transfer}, half_difference=half,
                                flat=flat, shifts=table)
    return arrays, info, pd.DataFrame(rows)


def weight_mode_templates(sr_samples, nominal, info, model_table, veto_samples=None):
    """The SR templates of every component in the weight modes (b10-weights): ({key: ndarray}, table). sr_samples as in
    build_templates; info: its result (terms and edges). comb and hadB in mode tuned are the '|nominal' arrays of
    build_templates; the parts of SPLIT as there. table: one row per term and component with the yield of each mode, moved
    = the fraction of the candidates that changes bins between rates and tuned (half the summed shape difference), and the
    yields of the parts in the mode used (NaN: not split)."""
    nominal, arrays, rows = _doc(nominal), {}, []
    params = {'rates': bm.neutral_params(), 'tuned': nominal}
    for term, t in info['terms'].items():
        ch, edges = t['channel'], [np.asarray(e, float) for e in t['edges']]
        for comp, df in (sr_samples if t.get('region', 'SR') == 'SR' else veto_samples)[ch].items():
            sub = df.query(t['cut']).copy() if df is not None and len(df) else None
            if sub is None or not len(sub):
                continue
            base, group, y, shapes = sub[bio.BASE_COL].to_numpy(float), weight_group(comp), {}, {}
            used, labels = SR_WEIGHTS.get(group, 'none'), decay_labels(sub, comp, model_table)
            fill = _filler(arrays, f'{term}|{comp}', sub, labels, edges, t['fold_overflow'])
            parts = dict.fromkeys(PARTS, np.nan)
            for mode in WEIGHT_MODES if group else ('none',):
                w = base
                if mode != 'none':
                    bm.tuned_weights({comp: sub}, params[mode], 'SR', ch, model=model_table, column='w_mode', sr_all=True)
                    w = base * sub['w_mode'].to_numpy(float)
                h = _hist(sub, w, edges, t['fold_overflow'])
                y[mode], shapes[mode] = float(h.sum()), h / h.sum() if h.sum() else h
                if mode == used and comp in SPLIT:
                    parts = {p: float(w[labels == p].sum()) for p in PARTS}
                if not (mode == 'tuned' and comp in COMPONENTS):
                    fill(f'weights|{mode}', w)
                    fill(f'weights_sumw2|{mode}', w ** 2)
            rows.append(dict(term=term, component=comp, group=group or '', n_mc=len(sub), used=used,
                             **{m: y.get(m, np.nan) for m in WEIGHT_MODES},
                             moved=0.5 * float(np.abs(shapes['tuned'] - shapes['rates']).sum()) if group else 0.0, **parts))
    return arrays, pd.DataFrame(rows)


def template(arrays, term, comp, weights=None):
    """(nominal, sumw2) of a component (whole) or of one of its parts ('<component>_<part>') in a term in the weight mode of
    its group; weights: sr_weights(...), default SR_WEIGHTS."""
    mode = (weights or SR_WEIGHTS).get(weight_group(comp), 'none')
    if base_component(comp) in COMPONENTS and mode == 'tuned':
        return arrays[f'{term}|{comp}|nominal'], arrays[f'{term}|{comp}|sumw2']
    return arrays[f'{term}|{comp}|weights|{mode}'], arrays[f'{term}|{comp}|weights_sumw2|{mode}']


def pieces(arrays, info, term, comp, weights=None, follow=FOLLOW):
    """[(name, nominal, sumw2, factors)]: a component as the SR fit uses it, the rest first and then its parts in `follow`,
    which sum up to the whole component (b10-comb-signal). factors: the pyhf normfactors, those of FACTORS for the signal and
    normalization components. A part has the same ones, but without the D(*)lnu yield unless the D(*)lnu part follows too:
    the tuned weights already have the yield of the control regions. follow=() (a study): one piece, the parts stay at the
    rates of c."""
    def modifiers(names):
        return [dict(name=n, type='normfactor', data=None) for n in names]
    nom, var = template(arrays, term, comp, weights)
    out = []
    if follow and comp in SPLIT:
        if not set(follow) <= set(info.get('parts', ())):
            raise ValueError(f'the template file has no parts {list(follow)} (made before b10-comb-signal?): rerun script 7')
        linked = {f for p in follow if len(FACTORS[p]) == 1 for f in FACTORS[p]}
        for p in follow:
            if f'{term}|{comp}_{p}|weights|none' in arrays:
                n, v = template(arrays, term, f'{comp}_{p}', weights)
                out.append((f'{comp}_{p}', n, v, modifiers(f for f in FACTORS[p] if f in linked or f == FACTORS[p][-1])))
                nom, var = nom - n, var - v
        nom, var = np.clip(nom, 0.0, None), np.clip(var, 0.0, None)        # rounding only: the parts are subsets
    return [(comp, nom, var, modifiers(FACTORS.get(SIGNAL_PARTS.get(comp), ())))] + out


def write_templates(arrays, info, summary, tag, out_dir, inputs):
    """npz + JSON + summary CSV (see the module docstring)."""
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, f'bbbar_sr_templates_{tag}')
    np.savez_compressed(base + '.npz', **{k: v.astype(np.float64) for k, v in arrays.items()})
    meta = dict(written_by='scripts/7_BBbkg_sr_templates.py', date=datetime.date.today().isoformat(),
                decisions='docs/details/BBBAR_FIT.md, section 7.4; docs/details/DECISIONS_LOG.md, sr-templates, b10-transfer, b10-tails',
                convention='up = nominal + delta, down = nominal - delta (linear, symmetric); arrays (n_MissM2, '
                           'n_p_D_l); binning auto = the 5b edges of the SR window with overflow folded, partA = utilities edges without '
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
    win = [t for t, d in info['terms'].items() if _sr_window(d) and t in size]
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


def other_samples(arrays, info, term, weights=None, mask=None, follow=FOLLOW):
    """pyhf sample dicts of the other components (all but comb and hadB) in one term: data and staterror in the weight mode
    of their group (`template`), fakeL and fakeD split and the factors of the signals, D(*)lnu and the parts (`pieces`), and
    the three D**lnu + gap parameters (`dss_modifiers`). The other normalizations and systematics of the SR fit are not in
    them."""
    out = []
    for comp in info['other_components']:
        if f'{term}|{comp}|weights|none' not in arrays:
            continue
        for name, nom, var, rate in pieces(arrays, info, term, comp, weights, follow):
            m = np.ones(nom.shape, bool) if mask is None else np.asarray(mask, bool)
            out.append(dict(name=name, data=nom[m].tolist(),
                            modifiers=[dict(name=f'staterror_{term}', type='staterror', data=np.sqrt(var[m]).tolist())] +
                            rate + dss_modifiers(arrays, term, comp, weights, mask)))
    return out


def pyhf_samples(arrays, info, term, mask=None, min_rel=0.0, weights=None, follow=FOLLOW):
    """pyhf sample dicts of comb + hadB in one term, each split into the rest and its parts (`pieces`): data = nominal, a
    staterror from sumw2, the factors of a part, one histosys per NP (hi = nominal + delta, lo = nominal - delta;
    NPs whose |delta| sum is below min_rel of the yield are left out) and the normsys. All pieces share the NPs, so with
    all factors at 1 they add up to the unsplit component. info: of the template file, or select_nps' result for the SR
    fit. mask: bool array of the term's shape (the SR fit's bin selection), default all.
    weights: sr_weights(...); with comb_hadB not tuned (a study) the NPs keep their absolute size."""
    out = []
    for comp in info['components']:
        if f'{term}|{comp}|nominal' not in arrays:
            continue
        split = pieces(arrays, info, term, comp, weights, follow)
        for name, nom, var, rate in split:
            m = np.ones(nom.shape, bool) if mask is None else np.asarray(mask, bool)
            n = nom[m]
            mods = [dict(name=f'staterror_{term}', type='staterror', data=np.sqrt(var[m]).tolist())] + rate
            y = n.sum()
            for npn in info['nps']:
                d = arrays[f'{term}|{name}|delta|{npn}']
                if name == comp:                                       # the rest: the whole component minus its parts
                    d = d - sum(arrays[f'{term}|{part}|delta|{npn}'] for part, *_ in split[1:])
                d = d[m]
                if y > 0 and np.abs(d).sum() < min_rel * y:
                    continue
                mods.append(dict(name=npn, type='histosys',
                                 data=dict(hi_data=(n + d).tolist(), lo_data=(n - d).tolist())))
            for norm, per in info['normsys'].items():
                if term in per:
                    mods.append(dict(name=norm, type='normsys', data=dict(hi=1 + per[term], lo=1 - per[term])))
            out.append(dict(name=name, data=n.tolist(), modifiers=mods))
    return out


def rate_precision(arrays, info, terms, params=('mu_RDst', 'mu_Dstlnu'), free=()):
    """Expected relative statistical error of params[0] in a fit of the listed terms alone, from the Fisher information of the
    templates (data statistics of the prediction; no MC statistics, no systematics), with the factors `params` free and, per
    term, the yield of every component in `free`; nan without a template for it."""
    grad, total = {}, {}
    for t in terms:
        for comp in info['components'] + info['other_components']:
            if f'{t}|{comp}|weights|none' not in arrays:
                continue
            for _, h, _, factors in pieces(arrays, info, t, comp):
                total[t] = total.get(t, 0.0) + h
                names = [f['name'] for f in factors if f['name'] in params] + ([f'{t}|{comp}'] if comp in free else [])
                for n in names if h.any() else ():
                    g = grad.setdefault(n, {})
                    g[t] = g.get(t, 0.0) + h
    if params[0] not in grad:
        return float('nan')
    N = np.concatenate([total[t].ravel() for t in terms])
    G = np.array([np.concatenate([(np.zeros_like(total[t]) + g.get(t, 0.0)).ravel() for t in terms]) for g in grad.values()])
    ok = N > 0
    cov = np.linalg.inv((G[:, ok] / N[ok]) @ G[:, ok].T)
    i = list(grad).index(params[0])
    return float(np.sqrt(cov[i, i]))
