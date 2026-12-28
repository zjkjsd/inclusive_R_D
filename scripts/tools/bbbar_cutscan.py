"""Skeleton step 4 (cutscan, 2026-12-12): the B7 tool (Use B, docs/details/PART_B_PLAN.md, section 9): for candidate
CC-comb cuts, the expected uncertainty of the SR comb + hadB yield after the tuning, on MC only.

Candidate cuts: a grid over all four BDT outputs (fakeD_prob < F, continuum_prob < C, combinatorial_prob > K and
optionally sig_prob < S and / or sig_prob > s; cutscan-sig, 2026-12-12), by default with the SR veto
'and not (lgb_tight)'.

Per candidate cut (the same cut on CC-comb and WC-comb, proposal I9; each region then BCS):
  1. the tuning objective of the nominal tuning's settings (fit model, regions, fitted parameters, no_prior,
     continuum prior widths) on the candidate's samples, Asimov at the nominal tuned parameter values; binning by
     the automatic rule on MC only (CC-comb data are not looked at while the cut is chosen: AGREED, MC only);
  2. the SR objective (SR fixed: lgb_tight -> BCS) with the same fitted parameters;
  3. bbbar_toys.propagate: the parameter covariance C = F^-1 and, per SR term, the c-source block D;
  4. sigma_B / B of the SR window yield (comb + hadB, bins with >= SR_MIN_MC expected events, all channels together
     and per channel): parameter block sqrt(g^T C g) / B, c block sqrt(sum_k (sum_bins D_k)^2) / B, total in quadrature;
  5. the composition distance D(CC-comb at the cut, SR) (b7-transfer, 2026-12-21): the definition of
     bbbar_model.distance (B2.6: finest classes, both B of comb, nominal c, D_M window, not renormalized), here from
     the candidates themselves, for every class set, with its MC-statistics error D_err and D_noise, the D that MC
     statistics alone would give two samples of the same composition (D is >= 0, so it is biased up at low statistics).
The B7 target (add_target, after the scan and without the samples): the transfer term sigma_transfer = u x D and the
target sigma_tot (+) u x D, both as a linear sum (target_linear) and in quadrature (target_quadrature).
Left out (PROVISIONAL, SKELETON): the continuum priors are the nominal tuning's (5a must be rerun at the chosen cut);
the luminosity scaling of I8.

Outputs of `scan`: a DataFrame, one row per cut (and channel 'all'), written by the driver
scripts/9_BBbkg_cut_scan.py to BBbkg_weights/bbbar_cutscan_<tag>.csv and .json.
"""
import itertools

import numpy as np
import pandas as pd

import bbbar_io as bio
import bbbar_model as bm
import bbbar_toys as bt

COMB_HADB = ('bkg_combinatorial', 'bkg_hadronicB_secondaryL')
CUT_TEMPLATE = 'fakeD_prob<{fakeD} and continuum_prob<{continuum} and combinatorial_prob>{comb}'
# all four BDT outputs (cutscan-sig, 2026-12-12): sig_prob may be cut from above, from below, both or not at all;
# None = no cut on that side, so the scan itself says whether a sig_prob cut helps
SIG_MAX_TEMPLATE = 'sig_prob<{sig_max}'
SIG_MIN_TEMPLATE = 'sig_prob>{sig_min}'
# the SR veto (cutscan-sig): a candidate that passes the SR cut (lgb_tight) never enters a control region. With
# combinatorial_prob > K and K >= 0.48 the veto removes nothing (the four outputs sum to 1, lgb_tight needs
# sig_prob > 0.52); below that it keeps the CR and the SR candidate sets disjoint (SR-blind, B8)
SR_VETO_TEMPLATE = 'not ({tight})'


# the B7 transfer term (b7-transfer): D over all classes, the set of the u of b6-dplus-run (user 2026-12-21)
CLASS_SET = 'all'
COMBINE = ('quadrature', 'linear')
# comb: both B decays, hadB: its one B (bbbar_model.VIEWS['both'])
_SIDES = {'bkg_combinatorial': ('D', 'ell'), 'bkg_hadronicB_secondaryL': ('D',)}


def candidate_cuts(fakeD, continuum, comb, extra='', sig_max=(None,), sig_min=(None,), sr_veto=None):
    """[(label dict, cut string)] over the grid of the four BDT outputs. sig_max / sig_min: values of
    sig_prob < S / sig_prob > s, None = no cut (pairs with s >= S are skipped); sr_veto: the SR cut string (e.g.
    utilities.lgb_tight) whose candidates are vetoed, None = no veto; extra: an optional further conjunction."""
    out = []
    for f, c, b, smax, smin in itertools.product(fakeD, continuum, comb, sig_max, sig_min):
        if smax is not None and smin is not None and smin >= smax:
            continue
        parts = [CUT_TEMPLATE.format(fakeD=f, continuum=c, comb=b)]
        if smin is not None:
            parts.append(SIG_MIN_TEMPLATE.format(sig_min=smin))
        if smax is not None:
            parts.append(SIG_MAX_TEMPLATE.format(sig_max=smax))
        if extra:
            parts.append(extra)
        if sr_veto:
            parts.append(SR_VETO_TEMPLATE.format(tight=' '.join(str(sr_veto).split())))
        out.append((dict(fakeD_max=f, continuum_max=c, comb_min=b, sig_min=smin, sig_max=smax, extra=extra,
                         sr_veto=bool(sr_veto)), ' and '.join(parts)))
    return out


def sigma_sr(prop, channels):
    """sigma_B / B of the SR window comb + hadB yield from one propagate result: per channel and 'all'."""
    st = prop['setups'][0]
    C = st['C']
    rows = []
    for chs in [[c] for c in channels] + [list(channels)]:
        g = np.zeros(len(st['fitted']))
        dk, B, nb = None, 0.0, 0
        for ch in chs:
            tname = bio.term_name('SR', 'win', ch)
            m = st['mask'][tname]
            for (tn, _), d in st['terms'].items():
                if tn != tname:
                    continue
                B += float(d['nominal'][m].sum())
                g += d['Jp'][m].sum(axis=0)
                s = d['D'][m].sum(axis=0)
                dk = s if dk is None else dk + s
            nb += int(m.sum())
        if B <= 0:
            rows.append(dict(channel='+'.join(chs), B_SR=0.0, n_sr_bins=nb, sigma_par=np.nan, sigma_c=np.nan,
                             sigma_tot=np.nan))
            continue
        sp = float(np.sqrt(g @ C @ g)) / B
        sc = float(np.sqrt((dk ** 2).sum())) / B if dk is not None else 0.0
        rows.append(dict(channel='+'.join(chs) if len(chs) > 1 else chs[0], B_SR=B, n_sr_bins=nb, sigma_par=sp,
                         sigma_c=sc, sigma_tot=float(np.hypot(sp, sc))))
    return rows


def class_moments(samples_list):
    """Sums over the D_M-window comb + hadB candidates of samples_list [{component: DataFrame}], per model class
    (order bbbar_model.CLASSES): (S1, S2, SA, SAA) = (sum a_c, sum a a^T, sum a_c A, sum A^2), a_c = the candidate's
    base weight x nominal c summed over its B decays of class c, A = sum_c a_c. A side without a single ancestor B
    (class 'no_b') does not count, as in the decay-mode tables of step B2."""
    names = list(bm.CLASSES)
    K = len(names)
    code = {c: i for i, c in enumerate(names) if c != 'no_b'}
    S1, S2, SA, SAA = np.zeros(K), np.zeros((K, K)), np.zeros(K), 0.0
    for samples in samples_list:
        for comp, sides in _SIDES.items():
            df = samples.get(comp)
            if df is None or not len(df):
                continue
            df = df.query(bio.D_WINDOW)
            idx, a = [], []
            for side in sides:
                cls = df[f'{side}_m_class']
                known = cls.isin(code).to_numpy()
                if not (known | (cls == 'no_b').to_numpy()).all():
                    raise ValueError(f'{comp}: unknown model classes {sorted(set(cls[~known]) - {"no_b"})}')
                idx.append(cls.map(code).fillna(0).to_numpy(dtype=int))
                a.append(np.where(known, df[bio.BASE_COL].to_numpy(dtype=float)
                                  * df[f'{side}_m_c'].to_numpy(dtype=float), 0.0))
            A = np.sum(a, axis=0)
            for i, x in zip(idx, a):
                S1 += np.bincount(i, x, K)
                SA += np.bincount(i, x * A, K)
                S2 += np.diag(np.bincount(i, x * x, K))
            if len(sides) == 2:
                cross = np.bincount(idx[0] * K + idx[1], a[0] * a[1], K * K).reshape(K, K)
                S2 += cross + cross.T
            SAA += float((A ** 2).sum())
    return S1, S2, SA, SAA


def class_shares(samples_list):
    """(f, V): the shares f_c of the model classes in the D_M-window comb + hadB yield and their MC-statistics
    covariance (weighted candidates, ratio of sums: sum_i (a_i - f A_i)(a_i - f A_i)^T / S^2)."""
    S1, S2, SA, SAA = class_moments(samples_list)
    S = S1.sum()
    if S <= 0:
        return np.full(len(S1), np.nan), np.full(S2.shape, np.nan)
    f = S1 / S
    return f, (S2 - np.outer(f, SA) - np.outer(SA, f) + np.outer(f, f) * SAA) / S ** 2


def distance(x, y, class_set=CLASS_SET):
    """(D, D_err, D_noise) of two class_shares results: D = sqrt(sum over the set (f_x - f_y)^2) as
    bbbar_model.distance; D_err its MC-statistics error (linear); D_noise = sqrt(tr V), the D expected from MC
    statistics alone."""
    sel = np.array([c in set(bm.CLASS_SETS[class_set]) for c in bm.CLASSES])
    d = (x[0] - y[0])[sel]
    V = (x[1] + y[1])[np.ix_(sel, sel)]
    D = float(np.sqrt((d ** 2).sum()))
    return D, (float(np.sqrt(max(d @ V @ d, 0.0))) / D if D > 0 else np.nan), float(np.sqrt(np.trace(V)))


def distance_columns(cr_samples, sr_shares, region='CC-comb'):
    """{channel or 'all': {D_<set>, D_err_<set>, D_noise_<set>}} of D(region at the cut, SR). sr_shares
    {channel or 'all': class_shares result} of the SR (sr_class_shares, once per scan)."""
    chs = list(cr_samples)
    out = {}
    for lab in chs + ['all']:
        x = class_shares([cr_samples[ch][region] for ch in (chs if lab == 'all' else [lab])])
        out[lab] = {}
        for cs in bm.CLASS_SETS:
            vals = distance(x, sr_shares[lab], cs)
            out[lab].update({f'{k}_{cs}': v for k, v in zip(('D', 'D_err', 'D_noise'), vals)})
    return out


def sr_class_shares(sr_samples):
    """class_shares of the SR per channel and for all channels together."""
    out = {ch: class_shares([s]) for ch, s in sr_samples.items()}
    out['all'] = class_shares(list(sr_samples.values()))
    return out


def add_target(tab, u, class_set=CLASS_SET):
    """The B7 target on a scan table (no samples needed): columns transfer = u x D(CC-comb, SR), target_linear =
    sigma_tot + transfer and target_quadrature = sqrt(sigma_tot^2 + transfer^2). u: one number (the 'all' row uses D
    of all channels together, as the e + mu row of V4) or {channel: number} (the 'all' row is then the B_SR-weighted
    sum over the channels: the misses add up). Returns a copy."""
    out = tab.copy()
    for c in ('transfer', 'target_linear', 'target_quadrature'):
        out[c] = np.nan
    col = f'D_{class_set}'
    if col not in out:
        raise ValueError(f'the scan table has no column {col}: made before b7-transfer, rerun script 9')
    if isinstance(u, dict):
        lost = set(out.loc[out[col].notna(), 'channel']) - {'all'} - set(u)
        if lost:
            raise ValueError(f'u is missing for the channels {sorted(lost)}')
        one = out['channel'].isin(list(u))
        out.loc[one, 'transfer'] = out.loc[one, 'channel'].map(u).astype(float) * out.loc[one, col]
        miss = (out['transfer'] * out['B_SR'])[one].groupby(out.loc[one, 'cut']).sum(min_count=1)
        m = out['channel'] == 'all'
        out.loc[m, 'transfer'] = out.loc[m, 'cut'].map(miss) / out.loc[m, 'B_SR']
    else:
        out['transfer'] = float(u) * out[col]
    out['target_linear'] = out['sigma_tot'] + out['transfer']
    out['target_quadrature'] = np.hypot(out['sigma_tot'], out['transfer'])
    return out


def best_cuts(tab):
    """{criterion: row of channel 'all' with the smallest value} for sigma_tot and the two targets."""
    ok = tab[(tab['channel'] == 'all') & tab['sigma_tot'].notna()]
    out = {}
    for c in ('sigma_tot', 'target_quadrature', 'target_linear'):
        if c in ok and ok[c].notna().any():
            out[c] = ok.loc[ok[c].idxmin()]
    return out


def evaluate(cr_samples, sr_samples, settings, tuned, W, source_model, priors=None):
    """One candidate: cr_samples {channel: {region: {component: DataFrame}}} at that cut, sr_samples {channel:
    {component: DataFrame}}; settings: bbbar_io.tuning_settings of the nominal tuning; tuned: its fitted values
    {name: value} (the Asimov point). Returns (rows of sigma_sr, info)."""
    chs = list(cr_samples)
    samples = {ch: dict(cr_samples[ch], SR=sr_samples[ch]) for ch in chs}
    e_all = bio.all_edges(samples, None, regions=tuple(settings['regions']) + ('SR',),
                          fit_model=settings['fit_model'])
    pr = priors or settings['priors']
    tune = bio.build_cr_objective(cr_samples, e_all, pr, W, regions=settings['regions'],
                                  fit_model=settings['fit_model'], alpha=settings['alpha'],
                                  no_prior=settings['no_prior'], start_over=settings.get('start_over'),
                                  fakeD_tilt=settings.get('fakeD_tilt', False),
                                  fakeD_win=settings.get('fakeD_win', False))
    bio.move_to(tune, tuned)            # BB-lite sum w^2 at the start values, as a tuning at this cut (tuning-objective)
    names = set(bm.PARAMETERS) | {nm.name for nm in tune.norms}
    tune.fitted = [n for n in settings['fitted'] if n in names]
    sr, masks = bio.build_sr_objective({ch: sr_samples[ch] for ch in chs}, e_all, tune, W)
    prop = bt.propagate([dict(channel='+'.join(chs), tune=tune, sr=sr, sr_mask=masks)], source_model)
    rows = sigma_sr(prop, chs)
    yields = {}
    for ch in chs:
        for region in settings['regions']:
            for comp, df in cr_samples[ch][region].items():
                if df is None or not len(df):
                    continue
                win = df.query(bio.D_WINDOW)
                key = f'{region}_{ch}_' + ('combhadB' if comp in COMB_HADB else 'other')
                yields[key] = yields.get(key, 0.0) + float(win[bio.BASE_COL].sum())
    n_cr_bins = int(sum(m.sum() for m in tune.mask.values()))
    return rows, dict(yields=yields, n_cr_bins=n_cr_bins, n_fitted=len(tune.fitted))


def scan(make_cr_samples, cuts, sr_samples, settings, tuned, model_table, source_model, progress=print):
    """make_cr_samples(cut) -> {channel: {region: {component: DataFrame}}} (selected at the cut, BCS, classified,
    BASE_COL); cuts: candidate_cuts(...). A failing candidate is recorded (error column) and the scan goes on."""
    W = bm.ModelWeights(model_table)
    sr_shares = sr_class_shares(sr_samples)
    rows = []
    for i, (lab, cut) in enumerate(cuts):
        progress(f'[{i + 1}/{len(cuts)}] {cut}')
        try:
            cr = make_cr_samples(cut)
            dist = distance_columns(cr, sr_shares)
            res, info = evaluate(cr, sr_samples, settings, tuned, W, source_model)
        except Exception as err:                      # noqa: BLE001  (one candidate must not stop the scan)
            rows.append(dict(lab, cut=cut, channel='all', error=f'{type(err).__name__}: {err}'))
            continue
        for r in res:
            rows.append(dict(lab, cut=cut, **r, **dist['all' if '+' in r['channel'] else r['channel']],
                             n_cr_bins=info['n_cr_bins'], n_fitted=info['n_fitted'],
                             **{f'mc_{k}': v for k, v in info['yields'].items()}, error=''))
    out = pd.DataFrame(rows)
    if 'channel' in out:
        out['channel'] = out['channel'].where(~out['channel'].str.contains(r'\+'), 'all')
    return out
