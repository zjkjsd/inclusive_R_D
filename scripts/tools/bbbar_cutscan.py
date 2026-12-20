"""Skeleton step 4 (cutscan, 2026-12-12): the B7 tool (Use B, docs/PART_B_PLAN.md, section 9): for candidate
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
     and per channel): parameter block sqrt(g^T C g) / B, c block sqrt(sum_k (sum_bins D_k)^2) / B, total in quadrature.
Left out (PROVISIONAL, SKELETON): the transfer term u x D (u comes from the deferred cross-predictions); the
continuum priors are the nominal tuning's (5a must be rerun at the chosen cut); the luminosity scaling of I8.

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
    rows = []
    for i, (lab, cut) in enumerate(cuts):
        progress(f'[{i + 1}/{len(cuts)}] {cut}')
        try:
            cr = make_cr_samples(cut)
            res, info = evaluate(cr, sr_samples, settings, tuned, W, source_model)
        except Exception as err:                      # noqa: BLE001  (one candidate must not stop the scan)
            rows.append(dict(lab, cut=cut, channel='all', error=f'{type(err).__name__}: {err}'))
            continue
        for r in res:
            rows.append(dict(lab, cut=cut, **r, n_cr_bins=info['n_cr_bins'], n_fitted=info['n_fitted'],
                             **{f'mc_{k}': v for k, v in info['yields'].items()}, error=''))
    out = pd.DataFrame(rows)
    if 'channel' in out:
        out['channel'] = out['channel'].where(~out['channel'].str.contains(r'\+'), 'all')
    return out
