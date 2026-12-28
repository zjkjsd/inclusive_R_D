"""Loading and objectives of the BBbar tuning (M6.1; docs/details/BBBAR_FIT.md, section 2.7), shared by the
tuning (scripts/5_BBbkg_tuning.py) and the propagation of the c (scripts/5b_BBbkg_c_propagation.py).

Two halves:
  * loading (run by the analyst on the ntuples; data and MC are never passed to agents): `load_region`,
    `samples_of`, `read_continuum_priors`;
  * the objectives (testable on synthetic frames): `fit_model_axes`, `region_edges`, `build_cr_objective` (the
    joint control-region objective of one or more lepton channels: per region, channel and D_M interval one term;
    the BBbar model on every BB event, `bbbar_model.cr_sides`; per channel the fakeD normalization of each region
    (free, fitted with the D_M sidebands), the continuum prior of each region (normsys, width and shape from
    5a_continuum_priors.py) and the fakeTracks prior (normsys 20 %)), `build_sr_objective` and `data_histograms`.

Decisions: M6.3 (2026-12-04): one joint e + mu fit with shared physics parameters (option: one fit per channel),
CC-comb + WC-comb (option CC-comb alone), fit model kinematic-2d (options missm2-roe-2d and, for studies only,
kinematic-2d-plus-roe); addendum of 2026-12-03 (binning, MC statistics, normalizations).
"""
import contextlib
import datetime
import glob
import hashlib
import json
import os
import pickle
import socket
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bbbar_fit as bf            # noqa: E402
import bbbar_model as bm          # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MC_SCALE = 0.25                   # MC luminosity is 4x data
PID_COL = 'total_PIDweight'
BASE_COL = 'm5_base_weight'
D_WINDOW = '1.855 < D_M < 1.885'
D_SIDEBANDS = '(D_M < 1.85) or (1.9 < D_M)'
D_INTERVALS = (('win', D_WINDOW), ('sb', D_SIDEBANDS))
MISSM2, PDL, ROE = 'B0_recMissM2', 'p_D_l', 'B0_nROE_Tracks_my_mask'
DM = 'D_M'
VARIABLES = (MISSM2, PDL)
# Part A's rounding steps; D_M (0.005 GeV) only for the V3 monitor's v3-dm projection (v3-monitor, 2026-12-17)
AUTO_STEP = {MISSM2: 0.5, PDL: 0.1, DM: 0.005}
ROE_TAIL_START = 14                          # nROE bins 0, 1, ..., 13 and >= 14 (the old script)
ROE_EDGES = np.arange(-0.5, ROE_TAIL_START + 1.0, 1.0)     # with fold_overflow the last bin is >= 14
# 3D tuning target (B4-target, B4-binning, user 2026-12-08): p*_D, p*_l, cos theta*_Dl in the CMS, fixed edges shared by
# all regions and D_M intervals; the last edge stands for infinity (overflow folded into the edge bins)
PD3, PL3, COS3 = 'D_CMS_p', 'ell_CMS_p', 'B0_CMS_cos_angle_0_1'
KIN3D_AXES = (PD3, PL3, COS3)
PD3_EDGES = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.3, 1.7, 3.0])
PL3_UPPER_EDGES = np.array([0.4, 0.6, 0.9, 1.3, 1.7, 2.1, 3.0])   # after the per-channel lower edge (kept if above it)
PL3_STEP = 0.1                                                     # rounding of the lower edge (0.1 % quantile rule)
COS3_EDGES = np.array([-1.0, -0.3, 0.2, 0.6, 1.0])
SR_MIN_MC = 10                    # M5's SR bin rule: total expected events (all MC, base weights) >= 10
CR_REGIONS = ('CC-comb', 'WC-comb')
CHARGE = {'CC-comb': 'CC', 'WC-comb': 'WC', 'SR': 'CC', 'WC-tight': 'WC'}
FAKE_TRACKS_WIDTH = 0.20          # addendum 3 (user, 2026-12-03)
PRIORS_JSON = os.path.join(ROOT, 'BBbkg_weights', 'continuum_priors.json')
# fit models (M6.3): per model the histograms of every region and D_M interval: (suffix, axes, kind, alpha)
FIT_MODELS = {
    'kinematic-2d': (('', (MISSM2, PDL), 'poisson', 1.0),),
    'missm2-roe-2d': (('', (MISSM2, ROE), 'poisson', 1.0),),
    # study only: every event enters twice, so the deviance is not a likelihood and HESSE is not a covariance
    'kinematic-2d-plus-roe': (('', (MISSM2, PDL), 'poisson', 1.0), ('_roe', (ROE,), 'shape', 'alpha')),
    'kinematic-3d': (('', KIN3D_AXES, 'poisson', 1.0),),           # B4-target (T1), 2026-12-08
}
# the target that is shown as a check (prediction before / after, not fitted) next to a fit model (B4-target)
CHECK_MODELS = {'kinematic-3d': 'kinematic-2d'}
# the projections of the V3 monitor (variables not in the fit; v3-monitor, user 2026-12-17; scripts/tools/bbbar_v3.py):
# never fitted (not a --fit-model choice), each one poisson term per region, D_M interval and channel; Part A's
# automatic binning per interval (MissM2, p_D_l, and D_M with a 0.005 GeV step), the fixed nROE bins. The monitor also
# shows 'kinematic-2d' (MissM2 x p_D_l, the SR fit variables in 2D).
MONITOR_MODELS = {
    'v3-missm2': (('', (MISSM2,), 'poisson', 1.0),),
    'v3-pdl': (('', (PDL,), 'poisson', 1.0),),
    'v3-roe': (('', (ROE,), 'poisson', 1.0),),
    'v3-dm': (('', (DM,), 'poisson', 1.0),),
}
LOAD_COLUMNS = (MISSM2, PDL, ROE, DM) + KIN3D_AXES
# D* veto region of the SR selection (b10-dstveto, user 2026-12-26): m(D pi0) - m(D) of the event's best D* candidate
# (Recon_scripts/2_Reconstruction.py; -1 without one) inside this range, the complement of utilities.Dst_veto_cut
DST_VETO, DST_VETO_RANGE = 'DstVeto_massDiff_0', (0.135, 0.145)
# control sample of the muon ID efficiency table (utilities.lepton_efficiency_table): 'both' = two-photon in
# utilities.LEPTON_EFF_TWOPHOTON (low lab momentum), radiative mu mu outside (nominal, pid-switch 2026-12-23);
# 5_BBbkg_tuning.py --mu-eff-table sets the radiative one everywhere for a study (mu-dip). Electrons always use 'both'
# (two-photon and Bhabha)
MU_EFF_TABLES = ('both', 'Radmumu')
MU_EFF_TABLE = MU_EFF_TABLES[0]
OLD_MU_EFF_TABLE = 'TwophotonMumu'     # tunings before pid-switch: the two-photon tables at every momentum, for e and mu
CHUNK_ENTRIES = 500_000           # tree entries read at a time by _load_selected (chunk-load, 2026-12-23)


# ------------------------------------------------------------------------------------------------
# loading (on the analyst's machine)
# ------------------------------------------------------------------------------------------------
def _load(paths, tree, util, uproot):
    return uproot.concatenate([f'{p}:{tree}' for p in paths], library='pd', cut=util.offline_cut,
                              filter_branch=lambda b: b.name in util.all_relevant_variables)


def _chunks(paths, tree, util, uproot, entries=None):
    """The candidates of _load, at most `entries` (default CHUNK_ENTRIES) tree entries at a time."""
    return uproot.iterate([f'{p}:{tree}' for p in paths], library='pd', cut=util.offline_cut,
                          filter_branch=lambda b: b.name in util.all_relevant_variables,
                          step_size=entries or CHUNK_ENTRIES)


def _load_selected(paths, tree, cut, util, uproot):
    """The selected candidates (BDT, cut, BCS) of raw trees with little memory (chunk-load, 2026-12-23): BDT and cut
    run chunk by chunk, only the candidates that pass are kept, and the BCS runs once on all of them, so an event split
    between two chunks or files is treated correctly. Same candidates in the same order as _load +
    add_derived_variables + apply_mva_bcs; only the row labels differ."""
    kept = []
    for df in _chunks(paths, tree, util, uproot):
        if not len(df):
            continue
        util.add_derived_variables([df])
        with open(os.devnull, 'w') as null, contextlib.redirect_stdout(null):    # the BCS below prints the totals
            kept.append(util.apply_mva_bcs(df, util.training_variables, cut, library='lgbm', model='multiclass',
                                           bcs=None))
    if not kept:
        raise SystemExit(f'no candidates of {tree} pass the offline cut in {paths}')
    return util.apply_mva_bcs(pd.concat(kept, ignore_index=True), util.training_variables, cut, library=None)


SETTINGS_JSON = os.path.join(ROOT, 'scripts', 'tools', 'bbbar_settings.json')
SETTINGS_KEYS = ('fit_model', 'pd_forms', 'regions', 'channels', 'runs', 'tag', 'comb_cut')
ESTIMATORS = ('quasi', 'deviance')   # the tuning fit's estimator (bb-bias, 2026-12-16); settings key 'estimator'


def read_settings(path=None):
    """The provisional B5 settings (b5-settings, 2026-12-12): scripts/tools/bbbar_settings.json (or path)."""
    doc = json.load(open(path or SETTINGS_JSON))
    missing = [k for k in SETTINGS_KEYS if k not in doc]
    if missing:
        raise ValueError(f'read_settings: {path or SETTINGS_JSON} lacks {missing}')
    bad = [r for r in doc['regions'] if r not in CR_REGIONS]
    if bad:
        raise ValueError(f'read_settings: unknown control regions {bad}')
    out = {k: doc[k] for k in SETTINGS_KEYS}
    out['estimator'] = doc.get('estimator') or 'quasi'      # bb-bias (user 2026-12-16): 'quasi' or 'deviance'
    if out['estimator'] not in ESTIMATORS:
        raise ValueError(f'read_settings: estimator {out["estimator"]!r} not in {ESTIMATORS}')
    out['fakeD_tilt'] = doc.get('fakeD_tilt', False)        # wcsb-tilt nominal (tilt-nominal, user 2026-12-18)
    if not isinstance(out['fakeD_tilt'], bool):
        raise ValueError(f'read_settings: fakeD_tilt must be true or false, not {out["fakeD_tilt"]!r}')
    fix = doc.get('fix') or []                              # parameters fixed at their start values (trim, user 2026-12-26)
    if not isinstance(fix, list) or not all(isinstance(n, str) for n in fix) or len(set(fix)) != len(fix):
        raise ValueError(f'read_settings: fix must be a list of different parameter names, not {fix!r}')
    out['fix'] = list(fix)
    return out


def comb_cut(util, settings=None):
    """The control-region cut (CC-comb and WC-comb alike, I9): the settings' comb_cut, or utilities.lgb_comb."""
    cut = (settings if settings is not None else read_settings()).get('comb_cut')
    return util.lgb_comb if cut in (None, '') else cut


def custom_comb_cut(util, settings=None):
    """True when the control-region cut is not utilities.lgb_comb (CC-comb is then read from the raw trees)."""
    return normalize_cut(comb_cut(util, settings)) != normalize_cut(util.lgb_comb)


def region_cut(region, util, settings=None):
    return util.lgb_tight if region in ('SR', 'WC-tight') else comb_cut(util, settings)


def load_region(region, run, ch, samples_dir, wc_dir, util, uproot, data=False, open_sample=True):
    """(selected, open) candidates of one region, run and channel, as the plotting notebooks select them: the
    region's cut -> BCS, and BCS without a BDT cut (the reference sample of the automatic binning). MC gets the PID
    corrections (every region, user 2026-12-03) and BASE_COL = PID weight x MC_SCALE; data (None, None) in the SR.
    CC-comb: the open candidates are the selected ones, never the CC candidates without a BDT cut, which contain the
    SR (SR-blind): at lgb_comb because the *_comb trees are preselected with it, at another cut by construction
    (b7-cut, 2026-12-22).
    open_sample=False: the open candidates are not built (None; samples-cache, 2026-12-14: memory), and trees that
    need the BDT are read in chunks (_load_selected; chunk-load, 2026-12-23)."""
    bdt_file = os.path.join(samples_dir, f'4S_{run}_deimos_BDT_{ch}_3.root')
    lib, kw = 'lgbm', dict(model='multiclass')
    if region == 'CC-comb' and not custom_comb_cut(util):
        paths, tree = [bdt_file], f'{"Data" if data else "MC"}_{ch}_comb'
        lib, kw = None, {}
    elif region in ('CC-comb', 'WC-comb', 'WC-tight'):   # WC-tight: same trees as WC-comb, lgb_tight (wctight-check)
        # CC-comb at a cut other than lgb_comb (chosen at B7, bbbar_settings.json): the BDT ntuple's *_comb trees are
        # preselected with lgb_comb, so read the raw B0_<ch> trees and evaluate the BDT (b5-settings, 2026-12-12)
        paths = ([os.path.join(samples_dir, 'Data', f'4S_{run}_deimos_1.root')] if data else
                 sorted(glob.glob(os.path.join(wc_dir.format(run=run), '*.root'))))
        tree = f'B0_{ch}' if region == 'CC-comb' else f'B0_wc_{ch}'
    elif region == 'SR':
        if data:
            return None, None                                  # never unblinded (SR-blind, 2026-12-06)
        paths, tree = [bdt_file], f'MC_{ch}_loose'
    else:
        raise ValueError(region)
    cut = region_cut(region, util)
    if lib is not None and not open_sample:
        sel, opn = _load_selected(paths, tree, cut, util, uproot), None
    else:
        df = _load(paths, tree, util, uproot)
        util.add_derived_variables([df])
        sel = util.apply_mva_bcs(df, util.training_variables, cut, library=lib, **kw)
        if not open_sample:
            opn = None
        elif region == 'CC-comb' and lib is not None:          # raw B0_<ch> trees: no open data, they contain the SR
            opn = _cols(sel).copy()
        else:
            opn = util.apply_mva_bcs(df, util.training_variables, 'ell_p>0', library=None)
        del df
    if not data:                                               # the open sample stays unweighted (binning only)
        # nominal weight only (2026-12-08): the 100 default toys were never used and only cost time; n_variations=1,
        # not 0 (0 fails in sysvar, analyst run 2026-12-06); the nominal weight does not depend on the toys
        kw = dict(lepton_eff=MU_EFF_TABLE) if ch == 'mu' and MU_EFF_TABLE != MU_EFF_TABLES[0] else {}
        sel = util.apply_pid_corrections(df=sel, run=run, channel=ch, corr_col_name=PID_COL, n_variations=1, **kw)
        sel = sel.drop(columns=[c for c in sel.columns if c.startswith(PID_COL + '_')])
        sel[BASE_COL] = sel[PID_COL].to_numpy(dtype=float) * MC_SCALE
    return sel, opn


def _cols(df):
    return df[[c for c in LOAD_COLUMNS if c in df]]


def tuning_columns():
    """The columns the tuning reads from a classified MC sample (S1, 2026-12-08): the axes of every fit model, D_M,
    the base and PID weights, the continuum flag and the model's columns."""
    return list(dict.fromkeys(list(LOAD_COLUMNS) + [BASE_COL, PID_COL, bm.QQ_COL] + bm.model_columns()))


def slim(samples):
    """{component: DataFrame} with only `tuning_columns` (memory: the ntuples carry ~130 branches)."""
    keep = tuning_columns()
    return {k: (None if df is None else df[[c for c in keep if c in df]]) for k, df in samples.items()}


def samples_of(region, ch, runs, samples_dir, wc_dir, util, uproot, model, data_binning=True, with_data=False,
               slim_columns=False, open_sample=True):
    """Classified MC samples {component: DataFrame} of a region (every component classified with both sides), the
    open reference candidates (MC and, outside the SR and with data_binning, data) for the binning, and with
    with_data the selected data candidates of the region (None in the SR). slim_columns: keep only the columns the
    tuning reads (5_BBbkg_tuning.py; S1, 2026-12-08). open_sample=False: no open candidates (None returned)."""
    mc, opn, dat = [], [], []
    for run in runs:
        s, o = load_region(region, run, ch, samples_dir, wc_dir, util, uproot, open_sample=open_sample)
        mc.append(s)
        if open_sample:
            opn.append(_cols(o))
        if region != 'SR' and (data_binning or with_data):
            sd, od = load_region(region, run, ch, samples_dir, wc_dir, util, uproot, data=True,
                                 open_sample=open_sample and data_binning)
            if data_binning and open_sample:
                opn.append(_cols(od))
            dat.append(_cols(sd))
    df = pd.concat(mc, ignore_index=True)
    samples = util.classify_mc_dict(df, ch, template=False)
    scope = {comp: ('D', 'ell') for comp in samples if comp != 'bkg_continuum'} if region != 'SR' else None
    bm.classify_samples(samples, model, scope=scope)
    if slim_columns:
        samples = slim(samples)
    data = pd.concat(dat, ignore_index=True) if dat else None
    return samples, (pd.concat(opn, ignore_index=True) if opn else None), data


def split_dst_veto(samples):
    """(outside, inside) of the D* veto region, both {component: DataFrame}, of selected SR samples (b10-dstveto). The
    variable belongs to the event, so it does not matter that the best candidate was chosen before this cut."""
    outside, inside = {}, {}
    for comp, df in samples.items():
        if df is None or not len(df):
            continue
        if DST_VETO not in df:
            raise ValueError(f'{comp}: no column {DST_VETO} for the D* veto region')
        x = df[DST_VETO].to_numpy(dtype=float)
        if np.isnan(x).any():
            print(f'WARNING: {comp}: {int(np.isnan(x).sum())} candidates without a value of {DST_VETO}; they stay in the SR')
        m = (x >= DST_VETO_RANGE[0]) & (x <= DST_VETO_RANGE[1])
        outside[comp], inside[comp] = df[~m], df[m]
    return outside, inside


def normalize_cut(cut):
    return ' '.join(str(cut).split())


def read_continuum_priors(path, util, channels, regions=CR_REGIONS, placeholder=None):
    """{(region, channel): entry} from 5a_continuum_priors.py, checked against the regions' current cuts."""
    doc = json.load(open(path)) if os.path.exists(path) else {'entries': {}}
    out = {}
    for region in regions:
        cut = normalize_cut(region_cut(region, util))
        for ch in channels:
            e = doc['entries'].get(f'{region}|{ch}')
            if e is not None and normalize_cut(e['selection']) == cut:
                out[(region, ch)] = e
            elif placeholder is not None:
                print(f'WARNING: no continuum prior for {region} {ch} at the cut {cut}: placeholder width {placeholder}')
                out[(region, ch)] = dict(n=placeholder, delta=0.0, selection=cut, placeholder=True)
            else:
                raise SystemExit(f'no continuum prior for {region} {ch} at the current cut {cut} in {path}: run '
                                 f'scripts/5a_continuum_priors.py (or pass --continuum-placeholder WIDTH)')
    return out


def check_other_tdtl(samples):
    """bkg_other_TDTl must be empty (a check of the classification, user 2026-12-03): stop otherwise.
    samples: {channel: {region: {component: DataFrame}}}."""
    bad = {(ch, r): len(s[r]['bkg_other_TDTl']) for ch, s in samples.items() for r in s
           if s[r].get('bkg_other_TDTl') is not None and len(s[r]['bkg_other_TDTl'])}
    if bad:
        raise SystemExit(f'bkg_other_TDTl is not empty {bad}: the truth classification misses some candidates; '
                         f'fix utilities.classify_mc_dict first')


# ------------------------------------------------------------------------------------------------
# binning and objectives (testable without the ntuples)
# ------------------------------------------------------------------------------------------------
def fit_model_axes(fit_model):
    """The histograms of a fit model (FIT_MODELS) or of a V3 monitor projection (MONITOR_MODELS)."""
    if fit_model in MONITOR_MODELS:
        return MONITOR_MODELS[fit_model]
    if fit_model not in FIT_MODELS:
        raise ValueError(f'unknown fit model {fit_model}; choices {list(FIT_MODELS)}')
    return FIT_MODELS[fit_model]


def lepton_lower_edge(frames):
    """Lower p*_l edge of the 3D target (B4-binning): Part A's 0.1 % quantile (at least AUTO_MIN_TAIL candidates
    below), rounded down to PL3_STEP, from the reference candidates of all regions and intervals of one channel."""
    return float(bf.auto_edges(frames, (PL3,), steps=(PL3_STEP,), n=(1,))[0][0])


def pl3_edges(lower):
    """p*_l edges of the 3D target from the channel's lower edge: the fixed edges above it (B4-binning; for
    electrons, lower edge ~0.2 GeV, the edge at 0.4 stays; for muons, ~0.4 GeV, it goes)."""
    up = PL3_UPPER_EDGES[PL3_UPPER_EDGES > lower + 1e-9]
    return np.round(np.concatenate([[lower], up]), 10)


def axis_edges(frames, var, pl_lower=None):
    """One axis: Part A's automatic rule (MissM2, p_D_l; D_M of the V3 monitor), the fixed nROE bins or the fixed 3D-target edges (p*_l
    with the channel's lower edge pl_lower, computed from `frames` if None)."""
    if var == ROE:
        return ROE_EDGES.copy()
    if var == PD3:
        return PD3_EDGES.copy()
    if var == COS3:
        return COS3_EDGES.copy()
    if var == PL3:
        return pl3_edges(lepton_lower_edge(frames) if pl_lower is None else pl_lower)
    return bf.auto_edges(frames, (var,), steps=(AUTO_STEP[var],), n=(bf.AUTO_NBINS[0],))[0]


def region_edges(frames, fit_model='kinematic-2d', pl_lower=None):
    """{(kind, suffix): edges tuple} of one region from its reference frames (data and MC, open cut, BCS), per D_M
    interval separately (addendum 1); the 3D target's fixed edges are the same in every interval (pl_lower: the
    channel's p*_l lower edge, see all_edges)."""
    out = {}
    for kind, cut in D_INTERVALS:
        sub = [f.query(cut) for f in frames if f is not None and len(f)]
        for suffix, axes, _, _ in fit_model_axes(fit_model):
            out[(kind, suffix)] = tuple(axis_edges(sub, v, pl_lower=pl_lower) for v in axes)
    return out


def all_edges(samples, open_samples=None, regions=CR_REGIONS + ('SR',), fit_model='kinematic-2d', sr_model=None):
    """{channel: {(region, kind, suffix): edges}}; reference: open_samples {channel: {region: DataFrame}} or, without
    them, the classified samples themselves. The SR uses `sr_model` (default kinematic-2d: the SR fit variables)."""
    out = {}
    for ch, s in samples.items():
        out[ch] = {}
        frames_of = {}
        for region in regions:
            if region not in s:
                continue
            ref = (open_samples or {}).get(ch, {}).get(region)
            frames_of[region] = [ref] if ref is not None else [d for d in s[region].values() if d is not None and len(d)]
        pl_lower = None
        if any(PL3 in axes for _, axes, _, _ in fit_model_axes(fit_model)) and set(frames_of) - {'SR'}:
            # one p*_l lower edge per channel: all non-SR regions and both D_M intervals (B4-binning)
            pl_lower = lepton_lower_edge([f for r, fr in frames_of.items() if r != 'SR' for f in fr])
        for region, frames in frames_of.items():
            fm = (sr_model or 'kinematic-2d') if region == 'SR' else fit_model
            for (kind, suffix), e in region_edges(frames, fm, pl_lower=pl_lower).items():
                out[ch][(region, kind, suffix)] = e
    return out


def term_name(region, kind, ch, suffix=''):
    return f'{region}_{kind}_{ch}{suffix}'


def build_cr_objective(samples, edges, priors, W, regions=CR_REGIONS, fit_model='kinematic-2d', alpha=1.0,
                       fitted=None, no_prior=(), fake_tracks_width=FAKE_TRACKS_WIDTH, start_over=None,
                       fakeD_tilt=False, fakeD_win=False):
    """The tuning objective of the channels in `samples` ({channel: {region: {component: DataFrame}}}, BASE_COL on
    every frame): per channel, region, D_M interval (and histogram of the fit model) one term; the BBbar model on
    every BB event (bbbar_model.cr_sides); per channel the free fakeD normalization of each region, the continuum
    prior of each region and the fakeTracks prior. Physics parameters are shared by all channels (M6.3).
    fitted : the fitted parameters (default: every M2 parameter but nu_nonres, and every Norm).
    fakeD_tilt : add the fake-D p*_D tilt (wcsb-tilt, user 2026-12-18): per region and channel a free coefficient
    tilt_fakeD_<region>_<ch> (bbbar_fit 'coef' Norm) of a twin of every BB fake-D Part (bbbar_fit.tilt_part).
    fakeD_win : add a free window factor of the fake D per region (fdwin study, user 2026-12-20): the BB fake D of
    the D_M window terms goes in the group <fakeD group> + WIN_SUFFIX, scaled by norm_fakeD_<region>_<ch> (and its
    tilt) as before and also by win_fakeD_<region> (one 'free' Norm per region, shared by the channels); the
    sidebands' fake D is not scaled by it. A free fake-D window / sideband ratio per region."""
    terms, parts, fixed, fixed_w2, raw, norms = [], {}, {}, {}, {}, []
    for ch, by_region in samples.items():
        for region in regions:
            s = by_region[region]
            for kind, cut in D_INTERVALS:
                for suffix, axes, tkind, a in fit_model_axes(fit_model):
                    t = bf.Term(term_name(region, kind, ch, suffix), region, axes, edges[ch][(region, kind, suffix)],
                                kind=tkind, alpha=float(alpha if a == 'alpha' else a), cut=cut, fold_overflow=True)
                    parts[t.name], fixed[t.name], fixed_w2[t.name] = [], {}, {}
                    raw[t.name] = np.zeros(t.n_bins)
                    for comp, df in s.items():
                        if df is None or not len(df):
                            continue
                        for rows, sides, group in bm.cr_sides(comp, df):
                            sub = df[rows]
                            g = bm.group_name(group, region, ch)
                            if fakeD_win and group == 'fakeD' and kind == 'win':
                                g += bf.WIN_SUFFIX
                            if sides is None:
                                h, w2, rr = bf.histogram(t, sub, BASE_COL)
                                fixed[t.name][g] = fixed[t.name].get(g, 0) + h
                                fixed_w2[t.name][g] = fixed_w2[t.name].get(g, 0) + w2
                            else:
                                missing = [x for x in sides if f'{x}_m_class' not in sub]
                                if missing:
                                    raise ValueError(f'{comp} in {region} {ch} is not classified on side(s) '
                                                     f'{missing}: run bbbar_model.classify_samples with both sides')
                                p = bf.make_part(t, sub, BASE_COL, comp, sides, g)
                                parts[t.name].append(p)
                                if fakeD_tilt and group == 'fakeD':
                                    parts[t.name].append(bf.tilt_part(p))
                                rr = np.bincount(p.bins, minlength=t.n_bins).astype(float)
                            raw[t.name] += rr
                    terms.append(t)
            pr = priors[(region, ch)]
            gfd = bm.group_name('fakeD', region, ch)
            base = (gfd, gfd + bf.WIN_SUFFIX) if fakeD_win else (gfd,)
            tilt = tuple(g + bf.TILT_SUFFIX for g in base) if fakeD_tilt else ()
            norms.append(bf.Norm(f'norm_fakeD_{region}_{ch}', base + tilt, 'free'))
            if fakeD_tilt:
                norms.append(bf.Norm(f'tilt_fakeD_{region}_{ch}', tilt, 'coef'))
            norms.append(bf.Norm(f'theta_qq_{region}_{ch}', (bm.group_name('qq', region, ch),), 'normsys',
                                 width=float(pr['n']), shape=float(pr.get('delta', 0.0) or 0.0)))
        norms.append(bf.Norm(f'theta_fakeTracks_{ch}', (bm.group_name('fakeTracks', None, ch),), 'normsys',
                             width=fake_tracks_width))
    if fakeD_win:
        for region in regions:
            gw = [bm.group_name('fakeD', region, ch) + bf.WIN_SUFFIX for ch in samples]
            norms.append(bf.Norm(bm.WIN_NORM.format(region=region),
                                 tuple(gw) + (tuple(g + bf.TILT_SUFFIX for g in gw) if fakeD_tilt else ()), 'free'))
    if fitted is None:
        fitted = list(bf.DEFAULT_FITTED) + [nm.name for nm in norms]
    return bf.Objective(terms, parts, fixed, W, raw_mc=raw, min_mc=1, norms=norms, fixed_w2=fixed_w2,
                        fitted=fitted, no_prior=no_prior, start_over=start_over)


def start_overrides(pd_a_start=0.0, pv_up=False):
    """The start values of a tuning that differ from bbbar_model.start_params: pd_A (config pd_a_start) and, in a
    --pv-up tuning, k_pv at its prior centre bm.PV_START (b6-dplus, 2026-12-21). The objective's Barlow-Beeston-lite
    MC variance is built at these values, so every rebuild of a tuning's objective uses them."""
    out = {'pd_A': float(pd_a_start or 0.0)}
    if pv_up:
        out[bm.PV_PARAM] = bm.PV_START
    return out


def companion_files(tuning):
    """The files that belong to a nominal joint tuning bbbar_tuning_<tag>_mx.json, by name: {'alternative': the bins
    form, 'cc' / 'wc': the CC-comb-only and WC-comb-only tunings, 'v4': the V4 verdict of script 13}; {} for another name."""
    folder, base = os.path.split(tuning)
    if not (base.startswith('bbbar_tuning_') and base.endswith('_mx.json') and '_CC+WC_' in base):
        return {}
    tag = base[len('bbbar_tuning_'):-len('_mx.json')]
    names = dict(alternative=f'bbbar_tuning_{tag}_bins.json', cc=f'bbbar_tuning_{tag.replace("_CC+WC_", "_CC_")}.json',
                 wc=f'bbbar_tuning_{tag.replace("_CC+WC_", "_WC_")}.json', v4=f'bbbar_v4_{tag.replace("_CC+WC_", "_xpred_")}.json')
    return {k: os.path.join(folder, v) for k, v in names.items()}


def tuning_settings(tuning):
    """The settings of a tuning JSON of scripts/5_BBbkg_tuning.py (path or dict) that the M5 propagation
    (5b_BBbkg_c_propagation.py) must share with it (5b-align, user 2026-12-10): fit model, regions, channels, runs,
    joint channels, alpha, no_prior, the continuum priors {(region, channel): entry}, the control-region edges
    {channel: {(region, kind, suffix): edges}} from its binning, and the fitted parameters = its free parameters but
    nu_nonres (held at its boundary in M5, section 9.2), in the order of bbbar_model.PARAMETERS and then the Norms;
    tuned: every parameter's fitted value (the linearization point of 5b-relin); pv_up: k_pv fitted (b6-dplus;
    start_over then holds its start bm.PV_START); dplus_up: the study factor k_dpup fitted (b6-dplus-diag)."""
    doc = json.load(open(tuning)) if isinstance(tuning, str) else tuning
    cfg, binning, par = doc['config'], doc['binning'], doc['parameters']
    fit_model, regions, channels = cfg['fit_model'], tuple(cfg['regions']), list(cfg['channels'])
    edges = {}
    for ch in channels:
        edges[ch] = {}
        for region in regions:
            for kind, _ in D_INTERVALS:
                for suffix, axes, _, _ in fit_model_axes(fit_model):
                    name = term_name(region, kind, ch, suffix)
                    if name not in binning:
                        raise ValueError(f'tuning_settings: the tuning has no binning for term {name}')
                    e = binning[name]
                    if len(e) != len(axes):
                        raise ValueError(f'tuning_settings: term {name} has {len(e)} axes, fit model {fit_model} '
                                         f'{len(axes)}')
                    edges[ch][(region, kind, suffix)] = tuple(np.asarray(x, dtype=float) for x in e)
    physics = [n for n in bm.PARAMETERS if n in par and n != 'nu_nonres']
    norms = [n for n in par if n not in bm.PARAMETERS]
    priors = {}
    for k, v in cfg.get('continuum_priors', {}).items():
        r, c = k.split('|')
        priors[(r, c)] = v
    return dict(fit_model=fit_model, regions=regions, channels=channels, runs=list(cfg.get('runs') or []),
                joint_channels=bool(cfg.get('joint_channels', True)),
                alpha=float(cfg['alpha']) if cfg.get('alpha') is not None else 1.0,
                no_prior=tuple(cfg.get('no_prior') or ()), priors=priors, cr_edges=edges,
                fitted=physics + norms, pd_form=cfg.get('pd_form'), fixed=list(cfg.get('fixed') or []),
                comb_cut=cfg.get('comb_cut'), tuned={k: float(v['value']) for k, v in par.items()},
                start_over=start_overrides(cfg.get('pd_a_start'), bool(cfg.get('pv_up', False))),
                estimator=cfg.get('estimator') or 'deviance',   # tunings before 2026-12-16: the deviance (bb-bias)
                fakeD_tilt=bool(cfg.get('fakeD_tilt', False)),  # wcsb-tilt (2026-12-18); older tunings: none
                fakeD_win=bool(cfg.get('fakeD_win', False)),    # fdwin study (2026-12-20); older tunings: none
                pv_up=bool(cfg.get('pv_up', False)),            # b6-dplus k_pv (2026-12-21); older tunings: none
                dplus_up=bool(cfg.get('dplus_up', False)),      # b6-dplus-diag k_dpup (2026-12-21, study)
                mu_eff_table=cfg.get('mu_eff_table') or OLD_MU_EFF_TABLE,   # pid-switch, mu-dip (2026-12-23)
                lepton_twophoton=cfg.get('lepton_twophoton'))   # pid-switch (2026-12-23); older tunings: none


def check_lepton_eff(settings, util):
    """Raise when a tuning (tuning_settings) was made with other lepton ID efficiency tables than the ones load_region
    uses now: another muon table (mu-dip) or another region of the two-photon sample (pid-switch, 2026-12-23; tunings
    before it used the two-photon tables everywhere). The content of the tables is not compared."""
    then = settings.get('mu_eff_table') or OLD_MU_EFF_TABLE, settings.get('lepton_twophoton')
    now = MU_EFF_TABLE, util.LEPTON_EFF_TWOPHOTON
    if then == now:
        return
    if then[0] == OLD_MU_EFF_TABLE or then[1] != now[1]:
        raise ValueError(f'the tuning was made with other lepton ID corrections (muon table, region of the two-photon '
                         f'sample: {then}) than the samples are loaded with now {now} (pid-switch): rerun '
                         f'5a_continuum_priors.py and 5_BBbkg_tuning.py')
    raise ValueError(f'the tuning was made with the muon efficiency table {then[0]}, the samples are loaded with {now[0]}: '
                     f'a study tuning (5_BBbkg_tuning.py --mu-eff-table), not for this script')


def check_comb_cut(settings, util):
    """Raise when a tuning (tuning_settings) was made at another control-region cut than the current one
    (bbbar_settings.json; b5-settings), or with other lepton ID efficiency tables than the ones loaded now (pid-switch).
    Tunings from before b5-settings record no cut: lgb_comb is assumed."""
    check_lepton_eff(settings, util)
    then = normalize_cut(settings.get('comb_cut') or util.lgb_comb)
    now = normalize_cut(comb_cut(util))
    if then != now:
        raise ValueError(f'the tuning was made at the control-region cut {then!r}, the settings now give {now!r}: '
                         f'rerun 5_BBbkg_tuning.py (and 5a) at the current cut')


def build_sr_objective(sr_samples, edges, tune, W):
    """The SR terms of the channels in sr_samples ({channel: {component: DataFrame}}; D_M window and sidebands):
    the model on comb + hadB only (bbbar_model.sr_sides), the rest fixed; no MC-statistics term (only nu and the
    derivatives are used). Returns (objective, {term: mask of bins with >= SR_MIN_MC expected events})."""
    terms, parts, fixed, masks = [], {}, {}, {}
    for ch, s in sr_samples.items():
        for kind, cut in D_INTERVALS:
            t = bf.Term(term_name('SR', kind, ch), 'SR', VARIABLES, edges[ch][('SR', kind, '')], cut=cut,
                        fold_overflow=True)
            parts[t.name] = bf.make_parts(t, s, BASE_COL)
            fixed[t.name], _ = bf.fixed_histogram(t, s, BASE_COL)
            total = fixed[t.name].copy()
            for p in parts[t.name]:
                np.add.at(total, p.bins, p.base)
            masks[t.name] = total >= SR_MIN_MC
            terms.append(t)
    sr = bf.Objective(terms, parts, fixed, W, min_mc=0, fitted=tune.fitted, theta0=tune.theta0, mc_stat=False)
    return sr, masks


def data_histograms(obj, data):
    """{term: data histogram} of an objective's terms from the selected data candidates {channel: {region: df}}
    (term names region_kind_channel[suffix])."""
    out = {}
    for t in obj.terms:
        df = data[term_channel(t)][t.region]
        if t.cut:
            df = df.query(t.cut)
        b = t.bin_index(df)
        out[t.name] = np.bincount(b[b >= 0], minlength=t.n_bins).astype(float)
    return out


def term_channel(t):
    """The lepton channel of a term name region_kind_channel[suffix]."""
    return t.name[len(f'{t.region}_') :].split('_')[1]


def move_to(obj, values):
    """Set an objective's theta0 to `values` after it was built at the tuning's start values: what was frozen at
    the build (the Barlow-Beeston-lite sum w^2, the masks) stays the tuning's (tuning-objective, 2026-12-13)."""
    obj.theta0 = {**obj.theta0, **values}
    obj.invalidate()
    return obj


def tuning_free_parameters(doc):
    """The tuning's free parameters in the order of tuning_settings, nu_nonres first when it was free (the toys and
    the profile scans fit what the tuning fitted)."""
    ts = tuning_settings(doc)
    par = doc['parameters']
    fitted = list(ts['fitted'])
    if 'nu_nonres' in par and not par['nu_nonres'].get('fixed', False):
        fitted.insert(0, 'nu_nonres')
    return fitted


def tuning_objective(samples, doc, W):
    """The tuning's objective on samples {channel: {region: {component: DataFrame}}} (tuning_settings: fit model,
    regions, channels, CR edges, continuum priors, alpha, no_prior), theta0 = the tuned values, fitted = the
    tuning's free parameters (joint e + mu tunings only). Built at the tuning's own start values (defaults, pd_A =
    config pd_a_start) and only then moved to the tuned values: the Barlow-Beeston-lite MC variance (sum w^2) is
    frozen at the start values when the objective is built, so this reproduces the deviance the tuning minimized
    (built at the tuned values, it differed by 5.4 on the synthetic test tuning; tuning-objective, 2026-12-13).
    estimator: the tuning's (config 'estimator'; 'deviance' for tunings before 2026-12-16, bb-bias)."""
    ts = tuning_settings(doc)
    if ts['joint_channels'] is not True:
        raise ValueError('implemented for the joint e + mu tuning only')
    missing = set(ts['channels']) - set(samples)
    if missing:
        raise ValueError(f'samples lack channels {sorted(missing)}')
    edges = {ch: dict(ts['cr_edges'][ch]) for ch in ts['channels']}
    obj = build_cr_objective({ch: samples[ch] for ch in ts['channels']}, edges, ts['priors'], W,
                             regions=ts['regions'], fit_model=ts['fit_model'], alpha=ts['alpha'],
                             no_prior=ts['no_prior'],
                             start_over=ts['start_over'], fakeD_tilt=ts['fakeD_tilt'],
                             fakeD_win=ts['fakeD_win'])
    move_to(obj, ts['tuned'])
    names = set(bm.PARAMETERS) | {nm.name for nm in obj.norms}
    fitted = tuning_free_parameters(doc)
    unknown = [n for n in fitted if n not in names]
    if unknown:
        raise ValueError(f'the tuning fitted parameters this objective does not have: {unknown}')
    obj.fitted = fitted
    obj.estimator = ts['estimator']                 # toys and scans fit as the tuning did (bb-bias, 2026-12-16)
    return obj


def load_tuning_samples(tuning, samples_dir, wc_dir, with_data=False):
    """(samples {channel: {region: {component: DataFrame}}}, ModelTable, data {channel: {region: DataFrame}} or None)
    of a tuning's channels, regions and runs, read like the tuning (slim columns; no binning candidates). Checks
    that the CR cut is still the tuning's."""
    import uproot
    import utilities as util
    ts = tuning_settings(tuning)
    check_comb_cut(ts, util)
    model_table = bm.ModelTable()
    samples, data = {}, ({} if with_data else None)
    for ch in ts['channels']:
        samples[ch] = {}
        if with_data:
            data[ch] = {}
        for r in ts['regions']:
            print(f'channel {ch}: loading {r}' + (' (MC and data)' if with_data else ''))
            samples[ch][r], _, d = samples_of(r, ch, ts['runs'], samples_dir, wc_dir, util, uproot, model_table,
                                              data_binning=False, with_data=with_data, slim_columns=True,
                                              open_sample=False)
            if with_data:
                data[ch][r] = d
    return samples, model_table, data


# ------------------------------------------------------------------------------------------------
# samples cache of the batch drivers (samples-cache, user 2026-12-14): one job loads and slims the tuning's samples,
# the toy and scan jobs read the file (memory: the raw WC trees and the BDT evaluation need > 4 GB, the slim samples
# far less; time: the loading is done once)
# ------------------------------------------------------------------------------------------------
SAMPLES_CACHE_VERSION = 1
TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
# the code that loads, selects and classifies the samples: a change of any of them makes a new cache
SAMPLES_CACHE_CODE = ('utilities.py', 'bbbar_io.py', 'bbbar_model.py', 'bbbar_settings.json', 'pdg_match.py',
                      'decay_table.py')
# files the loading reads besides the ntuples (the paths as utilities.py, pdg_match.py and decay_table.py use them;
# test_samples_cache checks that utilities.py still names these): the LightGBM model of apply_mva_bcs, the PID tables
# of apply_pid_corrections, the PDG table and the decay file of the ModelTable
SAMPLES_CACHE_LGBM = '/home/belle/zhangboy/inclusive_R_D/BDTs/LightGBM/lgbm_multiclass_v3.txt'
SAMPLES_CACHE_PID_DIR = '/home/belle/zhangboy/inclusive_R_D/MC16_sys_tables/MC16_pid_tables'


def sample_input_files(tuning, samples_dir, wc_dir, with_data=True):
    """The ntuples load_tuning_samples reads for a tuning (some may not exist: then they are not read either)."""
    cfg = (json.load(open(tuning)) if isinstance(tuning, str) else tuning)['config']
    files = []
    for run in cfg.get('runs') or []:
        files += [os.path.join(samples_dir, f'4S_{run}_deimos_BDT_{ch}_3.root') for ch in cfg['channels']]
        files += sorted(glob.glob(os.path.join(wc_dir.format(run=run), '*.root')))
        if with_data:
            files.append(os.path.join(samples_dir, 'Data', f'4S_{run}_deimos_1.root'))
    return files


def samples_aux_files():
    """The non-ntuple files the loading reads (see SAMPLES_CACHE_LGBM); missing ones count as 'missing'."""
    import decay_table as dt
    import pdg_match as pm
    return ([SAMPLES_CACHE_LGBM, pm.DEFAULT_TABLE_CSV, dt.DEFAULT_DEC, dt.DEFAULT_PDL]
            + sorted(glob.glob(os.path.join(SAMPLES_CACHE_PID_DIR, '*.csv'))))


def samples_fingerprint(tuning, samples_dir, wc_dir, with_data=True):
    """16 hex digits that change with the tuning JSON's content, the loading code (SAMPLES_CACHE_CODE), the sample
    folders, and the name, size and modification time of every input ntuple and of samples_aux_files() (the BDT,
    the PID tables, the PDG table and the decay file)."""
    h = hashlib.sha256(f'v{SAMPLES_CACHE_VERSION}|data={bool(with_data)}|{samples_dir}|{wc_dir}'.encode())
    for p in [tuning] + [os.path.join(TOOLS_DIR, c) for c in SAMPLES_CACHE_CODE]:
        h.update(os.path.basename(p).encode())
        h.update(open(p, 'rb').read() if os.path.exists(p) else b'missing')
    for f in sample_input_files(tuning, samples_dir, wc_dir, with_data) + samples_aux_files():
        try:
            st = os.stat(f)
            h.update(f'{f}|{st.st_size}|{st.st_mtime_ns}'.encode())
        except FileNotFoundError:
            h.update(f'{f}|missing'.encode())
    return h.hexdigest()[:16]


def samples_cache_path(work_dir, tuning, fingerprint):
    """work_dir/cache/samples_<tuning tag>_<fingerprint>.pkl (git-ignored with work_dir)."""
    tag = os.path.basename(tuning).replace('bbbar_tuning_', '').rsplit('.json', 1)[0]
    return os.path.join(work_dir, 'cache', f'samples_{tag}_{fingerprint}.pkl')


def write_samples_cache(path, tuning, samples_dir, wc_dir, fingerprint, loaded=None):
    """Load (or take `loaded` = (samples, ModelTable, data)) and pickle {meta, samples, model_table, data} to path
    (written to a temporary file, then renamed: a half-written cache is never read). Returns the meta."""
    t0 = time.time()
    if loaded is None:
        loaded = load_tuning_samples(tuning, samples_dir, wc_dir, with_data=True)
    samples, model_table, data = loaded
    meta = dict(version=SAMPLES_CACHE_VERSION, fingerprint=fingerprint, tuning=os.path.abspath(tuning),
                samples_dir=samples_dir, wc_dir=wc_dir, with_data=data is not None,
                date=datetime.datetime.now().isoformat(timespec='seconds'), load_seconds=round(time.time() - t0, 1),
                written_by='scripts/tools/bbbar_io.py (write_samples_cache)')
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    # unique per host and process: two prepare jobs (e.g. toys and scans started together) never share a temporary
    # file; the same inputs give the same content, the last rename wins
    tmp = f'{path}.tmp.{socket.gethostname()}.{os.getpid()}'
    try:
        with open(tmp, 'wb') as f:
            pickle.dump(dict(meta=meta, samples=samples, model_table=model_table, data=data), f,
                        protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):      # a failed write leaves no partial file behind
            os.remove(tmp)
    return meta


def read_samples_cache(path, fingerprint=None):
    """(samples, ModelTable, data) from a samples cache; with `fingerprint`, refuses a cache made from other inputs."""
    with open(path, 'rb') as f:
        c = pickle.load(f)
    meta = c.get('meta', {})
    if meta.get('version') != SAMPLES_CACHE_VERSION:
        raise SystemExit(f'{path}: samples cache version {meta.get("version")}, expected {SAMPLES_CACHE_VERSION}: '
                         'delete it and run the command again')
    if fingerprint is not None and meta.get('fingerprint') != fingerprint:
        raise SystemExit(f'{path}: made from other inputs (fingerprint {meta.get("fingerprint")}, now {fingerprint}: '
                         'the tuning, the loading code or the ntuples changed since): run the command again, '
                         'it prepares a new cache')
    return c['samples'], c['model_table'], c['data']
