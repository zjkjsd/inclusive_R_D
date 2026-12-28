"""BBbar background model: line lookup and model classes of B decays (B1 model code, point M1).

Every B decay of an event (side, b_abs, 7-slot daughter list) is turned into
  - its row of the PDG comparison table `csv_output/b_mode_pdg_table.csv` (exclusive decays),
  - its nominal correction c (from the decay's own row; anti-B rows included),
  - its model class, the parameters that scale it and whether the 4.1/4.2 toys draw its sigma_c.

Rules: `docs/details/BBBAR_MODEL.md`, section 4; decisions: `docs/details/DECISIONS_LOG.md`, M1, M1-a (2026-11-30), built on
B1 pieces 3 and 4 (same file, sections 4 and 5). Precedence of the classes:
veto -> semileptonic -> inclusive -> measured (by `how`) -> theta family -> N2 D_s class -> N2 -> N1 ->
charmless. PYTHIA decays: N2 (cc pair: >= 2 open-charm hadrons or a charmonium), N1 (one open-charm
hadron; split into eps 'same' / 'other' / 'rest'), charmless.

Needs numpy, pandas, `decay_table` and `pdg_match` only. The weights themselves (parameters, eps,
theta, D1 table, r_SL, r_broad+gap) are point M2.

Main entry points
-----------------
ModelTable                 the PDG table with a model class per row, and the lookup.
classify_lists(d, b_abs)   model class of B decays given as (n, 7) daughter arrays.
classify_side(df, side)    the same on ntuple columns '<side>_<511|521>_<i>_daughterPDG'.
classify_samples(samples)  adds the class columns to the components in scope (comb: both B; hadB: one).
classify_mode_tables(...)  the same on the tables of `decay_table.load_mode_tables`.
class_shares(...)          yield share per class group, per region and table (the M1 share table).
"""
from dataclasses import dataclass
import json
import os

import numpy as np
import pandas as pd

import decay_table as dt
import pdg_match as pm

# --------------------------------------------------------------------------------------------
# Particle groups (absolute PDG codes)
# --------------------------------------------------------------------------------------------
D_DST = frozenset({411, 421, 413, 423})                 # D, D* (charged and neutral)
D_CHARGED = frozenset({411, 413})
D_NEUTRAL = frozenset({421, 423})
D_NARROW = frozenset({10413, 10423, 415, 425})          # D1(2420), D2*(2460)
D_BROAD = frozenset({10411, 10421, 20413, 20423})       # D0*, D1'
DS_FAMILY = frozenset({431, 433, 10431, 20433, 10433, 435})   # as truth_analysis.DS_FAMILY
PIONS = frozenset({111, 211})
ETA = 221
KAONS = frozenset({321, 311, 310, 130})
K_STAR = frozenset({313, 323})
LEPTONS_NU = frozenset({11, 12, 13, 14, 15, 16})

# --------------------------------------------------------------------------------------------
# Model classes
# --------------------------------------------------------------------------------------------
# code -> (parameters that scale it, toy draw of sigma_c, group of the share table)
#   parameters: 'c' = fixed nominal c only; names joined by ',' multiply c (N1, N2, r_s, theta, eps,
#               a = PYTHIA slope, r_SL, r_bg = r_broad+gap, gap = 4.7 composition nuisances);
#               'one' = weight 1 whatever the table says; 'zero' = weight 0.
#   draw:       'yes' (sigma_c drawn, with the 4.2 correlations), 'inputs' (node remainder: recomputed
#               from its drawn inputs), 'ratio' (tau line: R and the partner as separate sources; for a
#               broad partner only R, the partner rate follows r_broad+gap), 'no'.
CLASSES = {
    'veto':               ('zero', 'no', 'other'),
    'meas_exact':         ('c', 'yes', 'measured hadronic'),
    'meas_product':       ('c', 'yes', 'measured hadronic'),
    'meas_node':          ('c', 'inputs', 'measured hadronic'),
    'meas_nonres':        ('c', 'yes', 'measured hadronic'),
    'meas_isospin':       ('c', 'yes', 'measured hadronic'),
    'meas_external':      ('c', 'yes', 'measured hadronic'),
    'meas_zero_bf':       ('c', 'no', 'measured hadronic'),
    'n1_excl':            ('N1', 'no', 'N1 exclusive'),
    'n1_py_same':         ('N1,eps,a', 'no', 'N1 PYTHIA same'),
    'n1_py_other':        ('N1,eps,a', 'no', 'N1 PYTHIA other'),
    'n1_py_rest':         ('N1,a', 'no', 'N1 PYTHIA rest'),
    'n2_theta_direct':    ('N2,theta', 'no', 'N2 exclusive theta'),
    'n2_theta_rest':      ('N2,theta', 'no', 'N2 exclusive theta'),
    'n2_ds_excl':         ('N2,r_s', 'no', 'N2 exclusive D_s'),
    'n2_excl':            ('N2', 'no', 'N2 exclusive other'),
    'n2_py':              ('N2,a', 'no', 'N2 PYTHIA'),
    'n2_ds_py':           ('N2,r_s,a', 'no', 'N2 PYTHIA'),
    'charmless_excl':     ('c', 'yes', 'other'),
    'charmless_py':       ('a', 'no', 'other'),
    'sl_rsl':             ('r_SL', 'yes', 'r_SL'),
    'sl_tau_rsl':         ('r_SL', 'ratio', 'tau r_SL'),
    'sl_broad':           ('r_bg', 'no', 'broad D** and tau'),
    'sl_tau_broad':       ('r_bg', 'ratio', 'broad D** and tau'),
    'sl_gap_eta':         ('r_bg,gap', 'no', 'gap eta'),
    'sl_gap_pipi':        ('r_bg,gap', 'no', 'gap pipi'),
    'sl_gap_nonres':      ('r_bg,gap', 'no', 'gap non-resonant'),
    'sl_dsk':             ('c', 'yes', 'other'),
    'sl_charmless':       ('c', 'yes', 'other'),
    'sl_other':           ('c', 'no', 'other'),
    'xu_lnu':             ('one', 'no', 'other'),
    'inclusive_other':    ('one', 'no', 'other'),
    'py_sl':              ('a', 'no', 'other'),         # PYTHIA semileptonic: should not occur
    'no_b':               ('one', 'no', 'no ancestor B'),
}

# order and labels of the share table (docs/details/BBBAR_MODEL.md, section 3.2; M1 fact 6)
GROUPS = ['measured hadronic', 'N1 exclusive', 'N1 PYTHIA same', 'N1 PYTHIA other', 'N1 PYTHIA rest',
          'N2 exclusive theta', 'N2 exclusive D_s', 'N2 exclusive other', 'N2 PYTHIA', 'r_SL',
          'tau r_SL', 'broad D** and tau', 'gap eta', 'gap pipi', 'gap non-resonant', 'other',
          'no ancestor B']

# Components the model weights act on (M1-d): component -> sides whose B decay is weighted.
# The scope is a parameter: the user may extend it to every component of the tuning regions,
# provided the same weights enter the SR templates (B10).
DEFAULT_SCOPE = {'bkg_combinatorial': ('D', 'ell'), 'bkg_hadronicB_secondaryL': ('D',)}

OUT_COLUMNS = ['m_class', 'm_row', 'm_c', 'm_sigma_c', 'm_param', 'm_draw', 'gen_class', 'list_state',
               'b_flavor', 'n_charm', 'n_charmonium', 'flavor_ambiguous', 'n_body', 'upv']

# Upper-vertex P/V label of PYTHIA b -> c cbar s(d) decays (b6-dplus, user 2026-12-21; column 'upv' of the class
# outputs): in the cell PV_CELL, 'P' if the upper-vertex non-strange charm meson among the 7 stored daughters is a
# pseudoscalar D (D+, D0), 'V' if a vector D* (D*+, D*0), '' otherwise (other classes, no such meson in the 7 slots,
# or the type undetermined). Upper = the charm of a B (b-bar; positive codes), the anticharm of an anti-B. k_pv
# (ModelWeights) weights the cell by type.
PV_CELL = 'n2_py'
PV_P = frozenset({411, 421})
PV_V = frozenset({413, 423})
PV_TYPES = ('P', 'V', '')
NO_STRANGENESS = frozenset({130, 310})        # K0L, K0S: no definite strangeness


# --------------------------------------------------------------------------------------------
# Row classes of the PDG table
# --------------------------------------------------------------------------------------------
def _sl_class(key, tau):
    """Class of a semileptonic final state (lepton + neutrino + hadrons)."""
    had = [abs(x) for x in key if abs(x) not in LEPTONS_NU and x != dt.PHOTON]
    charm = [h for h in had if h in D_DST or h in D_NARROW or h in D_BROAD or h in DS_FAMILY]
    rest = [h for h in had if h not in charm]
    if not charm:
        return 'sl_charmless'
    if len(charm) == 1 and not rest:
        c = charm[0]
        if c in D_DST or c in D_NARROW:
            return 'sl_tau_rsl' if tau else 'sl_rsl'
        if c in D_BROAD:
            return 'sl_tau_broad' if tau else 'sl_broad'
        return 'sl_other'
    if len(charm) == 1 and not tau:
        c = charm[0]
        if c in D_DST:
            if rest == [ETA]:
                return 'sl_gap_eta'
            if len(rest) == 1 and rest[0] in PIONS:
                return 'sl_gap_nonres'
            if len(rest) == 2 and all(r in PIONS for r in rest):
                return 'sl_gap_pipi'
        if c in DS_FAMILY and len(rest) == 1 and rest[0] in KAONS:
            return 'sl_dsk'
    return 'sl_other'


def _hadronic_unmeasured_class(key, n_charm, n_charmonium):
    a = [abs(x) for x in key]
    if n_charm >= 2 or n_charmonium >= 1:
        dd = [x for x in a if x in D_DST]
        if len(a) == 3 and len(dd) == 2 and sum(x in K_STAR for x in a) == 1:
            # theta (piece 4, 4.4): 'direct' = a D+- (411, not D*+-) among the B daughters
            return 'n2_theta_direct' if 411 in dd else 'n2_theta_rest'
        if any(x in DS_FAMILY for x in a):
            return 'n2_ds_excl'
        return 'n2_excl'
    if n_charm == 1:
        return 'n1_excl'
    return 'charmless_excl'


def classify_table_rows(table, pdl=None):
    """Model class of every row of the PDG comparison table (Series with the table's index)."""
    pdl = pdl or dt.load_pdl()
    out = []
    for key, cls_, how, is_sl, tau, bf in zip(table['key'], table['pdg_class'], table['how'],
                                               table['is_sl'], table['tau'], table['bf_mc']):
        props = dt.decay_properties(np.array(key, dtype=np.int64)[None, :], pdl)
        n_charm, n_cc = int(props['n_charm'][0]), int(props['n_charmonium'][0])
        if how == 'veto':
            out.append('veto')
        elif is_sl:
            if cls_ == 'inclusive':
                out.append('xu_lnu')
            else:
                out.append(_sl_class(key, bool(tau)))
        elif cls_ == 'inclusive':
            out.append('inclusive_other')
        elif cls_ == 'measured':
            if how in ('exact', 'product', 'node', 'nonres', 'isospin', 'external'):
                out.append('meas_' + how)
            elif how == '' and bf == 0:
                out.append('meas_zero_bf')
            else:
                raise ValueError(f'unexpected measured row: how={how!r}, key={key}')
        elif cls_ in ('none', 'limit'):
            out.append(_hadronic_unmeasured_class(key, n_charm, n_cc))
        else:
            raise ValueError(f'unexpected pdg_class {cls_!r} for key {key}')
    return pd.Series(out, index=table.index, name='m_class')


class ModelTable:
    """PDG comparison table with the model class of every row, and the lookup.

    Attributes
    ----------
    table : DataFrame, `b_mode_pdg_table.csv` plus the columns m_class, m_param, m_draw.
    modes : `decay_table.ModeTable` of the decay file (for the exclusive/PYTHIA classification).
    lookup : {(mother_pdg, key): row position}.
    """

    def __init__(self, table_csv=None, modes=None):
        self.modes = modes or dt.build_mode_table()
        path = table_csv or pm.DEFAULT_TABLE_CSV
        t = pm.read_table(path)
        t['m_class'] = classify_table_rows(t, self.modes.pdl)
        t['m_param'] = t['m_class'].map(lambda c: CLASSES[c][0])
        t['m_draw'] = [_draw(c, s) for c, s in zip(t['m_class'], t['sigma_c'])]
        self.table = t
        self.lookup = pm.table_lookup(t)
        self.path = path

    def row(self, mother_pdg, key):
        """Row position for a final state, or -1."""
        return self.lookup.get((int(mother_pdg), tuple(key)), -1)


def _draw(cls_, sigma):
    d = CLASSES[cls_][1]
    if d == 'yes' and not (np.isfinite(sigma) and sigma > 0):
        return 'no'                      # e.g. unmeasured charmless tau lines (c = 1, no sigma)
    return d


# --------------------------------------------------------------------------------------------
# B decays
# --------------------------------------------------------------------------------------------
def _pythia_class(daughters, b_abs, n_charm, n_cc, is_sl, pdl):
    a = [abs(x) for x in daughters]
    if is_sl:
        return 'py_sl'
    if n_charm >= 2 or n_cc >= 1:
        return 'n2_ds_py' if any(x in DS_FAMILY for x in a) else 'n2_py'
    if n_charm == 1:
        flags = dt.is_open_charm(np.asarray(daughters, dtype=np.int64), pdl.inclusive)
        charm = [x for x, f in zip(daughters, flags) if f]
        c = abs(charm[0])
        if c in D_DST:
            # eps rule (piece 4, 4.3): 'same' = charm meson of the spectator's isospin; for a neutral
            # B the charged D/D*, for a charged B the neutral D/D*, whatever the signs (upper-vertex
            # D of b -> u c s by the same charge rule).
            same = (c in D_CHARGED) if b_abs == 511 else (c in D_NEUTRAL)
            return 'n1_py_same' if same else 'n1_py_other'
        return 'n1_py_rest'
    return 'charmless_py'


def strangeness(code):
    """Strangeness S of a hadron from its PDG code (an s quark counts -1, an anti-s +1). Mesons: one s or anti-s
    among the two quark digits (K: q1 = 3, D_s: q1 = 4 give S = sign(code), B_s: q1 = 5 gives -sign(code)); s sbar
    (phi, eta) 0. Baryons: -(number of s among the three quark digits) x sign(code). The radial / orbital digits
    above 10^4 are dropped (10431 -> 431). 0 for K0S / K0L (NO_STRANGENESS), leptons, photons, gauge bosons and
    codes below 100."""
    a = abs(int(code))
    if a < 100 or a in NO_STRANGENESS:
        return 0
    sg = 1 if code > 0 else -1
    m = a % 10000
    if m < 1000:                                    # meson: quark digits hundreds and tens
        q1, q2 = (m // 100) % 10, (m // 10) % 10
        if (q1 == 3) == (q2 == 3):                  # no s, or s sbar
            return 0
        return -sg if q1 == 5 else sg
    q = ((m // 1000) % 10, (m // 100) % 10, (m // 10) % 10)
    return -sg * sum(x == 3 for x in q)


def upper_charm_type(daughters, b_flavor=0):
    """P/V label of the upper-vertex charm of a PYTHIA b -> c cbar s(d) decay (b6-dplus, 2026-12-21): 'P' (D+, D0),
    'V' (D*+, D*0) or '' (undetermined).

    daughters : signed PDG codes of the stored daughters (EMPTY slots ignored). b_flavor : the signed B code if
    known (B+-: the daughter charge, decay_table.classify_decays), else 0. Upper = the charm (positive code) of a B
    (b-bar), the anticharm (negative code) of an anti-B. Without a known flavor (B0 PYTHIA lists) the sign of the
    net strangeness of the daughters gives it (the W's s-bar goes with the upper c: S > 0 for a B); if that is 0 too,
    the common type of the charm mesons when both signs are present and all have one type. '' when the upper side
    holds no D / D*, or D and D* both."""
    d = [int(x) for x in daughters if int(x) != dt.EMPTY]
    pv = PV_P | PV_V
    pos = {'P' if x in PV_P else 'V' for x in d if x > 0 and x in pv}
    neg = {'P' if -x in PV_P else 'V' for x in d if x < 0 and -x in pv}
    s = int(np.sign(b_flavor))
    if s == 0:
        s = int(np.sign(sum(strangeness(x) for x in d)))
    if s == 0:
        return next(iter(pos)) if len(pos) == 1 and pos == neg else ''
    up = pos if s > 0 else neg
    return next(iter(up)) if len(up) == 1 else ''


def _flavor_mean(model, b_abs, key, pos_p, pos_m):
    """(c, sigma_c) of a flavor-ambiguous decay (same daughter order listed in both blocks): the
    BF-weighted mean of the B and anti-B rows, the decay coming from either flavor in proportion to its
    decay-file BF (M1 follow-up, 2026-11-30). Equal to either row when their c agree (509 of the 515
    ambiguous final states; all 57 in the sample tables). Class and toy rule stay those of the B row."""
    t = model.table
    bp = model.modes.get(b_abs, key)
    bm_ = model.modes.get(-b_abs, key)
    wp = float(bp['bf_mc']) if bp is not None else float(t['bf_mc'].iat[pos_p])
    wm = float(bm_['bf_mc']) if bm_ is not None else float(t['bf_mc'].iat[pos_m])
    cp, cm = float(t['c'].iat[pos_p]), float(t['c'].iat[pos_m])
    sp, sm = float(t['sigma_c'].iat[pos_p]), float(t['sigma_c'].iat[pos_m])
    if wp + wm <= 0 or np.isnan(cp) or np.isnan(cm):
        return cp, sp
    c = (wp * cp + wm * cm) / (wp + wm)
    s = (wp * sp + wm * sm) / (wp + wm) if np.isfinite(sp) and np.isfinite(sm) else sp
    return c, s


def classify_lists(d, b_abs, model=None):
    """Model class of B decays given by their stored daughter lists.

    Parameters
    ----------
    d : (n, 7) array of signed PDG codes in the stored order, -1 for empty slots.
    b_abs : 511 or 521 (the same for all rows).
    model : `ModelTable`; None builds the default one.

    Returns
    -------
    DataFrame with one row per input row and the columns `OUT_COLUMNS`:
      m_class   : model class (`CLASSES`).
      m_row     : row position in `model.table` (exclusive decays), -1 for PYTHIA.
      m_c, m_sigma_c : nominal c and sigma_c of that row (1 and NaN for PYTHIA; 1 for classes with
                  parameter 'one', 0 for 'zero'); for a flavor-ambiguous decay the BF-weighted mean of
                  the B and anti-B rows (`_flavor_mean`).
      m_param, m_draw : parameters that scale the decay and the toy rule for sigma_c (`CLASSES`).
      gen_class, list_state, b_flavor, n_charm, n_charmonium, flavor_ambiguous, n_body : from
                  `decay_table.classify_decays` (charm counts and n_body are lower bounds if
                  list_state > 0).
      upv       : in the cell PV_CELL the upper-vertex P/V label (`upper_charm_type`), else ''.
    """
    model = model or ModelTable()
    d = np.asarray(d)
    res = dt.classify_decays(d, b_abs, model.modes)
    if not len(res):
        return pd.DataFrame({c: [] for c in OUT_COLUMNS})
    d = d.astype(np.int64)
    uniq, inverse = np.unique(d, axis=0, return_inverse=True)
    inverse = np.ravel(inverse)
    first = np.zeros(len(uniq), dtype=int)
    first[inverse[::-1]] = np.arange(len(d))[::-1]          # a representative input row per unique list
    r = res.iloc[first].reset_index(drop=True)
    t = model.table
    recs = []
    for i in range(len(uniq)):
        raw = [int(x) for x in uniq[i] if x != dt.EMPTY]
        gen = int(r.at[i, 'gen_class'])
        if gen == dt.GEN_EXCLUSIVE:
            n_fsr = int(r.at[i, 'n_fsr'])
            key = dt.mode_key(raw[:len(raw) - n_fsr] if n_fsr else raw)
            flavor = int(r.at[i, 'b_flavor'])
            mix = None
            if flavor != 0:
                pos = model.row(flavor, key)
            else:
                pos_p, pos_m = model.row(b_abs, key), model.row(-b_abs, key)
                pos = pos_p if pos_p >= 0 else pos_m
                if pos_p >= 0 and pos_m >= 0:
                    mix = _flavor_mean(model, b_abs, key, pos_p, pos_m)
            if pos < 0:
                raise LookupError(f'exclusive decay {key} (b_abs {b_abs}, flavor {flavor}) has no row '
                                  f'in {model.path}')
            cls_ = t['m_class'].iat[pos]
            c, s = float(t['c'].iat[pos]), float(t['sigma_c'].iat[pos])
            if mix is not None:
                c, s = mix
            draw = t['m_draw'].iat[pos]
        else:
            pos = -1
            cls_ = _pythia_class(raw, b_abs, int(r.at[i, 'n_charm']), int(r.at[i, 'n_charmonium']),
                                 bool(r.at[i, 'is_sl']), model.modes.pdl)
            c, s, draw = 1.0, np.nan, CLASSES[cls_][1]
        upv = upper_charm_type(raw, int(r.at[i, 'b_flavor'])) if cls_ == PV_CELL else ''
        param = CLASSES[cls_][0]
        if param == 'one':
            c = 1.0
        elif param == 'zero':
            c = 0.0
        recs.append((cls_, pos, c, s, param, draw, upv))
    u = pd.DataFrame(recs, columns=['m_class', 'm_row', 'm_c', 'm_sigma_c', 'm_param', 'm_draw', 'upv'])
    for col in ('gen_class', 'list_state', 'b_flavor', 'n_charm', 'n_charmonium', 'flavor_ambiguous', 'n_body'):
        u[col] = r[col].to_numpy()
    return u.iloc[inverse].reset_index(drop=True)[OUT_COLUMNS]


def _no_b_frame(n):
    return pd.DataFrame({'m_class': ['no_b'] * n, 'm_row': -1, 'm_c': 1.0, 'm_sigma_c': np.nan,
                         'm_param': 'one', 'm_draw': 'no', 'gen_class': 0, 'list_state': 0,
                         'b_flavor': 0, 'n_charm': 0, 'n_charmonium': 0, 'flavor_ambiguous': False,
                         'n_body': 0, 'upv': ''})


def apply_d_side_rule(res):
    """D-side rule (M2-a, 2026-11-30): the B of the D candidate makes charm, so a PYTHIA decay of the D
    side whose stored (full or truncated) 7-slot list holds no charm lost it beyond slot 7: class
    'n1_py_rest' (N1 x a, no eps) instead of 'charmless_py'. `res` has the columns `OUT_COLUMNS`
    (unprefixed); modified in place and returned."""
    m = (res['m_class'] == 'charmless_py') & (res['list_state'] > 0)
    if m.any():
        res.loc[m, 'm_class'] = 'n1_py_rest'
        res.loc[m, 'm_param'] = CLASSES['n1_py_rest'][0]
        res.loc[m, 'm_draw'] = CLASSES['n1_py_rest'][1]
    return res


def classify_side(df, side, model=None, prefix=None):
    """Model class of the ancestor-B decay of one side of ntuple candidates.

    df : DataFrame with '<side>_<511|521>_<i>_daughterPDG', i = 0..6. side : 'D' or 'ell'.
    Returns a DataFrame with the index of df and the columns `OUT_COLUMNS` prefixed with
    '<side>_' (default), plus '<side>_b_abs' (511, 521, or 0 without a single ancestor B: class 'no_b').
    """
    model = model or ModelTable()
    prefix = f'{side}_' if prefix is None else prefix
    arr = {b: df[[f'{side}_{b}_{i}_daughterPDG' for i in range(dt.N_SLOTS)]].to_numpy()
           for b in (511, 521)}
    has = {b: (arr[b] != dt.EMPTY).any(axis=1) for b in arr}
    b_abs = np.where(has[511] & ~has[521], 511, np.where(has[521] & ~has[511], 521, 0))
    out = _no_b_frame(len(df))
    for b in (511, 521):
        m = b_abs == b
        if m.any():
            res = classify_lists(arr[b][m], b, model)
            if side == 'D':
                apply_d_side_rule(res)
            for col in OUT_COLUMNS:
                out.loc[m, col] = res[col].to_numpy()
    out.insert(0, 'b_abs', b_abs)
    out.columns = [prefix + c for c in out.columns]
    out.index = df.index
    return out


def classify_samples(samples, model=None, scope=None, inplace=True):
    """Add the model-class columns to the components in scope.

    samples : {component: DataFrame} (e.g. from `utilities.classify_mc_dict`).
    scope : {component: sides}; default `DEFAULT_SCOPE` (comb: both B decays; hadB: its B).
    Components outside the scope are left unchanged. Returns the dictionary.
    """
    model = model or ModelTable()
    scope = DEFAULT_SCOPE if scope is None else scope
    out = samples if inplace else {k: v.copy() for k, v in samples.items()}
    for comp, sides in scope.items():
        if comp not in out or not len(out[comp]):
            continue
        df = out[comp]
        for side in sides:
            res = classify_side(df, side, model)
            for col in res.columns:
                df[col] = res[col]
    return out


def classify_mode_tables(tables, model=None):
    """Model classes of the tables of `decay_table.load_mode_tables` (one table per (component, side,
    b_abs)). Returns {key: table with the columns `OUT_COLUMNS` added}."""
    model = model or ModelTable()
    out = {}
    for key, t in tables.items():
        res = classify_lists(t[dt.RAW_COLUMNS].to_numpy(), key[2], model)
        if key[1] == 'D':
            apply_d_side_rule(res)
        out[key] = pd.concat([t.reset_index(drop=True), res], axis=1)
    return out


# --------------------------------------------------------------------------------------------
# Shares
# --------------------------------------------------------------------------------------------
TABLE_LABELS = {('comb', 'D'): 'comb D', ('comb', 'ell'): 'comb ell', ('hadB', 'D'): 'hadB'}


def class_shares(paths, model=None, weight='sum_w', with_c=False, dm_region=None):
    """Yield share per class group (%), per region and table, summed over the given sample files.

    paths : list of `bbbar_modes_<tag>.csv` files (region from the tag: SR, CC-comb, WC-tight, WC-comb).
    with_c : weight every decay with the nominal c of its own B (the comb product weight needs the
             ntuples). dm_region : keep only rows of this D_M region ('window', 'sideband', 'gap'; a
             list is allowed); files without the dm_region column are kept whole. Returns a DataFrame:
             rows `GROUPS`, columns (region, table).
    """
    model = model or ModelTable()
    acc = {}
    for path in paths:
        tag = os.path.basename(path)[len('bbbar_modes_'):-len('.csv')]
        region = pm._region(tag)
        for key, t in classify_mode_tables(dt.load_mode_tables(path), model).items():
            t = _select_dm(t, dm_region)
            col = (region, TABLE_LABELS[key[:2]])
            w = t[weight] * (t['m_c'] if with_c else 1.0)
            g = t['m_class'].map(lambda c: CLASSES[c][2])
            part = w.groupby(g).sum()
            acc[col] = part if col not in acc else acc[col].add(part, fill_value=0.0)
    df = pd.DataFrame(acc).reindex(GROUPS).fillna(0.0)
    df = 100 * df / df.sum()
    order = [(r, tb) for r in pm.REGIONS for tb in ('comb D', 'comb ell', 'hadB')]
    return df[[c for c in order if c in df.columns]]


# --------------------------------------------------------------------------------------------
# M2: parameterized weights
# --------------------------------------------------------------------------------------------
# Parameters: docs/details/BBBAR_MODEL.md, section 6; decisions: docs/details/DECISIONS_LOG.md, M2-a to M2-h (2026-11-30).
# Prior kinds:
#   ('free',)                      no penalty
#   ('gauss', mu, sigma)           ((x - mu) / sigma)^2
#   ('lognormal', median, s_ln)    ((ln x - ln median) / s_ln)^2
#   ('halfgauss', sigma, upper)    (x / sigma)^2 on [0, upper]
#   ('mvn', names, mu, cov)        joint Gaussian of several parameters (N2, r_s)
NORMS_JSON = os.path.join(os.path.dirname(pm.DEFAULT_EXCEPTIONS), 'bbbar_model_norms.json')
GAP_MAPS_JSON = os.path.join(os.path.dirname(pm.DEFAULT_EXCEPTIONS), 'bbbar_gap_shape_maps.json')

D1_BF_2BODY = 0.5991          # decay file, D_1 -> D* pi (lines 9622-9623, 9633-9634)
D1_BF_3BODY = 0.4009          # decay file, D_1 -> D pi pi (lines 9624-9626, 9635-9637)
D1_BF_2BODY_TARGET = 0.6429   # piece 4, 4.5 (pdg_exceptions.json sub_decay entry): B(D1 -> D* pi)
D1_SIGMA_2BODY = 0.046        # +-0.046 on the two-body weight; the three-body one follows by rate conservation

PARAMETERS = {
    'N1':        dict(start=1.0, prior=('free',)),
    'N2':        dict(start=0.93, prior=('mvn',)),
    'r_s':       dict(start=1.00, prior=('mvn',)),
    'eps':       dict(start=0.2, prior=('gauss', 0.2, 0.2)),
    'theta':     dict(start=-0.35, prior=('gauss', -0.35, 0.35)),
    'a':         dict(start=0.0, prior=('free',)),
    'r_SL':      dict(start=1.0, prior=('gauss', 1.0, 0.05)),
    'r_bg':      dict(start=1.0, prior=('lognormal', 1.0, float(np.log(1.86)))),
    'k_dds':     dict(start=0.0, prior=('gauss', 0.0, 1.0)),      # gap D/D*: +-50 % at k = +-1
    'nu_nonres': dict(start=0.0, prior=('halfgauss', 1.0, 1.0)),  # 0 <-> measured remainder
    'k_etapipi': dict(start=0.0, prior=('gauss', 0.0, 1.0)),      # 50 % of eta -> pi pi at k = 1
    'k_d1':      dict(start=0.0, prior=('gauss', 0.0, 1.0)),      # D1 table nuisance
    's_gap':     dict(start=0.0, prior=('gauss', 0.0, 1.0)),      # gap shape: 0 = rel08 phase space, 1 = resonant (M3)
    # p*_D shape of the D-side PYTHIA cells (B4-pD, B4-pD-form, B4-pD-norm, 2026-12-08):
    # x (1 - A exp(-p*_D / p0)) / <...>_cell, normalized over the generated D+ spectrum of the cell
    'pd_A':      dict(start=0.0, prior=('free',)),
    'pd_p0':     dict(start=0.4, prior=('free',)),                 # GeV; not identifiable at A = 0: fixed by default
    # free p*_D bins (form cross-check F3, B4-pD-bins, user 2026-12-09): x f_i / <f>_cell in p*_D bin i of the D-side
    # PYTHIA cells, f = 1 everywhere = no correction; fixed unless the tuning runs with --pd-form bins
    **{f'pd_f{i + 1}': dict(start=1.0, prior=('free',)) for i in range(8)},
    # power form (a) (B4-pD-power, user 2026-12-09): x p^k exp(-lam p) / <...>_cell; k = lam = 0 = no correction;
    # fixed unless the tuning runs with --pd-form power
    'pd_k':      dict(start=0.0, prior=('free',)),
    'pd_lam':    dict(start=0.0, prior=('free',)),                 # 1/GeV
    # physics form (B4-pD-mx, user 2026-12-09): x p^kt exp(-beta m_X^2) / <...>_cell, m_X^2 = m_B^2 + m_D^2 - 2 m_B E_D
    # the mass of the system X recoiling against the D in B -> D X (B at rest in the CMS); kt = threshold power,
    # beta > 0 = a lighter X than PYTHIA; kt = beta = 0 = no correction; fixed unless --pd-form mx
    'pd_kt':     dict(start=0.0, prior=('free',)),
    'pd_beta':   dict(start=0.0, prior=('free',)),                 # 1/GeV^2
    # upper-vertex P/V share of PYTHIA b -> c cbar s(d) (b6-dplus, user 2026-12-21): in the cell PV_CELL x (1 + k_pv)
    # for an upper-vertex D (P), x (1 - k_pv R_pv) for an upper-vertex D* (V), R_pv = N_P / N_V at generator level
    # (rate of the cell kept). Prior from BaBar 2007 (hep-ex/0606026) x / x* and the inclusive D+ X / D0 X. Start 0 =
    # off: fixed at 0 (and its prior not counted, FIT_ONLY_PRIORS) unless the tuning runs with --pv-up, which starts
    # it at the prior centre PV_START
    'k_pv':      dict(start=0.0, prior=('gauss', -0.7, 0.3)),
    # study factor, not a model parameter (b6-dplus-diag, user 2026-12-21): x (1 + k_dpup) on every candidate whose D
    # is a true D+- from the upper vertex of its B (dplus_upper_mask); no prior, no rate conservation; start 0 = off:
    # fixed at 0 unless the tuning runs with --dplus-up (only with CC-comb); never in a nominal tuning, 5b or templates
    'k_dpup':    dict(start=0.0, prior=('free',)),
}
PD_POWER_PARAMS = ('pd_k', 'pd_lam')
PD_MX_PARAMS = ('pd_kt', 'pd_beta')
PD_MX_MB = 5.2795             # GeV: B mass (mean of B0 5.27966 and B+ 5.27934, PDG); B at rest in the CMS
PD_MX_MD = 1.86966            # GeV: D+ mass (PDG)
PD_POWER_PMIN = 1e-3          # GeV: floor of p in p^k (a reconstructed or generated p of 0 would give 0 or inf)
PD_CELLS = ('n1_py_same', 'n1_py_other', 'n1_py_rest', 'n2_py', 'n2_ds_py')
PD_BIN_EDGES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.3, 1.7, np.inf)   # GeV: the p*_D edges of the 3D target (B4-binning)
PD_BIN_PARAMS = tuple(f'pd_f{i + 1}' for i in range(len(PD_BIN_EDGES) - 1))
PD_BIN_REF = 'pd_f5'          # 0.8-1.0 GeV, fixed at 1: the per-cell normalization removes the overall scale of f
PD_MIN_COUNTS = 200           # a cell with fewer generated D+- is normalized on the pooled spectrum (see pd_norm)
MVN_PRIOR = dict(names=('N2', 'r_s'), mu=(0.93, 1.00), sigma=(0.13, 0.25), rho=-0.6)
PV_PARAM = 'k_pv'
PV_START = PARAMETERS[PV_PARAM]['prior'][1]   # start of a --pv-up tuning: the prior centre
# parameters whose start (off) is not their prior centre: their prior counts only when they are fitted
FIT_ONLY_PRIORS = (PV_PARAM,)
DPUP_PARAM = 'k_dpup'         # b6-dplus-diag: upper-vertex D+- factor (study only)
DPUP_COLUMNS = ('D_mcPDG', 'D_b_flavor')   # besides the class and D1 columns, the columns its label reads
DPUP_MIN, DPUP_MAX = -0.999, 4.0           # its fit range: 1 + k_dpup from 0.001 to 5

# nodes whose measured remainder feeds the non-resonant nuisance: (|B|, charm type) -> PDG id
NONRES_NODES = {(511, 'D'): 'S042.311', (511, 'Dst'): 'S042.312',
                (521, 'D'): 'S041.418', (521, 'Dst'): 'S041.419'}
GAP_CLASSES = ('sl_gap_eta', 'sl_gap_pipi', 'sl_gap_nonres')


def start_params(**over):
    """Starting values of all parameters (prior centres, a = 0, N1 = 1), with overrides."""
    p = {k: v['start'] for k, v in PARAMETERS.items()}
    unknown = set(over) - set(p)
    if unknown:
        raise KeyError(f'unknown parameters {sorted(unknown)}')
    p.update(over)
    return p


def neutral_params(**over):
    """Parameters at which every weight is c (or 1): N1 = N2 = r_s = 1 and all shifts 0."""
    p = start_params(N2=1.0, r_s=1.0, eps=0.0, theta=0.0)
    p.update(over)
    return p


def prior_centre(name):
    """The value of a parameter at which its own prior adds nothing: the Gaussian mean, the log-normal median, 0 of
    the half-Gaussian, the MVN mean; the start value of a free parameter. Equal to the start value for every parameter
    but those of FIT_ONLY_PRIORS (k_pv)."""
    if name in MVN_PRIOR['names']:
        return MVN_PRIOR['mu'][MVN_PRIOR['names'].index(name)]
    pr = PARAMETERS[name]['prior']
    if pr[0] in ('gauss', 'lognormal'):
        return pr[1]
    if pr[0] == 'halfgauss':
        return 0.0
    return PARAMETERS[name]['start']


def prior_penalty(params, free=None):
    """-2 ln(prior) up to a constant (chi2 form), summed over all parameters. The prior of a FIT_ONLY_PRIORS
    parameter (k_pv, whose start 0 = off is not its prior centre) is left out while the parameter is off: at its start
    value and not in free (the fitted parameters; None: none). A fitted one, or one held at another value (a --pv-up
    tuning's k_pv in V4), counts like every other prior."""
    pen = 0.0
    for name, spec in PARAMETERS.items():
        if name in FIT_ONLY_PRIORS and params[name] == spec['start'] and (free is None or name not in free):
            continue
        kind, x = spec['prior'][0], params[name]
        if kind == 'gauss':
            pen += ((x - spec['prior'][1]) / spec['prior'][2]) ** 2
        elif kind == 'lognormal':
            if x <= 0:
                return np.inf
            pen += (np.log(x / spec['prior'][1]) / spec['prior'][2]) ** 2
        elif kind == 'halfgauss':
            if x < 0 or x > spec['prior'][2]:
                return np.inf
            pen += (x / spec['prior'][1]) ** 2
    mu = np.array(MVN_PRIOR['mu'])
    s = np.array(MVN_PRIOR['sigma'])
    cov = np.outer(s, s) * np.array([[1, MVN_PRIOR['rho']], [MVN_PRIOR['rho'], 1]])
    dx = np.array([params[n] for n in MVN_PRIOR['names']]) - mu
    pen += float(dx @ np.linalg.solve(cov, dx))
    return pen


def d1_weights(k_d1=0.0):
    """(w_2body, w_3body) of the D1(2420) table: D* pi lines and D pi pi lines (piece 4, 4.5), rate
    conserving exactly: BF2 w2 + BF3 w3 = 1."""
    w2 = D1_BF_2BODY_TARGET / D1_BF_2BODY + D1_SIGMA_2BODY * k_d1
    w3 = (1.0 - D1_BF_2BODY * w2) / D1_BF_3BODY
    return w2, w3


def _charm_type(key):
    a = {abs(x) for x in key}
    if a & {411, 421}:
        return 'D'
    if a & {413, 423}:
        return 'Dst'
    return ''


def _lepton(key):
    a = {abs(x) for x in key}
    return 11 if 11 in a else (13 if 13 in a else (15 if 15 in a else 0))


class ModelWeights:
    """Per-B and per-event weights of the BBbar model (M2).

    Built once from a `ModelTable` and the generator-level constants (`bbbar_model_norms.json`, written
    by scripts/mc_truth/model_norms.py). The per-row constants of the PDG table (theta ratio, gap
    nuisance terms) are precomputed; `side_weight` is vectorized over candidates.
    """

    def __init__(self, model=None, norms_json=None, nodes_csv=None, gap_maps_json=None):
        self.model = model or ModelTable()
        path = gap_maps_json or GAP_MAPS_JSON
        self.gap_maps = {}
        if os.path.exists(path):              # written by scripts/mc_truth/gap_shape_toy.py (M3)
            with open(path) as f:
                self.gap_maps = json.load(f)['maps']
        with open(norms_json or NORMS_JSON) as f:
            self.norms = json.load(f)
        self.R = {int(b): v['R'] for b, v in self.norms['per_b'].items()}
        self.n_counts = {(int(b), c): np.asarray(n, dtype=float)
                         for b, v in self.norms['per_b'].items() for c, n in v['n_body_counts'].items()}
        self.pd_spectra = self._pd_spectra()
        self._pd_frac = {}
        self.pv_R, self.pv_n_counts, self.pv_pd_counts = self._pv_constants()
        self._row_constants(nodes_csv or pm.DEFAULT_NODES_CSV)

    # -- upper-vertex P/V share (b6-dplus, 2026-12-21) -----------------------------------------
    def _pv_constants(self):
        """(R_pv {|B|: N_P / N_V}, n_body counts {(|B|, type)}, D+- p* counts {(|B|, type)}) of the cell PV_CELL per
        upper-vertex type (PV_TYPES), from the norms file's 'pv' entries; empty dicts if it has none (written before
        2026-12-21: k_pv must then stay 0)."""
        if not all('pv' in v for v in self.norms['per_b'].values()):
            return {}, {}, {}
        R, nb, pdc = {}, {}, {}
        for b, v in self.norms['per_b'].items():
            pv = v['pv']
            R[int(b)] = float(pv['R'])
            for t in PV_TYPES:
                nb[(int(b), t)] = np.asarray(pv['n_body_counts'][t], dtype=float)
                if 'pd_counts' in pv:
                    pdc[(int(b), t)] = np.asarray(pv['pd_counts'][t], dtype=float)
        return R, nb, pdc

    def _check_pv(self):
        if not self.pv_R:
            raise LookupError('bbbar_model_norms.json has no pv entries (k_pv, b6-dplus): rerun '
                              'scripts/mc_truth/model_norms.py on the truth files (2026-12-21)')

    def pv_factors(self, b_abs, k_pv):
        """{upper-vertex type: factor} of the cell PV_CELL: 1 + k_pv (P), 1 - k_pv R_pv (V), 1 (''). The cell's
        generator-level rate sum_t g_t N_t equals N exactly (R_pv = N_P / N_V)."""
        self._check_pv()
        return {'P': 1.0 + k_pv, 'V': 1.0 - k_pv * self.pv_R[b_abs], '': 1.0}

    def pv_counts(self, table, b_abs, k_pv):
        """sum over the upper-vertex types of factor x counts (table: pv_n_counts or pv_pd_counts): the cell's
        counts after the k_pv weights, over which the slope and the p*_D forms are normalized."""
        g = self.pv_factors(b_abs, k_pv)
        if (b_abs, 'P') not in table:
            raise LookupError('bbbar_model_norms.json has no per-type counts of the cell for k_pv: rerun '
                              'scripts/mc_truth/model_norms.py (2026-12-21)')
        return sum(g[t] * table[(b_abs, t)] for t in PV_TYPES)

    def pv_label_factor(self, labels, b_abs, k_pv):
        """Per-decay k_pv factor of rows of the cell PV_CELL from their 'upv' labels."""
        g = self.pv_factors(b_abs, k_pv)
        lab = np.asarray(labels)
        return np.where(lab == 'P', g['P'], np.where(lab == 'V', g['V'], 1.0))

    # -- p*_D shape normalization (B4-pD-norm) --------------------------------------------------
    def _pd_spectra(self):
        """{(|B|, cell): (bin centres, counts)} of the generated D+- CMS momentum per D-side PYTHIA cell, with the
        fallback for sparse cells: fewer than PD_MIN_COUNTS -> the same cell of both |B| pooled -> all cells of both
        |B| pooled. Empty if the norms file has no pd_counts (written before 2026-12-08)."""
        if 'pd_edges' not in self.norms or not all('pd_counts' in v for v in self.norms['per_b'].values()):
            return {}
        e = np.asarray(self.norms['pd_edges'], dtype=float)
        x = 0.5 * (e[1:] + e[:-1])
        raw = {(int(b), c): np.asarray(v['pd_counts'][c], dtype=float)
               for b, v in self.norms['per_b'].items() for c in PD_CELLS}
        everything = sum(raw.values())
        out = {}
        for (b, c), cnt in raw.items():
            if cnt.sum() < PD_MIN_COUNTS:
                cnt = raw[(511, c)] + raw[(521, c)]
            if cnt.sum() < PD_MIN_COUNTS:
                cnt = everything
            out[(b, c)] = (x, cnt)
        return out

    def pd_bin_fractions(self, b_abs, cell, k_pv=0.0):
        """Generated D+- fraction of the cell in each PD_BIN_EDGES bin (from the spectrum used by pd_norm; in the
        cell PV_CELL with k_pv != 0 the k_pv-weighted spectrum, not cached)."""
        k = (b_abs, cell)
        if k_pv != 0.0 and cell == PV_CELL:
            x, cnt = self._pd_spectrum(b_abs, cell, k_pv)
            i = np.searchsorted(np.asarray(PD_BIN_EDGES), x, side='right') - 1
            return np.bincount(i, weights=cnt, minlength=len(PD_BIN_PARAMS)) / cnt.sum()
        if k not in self._pd_frac:
            if not self.pd_spectra:
                raise LookupError('bbbar_model_norms.json has no pd_counts: rerun scripts/mc_truth/model_norms.py on '
                                  'the truth files with pCMS (2026-12-08)')
            x, cnt = self.pd_spectra[k]
            i = np.searchsorted(np.asarray(PD_BIN_EDGES), x, side='right') - 1
            self._pd_frac[k] = np.bincount(i, weights=cnt, minlength=len(PD_BIN_PARAMS)) / cnt.sum()
        return self._pd_frac[k]

    @staticmethod
    def _log_mean_exp(logv, cnt):
        """log of the count-weighted mean of exp(logv) over the filled slots, the maximum taken out: finite for any
        finite logv (slope-norm, 2026-12-13); 0 for an empty spectrum."""
        cnt = np.asarray(cnt, dtype=float)
        tot = cnt.sum()
        if tot == 0:
            return 0.0
        ok = cnt > 0
        v = np.asarray(logv, dtype=float)[ok]
        m = v.max()
        return float(m + np.log((cnt[ok] * np.exp(v - m)).sum() / tot))

    def _pd_spectrum(self, b_abs, cell, k_pv=0.0):
        """(bin centres, counts) of the generated D+- p* of the cell; in the cell PV_CELL with k_pv != 0 the counts
        weighted by the k_pv factors of their decays' upper-vertex type (the cell's own spectrum, never a pooled
        fallback: model_norms checks that it has enough entries)."""
        if not self.pd_spectra:
            raise LookupError('bbbar_model_norms.json has no pd_counts: rerun scripts/mc_truth/model_norms.py on the '
                              'truth files with pCMS (2026-12-08)')
        if k_pv != 0.0 and cell == PV_CELL:
            x, _ = self.pd_spectra[(b_abs, cell)]
            return x, self.pv_counts(self.pv_pd_counts, b_abs, k_pv)
        return self.pd_spectra[(b_abs, cell)]

    def pd_power_log_shape(self, pstar, k, lam):
        """log of the power-form factor: k ln p - lam p, p floored at PD_POWER_PMIN."""
        x = np.maximum(np.asarray(pstar, dtype=float), PD_POWER_PMIN)
        return k * np.log(x) - lam * x

    def pd_power_log_norm(self, b_abs, cell, k, lam, k_pv=0.0):
        """log <p^k exp(-lam p)> over the generated D+- spectrum of the cell (B4-pD-norm spectra), in log space."""
        x, cnt = self._pd_spectrum(b_abs, cell, k_pv)
        return self._log_mean_exp(self.pd_power_log_shape(x, k, lam), cnt)

    def pd_power_factor(self, pstar, b_abs, cell, k, lam, k_pv=0.0):
        """Normalized power-form factor p^k exp(-lam p) / <...>_cell, computed in log space (no inf / inf)."""
        return np.exp(self.pd_power_log_shape(pstar, k, lam) - self.pd_power_log_norm(b_abs, cell, k, lam, k_pv))

    def pd_power_shape(self, pstar, k, lam):
        """Unnormalized power-form factor p^k exp(-lam p) = exp(k ln p - lam p), p floored at PD_POWER_PMIN."""
        return np.exp(self.pd_power_log_shape(pstar, k, lam))

    def pd_power_norm(self, b_abs, cell, k, lam, k_pv=0.0):
        """<p^k exp(-lam p)> over the generated D+- spectrum of the cell (B4-pD-norm spectra)."""
        with np.errstate(over='ignore'):
            return float(np.exp(self.pd_power_log_norm(b_abs, cell, k, lam, k_pv)))

    @staticmethod
    def pd_mx2(pstar):
        """m_X^2 = m_B^2 + m_D^2 - 2 m_B E_D of B -> D X with the B at rest (GeV^2; negative above the B-frame
        endpoint p ~ 2.31 GeV, reachable in the CMS through the B motion: the form stays smooth there)."""
        x = np.asarray(pstar, dtype=float)
        return PD_MX_MB ** 2 + PD_MX_MD ** 2 - 2.0 * PD_MX_MB * np.sqrt(PD_MX_MD ** 2 + x * x)

    def pd_mx_log_shape(self, pstar, kt, beta):
        """log of the physics-form factor: kt ln p - beta (m_X^2 - m_X^2(p=0)), p floored at PD_POWER_PMIN."""
        x = np.maximum(np.asarray(pstar, dtype=float), PD_POWER_PMIN)
        return kt * np.log(x) - beta * (self.pd_mx2(x) - self.pd_mx2(0.0))

    def pd_mx_log_norm(self, b_abs, cell, kt, beta, k_pv=0.0):
        """log <p^kt exp(-beta m_X^2)> over the generated D+- spectrum of the cell (B4-pD-norm spectra), in log space."""
        x, cnt = self._pd_spectrum(b_abs, cell, k_pv)
        return self._log_mean_exp(self.pd_mx_log_shape(x, kt, beta), cnt)

    def pd_mx_factor(self, pstar, b_abs, cell, kt, beta, k_pv=0.0):
        """Normalized physics-form factor p^kt exp(-beta m_X^2) / <...>_cell, computed in log space (no inf / inf)."""
        return np.exp(self.pd_mx_log_shape(pstar, kt, beta) - self.pd_mx_log_norm(b_abs, cell, kt, beta, k_pv))

    def pd_mx_shape(self, pstar, kt, beta):
        """Unnormalized physics-form factor p^kt exp(-beta m_X^2), written as exp(kt ln p - beta (m_X^2 - m_X^2(p=0)))
        (the constant cancels in the normalization and keeps the exponent small); p floored at PD_POWER_PMIN."""
        return np.exp(self.pd_mx_log_shape(pstar, kt, beta))

    def pd_mx_norm(self, b_abs, cell, kt, beta, k_pv=0.0):
        """<p^kt exp(-beta m_X^2)> over the generated D+- spectrum of the cell (B4-pD-norm spectra)."""
        with np.errstate(over='ignore'):
            return float(np.exp(self.pd_mx_log_norm(b_abs, cell, kt, beta, k_pv)))

    def pd_shape(self, pstar, A, p0):
        """Unnormalized p*_D factor 1 - A exp(-p/p0) (NaN momenta: 1; side_weight then applies no factor at all)."""
        pstar = np.asarray(pstar, dtype=float)
        return 1.0 - A * np.exp(-np.where(np.isfinite(pstar), pstar, np.inf) / p0)

    def pd_norm(self, b_abs, cell, A, p0, k_pv=0.0):
        """<1 - A exp(-p/p0)> over the generated D+- spectrum of the cell (rate conservation of the D+- yield per
        cell; in decays with two D+- the per-decay rate is conserved only on average). In the cell PV_CELL with
        k_pv != 0 over the k_pv-weighted spectrum."""
        x, cnt = self._pd_spectrum(b_abs, cell, k_pv)
        return float((cnt * self.pd_shape(x, A, p0)).sum() / cnt.sum())

    # -- constants per row of the PDG table ---------------------------------------------------
    def _row_constants(self, nodes_csv):
        t = self.model.table
        n = len(t)
        b_abs = np.abs(t['mother_pdg'].to_numpy())
        bf = t['bf_mc'].to_numpy(dtype=float)
        c = np.nan_to_num(t['c'].to_numpy(dtype=float), nan=1.0)
        bfc = bf * c
        cls_ = t['m_class'].to_numpy()
        ctype = np.array([_charm_type(k) for k in t['key']])
        lep = np.array([_lepton(k) for k in t['key']])

        # theta: w_rest = 1 - theta * S_direct / S_rest per (signed) mother, S = sum BF c
        self.theta_ratio = np.zeros(n)
        for m in np.unique(t['mother_pdg']):
            sel = t['mother_pdg'].to_numpy() == m
            sd = bfc[sel & (cls_ == 'n2_theta_direct')].sum()
            sr = bfc[sel & (cls_ == 'n2_theta_rest')].sum()
            if sr > 0:
                self.theta_ratio[sel & (cls_ == 'n2_theta_rest')] = sd / sr

        # gap nuisances, per (signed mother, lepton)
        nodes = pd.read_csv(nodes_csv)
        rem = {}
        for (b, ty), pid in NONRES_NODES.items():
            r = nodes[nodes['pdgid'] == pid]
            if not len(r):
                raise LookupError(f'{nodes_csv}: node {pid} missing')
            rem[(b, ty)] = float((r['value'] - r['bf_mc_weighted']).iloc[0])
        self.nonres_remainder = rem
        self.gap_dd = np.ones(n)               # D/D* factor slope: g = 1 + k_dds * gap_dd
        self.gap_add_nonres = np.zeros(n)      # additive c per unit nu
        self.gap_add_etapipi = np.zeros(n)     # additive c per unit k_etapipi
        gap = np.isin(cls_, GAP_CLASSES)
        for m in np.unique(t['mother_pdg']):
            for l_ in (11, 13):
                sel = gap & (t['mother_pdg'].to_numpy() == m) & (lep == l_)
                if not sel.any():
                    continue
                s_d = bfc[sel & (ctype == 'D')].sum()
                s_ds = bfc[sel & (ctype == 'Dst')].sum()
                self.gap_dd[sel & (ctype == 'D')] = 0.5
                if s_ds > 0:
                    self.gap_dd[sel & (ctype == 'Dst')] = -0.5 * s_d / s_ds
                eta = sel & (cls_ == 'sl_gap_eta')
                pipi = sel & (cls_ == 'sl_gap_pipi')
                nonres = sel & (cls_ == 'sl_gap_nonres')
                s_eta = bfc[eta].sum()
                # non-resonant: charged-pion line = node remainder, pi0 line = half (decay-file split)
                moved = 0.0
                for i in np.flatnonzero(nonres):
                    key = t['key'].iat[i]
                    r = rem[(int(b_abs[i]), ctype[i])] * (1.0 if any(abs(x) == 211 for x in key) else 0.5)
                    self.gap_add_nonres[i] = r / bf[i]
                    moved += r
                if s_eta > 0:
                    self.gap_add_nonres[eta] = -c[eta] * moved / s_eta
                    # eta -> pi pi: 50 % of the eta rate per unit k, spread over pi pi by BF_MC
                    self.gap_add_etapipi[eta] = -0.5 * c[eta]
                    if bf[pipi].sum() > 0:
                        self.gap_add_etapipi[pipi] = 0.5 * s_eta / bf[pipi].sum()
        self.row_b_abs = b_abs
        # gap-shape map key per row (M3): '<D|Dst>_<eta|pipi>|<e|mu>' for the eta and pi pi gap lines
        keys = []
        for cl, ty, l_ in zip(cls_, ctype, lep):
            if cl in ('sl_gap_eta', 'sl_gap_pipi') and ty and l_ in (11, 13):
                keys.append(f"{ty}_{'eta' if cl == 'sl_gap_eta' else 'pipi'}|{'e' if l_ == 11 else 'mu'}")
            else:
                keys.append('')
        self.gap_shape_key = np.array(keys, dtype=object)

    # -- slope normalization --------------------------------------------------------------------
    def slope_log_norm(self, b_abs, cell, a, k_pv=0.0):
        """log <exp(a n)> of a PYTHIA cell at generator level (7-slot n, as in the ntuples), computed in log space
        over the filled slots only: finite for any finite a (slope-norm, 2026-12-13; before, exp(a n) overflowed
        for a > ~118 and an empty slot gave 0 x inf = NaN). In the cell PV_CELL with k_pv != 0: <g exp(a n)> with g
        the k_pv factor of each decay's upper-vertex type (sum g N = N), so the cell rate stays exact (b6-dplus)."""
        if k_pv != 0.0 and cell == PV_CELL:
            cnt = self.pv_counts(self.pv_n_counts, b_abs, k_pv)
        else:
            cnt = self.n_counts[(b_abs, cell)]
        return self._log_mean_exp(a * np.arange(len(cnt)), cnt)

    def slope_norm(self, b_abs, cell, a, k_pv=0.0):
        """<exp(a n)> of a PYTHIA cell at generator level (7-slot n, as in the ntuples); may be inf for huge a,
        the weights use slope_log_norm."""
        with np.errstate(over='ignore'):
            return float(np.exp(self.slope_log_norm(b_abs, cell, a, k_pv)))

    # -- gap shape (M3) ------------------------------------------------------------------------
    def gap_shape_ratio(self, key, var, pstar):
        """Ratio w(p*) = f_resonant / f_phase-space of the gap-shape map `key`, variable 'pl' (lepton) or
        'pD' (D+), at the momenta pstar (GeV, Upsilon(4S) frame)."""
        mp = self.gap_maps[key][var]
        i = np.searchsorted(np.asarray(mp['edges']), np.asarray(pstar, dtype=float), side='right')
        return np.asarray(mp['ratio'])[i]

    def gap_shape_factor(self, rows, pstar, var, s_gap, keys=None):
        """Shape factor g = 1 + s_gap (w(p*) - 1) of the eta / pi pi gap B decays (rows of the PDG table;
        -1 or a non-gap row gives 1); pstar NaN gives 1 (e.g. a secondary lepton). keys: the map key per row
        (gap_keys(rows), precomputed by SideArrays)."""
        rows = np.asarray(rows, dtype=int)
        pstar = np.asarray(pstar, dtype=float)
        g = np.ones(len(rows))
        if s_gap == 0:
            return g
        if keys is None:
            keys = self.gap_keys(rows)
        for key in set(keys) - {''}:
            if key not in self.gap_maps:
                raise LookupError(f'gap-shape map {key!r} missing: run scripts/mc_truth/gap_shape_toy.py')
            sel = (keys == key) & np.isfinite(pstar)
            g[sel] = 1 + s_gap * (self.gap_shape_ratio(key, var, pstar[sel]) - 1)
        return g

    def gap_keys(self, rows):
        """Gap-shape map key per row (rows of the PDG table; -1: '')."""
        rows = np.asarray(rows, dtype=int)
        return np.where(rows >= 0, self.gap_shape_key[np.where(rows >= 0, rows, 0)], '')

    # -- weights ------------------------------------------------------------------------------
    def side_weight(self, classes, b_abs, params, use_c=True, pstar=None, var='pl'):
        """Weight of one B decay per row.

        classes : DataFrame with the columns m_class, m_row, m_c, n_body (unprefixed; e.g. the output of
                  `classify_lists`, or `classify_side` with the prefix stripped), and upv (needed for k_pv != 0).
        b_abs : array or scalar, 511 / 521 (0: weight 1).
        params : dict (see `start_params`). use_c : False sets every c to 1 (raw MC; masked lines stay 0
                  only through their class parameter 'zero').
        pstar, var : momenta (GeV, Upsilon(4S) frame) of the particle this B made, 'pl' (lepton side) or
                  'pD' (D side), for the gap-shape factor of M3 and, on the D side, the p*_D factor of the PYTHIA
                  cells (B4-pD: (1 - A exp(-p/p0)) / <...>_cell, NaN p gives 1); None: no shape factors (they
                  need per-candidate momenta, so the mode tables cannot evaluate them; both conserve the rates).
        """
        sa = SideArrays(classes['m_class'], classes['m_row'], classes['m_c'], classes['n_body'], b_abs,
                        pstar=pstar, var=var, upv=classes['upv'] if 'upv' in classes else None)
        return self.side_weight_arrays(sa, params, use_c)

    def side_weight_arrays(self, sa, params, use_c=True):
        """`side_weight` on precomputed SideArrays (the class masks are computed once per SideArrays: S1 speed-up,
        2026-12-08; the same operations as before, so the same numbers)."""
        p = params
        cls_, row, nb, b, has_row, rr = sa.cls_, sa.row, sa.nb, sa.b, sa.has_row, sa.rr
        c = sa.c if use_c else np.ones(len(cls_))
        w = c.copy()
        m = sa.mask

        w[m('veto')] = 0.0
        w[m('n1_excl')] *= p['N1']
        w[m('n2_excl')] *= p['N2']
        w[m('n2_ds_excl')] *= p['N2'] * p['r_s']
        w[m('n2_theta_direct')] *= p['N2'] * (1 + p['theta'])
        mr = m('n2_theta_rest')
        w[mr] *= p['N2'] * (1 - p['theta'] * self.theta_ratio[rr[mr]])
        # PYTHIA cells: c = 1; class factors x slope exp(a n) / <exp(a n)>_cell; in the cell PV_CELL also the
        # upper-vertex P/V factor of k_pv, the slope and p*_D norms then over the k_pv-weighted cell (b6-dplus)
        kpv = p.get(PV_PARAM, 0.0)
        if kpv != 0.0 and sa.upv is None and sa.mask(PV_CELL).any():
            raise ValueError(f'{PV_PARAM} = {kpv} needs the upper-vertex labels: classify the candidates again '
                             f"(bbbar_model.classify_side adds '<side>_upv', 2026-12-21)")
        for cell, fac in (('n1_py_same', p['N1'] * (1 - p['eps'])),
                          ('n1_py_other', None),
                          ('n1_py_rest', p['N1']),
                          ('n2_py', p['N2']),
                          ('n2_ds_py', p['N2'] * p['r_s']),
                          ('charmless_py', 1.0)):
            for bb in (511, 521):
                s2 = sa.cell_mask(cell, bb)
                if s2 is None:
                    continue
                f = fac if fac is not None else p['N1'] * (1 + p['eps'] * self.R[bb])
                kc = kpv if cell == PV_CELL else 0.0
                slope = np.exp(p['a'] * nb[s2] - self.slope_log_norm(bb, cell, p['a'], kc)) if p['a'] else 1.0
                w[s2] = f * slope
                if kc != 0.0:                           # upper-vertex P/V share (k_pv)
                    w[s2] *= self.pv_label_factor(sa.upv[s2], bb, kc)
                if sa.var == 'pD' and sa.pstar is not None and cell in PD_CELLS and p.get('pd_A', 0.0) != 0.0:
                    A, p0 = p['pd_A'], p['pd_p0']
                    x = sa.pstar[s2]
                    w[s2] *= np.where(np.isfinite(x), self.pd_shape(x, A, p0) / self.pd_norm(bb, cell, A, p0, kc),
                                      1.0)
                if sa.var == 'pD' and sa.pstar is not None and cell in PD_CELLS:
                    fbin = np.array([p.get(n, 1.0) for n in PD_BIN_PARAMS], dtype=float)
                    if (fbin != 1.0).any():             # free p*_D bins (F3): f_i / <f>_cell
                        x = sa.pstar[s2]
                        gbin = fbin[sa.pd_bin[s2]] / float(self.pd_bin_fractions(bb, cell, kc) @ fbin)
                        w[s2] *= np.where(np.isfinite(x), gbin, 1.0)
                    k_, lam_ = p.get('pd_k', 0.0), p.get('pd_lam', 0.0)
                    if k_ != 0.0 or lam_ != 0.0:          # power form (a): p^k exp(-lam p) / <...>_cell
                        x = sa.pstar[s2]
                        gpow = self.pd_power_factor(np.nan_to_num(x, nan=1.0), bb, cell, k_, lam_, kc)
                        w[s2] *= np.where(np.isfinite(x), gpow, 1.0)
                    kt_, be_ = p.get('pd_kt', 0.0), p.get('pd_beta', 0.0)
                    if kt_ != 0.0 or be_ != 0.0:          # physics form: p^kt exp(-beta m_X^2) / <...>_cell
                        x = sa.pstar[s2]
                        gmx = self.pd_mx_factor(np.nan_to_num(x, nan=1.0), bb, cell, kt_, be_, kc)
                        w[s2] *= np.where(np.isfinite(x), gmx, 1.0)
        w[m('sl_rsl', 'sl_tau_rsl')] *= p['r_SL']
        w[m('sl_broad', 'sl_tau_broad')] *= p['r_bg']
        mg = m(*GAP_CLASSES)
        if mg.any():
            ri = rr[mg]
            base = c[mg] + p['nu_nonres'] * self.gap_add_nonres[ri] + p['k_etapipi'] * self.gap_add_etapipi[ri]
            if not use_c:
                base = base - c[mg] + 1.0
            w[mg] = p['r_bg'] * (1 + p['k_dds'] * self.gap_dd[ri]) * base
        if sa.pstar is not None and p.get('s_gap', 0.0) != 0.0:
            if sa.gap_keys is None:
                sa.gap_keys = self.gap_keys(np.where(has_row, row, -1))
            w *= self.gap_shape_factor(np.where(has_row, row, -1), sa.pstar, sa.var, p['s_gap'], keys=sa.gap_keys)
        w[b == 0] = 1.0
        return w

    def d1_weight(self, mother, grandmother, params):
        """Event factor of the D1(2420) table on the candidate D's chain (M2-c): x w3 if the D comes
        directly from a D1 (D pi pi), x w2 if from a D*+- whose mother is a D1 (D* pi), else 1."""
        d1, via = d1_masks(mother, grandmother)
        return d1_factor(d1, via, params)

    def event_weight(self, df, params, sides=('D', 'ell'), use_c=True, d1=True):
        """Event weight of candidates classified with `classify_side` / `classify_samples`: product of
        the side weights over `sides` (comb: both; hadB: ('D',)), times the D1 factor if the columns
        D_genMotherPDG and D_genGMPDG are present and d1 is True, and with k_dpup != 0 (b6-dplus-diag, study only)
        times 1 + k_dpup where the D is a true upper-vertex D+- (dplus_upper_mask). The gap-shape factor (M3) uses
        ell_CMS_p on the lepton side (primary leptons only: |ell_genMotherPDG| = 511 or 521) and D_CMS_p
        on the D side, when those columns are present."""
        return self.event_weight_prepared(self.prepare(df, sides, d1=d1), params, use_c=use_c)

    def event_weight_prepared(self, prep, params, use_c=True):
        """`event_weight` on a PreparedEvents (see `prepare`)."""
        side_w, d1w = self.side_weights_prepared(prep, params, use_c=use_c)
        w = d1w.copy()
        for s_ in prep.sides:
            w *= side_w[s_]
        return w

    def side_weights(self, df, params, sides=('D', 'ell'), use_c=True, d1=True):
        """The factors of `event_weight`: ({side: weight of that side's B decay}, candidate factor = the D1 factor
        times the k_dpup factor of b6-dplus-diag). The event
        weight is their product. With use_c False a side's weight is its weight per unit c (M5: the c
        derivative of an event is the other sides' weights times this side's weight per unit c)."""
        return self.side_weights_prepared(self.prepare(df, sides, d1=d1), params, use_c=use_c)

    def prepare(self, df, sides=('D', 'ell'), d1=True):
        """The arrays the weights need, taken from the candidates `df` once (S1 speed-up, 2026-12-08): per side a
        SideArrays (classes, rows, c, n_body, |B|, momentum for the shape factors, upper-vertex P/V label if the
        '<side>_upv' column is there), and the D1 masks. Evaluate with
        `event_weight_prepared` / `side_weights_prepared`; later changes of df are not seen."""
        sa = {}
        for s_ in sides:
            pstar, var = None, 'pl'
            if s_ == 'ell' and 'ell_CMS_p' in df:
                pstar = df['ell_CMS_p'].to_numpy(dtype=float).copy()
                if 'ell_genMotherPDG' in df:
                    prim = np.isin(np.abs(df['ell_genMotherPDG'].to_numpy()), (511, 521))
                    pstar[~prim] = np.nan
            elif s_ == 'D' and 'D_CMS_p' in df:
                pstar, var = df['D_CMS_p'].to_numpy(dtype=float), 'pD'
            upv = df[f'{s_}_upv'].to_numpy() if f'{s_}_upv' in df else None
            sa[s_] = SideArrays(df[f'{s_}_m_class'], df[f'{s_}_m_row'], df[f'{s_}_m_c'], df[f'{s_}_n_body'],
                                df[f'{s_}_b_abs'].to_numpy(), pstar=pstar, var=var, upv=upv)
        masks = None
        if d1 and 'D_genMotherPDG' in df and 'D_genGMPDG' in df:
            masks = d1_masks(df['D_genMotherPDG'], df['D_genGMPDG'])
        dpup = dplus_upper_mask(df) if 'D' in sides else None
        return PreparedEvents(tuple(sides), sa, masks, len(df), dpup)

    def side_weights_prepared(self, prep, params, use_c=True):
        """`side_weights` on a PreparedEvents."""
        out = {s_: self.side_weight_arrays(prep.side[s_], params, use_c) for s_ in prep.sides}
        d1w = np.ones(prep.n)
        if prep.d1 is not None:
            d1w = np.asarray(d1_factor(*prep.d1, params), dtype=float)
        k = params.get(DPUP_PARAM, 0.0)
        if k != 0.0 and 'D' in prep.sides and prep.n:          # b6-dplus-diag: a candidate factor like the D1 one
            if prep.dpup is None:
                raise ValueError(f'{DPUP_PARAM} = {k} needs the columns {list(DPUP_COLUMNS)}, D_genMotherPDG, '
                                 'D_genGMPDG and the D side\'s classification (b6-dplus-diag)')
            d1w = d1w * np.where(prep.dpup, 1.0 + k, 1.0)
        return out, d1w


MODEL_TRUTH_COLUMNS = ('ell_CMS_p', 'ell_genMotherPDG', 'D_CMS_p', 'D_genMotherPDG', 'D_genGMPDG') + DPUP_COLUMNS


def model_columns(sides=('D', 'ell')):
    """The columns the model weights read (`ModelWeights.prepare`): the class columns of each side and the momenta
    and truth of the shape and D1 factors (and of the k_dpup label, DPUP_COLUMNS)."""
    return [f'{s_}_{c}' for s_ in sides for c in ('m_class', 'm_row', 'm_c', 'n_body', 'b_abs', 'upv')] + \
        list(MODEL_TRUTH_COLUMNS)


def d1_masks(mother, grandmother):
    """(D directly from a D1, D from a D*+- whose mother is a D1) of the candidate D's chain."""
    mo, gm = np.abs(np.asarray(mother)), np.abs(np.asarray(grandmother))
    d1 = np.isin(mo, (10413, 10423))
    via = (mo == 413) & np.isin(gm, (10413, 10423))
    return d1, via


def d1_factor(d1, via, params):
    w2, w3 = d1_weights(params['k_d1'])
    return np.where(d1, w3, np.where(via, w2, 1.0))


class SideArrays:
    """One side's B decays as arrays (classes, PDG-table rows, c, n_body, |B|, momentum, upper-vertex P/V label or
    None), with the class masks computed once on first use (S1 speed-up, 2026-12-08)."""

    def __init__(self, cls_, row, c, nb, b, pstar=None, var='pl', upv=None):
        self.cls_ = np.asarray(cls_)
        self.upv = None if upv is None else np.asarray(upv, dtype=object)
        self.row = np.asarray(row, dtype=int)
        self.c = np.asarray(c, dtype=float)
        self.nb = np.asarray(nb, dtype=int)
        self.b = np.broadcast_to(np.asarray(b), self.cls_.shape)
        self.has_row = self.row >= 0
        self.rr = np.where(self.has_row, self.row, 0)
        self.pstar = None if pstar is None else np.asarray(pstar, dtype=float)
        self.var = var
        self.gap_keys = None
        self.pd_bin = None
        if self.pstar is not None and var == 'pD':
            i = np.searchsorted(np.asarray(PD_BIN_EDGES), np.nan_to_num(self.pstar, nan=0.0), side='right') - 1
            self.pd_bin = np.clip(i, 0, len(PD_BIN_EDGES) - 2)
        self._masks, self._cells = {}, {}

    def mask(self, *names):
        if names not in self._masks:
            self._masks[names] = np.isin(self.cls_, names)
        return self._masks[names]

    def cell_mask(self, cell, b_abs):
        """Rows of a PYTHIA cell and |B| (None if there are none)."""
        k = (cell, b_abs)
        if k not in self._cells:
            s2 = (self.cls_ == cell) & (self.b == b_abs)
            self._cells[k] = s2 if s2.any() else None
        return self._cells[k]


@dataclass
class PreparedEvents:
    sides: tuple
    side: dict
    d1: tuple
    n: int
    dpup: object = None      # bool mask of the candidates with a true upper-vertex D+- (b6-dplus-diag) or None


def dplus_upper_mask(df):
    """b6-dplus-diag (user 2026-12-21): True where the candidate's D is a true D+- from the upper vertex of its B,
    with the vertex label of the pair truth (bbbar_pairs.pair_labels, b6-pairs): |D_mcPDG| = 411 and
    sign(D_mcPDG) sign(flavour of the D's B) > 0, the flavour from bbbar_pairs.side_flavor (D_b_flavor, then the
    generator mother / grandmother, then the n1 rule); an unknown flavour is not upper. None if a column of
    DPUP_COLUMNS, the generator mother / grandmother (the only flavour of PYTHIA B0 decays, whose b_flavor is 0) or
    the D side's classification is missing (review 2026-12-21)."""
    if any(c not in df for c in DPUP_COLUMNS + ('D_genMotherPDG', 'D_genGMPDG', 'D_b_abs', 'D_m_class')):
        return None
    import bbbar_pairs as bp
    d = np.nan_to_num(df['D_mcPDG'].to_numpy(dtype=float), nan=0.0).astype(np.int64)
    f = bp.side_flavor(df, 'D')
    return (np.abs(d) == 411) & (f != 0) & (np.sign(d) * np.sign(f) > 0)


def _select_dm(t, dm_region):
    if dm_region is None or 'dm_region' not in t:
        return t
    keep = [dm_region] if isinstance(dm_region, str) else list(dm_region)
    return t[t['dm_region'].isin(keep)].reset_index(drop=True)


def load_classified(paths, model=None, dm_region=None):
    """Classified sample tables, once: {(region, component, side, b_abs, file tag): table} for
    `first_order_change` and studies that evaluate many parameter points."""
    model = model or ModelTable()
    out = {}
    for path in paths:
        tag = os.path.basename(path)[len('bbbar_modes_'):-len('.csv')]
        region = pm._region(tag)
        for key, t in classify_mode_tables(dt.load_mode_tables(path), model).items():
            out[(region,) + key + (tag,)] = _select_dm(t, dm_region)
    return out


def first_order_change(classified, weights, params, ref=None, use_c=False):
    """First-order relative change (%) of the comb + hadB yield per region from the sample tables.

    classified : output of `load_classified`. Y = comb (counted once) + hadB. With per-side marginal tables
    the comb product weight is linearized: dY = sum over comb D and comb ell rows of y (w - w_ref) + sum
    over hadB rows of y (w - w_ref). ref : reference parameters (default `neutral_params()`); use_c :
    include the nominal c (False = raw MC, as in the piece-4 effect tables). Returns {region: percent}.
    """
    ref = neutral_params() if ref is None else ref
    acc = {}
    for (region, comp, side, b_abs, _tag), t in classified.items():
        y = t['sum_w'].to_numpy()
        w1 = weights.side_weight(t, b_abs, params, use_c)
        w0 = weights.side_weight(t, b_abs, ref, use_c)
        d, base = acc.get(region, (0.0, 0.0))
        d += float((y * (w1 - w0)).sum())
        if comp == 'hadB' or side == 'D':
            base += float((y * w0).sum())
        acc[region] = (d, base)
    return {r: 100 * d / base for r, (d, base) in acc.items()}


# --------------------------------------------------------------------------------------------
# Step B2: composition study (docs/details/BBBAR_MODEL.md, section 3; decisions of 2026-12-01: docs/details/DECISIONS_LOG.md, B2.1-B2.9)
# --------------------------------------------------------------------------------------------
# Counting views: 'both' = every B decay of the target sample (comb: two, hadB: one); 'D' = the B of
# the D (comb D side + hadB); 'ell' = the B of the lepton (comb ell side + hadB).
VIEWS = {'both': (('comb', 'D'), ('comb', 'ell'), ('hadB', 'D')),
         'D': (('comb', 'D'), ('hadB', 'D')),
         'ell': (('comb', 'ell'), ('hadB', 'D'))}

# Class sets of the distance D(X, Y): the classes counted as "not followed by the model".
#   all       every class
#   no_N1N2   the classes not scaled by N1 or N2 (a minimal model with N1, N2 free)
#   no_model  the classes that carry no model parameter (m_param c, one or zero): what the full model
#             of step B1 leaves; mostly measured lines, whose sigma_c the toys cover
CLASS_SETS = {
    'all': tuple(CLASSES),
    'no_N1N2': tuple(c for c, v in CLASSES.items() if not ({'N1', 'N2'} & set(v[0].split(',')))),
    'no_model': tuple(c for c, v in CLASSES.items() if v[0] in ('c', 'one', 'zero')),
}


def _tag_parts(tag):
    """(run, channel) of a sample-table tag '<run>_<channel>_<region>'."""
    p = tag.split('_')
    return p[0], p[1]


def composition(classified, with_c=True, level='class'):
    """Composition of comb + hadB by model class, per (region, channel, view).

    classified : output of `load_classified` (optionally restricted to one dm_region there).
    with_c : weight every B decay by the nominal c of its own row; level : 'class' (`CLASSES`) or
    'group' (`GROUPS`). Returns a long DataFrame: region, channel ('e', 'mu', 'all'), view, cls,
    sum_w, share (fraction of the column).
    """
    rows = []
    for (region, comp, side, b_abs, tag), t in classified.items():
        _, ch = _tag_parts(tag)
        w = t['sum_w'] * (t['m_c'] if with_c else 1.0)
        key = t['m_class'] if level == 'class' else t['m_class'].map(lambda c: CLASSES[c][2])
        part = w.groupby(key).sum()
        for view, members in VIEWS.items():
            if (comp, side) in members:
                for ch_ in (ch, 'all'):
                    rows += [dict(region=region, channel=ch_, view=view, cls=c, sum_w=v) for c, v in part.items()]
    df = pd.DataFrame(rows).groupby(['region', 'channel', 'view', 'cls'], as_index=False)['sum_w'].sum()
    df['share'] = df['sum_w'] / df.groupby(['region', 'channel', 'view'])['sum_w'].transform('sum')
    return df


def distance(comp, x, y, class_set='all', channel='all', view='both'):
    """Composition distance D(X, Y) = sqrt(sum over the classes of the set (f_X - f_Y)^2), with f the
    fractions of the whole comb + hadB yield of each region (not renormalized inside the set)."""
    sel = comp[(comp['channel'] == channel) & (comp['view'] == view)]
    classes = set(CLASS_SETS[class_set])
    f = sel[sel['cls'].isin(classes)].pivot_table(index='cls', columns='region', values='share', fill_value=0.0)
    if x not in f or y not in f:
        return np.nan
    return float(np.sqrt(((f[x] - f[y]) ** 2).sum()))


LEVERAGE_STEPS = {'N1': ('rel', 0.10), 'N2': ('abs', 0.13), 'r_s': ('abs', 0.25), 'eps': ('abs', 0.2),
                  'theta': ('abs', 0.35), 'a': ('abs', 0.1), 'r_SL': ('abs', 0.05), 'r_bg': ('mul', 1.86),
                  'k_dds': ('abs', 1.0), 'nu_nonres': ('abs', 1.0), 'k_etapipi': ('abs', 1.0)}


def leverage(classified, weights, base='SR', ref=None):
    """First-order change (%) of every region's comb + hadB yield, and of its ratio to the yield of the
    region `base` (d_ratio_to_base = dY - dY_base), per parameter step (`LEVERAGE_STEPS`: about one prior width; N1 +10 %, a +0.1), per lepton
    channel. Uses `first_order_change` (comb product linearized; k_d1 and s_gap need the ntuples)."""
    ref = start_params() if ref is None else ref
    rows = []
    for ch in ('e', 'mu', 'all'):
        cl = {k: v for k, v in classified.items() if ch == 'all' or _tag_parts(k[4])[1] == ch}
        for name, (kind, step) in LEVERAGE_STEPS.items():
            p = dict(ref)
            p[name] = ref[name] * (1 + step) if kind == 'rel' else (ref[name] * step if kind == 'mul' else ref[name] + step)
            dy = first_order_change(cl, weights, p, ref=ref, use_c=True)
            for r, v in dy.items():
                rows.append(dict(channel=ch, parameter=name, step=f'{kind} {step:g}', region=r, dY=v,
                                 d_ratio_to_base=(v - dy[base]) if base in dy else np.nan))
    return pd.DataFrame(rows)


def write_composition_tables(paths=None, out_dir=None, model=None, weights=None):
    """Step B2 outputs, written to csv_output: bbbar_composition_shares.csv (all dm_region values present
    in the tables, kept apart), bbbar_composition_distances.csv, bbbar_composition_leverage.csv.
    The D_M window is used for distances and leverage when the tables carry dm_region."""
    import glob
    out_dir = out_dir or pm.CSV_DIR
    paths = paths or sorted(glob.glob(os.path.join(pm.CSV_DIR, 'bbbar_modes_*.csv')))
    model = model or ModelTable()
    weights = weights or ModelWeights(model)
    full = load_classified(paths, model)
    has_dm = any('dm_region' in t for t in full.values())
    shares = []
    for dm in (sorted({v for t in full.values() if 'dm_region' in t for v in t['dm_region']}) if has_dm else ['all']):
        cl = {k: _select_dm(t, dm) for k, t in full.items()} if has_dm else full
        for with_c in (False, True):
            for level in ('class', 'group'):
                c = composition(cl, with_c=with_c, level=level)
                c.insert(0, 'dm_region', dm)
                c.insert(1, 'weights', 'c' if with_c else 'raw')
                c.insert(2, 'level', level)
                shares.append(c)
    shares = pd.concat(shares, ignore_index=True)
    win = {k: _select_dm(t, 'window') for k, t in full.items()} if has_dm else full
    comp = composition(win, with_c=True, level='class')
    regions = [r for r in pm.REGIONS if r in set(comp['region'])]
    drows = []
    for ch in ('e', 'mu', 'all'):
        for view in VIEWS:
            for cs in CLASS_SETS:
                for i, x in enumerate(regions):
                    for y in regions[i + 1:]:
                        drows.append(dict(dm_region='window' if has_dm else 'all', channel=ch, view=view,
                                          class_set=cs, x=x, y=y, D=distance(comp, x, y, cs, ch, view)))
    dist = pd.DataFrame(drows)
    lev = leverage(win, weights)
    lev.insert(0, 'dm_region', 'window' if has_dm else 'all')
    for name, df in (('shares', shares), ('distances', dist), ('leverage', lev)):
        df.to_csv(os.path.join(out_dir, f'bbbar_composition_{name}.csv'), index=False, float_format='%.6g')
    return shares, dist, lev


if __name__ == '__main__':
    s, d, l = write_composition_tables()
    print(d[(d['channel'] == 'all') & (d['view'] == 'both')].to_string(index=False))


# --------------------------------------------------------------------------------------------
# Which B decays the model weights, per region and component (M5 addendum of 2026-12-03; M6.5 helper)
# --------------------------------------------------------------------------------------------
QQ_COL = 'B0_isContinuumEvent'


def cr_sides(component, df):
    """[(rows, sides, group)] of one component in a control region: rows a bool mask of df, sides the B decays the
    model weights (None: no model weight), group the normalization group ('model', 'fakeD', 'fakeTracks', 'qq').
    Every qq event (B0_isContinuumEvent == 1) is 'qq'; BB events: comb both B; hadB, signal and normalization
    modes, other signal: their one B (D side); fakeL: the D's B; fakeD: the lepton's B; fakeTracks: none.
    bkg_other_TDTl must be empty (a check category, user 2026-12-03)."""
    n = len(df)
    qq = (df[QQ_COL].to_numpy() == 1) if QQ_COL in df else np.full(n, component == 'bkg_continuum')
    out = []
    if qq.any():
        out.append((qq, None, 'qq'))
    bb = ~qq
    if not bb.any():
        return out
    if component == 'bkg_other_TDTl':
        raise ValueError(f'bkg_other_TDTl has {n} candidates: the truth classification is incomplete')
    if component == 'bkg_fakeTracks':
        out.append((bb, None, 'fakeTracks'))
    elif component == 'bkg_combinatorial':
        out.append((bb, ('D', 'ell'), 'model'))
    elif component == 'bkg_fakeD':
        out.append((bb, ('ell',), 'fakeD'))
    else:                                    # hadB, fakeL (the D's B), signal and normalization modes, other signal
        out.append((bb, ('D',), 'model'))
    return out


def sr_sides(component):
    """The SR scope: comb (both B) and hadB (its B) only (DEFAULT_SCOPE)."""
    return DEFAULT_SCOPE.get(component)


def tuned_weights(samples, tuning, region, channel, model=None, column='BB_weight', norms=True,
                  allow_unusable=False, sr_all=False):
    """M6.5: the BBbar weight of every candidate after the tuning, in a column (default 'BB_weight'), in place.

    samples : {component: DataFrame} from utilities.classify_mc_dict (classified here with both sides where needed);
    tuning : the tuning JSON (path or dict, scripts/5_BBbkg_tuning.py) or a parameter dict; region : 'SR', 'CC-comb',
    'WC-comb', 'WC-tight'; channel : 'e' or 'mu'. In the SR the model weights comb + hadB only and every other
    candidate gets 1, unless sr_all (b10-weights): then every BB event is weighted with the B decays of cr_sides and no
    fitted normalization; in a control region every BB event is weighted as in the tuning (cr_sides) and, with norms=True,
    the fitted fakeD normalization, continuum and fakeTracks scales of that region and channel are applied too.
    WC-tight is a control region (user, 2026-12-04) used only to validate the tuning: every BB event is weighted, and
    its normalizations stay 1 (the tuning has none for it).
    M6.8 f1: a tuning JSON whose fit is not usable (status.usable false; an older JSON without that flag counts as
    usable only if its fit was valid and its closure passed) raises a ValueError, unless allow_unusable=True (then a
    warning); a plain parameter dict is taken as it is."""
    import json as _json
    if isinstance(tuning, str):
        tuning = _json.load(open(tuning))
    if isinstance(tuning, dict) and isinstance(tuning.get('status'), dict):
        st = tuning['status']
        usable = st.get('usable')
        if usable is None:
            usable = bool(st.get('valid')) and bool((tuning.get('closure') or {}).get('passed'))
        if not usable:
            msg = ('tuned_weights: the tuning fit is not usable (' + '; '.join(st.get('reasons') or
                   ['status.valid false or closure failed']) + ')')
            if not allow_unusable:
                raise ValueError(msg + '; pass allow_unusable=True to use it anyway')
            import warnings as _warnings
            _warnings.warn(msg, stacklevel=2)
    cfg = (tuning.get('config') or {}) if isinstance(tuning, dict) else {}
    if norms and cfg.get('fakeD_win') and region in (cfg.get('regions') or ()):   # fdwin: WC-tight, SR unaffected
        raise ValueError('tuned_weights: a fakeD_win tuning (fdwin study) scales the fake D of the D_M window only; '
                         'per-candidate control-region weights do not know the D_M interval: not supported')
    if region == 'SR' and cfg.get('dplus_up'):         # b6-dplus-diag: a study factor, never in the SR (review)
        raise ValueError(f'tuned_weights: the tuning fits the study factor {DPUP_PARAM} (--dplus-up, '
                         'b6-dplus-diag): not for the SR')
    params = dict(start_params())
    params.update(tuning.get('parameters', tuning) if isinstance(tuning, dict) else {})
    params = {k: (v['value'] if isinstance(v, dict) else v) for k, v in params.items()}
    model = model or ModelTable()
    W = ModelWeights(model)
    norm_spec = tuning.get('norms', {}) if isinstance(tuning, dict) else {}
    pv_on = params.get(PV_PARAM, 0.0) != 0.0
    dpup_on = params.get(DPUP_PARAM, 0.0) != 0.0     # b6-dplus-diag (study): its label needs D_b_flavor

    def unclassified(d, sides):
        """A side without its class columns (or, with k_pv on, without the upper-vertex label of b6-dplus; with
        k_dpup on, the D side without its B flavour)."""
        return any(f'{s}_m_class' not in d or (pv_on and f'{s}_upv' not in d) or
                   (dpup_on and s == 'D' and 'D_b_flavor' not in d) for s in sides)

    for comp, df in samples.items():
        if df is None or not len(df):
            continue
        w = np.ones(len(df))
        if region == 'SR' and (sr_sides(comp) or not sr_all):
            sides = sr_sides(comp)
            if sides:
                if unclassified(df, sides):
                    classify_samples({comp: df}, model, scope={comp: sides})
                w = W.event_weight(df, params, sides=sides)
        else:
            for rows, sides, group in cr_sides(comp, df):
                if sides is not None:
                    sub = df[rows]
                    if unclassified(sub, sides):
                        res = {comp: sub.copy()}
                        classify_samples(res, model, scope={comp: sides})
                        sub = res[comp]
                    w[rows] = W.event_weight(sub, params, sides=sides)
                if norms and region != 'SR':
                    w[rows] *= _norm_scale(norm_spec, params, group, region, channel)
                    if group == 'fakeD':                 # wcsb-tilt: per-candidate p*_D factor (1 without a tilt)
                        w[rows] *= _tilt_factor(norm_spec, params, group, region, channel, df[rows])
        df[column] = w
    return samples


PD_FORM_NP = 'bbbar_pd_form'     # SR nuisance of the p*_D form (B4-mx-nominal, 2026-12-10): +1 sigma = bins - mx
# MissM2 tails of comb + hadB (v3-wce-accept, user 2026-12-19): (name, above, below, +1 sigma as a fraction), GeV^2
MISSM2_TAILS = (('tail_low', -np.inf, -3.8, 0.05), ('tail_high', 7.7, np.inf, 0.08))
PD_FORM_SAME_CONFIG = ('fit_model', 'regions', 'channels', 'runs', 'd_window', 'd_sidebands', 'mc_scale',
                       'mu_eff_table', 'lepton_twophoton')         # the lepton ID tables (pid-switch, 2026-12-23)


def _tuning_doc(tuning):
    import json as _json
    return _json.load(open(tuning)) if isinstance(tuning, str) else tuning


def pd_form_shift(samples, nominal, alternative, region, channel, model=None, column='BB_dw_pd_form', norms=True,
                  allow_unusable=False):
    """The p*_D form systematic per candidate (B4-mx-nominal, user 2026-12-10), in place: column = w(alternative) -
    w(nominal), both from `tuned_weights` with their own fitted parameters (each fit refit all its parameters, so the
    difference includes the readjustment of a, N1, N2, ... to the form). nominal / alternative: tuning JSONs (path or
    dict) of the same configuration (PD_FORM_SAME_CONFIG and binning equal) with different p*_D forms, normally mx
    and bins of one multi-form run (`5_BBbkg_tuning.py --pd-form mx bins`). Convention as the M5 NPs: one nuisance
    PD_FORM_NP, linear and symmetric; the SR templates are base x (w_nom +- dw) (histosys + normsys), +1 sigma = the
    alternative. Returns samples; the nominal weight stays in no column (call tuned_weights for it)."""
    nom, alt = _tuning_doc(nominal), _tuning_doc(alternative)
    cn, ca = nom.get('config', {}), alt.get('config', {})
    for k in PD_FORM_SAME_CONFIG:
        if cn.get(k) != ca.get(k):
            raise ValueError(f'pd_form_shift: the two tunings differ in config.{k} ({cn.get(k)} vs {ca.get(k)})')
    for k, c in (('nominal', cn), ('alternative', ca)):
        if c.get('dplus_up'):
            raise ValueError(f'pd_form_shift: the {k} tuning fits the study factor {DPUP_PARAM} (--dplus-up, '
                             'b6-dplus-diag): not for the SR templates')
    for k in ('fakeD_tilt', 'fakeD_win', 'pv_up'):     # wcsb-tilt, fdwin, b6-dplus k_pv (absent = off)
        if bool(cn.get(k, False)) != bool(ca.get(k, False)):
            raise ValueError(f"pd_form_shift: the two tunings differ in config.{k} ({cn.get(k)} vs {ca.get(k)})")
    if nom.get('binning') != alt.get('binning'):
        raise ValueError('pd_form_shift: the two tunings have different binnings (not the same run)')
    if cn.get('pd_form') == ca.get('pd_form'):
        raise ValueError(f"pd_form_shift: both tunings have the p*_D form {cn.get('pd_form')}")
    tmp = '__pd_form_shift_w'
    tuned_weights(samples, nom, region, channel, model=model, column=column, norms=norms,
                  allow_unusable=allow_unusable)
    tuned_weights(samples, alt, region, channel, model=model, column=tmp, norms=norms,
                  allow_unusable=allow_unusable)
    for df in samples.values():
        if df is None or not len(df):
            continue
        df[column] = df[tmp] - df[column]
        del df[tmp]
    return samples


def group_name(group, region, channel):
    """The normalization group of the tuning objective: 'model' (no normalization), fakeD and qq per region and
    channel, fakeTracks per channel (one joint e + mu fit has the groups of both channels)."""
    if group in ('fakeD', 'qq'):
        return f'{group}_{region}_{channel}'
    if group == 'fakeTracks':
        return f'fakeTracks_{channel}'
    return group


# fake-D p*_D tilt (wcsb-tilt, user 2026-12-18; bbbar_fit builds it): factor 1 + t (clip(D_CMS_p, 0, TILT_X_MAX) -
# TILT_P0) on the BB fake D of a region and channel, t = the 'coef' norm of the group <fakeD group> + TILT_SUFFIX
TILT_COL, TILT_P0, TILT_X_MAX, TILT_BOUND, TILT_SUFFIX = 'D_CMS_p', 1.0, 2.6, 0.6, '|pDtilt'

# fake-D window factor (fdwin study, user 2026-12-20; bbbar_io builds it): the BB fake D of the D_M window terms is in
# the group <fakeD group> + WIN_SUFFIX (its tilt twin in <fakeD group> + WIN_SUFFIX + TILT_SUFFIX), so a free Norm
# win_fakeD_<region>, shared by e and mu, scales the fake D of that region's window only (the sidebands keep 1)
WIN_SUFFIX, WIN_NORM = '|win', 'win_fakeD_{region}'


def tilt_x(df):
    """x - TILT_P0 of the fake-D p*_D tilt per candidate (x = D_CMS_p clipped to [0, TILT_X_MAX])."""
    return np.clip(np.asarray(df[TILT_COL], dtype=float), 0.0, TILT_X_MAX) - TILT_P0


def _tilt_factor(spec, params, group, region, channel, df):
    """Per-candidate fake-D p*_D tilt factor of a group from the tuning JSON's 'norms' (1 without a 'coef' norm)."""
    tag = group_name(group, region, channel) + TILT_SUFFIX
    f = np.ones(len(df))
    for name, nm in spec.items():
        if nm.get('kind') == 'coef' and tag in nm.get('groups', ()):
            f = f + float(params.get(name, 0.0)) * tilt_x(df)
    return f


def _norm_scale(spec, params, group, region, channel):
    """Scale of a normalization group from the tuning JSON's 'norms' ({name: {groups, kind, width}})."""
    tag = group_name(group, region, channel)
    s = 1.0
    for name, nm in spec.items():
        if tag in nm.get('groups', ()) and nm.get('kind') != 'coef':
            x = params.get(name, 1.0 if nm['kind'] == 'free' else 0.0)
            s *= x if nm['kind'] == 'free' else max(1.0 + nm['width'] * x, 1e-6)
    return s
