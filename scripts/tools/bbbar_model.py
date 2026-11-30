"""BBbar background model: line lookup and model classes of B decays (B0 model code, point M1).

Every B decay of an event (side, b_abs, 7-slot daughter list) is turned into
  - its row of the PDG comparison table `csv_output/b_mode_pdg_table.csv` (exclusive decays),
  - its nominal correction c (from the decay's own row; anti-B rows included),
  - its model class, the parameters that scale it and whether the 4.1/4.2 toys draw its sigma_c.

Decisions behind the rules: `docs/B0_MODEL_CODE_REVIEW.md`, point M1 (2026-11-30), built on B0 pieces 3
and 4 (`docs/B0_PIECE3_REVIEW.md`, `docs/B0_PIECE4_REVIEW.md`). Precedence of the classes:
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

# order and labels of the share table (docs/B0_MODEL_CODE_REVIEW.md, M1 fact 6)
GROUPS = ['measured hadronic', 'N1 exclusive', 'N1 PYTHIA same', 'N1 PYTHIA other', 'N1 PYTHIA rest',
          'N2 exclusive theta', 'N2 exclusive D_s', 'N2 exclusive other', 'N2 PYTHIA', 'r_SL',
          'tau r_SL', 'broad D** and tau', 'gap eta', 'gap pipi', 'gap non-resonant', 'other',
          'no ancestor B']

# Components the model weights act on (M1-d): component -> sides whose B decay is weighted.
# The scope is a parameter: the user may extend it to every component of the tuning regions,
# provided the same weights enter the SR templates (B9).
DEFAULT_SCOPE = {'bkg_combinatorial': ('D', 'ell'), 'bkg_hadronicB_secondaryL': ('D',)}

OUT_COLUMNS = ['m_class', 'm_row', 'm_c', 'm_sigma_c', 'm_param', 'm_draw', 'gen_class', 'list_state',
               'b_flavor', 'n_charm', 'n_charmonium', 'flavor_ambiguous']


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
      gen_class, list_state, b_flavor, n_charm, n_charmonium, flavor_ambiguous : from
                  `decay_table.classify_decays` (charm counts are lower bounds if list_state > 0).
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
        param = CLASSES[cls_][0]
        if param == 'one':
            c = 1.0
        elif param == 'zero':
            c = 0.0
        recs.append((cls_, pos, c, s, param, draw))
    u = pd.DataFrame(recs, columns=['m_class', 'm_row', 'm_c', 'm_sigma_c', 'm_param', 'm_draw'])
    for col in ('gen_class', 'list_state', 'b_flavor', 'n_charm', 'n_charmonium', 'flavor_ambiguous'):
        u[col] = r[col].to_numpy()
    return u.iloc[inverse].reset_index(drop=True)[OUT_COLUMNS]


def _no_b_frame(n):
    return pd.DataFrame({'m_class': ['no_b'] * n, 'm_row': -1, 'm_c': 1.0, 'm_sigma_c': np.nan,
                         'm_param': 'one', 'm_draw': 'no', 'gen_class': 0, 'list_state': 0,
                         'b_flavor': 0, 'n_charm': 0, 'n_charmonium': 0, 'flavor_ambiguous': False})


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
        out[key] = pd.concat([t.reset_index(drop=True), res], axis=1)
    return out


# --------------------------------------------------------------------------------------------
# Shares
# --------------------------------------------------------------------------------------------
TABLE_LABELS = {('comb', 'D'): 'comb D', ('comb', 'ell'): 'comb ell', ('hadB', 'D'): 'hadB'}


def class_shares(paths, model=None, weight='sum_w', with_c=False):
    """Yield share per class group (%), per region and table, summed over the given sample files.

    paths : list of `bbbar_modes_<tag>.csv` files (region from the tag: combCR, SR, WC).
    with_c : weight every decay with the nominal c of its own B (the comb product weight needs the
             ntuples). Returns a DataFrame: rows `GROUPS`, columns (region, table).
    """
    model = model or ModelTable()
    acc = {}
    for path in paths:
        tag = os.path.basename(path)[len('bbbar_modes_'):-len('.csv')]
        region = pm._region(tag)
        for key, t in classify_mode_tables(dt.load_mode_tables(path), model).items():
            col = (region, TABLE_LABELS[key[:2]])
            w = t[weight] * (t['m_c'] if with_c else 1.0)
            g = t['m_class'].map(lambda c: CLASSES[c][2])
            part = w.groupby(g).sum()
            acc[col] = part if col not in acc else acc[col].add(part, fill_value=0.0)
    df = pd.DataFrame(acc).reindex(GROUPS).fillna(0.0)
    df = 100 * df / df.sum()
    order = [(r, tb) for r in ('combCR', 'SR', 'WC') for tb in ('comb D', 'comb ell', 'hadB')]
    return df[[c for c in order if c in df.columns]]
