"""Source model of the decay-line corrections c and its toys (step B1 model code, point M4).

Decisions (docs/B1_MODEL_CODE_REVIEW.md, section 3.4, all 2026-12-02):
  M4.1 (b)  every c is a linear expression in named, independent sources, frozen at the nominal
            construction; written by pdg_match.py (`c_source_tables`: csv_output/b_mode_c_sources.csv and
            b_mode_c_source_list.csv); a per-row step clips c at 0; tau rows are R x partner.
  M4.2 A1+L1 the common components of decision 4.2 (`COMMON_COMPONENTS`, written to
            Samples/dec/c_common_sources.json): a component that is already inside a quoted error is taken
            out of it ("carve": the source keeps its total uncertainty), the Upsilon(4S) production ratio is
            added on top ("add"); B0 / B+ copies share their common part ("pair").
  M4.3 S1, P1, D1  Gaussian sources (symmetrized errors), c < 0 clipped at 0, the D_s0* -> D_s pi0 source
            one-sided with the nominal c at the PDG central value; fixed seed.
  M4.4 (a)  the analytic covariance A A^T is the result; 1000 toys check it; a few full rebuilds of the
            PDG table check the frozen construction.
  M4.5 (a)  the full source model is handed to M5 (`SourceModel`); truncation into eigen-NPs happens there.

Units: A[row, source] = dc_row / dz_source, z ~ N(0, 1) (one-sided sources: |z|). Rows are the rows of
csv_output/b_mode_pdg_table.csv (the `m_row` of bbbar_model). Only the rows that M1 (b) draws carry
coefficients (`m_draw` in yes / inputs / ratio of bbbar_model.CLASSES); a tau line of a broad D** state
keeps its R only (its partner is under r_broad+gap).

Run: python3 scripts/tools/bbbar_toys.py   (writes the JSON, prints the checks on the sample tables)
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pdg_match as pm            # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
COMMON_JSON = os.path.join(ROOT, 'Samples', 'dec', 'c_common_sources.json')
DRAWN = ('yes', 'inputs', 'ratio')

# --------------------------------------------------------------------------------------------
# Common components (M4.2). Values checked on 2026-12-02 (docs/B1_MODEL_CODE_REVIEW.md, 3.4).
# --------------------------------------------------------------------------------------------
# 1. BaBar 2011 D(*)Dbar(*)K (arXiv:1011.3929), Table III columns (i) detection/PID and (j) D(*), K_S
#    branching fractions + B counting, sqrt(i^2 + j^2) / BF per mode; S042.266 and S041.332 also average
#    Belle, so BaBar's weight in them reduces the share (about 0.67 and 0.86).
BABAR_2011 = {'S042.260': 0.054, 'S042.261': 0.063, 'S042.262': 0.062, 'S042.263': 0.066, 'S042.264': 0.060,
              'S042.265': 0.051, 'S042.266': 0.042, 'S042.267': 0.052, 'S042.268': 0.054, 'S042.269': 0.075,
              'S041.328': 0.046, 'S041.330': 0.045, 'S041.329': 0.059, 'S041.331': 0.060, 'S041.332': 0.039,
              'S041.333': 0.063, 'S041.334': 0.062, 'S041.335': 0.084, 'S041.336': 0.064, 'S041.337': 0.057,
              'S041.338': 0.060, 'S041.339': 0.061}
# 2. B(D_s+ -> phi pi+) = 4.49 +- 0.40 % (S034.6): its rescaling error as a share of each PDG average
#    (inverse-variance share of the printed second error; pdgapi listings, 2026-12-02).
PHI_PI = {'S042.49': 0.055, 'S042.50': 0.043, 'S042.66': 0.044, 'S042.103': 0.085, 'S041.72': 0.013,
          'S041.176': 0.036, 'S041.175': 0.089, 'S041.177': 0.091, 'S042.253': 0.009, 'S041.321': 0.016,
          'S041.28': 0.086, 'S042.389': 0.106}
# 3. D sub-decay normalizations (PDG 2026), one source per species; per PDG value: relative error times the
#    number of such D in its final state (a D* counts also as a D0: D* -> D0 pi). Which D modes each
#    measurement used is not recorded: rho = 1 is an upper estimate. Not on the BaBar 2011 values (their
#    column (j) holds these errors), nor the D_s term on the values that carry the phi pi rescaling.
D_SPECIES = {'D+': ('D_Kpipi', 0.015, 'D+ -> K- pi+ pi+ 9.31 +- 0.14 % (S031.1)'),
             'D0': ('D0_modes', 0.015, 'D0 modes 0.8-3.5 % (S032.1 K- pi+ 0.76 %, S032.8 3.5 %, S032.2 1.7 %); 1.5 % taken'),
             'D*+': ('Dstp_D0pi', 0.0073, 'D*+ -> D0 pi+ 67.7 +- 0.5 % (M062.1)'),
             'D*0': ('Dst0_modes', 0.014, 'D*0 -> D0 pi0 64.7 +- 0.9 % (M061.1)'),
             'D_s': ('Ds_KKpi', 0.015, 'D_s+ -> K+ K- pi+ 5.45 +- 0.08 % (S034.40, S = 1.28)')}


def _d_species(tok):
    """D species named by one token of a PDG description (a D* counts also as a D0; a D_1, D_2* as a D*+:
    they are reconstructed through D*+ pi)."""
    if tok.startswith('D_s'):
        return ('D_s',)
    if '(2010)' in tok or tok in ('D^*()-', 'D^*()+', 'D^*()-+', 'D^*()+-'):
        return ('D*+', 'D0')
    if '(2007)0' in tok or tok in ('D^*()0', 'Dbar^*()0'):
        return ('D*0', 'D0')
    if tok in ('D+', 'D-', 'D+-', 'D-+'):
        return ('D+',)
    if tok in ('D0', 'Dbar0'):
        return ('D0',)
    if re.match(r'^(Dbar|D)_[12]', tok):
        return ('D*+', 'D0')
    return ()


# 4. Upsilon(4S) production: f+-/f00 = 1.052 +- 0.031 (PDG M047R10, HFLAV): a BF measured assuming equal
#    production moves by +1.51 % (B0) / -1.44 % (B+) per 1 sigma; not in the quoted errors (added). On PDG
#    values only (the HFLAV overrides use the measured fractions; the externals are separate).
F00 = {'B0': 0.031 / 2.052, 'B+': -0.031 / (1.052 * 2.052)}
F00_HOW = ('exact', 'product', 'node', 'nonres', 'isospin')
# 5. D_s0*(2317)+ -> D_s+ pi0 = (100 +0 -19.8) % (PDG M172.1): the 20 % extra_uncertainty of the four
#    product lines, merged into one one-sided source (c can only rise).
DS0_REL = 0.2                # the extra_uncertainty of the four lines (PDG: -19.8 %)
# c ~ 1/B with B = 1 - DS0_REL |z|: second moment of (1/B - 1) about the nominal (M4.4), in units of DS0_REL
_zz = np.abs(np.random.default_rng(1).standard_normal(2_000_000))
DS0_RMS = float(np.sqrt(np.mean((1.0 / np.clip(1.0 - DS0_REL * _zz, 0.2, 1.0) - 1.0) ** 2)) / DS0_REL)
del _zz
DS0_KEYS = [(511, (-411, 10431)), (511, (-413, 10431)), (521, (-421, 10431)), (521, (-423, 10431))]
# 6. LHCb externals (pdg_exceptions.json, arXiv:2405.00098 and 2212.02717): the parts named in each entry's
#    reason. Keys of the B+ entries; the B0 entries are isospin copies with the same parts.
LHCB_B0_COPY = {(-20423, 431): (-20413, 431), (-20423, 433): (-20413, 433), (-10423, 431): (-10413, 431),
                (-10423, 433): (-10413, 433), (-425, 431): (-415, 431), (-425, 433): (-415, 433),
                (431, -411, 211): (431, -421, -211), (431, -421, 111): (431, -411, 111),
                (433, -411, 211): (433, -421, -211), (433, -421, 111): (433, -411, 111)}
S042_49_REL = 0.098          # B(B0 -> D*- D_s+) 8.165 +- 0.802 e-3, the normalization of every LHCb line
RSTAR_REL = 0.16 / 1.32      # R* = B(D*- D_s*+ pi+)/B(D*- D_s+ pi+) = 1.32 +- 0.07 +- 0.14
COMPOSITION_REL = 0.30       # "D** composition of the D_s*+ mode assumed equal (+-30 %)"
D1_REL = 0.10                # "extra 10 % for that fraction and the unmeasured isospin pattern"
DSSTAR_DS_REL = 0.4 / 0.9    # D_s*/D_s = 0.9 +- 0.4 (assumed)
# 8. B0 / B+ semileptonic overrides (4.6, HFLAV isospin averages): B0 and B+ share their common part.
ISO_CODE = {-411: -421, -413: -423, -10413: -10423, -415: -425, -10411: -10421, -20413: -20423}


def _key(s):
    return tuple(int(x) for x in s.split('_'))


def _stem(tok):
    return re.sub(r'\(.*?\)', '', tok)


def _final_tokens(description):
    """Tokens of the measured final state of a PDG description: the B daughters, with a parent that the
    description decays ('A B , A --> x y' or 'A B x B(A --> x y + z w)') replaced by the first alternative of
    its decay."""
    body = description.split('-->', 1)[1] if '-->' in description else description
    m = re.split(r' , | x B\(', body, maxsplit=1)
    top = m[0].split()
    if len(m) > 1:
        for sub in re.split(r' , ', m[1]):
            if '-->' not in sub:
                continue
            parent, prods = sub.split('-->', 1)
            prods = prods.strip().rstrip(')').split(' + ')[0].split()
            ps = _stem(parent.strip())
            for i, tok in enumerate(top):
                if _stem(tok) == ps:
                    top = top[:i] + prods + top[i + 1:]
                    break
    return top


def _d_count(description):
    """Number of each D species in the measured final state of a PDG description."""
    out = {k: 0 for k in D_SPECIES}
    for tok in _final_tokens(description):
        for s in _d_species(tok):
            out[s] += 1
    return out


def build_common_components(entries, sources, table):
    """The component list of M4.2 from the constants above and the source model of pdg_match.

    entries, sources : `pm.c_source_tables(table)`; table : the mode table (for the row classes).
    Returns a list of dicts: name, mode ('carve', 'add', 'merge', 'pair'), kind ('gaussian' or
    'one_sided'), acts_on {source: relative size of the source's value}, source (reference), note.
    """
    src = sources.set_index('name')
    meas_rows = set(np.flatnonzero(table['how'].isin(['exact', 'product', 'node', 'nonres', 'isospin'])))
    used_in_meas = set(entries.loc[entries['row'].isin(meas_rows), 'source'])
    pdg_meas = sorted(s for s in used_in_meas if s.startswith('pdg:'))
    comps = []
    comps.append(dict(name='BaBar2011_DDK_common', mode='carve', kind='gaussian',
                      acts_on={f'pdg:{k}': v for k, v in BABAR_2011.items() if f'pdg:{k}' in src.index},
                      source='BaBar arXiv:1011.3929 Table III (i)+(j)', note='component 1'))
    # 6 LHCb chain first, so that the S042.49 part (linked to pdg:S042.49) inherits the phi pi share
    rel = {}
    for k in list(LHCB_B0_COPY) + list(LHCB_B0_COPY.values()):
        m = 521 if k in LHCB_B0_COPY else 511
        name = f'ext:{m}:{pm._src_key(k)}'
        if name in src.index:
            rel[k] = (name, float(src.loc[name, 'rel']))
    lhcb = {k: n for k, (n, _) in rel.items()}

    def both(keys):
        return [lhcb[k] for k in keys if k in lhcb] + [lhcb[LHCB_B0_COPY[k]] for k in keys if LHCB_B0_COPY.get(k) in lhcb]

    def rel_of(k):
        return rel[k][1]
    comps.append(dict(name='pdg:S042.49', mode='carve', kind='gaussian',
                      acts_on={n: S042_49_REL for n in lhcb.values()},
                      source='S042.49 (9.8 %): the normalization of the LHCb lines', note='component 6, linked'))
    comps.append(dict(name='LHCb_D1_Dpipi_fraction', mode='carve', kind='gaussian',
                      acts_on={n: D1_REL for n in both([(-10423, 431), (-10423, 433)])},
                      source='exception reason: extra 10 %', note='component 6'))
    star = [(-20423, 433), (-10423, 433), (-425, 433)]
    comps.append(dict(name='LHCb_Rstar', mode='carve', kind='gaussian', acts_on={n: RSTAR_REL for n in both(star)},
                      source='R* = 1.32 +- 0.16 (arXiv:2405.00098)', note='component 6'))
    comps.append(dict(name='LHCb_Dsstar_composition', mode='carve', kind='gaussian',
                      acts_on={n: COMPOSITION_REL for n in both(star)},
                      source='exception reason: D** composition of the D_s*+ mode, +-30 %', note='component 6'))
    three = [(431, -411, 211), (431, -421, 111), (433, -411, 211), (433, -421, 111)]
    r_bridge = float(np.sqrt(max(rel_of((431, -411, 211)) ** 2 - rel_of((-425, 431)) ** 2, 0.0)))
    comps.append(dict(name='LHCb_bridge', mode='carve', kind='gaussian', acts_on={n: r_bridge for n in both(three)},
                      source='D2* fit fraction of 2212.02717 and the 30 % bridge', note='component 6'))
    r_ds = float(np.sqrt(max(rel_of((433, -411, 211)) ** 2 - rel_of((431, -411, 211)) ** 2, 0.0)))
    comps.append(dict(name='LHCb_Dsstar_over_Ds', mode='carve', kind='gaussian',
                      acts_on={n: r_ds for n in both([(433, -411, 211), (433, -421, 111)])},
                      source='D_s*/D_s = 0.9 +- 0.4 (assumed)', note='component 6'))
    ff = {'LHCb_FF_D1prime': ([(-20423, 431), (-20423, 433)], np.sqrt(rel_of((-20423, 431)) ** 2 - S042_49_REL ** 2)),
          'LHCb_FF_D1': ([(-10423, 431), (-10423, 433)],
                         np.sqrt(rel_of((-10423, 431)) ** 2 - S042_49_REL ** 2 - D1_REL ** 2)),
          'LHCb_FF_D2': ([(-425, 431), (-425, 433), (431, -411, 211), (431, -421, 111), (433, -411, 211),
                          (433, -421, 111)], np.sqrt(rel_of((-425, 431)) ** 2 - S042_49_REL ** 2))}
    # carved after the named parts (S042.49, R*, composition, D1, bridge, D_s*/D_s): where an entry's
    # quoted error is smaller than its parts in quadrature, the cap trims the fit fraction, not those parts
    for name, (keys, r) in ff.items():
        comps.append(dict(name=name, mode='carve', kind='gaussian', acts_on={n: float(r) for n in both(keys)},
                          source='LHCb fit fraction (arXiv:2405.00098, 2212.02717) and statistics', note='component 6'))
    comps.append(dict(name='phi_pi_rescaling', mode='carve', kind='gaussian',
                      acts_on={f'pdg:{k}': v for k, v in PHI_PI.items() if f'pdg:{k}' in src.index},
                      source='B(D_s -> phi pi+) = 4.49 +- 0.40 % (S034.6)', note='component 2'))
    babar = {f'pdg:{k}' for k in BABAR_2011}
    phipi = {f'pdg:{k}' for k in PHI_PI}
    counts = {s: _d_count(str(src.loc[s, 'info'])) for s in pdg_meas}
    for sp, (name, r, ref) in D_SPECIES.items():
        acts = {}
        for s in pdg_meas:
            n = counts[s][sp]
            if n == 0 or s in babar or (sp == 'D_s' and s in phipi):
                continue
            acts[s] = n * r
        comps.append(dict(name=name, mode='carve', kind='gaussian', acts_on=acts, source=ref, note='component 3'))
    comps.append(dict(name='f00_fpm', mode='add', kind='gaussian',
                      acts_on={s: (F00['B0'] if s.startswith('pdg:S042') else F00['B+'])
                               for s in pdg_meas if s.startswith(('pdg:S042', 'pdg:S041'))},
                      rows_how=list(F00_HOW), rows_hadronic=True,
                      source='f+-/f00 = 1.052 +- 0.031 (PDG M047R10)',
                      note='component 4, added; only on the rows of measured hadronic kinds (not on the '
                           'externals, overrides, tau ratios or semileptonic rows, whatever source they share)'))
    comps.append(dict(name='Ds0star_to_Dspi0', mode='merge', kind='one_sided', scale=DS0_RMS,
                      acts_on={f'erel:{m}:{pm._src_key(k)}': 1.0 for m, k in DS0_KEYS},
                      source='D_s0*(2317) -> D_s pi0 = 100 +0 -19.8 % (PDG M172.1)', note='component 5'))
    pairs = []
    for name in src.index:
        if name.startswith('ovr:511:'):
            k = _key(name.split(':', 2)[2])
            other = f'ovr:521:{pm._src_key(tuple(ISO_CODE.get(c, c) for c in k))}'
            if other in src.index:
                pairs.append([name, other])
    for b_plus, b0 in LHCB_B0_COPY.items():
        if b_plus in lhcb and b0 in lhcb:
            pairs.append([lhcb[b0], lhcb[b_plus]])
    comps.append(dict(name='isospin_pairs', mode='pair', kind='gaussian', acts_on={},
                      pairs=pairs, source='4.6: B0 and B+ isospin averages; LHCb B0 lines as isospin copies',
                      note='component 8 and the LHCb B0 copies: common part min(rel), rest independent'))
    return comps


def write_common_json(path=COMMON_JSON, table=None):
    table = table if table is not None else pm.build_mode_pdg_table()
    entries, sources = pm.c_source_tables(table)
    comps = build_common_components(entries, sources, table)
    doc = dict(meta=dict(written_by='scripts/tools/bbbar_toys.py (write_common_json)',
                         decisions='docs/B1_MODEL_CODE_REVIEW.md, section 3.4, M4.2 (2026-12-02)',
                         units='acts_on: relative size of the component, as a fraction of the value of the '
                               'source it acts on; carve: taken out of that source; add: on top; merge: the '
                               'sources become one; pair: B0/B+ copies share their common part'),
               components=comps)
    with open(path, 'w') as f:
        json.dump(doc, f, indent=1)
    return comps


# --------------------------------------------------------------------------------------------
# Source model
# --------------------------------------------------------------------------------------------
class SourceModel:
    """The c of every row of the mode table as c = clip(a0 + A z, 0), z independent unit sources (M4.5).

    Attributes: c (nominal, table), a0, A (rows x sources, numpy), names (source names), kind
    ({name: 'gaussian' or 'one_sided'}), drawn (bool per row, M1 b), carve_overflow (sources whose
    components exceeded their uncertainty; their components were scaled down).
    """

    def __init__(self, table=None, components=None, model_table=None, components_json=None):
        import bbbar_model as bm
        self.table = table if table is not None else pm.build_mode_pdg_table()
        entries, sources = pm.c_source_tables(self.table)
        self.sources = sources.set_index('name')
        if components is None:
            if components_json and os.path.exists(components_json):
                components = json.load(open(components_json))['components']
            else:
                components = build_common_components(entries, sources, self.table)
        self.components = components
        mt = model_table or bm.ModelTable()
        if len(mt.table) != len(self.table) or not (mt.table['key'].tolist() == self.table['key'].tolist()):
            raise ValueError('the model table and the PDG table differ: rerun pdg_match.py')
        self.m_class = mt.table['m_class'].to_numpy()
        self.drawn = mt.table['m_draw'].isin(DRAWN).to_numpy()
        e = entries[entries['source'] != '']
        names = sorted(set(e['source']))
        col = {n: i for i, n in enumerate(names)}
        A = np.zeros((len(self.table), len(names)))
        np.add.at(A, (e['row'].to_numpy(), e['source'].map(col).to_numpy()), e['coef'].to_numpy())
        # M1 (b): only the drawn rows move; a tau line of a broad D** state keeps its R only
        A[~self.drawn] = 0.0
        tb = self.m_class == 'sl_tau_broad'
        keep_r = np.array([n.startswith('R:') for n in names])
        A[np.ix_(tb, ~keep_r)] = 0.0
        self.c = self.table['c'].to_numpy(dtype=float)
        self.a0 = np.array(self.table.attrs['c_a0'], dtype=float)
        self.A, self.names = A, names
        self.kind = {n: 'gaussian' for n in names}
        self.carve_overflow = []
        self.one_sided_rel = {}
        for comp in components:
            self._apply(comp)
        used = np.abs(self.A).sum(axis=0) > 0
        self.A = self.A[:, used]
        self.names = [n for n, u in zip(self.names, used) if u]
        self.kind = {n: self.kind[n] for n in self.names}
        self.col = {n: i for i, n in enumerate(self.names)}

    # ----------------------------------------------------------------------------------------
    def _column(self, name, kind='gaussian'):
        if name not in self.kind:
            self.names.append(name)
            self.kind[name] = kind
            self.A = np.hstack([self.A, np.zeros((len(self.A), 1))])
        return self.names.index(name)

    def _row_mask(self, comp):
        """Rows a component may act on (all, unless it names kinds of rows)."""
        mask = np.ones(len(self.A), dtype=bool)
        if comp.get('rows_how'):
            mask &= self.table['how'].isin(comp['rows_how']).to_numpy()
        if comp.get('rows_hadronic'):
            mask &= ~self.table['is_sl'].astype(bool).to_numpy()
        return mask

    def _rel(self, name):
        return float(self.sources.loc[name, 'rel']) if name in self.sources.index else np.nan

    def _apply(self, comp):
        mode = comp['mode']
        if mode == 'pair':
            for a, b in comp['pairs']:
                if a not in self.kind or b not in self.kind:
                    continue
                ia, ib = self.names.index(a), self.names.index(b)
                # remaining (independent) relative uncertainty of each, after the carves so far
                ra, rb = self._rel(a) * self._left.get(a, 1.0), self._rel(b) * self._left.get(b, 1.0)
                r = min(ra, rb)
                if not (r > 0):
                    continue
                j = self._column(f'iso:{a}')
                for i, ri, n in ((ia, ra, a), (ib, rb, b)):
                    q = r / ri
                    self.A[:, j] += q * self.A[:, i]
                    self.A[:, i] *= np.sqrt(max(1.0 - q * q, 0.0))
                    self._left[n] = self._left.get(n, 1.0) * np.sqrt(max(1.0 - q * q, 0.0))
            return
        if mode == 'merge':
            j = self._column(comp['name'], comp['kind'])
            self.one_sided_rel[comp['name']] = DS0_REL
            for s in comp['acts_on']:
                if s in self.kind and s != comp['name']:
                    i = self.names.index(s)
                    self.A[:, j] += float(comp.get('scale', 1.0)) * self.A[:, i]
                    self.A[:, i] = 0.0
            return
        j = self._column(comp['name'], comp['kind'])
        for s, r in comp['acts_on'].items():
            if s not in self.kind:
                continue
            i = self.names.index(s)
            rel = self._rel(s)
            if not (rel > 0):
                continue
            q = r / rel                                 # the component as a fraction of the source's sigma
            left = self._left.get(s, 1.0)
            if mode == 'add':                           # on top: q x the source's original column
                mask = self._row_mask(comp)
                self.A[mask, j] += q * self.A[mask, i] / left
                continue
            if q >= left:                               # more than what is left of the quoted error
                self.carve_overflow.append((comp['name'], s, round(q, 4), round(left, 4)))
                q = left
            self.A[:, j] += q * self.A[:, i] / left
            new_left = np.sqrt(max(left * left - q * q, 0.0))
            self.A[:, i] *= new_left / left
            self._left[s] = new_left

    @property
    def _left(self):
        if not hasattr(self, '_left_'):
            self._left_ = {}
        return self._left_

    # ----------------------------------------------------------------------------------------
    def sigma(self):
        """sigma of every c from the source model (one-sided sources with their second moment about the
        nominal, M4.4)."""
        return np.sqrt((self.A ** 2).sum(axis=1))

    def covariance(self, rows=None):
        A = self.A if rows is None else self.A[rows]
        return A @ A.T

    def delta_c(self, z):
        """Linear change of every c for a source vector z (one-sided sources enter with |z|; their column is
        scaled to the second moment of c about the nominal, so this is a linear stand-in, used for checks)."""
        z = np.asarray(z, dtype=float).copy()
        one = np.array([self.kind[n] == 'one_sided' for n in self.names])
        z[one] = np.abs(z[one])
        return self.A @ z

    def toys(self, n, seed=20261202):
        """n toys of all c: (n, rows). Gaussian sources (S1), clip at 0 (P1); the one-sided D_s0* source
        acts as c / B, B = 1 - r |z| with r its relative size (D1)."""
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((n, len(self.names)))
        one = np.array([self.kind[m] == 'one_sided' for m in self.names])
        zl = z.copy()
        zl[:, one] = 0.0
        c = self.a0[None, :] + zl @ self.A.T
        for j in np.flatnonzero(one):
            rows = np.flatnonzero(self.A[:, j])
            r = self.one_sided_rel.get(self.names[j], DS0_REL)
            b = np.clip(1.0 - r * np.abs(z[:, j]), 0.2, 1.0)[:, None]
            c[:, rows] = c[:, rows] / b
        c = np.clip(c, 0.0, None)
        return np.where(self.drawn[None, :], c, self.c[None, :])


# --------------------------------------------------------------------------------------------
# Yields on the sample tables
# --------------------------------------------------------------------------------------------
def yield_gradients(classified, weights, params=None, n_rows=None):
    """Per (region, channel): (g, Y) with g[row] = dY / dc_row at the nominal point and Y the nominal yield
    (comb counted once + hadB), from the mode tables (comb product linearized, as `first_order_change`).
    classified : bbbar_model.load_classified; weights : bbbar_model.ModelWeights."""
    import bbbar_model as bm
    params = params or bm.start_params()
    n = len(pm.read_table(pm.DEFAULT_TABLE_CSV)) if n_rows is None else n_rows
    out = {}
    for (region, comp, side, b_abs, tag), t in classified.items():
        ch = bm._tag_parts(tag)[1]
        y = t['sum_w'].to_numpy()
        w = weights.side_weight(t, b_abs, params, True)
        w1 = weights.side_weight(t, b_abs, params, False)          # weight per unit c (c set to 1)
        rows = t['m_row'].to_numpy()
        ok = rows >= 0
        for key in ((region, ch), (region, 'all')):
            g, Y = out.get(key, (np.zeros(n), 0.0))
            np.add.at(g, rows[ok], (y * w1)[ok])
            if comp == 'hadB' or side == 'D':
                Y += float((y * w).sum())
            out[key] = (g, Y)
    return out


def yield_sigmas(model, grads, base='CC-comb'):
    """sigma (%) of each region's yield and of each transfer base -> region, analytic (A A^T)."""
    rows = []
    for (region, ch), (g, Y) in grads.items():
        v = (g[:len(model.c)] / Y) @ model.A
        rows.append(dict(region=region, channel=ch, kind='yield', sigma=100 * np.sqrt((v ** 2).sum()), v=v))
    df = pd.DataFrame(rows)
    out = [r for r in df.drop(columns='v').to_dict('records')]
    for ch in df['channel'].unique():
        sub = df[df['channel'] == ch].set_index('region')
        if base not in sub.index:
            continue
        for r in sub.index:
            if r != base:
                d = sub.loc[r, 'v'] - sub.loc[base, 'v']
                out.append(dict(region=f'{base}->{r}', channel=ch, kind='transfer', sigma=100 * np.sqrt((d ** 2).sum())))
    return pd.DataFrame(out)


def toy_check(model, grads, n=1000, seed=20261202, base='CC-comb'):
    """Toy sigma (%) and mean shift (%) of the yields and transfers, against the analytic sigma."""
    c = model.toys(n, seed)
    dc = c - model.c[None, :]
    rel = {}
    for (region, ch), (g, Y) in grads.items():
        rel[(region, ch)] = dc @ g[:len(model.c)] / Y
    rows = []
    an = yield_sigmas(model, grads, base).set_index(['region', 'channel'])
    for (region, ch), x in rel.items():
        rows.append(dict(region=region, channel=ch, toy_sigma=100 * x.std(ddof=1), toy_mean=100 * x.mean(),
                         analytic=an.loc[(region, ch), 'sigma']))
        if region != base and (base, ch) in rel:
            d = x - rel[(base, ch)]
            rows.append(dict(region=f'{base}->{region}', channel=ch, toy_sigma=100 * d.std(ddof=1),
                             toy_mean=100 * d.mean(), analytic=an.loc[(f'{base}->{region}', ch), 'sigma']))
    out = pd.DataFrame(rows)
    out['ratio'] = out['toy_sigma'] / out['analytic']
    return out


# --------------------------------------------------------------------------------------------
# Structural check: full rebuilds of the PDG table with drawn inputs (M4.1)
# --------------------------------------------------------------------------------------------
def rebuild_check(n=20, seed=7, table=None, drawn_rows=None):
    """Draw the inputs of pdg_match (PDG values, external and override entries, tau ratios), rebuild the
    table and compare every c with the frozen linear prediction a0 + A_inputs z (construction sources only,
    before the M4.2 components; erel, interf, unset, unm and limit are uncertainties, not inputs: z = 0).
    drawn_rows : optional bool array (e.g. the rows M1 (b) draws as a whole: `SourceModel.drawn` without the
    broad-D** tau rows, whose partner is not drawn); the deviations are then taken over those rows only.
    The rebuilt c is clipped at 0 like the toys (P1).
    Returns per toy: max and median |c_rebuild - c_linear| / sigma_c over the rows with sigma_c > 0 whose
    construction did not switch, their count above 0.1, the number of rows whose construction switched
    (PDG entry or `how`) and their largest deviation, and the worst rows."""
    import copy
    pdl = pm.dt.load_pdl()
    modes = pm.dt.build_mode_table(pdl=pdl)
    dec_all = pm.dt.parse_dec(mothers=None, pdl=pdl)
    pdg = pm.load_pdg_table()
    exc = pm.load_exceptions()
    t0 = table if table is not None else pm.build_mode_pdg_table(modes, pdg, exc, dec_all, pdl)
    entries, _ = pm.c_source_tables(t0)
    e = entries[entries['source'] != '']
    names = sorted(set(e['source']))
    col = {nm: i for i, nm in enumerate(names)}
    A = np.zeros((len(t0), len(names)))
    np.add.at(A, (e['row'].to_numpy(), e['source'].map(col).to_numpy()), e['coef'].to_numpy())
    a0 = np.array(t0.attrs['c_a0'])
    is_input = np.array([nm.split(':')[0] in ('pdg', 'ovr', 'ext', 'R') for nm in names])
    rng = np.random.default_rng(seed)
    s0 = t0['sigma_c'].to_numpy()
    res = []
    for it in range(n):
        z = rng.standard_normal(len(names)) * is_input
        zd = dict(zip(names, z))
        p = copy.deepcopy(pdg)
        for rec in p['nodes']:
            zz = zd.get(f'pdg:{rec["pdgid"]}', 0.0)
            if zz and rec.get('value') is not None:
                err = 0.5 * ((rec.get('error_positive') or 0.0) + (rec.get('error_negative') or 0.0))
                rec['value'] = rec['value'] + zz * err
        ex = copy.deepcopy(exc)
        for x in ex:
            if x['action'] in ('override', 'external'):
                kind = 'ovr' if x['action'] == 'override' else 'ext'
                zz = zd.get(f'{kind}:{int(x["mother"])}:{pm._src_key(pm.collapse_key(x["key"]))}', 0.0)
                x['value'] = float(x['value']) + zz * float(x['error'])
            elif x['action'] == 'tau_ratio':
                zz = zd.get(f'R:{x["source"]}', 0.0)
                x['ratio'] = float(x['ratio']) * (1.0 + zz * float(x['relative']))
        try:
            t1 = pm.build_mode_pdg_table(modes, p, ex, dec_all, pdl)
        except ValueError as err:
            res.append(dict(toy=it, error=str(err)))
            continue
        lin = np.clip(a0 + A @ z, 0.0, None)
        # rows whose construction switched (another PDG entry of the same size, a reordered duplicate):
        # the frozen model keeps the nominal construction on purpose (M4.1); reported apart
        switched = (t1['pdgids'].to_numpy() != t0['pdgids'].to_numpy()) | (t1['how'].to_numpy() != t0['how'].to_numpy())
        ok = np.isfinite(s0) & (s0 > 0) & (t0['how'].to_numpy() != '')
        drawn = ok if drawn_rows is None else ok & drawn_rows
        dev = np.abs(np.clip(t1['c'].to_numpy(), 0.0, None) - lin) / np.where(ok, s0, 1.0)   # P1 clips both
        same = drawn & ~switched
        d = dev[same]
        worst = np.argsort(-d)[:3]
        rows = np.flatnonzero(same)[worst]
        res.append(dict(toy=it, max_dev=float(d.max()), median_dev=float(np.median(d)),
                        n_above_0p1=int((d > 0.1).sum()), n_switched=int((switched & ok).sum()),
                        max_dev_switched=float(dev[switched & ok].max()) if (switched & ok).any() else 0.0,
                        worst=';'.join(f'{t0["dec_lines"].iat[r]}:{d[w]:.3f}' for r, w in zip(rows, worst))))
    return pd.DataFrame(res)


def main():
    import glob
    import bbbar_model as bm
    table = pm.build_mode_pdg_table()
    comps = write_common_json(table=table)
    print(f'wrote {COMMON_JSON}: {len(comps)} components')
    m = SourceModel(table=table, components=comps)
    print(f'source model: {len(m.names)} sources on {int((np.abs(m.A).sum(axis=1) > 0).sum())} rows; '
          f'carve overflows: {m.carve_overflow}')
    paths = sorted(glob.glob(os.path.join(pm.CSV_DIR, 'bbbar_modes_*.csv')))
    mt = bm.ModelTable()
    cl = bm.load_classified(paths, mt, dm_region='window')
    grads = yield_gradients(cl, bm.ModelWeights(mt))
    with pd.option_context('display.width', 200, 'display.float_format', '{:.3f}'.format):
        print(toy_check(m, grads).to_string(index=False))


if __name__ == '__main__':
    main()
