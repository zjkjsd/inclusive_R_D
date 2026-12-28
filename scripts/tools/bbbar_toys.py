"""Source model of the decay-line corrections c and its toys (step B1 model code, point M4).

Decisions (docs/details/BBBAR_FIT.md, section 8; records: docs/details/DECISIONS_LOG.md, M4.1-M4.5, all 2026-12-02):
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
# Common components (M4.2). Values checked on 2026-12-02 (docs/details/BBBAR_FIT.md, section 8.3).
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
                         decisions='docs/details/BBBAR_FIT.md, section 8.3; record: docs/details/DECISIONS_LOG.md, M4.2 (2026-12-02)',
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


# ============================================================================================
# M5: propagation through the linearized tuning into eigen-NPs (decisions of 2026-12-02,
# docs/details/BBBAR_FIT.md, section 9; records: docs/details/DECISIONS_LOG.md, M5.1-M5.5)
# ============================================================================================
# M5.4 S1: sources kept out of the rotation (they also act in the SR fit; B10 may tie them to its NPs)
NAMED_SOURCE_COMPONENTS = ('f00_fpm', 'D_Kpipi', 'D0_modes', 'Dstp_D0pi', 'Dst0_modes', 'Ds_KKpi')
_DLNU = {-411, -413, -421, -423}
KEEP_FRACTION, MAX_NPS = 0.99, 20         # M5.4 K1
# piece-3 inclusive D_s constraint (docs/details/BBBAR_MODEL.md, section 6.5; point 3.2; scripts/mc_truth/p32_prior_scan.py):
# D_s+ X = M_s + N2 r_s (U_s + f_s P), % of B decays; f_s central 0.2 (N2 = 0.93 for B0), range 0-0.4
RS_INPUTS = {511: dict(U_s=3.972, P=8.16), 521: dict(U_s=3.959, P=7.43)}
RS_FS, RS_N2 = 0.2, 0.93


def named_sources(names):
    """Sources kept as their own NPs (M5.4 S1): f+-/f00, the D sub-decay BFs, the B0/B+ D(*) l nu inputs."""
    out = []
    for n in names:
        if n in NAMED_SOURCE_COMPONENTS:
            out.append(n)
            continue
        key = n[4:] if n.startswith('iso:') else n
        if key.startswith('ovr:'):
            codes = {int(c) for c in key.split(':', 2)[2].split('_')}
            if len(codes) == 3 and codes & _DLNU and {-11, 12} <= codes:
                out.append(n)
    return out


def _n_ds(names):
    """Upper-vertex D_s+ of a final state of a B (mother +511 / +521: b-bar -> c-bar W+, W+ -> c s-bar), counted
    as the piece-3 truth does: D_s+, D_s*+, D_s0*+ and D_s1(2460)+ (evt.pdl 'D_s1+', 20433) give a D_s+;
    D_s1(2536)+ (evt.pdl "D'_s1+", 10433) decays to D(*) K and is not counted. With this definition the
    measured rate minus the LHCb lines (added on 2026-11-20) is the piece-3 M_s of 2026-11-19 (5.683 / 5.78 %)."""
    return sum(1 for x in str(names).split() if re.match(r"^(D_s|D_s\*|D_s0\*|D_s1)\+$", x))


def rs_beta(model, f_s=RS_FS, n2=RS_N2):
    """The r_s - LHCb correlation of M5.3: per source, the shift of the r_s prior centre,
    delta r_s = - delta M_s / (N2 (U_s + f_s P)), averaged over B0 and B+ (r_s is common); M_s = the rate
    (% of B decays) of the measured D_s-producing lines after c. Returns (beta over sources, {b: M_s})."""
    t = model.table
    meas = np.char.startswith(model.m_class.astype(str), 'meas')
    beta = np.zeros(len(model.names))
    ms = {}
    for b, inp in RS_INPUTS.items():
        sel = meas & (t['mother_pdg'].to_numpy() == b)
        n = t['names'].map(_n_ds).to_numpy() * sel
        bf = t['bf_mc'].to_numpy(dtype=float) * n
        ms[b] = 100 * float((model.c * bf).sum())
        dms = 100 * bf @ model.A                              # % per source sigma
        beta += -dms / (n2 * (inp['U_s'] + f_s * inp['P'])) / len(RS_INPUTS)
    return beta, ms


def _masked(t, obj, arr):
    return arr[obj.mask[t.name]]


BOUND_PARAMS = ('nu_nonres',)   # held in the M5 refits; their own parameter NP (nu-np, user 2026-12-17)


def propagate(setups, model, use_rs_beta=True, f_s=RS_FS, bound=BOUND_PARAMS, bound_sigma=None):
    """M5.1 + M5.3: the linearized tuning per fit channel and the SR miss per M4 source.

    setups : list of dicts, one per independent tuning fit (today: per lepton channel), with keys
      'channel' (label), 'tune' (bbbar_fit.Objective of the tuning regions), 'sr' (bbbar_fit.Objective
      whose terms are the SR fit histograms; its parts are the comb + hadB candidates, its fixed histograms
      the other components; only nu and the derivatives are used, never a fit), 'sr_mask' (optional
      {term: bool array}, default bins with nu > 0).
    Returns a dict with, per setup: F (Fisher), C (= F^-1, the parameter block), Delta (refit per source),
    B (truth shift of the parameters per source: the r_s - LHCb term), and per SR term and component the
    nominal histogram, D (truth - prediction per source, bins x sources) and Jp (d nu / d theta).
    bound (nu-np, user 2026-12-17): parameters of theta0 held out of the fit (nu_nonres, at its bound 1): each gets
    'bound' (see bound_block) and, per SR term and component, Jb (d nu / d bound parameter), so that its real
    uncertainty enters as one parameter NP; bound_sigma {name: sigma} replaces the linear sigma (e.g. from toys).
    """
    beta = rs_beta(model, f_s=f_s)[0] if use_rs_beta else np.zeros(len(model.names))
    res = dict(setups=[])
    import warnings
    for st in setups:
        tune, sr = st['tune'], st['sr']
        p0 = tune.theta0
        nus, Jt, Jr = tune.nu(p0), tune.jac_theta(p0), tune.jac_rows(p0)
        K = tune.fisher_parts(p0, Jt, nus)
        F = K + tune.prior_half_hessian(p0)
        G = np.zeros((len(tune.fitted), len(model.names)))
        for t in tune.terms:
            m = tune.mask[t.name]
            v = tune.variance(t, nus[t.name], p0)[m][:, None]        # nu + MC statistics + shape terms
            Jth = tune._shape_jac(t, nus[t.name], Jt[t.name])[m]
            Jz = tune._shape_jac(t, nus[t.name], Jr[t.name] @ model.A)[m]
            G += t.alpha * Jth.T @ (Jz / v)
        B = np.zeros_like(G)
        if 'r_s' in tune.fitted:
            B[tune.fitted.index('r_s')] = beta
        elif np.any(beta):
            warnings.warn('r_s is not fitted: the r_s - LHCb correlation (M5.3) is left out')
        Delta = np.linalg.solve(F, G + K @ B)
        C = np.linalg.inv(F)
        out = dict(channel=st['channel'], fitted=list(tune.fitted), theta0=dict(p0), F=F, C=C, Delta=Delta, B=B,
                   terms={})
        extra = [n for n in (bound or ()) if n in p0 and n not in tune.fitted]
        if extra:
            out['bound'] = bound_block(tune, p0, nus, extra, bound_sigma)
        if list(sr.fitted) != list(tune.fitted):
            raise ValueError('the SR objective must list the same fitted parameters as the tuning')
        for t in sr.terms:
            mask = st.get('sr_mask', {}).get(t.name)
            for comp in sorted({p.component for p in sr.parts.get(t.name, ())}):
                sub = Objective_view(sr, t, comp)
                nu_c = sub.nu_term(t, p0)
                Jp = sub.jac_theta(p0)[t.name]
                Jz = sub.jac_rows(p0)[t.name] @ model.A
                D = Jz - Jp @ (Delta - B)                      # truth - prediction, per source sigma
                out['terms'][(t.name, comp)] = dict(nominal=nu_c, D=D, Jp=Jp)
                if extra:
                    out['terms'][(t.name, comp)]['Jb'] = sub.jac_theta(p0, names=extra)[t.name]
            tot = sr.nu_term(t, p0)
            out.setdefault('stat', {})[t.name] = tot
            out.setdefault('mask', {})[t.name] = (tot > 0) if mask is None else (np.asarray(mask) & (tot > 0))
        res['setups'].append(out)
    res['beta'] = beta
    return res


def bound_block(tune, p0, nus, names, sigma=None, step=1e-3):
    """nu-np (user 2026-12-17): the real uncertainty of parameters held at a hard prior bound in M5 (nu_nonres at
    1). The Fisher of the tuning over fitted + names (data part as in propagate; the prior's curvature from the
    inside of the bound, as the toys take it, nu-bound), C_full its inverse. The held parameter's linear sigma is
    sqrt(C_full[n, n]); moving it by its sigma towards the inside of its bound refits the others by
    C_full[:, n] / C_full[n, n] x shift. That vector is the parameter NP: with the fit's own parameter block (C,
    the parameters conditional on n held) it gives C_full = C + v v^T, the marginal covariance. sigma {name: s}
    replaces the linear sigma (direction kept). The V1 toys of 2026-12-17 (toys-1217) gave a spread of 0.90 for
    nu_nonres where the at-limit HESSE error was 0.153.
    Returns dict(names, full (parameter order), F_full, C_full, sigma_linear, sigma, side (-1: held at an upper
    bound, the shift goes down; +1 up; 0 inside: down by convention), dtheta {name: {parameter: shift}})."""
    if len(names) != 1:
        raise ValueError(f'one held parameter supported (the decomposition C + v v^T), not {names}')
    sigma = dict(sigma or {})
    full = list(tune.fitted) + list(names)
    saved = tune.fitted
    try:
        tune.fitted = full
        Jf = tune.jac_theta(p0)
        Ff = tune.fisher_parts(p0, Jf, nus) + tune.prior_half_hessian(p0, inside=True)
    finally:
        tune.fitted = saved
    if not np.isfinite(Ff).all():
        raise ValueError(f'the Fisher over {names} is not finite (prior curvature at the bound?)')
    Cf = np.linalg.inv(Ff)
    out = dict(names=list(names), full=full, F_full=Ff, C_full=Cf, sigma_linear={}, sigma={}, side={}, dtheta={})
    for n in names:
        i = full.index(n)
        if not Cf[i, i] > 0:
            raise ValueError(f'the linear variance of {n} is not positive ({Cf[i, i]})')
        s_lin = float(np.sqrt(Cf[i, i]))
        s = float(sigma.get(n, s_lin))
        side = tune._bound_side(p0, n, step)
        sign = 1.0 if side == 1 else -1.0
        v = Cf[:, i] / Cf[i, i] * sign * s
        out['sigma_linear'][n], out['sigma'][n], out['side'][n] = s_lin, s, int(side or 0)
        out['dtheta'][n] = {m: float(x) for m, x in zip(full, v)}
    return out


class Objective_view:
    """The Parts of one component of one term of an Objective (nu_term is that component alone)."""

    def __init__(self, obj, term, component):
        self.o, self.t = obj, term
        self.parts = {term.name: [p for p in obj.parts.get(term.name, ()) if p.component == component]}

    def nu_term(self, t, p):
        h = np.zeros(t.n_bins)
        for part in self.parts[t.name]:
            np.add.at(h, part.bins, self.o.group_scale(part.group, p) * part.base * self.o.event_weights(part, p))
        return h

    def jac_theta(self, p, step=None, names=None):
        import bbbar_fit as bf
        step = bf.FD_STEP if step is None else step
        names = list(self.o.fitted) if names is None else list(names)
        J = np.zeros((self.t.n_bins, len(names)))
        for j, n in enumerate(names):
            up, dn = dict(p), dict(p)
            up[n] = up.get(n, 0.0) + step
            dn[n] = dn.get(n, 0.0) - step
            J[:, j] = (self.nu_term(self.t, up) - self.nu_term(self.t, dn)) / (2 * step)
        return {self.t.name: J}

    def jac_rows(self, p):
        import bbbar_fit as bf
        return {self.t.name: bf.jac_rows_term(self.parts[self.t.name], self.o.W, self.t, p,
                                              len(self.o.W.model.table), self.o.group_scale)}


def eigen_nps(prop, model, keep=KEEP_FRACTION, max_nps=MAX_NPS):
    """M5.4: the c block over every SR term of every setup, in units of the expected statistical
    uncertainty of each bin (M1), named sources kept out (S1), SVD of the rest, NPs kept up to `keep` of
    the variance and at most `max_nps` (K1); the remainder's yield per SR term as one normsys each (R1);
    one decomposition over all channels (P1). Also the parameter block per setup (eigenvectors of C)."""
    names = model.names
    named = named_sources(names)
    idx_named = [names.index(n) for n in named]
    rest = np.array([i for i in range(len(names)) if i not in set(idx_named)])
    blocks, keys = [], []
    for si, st in enumerate(prop['setups']):
        for (tname, comp), d in st['terms'].items():
            m = st['mask'][tname]
            w = 1.0 / np.sqrt(st['stat'][tname][m])
            blocks.append(d['D'][m] * w[:, None])
            keys.append((si, tname, comp))
    Mw = np.vstack(blocks)                                     # whitened bins x sources
    U, S, Vt = np.linalg.svd(Mw[:, rest], full_matrices=False)
    var = S ** 2
    frac = np.cumsum(var) / var.sum() if var.sum() > 0 else np.ones_like(var)
    k = int(min(max_nps, np.searchsorted(frac, keep) + 1, len(S)))
    c_nps = []
    for j in range(k):
        u = np.zeros(len(names))
        u[rest] = Vt[j]
        c_nps.append(dict(name=f'bbbar_c_eig_{j}', u=u, variance=float(var[j]), fraction=float(var[j] / var.sum())))
    named_nps = []
    for i, n in zip(idx_named, named):
        u = np.zeros(len(names))
        u[i] = 1.0
        named_nps.append(dict(name=f'bbbar_c_src_{_safe(n)}', source=n, u=u,
                              variance=float((Mw[:, i] ** 2).sum())))
    # remainder (R1): yield part per SR term, relative to the nominal comb + hadB yield of the term
    P = np.eye(len(rest)) - Vt[:k].T @ Vt[:k]
    remainder = {}
    for si, st in enumerate(prop['setups']):
        for tname in st['stat']:
            m = st['mask'][tname]
            y = np.zeros(len(rest))
            nom = 0.0
            for (tn, comp), d in st['terms'].items():
                if tn == tname:
                    y += d['D'][m][:, rest].sum(axis=0)
                    nom += d['nominal'][m].sum()
            r = P @ y
            remainder[f'{st["channel"]}:{tname}'] = dict(sigma_rel=float(np.sqrt(r @ r) / nom) if nom > 0 else 0.0,
                                                         nominal=float(nom))
    par_nps = []
    for st in prop['setups']:
        lam, Q = np.linalg.eigh(st['C'])
        order = np.argsort(lam)[::-1]
        k_ch = 0
        for j in order:
            if lam[j] <= 1e-12 * lam.max():
                continue
            k_ch += 1
            par_nps.append(dict(name=f'bbbar_par_eig_{st["channel"]}_{k_ch - 1}', channel=st['channel'],
                                dtheta=dict(zip(st['fitted'], (Q[:, j] * np.sqrt(lam[j])).tolist())),
                                variance=float(lam[j])))
        b = st.get('bound')
        for n in (b['names'] if b else ()):
            par_nps.append(dict(name=f'bbbar_par_{_safe(n)}_{st["channel"]}', channel=st['channel'],
                                dtheta=dict(b['dtheta'][n]), variance=float(b['sigma'][n] ** 2), held=n,
                                sigma=float(b['sigma'][n]), sigma_linear=float(b['sigma_linear'][n]),
                                side=int(b['side'][n]),
                                note='one-sided in truth (towards the inside of the bound); the template is '
                                     'linear and symmetric like every NP'))
    return dict(c_nps=c_nps, named_nps=named_nps, par_nps=par_nps, remainder=remainder,
                kept_fraction=float(frac[k - 1]) if len(frac) else 1.0, total_variance_rest=float(var.sum()),
                n_bins=int(Mw.shape[0]))


def _safe(name):
    return re.sub(r'[^A-Za-z0-9]+', '_', name).strip('_')


def np_yields(prop, nps):
    """Yield change (absolute and relative) per NP, setup, SR term and component (the yield table of M5.2)."""
    rows = []
    allc = nps['named_nps'] + nps['c_nps']
    for st in prop['setups']:
        for (tname, comp), d in st['terms'].items():
            m = st['mask'][tname]
            nom = float(d['nominal'][m].sum())
            for npd in allc:
                dy = float(d['D'][m].sum(axis=0) @ npd['u'])
                rows.append(dict(np=npd['name'], channel=st['channel'], term=tname, component=comp,
                                 nominal=nom, delta=dy, rel=dy / nom if nom else np.nan))
            for npd in nps['par_nps']:
                if npd['channel'] != st['channel']:
                    continue
                dy = float(par_delta(d, st, npd)[m].sum())
                rows.append(dict(np=npd['name'], channel=st['channel'], term=tname, component=comp,
                                 nominal=nom, delta=dy, rel=dy / nom if nom else np.nan))
    return pd.DataFrame(rows)


def par_delta(d, st, npd):
    """Bins change of one SR term-component entry `d` of propagate for a parameter NP: Jp over the fitted
    parameters, plus Jb over the held ones (nu-np) when the NP moves them."""
    v = np.array([npd['dtheta'].get(n, 0.0) for n in st['fitted']])
    out = d['Jp'] @ v
    held = st.get('bound', {}).get('names', []) if st.get('bound') else []
    for k, n in enumerate(held):
        if npd['dtheta'].get(n, 0.0):
            out = out + d['Jb'][:, k] * npd['dtheta'][n]
    unknown = set(npd['dtheta']) - set(st['fitted']) - set(held)
    if unknown:
        raise ValueError(f'parameter NP {npd["name"]} moves parameters without a Jacobian: {sorted(unknown)}')
    return out


def fingerprint(model):
    """Short hash of the source model (names and A), stored with the outputs; `event_factors` checks it."""
    import hashlib
    h = hashlib.sha256()
    h.update('|'.join(model.names).encode())
    h.update(np.round(model.A, 12).tobytes())
    return h.hexdigest()[:16]


def sr_gradients(st):
    """{SR term: (nominal comb + hadB yield, {parameter: d yield / d parameter})} of one propagate setup, over the
    masked bins, the held parameters (nu-np) included: the V1 rule for parameters at a limit (v1-limit-rule,
    2026-12-17) compares the toys' SR yield shifts with the propagated uncertainty."""
    held = st['bound']['names'] if st.get('bound') else []
    out = {}
    for tname in st['stat']:
        m = st['mask'][tname]
        g = np.zeros(len(st['fitted']))
        gh = np.zeros(len(held))
        nom = 0.0
        for (tn, _), d in st['terms'].items():
            if tn == tname:
                g += d['Jp'][m].sum(axis=0)
                if held:
                    gh += d['Jb'][m].sum(axis=0)
                nom += float(d['nominal'][m].sum())
        out[tname] = (nom, {**dict(zip(st['fitted'], g.tolist())), **dict(zip(held, gh.tolist()))})
    return out


def write_np_outputs(prop, nps, model, path_json, path_csv, config=None, date=None):
    """M5.5 O1: the JSON (linearization, eigen-NPs, named NPs, remainder, parameter block) and the yield CSV.
    Source-space vectors are stored by source name (entries above 1e-9 only)."""
    def sparse(u):
        return {model.names[i]: float(u[i]) for i in np.flatnonzero(np.abs(u) > 1e-9)}
    doc = dict(meta=dict(written_by='scripts/tools/bbbar_toys.py (write_np_outputs)', date=date,
                         decisions='docs/details/BBBAR_FIT.md, section 9; record: docs/details/DECISIONS_LOG.md, M5.1-M5.5 (2026-12-02)',
                         source_model=fingerprint(model), n_sources=len(model.names), config=config or {},
                         convention='each NP is the truth minus the prediction of the SR comb + hadB '
                                    'templates for its source direction u at +1 sigma (linear, symmetric)'),
               setups=[dict(channel=st['channel'], fitted=st['fitted'], theta0=st['theta0'],
                            fisher=st['F'].tolist(), covariance=st['C'].tolist(),
                            sigma=dict(zip(st['fitted'], np.sqrt(np.diag(st['C'])).tolist())),
                            delta={n: sparse(row) for n, row in zip(st['fitted'], st['Delta'])},
                            truth_shift={n: sparse(row) for n, row in zip(st['fitted'], st['B']) if np.any(row)},
                            **({'held': dict(names=st['bound']['names'], parameters=st['bound']['full'],
                                             sigma_linear=st['bound']['sigma_linear'], sigma=st['bound']['sigma'],
                                             side=st['bound']['side'], dtheta=st['bound']['dtheta'],
                                             covariance_full=st['bound']['C_full'].tolist(),
                                             decision='nu-np (DECISIONS_LOG, 2026-12-17)')}
                               if st.get('bound') else {}),
                            sr_yield={t: dict(nominal=nom, gradient=g) for t, (nom, g) in sr_gradients(st).items()})
                       for st in prop['setups']],
               c_nps=[dict(name=d['name'], variance=d['variance'], fraction=d['fraction'], u=sparse(d['u']))
                      for d in nps['c_nps']],
               named_nps=[dict(name=d['name'], source=d['source'], variance=d['variance']) for d in nps['named_nps']],
               par_nps=nps['par_nps'], remainder=nps['remainder'], kept_fraction=nps['kept_fraction'],
               total_variance_rest=nps['total_variance_rest'], n_bins=nps['n_bins'],
               rs_beta=dict(f_s=RS_FS, M_s=rs_beta(model)[1],
                            sigma_rs={str(fs): float(np.sqrt((rs_beta(model, f_s=fs)[0] ** 2).sum()))
                                      for fs in (0.0, RS_FS, 0.4)}))
    os.makedirs(os.path.dirname(path_json) or '.', exist_ok=True)
    with open(path_json, 'w') as f:
        json.dump(doc, f, indent=1)
    np_yields(prop, nps).to_csv(path_csv, index=False, float_format='%.6g')
    return doc


def load_np_outputs(path_json, model):
    """Read the JSON of `write_np_outputs`; the source-space vectors back as arrays over model.names."""
    doc = json.load(open(path_json))
    if doc['meta']['source_model'] != fingerprint(model):
        raise ValueError(f'{path_json} was made with another source model (rerun pdg_match.py / the driver)')
    col = {n: i for i, n in enumerate(model.names)}

    def dense(d):
        u = np.zeros(len(model.names))
        for n, v in d.items():
            u[col[n]] = v
        return u
    for d in doc['c_nps']:
        d['u'] = dense(d['u'])
    for d in doc['named_nps']:
        u = np.zeros(len(model.names))
        u[col[d['source']]] = 1.0
        d['u'] = u
    for st in doc['setups']:
        st['Delta'] = np.array([dense(st['delta'][n]) for n in st['fitted']])
        st['B'] = np.array([dense(st['truth_shift'].get(n, {})) for n in st['fitted']])
    return doc


def event_factors(df, component, channel, doc, model, weights, step=1e-3):
    """M5.2: per candidate of `component` ('bkg_combinatorial' or 'bkg_hadronicB_secondaryL') of the tuning
    setup `channel` (its label: 'e+mu' for the joint fit of M6.3, 'e' or 'mu' with separate fits), the change of its model weight for every NP at +1 sigma: columns dw_<np>. The SR code fills the
    up / down templates with base weight x (w +- dw), w = ModelWeights.event_weight at the start values.
    doc : `load_np_outputs`. Rows of other channels get 0 for the parameter NPs of that channel. An NP with a key 'u_direct'
    uses it for the change of the candidate's own decays and 'u' for the refit of the tuned parameters only (b10-comb-signal:
    bbbar_templates.without_rate_sources)."""
    import bbbar_fit as bf
    sides = bf.COMPONENT_SIDES[component]
    st = next((s for s in doc['setups'] if s['channel'] == channel), None)
    if st is None:
        raise ValueError(f'no setup {channel!r} in the NP document: the setups are '
                         f'{[s["channel"] for s in doc["setups"]]} (the joint e + mu fit is one setup, "e+mu", '
                         f'for the candidates of both channels)')
    p0 = st['theta0']
    prep = weights.prepare(df, sides)                          # arrays once (S1, 2026-12-08)
    sw, d1 = weights.side_weights_prepared(prep, p0, use_c=True)
    sw1, _ = weights.side_weights_prepared(prep, p0, use_c=False)
    dwdc = {}                                                  # per side: d w / d c of its row
    for s_ in sides:
        other = d1.copy()
        for s2 in sides:
            if s2 != s_:
                other = other * sw[s2]
        dwdc[s_] = other * sw1[s_]
    held = sorted({n for npd in doc['par_nps'] if npd['channel'] == channel for n in npd['dtheta']}
                  - set(st['fitted']))
    names = list(st['fitted']) + held                          # + nu_nonres for its NP (nu-np, 2026-12-17)
    dwdt = np.zeros((len(df), len(names)))
    for j, n in enumerate(names):
        up, dn = dict(p0), dict(p0)
        up[n] += step
        dn[n] -= step
        dwdt[:, j] = (weights.event_weight_prepared(prep, up) - weights.event_weight_prepared(prep, dn)) / (2 * step)
    rows = {s_: df[f'{s_}_m_row'].to_numpy(dtype=np.int64) for s_ in sides}
    out = {}
    for npd in doc['named_nps'] + doc['c_nps']:
        dc = model.A @ npd.get('u_direct', npd['u'])           # change of every row's c
        direct = np.zeros(len(df))
        for s_ in sides:
            ok = rows[s_] >= 0
            direct[ok] += dwdc[s_][ok] * dc[rows[s_][ok]]
        refit = dwdt[:, :len(st['fitted'])] @ ((st['Delta'] - st['B']) @ npd['u'])
        out[f'dw_{npd["name"]}'] = direct - refit
    for npd in doc['par_nps']:
        v = np.array([npd['dtheta'].get(n, 0.0) for n in names]) if npd['channel'] == channel else np.zeros(len(names))
        out[f'dw_{npd["name"]}'] = dwdt @ v
    return pd.DataFrame(out, index=df.index)


def _shift_parts(parts, model, z):
    """Copies of Parts with every c moved by the source vector z (the truth of the M5 question)."""
    import bbbar_fit as bf
    dc = model.A @ z
    out, new = [], {}
    for p in parts:
        if p.twin is not None and id(p.twin) in new:   # a tilt twin follows its shifted base Part (wcsb-tilt)
            nb = new[id(p.twin)]
            out.append(bf.Part(p.component, nb.df, p.base, p.bins, p.sides, p.group, twin=nb))
            continue
        df = p.df.copy()
        for s_ in p.sides:
            r = df[f'{s_}_m_row'].to_numpy()
            ok = r >= 0
            c = df[f'{s_}_m_c'].to_numpy(dtype=float).copy()
            c[ok] = c[ok] + dc[r[ok]]
            df[f'{s_}_m_c'] = c
        out.append(bf.Part(p.component, df, p.base, p.bins, p.sides, p.group))
        new[id(p)] = out[-1]
    return out


def validate_refits(prop, setups, model, n_sources=3, setup_index=0, sources=None):
    """M5.1 validation: for the sources with the largest refit (or the named `sources`), a full nonlinear
    refit of the tuning on data made with the shifted c and the truth parameters theta0 + B z (the r_s - LHCb
    term), against the linear Delta z and the linear SR miss. Returns a DataFrame."""
    import bbbar_fit as bf
    st, su = prop['setups'][setup_index], setups[setup_index]
    tune, sr = su['tune'], su['sr']
    rows = []
    ks = ([model.names.index(s) for s in sources] if sources else
          np.argsort(-np.abs(st['Delta']).sum(axis=0))[:n_sources])
    # the prior is recentred at theta0 for the refits (5b-relin-run, 2026-12-13): gradient zero at theta0, Hessian
    # unchanged, so the Asimov refit returns theta0 and the check tests the linearization at theta0 alone; the
    # reference refit at z = 0 then only measures the fit's convergence (ref_max_shift ~ 0)
    tune.recentre_prior()
    try:
        return _validate_refits(prop, st, tune, sr, model, ks, bf)
    finally:
        tune.recentre_prior(False)


def validate_bound(prop, setups, setup_index=0):
    """nu-np check (2026-12-17): a full nonlinear refit of the tuning on its Asimov data at theta0 (prior recentred
    there, as validate_refits) with the held parameter moved by its NP shift, against the linear NP: the refitted
    parameters and the SR comb + hadB change (shift shortened by `fraction` where the full one leaves the prior's
    support). Returns a DataFrame (empty without held parameters)."""
    st, su = prop['setups'][setup_index], setups[setup_index]
    b = st.get('bound')
    if not b:
        return pd.DataFrame()
    tune, sr = su['tune'], su['sr']
    theta0 = dict(tune.theta0)
    rows = []
    tune.recentre_prior()
    try:
        data = tune.nu(theta0)
        ref = tune.fit(data)
        for k, n in enumerate(b['names']):
            # the NP shift, shortened until the prior is finite (e.g. a linear sigma >= 1 for nu_nonres would cross
            # its other bound 0): the check is of the linearity, at the shift actually used
            frac = 1.0
            while not np.isfinite(tune.prior(dict(theta0, **{n: theta0[n] + frac * b['dtheta'][n][n]}))):
                frac *= 0.5
                if frac < 1e-3:
                    raise ValueError(f'no finite prior along the NP of {n}')
            v = {q: frac * x for q, x in b['dtheta'][n].items()}
            tune.theta0 = dict(theta0, **{n: theta0[n] + v[n]})   # held there by fit (params from theta0)
            try:
                fit = tune.fit(data)
            finally:
                tune.theta0 = dict(theta0)
            lin = np.array([v[m] for m in tune.fitted])
            full = np.array([fit[m] - ref[m] for m in tune.fitted])
            err = np.sqrt(np.diag(st['C']))
            pt = dict(fit)
            pt[n] = theta0[n] + v[n]
            dev, d_full, d_lin = [], 0.0, 0.0
            for t in sr.terms:
                m = st['mask'][t.name]
                full_sr = (sr.nu_term(t, pt) - sr.nu_term(t, dict(theta0, **{q: ref[q] for q in tune.fitted})))[m]
                lin_sr = sum(par_delta(d, st, dict(name=n, dtheta=v)) for (tn, _), d in st['terms'].items()
                             if tn == t.name)[m]
                d_full += float(full_sr.sum())
                d_lin += float(lin_sr.sum())
                dev.append(np.abs(full_sr - lin_sr).sum() / max(np.abs(lin_sr).sum(), 1e-12))
            i = int(np.argmax(np.abs(full - lin) / err))
            rows.append(dict(held=n, shift=float(v[n]), fraction=frac, sigma_linear=float(b['sigma_linear'][n]),
                             max_dtheta_lin_over_sigma=float(np.max(np.abs(lin) / err)),
                             max_dtheta_diff_over_sigma=float(np.abs(full - lin)[i] / err[i]), at=tune.fitted[i],
                             sr_yield_full=d_full, sr_yield_lin=d_lin, sr_bins_rel_diff=float(max(dev))))
    finally:
        tune.recentre_prior(False)
    return pd.DataFrame(rows)


def _validate_refits(prop, st, tune, sr, model, ks, bf):
    rows = []
    ref = tune.fit(tune.nu(dict(tune.theta0)))
    ref_th = {n: ref[n] for n in tune.fitted}
    ref_p = dict(tune.theta0, **ref_th)
    sr_ref = {t.name: sr.nu_term(t, tune.theta0) - sr.nu_term(t, ref_p) for t in sr.terms}
    for k in ks:
        z = np.zeros(len(model.names))
        z[k] = 1.0
        truth = dict(tune.theta0)
        for n, b in zip(tune.fitted, st['B'] @ z):
            truth[n] += b
        shifted = bf.Objective(tune.terms, {t.name: _shift_parts(tune.parts.get(t.name, ()), model, z) for t in tune.terms},
                               tune.fixed, tune.W, fitted=tune.fitted, theta0=tune.theta0, norms=tune.norms,
                               fixed_w2=tune.fixed_w2, mc_stat=tune.mc_stat, no_prior=tune.no_prior)
        shifted.mask = tune.mask
        data = shifted.nu(truth)
        fit = tune.fit(data)
        lin = st['Delta'] @ z
        full = np.array([fit[n] - ref_th[n] for n in tune.fitted])
        sr_true = bf.Objective(sr.terms, {t.name: _shift_parts(sr.parts.get(t.name, ()), model, z) for t in sr.terms},
                               sr.fixed, sr.W, fitted=sr.fitted, theta0=sr.theta0, norms=sr.norms)
        dev = []
        for t in sr.terms:
            m = st['mask'][t.name]
            miss = (sr_true.nu_term(t, truth) - sr.nu_term(t, fit) - sr_ref[t.name])[m]
            D = sum(d['D'] for (tn, _), d in st['terms'].items() if tn == t.name)[m] @ z
            dev.append(np.abs(miss - D).sum() / max(np.abs(D).sum(), 1e-12))
        rows.append(dict(source=model.names[k], beta=float(prop['beta'][k]), max_dtheta_lin=float(np.abs(lin).max()),
                         ref_max_shift=float(max(abs(ref_th[n] - tune.theta0[n]) for n in tune.fitted)),
                         max_dtheta_diff=float(np.abs(full - lin).max()), sr_miss_rel_diff=float(max(dev))))
    return pd.DataFrame(rows)
