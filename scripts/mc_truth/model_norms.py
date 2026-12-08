"""Generator-level constants of the BBbar model weights (B1 model code, point M2).

From the generator truth of MC16rd B decays (Samples/mc_truth/truth_{mixed,charged}.root, 12 daughter
slots) this writes Samples/dec/bbbar_model_norms.json with, per |B| (511, 521):
  - R = N_same / N_other of the eps rule (piece 4, 4.3), counted with the M1 classes of the code on the
    first 7 truth slots (what the ntuples store), so that w_same = 1 - eps, w_other = 1 + eps R keeps the
    PYTHIA single-charm rate exactly (M2-a);
  - the n_body distribution (stored daughters without trailing PHOTOS photons, 7-slot lower bound as in
    the ntuples) of every PYTHIA cell (n1_py_same, n1_py_other, n1_py_rest, n2_py, n2_ds_py, charmless_py),
    from which the slope weight exp(a n) / <exp(a n)>_cell is normalized per cell (M2-f);
  - the class rates (fractions of B decays) for checks;
  - per D-side PYTHIA cell the generated CMS momentum spectrum of the D+ (and D-) of those decays
    (`pd_counts` on `pd_edges`, charm_Dplus.pCMS joined to its ancestor B by event and genParticleID),
    from which the p*_D weight (1 - A exp(-p/p0)) / <...>_cell is normalized per cell (B4-pD-norm,
    2026-12-08); `n_two_dplus`: decays of the cell with two or more D+-, where the weight follows the
    reconstructed D+ while the normalization counts both.
PYTHIA decays whose 7 stored slots hold no charm while the full list has some are counted in n1_py_rest
(the D-side rule of M2-a, `bbbar_model.apply_d_side_rule`).

Run from the repository root: python3 scripts/mc_truth/model_norms.py   (needs uproot; a few minutes).
The analysis code reads only the JSON file (no uproot needed).
"""
import datetime
import json
import os
import sys

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'tools'))
import bbbar_model as bm          # noqa: E402
import decay_table as dt          # noqa: E402

OUT = os.path.join(ROOT, 'Samples', 'dec', 'bbbar_model_norms.json')
TRUTH = {511: ('truth_mixed.root', 'B0'), 521: ('truth_charged.root', 'Bplus')}
CELLS = ('n1_py_same', 'n1_py_other', 'n1_py_rest', 'n2_py', 'n2_ds_py', 'charmless_py')


PD_CELLS = ('n1_py_same', 'n1_py_other', 'n1_py_rest', 'n2_py', 'n2_ds_py')     # D-side PYTHIA cells
PD_EDGES = np.round(np.arange(0.0, 3.0001, 0.01), 6)                            # GeV, generated D+ p in the CMS
EVT = ('__experiment__', '__run__', '__event__')


def read_truth(b_abs, with_keys=False):
    import uproot
    fname, tree = TRUTH[b_abs]
    t = uproot.open(os.path.join(ROOT, 'Samples', 'mc_truth', fname))[tree]
    cols = [f'd{i}_PDG' for i in range(12)]
    a = t.arrays(['PDG'] + cols + (list(EVT) + ['genParticleID'] if with_keys else []), library='np')
    d = np.stack([a[c] for c in cols], axis=1).astype(np.int64)
    pdg = a['PDG'].astype(np.int64)
    if not (np.abs(pdg) == b_abs).all():
        raise ValueError(f'{fname}:{tree} holds other mothers than |B| = {b_abs}')
    if not with_keys:
        return d
    keys = np.stack([a[c].astype(np.int64) for c in EVT + ('genParticleID',)], axis=1)
    return d, keys


def read_dplus(b_abs):
    """(event keys + ancestorBIndex, pCMS) of the generated D+- of the file of |B|; None if the file has no pCMS
    (written before 2026-12-08)."""
    import uproot
    fname, _ = TRUTH[b_abs]
    t = uproot.open(os.path.join(ROOT, 'Samples', 'mc_truth', fname))['charm_Dplus']
    if 'pCMS' not in t.keys():
        return None
    a = t.arrays(list(EVT) + ['ancestorBIndex', 'pCMS'], library='np')
    keys = np.stack([a[c].astype(np.int64) for c in EVT + ('ancestorBIndex',)], axis=1)
    return keys, a['pCMS'].astype(float)


def pd_spectra(cls_, bkeys, dkeys, pcms, edges=PD_EDGES):
    """Per D-side PYTHIA cell: counts of D+- in bins of generated CMS momentum (each D+- once, joined to its
    ancestor B decay by event and genParticleID); decays with >= 2 D+-; D+- with a B ancestor not found among
    the B decays (e.g. a B before mixing)."""
    import pandas as pd
    b = pd.DataFrame(bkeys, columns=list(EVT) + ['gid'])
    b['cell'] = cls_
    b['row'] = np.arange(len(b))
    d = pd.DataFrame(dkeys, columns=list(EVT) + ['gid'])
    d['p'] = pcms
    d = d[d['gid'] >= 0]
    m = d.merge(b, on=list(EVT) + ['gid'], how='left')
    unmatched = int(m['row'].isna().sum())
    m = m[m['row'].notna()]
    mult = m.groupby('row').size()
    counts, two = {}, {}
    for c in PD_CELLS:
        mc = m[m['cell'] == c]
        x = np.clip(mc['p'].to_numpy(dtype=float), edges[0], np.nextafter(edges[-1], -np.inf))
        counts[c] = np.histogram(x, edges)[0].astype(int).tolist()
        rows = mc['row'].unique()
        two[c] = int((mult.reindex(rows).fillna(0) >= 2).sum())
    return counts, two, unmatched


def compute(model=None):
    model = model or bm.ModelTable()
    pdl = model.modes.pdl
    out = {'created': datetime.date.today().isoformat(),
           'source': 'Samples/mc_truth/truth_{mixed,charged}.root (MC16rd generic, generator truth); '
                     'scripts/mc_truth/model_norms.py',
           'n_body_max': dt.N_SLOTS, 'per_b': {}}
    for b_abs in (511, 521):
        d12, bkeys = read_truth(b_abs, with_keys=True)
        d7 = d12[:, :dt.N_SLOTS].copy()
        res = bm.classify_lists(d7, b_abs, model)
        cls_ = res['m_class'].to_numpy().astype(object)
        # D-side rule at generator level: a PYTHIA decay with charm only beyond slot 7 is N1 'rest'
        full_charm = (dt.is_open_charm(d12, pdl.inclusive) & (d12 != dt.EMPTY)).any(axis=1)
        fix = (cls_ == 'charmless_py') & (res['list_state'].to_numpy() > 0) & full_charm
        cls_[fix] = 'n1_py_rest'
        n_body = res['n_body'].to_numpy().astype(int)
        n = len(cls_)
        per = {'n_decays': int(n), 'n_d_side_rule': int(fix.sum())}
        same, other = int((cls_ == 'n1_py_same').sum()), int((cls_ == 'n1_py_other').sum())
        per['R'] = same / other
        per['n_body_counts'] = {c: np.bincount(n_body[cls_ == c], minlength=dt.N_SLOTS + 1).tolist()
                                for c in CELLS}
        u, k = np.unique(cls_, return_counts=True)
        per['class_rates'] = {str(a): int(b) / n for a, b in zip(u, k)}
        dp = read_dplus(b_abs)
        if dp is not None:
            counts, two, unmatched = pd_spectra(cls_, bkeys, *dp)
            per['pd_counts'] = counts
            per['n_two_dplus'] = two
            per['n_dplus_unmatched'] = unmatched
            out['pd_edges'] = PD_EDGES.tolist()
        out['per_b'][str(b_abs)] = per
    return out


def main():
    out = compute()
    with open(OUT, 'w') as f:
        json.dump(out, f, indent=1)
    for b, per in out['per_b'].items():
        print(f'|B| = {b}: {per["n_decays"]} decays, R = {per["R"]:.4f}, D-side rule {per["n_d_side_rule"]}')
    print(f'wrote {OUT}')


if __name__ == '__main__':
    main()
