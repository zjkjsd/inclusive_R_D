#!/usr/bin/env python3
"""Summary of local test files of 3_Reconstruction_2611.py (NEXT_REPROCESSING.md, section 5). Prints counts and means only,
and nothing about MissM2 or the signal region.

    python3 check_local_test.py test_mc.root test_data.root > check_local_test.txt
    python3 check_local_test.py --compare old.root new.root        # same input file, other photon cuts of the rest of event
"""
import sys

import numpy as np
import uproot

TREES = ['B0_e', 'B0_mu', 'B0_wc_e', 'B0_wc_mu']
EVENT = ['__experiment__', '__run__', '__event__', '__production__']


def read(tree):
    """All numeric branches."""
    return {b.name: np.asarray(b.array(library='np'), dtype=float) for b in tree.branches if 'string' not in b.typename.lower()}


def ids(a):
    return np.array([a[n] for n in EVENT if n in a], dtype=np.int64).T


def show(a, name):
    if name not in a:
        return print(f'    {name:32s} MISSING')
    x = a[name]
    ok = x[np.isfinite(x)]
    text = f'mean {ok.mean():10.4f}  min {ok.min():10.4f}  max {ok.max():10.4f}' if len(ok) else 'no value'
    print(f'    {name:32s} {text}  NaN {np.isnan(x).mean():6.1%}')


def candidates(name, a, mc):
    print(f'\n  {name}: {len(a["__event__"])} candidates in {len(np.unique(ids(a), axis=0))} events, {len(a)} numeric branches')
    lepton = 'ell' if name.endswith('mu') else 'ell_BFbrems'
    names = ['isMC', 'HLT_hadron', 'L1Trigger', 'HighLevelTrigger', 'nTightLep', 'nECLOutOfTimeCrystals', 'nExtraCDCHits',
             'nExtraCDCHitsPostCleaning', 'timeSinceLastInjectionSignalMicroSeconds', 'injectionInHER', 'D_M', 'ell_p', 'B0_roeEextra_my_mask', 'B0_nROE_Photons_my_mask', 'B0_nROE_Tracks_my_mask',
             'B0_CMS_roeE_my_mask', 'B0_roeMbc_my_mask', 'B0_R2', 'B0_cosTBTO', 'B0_KSFWV3', 'K_central_momScale',
             f'{lepton}_central_momScale', f'{lepton}_central_Ecorrection', f'{lepton}_mdstIndex']
    if mc:
        names += ['B0_nROE_Photons_eff_mask', 'B0_roeEextra_eff_mask', 'B0_KSFWV3_eff_mask', 'nMC_K_L', 'nMC_K_L_gen', 'nKLcl_ROE',
                  'E_KLcl_ROE', 'mcB1_PDG', 'mcB1_nDau', 'B0_mcPDG']
    for n in names:
        show(a, n)
    if mc and {'B0_nROE_Photons_eff_mask', 'B0_nROE_Photons_my_mask'} <= set(a):
        d = a['B0_nROE_Photons_eff_mask'] - a['B0_nROE_Photons_my_mask']
        print(f'    eff_mask has more photons than my_mask: {np.sum(d > 0)} candidates (must be 0), fewer: {np.sum(d < 0)}')
    if 'pi0_gamma1_E' in a:
        for sb in ('', 'SB'):
            cut = a[f'pi0{sb}_gamma1_E'] > 0
            for n in ['InvM'] + [f'gamma{i}_{v}' for i in (1, 2) for v in ('E', 'clusterReg', 'beamBackgroundSuppression', 'fakePhotonSuppression')]:
                show({f'pi0{sb}_{n}': a[f'pi0{sb}_{n}'][cut]}, f'pi0{sb}_{n}')
            print(f'    pi0{sb}: {cut.sum()} candidates with a slow pi0; ΔM saved but no photon, or the reverse: '
                  f'{np.sum(cut != (a[f"DstVeto{sb}_massDiff_0"] > 0))} (must be 0)')
    if {'D_ownDstVeto_massDiff_0', 'DstVeto_D_p'} <= set(a):
        own, event = a['D_ownDstVeto_massDiff_0'], np.where((a['D_M'] > 1.855) & (a['D_M'] < 1.885), a['DstVeto_massDiff_0'], a['DstVetoSB_massDiff_0'])
        D_p = np.where((a['D_M'] > 1.855) & (a['D_M'] < 1.885), a['DstVeto_D_p'], a['DstVetoSB_D_p'])
        same, pair = np.isclose(D_p, a['D_p'], rtol=1e-5), event > 0
        closer = pair & (own > 0) & (abs(own - 0.14065) < abs(event - 0.14065) - 1e-6)
        print(f'    D* veto: {np.sum(pair)} candidates with a pair in the event, in {np.sum(pair & same)} it is the own D; own D without a pair: '
              f'{np.sum(own < 0)}; own pair better than the best one: {closer.sum()} (must be 0); '
              f'own D in the best pair but another value: {np.sum(pair & same & ~np.isclose(own, event, rtol=1e-5))} (must be 0)')
    print('    only NaN:', ' '.join(n for n, x in a.items() if np.isnan(x).all()) or 'none')
    print('    one value only:', ' '.join(f'{n}={x[0]:g}' for n, x in a.items() if np.isfinite(x).all() and (x == x[0]).all()) or 'none')


def kshort(a, trees, mc):
    print(f'\n  KS: {len(a["KS_M"])} candidates in {len(np.unique(ids(a), axis=0))} events')
    for n in ('KS_p', 'KS_distance', 'KS_distanceSig', 'KS_cosPointing', 'KS_chiProb', 'KS_goodBelle', 'KS_pi1_mdstIndex', 'KS_pi1_p', 'KS_pi2_p'):
        show(a, n)
    # tracks of the B candidates of the same event
    used = {}
    for name, t in trees.items():
        lepton = 'ell' if name.endswith('mu') else 'ell_BFbrems'
        for event, *tracks in zip(map(tuple, ids(t)), *(t[f'{x}_mdstIndex'] for x in ('K', 'pi1', 'pi2', lepton))):
            used.setdefault(event, set()).update(tracks)
    shared = np.array([bool({p, q} & used.get(e, set())) for e, p, q in zip(map(tuple, ids(a)), a['KS_pi1_mdstIndex'], a['KS_pi2_mdstIndex'])])
    print(f'    shares a track with a B candidate: {shared.mean():.1%}; in an event without a B candidate: '
          f'{sum(e not in used for e in map(tuple, ids(a)))} (must be 0)')
    edges = np.linspace(0.45, 0.55, 11)
    cuts = {'all': np.ones(len(shared), bool), 'distanceSig > 3': a['KS_distanceSig'] > 3, 'goodBelle': a['KS_goodBelle'] == 1}
    if mc:
        cuts['true K_S'] = a['KS_isSignal'] == 1
        cuts['true, distanceSig > 3'] = cuts['true K_S'] & cuts['distanceSig > 3']
    print('    KS_M in 10 bins from 0.45 to 0.55 GeV (K_S mass 0.498):')
    for n, cut in cuts.items():
        print(f'      {n:22s} {cut.sum():6d}  ', *(f'{x:5d}' for x in np.histogram(a['KS_M'][cut], edges)[0]))


def compare(old, new):
    """Candidates and rest of event of two files made from the same events with other cuts on the ROE photons."""
    print(f'\n===== old: {old}   new: {new}')
    with uproot.open(old) as f, uproot.open(new) as g:
        entries = [h['event_counter/expNum'].values(flow=True).sum() for h in (f, g)]
        print(f'  events processed: {entries[0]:.0f} and {entries[1]:.0f}' + ('' if entries[0] == entries[1] else '   NOT THE SAME EVENTS'))
        for name in TREES:
            a, b = read(f[name]), read(g[name])
            lepton = 'ell' if name.endswith('mu') else 'ell_BFbrems'
            rows = [{key: i for i, key in enumerate(zip(map(tuple, ids(t).tolist()), *(t[f'{x}_mdstIndex'] for x in ('K', 'pi1', 'pi2', lepton))))}
                    for t in (a, b)]
            both = [key for key in rows[0] if key in rows[1]]
            print(f'\n  {name}: {len(a["__event__"])} candidates before, {len(b["__event__"])} after; in both {len(both)}, '
                  f'lost {len(rows[0]) - len(both)}, new {len(rows[1]) - len(both)}')
            i, j = ([r[key] for key in both] for r in rows)
            for v in ('B0_nROE_Photons_my_mask', 'B0_nROE_Photons_eff_mask', 'B0_roeEextra_my_mask', 'B0_roeEextra_eff_mask', 'B0_CMS_roeE_my_mask',
                      'B0_roeMbc_my_mask', 'B0_roeDeltae_my_mask', 'B0_nROE_Tracks_my_mask', 'nKLcl_ROE', 'E_KLcl_ROE'):
                if both and v in a and v in b:
                    x, y = a[v][i], b[v][j]
                    more = f'   more than before: {np.sum(y > x + 1e-4)} (must be 0)' if 'Photons' in v or 'KLcl' in v else ''
                    print(f'    {v:28s} mean {np.nanmean(x):8.4f} -> {np.nanmean(y):8.4f}   changed in {np.mean(abs(y - x) > 1e-4):6.1%}{more}')


def main():
    if sys.argv[1:2] == ['--compare']:
        return compare(*sys.argv[2:])
    for filename in sys.argv[1:]:
        with uproot.open(filename) as f:
            print(f'\n===== {filename}: {f.file.source.num_bytes} bytes')
            for key, cls in f.classnames(cycle=False).items():
                if cls.startswith('TH1'):
                    h = f[key].to_numpy(flow=True)
                    print(f'  histogram {key}: {h[0].sum():.0f} entries, underflow {h[0][0]:.0f}, overflow {h[0][-1]:.0f}, '
                          f'filled bins {np.sum(h[0][1:-1] > 0)}, mean {np.average((h[1][1:-2] + h[1][2:-1]) / 2, weights=h[0][1:-1]):.4f}')
            keys = set(f.keys(cycle=False))
            for name in [*TREES, 'KS', 'MC_KL']:
                if name in keys:
                    text = [b for b in f[name].branches if 'MCDecayString' in b.name]
                    print(f'  tree {name}: {f[name].num_entries} rows, {f[name].compressed_bytes} bytes'
                          + (f', of this decay text {sum(b.compressed_bytes for b in text)}' if text else ''))
            trees = {name: read(f[name]) for name in TREES if name in keys and f[name].num_entries}
            mc = 'MC_KL' in keys
            for name, a in trees.items():
                candidates(name, a, mc)
            if 'KS' in keys and f['KS'].num_entries:
                kshort(read(f['KS']), trees, mc)
            if mc and f['MC_KL'].num_entries:
                kl = read(f['MC_KL'])
                rows = dict(zip(*(x.tolist() if x.ndim == 1 else map(tuple, x) for x in np.unique(ids(kl), axis=0, return_counts=True))))
                n = {e: v for a in trees.values() for e, v in zip(map(tuple, ids(a)), a['nMC_K_L_gen'])}
                print(f'\n  MC_KL: {len(kl["KL_p"])} K_L in {len(rows)} events; rows different from nMC_K_L_gen in '
                      f'{sum(rows.get(e, 0) != v for e, v in n.items())} of {len(n)} events (must be 0)')
                for v in ('KL_p', 'KL_seenInECL', 'KL_seenInKLM', 'KL_endRho', 'KL_levelD0', 'KL_ancestorB_index'):
                    show(kl, v)
                text = f['B0_e']['__MCDecayString__'].array(library='np', entry_stop=1) if '__MCDecayString__' in f['B0_e'].keys() else ['MISSING']
                print('\n  decay text, first row:', *text)


if __name__ == '__main__':
    main()
