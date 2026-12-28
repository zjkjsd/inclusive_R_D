"""Pair truth of the comb + hadB background in CC-comb and WC-comb (b6-pairs, user 2026-12-20; docs/details/PART_B_PLAN.md,
section 13, after v4-fdwin-run).

Question: V4 fails because CC-comb and WC-comb want different N1 and r_SL (4-5 sigma apart), and a free fake-D
window / sideband factor per region does not close the gap (v4-fdwin-run). Which physics that sets CC relative to
WC has no knob in the model? Charge correlations decide the region (docs/details/BBBAR_MODEL.md, section 2.5): a lower-vertex
D plus the primary lepton of the other B is same-sign (WC) unless the B0 pair mixed; CC comb is a cascade lepton
(charm of the other B), a mixed B0 pair, or an upper-vertex D. This module labels every comb + hadB candidate by

  pair      : 'B0B0_OF' (opposite flavour at decay, unmixed), 'B0B0_SF' (same flavour, one B mixed), 'B0B0_unk'
              (flavour of a side unknown), 'B+B-', 'hadB' (one B), 'other' (no single ancestor B on a side);
  d_vertex  : 'lower' (the D's charm is the c of b -> c of its B), 'upper' (the anti-charm of W -> c-bar s), 'unk';
  l_origin  : 'primary' (mother is a B), 'tau', 'casc_D0', 'casc_D+', 'casc_Ds', 'casc_Lc', 'casc_other' (other
              charm hadron), 'charmonium', 'other';

and histograms them in p*_l x p*_D per region, channel, D_M interval and weight set (the nominal model point and
the given tunings). From the table it derives first-order fingerprints of hypotheses (scale one label set by
1 + delta, delta = 10 %; the model parameters are not refitted): mixing (rate conserving within B0 pairs),
cascade rate per charm species, upper-vertex D rate, B+B- rate, tau rate, primary rate (a reference: r_SL-like).
A hypothesis can explain V4 only if its CC - WC difference has the sign and size of the V4 gap at a plausible
delta.

Flavour of a side's B (signed PDG, B0 = 511 = (d b-bar)): the model classification's b_flavor (exclusive decays,
charged B); else the D's (lepton's) generator mother or grandmother if it is a B (the stored B is the flavour at
decay, docs/details/BBBAR_MODEL.md, section 7); else, on the D side, a single-charm decay class (n1_*: lower vertex by
construction) gives it from the D charge. Lower vertex: sign(D PDG) * sign(B flavour) < 0 (B-bar0 = -511 -> D+).
"""
import numpy as np
import pandas as pd

B_CODES = (511, 521)
CHI_D = 0.1858          # time-integrated B0 mixing, PDG 2024 (the generator value, docs/details/BBBAR_MODEL.md section 7)
DELTA = 0.10            # size of the fingerprint step
COMPONENTS = ('bkg_combinatorial', 'bkg_hadronicB_secondaryL')
CASCADE = {421: 'casc_D0', 411: 'casc_D+', 431: 'casc_Ds', 4122: 'casc_Lc'}
OTHER_CHARM = (413, 423, 433, 4132, 4232, 4332, 10411, 10421, 10413, 10423, 415, 425, 20413, 20423)
CHARMONIA = (443, 100443, 20443, 445, 10441, 30443)
PAIRS = ('B0B0_OF', 'B0B0_SF', 'B0B0_unk', 'B+B-', 'hadB', 'other')
D_VERTICES = ('lower', 'upper', 'unk')
L_ORIGINS = ('primary', 'tau', 'casc_D0', 'casc_D+', 'casc_Ds', 'casc_Lc', 'casc_other', 'charmonium', 'other')
# p*_l and p*_D edges: the kinematic-3d fit axes (bbbar_io.PD3_EDGES, PL3_UPPER_EDGES with 0 and 0.2 below);
# values outside fold into the edge bins
PL_EDGES = np.array([0.0, 0.2, 0.4, 0.6, 0.9, 1.3, 1.7, 2.1, 3.0])
PD_EDGES = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.3, 1.7, 3.0])
LABEL_COLS = ('pair', 'd_vertex', 'l_origin')
TRUTH_COLUMNS = ('D_mcPDG', 'D_genMotherPDG', 'D_genGMPDG', 'ell_mcPDG', 'ell_genMotherPDG', 'ell_genGMPDG')


def _col(df, name, default=0):
    return df[name].to_numpy() if name in df else np.full(len(df), default)


def _int(x):
    return np.nan_to_num(np.asarray(x, dtype=float), nan=0.0).astype(np.int64)


def side_flavor(df, side):
    """Signed PDG code of the B of one side (0 if unknown); see the module docstring."""
    n = len(df)
    b_abs = _int(_col(df, f'{side}_b_abs'))
    f = _int(_col(df, f'{side}_b_flavor'))
    for c in (f'{side}_genMotherPDG', f'{side}_genGMPDG'):
        g = _int(_col(df, c))
        use = (f == 0) & (b_abs > 0) & (np.abs(g) == b_abs)     # a B that contradicts the classified |B|: not used
        f = np.where(use, g, f)
    if side == 'D':
        cls = df['D_m_class'].astype(str).to_numpy() if 'D_m_class' in df else np.full(n, '')
        d = _int(_col(df, 'D_mcPDG'))
        single = np.char.startswith(cls.astype(str), 'n1_') & (d != 0) & (b_abs > 0)
        f = np.where((f == 0) & single, -np.sign(d) * b_abs, f)
    # a flavour that contradicts the classified |B| is not used
    bad = (b_abs > 0) & (np.abs(f) != b_abs) & (f != 0)
    return np.where(bad, 0, f)


def lepton_origin(df):
    m = np.abs(_int(_col(df, 'ell_genMotherPDG')))
    out = np.full(len(df), 'other', dtype=object)
    out[np.isin(m, CHARMONIA)] = 'charmonium'
    out[np.isin(m, OTHER_CHARM)] = 'casc_other'
    for code, lab in CASCADE.items():
        out[m == code] = lab
    out[m == 15] = 'tau'
    out[np.isin(m, B_CODES)] = 'primary'
    return out


def pair_labels(df, component):
    """DataFrame (index of df) with the columns LABEL_COLS for one component (comb or hadB)."""
    fD = side_flavor(df, 'D')
    d = _int(_col(df, 'D_mcPDG'))
    s = np.sign(d) * np.sign(fD)
    vertex = np.where(fD == 0, 'unk', np.where(s < 0, 'lower', np.where(s > 0, 'upper', 'unk')))
    if component == 'bkg_combinatorial':
        fL = side_flavor(df, 'ell')
        bD, bL = _int(_col(df, 'D_b_abs')), _int(_col(df, 'ell_b_abs'))
        neutral = (bD == 511) & (bL == 511)
        known = (fD != 0) & (fL != 0)
        pair = np.where((bD == 521) & (bL == 521), 'B+B-',
                        np.where(neutral & known & (fD == fL), 'B0B0_SF',
                                 np.where(neutral & known, 'B0B0_OF',
                                          np.where(neutral, 'B0B0_unk', 'other'))))
    else:
        pair = np.full(len(df), 'hadB')
    return pd.DataFrame({'pair': pair, 'd_vertex': vertex, 'l_origin': lepton_origin(df)}, index=df.index)


def _bin(x, edges):
    return np.clip(np.searchsorted(edges, np.asarray(x, dtype=float), side='right') - 1, 0, len(edges) - 2)


def histogram(df, labels, weight, keys):
    """Rows {keys..., pair, d_vertex, l_origin, il, ipd, sumw, sumw2} of one frame (nonzero cells only)."""
    if not len(df):
        return pd.DataFrame()
    t = labels.copy()
    t['il'] = _bin(df['ell_CMS_p'], PL_EDGES)
    t['ipd'] = _bin(df['D_CMS_p'], PD_EDGES)
    w = np.asarray(weight, dtype=float)
    t['sumw'], t['sumw2'] = w, w * w
    g = t.groupby(list(LABEL_COLS) + ['il', 'ipd'], as_index=False)[['sumw', 'sumw2']].sum()
    for k, v in reversed(list(keys.items())):
        g.insert(0, k, v)
    return g


def interval_of(df, window=(1.855, 1.885), sidebands=(1.85, 1.9)):
    """'win' (bbbar_io.D_WINDOW), 'sb' (bbbar_io.D_SIDEBANDS) or 'gap' (between them; not histogrammed)."""
    m = df['D_M'].to_numpy(dtype=float)
    return np.where((m > window[0]) & (m < window[1]), 'win',
                    np.where((m < sidebands[0]) | (m > sidebands[1]), 'sb', 'gap'))


def weight_sets(samples, tunings, region, channel, base_col, model=None):
    """{name: {component: weights}} of comb and hadB: 'nominal' (the model's start point, c on) and each tuning
    {name: tuning JSON (dict or path)}; the weight is base_col x the model weight (bbbar_model.tuned_weights; the
    region normalizations do not act on comb and hadB)."""
    import bbbar_model as bm
    sub = {c: samples[c] for c in COMPONENTS if c in samples and samples[c] is not None and len(samples[c])}
    out = {}
    for name, tun in [('nominal', dict(bm.start_params()))] + list(tunings.items()):
        tmp = {c: df.copy() for c, df in sub.items()}
        bm.tuned_weights(tmp, tun, region, channel, model=model, column='_pw', norms=False)
        out[name] = {c: tmp[c][base_col].to_numpy(dtype=float) * tmp[c]['_pw'].to_numpy() for c in tmp}
    return out


def pair_table(samples, tunings, region, channel, base_col, model=None):
    """The histogram table of one region and channel (samples: {component: DataFrame} classified with both sides)."""
    ws = weight_sets(samples, tunings, region, channel, base_col, model=model)
    rows = []
    for comp in COMPONENTS:
        df = samples.get(comp)
        if df is None or not len(df):
            continue
        lab = pair_labels(df, comp)
        iv = interval_of(df)
        for name, w in ws.items():
            for v in ('win', 'sb'):
                m = iv == v
                rows.append(histogram(df[m], lab[m], w[comp][m],
                                      dict(weights=name, region=region, channel=channel, interval=v, component=comp)))
    rows = [r for r in rows if len(r)]
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# ------------------------------------------------------------------------------------------------
# derived: shares and fingerprints
# ------------------------------------------------------------------------------------------------
def hypotheses(chi=CHI_D):
    """{name: (description, function(table) -> per-row factor - 1 at delta = 1)}: first-order changes."""
    def by(col, vals):
        return lambda t: np.isin(t[col].to_numpy(), vals).astype(float)
    k = chi / (1.0 - chi)
    return {
        'mixing': ('chi_d x (1 + delta): B0B0_SF x (1 + delta), B0B0_OF x (1 - delta chi/(1-chi))',
                   lambda t: np.where(t['pair'] == 'B0B0_SF', 1.0, np.where(t['pair'] == 'B0B0_OF', -k, 0.0))),
        'casc_D0': ('leptons from D0 x (1 + delta)', by('l_origin', ['casc_D0'])),
        'casc_D+': ('leptons from D+ x (1 + delta)', by('l_origin', ['casc_D+'])),
        'casc_Ds': ('leptons from D_s x (1 + delta)', by('l_origin', ['casc_Ds'])),
        'casc_Lc': ('leptons from Lambda_c x (1 + delta)', by('l_origin', ['casc_Lc'])),
        'casc_all': ('every cascade lepton (charm) x (1 + delta)',
                     by('l_origin', ['casc_D0', 'casc_D+', 'casc_Ds', 'casc_Lc', 'casc_other'])),
        'upper_D': ('upper-vertex D x (1 + delta)', by('d_vertex', ['upper'])),
        'charged_pairs': ('B+B- comb x (1 + delta)', by('pair', ['B+B-'])),
        'tau': ('leptons from tau x (1 + delta)', by('l_origin', ['tau'])),
        'primary': ('primary leptons x (1 + delta) (r_SL-like reference)', by('l_origin', ['primary'])),
        'hadB': ('hadB x (1 + delta)', by('pair', ['hadB'])),
        'b0_unknown_share': ('not a hypothesis: d / delta = share of B0 pairs with a side of unknown flavour',
                             by('pair', ['B0B0_unk'])),
    }


def pl_label(il):
    il = int(il)
    return f'{PL_EDGES[il]:g}-{PL_EDGES[il + 1]:g}'


def shares(t, interval='win', groups=('pair', 'l_origin')):
    """Share of comb + hadB per label group and p*_l bin (and 'all'), per weight set, region, channel."""
    t = t[t.interval == interval]
    keys = ['weights', 'region', 'channel']
    tot = t.groupby(keys + ['il'])['sumw'].sum().rename('tot')
    g = t.groupby(keys + ['il'] + list(groups))['sumw'].sum().reset_index().join(tot, on=keys + ['il'])
    g['pl'] = g['il'].map(pl_label)
    tot_all = t.groupby(keys)['sumw'].sum().rename('tot')
    a = t.groupby(keys + list(groups))['sumw'].sum().reset_index().join(tot_all, on=keys)
    a['pl'], a['il'] = 'all', -1
    out = pd.concat([g, a], ignore_index=True)
    out['share'] = out['sumw'] / out['tot']
    return out.drop(columns='tot')


def fingerprints(t, interval='win', delta=DELTA, chi=CHI_D):
    """dY / Y of comb + hadB for delta of each hypothesis, per weight set, region, channel ('all' = e + mu) and p*_l
    bin ('all' too); columns weights, region, channel, pl, hypothesis, d, y."""
    t = t[t.interval == interval].copy()
    hyp = hypotheses(chi)
    both = t.copy()
    both['channel'] = 'all'
    t = pd.concat([t, both], ignore_index=True)
    rows = []
    keys = ['weights', 'region', 'channel']
    for name, (_, f) in hyp.items():
        t['_dy'] = delta * f(t) * t['sumw']
        for pl_all in (False, True):
            k = keys if pl_all else keys + ['il']
            g = t.groupby(k)[['_dy', 'sumw']].sum().reset_index()
            g['pl'] = 'all' if pl_all else g['il'].map(pl_label)
            g['hypothesis'] = name
            g['d'] = g['_dy'] / g['sumw']
            rows.append(g.rename(columns={'sumw': 'y'})[keys + ['pl', 'hypothesis', 'd', 'y']])
    return pd.concat(rows, ignore_index=True)


def v4_gap(v4_csv):
    """{channel: g}: the V4 gap as the excess of WC over CC data relative to the model, g = (Delta(CC -> WC) -
    Delta(WC -> CC)) / 2 per channel (e, mu, all); None without a V4 table."""
    if v4_csv is None:
        return None
    v = pd.read_csv(v4_csv) if isinstance(v4_csv, str) else v4_csv
    out = {}
    for ch, g in v.groupby('channel'):
        a = g[(g.source == 'CC-comb') & (g.target == 'WC-comb')]['delta']
        b = g[(g.source == 'WC-comb') & (g.target == 'CC-comb')]['delta']
        if len(a) and len(b):
            out[ch] = 0.5 * (float(a.iloc[0]) - float(b.iloc[0]))
    return out


def verdict(fp, gap=None, delta=DELTA, weights=None):
    """Per weight set, channel and hypothesis: d_CC, d_WC, their difference (WC - CC), and with the V4 gap the
    delta that would close it at first order, needed = delta x gap / (d_WC - d_CC) (sign: + raises the rate)."""
    f = fp[fp.pl == 'all']
    if weights is not None:
        f = f[f.weights == weights]
    p = f.pivot_table(index=['weights', 'channel', 'hypothesis'], columns='region', values='d').reset_index()
    p = p.rename(columns={'CC-comb': 'd_CC', 'WC-comb': 'd_WC'})
    if 'd_CC' not in p or 'd_WC' not in p:
        return p
    p['d_WC_minus_CC'] = p['d_WC'] - p['d_CC']
    # B0 pairs with a side of unknown flavour are not scaled by 'mixing': their share of comb + hadB bounds what the
    # mixing fingerprint misses (review 2026-12-20)
    u = f[f.hypothesis == 'b0_unknown_share'] if 'hypothesis' in f else None
    if u is not None and len(u):
        uu = u.pivot_table(index=['weights', 'channel'], columns='region', values='d')
        for reg, col in (('CC-comb', 'unk_share_CC'), ('WC-comb', 'unk_share_WC')):
            if reg in uu:
                p[col] = [uu[reg].get((w, c), np.nan) / DELTA for w, c in zip(p['weights'], p['channel'])]
    if gap:
        p['v4_gap'] = p['channel'].map(gap)
        with np.errstate(divide='ignore', invalid='ignore'):
            p['needed_delta'] = delta * p['v4_gap'] / p['d_WC_minus_CC']
    return p


# ------------------------------------------------------------------------------------------------
# outputs
# ------------------------------------------------------------------------------------------------
SHARE_GROUPS = (   # (label, pair set, lepton-origin set) of the share plot
    ('unmixed B0, primary', ('B0B0_OF',), ('primary',)),
    ('mixed B0, primary', ('B0B0_SF',), ('primary',)),
    ('B+B-, primary', ('B+B-',), ('primary',)),
    ('B0 flavour unknown, primary', ('B0B0_unk', 'other'), ('primary',)),
    ('comb, cascade', ('B0B0_OF', 'B0B0_SF', 'B0B0_unk', 'B+B-', 'other'),
     ('casc_D0', 'casc_D+', 'casc_Ds', 'casc_Lc', 'casc_other')),
    ('comb, tau / other', ('B0B0_OF', 'B0B0_SF', 'B0B0_unk', 'B+B-', 'other'), ('tau', 'charmonium', 'other')),
    ('hadB', ('hadB',), L_ORIGINS),
)


def share_groups(t, interval='win'):
    """Share of comb + hadB per SHARE_GROUPS entry, also split by d_vertex, per weight set, region, channel, p*_l."""
    t = t[t.interval == interval]
    keys = ['weights', 'region', 'channel', 'il']
    tot = t.groupby(keys)['sumw'].sum()
    out = []
    for lab, pairs, origins in SHARE_GROUPS:
        m = t['pair'].isin(pairs) & t['l_origin'].isin(origins)
        for vx in ('all',) + D_VERTICES:
            mm = m if vx == 'all' else m & (t['d_vertex'] == vx)
            s = (t[mm].groupby(keys)['sumw'].sum().reindex(tot.index, fill_value=0.0) / tot).rename('share')
            s = s.reset_index()
            s['group'], s['d_vertex'] = lab, vx
            out.append(s)
    r = pd.concat(out, ignore_index=True)
    r['pl'] = r['il'].map(pl_label)
    return r


def make_pdf(t, fp, ver, path, meta, weights_shown):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    sg = share_groups(t)
    x = 0.5 * (PL_EDGES[:-1] + PL_EDGES[1:])
    colors = plt.cm.tab10(np.arange(len(SHARE_GROUPS)))
    with PdfPages(path) as pdf:
        fig, axes = plt.subplots(2, 2, figsize=(8.5, 11), squeeze=False)
        for i, ch in enumerate(('e', 'mu')):
            for j, reg in enumerate(('CC-comb', 'WC-comb')):
                ax = axes[i, j]
                s = sg[(sg.weights == weights_shown) & (sg.channel == ch) & (sg.region == reg) & (sg.d_vertex == 'all')]
                bottom = np.zeros(len(x))
                for k, (lab, _, _) in enumerate(SHARE_GROUPS):
                    v = s[s.group == lab].set_index('il')['share'].reindex(range(len(x)), fill_value=0.0).to_numpy()
                    ax.bar(x, v, width=np.diff(PL_EDGES), bottom=bottom, color=colors[k], label=lab, align='center')
                    bottom += v
                ax.set_title(f'{reg}, {ch}: comb + hadB in the D_M window', fontsize=9)
                ax.set_xlabel(r'$p^*_\ell$ [GeV]', fontsize=8)
                ax.set_ylabel('share', fontsize=8)
                ax.set_ylim(0, 1)
                ax.tick_params(labelsize=7)
        axes[0, 0].legend(fontsize=6, loc='upper left')
        fig.suptitle(f'Pair truth (b6-pairs), weights: {weights_shown}', fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        pdf.savefig(fig)
        plt.close(fig)
        # fingerprints vs p*_l, CC and WC, e + mu
        hyps = [h for h in hypotheses() if h not in ('hadB', 'b0_unknown_share')]
        fig, axes = plt.subplots(len(hyps) // 2 + len(hyps) % 2, 2, figsize=(8.5, 11), squeeze=False)
        for k, h in enumerate(hyps):
            ax = axes[k // 2, k % 2]
            for reg, c in (('CC-comb', 'C0'), ('WC-comb', 'C3')):
                f = fp[(fp.weights == weights_shown) & (fp.channel == 'all') & (fp.region == reg) &
                       (fp.hypothesis == h) & (fp.pl != 'all')].copy()
                f['il'] = f['pl'].map({pl_label(i): i for i in range(len(x))})
                f = f.sort_values('il')
                ax.step(x[f['il'].to_numpy()], f['d'].to_numpy(), where='mid', color=c, label=reg)
            ax.axhline(0, color='k', lw=0.5)
            ax.set_title(f'{h}: dY/Y at +{DELTA:.0%}', fontsize=8)
            ax.tick_params(labelsize=7)
        axes[0, 0].legend(fontsize=7)
        for k in range(len(hyps), axes.size):
            axes[k // 2, k % 2].axis('off')
        fig.suptitle(r'First-order fingerprints vs $p^*_\ell$ (e + $\mu$), comb + hadB, D_M window', fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        pdf.savefig(fig)
        plt.close(fig)
        # verdict text
        fig, ax = plt.subplots(figsize=(8.5, 11))
        ax.axis('off')
        lines = [f'Verdict (weights {weights_shown}); d = dY/Y of comb + hadB at +{DELTA:.0%}; '
                 'needed = delta closing the V4 gap at first order', '']
        v = ver[ver.weights == weights_shown] if 'weights' in ver else ver
        cols = [c for c in ('channel', 'hypothesis', 'd_CC', 'd_WC', 'd_WC_minus_CC', 'v4_gap', 'needed_delta')
                if c in v]
        lines.append('  '.join(f'{c:>14s}' for c in cols))
        for _, r in v[cols].iterrows():
            lines.append('  '.join(f'{r[c]:>14.4f}' if isinstance(r[c], (float, np.floating)) else f'{str(r[c]):>14s}'
                                   for c in cols))
        lines += ['', 'meta: ' + ', '.join(f'{k}={meta[k]}' for k in ('runs', 'channels') if k in meta)]
        ax.text(0.0, 1.0, '\n'.join(lines), family='monospace', fontsize=5.5, va='top')
        pdf.savefig(fig)
        plt.close(fig)


def write_outputs(t, tag, out_dir, plot_dir, meta, v4_csv=None, plots=True, weights_shown=None):
    import json
    import os
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, f'bbbar_pairs_{tag}')
    t.to_csv(base + '.csv', index=False)
    fp = fingerprints(t)
    fp.to_csv(base + '_fingerprints.csv', index=False)
    gap = v4_gap(v4_csv)
    ver = verdict(fp, gap)
    ver.to_csv(base + '_verdict.csv', index=False)
    share_groups(t).to_csv(base + '_shares.csv', index=False)
    meta = dict(meta, v4_gap=gap, delta=DELTA, chi_d=CHI_D, pl_edges=PL_EDGES.tolist(), pd_edges=PD_EDGES.tolist())
    json.dump(meta, open(base + '.json', 'w'), indent=1, default=str)
    if plots:
        os.makedirs(plot_dir, exist_ok=True)
        shown = weights_shown or ('joint' if 'joint' in set(t['weights']) else 'nominal')
        make_pdf(t, fp, ver, os.path.join(plot_dir, f'bbbar_pairs_{tag}.pdf'), meta, shown)
    return fp, ver
