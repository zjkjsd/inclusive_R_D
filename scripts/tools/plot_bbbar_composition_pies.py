"""Pie charts of the BBbar background (comb + hadB) by model treatment, per region and lepton channel.

For every lepton channel one US-Letter landscape page: columns = regions (CC-comb, WC-comb, WC-tight and
the SR, MC only), top row = the B of the D (comb D side + hadB, whose one B makes both the D and the
lepton), bottom row = the B of the lepton (comb lepton side). Each slice groups the model classes of
bbbar_model by how the model weights them; the key under the pies says which events are in a slice and
which weight and parameters (with their current priors) act on them. Shares use the nominal c, in the D_M
window, run1 + run2, PID weights (the sample tables of csv_output).

Run: python3 scripts/tools/plot_bbbar_composition_pies.py   (needs matplotlib)
Output: Notebooks/Plotting/plots/bbbar_composition/bbbar_composition_pies.pdf (two pages) and one PNG per
channel; the shares in csv_output/bbbar_composition_pie_shares.csv.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bbbar_model as bm          # noqa: E402
import pdg_match as pm            # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
OUT_DIR = os.path.join(ROOT, 'Notebooks', 'Plotting', 'plots', 'bbbar_composition')
REGIONS = ['CC-comb', 'WC-comb', 'WC-tight', 'SR']
REGION_NOTE = {'CC-comb': 'correct charge, lgb_comb (tuning region)', 'WC-comb': 'wrong charge, lgb_comb',
               'WC-tight': 'wrong charge, lgb_tight', 'SR': 'correct charge, lgb_tight (MC only)'}

# Slices: (label, groups of bbbar_model.GROUPS, which events, weight and parameters with priors).
# Fixed order = fixed colour slot (validated palette, light mode; dataviz reference palette).
SLICES = [
    ('Measured hadronic', ['measured hadronic'],
     'exclusive lines with a PDG or external measurement',
     'c (PDG / MC); its σ through the M4 source model'),
    ('Single charm, unmeasured', ['N1 exclusive', 'N1 PYTHIA same', 'N1 PYTHIA other', 'N1 PYTHIA rest'],
     'b → c without a measurement: exclusive lines, PYTHIA',
     'N₁ (free, start 1); PYTHIA × (1 − ε | 1 + εR)·exp(a·n): ε 0.2 ± 0.2, a free'),
    ('D(*)D̄(*)K* family', ['N2 exclusive theta'],
     'unmeasured D(*)D̄(*)K* lines',
     'N₂ 0.93 ± 0.13; θ −0.35 ± 0.35 (rate-conserving split)'),
    ('Other double charm, excl.', ['N2 exclusive D_s', 'N2 exclusive other'],
     'unmeasured D_s(*)Dππ, D_sD_s, charmonium lines',
     'N₂; r_s 1.00 ± 0.25 on the D_s class (ρ(N₂, r_s) = −0.6)'),
    ('Double charm, PYTHIA', ['N2 PYTHIA'],
     'b → cc̄s(d) decays made by PYTHIA',
     'N₂ (× r_s on the D_s class) × exp(a·n)'),
    ('D(*), D₁, D₂* ℓν (+ τ)', ['r_SL', 'tau r_SL'],
     'semileptonic D, D*, narrow D** ℓν and their τν modes',
     'c × r_SL (1.00 ± 0.05); τν: × R (15–30 %)'),
    ('Broad D** and gap ℓν', ['broad D** and tau', 'gap eta', 'gap pipi', 'gap non-resonant'],
     "D₀*, D₁′ ℓν (+ τ), D(*)ηℓν, D(*)ππℓν",
     'c × r_broad+gap (lognormal, σ_ln 0.62); gap κ, ν, s_gap'),
    ('Other', ['other', 'no ancestor B'],
     'charmless, X_uℓν, X_s, D_s(*)Kℓν',
     'c for measured lines, otherwise weight 1'),
]
COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
TEXT, TEXT2, SURFACE = '#191919', '#666666', '#ffffff'
LABEL_MIN = 0.03      # direct label on slices of at least 3 %


def shares(paths=None, model=None):
    """Long table: channel, region, side ('D' = comb D side + hadB, 'ell' = comb lepton side), slice,
    sum_w (with the nominal c), share."""
    paths = paths or sorted(glob.glob(os.path.join(pm.CSV_DIR, 'bbbar_modes_*.csv')))
    model = model or bm.ModelTable()
    cl = bm.load_classified(paths, model, dm_region='window')
    group_of = {c: v[2] for c, v in bm.CLASSES.items()}
    slice_of = {g: s[0] for s in SLICES for g in s[1]}
    rows = []
    for (region, comp, side, b_abs, tag), t in cl.items():
        ch = bm._tag_parts(tag)[1]
        pie = 'D' if (comp == 'hadB' or side == 'D') else 'ell'
        w = t['sum_w'] * t['m_c']
        sl = t['m_class'].map(group_of).map(slice_of)
        if sl.isna().any():
            raise ValueError(f'classes without a slice: {sorted(set(t.loc[sl.isna(), "m_class"]))}')
        for s_, v in w.groupby(sl).sum().items():
            for c_ in (ch, 'all'):
                rows.append(dict(channel=c_, region=region, side=pie, slice=s_, sum_w=v))
    df = pd.DataFrame(rows).groupby(['channel', 'region', 'side', 'slice'], as_index=False)['sum_w'].sum()
    df['share'] = df['sum_w'] / df.groupby(['channel', 'region', 'side'])['sum_w'].transform('sum')
    return df


def _pie(ax, vals, title, total):
    import matplotlib.pyplot as plt  # noqa: F401
    v = np.array(vals, dtype=float)
    frac = v / v.sum()
    wedges, _ = ax.pie(v, colors=COLORS, startangle=90, counterclock=False,
                       wedgeprops=dict(edgecolor=SURFACE, linewidth=1.5))
    for w, f in zip(wedges, frac):
        if f < LABEL_MIN:
            continue
        ang = np.deg2rad((w.theta1 + w.theta2) / 2)
        r = 0.68 if f >= 0.09 else 1.16
        x, y = r * np.cos(ang), r * np.sin(ang)
        inside = f >= 0.09
        ax.text(x, y, f'{100 * f:.0f}%', ha='center', va='center', fontsize=7.5,
                color=SURFACE if inside else TEXT, fontweight='bold' if inside else 'normal')
    if title:
        ax.text(0, 1.55, title, ha='center', va='center', fontsize=10, color=TEXT, fontweight='bold')
    ax.text(0, -1.42, f'yield {total:,.0f}', ha='center', va='center', fontsize=6.5, color=TEXT2)
    ax.set_aspect('equal')


def plot(df, out_dir=OUT_DIR):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import Patch
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': TEXT, 'axes.edgecolor': TEXT2})
    os.makedirs(out_dir, exist_ok=True)
    names = [s[0] for s in SLICES]
    pdf_path = os.path.join(out_dir, 'bbbar_composition_pies.pdf')
    pngs = []
    with PdfPages(pdf_path) as pdf:
        for ch, ch_name in (('e', 'electron channel'), ('mu', 'muon channel')):
            fig = plt.figure(figsize=(11, 8.5))                    # US Letter, landscape
            fig.patch.set_facecolor(SURFACE)
            fig.text(0.04, 0.955, f'BBbar background (comb + hadB) by model treatment: {ch_name}',
                     fontsize=13, color=TEXT, fontweight='bold')
            fig.text(0.04, 0.925, 'MC, run1 + run2, D_M window, PID weights, every B decay weighted by its '
                     'nominal c (model parameters at their start values). Percent of each pie.',
                     fontsize=8.5, color=TEXT2)
            gs = fig.add_gridspec(2, 4, left=0.08, right=0.98, top=0.86, bottom=0.36, hspace=0.32, wspace=0.08)
            for j, region in enumerate(REGIONS):
                for i, (side, side_name) in enumerate((('D', 'B of the D (comb D side + hadB)'),
                                                       ('ell', 'B of the lepton (comb lepton side)'))):
                    sub = df[(df.channel == ch) & (df.region == region) & (df.side == side)].set_index('slice')
                    vals = [sub['sum_w'].get(n, 0.0) for n in names]
                    ax = fig.add_subplot(gs[i, j])
                    _pie(ax, vals, f'{region}' if i == 0 else '', sum(vals))
                    if i == 0:
                        ax.text(0, 1.33, REGION_NOTE[region], ha='center', va='center', fontsize=6.5, color=TEXT2)
                    if j == 0:
                        ax.text(-1.75, 0, side_name.replace(' (', '\n('), rotation=90, ha='center', va='center',
                                fontsize=8, color=TEXT)
            # key: slice, events, weight and parameters
            kx, ky = 0.04, 0.315
            fig.text(kx, ky, 'Slice', fontsize=8, color=TEXT2, fontweight='bold')
            fig.text(kx + 0.215, ky, 'Events (B decays)', fontsize=8, color=TEXT2, fontweight='bold')
            fig.text(kx + 0.56, ky, 'Weight and parameters (current priors)', fontsize=8, color=TEXT2,
                     fontweight='bold')
            for k, (name, _, events, params) in enumerate(SLICES):
                y = ky - 0.033 * (k + 1)
                fig.patches.append(matplotlib.patches.FancyBboxPatch(
                    (kx, y - 0.006), 0.012, 0.016, boxstyle='round,pad=0,rounding_size=0.002',
                    transform=fig.transFigure, facecolor=COLORS[k], edgecolor='none'))
                fig.text(kx + 0.018, y, name, fontsize=8, color=TEXT, va='bottom')
                fig.text(kx + 0.215, y, events, fontsize=7.5, color=TEXT, va='bottom')
                fig.text(kx + 0.56, y, params, fontsize=7.5, color=TEXT, va='bottom')
            fig.text(0.04, 0.012, 'A B decay of a measured line carries its c in every slice; the D₁ table factor '
                     '(one nuisance κ) acts on the event through the candidate D. Start values: N₁ = 1, N₂ = 0.93, '
                     'θ = −0.35, ε = 0.2, a = 0.\nSlices below 3 % are not labelled. '
                     'Shares: csv_output/bbbar_composition_pie_shares.csv; script: '
                     'scripts/tools/plot_bbbar_composition_pies.py.', fontsize=6.5, color=TEXT2)
            pdf.savefig(fig)
            png = os.path.join(out_dir, f'bbbar_composition_pies_{ch}.png')
            fig.savefig(png, dpi=150)
            pngs.append(png)
            plt.close(fig)
    return pdf_path, pngs


def main():
    df = shares()
    df.to_csv(os.path.join(pm.CSV_DIR, 'bbbar_composition_pie_shares.csv'), index=False, float_format='%.6g')
    pdf_path, pngs = plot(df)
    print(f'wrote {pdf_path} and {", ".join(pngs)}')
    tab = df[df.channel != 'all'].pivot_table(index=['slice'], columns=['channel', 'region', 'side'], values='share')
    with pd.option_context('display.width', 250, 'display.float_format', '{:.3f}'.format):
        print(tab.reindex([s[0] for s in SLICES]).to_string())


if __name__ == '__main__':
    main()
