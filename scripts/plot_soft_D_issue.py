"""Overview of the soft-D data/MC issue from committed script-6 tables (run1 + run2, D_M window).
Run from the repo root: python3 scripts/plot_soft_D_issue.py Notebooks/Plotting/plots/bbbar_diagnostics/soft_D_issue_overview.pdf
Pages: 1-2 p*_D stacks (lgb_comb, no cut); 3 checks (WC); 4 where the slow D come from in the CC lgb_comb region."""
import sys, importlib, numpy as np, pandas as pd
sys.path.insert(0, 'scripts'); sys.path.insert(0, 'scripts/tools')
D = importlib.import_module('6_BBbkg_diagnostics')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.ticker
from matplotlib.backends.backend_pdf import PdfPages
plt.rcParams.update({'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#666666',
                     'xtick.color': '#666666', 'ytick.color': '#666666', 'axes.labelcolor': '#191919'})
B = 'BBbkg_weights/bbbar_diagnostics_CC+WC_e+mu_run1+run2'
rd = lambda f: pd.read_csv(f, keep_default_na=False, na_values=[''])
def strs(t, cols=('run', 'channel', 'charge', 'level', 'interval', 'sample')):
    for c in cols: t[c] = t[c].astype(str)
    return t
tt = strs(D.add_run_sum(rd(B + '_truth.csv')))
ttf = tt[tt['sample'].str.startswith('fakeD|')]  # fake D kept split by origin (fakeD|BB, fakeD|qq) for page 4
tt['sample'] = tt['sample'].map(lambda s: s if s == 'data' else s.split('|')[0] if not s.startswith('fakeD') else 'fakeD')
tt = tt.groupby(['run', 'channel', 'charge', 'level', 'interval', 'variable', 'sample', 'bin', 'lo', 'hi'], as_index=False)[['sumw', 'sumw2']].sum()
GROUPS = [('comb+hadB', 'combinatorial + hadronic-B (true D)', '#257de0'), ('fakeD', 'fake D', '#f47230'),
          ('continuum', 'continuum (true D)', '#00b894'), ('sig+norm', 'signal + normalization', '#ee7fac'),
          ('other', 'other', '#9c9c9c')]
LAB = {'D_CMS_p': r'$p^*_D$ [GeV]', 'B0_nROE_Tracks_my_mask': 'extra tracks (nROE, last bin $\\geq$ 14)'}

def stack(ax, axr, t, key, var):
    e, xc, [(d, m, m2)] = D._merged_curves(t, [key], var)
    q = D._sel(t, **dict(zip(D.KEY, key))); q = q[q['variable'] == var]
    fine = D.table_edges(q)
    g = [(int(np.searchsorted(fine, a)), int(np.searchsorted(fine, b))) for a, b in zip(e[:-1], e[1:])]
    w = np.diff(e); bottom = np.zeros(len(w))
    for s, lab, col in GROUPS:
        y = np.zeros(len(fine) - 1); h = q[q['sample'] == s].groupby('bin')['sumw'].sum()
        y[h.index.to_numpy(int)] = h.to_numpy(); y = D.apply_groups(y, g) / w
        ax.bar(e[:-1], y, width=w, bottom=bottom, align='edge', color=col, edgecolor='white', linewidth=0.4, label=lab)
        bottom += y
    ax.errorbar(xc, d / w, yerr=np.sqrt(d) / w, fmt='o', color='#191919', ms=2.5, lw=0.8, label='data')
    r, er = D._ratio_err(d, m, m2)
    axr.errorbar(xc, r, xerr=[xc - e[:-1], e[1:] - xc], yerr=er, fmt='o', color='#191919', ms=2.5, lw=0.8)
    axr.axhline(1, color='#9c9c9c', lw=0.6); axr.set_ylim(0, 2); axr.set_ylabel('data / MC')
    ax.set_ylabel('entries / GeV' if var == 'D_CMS_p' else 'entries / track'); axr.set_xlabel(LAB[var])
    ax.set_xlim(e[0], e[-1]); axr.set_xlim(e[0], e[-1]); ax.tick_params(labelbottom=False)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v/1e3:g}k' if v else '0'))
    lo = e[:-1] < 0.6 - 1e-9
    return d[lo].sum(), m[lo].sum()

def page_stacks(pdf, level, title, var='D_CMS_p'):
    fig = plt.figure(figsize=(8.5, 11)); fig.suptitle(title, fontsize=10, x=0.06, ha='left', y=0.985)
    gs = fig.add_gridspec(4, 2, height_ratios=[3, 1.2, 3, 1.2], hspace=0.08, wspace=0.25, top=0.9, bottom=0.07, left=0.08, right=0.97)
    for i, (ch, chg) in enumerate((('e', 'WC'), ('mu', 'WC'), ('e', 'CC'), ('mu', 'CC'))):
        r, c = divmod(i, 2)
        ax = fig.add_subplot(gs[2 * r, c]); axr = fig.add_subplot(gs[2 * r + 1, c], sharex=ax)
        dl, ml = stack(ax, axr, tt, ('all', ch, chg, level, 'win'), var)
        ch_l = {'e': 'e', 'mu': r'$\mu$'}[ch]
        ax.set_title(f'{ch_l}, {"wrong" if chg == "WC" else "correct"} charge ({chg})', loc='left', fontsize=8)
        if var == 'D_CMS_p':
            ax.text(0.98, 0.95, f'$p^*_D<0.6$ GeV: data {dl:.0f}, MC {ml:.0f}\ndata/MC = {dl / ml:.2f}', transform=ax.transAxes,
                    ha='right', va='top', fontsize=6.5, color='#191919')
        if i == 0: ax.legend(fontsize=6, frameon=False, loc='center right')
    fig.text(0.06, 0.925, 'D mass window, run1 + run2, MC before tuning (PID weight x 0.25). Bins merged until data/MC is known to 20 % (MERGE-20).\nThe last bin also holds all D with p*_D > 3 GeV (overflow), hence the jump there.',
             fontsize=7, color='#666666')
    pdf.savefig(fig); plt.close(fig)

with PdfPages(sys.argv[1]) as pdf:
    page_stacks(pdf, 'comb', 'The issue: MC has far too many slow D mesons  (BDT selection lgb_comb, the background tuning region)')
    page_stacks(pdf, 'nocut', 'Same without any BDT cut: the deficit is there too, milder')
    # page 3: what we learned
    fig = plt.figure(figsize=(8.5, 11)); fig.suptitle('What the checks found (lgb_comb, wrong charge, run1 + run2)', fontsize=10, x=0.06, ha='left', y=0.985)
    gs = fig.add_gridspec(3, 2, hspace=0.45, wspace=0.28, top=0.93, bottom=0.06, left=0.08, right=0.97)
    # (a) R_cb vs p*_D per nROE range
    sg = D.grid_summary(strs(D.add_grid_run_sum(rd(B + '_truth_grid.csv')), ('run', 'channel', 'charge', 'level', 'interval', 'sample', 'grid')))
    cols = ['#257de0', '#f47230', '#00b894', '#6a4ce2', '#ec4647', '#008a17']
    for j, ch in enumerate(('e', 'mu')):
        ax = fig.add_subplot(gs[0, j])
        q = sg[(sg.run == 'all') & (sg.channel == ch) & (sg.charge == 'WC') & (sg.level == 'comb') & (sg['merge'] == 'Rcb') & sg.R_cb.notna() & ~sg.low_stat]
        rows = []
        for (xlo, xhi), h in q.groupby(['xlo', 'xhi']):
            for _, r in h.iterrows(): rows.append((0.5 * (xlo + xhi), r.ylo, r.yhi, r.R_cb, r.R_cb_err))
        f = pd.DataFrame(rows, columns=['x', 'ylo', 'yhi', 'R', 'e'])
        f['nr'] = pd.cut(0.5 * (f.ylo + f.yhi), [-1, 3.6, 6.6, 9.6, 15], labels=['0-3', '4-6', '7-9', '>=10'])
        for k, (nr, h) in enumerate(f.groupby('nr', observed=True)):
            h = h.groupby('x', as_index=False).mean(numeric_only=True)
            ax.errorbar(h.x + 0.02 * (k - 1.5), h.R, yerr=h.e, fmt='o-', ms=2.5, lw=0.9, color=cols[k], label=f'extra tracks {nr}')
        ax.axhline(1, color='#9c9c9c', lw=0.6); ax.set_ylim(-0.3, 2.3)
        ax.set_xlabel(LAB['D_CMS_p']); ax.set_ylabel('scale factor of comb + hadB MC needed\n(R_cb, other groups fixed)')
        ax.set_title(f'(a) {"e" if ch == "e" else "μ"}: data/MC of the comb + hadB background', loc='left', fontsize=8)
        ax.legend(fontsize=5.5, frameon=False)
    # (b) composition of comb+hadB vs p*_D (modes) and data/MC
    tm, tu = D.split_mode_table(strs(rd(B + '_modes.csv'), ('run', 'channel', 'charge', 'level', 'interval', 'sample', 'split')))
    tm, tu = D.add_run_sum(tm), D.add_run_sum(tu)
    shm = D.truth_shares(tm, 'D_CMS_p', D.MODE_GROUPS); shu = D.truth_shares(tu, 'D_CMS_p', D.MULT_CLASSES)
    r = shm[(shm.run == 'all') & (shm.channel == 'e') & (shm.charge == 'WC') & (shm.level == 'comb') & (shm.interval == 'win')]
    u = shu[(shu.run == 'all') & (shu.channel == 'e') & (shu.charge == 'WC') & (shu.level == 'comb') & (shu.interval == 'win')]
    x = 0.5 * (r.lo + r.hi)
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(x, r['cb_N1 PYTHIA'] + r['cb_N2 PYTHIA'], 'o-', ms=2.5, lw=0.9, color='#257de0', label='PYTHIA-generated B decays')
    ax.plot(x, r['cb_meas. hadronic'], 'o-', ms=2.5, lw=0.9, color='#f47230', label='measured exclusive decays')
    ax.plot(x, u['cb_had 5-body'] + u['cb_had 6-body'] + u['cb_had 7+ (list full)'], 'o-', ms=2.5, lw=0.9, color='#6a4ce2', label='B decays with >= 5 daughters')
    ax.set_ylim(0, 1.05); ax.set_xlabel(LAB['D_CMS_p']); ax.set_ylabel('share of comb + hadB (MC)')
    ax.set_title('(b) e WC: where the slow D come from (MC truth)', loc='left', fontsize=8); ax.legend(fontsize=5.5, frameon=False)
    ax = fig.add_subplot(gs[1, 1])
    ax.errorbar(x, r.ratio, yerr=r.ratio_err, fmt='o', ms=2.5, lw=0.8, color='#191919', label='data / MC (all MC)')
    ax.axhline(1, color='#9c9c9c', lw=0.6); ax.set_ylim(0, 2); ax.set_xlabel(LAB['D_CMS_p']); ax.set_ylabel('data / MC')
    ax.set_title('(c) e WC: data/MC rises as PYTHIA share falls', loc='left', fontsize=8); ax.legend(fontsize=5.5, frameon=False)
    # (d) BCS vs all candidates, mean candidates
    tc = strs(D.add_run_sum(rd(B + '_cands.csv')))
    cn = rd(B + '_cands_counts.csv')
    for c_ in ('run', 'channel', 'charge', 'level', 'interval', 'variable', 'sample'): cn[c_] = cn[c_].astype(str)
    cn = D.add_count_run_sum(cn)
    rat = D.cand_ratios(tc, 'D_CMS_p'); mm = D.cand_means(cn)
    ax = fig.add_subplot(gs[2, 0])
    h = rat[(rat.run == 'all') & (rat.channel == 'e') & (rat.charge == 'WC') & (rat.level == 'comb') & (rat.interval == 'win')]
    ax.errorbar(h.x - 0.01, h.ratio_bcs, yerr=h.ratio_bcs_err, fmt='o', ms=2.5, lw=0.8, color='#191919', label='best candidate per event')
    ax.errorbar(h.x + 0.01, h.ratio_all, yerr=h.ratio_all_err, fmt='s', ms=2.2, lw=0.8, color='#ec4647', mfc='none', label='all candidates')
    ax.axhline(1, color='#9c9c9c', lw=0.6); ax.set_ylim(0, 2.3); ax.set_xlabel(LAB['D_CMS_p']); ax.set_ylabel('data / MC')
    ax.set_title('(d) e WC: candidate selection is not the cause', loc='left', fontsize=8); ax.legend(fontsize=5.5, frameon=False)
    ax = fig.add_subplot(gs[2, 1])
    for k, (ch, chg) in enumerate((('e', 'WC'), ('mu', 'WC'), ('e', 'CC'), ('mu', 'CC'))):
        h = mm[(mm.run == 'all') & (mm.channel == ch) & (mm.charge == chg) & (mm.level == 'comb') & (mm.interval == 'win') & (mm.variable == 'D_CMS_p')]
        xx = 0.5 * (h.lo + h.hi) + 0.015 * (k - 1.5)
        ax.errorbar(xx, h.mean_ratio, yerr=h.mean_ratio_err, fmt='o', ms=2.5, lw=0.8, color=cols[k], label=f'{ch} {chg}')
    ax.axhline(1, color='#9c9c9c', lw=0.6); ax.set_ylim(0.95, 1.05); ax.set_xlabel(LAB['D_CMS_p'])
    ax.set_ylabel('mean candidates per event: data / MC')
    ax.set_title('(e) candidates per event agree to < 1 %', loc='left', fontsize=8); ax.legend(fontsize=5.5, frameon=False, ncol=2)
    pdf.savefig(fig); plt.close(fig)

    # page 4: where the slow D come from in the CC lgb_comb region (MC truth), e and mu
    fig = plt.figure(figsize=(8.5, 11))
    fig.suptitle('Where the slow D come from in the correct-charge region (lgb_comb, CC, run1 + run2, MC truth)', fontsize=10, x=0.06, ha='left', y=0.985)
    fig.text(0.06, 0.945, 'D mass window, MC before tuning. Bins merged until data/MC is known to 20 % (MERGE-20). '
             '(f) all MC by group, fake D split into BB and qq events;\n(g) comb + hadB by the decay of the B ancestor of the D, as page 3 (b); (h) data/MC, '
             'CC next to WC.', fontsize=7, color='#666666')
    gs = fig.add_gridspec(3, 2, hspace=0.45, wspace=0.28, top=0.9, bottom=0.06, left=0.08, right=0.97)
    sel = lambda t, ch, chg: t[(t.run == 'all') & (t.channel == ch) & (t.charge == chg) & (t.level == 'comb') & (t.interval == 'win')]
    for j, ch in enumerate(('e', 'mu')):
        ch_l = {'e': 'e', 'mu': 'μ'}[ch]
        r, u, w = sel(shm, ch, 'CC'), sel(shu, ch, 'CC'), sel(shm, ch, 'WC')
        x = 0.5 * (r.lo + r.hi)
        # (f) share of each MC group in all MC, on the bins of r
        q = D._sel(tt, **dict(zip(D.KEY, ('all', ch, 'CC', 'comb', 'win')))); q = q[q['variable'] == 'D_CMS_p']
        fine = D.table_edges(q)
        e = np.append(r.lo.to_numpy(), r.hi.to_numpy()[-1])
        g = [(int(np.searchsorted(fine, a - 1e-9)), int(np.searchsorted(fine, b - 1e-9))) for a, b in zip(e[:-1], e[1:])]
        ys = {}
        for s_, lab, col in GROUPS:
            y = np.zeros(len(fine) - 1); h = q[q['sample'] == s_].groupby('bin')['sumw'].sum()
            y[h.index.to_numpy(int)] = h.to_numpy(); ys[s_] = D.apply_groups(y, g)
        tot = sum(ys.values())
        qf = D._sel(ttf, **dict(zip(D.KEY, ('all', ch, 'CC', 'comb', 'win')))); qf = qf[qf['variable'] == 'D_CMS_p']
        for s_ in ('fakeD|BB', 'fakeD|qq'):
            y = np.zeros(len(fine) - 1); h = qf[qf['sample'] == s_].groupby('bin')['sumw'].sum()
            y[h.index.to_numpy(int)] = h.to_numpy(); ys[s_] = D.apply_groups(y, g)
        assert np.allclose(ys['fakeD|BB'] + ys['fakeD|qq'], ys['fakeD'])
        ax = fig.add_subplot(gs[0, j])
        for s_, lab, col in GROUPS:
            ax.plot(x, np.divide(ys[s_], tot, out=np.full(len(tot), np.nan), where=tot > 0), 'o-', ms=2.5, lw=0.9, color=col, label=lab)
            if s_ == 'fakeD':
                for sub, lab2, mk in (('fakeD|BB', '  fake D from BB events', 's--'), ('fakeD|qq', '  fake D from continuum (qq)', '^:')):
                    ax.plot(x, np.divide(ys[sub], tot, out=np.full(len(tot), np.nan), where=tot > 0), mk, ms=2.2, lw=0.8,
                            color=col, mfc='none', label=lab2)
        ax.set_ylim(0, 1.05); ax.set_xlabel(LAB['D_CMS_p']); ax.set_ylabel('share of all MC')
        ax.set_title(f'(f) {ch_l} CC: which background the slow D are', loc='left', fontsize=8); ax.legend(fontsize=5.5, frameon=False, loc='upper center')
        # (g) composition of comb+hadB (as page 3 (b))
        ax = fig.add_subplot(gs[1, j])
        ax.plot(x, r['cb_N1 PYTHIA'] + r['cb_N2 PYTHIA'], 'o-', ms=2.5, lw=0.9, color='#257de0', label='PYTHIA-generated B decays')
        ax.plot(x, r['cb_N2 PYTHIA'], 'o--', ms=2.0, lw=0.8, color='#257de0', mfc='none', label='  of which N2 PYTHIA')
        ax.plot(x, r['cb_meas. hadronic'], 'o-', ms=2.5, lw=0.9, color='#f47230', label='measured exclusive decays')
        ax.plot(x, u['cb_had 5-body'] + u['cb_had 6-body'] + u['cb_had 7+ (list full)'], 'o-', ms=2.5, lw=0.9, color='#6a4ce2', label='B decays with >= 5 daughters')
        ax.plot(x, u['cb_SL'], 'o-', ms=2.5, lw=0.9, color='#9c9c9c', label='semileptonic B decays')
        ax.plot(x, r.cb_frac, 'k:', lw=1.0, label='comb + hadB share of all MC')
        ax.set_ylim(0, 1.05); ax.set_xlabel(LAB['D_CMS_p']); ax.set_ylabel('share of comb + hadB (MC)')
        ax.set_title(f'(g) {ch_l} CC: where the slow D come from (MC truth)', loc='left', fontsize=8); ax.legend(fontsize=5.5, frameon=False)
        # (h) data/MC CC vs WC
        ax = fig.add_subplot(gs[2, j])
        ax.errorbar(x, r.ratio, yerr=r.ratio_err, fmt='o', ms=2.5, lw=0.8, color='#191919', label=f'{ch_l} CC: data / MC (all MC)')
        ax.errorbar(0.5 * (w.lo + w.hi) + 0.015, w.ratio, yerr=w.ratio_err, fmt='s', ms=2.2, lw=0.8, color='#9c9c9c', mfc='none', label=f'{ch_l} WC (page 3 (c))')
        ax.axhline(1, color='#9c9c9c', lw=0.6); ax.set_ylim(0, 2); ax.set_xlabel(LAB['D_CMS_p']); ax.set_ylabel('data / MC')
        ax.set_title(f'(h) {ch_l}: data/MC in CC and WC', loc='left', fontsize=8); ax.legend(fontsize=5.5, frameon=False)
    pdf.savefig(fig); plt.close(fig)
