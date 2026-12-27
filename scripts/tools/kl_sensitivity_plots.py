"""The report (PDF, US Letter) of the K_L sensitivity test: scripts/16_KL_sensitivity.py, numbers in kl_sensitivity.py;
docs/PART_C_KL.md, section 3."""
import os

import numpy as np

import bbbar_io as bio
import kl_sensitivity as ks
import rd_fit_plots as rp
from rd_fit_plots import GRID, INK, MUTED, _clean, _mono, _page, _table

RESULT = {('veto', 'mu_RDst'): r'$R(D^\ast)$, $D^\ast$ veto region alone', ('joint', 'mu_RD'): r'$R(D^+)$, both regions',
          ('joint', 'mu_RDst'): r'$R(D^\ast)$, both regions'}
# the variants that are drawn: label, (norm, tuning, fakeD), color, line style
LINES = (('main: control regions fitted again', ('Dlnu', 'refit', 'mc'), '#257de0', '-'),
         ('BBbar tuning fixed', ('Dlnu', 'fixed', 'mc'), '#f47230', '-'),
         ('BBbar tuning fixed, only shapes change (every component keeps its yield)', ('own', 'fixed', 'mc'), '#00b894', '--'),
         ('main, fake D shape from the sidebands (estimate)', ('Dlnu', 'refit', 'sidebands'), '#6a4ce2', '-.'))
OTHER = {('Dlnu', 'refit_free', 'mc'): 'main, parameters at a limit free too', ('Dlnu', 'fixed', 'sidebands'): 'fake D from the sidebands, tuning fixed',
         ('raw', 'refit', 'mc'): 'weight without normalization (not a physical case)'}
COMPS = (('D τν, D*τν', '#ec4647'), ('D ℓν, D*ℓν', '#008a17'), ('fake D', '#f47230'), ('comb + hadB', '#257de0'), (ks.ALL_QQ, '#00b894'))
LOW, HIGH = -0.2, 0.3                                        # the ends of the measured range (docs/PART_C_KL.md, section 8)
REGIONS = (('SR_win', 'SR, $D_M$ window'), ('DstVeto_win', r'$D^\ast$ veto region'), (f'{ks.LOWQ2}_win', r'$q^2 < 3$ GeV$^2$'),
           ('SR_sb', 'SR, $D_M$ sidebands'))


def label(variant):
    return {v: lab for lab, v, *_ in LINES}.get(variant) or OTHER.get(variant, ', '.join(variant))


def rows_of(tab, stage, par, variant):
    q = tab[(tab.stage == stage) & (tab.parameter == par)]
    for k, v in zip(('norm', 'tuning', 'fakeD'), variant):
        q = q[q[k] == v]
    return q.sort_values('eps')


def shown(tab):
    return [k for k in RESULT if ((tab.stage == k[0]) & (tab.parameter == k[1])).any()]


def page_overview(tab, meta, main):
    fig = _page('Part C, step C1: does a wrong number of $K_L$ in the MC matter for $R(D)$?',
                f'MC only. Every MC event gets the weight (1 + ε)^n, n = number of K_L in the event; the weighted MC is fitted with the unweighted model. '
                f'Templates: {meta["templates"]}. Written {meta["date"]} by scripts/16_KL_sensitivity.py.')
    lines = ['Main variant: BB events scaled so that the D l nu yield stays, continuum at its own yield, BBbar tuning fitted again to the',
             'control regions with the same K_L change, fake D shape from the MC. Shifts relative to the result (%); in brackets: divided by', 'the expected total error. Proposed limit for a small effect: 0.33 at eps = -20 % and at eps = +30 % (marked *).', '',
             f'{"eps":>6s} {"K_L per event":>14s}' + ''.join(f'{n:>26s}' for n in ('R(D*) veto region alone', 'R(D+) both regions', 'R(D*) both regions')[-len(shown(tab)):])]
    for e in sorted(tab.eps.unique()):
        cell, change = '', f'{100 * meta["kl_change"][format(e, "g")]:+.1f} %'
        for stage, par in shown(tab):
            r = rows_of(tab, stage, par, main).set_index('eps').loc[e]
            cell += (f'{100 * r["shift"]:+.1f} +- {100 * r.mc_error:.1f} % ({r["shift"] / r.error:+.2f})' + ('' if r.valid else '!')).rjust(26)
        lines.append(f'{100 * e:+5.0f}%{"*" if e in (LOW, HIGH) else " "}{change:>14s}' + cell)
    if not tab.valid.all():
        lines += ['!: the fit found no minimum, do not use this number.']
    lines += ['', 'K_L per event: the change of the mean number of K_L of the BB events in the SR selection. +-: finite MC statistics.', '',
              'What the measurements say about eps (docs/PART_C_KL.md, section 8):',
              '  B -> K0 X, PDG (64 +- 4 %, MC 75 %)            -16 +- 5 %',
              '  D -> K_S X, BESIII 2023                        -2 % (D0), +8 % (D+)',
              '  Belle II B+ -> K+ nu nu, D -> K_L X weight     +30 +- 10 % (+41 to +50 % if read as a rate)',
              '', 'In it: the yields and shapes of all components, in the SR, the D* veto region, the D_M sidebands and the control regions.',
              'Not in it: the detector response to a K_L (data have 17 +- 9 % fewer calorimeter deposits from K_L than the MC, arXiv:2311.14647, which acts',
              'like more unseen K_L), other momenta of the K_L, and K_S, whose rate would change together with that of K_L.',
              'One factor for the K_L of all sources: good for a test of the sensitivity, not a correction.',
              'The fake D shape from the sidebands is an estimate: its errors and correlations are those of the present fit.']
    _mono(fig, 0.05, 0.87, '\n'.join(lines), 8.5)
    return fig


def page_shifts(tab):
    fig = _page('Shift of the results against ε', 'Shift divided by the expected total error of the result. Gray: up to a third of the error; a systematic of that size would raise the '
                'total error by 5 %. Dotted: the range of ε that the measurements allow.' + ('' if tab.valid.all() else ' Black cross: no minimum found.'))
    keys = shown(tab)
    axes = fig.subplots(1, len(keys), sharey=True, squeeze=False, gridspec_kw=dict(left=0.07, right=0.98, bottom=0.2, top=0.83, wspace=0.08))[0]
    for ax, (stage, par) in zip(axes, keys):
        ax.axhspan(-1 / 3, 1 / 3, color='#ececec', lw=0)
        ax.axhline(0, color=MUTED, lw=0.8)
        for x in (LOW, HIGH):
            ax.axvline(100 * x, color=MUTED, lw=1, ls=':')
        for lab, var, color, ls in LINES:
            q = rows_of(tab, stage, par, var)
            if len(q):
                x, y = np.append(q.eps, 0.0), np.append(q['shift'] / q.error, 0.0)
                o = np.argsort(x)
                ax.plot(100 * x[o], y[o], 'o', ms=4, color=color, ls=ls, lw=2, label=lab)
                bad = q[~q.valid.astype(bool)]
                ax.plot(100 * bad.eps, bad['shift'] / bad.error, 'x', ms=11, mew=2, color=INK)
        ax.set_title(f'{RESULT[stage, par]} (error {100 * q.error.iloc[0]:.1f} %)', fontsize=9.5, color=INK)
        ax.set_xlabel('ε [%]', fontsize=9)
        ax.grid(axis='y', color=GRID, lw=0.5)
        _clean(ax)
    axes[0].set_ylabel('shift / expected total error', fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower left', bbox_to_anchor=(0.06, 0.03), ncol=2, fontsize=8.5, frameon=False)
    return fig


def page_parts(tab, main, eps):
    fig = _page(f'Where the shift comes from, ε = {100 * eps:+.0f} %', 'Main variant. The shift when only this component of the pseudo-data has the K_L weight, to first order (total of the full '
                f'fit in the title). BBbar tuning: the change of the templates by the new fit of the control regions.')
    keys = shown(tab)
    axes = fig.subplots(1, len(keys), sharey=True, squeeze=False, gridspec_kw=dict(left=0.17, right=0.97, bottom=0.1, top=0.82, wspace=0.08))[0]
    cols = [c for c in tab if c.startswith('from ')]
    for ax, (stage, par) in zip(axes, keys):
        r = rows_of(tab, stage, par, main).set_index('eps').loc[eps]
        v = [100 * r['linear']] + [100 * r[c] for c in cols]
        top = max(np.abs(v).max(), 1e-9)
        ax.barh(['sum'] + [c[5:] for c in cols], v, height=0.6, color=[INK] + ['#257de0'] * len(cols))
        for i, x in enumerate(v):
            ax.text(x + (0.03 if x >= 0 else -0.03) * top, i, f'{x:+.1f}', va='center', ha='left' if x >= 0 else 'right', fontsize=8, color=INK)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_xlim(-1.3 * top, 1.3 * top)
        ax.set_title(f'{RESULT[stage, par]}: {100 * r["shift"]:+.1f} %', fontsize=9.5, color=INK)
        ax.set_xlabel('shift [%]', fontsize=9)
        _clean(ax)
        ax.tick_params(axis='y', length=0, labelsize=8.5)
    axes[0].invert_yaxis()
    return fig


def page_numbers(nkl):
    fig = _page('Mean number of $K_L$ per event in the MC', 'e and μ together, with the weights of the SR fit. nMC_K_L counts all K_L of the event, also those made in the detector.')
    names = [c for c in list(ks.GROUPS) + ['all', ks.ALL_QQ] if (nkl.component == c).any()]
    t = nkl[nkl.component.isin(names)].pivot(index='component', columns='region')
    cells = [[f'{t["mean"].loc[c, r]:.2f}  ({100 * t["n=0"].loc[c, r]:.0f} %)' if r in t['mean'] and np.isfinite(t['mean'].loc[c, r]) else '–' for r, _ in REGIONS]
             for c in names]
    ax = fig.add_axes([0.24, 0.3, 0.7, 0.5])
    _table(ax, cells, names, [lab for _, lab in REGIONS], size=9)
    fig.text(0.24, 0.25, 'In brackets: events without a K_L.', fontsize=9, color=MUTED)
    return fig


def merge_20(h, w2, limit=0.2):
    """Groups of neighboring bins with a statistical error of at most `limit` each (MERGE-20); what is left joins the last."""
    out, cur = [], []
    for i in range(len(h)):
        cur.append(i)
        if h[cur].sum() > 0 and np.sqrt(w2[cur].sum()) <= limit * h[cur].sum():
            out.append(cur)
            cur = []
    if cur and out:
        out[-1] = out[-1] + cur
    return out


def page_shapes(sr, info, channel, eps):
    """Weighted over unweighted MissM2 shape per region and group of components."""
    fig = _page(f'$M^2_{{miss}}$ with ε = {100 * eps:+.0f} % over the unweighted MC, {rp.CH[channel]}', 'Every line keeps its own yield, so only the shape changes. '
                'Neighboring bins are joined until the statistical error of the MC is at most 20 %. All continuum events: fake D included, as in off-resonance data.')
    axes = fig.subplots(2, 2, gridspec_kw=dict(left=0.07, right=0.98, bottom=0.12, top=0.86, hspace=0.32, wspace=0.14))
    x_k = (1 + eps) ** np.arange(ks.KMAX + 1)
    win = info['terms'][bio.term_name('SR', 'win', channel)]['edges'][0]
    for ax, (region, lab) in zip(axes.flat, REGIONS):
        t = f'{region}_{channel}'
        e = np.asarray(info['terms'][t]['edges'][0] if t in info['terms'] else win)
        allc = [k.split('|')[1] for k in sr if k.startswith(f'{t}|') and k.endswith('|n')]
        for name, color in COMPS + (('all', INK),):
            if name == ks.ALL_QQ:
                keys = [(f'{t}|{c}|n' + q, f'{t}|{c}|w2' + q) for c in allc for q in (('',) if c == ks.QQ else ('_qq',))]
            else:
                keys = [(f'{t}|{c}|n', f'{t}|{c}|w2') for c in (allc if name == 'all' else ks.GROUPS[name])]
            keys = [x for x in keys if x[0] in sr]
            if not keys:
                continue
            h, w2 = (sum(sr[x[i]].sum(axis=2) for x in keys) for i in (0, 1))
            g = merge_20(h.sum(axis=0), w2.sum(axis=0))
            if not g:
                continue
            n0 = np.array([h[:, i].sum() for i in g])
            n1 = np.array([x_k @ h[:, i].sum(axis=1) for i in g])
            ax.stairs(n1 / n0 * n0.sum() / n1.sum(), np.append(e[[i[0] for i in g]], e[-1]), baseline=None, color=color, lw=2.4 if name == 'all' else 1.6, label=name)
        ax.axhline(1, color=MUTED, lw=0.8)
        ax.set_title(lab, fontsize=9.5, color=INK)
        ax.set_xlabel(rp.AXIS[0], fontsize=8.5)
        ax.set_ylabel('weighted / unweighted', fontsize=8.5)
        ax.grid(axis='y', color=GRID, lw=0.5)
        _clean(ax)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=6, fontsize=8.5, frameon=False)
    return fig


def page_tuning(moved, meta_cr):
    fig = _page('BBbar tuning: how far the parameters move', 'Shift of the tuned parameters divided by their error, when the control-region data have the K_L change of the main variant. '
                f'Held at its limit: {", ".join(meta_cr["held"]) or "none"}. Right: the linear response against a full fit of the control regions.')
    ax = fig.add_axes([0.2, 0.08, 0.36, 0.76])
    q = moved.set_index('parameter')
    cols = [c for c in moved if c != 'parameter']
    for c, color in zip(cols, ('#257de0', '#f47230')):
        off = 0.18 * (1 if c == cols[0] else -1)
        ax.barh(np.arange(len(q)) + off, q[c], height=0.32, color=color, label=c)
    ax.set_yticks(np.arange(len(q)), q.index, fontsize=8)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.invert_yaxis()
    ax.set_xlabel('shift / error', fontsize=9)
    ax.legend(fontsize=8.5, frameon=False)
    _clean(ax)
    text = ['main variant, full fit against linear response,', 'largest difference in units of the error:', '']
    for c in meta_cr['checks']:
        s = dict(zip(meta_cr['fitted'], meta_cr['sigma']['refit']))
        d = {n: (c['full'][n] - c['linear'][n]) / s[n] for n in c['full']}
        n = max(d, key=lambda k: abs(d[k]))
        text.append(f'eps {100 * c["eps"]:+.0f} %: {d[n]:+.2f} ({n}; moves by {c["linear"][n] / s[n]:+.2f})')
    _mono(fig, 0.61, 0.84, '\n'.join(text), 8.5)
    return fig


def write_report(path, tab, nkl, moved, sr, info, meta_cr, meta, main, eps=HIGH):
    """The PDF; returns the number of pages."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    pages = [lambda: page_overview(tab, meta, main), lambda: page_shifts(tab), lambda: page_parts(tab, main, eps), lambda: page_numbers(nkl)]
    pages += [lambda ch=ch: page_shapes(sr, info, ch, eps) for ch in dict.fromkeys(d['channel'] for d in info['terms'].values())]
    if moved is not None:
        pages.append(lambda: page_tuning(moved, meta_cr))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with PdfPages(path) as pdf:
        for n, make in enumerate(pages):
            fig = make()
            fig.text(0.97, 0.955, str(n + 1), fontsize=8, color=MUTED, ha='right')
            pdf.savefig(fig)
            plt.close(fig)
    return len(pages)
