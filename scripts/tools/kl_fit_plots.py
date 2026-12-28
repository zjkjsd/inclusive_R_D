"""The report (PDF, US Letter) of the K_L fit to the control regions: scripts/17_KL_data_fit.py, numbers in kl_fit.py; docs/details/PART_C_KL.md,
section 4."""
import os

import numpy as np
from scipy.interpolate import CubicSpline

import kl_fit as kf
from rd_fit_plots import GRID, INK, MUTED, _clean, _mono, _page

NAME = {'Dlnu': 'main (yields and shapes)', 'own': 'shapes only'}
COLOR = {'Dlnu': '#257de0', 'own': '#f47230'}
RESULT = {('veto', 'mu_RDst'): 'R(D*) veto region alone', ('joint', 'mu_RD'): 'R(D+) both regions', ('joint', 'mu_RDst'): 'R(D*) both regions'}
VARIABLES = {'tuning': 'p*_D, p*_l and their angle (as in the BBbar tuning; without MissM2)', 'missm2': 'MissM2 x p_D_l (as in the SR fit)'}
GROUP = {'all': 'everything', 'region': 'by control region', 'D_M': 'by D_M interval', 'lepton': 'by lepton', 'source': 'by origin of the event'}
MEASURED = (('B → K⁰X, PDG', -0.16, 0.05), ('D → K_S X, BESIII', 0.03, 0.05), ('B⁺ → K⁺νν̄, Belle II', 0.30, 0.10))   # docs/details/PART_C_KL.md, section 8


def page_overview(text, meta):
    fig = _page('Part C, step C2, first try: how many $K_L$ do the control regions want?',
                f'BBbar tuning {meta["tuning"]} with one more parameter, the K_L change ε; every MC event gets the weight (1 + ε)^n, n = number of K_L. '
                f'Data: {meta["data"]}. Written {meta["date"]} by scripts/17_KL_data_fit.py.')
    _mono(fig, 0.05, 0.87, text, 8)
    return fig


def page_result(parts, scan, prof):
    fig = _page('ε from the control regions', 'Left: one ε for everything or one per part of the data (linear fit, all tuning parameters free, error bars: 1σ); gray: other '
                'measurements (section 8 of PART_C_KL.md). Right: rise of χ² in full fits at fixed ε; the dashed line is a rise of 1; cut off at 30.')
    ax, bx = fig.subplots(1, 2, gridspec_kw=dict(left=0.2, right=0.97, bottom=0.12, top=0.84, wspace=0.18, width_ratios=(1.25, 1)))
    y, ticks, names = 0.0, [], []
    for g in dict.fromkeys(parts.grouping):
        for lab in dict.fromkeys(parts[parts.grouping == g].label):
            for norm, dy in zip(kf.NORMS, (-0.14, 0.14)):
                r = parts[(parts.grouping == g) & (parts.label == lab) & (parts.norm == norm)].iloc[0]
                ax.errorbar(100 * r.value, y + dy, xerr=100 * r.error, fmt='o', ms=4.5, color=COLOR[norm], lw=1.6, label=NAME[norm] if not ticks else None)
            ticks, names, y = ticks + [y], names + [lab], y + 1
        y += 0.5
    for lab, v, e in MEASURED:
        ax.errorbar(100 * v, y, xerr=100 * e, fmt='s', ms=4, color=MUTED, lw=1.4)
        ticks, names, y = ticks + [y], names + [lab], y + 1
    ax.set_yticks(ticks, names)
    ax.invert_yaxis()
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel('ε (%)', fontsize=9, color=INK)
    ax.grid(axis='x', color=GRID, lw=0.6)
    ax.legend(fontsize=8, frameon=False, loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=2)
    for norm in dict.fromkeys(scan.norm):
        q = scan[scan.norm == norm]
        x = np.linspace(q.eps_KL.min(), q.eps_KL.max(), 400)
        low = prof[norm][3]
        bx.plot(100 * x, CubicSpline(q.eps_KL, q.chi2)(x) - low, color=COLOR[norm], lw=2, label=NAME[norm])
        bx.plot(100 * q.eps_KL, q.chi2 - low, 'o', ms=5, color=COLOR[norm])
    bx.axhline(1, color=INK, lw=0.8, ls='--')
    bx.set_ylim(0, 30)
    bx.set_xlabel('ε (%)', fontsize=9, color=INK)
    bx.set_ylabel('χ² − minimum', fontsize=9, color=INK)
    bx.grid(color=GRID, lw=0.6)
    bx.legend(fontsize=8, frameon=False, loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=2)
    for a in (ax, bx):
        _clean(a)
    return fig


def page_terms(scan):
    fig = _page('Which part of the data prefers which ε', 'Change of χ² of every histogram of the tuning against ε = 0, in the full fits of the main variant (all parameters fitted '
                'again at every ε). Negative: the histogram is described better.')
    q = scan[scan.norm == kf.NORMS[0]].set_index('eps_KL')
    cols = [c for c in q if c.startswith('term ')]
    ax = fig.subplots(gridspec_kw=dict(left=0.28, right=0.96, bottom=0.12, top=0.84))
    use = [(e, c) for e, c in ((-0.1, '#f47230'), (0.1, '#257de0')) if e in q.index]
    for (e, c), dy in zip(use, (-0.2, 0.2)):
        ax.barh(np.arange(len(cols)) + dy, q.loc[e, cols].to_numpy(float) - q.loc[0.0, cols].to_numpy(float), height=0.36, color=c, label=f'ε = {100 * e:+.0f} %')
    ax.set_yticks(range(len(cols)), [c[5:] for c in cols])
    ax.invert_yaxis()
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel('change of χ²', fontsize=9, color=INK)
    ax.grid(axis='x', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, frameon=False, loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=2)
    _clean(ax)
    return fig


def write_report(path, text, meta, parts, scan, prof):
    """The PDF; returns the number of pages."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    pages = [lambda: page_overview(text, meta), lambda: page_result(parts, scan, prof), lambda: page_terms(scan)]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with PdfPages(path) as pdf:
        for n, make in enumerate(pages):
            fig = make()
            fig.text(0.97, 0.955, str(n + 1), fontsize=8, color=MUTED, ha='right')
            pdf.savefig(fig)
            plt.close(fig)
    return len(pages)
