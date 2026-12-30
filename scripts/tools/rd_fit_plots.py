"""The report (PDF, US Letter) of the fit of R(D*) and R(D+): scripts/15_RD_fit.py, model in rd_fit.py; docs/details/BBBAR_FIT.md, section 7.5.

write_cabinetry(...) makes a second PDF with the standard figures of cabinetry (modifier_grid, data_mc, pulls, correlation_matrix).

Pages of the report: overview with contents; samples and yields; templates; then for every stage: which modifier acts on which sample, the effect of
each constrained parameter, fit result, shape of the fake D, pulls and impacts, correlation matrix, projections. write_report(...) makes the file;
everything it shows is computed in stage_info."""
import os
import textwrap

import numpy as np
import pandas as pd

import bbbar_io as bio
import bbbar_templates as btp
import rd_fit as rf

PAGE = (11, 8.5)
INK, MUTED, GRID = '#191919', '#666666', '#d9d9d9'
E_MU = {'e': '#257de0', 'mu': '#f47230'}
CH = {'e': 'e', 'mu': 'μ'}
POI = {'mu_RD': '$R(D^+)$', 'mu_RDst': r'$R(D^\ast)$'}
STAGE = {'veto': r'Step 1, $D^\ast$ veto region alone', 'full': r'Step 2 (cross-check), no $\Delta M$ split',
         'joint': r'Step 3, SR and $D^\ast$ veto region together'}
REGION = {'SR': 'SR', btp.VETO: r'$D^\ast$ veto region', rf.FULL: r'SR + $D^\ast$ veto region'}
CUT = {'SR': ', without the D* veto region', btp.VETO: ' and 0.135 < dM < 0.145', rf.FULL: ', no cut on dM'}
# stack from bottom to top; the colors are the fixed order of a palette checked for color-blind readers (neighbors stay apart)
STACK = [('comb + hadB', btp.COMPONENTS, '#257de0'), ('fake D', ('bkg_fakeD',), '#f47230'),
         ('fake lepton, fake tracks, continuum', ('bkg_fakeL', 'bkg_fakeTracks', 'bkg_continuum'), '#00b894'),
         (r'$D^{\ast\ast}\ell\nu$, gap, $D^{\ast\ast}\tau\nu$', (btp.DSS_NARROW, btp.DSS_BROAD, btp.GAP, rf.DSSTAU), '#f2a600'),
         (r'$D\ell\nu$', (r'$D\ell\nu$',), '#ee7fac'), (r'$D^\ast\ell\nu$', (r'$D^\ast\ell\nu$',), '#008a17'),
         (r'$D^\ast\tau\nu$', (r'$D^\ast\tau\nu$',), '#6a4ce2'), (r'$D\tau\nu$', (r'$D\tau\nu$',), '#ec4647')]
AXIS = (r'$M^2_{miss}$ [GeV$^2$]', r'$|p^\ast_D| + |p^\ast_\ell|$ [GeV]')
BB_SHAPES = 'BB shapes'                             # one column for all histosys of the BBbar model
TAU_SLICE = (3.0, 2.3)                              # MissM2 above, p_D_l below: where the tau modes are strongest


def term_title(info, t):
    d = info['terms'][t]
    return f'{REGION[d["region"]]}, $D_M$ {"window" if d["interval"] == "win" else "sidebands"}, {CH[d["channel"]]}'


# ------------------------------------------------------------------------------------------------
# numbers
# ------------------------------------------------------------------------------------------------
def sample_table(channels):
    """One row per region, sample and modifier: type and size at +-1 sigma (relative change of the yield; shape: half the summed
    change of the bins for histosys)."""
    rows = []
    for c in channels:
        for s in c['samples']:
            y = sum(s['data'])
            for m in s['modifiers']:
                d = m['data']
                up = dn = shape = np.nan
                if m['type'] == 'normsys':
                    up, dn = d['hi'] - 1, d['lo'] - 1
                elif m['type'] == 'histosys':
                    hi, nom = np.array(d['hi_data']), np.array(s['data'])
                    up, dn, shape = hi.sum() / y - 1, sum(d['lo_data']) / y - 1, 0.5 * np.abs(hi - nom).sum() / y
                rows.append(dict(region=c['name'], sample=s['name'], yield_=y, modifier=m['name'], type=m['type'], up=up, down=dn, shape=shape))
    return pd.DataFrame(rows).rename(columns={'yield_': 'yield'})


def stage_info(arrays, info, stage, qq_width, channels, groups, model, fit, data=None):
    """What the pages of a stage need. channels, groups: of build_spec. The projections use the template bins (the fit's merged bins do
    not line up), with the parameters of the fit; data: {term: counts in the template bins}, default the expectation (Asimov)."""
    fine = rf.Model(rf.build_spec(arrays, info, stage, qq_width, min_events=0)[0])
    lam, by_bin = fine.expected(fine.start), fine.jacobian(fine.start)
    J = np.zeros((len(model.names), len(lam)))
    J[~model.shape] = by_bin[~fine.shape]
    for t, k in fine.shape_bins.items():                        # a factor of the fake D acts on all template bins of its fit bin
        cols = np.arange(len(lam))[fine.slices[t]]
        J[model.shape_bins[t][groups[t].ravel()], cols] = by_bin[k, cols]
    err = np.sqrt(np.diag(fit['cov']))
    return dict(stage=stage, groups=groups, channels=channels, model=model, fit=fit, err=err, corr=fit['cov'] / np.outer(err, err), fine=fine, lam=lam, J=J,
                fit_lam=model.expected(model.start), fit_J=model.jacobian(model.start),
                samples=sample_table(channels), data={t: lam[fine.slices[t]] for t in fine.order} if data is None else data)


def band(st, t, keep, bins='fine'):
    """(expected, prefit error, postfit error) of sums of bins of a term: keep (n_sums, n_bins) of 0 and 1; bins: 'fine' = the
    template bins, 'fit' = the bins of the fit.
    Prefit: the constrained parameters at their widths and the MC statistics. Postfit: the covariance of the fit with the MC factors
    g fitted too: for given parameters g lam lies between the data (error^2 lam) and lam (error^2 v = (lam delta)^2), so it moves with
    lam by 1 / (1 + lam delta^2) and keeps the error^2 lam v / (lam + v)."""
    m, lam, J = (st['fine'], st['lam'], st['J']) if bins == 'fine' else (st['model'], st['fit_lam'], st['fit_J'])
    free = st['model'].free
    s = m.slices[t]
    lam, J, delta = lam[s], J[:, s], m.delta[s]
    A = J @ keep.T
    pre = (A[~free] ** 2).sum(axis=0) + keep @ (lam * delta) ** 2
    follow = 1 / (1 + lam * delta ** 2)
    A = (J * follow) @ keep.T
    post = np.einsum('ik,ij,jk->k', A, st['fit']['cov'], A) + keep @ ((lam * delta) ** 2 * follow)
    return keep @ lam, np.sqrt(pre), np.sqrt(np.clip(post, 0, None))


def impacts(st, poi):
    """Shift of a result (relative) when a parameter is held one error (after the fit) above its fitted value and all others are
    fitted again; from the covariance."""
    return st['fit']['cov'][st['model'].index(poi)] / st['err']


# ------------------------------------------------------------------------------------------------
# pages
# ------------------------------------------------------------------------------------------------
def _page(title, note=None):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=PAGE)
    fig.text(0.05, 0.955, title, fontsize=14, color=INK, weight='bold', va='center')
    if note:
        fig.text(0.05, 0.93, textwrap.fill(note, 185), fontsize=8, color=MUTED, va='top')
    return fig


def _mono(fig, x, y, text, size=8):
    fig.text(x, y, text, family='monospace', fontsize=size, va='top', color=INK)


def _clean(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=7, colors=INK)


def _table(ax, cells, rows, cols, size=6.5, shade=None):
    """A table with rotated column heads; cells: list of lists of strings, shade: same shape of colors or None."""
    n, k = len(rows), len(cols)
    ax.set_xlim(0, k)
    ax.set_ylim(n, 0)
    for i in range(n):
        for j in range(k):
            if shade is not None and shade[i][j]:
                ax.fill_between([j, j + 1], i, i + 1, color=shade[i][j], lw=0)
            ax.text(j + 0.5, i + 0.5, cells[i][j], ha='center', va='center', fontsize=size, color=INK)
    ax.set_yticks(np.arange(n) + 0.5, rows, fontsize=size + 0.5)
    ax.set_xticks(np.arange(k) + 0.5, cols, fontsize=size + 0.5, rotation=40, ha='left')
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for i in range(n + 1):
        ax.axhline(i, color=GRID, lw=0.4)
    for s in ax.spines.values():
        s.set_visible(False)


def page_overview(meta, info, stages, contents):
    fig = _page('Fit of $R(D^\\ast)$ and $R(D^+)$: setup and results on Asimov data',
                f'Asimov data only: the "data" are the expected events of the model itself; no data of the SR or the D* veto region are read. '
                f'Templates: {meta.get("templates", "?")}. Written {meta["date"]} by scripts/15_RD_fit.py.')
    y = 0.885
    for stage, st in stages.items():
        m = st['model']
        fig.text(0.05, y, STAGE[stage], fontsize=10.5, weight='bold', color=INK, va='top')
        lines = [f'{len(m.order)} channels, {len(m.delta)} bins, {int((m.free & ~m.shape).sum())} free and {int((~m.free).sum())} constrained parameters, '
                 'one MC-statistics', f'factor per bin; fake D: {int(m.shape.sum())} free factors, one per bin, shared by window and sidebands']
        for n in rf.RESULT[stage]:
            i = m.index(n)
            lines.append(f'{POI[n]} = {rf.R_SM[n] * st["fit"]["value"][i]:.3f} $\\pm$ {rf.R_SM[n] * st["err"][i]:.3f}  '
                         f'({100 * st["err"][i] / st["fit"]["value"][i]:.1f} %)')
        for k, line in enumerate(lines):
            fig.text(0.06, y - 0.028 - 0.022 * k, line, fontsize=9, color=INK, va='top')
        y -= 0.05 + 0.022 * len(lines)
    fig.text(0.05, y - 0.01, 'Regions', fontsize=10.5, weight='bold', va='top')
    rows = []
    for t in dict.fromkeys(t for st in stages.values() for t in st['model'].order):
        d = info['terms'][t]
        st = next(s for s in stages.values() if t in s['model'].order)
        sl = st['model'].slices[t]
        rows.append((t, d.get('cut', '') + CUT[d['region']],
                     ' x '.join(str(len(e) - 1) for e in d['edges']), str(sl.stop - sl.start), f'{st["lam"][st["fine"].slices[t]].sum():,.0f}'))
    w = [max(len(r[k]) for r in rows + [('region', 'cut', 'template bins', 'fit bins', 'events')]) for k in range(5)]
    _mono(fig, 0.06, y - 0.04, '\n'.join('  '.join(x.ljust(n) if k < 2 else x.rjust(n) for k, (x, n) in enumerate(zip(r, w)))
                                         for r in [('region', 'cut', 'template bins', 'fit bins', 'events')] + rows), 7.5)
    y -= 0.075 + 0.0165 * (len(rows) + 1)
    fig.text(0.05, y, 'Sizes of the uncertainties set by hand', fontsize=10.5, weight='bold', va='top')
    sizes = {'random_pi0': 'random slow pi0 into the D* veto region (chosen by Claude, to be settled)',
             'slow_pi0_eff': 'slow pi0 efficiency of a real D* (chosen by Claude, to be settled)', 'fakeL_size': 'fake leptons (chosen by Claude, to be settled)',
             'Dsstaunu_size': 'D** tau nu (chosen by Claude, to be settled)', 'fakeTracks_size': 'fake tracks (user 2026-12-03)',
             'fakeD_slope': 'fake D, slopes of the ratio window / sidebands in MissM2 and p_D_l (user 2026-12-28)',
             'RD_SM': 'R(D+) in step 1: error of the SM value (user, BBbar model)',
             'RDst_WA': f'R(D*) in step 2: error of the world average, {rf.RDST_WA[0]:.3f} +- {rf.RDST_WA[1]} (HFLAV ICHEP 2026)'}
    text = [f'{100 * rf.SIZES[k]:5.1f} %  {v}' for k, v in sizes.items()]
    text += [f'{100 * v:5.1f} %  continuum yield, {CH[c]} (script 5a, off-resonance)' for c, v in meta['qq_width'].items()]
    text += [f'{100 * btp.DSS_NARROW_SIZE:5.1f} %  narrow D** l nu (b10-dss-size)', f' ×÷ {btp.BROAD_GAP_FACTOR:.2f}  broad D** l nu + gap (b10-dss-size)']
    _mono(fig, 0.06, y - 0.03, '\n'.join(text), 7.5)
    fig.text(0.66, 0.885, 'Contents', fontsize=10.5, weight='bold', va='top')
    for k, (title, p) in enumerate(contents):
        fig.text(0.665, 0.857 - min(0.0205, 0.83 / len(contents)) * k, f'{p:3d}   {title}', fontsize=8, va='top', color=INK)
    return fig


def page_samples(arrays, info, stages):
    """Yields of every sample in every region (the last stage has all regions)."""
    st = list(stages.values())[-1]
    fig = _page('Samples and expected events', 'One row per pyhf sample. "_Dtaunu" and "_Dsttaunu" are the parts of a background whose D or lepton comes '
                'from B → Dτν or B → D*τν: they are samples of their own because they follow R(D⁺) and R(D*). In % of the region in brackets.')
    y = st['samples'].drop_duplicates(['region', 'sample']).pivot(index='sample', columns='region', values='yield').reindex(columns=st['model'].order)
    order = [s for s in dict.fromkeys(st['samples']['sample'])]
    first = [c for c in list(btp.SIGNAL_PARTS) if c in order]
    order = first + [s for s in order if s not in first]
    y = y.loc[order]
    tot = y.sum()
    cells = [['–' if np.isnan(v) else f'{v:,.0f}  ({100 * v / tot[t]:.1f})' for t, v in y.loc[s].items()] for s in order] + [[f'{v:,.0f}' for v in tot]]
    ax = fig.add_axes([0.24, 0.05, 0.72, 0.76])
    _table(ax, cells, order + ['all'], list(y.columns), size=7.5)
    return fig


def pages_templates(arrays, info, stages):
    """(title, function) per region: one map per component, and the bins of the fit."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    blue = LinearSegmentedColormap.from_list('b', ['#ffffff', '#cce3fd', '#6aabf1', '#257de0', '#0e3d7e'])
    comps = list(info['other_components']) + list(info['components'])
    st = list(stages.values())[-1]
    out = []

    def draw(ax, t, h, title):
        e = [np.asarray(x) for x in info['terms'][t]['edges']]
        ax.pcolormesh(e[0], e[1], h.T, cmap=blue, vmin=0, vmax=h.max() or 1, rasterized=True)
        ax.set_title(title, fontsize=7.5, color=INK)
        ax.tick_params(labelsize=6)

    def one(t):
        fig = _page(f'Templates: {term_title(info, t)}', 'Expected events per bin with the weights of the fit; every map has its own color scale (white = 0, '
                    'dark = its largest bin). Bottom right: the bins of the fit, the same for all regions of the channel, neighbors joined until every window has 10 expected events and the sidebands 10 fake D.')
        axes = fig.subplots(4, 4, gridspec_kw=dict(left=0.06, right=0.97, bottom=0.07, top=0.86, hspace=0.45, wspace=0.25))
        have = [c for c in comps if f'{t}|{c}|weights|none' in arrays]
        maps = [(c, btp.template(arrays, t, c)[0]) for c in have] + [('all', sum(btp.template(arrays, t, c)[0] for c in have))]
        for ax, (name, h) in zip(axes.flat, maps):
            draw(ax, t, h, f'{name}: {h.sum():,.0f}')
        ax, e = axes.flat[len(maps)], [np.asarray(x) for x in info['terms'][t]['edges']]
        g = st['groups'][t]
        n = np.bincount(g.ravel(), maps[-1][1].ravel())
        ax.pcolormesh(e[0], e[1], ((np.arange(g.max() + 1) * 7) % 5)[g].T, cmap='Greys', vmin=-1, vmax=9, rasterized=True)
        ax.set_title(f'fit bins: {len(n)}', fontsize=7.5)
        ax.tick_params(labelsize=6)
        for ax in axes.flat[len(maps) + 1:]:
            ax.axis('off')
        for ax in axes[-1]:
            ax.set_xlabel(AXIS[0], fontsize=7)
        for ax in axes[:, 0]:
            ax.set_ylabel(AXIS[1], fontsize=7)
        return fig

    def parts(region):
        fig = _page(f'Templates: τ parts of the backgrounds, {"$D^*$ veto region" if region == btp.VETO else "SR window"}',
                    'The candidates of a background whose D or lepton comes from B → Dτν or B → D*τν. They follow R(D⁺) and R(D*) in the fit.')
        axes = fig.subplots(4, 4, gridspec_kw=dict(left=0.06, right=0.97, bottom=0.07, top=0.86, hspace=0.45, wspace=0.25))
        for i, c in enumerate(btp.SPLIT):
            for j, (part, ch) in enumerate((p, ch) for p in btp.FOLLOW for ch in CH):
                ax, t = axes[i, j], bio.term_name(region, 'win', ch)
                name = f'{c}_{part}'
                try:
                    h = btp.template(arrays, t, name)[0]
                except KeyError:
                    ax.axis('off')
                    continue
                draw(ax, t, h, f'{name}, {CH[ch]}: {h.sum():,.0f}')
        return fig
    for t in st['model'].order:
        out.append((f'Templates: {t}', lambda t=t: one(t)))
    for region in dict.fromkeys(info['terms'][t]['region'] for t in st['model'].order if info['terms'][t]['interval'] == 'win'):
        out.append((f'Templates: τ parts, {region}', lambda r=region: parts(r)))
    return out


def page_modifiers(info, st, region, kind):
    """Which modifier acts on which sample in the e and mu channel of a region."""
    terms = [t for t in st['model'].order if (info['terms'][t]['region'], info['terms'][t]['interval']) == (region, kind)]
    tab = st['samples'][st['samples'].region.isin(terms)].copy()
    bb = tab.modifier.isin(info['nps'])
    n_bb = tab[bb].modifier.nunique()
    tab.loc[bb, 'modifier'] = BB_SHAPES
    chs = [info['terms'][t]['channel'] for t in terms]
    for ch in chs:                                              # one column for the e and mu parameter
        tab['modifier'] = tab.modifier.str.replace(f'_{ch}$', ' (e, μ)', regex=True) if len(chs) > 1 else tab.modifier
    tab.loc[tab.type == 'staterror', 'modifier'] = 'staterror'
    rank = {'normfactor': 0, 'shapefactor': 1, 'histosys': 2, 'normsys': 3, 'staterror': 4}
    cols = sorted(tab.modifier.unique(), key=lambda n: rank[tab[tab.modifier == n].type.iloc[0]])
    samples = list(dict.fromkeys(tab['sample']))
    color = {'normfactor': '#fbd9c6', 'shapefactor': '#fbd9c6', 'histosys': '#cce3fd', 'normsys': '#e9e9e9', 'staterror': '#ffffff'}

    def cell(s, n):
        x = tab[(tab['sample'] == s) & (tab.modifier == n)]
        if not len(x):
            return '', None
        kind_ = x.type.iloc[0]
        if kind_ == 'normfactor':
            return 'free', color[kind_]
        if kind_ == 'shapefactor':
            return 'free/bin', color[kind_]
        if kind_ == 'staterror':
            return 'per bin', None
        if n == BB_SHAPES:
            return f'{x.modifier.size // x.region.nunique()} shapes', color[kind_]
        if kind_ == 'histosys':
            return '/'.join(dict.fromkeys(f'{100 * v:.1f}' for v in x.groupby('region', sort=False)['shape'].first())) + ' %', color[kind_]
        r = x.groupby('region', sort=False)[['up', 'down']].first()
        if abs((1 + r.up.iloc[0]) * (1 + r.down.iloc[0]) - 1) < 1e-9:
            return f'×÷ {1 + r.up.iloc[0]:.2f}', color[kind_]
        return '/'.join(dict.fromkeys(f'{100 * v:+.1f}'.replace('.0', '') for v in r.up)) + ' %', color[kind_]
    data = [[cell(s, n) for n in cols] for s in samples]
    fig = _page(f'{STAGE[st["stage"]]}: modifiers in the {REGION[region]}, $D_M$ {"window" if kind == "win" else "sidebands"}',
                f'free: normfactor without a constraint (several on one sample multiply); free/bin: one free factor per bin, shared by the regions of the channel. Gray: normsys, change of the yield at +1σ. Blue: histosys; "{BB_SHAPES}" are '
                f'the {n_bb} shape parameters of the BBbar model, for the others the number is half the summed change of the bins. ×÷: log-normal factor. Two numbers: e/μ.')
    ax = fig.add_axes([0.21, 0.03, 0.75, 0.73])
    _table(ax, [[c[0] for c in r] for r in data], samples, cols, size=6, shade=[[c[1] for c in r] for r in data])
    return fig


def page_effects(info, st, axis):
    """Relative change of all expected events per bin for +1 sigma of every constrained parameter."""
    from matplotlib.lines import Line2D
    region = rf.STAGES[st['stage']][0]
    terms = [t for t in st['fine'].order if (info['terms'][t]['region'], info['terms'][t]['interval']) == region]
    m = st['fine']
    names = [n for n, f in zip(st['model'].names, st['model'].free) if not f]
    fig = _page(f'{STAGE[st["stage"]]}: effect of every constrained parameter, {"$M^2_{miss}$" if axis == 0 else "$|p^*_D| + |p^*_l|$"}',
                'Change of the sum of all samples in the window at +1σ (before the fit), in % of the expected events per bin. The vertical scales differ. '
                'Bins with fewer than 10 expected events are left out.')
    k = 6
    rows = int(np.ceil(len(names) / k))
    axes = fig.subplots(rows, k, squeeze=False, sharex=True, gridspec_kw=dict(left=0.05, right=0.98, bottom=0.08, top=0.85, hspace=0.5, wspace=0.35))
    for ax, n in zip(axes.flat, names):
        top = 0.5
        for t in terms:
            e = [np.asarray(x) for x in info['terms'][t]['edges']]
            shape = tuple(len(x) - 1 for x in e)
            lam = st['lam'][m.slices[t]].reshape(shape).sum(axis=1 - axis)
            d = st['J'][st['model'].index(n), m.slices[t]].reshape(shape).sum(axis=1 - axis)
            r = np.where(lam >= rf.MIN_EVENTS, 100 * d / np.maximum(lam, 1e-9), np.nan)
            ax.stairs(r, e[axis], color=E_MU[info['terms'][t]['channel']], lw=1.3, baseline=None, label=CH[info['terms'][t]['channel']])
            top = max(top, 1.15 * np.nanmax(np.abs(r)))
        ax.axhline(0, color=MUTED, lw=0.5)
        ax.set_ylim(-top, top)
        ax.set_title(n, fontsize=7, color=INK)
        _clean(ax)
        ax.tick_params(labelsize=6)
    for ax in axes.flat[len(names):]:
        ax.axis('off')
    for ax in axes[:, 0]:
        ax.set_ylabel('change [%]', fontsize=7)
    fig.text(0.5, 0.025, f'{AXIS[axis]}, {REGION[region[0]]}, $D_M$ window', ha='center', fontsize=9)
    lines = [Line2D([], [], color=E_MU[info['terms'][t]['channel']], lw=1.6, label=CH[info['terms'][t]['channel']]) for t in terms]
    fig.legend(handles=lines, loc='lower right', bbox_to_anchor=(0.98, 0.012), ncol=2, fontsize=9, frameon=False)
    return fig


def page_result(st, budget, shifted):
    """Numbers of the fit, what the error is made of, the tests with other true values."""
    m, r = st['model'], st['fit']
    names = rf.RESULT[st['stage']]
    fig = _page(f'{STAGE[st["stage"]]}: fit result',
                'Fit of the Asimov data (errors from the Fisher matrix at the minimum). The parameters start at their nominal values, so the values are the input; the errors '
                'are the result. A part of the error = what the total loses in quadrature when its parameters are held; the parts are correlated and do not add up.')
    text = [f'minimum {"valid" if r["valid"] else "NOT VALID"}, -ln L = {abs(round(r["nll"], 4)):.4f} above a perfect fit', '',
            f'{"free parameter":16s}{"value":>8s}{"error":>8s}   meaning']
    meaning = {'mu_RD': 'R(D+) / 0.296', 'mu_RDst': 'R(D*) / 0.254', 'mu_Dlnu': 'D l nu yield / MC', 'mu_Dstlnu': 'D* l nu yield / MC'}
    text += [f'{n:16s}{r["value"][m.index(n)]:8.3f}{st["err"][m.index(n)]:8.3f}   {meaning.get(n, "")}' for n, f in zip(m.names, m.free & ~m.shape) if f]
    text += [f'fake D: {int(m.shape.sum())} factors, one per bin (next page)']
    _mono(fig, 0.05, 0.87, '\n'.join(text), 8.5)
    tests = ['Asimov data with another true value, fitted', 'with the nominal model, and with the tau parts of', 'the backgrounds held at the SM rate:', '',
             f'{"parameter":10s}{"true":>6s}{"fitted":>8s}{"error":>7s}  {"tau parts":s}']
    last = None
    for s in shifted:
        if last not in (None, (s['shifted'], s['model'])):
            tests.append('')
        last = (s['shifted'], s['model'])
        tests.append(f'{s["parameter"]:10s}{s["truth"]:6.2f}{s["value"]:8.3f}{s["error"]:7.3f}  {"follow" if s["model"] == "nominal" else "held"}'
                     + ('' if s['valid'] else '  NOT VALID'))
    if st['stage'] == 'full':
        tests += ['', f'Last line: true R(D*) = {rf.RDST_WA[0]:.3f} (world average) while', f'the constraint stays at {rf.R_SM["mu_RDst"]} +- {rf.RDST_WA[1]}. In the fit of the',
                  'data the constraint is centered at the world average.']
    _mono(fig, 0.60, 0.87, '\n'.join(tests), 8.5)
    axes = fig.subplots(1, len(names), squeeze=False, gridspec_kw=dict(left=0.27, right=0.95, bottom=0.08, top=0.50, wspace=0.12))[0]
    parts = [k for k in budget[names[0]] if k != 'total']
    top = 100 * max(b['total'] for b in budget.values())
    for ax, n in zip(axes, names):
        b = budget[n]
        lab = ['total'] + parts
        v = [100 * b[k] for k in lab]
        ax.barh(lab, v, height=0.6, color=[INK] + ['#257de0'] * len(parts))
        for i, x in enumerate(v):
            ax.text(x + 0.012 * top, i, f'{x:.1f} %', va='center', fontsize=8, color=INK)
        ax.set_xlim(0, 1.18 * top)
        ax.invert_yaxis()
        ax.set_title(f'{POI[n]}: what the expected error is made of', fontsize=9)
        ax.set_xlabel('relative error [%]', fontsize=8)
        _clean(ax)
        ax.tick_params(axis='y', labelsize=8.5, length=0, labelleft=ax is axes[0])
    return fig


def page_linked(stages, results):
    """The test of script 15 with the D l nu and D* l nu parts of the backgrounds linked to the fitted yields."""
    fig = _page(r'Test: should $D\ell\nu$ and $D^\ast\ell\nu$ inside the backgrounds follow the fitted yields?',
                'Some comb, hadB, fake D and fake lepton events contain a B → Dℓν or B → D*ℓν decay. In the fit these parts stay at the rate of the tuned BB model, because the '
                'fitted yields also take up differences of efficiency and luminosity. Test: the error of the results if they follow the fitted yields ("linked"), and the shift of the '
                'normal fit if one of the two decays is more frequent than expected everywhere, in the backgrounds too.')
    truth = next(iter(results.values()))['linked']['truth']
    cols = ['error,\nnot linked (used)', 'error,\nlinked', f'shift if Dℓν is\n{100 * (truth - 1):.0f} % more frequent', f'shift if D*ℓν is\n{100 * (truth - 1):.0f} % more frequent']
    rows, cells = [], []
    for stage in stages:
        r = results[stage]
        for n in rf.RESULT[stage]:
            rows.append(f'Step {rf.STEP[stage]}: {POI[n]}')
            cells.append([f'{100 * r["budget"][n]["total"]:.2f} %', f'{100 * r["linked"]["error"][n]:.2f} %'] +
                         [f'{100 * r["linked"]["shift"][y][n]:+.2f} %' + ('' if r['linked']['valid'] else ' (fit not valid)') for y in ('mu_Dlnu', 'mu_Dstlnu')])
    ax = fig.add_axes([0.2, 0.72 - 0.05 * len(rows), 0.7, 0.05 * len(rows)])
    _table(ax, cells, rows, cols, size=9)
    return fig


def shape_table(arrays, info, st):
    """One row per factor of the fake D: its range in MissM2 and p_D_l, the expected fake D and all events of the regions, and the error of
    the factor (relative)."""
    m, rows = st['model'], []
    for ch in dict.fromkeys(info['terms'][t]['channel'] for t in m.shape_bins):
        terms = [t for t in m.shape_bins if info['terms'][t]['channel'] == ch]
        g, e, k = st['groups'][terms[0]], info['terms'][terms[0]]['edges'], m.shape_bins[terms[0]]
        total = lambda h: np.bincount(g.ravel(), np.asarray(h, float).ravel(), len(k))
        y = {t: total(btp.template(arrays, t, 'bkg_fakeD')[0]) for t in terms}
        for b in range(len(k)):
            i, j = np.nonzero(g == b)
            rows.append(dict(channel=ch, bin=b, missm2_low=e[0][i.min()], missm2_high=e[0][i.max() + 1], p_D_l_low=e[1][j.min()],
                             p_D_l_high=e[1][j.max() + 1], **{f'fakeD_{t[:-len(ch) - 1]}': y[t][b] for t in terms},
                             **{f'all_{t[:-len(ch) - 1]}': st['fit_lam'][m.slices[t]][b] for t in terms},
                             value=st['fit']['value'][k[b]], error=st['err'][k[b]]))
    return pd.DataFrame(rows)


def page_fakeD(arrays, info, st):
    """The fake D per bin: what the sidebands give, what the MC gives (the ratio window / sidebands), the error of the factors."""
    from matplotlib.colors import LinearSegmentedColormap
    blue = LinearSegmentedColormap.from_list('b', ['#ffffff', '#cce3fd', '#6aabf1', '#257de0', '#0e3d7e'])
    both = LinearSegmentedColormap.from_list('d', ['#1757ac', '#84b9f3', '#efefef', '#f3a3a3', '#c22f30'])
    tab = shape_table(arrays, info, st)
    win, where = '_'.join(rf.STAGES[st['stage']][0]), REGION[rf.STAGES[st['stage']][0][0]]
    fig = _page(f'{STAGE[st["stage"]]}: shape of the fake D',
                'Every bin of the fit has one free factor on the fake D, the same in the window and in the sidebands. Left: expected fake D in the sidebands, which fix the factors. '
                f'Middle: the input of the MC, the ratio window ({where}) / sidebands in the bin, relative to the ratio of the whole channel (its slopes: fakeD_slope_*). Right: error of the factor after the fit.')
    chs = list(dict.fromkeys(tab.channel))
    axes = fig.subplots(len(chs), 3, squeeze=False, gridspec_kw=dict(left=0.07, right=0.97, bottom=0.08, top=0.83, hspace=0.35, wspace=0.22))
    for row, ch in zip(axes, chs):
        x = tab[tab.channel == ch]
        t = next(t for t in st['model'].shape_bins if info['terms'][t]['channel'] == ch)
        g, e = st['groups'][t], [np.asarray(v) for v in info['terms'][t]['edges']]
        sb, w = x['fakeD_SR_sb'].to_numpy(), x[f'fakeD_{win}'].to_numpy()
        ratio = 100 * (np.divide(w, sb, out=np.full(len(w), np.nan), where=sb > 0) / (w.sum() / sb.sum()) - 1)
        lim = max(np.nanpercentile(np.abs(ratio), 95), 1)
        for ax, v, title, kw in ((row[0], sb, f'fake D in the sidebands: {sb.sum():,.0f} events', dict(cmap=blue, vmin=0)),
                                 (row[1], ratio, f'ratio window / sidebands (mean {w.sum() / sb.sum():.3f}), change [%]', dict(cmap=both, vmin=-lim, vmax=lim)),
                                 (row[2], 100 * x.error.to_numpy(), 'error of the factor [%]', dict(cmap=blue, vmin=0))):
            im = ax.pcolormesh(e[0], e[1], v[g].T, rasterized=True, **kw)
            fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02).ax.tick_params(labelsize=6)
            ax.set_title(f'{CH[ch]}, {title}', fontsize=8, color=INK)
            ax.set_xlabel(AXIS[0], fontsize=7.5)
            ax.tick_params(labelsize=6.5)
        row[0].set_ylabel(AXIS[1], fontsize=7.5)
    return fig


def page_pulls(st):
    """Value and error of the constrained parameters, and the impact of every parameter on the results."""
    m, r, names = st['model'], st['fit'], rf.RESULT[st['stage']]
    imp = {n: impacts(st, n) for n in names}
    rank = [i for i in np.argsort(-np.abs(imp[names[0]])) if m.names[i] not in names and not m.shape[i]]
    bins = ', '.join(f'{100 * np.abs(imp[n][m.shape]).max():.1f} % ({POI[n]})' for n in names)
    fig = _page(f'{STAGE[st["stage"]]}: pulls and impacts',
                f'Left: fitted value and error of the constrained parameters in units of their width (gray band ±1; a short bar = measured by this fit). Right: shift of the result '
                f'when a parameter is held one error after the fit above its value and the others are fitted again. Sorted by the impact on {POI[names[0]]}. Not shown: the factors of the fake D; the largest impact of one bin is {bins}.')
    axes = fig.subplots(1, 1 + len(names), sharey=True, gridspec_kw=dict(left=0.17, right=0.97, bottom=0.07, top=0.85, wspace=0.08))
    y = np.arange(len(rank))
    axes[0].axvspan(-1, 1, color='#efefef', lw=0)
    axes[0].axvline(0, color=MUTED, lw=0.6)
    for k, i in enumerate(rank):
        if not m.free[i]:
            axes[0].errorbar(r['value'][i], k, xerr=st['err'][i], fmt='o', ms=3.5, color=INK, lw=1.4)
        else:
            axes[0].text(0, k, f'free: {r["value"][i]:.3f} ± {st["err"][i]:.3f}', ha='center', va='center', fontsize=7, color=INK,
                         bbox=dict(fc='#efefef', ec='none', pad=0.8))
    axes[0].set_xlim(-1.6, 1.6)
    axes[0].set_xlabel('(fitted − nominal) / width', fontsize=8)
    axes[0].set_yticks(y, [m.names[i] for i in rank], fontsize=7.5)
    top = 115 * max(np.abs(v[rank]).max() for v in imp.values())
    for ax, n in zip(axes[1:], names):
        ax.barh(y, 100 * imp[n][rank], height=0.55, color='#257de0')
        ax.axvline(0, color=MUTED, lw=0.6)
        ax.set_xlim(-top, top)
        ax.set_xlabel(f'shift of {POI[n]} [%]', fontsize=8)
    axes[0].set_ylim(len(rank) - 0.4, -0.6)
    for ax in axes:
        _clean(ax)
        ax.tick_params(axis='y', length=0, labelsize=7.5)
        ax.grid(axis='x', color=GRID, lw=0.4)
        ax.set_axisbelow(True)
    return fig


def page_correlation(st):
    from matplotlib.colors import LinearSegmentedColormap
    m = st['model']
    order = [i for n in ('mu_RD', 'mu_RDst') if n in m.names for i in [m.index(n)]]
    order += [i for i in np.argsort(~m.free, kind='stable') if i not in order and not m.shape[i]]
    c, names = st['corr'][np.ix_(order, order)], [m.names[i] for i in order]
    fig = _page(f'{STAGE[st["stage"]]}: correlation matrix', 'Parameters after the fit without the factors of the fake D, in %; numbers below 5 % are left out. First the results, then the other free yields, then the '
                'constrained parameters.')
    ax = fig.add_axes([0.17, 0.02, 0.76, 0.76])
    cmap = LinearSegmentedColormap.from_list('d', ['#1757ac', '#84b9f3', '#efefef', '#f3a3a3', '#c22f30'])
    im = ax.imshow(c, cmap=cmap, vmin=-1, vmax=1, aspect='auto')
    for i in range(len(c)):
        for j in range(len(c)):
            if abs(c[i, j]) >= 0.05:
                ax.text(j, i, f'{100 * c[i, j]:.0f}', ha='center', va='center', fontsize=5, color='white' if abs(c[i, j]) > 0.75 else INK)
    ax.set_yticks(range(len(c)), names, fontsize=6.5)
    ax.set_xticks(range(len(c)), names, fontsize=6.5, rotation=55, ha='left')
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    bar = fig.colorbar(im, cax=fig.add_axes([0.945, 0.02, 0.012, 0.76]))
    bar.ax.tick_params(labelsize=7)
    return fig


def page_projection(arrays, info, st, t):
    """MissM2 and p_D_l of a region: all events, and the part where the tau modes are strongest; stacked samples, Asimov data, ratio."""
    m, e = st['fine'], [np.asarray(x) for x in info['terms'][t]['edges']]
    shape = tuple(len(x) - 1 for x in e)
    # nearest bin edges to TAU_SLICE
    i0, j0 = int(np.argmin(np.abs(e[0] - TAU_SLICE[0]))), int(np.argmin(np.abs(e[1] - TAU_SLICE[1])))
    low, high = np.zeros(shape, bool), np.zeros(shape, bool)
    low[:, :j0], high[i0:, :] = True, True
    al = np.ones(shape, bool)
    panels = [(0, al, 'all events'), (1, al, 'all events'), (0, low, f'{AXIS[1].split(" [")[0]} < {e[1][j0]:.2f} GeV'),
              (1, high, f'{AXIS[0].split(" [")[0]} > {e[0][i0]:.1f} GeV$^2$')]
    note = (f'Points: Asimov data (the expectation itself, with the statistical error of real data). Bands: uncertainty of the expectation before (light) and after the fit (dark), '
            'MC statistics included. Lower row: the part of the plane where the τ modes are strongest. Lines in the ratio: the same expectation without Dτν or without D*τν '
            '(their own templates).')
    fig = _page(f'{STAGE[st["stage"]]}: {term_title(info, t)}', note)
    outer = fig.add_gridspec(2, 2, left=0.075, right=0.98, bottom=0.115, top=0.85, hspace=0.3, wspace=0.2)
    stack = {}
    for name, comps, color in STACK:
        stack[name] = sum((np.asarray(btp.template(arrays, t, c)[0], float) for c in comps if f'{t}|{c}|weights|none' in arrays), np.zeros(shape))
    data = np.asarray(st['data'][t], float).reshape(shape)
    for g, (axis, mask, title) in zip(outer, panels):
        sub = g.subgridspec(2, 1, height_ratios=[3, 1.25], hspace=0.06)
        ax = fig.add_subplot(sub[0])
        rx = fig.add_subplot(sub[1], sharex=ax)
        x, n = e[axis], shape[axis]
        idx = np.indices(shape)[axis].ravel()
        keep = np.array([(idx == k) & mask.ravel() for k in range(n)], float)
        lam, pre, post = band(st, t, keep)
        bottom = np.zeros(n)
        proj = {k: keep @ h.ravel() for k, h in stack.items()}
        for name, comps, color in STACK:
            ax.bar(x[:-1], proj[name], np.diff(x), bottom=bottom, align='edge', color=color, label=name, ec='white', lw=0.25)
            bottom = bottom + proj[name]
        d, mid = keep @ data.ravel(), 0.5 * (x[1:] + x[:-1])
        ax.errorbar(mid, d, np.sqrt(d), fmt='o', ms=2.6, lw=0.9, color=INK, label='Asimov data')
        ax.set_ylim(0, 1.15 * max((d + np.sqrt(d)).max(), 1))
        ax.set_title(title, fontsize=8.5, color=INK)
        ax.set_ylabel('events per bin', fontsize=8)
        ok = lam >= rf.MIN_EVENTS
        rel = lambda v: np.where(ok, v / np.maximum(lam, 1e-9), np.nan)
        for v, color, lab in ((pre, '#d9d9d9', 'before the fit'), (post, '#8c8c8c', 'after the fit')):
            rx.fill_between(x, np.append(1 - rel(v), np.nan), np.append(1 + rel(v), np.nan), step='post', color=color, lw=0, label=lab)
        for comp, color in ((STACK[-1][0], STACK[-1][2]), (STACK[-2][0], STACK[-2][2])):
            rx.stairs(rel(lam - proj[comp]), x, color=color, lw=1.3, baseline=None, label=f'without {comp}')
        rx.errorbar(mid, rel(d), rel(np.sqrt(d)), fmt='o', ms=2.2, lw=0.8, color=INK)
        lim = np.nanmax([np.nanmax(rel(np.sqrt(d) if ok.any() else d)), np.nanpercentile(rel(pre)[ok], 90) if ok.any() else 0.1,
                         np.nanmax(rel(proj[STACK[-1][0]])), np.nanmax(rel(proj[STACK[-2][0]]))]) if ok.any() else 0.2
        rx.set_ylim(1 - min(1.1 * lim, 1), 1 + min(1.1 * lim, 1))
        rx.set_ylabel('ratio', fontsize=8)
        rx.set_xlabel(AXIS[axis], fontsize=8.5)
        ax.set_xlim(x[0], x[-1])
        ax.tick_params(labelbottom=False)
        _clean(ax)
        _clean(rx)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc='lower left', bbox_to_anchor=(0.05, 0.002), ncol=5, fontsize=7.5, frameon=False)
    h, l = rx.get_legend_handles_labels()
    fig.legend(h, l, loc='lower right', bbox_to_anchor=(0.99, 0.002), ncol=2, fontsize=7.5, frameon=False)
    return fig


def write_report(path, arrays, info, stages, results, meta):
    """The PDF. stages {stage: stage_info}, results {stage: result dict of script 15 (budget, shifted)}. Returns the page titles."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    pages = [('Samples and expected events', lambda: page_samples(arrays, info, stages))] + pages_templates(arrays, info, stages)
    for stage, st in stages.items():
        k = f'Step {rf.STEP[stage]}'
        for region, kind in rf.STAGES[stage]:
            pages.append((f'{k}: modifiers, {region} {"window" if kind == "win" else "sidebands"}',
                          lambda st=st, r=region, i=kind: page_modifiers(info, st, r, i)))
        for axis, lab in enumerate(('MissM2', 'p_D_l')):
            pages.append((f'{k}: effect of every parameter, {lab}', lambda st=st, a=axis: page_effects(info, st, a)))
        pages += [(f'{k}: fit result', lambda st=st, s=stage: page_result(st, results[s]['budget'], results[s]['shifted'])),
                  (f'{k}: shape of the fake D', lambda st=st: page_fakeD(arrays, info, st)),
                  (f'{k}: pulls and impacts', lambda st=st: page_pulls(st)),
                  (f'{k}: correlation matrix', lambda st=st: page_correlation(st))]
        pages += [(f'{k}: projections, {t}', lambda st=st, t=t: page_projection(arrays, info, st, t)) for t in st['model'].order]
    pages.append(('Test: Dℓν and D*ℓν in the backgrounds', lambda: page_linked(stages, results)))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    contents = [(title, n + 2) for n, (title, _) in enumerate(pages)]
    with PdfPages(path) as pdf:
        for n, make in enumerate([lambda: page_overview(meta, info, stages, contents)] + [f for _, f in pages]):
            fig = make()
            fig.text(0.97, 0.955, str(n + 1), fontsize=8, color=MUTED, ha='right')
            pdf.savefig(fig, dpi=200)
            plt.close(fig)
    return contents


# ------------------------------------------------------------------------------------------------
# the standard figures of cabinetry (user 2026-12-26)
# ------------------------------------------------------------------------------------------------
def cabinetry_results(st):
    """The fit as cabinetry.fit.FitResults (all parameters but the MC-statistics factors and the factors of the fake D), for
    cabinetry.visualize."""
    import cabinetry
    m, r, k = st['model'], st['fit'], np.flatnonzero(~st['model'].shape)
    return cabinetry.fit.FitResults(np.asarray(r['value'])[k], st['err'][k], [m.names[i] for i in k], st['corr'][np.ix_(k, k)], 2 * r['nll'])


def cabinetry_prediction(st):
    """(cabinetry ModelPrediction after the fit, data) in the bins of the fit, the samples joined to the groups of STACK. The errors are
    those of `band`: cabinetry's own calculation needs every pair of parameters in every bin, too much with one MC factor per bin."""
    import pyhf
    from cabinetry.model_utils import ModelPrediction
    m = st['model']
    yields, by_name = {}, {c['name']: c for c in st['channels']}
    group = {comp: name for name, comps, _ in STACK for comp in comps}
    for t in m.order:
        yields[t] = {name: np.zeros(m.slices[t].stop - m.slices[t].start) for name, _, _ in STACK}
        for x in by_name[t]['samples']:
            yields[t][group[btp.base_component(x['name'])]] += np.array(x['data'])
    one = [dict(name='mu', type='normfactor', data=None)]
    joined = pyhf.Model(dict(channels=[dict(name=t, samples=[dict(name=n, data=h.tolist(), modifiers=one) for n, h in yields[t].items()])
                                       for t in m.order]), poi_name='mu')
    order = joined.config.samples
    bins, totals = [], []
    for t in joined.config.channels:
        n = m.slices[t].stop - m.slices[t].start
        none = [np.zeros(n)] * len(order)
        bins.append(none + [band(st, t, np.eye(n), 'fit')[2]])
        totals.append([0.0] * len(order) + [float(band(st, t, np.ones((1, n)), 'fit')[2][0])])
    pred = ModelPrediction(joined, [[yields[t][n] for n in order] for t in joined.config.channels], bins, totals, 'after the fit')
    return pred, np.concatenate([st['fit_lam'][m.slices[t]] for t in joined.config.channels])


def write_cabinetry(path, stages, pruning=0.3):
    """PDF with the figures of cabinetry.visualize for every stage: modifier_grid (one page per region), data_mc (bins of the fit in a
    row), pulls, correlation_matrix (parameters with a correlation above `pruning`). Returns the number of pages."""
    import inspect
    import cabinetry
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pyhf
    from matplotlib.backends.backend_pdf import PdfPages
    draw = dict(save_figure=False, close_figure=False)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pages = 0

    def save(fig, title, size=PAGE):
        nonlocal pages
        fig.set_size_inches(*size)
        fig.suptitle(title, fontsize=12)
        pdf.savefig(fig)
        plt.close(fig)
        pages += 1
    with PdfPages(path) as pdf, matplotlib.rc_context():
        for stage, st in stages.items():
            title, res = STAGE[stage], cabinetry_results(st)
            for c in st['channels']:
                poi = next(m['name'] for x in c['samples'] for m in x['modifiers'] if m['type'] == 'normfactor')
                fig = cabinetry.visualize.modifier_grid(pyhf.Model(dict(channels=[c]), poi_name=poi), **draw)
                save(fig, f'{title}: modifier_grid')
            pred, data = cabinetry_prediction(st)
            kw = dict(colors={n: color for n, _, color in STACK}) if 'colors' in inspect.signature(cabinetry.visualize.data_mc).parameters else {}
            for d in cabinetry.visualize.data_mc(pred, data, log_scale=False, **draw, **kw):
                for line in (x for ax in d['figure'].axes for x in ax.lines if x.get_marker() == 'o'):
                    line.set_markersize(2)                      # some 250 bins: the points would hide the band
                save(d['figure'], f'{title}: data_mc, Asimov data, bins of the fit (rows of MissM2, in each the bins of p_D_l)')
            save(cabinetry.visualize.pulls(res, **draw), f'{title}: pulls', PAGE[::-1])
            save(cabinetry.visualize.correlation_matrix(res, pruning_threshold=pruning, **draw), f'{title}: correlation_matrix, pruning_threshold = {pruning}')
    return pages
