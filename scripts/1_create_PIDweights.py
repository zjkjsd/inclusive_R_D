"""PID correction tables (data / MC) from the Belle II Systematics Framework (SF): the script version of
Notebooks/1_create_PIDweights.ipynb (2026-12-23, docs/details/DECISIONS_LOG.md, pid-tables).

It makes the 30 tables utilities.apply_pid_corrections reads (15 per run), with the settings of the notebook but for the
lowest momentum bins of pi_efficiency and pi_k_fake (merged, pid-pi-bins, user 2026-12-24), and the heatmap of each one. A table replaces the old file only when it is complete (every bin once, no missing value); the
script then prints what changed. pid_tables_<run>.json records the date, the SF version and the settings of each table.
--check lists for every table whether and when this script made it, and compares the two control samples of the lepton
efficiencies (two-photon against Bhabha / radiative mu mu, lepton_efficiency_samples.pdf);
utilities.lepton_efficiency_table joins them at the borders of LEPTON_EFF_TWOPHOTON.

Run by the analyst on KEKCC, from the repository root, in the basf2 environment of the notebook's kernel:

    python3 scripts/1_create_PIDweights.py --runs run1        # these two can run at the same time (two terminals)
    python3 scripts/1_create_PIDweights.py --runs run2
    python3 scripts/1_create_PIDweights.py --check            # then this one: no SF, reads the finished tables

Other uses:

    python3 scripts/1_create_PIDweights.py --list                       # the tables and their settings
    python3 scripts/1_create_PIDweights.py --tables 'e_*' 'mu_*'        # only the 14 tables from lepton samples

Names: <true particle>_<ID>_fake_<run>, <particle>_efficiency_<run>; tables with more than one possible lepton sample
end in its name. Not taken over from the notebook: the J/psi cell (not used) and the cells that only display the signal
density over a table.
"""
import argparse
import datetime
import fnmatch
import json
import os
import subprocess
import sys
import traceback

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(ROOT, 'scripts', 'tools'))

SF_PATH = '/group/belle2/dataprod/Systematics/systematic_corrections_framework/scripts'
OUT_DIR = os.path.join(ROOT, 'MC16_sys_tables', 'MC16_pid_tables')
RUNS = {
    'run1': dict(data_query=['proc16_chunk1', 'proc16_chunk2', 'proc16_chunk3', 'proc16_chunk4', 'proc16_offres'],
                 mc_query=['MC16rd_p16_chunk1', 'MC16rd_p16_chunk2', 'MC16rd_p16_chunk3', 'MC16rd_p16_chunk4',
                           'MC16rd_p16_offres']),
    'run2': dict(data_query=['prompt16', 'prompt16_offres'], mc_query=['MC16rd_prompt', 'MC16rd_prompt_offres']),
}
CUTS = {'e': ('electronIDNN', 0.9), 'mu': ('muonIDNN', 0.9), 'k': ('kaonIDNN', 0.9), 'pi': ('pionIDNN', 0.1)}
# the track selection of the reconstruction, in the two spellings of the notebook (the second one: true muons)
PRECUT = '[abs(dz)<2] and [dr<0.5] and [nCDCHits>0] and [nSVDHits>0]'
PRECUT_MU = 'abs(dz)<2 and dr<0.5 and nCDCHits>0 and nSVDHits>0'
CHARGE = [-2, 0, 2]

COS_LEP = [-0.866, -0.682, -0.4226, -0.1045, 0.225, 0.5, 0.766, 0.8829, 0.9563]
COS_HAD = [-0.866, -0.423, -0.1045, 0.225, 0.5, 0.766, 0.8829, 0.9563]
P_E = [0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4, 2.7, 3]
P_MU = [0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4, 2.7, 3]
P_K = [0.2, 0.4, 0.6, 0.8, 1, 1.2, 1.4, 1.6, 1.8, 2, 2.2, 2.5, 3, 3.5]

# (table name without the run, true particle, ID cut, control sample, p edges, cos(theta) edges); edges that differ
# between the runs: {run: edges}. {run} in the name is filled in.
# pid-pi-bins (user 2026-12-24): D* -> D0(K pi) gives almost no pions below 0.2 GeV at forward angles, and few pions that
# pass the kaon ID below 0.5 GeV: there the notebook's lowest bins held noise (ratio 0 to 13). So pi_efficiency starts
# with 0-0.4 GeV (notebook: 0-0.2, 0.2-0.4) and pi_k_fake with 0.2-1.1 GeV (notebook: 0.2-0.5, 0.5-1.1)
TABLES = [
    ('e_efficiency_{run}_TwophotonEe', 'e', 'e', 'TwophotonEe', P_E, COS_LEP),
    ('e_efficiency_{run}_Bhabha', 'e', 'e', 'Bhabha', P_E + [3.3, 3.6, 4, 4.5], COS_LEP),
    ('pi_e_fake_{run}', 'pi', 'e', 'Dst', {'run1': [0.3, 1, 1.5, 2, 2.5, 3], 'run2': [0.3, 1, 1.5, 3]},
     {'run1': [-0.866, -0.4226, 0.225, 0.766, 0.9563], 'run2': [-0.866, -0.6, 0, 0.7, 0.9563]}),
    ('K_e_fake_{run}', 'K', 'e', 'Dst', [0.3, 0.5, 1.2, 1.5, 1.8, 2.1, 2.5, 3],
     [-0.866, -0.4226, -0.1045, 0.225, 0.5, 0.766, 0.9563]),
    ('mu_efficiency_{run}_TwophotonMumu', 'mu', 'mu', 'TwophotonMumu', P_MU, COS_LEP),
    ('mu_efficiency_{run}_Radmumu', 'mu', 'mu', 'Radmumu', P_MU + [3.3, 3.6, 4, 4.5], COS_LEP),
    ('pi_mu_fake_{run}', 'pi', 'mu', 'Dst', P_MU + [3.3, 3.6], COS_LEP),
    ('K_mu_fake_{run}', 'K', 'mu', 'Dst', {'run1': [0.5, 1, 1.5, 2, 2.5, 3], 'run2': [0.5, 0.9, 1.5, 2, 2.5, 3]},
     [-0.866, -0.4226, -0.1045, 0.225, 0.766, 0.9563]),
    ('k_efficiency_{run}', 'K', 'k', 'Dst', P_K, COS_HAD),
    ('pi_k_fake_{run}', 'pi', 'k', 'Dst', [0.2, 1.1, 1.4, 1.7, 2, 2.4, 3],
     [-0.866, -0.423, 0.225, 0.766, 0.8829, 0.9563]),
    ('e_k_fake_{run}_TwophotonEe', 'e', 'k', 'TwophotonEe', [0.3, 0.7, 1.1, 1.5, 3.5],
     [-0.866, -0.423, 0, 0.33, 0.66, 0.956]),
    ('pi_efficiency_{run}', 'pi', 'pi', 'Dst', [0] + P_K[1:], COS_HAD),
    ('k_pi_fake_{run}', 'K', 'pi', 'Dst', [0, 0.6, 1, 1.2, 1.4, 1.6, 1.8, 2, 2.2, 2.5, 3, 3.5], COS_HAD),
    ('mu_pi_fake_{run}_TwophotonMumu', 'mu', 'pi', 'TwophotonMumu', [0.2, 0.5, 0.8, 1.1, 1.4, 1.7, 2, 2.3, 2.6, 3],
     [-0.866, -0.55, -0.25, 0, 0.25, 0.5, 0.75, 0.9563]),
    ('e_pi_fake_{run}_TwophotonEe', 'e', 'pi', 'TwophotonEe', [0.2, 0.5, 1, 2, 3], [-0.866, -0.423, 0, 0.5, 0.9563]),
]
KEYS = ['p_min', 'p_max', 'cosTheta_min', 'cosTheta_max', 'charge_min', 'charge_max']
RATIO = 'data_MC_ratio'


def table_configs(runs=tuple(RUNS), patterns=('*',)):
    """{table name: arguments of weight_table.produce_data_mc_ratio without 'output'} of the selected tables."""
    out = {}
    for run in runs:
        for template, true, cut, sample, p, cos in TABLES:
            name = template.format(run=run)
            if not any(fnmatch.fnmatchcase(name, pat) for pat in patterns):
                continue
            pick = (lambda e: list(e[run] if isinstance(e, dict) else e))
            cfg = dict(particle_type=true, model_names=[sample], cut='{} > {}'.format(*CUTS[cut]), **RUNS[run],
                       track_variables=['p', 'cosTheta', 'charge'], binning=[pick(p), pick(cos), list(CHARGE)],
                       precut=PRECUT_MU if true == 'mu' else PRECUT)
            if sample == 'Dst':                      # without the SF's own nCDCHits and p cuts, as in the notebook
                cfg['apply_std_constraints'] = False
            out[name] = cfg
    return out


def check_table(table, cfg):
    """Raise when a new table is not complete: every bin of the binning exactly once, the PID cut, no missing number."""
    want = [(p0, p1, c0, c1, q0, q1) for p0, p1 in zip(cfg['binning'][0], cfg['binning'][0][1:])
            for c0, c1 in zip(cfg['binning'][1], cfg['binning'][1][1:])
            for q0, q1 in zip(cfg['binning'][2], cfg['binning'][2][1:])]
    have = sorted(table[KEYS].itertuples(index=False, name=None))
    if len(have) != len(want) or not np.allclose(have, sorted(want)):
        raise ValueError(f'the table has {len(have)} bins that are not the {len(want)} bins asked for')
    variable, threshold = cfg['cut'].split(' > ')
    if set(table['variable']) != {variable} or not np.allclose(table['threshold'], float(threshold)):
        raise ValueError(f'the table is not for the cut {cfg["cut"]}')
    numbers = [RATIO] + [f'data_MC_uncertainty_{k}_{d}' for k in ('stat', 'sys') for d in ('up', 'dn')]
    bad = table[~np.isfinite(table[numbers]).all(axis=1)]
    if len(bad):
        raise ValueError(f'{len(bad)} bins have a missing or infinite ratio or uncertainty:\n{bad[KEYS + numbers]}')


def weak_bins(table):
    """Text: the bins without a measurement (the SF writes ratio 0, so MC in them gets weight 0) and the bins whose error
    is larger than the ratio."""
    err = np.hypot(table['data_MC_uncertainty_stat_up'], table['data_MC_uncertainty_sys_up'])
    empty, poor = table[RATIO] <= 0, (table[RATIO] > 0) & (err > table[RATIO])
    return f'{len(table)} bins, {empty.sum()} with ratio 0 (no measurement), {poor.sum()} with an error above 100 %'


def compare(new, old):
    """One line: how the data / MC ratio changed against the old table (bins measured in both)."""
    if old is None:
        return 'no old table'
    m = new.merge(old, on=KEYS, suffixes=('', '_old'))
    if len(m) != len(new) or len(m) != len(old):
        return 'the binning changed, not compared with the old table'
    m = m[(m[RATIO] > 0) & (m[RATIO + '_old'] > 0)]
    change = m[RATIO] / m[RATIO + '_old'] - 1
    if not len(m):
        return 'no bin is measured in both the new and the old table'
    i = change.abs().idxmax()
    return (f'ratio new / old - 1: median {100 * change.median():+.2f} %, half of the bins within '
            f'{100 * change.abs().median():.2f} %, largest {100 * change[i]:+.2f} % (p {m.p_min[i]}-{m.p_max[i]} GeV, '
            f'cos(theta) {m.cosTheta_min[i]} to {m.cosTheta_max[i]}, charge {"+" if m.charge_max[i] > 0 else "-"})')


def sf_version(sf_path):
    """git describe of the SF installation, or 'unknown'."""
    try:
        return subprocess.run(['git', '-c', 'safe.directory=*', '-C', sf_path, 'describe', '--tags', '--always'],
                              capture_output=True, text=True, check=True, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return 'unknown'


def record(out_dir, run, name, entry):
    """Add a table to pid_tables_<run>.json: when, with which SF version and with which settings it was made."""
    path = os.path.join(out_dir, f'pid_tables_{run}.json')
    doc = json.load(open(path)) if os.path.exists(path) else {}
    doc[name] = entry
    with open(path + '.new', 'w') as f:
        json.dump(doc, f, indent=1, sort_keys=True)
        f.write('\n')
    os.replace(path + '.new', path)


def made_from(out_dir, name):
    """(date, SF version) of a table from pid_tables_<run>.json, or None when this script did not make it."""
    run = next(r for r in RUNS if f'_{r}' in name)
    path = os.path.join(out_dir, f'pid_tables_{run}.json')
    entry = json.load(open(path)).get(name) if os.path.exists(path) else None
    return entry and (entry['made'], entry['sf_version'])


def make_table(produce, name, cfg, out_dir):
    """Make one table with the SF function `produce`, check it, replace the old file; returns the new table."""
    final, new = os.path.join(out_dir, f'{name}.csv'), os.path.join(out_dir, f'{name}_new.csv')
    old = pd.read_csv(final) if os.path.exists(final) else None
    if os.path.exists(new):
        os.remove(new)                       # left over from a stopped run: never taken for a new table
    produce(**cfg, output=new)
    table = pd.read_csv(new)
    check_table(table, cfg)
    os.replace(new, final)
    print(f'{name}: {weak_bins(table)}\n  {compare(table, old)}', flush=True)
    return table


def heatmap(name, cfg, out_dir):
    import plotting
    variable, threshold = cfg['cut'].split(' > ')
    path = os.path.join(out_dir, name)
    plotting.plot_PID_weight_heatmap_mpl(variable=variable, threshold=float(threshold), widthFactor=16 / 9, totErr=True,
                                         fontsize=14, csv_path=path + '.csv', save_path=path + '.png')


def lepton_samples(channel, run, out_dir):
    """The two control samples of a lepton efficiency, averaged over the charges, per p and cos(theta) bin."""
    import utilities as util
    out = []
    for sample in util.LEPTON_EFF_SAMPLES[channel]:
        t = pd.read_csv(os.path.join(out_dir, f'{channel}_efficiency_{run}_{sample}.csv'))
        t = t[t[RATIO] > 0]
        t['var'] = t['data_MC_uncertainty_stat_up'] ** 2 + t['data_MC_uncertainty_sys_up'] ** 2
        g = t.groupby(KEYS[:4]).agg(ratio=(RATIO, 'mean'), var=('var', 'sum'), n=('var', 'size')).reset_index()
        g['err'] = np.sqrt(g['var']) / g['n']
        out.append(g.drop(columns=['var', 'n']))
    return out


def compare_lepton_samples(out_dir, runs):
    """Prints high-p / low-p sample per momentum bin and draws both samples against p in bins of cos(theta)."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    import utilities as util
    path = os.path.join(out_dir, 'lepton_efficiency_samples.pdf')
    ink, muted, colors = '#191919', '#666666', ('#257de0', '#f47230')
    with PdfPages(path) as pdf:
        for channel, (low, high) in util.LEPTON_EFF_SAMPLES.items():
            switch, (cos0, cos1) = (util.LEPTON_EFF_TWOPHOTON[channel][k] for k in ('p_max', 'cos'))
            for run in runs:
                a, b = lepton_samples(channel, run, out_dir)
                m = a.merge(b, on=KEYS[:4], suffixes=('_low', '_high'))
                m['r'] = m['ratio_high'] / m['ratio_low']
                print(f'\n{channel} efficiency, {run}: data/MC of {high} / data/MC of {low} (used: {low} up to {switch} GeV '
                      f'in cos(theta) {cos0} to {cos1}, {high} elsewhere)')
                print(m.pivot_table(index=['p_min', 'p_max'], columns='cosTheta_min', values='r').round(3).to_string())
                fig, axes = plt.subplots(4, 2, figsize=(8.5, 11), sharex=True, sharey=True)
                bins = sorted(set(zip(a['cosTheta_min'], a['cosTheta_max'])))
                for ax, (c0, c1) in zip(axes.flat, bins):
                    inside = c0 > cos0 - 1e-6 and c1 < cos1 + 1e-6
                    if inside:
                        ax.axvline(switch, color=muted, lw=1.5, ls=(0, (6, 4)), zorder=1)
                    for t, name, color, marker, dx in ((a, low, colors[0], 'o', -0.02), (b, high, colors[1], 's', 0.02)):
                        t = t[t['cosTheta_min'] == c0]
                        ax.errorbar((t['p_min'] + t['p_max']) / 2 + dx, t['ratio'], t['err'], color=color, marker=marker,
                                    ms=5.5, lw=1.8, elinewidth=1, mec='white', mew=0.6, label=name, zorder=3)
                    ax.set_title(f'cos θ {c0:g} to {c1:g}' + ('' if inside else f' (only {high} used)'), fontsize=9,
                                 color=ink, loc='left')
                    ax.grid(axis='y', color='#e6e6e6', lw=0.6)
                    ax.tick_params(labelsize=8, colors=muted)
                    ax.spines[['top', 'right']].set_visible(False)
                shown = pd.concat([a, b])
                shown = shown[shown['err'] < 0.05]           # the scale is set by the well-measured bins
                axes[0, 0].set_ylim(shown['ratio'].min() - 0.03, shown['ratio'].max() + 0.03)
                for ax in axes[-1]:
                    ax.set_xlabel('p in the lab (GeV)', fontsize=9, color=ink)
                for ax in axes[:, 0]:
                    ax.set_ylabel('data / MC efficiency', fontsize=9, color=ink)
                handles, labels = axes[0, 0].get_legend_handles_labels()
                fig.suptitle(f'{"Electron" if channel == "e" else "Muon"} ID efficiency correction, {run} '
                             f'(mean of the two charges)', x=0.09, ha='left', fontsize=12, color=ink)
                fig.legend(handles, labels, loc='upper right', bbox_to_anchor=(0.97, 0.965), ncol=2, frameon=False,
                           fontsize=9)
                fig.text(0.09, 0.945, f'dashed: switch momentum, {switch} GeV', fontsize=9, color=muted)
                fig.tight_layout(rect=(0.02, 0.01, 0.98, 0.94))
                pdf.savefig(fig)
                plt.close(fig)
    print(f'\nwrote {path}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', nargs='+', default=list(RUNS), choices=list(RUNS))
    ap.add_argument('--tables', nargs='+', default=['*'], metavar='PATTERN',
                    help="only the tables whose names match, e.g. 'mu_efficiency_*' (quote the patterns)")
    ap.add_argument('--list', action='store_true', help='print the selected tables and their settings, make nothing')
    ap.add_argument('--check', action='store_true',
                    help='make no table: check the existing ones, redraw their heatmaps and compare the lepton samples')
    ap.add_argument('--sf-path', default=SF_PATH, help='the scripts/ folder of the Systematics Framework')
    ap.add_argument('--out-dir', default=OUT_DIR)
    args = ap.parse_args(argv)
    configs = table_configs(args.runs, args.tables)
    if not configs:
        raise SystemExit(f'no table matches {args.tables}')
    if args.list:
        for name, cfg in configs.items():
            print(name, json.dumps(cfg))
        return
    import matplotlib
    matplotlib.use('Agg')
    # the notebook's import order: our modules first, then the SF folder, which may have modules of the same names
    import utilities  # noqa: F401
    import plotting  # noqa: F401
    if not args.check:
        sys.path.insert(1, args.sf_path)
        import weight_table as wm
        version = sf_version(args.sf_path)
        print(f'Systematics Framework {version} in {args.sf_path}')
    os.makedirs(args.out_dir, exist_ok=True)
    failed, no_plot, no_record, origin = [], [], [], {}
    for i, (name, cfg) in enumerate(configs.items(), 1):
        print(f'\n[{i}/{len(configs)}] {name}', flush=True)
        try:
            if args.check:
                table = pd.read_csv(os.path.join(args.out_dir, f'{name}.csv'))
                check_table(table, cfg)
                origin[name] = made_from(args.out_dir, name)
                print(f'{weak_bins(table)}; ' + ('made {} with the framework version {}'.format(*origin[name])
                                                 if origin[name] else 'NOT made by this script'))
            else:
                make_table(wm.produce_data_mc_ratio, name, cfg, args.out_dir)
        except Exception:                            # the other tables are still made; reported at the end
            traceback.print_exc()
            failed.append(name)
            continue
        if not args.check:
            try:
                run = next(r for r in args.runs if f'_{r}' in name)
                record(args.out_dir, run, name, dict(made=datetime.datetime.now().isoformat(timespec='seconds'),
                                                     sf_version=version, sf_path=args.sf_path, settings=cfg))
            except Exception:
                traceback.print_exc()
                no_record.append(name)
        try:
            heatmap(name, cfg, args.out_dir)
        except Exception:
            traceback.print_exc()
            no_plot.append(name)
    lepton = [r for r in args.runs if all(os.path.exists(os.path.join(args.out_dir, f'{n}.csv'))
                                          for n in table_configs([r], ['e_efficiency_*', 'mu_efficiency_*']))]
    if args.check and lepton:
        compare_lepton_samples(args.out_dir, lepton)
    print(f'\n{len(configs) - len(failed)} of {len(configs)} tables {"are complete" if args.check else "made"} in '
          f'{args.out_dir}')
    old = [n for n, o in origin.items() if o is None]
    if old:
        print(f'WARNING: {len(old)} tables were not made by this script (still the old ones?): {" ".join(old)}')
    versions = sorted({o[1] for o in origin.values() if o})
    if len(versions) > 1:
        print(f'WARNING: the tables were made with different framework versions: {", ".join(versions)}')
    if no_record:
        print(f'NOT RECORDED in pid_tables_<run>.json (the new tables are in place): {" ".join(no_record)}')
    if no_plot:
        print(f'NO HEATMAP (the tables are fine; --check draws them again): {" ".join(no_plot)}')
    if failed:
        raise SystemExit(f'FAILED{"" if args.check else " (old files kept)"}: {" ".join(failed)}')
    if not args.check:
        print('Next: --check when both runs are done, then commit the tables; tunings made with older tables have to be '
              'redone (5a_continuum_priors.py, then 5_BBbkg_tuning.py).')


if __name__ == '__main__':
    main()
