"""Profile scans of the nominal tuning (ladder V2, AGREED 2026-12-13; scans, 2026-12-13; method and criteria:
scripts/tools/bbbar_scans.py): every free parameter of the tuning is held at tuned + k x HESSE (k = 0.25 .. 3 on each
side) and the others refitted on the control-region data; V2 asks for one minimum and a near-parabolic profile within
+-1 sigma. One job per parameter and side (each side runs outward, each point from the previous fit); jobs on the
KEKCC LSF batch system with b2luigi (>= 1.3.0), the merge on the submitting machine.

Run by the analyst (control-region data and MC; Belle II rule: data and MC are not passed to agents; the SR is not
read). From the repository top directory:

    python3 scripts/11_BBbkg_profile_scans.py --tuning BBbkg_weights/bbbar_tuning_<tag>_mx.json --dry-run
    python3 scripts/11_BBbkg_profile_scans.py --tuning BBbkg_weights/bbbar_tuning_<tag>_mx.json --batch
    # a few parameters only (e.g. theta and the gap nuisances), or one first as a probe:
    python3 scripts/11_BBbkg_profile_scans.py --tuning ... --params theta s_gap k_d1 --batch

Without --batch the jobs run on this machine (--workers at a time, default 1). Rerunning the same command submits
only the jobs whose file is missing; --remerge merges again. Memory and time (samples-cache, 2026-12-14): one job
(--prepare-slots, default 8 = 32 GB on KEKCC; the loading peaked at 19.4 GB in the probe of 2026-12-14) loads the
samples and the CR data once into b2luigi_work/cache/samples_<tuning tag>_<fingerprint>.pkl, shared with the toys
(10b); the scan jobs read it (--job-slots, default 1) and make up to 12 fits each; each job prints its loading time,
fit time per point and peak memory. --no-cache: every job loads the ntuples itself. Details:
scripts/tools/bbbar_b2luigi.py.

Outputs (commit these): BBbkg_weights/bbbar_scan_<tag>_points.csv (every point: parameter, side, k, x, deviance,
Delta, valid, the other parameters' values), _summary.csv (per parameter: tuned, HESSE, profile sigma below and above
in HESSE units, limits, lower minimum, monotone, near-parabolic, passed), .json (meta, verdict, the reference
deviance against the tuning's) and Notebooks/Plotting/plots/bbbar_scans/bbbar_scan_<tag>.pdf (US Letter). The job
files and b2luigi's logs stay in b2luigi_work/scan_<tag>/ (git-ignored).

Needs: b2luigi, uproot, numpy, pandas, lightgbm, iminuit, matplotlib.
"""
import argparse
import datetime
import hashlib
import json
import os
import pickle
import re
import sys
import time

import b2luigi
import luigi
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'tools'))
import bbbar_b2luigi as bbl       # noqa: E402
import bbbar_io as bio            # noqa: E402
import bbbar_model as bm          # noqa: E402
import bbbar_scans as bsc         # noqa: E402

OUT_DIR = os.path.join(ROOT, 'BBbkg_weights')
PLOT_DIR = os.path.join(ROOT, 'Notebooks', 'Plotting', 'plots', 'bbbar_scans')
WORK_DIR = os.path.join(ROOT, 'b2luigi_work')
SAMPLES_DIR = '/home/belle/zhangboy/inclusive_R_D/Samples'
WC_DIR = '/home/belle/zhangboy/inclusive_R_D/Samples/MC16rd/4S_{run}_deimos_1'
# the reference deviance of the scan's objective must equal the tuning's within this (else the merge warns)
REF_TOL = 1e-3


def tag_of(tuning):
    base = os.path.basename(tuning)
    return base[len('bbbar_tuning_'):-len('.json')] if base.startswith('bbbar_tuning_') else os.path.splitext(base)[0]


def _safe(name):
    return re.sub(r'[^A-Za-z0-9_.+-]', '_', name)


def short_hash(items):
    return hashlib.sha1(repr(list(items)).encode()).hexdigest()[:6]


def part_path(work, tag, name, side, sigmas=bsc.SCAN_SIGMAS):
    """A job file; its folder names the scan points, so different point sets never share a file."""
    return os.path.join(work, 'parts', f'k{short_hash(sigmas)}', f'bbbar_scan_{tag}_{_safe(name)}_{side}.csv')


def merge_paths(tag, out_dir=OUT_DIR, plot_dir=PLOT_DIR):
    base = os.path.join(out_dir, f'bbbar_scan_{tag}')
    return dict(points=base + '_points.csv', summary=base + '_summary.csv', json=base + '.json',
                pdf=os.path.join(plot_dir, f'bbbar_scan_{tag}.pdf'))


def _atomic(path, write):
    tmp = f'{path}.tmp{os.getpid()}'
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def peak_memory_gb():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def load_inputs(tuning, samples_dir, wc_dir, samples_pickle=''):
    """(samples, ModelTable, data candidates {channel: {region: DataFrame}}); samples_pickle: tests only."""
    if samples_pickle:
        with open(samples_pickle, 'rb') as f:
            return pickle.load(f)
    return bio.load_tuning_samples(tuning, samples_dir, wc_dir, with_data=True)


def run_side(doc, samples, model_table, data, name, side, out_path, sigmas=bsc.SCAN_SIGMAS):
    """One job: the objective of the tuning, its reference deviance, the scan of one side; writes out_path."""
    obj = bio.tuning_objective(samples, doc, bm.ModelWeights(model_table))
    dat = bsc.data_hists(obj, data)
    ref = bsc.reference_deviance(obj, dat)
    p = doc['parameters'][name]
    t0 = time.time()
    tab = bsc.scan_side(obj, dat, name, side, p['value'], p['error'], limits=bsc.tuning_limits(doc), ref=ref,
                         sigmas=sigmas)
    n = max(len(tab), 1)
    print(f'{name} {side}: {len(tab)} points in {time.time() - t0:.0f} s ({(time.time() - t0) / n:.0f} s per fit); '
          f'reference deviance {ref:.4f} (tuning {doc["status"]["deviance"]:.4f}); peak memory {peak_memory_gb():.2f} GB')
    tab['reference_deviance'] = ref
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    _atomic(out_path, lambda t: tab.to_csv(t, index=False))
    return tab


def merge(tuning, tag, files, out_dir=OUT_DIR, plot_dir=PLOT_DIR, plots=True, sigmas=bsc.SCAN_SIGMAS, params=None):
    doc = json.load(open(tuning)) if isinstance(tuning, str) else tuning
    tabs = [pd.read_csv(f) for f in sorted(files)]
    pts = pd.concat([t for t in tabs if len(t)], ignore_index=True) if any(len(t) for t in tabs) else \
        pd.DataFrame(columns=['parameter', 'side', 'k', 'x', 'deviance', 'delta', 'valid', 'reference_deviance'])
    summary = bsc.evaluate(pts, doc, sigmas)
    v = bsc.verdict(summary, sigmas)
    ref = sorted(set(pts.reference_deviance.round(6))) if len(pts) else []
    tun_dev = doc['status']['deviance']
    ref_ok = bool(ref) and all(abs(r - tun_dev) <= REF_TOL * max(1.0, abs(tun_dev)) for r in ref)
    paths = merge_paths(tag, out_dir, plot_dir)
    os.makedirs(out_dir, exist_ok=True)
    _atomic(paths['points'], lambda t: pts.to_csv(t, index=False))
    _atomic(paths['summary'], lambda t: summary.to_csv(t, index=False))
    if plots:
        os.makedirs(plot_dir, exist_ok=True)
        _atomic(paths['pdf'], lambda t: bsc.plot(pts, summary, t, f'BBbar tuning {tag}'))
    meta = dict(written_by='scripts/11_BBbkg_profile_scans.py', date=datetime.date.today().isoformat(),
                tuning=tuning if isinstance(tuning, str) else '(dict)', decisions='docs/DECISIONS_LOG.md, ladder, scans, scan-limit-rule',
                fit_model=doc['config'].get('fit_model'), pd_form=doc['config'].get('pd_form'),
                job_files=[os.path.basename(f) for f in sorted(files)], n_points=int(len(pts)),
                parameters=list(dict.fromkeys(params or [])),
                reference_deviance=ref, tuning_deviance=tun_dev, reference_matches_tuning=ref_ok, **v)

    def _dump(t):
        with open(t, 'w') as f:
            json.dump(meta, f, indent=1)
    _atomic(paths['json'], _dump)
    with pd.option_context('display.width', 200, 'display.float_format', '{:.3g}'.format):
        print(summary.to_string(index=False))
    if not ref_ok:
        print(f'WARNING: the scan objective at the tuned point gives deviance {ref}, the tuning {tun_dev}: '
              'the scan does not reproduce the tuning (inputs or code changed)')
    print(f"V2 profiles: {'PASSED' if v['v2_profiles_passed'] else 'FAILED ' + str(v['v2_failed'])}")
    if v['v2_limit_reported']:
        print(f"  reported, not judged (at a limit, scan-limit-rule): {v['v2_limit_reported']}")
    print(f"wrote {paths['points']}, _summary.csv, .json")
    return pts, summary, meta


class ScanSideTask(b2luigi.Task):
    """One parameter, one side: bbbar_scans.scan_side (one batch job)."""
    tuning = b2luigi.Parameter(hashed=True)          # a path: hashed in b2luigi's folder names
    tag = b2luigi.Parameter()
    parameter = b2luigi.Parameter()
    side = b2luigi.Parameter()
    work = b2luigi.Parameter(significant=False)
    samples_dir = b2luigi.Parameter(default=SAMPLES_DIR, significant=False)
    wc_dir = b2luigi.Parameter(default=WC_DIR, significant=False)
    samples_pickle = b2luigi.Parameter(default='', significant=False)   # tests only
    sigmas = b2luigi.ListParameter(default=list(bsc.SCAN_SIGMAS), hashed=True)
    cache = b2luigi.Parameter(default='', significant=False)   # the samples cache ('' = load the ntuples here)

    def requires(self):
        if self.cache:
            yield bbl.PrepareSamplesTask(tuning=self.tuning, cache=self.cache, samples_dir=self.samples_dir,
                                         wc_dir=self.wc_dir, samples_pickle=self.samples_pickle)

    def output(self):
        return b2luigi.LocalTarget(part_path(self.work, self.tag, self.parameter, self.side, tuple(self.sigmas)))

    def run(self):
        t0 = time.time()
        if self.cache:
            samples, model_table, data = bbl.read_cache(self.cache, self.tuning, self.samples_dir, self.wc_dir)
            if data is None:
                raise SystemExit(f'{self.cache} holds no CR data')
        else:
            samples, model_table, data = load_inputs(self.tuning, self.samples_dir, self.wc_dir, self.samples_pickle)
        print(f'inputs loaded in {time.time() - t0:.0f} s; peak memory {peak_memory_gb():.2f} GB')
        run_side(json.load(open(self.tuning)), samples, model_table, data, self.parameter, self.side,
                 self.output().path, tuple(self.sigmas))


class ScanMergeTask(b2luigi.Task):
    """All scans of a tag, then the V2 evaluation (on the submitting machine)."""
    batch_system = 'local'
    tuning = b2luigi.Parameter(hashed=True)
    tag = b2luigi.Parameter()
    parameters = b2luigi.ListParameter(hashed=True)
    work = b2luigi.Parameter(significant=False)
    out_dir = b2luigi.Parameter(default=OUT_DIR, significant=False)
    plot_dir = b2luigi.Parameter(default=PLOT_DIR, significant=False)
    samples_dir = b2luigi.Parameter(default=SAMPLES_DIR, significant=False)
    wc_dir = b2luigi.Parameter(default=WC_DIR, significant=False)
    samples_pickle = b2luigi.Parameter(default='', significant=False)
    sigmas = b2luigi.ListParameter(default=list(bsc.SCAN_SIGMAS), hashed=True)
    cache = b2luigi.Parameter(default='', significant=False)

    def requires(self):
        for name in self.parameters:
            for side in bsc.SIDES:
                yield ScanSideTask(tuning=self.tuning, tag=self.tag, parameter=name, side=side, work=self.work,
                                   samples_dir=self.samples_dir, wc_dir=self.wc_dir,
                                   samples_pickle=self.samples_pickle, sigmas=self.sigmas, cache=self.cache)

    def output(self):
        return b2luigi.LocalTarget(merge_paths(self.tag, self.out_dir, self.plot_dir)['json'])

    def run(self):
        merge(self.tuning, self.tag, [t.path for t in luigi.task.flatten(self.input())], self.out_dir, self.plot_dir,
              sigmas=tuple(self.sigmas), params=list(self.parameters))


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tuning', required=True, help='nominal tuning JSON')
    ap.add_argument('--params', nargs='+', default=None, help="parameters to scan (default: the tuning's free ones)")
    ap.add_argument('--tag', default=None, help='default: the tuning tag (+ _<name> or _<n>par<hash> with --params, '
                    '+ _k<hash> with --sigmas)')
    ap.add_argument('--samples-dir', default=SAMPLES_DIR)
    ap.add_argument('--wc-dir', default=WC_DIR)
    ap.add_argument('--out-dir', default=OUT_DIR, help=argparse.SUPPRESS)
    ap.add_argument('--plot-dir', default=PLOT_DIR, help=argparse.SUPPRESS)
    ap.add_argument('--samples-pickle', default='', help=argparse.SUPPRESS)    # tests only
    ap.add_argument('--sigmas', type=float, nargs='+', default=None,
                    help='scan points in HESSE units, one side (default 0.25 .. 3 in steps of 0.25; another set gets\n'
                         'its own tag suffix _k<hash>)')
    ap.add_argument('--work-dir', default=WORK_DIR, help="b2luigi's logs, task files and the job files")
    ap.add_argument('--queue', default='l', help='LSF queue (default l)')
    ap.add_argument('--job-slots', type=int, default=1, help='LSF slots per scan job, i.e. memory on KEKCC (default 1)')
    ap.add_argument('--prepare-slots', type=int, default=bbl.DEFAULT_PREPARE_SLOTS,
                    help=f'LSF slots of the one job that prepares the samples cache (default {bbl.DEFAULT_PREPARE_SLOTS})')
    ap.add_argument('--no-cache', action='store_true',
                    help='no samples cache: every scan job loads the ntuples itself (needs about as many slots as '
                         '--prepare-slots)')
    ap.add_argument('--cache', default=None, help=argparse.SUPPRESS)   # set by the submitting command for the jobs
    ap.add_argument('--workers', type=int, default=None, help='jobs at a time (default: all with --batch, 1 without)')
    ap.add_argument('--remerge', action='store_true', help='delete the merge JSON first, so the merge runs again')
    args, rest = ap.parse_known_args(argv)
    for k in ('tuning', 'out_dir', 'plot_dir', 'work_dir', 'samples_pickle', 'samples_dir', 'wc_dir'):
        if getattr(args, k):                                        # the jobs start in scripts/
            setattr(args, k, os.path.abspath(getattr(args, k)))
    doc = json.load(open(args.tuning))
    free = bio.tuning_free_parameters(doc)
    if args.params:
        unknown = [p for p in args.params if p not in free]
        if unknown:
            ap.error(f'not free in the tuning: {unknown}; free: {free}')
        args.params = [p for p in free if p in args.params]          # the tuning's order
    else:
        args.params = free
    if args.sigmas is not None and (not args.sigmas or min(args.sigmas) <= 0):
        ap.error('--sigmas must be positive')
    args.sigmas = tuple(sorted(float(k) for k in args.sigmas)) if args.sigmas else tuple(bsc.SCAN_SIGMAS)
    custom = args.sigmas != tuple(bsc.SCAN_SIGMAS)
    if not args.tag:
        sub = '' if len(args.params) == len(free) else \
            (f'_{_safe(args.params[0])}' if len(args.params) == 1 else f'_{len(args.params)}par{short_hash(args.params)}')
        args.tag = tag_of(args.tuning) + sub + (f'_k{short_hash(args.sigmas)}' if custom else '')
    if args.no_cache:
        args.cache = ''
    elif not args.cache:                       # the submitting command; the jobs get it with --cache
        args.cache = bbl.cache_for(args)
    return args, rest


def forwarded(args):
    out = ['--tuning', args.tuning, '--params', *args.params, '--tag', args.tag, '--samples-dir', args.samples_dir,
           '--wc-dir', args.wc_dir, '--out-dir', args.out_dir, '--plot-dir', args.plot_dir, '--work-dir', args.work_dir]
    if args.samples_pickle:
        out += ['--samples-pickle', args.samples_pickle]
    out += ['--sigmas', *(repr(float(k)) for k in args.sigmas)]
    out += ['--no-cache'] if args.no_cache else ['--cache', args.cache, '--prepare-slots', str(args.prepare_slots)]
    return out


def configure(args):
    """b2luigi settings: b2luigi's own files under work_dir/scan_<tag>/; LSF queue, slots, job name; the jobs start
    in scripts/ (b2luigi's default working_dir) with the python3 that runs this command."""
    work = os.path.join(args.work_dir, f'scan_{args.tag}')
    b2luigi.set_setting('result_dir', os.path.join(work, 'results'))
    b2luigi.set_setting('log_dir', os.path.join(work, 'logs'))
    b2luigi.set_setting('task_file_dir', os.path.join(work, 'task_files'))
    b2luigi.set_setting('batch_system', 'lsf')
    b2luigi.set_setting('queue', args.queue)
    b2luigi.set_setting('job_slots', args.job_slots)
    bbl.PrepareSamplesTask.job_slots = args.prepare_slots      # the one loading job (samples-cache)
    b2luigi.set_setting('job_name', f'scan_{args.tag}'[:60])
    b2luigi.set_setting('task_cmd_additional_args', forwarded(args))
    return work


def main(argv=None):
    args, rest = parse(argv)
    batch_runner = '--batch-runner' in rest
    work = configure(args)
    looking = bool({'--dry-run', '--show-output'} & set(rest))
    if args.remerge and not batch_runner and not looking:
        path = merge_paths(args.tag, args.out_dir, args.plot_dir)['json']
        if os.path.exists(path):
            os.remove(path)
            print(f'--remerge: removed {path}')
    if not batch_runner and not args.remerge:
        path = merge_paths(args.tag, args.out_dir, args.plot_dir)['json']
        if os.path.exists(path):
            old = json.load(open(path))
            if old.get('parameters') != list(args.params) or old.get('criteria', {}).get('scan_sigmas') != \
                    [float(k) for k in args.sigmas]:
                sys.exit(f'{path} holds a scan of other parameters or points: pass --remerge to replace it, or '
                         'another --tag')
    if not batch_runner:
        n_jobs = 2 * len(args.params)
        print(f'scans {args.tag}: {len(args.params)} parameters, {n_jobs} jobs (queue {args.queue}, {args.job_slots} '
              f'slot(s)); b2luigi files and job files in {work}')
        if args.cache:
            print(f'samples cache {args.cache}: ' + ('present' if os.path.exists(args.cache) else
                  f'prepared first by one job with {args.prepare_slots} slot(s)'))
        workers = args.workers or (n_jobs if '--batch' in rest else 1)
    else:
        workers = 1
    if argv is not None:              # called from Python (tests): b2luigi reads its flags from sys.argv
        sys.argv = [sys.argv[0]] + list(argv)
    b2luigi.process(ScanMergeTask(tuning=args.tuning, tag=args.tag, parameters=list(args.params), work=work,
                                  out_dir=args.out_dir, plot_dir=args.plot_dir, samples_dir=args.samples_dir,
                                  wc_dir=args.wc_dir, samples_pickle=args.samples_pickle, sigmas=list(args.sigmas),
                                  cache=args.cache),
                    workers=workers, ignore_additional_command_line_args=True)


if __name__ == '__main__':
    main()
