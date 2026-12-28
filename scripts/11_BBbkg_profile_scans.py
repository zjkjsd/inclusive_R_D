"""Profile scans of the nominal tuning (ladder V2, AGREED 2026-12-13; scans, 2026-12-13; method and criteria:
scripts/tools/bbbar_scans.py): every free parameter of the tuning is held at tuned + k x HESSE (k = 0.25 .. 3 on each
side) and the others refitted on the control-region data; V2 asks for one minimum and a near-parabolic profile within
+-1 sigma. Each side runs outward, each point from the previous fit; jobs on the KEKCC LSF batch system with b2luigi
(>= 1.3.0), the merge on the submitting machine. Batch-jobs rule (user 2026-12-19, scripts/tools/bbbar_b2luigi.py):
each side is split into chunks of --points-per-job points, chosen by default so that there are at least 100 jobs on
queue s and none is longer than 1 hour (5 points per job for the 29 parameters of the tilt nominal, 166 jobs; a rerun keeps the split recorded by the first
submission);
a later chunk starts from the HESSE prediction of the profile at its first point (bbbar_scans.conditional_start).

Run by the analyst (control-region data and MC; Belle II rule: data and MC are not passed to agents; the SR is not
read). From the repository top directory:

    python3 scripts/11_BBbkg_profile_scans.py --tuning BBbkg_weights/bbbar_tuning_<tag>_mx.json --dry-run
    python3 scripts/11_BBbkg_profile_scans.py --tuning BBbkg_weights/bbbar_tuning_<tag>_mx.json --batch
    # a few parameters only (e.g. theta and the gap nuisances), or one first as a probe:
    python3 scripts/11_BBbkg_profile_scans.py --tuning ... --params theta s_gap k_d1 --batch

Without --batch the jobs run on this machine (--workers at a time, default 1). Rerunning the same command submits
only the jobs whose file is missing; --remerge merges again. Memory and time (samples-cache, 2026-12-14): one job
(--prepare-slots, default 8 = 32 GB on KEKCC, at most 12 on queue s; read in chunks since 2026-12-23) loads the
samples and the CR data once into b2luigi_work/cache/samples_<tuning tag>_<fingerprint>.pkl, shared with the toys
(10b); the scan jobs read it (--job-slots, default 1) and make up to --points-per-job fits each; each job prints its loading time,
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
import bbbar_fit as bf            # noqa: E402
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


def part_path(work, tag, name, side, sigmas=bsc.SCAN_SIGMAS, per_job=None, chunk=0):
    """A job file; its folder names the scan points (and the points per job), so different point sets or splits
    never share a file. per_job None: one job per side (the files before the batch-jobs rule, 2026-12-19)."""
    if per_job is None:
        return os.path.join(work, 'parts', f'k{short_hash(sigmas)}', f'bbbar_scan_{tag}_{_safe(name)}_{side}.csv')
    return os.path.join(work, 'parts', f'k{short_hash(sigmas)}_p{int(per_job)}',
                        f'bbbar_scan_{tag}_{_safe(name)}_{side}_c{int(chunk)}.csv')


def side_points(doc, name, side, sigmas=bsc.SCAN_SIGMAS):
    """The [(k, x)] of one side inside the tuning's limits (bbbar_scans.scan_points)."""
    p = doc['parameters'][name]
    lims = bsc.tuning_limits(doc)
    return bsc.scan_points(p['value'], p['error'], side, None if lims is None else lims.get(name), sigmas)


def plan_jobs(doc, params, sigmas=bsc.SCAN_SIGMAS, per_job=None, sec_per_point=bbl.SEC_PER_SCAN_POINT):
    """(points per job, [(name, side, chunk)]) of the batch-jobs rule (user 2026-12-19): at least bbl.MIN_JOBS jobs
    and none longer than bbl.MAX_JOB_HOURS; per_job given: that split."""
    if per_job == 0:                                 # one job per side (the files before the batch-jobs rule)
        return 0, [(n, sd, 0) for n in params for sd in bsc.SIDES]
    sides = [(n, sd, len(side_points(doc, n, sd, sigmas))) for n in params for sd in bsc.SIDES]
    total = sum(m for _, _, m in sides)

    def jobs(k):
        return [(n, sd, c) for n, sd, m in sides for c in range(bsc.n_chunks(m, k))]
    if per_job is None:
        per_job = bbl.per_job_for(total, sec_per_point)
        while per_job > 1 and len(jobs(per_job)) < bbl.MIN_JOBS:
            per_job -= 1
    return per_job, jobs(per_job)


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


def run_side(doc, samples, model_table, data, name, side, out_path, sigmas=bsc.SCAN_SIGMAS, per_job=None, chunk=0):
    """One job: the objective of the tuning, its reference deviance, the scan of one side (per_job None) or of one
    chunk of per_job points of it; writes out_path. Chunk 0 starts from the tuned values, a later chunk from the
    HESSE prediction of the profile at its first point (bbbar_scans.conditional_start); inside a chunk each point
    starts from the previous fit (batch-jobs rule, 2026-12-19)."""
    obj = bio.tuning_objective(samples, doc, bm.ModelWeights(model_table))
    dat = bsc.data_hists(obj, data)
    ref = bsc.reference_deviance(obj, dat)
    p = doc['parameters'][name]
    lims = bsc.tuning_limits(doc)
    pts = side_points(doc, name, side, sigmas)
    start = None
    if per_job:
        pts = bsc.chunk_points(pts, int(per_job), int(chunk))
    if lims is None:            # a tuning without recorded limits: the fit's default limits cut the points, as before
        lims = bf.default_limits(obj)
        lo, hi = lims.get(name, (None, None))
        keep = [(lo is None or x >= lo) and (hi is None or x <= hi) for _, x in pts]
        pts = pts[:keep.index(False)] if False in keep else pts
    if per_job:
        if chunk and pts:
            start = bsc.conditional_start(doc, name, pts[0][1], obj.fitted, lims)
    t0 = time.time()
    tab = bsc.scan_side(obj, dat, name, side, p['value'], p['error'], limits=lims, ref=ref,
                         sigmas=sigmas, points=pts, start=start)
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
                tuning=tuning if isinstance(tuning, str) else '(dict)', decisions='docs/details/DECISIONS_LOG.md, ladder, scans, scan-limit-rule',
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
    per_job = b2luigi.IntParameter(default=0)        # points per job (batch-jobs rule; 0 = the whole side)
    chunk = b2luigi.IntParameter(default=0)

    def requires(self):
        if self.cache:
            yield bbl.PrepareSamplesTask(tuning=self.tuning, cache=self.cache, samples_dir=self.samples_dir,
                                         wc_dir=self.wc_dir, samples_pickle=self.samples_pickle)

    def output(self):
        return b2luigi.LocalTarget(part_path(self.work, self.tag, self.parameter, self.side, tuple(self.sigmas),
                                             self.per_job or None, self.chunk))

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
                 self.output().path, tuple(self.sigmas), self.per_job or None, self.chunk)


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
    per_job = b2luigi.IntParameter(default=0)        # points per scan job (batch-jobs rule; 0 = one job per side)

    def requires(self):
        _, plan = plan_jobs(json.load(open(self.tuning)), list(self.parameters), tuple(self.sigmas), self.per_job)
        for name, side, chunk in plan:
            yield ScanSideTask(tuning=self.tuning, tag=self.tag, parameter=name, side=side, work=self.work,
                               samples_dir=self.samples_dir, wc_dir=self.wc_dir,
                               samples_pickle=self.samples_pickle, sigmas=self.sigmas, cache=self.cache,
                               per_job=self.per_job, chunk=chunk)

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
    ap.add_argument('--points-per-job', type=int, default=None,
                    help='scan points per batch job (default: the batch-jobs rule, at least 100 jobs and at most 1 '
                         'hour each; each side is split into chunks of this many points)')
    ap.add_argument('--queue', default=bbl.DEFAULT_QUEUE, help='LSF queue (default s; batch-jobs rule 2026-12-19)')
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
    if args.points_per_job is not None and args.points_per_job < 1:
        ap.error('--points-per-job must be positive')
    looking = bool({'--dry-run', '--show-output'} & set(rest))
    work = os.path.join(args.work_dir, f'scan_{args.tag}')   # as configure(); a rerun keeps the first plan's split
    args.points_per_job = bbl.remembered_per_job(
        work, args.points_per_job, lambda: plan_jobs(doc, args.params, args.sigmas)[0], looking=looking)
    args.points_per_job, args.plan = plan_jobs(doc, args.params, args.sigmas, args.points_per_job)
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
    out += ['--points-per-job', str(args.points_per_job)]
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
        n_jobs = len(args.plan)
        print(f'scans {args.tag}: {len(args.params)} parameters, {sum(1 for _ in args.plan)} jobs (queue {args.queue}, '
              f'{args.job_slots} slot(s)); b2luigi files and job files in {work}')
        print('  ' + bbl.job_plan_message(n_jobs, args.points_per_job, bbl.SEC_PER_SCAN_POINT, args.queue,
                                          'scan point'))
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
                                  cache=args.cache, per_job=args.points_per_job),
                    workers=workers, ignore_additional_command_line_args=True)


if __name__ == '__main__':
    main()
