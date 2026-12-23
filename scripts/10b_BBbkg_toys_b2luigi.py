"""V1 toys of the nominal tuning on the KEKCC LSF batch system with b2luigi (>= 1.3.0; b2luigi.belle2.org): one
command submits the toy jobs of scripts/10_BBbkg_toys.py, waits for them and merges them (the same functions, the
same output files and the same toys as running 10_BBbkg_toys.py by hand; toy k always gets the same random numbers).

Run by the analyst (Belle II rule: MC is not passed to agents). From the repository top directory:

    # 1. probe: the samples-cache job, then one job of two toys under its own tag; the toy job's log
    #    (b2luigi_work/memtest/logs/.../stdout) ends with "timing: reading L s, f s per toy -> --per-job n ..." and
    #    its peak memory; LSF adds "Max Memory" (the cache job's log the same for the loading)
    python3 scripts/10b_BBbkg_toys_b2luigi.py --tuning BBbkg_weights/bbbar_tuning_<tag>_mx.json \
        --toys 2 --per-job 2 --tag memtest --batch
    # 2. check what would run, then submit (jobs of --per-job toys, then the merge on this machine)
    python3 scripts/10b_BBbkg_toys_b2luigi.py --tuning BBbkg_weights/bbbar_tuning_<tag>_mx.json --dry-run
    python3 scripts/10b_BBbkg_toys_b2luigi.py --tuning BBbkg_weights/bbbar_tuning_<tag>_mx.json --batch

Toys per job (--per-job; batch-jobs rule, user 2026-12-19, scripts/tools/bbbar_b2luigi.py): by default the
submitting command chooses n so that there are at least 100 jobs (bbbar_b2luigi.MIN_JOBS) and no job is longer than
1 hour (MAX_JOB_HOURS) at about 11 min per toy (SEC_PER_TOY): the 200 toys of V1 run as 100 jobs of 2 toys, about
27 min each (25 per job took more than 4 hours, tilt-chain-1219; 5 per job, toy-jobs, gave 40 jobs). A job lasts
reading + n x fit; with the samples cache the reading takes about a second (probe 2026-12-14: 0.6 s; 663 s per toy).
The probe prints the n of the rule for its measured time per toy (per-job-hint, 2026-12-14). Queue (--queue, default
s): KEKCC s runs up to 800 jobs per user at a higher priority than l, with a CPU limit of 150 min per job (l: 1200
min); the command warns when a job would come close to it or break the rule. The toys do not depend on n, but the
job files are named by their first and last toy, so a rerun keeps the --per-job its first submission recorded
(b2luigi_work/<tag>/per_job.json); pass --per-job to change it.

Keep the submitting shell open (or run it in screen / tmux): it watches the jobs and starts the merge. If jobs died,
run the same command again: finished jobs are skipped (their CSV exists) and only the missing ones are submitted.
Without --batch the jobs run on this machine (--workers at a time, default 1: each job loads the samples).

Samples cache and memory (samples-cache, 2026-12-14): one job (PrepareSamplesTask, --prepare-slots, default 8 = 32
GB on KEKCC, at most 12 on queue s; trees read in chunks since 2026-12-23, chunk-load) loads, selects, classifies and slims the
tuning's samples and the CR data once and pickles them to b2luigi_work/cache/samples_<tuning tag>_<fingerprint>.pkl;
the toy jobs read that file (--job-slots, default 1). Reading the raw WC trees and evaluating the BDT needs more
than 4 GB (toy-mem: one slot was killed at 4 GB), the slim samples far less. The fingerprint covers the tuning JSON,
the loading code and the ntuples (name, size, time): after a change the next command prepares a new cache, and a job
refuses a cache made from other inputs. Toys and the profile scans (11) of the same tuning share the cache. Old
caches are not removed: delete b2luigi_work/cache/ when they are no longer needed. --no-cache: every job loads the
ntuples itself (then give --job-slots as many slots as the loading needs). b2luigi's only LSF memory control is the
number of job slots (bsub -n; on KEKCC more slots give a job more memory); bqueues -l <queue> shows the queue's
limits.

Files:
  - results (the ones to commit), at fixed names: the job tables BBbkg_weights/bbbar_toys_<tag>_<first>-<last>.csv,
    the merge BBbkg_weights/bbbar_toys_<tag>_pulls.csv, _deviance.csv, .json and
    Notebooks/Plotting/plots/bbbar_toys/bbbar_toys_<tag>.pdf. b2luigi's add_to_output (parameter-named folders) is not
    used, so no new folders appear among the results.
  - b2luigi's own files (job logs, executable wrappers, parameter folders) all go to b2luigi_work/<tag>/ (or
    --work-dir), which git ignores; nothing there is committed.
  - the merge JSON is written last: when it exists, the merge is done and b2luigi will not redo it. To merge again
    (e.g. after adding toys with a larger --toys) pass --remerge.

Options b2luigi reads from the same command line: --batch, --dry-run, --show-output, --test (all legacy-mode flags of
b2luigi; b2luigi >= 1.3.0 keeps them). The batch jobs restart this script with --batch-runner --task-id <id> and the
options that define the toys (passed on by the task_cmd_additional_args setting).

Needs: b2luigi, and what scripts/10_BBbkg_toys.py needs.
"""
import argparse
import importlib.util
import os
import pickle
import sys
import time

import b2luigi
import luigi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location('bbbar_toys_script', os.path.join(ROOT, 'scripts', '10_BBbkg_toys.py'))
s10 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s10)
import bbbar_b2luigi as bbl          # noqa: E402  (scripts/tools is on the path through 10_BBbkg_toys)

WORK_DIR = os.path.join(ROOT, 'b2luigi_work')
SAMPLES_DIR = '/home/belle/zhangboy/inclusive_R_D/Samples'
WC_DIR = '/home/belle/zhangboy/inclusive_R_D/Samples/MC16rd/4S_{run}_deimos_1'


class ToyPartTask(b2luigi.Task):
    """Toys first .. first + n - 1 of a tag (one batch job): 10_BBbkg_toys.run_job."""
    tuning = b2luigi.Parameter(hashed=True)       # a path: hashed in b2luigi's folder names
    tag = b2luigi.Parameter()
    first = b2luigi.IntParameter()
    n = b2luigi.IntParameter()
    prior_draw = b2luigi.BoolParameter(default=True)
    out_dir = b2luigi.Parameter(default=s10.OUT_DIR, significant=False)
    samples_dir = b2luigi.Parameter(default=SAMPLES_DIR, significant=False)
    wc_dir = b2luigi.Parameter(default=WC_DIR, significant=False)
    samples_pickle = b2luigi.Parameter(default='', significant=False)   # tests only: pickled (samples, model table)
    cache = b2luigi.Parameter(default='', significant=False)   # the samples cache ('' = load the ntuples here)

    def requires(self):
        if self.cache:
            yield bbl.PrepareSamplesTask(tuning=self.tuning, cache=self.cache, samples_dir=self.samples_dir,
                                         wc_dir=self.wc_dir, samples_pickle=self.samples_pickle)

    def output(self):
        return b2luigi.LocalTarget(s10.part_path(self.tag, self.first, self.n, self.out_dir))

    def run(self):
        t0 = time.time()
        if self.cache:
            samples, model_table, data = bbl.read_cache(self.cache, self.tuning, self.samples_dir, self.wc_dir)
            del data                                       # the toys draw their own data
        elif self.samples_pickle:
            with open(self.samples_pickle, 'rb') as f:
                samples, model_table = pickle.load(f)[:2]
        else:
            samples, model_table = s10.load_samples(self.tuning, self.samples_dir, self.wc_dir)
        t1 = time.time()
        s10.run_job(samples, self.tuning, self.first, self.n, tag=self.tag, out_dir=self.out_dir,
                    model_table=model_table, randomize_priors=self.prior_draw)
        print(timing_advice(t1 - t0, (time.time() - t1) / self.n, toys=200))


class ToyMergeTask(b2luigi.Task):
    """All jobs of a tag, then 10_BBbkg_toys.merge on exactly their files (runs on the submitting machine)."""
    batch_system = 'local'
    tuning = b2luigi.Parameter(hashed=True)       # a path: hashed in b2luigi's folder names
    tag = b2luigi.Parameter()
    toys = b2luigi.IntParameter()
    per_job = b2luigi.IntParameter()
    prior_draw = b2luigi.BoolParameter(default=True)
    out_dir = b2luigi.Parameter(default=s10.OUT_DIR, significant=False)
    plot_dir = b2luigi.Parameter(default=s10.PLOT_DIR, significant=False)
    samples_dir = b2luigi.Parameter(default=SAMPLES_DIR, significant=False)
    wc_dir = b2luigi.Parameter(default=WC_DIR, significant=False)
    samples_pickle = b2luigi.Parameter(default='', significant=False)
    cache = b2luigi.Parameter(default='', significant=False)

    def requires(self):
        for first in range(0, self.toys, self.per_job):
            yield ToyPartTask(tuning=self.tuning, tag=self.tag, first=first, n=min(self.per_job, self.toys - first),
                              prior_draw=self.prior_draw, out_dir=self.out_dir, samples_dir=self.samples_dir,
                              wc_dir=self.wc_dir, samples_pickle=self.samples_pickle, cache=self.cache)

    def output(self):
        return b2luigi.LocalTarget(s10.merge_paths(self.tag, self.out_dir, self.plot_dir)['json'])

    def run(self):
        files = [t.path for t in luigi.task.flatten(self.input())]
        s10.merge(self.tuning, self.tag, out_dir=self.out_dir, plot_dir=self.plot_dir, files=files,
                  randomize_priors=self.prior_draw,
                  written_by='scripts/10b_BBbkg_toys_b2luigi.py (10_BBbkg_toys.merge)')


def plan_per_job(toys, sec_per_toy=bbl.SEC_PER_TOY):
    """Toys per job of the batch-jobs rule (user 2026-12-19): at least bbl.MIN_JOBS jobs, none longer than
    bbl.MAX_JOB_HOURS."""
    return bbl.per_job_for(toys, sec_per_toy)


def timing_advice(load_s, fit_s, toys=None):
    """The toys per job of the batch-jobs rule for the measured time per toy (with the samples cache the reading
    takes about a second; per-job-hint, user 2026-12-14; rule 2026-12-19)."""
    n = plan_per_job(toys or bbl.MIN_JOBS, fit_s) if fit_s > 0 else 1
    jobs = f', {-(-toys // n)} jobs for the {toys} toys of V1' if toys else ''
    return (f'timing: reading {load_s:.0f} s, {fit_s:.0f} s per toy -> --per-job {n} gives jobs of about '
            f'{(load_s + n * fit_s) / 3600:.1f} h{jobs}; peak memory {s10.peak_memory_gb():.2f} GB')


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tuning', required=True, help='nominal tuning JSON')
    ap.add_argument('--toys', type=int, default=200, help='number of toys (default 200, the V1 criterion)')
    ap.add_argument('--per-job', type=int, default=None, help='toys per batch job (default: the batch-jobs rule, at '
                    'least 100 jobs and at most 1 hour each; 2 for 200 toys)')
    ap.add_argument('--no-prior-draw', action='store_true', help='keep the prior measurements at the tuned values')
    ap.add_argument('--tag', default=None, help='default: the tuning tag (+ _nopriordraw with --no-prior-draw)')
    ap.add_argument('--samples-dir', default=SAMPLES_DIR)
    ap.add_argument('--wc-dir', default=WC_DIR)
    ap.add_argument('--out-dir', default=s10.OUT_DIR, help=argparse.SUPPRESS)
    ap.add_argument('--plot-dir', default=s10.PLOT_DIR, help=argparse.SUPPRESS)
    ap.add_argument('--samples-pickle', default='', help=argparse.SUPPRESS)    # tests only
    ap.add_argument('--work-dir', default=WORK_DIR, help="b2luigi's logs and task files (default b2luigi_work/)")
    ap.add_argument('--queue', default=bbl.DEFAULT_QUEUE, help='LSF queue (default s: up to 800 jobs per user, 150 '
                    'min CPU limit; l for long jobs; batch-jobs rule 2026-12-19)')
    ap.add_argument('--job-slots', type=int, default=1, help='LSF slots per toy job, i.e. memory on KEKCC (default 1)')
    ap.add_argument('--prepare-slots', type=int, default=bbl.DEFAULT_PREPARE_SLOTS,
                    help=f'LSF slots of the one job that prepares the samples cache (default {bbl.DEFAULT_PREPARE_SLOTS})')
    ap.add_argument('--no-cache', action='store_true',
                    help='no samples cache: every toy job loads the ntuples itself (needs about as many slots as '
                         '--prepare-slots)')
    ap.add_argument('--cache', default=None, help=argparse.SUPPRESS)   # set by the submitting command for the jobs
    ap.add_argument('--workers', type=int, default=None,
                    help='jobs at a time (default: all jobs with --batch, 1 without)')
    ap.add_argument('--remerge', action='store_true', help='delete the merge JSON first, so the merge runs again')
    args, rest = ap.parse_known_args(argv)
    if args.per_job is not None and args.per_job < 1:
        ap.error('--toys and --per-job must be positive')
    for k in ('tuning', 'out_dir', 'plot_dir', 'work_dir', 'samples_pickle', 'samples_dir', 'wc_dir'):   # jobs start in scripts/
        if getattr(args, k):
            setattr(args, k, os.path.abspath(getattr(args, k)))
    args.tag = args.tag or s10.default_tag(args.tuning, not args.no_prior_draw)
    if args.toys < 1:
        ap.error('--toys and --per-job must be positive')
    # the batch-jobs rule (the jobs get it with --per-job); a rerun keeps the first submission's value
    args.per_job = bbl.remembered_per_job(os.path.join(os.path.abspath(args.work_dir), args.tag), args.per_job,
                                          lambda: plan_per_job(args.toys),
                                          looking=bool({'--dry-run', '--show-output'} & set(rest)))
    if args.toys < 1 or args.per_job < 1:
        ap.error('--toys and --per-job must be positive')
    if args.no_cache:
        args.cache = ''
    elif not args.cache:                       # the submitting command; the jobs get it with --cache
        args.cache = bbl.cache_for(args)
    return args, rest


def forwarded(args):
    """The options that define the task graph, as a batch job must see them to find its task."""
    out = ['--tuning', args.tuning, '--toys', str(args.toys), '--per-job', str(args.per_job), '--tag', args.tag,
           '--samples-dir', args.samples_dir, '--wc-dir', args.wc_dir, '--out-dir', args.out_dir,
           '--plot-dir', args.plot_dir, '--work-dir', args.work_dir]
    if args.no_prior_draw:
        out.append('--no-prior-draw')
    if args.samples_pickle:
        out += ['--samples-pickle', args.samples_pickle]
    out += ['--no-cache'] if args.no_cache else ['--cache', args.cache, '--prepare-slots', str(args.prepare_slots)]
    return out


def configure(args):
    """b2luigi settings: everything of b2luigi's own under work_dir/<tag>/, LSF queue, slots and job name. The
    jobs start in scripts/ (b2luigi's default working_dir, the folder of this script) with this script's
    interpreter (b2luigi's default executable: the python3 that runs this command)."""
    work = os.path.join(args.work_dir, args.tag)
    b2luigi.set_setting('result_dir', os.path.join(work, 'results'))
    b2luigi.set_setting('log_dir', os.path.join(work, 'logs'))
    b2luigi.set_setting('task_file_dir', os.path.join(work, 'task_files'))
    b2luigi.set_setting('batch_system', 'lsf')
    b2luigi.set_setting('queue', args.queue)
    b2luigi.set_setting('job_slots', args.job_slots)
    bbl.PrepareSamplesTask.job_slots = args.prepare_slots      # the one loading job (samples-cache)
    b2luigi.set_setting('job_name', f'toys_{args.tag}'[:60])
    b2luigi.set_setting('task_cmd_additional_args', forwarded(args))


def root_task(args):
    return ToyMergeTask(tuning=args.tuning, tag=args.tag, toys=args.toys, per_job=args.per_job,
                        prior_draw=not args.no_prior_draw, out_dir=args.out_dir, plot_dir=args.plot_dir,
                        samples_dir=args.samples_dir, wc_dir=args.wc_dir, samples_pickle=args.samples_pickle,
                        cache=args.cache)


def main(argv=None):
    args, rest = parse(argv)
    batch_runner = '--batch-runner' in rest
    configure(args)
    looking = bool({'--dry-run', '--show-output'} & set(rest))       # these only list: change nothing
    if args.remerge and not batch_runner and not looking:
        path = s10.merge_paths(args.tag, args.out_dir, args.plot_dir)['json']
        if os.path.exists(path):
            os.remove(path)
            print(f'--remerge: removed {path}')
    if not batch_runner:
        n_jobs = -(-args.toys // args.per_job)
        print(f'toys {args.tag}: {args.toys} toys; queue {args.queue}, {args.job_slots} slot(s) per job; b2luigi '
              f'files in {os.path.join(args.work_dir, args.tag)}')
        print('  ' + bbl.job_plan_message(n_jobs, args.per_job, bbl.SEC_PER_TOY, args.queue, 'toy'))
        if args.cache:
            print(f'samples cache {args.cache}: ' + ('present' if os.path.exists(args.cache) else
                  f'prepared first by one job with {args.prepare_slots} slot(s)'))
        workers = args.workers or (n_jobs if '--batch' in rest else 1)
    else:
        workers = 1
    if argv is not None:              # called from Python (tests): b2luigi reads its flags from sys.argv
        sys.argv = [sys.argv[0]] + list(argv)
    b2luigi.process(root_task(args), workers=workers, ignore_additional_command_line_args=True)


if __name__ == '__main__':
    main()
