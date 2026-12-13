"""V1 toys of the nominal tuning on the KEKCC LSF batch system with b2luigi (>= 1.3.0; b2luigi.belle2.org): one
command submits the toy jobs of scripts/10_BBbkg_toys.py, waits for them and merges them (the same functions, the
same output files and the same toys as running 10_BBbkg_toys.py by hand; toy k always gets the same random numbers).

Run by the analyst (Belle II rule: MC is not passed to agents). From the repository top directory:

    # 1. probe: one job of two toys under its own tag; the job's log (b2luigi_work/memtest/logs/.../stdout) ends
    #    with "timing: loading L s, f s per toy -> --per-job n ..." and its peak memory; LSF adds "Max Memory"
    python3 scripts/10b_BBbkg_toys_b2luigi.py --tuning BBbkg_weights/bbbar_tuning_<tag>_mx.json \
        --toys 2 --per-job 2 --tag memtest --batch
    # 2. check what would run, then submit (8 jobs of 25 toys, then the merge on this machine)
    python3 scripts/10b_BBbkg_toys_b2luigi.py --tuning BBbkg_weights/bbbar_tuning_<tag>_mx.json --dry-run
    python3 scripts/10b_BBbkg_toys_b2luigi.py --tuning BBbkg_weights/bbbar_tuning_<tag>_mx.json --batch

Toys per job (--per-job, default 25 until the probe has run): a job lasts loading + n x fit. n = loading / fit
(printed by the probe) makes the two equal: every job then takes about twice the loading time and the farm spends
at most twice the pure fitting time. Smaller n finishes sooner when enough slots are free but repeats the loading
(and its memory) more often; larger n wastes less but each job runs longer (keep it well inside the queue's run
limit, bqueues -l <queue>). The toys do not depend on n.

Keep the submitting shell open (or run it in screen / tmux): it watches the jobs and starts the merge. If jobs died,
run the same command again: finished jobs are skipped (their CSV exists) and only the missing ones are submitted.
Without --batch the jobs run on this machine (--workers at a time, default 1: each job loads the samples).

Memory: every job loads the samples of the tuning (independent of --per-job). b2luigi's only LSF memory control is
the number of job slots (bsub -n; on KEKCC more slots give a job more memory): --job-slots, default 1. Raise it if the
probe's Max Memory is close to the per-slot limit of the queue (bqueues -l <queue> shows the queue's limits).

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

    def output(self):
        return b2luigi.LocalTarget(s10.part_path(self.tag, self.first, self.n, self.out_dir))

    def run(self):
        t0 = time.time()
        if self.samples_pickle:
            with open(self.samples_pickle, 'rb') as f:
                samples, model_table = pickle.load(f)
        else:
            samples, model_table = s10.load_samples(self.tuning, self.samples_dir, self.wc_dir)
        t1 = time.time()
        s10.run_job(samples, self.tuning, self.first, self.n, tag=self.tag, out_dir=self.out_dir,
                    model_table=model_table, randomize_priors=self.prior_draw)
        print(timing_advice(t1 - t0, (time.time() - t1) / self.n))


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

    def requires(self):
        for first in range(0, self.toys, self.per_job):
            yield ToyPartTask(tuning=self.tuning, tag=self.tag, first=first, n=min(self.per_job, self.toys - first),
                              prior_draw=self.prior_draw, out_dir=self.out_dir, samples_dir=self.samples_dir,
                              wc_dir=self.wc_dir, samples_pickle=self.samples_pickle)

    def output(self):
        return b2luigi.LocalTarget(s10.merge_paths(self.tag, self.out_dir, self.plot_dir)['json'])

    def run(self):
        files = [t.path for t in luigi.task.flatten(self.input())]
        s10.merge(self.tuning, self.tag, out_dir=self.out_dir, plot_dir=self.plot_dir, files=files,
                  randomize_priors=self.prior_draw,
                  written_by='scripts/10b_BBbkg_toys_b2luigi.py (10_BBbkg_toys.merge)')


def timing_advice(load_s, fit_s):
    """Toys per job such that the job spends about as long fitting as loading (each job then costs at most twice
    its fitting time, and a job lasts about twice the loading time)."""
    n = max(1, int(round(load_s / fit_s))) if fit_s > 0 else 1
    return (f'timing: loading {load_s:.0f} s, {fit_s:.0f} s per toy -> --per-job {n} balances the two '
            f'(job about {load_s + n * fit_s:.0f} s); peak memory {s10.peak_memory_gb():.2f} GB')


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tuning', required=True, help='nominal tuning JSON')
    ap.add_argument('--toys', type=int, default=200, help='number of toys (default 200, the V1 criterion)')
    ap.add_argument('--per-job', type=int, default=25, help='toys per batch job (default 25)')
    ap.add_argument('--no-prior-draw', action='store_true', help='keep the prior measurements at the tuned values')
    ap.add_argument('--tag', default=None, help='default: the tuning tag (+ _nopriordraw with --no-prior-draw)')
    ap.add_argument('--samples-dir', default=SAMPLES_DIR)
    ap.add_argument('--wc-dir', default=WC_DIR)
    ap.add_argument('--out-dir', default=s10.OUT_DIR, help=argparse.SUPPRESS)
    ap.add_argument('--plot-dir', default=s10.PLOT_DIR, help=argparse.SUPPRESS)
    ap.add_argument('--samples-pickle', default='', help=argparse.SUPPRESS)    # tests only
    ap.add_argument('--work-dir', default=WORK_DIR, help="b2luigi's logs and task files (default b2luigi_work/)")
    ap.add_argument('--queue', default='l', help='LSF queue (default l)')
    ap.add_argument('--job-slots', type=int, default=1, help='LSF slots per job, i.e. memory on KEKCC (default 1)')
    ap.add_argument('--workers', type=int, default=None,
                    help='jobs at a time (default: all jobs with --batch, 1 without)')
    ap.add_argument('--remerge', action='store_true', help='delete the merge JSON first, so the merge runs again')
    args, rest = ap.parse_known_args(argv)
    if args.toys < 1 or args.per_job < 1:
        ap.error('--toys and --per-job must be positive')
    for k in ('tuning', 'out_dir', 'plot_dir', 'work_dir', 'samples_pickle', 'samples_dir', 'wc_dir'):   # jobs start in scripts/
        if getattr(args, k):
            setattr(args, k, os.path.abspath(getattr(args, k)))
    args.tag = args.tag or s10.default_tag(args.tuning, not args.no_prior_draw)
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
    b2luigi.set_setting('job_name', f'toys_{args.tag}'[:60])
    b2luigi.set_setting('task_cmd_additional_args', forwarded(args))


def root_task(args):
    return ToyMergeTask(tuning=args.tuning, tag=args.tag, toys=args.toys, per_job=args.per_job,
                        prior_draw=not args.no_prior_draw, out_dir=args.out_dir, plot_dir=args.plot_dir,
                        samples_dir=args.samples_dir, wc_dir=args.wc_dir, samples_pickle=args.samples_pickle)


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
        print(f'toys {args.tag}: {args.toys} toys in {n_jobs} jobs of up to {args.per_job}; queue {args.queue}, '
              f'{args.job_slots} slot(s) per job; b2luigi files in {os.path.join(args.work_dir, args.tag)}')
        workers = args.workers or (n_jobs if '--batch' in rest else 1)
    else:
        workers = 1
    if argv is not None:              # called from Python (tests): b2luigi reads its flags from sys.argv
        sys.argv = [sys.argv[0]] + list(argv)
    b2luigi.process(root_task(args), workers=workers, ignore_additional_command_line_args=True)


if __name__ == '__main__':
    main()
