"""Shared b2luigi pieces of the batch drivers 10b (toys) and 11 (profile scans): the prepare-once samples cache
(samples-cache, user 2026-12-14) and the batch-jobs rule (user 2026-12-19: at least MIN_JOBS jobs on queue s, each
under MAX_JOB_HOURS; per_job_for, job_plan_message).

PrepareSamplesTask is one batch job that loads, selects, classifies and slims the tuning's samples and the CR data
(bbbar_io.load_tuning_samples) and pickles them to b2luigi_work/cache/samples_<tuning tag>_<fingerprint>.pkl. The
toy and scan jobs require it and read the file instead of the ntuples: the raw trees and the BDT evaluation need
more than 4 GB (toy-mem, 2026-12-14; read in chunks since 2026-12-23, chunk-load), the slim samples far less, and the
loading runs once instead of in every job.
The job gets its own LSF slots (PrepareSamplesTask.job_slots, set by the drivers' --prepare-slots); the toy and scan
jobs keep --job-slots. The fingerprint (bbbar_io.samples_fingerprint) covers the tuning JSON, the loading code and
the ntuples (name, size, time): a change gives a new cache file, and a job refuses a cache whose inputs changed
after it was made. Toys and scans of the same tuning share one cache.
"""
import os
import pickle
import time

import b2luigi

import bbbar_io as bio

DEFAULT_PREPARE_SLOTS = 8      # 32 GB on KEKCC (4 GB per slot; queues s, l and h take at most 12 slots per job). The
                               # loading peaked at 19.4 GB in the probe of 2026-12-14, before it read in chunks

# batch-jobs rule (user 2026-12-19): use the batch system fully. KEKCC queue s runs up to 800 jobs per user at a higher
# priority than l (s: CPU limit 150 min per job, run limit 300 min; l: 1200 / 2400 min; bqueues -l, analyst
# 2026-12-19), so every b2luigi driver submits at least MIN_JOBS jobs on s, each well under MAX_JOB_HOURS, and adjusts
# the work per job to that (--per-job, --points-per-job).
DEFAULT_QUEUE = 's'
MIN_JOBS = 100
MAX_JOB_HOURS = 1.0
S_QUEUE_CPU_MINUTES = 150
SEC_PER_TOY = 665.0            # one toy fit (probe-1214: 662 s; 25-toy jobs took > 4 h on 2026-12-18)
SEC_PER_SCAN_POINT = 600.0     # one profile-scan fit: assumed (not yet measured; the scan jobs print it), kept equal
                               # to a toy fit to stay on the safe side
JOB_OVERHEAD_SEC = 300.0       # per job besides the fits: start, cache read, objective, reference fit (headroom;
                               # review 2026-12-19: a job planned at exactly 60 min of fits ran over 1 h)


def per_job_for(n_items, sec_per_item, min_jobs=MIN_JOBS, max_hours=MAX_JOB_HOURS):
    """Items per job for the batch-jobs rule: at least min_jobs jobs when there are that many items (else one item
    per job), and no job longer than max_hours at sec_per_item; the smaller of the two, at least 1."""
    by_jobs = max(1, n_items // min_jobs)
    by_time = max(1, int((max_hours * 3600 - JOB_OVERHEAD_SEC) // sec_per_item)) if sec_per_item > 0 else by_jobs
    return max(1, min(by_jobs, by_time))


def job_plan_message(n_jobs, per_job, sec_per_item, queue, what='item'):
    """One line for the submitting command: jobs, expected length, and warnings against the rule and queue s."""
    hours = (per_job * sec_per_item + JOB_OVERHEAD_SEC) / 3600
    msg = (f'{n_jobs} jobs of up to {per_job} {what}(s), about {hours * 60:.0f} min each (at {sec_per_item:.0f} s per '
           f'{what} + {JOB_OVERHEAD_SEC / 60:.0f} min per job)')
    if n_jobs < MIN_JOBS:
        msg += f'; WARNING: fewer than {MIN_JOBS} jobs (batch-jobs rule)'
    if hours > MAX_JOB_HOURS:
        msg += f'; WARNING: longer than {MAX_JOB_HOURS:g} h per job (batch-jobs rule)'
    if queue == 's' and hours * 60 > 0.8 * S_QUEUE_CPU_MINUTES:
        msg += f'; WARNING: close to the s queue\'s {S_QUEUE_CPU_MINUTES} min CPU limit (use --queue l or fewer per job)'
    return msg


def peak_memory_gb():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def cache_for(args):
    """The cache path of a driver's options: work_dir/cache/samples_<tag>_<fingerprint>.pkl."""
    fp = bio.samples_fingerprint(args.tuning, args.samples_dir, args.wc_dir)
    return bio.samples_cache_path(args.work_dir, args.tuning, fp)


def read_cache(cache, tuning, samples_dir, wc_dir):
    """(samples, ModelTable, data) of a job; stops if the inputs changed since the cache was made."""
    t0 = time.time()
    out = bio.read_samples_cache(cache, bio.samples_fingerprint(tuning, samples_dir, wc_dir))
    print(f'samples cache read in {time.time() - t0:.1f} s ({os.path.getsize(cache) / 1024 ** 3:.2f} GB on disk); '
          f'peak memory {peak_memory_gb():.2f} GB')
    return out


class PrepareSamplesTask(b2luigi.Task):
    """Load the tuning's samples and CR data once and pickle them (one batch job with its own slots)."""
    job_slots = DEFAULT_PREPARE_SLOTS          # b2luigi reads per-task settings from the task (the drivers set it)
    tuning = b2luigi.Parameter(hashed=True)
    cache = b2luigi.Parameter(hashed=True)
    samples_dir = b2luigi.Parameter(significant=False)
    wc_dir = b2luigi.Parameter(significant=False)
    samples_pickle = b2luigi.Parameter(default='', significant=False)   # tests only: (samples, ModelTable[, data])

    def output(self):
        return b2luigi.LocalTarget(self.cache)

    def run(self):
        fp = bio.samples_fingerprint(self.tuning, self.samples_dir, self.wc_dir)
        if os.path.basename(self.cache) != os.path.basename(bio.samples_cache_path('', self.tuning, fp)):
            raise SystemExit(f'the inputs changed since the command was started (fingerprint now {fp}): run the '
                             'command again')
        if os.path.exists(self.cache):    # another command's prepare job (toys and scans together) finished first
            print(f'samples cache already written by another job: {self.cache}')
            return
        loaded = None
        if self.samples_pickle:
            with open(self.samples_pickle, 'rb') as f:
                got = pickle.load(f)
            loaded = (got[0], got[1], got[2] if len(got) > 2 else None)
        meta = bio.write_samples_cache(self.cache, self.tuning, self.samples_dir, self.wc_dir, fp, loaded)
        print(f'samples cache written: {self.cache} ({os.path.getsize(self.cache) / 1024 ** 3:.2f} GB); loading '
              f'{meta["load_seconds"]:.0f} s; peak memory {peak_memory_gb():.2f} GB')


def remembered_per_job(work, given, compute, looking=False):
    """The work per job of a run (review 2026-12-19): given on the command line -> that; else the value this run's
    work folder recorded at its first submission (so rerunning the same command after a change of the rule's
    constants keeps the job files and submits only the missing jobs); else compute(). Recorded in
    work/per_job.json unless only looking (--dry-run / --show-output)."""
    import json
    path = os.path.join(work, 'per_job.json')
    if given is not None:
        value = int(given)
    elif os.path.exists(path):
        value = int(json.load(open(path))['per_job'])
        print(f'work per job {value}: recorded by the first submission in {path} (pass --per-job / '
              '--points-per-job to change it; the job files then change)')
    else:
        value = int(compute())
    if not looking:
        os.makedirs(work, exist_ok=True)
        if not os.path.exists(path) or int(json.load(open(path))['per_job']) != value:
            with open(path, 'w') as f:
                json.dump(dict(per_job=value), f)
    return value
