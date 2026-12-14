"""Shared b2luigi pieces of the batch drivers 10b (toys) and 11 (profile scans): the prepare-once samples cache
(samples-cache, user 2026-12-14).

PrepareSamplesTask is one batch job that loads, selects, classifies and slims the tuning's samples and the CR data
(bbbar_io.load_tuning_samples) and pickles them to b2luigi_work/cache/samples_<tuning tag>_<fingerprint>.pkl. The
toy and scan jobs require it and read the file instead of the ntuples: the raw WC trees and the BDT evaluation need
more than 4 GB (toy-mem, 2026-12-14), the slim samples far less, and the loading runs once instead of in every job.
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

DEFAULT_PREPARE_SLOTS = 8      # 32 GB on KEKCC: the loading peaked at 19.4 GB (LSF Max Memory, probe 2026-12-14)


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
