"""Tests of the b2luigi drivers on synthetic samples: scripts/10b_BBbkg_toys_b2luigi.py (v1-toys-b2luigi, user
2026-12-13) and scripts/11_BBbkg_profile_scans.py (scans, 2026-12-13).

10b: the LSF route
with stand-in bsub / bjobs commands that run b2luigi's job scripts on this machine. Checks: the jobs give the same
toys as 10_BBbkg_toys.run_job; the bsub options (queue, slots, name); a rerun submits nothing; --remerge with a deleted
job file resubmits only that job; b2luigi's own files stay under the work folder; the merge uses exactly the
jobs' files. 11: two jobs (one parameter, both sides) through the same stand-in LSF, the points equal
bbbar_scans.scan_side run here, the merge files and verdict. Both drivers first run one job that writes the samples
cache (samples-cache, 2026-12-14; its own slots), which the other jobs read; test_samples_cache checks the cache and
its fingerprint. Skipped without b2luigi (>= 1.3.0) or bash.

    python3 scripts/tests/test_bbbar_b2luigi.py
"""
import glob
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'tools'))
sys.path.insert(0, HERE)
import bbbar_io as bio                  # noqa: E402
import test_bbbar_tuning as T           # noqa: E402

WRAPPER = os.path.join(ROOT, 'scripts', '10b_BBbkg_toys_b2luigi.py')
SCANS = os.path.join(ROOT, 'scripts', '11_BBbkg_profile_scans.py')

BSUB = r'''#!/bin/bash
# stand-in for LSF bsub: runs the job script in the background and records its exit code (the id under a lock and
# the exit code written atomically: jobs submitted at the same time must not share an id, and bjobs must never read
# a half-written exit code as a failure)
st=$FAKE_LSF_DIR; mkdir -p $st
exec 9>$st/.lock; flock 9
n=$(ls $st | grep -c 'cmd$'); id=$((n + 1000))
echo "$@" > $st/job$id.cmd
flock -u 9
args=("$@"); out=""; err=""
for ((i=0;i<${#args[@]};i++)); do
  case "${args[$i]}" in -oo) out=${args[$((i+1))]};; -eo) err=${args[$((i+1))]};; esac
done
( bash ${args[-1]} > $out 2> $err; echo $? > $st/job$id.rc.tmp; mv $st/job$id.rc.tmp $st/job$id.rc ) 9>&- &
echo "Job <$id> is submitted to queue <l>."
'''
BJOBS = r'''#!/bin/bash
exec python3 - "$FAKE_LSF_DIR" <<'P'
import glob, json, os, sys
rec = []
for c in glob.glob(os.path.join(sys.argv[1], 'job*.cmd')):
    i = os.path.basename(c)[3:-4]
    rc = os.path.join(sys.argv[1], f'job{i}.rc')
    stat = ('DONE' if open(rc).read().strip() == '0' else 'EXIT') if os.path.exists(rc) else 'RUN'
    rec.append(dict(JOBID=i, STAT=stat))
print(json.dumps(dict(RECORDS=rec)))
P
'''


def _available():
    try:
        import b2luigi
    except ImportError:
        return 'b2luigi not installed'
    v = tuple(int(x) for x in b2luigi.__version__.split('.')[:2])
    if v < (1, 3):
        return f'b2luigi {b2luigi.__version__} < 1.3'
    if shutil.which('bash') is None:
        return 'no bash'
    return ''


def _run(d, *extra, script=WRAPPER, args=('--toys', '5', '--per-job', '2'), pickle_name='samples.pkl'):
    env = dict(os.environ, FAKE_LSF_DIR=os.path.join(d, 'lsf'), PATH=os.path.join(d, 'bin') + os.pathsep +
               os.environ['PATH'], B2LUIGI_SETTINGS_JSON=os.path.join(d, 'settings.json'))
    cmd = [sys.executable, '-W', 'ignore', script, '--tuning', os.path.join(d, 'bbbar_tuning_ty.json'), *args,
           '--samples-pickle', os.path.join(d, pickle_name), '--out-dir', os.path.join(d, 'out'),
           '--plot-dir', os.path.join(d, 'plots'), '--work-dir', os.path.join(d, 'work'), '--queue', 's',
           '--job-slots', '2', '--prepare-slots', '3', '--batch', *extra]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=5400)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout + r.stderr


def _jobs(d, prepare=False):
    """The bsub records of the work jobs (prepare=False) or of the samples-cache jobs (prepare=True)."""
    return sorted(j for j in glob.glob(os.path.join(d, 'lsf', 'job*.cmd'))
                  if ('PrepareSamplesTask' in open(j).read()) == prepare)


def _setup(d, s, doc, mt, data=None):
    with open(os.path.join(d, 'bbbar_tuning_ty.json'), 'w') as f:
        json.dump(doc, f, default=float)
    with open(os.path.join(d, 'samples.pkl'), 'wb') as f:
        pickle.dump((s, mt) if data is None else (s, mt, data), f)
    os.makedirs(os.path.join(d, 'bin'))
    for name, text in (('bsub', BSUB), ('bjobs', BJOBS)):
        p = os.path.join(d, 'bin', name)
        with open(p, 'w') as f:
            f.write(text)
        os.chmod(p, 0o755)
    with open(os.path.join(d, 'settings.json'), 'w') as f:
        json.dump(dict(batch_status_cache_ttl=1), f)


def test_v1_toys_b2luigi():
    why = _available()
    if why:
        print(f'test_v1_toys_b2luigi skipped: {why}')
        return
    import importlib.util
    spec = importlib.util.spec_from_file_location('s10', os.path.join(ROOT, 'scripts', '10_BBbkg_toys.py'))
    s10 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s10)
    tun = T._tuning()
    s = T._samples(n_comb=1500, n_hadb=400)
    data = T._data(s)
    mt = T.tf.ctx()['mt']
    with tempfile.TemporaryDirectory() as d:
        doc = tun.run(s, data, T.PRIORS, 'ty', regions=bio.CR_REGIONS, fit_model='kinematic-3d', out_dir=d,
                      plot_dir=d, model_table=mt, plots=False)[0]
        _setup(d, s, doc, mt)
        # a stray job file of the same tag with another split: the b2luigi merge must not read it
        os.makedirs(os.path.join(d, 'out'))
        pd.DataFrame(dict(toy=[0])).to_csv(os.path.join(d, 'out', 'bbbar_toys_ty_0000-0000.csv'), index=False)
        before = set(os.listdir(d))
        _run(d)
        jobs = _jobs(d)
        assert len(jobs) == 3, jobs                                       # toys 0-1, 2-3, 4
        for j in jobs:
            c = open(j).read()
            assert '-q s' in c and '-n 2' in c and '-J toys_ty' in c, c
            assert '-oo ' + os.path.join(d, 'work', 'ty', 'logs') in c, c
        prep = _jobs(d, prepare=True)                                     # one loading job, its own slots
        assert len(prep) == 1 and '-n 3' in open(prep[0]).read(), prep
        caches = glob.glob(os.path.join(d, 'work', 'cache', 'samples_ty_*.pkl'))
        assert len(caches) == 1 and not glob.glob(os.path.join(d, 'work', 'cache', '*.tmp*')), caches
        assert set(os.listdir(d)) - before == {'lsf', 'plots', 'work'}, set(os.listdir(d)) - before
        out = sorted(os.listdir(os.path.join(d, 'out')))
        assert out == ['bbbar_toys_ty.json', 'bbbar_toys_ty_0000-0000.csv', 'bbbar_toys_ty_0000-0001.csv',
                       'bbbar_toys_ty_0002-0003.csv', 'bbbar_toys_ty_0004-0004.csv', 'bbbar_toys_ty_deviance.csv',
                       'bbbar_toys_ty_pulls.csv'], out
        assert os.listdir(os.path.join(d, 'plots')) == ['bbbar_toys_ty.pdf']
        meta = json.load(open(os.path.join(d, 'out', 'bbbar_toys_ty.json')))
        assert meta['job_files'] == ['bbbar_toys_ty_0000-0001.csv', 'bbbar_toys_ty_0002-0003.csv',
                                     'bbbar_toys_ty_0004-0004.csv'] and meta['n_toys'] == 5, meta
        assert meta['written_by'].startswith('scripts/10b_BBbkg_toys_b2luigi.py')
        logs = glob.glob(os.path.join(d, 'work', 'ty', 'logs', '**', 'ToyPartTask', 'stdout'), recursive=True)
        assert len(logs) == 3 and all('gives jobs of about' in open(f).read() and 'jobs for the 200 toys of V1' in open(f).read()
                                      for f in logs), logs                # per-job-hint (2026-12-14)
        # same toys as run_job in this process
        ref = s10.run_job(s, doc, 0, 5, tag='ref', out_dir=os.path.join(d, 'ref'), model_table=mt)
        got = pd.concat([pd.read_csv(os.path.join(d, 'out', f)) for f in meta['job_files']]).set_index('toy')
        ref = ref.set_index('toy')
        for c in [c for c in ref.columns if c.startswith('value_') or c == 'deviance']:
            for k in ref.index:
                assert abs(got.loc[k, c] - ref.loc[k, c]) < 1e-6 * max(1.0, abs(ref.loc[k, c])), (k, c)
        # a rerun submits nothing (the cache is present)
        _run(d)
        assert len(_jobs(d)) == 3 and len(_jobs(d, prepare=True)) == 1
        # a lost job file and --remerge: only that job runs again, then the merge
        os.remove(os.path.join(d, 'out', 'bbbar_toys_ty_0002-0003.csv'))
        mtime = os.path.getmtime(os.path.join(d, 'out', 'bbbar_toys_ty_0000-0001.csv'))
        log = _run(d, '--remerge')
        assert len(_jobs(d)) == 4 and len(_jobs(d, prepare=True)) == 1 and '--remerge: removed' in log
        assert os.path.exists(os.path.join(d, 'out', 'bbbar_toys_ty_0002-0003.csv'))
        assert os.path.getmtime(os.path.join(d, 'out', 'bbbar_toys_ty_0000-0001.csv')) == mtime
        assert os.path.exists(os.path.join(d, 'out', 'bbbar_toys_ty.json'))
        # b2luigi's own files only under the work folder; no temporary files left among the results
        assert not [f for f in os.listdir(os.path.join(d, 'out')) if '.tmp' in f]
        assert os.path.isdir(os.path.join(d, 'work', 'ty', 'logs'))


def test_profile_scans_b2luigi():
    why = _available()
    if why:
        print(f'test_profile_scans_b2luigi skipped: {why}')
        return
    sys.path.insert(0, os.path.join(ROOT, 'scripts', 'tools'))
    import bbbar_model as bm
    import bbbar_scans as bsc
    tun = T._tuning()
    s = T._samples(n_comb=1500, n_hadb=400)
    data = T._data(s)
    mt = T.tf.ctx()['mt']
    with tempfile.TemporaryDirectory() as d:
        doc = tun.run(s, data, T.PRIORS, 'ty', regions=bio.CR_REGIONS, fit_model='kinematic-3d', out_dir=d,
                      plot_dir=d, model_table=mt, plots=False)[0]
        _setup(d, s, doc, mt, data)
        args = ('--params', 'theta', '--sigmas', '0.5', '1.0')
        _run(d, script=SCANS, args=args)
        jobs = _jobs(d)
        tag = 'ty_theta_k' + hashlib.sha1(repr([0.5, 1.0]).encode()).hexdigest()[:6]     # one parameter, own points
        # batch-jobs rule (2026-12-19): 4 points < 100, so one point per job, 4 jobs (each side in 2 chunks)
        assert len(jobs) == 4 and all(f'-J scan_{tag}' in open(j).read() for j in jobs), jobs
        assert len(_jobs(d, prepare=True)) == 1                           # the cache, with the CR data
        base = os.path.join(d, 'out', f'bbbar_scan_{tag}')
        meta = json.load(open(base + '.json'))
        assert meta['reference_matches_tuning'] and meta['n_points'] == 4, meta
        assert meta['criteria']['scan_sigmas'] == [0.5, 1.0]
        assert os.path.exists(os.path.join(d, 'plots', f'bbbar_scan_{tag}.pdf')) and meta['parameters'] == ['theta']
        pts = pd.read_csv(base + '_points.csv')
        summ = pd.read_csv(base + '_summary.csv')
        assert list(summ.parameter) == ['theta'] and len(pts) == 4
        # the same points as scan_side here
        obj = bio.tuning_objective(s, doc, bm.ModelWeights(mt))
        dat = bsc.data_hists(obj, data)
        p = doc['parameters']['theta']
        for side in bsc.SIDES:
            ref = bsc.scan_side(obj, dat, 'theta', side, p['value'], p['error'], limits=bsc.tuning_limits(doc),
                                sigmas=(0.5, 1.0))
            got = pts[pts.side == side].sort_values('k', key=abs)
            assert list(got.k) == list(ref.k)
            # the first chunk starts as the whole side did; the second from the HESSE prediction, not the
            # previous fit: the same minimum within the minimizer's tolerance
            assert abs(got.delta.iloc[0] - ref.delta.iloc[0]) < 1e-5, (got.delta, ref.delta)
            assert (abs(got.delta.to_numpy() - ref.delta.to_numpy()) < 2e-3).all(), (got.delta, ref.delta)
        # the job files stay in the work folder
        assert not [f for f in os.listdir(os.path.join(d, 'out')) if f.startswith(f'bbbar_scan_{tag}_theta')]
        _run(d, script=SCANS, args=args)
        assert len(_jobs(d)) == 4 and len(_jobs(d, prepare=True)) == 1       # nothing resubmitted
        # what a job receives parses back to the same scan (default points as plain numbers, the same tag)
        import importlib.util
        spec = importlib.util.spec_from_file_location('s11', SCANS)
        s11 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(s11)
        for extra in ([], ['--params', 'theta', 's_gap'], ['--sigmas', '1', '0.5'], ['--no-cache'],
                      ['--points-per-job', '3']):
            a1, _ = s11.parse(['--tuning', os.path.join(d, 'bbbar_tuning_ty.json'), '--work-dir', d, *extra])
            fw = s11.forwarded(a1)
            assert not [x for x in fw if 'np.' in x], fw
            a2, rest = s11.parse(fw + ['--batch-runner', '--task-id', 'X'])
            assert (a2.tag, a2.params, a2.sigmas, a2.cache, a2.points_per_job, a2.plan) == \
                (a1.tag, a1.params, a1.sigmas, a1.cache, a1.points_per_job, a1.plan) and '--batch-runner' in rest
            want = 3 if '--points-per-job' in extra else \
                s11.plan_jobs(json.load(open(os.path.join(d, 'bbbar_tuning_ty.json'))), a1.params, a1.sigmas)[0]
            assert a1.points_per_job == want and a1.queue == 's', (extra, a1.points_per_job, want)
            assert len(a1.plan) >= 100 or a1.points_per_job in (1, 3), (extra, len(a1.plan))   # batch-jobs rule
            assert (a1.cache == '') == ('--no-cache' in extra), a1.cache
        # a rerun of the same command keeps the split its first submission recorded (review 2026-12-19)
        assert s11.parse(['--tuning', os.path.join(d, 'bbbar_tuning_ty.json'), '--work-dir', d])[0].points_per_job == 3
        assert s11.parse(['--tuning', os.path.join(d, 'bbbar_tuning_ty.json'), '--work-dir', d,
                          '--dry-run'])[0].points_per_job == 3
        assert s11.parse(['--tuning', os.path.join(d, 'bbbar_tuning_ty.json'), '--work-dir', d, '--params', 'theta',
                          's_gap'])[0].tag != \
            s11.parse(['--tuning', os.path.join(d, 'bbbar_tuning_ty.json'), '--work-dir', d, '--params', 'theta',
                       'k_d1'])[0].tag


def test_samples_cache():
    """bbbar_io samples cache (samples-cache, 2026-12-14): round trip, fingerprint of the tuning, the loading code's
    files and the ntuples (name, size, time), refusal of a cache made from other inputs."""
    s = T._samples(n_comb=300, n_hadb=100)
    data = T._data(s)
    mt = T.tf.ctx()['mt']
    with tempfile.TemporaryDirectory() as d:
        doc = dict(config=dict(fit_model='kinematic-3d', regions=list(bio.CR_REGIONS), channels=['e'],
                               runs=['run1']), binning={}, parameters={})
        tuning = os.path.join(d, 'bbbar_tuning_tc.json')
        json.dump(doc, open(tuning, 'w'))
        sd, wc = os.path.join(d, 'S'), os.path.join(d, 'W_{run}')
        os.makedirs(os.path.join(sd, 'Data'))
        os.makedirs(wc.format(run='run1'))
        nt = os.path.join(wc.format(run='run1'), 'a.root')
        open(nt, 'w').write('x')
        files = bio.sample_input_files(tuning, sd, wc)
        assert files == [os.path.join(sd, '4S_run1_deimos_BDT_e_3.root'), nt,
                         os.path.join(sd, 'Data', '4S_run1_deimos_1.root')], files
        fp = bio.samples_fingerprint(tuning, sd, wc)
        assert len(fp) == 16 and fp == bio.samples_fingerprint(tuning, sd, wc)
        path = bio.samples_cache_path(os.path.join(d, 'work'), tuning, fp)
        assert path == os.path.join(d, 'work', 'cache', f'samples_tc_{fp}.pkl')
        meta = bio.write_samples_cache(path, tuning, sd, wc, fp, loaded=(s, mt, data))
        assert meta['fingerprint'] == fp and meta['with_data'] and os.listdir(os.path.dirname(path)) == \
            [os.path.basename(path)]
        s2, mt2, data2 = bio.read_samples_cache(path, fp)
        for ch in s:
            for r in s[ch]:
                for c, df in s[ch][r].items():
                    if df is not None:
                        assert s2[ch][r][c].equals(df), (ch, r, c)
        assert set(data2) == set(data) and type(mt2) is type(mt)
        # a touched ntuple, another ntuple, a changed tuning: another fingerprint; the old cache is refused
        st = os.stat(nt)
        os.utime(nt, ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))
        fp2 = bio.samples_fingerprint(tuning, sd, wc)
        assert fp2 != fp
        open(os.path.join(wc.format(run='run1'), 'b.root'), 'w').write('y')
        fp3 = bio.samples_fingerprint(tuning, sd, wc)
        doc['config']['runs'] = ['run1', 'run2']
        json.dump(doc, open(tuning, 'w'))
        fp4 = bio.samples_fingerprint(tuning, sd, wc)
        assert len({fp, fp2, fp3, fp4}) == 4
        try:
            bio.read_samples_cache(path, fp4)
        except SystemExit as e:
            assert 'other inputs' in str(e)
        else:
            raise AssertionError('a cache of other inputs was read')
        # the non-ntuple inputs (review 2026-12-14): utilities.py still uses the hashed paths, the PDG table and the
        # decay file are in the list, and a changed BDT model gives another fingerprint
        util_src = open(os.path.join(bio.TOOLS_DIR, 'utilities.py')).read()
        assert bio.SAMPLES_CACHE_LGBM in util_src
        assert bio.SAMPLES_CACHE_PID_DIR.replace('MC16', '{MC}') in util_src
        aux = bio.samples_aux_files()
        assert all(os.path.basename(f) in ' '.join(aux) for f in
                   ('b_mode_pdg_table.csv', 'DECAY_BELLE2_rel08.DEC', 'evt_rel08.pdl')), aux
        lgbm, keep = os.path.join(d, 'lgbm.txt'), bio.SAMPLES_CACHE_LGBM
        try:
            bio.SAMPLES_CACHE_LGBM = lgbm
            open(lgbm, 'w').write('model 1')
            fp5 = bio.samples_fingerprint(tuning, sd, wc)
            assert fp5 != fp4
            os.utime(lgbm, ns=(0, 10 ** 9))
            assert bio.samples_fingerprint(tuning, sd, wc) != fp5
        finally:
            bio.SAMPLES_CACHE_LGBM = keep
        # a failed write leaves neither a cache nor a temporary file
        bad = os.path.join(d, 'work2', 'cache', 'samples_tc_x.pkl')
        try:
            bio.write_samples_cache(bad, tuning, sd, wc, 'x', loaded=(lambda: 0, mt, data))
        except Exception:
            pass
        else:
            raise AssertionError('an unpicklable sample was written')
        assert os.listdir(os.path.dirname(bad)) == []


def main():
    test_samples_cache()
    test_v1_toys_b2luigi()
    test_profile_scans_b2luigi()
    print('test_bbbar_b2luigi.py: passed')


if __name__ == '__main__':
    main()
