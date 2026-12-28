#!/usr/bin/env python3
"""Submit 3_Reconstruction_2611.py to the grid: one project per collection (docs/details/NEXT_REPROCESSING.md, section 5).

In a gbasf2 shell (new login shell without b2setup), in the folder Recon_scripts:

    python3 submit_grid_2611.py --check                 # every collection: does it exist, which experiments, luminosity
    python3 submit_grid_2611.py test                    # print the commands of the small test projects (one job each)
    python3 submit_grid_2611.py test --submit           # submit them; gbasf2 shows a summary and asks before each project
    python3 submit_grid_2611.py data signal --submit    # the full projects of these groups

Groups: data, generic_run1, generic_run2, offres, signal, gap; "test" = one small project of each kind of file.
Without --submit nothing is submitted. A project name can be used only once: after a failed project use --version v2.
The steering files are written to grid_2611/ (not in git): one for MC and one with DATA_TYPE = 'Data'.
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STEERING = os.path.join(HERE, '3_Reconstruction_2611.py')
WORK = os.path.join(HERE, 'grid_2611')
RELEASE = 'light-2611-makemake'
DATA, MC = '/belle/collection/Data/', '/belle/collection/MC/'
CONTINUUM = ['uubar', 'ddbar', 'ssbar', 'ccbar']

# --evtpersec = events / (20 x seconds on KEKCC). Measured 2026-12-28: generic MC 9.9, off-resonance data 17.8. About half of it
# is used, as a reserve for slow computers. On-resonance data, signal and gap MC are guesses: correct them after the test projects.
# gbasf2 takes the events per FILE: with two files per job the value is halved once more
EVTPERSEC = {'data': 6, 'data_offres': 4, 'generic': 5, 'signal': 2}


def projects():
    """List of (group, name, collection, files per job, events per second). Group = name of the group on the command line."""
    out = [('data', 'data_run1_4S', DATA + 'proc16_4S_had_v1', 1, EVTPERSEC['data']),
           ('data', 'data_run2_4S', DATA + 'exp30_to_exp35_had_4S_v1', 1, EVTPERSEC['data']),
           ('data', 'data_run1_offres', DATA + 'proc16_offres_had_v1', 2, EVTPERSEC['data_offres']),
           ('data', 'data_run2_offres', DATA + 'exp30_to_exp35_had_4Soffres_v1', 2, EVTPERSEC['data_offres'])]
    for run, middle, version in (('run1', 'proc16_{}_Run1_4S', 'v2'), ('run2', 'prompt_{}_Run2_4S', 'v1')):
        for q in ['mixed', 'charged'] + CONTINUUM:
            out.append((f'generic_{run}', f'{q}_{run}_4S', f'{MC}MC16rd_{middle.format(q)}_{version}', 1, EVTPERSEC['generic']))
        for q in CONTINUUM:
            out.append(('offres', f'{q}_{run}_offres', f'{MC}MC16rd_{middle.format(q)}_offres_{version}', 1, EVTPERSEC['generic']))
    for event_type in (1163340001, 1163342000, 1163344000):                       # D tau nu, D* tau nu, D** tau nu
        out.append(('signal', f'sig_{event_type}', f'{MC}MC16rd_signal_Signal_{event_type}_v1', 1, EVTPERSEC['signal']))
    with open(os.path.join(HERE, 'gap_samples.json')) as f:
        for s in json.load(f)['samples']:
            if s['collection'] and s['gives_Dplus']:                              # the B+ -> D(*)0 eta samples have no signal D+
                out.append(('gap', f'gap_{s["event_type"]}', s['collection'], 1, EVTPERSEC['signal']))
    return out


# the kinds of files that were not tested locally, and on-resonance data
TEST = ['data_run1_4S', 'data_run2_4S', 'data_run2_offres', 'mixed_run2_4S', 'ccbar_run1_offres', 'sig_1163340001', 'gap_1196700001']


def answer_of(*command):
    """What a gb2 command prints."""
    return subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True).stdout


def search(option, collection):
    return answer_of('gb2_ds_search', 'collection', option, collection)


def first_files(dataset, n):
    """The first n files of a dataset. A dataset can be a whole experiment: a test project must not take all of it."""
    blocks = [x for x in answer_of('gb2_ds_query_datablock', dataset).split() if re.search(r'/sub\d+$', x)]
    block = sorted(blocks)[0] if blocks else dataset + '/sub00'
    answer = answer_of('gb2_ds_query_file', block)
    files = sorted(x for x in answer.split() if x.startswith('/belle/') and x.endswith('.root'))
    if not files:
        print(f'  NO FILES in {block}, answer of gb2_ds_query_file: {answer.strip()[:300]}')
    return files[:n]


def datasets(collection):
    """Datasets of a collection."""
    answer = search('--list_datasets', collection)
    found = [x for x in answer.split() if x.startswith('/belle/') and not x.startswith('/belle/collection')]
    if not found:
        print(f'  NOTHING FOUND, answer of gb2_ds_search: {answer.strip()[:300]}')
    return found


def check(rows):
    for _, name, collection, *_ in rows:
        print(f'{name}: {collection}')
        found = datasets(collection)
        experiments = {}
        for d in found:
            e = re.search(r'/e(\d{4})/', d)
            key = int(e.group(1)) if e else 'unknown'
            experiments[key] = experiments.get(key, 0) + 1
        print(f'  {len(found)} datasets; experiment (datasets): ' + ', '.join(f'{e} ({n})' for e, n in sorted(experiments.items(), key=str)))
        print('  ' + (', '.join(re.findall(r'int_luminosity.*', search('--get_metadata', collection))) or 'no luminosity in the metadata'))
        if name.startswith('data') and 34 in experiments:
            print('  WARNING: experiment 34 has no photon energy bias table, its jobs would stop')
        sys.stdout.flush()


def steering_files():
    """The script as it is for MC, and a copy with DATA_TYPE = 'Data'."""
    with open(STEERING) as f:
        source = f.read()
    assert re.search(r"^DATA_TYPE = 'MC'$", source, flags=re.M), "DATA_TYPE in the script must be 'MC'"
    os.makedirs(WORK, exist_ok=True)
    files = {}
    for kind in ('MC', 'Data'):
        files[kind] = os.path.join(WORK, f'3_Reconstruction_2611_{kind}.py')
        with open(files[kind], 'w') as f:
            f.write(re.sub(r"^DATA_TYPE = 'MC'$", f"DATA_TYPE = '{kind}'", source, flags=re.M))
    return files


def command(row, files, version, file_list=None):
    group, name, collection, n, speed = row
    project = f'lm2611_{version}_{name}'
    assert len(project) <= 32, project
    # grouping by size keeps files of different campaigns in different jobs
    return ['gbasf2', os.path.basename(files['Data' if group == 'data' else 'MC']), '-p', project, '-s', RELEASE,
            *(['--input_dslist', file_list] if file_list else ['-i', collection]), '-n', str(n), '--input_grouping', 'size', '--evtpersec', str(speed)]


def main():
    rows = projects()
    groups = sorted({r[0] for r in rows})
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('groups', nargs='*', help='test, or ' + ', '.join(groups))
    parser.add_argument('--check', action='store_true', help='only look at the collections')
    parser.add_argument('--submit', action='store_true', help='really submit')
    parser.add_argument('--force', action='store_true', help='gbasf2 does not ask before each project')
    parser.add_argument('--version', help='part of the project names (default: v1, for the test projects t1)')
    args = parser.parse_args()
    if set(args.groups) - set(groups) - {'test'} or ('test' in args.groups and len(args.groups) > 1):
        parser.error(f'groups: test alone, or some of {groups}')
    if args.check:
        return check([r for r in rows if not args.groups or r[0] in args.groups])
    if not args.groups:
        parser.error('nothing to do: give --check or the groups')
    files, test = steering_files(), args.groups == ['test']
    print(f'cd {WORK}')
    failed = []
    for row in rows:
        if (row[1] not in TEST) if test else (row[0] not in args.groups):
            continue
        file_list = None
        if test:
            found = datasets(row[2])
            if not found:
                failed.append(row[1])
                continue
            # off-resonance MC: experiment 18, whose first version was made with wrong conditions (check Ecms in the output)
            good = [d for d in found if '/e0034/' not in d]
            dataset = next((d for d in good if row[0] == 'offres' and '/e0018/' in d), (good or found)[0])
            inputs = first_files(dataset, row[3])
            if not inputs:
                failed.append(row[1])
                continue
            file_list = f'files_{row[1]}.txt'
            with open(os.path.join(WORK, file_list), 'w') as f:
                f.write('\n'.join(inputs) + '\n')
            print('# ' + ' '.join(inputs))
        c = command(row, files, args.version or ('t1' if test else 'v1'), file_list)
        print(' '.join(shlex.quote(x) for x in c), flush=True)
        if args.submit and subprocess.run(c + ['--force'] * args.force, cwd=WORK).returncode:
            failed.append(row[1])
    print('\nNot submitted because of an error: ' + ', '.join(failed) if failed else '\nNo errors.')
    if not args.submit:
        print('Only printed. Add --submit to submit.')


if __name__ == '__main__':
    main()
