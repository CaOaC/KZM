"""Plan, preflight and run the common-initial-state N=5000 binding protocol."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
BIN = ROOT / ('kickModel.exe' if os.name == 'nt' else 'kickModel')
STATE = ROOT / 'initial/N5000.txt'
SHA = 'dae0883cb78f64e2427975737b22ef2ff08e011982a2bfe5a4220c3d3876baab'
KI, KII = 0.025, 0.005
START, END = 0.0, 1.0
# Number of binding-rate steps, from the slowest ramp to the fastest.
UPDATES = (550, 184, 55, 6)
DELAY, INTERVAL, TAU, FRAME = 5000, 1000, 10, 100


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def plan(short=False):
    require(digest(STATE) == SHA, 'Unexpected N=5000 input file')
    require(all(math.isfinite(x) and x >= 0 for x in (KI, KII, START, END))
            and START < END, 'Invalid fixed activities or kb bounds')
    delay, interval = (100, 1) if short else (DELAY, INTERVAL)
    rows = []
    for i, count in enumerate(UPDATES):
        require(isinstance(count, int) and count > 0, 'Invalid update count')
        last = delay + interval * count
        total = (last // FRAME + 1) * FRAME * TAU
        require(0 < total <= 2147483647, 'Run time exceeds supported range')
        rows.append(dict(e=i, seed=612100101 + i * 104729, N=5000, L=300,
                         kI=KI, kII=KII, kb_start=START, kb_end=END,
                         kb_updates=count, kb_rate=(END-START)/(interval*TAU*count),
                         ramp_delay_cycles=delay, ramp_interval_cycles=interval,
                         first_update_time=(delay+interval)*TAU, last_update_time=last*TAU,
                         t=total, initial_file='initial/N5000.txt', warm_cycles=0))
    return rows


def table(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def check_log(path, row):
    delay, interval = row['ramp_delay_cycles'], row['ramp_interval_cycles']
    count = row['kb_updates']
    events = [(0, 'initial')]
    events += [(delay + j*interval, 'update') for j in range(1, count+1)]
    events += [(c, 'frame') for c in range(FRAME, row['t']//TAU+1, FRAME)]
    # For equal times 'frame' sorts before 'update'.
    events.sort()
    lines = path.read_text().splitlines()
    require(len(lines) == len(events)+1 and lines[0] == '# cycle time kI kII ksb klb event',
            'Incomplete kb log')
    kb = row['kb_start']
    for (cycle, event), line in zip(events, lines[1:]):
        c, t, ki, kii, short, long, kind = line.split()
        require((int(c), float(t), kind) == (cycle, cycle*TAU, event), line)
        if event == 'update':
            kb = row['kb_start'] + (cycle-delay)*TAU*row['kb_rate']
        for actual, expected in zip((ki, kii, short, long), (row['kI'], row['kII'], kb, kb)):
            require(math.isclose(float(actual), expected, rel_tol=2e-6, abs_tol=1e-12), line)
    return len(events)


def check_frames(output, row):
    reference = [s.split() for s in STATE.read_text().splitlines()]
    require(len(reference) == row['N'], 'Incorrect input length')
    frames = 0
    parts = sorted(output.glob('*.dump.gz'))
    for number, part in enumerate(parts):
        require(('.part%04d.' % number) in part.name and Path(str(part)+'.ready').is_file(),
                'Missing or unsealed trajectory part')
        with gzip.open(part, 'rt') as stream:
            for header in stream:
                time = frames*FRAME*TAU
                require(header.strip() == 'ITEM: TIMESTEP' and float(next(stream)) == time,
                        'Wrong frame time')
                require(next(stream).startswith('ITEM: BOX BOUNDS'), 'Missing box')
                for _ in range(3):
                    next(stream)
                require(next(stream).strip() == 'ITEM: NUMBER OF ATOMS'
                        and int(next(stream)) == row['N']
                        and next(stream).startswith('ITEM: ATOMS id type x y z'), 'Bad frame')
                moved = 0
                kicks = [0, 0]
                for i, ref in enumerate(reference):
                    fields = next(stream).split()
                    require(len(fields) == 10 and fields[:2] == ref[:2], 'Bad particle record')
                    xyz = tuple(map(float, fields[2:5]))
                    require(all(math.isfinite(v) for v in xyz), 'Nonfinite coordinate')
                    moved += (xyz != tuple(map(float, ref[2:5])) or fields[7:] != ref[7:])
                    kicks[0] += int(fields[5])
                    kicks[1] += int(fields[6])
                if frames == 0:
                    require(moved == 0, 'Initial coordinates/images changed')
                if row['kb_start'] == 0 and time <= row['first_update_time']:
                    require(kicks == [0, 0], 'Unexpected kicks at kb=0')
                frames += 1
    require(frames == row['t']//(FRAME*TAU)+1, 'Missing trajectory frames')
    require(moved > 0, 'Frozen trajectory')
    return dict(frames=frames, final_moved=moved, final_kick_counts=kicks)


def execute(directory, row):
    directory.mkdir(parents=True, exist_ok=False)
    (directory/'Input').mkdir()
    (directory/'Output').mkdir()
    state = directory/'Input/interphase.txt'
    shutil.copyfile(STATE, state)
    require(digest(state) == SHA, 'Input copy mismatch')
    table(directory/'params_used.tsv', [row])
    args = [str(BIN), '--input', '--an', str(row['N'])]
    for key in ('N', 'L', 'kI', 'kII', 'e', 'seed', 't', 'warm_cycles',
                'kb_start', 'kb_end', 'kb_updates'):
        args.extend(['--'+key.replace('_', '-'), str(row[key])])
    args.extend(['--ramp-delay', str(row['ramp_delay_cycles']),
                 '--ramp-interval', str(row['ramp_interval_cycles'])])
    save(directory/'command.json', dict(command=args, initial_sha256=SHA))
    print('Starting', directory, flush=True)
    with (directory/'stdout.log').open('w') as out, (directory/'stderr.log').open('w') as err:
        subprocess.run(args, cwd=str(directory), stdout=out, stderr=err, check=True)
    require(('[VALID] Completed requested simulation time %d' % row['t'])
            in (directory/'stdout.log').read_text().splitlines(), 'Incomplete run')
    log_rows = check_log(directory/'Output/kb_vs_time.txt', row)
    result = dict(row, initial_sha256=SHA, log_rows=log_rows,
                  **check_frames(directory/'Output', row))
    save(directory/'DONE.json', result)
    print('Verified', directory.name, result['frames'], 'frames,', log_rows, 'log rows', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'preflight', 'run'])
    parser.add_argument('--index', type=int, choices=range(len(UPDATES)))
    args = parser.parse_args()
    rows = plan()
    if args.action == 'plan':
        table(ROOT/'params.tsv', rows)
        print((ROOT/'params.tsv').read_text())
        return
    validation = ROOT/'validation'
    identity = dict(binary_sha256=digest(BIN), initial_sha256=SHA,
                    script_sha256=digest(Path(__file__)), production=rows)
    if args.action == 'preflight':
        validation.mkdir(exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix='test_', dir=str(validation)))
        tests = [execute(folder/('%06d' % r['e']), r) for r in plan(short=True)]
        save(validation/'PASS.json', dict(identity=identity, tests=tests, path=folder.name))
        print('GPU preflight passed')
    else:
        require(args.index is not None, 'Specify --index for one production run')
        report = json.loads((validation/'PASS.json').read_text())
        require(report['identity'] == identity, 'Binary or config changed. Repeat preflight.')
        execute(ROOT/'runs'/('%06d' % args.index), rows[args.index])


if __name__ == '__main__':
    main()
