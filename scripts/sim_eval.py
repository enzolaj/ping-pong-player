"""Simulator sweep that records which throws the arm blocks.

Throws at a grid of crossing points on the block plane, under several throw conditions, and records
which throws the arm blocked.

Each throw is one full sim_flight_test.py run (real flight_test + real Pi server, simulated cameras
and arm), so the numbers include the real pipeline's latency. Results go to
data/sim_eval/<name>/results.pkl; viz/sim_eval_plots.py turns them into figures and tables.

python3 scripts/sim_eval.py                 # full sweep (143 throws, ~11 min)
python3 scripts/sim_eval.py --quick         # 3x3 grid, baseline only: checks the setup works
"""
import argparse
import itertools
import os
import pickle
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import sim  # sets up import paths
import flight_test

EVAL_DIR = os.path.join(sim.REPO_DIR, 'data', 'sim_eval')
SIM_SCRIPT = os.path.join(sim.REPO_DIR, 'scripts', 'sim_flight_test.py')

# where the ball crosses the block plane (fitter frame, m); one step past the reach box on each
# side (reach: y +-0.25, z 0.025-0.30) so the plots show where coverage ends
CROSS_Y = np.round(np.linspace(-0.30, 0.30, 9), 3)
CROSS_Z = np.round(np.linspace(0.05, 0.35, 7), 3)

RELEASE_X = 1.1          # m in front of the arm: about where the thrower lets go
TOP_DELAY_S = 0.09       # the sim's overhead camera delay (sim/world.py DELAY_S)

# coarse grid for the other conditions (4 x 4, 12 inside reach): the baseline full grid contains
# these points, so rates compared across conditions use only these cells
COARSE_Y = CROSS_Y[1::2]
COARSE_Z = CROSS_Z[::2]

# one heatmap per condition; everything not listed uses BASELINE.
# flight time sets speed (0.92 m to the plane) and, for fixed end points, how much the path sags;
# release height sets whether the ball is still rising or already dropping at the plane
BASELINE = {'flight_time': 0.5, 'release_z': 0.25, 'told_delay': TOP_DELAY_S}
CONDITIONS = {
    'baseline': {},
    'flight 0.35 s': {'flight_time': 0.35},
    'flight 0.70 s': {'flight_time': 0.70},
    'release 0.10 m': {'release_z': 0.10},
    'release 0.45 m': {'release_z': 0.45},
    'no delay correction': {'told_delay': 0.0},
}


def parse_args():
    """Read the sweep name, worker count, time scale and quick mode."""
    p = argparse.ArgumentParser()
    p.add_argument('--name', default=time.strftime('eval_%Y%m%d_%H%M%S'))
    p.add_argument('--workers', type=int, default=4)
    # 4 sims at 0.5 fall 30-150 ms behind; 0.25 keeps it under 5 ms
    p.add_argument('--time-scale', type=float, default=0.25)
    p.add_argument('--quick', action='store_true')
    return p.parse_args()


def planned_runs(quick):
    """Return every throw to simulate: each condition over its grid of crossing points."""
    conditions = {'baseline': {}} if quick else CONDITIONS
    runs = []
    for condition, changes in conditions.items():
        settings = {**BASELINE, **changes}
        cross_y, cross_z = (CROSS_Y, CROSS_Z) if condition == 'baseline' else (COARSE_Y, COARSE_Z)
        if quick:
            cross_y, cross_z = CROSS_Y[::4], CROSS_Z[::3]
        for cross_y_m, cross_z_m in itertools.product(cross_y, cross_z):
            runs.append({'condition': condition, 'cross_y': float(cross_y_m), 'cross_z': float(cross_z_m), **settings})
    return runs


def run_one(run, run_dir, pi_ip, time_scale):
    """Run one simulated throw and boil its recording down to what the plots need."""
    throw = (RELEASE_X, 0.0, run['release_z'], run['cross_y'], run['cross_z'], run['flight_time'])
    command = [sys.executable, SIM_SCRIPT, '--headless', '--time-scale', str(time_scale),
               '--pi-server', 'arm_server', '--pi-ip', pi_ip, '--out-dir', run_dir,
               '--throw', *map(str, throw), '--top-delay', str(run['told_delay'])]
    # own process per throw, so the sim's module patching starts fresh every time
    output = subprocess.run(command, capture_output=True, text=True).stdout
    recording_path = next(line.split('recording: ')[1] for line in output.splitlines() if '[sim] recording:' in line)
    with open(os.path.join(sim.REPO_DIR, recording_path), 'rb') as f:
        recording = pickle.load(f)
    shutil.rmtree(run_dir)

    thrown = recording['throws'][0]
    states = recording['states']
    in_flight = (states[:, 0] >= thrown['t_launch']) & (states[:, 0] <= thrown['t_done'])
    path = np.array([flight_test.table_to_fitter(p) for p in states[in_flight, 1:4][::2]])
    sends_after_launch = [t for t, _ in recording['sends'] if t > thrown['t_launch']]
    crossing = thrown['crossing']
    lags = recording['capture_lags']
    during_flight = (lags[:, 0] >= thrown['t_launch']) & (
        lags[:, 0] <= (crossing['t'] if crossing else thrown['t_done']))
    return {**run,
            'blocked': thrown['blocked'],
            'crossing': crossing,
            'gripper_miss': crossing['gripper_miss'] if crossing else None,
            'path': path.astype(np.float32),   # fitter frame x, y, z at 120 Hz, launch to done
            'apex_z': float(path[:, 2].max()),
            'speed_at_plane': float(np.linalg.norm(np.diff(path[:3], axis=0)[-1]) * 120) if len(path) > 3 else None,
            'first_send_s': sends_after_launch[0] - thrown['t_launch'] if sends_after_launch else None,
            'sends': len(sends_after_launch),
            'capture_lag_ms': recording['capture_lag_ms'],
            'flight_lag_ms': float(1000 * lags[during_flight, 1].max())}   # worst lag while the ball flew


def main():
    """Run all throws in parallel simulators and save the results."""
    args = parse_args()
    out_dir = os.path.join(EVAL_DIR, args.name)
    os.makedirs(out_dir, exist_ok=True)
    runs = planned_runs(args.quick)
    print(f'{len(runs)} throws, {args.workers} at a time, time scale {args.time_scale}', flush=True)

    results = []
    started = time.monotonic()

    def run_and_report(numbered_run):
        number, run = numbered_run
        pi_ip = f'127.0.{number // 200}.{number % 200 + 2}'   # own address per run: see sim/pi_process.py
        result = run_one(run, os.path.join(out_dir, f'run_{number:04d}'), pi_ip, args.time_scale)
        results.append(result)
        elapsed = time.monotonic() - started
        print(f'[{len(results)}/{len(runs)}] {run["condition"]:<20} y {run["cross_y"]:+.3f} z {run["cross_z"]:.3f}  '
              f'{"BLOCKED" if result["blocked"] else "missed "}  flight lag max {result["flight_lag_ms"]:.0f} ms  '
              f'({elapsed / len(results) * (len(runs) - len(results)) / 60:.0f} min left)', flush=True)

    try:
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(run_and_report, enumerate(runs)))
    finally:   # a crash halfway still keeps the throws that finished
        save(out_dir, results, args)


def save(out_dir, results, args):
    """Save the results and sweep settings to results.pkl."""
    with open(os.path.join(out_dir, 'results.pkl'), 'wb') as f:
        pickle.dump({'runs': results, 'cross_y': CROSS_Y, 'cross_z': CROSS_Z, 'coarse_y': COARSE_Y,
                     'coarse_z': COARSE_Z, 'baseline': BASELINE, 'conditions': CONDITIONS,
                     'release_x': RELEASE_X, 'time_scale': args.time_scale}, f)
    print('results:', os.path.relpath(os.path.join(out_dir, 'results.pkl'), sim.REPO_DIR))


if __name__ == '__main__':
    main()
