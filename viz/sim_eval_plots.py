"""Figures and a summary table from a scripts/sim_eval.py sweep.

python3 viz/sim_eval_plots.py data/sim_eval/<name>/results.pkl
  -> viz/figures/SimEval{Hero,Grids,SideViews,Rates}.png and data/sim_eval/<name>/summary.md
"""
import os
import pickle
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from report_plots import INK, MUTED, ROBOT, save

BLOCKED = '#22A884'   # green; with red, passes the CVD check (deutan dE 12)
MISSED = '#C8372D'    # red; missed throws also get an x / dashed line so color is never the only cue
BLOCK_PLANE_X = 0.18
REACH_Y = 0.25
REACH_Z = (0.025, 0.30)
PATH_HZ = 120


def inside_reach(run):
    """Return whether a throw was aimed inside the arm's reach box."""
    return abs(run['cross_y']) <= REACH_Y + 1e-9 and REACH_Z[0] <= run['cross_z'] <= REACH_Z[1] + 1e-9


def success_rate(runs):
    """Return the percentage of throws blocked (nan if there are none)."""
    return 100 * np.mean([r['blocked'] for r in runs]) if runs else float('nan')


def flight_part(run):
    """Ball path from release until it hits the arm, or until it's 8 cm past the plane."""
    path = run['path']
    bounced_back = np.nonzero(np.diff(path[:, 0]) > 0)[0]   # x rising again: it hit the arm
    past = np.nonzero(path[:, 0] < BLOCK_PLANE_X - (0.0 if run['blocked'] else 0.08))[0]
    end = min([len(path)] + [i + 1 for i in (bounced_back[:1].tolist() + past[:1].tolist())])
    return path[:end]


def on_coarse_grid(run, data):
    """Return whether a throw was aimed at a point of the coarse grid shared by all conditions."""
    return np.isclose(data['coarse_y'], run['cross_y']).any() and np.isclose(data['coarse_z'], run['cross_z']).any()


def plane_grid(ax, runs, cross_y, cross_z, label_miss=True):
    """Draw the block plane as a grid of cells, one per crossing point: green blocked, red with an x missed.

    Cell size follows the runs' own grid; axis limits follow the full grid so all panels line up.
    """
    step_y = np.diff(sorted({r['cross_y'] for r in runs}))[0]
    step_z = np.diff(sorted({r['cross_z'] for r in runs}))[0]
    full_step_y, full_step_z = np.diff(cross_y)[0], np.diff(cross_z)[0]
    for run in runs:
        color = BLOCKED if run['blocked'] else MISSED
        ax.add_patch(Rectangle((run['cross_y'] - step_y / 2, run['cross_z'] - step_z / 2), step_y, step_z,
                               facecolor=color, edgecolor='white', lw=2))
        if not run['blocked']:
            ax.plot(run['cross_y'], run['cross_z'], marker='x', color='white', markersize=9, mew=2.2)
        elif label_miss and run['gripper_miss'] is not None:
            ax.text(run['cross_y'], run['cross_z'], f'{100 * run["gripper_miss"]:.0f}', ha='center', va='center',
                    fontsize=8, color='white')
    ax.add_patch(Rectangle((-REACH_Y, REACH_Z[0]), 2 * REACH_Y, REACH_Z[1] - REACH_Z[0], fill=False,
                           edgecolor=INK, lw=1.6, ls=(0, (4, 3))))
    ax.set_xlim(min(cross_y[0] - full_step_y / 2, min(r['cross_y'] for r in runs) - step_y / 2),
                max(cross_y[-1] + full_step_y / 2, max(r['cross_y'] for r in runs) + step_y / 2))
    ax.set_ylim(min(cross_z[0] - full_step_z / 2, min(r['cross_z'] for r in runs) - step_z / 2),
                max(cross_z[-1] + full_step_z / 2, max(r['cross_z'] for r in runs) + step_z / 2))
    ax.set_aspect('equal')
    ax.grid(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_visible(False)


def rate_title(runs):
    """Return "blocked/total blocked inside reach" for a set of throws."""
    inside = [r for r in runs if inside_reach(r)]
    return f'{sum(r["blocked"] for r in inside)}/{len(inside)} blocked inside reach'


def hero(data, condition='baseline'):
    """All throws of one condition flying at the arm (3D), next to where each crossed the plane."""
    runs = [r for r in data['runs'] if r['condition'] == condition]
    fig = plt.figure(figsize=(13, 5.2))
    ax3d = fig.add_axes([-0.04, -0.08, 0.66, 1.06], projection='3d')
    for run in sorted(runs, key=lambda r: r['blocked']):   # blocked drawn last, on top
        path = flight_part(run)
        ax3d.plot(path[:, 0], path[:, 1], path[:, 2], color=BLOCKED if run['blocked'] else MISSED,
                  lw=1.3, alpha=0.85, ls='-' if run['blocked'] else (0, (4, 2)))
    plane = [(BLOCK_PLANE_X, -REACH_Y, REACH_Z[0]), (BLOCK_PLANE_X, REACH_Y, REACH_Z[0]),
             (BLOCK_PLANE_X, REACH_Y, REACH_Z[1]), (BLOCK_PLANE_X, -REACH_Y, REACH_Z[1])]
    ax3d.add_collection3d(Poly3DCollection([plane], facecolor=ROBOT, alpha=0.25, edgecolor=INK, lw=1))
    table = [(-0.05, -0.45, 0.02), (1.25, -0.45, 0.02), (1.25, 0.45, 0.02), (-0.05, 0.45, 0.02)]
    ax3d.add_collection3d(Poly3DCollection([table], facecolor='#EEF1F4', alpha=0.6, edgecolor=MUTED, lw=0.8))
    ax3d.plot([0, 0], [0, 0], [0.02, 0.22], color=INK, lw=6, solid_capstyle='round')   # the arm, roughly
    ax3d.text(0.0, 0.0, 0.27, 'arm', color=INK, fontsize=11, ha='center')
    ax3d.text(BLOCK_PLANE_X, REACH_Y + 0.03, REACH_Z[1] + 0.03, 'block plane\n(reach box)', color=INK, fontsize=10)
    ax3d.text(data['release_x'], 0.0, data['baseline']['release_z'] + 0.06, 'release', color=INK, fontsize=10,
              ha='center')
    ax3d.set_xlim(1.2, -0.05)
    ax3d.set_ylim(-0.45, 0.45)
    ax3d.set_zlim(0, 0.6)
    ax3d.set_box_aspect((1.25, 0.9, 0.6), zoom=1.25)
    ax3d.set_yticks([-0.4, 0, 0.4])
    ax3d.set_zticks([0, 0.2, 0.4, 0.6])
    ax3d.view_init(elev=20, azim=-58)
    ax3d.set_xlabel('forward x (m)', labelpad=8)
    ax3d.set_ylabel('sideways y (m)', labelpad=6)
    ax3d.set_zlabel('height z (m)', labelpad=4)
    for axis in (ax3d.xaxis, ax3d.yaxis, ax3d.zaxis):
        axis.set_pane_color((1, 1, 1, 0))
        axis._axinfo['grid']['color'] = '#E3E6EA'

    ax = fig.add_axes([0.62, 0.13, 0.36, 0.72])
    plane_grid(ax, runs, data['cross_y'], data['cross_z'])
    ax.set_xlabel('sideways y at the plane (m)')
    ax.set_ylabel('height z at the plane (m)')
    ax.set_title(f'Where each throw crossed: {rate_title(runs)}\nnumber = gripper distance from ball (cm), '
                 f'x = missed', loc='left', fontsize=11, fontweight='normal')
    ax.text(REACH_Y, REACH_Z[1] + 0.008, 'reach box', ha='right', va='bottom', fontsize=9, color=INK)
    settings = data['baseline']
    fig.suptitle(f'{len(runs)} simulated throws at the arm ({condition}: {settings["flight_time"]:.2f} s flight, '
                 f'released {settings["release_z"]:.2f} m up)', x=0.01, ha='left', fontweight='bold', color=INK,
                 fontsize=13)
    save(fig, 'SimEvalHero')


def grids(data):
    """One block-plane grid per condition: the success heatmaps side by side."""
    conditions = list(data['conditions'])
    columns = 3
    rows = int(np.ceil(len(conditions) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(3.9 * columns, 3.1 * rows + 0.8), squeeze=False)
    for ax, condition in zip(axes.flat, conditions):
        runs = [r for r in data['runs'] if r['condition'] == condition]
        plane_grid(ax, runs, data['cross_y'], data['cross_z'], label_miss=False)
        ax.set_title(
            f'{condition}\n{rate_title([r for r in runs if on_coarse_grid(r, data)])}', loc='left', fontsize=11)
        ax.tick_params(labelsize=8)
    for ax in axes.flat[len(conditions):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel('height z (m)')
    for ax in axes[-1]:
        ax.set_xlabel('sideways y (m)')
    fig.suptitle('Blocked (green) vs missed (red, x) per throw condition\n'
                 'dashed box = reach; rates on the shared 4 x 4 grid so conditions compare fairly',
                 x=0.01, ha='left', fontweight='bold', color=INK, fontsize=13)
    fig.tight_layout()
    save(fig, 'SimEvalGrids')


def side_views(data):
    """Side view (forward x vs height) of every throw per condition: what each speed / arc looks like."""
    conditions = [c for c in data['conditions'] if c != 'no delay correction']
    columns = len(conditions)
    rows = 1
    fig, axes = plt.subplots(rows, columns, figsize=(3.2 * columns, 3.6), squeeze=False, sharex=True, sharey=True)
    for ax, condition in zip(axes.flat, conditions):
        runs = [r for r in data['runs'] if r['condition'] == condition]
        for run in sorted(runs, key=lambda r: r['blocked']):
            path = flight_part(run)
            ax.plot(path[:, 0], path[:, 2], color=BLOCKED if run['blocked'] else MISSED, lw=1, alpha=0.7,
                    ls='-' if run['blocked'] else (0, (4, 2)))
        ax.add_patch(Rectangle((BLOCK_PLANE_X - 0.01, REACH_Z[0]), 0.02, REACH_Z[1] - REACH_Z[0], facecolor=ROBOT,
                               alpha=0.6, lw=0))
        speed = np.median([r['speed_at_plane'] for r in runs if r['speed_at_plane']])
        apex = np.median([r['apex_z'] for r in runs])
        ax.set_title(f'{condition}\n{speed:.1f} m/s at plane, apex {apex:.2f} m', loc='left', fontsize=10.5)
        ax.set_xlim(1.2, 0.0)
        ax.set_ylim(0, 0.75)
    for ax in axes.flat[len(conditions):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel('height z (m)')
    for ax in axes[-1]:
        ax.set_xlabel('forward x (m)  ->  arm')
    fig.suptitle('Every throw from the side, per condition (yellow bar = block plane reach)', x=0.01, ha='left',
                 fontweight='bold', color=INK, fontsize=13)
    fig.tight_layout()
    save(fig, 'SimEvalSideViews')


def condition_summary(data):
    """Return one summary row per condition: settings, block rate and gripper miss."""
    rows = []
    for condition, changes in data['conditions'].items():
        runs = [r for r in data['runs'] if r['condition'] == condition and on_coarse_grid(r, data)]
        if not runs:
            continue
        inside = [r for r in runs if inside_reach(r)]
        misses = [r['gripper_miss'] for r in inside if r['gripper_miss'] is not None]
        sends = [r['first_send_s'] for r in inside if r['first_send_s'] is not None]
        rows.append({'condition': condition, **data['baseline'], **changes,
                     'inside_rate': success_rate(inside), 'inside_n': len(inside),
                     'all_rate': success_rate(runs), 'all_n': len(runs),
                     'speed': np.median([r['speed_at_plane'] for r in runs if r['speed_at_plane']]),
                     'apex': np.median([r['apex_z'] for r in runs]),
                     'miss_cm': 100 * np.median(misses) if misses else float('nan'),
                     'first_send_s': np.median(sends) if sends else float('nan'),
                     'worst_lag_ms': max(r['flight_lag_ms'] for r in runs)})
    return rows


def rates(data):
    """Success rate inside the reach box as each throw setting changes, the others held at baseline."""
    summary = {row['condition']: row for row in condition_summary(data)}
    by_flight_time = sorted((row for row in summary.values() if row['release_z'] == data['baseline']['release_z']
                             and row['told_delay'] == data['baseline']['told_delay']), key=lambda r: r['flight_time'])
    by_release = sorted((row for row in summary.values() if row['flight_time'] == data['baseline']['flight_time']
                         and row['told_delay'] == data['baseline']['told_delay']), key=lambda r: r['release_z'])
    by_delay = sorted((row for row in summary.values() if row['flight_time'] == data['baseline']['flight_time']
                       and row['release_z'] == data['baseline']['release_z']), key=lambda r: r['told_delay'])

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True, gridspec_kw={'width_ratios': [2.2, 1.6, 1.1]})
    panels = (
        (axes[0], by_flight_time,
         lambda r: (f'{r["flight_time"]:.2f} s\n'
                    f'{(data["release_x"] - BLOCK_PLANE_X) / r["flight_time"]:.1f} m/s forward'),
         'flight time to plane\n(average forward speed)'),
        (axes[1], by_release, lambda r: f'{r["release_z"]:.2f} m\napex {r["apex"]:.2f}',
         'release height\n(apex of the arc)'),
        (axes[2], by_delay, lambda r: 'corrected' if r['told_delay'] > 0 else 'none', 'overhead delay correction'),
    )
    for ax, rows, tick, xlabel in panels:
        x = np.arange(len(rows))
        values = [r['inside_rate'] for r in rows]
        ax.bar(x, values, width=0.6, color='#2F74C0', edgecolor='white', lw=2)
        for xi, row in zip(x, rows):
            highlight = row['condition'] == 'baseline'
            ax.text(xi, row['inside_rate'] + 2, f'{row["inside_rate"]:.0f}%', ha='center', va='bottom', fontsize=10.5,
                    color=INK, fontweight='bold' if highlight else 'normal')
        ax.set_xticks(x)
        ax.set_xticklabels([tick(r) for r in rows], fontsize=9.5)
        ax.set_xlabel(xlabel)
        ax.grid(axis='x', visible=False)
        ax.set_ylim(0, 110)
    axes[0].set_ylabel('% blocked inside reach\n(12 throws each)')
    fig.suptitle('Block rate as one throw setting changes (others at baseline: '
                 f'{data["baseline"]["flight_time"]:.2f} s, released {data["baseline"]["release_z"]:.2f} m up, '
                 'delay corrected)', x=0.01, ha='left', fontweight='bold', color=INK, fontsize=13)
    fig.tight_layout()
    save(fig, 'SimEvalRates')


def write_summary(data, path):
    """Write the summary table as Markdown."""
    rows = condition_summary(data)
    lines = ['# Simulator evaluation summary', '',
             f'{len(data["runs"])} simulated throws, release {data["release_x"]} m in front of the arm, '
             f'time scale {data["time_scale"]}. Reach box: y +-{REACH_Y} m, z {REACH_Z[0]}-{REACH_Z[1]} m.',
             'Every condition is compared on the same 4 x 4 grid of crossing points (12 inside reach); '
             'baseline also ran a full 9 x 7 grid, rate: ' +
             rate_title([r for r in data['runs'] if r['condition'] == 'baseline']) + '.', '',
             '| condition | flight (s) | release z (m) | told delay (s) | speed at plane (m/s) | apex (m) '
             '| blocked inside reach | blocked overall | median gripper miss inside (cm) '
             '| first send after release (s) '
             '| worst sim lag in flight (ms) |',
             '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        lines.append(f'| {r["condition"]} | {r["flight_time"]:.2f} | {r["release_z"]:.2f} | {r["told_delay"]:.2f} '
                     f'| {r["speed"]:.1f} | {r["apex"]:.2f} | {r["inside_rate"]:.0f}% ({r["inside_n"]}) '
                     f'| {r["all_rate"]:.0f}% ({r["all_n"]}) | {r["miss_cm"]:.1f} | {r["first_send_s"]:.2f} '
                     f'| {r["worst_lag_ms"]:.0f} |')
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('wrote', path)


if __name__ == '__main__':
    results_path = sys.argv[1]
    with open(results_path, 'rb') as f:
        data = pickle.load(f)
    hero(data)
    grids(data)
    side_views(data)
    rates(data)
    write_summary(data, os.path.join(os.path.dirname(results_path), 'summary.md'))
