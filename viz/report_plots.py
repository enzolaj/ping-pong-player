"""Static report figures (matplotlib): latency budget, prediction error, camera delay, annotated setup.

python3 viz/report_plots.py  ->  viz/figures/{LatencyBudget,PredictionError,DelayAlignment,SetupAnnotated}.png
Colors match report_style.py (manim) so these sit next to the animations.
"""
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, 'figures')
REPO = os.path.join(HERE, '..')

INK = '#2B2D33'
MUTED = '#8A8F98'
GRID = '#E3E6EA'
DETECTION = '#E07A1F'   # orange: a camera's measurement (top camera here)
FIT = '#2F74C0'         # blue: the fit / the plan we use
RAY = '#17A08E'         # teal: side camera
ROBOT = '#D4A20F'       # yellow: the arm
TRUTH = '#9AA0A8'       # grey: what really happened
REJECTED = '#D2453A'    # red: the option that fails

plt.rcParams.update({
    'font.size': 12, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': INK,
    'ytick.color': INK, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
    'axes.titlesize': 13, 'axes.titleweight': 'bold', 'axes.titlecolor': INK,
})


def save(fig, name):
    """Save a figure as a PNG in viz/figures/ and close it."""
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + '.png'), dpi=200, facecolor='white')
    plt.close(fig)
    print('wrote', name)


def latency_budget():
    """Staged timeline of one 0.5 s throw: when a target exists vs when the arm must start moving."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    crossing = 0.50
    rows = [
        # label, start, end, color, note
        ('Ball in flight', 0.00, crossing, TRUTH, '0.4–0.6 s at 2–3 m/s'),
        ('Top camera delay', 0.00, 0.05, DETECTION, '~50 ms'),
        ('Collect 4 points per axis', 0.05, 0.15, FIT, '70–130 ms'),
        ('Prediction within ~2 cm', 0.25, crossing, FIT, 'last ~0.25 s'),
        ('Send early: arm moves,\nredirected as targets improve', 0.17, 0.47, FIT, 'arrives 0.03 s early'),
        ('Wait for a good prediction', 0.28, 0.58, REJECTED, 'arrives 0.08 s late'),
    ]
    for i, (label, start, end, color, note) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.barh(y, end - start, left=start, height=0.5, color=color, edgecolor='white', linewidth=2)
        ax.text(end + 0.008, y, note, va='center', fontsize=10.5, color=INK)
    ax.axvline(crossing, color=INK, lw=1.5, ls='--')
    ax.text(crossing, len(rows) - 0.45, 'ball reaches the block plane', ha='center', va='bottom', fontsize=10,
            color=INK, bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none'))
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in reversed(rows)])
    ax.set_xlim(0, 0.76)
    ax.set_ylim(-0.6, len(rows) + 0.3)
    ax.set_xlabel('time since release (s)')
    ax.grid(axis='y', visible=False)
    ax.tick_params(axis='y', length=0)
    fig.suptitle('Latency budget for one 0.5 s throw', x=0.01, ha='left', fontweight='bold', color=INK, fontsize=13)
    fig.tight_layout()
    save(fig, 'LatencyBudget')


def prediction_error():
    """Median height error at the plane vs time before crossing; 53 logged throws replayed (setup_notes)."""
    bins = [(0.3, 0.5), (0.2, 0.3), (0.1, 0.2), (0.0, 0.1)]
    centers = [np.mean(b) for b in bins]
    no_drag = [6.6, 3.5, 2.4, 1.3]
    drag = [3.7, 1.6, 0.9, 0.5]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.axvspan(0.1, 0.3, color=ROBOT, alpha=0.15, lw=0)
    ax.text(0.2, 7.1, 'arm has to start moving here\n(moves take 0.1–0.3 s)',
            ha='center', va='top', fontsize=10.5, color=INK)
    ax.axhline(2.0, color=MUTED, lw=1.2, ls=':')
    ax.text(0.095, 2.1, 'ball radius (2 cm)', ha='left', va='bottom', fontsize=10, color=INK)
    for values, color, label in ((no_drag, REJECTED, 'no drag'), (drag, FIT, 'known drag, k = 0.15')):
        ax.plot(centers, values, color=color, lw=2, marker='o',
                markersize=8, markeredgecolor='white', markeredgewidth=2)
        for x, v in zip(centers, values):
            ax.annotate(f'{v:.1f}', (x, v), textcoords='offset points', xytext=(0, 9 if color == REJECTED else -16),
                        ha='center', fontsize=9.5, color=INK)
    ax.text(0.30, 5.1, 'no drag', ha='left', fontsize=11, color=INK, fontweight='bold')
    ax.text(0.48, 2.6, 'known drag, k = 0.15', ha='left', fontsize=11, color=INK, fontweight='bold')
    ax.set_xlim(0.5, 0.0)   # time runs left to right toward the crossing
    ax.set_ylim(0, 7.5)
    ax.set_xlabel('time before the ball crosses the block plane (s)')
    ax.set_ylabel('median height error at the plane (cm)')
    fig.suptitle('Height prediction error vs time left (53 logged throws)', x=0.01, ha='left', fontweight='bold',
                 color=INK, fontsize=13)
    fig.tight_layout()
    save(fig, 'PredictionError')


def delay_alignment(path='data/flight_runs/run_20261214_210106.csv', throw_start=485703.4, throw_end=485704.2,
                    shift_s=0.025):
    """One logged throw (told top delay 70 ms): both cameras' forward x, as logged and with top shifted."""
    top, side = [], []
    with open(os.path.join(REPO, path)) as f:
        for row in csv.DictReader(f):
            if not row['x']:
                continue
            t = float(row['t'])
            if throw_start <= t <= throw_end:
                (top if row['camera'] == 'top' else side).append((t, float(row['x'])))
    top, side = np.array(sorted(top)), np.array(sorted(side))
    t0 = side[0, 0]

    def gap_mm(shift):
        t = top[:, 0] + shift
        inside = (t > side[0, 0]) & (t < side[-1, 0])
        return 1000 * np.median(np.abs(np.interp(t[inside], side[:, 0], side[:, 1]) - top[inside, 1]))

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for ax, shift, title in ((axes[0], 0.0, 'As logged, told 70 ms'),
                             (axes[1], shift_s, f'Top camera shifted {1000 * shift_s:.0f} ms later')):
        ax.plot(1000 * (side[:, 0] - t0), side[:, 1], color=RAY, lw=2)
        ax.plot(1000 * (top[:, 0] + shift - t0), top[:, 1], color=DETECTION, lw=0, marker='o', markersize=5,
                markeredgecolor='white', markeredgewidth=1)
        ax.set_title(f'{title}\nmedian gap {gap_mm(shift):.0f} mm', loc='left', fontsize=12)
        ax.set_xlabel('time (ms)')
    axes[0].set_ylabel('forward distance x (m)')
    # direct labels instead of a legend box
    mid = len(side) // 3
    axes[0].annotate('side camera', (1000 * (side[mid, 0] - t0), side[mid, 1]), xytext=(18, 14),
                     textcoords='offset points', color=INK, fontsize=11, fontweight='bold')
    axes[0].annotate('top camera', (1000 * (top[0, 0] - t0), top[0, 1]), xytext=(14, -6),
                     textcoords='offset points', color=INK, fontsize=11, fontweight='bold')
    fig.suptitle('Measuring the overhead camera delay from one throw', x=0.01, ha='left', fontweight='bold',
                 color=INK, fontsize=13)
    fig.tight_layout()
    save(fig, 'DelayAlignment')


def setup_annotated(photo='docs/media/setup_table.jpg'):
    """Draw the setup photo with hand-placed (staged, approximate) block plane, throw arc, frame axes and callouts."""
    image = plt.imread(os.path.join(REPO, photo))
    height, width = image.shape[:2]
    fig = plt.figure(figsize=(width / 150, height / 150))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(image)
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis('off')

    # block plane, 0.18 m in front of the arm, reach box y +-0.25 m, z 0.025-0.30 m (pixel positions estimated)
    # the photo looks across the table, so a plane square to the throw is seen almost edge-on
    plane = [(730, 238), (690, 350), (690, 255), (730, 143)]
    ax.add_patch(Polygon(plane, closed=True, facecolor=ROBOT, alpha=0.55, edgecolor=INK, lw=1.5))

    # throw: an arc from the thrower's end of the table to the plane
    s = np.linspace(0, 1, 60)
    arc_x = 200 + (705 - 200) * s
    arc_y = (390 + (255 - 390) * s) - 70 * 4 * s * (1 - s)
    ax.plot(arc_x, arc_y, color=FIT, lw=3, ls=(0, (6, 4)))
    ax.add_patch(FancyArrowPatch((arc_x[-4], arc_y[-4]), (arc_x[-1], arc_y[-1]), arrowstyle='-|>',
                                 mutation_scale=22, color=FIT, lw=3))

    # fitter frame at the arm: +x toward the thrower, z up, y sideways
    origin = np.array([800, 292])
    for direction, label, offset in (((-0.97, 0.25), '+x  toward the thrower', (-250, 40)),
                                     ((0, -1), '+z', (8, -8)),
                                     ((-0.28, 0.96), 'y  sideways', (6, 14))):
        end = origin + 75 * np.array(direction)
        ax.add_patch(FancyArrowPatch(tuple(origin), tuple(end), arrowstyle='-|>', mutation_scale=18,
                                     color='white', lw=5))
        ax.add_patch(FancyArrowPatch(tuple(origin), tuple(end), arrowstyle='-|>', mutation_scale=16,
                                     color=INK, lw=2.5))
        ax.text(*(end + offset), label, fontsize=11, color=INK, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='none', alpha=0.85))

    def callout(text, point, text_at):
        ax.annotate(text, point, xytext=text_at, fontsize=11, color=INK, ha='left', va='center',
                    bbox=dict(boxstyle='round,pad=0.35', fc='white', ec=MUTED, alpha=0.92),
                    arrowprops=dict(arrowstyle='-', color='white', lw=2.5, shrinkA=0, shrinkB=4))

    callout('Block plane, 0.18 m in front of the arm\nreach: y ±0.25 m, height 0.025–0.30 m', (712, 190), (560, 40))
    callout('HiWonder arm\n+ Raspberry Pi', (800, 225), (900, 150))
    callout('Wall tags: pose for\nthe side camera', (282, 150), (40, 60))
    callout('Table tags: table frame,\npose for the overhead camera', (651, 475), (730, 520))
    callout('Checkerboard: lens calibration', (350, 520), (40, 610))
    callout('Throw', (330, 330), (215, 445))
    save(fig, 'SetupAnnotated')


if __name__ == '__main__':
    latency_budget()
    prediction_error()
    delay_alignment()
    setup_annotated()
