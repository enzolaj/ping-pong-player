"""MuJoCo stills and GIFs of a scripts/sim_eval.py sweep.

Every throw of a condition is drawn into the sim scene from sim/render.py's hero camera: blocked throws
green (solid), missed red (dashed).

python3 sim/render_eval.py data/sim_eval/<name>/results.pkl
  -> data/sim_eval/<name>/render_<condition>.png, plus render_all.png (all conditions tiled)
python3 sim/render_eval.py data/sim_eval/<name>/results.pkl --gif baseline
  -> data/sim_eval/<name>/throws_baseline.{mp4,gif}: the condition's throws launched one after another
     in shuffled order, slowly at first and then faster and faster; each trail grey in flight, turning
     green / red once the ball reaches the plane or the arm
"""
import argparse
import math
import os
import pickle
import subprocess
import sys

import cv2
import mujoco
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import sim  # sets up import paths
from sim import render
from sim.arm import HOME_ANGLES_DEG, URDF_JOINT_NAMES, urdf_angles_from_dh
from sim.scene import BALL_PARKED_POS, load_scene

BLOCKED_RGBA = (0.13, 0.66, 0.52, 1.0)   # same green / red as viz/sim_eval_plots.py
MISSED_RGBA = (0.78, 0.22, 0.18, 1.0)
LINE_RADIUS = 0.0022
CROSSING_RADIUS = 0.009
PATH_STEP = 2   # results paths are 120 Hz; every 2nd point is plenty for a smooth line
PATH_HZ = 120
IN_FLIGHT_RGBA = (0.55, 0.55, 0.55, 1.0)
BALL_RGBA = (1.0, 0.55, 0.10, 1.0)
BALL_RADIUS = 0.02
GIF_SLOWMO = 2
LAUNCH_SPAN_S = 3.0   # sim seconds from the first launch to the last
LAUNCH_EASE = 0.5     # launch i of n at span * (i / n) ** ease: < 1 = sparse at first, then crowding in
LAUNCH_ORDER_SEED = 4
GIF_FPS = 25
GIF_HOLD_S = 1.5    # still frame at the end
GIF_WIDTH = 960
REACH_Y, REACH_Z = 0.25, (0.025, 0.30)
BLOCK_PLANE_X = 0.18
render.LINE_RADIUS = LINE_RADIUS   # render.add_segment reads it


def add_sphere(scene, center, radius, rgba):
    """Add a flat-colored sphere to the scene."""
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([radius, 0, 0]), np.asarray(center, float),
                        np.eye(3).ravel(), np.asarray(rgba, np.float32))
    geom.emission, geom.specular = 0.5, 0.0
    geom.category = mujoco.mjtCatBit.mjCAT_DECOR
    scene.ngeom += 1


def flight_end(run):
    """Path samples until the ball hit the arm (x rising again) or got 8 cm past the plane."""
    path = run['path']
    bounced_back = np.nonzero(np.diff(path[:, 0]) > 0)[0]
    past = np.nonzero(path[:, 0] < BLOCK_PLANE_X - (0.0 if run['blocked'] else 0.08))[0]
    return min([len(path)] + [i + 1 for i in (bounced_back[:1].tolist() + past[:1].tolist())])


def add_throw(scene, run, samples_shown=None):
    """Draw the ball's path, dashed if it got through, or a grey trail + ball while it's still flying."""
    end = flight_end(run)
    shown = end if samples_shown is None else min(samples_shown, end)
    if shown <= 0:
        return
    points = [render.fitter_point_to_table(p) for p in run['path'][:shown:PATH_STEP]]
    if shown < end:
        render.add_polyline(scene, points, IN_FLIGHT_RGBA)
        add_sphere(scene, render.fitter_point_to_table(run['path'][shown]), BALL_RADIUS, BALL_RGBA)
        return
    rgba = BLOCKED_RGBA if run['blocked'] else MISSED_RGBA
    for i, (start, stop) in enumerate(zip(points, points[1:])):
        if run['blocked'] or i % 2 == 0:   # dashes for missed throws: color is never the only cue
            render.add_segment(scene, start, stop, rgba)
    add_sphere(scene, render.fitter_point_to_table((BLOCK_PLANE_X, run['cross_y'], run['cross_z'])),
               CROSSING_RADIUS, rgba)


class SweepRenderer:
    """Renders sweep throws over the scene with the arm at its home pose."""

    def __init__(self):
        self.model = load_scene()
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, render.HEIGHT, render.WIDTH, max_geom=12000)
        # ball parked out of view, arm at its home pose
        ball_qpos = self.model.joint('ball').qposadr[0]
        self.data.qpos[ball_qpos:ball_qpos + 3] = BALL_PARKED_POS
        arm_qpos = np.array([self.model.joint(name).qposadr[0] for name in URDF_JOINT_NAMES])
        self.data.qpos[arm_qpos] = urdf_angles_from_dh(np.radians(HOME_ANGLES_DEG))
        mujoco.mj_forward(self.model, self.data)

        eye = render.fitter_point_to_table(render.HERO_EYE_FITTER)
        lookat = render.fitter_point_to_table(render.HERO_LOOKAT_FITTER)
        offset = eye - lookat
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.lookat[:] = lookat
        self.camera.distance = np.linalg.norm(offset)
        self.camera.elevation = -math.degrees(math.asin(offset[2] / np.linalg.norm(offset)))
        self.camera.azimuth = math.degrees(math.atan2(-offset[1], -offset[0]))

    def image(self, runs, title, subtitle, samples_shown=None):
        """Draw the throws; samples_shown says how much of each path to draw (None = all)."""
        self.renderer.update_scene(self.data, self.camera)
        scene = self.renderer.scene
        render.add_plane_outline(scene, BLOCK_PLANE_X, REACH_Y, REACH_Z[0], REACH_Z[1])
        shown = samples_shown or [None] * len(runs)
        for run, run_shown in sorted(zip(runs, shown), key=lambda pair: pair[0]['blocked']):   # blocked on top
            add_throw(scene, run, run_shown)
        image = cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR)
        cv2.putText(image, title, (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (51, 45, 43), 2, cv2.LINE_AA)
        cv2.putText(image, subtitle, (40, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (90, 90, 90), 1, cv2.LINE_AA)
        legend_y = 160
        for label, rgba, dashed in (('blocked', BLOCKED_RGBA, False), ('missed', MISSED_RGBA, True)):
            color = tuple(int(255 * c) for c in rgba[2::-1])
            for x in range(40, 100, 20 if dashed else 60):
                cv2.line(image, (x, legend_y), (x + (12 if dashed else 60), legend_y), color, 5, cv2.LINE_AA)
            cv2.putText(image, label, (115, legend_y + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (51, 45, 43), 1, cv2.LINE_AA)
            legend_y += 40
        cv2.putText(image, 'white box = block plane reach', (40, legend_y + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                    (90, 90, 90), 1, cv2.LINE_AA)
        return image


def inside_reach(run):
    """Return whether a throw was aimed inside the arm's reach box."""
    return abs(run['cross_y']) <= REACH_Y + 1e-9 and REACH_Z[0] <= run['cross_z'] <= REACH_Z[1] + 1e-9


def titles(data, condition, runs):
    """Return the title and subtitle for one condition's render."""
    settings = {**data['baseline'], **data['conditions'][condition]}
    inside = [r for r in runs if inside_reach(r)]
    title = f'{condition}: {sum(r["blocked"] for r in inside)}/{len(inside)} blocked inside reach'
    delay = 'corrected' if settings['told_delay'] else 'not corrected'
    subtitle = (f'{len(runs)} throws, {settings["flight_time"]:.2f} s to the plane, released '
                f'{settings["release_z"]:.2f} m up, overhead delay {delay}')
    return title, subtitle


def write_gif(renderer, data, condition, out_dir):
    """Throws launched one by one, sparse then crowding in, in slow motion; mp4 first, then a palette GIF."""
    runs = [r for r in data['runs'] if r['condition'] == condition]
    np.random.default_rng(LAUNCH_ORDER_SEED).shuffle(runs)
    title, subtitle = titles(data, condition, runs)
    launch_times = LAUNCH_SPAN_S * (np.arange(len(runs)) / (len(runs) - 1)) ** LAUNCH_EASE
    ends = np.array([flight_end(r) for r in runs])
    frame_times = np.arange(0, max(launch_times + ends / PATH_HZ) + 1.0 / PATH_HZ, 1.0 / (GIF_FPS * GIF_SLOWMO))
    name = f'throws_{condition.replace(" ", "_").replace(".", "")}'
    mp4_path, gif_path = os.path.join(out_dir, name + '.mp4'), os.path.join(out_dir, name + '.gif')
    height = GIF_WIDTH * render.HEIGHT // render.WIDTH
    video = subprocess.Popen(
        ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{GIF_WIDTH}x{height}',
         '-r', str(GIF_FPS), '-i', '-', '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p',
         '-movflags', '+faststart', mp4_path], stdin=subprocess.PIPE)
    for t in frame_times:
        samples_shown = np.round((t - launch_times) * PATH_HZ).astype(int)
        done = samples_shown >= ends
        live_title = (f'{condition}: {int(sum(samples_shown > 0))}/{len(runs)} thrown, '
                      f'{sum(r["blocked"] for r, d in zip(runs, done) if d)} blocked')
        frame = renderer.image(runs, live_title, subtitle, samples_shown=list(samples_shown))
        video.stdin.write(cv2.resize(frame, (GIF_WIDTH, height), interpolation=cv2.INTER_AREA).tobytes())
    last = cv2.resize(renderer.image(runs, title, subtitle), (GIF_WIDTH, height), interpolation=cv2.INTER_AREA)
    for _ in range(int(GIF_HOLD_S * GIF_FPS)):
        video.stdin.write(last.tobytes())
    video.stdin.close()
    video.wait()
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', mp4_path, '-vf',
                    'split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=4',
                    gif_path], check=True)
    for path in (mp4_path, gif_path):
        print('wrote', os.path.relpath(path, sim.REPO_DIR), f'({os.path.getsize(path) / 1e6:.1f} MB)')


def main():
    """Render still images per condition, or an animated GIF of one condition with --gif."""
    p = argparse.ArgumentParser()
    p.add_argument('results')
    p.add_argument('--gif', default=None)   # a condition name, e.g. baseline
    args = p.parse_args()
    with open(args.results, 'rb') as f:
        data = pickle.load(f)
    out_dir = os.path.dirname(args.results)
    renderer = SweepRenderer()
    if args.gif:
        write_gif(renderer, data, args.gif, out_dir)
        return
    tiles = []
    for condition in data['conditions']:
        runs = [r for r in data['runs'] if r['condition'] == condition]
        if not runs:
            continue
        image = renderer.image(runs, *titles(data, condition, runs))
        path = os.path.join(out_dir, f'render_{condition.replace(" ", "_").replace(".", "")}.png')
        cv2.imwrite(path, image)
        print('wrote', os.path.relpath(path, sim.REPO_DIR))
        tiles.append(cv2.resize(image, (render.WIDTH // 2, render.HEIGHT // 2), interpolation=cv2.INTER_AREA))

    columns = 2
    while len(tiles) % columns:
        tiles.append(np.full_like(tiles[0], 255))
    sheet = np.vstack([np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)])
    path = os.path.join(out_dir, 'render_all.png')
    cv2.imwrite(path, sheet)
    print('wrote', os.path.relpath(path, sim.REPO_DIR))


if __name__ == '__main__':
    main()
