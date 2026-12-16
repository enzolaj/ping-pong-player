"""Render a recorded simulated throw to video.

The video is a panning hero view with the fit and arm target drawn in, plus both camera views as insets.

Run: python3 sim/render.py [recording.pkl] (default: the newest recording)
"""
import argparse
import glob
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
import camera_setup_3d as setup3d
import flight_test
from pingpong.trajectory_fit_air import predict_plane_crossing, predicted_xyz
from sim.arm import URDF_JOINT_NAMES, urdf_angles_from_dh
from sim.scene import load_scene
from sim.world import FPS as CAMERA_FPS, SIDE_OFFSET_S

WIDTH, HEIGHT = 1920, 1080
FPS = 60
INSET_WIDTH = 480

LINE_RADIUS = 0.0012
PLUS_HALF_LENGTH = 0.012
ACTUAL_PATH_RGBA = (0.20, 0.72, 0.30, 1.0)
PREDICTED_PATH_RGBA = (0.55, 0.55, 0.55, 1.0)
CROSSING_RGBA = (0.95, 0.75, 0.05, 1.0)
TARGET_RGBA = (0.95, 0.30, 0.65, 1.0)
PLANE_OUTLINE_RGBA = (0.75, 0.75, 0.75, 1.0)

# hero camera, in the fitter frame (x = in front of the robot, y = sideways, z = up):
# in front and off to the side of the robot, looking at the middle of the flight
HERO_EYE_FITTER = (1.35, -1.15, 0.80)
HERO_LOOKAT_FITTER = (0.45, 0.0, 0.15)
PAN_DEG = 8.0   # total azimuth change over the clip


# recording lookups

class Replay:
    """Looks up a recorded throw's state, fit and sent target at any time."""

    def __init__(self, recording):
        self.states = recording['states']
        self.fits = recording['fits']
        self.sends = recording['sends']
        self.throw = recording['throws'][0]
        self.fwd = recording['fwd']
        self.flight_args = recording['flight_args']

    def state_at(self, t):
        """Return (ball position, ball orientation, arm angles) at time t, interpolated."""
        times = self.states[:, 0]
        i = int(np.clip(np.searchsorted(times, t), 1, len(times) - 1))
        fraction = np.clip((t - times[i - 1]) / (times[i] - times[i - 1]), 0.0, 1.0)
        before, after = self.states[i - 1], self.states[i]
        if np.linalg.norm(after[1:4] - before[1:4]) > 0.2:   # the ball being launched or parked: no blending
            fraction = round(fraction)
        blended = before + fraction * (after - before)
        return blended[1:4], before[4:8], blended[8:13]

    def ball_path(self, t_start, t_end):
        """Return the ball positions recorded between two times."""
        rows = self.states[(self.states[:, 0] >= t_start) & (self.states[:, 0] <= t_end)]
        return list(rows[:, 1:4])

    def fit_at(self, t):
        """Return the newest fit made by time t during this throw, or None."""
        newest = None
        for t_made, fit in self.fits:
            if t_made > t:
                break
            if t_made >= self.throw['t_launch']:
                newest = fit
        return newest

    def target_at(self, t):
        """Return the newest arm target sent by time t, or None."""
        newest = None
        for t_sent, target in self.sends:
            if t_sent > t:
                break
            newest = target
        return newest


def fitter_point_to_table(point):
    """Convert a fitter-frame point to the table frame as an array."""
    return np.array(flight_test.fitter_to_table(point))


def plane_axes():
    """Return the block plane's sideways and up directions in the table frame."""
    sideways = fitter_point_to_table((0, 1, 0)) - fitter_point_to_table((0, 0, 0))
    return sideways / np.linalg.norm(sideways), np.array([0.0, 0.0, 1.0])


# lines and markers drawn into the scene

def add_segment(scene, start, end, rgba):
    """Add a flat-colored line segment to the scene."""
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                        np.asarray(rgba, np.float32))
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, LINE_RADIUS,
                         np.asarray(start, float), np.asarray(end, float))
    geom.emission, geom.specular, geom.shininess = 0.6, 0.0, 0.0   # flat color, no shading
    geom.category = mujoco.mjtCatBit.mjCAT_DECOR
    scene.ngeom += 1


def add_polyline(scene, points, rgba):
    """Add a polyline through points to the scene."""
    for start, end in zip(points, points[1:]):
        add_segment(scene, start, end, rgba)


def add_plus(scene, center, rgba):
    """Add a plus marker on the block plane."""
    sideways, up = plane_axes()
    add_segment(scene, center - PLUS_HALF_LENGTH * sideways, center + PLUS_HALF_LENGTH * sideways, rgba)
    add_segment(scene, center - PLUS_HALF_LENGTH * up, center + PLUS_HALF_LENGTH * up, rgba)


def add_plane_outline(scene, fwd, ymax, zmin, zmax):
    """Outline the arm's reach box on the block plane."""
    corners = [fitter_point_to_table((fwd, y, z)) for y, z in (
        (-ymax, zmin), (ymax, zmin), (ymax, zmax), (-ymax, zmax))]
    add_polyline(scene, corners + corners[:1], PLANE_OUTLINE_RGBA)


def add_prediction(scene, fit, fwd, t_now):
    """Draw the fit's predicted path from now to the block plane and mark the crossing."""
    if fit is None or not all(f'{axis}0' in fit for axis in 'xyz'):
        return
    t_cross, y_hit, z_hit = predict_plane_crossing(fit, fwd)
    if t_cross is None or z_hit is None or t_cross <= t_now:
        return
    times = np.linspace(t_now, t_cross, 30)
    add_polyline(scene, [fitter_point_to_table(predicted_xyz(fit, t)) for t in times], PREDICTED_PATH_RGBA)
    add_plus(scene, fitter_point_to_table((fwd, y_hit, z_hit)), CROSSING_RGBA)


# frames

class ThrowRenderer:
    """Renders one recorded throw frame by frame."""

    def __init__(self, replay, label=None):
        self.replay = replay
        self.capture_offset_s = {'top': 0.0, 'side': SIDE_OFFSET_S}   # sim/world.py's capture schedule
        self.label = label
        self.model = load_scene()
        self.data = mujoco.MjData(self.model)
        self.hero = mujoco.Renderer(self.model, HEIGHT, WIDTH, max_geom=3000)
        self.camera_renderers = {}
        for name in ('top', 'side'):
            width, height = self.model.cam_resolution[self.model.camera(name).id]
            self.camera_renderers[name] = mujoco.Renderer(self.model, height, width)
        self.ball_qpos = self.model.joint('ball').qposadr[0]
        self.arm_qpos = np.array([self.model.joint(name).qposadr[0] for name in URDF_JOINT_NAMES])

        # hero camera's starting azimuth / elevation / distance from its eye and look-at points
        eye, lookat = fitter_point_to_table(HERO_EYE_FITTER), fitter_point_to_table(HERO_LOOKAT_FITTER)
        offset = eye - lookat
        self.hero_camera = mujoco.MjvCamera()
        self.hero_camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.hero_camera.lookat[:] = lookat
        self.hero_camera.distance = np.linalg.norm(offset)
        self.hero_camera.elevation = -math.degrees(math.asin(offset[2] / np.linalg.norm(offset)))
        self.start_azimuth = math.degrees(math.atan2(-offset[1], -offset[0]))

    def set_state(self, t):
        """Pose the ball and arm as they were at time t."""
        ball_position, ball_quat, dh_angles = self.replay.state_at(t)
        self.data.qpos[self.ball_qpos:self.ball_qpos + 3] = ball_position
        self.data.qpos[self.ball_qpos + 3:self.ball_qpos + 7] = ball_quat
        self.data.qpos[self.arm_qpos] = urdf_angles_from_dh(dh_angles)
        mujoco.mj_forward(self.model, self.data)

    def last_capture(self, name, t):
        """Return the time and number (counted from launch) of a camera's last frame by t."""
        offset, t_launch = self.capture_offset_s[name], self.replay.throw['t_launch']
        frame_index = math.floor((t - offset) * CAMERA_FPS)
        first_after_launch = math.ceil((t_launch - offset) * CAMERA_FPS)
        return offset + frame_index / CAMERA_FPS, frame_index - first_after_launch

    def frame(self, t, progress):
        """Return the composed video frame at time t; progress (0 to 1) sets the camera pan."""
        self.set_state(t)

        # 1. hero view with the lines and markers
        replay, args = self.replay, self.replay.flight_args
        self.hero_camera.azimuth = self.start_azimuth - PAN_DEG / 2 + PAN_DEG * progress
        self.hero.update_scene(self.data, self.hero_camera)
        scene = self.hero.scene
        add_plane_outline(scene, replay.fwd, flight_test.YMAX, flight_test.ZMIN, args['zmax'])
        add_polyline(scene, replay.ball_path(replay.throw['t_launch'], t), ACTUAL_PATH_RGBA)
        add_prediction(scene, replay.fit_at(t), replay.fwd, t)
        target = replay.target_at(t)
        if target is not None:
            add_plus(scene, fitter_point_to_table((-target[0], target[1], target[2])), TARGET_RGBA)
        image = cv2.cvtColor(self.hero.render(), cv2.COLOR_RGB2BGR)

        # 2. the two cameras' views in the bottom corners (side view upright, as flight_test shows it):
        #    each camera's newest real capture, so slow motion steps frame by frame like the cameras do
        for corner, name, label in (('left', 'top', 'overhead camera'), ('right', 'side', 'side camera')):
            t_capture, frame_number = self.last_capture(name, t)
            self.set_state(t_capture)
            renderer = self.camera_renderers[name]
            renderer.update_scene(self.data, name)
            view = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            if name == 'side':
                view = cv2.rotate(view, cv2.ROTATE_180)
            view = cv2.resize(view, (INSET_WIDTH, INSET_WIDTH *
                              view.shape[0] // view.shape[1]), interpolation=cv2.INTER_AREA)
            stamp_frame(view, t_capture - self.replay.throw['t_launch'], frame_number)
            paste_inset(image, view, corner, label)
        if self.label:
            cv2.putText(image, self.label, (32, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (90, 90, 90), 1, cv2.LINE_AA)
        return image


def stamp_frame(view, t_since_release, frame_number):
    """Write the time since release and frame number on a camera inset."""
    text = f'{t_since_release:.3f} s   frame {frame_number}'   # negative before the release
    cv2.putText(view, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (70, 70, 70), 1, cv2.LINE_AA)


def paste_inset(image, view, corner, label):
    """Paste a camera view into a bottom corner of the image with a label under it."""
    margin, label_room = 32, 26   # the label sits under the inset, clear of anything in the scene
    h, w = view.shape[:2]
    y = HEIGHT - h - margin - label_room
    x = margin if corner == 'left' else WIDTH - w - margin
    image[y:y + h, x:x + w] = view
    cv2.rectangle(image, (x - 1, y - 1), (x + w, y + h), (190, 190, 190), 1, cv2.LINE_AA)
    cv2.putText(image, label, (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (90, 90, 90), 1, cv2.LINE_AA)


def open_video(path):
    """Start an ffmpeg process that encodes raw frames written to its stdin."""
    return subprocess.Popen(
        ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{WIDTH}x{HEIGHT}',
         '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '18', '-pix_fmt', 'yuv420p',
         '-movflags', '+faststart', path], stdin=subprocess.PIPE)


def main():
    """Render a recording to an mp4, or a single still with --still."""
    p = argparse.ArgumentParser()
    p.add_argument('recording', nargs='?', default=None)
    p.add_argument('--slowmo', type=float, default=4.0)
    p.add_argument('--before', type=float, default=0.1)
    p.add_argument('--after', type=float, default=0.4)
    p.add_argument('--still', type=float, default=None)
    p.add_argument('--label', default=None)
    p.add_argument('--out', default=None)
    args = p.parse_args()

    path = args.recording or max(glob.glob(os.path.join(
        sim.REPO_DIR, 'data', 'sim_runs', 'sim_*.pkl')), key=os.path.getmtime)
    with open(path, 'rb') as f:
        recording = pickle.load(f)
    setup3d.CAMERAS_PATH = recording['cameras_path']
    replay = Replay(recording)
    renderer = ThrowRenderer(replay, args.label)
    throw = replay.throw

    if args.still is not None:
        out = args.out or path.replace('.pkl', '.png')
        cv2.imwrite(out, renderer.frame(throw['t_launch'] + args.still, 0.5))
        print(f'wrote {os.path.relpath(out, sim.REPO_DIR)}')
        return

    t_start = throw['t_launch'] - args.before
    t_end = (throw['crossing']['t'] if throw['crossing']
             else throw['t_launch'] + throw['flight_time_to_plane']) + args.after
    times = np.arange(t_start, t_end, 1.0 / (FPS * args.slowmo))
    out = args.out or path.replace('.pkl', '.mp4')
    video = open_video(out)
    for i, t in enumerate(times):
        video.stdin.write(renderer.frame(t, i / (len(times) - 1)).tobytes())
    video.stdin.close()
    video.wait()
    print(f'wrote {os.path.relpath(out, sim.REPO_DIR)} ({len(times) / FPS:.1f} s)')


if __name__ == '__main__':
    main()
