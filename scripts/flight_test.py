import argparse
from collections import deque
import csv
import os
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from pingpong import ball_extract, two_view
from pingpong.trajectory_fit import FlightFitter, axis_value_at, predict_plane_crossing, predicted_xyz
import camera_setup_3d as setup3d
import table_calib as tc

PAIR_GAP_S = 0.05
NEAREST_GAP_S = 0.035
DETECTION_HISTORY_S = 0.5

RESEND_DIST = 0.01
RESEND_GAP = 0.08
BALL_GONE_S = 1.5


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--top-cam', required=True, help='camera index or stream url')
    p.add_argument('--side-cam', required=True, help='camera index or stream url (RealSense color = 8)')
    p.add_argument('--top-size', nargs=2, type=int, default=list(setup3d.load_intrinsics('top')[2]), metavar=('W', 'H'))
    p.add_argument('--side-size', nargs=2, type=int, default=list(setup3d.load_intrinsics('side')[2]), metavar=('W', 'H'))
    p.add_argument('--top-fps', type=int, default=None)
    p.add_argument('--side-fps', type=int, default=None)
    p.add_argument('--top-delay', type=float, default=0.0, help='top camera fixed delay (s)')
    p.add_argument('--side-delay', type=float, default=0.0, help='side camera fixed delay (s)')
    p.add_argument('--pi', default='192.168.16.64')
    p.add_argument('--fwd', type=float, default=0.18, help='block plane distance in front of base axis (m)')
    p.add_argument('--ymax', type=float, default=0.15, help='max sideways reach (m)')
    p.add_argument('--zmin', type=float, default=tc.Z_BLOCK, help='lowest gripper height, model z')
    p.add_argument('--zmax', type=float, default=0.25, help='highest gripper height, model z')
    p.add_argument('--top-hsv', nargs=6, type=int, default=ball_extract.TOP_HSV)
    p.add_argument('--side-hsv', nargs=6, type=int, default=ball_extract.SIDE_HSV)
    return p.parse_args()


def load_camera_model(name):
    return SimpleNamespace(**setup3d.load_camera(name))


def table_to_fitter(table_point):
    model_x, model_y, model_z = setup3d.table_to_model_3d(*table_point)
    return -model_x, model_y, model_z


def fitter_to_table(fitter_point):
    fitter_x, fitter_y, fitter_z = fitter_point
    table_x, table_y = tc.model_to_table(-fitter_x, fitter_y)
    return table_x, table_y, fitter_z - setup3d.TABLE_Z_IN_MODEL


def process_overhead_frame(frame, t, top_camera, fitter, hsv, side_camera, side_detection):
    ball = ball_extract.detect_ball(frame, hsv)
    if ball is None:
        return {}, None
    u, v, _ = ball

    fitted_height = fitter.height_at(t)
    if fitted_height is not None:
        height_source, table_height = 'fit', fitted_height - setup3d.TABLE_Z_IN_MODEL
    else:
        paired = paired_table_point(top_camera, (t, u, v), side_camera, side_detection)
        if paired is None:
            return {'u_px': round(u, 1), 'v_px': round(v, 1), 'event': 'no height yet'}, ball
        height_source, table_height = 'pair', paired[2]

    table_point = two_view.overhead_position(top_camera, u, v, table_height)
    x, y, z = table_to_fitter(table_point)
    event = fitter.add_overhead(t, y)  # only side camera x is fit

    row = {'u_px': round(u, 1), 'v_px': round(v, 1), 'x': round(x, 4), 'y': round(y, 4), 'z': round(z, 4),
           'used_fit_for_correction': height_source, 'event': event}
    return row, ball


def process_side_frame(frame, t, side_camera, fitter, hsv, top_camera, top_detection):
    ball = ball_extract.detect_ball(frame, hsv)
    if ball is None:
        return {}, None
    u, v, _ = ball

    fitted_sideways = fitter.sideways_at(t)
    if fitted_sideways is not None:
        fitted_x = axis_value_at(fitter.last_fit, 'x', t)
        if fitted_x is None:
            # solve once with zero x to estimate depth before x is fit
            rough_point = two_view.side_position(side_camera, u, v, fitter_to_table((0.0, fitted_sideways, 0.0))[0],
                                                 (1.0, 0.0, 0.0))
            fitted_x = table_to_fitter(rough_point)[0]
        depth_source, table_x = 'fit', fitter_to_table((fitted_x, fitted_sideways, 0.0))[0]
    else:
        paired = paired_table_point(top_camera, top_detection, side_camera, (t, u, v))
        if paired is None:
            return {'u_px': round(u, 1), 'v_px': round(v, 1), 'event': 'no depth yet'}, ball
        depth_source, table_x = 'pair', paired[0]

    table_point = two_view.side_position(side_camera, u, v, table_x, (1.0, 0.0, 0.0))
    x, y, z = table_to_fitter(table_point)
    event = fitter.add_side(t, x, z)

    row = {'u_px': round(u, 1), 'v_px': round(v, 1), 'x': round(x, 4), 'y': round(y, 4), 'z': round(z, 4),
           'used_fit_for_correction': depth_source, 'event': event}
    return row, ball


def detection_at(recent_detections, t):
    for (t_before, u_before, v_before), (t_after, u_after, v_after) in zip(recent_detections, recent_detections[1:]):
        if t_before <= t <= t_after and t_after - t_before <= PAIR_GAP_S:
            fraction = (t - t_before) / (t_after - t_before) if t_after > t_before else 0.0
            return t, u_before + fraction * (u_after - u_before), v_before + fraction * (v_after - v_before)
    if recent_detections:
        nearest = min(recent_detections, key=lambda detection: abs(detection[0] - t))
        if abs(nearest[0] - t) <= NEAREST_GAP_S:
            return nearest
    return None


def paired_table_point(top_camera, top_detection, side_camera, side_detection):
    if top_detection is None or side_detection is None:
        return None
    if abs(top_detection[0] - side_detection[0]) > PAIR_GAP_S:
        return None
    point, _ = two_view.triangulate(top_camera, top_detection[1:], side_camera, side_detection[1:])
    return point


def target_from_fit(fitter, args):
    t_cross, y_hit, z_hit = predict_plane_crossing(fitter.last_fit, args.fwd)
    if t_cross is None or y_hit is None:
        return None
    if z_hit is not None and z_hit < fitter.table_z:
        return None  # wait for post-bounce fit
    y_cmd = min(max(y_hit, -args.ymax), args.ymax)
    z_cmd = args.zmin if z_hit is None else min(max(z_hit, args.zmin), args.zmax)
    return (-args.fwd, y_cmd, z_cmd), t_cross, y_hit, z_hit


class Arm:
    def __init__(self, pi, ready):
        self.pi = pi
        self.ready = ready
        self.go(ready, time.monotonic())

    def go(self, target, now):
        self.pi.send(*target)
        self.target = target
        self.t_sent = now

    def at_ready(self):
        return self.target == self.ready


def main():
    args = parse_args()
    cameras = {
        'top': setup3d.TimedCamera(args.top_cam, args.top_size, args.top_fps, args.top_delay),
        'side': setup3d.TimedCamera(args.side_cam, args.side_size, args.side_fps, args.side_delay),
    }
    models = {name: load_camera_model(name) for name in cameras}
    hsv_ranges = {'top': tuple(args.top_hsv), 'side': tuple(args.side_hsv)}
    process_frame = {'top': process_overhead_frame, 'side': process_side_frame}
    other_camera = {'top': 'side', 'side': 'top'}

    fitter = FlightFitter(window_s=0.5, min_points=4, max_gap=0.08, outlier_dist=0.04, max_outliers=3)
    ready = (-args.fwd, 0.0, args.zmin)
    arm = Arm(tc.PiLink(args.pi), ready)

    stats = {name: FrameStats() for name in cameras}
    latest_frames = {}
    latest_frame_times = {}
    latest_balls = {name: None for name in cameras}
    recent_detections = {name: [] for name in cameras}
    last_frame_numbers = {}
    for name, cam in cameras.items():
        latest_frames[name], latest_frame_times[name], last_frame_numbers[name] = cam.read()
        size = (latest_frames[name].shape[1], latest_frames[name].shape[0])
        calibrated_size = tuple(setup3d.load_intrinsics(name)[2])
        print(f'{name}: {size[0]}x{size[1]} (calibrated at {calibrated_size[0]}x{calibrated_size[1]})')
        if size != calibrated_size:
            sys.exit(f'{name} camera gives {size[0]}x{size[1]} but was calibrated at '
                     f'{calibrated_size[0]}x{calibrated_size[1]}: every 3D point would be wrong. '
                     f'Pass --{name}-size {calibrated_size[0]} {calibrated_size[1]} (or recalibrate).')

    log, log_path = open_log()
    print(f'ready pose sent: model {ready}; logging to {os.path.normpath(log_path)}')
    win = 'flight test'
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    last_draw_time = 0.0
    last_seen = time.monotonic()
    try:
        while True:
            for name, cam in cameras.items():
                frame, t, frame_number = cam.read()
                if frame_number == last_frame_numbers[name]:
                    continue
                skipped = frame_number - last_frame_numbers[name] - 1
                last_frame_numbers[name] = frame_number
                now = time.monotonic()
                lag_s = now - t
                stats[name].add(t, skipped, lag_s)
                latest_frames[name] = frame
                latest_frame_times[name] = t

                row = {'t': round(t, 4), 'camera': name, 'frame_number': frame_number,
                       'skipped': skipped, 'lag_ms': round(1000 * lag_s, 1)}

                other = other_camera[name]
                sample_row, latest_balls[name] = process_frame[name](
                    frame, t, models[name], fitter, hsv_ranges[name], models[other],
                    detection_at(recent_detections[other], t))
                row.update(sample_row)
                if latest_balls[name] is not None:
                    history = recent_detections[name]
                    history.append((t, latest_balls[name][0], latest_balls[name][1]))
                    history.sort()
                    recent_detections[name] = [d for d in history if history[-1][0] - d[0] <= DETECTION_HISTORY_S]
                    last_seen = now
                    x_now, y_now, z_now = predicted_xyz(fitter.last_fit, t)
                    row.update({key: round(value, 4) for key, value in
                                (('x_n', x_now), ('y_n', y_now), ('z_n', z_now)) if value is not None})

                    prediction = target_from_fit(fitter, args)
                    if prediction is not None:
                        target, t_cross, y_hit, z_hit = prediction
                        row.update(time_to_cross_s=round(t_cross - t, 3), y_hit=round(y_hit, 4))
                        if z_hit is not None:
                            row['z_hit'] = round(z_hit, 4)
                        moved = np.hypot(target[1] - arm.target[1], target[2] - arm.target[2])
                        if moved > RESEND_DIST and now - arm.t_sent > RESEND_GAP:
                            arm.go(target, now)
                            row.update(sent_y=round(target[1], 4), sent_z=round(target[2], 4), event='sent')
                            print(f'send y {target[1]:+.3f} z {target[2]:+.3f} m | crossing in {t_cross - t:.2f} s')
                log.writerow(row)

            now = time.monotonic()
            if now - last_seen > BALL_GONE_S and not arm.at_ready():
                fitter.reset()
                recent_detections = {name: [] for name in cameras}
                arm.go(ready, now)
                log.writerow({'t': round(now, 4), 'event': 'ready'})

            ack = arm.pi.poll_ack()
            if ack:
                print(f'  ack: IK {1000 * ack[0]:.0f} ms, Pi {1000 * ack[1]:.0f} ms, move {ack[2]:.2f} s')

            if now - last_draw_time > 1.0 / DRAW_HZ:
                cv2.imshow(win, draw_views(latest_frames, latest_frame_times, latest_balls, stats,
                                           arm.target, fitter, models, args))
                last_draw_time = now

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('r'):
                fitter.reset()
                arm.go(ready, now)
    finally:
        for cam in cameras.values():
            cam.close()
        cv2.destroyAllWindows()
    print(f'logged to {os.path.normpath(log_path)}')


# generated by an llm

LOG_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'flight_runs')
LOG_FIELDS = ['t', 'camera', 'frame_number', 'skipped', 'lag_ms', 'u_px', 'v_px', 'x', 'y', 'z', 'used_fit_for_correction',
              'x_n', 'y_n', 'z_n', 'time_to_cross_s', 'y_hit', 'z_hit', 'sent_y', 'sent_z', 'event']

VIEW_HEIGHT = 360
DRAW_HZ = 30

PATH_COLOR = (255, 255, 0)
CROSSING_COLOR = (0, 255, 255)
TARGET_COLOR = (255, 0, 255)
PLANE_COLOR = (160, 160, 160)
NOW_COLOR = (0, 140, 255)
PATH_POINTS = 40


def open_log():
    os.makedirs(LOG_DIR, exist_ok=True)
    path = os.path.join(LOG_DIR, time.strftime('run_%Y%m%d_%H%M%S.csv'))
    log = csv.DictWriter(open(path, 'w', newline=''), fieldnames=LOG_FIELDS, restval='')
    log.writeheader()
    return log, path


class FrameStats:
    def __init__(self, window_s=1.0):
        self.window_s = window_s
        self.capture_times = deque()
        self.skipped_total = 0
        self.last_lag_ms = 0.0

    def add(self, t, skipped, lag_s):
        self.capture_times.append(t)
        while t - self.capture_times[0] > self.window_s:
            self.capture_times.popleft()
        self.skipped_total += skipped
        self.last_lag_ms = 1000 * lag_s

    def fps(self):
        if len(self.capture_times) < 2:
            return 0.0
        return (len(self.capture_times) - 1) / (self.capture_times[-1] - self.capture_times[0])


def project_fitter_points(camera, fitter_points):
    table_points = np.array([fitter_to_table(p) for p in fitter_points], dtype=np.float64)
    camera_points = table_points @ camera.R.T + camera.t
    depth = camera_points[:, 2]
    in_view = ((depth > 0.05) & (np.abs(camera_points[:, 0]) < 1.2 * depth)
               & (np.abs(camera_points[:, 1]) < 1.2 * depth))
    if not in_view.any():
        return []
    rvec, _ = cv2.Rodrigues(camera.R)
    pixels, _ = cv2.projectPoints(table_points[in_view], rvec, camera.t, camera.K, camera.dist)
    return [tuple(int(round(c)) for c in px) for px in pixels.reshape(-1, 2)]


def draw_prediction(view, camera, frame_time, fitter, arm_target, args):
    labels = []

    corners = [(args.fwd, -args.ymax, args.zmin), (args.fwd, args.ymax, args.zmin),
               (args.fwd, args.ymax, args.zmax), (args.fwd, -args.ymax, args.zmax)]
    plane_pixels = project_fitter_points(camera, corners)
    if len(plane_pixels) == 4:
        cv2.polylines(view, [np.array(plane_pixels, np.int32)], True, PLANE_COLOR, 1)

    target_pixels = project_fitter_points(camera, [(-arm_target[0], arm_target[1], arm_target[2])])
    if target_pixels:
        cv2.drawMarker(view, target_pixels[0], TARGET_COLOR, cv2.MARKER_CROSS, 18, 2)

    fit = fitter.last_fit
    if fit is None or not all(f'{axis}0' in fit for axis in 'xyz'):
        return labels
    t_start = min(samples[0][0] for samples in fitter.samples.values() if samples)
    t_cross, y_hit, z_hit = predict_plane_crossing(fit, args.fwd)
    t_end = t_cross if t_cross is not None else fit['x_t0'] + 0.3
    times = np.linspace(t_start, t_end, PATH_POINTS)
    path_pixels = project_fitter_points(camera, [predicted_xyz(fit, t) for t in times])
    if len(path_pixels) > 1:
        cv2.polylines(view, [np.array(path_pixels, np.int32)], False, PATH_COLOR, 2)

    now_pixels = project_fitter_points(camera, [predicted_xyz(fit, frame_time)])
    if now_pixels:
        cv2.circle(view, now_pixels[0], 12, NOW_COLOR, 2)

    if t_cross is not None and z_hit is not None:
        crossing_pixels = project_fitter_points(camera, [(args.fwd, y_hit, z_hit)])
        if crossing_pixels:
            cv2.circle(view, crossing_pixels[0], 7, CROSSING_COLOR, -1)
            labels.append((f'hit y {y_hit:+.2f} z {z_hit:.2f}', crossing_pixels[0]))
    return labels


def draw_views(latest_frames, latest_frame_times, latest_balls, stats, arm_target, fitter, models, args):
    views = []
    for name, frame in latest_frames.items():
        view = frame.copy()
        labels = draw_prediction(view, models[name], latest_frame_times[name], fitter, arm_target, args)
        ball = latest_balls[name]
        if ball is not None:
            cv2.circle(view, (int(ball[0]), int(ball[1])), max(int(ball[2]), 3) + 4, (0, 255, 0), 2)
        height, width = view.shape[:2]
        flipped = name in setup3d.UPSIDE_DOWN_CAMERAS
        if flipped:
            view = cv2.rotate(view, cv2.ROTATE_180)
        scale = VIEW_HEIGHT / view.shape[0]
        view = cv2.resize(view, (round(view.shape[1] * scale), VIEW_HEIGHT))
        for label, (u, v) in labels:
            if flipped:
                u, v = width - 1 - u, height - 1 - v
            cv2.putText(view, label, (int(u * scale) + 10, int(v * scale) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, CROSSING_COLOR, 2)
        camera_stats = stats[name]
        tc.draw_text(view, f'{name}: {camera_stats.fps():.0f} fps  lag {camera_stats.last_lag_ms:.0f} ms  '
                           f'skipped {camera_stats.skipped_total}', 0.6)
        views.append(view)
    combined = cv2.hconcat(views)
    cv2.putText(combined, f'arm target y {arm_target[1]:+.3f}  z {arm_target[2]:+.3f}', (20, VIEW_HEIGHT - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return combined


if __name__ == '__main__':
    main()