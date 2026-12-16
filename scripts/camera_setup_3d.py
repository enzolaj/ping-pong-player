"""Find each camera's pose in the table frame from AprilTags, plus camera tools the other scripts share.

python3 scripts/camera_setup_3d.py --cam <N> --name top --size 1280 720
Saves to data/cameras_3d.json. The tag layout, timestamped camera reader and calibration loaders here
are also used by flight_test.py and the simulator.
"""
import argparse
import json
import os
import threading
import time

import cv2
import numpy as np

import table_calib as tc

TAG_DICT = cv2.aruco.DICT_APRILTAG_36h11
TAG_SIZE = 0.060

PLUS_X = (1.0, 0.0, 0.0)
MINUS_X = (-1.0, 0.0, 0.0)
PLUS_Y = (0.0, 1.0, 0.0)
MINUS_Y = (0.0, -1.0, 0.0)
UP = (0.0, 0.0, 1.0)

FLOOR_TAG_CENTERS_CM = {
    'bottom_left': (0.0, 0.0),
    'top_left': (-0.2, 82.8),
    'top_right': (83.8, 77.9),
    'bottom_right': (84.2, 0.8),
}
FLOOR_TAG_TOP = MINUS_Y
FLOOR_TAG_IDS = {
    'bottom_left': 4, 'top_left': 5, 'top_right': 6, 'bottom_right': 7,
}

WALL_TAG_CENTERS_CM = {
    'bottom_right': (0.0, 0.0),
    'bottom_left': (0.0, 56.6),
    'top_left': (32.75, 56.6),
    'top_right': (32.75, 0.0),
}
WALL_TAG_IDS = {
    'bottom_right': 2, 'bottom_left': 0, 'top_left': 1, 'top_right': 3,
}
WALL_TAG_TOP = MINUS_Y

# x, y solved from a top frame that sees wall tag 2 + the side camera's wall view (2026-12-13);
# z = tag 2's center height, measured by tape (the top camera can't tell height from distance)
WALL_ORIGIN_IN_FLOOR_CM = (91.5, 15.2, 3.8)
WALL_LEFT_DIRECTION = PLUS_Y
WALL_LEAN_DEG = 2.5
# how far the wall is turned about the vertical (counterclockwise seen from above) away from
# WALL_LEFT_DIRECTION. Barely visible from the wall tags or floor tags next to the wall; found by
# making the side camera's near floor tag 4 line up (2026-12-14)
WALL_YAW_DEG = 5.0

TABLE_Z_IN_MODEL = 0.020  # table surface sits 2 cm above the robot's base origin

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
CAMERAS_PATH = os.path.join(DATA_DIR, 'cameras_3d.json')


def build_tag_layout():
    """Return each tag's (center, top direction, facing direction) in the table frame."""
    layout = {}
    for position, (x_cm, y_cm) in FLOOR_TAG_CENTERS_CM.items():
        center = (x_cm / 100, y_cm / 100, 0.0)
        layout[FLOOR_TAG_IDS[position]] = (center, FLOOR_TAG_TOP, UP)

    origin = np.array(WALL_ORIGIN_IN_FLOOR_CM) / 100
    # 1. turn the wall's along-the-wall direction (and the tags' "top") about the vertical
    yaw = np.radians(WALL_YAW_DEG)
    turn = np.array([[np.cos(yaw), -np.sin(yaw), 0.0],
                     [np.sin(yaw), np.cos(yaw), 0.0],
                     [0.0, 0.0, 1.0]])
    left = turn @ np.array(WALL_LEFT_DIRECTION)
    tag_top = tuple(turn @ np.array(WALL_TAG_TOP))
    # 2. tilt the wall's up direction back by the lean, toward the horizontal direction it leans to
    lean = np.radians(WALL_LEAN_DEG)
    leans_toward = np.cross(left, UP)
    up = np.sin(lean) * leans_toward + np.cos(lean) * np.array(UP)
    facing = tuple(np.cross(-left, up))
    for position, (wall_x_cm, wall_y_cm) in WALL_TAG_CENTERS_CM.items():
        center = tuple(origin + (wall_x_cm / 100) * up + (wall_y_cm / 100) * left)
        layout[WALL_TAG_IDS[position]] = (center, tag_top, facing)
    return layout


TAG_LAYOUT_3D = build_tag_layout()

TAG_GROUPS = {
    'floor': set(FLOOR_TAG_IDS.values()),
    'wall': set(WALL_TAG_IDS.values()),
    'all': set(TAG_LAYOUT_3D),
}
DEFAULT_TAG_GROUP_BY_CAMERA = {'top': 'floor', 'side': 'all'}
UPSIDE_DOWN_CAMERAS = {'side'}


def intrinsics_path(name):
    """Return the path of a camera's saved intrinsics file."""
    return os.path.join(DATA_DIR, f'intrinsics_{name}.json')


def table_to_model_3d(table_x, table_y, table_z):
    """Convert a table-frame point to the robot (model) frame."""
    model_x, model_y = tc.table_to_model(table_x, table_y)
    return model_x, model_y, table_z + TABLE_Z_IN_MODEL


class TimedCamera:
    """Reads a camera on a background thread and timestamps each frame at capture."""

    def __init__(self, src, size=None, fps=None, delay_s=0.0):
        self.cap = cv2.VideoCapture(int(src) if str(src).isdigit() else src)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # no queue, so reads are always the newest frame
        if size is not None:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        if fps is not None:
            self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.delay_s = delay_s
        self.frame = None
        self.t = 0.0
        self.count = 0
        self.lock = threading.Lock()
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        # wait for the first frame so callers never get None
        while self.frame is None:
            time.sleep(0.01)

    def _run(self):
        """Grab frames forever, stamping each with the grab time minus the camera delay."""
        while self.running:
            # stamp at grab, before decoding, so decode time doesn't count as lag.
            # delay_s backs out transport lag the camera adds before we ever see the frame (droidcam)
            self.cap.grab()
            t = time.monotonic() - self.delay_s
            ok, frame = self.cap.retrieve()
            if ok:
                with self.lock:
                    self.frame = frame
                    self.t = t
                    self.count += 1

    def read(self):
        """Return the newest (frame, timestamp, frame count)."""
        with self.lock:
            return self.frame, self.t, self.count

    def close(self):
        """Stop the capture thread and release the camera."""
        self.running = False
        self.thread.join(timeout=2.0)
        self.cap.release()


_tag_detector = cv2.aruco.ArucoDetector(
    cv2.aruco.getPredefinedDictionary(TAG_DICT),
    cv2.aruco.DetectorParameters(),
)


def detect_tags(frame):
    """Return {tag id: 4 corner pixels} for every AprilTag in a frame."""
    corners, ids, _ = _tag_detector.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    found = {}
    if ids is not None:
        for tag_corners, tag_id in zip(corners, ids.flatten()):
            found[int(tag_id)] = tag_corners[0]
    return found


def tag_corners_table(tag_id):
    """Return a tag's 4 corners in the table frame, in detection order."""
    center, top, facing = (np.array(v) for v in TAG_LAYOUT_3D[tag_id])
    right = np.cross(top, facing)
    half = TAG_SIZE / 2
    # same corner order aruco reports, top-left then clockwise
    return np.array([
        center + half * (-right + top),
        center + half * (right + top),
        center + half * (right - top),
        center + half * (-right - top),
    ])


def load_intrinsics(name):
    """Return a camera's saved (K, dist, image size)."""
    with open(intrinsics_path(name)) as f:
        data = json.load(f)
    return np.array(data['K']), np.array(data['dist']), tuple(data['image_size'])


def camera_pose_from_tags(corners_by_id, K, dist):
    """Solve the camera pose from tag corners.

    Returns (R, t, rms_px, ids used, rms_px per tag), or None if no known tags were seen.
    """
    ids_used = sorted(tag_id for tag_id in corners_by_id if tag_id in TAG_LAYOUT_3D)
    if not ids_used:
        return None
    table_points = np.concatenate([tag_corners_table(tag_id) for tag_id in ids_used])
    image_points = np.concatenate([corners_by_id[tag_id] for tag_id in ids_used]).astype(np.float64)

    # sqpnp for a solid first guess, then LM to polish it
    _, rvec, tvec = cv2.solvePnP(table_points, image_points, K, dist, flags=cv2.SOLVEPNP_SQPNP)
    rvec, tvec = cv2.solvePnPRefineLM(table_points, image_points, K, dist, rvec, tvec)

    projected, _ = cv2.projectPoints(table_points, rvec, tvec, K, dist)
    squared_errors = np.sum((projected.reshape(-1, 2) - image_points) ** 2, axis=1)
    rms_px = float(np.sqrt(np.mean(squared_errors)))
    # per-tag error points at a tag whose measured position is off
    errors_per_tag = squared_errors.reshape(len(ids_used), 4)
    rms_px_by_tag = {tag_id: float(np.sqrt(np.mean(errors)))
                     for tag_id, errors in zip(ids_used, errors_per_tag)}
    R, _ = cv2.Rodrigues(rvec)
    return R, tvec.flatten(), rms_px, ids_used, rms_px_by_tag


def camera_position_table(R, t):
    """Return the camera's position in the table frame."""
    return -R.T @ t


def live_camera_pose(cam, K, dist, n_frames, win, allowed_ids, flip):
    """Average tag corners over several live frames and solve the camera pose."""
    # averaging over frames smooths out corner jitter.
    # tags we know but aren't solving w/ get averaged too, so they can cross-check the result
    corner_sums = {}
    corner_counts = {}
    frames_used = 0
    while frames_used < n_frames:
        frame, _, _ = cam.read()
        found = detect_tags(frame)
        known = {tag_id: corners for tag_id, corners in found.items() if tag_id in allowed_ids}
        for tag_id, corners in found.items():
            if tag_id in TAG_LAYOUT_3D and tag_id not in allowed_ids:
                corner_sums[tag_id] = corner_sums.get(tag_id, 0.0) + corners
                corner_counts[tag_id] = corner_counts.get(tag_id, 0) + 1
        if known:
            frames_used += 1
            for tag_id, corners in known.items():
                corner_sums[tag_id] = corner_sums.get(tag_id, 0.0) + corners
                corner_counts[tag_id] = corner_counts.get(tag_id, 0) + 1

        vis = frame.copy()
        for corners in found.values():
            cv2.polylines(vis, [corners.astype(np.int32)], True, (0, 200, 255), 2)
        labels = [(f'id{tag_id}', corners.mean(axis=0)) for tag_id, corners in found.items()]
        status = (f'using tags: {sorted(known)}  ignoring: {sorted(set(found) - set(known))}  '
                  f'({frames_used}/{n_frames})')
        show_frame(win, vis, flip, status, labels)
        cv2.waitKey(30)

    # keep tags seen in at least half of frames
    averaged = {tag_id: corner_sums[tag_id] / corner_counts[tag_id] for tag_id in corner_sums
                if corner_counts[tag_id] >= frames_used / 2}
    used = {tag_id: corners for tag_id, corners in averaged.items() if tag_id in allowed_ids}
    unused = {tag_id: corners for tag_id, corners in averaged.items() if tag_id not in allowed_ids}
    return camera_pose_from_tags(used, K, dist), unused


def save_camera_pose(name, K, dist, R, t, rms_px, ids_used):
    """Save a camera's intrinsics and pose to data/cameras_3d.json."""
    cameras = {}
    if os.path.exists(CAMERAS_PATH):
        with open(CAMERAS_PATH) as f:
            cameras = json.load(f)
    cameras[name] = {
        'K': K.tolist(),
        'dist': dist.flatten().tolist(),
        'R': R.tolist(),
        't': t.tolist(),
        'position_table': camera_position_table(R, t).tolist(),
        'rms_px': rms_px,
        'tag_ids': ids_used,
        'saved': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    with open(CAMERAS_PATH, 'w') as f:
        json.dump(cameras, f, indent=2)


def load_camera(name):
    """Return a camera's saved K, dist, R and t."""
    with open(CAMERAS_PATH) as f:
        saved = json.load(f)[name]
    return {key: np.array(saved[key]) for key in ('K', 'dist', 'R', 't')}


def main():
    """Solve and save one camera's pose from the tags it sees."""
    p = argparse.ArgumentParser()
    p.add_argument('--cam', required=True, help='camera index or stream url')
    p.add_argument('--name', required=True, help='camera name (e.g. top or side)')
    p.add_argument('--size', nargs=2, type=int, default=None, metavar=('W', 'H'),
                   help='capture resolution (must match intrinsics)')
    p.add_argument('--tags', choices=sorted(TAG_GROUPS), default=None,
                   help='which tags to solve from (default: floor for top, wall for side, else all)')
    p.add_argument('--flip', action=argparse.BooleanOptionalAction, default=None,
                   help='show the window rotated 180 deg (default: on for side)')
    args = p.parse_args()
    tag_group = args.tags or DEFAULT_TAG_GROUP_BY_CAMERA.get(args.name, 'all')
    flip = args.name in UPSIDE_DOWN_CAMERAS if args.flip is None else args.flip
    print(f'solving from {tag_group} tags: {sorted(TAG_GROUPS[tag_group])}')

    K, dist, intrinsics_size = load_intrinsics(args.name)
    cam = TimedCamera(args.cam, size=args.size)
    win = f'pose {args.name}'
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    frame, _, _ = cam.read()
    print(f'intrinsics calibrated at {intrinsics_size[0]}x{intrinsics_size[1]}, '
          f'camera giving {frame.shape[1]}x{frame.shape[0]} (must match)')

    print('looking for tags ...')
    (R, t, rms_px, ids_used, rms_px_by_tag), unused_tags = live_camera_pose(cam, K, dist, 30, win,
                                                                            TAG_GROUPS[tag_group], flip)
    position = camera_position_table(R, t)
    print(f'tags used: {ids_used}')
    print(f'reprojection error: {rms_px:.2f} px')
    for tag_id, tag_rms in rms_px_by_tag.items():
        print(f'  tag {tag_id}: {tag_rms:.2f} px')
    print(f'camera center (table frame): x {position[0]:+.3f}  y {position[1]:+.3f}  z {position[2]:+.3f} m')
    if unused_tags:
        print('cross-check, tags seen but not used in the solve (should be a few px if the layout is right):')
        for tag_id, error in sorted(cross_check_tags(R, t, K, dist, unused_tags).items()):
            print(f'  tag {tag_id}: {error:.1f} px')

    while True:
        frame, _, _ = cam.read()
        vis = frame.copy()
        draw_reprojection(vis, R, t, K, dist, ids_used)
        show_frame(win, vis, flip, 's save | q quit')
        key = cv2.waitKey(30) & 0xFF
        if key == ord('s'):
            save_camera_pose(args.name, K, dist, R, t, rms_px, ids_used)
            print(f'saved {args.name} in {os.path.normpath(CAMERAS_PATH)}')
            break
        if key == ord('q'):
            break

    cam.close()
    cv2.destroyAllWindows()


# generated by an llm

def cross_check_tags(R, t, K, dist, corners_by_id):
    """Return each tag's reprojection error (px), including tags not used in the solve."""
    rvec, _ = cv2.Rodrigues(R)
    errors = {}
    for tag_id, detected in corners_by_id.items():
        projected, _ = cv2.projectPoints(tag_corners_table(tag_id), rvec, t, K, dist)
        errors[tag_id] = float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - detected) ** 2, axis=1))))
    return errors


def show_frame(win, vis, flip, status, tag_labels=()):
    """Show a frame with tag labels and a status line, rotated if the camera is upside down."""
    if flip:
        vis = cv2.rotate(vis, cv2.ROTATE_180)
    height, width = vis.shape[:2]
    for text, (x, y) in tag_labels:
        if flip:
            x, y = width - 1 - x, height - 1 - y
        cv2.putText(vis, text, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
    tc.draw_text(vis, status, 0.6)
    cv2.imshow(win, vis)


def axes_anchor_table(R, t, K, image_size, ids):
    """Return where to draw the table axes: the origin if in view, else the tags' center."""
    origin_in_camera = t
    if origin_in_camera[2] > 0:
        u, v, w = K @ origin_in_camera
        if 0 <= u / w < image_size[0] and 0 <= v / w < image_size[1]:
            return np.zeros(3)
    return np.mean([TAG_LAYOUT_3D[tag_id][0] for tag_id in ids], axis=0)


def draw_reprojection(img, R, t, K, dist, ids):
    """Draw the solved tag corners and table axes over the image."""
    rvec, _ = cv2.Rodrigues(R)
    for tag_id in ids:
        projected, _ = cv2.projectPoints(tag_corners_table(tag_id), rvec, t, K, dist)
        for point in projected.reshape(-1, 2):
            cv2.circle(img, (int(point[0]), int(point[1])), 4, (255, 0, 255), -1)

    anchor = axes_anchor_table(R, t, K, (img.shape[1], img.shape[0]), ids)
    cv2.drawFrameAxes(img, K, dist, rvec, R @ anchor + t, 0.10)


if __name__ == '__main__':
    main()
