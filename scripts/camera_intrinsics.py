"""Calibrate one camera's intrinsics (K and lens distortion) from checkerboard views.

python3 scripts/camera_intrinsics.py --cam <N> --name top --size 1280 720
Saves to data/intrinsics_<name>.json. Calibrate at the same resolution tracking runs at, K depends on it.
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

import camera_setup_3d as setup3d
import table_calib as tc


def parse_args():
    """Read the camera, name, resolution and checkerboard settings."""
    p = argparse.ArgumentParser()
    p.add_argument('--cam', required=True, help='camera index or droidcam url http://PHONE_IP:4747/video')
    p.add_argument('--name', required=True, help='camera name used in file names, e.g. top or side')
    p.add_argument('--size', nargs=2, type=int, default=None, metavar=('W', 'H'),
                   help='capture resolution, must match what tracking uses')
    p.add_argument('--board', nargs=2, type=int, default=[9, 6], metavar=('COLS', 'ROWS'),
                   help='INNER corners of the checkerboard (squares minus one in each direction)')
    p.add_argument('--square', type=float, default=0.025, help='checkerboard square side (m)')
    p.add_argument('--views', type=int, default=25, help='captures before calibrating')
    p.add_argument('--min-move', type=float, default=40.0,
                   help='px the board must move between captures, so views are actually different')
    p.add_argument('--min-gap', type=float, default=0.7, help='s between captures')
    return p.parse_args()


def board_points(cols, rows, square):
    """Return the checkerboard's inner corners in board coordinates (m)."""
    points = np.zeros((cols * rows, 3), np.float32)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    points[:, :2] = grid * square
    return points


def find_board(gray, cols, rows):
    """Return the checkerboard's inner corners in a grayscale image, or None."""
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY
    found, corners = cv2.findChessboardCornersSB(gray, (cols, rows), flags=flags)
    return corners if found else None


def calibrate(image_points, object_points, image_size):
    """Solve K and distortion from all views; return overall and per-view RMS error (px)."""
    rms_px, K, dist, rotations, translations = cv2.calibrateCamera(
        object_points, image_points, image_size, None, None)

    per_view_rms_px = []
    for obj, img, rvec, tvec in zip(object_points, image_points, rotations, translations):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
        # flatten both so subtraction does not broadcast
        corner_errors = projected.reshape(-1, 2) - img.reshape(-1, 2)
        per_view_rms_px.append(float(np.sqrt(np.mean(np.sum(corner_errors ** 2, axis=1)))))
    return rms_px, K, dist, per_view_rms_px


def save_intrinsics(name, K, dist, image_size, rms_px, n_views, args):
    """Save K, distortion and calibration details to data/intrinsics_<name>.json."""
    os.makedirs(setup3d.DATA_DIR, exist_ok=True)
    data = {
        'K': K.tolist(),
        'dist': dist.flatten().tolist(),
        'image_size': list(image_size),
        'rms_px': rms_px,
        'n_views': n_views,
        'board_inner_corners': args.board,
        'square_m': args.square,
        'saved': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    path = setup3d.intrinsics_path(name)
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)
    return path


def collect_views(cam, args, win):
    """Capture checkerboard views as the board gets moved around.

    Returns (image points, image size), or None if q was pressed.
    """
    cols, rows = args.board
    image_points = []
    last_center = None
    last_capture_t = 0.0
    last_frame_number = -1

    while True:
        frame, _, frame_number = cam.read()
        if frame_number == last_frame_number:
            cv2.waitKey(2)
            continue
        last_frame_number = frame_number
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        image_size = (gray.shape[1], gray.shape[0])
        vis = frame.copy()

        corners = find_board(gray, cols, rows)
        if corners is not None:
            cv2.drawChessboardCorners(vis, (cols, rows), corners, True)

            # only keep views that differ, near-duplicates add nothing to the solve
            center = corners.reshape(-1, 2).mean(axis=0)
            moved = last_center is None or np.linalg.norm(center - last_center) > args.min_move
            waited = time.monotonic() - last_capture_t > args.min_gap
            if moved and waited:
                image_points.append(corners)
                last_center = center
                last_capture_t = time.monotonic()
                vis[:] = 255 - vis  # flash frame to confirm capture

        for captured in image_points:
            c = captured.reshape(-1, 2).mean(axis=0)
            cv2.circle(vis, (int(c[0]), int(c[1])), 6, (0, 255, 0), -1)
        tc.draw_text(vis, f'{args.name}: {len(image_points)}/{args.views} views  (c calibrate, q quit)', 0.7)
        cv2.imshow(win, vis)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            return None
        if key == ord('c') or len(image_points) >= args.views:
            return image_points, image_size


def main():
    """Collect views, calibrate, save, then show the undistorted feed."""
    args = parse_args()
    cam = setup3d.TimedCamera(args.cam, size=args.size)
    win = f'intrinsics {args.name}'
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    collected = collect_views(cam, args, win)
    if collected is None:
        cam.close()
        cv2.destroyAllWindows()
        return
    image_points, image_size = collected

    # llm wrote the solve + printout below
    object_points = [board_points(args.board[0], args.board[1], args.square)] * len(image_points)
    print(f'calibrating from {len(image_points)} views at {image_size[0]}x{image_size[1]} ...')
    rms_px, K, dist, per_view_rms_px = calibrate(image_points, object_points, image_size)

    print(f'rms reprojection error: {rms_px:.3f} px  (aim < 0.5)')
    print(f'fx {K[0, 0]:.1f}  fy {K[1, 1]:.1f}  cx {K[0, 2]:.1f}  cy {K[1, 2]:.1f}')
    print('dist (k1 k2 p1 p2 k3):', ' '.join(f'{d:+.4f}' for d in dist.flatten()))
    worst = int(np.argmax(per_view_rms_px))
    print(f'worst view #{worst}: {per_view_rms_px[worst]:.3f} px  (redo if far above the rest)')

    path = save_intrinsics(args.name, K, dist, image_size, rms_px, len(image_points), args)
    print(f'saved {os.path.normpath(path)}')

    show_undistorted(cam, K, dist, win)
    cam.close()
    cv2.destroyAllWindows()


# generated by an llm

def show_undistorted(cam, K, dist, win):
    """Show the live feed undistorted so straight edges can be checked by eye."""
    while True:
        frame, _, _ = cam.read()
        vis = cv2.undistort(frame, K, dist)
        tc.draw_text(vis, 'undistorted: straight edges should look straight  (q quit)', 0.7)
        cv2.imshow(win, vis)
        if cv2.waitKey(30) & 0xFF == ord('q'):
            return


if __name__ == '__main__':
    main()
