"""Run flight_test.py unchanged against the MuJoCo simulator instead of real cameras and a real Pi.

python3 scripts/sim_flight_test.py --top-delay 0.09 [--throw x0 y0 z0 y z T] [--headless]
Simulator options are read first; everything else goes to flight_test. The physics, fits and
targets are saved as a recording for sim/render.py.
"""
import argparse
import os
import pickle
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import sim  # sets up import paths
import camera_setup_3d as setup3d
import flight_test
from sim.ball import planned_throw
from sim.clock import SimTime
from sim.world import SimHandle

SIM_RUNS_DIR = os.path.join(sim.REPO_DIR, 'data', 'sim_runs')

# underhand toss: released 1.1 m out, 0.25 m up, crossing mid-reach after 0.5 s
DEFAULT_THROW = (1.1, 0.05, 0.25, 0.03, 0.17, 0.5)


def parse_sim_args():
    """Read the simulator options and leave the rest of the command line for flight_test."""
    p = argparse.ArgumentParser(add_help=False)
    # release point and crossing (fitter frame, m), and flight time (s)
    p.add_argument('--throw', type=float, nargs=6, default=DEFAULT_THROW)
    p.add_argument('--time-scale', type=float, default=1.0)
    p.add_argument('--headless', action='store_true')
    p.add_argument('--pi-server', default='arm_server')   # module in pi/
    p.add_argument('--out-dir', default=SIM_RUNS_DIR)
    p.add_argument('--pi-ip', default='127.0.0.1')   # any 127.x.x.x; differ per sim to run several at once
    sim_args, rest = p.parse_known_args()
    sys.argv = [sys.argv[0], '--top-cam', 'top', '--side-cam', 'side', '--pi', sim_args.pi_ip] + rest
    return sim_args


class RecordingFitter(flight_test.FlightFitter):
    """FlightFitter that also records every fit it makes, with its time."""

    fits = []

    def fit(self):
        """Fit as usual and record the result."""
        result = super().fit()
        if result is not None:
            RecordingFitter.fits.append((flight_test.time.monotonic(), dict(result)))
        return result


def main():
    """Start the simulator, run flight_test against it, and save the recording."""
    sim_args = parse_sim_args()
    flight_args = flight_test.parse_args()
    os.makedirs(sim_args.out_dir, exist_ok=True)
    run_name = time.strftime('sim_%Y%m%d_%H%M%S')
    physics_part_path = os.path.join(sim_args.out_dir, run_name + '_physics.pkl')

    # 1. start the room and the Pi
    settings = {
        'block_plane_x': flight_args.fwd, 'time_scale': sim_args.time_scale, 'cameras_path': setup3d.CAMERAS_PATH,
        'pi_server': sim_args.pi_server, 'pi_ip': sim_args.pi_ip,
        'throw': planned_throw(sim_args.throw[:3], *sim_args.throw[3:], flight_args.fwd),
    }
    handle = SimHandle(settings, recording_path=physics_part_path)

    # 2. swap the cameras, their (zero) distortion and flight_test's clock; record every fit and every send
    setup3d.TimedCamera = lambda src, size, fps, delay_s: handle.camera(src, delay_s)
    real_load_camera_model = flight_test.load_camera_model

    # mujoco renders a perfect pinhole, so the real lens distortion has to go
    def load_camera_model(name):
        camera = real_load_camera_model(name)
        camera.dist = np.zeros(5)
        return camera

    flight_test.load_camera_model = load_camera_model
    flight_test.time = SimTime(handle.clock)
    flight_test.FlightFitter = RecordingFitter
    flight_test.LOG_DIR = sim_args.out_dir
    sends = []
    real_go = flight_test.Arm.go

    def recording_go(arm, target, now):
        sends.append((now, tuple(target)))
        real_go(arm, target, now)

    flight_test.Arm.go = recording_go

    # 3. quit flight_test's loop once the throw is done
    real_wait_key = cv2.waitKey

    def wait_key(delay):
        if handle.all_done.is_set():
            return ord('q')
        if sim_args.headless:
            time.sleep(0.0005)
            return -1
        return real_wait_key(delay)

    cv2.waitKey = wait_key
    if sim_args.headless:
        cv2.imshow = lambda *args: None
        cv2.namedWindow = lambda *args: None
        cv2.destroyAllWindows = lambda *args: None

    # 4. the real pipeline
    flight_test.main()
    handle.shut_down()

    # 5. one recording with everything sim/render.py needs
    with open(physics_part_path, 'rb') as f:
        recording = pickle.load(f)
    os.remove(physics_part_path)
    recording.update(fits=RecordingFitter.fits, sends=sends, fwd=flight_args.fwd, cameras_path=setup3d.CAMERAS_PATH,
                     sim_args=vars(sim_args), flight_args=vars(flight_args))
    path = os.path.join(sim_args.out_dir, run_name + '.pkl')
    with open(path, 'wb') as f:
        pickle.dump(recording, f)

    lag = recording['capture_lag_ms']
    print(f'[sim] physics behind its clock at captures (sim ms): median {lag["median"]:.1f}, '
          f'99th pct {lag["p99"]:.1f}, max {lag["max"]:.1f}' +
          ('  <- falling behind: lower --time-scale' if lag['p99'] > 10 else ''))
    print(f'[sim] recording: {os.path.relpath(path, sim.REPO_DIR)}')


if __name__ == '__main__':
    main()
