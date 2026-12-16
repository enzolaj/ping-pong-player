# ping-pong-player
Repository for the Computational Introduction to Robotics Final Project Fall 2026: Ping-Pong-Player, a HiWonder 5-DOF arm that blocks a 
thrown ping-pong ball, using an overhead iPhone camera and a side RealSense camera. More technical detail can be found at our write-up: https://enzolaj.github.io/ping-pong-player/

### Project Team: Enzo Smajlaj, Vanessa Aguilar Flores, Irene Hong

How it works: a laptop reads both cameras at 60 fps, finds the ball in each frame by its color, and turns
those pixels into 3D positions using the calibrated camera poses. A physics fit (gravity plus air drag) over
the last half second of positions predicts where the ball will cross a plane just in front of the robot,
and that point is sent over UDP to the Raspberry Pi on the arm, which solves inverse kinematics and moves
the gripper there. Targets keep updating as the fit improves, so the arm is always moving toward the newest
prediction. A MuJoCo simulator runs the same laptop and Pi code on simulated cameras for repeatable testing.

## Pipeline Layout
| Path | What it does |
|---|---|
| `scripts/flight_test.py` | Main laptop loop: reads both cameras, detects the ball, fits its flight, sends block targets to the Pi |
| `pingpong/ball_extract.py` | HSV ball detection with a motion-predicted search box |
| `scripts/two_view.py` | Pixel to 3D ray, ray/plane intersection, two-ray triangulation |
| `pingpong/trajectory_fit_air.py` | Sliding-window flight fit (fixed gravity and drag) and block-plane crossing |
| `scripts/camera_intrinsics.py`, `scripts/camera_setup_3d.py` | Checkerboard intrinsics and AprilTag camera poses |
| `scripts/table_calib.py` | Table/robot frames and the UDP link to the Pi |
| `pi/arm_server.py` | Runs on the Pi: receives targets, numerical IK, drives the servos |
| `sim/`, `scripts/sim_flight_test.py`, `scripts/sim_eval.py` | MuJoCo simulator that runs the same laptop and Pi code |
| `data/` | Saved camera calibration (`intrinsics_*.json`, `cameras_3d.json`, `calib.json`) |

## Requirements
Python 3, `opencv-contrib-python`, `numpy`, `mujoco` (simulator only), `matplotlib` (plots only).
The Pi needs `funrobo_hiwonder` and `funrobo_kinematics` from Enzo's own
[funrobo-miniprojects](https://github.com/enzolaj/funrobo-miniprojects) repository, built in Olin's Fundamentals
of Robotics course; the arm's numerical inverse kinematics (`FiveDOF.calc_numerical_ik`) comes from there.

## 1. Calibrate both cameras (once per camera placement)
```bash
python3 scripts/camera_intrinsics.py --cam <N> --name top  --size 1280 720 
python3 scripts/camera_intrinsics.py --cam <N> --name side --size 640 480  
python3 scripts/camera_setup_3d.py   --cam <N> --name top  --size 1280 720
python3 scripts/camera_setup_3d.py   --cam <N> --name side --size 640 480
```

## 2. Start the arm server on the Raspberry Pi
```bash
sudo iw wlan0 set power_save off
python3 pi/arm_server.py
```

## 3. Run live blocking on the laptop
```bash
python3 scripts/flight_test.py --top-cam <N> --side-cam <N> --top-delay 0.05 --pi <pi_ip>
```
Press `r` to reset the fitter and return to the ready pose, `q` to quit. Each run logs every frame to `data/flight_runs/`.

## 4. Simulator
The arm model comes from the [HiWonder ArmPi FPV](https://github.com/Hiwonder/ArmPi-FPV) URDF package
(`src/armpi_fpv_descrption`). Put it next to this repo as `armpi_fpv_description/`, or set `ARMPI_URDF_DIR`.
```bash
python3 scripts/sim_flight_test.py --top-delay 0.09        # one simulated throw through the real pipeline
python3 sim/render.py                                      # render the newest throw to mp4
python3 scripts/sim_eval.py --name <name>                  # evaluation sweep (~11 min)
python3 viz/sim_eval_plots.py data/sim_eval/<name>/results.pkl
python3 sim/render_eval.py data/sim_eval/<name>/results.pkl --gif baseline
```
