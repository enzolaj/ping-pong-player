"""The simulated room.

MuJoCo physics, rendered camera frames shared with the laptop code, the fake arm and the Pi process,
and throw tracking.
"""
import math
import multiprocessing
import pickle
import threading
import time
from collections import deque
from multiprocessing import shared_memory

import mujoco
import numpy as np

import sim  # sets up import paths
import camera_setup_3d as setup3d
import flight_test
from sim.arm import HOME_ANGLES_DEG, SharedServoMotion, URDF_JOINT_NAMES, gripper_point, urdf_angles_from_dh
from sim.ball import drag_force
from sim.clock import SimClock
from sim.pi_process import run_pi
from sim.scene import BALL_PARKED_POS, CAMERA_NAMES, load_scene

FPS = 60.0
SIDE_OFFSET_S = 0.011          # side camera's capture clock vs the top camera's
DELAY_S = {'top': 0.09, 'side': 0.0}   # droidcam; RealSense over USB
LIVE_ANTIALIAS_SAMPLES = 2
RECORD_HZ = 240               # state samples kept for sim/render.py
PARK_AFTER_CROSSING_S = 0.6   # ball vanishes this long after it crosses (or hits): next throw can start
BLOCK_ZONE_DEPTH = 0.06       # m behind the plane a touch still counts: about a ball + the gripper's depth


# frames across processes

class SharedFrame:
    """One camera's newest frame in shared memory, readable from another process."""

    def __init__(self, image_size, lock, name=None):
        width, height = image_size
        frame_shape = (height, width, 3)
        create = name is None
        self.memory = shared_memory.SharedMemory(name=name, create=create, size=2 * 8 + height * width * 3)
        self.header = np.ndarray(2, np.float64, self.memory.buf[:16])
        self.frame = np.ndarray(frame_shape, np.uint8, self.memory.buf[16:])
        if create:
            self.header[:] = (0.0, -1)
        self.image_size = image_size
        self.lock = lock

    def handle(self):
        """Return what another process needs to open this shared frame."""
        return self.image_size, self.memory.name, self.lock

    def write(self, frame, arrival):
        """Store a new frame and its arrival time."""
        with self.lock:
            self.frame[:] = frame
            self.header[:] = (arrival, self.header[1] + 1)

    def newest(self, known_number):
        """Return (frame, arrival time, number) if newer than known_number, else None."""
        with self.lock:
            if self.header[1] == known_number:
                return None
            return self.frame.copy(), self.header[0], int(self.header[1])


class SimCamera:
    """Drop-in for TimedCamera that reads simulated frames."""

    def __init__(self, frame_handle, told_delay_s):
        image_size, memory_name, lock = frame_handle
        self.shared = SharedFrame(image_size, lock, name=memory_name)
        self.told_delay_s = told_delay_s
        self.newest = (None, 0.0, -1)
        while self.read()[0] is None:   # like TimedCamera: return once frames are flowing
            time.sleep(0.005)

    def read(self):
        """Return the newest (frame, timestamp minus the told delay, frame number)."""
        newer = self.shared.newest(self.newest[2])
        if newer is not None:
            frame, arrival, number = newer
            self.newest = (frame, arrival - self.told_delay_s, number)
        return self.newest

    def close(self):
        """Close the shared memory."""
        self.shared.memory.close()


# the physics process

class SimWorld:
    """Steps MuJoCo, renders the cameras and tracks the throw, all in the physics process."""

    def __init__(self, settings, motion, shared_frames):
        self.model = load_scene()
        self.model.vis.quality.offsamples = LIVE_ANTIALIAS_SAMPLES
        self.data = mujoco.MjData(self.model)
        self.block_plane_x = settings['block_plane_x']
        self.motion = motion
        self.shared_frames = shared_frames

        # 1. handles into the MuJoCo model
        self.ball_body = self.model.body('ball').id
        self.ball_qpos = self.model.joint('ball').qposadr[0]
        self.ball_qvel = self.model.joint('ball').dofadr[0]
        self.ball_geom = self.model.geom('ball').id
        self.arm_qpos = np.array([self.model.joint(name).qposadr[0] for name in URDF_JOINT_NAMES])
        self.arm_qvel = np.array([self.model.joint(name).dofadr[0] for name in URDF_JOINT_NAMES])
        self.arm_geom_mask = np.array([self._is_arm_body(self.model.geom_bodyid[g]) for g in range(self.model.ngeom)])
        self.grasp_site = self.model.site('grasp_point').id

        # 2. cameras: renderers (made here: each owns a GL context), capture schedule, and the
        #    frames captured but not arrived yet
        self.renderers = {}
        for name in CAMERA_NAMES:
            width, height = self.model.cam_resolution[self.model.camera(name).id]
            self.renderers[name] = mujoco.Renderer(self.model, height, width)
        self.next_capture = {'top': 0.0, 'side': SIDE_OFFSET_S}
        self.in_flight = {name: deque() for name in CAMERA_NAMES}

        # 3. the throw, solved (with drag) in the main process before the clock starts
        self.planned_throw = dict(settings['throw'])
        self.throws = []
        self.next_throw_time = 1.5
        self.active_throw = None

        # 4. recording: sim time, ball pos + quat, DH arm angles; and real-time health
        self.recorded_states = []
        self.next_record_time = 0.0
        self.capture_lags_s = []
        self._park_ball()

    def _is_arm_body(self, body):
        """Return whether a body belongs to the arm."""
        arm_base = self.model.body('arm_base').id
        while body != 0:
            if body == arm_base:
                return True
            body = self.model.body_parentid[body]
        return False

    def run(self, clock, stop):
        """Step physics to keep up with the sim clock until told to stop."""
        self.clock = clock
        while not stop.is_set():
            clock_target = clock.now()
            if self.data.time >= clock_target:
                time.sleep(0.0002)
                continue
            while self.data.time < clock_target:
                self._step()

    def _step(self):
        """Advance physics by one step and handle whatever is due (throw, captures, recording)."""
        now = self.data.time

        # 1. arm follows the servo plan (kinematic: angles and speeds set directly)
        dh_angles, dh_speeds = self.motion.angles_and_speeds(now)
        self.data.qpos[self.arm_qpos] = urdf_angles_from_dh(dh_angles)
        self.data.qvel[self.arm_qvel] = urdf_angles_from_dh(dh_speeds)

        # 2. air drag on the ball, then one physics step
        # mujoco has no air, so drag goes on as an external force by hand
        ball_velocity = self.data.qvel[self.ball_qvel:self.ball_qvel + 3]
        self.data.xfrc_applied[self.ball_body, :3] = drag_force(ball_velocity)
        mujoco.mj_step(self.model, self.data)

        # 3. throws: launch, watch for blocks / the plane crossing, park the ball afterwards
        if not self.throws and now >= self.next_throw_time:
            self._launch_throw()
        if self.active_throw is not None:
            self._track_throw()

        # 4. cameras that are due, and frames that have arrived
        for name in CAMERA_NAMES:
            if self.data.time >= self.next_capture[name]:
                self._capture(name)
                self.next_capture[name] += 1.0 / FPS
            # frames get held back by each cam's delay, like the real usb/droidcam lag
            in_flight = self.in_flight[name]
            while in_flight and in_flight[0][0] <= self.data.time:
                arrival, frame = in_flight.popleft()
                self.shared_frames[name].write(frame, arrival)

        # 5. recording
        if self.data.time >= self.next_record_time:
            self.recorded_states.append(np.concatenate([
                [self.data.time], self.data.qpos[self.ball_qpos:self.ball_qpos + 7], dh_angles]))
            self.next_record_time += 1.0 / RECORD_HZ

    def _capture(self, name):
        """Render a camera frame now and queue it to arrive after that camera's delay."""
        renderer = self.renderers[name]
        renderer.update_scene(self.data, name)
        self.in_flight[name].append((self.data.time + DELAY_S[name], renderer.render()[:, :, ::-1]))
        self.capture_lags_s.append((self.data.time, self.clock.now() - self.data.time))

    # throws

    def _park_ball(self):
        """Move the ball out of every camera's view and stop it."""
        self.data.qpos[self.ball_qpos:self.ball_qpos + 3] = BALL_PARKED_POS
        self.data.qpos[self.ball_qpos + 3:self.ball_qpos + 7] = (1, 0, 0, 0)
        self.data.qvel[self.ball_qvel:self.ball_qvel + 6] = 0

    def _launch_throw(self):
        """Launch the planned throw and start tracking it."""
        throw = self.planned_throw
        self.data.qpos[self.ball_qpos:self.ball_qpos + 3] = throw['start_table']
        self.data.qvel[self.ball_qvel:self.ball_qvel + 3] = throw['velocity_table']
        self.data.qvel[self.ball_qvel + 3:self.ball_qvel + 6] = 0
        throw.update(number=len(self.throws) + 1, t_launch=self.data.time, blocked=False, t_hit=None,
                     crossing=None, t_done=None, previous_fitter=None)
        self.active_throw = throw
        self.throws.append(throw)
        aim = throw['aim_fitter']
        print(f'[sim] throw: aimed at plane y {aim[1]:+.3f} z {aim[2]:.3f}, '
              f'{throw["flight_time_to_plane"]:.2f} s to the plane', flush=True)

    def _track_throw(self):
        """Check the active throw for a block, a block-plane crossing, or its end."""
        throw = self.active_throw
        now = self.data.time
        ball = np.array(flight_test.table_to_fitter(self.data.qpos[self.ball_qpos:self.ball_qpos + 3]))

        # 1. a block = the ball touches the arm while still at the plane (not after it got past)
        if not throw['blocked'] and self.data.ncon and ball[0] >= self.block_plane_x - BLOCK_ZONE_DEPTH:
            contact_geoms = self.data.contact.geom[:self.data.ncon]
            ball_contacts = contact_geoms[(contact_geoms == self.ball_geom).any(axis=1)]
            if self.arm_geom_mask[ball_contacts].any():
                throw['blocked'], throw['t_hit'] = True, now
                throw['t_done'] = throw['t_done'] or now + PARK_AFTER_CROSSING_S

        # 2. block plane crossing (fitter x drops through block_plane_x), interpolated
        previous = throw['previous_fitter']
        if throw['crossing'] is None and previous is not None and previous[0] > self.block_plane_x >= ball[0]:
            fraction = (previous[0] - self.block_plane_x) / (previous[0] - ball[0])
            crossing = previous + fraction * (ball - previous)
            gripper = np.array(flight_test.table_to_fitter(self.data.site_xpos[self.grasp_site]))
            t_command, goal_angles = self.motion.last_command()
            commanded = gripper_point(goal_angles)   # model frame; fitter y = model y, fitter z = model z
            throw['crossing'] = {'t': now, 'y': crossing[1], 'z': crossing[2],
                                 'gripper_y': gripper[1], 'gripper_z': gripper[2],
                                 'gripper_miss': math.hypot(gripper[1] - crossing[1], gripper[2] - crossing[2]),
                                 'commanded_y': commanded[1], 'commanded_z': commanded[2],
                                 'command_lead_s': now - t_command}
            throw['t_done'] = throw['t_done'] or now + PARK_AFTER_CROSSING_S
        throw['previous_fitter'] = ball

        # 3. done: report and park the ball out of view
        out_of_play = now - throw['t_launch'] > throw['flight_time_to_plane'] + 1.5
        if (throw['t_done'] is not None and now >= throw['t_done']) or out_of_play:
            throw['t_done'] = now
            print(throw_report(throw), flush=True)
            self._park_ball()
            self.active_throw = None

    def all_throws_done(self):
        """Return whether every throw has finished, plus a second for the arm to reset."""
        # the extra second lets flight_test send the arm back to its ready pose on camera
        return bool(self.throws) and self.active_throw is None and self.data.time > self.throws[0]['t_done'] + 1.0


def throw_report(throw):
    """Return a one-line summary of a finished throw."""
    crossing = throw['crossing']
    if crossing is None:
        return ('[sim] throw: BLOCKED before reaching the plane' if throw['blocked']
                else '[sim] throw: never reached the plane')
    return (f'[sim] throw: {"BLOCKED" if throw["blocked"] else "missed"} | crossed y {crossing["y"]:+.3f} '
            f'z {crossing["z"]:.3f} | gripper {100 * crossing["gripper_miss"]:.1f} cm away | arm last told '
            f'y {crossing["commanded_y"]:+.3f} z {crossing["commanded_z"]:.3f}, '
            f'{crossing["command_lead_s"]:.2f} s before')


def run_physics(settings, motion, frame_handles, shared_t0, sim_ready, all_done, stop, recording_path):
    """Build the world, start the clock and run physics until stopped (physics process entry point)."""
    shared_frames = {name: SharedFrame(image_size, lock, name=memory_name)
                     for name, (image_size, memory_name, lock) in frame_handles.items()}
    setup3d.CAMERAS_PATH = settings['cameras_path']
    world = SimWorld(settings, motion, shared_frames)

    # the clock starts only now, so building the scene and renderers doesn't count as lag
    shared_t0.value = time.monotonic()
    clock = SimClock(shared_t0.value, settings['time_scale'])
    sim_ready.set()

    def flag_when_done():
        while not stop.is_set() and not world.all_throws_done():
            time.sleep(0.05)
        all_done.set()

    threading.Thread(target=flag_when_done, daemon=True).start()
    world.run(clock, stop)

    capture_lags = np.array(world.capture_lags_s)   # rows: sim time, lag (s)
    lags_ms = 1000 * capture_lags[:, 1]
    with open(recording_path, 'wb') as f:
        pickle.dump({'states': np.array(world.recorded_states), 'throws': world.throws,
                     'capture_lag_ms': {'median': float(np.median(lags_ms)), 'p99': float(np.percentile(lags_ms, 99)),
                                        'max': float(lags_ms.max())},
                     'capture_lags': capture_lags}, f)


# starting it all from the main process

class SimHandle:
    """Starts the physics and Pi processes and hands simulated cameras to the laptop code."""

    def __init__(self, settings, recording_path):
        context = multiprocessing.get_context('spawn')

        # 1. arm starts at funrobo_hiwonder's home pose, like the real robot
        self.motion = SharedServoMotion(np.radians(HOME_ANGLES_DEG), context)

        # 2. shared camera frames, clock and flags
        self.shared_frames = {name: SharedFrame(setup3d.load_intrinsics(
            name)[2], context.Lock()) for name in CAMERA_NAMES}
        self.shared_t0 = context.Value('d', 0.0)
        self.sim_ready, self.pi_ready = context.Event(), context.Event()
        self.all_done, self.stop = context.Event(), context.Event()

        # 3. the room and the Pi
        frame_handles = {name: shared.handle() for name, shared in self.shared_frames.items()}
        self.physics = context.Process(target=run_physics, daemon=True, args=(
            settings, self.motion, frame_handles, self.shared_t0, self.sim_ready, self.all_done, self.stop,
            recording_path))
        self.pi = context.Process(target=run_pi, daemon=True, args=(
            self.motion, self.shared_t0, self.sim_ready, self.pi_ready, settings))
        self.physics.start()
        self.pi.start()
        self.sim_ready.wait()
        self.pi_ready.wait()
        self.clock = SimClock(self.shared_t0.value, settings['time_scale'])

    def camera(self, name, told_delay_s):
        """Return a simulated camera for flight_test."""
        return SimCamera(self.shared_frames[name].handle(), told_delay_s)

    def shut_down(self):
        """Stop both processes and free the shared frames."""
        self.stop.set()
        self.physics.join()
        self.pi.terminate()
        for shared in self.shared_frames.values():
            shared.memory.close()
            shared.memory.unlink()
