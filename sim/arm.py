"""Simulated arm, plus a fake HiwonderRobot the real Pi server can drive."""
import numpy as np

import sim  # sets up import paths
from funrobo_kinematics.core.fivedof import FiveDOF

DH_TO_URDF_SIGNS = np.array([1.0, 1.0, -1.0, 1.0, 1.0])  # joint 3 turns the other way in the urdf

# funrobo_hiwonder BaseRobot: joint_limits (arm joints only) and home_position, in degrees
HARDWARE_JOINT_LIMITS_DEG = np.array([[-120, 120], [-90, 90], [-120, 120], [-100, 100], [-90, 90]], dtype=float)
HOME_ANGLES_DEG = np.array([0.0, 0.0, 90.0, -30.0, 0.0])
URDF_JOINT_NAMES = ('joint1', 'joint2', 'joint3', 'joint4', 'joint5')

# layout of the shared servo state (float64s)
_T_START, _DURATION = 0, 1
_START_ANGLES = slice(2, 7)
_GOAL_ANGLES = slice(7, 12)
_SHARED_SIZE = 12


def urdf_angles_from_dh(dh_angles):
    """Convert the IK's DH joint angles to the URDF's joint angles."""
    return DH_TO_URDF_SIGNS * np.asarray(dh_angles, dtype=float)


def gripper_point(dh_angles):
    """Return the gripper position (model frame) for DH joint angles, from forward kinematics."""
    end_effector, _ = FiveDOF().calc_forward_kinematics(list(dh_angles))
    return np.array([end_effector.x, end_effector.y, end_effector.z])


class SharedServoMotion:
    """Servo motion shared between the Pi process and the physics process."""

    def __init__(self, start_angles, context):
        self.state = context.Array('d', _SHARED_SIZE)
        with self.state.get_lock():
            self.state[_START_ANGLES] = list(start_angles)
            self.state[_GOAL_ANGLES] = list(start_angles)

    def command(self, goal_angles, duration, now):
        """Start a timed move from the current angles to goal_angles."""
        with self.state.get_lock():
            current = self._angles_at(now)
            self.state[_START_ANGLES] = list(current)
            self.state[_GOAL_ANGLES] = list(goal_angles)
            self.state[_T_START] = now
            self.state[_DURATION] = duration

    def angles_and_speeds(self, now):
        """Return the joint angles and speeds at sim time now."""
        with self.state.get_lock():
            angles = self._angles_at(now)
            start, goal = np.array(self.state[_START_ANGLES]), np.array(self.state[_GOAL_ANGLES])
            t_start, duration = self.state[_T_START], self.state[_DURATION]
        moving = duration > 0 and t_start <= now < t_start + duration
        speeds = (goal - start) / duration if moving else np.zeros(5)
        return angles, speeds

    def last_command(self):
        """Return the start time and goal angles of the latest move."""
        with self.state.get_lock():
            return self.state[_T_START], np.array(self.state[_GOAL_ANGLES])

    def _angles_at(self, now):
        """Interpolate the angles linearly between the move's start and goal."""
        start, goal = np.array(self.state[_START_ANGLES]), np.array(self.state[_GOAL_ANGLES])
        duration = self.state[_DURATION]
        if duration <= 0:
            return goal
        fraction = min(max((now - self.state[_T_START]) / duration, 0.0), 1.0)
        return start + fraction * (goal - start)


class FakeHiwonderRobot:
    """Stand-in for funrobo_hiwonder's HiwonderRobot that moves the simulated servos."""

    motion = None
    sim_clock = None
    on_created = None

    def __init__(self):
        self.read_error = None
        self.joint_limits = HARDWARE_JOINT_LIMITS_DEG.tolist()
        if FakeHiwonderRobot.on_created is not None:
            FakeHiwonderRobot.on_created()

    def get_joint_values(self):
        """Return the current joint angles in degrees, gripper last."""
        angles, _ = self.motion.angles_and_speeds(self.sim_clock())
        return list(np.degrees(angles)) + [0.0]

    def set_joint_values(self, joint_values, duration, radians=True):
        """Move the joints to new angles over duration, clamped to the servo limits."""
        angles_deg = np.asarray(joint_values[:5], dtype=float)
        if radians:
            angles_deg = np.degrees(angles_deg)
        clamped_deg = np.clip(angles_deg, HARDWARE_JOINT_LIMITS_DEG[:, 0], HARDWARE_JOINT_LIMITS_DEG[:, 1])
        if np.any(np.abs(clamped_deg - angles_deg) > 0.5):
            print(f'servo limits clamped IK angles {np.round(angles_deg).astype(int).tolist()} '
                  f'-> {np.round(clamped_deg).astype(int).tolist()} deg')
        self.motion.command(np.radians(clamped_deg), duration, self.sim_clock())

    def shutdown_robot(self):
        """Do nothing; the real robot powers down here."""
        pass
