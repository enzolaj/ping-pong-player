"""Ball physics (gravity + quadratic air drag) for planning simulated throws."""
import math

import numpy as np

import sim  # sets up import paths
from flight_test import fitter_to_table
from sim.scene import BALL_MASS, BALL_RADIUS

GRAVITY = np.array([0.0, 0.0, -9.81])
AIR_DENSITY = 1.2      # kg/m^3
DRAG_COEFFICIENT = 0.5  # smooth sphere at these speeds
DRAG_PER_MASS = 0.5 * AIR_DENSITY * DRAG_COEFFICIENT * math.pi * BALL_RADIUS ** 2 / BALL_MASS


def drag_force(velocity):
    """Return the air drag force on the ball at a velocity."""
    return -BALL_MASS * DRAG_PER_MASS * np.linalg.norm(velocity) * np.asarray(velocity)


def position_after(start, velocity, duration, step=0.0005):
    """Integrate the ball forward and return its position after duration seconds."""
    position = np.array(start, dtype=float)
    velocity = np.array(velocity, dtype=float)
    for _ in range(int(round(duration / step))):
        velocity += (GRAVITY + drag_force(velocity) / BALL_MASS) * step
        position += velocity * step
    return position


def launch_velocity(start, target, flight_time):
    """Return the launch velocity that reaches target after flight_time, drag included."""
    start, target = np.asarray(start, float), np.asarray(target, float)
    # start from the no-drag answer, then nudge by the miss until drag is accounted for
    velocity = (target - start) / flight_time - 0.5 * GRAVITY * flight_time
    for _ in range(8):
        miss = target - position_after(start, velocity, flight_time)
        velocity += miss / flight_time
    return velocity


def planned_throw(start_fitter, cross_y, cross_z, flight_time, block_plane_x):
    """Plan a throw from start that crosses the block plane at (cross_y, cross_z)."""
    aim_fitter = (block_plane_x, cross_y, cross_z)
    start_table = np.array(fitter_to_table(start_fitter))
    velocity_table = launch_velocity(start_table, np.array(fitter_to_table(aim_fitter)), flight_time)
    return {'aim_fitter': aim_fitter, 'start_table': start_table, 'velocity_table': velocity_table,
            'flight_time_to_plane': flight_time}
