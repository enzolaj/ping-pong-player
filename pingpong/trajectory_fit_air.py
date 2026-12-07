"""Fits mid-air thrown ball's path.

From two angles, one with gravity in view as constant acceleration and the other with no forces active.
Times measured from newest detection, so fitted start values = where
ball is right now and how fast it's going.
"""
import math
import numpy as np

GRAVITY = 9.81      # m/s^2


def position_at_constant_accel(start, velocity, accel, dt):
    """Where ball at `start`, moving at `velocity` with constant `accel`, ends up `dt` s later.

    `dt` can be negative (time in the past), that's how fit compares itself to older detections.
    """
    return start + velocity * dt + 0.5 * accel * dt * dt

def fit_axis(times, positions, use_accel):
    """Least squares fit of one axis to position_at_constant_accel.

    `times` relative to newest detection (all <= 0). With use_accel off, accel stuck at 0,
    so just straight constant-speed fit.
    Returns (position, velocity, accel, sum_sq_error), position/velocity at time 0.
    """
    # rows of [1, dt, dt^2/2] so solved coefficients come out as position, velocity, accel
    rows = []
    for dt in times:
        rows.append([1.0, dt, 0.5 * dt * dt] if use_accel else [1.0, dt])
    coeffs = np.linalg.lstsq(np.array(rows), np.array(positions), rcond=None)[0]
    position = coeffs[0]
    velocity = coeffs[1]
    accel = coeffs[2] if use_accel else 0.0

    sum_sq_error = 0.0
    for dt, measured in zip(times, positions):
        sum_sq_error += (measured - position_at_constant_accel(position, velocity, accel, dt)) ** 2
    return position, velocity, accel, sum_sq_error

def fit_axis_known_accel(times, positions, accel):
    """Least squares fit of one axis when acceleration is already known (gravity on height).

    Returns (position, velocity, sum_sq_error), position/velocity at time 0.
    """
    # Subtract the known acceleration curve so the remaining data is a straight line
    adjusted = [p - 0.5 * accel * dt * dt for dt, p in zip(times, positions)]
    position, velocity, _, sum_sq_error = fit_axis(times, adjusted, use_accel=False)
    return position, velocity, sum_sq_error


def predicted_xyz(flight_fit, t):
    """Where the flight fit says the ball is (or was) at absolute time t: (x, y, z).

    Returns None for any axis that doesn't have a fit yet.
    """
    x = (position_at_constant_accel(flight_fit['x0'], flight_fit['vx'], 0.0, t - flight_fit['x_t0'])
         if 'x0' in flight_fit else None)
    y = (position_at_constant_accel(flight_fit['y0'], flight_fit['vy'], 0.0, t - flight_fit['y_t0'])
         if 'y0' in flight_fit else None)
    z = (position_at_constant_accel(flight_fit['z0'], flight_fit['vz'], -GRAVITY, t - flight_fit['z_t0'])
         if 'z0' in flight_fit else None)
    return x, y, z


def predict_plane_crossing(flight_fit, x_line):
    """When and where the ball reaches x = x_line flying toward -x.

    Returns (t_cross, y_hit, z_hit), or (None, None, None) if not ready / flying away / past.
    """
    if flight_fit is None or not all(k in flight_fit for k in ('x0', 'y0', 'z0')):
        return None, None, None

    gap = flight_fit['x0'] - x_line
    vx = flight_fit['vx']
    if gap <= 0.0 or vx >= 0.0:
        return None, None, None

    dt = -gap / vx
    t_cross = flight_fit['x_t0'] + dt
    _, y_hit, z_hit = predicted_xyz(flight_fit, t_cross)
    return t_cross, y_hit, z_hit

GRAVITY = 9.81      # m/s^2


def fit_axis_known_accel(times, positions, accel):
    """Least squares fit of one axis when acceleration is already known (gravity on height).

    Returns (position, velocity, sum_sq_error), position/velocity at time 0.
    """
    # TODO: Remove the known acceleration term from the positions, then fit a straight line
    # using fit_axis.
    return


def predicted_xyz(flight_fit, t):
    """Where the flight fit says the ball is (or was) at absolute time t: (x, y, z).

    Each axis has its own t0 (newest sample on that axis), so evaluate each at t - its own t0.
    """
    # TODO: Evaluate each available axis at time t using its own t0 and known acceleration
    # (0 for x/y, -GRAVITY for z); return None for any axis not yet fit.
    return


def predict_plane_crossing(flight_fit, x_line):
    """When and where the ball reaches x = x_line flying toward -x.

    Returns (t_cross, y_hit, z_hit), or (None, None, None) if it's flying away / already past.
    """
    # TODO: Ensure all three axes are fit and the ball is moving toward x_line.
    # Solve for the crossing time linearly in x, then evaluate y and z at that time.
    return


class FlightFitter:
    """Sliding-window fit of a ball in flight from two unsynchronized cameras."""

    def __init__(self, window_s=0.5, max_points=100, min_points=5, accel_min_points=15,
                     max_gap=0.08, outlier_dist=0.03, max_outliers=3):
            self.window_s = window_s
            self.max_points = max_points
            self.min_points = min_points
            # stays constant-velocity until enough points, bc accel from few noisy points
            # mostly noise
            self.accel_min_points = accel_min_points
            self.max_gap = max_gap
            self.outlier_dist = outlier_dist
            self.max_outliers = max_outliers
            self.reset()
    
    def reset(self):
        # TODO: Clear per-axis sample buffers, last seen timestamp, and last fit.
        return 


    def add_overhead(self, t, x, y):
        """Overhead camera sample (already perspective-corrected): x and y at time t."""
        # TODO: Reset on long time gaps, insert (t, x) and (t, y) keeping chronological order,
        # trim samples outside window_s, and refit.
        return

    def add_side(self, t, x, z):
        """Side camera sample (already perspective-corrected): x and z at time t."""
        # TODO: Same flow as add_overhead, but updating the x and z sample buffers.
        return

    def height_at(self, t):
        """Fitted height at time t, for correcting an overhead sample; None if z not fit yet."""
        # TODO: Return the predicted z at time t if a z fit exists, otherwise None.
        return

    def sideways_at(self, t):
        """Fitted sideways position at time t, for correcting a side sample; None if y not fit yet."""
        # TODO: Return the predicted y at time t if a y fit exists, otherwise None.
        return

    def _bounced(self, t, z):
        """True if this sample looks like the ball hit the table: near table height and the
        z fit was going down. A bounce flips vertical speed, so the parabola has to restart.
        """
        # TODO: Save for later once the basic two-camera tracking loop works.
        return

    def fit(self):
        """Fits every axis that has enough points.

        Returns dict (axes not fit yet are missing): for each axis its t0, position and
        velocity at t0, n, residual; e.g. x_t0, x0, vx, x_n, x_residual. Or None if no axis
        has enough points.
        """
        # TODO: Fit each axis that has at least min_points relative to its own newest timestamp
        # using fit_axis_known_accel, and pack the results into a dict (or None if empty).
        return