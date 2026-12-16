"""Fits midair ball's path on table.

Constant accel on each axis (friction slows it pretty steadily), fit to last fraction of a
second of detections. Times measured from newest detection, so fitted start values = where
ball is right now and how fast it's going.
"""

import math

import numpy as np

GRAVITY = 9.81  # m/s^2
AXES = ('x', 'y', 'z')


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

    Subtracting the known 0.5*accel*dt^2 from each position leaves a straight line, so it's
    fit_axis with use_accel off. Fixing gravity instead of fitting it means 2 unknowns instead
    of 3, so a usable fit after fewer points.
    Returns (position, velocity, sum_sq_error), position/velocity at time 0.
    """
    without_gravity = [position - 0.5 * accel * dt * dt for dt, position in zip(times, positions)]
    position, velocity, _, sum_sq_error = fit_axis(times, without_gravity, use_accel=False)
    return position, velocity, sum_sq_error


def axis_value_at(flight_fit, axis, t):
    """One axis of the flight fit at absolute time t, or None if that axis isn't fit yet.

    Each axis has its own t0 (its newest sample), so it's evaluated at t - its own t0.
    """
    if flight_fit is None or f'{axis}0' not in flight_fit:
        return None
    dt = t - flight_fit[f'{axis}_t0']
    default_accel = -GRAVITY if axis == 'z' else 0.0
    accel = flight_fit.get(f'a{axis}', default_accel)
    return position_at_constant_accel(flight_fit[f'{axis}0'], flight_fit[f'v{axis}'], accel, dt)


def predicted_xyz(flight_fit, t):
    """Where the flight fit says the ball is (or was) at absolute time t: (x, y, z).

    Axes that aren't fit yet come back as None.
    """
    return tuple(axis_value_at(flight_fit, axis, t) for axis in AXES)


def predict_plane_crossing(flight_fit, x_line):
    """When and where the ball reaches x = x_line flying toward -x.

    Solves (ax / 2) dt^2 + vx dt + (x0 - x_line) = 0 for dt > 0, then evaluates y and z at
    that time (None for an axis that isn't fit yet).
    Returns (t_cross, y_hit, z_hit), or (None, None, None) if x isn't fit, or the ball is
    flying away / already past / slows to a stop before the plane.
    """
    if flight_fit is None or 'x0' not in flight_fit:
        return None, None, None
    gap = flight_fit['x0'] - x_line
    velocity = flight_fit['vx']
    accel = flight_fit.get('ax', 0.0)
    if gap <= 0.0 or velocity >= 0.0:
        return None, None, None

    if abs(accel) < 0.0001:
        dt = -gap / velocity
    else:
        discriminant = velocity * velocity - 2.0 * accel * gap
        if discriminant < 0.0:
            return None, None, None
        future_roots = [
            root for root in (
                (-velocity - math.sqrt(discriminant)) / accel,
                (-velocity + math.sqrt(discriminant)) / accel,
            )
            if root > 0.0
        ]
        if not future_roots:
            return None, None, None
        dt = min(future_roots)

    # ignore roots on the unphysical return half of the parabola
    if velocity + accel * dt > 0.0:
        return None, None, None

    t_cross = flight_fit['x_t0'] + dt
    _, y_hit, z_hit = predicted_xyz(flight_fit, t_cross)
    return t_cross, y_hit, z_hit


class FlightFitter:
    """Sliding-window fit of a ball in flight from two unsynchronized cameras.

    Live loop, per frame:
        overhead frame at t:  height = fitter.height_at(t)  -> two_view.overhead_position
                              -> fitter.add_overhead(t, y)
        side frame at t:      sideways = fitter.sideways_at(t) -> two_view.side_position
                              -> fitter.add_side(t, x, z)
    Until an axis has enough points, height_at / sideways_at return None and the caller
    falls back (e.g. triangulation with the other camera).

    window_s          only samples from the last window_s seconds get fit
    min_points        samples an axis needs before it's fit
    accel_min_points  samples x needs before fitting horizontal drag deceleration (ax)
    max_gap           s between two samples from the same camera that counts as a new throw.
                      Per camera, because one camera can run behind the other
    outlier_dist      m from prediction before a sample looks sus
    max_outliers      sus samples in a row before reset
    table_z           table surface height in model/fitter frame (m)
    ball_radius       ping-pong ball radius (m)
    bounce_margin     extra height tolerance above table_z + ball_radius to trigger a bounce reset
    """

    def __init__(self, window_s=0.5, min_points=4, accel_min_points=8,
                 max_gap=0.08, outlier_dist=0.04, max_outliers=3,
                 table_z=0.020, ball_radius=0.020, bounce_margin=0.020):
        self.window_s = window_s
        self.min_points = min_points
        self.accel_min_points = accel_min_points
        self.max_gap = max_gap
        self.outlier_dist = outlier_dist
        self.max_outliers = max_outliers
        self.table_z = table_z
        self.ball_radius = ball_radius
        self.bounce_margin = bounce_margin
        self.reset()

    def reset(self):
        """Forget the current throw: empty all three axes' sample lists, clear last fit."""
        # per axis: list of (t, value), oldest first
        self.samples = {axis: [] for axis in AXES}
        self.last_sample_t = None              # newest sample from either camera (for the window)
        self.last_sample_t_by_camera = {}      # newest sample per camera (for the gap check)
        self.outliers_in_a_row = 0
        self.last_fit = None

    def reset_for_bounce(self):
        """Flush pre-bounce x and z samples while keeping y so the side camera doesn't lose
        its sideways reference while rebuilding the post-bounce arc."""
        self.samples['x'] = []
        self.samples['z'] = []
        self.outliers_in_a_row = 0
        self.last_fit = self.fit()

    def add_overhead(self, t, y):
        """Overhead camera sample (already perspective-corrected): sideways y at time t.

        Only y: x comes from the side camera.
        Returns 'ok', 'outlier', or 'reset' (new throw / lost track).
        """
        return self._add_sample('top', t, {'y': y})

    def add_side(self, t, x, z):
        """Side camera sample (already perspective-corrected): x and z at time t.

        Returns 'ok', 'outlier', 'bounce', or 'reset'.
        """
        return self._add_sample('side', t, {'x': x, 'z': z})

    def height_at(self, t):
        """Fitted height at time t, for correcting an overhead sample; None if z not fit yet.

        Evaluating the curve at the overhead frame's own time (instead of using the latest
        side sample) is what makes the cameras not being in sync not matter.
        """
        return axis_value_at(self.last_fit, 'z', t)

    def sideways_at(self, t):
        """Fitted sideways position at time t, for correcting a side sample; None if y not fit yet."""
        return axis_value_at(self.last_fit, 'y', t)

    def _bounce_detected(self, t, z):
        """True if the ball was falling and either reached table height (+ radius + margin) or
        came back up: a sample more than outlier_dist above where the falling fit puts it.

        The camera rarely catches the ball at the floor itself: falling at ~3.6 m/s it moves
        ~6 cm between 60 fps frames, and run 22:33's lowest logged heights at four bounces were
        0.12-0.145 m. Heights reversing catches the bounce on the first frame after it, instead
        of after max_outliers frames plus a full reset (~150 ms).
        """
        if self.last_fit is None or 'vz' not in self.last_fit:
            return False
        vz_now = self.last_fit['vz'] - GRAVITY * (t - self.last_fit['z_t0'])
        hit_table = z <= self.table_z + self.ball_radius + self.bounce_margin
        came_back_up = z - axis_value_at(self.last_fit, 'z', t) > self.outlier_dist
        return vz_now < 0.0 and (hit_table or came_back_up)

    def _add_sample(self, camera, t, values):
        """Shared by add_overhead / add_side. values = {axis: value} for the axes this camera sees."""
        status = 'ok'

        # 1. long gap since this camera's last sample = new throw (or lost track), old points mislead
        previous_t = self.last_sample_t_by_camera.get(camera)
        if previous_t is not None and t - previous_t > self.max_gap:
            self.reset()
            status = 'reset'

        # 2. ball just hit the table while falling: flush pre-bounce x/z immediately instead of
        #    waiting for max_outliers bad frames
        elif 'z' in values and self._bounce_detected(t, values['z']):
            self.reset_for_bounce()
            status = 'bounce'

        # 3. skip a few stray detections, but if they keep coming the ball really changed
        #    course (hit something) and the old fit is wrong
        elif self._far_from_prediction(t, values):
            self.outliers_in_a_row += 1
            if self.outliers_in_a_row <= self.max_outliers:
                return 'outlier'
            self.reset()
            status = 'reset'

        # 4. keep the sample, drop old ones, refit
        self.outliers_in_a_row = 0
        self.last_sample_t = t if self.last_sample_t is None else max(self.last_sample_t, t)
        self.last_sample_t_by_camera[camera] = max(t, self.last_sample_t_by_camera.get(camera, t))
        for axis, value in values.items():
            self.samples[axis].append((t, value))
            self.samples[axis].sort()   # the two cameras' frames can arrive slightly out of order
        for axis in AXES:
            self.samples[axis] = [(ts, v) for ts, v in self.samples[axis] if self.last_sample_t - ts <= self.window_s]
        self.last_fit = self.fit()
        return status

    def _far_from_prediction(self, t, values):
        """True if this sample is more than outlier_dist from where the fit says it should be,
        counting only the axes that are fit."""
        squared_distance = 0.0
        for axis, value in values.items():
            predicted = axis_value_at(self.last_fit, axis, t)
            if predicted is not None:
                squared_distance += (value - predicted) ** 2
        return math.sqrt(squared_distance) > self.outlier_dist

    def fit(self):
        """Fits every axis that has enough points.

        Returns dict (axes not fit yet are missing): for each axis its t0 (newest sample),
        position, velocity and accel at t0, n, residual (rms m); e.g. x_t0, x0, vx, ax, x_n,
        x_residual. Or None if no axis has enough points.
        """
        result = {}
        for axis in AXES:
            samples = self.samples[axis]
            n = len(samples)
            if n < self.min_points:
                continue
            # times measured back from the newest sample so position/velocity come out "now"
            t0 = samples[-1][0]
            times_from_newest = [ts - t0 for ts, _ in samples]
            positions = [value for _, value in samples]
            if axis == 'z':
                accel = -GRAVITY
                position, velocity, sum_sq_error = fit_axis_known_accel(times_from_newest, positions, accel)
            elif axis == 'x' and n >= self.accel_min_points:
                position, velocity, accel, sum_sq_error = fit_axis(times_from_newest, positions, use_accel=True)
                # drag can only oppose motion toward -x (ax >= 0); if noise gives ax < 0, refit linear
                if velocity < 0.0 and accel < 0.0:
                    position, velocity, accel, sum_sq_error = fit_axis(times_from_newest, positions, use_accel=False)
            else:
                position, velocity, accel, sum_sq_error = fit_axis(times_from_newest, positions, use_accel=False)
            result.update({f'{axis}_t0': t0, f'{axis}0': position, f'v{axis}': velocity,
                           f'a{axis}': accel, f'{axis}_n': n,
                           f'{axis}_residual': math.sqrt(sum_sq_error / n)})
        return result or None
