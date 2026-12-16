"""Each camera's ray gets cut by the plane the current fit predicts (website Figure 7).

The cameras aren't in sync, so each frame's ray is cut where the fit says the coordinate that camera
can't see should be (height for the top one, sideways for the side one). From above the fit looks like
a straight line, from the side a parabola.
./export.sh fill_in.py FillIn 0.405
"""
import numpy as np
from manim import (DEGREES, Dot3D, FadeIn, FadeOut, Line, Polygon, ThreeDScene, ValueTracker,
                   VGroup, always_redraw, interpolate_color, linear, smooth)

from report_style import (DETECTION, FIT, INK, MUTED, RAY, TRUTH, camera_body, floor, still_requested)

# the staged throw (manim units; clock runs 0..1 over the whole flight)
GRAVITY = 17.8                     # picked so the arc peaks mid-frame


def true_position(t):
    """Where the ball really is at clock t: across and clearly sideways, gravity on z."""
    return np.array([-3.2 + 6.4 * t, -1.1 + 2.4 * t, 0.8 + 8.0 * t - 0.5 * GRAVITY * t * t])


# cameras: lens position, viewing direction, image "right" direction
TOP_CAMERA = dict(lens=(0.0, 0.4, 5.0), forward=(0, 0, -1), right=(1, 0, 0))
SIDE_CAMERA = dict(lens=(0.4, -4.2, 1.8), forward=(0, 1, 0), right=(1, 0, 0))

# points the fit already has at the start, a little off so the first predictions are imperfect
SEED_TIMES = (0.03, 0.12, 0.21)
SEED_ERRORS = ((0, 0.10, -0.08), (0, -0.06, 0.07), (0, 0.08, 0.05))
# frame times: each camera at its own irregular moments, never together
CAMERA_FRAMES = (('top', 0.30), ('side', 0.37), ('top', 0.50), ('side', 0.58),
                 ('top', 0.70), ('side', 0.79), ('top', 0.88))
CLOCK_START, CLOCK_END = 0.22, 0.95

# one frame's steps, in clock units after the frame time
RAY_GROW = 0.015          # ray shoots out of the lens
PLANE_AT = 0.012          # the fit's plane appears
POINT_AT = 0.030          # the cut point appears; the fit takes it in
FIT_BLEND = 0.020         # the curve eases to the new fit over this long
FADE_AT = 0.050           # ray and plane start fading
FADE_LEN = 0.025
FLASH_LEN = 0.060         # camera body stays lit this long

RAY_OVERSHOOT = 1.7       # rays drawn this many times the lens-ball distance: they go on past it
PLANE_X = (-3.6, 3.6)     # both planes span the whole flight
PLANE_Y = (-1.8, 1.9)     # the height plane's sideways extent
PLANE_Z = (0.0, 3.0)      # the sideways plane's height extent
PLAY_S = 10.0             # video seconds for CLOCK_START -> CLOCK_END
RESET_S = 0.6             # fade back to the starting state


# the algorithm
def fit_coefficients(points):
    """Line fit in x and y, known gravity in z (the same fit as fit_axis_known_accel).

    Returns per-axis (c0, c1, c2) of c0 + c1 t + c2 t^2, so the drawing can blend one fit into the next.
    """
    times = np.array([t for t, _ in points])
    positions = np.array([p for _, p in points])
    coefficients = []
    for axis in range(3):
        c2 = -0.5 * GRAVITY if axis == 2 else 0.0
        c1, c0 = np.polyfit(times, positions[:, axis] - c2 * times ** 2, 1)
        coefficients.append((c0, c1, c2))
    return np.array(coefficients)


def evaluate(coefficients, t):
    """Evaluate quadratic fits (one row of coefficients per axis) at time t."""
    return coefficients[:, 0] + coefficients[:, 1] * t + coefficients[:, 2] * t * t


def cut_ray(lens, through, axis, value):
    """Point where the ray from lens through `through` reaches coordinate[axis] = value."""
    lens, through = np.asarray(lens, float), np.asarray(through, float)
    direction = through - lens
    s = (value - lens[axis]) / direction[axis]
    return lens + s * direction


def simulate():
    """Run the loop once: returns the seed points, the frames, and the fit after each step."""
    points = [(t, true_position(t) + np.array(e)) for t, e in zip(SEED_TIMES, SEED_ERRORS)]
    fits = [fit_coefficients(points)]
    frames = []
    for camera_name, t in CAMERA_FRAMES:
        camera = TOP_CAMERA if camera_name == 'top' else SIDE_CAMERA
        ball = true_position(t)
        predicted = evaluate(fits[-1], t)
        axis = 2 if camera_name == 'top' else 1         # what this camera can't see
        point = cut_ray(camera['lens'], ball, axis, predicted[axis])
        points.append((t, point))
        fits.append(fit_coefficients(points))
        frames.append(dict(camera=camera_name, t=t, lens=np.array(camera['lens'], float), ball=ball,
                           axis=axis, predicted=predicted, point=point))
    return points[:len(SEED_TIMES)], frames, fits


# drawing
def ramp(x, length):
    """Return x / length clamped to 0..1, for fading things in."""
    return float(np.clip(x / length, 0.0, 1.0))


def fit_plane(axis, value, coefficients):
    """Return the plane coordinate[axis] = value with the fit drawn on it.

    Seen from above (axis 2) the fit is the straight line y(x); seen from the side (axis 1) it's the
    parabola z(x).
    """
    (x0, x1), (y0, y1), (z0, z1) = PLANE_X, PLANE_Y, PLANE_Z
    if axis == 2:
        corners = [(x0, y0, value), (x1, y0, value), (x1, y1, value), (x0, y1, value)]
    else:
        corners = [(x0, value, z0), (x1, value, z0), (x1, value, z1), (x0, value, z1)]
    curve = []
    for t in np.linspace(0.0, 1.0, 60):
        point = evaluate(coefficients, t)
        point[axis] = value
        if x0 <= point[0] <= x1 and point[2] >= z0:
            curve.append(point)
    return Polygon(*corners), Line().set_points_as_corners(curve)


class FillIn(ThreeDScene):
    """Manim scene for the fill-in figure."""

    def construct(self):
        """Animate the scene."""
        seeds, frames, fits = simulate()
        clock = ValueTracker(CLOCK_START)
        self.set_camera_orientation(phi=76 * DEGREES, theta=-50 * DEGREES, zoom=1.05,
                                    frame_center=(0.3, -0.5, 2.6))

        # static: floor
        self.add(floor((-4.0, 4.0), (-4.6, 2.0)))

        # thin stands from each camera down to the floor, so their 3D positions read
        # (the top camera hangs from above: a stand down to the floor would cut through the arc)
        top_lens, side_lens = np.array(TOP_CAMERA['lens']), np.array(SIDE_CAMERA['lens'])
        stands = VGroup(Line(top_lens, top_lens + (0, 0, 1.2)), Line(side_lens, side_lens * (1, 1, 0)))
        stands.set_stroke(MUTED, width=2.5)
        self.add(stands)

        # helpers on the clock
        def fit_now(now):
            """Return the fit as drawn: it blends to the new fit just after each point is taken in."""
            coefficients = fits[0]
            for i, f in enumerate(frames):
                blend = ramp(now - f['t'] - POINT_AT, FIT_BLEND)
                if blend > 0:
                    coefficients = coefficients + smooth(blend) * (fits[i + 1] - coefficients)
            return coefficients

        def cameras():
            now = clock.get_value()
            group = VGroup()
            for name, camera in (('top', TOP_CAMERA), ('side', SIDE_CAMERA)):
                lit = 0.0
                for f in frames:
                    if f['camera'] == name and 0 <= now - f['t'] <= FLASH_LEN:
                        age = now - f['t']
                        lit = max(lit, min(1.0, age / 0.006, (FLASH_LEN - age) / 0.02))
                group.add(camera_body(color=interpolate_color(INK, RAY, lit), size=0.45,
                                      lens_color=interpolate_color(MUTED, RAY, lit), **camera))
            return group

        def ball():
            return Dot3D(true_position(clock.get_value()), radius=0.2, color=TRUTH, resolution=(12, 12))

        def rays_and_planes():
            now = clock.get_value()
            group = VGroup()
            for f in frames:
                age = now - f['t']
                if age < 0 or age > FADE_AT + FADE_LEN:
                    continue
                fade = 1.0 - ramp(age - FADE_AT, FADE_LEN)
                # ray grows out of the lens, through the ball and beyond
                full_end = f['lens'] + RAY_OVERSHOOT * (f['ball'] - f['lens'])
                end = f['lens'] + smooth(ramp(age, RAY_GROW)) * (full_end - f['lens'])
                group.add(Line(f['lens'], end).set_stroke(RAY, width=4, opacity=fade))
                # the fit's plane for the missing coordinate, with the fit as that camera sees it
                show = ramp(age - PLANE_AT, 0.008) * fade
                if show > 0:
                    plane, curve = fit_plane(f['axis'], f['predicted'][f['axis']], fit_now(now))
                    group.add(plane.set_fill(FIT, opacity=0.10 * show).set_stroke(FIT, width=2, opacity=0.6 * show),
                              curve.set_stroke(FIT, width=5, opacity=show))
            return group

        def measured_points():
            now = clock.get_value()
            group = VGroup(*[Dot3D(p, radius=0.09, color=DETECTION, resolution=(8, 8)) for _, p in seeds])
            for f in frames:
                appear = ramp(now - f['t'] - POINT_AT, 0.006)
                if appear > 0:
                    group.add(Dot3D(f['point'], radius=0.09 * (0.4 + 0.6 * appear), color=DETECTION,
                                    resolution=(8, 8)))
            return group

        def fit_curve():
            now = clock.get_value()
            coefficients = fit_now(now)
            group = VGroup()
            for t_from, t_to, opacity in ((SEED_TIMES[0], now, 1.0), (now, now + 0.12, 0.3)):
                pts = [evaluate(coefficients, t) for t in np.linspace(t_from, t_to, 40)]
                group.add(Line().set_points_as_corners(pts).set_stroke(FIT, width=4, opacity=opacity))
            group.add(Dot3D(evaluate(coefficients, now), radius=0.08, color=FIT, resolution=(8, 8)))
            return group

        live = [always_redraw(f) for f in (cameras, fit_curve, rays_and_planes, measured_points, ball)]

        if still_requested(self, clock, live, 0.45):
            return

        # the loop: starts and ends on the same state (seeds + first fit, ball at CLOCK_START)
        self.add(*live)
        self.wait(0.4)
        self.play(clock.animate.set_value(CLOCK_END), run_time=PLAY_S, rate_func=linear)
        self.wait(0.4)
        # fade everything out, jump the clock back, fade the starting state in
        self.play(*[FadeOut(m) for m in live[1:]], run_time=RESET_S / 2)
        clock.set_value(CLOCK_START)
        for m in live:
            m.update()
        self.play(*[FadeIn(m) for m in live[1:]], run_time=RESET_S / 2)
