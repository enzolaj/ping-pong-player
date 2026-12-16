"""The floor homography misplaces a lifted ball (website Figure 6).

It puts the ball where its camera ray meets the floor, so the error (red) is d h / (H - h) and grows with
height and with distance from under the camera.
./export.sh homography_error.py HomographyError 2.0
"""
import numpy as np
from manim import (DEGREES, Dot3D, Line, ThreeDScene, ValueTracker, VGroup, always_redraw, linear)

from report_style import (DETECTION, MUTED, RAY, REJECTED, TRUTH, camera_body, floor,
                          still_requested)

CAMERA_HEIGHT = 5.0
CAMERA = dict(lens=(0.0, 0.0, CAMERA_HEIGHT), forward=(0, 0, -1), right=(1, 0, 0))
BALL_RADIUS = 0.2
NEAR_SPOT = np.array([0.9, -0.5])      # floor (x, y) of the first lift
FAR_SPOT = np.array([3.0, -1.6])       # second lift, further from the spot under the camera
LIFT = 2.6                             # top of each lift (ball center height)


def ball_position(clock):
    """Clock 0-1 lift near, 1-1.5 roll out, 1.5-2.5 lift far, 2.5-3 roll back (ends where it starts)."""
    def eased(u):
        return 0.5 - 0.5 * np.cos(np.pi * u)

    if clock <= 1.0:
        xy, h = NEAR_SPOT, LIFT * np.sin(np.pi * clock) ** 2
    elif clock <= 1.5:
        xy, h = NEAR_SPOT + eased((clock - 1.0) / 0.5) * (FAR_SPOT - NEAR_SPOT), 0.0
    elif clock <= 2.5:
        xy, h = FAR_SPOT, LIFT * np.sin(np.pi * (clock - 1.5)) ** 2
    else:
        xy, h = FAR_SPOT + eased((clock - 2.5) / 0.5) * (NEAR_SPOT - FAR_SPOT), 0.0
    return np.array([xy[0], xy[1], BALL_RADIUS + h])


def floor_hit(ball):
    """Return where the camera ray through the ball's center reaches the homography's floor plane.

    The homography was calibrated on ball centers when rolling, so that plane is z = BALL_RADIUS.
    """
    lens = np.array(CAMERA['lens'], float)
    s = (lens[2] - BALL_RADIUS) / (lens[2] - ball[2])
    return lens + s * (ball - lens)


class HomographyError(ThreeDScene):
    """Manim scene for the homography error figure."""

    def construct(self):
        """Animate the scene."""
        clock = ValueTracker(0.0)
        self.set_camera_orientation(phi=66 * DEGREES, theta=-112 * DEGREES, zoom=0.85,
                                    frame_center=(1.5, -1.0, 2.3))
        lens = np.array(CAMERA['lens'], float)
        self.add(floor((-2.0, 7.5), (-5.0, 2.0)),
                 Line(lens, lens + (0, 0, 1.2)).set_stroke(MUTED, width=2.5),
                 camera_body(size=0.45, **CAMERA))

        def ray():
            ball = ball_position(clock.get_value())
            return Line(lens, floor_hit(ball)).set_stroke(RAY, width=4)

        def truth_drop():
            """Thin line straight down from the ball and the point it's really over."""
            ball = ball_position(clock.get_value())
            under = np.array([ball[0], ball[1], BALL_RADIUS])
            return Line(ball, under).set_stroke(TRUTH, width=2.5)

        def error():
            ball = ball_position(clock.get_value())
            under = np.array([ball[0], ball[1], BALL_RADIUS])
            hit = floor_hit(ball)
            group = [Line(under, hit).set_stroke(REJECTED, width=7),
                     Dot3D(under, radius=0.13, color=TRUTH, resolution=(8, 8)),
                     Dot3D(hit, radius=0.13, color=DETECTION, resolution=(8, 8))]
            return VGroup(*group)

        def ball():
            return Dot3D(ball_position(clock.get_value()), radius=BALL_RADIUS, color=TRUTH,
                         resolution=(12, 12))

        live = [always_redraw(f) for f in (truth_drop, error, ray, ball)]
        if still_requested(self, clock, live, 2.0):
            return

        self.add(*live)
        self.wait(0.3)
        self.play(clock.animate.set_value(3.0), run_time=10.0, rate_func=linear)
        self.wait(0.2)
