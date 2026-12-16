"""A ball sliding along a camera's ray stays on the same pixel, off the ray it moves (website Figure 4).

./export.sh one_ray.py OneRay 0.5
"""
import numpy as np
from manim import (DEGREES, UL, Dot, Dot3D, Line, Rectangle, ThreeDScene, ValueTracker, VGroup,
                   always_redraw, linear)

from report_style import (BACKGROUND, DETECTION, FLOOR_LINE, INK, MUTED, RAY, TRUTH, camera_body,
                          floor, still_requested)

CAMERA = dict(lens=(-3.6, -0.6, 1.6), forward=(1, 0.18, 0.12), right=(-0.18, 1, 0))
NEAR, FAR = 2.4, 6.4             # ball's distance along the ray during the slide
LIFT = 1.1                       # how far it moves off the ray in the second half
IMAGE_SIZE = (3.0, 2.0)          # inset, scene units
FOCAL = 1.3                      # inset scale: image coordinate = FOCAL * (side / depth)


def camera_axes():
    """Return the camera's lens position and its forward, right and up directions."""
    forward = np.array(CAMERA['forward'], float)
    forward /= np.linalg.norm(forward)
    right = np.array(CAMERA['right'], float)
    right -= forward * right.dot(forward)
    right /= np.linalg.norm(right)
    up = np.cross(forward, right)
    return np.array(CAMERA['lens'], float), forward, right, up


def ball_position(clock):
    """Clock 0..1: out along the ray and back; 1..2: up off the ray and back. Ends where it starts."""
    lens, forward, _, up = camera_axes()
    if clock <= 1.0:
        distance = NEAR + (FAR - NEAR) * np.sin(np.pi * clock) ** 2
        return lens + distance * forward
    return lens + NEAR * forward + LIFT * np.sin(np.pi * (clock - 1.0)) ** 2 * up


def image_point(point):
    """Pinhole projection: (sideways, up) position in the camera image, divided by depth."""
    lens, forward, right, up = camera_axes()
    offset = np.asarray(point) - lens
    depth = offset.dot(forward)
    return FOCAL * np.array([offset.dot(right), offset.dot(up)]) / depth


class OneRay(ThreeDScene):
    """Manim scene for the one-ray figure."""

    def construct(self):
        """Animate the scene."""
        clock = ValueTracker(0.0)
        self.set_camera_orientation(phi=70 * DEGREES, theta=-62 * DEGREES, zoom=1.05,
                                    frame_center=(0.0, 0.3, 1.4))
        lens = np.array(CAMERA['lens'], float)
        self.add(floor((-4.5, 4.5), (-3.0, 3.0)),
                 Line(lens, lens * (1, 1, 0)).set_stroke(MUTED, width=2.5),
                 camera_body(size=0.45, **CAMERA))

        # the camera image, fixed to the screen (top right)
        image = Rectangle(width=IMAGE_SIZE[0], height=IMAGE_SIZE[1]).set_fill(BACKGROUND, 1)
        image.set_stroke(INK, width=3).to_corner(UL, buff=0.35)
        crosshair = VGroup(Line(image.get_left(), image.get_right()),
                           Line(image.get_top(), image.get_bottom())).set_stroke(FLOOR_LINE, width=1.5)
        self.add_fixed_in_frame_mobjects(image, crosshair)

        def image_dot():
            u, v = image_point(ball_position(clock.get_value()))
            return Dot(image.get_center() + np.array([u, v, 0]), radius=0.11, color=DETECTION)

        # live 3D parts
        # the ray the ball starts on stays faintly in place, so leaving it is visible
        _, forward, _, _ = camera_axes()
        self.add(Line(lens, lens + 8.0 * forward).set_stroke(RAY, width=3, opacity=0.25))

        def ray():
            ball = ball_position(clock.get_value())
            direction = (ball - lens) / np.linalg.norm(ball - lens)
            return Line(lens, lens + 8.0 * direction).set_stroke(RAY, width=4)

        def ball():
            return Dot3D(ball_position(clock.get_value()), radius=0.22, color=TRUTH, resolution=(12, 12))

        dot = always_redraw(image_dot)
        self.add_fixed_in_frame_mobjects(dot)
        live = [always_redraw(ray), always_redraw(ball)]
        if still_requested(self, clock, live + [dot], 0.5):
            return

        self.add(*live)
        self.wait(0.3)
        self.play(clock.animate.set_value(1.0), run_time=3.5, rate_func=linear)
        self.wait(0.4)
        self.play(clock.animate.set_value(2.0), run_time=3.0, rate_func=linear)
        self.wait(0.3)
