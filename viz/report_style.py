"""Shared look for the website figures: one color per meaning, white background, 1600x1000 at 60 fps."""
import os

import numpy as np
from manim import RIGHT, UP, Line, ManimColor, MathTex, Polygon, VGroup, config

# colors, dark enough to hold up on white
BACKGROUND = ManimColor("#FFFFFF")
INK = ManimColor("#2B2D33")            # camera bodies, outlines
MUTED = ManimColor("#8A8F98")          # secondary lines
FLOOR = ManimColor("#ECEFF3")          # the floor / table surface (flat 2D use)
FLOOR_3D = ManimColor("#C9D0DA")       # same floor in 3D scenes: 3D lighting brightens it to ~FLOOR
FLOOR_LINE = ManimColor("#D5D9DF")     # faint grid on the floor
DETECTION = ManimColor("#E07A1F")      # orange: where a camera measured the ball
FIT = ManimColor("#2F74C0")            # blue: the fit and what it predicts
RAY = ManimColor("#17A08E")            # teal: camera rays
ROBOT = ManimColor("#D4A20F")          # yellow: the robot, its plane
TRUTH = ManimColor("#9AA0A8")          # grey: what really happened
REJECTED = ManimColor("#D2453A")       # red: thrown out

config.background_color = BACKGROUND
# 16:10 at 2x the page's 800 px column, so it stays sharp on high-DPI screens
config.pixel_width = 1600
config.pixel_height = 1000
config.frame_rate = 60


def camera_body(lens, forward, right, size=0.35, color=INK, lens_color=MUTED):
    """Small pyramid for a camera: apex at the lens, opening along `forward`."""
    lens, forward, right = (np.asarray(v, dtype=float) for v in (lens, forward, right))
    forward /= np.linalg.norm(forward)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    base_center = lens + forward * size * 1.3
    corners = [base_center + size * (sx * right + sy * down) for sx, sy in
               ((-1, -0.7), (1, -0.7), (1, 0.7), (-1, 0.7))]
    sides = VGroup(*[Polygon(lens, corners[i], corners[(i + 1) % 4]) for i in range(4)])
    sides.set_fill(color, opacity=0.9).set_stroke(INK, width=1.5)
    lens_face = Polygon(*corners).set_fill(lens_color, opacity=0.9).set_stroke(INK, width=1.5)
    return VGroup(sides, lens_face)


def floor(x_range, y_range, step=0.5):
    """Light floor rectangle at z = 0 with a faint grid, in scene units."""
    (x0, x1), (y0, y1) = x_range, y_range
    surface = Polygon((x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0))
    surface.set_fill(FLOOR_3D, opacity=1).set_stroke(width=0)
    grid = VGroup(*[Line((x, y0, 0), (x, y1, 0)) for x in np.arange(x0, x1 + 1e-6, step)],
                  *[Line((x0, y, 0), (x1, y, 0)) for y in np.arange(y0, y1 + 1e-6, step)])
    grid.set_stroke(MUTED, width=1.2, opacity=0.35)
    # manim draws flat shapes after all 3D ones (covering balls on the floor): mark it 3D, far below
    group = VGroup(surface, grid)
    for part in group.family_members_with_points():
        part.shade_in_3d = True
        part.get_z_index_reference_point = lambda: np.array([0.0, 0.0, -1000.0])
    return group


class PlotFrame(VGroup):
    """Left and bottom axis lines with a symbol at each end, no ticks; c2p maps data to screen."""

    def __init__(self, x_range, y_range, width, height, x_symbol="t", y_symbol="z", center=(0, 0, 0)):
        super().__init__()
        self.x_range, self.y_range = x_range, y_range
        # not self.width / self.height: Mobject properties that resize it
        self.plot_width, self.plot_height = width, height
        self.origin = np.array(center, dtype=float) - np.array([width / 2, height / 2, 0])
        corner = self.c2p(x_range[0], y_range[0])
        spines = VGroup(Line(corner, self.c2p(x_range[1], y_range[0])),
                        Line(corner, self.c2p(x_range[0], y_range[1]))).set_stroke(MUTED, width=2.5)
        x_label = MathTex(x_symbol, font_size=40, color=MUTED).next_to(
            self.c2p(x_range[1], y_range[0]), RIGHT, buff=0.2)
        y_label = MathTex(y_symbol, font_size=40, color=MUTED).next_to(self.c2p(x_range[0], y_range[1]), UP, buff=0.2)
        self.add(spines, x_label, y_label)

    def c2p(self, x, y):
        """Map a data point (x, y) to a screen point."""
        fx = (x - self.x_range[0]) / (self.x_range[1] - self.x_range[0])
        fy = (y - self.y_range[0]) / (self.y_range[1] - self.y_range[0])
        return self.origin + np.array([fx * self.plot_width, fy * self.plot_height, 0])


def still_requested(scene, clock, live, default_t):
    """With FIGURE_STILL=1, draw one frame at FIGURE_STILL_T (used for posters and layout checks)."""
    if not os.environ.get("FIGURE_STILL"):
        return False
    clock.set_value(float(os.environ.get("FIGURE_STILL_T", default_t)))
    for m in live:
        m.update()
    scene.add(*live)
    return True
