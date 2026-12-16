"""With g known, adding (g/2) dt^2 to each height leaves a line to fit (website Figure 8).

./export.sh known_gravity.py KnownGravity 1.0
"""
import os
import sys

import numpy as np
from manim import (Create, Dot, FadeOut, Scene, ValueTracker, VGroup, VMobject,
                   always_redraw, smooth)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pingpong.trajectory_fit_air import GRAVITY, fit_axis_known_accel
from report_style import DETECTION, FIT, PlotFrame, still_requested

# a throw's height samples (m, s): rising then falling, with a little measurement noise
SAMPLE_TIMES = np.linspace(0.0, 0.26, 9)
TRUE_Z = 0.08 + 1.9 * SAMPLE_TIMES - 0.5 * GRAVITY * SAMPLE_TIMES ** 2
NOISE = np.array([0.006, -0.008, 0.004, 0.009, -0.006, 0.002, -0.009, 0.007, -0.003])
MEASURED_Z = TRUE_Z + NOISE
PREDICT_TO = 0.40                   # draw the fitted arc this far ahead (s)


class KnownGravity(Scene):
    """Manim scene for the known-gravity figure."""

    def construct(self):
        """Animate the scene."""
        newest = SAMPLE_TIMES[-1]
        dts = SAMPLE_TIMES - newest
        position, velocity, _ = fit_axis_known_accel(list(dts), list(MEASURED_Z), -GRAVITY)
        lift = 0.5 * GRAVITY * dts ** 2          # how far each sample moves up to straighten

        plot = PlotFrame(x_range=(-0.02, 0.42), y_range=(0.0, 0.46), width=9.5, height=5.6,
                         x_symbol="t", y_symbol="z", center=(0.0, -0.2, 0))
        self.add(plot)

        # straighten: 0 = real heights, 1 = gravity term added back (points on a line)
        straighten = ValueTracker(0.0)
        reach = ValueTracker(newest)             # how far ahead the fitted arc is drawn

        def samples():
            k = straighten.get_value()
            # faint ghosts where they really are, so the (g/2) dt^2 shift is visible (bigger for older)
            ghosts = [Dot(plot.c2p(t, z), radius=0.085, color=DETECTION, fill_opacity=0.25 * k)
                      for t, z in zip(SAMPLE_TIMES, MEASURED_Z)]
            moved = [Dot(plot.c2p(t, z + k * l), radius=0.085, color=DETECTION)
                     for t, z, l in zip(SAMPLE_TIMES, MEASURED_Z, lift)]
            return VGroup(*ghosts, *moved)

        def fit_curve(t_from, t_to, opacity):
            """Return the fit at the current straightening: a line at 1, the arc at 0."""
            k = straighten.get_value()
            times = np.linspace(t_from, t_to, 60)
            dt = times - newest
            z = position + velocity * dt - (1.0 - k) * 0.5 * GRAVITY * dt ** 2
            curve = VMobject().set_points_smoothly([plot.c2p(t, v) for t, v in zip(times, z)])
            return curve.set_stroke(FIT, width=5, opacity=opacity)

        points = always_redraw(samples)
        fit_now = always_redraw(lambda: fit_curve(SAMPLE_TIMES[0], newest, 1.0))
        ahead = always_redraw(lambda: fit_curve(newest, max(reach.get_value(), newest + 1e-3), 0.35))

        if still_requested(self, straighten, [points, fit_now], 1.0):
            return

        # 1. measured heights
        self.add(points)
        self.wait(0.8)
        # 2. add the known gravity term back: the arc straightens
        self.play(straighten.animate.set_value(1.0), run_time=1.6, rate_func=smooth)
        # 3. fit a straight line
        line = fit_curve(SAMPLE_TIMES[0], newest, 1.0)
        self.play(Create(line), run_time=0.8)
        self.remove(line)
        self.add(fit_now)
        # always_redraw built it back when it was still the arc; redraw now or that arc shows until the next play
        fit_now.update()
        self.wait(0.5)
        # 4. take the gravity term out again: line and points bend back into the arc
        self.play(straighten.animate.set_value(0.0), run_time=1.6, rate_func=smooth)
        # 5. the fitted arc predicts ahead
        self.add(ahead)
        self.play(reach.animate.set_value(PREDICT_TO), run_time=1.0, rate_func=smooth)
        self.wait(1.5)
        self.play(FadeOut(fit_now), FadeOut(ahead), run_time=0.5)
        self.wait(0.3)
