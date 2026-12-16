"""FlightFitter's sliding window, a rejected outlier, and a bounce flushing the window (website Figure 9).

The window is 0.2 s here instead of the robot's 0.5 s so the sliding is easy to see.
./export.sh sliding_window.py SlidingWindow 0.47
"""
import os
import sys

import numpy as np
from manim import (Dot, FadeOut, Line, Polygon, Scene, ValueTracker, VGroup, VMobject,
                   always_redraw, linear)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pingpong.trajectory_fit_air import FlightFitter, axis_value_at
from report_style import (DETECTION, FIT, PlotFrame, REJECTED, TRUTH, still_requested)

WINDOW_S = 0.2
SAMPLE_DT = 0.025
TABLE_Z = 0.02
BOUNCE_Z = 0.04                      # ball center at the moment it touches the table
OUTLIER_AT = 0.20                    # this sample's detection is way off
OUTLIER_OFFSET = -0.09               # downward: an upward stray while falling reads as a bounce (see plan notes)
END_T = 0.70


def true_height(t):
    """Return the true height: a falling arc, a bounce (losing some speed), and a second, lower arc."""
    z = 0.30 + 0.9 * t - 4.905 * t * t
    if z >= BOUNCE_Z:
        return z
    # time and speed of the bounce, then the rebound arc
    t_hit = (0.9 + np.sqrt(0.81 + 4 * 4.905 * (0.30 - BOUNCE_Z))) / (2 * 4.905)
    rebound = 0.75 * -(0.9 - 9.81 * t_hit)
    tau = t - t_hit
    return BOUNCE_Z + rebound * tau - 4.905 * tau * tau


def replay():
    """Feed the samples to FlightFitter.

    Returns samples [(t, z)] and per-sample state after it: status, the times kept for z, and the fit.
    """
    fitter = FlightFitter(window_s=WINDOW_S, min_points=4, outlier_dist=0.04, max_outliers=3,
                          table_z=TABLE_Z, ball_radius=BOUNCE_Z - TABLE_Z)
    samples, states = [], []
    for t in np.arange(0.0, END_T + 1e-9, SAMPLE_DT):
        z = true_height(t) + (OUTLIER_OFFSET if abs(t - OUTLIER_AT) < 1e-9 else 0.0)
        status = fitter.add_side(t, -2.0 * t, z)            # x just has to move; only z is shown
        samples.append((t, z))
        states.append(dict(status=status, kept={round(ts, 6) for ts, _ in fitter.samples['z']},
                           fit=dict(fitter.last_fit) if fitter.last_fit else None,
                           newest=fitter.last_sample_t))
    return samples, states


class SlidingWindow(Scene):
    """Manim scene for the sliding-window figure."""

    def construct(self):
        """Animate the scene."""
        samples, states = replay()
        clock = ValueTracker(-0.01)
        plot = PlotFrame(x_range=(-0.02, 0.76), y_range=(0.0, 0.40), width=10.5, height=5.6,
                         x_symbol="t", y_symbol="z", center=(0.0, -0.2, 0))
        table = Line(plot.c2p(-0.02, TABLE_Z), plot.c2p(0.76, TABLE_Z)).set_stroke(TRUTH, width=6)
        self.add(plot, table)

        def processed():
            """How many samples the fitter has seen by now."""
            return sum(1 for t, _ in samples if t <= clock.get_value())

        def window_band():
            n = processed()
            if n == 0:
                return VGroup()
            newest = states[n - 1]['newest']
            left, right = max(newest - WINDOW_S, -0.02), newest
            band = Polygon(plot.c2p(left, 0), plot.c2p(right, 0), plot.c2p(right, 0.40), plot.c2p(left, 0.40))
            return band.set_fill(FIT, opacity=0.09).set_stroke(width=0)

        def points():
            n = processed()
            group = VGroup()
            if n == 0:
                return group
            state = states[n - 1]
            for j, (t, z) in enumerate(samples[:n]):
                if states[j]['status'] == 'outlier':
                    color, opacity = REJECTED, 1.0
                elif round(t, 6) in state['kept']:
                    color, opacity = DETECTION, 1.0
                else:
                    color, opacity = TRUTH, 0.6
                group.add(Dot(plot.c2p(t, z), radius=0.08, color=color, fill_opacity=opacity))
            return group

        def fit_curve():
            n = processed()
            group = VGroup()
            if n == 0:
                return group
            state = states[n - 1]
            if state['fit'] is None or 'z0' not in state['fit'] or not state['kept']:
                return group
            first = min(state['kept'])
            for t_from, t_to, opacity in ((first, state['newest'], 1.0),
                                          (state['newest'], state['newest'] + 0.08, 0.35)):
                times = np.linspace(t_from, t_to, 30)
                heights = [axis_value_at(state['fit'], 'z', t) for t in times]
                pts = [plot.c2p(t, z) for t, z in zip(times, heights) if z >= 0]
                if len(pts) >= 2:
                    group.add(VMobject().set_points_smoothly(pts).set_stroke(FIT, width=5, opacity=opacity))
            return group

        live = [always_redraw(window_band), always_redraw(fit_curve), always_redraw(points)]
        if still_requested(self, clock, live, 0.30):
            return

        self.add(*live)
        self.wait(0.3)
        self.play(clock.animate.set_value(END_T + 0.001), run_time=9.0, rate_func=linear)
        self.wait(1.2)
        for m in live:
            m.clear_updaters()
        self.play(*[FadeOut(m) for m in live], run_time=0.5)
        self.wait(0.2)
