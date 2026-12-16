"""Simulated time that runs slower than wall time, shared by the physics, cameras and Pi."""
import time as wall_time


class SimClock:
    """Sim time since t0, scaled by time_scale."""

    def __init__(self, t0, time_scale):
        self.t0 = t0
        self.time_scale = time_scale

    def now(self):
        """Return the current sim time (s)."""
        return (wall_time.monotonic() - self.t0) * self.time_scale

    def sleep(self, sim_seconds):
        """Sleep for a number of sim seconds."""
        wall_time.sleep(max(0.0, sim_seconds) / self.time_scale)


class SimTime:
    """Drop-in for the time module that reports sim time instead of wall time."""

    def __init__(self, clock):
        self.clock = clock
        self.strftime = wall_time.strftime
        self.localtime = wall_time.localtime
        # Unix time at the sim's t0 (t0 is a time.monotonic() reading)
        self.unix_time_at_t0 = wall_time.time() - (wall_time.monotonic() - clock.t0)

    def monotonic(self):
        """Return the current sim time."""
        return self.clock.now()

    def perf_counter(self):
        """Return the current sim time."""
        return self.clock.now()

    def time(self):
        """Return the Unix time matching the current sim time."""
        return self.unix_time_at_t0 + self.clock.now()

    def sleep(self, seconds):
        """Sleep for a number of sim seconds."""
        self.clock.sleep(seconds)
