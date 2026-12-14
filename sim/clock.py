import time as wall_time


class SimClock:
    def __init__(self, t0, time_scale):
        self.t0 = t0
        self.time_scale = time_scale

    def now(self):
        return (wall_time.monotonic() - self.t0) * self.time_scale

    def sleep(self, sim_seconds):
        wall_time.sleep(max(0.0, sim_seconds) / self.time_scale)


class SimTime:
    def __init__(self, clock):
        self.clock = clock
        self.strftime = wall_time.strftime
        self.localtime = wall_time.localtime
        # Unix time at the sim's t0 (t0 is a time.monotonic() reading)
        self.unix_time_at_t0 = wall_time.time() - (wall_time.monotonic() - clock.t0)

    def monotonic(self):
        return self.clock.now()

    def perf_counter(self):
        return self.clock.now()

    def time(self):
        return self.unix_time_at_t0 + self.clock.now()

    def sleep(self, seconds):
        self.clock.sleep(seconds)
