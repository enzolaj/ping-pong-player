"""Runs the real Pi arm server in its own process against the fake robot and sim clock."""
import os
import socket
import sys
import types

import sim  # sets up import paths
from sim.arm import FakeHiwonderRobot
from sim.clock import SimClock, SimTime

sys.path.insert(0, os.path.join(sim.REPO_DIR, 'pi'))


class PrefixedOutput:
    """Prefixes each printed line with [pi] so Pi output is easy to tell apart."""

    def __init__(self, stream):
        self.stream = stream
        self.at_line_start = True

    def write(self, text):
        """Write text, adding the prefix at the start of each line."""
        for piece in text.splitlines(keepends=True):
            if self.at_line_start:
                self.stream.write('[pi] ')
            self.stream.write(piece)
            self.at_line_start = piece.endswith('\n')
        self.stream.flush()

    def flush(self):
        """Flush the wrapped stream."""
        self.stream.flush()


def run_pi(motion, shared_t0, sim_ready, pi_ready, settings):
    """Start the Pi arm server with the fake robot, the sim clock and this sim's own address."""
    sys.stdout = PrefixedOutput(sys.stdout)
    sim_ready.wait()
    clock = SimClock(shared_t0.value, settings['time_scale'])

    # the arm server imports HiwonderRobot from funrobo_hiwonder: hand it the fake one instead
    FakeHiwonderRobot.motion = motion
    FakeHiwonderRobot.sim_clock = staticmethod(clock.now)
    FakeHiwonderRobot.on_created = staticmethod(pi_ready.set)
    fake_module = types.ModuleType('funrobo_hiwonder.core.hiwonder')
    fake_module.HiwonderRobot = FakeHiwonderRobot
    for name in ('funrobo_hiwonder', 'funrobo_hiwonder.core'):
        sys.modules[name] = types.ModuleType(name)
    sys.modules['funrobo_hiwonder.core.hiwonder'] = fake_module

    # bind to this sim's own loopback address instead of 0.0.0.0, so sims running side by side
    # can all keep port 5005
    real_bind = socket.socket.bind
    socket.socket.bind = lambda sock, address: real_bind(sock, (settings['pi_ip'], address[1]))

    import importlib
    arm_server = importlib.import_module(settings['pi_server'])
    arm_server.time = SimTime(clock)
    arm_server.main()
