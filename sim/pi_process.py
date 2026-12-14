import os
import sys
import types

import sim  # sets up import paths
from sim.arm import FakeHiwonderRobot
from sim.clock import SimClock, SimTime

sys.path.insert(0, os.path.join(sim.REPO_DIR, 'pi'))


class PrefixedOutput:
    def __init__(self, stream):
        self.stream = stream
        self.at_line_start = True

    def write(self, text):
        for piece in text.splitlines(keepends=True):
            if self.at_line_start:
                self.stream.write('[pi] ')
            self.stream.write(piece)
            self.at_line_start = piece.endswith('\n')
        self.stream.flush()

    def flush(self):
        self.stream.flush()


def run_pi(motion, shared_t0, sim_ready, pi_ready, settings):
    sys.stdout = PrefixedOutput(sys.stdout)
    sim_ready.wait()
    clock = SimClock(shared_t0.value, settings['time_scale'])

    # arm_server_2 imports HiwonderRobot from funrobo_hiwonder: hand it the fake one instead
    FakeHiwonderRobot.motion = motion
    FakeHiwonderRobot.sim_clock = staticmethod(clock.now)
    FakeHiwonderRobot.on_created = staticmethod(pi_ready.set)
    fake_module = types.ModuleType('funrobo_hiwonder.core.hiwonder')
    fake_module.HiwonderRobot = FakeHiwonderRobot
    for name in ('funrobo_hiwonder', 'funrobo_hiwonder.core'):
        sys.modules[name] = types.ModuleType(name)
    sys.modules['funrobo_hiwonder.core.hiwonder'] = fake_module

    import arm_server_2
    arm_server_2.time = SimTime(clock)
    arm_server_2.main()
