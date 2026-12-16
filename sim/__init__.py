"""MuJoCo simulator that runs the real laptop and Pi code against simulated cameras.

Importing it puts the repo, scripts/ and funrobo_kinematics on the import path and
turns on offscreen rendering.
"""
import os
import sys

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
FUNROBO_KINEMATICS_DIR = os.environ.get('FUNROBO_KINEMATICS_DIR',
                                        os.path.expanduser('~/funrobo-miniprojects/funrobo_kinematics'))

for path in (REPO_DIR, os.path.join(REPO_DIR, 'scripts'), FUNROBO_KINEMATICS_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

# offscreen GPU rendering; without this MuJoCo tries to open a GLFW window
os.environ.setdefault('MUJOCO_GL', 'egl')
