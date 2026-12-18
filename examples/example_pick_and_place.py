"""Pick the cube and put it down 80 mm to the right, using only RobotController calls.

    python examples/example_pick_and_place.py            # headless, prints the result
    (uses the MuJoCo physics backend from main.py when mujoco is installed)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from control.controller import SimulatedRobotController
from control.pick_and_place import pick_and_place
from simulation.environment import Environment
from simulation.objects import make_cube
from simulation.physics import KinematicBackend
from config.robot_config import default_config
from main import HAS_MUJOCO, MuJoCoBackend


def main() -> int:
    cfg = default_config()
    env = Environment()
    cube = env.add(make_cube("cube", 0.0, 0.15))
    backend = MuJoCoBackend(cfg) if HAS_MUJOCO else KinematicBackend()
    ctl = SimulatedRobotController(cfg, backend)
    ctl.connect(env)
    ctl.home(wait=True)

    grip_z = max(cube.half_height, 0.022)                       # keep the fingertips above the table
    pick = np.array([0.0, 0.15, grip_z])
    place = np.array([0.08, 0.15, grip_z + 0.002])
    ok = pick_and_place(ctl, "cube", pick, place)

    final = backend.object_position("cube")
    print("pick_and_place success:", ok)
    if final is not None:
        err = np.linalg.norm(np.array(final[:2]) - place[:2]) * 1000
        print(f"cube final position (mm): {np.round(np.array(final)*1000, 1)}   error to target: {err:.1f} mm")
    print("safety:", ctl.snapshot().safety)
    ctl.shutdown()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
