"""MPPI baseline: drives a clean lap and stays well inside the 50 ms control step.

    python -m controllers.mppi.test_mppi
"""
import unittest

import numpy as np

from sim import RacingEnv
from eval.metrics import run_episode
from controllers.mppi.mppi import MPPIDriver


class TestMPPI(unittest.TestCase):
    def test_clean_lap_realtime(self):
        env = RacingEnv(car="numpy", track="training", off_track="grass", max_laps=1, time_limit=60)
        r = run_episode(env, MPPIDriver(env), name="MPPI", seed=0, realtime=True)
        m = r["metrics"]
        self.assertEqual(m["laps_completed"], 1)
        self.assertEqual(m["off_track_events"], 0)
        self.assertLess(m["compute_ms_mean"], 20.0)     # generous: CI machines are slow


if __name__ == "__main__":
    unittest.main()
