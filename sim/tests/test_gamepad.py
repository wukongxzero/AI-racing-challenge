"""Tests for the gamepad teleop (sim/gamepad.py). No gamepad needed: the mapping is a pure
function of the axis readings, and a fake joystick stands in for pygame's.

    python sim/tests/test_gamepad.py      (or: pytest sim/tests/test_gamepad.py)
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from sim import RacingEnv  # noqa: E402
from sim.gamepad import GamepadTeleop, apply_deadzone, trigger_to_unit  # noqa: E402

REST = -1.0          # SDL2 trigger reading when released
FULL = 1.0           # SDL2 trigger reading when fully pressed


class FakeJoystick:
    """Mimics pygame.joystick.Joystick.get_axis with fixed readings."""
    def __init__(self, axes):
        self.axes = dict(axes)

    def get_axis(self, i):
        return self.axes.get(i, 0.0)


def raw_pad():
    """No assists: tests the pure stick/trigger mapping."""
    return GamepadTeleop(steer_assist=False, brake_assist=False)


def test_deadzone_zero_inside_and_continuous_outside():
    assert apply_deadzone(0.05, 0.1) == 0.0
    assert apply_deadzone(-0.1, 0.1) == 0.0
    assert apply_deadzone(1.0, 0.1) == 1.0 and apply_deadzone(-1.0, 0.1) == -1.0
    assert abs(apply_deadzone(0.1001, 0.1)) < 1e-3              # no jump at the edge
    assert apply_deadzone(5.0, 0.1) == 1.0                      # out-of-range input clipped


def test_trigger_ranges():
    assert trigger_to_unit(-1.0) == 0.0 and trigger_to_unit(1.0) == 1.0
    assert trigger_to_unit(0.0) == 0.5
    assert trigger_to_unit(0.3, "0..1") == 0.3
    try:
        trigger_to_unit(0.0, "bad")
        assert False, "should reject an unknown trigger range"
    except ValueError:
        pass


def test_released_pad_is_coast_and_straight():
    a = raw_pad().action_from_axes(0.0, REST, REST)
    assert a.dtype == np.float32 and a.shape == (2,)
    assert a[0] == 0.0 and a[1] == 0.0


def test_stick_left_steers_left_positive():
    pad = raw_pad()
    assert pad.action_from_axes(-1.0, REST, REST)[1] == 1.0     # SDL: left = negative x
    assert pad.action_from_axes(1.0, REST, REST)[1] == -1.0
    half = pad.action_from_axes(-0.55, REST, REST)[1]
    assert 0.0 < half < 1.0                                     # analog, not on/off


def test_triggers_gas_brake_and_both():
    pad = raw_pad()
    assert pad.action_from_axes(0.0, FULL, REST)[0] == 1.0      # RT = full gas
    assert pad.action_from_axes(0.0, REST, FULL)[0] == -1.0     # LT = full brake
    assert pad.action_from_axes(0.0, FULL, FULL)[0] == 0.0      # both cancel
    assert abs(pad.action_from_axes(0.0, 0.0, REST)[0] - 0.5) < 1e-6   # half trigger = half gas


def test_output_always_in_limits():
    pad = GamepadTeleop(steer_assist=False, brake_assist=False)
    rng = np.random.default_rng(0)
    for _ in range(500):
        a = pad.action_from_axes(*rng.uniform(-2, 2, size=3))
        assert np.all(a >= -1.0) and np.all(a <= 1.0)


def test_assists_only_reduce_input():
    env = RacingEnv(car="numpy", track="training")
    p = env.car_params
    raw = raw_pad()
    pad = GamepadTeleop(p, track=env.track)                     # both assists on
    for speed in (0.5, 3.0, 6.0, 8.0):
        for s in (0.0, 20.0, 60.0, 100.0):
            for stick, gas in ((-1.0, FULL), (0.6, 0.0), (0.2, FULL)):
                a_raw = raw.action_from_axes(stick, gas, REST)
                a = pad.action_from_axes(stick, gas, REST, speed=speed, s=s)
                assert abs(a[1]) <= abs(a_raw[1]) + 1e-6        # never more steering
                assert np.sign(a[1]) in (0.0, np.sign(a_raw[1]))
                assert a[0] <= a_raw[0] + 1e-6                  # never more gas


def test_axis_mapping_from_joystick():
    pad = GamepadTeleop(steer_assist=False, brake_assist=False, steer_axis=3, gas_axis=4,
                        brake_axis=1, trigger_range="0..1")
    a = pad.action_from_joystick(FakeJoystick({3: -1.0, 4: 1.0, 1: 0.0}))
    assert a[0] == 1.0 and a[1] == 1.0


def test_pad_drives_the_car_forward():
    """Closed loop: full gas + a simple stick 'driver' -> car moves forward, stays near the road."""
    env = RacingEnv(car="numpy", track="training")
    pad = GamepadTeleop(env.car_params, track=env.track)
    obs, info = env.reset()
    s0 = info["s"]
    for _ in range(100):                                       # 5 s
        # point the stick against the heading error / offset (left positive -> stick negative)
        stick = float(np.clip(1.5 * info["e_psi"] + 1.0 * info["e_c"], -1, 1))
        a = pad.action_from_axes(stick, FULL, REST, speed=info["vx"], s=info["s"])
        obs, r, term, trunc, info = env.step(a)
    assert info["vx"] > 2.0
    assert info["progress"] > 10.0 or (info["s"] - s0) % env.track.length > 10.0
    assert info["off_track_count"] == 0


def test_button_layout_from_pad_name():
    """PlayStation pads report L2/R2 as buttons 6/7: their restart/view must not use those."""
    from sim.gamepad import BUTTONS, button_layout
    assert button_layout("Sony Interactive Entertainment DualSense Wireless Controller") == "playstation"
    assert button_layout("Xbox Wireless Controller") == "xbox"
    assert button_layout("Microsoft X-Box One pad") == "xbox"
    assert not {6, 7} & set(BUTTONS["playstation"].values())


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"all {len(tests)} gamepad tests passed")
