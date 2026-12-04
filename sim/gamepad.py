"""Gamepad teleop (Xbox-style controller): analog sticks/triggers -> the same [throttle, steering]
commands every controller sends. Used by `sim/examples/drive_keyboard.py --input gamepad`.

Unlike the keyboard (on/off keys), a gamepad gives CONTINUOUS commands in [-1, 1], like the
MPCC / PPO / Pure Pursuit drivers. The human still goes through exactly the same car limits
(0.42 rad, 3.2 rad/s steering; same acceleration limits), and can use the same human-only
assists as the keyboard (they only ever REDUCE the input). Report the input device and the
assists in the results: a keyboard human and a gamepad human are different baselines.

    pad = GamepadTeleop(env.car_params, track=env.track)
    action = pad.action_from_axes(stick_x, rt, lt, speed=info["vx"], s=info["s"])  # pure, testable
    action = pad.action_from_joystick(js, speed=info["vx"], s=info["s"])          # from pygame

Default mapping (SDL2 on Linux, Xbox One / Series pad; check yours with --show-axes):
    left stick X (axis 0)   steering, left = +1 (the repo's convention)
    right trigger (axis 5)  gas  0..1
    left trigger  (axis 2)  brake 0..1          throttle = gas - brake
Triggers report -1 (released) .. +1 (fully pressed) on SDL2; set trigger_range="0..1" for
pads that report 0..1.
"""
from __future__ import annotations

import numpy as np

from sim.teleop import KeyboardTeleop


def apply_deadzone(x, deadzone):
    """Zero inside +-deadzone, then rescale so the output still reaches +-1 (no jump at the edge)."""
    x = float(np.clip(x, -1.0, 1.0))
    if abs(x) <= deadzone:
        return 0.0
    return float(np.sign(x) * (abs(x) - deadzone) / (1.0 - deadzone))


def trigger_to_unit(raw, trigger_range="-1..1"):
    """Trigger reading -> 0 (released) .. 1 (fully pressed)."""
    if trigger_range == "-1..1":
        v = (float(raw) + 1.0) / 2.0
    elif trigger_range == "0..1":
        v = float(raw)
    else:
        raise ValueError(f"trigger_range must be '-1..1' or '0..1', got {trigger_range!r}")
    return float(np.clip(v, 0.0, 1.0))


class GamepadTeleop(KeyboardTeleop):
    """Reuses KeyboardTeleop's assists (steer_limit, speed_limit) with analog inputs."""

    def __init__(self, car_params=None, track=None, steer_assist=True, assist_margin=1.4,
                 brake_assist=None, brake_margin=0.5, deadzone=0.10, trigger_deadzone=0.05,
                 steer_axis=0, gas_axis=5, brake_axis=2, trigger_range="-1..1", invert_steer=True):
        super().__init__(car_params, steer_assist=steer_assist, assist_margin=assist_margin,
                         track=track, brake_assist=brake_assist, brake_margin=brake_margin)
        self.deadzone = deadzone
        self.trigger_deadzone = trigger_deadzone
        self.steer_axis, self.gas_axis, self.brake_axis = steer_axis, gas_axis, brake_axis
        self.trigger_range = trigger_range
        # SDL: stick pushed LEFT = negative x; the repo: +1 = LEFT -> invert by default
        self.invert_steer = invert_steer

    def action_from_axes(self, stick_x, gas_raw, brake_raw, speed=0.0, s=None):
        """[throttle, steering] from raw readings (stick_x in [-1, 1], triggers in trigger_range)."""
        gas = trigger_to_unit(gas_raw, self.trigger_range)
        brake = trigger_to_unit(brake_raw, self.trigger_range)
        gas = 0.0 if gas < self.trigger_deadzone else gas
        brake = 0.0 if brake < self.trigger_deadzone else brake
        throttle = gas - brake                       # both pressed: they cancel, brake can win
        if self.brake_assist and self.track is not None and s is not None:
            # same rule as the keyboard: never more gas than the corners ahead allow
            throttle = min(throttle, 1.5 * (self.speed_limit(s) - speed))
        steer = apply_deadzone(stick_x, self.deadzone)
        if self.invert_steer:
            steer = -steer
        if self.steer_assist:
            steer *= self.steer_limit(speed)         # full stick = assist_margin x grip-limit angle
        return np.array([np.clip(throttle, -1.0, 1.0), np.clip(steer, -1.0, 1.0)], dtype=np.float32)

    def action_from_joystick(self, js, speed=0.0, s=None):
        """Read a pygame Joystick (events must be pumped every frame)."""
        return self.action_from_axes(js.get_axis(self.steer_axis), js.get_axis(self.gas_axis),
                                     js.get_axis(self.brake_axis), speed=speed, s=s)


# --- pygame helpers for the game (drive_keyboard.py --input gamepad) ---

# Button numbers differ per pad (SDL2 joystick API on Linux). PlayStation pads also report
# L2/R2 as buttons 6/7, so Xbox numbers would restart / change view whenever you brake or
# accelerate on a DualSense.
BUTTONS = {
    "xbox":        {"restart": 7, "steer_assist": 3, "brake_assist": 2, "view": 6},   # Start, Y, X, Back
    "playstation": {"restart": 9, "steer_assist": 2, "brake_assist": 3, "view": 8},   # Options, Triangle, Square, Create
}
BUTTON_NAMES = {
    "xbox": "[Start/R] restart  [Y/A] steer assist  [X/B] brake assist  [Back/Z] view  [Esc] quit",
    "playstation": "[Options/R] restart  [Triangle/A] steer assist  [Square/B] brake assist  [Create/Z] view  [Esc] quit",
}


def button_layout(name):
    """'playstation' for Sony pads (DualSense / DualShock), else 'xbox'."""
    n = name.lower()
    return "playstation" if any(w in n for w in ("sony", "dualsense", "dualshock", "playstation")) else "xbox"


def open_joystick(pygame, index=0):
    """First (or index-th) connected pad, or exit with a hint if there is none."""
    import sys
    pygame.joystick.init()
    if pygame.joystick.get_count() <= index:
        sys.exit("No gamepad found. Plug it in (USB) or pair it (Bluetooth), then check with "
                 "`ls /dev/input/js*`.")
    js = pygame.joystick.Joystick(index)
    print(f"gamepad {index}: {js.get_name()} ({js.get_numaxes()} axes, {js.get_numbuttons()} buttons)")
    return js


def show_axes(pygame, js, seconds=30.0):
    """Print every axis/button while you move them, to find the mapping."""
    import time
    print("Move each stick/trigger and press buttons (Ctrl+C or wait to stop)...")
    end = time.time() + seconds
    while time.time() < end:
        pygame.event.pump()
        axes = " ".join(f"a{i}={js.get_axis(i):+.2f}" for i in range(js.get_numaxes()))
        btns = [i for i in range(js.get_numbuttons()) if js.get_button(i)]
        print(f"\r{axes}  buttons {btns}      ", end="", flush=True)
        time.sleep(0.05)
    print()
