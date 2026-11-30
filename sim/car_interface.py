"""What a car must provide so RacingEnv can drive it - the boundary every car plugs into.

RacingEnv only ever talks to a car through this interface (the NumPy car and the MuJoCo car
both implement it). A new car implements it, gets one line in make_car() and default_params(),
and nothing else changes: not the track code, not RacingEnv's public API, not anyone's controller.

A car must have:
    p                    car values: a CarParams (sim/car_numpy.py) or a subclass of it
                         (e.g. MujocoCarParams in sim/car_mujoco.py). RacingEnv reads dt,
                         delta_max, width, length, mu and v_max from it, and shows all of it
                         as env.car_params - so MPCC and Pure Pursuit get this car's numbers.
    reset(x, y, psi, vx=0.0)
                         put the car at a pose (centre of mass, m / rad) with forward speed vx.
    step(throttle, delta_target, grass=False)
                         advance one control period (p.dt = 50 ms) with throttle in [-1, 1]
                         (+1 = full gas, -1 = full brake) and a steering target in rad. The car
                         itself applies the limits: steering at most p.delta_rate_max toward the
                         target, |delta| <= p.delta_max, no reverse, top speed. grass=True means
                         the car is off track: less grip and extra drag.
    state                [x, y, psi, vx, vy, r, delta] after the last step (SI units, left
                         positive, vx/vy in the car frame, r = yaw rate, delta = wheel angle).
"""
from __future__ import annotations

from dataclasses import fields
from typing import Protocol

from .car_numpy import CarParams, NumpyCar


class Car(Protocol):
    p: CarParams
    state: list

    def reset(self, x: float, y: float, psi: float, vx: float = 0.0) -> None: ...

    def step(self, throttle: float, delta_target: float, grass: bool = False) -> object: ...


def default_params(kind: str) -> CarParams:
    """The car values each car uses by default (they become env.car_params)."""
    if kind == "numpy":
        return CarParams()
    if kind == "mujoco":
        from .car_mujoco import MujocoCarParams   # imported here: MuJoCo is only needed for this car
        return MujocoCarParams()
    raise ValueError(f"unknown car {kind!r} (use 'numpy' or 'mujoco')")


def params_for(kind: str, given=None) -> CarParams:
    """Car values for car `kind`: its defaults, with every value `given` sets that this car has.

    `given` may be a CarParams (or MujocoCarParams) or a dict such as env.car_params. Values the
    car doesn't have are skipped if they are only computed ones (wheelbase, a_lat_max, ...) or
    belong to the other car; a name neither car knows raises an error, so a typo can't be
    silently ignored. Always returns a new object (the caller's values are never changed).
    Note: env.car_params["mu"] already includes that env's mu_scale.
    """
    p = default_params(kind)
    if given is None:
        return p
    values = dict(given) if isinstance(given, dict) else {f.name: getattr(given, f.name) for f in fields(given)}
    own = {f.name for f in fields(p)}
    known = own | {f.name for f in fields(CarParams)} | _other_car_fields() | {
        "wheelbase", "a_lat_max", "understeer_gradient", "grip_shared"}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown car value(s) {sorted(unknown)}")
    for k, v in values.items():
        if k in own:
            setattr(p, k, v)
    return p


def _other_car_fields():
    """Names of the MuJoCo car's extra values (empty if MuJoCo isn't installed)."""
    try:
        from .car_mujoco import MujocoCarParams
    except ImportError:
        return set()
    return {f.name for f in fields(MujocoCarParams)}


def make_car(kind: str, params: CarParams) -> Car:
    """Create the car RacingEnv drives: "numpy" or "mujoco"."""
    if kind == "numpy":
        return NumpyCar(params)
    if kind == "mujoco":
        from .car_mujoco import MujocoCar
        return MujocoCar(params)
    raise ValueError(f"unknown car {kind!r} (use 'numpy' or 'mujoco')")
