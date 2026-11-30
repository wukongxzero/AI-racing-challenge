"""MuJoCo car: a 1:10 race car on four real wheels that touch the floor.

What MuJoCo does: the physics of a rigid car body on four wheels. Grip, sliding, understeer
and spins come from MuJoCo's contact model (Coulomb friction between tire and floor), not
from tire equations we write. That makes this car the "real world": MPCC plans with a
simpler bicycle model, so there is real model mismatch (as on a real car).

What our code does (same limits as the NumPy car, so every driver faces the same car):
  * steering: the wheels turn toward the target angle at most delta_rate_max (3.2 rad/s),
    never past delta_max (0.42 rad); a stiff servo in MuJoCo holds the front wheels there.
  * throttle: +1 = torque on all four wheels worth a_max (all-wheel drive, like the
    NumPy car), -1 = brake torque worth b_max. No reverse; drive torque cuts out at v_max.
  * grass: less tire friction plus a drag force.

Same interface as the NumPy car (sim/car_interface.py): p, reset(), step(), state.
The car model (MJCF) is built from CarParams below, so the car's numbers live in one place.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .car_numpy import G, CarParams

try:
    import mujoco
except ImportError as exc:  # pragma: no cover - optional dependency
    raise ImportError("the MuJoCo car needs `pip install mujoco`") from exc


@dataclass
class MujocoCarParams(CarParams):
    """CarParams plus what only the MuJoCo car needs (F1TENTH-like sizes)."""
    wheel_radius: float = 0.05     # m
    wheel_width: float = 0.04      # m
    wheel_mass: float = 0.1        # kg each (included in `mass`)
    track_width: float = 0.26      # m, left-right distance between wheel centres
    cg_height: float = 0.02        # m, centre of mass above the wheel axles (low: no tipping)
    physics_dt: float = 0.002      # s, MuJoCo time step (25 steps per 50 ms command)
    steer_kp: float = 100.0        # steering servo stiffness (N m / rad)
    steer_kv: float = 2.0          # steering servo damping (N m s / rad)
    brake_blend: float = 0.2       # m/s of wheel-rim speed over which brake torque fades in

    # Measured from steady circles at held speed (3-7 m/s, steering 0.03-0.42 rad, mu_scale 1.0
    # and 0.7; tests check both). They replace the NumPy car's tire formulas.
    @property
    def a_lat_max(self) -> float:
        """Usable sideways grip (m/s^2): the most the car holds in steady cornering, 0.91*mu*g
        (about 8.0 m/s^2 at full grip; measured 7.9 at mu_scale 1.0, 5.8 at 0.7)."""
        return 0.91 * self.mu * G

    @property
    def understeer_gradient(self) -> float:
        """Understeer K (rad per m/s^2): delta = L/R + K*v^2/R. Measured about 0.0003, i.e. the
        car goes where its wheels point (MuJoCo's tires barely slip) until it reaches the grip
        limit, where it suddenly pushes wide."""
        return 0.0003


def build_mjcf(p: MujocoCarParams) -> str:
    """The car as a MuJoCo XML model. Body "car" sits at the centre of mass, x forward, y left."""
    r, hw = p.wheel_radius, p.wheel_width / 2
    y = p.track_width / 2
    m_body = p.mass - 4 * p.wheel_mass
    # wheels sit a little behind the centre of mass on average (lr > lf); shift the body's
    # own mass forward so the whole car's centre of mass is at the body origin
    x_wheels = 2 * p.wheel_mass * (p.lf - p.lr)
    cx = -x_wheels / m_body
    # body yaw inertia so the whole car has Iz (wheels add m d^2 each)
    iz_wheels = 2 * p.wheel_mass * (p.lf ** 2 + p.lr ** 2 + 2 * y ** 2)
    iz = max(p.Iz - iz_wheels, 1e-3)
    ix, iy = 0.4 * iz, 0.8 * iz
    iw = 0.5 * p.wheel_mass * r * r                     # wheel spin inertia (solid disc)
    ia = p.wheel_mass * (3 * r * r + p.wheel_width ** 2) / 12

    def wheel(name, x, yy, steered):
        geom = (f'<geom name="tire_{name}" type="cylinder" size="{r} {hw}" zaxis="0 1 0" '
                f'contype="1" conaffinity="0" friction="{p.mu} 0.005 0.0001"/>')
        spin = (f'<body name="wheel_{name}"><joint name="spin_{name}" type="hinge" axis="0 1 0" '
                f'damping="1e-4"/><inertial pos="0 0 0" mass="{p.wheel_mass}" '
                f'diaginertia="{ia} {iw} {ia}"/>{geom}</body>')
        if steered:   # front wheel: a steering hinge (vertical axis) carries the spinning wheel
            return (f'<body name="knuckle_{name}" pos="{x} {yy} 0">'
                    f'<joint name="steer_{name}" type="hinge" axis="0 0 1" range="-0.6 0.6" '
                    f'armature="0.002" damping="0.01"/>'
                    f'<inertial pos="0 0 0" mass="0.001" diaginertia="1e-6 1e-6 1e-6"/>'
                    f'{spin}</body>')
        return spin.replace("<body name=", f'<body pos="{x} {yy} 0" name=', 1)

    return f"""
<mujoco model="f1tenth_car">
  <compiler angle="radian"/>
  <option timestep="{p.physics_dt}" integrator="implicitfast" cone="elliptic"/>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 1" contype="0" conaffinity="1" friction="0.01 0.005 0.0001"/>
    <body name="car" pos="0 0 {r}">
      <freejoint name="car_free"/>
      <inertial pos="{cx} 0 {p.cg_height}" mass="{m_body}" diaginertia="{ix} {iy} {iz}"/>
      <geom name="chassis" type="box" size="{p.length / 2} {p.width / 2 - 0.03} 0.03" pos="0 0 0.05"
            contype="1" conaffinity="0" rgba="0.8 0.15 0.15 1"/>
      {wheel("fl", p.lf, y, True)}
      {wheel("fr", p.lf, -y, True)}
      {wheel("rl", -p.lr, y, False)}
      {wheel("rr", -p.lr, -y, False)}
    </body>
  </worldbody>
  <actuator>
    <position name="steer_fl" joint="steer_fl" kp="{p.steer_kp}" kv="{p.steer_kv}"/>
    <position name="steer_fr" joint="steer_fr" kp="{p.steer_kp}" kv="{p.steer_kv}"/>
    <motor name="drive_fl" joint="spin_fl"/>
    <motor name="drive_fr" joint="spin_fr"/>
    <motor name="drive_rl" joint="spin_rl"/>
    <motor name="drive_rr" joint="spin_rr"/>
  </actuator>
</mujoco>"""


class MujocoCar:
    """Real-wheel car. RacingEnv drives it; controllers should use RacingEnv only."""

    STATE_NAMES = ("x", "y", "psi", "vx", "vy", "r", "delta")
    WHEELS = ("fl", "fr", "rl", "rr")

    def __init__(self, params: MujocoCarParams | None = None):
        self.p = params or MujocoCarParams()
        self.model = mujoco.MjModel.from_xml_string(build_mjcf(self.p))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self._body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "car")
        self._tires = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"tire_{w}") for w in self.WHEELS]
        self._steer_q = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"steer_{w}")]
                         for w in ("fl", "fr")]
        self._spin_v = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"spin_{w}")]
                        for w in self.WHEELS]
        self._act_steer = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"steer_{w}") for w in ("fl", "fr")]
        self._act_drive = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"drive_{w}") for w in self.WHEELS]
        self.n_sub = max(1, round(self.p.dt / self.p.physics_dt))
        self.delta_cmd = 0.0          # steering angle our rate limiter asks the servo for
        self.reset(0.0, 0.0, 0.0)

    # ----------------------------------------------------------------- reset
    def reset(self, x, y, psi, vx=0.0):
        p, d = self.p, self.data
        mujoco.mj_resetData(self.model, d)
        vx = max(0.0, float(vx))
        d.qpos[0:3] = (x, y, p.wheel_radius)
        d.qpos[3:7] = (math.cos(psi / 2), 0.0, 0.0, math.sin(psi / 2))
        d.qvel[0:2] = (vx * math.cos(psi), vx * math.sin(psi))
        for i in self._spin_v:
            d.qvel[i] = vx / p.wheel_radius            # wheels already rolling at that speed
        self.delta_cmd = 0.0
        d.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, d)

    # ------------------------------------------------------------------ step
    def step(self, throttle, delta_target, grass=False):
        """Advance one control period (50 ms): throttle in [-1, 1], steering target in rad."""
        p, d, m = self.p, self.data, self.model
        throttle = max(-1.0, min(1.0, float(throttle)))
        delta_target = max(-p.delta_max, min(p.delta_max, float(delta_target)))
        # tire friction: mu already includes mu_scale (RacingEnv sets p.mu); grass lowers it
        mu = p.mu * (p.grass_mu_factor if grass else 1.0)
        m.geom_friction[self._tires, 0] = mu
        # torque per wheel for the commanded acceleration of the whole car (4 driven wheels).
        # The torque also has to spin the wheels up, which acts like extra mass Iw / r^2 per wheel.
        r = p.wheel_radius
        m_eff = p.mass + 4.0 * (0.5 * p.wheel_mass * r * r) / (r * r)
        t_drive = m_eff * p.a_max * r / 4.0
        # Braking shifts weight to the front (load transfer m*b*h/L), so the front tires can take
        # more brake torque; split it like the axle loads while braking (real cars do the same).
        # Equal torque on all four wheels would lock the rear wheels.
        h_cg = r + p.cg_height
        front = (p.mass * G * p.lr / p.wheelbase + p.mass * p.b_max * h_cg / p.wheelbase) / (p.mass * G)
        t_brake_axle = m_eff * p.b_max * r / 2.0               # per axle if split 50/50
        t_brake = (2 * front * t_brake_axle,) * 2 + (2 * (1 - front) * t_brake_axle,) * 2
        h = p.physics_dt

        for _ in range(self.n_sub):
            # steering: move toward the target at most delta_rate_max (same limiter as NumPy car)
            step_max = p.delta_rate_max * h
            self.delta_cmd += max(-step_max, min(step_max, delta_target - self.delta_cmd))
            for a in self._act_steer:
                d.ctrl[a] = self.delta_cmd

            vx = self._vx()
            for a, i, tb in zip(self._act_drive, self._spin_v, t_brake):
                rim = d.qvel[i] * r                     # wheel speed at the tire (m/s)
                if throttle >= 0.0:
                    d.ctrl[a] = throttle * t_drive if vx < p.v_max else 0.0
                else:
                    # brake against the wheel's rotation; fades out near standstill (no reverse)
                    fade = max(-1.0, min(1.0, rim / p.brake_blend))
                    # simple ABS: less brake torque once the wheel turns >10 % slower than the car
                    # moves (it starts to skid); none at 25 %. A locked wheel can't steer.
                    skid = (vx - rim) / max(vx, 1.0)
                    abs_factor = max(0.0, min(1.0, (0.25 - skid) / 0.15))
                    d.ctrl[a] = throttle * tb * fade * abs_factor
            # grass drag: a force against the car's motion (a -= grass_drag * v)
            d.xfrc_applied[self._body, 0:2] = (-p.mass * p.grass_drag * d.qvel[0:2]) if grass else 0.0
            mujoco.mj_step(m, d)
        return self.state_dict()

    # ----------------------------------------------------------------- state
    def _vx(self):
        psi = self._psi()
        return math.cos(psi) * self.data.qvel[0] + math.sin(psi) * self.data.qvel[1]

    def _psi(self):
        w, x, y, z = self.data.qpos[3:7]
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    @property
    def state(self):
        """[x, y, psi, vx, vy, r, delta]: centre of mass, car-frame speeds, yaw rate, wheel angle."""
        d = self.data
        psi = self._psi()
        c, s = math.cos(psi), math.sin(psi)
        vxw, vyw = d.qvel[0], d.qvel[1]
        delta = 0.5 * (d.qpos[self._steer_q[0]] + d.qpos[self._steer_q[1]])
        return [float(d.qpos[0]), float(d.qpos[1]), psi, c * vxw + s * vyw, -s * vxw + c * vyw,
                float(d.qvel[5]), float(delta)]

    def state_dict(self):
        return dict(zip(self.STATE_NAMES, self.state))

    @property
    def upright(self):
        """False if the car has rolled over (body z axis pointing sideways or down)."""
        return float(self.data.xmat[self._body][8]) > 0.5
