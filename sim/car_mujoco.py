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
    susp_freq: float = 5.0         # Hz, how fast the car bounces on its springs (stiff RC car)
    susp_damping_ratio: float = 0.4  # shock absorbers: 0 = bounces forever, 1 = no bounce
    physics_dt: float = 0.002      # s, MuJoCo time step (25 steps per 50 ms command)
    steer_kp: float = 3000.0       # steering servo stiffness (N m / rad); its damping is set
                                   # for critical damping (fast, no overshoot) in build_mjcf
    steer_armature: float = 0.002  # kg m^2, inertia of the steering mechanism (keeps the stiff
                                   # servo numerically smooth)
    brake_blend: float = 0.2       # m/s of wheel-rim speed over which brake torque fades in
    abs_slip_start: float = 0.0    # ABS: brake torque starts fading at this wheel slip ...
    abs_slip_end: float = 0.40     # ... and is gone at this one (slip = how much slower the
                                   #     wheel turns than the car moves, 0.1 = 10 %)

    # Measured with `python -m sim.measure_car --car mujoco` (60 steady circles at held speed,
    # 2-7 m/s, steering 0.02-0.30 rad, at mu_scale 0.6-1.0); sim/tests/test_mujoco.py checks them.
    # They replace the NumPy car's tire formulas, which don't describe this car.
    @property
    def a_lat_max(self) -> float:
        """Usable sideways grip (m/s^2): the most the car holds in steady cornering. Measured
        0.993-0.999 * mu*g at every mu_scale (8.8 m/s^2 at full grip): plain friction,
        grip = mu * weight."""
        return 0.99 * self.mu * G

    @property
    def understeer_gradient(self) -> float:
        """Understeer K (rad per m/s^2): to drive a circle the wheels need the geometric angle
        plus K * a_y. Measured about 0.001 (scatter 0-0.003) up to ~85 % of the grip: the car
        goes almost exactly where its wheels point, then near the grip limit it suddenly
        pushes wide (the NumPy car instead understeers gradually, K ~ 0.010)."""
        return 0.001


def build_mjcf(p: MujocoCarParams) -> str:
    """The car as a MuJoCo XML model. Body "car" sits at the centre of mass, x forward, y left."""
    r, hw = p.wheel_radius, p.wheel_width / 2
    y = p.track_width / 2
    m_body = p.mass - 4 * p.wheel_mass
    # wheels sit a little behind the centre of mass on average (lr > lf); shift the body's
    # own mass forward so the whole car's centre of mass is at the body origin
    x_wheels = 2 * p.wheel_mass * (p.lf - p.lr)
    cx = -x_wheels / m_body
    iw = 0.5 * p.wheel_mass * r * r                     # wheel spin inertia (solid disc)
    ia = p.wheel_mass * (3 * r * r + p.wheel_width ** 2) / 12   # wheel inertia about other axes
    # body yaw inertia so the whole car has Iz (each wheel adds its own ia plus m d^2)
    iz_wheels = 4 * ia + 2 * p.wheel_mass * (p.lf ** 2 + p.lr ** 2 + 2 * y ** 2)
    iz = max(p.Iz - iz_wheels, 1e-3)
    ix, iy = 0.4 * iz, 0.8 * iz                         # roll / pitch: only matter for load transfer
    # steering servo damping for critical damping of what it turns (mechanism + wheel)
    kv = 2.0 * math.sqrt(p.steer_kp * (p.steer_armature + ia))

    # Suspension: each wheel hangs on a vertical spring + shock absorber (a rigid car on four
    # rigid wheels rocks on two of them, like a table with one short leg). Spring stiffness from
    # the bounce frequency of the body mass on one corner; the springs are preloaded with each
    # corner's static weight, so at rest they sit at 0 (no sag to wait for after reset).
    m_corner = m_body / 4
    k_susp = m_corner * (2 * math.pi * p.susp_freq) ** 2
    c_susp = 2 * p.susp_damping_ratio * math.sqrt(k_susp * m_corner)
    front_share = (p.lr + cx) / p.wheelbase              # body weight on the front axle
    preload = {True: m_body * G * front_share / 2, False: m_body * G * (1 - front_share) / 2}

    def wheel(name, x, yy, steered):
        # condim 3 = sliding friction only (forward and sideways), coefficient mu
        geom = (f'<geom name="tire_{name}" type="cylinder" size="{r} {hw}" zaxis="0 1 0" '
                f'contype="1" conaffinity="0" condim="3" friction="{p.mu} 0 0"/>')
        spin = (f'<body name="wheel_{name}"><joint name="spin_{name}" type="hinge" axis="0 1 0" '
                f'damping="1e-4"/><inertial pos="0 0 0" mass="{p.wheel_mass}" '
                f'diaginertia="{ia} {iw} {ia}"/>{geom}</body>')
        if steered:   # front wheel: a steering hinge (vertical axis) carries the spinning wheel
            spin = (f'<body name="knuckle_{name}">'
                    f'<joint name="steer_{name}" type="hinge" axis="0 0 1" range="-0.6 0.6" '
                    f'armature="{p.steer_armature}"/>'
                    f'<inertial pos="0 0 0" mass="0.001" diaginertia="1e-6 1e-6 1e-6"/>'
                    f'{spin}</body>')
        # springref = -preload/k: at slide position 0 the spring already pushes with the weight
        return (f'<body name="corner_{name}" pos="{x} {yy} 0">'
                f'<joint name="susp_{name}" type="slide" axis="0 0 1" range="-0.03 0.03" '
                f'stiffness="{k_susp}" springref="{-preload[steered] / k_susp}" damping="{c_susp}"/>'
                f'<inertial pos="0 0 0" mass="0.001" diaginertia="1e-6 1e-6 1e-6"/>'
                f'{spin}</body>')

    return f"""
<mujoco model="f1tenth_car">
  <compiler angle="radian"/>
  <option timestep="{p.physics_dt}" integrator="implicitfast" cone="elliptic"/>
  <worldbody>
    <!-- MuJoCo uses the larger friction of two touching surfaces, so the floor's tiny value
         means the tire's mu decides the grip -->
    <geom name="floor" type="plane" size="0 0 1" contype="0" conaffinity="1" condim="3" friction="0.01 0 0"/>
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
    <position name="steer_fl" joint="steer_fl" kp="{p.steer_kp}" kv="{kv}"/>
    <position name="steer_fr" joint="steer_fr" kp="{p.steer_kp}" kv="{kv}"/>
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
        # Brakes: total torque for b_max, split between the axles like the axle loads while
        # braking (braking shifts weight to the front: load transfer m*b*h/L), as real cars do;
        # an even split would lock the lightly loaded rear wheels first.
        t_brake_total = m_eff * p.b_max * r
        h_cg = r + p.cg_height
        front = (p.lr + p.b_max * h_cg / G) / p.wheelbase       # front share of the load (~0.69)
        t_brake = (front * t_brake_total / 2,) * 2 + ((1 - front) * t_brake_total / 2,) * 2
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
                    abs_factor = max(0.0, min(1.0, (p.abs_slip_end - skid)
                                              / (p.abs_slip_end - p.abs_slip_start)))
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
