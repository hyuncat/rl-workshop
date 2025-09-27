# stickdog.py
# A tiny, self-contained "stick quadruped" Gymnasium env + PPO training/rollout.
# No external assets; matplotlib for rendering.

import argparse
import math
import time
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# If stable_baselines3 isn't installed, install per instructions above.
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv


@dataclass
class Params:
    dt: float = 0.04                # sim timestep (s)
    body_len: float = 1.0           # body length (meters)
    body_h: float = 0.35            # nominal body height above ground (m)
    leg_len: float = 0.45           # leg length (m)
    leg_attach_x: np.ndarray = field(default_factory=lambda: np.array([-0.35, 0.35, -0.35, 0.35]))
    leg_attach_y: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0, 0.0]))


    # Simple longitudinal dynamics
    mass: float = 12.0
    base_thrust: float = 35.0       # per stance leg, shaped by stance phase
    drag: float = 3.5               # linear drag coeff

    # Pitch dynamics (toy): torque from front vs rear stance imbalance
    I_pitch: float = 1.2            # moment of inertia (toy)
    pitch_damp: float = 1.8

    # Leg phases
    omega_min: float = 4.0          # min phase speed (rad/s)
    omega_max: float = 9.0          # max phase speed (rad/s)
    d_omega_max: float = 2.5        # max change per step from action (rad/s)

    # Rewards
    target_v: float = 1.2           # m/s
    w_vel: float = 2.0
    w_alive: float = 0.05
    w_energy: float = 0.001
    w_pitch: float = 0.2
    w_contact: float = 0.02

    # Episode
    max_steps: int = 1500
    pitch_fail: float = 0.6         # rad (≈34°)


class StickDogEnv(gym.Env):
    """
    State (12 dims):
        [vx, pitch, pitch_dot, omega_0..3, phase_0..3, contact_0..3]
    Actions (4 dims):
        d_omega_i in [-1, 1] scaled -> [-d_omega_max, d_omega_max]
    Phases (wrap 0..2π). Stance if phase in [0, π], swing if (π, 2π).
    Forward force during stance ~ sin-like profile; imbalance → pitch torque.
    """

    metadata = {"render_modes": ["human", "none"]}

    def __init__(self, render_mode="none", seed=None, params: Params | None = None):
        super().__init__()
        self.p = params or Params()
        self.render_mode = render_mode
        self.rng = np.random.default_rng(seed)

        # Observations
        high = np.array(
            [np.inf,  # vx
             np.pi,   # pitch
             np.inf]  # pitch_dot
            + [self.p.omega_max] * 4
            + [2 * np.pi] * 4
            + [1.0] * 4,
            dtype=np.float32
        )
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)

        # Actions: d_omega per leg in [-1, 1]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)

        # Internal state
        self.reset_state()
        self._fig = None
        self._ax = None
        self._artists = None

    # ------------ dynamics helpers ------------
    @staticmethod
    def _wrap_2pi(a):
        return (a + 2 * np.pi) % (2 * np.pi)

    def _stance_mask(self, phases):
        # stance if phase in [0, π]
        return (phases >= 0.0) & (phases <= np.pi)

    def _stance_profile(self, phases):
        # More thrust mid-stance, 0 at transitions; use sin on [0, π]
        prof = np.sin(phases)
        prof = np.clip(prof, 0.0, 1.0)
        return prof

    # ------------ gym API ------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.reset_state()
        return self._get_obs(), {}

    def reset_state(self):
        p = self.p
        self.t = 0.0
        self.step_count = 0

        # Body state (1D forward, pitch only)
        self.x = 0.0
        self.vx = 0.0
        self.pitch = self.rng.uniform(-0.05, 0.05)
        self.pitch_dot = 0.0

        # Leg oscillators
        # Initialize with a diagonal gait-ish phase pattern
        base = self.rng.uniform(0, 2 * np.pi)
        offsets = np.array([0.0, np.pi, np.pi, 0.0])  # HL-FR vs HR-FL
        self.phases = self._wrap_2pi(base + offsets + 0.15 * self.rng.standard_normal(4))

        # Angular speeds
        self.omega = self.rng.uniform(p.omega_min, p.omega_max, size=4)

        self.contacts = self._stance_mask(self.phases).astype(np.float32)

    def step(self, action):
        p = self.p
        self.step_count += 1
        self.t += p.dt

        # --- Action: adjust omega ---
        d_omega = np.clip(action, -1.0, 1.0) * p.d_omega_max
        self.omega = np.clip(self.omega + d_omega, p.omega_min, p.omega_max)

        # --- Advance phases ---
        self.phases = self._wrap_2pi(self.phases + self.omega * p.dt)
        self.contacts = self._stance_mask(self.phases).astype(np.float32)

        # --- Forces/torques (toy model) ---
        stance_prof = self._stance_profile(self.phases) * self.contacts  # [0..1]

        # Forward thrust from each stance leg
        thrust_per_leg = p.base_thrust * stance_prof
        total_thrust = np.sum(thrust_per_leg)

        # Pitch torque: front legs positive torque, rear legs negative
        # Index map: 0-HL, 1-HR, 2-FL, 3-FR
        rear = thrust_per_leg[[0, 1]].sum()
        front = thrust_per_leg[[2, 3]].sum()
        torque = (front - rear) * (p.body_len * 0.5)

        # Simple dynamics
        ax = (total_thrust - p.drag * self.vx) / p.mass
        self.vx += ax * p.dt
        self.x += self.vx * p.dt

        self.pitch_dot += ((torque / p.I_pitch) - p.pitch_damp * self.pitch_dot) * p.dt
        self.pitch += self.pitch_dot * p.dt

        # --- Rewards ---
        # Velocity tracking
        vel_err = (self.vx - p.target_v)
        r_vel = p.w_vel * (math.exp(-0.5 * (vel_err / 0.6) ** 2))  # smooth peak at target

        # Energy penalty: prefer smoother, slower leg speeds
        r_energy = -p.w_energy * (np.square(self.omega).sum())

        # Pose penalty
        r_pose = -p.w_pitch * (abs(self.pitch))

        # Contact regularization: encourage >=2 stance legs
        r_contact = p.w_contact * (1.0 if self.contacts.sum() >= 2 else 0.0)

        r_alive = p.w_alive

        reward = r_vel + r_energy + r_pose + r_contact + r_alive

        # --- Termination ---
        terminated = bool(abs(self.pitch) > p.pitch_fail)
        truncated = bool(self.step_count >= p.max_steps)

        obs = self._get_obs()
        info = {"x": self.x, "vx": self.vx, "pitch": self.pitch, "contacts": self.contacts.copy()}
        return obs, reward, terminated, truncated, info

    def _get_obs(self):
        return np.array(
            [self.vx, self.pitch, self.pitch_dot] +
            list(self.omega) +
            list(self.phases) +
            list(self.contacts),
            dtype=np.float32
        )

    # ------------ rendering ------------
    def _project_to_fixed_leg(self, hip_x, hip_y, fx_des, fy_des):
        """Return (fx, fy) on the circle of radius leg_len around (hip_x, hip_y),
        roughly in the direction of (fx_des, fy_des). Clamp fy >= 0 (ground)."""
        # desired direction
        dx, dy = fx_des - hip_x, fy_des - hip_y
        if dx == 0 and dy == 0:
            dx = 1e-6
        # unit direction
        L = math.hypot(dx, dy)
        ux, uy = dx / L, dy / L
        # fixed-length point
        fx = hip_x + self.p.leg_len * ux
        fy = hip_y + self.p.leg_len * uy
        # keep above ground: if it dips below, slide horizontally to hit y=0 at fixed length
        if fy < 0.0:
            fy = 0.0
            dy0 = fy - hip_y  # negative
            sq = self.p.leg_len**2 - dy0**2
            if sq <= 0:
                fx = hip_x  # fully stretched vertical
            else:
                # choose the x closest to fx (preserve direction sign)
                root = math.sqrt(sq)
                cand1 = hip_x + root
                cand2 = hip_x - root
                fx = cand1 if abs(cand1 - fx) < abs(cand2 - fx) else cand2
        return fx, fy


    def render(self):
        if self.render_mode == "none":
            return
        import matplotlib.pyplot as plt

        if self._fig is None:
            self._fig, self._ax = plt.subplots(figsize=(8, 3))
            self._ax.set_aspect("equal")
            self._ax.set_xlim(self.x - 2.5, self.x + 2.5)
            self._ax.set_ylim(-0.1, 1.2)
            self._ax.axhline(0.0, lw=1)

            # Create artists: body + 4 legs
            (body_line,) = self._ax.plot([], [], lw=4)
            leg_lines = [self._ax.plot([], [], lw=2)[0] for _ in range(4)]
            self._artists = {"body": body_line, "legs": leg_lines}
            plt.ion()
            plt.show(block=False)

        # Body endpoints
        c = math.cos(self.pitch)
        s = math.sin(self.pitch)
        half = self.p.body_len / 2.0
        x0 = self.x - half * c
        y0 = self.p.body_h - half * s
        x1 = self.x + half * c
        y1 = self.p.body_h + half * s

        self._artists["body"].set_data([x0, x1], [y0, y1])

        # Compute hip positions in world coords
        hip_local_x = self.p.leg_attach_x
        hip_local_y = self.p.leg_attach_y
        hip_world_x = self.x + hip_local_x * c - hip_local_y * s
        hip_world_y = self.p.body_h + hip_local_x * s + hip_local_y * c

        # Foot kinematics (toy): stance → foot at ground; swing → foot arcs forward
        # For viz only; control is phase-based.
        feet_x = []
        feet_y = []
        for i in range(4):
            phase = self.phases[i]
            in_stance = phase <= np.pi
            # desired (pre-projection) foot target
            if in_stance:
                frac = phase / np.pi  # 0..1 across stance
                # bias slightly rear→front under the hip as stance progresses
                fx_des = hip_world_x[i] + (frac - 0.5) * 0.40
                fy_des = 0.0  # ground
            else:
                frac = (phase - np.pi) / np.pi
                # swing forward with a little arc
                arc = 0.25 * math.sin(np.pi * frac)
                fx_des = hip_world_x[i] + (frac - 0.5) * 0.55
                fy_des = max(0.0, arc)

            fx, fy = self._project_to_fixed_leg(hip_world_x[i], hip_world_y[i], fx_des, fy_des)
            feet_x.append(fx)
            feet_y.append(fy)


        # Update leg lines
        for i, leg in enumerate(self._artists["legs"]):
            leg.set_data([hip_world_x[i], feet_x[i]], [hip_world_y[i], feet_y[i]])
            leg.set_alpha(1.0 if self.contacts[i] > 0.5 else 0.6)

        # Pan camera with body
        cx = self.x
        self._ax.set_xlim(cx - 2.5, cx + 2.5)
        self._fig.canvas.draw()
        self._fig.canvas.flush_events()

    def close(self):
        pass


def make_env(render=False, seed=0):
    return lambda: StickDogEnv(render_mode="human" if render else "none", seed=seed)


def train(model_path="stickdog_ppo.zip", timesteps=150_000, seed=0):
    env = DummyVecEnv([make_env(render=False, seed=seed)])
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        seed=seed,
        tensorboard_log=None,
        # Slightly larger net helps; small batch keeps things snappy.
        policy_kwargs=dict(net_arch=[128, 128]),
    )
    model.learn(total_timesteps=timesteps, progress_bar=True)
    model.save(model_path)
    env.close()


def rollout(model_path="stickdog_ppo.zip", episodes=10, seed=42):
    env = make_env(render=True, seed=seed)()
    model = PPO.load(model_path)
    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        trunc = False
        ret = 0.0
        while not (done or trunc):
            action, _ = model.predict(obs, deterministic=True)
            obs, r, done, trunc, info = env.step(action)
            ret += r
            env.render()
            time.sleep(env.p.dt * 0.75)  # slow the viz a bit
        print(f"Episode {ep+1} return: {ret:.2f}")
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="Train PPO on StickDog")
    parser.add_argument("--rollout", action="store_true", help="Render a trained policy")
    parser.add_argument("--steps", type=int, default=150_000, help="Training timesteps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", type=str, default="stickdog_ppo.zip")
    args = parser.parse_args()

    if args.train:
        train(model_path=args.model, timesteps=args.steps, seed=args.seed)
    if args.rollout:
        rollout(model_path=args.model, seed=args.seed)
