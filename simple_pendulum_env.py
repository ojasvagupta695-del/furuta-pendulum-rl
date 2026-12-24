import numpy as np
import gymnasium as gym
from gymnasium import spaces


class SimplePendulumEnv(gym.Env):
    """Single pendulum with torque applied at the pivot. theta = 0 is upright."""

    def __init__(self):
        super().__init__()

        # ---- measured pendulum: rod 9.14 g, length 9.8 cm, coin at the tip ----
        rod_mass = 0.00914            # kg 
        coin_mass = 0.009             # kg  
        length = 0.098                # m

        self.g = 9.81
        self.M = rod_mass + coin_mass                                   # total mass
        self.l_cm = (rod_mass * length / 2 + coin_mass * length) / self.M  # pivot to centre of mass
        self.I = rod_mass * length**2 / 3 + coin_mass * length**2       # inertia about pivot
        self.b = 2e-5                 # damping (N m s/rad), a guess: measure later
        self.dt = 0.01                #time step
        self.max_torque = 0.02        # N m
        self.max_steps = 500          # 5 s episodes
        self.fall_limit = 1.0         # rad,anglein radians, beyond which the episode counts as a failure.

        # action: torque scaled to -1..1
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        # observation: cos(theta), sin(theta), theta_dot
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32)

        self.theta = 0.0
        self.theta_dot = 0.0
        self.steps = 0

    def _get_obs(self):
        return np.array([np.cos(self.theta), np.sin(self.theta), self.theta_dot], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.theta = float(self.np_random.uniform(-0.2, 0.2))   # never exactly upright
        self.theta_dot = 0.0
        self.steps = 0
        return self._get_obs(), {}

    def step(self, action):
        u = float(np.clip(action[0], -1.0, 1.0)) * self.max_torque

        theta_ddot = (self.M * self.g * self.l_cm / self.I) * np.sin(self.theta) \
                     + u / self.I \
                     - (self.b / self.I) * self.theta_dot

        self.theta_dot += theta_ddot * self.dt     # acceleration changes velocity
        self.theta += self.theta_dot * self.dt     # new velocity changes angle
        self.steps += 1

        reward = float(np.cos(self.theta))
        terminated = bool(abs(self.theta) > self.fall_limit)
        truncated = bool(self.steps >= self.max_steps)

        return self._get_obs(), reward, terminated, truncated, {}


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    env = SimplePendulumEnv()

    # 1) falls with zero torque
    obs, _ = env.reset(seed=0)
    thetas = []
    for _ in range(300):
        obs, r, term, trunc, _ = env.step(np.array([0.0], dtype=np.float32))
        thetas.append(np.arctan2(obs[1], obs[0]))
        if term or trunc:
            break
    plt.plot(np.arange(len(thetas)) * env.dt, thetas)
    plt.xlabel("time (s)")
    plt.ylabel("theta (rad)")
    plt.title("Zero torque: pendulum falls")
    plt.show()