# furuta-pendulum-rl
## Project Overview

The **Furuta pendulum** consists of a horizontal rotary arm driven by a motor and a freely swinging vertical pendulum attached to its tip. It is a classic underactuated, nonlinear control problem.

This repository covers the full engineering pipeline:
1. **Physics Modeling:** Building an accurate MJCF (`.xml`) model matching physical arm dimensions, mass distribution, damping, and joint limits.
2. **RL Training:** Implementing a custom Gymnasium environment and training continuous-control agents (**PPO** / **SAC**) in PyTorch and Stable-Baselines3.
3. **Sim-to-Real Transfer:** Adding sensor noise modeling, velocity filtering, and domain randomization to bridge the gap to real hardware.
4. **Embedded Deployment:** Running real-time inference over serial or directly on the ESP32 alongside encoder feedback.
