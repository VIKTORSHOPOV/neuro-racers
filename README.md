# Neuro Racers — Real-Time Neural Network & Evolutionary Race Car Visualizer

An interactive Python + Pygame simulation that visualizes **feature scaling**, **multilayer perceptrons (MLPs)**, and **evolutionary reinforcement learning** as a population of 60 autonomous race cars learns to navigate closed-loop circuits and avoid dynamic obstacles in real time.



---

## Quick Start

```bash
git clone [https://github.com/](https://github.com/)<your-username>/neuro-racers.git
cd neuro-racers
pip install -r requirements.txt
python race_car_rl_simulator.py
```
![Alt text](assets/image.jpeg)
---

## Machine Learning Architecture

### 1. Feature Extraction & Scaling (Input Layer — `SEES`)
Each car perceives its surroundings using **5 LIDAR distance rays** cast across a $136^\circ$ forward field of view plus its current scalar velocity, all normalized to $[0, 1]$:

| Input Neuron | Sensor / Telemetry | Angle / Range | Normalization |
| :--- | :--- | :--- | :--- |
| `0` | **Left side** LIDAR | $-68^\circ$ | $d / 165.0\text{ px}$ |
| `1` | **Front left** LIDAR | $-30^\circ$ | $d / 165.0\text{ px}$ |
| `2` | **Ahead** LIDAR | $0^\circ$ | $d / 165.0\text{ px}$ |
| `3` | **Front right** LIDAR | $+30^\circ$ | $d / 165.0\text{ px}$ |
| `4` | **Right side** LIDAR | $+68^\circ$ | $d / 165.0\text{ px}$ |
| `5` | **Speed** telemetry | $[25, 140]\text{ px/s}$ | $v / 245.0$ |

![3D Vehicle Sensor & Control Schematic](assets/sensor_rig.png)

### 2. Feedforward Multilayer Perceptron (`6 -> 6 -> 2`)
Every agent runs an independent feedforward neural network (`MLPBrain`) with **56 trainable parameters** ($(6 \times 6 + 6) + (6 \times 2 + 2)$) and zero-centered $\tanh$ activations:

$$\vec{h} = \tanh(\vec{x}W_1 + \vec{b}_1), \qquad \vec{y} = \tanh(\vec{h}W_2 + \vec{b}_2) \in [-1, 1]^2$$

* **Hidden Layer (`THINKS`):** 6 $\tanh$-activated neurons combining distance ratios and speed into non-linear cornering representations.
* **Output Layer (`DOES`):**
  * **Steering ($y_0$):** Continuous turning rate scaled to $[-2.0, +2.0]\text{ rad/s}$.
  * **Pedal ($y_1$):** Continuous longitudinal control ($y_1 \ge 0$ applies throttle; $y_1 < 0$ applies braking).

### 3. Neuroevolution & Selection Loop
Instead of supervised labels, the population optimizes its policy weights via an **Elitist $(\mu + \lambda)$ Evolutionary Strategy**:

1. **Parallel Rollout ($\lambda = 60$):** All 60 cars race simultaneously for up to $30\text{ s}$ ($\Delta t = \frac{1}{30}\text{ s}$), terminating on wall/obstacle contact or stall detection.
2. **Fitness Evaluation:** Scored by peak cumulative lap fraction completed along the circuit—implicitly rewarding both collision-free survival and higher average speed.
3. **Elitism ($\mu = 6$):** The top $10\%$ (`6` elite brains) advance unchanged to preserve best-known driving policies.
4. **Adaptive Gaussian Mutation:** The remaining `54` offspring are cloned from randomly selected elites and perturbed across $75\%$ of weights with decaying exploration noise:
   $$\sigma_g = \max\left(0.09,\; 0.24 \cdot 0.96^g\right)$$

---

## Track Physics & Interactive Sandbox

* **Closed Catmull-Rom Splines:** Generates $C^1$-continuous racing loops with analytically computed unit tangents, normals, and arc-length coordinates.
* **$O(1)$ Spatial Distance Field:** Uses `scipy.spatial.cKDTree` (with a vectorized NumPy fallback) to precompute pixel-level wall distance and lap-progress lookup grids for fast vectorized raycasting ($300\text{ rays/step}$).
* **5 Difficulty Presets:** Switch on the fly between **1 · Easy Oval**, **2 · Club Circuit**, **3 · Classic GP**, **4 · Chicane Twist**, and **5 · Pro Hairpins**.

---

## Controls

| Action | Input |
| :--- | :--- |
| **Pause / Resume** | `SPACE` or click **Pause** |
| **Simulation Speed** | `1` (`1x`), `2` (`4x`), `3` (`16x`), or drag **Speed Slider** (`1x–20x`) |
| **Toggle Chicane Obstacles** | `O` or click **Obstacles** (drag red barriers to move them) |
| **Reshape Circuit** | Drag any white control node on the track; click **Reset track** to restore |
| **Change Track Preset** | Top-left circuit dropdown menu |
| **Fresh Random Seed** | `R` or click **New seed** |
| **Fullscreen / Quit** | `F` / `ESC` |