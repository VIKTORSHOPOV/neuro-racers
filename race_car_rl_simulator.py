"""
Neuro Racers — Real-Time Neural Network & Evolutionary Race Car Visualizer (Python + Pygame)
=============================================================================================
Built directly on concepts from your Machine Learning course:
  1. Feature Extraction & Scaling (Lecture 1):
     Each car senses its environment with 5 LIDAR distance rays (Left side, Front left,
     Ahead, Front right, Right side) plus current Speed, normalized to [0, 1].
  2. Multilayer Perceptron / Artificial Neural Network (Lecture 3):
     Each car is controlled by a 6 -> 6 -> 2 feedforward neural network ("The Leader's Brain"):
       - Input Layer ("SEES"):   6 scaled telemetry features
       - Hidden Layer ("THINKS"): 6 tanh-activated hidden neurons
       - Output Layer ("DOES"):   2 continuous controls (Steering & Pedal throttle/brake)
  3. Reward / Fitness Optimization & Selection (Lecture 5):
     60 cars race simultaneously per generation. Fitness measures laps completed (and speed
     bonus). The top elite cars ("kept from last generation") survive and spawn mutated
     offspring, visibly optimizing their racing line and cutting lap times each generation.

Requirements:
  pip install pygame numpy scipy
  (scipy is optional for fast cKDTree track indexing; falls back to pure NumPy)

Run:
  python race_car_rl_simulator.py

Controls:
  - Drag the Speed slider (1x-20x) or press 1, 2, 3 (1x, 4x, 16x) to change speed
  - Click [Pause] (or press SPACE) to pause/resume
  - Click [New seed] (or press R) to reset with a fresh random seed
  - Select a track from the top-left Map dropdown (5 presets ordered by difficulty)
  - Click and drag track nodes to bend the circuit; click [Reset track] to restore
  - Click [Obstacles] (or press O) to toggle randomized barriers; drag any obstacle to move it
  - Press F to toggle fullscreen (window is freely resizable); ESC closes modals or quits
  - After 30 generations, view the Run Complete summary or click [Continue Racing] to keep going
"""

import os
import sys
import math
import numpy as np
import pygame
import pygame.gfxdraw


# ---------------------------------------------------------------------------
# Color Palette (Modern Crisp Light Theme)
# ---------------------------------------------------------------------------
BG_DARK = (248, 250, 252)        # Slate 50 canvas
PANEL_BG = (241, 245, 249)       # Slate 100 sidebar
CARD_BG = (255, 255, 255)        # Pure white cards
CARD_SHADOW = (226, 232, 240)    # Subtle Slate 200 drop shadow
CARD_BORDER = (203, 213, 225)    # Slate 300 border
GRID_LINE = (226, 232, 240)      # Light Slate 200 chart grid

ROAD_FILL = (226, 232, 240)      # Slate 200 asphalt
ROAD_EDGE = (148, 163, 184)      # Slate 400 curb/shoulder
ROAD_STROKE = (100, 116, 139)    # Slate 500 crisp edge line
CENTER_LINE = (148, 163, 184)    # Dashed centerline
FINISH_LIGHT = (248, 250, 252)
FINISH_DARK = (71, 85, 105)

GOLD = (217, 119, 6)             # Amber 600 (Leader)
GOLD_HALO_FILL = (254, 243, 199) # Amber 100 soft halo
GOLD_DIM = (245, 158, 11)        # Amber 500 (LIDAR beams)
CYAN = (2, 132, 199)             # Sky 600 (Driving cars / active UI)
CYAN_DIM = (56, 189, 248)        # Sky 400
MAGENTA = (219, 39, 119)         # Pink 600 (Best run ghost trail)
ROSE = (225, 29, 72)             # Rose 600 (Brake / Obstacles)
ROSE_BG = (255, 241, 242)        # Rose 50 pill background
CRASHED_COLOR = (148, 163, 184)  # Slate 400 (Out)
ELITE_OUTLINE = (190, 24, 93)    # Pink 700 (Elite outline)

TEXT_PRIMARY = (15, 23, 42)      # Slate 900
TEXT_SECONDARY = (71, 85, 105)   # Slate 600
TEXT_MUTED = (148, 163, 184)     # Slate 400


# ---------------------------------------------------------------------------
# Closed-Loop Catmull-Rom Track Geometry & Fast Distance Field
# ---------------------------------------------------------------------------
def catmull_rom_closed(control_pts, samples_per_seg=45):
    pts = np.asarray(control_pts, dtype=float)
    n = len(pts)
    curve = []
    for i in range(n):
        p0 = pts[(i - 1) % n]
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        p3 = pts[(i + 2) % n]
        for t in np.linspace(0, 1, samples_per_seg, endpoint=False):
            t2 = t * t
            t3 = t2 * t
            pt = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            curve.append(pt)
    return np.array(curve)


# ---------------------------------------------------------------------------
# 5 Map Presets Ordered by Difficulty (1 = Easiest -> 5 = Hardest)
# ---------------------------------------------------------------------------
MAP_PRESETS = [
    {
        "name": "1 · Easy Oval",
        "difficulty": "Easy",
        "half_width": 48.0,
        "ctrl": [
            [145, 565],
            [105, 360],
            [155, 165],
            [435, 130],
            [715, 165],
            [765, 360],
            [715, 565],
            [435, 595],
        ],
    },
    {
        "name": "2 · Club Circuit",
        "difficulty": "Moderate",
        "half_width": 46.0,
        "ctrl": [
            [125, 570],
            [95,  360],
            [150, 150],
            [355, 145],
            [465, 250],
            [635, 155],
            [760, 255],
            [765, 470],
            [655, 585],
            [385, 585],
        ],
    },
    {
        "name": "3 · Classic GP",
        "difficulty": "Medium",
        "half_width": 44.0,
        "ctrl": [
            [115, 575],
            [82,  365],
            [135, 145],
            [270, 145],
            [385, 345],
            [505, 345],
            [615, 148],
            [745, 175],
            [785, 385],
            [725, 575],
            [425, 592],
        ],
    },
    {
        "name": "4 · Chicane Twist",
        "difficulty": "Hard",
        "half_width": 40.0,
        "ctrl": [
            [110, 565],
            [90,  340],
            [165, 145],
            [315, 185],
            [405, 375],
            [525, 225],
            [665, 135],
            [775, 255],
            [680, 405],
            [775, 555],
            [565, 600],
            [325, 555],
        ],
    },
    {
        "name": "5 · Pro Hairpins",
        "difficulty": "Expert",
        "half_width": 36.0,
        "ctrl": [
            [105, 575],
            [85,  375],
            [145, 135],
            [275, 135],
            [315, 355],
            [435, 395],
            [485, 155],
            [625, 135],
            [770, 215],
            [655, 365],
            [775, 525],
            [625, 605],
            [445, 515],
            [275, 605],
        ],
    },
]


class CircuitTrack:
    def __init__(self, width=870, height=720, half_width=44.0, preset_idx=2):
        self.width = width
        self.height = height
        self._obs_rng = np.random.default_rng()
        self.obstacles_enabled = False
        self.obstacle_specs = []
        self.obstacles = []
        self._grids_ready = False

        self.set_preset(preset_idx)

    def set_preset(self, preset_idx: int):
        self.preset_idx = int(preset_idx) % len(MAP_PRESETS)
        preset = MAP_PRESETS[self.preset_idx]
        self.half_width = float(preset["half_width"])
        self.default_ctrl = np.array(preset["ctrl"], dtype=float)
        self.control_pts = self.default_ctrl.copy()
        self.recompute_geometry(randomize_obs=True)

    def reset_control_points(self):
        self.control_pts = self.default_ctrl.copy()
        self.recompute_geometry(randomize_obs=True)

    def randomize_obstacles(self, count=4):
        """Place obstacles at random well-spaced positions along the current track."""
        min_idx = int(self.n_pts * 0.12)
        max_idx = int(self.n_pts * 0.90)
        min_sep = max(25, (max_idx - min_idx) // (count + 2))
        chosen = []
        for _ in range(100):
            if len(chosen) >= count:
                break
            cand = int(self._obs_rng.integers(min_idx, max_idx))
            if all(abs(cand - c) >= min_sep for c in chosen):
                chosen.append(cand)
        if len(chosen) < count:
            chosen = [int(v) for v in np.linspace(min_idx, max_idx, count)]
        chosen.sort()

        self.obstacle_specs = []
        for idx in chosen:
            side = 1.0 if self._obs_rng.random() < 0.5 else -1.0
            lat_ratio = side * float(self._obs_rng.uniform(0.26, 0.50))
            rad = float(self._obs_rng.uniform(11.0, 15.0))
            self.obstacle_specs.append((idx, lat_ratio, rad))
        self._sync_obstacles_from_specs()

    def _sync_obstacles_from_specs(self):
        self.obstacles = []
        for idx, lat_ratio, rad in self.obstacle_specs:
            idx = int(idx) % self.n_pts
            pos = self.centerline[idx] + self.normals[idx] * (lat_ratio * self.half_width)
            self.obstacles.append((float(pos[0]), float(pos[1]), float(rad)))
        if self._grids_ready:
            self.rebuild_obstacle_mask()

    def recompute_geometry(self, randomize_obs=False):
        self.centerline = catmull_rom_closed(self.control_pts, samples_per_seg=45)
        self.n_pts = len(self.centerline)

        diffs = np.roll(self.centerline, -1, axis=0) - np.roll(self.centerline, 1, axis=0)
        norms = np.maximum(1e-6, np.linalg.norm(diffs, axis=1, keepdims=True))
        self.tangents = diffs / norms
        self.normals = np.column_stack([-self.tangents[:, 1], self.tangents[:, 0]])

        self.left_edge = self.centerline + self.normals * self.half_width
        self.right_edge = self.centerline - self.normals * self.half_width

        seg_lens = np.linalg.norm(np.roll(self.centerline, -1, axis=0) - self.centerline, axis=1)
        self.cum_len = np.concatenate([[0.0], np.cumsum(seg_lens[:-1])])
        self.total_len = float(np.sum(seg_lens))

        self.start_idx = 0
        self.start_pos = self.centerline[self.start_idx].copy()
        self.start_angle = float(np.arctan2(self.tangents[self.start_idx, 1], self.tangents[self.start_idx, 0]))

        if randomize_obs or not self.obstacle_specs:
            self.randomize_obstacles()
        else:
            self._sync_obstacles_from_specs()
        self._grids_ready = False

    def _build_lookup_grids(self):
        # Compute distance to nearest centerline point and nearest centerline index for every pixel
        ys, xs = np.mgrid[0:self.height, 0:self.width]
        grid_pts = np.stack([xs, ys], axis=-1).reshape(-1, 2).astype(np.float32)
        cl = self.centerline.astype(np.float32)

        try:
            from scipy.spatial import cKDTree

            dists, idxs = cKDTree(cl).query(grid_pts)
            self.dist_grid = dists.astype(np.float32).reshape(self.height, self.width)
            self.idx_grid = idxs.astype(np.int32).reshape(self.height, self.width)
        except ImportError:
            cl2 = np.sum(cl * cl, axis=1)[None, :]
            min_d2 = np.empty(grid_pts.shape[0], dtype=np.float32)
            nearest_idx = np.empty(grid_pts.shape[0], dtype=np.int32)
            chunk = 65536
            for start in range(0, grid_pts.shape[0], chunk):
                end = min(start + chunk, grid_pts.shape[0])
                sub = grid_pts[start:end]
                d2 = np.sum(sub * sub, axis=1)[:, None] + cl2 - 2.0 * (sub @ cl.T)
                idx = np.argmin(d2, axis=1)
                min_d2[start:end] = np.maximum(0.0, d2[np.arange(end - start), idx])
                nearest_idx[start:end] = idx
            self.dist_grid = np.sqrt(min_d2).reshape(self.height, self.width)
            self.idx_grid = nearest_idx.reshape(self.height, self.width)

        self.lap_frac_grid = (self.cum_len[self.idx_grid] / self.total_len).astype(np.float32)

        self.base_wall_mask = self.dist_grid > self.half_width
        self.rebuild_obstacle_mask()

    def rebuild_obstacle_mask(self):
        if not hasattr(self, "base_wall_mask"):
            self._grids_ready = False
            return
        self.obs_wall_mask = self.base_wall_mask.copy()
        for (ox, oy, orad) in self.obstacles:
            x0 = max(0, int(math.floor(ox - orad)))
            x1 = min(self.width, int(math.ceil(ox + orad)) + 1)
            y0 = max(0, int(math.floor(oy - orad)))
            y1 = min(self.height, int(math.ceil(oy + orad)) + 1)
            if x1 > x0 and y1 > y0:
                by, bx = np.ogrid[y0:y1, x0:x1]
                self.obs_wall_mask[y0:y1, x0:x1] |= ((bx - ox) ** 2 + (by - oy) ** 2 <= orad ** 2)

    @property
    def wall_mask(self):
        if not self._grids_ready:
            self._build_lookup_grids()
            self._grids_ready = True
        return self.obs_wall_mask if self.obstacles_enabled else self.base_wall_mask


# ---------------------------------------------------------------------------
# Multilayer Perceptron ("The Leader's Brain": 6 -> 6 -> 2)
# ---------------------------------------------------------------------------
class MLPBrain:
    def __init__(self, rng, weights=None):
        if weights is None:
            self.w1 = rng.normal(0.0, 0.75, size=(6, 6)).astype(np.float32)
            self.b1 = rng.normal(0.0, 0.20, size=(6,)).astype(np.float32)
            self.w2 = rng.normal(0.0, 0.75, size=(6, 2)).astype(np.float32)
            self.b2 = rng.normal(0.0, 0.20, size=(2,)).astype(np.float32)
        else:
            self.w1, self.b1, self.w2, self.b2 = [w.copy() for w in weights]

    def forward(self, x):
        # Lecture 3: Weighted sum + non-linear activation function
        h = np.tanh(x @ self.w1 + self.b1)
        out = np.tanh(h @ self.w2 + self.b2)
        return h, out

    def clone(self):
        return MLPBrain(None, [self.w1, self.b1, self.w2, self.b2])

    def mutated(self, rng, sigma=0.22):
        # Mutate weights with sparse + Gaussian perturbations
        m_w1 = (rng.random(self.w1.shape) < 0.75).astype(np.float32)
        m_w2 = (rng.random(self.w2.shape) < 0.75).astype(np.float32)
        return MLPBrain(None, [
            self.w1 + m_w1 * rng.normal(0.0, sigma, self.w1.shape).astype(np.float32),
            self.b1 + rng.normal(0.0, sigma * 0.6, self.b1.shape).astype(np.float32),
            self.w2 + m_w2 * rng.normal(0.0, sigma, self.w2.shape).astype(np.float32),
            self.b2 + rng.normal(0.0, sigma * 0.6, self.b2.shape).astype(np.float32),
        ])


# ---------------------------------------------------------------------------
# Population & Simulation Engine (60 Cars Racing Simultaneously)
# ---------------------------------------------------------------------------
class NeuroRacersSim:
    def __init__(self, track: CircuitTrack, pop_size=60, max_generations=30, seed=1):
        self.track = track
        self.pop_size = pop_size
        self.max_generations = max_generations
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        # 5 LIDAR sensor angles relative to heading: Left side, Front left, Ahead, Front right, Right side
        self.sensor_angles = np.deg2rad([-68.0, -30.0, 0.0, 30.0, 68.0]).astype(np.float32)
        self.max_ray_dist = 165.0
        self.ray_steps = np.arange(6.0, self.max_ray_dist + 1.0, 5.0, dtype=np.float32)

        self.dt = 1.0 / 30.0
        self.max_gen_time = 30.0
        self.elite_count = 6

        self.brains = [MLPBrain(self.rng) for _ in range(self.pop_size)]
        self.generation = 1
        self.best_history = []
        self.mean_history = []
        self.peak_laps = 0.0
        self.lap_record = None
        self.prev_best_trail = []

        self.reset_generation(first=True)

    def new_seed(self):
        self.seed += 1
        self.rng = np.random.default_rng(self.seed)
        self.brains = [MLPBrain(self.rng) for _ in range(self.pop_size)]
        self.generation = 1
        self.best_history = []
        self.mean_history = []
        self.peak_laps = 0.0
        self.lap_record = None
        self.prev_best_trail = []
        self.reset_generation(first=True)

    def reset_generation(self, first=False):
        self.gen_time = 0.0
        self.x = np.full(self.pop_size, self.track.start_pos[0], dtype=np.float32)
        self.y = np.full(self.pop_size, self.track.start_pos[1], dtype=np.float32)
        self.theta = np.full(self.pop_size, self.track.start_angle, dtype=np.float32)
        self.speed = np.full(self.pop_size, 60.0, dtype=np.float32)

        self.alive = np.ones(self.pop_size, dtype=bool)
        self.is_elite = np.zeros(self.pop_size, dtype=bool)
        if not first:
            self.is_elite[: self.elite_count] = True

        self.prev_frac = np.zeros(self.pop_size, dtype=np.float32)
        self.laps_progress = np.zeros(self.pop_size, dtype=np.float32)
        self.best_car_laps = np.zeros(self.pop_size, dtype=np.float32)
        self.stall_timer = np.zeros(self.pop_size, dtype=np.float32)
        self.first_lap_time = np.full(self.pop_size, np.nan, dtype=np.float32)

        # Store trajectories for ghost trail of best car
        self.trails = [[(float(self.x[i]), float(self.y[i]))] for i in range(self.pop_size)]

        # Latest telemetry for Leader Brain visualization
        self.leader_idx = 0
        self.leader_inputs = np.zeros(6, dtype=np.float32)
        self.leader_hidden = np.zeros(6, dtype=np.float32)
        self.leader_outputs = np.zeros(2, dtype=np.float32)
        self.leader_ray_hits = []
        self._update_sensors_and_leader()

    def _cast_all_rays(self):
        # Vectorized raycasting across all N cars x 5 rays x R steps
        N = self.pop_size
        ray_angles = self.theta[:, None] + self.sensor_angles[None, :]  # (N, 5)
        cos_a = np.cos(ray_angles)[:, :, None]  # (N, 5, 1)
        sin_a = np.sin(ray_angles)[:, :, None]  # (N, 5, 1)

        rx = np.clip((self.x[:, None, None] + cos_a * self.ray_steps[None, None, :]).astype(np.int32), 0, self.track.width - 1)
        ry = np.clip((self.y[:, None, None] + sin_a * self.ray_steps[None, None, :]).astype(np.int32), 0, self.track.height - 1)

        hits = self.track.wall_mask[ry, rx]  # (N, 5, R) bool
        any_hit = np.any(hits, axis=2)
        first_hit_idx = np.argmax(hits, axis=2)
        dists = np.where(any_hit, self.ray_steps[first_hit_idx], self.max_ray_dist)
        return dists.astype(np.float32)

    def _update_sensors_and_leader(self):
        dists = self._cast_all_rays()
        # Pick leader: prioritize alive cars by lap progress; if all crashed, highest overall progress
        if np.any(self.alive):
            masked_prog = np.where(self.alive, self.laps_progress, -1e9)
            self.leader_idx = int(np.argmax(masked_prog))
        else:
            self.leader_idx = int(np.argmax(self.laps_progress))

        li = self.leader_idx
        inp = np.concatenate([dists[li] / self.max_ray_dist, [self.speed[li] / 245.0]]).astype(np.float32)
        h, out = self.brains[li].forward(inp)
        self.leader_inputs = inp
        self.leader_hidden = h
        self.leader_outputs = out

        # Compute exact hit points for leader's 5 LIDAR beams
        self.leader_ray_hits = []
        for r_i, ang in enumerate(self.sensor_angles):
            ra = float(self.theta[li] + ang)
            d = float(dists[li, r_i])
            hx = float(self.x[li] + d * np.cos(ra))
            hy = float(self.y[li] + d * np.sin(ra))
            self.leader_ray_hits.append((hx, hy, d < self.max_ray_dist * 0.96))
        return dists

    def step(self, update_leader=True):
        if not np.any(self.alive) or self.gen_time >= self.max_gen_time:
            self._evolve_next_generation()
            return

        dists = self._cast_all_rays()
        self.gen_time += self.dt

        for i in range(self.pop_size):
            if not self.alive[i]:
                continue

            # Scaled feature vector (Lecture 1) -> MLP Forward Pass (Lecture 3)
            inp = np.concatenate([dists[i] / self.max_ray_dist, [self.speed[i] / 245.0]]).astype(np.float32)
            _, out = self.brains[i].forward(inp)

            steer = float(out[0]) * 2.0
            pedal = float(out[1])  # > 0 throttle, < 0 brake

            accel = 90.0 if pedal >= 0 else 120.0
            self.speed[i] = float(np.clip(self.speed[i] + pedal * accel * self.dt, 25.0, 140.0))
            self.theta[i] += steer * self.dt * 0.6
            self.x[i] += self.speed[i] * np.cos(self.theta[i]) * self.dt
            self.y[i] += self.speed[i] * np.sin(self.theta[i]) * self.dt

            ix = int(np.clip(self.x[i], 0, self.track.width - 1))
            iy = int(np.clip(self.y[i], 0, self.track.height - 1))

            if self.track.wall_mask[iy, ix]:
                self.alive[i] = False
                continue

            frac = float(self.track.lap_frac_grid[iy, ix])
            delta = frac - float(self.prev_frac[i])
            if delta < -0.5:
                delta += 1.0
            elif delta > 0.5:
                delta -= 1.0

            self.laps_progress[i] += delta
            self.prev_frac[i] = frac
            if self.laps_progress[i] > self.best_car_laps[i]:
                self.best_car_laps[i] = self.laps_progress[i]

            # Record first full lap completion time!
            if self.laps_progress[i] >= 1.0 and np.isnan(self.first_lap_time[i]):
                self.first_lap_time[i] = self.gen_time
                if self.lap_record is None or self.gen_time < self.lap_record:
                    self.lap_record = float(self.gen_time)

            # Stall detection
            if delta < 0.0005:
                self.stall_timer[i] += self.dt
                if self.stall_timer[i] > 1.6:
                    self.alive[i] = False
            else:
                self.stall_timer[i] = 0.0

            if len(self.trails[i]) == 0 or math.hypot(self.x[i] - self.trails[i][-1][0], self.y[i] - self.trails[i][-1][1]) > 5.0:
                self.trails[i].append((float(self.x[i]), float(self.y[i])))

        if update_leader:
            self._update_sensors_and_leader()

    def _evolve_next_generation(self):
        fitness = np.maximum(0.0, self.best_car_laps)
        order = np.argsort(fitness)[::-1]
        best_idx = int(order[0])
        best_fit = float(fitness[best_idx])
        mean_fit = float(np.mean(fitness))

        self.best_history.append(best_fit)
        self.mean_history.append(mean_fit)
        if best_fit > self.peak_laps:
            self.peak_laps = best_fit
        self.prev_best_trail = list(self.trails[best_idx])

        # Elitism: keep top brains unchanged, mutate offspring from top performers
        elites = [self.brains[int(idx)].clone() for idx in order[: self.elite_count]]
        new_brains = [e.clone() for e in elites]

        # Adaptive mutation scale as performance improves
        sigma = max(0.09, 0.24 * (0.96 ** self.generation))
        while len(new_brains) < self.pop_size:
            parent_rank = int(self.rng.integers(0, self.elite_count))
            new_brains.append(elites[parent_rank].mutated(self.rng, sigma=sigma))

        self.brains = new_brains
        self.generation += 1
        self.reset_generation(first=False)


# ---------------------------------------------------------------------------
# Pygame Renderer & Interactive Dashboard (Native Crisp + 2x Supersampling)
# ---------------------------------------------------------------------------
def draw_rounded_card(surface, rect, bg=CARD_BG, border=CARD_BORDER, radius=10, shadow=True):
    if shadow:
        sh_rect = rect.move(0, 2)
        pygame.draw.rect(surface, CARD_SHADOW, sh_rect, border_radius=radius)
    pygame.draw.rect(surface, bg, rect, border_radius=radius)
    pygame.draw.rect(surface, border, rect, width=1, border_radius=radius)


def draw_aa_circle(surface, color, center, radius, border_color=None, border_width=1):
    cx, cy = int(round(center[0])), int(round(center[1]))
    r = max(1, int(round(radius)))
    pygame.gfxdraw.filled_circle(surface, cx, cy, r, color)
    pygame.gfxdraw.aacircle(surface, cx, cy, r, border_color if border_color is not None else color)
    if border_color is not None and border_width > 1:
        pygame.gfxdraw.aacircle(surface, cx, cy, max(1, r - 1), border_color)


def draw_aa_line(surface, color, p1, p2, width=1):
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    if width <= 1.2:
        pygame.draw.aaline(surface, color, (x1, y1), (x2, y2))
        return
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length < 1e-4:
        return
    hw = width * 0.5
    nx, ny = -dy / length * hw, dx / length * hw
    pts = [
        (int(round(x1 + nx)), int(round(y1 + ny))),
        (int(round(x2 + nx)), int(round(y2 + ny))),
        (int(round(x2 - nx)), int(round(y2 - ny))),
        (int(round(x1 - nx)), int(round(y1 - ny))),
    ]
    pygame.gfxdraw.filled_polygon(surface, pts, color)
    pygame.gfxdraw.aapolygon(surface, pts, color)


def draw_aa_lines(surface, color, points, width=2):
    for i in range(len(points) - 1):
        draw_aa_line(surface, color, points[i], points[i + 1], width=width)


def build_track_surface(track: CircuitTrack, vp_w: int, vp_h: int, scale: float, offset_x: float, offset_y: float):
    """Pre-render the static track at 2x supersampling and downsample for smooth AA curves."""
    ss = 2
    hi_w, hi_h = max(2, vp_w * ss), max(2, vp_h * ss)
    hi = pygame.Surface((hi_w, hi_h))
    hi.fill(BG_DARK)

    def to_hi(pt):
        return ((offset_x + float(pt[0]) * scale) * ss, (offset_y + float(pt[1]) * scale) * ss)

    n = track.n_pts
    shoulder_pad = 4.0

    # 1. Outer shoulder / curb
    for i in range(n):
        j = (i + 1) % n
        quad_edge = [
            to_hi(track.left_edge[i] + track.normals[i] * shoulder_pad),
            to_hi(track.right_edge[i] - track.normals[i] * shoulder_pad),
            to_hi(track.right_edge[j] - track.normals[j] * shoulder_pad),
            to_hi(track.left_edge[j] + track.normals[j] * shoulder_pad),
        ]
        pygame.draw.polygon(hi, ROAD_EDGE, quad_edge)

    # 2. Inner asphalt road fill
    for i in range(n):
        j = (i + 1) % n
        quad_road = [
            to_hi(track.left_edge[i]),
            to_hi(track.right_edge[i]),
            to_hi(track.right_edge[j]),
            to_hi(track.left_edge[j]),
        ]
        pygame.draw.polygon(hi, ROAD_FILL, quad_road)

    # 3. Crisp continuous outer/inner road edge strokes
    left_pts = [to_hi(p) for p in track.left_edge]
    right_pts = [to_hi(p) for p in track.right_edge]
    pygame.draw.lines(hi, ROAD_STROKE, True, left_pts, max(2, int(round(1.5 * scale * ss))))
    pygame.draw.lines(hi, ROAD_STROKE, True, right_pts, max(2, int(round(1.5 * scale * ss))))

    # 4. Dashed center line
    dash_w = max(2, int(round(1.8 * scale * ss)))
    for i in range(0, n, 6):
        j = (i + 3) % n
        pygame.draw.line(hi, CENTER_LINE, to_hi(track.centerline[i]), to_hi(track.centerline[j]), dash_w)

    # 5. Checkered Start/Finish Line just behind start position
    finish_idx = (track.start_idx - 5) % n
    p_left = track.left_edge[finish_idx]
    p_right = track.right_edge[finish_idx]
    t_vec = track.tangents[finish_idx]
    squares = 8
    for row in range(2):
        for col in range(squares):
            u0 = col / squares
            u1 = (col + 1) / squares
            a0 = p_left * (1 - u0) + p_right * u0 + t_vec * (row * 6.0)
            a1 = p_left * (1 - u1) + p_right * u1 + t_vec * (row * 6.0)
            b1 = a1 + t_vec * 6.0
            b0 = a0 + t_vec * 6.0
            chk_col = FINISH_LIGHT if (row + col) % 2 == 0 else FINISH_DARK
            pygame.draw.polygon(hi, chk_col, [to_hi(a0), to_hi(a1), to_hi(b1), to_hi(b0)])

    return pygame.transform.smoothscale(hi, (vp_w, vp_h))


def draw_car(surface, x, y, theta, scale, offset_x, offset_y, fill_color, outline_color=None, halo=False):
    sx = offset_x + float(x) * scale
    sy = offset_y + float(y) * scale
    if halo:
        hr = max(10, int(round(16 * scale)))
        draw_aa_circle(surface, GOLD_HALO_FILL, (sx, sy), hr, border_color=GOLD, border_width=2)

    L = 7.5 * scale
    W = 4.0 * scale
    ca, sa = math.cos(theta), math.sin(theta)
    corners = [
        (int(round(sx + L * ca - W * sa)), int(round(sy + L * sa + W * ca))),
        (int(round(sx + L * ca + W * sa)), int(round(sy + L * sa - W * ca))),
        (int(round(sx - L * ca + W * sa)), int(round(sy - L * sa - W * ca))),
        (int(round(sx - L * ca - W * sa)), int(round(sy - L * sa + W * ca))),
    ]
    pygame.gfxdraw.filled_polygon(surface, corners, fill_color)
    pygame.gfxdraw.aapolygon(surface, corners, outline_color if outline_color is not None else fill_color)


def compute_layout(win_w, win_h, track: CircuitTrack):
    """Compute responsive layout rects and track viewport transform for any window size."""
    w = max(960, win_w)
    h = max(620, win_h)

    sidebar_w = max(460, min(600, int(w * 0.37)))
    vp_w = max(260, w - sidebar_w)
    legend_h = 42
    vp_h = max(220, h - legend_h)

    pad = 20.0
    scale = min((vp_w - 2 * pad) / track.width, (vp_h - 2 * pad) / track.height)
    scale = max(0.25, scale)
    offset_x = (vp_w - track.width * scale) * 0.5
    offset_y = (vp_h - track.height * scale) * 0.5

    sx0 = w - sidebar_w
    spad = 22
    inner_w = sidebar_w - 2 * spad

    # Compact header (y=14..50) + 2x2 KPI cards
    kpi_y = 58
    kpi_h = 56
    kpi_gap = 10
    card_w = (inner_w - kpi_gap) // 2

    chart_label_y = kpi_y + 2 * kpi_h + 18
    chart_y = chart_label_y + 22
    btn_h = 44
    btn_y = h - btn_h - 18
    avail_mid = max(320, btn_y - chart_y - 44)
    chart_h = max(135, min(200, int(avail_mid * 0.37)))

    brain_label_y = chart_y + chart_h + 16
    brain_y = brain_label_y + 22
    brain_h = max(220, btn_y - brain_y - 16)

    # Bottom control bar: Speed slider + Pause + New seed
    btn_gap = 8
    btn_specs = [("Speed slider", 0.52), ("Pause", 0.22), ("New seed", 0.26)]
    usable_w = inner_w - btn_gap * (len(btn_specs) - 1)
    buttons = {}
    bx = sx0 + spad
    for idx, (name, frac) in enumerate(btn_specs):
        bw = int(usable_w * frac) if idx < len(btn_specs) - 1 else (sx0 + spad + inner_w - bx)
        buttons[name] = pygame.Rect(bx, btn_y, bw, btn_h)
        bx += bw + btn_gap

    buttons["Obstacles"] = pygame.Rect(vp_w - 146, 16, 130, 34)
    buttons["Reset track"] = pygame.Rect(vp_w - 262, 16, 108, 34)
    buttons["Map dropdown"] = pygame.Rect(18, 16, 200, 34)

    map_menu_rect = pygame.Rect(18, 54, 224, len(MAP_PRESETS) * 34 + 8)

    modal_w = min(540, w - 60)
    modal_h = min(430, h - 60)
    modal_rect = pygame.Rect((w - modal_w) // 2, (h - modal_h) // 2, modal_w, modal_h)
    modal_close = pygame.Rect(modal_rect.right - 40, modal_rect.y + 14, 26, 26)
    modal_cont = pygame.Rect(modal_rect.x + 24, modal_rect.bottom - 58, (modal_w - 60) // 2, 40)
    modal_new = pygame.Rect(modal_cont.right + 12, modal_rect.bottom - 58, modal_w - 60 - modal_cont.w, 40)

    return {
        "w": w,
        "h": h,
        "sidebar_w": sidebar_w,
        "sx0": sx0,
        "spad": spad,
        "inner_w": inner_w,
        "vp_w": vp_w,
        "vp_h": vp_h,
        "scale": scale,
        "offset_x": offset_x,
        "offset_y": offset_y,
        "map_menu_rect": map_menu_rect,
        "modal_rect": modal_rect,
        "modal_close": modal_close,
        "modal_cont": modal_cont,
        "modal_new": modal_new,
        "kpi_cards": [
            pygame.Rect(sx0 + spad, kpi_y, card_w, kpi_h),
            pygame.Rect(sx0 + spad + card_w + kpi_gap, kpi_y, inner_w - card_w - kpi_gap, kpi_h),
            pygame.Rect(sx0 + spad, kpi_y + kpi_h + kpi_gap, card_w, kpi_h),
            pygame.Rect(sx0 + spad + card_w + kpi_gap, kpi_y + kpi_h + kpi_gap, inner_w - card_w - kpi_gap, kpi_h),
        ],
        "chart_label_y": chart_label_y,
        "chart_rect": pygame.Rect(sx0 + spad, chart_y, inner_w, chart_h),
        "brain_label_y": brain_label_y,
        "brain_rect": pygame.Rect(sx0 + spad, brain_y, inner_w, brain_h),
        "buttons": buttons,
    }


def main():
    pygame.init()
    info = pygame.display.Info()
    init_w = min(1400, max(1080, info.current_w - 80)) if info.current_w > 0 else 1360
    init_h = min(820, max(680, info.current_h - 90)) if info.current_h > 0 else 780

    window = pygame.display.set_mode((init_w, init_h), pygame.RESIZABLE)
    window_w, window_h = window.get_size()
    saved_windowed_size = (window_w, window_h)
    fullscreen = False
    pygame.display.set_caption("Neuro Racers — Neural Network & Evolutionary Lap Optimizer")
    clock = pygame.time.Clock()

    # Fonts with safe fallback
    def make_font(size, bold=False):
        for name in ["Inter", "Segoe UI", "DejaVu Sans", "Arial"]:
            f = pygame.font.SysFont(name, size, bold=bold)
            if f:
                return f
        return pygame.font.Font(None, size)

    f_title = make_font(26, bold=True)
    f_label = make_font(13, bold=True)
    f_metric = make_font(22, bold=True)
    f_body = make_font(13, bold=False)
    f_tiny = make_font(12, bold=False)

    track = CircuitTrack(width=870, height=720, half_width=44.0)
    sim = NeuroRacersSim(track, pop_size=60, max_generations=30, seed=1)

    speed_mult = 1
    paused = True

    layout = compute_layout(window_w, window_h, track)
    track_cache = build_track_surface(
        track, layout["vp_w"], layout["vp_h"], layout["scale"], layout["offset_x"], layout["offset_y"]
    )
    cached_vp_size = (layout["vp_w"], layout["vp_h"])

    def refresh_layout(new_w, new_h):
        nonlocal window_w, window_h, layout, track_cache, cached_vp_size
        window_w, window_h = new_w, new_h
        layout = compute_layout(window_w, window_h, track)
        vp_size = (layout["vp_w"], layout["vp_h"])
        if vp_size != cached_vp_size:
            track_cache = build_track_surface(
                track, layout["vp_w"], layout["vp_h"], layout["scale"], layout["offset_x"], layout["offset_y"]
            )
            cached_vp_size = vp_size

    dragging_ctrl_idx = None
    hover_ctrl_idx = None
    dragging_obs_idx = None
    hover_obs_idx = None
    dragging_speed = False
    map_dropdown_open = False
    hover_map_idx = None
    show_results = False
    results_dismissed = False
    SPEED_MIN, SPEED_MAX = 1, 20

    def slider_track_bounds(s_rect):
        return s_rect.x + 14, s_rect.right - 14

    def update_speed_from_mouse(mx):
        nonlocal speed_mult
        x0, x1 = slider_track_bounds(layout["buttons"]["Speed slider"])
        t = max(0.0, min(1.0, (mx - x0) / max(1.0, float(x1 - x0))))
        speed_mult = int(round(SPEED_MIN + t * (SPEED_MAX - SPEED_MIN)))

    def find_ctrl_node(mx, my):
        scale_c = layout["scale"]
        ox_c, oy_c = layout["offset_x"], layout["offset_y"]
        best_i, best_d = None, 18.0
        for idx_c, (cx_t, cy_t) in enumerate(track.control_pts):
            sx_c = ox_c + cx_t * scale_c
            sy_c = oy_c + cy_t * scale_c
            d = math.hypot(mx - sx_c, my - sy_c)
            if d < best_d:
                best_d = d
                best_i = idx_c
        return best_i

    def find_obs_node(mx, my):
        if not track.obstacles_enabled:
            return None
        scale_c = layout["scale"]
        ox_c, oy_c = layout["offset_x"], layout["offset_y"]
        best_i, best_d = None, 1e9
        for idx_o, (obx, oby, orad) in enumerate(track.obstacles):
            sx_o = ox_c + obx * scale_c
            sy_o = oy_c + oby * scale_c
            hit_r = max(16.0, orad * scale_c + 5.0)
            d = math.hypot(mx - sx_o, my - sy_o)
            if d <= hit_r and d < best_d:
                best_d = d
                best_i = idx_o
        return best_i

    def start_fresh_run():
        nonlocal show_results, results_dismissed
        show_results = False
        results_dismissed = False
        if track.obstacles_enabled:
            track.randomize_obstacles()
        sim.new_seed()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    if show_results:
                        show_results = False
                        results_dismissed = True
                    elif map_dropdown_open:
                        map_dropdown_open = False
                    else:
                        running = False
                elif event.key == pygame.K_f:
                    fullscreen = not fullscreen
                    if fullscreen:
                        saved_windowed_size = (window_w, window_h)
                        window = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
                    else:
                        window = pygame.display.set_mode(saved_windowed_size, pygame.RESIZABLE)
                    nw, nh = window.get_size()
                    refresh_layout(nw, nh)
                elif event.key == pygame.K_SPACE:
                    if show_results:
                        show_results = False
                        results_dismissed = True
                        paused = False
                    else:
                        paused = not paused
                elif event.key == pygame.K_1:
                    speed_mult = 1
                elif event.key == pygame.K_2:
                    speed_mult = 4
                elif event.key == pygame.K_3:
                    speed_mult = 16
                elif event.key == pygame.K_9:
                    speed_mult = 250
                elif event.key == pygame.K_r:
                    start_fresh_run()
                elif event.key == pygame.K_o:
                    track.obstacles_enabled = not track.obstacles_enabled
                    if track.obstacles_enabled:
                        track.randomize_obstacles()
                    sim.reset_generation(first=False)
            elif event.type in (pygame.VIDEORESIZE, pygame.WINDOWSIZECHANGED, pygame.WINDOWRESIZED) and not fullscreen:
                window = pygame.display.get_surface()
                nw, nh = window.get_size()
                if (nw, nh) != (window_w, window_h):
                    refresh_layout(nw, nh)
            elif event.type == pygame.MOUSEMOTION:
                mx, my = event.pos
                if map_dropdown_open and layout["map_menu_rect"].collidepoint(mx, my):
                    rel_y = my - (layout["map_menu_rect"].y + 4)
                    idx_m = int(rel_y // 34)
                    hover_map_idx = idx_m if 0 <= idx_m < len(MAP_PRESETS) else None
                else:
                    hover_map_idx = None

                if dragging_speed:
                    update_speed_from_mouse(mx)
                elif dragging_obs_idx is not None:
                    tx = (mx - layout["offset_x"]) / layout["scale"]
                    ty = (my - layout["offset_y"]) / layout["scale"]
                    tx = float(np.clip(tx, 20.0, track.width - 20.0))
                    ty = float(np.clip(ty, 20.0, track.height - 20.0))
                    _, _, orad = track.obstacles[dragging_obs_idx]
                    track.obstacles[dragging_obs_idx] = (tx, ty, orad)
                elif dragging_ctrl_idx is not None:
                    tx = (mx - layout["offset_x"]) / layout["scale"]
                    ty = (my - layout["offset_y"]) / layout["scale"]
                    tx = float(np.clip(tx, 54.0, track.width - 54.0))
                    ty = float(np.clip(ty, 54.0, track.height - 54.0))
                    track.control_pts[dragging_ctrl_idx] = [tx, ty]
                    track.recompute_geometry(randomize_obs=False)
                    track_cache = build_track_surface(
                        track, layout["vp_w"], layout["vp_h"], layout["scale"], layout["offset_x"], layout["offset_y"]
                    )
                elif mx < layout["vp_w"] and not map_dropdown_open and not show_results:
                    hover_obs_idx = find_obs_node(mx, my)
                    hover_ctrl_idx = None if hover_obs_idx is not None else find_ctrl_node(mx, my)
                else:
                    hover_obs_idx = None
                    hover_ctrl_idx = None
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = event.pos
                buttons = layout["buttons"]

                if show_results:
                    if layout["modal_close"].collidepoint(mx, my) or layout["modal_cont"].collidepoint(mx, my):
                        show_results = False
                        results_dismissed = True
                        paused = False
                    elif layout["modal_new"].collidepoint(mx, my):
                        start_fresh_run()
                        paused = False
                    continue

                if map_dropdown_open:
                    if layout["map_menu_rect"].collidepoint(mx, my):
                        rel_y = my - (layout["map_menu_rect"].y + 4)
                        idx_m = int(rel_y // 34)
                        if 0 <= idx_m < len(MAP_PRESETS):
                            track.set_preset(idx_m)
                            track_cache = build_track_surface(
                                track, layout["vp_w"], layout["vp_h"], layout["scale"], layout["offset_x"], layout["offset_y"]
                            )
                            start_fresh_run()
                        map_dropdown_open = False
                        continue
                    map_dropdown_open = False
                    if buttons["Map dropdown"].collidepoint(mx, my):
                        continue

                if buttons["Map dropdown"].collidepoint(mx, my):
                    map_dropdown_open = not map_dropdown_open
                elif buttons["Speed slider"].collidepoint(mx, my):
                    dragging_speed = True
                    update_speed_from_mouse(mx)
                elif buttons["Pause"].collidepoint(mx, my):
                    paused = not paused
                elif buttons["New seed"].collidepoint(mx, my):
                    start_fresh_run()
                elif buttons["Obstacles"].collidepoint(mx, my):
                    track.obstacles_enabled = not track.obstacles_enabled
                    if track.obstacles_enabled:
                        track.randomize_obstacles()
                    sim.reset_generation(first=False)
                elif buttons["Reset track"].collidepoint(mx, my):
                    track.reset_control_points()
                    track_cache = build_track_surface(
                        track, layout["vp_w"], layout["vp_h"], layout["scale"], layout["offset_x"], layout["offset_y"]
                    )
                    sim.prev_best_trail = []
                    sim.reset_generation(first=False)
                elif mx < layout["vp_w"]:
                    obs_hit = find_obs_node(mx, my)
                    if obs_hit is not None:
                        dragging_obs_idx = obs_hit
                    else:
                        hit_idx = find_ctrl_node(mx, my)
                        if hit_idx is not None:
                            dragging_ctrl_idx = hit_idx
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                dragging_speed = False
                if dragging_obs_idx is not None:
                    dragging_obs_idx = None
                    track.rebuild_obstacle_mask()
                    sim.reset_generation(first=False)
                if dragging_ctrl_idx is not None:
                    dragging_ctrl_idx = None
                    track.randomize_obstacles()
                    sim.prev_best_trail = []
                    sim.reset_generation(first=False)

        if not paused and dragging_ctrl_idx is None and dragging_obs_idx is None and not show_results:
            for step_i in range(speed_mult):
                is_last = step_i == speed_mult - 1
                sim.step(update_leader=is_last)
                if sim.generation > sim.max_generations and not results_dismissed:
                    if not is_last:
                        sim._update_sensors_and_leader()
                    show_results = True
                    paused = True
                    break

        # Render directly onto the native window surface (zero full-screen blur)
        screen = window
        scale = layout["scale"]
        ox = layout["offset_x"]
        oy = layout["offset_y"]
        vp_w = layout["vp_w"]
        sx0 = layout["sx0"]
        spad = layout["spad"]
        inner_w = layout["inner_w"]
        buttons = layout["buttons"]

        def to_scr(x, y):
            return (ox + float(x) * scale, oy + float(y) * scale)

        screen.fill(BG_DARK)

        # -------------------------------------------------------------------
        # Left Panel: Supersampled Track, Ghost Trail, Cars & LIDAR Sensors
        # -------------------------------------------------------------------
        screen.blit(track_cache, (0, 0))

        # Draggable track control nodes (for bending the course)
        for idx_c, (cx_t, cy_t) in enumerate(track.control_pts):
            scx, scy = to_scr(cx_t, cy_t)
            is_active = (idx_c == dragging_ctrl_idx) or (idx_c == hover_ctrl_idx)
            if is_active:
                draw_aa_circle(screen, GOLD_HALO_FILL, (scx, scy), 11, border_color=CYAN, border_width=2)
                draw_aa_circle(screen, CYAN, (scx, scy), 5)
            else:
                draw_aa_circle(screen, CARD_BG, (scx, scy), 5.5, border_color=ROAD_STROKE, border_width=1)

        # Optional chicane obstacles (draggable by hand)
        if track.obstacles_enabled:
            for idx_o, (obx, oby, orad) in enumerate(track.obstacles):
                pos = to_scr(obx, oby)
                r = max(4, orad * scale)
                is_obs_active = (idx_o == dragging_obs_idx) or (idx_o == hover_obs_idx)
                if is_obs_active:
                    draw_aa_circle(screen, GOLD_HALO_FILL, pos, r + 5, border_color=ROSE, border_width=2)
                draw_aa_circle(screen, ROSE, pos, r, border_color=(255, 255, 255), border_width=2)

        # Ghost trail of last generation's best run
        if len(sim.prev_best_trail) >= 2:
            trail_pts = [to_scr(px, py) for (px, py) in sim.prev_best_trail]
            draw_aa_lines(screen, MAGENTA, trail_pts, width=2)

        # Draw crashed cars first (dimmed)
        for i in range(sim.pop_size):
            if not sim.alive[i] and i != sim.leader_idx:
                draw_car(screen, sim.x[i], sim.y[i], sim.theta[i], scale, ox, oy, CRASHED_COLOR)

        # Draw active driving cars
        for i in range(sim.pop_size):
            if sim.alive[i] and i != sim.leader_idx:
                outline = ELITE_OUTLINE if sim.is_elite[i] else None
                draw_car(screen, sim.x[i], sim.y[i], sim.theta[i], scale, ox, oy, CYAN, outline_color=outline)

        # Draw Leader LIDAR beams + Leader Car
        li = sim.leader_idx
        lx_s, ly_s = to_scr(sim.x[li], sim.y[li])
        if sim.alive[li]:
            for (hx, hy, did_hit) in sim.leader_ray_hits:
                hx_s, hy_s = to_scr(hx, hy)
                draw_aa_line(screen, GOLD_DIM, (lx_s, ly_s), (hx_s, hy_s), width=1.2)
                if did_hit:
                    draw_aa_circle(screen, GOLD, (hx_s, hy_s), max(2.5, 3.8 * scale))
            draw_car(
                screen, sim.x[li], sim.y[li], float(sim.theta[li]), scale, ox, oy,
                GOLD, outline_color=TEXT_PRIMARY, halo=True
            )
        else:
            hr = max(9, int(round(14 * scale)))
            draw_aa_circle(screen, GOLD_HALO_FILL, (lx_s, ly_s), hr, border_color=GOLD, border_width=2)
            d_x = 5 * scale
            draw_aa_line(screen, GOLD, (lx_s - d_x, ly_s - d_x), (lx_s + d_x, ly_s + d_x), width=2)
            draw_aa_line(screen, GOLD, (lx_s - d_x, ly_s + d_x), (lx_s + d_x, ly_s - d_x), width=2)
            lbl_out = f_label.render("leader out", True, GOLD)
            screen.blit(lbl_out, (lx_s - lbl_out.get_width() // 2, ly_s - hr - 18))

        # Top-left Map Preset Dropdown
        map_rect = buttons["Map dropdown"]
        draw_rounded_card(screen, map_rect, bg=CARD_BG, border=CYAN if map_dropdown_open else CARD_BORDER, radius=8)
        cur_preset = MAP_PRESETS[track.preset_idx]
        map_lbl = f_label.render(cur_preset["name"], True, TEXT_PRIMARY)
        screen.blit(map_lbl, (map_rect.x + 12, map_rect.centery - map_lbl.get_height() // 2))
        ax, ay = map_rect.right - 16, map_rect.centery
        if map_dropdown_open:
            tri = [(ax - 4, ay + 2), (ax + 4, ay + 2), (ax, ay - 3)]
        else:
            tri = [(ax - 4, ay - 2), (ax + 4, ay - 2), (ax, ay + 3)]
        pygame.gfxdraw.filled_polygon(screen, tri, TEXT_SECONDARY)
        pygame.gfxdraw.aapolygon(screen, tri, TEXT_SECONDARY)

        if vp_w >= 680:
            hint_txt = f_tiny.render("Drag nodes to bend", True, TEXT_SECONDARY)
            screen.blit(hint_txt, (map_rect.right + 12, map_rect.centery - hint_txt.get_height() // 2))

        # Reset track & Obstacles toggle pills in top-right of track area
        rst_rect = buttons["Reset track"]
        draw_rounded_card(screen, rst_rect, bg=CARD_BG, border=CARD_BORDER, radius=8)
        rst_txt = f_label.render("Reset track", True, TEXT_PRIMARY)
        screen.blit(rst_txt, (rst_rect.centerx - rst_txt.get_width() // 2, rst_rect.centery - rst_txt.get_height() // 2))

        obs_rect = buttons["Obstacles"]
        obs_bg = ROSE_BG if track.obstacles_enabled else CARD_BG
        obs_bd = ROSE if track.obstacles_enabled else CARD_BORDER
        obs_fg = ROSE if track.obstacles_enabled else TEXT_PRIMARY
        draw_rounded_card(screen, obs_rect, bg=obs_bg, border=obs_bd, radius=8)
        obs_txt = f_label.render(f"Obstacles: {'ON' if track.obstacles_enabled else 'OFF'}", True, obs_fg)
        screen.blit(obs_txt, (obs_rect.centerx - obs_txt.get_width() // 2, obs_rect.centery - obs_txt.get_height() // 2))

        # Bottom Track Legend & Generation Timer
        leg_items = [
            (GOLD, "leader", "box"),
            (CYAN, "driving", "box"),
            (CRASHED_COLOR, "out", "box"),
            (ELITE_OUTLINE, "elite", "outline"),
            (MAGENTA, "prev best", "line"),
        ]
        timer_surf = f_label.render(f"{sim.gen_time:.1f} / {sim.max_gen_time:.0f} s", True, TEXT_SECONDARY)
        timer_x = vp_w - 18 - timer_surf.get_width()
        ly_leg = layout["h"] - 26
        screen.blit(timer_surf, (timer_x, ly_leg))

        lx_cursor = 18
        for col, text, kind in leg_items:
            t_surf = f_tiny.render(text, True, TEXT_SECONDARY)
            if lx_cursor + 18 + t_surf.get_width() > timer_x - 14:
                break
            if kind == "box":
                pygame.draw.rect(screen, col, (lx_cursor, ly_leg + 3, 12, 7), border_radius=2)
            elif kind == "outline":
                pygame.draw.rect(screen, col, (lx_cursor, ly_leg + 3, 12, 7), width=1, border_radius=2)
            else:
                draw_aa_line(screen, col, (lx_cursor, ly_leg + 6), (lx_cursor + 12, ly_leg + 6), width=2)
            lx_cursor += 17
            screen.blit(t_surf, (lx_cursor, ly_leg))
            lx_cursor += t_surf.get_width() + 14

        # -------------------------------------------------------------------
        # Right Dashboard Panel
        # -------------------------------------------------------------------
        pygame.draw.rect(screen, PANEL_BG, (sx0, 0, layout["sidebar_w"], layout["h"]))
        pygame.draw.line(screen, CARD_BORDER, (sx0, 0), (sx0, layout["h"]), 1)

        screen.blit(f_title.render("Neuro Racers", True, TEXT_PRIMARY), (sx0 + spad, 15))
        seed_surf = f_label.render(f"SEED {sim.seed}", True, TEXT_SECONDARY)
        seed_pill = pygame.Rect(sx0 + spad + inner_w - seed_surf.get_width() - 20, 18, seed_surf.get_width() + 20, 26)
        draw_rounded_card(screen, seed_pill, bg=CARD_BG, border=CARD_BORDER, radius=13, shadow=False)
        screen.blit(seed_surf, (seed_pill.centerx - seed_surf.get_width() // 2, seed_pill.centery - seed_surf.get_height() // 2))

        # 2x2 KPI Cards
        alive_count = int(np.sum(sim.alive))
        best_now = float(np.max(sim.best_car_laps))
        rec_str = f"{sim.lap_record:.1f} s" if sim.lap_record is not None else "—"

        gen_str = (
            f"{sim.max_generations} / {sim.max_generations}"
            if show_results
            else (f"{sim.generation} / {sim.max_generations}" if sim.generation <= sim.max_generations else f"{sim.generation} (cont.)")
        )
        kpi_data = [
            ("GENERATION", gen_str, TEXT_PRIMARY),
            ("ALIVE", f"{alive_count} / {sim.pop_size}", CYAN),
            ("BEST · THIS GEN", f"{best_now:.2f} laps", GOLD),
            ("LAP RECORD", rec_str, TEXT_PRIMARY),
        ]
        for rect, (title, val, val_col) in zip(layout["kpi_cards"], kpi_data):
            draw_rounded_card(screen, rect)
            screen.blit(f_tiny.render(title, True, TEXT_SECONDARY), (rect.x + 14, rect.y + 8))
            screen.blit(f_metric.render(val, True, val_col), (rect.x + 14, rect.y + 25))

        # Fitness by Generation Chart
        screen.blit(f_label.render("FITNESS BY GENERATION", True, TEXT_SECONDARY), (sx0 + spad, layout["chart_label_y"]))
        peak_lbl = f_tiny.render(f"peak {sim.peak_laps:.2f} laps", True, TEXT_SECONDARY)
        screen.blit(peak_lbl, (sx0 + spad + inner_w - peak_lbl.get_width(), layout["chart_label_y"] + 1))

        chart_rect = layout["chart_rect"]
        draw_rounded_card(screen, chart_rect)

        draw_aa_circle(screen, GOLD, (chart_rect.x + 18, chart_rect.y + 17), 5)
        screen.blit(f_body.render("Best per gen", True, TEXT_SECONDARY), (chart_rect.x + 29, chart_rect.y + 9))
        draw_aa_circle(screen, CYAN, (chart_rect.x + 136, chart_rect.y + 17), 5)
        screen.blit(f_body.render("Mean per gen", True, TEXT_SECONDARY), (chart_rect.x + 147, chart_rect.y + 9))

        plot_x0, plot_y0 = chart_rect.x + 46, chart_rect.y + 36
        plot_w, plot_h = chart_rect.w - 64, chart_rect.h - 50
        max_y_val = max(1.0, sim.peak_laps * 1.15, best_now * 1.15)

        for frac_g in [0.0, 0.33, 0.67, 1.0]:
            gy = int(plot_y0 + plot_h * (1.0 - frac_g))
            pygame.draw.line(screen, GRID_LINE, (plot_x0, gy), (plot_x0 + plot_w, gy), 1)
            val_txt = f_tiny.render(f"{max_y_val * frac_g:.2f}", True, TEXT_SECONDARY)
            screen.blit(val_txt, (plot_x0 - val_txt.get_width() - 8, gy - 7))

        b_pts = sim.best_history + [best_now]
        m_pts = sim.mean_history + [float(np.mean(np.maximum(0.0, sim.best_car_laps)))]
        if len(b_pts) >= 2:
            denom = max(1, len(b_pts) - 1)
            poly_best = [
                (plot_x0 + (idx / denom) * plot_w, plot_y0 + plot_h * (1.0 - min(1.0, v / max_y_val)))
                for idx, v in enumerate(b_pts)
            ]
            poly_mean = [
                (plot_x0 + (idx / denom) * plot_w, plot_y0 + plot_h * (1.0 - min(1.0, v / max_y_val)))
                for idx, v in enumerate(m_pts)
            ]
            draw_aa_lines(screen, CYAN, poly_mean, width=2.4)
            draw_aa_lines(screen, GOLD, poly_best, width=2.6)
            draw_aa_circle(screen, GOLD, poly_best[-1], 4.5, border_color=CARD_BG, border_width=1)

        # The Leader's Brain (Live MLP Visualizer: SEES -> THINKS -> DOES)
        screen.blit(f_label.render("THE LEADER'S BRAIN", True, TEXT_SECONDARY), (sx0 + spad, layout["brain_label_y"]))
        status_str = "leader · driving" if sim.alive[li] else "leader · out"
        status_col = CYAN if sim.alive[li] else GOLD
        st_surf = f_label.render(status_str, True, status_col)
        screen.blit(st_surf, (sx0 + spad + inner_w - st_surf.get_width(), layout["brain_label_y"]))

        brain_rect = layout["brain_rect"]
        draw_rounded_card(screen, brain_rect)

        col_in_x = brain_rect.x + int(brain_rect.w * 0.30)
        col_hid_x = brain_rect.x + int(brain_rect.w * 0.56)
        col_out_x = brain_rect.x + int(brain_rect.w * 0.82)

        for hdr, hx in [("SEES", col_in_x), ("THINKS", col_hid_x), ("DOES", col_out_x)]:
            hs = f_label.render(hdr, True, TEXT_MUTED)
            screen.blit(hs, (hx - hs.get_width() // 2, brain_rect.y + 12))

        in_names = ["Left side", "Front left", "Ahead", "Front right", "Right side", "Speed"]
        top_node_y = brain_rect.y + 46
        bot_node_y = brain_rect.bottom - 24
        step_y = (bot_node_y - top_node_y) / 5.0
        in_positions = [(col_in_x, top_node_y + idx * step_y) for idx in range(6)]
        hid_positions = [(col_hid_x, top_node_y + idx * step_y) for idx in range(6)]
        mid_y = (top_node_y + bot_node_y) * 0.5
        out_span = (bot_node_y - top_node_y) * 0.27
        out_positions = [(col_out_x, mid_y - out_span), (col_out_x, mid_y + out_span)]

        brain = sim.brains[li]
        # Draw Input -> Hidden weighted edges
        for i_idx, p1 in enumerate(in_positions):
            for h_idx, p2 in enumerate(hid_positions):
                w = float(brain.w1[i_idx, h_idx])
                signal = abs(w * float(sim.leader_inputs[i_idx]))
                if signal > 0.10:
                    col = CYAN_DIM if w >= 0 else (219, 112, 147)
                    draw_aa_line(screen, col, p1, p2, width=2.4 if signal > 0.45 else 1.2)

        # Draw Hidden -> Output weighted edges
        for h_idx, p1 in enumerate(hid_positions):
            for o_idx, p2 in enumerate(out_positions):
                w = float(brain.w2[h_idx, o_idx])
                signal = abs(w * float(sim.leader_hidden[h_idx]))
                if signal > 0.10:
                    col = CYAN if w >= 0 else MAGENTA
                    draw_aa_line(screen, col, p1, p2, width=2.6 if signal > 0.45 else 1.3)

        # Draw Input nodes & readable labels
        for idx, (nx, ny) in enumerate(in_positions):
            act = float(np.clip(sim.leader_inputs[idx], 0.0, 1.0))
            lbl = f_body.render(in_names[idx], True, TEXT_PRIMARY if act > 0.35 else TEXT_SECONDARY)
            screen.blit(lbl, (nx - lbl.get_width() - 16, ny - lbl.get_height() // 2))
            glow = (int(224 - 190 * act), int(242 - 90 * act), int(254 - 30 * act))
            draw_aa_circle(screen, glow, (nx, ny), 9, border_color=CYAN, border_width=2)

        # Draw Hidden nodes
        for idx, (nx, ny) in enumerate(hid_positions):
            val = float(sim.leader_hidden[idx])
            mag = min(1.0, abs(val))
            col = (
                (int(224 - 190 * mag), int(242 - 95 * mag), int(254 - 30 * mag))
                if val >= 0
                else (int(252 - 30 * mag), int(231 - 150 * mag), int(243 - 100 * mag))
            )
            draw_aa_circle(screen, col, (nx, ny), 9, border_color=TEXT_SECONDARY, border_width=2)

        # Draw Output nodes + live gauge bars
        steer_val = float(sim.leader_outputs[0])
        pedal_val = float(sim.leader_outputs[1])

        def draw_output_gauge(cx, cy, val, title, pos_col, neg_col, label_txt, active):
            bar_w, bar_h = 74, 7
            bx = int(cx - bar_w // 2)
            by = int(cy + 16)
            pygame.draw.rect(screen, GRID_LINE, (bx, by, bar_w, bar_h), border_radius=4)
            mid_x = bx + bar_w // 2
            fill_w = int(abs(val) * (bar_w // 2))
            if fill_w > 0:
                fx = mid_x if val >= 0 else mid_x - fill_w
                pygame.draw.rect(screen, pos_col if val >= 0 else neg_col, (fx, by, fill_w, bar_h), border_radius=4)
            pygame.draw.line(screen, TEXT_MUTED, (mid_x, by - 1), (mid_x, by + bar_h), 1)
            t_lbl = f_label.render(title, True, TEXT_PRIMARY)
            screen.blit(t_lbl, (cx - t_lbl.get_width() // 2, cy - 30))
            d_lbl = f_tiny.render(label_txt, True, GOLD if active else TEXT_MUTED)
            screen.blit(d_lbl, (cx - d_lbl.get_width() // 2, by + 11))

        sx, sy = out_positions[0]
        draw_aa_circle(screen, CYAN if abs(steer_val) > 0.15 else CARD_BG, (sx, sy), 11, border_color=CYAN, border_width=2)
        steer_dir = "< left" if steer_val < -0.12 else ("right >" if steer_val > 0.12 else "center")
        draw_output_gauge(sx, sy, steer_val, "Steering", CYAN, CYAN, steer_dir, abs(steer_val) > 0.12)

        px, py = out_positions[1]
        pedal_col = ROSE if pedal_val < -0.15 else (CYAN if pedal_val > 0.15 else CARD_BG)
        draw_aa_circle(screen, pedal_col, (px, py), 11, border_color=GOLD, border_width=2)
        pedal_txt = "brake" if pedal_val < -0.15 else ("throttle" if pedal_val > 0.15 else "coast")
        draw_output_gauge(px, py, pedal_val, "Pedal", CYAN, ROSE, pedal_txt, abs(pedal_val) > 0.15)

        # Bottom Control Bar: Speed Slider + Pause + New seed
        s_rect = buttons["Speed slider"]
        draw_rounded_card(screen, s_rect, bg=CARD_BG, border=CARD_BORDER, radius=8)
        screen.blit(f_tiny.render("SPEED", True, TEXT_SECONDARY), (s_rect.x + 12, s_rect.y + 6))
        spd_col = GOLD if speed_mult > SPEED_MAX and not paused else (CYAN if not paused else TEXT_SECONDARY)
        spd_lbl = f_label.render(f"{speed_mult}x", True, spd_col)
        screen.blit(spd_lbl, (s_rect.right - spd_lbl.get_width() - 12, s_rect.y + 5))

        sx_a, sx_b = slider_track_bounds(s_rect)
        sy_rail = s_rect.bottom - 13
        pygame.draw.rect(screen, GRID_LINE, (sx_a, sy_rail - 3, sx_b - sx_a, 6), border_radius=3)
        t_spd = max(0.0, min(1.0, (speed_mult - SPEED_MIN) / float(SPEED_MAX - SPEED_MIN)))
        thumb_x = int(round(sx_a + t_spd * (sx_b - sx_a)))
        if thumb_x > sx_a:
            pygame.draw.rect(screen, CYAN, (sx_a, sy_rail - 3, thumb_x - sx_a, 6), border_radius=3)
        draw_aa_circle(screen, CARD_BG, (thumb_x, sy_rail), 7, border_color=CYAN, border_width=2)

        for name in ["Pause", "New seed"]:
            rect = buttons[name]
            active = name == "Pause" and paused
            bg = CYAN if active else CARD_BG
            fg = CARD_BG if active else TEXT_PRIMARY
            bd = CYAN if active else CARD_BORDER
            draw_rounded_card(screen, rect, bg=bg, border=bd, radius=8, shadow=not active)
            txt = f_label.render(name, True, fg)
            screen.blit(txt, (rect.centerx - txt.get_width() // 2, rect.centery - txt.get_height() // 2))

        # Open Map Preset Dropdown Menu (drawn on top of track)
        if map_dropdown_open:
            menu_r = layout["map_menu_rect"]
            draw_rounded_card(screen, menu_r, bg=CARD_BG, border=CARD_BORDER, radius=10)
            for idx_m, preset in enumerate(MAP_PRESETS):
                item_r = pygame.Rect(menu_r.x + 4, menu_r.y + 4 + idx_m * 34, menu_r.w - 8, 32)
                is_sel = idx_m == track.preset_idx
                is_hov = idx_m == hover_map_idx
                if is_sel:
                    pygame.draw.rect(screen, (224, 242, 254), item_r, border_radius=6)
                elif is_hov:
                    pygame.draw.rect(screen, PANEL_BG, item_r, border_radius=6)
                p_lbl = f_body.render(preset["name"], True, CYAN if is_sel else TEXT_PRIMARY)
                d_lbl = f_tiny.render(preset["difficulty"], True, CYAN if is_sel else TEXT_MUTED)
                screen.blit(p_lbl, (item_r.x + 10, item_r.centery - p_lbl.get_height() // 2))
                screen.blit(d_lbl, (item_r.right - d_lbl.get_width() - 10, item_r.centery - d_lbl.get_height() // 2))

        # End-of-Run Results Modal (closable so generations can continue)
        if show_results:
            backdrop = pygame.Surface((layout["w"], layout["h"]), pygame.SRCALPHA)
            backdrop.fill((15, 23, 42, 110))
            screen.blit(backdrop, (0, 0))

            mr = layout["modal_rect"]
            draw_rounded_card(screen, mr, bg=CARD_BG, border=CARD_BORDER, radius=14, shadow=True)

            screen.blit(f_title.render("Run Complete", True, TEXT_PRIMARY), (mr.x + 24, mr.y + 18))
            sub_str = f"{sim.max_generations} Generations · {MAP_PRESETS[track.preset_idx]['name']} · Seed {sim.seed}"
            screen.blit(f_body.render(sub_str, True, TEXT_SECONDARY), (mr.x + 24, mr.y + 50))

            # Close (X) button
            cr = layout["modal_close"]
            draw_rounded_card(screen, cr, bg=PANEL_BG, border=CARD_BORDER, radius=6, shadow=False)
            draw_aa_line(screen, TEXT_PRIMARY, (cr.centerx - 5, cr.centery - 5), (cr.centerx + 5, cr.centery + 5), width=1.8)
            draw_aa_line(screen, TEXT_PRIMARY, (cr.centerx - 5, cr.centery + 5), (cr.centerx + 5, cr.centery - 5), width=1.8)

            # Summary 2x2 KPI grid inside modal
            b_hist = sim.best_history
            m_hist = sim.mean_history
            gen1_b = b_hist[0] if b_hist else 0.0
            final_b = b_hist[-1] if b_hist else 0.0
            final_m = m_hist[-1] if m_hist else 0.0
            best_lap_str = f"{sim.lap_record:.2f} s" if sim.lap_record is not None else "No full lap"

            mw_card = (mr.w - 60) // 2
            mh_card = 58
            m_cards = [
                (pygame.Rect(mr.x + 24, mr.y + 84, mw_card, mh_card), "BEST LAP TIME", best_lap_str, GOLD if sim.lap_record else TEXT_SECONDARY),
                (pygame.Rect(mr.x + 36 + mw_card, mr.y + 84, mr.w - 60 - mw_card, mh_card), "PEAK DISTANCE", f"{sim.peak_laps:.2f} laps", CYAN),
                (pygame.Rect(mr.x + 24, mr.y + 150, mw_card, mh_card), "GEN 1 -> FINAL BEST", f"{gen1_b:.2f} -> {final_b:.2f} laps", TEXT_PRIMARY),
                (pygame.Rect(mr.x + 36 + mw_card, mr.y + 150, mr.w - 60 - mw_card, mh_card), "FINAL GEN MEAN", f"{final_m:.2f} laps", TEXT_PRIMARY),
            ]
            for c_rect, c_title, c_val, c_col in m_cards:
                draw_rounded_card(screen, c_rect, bg=PANEL_BG, border=GRID_LINE, radius=8, shadow=False)
                screen.blit(f_tiny.render(c_title, True, TEXT_SECONDARY), (c_rect.x + 12, c_rect.y + 8))
                screen.blit(f_metric.render(c_val, True, c_col), (c_rect.x + 12, c_rect.y + 26))

            # Mini fitness progression chart inside modal
            spark_rect = pygame.Rect(mr.x + 24, mr.y + 220, mr.w - 48, mr.h - 294)
            draw_rounded_card(screen, spark_rect, bg=BG_DARK, border=GRID_LINE, radius=8, shadow=False)
            if len(b_hist) >= 2:
                sp_x0, sp_y0 = spark_rect.x + 14, spark_rect.y + 14
                sp_w, sp_h = spark_rect.w - 28, spark_rect.h - 28
                sp_max = max(1.0, sim.peak_laps * 1.1)
                denom_m = max(1, len(b_hist) - 1)
                sp_best = [(sp_x0 + (i / denom_m) * sp_w, sp_y0 + sp_h * (1.0 - min(1.0, v / sp_max))) for i, v in enumerate(b_hist)]
                sp_mean = [(sp_x0 + (i / denom_m) * sp_w, sp_y0 + sp_h * (1.0 - min(1.0, v / sp_max))) for i, v in enumerate(m_hist)]
                draw_aa_lines(screen, CYAN, sp_mean, width=2.0)
                draw_aa_lines(screen, GOLD, sp_best, width=2.4)

            # Action buttons: Continue Racing (close) & New Run
            c_btn = layout["modal_cont"]
            draw_rounded_card(screen, c_btn, bg=CYAN, border=CYAN, radius=8, shadow=False)
            c_txt = f_label.render("Continue Racing", True, CARD_BG)
            screen.blit(c_txt, (c_btn.centerx - c_txt.get_width() // 2, c_btn.centery - c_txt.get_height() // 2))

            n_btn = layout["modal_new"]
            draw_rounded_card(screen, n_btn, bg=CARD_BG, border=CARD_BORDER, radius=8, shadow=False)
            n_txt = f_label.render("New Run", True, TEXT_PRIMARY)
            screen.blit(n_txt, (n_btn.centerx - n_txt.get_width() // 2, n_btn.centery - n_txt.get_height() // 2))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()
