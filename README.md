# aitachi-ebody-ppo

**Unitree G1 humanoid learns 5 motor skills from scratch with PPO on GPU-parallel MuJoCo** — walking, backward walking, dancing, running, and fall-recovery get-up — built on [mjlab](https://github.com/mujocolab/mjlab) (MuJoCo-warp) + rsl-RL.

## Robot demonstrations

### Real robot

Each GIF shows a 10-second excerpt. The MP4 links open the full recordings.

| Robot demo 1 | Robot demo 2 |
| :--: | :--: |
| <img src="videos/real_robot_demo_01.gif" width="224" alt="Robot demo 1 preview"> | <img src="videos/real_robot_demo_02.gif" width="224" alt="Robot demo 2 preview"> |
| [Full MP4](videos/real_robot_demo_01.mp4) | [Full MP4](videos/real_robot_demo_02.mp4) |

### MuJoCo simulation

Each GIF shows the full 8-second rollout.

| Walking | Backward walking | Dancing |
| :--: | :--: | :--: |
| <img src="videos/walk_final.gif" width="352" alt="Walking preview"> | <img src="videos/backward_final.gif" width="352" alt="Backward walking preview"> | <img src="videos/dance_final.gif" width="352" alt="Dancing preview"> |
| [Full MP4](videos/walk_final.mp4) | [Full MP4](videos/backward_final.mp4) | [Full MP4](videos/dance_final.mp4) |

| Running | Fall recovery |
| :--: | :--: |
| <img src="videos/run_final.gif" width="352" alt="Running preview"> | <img src="videos/getup_final.gif" width="352" alt="Fall recovery preview"> |
| [Full MP4](videos/run_final.mp4) | [Full MP4](videos/getup_final.mp4) |

<p>
<img src="docs/figures/training_curves.png" width="100%" alt="training curves"/>
</p>

| | |
|---|---|
| Robot | Unitree G1 (29 DoF, MJCF from mjlab asset zoo) |
| Simulator | MuJoCo 4.0 + **mujoco-warp** (4096 parallel worlds on one GPU) |
| Algorithm | PPO (rsl-RL), MLP 512×256×128, GAE(λ), adaptive-KL LR |
| Hardware | 1× NVIDIA RTX 3090 (24 GB) |
| Throughput | **139,000 env-steps/s** (7.2× speedup: 250→4096 envs) |
| Foot friction | U(0.9, 1.4) domain randomization (as specified) |
| Total training | ~24 billion env steps across 5 tasks, ~7 h wall-clock |

## Results

All five policies passed **both** an automatic metric gate **and** frame-by-frame visual verification of 8-second rollouts (see `videos/`).

| Task | Task ID | Iterations | Env steps | Final reward | Episode len /1000 | Task metric | Video verdict |
|---|---|---|---|---|---|---|---|
| Walk | `Custom-Walk-Flat-Unitree-G1` | 10,200 | ≈1.0B | 79.6 | 991 | vel err ≈0.16 m/s | upright walking, arm swing, follows command arrow |
| Backward | `Custom-Backward-Flat-Unitree-G1` | 3,000 | ≈0.3B | 75.9 | 981 | vel err ≈0.16 m/s | upright backward gait, natural torso lean |
| Dance | `Custom-Dance-Flat-Unitree-G1` | 3,000 | ≈0.3B | 154.9 | 1000 | choreography tracking **95%** | in-place arm sway + waist twist on beat |
| Run | `Custom-Run-Flat-Unitree-G1` | 4,500 | ≈0.4B | 92.5 | 1000 | vel err ≈0.23 m/s @ 1.5–2.5 m/s | leaning sprint, flight phase |
| Get-Up | `Custom-Getup-Flat-Unitree-G1` | 4,500 | ≈0.4B | 314.6 | 1000 | height reward **3.33/3.5 (95%)** | spawns lying → **fully upright in 3 s**, stable at 7.8 s |

Rollout videos: [`videos/walk_final.mp4`](videos/walk_final.mp4) · [`backward_final.mp4`](videos/backward_final.mp4) · [`dance_final.mp4`](videos/dance_final.mp4) · [`run_final.mp4`](videos/run_final.mp4) · [`getup_final.mp4`](videos/getup_final.mp4)

Full experiment report (12-page, vector diagrams, B&W-print friendly): **[`docs/experiment_report.pdf`](docs/experiment_report.pdf)** — reward-design iterations, hyperparameters, log-field semantics, joint amplitude/phase charts.

## The two failures that taught the most

Both reward-shaping failures were diagnosed from logs and fixed by re-design, with real before/after curves:

**1. Running collapsed to "stand still" (v1 → v2)** — commanding 1.5–2.5 m/s from scratch puts the exp-kernel tracking reward at `exp(-e²/0.25) ≈ e⁻¹⁶ ≈ 0`: zero gradient, so PPO parked in a *safe-standing* local optimum (episode length 990 — looks great, does nothing).
**Fix:** velocity curriculum (0.8–1.5 → 1.2–2.0 → 1.5–2.5 m/s) + wider kernel σ 0.5→1.0. Velocity error **1.95 → 0.23 m/s**.

<p>
<img src="docs/figures/run_fix.png" width="48%"/>
<img src="docs/figures/getup_fix.png" width="48%"/>
</p>

**2. Get-up reward never lifted off (v1 → v2)** — lying at pelvis z≈0.2 vs target 0.75 with σ=0.15: `exp(-13.4) ≈ 1.6e-6`. The agent thrashed on the floor for 636 iterations.
**Fix:** dense reward `0.7·clip(z/0.75) + 0.3·exp(−(z−0.75)²/0.15²)` + a pelvis-height observation. Reward signal **×50**, stands up in <8 s.

## Architecture & PPO loop

```mermaid
flowchart LR
  subgraph SIM["MuJoCo-Warp GPU · 4096 worlds · dt=5ms · decimation 4 → 50Hz"]
    CM[Command manager<br/>velocity / phase clock] --> P[Physics step]
    EV[Event manager<br/>friction 0.9–1.4 · pushes · COM] --> P
    SE[Sensor manager<br/>IMU · contacts] --> P
    P --> OB[Observations 97–99d<br/>+noise] --> W
    P --> RW[Reward Σ wᵢ·rᵢ·Δt<br/>13–18 terms] --> W
    P --> TM[Termination<br/>timeout · 70° tilt]
  end
  subgraph PPO["PPO (rsl-RL) on the same GPU"]
    W[RslRlVecEnvWrapper] --> R1[① Rollout 4096×24 steps]
    R1 --> R2[② Buffer + obs norm]
    R2 --> R3[③ GAE λ=0.95 γ=0.99]
    R3 --> R4[④ 4 minibatch × 5 epochs]
    R4 --> R5[⑤ CLIP 0.2 + value 1.0 + entropy 0.01<br/>adaptive-KL LR 1e-3]
    R5 --> R6[⑥ Sync policy → envs]
    R6 -.-> R1
  end
  R5 --> CK[checkpoint .pt + ONNX every 50 it]
```

Reward-design iteration loop (the core methodology of this repo):

```mermaid
flowchart TD
  A[Abnormal metric<br/>e.g. ep-len 990 but vel-err 1.95 m/s] --> B[Root cause:<br/>exp-kernel gradient vanishes<br/>at large error]
  B --> C{Skill reachability?}
  C -->|target too far| D[Curriculum:<br/>split command range]
  C -->|signal absent| E[Densify reward:<br/>linear + small exp polish]
  B --> F[Observation completeness:<br/>add height / phase clock]
  D --> G[Retrain → verify metric AND video]
  E --> G
  F --> G
```

## Repository layout

```
aitachi-ebody-ppo/
├── custom_tasks/            # drop-in package → mjlab/src/mjlab/tasks/custom/
│   ├── mdp/rewards.py       #   dance_rhythm · pelvis_height · phase & height obs
│   └── config/g1/           #   env_cfgs (5 tasks + curricula) · rl_cfg (PPO hparams)
├── scripts/                 # train_*.sh queues (walk-first, queue2/3) · render_*.sh
├── checkpoints/<task>/      # final policy: final.pt (5.1MB) + policy.onnx (~0.9MB)
├── logs/
│   ├── train_long_excerpt.log  # downsampled full-pipeline log (every 25th iter block)
│   ├── metrics/series.json     # complete per-iteration metrics (7 runs, 25k+ points)
│   ├── metrics/*.dat           # pgfplots-ready series (also drives docs figures)
│   └── params/*_env|agent.yaml # exact env/agent config snapshots per task
├── docs/
│   ├── experiment_report.pdf   # 12-page full report (CN, vector, B&W-print)
│   ├── main.tex                # report source (xelatex + TikZ/pgfplots)
│   └── figures/*.png           # training curves / fix comparisons
└── videos/                  # real-robot recordings, simulation rollouts, and GIF previews
```

## Quickstart

```bash
# 1) Get mjlab (this repo only carries the custom task package)
git clone https://github.com/mujocolab/mjlab.git && cd mjlab && uv sync

# 2) Drop in the custom tasks (registers 5 task IDs on import)
cp -r /path/to/aitachi-ebody-ppo/custom_tasks src/mjlab/tasks/custom
uv run python -c "from mjlab.tasks.registry import list_tasks; print(list_tasks())"

# 3) Train (RTX 3090: ~36 min per 3000 iterations ≈ 0.3B steps)
uv run train Custom-Walk-Flat-Unitree-G1 \
  --env.scene.num-envs 4096 --agent.max-iterations 3000 --log-root ../logs

# 4) Render / resume / inspect
uv run play Custom-Dance-Flat-Unitree-G1 --checkpoint-file <final.pt> \
  --num-envs 1 --video True --video-length 400 --log-root ../logs
uv run train Custom-Run-Flat-Unitree-G1 --agent.resume True \
  --env.scene.num-envs 4096 --agent.max-iterations 4500 --log-root ../logs
tensorboard --logdir logs
```

Scripts in `scripts/` assume the workspace layout used during the experiments
(`mjlab/` clone + sibling `logs/`, `videos/`); see file headers.

## Task design at a glance

| | Walk | Backward | Dance | Run | Get-Up |
|---|---|---|---|---|---|
| Command | vx 0.4–1.2 | vx −1.0–−0.4 | zeros | curriculum → 1.5–2.5 | zeros |
| Extra obs | — | — | phase clock (2) | — | pelvis height (1) |
| Extra reward | — | — | sinusoidal choreography, w=4 | kernel σ=1.0 | dense height, w=3 |
| Spawn | standing | standing | standing | standing | **lying down** (random pose) |
| Fall termination | 70° tilt | 70° tilt | 70° tilt | 70° tilt | removed (timeout only) |
| Key lesson | needs ≳1B steps | reuses walk structure | phase obs is mandatory | curriculum beats direct | dense reward is mandatory |

Dance choreography: `q_ref_j = q_def_j + A_j·sin(2πt/1.6s + φ_j)` with left/right phase offset π (alternating sway), arm amplitude 0.6 rad, ankles frozen at 0 — full per-joint table and phase wheel in the report (§4.2).

## Reading the logs

`Metrics/twist/error_vel_xy` is **accumulated** (÷2.5 ≈ mean m/s error). Diagnosis pattern used throughout: **episode length** (alive?) → **task-specific reward term** (doing the task?) → **termination reasons** (why done?). Three worked cases in report §6.2.

## Credits & license

- Task configurations derive from [mjlab](https://github.com/mujocolab/mjlab) (Apache-2.0) velocity environments; robot MJCF from the mjlab asset zoo.
- Get-Up v3 reward/force design is a port of [HoST](https://github.com/Sage-PhysicalAI/HoST) ("Learning Humanoid Standing-up Control across Diverse Postures", RSS 2025 Best Systems Paper Finalist); see also [HumanUP](https://github.com/RunpeiDong/HumanUP) and HiFAR for staged get-up curricula.
- Training stack: [rsl-rl](https://github.com/leggedrobotics/rsl_rl), MuJoCo & mujoco-warp by Google DeepMind.
- Custom tasks, scripts, report and figures produced in this project; checkpoints/videos are reproducible via the recorded configs in `logs/params/`.
