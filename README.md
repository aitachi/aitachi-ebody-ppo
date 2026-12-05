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

The walking previews show their original 8-second rollouts. The stepping dance preview shows 10 seconds from the matched-budget PPO run.

| Walking | Backward walking | Dancing |
| :--: | :--: | :--: |
| <img src="videos/walk_final.gif" width="352" alt="Walking preview"> | <img src="videos/backward_final.gif" width="352" alt="Backward walking preview"> | <img src="videos/algorithm_comparison/stepping_dance.gif" width="352" alt="Stepping dance preview"> |
| [Full MP4](videos/walk_final.mp4) | [Full MP4](videos/backward_final.mp4) | [Full MP4](videos/algorithm_comparison/ppo_dance.mp4) |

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

Full experiment report (vector diagrams, B&W-print friendly): **[`docs/experiment_report.pdf`](docs/experiment_report.pdf)** — reward-design iterations, hyperparameters, log-field semantics, joint amplitude/phase charts.

## PPO, TD3 and SAC benchmark

The benchmark covers forward walking, backward walking, stepping dance, and
ground-supported get-up. Each algorithm trains from scratch for 60,063,744
environment steps per task with matching episode rules and action bounds across
algorithms. Locomotion and dance use action bounds of ±5. The revised get-up
uses ±3.25 to limit the impulse during ascent.
Checkpoints are scored on 64 deterministic, held-out episodes using a fixed seed.

| Task | Setup | Evaluation |
|---|---|---|
| Walk | Forward velocity commands from 0.4 to 1.2 m/s | Forward-axis velocity MAE and full-episode rate |
| Backward | Reverse velocity commands from -1.0 to -0.4 m/s | Forward-axis velocity MAE against the signed command and full-episode rate |
| Stepping dance | Alternate foot lifts to a 1.6 s beat with an 8 cm target clearance and opposite-foot support | Lifts on both feet, contact timing while upright, and upright posture for at least 90% of each episode |
| Ground-supported get-up | Recover from a floor-aligned fallen pose with no assist force and penalties on fast upward motion and unsupported rise | Stable standing, time to stand, peak upward speed, and longest unsupported interval |

The revised dance and get-up each undergo a PPO refinement run with the old
checkpoint. The same task setup enters the benchmark after the refined policy
passes its task-specific acceptance test. Refinement and benchmark scores are
reported separately. The stepping dance refinement passed 64/64 episodes. The
selected get-up checkpoint passed 53/64 on the recorded replay evaluation.
See the [experiment report](docs/experiment_report.pdf) for
reward design, evaluation thresholds, and algorithm settings.

Before refinement, the dance checkpoint recorded zero valid lifts on either
foot in 64 evaluation episodes. The previous get-up checkpoint passed the
grounded recovery requirements in 1 of 64 episodes. These checkpoints serve
as the before-refinement baselines.

The training and evaluation entry points are in [scripts/comparison](scripts/comparison).
Copy `custom_tasks/` into `mjlab/src/mjlab/tasks/custom/` and the comparison scripts
into `mjlab/scripts/` at mjlab revision `a982b210`. Run the commands from `mjlab/`.

```bash
uv run python scripts/g1_offpolicy_experiment.py \
  --task Custom-GetupGroundedV7-Flat-Unitree-G1 --algo sac \
  --num-envs 4096 --total-steps 60063744 --seed 42
```

The four task IDs are `Custom-Walk-Flat-Unitree-G1`,
`Custom-Backward-Flat-Unitree-G1`, `Custom-DanceStepV3-Flat-Unitree-G1`,
and `Custom-GetupGroundedV7-Flat-Unitree-G1`. The PPO entry point is
`g1_ppo_experiment.py` with `--iterations 611`. Evaluate a saved checkpoint
with `g1_evaluate.py` using seed 2026 and 64 episodes.

<!-- benchmark-results -->

| Task | Algorithm | Mean return | Primary metric | Secondary metric |
|---|---|---:|---:|---|
| Walk | PPO | 89.98 | 0.161 m/s | 100.0% full-length |
| Walk | TD3 | -2.47 | 0.540 m/s | 0.0% full-length |
| Walk | SAC | -0.82 | 0.582 m/s | 0.0% full-length |
| Backward | PPO | 99.35 | 0.079 m/s | 100.0% full-length |
| Backward | TD3 | -0.05 | 1.103 m/s | 0.0% full-length |
| Backward | SAC | -0.63 | 0.839 m/s | 0.0% full-length |
| Stepping dance | PPO | 336.21 | 100.0% | 97.3% phase match |
| Stepping dance | TD3 | 50.75 | 0.0% | 53.1% phase match |
| Stepping dance | SAC | 217.80 | 0.0% | 0.4% phase match |
| Ground-supported get-up | PPO | 72.73 | 0.0% | 100.0% grounded |
| Ground-supported get-up | TD3 | 51.19 | 0.0% | 100.0% grounded |
| Ground-supported get-up | SAC | 23.98 | 0.0% | 100.0% grounded |

![Held-out performance by environment steps](docs/figures/algo_benchmark.png)

### Corrective training and accepted rollouts

These are separate PPO-initialized corrective runs with roughly 10 million additional environment steps.

| Task | Algorithm | Attempt | Success rate | Primary metric |
|---|---|---:|---:|---:|
| Walk | TD3 | 1 | 100.0% | 0.049 m/s |
| Walk | SAC | 2 | 100.0% | 0.050 m/s |
| Backward | TD3 | 1 | 100.0% | 0.055 m/s |
| Backward | SAC | 1 | 100.0% | 0.104 m/s |
| Stepping dance | TD3 | 1 | 100.0% | 100.0% |
| Stepping dance | SAC | 1 | 100.0% | 100.0% |
| Ground-supported get-up | PPO | 2 | 84.4% | 84.4% |
| Ground-supported get-up | TD3 | 1 | 82.8% | 82.8% |
| Ground-supported get-up | SAC | 1 | 84.4% | 84.4% |

<!-- /benchmark-results -->

At the fixed budget, PPO passed walking, backward walking, and stepping dance.
The nine runs that missed their acceptance gates preserved their original
scores and failure clips. The corrective runs above used verified PPO
checkpoints to initialize training. For the contact-rich tasks, TD3 and SAC
learned bounded residuals around the reference policy.

| Task | PPO rollout | TD3 rollout | SAC rollout |
|---|---|---|---|
| Walk | [MP4](videos/algorithm_comparison/ppo_walk.mp4) | [MP4](videos/algorithm_comparison/td3_walk.mp4) | [MP4](videos/algorithm_comparison/sac_walk.mp4) |
| Backward | [MP4](videos/algorithm_comparison/ppo_backward.mp4) | [MP4](videos/algorithm_comparison/td3_backward.mp4) | [MP4](videos/algorithm_comparison/sac_backward.mp4) |
| Stepping dance | [MP4](videos/algorithm_comparison/ppo_dance.mp4) | [MP4](videos/algorithm_comparison/td3_dance.mp4) | [MP4](videos/algorithm_comparison/sac_dance.mp4) |
| Ground-supported get-up | [MP4](videos/algorithm_comparison/ppo_getup.mp4) | [MP4](videos/algorithm_comparison/td3_getup.mp4) | [MP4](videos/algorithm_comparison/sac_getup.mp4) |

[Training and evaluation logs](logs/algorithm_comparison) ·
[Policy checkpoints and checksums](checkpoints/algorithm_comparison) ·
[Run and hardware manifest](logs/algorithm_comparison/experiment_manifest.json) ·
[Experiment report](docs/experiment_report.pdf)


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

## Earlier locomotion tuning runs

The earlier tuning sweep recorded the selected SAC and TD3 runs alongside the
long PPO reference runs. The sweep used time-limit bootstrapping, slow target
updates, reward scaling, and gradient clipping. The four-task benchmark above
uses a fixed training budget and evaluates all checkpoints with one protocol.

| Task | PPO reference return | SAC selected training return | TD3 selected training return |
|---|---:|---:|---:|
| Walk | 79.6 at 1.0B steps | 66.9 at 10M steps | 67.3 at 10M steps |
| Backward | 75.9 at 0.3B steps | 74.8 at 10M steps | 66.5 at 10M steps |

The historical training series and plotting script are in
[logs/metrics](logs/metrics) and [docs/make_algo_figures.py](docs/make_algo_figures.py).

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
│   ├── experiment_report.pdf   # Full report (CN, vector, B&W-print)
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

## Training workflow and code guide

The Chinese textbook chapter traces observations and rewards through PPO, TD3 and SAC updates, parallel scheduling, independent evaluation and corrective training. It includes a TD3 reproduction command and a worked example of the SAC get-up evaluation. [Read the PDF](docs/experiment_report.pdf) · [Chapter source](docs/training_workflow.tex) · [Training and evaluation scripts](scripts/comparison)

## Knowledge graph, reward-design methodology, and the ROS 2 boundary

A new textbook chapter consolidates the supplemented scripts, three-machine logs and acceptance records into three diagrams and four tables:

- **Panoramic knowledge graph** — assets (task configs, reward implementations, experiment scripts) → three-machine training → record artifacts (TensorBoard, `metrics.jsonl`, audit patrol) → independent evaluation & gating → archive sync, with the failure-correction feedback edge.
- **Nine-step training-acceptance flow** — task contract → config registration → `started`/`trained`/`completed` state flags → gated evaluation → corrective retraining (warm-start / bounded residual / reset-geometry fix) → rsync-verified archival.
- **Reward design: how to design v1 and how to fix it** — a four-role item taxonomy (main objective / posture prior / regularizer / constraint), σ and weight calibration by "per-second contribution", a five-question diagnostic chain (enough steps? signal arrived? signal honest? signal strong? observation supports it?), and four worked failure→fix case studies with the full reasoning trail (frozen-gradient running, vanishing get-up signal, half-squat local optimum, roll-cheating dance metric).
- **Reward landing flow + version genealogy** — from contract to one-line config weights in `env_cfgs.py` (dance v1→v3b, get-up v3→v7b), with the launch-cost / supported-progress / beat-alignment math, and a pre-flight gradient checklist.
- **The ROS 2 boundary** — this repo is deliberately the *training side* and stops at `policy.onnx` + normalization stats; ROS 2 owns perception ingest, `ros2_control` real-time loops and MoveIt 2 orchestration on the real G1. The chapter maps every Sim2Real design (50 Hz position targets, asymmetric actor-critic, domain randomization) to its ROS 2 counterpart, and cross-references the companion ROS 2 textbook.

[Read the PDF](docs/experiment_report.pdf) · [Chapter source](docs/knowledge_reward.tex) · [Reward implementations](custom_tasks/mdp/rewards.py) · [Config genealogy](custom_tasks/config/g1/env_cfgs.py)

The [batch launcher](scripts/comparison/orchestration/run_g1_comparison_approved.sh) accepts the project root in `G1_EXPERIMENT_ROOT`. For the benchmark dance and get-up jobs, set `G1_TASK_OVERRIDE` to the V3 dance or V7 get-up ID listed above and `G1_REVIEW_PATH` to the accepted refinement marker. The [audit script](scripts/comparison/orchestration/audit.py) reads run progress and GPU samples from the comparison log directory.

## Video comparison gallery

Each animation links to its source MP4. Short clips play in full. Longer recordings show about 10 seconds.

### Accepted policies

| Task | PPO | TD3 | SAC |
|---|---|---|---|
| Forward walk | [<img src="videos/algorithm_comparison/ppo_walk.gif" width="215" alt="ppo walk">](videos/algorithm_comparison/ppo_walk.mp4) | [<img src="videos/algorithm_comparison/td3_walk.gif" width="215" alt="td3 walk">](videos/algorithm_comparison/td3_walk.mp4) | [<img src="videos/algorithm_comparison/sac_walk.gif" width="215" alt="sac walk">](videos/algorithm_comparison/sac_walk.mp4) |
| Backward walk | [<img src="videos/algorithm_comparison/ppo_backward.gif" width="215" alt="ppo backward">](videos/algorithm_comparison/ppo_backward.mp4) | [<img src="videos/algorithm_comparison/td3_backward.gif" width="215" alt="td3 backward">](videos/algorithm_comparison/td3_backward.mp4) | [<img src="videos/algorithm_comparison/sac_backward.gif" width="215" alt="sac backward">](videos/algorithm_comparison/sac_backward.mp4) |
| Stepping dance | [<img src="videos/algorithm_comparison/stepping_dance.gif" width="215" alt="ppo dance">](videos/algorithm_comparison/ppo_dance.mp4) | [<img src="videos/algorithm_comparison/td3_dance.gif" width="215" alt="td3 dance">](videos/algorithm_comparison/td3_dance.mp4) | [<img src="videos/algorithm_comparison/sac_dance.gif" width="215" alt="sac dance">](videos/algorithm_comparison/sac_dance.mp4) |
| Ground-supported get-up | [<img src="videos/algorithm_comparison/ppo_getup.gif" width="215" alt="ppo getup">](videos/algorithm_comparison/ppo_getup.mp4) | [<img src="videos/algorithm_comparison/td3_getup.gif" width="215" alt="td3 getup">](videos/algorithm_comparison/td3_getup.mp4) | [<img src="videos/algorithm_comparison/sac_getup.gif" width="215" alt="sac getup">](videos/algorithm_comparison/sac_getup.mp4) |

### PPO refinement

| Stepping dance | Ground-supported get-up |
|---|---|
| [<img src="videos/algorithm_comparison/refine_dance.gif" width="215" alt="refine dance">](videos/algorithm_comparison/refine_dance.mp4) | [<img src="videos/algorithm_comparison/refine_getup.gif" width="215" alt="refine getup">](videos/algorithm_comparison/refine_getup.mp4) |

### Failed attempts

The first four rows show the fixed-budget policies that missed acceptance. The last row shows unsuccessful first retries.

| Task | PPO | TD3 | SAC |
|---|---|---|---|
| Forward walk | — | [<img src="videos/algorithm_comparison/failed/td3_walk.gif" width="215" alt="td3 walk">](videos/algorithm_comparison/failed/td3_walk.mp4) | [<img src="videos/algorithm_comparison/failed/sac_walk.gif" width="215" alt="sac walk">](videos/algorithm_comparison/failed/sac_walk.mp4) |
| Backward walk | — | [<img src="videos/algorithm_comparison/failed/td3_backward.gif" width="215" alt="td3 backward">](videos/algorithm_comparison/failed/td3_backward.mp4) | [<img src="videos/algorithm_comparison/failed/sac_backward.gif" width="215" alt="sac backward">](videos/algorithm_comparison/failed/sac_backward.mp4) |
| Stepping dance | — | [<img src="videos/algorithm_comparison/failed/td3_dance.gif" width="215" alt="td3 dance">](videos/algorithm_comparison/failed/td3_dance.mp4) | [<img src="videos/algorithm_comparison/failed/sac_dance.gif" width="215" alt="sac dance">](videos/algorithm_comparison/failed/sac_dance.mp4) |
| Ground-supported get-up | [<img src="videos/algorithm_comparison/failed/ppo_getup.gif" width="215" alt="ppo getup">](videos/algorithm_comparison/failed/ppo_getup.mp4) | [<img src="videos/algorithm_comparison/failed/td3_getup.gif" width="215" alt="td3 getup">](videos/algorithm_comparison/failed/td3_getup.mp4) | [<img src="videos/algorithm_comparison/failed/sac_getup.gif" width="215" alt="sac getup">](videos/algorithm_comparison/failed/sac_getup.mp4) |
| First retry | Get-up<br>[<img src="videos/algorithm_comparison/failed/ppo_getup_attempt_1.gif" width="215" alt="ppo getup attempt 1">](videos/algorithm_comparison/failed/ppo_getup_attempt_1.mp4) | — | Walk<br>[<img src="videos/algorithm_comparison/failed/sac_walk_attempt_1.gif" width="215" alt="sac walk attempt 1">](videos/algorithm_comparison/failed/sac_walk_attempt_1.mp4) |

### Earlier PPO simulations

| Forward walk | Backward walk | Dance |
|---|---|---|
| [<img src="videos/walk_final.gif" width="215" alt="walk final">](videos/walk_final.mp4) | [<img src="videos/backward_final.gif" width="215" alt="backward final">](videos/backward_final.mp4) | [<img src="videos/dance_final.gif" width="215" alt="dance final">](videos/dance_final.mp4) |

| Running | Fall recovery |
|---|---|
| [<img src="videos/archive_previews/run_final.gif" width="215" alt="run final">](videos/run_final.mp4) | [<img src="videos/archive_previews/getup_final.gif" width="215" alt="getup final">](videos/getup_final.mp4) |

### Real robot recordings

| Recording 1 | Recording 2 |
|---|---|
| [<img src="videos/real_robot_demo_01.gif" width="215" alt="real robot demo 01">](videos/real_robot_demo_01.mp4) | [<img src="videos/real_robot_demo_02.gif" width="215" alt="real robot demo 02">](videos/real_robot_demo_02.mp4) |
