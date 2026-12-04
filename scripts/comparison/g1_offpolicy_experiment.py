"""Self-contained TD3 / SAC trainer for mjlab GPU-parallel envs.

Both algorithms share: twin Q networks + target nets + GPU replay buffer.
SAC uses a tanh-squashed Gaussian actor with auto-tuned entropy temperature;
TD3 uses a deterministic actor with target policy smoothing and delayed
policy updates. Comparison runs use a shared task configuration and fixed-horizon objective.

Usage:
  uv run python scripts/offpolicy_train.py --task Custom-Walk-Flat-Unitree-G1 \
    --algo sac --total-steps 60000000 --log-root ../logs/offpolicy
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from collections import deque
from pathlib import Path

import torch
import torch.nn.functional as F
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from torch import nn

G1_ACTION_BOUND = 5.0


def g1_action_bound(task):
  """Use the same per-task actuator target range for every algorithm."""
  return 3.25 if task == "Custom-GetupGroundedV7-Flat-Unitree-G1" else G1_ACTION_BOUND


def mlp(sizes, act=nn.ELU, out_act=None):
  layers = []
  for i in range(len(sizes) - 1):
    layers.append(nn.Linear(sizes[i], sizes[i + 1]))
    if i < len(sizes) - 2:
      layers.append(act())
    elif out_act is not None:
      layers.append(out_act())
  return nn.Sequential(*layers)


class ResidualActor(nn.Module):
  """Optional bounded residual around a frozen policy for corrective runs."""

  def __init__(self):
    super().__init__()
    self.reference = None
    self.residual_scale = 0.0
    self.action_bound = G1_ACTION_BOUND

  def set_reference(self, reference, action_bound, residual_scale):
    self.reference = reference
    self.action_bound = action_bound
    self.residual_scale = residual_scale


class ActorSAC(ResidualActor):
  def __init__(self, obs_dim, act_dim, hidden=(512, 256, 128)):
    super().__init__()
    self.trunk = mlp([obs_dim, *hidden], out_act=nn.ELU)
    self.mean = nn.Linear(hidden[-1], act_dim)
    self.log_std = nn.Linear(hidden[-1], act_dim)

  def forward(self, obs):
    h = self.trunk(obs)
    mean = self.mean(h)
    log_std = self.log_std(h)
    if self.reference is not None:
      base_action = (self.reference(obs) / self.action_bound).clamp(-0.9999, 0.9999)
      mean = base_action.atanh() + self.residual_scale * mean.tanh()
      return mean, log_std.clamp(-7.0, -3.5)
    return mean, log_std.clamp(-5.0, 2.0)

  def sample(self, obs, deterministic=False):
    mean, log_std = self(obs)
    std = log_std.exp()
    if deterministic:
      return torch.tanh(mean), None
    dist = torch.distributions.Normal(mean, std)
    raw = dist.rsample()
    action = torch.tanh(raw)
    log_prob = dist.log_prob(raw).sum(-1)
    log_prob -= (2.0 * (math.log(2.0) - raw - F.softplus(-2.0 * raw))).sum(-1)
    return action, log_prob


class ActorTD3(ResidualActor):
  def __init__(self, obs_dim, act_dim, hidden=(512, 256, 128)):
    super().__init__()
    self.net = mlp([obs_dim, *hidden, act_dim], out_act=nn.Tanh)

  def forward(self, obs):
    action = self.net(obs)
    if self.reference is not None:
      reference = (self.reference(obs) / self.action_bound).clamp(-1.0, 1.0)
      action = (reference + self.residual_scale * action).clamp(-1.0, 1.0)
    return action


class QNet(nn.Module):
  def __init__(self, obs_dim, act_dim, hidden=(512, 256, 128)):
    super().__init__()
    self.net = mlp([obs_dim + act_dim, *hidden, 1])

  def forward(self, obs, act):
    return self.net(torch.cat([obs, act], dim=-1)).squeeze(-1)


class ObsNorm(nn.Module):
  """Running mean/std observation normalization (PPO-equivalent input scaling)."""

  def __init__(self, dim, device):
    super().__init__()
    self.register_buffer("mean", torch.zeros(1, dim, device=device))
    self.register_buffer("var", torch.ones(1, dim, device=device))
    self.register_buffer("count", torch.tensor(1e-4, device=device))
    self.exact_teacher_scale = False

  def update(self, obs):
    if not self.training:
      return
    batch_mean = obs.mean(0, keepdim=True)
    batch_var = obs.var(0, keepdim=True, unbiased=False)
    delta = batch_mean - self.mean
    tot = self.count + obs.shape[0]
    self.mean += delta * obs.shape[0] / tot
    self.var = (
      self.var * self.count
      + batch_var * obs.shape[0]
      + delta**2 * self.count * obs.shape[0] / tot
    ) / tot
    self.count = tot

  def forward(self, obs):
    if self.exact_teacher_scale:
      return (obs - self.mean) / (self.var.sqrt() + 1e-2)
    return (obs - self.mean) / (self.var + 1e-8).sqrt().clamp(1e-2, None)


def initialize_from_ppo(
  actor,
  normalizer,
  path,
  obs_dim,
  act_dim,
  device,
  log_std,
  action_bound,
  residual_scale,
):
  """Seed a corrective run from a verified PPO teacher and freeze its input stats."""
  checkpoint = torch.load(path, map_location=device, weights_only=False)
  source = checkpoint["actor_state_dict"]
  teacher = mlp([obs_dim, 512, 256, 128, act_dim]).to(device)
  teacher.load_state_dict(
    {
      name.removeprefix("mlp."): value
      for name, value in source.items()
      if name.startswith("mlp.")
    }
  )
  teacher.requires_grad_(False)
  normalizer.mean.copy_(source["obs_normalizer._mean"])
  normalizer.var.copy_(source["obs_normalizer._var"])
  normalizer.count.copy_(source["obs_normalizer.count"])
  normalizer.eval()

  with torch.no_grad():
    if residual_scale:
      actor.set_reference(teacher, action_bound, residual_scale)
      normalizer.exact_teacher_scale = True
      if isinstance(actor, ActorSAC):
        actor.mean.weight.zero_()
        actor.mean.bias.zero_()
        actor.log_std.weight.zero_()
        actor.log_std.bias.fill_(log_std)
      else:
        actor.net[6].weight.zero_()
        actor.net[6].bias.zero_()
      return teacher
    if isinstance(actor, ActorSAC):
      for index in (0, 2, 4):
        actor.trunk[index].load_state_dict(teacher[index].state_dict())
      actor.mean.weight.copy_(teacher[6].weight / action_bound)
      actor.mean.bias.copy_(teacher[6].bias / action_bound)
      actor.log_std.weight.zero_()
      actor.log_std.bias.fill_(log_std)
    else:
      actor.net.load_state_dict(teacher.state_dict())
      actor.net[6].weight.div_(action_bound)
      actor.net[6].bias.div_(action_bound)
  return teacher


class Replay:
  def __init__(self, capacity, obs_dim, act_dim, device):
    self.capacity = capacity
    self.ptr = 0
    self.size = 0
    self.s = torch.zeros(capacity, obs_dim, device=device)
    self.a = torch.zeros(capacity, act_dim, device=device)
    self.r = torch.zeros(capacity, device=device)
    self.ns = torch.zeros(capacity, obs_dim, device=device)
    self.d = torch.zeros(capacity, device=device)

  def add(self, s, a, r, ns, d):
    n = s.shape[0]
    idx = (torch.arange(n, device=s.device) + self.ptr) % self.capacity
    self.s[idx] = s
    self.a[idx] = a
    self.r[idx] = r
    self.ns[idx] = ns
    self.d[idx] = d
    self.ptr = (self.ptr + n) % self.capacity
    self.size = min(self.size + n, self.capacity)

  def sample(self, batch):
    idx = torch.randint(0, self.size, (batch,), device=self.s.device)
    return self.s[idx], self.a[idx], self.r[idx], self.ns[idx], self.d[idx]


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--task", required=True)
  p.add_argument("--algo", choices=["sac", "td3"], required=True)
  p.add_argument("--total-steps", type=int, default=60_000_000)
  p.add_argument("--num-envs", type=int, default=4096)
  p.add_argument("--batch", type=int, default=2048)
  p.add_argument("--replay-capacity", type=int, default=1_000_000)
  p.add_argument("--warmup", type=int, default=25_000)
  p.add_argument("--lr", type=float, default=3e-4)
  p.add_argument("--gamma", type=float, default=0.99)
  p.add_argument("--tau", type=float, default=0.005)
  p.add_argument("--policy-noise", type=float, default=0.2)
  p.add_argument("--noise-clip", type=float, default=0.5)
  p.add_argument("--policy-delay", type=int, default=2)
  p.add_argument("--explore-noise", type=float, default=0.2)
  p.add_argument("--log-every", type=int, default=1_000_000)
  p.add_argument("--updates-per-step", type=int, default=4)
  p.add_argument("--seed", type=int, default=42)
  p.add_argument("--log-root", default="../logs/offpolicy")
  p.add_argument("--resume-from", default=None)
  p.add_argument("--teacher", type=Path)
  p.add_argument("--teacher-weight", type=float, default=50.0)
  p.add_argument("--actor-lr", type=float)
  p.add_argument("--actor-prior-mix", type=float, default=0.0)
  p.add_argument("--teacher-log-std", type=float, default=-2.5)
  p.add_argument("--teacher-residual", type=float, default=0.0)
  p.add_argument("--teacher-entropy-scale", type=float, default=1.5)
  args = p.parse_args()
  if not 0.0 <= args.actor_prior_mix <= 1.0:
    p.error("--actor-prior-mix must be in [0, 1]")
  if (
    not 0.0 <= args.teacher_residual <= 1.0
    or args.teacher_residual
    and not args.teacher
  ):
    p.error("--teacher-residual must be in [0, 1] and requires --teacher when enabled")
  if args.actor_prior_mix and not args.teacher:
    p.error("--actor-prior-mix requires --teacher")
  if args.teacher and args.resume_from:
    p.error("--teacher and --resume-from are mutually exclusive")

  if args.updates_per_step < 1 or args.replay_capacity < max(
    args.num_envs, args.batch, args.warmup
  ):
    p.error(
      "updates must be positive and replay capacity must cover a batch, warmup, and all environments"
    )
  torch.manual_seed(args.seed)
  device = "cuda:0"
  torch.backends.cuda.matmul.allow_tf32 = True
  torch.backends.cudnn.allow_tf32 = True

  action_bound = g1_action_bound(args.task)
  short = args.task.split("-")[1].lower()
  out_dir = Path(args.log_root) / f"{args.algo}_{short}"
  out_dir.mkdir(parents=True, exist_ok=True)

  env_cfg = load_env_cfg(args.task)
  env_cfg.scene.num_envs = args.num_envs
  env_cfg.seed = args.seed
  env_cfg.is_finite_horizon = True
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  env = RslRlVecEnvWrapper(env, clip_actions=action_bound)

  obs_td, _ = env.reset()
  obs_dim = obs_td["actor"].shape[-1]
  act_dim = env.num_actions
  n_envs = args.num_envs

  if args.algo == "sac":
    actor = ActorSAC(obs_dim, act_dim).to(device)
    target_entropy = -float(act_dim) * (
      args.teacher_entropy_scale if args.teacher else 1.0
    )
    initial_log_alpha = math.log(0.01) if args.teacher else 0.0
    log_alpha = torch.full((1,), initial_log_alpha, device=device, requires_grad=True)
    alpha_opt = torch.optim.Adam([log_alpha], lr=args.lr)
  else:
    actor = ActorTD3(obs_dim, act_dim).to(device)
  q1, q2 = QNet(obs_dim, act_dim).to(device), QNet(obs_dim, act_dim).to(device)
  q1_t, q2_t = copy.deepcopy(q1), copy.deepcopy(q2)
  for q in (q1_t, q2_t):
    q.requires_grad_(False)
  actor_t = copy.deepcopy(actor)
  actor_t.requires_grad_(False)

  obs_norm = ObsNorm(obs_dim, device)
  teacher = None
  actor_prior = None
  if args.teacher:
    teacher = initialize_from_ppo(
      actor,
      obs_norm,
      args.teacher,
      obs_dim,
      act_dim,
      device,
      args.teacher_log_std,
      action_bound,
      args.teacher_residual,
    )
    actor_t = copy.deepcopy(actor).requires_grad_(False)
    if args.actor_prior_mix:
      actor_prior = copy.deepcopy(actor).requires_grad_(False)
    print(f"[teacher] initialized corrective run from {args.teacher}")
  if args.resume_from:
    ck = torch.load(args.resume_from, map_location=device, weights_only=False)
    if ck.get("teacher_residual", 0):
      reference = mlp([obs_dim, 512, 256, 128, act_dim]).to(device)
      actor.set_reference(
        reference.requires_grad_(False), action_bound, ck["teacher_residual"]
      )
      obs_norm.exact_teacher_scale = True
    actor.load_state_dict(ck["actor"])
    if "obs_norm" in ck:
      obs_norm.load_state_dict(ck["obs_norm"])
    q1.load_state_dict(ck["q1"])
    q2.load_state_dict(ck["q2"])
    q1_t.load_state_dict(ck["q1"])
    q2_t.load_state_dict(ck["q2"])
    actor_t = copy.deepcopy(actor).requires_grad_(False)
    print(f"[resume] loaded {args.resume_from}")

  q_opt = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=args.lr)
  a_opt = torch.optim.Adam(actor.parameters(), lr=args.actor_lr or args.lr)

  replay = Replay(args.replay_capacity, obs_dim, act_dim, device)
  metrics_path = out_dir / "metrics.jsonl"
  metrics_path.write_text("")
  t0 = time.time()
  total = 0
  update_count = 0
  q1_loss = a_loss = torch.zeros((), device=device)
  next_log = args.log_every
  next_snapshot = 15_000_000
  ep_ret = torch.zeros(n_envs, device=device)
  done_ep_rets = deque(maxlen=50)
  episodes_done = 0
  best = -1e9

  print(
    f"[{args.algo}] {args.task}: obs {obs_dim}, act {act_dim}, {n_envs} envs, target {args.total_steps / 1e6:.0f}M steps"
  )

  while total < args.total_steps:
    if total < args.warmup:
      if teacher is None:
        action = torch.rand(n_envs, act_dim, device=device) * 2 - 1
      else:
        with torch.no_grad():
          reference = teacher(obs_norm(obs_td["actor"])) / action_bound
          noise = min(args.explore_noise, 0.04)
          action = (reference + noise * torch.randn_like(reference)).clamp(-1, 1)
    elif isinstance(actor, ActorSAC):
      with torch.no_grad():
        action, _ = actor.sample(obs_norm(obs_td["actor"]))
    else:
      with torch.no_grad():
        noise = (
          torch.randn(n_envs, act_dim, device=device) * args.explore_noise
        ).clamp(-0.5, 0.5)
        action = (actor(obs_norm(obs_td["actor"])) + noise).clamp(-1, 1)

    next_td, rew, done, _ = env.step(action * action_bound)
    s = obs_td["actor"]
    ns = next_td["actor"]
    replay.add(s, action, rew, ns, done.float())
    ep_ret += rew
    n_done = int(done.sum().item())
    if n_done:
      done_ep_rets.extend(ep_ret[done.bool()].tolist())
      episodes_done += n_done
      ep_ret[done.bool()] = 0.0
    obs_norm.update(s)
    obs_td = next_td
    total += n_envs

    if replay.size >= max(args.warmup, args.batch):
      for _ in range(args.updates_per_step):
        update_count += 1
        s_b, a_b, r_b, ns_b, d_b = replay.sample(args.batch)
        with torch.no_grad():
          s_b = obs_norm(s_b)
          ns_b = obs_norm(ns_b)
          if isinstance(actor, ActorSAC):
            next_a, next_logp = actor.sample(ns_b)
            tq = torch.min(q1_t(ns_b, next_a), q2_t(ns_b, next_a))
            alpha = log_alpha.exp().detach()
            target = r_b + args.gamma * (1 - d_b) * (tq - alpha * next_logp)
          else:
            noise = (
              torch.randn_like(next_a := actor_t(ns_b)) * args.policy_noise
            ).clamp(-args.noise_clip, args.noise_clip)
            next_a = (next_a + noise).clamp(-1, 1)
            tq = torch.min(q1_t(ns_b, next_a), q2_t(ns_b, next_a))
            target = r_b + args.gamma * (1 - d_b) * tq
        q1_loss = F.mse_loss(q1(s_b, a_b), target)
        q2_loss = F.mse_loss(q2(s_b, a_b), target)
        q_opt.zero_grad(set_to_none=True)
        (q1_loss + q2_loss).backward()
        q_opt.step()

        update_policy = (
          isinstance(actor, ActorSAC) or update_count % args.policy_delay == 0
        )
        if update_policy and (teacher is None or total >= 1_000_000):
          if isinstance(actor, ActorSAC):
            a_new, logp = actor.sample(s_b)
            alpha = log_alpha.exp().detach()
            a_loss = (alpha * logp - torch.min(q1(s_b, a_new), q2(s_b, a_new))).mean()
            alpha_loss = -(log_alpha.exp() * (logp.detach() + target_entropy)).mean()
            alpha_opt.zero_grad(set_to_none=True)
            alpha_loss.backward()
            alpha_opt.step()
          else:
            a_loss = -q1(s_b, actor(s_b)).mean()
          if teacher is not None:
            with torch.no_grad():
              reference = (teacher(s_b) / action_bound).clamp(-1, 1)
            policy_action = (
              actor.sample(s_b, deterministic=True)[0]
              if isinstance(actor, ActorSAC)
              else actor(s_b)
            )
            a_loss = a_loss + args.teacher_weight * F.mse_loss(policy_action, reference)
          a_opt.zero_grad(set_to_none=True)
          a_loss.backward()
          a_opt.step()

          with torch.no_grad():
            if actor_prior is not None:
              for current, initial in zip(
                actor.parameters(), actor_prior.parameters(), strict=True
              ):
                current.lerp_(initial, args.actor_prior_mix)
            for p_new, p_old in zip(
              actor.parameters(), actor_t.parameters(), strict=True
            ):
              p_old.mul_(1 - args.tau).add_(p_new, alpha=args.tau)
            for p_new, p_old in zip(q1.parameters(), q1_t.parameters(), strict=True):
              p_old.mul_(1 - args.tau).add_(p_new, alpha=args.tau)
            for p_new, p_old in zip(q2.parameters(), q2_t.parameters(), strict=True):
              p_old.mul_(1 - args.tau).add_(p_new, alpha=args.tau)

    if total >= next_log or total >= args.total_steps:
      elapsed = time.time() - t0
      mean_ret = sum(done_ep_rets) / max(len(done_ep_rets), 1)
      rec = {
        "steps": total,
        "mean_episode_return": round(mean_ret, 3),
        "episodes_done": episodes_done,
        "gradient_updates": update_count,
        "elapsed_s": round(elapsed, 1),
        "steps_per_s": round(total / max(elapsed, 1e-6)),
        "q_loss": round(float(q1_loss.item()), 4),
        "actor_loss": round(float(a_loss.item()), 4),
      }
      if isinstance(actor, ActorSAC):
        rec["alpha"] = round(float(log_alpha.exp().item()), 4)
      with open(metrics_path, "a") as f:
        f.write(json.dumps(rec) + "\n")
      print(
        f"[{args.algo}/{short}] {total / 1e6:.0f}M steps | ret {mean_ret:.1f} | q {rec['q_loss']:.3f} | {rec['steps_per_s'] // 1000}k steps/s | {elapsed / 60:.1f}min"
      )
      next_log += args.log_every

      ck = {
        "actor": actor.state_dict(),
        "q1": q1.state_dict(),
        "q2": q2.state_dict(),
        "obs_norm": obs_norm.state_dict(),
        "teacher_residual": actor.residual_scale,
      }
      torch.save(ck, out_dir / "latest.pt")
      if total >= next_snapshot and total < args.total_steps:
        torch.save(ck, out_dir / f"steps_{total}.pt")
        next_snapshot += 15_000_000
      if mean_ret > best and episodes_done > 10:
        best = mean_ret
        torch.save(ck, out_dir / "best.pt")

  # Final deterministic evaluation on the training env (fresh reset).
  obs_td, _ = env.reset()
  eval_ret = torch.zeros(n_envs, device=device)
  eval_dones = []
  for _ in range(1000):
    with torch.no_grad():
      if isinstance(actor, ActorSAC):
        action, _ = actor.sample(obs_norm(obs_td["actor"]), deterministic=True)
      else:
        action = actor(obs_norm(obs_td["actor"]))
    obs_td, rew, done, _ = env.step(action * action_bound)
    eval_ret += rew
    if done.any():
      eval_dones.extend(eval_ret[done.bool()].tolist())
      eval_ret[done.bool()] = 0.0
  eval_mean = sum(eval_dones) / max(len(eval_dones), 1)
  summary = {
    "algo": args.algo,
    "task": args.task,
    "teacher_initialized": args.teacher is not None,
    "teacher_residual": actor.residual_scale,
    "action_bound": action_bound,
    "total_steps": total,
    "final_eval_return": round(eval_mean, 3),
    "eval_episodes": len(eval_dones),
    "elapsed_s": round(time.time() - t0, 1),
  }
  with open(out_dir / "eval_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
  print(
    f"[{args.algo}/{short}] FINAL deterministic eval return: {eval_mean:.2f} over {len(eval_dones)} episodes"
  )
  torch.save(
    {
      "actor": actor.state_dict(),
      "q1": q1.state_dict(),
      "q2": q2.state_dict(),
      "obs_norm": obs_norm.state_dict(),
      "teacher_residual": actor.residual_scale,
    },
    out_dir / "final.pt",
  )
  env.close()


if __name__ == "__main__":
  main()
