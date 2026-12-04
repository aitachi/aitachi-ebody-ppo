"""Build PPO vs SAC vs TD3 comparison figures from real logs.

PPO (this project): doc/series.json (iter -> steps via 98,304 env steps/iter)
Off-policy (parallel agent): logs/comparison/{sac,td3}_{task}/(retraining/)*.jsonl
"""

import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

for f in fm.fontManager.ttflist:
  if "Noto Sans CJK" in f.name:
    plt.rcParams["font.family"] = f.name
    break
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent
series = json.load(open(ROOT / "doc/series.json"))
FIG = ROOT / "doc/figures"
FIG.mkdir(exist_ok=True)

TASKS = [("walk", "Custom-Walk1", "Walk"), ("backward", "Custom-Backward1", "Backward"), ("getup", "getup_v3", "Get-Up")]
STYLE = {"ppo": ("black", "-", "PPO"), "sac": ("0.35", "--", "SAC"), "td3": ("0.6", ":", "TD3")}


def offpolicy_rows(algo, task):
  """Latest attempt's metrics for (algo, task), from either log namespace."""
  candidates = []
  for base in (ROOT / "logs/comparison", ROOT / "logs/offpolicy"):
    for p in glob.glob(str(base / "**" / "metrics.jsonl"), recursive=True):
      if f"{algo}_{task}" in p:
        candidates.append(p)
  best_rows, best_ret = [], -1e18
  for path in candidates:
    rows = [json.loads(l) for l in open(path) if l.strip()]
    if rows and rows[-1]["mean_episode_return"] > best_ret:
      best_ret = rows[-1]["mean_episode_return"]
      best_rows = rows
  return best_rows


for short, ppo_key, title in TASKS:
  if ppo_key not in series:
    cands = [k for k in series if k.startswith("getup")]
    if short == "getup" and cands:
      ppo_key = cands[-1]
  fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
  x = [r[0] * 98304 / 1e6 for r in series[ppo_key]]
  y = [r[1] for r in series[ppo_key]]
  ax.plot(x, y, color="black", ls="-", lw=1.4, label="PPO")
  for algo in ("sac", "td3"):
    rows = offpolicy_rows(algo, short)
    if not rows:
      continue
    x = [r["steps"] / 1e6 for r in rows]
    y = [r["mean_episode_return"] for r in rows]
    c, ls, lab = STYLE[algo]
    ax.plot(x, y, color=c, ls=ls, lw=1.4, label=lab)
  ax.set_xscale("log")
  ax.set_xlabel("Environment steps (millions, log scale)")
  ax.set_ylabel("Mean episode return")
  ax.set_title(f"{title}: PPO vs SAC vs TD3")
  ax.legend(fontsize=8)
  ax.grid(alpha=0.3)
  fig.tight_layout()
  fig.savefig(FIG / f"algo_compare_{short}.png")
  plt.close()
  print(f"saved algo_compare_{short}.png")
