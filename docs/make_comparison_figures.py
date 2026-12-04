"""Generate benchmark charts and tables from held-out evaluations."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TASKS = {
    "walk": ("Walk", "mean_abs_vx_error_m_s", "Velocity MAE (m/s)"),
    "backward": ("Backward", "mean_abs_vx_error_m_s", "Velocity MAE (m/s)"),
    "dance": ("Stepping dance", "success_rate", "Success (%)"),
    "getup": ("Ground-supported get-up", "success_rate", "Success (%)"),
}
ALGORITHMS = {"ppo": ("-", "o", "0.1"), "td3": ("--", "s", "0.35"), "sac": (":", "^", "0.55")}
FINAL_STEPS = 60_063_744


def read_evaluations(logs):
    data = {}
    for label in TASKS:
        for algo in ALGORITHMS:
            evaluation = "eval_verified" if label == "dance" else "eval"
            path = logs / f"{algo}_{label}" / evaluation
            rows = []
            for result in sorted(path.glob("*.json"), key=lambda file: int(file.stem)):
                row = json.loads(result.read_text())
                if row["seed"] != 2026 or row["episodes"] != 64:
                    raise ValueError(f"Unexpected evaluation protocol in {result}")
                rows.append((int(result.stem), row))
            if rows and rows[-1][0] == FINAL_STEPS:
                rows = [(step, row) for step, row in rows
                        if step == FINAL_STEPS or step < FINAL_STEPS - 1_000_000]
            data[label, algo] = rows
    return data


def plot(data, figures):
    fig, axes = plt.subplots(4, 2, figsize=(8, 9), layout="constrained")
    for (label, (title, key, units)), (left, right) in zip(
        TASKS.items(), axes, strict=True
    ):
        for axis, metric, ylabel in ((left, "mean_return", "Episode return"), (right, key, units)):
            available = False
            for algo, (style, marker, gray) in ALGORITHMS.items():
                rows = data[label, algo]
                if not rows:
                    continue
                available = True
                scale = 100 if metric == "success_rate" else 1
                axis.plot(
                    [step / 1e6 for step, _ in rows],
                    [row[metric] * scale for _, row in rows],
                    label=algo.upper(),
                    color=gray,
                    linestyle=style,
                    marker=marker,
                    markersize=4,
                )
            if available:
                axis.legend(loc="best", frameon=False, fontsize=7)
            else:
                axis.text(0.5, 0.5, "Evaluation pending", ha="center", va="center",
                          transform=axis.transAxes, color="0.4")
            axis.set(xlim=(0, 62), title=title, ylabel=ylabel)
            if metric == "success_rate":
                axis.set_ylim(0, 100)
            axis.grid(alpha=0.23)
    for axis in axes[-1]:
        axis.set_xlabel("Environment steps (millions)")
    figures.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(figures / f"algo_benchmark.{suffix}", dpi=180)
    plt.close(fig)


def format_rows(data):
    rows = []
    for label, (title, metric, _) in TASKS.items():
        for algo in ALGORITHMS:
            result = dict(data[label, algo]).get(FINAL_STEPS)
            if result is None:
                rows.append((title, algo.upper(), "-", "-", "-"))
                continue
            score = f"{result[metric]:.3f} m/s" if metric != "success_rate" else f"{result[metric]:.1%}"
            aux = (
                f"{result['full_length_rate']:.1%} full-length"
                if label in {"walk", "backward"}
                else f"{result['contact_phase_agreement']:.1%} phase match"
                if label == "dance"
                else f"{result['grounded_rate']:.1%} grounded"
            )
            rows.append((title, algo.upper(), f"{result['mean_return']:.2f}", score, aux))
    return rows


def accepted_repairs(logs):
    output = []
    for task, (title, metric, _) in TASKS.items():
        for algo in ALGORITHMS:
            prefix = f"{algo}_{task}_attempt_"
            attempts = sorted(
                (logs / "rollouts").glob(f"{prefix}*"),
                key=lambda folder: int(folder.name.removeprefix(prefix)),
            )
            for folder in attempts:
                review = folder / "review.json"
                if not review.exists():
                    continue
                verdict = json.loads(review.read_text())
                if not verdict["pass"]:
                    continue
                result = verdict["evaluation"]
                primary = (
                    f"{result[metric]:.3f} m/s" if metric != "success_rate"
                    else f"{result[metric]:.1%}"
                )
                output.append((title, algo.upper(), folder.name.rsplit("_", 1)[-1],
                               f"{result['success_rate']:.1%}", primary))
                break
    return output


def write_results(repo, rows, results_available, repairs):
    docs = repo / "docs"
    latex = [
        r"\subsection{同预算评估结果}",
        r"前进和倒退的主指标为纵向速度 MAE，舞蹈和起身的主指标为验收成功率。每行记录该组合在固定预算终点的独立评估。",
        r"\begin{center}\small",
        r"\begin{tabular}{@{}llrrl@{}}\toprule",
        r"任务 & 算法 & 回报 & 主指标 & 补充指标\\\midrule",
    ]
    latex.extend(" & ".join(value.replace("%", chr(92) + "%") for value in row) + chr(92) * 2 for row in rows)
    latex.extend([r"\bottomrule\end{tabular}\end{center}"])
    if repairs:
        latex.extend([
            r"\subsection{修正重训与视频验收}",
            r"下列为独立的 PPO 热启动纠正实验。使用经验证的 PPO 策略初始化，增加约一千万环境步。"
            r"这些回报和指标单独报告，原同预算训练结果保留。",
            r"\begin{center}\small",
            r"\begin{tabular}{@{}lllrr@{}}\toprule",
            r"任务 & 算法 & 重训序号 & 成功率 & 主指标" + chr(92) * 2 + r"\midrule",
        ])
        latex.extend(" & ".join(value.replace("%", chr(92) + "%") for value in row)
                     + chr(92) * 2 for row in repairs)
        latex.extend([r"\bottomrule\end{tabular}\end{center}"])

    if results_available:
        latex.extend([
            r"\clearpage",
            r"\begin{center}",
            r"\includegraphics[height=0.81\textheight,width=\linewidth,keepaspectratio]{figures/algo_benchmark.pdf}",
            r"\par\small 各检查点的独立评估回报和任务指标。",
            r"\end{center}",
            r"\clearpage",
        ])
    (docs / "comparison_results.tex").write_text("\n".join(latex) + "\n")

    readme = repo / "README.md"
    start = "<!-- benchmark-results -->"
    end = "<!-- /benchmark-results -->"
    content = readme.read_text()
    lines = [
        start, "", "| Task | Algorithm | Mean return | Primary metric | Secondary metric |",
        "|---|---|---:|---:|---|",
        *("| " + " | ".join(row) + " |" for row in rows),
        "",
    ]
    if any(row[2] == "-" for row in rows):
        lines.extend(["A dash marks a final evaluation that is pending.", ""])
    if results_available:
        lines.extend(["![Held-out performance by environment steps](docs/figures/algo_benchmark.png)", ""])
    if repairs:
        lines.extend([
            "### Corrective training and accepted rollouts",
            "",
            "These are separate PPO-initialized corrective runs with roughly 10 million additional environment steps.",
            "",
            "| Task | Algorithm | Attempt | Success rate | Primary metric |",
            "|---|---|---:|---:|---:|",
            *("| " + " | ".join(row) + " |" for row in repairs),
            "",
        ])
    lines.append(end)
    block = "\n".join(lines)
    if start in content:
        left, remainder = content.split(start, 1)
        _, right = remainder.split(end, 1)
        content = left + block + right
    else:
        heading = "## The two failures that taught the most"
        content = content.replace(heading, block + "\n\n" + heading, 1)
    readme.write_text(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    data = read_evaluations(args.logs)
    available = any(data.values())
    if available:
        plot(data, args.repo / "docs" / "figures")
    write_results(args.repo, format_rows(data), available, accepted_repairs(args.logs))


if __name__ == "__main__":
    main()
