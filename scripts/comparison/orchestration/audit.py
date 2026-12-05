"""Record a 15-minute audit of all G1 experiment runs."""
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

TASKS = ("walk", "backward", "dance", "getup")
ALGOS = ("ppo", "td3", "sac")
TRAIN_ERRORS = re.compile(r"Traceback|OutOfMemoryError|CUDA error|RuntimeError:|ValueError:")


def inspect_run(log, folder):
    if not log.is_file():
        return {"state": "queued"}
    with log.open("rb") as file:
        file.seek(max(0, log.stat().st_size - 128_000))
        tail = file.read().decode(errors="replace")
    iterations = re.findall(r"Learning iteration\s+(\d+)/(\d+)", tail)
    step_lines = re.findall(r"\[(?:sac|td3)/[^\]]+\]\s+(\d+)M steps.*", tail)
    evals = list((folder / "eval").glob("*.json"))
    checkpoints = [path.name for path in sorted(folder.glob("model_*.pt"))]
    return {
        "state": "complete" if (folder / "completed").exists() else
                 "error" if TRAIN_ERRORS.search(tail) else
                 "evaluating" if (folder / "trained").exists() else "training",
        "iterations": iterations[-1] if iterations else None,
        "latest_million_steps": int(step_lines[-1]) if step_lines else None,
        "last_update_seconds_ago": round(time.time() - log.stat().st_mtime),
        "last_timing": re.findall(r"(?:ETA|Computation):[^\n]+", tail)[-2:],
        "checkpoints": checkpoints[-5:],
        "final_checkpoint": (folder / "final.pt").exists(),
        "evaluations": len(evals),
        "failure_lines": [line for line in tail.splitlines() if TRAIN_ERRORS.search(line)][-5:],
    }


def audit(root):
    gpu = {}
    for path in sorted(root.glob("gpu-*.csv")):
        with path.open() as file:
            samples = list(csv.reader(file))[1:][-180:]
        parsed = [(int(row[1].split()[0]), int(row[2].split()[0])) for row in samples if len(row) >= 4]
        if parsed:
            gpu[path.stem.removeprefix("gpu-")] = {
                "samples": len(parsed),
                "avg_utilization": round(sum(pair[0] for pair in parsed) / len(parsed), 1),
                "latest_utilization": parsed[-1][0],
                "peak_memory_mib": max(pair[1] for pair in parsed),
            }
    runs = {}
    for task in TASKS:
        for algo in ALGOS:
            name = f"{algo}_{task}"
            runs[name] = inspect_run(root / name / "run.log", root / name)
    for task in ("dance", "getup"):
        name = f"refine_{task}"
        runs[name] = inspect_run(root / f"refine-{task}.stdout", root / "refined" / task)
        acceptance = root / "approved" / task / "acceptance.json"
        if not acceptance.is_file():
            acceptance = root / "refined" / task / "acceptance.json"
        if acceptance.is_file():
            runs[name]["acceptance"] = json.loads(acceptance.read_text())
            runs[name]["state"] = "accepted" if (acceptance.parent / "visual-pass").is_file() else "awaiting_visual_review"
    rollouts = {}
    for folder in sorted((root / "rollouts").glob("*")):
        if not folder.is_dir():
            continue
        review = folder / "review.json"
        rollouts[folder.name] = {
            "recorded": (folder / "recorded").is_file(),
            "recording_failed": (folder / "recording-failed").is_file(),
            "review_passed": json.loads(review.read_text())["pass"] if review.is_file() else None,
        }
    retries = {}
    for path in sorted((root / "retraining").glob("*")):
        if not path.is_dir():
            continue
        log = path / "run.log"
        if not log.exists():
            log = path / "run.stdout"
        retries[path.name] = inspect_run(log, path)
        if path.name.endswith("_interrupted_1") or path.name.endswith(("_v1", "_v2")):
            retries[path.name]["state"] = "archived"
        if (path / "acceptance.json").is_file() and retries[path.name]["state"] != "archived":
            retries[path.name]["state"] = "evaluated"
            retries[path.name]["acceptance"] = json.loads((path / "acceptance.json").read_text())
    disk = shutil.disk_usage(root)
    row = {
        "checked_at": datetime.now().astimezone().isoformat(),
        "gpu": gpu,
        "host": {"load_average": os.getloadavg(), "free_disk_gib": round(disk.free / 2**30, 1)},
        "runs": runs,
        "retraining": retries,
        "rollouts": rollouts,
    }
    with (root / "audit.jsonl").open("a") as file:
        file.write(json.dumps(row) + "\n")
    print(json.dumps(row, indent=2), flush=True)
    return (root / "published").is_file()


if __name__ == "__main__":
    root = Path(sys.argv[1])
    while not audit(root):
        time.sleep(900)
