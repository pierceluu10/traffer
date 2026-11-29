"""Benchmark every controller on held-out seeds and write results/benchmark.json.

    python -m rl.evaluate
"""
import json
from pathlib import Path

import numpy as np

from rl.policy import DEFAULT_WEIGHTS, load_policy, policy_controller
from sim.city import CityConfig
from sim.controllers import CONTROLLERS
from sim.episode import Controller, run_episode

EVALUATION_SEEDS = tuple(range(30_000, 30_010))  # never used for training or validation
REPORTED_METRICS = ("average_wait", "max_wait", "throughput_per_hour")
RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "benchmark.json"


def benchmark(controllers: dict[str, Controller], seeds: tuple[int, ...], config: CityConfig) -> dict:
    results = {}
    for name, controller in controllers.items():
        runs = [run_episode(controller, seed, config) for seed in seeds]
        results[name] = {
            metric: {
                "mean": float(np.mean([run[metric] for run in runs])),
                "std": float(np.std([run[metric] for run in runs])),
                "per_seed": [run[metric] for run in runs],
            }
            for metric in REPORTED_METRICS
        }
    return {"seeds": list(seeds), "controllers": results}


def markdown_table(results: dict) -> str:
    lines = ["| Controller | Avg wait (s) | Worst wait (s) | Throughput (veh/h) |", "|---|---|---|---|"]
    for name, metrics in results["controllers"].items():
        cells = [f"{metrics[metric]['mean']:.1f} ± {metrics[metric]['std']:.1f}" for metric in REPORTED_METRICS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    controllers = dict(CONTROLLERS)
    controllers["rl"] = policy_controller(load_policy(DEFAULT_WEIGHTS))
    results = benchmark(controllers, EVALUATION_SEEDS, CityConfig())
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print(markdown_table(results))


if __name__ == "__main__":
    main()
