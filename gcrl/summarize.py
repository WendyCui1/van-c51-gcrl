"""Aggregate paired seeds at the three planned checkpoints."""

import argparse
import csv
import json
from pathlib import Path
import statistics

from .protocol import ALGORITHMS, CHECKPOINTS, ENV_NAME


def read_algorithm(root, algorithm):
    results = {}
    agent_configs = set()
    for directory in sorted((root / algorithm).glob("seed_*")):
        config = json.loads((directory / "config.json").read_text())
        if config["smoke"] or config["env_name"] != ENV_NAME or config["algorithm"] != algorithm:
            raise ValueError(f"Unexpected experiment configuration in {directory}")
        if algorithm == "c51" and config["agent"]["agent_name"] != "c51_td":
            raise ValueError(f"{directory} is from the previous flow actor experiment. Use critic-only C51 results.")
        with (directory / "eval.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        scores = {int(row["step"]): 100 * float(row["overall"]) for row in rows}
        if len(rows) != len(CHECKPOINTS) or set(scores) != set(CHECKPOINTS):
            raise ValueError(f"Incomplete or duplicated checkpoint results in {directory}")
        agent_configs.add(json.dumps(config["agent"], sort_keys=True))
        protocol = (
            config["dataset_sha256"],
            config["gamma"],
            config["batch_size"],
            config["eval_episodes_per_goal"],
            json.dumps(config["goal_sampler"], sort_keys=True),
        )
        results[int(config["seed"])] = (scores, protocol)
    if len(agent_configs) > 1:
        raise ValueError(f"Use a separate output directory for each {algorithm} configuration.")
    return results


def compare(root):
    c51, trl = (read_algorithm(root, algorithm) for algorithm in ALGORITHMS)
    if not c51 or c51.keys() != trl.keys():
        raise ValueError("Both algorithms must have results for the same nonempty seed set.")
    if len({protocol for _, protocol in [*c51.values(), *trl.values()]}) != 1:
        raise ValueError("Match the training data, discount, batch size, episode count, and goal sampler across runs.")
    for step in CHECKPOINTS:
        c51_scores = [c51[seed][0][step] for seed in sorted(c51)]
        trl_scores = [trl[seed][0][step] for seed in sorted(trl)]
        differences = [a - b for a, b in zip(c51_scores, trl_scores)]
        yield {
            "step": step,
            "seeds": len(c51_scores),
            "c51_success_pct": statistics.mean(c51_scores),
            "c51_sd_pct": statistics.stdev(c51_scores) if len(c51_scores) > 1 else "",
            "trl_success_pct": statistics.mean(trl_scores),
            "trl_sd_pct": statistics.stdev(trl_scores) if len(trl_scores) > 1 else "",
            "c51_minus_trl_pp": statistics.mean(differences),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    rows = list(compare(args.root))
    output = args.root / "comparison.csv"
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(output)


if __name__ == "__main__":
    main()
