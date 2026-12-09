"""Train one offline multi-goal agent and evaluate shared OGBench goals."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

from flax import serialization
import jax
import numpy as np
import ogbench

from .agent import C51Agent, c51_config
from .data import c51_batch
from .protocol import ALGORITHMS, CHECKPOINTS, ENV_NAME, GOAL_IDS
from .vendor.trl.agent import TRLAgent, get_config as trl_config
from .vendor.trl.datasets import Dataset, GCDataset


def goal_sampler(dataset, gamma):
    """Use the official TRL hindsight sampler for both methods."""
    config = trl_config()
    config.discount = gamma
    config.dataset.actor_p_trajgoal = 1.0
    config.dataset.actor_p_randomgoal = 0.0
    config.dataset.actor_geom_sample = False
    config.dataset.gc_negative = False
    # OGBench compact terminals marks both the last transition and the final
    # observation. TRL expects only the final observation to mark a boundary.
    trajectory_ends = (dataset["valids"] == 0).astype(dataset["terminals"].dtype)
    return GCDataset(Dataset.create(**{**dataset, "terminals": trajectory_ends}), config)


def build_agent(args, sampler, example):
    if args.algorithm == "c51":
        config = c51_config(args.n_step, args.gamma, args.flow_bc_weight)
        config.batch_size = args.batch_size
        if args.smoke:
            config.actor_hidden_dims = config.value_hidden_dims = (32, 32)
        observation = np.concatenate((example["observations"][0], example["actor_goals"][0]))
        return C51Agent.create(args.seed, observation, example["actions"][0], config)

    config = sampler.config
    config.batch_size = args.batch_size
    config.actor_hidden_dims = config.value_hidden_dims = (32, 32) if args.smoke else (512, 512, 512)
    config.pe_type = "rpg"
    config.oracle_distill = False
    config.rpg.alpha = 0.7
    return TRLAgent.create(args.seed, example, config)


def evaluate(env, policy, seed, episodes, rollout_limit=None):
    """Use paired reset seeds and keep evaluation RNG out of training sampling."""
    train_rng_state = np.random.get_state()
    try:
        scores = {}
        for task_id in GOAL_IDS:
            successes = []
            for episode in range(episodes):
                env_seed, policy_seed = np.random.SeedSequence([seed, task_id, episode]).generate_state(2)
                np.random.seed(int(env_seed))
                env.action_space.seed(int(env_seed))
                obs, info = env.reset(seed=int(env_seed), options={"task_id": task_id})
                goal = info["goal"]
                key = jax.random.PRNGKey(policy_seed)
                steps = 0
                while True:
                    key, action_key = jax.random.split(key)
                    action = np.asarray(policy(obs, goal, action_key))
                    obs, _, terminated, truncated, info = env.step(np.clip(action, -1, 1))
                    steps += 1
                    if terminated or truncated or (rollout_limit is not None and steps >= rollout_limit):
                        successes.append(float(info["success"]))
                        break
            scores[f"task{task_id}"] = float(np.mean(successes))
        scores["overall"] = float(np.mean(list(scores.values())))
        return scores
    finally:
        np.random.set_state(train_rng_state)


def train(args):
    dataset_path = args.dataset_dir / f"{ENV_NAME}.npz"
    validation_path = args.dataset_dir / f"{ENV_NAME}-val.npz"
    for path in (dataset_path, validation_path):
        if not path.is_file():
            raise FileNotFoundError(f"Place the official OGBench file at {path}")
    run_dir = args.out / args.algorithm / f"seed_{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=False)

    env, dataset, _ = ogbench.make_env_and_datasets(
        ENV_NAME, dataset_path=str(dataset_path), compact_dataset=True
    )
    try:
        dataset = dict(dataset)
        dataset["actions"] = np.clip(dataset["actions"], -1 + 1e-5, 1 - 1e-5)
        if tuple(range(1, len(env.unwrapped.task_infos) + 1)) != GOAL_IDS:
            raise RuntimeError("Expected the five official AntMaze Giant goals.")

        np.random.seed(args.seed)
        sampler = goal_sampler(dataset, args.gamma)
        example_start = np.array([sampler.dataset.valid_idxs[0]])
        example = sampler.sample(1, idxs=example_start)
        agent = build_agent(args, sampler, example)

        checkpoints = (1, 2) if args.smoke else CHECKPOINTS
        with dataset_path.open("rb") as train_file:
            dataset_sha256 = hashlib.file_digest(train_file, "sha256").hexdigest()
        config = {
            "env_name": ENV_NAME,
            "algorithm": args.algorithm,
            "seed": args.seed,
            "dataset_path": str(dataset_path.resolve()),
            "dataset_sha256": dataset_sha256,
            "gamma": args.gamma,
            "batch_size": args.batch_size,
            "checkpoints": list(checkpoints),
            "eval_episodes_per_goal": args.eval_episodes,
            "smoke": args.smoke,
            "agent": dict(agent.config),
            "goal_sampler": sampler.config.dataset.to_dict(),
        }
        (run_dir / "config.json").write_text(json.dumps(config, indent=2, default=dict) + "\n")

        if args.algorithm == "c51":
            def sample_policy(current, obs, goal, key):
                return current.sample_goal_actions(obs, goal, key)
        else:
            def sample_policy(current, obs, goal, key):
                return current.sample_actions(obs, goals=goal, seed=key, temperature=0.0)

        print(f"{args.algorithm} seed {args.seed} on {jax.devices()} -> {run_dir}", flush=True)
        started = time.monotonic()
        with (run_dir / "eval.csv").open("w", newline="") as handle:
            written = csv.DictWriter(handle, fieldnames=["step", *(f"task{i}" for i in GOAL_IDS), "overall"])
            written.writeheader()
            for step in range(1, checkpoints[-1] + 1):
                starts = sampler.dataset.get_random_idxs(args.batch_size)
                batch = sampler.sample(args.batch_size, idxs=starts)
                if args.algorithm == "c51":
                    batch = c51_batch(batch, starts, sampler, args.n_step, args.gamma)
                agent, metrics = agent.update(batch)
                if step == 1 or step % 10_000 == 0 or step in checkpoints:
                    loss = float(np.asarray(metrics["critic/critic_loss" if args.algorithm == "c51" else "critic/total_loss"]))
                    if not np.isfinite(loss):
                        raise FloatingPointError(f"Non-finite critic loss at update {step}: {loss}")
                    print(f"update={step} critic_loss={loss:.5g} elapsed={time.monotonic() - started:.1f}s", flush=True)
                if step in checkpoints:
                    checkpoint = run_dir / f"checkpoint_{step}.msgpack"
                    temporary = checkpoint.with_suffix(".tmp")
                    temporary.write_bytes(serialization.to_bytes(agent))
                    temporary.replace(checkpoint)
                    scores = evaluate(
                        env, lambda obs, goal, key: sample_policy(agent, obs, goal, key),
                        args.seed, args.eval_episodes, rollout_limit=8 if args.smoke else None,
                    )
                    written.writerow({"step": step, **scores})
                    handle.flush()
                    print(f"evaluation update={step} success={scores['overall']:.1%}", flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", required=True, choices=ALGORITHMS)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-step", type=int, default=8, help="C51 backup horizon.")
    parser.add_argument("--gamma", type=float, default=0.999)
    parser.add_argument("--flow-bc-weight", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--eval-episodes", type=int)
    parser.add_argument("--smoke", action="store_true", help="Two small updates and capped rollouts for wiring checks.")
    args = parser.parse_args()
    if args.out is None:
        args.out = Path("runs/smoke" if args.smoke else "runs/formal")
    if args.batch_size is None:
        args.batch_size = 8 if args.smoke else 1024
    if args.eval_episodes is None:
        args.eval_episodes = 1 if args.smoke else 50
    if min(args.n_step, args.batch_size, args.eval_episodes) < 1 or not 0 < args.gamma < 1:
        parser.error("Use positive n-step, batch size, evaluation episodes, and 0 < gamma < 1.")
    if args.seed < 0 or not np.isfinite(args.flow_bc_weight) or args.flow_bc_weight < 0:
        parser.error("Use a nonnegative seed and a finite, nonnegative flow BC weight.")
    train(args)


if __name__ == "__main__":
    main()
