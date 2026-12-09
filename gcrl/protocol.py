"""Shared evaluation and reporting settings for the AntMaze comparison."""

ENV_NAME = "antmaze-giant-navigate-v0"
CHECKPOINTS = (100_000, 200_000, 400_000)
GOAL_IDS = (1, 2, 3, 4, 5)
ALGORITHMS = ("c51", "trl")
