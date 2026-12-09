"""Construct goal-conditioned batches from OGBench compact trajectories."""

import numpy as np


def hindsight_targets(starts, goals, trajectory_ends, n_step, gamma):
    """Return bootstrap state indices, accumulated rewards, and discounts.

    Like TRL, success at the current state is worth 1; a goal exactly k
    transitions away is worth gamma**k if reached before or at the backup
    boundary. Offline episode cuts cap the lookahead without crossing into
    the next episode. Without a goal hit, bootstrap from the last valid state.
    """
    ends = np.minimum(starts + n_step, trajectory_ends)
    hit = (starts <= goals) & (goals <= ends)
    ends = np.where(hit, goals, ends)
    weights = (gamma ** (ends - starts)).astype(np.float32)
    return ends, np.where(hit, weights, 0), np.where(hit, 0, weights)


def c51_batch(batch, starts, dataset, n_step, gamma):
    """Adapt an official TRL minibatch to the VAN one-action flow interface."""
    trajectory_ends = dataset.terminal_locs[np.searchsorted(dataset.terminal_locs, starts)]
    ends, rewards, discounts = hindsight_targets(
        starts, starts + batch["value_offsets"], trajectory_ends, n_step, gamma
    )
    return {
        "observations": np.concatenate((batch["observations"], batch["actor_goals"]), axis=-1),
        "critic_observations": np.concatenate((batch["observations"], batch["value_goals"]), axis=-1),
        "next_observations": np.concatenate((dataset.get_observations(ends), batch["value_goals"]), axis=-1),
        "actions": batch["actions"][:, None, :],
        "rewards": rewards,
        "discounts": discounts,
    }
