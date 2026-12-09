"""Categorical Bellman projection shared by VAN-Flow and offline C51."""

import jax.numpy as jnp


def project_distribution(support, next_probs, rewards, discounts):
    """Shift, clip, and linearly project each atom onto the fixed support."""
    num_atoms = support.shape[0]
    lower, upper = support[0], support[-1]
    spacing = (upper - lower) / (num_atoms - 1)
    shifted = rewards[:, None] + discounts[:, None] * support
    locations = (jnp.clip(shifted, lower, upper) - lower) / spacing
    left = jnp.clip(jnp.floor(locations).astype(jnp.int32), 0, num_atoms - 1)
    right = jnp.clip(jnp.ceil(locations).astype(jnp.int32), 0, num_atoms - 1)
    right_weight = locations - left
    left_weight = right - locations + (left == right)
    rows = jnp.arange(rewards.shape[0])[:, None]
    projected = jnp.zeros_like(next_probs)
    projected = projected.at[rows, left].add(next_probs * left_weight)
    projected = projected.at[rows, right].add(next_probs * right_weight)
    return projected / (projected.sum(axis=-1, keepdims=True) + 1e-12)
