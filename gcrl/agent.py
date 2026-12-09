"""Actor-free C51 with n-step TD for continuous goal-conditioned control."""

from typing import Any

import flax
import jax
import jax.numpy as jnp
from ml_collections import ConfigDict
import optax

from utils.categorical import project_distribution
from utils.flax_utils import TrainState, nonpytree_field
from utils.networks import MLP


def greedy_box_action(score, key, batch_shape, action_dim, samples=32, elites=8, rounds=3, std_floor=0.05):
    """Approximate the greedy action in [-1, 1]^action_dim using CEM."""
    key, uniform_key = jax.random.split(key)
    candidates = jax.random.uniform(
        uniform_key, (*batch_shape, samples, action_dim), minval=-1.0, maxval=1.0
    )

    def refine(_, state):
        rng, actions = state
        rng, draw_key = jax.random.split(rng)
        _, elite_indices = jax.lax.top_k(score(actions), elites)
        top = jnp.take_along_axis(actions, elite_indices[..., None], axis=-2)
        mean = top.mean(axis=-2, keepdims=True)
        std = jnp.maximum(top.std(axis=-2, keepdims=True), std_floor)
        draws = jax.random.normal(draw_key, (*batch_shape, samples - 1, action_dim))
        proposals = jnp.clip(mean + std * draws, -1.0, 1.0)
        return rng, jnp.concatenate((top[..., :1, :], proposals), axis=-2)

    _, candidates = jax.lax.fori_loop(0, rounds - 1, refine, (key, candidates))
    best = jnp.argmax(score(candidates), axis=-1, keepdims=True)
    return jnp.take_along_axis(candidates, best[..., None], axis=-2).squeeze(-2)


class C51Agent(flax.struct.PyTreeNode):
    """One categorical critic and its frozen Bellman target."""

    rng: Any
    network: TrainState
    target_params: Any
    z: Any
    config: Any = nonpytree_field()

    def logits(self, observations, actions, params=None):
        return self.network(jnp.concatenate((observations, actions), axis=-1), params=params)

    def greedy_action(self, observations, key, params):
        def score(actions):
            expanded = jnp.broadcast_to(observations[..., None, :], (*actions.shape[:-1], observations.shape[-1]))
            probs = jax.nn.softmax(self.logits(expanded, actions, params), axis=-1)
            return jnp.sum(probs * self.z, axis=-1)

        return greedy_box_action(
            score, key, observations.shape[:-1], self.config["action_dim"],
            samples=self.config["search_samples"], elites=self.config["search_elites"],
            rounds=self.config["search_rounds"], std_floor=self.config["search_std_floor"],
        )

    def categorical_projection(self, next_probs, rewards, discounts):
        return project_distribution(self.z, next_probs, rewards, discounts)

    @jax.jit
    def sample_goal_actions(self, observations, goals, rng):
        return self.greedy_action(jnp.concatenate((observations, goals), axis=-1), rng, self.network.params)

    @jax.jit
    def update(self, batch):
        rng, backup_key = jax.random.split(self.rng)
        next_obs = batch["next_observations"]
        next_actions = self.greedy_action(next_obs, backup_key, self.target_params)
        next_probs = jax.nn.softmax(self.logits(next_obs, next_actions, self.target_params), axis=-1)
        target = self.categorical_projection(next_probs, batch["rewards"], batch["discounts"])

        def loss_fn(params):
            logits = self.logits(batch["observations"], batch["actions"], params)
            loss = optax.softmax_cross_entropy(logits, target).mean()
            return loss, {"critic/critic_loss": loss}

        network, metrics = self.network.apply_loss_fn(loss_fn)
        target_params = jax.lax.cond(
            self.network.step % self.config["target_update_interval"] == 0,
            lambda: network.params, lambda: self.target_params,
        )
        return self.replace(rng=rng, network=network, target_params=target_params), metrics

    @classmethod
    def create(cls, seed, ex_observations, ex_actions, config):
        rng, init_key = jax.random.split(jax.random.PRNGKey(seed))
        config = flax.core.freeze({**config, "action_dim": ex_actions.shape[-1]})
        model = MLP((*config["hidden_dims"], config["num_atoms"]), activations=jax.nn.relu)
        example = jnp.concatenate((ex_observations, ex_actions), axis=-1)
        params = model.init(init_key, example)["params"]
        network = TrainState.create(model, params, tx=optax.adam(config["lr"]))
        support = jnp.linspace(config["v_min"], config["v_max"], config["num_atoms"])
        return cls(rng, network, params, support, config)


def c51_config(n_step=8, gamma=0.999):
    return ConfigDict({
        "agent_name": "c51_td",
        "hidden_dims": (512, 512, 512, 512),
        "num_atoms": 51,
        "v_min": 0.0,
        "v_max": 1.0,
        "lr": 3e-4,
        "discount": gamma,
        "horizon_length": n_step,
        "target_update_interval": 1000,
        "search_samples": 32,
        "search_elites": 8,
        "search_rounds": 3,
        "search_std_floor": 0.05,
    })
