"""Goal-conditioned, risk-neutral adaptation of the VAN-Flow C51 agent."""

import jax
import jax.numpy as jnp
from ml_collections import ConfigDict

from agents.van import get_config, van


class C51Agent(van):
    """Reuse the VAN architecture, flow policy, and categorical projection."""

    def critic_loss_dist(self, batch, grad_params, rng):
        next_observations = batch["next_observations"]
        next_actions = self.sample_actions(next_observations, rng=rng)
        next_probs = self.network.select("target_critic")(next_observations, actions=next_actions)
        target = self.categorical_projection(next_probs.mean(axis=0), batch["rewards"], batch["discounts"])

        probs = self.network.select("critic")(
            batch["critic_observations"], actions=batch["actions"][:, 0], params=grad_params
        )
        loss = -(target[None] * jnp.log(jnp.maximum(probs, 1e-8))).sum(axis=-1).mean()
        return loss, {"critic_loss": loss, "q_mean": self.expectation(probs).mean()}

    @jax.jit
    def sample_goal_actions(self, observations, goals, rng):
        return self.sample_actions(jnp.concatenate((observations, goals), axis=-1), rng=rng)


def c51_config(n_step=8, gamma=0.999, bc_weight=1.0):
    return ConfigDict({
        **get_config().to_dict(),
        "num_atoms": 51,
        "v_min": 0.0,
        "v_max": 1.0,
        "discount": gamma,
        "horizon_length": n_step,
        "risk": False,
        "lmbda": bc_weight,
    })
