import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np


class MultiStepTargetsTest(unittest.TestCase):
    def test_ogbench_last_valid_transition_can_reach_trajectory_end(self):
        from gcrl.train import goal_sampler

        sampler = goal_sampler(
            {
                "observations": np.arange(6, dtype=np.float32)[:, None],
                "actions": np.zeros((6, 1), dtype=np.float32),
                "terminals": np.array([0, 1, 1, 0, 1, 1], dtype=np.float32),
                "valids": np.array([1, 1, 0, 1, 1, 0], dtype=np.float32),
            },
            gamma=0.999,
        )
        np.testing.assert_array_equal(sampler.dataset.valid_idxs, [0, 1, 3, 4])
        batch = sampler.sample(2, idxs=np.array([1, 4]))
        np.testing.assert_array_equal(batch["value_offsets"], [1, 1])
        np.testing.assert_array_equal(batch["value_goals"][:, 0], [2, 5])

    def test_includes_goal_at_bootstrap_boundary_and_stops_at_first_hit(self):
        from gcrl.data import hindsight_targets

        end, reward, discount = hindsight_targets(
            starts=np.array([2, 2, 2, 2]),
            goals=np.array([3, 5, 6, 8]),
            trajectory_ends=np.array([7, 7, 7, 4]),
            n_step=3,
            gamma=0.5,
        )
        np.testing.assert_array_equal(end, [3, 5, 5, 4])
        np.testing.assert_allclose(reward, [0.5, 0.125, 0, 0])
        np.testing.assert_allclose(discount, [0, 0, 0.125, 0.25])

    def test_current_goal_is_a_terminal_unit_reward(self):
        from gcrl.data import hindsight_targets

        end, reward, discount = hindsight_targets(
            np.array([2]), np.array([2]), np.array([4]), n_step=3, gamma=0.5
        )
        np.testing.assert_array_equal(end, [2])
        np.testing.assert_array_equal(reward, [1])
        np.testing.assert_array_equal(discount, [0])

    def test_c51_trains_only_a_single_critic(self):
        import jax
        from gcrl.agent import C51Agent, c51_config

        config = c51_config()
        config.hidden_dims = (8,)
        config.target_update_interval = 1
        example_observation = np.zeros(6, dtype=np.float32)
        example_action = np.zeros(2, dtype=np.float32)
        agent = C51Agent.create(0, example_observation, example_action, config)
        self.assertEqual(set(agent.network.params), {"Dense_0", "Dense_1"})
        batch = {
            "observations": example_observation[None],
            "next_observations": example_observation[None],
            "actions": example_action[None],
            "rewards": np.array([1], dtype=np.float32),
            "discounts": np.array([0], dtype=np.float32),
        }
        updated, metrics = agent.update(batch)
        self.assertTrue(np.isfinite(metrics["critic/critic_loss"]))
        self.assertTrue(any(
            not np.array_equal(before, after)
            for before, after in zip(
                jax.tree.leaves(agent.network.params), jax.tree.leaves(updated.network.params)
            )
        ))
        for target, online in zip(jax.tree.leaves(updated.target_params), jax.tree.leaves(updated.network.params)):
            np.testing.assert_array_equal(target, online)

    def test_greedy_search_optimizes_each_bounded_continuous_action(self):
        import jax
        import jax.numpy as jnp
        from gcrl.agent import greedy_box_action

        optimum = jnp.array([[0.5, -0.35], [-0.6, 0.6]])
        actions = greedy_box_action(
            lambda candidates: -jnp.square(candidates - optimum[:, None]).sum(axis=-1),
            jax.random.PRNGKey(0), batch_shape=(2,), action_dim=2,
        )
        self.assertEqual(actions.shape, (2, 2))
        self.assertTrue(np.all(np.abs(actions) <= 1))
        np.testing.assert_allclose(actions, optimum, atol=0.18)

    def test_projection_preserves_mass_and_first_moment(self):
        from gcrl.agent import C51Agent, c51_config

        rng = np.random.default_rng(9)
        distribution = rng.dirichlet(np.ones(51), size=2).astype(np.float32)
        rewards = np.array([0.2, 0.55], dtype=np.float32)
        discounts = np.array([0.7, 0], dtype=np.float32)
        config = c51_config()
        config.hidden_dims = (8,)
        agent = C51Agent.create(0, np.zeros(6, dtype=np.float32), np.zeros(2, dtype=np.float32), config)

        projected = np.asarray(agent.categorical_projection(distribution, rewards, discounts))
        np.testing.assert_allclose(projected.sum(axis=1), 1, atol=1e-6)
        np.testing.assert_allclose(
            projected @ agent.z, rewards + discounts * (distribution @ agent.z), atol=1e-6
        )


class ReportTest(unittest.TestCase):
    def test_rejects_legacy_flow_actor_as_c51(self):
        from gcrl.protocol import CHECKPOINTS, ENV_NAME
        from gcrl.summarize import read_algorithm

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "c51" / "seed_0"
            directory.mkdir(parents=True)
            config = {
                "algorithm": "c51", "smoke": False, "env_name": ENV_NAME,
                "agent": {"agent_name": "van"}, "seed": 0, "goal_sampler": {},
                "dataset_sha256": "test", "gamma": 0.999, "batch_size": 1024,
                "eval_episodes_per_goal": 50,
            }
            (directory / "config.json").write_text(json.dumps(config))
            (directory / "eval.csv").write_text("step,overall\n" + "".join(f"{step},0.5\n" for step in CHECKPOINTS))
            with self.assertRaisesRegex(ValueError, "critic-only C51"):
                read_algorithm(root, "c51")


if __name__ == "__main__":
    unittest.main()
