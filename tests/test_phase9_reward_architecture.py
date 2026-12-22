"""
STRATOS — Reward Architecture Tests
tests/test_phase9_reward_architecture.py

Validates:
  1. ACTION_COSTS defined in actions module (not gym_env)
  2. reward_v1 module returns expected keys and types
  3. Total reward = sum of components
  4. Failure penalty correctly applied
  5. reward_v1 importable via gym_env
"""

import pytest

from stratos.environment.actions import ActionType, ACTION_COSTS
from stratos.rewards.reward_v1 import compute_reward, SURVIVAL_BONUS, FAILURE_PENALTY
from stratos.environment.gym_env import StratosGymEnv


# ---------------------------------------------------------------------------
# 1. ACTION_COSTS in actions module
# ---------------------------------------------------------------------------

class TestActionCostsCentralized:

    def test_action_costs_defined_in_actions_module(self):
        """ACTION_COSTS must be importable from stratos.environment.actions."""
        assert ACTION_COSTS is not None
        assert len(ACTION_COSTS) == 8, f"Expected 8 entries, got {len(ACTION_COSTS)}"

    def test_all_7_actions_have_costs(self):
        """Every canonical action (0–6) must have a cost entry."""
        for i in range(8):
            assert i in ACTION_COSTS, f"ACTION_COSTS missing entry for action {i}"

    def test_no_action_has_zero_cost(self):
        assert ACTION_COSTS[int(ActionType.NO_ACTION)] == 0.0

    def test_isolate_subsystem_most_expensive(self):
        """ISOLATE_SUBSYSTEM should be the most expensive action."""
        max_cost = max(ACTION_COSTS.values())
        assert ACTION_COSTS[int(ActionType.ISOLATE_SUBSYSTEM)] == max_cost

    def test_costs_are_non_negative(self):
        for action_int, cost in ACTION_COSTS.items():
            assert cost >= 0.0, f"Action {action_int} has negative cost {cost}"


# ---------------------------------------------------------------------------
# 2. Reward module returns expected keys
# ---------------------------------------------------------------------------

class TestRewardModuleKeys:

    def test_reward_module_returns_expected_keys(self):
        """compute_reward must return (total, dict) with exactly 3 component keys."""
        total, components = compute_reward(ActionType.NO_ACTION, terminated=False)
        assert isinstance(total, float)
        assert isinstance(components, dict)
        required = {"reward_survival", "reward_action_cost", "reward_failure_penalty"}
        assert required == set(components.keys()), (
            f"Missing/extra keys: {set(components.keys())}"
        )

    def test_reward_module_importable_from_gym_env(self):
        """Confirm reward_v1 and ACTION_COSTS are accessible via StratosGymEnv(v1) step."""
        env = StratosGymEnv(track="privileged", reward_version="v1")
        env.reset()
        _, _, _, _, info = env.step(0)
        assert "reward_survival"         in info
        assert "reward_action_cost"      in info
        assert "reward_failure_penalty"  in info

    def test_all_components_are_floats(self):
        total, components = compute_reward(ActionType.LOAD_SHEDDING, terminated=False)
        for k, v in components.items():
            assert isinstance(v, float), f"{k} must be float, got {type(v)}"


# ---------------------------------------------------------------------------
# 3. Total matches component sum
# ---------------------------------------------------------------------------

class TestRewardTotal:

    def test_reward_total_matches_component_sum(self):
        """total_reward must equal the sum of the 3 components."""
        for action in range(8):
            for terminated in (False, True):
                total, components = compute_reward(action, terminated)
                expected = sum(components.values())
                assert total == pytest.approx(expected, abs=1e-9), (
                    f"action={action}, terminated={terminated}: "
                    f"total={total:.4f} != sum={expected:.4f}"
                )

    def test_survival_bonus_always_present(self):
        """reward_survival must always equal SURVIVAL_BONUS."""
        for action in range(8):
            _, components = compute_reward(action, terminated=False)
            assert components["reward_survival"] == pytest.approx(SURVIVAL_BONUS)


# ---------------------------------------------------------------------------
# 4. Failure penalty
# ---------------------------------------------------------------------------

class TestFailurePenalty:

    def test_failure_penalty_applied_on_terminal(self):
        """reward_failure_penalty must be FAILURE_PENALTY when terminated=True."""
        _, components = compute_reward(ActionType.NO_ACTION, terminated=True)
        assert components["reward_failure_penalty"] == pytest.approx(FAILURE_PENALTY)

    def test_no_penalty_when_not_terminal(self):
        """reward_failure_penalty must be 0 when terminated=False."""
        _, components = compute_reward(ActionType.NO_ACTION, terminated=False)
        assert components["reward_failure_penalty"] == pytest.approx(0.0)

    def test_failure_makes_reward_negative(self):
        """With failure penalty, total reward must be strongly negative."""
        total, _ = compute_reward(ActionType.NO_ACTION, terminated=True)
        assert total < 0.0, f"Failure reward must be negative: {total}"

    def test_failure_reward_dominates_survival(self):
        """Failure penalty must outweigh survival bonus for any action."""
        for action in range(8):
            total, _ = compute_reward(action, terminated=True)
            assert total < 0.0, (
                f"Failure reward for action {action} must be < 0: {total:.4f}"
            )


# ---------------------------------------------------------------------------
# 5. Gym integration
# ---------------------------------------------------------------------------

class TestGymRewardIntegration:

    def test_gym_step_reward_components_in_info(self):
        """StratosGymEnv(v1) step info must contain all v1 reward component keys."""
        env = StratosGymEnv(track="privileged", reward_version="v1")
        env.reset()
        for action in range(8):
            _, _, terminated, _, info = env.step(action)
            assert "reward_survival"         in info
            assert "reward_action_cost"      in info
            assert "reward_failure_penalty"  in info
            if terminated:
                env.reset()

    def test_gym_reward_equals_component_sum(self):
        """Reward returned by gym(v1) step must equal sum of v1 components in info."""
        env = StratosGymEnv(track="privileged", reward_version="v1")
        env.reset()
        _, reward, terminated, _, info = env.step(ActionType.LOAD_SHEDDING)
        component_sum = (
            info["reward_survival"]
            + info["reward_action_cost"]
            + info["reward_failure_penalty"]
        )
        assert reward == pytest.approx(component_sum, abs=1e-6), (
            f"gym reward {reward:.4f} != component sum {component_sum:.4f}"
        )

    def test_gym_no_action_zero_action_cost(self):
        env = StratosGymEnv(track="privileged", reward_version="v1")
        env.reset()
        _, _, _, _, info = env.step(ActionType.NO_ACTION)
        assert info["reward_action_cost"] == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
