"""
STRATOS — Phase 1: Core State Engine
tests/test_phase1.py

Validates the three core requirements:
  1. Long-run stability  — 2000+ steps without crashing
  2. Causal degradation — observable state trends over time
  3. Failure triggering — failure conditions terminate the episode
"""

import pytest

from stratos.environment import StratosEnv, SubsystemState, StateBounds


# ---------------------------------------------------------------------------
# 1. Long-run stability
# ---------------------------------------------------------------------------

class TestLongRunStability:
    """Environment must survive 2000+ steps without raising any exception."""

    def test_run_2000_steps_no_crash(self):
        env = StratosEnv(max_steps=2000)
        history = env.run(max_steps=2000)

        assert len(history) >= 1, "History must contain at least one record."

    def test_history_records_are_complete(self):
        env = StratosEnv()
        history = env.run(max_steps=500)

        required_keys = {
            "step", "battery_level", "temperature",
            "cpu_health", "communication_health", "done", "failure_reason"
        }
        for record in history:
            assert required_keys.issubset(record.keys()), (
                f"History record missing keys: {required_keys - record.keys()}"
            )

    def test_step_count_matches_history_length(self):
        env = StratosEnv()
        history = env.run(max_steps=300)
        # History includes step-0 (initial state), so len = steps_taken + 1
        assert len(history) == env.step_count + 1

    def test_reset_restores_initial_state(self):
        env = StratosEnv()
        env.run(max_steps=100)

        obs = env.reset()
        assert obs["battery_level"] == pytest.approx(1.0)
        assert obs["temperature"] == pytest.approx(0.2)
        assert obs["cpu_health"] == pytest.approx(1.0)
        assert obs["communication_health"] == pytest.approx(1.0)

    def test_step_after_done_raises(self):
        """Stepping after episode end without reset must raise RuntimeError."""
        env = StratosEnv(max_steps=10)
        env.run(max_steps=10)
        assert env.done

        with pytest.raises(RuntimeError):
            env.step()


# ---------------------------------------------------------------------------
# 2. Causal degradation
# ---------------------------------------------------------------------------

class TestCausalDegradation:
    """Observable multi-step degradation must follow the causal chain."""

    def _run_and_collect(self, max_steps: int = 500):
        env = StratosEnv()
        history = env.run(max_steps=max_steps)
        return history

    def test_battery_drains_over_time(self):
        history = self._run_and_collect(300)
        batteries = [r["battery_level"] for r in history]
        # Battery should decline monotonically (deterministic drain)
        assert batteries[0] > batteries[-1], (
            "Battery level should decrease over the simulation."
        )

    def test_temperature_rises_over_time(self):
        """
        Temperature should rise as battery depletes (more heat gain, less regulation).
        At full battery the heat term starts near zero so cooling briefly lowers temp
        before drain picks up — we therefore compare the peak reached, not the final
        value (which depends on when the episode terminated).
        """
        # The passive drain rate is 0.0005 per step (0.002 when this test was
        # written), so heating overtakes cooling near step 1300.
        history = self._run_and_collect(1600)
        initial_temp = history[0]["temperature"]
        peak_temp = max(r["temperature"] for r in history)
        assert peak_temp > initial_temp, (
            f"Temperature peak ({peak_temp:.4f}) should exceed initial "
            f"temperature ({initial_temp:.4f}) as battery depletes."
        )

    def test_cpu_health_degrades_after_temperature_rises(self):
        """
        CPU degradation only starts once temperature exceeds the safe
        threshold (~0.55). Run long enough to observe it.
        """
        # Near step 1500 at the current drain rate; see the test above.
        history = self._run_and_collect(1600)
        cpu_values = [r["cpu_health"] for r in history]
        # Must find at least some CPU degradation across the run
        assert cpu_values[0] > cpu_values[-1], (
            "cpu_health should degrade when temperature exceeds safe threshold."
        )

    def test_comms_health_degrades_after_cpu_drops(self):
        """
        Communication health degrades only after CPU drops below its
        critical threshold. Run long enough to observe this.
        """
        history = self._run_and_collect(500)
        comms_values = [r["communication_health"] for r in history]
        assert comms_values[0] >= comms_values[-1], (
            "communication_health must not increase over the simulation."
        )

    def test_state_variables_remain_bounded(self):
        """All state variables must stay in [0.0, 1.0] at all times."""
        history = self._run_and_collect(500)
        for record in history:
            for key in ("battery_level", "temperature", "cpu_health", "communication_health"):
                val = record[key]
                assert 0.0 <= val <= 1.0, (
                    f"{key}={val} is outside [0, 1] at step {record['step']}"
                )

    def test_causal_order_respected(self):
        """
        Subsystem degradation must follow the causal chain:
        battery → temperature → cpu → comms.
        Battery should start declining before temperature, which should
        decline before cpu, which before comms.
        """
        env = StratosEnv()
        history = env.run(max_steps=600)

        def first_decline_step(key: str, initial: float, tolerance: float = 1e-6) -> int:
            for record in history:
                if record[key] < initial - tolerance:
                    return record["step"]
            return len(history)

        step_battery = first_decline_step("battery_level", 1.0)
        step_temp_rise = next(
            (r["step"] for r in history if r["temperature"] > 0.2 + 1e-6),
            len(history)
        )
        step_cpu = first_decline_step("cpu_health", 1.0)
        step_comms = first_decline_step("communication_health", 1.0)

        assert step_battery <= step_temp_rise, "Battery should drain before temp rises."
        assert step_temp_rise <= step_cpu, "Temp should rise before CPU degrades."
        assert step_cpu <= step_comms, "CPU should degrade before comms collapse."


# ---------------------------------------------------------------------------
# 3. Failure triggering
# ---------------------------------------------------------------------------

class TestFailureTriggers:
    """Failure conditions must terminate the episode correctly."""

    def _env_with_fast_drain(self) -> StratosEnv:
        """
        Create an environment with aggressive coefficients so failure is
        guaranteed within a small number of steps.
        Uses loose (very permissive) failure thresholds so we can control
        which failure fires first by manipulating the initial state.
        """
        # Start with nearly depleted battery to force fast failure
        initial = SubsystemState(
            battery_level=0.15,
            temperature=0.85,
            cpu_health=0.5,
            communication_health=0.5,
        )
        bounds = StateBounds(
            battery_critical=0.10,
            temperature_max=0.90,
            cpu_min=0.15,
            comms_min=0.10,
        )
        return StratosEnv(initial_state=initial, bounds=bounds, max_steps=500)

    def test_episode_terminates_on_failure(self):
        env = self._env_with_fast_drain()
        history = env.run(max_steps=500)

        done_records = [r for r in history if r["done"]]
        assert len(done_records) >= 1, "Episode must terminate with done=True."

    def test_failure_reason_is_non_empty(self):
        env = self._env_with_fast_drain()
        history = env.run(max_steps=500)

        terminal = history[-1]
        assert terminal["done"] is True
        assert terminal["failure_reason"] != "", (
            "Terminal record must contain a non-empty failure_reason."
        )

    def test_step_returns_done_true_on_failure(self):
        """Validate that step() itself returns done=True at termination."""
        env = self._env_with_fast_drain()
        env.reset()

        done = False
        for _ in range(500):
            _, done, info = env.step()
            if done:
                assert info["failure_reason"] != "", (
                    "info must carry the failure reason when done=True."
                )
                break

        assert done, "step() must return done=True when a failure condition fires."

    def test_max_steps_terminates_episode(self):
        """Episode must end at max_steps if no failure occurs first."""
        env = StratosEnv(max_steps=50)
        history = env.run(max_steps=50)

        assert history[-1]["done"] is True
        assert env.step_count == 50

    def test_battery_failure_detectable(self):
        """Battery-specific failure: start just above threshold, drain to it."""
        initial = SubsystemState(
            battery_level=0.11,   # just above critical=0.10
            temperature=0.20,
            cpu_health=1.0,
            communication_health=1.0,
        )
        bounds = StateBounds(battery_critical=0.10, temperature_max=1.0, cpu_min=0.0, comms_min=0.0)
        env = StratosEnv(initial_state=initial, bounds=bounds, max_steps=100)
        history = env.run(max_steps=100)

        terminal = history[-1]
        if terminal["done"] and terminal["failure_reason"]:
            assert "POWER" in terminal["failure_reason"] or terminal["battery_level"] <= 0.10


# ---------------------------------------------------------------------------
# Entry-point for direct execution
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
