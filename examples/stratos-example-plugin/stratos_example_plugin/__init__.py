"""One example of every STRATOS extension point."""

import numpy as np

import stratos as st
from stratos.rewards import compute
from stratos.tasks.base_task import BaseTask

STRATOS_CONTRACT = "obs_v1/action_v1"


@st.register_controller("battery_first", track="telemetry")
class BatteryFirst(st.Controller):
    """Saves energy first, then cools, then repairs memory."""

    def act(self, obs, info):
        now = self.read(obs)
        if now["battery_soc"] < 0.25:
            return st.Action.LOAD_SHEDDING
        if now["cpu_temperature"] > 0.70:
            return st.Action.THERMAL_THROTTLE
        if now["memory_integrity"] < 0.80:
            return st.Action.MEMORY_SCRUB
        return st.Action.NO_ACTION


@st.register_fault("SOLAR_ARRAY_DROPOUT")
class SolarArrayDropout(st.Fault):
    """
    A short loss of solar power: charge drops at once and radiation makes it
    more likely. An illustration, not a calibrated model of a solar array.
    """

    subsystem = "power"
    recovery = (("battery_soc", +1, 1.0, 0.01),)
    looks_like = "POWER_FAULT"

    def probability(self, state, profile):
        return 0.002 + 0.01 * profile.radiation_intensity

    def apply(self, state, severity, rng):
        loss = severity * float(rng.uniform(0.02, 0.06))
        state.battery_soc -= loss
        return loss


# A small satellite with less cooling. The numbers are illustrative.
st.register_preset("cubesat_example", inherits="default_v1", beta_cooling=0.02)


@st.register_metric("time_below_half_memory")
def time_below_half_memory(episode):
    """Share of steps with memory_integrity under 0.5."""
    return float(np.mean(episode.truth["memory_integrity"] < 0.5))


@st.register_reward("sparse_example")
def sparse_example(obs, action, terminated):
    """The survival part of v1 only."""
    total, _ = compute("v1", obs, 0, terminated)
    return total, {"reward_survival": total}


def _hot_start(env, seed):
    env.state.cpu_temperature = BaseTask.deterministic_uniform(seed, 0.75, 0.85)


HOT_START = BaseTask(
    name="hot_start_cooling", max_steps=100, init_fn=_hot_start,
    success_fn=lambda state, trajectory: state["cpu_temperature"] < 0.6,
    constraint_fn=lambda trajectory: True,
)
st.register_mission("hot_start", HOT_START,
                    grader=lambda trajectory: float(trajectory[-1]["state"]["cpu_temperature"] < 0.6))
