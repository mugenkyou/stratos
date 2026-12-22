"""
A controller in one file, no packaging needed:

    stratos compare threshold_scrub heuristic --plugin examples/my_controller.py
"""

import stratos as st

STRATOS_CONTRACT = "obs_v1/action_v1"


@st.register_controller("threshold_scrub")
class ThresholdScrub(st.Controller):
    """Repairs memory when it drops, with a pause so one repair can take effect."""

    def reset(self, seed=None):
        self.wait = 0

    def act(self, obs, info):
        self.wait = max(0, self.wait - 1)
        if self.read(obs)["memory_integrity"] < 0.9 and self.wait == 0:
            self.wait = 3
            return "memory_scrub"
        return "no_action"
