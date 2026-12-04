# Modified for the GeoDP3 distribution (2026): integration and/or attribution notices.
# Original upstream copyright and license terms are retained; see NOTICE and THIRD_PARTY_NOTICES.md.
from train1 import TrainDP3Workspace

class DP3:
    def __init__(self, cfg, usr_args):
        workspace = TrainDP3Workspace(cfg)
        self.policy, self.env_runner = workspace.get_policy_and_runner(cfg, usr_args)

    def update_obs(self, observation):
        self.env_runner.update_obs(observation)

    def get_action(self, observation=None):
        return self.env_runner.get_action(self.policy, observation)
