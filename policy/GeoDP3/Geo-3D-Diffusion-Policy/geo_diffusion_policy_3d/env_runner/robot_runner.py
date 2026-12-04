# Modified for the GeoDP3 distribution (2026): integration and/or attribution notices.
# Original upstream copyright and license terms are retained; see NOTICE and THIRD_PARTY_NOTICES.md.
import wandb
import numpy as np
import torch
import tqdm

from geo_diffusion_policy_3d.policy.base_policy import BasePolicy
from geo_diffusion_policy_3d.common.pytorch_util import dict_apply
from geo_diffusion_policy_3d.env_runner.base_runner import BaseRunner
import geo_diffusion_policy_3d.common.logger_util as logger_util
from termcolor import cprint
import pdb
from collections import deque


class RobotRunner(BaseRunner):

    def __init__(
        self,
        output_dir=None,
        eval_episodes=20,
        max_steps=200,
        n_obs_steps=8,
        n_action_steps=8,
        fps=10,
        crf=22,
        tqdm_interval_sec=5.0,
        task_name=None
    ):
        super().__init__(output_dir)
        self.task_name = task_name

        steps_per_render = max(10 // fps, 1)

        self.eval_episodes = eval_episodes
        self.fps = fps
        self.crf = crf
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.max_steps = max_steps
        self.tqdm_interval_sec = tqdm_interval_sec

        self.logger_util_test = logger_util.LargestKRecorder(K=3)
        self.logger_util_test10 = logger_util.LargestKRecorder(K=5)
        self.obs = deque(maxlen=n_obs_steps + 1)
        self.env = None

    def stack_last_n_obs(self, all_obs, n_steps):
        assert len(all_obs) > 0
        all_obs = list(all_obs)
        if isinstance(all_obs[0], np.ndarray):
            result = np.zeros((n_steps, ) + all_obs[-1].shape, dtype=all_obs[-1].dtype)
            start_idx = -min(n_steps, len(all_obs))
            result[start_idx:] = np.array(all_obs[start_idx:])
            if n_steps > len(all_obs):
                # pad
                result[:start_idx] = result[start_idx]
        elif isinstance(all_obs[0], torch.Tensor):
            result = torch.zeros((n_steps, ) + all_obs[-1].shape, dtype=all_obs[-1].dtype)
            start_idx = -min(n_steps, len(all_obs))
            result[start_idx:] = torch.stack(all_obs[start_idx:])
            if n_steps > len(all_obs):
                # pad
                result[:start_idx] = result[start_idx]
        else:
            raise RuntimeError(f"Unsupported obs type {type(all_obs[0])}")
        return result

    def reset_obs(self):
        self.obs.clear()

    def update_obs(self, current_obs):
        self.obs.append(current_obs)

    def get_n_steps_obs(self):
        assert len(self.obs) > 0, "no observation is recorded, please update obs first"

        # ==============================================================================
        # 🛡️ 终极绝对防线：不管你是怎么被塞进队列的，只要你空了，我就给你补上！
        # 遍历历史队列里的每一帧，发现 (0, 6) 直接就地正法
        # ==============================================================================
        for i in range(len(self.obs)):
            if "point_cloud" in self.obs[i]:
                pc = self.obs[i]["point_cloud"]
                if pc.shape[0] == 0:
                    print(f"⚠️ [终极防御] 拦截到历史队列第 {i} 帧点云为 0！已强行注入 (1024, 6) 兜底矩阵。")
                    # 直接修改队列中的脏数据
                    self.obs[i]["point_cloud"] = np.zeros((1024, pc.shape[1]), dtype=pc.dtype)
        # ==============================================================================

        result = dict()
        for key in self.obs[0].keys():
            result[key] = self.stack_last_n_obs([obs[key] for obs in self.obs], self.n_obs_steps)

        return result

    def get_action(self, policy: BasePolicy, observaton=None) -> bool:
        device, dtype = policy.device, policy.dtype
        if observaton is not None:
            self.obs.append(observaton)  # update
        obs = self.get_n_steps_obs()

        # create obs dict
        np_obs_dict = dict(obs)
        # device transfer
        obs_dict = dict_apply(np_obs_dict, lambda x: torch.from_numpy(x).to(device=device))
        # run policy
        with torch.no_grad():
            obs_dict_input = {}  # flush unused keys
            obs_dict_input["point_cloud"] = obs_dict["point_cloud"].unsqueeze(0)
            obs_dict_input["agent_pos"] = obs_dict["agent_pos"].unsqueeze(0)

            action_dict = policy.predict_action(obs_dict_input)

        # device_transfer
        np_action_dict = dict_apply(action_dict, lambda x: x.detach().to("cpu").numpy())
        action = np_action_dict["action"].squeeze(0)
        return action

    def run(self, policy: BasePolicy):
        pass


if __name__ == "__main__":
    test = RobotRunner("./")
    print("ready")
