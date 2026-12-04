# Modified for the GeoDP3 distribution (2026): integration and/or attribution notices.
# Original upstream copyright and license terms are retained; see NOTICE and THIRD_PARTY_NOTICES.md.
"""RoboTwin adapter for the complete GeoDP3 policy."""
from pathlib import Path
import sys
from hydra import initialize, compose
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parent / "Geo-3D-Diffusion-Policy"))
from dp3_policy import DP3

def encode_obs(observation):
    return {"agent_pos": observation["joint_action"]["vector"],
            "point_cloud": observation["pointcloud"]}

def get_model(usr_args):
    with initialize(config_path="./Geo-3D-Diffusion-Policy/geo_diffusion_policy_3d/config", version_base="1.2"):
        cfg = compose(config_name=usr_args["config_name"], overrides=[
            f"task_name={usr_args['task_name']}",
            f"setting={usr_args['ckpt_setting']}",
            f"expert_data_num={usr_args['expert_data_num']}",
            f"training.seed={usr_args['seed']}",
        ])
    cfg.policy.use_pc_color = usr_args["use_rgb"]
    return DP3(cfg, usr_args)

def eval(TASK_ENV, model, observation):
    if len(model.env_runner.obs) == 0:
        model.update_obs(encode_obs(observation))
    for action in model.get_action():
        TASK_ENV.take_action(action)
        model.update_obs(encode_obs(TASK_ENV.get_obs()))

def reset_model(model):
    model.env_runner.reset_obs()
