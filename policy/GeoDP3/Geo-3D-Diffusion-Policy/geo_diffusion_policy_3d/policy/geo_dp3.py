# Modified for the GeoDP3 distribution (2026): integration and/or attribution notices.
# Original upstream copyright and license terms are retained; see NOTICE and THIRD_PARTY_NOTICES.md.
from typing import Dict
import torch
import torch.nn.functional as F
from einops import reduce
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from termcolor import cprint
import copy
import pdb
import torch.nn as nn

from geo_diffusion_policy_3d.model.common.normalizer import LinearNormalizer
from geo_diffusion_policy_3d.policy.base_policy import BasePolicy
from geo_diffusion_policy_3d.model.diffusion.diffusion_mixer import DiffusionMixer
from geo_diffusion_policy_3d.model.diffusion.mask_generator import LowdimMaskGenerator
from geo_diffusion_policy_3d.common.pytorch_util import dict_apply
from geo_diffusion_policy_3d.common.model_util import print_params
from geo_diffusion_policy_3d.model.vision.pointnet_extractor import DP3Encoder


class GeoDP3(BasePolicy):

    def __init__(
        self,
        shape_meta: dict,
        noise_scheduler: DDPMScheduler,
        horizon,
        n_action_steps,
        n_obs_steps,
        num_inference_steps=None,
        obs_as_global_cond=True,
        diffusion_step_embed_dim=256,
        condition_type="film",
        encoder_output_dim=256,
        crop_shape=None,
        use_pc_color=False,
        pointnet_type="pointnet",
        pointcloud_encoder_cfg=None,
        mlp_hidden_dim=1024,
        mlp_depth=4,
        mlp_dropout=0.0,
        mlp_mlp_ratio=4,
        
        use_temporal_mamba=True,
        mamba_d_state=16,
        mamba_d_conv=4,
        mamba_expand=2,

        **kwargs,
    ):
        super().__init__()

        self.condition_type = condition_type

        action_shape = shape_meta["action"]["shape"]
        self.action_shape = action_shape
        if len(action_shape) == 1:
            action_dim = action_shape[0]
        elif len(action_shape) == 2:
            action_dim = action_shape[0] * action_shape[1]
        else:
            raise NotImplementedError(f"Unsupported action shape {action_shape}")

        obs_shape_meta = shape_meta["obs"]
        obs_dict = dict_apply(obs_shape_meta, lambda x: x["shape"])

        obs_encoder = DP3Encoder(
            observation_space=obs_dict,
            img_crop_shape=crop_shape,
            out_channel=encoder_output_dim,
            pointcloud_encoder_cfg=pointcloud_encoder_cfg,
            use_pc_color=use_pc_color,
            pointnet_type=pointnet_type,
            point_downsample=True,
        )

        obs_feature_dim = obs_encoder.output_shape()
        input_dim = action_dim + obs_feature_dim
        global_cond_dim = None
        if obs_as_global_cond:
            input_dim = action_dim
            if "cross_attention" in self.condition_type:
                global_cond_dim = obs_feature_dim
            else:
                global_cond_dim = obs_feature_dim * n_obs_steps

        self.use_pc_color = use_pc_color
        self.pointnet_type = pointnet_type
        cprint(f"[DP3MLP] use_pc_color: {self.use_pc_color}", "yellow")
        cprint(f"[DP3MLP] pointnet_type: {self.pointnet_type}", "yellow")

        model = DiffusionMixer(
            input_dim=input_dim,
            horizon=horizon,
            hidden_dim=mlp_hidden_dim,
            depth=mlp_depth,
            mlp_ratio=mlp_mlp_ratio,
            dropout=mlp_dropout,
            diffusion_step_embed_dim=diffusion_step_embed_dim,
            global_cond_dim=global_cond_dim,
            local_cond_dim=None,
            use_temporal_mamba=use_temporal_mamba,
            mamba_d_state=mamba_d_state,
            mamba_d_conv=mamba_d_conv,
            mamba_expand=mamba_expand,
        )

        self.obs_encoder = obs_encoder
        self.model = model
        self.noise_scheduler = noise_scheduler
        self._train_step_counter = 0

        self.noise_scheduler_pc = copy.deepcopy(noise_scheduler)
        self.mask_generator = LowdimMaskGenerator(
            action_dim=action_dim,
            obs_dim=0 if obs_as_global_cond else obs_feature_dim,
            max_n_obs_steps=n_obs_steps,
            fix_obs_steps=True,
            action_visible=False,
        )

        self.normalizer = LinearNormalizer()
        self.horizon = horizon
        self.obs_feature_dim = obs_feature_dim
        self.action_dim = action_dim
        self.n_action_steps = n_action_steps
        self.n_obs_steps = n_obs_steps
        self.obs_as_global_cond = obs_as_global_cond
        self.kwargs = kwargs

        if num_inference_steps is None:
            num_inference_steps = noise_scheduler.config.num_train_timesteps
        self.num_inference_steps = num_inference_steps

        print(f"[GeoDP3] use_temporal_mamba={use_temporal_mamba}, d_state={mamba_d_state}, d_conv={mamba_d_conv}, expand={mamba_expand}")
        print_params(self)

    # 1. 修改签名，接收 gate_weights
    def conditional_sample(
        self,
        condition_data,
        condition_mask,
        local_cond=None,
        global_cond=None,
        **kwargs,
    ):
        model = self.model
        scheduler = self.noise_scheduler

        trajectory = torch.randn(
            size=condition_data.shape,
            dtype=condition_data.dtype,
            device=condition_data.device,
        )

        scheduler.set_timesteps(self.num_inference_steps)

        for t in scheduler.timesteps:
            trajectory[condition_mask] = condition_data[condition_mask]

            model_output = self.model(
                sample=trajectory,
                timestep=t,
                local_cond=local_cond,
                global_cond=global_cond,
            )

            trajectory = scheduler.step(
                model_output,
                t,
                trajectory,
            ).prev_sample

        trajectory[condition_mask] = condition_data[condition_mask]
        return trajectory

    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        nobs = self.normalizer.normalize(obs_dict)
        if not self.use_pc_color:
            nobs["point_cloud"] = nobs["point_cloud"][..., :3]

        value = next(iter(nobs.values()))
        B, To = value.shape[:2]
        T = self.horizon
        Da = self.action_dim
        Do = self.obs_feature_dim
        To = self.n_obs_steps

        device = self.device
        dtype = self.dtype

        local_cond = None
        global_cond = None
        if self.obs_as_global_cond:
            this_nobs = dict_apply(nobs, lambda x: x[:, :To, ...].reshape(-1, *x.shape[2:]))
            nobs_features = self.obs_encoder(this_nobs)
            
            # ==============================================================================
            # 🌟 互补神技 1：隐式运动学重组 (Latent Kinematics Reassembly) - 推断端
            # ==============================================================================
            nobs_features = nobs_features.reshape(B, To, -1) # [B, To, D]
            
            if To == 2:
                # 提取 t-1 帧(过去) 和 t 帧(现在) 的高级语义特征
                feat_t_minus_1 = nobs_features[:, 0, :]
                feat_t = nobs_features[:, 1, :]
                
                # 物理降维：直接在隐空间计算点云场景的“运动速度/趋势”！
                feat_velocity = feat_t - feat_t_minus_1
                
                # 重新组合：[现在的状态, 现在的运动趋势] 替代 [过去的状态, 现在的状态]
                if "cross_attention" in self.condition_type:
                    global_cond = torch.stack([feat_t, feat_velocity], dim=1) # [B, 2, D]
                else:
                    global_cond = torch.cat([feat_t, feat_velocity], dim=-1)  # [B, 2*D]
            else:
                # 兼容模式 (如果 obs_steps 不是 2)
                if "cross_attention" in self.condition_type:
                    global_cond = nobs_features
                else:
                    global_cond = nobs_features.reshape(B, -1)
            # ==============================================================================

            cond_data = torch.zeros(size=(B, T, Da), device=device, dtype=dtype)
            cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
        else:
            this_nobs = dict_apply(nobs, lambda x: x[:, :To, ...].reshape(-1, *x.shape[2:]))
            nobs_features = self.obs_encoder(this_nobs)
            nobs_features = nobs_features.reshape(B, To, -1)
            cond_data = torch.zeros(size=(B, T, Da + Do), device=device, dtype=dtype)
            cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
            cond_data[:, :To, Da:] = nobs_features
            cond_mask[:, :To, Da:] = True

        nsample = self.conditional_sample(
            cond_data,
            cond_mask,
            local_cond=local_cond,
            global_cond=global_cond,
            **self.kwargs,
        )

        naction_pred = nsample[..., :Da]
        action_pred = self.normalizer["action"].unnormalize(naction_pred)

        start = To - 1
        end = start + self.n_action_steps
        action = action_pred[:, start:end]
        
        # 基础的动作补齐 Padding
        if action.shape[1] < self.n_action_steps:
            pad_len = self.n_action_steps - action.shape[1]
            pad = action[:, -1:, ...].expand(-1, pad_len, -1)
            action = torch.cat([action, pad], dim=1)

        return {
            "action": action,
            "action_pred": action_pred,
        }

    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def compute_loss(self, batch):
        nobs = self.normalizer.normalize(batch["obs"])
        nactions = self.normalizer["action"].normalize(batch["action"])

        if not self.use_pc_color:
            nobs["point_cloud"] = nobs["point_cloud"][..., :3]

        batch_size = nactions.shape[0]
        horizon = nactions.shape[1]

        local_cond = None
        global_cond = None
        trajectory = nactions
        cond_data = trajectory

        if self.obs_as_global_cond:
            this_nobs = dict_apply(nobs, lambda x: x[:, :self.n_obs_steps, ...].reshape(-1, *x.shape[2:]))
            nobs_features = self.obs_encoder(this_nobs)

            # ==============================================================================
            # 🌟：隐式运动学重组 (Latent Kinematics Reassembly) - 训练端
            # ==============================================================================
            nobs_features = nobs_features.reshape(batch_size, self.n_obs_steps, -1) # [B, n_obs_steps, D]
            
            if self.n_obs_steps == 2:
                # 提取 t-1 帧(过去) 和 t 帧(现在)
                feat_t_minus_1 = nobs_features[:, 0, :]
                feat_t = nobs_features[:, 1, :]
                
                # 隐空间差分：强制网络关注环境的“动态变化”
                feat_velocity = feat_t - feat_t_minus_1
                
                # 重新组合
                if "cross_attention" in self.condition_type:
                    global_cond = torch.stack([feat_t, feat_velocity], dim=1) # [B, 2, D]
                else:
                    global_cond = torch.cat([feat_t, feat_velocity], dim=-1)  # [B, 2*D]
            else:
                # 兼容模式
                if "cross_attention" in self.condition_type:
                    global_cond = nobs_features
                else:
                    global_cond = nobs_features.reshape(batch_size, -1)
        else:
            this_nobs = dict_apply(nobs, lambda x: x.reshape(-1, *x.shape[2:]))
            nobs_features = self.obs_encoder(this_nobs)
            nobs_features = nobs_features.reshape(batch_size, horizon, -1)
            cond_data = torch.cat([nactions, nobs_features], dim=-1)
            trajectory = cond_data.detach()

        condition_mask = self.mask_generator(trajectory.shape)
        noise = torch.randn(trajectory.shape, device=trajectory.device)

        bsz = trajectory.shape[0]

        # ==============================================================================
        # 🌟：U型/浴缸曲线 时间步偏置 (Bathtub Timestep Bias)
        # ==============================================================================
        # 使用 Beta(0.5, 0.5) 采样，两头概率极大，中间概率极小
        beta_dist = torch.distributions.Beta(0.5, 0.5)
        t_normalized = beta_dist.sample((bsz,)).to(trajectory.device)
        
        # 安全钳制，防止越界，并映射到 [0, num_train_timesteps - 1]
        t_normalized = torch.clamp(t_normalized, 1e-4, 1.0 - 1e-4)
        timesteps = (t_normalized * self.noise_scheduler.config.num_train_timesteps).long()
        # ==============================================================================

        noisy_trajectory = self.noise_scheduler.add_noise(trajectory, noise, timesteps)
        loss_mask = ~condition_mask
        noisy_trajectory[condition_mask] = cond_data[condition_mask]

        pred_type = self.noise_scheduler.config.prediction_type
        if pred_type == "epsilon":
            target = noise
        elif pred_type == "sample":
            target = trajectory
        elif pred_type == "v_prediction":
            self.noise_scheduler.alpha_t = self.noise_scheduler.alpha_t.to(self.device)
            self.noise_scheduler.sigma_t = self.noise_scheduler.sigma_t.to(self.device)
            alpha_t, sigma_t = (
                self.noise_scheduler.alpha_t[timesteps],
                self.noise_scheduler.sigma_t[timesteps],
            )
            alpha_t = alpha_t.unsqueeze(-1).unsqueeze(-1)
            sigma_t = sigma_t.unsqueeze(-1).unsqueeze(-1)
            v_t = alpha_t * noise - sigma_t * trajectory
            target = v_t
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")

        # ... 前面的浴缸曲线和 pred 预测保持不变 ...
        pred = self.model(
            sample=noisy_trajectory,
            timestep=timesteps,
            local_cond=local_cond,
            global_cond=global_cond,
        )

        loss = F.mse_loss(pred, target, reduction="none") # [B, T, D]

        # ==============================================================================
        # 🌟：轨迹末端暴击 (Temporal Weighting，专治 15 步长开环盲走)
        # ==============================================================================
        _, T, _ = loss.shape
        # 生成从 1.0 递增到 5.0 的权重向量 [1, T, 1]
        temporal_weights = torch.linspace(1.0, 5.0, steps=T, device=loss.device).view(1, T, 1)
        
        # 将权重死死压在长轨迹的尾部！
        loss = loss * temporal_weights
        # ==============================================================================

        loss = loss * loss_mask.type(loss.dtype)
        loss = reduce(loss, "b ... -> b (...)", "mean")
        loss = loss.mean()
        return loss, {"bc_loss": loss.item()}
