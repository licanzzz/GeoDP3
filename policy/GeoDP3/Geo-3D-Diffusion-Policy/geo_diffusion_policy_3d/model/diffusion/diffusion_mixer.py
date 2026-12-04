# Modified for the GeoDP3 distribution (2026): integration and/or attribution notices.
# Original upstream copyright and license terms are retained; see NOTICE and THIRD_PARTY_NOTICES.md.
from typing import Optional
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange

try:
    from mamba_ssm import Mamba
    _MAMBA_AVAILABLE = True
    _MAMBA_IMPORT_ERROR = None
except Exception as e:
    Mamba = None
    _MAMBA_AVAILABLE = False
    _MAMBA_IMPORT_ERROR = e

from geo_diffusion_policy_3d.model.diffusion.positional_embedding import SinusoidalPosEmb


def modulate(x, shift, scale):
    if len(x.shape) == 3 and len(shift.shape) == 2:
        # [B, T, D] + [B, D]
        return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
    elif len(x.shape) == len(shift.shape) == 3:
        # [B, T, D] + [B, T, D]
        return x * (1 + scale) + shift
    elif len(x.shape) == 4 and len(shift.shape) == 2:
        # [B, K, A, D] + [B, D]
        return x * (1 + scale.unsqueeze(1).unsqueeze(1)) + shift.unsqueeze(1).unsqueeze(1)
    elif len(x.shape) == len(shift.shape) == 4:
        # [B, K, A, D] + [B, K, A, D]
        return x * (1 + scale) + shift
    else:
        raise ValueError("Invalid shapes to modulate")


# class DiMBlock(nn.Module):
#     def __init__(self, spatial_dim, hidden_dim: int, mlp_dim: int, dropout: float):
#         super().__init__()
#         dropout_layer = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

#         self.norm1 = nn.LayerNorm(hidden_dim)
#         self.norm2 = nn.LayerNorm(hidden_dim)
#         self.mlp_spatial = nn.Sequential(
#             nn.Linear(spatial_dim, spatial_dim * 4),
#             nn.SiLU(),
#             nn.Linear(spatial_dim * 4, spatial_dim),
#         )
#         self.mlp_channel = nn.Sequential(
#             nn.Linear(hidden_dim, mlp_dim),
#             nn.SiLU(),
#             nn.Linear(mlp_dim, hidden_dim),
#         )

#         self.t_modulator = nn.Sequential(
#             nn.Linear(hidden_dim, mlp_dim),
#             nn.SiLU(),
#             nn.Linear(mlp_dim, 3 * hidden_dim),
#         )

#     def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
#         y = self.norm1(x)
#         y = rearrange(y, "b t d -> b d t")
#         y = self.mlp_spatial(y)
#         y = rearrange(y, "b d t -> b t d")
#         x = x + y

#         y = self.norm2(x)
#         y = self.mlp_channel(y)
#         x = x + y

#         gamma, scale, shift = torch.chunk(self.t_modulator(t), 3, dim=-1)  # [B,T,D]
#         y = modulate(x, shift, scale)
#         x = x + y * gamma

#         return x


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ================= 替换 MambaDiMBlock =================
class MambaDiMBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        mlp_dim: int,
        dropout: float,
        mamba_d_state: int = 16,
        mamba_d_conv: int = 4,
        mamba_expand: int = 2,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)

        # 🌟 修改点 1：坚守 < 2M 参数！只实例化一个 Mamba！
        self.mamba = Mamba(
            d_model=hidden_dim,
            d_state=mamba_d_state,
            d_conv=mamba_d_conv,
            expand=mamba_expand,
        )

        self.ffn = FeedForward(hidden_dim, mlp_dim, dropout=dropout)

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 6 * hidden_dim)
        )

        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    # 🌟 修改点 2：将传入的参数名 t_emb 改为 cond_emb（代表联合调制）
    def forward(self, x: torch.Tensor, cond_emb: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(cond_emb).chunk(6, dim=-1)

        x_mamba = modulate(self.norm1(x), shift_msa, scale_msa)

        # 🌟 修改点 3：0 参数双向扫描与合并
        out_fwd = self.mamba(x_mamba)
        x_bwd = torch.flip(x_mamba, dims=[1])
        out_bwd = self.mamba(x_bwd)
        out_bwd = torch.flip(out_bwd, dims=[1])
        x = x + gate_msa * (out_fwd + out_bwd)

        x_mlp = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp * self.ffn(x_mlp)

        return x


class DiffusionMixer(nn.Module):
    """Temporal backbone for diffusion policy (Dual-Stream Decoupled)."""

    def __init__(
        self,
        input_dim: int,
        horizon: int = 8,
        hidden_dim: int = 1024,
        depth: int = 4,
        mlp_ratio: int = 4,
        dropout: float = 0.0,
        diffusion_step_embed_dim: int = 256,
        global_cond_dim: Optional[int] = None,
        local_cond_dim: Optional[int] = None,
        use_temporal_mamba: bool = True,
        mamba_d_state: int = 16,
        mamba_d_conv: int = 4,
        mamba_expand: int = 2,
    ) -> None:
        super().__init__()

        if not _MAMBA_AVAILABLE:
            raise ImportError(f"Mamba is not available: {_MAMBA_IMPORT_ERROR}")
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, input_dim)

        time_embed_dim = diffusion_step_embed_dim
        self.time_embed = nn.Sequential(
            SinusoidalPosEmb(time_embed_dim),
            nn.Linear(time_embed_dim, time_embed_dim * 4),
            nn.SiLU(),
            nn.Linear(time_embed_dim * 4, time_embed_dim),
        )
        self.time_proj = nn.Linear(time_embed_dim, hidden_dim)

        self.global_cond_proj = (
            nn.Linear(global_cond_dim, hidden_dim) if global_cond_dim is not None else None
        )
        self.local_cond_proj = (
            nn.Linear(local_cond_dim, hidden_dim) if local_cond_dim is not None else None
        )
        self.traj_pos_emb = nn.Parameter(torch.randn(1, horizon, hidden_dim) * 0.02)

        mlp_dim = hidden_dim * mlp_ratio

        self.blocks = nn.ModuleList([
            MambaDiMBlock(
                hidden_dim=hidden_dim,
                mlp_dim=mlp_dim,
                dropout=dropout,
                mamba_d_state=mamba_d_state,
                mamba_d_conv=mamba_d_conv,
                mamba_expand=mamba_expand,
            )
            for _ in range(depth)
        ])

    # ================= 替换 DiffusionMixer 的 forward =================
    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor | float | int,
        local_cond: Optional[torch.Tensor] = None,
        global_cond: Optional[torch.Tensor] = None,
        return_trunk: bool = False,
        **kwargs,
    ):
        x = self.input_proj(sample)   # [B, T, D]
        B, T, D = x.shape

        t_emb = self._time_bias(timestep, B, sample.device) # [B, 1, D]
        if t_emb.dim() == 3 and t_emb.shape[1] == 1:
            t_emb = t_emb.expand(-1, T, -1)   # [B, T, D]

        # 🌟 修改点 4：提取视觉条件并记录 cond_feat
        cond_feat = None
        if self.global_cond_proj is not None and global_cond is not None:
            cond = global_cond
            if cond.dim() == 3:
                cond = cond.reshape(B, -1)
            cond_feat = self.global_cond_proj(cond).unsqueeze(1) # [B, 1, D]
            
            x = x + cond_feat # 基础入口注入

        if self.local_cond_proj is not None and local_cond is not None:
            x = x + self.local_cond_proj(local_cond)

        x = x + self.traj_pos_emb[:, :T, :]   # [B, T, D]

        # 🌟 修改点 5：核心黑科技 -> Fused Modulation (联合调制)
        if cond_feat is not None:
            cond_feat_expand = cond_feat.expand(-1, T, -1) 
            fused_modulator = t_emb + cond_feat_expand
        else:
            fused_modulator = t_emb

        for block in self.blocks:
            # 🌟 传入联合调制器，而非纯时间步
            x = block(x, fused_modulator) 

        trunk = x
        out = self.output_proj(x)

        if return_trunk:
            return out, trunk
        return out

    def _time_bias(self, timestep, batch_size: int, device: torch.device) -> torch.Tensor:
        timesteps = self._format_timesteps(timestep, batch_size, device)
        time_embed = self.time_embed(timesteps)
        return self.time_proj(time_embed).unsqueeze(1)

    @staticmethod
    def _format_timesteps(timestep, batch_size: int, device: torch.device) -> torch.Tensor:
        if not torch.is_tensor(timestep):
            timesteps = torch.tensor([timestep], dtype=torch.long, device=device)
        else:
            timesteps = timestep
            if timesteps.dim() == 0:
                timesteps = timesteps.unsqueeze(0)
            timesteps = timesteps.to(device)
        return timesteps.expand(batch_size)
