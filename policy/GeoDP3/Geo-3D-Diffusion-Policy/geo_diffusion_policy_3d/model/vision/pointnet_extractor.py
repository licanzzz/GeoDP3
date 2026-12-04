# Modified for the GeoDP3 distribution (2026): integration and/or attribution notices.
# Original upstream copyright and license terms are retained; see NOTICE and THIRD_PARTY_NOTICES.md.
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import copy

from typing import Optional, Dict, Tuple, Union, List, Type
from termcolor import cprint
import pdb
import math


def create_mlp(
    input_dim: int,
    output_dim: int,
    net_arch: List[int],
    activation_fn: Type[nn.Module] = nn.ReLU,
    squash_output: bool = False,
) -> List[nn.Module]:
    """
    Create a multi layer perceptron (MLP), which is
    a collection of fully-connected layers each followed by an activation function.

    :param input_dim: Dimension of the input vector
    :param output_dim:
    :param net_arch: Architecture of the neural net
        It represents the number of units per layer.
        The length of this list is the number of layers.
    :param activation_fn: The activation function
        to use after each layer.
    :param squash_output: Whether to squash the output using a Tanh
        activation function
    :return:
    """

    if len(net_arch) > 0:
        modules = [nn.Linear(input_dim, net_arch[0]), activation_fn()]
    else:
        modules = []

    for idx in range(len(net_arch) - 1):
        modules.append(nn.Linear(net_arch[idx], net_arch[idx + 1]))
        modules.append(activation_fn())

    if output_dim > 0:
        last_layer_dim = net_arch[-1] if len(net_arch) > 0 else input_dim
        modules.append(nn.Linear(last_layer_dim, output_dim))
    if squash_output:
        modules.append(nn.Tanh())
    return modules


class PointNetEncoderXYZRGB(nn.Module):
    """Encoder for Pointcloud"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 1024,
        use_layernorm: bool = False,
        final_norm: str = "none",
        use_projection: bool = True,
        **kwargs,
    ):
        """_summary_

        Args:
            in_channels (int): feature size of input (3 or 6)
            input_transform (bool, optional): whether to use transformation for coordinates. Defaults to True.
            feature_transform (bool, optional): whether to use transformation for features. Defaults to True.
            is_seg (bool, optional): for segmentation or classification. Defaults to False.
        """
        super().__init__()
        block_channel = [64, 128, 256, 512]
        cprint("pointnet use_layernorm: {}".format(use_layernorm), "cyan")
        cprint("pointnet use_final_norm: {}".format(final_norm), "cyan")

        self.mlp = nn.Sequential(
            nn.Linear(in_channels, block_channel[0]),
            nn.LayerNorm(block_channel[0]) if use_layernorm else nn.Identity(),
            nn.ReLU(),
            nn.Linear(block_channel[0], block_channel[1]),
            nn.LayerNorm(block_channel[1]) if use_layernorm else nn.Identity(),
            nn.ReLU(),
            nn.Linear(block_channel[1], block_channel[2]),
            nn.LayerNorm(block_channel[2]) if use_layernorm else nn.Identity(),
            nn.ReLU(),
            nn.Linear(block_channel[2], block_channel[3]),
        )

        if final_norm == "layernorm":
            self.final_projection = nn.Sequential(nn.Linear(block_channel[-1], out_channels),
                                                  nn.LayerNorm(out_channels))
        elif final_norm == "none":
            self.final_projection = nn.Linear(block_channel[-1], out_channels)
        else:
            raise NotImplementedError(f"final_norm: {final_norm}")

    def forward(self, x):
        x = self.mlp(x)
        x = torch.max(x, 1)[0]
        x = self.final_projection(x)
        return x


class PointNetEncoderXYZ(nn.Module):
    """Encoder for Pointcloud"""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1024,
        use_layernorm: bool = False,
        final_norm: str = "none",
        use_projection: bool = True,
        **kwargs,
    ):
        """_summary_

        Args:
            in_channels (int): feature size of input (3 or 6)
            input_transform (bool, optional): whether to use transformation for coordinates. Defaults to True.
            feature_transform (bool, optional): whether to use transformation for features. Defaults to True.
            is_seg (bool, optional): for segmentation or classification. Defaults to False.
        """
        super().__init__()
        block_channel = [64, 128, 256]
        cprint("[PointNetEncoderXYZ] use_layernorm: {}".format(use_layernorm), "cyan")
        cprint("[PointNetEncoderXYZ] use_final_norm: {}".format(final_norm), "cyan")

        assert in_channels == 3, cprint(f"PointNetEncoderXYZ only supports 3 channels, but got {in_channels}", "red")

        self.mlp = nn.Sequential(
            nn.Linear(in_channels, block_channel[0]),
            nn.LayerNorm(block_channel[0]) if use_layernorm else nn.Identity(),
            nn.ReLU(),
            nn.Linear(block_channel[0], block_channel[1]),
            nn.LayerNorm(block_channel[1]) if use_layernorm else nn.Identity(),
            nn.ReLU(),
            nn.Linear(block_channel[1], block_channel[2]),
            nn.LayerNorm(block_channel[2]) if use_layernorm else nn.Identity(),
            nn.ReLU(),
        )

        if final_norm == "layernorm":
            self.final_projection = nn.Sequential(nn.Linear(block_channel[-1], out_channels),
                                                  nn.LayerNorm(out_channels))
        elif final_norm == "none":
            self.final_projection = nn.Linear(block_channel[-1], out_channels)
        else:
            raise NotImplementedError(f"final_norm: {final_norm}")

        self.use_projection = use_projection
        if not use_projection:
            self.final_projection = nn.Identity()
            cprint("[PointNetEncoderXYZ] not use projection", "yellow")

        VIS_WITH_GRAD_CAM = False
        if VIS_WITH_GRAD_CAM:
            self.gradient = None
            self.feature = None
            self.input_pointcloud = None
            self.mlp[0].register_forward_hook(self.save_input)
            self.mlp[6].register_forward_hook(self.save_feature)
            self.mlp[6].register_backward_hook(self.save_gradient)

    def forward(self, x):
        x = self.mlp(x)
        x = torch.max(x, 1)[0]
        x = self.final_projection(x)
        return x

    def save_gradient(self, module, grad_input, grad_output):
        """
        for grad-cam
        """
        self.gradient = grad_output[0]

    def save_feature(self, module, input, output):
        """
        for grad-cam
        """
        if isinstance(output, tuple):
            self.feature = output[0].detach()
        else:
            self.feature = output.detach()

    def save_input(self, module, input, output):
        """
        for grad-cam
        """
        self.input_pointcloud = input[0].detach()





def shuffle_point_torch(point_cloud):
    B, N, C = point_cloud.shape
    indices = torch.randperm(N, device=point_cloud.device)
    return point_cloud[:, indices]


def pad_point_torch(point_cloud, num_points):
    B, N, C = point_cloud.shape
    device = point_cloud.device
    if num_points > N:
        num_pad = num_points - N
        pad_points = torch.zeros(B, num_pad, C, device=device, dtype=point_cloud.dtype)
        point_cloud = torch.cat([point_cloud, pad_points], dim=1)
        point_cloud = shuffle_point_torch(point_cloud)
    return point_cloud


def uniform_sampling_torch(point_cloud, num_points):
    B, N, C = point_cloud.shape
    if num_points == N:
        return point_cloud
    if num_points > N:
        return pad_point_torch(point_cloud, num_points)
    indices = torch.randperm(N, device=point_cloud.device)[:num_points]
    sampled_points = point_cloud[:, indices]
    return sampled_points

try:
    from pytorch3d.ops import knn_points
    HAS_PYTORCH3D = True
except ImportError:
    HAS_PYTORCH3D = False
    cprint("Warning: pytorch3d not found, using slow PyTorch native KNN.", "red")

def knn_indices(xyz: torch.Tensor, k: int) -> torch.Tensor:
    """极速版 KNN 索引计算 (调用底层 Fused CUDA Kernel)"""
    if HAS_PYTORCH3D:
        # Pytorch3D 的底层极速实现：时间复杂度大幅降低，不占用 O(N^2) 显存
        # K=k+1 是因为包含了自己，返回的 idx 截取 [..., 1:]
        _, idx, _ = knn_points(xyz, xyz, K=k + 1)
        return idx[..., 1:]
    else:
        # 原生慢速实现 (你的旧代码)
        dist = torch.cdist(xyz, xyz)
        _, idx = torch.topk(dist, k=k + 1, dim=-1, largest=False)
        return idx[..., 1:]

class OrthogonalGeometryAdapter(nn.Module):
    """
    终极形态：正交几何适配器 (Orthogonal Geometry Adapter)
    核心卖点：解耦绝对位置与相对几何，通过空间注意力(Spatial Gating)进行安全注入
    """
    def __init__(self, h_dim: int, k: int = 16, hidden_dim: int = 64):
        super().__init__()
        self.k = k
        
        # 1. 纯粹的几何流 (Geometry Stream)：只吃相对坐标 rel (3维)
        self.geo_mlp = nn.Sequential(
            nn.Conv2d(3, hidden_dim, kernel_size=1),
            nn.LeakyReLU(negative_slope=0.0, inplace=True), 
            nn.Conv2d(hidden_dim, h_dim, kernel_size=1),
        )
        
        # 2. 空间门控流 (Spatial Gating Stream)：只吃绝对坐标 center (3维)
        # 用来决定：在当前这个绝对位置上，我到底需不需要参考局部的几何形状？

        gate_hidden = hidden_dim // 4
        self.gate_mlp = nn.Sequential(
            nn.Conv2d(3, gate_hidden, kernel_size=1),
            nn.LeakyReLU(negative_slope=0.0, inplace=True),
            nn.Conv2d(gate_hidden, h_dim, kernel_size=1),
            nn.Sigmoid() # 输出 0~1 的注意力权重
        )

        # 终极保护：让门控初始值为 0，也就是初始状态下完全屏蔽几何信息
        nn.init.constant_(self.gate_mlp[-2].weight, 0)
        nn.init.constant_(self.gate_mlp[-2].bias, -3.0) # Sigmoid(-3) 约等于 0.05，非常接近0
        
        self.norm = nn.LayerNorm(h_dim)

    def forward(self, xyz: torch.Tensor, idx: torch.Tensor = None) -> torch.Tensor:
        B, N, _ = xyz.shape
        if idx is None:
            idx = knn_indices(xyz, self.k)
        else:
            idx = idx[:, :, :self.k] 

        batch_idx = torch.arange(B, device=xyz.device).view(-1, 1, 1)
        nbr = xyz[batch_idx, idx, :]                       
        center = xyz.unsqueeze(2).expand(-1, -1, self.k, -1) 
        
        rel = nbr - center # [B, N, k, 3]                                

        # --- 核心改进：正交双流 ---
        # 1. 提取纯粹的几何特征
        rel_perm = rel.permute(0, 3, 1, 2).contiguous() # [B, 3, N, k]
        geo_feat = self.geo_mlp(rel_perm)               # [B, h_dim, N, k]
        
        # 2. 提取当前位置的门控掩码
        center_perm = center.permute(0, 3, 1, 2).contiguous()
        gate_mask = self.gate_mlp(center_perm)          # [B, h_dim, N, k]
        
        # 3. 门控调制 (Gated Modulation)：用绝对位置去“筛选”相对几何
        # 只有在绝对位置觉得有必要的地方，几何特征才能透传过来！
        gated_feat = geo_feat * gate_mask               # [B, h_dim, N, k]
        
        # 聚合邻居信息
        feat = gated_feat.max(dim=-1).values            # [B, h_dim, N]
        
        # 归一化并输出
        feat = feat.transpose(1, 2)
        feat = self.norm(feat)
        feat = feat.transpose(1, 2)
        
        return feat # 这个特征已经是绝对安全的了，可以直接加到主干上

class EdgeConvXYZBlock(nn.Module):
    """Stage 0: 处理原始 XYZ 输入的第一层 EdgeConv"""
    def __init__(self, out_dim: int, k: int = 16, hidden_dim: int = 64):
        super().__init__()
        self.k = k
        self.edge_mlp = nn.Sequential(
            nn.Conv2d(6, hidden_dim, kernel_size=1),
            nn.LeakyReLU(negative_slope=0.0, inplace=True), 
            nn.Conv2d(hidden_dim, out_dim, kernel_size=1),
            nn.LeakyReLU(negative_slope=0.0, inplace=True),
        )

    def forward(self, xyz: torch.Tensor, idx: torch.Tensor = None) -> torch.Tensor:
        B, N, _ = xyz.shape
        if idx is None:
            idx = knn_indices(xyz, self.k)
        else:
            # 🌟 核心修复：自动截取所需的邻居数
            idx = idx[:, :, :self.k]

        batch_idx = torch.arange(B, device=xyz.device).view(-1, 1, 1)
        nbr = xyz[batch_idx, idx, :]                                
        center = xyz.unsqueeze(2).expand(-1, -1, self.k, -1)       
        edge = torch.cat([center, nbr - center], dim=-1)           
        edge = edge.permute(0, 3, 1, 2).contiguous()               

        feat = self.edge_mlp(edge)                                 
        feat = feat.max(dim=-1).values                             
        return feat


class GlobalConvBlock(nn.Module):
    """Stage 1~4: 轻量级全局语义聚合块"""
    def __init__(self, dim: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=1),
            nn.LeakyReLU(negative_slope=0.0, inplace=True) 
        )
        self.fuse = nn.Sequential(
            nn.Conv1d(dim * 2, dim, kernel_size=1),
            nn.LeakyReLU(negative_slope=0.0, inplace=True) 
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        y_global = y.max(dim=-1, keepdim=True).values
        y = torch.cat([y, y_global.expand_as(y)], dim=1)
        y = self.fuse(y)
        return y

class EdgeConvDualScaleEncoder(nn.Module):
    """
    Contact-Aware Dual-Scale Point Encoder
    """
    def __init__(
        self,
        h_dim=128,
        out_channels=128,
        edge_k=16,
        edge_hidden_dim=64,
        use_lga=True,
        local_stages=(0, 1),
        lga_k=16,
        lga_hidden_dim=64,
        **kwargs,
    ):
        super().__init__()
        self.use_lga = use_lga
        self.local_stages = set(local_stages)

        self.stage0 = EdgeConvXYZBlock(out_dim=h_dim, k=edge_k, hidden_dim=edge_hidden_dim)
        
        self.stage1 = GlobalConvBlock(h_dim)
        self.stage2 = GlobalConvBlock(h_dim)
        self.stage3 = GlobalConvBlock(h_dim)
        self.stage4 = GlobalConvBlock(h_dim)

        if self.use_lga:
            self.lga_modules = nn.ModuleList([
                OrthogonalGeometryAdapter(h_dim=h_dim, k=lga_k, hidden_dim=lga_hidden_dim)
                for _ in range(len(local_stages))
            ])

        self.conv_out = nn.Conv1d(h_dim * 5, out_channels, kernel_size=1)

    def forward(self, x):
        xyz = x
        
        # 🌟 动态获取所需的最大 k 值，保证后续模块怎么切都不会越界
        max_k = self.stage0.k
        if self.use_lga and len(self.lga_modules) > 0:
            max_k = max(max_k, self.lga_modules[0].k)
            
        knn_idx = knn_indices(xyz, max_k)

        # Stage 0
        y = self.stage0(xyz, idx=knn_idx)
        feat_list = [y]  

        adapter_ptr = 0
        
        # Stage 1
        if self.use_lga and 0 in self.local_stages:
            y = y + self.lga_modules[adapter_ptr](xyz, idx=knn_idx)
            adapter_ptr += 1
        y = self.stage1(y)
        feat_list.append(y)

        # Stage 2
        if self.use_lga and 1 in self.local_stages:
            y = y + self.lga_modules[adapter_ptr](xyz, idx=knn_idx)
            adapter_ptr += 1
        y = self.stage2(y)
        feat_list.append(y)

        # Stage 3
        y = self.stage3(y)
        feat_list.append(y)

        # Stage 4
        y = self.stage4(y)
        feat_list.append(y)

        # 多尺度特征拼接
        out = torch.cat(feat_list, dim=1) # [B, h_dim*5, N]
        
        # 降维与池化
        out = self.conv_out(out)          # [B, out_channels, N]
        y_global = out.max(dim=-1).values # [B, out_channels]
        return y_global



class StateQueryGeometryAttention(nn.Module):
    """
    Robot-state query geometry attention.

    The robot state is used as a single query to attend to point-wise geometry
    features. The resulting state-relevant geometry context is used to modulate
    point features through a lightweight FiLM mechanism.

    Complexity:
        Q: [B, 1, C]
        K,V: [B, N, C]
        attention map: [B, heads, 1, N]
    This avoids expensive point-to-point self-attention.
    """
    def __init__(
        self,
        feat_dim: int,
        state_dim: int,
        num_heads: int = 4,
        hidden_dim: int = 128,
        dropout: float = 0.0,
        max_res_scale: float = 0.05,
        init_res_logit: float = -3.0,
    ):
        super().__init__()

        assert feat_dim % num_heads == 0, \
            f"feat_dim={feat_dim} must be divisible by num_heads={num_heads}"

        self.feat_dim = feat_dim
        self.state_dim = state_dim
        self.num_heads = num_heads
        self.head_dim = feat_dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Robot state -> query
        self.q_proj = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, feat_dim),
        )

        # Point feature -> key/value
        self.k_proj = nn.Conv1d(feat_dim, feat_dim, kernel_size=1)
        self.v_proj = nn.Conv1d(feat_dim, feat_dim, kernel_size=1)

        self.attn_dropout = nn.Dropout(dropout)

        # Context -> FiLM parameters
        self.film = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, feat_dim * 2),
        )

        # Zero-init: initial modulation is exactly near identity
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

        self.max_res_scale = max_res_scale
        self.res_scale_logit = nn.Parameter(torch.tensor(init_res_logit))
        self.last_attn = None
        self.last_attn_score = None

    def forward(
        self,
        point_feat: torch.Tensor,
        robot_state: torch.Tensor,
        return_attn: bool = False,
    ):
        """
        Args:
            point_feat:  [B, C, N]
            robot_state: [B, state_dim]

        Returns:
            modulated point_feat: [B, C, N]
        """
        B, C, N = point_feat.shape

        # Q: [B, heads, 1, head_dim]
        q = self.q_proj(robot_state)
        q = q.view(B, self.num_heads, self.head_dim).unsqueeze(2)

        # K,V: [B, heads, N, head_dim]
        k = self.k_proj(point_feat).transpose(1, 2).contiguous()
        v = self.v_proj(point_feat).transpose(1, 2).contiguous()

        k = k.view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        # Attention: [B, heads, 1, N]
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(attn, dim=-1)

        # ===== save attention for visualization =====
        # raw attention before dropout is more stable for visualization
        self.last_attn = attn.detach()  # [B, heads, 1, N]
        self.last_attn_score = attn.detach().mean(dim=1).squeeze(1)  # [B, N]
        # ============================================

        attn = self.attn_dropout(attn)

        # Context: [B, C]
        context = torch.matmul(attn, v)  # [B, heads, 1, head_dim]
        context = context.squeeze(2).transpose(1, 2).contiguous().view(B, C)

        gamma, beta = self.film(context).chunk(2, dim=-1)

        # Bounded residual strength
        alpha = self.max_res_scale * torch.sigmoid(self.res_scale_logit)

        gamma = torch.tanh(gamma).unsqueeze(-1)  # [B, C, 1]
        beta = beta.unsqueeze(-1)                # [B, C, 1]

        out = point_feat * (1.0 + alpha * gamma) + alpha * beta

        if return_attn:
            return out, attn

        return out

class MultiStagePointNetEncoder(nn.Module):
    """
    回归金字塔主干，保留每层的全局池化聚合，
    并在浅层阶段注入多个 LGA。
    """
    def __init__(
        self,
        h_dim=128,
        out_channels=128,
        num_layers=4,
        use_lga=True,
        local_stages=(0,), # <--- 强烈建议在 config 里只配 [0]
        lga_k=16,
        lga_hidden_dim=64,

        # Robot-state query geometry attention
        state_dim=None,
        use_state_query_attn=False,
        state_query_attn_stages=(0,),
        state_query_num_heads=4,
        state_query_hidden_dim=128,
        state_query_dropout=0.0,
        state_query_res_scale=0.05,
        state_query_init_logit=-3.0,
        **kwargs
    ):
        super().__init__()
        self.h_dim = h_dim
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.use_lga = use_lga
        self.local_stages = set(local_stages)

        self.act = nn.LeakyReLU(negative_slope=0.0, inplace=False)
        self.conv_in = nn.Conv1d(3, h_dim, kernel_size=1)

        if self.use_lga:
            self.lga_modules = nn.ModuleList([
                OrthogonalGeometryAdapter(h_dim=h_dim, k=lga_k, hidden_dim=lga_hidden_dim)
                for _ in range(len(self.local_stages))
            ])

        self.layers = nn.ModuleList()
        self.global_layers = nn.ModuleList()
        for _ in range(self.num_layers):
            self.layers.append(nn.Conv1d(h_dim, h_dim, kernel_size=1))
            self.global_layers.append(nn.Conv1d(h_dim * 2, h_dim, kernel_size=1))


        self.use_state_query_attn = use_state_query_attn
        self.state_query_attn_stages = set(state_query_attn_stages)

        if self.use_state_query_attn:
            if state_dim is None:
                raise ValueError(
                    "state_dim must be provided when use_state_query_attn=True"
                )

            self.state_query_attns = nn.ModuleDict({
                str(i): StateQueryGeometryAttention(
                    feat_dim=h_dim,
                    state_dim=state_dim,
                    num_heads=state_query_num_heads,
                    hidden_dim=state_query_hidden_dim,
                    dropout=state_query_dropout,
                    max_res_scale=state_query_res_scale,
                    init_res_logit=state_query_init_logit,
                )
                for i in self.state_query_attn_stages
            })
        else:
            self.state_query_attns = nn.ModuleDict()

        self.conv_out = nn.Conv1d(h_dim * self.num_layers, out_channels, kernel_size=1)
        
        # 🌟 修复 3 (Mamba Saver)：终端归一化，把狂飙的数值拉回正轨
        self.final_norm = nn.LayerNorm(out_channels)
        self.last_sqa_stage = None
        
        cprint(
            f"[MultiStagePointNetEncoder] use_lga: {self.use_lga}, "
            f"local_stages: {self.local_stages}, "
            f"use_state_query_attn: {self.use_state_query_attn}, "
            f"state_query_attn_stages: {self.state_query_attn_stages}",
            "cyan"
        )

    def forward(self, x, robot_state=None):
        # x: [B, N, 3]
        xyz = x
        
        max_k = 0
        if self.use_lga and len(self.lga_modules) > 0:
            max_k = max([module.k for module in self.lga_modules])
        knn_idx = knn_indices(xyz, max_k) if max_k > 0 else None

        x = x.transpose(1, 2)  # [B, 3, N]
        y = self.act(self.conv_in(x))  # [B, h_dim, N]

        adapter_ptr = 0
        
        if self.use_lga and 0 in self.local_stages:
            y = y + self.lga_modules[adapter_ptr](xyz, idx=knn_idx)
            adapter_ptr += 1

        feat_list = []
        for i in range(self.num_layers):
            y = self.act(self.layers[i](y))

            if self.use_lga and (i + 1) in self.local_stages:
                y = y + self.lga_modules[adapter_ptr](xyz, idx=knn_idx)
                adapter_ptr += 1

            # Robot-state query geometry attention
            if self.use_state_query_attn and i in self.state_query_attn_stages:
                if robot_state is None:
                    raise ValueError(
                        "robot_state is required when use_state_query_attn=True"
                    )
                y = self.state_query_attns[str(i)](
                    point_feat=y,
                    robot_state=robot_state,
                )
                # save which stage is used for visualization
                self.last_sqa_stage = i

            y_global = y.max(-1, keepdim=True).values
            y = torch.cat([y, y_global.expand_as(y)], dim=1)
            y = self.act(self.global_layers[i](y))
            feat_list.append(y)

        x = torch.cat(feat_list, dim=1)
        x = self.conv_out(x)
        x_global = x.max(-1).values # [B, out_channels]
        
        # 🌟 应用终端归一化，拯救 Mamba 的 AdaLN
        x_global = self.final_norm(x_global)
        
        return x_global


class DP3Encoder(nn.Module):
    def __init__(
        self,
        observation_space: Dict,
        img_crop_shape=None,
        out_channel=256,
        state_mlp_size=(64, 64),
        state_mlp_activation_fn=nn.ReLU,
        pointcloud_encoder_cfg=None,
        use_pc_color=False,
        pointnet_type="pointnet",
        point_downsample=True,
    ):
        super().__init__()
        self.imagination_key = "imagin_robot"
        self.state_key = "agent_pos"
        self.point_cloud_key = "point_cloud"
        self.rgb_image_key = "image"
        self.n_output_channels = out_channel

        self.use_imagined_robot = self.imagination_key in observation_space.keys()
        self.point_cloud_shape = observation_space[self.point_cloud_key]
        self.state_shape = observation_space[self.state_key]
        if self.use_imagined_robot:
            self.imagination_shape = observation_space[self.imagination_key]
        else:
            self.imagination_shape = None

        cprint(f"[DP3Encoder] point cloud shape: {self.point_cloud_shape}", "yellow")
        cprint(f"[DP3Encoder] state shape: {self.state_shape}", "yellow")

        self.use_pc_color = use_pc_color
        self.pointnet_type = pointnet_type
        self.downsample = point_downsample

        if pointcloud_encoder_cfg is None:
            pointcloud_encoder_cfg = {}
        if not isinstance(pointcloud_encoder_cfg, dict):
            pointcloud_encoder_cfg = dict(pointcloud_encoder_cfg)


        # Provide robot state dimension to point-cloud encoder
        pointcloud_encoder_cfg.setdefault("state_dim", self.state_shape[0])
        self.num_points = pointcloud_encoder_cfg.get("num_points", self.point_cloud_shape[0])

        if pointnet_type == "multi_stage_pointnet":
            if use_pc_color:
                raise NotImplementedError("multi_stage_pointnet supports xyz only.")
            self.extractor = MultiStagePointNetEncoder(**pointcloud_encoder_cfg)
        else:
            raise NotImplementedError(f"pointnet_type: {pointnet_type}")

        if len(state_mlp_size) == 0:
            raise RuntimeError(f"State mlp size is empty")
        elif len(state_mlp_size) == 1:
            net_arch = []
        else:
            net_arch = state_mlp_size[:-1]
        output_dim = state_mlp_size[-1]

        self.n_output_channels += output_dim
        self.state_mlp = nn.Sequential(
            *create_mlp(self.state_shape[0], output_dim, net_arch, state_mlp_activation_fn)
        )
        self.last_points = None
        self.last_state = None

        cprint(f"[DP3Encoder] output dim: {self.n_output_channels}", "red")

    def forward(self, observations: Dict) -> torch.Tensor:
        points = observations[self.point_cloud_key]
        
        if self.use_imagined_robot:
            img_points = observations[self.imagination_key][..., :points.shape[-1]]
            points = torch.concat([points, img_points], dim=1)

        if self.downsample:
            points = uniform_sampling_torch(points, self.num_points)

        if self.pointnet_type == "multi_stage_pointnet":
            points = points[..., :3]

        state = observations[self.state_key]

        # ===== save downsampled points and state for visualization =====
        self.last_points = points.detach()  # [B, N, 3]
        self.last_state = state.detach()
        # =============================================================

        if self.pointnet_type == "multi_stage_pointnet":
            pn_feat = self.extractor(points, robot_state=state)
        else:
            pn_feat = self.extractor(points)

        state_feat = self.state_mlp(state)
        final_feat = torch.cat([pn_feat, state_feat], dim=-1)

        return final_feat

    def output_shape(self):
        return self.n_output_channels
