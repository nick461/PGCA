import math
import torch
import torch.nn as nn
from torch.nn import functional as F
import numpy as np

from utils.graph_ops import postprocess_cf_graph, postprocess_graph_noise, project_cf_residual


class SinusoidalPositionEmbeddings(nn.Module):
    """正弦位置编码，用于时间步嵌入"""
    
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class UNetBlock(nn.Module):
    """U-Net风格的MLP块，带GroupNorm、时间/条件注入和残差连接"""
    
    def __init__(self, in_dim, out_dim, time_dim, cond_dim, num_groups=8, dropout=0.1):
        super().__init__()
        # GroupNorm需要特征维度能被num_groups整除
        # 为 in_dim 计算合适的 num_groups
        num_groups_in = min(num_groups, in_dim)
        while in_dim % num_groups_in != 0:
            num_groups_in -= 1
        
        # 为 out_dim 计算合适的 num_groups
        num_groups_out = min(num_groups, out_dim)
        while out_dim % num_groups_out != 0:
            num_groups_out -= 1
        
        self.norm1 = nn.GroupNorm(num_groups_in, in_dim)
        self.fc1 = nn.Linear(in_dim, out_dim)
        self.norm2 = nn.GroupNorm(num_groups_out, out_dim)
        self.fc2 = nn.Linear(out_dim, out_dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        
        # 时间和条件嵌入投影
        self.time_mlp = nn.Linear(time_dim, out_dim)
        self.cond_mlp = nn.Linear(cond_dim, out_dim)
        
        # 残差连接
        self.residual = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x, t_emb, cond_emb):
        # x: [batch, dim] -> 需要reshape为 [batch, dim, 1] 用于GroupNorm
        h = self.norm1(x.unsqueeze(-1)).squeeze(-1)
        h = self.act(h)
        h = self.fc1(h)
        
        # 注入时间和条件
        h = h + self.time_mlp(t_emb) + self.cond_mlp(cond_emb)
        
        h = self.norm2(h.unsqueeze(-1)).squeeze(-1)
        h = self.act(h)
        h = self.dropout(h)
        h = self.fc2(h)
        
        return h + self.residual(x)


class MLPUNet(nn.Module):
    """
    MLP-based U-Net with skip connections and GroupNorm
    结构: down1 -> down2 -> mid -> up2 -> up1
    Skip connections: down1 -> up1, down2 -> up2
    """
    
    def __init__(self, input_dim, hidden_dim, time_dim, cond_dim, num_groups=8, dropout=0.1):
        super().__init__()
        
        # 维度配置: input -> h*2 -> h*4 -> h*4 -> h*2 -> input
        dims = [input_dim, hidden_dim * 2, hidden_dim * 4]
        
        # Encoder (下采样路径)
        self.down1 = UNetBlock(dims[0], dims[1], time_dim, cond_dim, num_groups, dropout)
        self.down2 = UNetBlock(dims[1], dims[2], time_dim, cond_dim, num_groups, dropout)
        
        # Middle
        self.mid = UNetBlock(dims[2], dims[2], time_dim, cond_dim, num_groups, dropout)
        
        # Decoder (上采样路径) - 输入维度翻倍因为有skip connection
        self.up2 = UNetBlock(dims[2] * 2, dims[1], time_dim, cond_dim, num_groups, dropout)
        self.up1 = UNetBlock(dims[1] * 2, dims[0], time_dim, cond_dim, num_groups, dropout)
        
        # 输出层 - 计算合适的 num_groups
        out_num_groups = min(num_groups, dims[0])
        while dims[0] % out_num_groups != 0:
            out_num_groups -= 1
        self.out_norm = nn.GroupNorm(out_num_groups, dims[0])
        self.out_fc = nn.Linear(dims[0], input_dim)
        self.act = nn.GELU()
        
        # 使用标准初始化，让网络能够预测标准正态分布的噪声
        # 不要过度限制输出幅度，让网络在训练中学习正确的噪声尺度
        nn.init.xavier_uniform_(self.out_fc.weight)
        nn.init.zeros_(self.out_fc.bias)

    def forward(self, x, t_emb, cond_emb):
        # Encoder
        h1 = self.down1(x, t_emb, cond_emb)      # [B, h*2]
        h2 = self.down2(h1, t_emb, cond_emb)     # [B, h*4]
        
        # Middle
        h = self.mid(h2, t_emb, cond_emb)        # [B, h*4]
        
        # Decoder with skip connections
        h = self.up2(torch.cat([h, h2], dim=-1), t_emb, cond_emb)   # [B, h*2]
        h = self.up1(torch.cat([h, h1], dim=-1), t_emb, cond_emb)   # [B, input_dim]
        
        # Output
        h = self.out_norm(h.unsqueeze(-1)).squeeze(-1)
        h = self.act(h)
        return self.out_fc(h)


class GraphMLPNoiseNet(nn.Module):
    
    def __init__(self, n_nodes, condition_dim, time_emb_dim=64, hidden_dim=256, condition_fusion="add"):
        super().__init__()
        self.n_nodes = n_nodes
        self.adj_dim = n_nodes * n_nodes
        self.triu_dim = n_nodes * (n_nodes - 1) // 2
        self.condition_fusion = str(condition_fusion)
        
        # 只建模上三角非对角边；对角线由图后处理设置。
        self.register_buffer('triu_indices', torch.triu_indices(n_nodes, n_nodes, offset=1))
        
        # 时间嵌入
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim * 2),
            nn.GELU(),
            nn.Linear(time_emb_dim * 2, time_emb_dim),
        )
        
        # 条件嵌入
        self.cond_mlp = nn.Sequential(
            nn.Linear(condition_dim, time_emb_dim),
            nn.GELU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        self.source_mlp = nn.Sequential(
            nn.LayerNorm(self.triu_dim),
            nn.Linear(self.triu_dim, time_emb_dim),
            nn.GELU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )
        if self.condition_fusion == "concat":
            self.cond_norm = nn.LayerNorm(time_emb_dim)
            self.source_norm = nn.LayerNorm(time_emb_dim)
            self.fusion_mlp = nn.Sequential(
                nn.Linear(time_emb_dim * 2, time_emb_dim * 2),
                nn.GELU(),
                nn.Linear(time_emb_dim * 2, time_emb_dim),
            )
        
        # U-Net主干网络（带skip connections和GroupNorm）
        self.unet = MLPUNet(
            input_dim=self.triu_dim,
            hidden_dim=hidden_dim,
            time_dim=time_emb_dim,
            cond_dim=time_emb_dim,
            num_groups=8,
            dropout=0.1
        )
        
        print(
            f"[GraphMLPNoiseNet] source-conditioned CF graph U-Net, "
            f"offdiag dims: {self.adj_dim} -> {self.triu_dim}, "
            f"condition_fusion={self.condition_fusion}"
        )

    def _to_triu(self, x):
        """将完整邻接矩阵转换为上三角向量"""
        # x: [batch, 1, n_nodes, n_nodes]
        batch_size = x.shape[0]
        x_2d = x.squeeze(1)  # [batch, n_nodes, n_nodes]
        # 提取上三角元素
        triu_vals = x_2d[:, self.triu_indices[0], self.triu_indices[1]]  # [batch, triu_dim]
        return triu_vals
    
    def _from_triu(self, triu_vals):
        """将上三角非对角向量恢复为完整对称矩阵"""
        # triu_vals: [batch, triu_dim]
        batch_size = triu_vals.shape[0]
        # 创建空矩阵
        x = torch.zeros(batch_size, self.n_nodes, self.n_nodes, device=triu_vals.device, dtype=triu_vals.dtype)
        # 填充上三角
        x[:, self.triu_indices[0], self.triu_indices[1]] = triu_vals
        # 对称化。对角线没有进入向量化，因此保持为 0。
        x = x + x.transpose(-2, -1)
        return x.unsqueeze(1)  # [batch, 1, n_nodes, n_nodes]

    def _source_embedding(self, source, batch_size, device):
        if source is None:
            source_triu = torch.zeros(batch_size, self.triu_dim, device=device)
        else:
            if source.dim() == 3:
                source = source.unsqueeze(1)
            if source.shape[0] != batch_size:
                if source.shape[0] == 1:
                    source = source.expand(batch_size, -1, -1, -1)
                else:
                    raise ValueError(f"source batch {source.shape[0]} does not match x batch {batch_size}")
            source_triu = self._to_triu(source.to(device))
        return self.source_mlp(source_triu)

    def project_graph_state(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        projected = postprocess_graph_noise(x).unsqueeze(1)
        return projected

    def forward(self, x, t, condition, source=None):
        batch_size = x.shape[0]
        
        # 转换为上三角表示
        x_triu = self._to_triu(x)  # [batch, triu_dim]
        
        # 时间和条件嵌入
        t_emb = self.time_mlp(t.float())
        label_emb = self.cond_mlp(condition)
        source_emb = self._source_embedding(source, batch_size, x.device)
        if self.condition_fusion == "concat":
            c_emb = self.fusion_mlp(
                torch.cat(
                    [self.cond_norm(label_emb), self.source_norm(source_emb)],
                    dim=-1,
                )
            )
        else:
            c_emb = label_emb + source_emb
        
        # U-Net前向传播
        out_triu = self.unet(x_triu, t_emb, c_emb)
        
        # 恢复为完整对称矩阵
        out = self._from_triu(out_triu)
        
        return out


class GraphDiffusion(nn.Module):
    
    def __init__(self, args, feature_dim, condition_dim, hidden_dim, num_timesteps, 
                 noise_schedule, device, vae_model=None):
        super().__init__()
        self.device = device
        self.condition_dim = condition_dim
        self.hidden_dim = hidden_dim
        self.num_timesteps = num_timesteps
        self.num_nodes = getattr(args, 'nodes', 200)
        self.args = args
        
        # MLP噪声预测网络
        mlp_hidden_dim = getattr(args, 'diffusion_mlp_hidden_dim', 256)
        self.model = GraphMLPNoiseNet(
            n_nodes=self.num_nodes,
            condition_dim=condition_dim,
            time_emb_dim=hidden_dim,
            hidden_dim=mlp_hidden_dim,
            condition_fusion=getattr(args, "diffusion_condition_fusion", "add"),
        ).to(device)
        if self.prediction_type() == "x0" and self.x0_parameterization() in {"source_skip", "source_skip_linear"}:
            nn.init.zeros_(self.model.unet.out_fc.weight)
            nn.init.zeros_(self.model.unet.out_fc.bias)
        
        # 噪声调度
        if noise_schedule == 'cosine':
            betas = self._cosine_beta_schedule(num_timesteps)
        elif noise_schedule == 'linear':
            beta_start = getattr(args, 'beta_start', 0.0001)
            beta_end = getattr(args, 'beta_end', 0.02)
            betas = self._linear_beta_schedule(num_timesteps, beta_start, beta_end)
            
        
        # 注册缓冲区
        self.register_buffer('betas', torch.from_numpy(betas).float())
        self.register_buffer('alphas', 1. - self.betas)
        self.register_buffer('alphas_cumprod', torch.cumprod(self.alphas, dim=0))
        self.register_buffer('alphas_cumprod_prev', 
                             F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0))
        
        # 采样所需的参数
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(self.alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', 
                             torch.sqrt(1. - self.alphas_cumprod))
        self.register_buffer('sqrt_recip_alphas', torch.sqrt(1.0 / self.alphas))
        
        # 后验方差
        self.register_buffer('posterior_variance',
                             self.betas * (1. - self.alphas_cumprod_prev) / (1. - self.alphas_cumprod))

    def _cosine_beta_schedule(self, timesteps, s=0.008):
        """Cosine噪声调度"""
        steps = timesteps + 1
        x = np.linspace(0, timesteps, steps)
        alphas_cumprod = np.cos(((x / timesteps) + s) / (1 + s) * np.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return np.clip(betas, 0.0001, 0.9999)

    def _linear_beta_schedule(self, timesteps, beta_start, beta_end):
        """线性噪声调度"""
        return np.linspace(beta_start, beta_end, timesteps)

    def q_sample(self, x_0, t, noise=None):
        """前向扩散过程：给x_0添加噪声得到x_t"""
        if noise is None:
            noise = torch.randn_like(x_0)
        
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        
        return sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise

    def forward(self, e_0, features, t, condition, noise=None, edge_mask=None):

        if noise is None:
            noise = torch.randn_like(e_0)
        
        # 前向扩散：添加噪声
        e_t = self.q_sample(e_0, t, noise)
        
        # 预测噪声或 x0，取决于配置；forward 保持返回第一输出用于兼容旧调用。
        _, _, model_out = self.predict_x0_and_noise(e_t, t, condition, source=features)
        
        return model_out, noise, edge_mask

    def prediction_type(self):
        return str(getattr(self.args, "diffusion_prediction_type", "epsilon"))

    def x0_parameterization(self):
        return str(getattr(self.args, "diffusion_x0_parameterization", "direct"))

    def _match_source_batch(self, source, batch_size, device):
        if source is None:
            return None
        source = source.to(device)
        if source.dim() == 3:
            source = source.unsqueeze(1)
        if source.shape[0] != batch_size:
            if source.shape[0] == 1:
                source = source.expand(batch_size, -1, -1, -1)
            else:
                raise ValueError(f"source batch {source.shape[0]} does not match x_t batch {batch_size}")
        return source

    def predict_x0_and_noise(self, x_t, t, condition, source=None):
        model_out = self.model(x_t, t, condition, source=source)
        alpha_t = self.alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_alpha_t = torch.sqrt(alpha_t).clamp_min(0.1)
        sqrt_one_minus_alpha_t = torch.sqrt(1.0 - alpha_t)
        if self.prediction_type() == "x0":
            if self.x0_parameterization() in {"source_skip", "source_skip_linear"} and source is not None:
                source_graph = self._match_source_batch(source, x_t.shape[0], x_t.device)
                scale = float(getattr(self.args, "diffusion_x0_residual_scale", 0.5))
                residual = model_out if self.x0_parameterization() == "source_skip_linear" else torch.tanh(model_out)
                pred_x0 = postprocess_cf_graph(source_graph + scale * residual).unsqueeze(1)
            else:
                pred_x0 = postprocess_cf_graph(model_out).unsqueeze(1)
            pred_noise = (x_t - sqrt_alpha_t * pred_x0) / sqrt_one_minus_alpha_t.clamp_min(1e-6)
        else:
            pred_noise = model_out
            pred_x0 = (x_t - sqrt_one_minus_alpha_t * pred_noise) / sqrt_alpha_t
        return pred_x0, pred_noise, model_out

    def sample_cf_graph(
        self,
        features,
        condition,
        num_steps,
        num_samples=1,
        sampling_init=None,
        sampling_t_start_frac=None,
        source_init_noise_scale=None,
        sampling_update=None,
        target_anchor=None,
        anchor_weight=None,
    ):
        batch_size = condition.shape[0]
        condition_expanded = condition.repeat_interleave(num_samples, dim=0)
        source_expanded = None
        if features is not None:
            source_expanded = features.to(self.device)
            if source_expanded.dim() == 3:
                source_expanded = source_expanded.unsqueeze(1)
            source_expanded = source_expanded.repeat_interleave(num_samples, dim=0)
        anchor_expanded = None
        if target_anchor is not None:
            anchor_expanded = target_anchor.to(self.device)
            if anchor_expanded.dim() == 2:
                anchor_expanded = anchor_expanded.unsqueeze(0)
            if anchor_expanded.shape[0] == 1 and batch_size > 1:
                anchor_expanded = anchor_expanded.expand(batch_size, -1, -1)
            elif anchor_expanded.shape[0] != batch_size:
                raise ValueError("target_anchor batch must match condition batch or contain one graph")
            anchor_expanded = anchor_expanded.repeat_interleave(num_samples, dim=0)
        effective_batch_size = batch_size * num_samples

        sampling_init = str(
            sampling_init
            if sampling_init is not None
            else getattr(self.args, "sampling_init", "noise")
        )
        t_start = self.num_timesteps - 1
        if sampling_init == "source_noisy" and source_expanded is not None:
            frac = (
                sampling_t_start_frac
                if sampling_t_start_frac is not None
                else getattr(self.args, "sampling_t_start_frac", 1.0)
            )
            frac = max(0.0, min(1.0, float(frac)))
            t_start = max(1, min(self.num_timesteps - 1, int(round(frac * (self.num_timesteps - 1)))))
            noise_scale = (
                source_init_noise_scale
                if source_init_noise_scale is not None
                else getattr(self.args, "source_init_noise_scale", 1.0)
            )
            init_t = torch.full(
                (effective_batch_size,), int(t_start), device=self.device, dtype=torch.long
            )
            init_noise = float(noise_scale) * torch.randn_like(source_expanded)
            init_noise = postprocess_graph_noise(init_noise).unsqueeze(1)
            x_t = self.q_sample(source_expanded, init_t, noise=init_noise)
        else:
            x_t = torch.randn(
                (effective_batch_size, 1, self.num_nodes, self.num_nodes),
                device=self.device,
                requires_grad=True,
            )
            x_t = postprocess_graph_noise(x_t).unsqueeze(1)

        if num_steps is None or num_steps >= t_start + 1:
            timesteps = list(range(t_start, -1, -1))
        else:
            timesteps = torch.linspace(
                t_start, 0, steps=int(num_steps), device=self.device
            ).long().tolist()
            timesteps = sorted(set(int(t) for t in timesteps), reverse=True)

        update = str(
            sampling_update
            if sampling_update is not None
            else getattr(self.args, "sampling_update", "ddim")
        )
        if update == "x0_direct":
            t_tensor = torch.full(
                (effective_batch_size,), int(t_start), device=self.device, dtype=torch.long
            )
            pred_x0, _, _ = self.predict_x0_and_noise(
                x_t, t_tensor, condition_expanded, source=source_expanded
            )
            sampled = postprocess_cf_graph(pred_x0)
            if source_expanded is None:
                return sampled
            return project_cf_residual(
                source_expanded,
                sampled,
                float(getattr(self.args, "cf_edit_top_percent", 100.0)),
                target_anchor=anchor_expanded,
                anchor_weight=float(
                    anchor_weight
                    if anchor_weight is not None
                    else getattr(self.args, "cf_edit_anchor_weight", 1.0)
                ),
            )

        for i, t in enumerate(timesteps):
            t_tensor = torch.full(
                (effective_batch_size,), int(t), device=self.device, dtype=torch.long
            )
            pred_x0, pred_noise, _ = self.predict_x0_and_noise(
                x_t, t_tensor, condition_expanded, source=source_expanded
            )
            if i == len(timesteps) - 1:
                x_t = self.model.project_graph_state(pred_x0)
            else:
                t_next = timesteps[i + 1]
                alpha_t_next = self.alphas_cumprod[t_next].view(-1, 1, 1, 1)
                sqrt_alpha_t_next = torch.sqrt(alpha_t_next)
                sqrt_one_minus_alpha_t_next = torch.sqrt(1 - alpha_t_next)
                x_t = self.model.project_graph_state(
                    sqrt_alpha_t_next * pred_x0
                    + sqrt_one_minus_alpha_t_next * pred_noise
                )

        sampled = postprocess_cf_graph(x_t)
        if source_expanded is None:
            return sampled
        return project_cf_residual(
            source_expanded,
            sampled,
            float(getattr(self.args, "cf_edit_top_percent", 100.0)),
            target_anchor=anchor_expanded,
            anchor_weight=float(
                anchor_weight
                if anchor_weight is not None
                else getattr(self.args, "cf_edit_anchor_weight", 1.0)
            ),
        )
