# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import math

# # ==========================================
# # 辅助组件：时间步嵌入 (Time Embedding)
# # ==========================================
# class SinusoidalPositionEmbeddings(nn.Module):
#     def __init__(self, dim):
#         super().__init__()
#         self.dim = dim

#     def forward(self, time):
#         device = time.device
#         half_dim = self.dim // 2
#         embeddings = math.log(10000) / (half_dim - 1)
#         embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
#         embeddings = time[:, None] * embeddings[None, :]
#         embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
#         return embeddings

# # ==========================================
# # 核心去噪网络：FeatureDenoisingNet (适配向量输入)
# # ==========================================
# class FeatureDenoisingNet(nn.Module):
#     """
#     修改版：基于 MLP 的去噪网络。
#     专门用于处理一维特征向量 (Shape: [Batch, Input_Dim])。
#     """
#     def __init__(self, input_dim, num_classes, time_emb_dim=32, hidden_dim=512):
#         super().__init__()
        
#         # 1. 时间步嵌入
#         self.time_mlp = nn.Sequential(
#             SinusoidalPositionEmbeddings(time_emb_dim),
#             nn.Linear(time_emb_dim, time_emb_dim),
#             nn.SiLU(),
#             nn.Linear(time_emb_dim, time_emb_dim),
#         )

#         # 2. 类别嵌入 (用于条件生成)
#         self.label_emb = nn.Embedding(num_classes, time_emb_dim)

#         # 3. 主干网络 (MLP Residual Block 结构)
#         # 输入维度 = 原始特征(input_dim) + 时间嵌入(time_emb_dim) + 类别嵌入(time_emb_dim)
#         self.input_proj = nn.Linear(input_dim + time_emb_dim * 2, hidden_dim)
        
#         # 第一个残差块
#         self.block1 = nn.Sequential(
#             nn.Linear(hidden_dim, hidden_dim),
#             nn.BatchNorm1d(hidden_dim),
#             nn.SiLU(),
#             nn.Dropout(0.1)
#         )
        
#         # 第二个残差块
#         self.block2 = nn.Sequential(
#             nn.Linear(hidden_dim, hidden_dim),
#             nn.BatchNorm1d(hidden_dim),
#             nn.SiLU(),
#             nn.Dropout(0.1)
#         )
        
#         # 输出投影：预测噪声，维度回到 input_dim
#         self.output_proj = nn.Linear(hidden_dim, input_dim)

#     def forward(self, x, t, labels):
#         """
#         x: [Batch, Input_Dim] (噪声化的特征向量)
#         t: [Batch] (时间步)
#         labels: [Batch] (类别标签)
#         """
#         # 生成嵌入
#         t_emb = self.time_mlp(t)      # [Batch, time_emb_dim]
#         l_emb = self.label_emb(labels) # [Batch, time_emb_dim]

#         # 拼接输入： 特征 + 时间信息 + 类别信息
#         # [Batch, Input_Dim + Time_Dim + Label_Dim]
#         x_input = torch.cat([x, t_emb, l_emb], dim=1) 
        
#         # MLP 处理
#         h = self.input_proj(x_input)
#         h = h + self.block1(h) # 残差连接
#         h = h + self.block2(h) # 残差连接
        
#         return self.output_proj(h)

# # ==========================================
# # 扩散逻辑封装：LatentDiffusionManager
# # ==========================================
# class LatentDiffusionManager(nn.Module):
#     def __init__(self, denoise_net, timesteps=1000, beta_start=0.0001, beta_end=0.02):
#         super().__init__()
#         self.model = denoise_net # 为了兼容性，这里属性名也可以叫 denoise_net
#         self.timesteps = timesteps

#         # 定义线性 beta 调度
#         self.register_buffer('betas', torch.linspace(beta_start, beta_end, timesteps))
#         self.register_buffer('alphas', 1. - self.betas)
#         self.register_buffer('alphas_cumprod', torch.cumprod(self.alphas, dim=0))
#         self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(self.alphas_cumprod))
#         self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - self.alphas_cumprod))

#     def forward(self, x, t, labels):
#         return self.model(x, t, labels)

#     def get_loss(self, x_0, labels):
#         """
#         计算训练损失
#         x_0: 真实特征 [Batch, Input_Dim]
#         labels: 类别 [Batch]
#         """
#         batch_size = x_0.shape[0]
#         device = x_0.device

#         # 1. 随机采样时间步 t
#         t = torch.randint(0, self.timesteps, (batch_size,), device=device).long()

#         # 2. 生成高斯噪声 (形状与 x_0 一致)
#         noise = torch.randn_like(x_0)

#         # 3. 加噪过程 (Forward Diffusion) -> 得到 x_t
#         # 注意：这里 view 的维度是 (-1, 1)，适配 2D Tensor [Batch, Dim]
#         sqrt_alpha_t = self.sqrt_alphas_cumprod[t].view(-1, 1)
#         sqrt_one_minus_alpha_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1)
        
#         x_t = sqrt_alpha_t * x_0 + sqrt_one_minus_alpha_t * noise

#         # 4. 模型预测噪声
#         predicted_noise = self.model(x_t, t, labels)

#         # 5. 计算 MSE Loss
#         return F.mse_loss(predicted_noise, noise)

#     @torch.no_grad()
#     def sample(self, num_samples, input_dim, labels, device):
#         """
#         采样/生成过程
#         """
#         self.model.eval()
#         # 从纯噪声开始
#         x = torch.randn((num_samples, input_dim), device=device)
        
#         for i in reversed(range(self.timesteps)):
#             t = torch.full((num_samples,), i, device=device, dtype=torch.long)
            
#             predicted_noise = self.model(x, t, labels)
            
#             # 采样公式 DDPM
#             beta_t = self.betas[i]
#             alpha_t = self.alphas[i]
#             alpha_cumprod_t = self.alphas_cumprod[i]
            
#             # Mean
#             mean = (1 / torch.sqrt(alpha_t)) * (x - ((beta_t) / torch.sqrt(1 - alpha_cumprod_t)) * predicted_noise)
            
#             if i > 0:
#                 noise = torch.randn_like(x)
#                 sigma_t = torch.sqrt(beta_t) 
#                 x = mean + sigma_t * noise
#             else:
#                 x = mean
                
#         return x
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import pytorch_lightning as pl
import torchmetrics
from pytorch_lightning.loggers import TensorBoardLogger
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 辅助组件：保持不变
# ==========================================
class SinusoidalPositionEmbeddings(nn.Module):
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

class FeatureDenoisingNet(nn.Module):
    def __init__(self, input_dim, num_classes, time_emb_dim=32, hidden_dim=512):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )
        self.label_emb = nn.Embedding(num_classes, time_emb_dim)
        self.input_proj = nn.Linear(input_dim + time_emb_dim * 2, hidden_dim)
        
        self.block1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.1)
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.1)
        )
        self.output_proj = nn.Linear(hidden_dim, input_dim)

    def forward(self, x, t, labels):
        t_emb = self.time_mlp(t)
        l_emb = self.label_emb(labels)
        x_input = torch.cat([x, t_emb, l_emb], dim=1) 
        h = self.input_proj(x_input)
        h = h + self.block1(h)
        h = h + self.block2(h)
        return self.output_proj(h)

# ==========================================
# Lightning 封装：DiffusionLightningModule
# ==========================================
class DiffusionLightningModule(pl.LightningModule):
    def __init__(self, configs):
        """
        configs 需要包含: 
        - input_dim, num_classes, learning_rate
        - timesteps, beta_start, beta_end
        """
        super().__init__()
        self.save_hyperparameters()
        self.configs = configs
        
        # 1. 核心去噪网络
        self.model = FeatureDenoisingNet(
            input_dim=configs.input_dim, 
            num_classes=configs.num_classes
        )

        # 2. 扩散参数预设 (Register Buffers)
        self.timesteps = configs.timesteps
        betas = torch.linspace(configs.beta_start, configs.beta_end, configs.timesteps)
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        
        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))

        # 3. 评价指标 (针对生成任务通常监控 MSE)
        self.train_mse = torchmetrics.MeanSquaredError()
        self.val_mse = torchmetrics.MeanSquaredError()

    def forward(self, x, t, labels):
        return self.model(x, t, labels)

    def training_step(self, batch, batch_idx):
        # 假设 batch 结构为 [features, labels]
        x_0, labels = batch[0], batch[-1]
        
        # 计算 Loss
        batch_size = x_0.shape[0]
        t = torch.randint(0, self.timesteps, (batch_size,), device=self.device).long()
        noise = torch.randn_like(x_0)

        sqrt_alpha_t = self.sqrt_alphas_cumprod[t].view(-1, 1)
        sqrt_one_minus_alpha_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1)
        
        x_t = sqrt_alpha_t * x_0 + sqrt_one_minus_alpha_t * noise
        predicted_noise = self.model(x_t, t, labels)
        
        loss = F.mse_loss(predicted_noise, noise)
        
        # Log 指标
        self.train_mse.update(predicted_noise, noise)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def on_train_epoch_end(self):
        self.log("train_mse_epoch", self.train_mse.compute())
        self.train_mse.reset()

    def validation_step(self, batch, batch_idx):
        x_0, labels = batch[0], batch[-1]
        t = torch.randint(0, self.timesteps, (x_0.shape[0],), device=self.device).long()
        noise = torch.randn_like(x_0)
        
        sqrt_alpha_t = self.sqrt_alphas_cumprod[t].view(-1, 1)
        sqrt_one_minus_alpha_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1)
        x_t = sqrt_alpha_t * x_0 + sqrt_one_minus_alpha_t * noise
        
        predicted_noise = self.model(x_t, t, labels)
        val_loss = F.mse_loss(predicted_noise, noise)
        
        self.val_mse.update(predicted_noise, noise)
        self.log("val_loss", val_loss, on_step=False, on_epoch=True, prog_bar=True)
        return val_loss

    def on_validation_epoch_end(self):
        self.log("val_mse_epoch", self.val_mse.compute())
        # 可选：在此处调用 sample() 并通过 TensorBoard 记录生成样本的分布图
        self.val_mse.reset()

    @torch.no_grad()
    def sample(self, num_samples, labels):
        """
        采样/生成接口
        labels: 期望生成的类别 [num_samples]
        """
        self.model.eval()
        device = self.device
        x = torch.randn((num_samples, self.configs.input_dim), device=device)
        
        for i in reversed(range(self.timesteps)):
            t = torch.full((num_samples,), i, device=device, dtype=torch.long)
            predicted_noise = self.model(x, t, labels)
            
            beta_t = self.betas[i]
            alpha_t = self.alphas[i]
            alpha_cumprod_t = self.alphas_cumprod[i]
            
            mean = (1 / torch.sqrt(alpha_t)) * (x - ((beta_t) / torch.sqrt(1 - alpha_cumprod_t)) * predicted_noise)
            
            if i > 0:
                noise = torch.randn_like(x)
                sigma_t = torch.sqrt(beta_t) 
                x = mean + sigma_t * noise
            else:
                x = mean
        return x

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.configs.learning_rate)
        # 使用你喜欢的 OneCycleLR 调度
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, 
            max_lr=self.configs.learning_rate, 
            total_steps=self.trainer.estimated_stepping_batches, 
            pct_start=0.3
        )
        return {
            "optimizer": optimizer, 
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"}
        }