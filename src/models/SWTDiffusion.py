import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import pywt
import numpy as np
import math

# --- 1. 基础组件：正弦位置编码 ---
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

# --- 2. 核心网络：Conditional 1D-UNet ---
# 专门设计用于处理 (Batch, 16, 1000) 的小波系数
class ConditionalUNet1d(nn.Module):
    def __init__(self, in_channels, num_classes, base_channels=64):
        super().__init__()
        
        # 时间步嵌入 & 标签嵌入
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(base_channels),
            nn.Linear(base_channels, base_channels * 4),
            nn.GELU(),
            nn.Linear(base_channels * 4, base_channels * 4),
        )
        self.label_emb = nn.Embedding(num_classes, base_channels * 4)

        # 编码器 (Down)
        self.inc = nn.Sequential(
            nn.Conv1d(in_channels, base_channels, 3, padding=1),
            nn.GroupNorm(8, base_channels),
            nn.GELU()
        )
        self.down1 = nn.Sequential(
            nn.Conv1d(base_channels, base_channels * 2, 3, stride=2, padding=1), # 1000 -> 500
            nn.GroupNorm(16, base_channels * 2),
            nn.GELU()
        )
        self.down2 = nn.Sequential(
            nn.Conv1d(base_channels * 2, base_channels * 4, 3, stride=2, padding=1), # 500 -> 250
            nn.GroupNorm(32, base_channels * 4),
            nn.GELU()
        )

        # 瓶颈层
        self.bot1 = nn.Conv1d(base_channels * 4, base_channels * 4, 3, padding=1)
        self.bot2 = nn.Conv1d(base_channels * 4, base_channels * 4, 3, padding=1)

        # 解码器 (Up)
        self.up1 = nn.ConvTranspose1d(base_channels * 4, base_channels * 2, 4, 2, 1) # 250 -> 500
        self.up2 = nn.ConvTranspose1d(base_channels * 4, base_channels, 4, 2, 1)     # 500 -> 1000 (cat后通道翻倍所以输入是*4)
        
        self.outc = nn.Conv1d(base_channels * 2, in_channels, 1)

    def forward(self, x, t, y):
        # x: (B, 16, 1000)
        t_emb = self.time_mlp(t)      # (B, 256)
        y_emb = self.label_emb(y)     # (B, 256)
        emb = (t_emb + y_emb).unsqueeze(-1) # (B, 256, 1) 广播到时序维度

        # Downsample
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)

        # Bottleneck + Conditioning
        x3 = x3 + emb # 注入条件信息
        x3 = self.bot1(x3)
        x3 = self.bot2(x3)

        # Upsample
        x_up1 = self.up1(x3)
        # Skip Connection
        x_up1 = torch.cat([x_up1, x2], dim=1) 
        
        x_up2 = self.up2(x_up1)
        # Skip Connection
        x_up2 = torch.cat([x_up2, x1], dim=1)

        output = self.outc(x_up2)
        return output

# --- 3. Lightning Module (包含 SWT 逻辑) ---
class SWTDiffusion(pl.LightningModule):
    def __init__(self, 
                 input_channels=4,    # 原始信号通道数
                 seq_len=1000, 
                 num_classes=10, 
                 swt_level=3, 
                 wavelet='db2', 
                 lr=2e-4,
                 scale_factor=10.0):  # 用于归一化 SWT 系数
        super().__init__()
        self.save_hyperparameters()
        
        # 计算 SWT 后的总通道数: 4 * (3 + 1) = 16
        self.swt_channels = input_channels * (swt_level + 1)
        
        # 模型实例化
        self.model = ConditionalUNet1d(self.swt_channels, num_classes)
        
        # DDPM 调度表
        self.timesteps = 500
        betas = torch.linspace(1e-4, 0.02, self.timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        
        # 必须显式注册这三个，sampling 才会用到
        self.register_buffer('alphas_cumprod', alphas_cumprod) # 之前可能漏了这一行
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1.0 - alphas_cumprod))

    # --- SWT 变换 (CPU operation) ---
    def forward_swt(self, x_time):
        """将 (B, 1000, 4) 时域信号转换为 (B, 16, 1000) SWT 系数"""
        # x_time: (B, L, C) -> (B, C, L)
        x_np = x_time.permute(0, 2, 1).cpu().numpy()
        batch_coeffs = []
        
        for i in range(x_np.shape[0]):
            # 对每个样本的每个通道做 SWT
            # pywt.swt axis=-1 默认对最后一维操作
            # input: (4, 1000) -> output list of len 3: [(cA3, cD3), (cA2, cD2), (cA1, cD1)]
            # 每个元素形状 (4, 1000)
            coeffs = pywt.swt(x_np[i], self.hparams.wavelet, level=self.hparams.swt_level, axis=-1)
            
            # 展平逻辑：cA3, cD3, cD2, cD1 (顺序很重要，逆变换要对应)
            # shape: (4, 4, 1000) -> reshape/cat -> (16, 1000)
            flattened = [coeffs[0][0]] + [c[1] for c in coeffs]
            batch_coeffs.append(np.concatenate(flattened, axis=0))
            
        x_swt = torch.from_numpy(np.array(batch_coeffs)).to(self.device).float()
        
        # 简单的归一化，防止系数过大导致梯度爆炸
        return x_swt / self.hparams.scale_factor

    # --- Inverse SWT 变换 (CPU operation) ---
    def inverse_swt(self, x_swt):
        """将 (B, 16, 1000) SWT 系数还原为 (B, 1000, 4)"""
        # 反归一化
        x_swt = x_swt * self.hparams.scale_factor
        x_np = x_swt.cpu().numpy()
        batch_signals = []
        
        C = self.hparams.input_channels
        L = self.hparams.swt_level
        
        for i in range(x_np.shape[0]):
            sample_recon = []
            # 逐个通道还原 (0-3, 4-7, 8-11, 12-15)
            # 结构: [cA3, cD3, cD2, cD1]
            for ch in range(C):
                # 提取该通道对应的所有层系数
                # cA3: row (ch)
                # cD3: row (C + ch)
                # cD2: row (2C + ch) ...
                
                cA3 = x_np[i, ch, :]
                cD3 = x_np[i, C + ch, :]
                cD2 = x_np[i, 2*C + ch, :]
                cD1 = x_np[i, 3*C + ch, :]
                
                # 构造 pywt.iswt 需要的格式: [(cA3, cD3), (None, cD2), (None, cD1)]
                coeffs_list = [
                    (cA3, cD3),
                    (None, cD2),
                    (None, cD1)
                ]
                
                recon_ch = pywt.iswt(coeffs_list, self.hparams.wavelet)
                sample_recon.append(recon_ch)
            
            batch_signals.append(np.stack(sample_recon, axis=1)) # (1000, 4)
            
        return torch.from_numpy(np.array(batch_signals)).to(self.device).float()

    def training_step(self, batch, batch_idx):
        # 1. 获取数据 (B, 1000, 4), labels
        x_time, y = batch
        
        # 2. 在线 SWT 变换 (Time -> Freq)
        # 注意：如果在数据量极大时，建议离线处理好直接加载 SWT 系数
        x_0 = self.forward_swt(x_time) 
        
        # 3. 采样噪声和时间步
        t = torch.randint(0, self.timesteps, (x_0.shape[0],), device=self.device).long()
        noise = torch.randn_like(x_0)
        
        # 4. 加噪 (Forward Diffusion)
        sqrt_alpha = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        x_t = sqrt_alpha * x_0 + sqrt_one_minus_alpha * noise
        
        # 5. 预测噪声 (Reverse Process)
        pred_noise = self.model(x_t, t, y)
        
        # 6. 计算 SWT 域的 MSE Loss
        loss = F.mse_loss(pred_noise, noise)
        
        self.log('train_loss', loss, prog_bar=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.model.parameters(), lr=self.hparams.lr)