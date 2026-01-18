import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import torchmetrics
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import math

# --------------------------------
# Residual Vector Quantizer (保持不变)
# --------------------------------
class ResidualVectorQuantizer(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, num_quantizers, commitment_cost=0.25):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.num_quantizers = num_quantizers
        self.commitment_cost = commitment_cost
        self.layers = nn.ModuleList([
            nn.Embedding(self.num_embeddings, self.embedding_dim) 
            for _ in range(self.num_quantizers)
        ])
        for layer in self.layers:
            layer.weight.data.uniform_(-1/self.num_embeddings, 1/self.num_embeddings)

    def forward(self, x):
        x = x.permute(0, 2, 1).contiguous()
        inputs = x
        quantized_out = 0
        residual = x
        all_losses = 0
        all_indices = []
        for i, layer in enumerate(self.layers):
            flat_input = residual.view(-1, self.embedding_dim)
            distances = torch.sum(flat_input**2, dim=1, keepdim=True) + \
                        torch.sum(layer.weight**2, dim=1) - \
                        2 * torch.matmul(flat_input, layer.weight.t())
            encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
            all_indices.append(encoding_indices)
            quantized = layer(encoding_indices).view(x.shape)
            quantized_out = quantized_out + quantized
            e_latent_loss = F.mse_loss(quantized.detach(), residual)
            all_losses += self.commitment_cost * e_latent_loss
            residual = residual - quantized
        q_latent_loss = F.mse_loss(quantized_out, inputs.detach())
        loss = q_latent_loss + all_losses
        quantized_out = inputs + (quantized_out - inputs).detach()
        all_indices = torch.cat(all_indices, dim=1).view(x.shape[0], x.shape[1], self.num_quantizers)
        return quantized_out.permute(0, 2, 1).contiguous(), loss, all_indices

# --------------------------------
# Stage 1 Lightning Module (添加了验证步)
# --------------------------------
class Stage1_RQVAE(pl.LightningModule):
    def __init__(self, input_channels=1, learning_rate=1e-3):
        super().__init__()
        self.save_hyperparameters()
        
        self.vq_embed_dim = 64
        self.num_tokens = 512
        self.num_quantizers = 4

        # -------------------------------------------------------
        # 1. Encoder (3层下采样, 8倍压缩)
        # -------------------------------------------------------
        self.encoder = nn.Sequential(
            # Layer 1: Downsample (In -> 32)
            nn.Conv1d(input_channels, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(32), nn.ReLU(),
            
            # Layer 2: Downsample (32 -> 64)
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(64), nn.ReLU(),
            
            # Layer 3: Downsample (64 -> 128)
            nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(128), nn.ReLU(),
            
            # Projection: (128 -> vq_embed_dim), 不改变长度
            nn.Conv1d(128, self.vq_embed_dim, kernel_size=1) 
        )
        
        # -------------------------------------------------------
        # 2. Decoder (3层上采样, 8倍还原)
        # -------------------------------------------------------
        self.decoder = nn.Sequential(
            # Layer 1: Upsample (vq_dim -> 128)
            nn.Conv1d(self.vq_embed_dim, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='nearest'),
            
            # Layer 2: Upsample (128 -> 64)
            nn.Conv1d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='nearest'),
            
            # Layer 3: Upsample (64 -> 32)
            nn.Conv1d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='nearest'),
            
            # Final Layer: Output (32 -> In)
            nn.Conv1d(32, input_channels, kernel_size=3, padding=1)
        )
        
        # VQ 模块 (保持不变)
        self.vq = ResidualVectorQuantizer(
            num_embeddings=self.num_tokens, 
            embedding_dim=self.vq_embed_dim,
            num_quantizers=self.num_quantizers,
            commitment_cost=0.25
        )

    def forward(self, x):
        if x.dim() == 2: x = x.unsqueeze(1)
        z = self.encoder(x)
        quantized, vq_loss, indices = self.vq(z)
        x_recon = self.decoder(quantized)
        return x_recon, vq_loss, indices

    def training_step(self, batch, batch_idx):
        x, _ = batch 
        if x.dim() == 2: x = x.unsqueeze(1)
        
        x_recon, vq_loss, _ = self(x)
        
        recon_loss = F.mse_loss(x_recon, x)
        loss = recon_loss + vq_loss
        
        self.log("stage1_loss", loss, prog_bar=True)
        self.log("train_recon_loss", recon_loss)
        self.log("train_vq_loss", vq_loss)
        return loss

    # 【新增】Validation Step
    def validation_step(self, batch, batch_idx):
        x, _ = batch # 同样只需要 x，不需要标签
        if x.dim() == 2: x = x.unsqueeze(1)
        
        # 前向传播
        x_recon, vq_loss, _ = self(x)
        
        # 计算 Loss (逻辑同 training_step)
        recon_loss = F.mse_loss(x_recon, x)
        loss = recon_loss + vq_loss
        
        # 记录日志，注意 key 的名字通常加 "val_" 前缀
        # prog_bar=True 会让它显示在进度条上
        self.log("val_loss", loss, prog_bar=True, sync_dist=True)
        self.log("val_recon_loss", recon_loss, sync_dist=True)
        self.log("val_vq_loss", vq_loss, sync_dist=True)
        
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.learning_rate)
        # 可选：加个 LR Scheduler
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss", # 根据 val_loss 调整学习率
                "interval": "epoch",
                "frequency": 1,
            },
        }