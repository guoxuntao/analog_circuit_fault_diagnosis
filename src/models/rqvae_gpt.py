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
# 1. RQ-VAE 核心组件 (Residual Vector Quantizer)
# --------------------------------
class ResidualVectorQuantizer(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, num_quantizers, commitment_cost=0.25):
        """
        num_quantizers: RQ-VAE 的深度 (Depth)，即使用多少层残差量化
        """
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.num_quantizers = num_quantizers
        self.commitment_cost = commitment_cost
        
        # 创建多个码本 (Codebooks)
        self.layers = nn.ModuleList([
            nn.Embedding(self.num_embeddings, self.embedding_dim) 
            for _ in range(self.num_quantizers)
        ])
        
        # 初始化
        for layer in self.layers:
            layer.weight.data.uniform_(-1/self.num_embeddings, 1/self.num_embeddings)

    def forward(self, x):
        # x shape: (B, C, L) -> (B, L, C)
        x = x.permute(0, 2, 1).contiguous()
        inputs = x
        quantized_out = 0
        residual = x
        
        all_losses = 0
        all_indices = []
        
        # 迭代进行残差量化
        for i, layer in enumerate(self.layers):
            # 将 residual 展平计算距离
            flat_input = residual.view(-1, self.embedding_dim)
            
            # 计算距离: (x-y)^2 = x^2 + y^2 - 2xy
            distances = torch.sum(flat_input**2, dim=1, keepdim=True) + \
                        torch.sum(layer.weight**2, dim=1) - \
                        2 * torch.matmul(flat_input, layer.weight.t())
            
            # 获取当前层的 indices
            encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
            all_indices.append(encoding_indices)
            
            # 获取当前层的量化向量
            quantized = layer(encoding_indices).view(x.shape)
            
            # 累加量化结果
            quantized_out = quantized_out + quantized
            
            # 计算当前层的损失 (Commitment loss)
            # 这里的 loss 通常是对每层 residual 和 quantized 的差异
            e_latent_loss = F.mse_loss(quantized.detach(), residual)
            all_losses += self.commitment_cost * e_latent_loss
            
            # 更新残差：原始输入 - 当前累加的量化值 (或者直接用 residual - quantized)
            # RQ 的核心：下一层去拟合 (residual - quantized)
            residual = residual - quantized
            
        # 最终的 Quantization Loss (用于更新 Codebook)
        q_latent_loss = F.mse_loss(quantized_out, inputs.detach())
        loss = q_latent_loss + all_losses
        
        # 直通估计器 (Straight Through Estimator)
        # 也就是：前向传播用 quantized_out，反向传播梯度传给 inputs
        quantized_out = inputs + (quantized_out - inputs).detach()
        
        # Stack indices: (B, L, num_quantizers)
        all_indices = torch.cat(all_indices, dim=1).view(x.shape[0], x.shape[1], self.num_quantizers)
        
        return quantized_out.permute(0, 2, 1).contiguous(), loss, all_indices

# --------------------------------
# 2. GPT-2 Decoder 模块 (RQ-Transformer)
# --------------------------------
class GPT2DecoderClassifier(nn.Module):
    def __init__(self, num_tokens, vq_dim, embed_dim, n_head, n_layer, seq_len, num_classes, num_quantizers):
        super().__init__()
        self.embed_dim = embed_dim
        self.seq_len = seq_len
        self.num_quantizers = num_quantizers
        
        # 1. RQ-Embedding: 为每一层深度 (Depth) 定义一个 Embedding 层
        # 也就是 RQ-Transformer 的做法：将 D 个 code 的 embedding 相加作为该位置的输入
        self.token_embs = nn.ModuleList([
            nn.Embedding(num_tokens, embed_dim) for _ in range(num_quantizers)
        ])
        
        # 2. 这里的 Linear 用于将 VQ 维度映射到 GPT 维度 (如果维度不同)
        # 如果 vq_dim != embed_dim，需要映射；如果相同则可以是 Identity
        self.project_in = nn.Linear(embed_dim, embed_dim) if vq_dim != embed_dim else nn.Identity()

        # 3. Positional Embedding
        self.pos_emb = nn.Parameter(torch.zeros(1, seq_len, embed_dim))
        
        # 4. Decoder Block (GPT Structure)
        # 使用 TransformerEncoderLayer 但配合 Causal Mask 实现 Decoder 行为
        # 这是 PyTorch 实现 GPT 的标准方法
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, 
            nhead=n_head, 
            dim_feedforward=embed_dim * 4, 
            batch_first=True,
            activation="gelu",
            norm_first=True, # Pre-LN (GPT-2 standard)
            dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layer)
        
        self.ln_f = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, indices):
        # indices shape: (B, L, num_quantizers)
        batch_size, seq_len, depth = indices.shape
        
        # 1. 聚合 RQ Codes
        x = 0
        for d in range(depth):
            # 将每一层的 code 映射为 embedding 并相加
            x = x + self.token_embs[d](indices[:, :, d])
        
        # 2. 加上位置编码
        # 注意：需要截断以防 seq_len 变化
        current_seq_len = x.size(1)
        x = x + self.pos_emb[:, :current_seq_len, :]
        
        # 3. 生成 Causal Mask (上三角为 -inf)
        # 形状 (L, L)
        mask = torch.triu(torch.ones(current_seq_len, current_seq_len) * float('-inf'), diagonal=1)
        mask = mask.to(x.device)
        
        # 4. Transformer Forward (Passing mask makes it a Decoder)
        # is_causal=True 在新版 PyTorch 可用，但手动传 mask 兼容性更好
        x = self.transformer(x, mask=mask)
        
        x = self.ln_f(x)
        
        # 5. 分类头：通常取最后一个 Token 代表整个序列的特征
        return self.head(x[:, -1, :])

# --------------------------------
# 3. 完整 Lightning Module
# --------------------------------
class RQVAE_GPT_Diagnosis(pl.LightningModule):
    def __init__(self, num_classes, input_channels=1, learning_rate=1e-3):
        super().__init__()
        self.save_hyperparameters()
        
        # 参数设定
        self.vq_embed_dim = 64  
        self.gpt_embed_dim = 256 
        self.num_quantizers = 4 # RQ-VAE 的深度 (D=4)
        self.num_tokens = 512   # 码本大小
        
        # Encoder: 2000 -> 125
        self.encoder = nn.Sequential(
            nn.Conv1d(input_channels, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, self.vq_embed_dim, kernel_size=1) 
        )
        
        # 替换为 RQ-VAE
        self.vq = ResidualVectorQuantizer(
            num_embeddings=self.num_tokens, 
            embedding_dim=self.vq_embed_dim,
            num_quantizers=self.num_quantizers, # 深度
            commitment_cost=0.25
        )
        
        # 替换为 GPT Decoder
        self.gpt = GPT2DecoderClassifier(
            num_tokens=self.num_tokens, 
            vq_dim=self.vq_embed_dim,
            embed_dim=self.gpt_embed_dim,
            n_head=8, 
            n_layer=4, 
            seq_len=130, # 预估的最大长度，根据 Encoder 输出调整
            num_classes=num_classes,
            num_quantizers=self.num_quantizers
        )
        
        self.val_conf_matrix = torchmetrics.ConfusionMatrix(task="multiclass", num_classes=num_classes)

    def forward(self, x):
        if x.dim() == 2: x = x.unsqueeze(1)
        z = self.encoder(x)
        
        # RQ-VAE 返回 indices shape: (B, L, D)
        quantized, vq_loss, indices = self.vq(z)
        
        # GPT 输入现在需要 (B, L, D)
        logits = self.gpt(indices)
        
        return logits, vq_loss, quantized, z

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits, vq_loss, quantized, z = self(x)
        
        # 1. 分类损失
        clf_loss = F.cross_entropy(logits, y)
        
        # 2. 重构损失 (可选，如果你希望 VQ 真的保留信号特征)
        # 故障诊断任务中，通常加上重构损失有助于 Encoder 学习到更好的特征
        recon_loss = F.mse_loss(quantized, z.detach()) 
        
        # 总损失
        loss = clf_loss + vq_loss + 0.1 * recon_loss
        
        acc = (logits.argmax(1) == y).float().mean()
        self.log("train_loss", loss, prog_bar=True)
        self.log("train_clf_loss", clf_loss)
        self.log("train_vq_loss", vq_loss)
        self.log("train_acc", acc, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits, _, _, _ = self(x)
        loss = F.cross_entropy(logits, y)
        preds = torch.argmax(logits, dim=1)
        
        self.val_conf_matrix.update(preds, y)
        acc = (preds == y).float().mean()
        self.log("val_loss", loss, prog_bar=True)
        self.log("val_acc", acc, prog_bar=True)

    def on_validation_epoch_end(self):
        cm = self.val_conf_matrix.compute().cpu().numpy()
        class_names = None
        if hasattr(self.trainer, 'datamodule') and hasattr(self.trainer.datamodule, 'label_encoder'):
            class_names = self.trainer.datamodule.label_encoder.classes_

        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=class_names if class_names is not None else 'auto', 
            yticklabels=class_names if class_names is not None else 'auto'
        )
        ax.set_xlabel('Predicted Labels', fontsize=12)
        ax.set_ylabel('True Labels', fontsize=12)
        ax.set_title(f'Confusion Matrix Epoch {self.current_epoch}', fontsize=14)
        
        if class_names is not None:
            plt.xticks(rotation=45, ha='right')
            plt.yticks(rotation=0)
            
        plt.tight_layout()

        if self.logger and hasattr(self.logger, 'experiment'):
            from pytorch_lightning.loggers import TensorBoardLogger
            if isinstance(self.logger, TensorBoardLogger):
                self.logger.experiment.add_figure("Confusion Matrix", fig, self.current_epoch)
        
        plt.close(fig)
        self.val_conf_matrix.reset()

    def configure_optimizers(self):
        # 使用 Weight Decay 使得 GPT 训练更稳定
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.learning_rate, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=200, eta_min=1e-6
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
            },
        }