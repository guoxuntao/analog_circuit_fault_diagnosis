import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import torchmetrics
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pytorch_lightning.loggers import TensorBoardLogger

# --------------------------------
# 1. VQ-VAE 核心组件 (Vector Quantizer)
# --------------------------------
class VectorQuantizer(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, commitment_cost=0.25):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost
        
        self.embedding = nn.Embedding(self.num_embeddings, self.embedding_dim)
        self.embedding.weight.data.uniform_(-1/self.num_embeddings, 1/self.num_embeddings)

    def forward(self, x):
        # x shape: (B, C, L) -> (B, L, C)
        x = x.permute(0, 2, 1).contiguous()
        flat_x = x.view(-1, self.embedding_dim)
        
        # 计算距离并量化
        distances = torch.sum(flat_x**2, dim=1, keepdim=True) + \
                    torch.sum(self.embedding.weight**2, dim=1) - \
                    2 * torch.matmul(flat_x, self.embedding.weight.t())
        
        encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
        quantized = self.embedding(encoding_indices).view(x.shape)
        
        # 损失计算 (VQ Loss)
        e_latent_loss = F.mse_loss(quantized.detach(), x)
        q_latent_loss = F.mse_loss(quantized, x.detach())
        loss = q_latent_loss + self.commitment_cost * e_latent_loss
        
        # 直通估计器
        quantized = x + (quantized - x).detach()
        return quantized.permute(0, 2, 1).contiguous(), loss, encoding_indices

# --------------------------------
# 2. 最小 GPT-2 模块 (Classifier Head)
# --------------------------------
class MiniGPT2Classifier(nn.Module):
    def __init__(self, num_tokens, vq_dim, embed_dim, n_head, n_layer, seq_len, num_classes):
        super().__init__()
        # VQ 出来的维度是 vq_dim，通过线性层映射到 GPT 的 embed_dim
        self.token_emb = nn.Embedding(num_tokens, embed_dim)
        self.pos_emb = nn.Parameter(torch.zeros(1, seq_len, embed_dim))
        
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, 
            nhead=n_head, 
            dim_feedforward=embed_dim * 4, 
            batch_first=True,
            dropout=0.1 # 增加少量 Dropout 防止过拟合
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layer)
        
        self.ln_f = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, indices, seq_len):
        x = self.token_emb(indices) + self.pos_emb[:, :seq_len, :]
        x = self.transformer(x)
        x = self.ln_f(x)
        # 故障分类通常取最后一个时间步，或者全局平均池化
        return self.head(x[:, -1, :])

# --------------------------------
# 3. 完整 Lightning Module
# --------------------------------
class VQVAE_GPT_Diagnosis(pl.LightningModule):
    def __init__(self, num_classes, input_channels=1, learning_rate=1e-3):
        super().__init__()
        self.save_hyperparameters()
        
        # 关键参数设定
        vq_embed_dim = 64  # 从 16 增加到 64，显著提升特征容量
        gpt_embed_dim = 256 # GPT 内部处理维度
        
        # Encoder: 2000 -> 125 (16x 压缩)
        self.encoder = nn.Sequential(
            nn.Conv1d(input_channels, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(32), # 增加 BN 稳定 200 epoch 的训练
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
            nn.Conv1d(128, vq_embed_dim, kernel_size=1) 
        )
        
        self.vq = VectorQuantizer(num_embeddings=512, embedding_dim=vq_embed_dim)
        
        self.gpt = MiniGPT2Classifier(
            num_tokens=512, 
            vq_dim=vq_embed_dim,
            embed_dim=gpt_embed_dim,
            n_head=8, 
            n_layer=4, 
            seq_len=130, 
            num_classes=num_classes
        )
        
        self.val_conf_matrix = torchmetrics.ConfusionMatrix(task="multiclass", num_classes=num_classes)

    def forward(self, x):
        if x.dim() == 2: x = x.unsqueeze(1)
        z = self.encoder(x)
        quantized, vq_loss, indices = self.vq(z)
        
        batch_size = x.shape[0]
        token_indices = indices.view(batch_size, -1)
        logits = self.gpt(token_indices, token_indices.shape[1])
        return logits, vq_loss

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits, vq_loss = self(x)
        clf_loss = F.cross_entropy(logits, y)
        # 注意：对于分类任务，clf_loss 的权重通常应该远大于 vq_loss
        loss = clf_loss + vq_loss 
        
        acc = (logits.argmax(1) == y).float().mean()
        self.log("train_loss", loss, prog_bar=True)
        self.log("train_acc", acc, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits, _ = self(x)
        loss = F.cross_entropy(logits, y)
        preds = torch.argmax(logits, dim=1)
        
        self.val_conf_matrix.update(preds, y)
        acc = (preds == y).float().mean()
        self.log("val_loss", loss, prog_bar=True)
        self.log("val_acc", acc, prog_bar=True)

    def on_validation_epoch_end(self):
        # 1. 计算混淆矩阵
        cm = self.val_conf_matrix.compute().cpu().numpy()
        
        # --- 新增：获取类别名称 ---
        # 尝试从 datamodule 中动态获取类别列表
        class_names = None
        if hasattr(self.trainer, 'datamodule') and hasattr(self.trainer.datamodule, 'label_encoder'):
            class_names = self.trainer.datamodule.label_encoder.classes_
        # -----------------------

        # 2. 绘制图形
        fig, ax = plt.subplots(figsize=(10, 8)) # 稍微调大尺寸以容纳文字标签
        
        import seaborn as sns
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues', 
            ax=ax,
            xticklabels=class_names if class_names is not None else 'auto', 
            yticklabels=class_names if class_names is not None else 'auto'
        )
        
        # 优化坐标轴显示
        ax.set_xlabel('Predicted Labels', fontsize=12)
        ax.set_ylabel('True Labels', fontsize=12)
        ax.set_title(f'Confusion Matrix Epoch {self.current_epoch}', fontsize=14)
        
        # 如果标签很长，旋转一下 x 轴标签防止重叠
        if class_names is not None:
            plt.xticks(rotation=45, ha='right')
            plt.yticks(rotation=0)
            
        plt.tight_layout() # 自动调整布局，防止标签被切掉

        # 3. 上传到 Logger
        if self.logger and hasattr(self.logger, 'experiment'):
            from pytorch_lightning.loggers import TensorBoardLogger
            if isinstance(self.logger, TensorBoardLogger):
                self.logger.experiment.add_figure("Confusion Matrix", fig, self.current_epoch)
        
        # 4. 清理内存
        plt.close(fig)
        
        # 5. 重置指标状态
        self.val_conf_matrix.reset()
    

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.hparams.learning_rate)
        
        # T_max 通常设为总 Epoch 数
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, 
            T_max=200,    # 对应你训练的 200 个 epoch
            eta_min=1e-6  # 最小学习率，不要降到 0，保留一点微调能力
        )
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
            },
        }