import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import torchmetrics
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pytorch_lightning.loggers import TensorBoardLogger
from sklearn.manifold import TSNE
import math
# ==========================================
# Vanilla Transformer 基础组件
# ==========================================

class PositionalEmbedding(nn.Module):
    """传统 Transformer 必须的位置编码"""
    def __init__(self, d_model, max_len=5000):
        super(PositionalEmbedding, self).__init__()
        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: [Batch, Seq_len, D_model]
        return self.pe[:, :x.size(1)]

class DataEmbedding_Vanilla(nn.Module):
    """传统的特征嵌入: 将多维变量映射到 D_model，并加上位置信息"""
    def __init__(self, c_in, d_model, dropout=0.1):
        super(DataEmbedding_Vanilla, self).__init__()
        self.value_embedding = nn.Linear(c_in, d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark=None):
        # x: [Batch, Seq_len, Vars]
        # 如果存在协变量(x_mark)，可以在最后维度拼接
        if x_mark is not None:
            x = torch.cat([x, x_mark], dim=-1)
            
        x = self.value_embedding(x) + self.position_embedding(x)
        return self.dropout(x)

# ==========================================
# Vanilla Transformer 主模型 (作为 repmodel)
# ==========================================

class repmodel(nn.Module):
    """
    传统 Transformer 模型
    Token划分方式: 按时间步 (Time-step)
    """
    def __init__(self, configs):
        super(repmodel, self).__init__()
        self.use_norm = getattr(configs, 'use_norm', True)
        
        # 1. 嵌入层 (注意：如果使用x_mark，且配置里c_in没加上mark维度，可能需要调整c_in)
        self.embedding = DataEmbedding_Vanilla(configs.dec_in, configs.d_model, configs.dropout)
        
        # 2. 标准 Transformer 编码器层 (调用 PyTorch 原生的高效实现)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=configs.d_model,
            nhead=getattr(configs, 'n_heads', 8), # 默认8个头，你可以根据configs传入
            dim_feedforward=configs.d_ff,
            dropout=configs.dropout,
            activation=getattr(configs, 'activation', 'relu'),
            batch_first=True # 输入形状为 [Batch, Seq_len, D_model]
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=configs.e_layers)
        
        # 3. 分类器 (保持与你的创新模型一致的双路径池化映射)
        self.classifier = nn.Sequential(
            nn.Dropout(configs.dropout), 
            nn.Linear(configs.d_model * 2, configs.num_classes)
        )

    def forward(self, x_enc, x_mark_enc=None, return_features=False):
        # 1. 归一化处理 (在时间维度上)
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = (x_enc - means) / torch.sqrt(torch.var(x_enc, dim=1, keepdim=True) + 1e-5)
        
        # 2. Embedding: [Batch, Seq_len, Vars] -> [Batch, Seq_len, D_model]
        # 注意：这里会加入位置编码
        enc_out = self.embedding(x_enc, x_mark_enc)
        
        # 3. Encoder 特征提取
        enc_out = self.encoder(enc_out)
        
        # 4. 双路径池化融合 (针对 Seq_len 时间维度提取特征)
        avg_feat = torch.mean(enc_out, dim=1)           # [B, D_model]
        max_feat, _ = torch.max(enc_out, dim=1)         # [B, D_model]
        
        combined_feat = torch.cat([avg_feat, max_feat], dim=1) # [B, D_model * 2]
        
        # 5. 分类输出
        logits = self.classifier(combined_feat)
        
        if return_features:
            return logits, combined_feat
        return logits

# ==========================================
# Part 4: System Integration (LightningModule)
# ==========================================
class AnalogFaultTransformer(pl.LightningModule):
    def __init__(self, configs):
        super().__init__()
        self.save_hyperparameters()
        self.configs = configs
        self.backbone = repmodel(configs)
        self.criterion = nn.CrossEntropyLoss()
        
        # Metrics setup
        metrics = torchmetrics.MetricCollection([
            torchmetrics.Accuracy(task="multiclass", num_classes=configs.num_classes),
            torchmetrics.Precision(task="multiclass", num_classes=configs.num_classes, average='macro'),
            torchmetrics.Recall(task="multiclass", num_classes=configs.num_classes, average='macro'),
            torchmetrics.F1Score(task="multiclass", num_classes=configs.num_classes, average='macro')
        ])
        self.train_metrics = metrics.clone(prefix='train_')
        self.val_metrics = metrics.clone(prefix='val_')
        self.test_metrics = metrics.clone(prefix='test_')

        self.val_conf_matrix = torchmetrics.ConfusionMatrix(task="multiclass", num_classes=configs.num_classes)
        self.test_conf_matrix = torchmetrics.ConfusionMatrix(task="multiclass", num_classes=configs.num_classes)

        # Storage for t-SNE visualization
        self.test_features = []
        self.test_labels = []

    def forward(self, x, x_mark=None, return_features=False):
        return self.backbone(x, x_mark, return_features=return_features)

    def _shared_eval_step(self, batch, batch_idx):
        x, y = batch[0], batch[-1]
        x_mark = batch[1] if len(batch) == 3 else None
        logits = self(x, x_mark)
        loss = self.criterion(logits, y)
        preds = torch.argmax(logits, dim=1)
        return loss, logits, preds, y

    def training_step(self, batch, batch_idx):
        loss, logits, _, y = self._shared_eval_step(batch, batch_idx)
        self.train_metrics.update(logits, y)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def on_train_epoch_end(self):
        self.log_dict(self.train_metrics.compute())
        self.train_metrics.reset()

    def validation_step(self, batch, batch_idx):
        loss, logits, preds, y = self._shared_eval_step(batch, batch_idx)
        self.val_metrics.update(logits, y)
        self.val_conf_matrix.update(preds, y)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)

    def on_validation_epoch_end(self):
        self.log_dict(self.val_metrics.compute())
        self._plot_and_log_cm(self.val_conf_matrix, "Val")
        self.val_metrics.reset()

    def test_step(self, batch, batch_idx):
        x, y = batch[0], batch[-1]
        x_mark = batch[1] if len(batch) == 3 else None
        
        logits, feats = self.forward(x, x_mark, return_features=True)
        loss = self.criterion(logits, y)
        preds = torch.argmax(logits, dim=1)
        
        self.test_metrics.update(logits, y)
        self.test_conf_matrix.update(preds, y)
        
        self.test_features.append(feats.cpu())
        self.test_labels.append(y.cpu())
        
        self.log("test_loss", loss, on_step=False, on_epoch=True, prog_bar=True)

    def on_test_epoch_end(self):
        self.log_dict(self.test_metrics.compute())
        self._plot_and_log_cm(self.test_conf_matrix, "Test")
        self._plot_tsne()
        
        self.test_metrics.reset()
        self.test_features.clear()
        self.test_labels.clear()

    def _plot_tsne(self):
        print("💡 Generating t-SNE plot...")
        features = torch.cat(self.test_features).numpy()
        labels = torch.cat(self.test_labels).numpy()
        
        tsne = TSNE(n_components=2, init='pca', random_state=42)
        projections = tsne.fit_transform(features)
        
        fig = plt.figure(figsize=(10, 7))
        sns.scatterplot(
            x=projections[:, 0], y=projections[:, 1], 
            hue=labels, palette='tab10', legend='full', alpha=0.7
        )
        plt.title(f"t-SNE Visualization (Epoch {self.current_epoch})")
        
        if self.logger and isinstance(self.logger, TensorBoardLogger):
            self.logger.experiment.add_figure("Test_tSNE", fig, self.current_epoch)
        plt.close(fig)

    def _plot_and_log_cm(self, conf_matrix_tool, stage):
        cm = conf_matrix_tool.compute().cpu().numpy()
        
        class_names = None
        if hasattr(self.trainer, 'datamodule') and self.trainer.datamodule is not None:
            dm = self.trainer.datamodule
            if hasattr(dm, 'label_encoder'):
                class_names = dm.label_encoder.classes_
            elif hasattr(dm, 'classes'):
                class_names = dm.classes
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=class_names if class_names is not None else 'auto', 
            yticklabels=class_names if class_names is not None else 'auto'
        )
        
        ax.set_title(f"{stage} Confusion Matrix (Epoch {self.current_epoch})", fontsize=14)
        ax.set_xlabel('Predicted Labels', fontsize=12)
        ax.set_ylabel('True Labels', fontsize=12)

        if class_names is not None:
            plt.xticks(rotation=45, ha='right')
            plt.yticks(rotation=0)
            
        plt.tight_layout()

        if self.logger and isinstance(self.logger, TensorBoardLogger):
            self.logger.experiment.add_figure(f"{stage}_CM", fig, self.current_epoch)
        
        plt.close(fig)
        conf_matrix_tool.reset()
    
    def configure_optimizers(self):
        # Using Adam optimizer as described in the paper
        optimizer = torch.optim.Adam(self.parameters(), lr=self.configs.learning_rate)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.trainer.max_epochs, eta_min=self.configs.learning_rate * 0.01
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}