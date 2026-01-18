import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import torchmetrics
import matplotlib.pyplot as plt
import seaborn as sns
import math
from pytorch_lightning.loggers import TensorBoardLogger

# ==========================================
# 1. 核心组件 (Section II-A & Table III)
# ==========================================

class SelfAttention(nn.Module):
    """
    Self-Attention Mechanism (Section II-A-2, Eq. 2)
    计算时间维度上的长程依赖。
    Input: (Batch, Channels, Time) -> (B, 128, L/8)
    Output: (Batch, Channels, Time)
    """
    def __init__(self, dim):
        super(SelfAttention, self).__init__()
        self.dim = dim
        # 论文中提到 Q=K=V=F (前一层的输出)，所以这里不需要额外的 Linear 投影层
        # 直接在 forward 中进行矩阵运算

    def forward(self, x):
        B, C, T = x.size()
        
        # 调整维度以进行矩阵乘法: (Batch, Time, Channels)
        # Query, Key, Value 都是 x 自身
        Q = x.permute(0, 2, 1) # (B, T, C)
        K = x.permute(0, 2, 1) # (B, T, C)
        V = x.permute(0, 2, 1) # (B, T, C)
        
        # 计算 Attention Scores: (B, T, C) * (B, C, T) -> (B, T, T)
        # scores 表示不同时间步之间的相关性
        scores = torch.bmm(Q, K.transpose(1, 2)) / math.sqrt(C)
        attn_weights = F.softmax(scores, dim=-1)
        
        # 加权求和: (B, T, T) * (B, T, C) -> (B, T, C)
        output = torch.bmm(attn_weights, V)
        
        # 恢复维度: (B, C, T)
        return output.permute(0, 2, 1)

class LCLayer(nn.Module):
    """
    Latent Cluster Layer (Section II-A-3, Eq. 3)
    "Transfers feature maps into a single representation using a two-layer NN"
    实际上是将 Channel 维度从 128 压缩到 1，保留时间维度。
    """
    def __init__(self, in_channels, hidden_dim=64):
        super(LCLayer, self).__init__()
        # 使用 1x1 卷积等价于在通道维度上应用 MLP
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, hidden_dim, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, 1, kernel_size=1),
            nn.ReLU() # Table III 最后一行激活函数
        )

    def forward(self, x):
        # Input: (B, 128, L/8) -> Output: (B, 1, L/8)
        return self.net(x)

class TIEncoder(nn.Module):
    """
    Temporal Information-Based Encoder (Table III)
    包含 4 层 CNN，1 层 Self-Attention，1 层 LC Layer
    """
    def __init__(self):
        super(TIEncoder, self).__init__()
        
        # Layer 1: 1 -> 32, Pool
        self.layer1 = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )
        
        # Layer 2: 32 -> 64, Pool
        self.layer2 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )
        
        # Layer 3: 64 -> 64, Pool
        self.layer3 = nn.Sequential(
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )
        
        # Layer 4: 64 -> 128 (No Pooling immediately, follows SA)
        self.layer4_conv = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU()
        )
        
        # Self-Attention & Latent Cluster
        self.sa = SelfAttention(128)
        self.lc = LCLayer(128)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4_conv(x) # Shape: (B, 128, Len/8)
        
        x = self.sa(x)          # Shape: (B, 128, Len/8)
        x = self.lc(x)          # Shape: (B, 1, Len/8)
        
        return x

# ==========================================
# 2. PyTorch Lightning Module (Supervised Phase)
# ==========================================

class ContrastiveFaultDiagnosis(pl.LightningModule):
    def __init__(self, num_classes=13, input_length=600, learning_rate=0.008):
        """
        Args:
            num_classes: 故障类别数 (CUT1: 13, CUT2: 9/21)
            input_length: 输入信号长度 (CUT1: 600, CUT2: 200)
            learning_rate: 学习率 (Table IV Supervised: 0.008)
        """
        super().__init__()
        self.save_hyperparameters()
        
        # 1. TI-Encoder (Backbone)
        self.encoder = TIEncoder()
        
        # 2. 计算 Flatten 后的维度 (Section II-C)
        # 经过3次 MaxPool (stride=2)，长度变为 Length / 8
        # Latent Cluster 输出通道为 1
        self.feature_dim = int(input_length / 8) 
        
        # 3. Classifier (Table IV & Eq. 10)
        # CUT1 Structure: [75, 37, 13] -> Input 75, Hidden 37, Output 13
        self.classifier = nn.Sequential(
            nn.Linear(self.feature_dim, 37),
            nn.ReLU(),
            nn.Linear(37, num_classes)
        )
        
        # Metrics
        self.train_acc = torchmetrics.Accuracy(task="multiclass", num_classes=num_classes)
        self.val_acc = torchmetrics.Accuracy(task="multiclass", num_classes=num_classes)
        self.val_conf_matrix = torchmetrics.ConfusionMatrix(task="multiclass", num_classes=num_classes)

    def forward(self, x):
        # x shape: (Batch, Length) -> (Batch, 1, Length)
        if x.dim() == 2:
            x = x.unsqueeze(1)
            
        # 提取特征 (Encoder)
        features = self.encoder(x) # (B, 1, L/8)
        
        # Flatten: (B, 1, L/8) -> (B, L/8)
        features = features.flatten(1)
        
        # 分类 (Classifier)
        logits = self.classifier(features)
        return logits

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        
        self.train_acc(logits, y)
        self.log("train_loss", loss, prog_bar=True)
        self.log("train_acc", self.train_acc, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        preds = torch.argmax(logits, dim=1)
        
        self.val_acc(logits, y)
        self.val_conf_matrix.update(preds, y)
        
        self.log("val_loss", loss, prog_bar=True)
        self.log("val_acc", self.val_acc, prog_bar=True)

    def on_validation_epoch_end(self):
        # 绘制混淆矩阵
        cm = self.val_conf_matrix.compute().cpu().numpy()
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_title(f'Confusion Matrix Epoch {self.current_epoch}')
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')
        
        if self.logger and isinstance(self.logger, TensorBoardLogger):
            self.logger.experiment.add_figure("Confusion Matrix", fig, self.current_epoch)
        
        plt.close(fig)
        self.val_conf_matrix.reset()

    def configure_optimizers(self):
        # Table IV: Supervised Learning Rate = 0.008
        return torch.optim.Adam(self.parameters(), lr=self.hparams.learning_rate)

# ==========================================
# 使用示例
# ==========================================
if __name__ == "__main__":
    # 模拟论文 CUT1 数据 (Batch=8, Length=600)
    dummy_input = torch.randn(8, 600)
    dummy_target = torch.randint(0, 13, (8,))
    
    # 初始化模型
    model = ContrastiveFaultDiagnosis(num_classes=13, input_length=600)
    
    # 前向测试
    output = model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}") # Should be (8, 13)