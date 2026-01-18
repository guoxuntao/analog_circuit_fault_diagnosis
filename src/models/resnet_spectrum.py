import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode
from torchvision import models
import torch.nn.functional as F
import pytorch_lightning as pl
import torchmetrics
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pytorch_lightning.loggers import TensorBoardLogger

class SpectrumProcessor3D(nn.Module):
    """生成 3D CSM：[energy, phase, amplitude] → (B, 3, 2, T)"""
    def __init__(self, n_perseg=2, hop_length=1):
        super().__init__()
        self.n_perseg = n_perseg
        self.hop_length = hop_length
        self.register_buffer('window', torch.ones(n_perseg))  # 矩形窗

    def forward(self, x):
        # x: (B, L), e.g., L=512
        stft = torch.stft(
            x,
            n_fft=self.n_perseg,
            hop_length=self.hop_length,
            win_length=self.n_perseg,
            window=self.window,
            return_complex=True,
            normalized=False,
            onesided=True
        )  # (B, F=2, T)

        energy = torch.abs(stft) ** 2      # (B, 2, T)
        phase = torch.angle(stft)          # (B, 2, T)
        amplitude = torch.abs(stft)        # (B, 2, T)

        csm_3d = torch.stack([energy, phase, amplitude], dim=1)  # (B, 3, 2, T)
        return csm_3d


class AnalogFaultResNet(pl.LightningModule):
    def __init__(self, num_classes, learning_rate=1e-3):
        super().__init__()
        self.save_hyperparameters()
        self.processor = SpectrumProcessor3D(n_perseg=2, hop_length=1)

        # ResNet-50（论文指定），输入3通道 → 无需改 conv1
        backbone = models.resnet50(pretrained=True)
        backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)
        self.backbone = backbone
        self.val_conf_matrix = torchmetrics.ConfusionMatrix(task="multiclass", num_classes=num_classes)

    def forward(self, x):
        # Step 1: (B, L) → (B, 3, 2, T)
        csm = self.processor(x)  # e.g., (B, 3, 2, 511)

        # Step 2: 转置频-时轴 → (B, 3, T, 2)
        csm = csm.permute(0, 1, 3, 2)  # (B, 3, T, 2)

        # Step 3: resize (T, 2) → (224, 224)
        # 使用 bicubic 插值更保真（尤其对频谱纹理）
        # 注意：TF.resize 输入为 (C, H, W) 或 (B, C, H, W)
        csm = TF.resize(
            csm,
            size=(224, 224),
            interpolation=InterpolationMode.BICUBIC,
            antialias=True  # PyTorch ≥ 1.11 支持，防混叠
        )  # (B, 3, 224, 224)

        return self.backbone(csm)
    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        acc = (logits.argmax(1) == y).float().mean()
        self.log("train_loss", loss, prog_bar=True)
        self.log("train_acc", acc, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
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
        return torch.optim.Adam(self.parameters(), lr=self.hparams.learning_rate)