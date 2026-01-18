import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import torchmetrics
import matplotlib.pyplot as plt
import seaborn as sns
from pytorch_lightning.loggers import TensorBoardLogger

class AnalogFault1DCNN(pl.LightningModule):
    def __init__(self, num_classes, input_length=2000, learning_rate=1e-3):
        """
        根据论文 Figure 2 和 Section II-B 构建的 1D-CNN [cite: 93, 136]
        input_length: 输入信号长度（电路1为400, 电路2为600）[cite: 136, 156]
        """
        super().__init__()
        self.save_hyperparameters()
        
        # 论文中的 Conv Block 包含：Conv1D -> Dropout -> MaxPool -> BN [cite: 93, 434]
        
        # Conv Block 1: 24个卷积核, 核大小5, 步长3 (以电路1为例) 
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=24, kernel_size=5, stride=3)
        self.dropout1 = nn.Dropout(p=0.4)
        self.pool1 = nn.MaxPool1d(kernel_size=2)
        self.bn1 = nn.BatchNorm1d(24)
        
        # Conv Block 2: 16个卷积核, 核大小3, 步长2 
        self.conv2 = nn.Conv1d(in_channels=24, out_channels=16, kernel_size=3, stride=2)
        self.dropout2 = nn.Dropout(p=0.2)
        self.pool2 = nn.MaxPool1d(kernel_size=2)
        self.bn2 = nn.BatchNorm1d(16)
        
        # 自动计算 Flatten 后的维度
        self.flatten_dim = self._get_flatten_dim(input_length)
        
        # 全连接层 (FC1): 电路1为 22x1 [cite: 93, 136]
        self.fc1 = nn.Linear(self.flatten_dim, 22) 
        self.output = nn.Linear(22, num_classes) # Softmax 之前的线性层
        
        # 指标计算
        self.train_acc = torchmetrics.Accuracy(task="multiclass", num_classes=num_classes)
        self.val_acc = torchmetrics.Accuracy(task="multiclass", num_classes=num_classes)
        self.val_conf_matrix = torchmetrics.ConfusionMatrix(task="multiclass", num_classes=num_classes)

    def _get_flatten_dim(self, length):
        """辅助函数：计算卷积层后的特征长度"""
        with torch.no_grad():
            x = torch.zeros(1, 1, length)
            x = self.pool1(self.conv1(x))
            x = self.pool2(self.conv2(x))
            return x.numel()

    def forward(self, x):
        # x shape: (Batch, Length) -> (Batch, 1, Length)
        if x.dim() == 2:
            x = x.unsqueeze(1)
            
        # Block 1
        x = F.relu(self.bn1(self.pool1(self.dropout1(self.conv1(x)))))
        # Block 2
        x = F.relu(self.bn2(self.pool2(self.dropout2(self.conv2(x)))))
        
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.output(x)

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
        # 绘制混淆矩阵（逻辑保持与你的参考代码一致）
        cm = self.val_conf_matrix.compute().cpu().numpy()
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_title(f'Confusion Matrix Epoch {self.current_epoch}')
        
        if self.logger and hasattr(self.logger, 'experiment'):
            if isinstance(self.logger, TensorBoardLogger):
                self.logger.experiment.add_figure("Confusion Matrix", fig, self.current_epoch)
        
        plt.close(fig)
        self.val_conf_matrix.reset() 

    def configure_optimizers(self):
        # 论文提到使用 BP 算法优化，Adam 是现代实现的常用选择 [cite: 65, 87]
        return torch.optim.Adam(self.parameters(), lr=self.hparams.learning_rate)