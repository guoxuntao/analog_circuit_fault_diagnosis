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

# ==========================================
# Part 1: Squeeze-and-Excitation Block (1D)
# ==========================================
class SEBlock1D(nn.Module):
    """
    1D Channel Attention Mechanism (Squeeze-and-Excitation).
    Automatically assesses the importance of each feature channel.
    """
    def __init__(self, channel, reduction=16):
        super(SEBlock1D, self).__init__()
        # Squeeze operation: Global Average Pooling
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        # Excitation operation: Two fully connected layers with ReLU and Sigmoid
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        # Scale operation
        return x * y.expand_as(x)

# ==========================================
# Part 2: Convolution + BN + ReLU Block
# ==========================================
class CNLayer1D(nn.Module):
    """
    CN layer encompasses Conv layers, ReLU activation, and BN components.
    Kernel size is set to 3.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(CNLayer1D, self).__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

# ==========================================
# Part 3: Backbone SE-FCN Model
# ==========================================
class repmodel(nn.Module):
    """
    End-to-end Analog Circuit Incipient Fault Detection Model 
    based on SE-FCN structure.
    """
    def __init__(self, configs):
        super(repmodel, self).__init__()
        self.num_classes = configs.num_classes
        
        # Encoder (Following Figure 4 and Table 2 structure)
        self.cn1 = CNLayer1D(1, 96)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.se1 = SEBlock1D(96)  # Inserted after MPL1
        
        self.cn2 = CNLayer1D(96, 256)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.se2 = SEBlock1D(256) # Inserted after MPL2
        
        self.cn3 = CNLayer1D(256, 384)
        self.cn4 = CNLayer1D(384, 384)
        self.cn5 = CNLayer1D(384, 256)
        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.se3 = SEBlock1D(256) # Inserted after MPL3
        
        self.cn6 = CNLayer1D(256, 512)
        self.cn7 = CNLayer1D(512, 512)
        self.pool4 = nn.MaxPool1d(kernel_size=2, stride=2)
        
        self.cn8 = CNLayer1D(512, 512)
        self.pool5 = nn.MaxPool1d(kernel_size=2, stride=2)
        
        # Decoder / Upsampling Layers (Transposed Convolutions)
        # 2x Upsampling for MPL4, kernel_size=4
        self.up4 = nn.ConvTranspose1d(512, 256, kernel_size=4, stride=2, padding=1)
        # 4x Upsampling for MPL5, kernel_size=4 (achieved via stride=4)
        self.up5 = nn.ConvTranspose1d(512, 256, kernel_size=4, stride=4, padding=0)
        
        # Final fully convolutional classification head
        concat_channels = 256 + 256 + 256  # p3 + up4 + up5
        self.final_conv = nn.Conv1d(concat_channels, self.num_classes, kernel_size=3, padding=1)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x, x_mark=None, return_features=False):
        # x shape: (Batch, Sequence_Length, Channels) -> transpose to (Batch, Channels, Sequence_Length)
        if x.dim() == 3 and x.size(2) == 1:
            x = x.transpose(1, 2)

        # Feature Extraction
        x = self.se1(self.pool1(self.cn1(x)))
        x = self.se2(self.pool2(self.cn2(x)))
        
        x = self.cn5(self.cn4(self.cn3(x)))
        p3 = self.se3(self.pool3(x))
        
        x = self.pool4(self.cn7(self.cn6(p3)))
        p4 = x
        
        p5 = self.pool5(self.cn8(p4))
        
        # FCN Upsampling
        up4 = self.up4(p4)
        up5 = self.up5(p5)
        
        # Align lengths dynamically to handle arbitrary input dimensions
        target_len = p3.size(-1)
        if up4.size(-1) != target_len:
            up4 = F.interpolate(up4, size=target_len, mode='linear', align_corners=False)
        if up5.size(-1) != target_len:
            up5 = F.interpolate(up5, size=target_len, mode='linear', align_corners=False)
            
        # Concat feature maps from different receptive fields
        concat = torch.cat([p3, up4, up5], dim=1)
        
        # Reduce to num_classes
        logits_map = self.final_conv(concat)
        
        # Global Average Pooling Layer (APL)
        out = self.avg_pool(logits_map).squeeze(-1)
        
        if return_features:
            # Return flattened representations of the concatenated maps for t-SNE
            feats = self.avg_pool(concat).squeeze(-1)
            return out, feats
            
        return out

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