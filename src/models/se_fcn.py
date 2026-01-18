import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import torchmetrics
import matplotlib.pyplot as plt
import seaborn as sns
from pytorch_lightning.loggers import TensorBoardLogger

class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation Block based on Figure 3 (Page 5).
    """
    def __init__(self, in_channels, reduction=16):
        super(SEBlock, self).__init__()
        # Squeeze: Global Average Pooling (implemented via adaptive pool for 1D)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        
        # Excitation: Two Fully Connected layers (Eq 7)
        # Note: Using Conv1d with kernel_size=1 is equivalent to FC on channels for 1D data
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _ = x.size()
        # Squeeze
        y = self.avg_pool(x).view(b, c)
        # Excitation
        y = self.fc(y).view(b, c, 1)
        # Scale (Eq 8)
        return x * y

class ConvBlock(nn.Module):
    """
    Standard Convolution Block: Conv -> BN -> ReLU -> MaxPool
    Based on Section III-A (Page 3) and Figure 4.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, pool_size=2):
        super().__init__()
        # Padding is set to maintain size before pooling usually, or valid. 
        # Paper implies 'same' convolution concept or handling size dynamically.
        # We use padding=1 for kernel=3 to keep dimension consistent before pooling.
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size//2)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool1d(kernel_size=pool_size, stride=pool_size)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.pool(x)
        return x

class SE_FCN(pl.LightningModule):
    def __init__(self, num_classes=13, learning_rate=1e-3):
        """
        SE-FCN Model for Analog Fault Diagnosis.
        Args:
            num_classes: Number of fault types (13 for Case 1, 21 for Case 2).
        """
        super().__init__()
        self.save_hyperparameters()
        
        # --- Encoder (Feature Extraction) ---
        # Channels set based on Table 2 (Page 8)
        
        # Layer 1
        self.block1 = ConvBlock(1, 96)
        self.se1 = SEBlock(96) # Inserted after MPL1 (Page 9)
        
        # Layer 2
        self.block2 = ConvBlock(96, 256)
        self.se2 = SEBlock(256) # Inserted after MPL2
        
        # Layer 3 (Target for fusion)
        # Table 2 shows multiple convs, simplified here to match Figure 4 block structure
        self.block3 = ConvBlock(256, 384) 
        self.se3 = SEBlock(384) # Inserted after MPL3
        
        # Layer 4
        self.block4 = ConvBlock(384, 256)
        
        # Layer 5
        self.block5 = ConvBlock(256, 512)
        
        # --- Decoder (Upsampling & Fusion) ---
        # "2x and 4x upsampling on the fourth and fifth MPLs" (Page 6)
        
        # Upsample Layer 4 (2x) to match Layer 3
        self.up4 = nn.ConvTranspose1d(256, 256, kernel_size=4, stride=2, padding=1)
        
        # Upsample Layer 5 (4x) to match Layer 3
        self.up5 = nn.ConvTranspose1d(512, 512, kernel_size=8, stride=4, padding=2)
        
        # Fusion: Concat along channel dimension
        # Channels = 384 (Layer3) + 256 (Up4) + 512 (Up5) = 1152
        self.fusion_conv = nn.Sequential(
            nn.Conv1d(1152, 128, kernel_size=1), # Reduce dimensions
            nn.BatchNorm1d(128),
            nn.ReLU()
        )
        
        # --- Classification ---
        # "Conv layer to match the number of classes" -> APL (Page 6)
        self.final_conv = nn.Conv1d(128, num_classes, kernel_size=1)
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1) # APL
        
        # Metrics
        self.train_acc = torchmetrics.Accuracy(task="multiclass", num_classes=num_classes)
        self.val_acc = torchmetrics.Accuracy(task="multiclass", num_classes=num_classes)
        self.val_conf_matrix = torchmetrics.ConfusionMatrix(task="multiclass", num_classes=num_classes)

    def forward(self, x):
        # Input shape: (Batch, Length) or (Batch, 1, Length)
        if x.dim() == 2:
            x = x.unsqueeze(1)
            
        # Encoder Path
        x1 = self.se1(self.block1(x))
        x2 = self.se2(self.block2(x1))
        x3 = self.se3(self.block3(x2)) # Feature Map A (High Res)
        x4 = self.block4(x3)           # Feature Map B
        x5 = self.block5(x4)           # Feature Map C
        
        # Upsampling Path
        # Note: Transposed Conv might output slightly different sizes depending on padding
        # We interpolate to strictly match x3's size for concatenation
        
        up_x4 = self.up4(x4)
        up_x5 = self.up5(x5)
        
        # Ensure sizes match x3 for concatenation (handle odd input lengths)
        target_size = x3.size(2)
        if up_x4.size(2) != target_size:
            up_x4 = F.interpolate(up_x4, size=target_size, mode='linear', align_corners=False)
        if up_x5.size(2) != target_size:
            up_x5 = F.interpolate(up_x5, size=target_size, mode='linear', align_corners=False)
            
        # Concatenation (Page 6, Figure 4 "Concat")
        concat = torch.cat([x3, up_x4, up_x5], dim=1)
        
        # Fusion and Classification
        fused = self.fusion_conv(concat)
        
        # Pixel-wise prediction (reduced to class channels)
        out = self.final_conv(fused)
        
        # Global Average Pooling (APL) as per Page 6
        # "APL layer takes the average probability prediction for each point"
        out = self.global_avg_pool(out) 
        out = out.view(out.size(0), -1) # Flatten: (B, Num_Classes)
        
        return out

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        
        self.train_acc(logits, y)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train_acc", self.train_acc, on_step=False, on_epoch=True, prog_bar=True)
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
        cm = self.val_conf_matrix.compute().cpu().numpy()
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_title(f'Confusion Matrix Epoch {self.current_epoch}')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        
        if self.logger and isinstance(self.logger, TensorBoardLogger):
            self.logger.experiment.add_figure("Confusion Matrix", fig, self.current_epoch)
        
        plt.close(fig)
        self.val_conf_matrix.reset()

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.learning_rate)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=self.hparams.learning_rate, 
            total_steps=self.trainer.estimated_stepping_batches, pct_start=0.3
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}