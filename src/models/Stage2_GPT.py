import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import torchmetrics
import matplotlib.pyplot as plt
import seaborn as sns

from src.models.Stage1_RQVAE import Stage1_RQVAE

class GPT2DecoderClassifier(nn.Module):
    def __init__(
        self, 
        num_tokens,      
        embed_dim,       
        n_head,          
        n_layer,         
        seq_len,         
        num_classes,     
        num_quantizers,  
        dropout=0.1
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.seq_len = seq_len
        self.num_quantizers = num_quantizers

        # 1. RQ-Embedding
        self.token_embs = nn.ModuleList([
            nn.Embedding(num_tokens, embed_dim) 
            for _ in range(num_quantizers)
        ])

        # 2. Positional Embedding
        # 【修改】使用正态分布初始化，标准差 0.02 (与 GPT-2 保持一致)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, embed_dim) * 0.02)
        self.drop = nn.Dropout(dropout)

        # 3. Transformer Decoder
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_head,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True # Pre-LN
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layer)

        # 4. Head
        self.ln_f = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def forward(self, indices):
        batch_size, seq_len, depth = indices.shape
        device = indices.device

        # 1. 聚合 RQ Embeddings
        x = 0
        for d in range(depth):
            x = x + self.token_embs[d](indices[:, :, d])
        
        # 2. 位置编码
        # 【安全检查】如果输入长度超过预设，抛出更详细的错误
        if seq_len > self.seq_len:
            raise ValueError(f"Input sequence length {seq_len} exceeds model's max seq_len {self.seq_len}. "
                             f"Please check Stage 1 downsampling rate or increase seq_len in GPT init.")
            
        x = x + self.pos_emb[:, :seq_len, :]
        x = self.drop(x)

        # 3. Causal Mask
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device) * float('-inf'), diagonal=1)

        # 4. Transformer
        x = self.transformer(x, mask=mask)
        
        # 5. Output
        x = self.ln_f(x)
        logits = self.head(x[:, -1, :]) # 取最后一个 Token

        return logits
    

class Stage2_GPT(pl.LightningModule):
    def __init__(self, stage1_checkpoint_path, num_classes, learning_rate=1e-4):
        super().__init__()
        self.save_hyperparameters()
        
        # 1. Load Stage 1
        print(f"Loading Stage 1 model from: {stage1_checkpoint_path}")
        self.stage1 = Stage1_RQVAE.load_from_checkpoint(stage1_checkpoint_path)
        self.stage1.eval()
        self.stage1.freeze()
        
        # 2. Config
        self.num_tokens = self.stage1.num_tokens       
        self.vq_embed_dim = self.stage1.vq_embed_dim   
        self.num_quantizers = self.stage1.num_quantizers 
        
        self.gpt_embed_dim = 256 
        max_seq_len = 512 

        # 3. Init GPT
        # 【修改点】：删除了 vq_dim 参数
        self.gpt = GPT2DecoderClassifier(
            num_tokens=self.num_tokens, 
            embed_dim=self.gpt_embed_dim,
            n_head=8, 
            n_layer=4, 
            seq_len=max_seq_len, 
            num_classes=num_classes,
            num_quantizers=self.num_quantizers
        )
        
        self.val_conf_matrix = torchmetrics.ConfusionMatrix(task="multiclass", num_classes=num_classes)

    def forward(self, x):
        with torch.no_grad():
            if x.dim() == 2: x = x.unsqueeze(1)
            z = self.stage1.encoder(x)
            _, _, indices = self.stage1.vq(z)
            
        logits = self.gpt(indices)
        return logits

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
        optimizer = torch.optim.AdamW(
            self.gpt.parameters(), 
            lr=self.hparams.learning_rate, 
            weight_decay=1e-4
        )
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