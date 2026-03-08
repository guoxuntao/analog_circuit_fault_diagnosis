from re import S
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import torchmetrics
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pywt
import os
from math import sqrt
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from sklearn.manifold import TSNE

# ==========================================
# Part 1: 基础组件 (保持不变)
# ==========================================

class DataEmbedding_inverted(nn.Module):
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding_inverted, self).__init__()
        self.value_embedding = nn.Linear(c_in, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark):
        x = x.permute(0, 2, 1)
        if x_mark is None:
            x = self.value_embedding(x)
        else:
            x = self.value_embedding(torch.cat([x, x_mark.permute(0, 2, 1)], 1)) 
        return self.dropout(x)

class WaveletEmbedding(nn.Module):
    def __init__(self, d_channel=16, swt=True, requires_grad=False, wv='db2', m=2,
                 kernel_size=None):
        super().__init__()

        self.swt = swt
        self.d_channel = d_channel
        self.m = m  # Number of decomposition levels of detailed coefficients
        
        if kernel_size is None:
            self.wavelet = pywt.Wavelet(wv)
            if self.swt:
                h0 = torch.tensor(self.wavelet.dec_lo[::-1], dtype=torch.float32)
                h1 = torch.tensor(self.wavelet.dec_hi[::-1], dtype=torch.float32)
            else:
                h0 = torch.tensor(self.wavelet.rec_lo[::-1], dtype=torch.float32)
                h1 = torch.tensor(self.wavelet.rec_hi[::-1], dtype=torch.float32)
            self.h0 = nn.Parameter(torch.tile(h0[None, None, :], [self.d_channel, 1, 1]), requires_grad=requires_grad)
            self.h1 = nn.Parameter(torch.tile(h1[None, None, :], [self.d_channel, 1, 1]), requires_grad=requires_grad)
            self.kernel_size = self.h0.shape[-1]
        else:
            self.kernel_size = kernel_size
            self.h0 = nn.Parameter(torch.Tensor(self.d_channel, 1, self.kernel_size), requires_grad=requires_grad)
            self.h1 = nn.Parameter(torch.Tensor(self.d_channel, 1, self.kernel_size), requires_grad=requires_grad)
            nn.init.xavier_uniform_(self.h0)
            nn.init.xavier_uniform_(self.h1)
        
            with torch.no_grad():
                self.h0.data = self.h0.data / torch.norm(self.h0.data, dim=-1, keepdim=True)
                self.h1.data = self.h1.data / torch.norm(self.h1.data, dim=-1, keepdim=True)


    def forward(self, x):
        if self.swt:
            coeffs = self.swt_decomposition(x, self.h0, self.h1, self.m, self.kernel_size)
        else:
            coeffs = self.swt_reconstruction(x, self.h0, self.h1, self.m, self.kernel_size)
        return coeffs

    def upsample_filter_torch(self, h, factor):
        """
        Upsample a 1D filter h by inserting (factor - 1) zeros between coefficients.
        h is a 3D tensor of shape [C_out, C_in, kernel_size].
        Returns a tensor of shape [C_out, C_in, (kernel_size-1)*factor + 1].
        """
        C_out, C_in, kernel_size = h.shape
        up_kernel_size = (kernel_size - 1) * factor + 1
        h_upsampled = torch.zeros(C_out, C_in, up_kernel_size, device=h.device, dtype=h.dtype)
        h_upsampled[..., ::factor] = h
        return h_upsampled

    def fft_convolve_1d(self, x, filt):
        """
        Compute circular convolution of x with filt using FFT.
        
        Parameters:
        x: Tensor of shape [B, C, L] (input signal)
        filt: Tensor of shape [C, 1, L_f] (filter)
                Assumes that each channel in x is convolved with its corresponding filter.
        
        The convolution is performed circularly (with periodic extension), and the output length is L.
        
        Returns:
        y: Tensor of shape [B, C, L]
        """
        B, C, L = x.shape
        L_f = filt.shape[-1]
        fft_length = L  # We use L as the FFT length for circular convolution.

        # Compute the FFT of the input signal x along the last dimension.
        X_fft = torch.fft.rfft(x, n=fft_length)  # Shape: [B, C, fft_length//2 + 1]

        # Compute the FFT of the filter. filt has shape [C, 1, L_f],
        # so after FFT it has shape [C, 1, fft_length//2 + 1].
        F_fft = torch.fft.rfft(filt, n=fft_length)  # Shape: [C, 1, fft_length//2 + 1]

        # Since we assume the filter is applied independently per channel,
        # squeeze the singleton dimension so that F_fft becomes [C, fft_length//2 + 1].
        F_fft = F_fft.squeeze(1)  # Shape: [C, fft_length//2 + 1]

        # Add a batch dimension for broadcasting (so it becomes [1, C, fft_length//2 + 1]).
        F_fft = F_fft.unsqueeze(0)

        # Now multiply in the frequency domain.
        # X_fft has shape [B, C, fft_length//2 + 1] and F_fft is broadcasted to [B, C, fft_length//2 + 1].
        Y_fft = X_fft * F_fft

        # Compute the inverse FFT to return to the time domain.
        y = torch.fft.irfft(Y_fft, n=fft_length)  # Shape: [B, C, fft_length]

        return y

    def swt_decomposition(self, x, h0, h1, depth, kernel_size):
        """
        Compute the SWT decomposition using FFT-based convolution.
        
        According to the professor's derivation, the detail coefficients can be computed as:
        d_n = (h_1 ↑ 2^(n-1)) * x
        where ↑ denotes upsampling.
        
        Parameters:
        x         : Input signal tensor of shape [batch, channels, length]
        h0        : Base low-pass filter as a tensor of shape [C, C, kernel_size]
        h1        : Base high-pass filter as a tensor of shape [C, C, kernel_size]
        depth     : Number of decomposition levels.
        kernel_size: Size of the base filters.
        
        Returns:
        A tensor containing the detail coefficients for each level (and final approximation)
        stacked along a new dimension. Levels are returned in reverse order.
        """
        coeffs = []
        dilation = 1
        # For each level, compute detail coefficients using FFT-based convolution.
        for n in range(1, depth + 1):
            factor = 2 ** (n - 1)
            # Upsample the high-pass filter: h1 ↑ 2^(n-1)
            h1_upsampled = self.upsample_filter_torch(h1, factor)
            detail_coeff = self.fft_convolve_1d(x, h1_upsampled)
            coeffs.append(detail_coeff)
        # For the final approximation, we can compute:
        factor = 2 ** (depth - 1)
        h0_upsampled = self.upsample_filter_torch(h0, factor)
        approx_coeff = self.fft_convolve_1d(x, h0_upsampled)
        coeffs.append(approx_coeff)
        
        # Optionally, reverse the list so that the coarsest scale (approximation) comes first.
        return torch.stack(coeffs[::-1], dim=-2)

    def swt_reconstruction(self, coeffs, g0, g1, m, kernel_size):
        dilation = 2 ** (m - 1)
        approx_coeff = coeffs[:,:,0,:]
        detail_coeffs = coeffs[:,:,1:,:]
        
        for i in range(m):
            detail_coeff = detail_coeffs[:,:,i,:]
            y = self.fft_convolve_1d(approx_coeff, g0) + self.fft_convolve_1d(detail_coeff, g1)
            approx_coeff = y / 2
            dilation //= 2
            
        return approx_coeff

class GeomAttention(nn.Module):
    def __init__(self, mask_flag=False, factor=5, scale=None, attention_dropout=0.1, 
                 output_attention=False,
                 alpha=1.,):
        super(GeomAttention, self).__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)
        
        self.alpha = alpha 

    def forward(self, queries, keys, values, attn_mask=None):
        B, L, H, E = queries.shape
        _, S, _, _ = values.shape
        scale = self.scale or 1. / sqrt(E)

        dot_product = torch.einsum("blhe,bshe->bhls", queries, keys)

        queries_norm2 = torch.sum(queries**2, dim=-1)
        keys_norm2 = torch.sum(keys**2, dim=-1)
        queries_norm2 = queries_norm2.permute(0, 2, 1).unsqueeze(-1)  # (B, H, L, 1)
        keys_norm2 = keys_norm2.permute(0, 2, 1).unsqueeze(-2)        # (B, H, 1, S)
        wedge_norm2 = queries_norm2 * keys_norm2 - dot_product ** 2  # (B, H, L, S)
        wedge_norm2 = F.relu(wedge_norm2)
        wedge_norm = torch.sqrt(wedge_norm2 + 1e-8)

        scores = (1 - self.alpha) * dot_product + self.alpha * wedge_norm
        scores = scores * scale

        if self.mask_flag:
            if attn_mask is None:
                attn_mask = torch.tril(torch.ones(L, S)).to(scores.device)
            scores.masked_fill_(attn_mask.unsqueeze(1).unsqueeze(2) == 0, float('-inf'))

        A = self.dropout(torch.softmax(scores, dim=-1)) 

        V = torch.einsum("bhls,bshd->blhd", A, values)

        if self.output_attention:
            return (V.contiguous(), scores.abs().mean())
        else:
            return (V.contiguous(), scores.abs().mean())

class GeomAttentionLayer(nn.Module):
    def __init__(self, attention, d_model,
                 requires_grad=True, wv='db2', m=2, kernel_size=None,
                 d_channel=None, geomattn_dropout=0.5, 
                 use_wavelet=True):  # ✨ 新增开关
        super(GeomAttentionLayer, self).__init__()

        self.d_channel = d_channel
        self.inner_attention = attention
        self.use_wavelet = use_wavelet

        # 只有在启用小波时才实例化 SWT
        if self.use_wavelet:
            self.swt = WaveletEmbedding(d_channel=self.d_channel, swt=True, requires_grad=requires_grad, wv=wv, m=m, kernel_size=kernel_size)
            
        self.query_projection = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Dropout(geomattn_dropout)
        )
        self.key_projection = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Dropout(geomattn_dropout)
        )
        self.value_projection = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Dropout(geomattn_dropout)
        )
        
        # 只有在启用小波时才在 out_projection 中加入小波重构
        if self.use_wavelet:
            self.out_projection = nn.Sequential(
                nn.Linear(d_model, d_model),
                WaveletEmbedding(d_channel=self.d_channel, swt=False, requires_grad=requires_grad, wv=wv, m=m, kernel_size=kernel_size),
            )
        else:
            self.out_projection = nn.Sequential(
                nn.Linear(d_model, d_model),
                # ❌ 消融时去掉了小波重构层
            )
        
    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None):
        if self.use_wavelet:
            # ✅ 完整模型逻辑：通过小波域
            queries = self.swt(queries)
            keys = self.swt(keys)
            values = self.swt(values)

            queries = self.query_projection(queries).permute(0,3,2,1)
            keys = self.key_projection(keys).permute(0,3,2,1)
            values = self.value_projection(values).permute(0,3,2,1)
        else:
            # ❌ 消融逻辑：直接在原域投影，并人为构建 H=1 的维度以适配 GeomAttention
            # 原始维度 [B, Vars, D_model]
            queries = self.query_projection(queries)
            keys = self.key_projection(keys)
            values = self.value_projection(values)
            
            # 维度转换: [B, Vars, D_model] -> [B, D_model, 1, Vars]
            queries = queries.permute(0, 2, 1).unsqueeze(2) 
            keys = keys.permute(0, 2, 1).unsqueeze(2)
            values = values.permute(0, 2, 1).unsqueeze(2)

        out, attn = self.inner_attention(
            queries,
            keys,
            values,
        )

        if self.use_wavelet:
            out = self.out_projection(out.permute(0,3,2,1))
        else:
            # 还原消融逻辑的维度: [B, D_model, 1, Vars] -> [B, Vars, D_model]
            out = out.squeeze(2).permute(0, 2, 1)
            out = self.out_projection(out)

        return out, attn
# ==========================================
# Part 2: Encoder
# ==========================================

class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, dropout=0.1, activation="relu", dec_in=866):
        super(EncoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        new_x, attn = self.attention(
            x, x, x,
            attn_mask=attn_mask,
            tau=tau, delta=delta
        )
        x = x + self.dropout(new_x)
        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y), attn

class Encoder(nn.Module):
    def __init__(self, attn_layers, conv_layers=None, norm_layer=None):
        super(Encoder, self).__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.conv_layers = nn.ModuleList(conv_layers) if conv_layers is not None else None
        self.norm = norm_layer

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        # x [B, L, D]
        attns = []
        if self.conv_layers is not None:
            for i, (attn_layer, conv_layer) in enumerate(zip(self.attn_layers, self.conv_layers)):
                delta = delta if i == 0 else None
                x, attn = attn_layer(x, attn_mask=attn_mask, tau=tau, delta=delta)
                x = conv_layer(x)
                attns.append(attn)
            x, attn = self.attn_layers[-1](x, tau=tau, delta=None)
            attns.append(attn)
        else:
            for attn_layer in self.attn_layers:
                x, attn = attn_layer(x, attn_mask=attn_mask, tau=tau, delta=delta)
                attns.append(attn)

        if self.norm is not None:
            x = self.norm(x)

        return x, attns


# ==========================================
# Part 3: 主模型
# ==========================================

class TransformerDiagnosisModel(nn.Module):
    def __init__(self, configs):
        super(TransformerDiagnosisModel, self).__init__()
        self.use_norm = configs.use_norm
        
        # ✨ 读取 config 中的小波开关，如果没有设置，默认为 True 保证向后兼容
        use_wavelet = getattr(configs, 'use_wavelet', True) 
        
        self.enc_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model, configs.embed, configs.freq, configs.dropout)
        
        self.encoder = Encoder(
            [EncoderLayer(
                GeomAttentionLayer(
                    GeomAttention(False, configs.factor, attention_dropout=configs.dropout, output_attention=configs.output_attention, alpha=configs.alpha),
                    configs.d_model, 
                    requires_grad=configs.requires_grad, wv=configs.wv, m=configs.m, d_channel=configs.dec_in, 
                    kernel_size=configs.kernel_size, geomattn_dropout=configs.geomattn_dropout,
                    use_wavelet=use_wavelet # ✨ 传入开关
                ), configs.d_model, configs.d_ff, dropout=configs.dropout, activation=configs.activation
            ) for l in range(configs.e_layers)],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )
        self.classifier = nn.Sequential(nn.Dropout(configs.dropout), nn.Linear(configs.d_model * 2, configs.num_classes))

    def forward(self, x_enc, x_mark_enc=None, return_features=False):
        # 1. 归一化处理
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = (x_enc - means) / torch.sqrt(torch.var(x_enc, dim=1, keepdim=True) + 1e-5)
        
        # 2. Embedding 与 Encoder 提取特征
        # enc_out 形状: [B, Nodes, D_model] (由于是 inverted 结构，dim=1 是节点维度)
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, _ = self.encoder(enc_out)
        
        # 3. 双路径池化融合
        # 对节点维度(dim=1)进行池化，提取全局特征
        avg_feat = torch.mean(enc_out, dim=1)           # [B, D_model]
        max_feat, _ = torch.max(enc_out, dim=1)         # [B, D_model]
        
        # 将两种特征拼接，此时特征维度变为 2 * d_model
        combined_feat = torch.cat([avg_feat, max_feat], dim=1) 
        logits = self.classifier(combined_feat)
        if return_features:
            return logits, combined_feat
        return logits

# ==========================================
# Part 4: 系统集成 (增加 Test 支持)
# ==========================================
class AnalogFaultTransformer(pl.LightningModule):
    def __init__(self, configs):
        super().__init__()
        self.save_hyperparameters()
        self.configs = configs
        self.backbone = TransformerDiagnosisModel(configs)
        self.criterion = nn.CrossEntropyLoss()
        
        # 1. 各种评价指标 (Macro)
        metrics = torchmetrics.MetricCollection([
            torchmetrics.Accuracy(task="multiclass", num_classes=configs.num_classes),
            torchmetrics.Precision(task="multiclass", num_classes=configs.num_classes, average='macro'),
            torchmetrics.Recall(task="multiclass", num_classes=configs.num_classes, average='macro'),
            torchmetrics.F1Score(task="multiclass", num_classes=configs.num_classes, average='macro')
        ])
        self.train_metrics = metrics.clone(prefix='train_')
        self.val_metrics = metrics.clone(prefix='val_')
        self.test_metrics = metrics.clone(prefix='test_')

        # 2. 混淆矩阵 (保留你原始定义的变量名)
        self.val_conf_matrix = torchmetrics.ConfusionMatrix(task="multiclass", num_classes=configs.num_classes)
        self.test_conf_matrix = torchmetrics.ConfusionMatrix(task="multiclass", num_classes=configs.num_classes)

        # 3. 用于 t-SNE 的特征存储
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
        # 更新指标
        self.train_metrics.update(logits, y)
        # 将日志横坐标设为 Epoch
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def on_train_epoch_end(self):
        # Epoch 结束时记录所有指标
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
        
        # 提取特征用于 t-SNE
        logits, feats = self.forward(x, x_mark, return_features=True)
        loss = self.criterion(logits, y)
        preds = torch.argmax(logits, dim=1)
        
        self.test_metrics.update(logits, y)
        self.test_conf_matrix.update(preds, y)
        
        # 缓存数据
        self.test_features.append(feats.cpu())
        self.test_labels.append(y.cpu())
        
        self.log("test_loss", loss, on_step=False, on_epoch=True, prog_bar=True)

    def on_test_epoch_end(self):
        self.log_dict(self.test_metrics.compute())
        # 1. 原始逻辑绘制混淆矩阵
        self._plot_and_log_cm(self.test_conf_matrix, "Test")
        # 2. 绘制 t-SNE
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
        """保持你原始的混淆矩阵绘图逻辑"""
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
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.configs.learning_rate)
        # 使用基于epoch的调度器，适合大batch size场景
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.trainer.max_epochs, eta_min=self.configs.learning_rate * 0.01
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}
    # def configure_optimizers(self):
    #     optimizer = torch.optim.AdamW(self.parameters(), lr=self.configs.learning_rate)
    #     # 优化器内部保持 step 更新以获得最佳性能
    #     scheduler = torch.optim.lr_scheduler.OneCycleLR(
    #         optimizer, max_lr=self.configs.learning_rate, 
    #         total_steps=self.trainer.estimated_stepping_batches, pct_start=0.3
    #     )
    #     return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}