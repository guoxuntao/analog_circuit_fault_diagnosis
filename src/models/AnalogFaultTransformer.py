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
                 d_channel=None, geomattn_dropout=0.5,): #sym5
        super(GeomAttentionLayer, self).__init__()

        self.d_channel = d_channel
        self.inner_attention = attention
        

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
        self.out_projection = nn.Sequential(
            nn.Linear(d_model, d_model),
            WaveletEmbedding(d_channel=self.d_channel, swt=False, requires_grad=requires_grad, wv=wv, m=m, kernel_size=kernel_size),
        )
        
    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None):
        queries = self.swt(queries)
        keys = self.swt(keys)
        values = self.swt(values)

        queries = self.query_projection(queries).permute(0,3,2,1)
        keys = self.key_projection(keys).permute(0,3,2,1)
        values = self.value_projection(values).permute(0,3,2,1)

        out, attn = self.inner_attention(
            queries,
            keys,
            values,
        )

        out = self.out_projection(out.permute(0,3,2,1))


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

class TokenMLPDecoder(nn.Module):
    def __init__(self, d_model, out_dim, hidden_ratio=0.5):
        super().__init__()
        hidden_dim = int(d_model * hidden_ratio)
        self.decoder = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, enc_out):
        # enc_out: [B, Nodes, D]
        return self.decoder(enc_out)

class WaveletInverseDecoder(nn.Module):
    def __init__(self, d_model, out_dim, m=2, d_channel=16, wv='db2', kernel_size=None):
        super().__init__()
        self.m = m
        self.out_dim = out_dim
        self.d_channel = d_channel
        
        # 这里的投影层负责将特征 [B, C, D] 映射为小波系数堆叠的形状 [B, C, m+1, T]
        # m 层分解会产生 1 个近似分量 + m 个细节分量，总共 m+1 层
        self.coeff_projection = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, (m + 1) * out_dim)
        )
        
        # 复用你定义的 WaveletEmbedding 中的重构逻辑 (swt=False)
        self.wavelet_reconstruct = WaveletEmbedding(
            d_channel=d_channel, 
            swt=False, 
            requires_grad=False, # 预训练通常固定小波基
            wv=wv, 
            m=m, 
            kernel_size=kernel_size
        )

    def forward(self, enc_out):
        # enc_out shape: [B, C, D] (C 是节点/通道维度)
        B, C, D = enc_out.shape
        
        # 1. 映射到小波空间
        # [B, C, D] -> [B, C, (m+1)*T]
        coeffs_flat = self.coeff_projection(enc_out)
        
        # 2. Reshape 为小波重构需要的形状: [B, C, m+1, T]
        # 注意：这里的顺序需要对应你 swt_reconstruction 中 [:,:,0,:] 是 approx 的约定
        coeffs = coeffs_flat.view(B, C, self.m + 1, self.out_dim)
        
        # 3. 调用小波逆变换进行信号合成
        # 此时输出为时域信号: [B, C, T]
        recon_signal = self.wavelet_reconstruct(coeffs)
        
        return recon_signal

class Conv1DDecoder(nn.Module):
    def __init__(self, d_model, out_dim, kernel_size=3):
        super().__init__()
        padding = kernel_size // 2
        self.decoder = nn.Sequential(
            nn.Conv1d(d_model, d_model // 2, kernel_size, padding=padding),
            nn.ReLU(),
            nn.Conv1d(d_model // 2, out_dim, kernel_size, padding=padding)
        )

    def forward(self, enc_out):
        # enc_out: [B, Nodes, D]
        x = enc_out.transpose(1, 2)   # [B, D, Nodes]
        x = self.decoder(x)
        return x.transpose(1, 2)      # [B, Nodes, out_dim]

class SimpleLinearDecoder(nn.Module):
    def __init__(self, d_model, out_dim):
        super().__init__()
        self.proj = nn.Linear(d_model, out_dim)

    def forward(self, enc_out):
        return self.proj(enc_out)

def freq_recon_loss(pred, target):
    pred_fft = torch.fft.rfft(pred, dim=1)
    tgt_fft  = torch.fft.rfft(target, dim=1)
    return F.mse_loss(torch.abs(pred_fft), torch.abs(tgt_fft))

class BottleneckDecoder(nn.Module):
    def __init__(self, d_model, out_dim, bottleneck_dim=32):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Linear(d_model, bottleneck_dim),
            nn.ReLU(),
            nn.Linear(bottleneck_dim, out_dim)
        )

    def forward(self, enc_out):
        return self.decoder(enc_out)

# ==========================================
# Part 3: 主模型
# ==========================================

class CosineClassifier(nn.Module):
    def __init__(self, in_features, num_classes, scale=16.0):
        super(CosineClassifier, self).__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.scale = scale # 温度系数，控制softmax的锐度
        
        # 权重不再是简单的线性变换矩阵，而是代表每个类的“原型”向量
        self.weight = nn.Parameter(torch.Tensor(num_classes, in_features), requires_grad=True)
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x):
        # 1. 对输入特征归一化
        x_norm = F.normalize(x, p=2, dim=1)
        # 2. 对类原型权重归一化
        w_norm = F.normalize(self.weight, p=2, dim=1)
        
        # 3. 计算余弦相似度: (Batch, In) @ (In, Classes) -> (Batch, Classes)
        cosine = F.linear(x_norm, w_norm)
        
        # 4. 缩放
        return self.scale * cosine

class SupConLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        # features: [Batch, Dim] (归一化后的特征)
        # labels: [Batch]
        
        device = features.device
        batch_size = features.shape[0]
        
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device) # 同类为1，不同类为0
        
        # 计算相似度矩阵
        anchor_dot_contrast = torch.div(
            torch.matmul(features, features.T),
            self.temperature
        )
        
        # 数值稳定性处理
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()
        
        # Mask-out self-contrast cases
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask
        
        # 计算 log_prob
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)
        
        # 计算 mean of log-likelihood over positive
        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-6)
        
        loss = - mean_log_prob_pos
        loss = loss.mean()
        return loss
    
class SupConLossLearnTem(nn.Module):
    def __init__(self, init_temperature=0.07):
        super(SupConLossLearnTem, self).__init__()
        # 使用 log(1/tau) 的形式可以让训练更稳定，初始值 log(1/0.07) 约为 2.65
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / init_temperature))

    def forward(self, features, labels):
        device = features.device
        batch_size = features.shape[0]
        
        # 限制 logit_scale 的范围，防止梯度爆炸 (对应温度系数 0.01 到 1.0 之间)
        self.logit_scale.data.clamp_(0, 4.6052) 
        
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)
        
        # 计算相似度并乘以可学习的缩放因子 (exp(logit_scale) = 1/tau)
        # logits = (features @ features.T) / tau
        anchor_dot_contrast = torch.matmul(features, features.T) * torch.exp(self.logit_scale)
        
        # 数值稳定性
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()
        
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask
        
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)
        
        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-6)
        
        return -mean_log_prob_pos.mean()
class TransformerDiagnosisModel(nn.Module):
    def __init__(self, configs):
        super(TransformerDiagnosisModel, self).__init__()
        self.use_norm = configs.use_norm
        self.enc_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model, configs.embed, configs.freq, configs.dropout)
        self.encoder = Encoder(
            [EncoderLayer(
                GeomAttentionLayer(
                    GeomAttention(False, configs.factor, attention_dropout=configs.dropout, output_attention=configs.output_attention, alpha=configs.alpha),
                    configs.d_model, requires_grad=configs.requires_grad, wv=configs.wv, m=configs.m, d_channel=configs.dec_in, 
                    kernel_size=configs.kernel_size, geomattn_dropout=configs.geomattn_dropout
                ), configs.d_model, configs.d_ff, dropout=configs.dropout, activation=configs.activation
            ) for l in range(configs.e_layers)],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )
        # self.classifier = nn.Sequential(nn.Dropout(configs.dropout), nn.Linear(configs.d_model, configs.num_classes))
        self.classifier = nn.Sequential(nn.Dropout(configs.dropout), nn.Linear(configs.d_model * 2, configs.num_classes))
        # self.classifier = nn.Sequential(
        #     nn.Dropout(configs.dropout), 
        #     CosineClassifier(configs.d_model * 2, configs.num_classes, scale=16.0)
        # )
        self.pretrain = False   # 默认是下游任务
        # self.decoder = TokenMLPDecoder(
        #     d_model=configs.d_model,
        #     out_dim=configs.seq_len
        # )
        self.decoder = WaveletInverseDecoder(
            d_model=configs.d_model,
            out_dim=configs.seq_len,
            m=configs.m,
            d_channel=configs.dec_in, # 对应你的节点数
            wv=configs.wv,
            kernel_size=configs.kernel_size
        )

    def forward(self, x_enc, x_mark_enc=None, return_features=False):
        # 1. 归一化处理
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = (x_enc - means) / torch.sqrt(torch.var(x_enc, dim=1, keepdim=True) + 1e-5)
        
        # 2. Embedding 与 Encoder 提取特征
        # enc_out 形状: [B, Nodes, D_model] (由于是 inverted 结构，dim=1 是节点维度)
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, _ = self.encoder(enc_out)
        
        if self.pretrain:
            # enc_out: [B, C, D]
            recon = self.decoder(enc_out)   # [B, C, T]
            return recon
        else:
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
        self.supcon_loss = SupConLossLearnTem(init_temperature=0.1)
        self.lambda_supcon = 0.1 # 权重系数，可以调节
    def _refine_pseudo_labels_knn(self, features_t, logits_t, k=5):
        """
        步骤 A: 基于 K-NN 的局部一致性伪标签修正
        利用 CosineClassifier 的输出生成初始标签，并在特征空间中通过 K-NN 进行投票修正，
        避免单一目标域样本由于故障程度偏移导致误判。
        """
        # 1. 获取初始全局伪标签
        init_labels = torch.argmax(logits_t, dim=1)
        
        # 如果 batch size 小于 k，则直接返回初始标签，避免报错
        batch_size = features_t.size(0)
        if batch_size <= k:
            return init_labels

        # 2. 计算目标域特征的余弦相似度矩阵 [B, B]
        # 对特征进行 L2 归一化以计算余弦相似度
        feats_norm = F.normalize(features_t, p=2, dim=1)
        sim_matrix = torch.matmul(feats_norm, feats_norm.T)
        
        # 3. 寻找 K 个最近邻 (取 top k+1 因为包含了自身)
        # topk_idx shape: [B, k]
        _, topk_idx = sim_matrix.topk(k + 1, dim=1)
        topk_idx = topk_idx[:, 1:] # 排除自身
        
        # 4. K-NN 局部投票修正
        refined_labels = torch.empty_like(init_labels)
        for i in range(batch_size):
            neighbor_labels = init_labels[topk_idx[i]]
            # 统计邻居中出现最多的标签 (mode)
            majority_label = torch.mode(neighbor_labels).values
            # 如果自身预测与多数邻居不一致，则利用邻居共识进行修正
            refined_labels[i] = majority_label
            
        return refined_labels.detach()

    def _compute_coral_loss(self, features_s, features_t):
        """
        步骤 C: CORAL 协方差对齐损失
        物理直觉：故障程度不同（如轻度vs重度），其小波能量和信号方差会发生显著变化。
        CORAL 通过对齐源域和目标域特征的二阶统计量（协方差），直接消除能量偏移。
        """
        d = features_s.size(1) # 特征维度
        batch_s = features_s.size(0)
        batch_t = features_t.size(0)

        # 1. 中心化特征 (减去均值)
        mean_s = features_s.mean(dim=0, keepdim=True)
        mean_t = features_t.mean(dim=0, keepdim=True)
        c_s = features_s - mean_s
        c_t = features_t - mean_t

        # 2. 计算样本协方差矩阵 [d, d]
        cov_s = (c_s.T @ c_s) / (batch_s - 1 + 1e-5)
        cov_t = (c_t.T @ c_t) / (batch_t - 1 + 1e-5)

        # 3. 计算 Frobenius 范数的平方并归一化
        loss = torch.norm(cov_s - cov_t, p='fro') ** 2 / (4 * d * d)
        return loss
    def forward(self, x, x_mark=None, return_features=False):
        return self.backbone(x, x_mark, return_features=return_features)

    def _shared_eval_step(self, batch, batch_idx):
        x, y = batch[0], batch[-1]
        x_mark = batch[1] if len(batch) == 3 else None
        logits = self(x, x_mark)
        loss = self.criterion(logits, y)
        preds = torch.argmax(logits, dim=1)
        return loss, logits, preds, y

    # def training_step(self, batch, batch_idx):
    #     loss, logits, _, y = self._shared_eval_step(batch, batch_idx)
    #     # 更新指标
    #     self.train_metrics.update(logits, y)
    #     # 将日志横坐标设为 Epoch
    #     self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
    #     return loss
    def training_step(self, batch, batch_idx):
        x, y = batch[0], batch[-1]
        x_mark = batch[1] if len(batch) == 3 else None
        
        # 获取 Logits 和 特征 (normalized inside classifier or explicitly here)
        logits, features = self.backbone(x, x_mark, return_features=True)

        self.train_metrics.update(logits, y)
        
        # 1. Cross Entropy Loss
        loss_ce = self.criterion(logits, y)
        
        # 2. Contrastive Loss (特征需要归一化)
        features_norm = F.normalize(features, p=2, dim=1)
        loss_supcon = self.supcon_loss(features_norm, y)
        
        # 3. 总损失
        loss = loss_ce + self.lambda_supcon * loss_supcon
        
        self.log("train_ce_loss", loss_ce)
        self.log("train_supcon_loss", loss_supcon)
        self.log("train_loss", loss, prog_bar=True)
        current_temp = 1.0 / torch.exp(self.supcon_loss.logit_scale)
        self.log("meta/temp_coefficient", current_temp, on_step=True, on_epoch=False)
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

    # def configure_optimizers(self):
    #     optimizer = torch.optim.AdamW(self.parameters(), lr=self.configs.learning_rate)
    #     # 优化器内部保持 step 更新以获得最佳性能
    #     scheduler = torch.optim.lr_scheduler.OneCycleLR(
    #         optimizer, max_lr=self.configs.learning_rate, 
    #         total_steps=self.trainer.estimated_stepping_batches, pct_start=0.3
    #     )
    #     return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
    # def configure_optimizers(self):
    #     # 1. 筛选出温度系数参数
    #     temp_params = [self.supcon_loss.logit_scale]
    #     # 2. 筛选出其他所有参数
    #     # 通过 set 集合减法获取 backbone 和 classifier 的参数
    #     temp_params_ids = set(map(id, temp_params))
    #     base_params = [p for p in self.parameters() if id(p) not in temp_params_ids]

    #     # 3. 定义参数组
    #     # 假设给温度系数 0.1 倍的学习率，或者更低
    #     optimizer = torch.optim.AdamW([
    #         {'params': base_params, 'lr': self.configs.learning_rate},
    #         {'params': temp_params, 'lr': self.configs.learning_rate * 0.1} # 低学习率
    #     ], weight_decay=1e-2)

    #     # 4. 学习率调度器
    #     scheduler = torch.optim.lr_scheduler.OneCycleLR(
    #         optimizer, 
    #         max_lr=[self.configs.learning_rate, self.configs.learning_rate * 0.1], 
    #         total_steps=self.trainer.estimated_stepping_batches, 
    #         pct_start=0.3
    #     )
        
    #     return {
    #         "optimizer": optimizer, 
    #         "lr_scheduler": {"scheduler": scheduler, "interval": "step"}
    #     }
    def configure_optimizers(self):
        """
        完整修正版：支持分阶段微调 + 差异化学习率 + 温度系数优化
        策略：Classifier (1.0x LR) > Backbone (0.1x LR) > Temp (0.1x LR)
        """
        # 1. 显式提取各部分参数
        # 温度系数参数
        temp_params = [self.supcon_loss.logit_scale]
        temp_ids = set(map(id, temp_params))
        
        # 分类器参数 (注意：classifier 在 backbone 内部)
        classifier_params = list(self.backbone.classifier.parameters())
        classifier_ids = set(map(id, classifier_params))
        
        # 骨干网络参数 (使用排除法：属于本模型但既不是分类器也不是温度系数的参数)
        # 这样可以自动包含 embedding, encoder 以及 backbone 内部的其他组件
        backbone_params = [
            p for p in self.parameters() 
            if id(p) not in temp_ids and id(p) not in classifier_ids
        ]

        # 2. 校验参数完整性 (防止漏掉任何参数)
        total_params_count = len(list(self.parameters()))
        grouped_params_count = len(temp_params) + len(classifier_params) + len(backbone_params)
        if total_params_count != grouped_params_count:
            print(f"⚠️ 警告: 参数分组可能存在遗漏! Total: {total_params_count}, Grouped: {grouped_params_count}")

        # 3. 构造优化器参数组
        # 注意：即便 Stage 1 冻结了 backbone_params，也要放进优化器，以便 Scheduler 正确跟踪步数
        optim_groups = [
            {
                "params": classifier_params, 
                "lr": self.configs.learning_rate * 10.0, 
                "weight_decay": 1e-2,
                "name": "classifier"
            },
            {
                "params": backbone_params, 
                "lr": self.configs.learning_rate, # 预训练特征微调学习率
                "weight_decay": 1e-2,
                "name": "backbone"
            },
            {
                "params": temp_params, 
                "lr": self.configs.learning_rate * 0.1, # 温度系数学习率
                "weight_decay": 0.0, # 标量参数不建议做权值衰减
                "name": "logit_scale"
            }
        ]

        # 4. 初始化 AdamW 优化器
        optimizer = torch.optim.AdamW(optim_groups)

        # 5. 配置 OneCycleLR 调度器
        # max_lr 的顺序必须与 optim_groups 中的顺序严格一致
        total_steps = self.trainer.estimated_stepping_batches
        
        # 容错处理：如果 trainer 还没准备好步数（例如在某些特殊环境下），设置一个默认值
        if total_steps <= 0:
            total_steps = 1000 

        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, 
            max_lr=[
                self.configs.learning_rate * 10.0,       # Classifier
                self.configs.learning_rate, # Backbone
                self.configs.learning_rate * 0.1  # Temp
            ], 
            total_steps=total_steps, 
            pct_start=0.3,   # 前 30% 步数用于 Warmup
            anneal_strategy='cos',
            div_factor=25.0,
            final_div_factor=1e4
        )
        
        return {
            "optimizer": optimizer, 
            "lr_scheduler": {
                "scheduler": scheduler, 
                "interval": "step", # 必须设为 step，以保证 Warmup 顺滑
                "frequency": 1
            }
        }
    
def freq_recon_log_loss(pred, target):
    # 计算实数 FFT
    pred_fft = torch.fft.rfft(pred, dim=-1)
    tgt_fft  = torch.fft.rfft(target, dim=-1)
    
    # 取幅值并加 1e-6 防止 log(0)
    pred_mag = torch.abs(pred_fft)
    tgt_mag = torch.abs(tgt_fft)
    
    # 关键：在 Log 域计算 MSE，能让高频小分量也获得平等的梯度权
    return F.mse_loss(torch.log(pred_mag + 1e-6), torch.log(tgt_mag + 1e-6))
class AnalogFaultPretrainModule(pl.LightningModule):
    def __init__(self, configs):
        super().__init__()
        self.save_hyperparameters()
        self.backbone = TransformerDiagnosisModel(configs)
        self.backbone.pretrain = True
        self.criterion = nn.MSELoss()

    def forward(self, x, x_mark):
        """
        封装前向传播逻辑，避免训练和验证代码重复
        """
        recon = self.backbone(x, x_mark)   # [B, C, T]
        return recon

    def training_step(self, batch, batch_idx):
        x = batch[0]
        x_mark = batch[1] if len(batch) == 3 else None

        recon = self(x, x_mark)            
        target = x.permute(0, 2, 1)        

        loss = self.criterion(recon, target)
        # f_loss = freq_recon_loss(recon, target)

        # # 推荐配比：alpha=0.1 ~ 0.5
        # # 理由：MSE 是基础波形，Freq 是精修细节
        # alpha = 0.01 
        # loss = mse_loss + alpha * f_loss

        # self.log("pre_mse_loss", mse_loss, prog_bar=False)
        # self.log("pre_freq_loss", f_loss, prog_bar=False)
        self.log("loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        """
        新增：验证步骤
        """
        x = batch[0]
        x_mark = batch[1] if len(batch) == 3 else None

        # 1. 前向传播
        recon = self(x, x_mark)
        
        # 2. 处理目标数据形状
        target = x.permute(0, 2, 1)

        # 3. 计算 Loss
        loss = self.criterion(recon, target)

        # 4. 记录验证 Loss
        # on_step=False, on_epoch=True 表示只记录每个 Epoch 的平均值
        # prog_bar=True 表示在进度条显示
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        
        return loss

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(), lr=self.hparams.configs.learning_rate
        )