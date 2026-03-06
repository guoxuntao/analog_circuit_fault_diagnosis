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
    def configure_optimizers(self):
        # 1. 筛选出温度系数参数
        temp_params = [self.supcon_loss.logit_scale]
        # 2. 筛选出其他所有参数
        # 通过 set 集合减法获取 backbone 和 classifier 的参数
        temp_params_ids = set(map(id, temp_params))
        base_params = [p for p in self.parameters() if id(p) not in temp_params_ids]

        # 3. 定义参数组
        # 假设给温度系数 0.1 倍的学习率，或者更低
        optimizer = torch.optim.AdamW([
            {'params': base_params, 'lr': self.configs.learning_rate},
            {'params': temp_params, 'lr': self.configs.learning_rate * 0.1} # 低学习率
        ], weight_decay=1e-2)

        # 4. 学习率调度器
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, 
            max_lr=[self.configs.learning_rate, self.configs.learning_rate * 0.1], 
            total_steps=self.trainer.estimated_stepping_batches, 
            pct_start=0.3
        )
        
        return {
            "optimizer": optimizer, 
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"}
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
    # def configure_optimizers(self):
    #     # ==========================================
    #     # 1. 参数分组 (进阶技巧：LayerNorm 和 Bias 不做 Weight Decay)
    #     # ==========================================
    #     decay = set()
    #     no_decay = set()
    #     whitelist_weight_modules = (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d)
    #     blacklist_weight_modules = (torch.nn.LayerNorm, torch.nn.GroupNorm, torch.nn.BatchNorm1d)
        
    #     # 遍历参数，区分是否需要 decay
    #     for mn, m in self.named_modules():
    #         for pn, p in m.named_parameters():
    #             fpn = '%s.%s' % (mn, pn) if mn else pn # full param name
                
    #             if pn.endswith('bias'):
    #                 # 所有偏置项都不做 decay
    #                 no_decay.add(fpn)
    #             elif pn.endswith('weight') and isinstance(m, whitelist_weight_modules):
    #                 # 线性层和卷积层的权重做 decay
    #                 decay.add(fpn)
    #             elif pn.endswith('weight') and isinstance(m, blacklist_weight_modules):
    #                 # Norm 层的权重不做 decay
    #                 no_decay.add(fpn)

    #     # 验证是否有漏网之鱼
    #     param_dict = {pn: p for pn, p in self.named_parameters()}
    #     inter_params = decay & no_decay
    #     union_params = decay | no_decay
    #     assert len(inter_params) == 0, "Parameters %s made it into both decay/no_decay sets!" % str(inter_params)
    #     # 注意：这里可能会有一些嵌入层参数没覆盖到，可以直接简化为如下逻辑，或者手动处理
    #     # 简单起见，如果不想写这么复杂，可以直接用下面的 "简化版"
        
    #     # --- 简化版分组 (推荐先用这个，不容易报错) ---
    #     optim_groups = [
    #         {"params": [p for n, p in self.named_parameters() if not any(nd in n for nd in ["bias", "LayerNorm.weight"])], 
    #         "weight_decay": 1e-2}, # 正常衰减
    #         {"params": [p for n, p in self.named_parameters() if any(nd in n for nd in ["bias", "LayerNorm.weight"])], 
    #         "weight_decay": 0.0},  # 不衰减
    #     ]

    #     # ==========================================
    #     # 2. 定义优化器
    #     # ==========================================
    #     optimizer = torch.optim.AdamW(
    #         optim_groups, 
    #         lr=self.hparams.configs.learning_rate, 
    #         betas=(0.9, 0.99) # Transformer 标准配置
    #     )

    #     # ==========================================
    #     # 3. 定义 Scheduler (关键！)
    #     # ==========================================
    #     # 预训练通常 epoch 较多，OneCycleLR 效果很好
    #     # max_lr 通常可以设得比微调时稍大一点
        
    #     # 自动计算总步数
    #     total_steps = self.trainer.estimated_stepping_batches
        
    #     scheduler = torch.optim.lr_scheduler.OneCycleLR(
    #         optimizer,
    #         max_lr=self.hparams.configs.learning_rate,
    #         total_steps=total_steps,
    #         pct_start=0.1,    # 前 10% 的步数用于 Warmup
    #         div_factor=25.0,  # 初始学习率 = max_lr / 25
    #         final_div_factor=1e4, # 最终学习率极小
    #         anneal_strategy='cos' # 余弦退火
    #     )

    #     return {
    #         "optimizer": optimizer,
    #         "lr_scheduler": {
    #             "scheduler": scheduler,
    #             "interval": "step", # 每个 batch 更新一次学习率
    #             "frequency": 1
    #         }
    #     }