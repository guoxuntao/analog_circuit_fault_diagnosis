import torch
import numpy as np
import pywt
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import pywt

import torch
import torch.nn as nn
import torch.nn.functional as F
import pywt
import numpy as np

class TorchSWT(nn.Module):
    def __init__(self, wavelet='db2', level=3):
        super().__init__()
        self.wavelet = pywt.Wavelet(wavelet)
        self.level = level
        
        # 获取滤波器系数
        dec_lo, dec_hi, rec_lo, rec_hi = self.wavelet.filter_bank
        
        # --- 核心修复：滤波器的预处理 ---
        # 1. 分解滤波器：必须进行左右翻转 [::-1]，因为 F.conv1d 执行的是相关运算
        self.register_buffer('dec_lo', torch.tensor(dec_lo[::-1].copy()).view(1, 1, -1).float())
        self.register_buffer('dec_hi', torch.tensor(dec_hi[::-1].copy()).view(1, 1, -1).float())
        
        # 2. 重构滤波器：不需要翻转，但系数需要和 pywt 的 ISWT 逻辑对齐
        self.register_buffer('rec_lo', torch.tensor(rec_lo).view(1, 1, -1).float())
        self.register_buffer('rec_hi', torch.tensor(rec_hi).view(1, 1, -1).float())

    def _pad(self, x, kernel_size, dilation):
        """
        SWT 的标准填充方式：圆周填充
        为了保证 conv1d 后长度不变且对齐，需要根据 dilation 计算 padding
        """
        total_pad = (kernel_size - 1) * dilation
        # 这里使用对称填充的 trick 来对齐 PyWavelets 的相位
        left_pad = total_pad // 2
        right_pad = total_pad - left_pad
        return F.pad(x, (left_pad, right_pad), mode='circular')

    def swt(self, x):
        B, C, L = x.shape
        res = x.view(B * C, 1, L)
        coefficients = []
        ca = res
        
        for i in range(self.level):
            dilation = 2**i
            kernel_len = self.dec_lo.shape[-1]
            
            # 分解：低通得到 cA，高通得到 cD
            ca_pad = self._pad(ca, kernel_len, dilation)
            na = F.conv1d(ca_pad, self.dec_lo.to(x.device), dilation=dilation)
            nd = F.conv1d(ca_pad, self.dec_hi.to(x.device), dilation=dilation)
            
            coefficients.append(nd) # 存储 CD1, CD2...
            ca = na
            
        coefficients.append(ca) # 存储最后层 CA
        # 返回顺序：[cA_L, cD_L, ..., cD_1]
        coeffs_stack = torch.stack(coefficients[::-1], dim=2) 
        return coeffs_stack.view(B, C, self.level + 1, L)

    def iswt(self, coeffs):
        B, C, M, L = coeffs.shape
        coeffs = coeffs.view(B * C, M, L)
        
        # 初始 cA 为最高层近似系数
        ca = coeffs[:, 0:1, :]
        # 提取细节系数列表 [cD_L, ..., cD_1]
        cd_list = [coeffs[:, i:i+1, :] for i in range(1, M)]
        
        for i in reversed(range(self.level)):
            dilation = 2**i
            cd = cd_list[self.level - 1 - i]
            kernel_len = self.rec_lo.shape[-1]
            
            # 重构：cA = (conv(cA, rec_lo) + conv(cd, rec_hi)) / 2
            # 注意：重构时的 padding 需要单独微调以对齐相位
            ca_pad = self._pad(ca, kernel_len, dilation)
            cd_pad = self._pad(cd, kernel_len, dilation)
            
            # 这里的翻转与否取决于 rec_lo 的定义，pywt 的 rec 系数通常已经是翻转好的
            res_a = F.conv1d(ca_pad, self.rec_lo.to(coeffs.device), dilation=dilation)
            res_d = F.conv1d(cd_pad, self.rec_hi.to(coeffs.device), dilation=dilation)
            
            # 相位补偿：ISWT 在某些小波下需要向右平移一个 dilation
            # 如果误差依然存在，尝试取消下一行的注释
            # res_a = torch.roll(res_a, shifts=-dilation, dims=-1)
            # res_d = torch.roll(res_d, shifts=-dilation, dims=-1)

            ca = (res_a + res_d) / 2
            
        return ca.view(B, C, L)
class PyWTSWT:
    def __init__(self, wavelet='db2', level=3):
        self.wavelet = wavelet
        self.level = level

    def swt(self, x):
        """
        x: torch.Tensor [B, C, L]
        return: coeffs [B, C, level+1, L]
                order: [cA_L, cD_L, ..., cD_1]
        """
        B, C, L = x.shape
        x_np = x.detach().cpu().numpy()

        coeffs_all = np.zeros((B, C, self.level + 1, L))

        for b in range(B):
            for c in range(C):
                coeffs = pywt.swt(
                    x_np[b, c],
                    wavelet=self.wavelet,
                    level=self.level,
                    trim_approx=True
                )
                # coeffs = [cA_L, cD_L, ..., cD_1]
                coeffs_all[b, c] = np.stack(coeffs, axis=0)

        return torch.from_numpy(coeffs_all).to(x.device)


    def iswt(self, coeffs):
        """
        coeffs: torch.Tensor [B, C, level+1, L]
        return: x [B, C, L]
        """
        B, C, _, L = coeffs.shape
        coeffs_np = coeffs.detach().cpu().numpy()

        x_rec = np.zeros((B, C, L))

        for b in range(B):
            for c in range(C):
                # pywt.iswt 直接接受 flat list
                swt_coeffs = [coeffs_np[b, c, i] for i in range(self.level + 1)]
                x_rec[b, c] = pywt.iswt(swt_coeffs, self.wavelet)

        return torch.from_numpy(x_rec).to(coeffs.device)

def verify_pywt_swt():
    # 参数
    B, C, L = 2, 4, 1024
    m = 3
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 构造信号
    t = torch.linspace(0, 1, L)
    raw_signal = torch.sin(2 * np.pi * 5 * t) + 0.5 * torch.sin(2 * np.pi * 50 * t)
    raw_signal = raw_signal.unsqueeze(0).unsqueeze(0).repeat(B, C, 1)
    raw_signal[:, :, 500:510] += 2.0
    raw_signal = raw_signal.to(device)

    # SWT
    swt = TorchSWT(wavelet='db2', level=m)
    coeffs = swt.swt(raw_signal)

    # 可选：模拟你之前的归一化 / 反归一化
    c_min = coeffs.min(dim=-1, keepdim=True)[0]
    c_max = coeffs.max(dim=-1, keepdim=True)[0]
    coeffs_norm = (coeffs - c_min) / (c_max - c_min + 1e-8) * 2 - 1
    coeffs_denorm = (coeffs_norm + 1) * 0.5 * (c_max - c_min) + c_min

    # 重构
    reconstructed = swt.iswt(coeffs_denorm)

    # 误差
    mse = torch.mean((raw_signal - reconstructed) ** 2).item()
    max_diff = torch.max(torch.abs(raw_signal - reconstructed)).item()

    print("---- PyWavelets SWT 验证 ----")
    print(f"MSE: {mse:.2e}")
    print(f"Max error: {max_diff:.2e}")

    # 可视化
    plt.figure(figsize=(12, 8))
    plt.subplot(3, 1, 1)
    plt.plot(raw_signal[0, 0].cpu(), label="Original")
    plt.legend()

    plt.subplot(3, 1, 2)
    for i in range(m + 1):
        label = "cA" if i == 0 else f"cD{m - i + 1}"
        plt.plot(coeffs[0, 0, i].cpu() + i * 3, label=label)
    plt.legend()

    plt.subplot(3, 1, 3)
    plt.plot(reconstructed[0, 0].cpu(), '--r', label="Reconstructed")
    plt.legend()

    plt.tight_layout()
    plt.show()

    if mse < 1e-10:
        print("✅ SWT / ISWT 严格可逆")
    else:
        print("❌ 出现异常误差")


if __name__ == "__main__":
    verify_pywt_swt()
