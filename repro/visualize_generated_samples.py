import os
import matplotlib.pyplot as plt
import numpy as np
import torch
from src.models.TimeVAE import TimeVAELightning

def visualize_generated_samples(model, num_samples=5, target_nodes=None):
    """
    从潜空间随机采样并生成全新的信号
    """
    # 1. 确保模型处于评估模式并移动到正确的设备
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    # 2. 调用模型内置的采样方法
    # 注意：根据你的 TimeVAE 代码，get_prior_samples 内部已经处理了：
    # Z 采样 -> 移动到 device -> Decoder 解码 -> 转回 CPU -> 转为 Numpy
    with torch.no_grad():
        generated_signals = model.get_prior_samples(num_samples)
    
    # generated_signals 形状: (num_samples, seq_len, feat_dim)
    seq_len = generated_signals.shape[1]
    feat_dim = generated_signals.shape[2]
    
    if target_nodes is None:
        target_nodes = [f"Node {i+1}" for i in range(feat_dim)]

    # 3. 开始绘图
    plt.figure(figsize=(18, 3 * num_samples))
    
    for i in range(num_samples):
        for j in range(feat_dim):
            # 创建子图：num_samples 行, feat_dim 列
            plt.subplot(num_samples, feat_dim, i * feat_dim + j + 1)
            
            # 绘制生成的信号
            plt.plot(generated_signals[i, :, j], color='forestgreen', linewidth=1.2, alpha=0.9)
            
            # 只有第一行显示节点名称
            if i == 0:
                plt.title(f"Generated: {target_nodes[j]}", fontsize=12)
            
            # 只有第一列显示样本编号
            if j == 0:
                plt.ylabel(f"Sample {i+1}", fontsize=12, fontweight='bold')
            
            plt.grid(True, linestyle='--', alpha=0.5)

    plt.suptitle(f"TimeVAE Generative Results ({num_samples} Independent Samples)", 
                 fontsize=16, y=0.98)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

# --- 执行入口 ---
if __name__ == '__main__':
    # 1. 模型路径（请根据你的实际路径修改）
    ckpt_path = r"D:\work\FaultDiagnosis\tb_logs_v1\TimeVAE_TimeDecomposition_Reconstruction\version_3\checkpoints\best-timevae-1000pt-epoch=548-val_loss=7.0286.ckpt"
    
    # 2. 加载模型
    print(f"Loading model from: {ckpt_path}")
    model = TimeVAELightning.load_from_checkpoint(ckpt_path)
    
    # 3. 定义节点名称（与训练时一致）
    TARGET_NODES = ['V(1)', 'V(2)', 'V(3)', 'V(4)']
    
    # 4. 执行生成可视化
    # 建议 num_samples 不要太多，方便观察波形细节
    visualize_generated_samples(model, num_samples=5, target_nodes=TARGET_NODES)