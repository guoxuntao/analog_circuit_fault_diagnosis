import os
import matplotlib.pyplot as plt
import numpy as np
import torch
from src.models.TimeVAE import TimeVAELightning

def visualize_generated_samples_by_channel(model, num_samples=5, target_nodes=None):
    """
    从潜空间随机采样并生成全新的信号。
    每个通道的 num_samples 个生成信号绘制在同一张图上进行对比。
    """
    # 1. 确保模型处于评估模式并移动到正确的设备
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    # 2. 调用模型内置的采样方法，获取生成的信号
    with torch.no_grad():
        generated_signals = model.get_prior_samples(num_samples)
    
    # generated_signals 形状: (num_samples, seq_len, feat_dim)
    seq_len = generated_signals.shape[1]
    feat_dim = generated_signals.shape[2]
    
    if target_nodes is None:
        target_nodes = [f"Node {i+1}" for i in range(feat_dim)]

    # 3. 开始绘图
    # 为每个特征（通道）创建一个子图
    plt.figure(figsize=(18, 4 * feat_dim)) # 调整图的大小
    
    for j in range(feat_dim): # 遍历每个特征（通道）
        plt.subplot(feat_dim, 1, j + 1) # feat_dim 行, 1 列，当前第 j+1 个子图
        
        # 为当前通道绘制所有 num_samples 个生成的信号
        for i in range(num_samples):
            plt.plot(generated_signals[i, :, j], 
                     label=f'Generated Sample {i+1}', 
                     alpha=0.8, 
                     linewidth=1.0) # 可以调整线条宽度和透明度
            
        plt.title(f"Generated Signals for Feature: {target_nodes[j]}", fontsize=14)
        plt.xlabel("Time Steps", fontsize=10)
        plt.ylabel("Amplitude", fontsize=10)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.legend(loc='upper right', fontsize=8) # 添加图例
        
    plt.suptitle(f"TimeVAE Generative Results - {num_samples} Samples per Feature", 
                 fontsize=16, y=0.99) # 调整总标题位置
    plt.tight_layout(rect=[0, 0.03, 1, 0.96]) # 调整布局以避免标题重叠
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
    # 在这里可以指定要生成和对比的样本数量
    visualize_generated_samples_by_channel(model, num_samples=5, target_nodes=TARGET_NODES)