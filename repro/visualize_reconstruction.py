import os
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.datasets.circuit_multinode_dataset_diffusion import FaultDataModule
from src.models.TimeVAE import TimeVAELightning

def visualize_reconstruction(model, datamodule, num_samples=3):
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    test_loader = datamodule.test_dataloader()
    batch = next(iter(test_loader))
    
    if isinstance(batch, (list, tuple)):
        x_orig_tensor = batch[0]
    else:
        x_orig_tensor = batch
        
    # --- 修复位置 ---
    # 不要在这里把 x_orig_tensor 放到 device
    # 直接转成 numpy 传给 predict，让 predict 内部去处理设备转换
    x_orig_numpy = x_orig_tensor.cpu().numpy() 

    with torch.no_grad():
        # 传入 numpy 数组，符合 predict 方法中 torch.FloatTensor(X) 的预期
        x_recons = model.predict(x_orig_numpy)
    # ----------------
    
    x_orig = x_orig_numpy
    feat_dim = x_orig.shape[2]
    node_names = datamodule.target_nodes if hasattr(datamodule, 'target_nodes') else [f"Node {i}" for i in range(feat_dim)]

    # 3. 绘图
    plt.figure(figsize=(15, 4 * num_samples))
    for i in range(num_samples):
        for j in range(feat_dim):
            plt.subplot(num_samples, feat_dim, i * feat_dim + j + 1)
            plt.plot(x_orig[i, :, j], label='Original', color='blue', alpha=0.7)
            plt.plot(x_recons[i, :, j], label='Reconstructed', color='red', linestyle='--', alpha=0.8)
            
            if i == 0:
                plt.title(f"Feature: {node_names[j]}")
            if j == 0:
                plt.ylabel(f"Sample {i+1}")
            plt.grid(True, alpha=0.3)
            plt.legend()

    plt.tight_layout()
    plt.show()

# --- 关键修改：所有的执行逻辑必须放在这个判断下面 ---
if __name__ == '__main__':
    # 1. 加载模型
    ckpt_path = r"D:\work\FaultDiagnosis\tb_logs_v1\TimeVAE_TimeDecomposition_Reconstruction\version_3\checkpoints\best-timevae-1000pt-epoch=548-val_loss=7.0286.ckpt"
    model = TimeVAELightning.load_from_checkpoint(ckpt_path)

    # 2. 配置数据路径
    BASE_DATA_PATH = r"D:\work\FaultDiagnosis\data\processed\SK_SR2000k_T0.5ms_Deg_30_Group_1000_no_fault"
    TRAIN_PATH = os.path.join(BASE_DATA_PATH, "train")
    VAL_PATH = os.path.join(BASE_DATA_PATH, "val")
    TEST_PATH = os.path.join(BASE_DATA_PATH, "test")
    TARGET_NODES = ['V(1)', 'V(2)', 'V(3)', 'V(4)'] 

    # 3. 初始化 DataModule
    dm = FaultDataModule(
        train_dir=TRAIN_PATH, 
        val_dir=VAL_PATH,
        test_dir=TEST_PATH,
        target_nodes=TARGET_NODES,
        batch_size=256
    )
    dm.setup()

    # 4. 执行可视化
    visualize_reconstruction(model, dm, num_samples=3)