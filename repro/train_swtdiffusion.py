import os
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint

# 导入你自己的 Datasets (保持你提供的代码不变)
# 假设上面的代码保存为 src/datasets/circuit_multinode_dataset.py
from src.datasets.circuit_multinode_dataset_diffusion import FaultDataModule 
# 假设第一部分代码保存为 src/models/SWTDiffusion.py
from src.models.SWTDiffusion import SWTDiffusion 

if __name__ == '__main__':
    # 1. 数据配置
    # 请修改为你的实际路径
    BASE_DATA_PATH = r"D:\work\FaultDiagnosis\data\processed\SK_SR2000k_T0.5ms_Deg_30_Group_300_few_shot\shot_6"
    TRAIN_PATH = os.path.join(BASE_DATA_PATH, "train")
    VAL_PATH = os.path.join(BASE_DATA_PATH, "val")
    TEST_PATH = os.path.join(BASE_DATA_PATH, "test")
    
    TARGET_NODES = ['V(1)', 'V(2)', 'V(3)', 'V(4)'] 
    BATCH_SIZE = 64 # 扩散模型通常需要大一点的 Batch Size 来稳定训练

    # 2. 初始化 DataModule
    dm = FaultDataModule(
        train_dir=TRAIN_PATH, 
        val_dir=VAL_PATH,
        test_dir=TEST_PATH,
        target_nodes=TARGET_NODES,
        batch_size=BATCH_SIZE
    )
    dm.setup()

    # 3. 初始化 SWT Diffusion 模型
    # 注意：scale_factor 是用来把 SWT 系数缩放到 [-1, 1] 左右的
    # 你可以先跑一小段代码打印一下你数据的 swt 系数 max 值，然后填入这里
    model = SWTDiffusion(
        input_channels=len(TARGET_NODES),
        seq_len=1000,
        num_classes=dm.num_classes,
        swt_level=3,
        wavelet='db2',
        lr=1e-4,
        scale_factor=1.0 
    )

    # 4. Checkpoint 回调
    checkpoint_callback = ModelCheckpoint(
        monitor='train_loss', # 扩散模型通常监控 train loss，因为很难做 val loss
        save_top_k=1,
        mode='min',
        filename='swt-diff-{epoch:02d}-{train_loss:.4f}'
    )

    # 5. Trainer 配置
    trainer = pl.Trainer(
        max_epochs=2000,  # 扩散模型收敛较慢，建议 500+
        accelerator="gpu",
        devices=1,
        callbacks=[checkpoint_callback],
        log_every_n_steps=10,
        gradient_clip_val=1.0 # 防止梯度爆炸
    )

    # 6. 开始训练
    print(f"--- 开始训练 Conditional SWT Diffusion ---")
    trainer.fit(model, datamodule=dm)
    
    print("训练完成。")