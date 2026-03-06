import os
import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from src.datasets.circuit_multinode_dataset_diffusion import FaultDataModule
from src.models.TimeVAE import TimeVAELightning
if __name__ == '__main__':
    BASE_DATA_PATH = r"D:\work\FaultDiagnosis\data\processed\SK_SR2000k_T0.5ms_Deg_30_Group_1000_no_fault"
    TRAIN_PATH = os.path.join(BASE_DATA_PATH, "train")
    VAL_PATH = os.path.join(BASE_DATA_PATH, "val")
    TEST_PATH = os.path.join(BASE_DATA_PATH, "test")
    
    TARGET_NODES = ['V(1)', 'V(2)', 'V(3)', 'V(4)'] 
    SEQ_LEN = 1000  # 明确你的数据长度
    FEAT_DIM = len(TARGET_NODES)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 2. 日志记录器
    logger = TensorBoardLogger(
        save_dir="tb_logs_v1", 
        name="TimeVAE_TimeDecomposition_Reconstruction"
    )
    # 2. 初始化数据模块
    dm = FaultDataModule(
        train_dir=TRAIN_PATH, 
        val_dir=VAL_PATH,
        test_dir=TEST_PATH,
        target_nodes=TARGET_NODES,
        batch_size=256  # 1000点序列较长，建议 batch_size 不要设太大，防止显存溢出
    )
    dm.setup()

    # 3. 初始化 TimeVAE 模型 (针对1000点进行参数调优)
    model = TimeVAELightning(
        seq_len=SEQ_LEN,
        feat_dim=FEAT_DIM,
        latent_dim=64,               # 序列变长了，可以稍微增加潜在空间维度以捕捉更多特征
        hidden_layer_sizes=[32, 64, 128, 256], # 增加通道数以增强对长序列的特征提取能力
        reconstruction_wt=3.0,       # 序列长时，可以加大重构权重，让模型更关注细节
        trend_poly=0,           # 不使用趋势项
        
        # 季节性配置建议：
        # 假设 1000 个点中，每 100 个点是一个完整的信号周期
        # (num_seasons=10, len_per_season=100)
        custom_seas=None,      
        
        use_residual_conn=True,
        learning_rate=1e-5
    )
    # 4. 回调与训练
    checkpoint_callback = ModelCheckpoint(
        monitor='val_loss',
        mode='min',
        save_top_k=1,
        filename='best-timevae-1000pt-{epoch:02d}-{val_loss:.4f}'
    )

    trainer = pl.Trainer(
        max_epochs=600,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        precision=32,
        devices=1,
        logger=logger,
        callbacks=[checkpoint_callback, LearningRateMonitor(logging_interval='epoch')],
        # 对于长序列，可以增加梯度裁剪防止梯度爆炸
        gradient_clip_val=1.0 
    )

    trainer.fit(model, datamodule=dm)