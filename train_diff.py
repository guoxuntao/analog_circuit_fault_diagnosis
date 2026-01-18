import os
import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint

from src.datasets.circuit_multinode_dataset_diffusion import FaultDataModule
from src.models.Diffusion import DiffusionSystem
from src.callbacks.ddim_sampling_callback import DDIMSamplingCallback


if __name__ == "__main__":

    # =========================
    # 1. 全局配置
    # =========================
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(42)

    BASE_DATA_PATH = r"D:\work\FaultDiagnosis\data\processed\SK_SR2000k_T0.5ms_Deg_30_Group_1000_no_fault"
    TARGET_NODES = ['V(1)', 'V(2)', 'V(3)', 'V(4)']

    # =========================
    # 2. DataModule（小 batch）
    # =========================
    dm = FaultDataModule(
        train_dir=os.path.join(BASE_DATA_PATH, "train"),
        val_dir=os.path.join(BASE_DATA_PATH, "val"),
        test_dir=os.path.join(BASE_DATA_PATH, "test"),
        target_nodes=TARGET_NODES,
        batch_size=64,   # <<< 关键：从 256 改为 32 / 64
    )
    dm.setup()

    # sanity check：确认归一化
    x_check, _ = next(iter(dm.train_dataloader()))
    print(
        f"[Sanity Check] train batch range: "
        f"{x_check.min().item():.4f} ~ {x_check.max().item():.4f}"
    )

    # =========================
    # 3. 自动获取序列长度 & 通道数
    # =========================
    actual_seq_len = x_check.shape[1]
    actual_input_dim = x_check.shape[2]

    # =========================
    # 4. 初始化 DDIM 扩散模型
    # =========================
    model = DiffusionSystem(
        input_dim=actual_input_dim,
        seq_len=actual_seq_len,
        hidden_dim=128,
        num_layers=4,
        lr=1e-4,
        num_timesteps=500,
        num_classes=11,
    )


    # =========================
    # 5. Logger & Checkpoint
    # =========================
    logger = TensorBoardLogger(
        save_dir="tb_logs",
        name="DDIM_AnalogFault_no_fault_900_sample"
    )

    checkpoint_callback = ModelCheckpoint(
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        filename="best-ddim-{epoch:03d}-{val_loss:.5f}",
        save_last=True,
    )

    lr_monitor = LearningRateMonitor(logging_interval="epoch")
    sampling_callback = DDIMSamplingCallback(
        save_dir="ddim_samples/class_0_normal",
        every_n_epochs=50,
        batch_size=8,
        ddim_steps=200,
        class_label=0,
        denormalize=True,
    )


    # =========================
    # 6. Trainer（扩散模型关键配置）
    # =========================
    trainer = pl.Trainer(
        max_epochs=400,              # <<< 关键：不要 2000
        accelerator="auto",
        devices=1,
        precision=32,
        logger=logger,
        callbacks=[checkpoint_callback, lr_monitor, sampling_callback],
        gradient_clip_val=1.0,       # <<< 关键：Transformer + diffusion 必须
        log_every_n_steps=10,
        enable_progress_bar=True,
    )

    # =========================
    # 7. 开始训练
    # =========================
    print(
        f"Start training DDIM diffusion model\n"
        f"  input_dim = {actual_input_dim}\n"
        f"  seq_len   = {actual_seq_len}\n"
        f"  batch     = {dm.batch_size}"
    )

    trainer.fit(model, datamodule=dm)
