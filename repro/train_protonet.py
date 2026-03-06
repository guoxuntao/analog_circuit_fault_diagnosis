import os
import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import LearningRateMonitor

# ===== 你的模型与数据 =====
from src.models.GeoCLR import TransformerEncoderOnly
from src.models.ProtoNet import ProtoNetLightning
from src.datasets.circuit_episode_dataset import (
    FewShotEpisodeDataset,
    fewshot_collate_fn
)
from src.datasets.circuit_multinode_dataset import FaultDataModule
from src.models.GeoCLR import ContrastivePretrainModule

# =====================================================
# Encoder 配置（与预训练时严格一致）
# =====================================================
class EncoderConfig:
    def __init__(self, seq_len, dec_in):
        self.seq_len = seq_len
        self.dec_in = dec_in

        # ===== Transformer Backbone =====
        self.d_model = 128
        self.embed = 'timeF'
        self.freq = 'h'
        self.dropout = 0.1
        self.factor = 3
        self.output_attention = False
        self.use_norm = False
        self.geomattn_dropout = 0.1
        self.alpha = 0.5
        self.kernel_size = 3
        self.requires_grad = True
        self.wv = 'db2'
        self.m = 2
        self.d_ff = 512
        self.activation = 'gelu'
        self.e_layers = 2

        # ===== 这里只是占位（ProtoNet 阶段不用）=====
        self.proj_dim = 128
        self.learning_rate = 1e-4


# =====================================================
# 主训练入口
# =====================================================
if __name__ == "__main__":

    # -------------------------------------------------
    # 1. 数据路径（⬅️ 按你自己的改）
    # -------------------------------------------------
    BASE_DATA_PATH = r"D:\work\FaultDiagnosis\data\processed\SK_SR2000k_T0.5ms_Deg_30_Group_300_few_shot\shot_6"
    TRAIN_PATH = os.path.join(BASE_DATA_PATH, "train")
    VAL_PATH   = os.path.join(BASE_DATA_PATH, "val")
    TEST_PATH  = os.path.join(BASE_DATA_PATH, "test")

    TARGET_NODES = ['V(1)', 'V(2)', 'V(3)', 'V(4)']

    # -------------------------------------------------
    # 2. DataModule（复用你原来的）
    # -------------------------------------------------
    dm = FaultDataModule(
        train_dir=TRAIN_PATH,
        val_dir=VAL_PATH,
        test_dir=TEST_PATH,
        target_nodes=TARGET_NODES,
        batch_size=256  # 这里无所谓，episode 会自己采
    )
    dm.setup()

    # 自动推断 seq_len / input_dim
    sample_batch = next(iter(dm.train_dataloader()))
    actual_seq_len = sample_batch[0].shape[1]
    input_dim = dm.input_dim

    print(f"[INFO] seq_len = {actual_seq_len}, input_dim = {input_dim}")

    # -------------------------------------------------
    # 3. 加载预训练 Encoder（⬅️ 路径改成你的）
    # -------------------------------------------------
    configs = EncoderConfig(seq_len=actual_seq_len, dec_in=input_dim)

    pretrained_module = ContrastivePretrainModule.load_from_checkpoint(
        r"D:\work\FaultDiagnosis\tb_logs_v1\GeoCLR_Pretrain\SK_shot6\checkpoints\best-encoder-epoch=395-val_contrastive_loss=3.6360.ckpt",
        configs=configs
    )
    pretrained_module.eval()

    encoder = pretrained_module.encoder

    # -------------------------------------------------
    # 4. 构建 Few-shot Episode Dataset
    # -------------------------------------------------
    train_episode_ds = FewShotEpisodeDataset(
        base_dataset=dm.train_ds,
        n_way=5,
        k_shot=1,
        q_query=5,
        episodes_per_epoch=300
    )

    val_episode_ds = FewShotEpisodeDataset(
        base_dataset=dm.val_ds,
        n_way=11,
        k_shot=6,
        q_query=6,
        episodes_per_epoch=100
    )

    train_loader = DataLoader(
        train_episode_ds,
        batch_size=1,                 # 关键：1 个 episode
        shuffle=True,
        collate_fn=fewshot_collate_fn,
        num_workers=4,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_episode_ds,
        batch_size=1,
        shuffle=False,
        collate_fn=fewshot_collate_fn,
        num_workers=4,
        pin_memory=True
    )

    # -------------------------------------------------
    # 5. ProtoNet Lightning Module
    # -------------------------------------------------
    model = ProtoNetLightning(encoder)

    # -------------------------------------------------
    # 6. Logger & Trainer
    # -------------------------------------------------
    logger = TensorBoardLogger(
        save_dir="tb_logs_v1",
        name="ProtoNet_FewShot",
        version="5way_1shot"
    )

    lr_monitor = LearningRateMonitor(logging_interval='epoch')

    trainer = pl.Trainer(
        max_epochs=20,
        accelerator="auto",
        devices=1,
        precision=32,
        logger=logger,
        callbacks=[lr_monitor],
        log_every_n_steps=1
    )

    # -------------------------------------------------
    # 7. 训练 + 验证
    # -------------------------------------------------
    print("\n===== Start ProtoNet Few-shot Training =====")
    trainer.fit(model, train_loader, val_loader)

    print("\n===== Training Finished =====")
