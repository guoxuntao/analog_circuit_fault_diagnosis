import os
import torch
import pytorch_lightning as pl
import matplotlib.pyplot as plt

from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    LearningRateMonitor,
)
from pytorch_lightning.loggers import TensorBoardLogger

# ============================================================
# 你已有的模块（确保路径正确）
# ============================================================
from src.models.DiffusionTS import LightningDiffusionTS
from src.datasets.circuit_multinode_dataset_diffusion import FaultDataModule


# ============================================================
# Diffusion Sampling Callback
# ============================================================
class DiffusionSamplingCallback(pl.Callback):
    def __init__(
        self,
        sample_every_n_epochs: int = 10,
        num_samples: int = 4,
        use_fast_sampling: bool = True,
    ):
        super().__init__()
        self.sample_every_n_epochs = sample_every_n_epochs
        self.num_samples = num_samples
        self.use_fast_sampling = use_fast_sampling

    @torch.no_grad()
    def on_validation_epoch_end(self, trainer, pl_module):
        epoch = trainer.current_epoch

        if epoch % self.sample_every_n_epochs != 0:
            return

        pl_module.eval()
        device = pl_module.device

        # ----------------------------------------------------
        # 1. 取一个 validation batch
        # ----------------------------------------------------
        val_loader = trainer.datamodule.val_dataloader()
        batch = next(iter(val_loader))

        if isinstance(batch, (tuple, list)):
            x, _ = batch
        elif isinstance(batch, dict):
            x = batch["x"]
        else:
            raise TypeError("Unsupported batch format")

        x = x.to(device)[: self.num_samples]  # (B, T, C)

        # ----------------------------------------------------
        # 2. Diffusion Sampling (DDIM)
        # ----------------------------------------------------
        # 修改这两个地方
        if self.use_fast_sampling:
            # 调整形状：(B, T, C) -> (B, C, T)
            sample_shape = (x.shape[0], x.shape[2], x.shape[1])
            samples = pl_module.diffusion.fast_sample(sample_shape)
        else:
            sample_shape = (x.shape[0], x.shape[2], x.shape[1])
            samples = pl_module.diffusion.sample(sample_shape)

        samples = samples.detach().cpu()
        x = x.detach().cpu()
        samples = samples.transpose(1, 2)
        # ----------------------------------------------------
        # 3. Visualization
        # ----------------------------------------------------
        fig = self._plot_samples(x, samples)

        trainer.logger.experiment.add_figure(
            tag="DDIM_Reconstruction",
            figure=fig,
            global_step=epoch,
        )

        plt.close(fig)
        pl_module.train()

    def _plot_samples(self, x, samples):
        """
        x, samples: (B, T, C)
        """
        B, T, C = x.shape
        fig, axes = plt.subplots(
            B, C, figsize=(4 * C, 2.5 * B), squeeze=False
        )

        for b in range(B):
            for c in range(C):
                axes[b, c].plot(x[b, :, c], label="GT", linewidth=1.5)
                axes[b, c].plot(
                    samples[b, :, c],
                    linestyle="--",
                    label="DDIM"
                )
                if b == 0:
                    axes[b, c].set_title(f"Channel {c}")
                if c == 0:
                    axes[b, c].set_ylabel(f"Sample {b}")
                axes[b, c].grid(True)

        axes[0, 0].legend()
        fig.tight_layout()
        return fig


# ============================================================
# Main Training Script
# ============================================================
def main():

    # --------------------------------------------------------
    # 1. DataModule
    # --------------------------------------------------------
    BASE_DATA_PATH = r"D:\work\FaultDiagnosis\data\processed\SK_SR2000k_T0.5ms_Deg_30_Group_1000_no_fault"
    TARGET_NODES = ['V(1)', 'V(2)', 'V(3)', 'V(4)']

    dm = FaultDataModule(
        train_dir=os.path.join(BASE_DATA_PATH, "train"),
        val_dir=os.path.join(BASE_DATA_PATH, "val"),
        test_dir=os.path.join(BASE_DATA_PATH, "test"),
        target_nodes=TARGET_NODES,
        batch_size=16,
    )
    dm.setup()


    # --------------------------------------------------------
    # 2. Diffusion Config
    # --------------------------------------------------------
    diffusion_cfg = dict(
        seq_length=dm.train_ds[0][0].shape[0],  # 自动推断 L
        feature_size=len(TARGET_NODES),
        n_layer_enc=3,
        n_layer_dec=6,
        d_model=128,
        timesteps=1000,
        sampling_timesteps=200,  # DDIM
        loss_type="l1",
        beta_schedule="cosine",
        n_heads=4,
        mlp_hidden_times=4,
        eta=0.0,
        attn_pd=0.1,
        resid_pd=0.1,
        use_ff=True,
    )


    # --------------------------------------------------------
    # 3. Lightning Model
    # --------------------------------------------------------
    model = LightningDiffusionTS(
        diffusion_cfg=diffusion_cfg,
        lr=1e-4,
        weight_decay=1e-4,
        use_scheduler=True,
    )


    # --------------------------------------------------------
    # 4. Logger
    # --------------------------------------------------------
    logger = TensorBoardLogger(
        save_dir="tb_logs_v1",
        name="DDIM_AnalogFault_no_fault_900_sample",
    )


    # --------------------------------------------------------
    # 5. Callbacks
    # --------------------------------------------------------
    checkpoint_cb = ModelCheckpoint(
        monitor="val/loss",
        mode="min",
        save_top_k=3,
        save_last=True,
        filename="diffusion-{epoch:03d}-{val_loss:.4f}",
    )

    lr_monitor = LearningRateMonitor(logging_interval="epoch")

    sampling_cb = DiffusionSamplingCallback(
        sample_every_n_epochs=10,  # <<< 关键
        num_samples=4,
        use_fast_sampling=True,
    )


    # --------------------------------------------------------
    # 6. Trainer
    # --------------------------------------------------------
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=1,
        precision="32-true",
        max_epochs=300,
        gradient_clip_val=1.0,
        log_every_n_steps=50,
        logger=logger,
        callbacks=[
            checkpoint_cb,
            lr_monitor,
            sampling_cb,
        ],
    )


    # --------------------------------------------------------
    # 7. Train
    # --------------------------------------------------------
    trainer.fit(model, datamodule=dm)


if __name__ == "__main__":
    main()
