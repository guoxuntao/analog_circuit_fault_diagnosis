import os
import numpy as np
import torch
import pytorch_lightning as pl
import matplotlib.pyplot as plt


class DDIMSamplingCallback(pl.Callback):
    """
    Periodically sample sequences from (Conditional) DDIM diffusion model
    and save both .npy and visualization figures.
    """

    def __init__(
        self,
        save_dir: str,
        every_n_epochs: int = 50,
        batch_size: int = 8,
        ddim_steps: int = 50,
        fixed_seed: int = 42,
        denormalize: bool = True,
        class_label: int = 0,   # ★ Conditional label
    ):
        super().__init__()
        self.save_dir = save_dir
        self.every_n_epochs = every_n_epochs
        self.batch_size = batch_size
        self.ddim_steps = ddim_steps
        self.fixed_seed = fixed_seed
        self.denormalize = denormalize
        self.class_label = class_label

        os.makedirs(self.save_dir, exist_ok=True)

    def on_validation_epoch_end(self, trainer, pl_module):
        # ===== 只在主进程采样 =====
        if not trainer.is_global_zero:
            return

        epoch = trainer.current_epoch
        if epoch % self.every_n_epochs != 0:
            return

        device = pl_module.device
        pl_module.eval()

        # ===== 固定随机种子（可复现）=====
        torch.manual_seed(self.fixed_seed)
        np.random.seed(self.fixed_seed)

        with torch.no_grad():
            samples = pl_module.sample_ddim(
                batch_size=self.batch_size,
                ddim_steps=self.ddim_steps,
                class_label=self.class_label,   # ★ 核心修改
            )  # (B, L, C), in [-1, 1]

        samples = samples.detach().cpu()

        # ===== 反归一化 =====
        if self.denormalize:
            dm = trainer.datamodule
            data_min = torch.from_numpy(dm.data_min).float()
            data_max = torch.from_numpy(dm.data_max).float()

            samples = (samples + 1.0) / 2.0
            samples = samples * (data_max - data_min) + data_min

        # ===== 保存 npy =====
        npy_path = os.path.join(
            self.save_dir,
            f"class_{self.class_label}_epoch_{epoch:04d}.npy",
        )
        np.save(npy_path, samples.numpy())

        # ===== 保存可视化 =====
        self._save_figures(samples, epoch)

        print(
            f"[DDIM Sampling] Epoch {epoch} | "
            f"Class = {self.class_label} | "
            f"Saved {self.batch_size} samples | "
            f"DDIM steps = {self.ddim_steps}"
        )

        pl_module.train()

    def _save_figures(self, samples: torch.Tensor, epoch: int):
        """
        samples: (B, L, C)
        """
        B, L, C = samples.shape

        for b in range(B):
            fig, axes = plt.subplots(C, 1, figsize=(12, 2.5 * C), sharex=True)
            if C == 1:
                axes = [axes]

            for c in range(C):
                axes[c].plot(samples[b, :, c])
                axes[c].set_ylabel(f"Channel {c}")
                axes[c].grid(True)

            axes[-1].set_xlabel("Time Step")
            fig.suptitle(
                f"DDIM Sample | Epoch {epoch} | "
                f"Class {self.class_label} | Sample {b}"
            )

            fig.tight_layout()
            fig_path = os.path.join(
                self.save_dir,
                f"class_{self.class_label}_epoch_{epoch:04d}_sample_{b}.png",
            )
            fig.savefig(fig_path, dpi=150)
            plt.close(fig)
