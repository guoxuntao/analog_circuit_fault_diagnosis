import math
import torch
import torch.nn as nn
import torch.optim as optim
import pytorch_lightning as pl
from tqdm import tqdm
from typing import Tuple


# ===============================
# Sinusoidal Position Encoding
# ===============================
def sinusoidal_pos_encoding(seq_len: int, dim: int):
    pe = torch.zeros(seq_len, dim)
    position = torch.arange(0, seq_len).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, dim, 2) * -(math.log(10000.0) / dim)
    )
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


# ===============================
# Transformer Noise Predictor
# ===============================
class TimeSeriesTransformer(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        seq_len,
        num_layers=4,
        num_heads=8,
        num_classes=1,   # ★ 新增
    ):
        super().__init__()

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, hidden_dim))

        self.time_emb = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # ★ 新增：label embedding
        self.label_emb = nn.Embedding(num_classes, hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers
        )

        self.output_proj = nn.Linear(hidden_dim, input_dim)


    def forward(self, x, t_norm, y):
        """
        x: (B, L, C)
        t_norm: (B,)
        y: (B,)
        """
        B, L, _ = x.shape

        h = self.input_proj(x)
        h = h + self.pos_emb[:, :L]

        time_emb = self.time_emb(t_norm.unsqueeze(-1))
        label_emb = self.label_emb(y)

        # ★ 条件注入（广播到时间维）
        h = h + time_emb.unsqueeze(1) + label_emb.unsqueeze(1)

        h = self.transformer(h)
        return self.output_proj(h)


# ===============================
# DDIM Diffusion System
# ===============================
class DiffusionSystem(pl.LightningModule):
    def __init__(
        self,
        input_dim: int,
        seq_len: int,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_heads: int = 8,
        lr: float = 1e-4,
        num_timesteps: int = 1000,
        num_classes: int = 1,   # ★
    ):
        super().__init__()
        self.save_hyperparameters()

        self.network = TimeSeriesTransformer(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            seq_len=seq_len,
            num_layers=num_layers,
            num_heads=num_heads,
            num_classes=num_classes,   # ★
        )


        self.num_timesteps = num_timesteps
        self.loss_fn = nn.MSELoss()

        self._register_noise_schedule()
    
    def freeze_backbone(self):
        """
        Freeze transformer backbone, keep output head trainable
        """
        for name, param in self.network.named_parameters():
            param.requires_grad = False

        # 只解冻输出层和label embedding
        for name, param in self.network.named_parameters():
            if "label_emb" in name or "output_proj" in name:
                param.requires_grad = True

        print("[DiffusionSystem] Backbone frozen, output head trainable.")
    # -----------------------------
    # Noise schedule
    # -----------------------------
    def _register_noise_schedule(self):
        betas = torch.linspace(1e-4, 0.02, self.num_timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer(
            "alphas_cumprod_prev",
            torch.cat([torch.tensor([1.0]), alphas_cumprod[:-1]]),
        )

        self.register_buffer(
            "sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod)
        )
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod",
            torch.sqrt(1.0 - alphas_cumprod),
        )

    # -----------------------------
    # Training
    # -----------------------------
    def training_step(self, batch, batch_idx):
        x0, y = batch
        x0 = x0.to(self.device)
        y = y.long().to(self.device)

        B = x0.size(0)
        max_t = int(0.7 * self.num_timesteps)
        t = torch.randint(0, max_t, (B,), device=self.device)

        noise = torch.randn_like(x0)

        sqrt_alpha = self.sqrt_alphas_cumprod[t].view(B, 1, 1)
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t].view(B, 1, 1)

        xt = sqrt_alpha * x0 + sqrt_one_minus * noise

        t_norm = t / self.num_timesteps
        pred_noise = self.network(xt, t_norm, y)

        loss = self.loss_fn(pred_noise, noise)
        self.log("train_loss", loss, prog_bar=True)
        return loss


    def validation_step(self, batch, batch_idx):
        x0, y = batch
        x0 = x0.to(self.device)
        y = y.long().to(self.device)

        B = x0.size(0)
        t = torch.randint(0, self.num_timesteps, (B,), device=self.device)

        noise = torch.randn_like(x0)

        sqrt_alpha = self.sqrt_alphas_cumprod[t].view(B, 1, 1)
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t].view(B, 1, 1)

        xt = sqrt_alpha * x0 + sqrt_one_minus * noise

        t_norm = t / self.num_timesteps
        pred_noise = self.network(xt, t_norm, y)

        loss = self.loss_fn(pred_noise, noise)
        self.log("val_loss", loss, prog_bar=True)
        return loss


    @torch.no_grad()
    def sample_ddim(
        self,
        batch_size,
        class_label,
        ddim_steps=50,
        eta=0.0,
    ):
        device = self.device
        y = torch.full(
            (batch_size,),
            class_label,
            device=device,
            dtype=torch.long,
        )

        T = self.num_timesteps
        step = T // ddim_steps
        timesteps = torch.arange(0, T, step, device=device).flip(0)

        x = torch.randn(
            batch_size,
            self.hparams.seq_len,
            self.hparams.input_dim,
            device=device,
        )

        for i, t in enumerate(timesteps):
            t_batch = torch.full((batch_size,), t, device=device)
            t_norm = t_batch / T

            eps = self.network(x, t_norm, y)
            alpha_bar = self.alphas_cumprod[t]

            if i == len(timesteps) - 1:
                alpha_bar_prev = torch.tensor(1.0, device=device)
            else:
                alpha_bar_prev = self.alphas_cumprod[timesteps[i + 1]]

            x0 = (x - torch.sqrt(1 - alpha_bar) * eps) / torch.sqrt(alpha_bar)
            x0 = torch.clamp(x0, -1, 1)

            sigma = (
                eta
                * torch.sqrt(
                    (1 - alpha_bar_prev)
                    / (1 - alpha_bar)
                    * (1 - alpha_bar / alpha_bar_prev)
                )
            )

            noise = torch.randn_like(x) if eta > 0 else 0.0

            x = (
                torch.sqrt(alpha_bar_prev) * x0
                + torch.sqrt(1 - alpha_bar_prev - sigma**2) * eps
                + sigma * noise
            )

        return x


    def configure_optimizers(self):
        params = filter(lambda p: p.requires_grad, self.parameters())
        optimizer = torch.optim.AdamW(params, lr=self.hparams.lr)
        return optimizer
