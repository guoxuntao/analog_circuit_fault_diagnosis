import pytorch_lightning as pl  
import torch  
import torch.nn as nn  
import torch.optim as optim  
from typing import Dict, Any  
import torch.nn.functional as F
 

class Sampling(nn.Module):
    def forward(self, inputs):
        z_mean, z_log_var = inputs
        batch = z_mean.size(0)
        dim = z_mean.size(1)
        epsilon = torch.randn(batch, dim).to(z_mean.device)
        return z_mean + torch.exp(0.5 * z_log_var) * epsilon

class LinearAdapter(nn.Module):
    def __init__(self, dim, bottleneck_dim=16):
        super().__init__()
        self.adapter = nn.Sequential(
            nn.Linear(dim, bottleneck_dim),
            nn.ReLU(),
            nn.Linear(bottleneck_dim, dim)
        )
        # 初始化：使初始状态下的 Adapter 接近恒等映射（Identity Mapping）
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)

    def forward(self, x):
        # 残差连接：x = x + 调整量
        return x + self.adapter(x)

class TrendLayer(nn.Module):
    def __init__(self, seq_len, feat_dim, latent_dim, trend_poly):
        super(TrendLayer, self).__init__()
        self.seq_len = seq_len
        self.feat_dim = feat_dim
        self.latent_dim = latent_dim
        self.trend_poly = trend_poly
        self.trend_dense1 = nn.Linear(self.latent_dim, self.feat_dim * self.trend_poly)
        self.trend_dense2 = nn.Linear(self.feat_dim * self.trend_poly, self.feat_dim * self.trend_poly)

    def forward(self, z):
        trend_params = F.relu(self.trend_dense1(z))
        trend_params = self.trend_dense2(trend_params)
        trend_params = trend_params.view(-1, self.feat_dim, self.trend_poly)

        # 确保 lin_space 在创建时就在正确的设备和类型上
        lin_space = torch.arange(0, float(self.seq_len), 1, device=z.device, dtype=z.dtype)
        
        # 优化 poly_space 的创建，避免循环 stack
        # p 从 0 到 trend_poly-1，指数为 1 到 trend_poly
        powers = torch.arange(1, self.trend_poly + 1, device=z.device, dtype=z.dtype)
        # 利用广播机制创建 poly_space: (trend_poly, seq_len)
        poly_space = torch.pow(lin_space.unsqueeze(0), powers.unsqueeze(1))

        trend_vals = torch.matmul(trend_params, poly_space) 
        return trend_vals.permute(0, 2, 1)

class SeasonalLayer(nn.Module):
    def __init__(self, seq_len, feat_dim, latent_dim, custom_seas):
        super(SeasonalLayer, self).__init__()
        self.seq_len = seq_len
        self.feat_dim = feat_dim
        self.custom_seas = custom_seas

        self.dense_layers = nn.ModuleList([
            nn.Linear(latent_dim, feat_dim * num_seasons)
            for num_seasons, len_per_season in custom_seas
        ])

    def _get_season_indexes_over_seq(self, num_seasons, len_per_season):
        season_indexes = torch.arange(num_seasons).unsqueeze(1) + torch.zeros(
            (num_seasons, len_per_season), dtype=torch.int32
        )
        season_indexes = season_indexes.view(-1)
        season_indexes = season_indexes.repeat(self.seq_len // len_per_season + 1)[: self.seq_len]
        return season_indexes

    def forward(self, z):
        N = z.shape[0]
        # 修复：确保ones_tensor在相同的设备上
        ones_tensor = torch.ones(
            (N, self.feat_dim, self.seq_len), 
            dtype=torch.int32, 
            device=z.device  # 明确指定设备
        )

        all_seas_vals = []
        for i, (num_seasons, len_per_season) in enumerate(self.custom_seas):
            season_params = self.dense_layers[i](z)
            season_params = season_params.view(-1, self.feat_dim, num_seasons)

            season_indexes_over_time = self._get_season_indexes_over_seq(
                num_seasons, len_per_season
            ).to(z.device)  # 确保索引也在正确的设备上

            dim2_idxes = ones_tensor * season_indexes_over_time.view(1, 1, -1)
            season_vals = torch.gather(season_params, 2, dim2_idxes)

            all_seas_vals.append(season_vals)

        all_seas_vals = torch.stack(all_seas_vals, dim=-1) 
        all_seas_vals = torch.sum(all_seas_vals, dim=-1)  
        all_seas_vals = all_seas_vals.permute(0, 2, 1)  

        return all_seas_vals

    def compute_output_shape(self, input_shape):
        return (input_shape[0], self.seq_len, self.feat_dim)
    

class LevelModel(nn.Module):
    def __init__(self, latent_dim, feat_dim, seq_len):
        super(LevelModel, self).__init__()
        self.latent_dim = latent_dim
        self.feat_dim = feat_dim
        self.seq_len = seq_len
        self.level_dense1 = nn.Linear(self.latent_dim, self.feat_dim)
        self.level_dense2 = nn.Linear(self.feat_dim, self.feat_dim)
        self.relu = nn.ReLU()

    def forward(self, z):
        level_params = self.relu(self.level_dense1(z))
        level_params = self.level_dense2(level_params)
        level_params = level_params.view(-1, 1, self.feat_dim)

        # 修复：确保ones_tensor在相同的设备上
        ones_tensor = torch.ones((1, self.seq_len, 1), dtype=torch.float32, device=z.device)
        level_vals = level_params * ones_tensor
        return level_vals

class ResidualConnection(nn.Module):
    def __init__(self, seq_len, feat_dim, hidden_layer_sizes, latent_dim, encoder_last_dense_dim):
        super(ResidualConnection, self).__init__()
        self.seq_len = seq_len
        self.feat_dim = feat_dim
        self.hidden_layer_sizes = hidden_layer_sizes
        
        self.dense = nn.Linear(latent_dim, encoder_last_dense_dim)
        self.deconv_layers = nn.ModuleList()
        in_channels = hidden_layer_sizes[-1]
        
        for i, num_filters in enumerate(reversed(hidden_layer_sizes[:-1])):
            self.deconv_layers.append(
                nn.ConvTranspose1d(in_channels, num_filters, kernel_size=3, stride=2, padding=1, output_padding=1)
            )
            in_channels = num_filters
            
        self.deconv_layers.append(
            nn.ConvTranspose1d(in_channels, feat_dim, kernel_size=3, stride=2, padding=1, output_padding=1)
        )

        L_in = encoder_last_dense_dim // hidden_layer_sizes[-1] 
        for i in range(len(hidden_layer_sizes)):
            L_in = (L_in - 1) * 2 - 2 * 1 + 3 + 1 
        L_final = L_in 

        self.final_dense = nn.Linear(feat_dim * L_final, seq_len * feat_dim)

    def forward(self, z):
        batch_size = z.size(0)
        x = F.relu(self.dense(z))
        x = x.view(batch_size, -1, self.hidden_layer_sizes[-1])
        x = x.transpose(1, 2)
        
        for deconv in self.deconv_layers[:-1]:
            x = F.relu(deconv(x))
        x = self.deconv_layers[-1](x)  # 移除F.relu，因为最终层可能不需要激活
        
        x = x.flatten(1)
        x = self.final_dense(x)
        residuals = x.view(-1, self.seq_len, self.feat_dim)
        return residuals

class TimeVAEEncoder(nn.Module):
    def __init__(self, seq_len, feat_dim, hidden_layer_sizes, latent_dim, use_adapter=False):
        super(TimeVAEEncoder, self).__init__()
        self.seq_len = seq_len
        self.feat_dim = feat_dim
        self.latent_dim = latent_dim
        self.hidden_layer_sizes = hidden_layer_sizes
        self.layers = []
        self.layers.append(nn.Conv1d(feat_dim, hidden_layer_sizes[0], kernel_size=3, stride=2, padding=1))
        self.layers.append(nn.ReLU())

        for i, num_filters in enumerate(hidden_layer_sizes[1:]):
            self.layers.append(nn.Conv1d(hidden_layer_sizes[i], num_filters, kernel_size=3, stride=2, padding=1))
            self.layers.append(nn.ReLU())

        self.layers.append(nn.Flatten())
        
        self.encoder_last_dense_dim = self._get_last_dense_dim(seq_len, feat_dim, hidden_layer_sizes)

        self.encoder = nn.Sequential(*self.layers)
        self.z_mean = nn.Linear(self.encoder_last_dense_dim, latent_dim)
        self.z_log_var = nn.Linear(self.encoder_last_dense_dim, latent_dim)
        self.use_adapter = use_adapter
        if self.use_adapter:
            # 在全连接层 z_mean 之前插入
            self.adapter = LinearAdapter(self.encoder_last_dense_dim, bottleneck_dim=16)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.encoder(x)
        if self.use_adapter:
            x = self.adapter(x)
        z_mean = self.z_mean(x)
        z_log_var = self.z_log_var(x)
        z = Sampling()([z_mean, z_log_var])
        return z_mean, z_log_var, z
    
    def _get_last_dense_dim(self, seq_len, feat_dim, hidden_layer_sizes):
        with torch.no_grad():
            x = torch.randn(1, feat_dim, seq_len)
            for conv in self.layers:
                x = conv(x)
            return x.numel()

class TimeVAEDecoder(nn.Module):
    def __init__(self, seq_len, feat_dim, hidden_layer_sizes, latent_dim, trend_poly=0, custom_seas=None, use_residual_conn=True, encoder_last_dense_dim=None, use_adapter=False):
        super(TimeVAEDecoder, self).__init__()
        self.seq_len = seq_len
        self.feat_dim = feat_dim
        self.hidden_layer_sizes = hidden_layer_sizes
        self.latent_dim = latent_dim
        self.trend_poly = trend_poly
        self.custom_seas = custom_seas
        self.use_residual_conn = use_residual_conn
        self.encoder_last_dense_dim = encoder_last_dense_dim
        self.level_model = LevelModel(self.latent_dim, self.feat_dim, self.seq_len)
        if self.trend_poly is not None and self.trend_poly > 0:
            self.trend_layer = TrendLayer(self.seq_len, self.feat_dim, self.latent_dim, self.trend_poly)
        else:
            self.trend_layer = None

        if self.custom_seas is not None and len(self.custom_seas) > 0:
            self.seasonal_layer = SeasonalLayer(self.seq_len, self.feat_dim, self.latent_dim, self.custom_seas)
        else:
            self.seasonal_layer = None
        if use_residual_conn:
            self.residual_conn = ResidualConnection(seq_len, feat_dim, hidden_layer_sizes, latent_dim, encoder_last_dense_dim)
        self.use_adapter = use_adapter
        if self.use_adapter:
            # 在 Latent 向量进入解码器的一瞬间进行调整
            self.adapter = LinearAdapter(latent_dim, bottleneck_dim=16)
    def forward(self, z):
        if self.use_adapter:
            z = self.adapter(z)

        outputs = self.level_model(z)
        
        # 使用预先定义好的层
        if self.trend_layer is not None:
            outputs += self.trend_layer(z)

        if self.seasonal_layer is not None:
            outputs += self.seasonal_layer(z)

        if self.use_residual_conn:
            outputs += self.residual_conn(z)

        return outputs

class TimeVAELightning(pl.LightningModule):  
    """  
    PyTorch Lightning wrapper for TimeVAE model.  
    Maintains all original TimeVAE functionality while providing Lightning integration.  
    """  
      
    def __init__(  
        self,  
        seq_len: int,  
        feat_dim: int,  
        latent_dim: int,  
        reconstruction_wt: float = 3.0,  
        batch_size: int = 16,  
        hidden_layer_sizes=None,  
        trend_poly=0,  
        custom_seas=None,  
        use_residual_conn=True,  
        learning_rate: float = 1e-3,  
        use_adapter: bool = False,
        **kwargs  
    ):  
        super().__init__()  
          
        # Save hyperparameters for Lightning  
        self.save_hyperparameters()  
          
        # Initialize the TimeVAE model components  
        self.seq_len = seq_len  
        self.feat_dim = feat_dim  
        self.latent_dim = latent_dim  
        self.reconstruction_wt = reconstruction_wt  
        self.learning_rate = learning_rate  
          
        if hidden_layer_sizes is None:  
            hidden_layer_sizes = [50, 100, 200]  
          
        self.hidden_layer_sizes = hidden_layer_sizes  
        self.trend_poly = trend_poly  
        self.custom_seas = custom_seas  
        self.use_residual_conn = use_residual_conn  
          
        # Initialize encoder and decoder  
        self.encoder = TimeVAEEncoder(seq_len, feat_dim, hidden_layer_sizes, latent_dim, use_adapter=use_adapter)
        self.decoder = TimeVAEDecoder(  
            seq_len, feat_dim, hidden_layer_sizes, latent_dim,   
            trend_poly, custom_seas, use_residual_conn,   
            self.encoder.encoder_last_dense_dim,
            use_adapter=use_adapter 
        )  
        if use_adapter:
            self.freeze_base_model()
        # Initialize weights (same as original)  
        for layer in self.modules():  
            if isinstance(layer, nn.Linear):  
                nn.init.xavier_uniform_(layer.weight)  
                if layer.bias is not None:  
                    nn.init.zeros_(layer.bias)  
          
        self.sampling = Sampling()  
    def freeze_base_model(self):
        """冻结除 adapter 以外的所有参数"""
        for name, param in self.named_parameters():
            if 'adapter' in name:
                param.requires_grad = True
            else:
                param.requires_grad = False
        print(">>> Adapter Mode: Base weights frozen, training only adapters.")
    def forward(self, x):  
        """Forward pass through the VAE."""  
        z_mean, z_log_var, z = self.encoder(x)  
        reconstruction = self.decoder(z)  
        return reconstruction, z_mean, z_log_var  
      
    def training_step(self, batch, batch_idx):  
        """Lightning training step - replaces fit_on_data logic."""  
        x = batch[0] if isinstance(batch, (list, tuple)) else batch  
          
        # Forward pass  
        z_mean, z_log_var, z = self.encoder(x)  
        reconstruction = self.decoder(z)  
          
        # Compute losses (same as original loss_function)  
        reconstruction_loss = self._get_reconstruction_loss(x, reconstruction)  
        kl_loss = -0.5 * torch.sum(1 + z_log_var - z_mean.pow(2) - z_log_var.exp())  
        total_loss = self.reconstruction_wt * reconstruction_loss + kl_loss  
          
        # Normalize by batch size (same as original)  
        total_loss = total_loss / x.size(0)  
        reconstruction_loss = reconstruction_loss / x.size(0)  
        kl_loss = kl_loss / x.size(0)  
          
        # Log metrics  
        self.log('train_loss', total_loss, prog_bar=True, on_step=True, on_epoch=True)  
        self.log('train_reconstruction_loss', reconstruction_loss, on_step=True, on_epoch=True)  
        self.log('train_kl_loss', kl_loss, on_step=True, on_epoch=True)  
          
        return total_loss  
      
    def validation_step(self, batch, batch_idx):  
        """Lightning validation step."""  
        x = batch[0] if isinstance(batch, (list, tuple)) else batch  
          
        z_mean, z_log_var, z = self.encoder(x)  
        reconstruction = self.decoder(z)  
          
        reconstruction_loss = self._get_reconstruction_loss(x, reconstruction)  
        kl_loss = -0.5 * torch.sum(1 + z_log_var - z_mean.pow(2) - z_log_var.exp())  
        total_loss = self.reconstruction_wt * reconstruction_loss + kl_loss  
          
        # Normalize by batch size  
        total_loss = total_loss / x.size(0)  
        reconstruction_loss = reconstruction_loss / x.size(0)  
        kl_loss = kl_loss / x.size(0)  
          
        self.log('val_loss', total_loss, prog_bar=True, on_step=False, on_epoch=True)  
        self.log('val_reconstruction_loss', reconstruction_loss, on_epoch=True)  
        self.log('val_kl_loss', kl_loss, on_epoch=True)  
          
        return total_loss  
      
    def configure_optimizers(self):
        # 过滤出需要更新的参数
        trainable_params = [p for p in self.parameters() if p.requires_grad]
        return optim.Adam(trainable_params, lr=self.hparams.learning_rate) 
      
    def _get_reconstruction_loss(self, X, X_recons):  
        """  
        Reconstruction loss computation - identical to original implementation.  
        """  
        def get_reconst_loss_by_axis(X, X_recons, dim):  
            x_r = torch.mean(X, dim=dim)  
            x_c_r = torch.mean(X_recons, dim=dim)  
            err = torch.pow(x_r - x_c_r, 2)  
            loss = torch.sum(err)  
            return loss  
  
        err = torch.pow(X - X_recons, 2)  
        reconst_loss = torch.sum(err)  
          
        reconst_loss += get_reconst_loss_by_axis(X, X_recons, dim=2)  # by time axis  
          
        return reconst_loss  
      
    def predict(self, X):  
        """Prediction method - same as original."""  
        self.eval()  
        with torch.no_grad():  
            X = torch.FloatTensor(X).to(self.device)  
            z_mean, z_log_var, z = self.encoder(X)  
            x_decoded = self.decoder(z_mean)  
        return x_decoded.cpu().detach().numpy()  
      
    def get_prior_samples(self, num_samples):  
        """Generate prior samples - same as original."""  
        Z = torch.randn(num_samples, self.latent_dim).to(self.device)  
        samples = self.decoder(Z)  
        return samples.cpu().detach().numpy()  
      
    def get_prior_samples_given_Z(self, Z):  
        """Generate samples from given latent vectors - same as original."""  
        Z = torch.FloatTensor(Z).to(self.device)  
        samples = self.decoder(Z)  
        return samples.cpu().detach().numpy()