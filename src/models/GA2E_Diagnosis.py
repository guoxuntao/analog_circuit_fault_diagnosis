import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split
import pytorch_lightning as pl
import numpy as np
from sklearn.model_selection import train_test_split

# ==========================================
# 1. 核心组件: Graph Attention Layer (GAT)
# ==========================================
class GATLayer(nn.Module):
    """
    复现论文公式 (2) 和 (3) 的 Graph Attention Convolution
    Paper Section II-B-1
    """
    def __init__(self, in_features, out_features, alpha=0.2):
        super(GATLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.alpha = alpha

        # 变换矩阵 W (Eq. 2)
        self.W = nn.Linear(in_features, out_features, bias=False)
        # 注意力向量 a (Eq. 2), 维度是 2 * out_features (拼接)
        self.a = nn.Linear(2 * out_features, 1, bias=False)
        
        self.leakyrelu = nn.LeakyReLU(self.alpha)

    def forward(self, h, adj):
        """
        h: 节点特征 [Batch, N_nodes, In_features]
        adj: 邻接矩阵 [Batch, N_nodes, N_nodes] (论文中是全连接图)
        """
        B, N, _ = h.size()
        
        # 1. 线性变换 wh: [B, N, Out_features]
        wh = self.W(h)

        # 2. 计算注意力系数 (Attention Mechanism)
        # 我们需要构建所有节点对的组合 [wh_i || wh_j]
        # wh_repeated_in_chunks: [B, N*N, Out] -> 也就是重复每个节点N次 (i)
        wh_i = wh.repeat_interleave(N, dim=1)
        # wh_repeated_alternating: [B, N*N, Out] -> 也就是整个序列重复N次 (j)
        wh_j = wh.repeat(1, N, 1)
        
        # 拼接 [B, N*N, 2*Out]
        wh_cat = torch.cat([wh_i, wh_j], dim=-1)
        
        # 计算 e_ij = LeakyReLU(a^T [Wh_i || Wh_j])
        e = self.leakyrelu(self.a(wh_cat).squeeze(-1)) # [B, N*N]
        e = e.view(B, N, N) # Reshape to Adjacency shape

        # 3. Masking & Softmax (虽然论文说是全连接，但保留接口)
        # 论文 Eq(1): A_ij = 1 if connected. 
        # 这里假设 adj 为 0 的地方是非常大的负数，mask掉
        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj > 0, e, zero_vec)
        
        # Eq (2) denominator part (Softmax over neighbors)
        attention = F.softmax(attention, dim=2) 
        
        # 4. Aggregation Eq (3)
        # h_prime = sum(alpha_ij * W * h_j)
        # [B, N, N] matmul [B, N, Out] -> [B, N, Out]
        h_prime = torch.bmm(attention, wh)
        
        return F.elu(h_prime) # 论文中通常GAT后跟ELU或Sigmoid，这里使用ELU作为激活

# ==========================================
# 2. 核心模型: GA2E 用于故障诊断
# ==========================================
class GA2E_Diagnosis(pl.LightningModule):
    """
    对应论文 Task 3: Fault Diagnosis Based on Task Transfer
    结构: Input -> GAT -> Encoder -> Flatten -> Classifier
    """
    def __init__(self, 
                 num_nodes=3, 
                 input_len=301, 
                 gat_dim=200, 
                 enc_hidden=100, 
                 enc_out=40, 
                 num_classes=9, 
                 learning_rate=4e-3):
        super(GA2E_Diagnosis, self).__init__()
        self.save_hyperparameters()

        # --- 特征提取部分 (对应 Detection Task 的 Encoder) ---
        # 1. GAT Layer (输入 301 -> 输出 200)
        self.gat = GATLayer(input_len, gat_dim)
        
        # 2. Encoder Layers (200 -> 100 -> 40)
        # 论文中 Encoder 是对每个节点独立操作的 MLP
        self.encoder = nn.Sequential(
            nn.Linear(gat_dim, enc_hidden),
            nn.ReLU(),
            nn.Linear(enc_hidden, enc_out),
            nn.ReLU()
        )
        
        # --- 故障诊断部分 (Classifier) ---
        # 论文 V-F 节: "concatenate the compressed node data"
        # 意思是将所有节点的特征拼在一起: 3个节点 * 40维 = 120维
        self.flatten_dim = num_nodes * enc_out
        
        # Classifier: [Flattened] -> 100 -> 50 -> 9 (Classes)
        self.classifier = nn.Sequential(
            nn.Linear(self.flatten_dim, 100),
            nn.ReLU(),
            nn.Linear(100, 50),
            nn.ReLU(),
            nn.Linear(50, num_classes) 
            # 最后一层不加Softmax，因为CrossEntropyLoss包含LogSoftmax
        )

        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, x, adj):
        # x: [Batch, Nodes, Features]
        
        # 1. Graph Attention Convolution
        h = self.gat(x, adj) # [B, N, 200]
        
        # 2. Encoder (Shared MLP across nodes)
        h = self.encoder(h)  # [B, N, 40]
        
        # 3. Flatten / Concatenate Node Features
        # [B, N, 40] -> [B, N*40]
        B, N, F_out = h.size()
        h_flat = h.view(B, -1)
        
        # 4. Classification
        logits = self.classifier(h_flat) # [B, 9]
        return logits

    def training_step(self, batch, batch_idx):
        x, adj, y = batch
        logits = self.forward(x, adj)
        loss = self.loss_fn(logits, y)
        
        # 计算准确率
        preds = torch.argmax(logits, dim=1)
        acc = (preds == y).float().mean()
        
        self.log('train_loss', loss, prog_bar=True)
        self.log('train_acc', acc, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, adj, y = batch
        logits = self.forward(x, adj)
        loss = self.loss_fn(logits, y)
        preds = torch.argmax(logits, dim=1)
        acc = (preds == y).float().mean()
        
        self.log('val_loss', loss, prog_bar=True)
        self.log('val_acc', acc, prog_bar=True)
        return loss

    def test_step(self, batch, batch_idx):
        x, adj, y = batch
        logits = self.forward(x, adj)
        preds = torch.argmax(logits, dim=1)
        acc = (preds == y).float().mean()
        self.log('test_acc', acc)

    def configure_optimizers(self):
        # 论文 Page 9: learning rate 4e-3
        return torch.optim.Adam(self.parameters(), lr=self.hparams.learning_rate)

# ==========================================
# 3. 数据模拟与处理 (Few-Shot 设定)
# ==========================================
class CircuitDataModule(pl.LightningDataModule):
    def __init__(self, num_samples_per_class=15, batch_size=32):
        super().__init__()
        self.num_samples_per_class = num_samples_per_class # Few-shot: 15 samples (Task 3)
        self.batch_size = batch_size
        self.num_classes = 9
        self.num_nodes = 3
        self.feat_dim = 301
        
    def setup(self, stage=None):
        # --- 模拟数据生成 ---
        # 实际情况应读取PSPICE生成的CSV文件
        # 这里生成随机数据用于演示代码能否跑通
        total_train_samples = self.num_samples_per_class * self.num_classes
        total_test_samples = 200 * self.num_classes # 测试集大一些
        
        # 生成训练数据 (Few-shot)
        self.train_x = torch.randn(total_train_samples, self.num_nodes, self.feat_dim)
        self.train_y = torch.cat([torch.full((self.num_samples_per_class,), i) for i in range(self.num_classes)]).long()
        # 邻接矩阵: 全连接图 (全1矩阵)
        self.train_adj = torch.ones(total_train_samples, self.num_nodes, self.num_nodes)
        
        # 生成验证/测试数据
        self.test_x = torch.randn(total_test_samples, self.num_nodes, self.feat_dim)
        self.test_y = torch.cat([torch.full((200,), i) for i in range(self.num_classes)]).long()
        self.test_adj = torch.ones(total_test_samples, self.num_nodes, self.num_nodes)

        # 封装 dataset
        self.train_dataset = TensorDataset(self.train_x, self.train_adj, self.train_y)
        self.test_dataset = TensorDataset(self.test_x, self.test_adj, self.test_y)

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True)

    def val_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size)
    
    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size)

# ==========================================
# 4. 主运行逻辑
# ==========================================
if __name__ == '__main__':
    # 设置随机种子以复现
    pl.seed_everything(42)

    # 1. 准备数据 (Task 3: Few-shot diagnosis)
    # 论文中提到: 15 samples per category for training
    data_module = CircuitDataModule(num_samples_per_class=15, batch_size=16)

    # 2. 初始化模型
    # 按照论文 Circuit 1 配置: 3个节点, 输入长度301
    model = GA2E_Diagnosis(
        num_nodes=3,
        input_len=301,
        gat_dim=200,    # Paper: adaptive graph convolution yielding 200-D
        enc_hidden=100, # Paper: Encoder layer 1
        enc_out=40,     # Paper: Bottleneck compresses to 40 dimensions
        num_classes=9,
        learning_rate=4e-3
    )

    # 3. 配置 Trainer
    # 论文 Page 9: 60 epochs for Task 3
    trainer = pl.Trainer(
        max_epochs=60, 
        accelerator="auto", # 自动检测 GPU/CPU
        devices=1,
        log_every_n_steps=1,
        check_val_every_n_epoch=5
    )

    # 4. 开始训练
    print("Starting Training (Few-Shot Diagnosis)...")
    trainer.fit(model, data_module)

    # 5. 测试
    print("Starting Testing...")
    trainer.test(model, data_module)