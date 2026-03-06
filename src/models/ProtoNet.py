import pytorch_lightning as pl
import torch.nn.functional as F
import torch

class ProtoNetLightning(pl.LightningModule):
    def __init__(self, encoder, lr=1e-3):
        super().__init__()
        self.encoder = encoder
        self.lr = lr

        # 不再冻结 encoder，而是设置为 eval 模式以避免 BatchNorm/ Dropout 的影响
        self.encoder.eval()
        # 保持编码器参数固定，但不完全冻结（以便于forward pass）
        for p in self.encoder.parameters():
            p.requires_grad = False

    def forward(self, x):
        return self.encoder(x)

    def training_step(self, batch, batch_idx):
        support_x, support_y, query_x, query_y = batch

        # 在推理模式下使用编码器
        with torch.no_grad():
            support_emb = self.encoder(support_x)
            query_emb = self.encoder(query_x)

        prototypes = self.compute_prototypes(support_emb, support_y)
        logits = -torch.cdist(query_emb, prototypes)

        loss = F.cross_entropy(logits, query_y)
        acc = (logits.argmax(dim=1) == query_y).float().mean()

        self.log("train_loss", loss, batch_size=len(query_y))
        self.log("train_acc", acc, prog_bar=True, batch_size=len(query_y))
        return None

    def validation_step(self, batch, batch_idx):
        support_x, support_y, query_x, query_y = batch

        with torch.no_grad():
            support_emb = self.encoder(support_x)
            query_emb = self.encoder(query_x)

        prototypes = self.compute_prototypes(support_emb, support_y)
        logits = -torch.cdist(query_emb, prototypes)

        acc = (logits.argmax(dim=1) == query_y).float().mean()
        self.log("val_acc", acc, prog_bar=True, batch_size=len(query_y))

    def compute_prototypes(self, emb, labels):
        prototypes = []
        for c in torch.unique(labels):
            prototypes.append(emb[labels == c].mean(0))
        return torch.stack(prototypes)

    def configure_optimizers(self):
        # ProtoNet 阶段不需要优化编码器参数，因此不需要优化器
        # 但如果我们需要微调最后的分类层，可以创建一个新的优化器
        # 然而，在标准ProtoNet中，我们只进行推理
        return None