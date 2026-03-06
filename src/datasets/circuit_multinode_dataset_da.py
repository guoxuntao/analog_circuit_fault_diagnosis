import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
import os
from sklearn.preprocessing import LabelEncoder
import torch.nn.functional as F

class AnalogFaultDataset(Dataset):
    def __init__(self, data_list, labels, fixed_length=None):
        self.data = data_list
        self.labels = labels
        self.fixed_length = fixed_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.data[idx]).float()
        y = torch.tensor(self.labels[idx]).long()
        return x, y

class FaultDataModule(pl.LightningDataModule):
    def __init__(self, train_dir, val_dir, test_dir, target_nodes=['V(8)', 'V(5)', 'I(R1)'], batch_size=32):
        super().__init__()
        self.train_dir = train_dir
        self.val_dir = val_dir
        self.test_dir = test_dir
        self.target_nodes = target_nodes 
        self.batch_size = batch_size
        self.label_encoder = LabelEncoder()
        
        self.train_ds = None
        self.val_ds = None
        self.test_ds = None
        self.num_classes = 0
        self.input_dim = len(self.target_nodes)

    def _load_data_from_dir(self, directory):
        all_signals = []
        all_labels = []
        
        if not os.path.exists(directory):
            print(f"警告: 目录 {directory} 不存在！")
            return all_signals, all_labels

        files = [f for f in os.listdir(directory) if f.endswith('.csv')]
        for file in files:
            df = pd.read_csv(os.path.join(directory, file))
            label_name = df['Label'].iloc[0] 
            
            for _, group in df.groupby('Run_ID'):
                signal = group.sort_values('Time')[self.target_nodes].values
                all_signals.append(signal)
                all_labels.append(label_name)
        
        return all_signals, all_labels

    def setup(self, stage=None):
        train_signals, train_labels = self._load_data_from_dir(self.train_dir)
        val_signals, val_labels = self._load_data_from_dir(self.val_dir)
        test_signals, test_labels = self._load_data_from_dir(self.test_dir)

        self.label_encoder.fit(train_labels + val_labels + test_labels)
        self.num_classes = len(self.label_encoder.classes_)
        
        print("\n" + "="*40)
        print(f"跨域数据模块初始化成功 (DA 模式):")
        print(f"源域 (Source) 样本数: {len(train_signals)}")
        print(f"目标域 (Target) 样本数: {len(val_signals)}")
        print("-" * 20)

        # 构建 Dataset (注意：验证集虽然有真实标签，但在训练的 Target 路径中不会使用它)
        self.train_ds = AnalogFaultDataset(train_signals, self.label_encoder.transform(train_labels))
        self.val_ds = AnalogFaultDataset(val_signals, self.label_encoder.transform(val_labels))
        self.test_ds = AnalogFaultDataset(test_signals, self.label_encoder.transform(test_labels))

    def train_dataloader(self):
        """
        [核心修改]
        为了实现领域自适应 (DA)，训练时需要同时输入源域和目标域数据。
        我们返回一个字典，PyTorch Lightning 会自动将它们组合成一个 batch 字典。
        """
        source_loader = DataLoader(
            self.train_ds, batch_size=self.batch_size, 
            shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True,
            drop_last=True # 强烈建议为 DA 加上 drop_last，防止协方差计算时 batch size 不一致报错
        )
        
        target_loader = DataLoader(
            self.val_ds, batch_size=self.batch_size, 
            shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True,
            drop_last=True # 目标域在训练时也需要打乱 (shuffle=True)
        )
        
        # 返回字典，Lightning 会以最短的数据集为准结束一个 Epoch (或者你可以用 CombinedLoader 控制)
        return {"source": source_loader, "target": target_loader}

    def val_dataloader(self):
        """
        验证集依然按标准模式返回，用于在 epoch 结束时评估模型在目标域的**真实精度**
        """
        return DataLoader(
            self.val_ds, batch_size=self.batch_size, 
            shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_ds, batch_size=self.batch_size, 
            shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True
        )