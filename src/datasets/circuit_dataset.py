import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
import os
from sklearn.preprocessing import LabelEncoder

class AnalogFaultDataset(Dataset):
    def __init__(self, data_list, labels):
        """
        data_list: 包含多个 array 的列表，每个 array 形状为 (seq_len,)
        labels: 对应的标签列表 (int)
        """
        self.data = data_list
        self.labels = labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # 将数据转换为张量并确保是 float32
        x = torch.from_numpy(self.data[idx]).float()
        y = torch.tensor(self.labels[idx]).long()
        return x, y

class FaultDataModule(pl.LightningDataModule):
    def __init__(self, train_dir, test_dir, target_node='V(8)', batch_size=32):
        super().__init__()
        self.train_dir = train_dir
        self.test_dir = test_dir
        self.target_node = target_node
        self.batch_size = batch_size
        self.label_encoder = LabelEncoder()

    def _load_data_from_dir(self, directory):
        all_signals = []
        all_labels = []
        
        # 遍历目录下的所有类别 CSV
        files = [f for f in os.listdir(directory) if f.endswith('.csv')]
        for file in files:
            df = pd.read_csv(os.path.join(directory, file))
            # 这里的 Label 应该在 CSV 里的 Label 列中
            label_name = df['Label'].iloc[0] 
            
            # 按 Run_ID 分组，提取目标节点的电压序列
            for run_id, group in df.groupby('Run_ID'):
                # 排序确保时间连续
                signal = group.sort_values('Time')[self.target_node].values
                all_signals.append(signal)
                all_labels.append(label_name)
        
        return all_signals, all_labels

    def setup(self, stage=None):
        # 加载数据
        train_signals, train_labels = self._load_data_from_dir(self.train_dir)
        test_signals, test_labels = self._load_data_from_dir(self.test_dir)

        # 标签编码 (例如: "Normal" -> 0, "R1_up" -> 1)
        # 注意：要在训练集上 fit，在测试集上 transform
        self.label_encoder.fit(train_labels)
        # 输出标签映射
        print("\n" + "="*30)
        print("Label Mapping (String -> ID):")
        mapping = {label: i for i, label in enumerate(self.label_encoder.classes_)}
        for label, idx in mapping.items():
            print(f"  {label} \t -> {idx}")
        print("="*30 + "\n")

        encoded_train_labels = self.label_encoder.transform(train_labels)
        encoded_test_labels = self.label_encoder.transform(test_labels)

        # 创建 Dataset
        self.train_ds = AnalogFaultDataset(train_signals, encoded_train_labels)
        self.test_ds = AnalogFaultDataset(test_signals, encoded_test_labels)
        
        self.num_classes = len(self.label_encoder.classes_)

    def train_dataloader(self):
        return DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=True, num_workers=4, persistent_workers=True)

    def val_dataloader(self):
        return DataLoader(self.test_ds, batch_size=self.batch_size, shuffle=False, num_workers=4, persistent_workers=True)