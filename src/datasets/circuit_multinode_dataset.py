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
        """
        data_list: 包含多个 array 的列表，每个 array 形状为 (seq_len, num_nodes)
        labels: 对应的标签列表 (int)
        """
        self.data = data_list
        self.labels = labels
        self.fixed_length = fixed_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # 1. 转换为张量。原始形状 (Seq_Len, Channels)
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
        
        # 属性初始化
        self.train_ds = None
        self.val_ds = None
        self.test_ds = None
        self.num_classes = 0
        self.input_dim = len(self.target_nodes)

    def _load_data_from_dir(self, directory):
        """从指定目录加载所有CSV文件并按Run_ID分组"""
        all_signals = []
        all_labels = []
        
        if not os.path.exists(directory):
            print(f"警告: 目录 {directory} 不存在！")
            return all_signals, all_labels

        files = [f for f in os.listdir(directory) if f.endswith('.csv')]
        for file in files:
            df = pd.read_csv(os.path.join(directory, file))
            # 假设一个CSV文件内所有行Label相同
            label_name = df['Label'].iloc[0] 
            
            # 按 Run_ID 分组提取时序片段
            for _, group in df.groupby('Run_ID'):
                # 提取多个节点的电压/电流值
                signal = group.sort_values('Time')[self.target_nodes].values
                all_signals.append(signal)
                all_labels.append(label_name)
        
        return all_signals, all_labels

    def setup(self, stage=None):
        # 1. 加载所有数据
        train_signals, train_labels = self._load_data_from_dir(self.train_dir)
        val_signals, val_labels = self._load_data_from_dir(self.val_dir)
        test_signals, test_labels = self._load_data_from_dir(self.test_dir)

        # 2. 拟合标签编码器（使用训练集标签，确保映射一致）
        # 如果担心某些类别只在测试集出现，可以合并 labels 后 fit
        self.label_encoder.fit(train_labels + val_labels + test_labels)
        
        self.num_classes = len(self.label_encoder.classes_)
        
        # 打印标签映射信息
        print("\n" + "="*40)
        print(f"数据模块初始化成功:")
        print(f"输入节点数 (Channels): {self.input_dim}")
        print(f"分类总数 (Classes): {self.num_classes}")
        print(f"训练样本数: {len(train_signals)}")
        print(f"验证样本数: {len(val_signals)}")
        print(f"测试样本数: {len(test_signals)}")
        print("-" * 20)
        mapping = {label: i for i, label in enumerate(self.label_encoder.classes_)}
        for label, idx in mapping.items():
            print(f"  {label} -> {idx}")
        print("="*40 + "\n")


        # 构建 Dataset 实例时传入 target_len
        self.train_ds = AnalogFaultDataset(
            train_signals, 
            self.label_encoder.transform(train_labels)
        )
        # val 和 test 同样处理
        self.val_ds = AnalogFaultDataset(val_signals, self.label_encoder.transform(val_labels))
        self.test_ds = AnalogFaultDataset(test_signals, self.label_encoder.transform(test_labels))

    def train_dataloader(self):
        return DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=True, 
                          num_workers=4, pin_memory=True, persistent_workers=True)

    def val_dataloader(self):
        return DataLoader(self.val_ds, batch_size=self.batch_size, shuffle=False, 
                          num_workers=4, pin_memory=True, persistent_workers=True)

    def test_dataloader(self):
        return DataLoader(self.test_ds, batch_size=self.batch_size, shuffle=False, 
                          num_workers=4, pin_memory=True, persistent_workers=True)