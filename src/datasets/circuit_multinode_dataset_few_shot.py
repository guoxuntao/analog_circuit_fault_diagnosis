import pandas as pd
import numpy as np
import random
import torch
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
import os
from sklearn.preprocessing import LabelEncoder
import torch.nn.functional as F

# 1. 基础数据集（不变，负责把 Numpy 转为 Tensor）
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

# 2. 新增：小样本任务构造器（封装基础数据集）
class FewShotEpisodeDataset(Dataset):
    def __init__(self, base_dataset, n_way=5, k_shot=5, q_query=15, episodes_per_epoch=200):
        self.base_dataset = base_dataset
        self.n_way = n_way
        self.k_shot = k_shot
        self.q_query = q_query
        self.episodes_per_epoch = episodes_per_epoch

        # 按类别对基础数据集进行索引映射
        self.class_to_indices = {}
        for idx in range(len(base_dataset)):
            _, label = base_dataset[idx]
            label = int(label)
            self.class_to_indices.setdefault(label, []).append(idx)

        self.classes = list(self.class_to_indices.keys())
        
        # 安全检查
        if len(self.classes) < self.n_way:
            raise ValueError(f"总类别数 ({len(self.classes)}) 小于 n_way ({self.n_way}) 设置！")

    def __len__(self):
        # Epoch 的长度由你指定的 Episode 数量决定
        return self.episodes_per_epoch

    def __getitem__(self, idx):
        # 随机抽取 n_way 个类别
        selected_classes = random.sample(self.classes, self.n_way)

        support_x, support_y = [], []
        query_x, query_y = [], []

        # 在抽出的类中分配相对标签 (0 到 n_way-1)
        for new_label, cls in enumerate(selected_classes):
            indices = self.class_to_indices[cls]
            
            # 安全检查：确保有足够的样本来抽取 k_shot + q_query
            if len(indices) < self.k_shot + self.q_query:
                raise ValueError(f"类别 {cls} 的样本不足 {self.k_shot + self.q_query} 个")
                
            # 随机抽取样本索引
            sampled = random.sample(indices, self.k_shot + self.q_query)
            support_ids = sampled[:self.k_shot]
            query_ids = sampled[self.k_shot:]

            for sid in support_ids:
                x, _ = self.base_dataset[sid]
                support_x.append(x)
                support_y.append(new_label)

            for qid in query_ids:
                x, _ = self.base_dataset[qid]
                query_x.append(x)
                query_y.append(new_label)

        return (
            torch.stack(support_x), torch.tensor(support_y, dtype=torch.long),
            torch.stack(query_x), torch.tensor(query_y, dtype=torch.long)
        )

# 3. 新增：Batch 拼接函数
def fewshot_collate_fn(batch):
    """
    当 DataLoader 的 batch_size > 1 时，把多个 Episode 叠在一起。
    输出形状: [batch_size, n_way * shots, seq_len, channels]
    """
    support_x, support_y, query_x, query_y = zip(*batch)
    return (
        torch.stack(support_x),
        torch.stack(support_y),
        torch.stack(query_x),
        torch.stack(query_y)
    )

# 4. 修改后的 DataModule
class FaultDataModule(pl.LightningDataModule):
    def __init__(self, train_dir, val_dir, test_dir, target_nodes=['V(8)', 'V(5)', 'I(R1)'], 
                 batch_size=4,  # 注意：这里的 batch_size 现在指的是 Task Batch Size (一次训练几个 Episode)
                 n_way=10, k_shot=15, q_query=15, 
                 train_episodes=600, val_episodes=200, test_episodes=200):
        super().__init__()
        self.train_dir = train_dir
        self.val_dir = val_dir
        self.test_dir = test_dir
        self.target_nodes = target_nodes 
        self.batch_size = batch_size
        self.label_encoder = LabelEncoder()
        
        # 小样本参数
        self.n_way = n_way
        self.k_shot = k_shot
        self.q_query = q_query
        self.train_episodes = train_episodes
        self.val_episodes = val_episodes
        self.test_episodes = test_episodes
        
        self.train_ds = None
        self.val_ds = None
        self.test_ds = None
        self.num_classes = 0
        self.input_dim = len(self.target_nodes)

    def _load_data_from_dir(self, directory):
        """保持原样"""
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
        print(f"小样本数据模块初始化成功:")
        print(f"模式: {self.n_way}-way {self.k_shot}-shot")
        print(f"分类总数 (Global Classes): {self.num_classes}")
        print("="*40 + "\n")

        # 1. 先构建基础数据集
        base_train = AnalogFaultDataset(train_signals, self.label_encoder.transform(train_labels))
        base_val = AnalogFaultDataset(val_signals, self.label_encoder.transform(val_labels))
        base_test = AnalogFaultDataset(test_signals, self.label_encoder.transform(test_labels))

        # 2. 嵌套小样本包装器
        self.train_ds = FewShotEpisodeDataset(base_train, self.n_way, self.k_shot, self.q_query, self.train_episodes)
        self.val_ds = FewShotEpisodeDataset(base_val, self.n_way, self.k_shot, self.q_query, self.val_episodes)
        self.test_ds = FewShotEpisodeDataset(base_test, self.n_way, self.k_shot, self.q_query, self.test_episodes)

    def train_dataloader(self):
        # 添加自定义的 collate_fn 
        return DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=True, 
                          collate_fn=fewshot_collate_fn, num_workers=4, pin_memory=True, persistent_workers=True)

    def val_dataloader(self):
        return DataLoader(self.val_ds, batch_size=self.batch_size, shuffle=False, 
                          collate_fn=fewshot_collate_fn, num_workers=4, pin_memory=True, persistent_workers=True)

    def test_dataloader(self):
        return DataLoader(self.test_ds, batch_size=self.batch_size, shuffle=False, 
                          collate_fn=fewshot_collate_fn, num_workers=4, pin_memory=True, persistent_workers=True)