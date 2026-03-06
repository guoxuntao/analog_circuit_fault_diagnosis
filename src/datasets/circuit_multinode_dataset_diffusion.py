# import pandas as pd
# import numpy as np
# import torch
# from torch.utils.data import Dataset, DataLoader
# import pytorch_lightning as pl
# import os
# from sklearn.preprocessing import LabelEncoder

# class AnalogFaultDataset(Dataset):
#     def __init__(self, data_list, labels, data_min=None, data_max=None):
#         """
#         data_list: list of np.ndarray, shape (seq_len, num_nodes)
#         data_min / data_max: np.ndarray, shape (num_nodes,)
#         """
#         self.data = data_list
#         self.labels = labels
#         self.data_min = data_min
#         self.data_max = data_max

#     def __len__(self):
#         return len(self.data)

#     def __getitem__(self, idx):
#         x = torch.from_numpy(self.data[idx]).float()  # (L, C)

#         # ===== 关键：归一化 =====
#         if self.data_min is not None:
#             data_min = torch.from_numpy(self.data_min).float()
#             data_max = torch.from_numpy(self.data_max).float()
#             x = (x - data_min) / (data_max - data_min + 1e-6)
#             x = x * 2.0 - 1.0   # -> [-1, 1]

#         y = torch.tensor(self.labels[idx]).long()
#         return x, y


# class FaultDataModule(pl.LightningDataModule):
#     def __init__(self, train_dir, val_dir, test_dir, target_nodes=['V(8)', 'V(5)', 'I(R1)'], batch_size=32):
#         super().__init__()
#         self.train_dir = train_dir
#         self.val_dir = val_dir
#         self.test_dir = test_dir
#         self.target_nodes = target_nodes 
#         self.batch_size = batch_size
#         self.label_encoder = LabelEncoder()
        
#         # 属性初始化
#         self.train_ds = None
#         self.val_ds = None
#         self.test_ds = None
#         self.num_classes = 0
#         self.input_dim = len(self.target_nodes)

#     def _load_data_from_dir(self, directory):
#         """从指定目录加载所有CSV文件并按Run_ID分组"""
#         all_signals = []
#         all_labels = []
        
#         if not os.path.exists(directory):
#             print(f"警告: 目录 {directory} 不存在！")
#             return all_signals, all_labels

#         files = [f for f in os.listdir(directory) if f.endswith('.csv')]
#         for file in files:
#             df = pd.read_csv(os.path.join(directory, file))
#             # 假设一个CSV文件内所有行Label相同
#             label_name = df['Label'].iloc[0] 
            
#             # 按 Run_ID 分组提取时序片段
#             for _, group in df.groupby('Run_ID'):
#                 # 提取多个节点的电压/电流值
#                 signal = group.sort_values('Time')[self.target_nodes].values
#                 all_signals.append(signal)
#                 all_labels.append(label_name)
        
#         return all_signals, all_labels

#     def setup(self, stage=None):
#         # 1. 加载所有数据
#         train_signals, train_labels = self._load_data_from_dir(self.train_dir)
#         val_signals, val_labels = self._load_data_from_dir(self.val_dir)
#         test_signals, test_labels = self._load_data_from_dir(self.test_dir)
#         # ===== 统计训练集 min / max（按通道）=====
#         all_train = np.concatenate(train_signals, axis=0)  # (N*L, C)
#         self.data_min = all_train.min(axis=0)  # (C,)
#         self.data_max = all_train.max(axis=0)  # (C,)

#         print("Data normalization stats:")
#         for i, node in enumerate(self.target_nodes):
#             print(f"  {node}: min={self.data_min[i]:.4f}, max={self.data_max[i]:.4f}")

#         # 2. 拟合标签编码器（使用训练集标签，确保映射一致）
#         # 如果担心某些类别只在测试集出现，可以合并 labels 后 fit
#         self.label_encoder.fit(train_labels + val_labels + test_labels)
        
#         self.num_classes = len(self.label_encoder.classes_)
        
#         # 打印标签映射信息
#         print("\n" + "="*40)
#         print(f"数据模块初始化成功:")
#         print(f"输入节点数 (Channels): {self.input_dim}")
#         print(f"分类总数 (Classes): {self.num_classes}")
#         print(f"训练样本数: {len(train_signals)}")
#         print(f"验证样本数: {len(val_signals)}")
#         print(f"测试样本数: {len(test_signals)}")
#         print("-" * 20)
#         mapping = {label: i for i, label in enumerate(self.label_encoder.classes_)}
#         for label, idx in mapping.items():
#             print(f"  {label} -> {idx}")
#         print("="*40 + "\n")

#         # 3. 构建 Dataset 实例
#         self.train_ds = AnalogFaultDataset(
#             train_signals,
#             self.label_encoder.transform(train_labels),
#             self.data_min,
#             self.data_max,
#         )

#         self.val_ds = AnalogFaultDataset(
#             val_signals,
#             self.label_encoder.transform(val_labels),
#             self.data_min,
#             self.data_max,
#         )

#         self.test_ds = AnalogFaultDataset(
#             test_signals,
#             self.label_encoder.transform(test_labels),
#             self.data_min,
#             self.data_max,
#         )

#     def train_dataloader(self):
#         return DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=True, 
#                           num_workers=4, pin_memory=True, persistent_workers=True)

#     def val_dataloader(self):
#         return DataLoader(self.val_ds, batch_size=self.batch_size, shuffle=False, 
#                           num_workers=4, pin_memory=True, persistent_workers=True)

#     def test_dataloader(self):
#         return DataLoader(self.test_ds, batch_size=self.batch_size, shuffle=False, 
#                           num_workers=4, pin_memory=True, persistent_workers=True)
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
from typing import List, Dict


# ============================================================
# Dataset
# ============================================================
class AnalogFaultDataset(Dataset):
    """
    Analog circuit fault dataset for diffusion / classification
    """

    def __init__(
        self,
        signals: List[np.ndarray],   # list of (L, C)
        labels: List[int],           # list of int
        data_min: np.ndarray = None, # (C,)
        data_max: np.ndarray = None, # (C,)
    ):
        self.signals = signals
        self.labels = labels
        self.data_min = data_min
        self.data_max = data_max

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.signals[idx]).float()  # (L, C)

        # ===== 归一化到 [-1, 1]（Diffusion 强烈推荐）=====
        if self.data_min is not None:
            data_min = torch.from_numpy(self.data_min).float()
            data_max = torch.from_numpy(self.data_max).float()
            x = (x - data_min) / (data_max - data_min + 1e-6)
            x = x * 2.0 - 1.0

        y = torch.tensor(self.labels[idx]).long()
        return x, y


# ============================================================
# Lightning DataModule
# ============================================================
class FaultDataModule(pl.LightningDataModule):
    """
    Final reusable DataModule for analog fault diagnosis with diffusion models.
    """

    def __init__(
        self,
        train_dir: str,
        val_dir: str,
        test_dir: str,
        target_nodes: List[str],
        batch_size: int = 32,
        num_workers: int = 4,
        label2idx: Dict[str, int] = None,
        fault_type: str = None,  # 新增：指定微调的故障类型，如 "C1_down"
        global_min: List[float] = None,
        global_max: List[float] = None,
    ):
        super().__init__()

        self.train_dir = train_dir
        self.val_dir = val_dir
        self.test_dir = test_dir
        self.target_nodes = target_nodes
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.fault_type = fault_type  # 保存过滤标签
        # ====================================================
        # 固定标签映射（核心设计点）
        # ====================================================
        if label2idx is None:
            self.label2idx = {
                "Normal": 0,
                "C1_down": 1,
                "C1_up": 2,
                "C2_down": 3,
                "C2_up": 4,
                "R2_down": 5,
                "R2_up": 6,
                "R3_down": 7,
                "R3_up": 8,
                "R4_down": 9,
                "R4_up": 10,
            }
        else:
            self.label2idx = label2idx

        # 反向映射（调试 / 可视化用）
        self.idx2label = {v: k for k, v in self.label2idx.items()}

        # 属性占位
        self.train_ds = None
        self.val_ds = None
        self.test_ds = None

        self.data_min = np.array(global_min) if global_min else None
        self.data_max = np.array(global_max) if global_max else None

        self.input_dim = len(self.target_nodes)
        self.num_classes = len(self.label2idx)

    # --------------------------------------------------------
    # 数据加载
    # --------------------------------------------------------
    def _load_data_from_dir(self, directory):
        signals, labels = [], []

        if not os.path.exists(directory):
            print(f"[Warning] Directory not found: {directory}")
            return signals, labels

        all_files = [f for f in os.listdir(directory) if f.endswith(".csv")]

        if self.fault_type:
            # 只保留文件名中包含指定故障字符串的文件（例如 C1_down.csv 匹配 C1_down）
            files = [f for f in all_files if self.fault_type in f]
            if not files:
                print(f"[Warning] No files matching '{self.fault_type}' found in {directory}")
        else:
            files = all_files

        for file in files:
            df = pd.read_csv(os.path.join(directory, file))

            label_name = df["Label"].iloc[0]
            if label_name not in self.label2idx:
                raise ValueError(
                    f"Unknown label '{label_name}'. "
                    f"Please add it to label2idx."
                )

            for _, group in df.groupby("Run_ID"):
                signal = (
                    group.sort_values("Time")[self.target_nodes].values
                )  # (L, C)
                signals.append(signal)
                labels.append(label_name)

        return signals, labels

    # --------------------------------------------------------
    # Lightning hook
    # --------------------------------------------------------
    def setup(self, stage=None):
        # ===== 1. Load data =====
        train_signals, train_labels = self._load_data_from_dir(self.train_dir)
        val_signals, val_labels = self._load_data_from_dir(self.val_dir)
        test_signals, test_labels = self._load_data_from_dir(self.test_dir)

        # ===== 2. Compute normalization stats (train only) =====
        all_train = np.concatenate(train_signals, axis=0)  # (N*L, C)
        if self.data_min is None or self.data_max is None:
            print(">>> [Warning] No global stats provided. Computing from current data...")
            all_train = np.concatenate(train_signals, axis=0)
            self.data_min = all_train.min(axis=0)
            self.data_max = all_train.max(axis=0)
        else:
            print(">>> [Info] Using FIXED global normalization stats.")

        # ===== 3. Label mapping =====
        def map_labels(label_list):
            return [self.label2idx[lbl] for lbl in label_list]

        train_y = map_labels(train_labels)
        val_y = map_labels(val_labels)
        test_y = map_labels(test_labels)

        # ===== 4. Build datasets =====
        self.train_ds = AnalogFaultDataset(
            train_signals, train_y, self.data_min, self.data_max
        )
        self.val_ds = AnalogFaultDataset(
            val_signals, val_y, self.data_min, self.data_max
        )
        self.test_ds = AnalogFaultDataset(
            test_signals, test_y, self.data_min, self.data_max
        )

        # ===== 5. Sanity print =====
        self._print_summary(train_signals, val_signals, test_signals)

    # --------------------------------------------------------
    # DataLoaders
    # --------------------------------------------------------
    def train_dataloader(self):
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True,
        )

    # --------------------------------------------------------
    # Utilities
    # --------------------------------------------------------
    def _print_summary(self, train_signals, val_signals, test_signals):
        print("\n" + "=" * 60)
        print("FaultDataModule Initialized")
        print(f"  Channels      : {self.input_dim}")
        print(f"  Num classes   : {self.num_classes}")
        print(f"  Train samples : {len(train_signals)}")
        print(f"  Val samples   : {len(val_signals)}")
        print(f"  Test samples  : {len(test_signals)}")

        print("\n[Label Mapping] (CRITICAL)")
        for k, v in self.label2idx.items():
            print(f"  {k:<10s} -> {v}")

        print("\n[Normalization Stats]")
        for i, node in enumerate(self.target_nodes):
            print(
                f"  {node}: min={self.data_min[i]:.4f}, "
                f"max={self.data_max[i]:.4f}"
            )

        print("=" * 60 + "\n")
