import os
import torch
from torch.utils.data import ConcatDataset, DataLoader
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint

# 导入你原有的类
from src.models.AnalogFaultTransformer import AnalogFaultTransformer 
from src.datasets.circuit_multinode_dataset_diffusion import FaultDataModule, AnalogFaultDataset

class TransformerConfig:
    def __init__(self, seq_len, num_classes, dec_in):
        self.seq_len = seq_len
        self.num_classes = num_classes
        self.dec_in = dec_in           # 对应输入变量数 (Channels)
        self.d_model = 128             
        self.embed = 'timeF'
        self.freq = 'h'
        self.dropout = 0.1
        self.factor = 3
        self.output_attention = False
        self.use_norm = False           
        self.geomattn_dropout = 0.1
        self.alpha = 0.5               
        self.kernel_size = 3
        self.requires_grad = True     
        self.wv = 'db2'                
        self.m = 2                     
        self.d_ff = 512                
        self.activation = 'gelu'
        self.e_layers = 2              
        self.learning_rate = 1e-4

class CombinedFaultDataModule(FaultDataModule):
    """
    继承原有的 DataModule，增加加载增强数据并合并的功能
    """
    def __init__(self, train_dir, val_dir, test_dir, aug_dir, **kwargs):
        super().__init__(train_dir, val_dir, test_dir, **kwargs)
        self.aug_dir = aug_dir  # 增强数据（生成的CSV）所在的目录

    def setup(self, stage=None):
        # 1. 调用父类 setup 加载原始 Few-shot 数据
        super().setup(stage)

        if stage == 'fit' or stage is None:
            print(f">>> 正在加载增强数据从: {self.aug_dir}")
            # 2. 使用父类的私有方法加载增强目录下的 CSV
            aug_signals, aug_labels = self._load_data_from_dir(self.aug_dir)
            
            if len(aug_signals) > 0:
                # 将标签转换为索引
                aug_y = [self.label2idx[lbl] for lbl in aug_labels]
                
                # 3. 创建增强数据集对象
                # 注意：这里使用原始数据的 data_min/max 保证归一化标准一致
                aug_ds = AnalogFaultDataset(
                    aug_signals, aug_labels, # 原类定义中 labels 似乎需要 int，请确认
                    data_min=self.data_min, 
                    data_max=self.data_max
                )
                # 修正下：AnalogFaultDataset 第二个参数通常是 label 列表，内部会转换或外部转换
                # 如果你的 AnalogFaultDataset 接收的是 int 列表：
                aug_ds.labels = aug_y 

                # 4. 核心：合并原始训练集和增强数据集
                print(f">>> 合并数据：原始({len(self.train_ds)}) + 增强({len(aug_ds)})")
                self.train_ds = ConcatDataset([self.train_ds, aug_ds])
            else:
                print(">>> [Warning] 未在增强目录找到有效数据，将只使用原始数据训练。")

# ============================================================
# 执行脚本修改
# ============================================================
if __name__ == '__main__':
    # 路径配置
    BASE_DATA_PATH = r"D:\work\FaultDiagnosis\data\processed\SK_SR2000k_T0.5ms_Deg_30_Group_300_few_shot\shot_6"
    AUG_DATA_PATH = r"D:\work\FaultDiagnosis\data\augmented"  # 你刚才生成增强数据的路径
    
    TRAIN_PATH = os.path.join(BASE_DATA_PATH, "train")
    VAL_PATH = os.path.join(BASE_DATA_PATH, "val")
    TEST_PATH = os.path.join(BASE_DATA_PATH, "test")
    
    TARGET_NODES = ['V(1)', 'V(2)', 'V(3)', 'V(4)']
    GLOBAL_MIN = [-0.1151, -1.1221, -0.9867, -1.9907]
    GLOBAL_MAX = [3.5465, 2.0115, 1.5999, 3.1772]

    # 1. 初始化增强版数据模块
    dm = CombinedFaultDataModule(
        train_dir=TRAIN_PATH, 
        val_dir=VAL_PATH,
        test_dir=TEST_PATH,
        aug_dir=AUG_DATA_PATH, # 传入增强数据路径
        target_nodes=TARGET_NODES,
        batch_size=128,        # 混合数据量变大，batch_size 可以适当调整
        global_min=GLOBAL_MIN,
        global_max=GLOBAL_MAX
    )
    dm.setup()

    # 2. 模型初始化 (与之前一致)
    sample_batch = next(iter(dm.train_dataloader()))
    actual_seq_len = sample_batch[0].shape[1] 
    
    configs = TransformerConfig(
        seq_len=actual_seq_len, 
        num_classes=dm.num_classes, 
        dec_in=dm.input_dim
    )
    model = AnalogFaultTransformer(configs)

    # 3. 训练器配置
    logger = TensorBoardLogger(save_dir="tb_logs_v1", name="Fault_Mixed_Training")
    checkpoint_callback = ModelCheckpoint(
        monitor='val_MulticlassAccuracy', mode='max', save_top_k=1,
        filename='mixed-best-{epoch:02d}-{val_MulticlassAccuracy:.3f}'
    )

    trainer = pl.Trainer(
        max_epochs=400, # 有了增强数据，收敛可能变快或需要更多轮次观察
        accelerator="auto",
        devices=1,
        logger=logger,
        callbacks=[LearningRateMonitor(logging_interval='epoch'), checkpoint_callback]
    )

    # 4. 开始训练
    trainer.fit(model, datamodule=dm)
    trainer.test(model, datamodule=dm, ckpt_path='best')