import os
import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint

# 确保这些路径指向你修改后的 Python 文件
from src.models.AnalogFaultTransformer_da import AnalogFaultTransformer 
from src.datasets.circuit_multinode_dataset_da import FaultDataModule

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
        self.requires_grad = False     
        self.wv = 'db2'                
        self.m = 2                     
        self.d_ff = 512                
        self.activation = 'gelu'
        self.e_layers = 2              
        self.learning_rate = 1e-4
        
        # ==========================================
        # 修改点 1: 增加 GLC-CORAL 领域自适应的超参数
        # ==========================================
        self.lambda_supcon = 0.1  # 源域监督对比损失权重
        self.lambda_target = 0.1  # 目标域伪标签对比损失权重
        self.lambda_coral = 0.5   # 跨域 CORAL 协方差对齐权重


if __name__ == '__main__':
    # 获取所有数据集目录
    BASE_DIR = r"D:\work\FaultDiagnosis\data\processed_DA"
    datasets = [d for d in os.listdir(BASE_DIR) if os.path.isdir(os.path.join(BASE_DIR, d))]

    # 遍历每个数据集
    for dataset_name in datasets:
        print(f"\n{'='*80}")
        print(f"开始训练数据集: {dataset_name}")
        print(f"{'='*80}\n")

        BASE_DATA_PATH = os.path.join(BASE_DIR, dataset_name)
        TRAIN_PATH = os.path.join(BASE_DATA_PATH, "train")
        VAL_PATH = os.path.join(BASE_DATA_PATH, "val")
        TEST_PATH = os.path.join(BASE_DATA_PATH, "test")

        # 根据数据集名称确定电路类型和目标节点
        circuit_type = dataset_name.split('_')[0]
        if circuit_type == 'SK':
            TARGET_NODES = ['V(1)', 'V(2)', 'V(3)', 'V(4)']
        elif circuit_type == 'FO':
            TARGET_NODES = ['V(1)', 'V(2)', 'V(3)', 'V(4)', 'V(5)', 'V(6)', 'V(7)', 'V(8)']
        elif circuit_type == 'LF':
            TARGET_NODES = ['V(1)', 'V(2)', 'V(3)', 'V(4)', 'V(5)', 'V(6)', 'V(7)', 'V(8)', 'V(9)', 'V(10)', 'V(11)', 'V(12)']

        logger = TensorBoardLogger(
            save_dir=f"tb_logs_DA\\tb_logs_{circuit_type}_DA_improved",
            name=dataset_name
        )

        dm = FaultDataModule(
            train_dir=TRAIN_PATH,
            val_dir=VAL_PATH,
            test_dir=TEST_PATH,
            target_nodes=TARGET_NODES,
            batch_size=128
        )
        dm.setup()

        sample_batch = next(iter(dm.val_dataloader()))
        actual_seq_len = sample_batch[0].shape[1]

        configs = TransformerConfig(
            seq_len=actual_seq_len,
            num_classes=dm.num_classes,
            dec_in=dm.input_dim
        )
        model = AnalogFaultTransformer(configs)

        lr_monitor = LearningRateMonitor(logging_interval='epoch')
        checkpoint_callback = ModelCheckpoint(
            monitor='val_MulticlassAccuracy',
            mode='max',
            save_top_k=1,
            filename='best-fault-{epoch:02d}-{val_MulticlassAccuracy:.3f}',
            save_last=True
        )

        trainer = pl.Trainer(
            max_epochs=200,
            accelerator="auto",
            devices=1,
            precision=32,
            logger=logger,
            callbacks=[lr_monitor, checkpoint_callback],
            log_every_n_steps=5,
            num_sanity_val_steps=2
        )

        print(f"--- 训练配置 (领域自适应 UDA 模式) ---")
        print(f"数据集: {dataset_name}")
        print(f"输入节点: {TARGET_NODES}")
        print(f"序列长度: {actual_seq_len}, 类别数: {dm.num_classes}")

        trainer.fit(model, datamodule=dm)

        print(f"\n--- 训练结束，正在加载最佳模型进行测试 ---")
        trainer.test(model, datamodule=dm, ckpt_path='best')

        print(f"\n数据集 {dataset_name} 训练完成！\n")