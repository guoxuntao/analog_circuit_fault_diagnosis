import os
import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint

# 确保这些路径指向你修改后的 Python 文件
from src.models.AnalogFaultTransformer_base import AnalogFaultTransformer 
from src.datasets.circuit_multinode_dataset import FaultDataModule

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

if __name__ == '__main__':
    # 1. 基础根目录配置
    ROOT_DATA_PATH = r"D:\work\FaultDiagnosis\data\processed_DA\SK_SR2000k_T0.5ms_Deg_40_Group_300"
    TARGET_NODES = ['V(1)', 'V(2)', 'V(3)', 'V(4)'] 

    # 获取目录下所有子文件夹（数据集）
    dataset_names = [d for d in os.listdir(ROOT_DATA_PATH) if os.path.isdir(os.path.join(ROOT_DATA_PATH, d))]
    
    print(f"检测到 {len(dataset_names)} 个数据集: {dataset_names}")

    # 遍历每个数据集进行训练
    for ds_name in dataset_names:
        print(f"\n" + "="*50)
        print(f"正在处理数据集: {ds_name}")
        print("="*50)

        # 动态构建路径
        current_ds_path = os.path.join(ROOT_DATA_PATH, ds_name)
        TRAIN_PATH = os.path.join(current_ds_path, "train")
        VAL_PATH = os.path.join(current_ds_path, "val")
        TEST_PATH = os.path.join(current_ds_path, "test")

        # 2. 日志记录器 (为每个数据集指定唯一的 version 或 name)
        logger = TensorBoardLogger(
            save_dir="tb_logs_SK", 
            name="AnalogFault_Transformer",
            version=f"SK_{ds_name}_wv_requires_grad_false" # 用数据集名称区分
        )

        # 3. 初始化数据模块
        dm = FaultDataModule(
            train_dir=TRAIN_PATH, 
            val_dir=VAL_PATH,
            test_dir=TEST_PATH,
            target_nodes=TARGET_NODES,
            batch_size=128
        )
        dm.setup() 

        # 获取实际序列长度
        sample_batch = next(iter(dm.train_dataloader()))
        actual_seq_len = sample_batch[0].shape[1] 
        
        # 4. 初始化模型
        configs = TransformerConfig(
            seq_len=actual_seq_len, 
            num_classes=dm.num_classes, 
            dec_in=dm.input_dim
        )
        model = AnalogFaultTransformer(configs)

        # 5. 回调函数
        lr_monitor = LearningRateMonitor(logging_interval='epoch')
        checkpoint_callback = ModelCheckpoint(
            monitor='val_MulticlassAccuracy',
            mode='max',
            save_top_k=1,
            filename=f'best-{ds_name}-' + '{epoch:02d}-{val_MulticlassAccuracy:.3f}',
            save_last=True
        )

        # 6. 定义训练器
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

        # 7. 开始训练
        print(f"--- {ds_name} 训练配置 ---")
        print(f"序列长度: {actual_seq_len}, 类别数: {dm.num_classes}")
        
        trainer.fit(model, datamodule=dm)

        # 8. 测试阶段
        print(f"\n--- {ds_name} 训练结束，加载最佳模型测试 ---")
        trainer.test(model, datamodule=dm, ckpt_path='best')

        # 显存清理（可选，防止连续训练显存溢出）
        del model
        del trainer
        torch.cuda.empty_cache()

    print("\n所有数据集训练任务已完成！")